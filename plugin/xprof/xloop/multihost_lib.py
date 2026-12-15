# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Runs one item over the chips of several hosts and slices.

In multi-host mode, every host of a slice (and of every slice, for a run over
several slices) runs the same `xloop run --multihost` command. The platform
starts the commands: `gcloud compute tpus tpu-vm ssh --worker=all`, a queued
resource with `--node-count`, a Kubernetes Indexed Job or a JobSet. This
module gives each host what it needs to take part:

  * `resolve_cluster` finds the rank of the host, the number of hosts and the
    coordinator host. It reads `TPU_WORKER_ID` and `TPU_WORKER_HOSTNAMES` (set
    by GKE, and by the TPU VM metadata), and `MEGASCALE_*` for a run over
    several slices. Explicit values override them.
  * `ControlServer` and `ControlClient` are a small rendezvous service on the
    coordinator host, for the engine processes. It does not need a framework.
    It gives barriers and gathers of small JSON values over one of three
    transports, which the end of this docstring describes.
  * `group_lease` leases all local chips on every host, or on no host: a host
    that gets no chips before the timeout makes every host report BUSY.
  * `jax_child_env` gives each JAX child the coordinator of its run, with a
    new port for each (role, block) child, because a coordinator port cannot
    be used again at once. The child joins with
    `mesh_lib.initialize_distributed`.
  * `torch_launch_env` gives the launch environment of torch_tpu for each
    local rank: `WORLD_SIZE`, `RANK`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`,
    `MASTER_PORT`, `TORCH_TPU_SLICEBUILDER_ADDRESSES` and
    `TORCH_TPU_TOPOLOGY`, as `python -m torch.tpu.distributed` prints them.
  * Each host copies its traces to
    `<output_uri>/<run>/<task>/<role>/block<k>/host<i>`. The output URI is a
    local path on a shared file system, or a `gs://` bucket. The
    `google-cloud-storage` package, a dependency of this package, is imported
    only when a `gs://` URI is used.
  * `read_window_timing_multi` merges the traces of all hosts on rank 0.
    Sample i is window i on every device of every host, and the time of the
    sample is the slowest device over all hosts. Window lengths come from the
    clock of each device, so clock skew between hosts does not change them.

This is cooperative tenancy inside one trusted slice. The rendezvous service
uses one of three transports:

  * With `XLOOP_MULTIHOST_TOKEN` set, it listens on TCP on all interfaces of
    the coordinator host, and refuses peers that do not know the token. A run
    of several hosts must set the token to the same secret on every host.
  * Without the token, the first host must be a loopback address, so every
    host is this machine, as in a test on one machine. Where the platform has
    Unix sockets, the service listens on a socket in a private directory of
    the user, so other users of the machine cannot reach it. Every process of
    the run must then run as the same user and see the same `XDG_RUNTIME_DIR`,
    or, when that is unset, the same temporary directory (`TMPDIR`). Processes
    that do not, for example containers with separate `/tmp` directories,
    compute different socket paths and wait until the rendezvous timeout.
  * Without the token and without Unix sockets, it listens on TCP on the
    loopback address.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
import contextlib
import dataclasses
import errno
import functools
import hashlib
import hmac
import importlib
import ipaddress
import itertools
import json
import logging
import math
import os
import re
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Protocol, cast
import urllib.error
import urllib.request

from xprof.xloop import chip_broker
from xprof.xloop import input_utils
from xprof.xloop import trace_timing_lib

logger = logging.getLogger(__name__)

# Environment that the parent sets for a child that joins a multi-host run.
COORDINATOR_ENV = "XLOOP_MULTIHOST_COORDINATOR"
PROCESS_ID_ENV = "XLOOP_MULTIHOST_PROCESS_ID"
NUM_PROCESSES_ENV = "XLOOP_MULTIHOST_NUM_PROCESSES"
INIT_TIMEOUT_ENV = "XLOOP_MULTIHOST_INIT_TIMEOUT_SEC"

# Port of the rendezvous service on the coordinator host. JAX uses 8482 for
# its coordinator, libtpu 8471 and 8476, and torch 29500.
CONTROL_PORT_ENV = "XLOOP_CONTROL_PORT"
DEFAULT_CONTROL_PORT = 8483

# Shared secret that the rendezvous service requires when it is set.
TOKEN_ENV = "XLOOP_MULTIHOST_TOKEN"

# First slice-builder port of torch_tpu on each host, as in
# `torch.tpu.distributed`.
DEFAULT_SLICEBUILDER_BASE_PORT = 8070

# Extra time a gather waits beyond the lease timeout, so that a host that
# waited the whole lease timeout can still report BUSY.
_GATHER_MARGIN_SEC = 30.0

_CONNECT_RETRY_SEC = 0.5

# How long a client waits for a socket beyond the time the coordinator may
# take to answer.
_SOCKET_TIMEOUT_MARGIN_SEC = 10.0

# How long a rendezvous of the session waits for the other hosts by default.
_DEFAULT_RENDEZVOUS_TIMEOUT_SEC = 600.0
# What a host that cannot resolve the coordinator should check.
_UNRESOLVED_HOST_HINT = (
    "Check TPU_WORKER_HOSTNAMES or the worker-network-endpoints metadata, or"
    " pass --coordinator_address"
)
_METADATA_TIMEOUT_SEC = 2.0
_METADATA_URL = "http://{host}/computeMetadata/v1/instance/attributes/{key}"
# A metadata attribute is small. A larger reply is not from the server.
_MAX_METADATA_BYTES = 1 << 20
# `GCE_METADATA_IP`: a host name or IPv4 address, or a bracketed IPv6
# address, with an optional port.
_METADATA_HOST = re.compile(
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])"
    r"(?::[0-9]{1,5})?"
)

# One JSON request or response per line. Larger messages are refused, so that
# a stray client cannot make the coordinator hold a large buffer.
_MAX_MESSAGE_BYTES = 16 << 20
# How long the rendezvous service waits for a whole request line, which can
# hold up to `_MAX_MESSAGE_BYTES`.
_READ_TIMEOUT_SEC = 30.0
# How long the rendezvous service waits for the next bytes of a request. A
# peer that connects and stops sending holds a thread of the service, and
# delays `ControlServer.close`, for at most this long.
_READ_IDLE_TIMEOUT_SEC = 5.0
# The most bytes that one `recv` of a control message asks for.
_RECV_CHUNK_BYTES = 1 << 16
# How many connections may wait for the rendezvous service to accept them.
# All hosts of a large slice connect at the same moment, and the default of 5
# makes some of them fail at once on a host that drops connections when the
# accept queue overflows (tcp_abort_on_overflow).
_REQUEST_QUEUE_SIZE = 128
# How long the rendezvous service may take to send an answer. A peer that
# does not read its answer must not hold a thread of the service.
_WRITE_TIMEOUT_SEC = 30.0
# The reason that a host gives when it stops the run is cut to this length.
_MAX_ABORT_REASON_CHARS = 1000

# A run whose hosts are all this machine rendezvous over a Unix socket in a
# directory that only this user can enter. `sun_path` holds 108 bytes on
# Linux and 104 on macOS.
_SOCKET_DIR_PREFIX = "xloop-"
_MAX_UNIX_PATH_BYTES = 100
_UNIX_FALLBACK_DIR = "/tmp"


MetadataReader = Callable[[str], str | None]

# A window reader with the signature of `trace_timing_lib.read_window_timing`.
HostReader = Callable[..., Any]

# A value that `json.dumps` accepts.
Json = Any


class Lease(Protocol):
  """Chips that a host holds for one task."""

  def release(self) -> None:
    """Gives the chips back. Safe to call twice."""


class MultihostError(RuntimeError):
  """The hosts of a multi-host run cannot agree or cannot be reached."""


class ControlTimeoutError(MultihostError):
  """Some hosts did not reach a rendezvous point in time.

  Attributes:
    missing: The ranks that did not arrive, when the coordinator knows them.
  """

  def __init__(self, message: str, missing: Sequence[int] = ()) -> None:
    """Initializes the instance.

    Args:
      message: What went wrong.
      missing: The ranks that did not arrive, when they are known.
    """
    super().__init__(message)
    self.missing = tuple(missing)


class RunAbortedError(MultihostError):
  """Another host stopped the run, so this host stops too.

  Attributes:
    rank: The rank of the host that stopped the run.
  """

  def __init__(self, message: str, rank: int) -> None:
    """Initializes the instance.

    Args:
      message: What went wrong, with the reason the other host gave.
      rank: The rank of the host that stopped the run.
    """
    super().__init__(message)
    self.rank = rank


class GroupBusyError(MultihostError):
  """Not every host got its chips, so no host runs the item.

  The run is busy, not broken: the same request can succeed later.

  Attributes:
    busy_ranks: The ranks that got no chips before the lease timeout.
    missing_ranks: The ranks that did not report in time.
  """

  def __init__(
      self,
      message: str,
      busy_ranks: Sequence[int] = (),
      missing_ranks: Sequence[int] = (),
  ) -> None:
    """Initializes the instance.

    Args:
      message: Why no host runs the item.
      busy_ranks: The ranks that got no chips before the lease timeout.
      missing_ranks: The ranks that did not report in time.
    """
    super().__init__(message)
    self.busy_ranks = tuple(busy_ranks)
    self.missing_ranks = tuple(missing_ranks)

  def to_dict(self) -> dict[str, Any]:
    """Returns the error as a JSON-friendly record."""
    return {
        "reason": str(self),
        "busy_ranks": list(self.busy_ranks),
        "missing_ranks": list(self.missing_ranks),
    }


@dataclasses.dataclass(frozen=True)
class Cluster:
  """The place of this host in a multi-host run.

  Attributes:
    process_id: The rank of this host over all slices, `0..num_processes-1`.
    num_processes: The number of hosts over all slices.
    coordinator_host: The host name or address of rank 0.
    hostnames: The hosts of this slice, by worker id.
    slice_id: The slice of this host.
    num_slices: The number of slices.
    source: Where the values came from, for logs and reports.
  """

  process_id: int
  num_processes: int
  coordinator_host: str
  hostnames: tuple[str, ...] = ()
  slice_id: int = 0
  num_slices: int = 1
  source: str = ""

  @property
  def is_coordinator(self) -> bool:
    """Whether this host is rank 0, which merges the traces."""
    return self.process_id == 0

  @property
  def hosts_per_slice(self) -> int:
    """The number of hosts in each slice."""
    return max(self.num_processes // max(self.num_slices, 1), 1)

  def to_dict(self) -> dict[str, Any]:
    """Returns the cluster as a JSON-friendly record."""
    return dataclasses.asdict(self)


def _split_hosts(raw: str) -> tuple[str, ...]:
  """Parses a comma-separated host list, dropping ports and empty parts."""
  hosts = []
  for part in raw.split(","):
    part = part.strip()
    if not part:
      continue
    try:
      # A bare IP address, IPv6 included, is a host as it is.
      hosts.append(str(ipaddress.ip_address(part)))
      continue
    except ValueError:
      pass
    # `worker-network-endpoints` uses `name:id:ip`. The address is the rest
    # after the id, and may itself be an IPv6 address. Cloud TPU VMs can
    # give `unknown` for both the name and the id, so neither is checked:
    # the rank is the position in the list.
    pieces = part.split(":")
    if not part.startswith("[") and len(pieces) >= 3 and pieces[2]:
      hosts.append(_host_of(":".join(pieces[2:])))
    else:
      hosts.append(_host_of(part))
  return tuple(hosts)


def _can_be_host(host: str) -> bool:
  """Whether `host` can name a host: an IP address, or a name without colons.

  A name with a colon that is not an IPv6 address is a host list entry that
  was not parsed, such as `name:id:address`. No resolver accepts it.

  Args:
    host: The host, without brackets or a port.

  Returns:
    True if `host` has no colon or is an IP address.
  """
  if ":" not in host:
    return True
  try:
    ipaddress.ip_address(host)
  except ValueError:
    return False
  return True


def join_timeout_sec(lease_timeout_sec: float) -> float:
  """Returns how long the hosts wait for each other when a run starts.

  The join comes before the first chip lease. It waits as long as the first
  rendezvous of a run waited before there was a join: the lease timeout plus
  the report margin of `group_lease`, and at least the default rendezvous
  timeout. So a host that starts late, or that waits for its chips, does not
  fail where it did not fail before.

  Args:
    lease_timeout_sec: The lease timeout of the run.
  """
  return max(
      _DEFAULT_RENDEZVOUS_TIMEOUT_SEC, lease_timeout_sec + _GATHER_MARGIN_SEC
  )


def _split_host_port(address: str) -> tuple[str, str]:
  """Splits an address into its host and its port.

  Accepts `host`, `host:port`, `[ipv6]`, `[ipv6]:port` and a bare IPv6
  address, which has more than one colon and so no port.

  Args:
    address: The address.

  Returns:
    The host, without brackets, and the port digits, or "" if there is no
    port.
  """
  address = address.strip()
  if address.startswith("["):
    host, bracket, rest = address[1:].partition("]")
    if not bracket:
      return address, ""
    port = rest.removeprefix(":") if rest.startswith(":") else ""
    return host, port if port.isdigit() else ""
  if address.count(":") == 1:
    host, _, port = address.partition(":")
    if port.isdigit():
      return host, port
  return address, ""


def _join_host_port(host: str, port: int) -> str:
  """Returns `host:port`, with brackets around an IPv6 host."""
  return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _host_of(address: str) -> str:
  """Returns the host part of an address. See `_split_host_port`."""
  return _split_host_port(address)[0]


def _is_loopback(host: str) -> bool:
  """Whether `host` names this machine only: `localhost` or a loopback IP."""
  if host == "localhost":
    return True
  try:
    return ipaddress.ip_address(host.strip("[]")).is_loopback
  except ValueError:
    return False


def _token_matches(sent: Any, expected: str) -> bool:
  """Compares a request's token with the service's in constant time."""
  return isinstance(sent, str) and hmac.compare_digest(
      sent.encode("utf-8"), expected.encode("utf-8")
  )


def gce_metadata_reader(environ: Mapping[str, str]) -> MetadataReader:
  """Returns a reader of GCE instance attributes, as libtpu reads them.

  Args:
    environ: The environment. `TPU_SKIP_MDS_QUERY` turns the reader off, as it
      turns off libtpu's reads. `GCE_METADATA_IP` overrides the server.

  Returns:
    A function from an attribute name to its value, or to None if the server
    has no such attribute or cannot be reached.
  """
  if environ.get("TPU_SKIP_MDS_QUERY") is not None:
    return lambda key: None
  host = environ.get("GCE_METADATA_IP", "metadata.google.internal")
  if not _METADATA_HOST.fullmatch(host):
    logging.warning("Not reading GCE metadata: bad GCE_METADATA_IP %r", host)
    return lambda key: None
  # The metadata server is on the local network: a proxy must not see the
  # requests.
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

  def read(key: str) -> str | None:
    request = urllib.request.Request(
        _METADATA_URL.format(host=host, key=key),
        headers={"Metadata-Flavor": "Google"},
    )
    try:
      with opener.open(request, timeout=_METADATA_TIMEOUT_SEC) as response:
        body = response.read(_MAX_METADATA_BYTES + 1)
    except (urllib.error.URLError, OSError, ValueError):
      return None
    if len(body) > _MAX_METADATA_BYTES:
      return None
    try:
      return body.decode("utf-8")
    except UnicodeDecodeError:
      return None

  return read


def _tpu_env_value(metadata: MetadataReader, key: str) -> str | None:
  """Reads one key out of the `tpu-env` metadata YAML."""
  raw = metadata("tpu-env")
  if not raw:
    return None
  for line in raw.splitlines():
    name, separator, value = line.partition(":")
    if separator and name.strip() == key:
      return value.strip().strip("'\"")
  return None


def _platform_value(
    environ: Mapping[str, str],
    metadata: MetadataReader,
    key: str,
) -> str | None:
  """Reads a slice variable from the environment, else from `tpu-env`."""
  value = environ.get(key, "").strip()
  if value:
    return value
  return _tpu_env_value(metadata, key)


def _int_or_none(value: str | None, name: str) -> int | None:
  if value is None or not value.strip():
    return None
  try:
    return int(value)
  except ValueError as e:
    raise MultihostError(f"{name}={value!r} is not an integer") from e


def _resolve_hostnames(
    environ: Mapping[str, str], metadata: MetadataReader
) -> tuple[tuple[str, ...], str]:
  """Finds the hosts of this slice, by worker id.

  Args:
    environ: The environment.
    metadata: Reads GCE instance attributes.

  Returns:
    The host names, and where they came from: "env", "metadata" or "".
  """
  raw = (
      environ.get("TPU_WORKER_HOSTNAMES", "").strip()
      or environ.get("TPU_PROCESS_ADDRESSES", "").strip()
  )
  if raw:
    return _split_hosts(raw), "env"
  raw = _tpu_env_value(metadata, "TPU_WORKER_HOSTNAMES") or ""
  raw = raw or metadata("worker-network-endpoints") or ""
  return _split_hosts(raw), "metadata" if raw else ""


def _resolve_worker_id(
    environ: Mapping[str, str], metadata: MetadataReader
) -> int | None:
  """Returns the worker id of this host within its slice, or None if unknown."""
  return _int_or_none(
      environ.get("TPU_WORKER_ID")
      or environ.get("CLOUD_TPU_TASK_ID")
      or environ.get("JOB_COMPLETION_INDEX")
      or _tpu_env_value(metadata, "TPU_WORKER_ID")
      or metadata("agent-worker-number"),
      "TPU_WORKER_ID",
  )


def _resolve_coordinator_host(
    coordinator_address: str,
    megascale_coordinator: str | None,
    hostnames: Sequence[str],
) -> str:
  """Returns the host of rank 0.

  Args:
    coordinator_address: `host[:port]` from the command line, or "".
    megascale_coordinator: `MEGASCALE_COORDINATOR_ADDRESS`, or None if unset.
    hostnames: The hosts of this slice.

  Returns:
    The host name or address.

  Raises:
    MultihostError: If none of the three gives a host.
  """
  if coordinator_address:
    return _host_of(coordinator_address)
  if megascale_coordinator:
    return _host_of(megascale_coordinator)
  if hostnames:
    return hostnames[0]
  raise MultihostError(
      "cannot find the coordinator host: set TPU_WORKER_HOSTNAMES or pass"
      " --coordinator_address"
  )


def resolve_cluster(
    environ: Mapping[str, str] | None = None,
    *,
    coordinator_address: str = "",
    process_id: int | None = None,
    num_processes: int | None = None,
    metadata: MetadataReader | None = None,
) -> Cluster:
  """Finds the place of this host in a multi-host run.

  Explicit arguments win. Otherwise the values come from, in order:

    * GKE (Indexed Job or JobSet): `TPU_WORKER_ID` and `TPU_WORKER_HOSTNAMES`
      from the TPU webhook, `JOB_COMPLETION_INDEX` as a worker id fallback.
    * TPU VM: the same names in the `tpu-env` metadata, else the
      `agent-worker-number` and `worker-network-endpoints` attributes.
    * Several slices: `MEGASCALE_NUM_SLICES`, `MEGASCALE_SLICE_ID` and
      `MEGASCALE_COORDINATOR_ADDRESS`, from the environment or `tpu-env`.

  The rank over all slices is `worker_id + slice_id * hosts_per_slice`, and
  the coordinator is the Megascale coordinator, else the first host of the
  slice. JAX uses the same rules.

  Args:
    environ: The environment. Defaults to `os.environ`.
    coordinator_address: `host[:port]` of rank 0, overriding the platform. Only
      the host is used here. The port, if any, is the control port.
    process_id: The rank of this host, overriding the platform.
    num_processes: The number of hosts, overriding the platform.
    metadata: Reads GCE instance attributes. Defaults to the metadata server.

  Returns:
    The cluster.

  Raises:
    MultihostError: If the rank, the host count or the coordinator cannot be
      found, or if they do not fit together.
  """
  if environ is None:
    environ = os.environ
  # Each attribute is fetched at most once.
  read = functools.cache(metadata or gce_metadata_reader(environ))
  hostnames, hosts_source = _resolve_hostnames(environ, read)
  sources = [hosts_source] if hosts_source else []
  worker_id = _resolve_worker_id(environ, read)
  num_slices = (
      _int_or_none(
          _platform_value(environ, read, "MEGASCALE_NUM_SLICES"),
          "MEGASCALE_NUM_SLICES",
      )
      or 1
  )
  slice_id = (
      _int_or_none(
          _platform_value(environ, read, "MEGASCALE_SLICE_ID"),
          "MEGASCALE_SLICE_ID",
      )
      or 0
  )
  if num_slices > 1:
    sources.append("megascale")

  if num_processes is None:
    if not hostnames:
      raise MultihostError(
          "cannot find the hosts of the slice: set TPU_WORKER_HOSTNAMES, run"
          " on a TPU VM with metadata, or pass --num_processes"
      )
    num_processes = len(hostnames) * num_slices
  if process_id is None:
    if worker_id is None:
      raise MultihostError(
          "cannot find the rank of this host: set TPU_WORKER_ID, run on a TPU"
          " VM with metadata, or pass --process_id"
      )
    process_id = worker_id + slice_id * max(num_processes // num_slices, 1)
  else:
    sources.append("flags")
  coordinator_host = _resolve_coordinator_host(
      coordinator_address,
      _platform_value(environ, read, "MEGASCALE_COORDINATOR_ADDRESS"),
      hostnames,
  )

  if num_processes < 1 or not 0 <= process_id < num_processes:
    raise MultihostError(
        f"process id {process_id} is outside 0..{num_processes - 1}"
    )
  if num_processes % num_slices:
    raise MultihostError(
        f"{num_processes} hosts cannot be split into {num_slices} slices"
    )
  return Cluster(
      process_id=process_id,
      num_processes=num_processes,
      coordinator_host=coordinator_host,
      hostnames=hostnames,
      slice_id=slice_id,
      num_slices=num_slices,
      source="+".join(sources),
  )


def control_port_from_env(
    environ: Mapping[str, str] | None = None, coordinator_address: str = ""
) -> int:
  """Returns the port of the rendezvous service.

  Args:
    environ: The environment. Defaults to `os.environ`.
    coordinator_address: `host:port`, whose port wins when it is given.

  Returns:
    The port.
  """
  if environ is None:
    environ = os.environ
  _, port = _split_host_port(coordinator_address)
  if port:
    return int(port)
  raw = environ.get(CONTROL_PORT_ENV, "").strip()
  return int(raw) if raw.isdigit() else DEFAULT_CONTROL_PORT


def pick_free_ports(count: int) -> list[int]:
  """Returns `count` distinct TCP ports that are free on this host now.

  Every probe socket stays open until all ports are picked, so the system
  cannot give the same port twice.

  Args:
    count: How many ports to pick.

  Returns:
    The ports, all different.
  """
  with contextlib.ExitStack() as stack:
    ports = []
    for _ in range(count):
      probe = stack.enter_context(_bound_probe())
      ports.append(probe.getsockname()[1])
  return ports


def _bound_probe() -> socket.socket:
  """Returns a TCP socket bound to a free port of every interface.

  The socket is IPv6 with IPv4 too where the host allows it, so the port is
  free for both. Otherwise it is IPv4.
  """
  if socket.has_ipv6:
    try:
      probe = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    except OSError:
      pass
    else:
      try:
        probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        probe.bind(("::", 0))
        return probe
      except OSError:
        probe.close()
  probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  probe.bind(("", 0))
  return probe


def pick_free_port() -> int:
  """Returns a TCP port that is free on this host now.

  To pick several ports, use `pick_free_ports`. Separate calls of this
  function can return the same port.
  """
  return pick_free_ports(1)[0]


# --- Rendezvous service ------------------------------------------------------


# How many finished gathers the rendezvous service remembers. A rank that
# sends its request again after the gather finished gets the same answer.
# Older finished gathers are forgotten, so the map stays bounded.
_FINISHED_GATHERS_KEPT = 256


class _GatherState:
  """The values that the ranks posted under one key.

  Attributes:
    values: The value of each rank that posted, keyed by rank.
    failure: The answer of every rank once the gather failed, else None.
  """

  def __init__(self) -> None:
    self.values: dict[int, Any] = {}
    self.failure: dict[str, Any] | None = None


def _read_line(
    sock: socket.socket,
    deadline: float,
    limit: int,
    idle_timeout_sec: float | None = None,
) -> bytes:
  """Reads one line from `sock`, all of it before `deadline`.

  A socket timeout starts again at every read, so a peer that sends one byte
  at a time could hold the connection for as long as it likes. The deadline
  bounds the whole line. Each connection carries one message, so the bytes
  after the newline are dropped.

  Args:
    sock: A connected socket.
    deadline: A `time.monotonic` value.
    limit: The longest line accepted, without its newline.
    idle_timeout_sec: How long to wait for the next bytes, or None to wait until
      the deadline.

  Returns:
    The line with its newline. Without a newline: what the peer sent before
    it closed the connection, or more than `limit` bytes.

  Raises:
    TimeoutError: If no full line came before the deadline, or no bytes came
      for `idle_timeout_sec`.
    OSError: If the connection fails.
  """
  chunks: list[bytes] = []
  size = 0
  while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      raise TimeoutError("no full message line before the deadline")
    if idle_timeout_sec is not None:
      remaining = min(remaining, idle_timeout_sec)
    sock.settimeout(remaining)
    chunk = sock.recv(min(_RECV_CHUNK_BYTES, limit + 1 - size))
    if not chunk:
      return b"".join(chunks)
    chunks.append(chunk)
    size += len(chunk)
    end = chunk.find(b"\n")
    if end >= 0:
      chunks[-1] = chunk[: end + 1]
      return b"".join(chunks)
    if size > limit:
      return b"".join(chunks)


def _timeout_or_none(raw: Any) -> float | None:
  """Returns `raw` as a finite timeout of 0 or more seconds, else None."""
  if isinstance(raw, bool) or not isinstance(raw, (int, float)):
    return None
  timeout_sec = float(raw)
  if not math.isfinite(timeout_sec) or timeout_sec < 0:
    return None
  return timeout_sec


class _ControlHandler(socketserver.StreamRequestHandler):
  """Serves one request: a gather of one value from every rank."""

  def handle(self) -> None:
    owner = cast(
        _ThreadingControlServer | _UnixControlServer, self.server
    ).owner
    owner.begin_request()
    try:
      # A peer that connects and sends nothing, or sends slowly, must not
      # hold the service: it counts as a request in flight, which `close`
      # waits for.
      try:
        line = _read_line(
            self.request,
            time.monotonic() + _READ_TIMEOUT_SEC,
            _MAX_MESSAGE_BYTES,
            idle_timeout_sec=_READ_IDLE_TIMEOUT_SEC,
        )
      except OSError:  # Includes the read deadline.
        return
      if not line or len(line) > _MAX_MESSAGE_BYTES:
        return
      # The gather may wait long for other ranks, and the answer goes back
      # after it.
      self.request.settimeout(None)
      try:
        request = json.loads(line)
      except (json.JSONDecodeError, UnicodeDecodeError):
        request = None
      if not isinstance(request, dict):
        self._reply({"ok": False, "error": "malformed request"})
        return
      self._reply(owner.serve(request))
    finally:
      owner.end_request()

  def _reply(self, response: Mapping[str, Any]) -> None:
    try:
      # Bounds the whole answer: `sendall` does not restart the timeout.
      self.request.settimeout(_WRITE_TIMEOUT_SEC)
      self.wfile.write(json.dumps(response).encode("utf-8") + b"\n")
    except OSError as e:
      logger.warning("cannot answer a control request: %s", e)


class _ThreadingControlServer(socketserver.ThreadingTCPServer):
  """The TCP server of `ControlServer`, in one address family."""

  daemon_threads = True
  allow_reuse_address = True
  request_queue_size = _REQUEST_QUEUE_SIZE
  owner: ControlServer

  def __init__(
      self,
      address: tuple[str, int],
      family: socket.AddressFamily,
      dual_stack: bool,
  ) -> None:
    """Binds the server and starts to listen.

    Args:
      address: The (host, port) to bind.
      family: `socket.AF_INET` or `socket.AF_INET6`.
      dual_stack: For `AF_INET6`, whether to take IPv4 connections too.
    """
    self.address_family = family
    self._dual_stack = dual_stack
    super().__init__(address, _ControlHandler, bind_and_activate=True)

  def server_bind(self) -> None:
    if self._dual_stack:
      self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    super().server_bind()


class _UnixControlServer(socketserver.ThreadingUnixStreamServer):
  """The server of `ControlServer` on a Unix socket."""

  daemon_threads = True
  request_queue_size = _REQUEST_QUEUE_SIZE
  owner: ControlServer


def _bind_unix_control_server(path: str) -> _UnixControlServer:
  """Binds the service to a Unix socket at `path` that only its user can use.

  A socket file that no service answers on, left by a run that stopped
  without cleanup, is removed first.

  Args:
    path: The path of the socket, in a directory of this user.

  Returns:
    The server.

  Raises:
    OSError: If another service answers on `path`, or `path` exists and is
      not a socket.
  """
  try:
    info = os.lstat(path)
  except FileNotFoundError:
    pass
  else:
    if not stat.S_ISSOCK(info.st_mode):
      raise OSError(errno.EEXIST, f"{path} exists and is not a socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
      probe.settimeout(1.0)
      try:
        probe.connect(path)
      except OSError:
        os.unlink(path)
      else:
        raise OSError(errno.EADDRINUSE, f"another service answers on {path}")
  server = _UnixControlServer(path, _ControlHandler)
  os.chmod(path, 0o600)
  return server


def _ensure_private_dir(directory: str) -> None:
  """Creates `directory` for this user only, or checks that it is so.

  Args:
    directory: The directory.

  Raises:
    MultihostError: If the directory is a link, belongs to another user, or
      other users can enter it.
  """
  os.makedirs(directory, mode=0o700, exist_ok=True)
  info = os.lstat(directory)
  if (
      not stat.S_ISDIR(info.st_mode)
      or info.st_uid != os.getuid()
      or info.st_mode & 0o077
  ):
    raise MultihostError(
        f"{directory} must be a directory of this user that no other user"
        " can enter"
    )


def _private_socket_path(
    run_id: str, port: int, environ: Mapping[str, str]
) -> str:
  """Returns the rendezvous socket of a run whose hosts are all this machine.

  Every process of the run computes the same path: it depends on the run,
  the control port, the user and the environment. So every process of the
  run must run as the same user and see the same `XDG_RUNTIME_DIR`, or, when
  that is unset, the same temporary directory (`TMPDIR`). Only processes of
  this user can connect, unlike a loopback TCP port, which every user of the
  machine can reach.

  Args:
    run_id: The name of the run, the same in every process.
    port: The control port, the same in every process.
    environ: The environment: `XDG_RUNTIME_DIR` when it is set, else the
      temporary directory.

  Returns:
    The path. Its directory exists and belongs to this user only.

  Raises:
    MultihostError: If the directory is not private to this user.
  """
  # The hash of the whole name keeps apart two runs whose names only differ
  # after the part that fits in the path.
  digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
  name = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)[:24]
  file_name = f"{name}-{digest}-{port}.sock"
  user_dir = f"{_SOCKET_DIR_PREFIX}{os.getuid()}"
  base = environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
  path = os.path.join(base, user_dir, file_name)
  if len(os.fsencode(path)) > _MAX_UNIX_PATH_BYTES:
    path = os.path.join(_UNIX_FALLBACK_DIR, user_dir, file_name)
  _ensure_private_dir(os.path.dirname(path))
  return path


# Bind hosts that mean every interface of the host.
_ANY_HOSTS = frozenset({"", "::", "0.0.0.0"})


def _bind_candidates(
    bind_host: str,
) -> list[tuple[socket.AddressFamily, str, bool]]:
  """Returns the ways to bind `bind_host`, best first.

  Args:
    bind_host: An address or host name to bind. "" or "::" mean every
      interface: IPv6 with IPv4 too where the host allows it, else IPv4.
        "0.0.0.0" means every IPv4 interface.

  Returns:
    (address family, host, dual stack) tuples.

  Raises:
    OSError: If a host name does not resolve.
  """
  host = bind_host.strip("[]")
  if host in ("", "::"):
    candidates = [(socket.AF_INET, "", False)]
    if socket.has_ipv6:
      candidates.insert(0, (socket.AF_INET6, "::", True))
    return candidates
  try:
    ip = ipaddress.ip_address(host)
  except ValueError:
    pass
  else:
    family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
    return [(family, host, False)]
  candidates = []
  for family, _, _, _, address in socket.getaddrinfo(
      host, None, type=socket.SOCK_STREAM
  ):
    candidate = (socket.AddressFamily(family), str(address[0]), False)
    if candidate not in candidates:
      candidates.append(candidate)
  return candidates


def _bind_control_server(
    bind_host: str, port: int
) -> tuple[_ThreadingControlServer, str]:
  """Binds the TCP server of `ControlServer`. See `_bind_candidates`.

  Args:
    bind_host: The address or host name to bind.
    port: The port to listen on. 0 picks a free one.

  Returns:
    The server, and the host that it bound.

  Raises:
    OSError: If no way to bind `bind_host` works.
  """
  candidates = _bind_candidates(bind_host)
  error: OSError = OSError(f"no address to bind for {bind_host!r}")
  for family, host, dual_stack in candidates:
    try:
      return _ThreadingControlServer((host, port), family, dual_stack), host
    except OSError as e:
      # A port in use stays in use in the other families. Any other error may
      # be a family that the host lacks, so the next way is tried.
      if e.errno == errno.EADDRINUSE:
        raise
      logger.info("cannot bind %r in family %s: %s", host, family.name, e)
      error = e
  raise error


class ControlServer:
  """The rendezvous service that rank 0 runs for the engine processes.

  Every rank posts one JSON value under a key and waits until all ranks have
  posted under that key. Then each gets the list of values, indexed by rank.
  A barrier is a gather whose values are ignored.

  The engine on rank 0 must not exit while other ranks still wait for an
  answer, so `close` waits for the requests in flight. End a run with a
  barrier, so that every rank has its last answer before rank 0 closes.
  """

  def __init__(
      self,
      world_size: int,
      port: int = 0,
      bind_host: str = "",
      token: str = "",
      unix_path: str = "",
  ) -> None:
    """Initializes the service. Call `start` to accept connections.

    Args:
      world_size: The number of ranks.
      port: The port to listen on. 0 picks a free one.
      bind_host: The address to bind: an IPv4 or IPv6 address, or a host name.
        Empty means all interfaces, IPv6 and IPv4.
      token: A shared secret that every request must carry, or "" for none.
      unix_path: A Unix socket to listen on instead of `bind_host` and `port`,
        or "". See `_private_socket_path`.

    Raises:
      OSError: If no address of `bind_host` can be bound, or another service
        answers on `unix_path`.
    """
    self._world_size = world_size
    self._unix_path = unix_path
    self._unix_port = port
    self._token = token
    self._lock = threading.Condition()
    # Gathers that wait for ranks.
    self._gathers: dict[str, _GatherState] = {}
    # Gathers that finished or failed, oldest first.
    self._finished: collections.OrderedDict[str, _GatherState] = (
        collections.OrderedDict()
    )
    self._server: _ThreadingControlServer | _UnixControlServer
    if unix_path:
      self._server = _bind_unix_control_server(unix_path)
      self.local_host = ""
    else:
      self._server, host = _bind_control_server(bind_host, port)
      # Rank 0 talks to its own service on this address: the loopback
      # address for every interface, which also reaches an IPv6 service that
      # takes IPv4.
      self.local_host = (
          "127.0.0.1" if bind_host.strip("[]") in _ANY_HOSTS else host
      )
    self._server.owner = self
    self._thread: threading.Thread | None = None
    self._closed = False
    self._in_flight = 0
    # The answer of every request once a rank stopped the run, else None.
    self._abort: dict[str, Any] | None = None

  @property
  def port(self) -> int:
    """The port that the service listens on, or the given one on a socket."""
    if self._unix_path:
      return self._unix_port
    return cast(tuple[str, int], self._server.server_address)[1]

  def start(self) -> None:
    """Starts serving in a background thread."""
    self._thread = threading.Thread(
        target=self._server.serve_forever, name="xloop-control", daemon=True
    )
    self._thread.start()

  def begin_request(self) -> None:
    """Counts a request in flight."""
    with self._lock:
      self._in_flight += 1

  def end_request(self) -> None:
    """Counts a request done, after its answer is sent."""
    with self._lock:
      self._in_flight -= 1
      self._lock.notify_all()

  def close(self, drain_timeout_sec: float = 10.0) -> None:
    """Stops serving. Safe to call twice.

    Requests that wait for missing ranks get an error at once. Requests whose
    answer is ready get up to `drain_timeout_sec` to send it.

    Args:
      drain_timeout_sec: How long to wait for the requests in flight.
    """
    with self._lock:
      if self._closed:
        return
      self._closed = True
      self._lock.notify_all()
      deadline = time.monotonic() + drain_timeout_sec
      while self._in_flight and time.monotonic() < deadline:
        self._lock.wait(max(deadline - time.monotonic(), 0.0))
    if self._thread is not None:
      self._server.shutdown()
      self._thread.join()
    self._server.server_close()
    if self._unix_path:
      with contextlib.suppress(FileNotFoundError):
        os.unlink(self._unix_path)

  def serve(self, request: Mapping[str, Any]) -> dict[str, Any]:
    """Handles one gather request, blocking until it completes or times out.

    When one rank times out, the whole gather fails: the ranks that wait get
    the same failure at once, and so do ranks that arrive later. No rank can
    get `ok: True` for a gather that another rank gave up on.

    Once a rank stops the run (`"op": "abort"`), every gather that waits, and
    every later request, gets the same failure at once.

    Args:
      request: A gather, `{"key", "rank", "value", "timeout_sec", "token"}`. An
        abort is `{"op": "abort", "rank", "reason", "token"}`.

    Returns:
      `{"ok": True, "values": [...]}`, `{"ok": False, "error", "missing"}`,
      or `{"ok": False, "error", "aborted_by"}` once a rank stopped the run.
      An abort request gets `{"ok": True}`.
    """
    if self._token and not _token_matches(request.get("token"), self._token):
      return {"ok": False, "error": "wrong token"}
    if request.get("op") == "abort":
      return self._record_abort(request)
    key = request.get("key")
    rank = request.get("rank")
    if (
        not isinstance(key, str)
        or not isinstance(rank, int)
        or isinstance(rank, bool)
    ):
      return {"ok": False, "error": "a request needs a key and a rank"}
    if not 0 <= rank < self._world_size:
      return {"ok": False, "error": f"rank {rank} is outside the world"}
    timeout_sec = _timeout_or_none(request.get("timeout_sec", 0.0))
    if timeout_sec is None:
      return {
          "ok": False,
          "error": (
              "timeout_sec must be a finite number of 0 or more, got"
              f" {request.get('timeout_sec')!r}"
          ),
      }
    deadline = time.monotonic() + timeout_sec
    with self._lock:
      if self._abort is not None:
        return dict(self._abort)
      state = self._finished.get(key)
      if state is None:
        state = self._gathers.setdefault(key, _GatherState())
        value = request.get("value")
        if rank in state.values and state.values[rank] != value:
          # The first value of a rank is kept: a later post of another value,
          # for example from a leftover process, fails. The same value again
          # is a client retry after a broken connection.
          return {
              "ok": False,
              "error": f"rank {rank} already posted another value for {key!r}",
          }
        state.values[rank] = value
        if len(state.values) == self._world_size:
          self._finish(key, state)
        self._lock.notify_all()
      while state.failure is None and len(state.values) < self._world_size:
        remaining = deadline - time.monotonic()
        if self._abort is not None:
          return dict(self._abort)
        if self._closed:
          return {"ok": False, "error": "the coordinator is shutting down"}
        if remaining <= 0:
          # This rank gives up, so the gather fails for every rank. Its value
          # is dropped, so that late ranks cannot complete the gather.
          missing = sorted(set(range(self._world_size)) - set(state.values))
          state.values.pop(rank, None)
          state.failure = {
              "ok": False,
              "error": (
                  f"rank {rank} timed out waiting for ranks {missing}, so"
                  " the gather failed"
              ),
              "missing": missing,
          }
          self._finish(key, state)
          self._lock.notify_all()
          break
        self._lock.wait(remaining)
      if state.failure is not None:
        return dict(state.failure)
      return {
          "ok": True,
          "values": [state.values[i] for i in range(self._world_size)],
      }

  def _record_abort(self, request: Mapping[str, Any]) -> dict[str, Any]:
    """Records that a rank stopped the run, and wakes every waiting gather.

    The first abort is kept: later ones change nothing.

    Args:
      request: `{"op": "abort", "rank", "reason"}`.

    Returns:
      `{"ok": True}`, or `{"ok": False, "error"}` for a bad rank.
    """
    rank = request.get("rank")
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or not 0 <= rank < self._world_size
    ):
      return {"ok": False, "error": f"an abort needs a rank, got {rank!r}"}
    reason = request.get("reason")
    if not isinstance(reason, str) or not reason:
      reason = "no reason given"
    with self._lock:
      if self._abort is None:
        self._abort = {
            "ok": False,
            "error": (
                f"rank {rank} stopped the run:"
                f" {reason[:_MAX_ABORT_REASON_CHARS]}"
            ),
            "aborted_by": rank,
        }
        self._lock.notify_all()
    return {"ok": True}

  def _finish(self, key: str, state: _GatherState) -> None:
    """Moves a gather to the bounded map of finished gathers.

    Call with the lock held.

    Args:
      key: The key of the gather.
      state: The gather, complete or failed.
    """
    self._gathers.pop(key, None)
    self._finished[key] = state
    while len(self._finished) > _FINISHED_GATHERS_KEPT:
      self._finished.popitem(last=False)


class ControlClient:
  """Talks to the rendezvous service of rank 0.

  Attributes:
    host: The coordinator host.
    port: The port of the rendezvous service.
    rank: The rank of this process.
    world_size: The number of ranks.
    unix_path: The Unix socket of the service, or "" for TCP.
  """

  def __init__(
      self,
      host: str,
      port: int,
      rank: int,
      world_size: int,
      token: str = "",
      unix_path: str = "",
  ) -> None:
    """Initializes the client.

    Args:
      host: The coordinator host.
      port: The port of the rendezvous service.
      rank: The rank of this process.
      world_size: The number of ranks.
      token: The shared secret, or "" for none.
      unix_path: The Unix socket of the service, used instead of `host` and
        `port`, or "".
    """
    self.host = host
    self.port = port
    self.rank = rank
    self.world_size = world_size
    self.unix_path = unix_path
    self._token = token
    # Whether the service has answered this client once. After that, a
    # refused connection means that the service has closed, not that it has
    # not started yet.
    self._reached = False

  def gather(self, key: str, value: Json, timeout_sec: float) -> list[Json]:
    """Posts `value` under `key` and returns the values of all ranks.

    Connects again until the deadline if the service is not up yet, since the
    hosts of a slice do not start at the same moment. Once the service has
    answered this client, a refused connection fails at once instead: rank 0
    has closed the service because the run stopped, and no other host will
    answer.

    Args:
      key: A name that every rank uses for this rendezvous point, once.
      value: A value that `json.dumps` accepts.
      timeout_sec: How long to wait for the service and for all ranks.

    Returns:
      The value of each rank, indexed by rank.

    Raises:
      ControlTimeoutError: If not every rank posted before the deadline.
      RunAbortedError: If a rank stopped the run.
      MultihostError: If the service refuses the request, or has closed
        after it answered this client.
    """
    deadline = time.monotonic() + timeout_sec
    request = {
        "key": key,
        "rank": self.rank,
        "value": value,
        "token": self._token,
    }
    last_error: Exception | None = None
    while True:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        hint = (
            f". {_UNRESOLVED_HOST_HINT}"
            if isinstance(last_error, socket.gaierror)
            else ""
        )
        raise ControlTimeoutError(
            f"cannot reach the coordinator {self._address()} for"
            f" {key!r} within {timeout_sec:g}s: {last_error}{hint}"
        )
      try:
        response = self._send({**request, "timeout_sec": remaining})
      except socket.gaierror as e:
        # A host name can resolve late, for example the DNS name of a
        # headless service whose first pod is still starting. A name that
        # still holds a colon and is not an IP address cannot be a host.
        if not self.unix_path and not _can_be_host(self.host):
          raise MultihostError(
              f"{key!r}: cannot resolve the coordinator host {self.host!r}"
              f" ({e}). {_UNRESOLVED_HOST_HINT}"
          ) from e
        last_error = e
        time.sleep(min(_CONNECT_RETRY_SEC, max(remaining, 0.0)))
        continue
      except (ConnectionRefusedError, FileNotFoundError) as e:
        if self._reached:
          raise MultihostError(
              f"{key!r}: the coordinator {self._address()} is gone ({e}):"
              " rank 0 stopped the run or failed"
          ) from e
        last_error = e
        time.sleep(min(_CONNECT_RETRY_SEC, max(remaining, 0.0)))
        continue
      except OSError as e:
        last_error = e
        time.sleep(min(_CONNECT_RETRY_SEC, max(remaining, 0.0)))
        continue
      if response.get("ok"):
        return list(response["values"])
      if (aborted_by := response.get("aborted_by")) is not None:
        raise RunAbortedError(
            f"{key!r}: {response.get('error')}", int(aborted_by)
        )
      if (missing := response.get("missing")) is not None:
        raise ControlTimeoutError(f"{key!r}: {response.get('error')}", missing)
      raise MultihostError(f"{key!r}: {response.get('error')}")

  def barrier(self, key: str, timeout_sec: float) -> None:
    """Waits until every rank reaches `key`.

    Args:
      key: The name of the barrier.
      timeout_sec: How long to wait.

    Raises:
      ControlTimeoutError: If not every rank arrived in time.
    """
    self.gather(key, None, timeout_sec)

  def abort(self, reason: str) -> bool:
    """Tells every rank to stop, so that none waits for its own timeout.

    It makes one attempt: a host that stops must not wait long for a
    coordinator that may be gone. The coordinator answers at once, so the
    attempt takes at most `_SOCKET_TIMEOUT_MARGIN_SEC`.

    Args:
      reason: Why this host stops. The other hosts see it in their error.

    Returns:
      Whether the coordinator recorded the request.
    """
    request = {
        "op": "abort",
        "rank": self.rank,
        "reason": reason[:_MAX_ABORT_REASON_CHARS],
        "token": self._token,
        "timeout_sec": 0.0,
    }
    try:
      response = self._send(request)
    except (OSError, MultihostError) as e:
      # This host stops anyway. The other hosts then wait for their own
      # timeouts, as before.
      logger.warning("cannot tell the other hosts to stop: %s", e)
      return False
    if not response.get("ok"):
      logger.warning(
          "the coordinator refused the abort: %s", response.get("error")
      )
      return False
    return True

  def _send(self, request: Mapping[str, Any]) -> dict[str, Any]:
    """Sends one request and reads its response.

    Args:
      request: The request, with its `timeout_sec`.

    Returns:
      The response.

    Raises:
      ConnectionError: If the coordinator closes the connection or answers
        with something that is not JSON, so that the caller connects again.
      MultihostError: If the response is JSON but not an object.
    """
    timeout = float(request["timeout_sec"]) + _SOCKET_TIMEOUT_MARGIN_SEC
    deadline = time.monotonic() + timeout
    with self._connect(timeout) as conn:
      conn.settimeout(max(deadline - time.monotonic(), 0.001))
      conn.sendall(json.dumps(request).encode("utf-8") + b"\n")
      line = _read_line(conn, deadline, _MAX_MESSAGE_BYTES)
    if not line:
      raise ConnectionError("the coordinator closed the connection")
    try:
      response = json.loads(line)
    except json.JSONDecodeError as e:
      raise ConnectionError(
          f"malformed response from the coordinator: {e}"
      ) from e
    if not isinstance(response, dict):
      raise MultihostError("malformed response from the coordinator")
    self._reached = True
    return response

  def _address(self) -> str:
    """Returns the address of the service, for messages."""
    return self.unix_path or f"{self.host}:{self.port}"

  def _connect(self, timeout: float) -> socket.socket:
    """Connects to the service.

    Args:
      timeout: How long the connection may take.

    Returns:
      The connected socket, with `timeout` set.

    Raises:
      OSError: If the service cannot be reached.
    """
    if not self.unix_path:
      return socket.create_connection((self.host, self.port), timeout)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
      conn.settimeout(timeout)
      conn.connect(self.unix_path)
    except OSError:
      conn.close()
      raise
    return conn


# --- Group lease -------------------------------------------------------------


@contextlib.contextmanager
def group_lease(
    client: ControlClient,
    acquire: Callable[[float], Lease],
    timeout_sec: float,
    key: str = "lease",
    busy_errors: tuple[type[BaseException], ...] = (
        chip_broker.NoCapacityError,
    ),
    report_margin_sec: float = _GATHER_MARGIN_SEC,
) -> Iterator[Lease]:
  """Leases the local chips on every host, or on none.

  Each host first tries to lease its chips, for up to `timeout_sec`. Then the
  hosts exchange the results. If any host is busy, or does not report within
  the timeout plus a margin, every host gives its chips back and raises
  `GroupBusyError`. All hosts see the same list, so they all decide the same.

  When `acquire` fails with an error that is not in `busy_errors`, this host
  still reports the failure to the other hosts, so that they give their chips
  back at once. Then it raises the error of `acquire`.

  Args:
    client: The rendezvous client of this host.
    acquire: Leases the local chips, waiting up to the given seconds.
    timeout_sec: The lease timeout.
    key: The rendezvous key. Use a new key for each lease of a run.
    busy_errors: The errors of `acquire` that mean "busy".
    report_margin_sec: How long past `timeout_sec` to wait for the reports of
      the other hosts.

  Returns:
    A context manager whose value is the local lease.

  Raises:
    GroupBusyError: If not every host got its chips.
    Exception: The error of `acquire` on this host, if it is not a busy error.
  """
  lease = None
  status: dict[str, Any] = {"status": "OK"}
  try:
    lease = acquire(timeout_sec)
  except busy_errors as e:
    status = {"status": "BUSY", "detail": str(e)}
  except Exception as e:
    # Tell the other hosts, so that they do not hold their chips until the
    # gather times out. A failed report must not hide the error of `acquire`.
    try:
      client.gather(
          key,
          {"status": "ERROR", "detail": f"{type(e).__name__}: {e}"},
          timeout_sec + report_margin_sec,
      )
    except MultihostError as report_error:
      logger.warning(
          "cannot report the lease error to the other hosts: %s",
          report_error,
      )
    raise

  def give_back() -> None:
    if lease is not None:
      lease.release()

  try:
    statuses = client.gather(key, status, timeout_sec + report_margin_sec)
  except ControlTimeoutError as e:
    give_back()
    raise GroupBusyError(
        f"not every host reported its lease in time: {e}",
        missing_ranks=e.missing,
    ) from e
  except BaseException:
    give_back()
    raise
  busy = [
      rank
      for rank, other in enumerate(statuses)
      if not isinstance(other, dict) or other.get("status") != "OK"
  ]
  # This host's own rank is in `busy` when it has no lease.
  if busy or lease is None:
    give_back()
    failed = {
        rank: other.get("detail", "")
        for rank, other in enumerate(statuses)
        if isinstance(other, dict) and other.get("status") == "ERROR"
    }
    message = f"hosts {busy} got no chips in time"
    if failed:
      message += f". Lease errors by host: {failed}"
    raise GroupBusyError(message, busy_ranks=busy)
  try:
    yield lease
  finally:
    give_back()


def multihost_lease_env(
    lease_env: Mapping[str, str | None],
) -> dict[str, str | None]:
  """Adapts a single-host lease environment for a multi-host child.

  A lease that runs on one host makes the host a single box: it sets bounds of
  one process and removes the slice variables. A multi-host child needs the
  slice variables that the platform set, so this drops those keys from the
  lease. The device selection and `ALLOW_MULTIPLE_LIBTPU_LOAD` stay.

  Args:
    lease_env: The environment of a lease. A None value removes a variable.

  Returns:
    The environment without the single-box keys.
  """
  return {
      name: value
      for name, value in lease_env.items()
      if not chip_broker.is_single_box_key(name)
  }


# The device count of a `MeshSpec`, also for callers of this module.
mesh_device_count = input_utils.mesh_device_count


# Bounds that a lease of part of a host sets. A whole-host lease leaves them
# to the platform, so that libtpu uses the topology of the host.
_SUB_HOST_BOUNDS_ENV_KEYS = (
    "TPU_PROCESS_BOUNDS",
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
)


def chips_to_lease(
    mesh_devices: int,
    chip_devices: int,
    local_chip_count: int,
    multihost: bool,
    num_processes: int = 1,
    allow_sub_host: bool = False,
) -> int:
  """Returns how many local chips one task leases.

  A process that holds more than one chip but not all chips of its host does
  not start on every platform: on a v6e-4 TPU VM, a process with 2 of the 4
  chips fails to open its inter-chip session. So, unless `allow_sub_host` is
  set, a task that needs more than one chip leases the whole host, and its
  mesh must use every device of the host.

  Args:
    mesh_devices: The product of the declared mesh axes, or 1 when the item
      declares no mesh. See `mesh_device_count`.
    chip_devices: JAX devices per chip: 2 on TPU7x, else 1.
    local_chip_count: The chips that this host can lease.
    multihost: Whether the run spans several hosts. Then every host leases all
      of its chips, and the mesh must use all chips of all hosts.
    num_processes: The number of hosts, in multi-host mode.
    allow_sub_host: Whether a task may lease more than one chip but fewer than
      the host has. Set it only where such a process is known to start.

  Returns:
    The number of chips: 1 for a mesh that fits one chip, else the chips of
    the host (or the chips the mesh needs, with `allow_sub_host`).

  Raises:
    ValueError: If the mesh does not fit a whole number of chips, or if a
      mesh of more than one chip does not use every device of the host (or of
      all hosts). Callers report it as a user error.
  """
  if multihost:
    total_devices = local_chip_count * chip_devices * num_processes
    if mesh_devices not in (1, total_devices):
      raise ValueError(
          f"the mesh uses {mesh_devices} devices, but the"
          f" {num_processes} hosts have {total_devices}. A multi-host item"
          " must use every device of every host."
      )
    return local_chip_count
  chips = math.ceil(mesh_devices / chip_devices)
  if chips <= 1:
    return 1
  if chips * chip_devices != mesh_devices:
    raise ValueError(
        f"the mesh uses {mesh_devices} devices, which is not a whole"
        f" number of chips of {chip_devices} devices"
    )
  if chips > local_chip_count:
    raise ValueError(
        f"the mesh needs {chips} chips, but this host has {local_chip_count}"
    )
  if chips < local_chip_count and not allow_sub_host:
    host_devices = local_chip_count * chip_devices
    raise ValueError(
        f"the mesh uses {mesh_devices} devices, but a multi-chip item leases"
        f" the whole host, which has {host_devices}. Declare a mesh of"
        f" {host_devices} devices, or run on a host with {chips} chips."
    )
  return chips


def whole_host_lease_env(
    lease_env: Mapping[str, str | None],
) -> dict[str, str | None]:
  """Adapts the environment of a lease of every chip of the host.

  The process bounds that a partial lease sets are removed, neither set nor
  cleared, so that libtpu uses the topology that the platform gives for the
  host (`tpu-env` metadata or the variables of the device plugin). The device
  selection, `ALLOW_MULTIPLE_LIBTPU_LOAD` and the variables that make a host
  of a larger slice work as a single box stay.

  Args:
    lease_env: The environment of the lease. A None value removes a variable.

  Returns:
    The environment without the process bounds.
  """
  return {
      name: value
      for name, value in lease_env.items()
      if name not in _SUB_HOST_BOUNDS_ENV_KEYS
  }


# --- Child environment -------------------------------------------------------


def jax_child_env(
    cluster: Cluster, coordinator_port: int, init_timeout_sec: int = 300
) -> dict[str, str]:
  """Returns the environment that makes a child join the JAX run.

  Args:
    cluster: The place of this host.
    coordinator_port: The coordinator port of this child, the same on every
      host. Use a new port for each child.
    init_timeout_sec: How long `jax.distributed.initialize` waits for peers.

  Returns:
    The variables to add to the environment of the child.
  """
  return {
      COORDINATOR_ENV: _join_host_port(
          cluster.coordinator_host, coordinator_port
      ),
      PROCESS_ID_ENV: str(cluster.process_id),
      NUM_PROCESSES_ENV: str(cluster.num_processes),
      INIT_TIMEOUT_ENV: str(int(init_timeout_sec)),
  }


def torch_launch_env(
    cluster: Cluster | None,
    local_world_size: int,
    master_port: int,
    *,
    slicebuilder_ports: Sequence[int] = (),
    slicebuilder_base_port: int = DEFAULT_SLICEBUILDER_BASE_PORT,
    topology: str = "",
    visible_devices: Sequence[str] = (),
    host_addresses: Sequence[str] = (),
) -> list[dict[str, str | None]]:
  """Returns the torch_tpu launch environment of each local rank.

  torch_tpu runs one process per device. Its launcher
  (`python -m torch.tpu.distributed`) decides these values in the parent and
  never overwrites a value that is already set, so the engine sets them and
  every rank gets the same view.

  Device selection: when `WORLD_SIZE` is more than 1, torch_tpu picks the
  device of a rank from `TPU_VISIBLE_DEVICES` (one index, else the local
  rank) and copies it into `TPU_VISIBLE_CHIPS`. libtpu applies
  `TPU_VISIBLE_DEVICE_PATHS` before either of them, so a path pin from a lease
  would give every rank the same chips. This environment therefore removes it
  and sets `TPU_VISIBLE_DEVICES` per rank instead.

  Args:
    cluster: The place of this host, or None for a run on one host.
    local_world_size: The ranks on this host: the leased devices.
    master_port: The `torch.distributed` rendezvous port, the same on every
      host. Use a new port for each child.
    slicebuilder_ports: On one host, the free slice-builder port of each rank.
      Ignored on several hosts, where each host uses `slicebuilder_base_port +
      local_rank`.
    slicebuilder_base_port: The first slice-builder port on several hosts.
    topology: `TORCH_TPU_TOPOLOGY`, e.g. "2,2,1". Empty leaves it to torch_tpu,
      which reads it from the local chips.
    visible_devices: The `TPU_VISIBLE_DEVICES` index of each local rank, in the
      order of libtpu's device scan. Empty leaves the choice to torch_tpu (index
      = local rank), which is right only when the ranks hold every chip of the
      host.
    host_addresses: On several hosts, the address of each host by rank, for the
      slice-builder addresses. Empty uses `cluster.hostnames`. Give it when the
      cluster comes from explicit options without a host list.

  Returns:
    One environment per local rank. A None value removes a variable.

  Raises:
    ValueError: If `slicebuilder_ports` (on one host) or `visible_devices`
      does not give one entry per rank, or if on several hosts neither
      `host_addresses` nor `cluster.hostnames` gives one address per host.
  """
  num_hosts = cluster.num_processes if cluster else 1
  node_rank = cluster.process_id if cluster else 0
  if visible_devices and len(visible_devices) != local_world_size:
    raise ValueError(
        f"{local_world_size} ranks need {local_world_size} visible devices,"
        f" got {len(visible_devices)}"
    )
  if cluster is not None and num_hosts > 1:
    hosts = tuple(host_addresses) or cluster.hostnames
    if len(hosts) != num_hosts:
      raise ValueError(
          f"{num_hosts} hosts need {num_hosts} host addresses for the"
          f" slice builders, got {len(hosts)}. Set TPU_WORKER_HOSTNAMES or"
          " pass the address of every host."
      )
    host_addresses = []
    for host in hosts:
      host_addresses.extend(
          _join_host_port(host, slicebuilder_base_port + i)
          for i in range(local_world_size)
      )
    addresses = ",".join(host_addresses)
    master_addr = cluster.coordinator_host
  else:
    if len(slicebuilder_ports) != local_world_size:
      raise ValueError(
          f"{local_world_size} ranks need {local_world_size} slice-builder"
          f" ports, got {len(slicebuilder_ports)}"
      )
    addresses = ",".join(f"localhost:{port}" for port in slicebuilder_ports)
    master_addr = "localhost"
  envs: list[dict[str, str | None]] = []
  for local_rank in range(local_world_size):
    env: dict[str, str | None] = {
        "WORLD_SIZE": str(num_hosts * local_world_size),
        "RANK": str(node_rank * local_world_size + local_rank),
        "LOCAL_RANK": str(local_rank),
        "LOCAL_WORLD_SIZE": str(local_world_size),
        "NNODES": str(num_hosts),
        "NODE_RANK": str(node_rank),
        "MASTER_ADDR": master_addr,
        "MASTER_PORT": str(master_port),
        "TPU_VISIBLE_DEVICE_PATHS": None,
        "TPU_VISIBLE_CHIPS": None,
        "TPU_VISIBLE_DEVICES": (
            visible_devices[local_rank] if visible_devices else None
        ),
    }
    if addresses:
      env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = addresses
    if topology:
      env["TORCH_TPU_TOPOLOGY"] = topology
    envs.append(env)
  return envs


# The variable that torch_tpu reads the shape of the slice from.
TORCH_TPU_TOPOLOGY_ENV = "TORCH_TPU_TOPOLOGY"

# How long the torch_tpu launch-environment child may take. It imports torch
# and torch_tpu, but does not start the TPU runtime.
_TORCH_LAUNCHER_TIMEOUT_SEC = 300.0

# Runs a torch_tpu launch-environment child and returns its stdout, or None if
# it fails.
TorchLauncher = Callable[[Mapping[str, str]], str | None]


def run_torch_launcher(
    environ: Mapping[str, str], python: str | None = None
) -> str | None:
  """Runs `python -m torch.tpu.distributed` and returns what it prints.

  This is torch_tpu's own launch-environment command. It runs in a child
  process, so that the engine process never imports torch_tpu and never holds
  a TPU device.

  Args:
    environ: The environment of the child.
    python: The interpreter. Defaults to the running one.

  Returns:
    The stdout of the child, or None if it fails, times out, or there is no
    interpreter to run.
  """
  python = python or sys.executable
  if not python:
    return None
  try:
    completed = subprocess.run(
        [python, "-m", "torch.tpu.distributed"],
        env=dict(environ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=_TORCH_LAUNCHER_TIMEOUT_SEC,
        check=False,
    )
  except (OSError, subprocess.SubprocessError) as e:
    logger.warning("torch_tpu launch environment failed: %s", e)
    return None
  if completed.returncode:
    logger.warning(
        "torch_tpu launch environment exited with %d: %s",
        completed.returncode,
        completed.stderr[-2000:],
    )
    return None
  return completed.stdout


def _launcher_value(stdout: str, name: str) -> str:
  """Returns the value of `NAME="value"` in the launcher's output, or ""."""
  for line in stdout.splitlines():
    key, separator, value = line.strip().partition("=")
    if separator and key.strip().removeprefix("export ").strip() == name:
      return value.strip().strip("'\"")
  return ""


def _topology_dims(raw: str) -> list[int]:
  """Parses a topology such as `4x4`, `2x2x4` or `2,4,1`; [] if invalid."""
  parts = [part for part in raw.replace("x", ",").split(",") if part.strip()]
  try:
    dims = [int(part) for part in parts]
  except ValueError:
    return []
  if not dims or min(dims) < 1:
    return []
  return (dims + [1, 1, 1])[: max(len(dims), 3)]


def _with_devices_per_chip(dims: Sequence[int], devices_per_chip: int) -> str:
  """Formats chip bounds, with a fourth entry for several devices per chip."""
  values = list(dims[:3])
  if devices_per_chip > 1:
    values.append(devices_per_chip)
  return ",".join(str(value) for value in values)


def torch_topology(
    environ: Mapping[str, str],
    local_world_size: int,
    *,
    num_hosts: int = 1,
    num_slices: int = 1,
    devices_per_chip: int = 1,
    metadata: MetadataReader | None = None,
    launcher: TorchLauncher | None = None,
) -> tuple[str, str]:
  """Finds `TORCH_TPU_TOPOLOGY` for the ranks of one PyTorch child.

  torch_tpu needs the shape of the slice in every rank of a distributed run
  (`create_process_group()` fails without it), and its launchers decide it in
  the parent. The sources, in order:

    * `TORCH_TPU_TOPOLOGY` in the environment: an operator's choice wins, as
      in torch_tpu's own launcher.
    * On several hosts, the shape of the whole slice: `TPU_TOPOLOGY` (GKE) or
      `TOPOLOGY` in the `tpu-env` metadata (TPU VM), else the chip bounds of a
      host times the host bounds (`TPU_CHIPS_PER_HOST_BOUNDS` and
      `TPU_HOST_BOUNDS`, from the environment or `tpu-env`). torch_tpu's
      launcher is not asked there: it gives the shape of this host alone.
    * On one host, torch_tpu's launch environment
      (`python -m torch.tpu.distributed`), in a child process, else the chip
      layout of the host (`chip_broker.host_chip_bounds`).

  A fourth entry gives the devices of each chip when there are several, as
  torch_tpu writes it (`2,2,1,2` for 4 TPU7x chips).

  Args:
    environ: The environment of the child.
    local_world_size: The ranks on this host.
    num_hosts: The hosts of the run, over all slices.
    num_slices: The slices of the run. The topology is the shape of one slice,
      as `TPU_TOPOLOGY` gives it, so the host bounds are those of one slice.
    devices_per_chip: The devices of each chip.
    metadata: Reads GCE instance attributes. Defaults to the metadata server.
    launcher: Runs torch_tpu's launch environment. Defaults to
      `run_torch_launcher`.

  Returns:
    The topology, or "" if no source gives one, and the name of its source.
  """
  explicit = environ.get(TORCH_TPU_TOPOLOGY_ENV, "").strip()
  if explicit:
    return explicit, "environment"
  if num_hosts > 1:
    read = functools.cache(metadata or gce_metadata_reader(environ))
    dims = _topology_dims(
        environ.get("TPU_TOPOLOGY", "").strip()
        or _tpu_env_value(read, "TOPOLOGY")
        or ""
    )
    if dims:
      return _with_devices_per_chip(dims, devices_per_chip), "slice topology"
    chips = _topology_dims(
        _platform_value(environ, read, "TPU_CHIPS_PER_HOST_BOUNDS")
        or _tpu_env_value(read, "CHIPS_PER_HOST_BOUNDS")
        or ""
    )
    hosts = _topology_dims(
        _platform_value(environ, read, "TPU_HOST_BOUNDS")
        or _tpu_env_value(read, "HOST_BOUNDS")
        or ""
    )
    hosts_per_slice = num_hosts // max(num_slices, 1)
    if chips and hosts and math.prod(hosts) == hosts_per_slice:
      dims = [c * h for c, h in zip(chips[:3], hosts[:3])]
      return _with_devices_per_chip(dims, devices_per_chip), "host bounds"
    return "", ""
  stdout = (launcher or run_torch_launcher)(environ)
  value = _launcher_value(stdout, TORCH_TPU_TOPOLOGY_ENV) if stdout else ""
  if value:
    return value, "torch_tpu launcher"
  chips = max(local_world_size // max(devices_per_chip, 1), 1)
  dims = list(chip_broker.host_chip_bounds(chips, environ))
  return _with_devices_per_chip(dims, devices_per_chip), "host chip layout"


# --- Trace storage -----------------------------------------------------------


def host_trace_uri(
    output_uri: str, run_id: str, role: str, block: int, process_id: int
) -> str:
  """Returns where one host's trace of one (role, block) child goes."""
  return "/".join([
      output_uri.rstrip("/"),
      run_id,
      role,
      f"block{block}",
      f"host{process_id}",
  ])


def _split_gcs(uri: str) -> tuple[str, str]:
  """Splits `gs://bucket/prefix` into the bucket and the prefix.

  Args:
    uri: A `gs://` URI.

  Returns:
    The bucket, and the prefix without a leading or trailing "/". The prefix
    is "" for the root of the bucket.

  Raises:
    MultihostError: If the URI names no bucket.
  """
  bucket, _, prefix = uri[len("gs://") :].partition("/")
  if not bucket:
    raise MultihostError(f"{uri!r} names no bucket")
  return bucket, prefix.strip("/")


def _blob_name(prefix: str, relative: str) -> str:
  """Joins a prefix and a relative name. The bucket root has no prefix."""
  return f"{prefix}/{relative}" if prefix else relative


def _gcs_errors() -> tuple[type[BaseException], ...]:
  """Returns the errors of the Cloud Storage client to report as failures.

  The client raises `google.api_core` errors for failed calls (
  `google.cloud.exceptions.GoogleCloudError` is one of them),
  `google.auth` errors for missing credentials, and `requests` or `OSError`
  errors for network failures. Modules that are not installed are left out.
  """
  errors: list[type[BaseException]] = [OSError]
  for module_name, class_name in (
      ("google.api_core.exceptions", "GoogleAPIError"),
      ("google.auth.exceptions", "GoogleAuthError"),
      ("requests.exceptions", "RequestException"),
  ):
    try:
      module = importlib.import_module(module_name)
    except ImportError:
      continue
    error = getattr(module, class_name, None)
    if isinstance(error, type) and issubclass(error, BaseException):
      errors.append(error)
  return tuple(errors)


def _gcs_client() -> Any:
  """Returns the Cloud Storage client that the profile plugin also uses.

  `profile_io` gives the client an authorized session without mutual TLS,
  because pyOpenSSL does not work with urllib3 2.7 or newer. It is imported
  only when a `gs://` URI is used: it logs a warning on import when the client
  library is missing, and runs without a `gs://` URI do not need it.

  Raises:
    MultihostError: If the package is not installed, or the client cannot be
      made, for example without credentials.
  """
  missing = (
      "a gs:// output URI needs the google-cloud-storage package. Install"
      " it, or use a path on a file system that every host mounts."
  )
  try:
    from xprof import profile_io  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise MultihostError(f"{missing} ({e})") from e
  try:
    return profile_io.get_storage_client()
  except RuntimeError as e:
    # `profile_io` raises RuntimeError when google-cloud-storage is missing,
    # and then has no `storage` module. Any other RuntimeError is a failure
    # to make the client.
    if profile_io.storage is None:
      raise MultihostError(f"{missing} ({e})") from e
    raise MultihostError(f"cannot make a Cloud Storage client: {e}") from e
  except _gcs_errors() as e:
    raise MultihostError(f"cannot make a Cloud Storage client: {e}") from e


def upload_dir(local_dir: str, uri: str) -> None:
  """Copies a directory tree to a shared location, in place of what was there.

  The destination holds only the new tree afterwards: files that an earlier
  run left under the same prefix or path are removed first, so that a reader
  never mixes them into this run's tree. Each host uploads to its own prefix
  (see `host_trace_uri`), so this removes nothing of the other hosts. The
  root of a bucket is never cleared: an upload to `gs://bucket` only adds
  files. Only regular files are copied (see `_regular_files`): symbolic links
  and special files under `local_dir` are left out, and a symbolic link at a
  shared destination path is replaced, not followed.

  Args:
    local_dir: The directory to copy.
    uri: A `gs://bucket/prefix`, or a path on a file system that every host
      mounts.

  Raises:
    MultihostError: If the copy fails, or the destination holds `local_dir`.
  """
  if os.path.islink(local_dir):
    raise MultihostError(f"{local_dir} is a symbolic link, not a directory")
  if uri.startswith("gs://"):
    _upload_gcs(local_dir, uri)
    return
  destination = os.path.realpath(uri)
  source = os.path.realpath(local_dir)
  if os.path.commonpath([destination, source]) == destination:
    raise MultihostError(f"cannot copy {local_dir} into itself at {uri}")
  try:
    if os.path.islink(uri):
      # Replace the link itself. Its target is not this upload's to remove.
      os.unlink(uri)
    elif os.path.isdir(uri):
      shutil.rmtree(uri)
    os.makedirs(uri)
    for relative, source_file in _regular_files(local_dir):
      target = os.path.join(uri, *relative.split("/"))
      os.makedirs(os.path.dirname(target), exist_ok=True)
      with open(target, "wb") as f:
        shutil.copyfileobj(source_file, f)
      status = os.fstat(source_file.fileno())
      os.chmod(target, stat.S_IMODE(status.st_mode))
      os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns))
  except OSError as e:
    raise MultihostError(f"cannot copy {local_dir} to {uri}: {e}") from e


def _regular_files(local_dir: str) -> Iterator[tuple[str, BinaryIO]]:
  """Yields each regular file under a trace directory, open for reading.

  A profiler writes no symbolic links and no named pipes. One in a trace
  directory was planted by role code: a link's target can be any file the
  engine can read, and a pipe with no writer blocks a reader. Role code that
  outlives its child can also swap a file or a directory for one after a
  check. So the walk opens each directory relative to its parent and never
  enters a linked one (`os.fwalk`), and each file is opened with
  `O_NOFOLLOW | O_NONBLOCK` and kept only if it is a regular file. The trace
  checks then fail the role for a file that is left out.

  Args:
    local_dir: The directory.

  Yields:
    The path of each file relative to `local_dir`, with `/` separators, and
    the file, open for reading until the next item.
  """
  flags = (
      os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
  )
  for root, _, names, root_fd in os.fwalk(local_dir):
    for name in names:
      try:
        fd = os.open(name, flags, dir_fd=root_fd)
      except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENXIO):
          continue  # A link, or a socket.
        raise
      with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
          continue
        relative = os.path.relpath(os.path.join(root, name), local_dir)
        yield relative.replace(os.sep, "/"), f


def _upload_gcs(local_dir: str, uri: str) -> None:
  """Uploads a directory tree under a `gs://` prefix. See `upload_dir`."""
  bucket_name, prefix = _split_gcs(uri)
  client = _gcs_client()
  try:
    bucket = client.bucket(bucket_name)
    if prefix:
      for blob in client.list_blobs(bucket_name, prefix=f"{prefix}/"):
        blob.delete()
    for relative, f in _regular_files(local_dir):
      bucket.blob(_blob_name(prefix, relative)).upload_from_file(f)
  except _gcs_errors() as e:
    raise MultihostError(f"cannot upload {local_dir} to {uri}: {e}") from e


def _relative_blob_path(
    name: str, prefix: str, uri: str, root: str, local_dir: str
) -> str | None:
  """Returns where a blob goes under `local_dir`, or None for a directory.

  Args:
    name: The name of the blob.
    prefix: The prefix that was listed, "" for the root of the bucket.
    uri: The listed URI, for messages.
    root: The real path of `local_dir`.
    local_dir: The download directory.

  Returns:
    The local path, or None for a directory marker (an empty name or a name
    that ends in "/").

  Raises:
    MultihostError: If the name would place a file outside `local_dir`, or
      has an empty or "." path segment.
  """
  relative = name[len(prefix) + 1 :] if prefix else name
  if not relative or relative.endswith("/"):
    return None
  parts = relative.split("/")
  if os.path.isabs(relative) or ".." in parts:
    raise MultihostError(f"blob {name!r} is outside {uri!r}")
  if any(part in ("", ".") for part in parts):
    raise MultihostError(
        f"blob {name!r} has an empty or '.' path segment, so it names no file"
    )
  path = os.path.join(local_dir, *parts)
  if os.path.commonpath([root, os.path.realpath(path)]) != root:
    raise MultihostError(f"blob {name!r} is outside {local_dir!r}")
  return path


def download_dir(uri: str, local_dir: str) -> str:
  """Makes a shared directory tree readable as a local path.

  For a `gs://` URI, every blob name is checked before any file is written.
  Each file is written to a temporary name and renamed when complete, so an
  interrupted download leaves no partial file under its final name.

  Args:
    uri: A `gs://bucket/prefix` (or `gs://bucket` for the whole bucket), or a
      shared path.
    local_dir: Where to put a downloaded copy. Not used for a shared path.

  Returns:
    A local directory that holds the tree.

  Raises:
    MultihostError: If the download fails, or a blob name would place a file
      outside `local_dir` or names no file.
  """
  if not uri.startswith("gs://"):
    return uri
  bucket_name, prefix = _split_gcs(uri)
  client = _gcs_client()
  root = os.path.realpath(local_dir)
  try:
    blobs = list(
        client.list_blobs(bucket_name, prefix=f"{prefix}/" if prefix else None)
    )
  except _gcs_errors() as e:
    raise MultihostError(f"cannot list {uri}: {e}") from e
  targets = []
  for blob in blobs:
    path = _relative_blob_path(blob.name, prefix, uri, root, local_dir)
    if path is not None:
      targets.append((blob, path))
  for blob, path in targets:
    _download_blob(blob, path, uri)
  return local_dir


def _download_blob(blob: Any, path: str, uri: str) -> None:
  """Downloads one blob to a temporary file, then renames it to `path`."""
  directory = os.path.dirname(path)
  try:
    os.makedirs(directory, exist_ok=True)
    descriptor, partial = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".partial", dir=directory
    )
    os.close(descriptor)
  except OSError as e:
    raise MultihostError(f"cannot write {path}: {e}") from e
  try:
    blob.download_to_filename(partial)
    os.replace(partial, path)
  except _gcs_errors() as e:
    raise MultihostError(
        f"cannot download {blob.name!r} of {uri} to {path}: {e}"
    ) from e
  finally:
    if os.path.exists(partial):
      os.remove(partial)


# --- Trace merge -------------------------------------------------------------

# How close the latest ends of the hosts must be, for a synchronized sample,
# to count as leaving the role together: the larger of an absolute and a
# relative tolerance. The same values as the rule inside one trace
# (`trace_timing_lib`). See `_synchronized_over_hosts`.
_END_AGREEMENT_ABS_SEC = 1e-6
_END_AGREEMENT_REL = 0.01


@dataclasses.dataclass(frozen=True)
class HostWindowTiming:
  """Window times of one host's devices.

  Attributes:
    per_device_sec: The time of each window, keyed by device id.
    failure_reason: Why the trace cannot be used, or "" when it can.
    notes: Other findings, one sentence each.
    sample_bounds_sec: For each window, the latest start and the latest end of
      the role's work over the host's devices, in seconds after the end of the
      separator that opens the window. Empty if the host's devices ran different
      modules. See `trace_timing_lib.WindowTiming`.
    modules: The counted modules over the host's devices, sorted.
  """

  per_device_sec: dict[str, list[float]]
  failure_reason: str = ""
  notes: tuple[str, ...] = ()
  sample_bounds_sec: tuple[tuple[float, float], ...] = ()
  modules: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class MultiHostTiming:
  """Per-sample times merged over all hosts.

  Attributes:
    samples_sec: The time of each sample. With `synchronized`, the role's work
      after its latest start over all devices of all hosts when the hosts end
      together, else the slowest device's module time (see
      `_synchronized_over_hosts`). Otherwise the slowest device's module time
      over all hosts.
    per_device_sec: Each device's time for each sample, keyed by
      `host<i>/<device id>`.
    timing_device: The device that set the time of the most samples.
    failure_reason: Why the hosts' traces cannot be merged, or "" when they can.
      When set, `samples_sec` is empty.
    notes: Other findings, one sentence each.
    synchronized: Whether `samples_sec` is timed from a synchronized start.
    slowest_device_samples_sec: The slowest device's module time of each sample,
      the rule without the synchronized start. Set only with `synchronized`, for
      side-by-side reports.
    sample_devices: The device that set the time of each sample in
      `samples_sec`. Set only with `synchronized`.
  """

  samples_sec: list[float]
  per_device_sec: dict[str, list[float]]
  timing_device: str = ""
  failure_reason: str = ""
  notes: tuple[str, ...] = ()
  synchronized: bool = False
  slowest_device_samples_sec: list[float] = dataclasses.field(
      default_factory=list
  )
  sample_devices: tuple[str, ...] = ()


def _read_one_host(
    reader: HostReader,
    trace_dir: str,
    expected_samples: int,
    separator_module: str,
    role_modules: Set[str] | None,
    engine_module_prefixes: tuple[str, ...],
    cores_per_device: int = 1,
) -> HostWindowTiming:
  """Reads one host's trace and adapts the result to `HostWindowTiming`.

  Args:
    reader: A window reader with the signature of
      `trace_timing_lib.read_window_timing`.
    trace_dir: The trace directory of the host.
    expected_samples: The number of timed samples.
    separator_module: The prefix of the separator module's base name.
    role_modules: The base names of the role's modules, or None.
    engine_module_prefixes: Prefixes of engine module names to leave out.
    cores_per_device: The TensorCores of each device, which the reader groups
      into one device (`trace_timing_lib.read_window_timing`). It is passed only
      when it is above 1.

  Returns:
    The window times of the host's devices, or a failure reason.
  """
  reader_kwargs = (
      {"cores_per_device": cores_per_device} if cores_per_device > 1 else {}
  )
  timing = reader(
      trace_dir,
      expected_samples,
      separator_module,
      role_modules,
      engine_module_prefixes,
      None,
      **reader_kwargs,
  )
  return HostWindowTiming(
      per_device_sec=dict(timing.per_device_sec),
      failure_reason=str(timing.failure_reason),
      notes=tuple(timing.notes),
      sample_bounds_sec=tuple(getattr(timing, "sample_bounds_sec", ())),
      modules=tuple(getattr(timing, "module_names", ())),
  )


def _slowest_per_sample(
    per_device: Mapping[str, Sequence[float]],
) -> tuple[list[float], str]:
  """Takes the slowest device of each sample.

  Args:
    per_device: Each device's time for each sample. Every list has the same
      length.

  Returns:
    The time of each sample, and the device that set the most samples. Ties
    go to the device that comes first.
  """
  devices = list(per_device)
  samples: list[float] = []
  slowest: list[str] = []
  for row in zip(*(per_device[device] for device in devices)):
    # `max` keeps the first of equal values, so ties go to the first device.
    position, sample_sec = max(enumerate(row), key=lambda pair: pair[1])
    samples.append(sample_sec)
    slowest.append(devices[position])
  timing_device = max(devices, key=slowest.count) if devices else ""
  return samples, timing_device


def _most_frequent(devices: Sequence[str]) -> str:
  """Returns the device named most often. Ties go to the one first named."""
  return max(dict.fromkeys(devices), key=devices.count) if devices else ""


def merge_host_timings(
    timings_by_host: Mapping[int, HostWindowTiming],
    expected_samples: int,
    expected_device_count: int,
    synchronized_start: bool = False,
) -> MultiHostTiming:
  """Merges per-host window times into one time per sample.

  Strict: every host must give a time for every sample on every device, and
  the hosts together must have exactly `expected_device_count` devices. Sample
  i is window i on every device, and its time is the slowest device's.

  With `synchronized_start`, and when every device of every host ran the same
  modules, sample i is instead timed from the latest start of the role's work
  over all devices of all hosts, when the hosts end together. Each host gives
  its bounds relative to the end of its own separator, which is a barrier over
  all hosts, so an offset between the clocks of the hosts does not enter the
  time. A sample whose hosts do not end together keeps the slowest device's
  module time. See `_synchronized_over_hosts` and
  `trace_timing_lib.read_window_timing`.

  Args:
    timings_by_host: The window times of each host, keyed by rank.
    expected_samples: The number of timed samples.
    expected_device_count: The devices of the mesh, over all hosts.
    synchronized_start: See above.

  Returns:
    The merged timing, or a timing with a failure reason.
  """
  notes: list[str] = []
  per_device: dict[str, list[float]] = {}
  for host in sorted(timings_by_host):
    timing = timings_by_host[host]
    notes.extend(f"host {host}: {note}" for note in timing.notes)
    if timing.failure_reason:
      return MultiHostTiming(
          [],
          {},
          failure_reason=f"host {host}: {timing.failure_reason}",
          notes=tuple(notes),
      )
    for device, times in timing.per_device_sec.items():
      if len(times) != expected_samples:
        return MultiHostTiming(
            [],
            {},
            failure_reason=(
                f"host {host} device {device} has {len(times)} windows but"
                f" {expected_samples} samples ran"
            ),
            notes=tuple(notes),
        )
      per_device[f"host{host}/{device}"] = list(times)
  if len(per_device) != expected_device_count:
    return MultiHostTiming(
        [],
        {},
        failure_reason=(
            f"the traces hold {len(per_device)} devices but the mesh has"
            f" {expected_device_count}"
        ),
        notes=tuple(notes),
    )
  samples, timing_device = _slowest_per_sample(per_device)
  if not synchronized_start or expected_device_count < 2:
    return MultiHostTiming(
        samples_sec=samples,
        per_device_sec=per_device,
        timing_device=timing_device,
        notes=tuple(notes),
    )
  result = _synchronized_over_hosts(timings_by_host, expected_samples)
  if result is None:
    notes.append(
        "the devices ran different modules, so each sample is the slowest"
        " device's module time"
    )
    return MultiHostTiming(
        samples_sec=samples,
        per_device_sec=per_device,
        timing_device=timing_device,
        notes=tuple(notes),
    )
  synchronized, fallback, setters = result
  notes.append(
      "samples are timed from the last device's start of the role's work in"
      " each window, over all hosts"
  )
  if fallback:
    notes.append(
        f"{len(fallback)} of {expected_samples} samples did not end together"
        " on every host, so they use the slowest device's module time"
    )
  return MultiHostTiming(
      samples_sec=synchronized,
      per_device_sec=per_device,
      timing_device=_most_frequent(setters),
      notes=tuple(notes),
      synchronized=True,
      slowest_device_samples_sec=samples,
      sample_devices=tuple(setters),
  )


def _synchronized_over_hosts(
    timings_by_host: Mapping[int, HostWindowTiming], expected_samples: int
) -> tuple[list[float], list[int], list[str]] | None:
  """Times each sample from the latest start of the role's work, over hosts.

  This is the rule of `trace_timing_lib` inside one trace, over the hosts.
  For sample i, let `s_h` and `e_h` be the latest start and the latest end of
  the role's work over the devices of host h, relative to the end of the
  host's own separator, and `m_h` the largest module time of one device of
  host h (its slowest device). Let `S = max_h(s_h)`.

    * If the hosts' latest ends agree, that is `max_h(e_h) - min_h(e_h)` is at
      most `max(1 us, 1% of max_h(e_h) - S)`, the hosts ended together, so a
      host that started early waited in a collective. The sample is then
      `max_h(min(e_h - S, m_h))`, with `e_h - S` taken as 0 or more. A host's
      trace does not give its module time after `S`, so this uses the best
      bound it gives: its time from `S` to its end, and at most its module
      time. The bound counts gaps between modules after `S`, so it is at
      least the per-trace value.
    * Otherwise nothing shows that a host waited, for example in imbalanced
      work without collectives. The sample is then the slowest device's
      module time over all hosts, `max_h(m_h)`, as without the rule.

  Args:
    timings_by_host: The window times of each host, keyed by rank.
    expected_samples: The number of timed samples.

  Returns:
    The time of each sample in seconds, the samples that used the slowest
    device's module time, and the device that set each sample's time, as
    `host<rank>/<device id>`. That is the slowest device of one host: of the
    hosts whose value is within the end-agreement tolerance of the sample
    (exactly the sample for a fallback sample), the host with the shortest
    module time, since a host that started early waited and has the longer
    module time. None if a host gives no bounds or the hosts ran different
    modules.
  """
  ranks = list(timings_by_host)
  hosts = [timings_by_host[rank] for rank in ranks]
  if any(len(host.sample_bounds_sec) != expected_samples for host in hosts):
    return None
  if len({host.modules for host in hosts}) != 1:
    return None
  samples: list[float] = []
  fallback: list[int] = []
  setters: list[str] = []
  for index in range(expected_samples):
    bounds = [host.sample_bounds_sec[index] for host in hosts]
    # The slowest device of each host in this sample, and its module time.
    slowest = [
        max(host.per_device_sec.items(), key=lambda item, i=index: item[1][i])
        for host in hosts
    ]
    module_times = [times[index] for _, times in slowest]
    latest_start = max(start for start, _ in bounds)
    ends = [end for _, end in bounds]
    tolerance = max(
        _END_AGREEMENT_ABS_SEC,
        _END_AGREEMENT_REL * max(max(ends) - latest_start, 0.0),
    )
    if max(ends) - min(ends) <= tolerance:
      host_samples = [
          min(max(end - latest_start, 0.0), module_time)
          for end, module_time in zip(ends, module_times, strict=True)
      ]
    else:
      fallback.append(index)
      host_samples = module_times
      tolerance = 0.0
    sample_sec = max(host_samples)
    # A host that started early waited, so its bound is cut to about the same
    # value as the late host's. Of the hosts within the tolerance of the
    # sample, the one with the shortest module time set it.
    position = min(
        (
            i
            for i, value in enumerate(host_samples)
            if value >= sample_sec - tolerance
        ),
        key=module_times.__getitem__,
    )
    samples.append(sample_sec)
    setters.append(f"host{ranks[position]}/{slowest[position][0]}")
  return samples, fallback, setters


def read_window_timing_multi(
    trace_dirs_by_host: Mapping[int, str],
    expected_samples: int,
    separator_module: str,
    role_modules: Set[str] | None = None,
    engine_module_prefixes: tuple[str, ...] = (),
    expected_device_count: int = 0,
    reader: HostReader | None = None,
    synchronized_start: bool = False,
    cores_per_device: int = 1,
) -> MultiHostTiming:
  """Reads and merges the window times of every host's trace.

  Args:
    trace_dirs_by_host: The local trace directory of each host, keyed by rank.
    expected_samples: The number of timed samples.
    separator_module: The prefix of the separator module's base name.
    role_modules: The base names of the role's modules, or None to count every
      module that is neither a separator nor an engine module.
    engine_module_prefixes: Prefixes of engine module names to leave out.
    expected_device_count: The devices of the mesh over all hosts. 0 skips the
      check of the device count, which callers should not do.
    reader: Reads one host's trace. Defaults to
      `trace_timing_lib.read_window_timing`.
    synchronized_start: See `merge_host_timings`.
    cores_per_device: The TensorCores of each device. A megacore device has a
      device plane per TensorCore in each trace, which the reader groups.

  Returns:
    The merged timing. See `merge_host_timings`.
  """
  if reader is None:
    reader = trace_timing_lib.read_window_timing
  timings = {
      host: _read_one_host(
          reader,
          trace_dir,
          expected_samples,
          separator_module,
          role_modules,
          engine_module_prefixes,
          cores_per_device,
      )
      for host, trace_dir in trace_dirs_by_host.items()
  }
  if not expected_device_count:
    expected_device_count = sum(
        len(timing.per_device_sec) for timing in timings.values()
    )
  return merge_host_timings(
      timings,
      expected_samples,
      expected_device_count,
      synchronized_start=synchronized_start,
  )


def merge_block_timings(
    trace_dirs_by_block: Sequence[Mapping[int, str]],
    block_sample_counts: Sequence[int],
    separator_module: str,
    expected_device_count: int,
    role_modules: Set[str] | None = None,
    engine_module_prefixes: tuple[str, ...] = (),
    reader: HostReader | None = None,
    synchronized_start: bool = False,
    cores_per_device: int = 1,
) -> MultiHostTiming:
  """Merges the traces of several processes, block by block, in block order.

  The processes are the hosts of a multi-host run, or the ranks of a PyTorch
  run that drives one device per process.

  Args:
    trace_dirs_by_block: For each block, the trace of each process, keyed by its
      index.
    block_sample_counts: The samples of each block, in block order.
    separator_module: The prefix of the separator module's base name.
    expected_device_count: The devices of all processes together.
    role_modules: See `read_window_timing_multi`.
    engine_module_prefixes: See `read_window_timing_multi`.
    reader: See `read_window_timing_multi`.
    synchronized_start: See `merge_host_timings`. The merge is synchronized only
      if every block is.
    cores_per_device: See `read_window_timing_multi`.

  Returns:
    The blocks joined in order. A block that fails makes the whole merge
    fail, so that samples stay paired by position. The merge also fails when
    the blocks do not have the same devices, since the time of a device would
    then cover fewer samples than the others.
  """
  per_device: dict[str, list[float]] = {}
  notes: list[str] = []
  timings: list[MultiHostTiming] = []
  for block, (dirs, count) in enumerate(
      zip(trace_dirs_by_block, block_sample_counts, strict=True)
  ):
    timing = read_window_timing_multi(
        dirs,
        count,
        separator_module,
        role_modules,
        engine_module_prefixes,
        expected_device_count,
        reader,
        synchronized_start=synchronized_start,
        cores_per_device=cores_per_device,
    )
    notes.extend(f"block {block}: {note}" for note in timing.notes)
    if timing.failure_reason:
      return MultiHostTiming(
          [],
          {},
          failure_reason=f"block {block}: {timing.failure_reason}",
          notes=tuple(notes),
      )
    if timings and set(timing.per_device_sec) != set(per_device):
      return MultiHostTiming(
          [],
          {},
          failure_reason=(
              f"block {block} has devices {sorted(timing.per_device_sec)} but"
              f" block 0 has {sorted(per_device)}"
          ),
          notes=tuple(notes),
      )
    timings.append(timing)
    for device, times in timing.per_device_sec.items():
      per_device.setdefault(device, []).extend(times)
  samples, timing_device = _slowest_per_sample(per_device)
  if timings and all(timing.synchronized for timing in timings):
    # The module times of single devices would bring the launch skew back.
    setters = list(
        itertools.chain.from_iterable(t.sample_devices for t in timings)
    )
    return MultiHostTiming(
        samples_sec=list(
            itertools.chain.from_iterable(t.samples_sec for t in timings)
        ),
        per_device_sec=per_device,
        timing_device=_most_frequent(setters),
        notes=tuple(notes),
        synchronized=True,
        slowest_device_samples_sec=samples,
        sample_devices=tuple(setters),
    )
  return MultiHostTiming(
      samples_sec=samples,
      per_device_sec=per_device,
      timing_device=timing_device,
      notes=tuple(notes),
  )


# --- Session -----------------------------------------------------------------


def _own_address(cluster: Cluster) -> str:
  """Returns an address of this host that the other hosts can reach.

  Rank 0 gives the coordinator host, which every host already uses. Other
  ranks give the local address of the route to the coordinator, else the host
  name.

  Args:
    cluster: The place of this host.

  Returns:
    The address.
  """
  if cluster.is_coordinator:
    return cluster.coordinator_host
  try:
    routes = socket.getaddrinfo(
        cluster.coordinator_host, DEFAULT_CONTROL_PORT, type=socket.SOCK_DGRAM
    )
  except OSError:
    return socket.gethostname()
  # IPv4 first, as before: the address goes to peers that may listen on IPv4
  # only. An IPv6 route is used when the coordinator has no IPv4 address.
  routes.sort(key=lambda route: route[0] != socket.AF_INET)
  for family, kind, proto, _, address in routes:
    try:
      # A UDP connect sends nothing. It only picks the route and the address,
      # in the family of the coordinator's address.
      with socket.socket(family, kind, proto) as probe:
        probe.connect(address)
        return str(probe.getsockname()[0])
    except OSError:
      continue
  return socket.gethostname()


def _loopback_bind_host(coordinator_host: str) -> str:
  """Returns the loopback address to bind for a coordinator on this machine.

  It is in the family of `coordinator_host`, so the other ranks, which connect
  to `coordinator_host`, reach it.

  Args:
    coordinator_host: `localhost` or a loopback address.
  """
  try:
    ip = ipaddress.ip_address(coordinator_host.strip("[]"))
  except ValueError:
    return "127.0.0.1"
  return "::1" if ip.version == 6 else "127.0.0.1"


class MultihostSession:
  """The multi-host state of one engine run on one host.

  Rank 0 runs the rendezvous service. Every rank, rank 0 included, talks to
  it through a client.

  Attributes:
    cluster: The place of this host.
    output_uri: Where the hosts put their traces.
    run_id: The name of the run, the same on every host.
    init_timeout_sec: How long a child waits for its peers.
    client: The rendezvous client of this host.
  """

  def __init__(
      self,
      cluster: Cluster,
      control_port: int,
      output_uri: str,
      run_id: str = "xloop",
      token: str = "",
      init_timeout_sec: int = 300,
      bind_host: str = "",
      unix_path: str = "",
  ) -> None:
    """Initializes the session and starts the service on rank 0.

    Args:
      cluster: The place of this host.
      control_port: The port of the rendezvous service.
      output_uri: Where the hosts put their traces.
      run_id: A name for the run, the same on every host.
      token: The shared secret of the rendezvous service, or "".
      init_timeout_sec: How long a child waits for its peers.
      bind_host: The address that the service binds on rank 0. Empty means all
        interfaces, which the other hosts need.
      unix_path: A Unix socket for the service instead of TCP, or "". Only for a
        run whose hosts are all this machine.
    """
    self.cluster = cluster
    self.output_uri = output_uri
    self.run_id = run_id
    self.init_timeout_sec = init_timeout_sec
    self._server: ControlServer | None = None
    self._host_addresses: tuple[str, ...] | None = None
    host = cluster.coordinator_host
    if cluster.is_coordinator:
      self._server = ControlServer(
          cluster.num_processes,
          port=control_port,
          bind_host=bind_host,
          token=token,
          unix_path=unix_path,
      )
      self._server.start()
      control_port = self._server.port
      host = self._server.local_host
    self.client = ControlClient(
        host,
        control_port,
        cluster.process_id,
        cluster.num_processes,
        token,
        unix_path=unix_path,
    )

  @classmethod
  def from_options(
      cls,
      output_uri: str,
      *,
      coordinator_address: str = "",
      process_id: int | None = None,
      num_processes: int | None = None,
      run_id: str = "xloop",
      environ: Mapping[str, str] | None = None,
  ) -> MultihostSession:
    """Builds a session from command-line options and the platform.

    Args:
      output_uri: Where the hosts put their traces.
      coordinator_address: See `resolve_cluster`.
      process_id: See `resolve_cluster`.
      num_processes: See `resolve_cluster`.
      run_id: A name for the run, the same on every host.
      environ: The environment. Defaults to `os.environ`.

    Returns:
      The session.

    Raises:
      MultihostError: If `output_uri` is empty, the cluster cannot be
        resolved, or a run of several hosts has no `XLOOP_MULTIHOST_TOKEN`
        while the first host is not this machine.
    """
    if environ is None:
      environ = os.environ
    if not output_uri:
      raise MultihostError(
          "multi-host mode needs --output_uri: a gs:// bucket or a path that"
          " every host mounts"
      )
    cluster = resolve_cluster(
        environ,
        coordinator_address=coordinator_address,
        process_id=process_id,
        num_processes=num_processes,
    )
    token = environ.get(TOKEN_ENV, "")
    if (
        not token
        and cluster.num_processes > 1
        and not _is_loopback(cluster.coordinator_host)
    ):
      raise MultihostError(
          f"multi-host mode needs {TOKEN_ENV}: set it to the same secret on"
          " every host. The rendezvous service listens on all interfaces of"
          " the first host, and without the secret any peer that reaches it"
          " can post values for a host."
      )
    logger.info("multi-host cluster: %s", cluster)
    control_port = control_port_from_env(environ, coordinator_address)
    unix_path = ""
    if not token and hasattr(socket, "AF_UNIX") and hasattr(os, "getuid"):
      # Every host is this machine, as checked above. A socket in a private
      # directory keeps out the other users of the machine, which a loopback
      # port does not. Every process must share the user and the
      # environment, see `_private_socket_path`.
      unix_path = _private_socket_path(run_id, control_port, environ)
    return cls(
        cluster,
        control_port,
        output_uri,
        run_id=run_id,
        token=token,
        # Without the secret, only this machine may reach the service.
        bind_host=""
        if token
        else _loopback_bind_host(cluster.coordinator_host),
        unix_path=unix_path,
    )

  def join(self, timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC) -> None:
    """Waits until every host has reached the rendezvous service.

    Call it once, when the run starts. A host that cannot reach the
    coordinator then fails within `timeout_sec`, and rank 0 does not wait for
    a host that never joined until the end of the run.

    Args:
      timeout_sec: How long to wait for the other hosts.

    Raises:
      ControlTimeoutError: If not every host joined in time. On rank 0,
        `missing` holds the ranks that did not join.
      MultihostError: If the coordinator cannot be reached or resolved.
    """
    try:
      self.client.barrier(f"{self.run_id}/barrier/join", timeout_sec)
    except ControlTimeoutError as e:
      if not e.missing:
        raise
      raise ControlTimeoutError(
          f"hosts {list(e.missing)} did not join the run within"
          f" {timeout_sec:g}s: check that every host runs the same command"
          " and can reach"
          f" {_join_host_port(self.cluster.coordinator_host, self.client.port)}",
          e.missing,
      ) from e

  def abort(self, reason: str) -> None:
    """Tells every host to stop the run. See `ControlClient.abort`.

    Args:
      reason: Why this host stops.
    """
    self.client.abort(reason)

  def close(self) -> None:
    """Stops the service on rank 0."""
    if self._server is not None:
      self._server.close()
      self._server = None

  def allgather(
      self, key: str, payload: Json, timeout_sec: float
  ) -> list[Json]:
    """Gathers a small JSON value from every host, indexed by rank."""
    return self.client.gather(f"{self.run_id}/data/{key}", payload, timeout_sec)

  def barrier(self, key: str, timeout_sec: float) -> None:
    """Waits until every host reaches `key`."""
    self.client.barrier(f"{self.run_id}/barrier/{key}", timeout_sec)

  def agree(
      self,
      key: str,
      value: Json,
      timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC,
  ) -> Json:
    """Returns the value that rank 0 gives, on every host.

    For values that each host draws at random but that must be the same on
    every host, such as a nonce. Every host must call this at the same point.

    Args:
      key: A name for the value, used once per run.
      value: This host's value. Only rank 0's value is used.
      timeout_sec: How long to wait for the other hosts.

    Returns:
      Rank 0's value.
    """
    return self.allgather(f"agree/{key}", value, timeout_sec)[0]

  def group_lease(
      self,
      acquire: Callable[[float], Lease],
      timeout_sec: float,
      task: str,
      busy_errors: tuple[type[BaseException], ...] = (
          chip_broker.NoCapacityError,
      ),
  ) -> contextlib.AbstractContextManager[Lease]:
    """Leases the local chips of every host for one task. See `group_lease`."""
    return group_lease(
        self.client,
        acquire,
        timeout_sec,
        key=f"{self.run_id}/lease/{task}",
        busy_errors=busy_errors,
    )

  def agree_port(
      self, key: str, timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC
  ) -> int:
    """Picks a free port on rank 0 and tells every host.

    Args:
      key: A name for the port, used once per run.
      timeout_sec: How long to wait for the other hosts.

    Returns:
      The port, the same on every host.
    """
    port = pick_free_port() if self.cluster.is_coordinator else None
    ports = self.client.gather(f"{self.run_id}/port/{key}", port, timeout_sec)
    return int(ports[0])

  def child_env(
      self,
      task: str,
      role: str,
      block: int,
      timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC,
  ) -> dict[str, str]:
    """Returns the environment of one JAX child, with a new coordinator port.

    Every host must call this for the same child, in the same order.

    Args:
      task: The task the child belongs to.
      role: The role of the child.
      block: The block of the child.
      timeout_sec: How long to wait for the other hosts.

    Returns:
      The variables of `jax_child_env`.
    """
    port = self.agree_port(f"jax/{task}/{role}/{block}", timeout_sec)
    return jax_child_env(self.cluster, port, self.init_timeout_sec)

  def torch_child_envs(
      self,
      task: str,
      role: str,
      block: int,
      local_world_size: int,
      *,
      topology: str = "",
      visible_devices: Sequence[str] = (),
      timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC,
  ) -> list[dict[str, str | None]]:
    """Returns the environment of each local rank of one torch child.

    Every host must call this for the same child, in the same order.

    Args:
      task: The task the child belongs to.
      role: The role of the child.
      block: The block of the child.
      local_world_size: The ranks on this host.
      topology: See `torch_launch_env`.
      visible_devices: See `torch_launch_env`.
      timeout_sec: How long to wait for the other hosts.

    Returns:
      One environment per local rank. See `torch_launch_env`.
    """
    port = self.agree_port(f"torch/{task}/{role}/{block}", timeout_sec)
    return torch_launch_env(
        self.cluster,
        local_world_size,
        port,
        topology=topology,
        visible_devices=visible_devices,
        host_addresses=self._torch_host_addresses(timeout_sec),
    )

  def _torch_host_addresses(self, timeout_sec: float) -> tuple[str, ...]:
    """Returns the address of every host, for the slice builders of torch_tpu.

    With a host list from the platform that names every host, that list.
    Otherwise (explicit options only, or several slices, whose platform list
    names the hosts of one slice), the hosts exchange their addresses once
    per session, at the first torch child. Every host reaches that point
    together, since every host calls `torch_child_envs` for the same
    children.

    Args:
      timeout_sec: How long to wait for the other hosts.

    Returns:
      The address of each host by rank, or () on one host.
    """
    if self.cluster.num_processes < 2 or (
        len(self.cluster.hostnames) == self.cluster.num_processes
    ):
      return ()
    if self._host_addresses is None:
      addresses = self.allgather(
          "torch/host_addresses", _own_address(self.cluster), timeout_sec
      )
      self._host_addresses = tuple(str(address) for address in addresses)
    return self._host_addresses

  def publish_trace(
      self, task: str, role: str, block: int, local_dir: str
  ) -> str:
    """Copies this host's trace of one child to the shared output.

    Args:
      task: The task the child belongs to.
      role: The role of the child.
      block: The block of the child.
      local_dir: The trace directory of the child on this host.

    Returns:
      Where the trace went.
    """
    uri = host_trace_uri(
        self.output_uri,
        f"{self.run_id}/{task}",
        role,
        block,
        self.cluster.process_id,
    )
    upload_dir(local_dir, uri)
    return uri

  def merge_role(
      self,
      task: str,
      role: str,
      block_sample_counts: Sequence[int],
      separator_module: str,
      expected_device_count: int,
      scratch_dir: str,
      timeout_sec: float = _DEFAULT_RENDEZVOUS_TIMEOUT_SEC,
      role_modules: Set[str] | None = None,
      engine_module_prefixes: tuple[str, ...] = (),
      synchronized_start: bool = False,
      cores_per_device: int = 1,
  ) -> MultiHostTiming | None:
    """Waits for every host's traces of a role, then merges them on rank 0.

    Every host calls this after `publish_trace` for all blocks of the role.

    Args:
      task: The task.
      role: The role.
      block_sample_counts: The samples of each block, in block order.
      separator_module: The prefix of the separator module's base name.
      expected_device_count: The devices of the mesh over all hosts.
      scratch_dir: A local directory for downloaded traces.
      timeout_sec: How long to wait for the other hosts.
      role_modules: See `read_window_timing_multi`.
      engine_module_prefixes: See `read_window_timing_multi`.
      synchronized_start: See `merge_host_timings`.
      cores_per_device: See `read_window_timing_multi`.

    Returns:
      On rank 0, the blocks joined in order. A block that fails makes the role
      fail, so that samples stay paired by position. None on other ranks.
    """
    self.barrier(f"traces/{task}/{role}", timeout_sec)
    if not self.cluster.is_coordinator:
      return None
    dirs_by_block = []
    for block in range(len(block_sample_counts)):
      dirs = {}
      for host in range(self.cluster.num_processes):
        uri = host_trace_uri(
            self.output_uri, f"{self.run_id}/{task}", role, block, host
        )
        dirs[host] = download_dir(
            uri, os.path.join(scratch_dir, role, f"block{block}", f"host{host}")
        )
      dirs_by_block.append(dirs)
    return merge_block_timings(
        dirs_by_block,
        block_sample_counts,
        separator_module,
        expected_device_count,
        role_modules=role_modules,
        engine_module_prefixes=engine_module_prefixes,
        synchronized_start=synchronized_start,
        cores_per_device=cores_per_device,
    )
