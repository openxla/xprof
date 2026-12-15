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
"""Cooperative accelerator tenancy for a single host.

On a TPU VM with multiple chips, concurrent benchmark workers need a way to
each claim distinct chips without colliding on chip 0. This module provides
exclusive leases of one or more chips, a strict FIFO wait queue shared by every
process on the host, and automatic reclamation when a holder dies.

Why the engine has to do this at all
------------------------------------
`libtpu` normally refuses to initialize twice on one host, which prevents two
benchmark workers from running concurrently. The escape hatch is
`ALLOW_MULTIPLE_LIBTPU_LOAD=1` combined with `TPU_VISIBLE_DEVICE_PATHS` to pin
each process to its chips. That flag also **disables libtpu's own
arbitration**, so nothing below this module prevents two processes from
claiming the same chip. The broker is the only thing standing between
concurrent users and a pair of workers silently corrupting each other's
measurements.

Who holds the lock
------------------
Each leased chip is an `flock` on an open file descriptor. The kernel releases
it when the last descriptor that shares the lock is closed, for any reason,
including `SIGKILL`.

The orchestrator takes the lock, because it must wait in the queue and report
a busy host before it starts any worker. It then passes the descriptors to the
worker (`Lease.fds`, for `subprocess` `pass_fds`). The worker shares the lock,
so the chip stays leased until both processes have exited. A killed
orchestrator therefore cannot free a chip that an orphaned worker still uses.
The worker finds the descriptors in `XLOOP_LEASE_FDS` and passes them on to any
process it starts on the chip (`inherited_lease_fds`).

Isolation boundary
------------------
This is cooperative tenancy inside one trusted VM. The boundary is a vfio group
plus a process, not a security boundary. It is appropriate for a team sharing a
development VM. It is *not* sufficient for untrusted multi-tenant use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import enum
import errno
import fcntl
import itertools
import json
import logging
import os
import pathlib
import random
import re
import stat
import tempfile
import time
from typing import Any
import uuid

# PCI vendor ID under which Google accelerators enumerate.
GOOGLE_PCI_VENDOR_ID = "0x1ae0"

_PCI_DEVICES_ROOT = "/sys/bus/pci/devices"

# Class directory of accelerators bound to the `accel` kernel driver rather
# than to vfio. Each `accelN` entry names its PCI function in a `pci_address`
# file, and its device node is `/dev/accelN`.
_ACCEL_CLASS_ROOT = "/sys/class/accel"

# Device nodes as seen by this process. Sysfs is not namespaced, so in a
# container it lists every chip on the host. Only the device nodes in this
# process's `/dev` show which of them the process can open.
_DEV_ROOT = "/dev"

_ACCEL_NAME_RE = re.compile(r"^accel\d+$")

# Name of a per-device VFIO node (the iommufd interface). The kernel lists it
# in the PCI function's `vfio-dev` directory, and its node is
# `/dev/vfio/devices/vfioN`.
_VFIO_CDEV_NAME_RE = re.compile(r"^vfio\d+$")

# PCI device IDs of the TPU chips a guest sees, by generation. Other devices
# under the Google vendor ID (network adapters, security chips and the like)
# are common on hosts without accelerators, so the vendor alone is not enough.
_KNOWN_TPU_DEVICE_IDS = frozenset({
    "0x0027",  # v2, v3
    "0x0056",  # v4 lite
    "0x005e",  # v4
    "0x0062",  # v5p
    "0x0063",  # v5e
    "0x006f",  # v6e
    "0x0076",  # 7x
})

# PCI device IDs of the chips that JAX shows as two devices, one per
# TensorCore. Every other chip is one device.
_TWO_DEVICE_CHIP_IDS = frozenset({
    "0x0076",  # 7x
})

# PCI vendor ID of NVIDIA GPUs.
NVIDIA_PCI_VENDOR_ID = "0x10de"

# PCI class prefix of display controllers: VGA (0x0300) and 3D (0x0302). An
# NVIDIA board also has functions of other classes, for example audio, and an
# HGX host has NVSwitch bridges. Those are not GPUs.
DISPLAY_CLASS_PREFIX = "0x03"

# Directory of the NVIDIA kernel driver with one entry per GPU, named by PCI
# address. The `information` file of an entry gives the GPU's device minor, so
# its node is `/dev/nvidia<minor>`.
_NVIDIA_PROC_GPUS_ROOT = "/proc/driver/nvidia/gpus"

_NVIDIA_MINOR_RE = re.compile(r"^Device Minor:\s*(\d+)\s*$", re.MULTILINE)

# Values of `Chip.platform`.
TPU_PLATFORM = "tpu"
GPU_PLATFORM = "gpu"

# The device-selection variable of CUDA. CUDA applies it after the order that
# `CUDA_DEVICE_ORDER` sets. A GPU lease sets both (see `_gpu_lease_env`).
CUDA_SELECTION_ENV = "CUDA_VISIBLE_DEVICES"
CUDA_ORDER_ENV = "CUDA_DEVICE_ORDER"

# The CUDA device order that numbers GPUs as the broker does: by PCI address.
# The CUDA default, `FASTEST_FIRST`, can give another order.
_CUDA_PCI_ORDER = "PCI_BUS_ID"

# Comma-separated PCI device IDs to accept instead of `_KNOWN_TPU_DEVICE_IDS`.
# Set this for a chip generation newer than the list above.
_DEVICE_ID_ALLOWLIST_ENV = "XLOOP_TPU_PCI_DEVICE_IDS"

# Caps how many of the discovered chips the broker uses. When no chip is found
# at all (sysfs not readable, or a CPU-only host such as a test machine), it
# makes that many synthetic chips instead.
_CHIP_COUNT_ENV = "XLOOP_NUM_CHIPS"

# Directory for lock and ticket files, if not the default. Set it to a shared
# bind mount so that containers on one host share leases with each other and
# with the host.
LEASE_DIR_ENV = "XLOOP_LEASE_DIR"

# The lease directory when `XLOOP_LEASE_DIR` is not set. A fixed path, not one
# under `TMPDIR`: users with different `TMPDIR` values must still share one
# directory, or each of them would see every chip as free.
_DEFAULT_LEASE_DIR = "/tmp/xloop_chips"

# Mode of the parent directories that the broker creates for a lease
# directory: other users must be able to reach the lease directory.
_PARENT_DIR_MODE = 0o755

# Comma-separated descriptors that hold the chip locks of the lease a process
# runs under. Set in the lease environment.
LEASE_FDS_ENV = "XLOOP_LEASE_FDS"

# "1" or "0" forces the slice host overrides of `Lease.env` on or off. Needed
# on a multi-host TPU VM slice whose slice settings come from the metadata
# server only, where the environment does not show that the host is part of a
# slice.
_SLICE_HOST_ENV = "XLOOP_SLICE_HOST"

_DEFAULT_ACQUIRE_TIMEOUT_SEC = 1800.0
_POLL_INTERVAL_SEC = 0.25

# A waiter refreshes the modification time of its ticket every time it polls.
# A ticket that is older than this is stale: its waiter is stopped (for
# example with Ctrl-Z) or hung, and younger waiters no longer leave chips to
# it. The waiter gets its place back when it polls again.
_STALE_TICKET_SEC = 10.0

# Most bytes read from a ticket file. Real tickets are far smaller.
_MAX_TICKET_BYTES = 65536

# The device-selection variables libtpu consults, in the order it applies
# them: the first one set wins. The broker must control all of them, not just
# the one it prefers, or an inherited value silently overrides a lease. See
# `Lease.env`.
SELECTION_ENV_VARS = (
    "TPU_VISIBLE_DEVICE_PATHS",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
)

# Every variable that the single-box recipe of `Lease.env` sets or removes,
# beyond chip selection. A multi-host run keeps the platform's values of these,
# so it drops them from the lease environment (see `is_single_box_key`).
SINGLE_BOX_ENV_KEYS = (
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
    "TPU_PROCESS_BOUNDS",
    "TPU_PROCESS_PORT",
    "TPU_PROCESS_ADDRESSES",
    "TPU_PROCESS_ADDRESSES_PATH",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_WORKER_ID",
    "TPU_WORKER_HOSTNAMES",
    "TPU_SKIP_MDS_QUERY",
)

# Prefixes of variables that the single-box recipe removes on a slice host.
SINGLE_BOX_ENV_PREFIXES = ("MEGASCALE_",)

# Whether a lease of more than one chip but fewer than all of them is granted
# as such. On a v6e-4 TPU VM a process that holds 2 of the 4 chips does not
# start: libtpu fails with `START_SESSION failed` for process bounds 1,2,1 and
# 2,1,1, with the chips named by device path or by index. So until a sub-host
# recipe works on hardware, such a request leases the whole host
# (`WHOLE_HOST_NOTE`), and its environment sets no bounds. The block and NUMA
# selection below is kept for when a recipe is found.
SUB_HOST_MULTICHIP = False

# `Lease.note` of a request for several chips that got the whole host.
WHOLE_HOST_NOTE = (
    "sub-host multi-chip leases are not supported on this host; leased the"
    " whole host"
)

_SINGLE_PROCESS_BOUNDS = "1,1,1"

# Lease ports are `_PROCESS_PORT_BASE` plus an offset taken from the first
# chip's PCI bus and device numbers, so that concurrent leases on one host get
# distinct ports. The range stays below the usual ephemeral port range.
_PROCESS_PORT_BASE = 20000
_PROCESS_PORT_SPAN = 8192

# Matches a PCI address like `0000:00:05.0`; group 1 is the slot, shared by the
# functions belonging to one physical chip.
PCI_FUNCTION_RE = re.compile(r"^(?P<slot>[0-9a-f:.]+?)\.(?P<function>\d+)$")

# Matches a PCI slot like `0000:00:05`.
_PCI_SLOT_RE = re.compile(
    r"^(?:[0-9a-f]+:)?(?P<bus>[0-9a-f]+):(?P<device>[0-9a-f]+)$"
)

_TICKET_PREFIX = "ticket_"
_SEQUENCE_FILE_NAME = "queue.seq"
_LEASE_DIR_MODE = 0o1777

# A path that is a symlink is refused, not followed, so that a link planted in
# the shared lease directory cannot redirect a create or `fchmod` to some other
# file. The flags are absent on some platforms.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
# Files in the shared directory are opened without blocking, so that a FIFO
# planted there cannot hang the broker.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)

logger = logging.getLogger(__name__)


class ChipBrokerError(RuntimeError):  # pylint: disable=g-bad-exception-name
  """A lease that cannot be granted, or a lease directory that is unusable."""


class NoChipsFoundError(ChipBrokerError):
  """Discovery found no chip, so there is nothing to broker.

  This is the normal result on a CPU-only host. Callers may run without a
  broker after this error, but not after any other `ChipBrokerError`: those
  mean that chips exist and the broker cannot safely share them.
  """


class NoCapacityError(ChipBrokerError):
  """No chips became free before the acquire timeout.

  The host is busy, not broken: the same request can succeed later. Callers
  report this as a busy status, not as a failure of the work.

  Attributes:
    timeout_sec: How long the request waited.
    capacity: How many chips the broker manages.
    queue_position: Position of the request in the wait queue when it gave up. 1
      is the head of the queue.
    n_chips: How many chips the request asked for.
  """

  def __init__(
      self,
      timeout_sec: float,
      capacity: int,
      queue_position: int,
      n_chips: int = 1,
  ) -> None:
    super().__init__(
        f"no chip available after {timeout_sec:g}s for a lease of"
        f" {n_chips} chip(s) ({capacity} chip(s) managed; queue position"
        f" {queue_position})"
    )
    self.timeout_sec = timeout_sec
    self.capacity = capacity
    self.queue_position = queue_position
    self.n_chips = n_chips

  def to_dict(self) -> dict[str, Any]:
    """Returns the error as a JSON-friendly record."""
    return {
        "timeout_sec": self.timeout_sec,
        "capacity": self.capacity,
        "queue_position": self.queue_position,
        "n_chips": self.n_chips,
    }


class ChipState(enum.Enum):
  """Whether a chip can be leased now."""

  FREE = "FREE"
  LEASED = "LEASED"


class LeaseState(enum.Enum):
  """Whether a lease still holds its chips."""

  ACTIVE = "ACTIVE"
  RELEASED = "RELEASED"


def is_single_box_key(name: str) -> bool:
  """Whether `name` belongs to the single-box recipe of `Lease.env`.

  Args:
    name: An environment variable name.

  Returns:
    True for the names in `SINGLE_BOX_ENV_KEYS` and for names that start with
    a prefix in `SINGLE_BOX_ENV_PREFIXES`.
  """
  return name in SINGLE_BOX_ENV_KEYS or name.startswith(SINGLE_BOX_ENV_PREFIXES)


def is_slice_host(environ: Mapping[str, str] | None = None) -> bool:
  """Whether the environment says this host is part of a larger slice.

  On such a host the platform's variables make a lone libtpu wait for its
  peers. `Lease.env` then adds the overrides that make the host a single box.

  Args:
    environ: The environment to read. None means `os.environ`.

  Returns:
    True if `XLOOP_SLICE_HOST` is "1", or, when it is not set, if
    `TPU_WORKER_HOSTNAMES` lists more than one host or a `MEGASCALE_` variable
    is set.
  """
  environ = os.environ if environ is None else environ
  forced = environ.get(_SLICE_HOST_ENV, "").strip().lower()
  if forced in ("1", "true", "yes"):
    return True
  if forced in ("0", "false", "no"):
    return False
  hostnames = environ.get("TPU_WORKER_HOSTNAMES", "").split(",")
  if len([name for name in hostnames if name.strip()]) > 1:
    return True
  return any(name.startswith(SINGLE_BOX_ENV_PREFIXES) for name in environ)


def _parse_bounds(raw: str) -> tuple[int, int, int] | None:
  parts = [part.strip() for part in raw.split(",")]
  if len(parts) != 3:
    return None
  try:
    x, y, z = (int(part) for part in parts)
  except ValueError:
    return None
  if min(x, y, z) < 1:
    return None
  return x, y, z


def host_chip_bounds(
    num_chips: int, environ: Mapping[str, str] | None = None
) -> tuple[int, int, int]:
  """Returns the chip layout of this host as `(x, y, z)`.

  Args:
    num_chips: Number of chips that this process can use.
    environ: The environment to read. None means `os.environ`.

  Returns:
    `TPU_CHIPS_PER_HOST_BOUNDS` if it is set and valid. Else the layout of the
    standard hosts with that many chips: 1 -> (1, 1, 1), 2 -> (2, 1, 1),
    4 -> (2, 2, 1), 8 -> (2, 4, 1), and (n, 1, 1) for other counts.
  """
  environ = os.environ if environ is None else environ
  parsed = _parse_bounds(environ.get("TPU_CHIPS_PER_HOST_BOUNDS", ""))
  if parsed is not None:
    return parsed
  if num_chips == 4:
    return 2, 2, 1
  if num_chips == 8:
    return 2, 4, 1
  return max(num_chips, 1), 1, 1


def chips_per_process_bounds(n_chips: int, host_bounds: Sequence[int]) -> str:
  """Returns `TPU_CHIPS_PER_PROCESS_BOUNDS` for a block of `n_chips` chips.

  Chips in PCI order fill the host's x axis first, so a block of 2 aligned
  chips is `2,1,1` on a 2x2 host and a block of 4 is `2,2,1` on a 2x4 host.

  Args:
    n_chips: Chips in the block.
    host_bounds: The host layout, from `host_chip_bounds`.

  Returns:
    The bounds as `x,y,z`.

  Raises:
    ValueError: If no box of `n_chips` chips fits the host layout.
  """
  host_x, host_y, host_z = host_bounds
  if n_chips == host_x * host_y * host_z:
    return f"{host_x},{host_y},{host_z}"
  x = min(n_chips, host_x)
  if n_chips >= 1 and n_chips % x == 0 and n_chips // x <= host_y:
    return f"{x},{n_chips // x},1"
  raise ValueError(
      f"no box of {n_chips} chip(s) fits a host of"
      f" {host_x}x{host_y}x{host_z} chips"
  )


@dataclasses.dataclass(frozen=True)
class Chip:
  """One physical accelerator that this process can open.

  Attributes:
    index: Logical index, `0..n-1`, among the chips that discovery returns, in
      the order of the libtpu device scanner: sorted device path strings, so
      `/dev/vfio/10` comes before `/dev/vfio/9`. In a container that holds a
      subset of the host's chips, this is not the host-wide position of the
      chip.
    pci_slot: PCI slot shared by the chip's functions, e.g. `0000:00:05`. This
      is the same in every process on the host, so leases are keyed on it.
    device_path: The device node that pins a worker to the chip:
      `/dev/vfio/<group>` (or `/dev/vfio/devices/vfioN`) for a chip bound to
      vfio, `/dev/accelN` for a chip bound to the `accel` driver. The first of
      `device_paths`. None only for the synthetic chips of `XLOOP_NUM_CHIPS`.
    numa_node: The NUMA node of the chip's PCI function, from sysfs. None if
      sysfs does not report one.
    devices_per_chip: How many devices a framework shows for the chip: 2 on
      TPU7x, one per TensorCore, else 1. Synthetic chips have 1.
    device_paths: Every device node of the chip that this process can open, one
      per PCI function, in function order. A TPU7x chip has a function and an
      IOMMU group per TensorCore, so it can have two. Empty for chips that were
      not discovered (synthetic or made by hand); see `nodes`.
    device_indices: The device ordinals of the chip's devices when no device
      selection variable is set, as the libtpu scanner numbers them: the
      openable nodes of every discovered chip in sorted path order, each node
      giving `devices_per_chip / len(device_paths)` devices. Empty for chips
      that were not discovered. For a GPU, the CUDA ordinal in PCI address order
      among the GPUs that this process can open.
    platform: `TPU_PLATFORM` or `GPU_PLATFORM`. A GPU is an NVIDIA GPU with the
      node `/dev/nvidia<minor>`, and its lease sets CUDA variables instead of
      libtpu ones.
  """

  index: int
  pci_slot: str
  device_path: str | None
  numa_node: int | None = None
  devices_per_chip: int = 1
  device_paths: tuple[str, ...] = ()
  device_indices: tuple[int, ...] = ()
  platform: str = TPU_PLATFORM

  @property
  def nodes(self) -> tuple[str, ...]:
    """The chip's device nodes: `device_paths`, else `device_path` alone."""
    if self.device_paths:
      return self.device_paths
    return (self.device_path,) if self.device_path else ()

  @property
  def lease_key(self) -> str:
    """Name of the chip in the lease directory.

    Keyed on the PCI slot, not on `index`. Two processes on one host can see
    different subsets of the chips, for example when each has its own
    `TPU_VISIBLE_DEVICE_PATHS`. Then one chip can have a different index in
    each process, and index-keyed locks would let both lease it.
    """
    return re.sub(r"[^0-9A-Za-z]", "_", self.pci_slot)

  @property
  def process_port(self) -> int:
    """The TPU runtime port of a lease that starts at this chip.

    Taken from the PCI bus and device numbers, which differ between the chips
    of a host. Only one lease can hold the chip, so concurrent leases on the
    host get distinct ports. Synthetic chips use their index.
    """
    match = _PCI_SLOT_RE.match(self.pci_slot.lower())
    if match:
      offset = int(match.group("bus"), 16) * 32 + int(match.group("device"), 16)
    else:
      offset = self.index
    return _PROCESS_PORT_BASE + offset % _PROCESS_PORT_SPAN

  def env(
      self,
      multihost: bool = False,
      environ: Mapping[str, str] | None = None,
  ) -> dict[str, str | None]:
    """Environment that pins one process to this chip alone.

    Args:
      multihost: See `Lease.env`.
      environ: See `Lease.env`.

    Returns:
      Variables to apply. A None value means remove the variable.
    """
    return _lease_env(
        (self,),
        bounds=_SINGLE_PROCESS_BOUNDS,
        host_bounds="",
        port=self.process_port,
        fds=(),
        multihost=multihost,
        environ=os.environ if environ is None else environ,
    )


def _lease_env(
    chips: Sequence[Chip],
    *,
    bounds: str,
    host_bounds: str,
    port: int,
    fds: Sequence[int],
    multihost: bool,
    environ: Mapping[str, str],
) -> dict[str, str | None]:
  """Builds the environment of `Lease.env`; see there.

  Args:
    chips: The leased chips.
    bounds: `TPU_CHIPS_PER_PROCESS_BOUNDS` of the lease. Empty for a whole-host
      lease, which leaves the bounds and the port to libtpu.
    host_bounds: The host's chip layout as `x,y,z`, used on a slice host when
      the platform does not set `TPU_CHIPS_PER_HOST_BOUNDS`. May be empty.
    port: `TPU_PROCESS_PORT` of the lease.
    fds: The lease's lock descriptors.
    multihost: Leave the slice settings to the platform.
    environ: The environment the worker inherits.

  Returns:
    Variables to apply. A None value means remove the variable.
  """
  if chips and all(chip.platform == GPU_PLATFORM for chip in chips):
    return _gpu_lease_env(chips, fds)
  env: dict[str, str | None] = {
      # Permit a second libtpu in this host. Necessary for concurrency, and
      # the reason this broker must exist.
      "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
  }
  env.update({name: None for name in SELECTION_ENV_VARS})
  paths = [chip.device_path for chip in chips]
  if fds:
    env[LEASE_FDS_ENV] = _describe_fds(fds)
  if not all(paths):
    # Only synthetic chips have no device node; the index is all there is.
    # They stand for chips the broker cannot see, often on a host with no
    # accelerator at all, so no runtime topology is set for them: some
    # framework builds turn those variables into runtime flags at import
    # time, and a build without a TPU runtime rejects the flags.
    env["TPU_VISIBLE_DEVICES"] = ",".join(str(chip.index) for chip in chips)
    return env
  # Names the devices rather than indices into an ordering the worker has to
  # agree on. libtpu accepts `/dev/vfio/<group>` and `/dev/accelN`. A chip
  # with a node per TensorCore (TPU7x) is named by its first node only, as
  # in earlier releases, which ran with two devices per chip on TPU7x.
  env["TPU_VISIBLE_DEVICE_PATHS"] = ",".join(str(path) for path in paths)
  if multihost:
    return env

  if bounds:
    # One process that owns exactly the leased chips. The platform may have
    # set bounds for the whole host (GKE sets `2,2,1` on a 4-chip TPU7x
    # node), and the process bounds outrank the host bounds in libtpu.
    env["TPU_CHIPS_PER_PROCESS_BOUNDS"] = bounds
    env["TPU_PROCESS_BOUNDS"] = _SINGLE_PROCESS_BOUNDS
    # A port of its own, so that concurrent workers on the host do not share
    # the runtime's default port. Without an address list libtpu derives one
    # from the worker hostnames with its default port, which would not match.
    # The same pair is what multi-process serving sets per process.
    env["TPU_PROCESS_PORT"] = str(port)
    env["TPU_PROCESS_ADDRESSES"] = f"localhost:{port}"
    env["TPU_PROCESS_ADDRESSES_PATH"] = None
  if is_slice_host(environ):
    # The host is part of a larger slice, but this process runs alone. Make
    # libtpu treat the host as the whole slice instead of waiting for peers.
    # The metadata server would give the slice values again, so it is off.
    env["TPU_HOST_BOUNDS"] = _SINGLE_PROCESS_BOUNDS
    env["TPU_WORKER_ID"] = "0"
    env["TPU_WORKER_HOSTNAMES"] = "localhost"
    env["TPU_SKIP_MDS_QUERY"] = "true"
    if (
        not bounds
        and host_bounds
        and not environ.get("TPU_CHIPS_PER_HOST_BOUNDS")
    ):
      # Without the metadata server, a whole-host process learns the host's
      # layout only from the environment.
      env["TPU_CHIPS_PER_HOST_BOUNDS"] = host_bounds
    for name in environ:
      if name.startswith(SINGLE_BOX_ENV_PREFIXES):
        env[name] = None
  return env


def _gpu_lease_env(
    chips: Sequence[Chip], fds: Sequence[int]
) -> dict[str, str | None]:
  """Builds the environment of a lease of NVIDIA GPUs.

  CUDA numbers the GPUs it can open. With `CUDA_DEVICE_ORDER=PCI_BUS_ID` the
  order is by PCI address, which is the order of `Chip.device_indices`. The
  lease sets both variables, so a value that the worker inherits cannot select
  other GPUs. A GPU lease sets no libtpu variable: no process bounds, no port
  and no slice overrides.

  Args:
    chips: The leased GPUs.
    fds: The lease's lock descriptors.

  Returns:
    Variables to apply.
  """
  ordinals = []
  for chip in chips:
    ordinals.extend(chip.device_indices or (chip.index,))
  env: dict[str, str | None] = {
      CUDA_SELECTION_ENV: ",".join(str(ordinal) for ordinal in ordinals),
      CUDA_ORDER_ENV: _CUDA_PCI_ORDER,
  }
  if fds:
    env[LEASE_FDS_ENV] = _describe_fds(fds)
  return env


def _read_sysfs(path: pathlib.Path) -> str | None:
  try:
    return path.read_text().strip()
  except (OSError, ValueError):
    # ValueError covers undecodable contents.
    return None


def _iommu_group(device_path: pathlib.Path) -> str | None:
  """Returns the IOMMU group number for a PCI device, if it has one."""
  try:
    target = (device_path / "iommu_group").resolve()
  except (OSError, RuntimeError):
    # RuntimeError is what older Pythons raise on a symlink loop.
    return None
  name = target.name
  return name if name.isdigit() else None


def _numa_node(device_path: pathlib.Path) -> int | None:
  """Returns the NUMA node of a PCI device, or None if sysfs has none."""
  raw = _read_sysfs(device_path / "numa_node")
  try:
    node = int(raw) if raw is not None else -1
  except ValueError:
    return None
  # The kernel reports -1 when the platform does not say.
  return node if node >= 0 else None


def _vfio_cdev_nodes(device_path: pathlib.Path) -> tuple[str, ...]:
  """Returns the per-device VFIO nodes (iommufd) of a PCI function.

  A function bound to vfio with the cdev interface has a `vfio-dev/vfioN`
  entry in sysfs, and its node is `/dev/vfio/devices/vfioN`.

  Args:
    device_path: The function's directory under the PCI device tree.

  Returns:
    The node paths, sorted. Empty if the function has none.
  """
  try:
    names = sorted(os.listdir(device_path / "vfio-dev"))
  except OSError:
    return ()
  return tuple(
      f"{_DEV_ROOT}/vfio/devices/{name}"
      for name in names
      if _VFIO_CDEV_NAME_RE.match(name)
  )


def device_id_allowlist(environ: Mapping[str, str]) -> frozenset[str]:
  """Returns the TPU PCI device IDs that count as chips, in lowercase.

  Args:
    environ: The environment. `XLOOP_TPU_PCI_DEVICE_IDS`, a comma-separated
      list, replaces the known IDs when it is set.

  Returns:
    The device IDs, such as `0x006f`.
  """
  raw = environ.get(_DEVICE_ID_ALLOWLIST_ENV, "").strip()
  if not raw:
    return _KNOWN_TPU_DEVICE_IDS
  return frozenset(
      part.strip().lower() for part in raw.split(",") if part.strip()
  )


@dataclasses.dataclass(frozen=True)
class _PciFunction:
  """One PCI function of a TPU chip, before its device node is chosen.

  Attributes:
    slot: The PCI slot that the chip's functions share.
    function: The function number, e.g. 1 for `0000:00:05.1`.
    iommu_group: The function's IOMMU group. None when it has none.
    cdev_nodes: The function's per-device VFIO nodes, see `_vfio_cdev_nodes`.
    numa_node: The function's NUMA node, or None.
    device_id: The PCI device ID, lower case.
  """

  slot: str
  function: int
  iommu_group: str | None
  cdev_nodes: tuple[str, ...]
  numa_node: int | None
  device_id: str

  @property
  def vfio_nodes(self) -> tuple[str, ...]:
    """The vfio nodes that open this function, group node first."""
    group = (
        (f"{_DEV_ROOT}/vfio/{self.iommu_group}",) if self.iommu_group else ()
    )
    return group + self.cdev_nodes


def _probe_device(
    device_path: pathlib.Path, allowlist: frozenset[str]
) -> _PciFunction | None:
  """Classifies one PCI function.

  Args:
    device_path: The function's directory under the PCI device tree.
    allowlist: Accepted PCI device IDs, lower case.

  Returns:
    The function if it belongs to an accelerator, else None. Its group is
    None when the function is not bound to vfio.
  """
  if _read_sysfs(device_path / "vendor") != GOOGLE_PCI_VENDOR_ID:
    return None
  device_id = _read_sysfs(device_path / "device")
  if device_id is None or device_id.lower() not in allowlist:
    return None

  match = PCI_FUNCTION_RE.match(device_path.name)
  slot = match.group("slot") if match else device_path.name
  return _PciFunction(
      slot=slot,
      function=int(match.group("function")) if match else 0,
      iommu_group=_iommu_group(device_path),
      cdev_nodes=_vfio_cdev_nodes(device_path),
      numa_node=_numa_node(device_path),
      device_id=device_id.lower(),
  )


def _accel_nodes_by_slot(accel_class_root: str) -> dict[str, str]:
  """Maps a PCI slot to the `accelN` device of a chip on the `accel` driver.

  Chips that are not bound to vfio (for example v4 and v5p) have a device node
  `/dev/accelN`. The class entry `accelN` names its PCI function in a
  `pci_address` file. libtpu's device scanner reads that same file. If the file
  is absent, the standard `device` link to the PCI function is used.

  Args:
    accel_class_root: Root of the `accel` class tree.

  Returns:
    `accelN` names keyed by PCI slot. Empty if the tree is absent or
    unreadable.
  """
  root = pathlib.Path(accel_class_root)
  try:
    entries = sorted(root.iterdir()) if root.is_dir() else []
  except OSError as e:
    logger.warning("cannot enumerate %s: %s", accel_class_root, e)
    return {}
  nodes: dict[str, str] = {}
  for entry in entries:
    if not _ACCEL_NAME_RE.match(entry.name):
      continue
    address = _read_sysfs(entry / "pci_address")
    if not address:
      try:
        address = (entry / "device").resolve().name
      except (OSError, RuntimeError):
        continue
    match = PCI_FUNCTION_RE.match(address.lower())
    if match:
      nodes.setdefault(match.group("slot"), entry.name)
  return nodes


def _node_is_open_to_us(dev_root: str, device_path: str) -> bool:
  """Whether this process can use the device node `device_path`.

  The same test as the TPU runtimes: the node must be a character device that
  this process can read and write. A sandbox can put an empty regular file, or
  a node without write access, at the path of a chip that it does not give to
  the process. The node is not opened, because only one process at a time can
  open a vfio group.

  Args:
    dev_root: Directory that stands for `/dev`.
    device_path: Absolute node path under `/dev`, e.g. `/dev/vfio/12` or
      `/dev/vfio/devices/vfio0`.

  Returns:
    True if the node is a character device with read and write access.
  """
  local = os.path.join(dev_root, os.path.relpath(device_path, _DEV_ROOT))
  try:
    info = os.stat(local)
  except OSError:
    return False
  if not stat.S_ISCHR(info.st_mode):
    return False
  return os.access(
      local,
      os.R_OK | os.W_OK,
      effective_ids=os.access in os.supports_effective_ids,
  )


def _platform_selection(
    environ: Mapping[str, str],
) -> tuple[str, list[str]] | None:
  """Returns the selection variable that libtpu would apply, if one is set.

  libtpu applies the first non-empty variable of `SELECTION_ENV_VARS`.

  Args:
    environ: The environment to read.

  Returns:
    `(name, entries)` for that variable, or None if none is set.
  """
  for name in SELECTION_ENV_VARS:
    raw = environ.get(name, "").strip()
    if raw:
      return name, [part.strip() for part in raw.split(",") if part.strip()]
  return None


def _all_nodes(chips: Sequence[Chip]) -> list[str]:
  """Returns the device nodes of every chip, in chip order."""
  nodes = []
  for chip in chips:
    nodes.extend(chip.nodes)
  return nodes


def _apply_platform_selection(
    candidates: list[Chip], environ: Mapping[str, str]
) -> list[Chip]:
  """Keeps only the chips that a platform selection variable allows.

  A platform (for example a container runtime) can set a selection variable
  before XLoop starts. The broker must not hand out a chip outside that set.

  `TPU_VISIBLE_DEVICE_PATHS` lists device nodes, so it is compared by path. The
  index variables count the device nodes that libtpu's scanner finds: the nodes
  this process can open, in sorted path order. The same order is used here.
  Each node of a chip with several (TPU7x) counts once.

  A chip is kept if the selection allows one of its nodes. It keeps only the
  allowed nodes, so that a lease pins the worker to those.

  Args:
    candidates: Each chip this process can open, with its device nodes.
    environ: The environment to read.

  Returns:
    The candidates that the platform allows, in their original order.
  """
  selection = _platform_selection(environ)
  if selection is None:
    return candidates
  name, entries = selection
  if name == "TPU_VISIBLE_DEVICE_PATHS":
    allowed = {os.path.normpath(entry) for entry in entries}
  else:
    scanner_order = sorted(_all_nodes(candidates))
    allowed = set()
    for entry in entries:
      try:
        position = int(entry)
      except ValueError:
        logger.warning("ignoring %s entry %r: not an integer", name, entry)
        continue
      if 0 <= position < len(scanner_order):
        allowed.add(scanner_order[position])
  kept = []
  for chip in candidates:
    nodes = tuple(n for n in chip.nodes if os.path.normpath(n) in allowed)
    if nodes:
      kept.append(
          dataclasses.replace(chip, device_path=nodes[0], device_paths=nodes)
      )
  logger.info(
      "%s=%s allows %d of %d chip(s)",
      name,
      ",".join(entries),
      len(kept),
      len(candidates),
  )
  return kept


def _chip_count_limit(environ: Mapping[str, str]) -> int | None:
  raw = environ.get(_CHIP_COUNT_ENV, "").strip()
  if not raw:
    return None
  try:
    return max(int(raw), 0)
  except ValueError:
    logger.warning("ignoring %s=%r: not an integer", _CHIP_COUNT_ENV, raw)
    return None


def _chip_nodes(
    functions: Sequence[_PciFunction],
    accel_node: str | None,
    dev_root: str,
) -> tuple[list[str], list[str]]:
  """Chooses the device nodes of one chip.

  Each PCI function of the chip gives at most one node: its vfio group node,
  else its per-device vfio node. Sibling functions that share a group give one
  node. If no vfio node can be opened, the chip's `accel` node is used. A chip
  has an IOMMU group whenever the host has an IOMMU, also when it is bound to
  the `accel` driver, so that case is common.

  Args:
    functions: The chip's PCI functions, in function order.
    accel_node: The chip's `accel` node, e.g. `/dev/accel0`, or None.
    dev_root: Directory that stands for `/dev`.

  Returns:
    The nodes that this process can open, and every node that was tried.
  """
  tried: list[str] = []
  usable: list[str] = []
  for function in functions:
    for node in function.vfio_nodes:
      if node not in tried:
        tried.append(node)
      if node in usable:
        break
      if _node_is_open_to_us(dev_root, node):
        usable.append(node)
        break
  if not usable and accel_node:
    tried.append(accel_node)
    if _node_is_open_to_us(dev_root, accel_node):
      usable.append(accel_node)
  return usable, tried


def _scanner_device_ordinals(
    chips: Sequence[Chip],
) -> dict[str, tuple[int, ...]]:
  """Numbers the devices of `chips` as the libtpu device scanner does.

  The scanner lists the device nodes that the process can open in sorted path
  order, so `/dev/vfio/10` comes before `/dev/vfio/9`. A chip with one node
  per TensorCore gives one device per node. A chip with fewer nodes than
  devices gives the rest from the same node.

  Args:
    chips: Every discovered chip, before any selection variable applies.

  Returns:
    The device ordinals of each node, keyed by node path.
  """
  owner = {}
  for chip in chips:
    for node in chip.nodes:
      owner[node] = chip
  ordinals: dict[str, tuple[int, ...]] = {}
  next_ordinal = 0
  for node in sorted(owner):
    chip = owner[node]
    per_node = max(chip.devices_per_chip // len(chip.nodes), 1)
    ordinals[node] = tuple(range(next_ordinal, next_ordinal + per_node))
    next_ordinal += per_node
  return ordinals


def _discover_real_chips(
    pci_root: str,
    dev_root: str,
    accel_class_root: str,
    environ: Mapping[str, str],
) -> list[Chip]:
  """Returns the chips found on the PCI bus that this process can open.

  Args:
    pci_root: Root of the PCI device tree.
    dev_root: Directory that stands for `/dev`.
    accel_class_root: Root of the `accel` class tree.
    environ: The environment to read.

  Returns:
    The chips that the platform selection allows, in libtpu scanner order,
    with `device_indices` set. Their `index` is not set yet.
  """
  # Sysfs can be absent, unreadable or only partly readable (containers,
  # sandboxes, hosts without a PCI bus). None of that is an error: it means
  # this host has no chips the broker can see, so discovery degrades to
  # skipping what it cannot read rather than failing the run.
  root = pathlib.Path(pci_root)
  try:
    if not root.is_dir():
      return []
    entries = sorted(root.iterdir())
  except OSError as e:
    logger.warning("cannot enumerate %s: %s", pci_root, e)
    return []

  allowlist = device_id_allowlist(environ)
  functions_by_slot: dict[str, list[_PciFunction]] = {}
  for device_path in entries:
    try:
      found = _probe_device(device_path, allowlist)
    except OSError as e:
      logger.warning("skipping %s: %s", device_path, e)
      continue
    if found is not None:
      functions_by_slot.setdefault(found.slot, []).append(found)

  accel_nodes = _accel_nodes_by_slot(accel_class_root)
  candidates: list[Chip] = []
  for slot, functions in sorted(functions_by_slot.items()):
    functions.sort(key=lambda function: function.function)
    accel_node = (
        f"{_DEV_ROOT}/{accel_nodes[slot]}" if slot in accel_nodes else None
    )
    usable, tried = _chip_nodes(functions, accel_node, dev_root)
    if not usable:
      logger.info(
          "skipping chip %s: no usable device node among %s",
          slot,
          tried or "(no vfio group and no accel device)",
      )
      continue
    numa_nodes = [f.numa_node for f in functions if f.numa_node is not None]
    candidates.append(
        Chip(
            index=-1,
            pci_slot=slot,
            device_path=usable[0],
            numa_node=numa_nodes[0] if numa_nodes else None,
            devices_per_chip=(
                2 if functions[0].device_id in _TWO_DEVICE_CHIP_IDS else 1
            ),
            device_paths=tuple(usable),
        )
    )
  # Ordinals count every chip this process can open, also those that the
  # platform selection drops: a worker that clears the selection and names a
  # device by index sees all of them.
  ordinals = _scanner_device_ordinals(candidates)
  kept = [
      dataclasses.replace(
          chip,
          device_indices=tuple(
              sorted(
                  itertools.chain.from_iterable(
                      ordinals[node] for node in chip.nodes
                  )
              )
          ),
      )
      for chip in _apply_platform_selection(candidates, environ)
  ]
  return sorted(kept, key=lambda chip: chip.device_indices)


def _nvidia_minor(nvidia_proc_root: str, address: str) -> int | None:
  """Returns the device minor of the NVIDIA GPU at PCI `address`, if known."""
  text = _read_sysfs(pathlib.Path(nvidia_proc_root) / address / "information")
  match = _NVIDIA_MINOR_RE.search(text or "")
  return int(match.group(1)) if match else None


def _apply_cuda_selection(
    candidates: list[Chip], environ: Mapping[str, str]
) -> list[Chip]:
  """Keeps only the GPUs that a platform `CUDA_VISIBLE_DEVICES` allows.

  CUDA reads the entries as ordinals and stops at the first entry that is not a
  valid ordinal. A set but empty value hides every GPU. The ordinals are read
  in PCI address order, which is the CUDA order when `CUDA_DEVICE_ORDER` is
  `PCI_BUS_ID`, and in practice also on a host of identical GPUs.

  Args:
    candidates: Each GPU this process can open, in PCI address order, with
      `device_indices` set.
    environ: The environment to read.

  Returns:
    The candidates that the platform allows, in their original order.
  """
  if CUDA_SELECTION_ENV not in environ:
    return candidates
  raw = environ[CUDA_SELECTION_ENV]
  allowed = set()
  for entry in raw.split(","):
    try:
      ordinal = int(entry.strip())
    except ValueError:
      break
    if not 0 <= ordinal < len(candidates):
      break
    allowed.add(ordinal)
  kept = [chip for chip in candidates if chip.device_indices[0] in allowed]
  logger.info(
      "%s=%s allows %d of %d GPU(s)",
      CUDA_SELECTION_ENV,
      raw,
      len(kept),
      len(candidates),
  )
  return kept


def _discover_gpus(
    pci_root: str,
    dev_root: str,
    nvidia_proc_root: str,
    environ: Mapping[str, str],
) -> list[Chip]:
  """Returns the NVIDIA GPUs found on the PCI bus that this process can open.

  A GPU is a display-class PCI function of the NVIDIA vendor. Its node is
  `/dev/nvidia<minor>`, with the minor from the driver's `information` file.
  If the driver directory is not readable, the minor is taken to be the GPU's
  position in PCI address order, which is how the driver numbers GPUs by
  default. As for TPUs, a GPU is kept only if its node is a character device
  that this process can read and write: a container sees every GPU of the host
  in sysfs, but only the nodes of its own GPUs.

  Args:
    pci_root: Root of the PCI device tree.
    dev_root: Directory that stands for `/dev`.
    nvidia_proc_root: Root of the NVIDIA driver's per-GPU directories.
    environ: The environment to read.

  Returns:
    The GPUs that a platform `CUDA_VISIBLE_DEVICES` allows, in PCI address
    order, with `device_indices` set. Their `index` is not set yet.
  """
  root = pathlib.Path(pci_root)
  try:
    if not root.is_dir():
      return []
    entries = sorted(root.iterdir())
  except OSError as e:
    logger.warning("cannot enumerate %s: %s", pci_root, e)
    return []
  addresses = [
      entry
      for entry in entries
      if _read_sysfs(entry / "vendor") == NVIDIA_PCI_VENDOR_ID
      and (_read_sysfs(entry / "class") or "").startswith(DISPLAY_CLASS_PREFIX)
  ]
  candidates: list[Chip] = []
  for position, entry in enumerate(addresses):
    minor = _nvidia_minor(nvidia_proc_root, entry.name)
    if minor is None:
      minor = position
    node = f"{_DEV_ROOT}/nvidia{minor}"
    if not _node_is_open_to_us(dev_root, node):
      logger.info("skipping GPU %s: %s is not usable", entry.name, node)
      continue
    match = PCI_FUNCTION_RE.match(entry.name)
    candidates.append(
        Chip(
            index=-1,
            pci_slot=match.group("slot") if match else entry.name,
            device_path=node,
            numa_node=_numa_node(entry),
            device_paths=(node,),
            device_indices=(len(candidates),),
            platform=GPU_PLATFORM,
        )
    )
  return _apply_cuda_selection(candidates, environ)


def discover_chips(
    pci_root: str = _PCI_DEVICES_ROOT,
    dev_root: str = _DEV_ROOT,
    accel_class_root: str = _ACCEL_CLASS_ROOT,
    environ: Mapping[str, str] | None = None,
    nvidia_proc_root: str = _NVIDIA_PROC_GPUS_ROOT,
) -> list[Chip]:
  """Enumerates the accelerators that this process can open.

  Discovery reads sysfs rather than asking JAX, because initializing JAX claims
  every visible chip -- which is precisely what the broker exists to prevent.

  A chip may expose several PCI functions; they share a slot and are collapsed
  into one entry, which keeps the device node of each function (TPU7x has a
  function and an IOMMU group per TensorCore). The chips are ordered as the
  libtpu device scanner orders their nodes: by sorted path string. Processes
  that see the same chips therefore agree on the indices, and an index is the
  position that libtpu gives the chip.

  Sysfs is not namespaced: in a container that holds 4 of a host's 8 chips,
  the PCI tree still lists 8. A chip is therefore kept only if one of its
  device nodes (`/dev/vfio/<group>` or `/dev/vfio/devices/vfioN`, else
  `/dev/accelN`) is a character device that this process can read and write.
  A chip with no such node is skipped, and so is a chip that a selection
  variable set by the platform does not allow (see
  `_apply_platform_selection`).

  A host with no TPU chip is searched for NVIDIA GPUs (see `_discover_gpus`).
  Their leases set `CUDA_VISIBLE_DEVICES` instead of the libtpu variables.

  `XLOOP_NUM_CHIPS=N` keeps the first N of the chips found. Only if no chip is
  found at all does it make N synthetic chips, which have no device node. On a
  real host whose sysfs is not readable, their locks do not coordinate with
  the locks of processes that can read sysfs.

  Args:
    pci_root: Root of the PCI device tree. Overridable for testing.
    dev_root: Directory to look for device nodes in. Overridable for testing.
      The returned paths always start with `/dev`.
    accel_class_root: Root of the `accel` class tree. Overridable for testing.
    environ: The environment to read the selection variables,
      `XLOOP_TPU_PCI_DEVICE_IDS` and `XLOOP_NUM_CHIPS` from. None means
      `os.environ`.
    nvidia_proc_root: Root of the NVIDIA driver's per-GPU directories.
      Overridable for testing.

  Returns:
    The chips, in libtpu scanner order (GPUs in PCI address order). Empty if
    none are found, which is the normal result on a CPU-only host.
  """
  environ = os.environ if environ is None else environ
  chips = _discover_real_chips(pci_root, dev_root, accel_class_root, environ)
  if not chips:
    chips = _discover_gpus(pci_root, dev_root, nvidia_proc_root, environ)
  limit = _chip_count_limit(environ)
  if limit is not None:
    if chips:
      if limit < len(chips):
        logger.info(
            "%s=%d keeps %d of %d chip(s)",
            _CHIP_COUNT_ENV,
            limit,
            limit,
            len(chips),
        )
      chips = chips[:limit]
    else:
      chips = [
          Chip(
              index=i,
              pci_slot=f"synthetic:{i}",
              device_path=None,
              device_indices=(i,),
          )
          for i in range(limit)
      ]
  return [dataclasses.replace(chip, index=i) for i, chip in enumerate(chips)]


def default_lease_dir(environ: Mapping[str, str] | None = None) -> str:
  """Returns the directory holding lock and ticket files.

  One directory per host, not per user. A chip is a host-global resource: if
  each user got their own lease namespace, two users on one VM would each see
  every chip as free, lease the same one, and collide on the hardware -- which
  is exactly what the broker exists to prevent. Shared tenancy has to mean
  shared across everyone on the host.

  The default is the fixed path `/tmp/xloop_chips`. It does not follow
  `TMPDIR`, because users with different `TMPDIR` values would otherwise get
  different directories and could lease the same chip. Under `/tmp` the state
  disappears on reboot, which is also what makes a stale lease from a crashed
  run self-healing. `XLOOP_LEASE_DIR` overrides it, for example with a
  directory that is bind mounted into every container on the host.

  Args:
    environ: The environment to read `XLOOP_LEASE_DIR` from. None means
      `os.environ`.

  Returns:
    An absolute directory path. Not created; `ChipBroker` creates and checks
    it.
  """
  environ = os.environ if environ is None else environ
  override = environ.get(LEASE_DIR_ENV, "").strip()
  if override:
    return os.path.abspath(override)
  return _DEFAULT_LEASE_DIR


def _make_lease_dir(path: pathlib.Path) -> None:
  """Creates the lease directory and any missing parent directory.

  A parent directory gets mode 0o755, so that other users can reach the lease
  directory. The lease directory itself is created private, and
  `_ensure_lease_dir` then gives it its shared mode. The modes are set
  explicitly, because `mkdir` masks them with the umask.

  Args:
    path: The lease directory.

  Raises:
    ChipBrokerError: If a directory cannot be created.
  """
  missing = []
  current = path
  while not os.path.lexists(current):
    missing.append(current)
    if current.parent == current:
      break
    current = current.parent
  for directory in reversed(missing):
    is_leaf = directory == path
    try:
      os.mkdir(directory, 0o700 if is_leaf else _PARENT_DIR_MODE)
    except FileExistsError:
      continue
    except OSError as e:
      raise ChipBrokerError(
          f"cannot create lease directory {directory}: {e}"
      ) from e
    if is_leaf:
      continue
    try:
      fd = os.open(directory, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
    except OSError:
      continue
    try:
      os.fchmod(fd, _PARENT_DIR_MODE)
    except OSError as e:
      logger.warning(
          "cannot set mode %o on %s: %s", _PARENT_DIR_MODE, directory, e
      )
    finally:
      os.close(fd)


def _ensure_lease_dir(path: pathlib.Path) -> None:
  """Creates or checks the lease directory so that users can share it safely.

  The directory must be a real directory (not a symlink) with mode 1777 like
  `/tmp`: anyone may add a lock, and the sticky bit stops one user from
  removing another's. A directory of this user with another mode is fixed. A
  directory of root with another mode is refused.

  A directory of another user is accepted only with mode 1777. That is the
  normal case on a shared host: the first user to run XLoop creates it. Its
  owner can still remove the files of others, so the broker trusts every user
  of the host to run an unmodified broker, as it does anyway (see the module
  docstring). The broker never removes a lock file. A directory of another
  user with any other mode would let that user lock everyone else out, so it
  is refused.

  Args:
    path: Directory to create or check.

  Raises:
    ChipBrokerError: If the directory cannot be created, or is not safe to
      share.
  """
  _make_lease_dir(path)

  # Opened without following a symlink, then checked and fixed through the
  # descriptor, so that the directory cannot be swapped between the steps.
  flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW
  try:
    fd = os.open(path, flags)
  except OSError as e:
    if e.errno in (errno.ELOOP, errno.ENOTDIR):
      raise ChipBrokerError(
          f"lease directory {path} is a symlink or not a directory; refusing"
          f" to use it. Remove it, or set {LEASE_DIR_ENV}."
      ) from e
    raise ChipBrokerError(f"cannot open lease directory {path}: {e}") from e
  try:
    info = os.fstat(fd)
    if not stat.S_ISDIR(info.st_mode):
      raise ChipBrokerError(f"lease directory {path} is not a directory")
    uid = os.geteuid()
    mode = stat.S_IMODE(info.st_mode)
    if mode == _LEASE_DIR_MODE:
      if info.st_uid not in (0, uid):
        logger.info(
            "lease directory %s belongs to uid %d; sharing it with that user",
            path,
            info.st_uid,
        )
      return
    if info.st_uid != uid:
      owner = "root" if info.st_uid == 0 else f"uid {info.st_uid}"
      raise ChipBrokerError(
          f"lease directory {path} has mode {mode:o}, not"
          f" {_LEASE_DIR_MODE:o}, and belongs to {owner}, so other users"
          f" cannot share it. Ask its owner to run `chmod {_LEASE_DIR_MODE:o}"
          f" {path}`, or set {LEASE_DIR_ENV}."
      )
    try:
      os.fchmod(fd, _LEASE_DIR_MODE)
    except OSError as e:
      raise ChipBrokerError(
          f"cannot set mode {_LEASE_DIR_MODE:o} on {path}: {e}"
      ) from e
  finally:
    os.close(fd)


# Colon-separated paths (sockets, config directories) whose existence means a
# host runtime daemon already owns the accelerators, so per-chip leases from
# this process would collide with it. Empty by default: a stock TPU VM has no
# such daemon.
_FOREIGN_MANAGER_PATHS_ENV = "XLOOP_FOREIGN_MANAGER_PATHS"


def _foreign_manager_markers() -> list[str]:
  raw = os.environ.get(_FOREIGN_MANAGER_PATHS_ENV, "")
  return [part for part in raw.split(os.pathsep) if part.strip()]


def detect_foreign_manager() -> str | None:
  """Returns a description of another TPU manager on this host, if any.

  The paths to check come from `XLOOP_FOREIGN_MANAGER_PATHS`.

  Returns:
    A human-readable reason to refuse to broker, or None if the host has no
    conflicting runtime daemon.
  """
  for marker in _foreign_manager_markers():
    if os.path.exists(marker):
      return (
          f"{marker} exists, indicating a host runtime daemon already owns the"
          " accelerators on this machine; refusing to hand out per-chip"
          " leases."
      )
  return None


def _lock_file_name(chip: Chip) -> str:
  return f"chip_{chip.lease_key}.lock"


def _check_shared_file(fd: int, path: str | os.PathLike[str]) -> None:
  """Refuses a lock or counter file that a broker did not create.

  A broker creates these files as regular files with one link. Anything else
  was planted in the shared directory, for example a FIFO that would block, or
  a hard link that would make the broker write to another file.

  Args:
    fd: Open descriptor of the file.
    path: The file, for the error message.

  Raises:
    OSError: If the file is not a regular file with one link.
  """
  info = os.fstat(fd)
  if not stat.S_ISREG(info.st_mode):
    problem = "is not a regular file"
  elif info.st_nlink != 1:
    problem = f"has {info.st_nlink} hard links"
  else:
    return
  raise OSError(
      errno.EINVAL,
      f"{problem} (owner uid {info.st_uid}), so no broker created it; remove"
      " it",
      os.fspath(path),
  )


def _open_shared_file(path: str | os.PathLike[str]) -> int:
  """Opens a file in the lease directory, and creates it if it is absent.

  The lease directory is shared by every user on the host, so the file can
  belong to another user. An existing file is opened without `O_CREAT`:
  Linux's `protected_regular` setting refuses an `O_CREAT` open of another
  user's file in a sticky directory. A new file is created with `O_EXCL`. The
  mode given to `open` is masked by the creator's umask, so the creator sets
  0o666 again with `fchmod`. A file that does not have that mode can still be
  locked: `flock` does not need write access, so this falls back to a
  read-only descriptor.

  Args:
    path: The file.

  Returns:
    An open descriptor. The caller closes it.

  Raises:
    OSError: If the file can be neither opened nor created, if it is a
      symlink, or if it fails `_check_shared_file`.
  """
  flags = _O_NOFOLLOW | _O_NONBLOCK
  while True:
    try:
      fd = os.open(path, os.O_RDWR | flags)
    except FileNotFoundError:
      try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | flags, 0o666)
      except FileExistsError:
        # Another process created it in between. Open that one.
        continue
      with contextlib.suppress(OSError):
        os.fchmod(fd, 0o666)
    except PermissionError:
      fd = os.open(path, os.O_RDONLY | flags)
    break
  try:
    _check_shared_file(fd, path)
  except OSError:
    os.close(fd)
    raise
  return fd


def _owner_note(path: str | os.PathLike[str]) -> str:
  """Describes the owner and mode of `path` for an error message."""
  try:
    info = os.lstat(path)
  except OSError:
    return ""
  return f" (owner uid {info.st_uid}, mode {stat.S_IMODE(info.st_mode):o})"


def is_chip_leased(lease_dir: str, chip: Chip) -> bool:
  """Whether `chip` is currently leased by some process.

  A lock file outlives the lease that created it -- see `ChipBroker` for why
  it must -- so its presence proves nothing. The only way to ask is to try to
  take the lock and immediately drop it.

  Args:
    lease_dir: Directory holding the lock files.
    chip: Chip to test.

  Returns:
    True if another process holds the lease, False if it is free or its
    state cannot be read.
  """
  path = os.path.join(lease_dir, _lock_file_name(chip))
  try:
    # Read-only is enough for `flock`, and works on another user's file.
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
  except FileNotFoundError:
    return False
  except OSError:
    # Present but unopenable: assume someone else's and leave it alone.
    return True
  try:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
      # Planted, and no broker can lock the chip through it.
      return True
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    return True
  else:
    # Taking the lock proved it was free. Closing the descriptor below drops
    # it again at once, so this query stays read-only.
    return False
  finally:
    os.close(fd)


def _describe_fds(fds: Sequence[int]) -> str:
  """Returns the `XLOOP_LEASE_FDS` value for lock descriptors.

  Each entry is `<fd>:<inode>`. The inode lets a process check that a
  descriptor it inherited is still the lock file, and not another file that
  reused the number because the descriptor was not passed on.

  Args:
    fds: Open lock descriptors.

  Returns:
    The comma-separated entries.
  """
  entries = []
  for fd in fds:
    try:
      entries.append(f"{fd}:{os.fstat(fd).st_ino}")
    except OSError:
      continue
  return ",".join(entries)


def inherited_lease_fds(
    environ: Mapping[str, str | None] | None = None,
) -> tuple[int, ...]:
  """Returns the lease lock descriptors that this process inherited.

  A worker passes these on (`pass_fds`) to every process it starts on the
  leased chips, so that the lease lasts as long as any of them runs.

  Args:
    environ: The environment to read, or a lease environment. None means
      `os.environ`.

  Returns:
    The descriptors named by `XLOOP_LEASE_FDS` that are open in this process
    on the same file as in the process that took the lease, in listed order.
  """
  environ = os.environ if environ is None else environ
  fds = []
  for entry in (environ.get(LEASE_FDS_ENV) or "").split(","):
    fd_text, _, inode_text = entry.partition(":")
    try:
      fd = int(fd_text)
      inode = int(inode_text)
      same_file = os.fstat(fd).st_ino == inode
    except (ValueError, OSError):
      continue
    if same_file:
      fds.append(fd)
  return tuple(fds)


@dataclasses.dataclass(frozen=True)
class Lease:
  """An exclusive claim on one or more chips of this host.

  Attributes:
    chips: The leased chips: in PCI slot order for an aligned block, else in the
      broker's order (libtpu scanner order for discovered chips).
    lock_paths: Lock files backing the lease, one per chip.
    fds: Open descriptors holding the `flock`s, one per chip. Pass them to the
      worker (`subprocess` `pass_fds`) so that it shares the lease. Empty once
      released.
    chips_per_process_bounds: `TPU_CHIPS_PER_PROCESS_BOUNDS` for one process
      that owns all the leased chips. Empty for a whole-host lease, whose
      environment leaves the bounds to libtpu.
    process_port: `TPU_PROCESS_PORT` for that process. Distinct between
      concurrent leases on the host.
    ticket_number: The queue ticket the lease was granted on. Tickets are
      numbered in arrival order and never reused.
    note: Why the lease differs from the request, e.g. `WHOLE_HOST_NOTE`. Empty
      if it does not.
    host_bounds: The host's chip layout as `x,y,z`.
    lease_id: Unique id of this lease, for logs and reports.
    granted_at: When the lease was granted, in seconds since the epoch.
  """

  chips: tuple[Chip, ...]
  lock_paths: tuple[str, ...]
  fds: tuple[int, ...] = ()
  chips_per_process_bounds: str = _SINGLE_PROCESS_BOUNDS
  process_port: int = 0
  ticket_number: int = 0
  note: str = ""
  host_bounds: str = ""
  lease_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
  granted_at: float = dataclasses.field(default_factory=time.time)

  @property
  def chip(self) -> Chip:
    """The first leased chip."""
    return self.chips[0]

  @property
  def resource_id(self) -> str:
    """The leased chips' PCI slots, comma-separated, as in every process."""
    return ",".join(chip.pci_slot for chip in self.chips)

  @property
  def device_paths(self) -> tuple[str, ...]:
    """The device nodes of the leased chips. Empty for synthetic chips."""
    return tuple(chip.device_path for chip in self.chips if chip.device_path)

  @property
  def numa_nodes(self) -> tuple[int | None, ...]:
    """The NUMA node of each leased chip."""
    return tuple(chip.numa_node for chip in self.chips)

  @property
  def numa_node(self) -> int | None:
    """The NUMA node of all leased chips; None if unknown or mixed."""
    nodes = set(self.numa_nodes)
    if len(nodes) != 1:
      return None
    return nodes.pop()

  @property
  def state(self) -> LeaseState:
    """Whether the lease still holds its chips."""
    return LeaseState.ACTIVE if self.fds else LeaseState.RELEASED

  def env(
      self,
      multihost: bool = False,
      environ: Mapping[str, str] | None = None,
  ) -> dict[str, str | None]:
    """Environment that pins one worker process to the leased chips.

    libtpu reads three device-selection variables and applies the first that
    is set, in the order `TPU_VISIBLE_DEVICE_PATHS`, `TPU_VISIBLE_CHIPS`,
    `TPU_VISIBLE_DEVICES`. A worker inherits the caller's environment, so
    setting only the variable the broker prefers is not enough: a user who has
    exported a higher-precedence one silently overrides the lease. This
    therefore names all three, clearing the ones it does not want.

    Unless `multihost` is set, the environment also makes the worker one
    process that owns exactly the leased chips (the single-box recipe):
    `TPU_CHIPS_PER_PROCESS_BOUNDS` for the block, `TPU_PROCESS_BOUNDS=1,1,1`,
    and a port and address of its own. A whole-host lease of several chips
    (see `SUB_HOST_MULTICHIP`) sets none of these, so libtpu uses the host's
    own layout. If the host is part of a larger slice (see `is_slice_host`),
    the recipe also sets `TPU_HOST_BOUNDS=1,1,1`, `TPU_WORKER_ID=0`,
    `TPU_WORKER_HOSTNAMES=localhost` and `TPU_SKIP_MDS_QUERY=true` (and
    `TPU_CHIPS_PER_HOST_BOUNDS` for a whole-host lease, if the platform did
    not set it), and removes the `MEGASCALE_` variables.
    `SINGLE_BOX_ENV_KEYS` and `SINGLE_BOX_ENV_PREFIXES` list these variables.

    Deliberately does not set `LIBTPU_INIT_ARGS`: libtpu treats an unknown
    flag as fatal, and the flag set differs between builds, so injecting one
    here would make the engine's viability depend on the libtpu that happens
    to be installed. Callers who need flags can export the variable
    themselves; the worker inherits it.

    Args:
      multihost: The worker is one process of a multi-host run. Then only the
        chip selection, `ALLOW_MULTIPLE_LIBTPU_LOAD` and `XLOOP_LEASE_FDS` are
        set, and the worker keeps the platform's slice settings.
      environ: The environment the worker inherits. None means `os.environ`.

    Returns:
      Variables to apply to the worker's environment. A None value means
      remove the variable if present.
    """
    return _lease_env(
        self.chips,
        bounds=self.chips_per_process_bounds,
        host_bounds=self.host_bounds,
        port=self.process_port,
        fds=self.fds,
        multihost=multihost,
        environ=os.environ if environ is None else environ,
    )

  def release(self) -> None:
    """Releases the chips.

    Closes this process's descriptors. The `flock` lives on the open file
    description, which a worker that inherited the descriptors shares. So the
    lock drops only when the worker has exited too, and an explicit unlock
    (`LOCK_UN`) is deliberately not used: it would free the chips under a
    worker that is still running. The files stay: see `ChipBroker` for why
    unlinking them would be unsafe.

    Safe to call twice.
    """
    for fd in self.fds:
      try:
        os.close(fd)
      except OSError as e:
        logger.warning("could not close lease descriptor %d: %s", fd, e)
    # The dataclass is frozen so that a caller cannot change the chips or the
    # id. Only the descriptors change, once, when the lease ends.
    object.__setattr__(self, "fds", ())


@dataclasses.dataclass(frozen=True)
class _Ticket:
  """A waiter's place in the queue.

  Attributes:
    number: Position in arrival order. Never reused.
    path: The ticket file.
    fd: Descriptor holding an exclusive `flock` on the ticket while the waiter
      lives.
  """

  number: int
  path: pathlib.Path
  fd: int


def _ticket_number(name: str) -> int | None:
  if not name.startswith(_TICKET_PREFIX):
    return None
  try:
    return int(name[len(_TICKET_PREFIX) :])
  except ValueError:
    return None


def _ticket_is_live(path: pathlib.Path) -> bool:
  """Whether a waiter still holds the `flock` on its ticket.

  A ticket that cannot be read is not counted: every real ticket is readable
  by all users.

  Args:
    path: The ticket file.

  Returns:
    True if the ticket's lock is held.
  """
  view = _inspect_ticket(path)
  return view is not None and view.live


@dataclasses.dataclass(frozen=True)
class _TicketView:
  """What a prober sees of another waiter's ticket.

  Attributes:
    record: The ticket's JSON record. Empty if it cannot be parsed.
    live: Whether the waiter holds the ticket's `flock`.
    refreshed_at: When the waiter last refreshed the ticket, from its
      modification time, in seconds since the epoch.
  """

  record: dict[str, Any]
  live: bool
  refreshed_at: float


def _inspect_ticket(path: pathlib.Path) -> _TicketView | None:
  """Reads another waiter's ticket.

  The ticket is opened without following a symlink and without blocking, so
  that a link or FIFO planted in the shared directory cannot redirect or hang
  the prober.

  Args:
    path: The ticket file.

  Returns:
    The ticket, or None if it cannot be opened or is not a regular file. Every
    real ticket is a regular file readable by all users.
  """
  try:
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
  except OSError:
    return None
  try:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
      return None
    raw = os.pread(fd, _MAX_TICKET_BYTES, 0)
    try:
      fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
      live = True
    else:
      live = False
  except OSError:
    return None
  finally:
    os.close(fd)
  try:
    record = json.loads(raw)
  except ValueError:
    record = {}
  return _TicketView(
      record=record if isinstance(record, dict) else {},
      live=live,
      refreshed_at=info.st_mtime,
  )


class ChipBroker:
  """Hands out exclusive, FIFO-ordered leases on this host's chips.

  Safe across processes, threads and users. State is one directory of files,
  shared by everyone on the host because the chips are:

    * `chip_<slot>.lock` -- an `flock` is held on this file for the life of
      the lease. The kernel releases it when the holder and any worker that
      inherited the descriptor have exited. Named after the PCI slot, see
      `Chip.lease_key`. The file is never unlinked: another process may
      already have it open and be about to lock it, and unlinking would let a
      third process take a lock nobody else can see.
    * `ticket_<n>` -- a waiter's queue position. `n` comes from
      `queue.seq`, a counter that only goes up, so ticket numbers follow
      arrival order and are never reused, also across restarts. A waiter
      holds an `flock` on its ticket while it waits, so a dead waiter's ticket
      is seen as dead at once, whatever happened to its pid.

  There is one queue per host, and it is strict FIFO per chip: a waiter never
  takes a chip that a live older waiter could use. Each ticket records the
  chips its broker manages, so brokers with disjoint chip sets (for example
  containers that hold different chips) do not wait for each other, and a
  waiter may take a free chip that no older waiter can use. A waiter's ticket
  stops counting after the waiter's own deadline. It also stops counting while
  the waiter does not poll: a waiter refreshes its ticket's modification time
  every time it polls, and a ticket older than `_STALE_TICKET_SEC` is stale.
  So a stopped (Ctrl-Z) or hung waiter does not block free chips, and a live
  waiter for several chips still cannot be starved by younger waiters.

  This is advisory. It coordinates processes that go through it, and the
  kernel's rule that only one process may open a vfio group is the only hard
  guarantee. A process that opens a chip without asking is not prevented.
  """

  def __init__(
      self,
      num_chips: int | None = None,
      lease_dir: str | None = None,
      chips: Sequence[Chip] | None = None,
      host_bounds: Sequence[int] | None = None,
  ) -> None:
    """Initializes the broker.

    Args:
      num_chips: Cap on how many chips to hand out. `None` means all discovered
        chips. Values above the discovered count are clamped.
      lease_dir: Directory for lock and ticket files. None means
        `default_lease_dir()`.
      chips: Explicit chip list, bypassing discovery. For tests.
      host_bounds: The host's chip layout `(x, y, z)`. None means
        `host_chip_bounds` for the managed chips.

    Raises:
      NoChipsFoundError: If discovery found no chip (or `chips` is empty).
      ChipBrokerError: If another TPU manager owns this host's devices,
        `num_chips` is not positive, or the lease directory is not safe to
        use.
    """
    foreign = detect_foreign_manager()
    if foreign:
      raise ChipBrokerError(foreign)

    discovered = list(chips) if chips is not None else discover_chips()
    if not discovered:
      raise NoChipsFoundError(
          "no accelerators found on this host. Set"
          f" {_CHIP_COUNT_ENV} to broker a synthetic chip count, or run with"
          " a single worker and no broker."
      )
    if num_chips is not None:
      if num_chips < 1:
        raise ChipBrokerError(f"num_chips must be >= 1, got {num_chips}")
      if num_chips > len(discovered):
        logger.warning(
            "requested %d chips but only %d are present; using %d",
            num_chips,
            len(discovered),
            len(discovered),
        )
      discovered = discovered[:num_chips]

    self._chips = discovered
    self._keys = frozenset(chip.lease_key for chip in discovered)
    self._host_bounds = tuple(
        host_bounds
        if host_bounds is not None
        else host_chip_bounds(len(discovered))
    )
    self._lease_dir = pathlib.Path(lease_dir or default_lease_dir())
    self._unusable: set[str] = set()
    self._counter_warned = False
    self._refresh_warned = False
    self._stale_logged: set[str] = set()
    _ensure_lease_dir(self._lease_dir)

  @property
  def chips(self) -> list[Chip]:
    """The chips this broker manages."""
    return list(self._chips)

  @property
  def capacity(self) -> int:
    """How many chips the broker manages."""
    return len(self._chips)

  @property
  def lease_dir(self) -> str:
    """Directory holding lock and ticket files."""
    return str(self._lease_dir)

  def acquire(
      self,
      n_chips: int = 1,
      contiguous: bool = True,
      timeout_sec: float = _DEFAULT_ACQUIRE_TIMEOUT_SEC,
      on_wait: Callable[[int, int], None] | None = None,
  ) -> Lease:
    """Blocks until `n_chips` chips are free, respecting arrival order.

    The chips are claimed together or not at all: a waiter never holds some of
    its chips while it waits for the rest.

    Args:
      n_chips: How many chips to lease. While `SUB_HOST_MULTICHIP` is False, a
        request for more than one chip but fewer than all managed chips leases
        every managed chip instead, and the lease carries `WHOLE_HOST_NOTE`.
      contiguous: Lease an aligned block of chips in PCI order (on TPU7x, the
        chips of one NUMA node for 2 chips), which is what one process over
        several chips needs. If False, any free chips are leased, with chips of
        one NUMA node preferred.
      timeout_sec: How long to wait before giving up.
      on_wait: Optional callable invoked as `on_wait(position, capacity)` each
        time the wait polls, with the 1-based queue position, so a caller can
        report progress. Callers should surface this: a silent block is
        indistinguishable from a hang.

    Returns:
      The lease. Release it with `release()`, or use `lease()` instead.

    Raises:
      NoCapacityError: If the chips did not become free within `timeout_sec`.
      ChipBrokerError: If the request can never be granted, or the lease
        directory cannot be used.
    """
    n_chips, note = self._effective_request(n_chips)
    bounds = self._check_request(n_chips, contiguous)
    deadline = time.monotonic() + timeout_sec
    ticket = self._take_ticket(n_chips, time.time() + timeout_sec)
    try:
      while True:
        self._refresh_ticket(ticket)
        older, reserved = self._older_waiters(ticket)
        position = older + 1
        claimed = self._try_claim(n_chips, contiguous, reserved)
        if claimed is not None:
          chips, fds = claimed
          return Lease(
              chips=tuple(chips),
              lock_paths=tuple(str(self._lock_path(c)) for c in chips),
              fds=tuple(fds),
              chips_per_process_bounds=bounds,
              process_port=chips[0].process_port,
              ticket_number=ticket.number,
              note=note,
              host_bounds=",".join(str(n) for n in self._host_bounds),
          )
        if time.monotonic() >= deadline:
          raise NoCapacityError(
              timeout_sec=timeout_sec,
              capacity=self.capacity,
              queue_position=position,
              n_chips=n_chips,
          )
        if on_wait is not None:
          on_wait(position, self.capacity)
        # Jitter so that waiters released together do not collide repeatedly.
        time.sleep(_POLL_INTERVAL_SEC * (1.0 + random.random()))
    finally:
      self._release_ticket(ticket)

  def release(self, lease: Lease) -> None:
    """Releases a lease. Safe to call twice; see `Lease.release`.

    Args:
      lease: The lease to release.
    """
    lease.release()

  @contextlib.contextmanager
  def lease(
      self,
      n_chips: int = 1,
      contiguous: bool = True,
      timeout_sec: float = _DEFAULT_ACQUIRE_TIMEOUT_SEC,
      on_wait: Callable[[int, int], None] | None = None,
  ) -> Iterator[Lease]:
    """Leases chips for the duration of the block.

    Args:
      n_chips: How many chips to lease.
      contiguous: See `acquire`.
      timeout_sec: Acquisition deadline.
      on_wait: Optional `on_wait(position, capacity)` progress callback.

    Yields:
      The lease.

    Raises:
      NoCapacityError: If the chips did not become free in time.
      ChipBrokerError: If the request can never be granted, or the lease
        directory cannot be used.
    """
    claim = self.acquire(
        n_chips=n_chips,
        contiguous=contiguous,
        timeout_sec=timeout_sec,
        on_wait=on_wait,
    )
    try:
      yield claim
    finally:
      self.release(claim)

  def chip_states(self) -> dict[str, ChipState]:
    """Returns the state of each managed chip, keyed by PCI slot."""
    return {
        chip.pci_slot: (
            ChipState.LEASED
            if is_chip_leased(self.lease_dir, chip)
            else ChipState.FREE
        )
        for chip in self._chips
    }

  def reap_all(self) -> int:
    """Removes every queue ticket left behind by a dead waiter.

    Called on engine startup so that the directory does not fill with dead
    tickets. They never block the queue, because a dead waiter holds no lock
    on its ticket. Tickets of other users cannot be removed (sticky bit) and
    are left alone.

    Chip locks are deliberately not touched. They are `flock`s, which the
    kernel already released when the holder died, so there is nothing to
    reclaim; and unlinking one would break the association for any process
    currently blocked on it.

    Returns:
      Number of tickets removed.
    """
    reaped = 0
    for _, path in self._list_tickets():
      if not _ticket_is_live(path) and self._discard(path):
        reaped += 1
    return reaped

  def _effective_request(self, n_chips: int) -> tuple[int, str]:
    """Applies the whole-host rule of `SUB_HOST_MULTICHIP` to a request.

    Args:
      n_chips: Requested chip count.

    Returns:
      The chip count to lease, and the note for the lease ("" if none).
    """
    if SUB_HOST_MULTICHIP or not 1 < n_chips < self.capacity:
      return n_chips, ""
    logger.info(
        "a lease of %d of %d chips leases the whole host: %s",
        n_chips,
        self.capacity,
        WHOLE_HOST_NOTE,
    )
    return self.capacity, WHOLE_HOST_NOTE

  def _check_request(self, n_chips: int, contiguous: bool) -> str:
    """Validates a request and returns its process bounds.

    Args:
      n_chips: Requested chip count.
      contiguous: Whether an aligned block is requested.

    Returns:
      `TPU_CHIPS_PER_PROCESS_BOUNDS` for the lease. Empty for a lease of more
      than one chip while `SUB_HOST_MULTICHIP` is False: such a lease holds
      the whole host, and libtpu takes the host's own layout.

    Raises:
      ChipBrokerError: If the request can never be granted.
    """
    if n_chips < 1:
      raise ChipBrokerError(f"n_chips must be >= 1, got {n_chips}")
    if n_chips > self.capacity:
      raise ChipBrokerError(
          f"requested {n_chips} chip(s) but this broker manages {self.capacity}"
      )
    if n_chips == 1:
      return _SINGLE_PROCESS_BOUNDS
    if not SUB_HOST_MULTICHIP:
      return ""
    if contiguous and not self._contiguous_blocks(n_chips):
      raise ChipBrokerError(
          f"no contiguous block of {n_chips} chip(s) exists among"
          f" {self.capacity}: use a power of two, or all chips"
      )
    try:
      return chips_per_process_bounds(n_chips, self._host_bounds)
    except ValueError as e:
      if contiguous:
        raise ChipBrokerError(str(e)) from e
      # Chips that do not form a box are for frameworks that start one
      # process per chip; they set their own bounds.
      return _SINGLE_PROCESS_BOUNDS

  def _contiguous_blocks(self, n_chips: int) -> list[list[Chip]]:
    """Returns the aligned blocks of `n_chips` chips, single-NUMA ones first.

    A block starts at a multiple of `n_chips` in PCI slot order. On TPU7x that
    gives the NUMA pairs 0-1 and 2-3 for 2 chips.

    Args:
      n_chips: Block size.

    Returns:
      The blocks. Empty if `n_chips` is neither a power of two nor all chips.
    """
    # Discovery orders chips as libtpu does, by device path. Blocks follow the
    # physical layout, which is PCI slot order.
    chips = sorted(self._chips, key=_pci_order)
    if n_chips == len(chips):
      return [list(chips)]
    if n_chips & (n_chips - 1):
      return []
    blocks = [
        list(chips[start : start + n_chips])
        for start in range(0, len(chips) - n_chips + 1, n_chips)
    ]
    return sorted(blocks, key=lambda block: not _one_numa_node(block))

  def _numa_groups(self) -> list[list[Chip]]:
    """Returns the managed chips grouped by NUMA node, in node order."""
    groups: dict[int, list[Chip]] = {}
    for chip in self._chips:
      if chip.numa_node is not None:
        groups.setdefault(chip.numa_node, []).append(chip)
    return [groups[node] for node in sorted(groups)]

  def _try_claim(
      self, n_chips: int, contiguous: bool, reserved: frozenset[str]
  ) -> tuple[list[Chip], list[int]] | None:
    """Takes the locks of `n_chips` chips at once, without blocking.

    Args:
      n_chips: Chip count.
      contiguous: Whether the chips must be an aligned block.
      reserved: Lease keys of chips that older waiters may take. They are not
        claimed.

    Returns:
      The chips and their lock descriptors, or None if not enough chips are
      free. Locks taken for an attempt that fails are dropped at once.
    """
    if contiguous:
      for block in self._contiguous_blocks(n_chips):
        if any(chip.lease_key in reserved for chip in block):
          continue
        fds = self._lock_all(block)
        if fds is not None:
          return block, fds
      return None
    for group in [*self._numa_groups(), self._chips]:
      open_chips = [c for c in group if c.lease_key not in reserved]
      claimed = self._lock_any(open_chips, n_chips)
      if claimed is not None:
        return claimed
    return None

  def _lock_all(self, chips: Sequence[Chip]) -> list[int] | None:
    """Locks every chip in `chips`, or none of them."""
    fds: list[int] = []
    for chip in chips:
      fd = self._lock_chip(chip)
      if fd is None:
        _close_all(fds)
        return None
      fds.append(fd)
    return fds

  def _lock_any(
      self, chips: Sequence[Chip], n_chips: int
  ) -> tuple[list[Chip], list[int]] | None:
    """Locks the first `n_chips` free chips of `chips`, or none of them."""
    if len(chips) < n_chips:
      return None
    taken: list[Chip] = []
    fds: list[int] = []
    for chip in chips:
      fd = self._lock_chip(chip)
      if fd is None:
        continue
      taken.append(chip)
      fds.append(fd)
      if len(taken) == n_chips:
        return taken, fds
    _close_all(fds)
    return None

  def _lock_path(self, chip: Chip) -> pathlib.Path:
    return self._lease_dir / _lock_file_name(chip)

  def _lock_chip(self, chip: Chip) -> int | None:
    """Takes the lock for `chip` without blocking.

    The lock is an `flock` held on an open descriptor rather than the mere
    existence of a file. The kernel drops it when the last process that holds
    the descriptor exits, however it exits, so a crashed worker frees its chip
    with no reaping and no liveness guess.

    A lock file that cannot be opened (for example a symlink planted in the
    shared directory) makes only this chip unusable; it is logged once and
    skipped, so the other chips can still be leased.

    Args:
      chip: Chip to lock.

    Returns:
      The descriptor holding the lock, or None if the chip is held by another
      process or cannot be locked.
    """
    path = self._lock_path(chip)
    try:
      fd = _open_shared_file(path)
    except OSError as e:
      self._warn_unusable(
          chip, f"cannot open lock {path}: {e}{_owner_note(path)}"
      )
      return None
    try:
      fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
      os.close(fd)
      if e.errno not in (errno.EACCES, errno.EAGAIN):
        self._warn_unusable(chip, f"cannot lock {path}: {e}")
      return None
    self._unusable.discard(chip.lease_key)
    # Recorded for operators reading the directory; the lock does not depend
    # on it. This fails on a read-only descriptor, which is harmless.
    try:
      os.ftruncate(fd, 0)
      os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
    except OSError:
      pass
    return fd

  def _warn_unusable(self, chip: Chip, reason: str) -> None:
    if chip.lease_key in self._unusable:
      return
    self._unusable.add(chip.lease_key)
    logger.warning("skipping chip %s: %s", chip.pci_slot, reason)

  def _list_tickets(self) -> list[tuple[int, pathlib.Path]]:
    """Returns the queue tickets as `(number, path)`, in arrival order."""
    try:
      names = os.listdir(self._lease_dir)
    except OSError:
      return []
    tickets = []
    for name in names:
      number = _ticket_number(name)
      if number is not None:
        tickets.append((number, self._lease_dir / name))
    return sorted(tickets)

  def _next_ticket_number(self) -> int:
    """Returns the next ticket number from the host's counter.

    The counter file is updated under an exclusive `flock`. It is also kept
    above every ticket in the directory, so that numbers stay unique even if
    the counter file is lost. If the counter cannot be used (for example
    because a symlink was planted in its place), the number is one above the
    newest ticket. That still puts the waiter behind every live waiter, and
    `_take_ticket` retries on a name that exists.

    Returns:
      A number larger than the number of every live ticket.
    """
    newest = max((number for number, _ in self._list_tickets()), default=0)
    path = self._lease_dir / _SEQUENCE_FILE_NAME
    try:
      fd = _open_shared_file(path)
    except OSError as e:
      self._warn_counter(f"cannot open the ticket counter {path}: {e}")
      return newest + 1
    try:
      fcntl.flock(fd, fcntl.LOCK_EX)
      # Read again under the lock: a waiter may have joined since.
      newest = max((number for number, _ in self._list_tickets()), default=0)
      raw = os.pread(fd, 64, 0).decode(errors="replace").strip()
      current = int(raw) if raw.isdigit() else 0
      number = max(current, newest) + 1
      os.ftruncate(fd, 0)
      os.pwrite(fd, f"{number}\n".encode(), 0)
      return number
    except OSError as e:
      self._warn_counter(f"cannot update the ticket counter {path}: {e}")
      return newest + 1
    finally:
      # Closing the descriptor drops the lock.
      os.close(fd)

  def _warn_counter(self, reason: str) -> None:
    if not self._counter_warned:
      self._counter_warned = True
      logger.warning("%s; numbering tickets from the queue instead", reason)

  def _take_ticket(self, n_chips: int, deadline: float) -> _Ticket:
    """Joins the queue.

    The ticket is written and locked under a private name first, and then
    linked to its queue name. So no process ever sees a ticket without a
    record, or without a lock: such a ticket would look dead.

    Args:
      n_chips: Requested chip count, for operators reading the directory.
      deadline: Wall-clock time after which the ticket stops counting.

    Returns:
      The ticket, locked.

    Raises:
      ChipBrokerError: If the ticket cannot be written.
    """
    record = json.dumps({
        "pid": os.getpid(),
        "n_chips": n_chips,
        "chips": sorted(self._keys),
        "deadline": deadline,
    })
    try:
      fd, staging = tempfile.mkstemp(prefix=".staging_", dir=self._lease_dir)
    except OSError as e:
      raise ChipBrokerError(
          f"cannot write a ticket in {self._lease_dir}: {e}"
      ) from e
    try:
      os.write(fd, record.encode())
      # Readable by other users, who check whether this waiter is alive.
      os.fchmod(fd, 0o644)
      fcntl.flock(fd, fcntl.LOCK_EX)
      while True:
        number = self._next_ticket_number()
        path = self._lease_dir / f"{_TICKET_PREFIX}{number:020d}"
        try:
          os.link(staging, path)
        except FileExistsError:
          continue
        return _Ticket(number=number, path=path, fd=fd)
    except (OSError, ChipBrokerError) as e:
      os.close(fd)
      if isinstance(e, ChipBrokerError):
        raise
      raise ChipBrokerError(
          f"cannot create a ticket in {self._lease_dir}: {e}"
      ) from e
    finally:
      with contextlib.suppress(OSError):
        os.unlink(staging)

  def _refresh_ticket(self, ticket: _Ticket) -> None:
    """Marks this waiter as alive and polling, see `_STALE_TICKET_SEC`."""
    try:
      if os.utime in os.supports_fd:
        os.utime(ticket.fd)
      else:
        os.utime(ticket.path, follow_symlinks=False)
    except OSError as e:
      if not self._refresh_warned:
        self._refresh_warned = True
        logger.warning("cannot refresh ticket %s: %s", ticket.path, e)

  def _older_waiters(self, ticket: _Ticket) -> tuple[int, frozenset[str]]:
    """Finds the live older waiters that compete for this broker's chips.

    Args:
      ticket: This waiter's ticket.

    Returns:
      How many older tickets have a live waiter that still polls, an unexpired
      deadline and chips that overlap this broker's chips, and the lease keys
      of the chips those waiters may take. This waiter must leave those chips
      to them.
    """
    now = time.time()
    count = 0
    reserved: set[str] = set()
    for number, path in self._list_tickets():
      if number >= ticket.number:
        break
      view = _inspect_ticket(path)
      if view is None:
        # Not a ticket that any waiter holds.
        self._discard(path)
        continue
      record = view.record
      deadline = record.get("deadline")
      if isinstance(deadline, (int, float)) and deadline < now:
        continue
      chips = record.get("chips")
      keys = (
          self._keys.intersection(str(key) for key in chips)
          if isinstance(chips, list)
          else self._keys
      )
      if not keys:
        continue
      if not view.live:
        self._discard(path)
        continue
      if now - view.refreshed_at > _STALE_TICKET_SEC:
        if path.name not in self._stale_logged:
          self._stale_logged.add(path.name)
          logger.info(
              "queue ticket %s (pid %s) has not polled for %.0fs; not"
              " waiting for it",
              path.name,
              record.get("pid", "?"),
              now - view.refreshed_at,
          )
        continue
      count += 1
      reserved.update(keys)
    return count, frozenset(reserved)

  def _discard(self, path: pathlib.Path) -> bool:
    """Removes a dead ticket, if the sticky directory permits."""
    try:
      path.unlink()
    except FileNotFoundError:
      return True
    except OSError:
      # Another user's ticket. It is dead, so it is skipped anyway.
      return False
    logger.info("removed dead queue ticket %s", path.name)
    return True

  def _release_ticket(self, ticket: _Ticket) -> None:
    # Unlinked while still locked, so that no prober sees it unlocked under
    # its name. Names are never reused, so a late prober cannot remove
    # another waiter's ticket.
    try:
      ticket.path.unlink()
    except FileNotFoundError:
      pass
    except OSError as e:
      logger.warning("could not release ticket %s: %s", ticket.path, e)
    os.close(ticket.fd)


def _one_numa_node(chips: Sequence[Chip]) -> bool:
  """Whether `chips` share one NUMA node, or the nodes are unknown."""
  nodes = {chip.numa_node for chip in chips}
  return len(nodes) == 1 or None in nodes


def _pci_order(chip: Chip) -> tuple[bool, str, int]:
  """Sort key for PCI slot order. Synthetic chips sort by index, after."""
  if chip.device_path is None:
    return True, "", chip.index
  return False, chip.pci_slot, chip.index


def _close_all(fds: Sequence[int]) -> None:
  for fd in fds:
    with contextlib.suppress(OSError):
      os.close(fd)
