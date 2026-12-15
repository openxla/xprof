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
"""Checks that a host can run the XLoop Engine, for `xloop doctor`.

Each check reads the host the way the engine and the TPU runtime do, and
reports `OK`, `WARN`, `FAIL` or `SKIP` with a detail line and, where one is
known, the command that fixes the problem. The checks cover:

*   chips on the PCI bus against the device nodes this process can open,
*   the TPU environment variables and, on Compute Engine, the instance
    metadata that the TPU runtime reads,
*   framework and runtime versions and the pairs known not to work together,
*   the lease directory, and whether it is shared across containers,
*   the container runtime and how the device nodes reach the container,
*   multi-host and multi-slice environment variables,
*   a profiler start and stop in a child process, pinned to one chip.

The host is read through a `HostView`, so that tests can pass fakes.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import importlib.metadata
import json
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
from typing import Any
import urllib.error
import urllib.request

from xprof.xloop import chip_broker
from xprof.xloop import failure_record
from xprof.xloop import harness_utils
from xprof.xloop import trace_timing_lib

_Callable = collections.abc.Callable
_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

STATUS_OK = "OK"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
STATUS_SKIP = "SKIP"

# Worst first, so that the overall status is the first one any check has.
_STATUS_ORDER = (STATUS_FAIL, STATUS_WARN, STATUS_OK, STATUS_SKIP)

LEASE_DIR_ENV = "XLOOP_LEASE_DIR"

_ACCEL_NODE_RE = re.compile(r"^accel\d+$")

# Variables that decide which chips and topology the TPU runtime uses, which
# GPUs CUDA uses and how JAX allocates their memory, or how the engine and the
# frameworks behave. Reported verbatim.
_ENV_PREFIXES = (
    "CUDA_",
    "MEGASCALE_",
    "NVIDIA_",
    "TORCH_TPU_",
    "TPU_",
    "XLA_PYTHON_CLIENT_",
    "XLOOP_",
)
_ENV_NAMES = frozenset({
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "JAX_PLATFORMS",
    "LIBTPU_INIT_ARGS",
    "PJRT_DEVICE",
    "VBAR_CONTROL_SERVICE_URL",
    "WORLD_SIZE",
    "XLA_FLAGS",
})

# Values of variables whose names look secret (see
# `failure_record.is_secret_name`) never appear in doctor output.
# `XLOOP_MULTIHOST_TOKEN` is one of them.
REDACTED = "<redacted>"
# Secret values shorter than this are not searched for in free text, such as a
# child's stderr, because they would match unrelated text.
_MIN_SECRET_TEXT_LEN = 4

_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/"
_METADATA_TIMEOUT_SEC = 1.0
# Metadata values that the checks read are short. A longer reply is not used.
_METADATA_MAX_BYTES = 64 * 1024

# Python packages to report, each with the distribution names it ships under.
_PACKAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("jax", ("jax",)),
    ("jaxlib", ("jaxlib",)),
    ("jax_cuda_plugin", ("jax-cuda12-plugin", "jax-cuda13-plugin")),
    ("cupti", ("nvidia-cuda-cupti-cu12", "nvidia-cuda-cupti")),
    ("libtpu", ("libtpu", "libtpu-nightly")),
    ("torch", ("torch",)),
    ("torch_tpu", ("torch_tpu", "torch-tpu")),
    ("xprof", ("xprof", "xprof-nightly")),
)

# torch_tpu needs at least this libtpu (its package metadata says so).
_MIN_LIBTPU_FOR_TORCH_TPU = (0, 0, 50)
_MIN_PYTHON_FOR_TORCH_TPU = (3, 11)
# torch minor versions for which torch_tpu ships no build.
_TORCH_VERSIONS_WITHOUT_TORCH_TPU = frozenset({(2, 14)})

# Compute Engine TPU machine types for which the metadata fix below was tried
# and worked, by chip count: (TOPOLOGY, CHIPS_PER_HOST_BOUNDS). Other machine
# types get placeholders in the printed fix.
_TPU7X_MACHINE_RE = re.compile(r"^tpu7x-standard-(?P<chips>\d+)t$")
_TPU7X_TOPOLOGY = types.MappingProxyType({
    1: ("1x1x1", "1,1,1"),
    4: ("2x2x1", "2,2,1"),
})
# A value that the user must fill in, such as `<zone>`. Printed unquoted.
_PLACEHOLDER_RE = re.compile(r"^<[^<>]*>$")

# Docker flags that give a container the TPU chips. Same values as in
# deploy/docker_shared_lease.md, which deploy_files_test checks.
DOCKER_DEVICE_FLAGS = ("--device /dev/vfio", "--ulimit memlock=-1:-1")
# Docker flag that gives a container the NVIDIA GPUs, through the NVIDIA
# Container Toolkit.
DOCKER_GPU_FLAG = "--gpus all"
# The chip broker's lease directory on a host when `XLOOP_LEASE_DIR` is not set,
# and where the containers mount it.
HOST_LEASE_DIR = chip_broker.default_lease_dir(environ={})
CONTAINER_LEASE_DIR = "/xloop_chips"

_SMOKE_TIMEOUT_SEC = 300.0

# What to install for JAX on each backend that the smoke expects.
_JAX_INSTALL_BY_BACKEND = types.MappingProxyType({
    "gpu": "'jax[cuda12]'",
    "tpu": "'jax[tpu]'",
})

_JAX_PROFILER_SMOKE = textwrap.dedent("""\
    import glob, json, os, sys
    import jax
    import jax.numpy as jnp
    trace_dir = sys.argv[1]
    jax.profiler.start_trace(trace_dir)
    jnp.arange(8.0).sum().block_until_ready()
    jax.profiler.stop_trace()
    files = glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"),
                      recursive=True)
    print(json.dumps({"backend": jax.default_backend(),
                      "num_devices": jax.device_count(),
                      "xplane_files": len(files),
                      "trace_dir": trace_dir}))
""")

# The torch smoke captures the way the torch worker does
# (`eval_torch_tpu_lib`). torch_tpu starts the TPU runtime with the first op on
# the device. If that op runs after the profiler starts, the TPU tracer does not
# attach and the trace holds no module execution. So the device starts, and the
# op is compiled, before the capture. Inside the capture, the compiled op runs
# once, and the device is synchronized before the capture stops. The compile
# cache is private to the trace directory, as for the worker: with a shared
# cache, torch_tpu reuses the module names of earlier compiles.
_TORCH_PROFILER_SMOKE = textwrap.dedent("""\
    import glob, json, os, sys
    trace_dir = sys.argv[1]
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
        trace_dir, "compile_cache")
    import torch
    import torch_tpu  # Registers the "tpu" device with torch.
    # Older torch releases have no `torch.accelerator`. Then the device
    # module's call is used.
    sync = getattr(getattr(torch, "accelerator", None), "synchronize", None)
    sync = sync or torch.tpu.synchronize
    activity = torch.profiler.ProfilerActivity
    # torch_tpu adds `TPU`; older releases expose the device as PrivateUse1.
    activities = [activity.CPU, getattr(activity, "TPU", activity.PrivateUse1)]
    step = torch.compile(lambda t: (t * 2).sum(), backend="tpu",
                         fullgraph=True)
    with torch.inference_mode():
      x = torch.arange(8.0, device="tpu")
      step(x).cpu()
      sync()
      config = torch.tpu.profiler.TpuProfilerConfig(
          run_dir=trace_dir, host_tracer_level=0, python_tracer_level=0)
      with torch.profiler.profile(activities=activities,
                                  experimental_config=config):
        y = step(x)
        sync()
      y.cpu()
    files = glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"),
                      recursive=True)
    print(json.dumps({"backend": "tpu",
                      "xplane_files": len(files),
                      "trace_dir": trace_dir}))
""")


@dataclasses.dataclass(frozen=True)
class Check:
  """The outcome of one check.

  Attributes:
    name: Stable machine-readable name of the check.
    status: `OK`, `WARN`, `FAIL` or `SKIP`.
    detail: One human-readable line that explains the status.
    fix: Commands or steps that fix a `WARN` or `FAIL`. Empty if none is known.
    data: What the check measured, for scripts.
  """

  name: str
  status: str
  detail: str
  fix: str = ""
  data: _Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    """Returns the check as a JSON-serializable dictionary."""
    out: dict[str, Any] = {
        "name": self.name,
        "status": self.status,
        "detail": self.detail,
    }
    if self.fix:
      out["fix"] = self.fix
    if self.data:
      out["data"] = dict(self.data)
    return out


def is_secret_name(name: str) -> bool:
  """Whether the value of the variable `name` must not be printed."""
  return failure_record.is_secret_name(name)


def _redact(value: Any, environ: _Mapping[str, str]) -> Any:
  """Removes secrets from a JSON-like value, with the run records' rules.

  Args:
    value: A string, mapping, list or tuple, or any other value.
    environ: The environment whose secret-named values are removed.

  Returns:
    A copy of `value` (see `failure_record.redact_value`). Each value under a
    key that names a secret, each secret value of `environ` and each inline
    credential is `REDACTED`.
  """
  return failure_record.redact_value(
      value, environ, min_chars=_MIN_SECRET_TEXT_LEN
  )


def redact_check(check: Check, environ: _Mapping[str, str]) -> Check:
  """Returns `check` without the secret values of `environ`."""
  return dataclasses.replace(
      check,
      detail=_redact(check.detail, environ),
      fix=_redact(check.fix, environ),
      data=_redact(check.data, environ),
  )


def fetch_gce_metadata(
    path: str, *, base_url: str = _METADATA_URL
) -> str | None:
  """Reads one Compute Engine metadata value.

  The metadata server is link-local, so the request never goes through an
  HTTP proxy that the environment names.

  Args:
    path: The path relative to `base_url`, e.g. `instance/name`.
    base_url: The metadata server's `computeMetadata/v1/` URL. For tests.

  Returns:
    The value, or None if it is unavailable or longer than 64 KiB.
  """
  request = urllib.request.Request(
      base_url + path, headers={"Metadata-Flavor": "Google"}
  )
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  try:
    with opener.open(request, timeout=_METADATA_TIMEOUT_SEC) as response:
      body = response.read(_METADATA_MAX_BYTES + 1)
  except (urllib.error.URLError, OSError, ValueError):
    return None
  if len(body) > _METADATA_MAX_BYTES:
    return None
  return body.decode("utf-8", "replace")


def _installed_version(names: _Sequence[str]) -> str | None:
  """Returns the version of the first installed distribution in `names`."""
  for name in names:
    try:
      return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      continue
  return None


@dataclasses.dataclass(frozen=True)
class HostView:
  """Where the checks read the host from. Every field has a test seam.

  Attributes:
    environ: The process environment.
    pci_root: The PCI device tree.
    dev_root: The directory that stands for `/dev`.
    accel_class_root: The `accel` class tree.
    proc_root: The directory that stands for `/proc`.
    dmi_root: The DMI identity tree, which names the cloud platform.
    fs_root: The directory that stands for `/`, for container marker files.
    fetch_metadata: Reads a Compute Engine metadata path, relative to
      `computeMetadata/v1/`. Returns None if the value is unavailable.
    package_version: Returns the installed version of the first distribution
      name that is installed, or None.
    python_version: The interpreter version.
  """

  environ: _Mapping[str, str]
  pci_root: str = "/sys/bus/pci/devices"
  dev_root: str = "/dev"
  accel_class_root: str = "/sys/class/accel"
  proc_root: str = "/proc"
  dmi_root: str = "/sys/class/dmi/id"
  fs_root: str = "/"
  fetch_metadata: _Callable[[str], str | None] = fetch_gce_metadata
  package_version: _Callable[[_Sequence[str]], str | None] = _installed_version
  python_version: tuple[int, ...] = tuple(sys.version_info[:3])


def _read_text(path: str | os.PathLike[str]) -> str | None:
  """Returns a small file's contents, or None if it cannot be read."""
  try:
    return pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
  except OSError:
    return None


# PEP 440 versions. The parser is in harness_utils, so that the torch worker
# uses the same one. These names stay for the callers of this module.
Version = harness_utils.Version
parse_version = harness_utils.parse_version


def overall_status(checks: _Sequence[Check]) -> str:
  """Returns the worst status among `checks`, or `OK` if there are none."""
  statuses = {check.status for check in checks}
  for status in _STATUS_ORDER:
    if status in statuses:
      return STATUS_OK if status == STATUS_SKIP else status
  return STATUS_OK


def sysfs_tpu_slots(view: HostView) -> list[str]:
  """Returns the PCI slots of the TPU chips that sysfs lists, sorted.

  Sysfs is not namespaced, so in a container this lists every chip on the
  host, also the ones the container cannot open.

  Args:
    view: The host.

  Returns:
    One PCI slot per chip, e.g. `0000:00:05`.
  """
  allowed = chip_broker.device_id_allowlist(view.environ)
  try:
    entries = sorted(pathlib.Path(view.pci_root).iterdir())
  except OSError:
    return []
  slots: set[str] = set()
  for entry in entries:
    vendor = (_read_text(entry / "vendor") or "").strip().lower()
    device = (_read_text(entry / "device") or "").strip().lower()
    match = chip_broker.PCI_FUNCTION_RE.match(entry.name)
    if (
        vendor == chip_broker.GOOGLE_PCI_VENDOR_ID
        and device in allowed
        and match
    ):
      slots.add(match.group("slot"))
  return sorted(slots)


def sysfs_gpu_slots(view: HostView) -> list[str]:
  """Returns the PCI slots of the NVIDIA GPUs that sysfs lists, sorted.

  As for `sysfs_tpu_slots`, a container sees every GPU on the host here.

  Args:
    view: The host.

  Returns:
    One PCI slot per GPU, e.g. `0000:04:00`.
  """
  try:
    entries = sorted(pathlib.Path(view.pci_root).iterdir())
  except OSError:
    return []
  slots: set[str] = set()
  for entry in entries:
    vendor = (_read_text(entry / "vendor") or "").strip().lower()
    pci_class = (_read_text(entry / "class") or "").strip().lower()
    match = chip_broker.PCI_FUNCTION_RE.match(entry.name)
    if (
        vendor == chip_broker.NVIDIA_PCI_VENDOR_ID
        and pci_class.startswith(chip_broker.DISPLAY_CLASS_PREFIX)
        and match
    ):
      slots.add(match.group("slot"))
  return sorted(slots)


def _device_nodes(view: HostView) -> list[dict[str, Any]]:
  """Lists the TPU device nodes in `/dev` with their type and access."""
  candidates: list[str] = []
  vfio = pathlib.Path(view.dev_root, "vfio")
  try:
    candidates.extend(
        f"/dev/vfio/{entry.name}"
        for entry in vfio.iterdir()
        if entry.name.isdigit()
    )
  except OSError:
    pass  # No vfio directory: chips, if any, use the accel driver.
  try:
    names = os.listdir(view.dev_root)
  except OSError:
    names = []
  candidates.extend(
      f"/dev/{name}" for name in names if _ACCEL_NODE_RE.match(name)
  )
  nodes = []
  for node in sorted(candidates):
    local = os.path.join(view.dev_root, os.path.relpath(node, "/dev"))
    try:
      is_char = stat.S_ISCHR(os.stat(local).st_mode)
    except OSError:
      is_char = False
    nodes.append({
        "path": node,
        "char_device": is_char,
        "readable": os.access(local, os.R_OK),
    })
  return nodes


def _discover_chips(view: HostView) -> list[chip_broker.Chip]:
  """Returns the chips that the broker would lease, as the view sees them."""
  return chip_broker.discover_chips(
      pci_root=view.pci_root,
      dev_root=view.dev_root,
      accel_class_root=view.accel_class_root,
      environ=view.environ,
      nvidia_proc_root=os.path.join(view.proc_root, "driver", "nvidia", "gpus"),
  )


def _docker_run_fix() -> str:
  """Returns the `docker run` flags that give a container the chips."""
  return f"`docker run {' '.join(DOCKER_DEVICE_FLAGS)} ...`"


def check_chips(view: HostView) -> Check:
  """Compares the chips on the PCI bus with the ones this process can open."""
  slots = sysfs_tpu_slots(view)
  usable = _discover_chips(view)
  nodes = _device_nodes(view)
  numa_nodes = [chip.numa_node for chip in usable]
  data = {
      "sysfs_chips": len(slots),
      "usable_chips": len(usable),
      "usable_device_paths": [chip.device_path for chip in usable],
      "usable_numa_nodes": numa_nodes,
      "device_nodes": nodes,
  }
  if not slots and not any(
      chip.platform == chip_broker.TPU_PLATFORM for chip in usable
  ):
    return _check_gpus(view, usable, data)
  synthetic = [chip for chip in usable if chip.device_path is None]
  if not slots and len(synthetic) == len(usable):
    return Check(
        "chips",
        STATUS_WARN,
        f"sysfs lists no TPU chip; XLOOP_NUM_CHIPS makes {len(usable)}"
        " synthetic chip(s) with no device node, so runs may use the CPU",
        data=data,
    )
  if not usable:
    return Check(
        "chips",
        STATUS_FAIL,
        f"sysfs lists {len(slots)} TPU chip(s), but this process can open"
        " none of their device nodes",
        fix=(
            f"In a container, pass the nodes in: {_docker_run_fix()}. On a"
            " host, check that this user can read /dev/vfio/*."
        ),
        data=data,
    )
  detail = f"{len(usable)} of {len(slots)} TPU chip(s) usable by this process"
  if not slots:
    detail = (
        f"{len(usable)} TPU chip(s) usable by this process; sysfs lists none"
    )
  known_nodes = sorted({node for node in numa_nodes if node is not None})
  if known_nodes:
    detail += f", on NUMA node(s) {', '.join(map(str, known_nodes))}"
  return Check("chips", STATUS_OK, detail, data=data)


def _check_gpus(
    view: HostView,
    usable: _Sequence[chip_broker.Chip],
    data: dict[str, Any],
) -> Check:
  """The `chips` check of a host without TPU chips: its NVIDIA GPUs.

  Args:
    view: The host.
    usable: The chips that the broker would lease: GPUs, or synthetic chips.
    data: The data of the check so far. GPU counts are added to it.

  Returns:
    The check.
  """
  gpu_slots = sysfs_gpu_slots(view)
  gpus = [chip for chip in usable if chip.platform == chip_broker.GPU_PLATFORM]
  data = {**data, "sysfs_gpus": len(gpu_slots), "usable_gpus": len(gpus)}
  if gpus:
    return Check(
        "chips",
        STATUS_OK,
        f"{len(gpus)} of {len(gpu_slots)} NVIDIA GPU(s) usable by this process",
        data=data,
    )
  if gpu_slots:
    return Check(
        "chips",
        STATUS_FAIL,
        f"sysfs lists {len(gpu_slots)} NVIDIA GPU(s), but this process can"
        " open none of their /dev/nvidia* nodes",
        fix=(
            f"In a container, pass the GPUs in: `docker run {DOCKER_GPU_FLAG}"
            " ...`. On a host, check that the NVIDIA driver is loaded"
            " (`nvidia-smi`) and that this user can read /dev/nvidia*."
        ),
        data=data,
    )
  return Check(
      "chips",
      STATUS_WARN,
      "no TPU chips or NVIDIA GPUs found; runs use the CPU",
      data=data,
  )


def check_environment(view: HostView) -> Check:
  """Reports the variables that choose chips and topology."""
  selected = {
      name: REDACTED if is_secret_name(name) else value
      for name, value in sorted(view.environ.items())
      if name in _ENV_NAMES or name.startswith(_ENV_PREFIXES)
  }
  detail = f"{len(selected)} TPU, engine or framework variable(s) set"
  return Check("environment", STATUS_OK, detail, data={"variables": selected})


def _on_compute_engine(view: HostView) -> bool:
  """Whether the DMI identity names Compute Engine."""
  product = _read_text(os.path.join(view.dmi_root, "product_name")) or ""
  vendor = _read_text(os.path.join(view.dmi_root, "bios_vendor")) or ""
  return "Google Compute Engine" in product or vendor.strip() == "Google"


def _shell_word(value: str) -> str:
  """Quotes `value` for a POSIX shell, unless it is a `<...>` placeholder."""
  return value if _PLACEHOLDER_RE.match(value) else shlex.quote(value)


def _yaml_string(value: str) -> str:
  """Returns `value` as a single-quoted YAML scalar."""
  return "'" + value.replace("'", "''") + "'"


def tpu_env_yaml(
    *, project: str, zone: str, topology: str, chips_per_host_bounds: str
) -> str:
  """Returns the `tpu-env` metadata of a single-host TPU7x VM.

  `deploy/gce_tpu7x_metadata.sh` writes the same keys and values, in the same
  order. The deploy files test checks that the two agree.

  Args:
    project: The VM's project ID.
    zone: The VM's zone.
    topology: The chip topology, e.g. `1x1x1`.
    chips_per_host_bounds: The chips of the host as `x,y,z`, e.g. `1,1,1`.

  Returns:
    YAML text, one `KEY: 'value'` line per key.
  """
  entries = (
      ("TPU_ACCELERATOR_TYPE", ""),
      ("TPU_PROCESS_ADDRESSES", ""),
      ("TPU_WORKER_ID", ""),
      ("NODE_ID", "nodeid"),
      ("CONSUMER_PROJECT_ID", project),
      ("ZONE", zone),
      ("TOPOLOGY", topology),
      ("WRAP", "false,false,false"),
      ("ALT", "false"),
      ("CHIPS_PER_HOST_BOUNDS", chips_per_host_bounds),
      ("HOST_BOUNDS", "1,1,1"),
      ("TPU_RUNTIME_METRICS_PORTS", "8431,8432,8433,8434,8435,8436,8437,8438"),
      ("ENABLE_ICI_RESILIENCY", "false"),
      ("ENABLE_IMPROVED_REROUTE_ALLREDUCE_STRATEGY", "false"),
      ("INJECT_SLICE_BUILDER_FAULT", "false"),
  )
  return "".join(f"{key}: {_yaml_string(value)}\n" for key, value in entries)


def metadata_fix(
    instance: str,
    zone: str,
    internal_ip: str,
    machine_type: str,
    project: str = "<project>",
) -> str:
  """Returns the commands that add the TPU metadata a bare VM lacks.

  A Compute Engine TPU VM created without TPU metadata has no
  `accelerator-type` and no `tpu-env`. The TPU runtime then does not start,
  and setting the same values as environment variables is not enough.

  Args:
    instance: The VM name.
    zone: The VM zone.
    internal_ip: The VM's internal IP address.
    machine_type: The machine type, e.g. `tpu7x-standard-1t`.
    project: The VM's project ID.

  Returns:
    Shell commands to run from a workstation with `gcloud`, then a reset.
    Values that are not `<...>` placeholders are quoted for the shell.
  """
  accelerator_type = "<accelerator-type>"
  topology, bounds = "<topology, e.g. 1x1x1>", "<chips per host, e.g. 1,1,1>"
  match = _TPU7X_MACHINE_RE.match(machine_type)
  if match and int(match.group("chips")) in _TPU7X_TOPOLOGY:
    chips = int(match.group("chips"))
    accelerator_type = f"tpu7x-{2 * chips}"
    topology, bounds = _TPU7X_TOPOLOGY[chips]
  tpu_env = tpu_env_yaml(
      project=project,
      zone=zone,
      topology=topology,
      chips_per_host_bounds=bounds,
  )
  instance, zone = _shell_word(instance), _shell_word(zone)
  metadata = f"accelerator-type={accelerator_type},agent-worker-number=0"
  return "\n".join((
      # The quoted delimiter keeps the shell from expanding the YAML.
      "cat > tpu-env.yaml <<'EOF'",
      tpu_env + "EOF",
      f"printf 'unknown:unknown:%s' {_shell_word(internal_ip)} > endpoints.txt",
      "files=worker-network-endpoints=endpoints.txt,tpu-env=tpu-env.yaml",
      f"gcloud compute instances add-metadata {instance} --zone={zone} \\",
      f"  --metadata={metadata} \\",
      '  --metadata-from-file="${files}"',
      f"gcloud compute instances reset {instance} --zone={zone}",
  ))


def check_gce_metadata(view: HostView, num_sysfs_chips: int) -> Check:
  """Checks the instance metadata that the TPU runtime reads on GCE."""
  if not _on_compute_engine(view):
    return Check("gce_metadata", STATUS_SKIP, "not a Compute Engine VM")
  if view.environ.get("TPU_SKIP_MDS_QUERY"):
    return Check(
        "gce_metadata",
        STATUS_SKIP,
        "TPU_SKIP_MDS_QUERY is set: the platform passes the TPU config in"
        " environment variables",
    )
  name = view.fetch_metadata("instance/name")
  if name is None:
    return Check(
        "gce_metadata", STATUS_WARN, "the metadata server is not reachable"
    )
  attributes = {
      key: view.fetch_metadata(f"instance/attributes/{key}")
      for key in (
          "accelerator-type",
          "tpu-env",
          "agent-worker-number",
          "worker-network-endpoints",
      )
  }
  endpoints = attributes["worker-network-endpoints"] or ""
  data = {
      "accelerator_type": attributes["accelerator-type"],
      "has_tpu_env": attributes["tpu-env"] is not None,
      "agent_worker_number": attributes["agent-worker-number"],
      "num_workers": len([e for e in endpoints.split(",") if e.strip()]),
  }
  missing = [k for k in ("accelerator-type", "tpu-env") if not attributes[k]]
  if not missing:
    detail = f"accelerator-type={attributes['accelerator-type']}"
    return Check("gce_metadata", STATUS_OK, detail, data=data)
  if not num_sysfs_chips:
    return Check(
        "gce_metadata", STATUS_SKIP, "no TPU chips on this VM", data=data
    )
  zone = (view.fetch_metadata("instance/zone") or "").rsplit("/", 1)[-1]
  machine = (view.fetch_metadata("instance/machine-type") or "").rsplit("/")[-1]
  ip = view.fetch_metadata("instance/network-interfaces/0/ip") or "<ip>"
  project = view.fetch_metadata("project/project-id") or "<project>"
  return Check(
      "gce_metadata",
      STATUS_FAIL,
      f"TPU VM metadata lacks {', '.join(missing)}, so the TPU runtime cannot"
      " start",
      fix=metadata_fix(name, zone or "<zone>", ip, machine, project=project),
      data=data,
  )


def check_versions(view: HostView, want_torch: bool) -> list[Check]:
  """Reports package versions and the combinations known to fail."""
  versions = {key: view.package_version(names) for key, names in _PACKAGES}
  checks = [
      Check("versions", STATUS_OK, "installed package versions", data=versions)
  ]
  python = tuple(view.python_version)
  jax, jaxlib = parse_version(versions["jax"]), parse_version(
      versions["jaxlib"]
  )
  if jax and jaxlib and jax.release[:2] != jaxlib.release[:2]:
    checks.append(
        Check(
            "jax_jaxlib",
            STATUS_WARN,
            f"jax {versions['jax']} and jaxlib {versions['jaxlib']} differ",
            fix="pip install -U 'jax[tpu]'",
        )
    )
  checks.append(_check_torch_stack(versions, python, want_torch))
  return checks


def _check_torch_stack(
    versions: _Mapping[str, str | None],
    python: tuple[int, ...],
    want_torch: bool,
) -> Check:
  """Checks the versions that torch items need."""
  problems: list[str] = []
  if python[:2] < _MIN_PYTHON_FOR_TORCH_TPU:
    problems.append(f"Python {'.'.join(map(str, python))} is older than 3.11")
  if not versions["torch_tpu"]:
    problems.append("torch_tpu is not installed")
  else:
    libtpu = parse_version(versions["libtpu"])
    minimum = Version(release=_MIN_LIBTPU_FOR_TORCH_TPU)
    minimum_text = ".".join(map(str, _MIN_LIBTPU_FOR_TORCH_TPU))
    if versions["libtpu"] is None:
      problems.append(
          f"libtpu is not installed (torch_tpu needs {minimum_text} or newer)"
      )
    elif libtpu is None or libtpu < minimum:
      problems.append(
          f"libtpu {versions['libtpu']} is older than {minimum_text}"
      )
    torch = parse_version(versions["torch"])
    if not torch:
      problems.append("torch is not installed")
    elif torch.release[:2] in _TORCH_VERSIONS_WITHOUT_TORCH_TPU:
      problems.append(f"torch {versions['torch']} has no torch_tpu build")
  data = {"python": ".".join(map(str, python)), "problems": problems}
  if not problems:
    return Check("torch_stack", STATUS_OK, "torch items can run", data=data)
  if not want_torch and not versions["torch_tpu"]:
    return Check(
        "torch_stack",
        STATUS_SKIP,
        "torch_tpu is not installed; only JAX items can run",
        data=data,
    )
  return Check(
      "torch_stack",
      STATUS_FAIL,
      "; ".join(problems),
      fix="On Python 3.11 or newer: pip install -U 'xprof[xloop]' 'jax[tpu]'",
      data=data,
  )


def _mounts(view: HostView) -> list[dict[str, str]]:
  """Parses this process's mount table into mount point, root and type."""
  text = _read_text(os.path.join(view.proc_root, "self", "mountinfo")) or ""
  mounts = []
  for line in text.splitlines():
    fields = line.split(" ")
    if " - " not in line or len(fields) < 5:
      continue
    fs_type = line.split(" - ", 1)[1].split(" ")[0]
    mounts.append({
        "root": fields[3].replace("\\040", " "),
        "mount_point": fields[4].replace("\\040", " "),
        "fs_type": fs_type,
    })
  return mounts


def _covering_mount(
    path: str, mounts: _Sequence[_Mapping[str, str]]
) -> _Mapping[str, str] | None:
  """Returns the mount that holds `path`: the longest matching mount point."""
  best = None
  for mount in mounts:
    point = mount["mount_point"]
    if path == point or path.startswith(point.rstrip("/") + "/"):
      if best is None or len(point) > len(best["mount_point"]):
        best = mount
  return best


def container_runtime(view: HostView) -> str | None:
  """Returns the container runtime this process runs in, or None."""
  if view.environ.get("KUBERNETES_SERVICE_HOST"):
    return "kubernetes"
  if os.path.exists(os.path.join(view.fs_root, ".dockerenv")):
    return "docker"
  if os.path.exists(os.path.join(view.fs_root, "run", ".containerenv")):
    return "podman"
  cgroup = _read_text(os.path.join(view.proc_root, "1", "cgroup")) or ""
  for marker, runtime in (
      ("kubepods", "kubernetes"),
      ("docker", "docker"),
      ("libpod", "podman"),
      ("containerd", "containerd"),
      ("lxc", "lxc"),
  ):
    if marker in cgroup:
      return runtime
  return None


def check_container(view: HostView) -> Check:
  """Reports the container runtime and how the device nodes got in."""
  runtime = container_runtime(view)
  mounts = _mounts(view)
  vfio_mount = _covering_mount("/dev/vfio", mounts)
  nodes = [
      node
      for node in _device_nodes(view)
      if node["path"].startswith("/dev/vfio")
  ]
  data = {
      "runtime": runtime,
      "vfio_bind_mounted": bool(
          vfio_mount and vfio_mount["mount_point"].startswith("/dev/vfio")
      ),
      "vfio_nodes_are_char_devices": (
          bool(nodes) and all(node["char_device"] for node in nodes)
      ),
  }
  if runtime is None:
    return Check("container", STATUS_OK, "not in a container", data=data)
  if nodes and not data["vfio_nodes_are_char_devices"]:
    return Check(
        "container",
        STATUS_FAIL,
        "/dev/vfio entries in this container are not device nodes",
        fix=f"Pass the devices with `{DOCKER_DEVICE_FLAGS[0]}`.",
        data=data,
    )
  return Check("container", STATUS_OK, f"running under {runtime}", data=data)


def check_lease_dir(view: HostView) -> Check:
  """Checks that the lease directory is usable and shared."""
  path = chip_broker.default_lease_dir(environ=view.environ)
  data: dict[str, Any] = {
      "path": path,
      "from_env": LEASE_DIR_ENV in view.environ,
  }
  if os.path.islink(path):
    return Check("lease_dir", STATUS_FAIL, f"{path} is a symlink", data=data)
  existing = path
  while not os.path.exists(existing):
    existing = os.path.dirname(existing)
  writable = os.access(existing, os.W_OK | os.X_OK)
  mode = stat.S_IMODE(os.stat(existing).st_mode)
  data.update(exists=existing == path, writable=writable, mode=oct(mode))
  if not writable:
    return Check(
        "lease_dir",
        STATUS_FAIL,
        f"{existing} is not writable by this user",
        fix=f"Set {LEASE_DIR_ENV} to a directory with mode 1777.",
        data=data,
    )
  mount = _covering_mount(path, _mounts(view))
  data["mount_point"] = mount["mount_point"] if mount else None
  if container_runtime(view) and (not mount or mount["mount_point"] == "/"):
    return Check(
        "lease_dir",
        STATUS_WARN,
        "leases live in the container's own filesystem, so the host and"
        " other containers cannot see them",
        fix=(
            "Mount one host directory into every container that shares the"
            f" chips (`-v {HOST_LEASE_DIR}:{CONTAINER_LEASE_DIR}`) and set"
            f" {LEASE_DIR_ENV}={CONTAINER_LEASE_DIR}."
        ),
        data=data,
    )
  if existing == path and mode & 0o1777 != 0o1777:
    return Check(
        "lease_dir",
        STATUS_WARN,
        f"mode {oct(mode)}: other users on this host cannot lease chips",
        fix=f"chmod 1777 {path}",
        data=data,
    )
  return Check("lease_dir", STATUS_OK, f"{path} is usable", data=data)


def _int_or_none(text: str | None) -> int | None:
  """Parses an integer, or returns None for a missing or invalid value."""
  try:
    return int(text) if text is not None else None
  except ValueError:
    return None


def _tpu_env_values(raw: str | None) -> dict[str, str]:
  """Parses the `tpu-env` metadata YAML, one `KEY: 'value'` per line."""
  values = {}
  for line in (raw or "").splitlines():
    name, separator, value = line.partition(":")
    if separator and name.strip():
      values[name.strip()] = value.strip().strip("'\"")
  return values


def _slice_from_metadata(view: HostView) -> tuple[dict[str, str], str]:
  """Reads the multi-host variables of a TPU VM from its metadata.

  On a TPU VM, the hosts of a slice and the worker id are in the instance
  metadata, not in the login environment.

  Args:
    view: The host.

  Returns:
    The variables, named as in the environment, and "metadata" if any came
    from there, else "".
  """
  if not _on_compute_engine(view) or view.environ.get("TPU_SKIP_MDS_QUERY"):
    return {}, ""
  tpu_env = _tpu_env_values(view.fetch_metadata("instance/attributes/tpu-env"))
  names = (
      "TPU_WORKER_HOSTNAMES",
      "TPU_WORKER_ID",
      "MEGASCALE_NUM_SLICES",
      "MEGASCALE_SLICE_ID",
      "MEGASCALE_COORDINATOR_ADDRESS",
  )
  values = {name: tpu_env[name] for name in names if tpu_env.get(name)}
  if "TPU_WORKER_HOSTNAMES" not in values:
    endpoints = view.fetch_metadata(
        "instance/attributes/worker-network-endpoints"
    )
    hosts = [e.strip() for e in (endpoints or "").split(",") if e.strip()]
    if hosts:
      values["TPU_WORKER_HOSTNAMES"] = ",".join(hosts)
  if "TPU_WORKER_ID" not in values:
    worker = view.fetch_metadata("instance/attributes/agent-worker-number")
    if worker:
      values["TPU_WORKER_ID"] = worker.strip()
  return values, "metadata" if values else ""


def check_multihost(view: HostView) -> Check:
  """Checks that the multi-host and multi-slice variables agree.

  The variables come from the environment, else, on a TPU VM, from the
  instance metadata. A host of a slice with several hosts is reported as
  such, because a run there needs `--multihost` on every host.

  Args:
    view: The host.

  Returns:
    The check. It fails if the variables do not fit together.
  """
  env: dict[str, str] = dict(view.environ)
  source = "environment"
  if not env.get("TPU_WORKER_HOSTNAMES"):
    from_metadata, metadata_source = _slice_from_metadata(view)
    if from_metadata:
      env = {**from_metadata, **{k: v for k, v in env.items() if v}}
      source = metadata_source
  hosts = [
      host for host in env.get("TPU_WORKER_HOSTNAMES", "").split(",") if host
  ]
  worker_id = _int_or_none(
      env.get("TPU_WORKER_ID", env.get("CLOUD_TPU_TASK_ID"))
  )
  num_slices = _int_or_none(env.get("MEGASCALE_NUM_SLICES")) or 1
  slice_id = _int_or_none(env.get("MEGASCALE_SLICE_ID"))
  data = {
      "num_hosts": max(len(hosts), 1),
      "worker_id": worker_id,
      "num_slices": num_slices,
      "slice_id": slice_id,
      "source": source,
  }
  problems = []
  if len(hosts) > 1 and (worker_id is None or not 0 <= worker_id < len(hosts)):
    problems.append(
        f"TPU_WORKER_ID={worker_id} is not an index into the"
        f" {len(hosts)} TPU_WORKER_HOSTNAMES"
    )
  if num_slices > 1:
    if slice_id is None or not 0 <= slice_id < num_slices:
      problems.append(
          f"MEGASCALE_SLICE_ID={slice_id} is not in [0, {num_slices})"
      )
    if not env.get("MEGASCALE_COORDINATOR_ADDRESS"):
      problems.append("MEGASCALE_COORDINATOR_ADDRESS is not set")
  if problems:
    return Check("multihost", STATUS_FAIL, "; ".join(problems), data=data)
  if num_slices > 1:
    detail = f"multi-slice: slice {slice_id} of {num_slices}"
  elif len(hosts) > 1:
    detail = f"multi-host: worker {worker_id} of {len(hosts)}"
  else:
    detail = "single host"
  if num_slices > 1 or len(hosts) > 1:
    detail += (
        f" (from the {source}); this host is part of a slice with several"
        " hosts, so run with --multihost on every host"
    )
  return Check("multihost", STATUS_OK, detail, data=data)


def run_profiler_smoke(
    framework: str,
    env: _Mapping[str, str],
    python: str | None,
    *,
    expect_backend: str = "",
    pass_fds: _Sequence[int] = (),
    run: _Callable[..., Any] = subprocess.run,
    timeout_sec: float = _SMOKE_TIMEOUT_SEC,
    count_modules: _Callable[[str], tuple[int, str]] = (
        trace_timing_lib.count_timed_module_executions
    ),
) -> Check:
  """Starts and stops a profiler around one small op, in a child process.

  A child process, because initializing a framework claims every chip it can
  see, and the parent must not hold chips after the check.

  Args:
    framework: `jax` or `torch`.
    env: The child's complete environment, already pinned to one chip.
    python: The interpreter to run. None or empty skips the check.
    expect_backend: `tpu` or `gpu` to fail if the framework ran on another
      backend, or if the engine cannot time the trace. A framework that silently
      falls back to the CPU still writes a trace, but the trace holds no device
      time. A trace can also have device time in a form that the engine does not
      read. Empty checks neither.
    pass_fds: Descriptors that the child inherits: the lease's lock descriptors,
      which `XLOOP_LEASE_FDS` in `env` names.
    run: Runs a command, with the `subprocess.run` signature. For tests.
    timeout_sec: How long the child may take.
    count_modules: Counts the module executions that the engine can time in a
      trace directory, and says why there are none. For tests.

  Returns:
    `OK` if the child wrote at least one `.xplane.pb` file on the expected
    backend, and the engine can time it. `FAIL` if the temporary directory
    cannot be created. The child writes its trace to a new `xloop_doctor_`
    directory, which is removed when the check ends, also on a failure, a
    timeout or an exception. Only when the engine cannot time the trace is the
    directory kept, and the check's detail names it, so that the trace can be
    reported.
  """
  name = f"profiler_{framework}"
  if not python:
    return Check(name, STATUS_SKIP, "no Python interpreter path is known")
  script = _JAX_PROFILER_SMOKE if framework == "jax" else _TORCH_PROFILER_SMOKE
  try:
    trace_dir = tempfile.mkdtemp(prefix="xloop_doctor_")
  except OSError as e:
    return Check(
        name,
        STATUS_FAIL,
        f"cannot create a temporary trace directory: {e}",
        fix="Set TMPDIR to a directory that you can write to.",
    )
  keep_trace = False
  try:
    try:
      completed = run(
          [python, "-c", script, trace_dir],
          env=dict(env),
          pass_fds=tuple(pass_fds),
          capture_output=True,
          text=True,
          timeout=timeout_sec,
          check=False,
      )
    except subprocess.TimeoutExpired:
      return Check(name, STATUS_FAIL, f"timed out after {timeout_sec:.0f} s")
    lines = (completed.stdout or "").strip().splitlines()
    try:
      result = json.loads(lines[-1]) if lines else {}
    except json.JSONDecodeError:
      result = {}
    if completed.returncode != 0 or not result:
      tail = (completed.stderr or "").strip()[-1500:]
      return Check(
          name,
          STATUS_FAIL,
          f"exited {completed.returncode}: {tail.splitlines()[-1:]}",
          data={"stderr_tail": tail},
      )
    if not result.get("xplane_files"):
      return Check(name, STATUS_FAIL, "no .xplane.pb was written", data=result)
    if expect_backend and result.get("backend") != expect_backend:
      return Check(
          name,
          STATUS_FAIL,
          f"ran on {result.get('backend')}, not on the"
          f" {expect_backend.upper()}",
          fix=(
              f"pip install -U {_JAX_INSTALL_BY_BACKEND.get(expect_backend)},"
              " and check the `chips` result."
          ),
          data=result,
      )
    detail = f"{result['xplane_files']} trace file(s) on {result['backend']}"
    if expect_backend:
      modules, problem = count_modules(str(result.get("trace_dir", "")))
      result = {**result, "timed_module_executions": modules}
      if not modules:
        # The trace is the evidence that the owners need, so it stays.
        keep_trace = True
        return Check(
            name,
            STATUS_FAIL,
            f"the engine cannot time the trace: {problem}. The trace is kept"
            f" in {trace_dir}.",
            fix="Update the XLoop Engine, or report the trace to its owners.",
            data=result,
        )
      detail += f", {modules} timed module execution(s)"
    return Check(name, STATUS_OK, detail, data=result)
  finally:
    if not keep_trace:
      shutil.rmtree(trace_dir, ignore_errors=True)


def _pinned_env(
    base: _Mapping[str, str], lease_env: _Mapping[str, str | None]
) -> dict[str, str]:
  """Applies a lease's variables to an environment. None removes a variable."""
  env = dict(base)
  for name, value in lease_env.items():
    if value is None:
      env.pop(name, None)
    else:
      env[name] = value
  return env


def profiler_checks(
    view: HostView,
    *,
    want_torch: bool,
    python: str,
    lease_timeout_sec: float,
    make_broker: _Callable[[], chip_broker.ChipBroker] = chip_broker.ChipBroker,
    run: _Callable[..., Any] = subprocess.run,
    count_modules: _Callable[[str], tuple[int, str]] = (
        trace_timing_lib.count_timed_module_executions
    ),
) -> list[Check]:
  """Runs the profiler smoke checks, each pinned to one leased chip.

  The chip is leased through the broker, so the check never takes a chip
  that a running benchmark holds.

  Args:
    view: The host.
    want_torch: Run the torch check even if torch_tpu is not installed, so that
      its absence is reported as a failure.
    python: The interpreter for the child processes.
    lease_timeout_sec: How long to wait for a free chip.
    make_broker: Creates the chip broker. For tests.
    run: Runs a command, with the `subprocess.run` signature. For tests.
    count_modules: See `run_profiler_smoke`. For tests.

  Returns:
    One check per framework. No check holds a secret value of the environment.
  """
  checks = _profiler_checks(
      view,
      want_torch=want_torch,
      python=python,
      lease_timeout_sec=lease_timeout_sec,
      make_broker=make_broker,
      run=run,
      count_modules=count_modules,
  )
  return [redact_check(check, view.environ) for check in checks]


def _profiler_checks(
    view: HostView,
    *,
    want_torch: bool,
    python: str,
    lease_timeout_sec: float,
    make_broker: _Callable[[], chip_broker.ChipBroker],
    run: _Callable[..., Any],
    count_modules: _Callable[[str], tuple[int, str]],
) -> list[Check]:
  """Runs `profiler_checks` without redaction. See there."""
  frameworks = []
  if view.package_version(("jax",)):
    frameworks.append("jax")
  if want_torch or view.package_version(("torch_tpu", "torch-tpu")):
    frameworks.append("torch")
  if not frameworks:
    return [Check("profiler", STATUS_SKIP, "neither JAX nor torch_tpu found")]

  usable = _discover_chips(view)
  if not usable:
    checks = []
    if "jax" in frameworks:
      checks.append(run_profiler_smoke("jax", view.environ, python, run=run))
    if "torch" in frameworks:
      checks.append(
          Check("profiler_torch", STATUS_SKIP, "torch_tpu needs a TPU chip")
      )
    return checks

  try:
    broker = make_broker()
    with broker.lease(timeout_sec=lease_timeout_sec) as lease:
      env = _pinned_env(view.environ, lease.env(environ=view.environ))
      backend = (
          "gpu" if lease.chip.platform == chip_broker.GPU_PLATFORM else "tpu"
      )
      checks = []
      for framework in frameworks:
        if framework == "torch" and backend == "gpu":
          checks.append(
              Check("profiler_torch", STATUS_SKIP, "torch_tpu needs a TPU chip")
          )
          continue
        checks.append(
            run_profiler_smoke(
                framework,
                env,
                python,
                expect_backend=backend,
                pass_fds=lease.fds,
                run=run,
                count_modules=count_modules,
            )
        )
      return checks
  except chip_broker.NoCapacityError:
    return [
        Check(
            "profiler",
            STATUS_SKIP,
            f"every chip stayed leased for {lease_timeout_sec:.0f} s",
        )
    ]
  except chip_broker.ChipBrokerError as e:
    return [Check("profiler", STATUS_WARN, f"cannot lease a chip: {e}")]


def report(checks: _Sequence[Check]) -> dict[str, Any]:
  """Returns the JSON report for `checks`.

  Values under keys that name a secret (see `is_secret_name`) and inline
  credentials are replaced by `REDACTED`, also for checks that did not go
  through `redact_check`.

  Args:
    checks: The checks, in the order to report them.

  Returns:
    The overall `status`, the count per status, and one record per check.
  """
  counts = {status: 0 for status in _STATUS_ORDER}
  for check in checks:
    counts[check.status] = counts.get(check.status, 0) + 1
  return {
      "status": overall_status(checks),
      "counts": counts,
      "checks": [_redact(check.to_dict(), {}) for check in checks],
  }


def host_checks(view: HostView, want_torch: bool) -> list[Check]:
  """Runs every check that only reads the host.

  Args:
    view: The host.
    want_torch: Fail the torch check if torch_tpu is missing.

  Returns:
    The checks. No check holds a secret value of the environment.
  """
  chips = check_chips(view)
  checks = [
      chips,
      check_environment(view),
      check_gce_metadata(view, chips.data.get("sysfs_chips", 0)),
      *check_versions(view, want_torch),
      check_container(view),
      check_lease_dir(view),
      check_multihost(view),
  ]
  return [redact_check(check, view.environ) for check in checks]
