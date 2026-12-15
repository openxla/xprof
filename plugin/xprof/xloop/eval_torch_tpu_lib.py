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
"""PyTorch measurement harness for the XLoop Engine, for torch_tpu.

Times a PyTorch sub-graph that runs through torch_tpu, and any Pallas kernel
that the sub-graph calls through `torch.tpu.pallas.jax_op`. It has the same
contract as `eval_jax_lib`, so the worker, the trace reader and the summarizer
need no torch-specific code.

How one role is measured:

  * The role is compiled with `torch.compile(backend="tpu", fullgraph=True,
    dynamic=False)`. An item can allow graph breaks with
    `torch_options.fullgraph: false`. The compiled function makes every output
    contiguous, so a
    view output does not add an eager copy after the graph.
  * Every role runs under `torch.inference_mode()` with all parameters frozen.
    With gradients on, torch_tpu runs an extra module per call, and a `jax_op`
    kernel does not compile.
  * Warmup runs until a full pass compiles nothing new. Then the inputs of the
    timed samples are generated and moved to the device.
  * The timed samples of a block run inside one `torch.profiler.profile`
    capture, with a directory of its own. Recompilation is an error inside the
    block, and any compile that the block causes fails the timing.
  * A block of N samples runs N+1 separators, which come from an engine-written
    file `xloop_torch_separator_<nonce>.py`: one before the first sample and one
    after each sample. Right before the separator after a sample, a compiled
    function of its own computes the fingerprint of that sample's outputs on
    the device. It is not part of the separator module: in one graph, a newer
    torch_tpu names the module after the fingerprint's first op, and the
    separator module would lose the nonce. The trace reader lists the
    fingerprint module (`{role}_fingerprint_module`) with the engine modules,
    does not count it, and reports its time apart
    (`{role}_fingerprint_times_sec`). The trace reader times
    each sample as the sum of all modules between two separators ("window"
    timing), because torch_tpu module names are not stable enough to select one
    module by name.
  * Outputs are copied to the host only after the capture closes, because each
    copy runs a module of its own. bfloat16 and float8 travel as their raw bits.

Requires `torch`, and `torch_tpu` to run on a TPU. The engine imports this
module lazily, only in the process that runs a torch role.
"""

from __future__ import annotations

import collections.abc
import contextlib
import copy
import ctypes
import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import os
import pathlib
import platform
import random
import re
import secrets
import socket
import tempfile
import time
import types
from typing import Any, NamedTuple

import ml_dtypes
import numpy as np
import torch
from torch.utils import _pytree as pytree

from xprof.xloop import compare_lib
from xprof.xloop import harness_utils

_Callable = collections.abc.Callable
_Iterator = collections.abc.Iterator
_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

BenchmarkFunc = _Callable[..., Any]
# `generate(seed) -> (args, kwargs)`, with CPU tensors.
InputGenerator = _Callable[[int], tuple[_Sequence[Any], dict[str, Any]]]
_SampleInputs = tuple[list[Any], dict[str, Any]]

logger = logging.getLogger(__name__)

# Untimed warmup samples that a role runs again before each later block.
_REWARMUP_SAMPLES = 2

# Warmup passes over the warmup inputs, at most, until one compiles nothing.
_MAX_WARMUP_PASSES = 3

# The seed under which model weights are built, so that the reference and a
# candidate built the same way get the same weights.
WEIGHT_SEED = 0

# torch roles are always timed by windows between separators.
TIMING_MODE = "window"

# How a role is compiled. "eager" times are for information only.
COMPILE_MODE_COMPILED = "compiled"
COMPILE_MODE_EAGER = "eager"
COMPILE_MODES = (COMPILE_MODE_COMPILED, COMPILE_MODE_EAGER)

# How a candidate gets the reference weights. Empty lets the engine pick, in
# the order transform_state, strict_load, same_seed.
WEIGHT_TRANSFER_STRICT_LOAD = "strict_load"
WEIGHT_TRANSFER_TRANSFORM_STATE = "transform_state"
WEIGHT_TRANSFER_SAME_SEED = "same_seed"
WEIGHT_TRANSFER_MODES = (
    "",
    WEIGHT_TRANSFER_STRICT_LOAD,
    WEIGHT_TRANSFER_TRANSFORM_STATE,
    WEIGHT_TRANSFER_SAME_SEED,
)

# `TorchOptions.CompileMode` values, by number, and the mode each one names.
# COMPILE_MODE_UNSPECIFIED (0) is the default, which compiles.
_COMPILE_MODE_VALUES = types.MappingProxyType({
    0: COMPILE_MODE_COMPILED,
    1: COMPILE_MODE_COMPILED,
    2: COMPILE_MODE_EAGER,
})

# `TorchOptions.WeightTransfer` values, by number, and the mode each one names.
# WEIGHT_TRANSFER_UNSPECIFIED (0) lets the engine pick.
_WEIGHT_TRANSFER_VALUES = types.MappingProxyType({
    0: "",
    1: WEIGHT_TRANSFER_STRICT_LOAD,
    2: WEIGHT_TRANSFER_TRANSFORM_STATE,
    3: WEIGHT_TRANSFER_SAME_SEED,
})

SEPARATOR_FILE_PREFIX = "xloop_torch_separator_"
# The `torch.compile(name=...)` of the separators, on torch versions that pass
# the name to the backend.
SEPARATOR_COMPILE_PREFIX = "xloop_sep_"
# The prefix of the `torch.compile(name=...)` of the output fingerprint.
FINGERPRINT_COMPILE_PREFIX = "xloop_fp_"

# The private compile cache that the engine gives every torch process. With a
# shared cache, torch_tpu reuses the module name of an earlier compile on a
# cache hit, so a role could run under another role's or another run's name.
CACHE_DIR_ENV = "TORCHINDUCTOR_CACHE_DIR"
# Overrides the capture directory of the profiler when it is set.
PROFILER_DIR_ENV = "TORCH_TPU_PROFILER_OUTPUT_DIR"
# "cpu" selects the CPU runtime in a worker process; see `default_runtime`.
# "cuda" selects `eval_torch_cuda_lib`, which starts the GPU itself.
RUNTIME_ENV = "XLOOP_TORCH_RUNTIME"
_CUDA_RUNTIME = "cuda"

# Environment that the engine records for a torch process, as Python sees it.
_RECORDED_ENV = (
    "TPU_VISIBLE_DEVICE_PATHS",
    "TPU_PROCESS_BOUNDS",
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
    "TPU_PROCESS_PORT",
    "TPU_PREMAPPED_BUFFER_SIZE",
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "WORLD_SIZE",
    "JAX_PLATFORMS",
    "LIBTPU_INIT_ARGS",
    CACHE_DIR_ENV,
    "TORCH_TPU_TIER2_COMPILATION_CACHE",
)

# Environment that torch_tpu sets in the C environment when it starts in
# single-device mode. Python's `os.environ` does not show these changes.
_C_LEVEL_ENV = (
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
    "TPU_HOST_BOUNDS",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_PROCESS_BOUNDS",
    "TPU_CHIPS_PER_PROCESS_BOUNDS",
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "TPU_PREMAPPED_BUFFER_SIZE",
)

# Dtypes that NumPy holds only through ml_dtypes: they leave the device as an
# unsigned integer array of the same width, keyed by the name that both torch
# and ml_dtypes give the dtype, with the width in bits. Only the dtypes that
# this torch has are listed. `float4_e2m1fn_x2` packs two values in a byte
# and has no ml_dtypes type, so it stays a uint8 array of its raw bytes.
_BIT_VIEW_WIDTHS = types.MappingProxyType({
    name: width
    for name, width in (
        ("bfloat16", 16),
        ("float8_e4m3fn", 8),
        ("float8_e5m2", 8),
        ("float8_e4m3fnuz", 8),
        ("float8_e5m2fnuz", 8),
        ("float8_e8m0fnu", 8),
        ("float8_e4m3", 8),
        ("float8_e4m3b11fnuz", 8),
        ("float8_e3m4", 8),
        ("float4_e2m1fn_x2", 8),
    )
    if hasattr(torch, name)
})

# The most bytes of sample outputs that a block holds on the device for a
# later host copy, beyond the outputs that the parent asked to keep. A copy to
# the host inside the capture would add a module to the next window, so the
# outputs past this budget are freed after their fingerprint instead. 1 GiB
# stays well below the HBM of every TPU that torch_tpu supports.
_MAX_HELD_OUTPUT_BYTES = 1 << 30

# The variable that gives the number of slices of a multi-slice run.
NUM_SLICES_ENV = "MEGASCALE_NUM_SLICES"

# `torch.__version__`, e.g. "2.15.0+cpu" or "2.16.0a0".
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)")

_SEPARATOR_SOURCE = '''\
"""Separator ops of one XLoop run. Written by the engine; do not edit."""

import torch

# Set by the engine after the import.
fingerprint = None
SEED = 0


def start(token):
  return token + 1


def after(token):
  return token + 1


def fingerprint_outputs(previous, signs):
  return fingerprint(previous, SEED, signs)
'''

# The separators of a run over several processes. Each one also sums the
# token over every rank, so that no rank starts a sample before every rank has
# finished the separator. On a TPU, the engine compiles them `spmd_safe`, so
# that the sum stays inside the separator module.
_DISTRIBUTED_SEPARATOR_SOURCE = '''\
"""Separator ops of one XLoop run over several processes. Written by the
engine; do not edit."""

import torch

# Set by the engine after the import.
fingerprint = None
barrier = None
SEED = 0


def start(token):
  return barrier(token + 1)


def after(token):
  return barrier(token + 1)


def fingerprint_outputs(previous, signs):
  return fingerprint(previous, SEED, signs)
'''

# ATen op names that draw random numbers. A role whose graph holds one of them
# gives different outputs for the same input, so it cannot be checked yet.
_RANDOM_OP_RE = re.compile(
    r"(^|[._])(rand|randn|randint|randperm|rand_like|randn_like|randint_like"
    r"|bernoulli|bernoulli_|normal|normal_|uniform_|multinomial"
    r"|exponential_|geometric_|cauchy_|log_normal_|poisson)"
    r"($|[._])"
)


class UserError(ValueError):
  """An item that breaks the torch item contract."""

  def __init__(self, message: str):
    """Initializes the error with a message that names the contract."""
    super().__init__(f"USER_ERROR: {message}")


class TimingIntegrityError(RuntimeError):
  """A timed block whose trace cannot be trusted."""

  def __init__(self, message: str):
    """Initializes the error with the reason the timing is not valid."""
    super().__init__(f"FAIL_TIMING: {message}")


# The kinds of host ranges that `Runtime.annotate` opens.
ANNOTATION_ROLE = "role"
ANNOTATION_SEPARATOR = "separator"


def _no_annotation(
    kind: str, name: str
) -> contextlib.AbstractContextManager[None]:
  """Returns a context that marks nothing; see `Runtime.annotate`."""
  del kind, name  # Unused: the trace names the modules itself.
  return contextlib.nullcontext()


@dataclasses.dataclass(frozen=True)
class Runtime:
  """Where and how roles run.

  Attributes:
    device: The torch device that roles run on, e.g. "tpu".
    backend: The `torch.compile` backend, e.g. "tpu".
    profile: Returns a context manager that captures a trace into the given
      directory, in the layout `<dir>/plugins/profile/<run>/<host>.xplane.pb`.
    synchronize: Waits until the given pytree of tensors is computed, and raises
      if their computation failed. Called with None, waits for the device.
    check_environment: Whether to refuse to run without the private compile
      cache and with a profiler directory override; see `check_environment`.
    annotate: `annotate(kind, name)` returns a context manager around every call
      of a role (`ANNOTATION_ROLE`) and of a separator (`ANNOTATION_SEPARATOR`),
      where `name` is the module name prefix that the results report. A runtime
      whose trace does not name the modules, such as a CUDA one, opens a host
      range there and builds the module names of its trace from those ranges.
    range_names: Whether the module names come from `annotate`. Then the role is
      named `role_compile_name` and the separators `separator_compile_name`,
      whatever names the compile backend gives its graphs.
  """

  device: str
  backend: Any
  profile: _Callable[[str], contextlib.AbstractContextManager[Any]]
  synchronize: _Callable[[Any], None]
  check_environment: bool = True
  annotate: _Callable[[str, str], contextlib.AbstractContextManager[Any]] = (
      _no_annotation
  )
  range_names: bool = False


def _tpu_activity() -> Any:
  """Returns the profiler activity that traces the TPU."""
  activity = torch.profiler.ProfilerActivity
  # torch_tpu adds `TPU`; older releases expose the device as PrivateUse1.
  return getattr(activity, "TPU", activity.PrivateUse1)


def _tpu_profile(run_dir: str) -> contextlib.AbstractContextManager[Any]:
  """Returns a torch_tpu profiler capture into `run_dir`, host tracing off."""
  importlib.import_module("torch_tpu")
  # torch_tpu adds `torch.tpu` when it is imported.
  tpu = getattr(torch, "tpu")
  config = tpu.profiler.TpuProfilerConfig(
      run_dir=run_dir, host_tracer_level=0, python_tracer_level=0
  )
  return torch.profiler.profile(
      activities=[torch.profiler.ProfilerActivity.CPU, _tpu_activity()],
      experimental_config=config,
  )


def _tensors(tree: Any) -> list[torch.Tensor]:
  """Returns the tensors in a pytree in `_flatten` order, dataclasses included."""
  return _flatten(tree)[1]


def _tpu_synchronize(tree: Any) -> None:
  """Waits for the device, then for the tensors in `tree`.

  A failed torch_tpu execution, for example out of memory, does not fail
  `torch.accelerator.synchronize()`. It only marks its outputs as failed, and a
  synchronization on those outputs raises.

  Args:
    tree: A pytree of tensors, or None.
  """
  torch.accelerator.synchronize()
  tensors = _tensors(tree)
  if tensors:
    sync = importlib.import_module("torch_tpu._internal.sync")
    sync.synchronize(tensors, wait=True)


def tpu_runtime() -> Runtime:
  """Returns the runtime of a torch_tpu worker process."""
  importlib.import_module("torch_tpu")
  return Runtime(
      device="tpu",
      backend="tpu",
      profile=_tpu_profile,
      synchronize=_tpu_synchronize,
  )


def cpu_runtime(
    profile: _Callable[[str], contextlib.AbstractContextManager[Any]],
) -> Runtime:
  """Returns a runtime that runs roles on the CPU, for tests and dry runs.

  Args:
    profile: Writes a trace for a block, e.g. a synthetic one.

  Returns:
    A runtime with the "eager" compile backend and no device to wait for.
  """
  return Runtime(
      device="cpu",
      backend="eager",
      profile=profile,
      synchronize=lambda tree: None,
      check_environment=False,
  )


@contextlib.contextmanager
def _empty_trace(run_dir: str) -> _Iterator[None]:
  """Writes an empty trace file in the profiler layout, after the block.

  The trace holds no device plane, so the timing of a CPU run fails closed.

  Args:
    run_dir: The capture directory.

  Yields:
    Nothing.
  """
  yield
  stamp_dir = os.path.join(run_dir, "plugins", "profile", "cpu")
  os.makedirs(stamp_dir, exist_ok=True)
  pathlib.Path(stamp_dir, "cpu.xplane.pb").write_bytes(b"")


def default_runtime() -> Runtime:
  """Returns the runtime of a worker process.

  `XLOOP_TORCH_RUNTIME=cpu` in the engine's environment selects the CPU
  runtime, for tests and dry runs: roles run with the "eager" backend and
  their traces are empty, so no time is reported. Otherwise torch_tpu.

  Returns:
    The runtime.
  """
  if os.environ.get(RUNTIME_ENV, "") == "cpu":
    return cpu_runtime(_empty_trace)
  return tpu_runtime()


def check_environment(
    environ: _Mapping[str, str] | None = None,
) -> None:
  """Checks the environment that the engine must set for a torch process.

  Args:
    environ: The environment to check. Defaults to `os.environ`.

  Raises:
    EnvironmentError: If there is no private compile cache, or if the profiler
      output directory is overridden.
  """
  environ = os.environ if environ is None else environ
  cache_dir = environ.get(CACHE_DIR_ENV, "")
  if not cache_dir or not os.path.isabs(cache_dir):
    raise EnvironmentError(
        f"{CACHE_DIR_ENV} must name a private absolute directory for this run"
        f" and role, got {cache_dir!r}: with a shared cache, torch_tpu reuses"
        " the module names of earlier compiles"
    )
  if os.path.basename(os.path.normpath(cache_dir)).startswith("torchinductor_"):
    raise EnvironmentError(
        f"{CACHE_DIR_ENV}={cache_dir!r} looks like the shared default cache"
    )
  if environ.get(PROFILER_DIR_ENV):
    raise EnvironmentError(
        f"{PROFILER_DIR_ENV} is set; it would move the trace of every block"
    )


def _c_getenv(name: str) -> str | None:
  """Returns a variable of the process's C environment, or None if unset."""
  try:
    libc = ctypes.CDLL(None)
    getenv = libc.getenv
  except (OSError, AttributeError):
    return None
  getenv.restype = ctypes.c_char_p
  getenv.argtypes = (ctypes.c_char_p,)
  value = getenv(name.encode())
  return None if value is None else value.decode(errors="replace")


def effective_environment() -> dict[str, dict[str, str]]:
  """Returns the engine-relevant environment, as Python and as C see it.

  torch_tpu rewrites the chip selection variables in the C environment when
  the device starts, so the C view shows what libtpu really got.

  Returns:
    `{"python": {...}, "c": {...}}`, each with only the variables that are set.
  """
  python_view = {
      name: os.environ[name] for name in _RECORDED_ENV if name in os.environ
  }
  c_view = {}
  for name in _C_LEVEL_ENV:
    value = _c_getenv(name)
    if value is not None:
      c_view[name] = value
  return {"python": python_view, "c": c_view}


def initialize_device(runtime: Runtime) -> None:
  """Starts the torch device before anything can start a JAX client.

  When JAX starts the TPU client first, torch_tpu gets a different premapped
  buffer size, so the measurement would depend on what the item imports first.
  Call this before the role code is imported.

  Args:
    runtime: The runtime of this process.
  """
  token = torch.zeros((), device=runtime.device)
  runtime.synchronize(token)


def _torch_version() -> tuple[int, int]:
  """Returns the major and minor version of torch, or (0, 0) if unknown."""
  match = _VERSION_RE.match(torch.__version__)
  if match is None:
    return 0, 0
  return int(match.group(1)), int(match.group(2))


def compile_accepts_name() -> bool:
  """Whether `torch.compile(name=...)` reaches the backend (torch >= 2.15)."""
  if _torch_version() < (2, 15):
    return False
  return "name" in inspect.signature(torch.compile).parameters


def _sanitize_module_name(name: str) -> str:
  """Returns `name` as torch_tpu writes it in a module name."""
  return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def separator_module_prefix(
    path: str, lineno: int | None = None, compile_name: str = ""
) -> str:
  """Returns the module name prefix of a separator compiled from `path`.

  torch_tpu names a compiled module `<base>_split<k>_fwd`. With a compile name,
  the base is that name. Without one, it is `<file stem>_L<line>`, where the
  line is that of the first op in the graph. Newer torch_tpu releases name it
  `tt_jit_<file stem>_L<line>C<column>_<op>` instead. The prefix keeps the
  older form: `trace_timing_lib.module_matches_prefix` matches both forms.

  Args:
    path: The separator file.
    lineno: The line of the first op, if known. Without it, the prefix ends at
      `_L`, which still names only this file's separators: the stem holds the
      run's nonce.
    compile_name: The `torch.compile(name=...)` that the backend received.

  Returns:
    The prefix that every module of this separator starts with.
  """
  if compile_name:
    return f"{_sanitize_module_name(compile_name)}_split"
  stem = _sanitize_module_name(pathlib.Path(path).stem)
  if lineno is None:
    return f"{stem}_L"
  return f"{stem}_L{lineno}_split"


def role_module_prefix(role: str, nonce: str, source_file: str) -> str:
  """Returns the module name prefix of a compiled role.

  Args:
    role: The role, e.g. "reference".
    nonce: The run's nonce.
    source_file: The file that defines the role's first op, or "".

  Returns:
    `xloop_<role>_<nonce>_split` when the compile name reaches the backend;
    otherwise `<file stem>_L`, or "" if the file is unknown. The trace reader
    also matches `<file stem>_L` against `tt_jit_<file stem>_L<line>C...`
    (`trace_timing_lib.module_matches_prefix`).
  """
  if compile_accepts_name():
    return f"{_sanitize_module_name(role_compile_name(role, nonce))}_split"
  if not source_file:
    return ""
  return f"{_sanitize_module_name(pathlib.Path(source_file).stem)}_L"


def role_compile_name(role: str, nonce: str) -> str:
  """Returns the `torch.compile(name=...)` of a role."""
  return f"xloop_{role}_{nonce}"


def separator_compile_name(nonce: str) -> str:
  """Returns the `torch.compile(name=...)` of the separators."""
  return f"{SEPARATOR_COMPILE_PREFIX}{nonce}"


def fingerprint_compile_name(nonce: str) -> str:
  """Returns the `torch.compile(name=...)` of the output fingerprint."""
  return f"{FINGERPRINT_COMPILE_PREFIX}{nonce}"


def fingerprint_module_prefix(func: _Callable[..., Any], nonce: str) -> str:
  """Returns the module name prefix of the compiled output fingerprint.

  The fingerprint runs as a compiled function of its own, right before the
  separator after each sample, so that the separator module holds only the
  separator's op and torch_tpu names it after the separator file (with the
  nonce). A newer torch_tpu names a module after the first op of its graph,
  and a separator that also computed the fingerprint was named after
  `fingerprint_lib` instead. The trace reader lists the fingerprint module
  with the engine modules, and does not count it in the sample's time.

  Args:
    func: The fingerprint function: `fingerprint_lib.torch_fingerprint`, or the
      simple fingerprint of this module.
    nonce: The run's nonce.

  Returns:
    `xloop_fp_<nonce>_split` when the compile name reaches the backend;
    otherwise `<file stem of func>_L`, or "" if the file is unknown.
  """
  if compile_accepts_name():
    return f"{_sanitize_module_name(fingerprint_compile_name(nonce))}_split"
  try:
    source = inspect.getsourcefile(func) or ""
  except TypeError:
    source = ""
  if not source:
    return ""
  return f"{_sanitize_module_name(pathlib.Path(source).stem)}_L"


def separator_file_name(nonce: str) -> str:
  """Returns the file name of the separators of a run."""
  if not re.fullmatch(r"[A-Za-z0-9_]+", nonce):
    raise ValueError(f"nonce {nonce!r} must be letters, digits and _ only")
  return f"{SEPARATOR_FILE_PREFIX}{nonce}.py"


def write_separator_module(
    directory: str, nonce: str, distributed: bool = False
) -> str:
  """Writes the separator file of a run into `directory`.

  Args:
    directory: Where to write it, for example the process's work directory.
    nonce: The run's nonce. It goes into the file name, and so into the name of
      every separator module, so a role cannot guess it.
    distributed: Whether the run has several processes. Then each separator also
      sums the token over every rank (see `_DISTRIBUTED_SEPARATOR_SOURCE`).

  Returns:
    The path of the file.

  Raises:
    FileExistsError: If something is already at the path, a symbolic link
      included. The file is always new and readable by this user only.
  """
  os.makedirs(directory, exist_ok=True)
  path = os.path.join(directory, separator_file_name(nonce))
  fd = os.open(
      path,
      os.O_WRONLY
      | os.O_CREAT
      | os.O_EXCL
      | getattr(os, "O_NOFOLLOW", 0)
      | getattr(os, "O_CLOEXEC", 0),
      0o600,
  )
  with os.fdopen(fd, "w") as f:
    f.write(_DISTRIBUTED_SEPARATOR_SOURCE if distributed else _SEPARATOR_SOURCE)
  return path


def world_size() -> int:
  """Returns the number of processes of the run: `WORLD_SIZE`, at least 1."""
  return _world_size()


def initialize_distributed(runtime: Runtime) -> bool:
  """Joins the `torch.distributed` job of the run, if it has several processes.

  The engine starts one process per device and sets `WORLD_SIZE`, `RANK`,
  `MASTER_ADDR` and `MASTER_PORT`, and on a TPU also the topology and the
  slice-builder addresses. Call this before the device starts.

  Args:
    runtime: The runtime of this process. On a TPU the backend is torch_tpu's
      `tpu_dist`; on the CPU it is `gloo`.

  Returns:
    Whether this process is one of several.
  """
  if _world_size() <= 1:
    return False
  distributed = torch.distributed
  if not distributed.is_initialized():
    backend = "gloo" if runtime.device == "cpu" else "tpu_dist"
    distributed.init_process_group(backend=backend)
  return True


def _on_any_rank(flag: bool, device: str) -> bool:
  """Returns whether `flag` is true on any rank of the run.

  Every rank must call this at the same point. Without several ranks it
  returns `flag`.

  Args:
    flag: This rank's value.
    device: The device of this process, for the collective.

  Returns:
    True if any rank passed True.
  """
  distributed = torch.distributed
  if (
      _world_size() <= 1
      or not distributed.is_available()
      or not distributed.is_initialized()
  ):
    return flag
  votes = torch.tensor([1.0 if flag else 0.0], device=device)
  distributed.all_reduce(votes)
  return float(votes.cpu()[0]) > 0.0


def _barrier(token: torch.Tensor) -> torch.Tensor:
  """Returns the mean of `token` over every rank, which reads every rank.

  Every rank holds the same token, so the mean is the token itself, and its
  value never grows. The result depends on the sum, so the collective is
  never removed as unused.

  Args:
    token: The separator token of this rank.

  Returns:
    A new token.
  """
  total = token.clone()
  torch.distributed.all_reduce(total)
  return total / torch.distributed.get_world_size()


def _stub_torch_fingerprint(
    outputs: Any, seed: int, signs: Any = None
) -> dict[str, torch.Tensor]:
  """Returns a simple fingerprint, used only without `fingerprint_lib`.

  Args:
    outputs: A pytree of tensors.
    seed: Unused; kept for the signature of `fingerprint_lib`.
    signs: Unused; kept for the signature of `fingerprint_lib`.

  Returns:
    `{"float": float32 sum and absolute sum of each floating leaf,
    "int": int32 sum of each other leaf}`, the keys of `fingerprint_lib`.
  """
  del seed, signs
  leaves = [
      leaf
      for leaf in pytree.tree_leaves(outputs)
      if isinstance(leaf, torch.Tensor)
  ]
  device = leaves[0].device if leaves else torch.device("cpu")
  floats = [torch.zeros((0,), dtype=torch.float32, device=device)]
  ints = [torch.zeros((0,), dtype=torch.int32, device=device)]
  for leaf in leaves:
    if leaf.dtype.is_floating_point:
      values = leaf.float()
      floats.append(torch.stack([values.sum(), values.abs().sum()]))
    else:
      ints.append(leaf.to(torch.int64).sum().to(torch.int32).reshape(1))
  return {"float": torch.cat(floats), "int": torch.cat(ints)}


def _fingerprint_lib() -> Any:
  """Returns the `fingerprint_lib` module, or None if it is not installed."""
  name = f"{__package__}.fingerprint_lib" if __package__ else "fingerprint_lib"
  try:
    return importlib.import_module(name)
  except ImportError:
    return None


def _traceable_fingerprint(
    fingerprints: Any,
) -> tuple[_Callable[..., Any], str]:
  """Returns the fingerprint function to compile into the separator.

  Args:
    fingerprints: The `fingerprint_lib` module, or None.

  Returns:
    The function, called as `f(outputs, seed, signs)`, and a note that is
    empty when the library function is used.
  """
  if fingerprints is None:
    return _stub_torch_fingerprint, "fingerprint_lib is not installed"
  return fingerprints.torch_fingerprint, ""


def _fingerprint_to_host(fingerprint: Any) -> dict[str, list[Any]]:
  """Copies a device fingerprint to the host, as lists per key."""
  host = {
      key: tensor_to_host(value) for key, value in dict(fingerprint).items()
  }
  module = _fingerprint_lib()
  if module is not None:
    host = dict(module.to_host(host))
  return {key: np.asarray(value).tolist() for key, value in host.items()}


class _CompileCounter:
  """Counts the compiles of this process.

  Attributes:
    graphs: Graphs that Dynamo handed to the backend.
    executables: Executables that torch_tpu reported through its debug callback.
      This also counts the compiles that torch_tpu starts on its own, for
      example for a new on-device input layout.
    executables_per_graph: The executable count of each torch_tpu compile.
    random_ops: Names of the random ops found in the compiled graphs.
  """

  def __init__(self):
    """Initializes the counts to zero."""
    self.graphs = 0
    self.executables = 0
    self.executables_per_graph: list[int] = []
    self.random_ops: list[str] = []

  def on_debug(self, debug: Any) -> None:
    """Receives a torch_tpu `TpuCompileDebug` record after a compile."""
    count = len(getattr(debug, "compiled_executables", ()) or ())
    self.executables += max(count, 1)
    self.executables_per_graph.append(count)

  def on_graph(self, graph_module: torch.fx.GraphModule) -> None:
    """Counts a graph that Dynamo compiles, and records its random ops."""
    self.graphs += 1
    self.random_ops.extend(random_ops_in_graph(graph_module))

  def total(self) -> int:
    """Returns every compile so far, eager-op cache misses included."""
    return self.graphs + self.executables + _eager_cache_misses()


def _target_name(target: Any) -> str:
  """Returns the name of an FX node target, e.g. "randn" or "aten.randn"."""
  if isinstance(target, str):
    return target
  name = getattr(target, "__name__", "")
  return name if name else str(target)


def random_ops_in_graph(graph_module: torch.fx.GraphModule) -> list[str]:
  """Returns the names of the random ops in a Dynamo graph.

  Dropout is not listed: in eval mode it is the identity, and in train mode
  the determinism check finds it.

  Args:
    graph_module: The graph that Dynamo gives the backend.

  Returns:
    One name per random op node, in graph order.
  """
  found = []
  for node in graph_module.graph.nodes:
    if node.op not in ("call_function", "call_method"):
      continue
    name = _target_name(node.target)
    if _RANDOM_OP_RE.search(name):
      found.append(name)
  return found


def _eager_cache_misses() -> int:
  """Returns torch_tpu's count of eager executable cache misses, or 0."""
  tpu = getattr(torch, "tpu", None)
  get_misses = getattr(tpu, "_get_cache_misses", None)
  if get_misses is None:
    return 0
  try:
    return int(get_misses())
  except (RuntimeError, TypeError, ValueError):
    return 0


def _counting_backend(backend: Any, counter: _CompileCounter) -> Any:
  """Wraps a `torch.compile` backend so that each graph compile is counted."""
  inner = (
      torch._dynamo.lookup_backend(backend)  # pylint: disable=protected-access
      if isinstance(backend, str)
      else backend
  )

  def compile_graph(
      graph_module: torch.fx.GraphModule,
      example_inputs: list[torch.Tensor],
      **kwargs: Any,
  ) -> Any:
    counter.on_graph(graph_module)
    return inner(graph_module, example_inputs, **kwargs)

  return compile_graph


def compile_function(
    func: _Callable[..., Any],
    runtime: Runtime,
    counter: _CompileCounter,
    name: str,
    *,
    fullgraph: bool = True,
) -> _Callable[..., Any]:
  """Compiles `func` the way the engine compiles every torch function.

  Args:
    func: The function to compile.
    runtime: The runtime of this process.
    counter: Counts the compiles.
    name: The compile name. Passed only when the backend receives it.
    fullgraph: Whether the function must compile to one graph.

  Returns:
    The compiled function.
  """
  kwargs: dict[str, Any] = {}
  if runtime.backend == "tpu":
    kwargs["options"] = {
        "async_compile": False,
        "debug_callback": counter.on_debug,
    }
  if compile_accepts_name():
    kwargs["name"] = name
  return torch.compile(
      func,
      backend=_counting_backend(runtime.backend, counter),
      fullgraph=fullgraph,
      dynamic=False,
      **kwargs,
  )


def _map_tensors(func: _Callable[[torch.Tensor], Any], tree: Any) -> Any:
  """Returns `tree` with `func` applied to every tensor.

  Walks what `_flatten` walks: torch pytrees and dataclass fields, also in
  dataclasses that are not registered as pytree nodes. A dataclass is rebuilt
  with `dataclasses.replace`, so a field without `init` keeps its value.

  Args:
    func: Maps one tensor.
    tree: A pytree.

  Returns:
    The mapped pytree.
  """

  def leaf(node: Any) -> Any:
    if isinstance(node, torch.Tensor):
      return func(node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
      changes = {
          field.name: _map_tensors(func, getattr(node, field.name))
          for field in dataclasses.fields(node)
          if field.init
      }
      return dataclasses.replace(node, **changes)
    return node

  return pytree.tree_map(leaf, tree)


def _contiguous(tree: Any) -> Any:
  """Returns `tree` with every tensor contiguous."""
  return _map_tensors(lambda t: t.contiguous(), tree)


def _with_contiguous_outputs(
    func: _Callable[..., Any], config_kwargs: _Mapping[str, Any]
) -> _Callable[..., Any]:
  """Returns `func` with contiguous outputs, made inside the compiled graph."""

  def run(*args: Any, **kwargs: Any) -> Any:
    return _contiguous(func(*args, **kwargs, **config_kwargs))

  return run


class _Separator:
  """The compiled separators of one run.

  Attributes:
    path: The engine-written file that defines them.
    module_prefix: The prefix of every separator module name.
    fingerprint_module: The prefix of the module name of the compiled output
      fingerprint, or "" when the trace names modules by ranges or when the
      source file of the fingerprint function is unknown.
    fingerprint_note: Why the separator uses the simple fingerprint instead of
      `fingerprint_lib`, or "" if it does not.
  """

  def __init__(
      self,
      path: str,
      nonce: str,
      fingerprint_seed: int,
      runtime: Runtime,
      counter: _CompileCounter,
  ):
    """Loads and compiles the separators of `path`.

    Args:
      path: Written by `write_separator_module`.
      nonce: The run's nonce.
      fingerprint_seed: The seed of the output fingerprints.
      runtime: The runtime of this process.
      counter: Counts the compiles.

    Raises:
      ImportError: If the separator file cannot be loaded.
    """
    self.path = path
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    if spec is None or spec.loader is None:
      raise ImportError(f"cannot load the separators from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fingerprints = _fingerprint_lib()
    fingerprint, self.fingerprint_note = _traceable_fingerprint(fingerprints)
    if self.fingerprint_note:
      fingerprints = None
    # The separator file reads these globals when it runs.
    setattr(module, "fingerprint", fingerprint)
    setattr(module, "SEED", int(fingerprint_seed))
    distributed = hasattr(module, "barrier")
    if distributed:
      setattr(module, "barrier", _barrier)
    self._fingerprints = fingerprints
    self._seed = int(fingerprint_seed)
    self._device = runtime.device
    self._annotate = runtime.annotate
    self._signs: dict[int, Any] = {}
    name = separator_compile_name(nonce)
    start, after = module.start, module.after
    if distributed and runtime.backend == "tpu":
      # Keeps the all-reduce inside the separator module instead of a module
      # of its own, so that the window boundary stays one module.
      spmd_safe = getattr(torch, "tpu").distributed.spmd_safe
      start, after = spmd_safe(start), spmd_safe(after)
    self._start = compile_function(start, runtime, counter, name)
    self._after = compile_function(after, runtime, counter, name)
    # The fingerprint is a compiled function of its own: in one graph with
    # the separator's op, a newer torch_tpu names the module after the
    # fingerprint's first op, and the module loses the nonce.
    self._fingerprint = compile_function(
        module.fingerprint_outputs,
        runtime,
        counter,
        fingerprint_compile_name(nonce),
    )
    if runtime.range_names:
      self.module_prefix = name
      # The fingerprint runs inside the separator's range.
      self.fingerprint_module = ""
    else:
      self.module_prefix = separator_module_prefix(
          path, compile_name=name if compile_accepts_name() else ""
      )
      self.fingerprint_module = fingerprint_module_prefix(fingerprint, nonce)

  def start(self, token: torch.Tensor) -> torch.Tensor:
    """Runs the separator before the first sample of a block."""
    with self._annotate(ANNOTATION_SEPARATOR, self.module_prefix):
      return self._start(token)

  def _signs_for(self, leaves: _Sequence[torch.Tensor]) -> Any:
    """Returns the fingerprint signs for `leaves`, made outside the graph."""
    num_leaves = len(leaves)
    if self._fingerprints is None:
      return None
    if num_leaves not in self._signs:
      self._signs[num_leaves] = self._fingerprints.torch_signs(
          self._seed, num_leaves, self._device
      )
    return self._signs[num_leaves]

  def after(
      self, token: torch.Tensor, outputs: Any
  ) -> tuple[Any, torch.Tensor]:
    """Runs the separator after a sample; returns the fingerprint and token.

    The separator gets the output tensors as a flat list, in `_flatten` order,
    so the fingerprint, `leaf_meta` and the host copies agree on the order of
    the leaves for every output structure.

    Args:
      token: The separator token.
      outputs: The output pytree of the sample.

    Returns:
      The device fingerprint, and the output of the closing separator. A failed
      torch_tpu execution only marks its outputs as failed (see
      `_tpu_synchronize`), so the caller synchronizes on both: a failed
      separator or barrier then raises.
    """
    leaves = _tensors(outputs)
    signs = self._signs_for(leaves)
    with self._annotate(ANNOTATION_SEPARATOR, self.module_prefix):
      # The fingerprint runs in the sample's window, before the separator
      # that closes it; the trace reader does not count it.
      fingerprint = self._fingerprint(leaves, signs)
      closing = self._after(token)
    return fingerprint, closing


@dataclasses.dataclass(frozen=True)
class TorchRole:
  """A role, ready to run: a module or function, with how it is run.

  Attributes:
    func: The module or function that runs one sample.
    compile_mode: One of `COMPILE_MODES`.
    weight_transfer: How the role got its weights; see `WEIGHT_TRANSFER_MODES`.
      Empty when the role has no weights to transfer.
    notes: What the harness changed or could not do, one sentence each.
    source_file: The file that defines the role, for the module name prefix.
    fullgraph: Whether the role must compile to one graph.
  """

  func: _Callable[..., Any]
  compile_mode: str = COMPILE_MODE_COMPILED
  weight_transfer: str = ""
  notes: tuple[str, ...] = ()
  source_file: str = ""
  fullgraph: bool = True

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    """Runs the role on one sample."""
    return self.func(*args, **kwargs)


def seed_everything(seed: int) -> None:
  """Seeds torch, NumPy and `random`, for items that draw inputs from them."""
  torch.manual_seed(seed)
  np.random.seed(seed % 2**32)
  random.seed(seed)


def _seeded_get_inputs(
    get_inputs: _Callable[[], _Sequence[Any]], seed: int
) -> _SampleInputs:
  """Calls an item's `get_inputs()` with every generator seeded.

  For items that define `get_inputs()` and `get_init_inputs()` instead of
  `get_input_generator()`.

  Args:
    get_inputs: The item's `get_inputs()`, which returns the positional inputs.
    seed: Seed for the torch, NumPy and Python generators.

  Returns:
    `(args, kwargs)`, with no keyword inputs.
  """
  seed_everything(seed)
  return list(get_inputs()), {}


def input_generator_from_module(module: types.ModuleType) -> InputGenerator:
  """Returns the input generator of an input-generation module.

  Args:
    module: Defines `get_input_generator()`, which returns `generate(seed) ->
      (args, kwargs)`, or `get_inputs()` (with `get_init_inputs()`).

  Returns:
    `generate(seed) -> (args, kwargs)`.

  Raises:
    UserError: If the module defines neither.
  """
  factory = getattr(module, "get_input_generator", None)
  if callable(factory):
    return factory()
  get_inputs = getattr(module, "get_inputs", None)
  if callable(get_inputs):
    return functools.partial(_seeded_get_inputs, get_inputs)
  raise UserError(
      f"{module.__name__} must define get_input_generator() or get_inputs()"
  )


def init_inputs_from_module(module: types.ModuleType) -> list[Any]:
  """Returns the constructor arguments that `get_init_inputs()` gives, or []."""
  get_init_inputs = getattr(module, "get_init_inputs", None)
  if not callable(get_init_inputs):
    return []
  return list(get_init_inputs())


def _init_args(
    get_init_inputs: _Callable[[], _Sequence[Any]] | _Sequence[Any] | None,
    seed: int = WEIGHT_SEED,
) -> list[Any]:
  """Returns new constructor arguments for one model.

  Each model gets arguments of its own, so a constructor that changes them in
  place cannot change the arguments of another model.

  Args:
    get_init_inputs: A factory, called with every generator seeded, or the
      arguments themselves, which are deep-copied.
    seed: Seeds the random generators before the factory runs, so the models of
      every role and process get the same arguments.

  Returns:
    The constructor arguments.
  """
  if get_init_inputs is None:
    return []
  if callable(get_init_inputs):
    seed_everything(seed)
    return list(get_init_inputs())
  return copy.deepcopy(list(get_init_inputs))


def build_model(
    model_identifier: Any, init_args: _Sequence[Any], seed: int = WEIGHT_SEED
) -> Any:
  """Builds what `get_model_identifier()` names, with seeded weights.

  Args:
    model_identifier: A `torch.nn.Module` class, a module instance or a plain
      callable.
    init_args: Constructor arguments for a class.
    seed: Seeds the random generators before a class is built.

  Returns:
    A module instance, or the callable itself.
  """
  if inspect.isclass(model_identifier):
    seed_everything(seed)
    return model_identifier(*init_args)
  return model_identifier


def reset_parameters(
    model: torch.nn.Module | _Callable[..., Any], seed: int
) -> int:
  """Resets the parameters of every submodule under one seed.

  Seeds every generator with `seed`, then calls `reset_parameters()` on each
  submodule that defines it, in `modules()` order. Two modules with the same
  structure then hold the same weights, whatever their constructors drew.

  Args:
    model: A module, or a plain callable, which is left as it is.
    seed: The weight seed, `TorchOptions.weight_seed`.

  Returns:
    The number of submodules that were reset.
  """
  if not isinstance(model, torch.nn.Module):
    return 0
  seed_everything(seed)
  count = 0
  with torch.no_grad():
    for module in model.modules():
      reset = getattr(module, "reset_parameters", None)
      if callable(reset):
        reset()
        count += 1
  return count


def _source_file(func: Any) -> str:
  """Returns the file that defines a module's forward or a function, or ""."""
  target = func
  if isinstance(func, torch.nn.Module):
    target = type(func).forward
  elif not inspect.isroutine(func):
    target = type(func).__call__
  try:
    return inspect.getsourcefile(target) or ""
  except TypeError:
    return ""


def _transform_state_of(
    model_identifier: Any, role_module: types.ModuleType | None = None
) -> Any:
  """Returns the candidate's `transform_state`, or None.

  Args:
    model_identifier: What the candidate's `get_model_identifier()` returns.
    role_module: The module that defines the candidate's
      `get_model_identifier()`. Looked at first, because the identifier can be
      imported from another module.

  Returns:
    `transform_state` of `role_module`, else of the module that defines the
    identifier, with `functools.partial` objects and instances unwrapped.
  """
  found = getattr(role_module, "transform_state", None)
  if callable(found):
    return found
  target = model_identifier
  for _ in range(_MAX_UNWRAP_DEPTH):
    if not isinstance(target, functools.partial):
      break
    target = target.func
  if not (inspect.isclass(target) or inspect.isroutine(target)):
    target = type(target)
  found = getattr(inspect.getmodule(target), "transform_state", None)
  return found if callable(found) else None


def _extra_tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  """Returns the tensors of a module that `state_dict()` leaves out.

  Args:
    module: A module.

  Returns:
    Non-persistent buffers and plain tensor attributes, by dotted name.
  """
  persistent = set(module.state_dict(keep_vars=True))
  extras = {
      name: buffer
      for name, buffer in module.named_buffers()
      if name not in persistent
  }
  for prefix, submodule in module.named_modules():
    for name, value in vars(submodule).items():
      if isinstance(value, torch.Tensor):
        extras[f"{prefix}.{name}" if prefix else name] = value
  return extras


def _module_tensors(func: Any) -> list[tuple[str, torch.Tensor]]:
  """Returns every tensor that a module holds: weights, buffers, attributes."""
  if not isinstance(func, torch.nn.Module):
    return []
  found = dict(func.state_dict(keep_vars=True))
  found.update(_extra_tensors(func))
  return sorted(found.items())


def _copy_extra_tensors(
    candidate: torch.nn.Module, reference: torch.nn.Module
) -> list[str]:
  """Gives the candidate the reference's extra tensors of the same name.

  Args:
    candidate: Receives the values.
    reference: Gives the values.

  Returns:
    The candidate's extra tensors that the reference has no tensor of the same
    name, shape and dtype for. They keep their own values.
  """
  sources = _extra_tensors(reference)
  unmatched = []
  with torch.no_grad():
    for name, tensor in sorted(_extra_tensors(candidate).items()):
      source = sources.get(name)
      if (
          source is None
          or source.shape != tensor.shape
          or source.dtype != tensor.dtype
      ):
        unmatched.append(name)
        continue
      tensor.copy_(source)
  return unmatched


def transfer_weights(
    candidate: torch.nn.Module,
    reference_state: _Mapping[str, Any],
    mode: str = "",
    transform_state: _Callable[..., Any] | None = None,
) -> tuple[str, tuple[str, ...]]:
  """Gives a candidate the reference weights.

  Args:
    candidate: The candidate module, built under the weight seed.
    reference_state: The reference `state_dict`.
    mode: One of `WEIGHT_TRANSFER_MODES`.
    transform_state: Maps the reference state to the candidate state, for
      candidates with fused or re-laid-out weights.

  Returns:
    The mode used and notes, one sentence each.

  Raises:
    UserError: If the requested mode cannot be applied.
  """
  if mode not in WEIGHT_TRANSFER_MODES:
    raise UserError(
        f"weight_transfer {mode!r} is not one of {WEIGHT_TRANSFER_MODES}"
    )
  if mode == WEIGHT_TRANSFER_SAME_SEED:
    return mode, (
        (
            "the candidate is built under the weight seed, as the"
            " reference; no weights are copied"
        ),
    )
  if mode == WEIGHT_TRANSFER_TRANSFORM_STATE or (
      not mode and transform_state is not None
  ):
    if transform_state is None:
      raise UserError(
          "weight_transfer is transform_state, but the candidate defines no"
          " transform_state(reference_state_dict)"
      )
    try:
      candidate.load_state_dict(transform_state(dict(reference_state)))
    except RuntimeError as e:
      raise UserError(
          f"the state from transform_state does not load strictly: {e}"
      ) from e
    return WEIGHT_TRANSFER_TRANSFORM_STATE, ()
  # `load_state_dict` copies the tensors that match before it raises for the
  # others, so a mismatch is found first: the same-seed fallback must keep
  # the candidate's own weights, not part of the reference's.
  mismatch = _state_mismatch(candidate, reference_state)
  if mismatch:
    if mode == WEIGHT_TRANSFER_STRICT_LOAD:
      raise UserError(
          "the reference state does not load strictly into the candidate:"
          f" {mismatch}"
      )
    return WEIGHT_TRANSFER_SAME_SEED, (
        (
            "the reference state does not load strictly into the candidate, so"
            " both are built under the weight seed"
        ),
    )
  try:
    candidate.load_state_dict(dict(reference_state))
  except RuntimeError as e:
    raise UserError(
        "the reference state does not load strictly into the candidate, which"
        f" may now hold part of it: {e}"
    ) from e
  return WEIGHT_TRANSFER_STRICT_LOAD, ()


def _state_mismatch(
    candidate: torch.nn.Module, state: _Mapping[str, Any]
) -> str:
  """Says why `state` does not load strictly into `candidate`, or "".

  Args:
    candidate: The module.
    state: A state dict.

  Returns:
    The missing and unexpected keys and the keys of other shapes, or "" when
    the keys and shapes match.
  """
  expected = candidate.state_dict(keep_vars=True)
  problems = []
  missing = sorted(set(expected) - set(state))
  if missing:
    problems.append(f"missing keys {missing}")
  unexpected = sorted(set(state) - set(expected))
  if unexpected:
    problems.append(f"unexpected keys {unexpected}")
  reshaped = sorted(
      name
      for name in set(expected) & set(state)
      if tuple(getattr(state[name], "shape", ())) != tuple(expected[name].shape)
  )
  if reshaped:
    problems.append(f"other shapes for {reshaped}")
  return ", ".join(problems)


def _freeze(model: Any) -> None:
  """Turns off gradients and training behavior of a module."""
  if isinstance(model, torch.nn.Module):
    model.eval()
    model.requires_grad_(False)


def benchmark_func_for_model(
    model_identifier: Any,
    input_generator: InputGenerator | None = None,
    get_init_inputs: (
        _Callable[[], _Sequence[Any]] | _Sequence[Any] | None
    ) = None,
    *,
    reference_model_identifier: Any = None,
    reference_state: _Mapping[str, Any] | None = None,
    transform_state: _Callable[..., Any] | None = None,
    torch_options: Any = None,
    seed: int = WEIGHT_SEED,
    role_module: types.ModuleType | None = None,
) -> TorchRole:
  """Turns a model identifier into a role that can be benchmarked.

  A `torch.nn.Module` class is built as `Model(*get_init_inputs())` under the
  weight seed. A candidate gets the reference weights: from `reference_state`,
  or from a reference built from `reference_model_identifier` under the same
  seed. `torch_options.weight_transfer` picks how; see `transfer_weights`.

  Args:
    model_identifier: What the role's `get_model_identifier()` returns.
    input_generator: Unused; accepted for parity with `eval_jax_lib`.
    get_init_inputs: The `get_init_inputs` factory, or the arguments it
      returned.
    reference_model_identifier: The reference's identifier, for a candidate
      built in a process of its own. None for the reference itself.
    reference_state: The reference `state_dict`, if the caller has it.
    transform_state: The candidate's `transform_state`. Defaults to the one that
      `role_module` defines, else to the one defined next to `model_identifier`,
      if any.
    torch_options: An `XLoopItem.torch_options` message, or None.
    seed: The weight seed. It also seeds `get_init_inputs`, which runs once for
      each model that is built.
    role_module: The module that defines the role's `get_model_identifier()`.

  Returns:
    The role. It runs on the CPU until `run_role_block` moves it.

  Raises:
    UserError: If the options are invalid or the weights cannot be given as
      requested.
  """
  del input_generator  # Accepted for parity with eval_jax_lib.
  check_torch_tpu_version(_option(torch_options, "min_torch_tpu_version"))
  compile_mode = _option_value(
      torch_options, "compile_mode", _COMPILE_MODE_VALUES, COMPILE_MODE_COMPILED
  )
  if compile_mode not in COMPILE_MODES:
    raise UserError(
        f"compile_mode {compile_mode!r} is not one of {COMPILE_MODES}"
    )
  weight_mode = _option_value(
      torch_options, "weight_transfer", _WEIGHT_TRANSFER_VALUES, ""
  )
  fullgraph = _option(torch_options, "fullgraph")
  raw_weight_seed = _option(torch_options, "weight_seed")
  weight_seed = None if raw_weight_seed is None else int(raw_weight_seed)
  init_args = _init_args(get_init_inputs, seed)
  model = build_model(model_identifier, init_args, seed)
  notes: list[str] = []
  if weight_seed is not None:
    reset = reset_parameters(model, weight_seed)
    notes.append(
        f"{reset} submodules reset their parameters under weight seed"
        f" {weight_seed}"
    )
  used_mode = ""
  if isinstance(model, torch.nn.Module) and (
      reference_state is not None or reference_model_identifier is not None
  ):
    reference = None
    if reference_state is None:
      reference = build_model(
          reference_model_identifier, _init_args(get_init_inputs, seed), seed
      )
      if not isinstance(reference, torch.nn.Module):
        raise UserError("the reference has no weights to give the candidate")
      if weight_seed is not None:
        reset_parameters(reference, weight_seed)
      reference_state = reference.state_dict()
    if transform_state is None:
      transform_state = _transform_state_of(model_identifier, role_module)
    used_mode, transfer_notes = transfer_weights(
        model, reference_state, weight_mode, transform_state
    )
    notes.extend(transfer_notes)
    if reference is not None and used_mode != WEIGHT_TRANSFER_SAME_SEED:
      unmatched = _copy_extra_tensors(model, reference)
      if unmatched:
        notes.append(
            "the reference has no buffer or tensor attribute of the same name,"
            f" shape and dtype for {', '.join(unmatched)}, which keep the"
            " values built under the weight seed"
        )
  elif inspect.isclass(model_identifier):
    used_mode = WEIGHT_TRANSFER_SAME_SEED
  _freeze(model)
  return TorchRole(
      func=model,
      compile_mode=compile_mode,
      weight_transfer=used_mode,
      notes=tuple(notes),
      source_file=_source_file(model),
      fullgraph=True if fullgraph is None else bool(fullgraph),
  )


def _option(torch_options: Any, name: str) -> Any:
  """Returns a `TorchOptions` field, or None when it is not set.

  Args:
    torch_options: A `TorchOptions` message, an object with the same attributes,
      or None.
    name: The field name.
  """
  if torch_options is None:
    return None
  has_field = getattr(torch_options, "HasField", None)
  if has_field is not None:
    return getattr(torch_options, name) if has_field(name) else None
  return getattr(torch_options, name, None)


def _option_value(
    torch_options: Any,
    name: str,
    values: _Mapping[int, str],
    default: str,
) -> str:
  """Returns the engine's name of a `TorchOptions` enum field.

  Args:
    torch_options: A `TorchOptions` message, an object with the same attributes,
      or None.
    name: The enum field name.
    values: The engine's name of each enum value.
    default: The name when the field is not set.

  Returns:
    The name. A string value is returned as it is, so that callers that pass
    the engine's names directly keep working.

  Raises:
    UserError: If the value is not a known enum value.
  """
  value = _option(torch_options, name)
  if value is None:
    return default
  if isinstance(value, str):
    return value or default
  try:
    return values[int(value)]
  except (KeyError, TypeError, ValueError):
    raise UserError(f"{name} {value!r} is not a known value") from None


def check_torch_tpu_version(minimum: str | None) -> None:
  """Fails the run when the installed torch_tpu is older than an item needs.

  Versions are compared as PEP 440 versions, so a development or
  pre-release build of a version is older than the release: 0.3.0.dev1 and
  0.3.0rc1 are both older than 0.3.0. A local label, as in 0.3.0+git1, is
  ignored.

  Args:
    minimum: `TorchOptions.min_torch_tpu_version`, or None or "" for no minimum.

  Raises:
    UserError: If the minimum is not a PEP 440 version, the installed version
      cannot be read, or it is older than the minimum.
  """
  if not minimum:
    return
  required = harness_utils.parse_version(minimum)
  if required is None:
    raise UserError(
        f"torch_options.min_torch_tpu_version {minimum!r} is not a PEP 440"
        " version"
    )
  installed_text = harness_utils.package_version("torch_tpu", "torch-tpu")
  if not installed_text:
    raise UserError(
        f"the item needs torch_tpu {minimum} or newer, but the installed"
        " torch_tpu version cannot be read"
    )
  installed = harness_utils.parse_version(installed_text)
  if installed is None:
    raise UserError(
        f"the item needs torch_tpu {minimum} or newer, but the installed"
        f" version {installed_text!r} is not a PEP 440 version"
    )
  # The order of `Version` ignores the local label.
  if installed < required:
    raise UserError(
        f"the item needs torch_tpu {minimum} or newer, but {installed_text} is"
        " installed"
    )


def save_reference_state(model: Any, path: str) -> None:
  """Writes the reference weights for candidates in other processes."""
  func = model.func if isinstance(model, TorchRole) else model
  if not isinstance(func, torch.nn.Module):
    raise UserError("the reference has no weights to give the candidate")
  torch.save(func.state_dict(), path)


def load_reference_state(path: str) -> dict[str, Any]:
  """Reads weights written by `save_reference_state`, tensors only."""
  return torch.load(path, map_location="cpu", weights_only=True)


def sample_keys(
    seed: int, num_warmups: int, num_samples: int
) -> tuple[list[int], list[int]]:
  """Derives the integer seeds of the warmup and the timed samples.

  Every role gets the same seeds, so every role sees the same inputs.

  Args:
    seed: The run's input seed, not negative.
    num_warmups: Number of warmup samples.
    num_samples: Number of timed samples.

  Returns:
    Warmup seeds and timed-sample seeds, all different.
  """
  state = np.random.SeedSequence(seed).generate_state(
      num_warmups + num_samples, dtype=np.uint32
  )
  seeds = [int(value) for value in state]
  return seeds[:num_warmups], seeds[num_warmups:]


def _flatten(tree: Any) -> tuple[str, list[Any]]:
  """Flattens a pytree into a structure string and its tensor leaves.

  The leaves come in the order of `fingerprint_lib._collect_leaves`:

    * Tensors are the leaves.
    * None, Python numbers, strings and bytes are part of the structure, as
      their `repr`, and add no leaf. Two roles must give the same values.
    * Tuples, lists and named tuples give their items in order.
    * A `dict` or `defaultdict` gives its values in sorted key order, and any
      other mapping, for example an `OrderedDict`, in its own order.
    * A dataclass instance gives its fields in `dataclasses.fields` order, also
      when it is not registered as a pytree node.

  Args:
    tree: An output pytree, or the inputs of one sample.

  Returns:
    A structure string that two roles must share, and the tensors in order.

  Raises:
    UserError: If the tree holds an object of a type that is not supported, or
      a dict whose keys cannot be sorted.
  """
  if isinstance(tree, torch.Tensor):
    return "*", [tree]
  if tree is None or isinstance(tree, (bool, int, float, complex, str, bytes)):
    return repr(tree), []
  if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
    parts, leaves = [], []
    for field in dataclasses.fields(tree):
      structure, field_leaves = _flatten(getattr(tree, field.name))
      parts.append(f"{field.name}={structure}")
      leaves.extend(field_leaves)
    return f"{type(tree).__name__}{{{', '.join(parts)}}}", leaves
  if isinstance(tree, _Mapping):
    keys = list(tree)
    if type(tree) in (dict, collections.defaultdict):
      try:
        keys = sorted(keys)
      except TypeError as e:
        raise UserError(f"dict keys {keys!r} cannot be sorted") from e
    parts, leaves = [], []
    for key in keys:
      structure, value_leaves = _flatten(tree[key])
      parts.append(f"{key!r}: {structure}")
      leaves.extend(value_leaves)
    return f"{{{', '.join(parts)}}}", leaves
  if isinstance(tree, (tuple, list)):
    parts, leaves = [], []
    for child in tree:
      structure, child_leaves = _flatten(child)
      parts.append(structure)
      leaves.extend(child_leaves)
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
      return f"{type(tree).__name__}({', '.join(parts)})", leaves
    open_bracket, close_bracket = (
        ("(", ")") if isinstance(tree, tuple) else ("[", "]")
    )
    return f"{open_bracket}{', '.join(parts)}{close_bracket}", leaves
  raise UserError(f"output type {type(tree).__name__} is not supported")


def _ml_dtype(name: str) -> np.dtype:
  """Returns the ml_dtypes dtype of a name, e.g. "bfloat16"."""
  ml_type = getattr(ml_dtypes, name, None)
  if ml_type is None:
    raise ValueError(f"this ml_dtypes has no {name}")
  return np.dtype(ml_type)


def tensor_to_host(tensor: torch.Tensor) -> np.ndarray:
  """Copies a tensor to a host NumPy array, bit for bit.

  bfloat16 and float8 tensors become ml_dtypes arrays with the same bits:
  they leave the device as an integer view, so nothing is rounded. A dtype
  that ml_dtypes lacks, such as `float4_e2m1fn_x2`, stays an unsigned integer
  array of its raw bits. Conjugate and negative views are resolved first.

  Args:
    tensor: A tensor on any device.

  Returns:
    The host array.
  """
  host = tensor.detach().to("cpu").resolve_conj().resolve_neg().contiguous()
  name = str(host.dtype).removeprefix("torch.")
  width = _BIT_VIEW_WIDTHS.get(name)
  if width is None:
    return host.numpy()
  int_dtype = torch.int16 if width == 16 else torch.uint8
  bits = host.view(int_dtype).numpy().view(np.dtype(f"uint{width}"))
  if getattr(ml_dtypes, name, None) is None:
    return bits
  return bits.view(_ml_dtype(name))


def host_output_leaves(
    outputs: _Sequence[Any],
) -> list[tuple[str, list[np.ndarray]]]:
  """Copies per-sample outputs to the host as flat lists of arrays.

  Args:
    outputs: Per-sample output pytrees.

  Returns:
    Per sample, the structure string of the output and its leaves as NumPy
    arrays, bfloat16 and float8 as ml_dtypes arrays with the same bits.
  """
  flattened = []
  for output in outputs:
    structure, leaves = _flatten(output)
    flattened.append((structure, [tensor_to_host(leaf) for leaf in leaves]))
  return flattened


def leaf_meta(outputs: Any) -> list[tuple[str, int, tuple[int, ...]]]:
  """Returns the dtype name, element count and shape of each output leaf.

  The entries are in `_flatten` order and have the form of
  `fingerprint_lib.leaf_meta_with_shape`, so the parent also finds a leaf of
  the same size but another shape.

  Args:
    outputs: The output pytree of one sample.

  Returns:
    `(dtype name, number of elements, shape)` per tensor leaf.
  """
  return [
      (
          str(leaf.dtype).removeprefix("torch."),
          leaf.numel(),
          tuple(int(dim) for dim in leaf.shape),
      )
      for leaf in _tensors(outputs)
  ]


def output_specs(outputs: Any) -> list[list[Any]]:
  """Returns `[dtype name, shape]` of each output leaf, for the parent.

  The entries are in `_flatten` order, the same order as `output_treedefs`
  and the fingerprint. The form matches the `output_specs` of the JAX
  harness, so the parent compares both the same way.

  Args:
    outputs: The output pytree of one sample.

  Returns:
    `[dtype name, shape as a list of ints]` per tensor leaf.
  """
  return [[name, list(shape)] for name, _, shape in leaf_meta(outputs)]


def _as_float64(array: np.ndarray) -> np.ndarray:
  """Returns a wide copy of an array for value comparison.

  Complex arrays become complex128, so the imaginary part is kept. Every other
  dtype, ml_dtypes floats included, becomes float64.

  Args:
    array: A float, complex, integer or bool array.

  Returns:
    The complex128 or float64 copy.
  """
  if array.dtype.kind == "c":
    return array.astype(np.complex128)
  return array.astype(np.float64)


def _is_host_entry(output: Any) -> bool:
  """Whether `output` is a `host_output_leaves` entry, not an output pytree.

  An output pytree cannot hold NumPy arrays, so a `(str, [ndarray, ...])`
  pair is always an entry.

  Args:
    output: An output pytree or a `host_output_leaves` entry.

  Returns:
    True for an entry.
  """
  return (
      isinstance(output, tuple)
      and len(output) == 2
      and isinstance(output[0], str)
      and isinstance(output[1], list)
      and bool(output[1])
      and all(isinstance(leaf, np.ndarray) for leaf in output[1])
  )


def _host_entry(output: Any) -> tuple[str, list[np.ndarray]]:
  """Returns the `host_output_leaves` entry of an output or of an entry."""
  if _is_host_entry(output):
    return output
  return host_output_leaves([output])[0]


def check_element_equal(a: Any, b: Any, rtol: float, atol: float) -> bool:
  """Compares two outputs: structure, then each leaf's dtype, shape and value.

  Integer and bool leaves must be equal: they are not compared as float64,
  which cannot hold every 64-bit integer.

  Args:
    a: Expected output pytree, or its `host_output_leaves` entry.
    b: Actual output pytree, or its `host_output_leaves` entry.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    True if the structures, dtypes and shapes are the same, every integer value
    is equal and every other value is close. NaNs compare equal.
  """
  (a_structure, a_leaves), (b_structure, b_leaves) = (
      _host_entry(a),
      _host_entry(b),
  )
  if a_structure != b_structure:
    logger.error(
        "Output mismatch: structure %s vs %s", a_structure, b_structure
    )
    return False
  if len(a_leaves) != len(b_leaves):
    logger.error(
        "Output mismatch: %d leaves vs %d", len(a_leaves), len(b_leaves)
    )
    return False
  for index, (a_leaf, b_leaf) in enumerate(zip(a_leaves, b_leaves)):
    if a_leaf.dtype != b_leaf.dtype:
      logger.error(
          "Output mismatch: leaf %d dtype %s vs %s",
          index,
          a_leaf.dtype,
          b_leaf.dtype,
      )
      return False
    if a_leaf.shape != b_leaf.shape:
      logger.error(
          "Output mismatch: leaf %d shape %s vs %s",
          index,
          a_leaf.shape,
          b_leaf.shape,
      )
      return False
    if a_leaf.dtype.kind in "biu":
      if not np.array_equal(a_leaf, b_leaf):
        logger.error("Output mismatch: leaf %d integer values differ", index)
        return False
      continue
    expected, actual = _as_float64(a_leaf), _as_float64(b_leaf)
    if not np.allclose(expected, actual, rtol=rtol, atol=atol, equal_nan=True):
      logger.error(
          "Output mismatch: leaf %d exceeds atol=%s rtol=%s", index, atol, rtol
      )
      return False
  return True


def check_equal(
    reference_outputs: _Sequence[Any] | None,
    custom_outputs: _Sequence[Any] | None,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> list[bool] | bool:
  """Compares the per-sample outputs of two roles.

  Args:
    reference_outputs: Outputs from the oracle.
    custom_outputs: Outputs from the role under test.
    rtol: Relative tolerance.
    atol: Absolute tolerance.

  Returns:
    A per-sample list of booleans, or False if the two sequences cannot be
    compared at all.
  """
  if not reference_outputs or not custom_outputs:
    return False
  if len(reference_outputs) != len(custom_outputs):
    logger.error(
        "Output length mismatch: reference_outputs=%s, custom_outputs=%s",
        len(reference_outputs),
        len(custom_outputs),
    )
    return False
  return [
      check_element_equal(a, b, rtol, atol)
      for a, b in zip(reference_outputs, custom_outputs)
  ]


def input_sha256(args: _Sequence[Any], kwargs: _Mapping[str, Any]) -> str:
  """Returns the SHA-256 of one sample's inputs, from their CPU bytes.

  Args:
    args: Positional inputs, before they move to the device.
    kwargs: Keyword inputs, before they move to the device.

  Returns:
    A hex digest over the structure, and each leaf's dtype, shape and bytes.
  """
  digest = hashlib.sha256()
  structure, leaves = _flatten((list(args), dict(kwargs)))
  digest.update(structure.encode())
  for leaf in leaves:
    # A 0-D tensor has no byte view, and a conjugate or negative view has no
    # NumPy view, so each leaf becomes a new flat array of its values first.
    # `contiguous()` alone keeps the stride of a one-element view.
    host = (
        leaf.detach()
        .to("cpu")
        .resolve_conj()
        .resolve_neg()
        .reshape(-1)
        .clone(memory_format=torch.contiguous_format)
    )
    digest.update(f"{leaf.dtype}{tuple(leaf.shape)}".encode())
    digest.update(host.view(torch.uint8).numpy().tobytes())
  return digest.hexdigest()


def _owned_on(tensor: torch.Tensor, device: str) -> torch.Tensor:
  """Returns `tensor` on `device`, contiguous, as a normal tensor.

  A tensor made inside `torch.inference_mode()` has no version counter, so
  the in-place check could not see a change to it. Such a tensor is copied.

  Args:
    tensor: A tensor.
    device: The target device.

  Returns:
    The tensor, moved or copied.
  """
  with torch.inference_mode(False):
    moved = tensor.to(device).contiguous()
    return moved.clone() if moved.is_inference() else moved


def _to_device(tree: Any, device: str) -> Any:
  """Moves the tensors of a pytree to `device`, contiguous, not inference."""
  return _map_tensors(lambda t: _owned_on(t, device), tree)


# Bound on the partial layers that `_transform_state_of` peels.
_MAX_UNWRAP_DEPTH = 32


def _module_forward(target: Any) -> Any:
  """Returns the `forward` of a `torch.nn.Module`, or None for other objects."""
  return target.forward if isinstance(target, torch.nn.Module) else None


def _accepts_kwarg(func: Any, kwarg_name: str) -> bool:
  """Whether `func` names `kwarg_name` as a parameter that takes a keyword.

  The rule is `harness_utils.accepts_kwarg`. Modules are inspected through
  `forward`. Other callable instances are inspected as they are, not through
  their bound `__call__`.

  Args:
    func: A callable or a `torch.nn.Module`.
    kwarg_name: The keyword argument to look for.

  Returns:
    True if `func` has a parameter of that name that takes a keyword.
  """
  return harness_utils.accepts_kwarg(
      func, kwarg_name, unwrap=_module_forward, follow_call=False
  )


def _generate(
    input_generator: InputGenerator, seed: int
) -> tuple[list[Any], dict[str, Any]]:
  """Calls the input generator and checks the `(args, kwargs)` contract."""
  result = input_generator(seed)
  if (
      not isinstance(result, (tuple, list))
      or len(result) != 2
      or not isinstance(result[1], _Mapping)
  ):
    raise UserError(
        "generate(seed) must return (args, kwargs), got"
        f" {type(result).__name__}"
    )
  return list(result[0]), dict(result[1])


def _same_bits(first: Any, second: Any) -> bool:
  """Whether two outputs have the same structure and the same bits."""
  first_structure, first_leaves = host_output_leaves([first])[0]
  second_structure, second_leaves = host_output_leaves([second])[0]
  if first_structure != second_structure:
    return False
  for a, b in zip(first_leaves, second_leaves):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
      return False
  return True


def _is_recompile_error(error: BaseException) -> bool:
  """Whether `error`, or an error it came from, is a Dynamo RecompileError."""
  recompile_error = torch._dynamo.exc.RecompileError  # pylint: disable=protected-access
  seen: set[int] = set()
  current: BaseException | None = error
  while current is not None and id(current) not in seen:
    if isinstance(current, recompile_error):
      return True
    seen.add(id(current))
    current = current.__cause__ or current.__context__
  return False


@contextlib.contextmanager
def _recompile_guard() -> _Iterator[None]:
  """Makes recompilation an error, and reports it as a timing failure."""
  config = torch._dynamo.config  # pylint: disable=protected-access
  try:
    with config.patch(error_on_recompile=True):
      yield
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Dynamo raises several types for a recompile; others are re-raised below.
    if _is_recompile_error(e):
      raise TimingIntegrityError(
          f"a role or separator compiled again inside a timed block: {e}"
      ) from e
    raise


class _Block(NamedTuple):
  """Outcome of one timed block.

  Attributes:
    per_sample_sec: Wall time of each sample, from its call to its last output.
    active_sec: Wall time of the whole block, separators included.
    fingerprints: Host fingerprint of each sample's outputs.
    leaf_meta: Dtype name, size and shape of each output leaf, per sample.
    outputs: The device outputs of the samples that were kept, by position.
    trace_path: The trace file that the profiler wrote, or "".
    input_sha256: The input digest of each sample.
    treedefs: The `_flatten` structure string of each sample's outputs.
    specs: `output_specs` of each sample's outputs.
    notes: What the block could not do, one sentence each.
  """

  per_sample_sec: list[float]
  active_sec: float
  fingerprints: list[Any]
  leaf_meta: list[list[tuple[str, int, tuple[int, ...]]]]
  outputs: dict[int, Any]
  trace_path: str
  input_sha256: list[str]
  treedefs: dict[int, str]
  specs: dict[int, list[list[Any]]]
  notes: list[str]


def _versions(tensors: _Sequence[torch.Tensor]) -> list[int]:
  """Returns the in-place version counter of each tensor.

  Every in-place op on a tensor raises its counter. Inference tensors have no
  counter and get -1.

  Args:
    tensors: The tensors.

  Returns:
    One counter per tensor.
  """
  return [
      -1 if t.is_inference() else t._version  # pylint: disable=protected-access
      for t in tensors
  ]


def _changed(
    named: _Sequence[tuple[str, torch.Tensor]], before: _Sequence[int]
) -> list[str]:
  """Returns the names of the tensors whose version counter moved."""
  after = _versions([tensor for _, tensor in named])
  return [
      name for (name, _), old, new in zip(named, before, after) if old != new
  ]


def _nbytes(tree: Any) -> int:
  """Returns the bytes of the tensors of a pytree."""
  return sum(t.numel() * t.element_size() for t in _tensors(tree))


class _PreparedRole:
  """One torch role, compiled and warmed up, ready to time in blocks.

  Attributes:
    compilation_sec: Wall time of the first call, which compiles the role.
    warmup_sec: Wall time of all warmup samples so far, rewarms included.
    module_name: The module name prefix of the role, or "" if unknown.
    notes: What the harness changed or could not do, one sentence each.
    compile_mode: One of `COMPILE_MODES`.
    weight_transfer: How the role got its weights; see `TorchRole`.
  """

  def __init__(
      self,
      role: str,
      func: Any,
      input_generator: InputGenerator,
      warmup_keys: _Sequence[int],
      actual_keys: _Sequence[int],
      *,
      config_name: str,
      nonce: str,
      separator: _Separator,
      runtime: Runtime,
      counter: _CompileCounter,
      check_determinism: bool,
  ):
    """Initializes the instance: places the role, compiles and warms it up.

    Args:
      role: The role name.
      func: A `TorchRole`, or a plain module or callable.
      input_generator: `generate(seed) -> (args, kwargs)`.
      warmup_keys: Seeds of the warmup samples. Must not be empty.
      actual_keys: Seeds of the timed samples, by position.
      config_name: Passed to the role if it accepts `config_name`.
      nonce: The run's nonce.
      separator: The run's compiled separators.
      runtime: The runtime of this process.
      counter: Counts the compiles of this process.
      check_determinism: Whether to fail a role whose two runs of the same input
        differ, which random ops inside the graph cause.

    Raises:
      ValueError: If there are no warmup samples.
      UserError: If the role breaks the contract.
    """
    if not warmup_keys:
      raise ValueError("torch roles need at least one warmup sample")
    if not isinstance(func, TorchRole):
      _freeze(func)
      func = TorchRole(func=func, source_file=_source_file(func))
    self._role = role
    self._input_generator = input_generator
    self._actual_keys = list(actual_keys)
    self._separator = separator
    self._runtime = runtime
    self._counter = counter
    self.notes: list[str] = list(func.notes)
    self.compile_mode = func.compile_mode
    self.weight_transfer = func.weight_transfer
    if isinstance(func.func, torch.nn.Module):
      with torch.inference_mode(False):
        func.func.to(runtime.device)
    config_kwargs = (
        {"config_name": config_name}
        if _accepts_kwarg(func.func, "config_name")
        else {}
    )
    run = _with_contiguous_outputs(func.func, config_kwargs)
    self._weights = _module_tensors(func.func)
    if self.compile_mode == COMPILE_MODE_EAGER:
      self._run = run
      self.module_name = ""
      self.notes.append("eager mode: times are for information only")
    else:
      self._run = compile_function(
          run,
          runtime,
          counter,
          role_compile_name(role, nonce),
          fullgraph=func.fullgraph,
      )
      self.module_name = role_module_prefix(role, nonce, func.source_file)
    if runtime.range_names:
      # The trace names the role by the range around each call, in both modes.
      self.module_name = role_compile_name(role, nonce)
    self._token = torch.zeros((), dtype=torch.float32, device=runtime.device)
    self._warmup_inputs = [self._device_inputs(seed)[0] for seed in warmup_keys]
    self._actual_inputs: dict[int, _SampleInputs] = {}
    self._input_sha256: dict[int, str] = {}
    self.warmup_sec = 0.0
    with self._grad_mode():
      self.compilation_sec = self._compile()
      # Taken after the first call, which may build lazy state such as caches.
      self._weight_versions = _versions([t for _, t in self._weights])
      self._warm_up_until_steady()
    if check_determinism:
      self._check_determinism()
    self._check_weights("warmup")

  def _check_weights(self, stage: str) -> None:
    """Fails a role that changed its weights, buffers or tensor attributes.

    Args:
      stage: Where the change was found, for the message.

    Raises:
      UserError: If the version counter of one of them moved.
    """
    changed = _changed(self._weights, self._weight_versions)
    if changed:
      raise UserError(
          f"the {self._role} role changed {', '.join(changed)} in place during"
          f" the {stage}: every sample must see the same weights"
      )

  def _grad_mode(self) -> contextlib.AbstractContextManager[Any]:
    """Returns the autograd mode that every call of the role runs under."""
    return torch.inference_mode()

  def _device_inputs(self, seed: int) -> tuple[_SampleInputs, str]:
    """Generates one sample on the CPU, digests it and moves it to the device."""
    args, kwargs = _generate(self._input_generator, seed)
    digest = input_sha256(args, kwargs)
    args, kwargs = _to_device((args, kwargs), self._runtime.device)
    self._runtime.synchronize((args, kwargs))
    return (args, kwargs), digest

  def _invoke(self, inputs: _SampleInputs) -> Any:
    """Runs the role on one sample and waits for its outputs.

    Args:
      inputs: `(args, kwargs)` on the device.

    Returns:
      The outputs.

    Raises:
      UserError: If the role changed an input in place: warmup inputs are used
        again, and every role must see the same inputs.
    """
    args, kwargs = inputs
    tensors = _tensors(inputs)
    before = _versions(tensors)
    with self._runtime.annotate(ANNOTATION_ROLE, self.module_name):
      outputs = self._run(*args, **kwargs)
    self._runtime.synchronize(outputs)
    changed = [
        index
        for index, (old, new) in enumerate(zip(before, _versions(tensors)))
        if old != new
    ]
    if changed:
      raise UserError(
          f"the {self._role} role changed input tensor(s) {changed} in place"
      )
    return outputs

  def _compile(self) -> float:
    """Runs the first call, which compiles.

    Returns:
      The wall time of the call.

    Raises:
      UserError: If the role returns no tensors, or its graph draws random
        numbers.
    """
    start = time.perf_counter()
    outputs = self._invoke(self._warmup_inputs[0])
    elapsed = time.perf_counter() - start
    if not _tensors(outputs):
      raise UserError(f"the {self._role} role returned no tensors")
    if self._counter.random_ops:
      raise UserError(
          f"the {self._role} role draws random numbers inside its graph"
          f" ({', '.join(sorted(set(self._counter.random_ops)))}): random ops"
          " are not supported yet"
      )
    return elapsed

  def _warm_up_pass(self, count: int | None = None) -> None:
    """Runs warmup samples with their separators, untimed."""
    inputs = (
        self._warmup_inputs if count is None else self._warmup_inputs[:count]
    )
    start = time.perf_counter()
    self._runtime.synchronize(self._separator.start(self._token))
    for sample in inputs:
      outputs = self._invoke(sample)
      self._runtime.synchronize(self._separator.after(self._token, outputs))
    self.warmup_sec += time.perf_counter() - start

  def _warm_up_until_steady(self) -> None:
    """Warms up until a full pass over the warmup samples compiles nothing.

    Over several ranks, every rank runs the same number of passes: a pass runs
    collectives, so a rank that stopped early would leave the others waiting.
    """
    for _ in range(_MAX_WARMUP_PASSES):
      before = self._counter.total()
      self._warm_up_pass()
      compiled = self._counter.total() != before
      if not _on_any_rank(compiled, self._runtime.device):
        return
    self.notes.append(
        f"warmup still compiled after {_MAX_WARMUP_PASSES} passes"
    )

  def _check_determinism(self) -> None:
    """Runs the first warmup sample twice and compares the bits."""
    args, kwargs = self._warmup_inputs[0]
    clone = functools.partial(_map_tensors, torch.clone)
    # Cloned outside inference mode, like every other input of the role, so
    # the clones have version counters.
    with torch.inference_mode(False):
      first_inputs = (clone(args), clone(kwargs))
      second_inputs = (clone(args), clone(kwargs))
    with self._grad_mode():
      first = self._invoke(first_inputs)
      second = self._invoke(second_inputs)
    if not _same_bits(first, second):
      raise UserError(
          f"the {self._role} role gave different outputs for the same input:"
          " random ops inside the graph are not supported yet"
      )

  def _lead_in(self) -> None:
    """Runs one untimed warmup sample in the capture, before its separators.

    Over several ranks, each rank starts its profiler at its own time, up to
    a few hundred milliseconds apart, so the first separator of the capture
    waits long on most ranks, and the ranks leave it out of step. That skew
    then lands in the first timed sample (2 to 4 times the others on a TPU
    host of 8 ranks). The role's own collectives in this sample line the
    ranks up first. Its modules come before the first separator, so the trace
    reader does not time them.
    """
    self._runtime.synchronize(self._invoke(self._warmup_inputs[0]))

  def prepare_block(self, positions: _Sequence[int]) -> None:
    """Generates the inputs of the samples at `positions` that have none."""
    for position in positions:
      if position not in self._actual_inputs:
        inputs, digest = self._device_inputs(self._actual_keys[position])
        self._actual_inputs[position] = inputs
        self._input_sha256[position] = digest

  def run_block(
      self,
      positions: _Sequence[int],
      trace_dir: str,
      rewarm_samples: int,
      keep_output_positions: _Sequence[int] | None,
  ) -> _Block:
    """Times a contiguous range of samples inside one profiler capture.

    Args:
      positions: Positions of the samples in the timed-sample sequence.
      trace_dir: The capture directory of this block. It must hold no trace
        yet: two captures into one directory within a second overwrite each
          other.
      rewarm_samples: Warmup samples to run, untimed, before the capture.
      keep_output_positions: Positions whose outputs to keep. None keeps all.

    Returns:
      The block's measurements, fingerprints and kept outputs.

    Raises:
      TimingIntegrityError: If anything compiled during the block, or the
        capture did not write exactly one new trace file.
    """
    self.prepare_block(positions)
    keep = set(
        positions if keep_output_positions is None else (keep_output_positions)
    )
    with self._grad_mode():
      if rewarm_samples:
        self._warm_up_pass(rewarm_samples)
      self._runtime.synchronize(None)
      os.makedirs(trace_dir, exist_ok=True)
      traces_before = harness_utils.trace_files(trace_dir)
      compiles_before = self._counter.total()
      per_sample_sec: list[float] = []
      device_fingerprints: list[Any] = []
      metas: list[list[tuple[str, int, tuple[int, ...]]]] = []
      treedefs: dict[int, str] = {}
      specs: dict[int, list[list[Any]]] = {}
      kept: dict[int, Any] = {}
      freed: list[int] = []
      held_bytes = 0
      start = time.perf_counter()
      with _recompile_guard(), self._runtime.profile(trace_dir):
        if _world_size() > 1:
          self._lead_in()
        self._runtime.synchronize(self._separator.start(self._token))
        for position in positions:
          inputs = self._actual_inputs.pop(position)
          sample_start = time.perf_counter()
          outputs = self._invoke(inputs)
          per_sample_sec.append(time.perf_counter() - sample_start)
          fingerprint, closing = self._separator.after(self._token, outputs)
          self._runtime.synchronize((fingerprint, closing))
          device_fingerprints.append(fingerprint)
          metas.append(leaf_meta(outputs))
          treedefs[position] = _flatten(outputs)[0]
          specs[position] = output_specs(outputs)
          # Outputs stay on the device until the capture ends: whether a
          # sample's fingerprint overflowed is known only on the host, and a
          # copy to the host inside the capture would add a module to the next
          # window. Past the byte budget, only the requested outputs stay.
          nbytes = _nbytes(outputs)
          if position in keep or held_bytes + nbytes <= _MAX_HELD_OUTPUT_BYTES:
            kept[position] = outputs
            held_bytes += nbytes
          else:
            freed.append(position)
          del inputs, outputs
      active_sec = time.perf_counter() - start
    compiles = self._counter.total() - compiles_before
    if compiles:
      raise TimingIntegrityError(
          f"{compiles} compile(s) ran inside the timed block of the"
          f" {self._role} role"
      )
    self._check_weights("timed block")
    # Copied only now: every copy to the host runs a module of its own.
    fingerprints = [_fingerprint_to_host(fp) for fp in device_fingerprints]
    # The parent cannot decide a sample whose fingerprint overflowed, so its
    # full outputs are kept too.
    fingerprints_module = _fingerprint_lib()
    overflowed = {
        position
        for position, fingerprint in zip(positions, fingerprints)
        if fingerprints_module is None
        or fingerprints_module.overflowed(fingerprint)
    }
    for position in positions:
      if position not in keep and position not in overflowed:
        kept.pop(position, None)
    notes = []
    unchecked = sorted(overflowed.intersection(freed))
    if unchecked:
      notes.append(
          f"samples {unchecked} cannot be checked: their fingerprints"
          " overflowed, and their outputs were freed during the capture to"
          f" hold at most {_MAX_HELD_OUTPUT_BYTES} bytes on the device"
      )
    new_traces = sorted(harness_utils.trace_files(trace_dir) - traces_before)
    if len(new_traces) != 1:
      raise TimingIntegrityError(
          f"the capture of the {self._role} role wrote {len(new_traces)} new"
          f" trace files under {trace_dir}, expected 1"
      )
    return _Block(
        per_sample_sec=per_sample_sec,
        active_sec=active_sec,
        fingerprints=fingerprints,
        leaf_meta=metas,
        outputs=kept,
        trace_path=new_traces[0],
        input_sha256=[self._input_sha256[p] for p in positions],
        treedefs=treedefs,
        specs=specs,
        notes=notes,
    )


def host_leaves(output: Any) -> list[tuple[str, np.ndarray]]:
  """Copies the leaves of one output to the host, in the form sent on.

  Args:
    output: The output pytree of one sample.

  Returns:
    `(dtype name, array)` per leaf, in `host_output_leaves` order. bfloat16
    and float8 travel as an unsigned integer view of the same bits
    (`compare_lib.bit_view`), so the receiver needs neither torch nor
    ml_dtypes to hold them.
  """
  _, leaves = host_output_leaves([output])[0]
  encoded = []
  for array in leaves:
    name = array.dtype.name
    if compare_lib.needs_bit_view(array.dtype):
      array = compare_lib.bit_view(array)
    encoded.append((name, array))
  return encoded


def slices_from_env(environ: _Mapping[str, str] | None = None) -> int:
  """Returns the number of slices of the run, from `NUM_SLICES_ENV`, at least 1.

  Args:
    environ: The environment to read. Defaults to `os.environ`.

  Returns:
    The number of slices. 1 if the variable is unset or not a number.
  """
  environ = os.environ if environ is None else environ
  try:
    return max(1, int(environ.get(NUM_SLICES_ENV, "") or 1))
  except ValueError:
    return 1


def separator_parity(*, distributed: bool, num_slices: int) -> dict[str, Any]:
  """Says whether the parent compares this role's separator time with others.

  On one slice, a separator takes about the same time in every role. A role
  whose separators take much longer or shorter than the baseline role's ran
  other separators, for example from a stale compile cache, so the parent
  fails it. Over several slices, the all-reduce of each separator crosses the
  data-center network. Its time depends on the network and on how far apart
  the ranks reach the separator, not on the separator code: one run on two
  slices measured 736 us in one role and 320 us in another. The parent leaves
  such separators out of the time check. It still checks their module names.

  Args:
    distributed: Whether the run has several processes, so the separators run an
      all-reduce.
    num_slices: The number of slices of the run.

  Returns:
    `{"checked": bool, "reason": str}`. When `checked` is False, the reason
    says why the time check does not apply.
  """
  if distributed and num_slices > 1:
    return {
        "checked": False,
        "reason": (
            f"the separators of a run over {num_slices} slices all-reduce"
            " over the data-center network, so their time is not compared"
            " between roles"
        ),
    }
  return {"checked": True, "reason": ""}


def run_role_block(
    role: str,
    func: Any,
    input_generator: InputGenerator,
    warmup_keys: _Sequence[int],
    actual_keys: _Sequence[int],
    positions: _Sequence[int],
    *,
    config_name: str,
    trace_dir: str,
    timing_mode: str = TIMING_MODE,
    nonce: str = "",
    fingerprint_seed: int = 0,
    keep_output_positions: _Sequence[int] = (),
    num_warmups: int | None = None,
    rewarm_samples: int = 0,
    runtime: Runtime | None = None,
    work_dir: str | None = None,
    check_determinism: bool | None = None,
    item_hooks: _Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Compiles, warms up and times one block of one role, in this process.

  This is the per-child entry point: the worker runs one process per role and
  block, and each calls this once. It has the signature and the result keys
  of `eval_jax_lib.run_role_block`, plus the torch keys.

  Args:
    role: The role name.
    func: From `benchmark_func_for_model`.
    input_generator: `generate(seed) -> (args, kwargs)`.
    warmup_keys: Seeds of the warmup samples, from `sample_keys`.
    actual_keys: Seeds of all timed samples, by position.
    positions: The positions this block times.
    config_name: The input-generation config name.
    trace_dir: The capture directory of this block.
    timing_mode: Must be "window": torch roles are timed by windows.
    nonce: The run's nonce, in letters, digits and _. Every block of every role
      must get the same one. A new one is drawn if it is empty.
    fingerprint_seed: The seed of the output fingerprints.
    keep_output_positions: Positions whose full outputs to return. Others are
      freed after their fingerprint.
    num_warmups: How many of `warmup_keys` to use. None uses all. A later block,
      which does not start at position 0, may use none: the role then compiles
      and warms up on the first of `warmup_keys` that is not a timed key, so no
      timed input is seen before the capture.
    rewarm_samples: Warmup samples to run again before the capture.
    runtime: Defaults to `tpu_runtime()`.
    work_dir: Where to write the separator file, for example the child's own
      work directory. Defaults to a new private temporary directory, which is
      removed afterwards.
    check_determinism: Whether to run the first warmup sample twice and fail on
      different bits. Defaults to True for the reference role.
    item_hooks: The global names of the executed input generation code, for
      `CORRECTNESS` (see `compare_lib.values_compared_from_hooks`), or None.

  Returns:
    `per_sample_sec`, `active_sec`, `warmup_sec`, `compilation_sec`,
    `module_name` (prefix), `separator_module` (prefix), `fingerprints` (per
    sample, `{"float": [...], "int": [...]}`), `leaf_meta` (per leaf, of the
    first sample), `kept_outputs` ({position: [(dtype name, host array)]}),
    `output_treedefs` ({position: structure string}, for every position of the
    block), `output_specs` ({position: [[dtype name, shape], ...]}, for every
    position of the block), `trace_path`, `input_sha256` (per position),
    `skip_jit` (False),
    `timing_mode`, `device_ids`, `compile_mode`, `weight_transfer`,
    `separator_parity` (see `separator_parity`), `correctness_not_applicable`
    (True for `CORRECTNESS = 'none'`: the worker then compares only the
    structure, shapes and dtypes, if this is the reference role),
    `env_effective` and `notes`.

  Raises:
    ValueError: If `timing_mode` is not "window", `positions` is not within
      `actual_keys`, the first block has no warmup sample, or `CORRECTNESS` in
      `item_hooks` is not valid.
    EnvironmentError: If the environment check of the runtime fails.
    UserError: If the role breaks the item contract.
    TimingIntegrityError: If the block cannot be timed.
  """
  if timing_mode != TIMING_MODE:
    raise ValueError(f"torch roles are timed by windows, not {timing_mode!r}")
  if positions and (min(positions) < 0 or max(positions) >= len(actual_keys)):
    raise ValueError(
        f"role {role}: positions {positions} are not within the"
        f" {len(actual_keys)} timed samples"
    )
  # Before any work, so that a value that is not valid fails at once.
  values_compared = compare_lib.values_compared_from_hooks(item_hooks)
  notes: list[str] = []
  all_warmup_keys = list(warmup_keys)
  warmup_keys = all_warmup_keys[:num_warmups]
  if not warmup_keys and positions and min(positions) > 0:
    # The role compiles on warmup sample 0, which the first block already ran
    # untimed. Never on a timed sample: role code could keep the answer for
    # an input that it saw before the capture.
    timed = set(actual_keys)
    untimed = [key for key in all_warmup_keys if key not in timed]
    if not untimed:
      raise ValueError(
          f"role {role}: a later block without warmup samples compiles on an"
          " untimed warmup sample, but the run has none"
      )
    warmup_keys = untimed[:1]
    notes.append(
        "this block has no warmup samples, so the role compiled and warmed up"
        " on warmup sample 0, which is never timed"
    )
  runtime = runtime or default_runtime()
  if runtime.check_environment:
    check_environment()
  distributed = initialize_distributed(runtime)
  initialize_device(runtime)
  nonce = nonce or new_nonce()
  if check_determinism is None:
    check_determinism = role == "reference"
  with contextlib.ExitStack() as stack:
    if not work_dir:
      # Not the output directory: the file name holds the nonce, which role
      # code must not find, and every role and block writes its own file.
      work_dir = stack.enter_context(
          tempfile.TemporaryDirectory(prefix="xloop_torch_")
      )
    counter = _CompileCounter()
    separator = _Separator(
        write_separator_module(work_dir, nonce, distributed=distributed),
        nonce,
        fingerprint_seed,
        runtime,
        counter,
    )
    prepared = _PreparedRole(
        role,
        func,
        input_generator,
        warmup_keys,
        actual_keys,
        config_name=config_name,
        nonce=nonce,
        separator=separator,
        runtime=runtime,
        counter=counter,
        check_determinism=check_determinism,
    )
    block = prepared.run_block(
        positions, trace_dir, rewarm_samples, keep_output_positions
    )
  notes = list(prepared.notes) + notes + block.notes
  if separator.fingerprint_note:
    notes.append(separator.fingerprint_note)
  return {
      "per_sample_sec": block.per_sample_sec,
      "active_sec": block.active_sec,
      "warmup_sec": prepared.warmup_sec,
      "compilation_sec": prepared.compilation_sec,
      "module_name": prepared.module_name,
      "separator_module": separator.module_prefix,
      "fingerprint_module": separator.fingerprint_module,
      "fingerprints": block.fingerprints,
      "leaf_meta": block.leaf_meta[0] if block.leaf_meta else [],
      "kept_outputs": {
          position: host_leaves(output)
          for position, output in block.outputs.items()
      },
      "output_treedefs": dict(block.treedefs),
      "output_specs": dict(block.specs),
      "trace_path": block.trace_path,
      "input_sha256": block.input_sha256,
      "skip_jit": False,
      "timing_mode": TIMING_MODE,
      # A torch_tpu process drives one device, which is plane 0 of its trace.
      "device_ids": [0],
      "world_size": _world_size(),
      "rank": torch.distributed.get_rank() if distributed else 0,
      "compile_mode": prepared.compile_mode,
      "weight_transfer": prepared.weight_transfer,
      "separator_parity": separator_parity(
          distributed=distributed, num_slices=slices_from_env()
      ),
      "correctness_not_applicable": not values_compared,
      "env_effective": effective_environment(),
      "notes": notes,
  }


def new_nonce() -> str:
  """Returns a fresh run nonce: 12 lowercase hex digits."""
  return secrets.token_hex(6)


def _role_results(role: str) -> dict[str, Any]:
  """Returns the empty per-role entries that `profile_funcs` fills."""
  return {
      f"{role}_outputs": [],
      f"{role}_trace_dirs": [],
      f"{role}_trace_paths": [],
      f"{role}_block_sample_counts": [],
      f"{role}_active_sec": 0.0,
      f"{role}_per_sample_sec": [],
      f"{role}_fingerprints": [],
      f"{role}_input_sha256": [],
  }


def profile_funcs(
    funcs: _Sequence[tuple[str, Any]],
    input_generator: InputGenerator,
    warmup_sample_keys: _Sequence[int],
    actual_sample_keys: _Sequence[int],
    warmup_sample_indices: _Sequence[Any],
    actual_sample_indices: _Sequence[Any],
    config_name: str,
    directory: str,
    input_memory_spaces: _Sequence[str] | None = None,
    output_memory_spaces: _Sequence[str] | None = None,
    num_blocks: int = harness_utils.DEFAULT_NUM_BLOCKS,
    *,
    nonce: str = "",
    fingerprint_seed: int = 0,
    runtime: Runtime | None = None,
) -> dict[str, Any]:
  """Profiles several roles in alternating blocks, all in this process.

  Has the signature and result keys of `eval_jax_lib.profile_funcs`, plus the
  torch keys. Used for tests and single-process runs; the worker runs each
  block in a process of its own through `run_role_block`.

  Args:
    funcs: `(role, func)` pairs, from `benchmark_func_for_model`.
    input_generator: Shared input generator.
    warmup_sample_keys: Seeds of the warmup samples.
    actual_sample_keys: Seeds of the timed samples.
    warmup_sample_indices: Unused; accepted for parity.
    actual_sample_indices: Unused; accepted for parity.
    config_name: The input-generation config name.
    directory: Parent directory of the capture directories.
    input_memory_spaces: Unused; accepted for parity.
    output_memory_spaces: Unused; accepted for parity.
    num_blocks: Timed blocks per role when there is more than one role.
    nonce: The run's nonce. A new one is drawn if it is empty.
    fingerprint_seed: The seed of the output fingerprints.
    runtime: Defaults to `tpu_runtime()`.

  Returns:
    The `eval_jax_lib.profile_funcs` keys per role, plus `{role}_timing_mode`,
    `{role}_compile_mode`, `{role}_separator_module`, `{role}_fingerprints`,
    `{role}_input_sha256`, `{role}_trace_paths`, `{role}_weight_transfer`,
    `{role}_device_ids`, `{role}_notes` and `env_effective`.

  Raises:
    ValueError: If `num_blocks` is less than 1.
  """
  del warmup_sample_indices, actual_sample_indices  # Seeds are the identity.
  del input_memory_spaces, output_memory_spaces  # The compiler decides.
  if num_blocks < 1:
    raise ValueError(f"num_blocks must be at least 1, got {num_blocks}")
  runtime = runtime or tpu_runtime()
  if runtime.check_environment:
    check_environment()
  initialize_device(runtime)
  nonce = nonce or new_nonce()
  roles = [name for name, _ in funcs]
  by_role = dict(funcs)
  blocks = harness_utils.sample_blocks(
      len(actual_sample_keys), num_blocks if len(roles) > 1 else 1
  )
  counter = _CompileCounter()
  separator = _Separator(
      write_separator_module(directory, nonce),
      nonce,
      fingerprint_seed,
      runtime,
      counter,
  )
  results: dict[str, Any] = {}
  for name in roles:
    results.update(_role_results(name))
  prepared: dict[str, _PreparedRole] = {}
  for name, block in harness_utils.block_order(roles, len(blocks)):
    rewarm = _REWARMUP_SAMPLES
    if name not in prepared:
      prepared[name] = _PreparedRole(
          name,
          by_role[name],
          input_generator,
          warmup_sample_keys,
          actual_sample_keys,
          config_name=config_name,
          nonce=nonce,
          separator=separator,
          runtime=runtime,
          counter=counter,
          check_determinism=name == "reference",
      )
      rewarm = 0
    trace_dir = harness_utils.block_trace_dir(directory, name, block)
    outcome = prepared[name].run_block(blocks[block], trace_dir, rewarm, None)
    results[f"{name}_outputs"].extend(outcome.outputs[p] for p in blocks[block])
    results[f"{name}_per_sample_sec"].extend(outcome.per_sample_sec)
    results[f"{name}_active_sec"] += outcome.active_sec
    results[f"{name}_trace_dirs"].append(trace_dir)
    results[f"{name}_trace_paths"].append(outcome.trace_path)
    results[f"{name}_block_sample_counts"].append(len(blocks[block]))
    results[f"{name}_fingerprints"].extend(outcome.fingerprints)
    results[f"{name}_input_sha256"].extend(outcome.input_sha256)
  for name in roles:
    role = prepared[name]
    notes = list(role.notes)
    if separator.fingerprint_note:
      notes.append(separator.fingerprint_note)
    results.update({
        f"{name}_trace_dir": results[f"{name}_trace_dirs"][0],
        f"{name}_skip_jit": False,
        f"{name}_compilation_sec": role.compilation_sec,
        f"{name}_warmup_sec": role.warmup_sec,
        f"{name}_module_name": role.module_name,
        f"{name}_separator_module": separator.module_prefix,
        f"{name}_fingerprint_module": separator.fingerprint_module,
        f"{name}_timing_mode": TIMING_MODE,
        f"{name}_compile_mode": role.compile_mode,
        f"{name}_weight_transfer": role.weight_transfer,
        f"{name}_device_ids": [0],
        f"{name}_notes": notes,
    })
  results["env_effective"] = effective_environment()
  return results


def serialize_results(results: _Mapping[str, Any], directory: str) -> None:
  """Writes `results.json` into `directory`, without the output tensors."""
  serializable = {
      k: v for k, v in results.items() if not k.endswith("_outputs")
  }
  os.makedirs(directory, exist_ok=True)
  with open(os.path.join(directory, "results.json"), "w") as f:
    json.dump(serializable, f, indent=2, default=str, sort_keys=True)


def _read_int(path: str) -> int | None:
  """Returns the integer in a small text file, or None if unreadable."""
  try:
    with open(path) as f:
      return int(f.read().strip())
  except (OSError, ValueError):
    return None


def _numa_node() -> int | None:
  """Returns the NUMA node of the first leased device, or None if unknown."""
  paths = os.environ.get("TPU_VISIBLE_DEVICE_PATHS", "").split(",")
  device = paths[0].strip() if paths else ""
  name = os.path.basename(device)
  candidates: list[str] = []
  if device.startswith("/dev/vfio/") and name.isdigit():
    group = os.path.join("/sys/kernel/iommu_groups", name, "devices")
    try:
      candidates = [
          os.path.join(group, entry, "numa_node")
          for entry in sorted(os.listdir(group))
      ]
    except OSError:
      candidates = []
  elif name.startswith("accel"):
    candidates = [os.path.join("/sys/class/accel", name, "device", "numa_node")]
  for candidate in candidates:
    node = _read_int(candidate)
    if node is not None and node >= 0:
      return node
  return None


def _world_size() -> int:
  """Returns the number of torch_tpu processes in the run."""
  try:
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))
  except ValueError:
    return 1


def _start_tpu_if_installed() -> bool:
  """Starts the torch_tpu device if torch_tpu is installed.

  A process that is one of several joins the `torch.distributed` job first,
  as torch_tpu wants it.

  Returns:
    Whether torch_tpu is installed and runs this process.
  """
  runtime_name = os.environ.get(RUNTIME_ENV, "")
  if runtime_name == _CUDA_RUNTIME:
    # A CUDA run uses one GPU per process, and torch_tpu must not take a TPU
    # of the same host.
    return False
  if runtime_name == "cpu":
    initialize_distributed(default_runtime())
    return False
  try:
    runtime = tpu_runtime()
  except ImportError:
    return False
  initialize_distributed(runtime)
  initialize_device(runtime)
  return True


def describe_environment() -> dict[str, Any]:
  """Records the software and hardware a measurement is taken on.

  The worker calls this before it imports any role code, so this also starts
  the torch_tpu device, before the role code can start a JAX client.

  Every entry is best effort. The device count never comes from
  `torch.accelerator.device_count()`, which counts every chip of the host even
  in a process that is pinned to one chip.

  Returns:
    A dictionary keyed by the field names of the `RunEnvironment` message,
    plus `env_effective` and, on a TPU, `hbm_bytes`.
  """
  on_tpu = _start_tpu_if_installed()
  ranks = _world_size()
  env: dict[str, Any] = {
      "python_version": platform.python_version(),
      "torch_version": torch.__version__,
      "torch_tpu_version": harness_utils.package_version(
          "torch_tpu", "torch-tpu"
      ),
      "jax_version": harness_utils.package_version("jax"),
      "jaxlib_version": harness_utils.package_version("jaxlib"),
      "libtpu_version": harness_utils.package_version(
          "libtpu", "libtpu-nightly"
      ),
      "xprof_version": harness_utils.package_version("xprof", "xprof-nightly"),
      "accelerator_type": os.environ.get("TPU_ACCELERATOR_TYPE", ""),
      "xla_flags": harness_utils.flags_from_env(),
      "device_count": ranks,
      "process_count": ranks,
      "platform": "tpu" if on_tpu else "cpu",
  }
  try:
    env["host_name"] = socket.gethostname()
  except OSError:
    env["host_name"] = ""
  node = _numa_node()
  if node is not None:
    env["numa_node"] = node
  if not on_tpu:
    env["env_effective"] = effective_environment()
    return env
  try:
    _, total = torch.accelerator.get_memory_info()
    env["hbm_bytes"] = int(total)
  except (AttributeError, RuntimeError):
    logger.warning("Cannot read the TPU memory size.", exc_info=True)
  tpu = getattr(torch, "tpu", None)
  get_properties = getattr(tpu, "get_device_properties", None)
  if get_properties is not None:
    try:
      properties = get_properties()
    except (RuntimeError, ValueError):
      logger.warning("Cannot read the TPU device properties.", exc_info=True)
    else:
      env["device_kind"] = str(getattr(properties, "name", ""))
      devices_per_chip = int(getattr(properties, "devices_per_chip", 1) or 1)
      # One single-device torch_tpu process drives one TensorCore of a chip
      # that has several, e.g. TPU7x.
      env["device_scope"] = (
          "tensorcore" if devices_per_chip > 1 and ranks == 1 else "chip"
      )
  env["env_effective"] = effective_environment()
  return env
