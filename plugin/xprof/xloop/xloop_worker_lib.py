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
"""Runs one benchmark task: one child process per timed block of each role.

Process model
-------------
The process that calls `run_task` is the parent. It never imports JAX, torch
or any code from the item. For each timed block of each role, it starts one
child process (`xloop_worker_main --child`), in the A B B A order of
`harness_utils.block_order`. Only one child runs at a time, so the children
share the chip lease that the caller holds.

Each child:

  * gets a private work directory, `TMPDIR` and trace directory, all new;
  * gets compile caches that only the blocks of its own role in this task
    use, under `<task>/cache/<role>/`;
  * gets the package path of its own role only (`--role_path`), from the
    command line of the engine, never from the item;
  * gets the per-task secrets (the nonce, the seeds and the checked samples)
    from an inherited unnamed file (`--secrets_fd`), never on its command
    line, which any process of the host can read;
  * sends its timings, the fingerprint of each sample, the SHA-256 of each
    sample's inputs and the full outputs of the checked samples to the parent
    over an inherited pipe (`--result_fd`). Nothing it returns goes to disk.

The parent then checks what the children report: that each block wrote
exactly one trace file, at the path the child reported, and that no later
child changed it; that every role got the same inputs; that no child changed
its environment; that the separator time and the engine modules are the same
for every role; that the device speedup agrees with the wall-clock speedup;
and that no child changed the compile cache of another child. Any failure is
recorded in `timing_integrity_failures`, and no role then reports times.

Correctness is decided in the parent with NumPy only: the outputs of the
checked samples are compared in full, and the fingerprints of every sample
are compared within the tolerance.

`--in_process` runs each child's work in the calling process instead. It
removes the isolation and the timeout, and exists for tests and debugging.
"""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import ctypes
import dataclasses
import fcntl
import functools
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import keyword
import logging
import math
import os
import re
import secrets
import selectors
import shlex
import shutil
import signal
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from typing import Any, TypeGuard

from google.protobuf import json_format
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import chip_broker
from xprof.xloop import compare_lib
from xprof.xloop import dump_lib
from xprof.xloop import env_lib
from xprof.xloop import failure_record
from xprof.xloop import fingerprint_lib
from xprof.xloop import harness_utils
from xprof.xloop import input_utils
from xprof.xloop import integrity_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import trace_timing_lib

_Iterator = collections.abc.Iterator
_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence
_Callable = collections.abc.Callable

# Written by the parent when the task ends, successful or not.
RESULTS_FILENAME = "results.json"
STATUS_FILENAME = "status.json"

# In a multi-host run, the results of a host other than process 0 hold only
# this key (True) and the cluster: process 0 alone checks and reports.
RESULTS_ON_PROCESS_0_KEY = "results_on_process_0"

# The device index, in libtpu's scan order, of each device of the task's
# lease, comma-separated. Set by the engine; a PyTorch task over several
# devices gives one to each rank as `TPU_VISIBLE_DEVICES`.
LEASE_DEVICE_INDICES_ENV = "XLOOP_LEASE_DEVICE_INDICES"

# The devices of each chip of the task's lease: 2 on TPU7x, else 1. Set by the
# engine, for the `TORCH_TPU_TOPOLOGY` of a PyTorch task over several devices.
LEASE_DEVICES_PER_CHIP_ENV = "XLOOP_LEASE_DEVICES_PER_CHIP"

# Selects the runtime of PyTorch children: "cpu" or "cuda"; unset is TPU. See
# `eval_torch_tpu_lib.RUNTIME_ENV`.
_TORCH_RUNTIME_ENV = "XLOOP_TORCH_RUNTIME"
_TORCH_CUDA_RUNTIME = "cuda"

# The multi-host rendezvous token. Same value as `multihost_lib.TOKEN_ENV`.
# This module loads multihost_lib only when a run needs it, so the name is
# repeated here.
_MULTIHOST_TOKEN_ENV = "XLOOP_MULTIHOST_TOKEN"
# The host count that the parent gives a JAX child of a multi-host run. Same
# value as `multihost_lib.NUM_PROCESSES_ENV`, repeated for the same reason.
_MULTIHOST_NUM_PROCESSES_ENV = "XLOOP_MULTIHOST_NUM_PROCESSES"

# `TORCH_TPU_TOPOLOGY` and its source, by layout (hosts, slices, ranks per
# host, devices per chip) and by the values of the variables in
# `_TORCH_TOPOLOGY_VARS`, for the life of this process. Several runs of a
# batch can fill it at once.
_TORCH_TOPOLOGIES: dict[tuple[Any, ...], tuple[str, str]] = {}
_TORCH_TOPOLOGIES_LOCK = threading.Lock()
# The variables that `multihost_lib.torch_topology` reads.
_TORCH_TOPOLOGY_VARS = (
    "TORCH_TPU_TOPOLOGY",
    "TPU_TOPOLOGY",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    _TORCH_RUNTIME_ENV,
)

# Overrides the command that starts a child. The default (see
# `_worker_command`) is right for a pip install and for a Bazel binary that
# holds `:xloop_worker`, but not for every packaging.
WORKER_CMD_ENV = "XLOOP_WORKER_CMD"

# Named rather than imported: importing the entry point would register its
# flags in this process.
_WORKER_MODULE = f"{__package__}.xloop_worker_main"
# The worker binary that a Bazel build puts next to this module.
_WORKER_BINARY = "xloop_worker"

DEFAULT_WORKER_TIMEOUT_SEC = 1800.0

# Untimed warmup samples a role runs again before each of its blocks after
# the first.
_REWARMUP_SAMPLES = 2

# How long a PyTorch rank that has sent its result may take to exit. A rank
# skips the runtime shutdown (see `_exit_without_shutdown`), so this is only a
# backstop.
_RANK_EXIT_GRACE_SEC = 60.0

# How long a JAX child of a multi-host run that has sent its result waits in
# the shutdown barrier of `jax.distributed` for the children of the other
# hosts. Shorter than `_RANK_EXIT_GRACE_SEC`, so that the child leaves by
# itself before its parent kills it. See `_leave_jax_distributed_run`.
_JAX_SHUTDOWN_TIMEOUT_SEC = 30.0

# Pipe protocol: each frame is an 8-byte little-endian length and a payload.
# The first frame is a JSON header; each later frame is one `.npy` array.
_FRAME_LENGTH = struct.Struct("<Q")
_READ_CHUNK_BYTES = 1 << 20
# The most bytes the parent reads from one child's pipe by default. Far
# above any real result, so that only a child that floods the pipe reaches it.
_MAX_PAYLOAD_BYTES = 4 << 30
# A child returns the full outputs of every sample in `keep_output_positions`,
# and in module timing mode that is every sample of its block, so honest large
# outputs can pass the default: five kept float32 outputs of 8192 x 28672 send
# 4.7 GB. Once the reference has run, a candidate child may send up to this
# many times the reference's output bytes per kept sample, plus the overhead,
# and never more than the ceiling. Trusted roles get the ceiling.
_RESULT_SIZE_FACTOR = 2
_RESULT_OVERHEAD_BYTES = 64 << 20
_MAX_RESULT_BYTES = 16 << 30


def _payload_limit(spec: ChildSpec) -> int:
  """Returns the most bytes the parent reads from the child of `spec`."""
  return spec.result_limit_bytes or _MAX_PAYLOAD_BYTES


def _result_limit(
    role: str, num_kept: int, reference_bytes_per_sample: float
) -> int:
  """Returns the most bytes a child of `role` may send, see `ChildSpec`.

  Args:
    role: The child's role.
    num_kept: How many samples' full outputs the child returns.
    reference_bytes_per_sample: Output bytes of one kept sample of the
      reference, or 0 before the reference has run.
  """
  # Only the candidate's result size is bounded by the reference's.
  if role != input_utils.CUSTOM_ROLE:
    return _MAX_RESULT_BYTES
  if not num_kept or not reference_bytes_per_sample:
    return _MAX_PAYLOAD_BYTES
  expected = int(
      _RESULT_SIZE_FACTOR * reference_bytes_per_sample * num_kept
      + _RESULT_OVERHEAD_BYTES
  )
  return min(_MAX_RESULT_BYTES, max(_MAX_PAYLOAD_BYTES, expected))


_EXIT_POLL_SEC = 0.02

# Wall-clock sanity gate. A sample's device time can only count if its wall
# time agrees: on samples where both roles take more than this on the device,
# the device speedup may exceed the wall-clock speedup by at most this
# factor. Below the floor, host dispatch dominates the wall time. In a
# multi-host run, the wall times first lose the fixed cost per sample that
# both roles pay (see `_shared_wall_cost_sec`).
_WALL_GATE_MIN_DEVICE_SEC = 200e-6
_WALL_GATE_MAX_RATIO = 1.5
# The gate decides only when at least this share of the paired samples is
# above the floor: a median over a few outliers, for example the first sample
# of a block, says nothing about the role.
_WALL_GATE_MIN_SHARE = 0.5
# The start of the timing note of a role whose wall-clock gate could not
# decide. The speedup then rests on the device times alone.
WALL_GATE_NOT_APPLIED_NOTE = "wall-clock gate not applied"
# The `platform` of `describe_environment` on a CPU backend, which has no
# device plane in its traces.
_CPU_PLATFORM = "cpu"

# Separator-time parity. Every role runs the same separators, so their median
# durations must agree within this band. The output fingerprint after each
# sample, which ran inside the separator before, is held to the same band.
_SEPARATOR_PARITY_REL = 0.5
_SEPARATOR_PARITY_ABS_US = 2.0

# Engine-module time. A candidate's engine modules may take at most this much
# longer than the reference's, relative, and never less than the floor.
_ENGINE_TIME_REL_SLACK = 0.10
_ENGINE_TIME_MIN_SLACK_SEC = 1e-6

# One `ExecutionEnvironment.xla_flags` entry: a single `--name` or
# `--name=value` token, without whitespace.
_XLA_FLAG_RE = re.compile(r"--[A-Za-z0-9_][A-Za-z0-9_.-]*(?:=\S*)?")

# Variables that a TPU runtime adds lazily, for example when role code imports
# JAX inside a PyTorch process (JAX's TPU start-up). A role may add them, with
# any value, but never change or remove a value the engine set. No other
# variable may change, `TORCH_TPU_*` included: the engine owns the torch_tpu
# caches, topology, slice-builder addresses and profiler directory.
_ENV_RUNTIME_ADDED = frozenset({
    "ENABLE_RUNTIME_UPTIME_TELEMETRY",
    "GRPC_VERBOSITY",
    "TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES",
    "TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS",
    "TF_CPP_MIN_LOG_LEVEL",
    # torch_tpu's `set_tpu_launch_env` adds it when it is unset, and never
    # overwrites it.
    "TORCH_TPU_XPROF_SESSION_ID",
    "TPU_ML_PLATFORM",
    "TPU_ML_PLATFORM_VERSION",
})
# Variables whose value is a list of flags. The flags are compared in order,
# because a later flag overrides an earlier one.
_ENV_FLAG_LISTS = frozenset({"LIBTPU_INIT_ARGS", "XLA_FLAGS"})
# The only flags that a runtime appends to `LIBTPU_INIT_ARGS` by itself. Any
# other added, changed or removed flag fails the timing.
_LIBTPU_ARGS_ALLOWED_ADDITIONS = frozenset(
    {"--xla_tpu_use_enhanced_launch_barrier=true"}
)
# `JAX_PLATFORMS` values that select an NVIDIA GPU.
_GPU_JAX_PLATFORMS = frozenset({"cuda", "gpu"})
# A role source that matches this imports JAX.
_IMPORTS_JAX_RE = re.compile(r"^\s*(?:import|from)\s+jax\b", re.MULTILINE)

# The start of the message of an error in the item, not in the engine.
_USER_ERROR_PREFIX = "USER_ERROR:"
# The role name of the child that makes host inputs and the float64 oracle.
HOST_INPUTS_CHILD = "host_inputs"

# The role name of the child that runs the float64 oracle of a PyTorch item.
ORACLE_CHILD = "oracle"

# Where process 0 puts the traces of the other hosts, in the task directory.
_MULTIHOST_SCRATCH_DIR = "host_traces"

# Directory names inside a task directory.
_CHILDREN_DIR = "children"
_CACHE_DIR = "cache"
# Warmup samples that a role's later blocks run, before their rewarm samples.
# Checked on v6e: block-1 sample times stay within the noise band of block 0
# with 0 and with 2, so 2 keeps a margin.
DEFAULT_BLOCK_WARMUPS = 2
# The name of the child that fills the input cache, and of its cache.
INPUTS_CHILD = "inputs"

# torch_tpu keeps its tier-2 cache under this fixed root, keyed by name.
_TORCH_TPU_TIER2_ROOT = "/dev/shm/torch_tpu_cache"

logger = logging.getLogger(__name__)


class WorkerError(RuntimeError):
  """An item that cannot be executed."""


class WorkerTimeoutError(WorkerError):
  """A task that did not finish within its time budget."""


@dataclasses.dataclass(frozen=True)
class TaskOptions:
  """How to run one task.

  Attributes:
    roles: Roles to run, filtered to those the item defines.
    num_warmups: Untimed samples per role.
    num_executions: Timed samples per role.
    seed: Input-generation seed, shared by every role. Unless `public_inputs` is
      set, the task makes its inputs from a seed derived from this one and
      `input_secret` (`_input_seed`), so that no role can make them in advance
      from the public seed.
    num_blocks: Timed blocks per role when more than one role runs.
    xparity_ulp: Also report the ULP distance of each role's checked outputs
      from the reference outputs. For information only.
    xparity: Deprecated name of `xparity_ulp`, accepted when the options are
      made so that older callers work. False with `xparity_ulp` True is an
      error.
    sqnr: The SQNR report of each role's checked outputs: whether to measure it,
      its floor, and whether a failed report makes the sample a mismatch. An
      enforced report checks every sample's full outputs.
    correctness_checks: The numeric checks that the run flag picks (see
      `compare_lib.resolve_checks`), or None to use the item's `CORRECTNESS`.
    max_ulp: The ULP limit of the ulp check that the run flag sets, or None.
    sampled_check_elements: The element budget of a sampled ulp check that the
      run flag sets (`compare_lib.OutputChecks.sampled_check_elements`), or None
      to measure every element.
    output_checks: The checks of the task, from the item and the flags. The task
      sets it before its first child runs. None before.
    timing_mode: `module` or `window`; see `trace_timing_lib`. In module mode, a
      task whose reference sets `skip_jit` or `whole_call_timing`, and every
      PyTorch task, runs in window mode instead, unless `timing_mode_explicit`
      is set. A candidate cannot change the mode.
    timing_mode_explicit: The user chose `timing_mode` on purpose, so module
      mode stays module mode even for a `skip_jit` role. A PyTorch task with an
      explicit module mode fails.
    role_paths: A trusted package directory per role, put first on the import
      path of that role's children only.
    worker_timeout_sec: Time budget for the whole task. Not enforced with
      `in_process`.
    in_process: Run the children's work in this process, without isolation. JAX
      reads its compile-cache dir once per process, so the roles then get no
      compile caches of their own, and the parent skips the cache checks, which
      would fail for changes that no role caused.
    verbose: Let children write to this process's stdout and stderr.
    extra_env: Variables to set in every child, for example compiler dump flags.
    block_warmups: Warmup samples that a role's later blocks run, before their
      rewarm samples, at most `num_warmups`. None runs all `num_warmups` in
      every block.
    warm_input_cache: For a JAX item, run a short child that compiles the
      input-generation programs into a cache of their own, and copy that cache
      into each role's cache before the role's first block.
    dump_dir: The task's compiler dump directory. Empty means no dumps. Each
      child dumps into its own subdirectory, one per role, block and rank.
    dump_options: A `dump_lib.DumpOptions`, or None for the defaults.
    llo_debug_info: Register low-level debug info with the profiler in every
      child.
    llo_analysis: Also set the full low-level analysis flag set in every child
      (`dump_lib.flag_env(..., llo_analysis=True)`).
    tpu_topology: The slice shape the task runs on, for example `2x2`. It picks
      the item's `execution_environments` entry by its `slice_shapes`. Empty
      matches the entries by the chip count of the config's mesh instead.
    one_tensor_core: The item may use only one TensorCore per chip. Written to
      the results as `one_tensor_core`, where the trace reader fails a role that
      was timed on, or ran a module on, another TensorCore.
    scope_measurements: Named scopes for the trace reader to time inside each
      sample, as exact names or `re:<regex>` matchers. Written to the results as
      `scope_measurements`.
    all_scopes_min_fraction: Also time every named scope that takes at least
      this fraction of the median sample, in (0, 1]. None means no discovery.
      Written to the results as `all_scopes_min_fraction` when set.
    host_inputs: Make every sample's inputs on the host, in a CPU child, and
      give every role the same host arrays. The results then hold
      `host_input_digest`, the platform-neutral digest of the timed samples'
      inputs (`baseline_lib.host_inputs_digest`), the error of every role, the
      reference included, against the float64 oracle on the host, and each
      role's outputs as `outputs_<role>.npz` in the task directory. The oracle
      is the `oracle_code` of the item that makes the inputs (the task's item,
      or `host_prep_item`), else that item's reference. Every sample's outputs
      are checked. A JAX item, or any item on one rank with `host_prep_item`.
    float64_oracle: For a PyTorch item, run its oracle (the item's
      `oracle_code`, else the reference) in a child of its own, on every
      sample's inputs, after the last role block, where `oracle_device` resolves
      to: on the CPU in float64, or on the device in float32. Each role's error
        against it is then in the results as `<role>_oracle_error`, and every
        sample's outputs are checked. PyTorch items with one rank on one host
        only. Not used with `host_prep_item`, whose oracle takes its place.
    oracle_device: The `OracleDevice` that the oracle runs on. Unset picks it
      from the dtypes of the reference's outputs, after the role blocks
      (`baseline_lib.resolve_oracle_device`). The mode that was used is in the
      results as `oracle_device`, and in each role's `OracleError.device`. A
      device oracle that runs out of memory falls back once to
      `ORACLE_DEVICE_CPU_F64` on one host, when the task has that oracle.
    device_oracle: For a JAX item, measure every role against an oracle that may
      run on the device: a child after the last role block runs it on the
      devices that the roles used, on the same inputs, in float32 at the highest
      matmul precision. With `host_inputs`, the inputs are the host-made ones,
      and an oracle that resolves to `ORACLE_DEVICE_CPU_F64` is the host child's
      float64 one. Without them the mode must be `ORACLE_DEVICE_F32_HIGHEST`.
      Every host of a multi-host task runs the oracle child on its own devices,
      with no host round trip, and the hosts keep the oracle only when it
      succeeded on every host.
    golden_path: With `host_inputs`, the baseline's goldens of the task's config
      (`baseline_lib.save_samples` format). Each candidate role's outputs are
      compared with them. Empty means no goldens.
    host_prep_item: With `host_inputs`, the JAX item that makes the host inputs
      with its input generation, and the float64 oracle with its `oracle_code`
      (else its reference), in place of the task's item. Its configs must have
      the task's config names. This lets a PyTorch item, such as a CUDA kernel
      that a JAX port is graded against, run on the port's inputs and be
      measured against the port's oracle. The task's item then must not set an
      `oracle_code` of its own that differs from it. None uses the task's item.
    public_inputs: Make the inputs from `seed` alone, so that every run makes
      the same ones. A baseline record pins its inputs and a host-prep item's
      run makes them for a record, so both need this.
    input_secret: The secret of the run that the input seed is derived from
      (`_input_seed`). Empty draws one for the task. Every task and round of a
      run gets the same secret, but each derives its own seed from it and its
      task key, so the rounds of a task do not repeat the inputs.
  """

  roles: tuple[str, ...] = input_utils.ROLES
  num_warmups: int = 3
  num_executions: int = 10
  seed: int = 0
  num_blocks: int = 2
  xparity_ulp: bool = False
  sqnr: sqnr_report_lib.SqnrOptions = dataclasses.field(
      default_factory=sqnr_report_lib.SqnrOptions
  )
  correctness_checks: tuple[str, ...] | None = None
  max_ulp: int | None = None
  sampled_check_elements: int | None = None
  output_checks: compare_lib.OutputChecks | None = None
  timing_mode: str = "module"
  timing_mode_explicit: bool = False
  role_paths: _Mapping[str, str] = dataclasses.field(default_factory=dict)
  worker_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC
  in_process: bool = False
  verbose: bool = False
  extra_env: _Mapping[str, str] = dataclasses.field(default_factory=dict)
  block_warmups: int | None = DEFAULT_BLOCK_WARMUPS
  warm_input_cache: bool = True
  dump_dir: str = ""
  dump_options: Any = None
  llo_debug_info: bool = False
  llo_analysis: bool = False
  tpu_topology: str = ""
  one_tensor_core: bool = False
  scope_measurements: tuple[str, ...] = ()
  all_scopes_min_fraction: float | None = None
  host_inputs: bool = False
  float64_oracle: bool = False
  oracle_device: xloop_item_pb2.OracleDevice = (
      xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED
  )
  device_oracle: bool = False
  golden_path: str = ""
  host_prep_item: xloop_item_pb2.XLoopItem | None = None
  public_inputs: bool = False
  input_secret: str = dataclasses.field(default="", repr=False)
  xparity: dataclasses.InitVar[bool | None] = None

  def __post_init__(self, xparity: bool | None) -> None:
    if xparity is None:
      return
    if self.xparity_ulp and not xparity:
      raise ValueError(
          "xparity=False and xparity_ulp=True disagree: xparity is the"
          " deprecated name of xparity_ulp"
      )
    # The options are frozen, so set the field the way `__init__` does.
    object.__setattr__(self, "xparity_ulp", bool(xparity))

  def later_block_warmups(self) -> int:
    """Returns the warmup samples of a role's later blocks."""
    if self.block_warmups is None:
      return self.num_warmups
    return max(0, min(self.block_warmups, self.num_warmups))


@dataclasses.dataclass(frozen=True)
class ChildSpec:
  """What one child runs: one timed block of one role.

  Attributes:
    role: The role.
    block: The block index.
    positions: Positions of the block's samples in the timed sequence.
    rewarm_samples: Warmup samples to run again before the block.
    item_path: The item file the parent wrote for this child.
    item_sha256: SHA-256 of that file, which the child checks.
    config_name: Input-generation config to run.
    trace_dir: The new directory for the block's trace.
    work_dir: The new directory for the role's modules.
    nonce: Per-task value in the separator module name.
    fingerprint_seed: Per-task seed of the fingerprints.
    keep_output_positions: Positions whose full outputs the child returns.
    num_warmups: Untimed samples.
    num_executions: Timed samples in the whole task.
    seed: Input-generation seed.
    timing_mode: `module` or `window`.
    role_path: Trusted package directory of the role, or empty.
    digest_seed: Per-task seed of the input digest.
    warmup_runs: Warmup samples to run before the block. Negative runs all
      `num_warmups`. `num_warmups` still sets the sample keys.
    inputs_only: Run only the item's input-generation code, to fill the input
      cache. `role` is then `INPUTS_CHILD`.
    host_inputs_path: The `.npz` file of the host-made inputs. A role child
      gives its code these arrays instead of the ones its generator makes. The
      host-inputs child writes the file.
    host_inputs_fds: Parent only: the sealed memory files that hold the
      host-made inputs and their keys, in place of `host_inputs_path`
      (`_seal_host_inputs`). The child inherits them and reads them before any
      code of the item runs (`read_host_input_fds`).
    host_inputs_data: Child only: the bytes of the host-made inputs and of their
      key file, read from `host_inputs_fds`. Empty without them.
    host_prep: Make the inputs on the host and run the reference in float64 on
      them, and write both next to `host_inputs_path`. `role` is then
      `HOST_INPUTS_CHILD`.
    oracle_prep: Run the oracle of the item on the inputs of
      `keep_output_positions`, and write its outputs to
      `ORACLE_OUTPUTS_FILENAME` in `work_dir`. `role` is then `ORACLE_CHILD`. A
      PyTorch oracle runs on the CPU in float64, unless `oracle_on_device`.
    oracle_on_device: With `oracle_prep`, run the oracle on the device that the
      roles use, with inputs widened to float32, at the highest matmul
      precision.
    result_limit_bytes: Parent only, never sent to the child: the most bytes the
      parent reads from the child, from `_result_limit`. 0 reads up to
      `_MAX_PAYLOAD_BYTES`.
  """

  role: str
  block: int
  positions: tuple[int, ...]
  rewarm_samples: int
  item_path: str
  item_sha256: str
  config_name: str
  trace_dir: str
  work_dir: str
  nonce: str
  fingerprint_seed: int
  keep_output_positions: tuple[int, ...]
  num_warmups: int
  num_executions: int
  seed: int
  timing_mode: str
  role_path: str = ""
  digest_seed: int = 0
  warmup_runs: int = -1
  inputs_only: bool = False
  host_inputs_path: str = ""
  host_inputs_fds: tuple[int, ...] = ()
  host_inputs_data: tuple[bytes, ...] = dataclasses.field(
      default=(), repr=False, compare=False
  )
  host_prep: bool = False
  oracle_prep: bool = False
  oracle_on_device: bool = False
  result_limit_bytes: int = 0

  def argv(self, result_fd: int, secrets_fd: int) -> list[str]:
    """Returns the flags of `xloop_worker_main --child` for this child.

    The per-task secrets (`nonce`, `fingerprint_seed`, `keep_output_positions`,
    `digest_seed` and the input `seed`) are not flags, because any process of
    the host can read a command line. The child reads them from `secrets_fd`,
    an inherited file that holds `secrets_payload()`. The host-made inputs
    come as inherited descriptors when the parent sealed them.

    Args:
      result_fd: The write end of the result pipe.
      secrets_fd: The inherited file of the secrets.

    Returns:
      The flags.
    """
    flags = [
        "--child",
        f"--item_path={self.item_path}",
        f"--item_sha256={self.item_sha256}",
        f"--config_name={self.config_name}",
        f"--roles={self.role}",
        f"--block={self.block}",
        f"--positions={','.join(str(p) for p in self.positions)}",
        f"--rewarm_samples={self.rewarm_samples}",
        f"--trace_dir={self.trace_dir}",
        f"--work_dir={self.work_dir}",
        f"--num_warmups={self.num_warmups}",
        f"--num_executions={self.num_executions}",
        f"--timing_mode={self.timing_mode}",
        f"--warmup_runs={self.warmup_runs}",
        f"--inputs_only={str(self.inputs_only).lower()}",
        f"--result_fd={result_fd}",
        f"--secrets_fd={secrets_fd}",
    ]
    if self.role_path:
      flags.append(f"--role_path={self.role}={self.role_path}")
    if self.host_inputs_fds:
      inputs_fd, keys_fd = self.host_inputs_fds
      flags.append(f"--host_inputs_fd={inputs_fd}")
      flags.append(f"--host_input_keys_fd={keys_fd}")
    elif self.host_inputs_path:
      flags.append(f"--host_inputs_path={self.host_inputs_path}")
    if self.host_prep:
      flags.append("--host_prep=true")
    if self.oracle_prep:
      flags.append("--oracle_prep=true")
    if self.oracle_on_device:
      flags.append("--oracle_on_device=true")
    return flags

  def secrets_payload(self) -> bytes:
    """Returns the JSON of the secrets that `argv` leaves out.

    It also holds the process ID of this process, which the child checks is
    its parent: see `die_with_parent`.
    """
    return json.dumps({
        "nonce": self.nonce,
        "fingerprint_seed": self.fingerprint_seed,
        "keep_output_positions": list(self.keep_output_positions),
        "digest_seed": self.digest_seed,
        "seed": self.seed,
        "parent_pid": os.getpid(),
    }).encode("utf-8")


@dataclasses.dataclass(frozen=True)
class ChildSecrets:
  """The per-task values that a child gets from its secrets file.

  Attributes:
    nonce: See `ChildSpec`.
    fingerprint_seed: See `ChildSpec`.
    keep_output_positions: See `ChildSpec`.
    digest_seed: See `ChildSpec`.
    parent_pid: The process ID of the process that started the child.
    seed: The input-generation seed (`ChildSpec.seed`).
  """

  nonce: str
  fingerprint_seed: int
  keep_output_positions: tuple[int, ...]
  digest_seed: int
  parent_pid: int
  seed: int = 0


def _is_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool)


def read_child_secrets(fd: int) -> ChildSecrets:
  """Reads the secrets file of a child, and closes it.

  A child calls this before it loads any code of the item, so that the item
  cannot read the file, and no later code can find the descriptor open.

  Args:
    fd: The inherited file, from `--secrets_fd`.

  Returns:
    The secrets.

  Raises:
    ValueError: If the file does not hold the secrets.
  """
  with os.fdopen(fd, "rb") as f:
    f.seek(0)
    data = f.read()
  try:
    values = json.loads(data)
  except ValueError as e:
    raise ValueError("the secrets file is not JSON") from e
  if not isinstance(values, dict):
    raise ValueError("the secrets file does not hold an object")
  nonce = values.get("nonce")
  positions = values.get("keep_output_positions")
  if (
      not isinstance(nonce, str)
      or not re.fullmatch(r"[A-Za-z0-9_]*", nonce)
      or not _is_int(values.get("fingerprint_seed"))
      or not _is_int(values.get("digest_seed"))
      or not isinstance(positions, list)
      or not all(_is_int(p) and p >= 0 for p in positions)
      or not _is_int(values.get("parent_pid"))
      or values["parent_pid"] < 1
      or not _is_int(values.get("seed", 0))
  ):
    raise ValueError(f"the secrets file has bad values: {sorted(values)}")
  return ChildSecrets(
      nonce=nonce,
      fingerprint_seed=values["fingerprint_seed"],
      keep_output_positions=tuple(positions),
      digest_seed=values["digest_seed"],
      parent_pid=values["parent_pid"],
      seed=values.get("seed", 0),
  )


def _child_secrets_file(spec: ChildSpec) -> Any:
  """Returns an unnamed file that holds the secrets of a child, at offset 0.

  The file has no name on disk, so the child gets it only as an inherited
  descriptor. The caller closes it once the child has started.

  Args:
    spec: The child's spec.

  Returns:
    The open binary file.
  """
  secrets_file = tempfile.TemporaryFile()
  try:
    secrets_file.write(spec.secrets_payload())
    secrets_file.flush()
    secrets_file.seek(0)
  except BaseException:
    secrets_file.close()
    raise
  return secrets_file


def _optional_module(name: str) -> Any:
  """Imports a sibling engine module that may not be installed, or None."""
  try:
    return importlib.import_module(f"{__package__}.{name}")
  except ImportError:
    return None


def _safe_write(path: str, data: bytes) -> None:
  """Writes `data` to `path` without following a symlink at `path`.

  Args:
    path: Destination file.
    data: Contents.

  Raises:
    OSError: If `path` is a symlink or cannot be written.
  """
  flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC
  flags |= getattr(os, "O_NOFOLLOW", 0)
  fd = os.open(path, flags, 0o644)
  with os.fdopen(fd, "wb") as f:
    f.write(data)


@contextlib.contextmanager
def _prepend_sys_path(*paths: str) -> _Iterator[None]:
  """Puts paths first on `sys.path` for the duration of the block.

  Args:
    *paths: The paths, the first one first on `sys.path`. Empty paths are
      skipped.

  Yields:
    None. On exit, each path leaves `sys.path` once, also after an error. A
    path that the item's code already removed is skipped.
  """
  added = [path for path in paths if path]
  for path in reversed(added):
    sys.path.insert(0, path)
  try:
    yield
  finally:
    for path in added:
      try:
        sys.path.remove(path)
      except ValueError:
        pass  # The item's code removed it itself.


@dataclasses.dataclass(frozen=True)
class _AuxiliaryChildPaths:
  """The paths of an auxiliary child (`_stage_auxiliary_child`).

  Attributes:
    child_dir: The child's directory.
    item_path: The item file that the child reads.
    trace_dir: The trace directory of its spec, which it does not use.
    work_dir: Its work directory.
    tmp_dir: Its private temporary directory.
  """

  child_dir: str
  item_path: str
  trace_dir: str
  work_dir: str
  tmp_dir: str


def _stage_auxiliary_child(
    children_dir: str, name: str, item_bytes: bytes
) -> _AuxiliaryChildPaths:
  """Makes the directories of an auxiliary child new and writes its item.

  An auxiliary child (host inputs, an oracle or the input cache) runs no
  timed block, so its trace directory is not made.

  Args:
    children_dir: The task's children directory.
    name: The child's directory name under `children_dir`.
    item_bytes: The serialized item file.

  Returns:
    The child's paths.
  """
  child_dir = os.path.join(children_dir, name)
  paths = _AuxiliaryChildPaths(
      child_dir=child_dir,
      item_path=os.path.join(child_dir, "item.pb"),
      trace_dir=os.path.join(child_dir, "unused_trace"),
      work_dir=os.path.join(child_dir, "work"),
      tmp_dir=os.path.join(child_dir, "tmp"),
  )
  _reset_dir(paths.child_dir)
  _reset_dir(paths.work_dir)
  _reset_dir(paths.tmp_dir)
  _safe_write(paths.item_path, item_bytes)
  return paths


def _write_module(work_dir: str, module_name: str, source: str) -> str:
  """Writes `source` to the file implied by a dotted module name.

  Args:
    work_dir: Root of the importable tree.
    module_name: Dotted module name, e.g. `pkg.sub.mod`.
    source: Module source text.

  Returns:
    Path to the written file.

  Raises:
    ValueError: If `module_name` is not a valid dotted Python module name, or
      if the file would land outside `work_dir`.
  """
  parts = module_name.split(".")
  for part in parts:
    if not part.isidentifier() or keyword.iskeyword(part):
      raise ValueError(
          f"auxiliary module name {module_name!r} is not a dotted Python"
          " module name"
      )
  # `pkg.__init__` is the `__init__.py` of package `pkg`, in either order with
  # the package's other modules. `__init__` names no package and no top-level
  # module.
  if "__init__" in parts[:-1] or parts == ["__init__"]:
    raise ValueError(
        f"auxiliary module name {module_name!r} has __init__ other than as"
        " the last part of a package"
    )
  root = os.path.realpath(work_dir)
  # Resolved with the suffix, so that a symlink at the file itself is seen.
  target = os.path.realpath(os.path.join(work_dir, *parts[:-1], parts[-1]))
  target_file = os.path.realpath(
      os.path.join(work_dir, *parts[:-1], f"{parts[-1]}.py")
  )
  for path in (target, target_file):
    if os.path.commonpath([root, path]) != root:
      raise ValueError(
          f"auxiliary module {module_name!r} resolves outside {work_dir!r}"
      )
  directory = os.path.join(work_dir, *parts[:-1])
  os.makedirs(directory, exist_ok=True)
  # Make every intermediate directory a package.
  for depth in range(len(parts) - 1):
    init_path = os.path.join(work_dir, *parts[: depth + 1], "__init__.py")
    if not os.path.lexists(init_path):
      _safe_write(init_path, b"")
  path = os.path.join(directory, f"{parts[-1]}.py")
  _safe_write(path, source.encode("utf-8"))
  return path


def _load_module_from_path(path: str, module_name: str) -> types.ModuleType:
  """Imports a module from an explicit file path.

  Args:
    path: File to load.
    module_name: Name to register it under.

  Returns:
    The imported module.

  Raises:
    WorkerError: If the module cannot be loaded or executed.
  """
  spec = importlib.util.spec_from_file_location(module_name, path)
  if spec is None or spec.loader is None:
    raise WorkerError(f"cannot load {module_name} from {path}")
  module = importlib.util.module_from_spec(spec)
  sys.modules[module_name] = module
  try:
    spec.loader.exec_module(module)
  except Exception as e:
    raise WorkerError(f"{module_name} raised during import: {e}") from e
  return module


def _materialize_role(
    item: xloop_item_pb2.XLoopItem, role: str, work_dir: str
) -> types.ModuleType:
  """Writes a role's code plus its auxiliary modules, then imports it."""
  for name, source in input_utils.auxiliary_modules_for_role(
      item, role
  ).items():
    _write_module(work_dir, name, source)
  path = os.path.join(work_dir, f"{role}_code.py")
  _safe_write(path, input_utils.code_for_role(item, role).encode("utf-8"))
  return _load_module_from_path(path, f"xloop_{role}_code")


def _materialize_oracle(
    item: xloop_item_pb2.XLoopItem, work_dir: str
) -> types.ModuleType:
  """Imports the float64 oracle: `oracle_code`, else the reference's code.

  The oracle code may import the reference's auxiliary modules, which are
  written next to it.

  Args:
    item: The item.
    work_dir: The child's work directory.

  Returns:
    The oracle module.
  """
  if not item.HasField("oracle_code"):
    return _materialize_role(item, input_utils.REFERENCE_ROLE, work_dir)
  for name, source in input_utils.auxiliary_modules_for_role(
      item, input_utils.REFERENCE_ROLE
  ).items():
    _write_module(work_dir, name, source)
  path = os.path.join(work_dir, "oracle_code.py")
  _safe_write(path, item.oracle_code.encode("utf-8"))
  return _load_module_from_path(path, "xloop_oracle_code")


def _reference_model_identifier(
    item: xloop_item_pb2.XLoopItem, work_dir: str
) -> Any:
  """Returns the reference's model identifier, for a candidate's weights.

  A torch candidate gets the reference weights by building the reference
  under the weight seed in its own process. The reference code goes to a
  directory of its own, which is on the import path only while it loads.

  The candidate's modules are already imported, and an auxiliary module of
  the candidate may have the name of one of the reference. So every module
  name of any role's auxiliary modules is taken out of `sys.modules` while
  the reference loads, and put back afterwards. The reference then imports
  its own `reference_auxiliary_modules`, and the candidate keeps its own.

  Args:
    item: The item.
    work_dir: The child's work directory.

  Returns:
    What the reference's `get_model_identifier()` returns, or None if the item
    has no reference code.
  """
  role = input_utils.REFERENCE_ROLE
  if not input_utils.code_for_role(item, role):
    return None
  directory = os.path.join(work_dir, "reference_weights")
  os.makedirs(directory, exist_ok=True)
  module_name = "xloop_reference_weights_code"
  isolated = {module_name}
  for other_role in input_utils.ROLES:
    for name in input_utils.auxiliary_modules_for_role(item, other_role):
      parts = name.split(".")
      isolated.update(".".join(parts[: i + 1]) for i in range(len(parts)))
  saved = {name: sys.modules.pop(name) for name in isolated & set(sys.modules)}
  before = set(sys.modules)
  real_directory = os.path.realpath(directory)
  try:
    with _prepend_sys_path(directory):
      for name, source in input_utils.auxiliary_modules_for_role(
          item, role
      ).items():
        _write_module(directory, name, source)
      path = os.path.join(directory, f"{role}_code.py")
      _safe_write(path, input_utils.code_for_role(item, role).encode("utf-8"))
      module = _load_module_from_path(path, module_name)
      return _required_attr(module, "get_model_identifier")
  finally:
    for name in set(sys.modules) - before:
      locations = map(os.path.realpath, _module_locations(sys.modules[name]))
      if name in isolated or any(
          os.path.commonpath([real_directory, location]) == real_directory
          for location in locations
      ):
        del sys.modules[name]
    for name in isolated:
      sys.modules.pop(name, None)
    sys.modules.update(saved)


def _materialize_input_generation(
    config: xloop_item_pb2.InputGenerationConfig, work_dir: str
) -> types.ModuleType:
  """Writes and imports an input-generation config's code."""
  for name, source in config.auxiliary_modules.modules.items():
    _write_module(work_dir, name, source)
  path = os.path.join(work_dir, "input_generation_code.py")
  _safe_write(path, config.input_generation_code.encode("utf-8"))
  return _load_module_from_path(path, "xloop_input_generation_code")


def _required_attr(module: types.ModuleType, name: str) -> Any:
  """Calls a required module-level factory and returns its result.

  Args:
    module: Module to read.
    name: Attribute name.

  Returns:
    What the factory returns.

  Raises:
    WorkerError: If the attribute is missing or not callable.
  """
  fn = getattr(module, name, None)
  if fn is None:
    raise WorkerError(
        f"{module.__name__} must define {name}(); see the XLoopItem module"
        " contract"
    )
  if not callable(fn):
    raise WorkerError(f"{module.__name__}.{name} is not callable")
  return fn()


def _optional_float(module: types.ModuleType, name: str) -> float | None:
  fn: Any = getattr(module, name, None)
  if fn is None or not callable(fn):
    return None
  value: Any = fn()
  return None if value is None else float(value)


def select_config(
    item: xloop_item_pb2.XLoopItem, config_name: str
) -> tuple[str, xloop_item_pb2.InputGenerationConfig]:
  """Picks the input-generation config to run.

  Args:
    item: Item being executed.
    config_name: Requested name, or empty for the first in sorted order.

  Returns:
    The chosen `(name, config)`.

  Raises:
    WorkerError: If the item has no configs, or the named one is absent.
  """
  configs = dict(item.input_generation_configs)
  if not configs:
    raise WorkerError(
        f"item {item.name!r} declares no input_generation_configs"
    )
  if not config_name:
    # Sorted rather than arbitrary, so repeated runs pick the same one.
    config_name = sorted(configs)[0]
  if config_name not in configs:
    raise WorkerError(
        f"item {item.name!r} has no input-generation config"
        f" {config_name!r}; available: {sorted(configs)}"
    )
  return config_name, configs[config_name]


# ----------------------------------------------------------------------------
# Pipe protocol.


def _encode_leaf(leaf: Any) -> tuple[np.ndarray, str]:
  """Returns a host leaf as a NumPy array plus its ml_dtypes name, if any.

  Args:
    leaf: An array, a `(bits, dtype_name)` or `(dtype_name, array)` pair, or a
      mapping with the keys `bits` and `dtype`.

  Returns:
    An array of a native NumPy dtype, and the name of the real dtype when the
    array holds its bits, else an empty string.
  """
  dtype_name = ""
  if isinstance(leaf, _Mapping):
    array, dtype_name = np.asarray(leaf["bits"]), str(leaf["dtype"])
  elif isinstance(leaf, (tuple, list)) and len(leaf) == 2:
    if isinstance(leaf[1], str):
      array, dtype_name = np.asarray(leaf[0]), leaf[1]
    elif isinstance(leaf[0], str):
      array, dtype_name = np.asarray(leaf[1]), leaf[0]
    else:
      array = np.asarray(leaf)
  else:
    array = np.asarray(leaf)
  if dtype_name == array.dtype.name:
    dtype_name = ""
  if not dtype_name and compare_lib.needs_bit_view(array.dtype):
    dtype_name = array.dtype.name
    array = compare_lib.bit_view(array)
  return array, dtype_name


def _jsonable(value: Any) -> Any:
  """Converts NumPy values in a nested structure to plain Python values."""
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  if isinstance(value, _Mapping):
    return {str(k): _jsonable(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_jsonable(v) for v in value]
  return value


def encode_payload(
    header: _Mapping[str, Any], arrays: _Sequence[np.ndarray]
) -> bytes:
  """Serializes a child's result: a JSON header and NumPy arrays.

  Args:
    header: JSON-serializable values.
    arrays: Arrays of native NumPy dtypes.

  Returns:
    The frames, concatenated.
  """
  frames = [json.dumps(dict(header, num_arrays=len(arrays))).encode("utf-8")]
  for array in arrays:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    frames.append(buffer.getvalue())
  return b"".join(_FRAME_LENGTH.pack(len(f)) + f for f in frames)


def decode_payload(data: bytes) -> tuple[dict[str, Any], list[np.ndarray]]:
  """Parses what `encode_payload` wrote. Never unpickles anything.

  Args:
    data: The bytes read from the pipe.

  Returns:
    The header and the arrays.

  Raises:
    WorkerError: If the data is truncated or malformed, or if a frame is not a
      plain `.npy` array (an `.npz` archive or a pickled object, for example).
  """
  frames: list[bytes] = []
  offset = 0
  while offset < len(data):
    if offset + _FRAME_LENGTH.size > len(data):
      raise WorkerError("truncated result frame header")
    (length,) = _FRAME_LENGTH.unpack_from(data, offset)
    offset += _FRAME_LENGTH.size
    if offset + length > len(data):
      raise WorkerError("truncated result frame")
    frames.append(data[offset : offset + length])
    offset += length
  if not frames:
    raise WorkerError("empty result")
  try:
    header = json.loads(frames[0].decode("utf-8"))
  except (UnicodeDecodeError, ValueError, RecursionError) as e:
    raise WorkerError(f"malformed result header: {e}") from e
  if not isinstance(header, dict):
    raise WorkerError("malformed result header")
  if header.get("num_arrays") != len(frames) - 1:
    raise WorkerError("result array count does not match its header")
  arrays = []
  for index, frame in enumerate(frames[1:]):
    buffer = io.BytesIO(frame)
    try:
      # `read_array` reads one `.npy` array only: never a ZIP archive.
      array = np.lib.format.read_array(buffer, allow_pickle=False)
    except (ValueError, EOFError, OSError, TypeError) as e:
      raise WorkerError(f"malformed result array {index}: {e}") from e
    if buffer.tell() != len(frame):
      raise WorkerError(f"result array {index} has trailing bytes")
    arrays.append(array)
  return header, arrays


def _write_all(fd: int, data: bytes) -> None:
  view = memoryview(data)
  while view:
    written = os.write(fd, view)
    view = view[written:]


def _read_until_eof(
    fd: int, deadline: float, limit: int | None = None
) -> bytes:
  """Reads a pipe until every writer closes it, or raises at the deadline.

  Args:
    fd: Read end of the pipe.
    deadline: `time.monotonic()` value to give up at.
    limit: The most bytes to read. None reads up to `_MAX_PAYLOAD_BYTES`.

  Returns:
    Everything read.

  Raises:
    TimeoutError: At the deadline.
    WorkerError: If the writers send more than `limit` bytes.
  """
  if limit is None:
    limit = _MAX_PAYLOAD_BYTES
  chunks: list[bytes] = []
  total = 0
  with selectors.DefaultSelector() as selector:
    selector.register(fd, selectors.EVENT_READ)
    while True:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise TimeoutError("no result before the deadline")
      if not selector.select(remaining):
        continue
      chunk = os.read(fd, _READ_CHUNK_BYTES)
      if not chunk:
        return b"".join(chunks)
      total += len(chunk)
      if total > limit:
        raise WorkerError(f"the child sent more than {limit} bytes of result")
      chunks.append(chunk)


# ----------------------------------------------------------------------------
# Child side.


def _framework_lib(kernel_type: int) -> Any:
  """Imports the measurement library for an item's framework.

  A PyTorch item runs on a CUDA GPU through `eval_torch_cuda_lib` when the
  engine's environment sets `XLOOP_TORCH_RUNTIME=cuda`, and on a TPU (or the
  CPU test runtime) through `eval_torch_tpu_lib` otherwise.

  Args:
    kernel_type: The item's `xloop_item_pb2.KernelType`.

  Returns:
    The library module.

  Raises:
    WorkerError: If the library for the item is not installed.
  """
  if kernel_type == xloop_item_pb2.KernelType.TORCH:
    on_cuda = os.environ.get(_TORCH_RUNTIME_ENV) == _TORCH_CUDA_RUNTIME
    name = "eval_torch_cuda_lib" if on_cuda else "eval_torch_tpu_lib"
    lib = _optional_module(name)
    if lib is None:
      raise WorkerError(
          f"the item is a torch item, but {name} is not installed"
      )
    return lib
  # Imported here rather than at module scope: the parent must stay free of
  # JAX.
  from xprof.xloop import eval_jax_lib  # pylint: disable=g-import-not-at-top

  return eval_jax_lib


def _load_child_item(spec: ChildSpec) -> xloop_item_pb2.XLoopItem:
  """Reads the item file and checks it is the one the parent wrote."""
  with open(spec.item_path, "rb") as f:
    data = f.read()
  digest = hashlib.sha256(data).hexdigest()
  if digest != spec.item_sha256:
    raise WorkerError(
        f"item file {spec.item_path} changed after the engine wrote it"
    )
  batch = xloop_item_pb2.XLoopItems()
  batch.ParseFromString(data)
  if len(batch.items) != 1:
    raise WorkerError(f"expected one item, found {len(batch.items)}")
  return batch.items[0]


def _call_input_generator(
    input_generator: Any, key: Any, sample_index: int
) -> Any:
  """Calls an input generator, passing `sample_index` when it takes it."""
  try:
    parameters = inspect.signature(input_generator).parameters
  except (TypeError, ValueError):
    parameters = {}
  if "sample_index" in parameters:
    return input_generator(key, sample_index=sample_index)
  return input_generator(key)


def _sha256_host_leaves(treedef: str, leaves: _Sequence[Any]) -> str:
  """Hashes a structure description and its host leaves."""
  digest = hashlib.sha256(treedef.encode("utf-8"))
  for leaf in leaves:
    array, dtype_name = _encode_leaf(leaf)
    array = np.ascontiguousarray(array)
    digest.update(f"{array.dtype}|{dtype_name}|{array.shape}".encode("utf-8"))
    digest.update(array.tobytes())
  return digest.hexdigest()


def _run_block_with_profile(
    lib: Any,
    spec: ChildSpec,
    func: Any,
    input_generator: Any,
    warmup_keys: _Sequence[Any],
    actual_keys: _Sequence[Any],
) -> dict[str, Any]:
  """Times one block with `lib.profile`, for libraries without blocks.

  This path returns the full outputs of every sample of the block, because it
  has no fingerprints.

  Args:
    lib: The measurement library.
    spec: The child's spec.
    func: The callable under test.
    input_generator: The input generator.
    warmup_keys: Keys of the warmup samples.
    actual_keys: Keys of every timed sample of the task.

  Returns:
    The keys that `run_role_block` returns.
  """
  keys = [actual_keys[p] for p in spec.positions]
  profiled = lib.profile(
      func,
      input_generator,
      warmup_keys,
      keys,
      list(range(len(warmup_keys))),
      list(spec.positions),
      profile_subdir=spec.trace_dir,
      config_name=spec.config_name,
  )
  outputs = lib.host_output_leaves(profiled.outputs)
  input_sha256 = []
  for position, key in zip(spec.positions, keys):
    [(treedef, leaves)] = lib.host_output_leaves(
        [_call_input_generator(input_generator, key, position)]
    )
    input_sha256.append(_sha256_host_leaves(str(treedef), leaves))
  traces = sorted(harness_utils.trace_files(spec.trace_dir))
  return {
      "per_sample_sec": list(profiled.per_sample_sec),
      "active_sec": profiled.active_sec,
      "warmup_sec": profiled.warmup_sec,
      "compilation_sec": profiled.compilation_sec,
      "module_name": profiled.module_name,
      "separator_module": "",
      "fingerprints": [],
      "kept_outputs": {
          position: leaves
          for position, (_, leaves) in zip(spec.positions, outputs)
      },
      "output_treedefs": {
          position: str(treedef)
          for position, (treedef, _) in zip(spec.positions, outputs)
      },
      "trace_path": traces[0] if len(traces) == 1 else "",
      "input_sha256": input_sha256,
      "skip_jit": bool(getattr(func, "skip_jit", False)),
      "compile_mode": "",
  }


def _run_block(
    lib: Any,
    spec: ChildSpec,
    func: Any,
    input_generator: Any,
    warmup_keys: _Sequence[Any],
    actual_keys: _Sequence[Any],
    input_options: Any = None,
    mesh: Any = None,
    item_hooks: _Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Times one block with the library's `run_role_block`, or a fallback.

  Args:
    lib: The measurement library.
    spec: The child's spec.
    func: The callable under test.
    input_generator: The input generator.
    warmup_keys: Keys of the warmup samples.
    actual_keys: Keys of every timed sample of the task.
    input_options: The item's `InputOptions`, for a library that takes them.
    mesh: The item's `jax.sharding.Mesh`, or None.
    item_hooks: The global names of the executed input generation code, for a
      library that reads the item's hooks from them.

  Returns:
    The keys that `run_role_block` returns.
  """
  run_role_block = getattr(lib, "run_role_block", None)
  if run_role_block is None:
    return _run_block_with_profile(
        lib, spec, func, input_generator, warmup_keys, actual_keys
    )
  extra: dict[str, Any] = {}
  if input_options is not None:
    extra["input_options"] = input_options
  if "digest_seed" in inspect.signature(run_role_block).parameters:
    extra["digest_seed"] = spec.digest_seed
  # No `work_dir`: that is the child's current directory, where role code
  # would find the PyTorch separator file and the nonce in its name. The
  # library then writes the file into a private temporary directory.
  if mesh is not None:
    extra["mesh"] = mesh
  if item_hooks is not None:
    extra.update(_supported_kwargs(run_role_block, item_hooks=item_hooks))
  return dict(
      run_role_block(
          spec.role,
          func,
          input_generator,
          warmup_keys,
          actual_keys,
          list(spec.positions),
          config_name=spec.config_name,
          trace_dir=spec.trace_dir,
          timing_mode=spec.timing_mode,
          nonce=spec.nonce,
          fingerprint_seed=spec.fingerprint_seed,
          keep_output_positions=list(spec.keep_output_positions),
          num_warmups=(
              spec.num_warmups if spec.warmup_runs < 0 else spec.warmup_runs
          ),
          rewarm_samples=spec.rewarm_samples,
          **extra,
      )
  )


def _env_changes(
    before: _Mapping[str, str], after: _Mapping[str, str]
) -> list[str]:
  """Names the variables that a child's role code changed.

  Args:
    before: The environment before the role code was imported.
    after: The environment after the block ran.

  Returns:
    One entry per added, removed or changed variable that is not allowed to
    change, sorted.
  """
  changes = []
  for name in sorted(set(before) | set(after)):
    old, new = before.get(name), after.get(name)
    if old == new:
      continue
    if old is None and name in _ENV_RUNTIME_ADDED:
      continue
    if name in _ENV_FLAG_LISTS and _only_runtime_flags_appended(old, new):
      continue
    if old is None:
      changes.append(f"{name} added")
    elif new is None:
      changes.append(f"{name} removed")
    else:
      changes.append(f"{name} changed")
  return changes


def _only_runtime_flags_appended(old: str | None, new: str | None) -> bool:
  """Whether a flag list only gained the flags a runtime appends by itself.

  The lists are compared in order, duplicates included: a later flag overrides
  an earlier one, so moving or repeating a flag is a change.

  Args:
    old: The value before the role code ran, or None if unset.
    new: The value after the block ran, or None if unset.

  Returns:
    True if `new` is `old` followed only by flags of
    `_LIBTPU_ARGS_ALLOWED_ADDITIONS`. False otherwise, and when either value
    cannot be split like a shell command line.
  """
  if new is None:
    return False
  try:
    old_flags = shlex.split(old or "")
    new_flags = shlex.split(new)
  except ValueError:
    return False
  if new_flags[: len(old_flags)] != old_flags:
    return False
  return all(
      flag in _LIBTPU_ARGS_ALLOWED_ADDITIONS
      for flag in new_flags[len(old_flags) :]
  )


# The note of a task that ran in window mode because the reference role sets
# `skip_jit` or `whole_call_timing`.
WINDOW_MODE_FOR_SKIP_JIT_NOTE = "window mode selected: skip_jit role"

# Child header keys that ask for window mode: the role times a whole call that
# may run several modules. Only the header of `_timing_mode_role` counts, so a
# candidate cannot choose how it is timed.
_WINDOW_MODE_HEADER_KEYS = ("skip_jit", "whole_call_timing")


def _timing_mode_role(roles: _Sequence[str]) -> str:
  """Returns the role whose header may switch module mode to window mode.

  Args:
    roles: The task's roles, in order.

  Returns:
    The reference role. In a task without one, the optimized role, so that a
    candidate still cannot choose: the same role as `_baseline_role`. A task
    with one role returns that role.
  """
  return _baseline_role(roles) or roles[0]


def _timing_mode_attributes(header: _Mapping[str, Any]) -> frozenset[str]:
  """Returns the `_WINDOW_MODE_HEADER_KEYS` that a child header sets."""
  return frozenset(key for key in _WINDOW_MODE_HEADER_KEYS if header.get(key))


# The note of a PyTorch task that ran in window mode because the user did not
# choose a timing mode. PyTorch roles are only timed by windows.
WINDOW_MODE_FOR_TORCH_NOTE = "window mode selected: PyTorch item"

# The note of a multi-host task that ran in window mode because the user did
# not choose a timing mode. Only windows can be merged over hosts.
WINDOW_MODE_FOR_MULTIHOST_NOTE = "window mode selected: multi-host run"

# The note of a task whose config declares a mesh and that ran in window mode
# because the user did not choose a timing mode.
WINDOW_MODE_FOR_MESH_NOTE = "window mode selected: mesh item"


class _SwitchToWindowMode(Exception):  # pylint: disable=g-bad-exception-name
  """The reference asked for window mode in automatic module mode."""


def _import_runtimes(item: xloop_item_pb2.XLoopItem, role: str) -> None:
  """Imports the frameworks that the role's code will start, before it runs.

  A framework sets environment variables when it is imported or starts its
  TPU runtime (JAX's TPU start-up sets `TPU_ML_PLATFORM`, `GRPC_VERBOSITY`
  and others). The child takes its environment snapshot after this, so that
  only the role code's own changes are reported. A PyTorch item that calls a
  JAX kernel imports JAX here when its role source imports it.

  Args:
    item: The item.
    role: The role this child runs.
  """
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    return  # The JAX library imported JAX already.
  sources = [input_utils.code_for_role(item, role)]
  sources.extend(input_utils.auxiliary_modules_for_role(item, role).values())
  if any(_IMPORTS_JAX_RE.search(source) for source in sources):
    importlib.import_module("jax")


def _mesh_lib() -> Any:
  """Imports `mesh_lib`, which needs JAX. Only a JAX child calls this."""
  from xprof.xloop import mesh_lib  # pylint: disable=g-import-not-at-top

  return mesh_lib


def _child_mesh(
    item: xloop_item_pb2.XLoopItem,
    config: xloop_item_pb2.InputGenerationConfig,
    input_module: types.ModuleType,
) -> Any:
  """Builds the mesh that a JAX config declares, over the devices of the run.

  The declaration comes from `InputGenerationConfig.mesh` and the mesh hooks
  of the input generation code (see `mesh_lib.resolve`).

  Args:
    item: The item.
    config: The input-generation config of the task.
    input_module: The executed input generation code.

  Returns:
    The `jax.sharding.Mesh`, or None for a PyTorch item or a config without a
    mesh.

  Raises:
    WorkerError: If the mesh is not valid or does not use exactly the devices
      of the run. The message starts with `USER_ERROR:`.
  """
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    return None
  mesh_lib = _mesh_lib()
  try:
    mesh = mesh_lib.mesh_for_config(
        config.mesh if config.HasField("mesh") else None,
        vars(input_module),
    )
  except mesh_lib.MeshError as e:
    raise WorkerError(f"USER_ERROR: {e}") from e
  if mesh is None and _jax_process_count() > 1:
    raise WorkerError(
        "USER_ERROR: a multi-host run needs a mesh over the devices of every"
        " host. Set InputGenerationConfig.mesh, or run without --multihost."
    )
  return mesh


def _jax_process_count() -> int:
  """Returns the number of JAX processes of the run.

  Only a JAX child calls it.
  """
  return int(_framework_lib(xloop_item_pb2.KernelType.JAX).process_count())


def _mesh_context(mesh: Any) -> contextlib.AbstractContextManager[Any]:
  """Returns `jax.set_mesh(mesh)`, or a context that does nothing for None."""
  if mesh is None:
    return contextlib.nullcontext()
  return _framework_lib(xloop_item_pb2.KernelType.JAX).mesh_context(mesh)


def _with_mesh_inputs(
    item: xloop_item_pb2.XLoopItem,
    mesh: Any,
    input_module: types.ModuleType,
    input_generator: Any,
) -> Any:
  """Returns the input generator that a child times with.

  Args:
    item: The item.
    mesh: The mesh from `_child_mesh`, or None.
    input_module: The executed input generation code.
    input_generator: What `get_input_generator()` returned.

  Returns:
    For a JAX item with a mesh, a generator that places the inputs that
    `get_input_shardings()` names. For a JAX item without a mesh, on a run of
    more than one device, a generator that rejects inputs placed on several
    devices. Else `input_generator` itself.
  """
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH or not callable(
      input_generator
  ):
    return input_generator
  return _mesh_lib().inputs_for_mesh(mesh, vars(input_module), input_generator)


def _child_block(spec: ChildSpec, arrays: list[np.ndarray]) -> dict[str, Any]:
  """Runs one block in this process and returns the header to send.

  Args:
    spec: What to run.
    arrays: Receives the arrays of the kept outputs, in header order.

  Returns:
    The JSON-serializable header.

  Raises:
    WorkerError: If the item's `get_init_inputs` is not a function.
  """
  phases: dict[str, float] = {}
  mark = time.perf_counter()

  def lap(name: str) -> None:
    nonlocal mark
    now = time.perf_counter()
    phases[name] = phases.get(name, 0.0) + now - mark
    mark = now

  item = _load_child_item(spec)
  _, config = select_config(item, spec.config_name)
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    # A multi-host child joins the JAX run of every host before JAX starts.
    _mesh_lib().initialize_distributed()
  lib = _framework_lib(item.kernel_type)
  lap("engine_import")
  if spec.oracle_prep and not spec.oracle_on_device:
    # The oracle runs on the CPU, so the accelerator backend never starts.
    return _torch_oracle_child_header(spec, item, lib, config, phases)
  # Starts the backend before any code from the item runs, so the item cannot
  # change how the backend starts.
  environment = lib.describe_environment()
  cores_per_device = _cores_per_device(item)
  lap("backend_start")
  if spec.oracle_prep:
    if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
      return _torch_oracle_child_header(
          spec, item, lib, config, phases, on_device=True
      )
    return _device_oracle_child_header(spec, item, lib, config, phases)
  if spec.inputs_only:
    return _inputs_child_header(spec, item, lib, config, phases, environment)
  if spec.host_prep:
    return _host_prep_child_header(spec, item, lib, config, phases, environment)
  _import_runtimes(item, spec.role)
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    # Before the environment snapshot, like the frameworks themselves.
    _mesh_lib()
  lap("framework_import")
  env_before = dict(os.environ)
  with _prepend_sys_path(spec.role_path, spec.work_dir):
    input_module = _materialize_input_generation(config, spec.work_dir)
    mesh = _child_mesh(item, config, input_module)
    with _mesh_context(mesh):
      input_generator = _input_generator(item, lib, input_module)
    input_generator = _with_mesh_inputs(
        item, mesh, input_module, input_generator
    )
    if (
        _has_host_inputs(spec)
        and item.kernel_type == xloop_item_pb2.KernelType.TORCH
    ):
      warmup_seeds, timed_seeds = lib.sample_keys(
          spec.seed, spec.num_warmups, spec.num_executions
      )
      input_generator = _torch_host_input_generator(
          input_generator,
          spec,
          [*warmup_seeds, *timed_seeds],
      )
    elif _has_host_inputs(spec):
      input_generator = _host_input_generator(input_generator, spec)
    get_init_inputs: Any = getattr(input_module, "get_init_inputs", None)
    if get_init_inputs is not None and not callable(get_init_inputs):
      raise WorkerError("get_init_inputs must be a function")
    atol, rtol = input_utils.tolerances(config)
    if atol is None:
      atol = _optional_float(input_module, "get_atol")
    if rtol is None:
      rtol = _optional_float(input_module, "get_rtol")
    module = _materialize_role(item, spec.role, spec.work_dir)
    model_identifier = _required_attr(module, "get_model_identifier")
    lap("item_load")
    input_options = None
    if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
      reference_identifier = None
      if spec.role != input_utils.REFERENCE_ROLE:
        reference_identifier = _reference_model_identifier(item, spec.work_dir)
      # The factory itself: the library calls it when it builds a class model.
      func = lib.benchmark_func_for_model(
          model_identifier,
          input_generator,
          get_init_inputs,
          reference_model_identifier=reference_identifier,
          torch_options=(
              item.torch_options if item.HasField("torch_options") else None
          ),
          **_supported_kwargs(lib.benchmark_func_for_model, role_module=module),
      )
    else:
      with _mesh_context(mesh):
        func = lib.benchmark_func_for_model(
            model_identifier,
            input_generator,
            get_init_inputs,
            **_supported_kwargs(
                lib.benchmark_func_for_model,
                mesh=mesh,
                item_hooks=vars(input_module),
            ),
        )
      if item.HasField("input_options"):
        input_options = item.input_options
    warmup_keys, actual_keys = lib.sample_keys(
        spec.seed, spec.num_warmups, spec.num_executions
    )
    lap("model_build")
    block = _run_block(
        lib,
        spec,
        func,
        input_generator,
        warmup_keys,
        actual_keys,
        input_options,
        mesh,
        item_hooks=vars(input_module),
    )
    lap("block")

  kept = block.pop("kept_outputs", None) or {}
  treedefs = block.pop("output_treedefs", None) or {}
  kept_header = []
  leaf_meta = block.get("leaf_meta")
  for position in sorted(kept, key=int):
    leaves = []
    meta = []
    for leaf in kept[position]:
      array, dtype_name = _encode_leaf(leaf)
      leaves.append({"dtype": dtype_name})
      arrays.append(array)
      meta.append(
          [dtype_name or array.dtype.name, int(array.size), list(array.shape)]
      )
    if leaf_meta is None:
      leaf_meta = meta
    kept_header.append({
        "position": int(position),
        "leaves": leaves,
        "treedef": str(treedefs.get(position, "")),
    })
  lap("output_encode")
  library = _block_phases(block)
  phases["block"] = max(0.0, phases.get("block", 0.0) - sum(library.values()))
  phases.update(library)
  header = _jsonable(block)
  header.update(
      phase_sec=_jsonable(phases),
      leaf_meta=_jsonable(leaf_meta),
      status="EXECUTE_SUCCESS",
      role=spec.role,
      block=spec.block,
      positions=list(spec.positions),
      kept=kept_header,
      # Of every timed sample, not only the kept ones: the parent compares the
      # output structure of every sample with the reference's.
      output_treedefs={
          str(int(position)): str(treedef)
          for position, treedef in treedefs.items()
      },
      env_changes=_env_changes(env_before, dict(os.environ)),
      environment=_jsonable(environment),
      atol=atol,
      rtol=rtol,
      cores_per_device=cores_per_device,
  )
  return header


def _cores_per_device(item: xloop_item_pb2.XLoopItem) -> int:
  """Returns the TensorCores of each device of the run, for the trace reader.

  A megacore chip (v4, v5p) is one JAX device of 2 TensorCores, each with a
  device plane of its own in the trace. Other chips have 1 TensorCore per JAX
  device. A PyTorch rank drives one device of 1 TensorCore.

  Args:
    item: The item.

  Returns:
    `jax.Device.num_cores` of the first device, or 1 when it is unknown.
  """
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    return 1
  jax = importlib.import_module("jax")
  try:
    devices = jax.devices()
  except RuntimeError:
    return 1
  cores = getattr(devices[0], "num_cores", 1) if devices else 1
  if isinstance(cores, int) and not isinstance(cores, bool) and cores > 0:
    return cores
  return 1


def _block_phases(block: _Mapping[str, Any]) -> dict[str, float]:
  """Returns the library's phases of one block, in seconds.

  The caller subtracts them from the wall time of the `run_role_block` call,
  so that `block` keeps only what no other phase counts: compile-call
  overhead, lowering for the module name and the trace write.

  Args:
    block: What `run_role_block` returned.

  Returns:
    The untimed phases the library reports, plus `compile`, `warmup` and
    `timed`.
  """
  library = {
      str(name): float(value)
      for name, value in (block.get("phase_sec") or {}).items()
  }
  library["compile"] = float(block.get("compilation_sec") or 0.0)
  library["warmup"] = float(block.get("warmup_sec") or 0.0)
  library["timed"] = float(block.get("active_sec") or 0.0)
  return library


def _input_generator(
    item: xloop_item_pb2.XLoopItem, lib: Any, input_module: types.ModuleType
) -> Any:
  """Returns the input generator of the item's input generation code.

  A PyTorch item may define `get_inputs()` (with `get_init_inputs()`)
  instead of `get_input_generator()`. The PyTorch library turns either into a
  generator. So does the JAX library's `input_generator_from_hooks`, from the
  global names of the code. A JAX library without it needs
  `get_input_generator()`.

  Args:
    item: The item.
    lib: The item's measurement library.
    input_module: The executed input generation code.

  Returns:
    `generate(seed_or_key) -> (args, kwargs)`.
  """
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    return lib.input_generator_from_module(input_module)
  from_hooks = getattr(lib, "input_generator_from_hooks", None)
  if from_hooks is None:
    return _required_attr(input_module, "get_input_generator")
  try:
    return from_hooks(vars(input_module))
  except ValueError as e:
    raise WorkerError(f"{_USER_ERROR_PREFIX} {e}") from e


def _key_hash(key: Any) -> str:
  """Names a sample's PRNG key, the same on every backend.

  Args:
    key: A typed or raw JAX PRNG key.

  Returns:
    A hex digest of the key's bits.

  Raises:
    TypeError: If the key is a tracer. Host-made inputs are looked up by key,
      so they cannot be traced, and the caller generates them eagerly.
  """
  jax = importlib.import_module("jax")
  if isinstance(key, jax.core.Tracer):
    raise TypeError("host-made inputs are looked up by key and do not trace")
  try:
    data = jax.random.key_data(key)
  except (TypeError, ValueError):
    data = key
  return hashlib.sha256(np.asarray(data).tobytes()).hexdigest()[:32]


def _is_array_leaf(leaf: Any) -> bool:
  """Returns whether an input leaf is an array that the host makes and keeps.

  A typed PRNG key (`jax.random.key`) is not one: NumPy cannot hold it, and
  the generator makes the same key from the sample's key on every backend, so
  the key stays as the generator made it.

  Args:
    leaf: An input leaf.
  """
  if not (hasattr(leaf, "dtype") and hasattr(leaf, "shape")):
    return False
  return not compare_lib.is_key_dtype_name(str(leaf.dtype))


def _host_input_arrays(source: ChildSpec | str) -> dict[str, np.ndarray]:
  """Returns the host-made arrays of a child, by key and leaf.

  Args:
    source: The child's spec, or the `.npz` file of the host-made inputs. The
      arrays of a spec come from the sealed memory file that the child read
      before any code of the item ran (`ChildSpec.host_inputs_data`), else from
      `ChildSpec.host_inputs_path`.

  Returns:
    The arrays.
  """
  if isinstance(source, str):
    return baseline_lib.load_arrays(source)
  if source.host_inputs_data:
    return baseline_lib.load_arrays(io.BytesIO(source.host_inputs_data[0]))
  return baseline_lib.load_arrays(source.host_inputs_path)


def _host_input_keys(source: ChildSpec | str) -> list[Any]:
  """Returns the sample keys that the host-inputs child wrote, in order.

  Args:
    source: As for `_host_input_arrays`.

  Returns:
    The keys.
  """
  if not isinstance(source, str) and source.host_inputs_data:
    return json.loads(source.host_inputs_data[1])
  path = source if isinstance(source, str) else source.host_inputs_path
  keys_path = os.path.join(
      os.path.dirname(path), baseline_lib.HOST_INPUT_KEYS_FILENAME
  )
  with open(keys_path) as f:
    return json.load(f)


def _has_host_inputs(spec: ChildSpec) -> bool:
  """Returns whether a child gives its code the host-made inputs."""
  return bool(spec.host_inputs_data or spec.host_inputs_path)


def _host_input_generator(generator: Any, source: ChildSpec | str) -> Any:
  """Wraps an input generator to give the host-made arrays of each key.

  The generator still runs, for the structure and the placement of the
  inputs. Each array leaf is then replaced by the host array of the same key
  and position, put where the generated leaf was.

  Args:
    generator: The item's input generator.
    source: The child's spec or the host-made inputs (`_host_input_arrays`).

  Returns:
    A generator with the same signature.
  """
  jax = importlib.import_module("jax")
  store = _host_input_arrays(source)

  def replace(key: Any, generated: Any) -> Any:
    flat, treedef = jax.tree_util.tree_flatten(generated)
    prefix = f"k{_key_hash(key)}_l"
    leaves = []
    for index, leaf in enumerate(flat):
      if not _is_array_leaf(leaf):
        leaves.append(leaf)
        continue
      host = store.get(f"{prefix}{index}")
      if (
          host is None
          or tuple(leaf.shape) != host.shape
          or np.dtype(leaf.dtype) != host.dtype
      ):
        raise WorkerError(
            f"{_USER_ERROR_PREFIX} input leaf {index} of the generator does"
            " not match the host-made inputs: the generator must give the"
            " same structure, shapes and dtypes on every backend"
        )
      sharding = getattr(leaf, "sharding", None)
      leaves.append(
          jax.device_put(host, sharding)
          if sharding is not None
          else jax.numpy.asarray(host)
      )
    return jax.tree_util.tree_unflatten(treedef, leaves)

  try:
    takes_index = "sample_index" in inspect.signature(generator).parameters
  except (TypeError, ValueError):
    takes_index = False
  if takes_index:

    def generate_with_index(key: Any, sample_index: Any = None) -> Any:
      return replace(key, generator(key, sample_index=sample_index))

    return generate_with_index

  def generate(key: Any) -> Any:
    return replace(key, generator(key))

  return generate


def _torch_leaf(torch: Any, host: np.ndarray, like: Any, index: int) -> Any:
  """Returns a host array as a tensor with the dtype and device of `like`.

  Args:
    torch: The torch module.
    host: The host array.
    like: The generated leaf that the host array replaces.
    index: The leaf index, for the error message.

  Returns:
    The tensor.

  Raises:
    WorkerError: If `like` is not a tensor, or the shapes or dtypes differ.
  """
  if not isinstance(like, torch.Tensor):
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} input leaf {index} of the PyTorch generator is"
        f" a {type(like).__name__}, but the host-made input is an array"
    )
  dtype_name = str(like.dtype).removeprefix("torch.")
  if tuple(like.shape) != host.shape or dtype_name != host.dtype.name:
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} input leaf {index} of the PyTorch generator is"
        f" {dtype_name}{tuple(like.shape)}, but the host-made input is"
        f" {host.dtype.name}{host.shape}"
    )
  array = np.ascontiguousarray(host)
  if compare_lib.needs_bit_view(array.dtype):
    # NumPy has no torch dtype for these: move the bits as signed integers.
    bits = array.view(np.dtype(f"int{8 * array.dtype.itemsize}"))
    tensor = torch.from_numpy(bits.copy()).view(like.dtype)
  else:
    tensor = torch.from_numpy(array.copy())
  return tensor.to(like.device)


def _replace_leaves(tree: Any, replace: _Callable[[Any], Any]) -> Any:
  """Returns `tree` with each leaf replaced, in the order JAX flattens it.

  As in `jax.tree_util.tree_flatten`: lists, tuples and named tuples are
  walked in order, an OrderedDict in its own order, other dicts by sorted key,
  and None is not a leaf. Any other object is a leaf.

  Args:
    tree: Nested containers of leaves.
    replace: Called once per leaf, in order. Returns the new leaf.

  Returns:
    The same structure with the new leaves.
  """
  if tree is None:
    return None
  if isinstance(tree, collections.OrderedDict):
    return type(tree)(
        (key, _replace_leaves(value, replace)) for key, value in tree.items()
    )
  if isinstance(tree, dict):
    replaced = {
        key: _replace_leaves(tree[key], replace) for key in sorted(tree)
    }
    ordered = {key: replaced[key] for key in tree}
    if isinstance(tree, collections.defaultdict):
      return collections.defaultdict(tree.default_factory, ordered)
    return ordered
  if isinstance(tree, (list, tuple)):
    children = [_replace_leaves(value, replace) for value in tree]
    if isinstance(tree, list):
      return children
    if hasattr(tree, "_fields"):
      return type(tree)(*children)
    return type(tree)(children)
  return replace(tree)


def _host_leaf_indexes(store: _Mapping[str, Any]) -> dict[str, set[int]]:
  """Returns the leaf indexes of the host-made arrays, by key hash."""
  indexes: dict[str, set[int]] = collections.defaultdict(set)
  for name in store:
    key_hash, _, leaf_index = name.removeprefix("k").rpartition("_l")
    indexes[key_hash].add(int(leaf_index))
  return indexes


def _torch_host_input_generator(
    generator: _Callable[[int], tuple[_Sequence[Any], _Mapping[str, Any]]],
    source: ChildSpec | str,
    seeds: _Sequence[int],
) -> _Callable[[int], tuple[list[Any], dict[str, Any]]]:
  """Wraps a PyTorch input generator to give the host-made arrays.

  The host-inputs child makes the arrays with a JAX item's PRNG keys and
  writes the key of each warmup and timed sample, in order, next to them. A
  PyTorch role gets its seeds in the same order, so the n-th seed gets the
  arrays of the n-th key. The generator still runs, for the structure, dtypes
  and device of the inputs. Its leaves are matched to the host arrays in the
  order that the host-inputs child flattened the JAX inputs.

  Args:
    generator: The item's input generator, `generate(seed) -> (args, kwargs)`.
    source: The child's spec or the host-made inputs (`_host_input_arrays`).
    seeds: The warmup seeds, then the timed seeds (`sample_keys`).

  Returns:
    A generator with the same signature.

  Raises:
    WorkerError: If the host-inputs child wrote another number of keys, or
      two seeds are equal.
  """
  torch = importlib.import_module("torch")
  store = _host_input_arrays(source)
  host_indexes = _host_leaf_indexes(store)
  keys = _host_input_keys(source)
  if len(keys) != len(seeds):
    raise WorkerError(
        f"the host-inputs child wrote {len(keys)} sample keys for"
        f" {len(seeds)} PyTorch seeds"
    )
  if len(set(seeds)) != len(seeds):
    raise WorkerError(
        "two PyTorch sample seeds are equal, so the samples cannot be matched"
        " to the host-made inputs: change the item's seed"
    )
  key_of_seed = dict(zip(seeds, keys, strict=True))

  def generate(seed: int) -> tuple[list[Any], dict[str, Any]]:
    key_hash = key_of_seed[seed]
    read: list[int] = []
    leaf_count = 0

    def replace(leaf: Any) -> Any:
      nonlocal leaf_count
      index = leaf_count
      leaf_count += 1
      host = store.get(f"k{key_hash}_l{index}")
      if host is None:
        if _is_array_leaf(leaf):
          raise WorkerError(
              f"{_USER_ERROR_PREFIX} input leaf {index} of the PyTorch"
              " generator has no host-made array: the generators must give"
              " the same structure on every framework"
          )
        return leaf
      read.append(index)
      return _torch_leaf(torch, host, leaf, index)

    args, kwargs = generator(seed)
    replaced = _replace_leaves(list(args), replace), _replace_leaves(
        dict(kwargs), replace
    )
    unread = sorted(host_indexes.get(key_hash, set()) - set(read))
    if unread:
      raise WorkerError(
          f"{_USER_ERROR_PREFIX} the PyTorch generator has no input leaf for"
          f" the host-made arrays at leaf indexes {unread}: the generators"
          " must give the same structure on every framework"
      )
    return replaced

  return generate


def _as_float64_leaf(jax: Any, leaf: Any) -> Any:
  """Returns an inexact array leaf in float64 or complex128; others stay."""
  if _is_array_leaf(leaf) and jax.numpy.issubdtype(
      leaf.dtype, jax.numpy.complexfloating
  ):
    return jax.numpy.asarray(leaf.astype(np.complex128))
  if _is_array_leaf(leaf) and jax.numpy.issubdtype(
      leaf.dtype, jax.numpy.floating
  ):
    return jax.numpy.asarray(leaf.astype(np.float64))
  return leaf


def _oracle_leaf(leaf: Any) -> np.ndarray:
  """Returns one oracle output leaf in a dtype that keeps its values.

  Args:
    leaf: An output leaf of the reference, run in float64.

  Returns:
    The leaf in complex128 when it is complex, as it is when it is an integer
    or bool array, else in float64.
  """
  array = np.asarray(leaf)
  if array.dtype.kind == "c":
    return array.astype(np.complex128)
  if array.dtype.kind in "biu":
    return array
  return array.astype(np.float64)


def _oracle_config_kwargs(
    model: Any, config_name: str, torch: Any = None
) -> dict[str, str]:
  """Returns the `config_name` keyword of an oracle that takes it, or {}.

  The rule is the roles' (`harness_utils.accepts_kwarg`), so that the oracle
  runs the config branch that the roles run.

  Args:
    model: The oracle callable.
    config_name: The task's config name.
    torch: The `torch` module for a PyTorch oracle, or None for a JAX one. A
      `torch.nn.Module` is inspected through its `forward`, as a PyTorch role
      is.
  """
  if torch is None:
    accepts = harness_utils.accepts_kwarg(model, "config_name")
  else:
    accepts = harness_utils.accepts_kwarg(
        model,
        "config_name",
        unwrap=lambda target: (
            target.forward if isinstance(target, torch.nn.Module) else None
        ),
        follow_call=False,
    )
  return {"config_name": config_name} if accepts else {}


def _oracle_outputs(
    model: Any,
    timed: _Mapping[int, tuple[Any, list[Any]]],
    positions: Any,
    config_name: str = "",
) -> dict[int, list[np.ndarray]]:
  """Runs the reference in float64 on the host-made inputs of `positions`.

  Floating-point input leaves are cast to float64 and complex ones to
  complex128; other leaves stay.

  Args:
    model: The reference function.
    timed: The structure and host leaves of each timed sample.
    positions: The sample positions to run.
    config_name: The task's config name, passed to a model that takes it
      (`_oracle_config_kwargs`).

  Returns:
    The flattened outputs of each position: complex leaves in complex128,
    integer and bool leaves as they are, and the rest in float64.
  """
  jax = importlib.import_module("jax")
  config_kwargs = _oracle_config_kwargs(model, config_name)
  outputs = {}
  with jax.enable_x64(True):
    for position in positions:
      treedef, host = timed[position]
      upcast = [_as_float64_leaf(jax, leaf) for leaf in host]
      args, kwargs = jax.tree_util.tree_unflatten(treedef, upcast)
      result = model(*args, **kwargs, **config_kwargs)
      outputs[position] = [
          _oracle_leaf(leaf) for leaf in jax.tree_util.tree_leaves(result)
      ]
  return outputs


def _as_float32_leaf(jax: Any, leaf: Any) -> Any:
  """Returns a floating-point array leaf below 32 bits in float32.

  Wider floating-point leaves, complex leaves and other leaves stay as they
  are.

  Args:
    jax: The `jax` module.
    leaf: An input leaf.
  """
  if (
      _is_array_leaf(leaf)
      and jax.numpy.issubdtype(leaf.dtype, jax.numpy.floating)
      and np.dtype(leaf.dtype).itemsize < 4
  ):
    return jax.numpy.asarray(leaf, dtype=jax.numpy.float32)
  return leaf


def _device_oracle_outputs(
    model: Any,
    samples: _Mapping[int, tuple[_Sequence[Any], _Mapping[str, Any]]],
    host_leaves: _Callable[[Any], list[Any]] | None = None,
    config_name: str = "",
) -> dict[int, list[np.ndarray]]:
  """Runs a JAX oracle on the default device, in float32, at highest precision.

  Floating-point input leaves below 32 bits are widened to float32. Matrix
  products and convolutions run at `jax.default_matmul_precision("highest")`.
  The inputs stay where they are, so the oracle runs on the devices that the
  roles use, with no copy through the host.

  Args:
    model: The oracle function.
    samples: The positional and keyword inputs of each sample position.
    host_leaves: Copies the flattened leaves of one output to the host. None
      uses `jax.device_get` on each leaf.
    config_name: The task's config name, passed to a model that takes it
      (`_oracle_config_kwargs`).

  Returns:
    The flattened outputs of each position, in the dtypes of
    `_oracle_leaf`.
  """
  jax = importlib.import_module("jax")
  if host_leaves is None:

    def device_get_leaves(result: Any) -> list[Any]:
      return [
          jax.device_get(leaf) for leaf in jax.tree_util.tree_leaves(result)
      ]

    host_leaves = device_get_leaves

  config_kwargs = _oracle_config_kwargs(model, config_name)
  outputs = {}
  with jax.default_matmul_precision("highest"):
    for position, (args, kwargs) in samples.items():
      widened_args, widened_kwargs = jax.tree_util.tree_map(
          lambda leaf: _as_float32_leaf(jax, leaf), (list(args), dict(kwargs))
      )
      result = model(*widened_args, **widened_kwargs, **config_kwargs)
      outputs[position] = [_oracle_leaf(leaf) for leaf in host_leaves(result)]
  return outputs


# Words of a `RESOURCE_EXHAUSTED` message that make it a device memory error
# (`_names_out_of_memory`), in lower case. "allocat" matches "allocate" and
# "allocation".
_MEMORY_WORDS = ("memory", "hbm", "allocat", "bytes")


def _names_out_of_memory(text: str) -> bool:
  """Returns whether an error message says that a device ran out of memory.

  JAX, and PyTorch on TPU, report XLA's `RESOURCE_EXHAUSTED` status. That
  status also covers other exhausted resources, so it counts only when the
  same message names memory (`_MEMORY_WORDS`). The PyTorch CUDA allocator and
  XLA's compiler say "out of memory".

  Args:
    text: The error message.
  """
  lowered = text.lower()
  if "out of memory" in lowered:
    return True
  return "RESOURCE_EXHAUSTED" in text and any(
      word in lowered for word in _MEMORY_WORDS
  )


def _is_out_of_memory(error: Exception) -> bool:
  """Returns whether an oracle error says that a device ran out of memory.

  The type name also matches `torch.cuda.OutOfMemoryError` and
  `torch.OutOfMemoryError`, which this module does not import.

  Args:
    error: The error that the oracle raised.
  """
  return type(error).__name__ == "OutOfMemoryError" or _names_out_of_memory(
      str(error)
  )


def _device_oracle_child_header(
    spec: ChildSpec,
    item: xloop_item_pb2.XLoopItem,
    lib: Any,
    config: xloop_item_pb2.InputGenerationConfig,
    phases: dict[str, float],
) -> dict[str, Any]:
  """Runs the oracle of a JAX item on the device (`ORACLE_DEVICE_F32_HIGHEST`).

  Each sample in `spec.keep_output_positions` gets the inputs that the role
  children give it: the same generator, key and mesh, and the host-made
  arrays when `spec.host_inputs_path` is set. The outputs go to
  `ORACLE_OUTPUTS_FILENAME` in `spec.work_dir`. An oracle that cannot run is
  reported in `oracle_note` and does not fail the child. On several hosts,
  every host runs this child on its own devices, as it runs a role child.

  Args:
    spec: The child's spec, with `oracle_prep` and `oracle_on_device` set.
    item: The item.
    lib: The JAX measurement library.
    config: The task's input-generation config.
    phases: The child's phases so far.

  Returns:
    The header: `oracle_path` and `oracle_sha256` (empty without an oracle),
    `oracle_note`, `oracle_out_of_memory` (whether the oracle failed because a
    device ran out of memory), and `host_input_digest` of the inputs when
    `spec.host_inputs_path` is set (else ""), which the parent checks against
    the host child's digest.
  """
  oracle_path = os.path.join(
      spec.work_dir, baseline_lib.ORACLE_OUTPUTS_FILENAME
  )
  note = ""
  out_of_memory = False
  digest = ""
  input_digests: dict[str, str] = {}
  oracle_sha256 = ""
  # The reference's package path first, as in its role children.
  with _prepend_sys_path(spec.role_path, spec.work_dir):
    try:
      input_module = _materialize_input_generation(config, spec.work_dir)
      mesh = _child_mesh(item, config, input_module)
      with _mesh_context(mesh):
        generator = _input_generator(item, lib, input_module)
      generator = _with_mesh_inputs(item, mesh, input_module, generator)
      if _has_host_inputs(spec):
        generator = _host_input_generator(generator, spec)
      _, actual_keys = lib.sample_keys(
          spec.seed, spec.num_warmups, spec.num_executions
      )
      module = _materialize_oracle(item, spec.work_dir)
      model = _required_attr(module, "get_model_identifier")
      if inspect.isclass(model) or not callable(model):
        note = "oracle not measured: the oracle is not a function"
      else:
        with _mesh_context(mesh):
          if _has_host_inputs(spec):
            samples = {
                position: _call_input_generator(
                    generator, actual_keys[position], position
                )
                for position in spec.keep_output_positions
            }
          else:
            # The roles' compiled input program: eager inputs may differ in
            # their bits. The parent checks the digests against the roles'.
            samples = lib.sample_inputs(
                generator, actual_keys, list(spec.keep_output_positions)
            )
            input_digests = {
                str(position): lib.inputs_digest(*inputs, seed=spec.digest_seed)
                for position, inputs in samples.items()
            }
          if _has_host_inputs(spec):
            # The parent checks that the roles' host-made inputs did not change.
            digest = _host_samples_digest(samples)
          outputs = _device_oracle_outputs(
              model,
              samples,
              lambda result: lib.host_output_leaves([result])[0][1],
              config_name=spec.config_name,
          )
        oracle_sha256 = baseline_lib.save_samples(oracle_path, outputs)
    # The oracle is extra information: the timed run goes on without it.
    except Exception as e:  # pylint: disable=broad-exception-caught
      note = f"oracle not measured: {type(e).__name__}: {e}"
      out_of_memory = _is_out_of_memory(e)
  return {
      "status": "EXECUTE_SUCCESS",
      "role": spec.role,
      "oracle_path": "" if note else oracle_path,
      "oracle_sha256": "" if note else oracle_sha256,
      "oracle_note": note,
      "oracle_out_of_memory": out_of_memory,
      "host_input_digest": digest,
      "oracle_input_sha256": input_digests,
      "phase_sec": _jsonable(phases),
  }


def _host_samples_digest(
    samples: _Mapping[int, tuple[_Sequence[Any], _Mapping[str, Any]]],
) -> str:
  """Returns `baseline_lib.host_inputs_digest` of the inputs of each sample.

  The leaves are flattened as `_host_prep_child_header` flattens them, so the
  digest equals the host child's when the inputs are the same.

  Args:
    samples: The positional and keyword inputs of each timed sample.
  """
  jax = importlib.import_module("jax")
  return baseline_lib.host_inputs_digest([
      [
          np.asarray(jax.device_get(leaf))
          for leaf in jax.tree_util.tree_leaves((list(args), dict(kwargs)))
          if _is_array_leaf(leaf)
      ]
      for args, kwargs in (samples[position] for position in sorted(samples))
  ])


def _host_prep_child_header(
    spec: ChildSpec,
    item: xloop_item_pb2.XLoopItem,
    lib: Any,
    config: xloop_item_pb2.InputGenerationConfig,
    phases: dict[str, float],
    environment: Any,
) -> dict[str, Any]:
  """Makes the inputs on the host and the float64 oracle outputs.

  Runs on the CPU backend. Writes the arrays of every warmup and timed
  sample, by key, to `spec.host_inputs_path`, and the oracle's outputs in
  float64 on the samples in `spec.keep_output_positions` to
  `ORACLE_OUTPUTS_FILENAME` next to it. The oracle is the item's
  `oracle_code`, or the reference when the item has none, and must be a
  function. An oracle that cannot run is reported in `oracle_note` and does
  not fail the child. The header holds the SHA-256 of the bytes that the
  child made, taken before they are written, so that the parent can tell
  whether another process changed the file.

  Args:
    spec: The child's spec, with `host_prep` set.
    item: The item.
    lib: The JAX measurement library.
    config: The task's input-generation config.
    phases: The child's phases so far.
    environment: The child's environment description.

  Returns:
    The header: `host_input_digest`, `host_inputs_sha256` (see
    `_host_inputs_sha256`, of the bytes this child made), `oracle_path` and
    `oracle_sha256` (empty without an oracle) and `oracle_note`.

  Raises:
    WorkerError: If the item is not a JAX item.
  """
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} host-made inputs, a baseline record and"
        " oracle_code need a JAX item"
    )
  jax = importlib.import_module("jax")
  # The reference's package path first, as in its role children.
  with _prepend_sys_path(spec.role_path, spec.work_dir):
    input_module = _materialize_input_generation(config, spec.work_dir)
    generator = _input_generator(item, lib, input_module)
    warmup_keys, actual_keys = lib.sample_keys(
        spec.seed, spec.num_warmups, spec.num_executions
    )
    arrays: dict[str, np.ndarray] = {}
    timed: dict[int, tuple[Any, list[Any]]] = {}
    keyed = [(i, k, False) for i, k in enumerate(warmup_keys)] + [
        (p, k, True) for p, k in enumerate(actual_keys)
    ]
    key_hashes = [_key_hash(key) for _, key, _ in keyed]
    for (index, key, is_timed), key_hash in zip(keyed, key_hashes, strict=True):
      args, kwargs = _call_input_generator(generator, key, index)
      flat, treedef = jax.tree_util.tree_flatten((list(args), dict(kwargs)))
      prefix = f"k{key_hash}_l"
      host = []
      for leaf_index, leaf in enumerate(flat):
        if _is_array_leaf(leaf):
          leaf = np.asarray(leaf)
          arrays[f"{prefix}{leaf_index}"] = leaf
        host.append(leaf)
      if is_timed:
        timed[index] = (treedef, host)
    inputs_sha256 = baseline_lib.save_arrays(spec.host_inputs_path, arrays)
    # A PyTorch role reads its arrays by sample order (see
    # `_torch_host_input_generator`), because its seeds are not JAX keys.
    keys_data = json.dumps(key_hashes).encode("utf-8")
    _safe_write(
        os.path.join(
            os.path.dirname(spec.host_inputs_path),
            baseline_lib.HOST_INPUT_KEYS_FILENAME,
        ),
        keys_data,
    )
    # Of the bytes made here, so that the parent can tell whether another
    # process changed the files after this child wrote them.
    host_inputs_sha256 = _combine_host_input_hashes(
        inputs_sha256, hashlib.sha256(keys_data).hexdigest()
    )
    digest = baseline_lib.host_inputs_digest([
        [leaf for leaf in timed[p][1] if _is_array_leaf(leaf)]
        for p in sorted(timed)
    ])
    oracle_path = os.path.join(
        os.path.dirname(spec.host_inputs_path),
        baseline_lib.ORACLE_OUTPUTS_FILENAME,
    )
    note = ""
    oracle_sha256 = ""
    try:
      module = _materialize_oracle(item, spec.work_dir)
      model = _required_attr(module, "get_model_identifier")
      if inspect.isclass(model) or not callable(model):
        note = "oracle not measured: the oracle is not a function"
      else:
        oracle_sha256 = baseline_lib.save_samples(
            oracle_path,
            _oracle_outputs(
                model,
                timed,
                spec.keep_output_positions,
                config_name=spec.config_name,
            ),
        )
    # The oracle is extra information: the timed run goes on without it.
    except Exception as e:  # pylint: disable=broad-exception-caught
      note = f"oracle not measured: {type(e).__name__}: {e}"
  return {
      "status": "EXECUTE_SUCCESS",
      "role": spec.role,
      "host_input_digest": digest,
      "host_inputs_sha256": host_inputs_sha256,
      "oracle_path": "" if note else oracle_path,
      "oracle_sha256": "" if note else oracle_sha256,
      "oracle_note": note,
      "phase_sec": _jsonable(phases),
      "environment": _jsonable(environment),
  }


def _prepare_host_inputs(
    children_dir: str,
    item_bytes: bytes,
    item_sha256: str,
    config_name: str,
    options: TaskOptions,
    nonce: str,
    checked: _Sequence[int],
    child_env: _Callable[[_Mapping[str, str], str], dict[str, str]],
    run_child_now: _Callable[..., tuple[dict[str, Any], list[Any], float]],
    role_path: str = "",
) -> dict[str, Any]:
  """Runs the host-inputs child on the CPU backend.

  Args:
    children_dir: The task's children directory.
    item_bytes: The serialized item file.
    item_sha256: Its SHA-256.
    config_name: The config.
    options: The task options.
    nonce: The task nonce.
    checked: The sample positions whose outputs are checked. The oracle runs on
      them.
    child_env: Builds a child's environment.
    run_child_now: Runs a child.
    role_path: The reference's package path (see `_oracle_role_path`), or "".
      The child puts it on `sys.path` for the input and oracle code.

  Returns:
    The child's header, with `host_inputs_path`.

  Raises:
    WorkerError: If the child fails.
  """
  paths = _stage_auxiliary_child(children_dir, HOST_INPUTS_CHILD, item_bytes)
  spec = ChildSpec(
      role=HOST_INPUTS_CHILD,
      block=0,
      positions=(),
      rewarm_samples=0,
      item_path=paths.item_path,
      item_sha256=item_sha256,
      config_name=config_name,
      trace_dir=paths.trace_dir,
      work_dir=paths.work_dir,
      nonce=nonce,
      fingerprint_seed=0,
      keep_output_positions=tuple(checked),
      num_warmups=options.num_warmups,
      num_executions=options.num_executions,
      seed=options.seed,
      timing_mode=options.timing_mode,
      host_inputs_path=os.path.join(
          paths.child_dir, baseline_lib.HOST_INPUTS_FILENAME
      ),
      host_prep=True,
      role_path=role_path,
  )
  with _oracle_cache_env(paths.child_dir, HOST_INPUTS_CHILD) as cache_env:
    env = child_env(cache_env, paths.tmp_dir)
    # The host child must not start an accelerator backend, and the
    # accelerator's compiler flags would stop the CPU backend.
    env["JAX_PLATFORMS"] = "cpu"
    for name in ("XLA_FLAGS", "LIBTPU_INIT_ARGS"):
      env.pop(name, None)
    header, _, _ = run_child_now(spec, env)
  if header.get("status") != "EXECUTE_SUCCESS":
    raise WorkerError(
        "host inputs: "
        + str(header.get("error_message") or "the host-inputs child failed")
    )
  header["host_inputs_path"] = spec.host_inputs_path
  return header


def _map_torch_tree(tree: Any, convert: _Callable[[Any], Any]) -> Any:
  """Returns `tree` with `convert` called on each leaf.

  Lists, tuples (named tuples too), dicts and dataclass instances are walked
  and keep their types. A dataclass gets its `init` fields converted, and its
  other fields stay. Any other object is a leaf.

  Args:
    tree: Inputs of one sample.
    convert: Returns the new value of one leaf.

  Returns:
    The same structure with the converted leaves.
  """
  if isinstance(tree, dict):
    return {key: _map_torch_tree(value, convert) for key, value in tree.items()}
  if isinstance(tree, (list, tuple)):
    values = [_map_torch_tree(value, convert) for value in tree]
    if hasattr(tree, "_fields"):  # A named tuple takes its fields one by one.
      return type(tree)(*values)
    return type(tree)(values)
  if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
    return dataclasses.replace(
        tree,
        **{
            field.name: _map_torch_tree(getattr(tree, field.name), convert)
            for field in dataclasses.fields(tree)
            if field.init
        },
    )
  return convert(tree)


def _float64_tensor(torch: Any, tensor: Any) -> Any:
  """Returns a tensor on the CPU, floating in float64 and complex in complex128.

  Args:
    torch: The `torch` module.
    tensor: A tensor on any device.
  """
  tensor = tensor.detach().cpu()
  if tensor.is_complex():
    return tensor.to(torch.complex128)
  if tensor.is_floating_point():
    return tensor.to(torch.float64)
  return tensor


def _float64_tree(torch: Any, tree: Any) -> Any:
  """Returns `tree` with floating tensors in float64, complex in complex128.

  Args:
    torch: The torch module.
    tree: Inputs of one sample: tensors, NumPy arrays, and lists, tuples, dicts
      and dataclass instances of them (see `_map_torch_tree`). Other leaves stay
      as they are.

  Returns:
    The same structure on the CPU, with floating values widened
    (`_float64_tensor`).
  """

  def widen(leaf: Any) -> Any:
    if isinstance(leaf, torch.Tensor):
      return _float64_tensor(torch, leaf)
    if isinstance(leaf, np.ndarray):
      return _oracle_leaf(leaf)
    return leaf

  return _map_torch_tree(tree, widen)


def _torch_oracle_model(
    spec: ChildSpec,
    item: xloop_item_pb2.XLoopItem,
    lib: Any,
    get_init_inputs: _Callable[[], _Sequence[Any]] | None,
    device: str = "cpu",
) -> Any:
  """Builds the oracle of a PyTorch item.

  The reference is built as its role child builds it, with the item's seeds
  and `torch_options`. The oracle is `oracle_code`, which gets the reference
  weights as a candidate does, or else the reference itself. A module is moved
  to `device` with its own `to`. Its parameters and buffers are then converted
  tensor by tensor, by the rules of the oracle's inputs: `_float64_tensor` on
  the CPU, or `_float32_tensor` on another device. So complex tensors keep
  their imaginary parts, and the device oracle keeps float64 tensors.

  Args:
    spec: The oracle child's spec.
    item: The item.
    lib: The PyTorch measurement library.
    get_init_inputs: The input module's `get_init_inputs`, or None.
    device: The torch device of the oracle: "cpu" for the float64 oracle, or the
      device of the roles for the float32 one.

  Returns:
    The oracle callable.
  """
  torch_options = item.torch_options if item.HasField("torch_options") else None
  reference_module = _materialize_role(
      item, input_utils.REFERENCE_ROLE, spec.work_dir
  )
  reference = lib.benchmark_func_for_model(
      _required_attr(reference_module, "get_model_identifier"),
      None,
      get_init_inputs,
      torch_options=torch_options,
      role_module=reference_module,
  ).func
  model = reference
  if item.HasField("oracle_code"):
    oracle_module = _materialize_oracle(item, spec.work_dir)
    state = None
    if isinstance(reference, lib.torch.nn.Module):
      state = reference.state_dict()
    model = lib.benchmark_func_for_model(
        _required_attr(oracle_module, "get_model_identifier"),
        None,
        get_init_inputs,
        reference_state=state,
        torch_options=torch_options,
        role_module=oracle_module,
    ).func
  if isinstance(model, lib.torch.nn.Module):
    torch = lib.torch
    if device == "cpu":
      convert = functools.partial(_float64_tensor, torch)
    else:
      convert = functools.partial(_float32_tensor, torch, device=device)
    # `to(device)` first, so that a module whose own `to` moves more state
    # (e.g. a plain tensor attribute) gets that state on the device too.
    model = model.to(device)
    # `Module.to(dtype=...)` would make complex tensors real and narrow float64
    # ones. `_apply` converts each parameter and buffer, as `to` does.
    model = model._apply(convert)  # pylint: disable=protected-access
  return model


def _float32_tensor(torch: Any, tensor: Any, device: str) -> Any:
  """Returns a tensor on `device`, floating below 32 bits in float32.

  Args:
    torch: The `torch` module.
    tensor: A tensor on any device.
    device: The torch device to move it to.
  """
  if tensor.is_floating_point() and tensor.element_size() < 4:
    return tensor.to(device=device, dtype=torch.float32)
  return tensor.to(device=device)


def _float32_tree(torch: Any, tree: Any, device: str) -> Any:
  """Returns `tree` on `device`, floating tensors below 32 bits in float32.

  Args:
    torch: The `torch` module.
    tree: Tensors, possibly nested in lists, tuples (named tuples too), dicts
      and dataclass instances (see `_map_torch_tree`). Other leaves stay as they
      are.
    device: The torch device to move the tensors to.

  Returns:
    The same structure, with the tensors converted (`_float32_tensor`).
  """

  def narrow_to_device(leaf: Any) -> Any:
    if not isinstance(leaf, torch.Tensor):
      return leaf
    return _float32_tensor(torch, leaf, device)

  return _map_torch_tree(tree, narrow_to_device)


@contextlib.contextmanager
def _torch_highest_precision(torch: Any) -> _Iterator[None]:
  """Runs float32 matrix products of torch at the highest precision.

  torch_tpu adds `torch.tpu.precision`, a context for the StableHLO precision
  of matrix products and convolutions, and maps
  `torch.set_float32_matmul_precision("highest")` to the same global setting.
  Without torch_tpu, the standard knob is set and then restored.

  Args:
    torch: The `torch` module.

  Yields:
    None.
  """
  tpu = getattr(torch, "tpu", None)
  precision = getattr(tpu, "precision", None)
  levels = getattr(tpu, "Precision", None)
  if precision is not None and levels is not None:
    with precision(levels.HIGHEST):
      yield
    return
  before = torch.get_float32_matmul_precision()
  torch.set_float32_matmul_precision("highest")
  try:
    yield
  finally:
    torch.set_float32_matmul_precision(before)


def _torch_oracle_device(lib: Any) -> str:
  """Returns the torch device that the roles of the PyTorch library run on.

  A library without `default_runtime` is the CUDA one, whose roles run on
  "cuda".

  Args:
    lib: The PyTorch measurement library.

  Returns:
    The torch device name, for example "cuda".
  """
  runtime = getattr(lib, "default_runtime", None)
  if runtime is not None:
    return runtime().device
  return "cuda"


def _torch_oracle_child_header(
    spec: ChildSpec,
    item: xloop_item_pb2.XLoopItem,
    lib: Any,
    config: xloop_item_pb2.InputGenerationConfig,
    phases: dict[str, float],
    on_device: bool = False,
) -> dict[str, Any]:
  """Runs the oracle of a PyTorch item.

  Each sample in `spec.keep_output_positions` gets the inputs that the role
  children generate for it. The CPU oracle widens them to float64. The device
  oracle (`on_device`) runs on the device of the roles, widens floating-point
  inputs below 32 bits to float32, and runs at the highest matmul precision
  (`_torch_highest_precision`). The outputs go to `ORACLE_OUTPUTS_FILENAME` in
  `spec.work_dir`, leaf by leaf in the order of the role children's kept
  outputs. An oracle that cannot run is reported in `oracle_note` and does
  not fail the child. The header holds the SHA-256 of the bytes that the
  child made, taken before they are written, so that the parent can tell
  whether another process changed the file.

  Args:
    spec: The child's spec, with `oracle_prep` set.
    item: The item.
    lib: The PyTorch measurement library.
    config: The task's input-generation config.
    phases: The child's phases so far.
    on_device: Run on the device in float32, not on the CPU in float64.

  Returns:
    The header: `oracle_path` and `oracle_sha256` (empty without an oracle),
    `oracle_note`, and `oracle_out_of_memory` (whether the oracle failed
    because a device ran out of memory).

  Raises:
    WorkerError: If the item is not a PyTorch item.
  """
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} the PyTorch oracle child is for PyTorch items"
    )
  torch = lib.torch
  device = _torch_oracle_device(lib) if on_device else "cpu"
  oracle_path = os.path.join(
      spec.work_dir, baseline_lib.ORACLE_OUTPUTS_FILENAME
  )
  note = ""
  out_of_memory = False
  oracle_sha256 = ""
  # The reference's package path first, as in its role children.
  with _prepend_sys_path(spec.role_path, spec.work_dir):
    try:
      input_module = _materialize_input_generation(config, spec.work_dir)
      generator = _input_generator(item, lib, input_module)
      get_init_inputs = getattr(input_module, "get_init_inputs", None)
      _, actual_keys = lib.sample_keys(
          spec.seed, spec.num_warmups, spec.num_executions
      )
      model = _torch_oracle_model(spec, item, lib, get_init_inputs, device)
      config_kwargs = _oracle_config_kwargs(
          model, spec.config_name, torch=torch
      )
      outputs: dict[int, list[np.ndarray]] = {}
      precision = (
          _torch_highest_precision(torch)
          if on_device
          else contextlib.nullcontext()
      )
      with torch.no_grad(), precision:
        for position in spec.keep_output_positions:
          args, kwargs = generator(actual_keys[position])
          if on_device:
            args = _float32_tree(torch, list(args), device)
            kwargs = _float32_tree(torch, dict(kwargs), device)
          else:
            args = _float64_tree(torch, list(args))
            kwargs = _float64_tree(torch, dict(kwargs))
          result = model(*args, **kwargs, **config_kwargs)
          _, leaves = lib.host_output_leaves([result])[0]
          outputs[position] = [_oracle_leaf(leaf) for leaf in leaves]
      oracle_sha256 = baseline_lib.save_samples(oracle_path, outputs)
    # The oracle is extra information: the timed run goes on without it.
    except Exception as e:  # pylint: disable=broad-exception-caught
      note = f"oracle not measured: {type(e).__name__}: {e}"
      out_of_memory = _is_out_of_memory(e)
  return {
      "status": "EXECUTE_SUCCESS",
      "role": spec.role,
      "oracle_path": "" if note else oracle_path,
      "oracle_sha256": "" if note else oracle_sha256,
      "oracle_note": note,
      "oracle_out_of_memory": out_of_memory,
      "phase_sec": _jsonable(phases),
  }


def _prepare_torch_oracle(
    *,
    children_dir: str,
    item_bytes: bytes,
    item_sha256: str,
    config_name: str,
    options: TaskOptions,
    nonce: str,
    checked: _Sequence[int],
    child_env: _Callable[[_Mapping[str, str], str], dict[str, str]],
    run_child_now: _Callable[..., tuple[dict[str, Any], list[Any], float]],
    role_path: str = "",
) -> dict[str, Any]:
  """Runs the float64 oracle child of a PyTorch item on the CPU.

  Args:
    children_dir: The task's children directory.
    item_bytes: The serialized item file.
    item_sha256: Its SHA-256.
    config_name: The config.
    options: The task options.
    nonce: The task nonce.
    checked: The sample positions whose outputs are checked. The oracle runs on
      them.
    child_env: Builds a child's environment.
    run_child_now: Runs a child.
    role_path: The reference's package path, from `_oracle_role_path`, or "".

  Returns:
    The child's header.

  Raises:
    WorkerError: If the child fails.
  """
  paths = _stage_auxiliary_child(children_dir, ORACLE_CHILD, item_bytes)
  spec = ChildSpec(
      role=ORACLE_CHILD,
      block=0,
      positions=(),
      rewarm_samples=0,
      item_path=paths.item_path,
      item_sha256=item_sha256,
      config_name=config_name,
      trace_dir=paths.trace_dir,
      work_dir=paths.work_dir,
      nonce=nonce,
      fingerprint_seed=0,
      keep_output_positions=tuple(checked),
      num_warmups=options.num_warmups,
      num_executions=options.num_executions,
      seed=options.seed,
      timing_mode=options.timing_mode,
      role_path=role_path,
      oracle_prep=True,
  )
  with _oracle_cache_env(paths.child_dir, ORACLE_CHILD) as cache_env:
    env = child_env(cache_env, paths.tmp_dir)
    # The oracle child holds no chip and must not start an accelerator.
    env.update({"JAX_PLATFORMS": "cpu", "PJRT_DEVICE": "CPU"})
    for name in ("XLA_FLAGS", "LIBTPU_INIT_ARGS"):
      env.pop(name, None)
    header, _, _ = run_child_now(spec, env)
  if header.get("status") != "EXECUTE_SUCCESS":
    raise WorkerError(
        "oracle: "
        + str(header.get("error_message") or "the oracle child failed")
    )
  return header


def _file_sha256(path: str) -> str:
  """Returns the SHA-256 of a file, as hex."""
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(_READ_CHUNK_BYTES), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _host_inputs_sha256(host_inputs_path: str) -> str:
  """Returns one SHA-256 over the host-made inputs and their key file.

  Args:
    host_inputs_path: The `.npz` file of the host-made inputs. The key file is
      next to it.

  Returns:
    The digest. A missing file counts as empty, so that removing it changes
    the digest too.
  """
  hashes = []
  for path in (
      host_inputs_path,
      os.path.join(
          os.path.dirname(host_inputs_path),
          baseline_lib.HOST_INPUT_KEYS_FILENAME,
      ),
  ):
    try:
      hashes.append(_file_sha256(path))
    except FileNotFoundError:
      hashes.append("missing")
  return _combine_host_input_hashes(*hashes)


def _seal_host_inputs(path: str, sha256: str) -> tuple[int, ...]:
  """Moves the host-made inputs into sealed memory files, off the disk.

  Each file goes into a memory file that is sealed against any change
  (`memfd_create`, `F_ADD_SEALS`), and then the file is removed. The role
  children and the oracle children get the memory files as inherited
  descriptors, which they read and close before any code of the item runs
  (`read_host_input_fds`). So no path leads to the inputs while a role runs.
  The parent is not dumpable (`make_undumpable`), so no child can open the
  parent's copies through `/proc`.

  Args:
    path: The `.npz` file of the host-made inputs. The key file is next to it.
    sha256: Their digest (`_host_inputs_sha256`), which the bytes must match.

  Returns:
    The descriptors of the inputs and of the keys, or () where memory files
    cannot be sealed (off Linux) or a file is missing. The files then stay
    where they are.

  Raises:
    WorkerError: If the files changed since the parent took their digest.
  """
  if not hasattr(os, "memfd_create") or not hasattr(fcntl, "F_ADD_SEALS"):
    return ()
  paths = (
      path,
      os.path.join(
          os.path.dirname(path), baseline_lib.HOST_INPUT_KEYS_FILENAME
      ),
  )
  datas = []
  for file_path in paths:
    try:
      fd = os.open(file_path, os.O_RDONLY | os.O_CLOEXEC | _O_NOFOLLOW)
    except FileNotFoundError:
      # The digest check before the first block reports the missing file.
      return ()
    with os.fdopen(fd, "rb") as f:
      datas.append(f.read())
  if (
      _combine_host_input_hashes(
          *(hashlib.sha256(data).hexdigest() for data in datas)
      )
      != sha256
  ):
    # No role ran yet, so the change came from outside the task's roles.
    raise WorkerError(
        "host inputs: the host-made inputs changed after the parent read"
        " their digest, before any role ran"
    )
  fds: list[int] = []
  try:
    for name, data in zip(("host_inputs", "host_input_keys"), datas):
      fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
      fds.append(fd)
      view = memoryview(data)
      while view:
        view = view[os.write(fd, view) :]
      fcntl.fcntl(
          fd,
          fcntl.F_ADD_SEALS,
          fcntl.F_SEAL_SHRINK
          | fcntl.F_SEAL_GROW
          | fcntl.F_SEAL_WRITE
          | fcntl.F_SEAL_SEAL,
      )
  except OSError:
    for fd in fds:
      os.close(fd)
    return ()
  for file_path in paths:
    _remove_entry(file_path)
  return tuple(fds)


def read_host_input_fds(inputs_fd: int, keys_fd: int) -> tuple[bytes, bytes]:
  """Reads the sealed host-made inputs of a child, and closes them.

  A child calls this before it loads any code of the item, so that the item
  finds no descriptor of them open. It reads by offset, because the ranks of
  a task share the parent's open files.

  Args:
    inputs_fd: The inherited memory file of the inputs.
    keys_fd: The inherited memory file of the sample keys.

  Returns:
    The bytes of the inputs and of the keys.
  """
  out = []
  for fd in (inputs_fd, keys_fd):
    try:
      size = os.fstat(fd).st_size
      chunks = []
      offset = 0
      while offset < size:
        chunk = os.pread(fd, min(1 << 24, size - offset), offset)
        if not chunk:
          break
        chunks.append(chunk)
        offset += len(chunk)
      out.append(b"".join(chunks))
    finally:
      os.close(fd)
  return out[0], out[1]


def _combine_host_input_hashes(inputs_sha256: str, keys_sha256: str) -> str:
  """Returns one SHA-256 over the hashes of the two host-input files.

  Args:
    inputs_sha256: The SHA-256 of the `.npz` file, as hex, or "missing".
    keys_sha256: The SHA-256 of the key file, as hex, or "missing".
  """
  digest = hashlib.sha256()
  for value in (inputs_sha256, keys_sha256):
    digest.update(value.encode("ascii"))
  return digest.hexdigest()


def _load_oracle_outputs(
    path: str, sha256: str
) -> dict[int, list[np.ndarray]] | None:
  """Reads the oracle outputs once, checks them and removes their file.

  The parent keeps the outputs in memory, so that no later child can read the
  file or replace it.

  Args:
    path: The oracle outputs that an oracle child wrote.
    sha256: Their SHA-256, as the child reported it over its pipe.

  Returns:
    The outputs, or None when the file is missing or has another SHA-256.
  """
  try:
    with open(path, "rb") as f:
      data = f.read()
  except FileNotFoundError:
    return None
  finally:
    _remove_entry(path)
  if not sha256 or hashlib.sha256(data).hexdigest() != sha256:
    return None
  return baseline_lib.load_samples(io.BytesIO(data))


def _verified_oracle(
    results: dict[str, Any],
    roles: _Sequence[str],
    path: str,
    sha256: str,
    roles_ran: bool = True,
) -> dict[int, list[np.ndarray]]:
  """Returns the oracle outputs at `path`, or {} with a failure if changed.

  Only the candidate runs untrusted code, so a file that changed after a
  role ran is the candidate's failure. Without a candidate, it is the first
  role's. Before any role of the task ran, no role can have changed it, so
  the task stops with a host-inputs error, which is blamed on the host.

  Args:
    results: Receives the failure.
    roles: The roles of the task.
    path: The oracle outputs, or "" when there is no oracle.
    sha256: The SHA-256 of the bytes that the oracle child made, as it reported
      it.
    roles_ran: Whether a role block of the task ran before the oracle child.

  Returns:
    The outputs by sample position. Empty without an oracle or when the file
    changed.

  Raises:
    WorkerError: If the file changed and no role ran yet.
  """
  if not path:
    return {}
  oracle = _load_oracle_outputs(path, sha256)
  if oracle is None and not roles_ran:
    raise WorkerError(
        "host inputs: the float64 oracle outputs changed after the"
        " host-inputs child wrote them, before any role ran"
    )
  if oracle is None:
    role = (
        input_utils.CUSTOM_ROLE
        if input_utils.CUSTOM_ROLE in roles
        else roles[0]
    )
    _failures(results, role).append(
        "the float64 oracle outputs changed after the oracle child wrote them"
    )
    return {}
  return oracle


def _run_device_oracle_child(
    *,
    children_dir: str,
    item_bytes: bytes,
    item_sha256: str,
    config_name: str,
    options: TaskOptions,
    nonce: str,
    checked: _Sequence[int],
    child_env: _Callable[[_Mapping[str, str], str], dict[str, str]],
    run_child_now: _Callable[..., tuple[dict[str, Any], list[Any], float]],
    host_inputs_path: str = "",
    role_path: str = "",
    digest_seed: int = 0,
    host_inputs_fds: tuple[int, ...] = (),
    multihost_env: _Mapping[str, str] | None = None,
) -> dict[str, Any]:
  """Runs the oracle child of a task on the device of the roles, in float32.

  The child runs after the last role block, so no role code runs while its
  outputs exist.

  Args:
    children_dir: The task's children directory.
    item_bytes: The serialized item file.
    item_sha256: Its SHA-256.
    config_name: The config.
    options: The task options.
    nonce: The task nonce.
    checked: The sample positions whose outputs are checked. The oracle runs on
      them.
    child_env: Builds a child's environment.
    run_child_now: Runs a child.
    host_inputs_path: The host-made inputs that the roles used, or "".
    role_path: The reference's package path, from `_oracle_role_path`, or "".
    digest_seed: The task's input digest seed. The child reports the digests of
      its inputs with it, to compare with the roles' digests.
    host_inputs_fds: The sealed host-made inputs that the roles used, in place
      of `host_inputs_path`, or ().
    multihost_env: On several hosts, the JAX multi-host variables of the child
      (`multihost_lib.MultihostSession.child_env`), or None on one host.

  Returns:
    The child's header.

  Raises:
    WorkerError: If the child fails.
  """
  paths = _stage_auxiliary_child(
      children_dir, f"{ORACLE_CHILD}_device", item_bytes
  )
  spec = ChildSpec(
      role=ORACLE_CHILD,
      block=0,
      positions=(),
      rewarm_samples=0,
      item_path=paths.item_path,
      item_sha256=item_sha256,
      config_name=config_name,
      trace_dir=paths.trace_dir,
      work_dir=paths.work_dir,
      nonce=nonce,
      fingerprint_seed=0,
      keep_output_positions=tuple(checked),
      num_warmups=options.num_warmups,
      num_executions=options.num_executions,
      seed=options.seed,
      timing_mode=options.timing_mode,
      role_path=role_path,
      digest_seed=digest_seed,
      oracle_prep=True,
      oracle_on_device=True,
      host_inputs_path=host_inputs_path,
      host_inputs_fds=host_inputs_fds,
  )
  with _oracle_cache_env(paths.child_dir, ORACLE_CHILD) as cache_env:
    env = child_env(cache_env, paths.tmp_dir)
    if multihost_env:
      env.update(multihost_env)
    header, _, _ = run_child_now(spec, env)
  if header.get("status") != "EXECUTE_SUCCESS":
    raise WorkerError(
        "oracle: "
        + str(header.get("error_message") or "the oracle child failed")
    )
  return header


def _check_against_baseline(
    results: dict[str, Any],
    runs: _Mapping[str, _RoleRun],
    output_dir: str,
    golden_path: str,
    oracle: _Mapping[int, _Sequence[np.ndarray]],
    atol: float,
    rtol: float,
    oracle_name: str = baseline_lib.ORACLE_NAME,
    oracle_device: xloop_item_pb2.OracleDevice = (
        xloop_item_pb2.OracleDevice.ORACLE_DEVICE_UNSPECIFIED
    ),
) -> None:
  """Compares each role with the oracle, and candidates with goldens.

  Also writes each role's checked outputs to `outputs_<role>.npz` in the task
  directory, in the goldens' format, so that a run on the baseline's platform
  can make goldens. The reference gets an oracle error too, so that a
  candidate's error can be judged against it: both roles are measured against
  the same oracle outputs.

  Args:
    results: Receives `<role>_golden_compare` and `<role>_oracle_error`, as
      proto3 JSON objects, and notes.
    runs: The runs of the roles.
    output_dir: The task directory.
    golden_path: The goldens, or "".
    oracle: The oracle outputs by sample position, or empty.
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    oracle_name: The name of the oracle, for `OracleError.oracle`.
    oracle_device: The `OracleDevice` that the oracle ran on, for
      `OracleError.device`. `ORACLE_DEVICE_UNSPECIFIED` leaves it unset.
  """
  goldens = baseline_lib.load_samples(golden_path) if golden_path else {}
  for role, run in runs.items():
    outputs: dict[int, list[np.ndarray]] = {}
    for position, leaves in run.kept.items():
      decoded = [compare_lib.decode_leaf(leaf) for leaf in leaves]
      arrays = [leaf for leaf in decoded if isinstance(leaf, np.ndarray)]
      if len(arrays) == len(decoded):
        outputs[int(position)] = arrays
    baseline_lib.save_samples(
        os.path.join(output_dir, f"outputs_{role}.npz"), outputs
    )
    notes = results.setdefault(f"{role}_timing_notes", [])
    if goldens and role != input_utils.REFERENCE_ROLE:
      compare, note = baseline_lib.golden_compare(outputs, goldens, atol, rtol)
      results[f"{role}_golden_compare"] = json_format.MessageToDict(
          compare, preserving_proto_field_name=True
      )
      if note:
        notes.append(note)
    if oracle:
      error, note = baseline_lib.oracle_error(
          outputs, oracle, oracle_name, device=oracle_device
      )
      if error is not None:
        results[f"{role}_oracle_error"] = json_format.MessageToDict(
            error, preserving_proto_field_name=True
        )
      if note:
        notes.append(note)


def _supported_kwargs(
    function: _Callable[..., Any], **candidates: Any
) -> dict[str, Any]:
  """Returns the candidates that `function` takes as keyword arguments.

  The measurement libraries gain arguments over time, so the worker passes a
  new one only to a library that takes it.

  Args:
    function: The library function.
    **candidates: Keyword arguments to pass if `function` takes them.

  Returns:
    The candidates whose names are parameters of `function`.
  """
  parameters = inspect.signature(function).parameters
  return {
      name: value for name, value in candidates.items() if name in parameters
  }


def _inputs_child_header(
    spec: ChildSpec,
    item: xloop_item_pb2.XLoopItem,
    lib: Any,
    config: xloop_item_pb2.InputGenerationConfig,
    phases: dict[str, float],
    environment: Any,
) -> dict[str, Any]:
  """Fills the input cache: runs only the item's input-generation code.

  No role code is written or imported. The child's compile cache is the
  task's input cache, so the programs it compiles (input generation and the
  input digest) are there for the parent to copy into each role's cache.
  The inputs are made under the config's mesh, like in a role's child, so
  that the cached programs are the sharded ones that the roles run.

  Args:
    spec: The child's spec, with `inputs_only` set.
    item: The item.
    lib: The JAX measurement library.
    config: The input-generation config.
    phases: Phase times so far, updated in place.
    environment: What `describe_environment` returned.

  Returns:
    The header to send.

  Raises:
    WorkerError: If the library cannot warm input programs.
  """
  warm = getattr(lib, "warm_input_programs", None)
  if warm is None:
    raise WorkerError("this measurement library cannot warm input programs")
  with _prepend_sys_path(spec.work_dir):
    start = time.perf_counter()
    input_module = _materialize_input_generation(config, spec.work_dir)
    mesh = _child_mesh(item, config, input_module)
    with _mesh_context(mesh):
      input_generator = _input_generator(item, lib, input_module)
    input_generator = _with_mesh_inputs(
        item, mesh, input_module, input_generator
    )
    phases["item_load"] = time.perf_counter() - start
    warmup_keys, actual_keys = lib.sample_keys(
        spec.seed, spec.num_warmups, spec.num_executions
    )
    with _mesh_context(mesh):
      phases.update(
          warm(input_generator, warmup_keys, actual_keys, spec.digest_seed)
      )
  return {
      "status": "EXECUTE_SUCCESS",
      "role": INPUTS_CHILD,
      "phase_sec": _jsonable(phases),
      "environment": _jsonable(environment),
  }


def _failure_header(e: BaseException) -> dict[str, Any]:
  return {
      "status": "EXECUTE_ERROR",
      "error_message": str(e),
      "traceback": traceback.format_exc(),
  }


def run_child(spec: ChildSpec, result_fd: int) -> int:
  """Entry point of a child process: runs one block, sends the result.

  Args:
    spec: What to run.
    result_fd: Write end of the result pipe.

  Returns:
    A process exit code: 0 on success, 1 on failure.
  """
  arrays: list[np.ndarray] = []
  try:
    header = _child_block(spec, arrays)
    # Encoded inside the handler: an output that cannot be encoded, such as
    # an object array, is reported like any other failure.
    payload = encode_payload(header, arrays)
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Role code can raise anything; the child reports it over the pipe.
    logger.exception("child for %s block %d failed", spec.role, spec.block)
    header = _failure_header(e)
    payload = encode_payload(header, [])
  code = 0 if header["status"] == "EXECUTE_SUCCESS" else 1
  try:
    _write_all(result_fd, payload)
    os.close(result_fd)
  finally:
    # Also when the write fails: a rank must never reach the interpreter's
    # shutdown, which can wait for the other ranks forever.
    if _is_one_of_several_torch_ranks():
      _exit_without_shutdown(code)
    if _is_jax_child_of_several_hosts():
      _leave_jax_distributed_run(code)
  return code


def _is_one_of_several_torch_ranks() -> bool:
  """Whether this child is one rank of a PyTorch run over several processes.

  The engine sets `WORLD_SIZE` only for those; JAX children over several
  hosts join their run through `jax.distributed` instead.

  Returns:
    True for a rank of a PyTorch run with `WORLD_SIZE` above 1.
  """
  if "torch" not in sys.modules:
    return False
  try:
    return int(os.environ.get("WORLD_SIZE", "") or 1) > 1
  except ValueError:
    return False


def _is_jax_child_of_several_hosts() -> bool:
  """Whether this child is a JAX child of a run over several hosts.

  The parent sets `_MULTIHOST_NUM_PROCESSES_ENV` only for those.

  Returns:
    True when the host count of the run is above 1.
  """
  try:
    return int(os.environ.get(_MULTIHOST_NUM_PROCESSES_ENV, "") or 1) > 1
  except ValueError:
    return False


def _leave_jax_distributed_run(code: int) -> None:
  """Ends a JAX child of a multi-host run, after its result is sent.

  The child first waits in the shutdown barrier of `jax.distributed`, for at
  most `_JAX_SHUTDOWN_TIMEOUT_SEC`, so that the children of all hosts leave
  together. A barrier that fails or does not end, for example because a host
  is gone, does not hold the child: its result is already in the pipe. The
  child then exits at once, like a PyTorch rank, and never waits in the
  shutdown again at interpreter exit.

  Args:
    code: The exit code.
  """
  errors: list[Exception] = []

  def shut_down() -> None:
    jax = sys.modules.get("jax")
    if jax is None:
      return
    try:
      jax.distributed.shutdown()
    except Exception as e:  # pylint: disable=broad-exception-caught
      # The coordination service reports a host that left with any error.
      errors.append(e)

  thread = threading.Thread(
      target=shut_down, name="xloop-jax-shutdown", daemon=True
  )
  thread.start()
  thread.join(_JAX_SHUTDOWN_TIMEOUT_SEC)
  if thread.is_alive():
    logger.warning(
        "the jax.distributed shutdown barrier did not end in %g s; the child"
        " leaves without it",
        _JAX_SHUTDOWN_TIMEOUT_SEC,
    )
  elif errors:
    logger.warning("the jax.distributed shutdown barrier failed: %s", errors[0])
  _exit_without_shutdown(code)


def _exit_without_shutdown(code: int) -> None:
  """Ends a child of several processes at once, after its result is sent.

  At interpreter exit, torch_tpu shuts its runtime down, and that shutdown
  waits in `torch.distributed.barrier()` for every rank. That wait can block a
  rank forever, which held whole tasks until the worker timeout. A JAX child
  of a multi-host run comes here after its bounded shutdown barrier (see
  `_leave_jax_distributed_run`). The result is already in the pipe, so
  nothing is lost.

  Args:
    code: The exit code.
  """
  logging.shutdown()
  for stream in (sys.stdout, sys.stderr):
    try:
      stream.flush()
    except (OSError, ValueError):
      pass
  os._exit(code)  # pylint: disable=protected-access


def _run_child_in_process(
    spec: ChildSpec,
) -> tuple[dict[str, Any], list[np.ndarray]]:
  """Runs one block in this process, for `--in_process`.

  The modules of the block are removed from `sys.modules` afterwards, so the
  next block imports its own.

  Args:
    spec: What to run.

  Returns:
    The header and the arrays, as a child would send them.
  """
  before = set(sys.modules)
  arrays: list[np.ndarray] = []
  try:
    header = _child_block(spec, arrays)
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Role code can raise anything; it is reported like a child failure.
    logger.exception("block %s/%d failed", spec.role, spec.block)
    header, arrays = _failure_header(e), []
  roots = [os.path.realpath(p) for p in (spec.work_dir, spec.role_path) if p]

  def under_roots(path: str) -> bool:
    real = os.path.realpath(path)
    return any(os.path.commonpath([root, real]) == root for root in roots)

  for name in set(sys.modules) - before:
    locations = _module_locations(sys.modules.get(name))
    if name.startswith("xloop_") or any(map(under_roots, locations)):
      del sys.modules[name]
  # Round-trips the payload, so that this mode exercises the same decoder.
  return decode_payload(encode_payload(header, arrays))


def _module_locations(module: Any) -> list[str]:
  """Returns the absolute paths that a module was loaded from.

  A namespace package (PEP 420) has no `__file__`, only the directories of
  its search path, so those count too.

  Args:
    module: A module from `sys.modules`, or None.

  Returns:
    Its file, its spec's origin and its package directories.
  """
  if module is None:
    return []
  locations: list[Any] = [getattr(module, "__file__", None)]
  module_spec = getattr(module, "__spec__", None)
  if module_spec is not None:
    locations.append(module_spec.origin)
    locations.extend(module_spec.submodule_search_locations or ())
  locations.extend(getattr(module, "__path__", None) or ())
  return [
      path
      for path in locations
      if isinstance(path, str) and path and os.path.isabs(path)
  ]


# ----------------------------------------------------------------------------
# Parent side.


def _worker_command() -> list[str]:
  """Returns the argv prefix that starts a child process.

  `XLOOP_WORKER_CMD` wins. Without it, a Bazel build runs the `xloop_worker`
  binary that its runfiles hold next to this module. A pip install has no
  such binary, so it runs the package's entry point with this interpreter.
  A `.par` or zip build also has no sibling file, so it takes that fallback
  too, and needs `XLOOP_WORKER_CMD`. A command in `XLOOP_WORKER_CMD` must
  exec the worker in place, not start it as a child of its own: each child
  checks that the engine is its direct parent (`die_with_parent`).
  """
  override = os.environ.get(WORKER_CMD_ENV, "").strip()
  if not override:
    sibling = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), _WORKER_BINARY
    )
    if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
      return [sibling]
    # `-P` keeps the child's work directory, which a role can write, off
    # `sys.path` before the child reads its secrets.
    safe_path = ["-P"] if sys.version_info >= (3, 11) else []
    return [sys.executable, *safe_path, "-m", _WORKER_MODULE]
  command = shlex.split(override)
  # Children start in their own work directory, so a relative path to the
  # worker binary would no longer resolve.
  if command and os.sep in command[0] and os.path.exists(command[0]):
    command[0] = os.path.abspath(command[0])
  return command


# PR_SET_PDEATHSIG from <linux/prctl.h>.
_PR_SET_PDEATHSIG = 1

# The process group id of every child that runs now. `kill_active_children`
# kills them, for example from a SIGTERM handler, so that no child outlives the
# task and keeps its chip lease.
_ACTIVE_CHILD_GROUPS: set[int] = set()

# The C library, loaded at most once: see `_libc_prctl`.
_LIBC: dict[str, Any] = {}

# PR_SET_CHILD_SUBREAPER from <linux/prctl.h>.
_PR_SET_CHILD_SUBREAPER = 36

# Held while a child starts and joins `_ACTIVE_CHILD_GROUPS`, and while
# `_kill_leftover_processes` looks for leftovers, so that a child that has
# just started is never taken for one.
_CHILD_START_LOCK = threading.Lock()

# "since_ticks": when this process asked for its descendants' orphans, in
# clock ticks since boot (`_adopt_orphans`).
_ORPHANS: dict[str, int] = {}

# How often `_kill_leftover_processes` looks for leftovers, and how long it
# waits for each round of them to exit.
_LEFTOVER_ROUNDS = 20
_LEFTOVER_REAP_SEC = 5.0

# Every file that the engine opens in a task directory is opened without
# following a symlink at its path.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

# Where a verbose child writes: this process's stderr.
_STDERR_FD = 2

# The compile caches that each local rank of a PyTorch child gets for itself.
_RANK_CACHE_ENV = (
    "JAX_COMPILATION_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_TPU_TIER2_COMPILATION_CACHE",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
)


def kill_active_children() -> None:
  """Kills the process group of every child that runs now.

  Safe to call from a signal handler: it only calls `os.killpg`, and it does
  not reap the children. A grandchild that left its group with `setsid` is
  not killed: there is no cgroup or PID namespace around the children.
  """
  for group in tuple(_ACTIVE_CHILD_GROUPS):
    try:
      os.killpg(group, signal.SIGKILL)
    except OSError:
      pass


def _libc_prctl() -> Any:
  """Returns the C library's `prctl`, or None off Linux or without it.

  The library is loaded at most once per process and then kept.
  """
  if not sys.platform.startswith("linux"):
    return None
  if "libc" not in _LIBC:
    try:
      _LIBC["libc"] = ctypes.CDLL(None, use_errno=True)
    except OSError:
      _LIBC["libc"] = None
  return getattr(_LIBC["libc"], "prctl", None)


def _boot_clock_ticks() -> int:
  """Returns the time since boot in clock ticks, as `/proc` start times are.

  Raises:
    OSError: If `/proc/uptime` cannot be read.
  """
  with open("/proc/uptime", "rb") as f:
    seconds = float(f.read().split()[0])
  return int(seconds * os.sysconf("SC_CLK_TCK"))


def _adopt_orphans() -> None:
  """Makes this process the parent of its descendants' orphans, on Linux.

  A process that a child starts with `setsid` leaves the child's process
  group, so `_kill_group` misses it. When its parent ends, the kernel gives
  it to its nearest living ancestor that asked for orphans
  (`PR_SET_CHILD_SUBREAPER`), instead of to the init process. Then
  `_kill_leftover_processes` can find it. Off Linux, or if the request fails,
  this does nothing.
  """
  if "since_ticks" in _ORPHANS:
    return
  prctl = _libc_prctl()
  if prctl is None or prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
    return
  try:
    _ORPHANS["since_ticks"] = _boot_clock_ticks()
  except (OSError, ValueError, IndexError):
    pass


@dataclasses.dataclass(frozen=True)
class _ProcessStat:
  """The fields of `/proc/<pid>/stat` that `_leftover_processes` reads.

  Attributes:
    state: The state letter, for example "Z" for a process that has exited.
    parent: The process ID of the parent.
    group: The process group ID.
    session: The session ID.
    start_ticks: The start time, in clock ticks since boot.
  """

  state: str
  parent: int
  group: int
  session: int
  start_ticks: int


def _process_stat(pid: int) -> _ProcessStat | None:
  """Returns the `/proc` status of a process, or None if it is gone."""
  try:
    with open(f"/proc/{pid}/stat", "rb") as f:
      data = f.read()
  except OSError:
    return None
  # The command name, in parentheses, can hold spaces and parentheses.
  fields = data[data.rfind(b")") + 2 :].split()
  try:
    return _ProcessStat(
        state=fields[0].decode("ascii"),
        parent=int(fields[1]),
        group=int(fields[2]),
        session=int(fields[3]),
        start_ticks=int(fields[19]),
    )
  except (IndexError, ValueError, UnicodeDecodeError):
    return None


def _leftover_processes() -> list[tuple[int, str]]:
  """Returns the orphans that this process took over, with their states.

  A leftover is a child of this process in another session that is not a
  running child (`_ACTIVE_CHILD_GROUPS`), and that started after this process
  asked for orphans (`_adopt_orphans`). Every child that the engine starts is
  in `_ACTIVE_CHILD_GROUPS` until it is reaped. A process that the caller
  started before the engine asked for orphans is never a leftover.

  Returns:
    The process ID and state letter of each leftover.
  """
  since = _ORPHANS.get("since_ticks")
  if since is None:
    return []
  me = os.getpid()
  session = os.getsid(0)
  leftovers = []
  for name in os.listdir("/proc"):
    if not name.isdigit():
      continue
    pid = int(name)
    proc_stat = _process_stat(pid)
    if (
        proc_stat is None
        or proc_stat.parent != me
        or proc_stat.session == session
        or pid in _ACTIVE_CHILD_GROUPS
        or proc_stat.group in _ACTIVE_CHILD_GROUPS
        or proc_stat.start_ticks < since
    ):
      continue
    leftovers.append((pid, proc_stat.state))
  return leftovers


def _reap(pid: int, deadline: float) -> None:
  """Reaps a child that is not a `subprocess.Popen`, until `deadline`."""
  while True:
    try:
      done, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
      return
    if done or time.monotonic() >= deadline:
      return
    time.sleep(_EXIT_POLL_SEC)


def _kill_leftover_processes() -> int:
  """Kills and reaps the processes that children left behind, on Linux.

  See `_leftover_processes`. A task calls this before its first child, so
  that no leftover of an earlier task can change what that child makes, and
  before its oracle children, so that no leftover of a role can change their
  files or hold their device. Killing a leftover can leave its own children
  to this process, so this looks again until it finds none.

  Returns:
    How many processes it killed.
  """
  killed = 0
  with _CHILD_START_LOCK:
    for _ in range(_LEFTOVER_ROUNDS):
      leftovers = _leftover_processes()
      if not leftovers:
        break
      for pid, state in leftovers:
        if state != "Z":
          with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
          killed += 1
      deadline = time.monotonic() + _LEFTOVER_REAP_SEC
      for pid, _ in leftovers:
        _reap(pid, deadline)
  if killed:
    logger.warning("killed %d processes that the children left behind", killed)
  return killed


def die_with_parent(parent_pid: int) -> None:
  """Has the kernel kill this child process when its parent dies.

  A child calls this first, before it loads any code of the item. On Linux it
  asks for SIGKILL at the death of its parent (`PR_SET_PDEATHSIG`). Then it
  checks that its parent is still `parent_pid`. A parent that died before the
  request cannot send the signal any more: the child already belongs to
  another process. The check finds that case, so no child runs on without
  its parent.

  The kernel sends the signal when the parent thread that started the child
  ends, not the parent process. The engine starts and collects each child on
  one thread (`_run_child_process`, `_run_torch_ranks`), so that thread
  outlives the child.

  Args:
    parent_pid: The process ID of the engine process that started this child.

  Raises:
    WorkerError: If the request fails, or if the parent of this process is not
      `parent_pid`.
  """
  # This runs when the child starts, after the interpreter started and the
  # worker modules were imported, so the child had no death signal until now.
  # The parent check below bounds that window: a parent that died in it is
  # found here.
  prctl = _libc_prctl()
  if prctl is not None and prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0):
    raise WorkerError(
        f"cannot ask for the parent death signal: errno {ctypes.get_errno()}"
    )
  actual = os.getppid()
  if actual != parent_pid:
    raise WorkerError(
        f"the parent process {parent_pid} is gone (the parent is now"
        f" {actual}), so the child stops. If the parent still runs, a"
        f" {WORKER_CMD_ENV} wrapper may start the worker as a child of its"
        " own: it must exec the worker in place. A PID namespace around the"
        " child can also cause this."
    )


# PR_SET_DUMPABLE from <linux/prctl.h>.
_PR_SET_DUMPABLE = 4


def make_undumpable() -> None:
  """Stops other processes of the same user from reading this process.

  On Linux, a process that is not dumpable keeps other processes of its user
  out of its `/proc/<pid>` entries that need ptrace access, such as `fd`,
  `mem` and `environ` (proc(5), `PR_SET_DUMPABLE` in prctl(2)). The parent
  calls this before a task's first child, so that no child can open the
  parent's descriptors, such as the sealed host-made inputs, or read its
  memory, such as the oracle outputs and the other roles' outputs. Each child
  calls it before any code of the item runs, so that no other child, or a
  process that one left behind, can read its inputs or outputs. The process
  can then not be traced or dumped by its user. Off Linux this does nothing.
  """
  prctl = _libc_prctl()
  if prctl is not None:
    prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
  """Kills a child's process group, including anything it left behind.

  A child that is already reaped is skipped: its process group id may belong
  to another process by now.

  Args:
    proc: The child.
  """
  if proc.returncode is None:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
      pass
  try:
    proc.wait(timeout=10)
  except subprocess.TimeoutExpired:
    logger.warning("child %d did not exit after SIGKILL", proc.pid)
    return
  _ACTIVE_CHILD_GROUPS.discard(proc.pid)


def _wait_without_reaping(pid: int, deadline: float) -> None:
  """Waits until a child exits, and leaves it unreaped.

  Args:
    pid: The child.
    deadline: `time.monotonic()` value to give up at.

  Raises:
    TimeoutError: At the deadline.
  """
  while True:
    if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
      return
    if time.monotonic() >= deadline:
      raise TimeoutError("the child did not exit before the deadline")
    time.sleep(_EXIT_POLL_SEC)


def _log_tail(path: str, limit: int = 4000) -> str:
  try:
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | _O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
      f.seek(0, os.SEEK_END)
      f.seek(max(0, f.tell() - limit))
      return f.read().decode("utf-8", errors="replace")
  except OSError:
    return ""


def _run_child_process(
    spec: ChildSpec,
    env: _Mapping[str, str],
    deadline: float,
    verbose: bool,
    exit_grace_sec: float | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
  """Starts one child, reads its result and reaps its process group.

  Args:
    spec: What to run.
    env: The child's complete environment.
    deadline: `time.monotonic()` value at which the task times out.
    verbose: Let the child write to this process's stdout and stderr.
    exit_grace_sec: See `_collect_child`.

  Returns:
    The header and the arrays the child sent.

  Raises:
    WorkerTimeoutError: At the deadline. The child's group is killed.
    WorkerError: If the child sent no usable result.
  """
  return _collect_child(
      _start_child(spec, env, verbose), deadline, verbose, exit_grace_sec
  )


@dataclasses.dataclass(frozen=True)
class _StartedChild:
  """A child process that runs, and the read end of its result pipe."""

  spec: ChildSpec
  proc: subprocess.Popen[bytes]
  read_fd: int
  log_path: str


def _start_child(
    spec: ChildSpec, env: _Mapping[str, str], verbose: bool
) -> _StartedChild:
  """Starts one child process. See `_run_child_process`."""
  log_path = os.path.join(os.path.dirname(spec.work_dir), "child.log")
  # Closed once the child has started: the child then has its own copy.
  secrets_file = _child_secrets_file(spec)
  read_fd, write_fd = os.pipe()
  try:
    argv = _worker_command() + spec.argv(write_fd, secrets_file.fileno())
    log_fd = os.open(
        log_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC | _O_NOFOLLOW,
        0o644,
    )
    with _CHILD_START_LOCK, os.fdopen(log_fd, "wb") as log:
      # No `preexec_fn`: the child itself has the kernel kill it if this
      # process dies without cleanup (`die_with_parent`), with the PID in its
      # secrets file.
      proc = subprocess.Popen(
          argv,
          cwd=spec.work_dir,
          env=dict(env),
          stdin=subprocess.DEVNULL,
          # With `verbose`, both streams go to this process's stderr, so that
          # its stdout keeps only its own JSON.
          stdout=_STDERR_FD if verbose else log,
          stderr=None if verbose else subprocess.STDOUT,
          # The lease's lock descriptors, so that the chips stay leased while
          # the child runs, even if this process dies.
          pass_fds=(
              write_fd,
              secrets_file.fileno(),
              *chip_broker.inherited_lease_fds(env),
              *spec.host_inputs_fds,
          ),
          # Its own process group, which `_kill_group` kills as a whole.
          start_new_session=True,
      )
      # Under the lock: `_kill_leftover_processes` must not take it for a
      # leftover.
      _ACTIVE_CHILD_GROUPS.add(proc.pid)
  except BaseException:
    os.close(read_fd)
    os.close(write_fd)
    secrets_file.close()
    raise
  os.close(write_fd)
  secrets_file.close()
  return _StartedChild(spec, proc, read_fd, log_path)


def _collect_child(
    started: _StartedChild,
    deadline: float,
    verbose: bool,
    exit_grace_sec: float | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
  """Reads the result of a started child and reaps its process group.

  Args:
    started: From `_start_child`.
    deadline: `time.monotonic()` value at which the task times out.
    verbose: Whether the child writes to this process's stdout and stderr.
    exit_grace_sec: How long a child that has closed its result pipe may take to
      exit before its group is killed. With a result, the result is kept.
      Without one, the child fails with a `WorkerError`. None waits until
      `deadline` and then fails the task.

  Returns:
    The header and the arrays the child sent.

  Raises:
    WorkerTimeoutError: At the deadline. The child's group is killed.
    WorkerError: If the child sent no usable result.
  """
  spec = started.spec
  try:
    try:
      try:
        data = _read_until_eof(started.read_fd, deadline, _payload_limit(spec))
      except WorkerError as e:
        # Named, so that the result blames the role that sent too much.
        raise WorkerError(f"{spec.role} block {spec.block}: {e}") from e
    finally:
      os.close(started.read_fd)
    return _finish_child(started, data, deadline, verbose, exit_grace_sec)
  except BaseException as e:
    # Whatever ends the wait, a timeout, an OSError or KeyboardInterrupt, the
    # child's group must not keep running.
    _kill_group(started.proc)
    if isinstance(e, TimeoutError):
      raise WorkerTimeoutError(
          f"{spec.role} block {spec.block} did not finish in time"
      ) from e
    raise


def _finish_child(
    started: _StartedChild,
    data: bytes,
    deadline: float,
    verbose: bool,
    exit_grace_sec: float | None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
  """Reaps a child that closed its result pipe, and decodes its result.

  Args:
    started: From `_start_child`.
    data: Everything the child sent.
    deadline: `time.monotonic()` value at which the task times out.
    verbose: Whether the child writes to this process's stderr.
    exit_grace_sec: See `_collect_child`.

  Returns:
    The header and the arrays the child sent.

  Raises:
    TimeoutError: If the child did not exit in time.
    WorkerError: If the child sent no usable result.
  """
  spec, proc, log_path = started.spec, started.proc, started.log_path
  exit_deadline = deadline
  if exit_grace_sec is not None:
    exit_deadline = min(deadline, time.monotonic() + exit_grace_sec)
  try:
    _wait_without_reaping(proc.pid, exit_deadline)
  except TimeoutError:
    if exit_grace_sec is None:
      raise
    if not data:
      if exit_deadline >= deadline:
        raise
      # Not a task timeout: this host must still join the agreement on the
      # block, so that its peers fail with it. `_collect_child` kills it.
      raise WorkerError(
          f"{spec.role} block {spec.block}: the child sent no result and did"
          f" not exit in {exit_grace_sec:.0f} s\n{_log_tail(log_path)}"
      ) from None
    logger.warning(
        "%s block %d sent its result but did not exit in %.0f s; killing it",
        spec.role,
        spec.block,
        exit_grace_sec,
    )
  # The child has exited but is not reaped yet, so its process group id
  # cannot be reused: this kills only what the child left behind.
  _kill_group(proc)
  if not data:
    raise WorkerError(
        f"{spec.role} block {spec.block}: the child exited with code"
        f" {proc.returncode} and sent no result\n{_log_tail(log_path)}"
    )
  try:
    header, arrays = decode_payload(data)
  except WorkerError as e:
    # The child wrote this payload, so its text belongs to the role. Without
    # the prefix, `config_blame` could read candidate text as a host fault.
    raise WorkerError(f"{spec.role} block {spec.block}: {e}") from e
  if header.get("status") != "EXECUTE_SUCCESS" and not verbose:
    header["log_tail"] = _log_tail(log_path)
  return header, arrays


def _reset_dir(path: str) -> None:
  """Removes `path` if it exists, then creates it empty."""
  if os.path.islink(path):
    os.unlink(path)
  elif os.path.exists(path):
    shutil.rmtree(path)
  os.makedirs(path)


def check_output_dir(output_dir: str) -> None:
  """Refuses a task directory that another user could control.

  On a shared host, another user could create the directory first, or a
  symlink in its place, or own or freely write one of its parents, and so
  control or read what the engine writes.

  Each existing parent must belong to this user or to root, must be a
  directory or a symlink, and must not be writable by everyone unless it has
  the sticky bit (like `/tmp`). A symlinked parent is allowed when this user
  or root owns it, because system paths are often links (`/tmp` on macOS). The
  parents of its target are checked too.

  Args:
    output_dir: The task directory. A missing directory passes if its existing
      parents pass.

  Raises:
    WorkerError: If the directory is a symlink, is not a directory, belongs to
      another user, or has a parent that fails the checks above.
  """
  path = os.path.abspath(output_dir)
  try:
    st = os.lstat(path)
  except FileNotFoundError:
    st = None
  if st is not None and stat.S_ISLNK(st.st_mode):
    raise WorkerError(f"{path} is a symlink")
  if not hasattr(os, "getuid"):
    return  # No owners to check.
  uid = os.getuid()
  if st is not None:
    if st.st_uid != uid:
      raise WorkerError(f"{path} belongs to another user (uid {st.st_uid})")
    if not stat.S_ISDIR(st.st_mode):
      raise WorkerError(f"{path} is not a directory")
  parent = os.path.dirname(path)
  for directory in _ancestors(parent) + _ancestors(os.path.realpath(parent)):
    try:
      st = os.lstat(directory)
    except FileNotFoundError:
      continue  # Created later, by this user.
    if st.st_uid not in (uid, 0):
      raise WorkerError(
          f"{directory}, a parent of {path}, belongs to another user (uid"
          f" {st.st_uid})"
      )
    if stat.S_ISLNK(st.st_mode):
      continue  # The parents of its target are in the second list.
    if not stat.S_ISDIR(st.st_mode):
      raise WorkerError(f"{directory}, a parent of {path}, is not a directory")
    if st.st_mode & stat.S_IWOTH and not st.st_mode & stat.S_ISVTX:
      raise WorkerError(
          f"{directory}, a parent of {path}, is writable by every user and"
          " has no sticky bit"
      )


def _ancestors(path: str) -> list[str]:
  """Returns `path` and each of its parents, up to the root."""
  ancestors = [path]
  while os.path.dirname(ancestors[-1]) != ancestors[-1]:
    ancestors.append(os.path.dirname(ancestors[-1]))
  return ancestors


def _tree_manifest(path: str) -> str:
  """Hashes the names, types, sizes and change times of the entries in `path`.

  The change time (`st_ctime`) moves on every write and cannot be set by a
  user, so a file that is written and then given back its old modification
  time still changes the manifest. Bytecode caches count too: Python imports
  a `.pyc` file whose header matches its source even when it writes none. A
  symlink counts with its target string, and a symlinked directory is not
  followed.

  Args:
    path: A directory, possibly missing.

  Returns:
    A hex digest. Missing and empty directories give the same digest. If an
    entry cannot be read, a new random value, so that every comparison fails.
  """
  digest = hashlib.sha256()
  if not path or not os.path.isdir(path):
    return digest.hexdigest()
  errors: list[OSError] = []
  try:
    for root, dirs, files in os.walk(path, onerror=errors.append):
      dirs.sort()
      for name in [*dirs, *sorted(files)]:
        full = os.path.join(root, name)
        st = os.lstat(full)
        target = os.readlink(full) if stat.S_ISLNK(st.st_mode) else ""
        relative = os.path.relpath(full, path)
        digest.update(
            f"{relative}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}|"
            f"{st.st_mode}|{target}\n".encode("utf-8", "surrogateescape")
        )
  except OSError as e:
    errors.append(e)
  if errors:
    logger.warning("cannot read the tree %s: %s", path, errors[0])
    return f"unreadable:{secrets.token_hex(16)}"
  return digest.hexdigest()


def _slice_chip_count(shape: str) -> int | None:
  """Returns the chip count of a slice shape such as `2x2` or `v6e=2x4`.

  Args:
    shape: A slice shape, possibly with a platform prefix.

  Returns:
    The product of the dimensions, or None if `shape` is not a slice shape
    or a dimension is below 1.
  """
  dims = shape.split("=", 1)[-1].split(":", 1)[-1].split("x")
  try:
    sizes = [int(dim) for dim in dims]
  except ValueError:
    return None
  # Each dimension, not only the product: `-2x-2` is not a slice of 4 chips.
  if any(size < 1 for size in sizes):
    return None
  return math.prod(sizes)


def _task_environment(
    item: xloop_item_pb2.XLoopItem, config_name: str, tpu_topology: str
) -> xloop_item_pb2.ExecutionEnvironment | None:
  """Picks the `execution_environments` entry of one task.

  The matching follows the reference engine. An entry without `slice_shapes`
  applies to any slice. An entry with `slice_shapes` applies only when one of
  them is `tpu_topology`, exactly. Of several such entries, the first wins.
  The reference engine runs every entry that applies as a run of its own. A
  task here runs one environment, so the entry with matching `slice_shapes`
  wins over the entries without them, and two entries without them that both
  apply are an error.

  Args:
    item: The item.
    config_name: The config of the task. Empty means the first.
    tpu_topology: The slice shape of the task. Empty matches an entry when one
      of its `slice_shapes` has as many chips as the config's mesh has devices
      (1 without a mesh), because the parent then does not know the slice.

  Returns:
    The entry, or None if the item has no entries.

  Raises:
    WorkerError: If entries exist but none applies, or if more than one entry
      without `slice_shapes` applies.
  """
  if not item.execution_environments:
    return None
  _, config = select_config(item, config_name)
  mesh_devices = 1
  if config.HasField("mesh"):
    mesh_devices = input_utils.mesh_device_count(config.mesh)
  unsliced: list[int] = []
  for index, environment in enumerate(item.execution_environments):
    if not environment.slice_shapes:
      unsliced.append(index)
    elif tpu_topology and tpu_topology in environment.slice_shapes:
      return environment
    elif not tpu_topology and any(
        _slice_chip_count(shape) == mesh_devices
        for shape in environment.slice_shapes
    ):
      return environment
  target = tpu_topology or f"a slice of {mesh_devices} chips"
  if not unsliced:
    raise WorkerError(
        f"USER_ERROR: no execution environment matches {target}. Declared"
        " slice_shapes:"
        f" {[list(e.slice_shapes) for e in item.execution_environments]}."
        " Add the slice to slice_shapes, or leave slice_shapes empty to allow"
        " any slice."
    )
  if len(unsliced) > 1:
    raise WorkerError(
        f"USER_ERROR: execution environments {unsliced} have no slice_shapes,"
        f" so all of them apply to {target}. A task runs one environment."
        " Give each environment its slice_shapes, or merge them."
    )
  return item.execution_environments[unsliced[0]]


def _item_env(
    item: xloop_item_pb2.XLoopItem,
    config_name: str = "",
    tpu_topology: str = "",
    lease_env: _Mapping[str, str | None] | None = None,
) -> dict[str, str]:
  """Returns the variables an item asks for, the same in every child.

  Args:
    item: The item.
    config_name: The config of the task. Empty means the first.
    tpu_topology: The slice shape of the task; see `_task_environment`.
    lease_env: The chip lease's variables, as `_child_env` applies them. The
      flag variable is chosen from the environment the child gets.

  Returns:
    The variables of the task's `execution_environments` entry, with its
    `xla_flags` appended to the flag variable of the platform (see
    `_xla_flags_env_name`).

  Raises:
    WorkerError: If no entry applies, if an entry sets a variable that only
      the engine sets, or if an `xla_flags` entry is not a single
      `--name[=value]` token.
  """
  environment = _task_environment(item, config_name, tpu_topology)
  if environment is None:
    return {}
  env: dict[str, str] = {}
  for name, value in environment.env.items():
    if env_lib.is_engine_owned(name):
      raise WorkerError(
          f"execution_environments sets {name}, which only the engine sets"
      )
    env[name] = value
  for flag in environment.xla_flags:
    if not _XLA_FLAG_RE.fullmatch(flag):
      raise WorkerError(
          f"USER_ERROR: execution_environments xla_flags entry {flag!r} is not"
          " one --name or --name=value token without whitespace"
      )
  if environment.xla_flags:
    child_environ = dict(os.environ)
    for name, value in (lease_env or {}).items():
      if value is None:
        child_environ.pop(name, None)
      else:
        child_environ[name] = value
    flags_env = _xla_flags_env_name(child_environ)
    existing = child_environ.get(flags_env, "")
    env[flags_env] = " ".join([existing, *environment.xla_flags]).strip()
  return env


def _xla_flags_env_name(environ: _Mapping[str, str]) -> str:
  """Returns the variable that gives an item's `xla_flags` to XLA.

  XLA:TPU reads its flags from `LIBTPU_INIT_ARGS`, and XLA:GPU from
  `XLA_FLAGS`. Each rejects the flags of the other in its own variable. A GPU
  lease sets `CUDA_VISIBLE_DEVICES` (see `chip_broker.Chip.env`), and so does
  a platform that gives the process its GPUs. A `JAX_PLATFORMS` that starts
  with a GPU platform also means GPU. Else the task runs on TPU or CPU, and
  CPU ignores `LIBTPU_INIT_ARGS`.

  Args:
    environ: The environment of the worker.

  Returns:
    `XLA_FLAGS` on GPU, else `LIBTPU_INIT_ARGS`.
  """
  first_platform = environ.get("JAX_PLATFORMS", "").split(",")[0].strip()
  if (
      environ.get(chip_broker.CUDA_SELECTION_ENV, "").strip()
      or first_platform in _GPU_JAX_PLATFORMS
  ):
    return "XLA_FLAGS"
  return "LIBTPU_INIT_ARGS"


# Set only next to the engine's own per-task cache dirs of child processes,
# never in the user's environment. JAX writes a program to the persistent cache
# only if it took longer than this to compile (default 1 s). The engine's small
# programs (input digest, separator, input generation) compile faster, and
# every child would compile them again.
_CACHE_MIN_COMPILE_TIME_ENV = {
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0"
}


def _role_cache_env(task_dir: str, role: str, cache_key: str) -> dict[str, str]:
  """Returns the compile-cache variables of one role's child processes.

  Never used with `in_process`: JAX reads its cache dir once per process, so
  every role would write into the first role's cache.

  Args:
    task_dir: The task directory.
    role: The role.
    cache_key: A random name part for the task, never the task nonce: the child
      can read the variables and the directory names.

  Returns:
    The variables.
  """
  cache = os.path.join(task_dir, _CACHE_DIR, role)
  return {
      **_CACHE_MIN_COMPILE_TIME_ENV,
      "JAX_COMPILATION_CACHE_DIR": os.path.join(cache, "jax"),
      "TORCHINDUCTOR_CACHE_DIR": os.path.join(cache, "inductor"),
      "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": os.path.join(cache, "tier3"),
      "TORCH_TPU_TIER2_COMPILATION_CACHE": f"xloop_{cache_key}_{role}",
  }


def _input_cache_env(task_dir: str) -> dict[str, str]:
  """Returns the compile-cache variables of the input-cache child."""
  cache = os.path.join(task_dir, _CACHE_DIR, INPUTS_CHILD)
  return {
      **_CACHE_MIN_COMPILE_TIME_ENV,
      "JAX_COMPILATION_CACHE_DIR": os.path.join(cache, "jax"),
  }


@contextlib.contextmanager
def _oracle_cache_env(child_dir: str, name: str) -> _Iterator[dict[str, str]]:
  """Gives an oracle child compile caches of its own, for the block.

  An oracle child must not read the caller's persistent compile caches or the
  caches of a role: an entry put there could change the oracle's programs.
  Its caches go in `child_dir`, which the parent empties before the child
  starts. Its torch_tpu tier-2 cache gets a random name, and is removed after
  the block.

  Args:
    child_dir: The oracle child's directory.
    name: The child's name.

  Yields:
    The compile-cache variables.
  """
  cache_env = _role_cache_env(child_dir, name, secrets.token_hex(8))
  try:
    yield cache_env
  finally:
    shutil.rmtree(
        os.path.join(
            _TORCH_TPU_TIER2_ROOT,
            cache_env["TORCH_TPU_TIER2_COMPILATION_CACHE"],
        ),
        ignore_errors=True,
    )


def _remove_entry(path: str) -> None:
  """Removes the file, symlink or directory at `path`, if there is one."""
  if os.path.islink(path) or (
      os.path.lexists(path) and not os.path.isdir(path)
  ):
    os.unlink(path)
  elif os.path.isdir(path):
    shutil.rmtree(path)


def _copy_input_cache(input_cache: str, role_cache: str) -> None:
  """Copies the input cache's JAX entries into a role's cache.

  Only regular files are copied, never symlinks. Whatever is at a destination
  already (a file, a symlink or a directory) is removed first. So is a symlink
  or a file in place of the role cache or of its `jax` directory, so that the
  copy cannot be sent elsewhere.

  Args:
    input_cache: The input cache directory, `cache/inputs`.
    role_cache: The role's cache directory, `cache/<role>`.
  """
  source = os.path.join(input_cache, "jax")
  if not os.path.isdir(source):
    return
  target = os.path.join(role_cache, "jax")
  for directory in (role_cache, target):
    if os.path.islink(directory) or not os.path.isdir(directory):
      _remove_entry(directory)
    os.makedirs(directory, exist_ok=True)
  for name in sorted(os.listdir(source)):
    path = os.path.join(source, name)
    if os.path.islink(path) or not os.path.isfile(path):
      continue
    destination = os.path.join(target, name)
    _remove_entry(destination)
    shutil.copyfile(path, destination, follow_symlinks=False)


def _planted_cache_entries(cache_dirs: _Sequence[str]) -> list[str]:
  """Returns the cache dirs of a role that exist before its first block.

  The parent empties every cache dir when the task starts. So a cache dir
  that exists before the role's first block, even an empty one or a symlink,
  was made by an earlier child of another role.

  Args:
    cache_dirs: From `_role_cache_dirs`.

  Returns:
    The dirs that exist, in order.
  """
  return [path for path in cache_dirs if os.path.lexists(path)]


def _warm_input_cache(
    output_dir: str,
    children_dir: str,
    item_bytes: bytes,
    item_sha256: str,
    config_name: str,
    options: TaskOptions,
    nonce: str,
    digest_seed: int,
    child_env: _Callable[[_Mapping[str, str], str], dict[str, str]],
    run_child_now: _Callable[..., tuple[dict[str, Any], list[Any], float]],
    results: dict[str, Any],
) -> str:
  """Runs the input-cache child, and returns the cache dir, or "".

  The child runs only the item's input-generation code. A failure here does
  not fail the task: the roles then compile their own input programs, as
  without the cache, and the reason goes to `input_cache_note`.

  Args:
    output_dir: The task directory.
    children_dir: The task's children directory.
    item_bytes: The serialized item file.
    item_sha256: Its SHA-256.
    config_name: The config.
    options: The task options.
    nonce: The task nonce.
    digest_seed: The task's input digest seed.
    child_env: Builds a child's environment from cache variables and a private
      temporary directory.
    run_child_now: Runs a child and returns the header, arrays and wall time.
    results: The task results, to record the child's phases in.

  Returns:
    The input cache directory, or "" if it could not be filled.

  Raises:
    WorkerTimeoutError: If the task runs out of time.
  """
  paths = _stage_auxiliary_child(children_dir, INPUTS_CHILD, item_bytes)
  spec = ChildSpec(
      role=INPUTS_CHILD,
      block=0,
      positions=(),
      rewarm_samples=0,
      item_path=paths.item_path,
      item_sha256=item_sha256,
      config_name=config_name,
      trace_dir=paths.trace_dir,
      work_dir=paths.work_dir,
      nonce=nonce,
      fingerprint_seed=0,
      keep_output_positions=(),
      num_warmups=options.num_warmups,
      num_executions=options.num_executions,
      seed=options.seed,
      timing_mode=options.timing_mode,
      digest_seed=digest_seed,
      inputs_only=True,
  )
  env = child_env(_input_cache_env(output_dir), paths.tmp_dir)
  env.update(_child_dump_env(options, env, INPUTS_CHILD, 0))
  try:
    header, _, child_sec = run_child_now(spec, env)
  except WorkerTimeoutError:
    raise
  except WorkerError as e:
    results["input_cache_note"] = f"input cache not used: {e}"
    return ""
  phases = dict(header.get("phase_sec") or {})
  phases["child_wall"] = child_sec
  results["input_cache_phases_sec"] = _jsonable(phases)
  if header.get("status") != "EXECUTE_SUCCESS":
    results["input_cache_note"] = "input cache not used: " + str(
        header.get("error_message") or "the child failed"
    )
    return ""
  return os.path.join(output_dir, _CACHE_DIR, INPUTS_CHILD)


def _role_cache_dirs(
    task_dir: str, role: str, cache_key: str, ranks: int = 1
) -> list[str]:
  """Returns the compile cache dirs of a role.

  Args:
    task_dir: The task directory.
    role: The role.
    cache_key: The random name part of the task's caches.
    ranks: The local ranks of a PyTorch role. Every rank after the first has its
      own torch_tpu tier-2 dir, see `_rank_cache_env`.

  Returns:
    The role's cache dir in the task, then the tier-2 dir of each rank.
  """
  tier2 = os.path.join(_TORCH_TPU_TIER2_ROOT, f"xloop_{cache_key}_{role}")
  return [
      os.path.join(task_dir, _CACHE_DIR, role),
      tier2,
      *(f"{tier2}_rank{rank}" for rank in range(1, ranks)),
  ]


def _tier2_root_problem(root: str = _TORCH_TPU_TIER2_ROOT) -> str:
  """Returns why the torch_tpu tier-2 cache root is unsafe, or "".

  The root is shared by every process on the host. A symbolic link is
  allowed, because torch_tpu's own scripts link the root to a directory in
  /tmp, but only if this user or root owns the link: another user could
  change where the link points at any time. The directory that the root
  resolves to must belong to this user, or be a sticky, world-writable
  directory of root such as /tmp. Otherwise someone else controls where the
  role caches go and what they hold.

  Args:
    root: The root directory.

  Returns:
    The problem, or "" if the root is missing or safe.
  """
  try:
    link_info = os.lstat(root)
  except FileNotFoundError:
    return ""
  kind = "resolves to" if stat.S_ISLNK(link_info.st_mode) else "is"
  if stat.S_ISLNK(link_info.st_mode) and link_info.st_uid not in (
      os.getuid(),
      0,
  ):
    return f"{root} is a symbolic link of another user"
  try:
    info = os.stat(root)
  except FileNotFoundError:
    return f"{root} is a symbolic link to a missing path"
  if not stat.S_ISDIR(info.st_mode):
    return f"{root} {kind} something that is not a directory"
  if info.st_uid == os.getuid():
    return ""
  shared_tmp = stat.S_ISVTX | stat.S_IWOTH
  if info.st_uid == 0 and info.st_mode & shared_tmp == shared_tmp:
    return ""
  return f"{root} {kind} a directory of another user"


def _child_env(
    lease_env: _Mapping[str, str | None],
    item_env: _Mapping[str, str],
    extra_env: _Mapping[str, str],
    cache_env: _Mapping[str, str],
    tmp_dir: str,
) -> dict[str, str]:
  """Builds a child's environment.

  Args:
    lease_env: The chip lease's variables. A None value removes the variable.
    item_env: The item's variables, from `_item_env`.
    extra_env: The engine's extra variables, such as dump flags.
    cache_env: The role's compile caches.
    tmp_dir: The child's private temporary directory.

  Returns:
    The environment.
  """
  env = dict(os.environ)
  # Only the parent talks to the multi-host rendezvous. Role code must not
  # get the token that lets it post there.
  env.pop(_MULTIHOST_TOKEN_ENV, None)
  for name, value in lease_env.items():
    if value is None:
      env.pop(name, None)
    else:
      env[name] = value
  env.update(item_env)
  for name, value in extra_env.items():
    if name in ("XLA_FLAGS", "LIBTPU_INIT_ARGS") and env.get(name):
      value = " ".join([env[name], value]).strip()
    env[name] = value
  env.update(cache_env)
  env.update(
      TMPDIR=tmp_dir, TMP=tmp_dir, TEMP=tmp_dir, PYTHONDONTWRITEBYTECODE="1"
  )
  return env


@contextlib.contextmanager
def _environ_applied(env: _Mapping[str, str]) -> _Iterator[None]:
  """Makes `os.environ` equal to `env` for the block, for `--in_process`.

  A framework that is already loaded keeps the settings it read when it
  loaded, so this matters only for the first block of the process and for
  code that reads the environment while it runs.

  Args:
    env: The environment to set.

  Yields:
    Nothing.
  """
  saved = dict(os.environ)
  os.environ.clear()
  os.environ.update(env)
  try:
    yield
  finally:
    os.environ.clear()
    os.environ.update(saved)


def _pick_checked_samples(
    num_samples: int, num_blocks: int, timing_mode: str
) -> list[int]:
  """Picks the samples whose full outputs are kept and compared.

  A child also keeps the outputs of every sample whose fingerprint the parent
  cannot decide (`fingerprint_lib.overflowed`).

  Args:
    num_samples: Timed samples.
    num_blocks: Blocks per role.
    timing_mode: `module` or `window`. Only the window-mode separator
      fingerprints the samples.

  Returns:
    Positions, sorted. Every position in module mode, because then nothing
    else checks the other samples.
  """
  if timing_mode != "window":
    return list(range(num_samples))
  picked = fingerprint_lib.pick_checked_samples(
      num_samples, num_blocks, secrets.randbits(63)
  )
  return sorted({int(p) for p in picked})


@dataclasses.dataclass
class _RoleRun:
  """What the blocks of one role reported, joined in sample order."""

  per_sample_sec: list[float]
  input_sha256: list[str]
  fingerprints: list[Any]
  kept: dict[int, list[Any]]
  treedefs: dict[int, str]
  trace_dirs: list[str] = dataclasses.field(default_factory=list)
  trace_paths: list[str] = dataclasses.field(default_factory=list)
  block_sample_counts: list[int] = dataclasses.field(default_factory=list)
  active_sec: float = 0.0
  warmup_sec: float = 0.0
  compilation_sec: float = 0.0
  module_names: list[str] = dataclasses.field(default_factory=list)
  separator_modules: list[str] = dataclasses.field(default_factory=list)
  fingerprint_modules: list[str] = dataclasses.field(default_factory=list)
  env_changes: list[str] = dataclasses.field(default_factory=list)
  leaf_meta: Any = None
  skip_jit: bool = False
  compile_mode: str = ""
  donation: list[str] = dataclasses.field(default_factory=list)
  layout_mode: int = 0
  input_notes: list[str] = dataclasses.field(default_factory=list)
  input_host_sha256: dict[int, str] = dataclasses.field(default_factory=dict)
  child_phases: list[dict[str, float]] = dataclasses.field(default_factory=list)
  device_ids: list[int] = dataclasses.field(default_factory=list)
  mesh_device_count: int = 0
  # For a PyTorch role over several processes: the trace of each rank, per
  # block. Rank 0's is also in `trace_paths`.
  rank_trace_paths: list[list[str]] = dataclasses.field(default_factory=list)
  # The trace directory of each rank, per block, in the order of
  # `rank_trace_paths`.
  rank_trace_dirs: list[list[str]] = dataclasses.field(default_factory=list)
  # For a PyTorch role over several processes: what local ranks 1..N-1
  # reported, one run per rank. Rank 0 is this run.
  rank_runs: list[_RoleRun] = dataclasses.field(default_factory=list)
  # The samples whose full outputs the parent asked each child to return.
  required_kept: set[int] = dataclasses.field(default_factory=set)
  # The `leaf_meta` of each block, to find blocks that disagree.
  block_leaf_metas: list[Any] = dataclasses.field(default_factory=list)
  weight_transfer: str = ""
  # Per sample, `[dtype name, shape]` of each output leaf.
  output_specs: dict[int, Any] = dataclasses.field(default_factory=dict)
  # Per sample, the sharding digest of each output leaf, or None.
  sharding_digests: dict[int, Any] = dataclasses.field(default_factory=dict)
  # From the role's first block: item settings that the child reports. Only
  # the reference's count, so that a candidate cannot change them.
  check_output_sharding: bool = False
  correctness_not_applicable: bool = False
  flax_weight_digest: Any = None
  xla_msa_enable: Any = None
  separator_parity: Any = None


def _new_role_run(num_samples: int) -> _RoleRun:
  return _RoleRun(
      per_sample_sec=[0.0] * num_samples,
      input_sha256=[""] * num_samples,
      fingerprints=[None] * num_samples,
      kept={},
      treedefs={},
  )


def _add_block(
    run: _RoleRun,
    spec: ChildSpec,
    header: _Mapping[str, Any],
    arrays: _Sequence[np.ndarray],
) -> None:
  """Adds one child's result to its role's run.

  Args:
    run: The run of the role.
    spec: The spec of the child.
    header: What the child reported.
    arrays: The arrays of the kept outputs, in header order.

  Raises:
    WorkerError: If the result does not fit the block: a value count, a sample
      or an array index that does not match.
  """
  positions = list(spec.positions)
  run.required_kept.update(int(p) for p in spec.keep_output_positions)
  for name in ("per_sample_sec", "input_sha256"):
    values = header.get(name) or []
    if len(values) != len(positions):
      raise WorkerError(
          f"{spec.role} block {spec.block} reported {len(values)} {name}"
          f" values for {len(positions)} samples"
      )
  for position, value in zip(positions, header["per_sample_sec"]):
    run.per_sample_sec[position] = float(value)
  for position, value in zip(positions, header["input_sha256"]):
    run.input_sha256[position] = str(value)
  fingerprints = header.get("fingerprints") or []
  if fingerprints:
    if len(fingerprints) != len(positions):
      raise WorkerError(
          f"{spec.role} block {spec.block} reported {len(fingerprints)}"
          f" fingerprints for {len(positions)} samples"
      )
    for position, value in zip(positions, fingerprints):
      run.fingerprints[position] = value
  index = 0
  for kept in header.get("kept") or []:
    position = int(kept["position"])
    if position not in positions:
      raise WorkerError(
          f"{spec.role} block {spec.block} returned sample {position}, which"
          " is not in its block"
      )
    leaves: list[Any] = []
    for leaf in kept["leaves"]:
      if index >= len(arrays):
        raise WorkerError(
            f"{spec.role} block {spec.block} names more output arrays than"
            f" the {len(arrays)} it sent"
        )
      array = arrays[index]
      index += 1
      leaves.append((array, leaf["dtype"]) if leaf.get("dtype") else array)
    run.kept[position] = leaves
    run.treedefs[position] = str(kept.get("treedef") or "")
  if index != len(arrays):
    raise WorkerError(
        f"{spec.role} block {spec.block} sent {len(arrays)} output arrays but"
        f" names {index}"
    )
  for position, treedef in (header.get("output_treedefs") or {}).items():
    if int(position) not in positions:
      raise WorkerError(
          f"{spec.role} block {spec.block} described the outputs of sample"
          f" {position}, which is not in its block"
      )
    run.treedefs[int(position)] = str(treedef or "")
  for name, into in (
      ("output_specs", run.output_specs),
      ("output_sharding_digests", run.sharding_digests),
  ):
    for position, value in (header.get(name) or {}).items():
      if int(position) not in positions:
        raise WorkerError(
            f"{spec.role} block {spec.block} reported {name} of sample"
            f" {position}, which is not in its block"
        )
      into[int(position)] = value
  if spec.block == 0:
    run.check_output_sharding = bool(header.get("check_output_sharding"))
    run.correctness_not_applicable = bool(
        header.get("correctness_not_applicable")
    )
    run.flax_weight_digest = header.get("flax_weight_digest")
    run.xla_msa_enable = header.get("xla_msa_enable")
    run.separator_parity = header.get("separator_parity")
  run.block_leaf_metas.append(header.get("leaf_meta"))
  if run.leaf_meta is None and header.get("leaf_meta") is not None:
    run.leaf_meta = header["leaf_meta"]
  run.trace_dirs.append(spec.trace_dir)
  run.trace_paths.append(str(header.get("trace_path") or ""))
  run.block_sample_counts.append(len(positions))
  run.active_sec += float(header.get("active_sec") or 0.0)
  run.warmup_sec += float(header.get("warmup_sec") or 0.0)
  if spec.block == 0:
    run.compilation_sec = float(header.get("compilation_sec") or 0.0)
  run.module_names.append(str(header.get("module_name") or ""))
  run.separator_modules.append(str(header.get("separator_module") or ""))
  run.fingerprint_modules.append(str(header.get("fingerprint_module") or ""))
  run.env_changes.extend(header.get("env_changes") or [])
  run.skip_jit = run.skip_jit or bool(header.get("skip_jit"))
  run.compile_mode = str(header.get("compile_mode") or run.compile_mode)
  if spec.block == 0:
    # Every block of a role compiles with the same options, so block 0 says
    # how the role ran.
    run.donation = [str(name) for name in header.get("donation") or []]
    run.layout_mode = int(header.get("layout_mode") or 0)
    run.mesh_device_count = int(header.get("mesh_device_count") or 0)
    if run.mesh_device_count:
      run.device_ids = [int(d) for d in header.get("device_ids") or []]
  elif (
      run.mesh_device_count
      and [int(d) for d in header.get("device_ids") or []] != run.device_ids
  ):
    raise WorkerError(
        f"{spec.role} block {spec.block} ran on devices"
        f" {header.get('device_ids')}, but block 0 ran on {run.device_ids}"
    )
  # A JAX block reports `input_notes`. A PyTorch block reports `notes`.
  for note in [
      *(header.get("input_notes") or []),
      *(header.get("notes") or []),
  ]:
    if str(note) not in run.input_notes:
      run.input_notes.append(str(note))
  run.weight_transfer = str(
      header.get("weight_transfer") or run.weight_transfer
  )
  for position, digest in (header.get("input_host_sha256") or {}).items():
    if int(position) not in positions:
      raise WorkerError(
          f"{spec.role} block {spec.block} hashed sample {position}, which is"
          " not in its block"
      )
    run.input_host_sha256[int(position)] = str(digest)
  run.child_phases.append({
      str(name): float(value)
      for name, value in (header.get("phase_sec") or {}).items()
  })


def _role_results(
    role: str, run: _RoleRun, multihost: bool = False
) -> dict[str, Any]:
  """The results.json entries of one role.

  Args:
    role: The role.
    run: What its blocks reported.
    multihost: Whether the run spans several hosts. The trace of each host holds
      only its own devices, so the strict device set is then checked over all
      hosts when the traces are merged, not per host.

  Returns:
    The entries.
  """
  results = {
      f"{role}_per_sample_sec": run.per_sample_sec,
      f"{role}_active_sec": run.active_sec,
      f"{role}_warmup_sec": run.warmup_sec,
      f"{role}_compilation_sec": run.compilation_sec,
      f"{role}_trace_dir": run.trace_dirs[0],
      f"{role}_trace_dirs": run.trace_dirs,
      f"{role}_trace_paths": run.trace_paths,
      f"{role}_block_sample_counts": run.block_sample_counts,
      f"{role}_module_name": run.module_names[0],
      f"{role}_separator_module": run.separator_modules[0],
      # Of every block: each must carry the run's nonce.
      f"{role}_separator_modules": run.separator_modules,
      f"{role}_skip_jit": run.skip_jit,
      f"{role}_compile_mode": run.compile_mode,
      f"{role}_input_sha256": run.input_sha256,
      f"{role}_fingerprints": run.fingerprints,
      f"{role}_checked_samples": sorted(run.kept),
      f"{role}_env_changes": run.env_changes,
      f"{role}_donation": run.donation,
      f"{role}_layout_mode": run.layout_mode,
      f"{role}_input_notes": run.input_notes,
      f"{role}_input_host_sha256": {
          str(position): digest
          for position, digest in sorted(run.input_host_sha256.items())
      },
      f"{role}_child_phases_sec": run.child_phases,
  }
  if run.mesh_device_count:
    if not multihost:
      # The strict device set of the trace reader, in both timing modes.
      results[f"{role}_device_ids"] = run.device_ids
    results[f"{role}_mesh_device_count"] = run.mesh_device_count
  if run.weight_transfer:
    results[f"{role}_weight_transfer"] = run.weight_transfer
  if run.xla_msa_enable is not None:
    results[f"{role}_xla_msa_enable"] = run.xla_msa_enable
  if run.separator_parity is not None:
    results[f"{role}_separator_parity"] = run.separator_parity
  # Only torch window mode has a fingerprint module; other results keep their
  # key set.
  if run.fingerprint_modules and run.fingerprint_modules[0]:
    results[f"{role}_fingerprint_module"] = run.fingerprint_modules[0]
  return results


def _failures(results: dict[str, Any], role: str) -> list[str]:
  return results.setdefault("timing_integrity_failures", {}).setdefault(
      role, []
  )


def _baseline_role(roles: _Sequence[str]) -> str | None:
  """Returns the role that the cross-role checks compare every role with.

  The rule does not depend on the order of `roles`, so that no candidate can
  become the baseline by being listed first: the reference when it ran, else
  the optimized role. Summaries report the candidate's speedup over the
  optimized role as the optimized time over the custom time, so the gates
  check the candidate against it in the same direction as against the
  reference. The roles are `input_utils.ROLES`, so two roles always include
  one of the two.

  Args:
    roles: The roles that ran.

  Returns:
    The baseline role, or None if fewer than two roles ran: then the
    cross-role checks do not run.
  """
  if len(roles) < 2:
    return None
  for role in (input_utils.REFERENCE_ROLE, input_utils.OPTIMIZED_ROLE):
    if role in roles:
      return role
  return None


def _trace_file_problem(trace_dir: str, path: str) -> str:
  """Says why a trace path is not a regular file in its trace directory.

  Args:
    trace_dir: The trace directory of the block or rank.
    path: A trace file path.

  Returns:
    The problem, or "" if there is none.
  """
  if os.path.islink(path):
    return f"{path} is a symbolic link"
  root = os.path.realpath(trace_dir)
  real = os.path.realpath(path)
  if os.path.commonpath([root, real]) != root:
    return f"{path} is outside {trace_dir}"
  if not os.path.isfile(real):
    return f"{path} is not a regular file"
  return ""


def _symlinks_under(trace_dir: str) -> list[str]:
  """Lists the symbolic links under a directory. A profiler writes none."""
  found = []
  for root, dirs, files in os.walk(trace_dir):
    for name in [*dirs, *files]:
      path = os.path.join(root, name)
      if os.path.islink(path):
        found.append(path)
  return sorted(found)


def _check_one_trace(
    results: dict[str, Any],
    role: str,
    label: str,
    trace_dir: str,
    reported: str,
    digests: _Mapping[str, str],
    required: bool = False,
) -> None:
  """Checks that a trace directory holds exactly the one trace reported.

  The trace must be a regular file inside `trace_dir`, not a symbolic link,
  and must not have changed since its child exited. A trace that is gone or
  cannot be read when it is hashed is a failure, not an error.

  Args:
    results: Receives the failures.
    role: The role.
    label: Names the block or rank in failures.
    trace_dir: The trace directory.
    reported: The trace path the child reported, or "".
    digests: SHA-256 of each reported trace, taken when its child exited.
    required: Fail when the directory holds no trace and none was reported.
      Otherwise that is a run without profiler output, as on a host without a
      device plane.
  """
  found = sorted(harness_utils.trace_files(trace_dir))
  links = _symlinks_under(trace_dir)
  if not found and not reported and not links:
    if required:
      _failures(results, role).append(f"{label}: no trace under {trace_dir}")
    return
  if links:
    _failures(results, role).append(
        f"{label}: symbolic links under {trace_dir}: {links}"
    )
  problems = [
      problem
      for problem in (_trace_file_problem(trace_dir, p) for p in found)
      if problem
  ]
  if reported:
    problem = _trace_file_problem(trace_dir, reported)
    if problem:
      problems.append(problem)
    elif os.path.realpath(reported) not in {os.path.realpath(p) for p in found}:
      problems.append(f"{reported} is not a trace under {trace_dir}")
  if problems:
    _failures(results, role).append(f"{label}: {'; '.join(problems)}")
    return
  real = os.path.realpath(reported) if reported else ""
  if [os.path.realpath(p) for p in found] != [real]:
    _failures(results, role).append(
        f"{label}: {len(found)} trace files under {trace_dir}, not exactly"
        " the one its child reported"
    )
    return
  try:
    digest = _file_sha256(real)
  except OSError as e:
    _failures(results, role).append(f"{label}: the trace cannot be read: {e}")
    return
  if digests.get(real) != digest:
    _failures(results, role).append(
        f"{label}: the trace changed after its child exited"
    )


def _check_trace_files(
    results: dict[str, Any],
    runs: _Mapping[str, _RoleRun],
    digests: _Mapping[str, str],
) -> None:
  """Checks that each block left exactly the one trace its child reported.

  Args:
    results: Receives the failures.
    runs: The runs of the roles.
    digests: SHA-256 of each reported trace, taken when its child exited.
  """
  for role, run in runs.items():
    for block, (trace_dir, reported) in enumerate(
        zip(run.trace_dirs, run.trace_paths)
    ):
      _check_one_trace(
          results, role, f"block {block}", trace_dir, reported, digests
      )


def _check_inputs(
    results: dict[str, Any], runs: _Mapping[str, _RoleRun]
) -> None:
  """Checks that every role got the same inputs as the baseline role.

  The baseline is `_baseline_role`. Every sample's input digest must be set,
  and each role must hash the host bytes of exactly the samples the baseline
  hashed, to the same digests.

  Args:
    results: Receives the failures.
    runs: The runs of the roles.
  """
  baseline_role = _baseline_role(list(runs))
  if baseline_role is None:
    return
  baseline = runs[baseline_role]
  for role, run in runs.items():
    empty = {i for i, digest in enumerate(run.input_sha256) if not digest}
    empty |= {p for p, digest in run.input_host_sha256.items() if not digest}
    if empty:
      _failures(results, role).append(
          f"empty input digests at samples {sorted(empty)}"
      )
    if role == baseline_role:
      continue
    differ = [
        i
        for i, (a, b) in enumerate(zip(baseline.input_sha256, run.input_sha256))
        if a != b
    ]
    if differ:
      _failures(results, role).append(
          f"inputs differ from {baseline_role} at samples {differ}"
      )
    host_baseline = baseline.input_host_sha256
    if set(run.input_host_sha256) != set(host_baseline):
      _failures(results, role).append(
          f"input bytes hashed at samples {sorted(run.input_host_sha256)},"
          f" but {baseline_role} hashed {sorted(host_baseline)}"
      )
    host_differ = sorted(
        position
        for position, digest in run.input_host_sha256.items()
        if position in host_baseline and host_baseline[position] != digest
    )
    if host_differ:
      _failures(results, role).append(
          f"input bytes differ from {baseline_role} at samples {host_differ}"
      )


def _median(values: _Sequence[float]) -> float | None:
  finite = [v for v in values if math.isfinite(v)]
  return statistics.median(finite) if finite else None


def _check_sources(results: dict[str, Any], roles: _Sequence[str]) -> None:
  """Fails closed when some roles have device times and others do not."""
  with_trace = [
      r for r in roles if results.get(f"{r}_trace_matched_execution_times_sec")
  ]
  if not with_trace or len(with_trace) == len(roles):
    return
  for role in roles:
    if role not in with_trace:
      _failures(results, role).append(
          "no device times while other roles have them"
      )


def _is_finite_number(value: Any) -> TypeGuard[float]:
  """Whether a results value is a finite int or float, not a bool."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


def _check_separators(results: dict[str, Any], roles: _Sequence[str]) -> None:
  """Checks the separator module names and their median durations.

  In window mode, the separator module of every block must carry the run's
  nonce, which must not be empty. A role with trace times must report a
  finite median separator time. Every reported median must agree with the
  baseline role's (`_baseline_role`).

  Args:
    results: The results; receives the failures.
    roles: The roles.
  """
  nonce = str(results.get("nonce") or "")
  baseline_role = _baseline_role(roles)
  baseline = (
      results.get(f"{baseline_role}_separator_median_us")
      if baseline_role
      else None
  )
  for role in roles:
    if results.get(f"{role}_timing_mode") == "window":
      modules = results.get(f"{role}_separator_modules")
      if not isinstance(modules, list) or not modules:
        modules = [results.get(f"{role}_separator_module") or ""]
      if not nonce:
        _failures(results, role).append(
            "the run has no nonce, so stale separators cannot be told apart"
        )
      elif any(nonce not in str(module or "") for module in modules):
        _failures(results, role).append(
            "separator nonce not found (stale compile cache?)"
        )
    value = results.get(f"{role}_separator_median_us")
    if value is None:
      if results.get(f"{role}_timing_mode") == "window" and results.get(
          f"{role}_trace_matched_execution_times_sec"
      ):
        _failures(results, role).append(
            "no separator median although the trace gave times"
        )
      continue
    if not _is_finite_number(value):
      _failures(results, role).append(
          f"separator median {value!r} is not a finite time"
      )
      continue
    if role == baseline_role or not _is_finite_number(baseline):
      continue
    # Over several slices, separator time depends on the network, not on the
    # separator code. The baseline role's child says so, not the candidate's.
    parity = results.get(f"{baseline_role}_separator_parity")
    if not isinstance(parity, _Mapping):
      parity = {}
    checked = parity.get("checked")
    # Only an explicit False skips the band. A missing value still checks.
    if isinstance(checked, bool) and not checked:
      notes = results.setdefault(f"{role}_timing_notes", [])
      reason = str(parity.get("reason") or "separator time not compared")
      if reason not in notes:
        notes.append(reason)
      continue
    band = max(_SEPARATOR_PARITY_ABS_US, _SEPARATOR_PARITY_REL * baseline)
    if abs(float(value) - float(baseline)) > band:
      _failures(results, role).append(
          f"separator median {float(value):.2f} us vs {float(baseline):.2f} us"
          f" for {baseline_role}"
      )


def _is_multihost(results: _Mapping[str, Any]) -> bool:
  """Whether the results come from a run over more than one host."""
  cluster = results.get("multihost")
  if not isinstance(cluster, _Mapping):
    return False
  try:
    return int(cluster.get("num_processes") or 1) > 1
  except (TypeError, ValueError):
    return False


def _shared_wall_cost_sec(
    device: _Mapping[str, _Sequence[Any]],
    wall: _Mapping[str, _Sequence[Any]],
    baseline: str,
    role: str,
) -> float:
  """Returns the wall time per sample that two roles both spend off the device.

  For each role, this is the median, over the paired samples with valid
  times, of the wall time minus the device time. The cost that both roles pay
  is the smaller of the two medians, so a candidate that adds work on the host
  cannot make it larger.

  Args:
    device: The device time of each sample, by role.
    wall: The wall time of each sample, by role.
    baseline: The role that `role` is compared with.
    role: The role.

  Returns:
    The cost in seconds, 0 or more. 0 when no paired sample has valid times.
  """
  extra: dict[str, list[float]] = {baseline: [], role: []}
  for rd, cd, rw, cw in zip(
      device[baseline], device[role], wall[baseline], wall[role]
  ):
    times = (rd, cd, rw, cw)
    if all(_is_finite_number(v) for v in times) and min(times) > 0:
      extra[baseline].append(rw - rd)
      extra[role].append(cw - cd)
  if not extra[role]:
    return 0.0
  return max(
      0.0,
      min(statistics.median(extra[baseline]), statistics.median(extra[role])),
  )


def _check_wall_clock(results: dict[str, Any], roles: _Sequence[str]) -> None:
  """Checks device speedups against wall-clock speedups, sample by sample.

  Also writes `{role}_wall_to_device_ratio`: the median over samples of the
  wall-clock time over the device time.

  A sample counts when either role's device time is above
  `_WALL_GATE_MIN_DEVICE_SEC`: a candidate that moves its work off the device
  must not escape the gate by making its own device time small. Any
  non-finite or non-positive time of a paired sample fails the role. When
  too few samples count, the role gets a `WALL_GATE_NOT_APPLIED_NOTE` timing
  note: its speedup then rests on the device times alone.

  In a multi-host run, every sample has a fixed wall-clock cost for the
  synchronization of the hosts, which would make the wall-clock speedup of a
  small kernel too small. So both wall times of each sample first lose the
  cost that `_shared_wall_cost_sec` gives, but never fall below their device
  times. The cost is written as `{role}_wall_gate_fixed_cost_sec`. A run on
  one host keeps its wall times as they are.

  Args:
    results: The results; receives the ratios, notes and failures.
    roles: The roles. Each is compared with `_baseline_role(roles)`.
  """
  device = {
      r: results.get(f"{r}_trace_matched_execution_times_sec") or []
      for r in roles
  }
  wall = {r: results.get(f"{r}_per_sample_sec") or [] for r in roles}
  for role in roles:
    ratios = [
        w / d
        for w, d in zip(wall[role], device[role])
        if _is_finite_number(w) and _is_finite_number(d) and d > 0
    ]
    if ratios:
      results[f"{role}_wall_to_device_ratio"] = statistics.median(ratios)
  baseline = _baseline_role(roles)
  if baseline is None:
    return
  multihost = _is_multihost(results)
  for role in roles:
    if role == baseline:
      continue
    fixed_cost = 0.0
    if multihost:
      fixed_cost = _shared_wall_cost_sec(device, wall, baseline, role)
      results[f"{role}_wall_gate_fixed_cost_sec"] = fixed_cost
    gaps = []
    invalid = []
    pairs = 0
    for sample, (rd, cd, rw, cw) in enumerate(
        zip(device[baseline], device[role], wall[baseline], wall[role])
    ):
      pairs += 1
      if not all(_is_finite_number(v) for v in (rd, cd, rw, cw)):
        invalid.append(sample)
        continue
      if max(rd, cd) <= _WALL_GATE_MIN_DEVICE_SEC:
        continue
      if min(rd, cd, rw, cw) <= 0:
        invalid.append(sample)
        continue
      if fixed_cost:
        rw = max(rw - fixed_cost, rd)
        cw = max(cw - fixed_cost, cd)
      gaps.append((rd / cd) / (rw / cw))
    if invalid:
      _failures(results, role).append(
          "non-finite or non-positive device or wall-clock times at samples"
          f" {invalid}"
      )
      continue
    if len(gaps) < _WALL_GATE_MIN_SHARE * pairs:
      # Visible in the role's notes and the summary row: the check did not
      # run, so the speedup rests on the device times alone.
      results.setdefault(f"{role}_timing_notes", []).append(
          f"{WALL_GATE_NOT_APPLIED_NOTE}: {len(gaps)} of {pairs} paired"
          f" samples above the {_WALL_GATE_MIN_DEVICE_SEC * 1e6:.0f} us floor"
      )
      continue
    if gaps and statistics.median(gaps) > _WALL_GATE_MAX_RATIO:
      _failures(results, role).append(
          f"the device speedup is {statistics.median(gaps):.2f}x the"
          " wall-clock speedup"
      )


def _engine_multisets(value: Any) -> list[collections.Counter[str]] | None:
  """Reads the engine modules of each sample, with their counts.

  Args:
    value: A `{role}_engine_modules` entry: a list of `{module: count}`
      mappings, one per sample (one mapping alone counts as one sample), a list
      of lists of names, or a flat list of names for the whole role.

  Returns:
    One counter per sample, keyed by module base name, or one counter for a
    flat list. Empty when no sample has an engine module. None when the value
    is missing or malformed.
  """
  if isinstance(value, _Mapping):
    value = [value]
  if not isinstance(value, list):
    return None
  if value and all(isinstance(name, str) for name in value):
    value = [value]
  out = []
  for sample in value:
    if isinstance(sample, _Mapping):
      try:
        counter = collections.Counter({
            trace_timing_lib.module_base_name(str(k)): int(v)
            for k, v in sample.items()
        })
      except (TypeError, ValueError):
        return None
    elif isinstance(sample, list):
      counter = collections.Counter(
          trace_timing_lib.module_base_name(str(name)) for name in sample
      )
    else:
      return None
    out.append(+counter)
  return out if any(out) else []


def _check_engine_modules(
    results: dict[str, Any], roles: _Sequence[str]
) -> None:
  """Fails a role whose engine modules differ from the baseline role's.

  A candidate could name its own work like an engine module, which the window
  reader does not count. So the engine modules of each sample, with counts,
  must be the same in every role, and must not take longer. A role with trace
  times in module mode must also record its engine modules, because module
  mode times none of them. The output fingerprint modules are in the engine
  modules of each sample, but their time is checked apart, by
  `_check_fingerprint_times`.

  Args:
    results: The results; receives the failures.
    roles: The roles. Each is compared with `_baseline_role(roles)`.
  """
  baseline = _baseline_role(roles)
  if baseline is None:
    return
  _check_fingerprint_times(results, roles, baseline)
  sets = {
      role: _engine_multisets(results.get(f"{role}_engine_modules"))
      for role in roles
  }
  for role in roles:
    if (
        sets[role] is None
        and results.get(f"{role}_timing_mode") != "window"
        and results.get(f"{role}_trace_matched_execution_times_sec")
    ):
      _failures(results, role).append(
          "the engine modules of each sample are missing in module mode"
      )
  base_times = results.get(f"{baseline}_engine_times_sec")
  for role in roles:
    if role == baseline:
      continue
    if (
        sets[baseline] is not None
        and sets[role] is not None
        and sets[role] != sets[baseline]
    ):
      _failures(results, role).append(f"engine modules differ from {baseline}")
    times = results.get(f"{role}_engine_times_sec")
    if isinstance(base_times, list) and isinstance(times, list):
      base_median = _median([float(v) for v in base_times])
      median = _median([float(v) for v in times])
      if base_median is not None and median is not None:
        slack = max(
            _ENGINE_TIME_MIN_SLACK_SEC, _ENGINE_TIME_REL_SLACK * base_median
        )
        if median > base_median + slack:
          _failures(results, role).append(
              f"engine modules take {median * 1e6:.2f} us vs"
              f" {base_median * 1e6:.2f} us for {baseline}"
          )


def _check_fingerprint_times(
    results: dict[str, Any], roles: _Sequence[str], baseline: str
) -> None:
  """Fails a role whose output fingerprint time is far from the baseline's.

  The engine fingerprints the outputs of each sample in a module of its own,
  which the window reader does not count (`{role}_fingerprint_times_sec`).
  Its time depends on the layout of the outputs, which the candidate chooses,
  so the tight engine-time slack does not apply. Its median must agree with
  the baseline role's within the separator band, as when the fingerprint ran
  inside the separator. A role is compared only when both it and the baseline
  report fingerprint times. A role without them is caught by the per-sample
  engine module check, which needs the same engine module names in each role.

  Args:
    results: The results; receives the failures.
    roles: The roles.
    baseline: The role that every other role is compared with.
  """
  base_times = results.get(f"{baseline}_fingerprint_times_sec")
  if not isinstance(base_times, list):
    return
  base_median = _median([float(v) for v in base_times])
  if base_median is None:
    return
  base_us = base_median * 1e6
  band = max(_SEPARATOR_PARITY_ABS_US, _SEPARATOR_PARITY_REL * base_us)
  for role in roles:
    times = results.get(f"{role}_fingerprint_times_sec")
    if role == baseline or not isinstance(times, list):
      continue
    median = _median([float(v) for v in times])
    if median is None:
      continue
    if abs(median * 1e6 - base_us) > band:
      _failures(results, role).append(
          f"output fingerprint modules take {median * 1e6:.2f} us vs"
          f" {base_us:.2f} us for {baseline}"
      )


def _timing_module_names(results: dict[str, Any], role: str) -> list[str]:
  """Returns the module names a role reported or was timed by."""
  names = [str(results.get(f"{role}_module_name") or "")]
  timed = results.get(f"{role}_timing_module")
  if isinstance(timed, str):
    names.extend(timed.split(", "))
  elif isinstance(timed, list):
    names.extend(str(name) for name in timed)
  return [name for name in names if name]


def _looks_like_separator(name: str) -> bool:
  """Whether a module, or the jitted module of a function, looks like one."""
  base = trace_timing_lib.module_base_name(name)
  # The trace reader takes a module whose base name is exactly the separator
  # name as a separator. A prefix match also refuses near names, to be safe.
  return base.startswith(trace_timing_lib.SEPARATOR_MODULE) or (
      f"jit_{base}".startswith(trace_timing_lib.SEPARATOR_MODULE)
  )


def _check_module_timing(
    results: dict[str, Any],
    runs: _Mapping[str, _RoleRun],
    platform: str,
    traced: _Sequence[str] = (),
) -> None:
  """Fails the timings that module mode cannot trust.

  Module mode never falls back to the wall-clock times a child reports: a
  role without device times from its trace fails the timing. The one
  exception is a run on a CPU backend, which has no device plane, so every
  role is timed by the wall clock there. The platform comes from the
  baseline role's child, not from a candidate's.

  A role in `traced` got device times from its own trace. When another role
  has none, the trace reader drops every role's times, but only the roles
  without times of their own fail here. So a candidate that runs nothing on
  the device fails its own timing, and cannot fail the reference's timing.

  In every mode, a role module named like the engine's separator fails the
  timing: the trace reader would take its executions for separators.

  Args:
    results: The results; receives the failures.
    runs: The runs of the roles.
    platform: The `platform` that the baseline role's child reported, for
      example `tpu` or `cpu`.
    traced: The roles whose own traces gave device times, from
      `trace_timing_lib.annotate_results`.
  """
  for role, run in runs.items():
    names = {name for name in run.module_names if name}
    names.update(_timing_module_names(results, role))
    named_like_separator = sorted(n for n in names if _looks_like_separator(n))
    if named_like_separator:
      _failures(results, role).append(
          f"FAIL_TIMING: role modules {named_like_separator} are named like"
          f" the engine's separator ({trace_timing_lib.SEPARATOR_MODULE}*)"
      )
    if (
        results.get(f"{role}_timing_mode") == "window"
        or platform == _CPU_PLATFORM
        or results.get(f"{role}_trace_matched_execution_times_sec")
        or results.get(f"{role}_timing_failure")
        or role in traced
    ):
      continue
    notes = results.get(f"{role}_timing_notes") or []
    detail = f": {notes[-1]}" if notes else ""
    _failures(results, role).append(
        "FAIL_TIMING: no device times from the trace in module mode, which"
        f" never uses the wall clock{detail}"
    )


def _check_env_changes(
    results: dict[str, Any], runs: _Mapping[str, _RoleRun]
) -> None:
  for role, run in runs.items():
    for change in sorted(set(run.env_changes)):
      _failures(results, role).append(f"environment changed: {change}")


def _check_fingerprint_modules(
    results: dict[str, Any], runs: _Mapping[str, _RoleRun]
) -> None:
  """Fails the timing of a role whose blocks name different fingerprints.

  The trace reader takes the fingerprint module of the first block for every
  block (`_engine_module_prefixes`), so the blocks must agree on it.

  Args:
    results: The results; receives the failures and timing notes.
    runs: The runs of the roles.
  """
  for role, run in runs.items():
    names = sorted({name for name in run.fingerprint_modules if name})
    if len(names) > 1:
      reason = (
          "FAIL_TIMING: the blocks report different output fingerprint"
          f" modules {names}, so the fingerprint cannot be told apart from"
          " the role's work"
      )
      _failures(results, role).append(reason)
      results.setdefault(f"{role}_timing_notes", []).append(reason)


def _compare_fingerprints(
    ref_fp: Any,
    fp: Any,
    leaf_meta: Any,
    atol: float,
    rtol: float,
    float_sums: bool = True,
) -> tuple[bool | None, str]:
  """Compares two fingerprints. A comparison that fails to run is a mismatch."""
  try:
    return fingerprint_lib.compare(
        ref_fp,
        fp,
        leaf_meta,
        atol=atol,
        rtol=rtol,
        equal_nan=True,
        float_sums=float_sums,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Fail closed: a comparison that cannot run counts as a mismatch.
    logger.exception("fingerprint comparison failed")
    return False, f"cannot compare: {e}"


def _blocks_agree_on_leaf_meta(run: _RoleRun) -> bool:
  """Whether every block of a role reported the same output dtypes and sizes."""
  reported = [meta for meta in run.block_leaf_metas if meta is not None]
  return all(meta == reported[0] for meta in reported)


def _check_correctness(
    results: dict[str, Any],
    runs: _Mapping[str, _RoleRun],
    atol: float,
    rtol: float,
    xparity_ulp: bool,
    sqnr_options: sqnr_report_lib.SqnrOptions | None = None,
    output_checks: compare_lib.OutputChecks | None = None,
) -> None:
  """Compares every role with the reference, in this process, with NumPy.

  A sample matches when its output structure is the reference's, its
  fingerprint matches the reference's and, for a checked sample, its full
  outputs do too. A sample whose full outputs the parent asked for fails
  when either role did not return them: a fingerprint match alone never
  passes it. A sample with neither check fails, and so does every sample of
  a role whose blocks disagree on the output dtypes or sizes. With an
  enforced SQNR report, a checked sample whose report fails also fails, and
  so does every sample when no full outputs were compared.

  `output_checks` picks the numeric checks of float leaves. Without allclose,
  float leaves skip the `atol` and `rtol` test and keep the exact checks. With
  ulp, an enforced ULP report over every element of every checked sample
  fails each sample over its limit.

  Args:
    results: Receives the verdicts and reports.
    runs: The runs of the roles.
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    xparity_ulp: Also report the ULP distance of the checked outputs.
    sqnr_options: The SQNR report settings. None measures no report.
    output_checks: The run's checks. None is `compare_lib.DEFAULT_CHECKS`.
  """
  sqnr_options = sqnr_options or sqnr_report_lib.SqnrOptions()
  output_checks = output_checks or compare_lib.OutputChecks()
  if output_checks.sqnr and not sqnr_options.enforce:
    # The sqnr check enforces the report (`_with_output_checks` does the same
    # for a task).
    sqnr_options = dataclasses.replace(sqnr_options, report=True, enforce=True)
  value_atol, value_rtol = compare_lib.float_tolerances(
      output_checks, atol, rtol
  )
  reference_role = input_utils.REFERENCE_ROLE
  if reference_role not in runs:
    # No comparison runs, so no checks are recorded.
    results["correctness_not_applicable"] = True
    return
  results["correctness_checks"] = list(output_checks.checks)
  results["correctness_checks_source"] = output_checks.source
  reference = runs[reference_role]
  # Set by the item (`CORRECTNESS = 'none'`), as the reference's child read
  # it: a candidate cannot turn the value comparison off. The structure,
  # shapes and dtypes are still compared.
  values_compared = not reference.correctness_not_applicable
  if not values_compared:
    results["correctness_not_applicable"] = True
  for role, run in runs.items():
    if role == reference_role:
      continue
    verdicts: list[bool] = []
    reasons: list[str] = []
    # Samples whose full outputs could not be compared: an error in the
    # check, not a wrong output. They still fail the role.
    comparison_errors: list[int] = []
    common = sorted(set(reference.kept) & set(run.kept))
    required = reference.required_kept | run.required_kept
    blocks_agree = _blocks_agree_on_leaf_meta(
        reference
    ) and _blocks_agree_on_leaf_meta(run)
    # A Flax candidate must initialize the reference's weights. Checked in
    # every mode, because the weights are set up outside the timed program.
    weight_reason = ""
    try:
      integrity_lib.check_same_weight_digest(
          reference.flax_weight_digest, run.flax_weight_digest, role
      )
    except ValueError as e:
      weight_reason = f"weights: {e}"
    for position in range(len(run.per_sample_sec)):
      checked = False
      reason = ""
      ref_fp, fp = reference.fingerprints[position], run.fingerprints[position]
      ref_treedef = reference.treedefs.get(position)
      treedef = run.treedefs.get(position)
      ref_specs = reference.output_specs.get(position)
      specs = run.output_specs.get(position)
      sharding_reason = None
      if reference.check_output_sharding:
        # Only the reference's child says whether the item checks sharding.
        sharding_reason = integrity_lib.sharding_mismatch(
            reference.sharding_digests.get(position) or [],
            run.sharding_digests.get(position) or [],
        )
      if weight_reason:
        reason = weight_reason
      elif not blocks_agree:
        reason = "output dtypes or sizes differ between blocks"
      elif run.leaf_meta != reference.leaf_meta:
        reason = "output dtypes or sizes differ"
      elif not ref_treedef or not treedef:
        reason = "output structure not reported"
      elif ref_treedef != treedef:
        reason = "output structure differs"
      elif ref_specs is None or specs is None:
        reason = "output shapes and dtypes not reported"
      elif ref_specs != specs:
        reason = "output shapes or dtypes differ"
      elif sharding_reason is not None:
        reason = f"output sharding: {sharding_reason}"
      elif not values_compared:
        checked = True
      elif position in required and position not in run.kept:
        reason = "the outputs picked for a full check were not returned"
      elif position in required and position not in reference.kept:
        reason = "the reference did not return the outputs picked for a check"
      elif ref_fp is not None and fp is not None:
        ok, detail = _compare_fingerprints(
            ref_fp,
            fp,
            reference.leaf_meta,
            atol,
            rtol,
            float_sums=output_checks.allclose,
        )
        # None: a float32 sum overflowed, so only the full outputs can tell.
        checked = ok is not None
        if checked and not ok:
          reason = f"fingerprint: {detail}"
      if not reason and values_compared and position in common:
        checked = True
        verdict, detail = compare_lib.compare_sample(
            reference.kept[position], run.kept[position], value_rtol, value_atol
        )
        if verdict is None:
          comparison_errors.append(position)
          reason = f"comparison error: {detail}"
        elif not verdict:
          reason = detail
      if not checked and not reason:
        reason = "sample was not checked"
      verdicts.append(not reason)
      if reason:
        reasons.append(f"sample {position}: {reason}")
    if sqnr_options.report and values_compared:
      _sqnr_report(
          results,
          role,
          [reference.kept[p] for p in common],
          [run.kept[p] for p in common],
          atol,
          sqnr_options,
      )
      if sqnr_options.enforce:
        _enforce_sqnr(
            results[f"{role}_outputs_sqnr"],
            common,
            verdicts,
            reasons,
            comparison_errors,
        )
    if output_checks.ulp and values_compared:
      results[f"{role}_outputs_ulp"] = _enforce_ulp(
          [reference.kept[p] for p in common],
          [run.kept[p] for p in common],
          common,
          output_checks,
          (verdicts, reasons, comparison_errors),
          tolerances=(atol, rtol),
      )
    results[f"{role}_per_sample_match"] = verdicts
    results[f"{role}_outputs_match_reference"] = bool(verdicts) and all(
        verdicts
    )
    if reasons:
      results[f"{role}_mismatch_reasons"] = reasons[:20]
    if comparison_errors:
      results[f"{role}_comparison_errors"] = sorted(set(comparison_errors))
    if xparity_ulp and values_compared and not output_checks.ulp:
      results[f"{role}_outputs_ulp"] = _ulp_report(
          [reference.kept[p] for p in common],
          [run.kept[p] for p in common],
          atol=atol,
          rtol=rtol,
      )


def _sqnr_report(
    results: dict[str, Any],
    role: str,
    reference_samples: _Sequence[_Sequence[Any]],
    samples: _Sequence[_Sequence[Any]],
    atol: float,
    options: sqnr_report_lib.SqnrOptions,
) -> None:
  """Writes the SQNR report of a role's checked outputs. Never raises.

  Args:
    results: Receives `{role}_outputs_sqnr`, and `{role}_outputs_sqnr_db` and
      `{role}_outputs_sqnr_status`, the report's worst leaf dB (when it has one)
      and its worst status.
    role: The role.
    reference_samples: Per checked sample, the reference's output leaves.
    samples: The same for the role, in the same order.
    atol: The absolute tolerance of the allclose check.
    options: The SQNR settings of the run.
  """
  try:
    report = sqnr_report_lib.compare_outputs(
        [
            [compare_lib.decode_leaf(leaf) for leaf in s]
            for s in reference_samples
        ],
        [[compare_lib.decode_leaf(leaf) for leaf in s] for s in samples],
        config=options.config(),
        enforced=options.enforce,
        atol=atol,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Decoding failed. The report must not fail the task unless enforced,
    # and then `_enforce_sqnr` fails every sample on the error.
    logger.exception("SQNR report failed")
    report = {
        "status": sqnr_report_lib.STATUS_ERROR,
        "sqnr_status": sqnr_report_lib.sqnr.STATUS_ERROR,
        "passed": False,
        "failed_reasons": [f"{type(e).__name__}: {e}"],
        "warnings": [],
        "enforced": options.enforce,
        "samples": [],
    }
  report["min_db"] = options.min_db
  report["floor_source"] = options.floor_source
  report["floor_env"] = options.floor_env
  report["strict"] = options.strict
  results[f"{role}_outputs_sqnr"] = report
  if report.get("sqnr_db") is not None:
    results[f"{role}_outputs_sqnr_db"] = report["sqnr_db"]
  results[f"{role}_outputs_sqnr_status"] = report.get("sqnr_status")


def _enforce_sqnr(
    report: _Mapping[str, Any],
    positions: _Sequence[int],
    verdicts: list[bool],
    reasons: list[str],
    comparison_errors: list[int],
) -> None:
  """Fails each sample whose enforced SQNR report did not pass.

  Args:
    report: The role's SQNR report.
    positions: The sample positions that the report measured, in order.
    verdicts: The role's verdict per sample position, updated.
    reasons: The role's mismatch reasons, extended.
    comparison_errors: Positions whose check could not run, extended.
  """
  if not positions:
    # Nothing was measured, so an enforced report cannot pass any sample.
    for position in range(len(verdicts)):
      verdicts[position] = False
      reasons.append(
          f"sample {position}: SQNR check failed: no full outputs were compared"
      )
    return
  failures = sqnr_report_lib.enforce_verdicts(report, len(positions))
  for position, failure in zip(positions, failures):
    if not failure:
      continue
    verdicts[position] = False
    reasons.append(f"sample {position}: {failure}")
    if sqnr_report_lib.is_measurement_error(failure):
      comparison_errors.append(position)


def _ulp_report(
    reference_samples: _Sequence[_Sequence[Any]],
    samples: _Sequence[_Sequence[Any]],
    atol: float,
    rtol: float,
    full: bool = False,
    max_elements: int | None = None,
) -> dict[str, Any]:
  """Reports the ULP distance of checked outputs. Never raises.

  Args:
    reference_samples: Per checked sample, the reference's output leaves.
    samples: The same for the role, in the same order.
    atol: The absolute tolerance of the verdict.
    rtol: The relative tolerance of the verdict.
    full: Measure every element, as the enforced ULP check does.
    max_elements: Without `full`, the element budget of a declared sampled
      check, or None for the budget of a report for information only.

  Returns:
    The report of `ulp_report_lib.compare_outputs`, with the tolerance ratios.
  """
  from xprof.xloop import ulp_report_lib  # pylint: disable=g-import-not-at-top

  if not reference_samples:
    return ulp_report_lib.not_measured("no checked samples to compare")
  try:
    return ulp_report_lib.compare_outputs(
        [
            [compare_lib.decode_leaf(leaf) for leaf in s]
            for s in reference_samples
        ],
        [[compare_lib.decode_leaf(leaf) for leaf in s] for s in samples],
        atol=atol,
        rtol=rtol,
        # Drawn here, in the parent, after the role code has run: that code
        # cannot know which elements of a sampled leaf are measured.
        sample_seed=secrets.randbits(32),
        full=full,
        max_elements=max_elements,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # The ULP report is information only and must not fail the task. An
    # enforced report fails every sample on the error in `_enforce_ulp`.
    logger.exception("ULP report failed")
    return {"status": ulp_report_lib.STATUS_ERROR, "detail": str(e)}


def _enforce_ulp(
    reference_samples: _Sequence[_Sequence[Any]],
    samples: _Sequence[_Sequence[Any]],
    positions: _Sequence[int],
    output_checks: compare_lib.OutputChecks,
    verdicts_and_reasons: tuple[list[bool], list[str], list[int]],
    tolerances: tuple[float, float],
) -> dict[str, Any]:
  """Measures the enforced ULP report and fails each sample over its limit.

  The report measures every element, or, with
  `output_checks.sampled_check_elements`, a declared strided sample of each
  sample's outputs that the parent places after the children have exited.

  Args:
    reference_samples: Per checked sample, the reference's output leaves.
    samples: The same for the role, in the same order.
    positions: The sample positions of the checked samples, in order.
    output_checks: The run's checks, which hold the ULP limit.
    verdicts_and_reasons: The role's verdict per sample position, its mismatch
      reasons and the positions whose check could not run, updated.
    tolerances: The `(atol, rtol)` of the item, for the tolerance ratios.

  Returns:
    The report, marked as enforced.
  """
  from xprof.xloop import ulp_report_lib  # pylint: disable=g-import-not-at-top

  verdicts, reasons, comparison_errors = verdicts_and_reasons
  sampled = output_checks.sampled_check_elements
  report = _ulp_report(
      reference_samples,
      samples,
      tolerances[0],
      tolerances[1],
      full=sampled is None,
      max_elements=sampled,
  )
  if not positions:
    # Nothing was measured, so an enforced report cannot pass any sample.
    failures = [
        f"{ulp_report_lib.MEASUREMENT_ERROR}: no full outputs were compared"
    ] * len(verdicts)
    positions = range(len(verdicts))
  else:
    failures = ulp_report_lib.enforce_verdicts(
        report, len(positions), output_checks.max_ulp
    )
  for position, failure in zip(positions, failures):
    if not failure:
      continue
    verdicts[position] = False
    reasons.append(f"sample {position}: {failure}")
    if ulp_report_lib.is_measurement_error(failure):
      comparison_errors.append(position)
  ulp_report_lib.mark_enforced(
      report, failures, output_checks.max_ulp, output_checks.max_ulp_source
  )
  return report


def _has_mesh(item: xloop_item_pb2.XLoopItem, config_name: str) -> bool:
  """Whether the task's config declares a mesh of more than one device.

  Only `InputGenerationConfig.mesh` is read: the parent never runs item code.

  Args:
    item: The item.
    config_name: The config of the task. Empty means the first.

  Returns:
    True for a mesh of more than one device.
  """
  _, config = select_config(item, config_name)
  if not config.HasField("mesh"):
    return False
  return input_utils.mesh_device_count(config.mesh) > 1


def _torch_rank_count(item: xloop_item_pb2.XLoopItem, config_name: str) -> int:
  """Returns how many processes a PyTorch task runs per (role, block).

  torch_tpu drives one device per process, so a PyTorch item whose mesh has
  N devices runs N ranks of one `torch.distributed` job. On TPU7x, a whole
  chip is 2 devices, so 2 ranks.

  Args:
    item: The item.
    config_name: The config of the task.

  Returns:
    The device count of the config's mesh for a PyTorch item, else 1.
  """
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    return 1
  config = item.input_generation_configs[config_name]
  if not config.HasField("mesh"):
    return 1
  return input_utils.mesh_device_count(config.mesh)


def _rank_spec(spec: ChildSpec, rank: int) -> ChildSpec:
  """Returns the spec of one rank of a PyTorch child, with private dirs.

  Rank 0 keeps the dirs of the block, so that its trace is the one that the
  parent checks as the block's trace. Every other rank gets its own work and
  trace directories, so that no two ranks write into one capture directory.

  Args:
    spec: The spec of the block.
    rank: The rank.

  Returns:
    The spec of the rank.
  """
  if rank == 0:
    return spec
  child_dir = os.path.dirname(spec.work_dir)
  rank_dir = os.path.join(child_dir, f"rank{rank}")
  return dataclasses.replace(
      spec,
      work_dir=os.path.join(rank_dir, "work"),
      trace_dir=os.path.join(rank_dir, "trace"),
  )


def _run_torch_ranks(
    spec: ChildSpec,
    env: _Mapping[str, str],
    world_size: int,
    deadline: float,
    verbose: bool,
    session: Any = None,
    task_key: str = "",
    dump_env: (
        _Callable[[_Mapping[str, str], int], _Mapping[str, str]] | None
    ) = None,
) -> tuple[
    dict[str, Any],
    list[np.ndarray],
    list[str],
    list[tuple[dict[str, Any], list[np.ndarray]]],
]:
  """Runs one block of a PyTorch role as one process per device.

  Each rank gets the launch environment of `multihost_lib.torch_launch_env`:
  `WORLD_SIZE`, `RANK`, `LOCAL_RANK`, a new `MASTER_PORT`, its own
  `TPU_VISIBLE_DEVICES` and the slice-builder addresses, plus compile caches
  of its own. The ranks start together and join one `torch.distributed` job.
  Local rank 0 reports the outputs; every rank's trace is merged later
  (slowest device per sample).

  Args:
    spec: The spec of the block.
    env: The environment of the block, for every rank.
    world_size: The number of ranks over every host: the devices of the item's
      mesh.
    deadline: `time.monotonic()` value at which the task times out.
    verbose: Let the children write to this process's stderr.
    session: The `multihost_lib.MultihostSession` of a multi-host run, or None.
      With a session, this host runs its share of the ranks, and the hosts agree
      on the rendezvous port.
    task_key: See `_task_key`. Used with a session.
    dump_env: Returns the compiler dump variables of a rank, from its
      environment and its local rank. None for no dumps.

  Returns:
    Local rank 0's header and arrays, the trace path of each local rank in
    rank order, and the header and arrays of local ranks 1 to N-1. A rank that
    fails makes the header a failure that names it, and the other three
    values empty. Rank 0's header has the wall time of all ranks in
    `phase_sec["child_wall"]`.

  Raises:
    WorkerTimeoutError: At the deadline. Every rank's group is killed.
    WorkerError: If the ranks cannot start, or the PyTorch runtime is CUDA,
      which runs one process on one GPU only.
  """
  if env.get(_TORCH_RUNTIME_ENV) == _TORCH_CUDA_RUNTIME:
    # The rank launch below is the torch_tpu one (TPU_VISIBLE_DEVICES, the
    # slice builder, tpu_dist). Multi-GPU PyTorch has no launch of its own.
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} a PyTorch item with a mesh of {world_size}"
        f" devices needs one process per device, which {_TORCH_RUNTIME_ENV}="
        f"{_TORCH_CUDA_RUNTIME} does not support: use a mesh of 1 device"
    )
  multihost_lib = _optional_module("multihost_lib")
  if multihost_lib is None:
    raise WorkerError("PyTorch runs over several devices need multihost_lib")
  num_hosts = session.cluster.num_processes if session is not None else 1
  if world_size % num_hosts:
    raise WorkerError(
        f"USER_ERROR: the item's mesh has {world_size} devices, which the"
        f" {num_hosts} hosts cannot share evenly"
    )
  local_world_size = world_size // num_hosts
  leased = [
      index
      for index in env.get(LEASE_DEVICE_INDICES_ENV, "").split(",")
      if index
  ]
  if leased and len(leased) != local_world_size:
    raise WorkerError(
        f"USER_ERROR: each host runs {local_world_size} ranks of the item's"
        f" mesh, but the lease of this host holds {len(leased)} devices"
    )
  visible = leased or [str(rank) for rank in range(local_world_size)]
  # torch_tpu needs the shape of the slice in every rank. It is found once per
  # layout, because asking torch_tpu starts a Python process. The CPU runtime
  # of the tests has no torch_tpu to ask.
  devices_per_chip = int(env.get(LEASE_DEVICES_PER_CHIP_ENV, "") or 1)
  num_slices = session.cluster.num_slices if session is not None else 1
  layout = (
      num_hosts,
      num_slices,
      local_world_size,
      devices_per_chip,
      tuple(env.get(name) for name in _TORCH_TOPOLOGY_VARS),
  )
  with _TORCH_TOPOLOGIES_LOCK:
    if layout not in _TORCH_TOPOLOGIES:
      _TORCH_TOPOLOGIES[layout] = multihost_lib.torch_topology(
          env,
          local_world_size,
          num_hosts=num_hosts,
          num_slices=num_slices,
          devices_per_chip=devices_per_chip,
          launcher=(
              (lambda _: None) if env.get(_TORCH_RUNTIME_ENV) == "cpu" else None
          ),
      )
    topology, source = _TORCH_TOPOLOGIES[layout]
  if session is not None:
    # Rank 0's value, so that every rank of every host agrees.
    topology = session.agree(
        f"torch_topology/{task_key}/{spec.role}/{spec.block}",
        topology,
        timeout_sec=_remaining_sec(deadline),
    )
  if not topology:
    raise WorkerError(
        "cannot find TORCH_TPU_TOPOLOGY for a PyTorch item over"
        f" {world_size} devices on {num_hosts} hosts: set it to the shape of"
        " the slice, for example 4,4,1 for 16 chips of 1 device each"
    )
  logger.info("TORCH_TPU_TOPOLOGY=%s (from the %s)", topology, source)
  if session is not None:
    rank_envs = session.torch_child_envs(
        task_key,
        spec.role,
        spec.block,
        local_world_size,
        topology=topology,
        visible_devices=visible,
    )
  else:
    # Picked together, so that no two of them can be the same port.
    master_port, *slicebuilder_ports = multihost_lib.pick_free_ports(
        local_world_size + 1
    )
    rank_envs = multihost_lib.torch_launch_env(
        None,
        local_world_size,
        master_port,
        slicebuilder_ports=slicebuilder_ports,
        topology=topology,
        visible_devices=visible,
    )
  if session is not None:
    # torch_tpu reads the slice count of a multi-slice run from here.
    num_slices = str(getattr(session.cluster, "num_slices", 1))
    rank_envs = [
        dict(rank_env, MEGASCALE_NUM_SLICES=num_slices)
        for rank_env in rank_envs
    ]
  started: list[_StartedChild] = []
  start = time.perf_counter()
  try:
    for rank, rank_env in enumerate(rank_envs):
      rank_spec = _rank_spec(spec, rank)
      if rank:
        _reset_dir(os.path.dirname(rank_spec.work_dir))
        _reset_dir(rank_spec.work_dir)
        _reset_dir(rank_spec.trace_dir)
      child_env = _apply_env(env, rank_env)
      child_env.update(_rank_cache_env(env, rank))
      if dump_env is not None:
        child_env.update(dump_env(child_env, rank))
      started.append(_start_child(rank_spec, child_env, verbose))
  except BaseException:
    for child in started:
      _kill_group(child.proc)
      os.close(child.read_fd)
    raise
  results, failed = _collect_ranks(started, deadline, verbose)
  if failed is not None:
    rank_header = results[failed][0]
    message = rank_header.get("error_message") or "the child failed"
    prefix = (
        _USER_ERROR_PREFIX + " "
        if message.startswith(_USER_ERROR_PREFIX)
        else ""
    )
    return (
        {
            "status": "EXECUTE_ERROR",
            "error_message": (
                f"{prefix}rank {failed} of {world_size}: {message}"
            ),
            "traceback": (
                rank_header.get("traceback")
                or rank_header.get("log_tail")
                or ""
            ),
        },
        [],
        [],
        [],
    )
  header, arrays = results[0]
  header["phase_sec"] = dict(
      header.get("phase_sec") or {}, child_wall=time.perf_counter() - start
  )
  traces = [str(h.get("trace_path") or "") for h, _ in results]
  return header, arrays, traces, results[1:]


def _rank_cache_env(env: _Mapping[str, str], rank: int) -> dict[str, str]:
  """Returns the compile caches of one local rank, which are its own.

  The ranks compile at the same time, so they must not share a cache. Rank 0
  keeps the role's caches. The other ranks get the same paths with a
  `_rank<N>` suffix, which stay inside the role's cache directory, except
  the torch_tpu tier-2 cache, a name under `/dev/shm/torch_tpu_cache`.

  Args:
    env: The environment of the block.
    rank: The local rank.

  Returns:
    The cache variables to change.
  """
  if not rank:
    return {}
  return {
      name: f"{env[name]}_rank{rank}"
      for name in _RANK_CACHE_ENV
      if env.get(name)
  }


def _payload_status(data: bytes | bytearray) -> str:
  """Returns the status in the header of a child's result, or ""."""
  if len(data) < _FRAME_LENGTH.size:
    return ""
  (length,) = _FRAME_LENGTH.unpack_from(data, 0)
  try:
    header = json.loads(
        bytes(data[_FRAME_LENGTH.size : _FRAME_LENGTH.size + length])
    )
  except ValueError:
    return ""
  return str(header.get("status") or "") if isinstance(header, dict) else ""


def _collect_ranks(
    started: _Sequence[_StartedChild], deadline: float, verbose: bool
) -> tuple[list[tuple[dict[str, Any], list[np.ndarray]]], int | None]:
  """Reads the results of every rank at once, and reaps their groups.

  The pipes are read together, so a rank that sends a large result never
  waits until another rank is read. When a rank closes its pipe with a
  failure, or with no result, the other ranks are killed at once: they would
  only wait for it in a collective until the deadline. Every read end is
  closed and every group is killed on every path.

  Args:
    started: The ranks, in rank order.
    deadline: `time.monotonic()` value at which the task times out.
    verbose: Whether the ranks write to this process's stderr.

  Returns:
    The header and arrays of each rank, in rank order, and the first rank
    that failed, or None. When a rank failed, only its entry holds a result.

  Raises:
    WorkerTimeoutError: At the deadline.
    WorkerError: If a rank sends more than its `_payload_limit`.
  """
  data = {child.read_fd: bytearray() for child in started}
  rank_of = {child.read_fd: rank for rank, child in enumerate(started)}
  limit_of = {child.read_fd: _payload_limit(child.spec) for child in started}
  open_fds = set(data)
  failed = None
  try:
    with selectors.DefaultSelector() as selector:
      for fd in open_fds:
        selector.register(fd, selectors.EVENT_READ)
      while open_fds and failed is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          raise TimeoutError("no result before the deadline")
        for key, _ in selector.select(remaining):
          chunk = os.read(key.fd, _READ_CHUNK_BYTES)
          if chunk:
            data[key.fd] += chunk
            if len(data[key.fd]) > limit_of[key.fd]:
              raise WorkerError(
                  f"rank {rank_of[key.fd]} sent more than"
                  f" {limit_of[key.fd]} bytes of result"
              )
            continue
          selector.unregister(key.fd)
          open_fds.discard(key.fd)
          os.close(key.fd)
          if _payload_status(data[key.fd]) != "EXECUTE_SUCCESS":
            failed = rank_of[key.fd]
            break
  except BaseException as e:
    for child in started:
      _kill_group(child.proc)
    if isinstance(e, TimeoutError):
      spec = started[0].spec
      raise WorkerTimeoutError(
          f"{spec.role} block {spec.block} did not finish in time"
      ) from e
    raise
  finally:
    for fd in open_fds:
      os.close(fd)
  empty: tuple[dict[str, Any], list[np.ndarray]] = ({}, [])
  results = [empty] * len(started)
  ranks = range(len(started)) if failed is None else [failed]
  if failed is not None:
    for rank, child in enumerate(started):
      if rank != failed:
        _kill_group(child.proc)
  for rank in ranks:
    child = started[rank]
    try:
      results[rank] = _finish_child(
          child,
          bytes(data[child.read_fd]),
          deadline,
          verbose,
          _RANK_EXIT_GRACE_SEC,
      )
    except (WorkerError, TimeoutError) as e:
      _kill_group(child.proc)
      results[rank] = (_failure_header(e), [])
      failed = rank if failed is None else failed
  return results, failed


def _apply_env(
    env: _Mapping[str, str], changes: _Mapping[str, str | None]
) -> dict[str, str]:
  """Returns `env` with `changes` applied. A None value removes a variable."""
  merged = dict(env)
  for name, value in changes.items():
    if value is None:
      merged.pop(name, None)
    else:
      merged[name] = value
  return merged


def _check_rank_traces(
    results: dict[str, Any],
    role: str,
    run: _RoleRun,
    digests: _Mapping[str, str],
) -> None:
  """Checks that every rank left exactly one trace that did not change later.

  Each rank's trace directory must hold exactly the one trace its rank
  reported, as `_check_trace_files` requires of a block, and a rank without a
  trace fails.

  Args:
    results: Receives the failures.
    role: The role.
    run: What its blocks reported.
    digests: SHA-256 of each reported trace, taken when its rank exited.
  """
  for block, paths in enumerate(run.rank_trace_paths):
    if block < len(run.rank_trace_dirs):
      dirs = run.rank_trace_dirs[block]
    else:
      dirs = [os.path.dirname(path) for path in paths]
    for rank, (trace_dir, path) in enumerate(zip(dirs, paths)):
      _check_one_trace(
          results,
          role,
          f"block {block} rank {rank}",
          trace_dir,
          path,
          digests,
          required=True,
      )


def _add_rank_blocks(
    run: _RoleRun,
    spec: ChildSpec,
    rank_results: _Sequence[tuple[_Mapping[str, Any], _Sequence[np.ndarray]]],
    num_samples: int,
) -> None:
  """Adds the results of local ranks 1..N-1 of a block to their own runs.

  Args:
    run: The run of the role, which holds rank 0's results.
    spec: The spec of the block.
    rank_results: The header and arrays of each local rank from 1 on, in rank
      order.
    num_samples: Timed samples of the task.
  """
  for rank, (header, arrays) in enumerate(rank_results, start=1):
    while len(run.rank_runs) < rank:
      run.rank_runs.append(_new_role_run(num_samples))
    _add_block(run.rank_runs[rank - 1], _rank_spec(spec, rank), header, arrays)


def _merge_rank_wall_times(run: _RoleRun) -> None:
  """Takes each sample's wall time from the slowest local rank."""
  for rank_run in run.rank_runs:
    run.per_sample_sec = [
        max(own, other)
        for own, other in zip(run.per_sample_sec, rank_run.per_sample_sec)
    ]


def _peer_check_results(
    runs: _Mapping[str, _RoleRun],
    digests: _Mapping[str, str],
    template: _Mapping[str, Any],
    atol: float,
    rtol: float,
    multihost: bool = False,
    sqnr_options: sqnr_report_lib.SqnrOptions | None = None,
    output_checks: compare_lib.OutputChecks | None = None,
) -> dict[str, Any]:
  """Runs the checks that one process's runs and traces allow.

  Used for each local rank of a PyTorch role over several processes, and on
  each host of a multi-host run. The rank or host is checked against the
  baseline role of the same rank or host: its traces, inputs, environment,
  separators, engine modules and outputs.

  Args:
    runs: The runs of the roles on the rank or host.
    digests: SHA-256 of each reported trace, taken when its child exited.
    template: Shared results entries: `nonce`, `num_executions` and each
      `{role}_timing_mode`.
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    multihost: See `_role_results`.
    sqnr_options: The SQNR settings of the run. Only an enforced report is
      measured here, because only the verdicts reach process 0.
    output_checks: The run's checks. None is `compare_lib.DEFAULT_CHECKS`.

  Returns:
    The results of the checks: `timing_integrity_failures` and, per role,
    `{role}_per_sample_match` and `{role}_mismatch_reasons`.
  """
  if sqnr_options is not None and not sqnr_options.enforce:
    sqnr_options = None
  results: dict[str, Any] = dict(template)
  results["timing_integrity_failures"] = {}
  roles = list(runs)
  for role, run in runs.items():
    results.update(_role_results(role, run, multihost=multihost))
  _check_trace_files(results, runs, digests)
  trace_timing_lib.annotate_results(
      results, roles, expected_samples=int(results.get("num_executions") or 0)
  )
  _check_inputs(results, runs)
  _check_env_changes(results, runs)
  _check_fingerprint_modules(results, runs)
  _check_separators(results, roles)
  _check_engine_modules(results, roles)
  _check_correctness(
      results,
      runs,
      atol,
      rtol,
      xparity_ulp=False,
      sqnr_options=sqnr_options,
      output_checks=output_checks,
  )
  # Only a host's runs hold ranks. A rank's runs have none, so this stops.
  _check_local_ranks(
      results,
      runs,
      digests,
      template,
      atol,
      rtol,
      multihost=multihost,
      sqnr_options=sqnr_options,
      output_checks=output_checks,
  )
  return results


def _peer_summary(
    peer: _Mapping[str, Any], roles: _Sequence[str]
) -> dict[str, Any]:
  """Keeps the small, JSON-only part of `_peer_check_results` to send."""
  summary: dict[str, Any] = {
      "timing_integrity_failures": {
          role: list(reasons)
          for role, reasons in (
              peer.get("timing_integrity_failures") or {}
          ).items()
          if reasons
      }
  }
  for role in roles:
    for key in (f"{role}_per_sample_match", f"{role}_mismatch_reasons"):
      if key in peer:
        summary[key] = list(peer[key])
  return summary


def _merge_peer_results(
    results: dict[str, Any],
    peer: Any,
    label: str,
    roles: _Sequence[str],
) -> None:
  """Merges the checks of a rank or host into the results of process 0.

  A failure of the peer fails the role. A sample matches only if it matches
  on every peer. A peer that sent no usable summary fails every role.

  Args:
    results: The results of process 0.
    peer: What `_peer_summary` returned for the peer.
    label: Names the peer in failures, for example `rank 1` or `host 2`.
    roles: The roles.
  """
  if not isinstance(peer, _Mapping) or not isinstance(
      peer.get("timing_integrity_failures"), _Mapping
  ):
    for role in roles:
      _failures(results, role).append(f"{label}: sent no check results")
    return
  for role, reasons in peer["timing_integrity_failures"].items():
    for reason in reasons if isinstance(reasons, list) else [reasons]:
      _failures(results, str(role)).append(f"{label}: {reason}")
  for role in roles:
    match = peer.get(f"{role}_per_sample_match")
    own = results.get(f"{role}_per_sample_match")
    if not isinstance(own, list):
      continue
    if isinstance(match, list) and len(match) == len(own):
      merged = [bool(a) and bool(b) for a, b in zip(own, match)]
    else:
      merged = [False] * len(own)
      match = []
      results.setdefault(f"{role}_mismatch_reasons", []).append(
          f"{label}: no verdict for every sample"
      )
    results[f"{role}_per_sample_match"] = merged
    results[f"{role}_outputs_match_reference"] = bool(merged) and all(merged)
    reasons = [
        f"{label}: {reason}"
        for reason in peer.get(f"{role}_mismatch_reasons") or []
    ]
    if reasons:
      results[f"{role}_mismatch_reasons"] = (
          list(results.get(f"{role}_mismatch_reasons") or []) + reasons
      )[:20]


def _check_local_ranks(
    results: dict[str, Any],
    runs: _Mapping[str, _RoleRun],
    digests: _Mapping[str, str],
    template: _Mapping[str, Any],
    atol: float,
    rtol: float,
    multihost: bool = False,
    sqnr_options: sqnr_report_lib.SqnrOptions | None = None,
    output_checks: compare_lib.OutputChecks | None = None,
) -> None:
  """Checks every local rank of the PyTorch roles over several processes.

  Each rank's traces must be intact, and local ranks 1..N-1 are checked like
  rank 0 against the baseline role of the same rank (see
  `_peer_check_results`). Their failures and verdicts are merged into
  `results` as `rank <r>: ...`.

  Args:
    results: Receives the failures and verdicts.
    runs: The runs of the roles. Rank 0's results are in each run.
    digests: SHA-256 of each reported trace, taken when its child exited.
    template: See `_peer_check_results`.
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    multihost: See `_role_results`.
    sqnr_options: See `_peer_check_results`.
    output_checks: See `_peer_check_results`.
  """
  roles = list(runs)
  for role, run in runs.items():
    if run.rank_trace_paths:
      _check_rank_traces(results, role, run, digests)
  num_ranks = max((len(run.rank_runs) for run in runs.values()), default=0)
  for rank in range(1, num_ranks + 1):
    rank_runs = {
        role: run.rank_runs[rank - 1]
        for role, run in runs.items()
        if len(run.rank_runs) >= rank
    }
    if len(rank_runs) != len(runs):
      for role in roles:
        _failures(results, role).append(
            f"rank {rank}: not every role reported this rank"
        )
      continue
    peer = _peer_check_results(
        rank_runs,
        digests,
        template,
        atol,
        rtol,
        multihost=multihost,
        sqnr_options=sqnr_options,
        output_checks=output_checks,
    )
    _merge_peer_results(
        results, _peer_summary(peer, roles), f"rank {rank}", roles
    )


def _tolerances(
    headers: _Mapping[str, _Mapping[str, Any]], roles: _Sequence[str]
) -> tuple[float, float]:
  """Returns the `(atol, rtol)` that the baseline role's child reported.

  Args:
    headers: The child header of each role.
    roles: The roles that ran.

  Returns:
    The tolerances of the reference, or of `_baseline_role` without one, so
    that a candidate cannot choose them.
  """
  header = headers[_baseline_role(roles) or roles[0]]
  atol = header.get("atol")
  rtol = header.get("rtol")
  return (
      input_utils.DEFAULT_ATOL if atol is None else float(atol),
      input_utils.DEFAULT_RTOL if rtol is None else float(rtol),
  )


def _merge_rank_traces(
    results: dict[str, Any], role: str, run: _RoleRun
) -> None:
  """Times a PyTorch role over every rank.

  The trace of each rank holds only its own device, which is `/device:TPU:0`
  in every rank's trace, so the ranks are merged like the hosts of a
  multi-host run, with a strict device count of one per rank. Each sample is
  timed from a synchronized start: separate processes launch their programs
  at different times, at least as much as one process over several devices.

  Args:
    results: The results; receives the times or a failure.
    role: The role.
    run: What its blocks reported.
  """
  multihost_lib = _optional_module("multihost_lib")
  if multihost_lib is None:
    _failures(results, role).append("FAIL_TIMING: multihost_lib is missing")
    return
  world_size = len(run.rank_trace_paths[0])
  timing = multihost_lib.merge_block_timings(
      [dict(enumerate(paths)) for paths in run.rank_trace_paths],
      run.block_sample_counts,
      run.separator_modules[0] if run.separator_modules else "",
      world_size,
      role_modules=_role_module_set(run),
      engine_module_prefixes=_engine_module_prefixes(run),
      synchronized_start=True,
  )
  if timing.failure_reason:
    _drop_merged_times(results, role)
    _failures(results, role).append(
        f"FAIL_TIMING: across ranks: {timing.failure_reason}"
    )
    return
  _set_merged_times(results, role, timing, "rank")


def _task_key(
    item: xloop_item_pb2.XLoopItem,
    config_name: str,
    timing_mode: str,
    task_label: str = "",
) -> str:
  """Names one run of a task in the rendezvous keys of a multi-host run.

  Every host derives the same key from the same task, so their rendezvous
  points match. The timing mode is part of it, because a task that restarts
  in window mode must not reuse the keys of its first attempt. The task label
  is part of it, because two items without a name or an ID would otherwise
  get the same key.

  Args:
    item: The item.
    config_name: The config of the task.
    timing_mode: `module` or `window`.
    task_label: A label that is unique among the tasks of the run and the same
      on every host, for example the item's label.

  Returns:
    A short, path-safe key.
  """
  digest = hashlib.sha256(
      f"{item.name}\0{item.id}\0{config_name}\0{task_label}".encode("utf-8")
  ).hexdigest()[:16]
  return f"{digest}_{timing_mode}"


def _remaining_sec(deadline: float) -> float:
  """Returns the seconds left until `deadline`, for a wait that must end then.

  Args:
    deadline: A `time.monotonic()` value.

  Returns:
    The seconds left, above 0.

  Raises:
    WorkerTimeoutError: If the deadline has passed.
  """
  remaining = deadline - time.monotonic()
  if remaining <= 0:
    raise WorkerTimeoutError("the task ran out of time")
  return remaining


def _task_label(output_dir: str, config_name: str) -> str:
  """Returns the label of a task for `_task_key`: its directory's last parts.

  The run gives each task the directory `<item label>/<config>` under the
  output root, and each later adaptive round the directory
  `<item label>/<config>/round_<n>` (`xloop_lib._with_more_rounds`). The
  label is `<item label>/<config>`, plus `/round_<n>` for a round. So it is
  unique among the run's tasks and rounds, even for items without a name or
  an ID, and it is the same on every host, whatever its output root. A config
  that is itself named like a round directory is told apart by its name.

  Args:
    output_dir: The task directory.
    config_name: The config of the task.

  Returns:
    `<item label>/<config>`, or `<item label>/<config>/round_<n>`.
  """
  path = os.path.abspath(output_dir)
  base = os.path.basename(path)
  parent = os.path.dirname(path)
  is_round = re.fullmatch(r"round_[0-9]+", base) is not None and (
      base != config_name or os.path.basename(parent) == config_name
  )
  task_path = parent if is_round else path
  label = os.path.join(
      os.path.basename(os.path.dirname(task_path)),
      os.path.basename(task_path),
  )
  return os.path.join(label, base) if is_round else label


def _warms_input_cache(
    item: xloop_item_pb2.XLoopItem, options: TaskOptions, session: Any
) -> bool:
  """Whether a task first fills its input cache in a child of its own.

  Not in a multi-host run: that child would start the TPU runtime on this
  host alone, outside the run's rendezvous, while the other hosts start
  their first role. The roles then compile their own input programs.

  Args:
    item: The item.
    options: The task options.
    session: The `multihost_lib.MultihostSession`, or None.

  Returns:
    True to run the input-cache child.
  """
  return (
      options.warm_input_cache
      and not options.in_process
      and session is None
      and item.kernel_type != xloop_item_pb2.KernelType.TORCH
  )


def _child_dump_env(
    options: TaskOptions,
    env: _Mapping[str, str],
    role: str,
    block: int,
    rank: int | None = None,
) -> dict[str, str]:
  """Returns the compiler flag variables of one child.

  Each child dumps into a directory of its own, so that no child overwrites
  the dumps of another. The flags extend the ones in the child's
  environment, and a flag that is already there is not added again.

  Args:
    options: The task options, with `dump_dir`, `dump_options`, `llo_debug_info`
      and `llo_analysis`.
    env: The child's environment so far.
    role: The child's role, or `INPUTS_CHILD`.
    block: The child's block.
    rank: The local rank of a PyTorch child over several processes, else None.

  Returns:
    The `XLA_FLAGS` and `LIBTPU_INIT_ARGS` values to set, or nothing.
  """
  if not (options.dump_dir or options.llo_debug_info or options.llo_analysis):
    return {}
  if role == INPUTS_CHILD:
    dump_dir = dump_lib.inputs_dump_dir(options.dump_dir)
  else:
    dump_dir = dump_lib.block_dump_dir(options.dump_dir, role, block, rank)
  return dump_lib.flag_env(
      dump_dir,
      options.llo_debug_info,
      base_env=env,
      options=options.dump_options,
      llo_analysis=options.llo_analysis,
  )


def _rank_dump_env(
    options: TaskOptions, role: str, block: int
) -> _Callable[[_Mapping[str, str], int], dict[str, str]]:
  """Returns the `dump_env` argument of `_run_torch_ranks` for one block."""

  def dump_env(env: _Mapping[str, str], rank: int) -> dict[str, str]:
    return _child_dump_env(options, env, role, block, rank)

  return dump_env


def _agree_child_status(
    session: Any,
    task_key: str,
    role: str,
    block: int,
    header: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
  """Fails a child on every host if it failed on any host.

  Every host must run the same children in the same order, or the next
  child's rendezvous never completes. A failure on one host therefore fails
  the task on every host.

  Args:
    session: The `multihost_lib.MultihostSession`.
    task_key: See `_task_key`.
    role: The role of the child.
    block: The block of the child.
    header: What this host's child reported.
    timeout_sec: How long to wait for the other hosts' children. Above 0.

  Returns:
    `header`, or a failure header naming the hosts whose child failed.
  """
  status = str(header.get("status") or "")
  statuses = session.allgather(
      f"{task_key}/status/{role}/{block}",
      {"status": status, "error": str(header.get("error_message") or "")},
      timeout_sec,
  )
  failed = [
      rank
      for rank, other in enumerate(statuses)
      if not isinstance(other, _Mapping)
      or other.get("status") != "EXECUTE_SUCCESS"
  ]
  if not failed or status != "EXECUTE_SUCCESS":
    return header
  first = statuses[failed[0]]
  error = first.get("error", "") if isinstance(first, _Mapping) else ""
  prefix = (
      _USER_ERROR_PREFIX + " " if error.startswith(_USER_ERROR_PREFIX) else ""
  )
  return {
      "status": "EXECUTE_ERROR",
      "error_message": f"{prefix}the child failed on hosts {failed}: {error}",
  }


def _header_cores_per_device(header: _Mapping[str, Any]) -> int:
  """Returns the TensorCores of each device that a child header reports, or 1.

  Args:
    header: The header of a role's child (see `_cores_per_device`).
  """
  cores = header.get("cores_per_device")
  return cores if isinstance(cores, int) and cores > 0 else 1


def _merge_host_traces(
    session: Any,
    task_key: str,
    runs: _Mapping[str, _RoleRun],
    output_dir: str,
    timeout_sec: float,
    cores_per_device: _Mapping[str, int] | None = None,
) -> dict[str, Any]:
  """Publishes this host's traces and merges every host's on process 0.

  Args:
    session: The `multihost_lib.MultihostSession`.
    task_key: See `_task_key`.
    runs: The runs of the roles on this host.
    output_dir: The task directory, for the downloaded traces.
    timeout_sec: How long to wait for the other hosts.
    cores_per_device: The TensorCores of each device of each role (see
      `_header_cores_per_device`), or None for 1. The reader groups the device
      planes of a megacore device into one device.

  Returns:
    On process 0, the `multihost_lib.MultiHostTiming` of each role. Empty on
    the other hosts.
  """
  for role, run in runs.items():
    if run.rank_trace_paths:
      _publish_rank_traces(session, task_key, role, run)
    else:
      for block, trace_dir in enumerate(run.trace_dirs):
        session.publish_trace(task_key, role, block, trace_dir)
  merged: dict[str, Any] = {}
  scratch = os.path.join(output_dir, _MULTIHOST_SCRATCH_DIR)
  for role, run in runs.items():
    if run.rank_trace_paths:
      merged[role] = _merge_published_ranks(
          session, task_key, role, run, scratch, timeout_sec
      )
      continue
    # Every host has the same separators, so every host takes part in the
    # same merges, and the rendezvous keys stay in step.
    merged[role] = session.merge_role(
        task_key,
        role,
        run.block_sample_counts,
        run.separator_modules[0] if run.separator_modules else "",
        run.mesh_device_count,
        scratch,
        timeout_sec=timeout_sec,
        role_modules=None if run.skip_jit else _role_module_set(run),
        engine_module_prefixes=_engine_module_prefixes(run),
        # Hosts launch their programs at different times; see
        # `multihost_lib.merge_host_timings`.
        synchronized_start=True,
        cores_per_device=(cores_per_device or {}).get(role, 1),
    )
  return {role: timing for role, timing in merged.items() if timing is not None}


def _engine_module_prefixes(run: _RoleRun) -> tuple[str, ...]:
  """Returns the engine module prefixes of a role, its fingerprint included.

  The merge over processes only leaves these modules out of the time, so the
  fingerprint of the first block can go with the engine modules here.
  `_check_fingerprint_modules` fails a role whose blocks disagree on it.

  Args:
    run: What the blocks of the role reported.
  """
  return trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES + tuple(
      name for name in run.fingerprint_modules[:1] if name
  )


def _role_module_set(run: _RoleRun) -> set[str] | None:
  """Returns the module-name prefixes of a role, or None if it has none."""
  names = {name for name in run.module_names if name}
  return names or None


def _publish_rank_traces(
    session: Any, task_key: str, role: str, run: _RoleRun
) -> None:
  """Copies the trace of each local rank of a PyTorch role to the output.

  Each rank's trace goes where the trace of a host with the rank's global
  index would go, so that process 0 merges the ranks like hosts. The engine
  chose each rank's trace directory, so that directory is copied, not the
  directory of the trace path that the child reported.

  Args:
    session: The `multihost_lib.MultihostSession`.
    task_key: The trace location of the task.
    role: The role.
    run: What its blocks reported on this host.
  """
  multihost_lib = _optional_module("multihost_lib")
  local_world_size = len(run.rank_trace_paths[0])
  first_rank = session.cluster.process_id * local_world_size
  for block, trace_dirs in enumerate(run.rank_trace_dirs):
    for local_rank, trace_dir in enumerate(trace_dirs):
      multihost_lib.upload_dir(
          trace_dir,
          multihost_lib.host_trace_uri(
              session.output_uri,
              f"{session.run_id}/{task_key}",
              role,
              block,
              first_rank + local_rank,
          ),
      )


def _merge_published_ranks(
    session: Any,
    task_key: str,
    role: str,
    run: _RoleRun,
    scratch: str,
    timeout_sec: float,
) -> Any:
  """Merges the published traces of every rank of every host, on process 0.

  Args:
    session: The `multihost_lib.MultihostSession`.
    task_key: The trace location of the task.
    role: The role.
    run: What its blocks reported on this host.
    scratch: A local directory for downloaded traces.
    timeout_sec: How long to wait for the other hosts.

  Returns:
    On process 0, the `multihost_lib.MultiHostTiming`. None on other hosts.
  """
  session.barrier(f"traces/{task_key}/{role}", timeout_sec)
  if not session.cluster.is_coordinator:
    return None
  multihost_lib = _optional_module("multihost_lib")
  world_size = len(run.rank_trace_paths[0]) * session.cluster.num_processes
  dirs_by_block = []
  for block in range(len(run.block_sample_counts)):
    dirs = {}
    for rank in range(world_size):
      uri = multihost_lib.host_trace_uri(
          session.output_uri, f"{session.run_id}/{task_key}", role, block, rank
      )
      dirs[rank] = multihost_lib.download_dir(
          uri, os.path.join(scratch, role, f"block{block}", f"rank{rank}")
      )
    dirs_by_block.append(dirs)
  return multihost_lib.merge_block_timings(
      dirs_by_block,
      run.block_sample_counts,
      run.separator_modules[0] if run.separator_modules else "",
      world_size,
      role_modules=_role_module_set(run),
      engine_module_prefixes=_engine_module_prefixes(run),
      synchronized_start=True,
  )


def _drop_merged_times(results: dict[str, Any], role: str) -> None:
  """Removes the times of a role whose merge over processes failed."""
  for key in (
      "trace_matched_execution_times_sec",
      "slowest_device_execution_times_sec",
      "device_execution_times_sec",
  ):
    results.pop(f"{role}_{key}", None)


def _set_merged_times(
    results: dict[str, Any], role: str, timing: Any, process_label: str
) -> None:
  """Writes the times of a role merged over several processes.

  Args:
    results: The results of process 0.
    role: The role.
    timing: Its `multihost_lib.MultiHostTiming`.
    process_label: What a process is, `host` or `rank`, for device names.
  """

  def label(device: str) -> str:
    return device.replace("host", process_label, 1)

  results[f"{role}_trace_matched_execution_times_sec"] = timing.samples_sec
  if timing.synchronized:
    # The rule before the synchronized start, for side-by-side reports.
    results[f"{role}_slowest_device_execution_times_sec"] = (
        timing.slowest_device_samples_sec
    )
  else:
    results.pop(f"{role}_slowest_device_execution_times_sec", None)
  results[f"{role}_device_execution_times_sec"] = {
      label(device): times for device, times in timing.per_device_sec.items()
  }
  results[f"{role}_timing_device"] = label(timing.timing_device)
  if timing.notes:
    results.setdefault(f"{role}_timing_notes", []).extend(timing.notes)


def _apply_multihost_timing(
    results: dict[str, Any], role: str, timing: Any
) -> None:
  """Replaces a role's per-host trace times with the times over all hosts.

  Args:
    results: The results of process 0.
    role: The role.
    timing: Its `multihost_lib.MultiHostTiming`.
  """
  if timing.failure_reason:
    _drop_merged_times(results, role)
    _failures(results, role).append(
        f"FAIL_TIMING: across hosts: {timing.failure_reason}"
    )
    return
  _set_merged_times(results, role, timing, "host")


def _invalidate_times(results: dict[str, Any], roles: _Sequence[str]) -> None:
  """Removes every role's times, so that no speedup can be computed.

  The wall-clock and device times that failed the checks stay in the
  results under `{role}_invalidated_<key>`, for reports, where no speedup is
  computed from them.

  Args:
    results: The results.
    roles: The roles.
  """
  for role in roles:
    wall = results.get(f"{role}_per_sample_sec") or []
    if any(wall):
      results[f"{role}_invalidated_per_sample_sec"] = list(wall)
    results[f"{role}_per_sample_sec"] = [0.0] * len(wall)
    results[f"{role}_active_sec"] = 0.0
    for key in (
        "trace_matched_execution_times_sec",
        "slowest_device_execution_times_sec",
        "device_execution_times_sec",
    ):
      value = results.pop(f"{role}_{key}", None)
      if value is not None:
        results[f"{role}_invalidated_{key}"] = value


def _write_json(path: str, value: _Mapping[str, Any]) -> None:
  _safe_write(
      path,
      json.dumps(value, indent=2, sort_keys=True, default=str).encode("utf-8"),
  )


def _write_status(output_dir: str, status: _Mapping[str, Any]) -> None:
  """Writes `status.json`, with credentials removed from its text values."""
  os.makedirs(output_dir, exist_ok=True)
  redacted = {
      name: failure_record.redact(value) if isinstance(value, str) else value
      for name, value in status.items()
  }
  _write_json(os.path.join(output_dir, STATUS_FILENAME), redacted)


def _selected_roles(
    item: xloop_item_pb2.XLoopItem, roles: _Sequence[str]
) -> list[str]:
  requested = [r for r in roles if r in input_utils.ROLES]
  available = input_utils.present_roles(item)
  selected = [r for r in requested if r in available]
  if not selected:
    raise WorkerError(
        f"item {item.name!r} defines no code for any of the requested roles"
        f" {list(roles)}; it defines {list(available)}"
    )
  return selected


def run_task(
    item: xloop_item_pb2.XLoopItem,
    config_name: str,
    output_dir: str,
    options: TaskOptions,
    lease_env: _Mapping[str, str | None] | None = None,
    session: Any = None,
) -> dict[str, Any]:
  """Runs one `(item, config)` task and writes its results.

  Module mode times one module per sample, which is wrong for a `skip_jit`
  role that may run several. So unless the user chose module mode on purpose
  (`timing_mode_explicit`), a task whose reference reports `skip_jit` or
  `whole_call_timing` in its child header starts again in window mode, and
  every role's timing notes say `WINDOW_MODE_FOR_SKIP_JIT_NOTE`. Only the
  reference decides (`_timing_mode_role`): a candidate that reports one of
  them while the reference does not keeps the mode, and gets a timing note.
  PyTorch roles are only timed by windows: a
  PyTorch task without an explicit timing mode runs in window mode from the
  start, with the note `WINDOW_MODE_FOR_TORCH_NOTE`. So does a multi-host
  task, with `WINDOW_MODE_FOR_MULTIHOST_NOTE`: only windows can be merged
  over hosts.

  In a multi-host run, every host calls this for the same task, in the same
  order. The hosts agree on the nonce, the fingerprint seed and the checked
  samples, give each child a new coordinator port, and fail a child on every
  host if it fails on one. Each host publishes its traces, and process 0
  merges them (the slowest device over all hosts) and alone checks and
  writes the results.

  Args:
    item: The item.
    config_name: Input-generation config to run. Empty picks the first.
    output_dir: The task directory: traces, `results.json`, `status.json`.
    options: How to run it.
    lease_env: The chip lease's variables, for every child. A None value removes
      the variable.
    session: The `multihost_lib.MultihostSession` of a multi-host run, or None.

  Returns:
    The results dictionary, as written to `results.json`. On a host other
    than process 0 of a multi-host run, only `RESULTS_ON_PROCESS_0_KEY` and the
    cluster.

  Raises:
    WorkerTimeoutError: If the task ran out of time.
    WorkerError: If the item cannot be executed, or is a PyTorch item or a
      multi-host task with an explicit timing mode other than window.
  """
  start = time.monotonic()
  if session is not None and options.timing_mode != "window":
    if options.timing_mode_explicit:
      raise WorkerError(
          f"USER_ERROR: --timing_mode={options.timing_mode} is not supported"
          " with --multihost, where the windows of every host are merged."
          " Leave --timing_mode unset or set it to window."
      )
    return _run_task_once(
        item,
        config_name,
        output_dir,
        dataclasses.replace(
            options, timing_mode="window", timing_mode_explicit=True
        ),
        lease_env,
        note=WINDOW_MODE_FOR_MULTIHOST_NOTE,
        session=session,
    )
  if (
      item.kernel_type == xloop_item_pb2.KernelType.TORCH
      and options.timing_mode != "window"
  ):
    if options.timing_mode_explicit:
      raise WorkerError(
          f"--timing_mode={options.timing_mode} is not supported for PyTorch"
          " items, which are timed in window mode only. Leave --timing_mode"
          " unset or set it to window."
      )
    torch_window = dataclasses.replace(
        options, timing_mode="window", timing_mode_explicit=True
    )
    return _run_task_once(
        item,
        config_name,
        output_dir,
        torch_window,
        lease_env,
        note=WINDOW_MODE_FOR_TORCH_NOTE,
        session=session,
    )
  try:
    if (
        options.timing_mode == "module"
        and not options.timing_mode_explicit
        and _has_mesh(item, config_name)
    ):
      # Module mode reads one module per device, whose time holds the launch
      # skew of the devices; windows time the mesh from a synchronized start.
      return _run_task_once(
          item,
          config_name,
          output_dir,
          dataclasses.replace(
              options, timing_mode="window", timing_mode_explicit=True
          ),
          lease_env,
          note=WINDOW_MODE_FOR_MESH_NOTE,
          session=session,
      )
    return _run_task_once(
        item, config_name, output_dir, options, lease_env, session=session
    )
  except _SwitchToWindowMode:
    logger.info(
        "%s: the reference asks for window mode; timing in window mode",
        output_dir,
    )
  remaining = options.worker_timeout_sec - (time.monotonic() - start)
  if remaining <= 0:
    raise WorkerTimeoutError("the task ran out of time before window mode")
  window = dataclasses.replace(
      options,
      timing_mode="window",
      timing_mode_explicit=True,
      worker_timeout_sec=remaining,
  )
  results = _run_task_once(
      item,
      config_name,
      output_dir,
      window,
      lease_env,
      note=WINDOW_MODE_FOR_SKIP_JIT_NOTE,
      session=session,
  )
  return results


@dataclasses.dataclass
class _TaskRun:
  """The state that the phases of one `_run_task_once` call share.

  `_start_task_run` sets every field up to and including `runs` once. The
  block loop changes the fields after `runs`, and the checks read them all.

  Attributes:
    item: The item.
    config_name: The selected input-generation config.
    output_dir: The task directory.
    options: How to run the task.
    lease_env: The chip lease's variables.
    session: The `multihost_lib.MultihostSession`, or None.
    roles: The roles that run, in order.
    item_env: The variables that the item asks for.
    blocks: The sample positions of each block.
    nonce: The run nonce, the same on every host.
    fingerprint_seed: The seed of the output fingerprints.
    digest_seed: The seed of the input digests.
    public_seed: The seed that the caller gave, which the results hold. The
      children may get a seed derived from it (`_input_seed`) in `options.seed`,
      which no file of the task holds.
    checked: The samples whose full outputs are kept and compared.
    task_key: The key of the task in multi-host agreements.
    cache_key: Names the role caches. It is not the nonce, which role code must
      never learn: the children can read their cache variables and directories.
    torch_ranks: The processes per (role, block) of a PyTorch item.
    item_bytes: The serialized item that the children read, without its baseline
      fields.
    item_sha256: The SHA-256 of `item_bytes`.
    children_dir: The parent of the child directories.
    role_manifests: The manifest of each role's package path at the start.
    task_start: `time.monotonic()` at the start of the task.
    deadline: `time.monotonic()` by which the task must end.
    mode_role: The role whose child header may switch automatic module mode to
      window mode.
    check_caches: Whether the role compile caches are checked. In process, JAX
      reads its cache dir once, so the roles cannot get caches of their own, and
      their manifests would change for reasons no role caused.
    runs: The measured blocks of each role.
    results: The results dictionary, as it is built.
    headers: The first child header of each role.
    cache_manifests: The compile cache manifests of each role after its last
      block.
    trace_digests: The digest of each trace file, by real path.
    started: The roles that started at least one block.
    reference_bytes_per_sample: The output bytes of one kept sample of the
      reference, once it has run.
    input_cache: The input compile cache dir, or "".
    input_manifest: The manifest of `input_cache` after it was filled.
    input_cache_changed: Set once a change to the input cache is recorded:
      against the role whose block just ran, or against the role about to start
      when the change came while no child of a role was running.
    mode_attributes: What each role's headers asked for.
    role_walls: The wall time of each finished block, by role. A timeout records
      them, so that the blame can tell a slow host from a slow candidate.
    current_role: The role of the block that runs now, or "".
    setup_sec: Seconds from the task start to its first role block: the input
      children and other setup, which share the budget with the roles. None
      before the first block.
    host_inputs_path: The file of host-made inputs, or "".
    host_inputs_sha256: The digest of the host-made inputs after the host child
      wrote them (`_host_inputs_sha256`), or "".
    host_inputs_fds: The sealed memory files of the host-made inputs and their
      keys (`_seal_host_inputs`), which replace `host_inputs_path`, or ().
    oracle_path: Where the oracle child wrote the oracle outputs, or "". The
      parent removes the file once it has read it.
    oracle: The oracle outputs by sample position, or empty.
    reference_block_manifest: The manifest of the reference's package path after
      its last block, in a task with an oracle, or None before that block ran.
  """

  item: xloop_item_pb2.XLoopItem
  config_name: str
  output_dir: str
  options: TaskOptions
  lease_env: _Mapping[str, str | None] | None
  session: Any
  roles: list[str]
  item_env: dict[str, str]
  blocks: list[range]
  nonce: str
  fingerprint_seed: int
  digest_seed: int
  public_seed: int
  checked: list[int]
  task_key: str
  cache_key: str
  torch_ranks: int
  item_bytes: bytes
  item_sha256: str
  children_dir: str
  role_manifests: dict[str, str]
  task_start: float
  deadline: float
  mode_role: str
  check_caches: bool
  runs: dict[str, _RoleRun]
  results: dict[str, Any] = dataclasses.field(
      default_factory=lambda: {"timing_integrity_failures": {}}
  )
  headers: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
  cache_manifests: dict[str, list[str]] = dataclasses.field(
      default_factory=dict
  )
  trace_digests: dict[str, str] = dataclasses.field(default_factory=dict)
  started: set[str] = dataclasses.field(default_factory=set)
  reference_bytes_per_sample: float = 0.0
  input_cache: str = ""
  input_manifest: str = ""
  input_cache_changed: bool = False
  mode_attributes: dict[str, frozenset[str]] = dataclasses.field(
      default_factory=dict
  )
  role_walls: dict[str, list[float]] = dataclasses.field(default_factory=dict)
  current_role: str = ""
  setup_sec: float | None = None
  host_inputs_path: str = ""
  host_inputs_sha256: str = ""
  host_inputs_fds: tuple[int, ...] = ()
  oracle_path: str = ""
  oracle: dict[int, list[np.ndarray]] = dataclasses.field(default_factory=dict)
  reference_block_manifest: str | None = None

  def child_env(
      self, cache_env: _Mapping[str, str], tmp_dir: str
  ) -> dict[str, str]:
    """Returns the environment of one child of the task."""
    return _child_env(
        self.lease_env or {},
        self.item_env,
        self.options.extra_env,
        cache_env,
        tmp_dir,
    )

  def run_child_now(
      self, spec: ChildSpec, env: _Mapping[str, str]
  ) -> tuple[dict[str, Any], list[np.ndarray], float]:
    """Runs one child, here or in a process of its own, and times it."""
    start = time.perf_counter()
    if self.options.in_process:
      # Like `PYTHONDONTWRITEBYTECODE` in a child: no `.pyc` file lands in a
      # role package, whose manifest counts them.
      dont_write_bytecode = sys.dont_write_bytecode
      sys.dont_write_bytecode = True
      try:
        with _environ_applied(env):
          header, arrays = _run_child_in_process(spec)
      finally:
        sys.dont_write_bytecode = dont_write_bytecode
    else:
      kwargs = {}
      if self.session is not None:
        # A JAX child of a multi-host run that has sent its result can
        # still wait in the JAX distributed shutdown for a host that
        # failed. Its result is complete, so it is killed after the grace.
        # A single-host child keeps the call that it always had.
        kwargs["exit_grace_sec"] = _RANK_EXIT_GRACE_SEC
      header, arrays = _run_child_process(
          spec, env, self.deadline, self.options.verbose, **kwargs
      )
    return header, arrays, time.perf_counter() - start


def _remove_role_caches(
    output_dir: str, roles: _Sequence[str], cache_key: str, torch_ranks: int
) -> None:
  """Removes the compile caches of the roles, except the task-level one."""
  for role in roles:
    for path in _role_cache_dirs(output_dir, role, cache_key, torch_ranks)[1:]:
      shutil.rmtree(path, ignore_errors=True)


def _with_output_checks(
    config: xloop_item_pb2.InputGenerationConfig,
    options: TaskOptions,
) -> TaskOptions:
  """Returns the options with the task's output checks and SQNR settings.

  The checks come from the run flags and the item's `CORRECTNESS` and
  `MAX_ULP` (`compare_lib.resolve_checks`). The sqnr check enforces the
  SQNR report at the run's floor. The item's `MIN_SQNR_DB` sets that floor
  only when no policy gate, flag or variable set one (the floor source is
  still `FLOOR_SOURCE_DEFAULT`) and the task has the sqnr check.

  Args:
    config: The task's input-generation config.
    options: How to run the task.

  Raises:
    WorkerError: A user error, if the item's hooks are not valid or conflict
      with the flags, or a baseline-record run picks other checks than
      allclose.
  """
  try:
    hooks = compare_lib.item_checks(config.input_generation_code)
    checks = compare_lib.resolve_checks(
        hooks,
        flag_checks=options.correctness_checks,
        flag_max_ulp=options.max_ulp,
        sqnr_enforced=options.sqnr.enforce,
        flag_sampled_check_elements=options.sampled_check_elements,
    )
  except ValueError as e:
    raise WorkerError(f"{_USER_ERROR_PREFIX} {e}") from e
  if (
      options.golden_path
      and hooks.values_compared
      and checks.checks != compare_lib.DEFAULT_CHECKS
  ):
    # The resolved set decides, so `--max_ulp` and an SQNR floor, which add
    # checks to the default set, are refused too.
    raise WorkerError(
        f"{_USER_ERROR_PREFIX} a run against a baseline record compares the"
        " golden outputs with allclose only, so it cannot use the checks"
        f" {list(checks.checks)} (set from the {checks.source}, with"
        " --max_ulp or an SQNR floor adding to it)"
    )
  if not hooks.values_compared:
    # `CORRECTNESS = 'none'`: no value is compared, whatever the set.
    checks = dataclasses.replace(
        checks, checks=(), source=compare_lib.SOURCE_ITEM
    )
  sqnr = options.sqnr
  if (
      checks.sqnr
      and hooks.min_sqnr_db is not None
      and sqnr.floor_source == sqnr_report_lib.FLOOR_SOURCE_DEFAULT
  ):
    # Nothing on the operator side set a floor: the item's floor applies.
    sqnr = dataclasses.replace(
        sqnr,
        report=True,
        enforce=True,
        min_db=hooks.min_sqnr_db,
        floor_source=sqnr_report_lib.FLOOR_SOURCE_ITEM,
    )
  elif checks.sqnr and not sqnr.enforce:
    # A floor that a flag set for a report only stays the flag's floor.
    floor_source = sqnr.floor_source
    if floor_source == sqnr_report_lib.FLOOR_SOURCE_DEFAULT:
      floor_source = (
          sqnr_report_lib.FLOOR_SOURCE_FLAG
          if checks.source == compare_lib.SOURCE_FLAG
          else sqnr_report_lib.FLOOR_SOURCE_ITEM
      )
    sqnr = dataclasses.replace(
        sqnr, report=True, enforce=True, floor_source=floor_source
    )
  return dataclasses.replace(options, sqnr=sqnr, output_checks=checks)


def _start_task_run(
    item: xloop_item_pb2.XLoopItem,
    config_name: str,
    output_dir: str,
    options: TaskOptions,
    lease_env: _Mapping[str, str | None] | None,
    session: Any,
) -> _TaskRun:
  """Checks a task, picks its samples and seeds, and resets its directories.

  Args:
    item: The item.
    config_name: Input-generation config to run. Empty picks the first.
    output_dir: The task directory.
    options: How to run it.
    lease_env: The chip lease's variables.
    session: The `multihost_lib.MultihostSession`, or None.

  Returns:
    The state of the task before its first child runs.

  Raises:
    WorkerError: If the item cannot be executed.
  """
  check_output_dir(output_dir)
  os.makedirs(output_dir, exist_ok=True)
  config_name, config = select_config(item, config_name)
  roles = _selected_roles(item, options.roles)
  options = _with_output_checks(config, options)
  output_checks = options.output_checks or compare_lib.OutputChecks()
  item_env = _item_env(item, config_name, options.tpu_topology, lease_env)
  if item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    # The children read and write compiled programs under this root, and the
    # task removes its directories there: stop before either happens.
    root_problem = _tier2_root_problem()
    if root_problem:
      raise WorkerError(
          f"the torch_tpu compile cache root is unsafe: {root_problem}"
      )
  blocks = harness_utils.sample_blocks(
      options.num_executions, options.num_blocks if len(roles) > 1 else 1
  )
  nonce = secrets.token_hex(8)
  fingerprint_seed = secrets.randbits(31)
  digest_seed = secrets.randbits(63)
  input_secret = options.input_secret or secrets.token_hex(16)
  checked = _pick_checked_samples(
      options.num_executions, len(blocks), options.timing_mode
  )
  if options.host_inputs:
    prep_item = (
        item if options.host_prep_item is None else options.host_prep_item
    )
    if (
        prep_item.kernel_type == xloop_item_pb2.KernelType.TORCH
        or session
        or _torch_rank_count(item, config_name) > 1
    ):
      raise WorkerError(
          f"{_USER_ERROR_PREFIX} host-made inputs need a JAX item (or a JAX"
          " host_prep_item) and one rank on one host"
      )
    if item.HasField("oracle_code") and (
        not prep_item.HasField("oracle_code")
        or prep_item.oracle_code != item.oracle_code
    ):
      # The prep child runs the prep item's oracle, so the item's own
      # oracle_code would be ignored.
      raise WorkerError(
          f"{_USER_ERROR_PREFIX} the host_prep_item makes the float64 oracle,"
          " so the item must not set an oracle_code of its own: set it on the"
          " host_prep_item instead"
      )
    # The goldens and the oracle cover every sample.
    checked = list(range(options.num_executions))
  elif options.float64_oracle:
    if (
        item.kernel_type != xloop_item_pb2.KernelType.TORCH
        or session
        or _torch_rank_count(item, config_name) > 1
    ):
      # One CPU process runs the oracle, which a sharded model cannot use.
      raise WorkerError(
          f"{_USER_ERROR_PREFIX} the CPU float64 oracle needs a PyTorch item"
          " with one rank on one host"
      )
    # The oracle covers every sample.
    checked = list(range(options.num_executions))
  elif options.device_oracle:
    # The device oracle covers every sample, on every host.
    checked = list(range(options.num_executions))
  elif options.sqnr.enforce or output_checks.keeps_every_sample:
    # The enforced SQNR and ULP checks measure every sample, as the allclose
    # check does in module mode.
    checked = list(range(options.num_executions))
  task_key = _task_key(
      item,
      config_name,
      options.timing_mode,
      _task_label(output_dir, config_name),
  )
  if session is not None:
    # Every host runs the same children, with the same names, samples and
    # input digest. The hosts also use process 0's SQNR settings and output
    # checks, which the environment of each host can change, so that every
    # host checks its outputs as process 0 reports.
    (
        nonce,
        fingerprint_seed,
        checked,
        digest_seed,
        sqnr_fields,
        check_fields,
        input_secret,
    ) = session.agree(
        f"{task_key}/random",
        [
            nonce,
            fingerprint_seed,
            checked,
            digest_seed,
            dataclasses.asdict(options.sqnr),
            output_checks.to_json(),
            input_secret,
        ],
        timeout_sec=options.worker_timeout_sec,
    )
    options = dataclasses.replace(
        options,
        sqnr=sqnr_report_lib.SqnrOptions(**sqnr_fields),
        output_checks=compare_lib.OutputChecks.from_json(check_fields),
    )
  # Goldens and a host-prep item's record pin the inputs of the public seed.
  public_inputs = (
      options.public_inputs
      or bool(options.golden_path)
      or options.host_prep_item is not None
  )
  # Every child gets the derived seed in its secrets file, never on its
  # command line. The results keep the public seed.
  public_seed = options.seed
  if not public_inputs:
    options = dataclasses.replace(
        options,
        seed=_input_seed(options.seed, input_secret, task_key),
    )
  cache_key = secrets.token_hex(8)
  torch_ranks = _torch_rank_count(item, config_name)
  # The children never read the baseline: the parent compares with the
  # goldens. So a child does not get the path of the baseline record, which
  # names the goldens, the reference outputs of the public inputs.
  child_item = xloop_item_pb2.XLoopItem()
  child_item.CopyFrom(item)
  child_item.ClearField("baseline_uri")
  child_item.ClearField("baseline_sha256")
  item_bytes = xloop_item_pb2.XLoopItems(items=[child_item]).SerializeToString()
  item_sha256 = hashlib.sha256(item_bytes).hexdigest()
  children_dir = os.path.join(output_dir, _CHILDREN_DIR)
  _reset_dir(children_dir)
  _reset_dir(os.path.join(output_dir, _CACHE_DIR))
  _remove_role_caches(output_dir, roles, cache_key, torch_ranks)
  role_manifests = {
      role: _tree_manifest(options.role_paths.get(role, "")) for role in roles
  }
  runs = {role: _new_role_run(options.num_executions) for role in roles}
  task_start = time.monotonic()
  results: dict[str, Any] = {"timing_integrity_failures": {}}
  if not public_inputs:
    # Lets a later run that is given the secret show that it made the same
    # inputs, without writing the seed itself.
    results["input_secret_sha256"] = hashlib.sha256(
        input_secret.encode("ascii")
    ).hexdigest()
  return _TaskRun(
      item=item,
      config_name=config_name,
      output_dir=output_dir,
      options=options,
      lease_env=lease_env,
      session=session,
      roles=roles,
      item_env=item_env,
      blocks=blocks,
      nonce=nonce,
      fingerprint_seed=fingerprint_seed,
      digest_seed=digest_seed,
      public_seed=public_seed,
      checked=checked,
      task_key=task_key,
      cache_key=cache_key,
      torch_ranks=torch_ranks,
      item_bytes=item_bytes,
      item_sha256=item_sha256,
      children_dir=children_dir,
      role_manifests=role_manifests,
      task_start=task_start,
      deadline=task_start + options.worker_timeout_sec,
      mode_role=_timing_mode_role(roles),
      check_caches=not options.in_process,
      runs=runs,
      results=results,
  )


def _input_seed(seed: int, input_secret: str, task_key: str) -> int:
  """Returns the input-generation seed derived from a public seed and a secret.

  The children get it in their secrets file, and no file of the task holds
  it. A role's code does not know the secret, so it cannot make the timed
  inputs of the task from the public seed and the item's input code before
  its timed calls. The task key is part of the derivation. It names the item,
  the config and the task directory (`_task_key`), so each task and each
  adaptive round of a run gets its own seed, also for items without a name or
  an ID. Thus the outputs that one task or round leaves in its directory do
  not give the outputs of another. Every host of a multi-host run derives the
  same seed, because the secret is agreed and the task key is the same on
  every host.

  Args:
    seed: The public seed (`TaskOptions.seed`).
    input_secret: The run's secret (`TaskOptions.input_secret`).
    task_key: The task's `_task_key`.

  Returns:
    A seed in [0, 2**31), which every framework's seed accepts.
  """
  digest = hashlib.sha256(
      f"{seed}\0{input_secret}\0{task_key}".encode("utf-8")
  ).digest()
  return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _prepare_task_inputs(run: _TaskRun) -> None:
  """Fills the input compile cache and makes the host inputs, when asked.

  The host child writes the oracle outputs next to the host inputs. The
  parent reads them and removes the file before any role runs, so that no
  role can read the expected outputs or replace them. It also keeps the
  digest of the host inputs, which every role reads, to check them after each
  block. The CPU oracle of a PyTorch item runs after the last block instead
  (`_run_torch_oracle`).

  Args:
    run: The task. Sets `input_cache`, `input_manifest`, `host_inputs_path`,
      `host_inputs_sha256`, `oracle_path` and `oracle`, and adds the input keys
      to `results`.

  Raises:
    WorkerError: If the reference package path or the host-made inputs
      changed before any role ran.
  """
  if not run.options.in_process:
    # Before the task's first child: a process that a child of an earlier
    # task left behind could change the inputs or the oracle that the host
    # child makes before any role runs.
    _adopt_orphans()
    _kill_leftover_processes()
    # No child may open this process's descriptors or read its memory.
    make_undumpable()
  if _warms_input_cache(run.item, run.options, run.session):
    run.input_cache = _warm_input_cache(
        run.output_dir,
        run.children_dir,
        run.item_bytes,
        run.item_sha256,
        run.config_name,
        run.options,
        run.nonce,
        run.digest_seed,
        run.child_env,
        run.run_child_now,
        run.results,
    )
    if run.input_cache:
      # Checked before each copy: a role's child may write into it.
      run.input_manifest = _tree_manifest(run.input_cache)
  if run.options.host_inputs:
    prep_bytes, prep_sha256 = run.item_bytes, run.item_sha256
    if run.options.host_prep_item is not None:
      prep_bytes = xloop_item_pb2.XLoopItems(
          items=[run.options.host_prep_item]
      ).SerializeToString()
      prep_sha256 = hashlib.sha256(prep_bytes).hexdigest()
    role_path = (
        # The prep item is another item: the task's reference package is not
        # its own, and could shadow its modules.
        ""
        if run.options.host_prep_item is not None
        else _oracle_role_path(run)
    )
    if role_path is None:
      # No role ran yet, so the change came from outside the task's roles.
      raise WorkerError(
          "host inputs: the reference package path changed before any role ran"
      )
    host_header = _prepare_host_inputs(
        run.children_dir,
        prep_bytes,
        prep_sha256,
        run.config_name,
        run.options,
        run.nonce,
        run.checked,
        run.child_env,
        run.run_child_now,
        role_path=role_path,
    )
    run.host_inputs_path = host_header["host_inputs_path"]
    run.host_inputs_sha256 = _host_inputs_sha256(run.host_inputs_path)
    if run.host_inputs_sha256 != host_header.get("host_inputs_sha256"):
      # No role ran yet, so the change came from outside the task's roles.
      raise WorkerError(
          "host inputs: the host-made inputs changed after the host-inputs"
          " child wrote them, before any role ran"
      )
    run.oracle_path = str(host_header.get("oracle_path") or "")
    run.oracle = _verified_oracle(
        run.results,
        run.roles,
        run.oracle_path,
        str(host_header.get("oracle_sha256") or ""),
        roles_ran=False,
    )
    run.results["host_input_digest"] = host_header["host_input_digest"]
    if host_header.get("oracle_note"):
      run.results["oracle_note"] = host_header["oracle_note"]
    if not run.options.in_process:
      run.host_inputs_fds = _seal_host_inputs(
          run.host_inputs_path, run.host_inputs_sha256
      )
    if run.host_inputs_fds:
      # The files are gone: the children get the sealed copies, which no
      # block can change, so there is no file to check after a block.
      run.host_inputs_path = ""
      run.host_inputs_sha256 = ""


def _close_host_input_fds(run: _TaskRun) -> None:
  """Closes the task's sealed host-made inputs, if it has them."""
  for fd in run.host_inputs_fds:
    with contextlib.suppress(OSError):
      os.close(fd)
  run.host_inputs_fds = ()


def _run_torch_oracle(run: _TaskRun) -> None:
  """Runs the CPU float64 oracle of a PyTorch item, after every role block.

  No role runs after the last block, so no candidate can read the oracle
  outputs before its timed calls or replace them. The parent still checks the
  file against the SHA-256 that the oracle child reports over its pipe, since
  a process that a role left behind could write it.

  Args:
    run: The task, after its last block. Sets `oracle_path` and `oracle`.
  """
  role_path = _oracle_role_path(run)
  if role_path is None:
    run.results["oracle_note"] = _CHANGED_REFERENCE_NOTE
    _blame_reference_change(run)
    return
  header = _prepare_torch_oracle(
      children_dir=run.children_dir,
      item_bytes=run.item_bytes,
      item_sha256=run.item_sha256,
      config_name=run.config_name,
      options=run.options,
      nonce=run.nonce,
      checked=run.checked,
      child_env=run.child_env,
      run_child_now=run.run_child_now,
      role_path=role_path,
  )
  run.oracle_path = str(header.get("oracle_path") or "")
  run.oracle = _verified_oracle(
      run.results,
      run.roles,
      run.oracle_path,
      str(header.get("oracle_sha256") or ""),
  )
  if header.get("oracle_note"):
    run.results["oracle_note"] = header["oracle_note"]


# Why an oracle child did not run: see `_oracle_role_path`.
_CHANGED_REFERENCE_NOTE = (
    "oracle not measured: the reference package path changed after the"
    " task started"
)


def _oracle_role_path(run: _TaskRun) -> str | None:
  """Returns the reference's package path for an oracle child.

  An oracle child builds the reference, so it gets the reference's package
  path (`TaskOptions.role_paths`), as the reference's role children do. A
  process that a role left behind could change that package after the
  reference's last block. So the path is given only if its tree is still the
  one recorded when the task started.

  Args:
    run: The task, after its last block.

  Returns:
    The path, or "" if the reference has none or did not run in the task.
    None if the package changed: then the oracle must not run.
  """
  role = input_utils.REFERENCE_ROLE
  path = run.options.role_paths.get(role, "")
  if not path or role not in run.role_manifests:
    return ""
  if _tree_manifest(path) != run.role_manifests[role]:
    return None
  return path


def _blame_reference_change(run: _TaskRun) -> None:
  """Fails the candidate for a reference package that changed after its blocks.

  Only a change after the reference's last block is blamed, because the
  reference may change its own package during its blocks. Only the candidate
  runs untrusted code, as in `_verified_oracle`, so it is blamed. Without a
  candidate, the first role is.

  Args:
    run: The task, after its last block. Receives the failure.
  """
  path = run.options.role_paths.get(input_utils.REFERENCE_ROLE, "")
  if (
      not path
      or run.reference_block_manifest is None
      or _tree_manifest(path) == run.reference_block_manifest
  ):
    return
  role = (
      input_utils.CUSTOM_ROLE
      if input_utils.CUSTOM_ROLE in run.roles
      else run.roles[0]
  )
  _failures(run.results, role).append(
      "the reference package path changed after the reference's last block"
  )


def _check_host_files_after_block(run: _TaskRun, role: str, block: int) -> None:
  """Fails a block that changed the host inputs, and notes a planted oracle.

  The host inputs stay readable by every role, which loads them. A block that
  changes them would change the inputs of the blocks after it, so the task
  stops with an error that names the block's role. The oracle file was
  removed before the first block, so a file at its path came from a role.
  It also records the reference's package manifest after each reference
  block (`_check_role_before_block` and `_blame_reference_change`).

  Args:
    run: The task. A planted oracle file is added to its failures and removed.
    role: The role whose block just ran.
    block: The block index.

  Raises:
    WorkerError: If the host inputs changed during the block.
  """
  if (
      run.host_inputs_sha256
      and _host_inputs_sha256(run.host_inputs_path) != run.host_inputs_sha256
  ):
    raise WorkerError(
        f"{role} block {block}: the host-made inputs changed during the block"
    )
  failures = _failures(run.results, role)
  if run.oracle_path and os.path.lexists(run.oracle_path):
    message = "it wrote a file at the path of the float64 oracle outputs"
    if message not in failures:
      failures.append(message)
    # Only the block that planted the file is blamed: the next block, of
    # another role, must not find it.
    _remove_entry(run.oracle_path)
  reference_path = run.options.role_paths.get(input_utils.REFERENCE_ROLE, "")
  if role == input_utils.REFERENCE_ROLE and reference_path:
    run.reference_block_manifest = _tree_manifest(reference_path)


def _wants_oracle(options: TaskOptions) -> bool:
  """Returns whether a task measures its roles against an oracle."""
  return options.host_inputs or options.float64_oracle or options.device_oracle


def _reference_output_dtypes(run: _TaskRun) -> list[str]:
  """Returns the dtype names of the reference's output leaves, or [].

  They come from `leaf_meta` in the header of the reference's role child,
  the same metadata that the parent checks the other roles' outputs against.

  Args:
    run: The task.

  Returns:
    The dtype names, in leaf order.
  """
  header = run.headers.get(input_utils.REFERENCE_ROLE) or {}
  return [
      str(meta[0])
      for meta in header.get("leaf_meta") or []
      if isinstance(meta, (list, tuple)) and meta
  ]


def _finish_task_oracle(run: _TaskRun) -> None:
  """Picks the oracle mode of a task and runs its oracle child, if needed.

  Runs after the last role block, so that an unset mode can follow the dtypes
  of the reference's outputs (`baseline_lib.resolve_oracle_device`), and so
  that no role runs while an oracle file exists. A PyTorch CPU oracle runs
  here (`_run_torch_oracle`). A JAX CPU oracle is the host-inputs child's
  float64 run, which the parent read before the first block. The device
  oracle runs in a child on the task's chips, on the inputs that the roles
  used. Its file gets the same check as the CPU oracle's: the parent verifies
  the SHA-256 that the child reports, keeps the outputs in memory and removes
  the file. On several hosts, every host runs the device child, and the hosts
  keep the oracle only when every host has one, so that all hosts reach the
  same verdict. A device oracle that runs out of device memory falls back once
  to the CPU float64 oracle when the task allows it
  (`_cpu_oracle_fallback_refusal`).

  Args:
    run: The task. Sets `oracle_path` and `oracle`, and adds `oracle_device` and
      any `oracle_note` to its results. After a fallback, `oracle_device` is the
      CPU mode, `oracle_device_fallback` holds the device oracle's error, and
      each role's timing notes say that the fallback happened.

  Raises:
    WorkerTimeoutError: If the task runs out of time in the device oracle
      child or in the agreement of the hosts.
  """
  options = run.options
  if not _wants_oracle(options):
    return
  if not options.in_process:
    # A process that a role left behind could change the oracle child's files
    # or hold its device.
    _kill_leftover_processes()
  device = baseline_lib.resolve_oracle_device(
      options.oracle_device, _reference_output_dtypes(run)
  )
  is_torch = run.item.kernel_type == xloop_item_pb2.KernelType.TORCH
  can_run_on_device = options.device_oracle or (
      is_torch and options.float64_oracle
  )
  if (
      device == xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
      and not can_run_on_device
  ):
    # A baseline, host-prep or host-inputs-only task keeps the CPU oracle.
    device = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
  run.results["oracle_device"] = xloop_item_pb2.OracleDevice.Name(device)
  if device != xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST:
    if is_torch and options.float64_oracle:
      _run_torch_oracle(run)
    elif not run.oracle and not run.results.get("oracle_note"):
      run.results["oracle_note"] = (
          "oracle not measured: the CPU oracle of a JAX item needs host-made"
          " inputs"
      )
    return
  # A JAX task with host-made inputs already holds the host child's float64
  # oracle: the fallback if the device oracle runs out of memory.
  host_oracle = run.oracle
  run.results.pop("oracle_note", None)
  try:
    multihost_env = None
    if run.session is not None and run.torch_ranks <= 1:
      # A new coordinator port, agreed with every host as for a role block.
      # Every host agrees on it before any host can skip the child below, so
      # that the hosts that run it do not wait for this one.
      multihost_env = run.session.child_env(
          run.task_key,
          ORACLE_CHILD,
          0,
          timeout_sec=_remaining_sec(run.deadline),
      )
    role_path = _oracle_role_path(run)
    if role_path is None:
      _blame_reference_change(run)
      raise WorkerError(
          "the reference package path changed after the task started"
      )
    header = _run_device_oracle_child(
        children_dir=run.children_dir,
        item_bytes=run.item_bytes,
        item_sha256=run.item_sha256,
        config_name=run.config_name,
        options=options,
        nonce=run.nonce,
        checked=run.checked,
        child_env=run.child_env,
        run_child_now=run.run_child_now,
        host_inputs_path=run.host_inputs_path,
        host_inputs_fds=tuple(run.host_inputs_fds),
        role_path=role_path,
        digest_seed=run.digest_seed,
        multihost_env=multihost_env,
    )
  except WorkerTimeoutError:
    # The task fails. No time is left for the agreement of the hosts, and
    # every other host stops at the same deadline.
    run.oracle = {}
    raise
  # A failed oracle child must still reach the agreement of the hosts below.
  except WorkerError as e:
    header = {
        "oracle_note": f"oracle not measured: {e}",
        "oracle_out_of_memory": _names_out_of_memory(str(e)),
    }
  except Exception:
    # The other hosts learn that this host has no oracle, then the error goes
    # on. A failed agreement does not hide the first error.
    run.oracle = {}
    with contextlib.suppress(Exception):
      _agree_on_device_oracle(run)
    raise
  if header.get("oracle_out_of_memory"):
    refusal = _cpu_oracle_fallback_refusal(run, host_oracle)
    if refusal is None:
      _fall_back_to_cpu_oracle(
          run, host_oracle, str(header.get("oracle_note") or "")
      )
      return
    header = dict(header)
    header["oracle_note"] = (
        f"{header.get('oracle_note')} (no fallback to ORACLE_DEVICE_CPU_F64:"
        f" {refusal})"
    )
  run.oracle_path = str(header.get("oracle_path") or "")
  run.oracle = _verified_oracle(
      run.results,
      run.roles,
      run.oracle_path,
      str(header.get("oracle_sha256") or ""),
  )
  if header.get("oracle_note"):
    run.results["oracle_note"] = header["oracle_note"]
  recorded = run.results.get("host_input_digest")
  if run.oracle and recorded and header.get("host_input_digest") != recorded:
    # The audit check after each block should have caught this first.
    run.oracle = {}
    run.results["oracle_note"] = (
        "oracle not measured: the host-made inputs changed after the host"
        " child made them"
    )
    # Only a candidate's code can have changed them, as in
    # `_verified_oracle`.
    role = (
        input_utils.CUSTOM_ROLE
        if input_utils.CUSTOM_ROLE in run.roles
        else run.roles[0]
    )
    _failures(run.results, role).append(
        "the host-made inputs changed during the task"
    )
  if run.oracle and _oracle_inputs_differ(run, header):
    # The item's input code makes other bits in the oracle child: no role is
    # at fault, but its outputs cannot be measured against this oracle.
    run.oracle = {}
    run.results["oracle_note"] = (
        "oracle not measured: the oracle's inputs differ from the roles' inputs"
    )
  _agree_on_device_oracle(run)


# The timing note of each role after a device oracle ran out of memory.
_ORACLE_FALLBACK_NOTE = (
    "oracle: the ORACLE_DEVICE_F32_HIGHEST oracle ran out of memory, so the"
    " ORACLE_DEVICE_CPU_F64 oracle ran in its place"
)


def _cpu_oracle_fallback_refusal(
    run: _TaskRun, host_oracle: _Mapping[int, _Sequence[np.ndarray]]
) -> str | None:
  """Returns why a task cannot fall back to the CPU float64 oracle, or None.

  The CPU oracle runs on one host only. For a PyTorch item, it runs in a CPU
  child of its own, with one rank. For a JAX item, it is the host child's
  float64 run, so the task must have host-made inputs and that oracle.

  Args:
    run: The task, after its device oracle child ran out of memory.
    host_oracle: The host child's float64 oracle, or {} without one.
  """
  if run.session is not None:
    return "the task runs on several hosts"
  if run.item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    if _torch_rank_count(run.item, run.config_name) > 1:
      return "the PyTorch oracle runs on several ranks"
    return None
  if not run.options.host_inputs:
    return "a JAX item has a CPU float64 oracle only with host-made inputs"
  if not host_oracle:
    return "the host-inputs child made no float64 oracle"
  return None


def _fall_back_to_cpu_oracle(
    run: _TaskRun,
    host_oracle: dict[int, list[np.ndarray]],
    device_note: str,
) -> None:
  """Uses the CPU float64 oracle after the device oracle ran out of memory.

  A PyTorch item runs its CPU oracle child once (`_run_torch_oracle`). If
  that child fails too, its `oracle_note` says why, and no other mode runs. A
  JAX item keeps the host child's float64 oracle.

  Args:
    run: The task. Sets `oracle` and the results that `_finish_task_oracle`
      lists for a fallback.
    host_oracle: The host child's float64 oracle of a JAX item.
    device_note: Why the device oracle failed.
  """
  run.results["oracle_device"] = xloop_item_pb2.OracleDevice.Name(
      xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
  )
  run.results["oracle_device_fallback"] = device_note
  for role in run.roles:
    run.results.setdefault(f"{role}_timing_notes", []).append(
        _ORACLE_FALLBACK_NOTE
    )
  if run.item.kernel_type == xloop_item_pb2.KernelType.TORCH:
    _run_torch_oracle(run)
  else:
    run.oracle = host_oracle


def _oracle_inputs_differ(run: _TaskRun, header: _Mapping[str, Any]) -> bool:
  """Returns whether the device oracle's inputs differ from the roles' inputs.

  Compares the keyed input digests that the oracle child reports with each
  role's digest of the same sample. A sample without a role digest is not
  compared.

  Args:
    run: The task, after its device oracle child.
    header: The oracle child's header.

  Returns:
    Whether any compared digest differs.
  """
  digests = header.get("oracle_input_sha256") or {}
  for role in run.roles:
    role_run = run.runs.get(role)
    if role_run is None:
      continue
    for position, digest in digests.items():
      index = int(position)
      if index < len(role_run.input_sha256):
        recorded = role_run.input_sha256[index]
        if recorded and recorded != digest:
          return True
  return False


def _agree_on_device_oracle(run: _TaskRun) -> None:
  """Drops the device oracle on every host when any host lacks it.

  Each host runs the device oracle child on its own chips. The hosts keep the
  oracle only when every rank of the session has one, so that all hosts reach
  the same verdict. A one-host task has no session and keeps its oracle.

  Args:
    run: The task, after its device oracle child. Clears `oracle` and adds an
      `oracle_note` that names the ranks without an oracle.
  """
  if run.session is None:
    return
  have_oracle = run.session.allgather(
      f"{run.task_key}/device_oracle",
      bool(run.oracle),
      timeout_sec=_remaining_sec(run.deadline),
  )
  missing = [rank for rank, ok in enumerate(have_oracle) if not ok]
  if missing:
    run.oracle = {}
    run.results.setdefault(
        "oracle_note",
        "oracle not measured: the device oracle failed on rank"
        f" {', '.join(str(rank) for rank in missing)}",
    )


def _check_role_before_block(
    run: _TaskRun, role: str, cache_dirs: _Sequence[str], role_path: str
) -> None:
  """Checks the caches and package of a role before one of its blocks.

  Before the role's first block, it also removes planted cache entries and
  copies the input compile cache into the role's cache. A change to the
  reference's package after the reference's last block
  (`reference_block_manifest`) came from another role, so the candidate is
  blamed for it, as in `_blame_reference_change`. A change that the reference
  made in its own block stays the reference's failure.

  Args:
    run: The task. Failures are added to its results.
    role: The role.
    cache_dirs: The compile cache dirs of the role.
    role_path: The package path of the role, or "".
  """
  if (
      run.check_caches
      and role in run.cache_manifests
      and run.cache_manifests[role] != [_tree_manifest(d) for d in cache_dirs]
  ):
    _failures(run.results, role).append(
        "the compile cache changed between its blocks"
    )
  manifest = _tree_manifest(role_path)
  if manifest != run.role_manifests[role]:
    blamed = role
    message = "the role package path changed"
    if (
        role == input_utils.REFERENCE_ROLE
        and run.reference_block_manifest is not None
        and manifest != run.reference_block_manifest
    ):
      # The change came after the reference's last block, from another role:
      # the candidate, or the first role when there is no candidate.
      blamed = (
          input_utils.CUSTOM_ROLE
          if input_utils.CUSTOM_ROLE in run.roles
          else run.roles[0]
      )
      message = "the reference package changed after the reference's block"
    _failures(run.results, blamed).append(message)
  if run.check_caches and role not in run.started:
    # Before the role's first child: its manifest is taken after it.
    planted = _planted_cache_entries(cache_dirs)
    if planted:
      _failures(run.results, role).append(
          "the compile cache had entries before its first block:"
          f" {', '.join(planted)}"
      )
      for path in planted:
        _remove_entry(path)
    if run.input_cache and not run.input_cache_changed:
      if _tree_manifest(run.input_cache) == run.input_manifest:
        _copy_input_cache(run.input_cache, cache_dirs[0])
      else:
        # The check after the last block saw no change, or no block ran
        # yet, so the change came while no child of a role was running.
        # It is recorded against the role about to start.
        run.input_cache_changed = True
        _failures(run.results, role).append(
            "the input compile cache changed after it was filled"
        )


def _block_spec(
    run: _TaskRun, role: str, block: int, child_dir: str, role_path: str
) -> ChildSpec:
  """Returns the child spec of one block of one role.

  Args:
    run: The task. Reads whether the role has started.
    role: The role.
    block: The block index.
    child_dir: The directory of the block's child.
    role_path: The package path of the role, or "".
  """
  spec = ChildSpec(
      role=role,
      block=block,
      positions=tuple(run.blocks[block]),
      rewarm_samples=_REWARMUP_SAMPLES if role in run.started else 0,
      item_path=os.path.join(child_dir, "item.pb"),
      item_sha256=run.item_sha256,
      config_name=run.config_name,
      trace_dir=harness_utils.block_trace_dir(run.output_dir, role, block),
      work_dir=os.path.join(child_dir, "work"),
      nonce=run.nonce,
      fingerprint_seed=run.fingerprint_seed,
      keep_output_positions=tuple(
          p for p in run.checked if p in run.blocks[block]
      ),
      num_warmups=run.options.num_warmups,
      num_executions=run.options.num_executions,
      seed=run.options.seed,
      timing_mode=run.options.timing_mode,
      role_path=role_path,
      digest_seed=run.digest_seed,
      warmup_runs=(
          run.options.later_block_warmups() if role in run.started else -1
      ),
      host_inputs_path=run.host_inputs_path,
      host_inputs_fds=tuple(run.host_inputs_fds),
  )
  return dataclasses.replace(
      spec,
      result_limit_bytes=_result_limit(
          role,
          len(spec.keep_output_positions),
          run.reference_bytes_per_sample,
      ),
  )


def _run_block_children(
    run: _TaskRun, spec: ChildSpec, child_dir: str
) -> tuple[
    dict[str, Any],
    list[np.ndarray],
    list[str],
    list[tuple[dict[str, Any], list[np.ndarray]]],
]:
  """Runs the child of one block, or one child per rank of a PyTorch mesh.

  Args:
    run: The task.
    spec: The block's child spec.
    child_dir: The directory of the block's child.

  Returns:
    The header and output arrays of the block, the trace paths of the ranks,
    and the header and arrays of each rank. The last two are empty when one
    child runs. In a multi-host run, a child that fails with a `WorkerError`
    other than a timeout gives a failure header and no arrays.

  Raises:
    WorkerError: If a PyTorch mesh item is run in process, or a child fails
      in a run on one host.
    WorkerTimeoutError: If the task ran out of time.
  """
  role, block = spec.role, spec.block
  options = run.options
  _reset_dir(child_dir)
  _reset_dir(spec.work_dir)
  _reset_dir(spec.trace_dir)
  tmp_dir = os.path.join(child_dir, "tmp")
  _reset_dir(tmp_dir)
  _safe_write(spec.item_path, run.item_bytes)
  env = run.child_env(
      {}
      if options.in_process
      else _role_cache_env(run.output_dir, role, run.cache_key),
      tmp_dir,
  )
  if run.session is not None and run.torch_ranks <= 1:
    # A new coordinator port per JAX child, agreed with every host.
    env.update(run.session.child_env(run.task_key, role, block))
  if run.torch_ranks <= 1:
    env.update(_child_dump_env(options, env, role, block))
  rank_traces: list[str] = []
  rank_results: list[tuple[dict[str, Any], list[np.ndarray]]] = []
  try:
    if run.torch_ranks > 1:
      if options.in_process:
        raise WorkerError(
            "USER_ERROR: a PyTorch item with a mesh of"
            f" {run.torch_ranks} devices runs one process per device; it"
            " cannot run --in_process"
        )
      header, arrays, rank_traces, rank_results = _run_torch_ranks(
          spec,
          env,
          run.torch_ranks,
          run.deadline,
          options.verbose,
          session=run.session,
          task_key=run.task_key,
          dump_env=_rank_dump_env(options, role, block),
      )
    else:
      header, arrays, child_sec = run.run_child_now(spec, env)
      header.setdefault("phase_sec", {})["child_wall"] = child_sec
  except WorkerTimeoutError:
    raise
  except WorkerError as e:
    if run.session is None:
      raise
    # For example a child that died with no result. Every host must still
    # reach the block's status agreement in `_record_block`: a host that
    # skips it waits at another rendezvous, and the others wait for it there
    # until their timeouts.
    return _child_error_header(e, role, block), [], [], []
  return header, arrays, rank_traces, rank_results


def _child_error_header(
    error: WorkerError, role: str, block: int
) -> dict[str, Any]:
  """Returns the failure header of a block whose child raised.

  Args:
    error: The error, whose first line is the message and whose other lines are
      the detail, for example the child's log tail.
    role: The role of the block.
    block: The block index.

  Returns:
    A child header with `status`, `error_message` and `traceback`. The
    message drops the `<role> block <block>: ` prefix of `_finish_child`,
    which `_record_block` adds again.
  """
  message, _, detail = str(error).partition("\n")
  return {
      "status": "EXECUTE_ERROR",
      "error_message": message.removeprefix(f"{role} block {block}: "),
      "traceback": detail,
  }


def _record_block(
    run: _TaskRun,
    spec: ChildSpec,
    cache_dirs: _Sequence[str],
    header: dict[str, Any],
    arrays: list[np.ndarray],
    rank_traces: list[str],
    rank_results: list[tuple[dict[str, Any], list[np.ndarray]]],
) -> None:
  """Checks the result of one block and adds it to the task.

  Args:
    run: The task. Updates its runs, headers, digests and cache manifests.
    spec: The block's child spec.
    cache_dirs: The compile cache dirs of the role.
    header: The block's child header.
    arrays: The block's output arrays.
    rank_traces: The trace paths of the ranks, or empty.
    rank_results: The header and arrays of each rank, or empty.

  Raises:
    _SwitchToWindowMode: In automatic module mode, when a block of the mode
      role reports `skip_jit` or `whole_call_timing`.
    WorkerError: If the child failed.
  """
  role, block = spec.role, spec.block
  options = run.options
  if (
      run.input_cache
      and not run.input_cache_changed
      and _tree_manifest(run.input_cache) != run.input_manifest
  ):
    # Checked after each block, so the role that ran it gets the blame.
    run.input_cache_changed = True
    _failures(run.results, role).append(
        "the input compile cache changed after it was filled"
    )
  if role == input_utils.REFERENCE_ROLE and spec.keep_output_positions:
    run.reference_bytes_per_sample = max(
        run.reference_bytes_per_sample,
        sum(int(a.nbytes) for a in arrays) / len(spec.keep_output_positions),
    )
  if run.session is not None:
    header = _agree_child_status(
        run.session,
        run.task_key,
        role,
        block,
        header,
        _remaining_sec(run.deadline),
    )
  if header.get("status") != "EXECUTE_SUCCESS":
    message = header.get("error_message") or "the child failed"
    detail = header.get("traceback") or header.get("log_tail") or ""
    if message.startswith(_USER_ERROR_PREFIX):
      # Kept first, so that the result reads as a user error.
      raise WorkerError(f"{message} ({role} block {block})\n{detail}")
    raise WorkerError(f"{role} block {block}: {message}\n{detail}")
  reported = _timing_mode_attributes(header)
  run.mode_attributes[role] = (
      run.mode_attributes.get(role, frozenset()) | reported
  )
  if (
      role == run.mode_role
      and reported
      and options.timing_mode == "module"
      and not options.timing_mode_explicit
  ):
    raise _SwitchToWindowMode()
  run.headers.setdefault(role, header)
  role_run = run.runs[role]
  _add_block(role_run, spec, header, arrays)
  if rank_traces:
    role_run.rank_trace_paths.append(rank_traces)
    role_run.rank_trace_dirs.append(
        [_rank_spec(spec, rank).trace_dir for rank in range(len(rank_traces))]
    )
    _add_rank_blocks(role_run, spec, rank_results, options.num_executions)
    for path in rank_traces:
      if os.path.isfile(path):
        run.trace_digests[os.path.realpath(path)] = _file_sha256(path)
  trace = str(header.get("trace_path") or "")
  if trace and os.path.isfile(trace):
    run.trace_digests[os.path.realpath(trace)] = _file_sha256(trace)
  run.cache_manifests[role] = [_tree_manifest(d) for d in cache_dirs]


def _run_task_block(run: _TaskRun, role: str, block: int) -> None:
  """Runs one timed block of one role, checks it and records it.

  Args:
    run: The task.
    role: The role.
    block: The block index.

  Raises:
    _SwitchToWindowMode: See `_record_block`.
    WorkerTimeoutError: If the task ran out of time.
    WorkerError: If the block cannot be run or its child failed.
  """
  cache_dirs = _role_cache_dirs(
      run.output_dir, role, run.cache_key, run.torch_ranks
  )
  role_path = run.options.role_paths.get(role, "")
  _check_role_before_block(run, role, cache_dirs, role_path)
  child_dir = os.path.join(run.children_dir, f"{role}_b{block}")
  spec = _block_spec(run, role, block, child_dir, role_path)
  run.started.add(role)
  run.current_role = role
  block_start = time.monotonic()
  if run.setup_sec is None:
    run.setup_sec = block_start - run.task_start
  header, arrays, rank_traces, rank_results = _run_block_children(
      run, spec, child_dir
  )
  _record_block(
      run, spec, cache_dirs, header, arrays, rank_traces, rank_results
  )
  run.role_walls.setdefault(role, []).append(time.monotonic() - block_start)
  # After the wall time, which the timeout blame reads: the checks walk
  # files and are not part of the block.
  _check_host_files_after_block(run, role, block)
  run.current_role = ""


def _write_timeout_status(run: _TaskRun, error: WorkerTimeoutError) -> None:
  """Writes the TIMEOUT status, with what the parent needs for the blame."""
  _write_status(
      run.output_dir,
      {
          "status": "TIMEOUT",
          "error_message": str(error),
          "timeout": True,
          "timed_out_role": run.current_role,
          "role_wall_sec": run.role_walls,
          # Without a reference, no reference time shows that the host was
          # fast enough. The parent then reads the setup time instead.
          "roles": list(run.roles),
          "setup_sec": run.setup_sec,
          "multihost": run.session is not None,
          "num_blocks": len(run.blocks),
          "worker_timeout_sec": run.options.worker_timeout_sec,
      },
  )


def _gather_host_checks(
    run: _TaskRun,
    check_template: _Mapping[str, Any],
    atol: float,
    rtol: float,
) -> tuple[dict[str, Any], list[Any], dict[str, Any] | None]:
  """Merges the traces of every host and gathers what each host checked.

  Args:
    run: A multi-host task.
    check_template: The fields that every host checks its traces against.
    atol: The absolute tolerance.
    rtol: The relative tolerance.

  Returns:
    The merged multi-host timings by role, the checks of every host, and, on
    a host other than process 0, the results it wrote. Process 0 gets None
    and checks the run itself.
  """
  session = run.session
  # The agreed nonce makes the trace location new for every run, so that
  # traces of an earlier run under the same output URI are never read.
  multihost_timings = _merge_host_traces(
      session,
      f"{run.task_key}_{run.nonce}",
      run.runs,
      run.output_dir,
      _remaining_sec(run.deadline),
      cores_per_device={
          role: _header_cores_per_device(run.headers.get(role, {}))
          for role in run.runs
      },
  )
  # Every host checks its own traces, inputs and outputs. Process 0 merges
  # what the others found, and checks its own in `_check_task`.
  own_checks: dict[str, Any] = {}
  if not session.cluster.is_coordinator:
    own_checks = _peer_summary(
        _peer_check_results(
            run.runs,
            run.trace_digests,
            check_template,
            atol,
            rtol,
            multihost=True,
            sqnr_options=run.options.sqnr,
            output_checks=run.options.output_checks,
        ),
        run.roles,
    )
  host_checks = session.allgather(
      f"{run.task_key}_{run.nonce}/checks",
      own_checks,
      _remaining_sec(run.deadline),
  )
  if session.cluster.is_coordinator:
    return multihost_timings, host_checks, None
  # Process 0 alone checks the run and writes its results.
  local = {
      RESULTS_ON_PROCESS_0_KEY: True,
      "multihost": session.cluster.to_dict(),
  }
  _write_json(os.path.join(run.output_dir, RESULTS_FILENAME), local)
  _write_status(
      run.output_dir, {"status": "EXECUTE_SUCCESS", "error_message": ""}
  )
  return multihost_timings, host_checks, local


def _add_role_results(run: _TaskRun, atol: float, rtol: float) -> None:
  """Adds the per-role results and the task fields to the results.

  Args:
    run: The task, after its last block.
    atol: The absolute tolerance.
    rtol: The relative tolerance.
  """
  options = run.options
  results = run.results
  for role, role_run in run.runs.items():
    results.update(
        _role_results(role, role_run, multihost=run.session is not None)
    )
    results[f"{role}_timing_mode"] = options.timing_mode
    # Read by the trace reader, which groups the device planes of a megacore
    # chip into one device.
    results[f"{role}_cores_per_device"] = _header_cores_per_device(
        run.headers[role]
    )
  # The environment of the reference, or of the optimized role without one.
  reference_header = run.headers[_baseline_role(run.roles) or run.roles[0]]
  results.update(
      config_name=run.config_name,
      item_name=run.item.name,
      item_id=run.item.id,
      atol=atol,
      rtol=rtol,
      num_warmups=options.num_warmups,
      num_executions=options.num_executions,
      num_blocks=options.num_blocks,
      xparity_ulp=options.xparity_ulp,
      xparity_sqnr=options.sqnr.report,
      sqnr_enforce=options.sqnr.enforce,
      # Never the derived seed: a later task could read it from this file.
      seed=run.public_seed,
      nonce=run.nonce,
      environment=reference_header.get("environment") or {},
      block_warmups=options.later_block_warmups(),
      # Read by the trace reader: the one-TensorCore rule and named scopes.
      one_tensor_core=options.one_tensor_core,
      scope_measurements=list(options.scope_measurements),
  )
  if options.all_scopes_min_fraction is not None:
    results["all_scopes_min_fraction"] = options.all_scopes_min_fraction


def _annotate_timing(
    run: _TaskRun, multihost_timings: _Mapping[str, Any], note: str
) -> list[str]:
  """Reads the traces into the results and adds the timing notes.

  Args:
    run: The task, after `_add_role_results`.
    multihost_timings: The merged multi-host timings by role, or empty.
    note: A timing note to add to every role.

  Returns:
    The roles whose timing came from the trace, as
    `trace_timing_lib.annotate_results` returns them.
  """
  results = run.results
  roles = run.roles
  session = run.session
  # Checked before the reader opens any trace.
  _check_trace_files(results, run.runs, run.trace_digests)
  traced = trace_timing_lib.annotate_results(
      results, roles, expected_samples=run.options.num_executions
  )
  for role, timing in multihost_timings.items():
    _apply_multihost_timing(results, role, timing)
  for role, role_run in run.runs.items():
    if role_run.rank_trace_paths:
      if session is None:
        _merge_rank_traces(results, role, role_run)
      results[f"{role}_world_size"] = len(role_run.rank_trace_paths[0]) * (
          session.cluster.num_processes if session is not None else 1
      )
  if session is not None:
    results["multihost"] = session.cluster.to_dict()
  if note:
    for role in roles:
      results.setdefault(f"{role}_timing_notes", []).append(note)
  for role in roles:
    ignored = run.mode_attributes.get(
        role, frozenset()
    ) - run.mode_attributes.get(run.mode_role, frozenset())
    if role != run.mode_role and ignored:
      results.setdefault(f"{role}_timing_notes", []).append(
          f"{role} sets {', '.join(sorted(ignored))} and {run.mode_role} does"
          f" not; the timing mode stays {run.options.timing_mode}"
      )
  return traced


def _check_task(
    run: _TaskRun,
    traced: list[str],
    host_checks: _Sequence[Any],
    check_template: _Mapping[str, Any],
    atol: float,
    rtol: float,
) -> None:
  """Runs the integrity and correctness checks on the results.

  Invalidates the times of every role when a check fails.

  Args:
    run: The task, after `_annotate_timing`.
    traced: What `_annotate_timing` returned.
    host_checks: The checks of every host, or empty on one host.
    check_template: The fields that every host checks its traces against.
    atol: The absolute tolerance.
    rtol: The relative tolerance.
  """
  results = run.results
  roles = run.roles
  runs = run.runs
  options = run.options
  _check_inputs(results, runs)
  _check_env_changes(results, runs)
  _check_fingerprint_modules(results, runs)
  _check_sources(results, roles)
  _check_separators(results, roles)
  _check_wall_clock(results, roles)
  _check_engine_modules(results, roles)
  _check_correctness(
      results,
      runs,
      results["atol"],
      results["rtol"],
      options.xparity_ulp,
      options.sqnr,
      options.output_checks,
  )
  if _wants_oracle(options):
    # With a host_prep_item, the prep item's oracle made the outputs.
    oracle_item = (
        run.item if options.host_prep_item is None else options.host_prep_item
    )
    device = xloop_item_pb2.OracleDevice.Value(
        results.get("oracle_device", "ORACLE_DEVICE_CPU_F64")
    )
    _check_against_baseline(
        results,
        runs,
        run.output_dir,
        options.golden_path,
        run.oracle,
        results["atol"],
        results["rtol"],
        oracle_name=baseline_lib.oracle_label(
            oracle_item.HasField("oracle_code"), device
        ),
        oracle_device=device,
    )
  baseline_header = run.headers[_baseline_role(roles) or roles[0]]
  _check_module_timing(
      results,
      runs,
      str((baseline_header.get("environment") or {}).get("platform") or ""),
      traced,
  )
  _check_local_ranks(
      results,
      runs,
      run.trace_digests,
      check_template,
      atol,
      rtol,
      multihost=run.session is not None,
      sqnr_options=options.sqnr,
      output_checks=options.output_checks,
  )
  for host, checks in enumerate(host_checks[1:], start=1):
    _merge_peer_results(results, checks, f"host {host}", roles)
  failures = {
      role: reasons
      for role, reasons in results["timing_integrity_failures"].items()
      if reasons
  }
  results["timing_integrity_failures"] = failures
  if failures:
    _invalidate_times(results, roles)


def _run_task_once(
    item: xloop_item_pb2.XLoopItem,
    config_name: str,
    output_dir: str,
    options: TaskOptions,
    lease_env: _Mapping[str, str | None] | None,
    note: str = "",
    session: Any = None,
) -> dict[str, Any]:
  """Runs one task in the timing mode of `options`; see `run_task`.

  Args:
    item: The item.
    config_name: Input-generation config to run. Empty picks the first.
    output_dir: The task directory.
    options: How to run it.
    lease_env: The chip lease's variables.
    note: A timing note to add to every role.
    session: The `multihost_lib.MultihostSession`, or None.

  Returns:
    The results dictionary, as written to `results.json`.

  Raises:
    _SwitchToWindowMode: In automatic module mode, when a block of the
      reference reports `skip_jit` or `whole_call_timing`.
    WorkerTimeoutError: If the task ran out of time.
    WorkerError: If the item cannot be executed.
  """
  run = _start_task_run(
      item, config_name, output_dir, options, lease_env, session
  )
  try:
    _prepare_task_inputs(run)
    for role, block in harness_utils.block_order(run.roles, len(run.blocks)):
      _run_task_block(run, role, block)
    _finish_task_oracle(run)
  except WorkerTimeoutError as e:
    _write_timeout_status(run, e)
    raise
  finally:
    _close_host_input_fds(run)
    _remove_role_caches(output_dir, run.roles, run.cache_key, run.torch_ranks)

  for role_run in run.runs.values():
    _merge_rank_wall_times(role_run)
  atol, rtol = _tolerances(run.headers, run.roles)
  check_template: dict[str, Any] = {
      "nonce": run.nonce,
      "num_executions": options.num_executions,
      **{f"{role}_timing_mode": options.timing_mode for role in run.roles},
  }
  multihost_timings: dict[str, Any] = {}
  host_checks: list[Any] = []
  if session is not None:
    multihost_timings, host_checks, local = _gather_host_checks(
        run, check_template, atol, rtol
    )
    if local is not None:
      return local
  _add_role_results(run, atol, rtol)
  traced = _annotate_timing(run, multihost_timings, note)
  _check_task(run, traced, host_checks, check_template, atol, rtol)
  _write_json(os.path.join(output_dir, RESULTS_FILENAME), run.results)
  _write_status(output_dir, {"status": "EXECUTE_SUCCESS", "error_message": ""})
  return run.results


def run_task_reporting_failures(
    item_path: str,
    output_dir: str,
    config_name: str,
    options: TaskOptions,
) -> int:
  """Runs the task in an item file, recording any failure as a status file.

  A failure also writes a structured record (`failure_record`) next to the
  status file. A task directory that fails `check_output_dir` gets neither:
  nothing is written through a directory that another user may control. The
  failure is then only logged and in the exit code.

  Args:
    item_path: Path to a file holding exactly one item.
    output_dir: The task directory.
    config_name: Input-generation config to run.
    options: How to run it.

  Returns:
    A process exit code: 0 on success, 1 on failure, 2 on timeout.
  """
  try:
    check_output_dir(output_dir)
  except WorkerError as e:
    logger.error("refusing the task directory: %s", e)
    return 1
  task = os.path.basename(item_path)
  phase = "load"
  try:
    items = input_utils.load_input_items(item_path)
    if len(items) != 1:
      raise WorkerError(
          f"expected exactly one item in {item_path}, found {len(items)}"
      )
    task = items[0].name or items[0].id or task
    phase = "run"
    run_task(items[0], config_name, output_dir, options)
  except WorkerTimeoutError as e:
    logger.error("task timed out: %s", e)
    failure_record.write_task_failure(
        output_dir,
        task=_failure_task(task, config_name),
        phase="timeout",
        error=e,
    )
    return 2
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Every failure is written to the status file that the parent reads.
    _write_status(
        output_dir,
        {
            "status": "EXECUTE_ERROR",
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        },
    )
    failure_record.write_task_failure(
        output_dir, task=_failure_task(task, config_name), phase=phase, error=e
    )
    logger.error("task failed: %s", e)
    return 1
  return 0


def _failure_task(item_label: str, config_name: str) -> str:
  """Returns the task label of a failure record: `<item>/<config>`."""
  return f"{item_label}/{config_name}" if config_name else item_label
