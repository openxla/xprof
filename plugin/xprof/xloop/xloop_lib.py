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
"""Orchestration for the XLoop Engine.

The scheduling model is simple by design. One task is one `(item, config)`
pair. Tasks run concurrently up to the number of accelerators the chip broker
can lease. A task's timed blocks run in child processes, one at a time and
one per block of each role, all pinned to the task's lease (see
`xloop_worker_lib`). There is no work stealing: on a single TPU VM the
parallelism ceiling is the chip count, and anything more elaborate would add
failure modes without adding throughput.
"""

from __future__ import annotations

import collections.abc
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import importlib
import logging
import math
import os
import re
import secrets
import shlex
import statistics
import time
from typing import Any, TYPE_CHECKING

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import chip_broker
from xprof.xloop import failure_record
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import multihost_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop import xloop_worker_lib

if TYPE_CHECKING:
  # Only for annotations: the run does not need these modules.
  from xprof.xloop import dump_lib  # pylint: disable=g-import-not-at-top

_Sequence = collections.abc.Sequence
_MutableSequence = collections.abc.MutableSequence

logger = logging.getLogger(__name__)

# See `xloop_worker_lib.DEFAULT_BLOCK_WARMUPS`.
DEFAULT_BLOCK_WARMUPS = xloop_worker_lib.DEFAULT_BLOCK_WARMUPS
# How long a worker waits for a free chip by default, in seconds.
DEFAULT_LEASE_TIMEOUT_SEC = 1800.0
# Characters allowed in a directory-name component taken from the input file.
_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_MAX_PATH_COMPONENT_LEN = 128

# The error message of a task on a host other than process 0 of a multi-host
# run. The task ran, and process 0 reports its results.
RESULTS_ON_PROCESS_0_MESSAGE = (
    "multi-host run: process 0 reports the results of this task"
)

# Run-record statuses of a run and of its tasks, besides
# `failure_record.STATUS_FAILED`.
_STATUS_SUCCEEDED = "succeeded"
_STATUS_BUSY = "busy"

_INVALID_TIMING = xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID
_ULP_STATUS_OK = xloop_item_pb2.UlpReport.STATUS_OK


@dataclasses.dataclass
class XLoopConfig:
  """Configuration for one engine run.

  Attributes:
    output_dir: Root for per-item artifact directories and results.
    run_reference_code: Execute the reference implementation.
    run_custom_code: Execute the implementation under test.
    run_optimized_code: Execute the optimized implementation.
    num_executions: Timed iterations per implementation.
    num_warmups: Untimed iterations per implementation.
    num_blocks: Timed blocks per implementation when more than one runs. The
      blocks of the implementations alternate (A B B A for two blocks), so a
      drift of the device over time does not favor one of them.
    xparity_ulp: Also report how far each implementation's outputs are from the
      reference outputs, in ULPs. For information only: the correctness verdict
      does not change.
    xparity: Deprecated name of `xparity_ulp`, accepted when the config is made
      so that older callers work. False with `xparity_ulp` True is an error.
    sqnr: The SQNR report of each implementation's outputs: whether to measure
      it, its floor, and whether a failed report fails the sample.
    correctness_checks: The numeric checks that decide whether float outputs
      match (`compare_lib.resolve_checks`), or None to use each item's
      `CORRECTNESS`.
    max_ulp: The ULP limit of the ulp check, or None for the item's `MAX_ULP`,
      else xparity's contract of each dtype.
    sampled_check_elements: With the ulp check, measure a declared strided
      sample of at most this many elements of a role's outputs over all samples
      (`compare_lib.OutputChecks.sampled_check_elements`), or None to measure
      every element.
    seed: Input-generation seed, shared by all implementations.
    tpu_topology: Requested accelerator shape, e.g. `1x1`. Only the chip count
      is read here, as a cap on concurrent workers when `max_local_workers` is
      not set. It does not choose which chips are leased.
    max_local_workers: Cap on concurrent workers in this run. `None` means the
      number of chips the broker can lease. It does not choose which chips are
      leased: each task leases any free chip on the host, so several runs that
        share one host spread over all of its chips.
    first_config_only: Run only the first input-generation config of each item.
    detailed_summary: Include per-sample detail in the rendered summary.
    verbose: Propagate worker stdout and stderr to this process.
    use_chip_broker: Lease a chip per worker. Disable only when something else
      already owns device assignment.
    in_process: Run tasks in this process instead of spawning a child process
      per timed block. Removes isolation and the worker timeout, and forbids
      concurrency; intended for tests and for debugging a single kernel under a
      debugger. The chip is still leased, and pinned before the framework loads.
    lease_timeout_sec: How long a worker waits for a free chip. A task that gets
      no chip in this time is not run, and its result has the status `BUSY`.
    timing_mode: How a sample's device time is read from the trace: `module`
      (the benchmarked XLA module) or `window` (everything between the engine's
      separator ops). In module mode, an item with a `skip_jit` role is timed in
      window mode, unless `timing_mode_explicit` is set.
    timing_mode_explicit: The user chose `timing_mode`, so module mode stays
      module mode even for an item with a `skip_jit` role.
    output_uri: Where to copy the run's outputs when it ends: a
      `gs://bucket/prefix` URI or a local or mounted directory. Empty means
      none. In multi-host runs every host also writes its traces there.
    multihost: Run each item across every host of a slice or of several slices.
      The same command runs on every host.
    coordinator_address: `host:port` of process 0 in a multi-host run. Empty
      means: take it from the platform's environment.
    process_id: This host's rank in a multi-host run. None means: take it from
      the platform's environment.
    num_processes: Number of hosts in a multi-host run. None means: take it from
      the platform's environment.
    role_paths: Trusted import directory per role, from the caller and never
      from the item.
    worker_timeout_sec: How long one task may run before its children are killed
      and the task is reported as `TIMEOUT`. Must be positive. None means
      `xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC`.
    dump_dir: Root for compiler dumps, one subdirectory per task. Empty means no
      dumps.
    llo_debug_info: Register low-level program debug info with the profiler.
    block_warmups: Warmup samples of a role's later blocks, at most
      `num_warmups`. None runs all `num_warmups` in every block.
    warm_input_cache: Compile a JAX item's input programs once per task, in a
      child that runs only the input-generation code, and copy them into each
      role's compile cache.
    multihost_run_id: In a multi-host run, a name for the run, the same on every
      host. It separates the traces of runs that share `output_uri`. Empty means
      `xloop`.
    dump_options: Which compiler layers to dump and which filters to apply, a
      `dump_lib.DumpOptions`. None means the defaults. Used only with
      `dump_dir`.
    llo_analysis: Also set the full low-level analysis flag set, as
      `dump_lib.flag_env(..., llo_analysis=True)` defines it.
    one_tensor_core: The items may use only one TensorCore per chip. A role that
      is timed on more than one TensorCore, or that runs a module on another
      TensorCore while it is profiled, fails its timing.
    scope_measurements: Named scopes to time inside each sample, as exact names
      or `re:<regex>` matchers. Empty means none.
    all_scopes_min_fraction: Also time every named scope that takes at least
      this fraction of the median sample, in (0, 1]. None means no discovery.
    host_inputs: Make every sample's inputs on the host and give every role the
      same host arrays (`xloop_worker_lib.TaskOptions.host_inputs`), so that
      their digest is the same on every platform.
    host_prep_items: The JAX item, by item index, whose input generation and
      reference make that item's host inputs and float64 oracle
      (`xloop_worker_lib.TaskOptions.host_prep_item`). Its tasks run on
      host-made inputs. A PyTorch item that runs a baseline kernel uses the JAX
      item of the port, so the baseline record that `xloop capture` writes has
      the port's input digest and oracle.
    baselines: The `baseline_lib.LoadedBaseline` of each item that has one, by
      item index. Its tasks run on host-made inputs and are compared with its
      goldens, and its configs' times with the baseline's.
    cross_normalization: The scoring policy's cross-platform normalization name,
      recorded in `ExecutionReport.cross_platform`.
    scored_configs: The names of the configs whose times count in
      `ExecutionReport.cross_platform`, from the request's selectors. None
      counts every config that ran.
    strict_cross_platform: When `scored_configs` is None, every config that ran
      is a scored config of `ExecutionReport.cross_platform`, so each one needs
      usable times on both platforms. The CLI sets it for a run with a request.
      False keeps the lenient comparison of a run without one.
    float64_oracle: Measure every role against an oracle: the item's
      `oracle_code`, else the reference, run where `XLoopItem.oracle_device`
      says. A JAX item with an oracle that may run on the CPU runs on host-made
      inputs (`host_inputs`). A PyTorch item runs its oracle in a child of its
      own (`xloop_worker_lib.TaskOptions.float64_oracle`). An item with
      `oracle_code` always gets an oracle.
    chip_noise_bands: The scoring policy's smallest noise band of each chip
      family (`ScoringPolicy.chip_noise_bands`), in place of the engine defaults
      for the families it lists.
    max_sqnr_drop_db: The scoring policy's relative SQNR gate
      (`ScoringPolicy.Gates.max_sqnr_drop_db_vs_reference`), or None. A
      candidate that fails it does not match the reference in the item's
      `execution_report` (`summarize_results_lib.aggregate_report`).
    sample_plan: A `kernel_result_lib.SamplePlan` from a scoring policy, or
      None. With a plan, `num_executions` is the first round, and the run adds
      rounds until the interval on the median paired ratio is narrow enough or
      the plan's largest sample count is reached.
    input_secret: The secret that every task and round of the run derives its
      own input seed from, with `seed` and its task key
      (`xloop_worker_lib.TaskOptions.input_secret`), so that no role can make
      its inputs in advance. Empty draws one per run. A run with a baseline
      record or a host-prep item uses `seed` alone.
    public_inputs: Make the inputs of every task from `seed` alone, so that
      another run with the same seed makes the same ones, for example a run
      whose outputs become a baseline record. A role can then make its inputs in
      advance.
  """

  output_dir: str
  run_reference_code: bool = True
  run_custom_code: bool = True
  run_optimized_code: bool = True
  num_executions: int = 10
  num_warmups: int = 3
  num_blocks: int = 2
  xparity_ulp: bool = False
  sqnr: sqnr_report_lib.SqnrOptions = dataclasses.field(
      default_factory=sqnr_report_lib.SqnrOptions
  )
  correctness_checks: tuple[str, ...] | None = None
  max_ulp: int | None = None
  sampled_check_elements: int | None = None
  seed: int = 0
  tpu_topology: str = ""
  max_local_workers: int | None = None
  first_config_only: bool = False
  detailed_summary: bool = False
  verbose: bool = False
  use_chip_broker: bool = True
  in_process: bool = False
  lease_timeout_sec: float = DEFAULT_LEASE_TIMEOUT_SEC
  timing_mode: str = "module"
  timing_mode_explicit: bool = False
  output_uri: str = ""
  multihost: bool = False
  coordinator_address: str = ""
  process_id: int | None = None
  num_processes: int | None = None
  role_paths: dict[str, str] = dataclasses.field(default_factory=dict)
  worker_timeout_sec: float | None = xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC
  dump_dir: str = ""
  llo_debug_info: bool = False
  block_warmups: int | None = DEFAULT_BLOCK_WARMUPS
  warm_input_cache: bool = True
  multihost_run_id: str = ""
  dump_options: dump_lib.DumpOptions | None = None
  llo_analysis: bool = False
  one_tensor_core: bool = False
  scope_measurements: tuple[str, ...] = ()
  all_scopes_min_fraction: float | None = None
  sample_plan: kernel_result_lib.SamplePlan | None = None
  host_inputs: bool = False
  host_prep_items: collections.abc.Mapping[int, xloop_item_pb2.XLoopItem] = (
      dataclasses.field(default_factory=dict)
  )
  baselines: collections.abc.Mapping[int, baseline_lib.LoadedBaseline] = (
      dataclasses.field(default_factory=dict)
  )
  cross_normalization: str = ""
  scored_configs: tuple[str, ...] | None = None
  strict_cross_platform: bool = False
  float64_oracle: bool = False
  chip_noise_bands: collections.abc.Mapping[str, float] = dataclasses.field(
      default_factory=dict
  )
  max_sqnr_drop_db: float | None = None
  input_secret: str = dataclasses.field(default="", repr=False)
  public_inputs: bool = False
  xparity: dataclasses.InitVar[bool | None] = None

  def __post_init__(self, xparity: bool | None) -> None:
    if xparity is None:
      return
    if self.xparity_ulp and not xparity:
      raise ValueError(
          "xparity=False and xparity_ulp=True disagree: xparity is the"
          " deprecated name of xparity_ulp"
      )
    self.xparity_ulp = bool(xparity)

  def roles(self) -> tuple[str, ...]:
    """Implementation roles enabled by this configuration."""
    enabled = {
        input_utils.REFERENCE_ROLE: self.run_reference_code,
        input_utils.CUSTOM_ROLE: self.run_custom_code,
        input_utils.OPTIMIZED_ROLE: self.run_optimized_code,
    }
    return tuple(r for r in input_utils.ROLES if enabled[r])


@dataclasses.dataclass(frozen=True)
class _Task:
  """One `(item, input-generation config)` pair to execute."""

  item_index: int
  item: xloop_item_pb2.XLoopItem
  config_name: str
  output_dir: str


@dataclasses.dataclass(frozen=True)
class _Outcome:
  """What a task produced.

  Attributes:
    task: The task.
    result: Its result.
    busy: Set when the task got no chip before the lease timeout. The record
      from `chip_broker.NoCapacityError.to_dict`.
  """

  task: _Task
  result: xloop_item_pb2.ExecutionResult
  busy: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True)
class RunOutcome:
  """The items a run produced, and the tasks that found the host busy.

  Attributes:
    items: Copies of the input items, with results.
    busy: One record per `(item, config)` task that got no chip before the lease
      timeout: `item`, `config`, and the fields of
        `chip_broker.NoCapacityError.to_dict`. Empty when every task ran.
    process_id: This host's rank in a multi-host run, 0 otherwise. Only process
      0 holds the results, so only process 0 uploads the run's root outputs.
  """

  items: list[xloop_item_pb2.XLoopItem]
  busy: list[dict[str, Any]]
  process_id: int = 0


def item_label(item: xloop_item_pb2.XLoopItem, index: int) -> str:
  """Names the directory an item's artifacts go in.

  Args:
    item: The item.
    index: Its position in the input file, used only when it has no name or id,
      so that unnamed items still get distinct directories.

  Returns:
    A directory-name component.
  """
  return safe_path_component(item.name or item.id or f"item_{index}")


def safe_path_component(name: str) -> str:
  """Turns a name from the input file into one safe directory-name component.

  Item and config names are user input, so they can hold path separators or
  `..`. Characters outside `[A-Za-z0-9._-]` become `_`. A name that had to
  change, or that is empty, `.` or `..`, also gets a short hash of the
  original, so that two names that differ only in unsafe characters still map
  to different directories. A name that is already safe is returned unchanged.

  Args:
    name: The raw name.

  Returns:
    A component that contains no separator and is never `.` or `..`.
  """
  safe = _UNSAFE_PATH_CHARS.sub("_", name)
  if (
      safe == name
      and safe not in ("", ".", "..")
      and len(safe) <= _MAX_PATH_COMPONENT_LEN
  ):
    return safe
  digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
  # The result is itself safe and within the length limit, so applying this
  # function twice gives the same component.
  return f"{safe[:_MAX_PATH_COMPONENT_LEN - len(digest) - 1]}_{digest}"


def task_dir(output_dir: str, label: str, config_name: str) -> str:
  """Locates the artifact directory for one `(item, config)` task.

  Args:
    output_dir: Run root, as passed to `run_execution`.
    label: Item label from `item_label`.
    config_name: Input-generation config name, raw from the item.

  Returns:
    The directory path, whether or not it exists.

  Raises:
    ValueError: If the path resolves outside `output_dir`, for example through
      a symlink that was already on disk.
  """
  path = os.path.join(
      output_dir, safe_path_component(label), safe_path_component(config_name)
  )
  root = os.path.realpath(output_dir)
  if os.path.commonpath([root, os.path.realpath(path)]) != root:
    raise ValueError(f"task directory {path!r} is outside {output_dir!r}")
  return path


def profile_dir(
    output_dir: str, label: str, config_name: str, role: str
) -> str:
  """Locates the trace directory for one role of one config.

  The single definition of this layout: the worker writes here and the CLI
  reports from here, so they cannot drift apart.

  Args:
    output_dir: Run root, as passed to `run_execution`.
    label: Item label from `item_label`.
    config_name: Input-generation config name, raw from the item.
    role: One of `input_utils.ROLES`.

  Returns:
    The directory path, whether or not it exists.
  """
  return os.path.join(
      task_dir(output_dir, label, config_name), f"{role}_profile"
  )


def _chip_count_from_topology(tpu_topology: str) -> int | None:
  """Reads a chip count out of a topology string such as `2x4`.

  Args:
    tpu_topology: Topology string, possibly with a platform prefix.

  Returns:
    The product of the dimensions, or None if the string is not a topology.

  Raises:
    ValueError: If a dimension is zero or negative.
  """
  if not tpu_topology:
    return None
  shape = tpu_topology.split("=", 1)[-1].split(":", 1)[-1]
  try:
    dims = [int(part) for part in shape.split("x")]
  except ValueError:
    return None
  if any(dim < 1 for dim in dims):
    raise ValueError(
        f"tpu_topology {tpu_topology!r} has a dimension below 1: every"
        " dimension must be a positive chip count"
    )
  return math.prod(dims)


def _worker_timeout_sec(config: XLoopConfig) -> float:
  """Returns the worker timeout of a run, with None read as the default."""
  if config.worker_timeout_sec is None:
    return float(xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC)
  return float(config.worker_timeout_sec)


def _validate_config(config: XLoopConfig) -> None:
  """Rejects settings that would otherwise be replaced or clamped silently.

  Args:
    config: The run configuration.

  Raises:
    ValueError: If `worker_timeout_sec` is not positive, `tpu_topology` has a
      dimension below 1, `dump_dir` holds whitespace, a scope matcher is
      empty, or `all_scopes_min_fraction` is not in (0, 1].
  """
  if config.worker_timeout_sec is not None and config.worker_timeout_sec <= 0:
    raise ValueError(
        "worker_timeout_sec must be positive, or None for the default of"
        f" {xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC:g}s; got"
        f" {config.worker_timeout_sec}"
    )
  _chip_count_from_topology(config.tpu_topology)
  if any(char.isspace() for char in config.dump_dir):
    # The compilers split their flag variables on whitespace, so such a
    # directory would reach them as several broken flags.
    raise ValueError(
        f"dump_dir {config.dump_dir!r} holds whitespace, which the compiler"
        " flag variables cannot carry; choose a directory without spaces"
    )
  if not all(
      isinstance(matcher, str) and matcher
      for matcher in config.scope_measurements
  ):
    raise ValueError(
        "scope_measurements must be non-empty scope names or re: matchers;"
        f" got {config.scope_measurements!r}"
    )
  fraction = config.all_scopes_min_fraction
  if fraction is not None and not 0 < fraction <= 1:
    raise ValueError(
        f"all_scopes_min_fraction must be in (0, 1]; got {fraction!r}"
    )


def _failed_result(
    message: str,
    status: xloop_item_pb2.CodeStatus = xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
) -> xloop_item_pb2.ExecutionResult:
  """Returns a failed result.

  Args:
    message: Why the task failed. It goes to `items.json`, so it is redacted as
      in `status.json`.
    status: The status of the result.

  Returns:
    The result.
  """
  return xloop_item_pb2.ExecutionResult(
      execution_status=status, error_message=failure_record.redact(message)
  )


def check_pinned_oracle_device(
    item: xloop_item_pb2.XLoopItem,
    index: int,
    *,
    baseline: bool,
    host_prep: bool,
) -> None:
  """Refuses a device oracle for an item whose oracle must be the CPU one.

  A baseline record and a host-prep item pin the float64 oracle on the CPU
  (`ORACLE_DEVICE_CPU_F64`). An item with either one that asks for the device
  oracle is refused, so that the oracle it gets is never a silent change.

  Args:
    item: The item.
    index: The item's index in the run.
    baseline: Whether the item has a baseline record.
    host_prep: Whether the item has a host-prep item.

  Raises:
    kernel_result_lib.RequestError: If the item has a pin and sets
      `oracle_device` to `ORACLE_DEVICE_F32_HIGHEST`.
  """
  if item.oracle_device != (
      xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
  ):
    return
  if baseline:
    pin = "a baseline record"
  elif host_prep:
    pin = "a host-prep item"
  else:
    return
  raise kernel_result_lib.RequestError(
      f"{item_label(item, index)}: oracle_device=ORACLE_DEVICE_F32_HIGHEST"
      f" cannot be used with {pin}, which pins the float64 oracle on the CPU."
      " Leave oracle_device unset or set it to ORACLE_DEVICE_CPU_F64."
  )


def _task_options(task: _Task, config: XLoopConfig) -> Any:
  """Returns the worker's options for one task.

  The worker gives each child its own dump directory under the task's, and
  sets the compiler flag variables of each child itself. An in-process run has
  no children: its flag variables are set once, for the whole run, by
  `_in_process_flags`. So its tasks get no dump settings here.

  Args:
    task: The task.
    config: The run configuration.

  Returns:
    The `xloop_worker_lib.TaskOptions`.

  Raises:
    ValueError: If the run asks for dumps and `dump_lib` is not installed, the
      task directory is not under the output directory, or an import root of
      the item names an unknown role, is not absolute, or is not a directory.
    kernel_result_lib.RequestError: If the item asks for the device oracle
      and has a baseline record or a host-prep item, which pin the CPU one.
  """
  dump_dir = ""
  llo_debug_info = False
  llo_analysis = False
  baseline = config.baselines.get(task.item_index)
  prep = config.host_prep_items.get(task.item_index)
  check_pinned_oracle_device(
      task.item,
      task.item_index,
      baseline=baseline is not None,
      host_prep=prep is not None,
  )
  golden_path = (
      baseline.golden_paths.get(task.config_name, "") if baseline else ""
  )
  if not config.in_process:
    dump_dir = _task_dump_dir(task, config)
    llo_debug_info = config.llo_debug_info
    llo_analysis = config.llo_analysis
  # The caller's role paths take the place of the item's import roots.
  role_paths = input_utils.role_import_roots(task.item) | dict(
      config.role_paths
  )
  for role, path in role_paths.items():
    if not os.path.isdir(path):
      raise ValueError(f"the import root of {role} is not a directory: {path}")
  wants_oracle = config.float64_oracle or task.item.HasField("oracle_code")
  is_torch = task.item.kernel_type == xloop_item_pb2.KernelType.TORCH
  # A baseline record and a host-prep item pin a CPU float64 oracle.
  oracle_device = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
  if baseline is None and prep is None:
    oracle_device = task.item.oracle_device
  device_oracle = (
      wants_oracle
      and not is_torch
      and oracle_device != xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64
  )
  return xloop_worker_lib.TaskOptions(
      roles=config.roles(),
      num_warmups=config.num_warmups,
      num_executions=config.num_executions,
      seed=config.seed,
      num_blocks=config.num_blocks,
      xparity_ulp=config.xparity_ulp,
      sqnr=config.sqnr,
      correctness_checks=config.correctness_checks,
      max_ulp=config.max_ulp,
      sampled_check_elements=config.sampled_check_elements,
      timing_mode=config.timing_mode or "module",
      timing_mode_explicit=config.timing_mode_explicit,
      role_paths=role_paths,
      worker_timeout_sec=_worker_timeout_sec(config),
      in_process=config.in_process,
      verbose=config.verbose,
      block_warmups=config.block_warmups,
      warm_input_cache=config.warm_input_cache,
      dump_dir=dump_dir,
      dump_options=config.dump_options,
      llo_debug_info=llo_debug_info,
      llo_analysis=llo_analysis,
      tpu_topology=config.tpu_topology,
      one_tensor_core=config.one_tensor_core,
      scope_measurements=tuple(config.scope_measurements),
      all_scopes_min_fraction=config.all_scopes_min_fraction,
      host_inputs=(
          config.host_inputs
          or baseline is not None
          or prep is not None
          # An unset device may resolve to the CPU oracle, which needs them.
          or (
              wants_oracle
              and not is_torch
              and oracle_device
              != xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
          )
      ),
      # With a host-prep item, the prep item's float64 run is the oracle.
      float64_oracle=wants_oracle and is_torch and prep is None,
      oracle_device=oracle_device,
      device_oracle=device_oracle,
      golden_path=golden_path,
      host_prep_item=prep,
      # A baseline record pins its inputs, and a host-prep item's run makes
      # them for one.
      public_inputs=(
          config.public_inputs or baseline is not None or prep is not None
      ),
      input_secret=config.input_secret,
  )


def _dump_lib() -> Any:
  """Returns the `dump_lib` module.

  Raises:
    ValueError: If it is not installed.
  """
  dumps = _optional_engine_module("dump_lib")
  if dumps is None:
    raise ValueError("compiler dumps need dump_lib, which is not installed")
  return dumps


def _task_dump_dir(task: _Task, config: XLoopConfig) -> str:
  """Returns the compiler dump directory of one task, or "" for no dumps.

  Each task gets its own directory, so two tasks do not overwrite each other's
  numbered dump files.

  Args:
    task: The task.
    config: The run configuration.

  Returns:
    The task's directory under `config.dump_dir`, or an empty string if the
    run has no `dump_dir`.
  """
  if not config.dump_dir:
    return ""
  return _dump_lib().task_dump_dir(
      config.dump_dir, config.output_dir, task.output_dir
  )


@contextlib.contextmanager
def _in_process_flags(config: XLoopConfig) -> collections.abc.Iterator[None]:
  """Sets the compiler flags of an in-process run for the block.

  XLA and the TPU runtime read their flags from the environment once, when
  the framework first loads. In one process that happens once, so the whole
  run dumps into `config.dump_dir`. The flags extend the live environment, so
  a flag the caller already exported is not added twice. A compiler that is
  linked into this process reads the command-line flag registry instead, so
  the flags go there too.

  Args:
    config: The run configuration.

  Yields:
    Nothing.
  """
  if not (config.dump_dir or config.llo_debug_info or config.llo_analysis):
    yield
    return
  dumps = _dump_lib()
  with dumps.applied(
      os.environ,
      config.dump_dir,
      config.llo_debug_info,
      options=config.dump_options,
      llo_analysis=config.llo_analysis,
  ):
    # The caller's environment may already hold these flags, for example
    # when the CLI sets them around the whole run. Then `applied` changes
    # nothing, but a linked-in compiler still needs them, so take the engine's
    # flags from an empty base environment.
    engine_env = dumps.flag_env(
        config.dump_dir,
        config.llo_debug_info,
        {},
        options=config.dump_options,
        llo_analysis=config.llo_analysis,
    )
    flags = []
    for name in (dumps.XLA_FLAGS_ENV, dumps.LIBTPU_INIT_ARGS_ENV):
      if name in engine_env:
        try:
          flags.extend(shlex.split(engine_env[name]))
        except ValueError:
          # A flag value with an unbalanced quote.
          flags.extend(engine_env[name].split())
    dumps.apply_in_process_flags(flags)
    yield


def _optional_engine_module(name: str) -> Any:
  """Imports a sibling engine module that may not be installed, or None."""
  try:
    return importlib.import_module(f"{__package__}.{name}")
  except ImportError:
    return None


def _outcome_from_results(
    task: _Task, results: dict[str, Any], roles: _Sequence[str]
) -> _Outcome:
  """Builds a task's result from the worker's results dictionary.

  A timing integrity failure leaves the status at success, because the
  implementations ran, but records why no time is reported:
  `build_execution_result` marks every role's timing invalid, keeps a
  `TIMEOUT:` error, and adds each reason to the role's notes once.

  Args:
    task: The task.
    results: What `xloop_worker_lib.run_task` returned.
    roles: The roles of the run.

  Returns:
    The outcome.
  """
  return _Outcome(
      task, summarize_results_lib.build_execution_result(results, roles)
  )


def _run_task(
    task: _Task,
    config: XLoopConfig,
    lease_env: dict[str, str | None],
    session: Any = None,
) -> _Outcome:
  """Runs one task, adding rounds of samples when the run has a sample plan.

  Args:
    task: The task.
    config: The run configuration.
    lease_env: The chip lease's variables. A None value removes the variable.
    session: The `multihost_lib.MultihostSession` of a multi-host run, or None.

  Returns:
    The outcome. Never raises.
  """
  outcome = _run_task_round(task, config, lease_env, session)
  if config.sample_plan is not None and session is None:
    # A multi-host round needs every host to agree to the next one; the
    # sample count of a multi-host run stays fixed.
    outcome = _with_more_rounds(task, config, lease_env, outcome)
  baseline = config.baselines.get(task.item_index)
  if baseline is not None:
    _annotate_with_baseline(task, outcome.result, baseline)
  return outcome


def _annotate_with_baseline(
    task: _Task,
    result: xloop_item_pb2.ExecutionResult,
    baseline: baseline_lib.LoadedBaseline,
) -> None:
  """Adds the baseline's input digest check and oracle error to a result.

  Args:
    task: The task.
    result: Its result, changed in place.
    baseline: The item's `baseline_lib.LoadedBaseline`.
  """
  config = baseline.config(task.config_name)
  if config is None:
    for role in (input_utils.CUSTOM_ROLE, input_utils.OPTIMIZED_ROLE):
      role_result = input_utils.role_result(result, role)
      if role_result is not None:
        role_result.timing_notes.append(
            f"baseline: the record has no config {task.config_name!r}"
        )
    return
  # Notes each finding on its role itself.
  baseline_lib.annotate_result(result, config)


def interval_half_width(
    result: xloop_item_pb2.ExecutionResult,
) -> tuple[float | None, float]:
  """Returns how wide the interval on the median paired ratio is.

  Args:
    result: A config's result with paired reference and custom times.

  Returns:
    The half-width of the 95% sign-test interval relative to the median
    reference-over-custom ratio (None when there are too few usable pairs),
    and the noise band of the pairs.
  """
  reference = summarize_results_lib.sample_times(
      result, input_utils.REFERENCE_ROLE
  )
  custom = summarize_results_lib.sample_times(result, input_utils.CUSTOM_ROLE)
  logs = [
      math.log(r / c)
      for r, c in zip(reference, custom)
      if r > 0 and c > 0 and math.isfinite(r) and math.isfinite(c)
  ]
  band = summarize_results_lib.compute_speedup_epsilon(reference, custom)
  interval = summarize_results_lib.speedup_interval(reference, custom)
  if not logs or interval is None:
    return None, band
  median = math.exp(statistics.median(logs))
  return (interval[1] - interval[0]) / (2.0 * median), band


def _needs_more_pairs(
    result: xloop_item_pb2.ExecutionResult,
    plan: kernel_result_lib.SamplePlan,
) -> bool:
  """Whether a config's paired samples leave the interval too wide.

  Args:
    result: The config's result so far.
    plan: The `kernel_result_lib.SamplePlan`.

  Returns:
    False when the config failed, has no usable pairs, or its interval is
    narrower than the plan's target (the noise band when the plan has none).
  """
  if result.execution_status != xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS:
    return False
  reference = summarize_results_lib.sample_times(
      result, input_utils.REFERENCE_ROLE
  )
  custom = summarize_results_lib.sample_times(result, input_utils.CUSTOM_ROLE)
  if not reference or not custom:
    return False
  if not all(t > 0 and math.isfinite(t) for t in (*reference, *custom)):
    # Invalid timing zeroes every time: more samples do not help.
    return False
  half_width, band = interval_half_width(result)
  if half_width is None:
    return True
  target = plan.ci_target if plan.ci_target is not None else band
  return half_width > target


def _timing_sources(result: xloop_item_pb2.ExecutionResult) -> list[int]:
  """Returns each role's timing source, 0 for a role without a result."""
  sources = []
  for role in input_utils.ROLES:
    role_result = input_utils.role_result(result, role)
    sources.append(role_result.timing_source if role_result is not None else 0)
  return sources


def _note_all_roles(result: xloop_item_pb2.ExecutionResult, note: str) -> None:
  """Adds a timing note to every role that has a result."""
  for role in input_utils.ROLES:
    role_result = input_utils.role_result(result, role)
    if role_result is not None:
      role_result.timing_notes.append(note)


def _invalidate_timing(result: xloop_item_pb2.ExecutionResult) -> None:
  """Sets the timing source of every role that has a result to INVALID."""
  for role in input_utils.ROLES:
    role_result = input_utils.role_result(result, role)
    if role_result is not None:
      role_result.timing_source = _INVALID_TIMING


def _replace_role_results(
    result: xloop_item_pb2.ExecutionResult,
    source: xloop_item_pb2.ExecutionResult,
) -> None:
  """Replaces each role result of `result` that `source` has."""
  if source.HasField("reference_role_result"):
    result.reference_role_result.CopyFrom(source.reference_role_result)
  if source.HasField("custom_role_result"):
    result.custom_role_result.CopyFrom(source.custom_role_result)
  if source.HasField("optimized_role_result"):
    result.optimized_role_result.CopyFrom(source.optimized_role_result)


def _merge_notes(notes: _MutableSequence[str], later: _Sequence[str]) -> None:
  """Appends each note of `later` that `notes` does not have, in order."""
  for note in later:
    if note not in notes:
      notes.append(note)


def _merge_ulp_report(
    merged: xloop_item_pb2.RoleResult, later: xloop_item_pb2.RoleResult
) -> None:
  """Keeps the worse ULP report of two rounds, for `max_ulp` and its status.

  The report with the larger `max_ulp` is kept, with the status of the first
  report that is not STATUS_OK. An enforced report keeps `passed` only when
  every round passed. When the first report is complete and the
  later round has none, the report is kept with STATUS_NOT_MEASURED, so that
  `require_ulp_report` fails and `max_ulp` still reads the first round's.

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
  """
  if not merged.HasField("outputs_ulp"):
    return
  first = merged.outputs_ulp
  if not later.HasField("outputs_ulp"):
    if first.status == _ULP_STATUS_OK:
      first.status = xloop_item_pb2.UlpReport.STATUS_NOT_MEASURED
    return
  other = later.outputs_ulp
  status_report = first if first.status != _ULP_STATUS_OK else other
  has_status = status_report.HasField("status")
  status = status_report.status
  # An enforced report fails when it failed in any round.
  passed = None
  if first.HasField("passed") or other.HasField("passed"):
    passed = (not first.HasField("passed") or first.passed) and (
        not other.HasField("passed") or other.passed
    )
  if other.HasField("max_ulp") and (
      not first.HasField("max_ulp") or other.max_ulp > first.max_ulp
  ):
    first.CopyFrom(other)
  if has_status:
    first.status = status
  else:
    first.ClearField("status")
  if passed is not None:
    first.passed = passed


def _merge_sqnr_report(
    merged: xloop_item_pb2.RoleResult, later: xloop_item_pb2.RoleResult
) -> None:
  """Keeps a later round's SQNR report when only the first one passed.

  When the first report passed and the later round has none, the report gets
  STATUS_ERROR, so that `min_sqnr_db` fails as not measured. The summary
  fields that the report and the metrics read are merged too
  (`_merge_sqnr_summary`).

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
  """
  _merge_sqnr_summary(merged, later)
  if not (
      merged.HasField("outputs_sqnr") and _sqnr_passed(merged.outputs_sqnr)
  ):
    return
  if not later.HasField("outputs_sqnr"):
    merged.outputs_sqnr.status = xloop_item_pb2.SqnrReport.STATUS_ERROR
  elif not _sqnr_passed(later.outputs_sqnr):
    merged.outputs_sqnr.CopyFrom(later.outputs_sqnr)


def _merge_sqnr_summary(
    merged: xloop_item_pb2.RoleResult, later: xloop_item_pb2.RoleResult
) -> None:
  """Keeps the worst `outputs_sqnr_status` and lowest `outputs_sqnr_db`.

  A role whose first round has no SQNR status stays as it is. A later round
  without an SQNR report sets `OUTPUTS_SQNR_STATUS_ERROR` and clears the
  value, as `_merge_sqnr_report` sets STATUS_ERROR on the report.

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
  """
  if not merged.outputs_sqnr_status:
    return
  if not later.HasField("outputs_sqnr"):
    merged.outputs_sqnr_status = (
        xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_ERROR
    )
    merged.ClearField("outputs_sqnr_db")
    return
  merged.outputs_sqnr_status = min(
      merged.outputs_sqnr_status,
      later.outputs_sqnr_status,
      key=summarize_results_lib.sqnr_status_rank,
  )
  # Only finite values are set (`summarize_results_lib`).
  if later.HasField("outputs_sqnr_db") and (
      not merged.HasField("outputs_sqnr_db")
      or later.outputs_sqnr_db < merged.outputs_sqnr_db
  ):
    merged.outputs_sqnr_db = later.outputs_sqnr_db


def _sqnr_passed(report: xloop_item_pb2.SqnrReport) -> bool:
  """Whether an SQNR report was measured and passed."""
  return report.status == xloop_item_pb2.SqnrReport.STATUS_OK and report.passed


def _merge_oracle_error(
    merged: xloop_item_pb2.RoleResult,
    later: xloop_item_pb2.RoleResult,
    is_reference: bool,
) -> None:
  """Merges the oracle errors of two rounds so that the gates only get stricter.

  The error with the larger `max_abs` is kept, and a non-finite one is larger.
  The SQNR, which the relative SQNR gate reads, is merged on its own, as
  `summarize_results_lib.oracle_sqnr_db` reads it: an exact match (a zero
  `max_abs` and no SQNR) is plus infinity. A candidate keeps its lowest SQNR
  and the reference its highest, so that the allowed drop is measured from
  the highest bar. When both rounds measured both roles,
  `_keep_worst_drop_pair` then gives the two roles the SQNRs of the round
  with the larger drop, because each round makes its own inputs. A NaN SQNR,
  and a reference's minus infinity, are kept,
  because they fail the gate (`summarize_results_lib.reference_sqnr_is_broken`).
  A later round without an SQNR keeps the SQNR so far.

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
    is_reference: Whether the role is the reference.
  """
  first, other = merged.oracle_error, later.oracle_error
  first_db = summarize_results_lib.oracle_sqnr_db(merged)
  other_db = summarize_results_lib.oracle_sqnr_db(later)
  sqnr_db = first_db
  if first_db is not None and other_db is not None:
    values = (first_db, other_db)
    if any(math.isnan(value) for value in values):
      sqnr_db = math.nan
    elif is_reference and -math.inf in values:
      sqnr_db = -math.inf
    else:
      sqnr_db = max(values) if is_reference else min(values)
  if first.HasField("max_abs") and other.HasField("max_abs"):
    kept, larger = first.max_abs, other.max_abs
    if math.isfinite(kept) and (not math.isfinite(larger) or larger > kept):
      first.CopyFrom(other)
  # An exact match that stays an exact match keeps its form: no SQNR.
  if sqnr_db is not None and sqnr_db != summarize_results_lib.oracle_sqnr_db(
      merged
  ):
    first.sqnr_db = sqnr_db


def _merge_golden_compare(
    merged: xloop_item_pb2.RoleResult, later: xloop_item_pb2.RoleResult
) -> None:
  """Keeps a later round's golden comparison when only its outputs differ.

  Only the outputs verdict and the differences are copied. The input digest
  match and the baseline's oracle error stay as they are.

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
  """
  first, other = merged.golden_compare, later.golden_compare
  if (
      first.HasField("outputs_match")
      and first.outputs_match
      and other.HasField("outputs_match")
      and not other.outputs_match
  ):
    diff = xloop_item_pb2.GoldenCompare()
    diff.CopyFrom(other)
    diff.ClearField("input_digest_match")
    diff.ClearField("baseline_oracle_error")
    for field in ("max_abs", "max_rel", "sqnr_db", "ulp"):
      first.ClearField(field)
    first.MergeFrom(diff)


def _merge_tensor_cores(
    merged: xloop_item_pb2.RoleResult, later: xloop_item_pb2.RoleResult
) -> None:
  """Adds a later round's active TensorCores to a role's, in order.

  An empty list fails `single_core` on a chip with several TensorCores, so a
  first round without cores keeps its empty list unless the union names
  several cores, which fails the gate everywhere.

  Args:
    merged: The role's result so far, changed in place.
    later: The same role's result in a later round.
  """
  cores = list(merged.active_tensor_cores)
  _merge_notes(cores, later.active_tensor_cores)
  if cores == list(merged.active_tensor_cores):
    return
  ids: set[str] = set()
  for device in cores:
    ids.update(part for part in device.split("+") if part)
  if not merged.active_tensor_cores and len(ids) <= 1:
    return
  del merged.active_tensor_cores[:]
  merged.active_tensor_cores.extend(cores)


def _merge_round_gates(
    result: xloop_item_pb2.ExecutionResult,
    extra: xloop_item_pb2.ExecutionResult,
    merge_notes: bool,
) -> None:
  """Merges what the scoring gates read from a later round, worst first.

  For each role that both rounds have: the worse ULP report, SQNR report,
  oracle error (see `_merge_oracle_error`) and golden comparison, and the
  TensorCores of both rounds. A merge can only make a gate fail that passed on
  the first round alone.

  Args:
    result: The config's result so far, changed in place.
    extra: The result of a later round that succeeded.
    merge_notes: Whether to also add the later round's timing notes.
  """
  # The SQNRs of each round, before the per-role merge below changes them.
  first_pair = _oracle_sqnr_pair(result)
  later_pair = _oracle_sqnr_pair(extra)
  for role in input_utils.ROLES:
    merged = input_utils.role_result(result, role)
    later = input_utils.role_result(extra, role)
    if merged is None or later is None:
      continue
    _merge_ulp_report(merged, later)
    _merge_sqnr_report(merged, later)
    _merge_oracle_error(
        merged, later, is_reference=role == input_utils.REFERENCE_ROLE
    )
    _merge_golden_compare(merged, later)
    _merge_tensor_cores(merged, later)
    if merge_notes:
      _merge_notes(merged.timing_notes, later.timing_notes)
  if first_pair is not None and later_pair is not None:
    _keep_worst_drop_pair(result, first_pair, later_pair)


def _oracle_sqnr_pair(
    result: xloop_item_pb2.ExecutionResult,
) -> tuple[float, float] | None:
  """Returns the (reference, candidate) SQNRs against the oracle.

  Args:
    result: A config's result.

  Returns:
    The pair, or None when either role result is missing or has no oracle
    SQNR.
  """
  if not (
      result.HasField("reference_role_result")
      and result.HasField("custom_role_result")
  ):
    return None
  reference_db = summarize_results_lib.oracle_sqnr_db(
      result.reference_role_result
  )
  custom_db = summarize_results_lib.oracle_sqnr_db(result.custom_role_result)
  if reference_db is None or custom_db is None:
    return None
  return reference_db, custom_db


def _sqnr_drop(pair: tuple[float, float]) -> float:
  """Returns how far a round's candidate SQNR is below its reference's."""
  reference_db, custom_db = pair
  if reference_db == custom_db:
    # Also two exact matches (plus infinity on both sides).
    return 0.0
  return reference_db - custom_db


def _keep_worst_drop_pair(
    result: xloop_item_pb2.ExecutionResult,
    first: tuple[float, float],
    later: tuple[float, float],
) -> None:
  """Gives the relative SQNR gate the worst drop of one round.

  Each round makes its own inputs, so the reference's highest SQNR and the
  candidate's lowest, which `_merge_oracle_error` keeps, can come from two
  rounds. Their difference is not a drop that any round had. When both
  rounds measured both roles, the two roles get the SQNRs of the round with
  the larger drop instead. A NaN SQNR, or a reference's minus infinity, in
  either round keeps what `_merge_oracle_error` merged, because it fails the
  gate or marks the reference as broken either way.

  Args:
    result: The merged result, changed in place.
    first: The (reference, candidate) SQNRs of the rounds merged so far.
    later: The (reference, candidate) SQNRs of the later round.
  """
  values = (*first, *later)
  if any(math.isnan(value) for value in values) or -math.inf in (
      first[0],
      later[0],
  ):
    return
  worst = later if _sqnr_drop(later) > _sqnr_drop(first) else first
  for role_result, sqnr_db in (
      (result.reference_role_result, worst[0]),
      (result.custom_role_result, worst[1]),
  ):
    # An exact match that stays an exact match keeps its form: no SQNR.
    if sqnr_db != summarize_results_lib.oracle_sqnr_db(role_result):
      role_result.oracle_error.sqnr_db = sqnr_db


def _with_more_rounds(
    task: _Task,
    config: XLoopConfig,
    lease_env: dict[str, str | None],
    outcome: _Outcome,
) -> _Outcome:
  """Adds rounds of paired samples until the interval is narrow enough.

  Each round is a whole task of `plan.min_pairs` samples, in a subdirectory
  `round_<n>` of the task directory. Unless the run uses public inputs, it
  derives its own input seed from that directory, so a round's code cannot
  replay the outputs that an earlier round left. Each sample pairs the roles
  on the same inputs, so the pairs of all rounds stay comparable. Its blocks
  alternate the roles as the first round's do, and it runs every integrity
  check again. Its samples are appended to the first round's. A round that
  fails ends the loop: its status and role results replace the first round's,
  so that no failure is dropped, and its samples are not added. Every round
  that succeeds also merges what the scoring gates read into each role's
  result, worst first (see `_merge_round_gates`), so a later round can fail a
  gate that the first round passed, never the other way. A round whose
  timing source differs ends the loop too: its samples cannot be compared
  with the earlier ones, so they are not added, and every role gets a note.
  When that round's timing is invalid, every role's timing source becomes
  TIMING_SOURCE_INVALID, and the round's error message and timing notes are
  added. The timing notes of a round whose samples are added are added too.
  A run of one round is not changed. Messages name a round by its directory
  index.

  Args:
    task: The task.
    config: The run configuration, with a `sample_plan`.
    lease_env: The chip lease's variables.
    outcome: The first round's outcome.

  Returns:
    The outcome with the samples of every round that was added.
  """
  plan = config.sample_plan
  result = outcome.result
  busy = outcome.busy
  if plan is None or busy is not None:
    return outcome
  rounds = 1
  while len(
      result.sample_execution_results
  ) < plan.max_pairs and _needs_more_pairs(result, plan):
    count = min(
        plan.min_pairs, plan.max_pairs - len(result.sample_execution_results)
    )
    round_task = dataclasses.replace(
        task, output_dir=os.path.join(task.output_dir, f"round_{rounds}")
    )
    extra = _run_task_round(
        round_task, dataclasses.replace(config, num_executions=count), lease_env
    )
    # The label is the directory index, so "round 1" is `round_1/`.
    label = f"round {rounds}"
    rounds += 1
    status = extra.result.execution_status
    if (
        extra.busy is not None
        or status != xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    ):
      busy = extra.busy
      result.execution_status = status
      if extra.result.error_message:
        result.error_message = f"{label}: {extra.result.error_message}"
      _replace_role_results(result, extra.result)
      break
    extra_sources = _timing_sources(extra.result)
    same_timing = extra_sources == _timing_sources(result)
    invalid_timing = _INVALID_TIMING in extra_sources
    _merge_round_gates(
        result, extra.result, merge_notes=same_timing or invalid_timing
    )
    if not same_timing:
      _note_all_roles(
          result,
          f"adaptive samples: {label} changed the timing source;"
          " its samples are not used",
      )
      if invalid_timing:
        _invalidate_timing(result)
        if extra.result.error_message:
          message = f"{label}: {extra.result.error_message}"
          result.error_message = (
              f"{result.error_message}\n{message}"
              if result.error_message
              else message
          )
      break
    result.sample_execution_results.extend(
        extra.result.sample_execution_results
    )
  half_width, band = interval_half_width(result)
  target = plan.ci_target if plan.ci_target is not None else band
  note = (
      f"adaptive samples: {rounds} round(s),"
      f" {len(result.sample_execution_results)} pairs, interval half-width"
      f" {'n/a' if half_width is None else f'{half_width:.4f}'}, target"
      f" {target:.4f}"
  )
  _note_all_roles(result, note)
  return _Outcome(task, result, busy)


def _run_task_round(
    task: _Task,
    config: XLoopConfig,
    lease_env: dict[str, str | None],
    session: Any = None,
) -> _Outcome:
  """Runs one task through the worker, and reports every failure as data.

  Args:
    task: The task.
    config: The run configuration.
    lease_env: The chip lease's variables. A None value removes the variable.
    session: The `multihost_lib.MultihostSession` of a multi-host run, or None.

  Returns:
    The outcome. Never raises.
  """
  try:
    results = xloop_worker_lib.run_task(
        task.item,
        task.config_name,
        task.output_dir,
        _task_options(task, config),
        lease_env,
        session=session,
    )
  except xloop_worker_lib.WorkerTimeoutError as e:
    return _Outcome(
        task,
        _failed_result(f"TIMEOUT: {e}", xloop_item_pb2.CodeStatus.TIMEOUT),
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    # One task's failure, of any kind, must not drop the other tasks' results.
    logger.exception("task %s failed", task.output_dir)
    return _Outcome(task, _failed_result(str(e)))
  if results.get(xloop_worker_lib.RESULTS_ON_PROCESS_0_KEY):
    return _Outcome(
        task,
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS,
            error_message=RESULTS_ON_PROCESS_0_MESSAGE,
        ),
    )
  return _outcome_from_results(task, results, config.roles())


def _set_environ(env: collections.abc.Mapping[str, str | None]) -> None:
  """Sets variables in `os.environ`. A None value removes the variable."""
  for name, value in env.items():
    if value is None:
      os.environ.pop(name, None)
    else:
      os.environ[name] = value


@contextlib.contextmanager
def _environ_restored() -> collections.abc.Iterator[None]:
  """Restores `os.environ` to its state at the start of the block."""
  saved = dict(os.environ)
  try:
    yield
  finally:
    os.environ.clear()
    os.environ.update(saved)


def _run_in_process_pinned(
    tasks: _Sequence[_Task],
    config: XLoopConfig,
    broker: chip_broker.ChipBroker | None,
    widths: collections.abc.Mapping[int, int | str],
) -> list[_Outcome]:
  """Runs every task in this process, one at a time, under one chip lease.

  A framework reads the device variables once, when it first loads, and then
  stays on those devices. So the whole run holds one lease, wide enough for
  its widest task, and every result names that lease. The lease variables and
  the compiler flag variables are set before the first task, and `os.environ`
  is restored when the run ends.

  Args:
    tasks: The tasks.
    config: The run configuration, with `in_process` set.
    broker: The chip broker of this host, or None.
    widths: The chips each task needs, by task index, or the `USER_ERROR`
      message of a task whose mesh does not fit. Empty without a broker.

  Returns:
    One outcome per task, in task order.
  """
  with _environ_restored():
    if broker is None:
      with _in_process_flags(config):
        return [_run_task(task, config, {}) for task in tasks]
    width = max((w for w in widths.values() if isinstance(w, int)), default=1)
    try:
      with broker.lease(
          n_chips=width, timeout_sec=config.lease_timeout_sec, on_wait=_log_wait
      ) as claim:
        logger.info(
            "lease %s on chip(s) %s for the in-process run",
            claim.lease_id,
            claim.resource_id,
        )
        env = _lease_env(claim, width, config)
        _set_environ(env)
        outcomes: list[_Outcome] = []
        with _in_process_flags(config):
          for index, task in enumerate(tasks):
            user_error = widths.get(index)
            if isinstance(user_error, str):
              outcomes.append(_Outcome(task, _failed_result(user_error)))
              continue
            outcome = _run_task(task, config, env)
            _record_lease(outcome.result, claim)
            outcomes.append(outcome)
        return outcomes
    except chip_broker.NoCapacityError as e:
      busy_outcomes: list[_Outcome] = []
      for index, task in enumerate(tasks):
        user_error = widths.get(index)
        if isinstance(user_error, str):
          busy_outcomes.append(_Outcome(task, _failed_result(user_error)))
          continue
        busy_outcomes.append(
            _Outcome(
                task,
                _failed_result(str(e), xloop_item_pb2.CodeStatus.BUSY),
                busy=e.to_dict(),
            )
        )
      return busy_outcomes


def _record_lease(result: xloop_item_pb2.ExecutionResult, claim: Any) -> None:
  """Records in a task's result the chips and device nodes it ran on.

  Args:
    result: The task's result.
    claim: The `chip_broker.Lease`, or the group lease of a multi-host run. Its
      `resource_id` names the leased chips, comma-separated.
  """
  result.leased_chips.extend(
      chip for chip in claim.resource_id.split(",") if chip
  )
  result.leased_device_paths.extend(claim.device_paths)


def _build_tasks(
    items: _Sequence[xloop_item_pb2.XLoopItem], config: XLoopConfig
) -> list[_Task]:
  """Expands items into one task per input-generation config.

  Args:
    items: The items.
    config: The run configuration.

  Returns:
    The tasks.

  Raises:
    ValueError: If two tasks would write to the same directory: two items have
      the same label, or two config names of one item map to the same
      directory name.
  """
  tasks: list[_Task] = []
  seen: dict[str, int] = {}
  # Task directory -> the task that writes there, for the error message.
  owners: dict[str, str] = {}
  for index, item in enumerate(items):
    config_names = sorted(item.input_generation_configs)
    if not config_names:
      logger.warning(
          "skipping item %r: no input_generation_configs",
          item.name or item.id,
      )
      continue
    if config.first_config_only:
      config_names = config_names[:1]
    label = item_label(item, index)
    if label in seen:
      raise ValueError(
          f"items {seen[label]} and {index} are both named {label!r}; give"
          " each item a unique name or id"
      )
    seen[label] = index
    for config_name in config_names:
      output_dir = task_dir(config.output_dir, label, config_name)
      owner = f"item {index} config {config_name!r}"
      if output_dir in owners:
        raise ValueError(
            f"{owners[output_dir]} and {owner} both write to"
            f" {output_dir!r}; rename one of the configs"
        )
      owners[output_dir] = owner
      tasks.append(
          _Task(
              item_index=index,
              item=item,
              config_name=config_name,
              output_dir=output_dir,
          )
      )
  return tasks


def run_execution(
    items: _Sequence[xloop_item_pb2.XLoopItem], config: XLoopConfig
) -> list[xloop_item_pb2.XLoopItem]:
  """Executes every item and returns copies populated with results.

  Args:
    items: Items to execute. Not mutated.
    config: Run configuration.

  Returns:
    Copies of `items`, each with only this run's `execution_results` and its
    `execution_report`
    filled in. Items that could not be executed carry an error status rather
    than being dropped, so a partial run is still reportable.

  Raises:
    ValueError: If two tasks would write to the same directory, or a setting
      is out of range.
    chip_broker.ChipBrokerError: If the chip broker cannot be used for a reason
      other than a host without chips.
  """
  return run_execution_with_outcome(items, config).items


def run_execution_with_outcome(
    items: _Sequence[xloop_item_pb2.XLoopItem], config: XLoopConfig
) -> RunOutcome:
  """Executes every item, as `run_execution`, and reports busy tasks.

  Args:
    items: Items to execute. Not mutated.
    config: Run configuration.

  Process 0 also writes the run record (`failure_record.write_run_record`)
  to `config.output_dir`.

  Args:
    items: Items to execute. Not mutated.
    config: Run configuration.

  Returns:
    The executed items, a record for each task that got no chip before
    `config.lease_timeout_sec`, and this host's rank.

  Raises:
    ValueError: If two tasks would write to the same directory, or a setting
      is out of range.
    chip_broker.ChipBrokerError: If the chip broker cannot be used for a reason
      other than a host without chips.
  """
  started = time.time()
  _validate_config(config)
  out = [xloop_item_pb2.XLoopItem() for _ in items]
  for copy, original in zip(out, items):
    copy.CopyFrom(original)
    # Results from an earlier run, for example of a config that this run
    # leaves out, must not enter this run's report.
    copy.ClearField("execution_results")
    copy.ClearField("execution_report")

  # Children run in their own work directories, so a relative path would
  # resolve against the wrong directory there. Resolve it once, here.
  config = dataclasses.replace(
      config,
      output_dir=os.path.abspath(config.output_dir),
      dump_dir=os.path.abspath(config.dump_dir) if config.dump_dir else "",
      input_secret=config.input_secret or secrets.token_hex(16),
  )
  tasks = _build_tasks(out, config)
  if not tasks:
    # The run record still goes to the output directory: check it, as the
    # task loop below checks the task directories.
    xloop_worker_lib.check_output_dir(config.output_dir)
    run = RunOutcome(items=out, busy=[], process_id=config.process_id or 0)
    _write_run_record(config, run, [], started)
    return run

  for task in tasks:
    xloop_worker_lib.check_output_dir(task.output_dir)
    os.makedirs(task.output_dir, exist_ok=True)

  broker = _make_broker(config)
  session = None
  if config.multihost:
    if config.in_process:
      raise ValueError(
          "--multihost needs a child process per block; it cannot run"
          " --in_process"
      )
    session = _multihost_session(config)
  try:
    outcomes = _run_concurrently(tasks, config, broker, session)
    if session is not None:
      # Process 0 serves the rendezvous: it must not close while another
      # host still waits for its last answer.
      session.barrier("run_end", _worker_timeout_sec(config))
  except BaseException as e:
    if session is not None and not isinstance(e, multihost_lib.RunAbortedError):
      # Without this, the other hosts wait at their next rendezvous until it
      # times out.
      session.abort(f"{type(e).__name__}: {e}")
    raise
  finally:
    if session is not None:
      session.close()

  for outcome in outcomes:
    item = out[outcome.task.item_index]
    item.execution_results[outcome.task.config_name].CopyFrom(outcome.result)

  for index, item in enumerate(out):
    if item.execution_results:
      item.execution_report.CopyFrom(
          summarize_results_lib.aggregate_report(
              item,
              config.chip_noise_bands,
              config.scored_configs,
              max_sqnr_drop_db=config.max_sqnr_drop_db,
          )
      )
      baseline = config.baselines.get(index)
      if baseline is not None:
        scored = config.scored_configs
        if scored is None and config.strict_cross_platform:
          scored = tuple(sorted(item.execution_results))
        note = baseline_lib.fill_cross_platform(
            item, baseline, config.cross_normalization, scored
        )
        if note:
          logger.info("%s: %s", item_label(item, index), note)
  busy = [
      {
          "item": item_label(outcome.task.item, outcome.task.item_index),
          "config": outcome.task.config_name,
          **outcome.busy,
      }
      for outcome in outcomes
      if outcome.busy is not None
  ]
  run = RunOutcome(
      items=out,
      busy=busy,
      process_id=session.cluster.process_id if session is not None else 0,
  )
  _write_run_record(config, run, outcomes, started)
  return run


def _record_status(outcome: _Outcome) -> str:
  """Returns the run-record status of a task: succeeded, busy or failed."""
  if outcome.busy is not None:
    return _STATUS_BUSY
  if (
      outcome.result.execution_status
      == xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  ):
    return _STATUS_SUCCEEDED
  return failure_record.STATUS_FAILED


def _make_broker(config: XLoopConfig) -> chip_broker.ChipBroker | None:
  """Returns the chip broker of the run, or None if the run has none.

  A host without chips, such as a CPU-only test machine, runs without a
  broker. Every other broker error fails the run: another TPU manager owns
  the chips, or the lease directory is not safe. Running unleased there
  would put concurrent workers on chips that something else uses.

  Args:
    config: The run configuration.

  Returns:
    The broker, or None if `config.use_chip_broker` is not set or the host
    has no chips.

  Raises:
    chip_broker.ChipBrokerError: If the broker cannot be used for a reason
      other than a host without chips.
  """
  if not config.use_chip_broker:
    return None
  try:
    # Every chip on the host, not the first N: a cap of N here would put every
    # capped run on the same chips. The worker cap is applied separately.
    broker = chip_broker.ChipBroker(num_chips=None)
  except chip_broker.NoChipsFoundError as e:
    logger.info("running without a chip broker: %s", e)
    return None
  # A previous run killed mid-flight would otherwise hold capacity forever,
  # since a dead process releases nothing.
  reaped = broker.reap_all()
  if reaped:
    logger.info("reaped %d stale lease file(s)", reaped)
  return broker


def _write_run_record(
    config: XLoopConfig,
    run: RunOutcome,
    outcomes: _Sequence[_Outcome],
    started: float,
) -> None:
  """Writes the run record to the output directory, on process 0 only.

  Only process 0 of a multi-host run holds the results, so the other hosts
  write nothing.

  Args:
    config: The run configuration.
    run: What the run produced.
    outcomes: One outcome per task.
    started: When the run started, in seconds since the epoch.
  """
  if run.process_id != 0:
    return
  tasks = [
      {
          "item": item_label(outcome.task.item, outcome.task.item_index),
          "config": outcome.task.config_name,
          "output_dir": outcome.task.output_dir,
          "status": _record_status(outcome),
          "execution_status": xloop_item_pb2.CodeStatus.Name(
              outcome.result.execution_status
          ),
          "error_message": outcome.result.error_message,
      }
      for outcome in outcomes
  ]
  statuses = {task["status"] for task in tasks}
  if failure_record.STATUS_FAILED in statuses:
    status = failure_record.STATUS_FAILED
  elif _STATUS_BUSY in statuses:
    status = _STATUS_BUSY
  else:
    status = _STATUS_SUCCEEDED
  failure_record.write_run_record(
      config.output_dir,
      status=status,
      tasks=tasks,
      started=started,
      finished=time.time(),
  )


def _chips_for_task(
    task: _Task, broker: chip_broker.ChipBroker, config: XLoopConfig
) -> int:
  """Returns how many chips the task leases: enough for its declared mesh.

  Args:
    task: The task.
    broker: The broker of this host.
    config: The run configuration.

  Returns:
    The chip count.

  Raises:
    ValueError: If the mesh does not fit the chips of this host, or of all
      hosts in multi-host mode.
  """
  return _lease_width(
      multihost_lib.mesh_device_count(_task_mesh(task)),
      broker,
      multihost=config.multihost,
      num_processes=config.num_processes or 1,
  )


def _lease_width(
    mesh_devices: int,
    broker: chip_broker.ChipBroker,
    *,
    multihost: bool,
    num_processes: int,
) -> int:
  """Returns how many chips of this host a mesh needs.

  Args:
    mesh_devices: The devices of the mesh (`multihost_lib.mesh_device_count`).
    broker: The broker of this host.
    multihost: Whether the mesh spans every host of a multi-host run.
    num_processes: The hosts of the run, 1 for a single-host run.

  Returns:
    The chip count (`multihost_lib.chips_to_lease`).

  Raises:
    ValueError: If the mesh does not fit the chips of this host, or of all
      hosts in multi-host mode.
  """
  return multihost_lib.chips_to_lease(
      mesh_devices,
      max((chip.devices_per_chip for chip in broker.chips), default=1),
      broker.capacity,
      multihost=multihost,
      num_processes=num_processes,
  )


def _lease_env(
    claim: chip_broker.Lease, n_chips: int, config: XLoopConfig
) -> dict[str, str | None]:
  """Returns the variables that pin a task's children to its lease.

  The variables include `XLOOP_LEASE_FDS`, which names the lease's lock
  descriptors. The worker passes those descriptors on to every child it
  starts (`chip_broker.inherited_lease_fds`), so that the chips stay leased
  while any child runs.

  Args:
    claim: The lease.
    n_chips: The chips the task asked for.
    config: The run configuration.

  Returns:
    The variables. A None value removes the variable.
  """
  env = claim.env()
  indices = []
  for chip in claim.chips:
    device_indices = getattr(chip, "device_indices", ())
    if device_indices:
      # The broker's device ordinals, in the order of the device paths.
      indices.extend(str(index) for index in device_indices)
      continue
    first = chip.index * chip.devices_per_chip
    indices.extend(str(first + core) for core in range(chip.devices_per_chip))
  if len(indices) > 1:
    # One index per device of the lease, for a PyTorch task that runs one
    # process per device.
    env[xloop_worker_lib.LEASE_DEVICE_INDICES_ENV] = ",".join(indices)
    env[xloop_worker_lib.LEASE_DEVICES_PER_CHIP_ENV] = str(
        max((chip.devices_per_chip for chip in claim.chips), default=1)
    )
  if config.multihost:
    return multihost_lib.multihost_lease_env(env)
  if n_chips > 1:
    return multihost_lib.whole_host_lease_env(env)
  return env


def _multihost_session(config: XLoopConfig) -> Any:
  """Starts the multi-host session of a run: cluster and rendezvous.

  Args:
    config: The run configuration, with `multihost` set.

  Returns:
    The `multihost_lib.MultihostSession`, after every host joined. Close it
    when the run ends.

  Raises:
    multihost_lib.MultihostError: If the cluster cannot be resolved, the
      output URI is missing, or not every host joined in time.
  """
  session = multihost_lib.MultihostSession.from_options(
      config.output_uri,
      coordinator_address=config.coordinator_address,
      process_id=config.process_id,
      num_processes=config.num_processes,
      run_id=config.multihost_run_id or "xloop",
  )
  try:
    session.join(multihost_lib.join_timeout_sec(config.lease_timeout_sec))
  except BaseException as e:
    # A host that joined later gets this abort at once, instead of waiting
    # at its next rendezvous. Closing the service frees the control port.
    session.abort(f"{type(e).__name__}: {e}")
    session.close()
    raise
  return session


def _run_multihost_task(
    index: int,
    task: _Task,
    config: XLoopConfig,
    broker: chip_broker.ChipBroker | None,
    session: Any,
) -> _Outcome:
  """Runs one task of a multi-host run, with every chip of every host.

  Args:
    index: The position of the task, the same on every host.
    task: The task.
    config: The run configuration.
    broker: The chip broker of this host, or None.
    session: The `multihost_lib.MultihostSession`.

  Returns:
    The outcome: `BUSY` on every host if one host got no chips in time.
  """
  if broker is None:
    return _run_task(task, config, {}, session)
  mesh_devices = multihost_lib.mesh_device_count(_task_mesh(task))
  if mesh_devices <= 1:
    return _Outcome(
        task,
        _failed_result(
            "USER_ERROR: a multi-host run needs InputGenerationConfig.mesh"
            " over the devices of every host"
        ),
    )
  try:
    width = _lease_width(
        mesh_devices,
        broker,
        multihost=True,
        num_processes=session.cluster.num_processes,
    )
  except ValueError as e:
    # Every host computes the same error from the same item, so no host
    # waits for a lease that the others never take.
    return _Outcome(task, _failed_result(f"USER_ERROR: {e}"))

  def acquire(timeout_sec: float) -> chip_broker.Lease:
    return broker.acquire(n_chips=width, timeout_sec=timeout_sec)

  try:
    with session.group_lease(
        acquire, config.lease_timeout_sec, f"task{index}"
    ) as claim:
      outcome = _run_task(
          task, config, _lease_env(claim, width, config), session
      )
      _record_lease(outcome.result, claim)
      return outcome
  except multihost_lib.GroupBusyError as e:
    return _Outcome(
        task,
        _failed_result(str(e), xloop_item_pb2.CodeStatus.BUSY),
        busy=e.to_dict(),
    )


def _task_mesh(task: _Task) -> xloop_item_pb2.MeshSpec | None:
  """Returns the `MeshSpec` of a task's config, or None if it has none."""
  generation = task.item.input_generation_configs[task.config_name]
  return generation.mesh if generation.HasField("mesh") else None


def _run_concurrently(
    tasks: _Sequence[_Task],
    config: XLoopConfig,
    broker: chip_broker.ChipBroker | None,
    session: Any = None,
) -> list[_Outcome]:
  """Runs tasks across the available chips.

  In a multi-host run, the tasks run one at a time, in the same order on
  every host, and each holds every chip of every host (`group_lease`).

  Args:
    tasks: The tasks.
    config: The run configuration.
    broker: The chip broker of this host, or None.
    session: The `multihost_lib.MultihostSession`, or None.

  Returns:
    One outcome per task, in task order.
  """
  if session is not None:
    return [
        _run_multihost_task(index, task, config, broker, session)
        for index, task in enumerate(tasks)
    ]
  widths: dict[int, int | str] = {}
  if broker is not None:
    for index, task in enumerate(tasks):
      try:
        widths[index] = _chips_for_task(task, broker, config)
      except ValueError as e:
        widths[index] = f"USER_ERROR: {e}"
  if config.in_process:
    # One process can hold one framework client: tasks run one at a time, on
    # the devices the framework loaded on.
    return _run_in_process_pinned(tasks, config, broker, widths)
  cap = config.max_local_workers or _chip_count_from_topology(
      config.tpu_topology
  )
  if broker is None:
    max_workers = cap or 1
  else:
    # A task that leases N chips holds N of them, so fewer tasks fit at once.
    widest = max((w for w in widths.values() if isinstance(w, int)), default=1)
    max_workers = max(1, min(broker.capacity, cap or broker.capacity) // widest)
  max_workers = max(1, min(max_workers, len(tasks)))

  def run_one(index: int, task: _Task) -> _Outcome:
    if broker is None:
      return _run_task(task, config, {})
    width = widths.get(index, 1)
    if isinstance(width, str):
      return _Outcome(task, _failed_result(width))
    try:
      with broker.lease(
          n_chips=width, timeout_sec=config.lease_timeout_sec, on_wait=_log_wait
      ) as claim:
        logger.info(
            "lease %s on chip(s) %s for %s",
            claim.lease_id,
            claim.resource_id,
            task.output_dir,
        )
        env = _lease_env(claim, width, config)
        outcome = _run_task(task, config, env)
        _record_lease(outcome.result, claim)
        return outcome
    except chip_broker.NoCapacityError as e:
      return _Outcome(
          task,
          _failed_result(str(e), xloop_item_pb2.CodeStatus.BUSY),
          busy=e.to_dict(),
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      # One task's failure must not drop the other tasks' results.
      logger.exception("task %s failed", task.output_dir)
      return _Outcome(task, _failed_result(str(e)))

  if max_workers == 1:
    return [run_one(index, task) for index, task in enumerate(tasks)]

  with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    return list(pool.map(run_one, range(len(tasks)), tasks))


def _log_wait(position: int, capacity: int) -> None:
  """Logs a wait for a chip, so a queued run differs from a hung one."""
  logger.info(
      "waiting for a chip: position %d of %d in use", position, capacity
  )
