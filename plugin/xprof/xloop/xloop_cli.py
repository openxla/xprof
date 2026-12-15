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
"""The `xloop` command-line interface.

A separate binary from `xprof`, because the two have different jobs and
different dependencies: `xprof` reads profiles that some other process
produced and must stay installable without a JAX toolchain, while `xloop`
runs the workload itself and needs JAX and an attached accelerator.

The two compose through the filesystem. `xloop run` writes ordinary XProf
log directories, so the analyses apply directly to its output:

    xloop run --item_path=kernels.json --output_dir=/tmp/run
    xprof get_kernel_stats --logdir=/tmp/run/<item>/<config>/custom_profile

The functions below return plain JSON-serializable structures and are also
the programmatic API; `main` only adds argument parsing, prints each result
as JSON on stdout, and formats errors.
"""

from __future__ import annotations

import ast
import collections.abc
import contextlib
import dataclasses
import functools
import importlib
import inspect
import json
import keyword
import logging
import math
import os
import platform
import re
import signal
import sys
import threading
import traceback
import types
from typing import Any

import fire

from xprof import version
from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import chip_broker
from xprof.xloop import compare_lib
from xprof.xloop import doctor_lib
from xprof.xloop import dump_lib
from xprof.xloop import env_lib
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import multihost_lib
from xprof.xloop import sink_lib
from xprof.xloop import sqnr_report_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop import xloop_lib
from xprof.xloop import xloop_worker_lib

_Sequence = collections.abc.Sequence
_Mapping = collections.abc.Mapping

# Values of the `status` key of `xloop_run`. BUSY means that at least one task
# got no chip before the lease timeout, so it did not run.
_STATUS_OK = "OK"
_STATUS_BUSY = "BUSY"
# The `status` of `xloop_validate` when at least one item has an error.
_STATUS_INVALID = "INVALID"
# The `upload` status of a host that is not process 0 of a multi-host run.
_STATUS_SKIPPED = "SKIPPED"

_TIMING_MODES = ("module", "window")

_KERNEL_TYPES = types.MappingProxyType({
    "jax": xloop_item_pb2.KernelType.JAX,
    "torch": xloop_item_pb2.KernelType.TORCH,
})

# Exit codes and reasons of the error contract, shared with `xprof`.
_EXIT_INTERNAL_ERROR = 1
_EXIT_USAGE_ERROR = 2
_EXIT_PATH_ERROR = 3
_EXIT_INVALID_VALUE = 4
# A host that cannot run the item as set up, with a fix the user applies. Not
# used by `xprof`, whose code 5 is an RPC error.
_EXIT_USER_ERROR = 6

# What each role's code must define, and what an input-generation module must
# define, per kernel type.
_MODEL_ENTRY_POINTS = ("get_model_identifier",)
_INPUT_ENTRY_POINTS = types.MappingProxyType({
    xloop_item_pb2.KernelType.JAX: ("get_input_generator",),
    xloop_item_pb2.KernelType.TORCH: ("get_input_generator", "get_inputs"),
})
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Where a service stages the goldens of a baseline record, by SHA-256, under
# the output directory. The parent moves them into memory before any child
# starts (`_seal_staged_goldens`).
_STAGED_GOLDENS_DIR = ("engine_inputs", "goldens")

# The memory files of the staged goldens. They stay open for the life of the
# process, so that their `/proc/self/fd` paths stay valid.
_GOLDEN_FDS: list[int] = []

# The config that `--input_generation_code` creates in an item without one.
_DEFAULT_CONFIG_NAME = "default"


def _as_csv_list(value: str | _Sequence[str], flag: str) -> list[str]:
  """Splits a comma-separated flag value into its non-empty parts.

  Fire parses an unquoted `a,b` as a tuple, so a value documented as a comma
  list can arrive as a string, a tuple or a list.

  Args:
    value: A comma-separated string, or a sequence of strings.
    flag: The flag's name, for the error message.

  Returns:
    The stripped, non-empty parts, in order.

  Raises:
    ValueError: If `value` is not a string or a list or tuple of strings, for
      example a number from a Python caller.
  """
  if isinstance(value, (list, tuple)) and all(
      isinstance(part, str) for part in value
  ):
    value = ",".join(value)
  if not isinstance(value, str):
    raise ValueError(
        f"--{flag} must be a comma-separated list of names, got {value!r}"
    )
  return [part.strip() for part in value.split(",") if part.strip()]


_FlagValues = str | _Sequence[str] | None


def _as_list(value: _FlagValues) -> list[str]:
  """Returns a repeatable flag's values as a list of strings.

  `normalize_argv` passes a repeatable flag to Fire as a list with one entry
  per occurrence. A string is one value. It is never split at commas, so a
  value such as `LIST=a,b` or a path with a comma stays whole.

  Args:
    value: None, one value, or a sequence of values.

  Returns:
    The non-blank values, in order.
  """
  if value is None:
    return []
  if isinstance(value, str):
    value = [value]
  return [str(part) for part in value if str(part).strip()]


def _key_value_pairs(values: _FlagValues, flag: str) -> dict[str, str]:
  """Parses `key=value` flag values into a dictionary.

  Args:
    values: The flag's values, as accepted by `_as_list`.
    flag: The flag name, for error messages.

  Returns:
    The pairs, in order. A repeated key keeps its last value. Values are kept
    as given, with no whitespace removed.

  Raises:
    ValueError: If a value has no `=` or an empty key.
  """
  pairs: dict[str, str] = {}
  for entry in _as_list(values):
    key, sep, value = entry.partition("=")
    if not sep or not key.strip():
      raise ValueError(f"--{flag} expects key=value, got {entry!r}")
    pairs[key.strip()] = value
  return pairs


def _require_int(flag: str, value: Any, minimum: int | None = None) -> None:
  """Checks that a flag holds an integer of at least `minimum`.

  Args:
    flag: The flag name, for error messages.
    value: The flag value.
    minimum: The smallest allowed value. None allows any integer.

  Raises:
    ValueError: If the value is not an integer or is below `minimum`.
  """
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"--{flag} must be an integer, got {value!r}")
  if minimum is not None and value < minimum:
    raise ValueError(f"--{flag} must be at least {minimum}, got {value}")


def _require_seconds(flag: str, value: Any, allow_zero: bool) -> None:
  """Checks that a flag holds a finite, non-negative number of seconds.

  Args:
    flag: The flag name, for error messages.
    value: The flag value.
    allow_zero: Whether zero is allowed.

  Raises:
    ValueError: If the value is not a number, is NaN or infinite, is negative,
      or is zero when `allow_zero` is false.
  """
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"--{flag} must be a number of seconds, got {value!r}")
  if not math.isfinite(value):
    raise ValueError(f"--{flag} must be finite, got {value}")
  if value < 0 or (value == 0 and not allow_zero):
    bound = "zero or more" if allow_zero else "positive"
    raise ValueError(f"--{flag} must be {bound}, got {value}")


def _require_fraction(flag: str, value: Any) -> None:
  """Checks that a flag holds a finite number above 0 and at most 1.

  Args:
    flag: The flag name, for error messages.
    value: The flag value.

  Raises:
    ValueError: If the value is not a number, is NaN or infinite, or is
      outside (0, 1].
  """
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"--{flag} must be a number, got {value!r}")
  if not (math.isfinite(value) and 0 < value <= 1):
    raise ValueError(
        f"--{flag} must be a finite number above 0 and at most 1, got {value}"
    )


def _selected_roles(roles: str | _Sequence[str]) -> list[str]:
  """Parses and checks `--roles`.

  Args:
    roles: A comma-separated string, or a sequence of role names.

  Returns:
    The role names, in order.

  Raises:
    ValueError: If no role is named, a role is unknown, or a role is named more
      than once.
  """
  selected = _as_csv_list(roles, "roles")
  if not selected:
    raise ValueError(
        f"--roles must name at least one of {list(input_utils.ROLES)}"
    )
  unknown = [r for r in selected if r not in input_utils.ROLES]
  if unknown:
    raise ValueError(
        f"unknown role(s) {unknown}; expected any of {list(input_utils.ROLES)}"
    )
  repeated = sorted({r for r in selected if selected.count(r) > 1})
  if repeated:
    raise ValueError(f"--roles names {repeated} more than once")
  return selected


def _check_run_numbers(
    *,
    num_executions: Any,
    num_warmups: Any,
    seed: Any,
    num_blocks: Any,
    lease_timeout_sec: Any,
    max_local_workers: Any,
    worker_timeout_sec: Any,
    block_warmups: Any,
) -> None:
  """Checks the numeric flags of `xloop run`.

  Args:
    num_executions: Must be a positive integer.
    num_warmups: Must be a non-negative integer.
    seed: Must be an integer.
    num_blocks: Must be a positive integer.
    lease_timeout_sec: Must be a finite number, zero or more.
    max_local_workers: None, or a positive integer.
    worker_timeout_sec: Must be a finite, positive number.
    block_warmups: None, or an integer from 0 to `num_warmups`.

  Raises:
    ValueError: If a value is out of its range or has the wrong type.
  """
  _require_int("num_executions", num_executions, minimum=1)
  _require_int("num_warmups", num_warmups, minimum=0)
  _require_int("seed", seed)
  _require_int("num_blocks", num_blocks, minimum=1)
  if max_local_workers is not None:
    _require_int("max_local_workers", max_local_workers, minimum=1)
  if block_warmups is not None:
    _require_int("block_warmups", block_warmups)
    if not 0 <= block_warmups <= num_warmups:
      raise ValueError(
          f"--block_warmups must be between 0 and --num_warmups={num_warmups},"
          f" got {block_warmups}"
      )
  _require_seconds("lease_timeout_sec", lease_timeout_sec, allow_zero=True)
  _require_seconds("worker_timeout_sec", worker_timeout_sec, allow_zero=False)


def _role_paths(values: _FlagValues) -> dict[str, str]:
  """Parses `--role_path role=dir` values and checks each role and dir.

  Args:
    values: The flag's values.

  Returns:
    Absolute directory per role.

  Raises:
    ValueError: If a role is unknown.
    FileNotFoundError: If a directory does not exist.
  """
  paths = _key_value_pairs(values, "role_path")
  out: dict[str, str] = {}
  for role, path in paths.items():
    if role not in input_utils.ROLES:
      raise ValueError(
          f"--role_path names unknown role {role!r}. Expected any of"
          f" {list(input_utils.ROLES)}"
      )
    if not os.path.isdir(path):
      raise FileNotFoundError(f"--role_path {role}={path}: not a directory")
    out[role] = os.path.abspath(path)
  return out


def _check_multihost_flags(
    multihost: bool,
    coordinator_address: str,
    process_id: int | None,
    num_processes: int | None,
) -> None:
  """Checks that the explicit multi-host flags are consistent.

  Args:
    multihost: Whether multi-host mode is on.
    coordinator_address: `host:port` of process 0, or empty to take it from the
      platform environment.
    process_id: This process's rank, or None to take it from the platform.
    num_processes: Number of processes, or None to take it from the platform.

  Raises:
    ValueError: If the flags are inconsistent.
  """
  explicit = (
      coordinator_address or process_id is not None or num_processes is not None
  )
  if explicit and not multihost:
    raise ValueError(
        "--coordinator_address, --process_id and --num_processes need"
        " --multihost"
    )
  if (process_id is None) != (num_processes is None):
    raise ValueError("set both --process_id and --num_processes, or neither")
  if num_processes is not None:
    _require_int("num_processes", num_processes, minimum=1)
  if process_id is not None:
    _require_int("process_id", process_id)
    if not 0 <= process_id < (num_processes or 0):
      raise ValueError(
          f"--process_id={process_id} is not in [0, {num_processes})"
      )
  if coordinator_address and ":" not in coordinator_address:
    raise ValueError(
        f"--coordinator_address must be host:port, got {coordinator_address!r}"
    )


def _dump_options(
    dump_dir: str, *, layers: str | _Sequence[str], **options: Any
) -> dump_lib.DumpOptions | None:
  """Builds the compiler dump options of `xloop run`.

  Args:
    dump_dir: The `--dump_dir` flag.
    layers: The `--dump_layers` flag, comma-separated or a sequence.
    **options: The other `--dump_*` flags, by `dump_lib.DumpOptions` field.

  Returns:
    The options, or None when there is no dump directory.

  Raises:
    ValueError: If a dump flag is set without `--dump_dir`, no layer or an
      unknown layer is named, or a filter value holds whitespace.
  """
  layer_names = frozenset(_as_csv_list(layers, "dump_layers"))
  if not dump_dir:
    changed = sorted(name for name, value in options.items() if value)
    if layer_names != dump_lib.ALL_LAYERS:
      changed.insert(0, "layers")
    if changed:
      flags_given = ", ".join(f"--dump_{name}" for name in changed)
      raise ValueError(f"{flags_given} need --dump_dir")
    return None
  if not layer_names:
    raise ValueError(
        f"--dump_layers must name at least one of {sorted(dump_lib.ALL_LAYERS)}"
    )
  return dump_lib.DumpOptions(layers=layer_names, **options)


def _load_items(item_path: str) -> list[xloop_item_pb2.XLoopItem]:
  """Loads an items file, and reports a missing file as a path error.

  Args:
    item_path: The items file.

  Returns:
    The items, in file order.

  Raises:
    FileNotFoundError: If the file does not exist.
    input_utils.InputError: If the file cannot be parsed.
  """
  if not os.path.exists(item_path):
    raise FileNotFoundError(f"no such items file: {item_path}")
  return input_utils.load_input_items(item_path)


def _host_prep_items(
    items: _Sequence[xloop_item_pb2.XLoopItem], host_inputs_item_path: str
) -> _Mapping[int, xloop_item_pb2.XLoopItem]:
  """Loads the JAX item that makes the host inputs of each run item.

  Args:
    items: The run's items.
    host_inputs_item_path: The `--host_inputs_item_path` file, or "".

  Returns:
    The JAX item of each run item, by item index. Empty without a file.

  Raises:
    UsageError: If the file has another number of items, or one is not a JAX
      item or lacks a config of its run item.
  """
  if not host_inputs_item_path:
    return {}
  prep_items = _load_items(host_inputs_item_path)
  if len(prep_items) != len(items):
    raise UsageError(
        f"--host_inputs_item_path has {len(prep_items)} items for a run of"
        f" {len(items)}; give one per run item, in the same order"
    )
  for index, (item, prep) in enumerate(zip(items, prep_items, strict=True)):
    missing = set(item.input_generation_configs) - set(
        prep.input_generation_configs
    )
    if prep.kernel_type == xloop_item_pb2.KernelType.TORCH:
      raise UsageError(
          f"--host_inputs_item_path item {index} is a PyTorch item: host-made"
          " inputs need a JAX item"
      )
    if missing:
      raise UsageError(
          f"--host_inputs_item_path item {index} lacks the configs"
          f" {sorted(missing)} of its run item"
      )
  return dict(enumerate(prep_items))


def _read_code_overrides(**paths: str) -> dict[str, str]:
  """Reads the code files given to `xloop run`, by item field name.

  Args:
    **paths: A source file per code field. An empty path is skipped.

  Returns:
    The source text per field that has a file.

  Raises:
    OSError: If a file cannot be read.
  """
  sources: dict[str, str] = {}
  for field, path in paths.items():
    if path:
      with open(path, encoding="utf-8") as f:
        sources[field] = f.read()
  return sources


def _apply_code_overrides(
    items: _Sequence[xloop_item_pb2.XLoopItem], sources: _Mapping[str, str]
) -> None:
  """Replaces code fields of every item, in place.

  Args:
    items: The items to change.
    sources: The new source per field: `reference_code`, `custom_code`,
      `optimized_code` or `input_generation_code`. The last one replaces the
      code of every input-generation config, and adds a `default` config to an
      item that has none.
  """
  for item in items:
    if "reference_code" in sources:
      item.reference_code = sources["reference_code"]
    if "custom_code" in sources:
      item.custom_code = sources["custom_code"]
    if "optimized_code" in sources:
      item.optimized_code = sources["optimized_code"]
    if "input_generation_code" in sources:
      configs = item.input_generation_configs
      if not configs:
        configs[_DEFAULT_CONFIG_NAME].name = _DEFAULT_CONFIG_NAME
      for config in configs.values():
        config.input_generation_code = sources["input_generation_code"]


def _kill_workers_and_exit(signum: int, frame: Any) -> None:
  """Kills the workers' process groups, then ends this process by `signum`.

  A worker's own children are in its process group, so they go too and
  cannot keep a chip lease. This process then ends by the signal, and the
  kernel closes its descriptors, which releases the `flock`s of its leases.
  The handler only calls `os` functions, so it is safe at any point.

  Args:
    signum: The signal.
    frame: Not used.
  """
  del frame
  xloop_worker_lib.kill_active_children()
  signal.signal(signum, signal.SIG_DFL)
  os.kill(os.getpid(), signum)


@contextlib.contextmanager
def _workers_killed_on_sigterm() -> collections.abc.Iterator[None]:
  """Installs `_kill_workers_and_exit` for SIGTERM during the block.

  Python handles signals on the main thread only, so on another thread, such
  as a caller that runs `xloop_run` in a thread, this does nothing.

  Yields:
    Nothing.
  """
  if threading.current_thread() is not threading.main_thread():
    yield
    return
  previous = signal.signal(signal.SIGTERM, _kill_workers_and_exit)
  try:
    yield
  finally:
    signal.signal(signal.SIGTERM, previous)


def xloop_run(
    item_path: str = "",
    output_dir: str = "",
    num_executions: int = 10,
    num_warmups: int = 3,
    seed: int = 0,
    roles: str | _Sequence[str] | None = None,
    num_blocks: int = 2,
    xparity_ulp: bool | None = None,
    xparity: bool | None = None,
    xparity_sqnr: bool = False,
    xparity_sqnr_min_db: str | None = None,
    xparity_sqnr_enforce: bool | None = None,
    xparity_sqnr_strict: bool = True,
    min_sqnr_db: str | None = None,
    correctness_checks: str | _Sequence[str] | None = None,
    max_ulp: int | None = None,
    sampled_check_elements: int | None = None,
    lease_timeout_sec: float = xloop_lib.DEFAULT_LEASE_TIMEOUT_SEC,
    tpu_topology: str = "",
    max_local_workers: int | None = None,
    first_config_only: bool = False,
    detailed_summary: bool = False,
    use_chip_broker: bool = True,
    in_process: bool = False,
    verbose: bool = False,
    timing_mode: str = "",
    output_uri: str = "",
    multihost: bool = False,
    coordinator_address: str = "",
    process_id: int | None = None,
    num_processes: int | None = None,
    role_path: str | _Sequence[str] | None = None,
    worker_timeout_sec: float = xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC,
    dump_dir: str = "",
    llo_debug_info: bool = False,
    skip_env_check: bool = False,
    block_warmups: int | None = None,
    warm_input_cache: bool = True,
    multihost_run_id: str = "",
    reference_code: str = "",
    custom_code: str = "",
    optimized_code: str = "",
    input_generation_code: str = "",
    dump_layers: str | _Sequence[str] = "hlo,llo,mosaic",
    dump_hlo_as_text: bool = False,
    dump_hlo_as_proto: bool = False,
    dump_hlo_pass_re: str = "",
    dump_llo_use_subdirectories: bool = False,
    dump_llo_filter: str = "",
    dump_llo_pass_label_regex: str = "",
    dump_llo_only_matching_hlo: str = "",
    dump_llo_category_filter: str = "",
    dump_mosaic_debug_info: bool = False,
    enable_llo_analysis: bool = False,
    one_tensor_core: bool = False,
    scope_measurements: _FlagValues = None,
    all_scopes_min_fraction: float | None = None,
    request: str = "",
    policy: str = "",
    kernel_result_path: str = "",
    host_inputs: bool = False,
    host_inputs_item_path: str = "",
) -> dict[str, Any]:
  """Benchmarks JAX functions, PyTorch modules or Pallas kernels.

  Each implementation is compiled, warmed up and timed in its own process,
  pinned to its own accelerators. Every implementation sees byte-identical
  inputs, so outputs are directly comparable; results include a correctness
  verdict against the reference.

  The trace directory each implementation writes is a valid `xprof` log
  directory. To go deeper, point the analysis tools at it:
  `get_kernel_stats` for per-kernel device time, `get_roofline_model` for
  compute- versus bandwidth-boundness, `verify_numerical_parity` for a
  ULP-level correctness audit.

  Args:
    item_path: Path to a `.json`, `.jsonl`, `.txtpb` or `.pb` file holding one
      or more `XLoopItem`s. Leave it empty with `request`.
    output_dir: Root directory for traces, results and the output items file.
      Required.
    num_executions: Timed iterations per implementation. Must be positive.
    num_warmups: Untimed iterations run first, to force compilation and settle
      caches. Zero or more.
    seed: Input-generation seed. Fixed by default so runs are comparable.
    roles: Comma-separated implementations to run, from `reference`, `custom`,
      `optimized`, each named once. A list or tuple of names is also accepted.
      Unset runs all three, or with `request` the roles of the policy's basis:
      `reference,custom` for REFERENCE, also `optimized` for OPTIMIZED, and
      `custom` for BASELINE_RECORD.
    num_blocks: Timed blocks per implementation when more than one runs. The
      blocks alternate (A B B A for two), so a drift of the device over time
      does not favor one implementation. Must be positive.
    xparity_ulp: Also report how far each implementation's outputs are from the
      reference outputs, in ULPs: the largest and median distance, NaN and
      infinity counts, and the worst element. For information only: the item's
      `atol` and `rtol` still decide `correct`.
    xparity: Deprecated name of `xparity_ulp`, kept so that older callers work.
      A different value from `xparity_ulp` is a usage error.
    xparity_sqnr: Also report the SQNR of each output leaf against the reference
      with xparity's checks, report only: it does not change `correct`.
    xparity_sqnr_min_db: The SQNR floor: `auto` (the default) for the floor of
      each leaf's dtype, or a positive dB value.
    xparity_sqnr_enforce: Make a sample whose SQNR report fails a mismatch.
      Turns the report on and checks every sample's full outputs.
    xparity_sqnr_strict: Run xparity's checks beyond the floor, for skipped
      blocks, spikes and other noise that the floor misses. False checks the
      floor only.
    min_sqnr_db: Short form of `xparity_sqnr_min_db` plus
      `xparity_sqnr_enforce`: `auto` or a dB value. Not with
      `xparity_sqnr_min_db` or `xparity_sqnr_enforce=False`. Without any SQNR
      flag, a non-empty `$XLOOP_MIN_SQNR_DB` sets an enforced floor the same
      way.
    correctness_checks: The numeric checks that decide whether float outputs
      match: any of `allclose`, `ulp` and `sqnr`, comma-separated or as a list.
        Every check must pass. It replaces the item's `CORRECTNESS`. Unset uses
        the item's set, else `allclose`. The exact checks (shapes, dtypes,
        integer, bool and key equality, NaN and infinity places) always run. A
        flag or variable that enforces SQNR needs `sqnr` in the set, and
        `max_ulp` needs `ulp`.
    max_ulp: The ULP limit of the `ulp` check for float outputs, in place of the
      item's `MAX_ULP` and of xparity's contract of each dtype. Without
      `correctness_checks`, it adds `ulp` to the item's set.
    sampled_check_elements: Opt-in for very large outputs: the `ulp` check
      measures a strided sample of at most this many elements of each sample's
      outputs, and at least one element of each leaf, in place of every element.
      The parent picks where the stride starts after the code under test has
      exited, and the report declares the sample. Unset (the default) measures
      every element. It has no effect on a task without `ulp`, and the
      `allclose` and `sqnr` checks still measure every element.
    lease_timeout_sec: How long each worker waits for a free chip, in seconds.
      Finite, zero or more. A task that gets none in this time is not run. It is
      reported under `busy`, and the run's `status` is `BUSY`.
    tpu_topology: Requested accelerator shape, e.g. `2x4`. Only the chip count
      is used, as a cap on concurrent workers when `max_local_workers` is not
      set.
    max_local_workers: Cap on concurrent workers in this run, positive when set.
      Defaults to the number of leasable chips. It does not choose the chips:
      each task leases any free chip on the host.
    first_config_only: Run only each item's first input-generation config.
    detailed_summary: Include per-sample timings in the returned summary.
    use_chip_broker: Lease a chip per worker. Disable only if something else
      already assigns devices.
    in_process: Run in this process without isolation. Forces serial execution;
      intended for debugging a single kernel.
    verbose: Stream worker output instead of capturing it. The output goes to
      stderr, so that stdout holds only the JSON result.
    timing_mode: How a sample's device time is read from the trace. `module`
      sums the benchmarked XLA module. `window` sums everything between the
      engine's separator ops, so it also counts a function that compiles to
      several modules. Empty (the default) is `module`, except for PyTorch items
      and items with a `skip_jit` role, which are timed in `window` mode.
      PyTorch items support only `window`, so `module` with a PyTorch item is a
      usage error.
    output_uri: Where to copy the run directory when the run ends: a
      `gs://bucket/prefix` URI or a local or mounted directory. With
      `multihost`, every host also writes its traces there, so that process 0
      can read them. Only process 0 copies the run directory, because only it
      holds the results. The other hosts report the copy as `SKIPPED`.
    multihost: Run one item across every host of a multi-host slice or of
      several slices. Start the same command on every host.
    coordinator_address: `host:port` of process 0. Empty means: take it from the
      platform's environment.
    process_id: This host's rank. Set it with `num_processes`, or neither.
    num_processes: Number of hosts in the run.
    role_path: Trusted import directories per role, as `role=dir`. Repeat the
      flag for several roles. They come from the caller, never from the item.
    worker_timeout_sec: How long one worker may run before it is killed and its
      task reported as `TIMEOUT`, in seconds. Finite and positive.
    dump_dir: Write compiler dumps under this directory: HLO, the TPU low-level
      program and Mosaic, in one subdirectory per task.
    llo_debug_info: Register low-level program debug info with the profiler, so
      the trace can map device time to bundles. Costs compile time.
    skip_env_check: Do not check the host before the run. By default, on a
      Compute Engine VM with TPU chips, the run stops before it starts any
      worker if the TPU metadata (`accelerator-type`, `tpu-env`) is missing,
      because the TPU runtime then waits for it without end.
    block_warmups: Warmup samples that a role's later blocks run before their
      rewarm samples. Unset uses the engine default (2, or `num_warmups` if that
      is smaller). The first block of a role always runs all `num_warmups`.
    warm_input_cache: Compile a JAX item's input-generation programs once per
      task, in a child that runs only the input-generation code, and copy them
      into each role's compile cache.
    multihost_run_id: A name for a multi-host run, the same on every host. It
      keeps apart the traces of runs that share `output_uri`. Needs `multihost`.
      Empty uses a default name.
    reference_code: A source file that replaces the reference code of every
      loaded item. The item's auxiliary modules stay as they are.
    custom_code: A source file that replaces the custom code of every item.
    optimized_code: A source file that replaces the optimized code of every
      item.
    input_generation_code: A source file that replaces the input-generation code
      of every config of every item. An item without a config gets one named
      `default`.
    dump_layers: Compiler layers to dump with `dump_dir`, comma-separated, from
      `hlo`, `llo` (the TPU low-level program) and `mosaic`.
    dump_hlo_as_text: With `dump_dir`, dump HLO as text.
    dump_hlo_as_proto: With `dump_dir`, dump HLO as protos.
    dump_hlo_pass_re: With `dump_dir`, also dump HLO after the compiler passes
      that match this regular expression.
    dump_llo_use_subdirectories: With `dump_dir`, put each low-level dump in a
      subdirectory named after its module.
    dump_llo_filter: With `dump_dir`, dump the low-level program only of the
      modules that match this value.
    dump_llo_pass_label_regex: With `dump_dir`, the low-level passes to dump, by
      label.
    dump_llo_only_matching_hlo: With `dump_dir`, dump only the low-level code of
      the HLO that matches this value.
    dump_llo_category_filter: With `dump_dir`, comma-separated low-level dump
      categories to produce.
    dump_mosaic_debug_info: With `dump_dir`, add debug info to Mosaic dumps and
      source annotations to the low-level code of Mosaic kernels.
    enable_llo_analysis: Set the compiler flags that low-level analysis tools
      need in each worker, such as debug info for the profiler.
    one_tensor_core: On chips with two TensorCores per chip, check that each
      implementation ran on one TensorCore only. This does not pin the role to a
      TensorCore: a role whose trace shows work on another one fails.
    scope_measurements: A named scope to time in the trace of each
      implementation: a framework name scope name, or `re:` and a regular
        expression that matches whole names. Repeat the flag for several scopes.
    all_scopes_min_fraction: Also time every named scope under the item's own
      scope that is open for at least this fraction of it, for example `0.01`. A
      finite number above 0 and at most 1. Unset times no extra scopes.
    request: An `XLoopRequest` in proto3 JSON. It names the pinned item file,
      the candidate source file and the scoring policy, each by a local path or
      `file://` URI and a SHA-256, which the run checks. It replaces `item_path`
      and the code flags.
    policy: A `ScoringPolicy` textproto. It replaces the request's policy. Its
      sample bounds set the paired samples (at least `min_pairs`, more blocks
      until the interval is narrow enough or `max_pairs` is reached) and the
      warmups of each later block. Its timeout replaces `worker_timeout_sec`. A
      ULP gate turns on `xparity_ulp`, the single-core gate `one_tensor_core`,
      and an SQNR gate an enforced, strict SQNR report at the gate's floor.
      Without a policy these flags apply unchanged.
    kernel_result_path: Where to write the `KernelResult` of a run of one item.
      Empty writes `kernel_result.json` in `output_dir`. A run of several items
      writes one per item, in each item's directory.
    host_inputs: Make every sample's inputs on the host, in a CPU process, and
      give every implementation the same host arrays. Their digest is then the
      same on every platform, each candidate's error against a float64 run of
      the reference is measured, and each implementation's outputs are kept as
      `outputs_<role>.npz`, the goldens' format. JAX items only. An item with a
      `baseline_uri` always runs this way, and is also compared with the
      baseline's goldens and times.
    host_inputs_item_path: An items file of JAX items, one per item of the run,
      in the same order. Each one's input generation and reference make the
      host-made inputs and the float64 oracle of its run item, which then runs
      as with `host_inputs`, a PyTorch item too. Run a baseline kernel this way,
      for example a CUDA kernel in the custom role of a PyTorch item, on the
      inputs of the JAX item that will grade its port, then write its record
      with `xloop capture`.

  Returns:
    A dictionary with `status` (`OK`, or `BUSY` when a task got no chip before
    the lease timeout), the rendered `summary` table, a machine-readable
    `items` list, the absolute `output_items_path`, and `busy`: one record per
    task that got no chip, with its item, config, queue position, chip
    capacity and timeout. With `output_uri`, `upload` says where the outputs
    went, why the copy failed, or that this host skipped it.
    `kernel_result_paths` lists the `KernelResult` files written.

  Raises:
    ValueError: If a flag value is not valid.
    FileNotFoundError: If `item_path`, a code file or a `role_path` directory
      does not exist.
    UsageError: If `timing_mode` is `module` and an item is a PyTorch item,
      `request` is combined with `item_path` or a code flag, the SQNR flags
      conflict with each other or with the policy's SQNR gate, a floor is
      not valid, or `host_inputs_item_path` does not match the items.
    EnvironmentCheckError: If the host check fails; see `skip_env_check`.
    kernel_result_lib.RequestError: If the request, or a file it names, cannot
      be used. The run then writes a `KernelResult` that says why.
  """
  if not item_path and not request:
    raise UsageError("give --item_path or --request")
  if not output_dir:
    raise UsageError("--output_dir is required")
  settings = _apply_request_and_policy(
      output_dir=output_dir,
      kernel_result_path=kernel_result_path,
      item_path=item_path,
      request=request,
      policy=policy,
      code_flags=(
          reference_code,
          custom_code,
          optimized_code,
          input_generation_code,
      ),
      num_executions=num_executions,
      num_warmups=num_warmups,
      block_warmups=block_warmups,
      worker_timeout_sec=worker_timeout_sec,
      xparity_ulp=xparity_ulp,
      xparity=xparity,
      xparity_sqnr=xparity_sqnr,
      xparity_sqnr_min_db=xparity_sqnr_min_db,
      xparity_sqnr_enforce=xparity_sqnr_enforce,
      xparity_sqnr_strict=xparity_sqnr_strict,
      min_sqnr_db=min_sqnr_db,
      correctness_checks=correctness_checks,
      max_ulp=max_ulp,
      sampled_check_elements=sampled_check_elements,
      one_tensor_core=one_tensor_core,
      roles=roles,
  )
  loaded = settings.loaded
  loaded_request = loaded.request if loaded is not None else None
  scoring_policy = settings.scoring_policy
  plan = settings.plan
  num_executions = settings.num_executions
  num_warmups = settings.num_warmups
  block_warmups = settings.block_warmups
  worker_timeout_sec = settings.worker_timeout_sec
  selected = _selected_roles(settings.roles)
  if timing_mode and timing_mode not in _TIMING_MODES:
    raise ValueError(
        f"--timing_mode must be one of {list(_TIMING_MODES)}, got"
        f" {timing_mode!r}"
    )
  _check_run_numbers(
      num_executions=num_executions,
      num_warmups=num_warmups,
      seed=seed,
      num_blocks=num_blocks,
      lease_timeout_sec=lease_timeout_sec,
      max_local_workers=max_local_workers,
      worker_timeout_sec=worker_timeout_sec,
      block_warmups=block_warmups,
  )
  _check_multihost_flags(
      multihost, coordinator_address, process_id, num_processes
  )
  if multihost_run_id and not multihost:
    raise ValueError("--multihost_run_id needs --multihost")
  scopes = _as_list(scope_measurements)
  if all_scopes_min_fraction is not None:
    _require_fraction("all_scopes_min_fraction", all_scopes_min_fraction)
  role_paths = _role_paths(role_path)
  if output_uri:
    sink_lib.validate_output_uri(output_uri)  # Fails before the run starts.
  dump_options = _dump_options(
      dump_dir,
      layers=dump_layers,
      hlo_as_text=dump_hlo_as_text,
      hlo_as_proto=dump_hlo_as_proto,
      hlo_pass_re=dump_hlo_pass_re,
      llo_use_subdirectories=dump_llo_use_subdirectories,
      llo_filter=dump_llo_filter,
      llo_pass_label_regex=dump_llo_pass_label_regex,
      llo_only_matching_hlo=dump_llo_only_matching_hlo,
      llo_category_filter=dump_llo_category_filter,
      mosaic_debug_info=dump_mosaic_debug_info,
  )
  code_overrides = _read_code_overrides(
      reference_code=reference_code,
      custom_code=custom_code,
      optimized_code=optimized_code,
      input_generation_code=input_generation_code,
  )
  output_dir = os.path.abspath(output_dir)

  items = [loaded.item] if loaded is not None else _load_items(item_path)
  _apply_code_overrides(items, code_overrides)
  host_prep_items = _host_prep_items(items, host_inputs_item_path)
  with _kernel_result_on_failure(
      output_dir,
      kernel_result_path,
      kernel_result_lib.RequestError,
      loaded_request,
      write=loaded is not None,
  ):
    staged_goldens = os.path.join(
        os.path.abspath(output_dir), *_STAGED_GOLDENS_DIR
    )
    baselines = _seal_staged_goldens(
        _load_baselines(
            items,
            loaded.item_dir
            if loaded is not None
            else os.path.dirname(os.path.abspath(item_path)),
            staged_goldens,
        ),
        staged_goldens,
    )
    _check_pinned_oracle_device(items, baselines, host_prep_items)
  _check_baseline_sqnr(items, baselines, settings.sqnr_options)
  if kernel_result_path and len(items) > 1:
    raise UsageError(
        "--kernel_result_path needs a run of one item; this run has"
        f" {len(items)}"
    )
  if timing_mode == "module":
    torch_items = [
        xloop_lib.item_label(item, i)
        for i, item in enumerate(items)
        if item.kernel_type == xloop_item_pb2.KernelType.TORCH
    ]
    if torch_items:
      raise UsageError(
          "--timing_mode=module is not supported for PyTorch items, which are"
          f" timed in window mode only: {torch_items}. Leave --timing_mode"
          " unset or set it to window."
      )
  if items and not skip_env_check:
    with _kernel_result_on_failure(
        output_dir,
        kernel_result_path,
        EnvironmentCheckError,
        loaded_request,
        write=loaded is not None,
    ):
      _check_host_before_run(_host_view())
  if not items:
    return {
        "status": _STATUS_OK,
        "summary": "",
        "items": [],
        "output_items_path": "",
        "busy": [],
        "kernel_result_paths": [],
    }
  with _kernel_result_on_failure(
      output_dir,
      kernel_result_path,
      kernel_result_lib.RequestError,
      loaded_request,
      write=loaded is not None,
  ):
    tpu_topology = kernel_result_lib.request_slice_shape(
        loaded_request, tpu_topology
    )

  config = xloop_lib.XLoopConfig(
      output_dir=output_dir,
      run_reference_code="reference" in selected,
      run_custom_code="custom" in selected,
      run_optimized_code="optimized" in selected,
      num_executions=num_executions,
      num_warmups=num_warmups,
      num_blocks=num_blocks,
      xparity_ulp=settings.xparity_ulp,
      sqnr=settings.sqnr_options,
      correctness_checks=settings.correctness_checks,
      max_ulp=settings.max_ulp,
      sampled_check_elements=settings.sampled_check_elements,
      lease_timeout_sec=lease_timeout_sec,
      seed=seed,
      tpu_topology=tpu_topology,
      max_local_workers=max_local_workers,
      first_config_only=first_config_only,
      detailed_summary=detailed_summary,
      use_chip_broker=use_chip_broker,
      in_process=in_process,
      verbose=verbose,
      timing_mode=timing_mode or "module",
      timing_mode_explicit=bool(timing_mode),
      output_uri=output_uri,
      multihost=multihost,
      coordinator_address=coordinator_address,
      process_id=process_id,
      num_processes=num_processes,
      role_paths=role_paths,
      worker_timeout_sec=worker_timeout_sec,
      dump_dir=os.path.abspath(dump_dir) if dump_dir else "",
      llo_debug_info=llo_debug_info,
      block_warmups=(
          xloop_lib.DEFAULT_BLOCK_WARMUPS
          if block_warmups is None
          else block_warmups
      ),
      warm_input_cache=warm_input_cache,
      multihost_run_id=multihost_run_id,
      dump_options=dump_options,
      llo_analysis=enable_llo_analysis,
      one_tensor_core=settings.one_tensor_core,
      scope_measurements=tuple(scopes),
      all_scopes_min_fraction=(
          None
          if all_scopes_min_fraction is None
          else float(all_scopes_min_fraction)
      ),
      sample_plan=plan,
      host_inputs=host_inputs,
      host_prep_items=host_prep_items,
      baselines=baselines,
      cross_normalization=kernel_result_lib.cross_normalization(scoring_policy),
      scored_configs=(
          tuple(kernel_result_lib.scored_configs(loaded.item, loaded.request))
          if loaded is not None and loaded.request.configs
          else None
      ),
      strict_cross_platform=loaded is not None,
      float64_oracle=kernel_result_lib.policy_needs_oracle(scoring_policy),
      chip_noise_bands=kernel_result_lib.policy_chip_noise_bands(
          scoring_policy
      ),
      max_sqnr_drop_db=kernel_result_lib.policy_max_sqnr_drop_db(
          scoring_policy
      ),
  )

  # The frameworks read their flag variables once, when they start. Workers
  # inherit this process's environment, and an in-process run starts the
  # framework inside this block. The engine gives each worker process its own
  # dump directory, and an in-process run uses one directory.
  with _workers_killed_on_sigterm(), dump_lib.applied(
      os.environ,
      config.dump_dir if in_process else "",
      llo_debug_info,
      options=dump_options,
      llo_analysis=enable_llo_analysis and in_process,
  ):
    outcome = xloop_lib.run_execution_with_outcome(items, config)
  executed = outcome.items

  output_items_path = os.path.join(output_dir, "items.json")
  input_utils.save_output_items(executed, output_items_path)

  payload: dict[str, Any] = {
      "status": _STATUS_BUSY if outcome.busy else _STATUS_OK,
      "summary": summarize_results_lib.format_summary(executed),
      "items": [
          _item_summary(output_dir, item, i) for i, item in enumerate(executed)
      ],
      "output_items_path": output_items_path,
      "busy": outcome.busy,
  }
  if detailed_summary:
    payload["detail"] = "\n\n".join(
        summarize_results_lib.format_detail(item) for item in executed
    )
  payload["kernel_result_paths"] = _write_kernel_results(
      executed,
      output_dir,
      kernel_result_path=kernel_result_path,
      loaded=loaded,
      scoring_policy=scoring_policy,
      policy_sha256=settings.policy_sha256,
      budget_sec=worker_timeout_sec,
      output_uri=output_uri,
      artifact_uris=[output_items_path],
      process_id=outcome.process_id,
      baselines=baselines,
  )
  if output_uri:
    payload["upload"] = _upload_from_process_0(
        output_dir, output_uri, outcome.process_id
    )
  return payload


@dataclasses.dataclass(frozen=True)
class _RunSettings:
  """The settings of a run after its request and scoring policy apply.

  Attributes:
    loaded: The checked request, or None without `--request`.
    scoring_policy: The scoring policy, or None.
    policy_sha256: The SHA-256 of the policy, or "" without one.
    plan: The policy's sample plan, or None.
    num_executions: Timed iterations of the first block.
    num_warmups: Untimed iterations run first.
    block_warmups: Warmups of each later block, or None for the default.
    worker_timeout_sec: The time limit of each worker.
    xparity_ulp: Whether to make the ULP report.
    sqnr_options: The SQNR settings.
    correctness_checks: The checks of `--correctness_checks`, or None.
    max_ulp: The ULP limit of `--max_ulp`, or None.
    sampled_check_elements: The element budget of `--sampled_check_elements`, or
      None.
    one_tensor_core: Whether to check that each role ran on one TensorCore.
    roles: The roles to run, for `_selected_roles`.
  """

  loaded: kernel_result_lib.LoadedRequest | None
  scoring_policy: xloop_item_pb2.ScoringPolicy | None
  policy_sha256: str
  plan: kernel_result_lib.SamplePlan | None
  num_executions: int
  num_warmups: int
  block_warmups: int | None
  worker_timeout_sec: float
  xparity_ulp: bool
  sqnr_options: sqnr_report_lib.SqnrOptions
  correctness_checks: tuple[str, ...] | None
  max_ulp: int | None
  sampled_check_elements: int | None
  one_tensor_core: bool
  roles: str | _Sequence[str]


def _apply_request_and_policy(
    *,
    output_dir: str,
    kernel_result_path: str,
    item_path: str,
    request: str,
    policy: str,
    code_flags: _Sequence[str],
    num_executions: int,
    num_warmups: int,
    block_warmups: int | None,
    worker_timeout_sec: float,
    xparity_ulp: bool | None,
    xparity: bool | None,
    xparity_sqnr: bool,
    xparity_sqnr_min_db: str | None,
    xparity_sqnr_enforce: bool | None,
    xparity_sqnr_strict: bool,
    min_sqnr_db: str | None,
    correctness_checks: str | _Sequence[str] | None,
    max_ulp: int | None,
    sampled_check_elements: int | None,
    one_tensor_core: bool,
    roles: str | _Sequence[str] | None,
) -> _RunSettings:
  """Loads the request and the policy, and applies them over the flags.

  The policy's sample plan sets the samples and warmups, its timeout the
  worker timeout, its ULP gate the ULP report, its SQNR gate the SQNR
  settings, and its single-core gate the TensorCore check. Without `roles`, a
  request runs the roles of the policy's basis, and a run without one runs
  every role.

  Args:
    output_dir: The run directory, for the `KernelResult` of a bad request.
    kernel_result_path: See `xloop_run`.
    item_path: See `xloop_run`.
    request: See `xloop_run`.
    policy: See `xloop_run`.
    code_flags: The values of the `--*_code` flags.
    num_executions: See `xloop_run`.
    num_warmups: See `xloop_run`.
    block_warmups: See `xloop_run`.
    worker_timeout_sec: See `xloop_run`.
    xparity_ulp: See `xloop_run`.
    xparity: See `xloop_run`.
    xparity_sqnr: See `xloop_run`.
    xparity_sqnr_min_db: See `xloop_run`.
    xparity_sqnr_enforce: See `xloop_run`.
    xparity_sqnr_strict: See `xloop_run`.
    min_sqnr_db: See `xloop_run`.
    correctness_checks: See `xloop_run`.
    max_ulp: See `xloop_run`.
    sampled_check_elements: See `xloop_run`.
    one_tensor_core: See `xloop_run`.
    roles: See `xloop_run`.

  Returns:
    The settings of the run.

  Raises:
    UsageError: If `request` is combined with `item_path` or a code flag, or
      the ULP, SQNR or check flags conflict.
    kernel_result_lib.RequestError: If the request, or a file it names,
      cannot be used. A `KernelResult` that says why is written first.
  """
  loaded: kernel_result_lib.LoadedRequest | None = None
  scoring_policy: xloop_item_pb2.ScoringPolicy | None = None
  policy_sha256 = ""
  if request:
    if item_path:
      raise UsageError("--request names the item; leave --item_path unset")
    if any(code_flags):
      raise UsageError(
          "--request names the code; leave the --*_code flags unset"
      )
    with _kernel_result_on_failure(
        output_dir, kernel_result_path, kernel_result_lib.RequestError
    ):
      loaded = kernel_result_lib.load_request(request, policy)
    scoring_policy, policy_sha256 = loaded.policy, loaded.policy_sha256
  elif policy:
    scoring_policy, policy_sha256 = kernel_result_lib.load_policy_file(policy)
  with _kernel_result_on_failure(
      output_dir,
      kernel_result_path,
      kernel_result_lib.RequestError,
      loaded.request if loaded is not None else None,
      write=bool(request),
  ):
    plan = kernel_result_lib.sample_plan(scoring_policy)
    policy_timeout = kernel_result_lib.policy_timeout_sec(scoring_policy)
  if plan is not None:
    num_executions = plan.min_pairs
    num_warmups = max(num_warmups, plan.warmups_per_block)
    block_warmups = plan.warmups_per_block
  if policy_timeout is not None:
    worker_timeout_sec = policy_timeout
  ulp_report = _ulp_report_flag(xparity_ulp, xparity)
  if kernel_result_lib.policy_needs_ulp(scoring_policy):
    ulp_report = True
  sqnr_options = _sqnr_options(
      kernel_result_lib.policy_sqnr_floor(scoring_policy),
      xparity_sqnr=xparity_sqnr,
      xparity_sqnr_min_db=xparity_sqnr_min_db,
      xparity_sqnr_enforce=xparity_sqnr_enforce,
      xparity_sqnr_strict=xparity_sqnr_strict,
      min_sqnr_db=min_sqnr_db,
  )
  checks = _correctness_checks(
      correctness_checks, max_ulp, sqnr_options, sampled_check_elements
  )
  if scoring_policy is not None and scoring_policy.gates.single_core:
    one_tensor_core = True
  if roles is None:
    roles = (
        kernel_result_lib.roles_for_policy(scoring_policy)
        if loaded is not None
        else "reference,custom,optimized"
    )
  return _RunSettings(
      loaded=loaded,
      scoring_policy=scoring_policy,
      policy_sha256=policy_sha256,
      plan=plan,
      num_executions=num_executions,
      num_warmups=num_warmups,
      block_warmups=block_warmups,
      worker_timeout_sec=worker_timeout_sec,
      xparity_ulp=ulp_report,
      sqnr_options=sqnr_options,
      correctness_checks=checks,
      max_ulp=max_ulp,
      sampled_check_elements=sampled_check_elements,
      one_tensor_core=one_tensor_core,
      roles=roles,
  )


@contextlib.contextmanager
def _kernel_result_on_failure(
    output_dir: str,
    kernel_result_path: str,
    error_type: type[Exception],
    request: xloop_item_pb2.XLoopRequest | None = None,
    *,
    write: bool = True,
) -> collections.abc.Iterator[None]:
  """Writes the `KernelResult` of a run that stops before it starts.

  An error of `error_type` in the block is raised again after the result is
  written (`_write_failed_kernel_result`).

  Args:
    output_dir: The run directory.
    kernel_result_path: The result file, or empty for the default.
    error_type: The errors that stop the run.
    request: The request, if it could be read.
    write: Whether to write the result. False only raises the error again.

  Yields:
    None.
  """
  try:
    yield
  except error_type as e:
    if write:
      _write_failed_kernel_result(
          output_dir, kernel_result_path, str(e), request
      )
    raise


def _ulp_report_flag(xparity_ulp: bool | None, xparity: bool | None) -> bool:
  """Returns whether to make the ULP report, from its flag and the old name.

  Args:
    xparity_ulp: `--xparity_ulp`, or None when not given.
    xparity: The deprecated `--xparity`, or None when not given.

  Raises:
    UsageError: If both flags are given with different values.
  """
  if xparity is None:
    return bool(xparity_ulp)
  logging.warning("--xparity is deprecated: use --xparity_ulp")
  if xparity_ulp is not None and bool(xparity_ulp) != bool(xparity):
    raise UsageError(
        f"--xparity={bool(xparity)} and --xparity_ulp={bool(xparity_ulp)}"
        " disagree. --xparity is the deprecated name of --xparity_ulp: pass"
        " only --xparity_ulp."
    )
  return bool(xparity)


def _correctness_checks(
    correctness_checks: str | _Sequence[str] | None,
    max_ulp: int | None,
    sqnr_options: sqnr_report_lib.SqnrOptions,
    sampled_check_elements: int | None = None,
) -> tuple[str, ...] | None:
  """Returns the checks of `--correctness_checks`, after the flag checks.

  The checks that need the item (its `CORRECTNESS` and `MAX_ULP`) run in each
  task (`compare_lib.resolve_checks`). The flags alone must not contradict
  each other: a set without `sqnr` with a flag, variable or policy gate that
  enforces SQNR, or `--max_ulp` with a set without `ulp`.

  Args:
    correctness_checks: See `xloop_run`.
    max_ulp: See `xloop_run`.
    sqnr_options: The run's SQNR settings.
    sampled_check_elements: See `xloop_run`.

  Returns:
    The parsed set, or None when --correctness_checks is unset.

  Raises:
    UsageError: If a flag is not valid or the flags conflict.
  """
  try:
    checks = None
    if correctness_checks is not None:
      checks = compare_lib.parse_checks(
          correctness_checks, "--correctness_checks"
      )
    compare_lib.resolve_checks(
        compare_lib.ItemChecks(),
        flag_checks=checks,
        flag_max_ulp=max_ulp,
        sqnr_enforced=sqnr_options.enforce,
        flag_sampled_check_elements=sampled_check_elements,
    )
  except ValueError as e:
    raise UsageError(str(e)) from e
  return checks


def _sqnr_options(
    policy_floor: str | None,
    *,
    xparity_sqnr: bool,
    xparity_sqnr_min_db: str | None,
    xparity_sqnr_enforce: bool | None,
    xparity_sqnr_strict: bool,
    min_sqnr_db: str | None,
) -> sqnr_report_lib.SqnrOptions:
  """Returns the SQNR settings of a run from its flags and policy.

  Without a policy SQNR gate, the flags and `$XLOOP_MIN_SQNR_DB` decide
  (`sqnr_report_lib.resolve_options`). A policy SQNR gate enforces a strict
  report at its own floor, so a flag may repeat that floor but not change it,
  turn enforcement off or turn the strict checks off.

  Args:
    policy_floor: The floor of the policy's SQNR gate, or None.
    xparity_sqnr: See `xloop_run`.
    xparity_sqnr_min_db: See `xloop_run`.
    xparity_sqnr_enforce: See `xloop_run`.
    xparity_sqnr_strict: See `xloop_run`.
    min_sqnr_db: See `xloop_run`.

  Raises:
    UsageError: If the flags conflict, a floor is not valid, or a flag
      conflicts with the policy's SQNR gate.
  """
  try:
    options = sqnr_report_lib.resolve_options(
        xparity_sqnr=xparity_sqnr,
        xparity_sqnr_min_db=xparity_sqnr_min_db,
        xparity_sqnr_enforce=xparity_sqnr_enforce,
        xparity_sqnr_strict=xparity_sqnr_strict,
        min_sqnr_db=min_sqnr_db,
    )
  except ValueError as e:
    raise UsageError(str(e)) from e
  if policy_floor is None:
    return options
  for flag, value in (
      ("--min_sqnr_db", min_sqnr_db),
      ("--xparity_sqnr_min_db", xparity_sqnr_min_db),
  ):
    if value is not None and not _same_floor(options.min_db, policy_floor):
      raise UsageError(
          f"the policy's SQNR gate sets the floor to {policy_floor}, so"
          f" {flag}={value} cannot change it"
      )
  enforce_off = xparity_sqnr_enforce is not None and not xparity_sqnr_enforce
  if enforce_off or not xparity_sqnr_strict:
    raise UsageError(
        "the policy's SQNR gate enforces a strict SQNR report, so it cannot be"
        " used with --noxparity_sqnr_enforce or --noxparity_sqnr_strict"
    )
  return sqnr_report_lib.SqnrOptions(
      report=True,
      min_db=policy_floor,
      enforce=True,
      strict=True,
      floor_source=sqnr_report_lib.FLOOR_SOURCE_POLICY,
  )


def _same_floor(first: str, second: str) -> bool:
  """Returns whether two valid floors ("auto" or dB text) are the same."""
  if sqnr_report_lib.sqnr.AUTO in (first, second):
    return first == second
  return float(first) == float(second)


def _check_pinned_oracle_device(
    items: _Sequence[xloop_item_pb2.XLoopItem],
    baselines: _Mapping[int, baseline_lib.LoadedBaseline],
    host_prep_items: _Mapping[int, xloop_item_pb2.XLoopItem],
) -> None:
  """Refuses a device oracle for an item whose oracle must be the CPU one.

  A baseline record and a host-prep item pin the float64 oracle on the CPU
  (`ORACLE_DEVICE_CPU_F64`). An item of such a run that asks for the device
  oracle is refused, so that the oracle it gets is never a silent change.

  Args:
    items: The run's items.
    baselines: The baseline record of each item that names one, by index.
    host_prep_items: The host-prep item of each run item, by index.

  Raises:
    kernel_result_lib.RequestError: If such an item sets `oracle_device` to
      `ORACLE_DEVICE_F32_HIGHEST`.
  """
  # The engine checks each task again (`xloop_lib._task_options`). This
  # check fails the run before any task starts.
  for index, item in enumerate(items):
    xloop_lib.check_pinned_oracle_device(
        item,
        index,
        baseline=index in baselines,
        host_prep=index in host_prep_items,
    )


def _check_baseline_sqnr(
    items: _Sequence[xloop_item_pb2.XLoopItem],
    baselines: _Mapping[int, baseline_lib.LoadedBaseline],
    sqnr_options: sqnr_report_lib.SqnrOptions,
) -> None:
  """Refuses an enforced SQNR floor in a run against a baseline record.

  A baseline record's goldens are compared with allclose only. An enforced
  floor, from a flag or from `$XLOOP_MIN_SQNR_DB`, adds the sqnr check, so
  each such task would fail on its own. This check fails the run once,
  before any task starts. A config with `CORRECTNESS = 'none'` compares no
  values, so the floor does not apply to it. A config whose hooks cannot be
  read is left to its task, which reports the error.

  Args:
    items: The run's items.
    baselines: The baseline record of each item that names one, by index.
    sqnr_options: The run's SQNR settings.

  Raises:
    UsageError: If the floor is enforced and an item with a baseline record
      has a config that compares values.
  """
  if not sqnr_options.enforce:
    return
  for index in sorted(baselines):
    for config in items[index].input_generation_configs.values():
      try:
        compared = compare_lib.item_checks(
            config.input_generation_code
        ).values_compared
      except ValueError:
        continue
      if compared:
        raise UsageError(
            f"item {xloop_lib.item_label(items[index], index)} has a baseline"
            " record, whose goldens are compared with allclose only, so the"
            f" run cannot enforce an SQNR floor (floor {sqnr_options.min_db},"
            f" source {sqnr_options.floor_source!r}). Unset the SQNR flags and"
            " $XLOOP_MIN_SQNR_DB."
        )


def _load_baselines(
    items: _Sequence[xloop_item_pb2.XLoopItem], item_dir: str, golden_dir: str
) -> dict[int, baseline_lib.LoadedBaseline]:
  """Reads the pinned baseline record of each item that names one.

  Args:
    items: The items.
    item_dir: The directory that a relative `baseline_uri` is relative to.
    golden_dir: Where a service staged the goldens by SHA-256, if it did.

  Returns:
    The baselines by item index.

  Raises:
    kernel_result_lib.RequestError: If a record or a golden file cannot be
      read, or its SHA-256 differs.
  """
  return {
      index: baseline_lib.load_baseline(
          item.baseline_uri, item.baseline_sha256, item_dir, golden_dir
      )
      for index, item in enumerate(items)
      if item.baseline_uri
  }


def _seal_staged_goldens(
    baselines: _Mapping[int, baseline_lib.LoadedBaseline], golden_dir: str
) -> dict[int, baseline_lib.LoadedBaseline]:
  """Moves the staged goldens out of the output directory, into memory.

  Role code runs under the output directory, so it could read the staged
  goldens there and return them as its outputs. Each staged golden goes into
  a memory file of this process instead (`memfd_create`, close-on-exec), and
  the staged file is removed. The parent reads the goldens through
  `/proc/self/fd`. No child inherits the memory files, and no child can open
  them through the parent's `/proc` entry, because the parent is not dumpable
  while children run (`xloop_worker_lib.make_undumpable`).

  Args:
    baselines: The baselines by item index.
    golden_dir: Where a service staged the goldens.

  Returns:
    The baselines, with the staged goldens read from memory. Where memory
    files are not available (off Linux), the staged files stay in place.
  """
  if not hasattr(os, "memfd_create") or not os.path.isdir("/proc/self/fd"):
    return dict(baselines)
  staged_dir = os.path.realpath(golden_dir)
  moved: dict[str, str] = {}
  sealed = {}
  for index, baseline in baselines.items():
    paths = dict(baseline.golden_paths)
    for name, path in paths.items():
      real = os.path.realpath(path)
      if os.path.dirname(real) != staged_dir:
        continue
      if real not in moved:
        with open(real, "rb") as f:
          view = memoryview(f.read())
        fd = os.memfd_create("golden", os.MFD_CLOEXEC)
        _GOLDEN_FDS.append(fd)
        while view:
          view = view[os.write(fd, view) :]
        moved[real] = f"/proc/self/fd/{fd}"
      paths[name] = moved[real]
    sealed[index] = dataclasses.replace(baseline, golden_paths=paths)
  for real in moved:
    os.remove(real)
  return sealed


def _engine_build() -> str:
  """Returns the engine's version label for `KernelResult.engine_build`."""
  return f"xloop-engine {version.__version__}"


def _write_failed_kernel_result(
    output_dir: str,
    kernel_result_path: str,
    detail: str,
    request: xloop_item_pb2.XLoopRequest | None = None,
) -> None:
  """Writes the `KernelResult` of a run that did not start.

  Nothing ran, so the candidate is not to blame: the request or the host is.

  Args:
    output_dir: The run directory.
    kernel_result_path: The result file, or empty for the default.
    detail: Why the run did not start.
    request: The request, if it could be read.
  """
  path = kernel_result_path or os.path.join(
      os.path.abspath(output_dir), kernel_result_lib.KERNEL_RESULT_FILENAME
  )
  kernel_result_lib.write_kernel_result(
      kernel_result_lib.failed_kernel_result(
          detail, engine_build=_engine_build(), request=request
      ),
      path,
  )


def _write_kernel_results(
    executed: _Sequence[xloop_item_pb2.XLoopItem],
    output_dir: str,
    *,
    kernel_result_path: str,
    loaded: kernel_result_lib.LoadedRequest | None,
    scoring_policy: xloop_item_pb2.ScoringPolicy | None,
    policy_sha256: str,
    budget_sec: float,
    output_uri: str,
    artifact_uris: _Sequence[str],
    process_id: int,
    baselines: _Mapping[int, baseline_lib.LoadedBaseline],
) -> list[str]:
  """Writes one `KernelResult` per executed item, on process 0 only.

  Args:
    executed: The executed items.
    output_dir: The run directory.
    kernel_result_path: The result file of a run of one item, or empty.
    loaded: The request, or None.
    scoring_policy: The scoring policy, or None.
    policy_sha256: SHA-256 of the policy file, or "".
    budget_sec: The task time budget, for the blame of a timeout.
    output_uri: Where the run directory is copied, or "".
    artifact_uris: Files of the run to list in each result.
    process_id: This host's rank.
    baselines: The baseline of each item that has one, by item index.

  Returns:
    The paths written.
  """
  if process_id != 0:
    return []
  paths = []
  for index, item in enumerate(executed):
    label = xloop_lib.item_label(item, index)
    task_dirs = {
        name: xloop_lib.task_dir(output_dir, label, name)
        for name in item.execution_results
    }
    result = kernel_result_lib.build_kernel_result(
        item,
        task_dirs,
        engine_build=_engine_build(),
        request=loaded.request if loaded is not None else None,
        item_sha256=loaded.item_sha256 if loaded is not None else "",
        candidate_sha256=loaded.candidate_sha256 if loaded is not None else "",
        policy=scoring_policy,
        policy_sha256=policy_sha256,
        baseline_sha256=(
            baseline.sha256
            if (baseline := baselines.get(index)) is not None
            else ""
        ),
        budget_sec=budget_sec,
        xprof_uri=output_uri,
        artifact_uris=artifact_uris,
    )
    if len(executed) == 1:
      path = kernel_result_path or os.path.join(
          output_dir, kernel_result_lib.KERNEL_RESULT_FILENAME
      )
    else:
      path = os.path.join(
          output_dir,
          xloop_lib.safe_path_component(label),
          kernel_result_lib.KERNEL_RESULT_FILENAME,
      )
    paths.append(kernel_result_lib.write_kernel_result(result, path))
  return paths


def _upload_from_process_0(
    output_dir: str, output_uri: str, process_id: int
) -> dict[str, Any]:
  """Copies the run directory to `output_uri` on process 0 only.

  In a multi-host run every host runs this command with the same
  `output_dir` and `output_uri`, but only process 0 holds the results. The
  other hosts hold a placeholder `items.json`, and their copy would overwrite
  the results of process 0.

  Args:
    output_dir: The run directory.
    output_uri: Where to copy it.
    process_id: This host's rank, 0 on a single host.

  Returns:
    The copy's report from `_upload`, or a `SKIPPED` record on other hosts.
  """
  if process_id != 0:
    return {
        "status": _STATUS_SKIPPED,
        "reason": (
            f"process {process_id} does not copy the run directory. Only"
            " process 0 holds the results and copies them."
        ),
    }
  return _upload(output_dir, output_uri)


def _upload(output_dir: str, output_uri: str) -> dict[str, Any]:
  """Copies the run directory to `output_uri` and reports what happened.

  A failed copy does not fail the run: the results are still on local disk
  and in the returned payload.

  Args:
    output_dir: The run directory.
    output_uri: Where to copy it.

  Returns:
    `status` (`OK` or `ERROR`) with the destination and method, or the error.
  """
  try:
    result = sink_lib.upload_run(output_dir, output_uri)
  except (sink_lib.SinkError, OSError) as e:
    logging.warning("copy of %s to %s failed: %s", output_dir, output_uri, e)
    return {"status": "ERROR", "error": str(e)}
  return {"status": _STATUS_OK, **result.to_dict()}


def xloop_pack(
    kernel_type: str,
    reference: str,
    custom: str = "",
    optimized: str = "",
    inputs: str | _Sequence[str] | None = None,
    aux_dir: str | _Sequence[str] | None = None,
    env: str | _Sequence[str] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    output_path: str = "",
    config_atol: _FlagValues = None,
    config_rtol: _FlagValues = None,
    xla_flag: _FlagValues = None,
    donate_argname: _FlagValues = None,
    input_layout: str = "",
    torch_compile_mode: str = "",
    torch_fullgraph: bool | None = None,
    min_torch_tpu_version: str = "",
    weight_transfer: str = "",
    follow_imports: bool = True,
) -> dict[str, Any]:
  """Builds an `XLoopItem` from source files.

  For example: `xloop pack --kernel_type=torch --reference=ref.py
  --custom=cand.py --inputs=t4096=inputs.py -o item.json`.

  Args:
    kernel_type: `jax` or `torch`.
    reference: The reference module's source file.
    custom: The source file of the implementation under test.
    optimized: The source file of a known-good implementation.
    inputs: Input-generation modules, as `config_name=path`. Repeat the flag for
      several configs. At least one is needed.
    aux_dir: Directories of extra modules, as `role=dir`, where role is
      `reference`, `custom`, `optimized` or `inputs`. Repeatable.
    env: Environment variables to set before the framework loads, as
      `NAME=value`. Repeatable.
    atol: Absolute tolerance for every config. None keeps the default.
    rtol: Relative tolerance for every config. None keeps the default.
    output_path: Where to write the item. The extension picks the format
      (`.json`, `.jsonl`, `.txtpb`, `.pb`). A name that ends in `.xloop.json`
      writes the pinned item file of a grader: proto3 JSON with sorted keys,
      without the custom code, and the result gives its `item_sha256`. Empty
      returns the item in the result. `-o` is a short form.
    config_atol: Absolute tolerance of one config, as `config_name=value`. It
      replaces `atol` for that config. Repeatable.
    config_rtol: Relative tolerance of one config, as `config_name=value`. It
      replaces `rtol` for that config. Repeatable.
    xla_flag: A compiler flag for the item, as `--name=value`. Repeatable.
    donate_argname: An argument whose buffer the kernel may donate. Repeatable.
    input_layout: How the engine lays out JAX inputs: `default` or `auto`. Empty
      is `default`.
    torch_compile_mode: For PyTorch items: `compiled` or `eager`. Empty uses the
      engine default.
    torch_fullgraph: For PyTorch items: compile the model as one graph. Unset
      uses the engine default, which is one graph. `--notorch_fullgraph` allows
      graph breaks.
    min_torch_tpu_version: For PyTorch items: the oldest `torch_tpu` version the
      item runs on. Empty allows any.
    weight_transfer: For PyTorch items: how the candidate gets the reference's
      weights: `strict_load`, `transform_state` or `same_seed`. Empty uses the
        engine default.
    follow_imports: Also pack the local modules that the sources import.
      `--nofollow_imports` packs only the named files and `aux_dir`s.

  Returns:
    `status`, the item's `name`, `kernel_type` and configs, and either
    `output_path` or the item as JSON under `item`. For a `.xloop.json` file,
    also `item_sha256`, the SHA-256 of the file's bytes.

  Raises:
    ValueError: If `kernel_type`, `input_layout` or a `key=value` flag is not
      valid.
    FileNotFoundError: If a source file or directory does not exist.
    ImportError: If this build has no `xloop pack` support.
  """
  if kernel_type.lower() not in _KERNEL_TYPES:
    raise ValueError(
        f"--kernel_type must be one of {sorted(_KERNEL_TYPES)}, got"
        f" {kernel_type!r}"
    )
  layout = _input_layout(input_layout)
  input_paths = _key_value_pairs(inputs, "inputs")
  if not input_paths:
    raise ValueError("--inputs needs at least one config_name=path")
  aux_dirs = _key_value_pairs(aux_dir, "aux_dir")
  for role in aux_dirs:
    if role not in (*input_utils.ROLES, "inputs"):
      raise ValueError(f"--aux_dir names unknown role {role!r}")
  for path in (reference, custom, optimized, *input_paths.values()):
    if path and not os.path.isfile(path):
      raise FileNotFoundError(f"no such file: {path}")
  for path in aux_dirs.values():
    if not os.path.isdir(path):
      raise FileNotFoundError(f"no such directory: {path}")

  pack_lib = _load_pack_lib()
  item = pack_lib.pack(
      kernel_type=_KERNEL_TYPES[kernel_type.lower()],
      reference_path=reference,
      custom_path=custom,
      optimized_path=optimized,
      inputs=input_paths,
      aux_dirs=aux_dirs,
      env=_key_value_pairs(env, "env"),
      atol=atol,
      rtol=rtol,
      config_atol=_config_tolerances(config_atol, "config_atol"),
      config_rtol=_config_tolerances(config_rtol, "config_rtol"),
      xla_flags=_as_list(xla_flag),
      donate_argnames=_as_list(donate_argname),
      input_layout=layout,
      torch_compile_mode=torch_compile_mode,
      torch_fullgraph=torch_fullgraph,
      min_torch_tpu_version=min_torch_tpu_version,
      weight_transfer=weight_transfer,
      follow=follow_imports,
  )
  payload: dict[str, Any] = {
      "status": _STATUS_OK,
      "name": item.name,
      "kernel_type": xloop_item_pb2.KernelType.Name(item.kernel_type),
      "configs": sorted(item.input_generation_configs),
  }
  if output_path.endswith(kernel_result_lib.ITEM_FILE_SUFFIX):
    data = kernel_result_lib.item_file_bytes(item)
    with open(output_path, "wb") as f:
      f.write(data)
    payload["output_path"] = os.path.abspath(output_path)
    payload["item_sha256"] = kernel_result_lib.sha256_hex(data)
    if item.custom_code:
      payload["note"] = (
          "the custom code is not part of a pinned item file; pass it to a"
          " grader as the candidate"
      )
  elif output_path:
    input_utils.save_output_items([item], output_path)
    payload["output_path"] = os.path.abspath(output_path)
  else:
    payload["item"] = json.loads(input_utils.to_json(item))
  return payload


def _input_layout(value: str) -> xloop_item_pb2.InputLayout:
  """Parses `--input_layout`.

  Args:
    value: `default`, `auto`, or empty for `default`.

  Returns:
    The layout.

  Raises:
    ValueError: If the value names no layout.
  """
  value = value or "default"
  name = (
      "INPUT_LAYOUT_UNSPECIFIED"
      if value == "default"
      else f"INPUT_LAYOUT_{value.upper()}"
  )
  if name not in xloop_item_pb2.InputLayout.keys():
    raise ValueError(f"--input_layout must be default or auto, got {value!r}")
  return xloop_item_pb2.InputLayout.Value(name)


def _config_tolerances(values: _FlagValues, flag: str) -> dict[str, float]:
  """Parses `config_name=value` tolerance flags.

  Args:
    values: The flag's values.
    flag: The flag name, for error messages.

  Returns:
    The tolerance per config name.

  Raises:
    ValueError: If an entry is not `config_name=number`.
  """
  out: dict[str, float] = {}
  for name, text in _key_value_pairs(values, flag).items():
    try:
      out[name] = float(text)
    except ValueError as e:
      raise ValueError(
          f"--{flag} expects config_name=number, got {name}={text!r}"
      ) from e
  return out


def _load_pack_lib() -> types.ModuleType:
  """Loads the module that builds items for `xloop pack`.

  Loaded on use, by the name of this package, so that a build without it still
  runs every other subcommand. The package name comes from a sibling module
  because this file can also run as `__main__`.

  Returns:
    The `pack_lib` module.

  Raises:
    ImportError: If this build has no `xloop pack` support.
  """
  package = input_utils.__name__.rpartition(".")[0]
  try:
    return importlib.import_module(f"{package}.pack_lib")
  except ImportError as e:
    raise ImportError(f"this build has no `xloop pack` support: {e}") from e


def xloop_doctor(
    torch: bool = False,
    smoke: bool = True,
    lease_timeout_sec: float = 60.0,
) -> dict[str, Any]:
  """Checks that this host can run the engine, and says how to fix it if not.

  Reads the chips, device nodes, TPU environment and instance metadata,
  package versions, lease directory, container setup and multi-host
  variables. With `smoke`, also starts and stops the profiler in a child
  process pinned to one free chip.

  Args:
    torch: Check what PyTorch items need, and fail if it is missing.
    smoke: Run the profiler smoke checks.
    lease_timeout_sec: How long the smoke checks wait for a free chip.

  Returns:
    The overall `status` (`OK`, `WARN` or `FAIL`), counts per status, and one
    record per check with its `status`, `detail` and, where known, a `fix`.

  Raises:
    ValueError: If `lease_timeout_sec` is not a finite number, zero or more.
  """
  _require_seconds("lease_timeout_sec", lease_timeout_sec, allow_zero=True)
  view = doctor_lib.HostView(environ=dict(os.environ))
  checks = doctor_lib.host_checks(view, want_torch=torch)
  if smoke:
    checks.extend(
        doctor_lib.profiler_checks(
            view,
            want_torch=torch,
            python=sys.executable or "",
            lease_timeout_sec=lease_timeout_sec,
        )
    )
  return doctor_lib.report(checks)


def xloop_summarize(
    item_path: str, detailed_summary: bool = False
) -> dict[str, Any]:
  """Re-renders the summary for an already-executed items file.

  Args:
    item_path: Path to an items file carrying execution results, typically the
      `items.json` written by `xloop_run`.
    detailed_summary: Include per-sample timings.

  Returns:
    A dictionary with the rendered `summary`, optional `detail`, and a
    machine-readable `items` list.

  Raises:
    FileNotFoundError: If `item_path` does not exist.
  """
  items = _load_items(item_path)
  # `xloop_run` writes items.json at the run root, so the traces sit beside it.
  output_dir = os.path.dirname(os.path.abspath(item_path))
  payload: dict[str, Any] = {
      "summary": summarize_results_lib.format_summary(items),
      "items": [
          _item_summary(output_dir, item, i) for i, item in enumerate(items)
      ],
  }
  if detailed_summary:
    payload["detail"] = "\n\n".join(
        summarize_results_lib.format_detail(item) for item in items
    )
  return payload


def xloop_chips() -> dict[str, Any]:
  """Reports the accelerators on this host and the current lease state.

  Reads the PCI bus rather than asking JAX, because initializing JAX would
  claim every visible chip.

  Returns:
    A dictionary describing discovered chips, the lease directory, and which
    chips are currently leased.
  """
  chips = chip_broker.discover_chips()
  lease_dir = chip_broker.default_lease_dir()
  # A lock file outlives its lease by design -- see `ChipBroker._try_claim` --
  # so its existence says nothing. Whether the lock is *held* is the question,
  # and the only way to ask is to try to take it.
  leased = sorted(
      chip.index
      for chip in chips
      if chip_broker.is_chip_leased(lease_dir, chip)
  )
  return {
      "num_chips": len(chips),
      "chips": [dataclasses.asdict(c) for c in chips],
      "lease_dir": lease_dir,
      "leased_chip_indices": leased,
      "available": max(len(chips) - len(leased), 0),
  }


def xloop_version() -> dict[str, Any]:
  """Reports the version of the installed package that ships `xloop`.

  Returns:
    `status`, the package `version` and the `python` version.
  """
  return {
      "status": _STATUS_OK,
      "version": version.__version__,
      "python": platform.python_version(),
  }


def xloop_capture(
    run_dir: str = "",
    accelerator: str = "",
    record_dir: str = "",
    platform_name: str = "GPU",
    provenance: str = "",
    kernel_source_path: str = "",
    allow_inexact_baseline: bool = False,
) -> dict[str, Any]:
  """Writes the `BaselineRecord` of a baseline kernel from a finished run.

  The baseline kernel, for example a CUDA kernel on a GPU, is the custom role
  of the run's one item. Run it first with `xloop run
  --host_inputs_item_path=<the JAX item of the port> --roles=custom`, on the
  baseline's platform, so that its inputs, input digest and oracle are those
  of the port's item. The record pins the digest, the kernel's outputs as the
  goldens, its device times and its error against the float64 oracle. Set
  the returned path and SHA-256 as `baseline_uri` and `baseline_sha256` of the
  port's item, and grade the port with the `BASELINE_RECORD` basis.

  Args:
    run_dir: The `--output_dir` of the finished run. Required.
    accelerator: The baseline's accelerator, e.g. `h100`. Required.
    record_dir: Where to write the record and its goldens. Empty writes them to
      `<run_dir>/baseline`.
    platform_name: The baseline's `XLoopRequest.Platform`, without the
      `PLATFORM_` prefix.
    provenance: The repository, commit, path and license of the kernel.
    kernel_source_path: The kernel's source file, copied next to the record.
    allow_inexact_baseline: Accept a config whose error against the float64
      oracle is above the config's tolerances.

  Returns:
    `status`, the `record_path`, its `record_sha256`, and the `configs`.

  Raises:
    UsageError: If a flag is missing or not valid, or the run has not one item.
    ValueError: If a config of the run cannot be a baseline.
  """
  if not run_dir or not accelerator:
    raise UsageError("--run_dir and --accelerator are required")
  platform_value = f"PLATFORM_{platform_name.upper()}"
  if (
      platform_value not in xloop_item_pb2.XLoopRequest.Platform.keys()
      or platform_value == "PLATFORM_UNSPECIFIED"
  ):
    raise UsageError(f"unknown --platform_name {platform_name!r}")
  run_dir = os.path.abspath(run_dir)
  items = _load_items(os.path.join(run_dir, "items.json"))
  if len(items) != 1:
    raise UsageError(f"a capture needs a run of one item, not {len(items)}")
  [item] = items
  label = xloop_lib.item_label(item, 0)
  for name in item.execution_results:
    results_path = os.path.join(
        xloop_lib.task_dir(run_dir, label, name),
        xloop_worker_lib.RESULTS_FILENAME,
    )
    if not os.path.exists(results_path):
      continue
    with open(results_path) as f:
      if "input_secret_sha256" in json.load(f):
        raise UsageError(
            f"config {name} of the run made its inputs from a secret seed,"
            " so no other run can make the same ones: run the baseline with"
            " --host_inputs_item_path"
        )
  record_path, record_sha256 = baseline_lib.write_record(
      item,
      {
          name: xloop_lib.task_dir(run_dir, label, name)
          for name in item.execution_results
      },
      record_dir or os.path.join(run_dir, "baseline"),
      platform=platform_value,
      accelerator=accelerator,
      provenance=provenance,
      kernel_source_path=kernel_source_path,
      engine_build=_engine_build(),
      allow_inexact=allow_inexact_baseline,
  )
  return {
      "status": _STATUS_OK,
      "record_path": record_path,
      "record_sha256": record_sha256,
      "configs": sorted(item.execution_results),
  }


def xloop_validate(item_path: str) -> dict[str, Any]:
  """Checks an items file without running anything.

  Parses every item and checks what a run would otherwise find only after it
  starts workers: that each module parses and defines its entry point
  (`get_model_identifier()`, `get_input_generator()`), that every item has a
  reference and at least one input-generation config, that tolerances are
  finite and not negative, that auxiliary module names are dotted Python
  names, and that no environment variable is one the engine sets itself. The
  code is parsed, never imported or run.

  Args:
    item_path: Path to a `.json`, `.jsonl`, `.txtpb` or `.pb` items file.

  Returns:
    `status` (`OK`, or `INVALID` when an item has an error), the counts, and
    one record per item with its `index`, `name`, `id` and `errors`. On the
    command line, `INVALID` exits with the invalid-value code.

  Raises:
    FileNotFoundError: If `item_path` does not exist.
    input_utils.InputError: If the file cannot be parsed into items.
  """
  items = _load_items(item_path)
  records = [
      {
          "index": i,
          "name": item.name,
          "id": item.id,
          "errors": _item_errors(item),
      }
      for i, item in enumerate(items)
  ]
  num_invalid = sum(1 for record in records if record["errors"])
  return {
      "status": _STATUS_INVALID if num_invalid else _STATUS_OK,
      "num_items": len(records),
      "num_invalid": num_invalid,
      "items": records,
  }


def _item_errors(item: xloop_item_pb2.XLoopItem) -> list[str]:
  """Returns what is wrong with one item, without running its code."""
  errors: list[str] = []
  if item.kernel_type not in _INPUT_ENTRY_POINTS:
    errors.append(
        "kernel_type: must be JAX or TORCH, got"
        f" {xloop_item_pb2.KernelType.Name(item.kernel_type)}"
    )
  if not item.reference_code:
    errors.append("reference_code: missing")
  for role in input_utils.ROLES:
    code = input_utils.code_for_role(item, role)
    if code:
      errors.extend(_source_errors(f"{role}_code", code, _MODEL_ENTRY_POINTS))
    errors.extend(
        _module_errors(
            f"{role}_auxiliary_modules",
            input_utils.auxiliary_modules_for_role(item, role),
        )
    )
  if not item.input_generation_configs:
    errors.append("input_generation_configs: needs at least one config")
  input_entry_points = _INPUT_ENTRY_POINTS.get(
      item.kernel_type, _INPUT_ENTRY_POINTS[xloop_item_pb2.KernelType.JAX]
  )
  for name, config in sorted(item.input_generation_configs.items()):
    errors.extend(_config_errors(name, config, input_entry_points))
  for i, environment in enumerate(item.execution_environments):
    for env_name in sorted(environment.env):
      label = f"execution_environments[{i}].env"
      if not _ENV_NAME.fullmatch(env_name):
        errors.append(f"{label}: {env_name!r} is not a variable name")
      elif env_lib.is_engine_owned(env_name):
        errors.append(
            f"{label}: {env_name} is set by the engine, not by an item"
        )
  return errors


def _config_errors(
    name: str,
    config: xloop_item_pb2.InputGenerationConfig,
    entry_points: _Sequence[str],
) -> list[str]:
  """Returns what is wrong with one input-generation config."""
  label = f"input_generation_configs[{name}]"
  errors: list[str] = []
  if config.input_generation_code:
    errors.extend(
        _source_errors(
            f"{label}.input_generation_code",
            config.input_generation_code,
            entry_points,
        )
    )
  else:
    errors.append(f"{label}.input_generation_code: missing")
  for tolerance, value in zip(
      ("atol", "rtol"), input_utils.tolerances(config), strict=True
  ):
    if value is not None and not (math.isfinite(value) and value >= 0):
      errors.append(
          f"{label}.{tolerance}: must be finite and not negative, got {value}"
      )
  errors.extend(
      _module_errors(
          f"{label}.auxiliary_modules", config.auxiliary_modules.modules
      )
  )
  return errors


def _module_errors(label: str, modules: _Mapping[str, str]) -> list[str]:
  """Checks the names and the syntax of auxiliary modules."""
  errors: list[str] = []
  for name, source in sorted(modules.items()):
    parts = name.split(".")
    if not all(p.isidentifier() and not keyword.iskeyword(p) for p in parts):
      errors.append(f"{label}: {name!r} is not a dotted Python module name")
      continue
    errors.extend(_source_errors(f"{label}[{name}]", source, ()))
  return errors


def _source_errors(
    label: str, source: str, entry_points: _Sequence[str]
) -> list[str]:
  """Parses one module and checks that it defines one of `entry_points`.

  Args:
    label: Where the source comes from, for error messages.
    source: The module source.
    entry_points: Names the module must define one of. Empty checks only the
      syntax.

  Returns:
    The errors, empty if the module is fine.
  """
  try:
    tree = ast.parse(source, filename=label)
  except SyntaxError as e:
    return [f"{label}: line {e.lineno}: {e.msg}"]
  except ValueError as e:  # For example, a null byte in the source.
    return [f"{label}: {e}"]
  if not entry_points:
    return []
  names, has_star_import = _module_level_names(tree)
  if has_star_import or names.intersection(entry_points):
    return []
  wanted = " or ".join(f"{name}()" for name in entry_points)
  return [f"{label}: must define {wanted}"]


def _module_level_names(tree: ast.Module) -> tuple[set[str], bool]:
  """Returns the names a module binds outside functions and classes.

  Args:
    tree: The parsed module.

  Returns:
    The names, and whether the module has a `from ... import *`, which can
    bind any name.
  """
  names: set[str] = set()
  has_star_import = False
  pending: list[ast.AST] = list(tree.body)
  while pending:
    node = pending.pop()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      names.add(node.name)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
      for alias in node.names:
        if alias.name == "*":
          has_star_import = True
        else:
          names.add(alias.asname or alias.name.partition(".")[0])
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      for target in targets:
        names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    elif isinstance(
        node, (ast.If, ast.Try, ast.With, ast.For, ast.While, ast.excepthandler)
    ):
      pending.extend(
          child
          for child in ast.iter_child_nodes(node)
          if isinstance(child, (ast.stmt, ast.excepthandler))
      )
  return names, has_star_import


def _item_summary(
    output_dir: str, item: xloop_item_pb2.XLoopItem, index: int
) -> dict[str, Any]:
  """Condenses one item's results into a JSON-friendly record.

  `*_outputs_match_reference` is null when the role's outputs were not
  checked or the role did not run next to the reference. `verdict` is
  "faster", "slower", "no change", "invalid", or "" when there is none.
  `outputs_sqnr_status` holds the worst SQNR status of each candidate with an
  SQNR report, e.g. "exact", which has no value in `outputs_min_sqnr_db`.
  `outputs_sqnr_passed` says whether each such candidate passed its reports.
  `optimized_speedup` holds the optimized role against the reference over the
  item (see `_speedup_record`), or null when that role did not run, and
  `optimized_config_speedups` the same for each config.

  Args:
    output_dir: The run's output directory.
    item: An executed item.
    index: The item's position in the run.

  Returns:
    The record.
  """
  report = item.execution_report
  errors = {
      name: result.error_message
      for name, result in item.execution_results.items()
      if result.error_message
  }
  candidates = ("custom", "optimized")
  return {
      "name": item.name,
      "id": item.id,
      "status": xloop_item_pb2.CodeStatus.Name(report.execution_status),
      **{
          f"{role}_outputs_match_reference": _optional_field(
              report, f"{role}_outputs_match_reference"
          )
          for role in candidates
      },
      "gmean_speedup_over_reference": report.gmean_speedup_over_reference,
      "median_speedup_over_reference": report.median_speedup_over_reference,
      "speedup_lower_bound": report.speedup_lower_bound,
      "speedup_upper_bound": report.speedup_upper_bound,
      "speedup_noise_band": report.speedup_noise_band,
      "verdict": summarize_results_lib.verdict_label(report.verdict),
      "verdict_note": report.verdict_note,
      "speedup_reliable": summarize_results_lib.speedup_reliable(item),
      "gmean_speedup_over_optimized": report.gmean_speedup_over_optimized,
      "gmean_speedup_optimized_over_reference": (
          report.gmean_speedup_optimized_over_reference
      ),
      "optimized_speedup": (
          _speedup_record(report.optimized_speedup)
          if report.HasField("optimized_speedup")
          else None
      ),
      "optimized_config_speedups": {
          name: _speedup_record(entry)
          for name, entry in sorted(report.optimized_config_speedups.items())
      },
      "outputs_max_ulp": _role_values(report, candidates, "outputs_max_ulp"),
      "outputs_min_sqnr_db": _role_values(
          report, candidates, "outputs_min_sqnr_db"
      ),
      "outputs_sqnr_status": {
          role: summarize_results_lib.sqnr_status_label(status)
          for role, status in _role_values(
              report, candidates, "outputs_sqnr_status"
          ).items()
      },
      "outputs_sqnr_passed": _role_values(
          report, candidates, "outputs_sqnr_passed"
      ),
      **{
          f"{role}_trace_matched_execution_times": dict(
              getattr(report, f"{role}_trace_matched_execution_times")
          )
          for role in input_utils.ROLES
      },
      "trace_dirs": _trace_dirs(output_dir, item, index),
      "errors": errors,
  }


def _optional_field(
    report: (
        xloop_item_pb2.ExecutionReport
        | xloop_item_pb2.ExecutionReport.ConfigSpeedup
    ),
    field: str,
) -> Any:
  """Returns a field of a report message, or None when it is not set."""
  return getattr(report, field) if report.HasField(field) else None


def _speedup_record(
    entry: xloop_item_pb2.ExecutionReport.ConfigSpeedup,
) -> dict[str, Any]:
  """Condenses a `ConfigSpeedup` into a JSON-friendly record.

  Args:
    entry: The speedup of a candidate role against the reference.

  Returns:
    `median_speedup_over_reference`, `speedup_lower_bound`,
    `speedup_upper_bound` and `speedup_noise_band` (null when not set),
    `verdict` (as in `_item_summary`), `verdict_note`, `paired_samples` and
    `scored` (null when not set).
  """
  return {
      **{
          field: _optional_field(entry, field)
          for field in (
              "median_speedup_over_reference",
              "speedup_lower_bound",
              "speedup_upper_bound",
              "speedup_noise_band",
          )
      },
      "verdict": summarize_results_lib.verdict_label(entry.verdict),
      "verdict_note": entry.verdict_note,
      "paired_samples": entry.paired_samples,
      "scored": _optional_field(entry, "scored"),
  }


def _role_values(
    report: xloop_item_pb2.ExecutionReport,
    roles: _Sequence[str],
    suffix: str,
) -> dict[str, Any]:
  """Returns `{role: report.<role>_<suffix>}` for the fields that are set."""
  return {
      role: getattr(report, f"{role}_{suffix}")
      for role in roles
      if report.HasField(f"{role}_{suffix}")
  }


def _trace_dirs(
    output_dir: str, item: xloop_item_pb2.XLoopItem, index: int
) -> dict[str, str]:
  """Maps `<config>/<role>` to the trace directory the engine wrote.

  Reconstructed from the run layout rather than read back from the item,
  because the directory is what the downstream analyses are pointed at and
  it must be reported even for roles the item does not record a result for.

  Args:
    output_dir: Run root, as passed to `xloop_run`.
    item: Executed item.
    index: The item's position in the input file.

  Returns:
    Mapping of `<config>/<role>` to directory, for those that exist on disk.
  """
  label = xloop_lib.item_label(item, index)
  out: dict[str, str] = {}
  for config_name in item.execution_results:
    for role in input_utils.ROLES:
      candidate = xloop_lib.profile_dir(output_dir, label, config_name, role)
      if os.path.isdir(candidate):
        out[f"{config_name}/{role}"] = candidate
  return out


def _params_of_kind(
    subcommand: collections.abc.Callable[..., Any], kind: type[Any]
) -> frozenset[str]:
  """Returns the subcommand's parameters annotated `kind` or `kind | None`."""
  parameters = inspect.signature(subcommand, eval_str=True).parameters
  return frozenset(
      name
      for name, param in parameters.items()
      if param.annotation is kind
      or (
          isinstance(param.annotation, types.UnionType)
          and set(param.annotation.__args__) == {kind, types.NoneType}
      )
  )


def _text_params(
    subcommand: collections.abc.Callable[..., Any],
) -> frozenset[str]:
  """Returns the subcommand's parameters whose values Fire must keep as text.

  These are the parameters annotated `str`, and the comma-list parameters
  annotated `str | Sequence[str]`, each also with `| None`. Fire would read
  `--roles=123` as a number and `--roles=a,b` as a tuple.

  Args:
    subcommand: The subcommand function.

  Returns:
    The parameter names.
  """
  text_types = {str, _Sequence[str]}
  names = set()
  for name, param in inspect.signature(
      subcommand, eval_str=True
  ).parameters.items():
    annotation = param.annotation
    if isinstance(annotation, types.UnionType):
      members = set(annotation.__args__) - {types.NoneType}
    else:
      members = {annotation}
    if members and members <= text_types:
      names.add(name)
  return frozenset(names)


def _unquoted_text(value: str) -> str:
  """Returns `value` without one level of Python string quotes, if it has them.

  A comma list such as `--roles='reference,custom'` that reaches the program
  with its quotes, for example from a launcher that does not use a shell, is
  read as the text inside the quotes. Any other value is kept as it is.

  Args:
    value: The flag value from the command line.

  Returns:
    The text to give to the subcommand.
  """
  try:
    literal = ast.literal_eval(value)
  # `literal_eval` raises ValueError, SyntaxError, TypeError (`{[]: 1}`),
  # MemoryError or RecursionError for text that is not a plain literal.
  except Exception:  # pylint: disable=broad-exception-caught
    return value
  return literal if isinstance(literal, str) else value


@contextlib.contextmanager
def _stdout_to_stderr() -> collections.abc.Iterator[None]:
  """Sends what this process and its children write to stdout to stderr.

  Stdout carries only the JSON result. Worker output, `--verbose` logs and
  stray prints from user code go to stderr instead. Both the Python stream
  and file descriptor 1 are redirected, so child processes that inherit the
  descriptor are covered too.

  Yields:
    Nothing. Stdout is restored when the block ends.
  """
  sys.stdout.flush()
  try:
    saved_fd = os.dup(1)
    os.dup2(2, 1)
  except OSError:
    saved_fd = None  # No file descriptor 1 or 2: redirect Python only.
  try:
    with contextlib.redirect_stdout(sys.stderr):
      yield
  finally:
    if saved_fd is not None:
      if sys.__stdout__ is not None:
        sys.__stdout__.flush()
      os.dup2(saved_fd, 1)
      os.close(saved_fd)


def _printed_as_json(
    subcommand: collections.abc.Callable[..., Any],
) -> collections.abc.Callable[..., Any]:
  """Wraps a subcommand so that Fire prints its result as JSON.

  Every subcommand returns a JSON-serializable dictionary. Fire prints a
  dictionary as `key: value` lines, which a script cannot parse reliably, so
  the binary prints indented JSON instead, as `xprof` does. The module-level
  functions still return dictionaries for programmatic callers.

  While the subcommand runs, stdout goes to stderr, so the JSON is the only
  thing on stdout.

  Args:
    subcommand: A function that returns a JSON-serializable value.

  Returns:
    A function with the same signature, so Fire parses the same flags, that
    returns the value as JSON text.
  """

  # `functools.wraps` sets `__wrapped__`, and Fire reads the signature through
  # it, so the flags stay the same.
  @functools.wraps(subcommand)
  def wrapper(*args, **kwargs) -> str:
    with _stdout_to_stderr():
      result = subcommand(*args, **kwargs)
    return json.dumps(result, indent=2)

  return wrapper


class InvalidItemsError(Exception):
  """An items file in which at least one item has an error.

  Attributes:
    items: The per-item records of `xloop_validate`.
  """

  def __init__(self, message: str, items: _Sequence[_Mapping[str, Any]]):
    """Initializes the instance.

    Args:
      message: What is wrong, in one line.
      items: The per-item records of `xloop_validate`.
    """
    super().__init__(message)
    self.items = items


def _failing_when_invalid(
    subcommand: collections.abc.Callable[..., dict[str, Any]],
) -> collections.abc.Callable[..., dict[str, Any]]:
  """Wraps `xloop_validate` so that an invalid file exits non-zero.

  Args:
    subcommand: `xloop_validate`, or a function with the same result shape.

  Returns:
    A function with the same signature that returns the result when every
    item is valid.
  """

  @functools.wraps(subcommand)
  def wrapper(*args, **kwargs) -> dict[str, Any]:
    result = subcommand(*args, **kwargs)
    if result["status"] != _STATUS_OK:
      raise InvalidItemsError(
          f"{result['num_invalid']} of {result['num_items']} items are invalid",
          result["items"],
      )
    return result

  return wrapper


_SUBCOMMANDS = types.MappingProxyType({
    "run": xloop_run,
    "capture": xloop_capture,
    "summarize": xloop_summarize,
    "chips": xloop_chips,
    "pack": xloop_pack,
    "doctor": xloop_doctor,
    "validate": xloop_validate,
    "version": xloop_version,
})


class XLoopCli:
  """Subcommands of the `xloop` binary."""

  def __init__(self):
    """Initializes the subcommands."""
    self.run = _printed_as_json(xloop_run)
    self.capture = _printed_as_json(xloop_capture)
    self.summarize = _printed_as_json(xloop_summarize)
    self.chips = _printed_as_json(xloop_chips)
    self.pack = _printed_as_json(xloop_pack)
    self.doctor = _printed_as_json(xloop_doctor)
    self.validate = _printed_as_json(_failing_when_invalid(xloop_validate))
    self.version = _printed_as_json(xloop_version)


class UsageError(Exception):
  """A flag combination that the command does not support."""


class EnvironmentCheckError(Exception):
  """The host cannot run the item as it is set up.

  Attributes:
    fix: What the user runs to fix the host.
  """

  def __init__(self, message: str, fix: str = ""):
    super().__init__(message)
    self.fix = fix


def _host_view() -> doctor_lib.HostView:
  """Returns the view of this host that the checks read. A test seam."""
  return doctor_lib.HostView(environ=dict(os.environ))


def _check_host_before_run(view: doctor_lib.HostView) -> None:
  """Runs the cheap `xloop doctor` checks that would make a run hang.

  On a Compute Engine VM with TPU chips but without the TPU metadata, the TPU
  runtime retries the metadata server without end, so every worker hangs.

  Args:
    view: The host.

  Raises:
    EnvironmentCheckError: If a check fails, with the fix from `xloop doctor`.
  """
  num_chips = len(doctor_lib.sysfs_tpu_slots(view))
  if not num_chips:
    return  # No TPU runtime to hang, and no metadata request is needed.
  check = doctor_lib.check_gce_metadata(view, num_chips)
  if check.status == doctor_lib.STATUS_FAIL:
    raise EnvironmentCheckError(
        f"{check.name}: {check.detail}. The run did not start. Apply the fix,"
        " or pass --skip_env_check to run anyway. `xloop doctor` runs every"
        " check.",
        fix=check.fix or "",
    )


def _emit_error(
    reason: str,
    message: str,
    exit_code: int,
    traceback_str: str | None = None,
    fix: str = "",
    details: _Mapping[str, Any] | None = None,
) -> None:
  """Emits structured JSON on stdout and a human-readable line on stderr.

  Mirrors `xprof_cli`'s error contract -- same keys, same exit codes -- so a
  caller driving both binaries can parse failures the same way.

  Args:
    reason: Stable machine-readable error category.
    message: Human-readable description.
    exit_code: Process exit status.
    traceback_str: Formatted traceback, for unexpected failures only.
    fix: What the user runs to fix the problem, if known.
    details: More keys for the JSON payload, such as per-item errors.
  """
  payload: dict[str, Any] = {
      "status": "ERROR",
      "reason": reason,
      "error": message,
  }
  if fix:
    payload["fix"] = fix
  if traceback_str:
    payload["traceback"] = traceback_str
  if details:
    payload.update(details)
  sys.stdout.write(json.dumps(payload, indent=2) + "\n")
  sys.stderr.write(f"{reason}: {message}\n")
  if fix:
    sys.stderr.write(f"Fix:\n{fix}\n")
  if traceback_str:
    sys.stderr.write(f"\n{traceback_str}\n")
  sys.exit(exit_code)


# Flags that may be given more than once. Fire keeps only the last value of a
# repeated flag, so `normalize_argv` passes all the values as one list.
_REPEATABLE_FLAGS = (
    "role_path",
    "inputs",
    "aux_dir",
    "env",
    "config_atol",
    "config_rtol",
    "xla_flag",
    "donate_argname",
    "scope_measurements",
)

# Short flags of a subcommand, and the long flag each stands for.
_SHORT_FLAGS = types.MappingProxyType({"pack": {"-o": "--output_path"}})

# Single-dash arguments that are not flags of a subcommand: help, and values
# such as `-1`.
_HELP_FLAGS = ("-h", "--help")
# The values that `--flag=<value>` accepts for a boolean flag, in any case.
_BOOLEAN_VALUES = types.MappingProxyType({
    "true": "True",
    "false": "False",
    "1": "True",
    "0": "False",
    "yes": "True",
    "no": "False",
})
_SINGLE_DASH_FLAG = re.compile(r"-[A-Za-z]")


def _is_fire_flag(token: str) -> bool:
  """Returns whether Fire reads `token` as a flag rather than a value."""
  return token.startswith("--") or bool(_SINGLE_DASH_FLAG.match(token))


def _negated_boolean(key: str, booleans: collections.abc.Set[str]) -> str:
  """Returns the boolean flag that `key` negates, or "" if none.

  Accepts `nouse_chip_broker` and `no_use_chip_broker`, the second being
  what `--no-use-chip-broker` becomes.

  Args:
    key: A flag name with dashes replaced by underscores.
    booleans: The boolean flags of the subcommand.

  Returns:
    The negated flag's name, or "" if `key` negates no boolean flag.
  """
  if not key.startswith("no") or key in booleans:
    return ""
  name = key[2:].removeprefix("_")
  return name if name in booleans else ""


@dataclasses.dataclass(frozen=True)
class _Token:
  """One argument of the command line, as `normalize_argv` reads it.

  Attributes:
    text: The argument as given, for arguments that are passed on unchanged.
    key: The parameter that a known flag sets. Empty for other arguments.
    value: The flag's value, as given.
    positional: Whether the argument is a positional value.
  """

  text: str = ""
  key: str = ""
  value: str = ""
  positional: bool = False


def _tokens(
    args: _Sequence[str],
    short: _Mapping[str, str],
    params: collections.abc.Set[str],
    booleans: collections.abc.Set[str],
) -> list[_Token]:
  """Splits the arguments after the subcommand into flags and values.

  A known flag without `=` takes the next argument as its value, as Fire
  does, unless it is boolean or the next argument is a flag. A repeatable
  flag takes the next argument in any case.

  Args:
    args: The arguments after the subcommand name, before any `--`.
    short: The subcommand's short flags, and the long flag each stands for.
    params: The subcommand's parameters.
    booleans: Its boolean parameters.

  Returns:
    One token per flag or value.

  Raises:
    fire.core.FireError: If a repeatable flag at the end has no value, or a
      boolean flag has a value that is not true or false.
  """
  tokens: list[_Token] = []
  i = 0
  while i < len(args):
    flag, sep, value = args[i].partition("=")
    flag = short.get(flag, flag)
    i += 1
    if not _is_fire_flag(flag):
      tokens.append(_Token(text=args[i - 1], positional=True))
      continue
    key = flag[2:].replace("-", "_") if flag.startswith("--") else ""
    negated = _negated_boolean(key, booleans) if key and not sep else ""
    if negated:
      tokens.append(_Token(key=negated, value="False"))
    elif key not in params:
      tokens.append(_Token(text=args[i - 1]))  # `_check_known_flags` decides.
    elif sep and key in booleans:
      # Fire would read `false` as the string "false", which is truthy.
      boolean = _BOOLEAN_VALUES.get(value.lower())
      if boolean is None:
        raise fire.core.FireError(f"--{key} needs true or false, not {value!r}")
      tokens.append(_Token(key=key, value=boolean))
    elif sep:
      tokens.append(_Token(key=key, value=value))
    elif key in booleans:
      tokens.append(_Token(key=key, value="True"))
    elif i < len(args) and (
        key in _REPEATABLE_FLAGS or not _is_fire_flag(args[i])
    ):
      # A repeatable flag always takes the next argument, so that a value
      # such as `--xla_flag --xla_foo=1` works.
      tokens.append(_Token(key=key, value=args[i]))
      i += 1
    elif key in _REPEATABLE_FLAGS:
      raise fire.core.FireError(f"--{key} needs a value")
    else:
      tokens.append(_Token(text=args[i - 1]))
  return tokens


def normalize_argv(args: _Sequence[str]) -> list[str]:
  """Rewrites the command line so that Fire reads each value as intended.

  Fire parses every value as a Python literal, so `--output_dir=123` would
  arrive as a number and `a,b` as a tuple. And Fire keeps only the last
  value of a repeated flag.

  Args:
    args: The command line after the program name.

  Returns:
    The command line with each short flag of the subcommand replaced by its
    long form, each negated boolean flag (`--noflag`, `--no-flag`) given as
    `--flag=False`, each value of a parameter annotated `str` quoted as a
    Python string literal so that Fire keeps it as text, and each repeatable
    flag given once, as a list literal of all its values. Values are never
    joined or split at commas. Arguments after a bare `--`, and everything
    for an unknown subcommand, are kept as they are.

  Raises:
    fire.core.FireError: If a repeatable flag at the end has no value, or a
      boolean flag has a value that is not true or false.
  """
  args = list(args)
  tail: list[str] = []
  if "--" in args:
    split = args.index("--")
    args, tail = args[:split], args[split:]
  subcommand = _SUBCOMMANDS.get(args[0]) if args else None
  if subcommand is None:
    return args + tail
  params = list(inspect.signature(subcommand).parameters)
  strings = _text_params(subcommand)
  comma_lists = strings - _params_of_kind(subcommand, str)
  tokens = _tokens(
      args[1:],
      _SHORT_FLAGS.get(args[0], {}),
      frozenset(params),
      _params_of_kind(subcommand, bool),
  )

  # Fire gives positional values, in order, to the parameters that no flag
  # sets.
  named = {token.key for token in tokens if token.key}
  free_params = iter(p for p in params if p not in named)
  out = [args[0]]
  repeated: dict[str, list[str]] = {}
  # Where each repeatable flag goes in `out`: the position of its first use.
  slots: dict[str, int] = {}
  for token in tokens:
    if token.positional:
      param = next(free_params, "")
      out.append(repr(token.text) if param in strings else token.text)
    elif not token.key:
      out.append(token.text)
    elif token.key in _REPEATABLE_FLAGS:
      if token.key not in slots:
        slots[token.key] = len(out)
        repeated[token.key] = []
        out.append("")  # Filled in below.
      repeated[token.key].append(token.value)
    elif token.key in comma_lists:
      out.append(f"--{token.key}={_unquoted_text(token.value)!r}")
    elif token.key in strings:
      out.append(f"--{token.key}={token.value!r}")
    else:
      out.append(f"--{token.key}={token.value}")
  for key, slot in slots.items():
    # Fire parses a Python list literal into a list of strings.
    out[slot] = f"--{key}={repeated[key]!r}"
  return out + tail


def _check_known_flags(args: _Sequence[str]) -> None:
  """Rejects a flag that the subcommand does not take, before it runs.

  Fire calls the subcommand first and reports flags it could not use only
  afterwards, so a mistyped flag would let a long benchmark run to the end and
  then fail. Fire would also take a single-dash flag such as `-n` as any
  parameter that starts with that letter, so those are rejected too.

  Args:
    args: The normalized command line after the program name.

  Raises:
    fire.core.FireError: If a flag before `--` is not a parameter of the
      subcommand, or negates a parameter that is not boolean.
  """
  if not args:
    return
  subcommand = _SUBCOMMANDS.get(args[0])
  if subcommand is None:
    return  # Fire reports an unknown subcommand.
  known = set(inspect.signature(subcommand).parameters)
  booleans = _params_of_kind(subcommand, bool)
  flags_list = ", ".join("--" + k for k in sorted(known))
  short = _SHORT_FLAGS.get(args[0], {})
  for arg in args[1:]:
    if arg == "--":
      return
    if arg in _HELP_FLAGS:
      continue
    if not arg.startswith("--"):
      flag = arg.partition("=")[0]
      if _SINGLE_DASH_FLAG.match(flag) and flag not in short:
        raise fire.core.FireError(
            f"`xloop {args[0]}` has no flag {flag}. Its flags are {flags_list}"
        )
      continue
    key = arg[2:].partition("=")[0].replace("-", "_")
    if key not in known and not _negated_boolean(key, booleans):
      raise fire.core.FireError(
          f"`xloop {args[0]}` has no flag --{key}. Its flags are {flags_list}"
      )


def _is_worker_error(error: Exception) -> bool:
  """Returns whether `error` is the engine's report of an item that can't run.

  Args:
    error: The error that ended the subcommand.

  Returns:
    True if it is a `xloop_worker_lib.WorkerError`.
  """
  return isinstance(error, xloop_worker_lib.WorkerError)


def _fire_usage_message(exit_error: fire.core.FireExit) -> str:
  """Returns the usage error Fire found, from the trace on its exit."""
  trace = exit_error.trace
  if trace is not None and trace.HasError():
    return trace.elements[-1].ErrorAsStr()
  return f"invalid command line (exit code {exit_error.code})"


def main(argv=None) -> None:
  """Entry point for the `xloop` binary."""
  if argv is None:
    argv = sys.argv
  try:
    command = normalize_argv(argv[1:]) if argv else None
    _check_known_flags(command or [])
    fire.Fire(XLoopCli(), command=command, name="xloop")
  except fire.core.FireExit as e:
    # Fire reports a usage error by printing it and raising FireExit, a
    # SystemExit. Code 0 is a help request, which Fire already printed.
    if e.code:
      _emit_error("USAGE_ERROR", _fire_usage_message(e), _EXIT_USAGE_ERROR)
    raise
  except InvalidItemsError as e:
    _emit_error(
        "INVALID_VALUE",
        str(e),
        _EXIT_INVALID_VALUE,
        details={"items": e.items},
    )
  except (fire.core.FireError, UsageError) as e:
    _emit_error("USAGE_ERROR", str(e), _EXIT_USAGE_ERROR)
  except EnvironmentCheckError as e:
    _emit_error("USER_ERROR", str(e), _EXIT_USER_ERROR, fix=e.fix)
  except (multihost_lib.MultihostError, ImportError) as e:
    # The hosts of a multi-host run disagree, or a package the run needs is
    # not installed. The user fixes the setup.
    _emit_error("USER_ERROR", str(e), _EXIT_USER_ERROR)
  except sink_lib.SinkError as e:
    # Only `--output_uri` checks raise it here: `_upload` reports copy errors
    # in the result.
    _emit_error("INVALID_VALUE", str(e), _EXIT_INVALID_VALUE)
  except OSError as e:
    _emit_error("PATH_ERROR", str(e), _EXIT_PATH_ERROR)
  except ValueError as e:
    _emit_error("INVALID_VALUE", str(e), _EXIT_INVALID_VALUE)
  except Exception as e:  # pylint: disable=broad-exception-caught
    if _is_worker_error(e):
      # An item that cannot run, reported by the engine.
      _emit_error("USER_ERROR", str(e), _EXIT_USER_ERROR)
    else:
      # The CLI's JSON error contract covers every failure, defects included.
      logging.exception("Unhandled defect in xloop_cli")
      _emit_error(
          "INTERNAL_ERROR",
          str(e),
          _EXIT_INTERNAL_ERROR,
          traceback_str=traceback.format_exc().strip(),
      )


if __name__ == "__main__":
  main(sys.argv)
