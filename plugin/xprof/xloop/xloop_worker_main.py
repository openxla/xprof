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
"""Command-line entry point for XLoop worker processes.

Two modes:

  * `--child`: run one timed block of one role and send the result over the
    inherited pipe `--result_fd`. The per-task secrets come from the inherited
    file `--secrets_fd`, never from the command line. The task parent starts
    these.
  * otherwise: run one whole task (`xloop_worker_lib.run_task`), which starts
    the children itself.

Kept separate from `xloop_worker_lib` on purpose. Flag definitions are global
process state, and flags defined at import time would be inherited by every
binary that transitively imports the library -- including the `xprof` CLI.
"""

from __future__ import annotations

import collections.abc
import json
import os
import signal
import sys
from typing import Any

from absl import app
from absl import flags

from xprof.xloop import compare_lib
from xprof.xloop import input_utils
from xprof.xloop import sqnr_report_lib
from xprof.xloop import xloop_worker_lib

_Sequence = collections.abc.Sequence

_ITEM_PATH = flags.DEFINE_string(
    "item_path", "", "Path to the XLoopItem to execute."
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", "", "Directory for traces and results."
)
_CONFIG_NAME = flags.DEFINE_string(
    "config_name", "", "Input-generation config to run. Empty means the first."
)
_ROLES = flags.DEFINE_list(
    "roles", list(input_utils.ROLES), "Implementation roles to execute."
)
_NUM_WARMUPS = flags.DEFINE_integer("num_warmups", 3, "Untimed iterations.")
_NUM_EXECUTIONS = flags.DEFINE_integer(
    "num_executions", 10, "Timed iterations."
)
_SEED = flags.DEFINE_integer("seed", 0, "Input-generation seed.")
_NUM_BLOCKS = flags.DEFINE_integer(
    "num_blocks",
    2,
    "Timed blocks per role when more than one role runs. The blocks of the"
    " roles alternate, so a drift of the device over time does not favor one"
    " role.",
)
_XPARITY_ULP = flags.DEFINE_boolean(
    "xparity_ulp",
    False,
    "Also report how far each role's outputs are from the reference outputs,"
    " in ULPs. For information only: the correctness verdict does not change.",
)
_XPARITY_SQNR = flags.DEFINE_boolean(
    "xparity_sqnr",
    False,
    "Also report the SQNR of each role's output leaves against the reference"
    " with xparity's checks. Report only, unless enforced.",
)
_XPARITY_SQNR_MIN_DB = flags.DEFINE_string(
    "xparity_sqnr_min_db",
    "auto",
    "The SQNR floor: auto for the floor of each leaf's dtype, or a positive dB"
    " value.",
)
_XPARITY_SQNR_ENFORCE = flags.DEFINE_boolean(
    "xparity_sqnr_enforce",
    False,
    "Make a sample whose SQNR report fails a mismatch. Turns the report on.",
)
_XPARITY_SQNR_STRICT = flags.DEFINE_boolean(
    "xparity_sqnr_strict",
    True,
    "Run xparity's checks beyond the SQNR floor.",
)
_MIN_SQNR_DB = flags.DEFINE_string(
    "min_sqnr_db",
    "",
    "Enforce the SQNR report at this floor: auto or a dB value. Not with"
    " --xparity_sqnr_min_db or --noxparity_sqnr_enforce.",
)
_CORRECTNESS_CHECKS = flags.DEFINE_list(
    "correctness_checks",
    None,
    "The numeric checks of float outputs, any of allclose, ulp and sqnr,"
    " comma-separated. Every check must pass. Replaces the item's"
    " CORRECTNESS. Unset uses the item's set, else allclose.",
)
_MAX_ULP = flags.DEFINE_integer(
    "max_ulp",
    None,
    "The ULP limit of the ulp check for float outputs, in place of xparity's"
    " contract of each dtype. Adds ulp to the checks.",
    lower_bound=0,
)
_SAMPLED_CHECK_ELEMENTS = flags.DEFINE_integer(
    "sampled_check_elements",
    None,
    "With the ulp check, measure a strided sample of at most this many"
    " elements of a role's outputs over all samples, and at least one element"
    " of each leaf, in place of every element. The report declares the sample."
    " Unset measures every element.",
    lower_bound=1,
)
_TIMING_MODE = flags.DEFINE_enum(
    "timing_mode",
    "module",
    ["module", "window"],
    "How a sample's device time is read from the trace.",
)
_TIMING_MODE_EXPLICIT = flags.DEFINE_boolean(
    "timing_mode_explicit",
    False,
    "Keep module mode even for an item with a skip_jit role.",
)
_ROLE_PATH = flags.DEFINE_multi_string(
    "role_path",
    [],
    "`<role>=<dir>`: a trusted package directory for one role. Put first on"
    " the import path of that role's children only.",
)
_WORKER_TIMEOUT_SEC = flags.DEFINE_float(
    "worker_timeout_sec",
    xloop_worker_lib.DEFAULT_WORKER_TIMEOUT_SEC,
    "Time budget of the task. At the deadline the children are killed and the"
    " task status is TIMEOUT.",
)
_BLOCK_WARMUPS = flags.DEFINE_integer(
    "block_warmups",
    xloop_worker_lib.DEFAULT_BLOCK_WARMUPS,
    "Warmup samples of a role's later blocks, at most num_warmups. Negative"
    " runs all num_warmups.",
)
_WARM_INPUT_CACHE = flags.DEFINE_boolean(
    "warm_input_cache",
    True,
    "Compile the input programs once, in a child of their own.",
)
_IN_PROCESS = flags.DEFINE_boolean(
    "in_process",
    False,
    "Run every block in this process, without isolation. For debugging.",
)
_VERBOSE = flags.DEFINE_boolean(
    "verbose",
    False,
    "Let the children write to this process's stderr instead of their"
    " child.log files. Stdout stays free of child output.",
)
_ONE_TENSOR_CORE = flags.DEFINE_boolean(
    "one_tensor_core",
    False,
    "The item may use only one TensorCore per chip. A role timed on, or that"
    " runs a module on, another TensorCore fails its timing.",
)
_SCOPE_MEASUREMENTS = flags.DEFINE_list(
    "scope_measurements",
    [],
    "Named scopes to time inside each sample: exact names or re:<regex>.",
)
_ALL_SCOPES_MIN_FRACTION = flags.DEFINE_float(
    "all_scopes_min_fraction",
    None,
    "Also time every named scope that takes at least this fraction of the"
    " median sample, in (0, 1]. Unset means no discovery.",
)

# Flags of `--child` mode, set by the task parent.
_CHILD = flags.DEFINE_boolean(
    "child", False, "Run one block of one role. Set by the engine."
)
_ITEM_SHA256 = flags.DEFINE_string(
    "item_sha256", "", "SHA-256 of the item file."
)
_BLOCK = flags.DEFINE_integer("block", 0, "Block index.")
_POSITIONS = flags.DEFINE_list("positions", [], "Sample positions to time.")
_REWARM_SAMPLES = flags.DEFINE_integer(
    "rewarm_samples", 0, "Warmup samples to run again before the block."
)
_TRACE_DIR = flags.DEFINE_string("trace_dir", "", "The block's trace dir.")
_WORK_DIR = flags.DEFINE_string("work_dir", "", "The block's module dir.")
_WARMUP_RUNS = flags.DEFINE_integer(
    "warmup_runs", -1, "Warmup samples before the block. Negative runs all."
)
_INPUTS_ONLY = flags.DEFINE_boolean(
    "inputs_only", False, "Run only the input-generation code."
)
_HOST_INPUTS_PATH = flags.DEFINE_string(
    "host_inputs_path", "", "The host-made inputs file of the task, if any."
)
_HOST_INPUTS_FD = flags.DEFINE_integer(
    "host_inputs_fd",
    -1,
    "Inherited sealed memory file of the host-made inputs, in place of"
    " --host_inputs_path.",
)
_HOST_INPUT_KEYS_FD = flags.DEFINE_integer(
    "host_input_keys_fd",
    -1,
    "Inherited sealed memory file of the sample keys of the host-made inputs.",
)
_HOST_PREP = flags.DEFINE_boolean(
    "host_prep", False, "Make the host inputs and the float64 oracle."
)
_ORACLE_PREP = flags.DEFINE_boolean(
    "oracle_prep", False, "Run the oracle of the item in a child of its own."
)
_ORACLE_ON_DEVICE = flags.DEFINE_boolean(
    "oracle_on_device",
    False,
    "With --oracle_prep, run the oracle on the device in float32.",
)
_RESULT_FD = flags.DEFINE_integer(
    "result_fd", -1, "Inherited pipe descriptor for the result."
)
_SECRETS_FD = flags.DEFINE_integer(
    "secrets_fd",
    -1,
    "Inherited file descriptor of the per-task secrets, which are not flags"
    " so that other processes cannot read them from the command line.",
)


def _role_paths(values: _Sequence[str]) -> dict[str, str]:
  """Parses `--role_path` values.

  Args:
    values: `<role>=<dir>` strings. The role is a role of the item or, for an
      oracle or host-inputs child, `xloop_worker_lib.ORACLE_CHILD` or
      `xloop_worker_lib.HOST_INPUTS_CHILD`, which get the reference's package
      path.

  Returns:
    The directory of each role.

  Raises:
    app.UsageError: If a value is malformed or names an unknown role.
  """
  known = (
      *input_utils.ROLES,
      xloop_worker_lib.ORACLE_CHILD,
      xloop_worker_lib.HOST_INPUTS_CHILD,
  )
  paths: dict[str, str] = {}
  for value in values:
    role, sep, path = value.partition("=")
    if not sep or role not in known or not path:
      raise app.UsageError(f"--role_path wants <role>=<dir>, got {value!r}")
    paths[role] = os.path.abspath(path)
  return paths


def _child_spec() -> xloop_worker_lib.ChildSpec:
  """Builds the spec of a `--child` run from the flags and the secrets file.

  Reads and closes the secrets file and the sealed host-made inputs, ties this
  process to its parent (`xloop_worker_lib.die_with_parent`), and keeps other
  processes from reading it (`xloop_worker_lib.make_undumpable`), before any
  code of the item runs.

  Returns:
    The spec.

  Raises:
    app.UsageError: If `--secrets_fd` is missing or its file is bad.
    SystemExit: If the parent that started this process is gone.
  """
  if _SECRETS_FD.value < 0:
    raise app.UsageError("--child needs --secrets_fd")
  try:
    secrets = xloop_worker_lib.read_child_secrets(_SECRETS_FD.value)
  except (OSError, ValueError) as e:
    raise app.UsageError(f"cannot read --secrets_fd: {e}") from e
  try:
    xloop_worker_lib.die_with_parent(secrets.parent_pid)
  except xloop_worker_lib.WorkerError as e:
    sys.exit(f"--child: {e}")
  xloop_worker_lib.make_undumpable()
  host_inputs_data: tuple[bytes, ...] = ()
  if _HOST_INPUTS_FD.value >= 0:
    try:
      host_inputs_data = xloop_worker_lib.read_host_input_fds(
          _HOST_INPUTS_FD.value, _HOST_INPUT_KEYS_FD.value
      )
    except OSError as e:
      raise app.UsageError(f"cannot read --host_inputs_fd: {e}") from e
  [role] = _single_role(_ROLES.value)
  role_paths = _role_paths(_ROLE_PATH.value)
  return xloop_worker_lib.ChildSpec(
      role=role,
      block=_BLOCK.value,
      positions=tuple(int(p) for p in _POSITIONS.value),
      rewarm_samples=_REWARM_SAMPLES.value,
      item_path=_ITEM_PATH.value,
      item_sha256=_ITEM_SHA256.value,
      config_name=_CONFIG_NAME.value,
      trace_dir=_TRACE_DIR.value,
      work_dir=_WORK_DIR.value,
      nonce=secrets.nonce,
      fingerprint_seed=secrets.fingerprint_seed,
      keep_output_positions=secrets.keep_output_positions,
      num_warmups=_NUM_WARMUPS.value,
      num_executions=_NUM_EXECUTIONS.value,
      seed=secrets.seed,
      timing_mode=_TIMING_MODE.value,
      role_path=role_paths.get(role, ""),
      digest_seed=secrets.digest_seed,
      warmup_runs=_WARMUP_RUNS.value,
      inputs_only=_INPUTS_ONLY.value,
      host_inputs_path=_HOST_INPUTS_PATH.value,
      host_inputs_data=host_inputs_data,
      host_prep=_HOST_PREP.value,
      oracle_prep=_ORACLE_PREP.value,
      oracle_on_device=_ORACLE_ON_DEVICE.value,
  )


def _single_role(roles: _Sequence[str]) -> list[str]:
  """Returns `roles` if it holds exactly one role, for a `--child` run.

  Args:
    roles: The value of `--roles`.

  Returns:
    `roles`, as a list of one.

  Raises:
    app.UsageError: If `roles` does not hold exactly one role.
  """
  if len(roles) != 1:
    raise app.UsageError(
        f"--child runs exactly one role, got --roles={','.join(roles)}"
    )
  return list(roles)


def _record_sigterm(output_dir: str) -> None:
  """Kills the children and writes a status file when the task gets SIGTERM.

  Installed only in this binary, never by the library, so an in-process run
  keeps the caller's handler. Installed only after `output_dir` passed
  `check_output_dir`.

  The handler may interrupt any code, so it uses only `os` calls on bytes
  made here in advance: no Python file objects, no JSON encoding. A status
  file from an earlier run is removed here, and the handler only creates the
  file, so it never overwrites the status that the task itself wrote.

  Args:
    output_dir: The task directory.
  """
  path = os.path.join(output_dir, xloop_worker_lib.STATUS_FILENAME)
  data = json.dumps({
      "status": "EXECUTE_ERROR",
      "error_message": (
          f"worker terminated by signal {int(signal.SIGTERM)} (SIGTERM)"
      ),
  }).encode("utf-8")
  open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
  open_flags |= getattr(os, "O_NOFOLLOW", 0)
  try:
    os.unlink(path)
  except OSError:
    pass  # Missing, or not removable: the handler's create then fails.

  def handler(signum: int, frame: Any) -> None:
    del frame
    # First, so that no child outlives this process with a chip lease.
    xloop_worker_lib.kill_active_children()
    try:
      fd = os.open(path, open_flags, 0o644)
      try:
        os.write(fd, data)
      finally:
        os.close(fd)
    except OSError:
      pass
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)

  signal.signal(signal.SIGTERM, handler)


def _install_sigterm_handler(output_dir: str) -> None:
  """Installs `_record_sigterm` if the task directory is safe to write.

  Args:
    output_dir: The task directory.
  """
  try:
    xloop_worker_lib.check_output_dir(output_dir)
  except xloop_worker_lib.WorkerError:
    return  # `run_task_reporting_failures` reports it, without writing.
  _record_sigterm(output_dir)


def _sqnr_options() -> sqnr_report_lib.SqnrOptions:
  """Returns the SQNR settings from the flags and the environment.

  Raises:
    app.UsageError: If the SQNR flags conflict or a floor is not valid.
  """
  try:
    return sqnr_report_lib.resolve_options(
        xparity_sqnr=_XPARITY_SQNR.value,
        xparity_sqnr_min_db=(
            _XPARITY_SQNR_MIN_DB.value if _XPARITY_SQNR_MIN_DB.present else None
        ),
        xparity_sqnr_enforce=(
            _XPARITY_SQNR_ENFORCE.value
            if _XPARITY_SQNR_ENFORCE.present
            else None
        ),
        xparity_sqnr_strict=_XPARITY_SQNR_STRICT.value,
        min_sqnr_db=_MIN_SQNR_DB.value if _MIN_SQNR_DB.present else None,
    )
  except ValueError as e:
    raise app.UsageError(str(e)) from e


def _correctness_checks() -> tuple[str, ...] | None:
  """Returns the checks of `--correctness_checks`, or None when unset.

  Raises:
    app.UsageError: If the flag names no check or an unknown one.
  """
  if _CORRECTNESS_CHECKS.value is None:
    return None
  try:
    return compare_lib.parse_checks(
        _CORRECTNESS_CHECKS.value, "--correctness_checks"
    )
  except ValueError as e:
    raise app.UsageError(str(e)) from e


def _task_options() -> xloop_worker_lib.TaskOptions:
  """Builds the options of a task run from the flags."""
  return xloop_worker_lib.TaskOptions(
      roles=tuple(_ROLES.value),
      num_warmups=_NUM_WARMUPS.value,
      num_executions=_NUM_EXECUTIONS.value,
      seed=_SEED.value,
      num_blocks=_NUM_BLOCKS.value,
      xparity_ulp=_XPARITY_ULP.value,
      sqnr=_sqnr_options(),
      correctness_checks=_correctness_checks(),
      max_ulp=_MAX_ULP.value,
      sampled_check_elements=_SAMPLED_CHECK_ELEMENTS.value,
      timing_mode=_TIMING_MODE.value,
      timing_mode_explicit=_TIMING_MODE_EXPLICIT.value,
      role_paths=_role_paths(_ROLE_PATH.value),
      worker_timeout_sec=_WORKER_TIMEOUT_SEC.value,
      in_process=_IN_PROCESS.value,
      verbose=_VERBOSE.value,
      one_tensor_core=_ONE_TENSOR_CORE.value,
      scope_measurements=tuple(_SCOPE_MEASUREMENTS.value),
      all_scopes_min_fraction=_ALL_SCOPES_MIN_FRACTION.value,
      block_warmups=(
          None if _BLOCK_WARMUPS.value < 0 else _BLOCK_WARMUPS.value
      ),
      warm_input_cache=_WARM_INPUT_CACHE.value,
  )


def main(argv: _Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"unexpected arguments: {argv[1:]}")
  if _CHILD.value:
    if _RESULT_FD.value < 0:
      raise app.UsageError("--child needs --result_fd")
    sys.exit(xloop_worker_lib.run_child(_child_spec(), _RESULT_FD.value))
  if not _ITEM_PATH.value or not _OUTPUT_DIR.value:
    raise app.UsageError("--item_path and --output_dir are required")
  _install_sigterm_handler(_OUTPUT_DIR.value)
  sys.exit(
      xloop_worker_lib.run_task_reporting_failures(
          _ITEM_PATH.value,
          _OUTPUT_DIR.value,
          _CONFIG_NAME.value,
          _task_options(),
      )
  )


if __name__ == "__main__":
  app.run(main)
