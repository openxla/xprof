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
"""Measures the SQNR of a candidate's outputs with xparity's checks.

The allclose check in `compare_lib` decides whether outputs match under the
item's `atol` and `rtol`. This module measures the signal-to-quantization-noise
ratio (SQNR) of every output leaf of every checked sample against the
reference, and runs xparity's checks on it: the floor, and in strict mode the
checks for downcasts, constant or mean-only outputs, skipped blocks and
single-element spikes. The math is xparity's `sqnr` module. This module only
pairs the leaves, applies the byte budget and merges the reports.

The report is for information only, unless the run enforces it. Then
`enforce_verdicts` turns each sample whose report failed into a mismatch.

The engine compares outputs in its parent process, on host copies of the
kept outputs. So this module imports NumPy and xparity's `sqnr` module only,
never JAX or PyTorch, and the report is the same for every framework. The
parent does not hold the inputs, so xparity's input-passthrough check does not
run here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import logging
import math
import os
from typing import Any

import ml_dtypes
import numpy as np

from xprof.xloop import compare_lib
from xprof.xparity import sqnr

logger = logging.getLogger(__name__)

# The report status of a run where every sample was measured or skipped, and
# of one that could not pair the outputs or failed on a sample.
STATUS_OK = "ok"
STATUS_ERROR = "error"

# A report-only run measures leaves until their reference and candidate bytes
# reach this budget, and skips the rest. An enforced run measures every leaf.
REPORT_ONLY_BUDGET_BYTES = 64 << 20

# The environment variable that sets an enforced floor when no SQNR flag is
# given.
MIN_SQNR_DB_ENV = "XLOOP_MIN_SQNR_DB"

# Every environment variable that can set the floor. Setting more than one of
# them is an error.
MIN_SQNR_DB_ENVS = (
    MIN_SQNR_DB_ENV,
)

# Where the floor of a run came from.
FLOOR_SOURCE_DEFAULT = "default"
FLOOR_SOURCE_FLAG = "flag"
FLOOR_SOURCE_ENV = "env"
FLOOR_SOURCE_POLICY = "policy"
# The item's `CORRECTNESS` picks the sqnr check, and no flag, variable or
# policy enforces the report: the floor is the run's, and the item enforces it.
FLOOR_SOURCE_ITEM = "item"

# How much of an error the report keeps.
_MAX_ERROR_CHARS = 500


@dataclasses.dataclass(frozen=True)
class SqnrOptions:
  """The SQNR settings of a run.

  Attributes:
    report: Whether to measure the SQNR report at all.
    min_db: The floor: "auto" for the floor of each leaf's dtype, or a number of
      dB as a string.
    enforce: Whether a failed report makes the sample a mismatch.
    strict: Whether to run xparity's checks beyond the floor.
    floor_source: Where `min_db` and `enforce` came from: one of the
      `FLOOR_SOURCE_*` values.
    floor_env: The environment variable that set the floor, when `floor_source`
      is `FLOOR_SOURCE_ENV`, else "".
  """

  report: bool = False
  min_db: str = sqnr.AUTO
  enforce: bool = False
  strict: bool = True
  floor_source: str = FLOOR_SOURCE_DEFAULT
  floor_env: str = ""

  def config(self) -> sqnr.SqnrConfig:
    """Returns the xparity config of these settings."""
    return sqnr.SqnrConfig.from_options(
        min_sqnr_db=self.min_db, strict=self.strict
    )


def is_valid_min_db(value: Any) -> bool:
  """Returns whether `value` is "auto" or a positive finite number of dB."""
  if isinstance(value, bool):
    return False
  if isinstance(value, str):
    if value.strip().lower() == sqnr.AUTO:
      return True
    value = value.strip()
  try:
    number = float(value)
  except (TypeError, ValueError):
    return False
  return math.isfinite(number) and number > 0


def normalize_min_db(value: Any, name: str) -> str:
  """Returns a valid floor as "auto" or a number string.

  Args:
    value: The floor, as given.
    name: The flag or variable that gave it, for the error.

  Raises:
    ValueError: If `value` is empty, or neither "auto" nor a positive finite
      number.
  """
  if value is None or (isinstance(value, str) and not value.strip()):
    raise ValueError(f"{name} must not be empty: use auto or a dB value.")
  if not is_valid_min_db(value):
    raise ValueError(
        f"{name} must be auto or a positive finite dB value, got {value!r}."
    )
  text = str(value).strip()
  return sqnr.AUTO if text.lower() == sqnr.AUTO else text


def resolve_options(
    *,
    xparity_sqnr: bool = False,
    xparity_sqnr_min_db: Any = None,
    xparity_sqnr_enforce: bool | None = None,
    xparity_sqnr_strict: bool = True,
    min_sqnr_db: Any = None,
    environ: Mapping[str, str] | None = None,
) -> SqnrOptions:
  """Returns the SQNR settings of a run.

  The precedence:

  1. `min_sqnr_db` sets the floor and enforces it.
  2. Else `xparity_sqnr_min_db` and `xparity_sqnr_enforce`, when either is
     given, decide, and the environment variable is not read.
  3. Else a non-empty `$XLOOP_MIN_SQNR_DB` sets the floor and enforces it.
     Each variable in `MIN_SQNR_DB_ENVS` counts, and setting more than one of
     them is an error.
  4. Else the floor is "auto", report only.

  The report is on when `xparity_sqnr` is set or the run is enforced.

  Args:
    xparity_sqnr: Measure the report.
    xparity_sqnr_min_db: The floor, or None when not given.
    xparity_sqnr_enforce: Enforce the report, or None when not given.
    xparity_sqnr_strict: Run xparity's checks beyond the floor.
    min_sqnr_db: The short form: a floor to enforce, or None when not given.
    environ: The environment to read. None reads `os.environ`.

  Raises:
    ValueError: If `min_sqnr_db` is combined with `xparity_sqnr_min_db` or
      with `xparity_sqnr_enforce=False`, or a floor is not valid.
  """
  environ = os.environ if environ is None else environ
  # The values are checked before the combinations, as flag validators do.
  short_floor = (
      None
      if min_sqnr_db is None
      else normalize_min_db(min_sqnr_db, "--min_sqnr_db")
  )
  long_floor = (
      None
      if xparity_sqnr_min_db is None
      else normalize_min_db(xparity_sqnr_min_db, "--xparity_sqnr_min_db")
  )
  if short_floor is not None:
    if long_floor is not None:
      raise ValueError(
          "--min_sqnr_db and --xparity_sqnr_min_db both set the SQNR floor."
          " Pass only one of them."
      )
    if xparity_sqnr_enforce is not None and not xparity_sqnr_enforce:
      raise ValueError(
          "--min_sqnr_db enforces the SQNR report, so it cannot be used with"
          " --noxparity_sqnr_enforce."
      )
    min_db, enforce, source = short_floor, True, FLOOR_SOURCE_FLAG
  elif long_floor is not None or xparity_sqnr_enforce is not None:
    min_db = sqnr.AUTO if long_floor is None else long_floor
    enforce = bool(xparity_sqnr_enforce)
    source = FLOOR_SOURCE_FLAG
  elif env_floors := _env_floors(environ):
    if len(env_floors) > 1:
      names = " and ".join(f"${name}" for name in env_floors)
      raise ValueError(
          f"{names} both set the SQNR floor. Set only one of them."
      )
    ((floor_env, min_db),) = env_floors.items()
    return SqnrOptions(
        report=True,
        min_db=min_db,
        enforce=True,
        strict=bool(xparity_sqnr_strict),
        floor_source=FLOOR_SOURCE_ENV,
        floor_env=floor_env,
    )
  else:
    min_db, enforce, source = sqnr.AUTO, False, FLOOR_SOURCE_DEFAULT
  return SqnrOptions(
      report=bool(xparity_sqnr) or enforce,
      min_db=min_db,
      enforce=enforce,
      strict=bool(xparity_sqnr_strict),
      floor_source=source,
  )


def _env_floors(environ: Mapping[str, str]) -> dict[str, str]:
  """Returns the floor of each non-empty variable in `MIN_SQNR_DB_ENVS`.

  Args:
    environ: The environment to read.

  Raises:
    ValueError: If a set value is not a valid floor. The values are checked
      before the caller checks for more than one variable.
  """
  return {
      name: normalize_min_db(environ[name], f"${name}")
      for name in MIN_SQNR_DB_ENVS
      if environ.get(name, "").strip()
  }


def _error_detail(e: BaseException) -> str:
  lines = str(e).strip().splitlines()
  return f"{type(e).__name__}: {lines[0] if lines else ''}"[:_MAX_ERROR_CHARS]


def _leaf_dtype(leaf: Any) -> Any:
  """Returns the dtype of a leaf, also for a Python scalar.

  Args:
    leaf: A host array, a Python scalar, or `compare_lib.HostKeys`, whose dtype
      is the key dtype name, for example "key<fry>".
  """
  dtype = getattr(leaf, "dtype", None)
  if dtype is None:
    return np.asarray(leaf).dtype
  return dtype if isinstance(leaf, compare_lib.HostKeys) else np.dtype(dtype)


def _key_data(ref_leaf: Any, cand_leaf: Any) -> tuple[Any, Any]:
  """Returns PRNG keys of one type as the integers they hold.

  Keys have no numeric dtype. Keys of one type match when their key data
  match, so they are compared as that data. Other leaves are returned as
  they are.

  Args:
    ref_leaf: The reference leaf.
    cand_leaf: The candidate leaf.
  """
  if (
      isinstance(ref_leaf, compare_lib.HostKeys)
      and isinstance(cand_leaf, compare_lib.HostKeys)
      and ref_leaf.dtype_name == cand_leaf.dtype_name
  ):
    return ref_leaf.data, cand_leaf.data
  return ref_leaf, cand_leaf


def _float_mantissa_bits(dtype: Any) -> int | None:
  """Returns the mantissa bits of a float or complex dtype, else None."""
  if isinstance(dtype, str) and compare_lib.is_key_dtype_name(dtype):
    return None
  try:
    dtype = np.dtype(dtype)
  except TypeError:
    return None
  if dtype.kind in "biuOSUM":
    return None
  try:
    return int(ml_dtypes.finfo(dtype).nmant)
  except (TypeError, ValueError):
    return None


def _is_narrower_float(ref_leaf: Any, cand_leaf: Any) -> bool:
  """Returns whether the candidate is a float with fewer mantissa bits.

  xparity's AUTO floor comes from the candidate dtype, so a candidate that
  casts its output to a narrower float would lower its own floor. A leaf
  without a dtype of its own (a Python scalar) is never narrower.

  Args:
    ref_leaf: The reference leaf.
    cand_leaf: The candidate leaf.
  """
  if getattr(ref_leaf, "dtype", None) is None:
    return False
  if getattr(cand_leaf, "dtype", None) is None:
    return False
  ref_bits = _float_mantissa_bits(ref_leaf.dtype)
  cand_bits = _float_mantissa_bits(cand_leaf.dtype)
  return ref_bits is not None and cand_bits is not None and cand_bits < ref_bits


def _dtype_name(dtype: Any) -> str:
  try:
    return np.dtype(dtype).name
  except TypeError:
    return str(dtype)


def _nbytes(leaf: Any) -> int:
  """Returns the bytes of a leaf."""
  if isinstance(leaf, compare_lib.HostKeys):
    return int(leaf.data.nbytes)
  return int(np.asarray(leaf).nbytes)


def _leaf_path(index: int, count: int) -> str:
  """Returns the path of a leaf in a flattened output of `count` leaves."""
  return "" if count == 1 else f"[{index}]"


def _decided_leaf(
    config: sqnr.SqnrConfig,
    precision: sqnr.PrecisionSpec | None,
    path: str,
    dtype: Any,
    status: str,
    passed: bool,
    reason: str = "",
    warning: str = "",
) -> dict[str, Any]:
  """Returns a leaf report that is decided without measuring."""
  threshold_db, threshold_source = sqnr.resolve_threshold(config, precision)
  location = path or "output"
  return sqnr.SqnrLeafReport(
      path=path,
      dtype=_dtype_name(dtype),
      status=status,
      passed=passed,
      threshold_db=threshold_db,
      threshold_source=threshold_source,
      gate_math=config.gate_math,
      failed_reasons=(f"{location}: {reason}",) if reason else (),
      warnings=(f"{location}: {warning}",) if warning else (),
  ).to_dict()


def _precision_or_none(
    ref_dtype: Any, cand_dtype: Any
) -> sqnr.PrecisionSpec | None:
  try:
    return sqnr.precision_from_dtypes(ref_dtype, cand_dtype)
  except TypeError:
    return None


def _audit_leaf(
    config: sqnr.SqnrConfig,
    path: str,
    ref_leaf: Any,
    cand_leaf: Any,
    atol: float | None,
) -> dict[str, Any]:
  """Audits one reference and candidate leaf with `sqnr.audit_leaf`.

  The AUTO floor comes from `sqnr.precision_from_dtypes` of the reference
  and candidate dtypes only, as in every caller of xparity's sqnr module.

  Args:
    config: The xparity config of the run.
    path: The leaf path, for messages.
    ref_leaf: The reference leaf.
    cand_leaf: The candidate leaf.
    atol: The absolute tolerance for a zero reference, or None.

  Returns:
    The leaf report, as a dict.
  """
  ref_dtype = _leaf_dtype(ref_leaf)
  cand_dtype = _leaf_dtype(cand_leaf)
  try:
    if isinstance(ref_leaf, compare_lib.HostKeys) or isinstance(
        cand_leaf, compare_lib.HostKeys
    ):
      raise TypeError("PRNG keys have no numeric dtype")
    precision = sqnr.precision_from_dtypes(ref_dtype, cand_dtype)
  except TypeError:
    return _decided_leaf(
        config,
        None,
        path,
        ref_dtype,
        sqnr.STATUS_DTYPE_MISMATCH,
        False,
        f"dtype {_dtype_name(cand_dtype)} vs {_dtype_name(ref_dtype)} is not"
        " numeric",
    )
  return sqnr.audit_leaf(
      [(ref_leaf, cand_leaf)],
      config=config,
      precision=precision,
      atol=atol,
      path=path,
  ).to_dict()


def _sample_report(
    config: sqnr.SqnrConfig,
    reference: Sequence[Any],
    candidate: Sequence[Any],
    atol: float | None,
    budget: list[int] | None,
    budget_bytes: int | None,
) -> dict[str, Any]:
  """Audits every leaf of one sample and merges the leaf reports.

  Args:
    config: The xparity config of the run.
    reference: The sample's flattened reference leaves.
    candidate: The sample's flattened candidate leaves.
    atol: The absolute tolerance for a zero reference, or None.
    budget: A one-element list with the bytes left to measure, which this
      function lowers. A leaf whose reference and candidate bytes exceed it is
      skipped and passes. None measures every leaf.
    budget_bytes: The run's whole budget, for the warning of a skipped leaf.

  Returns:
    The merged report of the sample's leaves, with the leaf reports.
  """
  if len(reference) != len(candidate):
    sample = sqnr.merge_reports([])
    sample.update(
        status=STATUS_OK,
        sqnr_status=sqnr.STATUS_TREE_MISMATCH,
        passed=False,
        failed_reasons=[
            f"tree mismatch: {len(candidate)} leaves vs {len(reference)} leaves"
        ],
        leaves=[],
    )
    return sample
  count = len(reference)
  leaves = []
  for index, leaf_pair in enumerate(zip(reference, candidate)):
    ref_leaf, cand_leaf = _key_data(*leaf_pair)
    path = _leaf_path(index, count)
    ref_dtype = _leaf_dtype(ref_leaf)
    if _is_narrower_float(ref_leaf, cand_leaf):
      # A narrower output float fails on its dtype, measured or not, keeps
      # the floor of the reference dtype and spends no budget.
      leaves.append(
          _decided_leaf(
              config,
              sqnr.precision_from_dtypes(ref_dtype, ref_dtype),
              path,
              ref_dtype,
              sqnr.STATUS_DTYPE_MISMATCH,
              False,
              f"dtype {_dtype_name(_leaf_dtype(cand_leaf))} is narrower than"
              f" {_dtype_name(ref_dtype)}",
          )
      )
      continue
    if budget is not None:
      cost = _nbytes(ref_leaf) + _nbytes(cand_leaf)
      if cost > budget[0]:
        # The floor of a skipped leaf comes from its dtypes, as for a
        # measured leaf.
        leaves.append(
            _decided_leaf(
                config,
                _precision_or_none(ref_dtype, _leaf_dtype(cand_leaf)),
                path,
                ref_dtype,
                sqnr.STATUS_SKIPPED_OVER_BUDGET,
                True,
                warning=(
                    "not measured: over the report-only budget of"
                    f" {(budget_bytes or 0) / 2**20:g} MiB"
                ),
            )
        )
        continue
      budget[0] -= cost
    leaves.append(_audit_leaf(config, path, ref_leaf, cand_leaf, atol))
  sample = sqnr.merge_reports(leaves)
  sample.update(status=STATUS_OK, leaves=leaves)
  return sample


def _threshold_keys(
    config: sqnr.SqnrConfig, leaves: Sequence[tuple[int, Mapping[str, Any]]]
) -> dict[str, Any]:
  """Returns the threshold keys of a report, by the rule of xparity's summary.

  The threshold is the floor of the leaf with the lowest `sqnr_db`, so that
  the top-level `threshold_db` and `sqnr_db` come from the same leaf. Without
  a measured leaf that has a floor, it is the highest leaf floor. Without a
  leaf floor, it is the config's floor.

  Args:
    config: The xparity config that gives the fallback floor.
    leaves: (sample index, leaf report) pairs.

  Returns:
    A dict with `threshold_db`, `threshold_source`, `thresholds` (each
    different leaf floor and its source, ascending), `worst_sqnr_sample` and
    `worst_sqnr_leaf` (None when no leaf has a `sqnr_db`).
  """
  floors = sorted({
      (leaf["threshold_db"], leaf["threshold_source"])
      for _, leaf in leaves
      if leaf.get("threshold_db") is not None
  })
  threshold = floors[-1] if floors else sqnr.resolve_threshold(config, None)
  worst_sample, worst_path = None, None
  measured = [
      (index, leaf) for index, leaf in leaves if leaf.get("sqnr_db") is not None
  ]
  if measured:
    worst_sample, worst = min(measured, key=lambda entry: entry[1]["sqnr_db"])
    worst_path = worst["path"]
    if worst.get("threshold_db") is not None:
      threshold = (worst["threshold_db"], worst["threshold_source"])
  return {
      "threshold_db": threshold[0],
      "threshold_source": threshold[1],
      "thresholds": [
          {"threshold_db": db, "threshold_source": source}
          for db, source in floors
      ],
      "worst_sqnr_sample": worst_sample,
      "worst_sqnr_leaf": worst_path,
  }


def _scalar_atol(atol: Any) -> float | None:
  """Returns a scalar atol as a float, or None for an array or no atol."""
  if atol is None or np.ndim(atol) != 0:
    return None
  atol = float(atol)
  return atol if math.isfinite(atol) else None


def compare_outputs(
    reference_samples: Sequence[Sequence[Any]],
    candidate_samples: Sequence[Sequence[Any]],
    *,
    config: sqnr.SqnrConfig,
    enforced: bool = False,
    atol: Any = None,
    budget_bytes: int | None = REPORT_ONLY_BUDGET_BYTES,
) -> dict[str, Any]:
  """Measures the SQNR of every sample's outputs against the reference.

  Never raises: a failure to measure is reported, because the report must not
  change the outcome of a run unless it is enforced.

  Args:
    reference_samples: Per sample, the flattened reference leaves, as host
      arrays.
    candidate_samples: The same for the candidate, in the same order.
    config: The xparity config to audit with.
    enforced: Whether a failed report makes a sample mismatch.
    atol: The absolute tolerance of the allclose check. A finite scalar admits a
      leaf whose reference is all zero when every candidate magnitude is within
      it. Anything else is not used.
    budget_bytes: For a report that is not enforced, the reference and candidate
      bytes to measure, in sample and leaf order. A leaf that does not fit in
      what is left is skipped: it passes with the status `skipped_over_budget`
      and a warning. None measures every leaf.

  Returns:
    A JSON-safe dict: `sqnr.merge_reports` over every leaf of every sample (a
    sample without leaves counts as one report), and
      status: "ok", or "error" if the outputs could not be paired or a sample
        could not be measured.
      enforced: `enforced`.
      budget_bytes: The byte budget, or None when every leaf is measured.
      gate_math: The config's gate math.
      threshold_db, threshold_source: The floor of the leaf with the lowest
        `sqnr_db`. Without a measured leaf, the highest leaf floor. Without a
        leaf, the config's floor.
      thresholds: Each different leaf floor and its source, ascending.
      worst_sqnr_sample, worst_sqnr_leaf: The sample index and the path of the
        leaf with the lowest `sqnr_db`, or None. The path is "" for an output
        that is one array, else "[i]" for leaf i of the flattened output.
      warnings: Each warning of each leaf. They never change a verdict.
      samples_total: How many samples there were.
      samples: Per sample, the merged report of its leaves with `status`,
        `passed`, `sqnr_status`, `failed_reasons` and `warnings`, and the leaf
        reports (`sqnr.SqnrLeafReport.to_dict`) under `leaves`.
  """
  threshold_db, threshold_source = None, ""
  if enforced or budget_bytes is None:
    budget_bytes = None
  try:
    threshold_db, threshold_source = sqnr.resolve_threshold(config, None)
    if not reference_samples or len(reference_samples) != len(
        candidate_samples
    ):
      raise ValueError(
          f"{len(reference_samples)} reference outputs vs"
          f" {len(candidate_samples)} outputs"
      )
    scalar_atol = _scalar_atol(atol)
    budget = None if budget_bytes is None else [budget_bytes]
    samples = []
    for index, (ref, cand) in enumerate(
        zip(reference_samples, candidate_samples)
    ):
      try:
        samples.append(
            _sample_report(config, ref, cand, scalar_atol, budget, budget_bytes)
        )
      # The report must not fail the run, so a sample that cannot be
      # measured gets an error report.
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to measure SQNR on sample %d", index)
        error = sqnr.merge_reports([])
        error.update(
            status=STATUS_ERROR,
            sqnr_status=sqnr.STATUS_ERROR,
            passed=False,
            failed_reasons=[_error_detail(e)],
            leaves=[],
        )
        samples.append(error)
    reports = []
    leaves = []
    for index, sample in enumerate(samples):
      reports.extend(sample["leaves"] or [sample])
      leaves.extend((index, leaf) for leaf in sample["leaves"])
    report = sqnr.merge_reports(reports)
    report.update(_threshold_keys(config, leaves))
    report.update(
        status=(
            STATUS_ERROR
            if any(sample["status"] == STATUS_ERROR for sample in samples)
            else STATUS_OK
        ),
        enforced=bool(enforced),
        budget_bytes=budget_bytes,
        gate_math=config.gate_math,
        samples_total=len(reference_samples),
        samples=samples,
    )
    return report
  # The report must not fail the run, so any error becomes an error report.
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.exception("Failed to measure SQNR")
    report = {}
    try:
      report = sqnr.merge_reports([])
    # The error report below still gets every key except the merged ones.
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception("Failed to merge an empty SQNR report")
    report.update(
        status=STATUS_ERROR,
        sqnr_status=sqnr.STATUS_ERROR,
        passed=False,
        failed_reasons=[_error_detail(e)],
        warnings=report.get("warnings", []),
        enforced=bool(enforced),
        budget_bytes=budget_bytes,
        gate_math=getattr(config, "gate_math", None),
        threshold_db=threshold_db,
        threshold_source=threshold_source,
        thresholds=[],
        worst_sqnr_sample=None,
        worst_sqnr_leaf=None,
        samples_total=len(candidate_samples or ()),
        samples=[],
    )
    return report


def sample_failure(sample: Mapping[str, Any]) -> str:
  """Returns why an enforced sample fails, or "" when it passes.

  A sample passes only when its status is "ok" and `passed` is True.

  Args:
    sample: One entry of a report's `samples`.
  """
  is_error = sample.get("status") != STATUS_OK
  passed = sample.get("passed")
  if not is_error and isinstance(passed, bool) and passed:
    return ""
  reasons = "; ".join(
      str(reason) for reason in sample.get("failed_reasons") or ()
  ) or str(sample.get("sqnr_status", sqnr.STATUS_ERROR))
  prefix = "SQNR measurement error" if is_error else "SQNR check failed"
  return f"{prefix}: {reasons}"


def enforce_verdicts(report: Mapping[str, Any], num_samples: int) -> list[str]:
  """Returns, per sample, why the enforced report fails it, or "".

  Args:
    report: The `compare_outputs` report.
    num_samples: The number of samples that the report should cover.

  Returns:
    One entry per sample. A report without one sample per expected sample
    fails every sample.
  """
  samples: Any = report.get("samples")
  if not isinstance(samples, list) or len(samples) != num_samples:
    message = "SQNR check failed: no SQNR report for each sample"
    if report.get("failed_reasons"):
      reasons = "; ".join(str(r) for r in report["failed_reasons"])
      message = f"{message}: {reasons}"
    return [message] * num_samples
  return [sample_failure(sample) for sample in samples]


def is_measurement_error(failure: str) -> bool:
  """Returns whether a `sample_failure` text is a measurement error."""
  return failure.startswith("SQNR measurement error")
