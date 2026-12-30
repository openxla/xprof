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
"""Scores a `KernelResult` under a `ScoringPolicy`.

The engine measures, and an eval owns the policy that turns the measurement
into a score. This module is the one place where that happens, so every
grader that scores the same result under the same policy gets the same
`ScoreRecord`.

Typical use:

  policy = scoring_lib.load_policy("my_eval_policy.textproto")
  record = scoring_lib.score(kernel_result, policy)

`score(result)` without a policy uses `default_policy()`, the neutral XLoop
policy in `default_policy.textproto`.

Outcomes:

-   Pass: every gate holds on every scored config. `passed` is true, and the
    speedup, its interval and the reward come from the policy.
-   Candidate failure: the result blames the candidate, or a correctness gate
    fails (`allclose`, `max_ulp`, `min_sqnr_db`, `golden_mismatch`,
    `golden_error_ratio`, `input_digest`, `single_core`, `formal`). `passed`
    is false, and `speedup` and `reward` take the policy's failure values
    when the policy sets them.
-   No measurement: the result blames the infrastructure, or a scored config
    is missing or not measured (`missing_config`, `require_ulp_report`,
    `timing_invalid` and `execution`, unless the result blames the
    candidate), or the baseline's oracle error is not finite
    (`reference_golden_error_nonfinite`, whatever the blame). `passed` is
    false, `speedup` and `reward` stay unset, and the metric `infra` is 1.0.
    When the result blames the infrastructure, `gate_failures` is empty.

Each `gate_failures` entry starts with one of the `GATE_*` keys, then ": ".
`REPORT_ONLY` configs appear only in the `config/<name>/...` metrics.

Under `BASELINE_RECORD` the engine runs no reference role by default
(`kernel_result_lib.roles_for_policy`). The timing gate then needs only usable
candidate times, and the goldens (`golden_mismatch`) check the outputs, so
`allclose` fails only a sample that was compared with a reference and did not
match.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import functools
import importlib.resources
import math
import os
import statistics
from typing import Any

from google.protobuf import json_format
from google.protobuf import text_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import input_utils
from xprof.xloop import kernel_result_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop.scoring import estimator_lib
from xprof.xloop.scoring import reward_lib

_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

_KernelResult = xloop_item_pb2.KernelResult
_Policy = xloop_item_pb2.ScoringPolicy
_RoleResult = xloop_item_pb2.RoleResult
_SqnrReport = xloop_item_pb2.SqnrReport

POLICY_SCHEMA = "scoring_policy.v1"
DEFAULT_POLICY_FILE = "default_policy.textproto"

# The keys of `ScoreRecord.gate_failures`. Each entry is "<key>: <text>".
GATE_ALLCLOSE = "allclose"
GATE_MAX_ULP = "max_ulp"
GATE_MIN_SQNR_DB = "min_sqnr_db"
GATE_GOLDEN_MISMATCH = "golden_mismatch"
GATE_GOLDEN_ERROR_RATIO = "golden_error_ratio"
GATE_INPUT_DIGEST = "input_digest"
GATE_SINGLE_CORE = "single_core"
GATE_REQUIRE_ULP_REPORT = "require_ulp_report"
GATE_TIMING_INVALID = "timing_invalid"
GATE_MISSING_CONFIG = "missing_config"
GATE_EXECUTION = "execution"
GATE_REFERENCE_GOLDEN_ERROR_NONFINITE = "reference_golden_error_nonfinite"
GATE_SQNR_DROP_VS_REFERENCE = summarize_results_lib.GATE_SQNR_DROP_VS_REFERENCE
# A formal check found a fault in the candidate. No check sets it yet.
GATE_FORMAL = "formal"
GATE_KEYS = (
    GATE_ALLCLOSE,
    GATE_MAX_ULP,
    GATE_MIN_SQNR_DB,
    GATE_GOLDEN_MISMATCH,
    GATE_GOLDEN_ERROR_RATIO,
    GATE_INPUT_DIGEST,
    GATE_SINGLE_CORE,
    GATE_REQUIRE_ULP_REPORT,
    GATE_TIMING_INVALID,
    GATE_MISSING_CONFIG,
    GATE_EXECUTION,
    GATE_REFERENCE_GOLDEN_ERROR_NONFINITE,
    GATE_SQNR_DROP_VS_REFERENCE,
    GATE_FORMAL,
)

# A failure of these gates means that the run was not measured, so it gets no
# score unless the result blames the candidate.
_NO_MEASUREMENT_GATES = frozenset(
    {GATE_REQUIRE_ULP_REPORT, GATE_MISSING_CONFIG}
)

# A failure of these gates follows the blame of the result: a penalty when the
# result blames the candidate, and no score otherwise.
_BLAME_FOLLOWING_GATES = frozenset({GATE_TIMING_INVALID, GATE_EXECUTION})

# A failure of these gates means that the reference or the item is broken, so
# the run gets no score whatever the blame of the result.
_INFRA_GATES = frozenset({GATE_REFERENCE_GOLDEN_ERROR_NONFINITE})

# The default of `gates.golden_error_ratio_max`. The engine owns the sample
# defaults (`kernel_result_lib.DEFAULT_MIN_PAIRS`).
DEFAULT_GOLDEN_ERROR_RATIO_MAX = 2.0

# The largest fraction of a config's samples that may be unusable (a NaN, an
# infinite or a non-positive time) before the config counts as not measured.
MAX_UNUSABLE_SAMPLE_FRACTION = 0.1

# Metric names in `ScoreRecord.metrics`.
METRIC_INFRA = "infra"
METRIC_TARGET = "target"
METRIC_HEADROOM_SCORE = "headroom_score"
METRIC_IS_FAST = "is_fast"
METRIC_NOISE_BAND = "noise_band"
METRIC_VERDICT = "verdict"
METRIC_PAIRS = "pairs"
METRIC_POINT_SPEEDUP = "point_speedup"
METRIC_INTEGRITY_FINDINGS = "integrity_findings"
METRIC_CROSS_PLATFORM_RATIO = "cross_platform_ratio"
CONFIG_METRIC_PREFIX = "config/"

_REFERENCE = input_utils.REFERENCE_ROLE
_CUSTOM = input_utils.CUSTOM_ROLE
_OPTIMIZED = input_utils.OPTIMIZED_ROLE

_NO_NORMALIZATION = xloop_item_pb2.CROSS_NORMALIZATION_NONE


@dataclasses.dataclass(frozen=True)
class _Config:
  """One config of the request.

  Attributes:
    name: The config name, a key of `XLoopItem.execution_results`.
    scored: Whether the config counts in the score. False for `REPORT_ONLY`.
    result: The config's result, or None when the result has none.
  """

  name: str
  scored: bool
  result: xloop_item_pb2.ExecutionResult | None


def score(
    result: _KernelResult, policy: _Policy | None = None
) -> xloop_item_pb2.ScoreRecord:
  """Scores a result under a policy.

  Args:
    result: The engine's result.
    policy: The policy, or None for `default_policy()`.

  Returns:
    The score. See the module docstring for the outcomes.

  Raises:
    ValueError: If the policy is not valid (see `check_policy`).
  """
  if policy is None:
    policy = default_policy()
  check_policy(policy)
  record = xloop_item_pb2.ScoreRecord()
  if policy.HasField("name"):
    record.policy_name = policy.name
  if policy.HasField("version"):
    record.policy_version = policy.version
  if result.integrity_findings:
    record.metrics[METRIC_INTEGRITY_FINDINGS] = len(result.integrity_findings)
  if result.blame == _KernelResult.BLAME_INFRA:
    return _no_measurement(record, ())

  configs = _selected_configs(result)
  scored = [config for config in configs if config.scored]
  for config in configs:
    _add_config_metrics(record, config, result.item, policy)

  failures = _gate_failures(scored, result.item, policy)
  target = _target(scored, policy, failures)
  measured = None
  if not failures:
    measured = _measure(
        scored, result.item, policy, failures, _result_chip_family(result)
    )

  keys = {failure.partition(":")[0] for failure in failures}
  if keys & _INFRA_GATES:
    return _no_measurement(record, failures)
  if result.blame != _KernelResult.BLAME_CANDIDATE and keys & (
      _NO_MEASUREMENT_GATES | _BLAME_FOLLOWING_GATES
  ):
    return _no_measurement(record, failures)
  if (
      result.blame == _KernelResult.BLAME_CANDIDATE
      or failures
      or measured is None
  ):
    return _candidate_failure(record, failures, policy, target)
  return _passed(record, measured, policy, target)


def score_json(
    kernel_result: _Mapping[str, Any],
    policy: bytes | str | os.PathLike[str] | None = None,
) -> _Mapping[str, Any]:
  """Scores a result given as parsed proto3 JSON.

  For callers that read `kernel_result.json` without the proto classes.

  Args:
    kernel_result: A `KernelResult` in proto3 JSON form, as from `json.load`. An
      unknown field is an error.
    policy: As for `load_policy`, or None for `default_policy()`.

  Returns:
    The `ScoreRecord` in proto3 JSON form, with proto field names.

  Raises:
    json_format.ParseError: If `kernel_result` is not a valid `KernelResult`.
    ValueError: If the policy is not valid.
  """
  message = json_format.ParseDict(
      dict(kernel_result), _KernelResult(), ignore_unknown_fields=False
  )
  loaded = None if policy is None else load_policy(policy)
  return json_format.MessageToDict(
      score(message, loaded), preserving_proto_field_name=True
  )


@functools.cache
def _default_policy_text() -> str:
  return (
      importlib.resources.files(__package__)
      .joinpath(DEFAULT_POLICY_FILE)
      .read_text(encoding="utf-8")
  )


def default_policy() -> _Policy:
  """Returns the neutral XLoop policy from `default_policy.textproto`.

  Each call returns a new message, so a caller may change it.
  """
  policy = text_format.Parse(_default_policy_text(), _Policy())
  check_policy(policy)
  return policy


def load_policy(path_or_bytes: bytes | str | os.PathLike[str]) -> _Policy:
  """Loads and checks a `ScoringPolicy` textproto.

  Args:
    path_or_bytes: The textproto content as bytes, or the path of the file.

  Returns:
    The policy.

  Raises:
    OSError: If the file cannot be read.
    text_format.ParseError: If the text is not a `ScoringPolicy` textproto.
    ValueError: If the policy is not valid (see `check_policy`).
  """
  if isinstance(path_or_bytes, bytes):
    text = path_or_bytes.decode("utf-8")
  else:
    with open(path_or_bytes, encoding="utf-8") as f:
      text = f.read()
  policy = text_format.Parse(text, _Policy())
  check_policy(policy)
  return policy


def check_policy(policy: _Policy) -> None:
  """Checks that a policy can score results.

  Args:
    policy: The policy.

  Raises:
    ValueError: If the schema is not `POLICY_SCHEMA`, an enum value is
      unknown, a number is out of range, or the reward formula or its
      parameters are not valid, or an SQNR gate is set with basis
      `BASIS_BASELINE_RECORD`, or `cross_normalization` asks for a
      normalization that is not implemented (any other than NONE).
  """
  if policy.HasField("schema") and policy.schema != POLICY_SCHEMA:
    raise ValueError(
        f"policy schema is {policy.schema!r}, expected {POLICY_SCHEMA!r}"
    )
  for field, value, known in (
      ("estimator", policy.estimator, _Policy.Estimator.values()),
      ("basis", policy.basis, _Policy.Basis.values()),
      ("config_combine", policy.config_combine, _Policy.ConfigCombine.values()),
  ):
    if value not in known:
      raise ValueError(f"policy {field} has an unknown value {value!r}")
  reward_lib.check_formula(policy.reward.formula, policy.reward.params)
  for name, target in policy.config_targets.items():
    if not math.isfinite(target) or target <= 0.0:
      raise ValueError(
          f"config target of {name!r} must be finite and positive, got"
          f" {target!r}"
      )
  if policy.HasField("noise_band") and not 0.0 < policy.noise_band < 1.0:
    raise ValueError(f"noise_band must be in (0, 1), got {policy.noise_band!r}")
  for family, band in policy.chip_noise_bands.items():
    if not 0.0 <= band < 1.0:
      raise ValueError(
          f"chip_noise_bands[{family!r}] must be in [0, 1), got {band!r}"
      )
  if policy.samples.HasField("min_pairs") and policy.samples.min_pairs < 1:
    raise ValueError(
        f"samples.min_pairs must be at least 1, got {policy.samples.min_pairs}"
    )
  _check_gates(policy.gates)
  if (
      kernel_result_lib.policy_sqnr_floor(policy) is not None
      or policy.gates.HasField("max_sqnr_drop_db_vs_reference")
  ) and _basis(policy) == _Policy.BASIS_BASELINE_RECORD:
    raise ValueError(
        "an SQNR gate needs a reference run, so it cannot be used with"
        " basis BASIS_BASELINE_RECORD"
    )
  if (
      policy.HasField("cross_normalization")
      and policy.cross_normalization
      not in xloop_item_pb2.CrossNormalization.values()
  ):
    raise ValueError(
        f"cross_normalization {policy.cross_normalization!r} is not a"
        " CrossNormalization value"
    )
  if policy.cross_normalization not in (
      xloop_item_pb2.CROSS_NORMALIZATION_UNSPECIFIED,
      xloop_item_pb2.CROSS_NORMALIZATION_NONE,
  ):
    raise ValueError(
        "cross_normalization"
        f" {xloop_item_pb2.CrossNormalization.Name(policy.cross_normalization)}"
        " is not implemented"
    )


def _check_gates(gates: _Policy.Gates) -> None:
  """Checks the numbers of the gates. See `check_policy`."""
  if gates.HasField("max_ulp") and gates.max_ulp < 0:
    raise ValueError(f"gates.max_ulp must not be negative, got {gates.max_ulp}")
  if gates.HasField("min_sqnr_db") and not (
      math.isfinite(gates.min_sqnr_db) and gates.min_sqnr_db > 0.0
  ):
    raise ValueError(
        "gates.min_sqnr_db must be finite and positive, got"
        f" {gates.min_sqnr_db}"
    )
  if gates.HasField("min_sqnr_db") and gates.min_sqnr_db_auto:
    raise ValueError(
        "gates.min_sqnr_db and gates.min_sqnr_db_auto both set the SQNR floor;"
        " set only one of them"
    )
  if gates.HasField("golden_error_ratio_max") and not (
      math.isfinite(gates.golden_error_ratio_max)
      and gates.golden_error_ratio_max > 0.0
  ):
    raise ValueError(
        "gates.golden_error_ratio_max must be finite and positive, got"
        f" {gates.golden_error_ratio_max}"
    )
  if gates.HasField("golden_error_abs_floor") and not (
      math.isfinite(gates.golden_error_abs_floor)
      and gates.golden_error_abs_floor >= 0.0
  ):
    raise ValueError(
        "gates.golden_error_abs_floor must be finite and not negative, got"
        f" {gates.golden_error_abs_floor}"
    )
  if gates.HasField("max_sqnr_drop_db_vs_reference") and not (
      math.isfinite(gates.max_sqnr_drop_db_vs_reference)
      and gates.max_sqnr_drop_db_vs_reference >= 0.0
  ):
    raise ValueError(
        "gates.max_sqnr_drop_db_vs_reference must be finite and not negative,"
        f" got {gates.max_sqnr_drop_db_vs_reference}"
    )


def _estimator(policy: _Policy) -> estimator_lib.Estimator:
  if policy.estimator == _Policy.ESTIMATOR_GEOMEAN_PAIRED_RATIO:
    return estimator_lib.Estimator.GEOMEAN
  return estimator_lib.Estimator.MEDIAN


def _basis(policy: _Policy) -> int:
  return policy.basis or _Policy.BASIS_REFERENCE


def _pooled(policy: _Policy) -> bool:
  return policy.config_combine == _Policy.CONFIG_COMBINE_POOLED_SAMPLES


def _min_pairs(policy: _Policy) -> int:
  if policy.samples.HasField("min_pairs"):
    return policy.samples.min_pairs
  return kernel_result_lib.DEFAULT_MIN_PAIRS


def _allclose_gate(policy: _Policy) -> bool:
  return not policy.gates.HasField("allclose") or policy.gates.allclose


def _numerator_role(policy: _Policy) -> str:
  """The role whose time is the numerator of a same-device speedup."""
  if _basis(policy) == _Policy.BASIS_OPTIMIZED:
    return _OPTIMIZED
  return _REFERENCE


def _selected_configs(result: _KernelResult) -> list[_Config]:
  """Returns the configs of the request, sorted by name.

  An empty selection in the request means every config of the item, all
  scored. A selector without a role is scored.

  Args:
    result: The engine's result.
  """
  results = result.item.execution_results
  if result.request.configs:
    roles = {
        selector.name: (
            selector.role != xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
        )
        for selector in result.request.configs
    }
  else:
    names = set(result.item.input_generation_configs) | set(results)
    roles = {name: True for name in names}
  return [
      _Config(name, scored, results[name] if name in results else None)
      for name, scored in sorted(roles.items())
  ]


def _sample_time(time_us: float, device_times: _Mapping[str, float]) -> float:
  """The time of one sample, in microseconds.

  A listed device time that is not a positive number makes the sample
  invalid. Else the recorded execution time comes first. For a synchronized
  run over several devices, it is the time from the latest device start, so
  the slowest raw device time would add the launch skew back. A recorded
  time that is not a positive number stays as it is, so the sample stays
  invalid.

  Args:
    time_us: The sample's `*_execution_time`. 0 when it is unset.
    device_times: The sample's `*_device_execution_times`.

  Returns:
    NaN when a listed device time is not finite and positive. Else
    `time_us`, or the slowest device time when `time_us` is unset.
  """
  if not device_times:
    return time_us
  values = list(device_times.values())
  if not all(math.isfinite(v) and v > 0 for v in values):
    return math.nan
  return time_us if time_us else max(values)


def _role_times(
    result: xloop_item_pb2.ExecutionResult, role: str
) -> list[float]:
  """The per-sample times of one role, in microseconds."""
  times = []
  for sample in result.sample_execution_results:
    if role == _REFERENCE:
      time_us = sample.reference_execution_time
      device_times = sample.reference_device_execution_times
    elif role == _OPTIMIZED:
      time_us = sample.optimized_execution_time
      device_times = sample.optimized_device_execution_times
    else:
      time_us = sample.custom_execution_time
      device_times = sample.custom_device_execution_times
    times.append(_sample_time(time_us, device_times))
  return times


def _paired_times(
    result: xloop_item_pb2.ExecutionResult, policy: _Policy
) -> tuple[list[float], list[float]]:
  """The numerator and candidate times of a same-device speedup."""
  return _role_times(result, _numerator_role(policy)), _role_times(
      result, _CUSTOM
  )


def _gate_failures(
    scored: _Sequence[_Config],
    item: xloop_item_pb2.XLoopItem,
    policy: _Policy,
) -> list[str]:
  """Returns why the scored configs fail, one "<key>: <text>" per reason."""
  if not scored:
    return [f"{GATE_MISSING_CONFIG}: the request selects no scored config"]
  failures = []
  for config in scored:
    if config.result is None:
      failures.append(
          f"{GATE_MISSING_CONFIG}: config {config.name!r} has no result"
      )
      continue
    failures.extend(_timing_failures(config, config.result, policy))
    if _executed(config.result):
      failures.extend(_correctness_failures(config, item, policy))
  return failures


def _executed(result: xloop_item_pb2.ExecutionResult) -> bool:
  """Whether a config ran. Only the `execution` gate applies when it did not."""
  return result.execution_status == xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS


def _baseline_basis(policy: _Policy) -> bool:
  """Whether the basis is the baseline record, where no reference role runs.

  The engine runs only the candidate for this basis unless the caller names
  other roles (`kernel_result_lib.roles_for_policy`).

  Args:
    policy: The policy.

  Returns:
    True for the `BASELINE_RECORD` basis.
  """
  return _basis(policy) == _Policy.BASIS_BASELINE_RECORD


def _timed_roles(policy: _Policy) -> tuple[str, ...]:
  """Returns the roles whose timing source must be the trace.

  Args:
    policy: The policy.

  Returns:
    The roles that `kernel_result_lib.roles_for_policy` runs: the candidate
    alone for `BASELINE_RECORD`.
  """
  if _basis(policy) == _Policy.BASIS_OPTIMIZED:
    return (_REFERENCE, _OPTIMIZED, _CUSTOM)
  if _baseline_basis(policy):
    return (_CUSTOM,)
  return (_REFERENCE, _CUSTOM)


def _usable_samples(
    result: xloop_item_pb2.ExecutionResult, policy: _Policy
) -> tuple[int, str]:
  """Counts the samples that a speedup under the policy can use.

  Args:
    result: The config's result.
    policy: The policy.

  Returns:
    The number of usable samples, and the roles whose times they need. For
    `BASELINE_RECORD` a sample needs only a usable candidate time, because the
    cross-platform ratio compares the candidate with the baseline record.
  """
  if _baseline_basis(policy):
    # `usable_pairs` holds the engine's rule for a usable time.
    custom = _role_times(result, _CUSTOM)
    return len(estimator_lib.usable_pairs(custom, custom)[0]), _CUSTOM
  usable = estimator_lib.usable_pairs(*_paired_times(result, policy))[0]
  return len(usable), f"{_numerator_role(policy)} and {_CUSTOM}"


def _timing_failures(
    config: _Config,
    result: xloop_item_pb2.ExecutionResult,
    policy: _Policy,
) -> list[str]:
  """Returns why a config's times cannot be scored."""
  name = config.name
  if not _executed(result):
    status = xloop_item_pb2.CodeStatus.Name(result.execution_status)
    reason = f": {result.error_message}" if result.error_message else ""
    return [
        f"{GATE_EXECUTION}: config {name!r} did not run successfully"
        f" ({status}){reason}"
    ]
  failures = []
  for role in _timed_roles(policy):
    role_result = input_utils.role_result(result, role) or _RoleResult()
    if role_result.timing_source != _RoleResult.TIMING_SOURCE_TRACE:
      source = _RoleResult.TimingSource.Name(role_result.timing_source)
      reason = f": {result.error_message}" if result.error_message else ""
      failures.append(
          f"{GATE_TIMING_INVALID}: config {name!r} {role} timing source is"
          f" {source}, not TIMING_SOURCE_TRACE{reason}"
      )
  if failures:
    return failures
  total = len(result.sample_execution_results)
  usable, roles = _usable_samples(result, policy)
  if not total or total - usable > MAX_UNUSABLE_SAMPLE_FRACTION * total:
    return [
        f"{GATE_TIMING_INVALID}: config {name!r} has {total - usable} of"
        f" {total} samples without a usable {roles} time (at most"
        f" {MAX_UNUSABLE_SAMPLE_FRACTION:.0%} may be unusable)"
    ]
  if usable < _min_pairs(policy):
    return [
        f"{GATE_TIMING_INVALID}: config {name!r} has {usable} usable"
        f" {roles} samples, fewer than the {_min_pairs(policy)} required"
    ]
  return []


def _correctness_failures(
    config: _Config, item: xloop_item_pb2.XLoopItem, policy: _Policy
) -> list[str]:
  """Returns which correctness gates a config fails."""
  result = config.result
  if result is None:
    return []
  custom = input_utils.role_result(result, _CUSTOM) or _RoleResult()
  failures = []
  if _allclose_gate(policy):
    # Without a reference role the goldens (`golden_mismatch`) check the
    # outputs, so only a sample that was compared with a reference counts.
    failures.extend(
        _allclose_failures(
            config.name, result, require_checked=not _baseline_basis(policy)
        )
    )
  failures.extend(_golden_failures(config.name, custom, policy))
  failures.extend(_ulp_failures(config.name, custom, policy.gates))
  failures.extend(_sqnr_failures(config.name, custom, policy))
  reference = input_utils.role_result(result, _REFERENCE) or _RoleResult()
  failures.extend(
      _sqnr_drop_failures(config.name, custom, reference, policy.gates)
  )
  if policy.gates.single_core:
    failures.extend(_single_core_failures(config.name, result, custom, item))
  return failures


def _allclose_failures(
    name: str,
    result: xloop_item_pb2.ExecutionResult,
    require_checked: bool = True,
) -> list[str]:
  """Checks the samples of a config against the reference outputs.

  Args:
    name: The config name.
    result: The config's result.
    require_checked: Whether every sample must have been compared with the
      reference. When False, only a sample whose comparison failed fails.

  Returns:
    The gate failure reasons.
  """
  samples = result.sample_execution_results
  if not samples:
    if not require_checked:
      return []
    return [f"{GATE_ALLCLOSE}: config {name!r} has no samples"]
  unchecked = sum(
      not s.HasField("custom_outputs_match_reference") for s in samples
  )
  mismatched = sum(
      s.HasField("custom_outputs_match_reference")
      and not s.custom_outputs_match_reference
      for s in samples
  )
  failures = []
  if mismatched:
    failures.append(
        f"{GATE_ALLCLOSE}: config {name!r} has {mismatched} of {len(samples)}"
        " samples whose outputs do not match the reference"
    )
  if unchecked and require_checked:
    failures.append(
        f"{GATE_ALLCLOSE}: config {name!r} has {unchecked} of {len(samples)}"
        " samples whose outputs were not checked"
    )
  return failures


def _golden_ratio_max(policy: _Policy) -> float | None:
  """The oracle-error ratio limit, or None when the basis is not the baseline.

  The golden gates (`input_digest`, `golden_mismatch`, `golden_error_ratio`)
  apply only when the basis is `BASELINE_RECORD`.

  Args:
    policy: The policy.

  Returns:
    The largest allowed ratio of candidate to baseline oracle error, or None
    when the basis is not `BASELINE_RECORD`.
  """
  if _basis(policy) != _Policy.BASIS_BASELINE_RECORD:
    return None
  if policy.gates.HasField("golden_error_ratio_max"):
    return policy.gates.golden_error_ratio_max
  return DEFAULT_GOLDEN_ERROR_RATIO_MAX


def _golden_failures(
    name: str, custom: _RoleResult, policy: _Policy
) -> list[str]:
  """Checks the candidate against the baseline goldens and oracle error."""
  limit = _golden_ratio_max(policy)
  if limit is None:
    return []
  if not custom.HasField("golden_compare"):
    return [
        f"{GATE_MISSING_CONFIG}: config {name!r} has no comparison against"
        " the baseline goldens"
    ]
  golden = custom.golden_compare
  failures = []
  if not golden.HasField("input_digest_match"):
    failures.append(
        f"{GATE_MISSING_CONFIG}: config {name!r} did not record whether its"
        " input digest matches the baseline"
    )
  elif not golden.input_digest_match:
    failures.append(
        f"{GATE_INPUT_DIGEST}: config {name!r} ran on inputs whose digest"
        " differs from the baseline record"
    )
  if _allclose_gate(policy) and not (
      golden.HasField("outputs_match") and golden.outputs_match
  ):
    failures.append(
        f"{GATE_GOLDEN_MISMATCH}: config {name!r} outputs do not match the"
        " baseline goldens"
    )
  failures.extend(_oracle_error_failures(name, custom, limit, policy.gates))
  return failures


def _oracle_error_failures(
    name: str, custom: _RoleResult, limit: float, gates: _Policy.Gates
) -> list[str]:
  """The candidate's oracle error may be at most `limit` x the baseline's."""
  baseline = custom.golden_compare.baseline_oracle_error
  if not (
      custom.HasField("oracle_error")
      and custom.oracle_error.HasField("max_abs")
      and custom.golden_compare.HasField("baseline_oracle_error")
      and baseline.HasField("max_abs")
  ):
    return [
        f"{GATE_MISSING_CONFIG}: config {name!r} lacks the candidate or the"
        " baseline max_abs error against the float64 oracle"
    ]
  candidate_error = custom.oracle_error.max_abs
  baseline_error = baseline.max_abs
  floor = gates.golden_error_abs_floor
  if not math.isfinite(baseline_error):
    return [
        f"{GATE_REFERENCE_GOLDEN_ERROR_NONFINITE}: config {name!r} baseline"
        f" max_abs error {baseline_error:.6g} is not finite, so the reference"
        " or the item is broken"
    ]
  # A NaN error compares False with every bound, so test that the error is
  # within the bound rather than above it, and refuse a non-finite error.
  if not (
      math.isfinite(candidate_error)
      and candidate_error <= limit * baseline_error + floor
  ):
    return [
        f"{GATE_GOLDEN_ERROR_RATIO}: config {name!r} candidate max_abs error"
        f" {candidate_error:.6g} is above {limit:g} x the baseline's"
        f" {baseline_error:.6g} + {floor:g}"
    ]
  return []


def _ulp_failures(
    name: str, custom: _RoleResult, gates: _Policy.Gates
) -> list[str]:
  """Checks the ULP report against `max_ulp` and `require_ulp_report`."""
  ulp = custom.outputs_ulp
  has_report = custom.HasField("outputs_ulp")
  if gates.require_ulp_report and not (
      has_report and ulp.status == xloop_item_pb2.UlpReport.STATUS_OK
  ):
    status = xloop_item_pb2.UlpReport.Status.Name(ulp.status)
    return [
        f"{GATE_REQUIRE_ULP_REPORT}: config {name!r} has no complete ULP"
        f" report ({status if has_report else 'none'})"
    ]
  if (
      gates.HasField("max_ulp")
      and has_report
      and ulp.HasField("max_ulp")
      and ulp.max_ulp > gates.max_ulp
  ):
    return [
        f"{GATE_MAX_ULP}: config {name!r} max ULP {ulp.max_ulp} is above"
        f" {gates.max_ulp}"
    ]
  return []


def _sqnr_failures(
    name: str, custom: _RoleResult, policy: _Policy
) -> list[str]:
  """Checks the candidate's SQNR report against the policy's SQNR gate.

  The gate passes only with a report that the gate itself asked for: one that
  was measured, enforced over every leaf (no byte budget), strict, and at the
  gate's floor, and that passed. A missing report, a report that could not be
  measured, and a report made with other settings say nothing about the
  candidate's outputs, so they fail as `missing_config` (no measurement).
  Only a report made under the gate that did not pass fails as `min_sqnr_db`.

  Args:
    name: The config name.
    custom: The candidate's result in the config.
    policy: The policy.

  Returns:
    The failures, each starting with `missing_config` or `min_sqnr_db`.
  """
  floor = kernel_result_lib.policy_sqnr_floor(policy)
  if floor is None:
    return []
  report = custom.outputs_sqnr
  if not custom.HasField("outputs_sqnr"):
    return [f"{GATE_MISSING_CONFIG}: config {name!r} has no SQNR report"]
  if (
      report.status != _SqnrReport.STATUS_OK
      or not report.enforced
      or report.HasField("budget_bytes")
      or not report.strict
      or not _same_sqnr_floor(report.min_db, floor)
  ):
    return [
        f"{GATE_MISSING_CONFIG}: config {name!r} has no complete enforced,"
        f" strict SQNR report at the floor {floor}"
    ]
  if report.passed:
    return []
  reason = report.failed_reasons[0] if report.failed_reasons else ""
  status = _RoleResult.OutputsSqnrStatus.Name(report.sqnr_status)
  return [
      f"{GATE_MIN_SQNR_DB}: config {name!r} failed its SQNR report"
      f" ({status}): {reason}".rstrip(": ")
  ]


def _sqnr_drop_failures(
    name: str,
    custom: _RoleResult,
    reference: _RoleResult,
    gates: _Policy.Gates,
) -> list[str]:
  """Checks the relative SQNR gate, `gates.max_sqnr_drop_db_vs_reference`.

  The candidate's SQNR against the oracle may be at most the drop below the
  reference's SQNR against the same oracle. Both roles must carry the same
  oracle: the same `OracleError.oracle` and `OracleError.device`. A result
  from before `device` existed has it unset on both roles, which counts as the
  same. A reference whose SQNR is NaN or minus infinity has broken outputs
  (`summarize_results_lib.reference_sqnr_is_broken`), so the item is broken.
  A reference whose SQNR is plus infinity matches the oracle exactly, so only
  an exact candidate passes. A role with no SQNR but a set, zero
  `max_abs` matches the oracle exactly too (`baseline_lib.oracle_error` sets
  no SQNR when there is no noise), so its SQNR counts as infinite.

  Args:
    name: The config name.
    custom: The candidate's result in the config.
    reference: The reference's result in the config.
    gates: The gates of the policy.

  Returns:
    The failures, each starting with `missing_config`,
    `reference_golden_error_nonfinite` or `sqnr_drop_vs_reference`. Empty when
    the gate passes or is not set.
  """
  if not gates.HasField("max_sqnr_drop_db_vs_reference"):
    return []
  drop = gates.max_sqnr_drop_db_vs_reference
  values: dict[str, float] = {}
  for role, result in ((_REFERENCE, reference), (_CUSTOM, custom)):
    value = summarize_results_lib.oracle_sqnr_db(result)
    if value is not None:
      values[role] = value
    else:
      # The summary copies the worker's reason into the timing notes.
      reason = next(
          (
              note
              for note in result.timing_notes
              if note.startswith("oracle not measured")
          ),
          "",
      )
      return [
          f"{GATE_MISSING_CONFIG}: config {name!r} has no {role} SQNR"
          " against the oracle"
          + (f" ({reason})" if reason else "")
      ]
  reference_db, custom_db = values[_REFERENCE], values[_CUSTOM]
  reference_oracle = (
      reference.oracle_error.oracle,
      xloop_item_pb2.OracleDevice.Name(reference.oracle_error.device),
  )
  custom_oracle = (
      custom.oracle_error.oracle,
      xloop_item_pb2.OracleDevice.Name(custom.oracle_error.device),
  )
  if reference_oracle != custom_oracle:
    return [
        f"{GATE_SQNR_DROP_VS_REFERENCE}: config {name!r} measured the"
        f" candidate ({custom_oracle[0]!r} on {custom_oracle[1]}) and the"
        f" reference ({reference_oracle[0]!r} on {reference_oracle[1]})"
        " against different oracles"
    ]
  if summarize_results_lib.reference_sqnr_is_broken(reference_db):
    return [
        f"{GATE_REFERENCE_GOLDEN_ERROR_NONFINITE}: config {name!r} reference"
        f" SQNR against the oracle is {reference_db}, so the reference or the"
        " item is broken"
    ]
  detail = summarize_results_lib.sqnr_drop_detail(custom_db, reference_db, drop)
  if detail:
    return [f"{GATE_SQNR_DROP_VS_REFERENCE}: config {name!r} {detail}"]
  return []


def _same_sqnr_floor(recorded: str, floor: str) -> bool:
  """Returns whether a report's floor text is the policy's floor."""
  if recorded == floor:
    return True
  try:
    return float(recorded) == float(floor)
  except ValueError:
    return False


def _single_core_failures(
    name: str,
    result: xloop_item_pb2.ExecutionResult,
    custom: _RoleResult,
    item: xloop_item_pb2.XLoopItem,
) -> list[str]:
  """A single-device config must run the candidate on one TensorCore.

  A config is single-device when the item lists it without a mesh, or with a
  mesh of one device. A missing core list fails only on a chip with several
  TensorCores, where a second core could run hidden work.

  Args:
    name: The config name.
    result: The config's result.
    custom: The candidate's role result.
    item: The item of the result.

  Returns:
    The gate failure reasons. The list is empty when the gate passes or does
    not apply.
  """
  if name not in item.input_generation_configs:
    return []
  config = item.input_generation_configs[name]
  if config.HasField("mesh") and input_utils.mesh_device_count(config.mesh) > 1:
    return []
  cores = set()
  for device in custom.active_tensor_cores:
    cores.update(part for part in device.split("+") if part)
  if len(cores) > 1:
    return [
        f"{GATE_SINGLE_CORE}: config {name!r} ran the candidate on"
        f" {len(cores)} TensorCores ({', '.join(sorted(cores))})"
    ]
  several_per_chip = (
      result.environment.device_scope
      == xloop_item_pb2.RunEnvironment.DEVICE_SCOPE_TENSORCORE
  )
  if not cores and several_per_chip:
    return [
        f"{GATE_SINGLE_CORE}: config {name!r} recorded no active TensorCores"
        " on a chip with several"
    ]
  return []


def _target(
    scored: _Sequence[_Config], policy: _Policy, failures: list[str]
) -> float | None:
  """Returns the target speedup P over the scored configs.

  P is the geometric mean of the scored configs' targets. A config without a
  target uses the formula's `provisional_target`. When some config has
  neither and the reward formula needs a target, a `missing_config` failure
  is added to `failures`.

  Args:
    scored: The scored configs.
    policy: The policy.
    failures: Gate failures, extended in place.

  Returns:
    P, or None when some scored config has no target or none is scored.
  """
  params = policy.reward.params
  targets = []
  for config in scored:
    if config.name in policy.config_targets:
      targets.append(policy.config_targets[config.name])
    elif reward_lib.PARAM_PROVISIONAL_TARGET in params:
      targets.append(params[reward_lib.PARAM_PROVISIONAL_TARGET])
    else:
      if reward_lib.needs_target(policy.reward.formula):
        failures.append(
            f"{GATE_MISSING_CONFIG}: the policy has no target for config"
            f" {config.name!r}"
        )
      return None
  if not targets:
    return None
  return math.exp(statistics.fmean(math.log(t) for t in targets))


@dataclasses.dataclass(frozen=True)
class _Measured:
  """The speedup of the scored configs.

  Attributes:
    estimate: The speedup and its interval.
    noise_band: The relative noise band that the verdict uses.
  """

  estimate: estimator_lib.Estimate
  noise_band: float


def _measure(
    scored: _Sequence[_Config],
    item: xloop_item_pb2.XLoopItem,
    policy: _Policy,
    failures: list[str],
    family: str = "",
) -> _Measured | None:
  """Estimates the speedup of the scored configs under the policy's basis.

  Args:
    scored: The scored configs. Each has a result.
    item: The item of the result.
    policy: The policy.
    failures: Gate failures, extended in place when no estimate is possible.
    family: The chip family that the result was measured on, or "". The noise
      band is never below the band of the family (`chip_noise_band`).

  Returns:
    The measurement, or None with a new entry in `failures`.
  """
  floor = _chip_noise_band(family, policy)
  if _basis(policy) == _Policy.BASIS_BASELINE_RECORD:
    measured = _measure_cross_platform(item, policy, failures)
    if measured is None:
      return None
    return _Measured(measured.estimate, max(measured.noise_band, floor))
  paired = [
      _paired_times(config.result, policy)
      for config in scored
      if config.result is not None
  ]
  estimator = _estimator(policy)
  if _pooled(policy):
    estimate = estimator_lib.pooled_estimate(paired, estimator)
  else:
    per_config = [estimator_lib.estimate(n, d, estimator) for n, d in paired]
    usable = [e for e in per_config if e is not None]
    estimate = None
    if len(usable) == len(per_config):
      estimate = estimator_lib.geomean_of_estimates(usable)
  if estimate is None:
    failures.append(f"{GATE_TIMING_INVALID}: no usable paired samples")
    return None
  if policy.score_from_ci_low and estimate.ci_low is None:
    failures.append(
        f"{GATE_TIMING_INVALID}: {estimate.pairs} pairs are too few for an"
        " interval on the speedup"
    )
    return None
  band = (
      policy.noise_band
      if policy.HasField("noise_band")
      else estimator_lib.noise_band(paired)
  )
  return _Measured(estimate, max(band, floor))


def _result_chip_family(result: _KernelResult) -> str:
  """Returns the chip family that a result was measured on.

  Args:
    result: The engine's result.

  Returns:
    The family from the recorded run environment of the item
    (`summarize_results_lib.item_chip_family`), else from
    `XLoopRequest.accelerator`, else "".
  """
  family = summarize_results_lib.item_chip_family(result.item)
  if family:
    return family
  return summarize_results_lib.chip_family(result.request.accelerator)


def _chip_noise_band(family: str, policy: _Policy) -> float:
  """Returns the smallest noise band of a chip family under a policy.

  Args:
    family: A chip family from `summarize_results_lib.chip_family`, or "".
    policy: The policy. Its `chip_noise_bands` take the place of the engine
      defaults (`summarize_results_lib.DEFAULT_CHIP_NOISE_BANDS`).

  Returns:
    The band, or 0.0 for a family with no band.
  """
  return summarize_results_lib.chip_noise_band(family, policy.chip_noise_bands)


def _measure_cross_platform(
    item: xloop_item_pb2.XLoopItem, policy: _Policy, failures: list[str]
) -> _Measured | None:
  """Reads the cross-platform ratio against the baseline record.

  Args:
    item: The result item. Its `execution_report.cross_platform` holds the
      ratio.
    policy: The scoring policy. It names the normalization and says whether the
      score uses the lower interval bound.
    failures: Gate failures. A reason is appended when no ratio can be used.

  Returns:
    The ratio and its noise band, or None when the result has no usable
    ratio: it is missing, it is normalized in another way than the policy
    asks, or the policy needs an interval that the result does not have.
  """
  report = item.execution_report
  cross = report.cross_platform
  if not (report.HasField("cross_platform") and cross.HasField("ratio")):
    failures.append(
        f"{GATE_MISSING_CONFIG}: the result has no cross-platform ratio"
        " against the baseline record"
    )
    return None
  wanted = policy.cross_normalization or _NO_NORMALIZATION
  got = cross.normalization or _NO_NORMALIZATION
  if wanted != got:
    failures.append(
        f"{GATE_TIMING_INVALID}: the cross-platform ratio is normalized"
        f" {xloop_item_pb2.CrossNormalization.Name(got)}, but the policy asks"
        f" for {xloop_item_pb2.CrossNormalization.Name(wanted)}"
    )
    return None
  low = cross.ratio_ci_low if cross.HasField("ratio_ci_low") else None
  high = cross.ratio_ci_high if cross.HasField("ratio_ci_high") else None
  if policy.score_from_ci_low and low is None:
    failures.append(
        f"{GATE_TIMING_INVALID}: the cross-platform ratio has no interval"
    )
    return None
  band = (
      policy.noise_band
      if policy.HasField("noise_band")
      else summarize_results_lib.MAX_SPEEDUP_EPSILON
  )
  return _Measured(estimator_lib.Estimate(cross.ratio, low, high, 0), band)


def _no_measurement(
    record: xloop_item_pb2.ScoreRecord, failures: _Sequence[str]
) -> xloop_item_pb2.ScoreRecord:
  """Fills the record of a run that was not measured."""
  record.passed = False
  record.metrics[METRIC_INFRA] = 1.0
  record.gate_failures.extend(failures)
  return record


def _candidate_failure(
    record: xloop_item_pb2.ScoreRecord,
    failures: _Sequence[str],
    policy: _Policy,
    target: float | None,
) -> xloop_item_pb2.ScoreRecord:
  """Fills the record of a run whose candidate failed."""
  record.passed = False
  record.gate_failures.extend(failures)
  if policy.failure.HasField("speedup_on_failure"):
    record.speedup = policy.failure.speedup_on_failure
  if policy.failure.HasField("reward_on_failure"):
    record.reward = policy.failure.reward_on_failure
  if target is not None:
    record.metrics[METRIC_TARGET] = target
    record.metrics[METRIC_HEADROOM_SCORE] = 0.0
    record.metrics[METRIC_IS_FAST] = 0.0
  return record


def _passed(
    record: xloop_item_pb2.ScoreRecord,
    measured: _Measured,
    policy: _Policy,
    target: float | None,
) -> xloop_item_pb2.ScoreRecord:
  """Fills the record of a run that passed every gate."""
  estimate = measured.estimate
  speedup = estimate.speedup
  if policy.score_from_ci_low and estimate.ci_low is not None:
    speedup = estimate.ci_low
  record.passed = True
  record.speedup = speedup
  if estimate.ci_low is not None and estimate.ci_high is not None:
    record.speedup_ci_low = estimate.ci_low
    record.speedup_ci_high = estimate.ci_high
  metrics = record.metrics
  metrics[METRIC_POINT_SPEEDUP] = estimate.speedup
  metrics[METRIC_NOISE_BAND] = measured.noise_band
  metrics[METRIC_VERDICT] = estimator_lib.verdict(
      estimate.ci_low, estimate.ci_high, measured.noise_band
  )
  if _basis(policy) == _Policy.BASIS_BASELINE_RECORD:
    metrics[METRIC_CROSS_PLATFORM_RATIO] = estimate.speedup
  else:
    metrics[METRIC_PAIRS] = estimate.pairs
  if target is not None:
    params = policy.reward.params
    metrics[METRIC_TARGET] = target
    metrics[METRIC_HEADROOM_SCORE] = reward_lib.headroom_score(
        speedup,
        target,
        params.get(
            reward_lib.PARAM_CEILING_SCALE, reward_lib.DEFAULT_CEILING_SCALE
        ),
    )
    metrics[METRIC_IS_FAST] = float(reward_lib.reaches_target(speedup, target))
  value = reward_lib.reward(
      policy.reward.formula, policy.reward.params, speedup, target
  )
  if value is not None:
    record.reward = value
  return record


def _add_config_metrics(
    record: xloop_item_pb2.ScoreRecord,
    config: _Config,
    item: xloop_item_pb2.XLoopItem,
    policy: _Policy,
) -> None:
  """Adds the `config/<name>/...` metrics of one config.

  Every selected config with a result gets them, `REPORT_ONLY` ones too:
  `report_only`, `gates_passed`, and when measured `speedup` and `pairs`
  (same-device, against the reference for `BASELINE_RECORD`), `allclose`,
  `max_ulp` and `sqnr_db`.

  Args:
    record: The record to fill.
    config: The config.
    item: The item of the result.
    policy: The policy.
  """
  result = config.result
  if result is None:
    return
  prefix = f"{CONFIG_METRIC_PREFIX}{config.name}/"
  metrics = record.metrics
  metrics[prefix + "report_only"] = 0.0 if config.scored else 1.0
  failures = _timing_failures(config, result, policy)
  if _executed(result):
    failures += _correctness_failures(config, item, policy)
  metrics[prefix + "gates_passed"] = 0.0 if failures else 1.0
  estimate = estimator_lib.estimate(
      *_paired_times(result, policy), _estimator(policy)
  )
  if estimate is not None:
    metrics[prefix + "speedup"] = estimate.speedup
    metrics[prefix + "pairs"] = estimate.pairs
  samples = result.sample_execution_results
  if samples and all(
      s.HasField("custom_outputs_match_reference") for s in samples
  ):
    metrics[prefix + "allclose"] = float(
        all(s.custom_outputs_match_reference for s in samples)
    )
  custom = input_utils.role_result(result, _CUSTOM)
  if custom is None:
    return
  if custom.HasField("outputs_ulp") and custom.outputs_ulp.HasField("max_ulp"):
    metrics[prefix + "max_ulp"] = custom.outputs_ulp.max_ulp
  if custom.HasField("outputs_sqnr_db"):
    metrics[prefix + "sqnr_db"] = custom.outputs_sqnr_db
