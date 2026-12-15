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
"""Aggregation and human-readable reporting of XLoop results.

This module owns the bridge from a worker's `results.json` to the proto:
`build_execution_result` turns the flat dictionary the harness emits into an
`ExecutionResult`, and `aggregate_report` reduces per-config results to the
`ExecutionReport` an agent or a dashboard reads.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import fractions
import hashlib
import math
import statistics
import types
from typing import Any

from google.protobuf import json_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import input_utils

_Sequence = collections.abc.Sequence
Mapping = collections.abc.Mapping

# A measured speedup within epsilon of 1.0 is reported as "no change" rather
# than a win or a regression. The floor absorbs run-to-run clock drift; the
# spread term widens it when the samples themselves are noisy.
MIN_SPEEDUP_EPSILON = 0.02
DEFAULT_SPEEDUP_EPSILON = 0.03
MAX_SPEEDUP_EPSILON = 0.10

# The smallest noise band of each chip family, from runs of one kernel against
# itself (A/A). On a v6e chip the paired interval of an A/A run is about 0.1%
# wide, so the engine minimum holds. On a TPU7x chip, three A/A runs of one
# f32 matmul gave paired medians of 0.991, 1.028 and 1.080, and the interval
# of the last one, 1.016 to 1.132, leaves out 1.0. So on a TPU7x chip the band
# is at least the largest A/A median offset, rounded up. This floor applies
# after the clamp to `MAX_SPEEDUP_EPSILON`. A policy can change it per family
# (`ScoringPolicy.chip_noise_bands`).
DEFAULT_CHIP_NOISE_BANDS = types.MappingProxyType({
    "v6e": MIN_SPEEDUP_EPSILON,
    "tpu7x": 0.08,
})

# Lowercase substrings of a device kind or an accelerator name, and the chip
# family that each one names. The first match wins.
_CHIP_FAMILY_PATTERNS = (
    ("tpu7x", "tpu7x"),
    ("tpu v7", "tpu7x"),
    ("v7x", "tpu7x"),
    ("v6e", "v6e"),
    ("v6 lite", "v6e"),
    ("v5p", "v5p"),
    ("v5e", "v5e"),
    ("v5 lite", "v5e"),
    ("v5litepod", "v5e"),
)

# Two-sided coverage that `speedup_interval` aims for. A verdict other than
# "no change" also needs the whole interval to be outside the noise band.
SPEEDUP_INTERVAL_CONFIDENCE = 0.95

# Key of the whole-execution time in the `*_trace_matched_execution_times`
# maps. The other schema for the same item uses the same key.
TOTAL_EXEC_TIME_NAME = "total_exec_time"

# The worker's `results.json` records times in seconds. The proto records them
# in microseconds.
_US_PER_SEC = 1e6

_Verdict = xloop_item_pb2.ExecutionReport.Verdict
_TimingSource = xloop_item_pb2.RoleResult.TimingSource

VERDICT_UNSPECIFIED = xloop_item_pb2.ExecutionReport.VERDICT_UNSPECIFIED
VERDICT_FASTER = xloop_item_pb2.ExecutionReport.VERDICT_FASTER
VERDICT_SLOWER = xloop_item_pb2.ExecutionReport.VERDICT_SLOWER
VERDICT_NO_CHANGE = xloop_item_pb2.ExecutionReport.VERDICT_NO_CHANGE

# The verdict when no speedup may be reported: a config failed, its timing is
# invalid, or a candidate's outputs do not match the reference.
VERDICT_INVALID = xloop_item_pb2.ExecutionReport.VERDICT_INVALID

# The text of each verdict in tables and in the command-line JSON.
_VERDICT_LABELS = types.MappingProxyType({
    VERDICT_FASTER: "faster",
    VERDICT_SLOWER: "slower",
    VERDICT_NO_CHANGE: "no change",
    VERDICT_INVALID: "invalid",
})

# Values of `RoleResult.timing_source`.
TIMING_SOURCE_UNSPECIFIED = xloop_item_pb2.RoleResult.TIMING_SOURCE_UNSPECIFIED
TIMING_SOURCE_TRACE = xloop_item_pb2.RoleResult.TIMING_SOURCE_TRACE
TIMING_SOURCE_WALL_CLOCK = xloop_item_pb2.RoleResult.TIMING_SOURCE_WALL_CLOCK
TIMING_SOURCE_INVALID = xloop_item_pb2.RoleResult.TIMING_SOURCE_INVALID

# Prefix of `ExecutionResult.error_message` when the timing is invalid.
FAIL_TIMING = "FAIL_TIMING"

# The `{role}_timing_mode` that times the executions of one module.
_MODULE_MODE = "module"

# `{role}_timing_mode` values in `results.json`, and their proto values.
_TIMING_MODES = types.MappingProxyType({
    _MODULE_MODE: xloop_item_pb2.RoleResult.TIMING_MODE_MODULE,
    "window": xloop_item_pb2.RoleResult.TIMING_MODE_WINDOW,
})

# `status` values of a worker's ULP report, and their proto values.
_ULP_STATUSES = types.MappingProxyType({
    "ok": xloop_item_pb2.UlpReport.STATUS_OK,
    "partial": xloop_item_pb2.UlpReport.STATUS_PARTIAL,
    "not_measured": xloop_item_pb2.UlpReport.STATUS_NOT_MEASURED,
    "error": xloop_item_pb2.UlpReport.STATUS_ERROR,
})

# `device_scope` values of a worker's environment record, and their proto
# values.
_DEVICE_SCOPES = types.MappingProxyType({
    "chip": xloop_item_pb2.RunEnvironment.DEVICE_SCOPE_CHIP,
    "tensorcore": xloop_item_pb2.RunEnvironment.DEVICE_SCOPE_TENSORCORE,
})

# `measured_on` values of a worker's ULP report, and their proto values.
_ULP_MEASURED_ON = types.MappingProxyType({
    "host": xloop_item_pb2.UlpReport.MEASURED_ON_HOST,
})

# Values of `RoleResult.outputs_sqnr_status`.
SQNR_STATUS_UNSPECIFIED = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_UNSPECIFIED
)
SQNR_STATUS_OK = xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_OK
SQNR_STATUS_IDENTICAL = xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_IDENTICAL
SQNR_STATUS_NON_FINITE_MISMATCH = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_NON_FINITE_MISMATCH
)
SQNR_STATUS_ZERO_SIGNAL = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_ZERO_SIGNAL
)
SQNR_STATUS_NO_FINITE_VALUES = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_NO_FINITE_VALUES
)
SQNR_STATUS_DISCRETE_EXACT = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_DISCRETE_EXACT
)
SQNR_STATUS_SKIPPED_OVER_BUDGET = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_SKIPPED_OVER_BUDGET
)
SQNR_STATUS_DISCRETE_MISMATCH = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_DISCRETE_MISMATCH
)
SQNR_STATUS_SHAPE_MISMATCH = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_SHAPE_MISMATCH
)
SQNR_STATUS_DTYPE_MISMATCH = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_DTYPE_MISMATCH
)
SQNR_STATUS_TREE_MISMATCH = (
    xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_TREE_MISMATCH
)
SQNR_STATUS_ERROR = xloop_item_pb2.RoleResult.OUTPUTS_SQNR_STATUS_ERROR

# xparity's leaf statuses (`sqnr_status` in an SQNR report and
# `{role}_outputs_sqnr_status` in `results.json`), from the best to the worst,
# and their proto values. The command-line JSON uses the same text.
_SQNR_STATUSES = types.MappingProxyType({
    "discrete_exact": SQNR_STATUS_DISCRETE_EXACT,
    "no_finite_elements": SQNR_STATUS_NO_FINITE_VALUES,
    "exact": SQNR_STATUS_IDENTICAL,
    "ok": SQNR_STATUS_OK,
    "skipped_over_budget": SQNR_STATUS_SKIPPED_OVER_BUDGET,
    "zero_signal": SQNR_STATUS_ZERO_SIGNAL,
    "non_finite_mismatch": SQNR_STATUS_NON_FINITE_MISMATCH,
    "discrete_mismatch": SQNR_STATUS_DISCRETE_MISMATCH,
    "shape_mismatch": SQNR_STATUS_SHAPE_MISMATCH,
    "dtype_mismatch": SQNR_STATUS_DTYPE_MISMATCH,
    "tree_mismatch": SQNR_STATUS_TREE_MISMATCH,
    "error": SQNR_STATUS_ERROR,
})

# SQNR statuses from the worst to the best, in xparity's order. The report
# keeps the worst status of a role over its configs.
_SQNR_STATUS_ORDER = tuple(reversed(tuple(_SQNR_STATUSES.values())))

# `status` values of an SQNR report, and their proto values.
_SQNR_REPORT_STATUSES = types.MappingProxyType({
    "ok": xloop_item_pb2.SqnrReport.STATUS_OK,
    "error": xloop_item_pb2.SqnrReport.STATUS_ERROR,
})

# At most this many failed reasons and warnings of an SQNR report are kept.
_MAX_SQNR_MESSAGES = 20

# `status` values of a named-scope measurement, and their proto values.
_SCOPE_STATUSES = types.MappingProxyType({
    "ok": xloop_item_pb2.ScopeMeasurement.STATUS_OK,
    "not_found": xloop_item_pb2.ScopeMeasurement.STATUS_NOT_FOUND,
    "not_nested": xloop_item_pb2.ScopeMeasurement.STATUS_NOT_NESTED,
    "partial_samples": xloop_item_pb2.ScopeMeasurement.STATUS_PARTIAL_SAMPLES,
    "not_on_all_devices": (
        xloop_item_pb2.ScopeMeasurement.STATUS_NOT_ON_ALL_DEVICES
    ),
    "no_scope_line": xloop_item_pb2.ScopeMeasurement.STATUS_NO_SCOPE_LINE,
    "bad_matcher": xloop_item_pb2.ScopeMeasurement.STATUS_BAD_MATCHER,
})

# The text in the `correct` column for outputs that were not checked.
_SKIPPED = "SKIPPED"

# Timing note for an implementation with its own jit boundary in module mode.
_TIMING_SUSPECT_SKIP_JIT = (
    "timing_suspect: skip_jit in module mode times one module of an"
    " implementation that may run several; use --timing_mode=window"
)

# Timing note for an implementation over a mesh in module mode.
_TIMING_SUSPECT_MESH = (
    "timing_suspect: module mode times each device's module, which holds the"
    " launch skew of the mesh's devices; use --timing_mode=window"
)

# Timing note for a role timed by the host clock, e.g. on a CPU.
_TIMING_SUSPECT_WALL_CLOCK = (
    "timing_suspect: wall-clock times hold host dispatch and host noise, not"
    " device time; use them as a smoke test only"
)

# The prefix of every note that makes `speedup_reliable` False.
_TIMING_SUSPECT_PREFIX = "timing_suspect:"

# `CodeStatus` names from the least to the most severe. The aggregate status
# of an item is the most severe status of its configs, so a config that can
# succeed later without changes (BUSY) never hides a real error.
_STATUS_SEVERITY_ORDER = (
    "EXECUTE_SUCCESS",
    "PARSE_SUCCESS",
    "UNKNOWN_STATUS",
    "BUSY",
    "TIMEOUT",
    "COMPILE_ERROR",
    "EXECUTE_ERROR",
)


def verdict_label(verdict: _Verdict) -> str:
  """Returns the text of an `ExecutionReport.Verdict`.

  Args:
    verdict: An `ExecutionReport.Verdict` value.

  Returns:
    "faster", "slower", "no change" or "invalid", or "" for
    `VERDICT_UNSPECIFIED` and for an unknown value.
  """
  return _VERDICT_LABELS.get(verdict, "")


def _half_iqr(values: _Sequence[float]) -> float:
  """Returns half the interquartile range of `values`: (Q3 - Q1) / 2."""
  if len(values) < 2:
    return 0.0
  q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
  return (q3 - q1) / 2.0


def _band_from_spread(spread: float) -> float:
  """Clamps a relative spread to the allowed noise band."""
  return min(max(MIN_SPEEDUP_EPSILON, spread), MAX_SPEEDUP_EPSILON)


def chip_family(name: str) -> str:
  """Returns the chip family that a device kind or an accelerator names.

  Args:
    name: A device kind, such as "TPU v6 lite" or "TPU7x", or an accelerator
      name, such as "v6e-8", "tpu7x" or "h100".

  Returns:
    "v6e", "tpu7x", "v5e" or "v5p" for a known TPU, else the name in lower
    case without a "-<chips>" suffix. "" for an empty name.
  """
  lowered = name.strip().lower()
  for pattern, family in _CHIP_FAMILY_PATTERNS:
    if pattern in lowered:
      return family
  base, _, count = lowered.rpartition("-")
  return base if base and count.isdigit() else lowered


def item_chip_family(item: xloop_item_pb2.XLoopItem) -> str:
  """Returns the chip family that an item's results were measured on.

  Args:
    item: An item with `execution_results`.

  Returns:
    The family of the first config, by name, whose environment records an
    accelerator type or a device kind (see `chip_family`), or "" when none
    does.
  """
  for name in sorted(item.execution_results):
    environment = item.execution_results[name].environment
    for value in (environment.accelerator_type, environment.device_kind):
      family = chip_family(value)
      if family:
        return family
  return ""


def chip_noise_band(
    family: str, overrides: Mapping[str, float] | None = None
) -> float:
  """Returns the smallest noise band of a chip family.

  Args:
    family: A chip family from `chip_family`, or "".
    overrides: The policy's band of each family, which takes the place of
      `DEFAULT_CHIP_NOISE_BANDS` for the families it lists. None uses only
      `DEFAULT_CHIP_NOISE_BANDS`.

  Returns:
    The band, or 0.0 for a family with no band.
  """
  if overrides and family in overrides:
    return overrides[family]
  return DEFAULT_CHIP_NOISE_BANDS.get(family, 0.0)


def compute_speedup_epsilon(
    ref_times: _Sequence[float],
    code_times: _Sequence[float],
) -> float:
  """Computes a bounded relative epsilon from the paired per-sample ratios.

  The spread is half the interquartile range of the log of each paired ratio,
  reference time over candidate time. A log ratio does not depend on the size
  of the problem, so samples of one config pair with each other and a large
  config does not widen the band of a small one. The spread widens with the
  interquartile range rather than with the standard error, deliberately:
  dividing by sqrt(N) would let a large sample count shrink the threshold
  below real run-to-run drift, and would let a single outlier dominate.

  Args:
    ref_times: Per-sample reference execution times.
    code_times: Per-sample candidate execution times, paired by index.

  Returns:
    Epsilon in `[MIN_SPEEDUP_EPSILON, MAX_SPEEDUP_EPSILON]`, or
    `DEFAULT_SPEEDUP_EPSILON` when fewer than 2 pairs are usable.
  """
  logs = _paired_log_ratios(ref_times, code_times)
  if len(logs) < 2:
    return DEFAULT_SPEEDUP_EPSILON
  return _band_from_spread(math.expm1(_half_iqr(logs)))


def pooled_speedup_epsilon(
    paired_times: _Sequence[tuple[_Sequence[float], _Sequence[float]]],
) -> float:
  """Computes the noise band of several configs from their paired ratios.

  Each config's paired log ratios are centered on that config's median, and
  the band comes from half the interquartile range of the centered values of
  all configs. A real difference in speedup between configs therefore does not
  widen the band, and neither does a difference in problem size. Configs with
  fewer than 2 usable pairs have no spread and are left out.

  Args:
    paired_times: Per config, `(reference times, candidate times)`, paired by
      index within the config.

  Returns:
    Epsilon in `[MIN_SPEEDUP_EPSILON, MAX_SPEEDUP_EPSILON]`, or
    `DEFAULT_SPEEDUP_EPSILON` when no config has 2 usable pairs.
  """
  centered: list[float] = []
  for ref_times, code_times in paired_times:
    logs = _paired_log_ratios(ref_times, code_times)
    if len(logs) >= 2:
      middle = statistics.median(logs)
      centered.extend(log - middle for log in logs)
  if not centered:
    return DEFAULT_SPEEDUP_EPSILON
  return _band_from_spread(math.expm1(_half_iqr(centered)))


def _paired_log_ratios(
    numerators: _Sequence[float], denominators: _Sequence[float]
) -> list[float]:
  """Log of each paired ratio, skipping pairs that are not positive."""
  return [
      math.log(n / d)
      for n, d in zip(numerators, denominators)
      if n > 0 and d > 0 and math.isfinite(n) and math.isfinite(d)
  ]


def _median_ratio(
    numerators: _Sequence[float], denominators: _Sequence[float]
) -> float | None:
  """Median of paired ratios, ignoring non-positive pairs.

  This is the point estimate that `speedup_interval` brackets, so it always
  lies inside that interval. Unlike the geometric mean, a few very slow
  samples on one side move it by one rank at most.

  Args:
    numerators: Numerator of each pair.
    denominators: Denominator of each pair.

  Returns:
    The median ratio, or None if no pair was usable.
  """
  logs = _paired_log_ratios(numerators, denominators)
  if not logs:
    return None
  return math.exp(statistics.median(logs))


def geomean_of_config_medians(
    paired_times: _Sequence[tuple[_Sequence[float], _Sequence[float]]],
) -> float | None:
  """Geometric mean over configs of each config's median paired speedup.

  Every config has the same weight, whatever its sample count, and a few slow
  samples move the median of their config by one rank at most.

  Args:
    paired_times: Per config, `(reference times, candidate times)`.

  Returns:
    The geometric mean, or None if no config has a usable pair.
  """
  medians = [
      median
      for ref_times, code_times in paired_times
      if (median := _median_ratio(ref_times, code_times)) is not None
  ]
  if not medians:
    return None
  return math.exp(sum(math.log(m) for m in medians) / len(medians))


def _sign_test_rank(n: int, confidence: float) -> int:
  """Returns the order-statistic rank for a sign-test median interval.

  For `n` sorted values, `[x_(k), x_(n+1-k)]` contains the population median
  with probability `1 - 2 * P(B < k)`, where `B` is binomial with `n` trials
  and probability one half. This makes no assumption about the shape of the
  distribution, so one slow sample can move the interval by one rank at most.

  The tail sums are exact integers, compared with `(1 - confidence) * 2**n`
  as an exact fraction, so no floating-point power of two can overflow for any
  `n`.

  Args:
    n: Number of values.
    confidence: Required two-sided coverage, e.g. 0.95.

  Returns:
    The largest 1-based rank `k` that gives at least `confidence`, or 0 if no
    rank does, because `n` is too small.

  Raises:
    ValueError: If `confidence` is not strictly between 0 and 1.
  """
  if not 0.0 < confidence < 1.0:
    raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
  if n <= 0:
    return 0
  # 2 * P(B < k) <= 1 - confidence, as integers: 2 * tail <= alpha * 2**n.
  alpha = fractions.Fraction(1.0 - confidence).limit_denominator(10**9)
  limit = alpha * (1 << n)
  rank = 0
  tail = 0  # sum of comb(n, i) for i < k.
  term = 1  # comb(n, k - 1).
  for k in range(1, (n + 1) // 2 + 1):
    tail += term
    if 2 * tail > limit:
      break
    rank = k
    term = term * (n - k + 1) // k
  return rank


def speedup_interval(
    ref_times: _Sequence[float],
    code_times: _Sequence[float],
    confidence: float = SPEEDUP_INTERVAL_CONFIDENCE,
) -> tuple[float, float] | None:
  """Computes a distribution-free interval on the median paired speedup.

  Each sample gives one ratio, reference time over candidate time. The
  interval comes from the order statistics of those ratios (a sign-test
  interval). It is not symmetric around the mean, and a few slow samples on one
  side cannot move it far. A noise band alone does not do this: a band is at
  most `MAX_SPEEDUP_EPSILON` wide, so a large spread can still produce a
  "faster" verdict between identical kernels.

  Args:
    ref_times: Per-sample reference execution times.
    code_times: Per-sample candidate execution times, paired by index.
    confidence: Required two-sided coverage.

  Returns:
    `(low, high)` speedups, or None if there are too few usable pairs for the
    coverage. At 95% coverage, at least 6 pairs are necessary.
  """
  return _interval_from_logs(
      _paired_log_ratios(ref_times, code_times), confidence
  )


def _interval_from_logs(
    logs: _Sequence[float], confidence: float
) -> tuple[float, float] | None:
  """Returns the sign-test interval on the median of log ratios, or None."""
  ordered = sorted(logs)
  rank = _sign_test_rank(len(ordered), confidence)
  if not rank:
    return None
  return math.exp(ordered[rank - 1]), math.exp(ordered[len(ordered) - rank])


def _equal_weight_log_ratios(
    paired_times: _Sequence[tuple[_Sequence[float], _Sequence[float]]],
) -> list[float]:
  """Pools the paired log ratios of several configs with equal weight.

  Each config gives the same number of values: the smallest number of usable
  pairs over the configs, `m`. A config with more pairs gives `m` evenly
  spaced order statistics of its sorted log ratios, so its distribution keeps
  its shape but not its sample count. Without this, a config with 20 samples
  at 2x and one with 4 samples at 0.5x would pool to a median of 2x. When all
  configs have the same number of pairs, every pair is kept.

  Args:
    paired_times: Per config, `(reference times, candidate times)`, paired by
      index within the config.

  Returns:
    The pooled log ratios. A config with no usable pair is left out, so the
    caller must check usable times first. Empty when no config has a usable
    pair.
  """
  per_config = [
      sorted(logs)
      for numerators, denominators in paired_times
      if (logs := _paired_log_ratios(numerators, denominators))
  ]
  if not per_config:
    return []
  count = min(len(logs) for logs in per_config)
  pooled: list[float] = []
  for logs in per_config:
    step = len(logs) / count
    pooled.extend(logs[int((i + 0.5) * step)] for i in range(count))
  return pooled


def sample_times(
    result: xloop_item_pb2.ExecutionResult, role: str
) -> list[float]:
  """Per-sample execution times for one role, in microseconds."""
  field = f"{role}_execution_time"
  return [getattr(s, field) for s in result.sample_execution_results]


def _float_list(value: Any) -> list[float] | None:
  """Returns `value` as a list of floats, or None if it is not one."""
  if not isinstance(value, list):
    return None
  try:
    return [float(v) for v in value]
  except (TypeError, ValueError):
    return None


def _timing_source(
    results: Mapping[str, Any], role: str
) -> tuple[_TimingSource, list[float]]:
  """Returns where the per-sample times of one role come from, and the times.

  Device-derived times are preferred whenever the trace yielded a usable set.
  Wall-clock times around a jitted call include host dispatch, which on a v6e
  is ~160us against ~2.5us of compute for a 1024-cube matmul, so they cannot
  resolve a microbenchmark. They stay as a report, but `build_execution_result`
  never pairs them with trace times of another role.

  Args:
    results: The worker's results payload.
    role: Role to read.

  Returns:
    A `(source, times)` pair, where source is `TIMING_SOURCE_TRACE` or
    `TIMING_SOURCE_WALL_CLOCK`. Times may be empty, in which case the caller
    spreads the aggregate.
  """
  trace = _float_list(results.get(f"{role}_trace_matched_execution_times_sec"))
  if trace:
    return TIMING_SOURCE_TRACE, trace
  wall = _float_list(results.get(f"{role}_per_sample_sec"))
  if wall:
    return TIMING_SOURCE_WALL_CLOCK, wall
  return TIMING_SOURCE_WALL_CLOCK, []


def _source_name(source: _TimingSource) -> str:
  """Returns a short name of a `RoleResult.TimingSource`, e.g. "trace"."""
  try:
    name = xloop_item_pb2.RoleResult.TimingSource.Name(source)
  except ValueError:
    return str(source)
  return name.removeprefix("TIMING_SOURCE_").lower()


def _integrity_failures(
    results: Mapping[str, Any], roles: _Sequence[str]
) -> dict[str, list[str]]:
  """Returns the timing integrity failures of each role that has any.

  Reads `timing_integrity_failures` (role to reasons) and each role's
  `{role}_timing_failure` (one reason, empty when the timing is good). The
  same reason in both, with or without the `FAIL_TIMING: ` prefix, is kept
  once.

  Args:
    results: The worker's results payload.
    roles: Roles that ran.

  Returns:
    The reasons without the `FAIL_TIMING: ` prefix, keyed by role. Empty when
    the timing of every role is good.
  """
  failures: dict[str, list[str]] = {}

  def add(role: str, reason: Any) -> None:
    text = str(reason)
    prefix = f"{FAIL_TIMING}: "
    if text.startswith(prefix):
      text = text[len(prefix) :]
    if text and text not in failures.get(role, []):
      failures.setdefault(role, []).append(text)

  raw = results.get("timing_integrity_failures")
  if isinstance(raw, Mapping):
    for role, reasons in raw.items():
      if isinstance(reasons, str):
        reasons = [reasons]
      if isinstance(reasons, list):
        for reason in reasons:
          if reason:
            add(str(role), reason)
  for role in roles:
    reason = results.get(f"{role}_timing_failure")
    if isinstance(reason, str) and reason:
      add(role, reason)
  return failures


def _choose_sources(
    results: Mapping[str, Any], roles: _Sequence[str], num_samples: int
) -> tuple[
    dict[str, tuple[_TimingSource, list[float]]], dict[str, list[str]], str
]:
  """Chooses the timing source of every role, failing closed.

  The roles of one config are compared sample by sample, so their times must
  come from the same source. Device times of one role are never paired with
  wall-clock times of another: when the trace gave times for some roles and
  not for others, every role is marked `TIMING_SOURCE_INVALID`, its times are
  dropped, and the config gets no speedup. A timing integrity failure of any
  role does the same, and so does a list of per-sample times whose length is
  not the number of samples.

  Args:
    results: The worker's results payload.
    roles: Roles that ran.
    num_samples: The number of samples of the config.

  Returns:
    The `(source, times)` pair of each role, the timing integrity failures of
    each role that has any, and an error message that starts with
    `FAIL_TIMING` when the timing is invalid, else "".
  """
  sources = {role: _timing_source(results, role) for role in roles}
  failures = _integrity_failures(results, roles)
  for role, (_, times) in sources.items():
    if times and num_samples and len(times) != num_samples:
      failures.setdefault(role, []).append(
          f"{len(times)} per-sample times for {num_samples} samples"
      )
  if failures:
    detail = "; ".join(
        f"{role}: {', '.join(reasons)}"
        for role, reasons in sorted(failures.items())
    )
    reason = f"{FAIL_TIMING}: timing integrity check failed ({detail})"
  else:
    kinds = {source for source, _ in sources.values()}
    if len(kinds) <= 1:
      return sources, failures, ""
    detail = ", ".join(
        f"{role}={_source_name(source)}"
        for role, (source, _) in sorted(sources.items())
    )
    reason = (
        f"{FAIL_TIMING}: the roles have different timing sources ({detail});"
        " device times are never paired with wall-clock times"
    )
  return {role: (TIMING_SOURCE_INVALID, []) for role in roles}, failures, reason


def _device_times(
    results: Mapping[str, Any], role: str
) -> dict[str, list[float]]:
  """Each device's per-sample times for one role, keyed by device id.

  Args:
    results: The worker's results payload.
    role: Role to read.

  Returns:
    The times, or an empty dictionary if the run used one device or the
    payload holds no usable detail. Malformed entries are skipped.
  """
  raw = results.get(f"{role}_device_execution_times_sec")
  if not isinstance(raw, Mapping):
    return {}
  per_device: dict[str, list[float]] = {}
  for device, times in raw.items():
    values = _float_list(times)
    if values is not None:
      per_device[str(device)] = values
  return per_device


def _is_true(value: Any) -> bool:
  """Whether a results value is the boolean True, not merely truthy."""
  return isinstance(value, bool) and value


def speedup_reliable(item: xloop_item_pb2.XLoopItem) -> bool:
  """Whether the item's speedup comes from a timing that fits its roles.

  False when a config of the item was timed in module mode with a `skip_jit`
  role, or with a role over a mesh, which the user chose with
  `--timing_mode=module`. Module mode then times one module of an
  implementation that may run several, or each device's module, which holds
  the launch skew of the mesh. Also False when a role was timed by the host
  clock, e.g. on a CPU, because those times hold host dispatch and noise. The
  speedup is still reported.

  Args:
    item: An executed item.

  Returns:
    False if any config has a note that starts with `timing_suspect:`.
  """
  for result in item.execution_results.values():
    for recorded in _role_results(result).values():
      for note in recorded.timing_notes:
        if note.startswith(_TIMING_SUSPECT_PREFIX):
          return False
  return True


# What one role recorded in one config, or None. Kept as a name of this module
# for callers that import it from here.
role_result = input_utils.role_result


def _role_results(
    result: xloop_item_pb2.ExecutionResult,
) -> dict[str, xloop_item_pb2.RoleResult]:
  """Returns the role results of one config that are set, keyed by role."""
  out = {}
  for role in input_utils.ROLES:
    recorded = role_result(result, role)
    if recorded is not None:
      out[role] = recorded
  return out


def _finite_number(value: Any) -> float | None:
  """Returns `value` as a finite float, or None if it is not one."""
  if isinstance(value, bool) or not isinstance(value, (int, float, str)):
    return None
  try:
    number = float(value)
  except ValueError:
    return None
  return number if math.isfinite(number) else None


def _role_notes(results: Mapping[str, Any], role: str) -> list[str]:
  """Returns the timing notes of one role, plus the window-mode details."""
  notes = results.get(f"{role}_timing_notes")
  out = [str(note) for note in notes] if isinstance(notes, list) else []
  module_mode = results.get(f"{role}_timing_mode", _MODULE_MODE) == _MODULE_MODE
  if _is_true(results.get(f"{role}_skip_jit")) and module_mode:
    out.append(_TIMING_SUSPECT_SKIP_JIT)
  device_count = _finite_number(results.get(f"{role}_mesh_device_count"))
  if module_mode and device_count is not None and device_count > 1:
    out.append(_TIMING_SUSPECT_MESH)
  return out


def _module_names(value: Any) -> list[str]:
  """Returns the module base names of a `results.json` value, sorted, once.

  Args:
    value: A name, a list of names, a list of per-sample lists of names, a list
      of per-sample name-to-count dictionaries, or one such dictionary. A name
      with a ", " in it is split, as older workers joined names that way. A
      trailing program id, as in `jit__matmul(1169)`, is dropped.
  """
  names: set[str] = set()
  pending = [value]
  while pending:
    current = pending.pop()
    if isinstance(current, str):
      names.update(_base_name(part) for part in current.split(", "))
    elif isinstance(current, Mapping):
      pending.extend(str(key) for key in current)
    elif isinstance(current, (list, tuple)):
      pending.extend(current)
  names.discard("")
  return sorted(names)


def _base_name(module_name: str) -> str:
  """Returns an XLA module name without a trailing `(<program id>)`."""
  name = module_name.strip()
  head, separator, tail = name.rpartition("(")
  if separator and tail.endswith(")") and tail[:-1].isdigit():
    return head
  return name


def _fill_timing_detail(
    results: Mapping[str, Any],
    roles: _Sequence[str],
    sources: Mapping[str, tuple[_TimingSource, list[float]]],
    out: xloop_item_pb2.ExecutionResult,
) -> None:
  """Copies the per-role timing metadata of `results` into `out`.

  The trace details (device, modules, mode, window-mode counts and the
  wall-to-device ratio) are copied only for trace times. Notes, the input
  digest and the SQNR apply to every source.

  Args:
    results: The worker's results payload.
    roles: Roles that ran.
    sources: The `(source, times)` pair of each role.
    out: Result to fill.
  """
  for role in roles:
    source, times = sources[role]
    recorded = getattr(out, f"{role}_role_result")
    recorded.timing_source = source
    # Notes apply to every source: they also say why a role has no trace
    # times.
    recorded.timing_notes.extend(_role_notes(results, role))
    if source == TIMING_SOURCE_WALL_CLOCK and times:
      recorded.timing_notes.append(_TIMING_SUSPECT_WALL_CLOCK)
    if source == TIMING_SOURCE_TRACE:
      _fill_trace_detail(results, role, times, recorded)
    _fill_sqnr(results, role, recorded)
    digest = _input_digest(results.get(f"{role}_input_sha256"))
    if digest:
      recorded.input_sha256 = digest


def _fill_sqnr(
    results: Mapping[str, Any], role: str, out: xloop_item_pb2.RoleResult
) -> None:
  """Copies the SQNR report, status and value of one role into `out`.

  The value is kept only when it is finite. Results without a status hold no
  SQNR report, so they leave the fields unset.

  Args:
    results: The worker's results payload.
    role: The role.
    out: Result to fill.
  """
  status = _SQNR_STATUSES.get(str(results.get(f"{role}_outputs_sqnr_status")))
  if status is None:
    return
  out.outputs_sqnr_status = status
  sqnr_db = _first_number(results, (f"{role}_outputs_sqnr_db",))
  if sqnr_db is not None and math.isfinite(sqnr_db):
    out.outputs_sqnr_db = sqnr_db
  report = results.get(f"{role}_outputs_sqnr")
  if isinstance(report, Mapping):
    fill_sqnr_report(report, out.outputs_sqnr)


def fill_sqnr_report(
    report: Mapping[str, Any], out: xloop_item_pb2.SqnrReport
) -> None:
  """Copies the summary of a `sqnr_report_lib.compare_outputs` report.

  Unknown keys, values of the wrong type and None values are skipped. The
  per-leaf reports stay in `results.json`: `out` keeps the counts.

  Args:
    report: The report, with the settings that the worker adds to it.
    out: Message to fill.
  """
  status = _SQNR_REPORT_STATUSES.get(str(report.get("status")))
  if status is not None:
    out.status = status
  sqnr_status = _SQNR_STATUSES.get(str(report.get("sqnr_status")))
  if sqnr_status is not None:
    out.sqnr_status = sqnr_status
  for name in ("passed", "enforced", "strict"):
    if isinstance(report.get(name), bool):
      setattr(out, name, report[name])
  for name in ("sqnr_db", "threshold_db"):
    value = _finite_number(report.get(name))
    if value is not None:
      setattr(out, name, value)
  for name in ("threshold_source", "gate_math", "min_db", "floor_source"):
    if isinstance(report.get(name), str):
      setattr(out, name, report[name])
  # "" means that the floor did not come from the environment: leave it unset.
  if isinstance(report.get("floor_env"), str) and report["floor_env"]:
    out.floor_env = report["floor_env"]
  if isinstance(report.get("worst_sqnr_leaf"), str):
    out.worst_leaf = report["worst_sqnr_leaf"]
  for field, key in (
      ("worst_sample", "worst_sqnr_sample"),
      ("budget_bytes", "budget_bytes"),
      ("samples_total", "samples_total"),
  ):
    value = report.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
      setattr(out, field, value)
  for threshold in report.get("thresholds") or ():
    if not isinstance(threshold, Mapping):
      continue
    entry = out.thresholds.add()
    value = _finite_number(threshold.get("threshold_db"))
    if value is not None:
      entry.threshold_db = value
    if isinstance(threshold.get("threshold_source"), str):
      entry.threshold_source = threshold["threshold_source"]
  leaves = []
  for sample in report.get("samples") or ():
    if isinstance(sample, Mapping):
      leaves.extend(
          leaf
          for leaf in sample.get("leaves") or ()
          if isinstance(leaf, Mapping)
      )
  if leaves or isinstance(report.get("samples"), list):
    out.leaves_total = len(leaves)
    out.leaves_skipped = sum(
        leaf.get("sqnr_status") == "skipped_over_budget" for leaf in leaves
    )
    out.leaves_measured = out.leaves_total - out.leaves_skipped
  for name in ("failed_reasons", "warnings"):
    values = report.get(name)
    if isinstance(values, list):
      getattr(out, name).extend(
          str(value) for value in values[:_MAX_SQNR_MESSAGES]
      )


def sqnr_status_label(status: int) -> str:
  """Returns the text of an SQNR status, e.g. "exact", or "" if unset."""
  for label, value in _SQNR_STATUSES.items():
    if value == status:
      return label
  return ""


def _fill_trace_detail(
    results: Mapping[str, Any],
    role: str,
    device_times: _Sequence[float],
    out: xloop_item_pb2.RoleResult,
) -> None:
  """Copies the trace details of one role with trace times into `out`."""
  device = results.get(f"{role}_timing_device")
  if isinstance(device, str) and device:
    out.timing_device = device
  out.timing_modules.extend(_module_names(results.get(f"{role}_timing_module")))
  mode = results.get(f"{role}_timing_mode")
  if isinstance(mode, str) and mode in _TIMING_MODES:
    out.timing_mode = _TIMING_MODES[mode]
  modules_per_sample = _finite_number(results.get(f"{role}_modules_per_sample"))
  if modules_per_sample is not None and 0 <= modules_per_sample < 2**31:
    out.modules_per_sample = int(modules_per_sample)
  out.engine_modules.extend(
      _module_names(results.get(f"{role}_engine_modules"))
  )
  separator = _finite_number(results.get(f"{role}_separator_median_us"))
  if separator is not None:
    out.separator_median_us = separator
  ratio = _finite_number(results.get(f"{role}_wall_to_device_ratio"))
  if ratio is None:
    ratio = _wall_to_device_ratio(results, role, device_times)
  if ratio is not None:
    out.wall_to_device_ratio = ratio
  cores = results.get(f"{role}_active_tensor_cores")
  if isinstance(cores, (list, tuple)):
    out.active_tensor_cores.extend(str(core) for core in cores)
  _fill_scope_measurements(results.get(f"{role}_scope_measurements"), out)


def _fill_scope_measurements(
    value: Any, out: xloop_item_pb2.RoleResult
) -> None:
  """Copies a role's named-scope measurements into `out`.

  The scopes that the run asked for keep their order. The scopes that it
  found by the minimum fraction follow, sorted by name. Times go from
  seconds to microseconds. A record that is not a mapping is skipped, and an
  unknown status is left unset.

  Args:
    value: `{role}_scope_measurements` from the results: `{"scopes": {matcher:
      record}, "discovered_scopes": {name: record}, "all_scopes_min_fraction":
      fraction}`, where a record is `{"status", "times_sec", "per_device_sec"}`.
    out: Result to fill.
  """
  if not isinstance(value, Mapping):
    return
  for key, discovered in (("scopes", False), ("discovered_scopes", True)):
    scopes = value.get(key)
    if not isinstance(scopes, Mapping):
      continue
    names = sorted(scopes, key=str) if discovered else list(scopes)
    for name in names:
      record = scopes[name]
      if not isinstance(record, Mapping):
        continue
      measurement = out.scope_measurements.add(
          matcher=str(name), discovered=discovered
      )
      status = _SCOPE_STATUSES.get(str(record.get("status")))
      if status is not None:
        measurement.status = status
      measurement.times_us.extend(_seconds_to_us(record.get("times_sec")))
      per_device = record.get("per_device_sec")
      if isinstance(per_device, Mapping):
        for core, times in per_device.items():
          measurement.per_device_us[str(core)].times_us.extend(
              _seconds_to_us(times)
          )
  fraction = _finite_number(value.get("all_scopes_min_fraction"))
  if fraction is not None:
    out.scope_min_fraction = fraction


def _seconds_to_us(value: Any) -> list[float]:
  """Returns a list of seconds in microseconds, or [] if it is not a list."""
  return [seconds * 1e6 for seconds in _float_list(value) or []]


def _first_number(
    results: Mapping[str, Any], keys: _Sequence[str]
) -> float | None:
  """Returns the first of `keys` that holds a number other than NaN, or None.

  An infinity is kept: older results wrote an infinite SQNR for identical
  outputs.

  Args:
    results: The worker's results payload.
    keys: Keys to try, in order.
  """
  for key in keys:
    value = results.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      if not math.isnan(value):
        return float(value)
  return None


def _wall_to_device_ratio(
    results: Mapping[str, Any], role: str, device_times: _Sequence[float]
) -> float | None:
  """Returns the median of the per-sample wall over device time, or None."""
  wall = _float_list(results.get(f"{role}_per_sample_sec")) or []
  ratios = [
      w / d
      for w, d in zip(wall, device_times)
      if d > 0 and math.isfinite(w) and math.isfinite(d)
  ]
  return statistics.median(ratios) if ratios else None


def _input_digest(value: Any) -> str:
  """Returns one SHA-256 for a role's inputs, or "" when none is recorded.

  Args:
    value: A digest, or a list of per-sample digests.

  Returns:
    The digest itself, or the SHA-256 of the per-sample digests joined by
    newlines, so roles that got the same inputs get the same value.
  """
  if isinstance(value, str):
    return value
  if isinstance(value, list) and value:
    joined = "\n".join(str(v) for v in value)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
  return ""


def _correctness_applicable(results: Mapping[str, Any]) -> bool:
  """Whether the worker checked the candidates' outputs against the reference.

  The worker writes `correctness_not_applicable` when it did not check them:
  there is no reference, or the item asks for no check.

  Args:
    results: The worker's results payload.

  Returns:
    False if the worker recorded that it did not check the outputs.
  """
  return not results.get("correctness_not_applicable", False)


def _run_errors(results: Mapping[str, Any]) -> list[str]:
  """Returns the run-level errors that the worker recorded in `results`."""
  errors = []
  if _is_true(results.get("timeout")):
    errors.append("TIMEOUT: the worker did not finish in time")
  return errors


def build_execution_result(
    results: Mapping[str, Any], roles: _Sequence[str] | None = None
) -> xloop_item_pb2.ExecutionResult:
  """Converts a worker's `results.json` payload into an `ExecutionResult`.

  Args:
    results: The dictionary written by `eval_jax_lib.serialize_results`,
      optionally augmented with correctness verdicts by the worker.
    roles: Roles to read. Defaults to all conventional roles; absent ones are
      skipped.

  Returns:
    The populated result, with times in microseconds (the payload holds
    seconds). Each role that ran has a `*_role_result`. Per-sample times are
    device durations read back from the emitted trace where available, and
    wall-clock measurements otherwise. `RoleResult.timing_source` records
    which. All roles of a config use the same source: when they do not, when
    a timing integrity check failed, or when a list of per-sample times does
    not have one entry per sample, every role says `TIMING_SOURCE_INVALID`,
    the per-sample times are zero, and `error_message` starts with
    `FAIL_TIMING`. Trace times also go in each sample's
    `*_trace_matched_execution_times` under `TOTAL_EXEC_TIME_NAME`. For trace
    times, `timing_device` names the device that set them most often and
    `timing_modules` the modules that were timed. When the run used more than
    one device, the per-device maps of each sample hold every device's time,
    and the sample's time is the slowest of them. `timing_notes` says why a
    device was left out or why the trace gave no times. When the worker did
    not check the outputs (`correctness_not_applicable`), the
    `*_outputs_match_reference` fields stay unset.
  """
  roles = list(roles) if roles is not None else list(input_utils.ROLES)
  present = [r for r in roles if f"{r}_active_sec" in results]

  out = xloop_item_pb2.ExecutionResult()
  out.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS

  count = _finite_number(results.get("num_executions"))
  num_samples = int(count) if count is not None and count > 0 else 0
  sources, failures, timing_error = _choose_sources(
      results, present, num_samples
  )
  _fill_timing_detail(results, present, sources, out)
  for role in present:
    notes = getattr(out, f"{role}_role_result").timing_notes
    notes.extend(r for r in failures.get(role, []) if r not in notes)
  errors = _run_errors(results)
  if errors:
    out.execution_status = xloop_item_pb2.CodeStatus.TIMEOUT
  if timing_error:
    errors.append(timing_error)
  if errors:
    out.error_message = "; ".join(errors)

  # Device detail belongs to trace times only; a wall-clock fallback has none.
  device_times = {
      role: _device_times(results, role)
      for role in present
      if sources[role][0] == TIMING_SOURCE_TRACE
  }
  applicable = _correctness_applicable(results)
  for index in range(num_samples):
    sample = out.sample_execution_results.add()
    for role in present:
      source, per_sample = sources[role]
      if source == TIMING_SOURCE_INVALID:
        value = 0.0
      elif per_sample:
        value = per_sample[index]
      else:
        # Neither source retained per-sample detail; spread the aggregate.
        active = _finite_number(results.get(f"{role}_active_sec")) or 0.0
        value = active / num_samples
      setattr(sample, f"{role}_execution_time", value * _US_PER_SEC)
      if source == TIMING_SOURCE_TRACE:
        trace_matched = getattr(sample, f"{role}_trace_matched_execution_times")
        trace_matched[TOTAL_EXEC_TIME_NAME] = value * _US_PER_SEC

    for role, per_device in device_times.items():
      field = getattr(sample, f"{role}_device_execution_times")
      for device, times in per_device.items():
        if index < len(times):
          field[device] = times[index] * _US_PER_SEC

    for role in present:
      if role == input_utils.REFERENCE_ROLE:
        continue
      verdicts = results.get(f"{role}_per_sample_match")
      if isinstance(verdicts, list) and index < len(verdicts):
        matched = verdicts[index]
      else:
        matched = results.get(f"{role}_outputs_match_reference")
      if not applicable:
        # The values were not compared (`CORRECTNESS = 'none'`), but the
        # structure, shapes and dtypes were: a sample that failed those
        # checks fails. Unset means "not checked", which the summary shows as
        # SKIPPED.
        if matched is not None and not matched:
          setattr(sample, f"{role}_outputs_match_reference", False)
        continue
      # A missing verdict fails closed.
      setattr(sample, f"{role}_outputs_match_reference", bool(matched))

  environment = results.get("environment")
  if isinstance(environment, Mapping):
    _fill_environment(environment, out.environment)

  for role in present:
    ulp_report = results.get(f"{role}_outputs_ulp")
    if isinstance(ulp_report, Mapping):
      _fill_ulp_report(
          ulp_report, getattr(out, f"{role}_role_result").outputs_ulp
      )
  _fill_correctness_checks(results, present, out)
  _fill_baseline_checks(results, present, out)
  _fill_oracle_note(results, present, out)

  return out


def _fill_correctness_checks(
    results: Mapping[str, Any],
    roles: _Sequence[str],
    out: xloop_item_pb2.ExecutionResult,
) -> None:
  """Records on each candidate role the checks that decided its outputs.

  Args:
    results: The worker's results: `correctness_checks` and
      `correctness_checks_source`.
    roles: The roles that ran.
    out: The config's result, changed in place.
  """
  checks = results.get("correctness_checks")
  if not isinstance(checks, list):
    return
  source = results.get("correctness_checks_source")
  for role in roles:
    if role == input_utils.REFERENCE_ROLE:
      continue
    result = getattr(out, f"{role}_role_result")
    result.correctness_checks.extend(str(check) for check in checks)
    if isinstance(source, str) and source:
      result.correctness_checks_source = source


def _fill_oracle_note(
    results: Mapping[str, Any],
    roles: _Sequence[str],
    out: xloop_item_pb2.ExecutionResult,
) -> None:
  """Adds the task's oracle note to each role that has no oracle error.

  The worker writes one `oracle_note` per task when it could not measure the
  oracle (for example "oracle not measured: ..."). Without it, a role's unset
  `oracle_error` does not say why it is unset.

  Args:
    results: The worker's results payload.
    roles: Roles that ran.
    out: Result to fill.
  """
  note = results.get("oracle_note")
  if not isinstance(note, str) or not note:
    return
  for role in roles:
    recorded = getattr(out, f"{role}_role_result")
    if (
        not recorded.HasField("oracle_error")
        and note not in recorded.timing_notes
    ):
      recorded.timing_notes.append(note)


def _fill_baseline_checks(
    results: Mapping[str, Any],
    roles: _Sequence[str],
    out: xloop_item_pb2.ExecutionResult,
) -> None:
  """Copies the checks of a run on host-made inputs into `out`.

  With host-made inputs (a baseline from another platform), every role's
  `input_sha256` is the platform-neutral digest of those inputs, and each
  candidate role has its comparison with the baseline's goldens and its error
  against the float64 oracle, as proto3 JSON objects.

  Args:
    results: The worker's results payload.
    roles: Roles that ran.
    out: Result to fill.
  """
  digest = results.get("host_input_digest")
  for role in roles:
    recorded = getattr(out, f"{role}_role_result")
    if isinstance(digest, str) and digest:
      recorded.input_sha256 = digest
    for key, field in (
        (f"{role}_golden_compare", recorded.golden_compare),
        (f"{role}_oracle_error", recorded.oracle_error),
    ):
      value = results.get(key)
      if isinstance(value, dict):
        try:
          json_format.ParseDict(value, field)
        except json_format.ParseError:
          recorded.timing_notes.append(f"{key} cannot be read")


def fill_ulp_report(
    ulp_report: Mapping[str, Any], out: xloop_item_pb2.UlpReport
) -> None:
  """Copies a report of `ulp_report_lib.compare_outputs` into `out`."""
  _fill_ulp_report(ulp_report, out)


def _fill_ulp_report(
    ulp_report: Mapping[str, Any], out: xloop_item_pb2.UlpReport
) -> None:
  """Copies the known keys of a worker's ULP report into `out`.

  As in `_fill_environment`, unknown keys and values of the wrong type are
  skipped, and so is a None value, which means "not measured". A `status`
  that is not one of the known values is recorded as `STATUS_UNSPECIFIED`,
  and its text is added to `detail`.

  Args:
    ulp_report: Report from `ulp_report_lib.compare_outputs`.
    out: Message to fill.
  """
  for field in out.DESCRIPTOR.fields:
    value = ulp_report.get(field.name)
    if value is None:
      continue
    if field.name == "histogram":
      if isinstance(value, Mapping):
        for bucket, count in value.items():
          count = _finite_number(count)
          if count is not None:
            out.histogram[str(bucket)] = int(count)
      continue
    if field.name == "measured_on":
      measured_on = _ULP_MEASURED_ON.get(str(value))
      if measured_on is not None:
        out.measured_on = measured_on
      continue
    if field.name == "max_tolerance_ratio" and (_finite_number(value) is None):
      # An unbounded ratio has no value.
      continue
    if field.name == "status":
      status = _ULP_STATUSES.get(str(value))
      if status is None:
        out.status = xloop_item_pb2.UlpReport.STATUS_UNSPECIFIED
        detail = ulp_report.get("detail")
        out.detail = "; ".join(
            str(part) for part in (detail, f"status {value}") if part
        )
      else:
        out.status = status
      continue
    try:
      if input_utils.is_repeated(field):
        if isinstance(value, (list, tuple)):
          getattr(out, field.name).extend(int(v) for v in value)
      elif field.type == field.TYPE_STRING:
        setattr(out, field.name, str(value))
      elif field.type == field.TYPE_BOOL:
        setattr(out, field.name, bool(value))
      elif field.type == field.TYPE_DOUBLE:
        setattr(out, field.name, float(value))
      else:
        setattr(out, field.name, int(value))
    except (TypeError, ValueError, OverflowError):
      continue


def _fill_environment(
    environment: Mapping[str, Any], out: xloop_item_pb2.RunEnvironment
) -> None:
  """Copies the known keys of an environment record into `out`.

  Unknown keys and values of the wrong shape are skipped, so a worker built
  from a newer engine cannot fail the run by recording more than this one
  knows about. A 0 is kept: it is a valid NUMA node.

  Args:
    environment: Record produced by `eval_jax_lib.describe_environment`.
    out: Message to fill.
  """
  for field in out.DESCRIPTOR.fields:
    value = environment.get(field.name)
    if value is None:
      continue
    if field.name == "device_scope":
      scope = _DEVICE_SCOPES.get(str(value))
      if scope is not None:
        out.device_scope = scope
      continue
    try:
      if input_utils.is_repeated(field):
        if isinstance(value, (list, tuple)):
          getattr(out, field.name).extend(str(v) for v in value)
      elif field.type == field.TYPE_STRING:
        setattr(out, field.name, str(value))
      else:
        setattr(out, field.name, int(value))
    except (TypeError, ValueError, OverflowError):
      continue


def _severity(status: int) -> int:
  """Returns how severe a `CodeStatus` is. Larger is more severe."""
  try:
    name = xloop_item_pb2.CodeStatus.Name(status)
  except ValueError:
    return len(_STATUS_SEVERITY_ORDER)
  try:
    return _STATUS_SEVERITY_ORDER.index(name)
  except ValueError:
    return len(_STATUS_SEVERITY_ORDER)


def _usable(time_us: float) -> bool:
  """Whether a per-sample time is a positive finite number."""
  return math.isfinite(time_us) and time_us > 0


def _roles_that_ran(result: xloop_item_pb2.ExecutionResult) -> set[str]:
  """Returns the roles that ran in one config.

  Every role that ran has a `*_role_result`. Results without any fall back to
  the roles with a positive finite time in some sample.

  Args:
    result: The result of one config.
  """
  recorded = _role_results(result)
  if recorded:
    return set(recorded)
  return {
      role
      for role in input_utils.ROLES
      if any(_usable(t) for t in sample_times(result, role))
  }


def _correctness(
    item: xloop_item_pb2.XLoopItem, role: str
) -> tuple[bool | None, bool]:
  """Returns whether a candidate's outputs match, and whether they were checked.

  Args:
    item: Item whose `execution_results` are populated.
    role: A candidate role, "custom" or "optimized".

  Returns:
    `(correct, skipped)`. `correct` is True if the role ran next to the
    reference in at least one config, and every sample of every such config
    was checked and matched. It is False if a checked sample did not match, if
    a config where both ran has no samples, or if a config has some samples
    checked and others not. Otherwise it is None, and `skipped` says whether
    that is because the outputs were not checked (True) or because the role
    never ran next to the reference (False).
  """
  field = f"{role}_outputs_match_reference"
  ran_with_reference = False
  unchecked = False
  for result in item.execution_results.values():
    ran = _roles_that_ran(result)
    if role not in ran or input_utils.REFERENCE_ROLE not in ran:
      continue
    ran_with_reference = True
    samples = result.sample_execution_results
    if not samples:
      return False, False
    checked = [sample.HasField(field) for sample in samples]
    if not all(checked):
      if any(checked):
        return False, False
      unchecked = True
      continue
    if not all(getattr(sample, field) for sample in samples):
      return False, False
  if not ran_with_reference:
    return None, False
  if unchecked:
    return None, True
  return True, False


def role_correctness(item: xloop_item_pb2.XLoopItem, role: str) -> bool | None:
  """Returns whether a candidate role's outputs match the reference.

  Args:
    item: Item whose `execution_results` are populated.
    role: A candidate role, "custom" or "optimized".

  Returns:
    True if the role ran next to the reference in at least one config and
    every sample of every such config was checked and matched. False if a
    checked sample did not match, or if a config where both ran has no
    samples. None if the role never ran next to the reference, or if its
    outputs were not checked (see `role_correctness_skipped`).
  """
  return _correctness(item, role)[0]


def role_correctness_skipped(item: xloop_item_pb2.XLoopItem, role: str) -> bool:
  """Whether a candidate ran next to the reference without an output check.

  Args:
    item: Item whose `execution_results` are populated.
    role: A candidate role, "custom" or "optimized".

  Returns:
    True if the outputs were not checked, for example because the item asks
    for no check, and no checked sample failed.
  """
  return _correctness(item, role)[1]


def _config_gate(
    name: str, result: xloop_item_pb2.ExecutionResult
) -> list[str]:
  """Returns why no speedup may be reported for one config, if any reason.

  A speedup needs the config to have run successfully with valid timing, and
  a usable time for every role that ran.

  Args:
    name: The config's name, for the reasons.
    result: The config's result.

  Returns:
    The reasons, or an empty list when the config may report a speedup.
  """
  if result.execution_status != xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS:
    status = xloop_item_pb2.CodeStatus.Name(result.execution_status)
    return [f"config {name!r} did not run successfully ({status})"]
  if TIMING_SOURCE_INVALID in {
      r.timing_source for r in _role_results(result).values()
  }:
    message = result.error_message or FAIL_TIMING
    return [f"config {name!r} has invalid timing: {message}"]
  reasons = []
  ran = _roles_that_ran(result)
  if not ran:
    reasons.append(f"config {name!r} has no usable time")
  for role in sorted(ran):
    if not any(_usable(t) for t in sample_times(result, role)):
      reasons.append(f"config {name!r} has no usable time for the {role} role")
  return reasons


def _speedup_gate(item: xloop_item_pb2.XLoopItem) -> list[str]:
  """Returns why no speedup may be reported for the item, if any reason.

  A speedup needs every config to pass `_config_gate`, and every config to
  use the same timing source, so no device time is ever paired with a
  wall-clock time. A config that did not record a timing source counts as
  its own source.

  Args:
    item: Item whose `execution_results` are populated.

  Returns:
    The reasons, or an empty list when speedups may be reported.
  """
  reasons = []
  sources: set[_TimingSource] = set()
  for name in sorted(item.execution_results):
    result = item.execution_results[name]
    reasons.extend(_config_gate(name, result))
    if result.execution_status == xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS:
      config_sources = {r.timing_source for r in _role_results(result).values()}
      sources.update(config_sources or {TIMING_SOURCE_UNSPECIFIED})
  sources.discard(TIMING_SOURCE_INVALID)
  if len(sources) > 1:
    names = ", ".join(sorted(_source_name(source) for source in sources))
    reasons.append(f"the configs have different timing sources ({names})")
  return reasons


def _paired_times(
    item: xloop_item_pb2.XLoopItem, numerator: str, denominator: str
) -> list[tuple[list[float], list[float]]]:
  """Per config, the per-sample times of two roles, in microseconds."""
  return [
      (sample_times(result, numerator), sample_times(result, denominator))
      for _, result in sorted(item.execution_results.items())
  ]


def _ran_anywhere(item: xloop_item_pb2.XLoopItem, role: str) -> bool:
  """Whether `role` ran in some config of `item`."""
  return any(
      role in _roles_that_ran(result)
      for result in item.execution_results.values()
  )


def _fill_output_quality(
    item: xloop_item_pb2.XLoopItem, report: xloop_item_pb2.ExecutionReport
) -> None:
  """Sets the report's largest ULP distance and SQNR summary of each role.

  The smallest SQNR comes from the configs with a finite value. The status
  is the worst of the configs in `_SQNR_STATUS_ORDER`. The SQNR report
  passes only when every config with a report passed it.

  Args:
    item: Item whose `execution_results` are populated.
    report: Report to fill.
  """
  for result in item.execution_results.values():
    for role in ("custom", "optimized"):
      recorded = role_result(result, role)
      if recorded is None:
        continue
      ulp_report = recorded.outputs_ulp
      if recorded.HasField("outputs_ulp") and ulp_report.HasField("max_ulp"):
        field = f"{role}_outputs_max_ulp"
        if not report.HasField(field) or ulp_report.max_ulp > getattr(
            report, field
        ):
          setattr(report, field, ulp_report.max_ulp)
      # A NaN is left out, so the minimum does not depend on config order.
      if recorded.HasField("outputs_sqnr_db") and not math.isnan(
          recorded.outputs_sqnr_db
      ):
        field = f"{role}_outputs_min_sqnr_db"
        if not report.HasField(field) or recorded.outputs_sqnr_db < getattr(
            report, field
        ):
          setattr(report, field, recorded.outputs_sqnr_db)
      if recorded.outputs_sqnr_status in _SQNR_STATUS_ORDER:
        field = f"{role}_outputs_sqnr_status"
        if not report.HasField(field) or _SQNR_STATUS_ORDER.index(
            recorded.outputs_sqnr_status
        ) < _SQNR_STATUS_ORDER.index(getattr(report, field)):
          setattr(report, field, recorded.outputs_sqnr_status)
      sqnr_report = recorded.outputs_sqnr
      if recorded.HasField("outputs_sqnr") and sqnr_report.HasField("passed"):
        field = f"{role}_outputs_sqnr_passed"
        setattr(
            report,
            field,
            sqnr_report.passed
            and (not report.HasField(field) or getattr(report, field)),
        )


# The key of the relative SQNR gate (`ScoringPolicy.Gates.
# max_sqnr_drop_db_vs_reference`) in reasons and gate failures.
GATE_SQNR_DROP_VS_REFERENCE = "sqnr_drop_vs_reference"


def oracle_sqnr_db(role: xloop_item_pb2.RoleResult) -> float | None:
  """Returns a role's SQNR against the oracle, or None when not measured.

  A role with no SQNR but a set, zero `OracleError.max_abs` matches the oracle
  exactly (`baseline_lib.oracle_error` sets no SQNR when there is no noise),
  so its SQNR is infinite.

  Args:
    role: The role's result in one config.
  """
  if not role.HasField("oracle_error"):
    return None
  error = role.oracle_error
  if error.HasField("sqnr_db"):
    return error.sqnr_db
  if error.HasField("max_abs") and error.max_abs == 0:
    return math.inf
  return None


def sqnr_status_rank(status: int) -> int:
  """Returns the rank of an SQNR status in xparity's order, 0 for the worst.

  An unknown or unset status ranks after every known one, so that it never
  hides a worse known status such as `error`.

  Args:
    status: A `RoleResult.outputs_sqnr_status` value.
  """
  if status in _SQNR_STATUS_ORDER:
    return _SQNR_STATUS_ORDER.index(status)
  return len(_SQNR_STATUS_ORDER)


def reference_sqnr_is_broken(reference_db: float) -> bool:
  """Returns whether a reference's SQNR against the oracle shows broken outputs.

  NaN and minus infinity are broken: `baseline_lib.oracle_error` gives minus
  infinity for a non-finite error, or for noise against an all-zero oracle.
  Against such a reference, every candidate SQNR would pass the relative SQNR
  gate. Plus infinity is an exact match, not a broken reference.

  Args:
    reference_db: The reference's SQNR against the oracle, in dB.
  """
  return math.isnan(reference_db) or reference_db == -math.inf


def sqnr_drop_detail(
    custom_db: float, reference_db: float, max_drop_db: float
) -> str:
  """Returns why a candidate SQNR fails the relative SQNR gate, or "".

  The candidate's SQNR against the oracle may be at most `max_drop_db` below
  the reference's SQNR against the same oracle. A NaN candidate SQNR fails.

  Args:
    custom_db: The candidate's SQNR against the oracle.
    reference_db: The reference's SQNR against the same oracle.
    max_drop_db: The largest drop allowed, in dB.
  """
  # A NaN candidate SQNR compares False with the bound, so it fails.
  if custom_db >= reference_db - max_drop_db:
    return ""
  return (
      f"candidate SQNR {custom_db:.2f} dB is more than {max_drop_db:g} dB"
      f" below the reference's {reference_db:.2f} dB against the oracle"
  )


def sqnr_drop_failure(
    result: xloop_item_pb2.ExecutionResult, max_drop_db: float
) -> str:
  """Returns why a config's candidate fails the relative SQNR gate, or "".

  Only a measured drop fails here: both roles have an SQNR against the same
  oracle, the reference's is not broken (`reference_sqnr_is_broken`), and the
  candidate's is more than `max_drop_db` below it. A missing SQNR, two
  different oracles or a broken reference SQNR return "": they say nothing
  about the candidate's outputs, and the scoring library reports them as a
  missing measurement or a broken item.

  Args:
    result: The config's result.
    max_drop_db: `ScoringPolicy.Gates.max_sqnr_drop_db_vs_reference`.
  """
  if not (
      result.HasField("custom_role_result")
      and result.HasField("reference_role_result")
  ):
    return ""
  custom = result.custom_role_result
  reference = result.reference_role_result
  custom_db = oracle_sqnr_db(custom)
  reference_db = oracle_sqnr_db(reference)
  if (
      custom_db is None
      or reference_db is None
      or reference_sqnr_is_broken(reference_db)
  ):
    return ""
  if (custom.oracle_error.oracle, custom.oracle_error.device) != (
      reference.oracle_error.oracle,
      reference.oracle_error.device,
  ):
    return ""
  return sqnr_drop_detail(custom_db, reference_db, max_drop_db)


def _sqnr_drop_failures(
    item: xloop_item_pb2.XLoopItem, max_drop_db: float | None
) -> list[str]:
  """Returns the relative SQNR gate failures of the item's configs.

  Args:
    item: Item whose `execution_results` are populated.
    max_drop_db: The gate, or None when the policy sets none.

  Returns:
    One `GATE_SQNR_DROP_VS_REFERENCE` reason per failed config, in config
    order. Empty without the gate.
  """
  if max_drop_db is None:
    return []
  failures = []
  for name in sorted(item.execution_results):
    detail = sqnr_drop_failure(item.execution_results[name], max_drop_db)
    if detail:
      failures.append(
          f"{GATE_SQNR_DROP_VS_REFERENCE}: config {name!r} {detail}"
      )
  return failures


def _config_outputs_mismatch(
    result: xloop_item_pb2.ExecutionResult, role: str
) -> bool:
  """Whether a candidate's outputs fail the check in one config.

  The rules are those of `role_correctness` for one config where the role
  ran next to the reference. A sample fails for any check that the run
  enforces, such as allclose, an enforced ULP limit or an enforced SQNR
  floor.

  Args:
    result: The config's result.
    role: A candidate role, "custom" or "optimized".

  Returns:
    True if a checked sample did not match, if the config has no samples, or
    if some samples were checked and others not.
  """
  field = f"{role}_outputs_match_reference"
  samples = result.sample_execution_results
  if not samples:
    return True
  checked = [sample.HasField(field) for sample in samples]
  if not all(checked):
    return any(checked)
  return not all(getattr(sample, field) for sample in samples)


def config_speedup(
    result: xloop_item_pb2.ExecutionResult,
    chip_band: float,
    role: str = "custom",
) -> xloop_item_pb2.ExecutionReport.ConfigSpeedup:
  """Judges a candidate role against the reference in one config.

  The rules are those of the item's verdict, on this config's paired samples
  only. The band is the larger of this config's spread band
  (`compute_speedup_epsilon`) and `chip_band`. The config's gates are not
  applied here (see `aggregate_report`).

  Args:
    result: The config's result.
    chip_band: The noise band of the chip (`chip_noise_band`).
    role: The candidate role, "custom" or "optimized".

  Returns:
    The config's speedup. Without paired samples only `paired_samples` is set.
  """
  ref = sample_times(result, input_utils.REFERENCE_ROLE)
  code = sample_times(result, role)
  logs = _paired_log_ratios(ref, code)
  out = xloop_item_pb2.ExecutionReport.ConfigSpeedup(paired_samples=len(logs))
  if not logs:
    return out
  median = math.exp(statistics.median(logs))
  judgement = _judge(
      median,
      max(compute_speedup_epsilon(ref, code), chip_band),
      _interval_from_logs(logs, SPEEDUP_INTERVAL_CONFIDENCE),
      len(logs),
  )
  out.median_speedup_over_reference = median
  out.speedup_noise_band = judgement.noise_band
  out.verdict = judgement.verdict
  if judgement.note:
    out.verdict_note = judgement.note
  if judgement.interval is not None:
    out.speedup_lower_bound, out.speedup_upper_bound = judgement.interval
  return out


def _fill_config_speedups(
    report: xloop_item_pb2.ExecutionReport,
    item: xloop_item_pb2.XLoopItem,
    chip_noise_bands: Mapping[str, float] | None,
    scored: collections.abc.Collection[str] | None,
    max_sqnr_drop_db: float | None,
    role: str = "custom",
) -> None:
  """Sets the per-config speedups of a candidate role from every config.

  For the custom role this sets `report.config_speedups`, and for the
  optimized role `report.optimized_config_speedups`. A config gets an entry
  when the role and the reference ran in the item. A config that fails its
  own gate (`_config_gate`), whose outputs of the role do not match, in which
  the two roles did not both run or, for the custom role, which fails the
  relative SQNR gate, is `VERDICT_INVALID` with no speed fields. When the
  role's verdict over the item (`report.verdict` for the custom role,
  `report.optimized_speedup.verdict` for the optimized role) is
  `VERDICT_INVALID`, every config is too.

  Args:
    report: The item's report, with the role's verdict over the item set.
    item: The item, with every config, including the report-only ones.
    chip_noise_bands: See `aggregate_report`.
    scored: See `aggregate_report`.
    max_sqnr_drop_db: See `aggregate_report`. The gate applies to the custom
      role only.
    role: The candidate role, "custom" or "optimized".
  """
  if not (
      _ran_anywhere(item, role)
      and _ran_anywhere(item, input_utils.REFERENCE_ROLE)
  ):
    return
  if role == "custom":
    entries = report.config_speedups
    item_verdict, item_note = report.verdict, report.verdict_note
  else:
    entries = report.optimized_config_speedups
    item_verdict = report.optimized_speedup.verdict
    item_note = report.optimized_speedup.verdict_note
    # The relative SQNR gate compares the custom role only.
    max_sqnr_drop_db = None
  chip_band = chip_noise_band(item_chip_family(item), chip_noise_bands)
  item_invalid = item_verdict == VERDICT_INVALID
  for name in sorted(item.execution_results):
    result = item.execution_results[name]
    reasons = []
    if item_invalid:
      reasons.append(f"The item is invalid: {item_note}")
    else:
      reasons.extend(_config_gate(name, result))
      if not {role, input_utils.REFERENCE_ROLE} <= _roles_that_ran(result):
        reasons.append(f"the {role} role and the reference did not both run")
      elif _config_outputs_mismatch(result, role):
        reasons.append(f"the {role} outputs do not match the reference")
      if max_sqnr_drop_db is not None:
        detail = sqnr_drop_failure(result, max_sqnr_drop_db)
        if detail:
          reasons.append(f"{GATE_SQNR_DROP_VS_REFERENCE}: {detail}")
    if reasons:
      entry = xloop_item_pb2.ExecutionReport.ConfigSpeedup(
          verdict=VERDICT_INVALID,
          verdict_note=(
              reasons[0]
              if item_invalid
              else "No speedup: " + "; ".join(reasons) + "."
          ),
      )
    else:
      entry = config_speedup(result, chip_band, role)
    entry.scored = scored is None or name in scored
    entries[name].CopyFrom(entry)


def aggregate_report(
    item: xloop_item_pb2.XLoopItem,
    chip_noise_bands: Mapping[str, float] | None = None,
    scored: collections.abc.Collection[str] | None = None,
    max_sqnr_drop_db: float | None = None,
) -> xloop_item_pb2.ExecutionReport:
  """Reduces an item's per-config results to a single report.

  Args:
    item: Item whose `execution_results` are populated.
    chip_noise_bands: The smallest noise band of each chip family, in place of
      `DEFAULT_CHIP_NOISE_BANDS` for the families it lists. None uses only
      `DEFAULT_CHIP_NOISE_BANDS`.
    scored: The names of the configs that the report covers, e.g. without the
      configs that a request marks `ROLE_REPORT_ONLY`. Their results stay in
      `item.execution_results`, but they do not change the status, the speedups
      or the verdict. None covers every config.
    max_sqnr_drop_db: The policy's relative SQNR gate
      (`ScoringPolicy.Gates.max_sqnr_drop_db_vs_reference`), or None. A
      candidate whose SQNR against the oracle drops more than this below the
      reference's in a scored config (`sqnr_drop_failure`) does not match the
      reference: `custom_outputs_match_reference` is False and the verdict is
        `VERDICT_INVALID`, as for any other wrong output. None applies no
        relative SQNR gate.

  Returns:
    The aggregate report. With no configs, `execution_status` is
    `UNKNOWN_STATUS` and nothing else is set but `config_speedups`. Otherwise
    `execution_status` is
    the most severe status of any config, so a `BUSY` config cannot hide an
    error in another one. The `gmean_*` speedups are geometric means over the
    configs of each config's median paired ratio, so every config has the
    same weight. `median_speedup_over_reference` is the median of the paired
    ratios pooled over the configs with the same weight for each config (see
    `_equal_weight_log_ratios`), the estimate that `speedup_lower_bound` and
    `speedup_upper_bound` bracket. No speedup is reported, and `verdict` is
    `VERDICT_INVALID`, when a config failed, has invalid timing or no usable
    time, or the custom outputs do not match the reference (or the optimized
    outputs, when no custom role ran); `verdict_note` says why. A candidate
    whose outputs were not checked leaves its `*_outputs_match_reference`
    unset and does not stop a speedup. The `*_trace_matched_execution_times`
    maps hold the mean over all samples of each matcher's positive time, in
    microseconds. `config_speedups` judges each config, report-only configs
    included, by the same rules (see `_fill_config_speedups`). It is set on
    every path, also when no config is scored. `optimized_speedup` and
    `optimized_config_speedups` judge the optimized role against the
    reference in the same way (see `_optimized_speedup`).
  """
  report = _item_report(item, chip_noise_bands, scored, max_sqnr_drop_db)
  for role in ("custom", "optimized"):
    _fill_config_speedups(
        report, item, chip_noise_bands, scored, max_sqnr_drop_db, role
    )
  return report


def _item_report(
    item: xloop_item_pb2.XLoopItem,
    chip_noise_bands: Mapping[str, float] | None,
    scored: collections.abc.Collection[str] | None,
    max_sqnr_drop_db: float | None,
) -> xloop_item_pb2.ExecutionReport:
  """Implements `aggregate_report`, without the per-config speedups.

  Args:
    item: See `aggregate_report`.
    chip_noise_bands: See `aggregate_report`.
    scored: See `aggregate_report`.
    max_sqnr_drop_db: See `aggregate_report`.

  Returns:
    The item's report, with `config_speedups` and `optimized_config_speedups`
    empty.
  """
  if scored is not None and not set(item.execution_results) <= set(scored):
    covered = xloop_item_pb2.XLoopItem()
    covered.CopyFrom(item)
    for name in item.execution_results:
      if name not in scored:
        del covered.execution_results[name]
    item = covered
  report = xloop_item_pb2.ExecutionReport()
  if not item.execution_results:
    report.execution_status = xloop_item_pb2.CodeStatus.UNKNOWN_STATUS
    return report
  status = xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  for result in item.execution_results.values():
    if _severity(result.execution_status) > _severity(status):
      status = result.execution_status
  report.execution_status = status

  _fill_output_quality(item, report)
  correct = {
      role: role_correctness(item, role) for role in ("custom", "optimized")
  }
  for role, matched in correct.items():
    if matched is not None:
      setattr(report, f"{role}_outputs_match_reference", matched)
  # A failed relative SQNR gate is a wrong candidate output.
  drop_failures = _sqnr_drop_failures(item, max_sqnr_drop_db)
  if drop_failures:
    report.custom_outputs_match_reference = False
  for role in input_utils.ROLES:
    _fill_mean_trace_matched_times(item, role, report)

  gate = _speedup_gate(item)
  incorrect = {
      role
      for role, matched in correct.items()
      if matched is not None and not matched
  }
  optimized = _optimized_speedup(
      item, gate, "optimized" in incorrect, chip_noise_bands
  )
  if optimized is not None:
    report.optimized_speedup.CopyFrom(optimized)
  samples_mismatch = "custom" in incorrect
  if drop_failures:
    incorrect.add("custom")
  # Speedup is reference/candidate: greater than one means the candidate is
  # faster. A role whose outputs are wrong gets no speedup at all.
  for numerator, denominator, field in (
      ("reference", "custom", "gmean_speedup_over_reference"),
      ("optimized", "custom", "gmean_speedup_over_optimized"),
      ("reference", "optimized", "gmean_speedup_optimized_over_reference"),
  ):
    if gate or {numerator, denominator} & incorrect:
      continue
    value = geomean_of_config_medians(
        _paired_times(item, numerator, denominator)
    )
    if value is not None:
      setattr(report, field, value)

  if samples_mismatch:
    gate.append("the custom outputs do not match the reference")
  gate.extend(drop_failures)
  if "optimized" in incorrect and not _ran_anywhere(item, "custom"):
    gate.append("the optimized outputs do not match the reference")
  if gate:
    report.verdict = VERDICT_INVALID
    report.verdict_note = "No speedup: " + "; ".join(gate) + "."
    return report

  pooled = _pooled_speedup(item, "custom", chip_noise_bands)
  if not pooled.paired_samples:
    return report
  report.median_speedup_over_reference = pooled.median_speedup_over_reference
  report.speedup_noise_band = pooled.speedup_noise_band
  report.verdict = pooled.verdict
  if pooled.verdict_note:
    report.verdict_note = pooled.verdict_note
  if pooled.HasField("speedup_lower_bound"):
    report.speedup_lower_bound = pooled.speedup_lower_bound
    report.speedup_upper_bound = pooled.speedup_upper_bound
  return report


def _optimized_speedup(
    item: xloop_item_pb2.XLoopItem,
    base_gate: _Sequence[str],
    optimized_incorrect: bool,
    chip_noise_bands: Mapping[str, float] | None,
) -> xloop_item_pb2.ExecutionReport.ConfigSpeedup | None:
  """Judges the optimized role against the reference over the item.

  The rules are those of the custom role's verdict: no speedup when a config
  fails its gate (`_speedup_gate`) or the optimized outputs do not match the
  reference, else the statistics of `_pooled_speedup`.

  Args:
    item: The item, with the scored configs only.
    base_gate: The reasons of `_speedup_gate(item)`.
    optimized_incorrect: Whether the optimized outputs do not match.
    chip_noise_bands: See `aggregate_report`.

  Returns:
    The speedup, or None when the optimized role or the reference did not
    run in any config.
  """
  if not (
      _ran_anywhere(item, "optimized")
      and _ran_anywhere(item, input_utils.REFERENCE_ROLE)
  ):
    return None
  gate = list(base_gate)
  if optimized_incorrect:
    gate.append("the optimized outputs do not match the reference")
  if gate:
    return xloop_item_pb2.ExecutionReport.ConfigSpeedup(
        verdict=VERDICT_INVALID,
        verdict_note="No speedup: " + "; ".join(gate) + ".",
    )
  return _pooled_speedup(item, "optimized", chip_noise_bands)


def _pooled_speedup(
    item: xloop_item_pb2.XLoopItem,
    role: str,
    chip_noise_bands: Mapping[str, float] | None,
) -> xloop_item_pb2.ExecutionReport.ConfigSpeedup:
  """Judges a candidate role against the reference on the pooled samples.

  The median is that of the paired ratios pooled over the configs with the
  same weight for each config (`_equal_weight_log_ratios`). The band comes
  from the spread of the paired ratios within each config, so it measures
  noise and not the difference in size between configs. It is never below
  the band of the chip that the item ran on.

  Args:
    item: The item, with the configs to pool.
    role: The candidate role, "custom" or "optimized".
    chip_noise_bands: See `aggregate_report`.

  Returns:
    The speedup. `paired_samples` is the number of pooled ratios. Without
    paired samples only `paired_samples` is set.
  """
  paired = _paired_times(item, input_utils.REFERENCE_ROLE, role)
  logs = _equal_weight_log_ratios(paired)
  out = xloop_item_pb2.ExecutionReport.ConfigSpeedup(paired_samples=len(logs))
  if not logs:
    return out
  median = math.exp(statistics.median(logs))
  judgement = _judge(
      median,
      max(
          pooled_speedup_epsilon(paired),
          chip_noise_band(item_chip_family(item), chip_noise_bands),
      ),
      _interval_from_logs(logs, SPEEDUP_INTERVAL_CONFIDENCE),
      len(logs),
  )
  out.median_speedup_over_reference = median
  out.speedup_noise_band = judgement.noise_band
  out.verdict = judgement.verdict
  if judgement.note:
    out.verdict_note = judgement.note
  if judgement.interval is not None:
    out.speedup_lower_bound, out.speedup_upper_bound = judgement.interval
  return out


def _fill_mean_trace_matched_times(
    item: xloop_item_pb2.XLoopItem,
    role: str,
    report: xloop_item_pb2.ExecutionReport,
) -> None:
  """Sets the report's mean trace-matched time of each matcher for `role`.

  Only positive finite times count, as in the other schema's tools: a zero
  means the matcher found nothing in that sample.

  Args:
    item: Item whose `execution_results` are populated.
    role: Role to read.
    report: Report to fill.
  """
  times: dict[str, list[float]] = {}
  for result in item.execution_results.values():
    for sample in result.sample_execution_results:
      matched = getattr(sample, f"{role}_trace_matched_execution_times")
      for matcher, value in matched.items():
        if _usable(value):
          times.setdefault(matcher, []).append(value)
  out = getattr(report, f"{role}_trace_matched_execution_times")
  for matcher, values in times.items():
    out[matcher] = statistics.fmean(values)


def _fmt_time(us: float | None) -> str:
  """Formats a time in microseconds with a readable unit."""
  if us is None or not math.isfinite(us) or us <= 0:
    return "-"
  if us < 1e3:
    return f"{us:.1f}us"
  if us < 1e6:
    return f"{us / 1e3:.2f}ms"
  return f"{us / 1e6:.3f}s"


def _fmt_speedup(val: float | None) -> str:
  if val is None or not math.isfinite(val) or val <= 0:
    return "-"
  return f"{val:.2f}x"


def classify_speedup(speedup: float, epsilon: float) -> _Verdict:
  """Labels a speedup as faster, slower, or within noise.

  The band is symmetric in the log of the speedup: faster is above
  `1 + epsilon`, and slower is below `1 / (1 + epsilon)`.

  Args:
    speedup: Reference time divided by candidate time.
    epsilon: Relative threshold from `compute_speedup_epsilon`.

  Returns:
    `VERDICT_FASTER`, `VERDICT_SLOWER` or `VERDICT_NO_CHANGE`.
  """
  if not math.isfinite(speedup) or speedup <= 0:
    return VERDICT_NO_CHANGE
  if speedup > 1.0 + epsilon:
    return VERDICT_FASTER
  if speedup < 1.0 / (1.0 + epsilon):
    return VERDICT_SLOWER
  return VERDICT_NO_CHANGE


@dataclasses.dataclass(frozen=True)
class SpeedupJudgement:
  """A verdict on a speedup and the evidence it rests on.

  Attributes:
    verdict: `VERDICT_FASTER`, `VERDICT_SLOWER` or `VERDICT_NO_CHANGE`.
    noise_band: Relative band from `compute_speedup_epsilon`.
    interval: `(low, high)` from `speedup_interval`, or None if there are too
      few pairs for one.
    note: Why a speedup outside the noise band is still `VERDICT_NO_CHANGE`.
      Empty otherwise.
  """

  verdict: _Verdict
  noise_band: float
  interval: tuple[float, float] | None
  note: str = ""


def _min_pairs(confidence: float) -> int:
  """Returns the fewest pairs that give a sign-test interval at `confidence`.

  Args:
    confidence: Required two-sided coverage, strictly between 0 and 1.

  Raises:
    ValueError: If `confidence` is not strictly between 0 and 1.
  """
  n = 1
  while not _sign_test_rank(n, confidence):
    n += 1
  return n


def _judge(
    speedup: float,
    epsilon: float,
    interval: tuple[float, float] | None,
    pairs: int,
) -> SpeedupJudgement:
  """Judges a point estimate against a noise band and a paired interval.

  Args:
    speedup: The point estimate, reference time over candidate time.
    epsilon: The noise band.
    interval: The paired interval, or None if there are too few pairs.
    pairs: Number of usable pairs, for the note.

  Returns:
    The judgement. `VERDICT_FASTER` needs the whole interval above
    `1 + epsilon`, and `VERDICT_SLOWER` needs it below `1 / (1 + epsilon)`.
    Excluding 1.0 alone is not enough.
  """
  outside_band = classify_speedup(speedup, epsilon) != VERDICT_NO_CHANGE
  coverage = f"{SPEEDUP_INTERVAL_CONFIDENCE:.0%}"
  if interval is None:
    if not outside_band:
      return SpeedupJudgement(VERDICT_NO_CHANGE, epsilon, interval)
    note = (
        f"{pairs} paired samples are too few for a {coverage} interval on the"
        f" speedup. Run at least {_min_pairs(SPEEDUP_INTERVAL_CONFIDENCE)}"
        " samples."
    )
    return SpeedupJudgement(VERDICT_NO_CHANGE, epsilon, interval, note)

  low, high = interval
  if low > 1.0 + epsilon:
    return SpeedupJudgement(VERDICT_FASTER, epsilon, interval)
  if high < 1.0 / (1.0 + epsilon):
    return SpeedupJudgement(VERDICT_SLOWER, epsilon, interval)
  if not outside_band:
    return SpeedupJudgement(VERDICT_NO_CHANGE, epsilon, interval)
  if low <= 1.0 <= high:
    note = (
        f"The {coverage} interval on the paired speedup, {low:.3f} to"
        f" {high:.3f}, includes 1.0."
    )
  else:
    note = (
        f"The {coverage} interval on the paired speedup, {low:.3f} to"
        f" {high:.3f}, is not clear of the {epsilon:.1%} noise band."
    )
  return SpeedupJudgement(VERDICT_NO_CHANGE, epsilon, interval, note)


def judge_speedup(
    ref_times: _Sequence[float],
    code_times: _Sequence[float],
    speedup: float,
    *,
    chip_band: float = 0.0,
) -> SpeedupJudgement:
  """Judges a speedup against the noise band and the paired interval.

  `VERDICT_FASTER` needs the whole paired interval from `speedup_interval`
  above `1 + band`, and `VERDICT_SLOWER` needs it below `1 / (1 + band)`,
  where the band is the larger of `compute_speedup_epsilon` and `chip_band`,
  as in `aggregate_report`. Otherwise the verdict
  is `VERDICT_NO_CHANGE`. When the speedup is outside the band but the
  interval does not support it, the note says why. With too few pairs for an
  interval the verdict is `VERDICT_NO_CHANGE`.

  Args:
    ref_times: Per-sample reference execution times.
    code_times: Per-sample candidate execution times, paired by index.
    speedup: Median of the paired reference-over-candidate ratios, the point
      estimate that the interval brackets.
    chip_band: The noise band of the chip (`chip_noise_band`). The default, 0.0,
      applies no chip floor.

  Returns:
    The judgement.
  """
  return _judge(
      speedup,
      max(compute_speedup_epsilon(ref_times, code_times), chip_band),
      speedup_interval(ref_times, code_times),
      len(_paired_log_ratios(ref_times, code_times)),
  )


def _match_str(matched: bool | None) -> str:
  """Renders a correctness result: `-` when it is not applicable."""
  if matched is None:
    return "-"
  return "pass" if matched else "FAIL"


def _correct_cell(
    item: xloop_item_pb2.XLoopItem,
    report: xloop_item_pb2.ExecutionReport,
    role: str,
) -> str:
  """Renders whether a candidate's outputs match the reference.

  Args:
    item: The item.
    report: The item's report.
    role: A candidate role, "custom" or "optimized".

  Returns:
    `pass`, `FAIL`, `SKIPPED` when the outputs were not checked, or `-` when
    the role did not run next to the reference.
  """
  correct, skipped = _correctness(item, role)
  if skipped:
    return _SKIPPED
  field = f"{role}_outputs_match_reference"
  if report.HasField(field):
    recorded = getattr(report, field)
    # The recorded report is the source of truth when it disagrees, and the
    # only one when the item holds no per-config results.
    if correct is None or (correct and not recorded):
      correct = recorded
  return _match_str(correct)


def _overage(ulp_report: xloop_item_pb2.UlpReport) -> float | None:
  """Returns how many times its ULP contract a report's `max_ulp` is.

  Args:
    ulp_report: A ULP report with `max_ulp` set.

  Returns:
    `max_ulp / contract_ulp` when `max_ulp` is over the contract, infinity
    when the contract is 0 ULP (a bit-exact dtype), or None when `max_ulp` is
    within the contract or the contract is not recorded.
  """
  if not ulp_report.HasField("contract_ulp"):
    return None
  if ulp_report.max_ulp <= ulp_report.contract_ulp:
    return None
  if not ulp_report.contract_ulp:
    return math.inf
  return ulp_report.max_ulp / ulp_report.contract_ulp


def _fmt_overage(overage: float) -> str:
  """Formats an overage, e.g. "1.1x contract" or "32x contract".

  Below 10x it keeps one decimal, rounded up, so a value just over its
  contract never reads as "1.0x".

  Args:
    overage: An `_overage`, more than 1.

  Returns:
    The note, or "bit-exact contract" for an infinite overage.
  """
  if math.isinf(overage):
    return "bit-exact contract"
  if overage >= 10:
    return f"{overage:.0f}x contract"
  return f"{math.ceil(overage * 10) / 10:.1f}x contract"


def _ulp_reports(
    item: xloop_item_pb2.XLoopItem, role: str
) -> list[xloop_item_pb2.UlpReport]:
  """Returns the ULP report of `role` in each config that has one."""
  reports = []
  for result in item.execution_results.values():
    recorded = role_result(result, role)
    if recorded is not None and recorded.HasField("outputs_ulp"):
      reports.append(recorded.outputs_ulp)
  return reports


def _ulp_cell(item: xloop_item_pb2.XLoopItem, role: str) -> str:
  """Renders the ULP distance of a role's outputs, for the summary.

  Args:
    item: Item whose `execution_results` are populated.
    role: Role to render.

  Returns:
    The largest distance over the configs, for example `1`. When a config is
    over its contract, the distance of the config furthest over it instead,
    with how far, for example `64 (32x contract)`, even when another config
    has a larger distance within its contract. `over contract` when a leaf
    other than the one with `max_ulp` is over its contract, the count of NaN
    or infinite elements that differ, and `partial` when some output leaves
    or configs were not measured, are added in the same way. `-` when nothing
    was measured.
  """
  reports = _ulp_reports(item, role)
  measured = [report for report in reports if report.HasField("max_ulp")]
  if not measured:
    return "-"
  worst = None
  for report in measured:
    overage = _overage(report)
    if overage is not None and (
        worst is None or (overage, report.max_ulp) > worst
    ):
      worst = (overage, report.max_ulp)
  notes = []
  if worst is not None:
    max_ulp = worst[1]
    notes.append(_fmt_overage(worst[0]))
  else:
    max_ulp = max(report.max_ulp for report in measured)
    if any(
        report.HasField("within_contract") and not report.within_contract
        for report in measured
    ):
      notes.append("over contract")
  non_finite = sum(report.non_finite_mismatch_count for report in measured)
  if non_finite:
    notes.append(f"{non_finite} non-finite")
  if len(measured) < len(reports) or any(
      report.status == xloop_item_pb2.UlpReport.STATUS_PARTIAL
      for report in reports
  ):
    notes.append("partial")
  return f"{max_ulp} ({', '.join(notes)})" if notes else str(max_ulp)


def _sqnr_reports(
    item: xloop_item_pb2.XLoopItem, role: str
) -> list[xloop_item_pb2.SqnrReport]:
  """Returns the SQNR reports of a role, one per config that has one."""
  reports = []
  for result in item.execution_results.values():
    recorded = role_result(result, role)
    if recorded is not None and recorded.HasField("outputs_sqnr"):
      reports.append(recorded.outputs_sqnr)
  return reports


def _sqnr_cell(item: xloop_item_pb2.XLoopItem, role: str) -> str:
  """Renders the SQNR report of a role's outputs, for the summary.

  Args:
    item: Item whose `execution_results` are populated.
    role: Role to render.

  Returns:
    The lowest finite SQNR over the configs, for example `61.2 dB`, or the
    worst status when no leaf has one, for example `exact`. `fail` is added
    when a report failed, `fail, enforced` when an enforced one did, and
    `partial` when a report-only run skipped leaves for its byte budget. `-`
    when there is no report.
  """
  reports = _sqnr_reports(item, role)
  if not reports:
    return "-"
  values = [report.sqnr_db for report in reports if report.HasField("sqnr_db")]
  if values:
    text = f"{min(values):.1f} dB"
  else:
    statuses = []
    for result in item.execution_results.values():
      recorded = role_result(result, role)
      if recorded is not None and recorded.HasField("outputs_sqnr"):
        statuses.append(recorded.outputs_sqnr_status)
    # An unknown or unset status sorts after every known one, so it never
    # hides a worse known status such as `error`.
    worst = min(statuses, key=sqnr_status_rank)
    text = sqnr_status_label(worst).replace("_", " ") or "unmeasured"
  notes = []
  failed = [report for report in reports if not report.passed]
  if failed:
    notes.append(
        "fail, enforced" if any(r.enforced for r in failed) else "fail"
    )
  if any(report.leaves_skipped for report in reports):
    notes.append("partial")
  return f"{text} ({'; '.join(notes)})" if notes else text


def _row(cells: _Sequence[str], widths: _Sequence[int]) -> str:
  return "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()


def _report_field(
    report: (
        xloop_item_pb2.ExecutionReport
        | xloop_item_pb2.ExecutionReport.ConfigSpeedup
    ),
    field: str,
) -> float | None:
  """Returns a field of a report message, or None when it is not set."""
  return getattr(report, field) if report.HasField(field) else None


def format_summary(items: _Sequence[xloop_item_pb2.XLoopItem]) -> str:
  """Renders a one-line-per-item summary table.

  Args:
    items: Items whose `execution_report` is populated.

  Returns:
    A plain-text table. Empty string if there is nothing to report. When any
    item has optimized code, `opt correct`, `opt verdict` and `custom vs opt`
    columns are added. `opt vs ref` is the median of
    `optimized_speedup`, or the geometric mean in a report without it.
    A `max ULP` column, for the custom role, and an `opt max ULP`
    column, for the optimized role, are added when any item has a ULP report
    for that role, and `SQNR` and `opt SQNR` columns when any item has an
    SQNR report for that role.
  """
  if not items:
    return ""

  with_optimized = any(
      item.optimized_code or _ran_anywhere(item, "optimized") for item in items
  )
  with_ulp = any(_ulp_reports(item, "custom") for item in items)
  with_opt_ulp = any(_ulp_reports(item, "optimized") for item in items)
  with_sqnr = any(_sqnr_reports(item, "custom") for item in items)
  with_opt_sqnr = any(_sqnr_reports(item, "optimized") for item in items)
  header = (
      "item",
      "status",
      "correct",
      *(("opt correct",) if with_optimized else ()),
      *(("max ULP",) if with_ulp else ()),
      *(("opt max ULP",) if with_opt_ulp else ()),
      *(("SQNR",) if with_sqnr else ()),
      *(("opt SQNR",) if with_opt_sqnr else ()),
      "custom vs ref",
      "verdict",
      "opt vs ref",
      *(("opt verdict", "custom vs opt") if with_optimized else ()),
  )
  rows: list[tuple[str, ...]] = []
  for item in items:
    report = item.execution_report
    recorded = report.HasField("verdict") or report.HasField(
        "optimized_speedup"
    )
    if not recorded and item.execution_results:
      # Reports written before the verdict was recorded are derived here,
      # from the same gates and statistics as `aggregate_report`. A report
      # with only the optimized speedup (no paired custom samples in the
      # scored configs) is kept, because it was computed with the scored
      # configs and the chip noise bands that this call does not have.
      report = aggregate_report(item)
    invalid = report.verdict == VERDICT_INVALID
    speedup = None
    custom_vs_opt = None
    if not invalid:
      # Reports written before the median was recorded show the geometric
      # mean.
      speedup = _report_field(
          report, "median_speedup_over_reference"
      ) or _report_field(report, "gmean_speedup_over_reference")
      custom_vs_opt = _report_field(report, "gmean_speedup_over_optimized")
    optimized = report.optimized_speedup
    opt_speedup = _report_field(
        report, "gmean_speedup_optimized_over_reference"
    )
    if report.HasField("optimized_speedup"):
      # Reports written before the optimized speedup was recorded show the
      # geometric mean.
      opt_speedup = None
      if optimized.verdict != VERDICT_INVALID:
        opt_speedup = _report_field(optimized, "median_speedup_over_reference")
    optimized_cells: tuple[str, ...] = ()
    if with_optimized:
      optimized_cells = (
          verdict_label(optimized.verdict) or "-",
          _fmt_speedup(custom_vs_opt),
      )

    rows.append((
        item.name or item.id or "(unnamed)",
        xloop_item_pb2.CodeStatus.Name(report.execution_status),
        _correct_cell(item, report, "custom"),
        *(
            (_correct_cell(item, report, "optimized"),)
            if with_optimized
            else ()
        ),
        *((_ulp_cell(item, "custom"),) if with_ulp else ()),
        *((_ulp_cell(item, "optimized"),) if with_opt_ulp else ()),
        *((_sqnr_cell(item, "custom"),) if with_sqnr else ()),
        *((_sqnr_cell(item, "optimized"),) if with_opt_sqnr else ()),
        _fmt_speedup(speedup),
        verdict_label(report.verdict) or "-",
        _fmt_speedup(opt_speedup),
        *optimized_cells,
    ))

  widths = [
      max(len(header[i]), max(len(r[i]) for r in rows))
      for i in range(len(header))
  ]
  lines = [_row(header, widths), _row(["-" * w for w in widths], widths)]
  lines.extend(_row(r, widths) for r in rows)
  return "\n".join(lines)


def format_detail(item: xloop_item_pb2.XLoopItem) -> str:
  """Renders per-config, per-sample detail for one item.

  Args:
    item: Item whose `execution_results` are populated.

  Returns:
    A plain-text report.
  """
  lines: list[str] = [f"item: {item.name or item.id or '(unnamed)'}"]

  for config_name in sorted(item.execution_results):
    result = item.execution_results[config_name]
    lines.append("")
    lines.append(f"  config: {config_name}")
    status = xloop_item_pb2.CodeStatus.Name(result.execution_status)
    lines.append(f"    status: {status}")
    if result.error_message:
      lines.append(f"    error: {result.error_message}")
    for role, recorded in sorted(_role_results(result).items()):
      for note in recorded.timing_notes:
        lines.append(f"    timing note ({role}): {note}")

    roles = [
        r
        for r in input_utils.ROLES
        if any(_usable(t) for t in sample_times(result, r))
    ]
    if not roles:
      continue

    header = ["sample"] + roles
    rows = []
    for index, sample in enumerate(result.sample_execution_results):
      rows.append(
          [str(index)]
          + [_fmt_time(getattr(sample, f"{r}_execution_time")) for r in roles]
      )
    medians = []
    for role in roles:
      times = [t for t in sample_times(result, role) if _usable(t)]
      medians.append(_fmt_time(statistics.median(times)) if times else "-")
    rows.append(["median"] + medians)

    widths = [
        max(len(header[i]), max(len(r[i]) for r in rows))
        for i in range(len(header))
    ]
    lines.append("    " + _row(header, widths))
    for row in rows:
      lines.append("    " + _row(row, widths))
    if config_name in item.execution_report.config_speedups:
      lines.append(
          _config_speedup_line(
              item.execution_report.config_speedups[config_name]
          )
      )
    if config_name in item.execution_report.optimized_config_speedups:
      lines.append(
          _config_speedup_line(
              item.execution_report.optimized_config_speedups[config_name],
              "optimized speedup",
          )
      )

  return "\n".join(lines)


def _config_speedup_line(
    entry: xloop_item_pb2.ExecutionReport.ConfigSpeedup,
    name: str = "speedup",
) -> str:
  """Renders one config's speedup for `format_detail`.

  Args:
    entry: The config's `ExecutionReport.config_speedups` or
      `optimized_config_speedups` entry.
    name: The label of the line, "speedup" for the custom role.

  Returns:
    For example "    speedup: 1.23x [1.15, 1.31] faster (band 8.0%, 20
    pairs)", or "    speedup: invalid: <note>". A report-only config reads
    "speedup (report-only):".
  """
  label = f"{name}:" if entry.scored else f"{name} (report-only):"
  if entry.verdict == VERDICT_INVALID:
    return f"    {label} invalid: {entry.verdict_note}"
  interval = (
      f" [{entry.speedup_lower_bound:.2f}, {entry.speedup_upper_bound:.2f}]"
      if entry.HasField("speedup_lower_bound")
      else ""
  )
  verdict = verdict_label(entry.verdict) or "no verdict"
  return (
      f"    {label} {_fmt_speedup(entry.median_speedup_over_reference)}"
      f"{interval} {verdict} (band {entry.speedup_noise_band:.1%},"
      f" {entry.paired_samples} pairs)"
  )
