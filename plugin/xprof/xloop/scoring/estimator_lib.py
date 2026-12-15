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
"""Speedup estimators over paired per-sample times.

A speedup is a basis time over a candidate time, so a value above 1.0 means
that the candidate is faster. Every estimator here works on the log of the
paired per-sample ratios, which does not depend on the size of the problem.

The median estimate and its distribution-free interval use the engine's own
rules in `summarize_results_lib`, so a score and an engine report of the same
samples agree.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import enum
import math
import statistics

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import summarize_results_lib

_Sequence = collections.abc.Sequence

# Two-sided coverage of every interval here. The engine uses the same value.
CONFIDENCE = summarize_results_lib.SPEEDUP_INTERVAL_CONFIDENCE

# The fewest pairs that give an interval, for both estimators. At 95%, the
# sign-test interval needs 6 pairs, and the t-interval uses the same floor so
# that both estimators report an interval for the same sample counts.
MIN_INTERVAL_PAIRS = 6


class Estimator(enum.Enum):
  """How one set of paired ratios becomes one speedup."""

  MEDIAN = "median"
  GEOMEAN = "geomean"


@dataclasses.dataclass(frozen=True)
class Estimate:
  """A speedup and the interval around it.

  Attributes:
    speedup: The point estimate, basis time over candidate time.
    ci_low: The lower bound of the interval, or None with too few pairs.
    ci_high: The upper bound of the interval, or None with too few pairs.
    pairs: The number of usable pairs that the estimate rests on.
  """

  speedup: float
  ci_low: float | None
  ci_high: float | None
  pairs: int


def usable_pairs(
    numerators: _Sequence[float], denominators: _Sequence[float]
) -> tuple[list[float], list[float]]:
  """Keeps the pairs whose two times are positive and finite.

  This is the engine's rule for a usable pair. A NaN, an infinite, a zero or a
  negative time drops its pair.

  Args:
    numerators: Basis times, paired by index with `denominators`.
    denominators: Candidate times.

  Returns:
    The usable basis times and candidate times, still paired by index.
  """
  kept_numerators = []
  kept_denominators = []
  for numerator, denominator in zip(numerators, denominators):
    if _usable(numerator) and _usable(denominator):
      kept_numerators.append(numerator)
      kept_denominators.append(denominator)
  return kept_numerators, kept_denominators


def _usable(time_us: float) -> bool:
  return math.isfinite(time_us) and time_us > 0


def estimate(
    numerators: _Sequence[float],
    denominators: _Sequence[float],
    estimator: Estimator,
) -> Estimate | None:
  """Estimates the speedup of one set of paired times.

  The median is the median paired ratio, with the engine's sign-test interval
  (`summarize_results_lib.speedup_interval`). The geometric mean is the
  exponential of the mean log ratio, with a Student t-interval on that mean.

  Args:
    numerators: Basis times, paired by index with `denominators`.
    denominators: Candidate times.
    estimator: The estimator to use.

  Returns:
    The estimate, or None when no pair is usable. The interval is None with
    fewer than `MIN_INTERVAL_PAIRS` usable pairs.
  """
  numerators, denominators = usable_pairs(numerators, denominators)
  logs = [math.log(n / d) for n, d in zip(numerators, denominators)]
  if not logs:
    return None
  if estimator is Estimator.MEDIAN:
    speedup = math.exp(statistics.median(logs))
    interval = None
    if len(logs) >= MIN_INTERVAL_PAIRS:
      interval = summarize_results_lib.speedup_interval(
          numerators, denominators, CONFIDENCE
      )
  else:
    speedup = math.exp(statistics.fmean(logs))
    interval = _t_interval(logs)
  if interval is None:
    return Estimate(speedup, None, None, len(logs))
  low, high = interval
  return Estimate(speedup, low, high, len(logs))


def _t_interval(logs: _Sequence[float]) -> tuple[float, float] | None:
  """Returns the Student t-interval on the mean of `logs`, as speedups."""
  n = len(logs)
  if n < MIN_INTERVAL_PAIRS:
    return None
  mean = statistics.fmean(logs)
  half_width = t_quantile(0.5 + CONFIDENCE / 2.0, n - 1) * (
      statistics.stdev(logs) / math.sqrt(n)
  )
  return math.exp(mean - half_width), math.exp(mean + half_width)


def t_quantile(probability: float, degrees_of_freedom: int) -> float:
  """Approximates a quantile of the Student t-distribution.

  Uses the Cornish-Fisher expansion in Abramowitz and Stegun, formula
  26.7.5, to the fourth term. For 5 or more degrees of freedom and the
  quantiles of a 95% interval, the error is below 0.001. The value depends
  only on the arguments, so every platform gets the same interval.

  Args:
    probability: The cumulative probability, strictly between 0 and 1.
    degrees_of_freedom: At least 1.

  Returns:
    The quantile.

  Raises:
    ValueError: If an argument is out of range.
  """
  if not 0.0 < probability < 1.0:
    raise ValueError(f"probability must be in (0, 1), got {probability!r}")
  if degrees_of_freedom < 1:
    raise ValueError(
        f"degrees_of_freedom must be at least 1, got {degrees_of_freedom!r}"
    )
  z = statistics.NormalDist().inv_cdf(probability)
  nu = float(degrees_of_freedom)
  g1 = (z**3 + z) / 4.0
  g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
  g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
  g4 = (
      79.0 * z**9 + 776.0 * z**7 + 1482.0 * z**5 - 1920.0 * z**3 - 945.0 * z
  ) / 92160.0
  return z + g1 / nu + g2 / nu**2 + g3 / nu**3 + g4 / nu**4


def geomean_of_estimates(estimates: _Sequence[Estimate]) -> Estimate | None:
  """Combines per-config estimates with the same weight for each config.

  The speedup is the geometric mean of the per-config speedups. The interval
  is the geometric mean of the per-config bounds. Each per-config interval
  holds its own point estimate, so the combined interval holds the combined
  point estimate.

  Args:
    estimates: One estimate per config.

  Returns:
    The combined estimate, or None when `estimates` is empty. Its interval is
    None when some config has no interval.
  """
  if not estimates:
    return None
  speedup = _geomean([e.speedup for e in estimates])
  pairs = sum(e.pairs for e in estimates)
  lows = [e.ci_low for e in estimates if e.ci_low is not None]
  highs = [e.ci_high for e in estimates if e.ci_high is not None]
  if len(lows) != len(estimates) or len(highs) != len(estimates):
    return Estimate(speedup, None, None, pairs)
  return Estimate(speedup, _geomean(lows), _geomean(highs), pairs)


def pooled_estimate(
    paired_times: _Sequence[tuple[_Sequence[float], _Sequence[float]]],
    estimator: Estimator,
) -> Estimate | None:
  """Estimates one speedup from the usable pairs of several configs pooled.

  Every usable pair counts once, so a config with more usable pairs weighs
  more. This is not the engine's equal-weight pooling, which keeps the same
  number of pairs from each config.

  Args:
    paired_times: Per config, `(basis times, candidate times)`, paired by index
      within the config.
    estimator: The estimator to use on the pooled pairs.

  Returns:
    The estimate, or None when no pair is usable.
  """
  numerators: list[float] = []
  denominators: list[float] = []
  for config_numerators, config_denominators in paired_times:
    kept_numerators, kept_denominators = usable_pairs(
        config_numerators, config_denominators
    )
    numerators.extend(kept_numerators)
    denominators.extend(kept_denominators)
  return estimate(numerators, denominators, estimator)


def noise_band(
    paired_times: _Sequence[tuple[_Sequence[float], _Sequence[float]]],
) -> float:
  """Returns the engine's noise band for the paired times of several configs.

  See `summarize_results_lib.pooled_speedup_epsilon`. The band is clamped to
  `[MIN_SPEEDUP_EPSILON, MAX_SPEEDUP_EPSILON]`.

  Args:
    paired_times: Per config, `(basis times, candidate times)`.
  """
  return summarize_results_lib.pooled_speedup_epsilon(paired_times)


def verdict(
    ci_low: float | None, ci_high: float | None, band: float
) -> xloop_item_pb2.ExecutionReport.Verdict:
  """Judges an interval against a noise band with the engine's rule.

  Args:
    ci_low: The lower bound, or None without an interval.
    ci_high: The upper bound, or None without an interval.
    band: The relative noise band.

  Returns:
    `VERDICT_FASTER` when the whole interval is above `1 + band`,
    `VERDICT_SLOWER` when it is below `1 / (1 + band)`, and
    `VERDICT_NO_CHANGE` otherwise or without an interval.
  """
  if ci_low is None or ci_high is None:
    return summarize_results_lib.VERDICT_NO_CHANGE
  if (
      summarize_results_lib.classify_speedup(ci_low, band)
      == summarize_results_lib.VERDICT_FASTER
  ):
    return summarize_results_lib.VERDICT_FASTER
  if (
      summarize_results_lib.classify_speedup(ci_high, band)
      == summarize_results_lib.VERDICT_SLOWER
  ):
    return summarize_results_lib.VERDICT_SLOWER
  return summarize_results_lib.VERDICT_NO_CHANGE


def _geomean(values: _Sequence[float]) -> float:
  return math.exp(statistics.fmean(math.log(v) for v in values))
