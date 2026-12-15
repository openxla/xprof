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
"""Unit tests for speedup aggregation, noise thresholds, and table rendering."""

import math
import statistics
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from google.protobuf import json_format
from google.protobuf import text_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import summarize_results_lib


def _result(
    pairs: list[tuple[float, float]], match: bool = True
) -> xloop_item_pb2.ExecutionResult:
  """Builds a result from (reference, custom) time pairs in microseconds."""
  out = xloop_item_pb2.ExecutionResult(
      execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
  )
  for reference, custom in pairs:
    sample = out.sample_execution_results.add()
    sample.reference_execution_time = reference
    sample.custom_execution_time = custom
    sample.custom_outputs_match_reference = match
  return out


_TRACE = summarize_results_lib.TIMING_SOURCE_TRACE
_WALL_CLOCK = summarize_results_lib.TIMING_SOURCE_WALL_CLOCK
_INVALID = summarize_results_lib.TIMING_SOURCE_INVALID


def _sources(result: xloop_item_pb2.ExecutionResult) -> dict[str, int]:
  """Returns the timing source of each role that ran, keyed by role."""
  return {
      role: getattr(result, f"{role}_role_result").timing_source
      for role in ("reference", "custom", "optimized")
      if result.HasField(f"{role}_role_result")
  }


def _relative_half_iqr(values: list[float]) -> float:
  """Returns half the relative interquartile range: (Q3 - Q1) / (2 * Q2)."""
  q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
  return (q3 - q1) / (2.0 * q2)


class SpeedupEpsilonTest(absltest.TestCase):

  def test_too_few_samples_uses_default(self):
    self.assertEqual(
        summarize_results_lib.compute_speedup_epsilon([1.0], [1.0]),
        summarize_results_lib.DEFAULT_SPEEDUP_EPSILON,
    )

  def test_non_positive_times_are_discarded(self):
    # Only one usable pair remains, so this is the default case.
    self.assertEqual(
        summarize_results_lib.compute_speedup_epsilon(
            [1.0, 0.0, -1.0], [1.0, 0.0, 0.0]
        ),
        summarize_results_lib.DEFAULT_SPEEDUP_EPSILON,
    )

  def test_stable_samples_hit_the_floor(self):
    steady = [1.0] * 8
    self.assertEqual(
        summarize_results_lib.compute_speedup_epsilon(steady, steady),
        summarize_results_lib.MIN_SPEEDUP_EPSILON,
    )

  def test_noisy_ratios_widen_epsilon(self):
    steady = [1.0] * 8
    noisy = [1.0, 1.15, 0.87, 1.12, 0.9, 1.1, 0.88, 1.14]
    quiet = summarize_results_lib.compute_speedup_epsilon(steady, steady)
    loud = summarize_results_lib.compute_speedup_epsilon(steady, noisy)
    self.assertGreater(loud, quiet)

  def test_epsilon_is_capped(self):
    wild = [0.001, 1.0, 100.0, 5000.0, 0.02, 900.0, 3.0, 700.0]
    self.assertLessEqual(
        summarize_results_lib.compute_speedup_epsilon(wild, [1.0] * 8),
        summarize_results_lib.MAX_SPEEDUP_EPSILON,
    )

  def test_paired_drift_does_not_widen_the_band(self):
    # Both arms drift the same way sample by sample: the raw times are spread
    # out, but every paired ratio is 1.0.
    drifting = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    self.assertEqual(
        summarize_results_lib.compute_speedup_epsilon(drifting, drifting),
        summarize_results_lib.MIN_SPEEDUP_EPSILON,
    )

  def test_quantiles_do_not_extrapolate_for_small_n(self):
    # Regression: the exclusive method gave Q1 below the data for n=2.
    self.assertAlmostEqual(
        summarize_results_lib._half_iqr([1.0, 100.0]), (75.25 - 25.75) / 2
    )


class PooledSpeedupEpsilonTest(absltest.TestCase):

  def test_configs_100x_apart_do_not_saturate_the_band(self):
    # Regression: the unpaired IQR of times pooled over configs measured the
    # size difference, so the band always hit the 10% cap.
    small = ([1.0, 1.01, 0.99, 1.0] * 2, [0.95, 0.96, 0.94, 0.95] * 2)
    large = ([100.0, 101.0, 99.0, 100.0] * 2, [95.0, 96.0, 94.0, 95.0] * 2)
    band = summarize_results_lib.pooled_speedup_epsilon([small, large])
    self.assertLess(band, 0.03)
    unpaired = _relative_half_iqr(small[0] + large[0]) + _relative_half_iqr(
        small[1] + large[1]
    )
    self.assertGreater(unpaired, summarize_results_lib.MAX_SPEEDUP_EPSILON)

  def test_a_real_difference_between_configs_is_not_noise(self):
    # Config a is 2x faster, config b 1.5x, both perfectly stable.
    a = ([2.0] * 6, [1.0] * 6)
    b = ([1.5] * 6, [1.0] * 6)
    self.assertEqual(
        summarize_results_lib.pooled_speedup_epsilon([a, b]),
        summarize_results_lib.MIN_SPEEDUP_EPSILON,
    )

  def test_no_usable_config_uses_the_default(self):
    self.assertEqual(
        summarize_results_lib.pooled_speedup_epsilon([([1.0], [1.0])]),
        summarize_results_lib.DEFAULT_SPEEDUP_EPSILON,
    )


class SignTestRankTest(absltest.TestCase):

  def test_large_n_does_not_overflow(self):
    # Regression: 2.0**n raised OverflowError for n >= 1024.
    for n in (1023, 1024, 2000, 4096):
      rank = summarize_results_lib._sign_test_rank(n, 0.95)
      # The normal approximation of the sign-test rank.
      expected = (n - 1.96 * n**0.5) / 2
      self.assertBetween(rank, expected - 2, expected + 2, msg=f"n={n}")

  def test_small_n_matches_the_binomial_table(self):
    # 95% two-sided sign-test ranks for n = 6, 10, 20 from the binomial table.
    self.assertEqual(summarize_results_lib._sign_test_rank(5, 0.95), 0)
    self.assertEqual(summarize_results_lib._sign_test_rank(6, 0.95), 1)
    self.assertEqual(summarize_results_lib._sign_test_rank(10, 0.95), 2)
    self.assertEqual(summarize_results_lib._sign_test_rank(20, 0.95), 6)

  def test_an_interval_over_2000_pairs_is_computed(self):
    ref = [1.0 + 0.001 * (i % 7) for i in range(2000)]
    interval = summarize_results_lib.speedup_interval(ref, [1.0] * 2000)
    self.assertIsNotNone(interval)


class ClassifySpeedupTest(absltest.TestCase):

  def test_within_epsilon_is_no_change(self):
    self.assertEqual(
        summarize_results_lib.classify_speedup(1.01, 0.03),
        summarize_results_lib.VERDICT_NO_CHANGE,
    )

  def test_above_epsilon_is_faster(self):
    self.assertEqual(
        summarize_results_lib.classify_speedup(1.5, 0.03),
        summarize_results_lib.VERDICT_FASTER,
    )

  def test_below_epsilon_is_slower(self):
    self.assertEqual(
        summarize_results_lib.classify_speedup(0.5, 0.03),
        summarize_results_lib.VERDICT_SLOWER,
    )

  def test_a_wide_epsilon_absorbs_a_real_looking_win(self):
    # The point of the widening: a 5% win on noisy data is not a win.
    self.assertEqual(
        summarize_results_lib.classify_speedup(1.05, 0.10),
        summarize_results_lib.VERDICT_NO_CHANGE,
    )

  def test_nonsense_speedup_is_no_change(self):
    self.assertEqual(
        summarize_results_lib.classify_speedup(float("nan"), 0.03),
        summarize_results_lib.VERDICT_NO_CHANGE,
    )
    self.assertEqual(
        summarize_results_lib.classify_speedup(0.0, 0.03),
        summarize_results_lib.VERDICT_NO_CHANGE,
    )


# Raw device-0 times (us) from a 2-device run where both arms ran the same
# matmul. The first sample of each arm is slow, so the geometric mean says
# 1.12x, which is outside the capped 10% noise band.
_IDENTICAL_NOISY_REF_US = (
    1120.0,
    530.9,
    428.1,
    418.4,
    435.8,
    420.6,
    415.0,
    414.4,
    432.4,
    390.5,
)
_IDENTICAL_NOISY_CUSTOM_US = (
    813.2,
    415.4,
    404.4,
    388.4,
    354.9,
    387.5,
    450.9,
    429.1,
    388.2,
    328.5,
)

# Raw times (us) from a single-device calibration run: a 1024-cube matmul,
# the same code on both arms.
_CALIBRATION_REF_US = (
    9.1,
    8.9,
    9.0,
    8.9,
    9.0,
    9.0,
    9.1,
    9.0,
    9.0,
    8.9,
    9.0,
    9.0,
    9.1,
    9.0,
    9.1,
    9.0,
    9.0,
    9.1,
    9.0,
    9.1,
)
_CALIBRATION_CUSTOM_US = (
    9.0,
    9.0,
    9.0,
    9.1,
    9.0,
    9.4,
    9.1,
    9.2,
    9.2,
    9.1,
    8.9,
    9.0,
    9.0,
    8.9,
    9.3,
    9.0,
    9.1,
    8.9,
    9.1,
    8.9,
)


# The same kernel on both arms, with 4 custom samples hit by interference that
# is 15 times slower. The geometric mean says 0.58x, but 16 of the 20 pairs are
# within 0.3% of 1.0, and so is their median.
_SKEWED_AA_REF_US = (
    401.0,
    398.0,
    405.0,
    399.0,
    402.0,
    397.0,
    400.0,
    403.0,
    396.0,
    404.0,
    399.0,
    401.0,
    398.0,
    402.0,
    400.0,
    397.0,
    403.0,
    399.0,
    401.0,
    400.0,
)
_SKEWED_AA_CUSTOM_US = (
    400.0,
    397.0,
    404.0,
    398.0,
    401.0,
    396.0,
    399.0,
    402.0,
    395.0,
    6000.0,
    398.0,
    400.0,
    397.0,
    6000.0,
    399.0,
    396.0,
    6000.0,
    398.0,
    6000.0,
    399.0,
)


def _seconds(times_us: tuple[float, ...]) -> list[float]:
  return [t * 1e-6 for t in times_us]


def _geomean_speedup(ref: list[float], custom: list[float]) -> float:
  return statistics.geometric_mean(r / c for r, c in zip(ref, custom))


def _median_speedup(ref: list[float], custom: list[float]) -> float:
  return statistics.median(r / c for r, c in zip(ref, custom))


def _item_from_times(
    ref_us: tuple[float, ...], custom_us: tuple[float, ...]
) -> xloop_item_pb2.XLoopItem:
  item = xloop_item_pb2.XLoopItem(name="k")
  item.execution_results["a"].CopyFrom(_result(list(zip(ref_us, custom_us))))
  return item


class SpeedupIntervalTest(absltest.TestCase):

  def _interval(
      self, ref: list[float], custom: list[float]
  ) -> tuple[float, float]:
    interval = summarize_results_lib.speedup_interval(ref, custom)
    self.assertIsNotNone(interval)
    assert interval is not None  # Narrows the type for the type checker.
    return interval

  def test_too_few_pairs_give_no_interval(self):
    self.assertIsNone(
        summarize_results_lib.speedup_interval([2.0] * 5, [1.0] * 5)
    )

  def test_six_pairs_give_the_extreme_ratios(self):
    ref = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    low, high = self._interval(ref, [1.0] * 6)
    self.assertAlmostEqual(low, 1.0)
    self.assertAlmostEqual(high, 6.0)

  def test_one_slow_sample_moves_the_interval_one_rank(self):
    ref = [1.0] * 10
    custom = [1.0] * 9 + [100.0]
    low, high = self._interval(ref, custom)
    self.assertAlmostEqual(low, 1.0)
    self.assertAlmostEqual(high, 1.0)

  def test_non_positive_pairs_are_skipped(self):
    ref = [2.0] * 6 + [0.0]
    custom = [1.0] * 6 + [1.0]
    low, high = self._interval(ref, custom)
    self.assertAlmostEqual(low, 2.0)
    self.assertAlmostEqual(high, 2.0)

  def test_the_interval_on_identical_noisy_kernels_includes_one(self):
    low, high = self._interval(
        _seconds(_IDENTICAL_NOISY_REF_US), _seconds(_IDENTICAL_NOISY_CUSTOM_US)
    )
    self.assertLess(low, 1.0)
    self.assertGreater(high, 1.0)


class JudgeSpeedupTest(absltest.TestCase):

  def _judge(
      self, ref: list[float], custom: list[float]
  ) -> summarize_results_lib.SpeedupJudgement:
    speedup = _median_speedup(ref, custom)
    return summarize_results_lib.judge_speedup(ref, custom, speedup)

  def test_identical_noisy_kernels_are_no_change(self):
    # Regression: the band alone called this "faster" at 1.12x.
    ref = _seconds(_IDENTICAL_NOISY_REF_US)
    custom = _seconds(_IDENTICAL_NOISY_CUSTOM_US)
    speedup = _geomean_speedup(ref, custom)
    epsilon = summarize_results_lib.compute_speedup_epsilon(ref, custom)
    self.assertEqual(
        summarize_results_lib.classify_speedup(speedup, epsilon),
        summarize_results_lib.VERDICT_FASTER,
    )
    judgement = summarize_results_lib.judge_speedup(ref, custom, speedup)
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertIn("includes 1.0", judgement.note)

  def test_calibration_samples_stay_no_change(self):
    judgement = self._judge(
        _seconds(_CALIBRATION_REF_US), _seconds(_CALIBRATION_CUSTOM_US)
    )
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertAlmostEqual(
        judgement.noise_band, summarize_results_lib.MIN_SPEEDUP_EPSILON
    )
    self.assertEmpty(judgement.note)

  def test_a_clear_win_on_noisy_samples_is_faster(self):
    ref = [2.0, 2.6, 1.9, 2.4, 2.1, 3.0, 2.2, 2.5, 2.0, 2.7]
    custom = [1.0, 1.1, 0.9, 1.2, 1.0, 1.3, 0.95, 1.05, 1.0, 1.4]
    judgement = self._judge(ref, custom)
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertIsNotNone(judgement.interval)
    assert judgement.interval is not None  # Narrows the type.
    self.assertGreater(judgement.interval[0], 1.0)
    self.assertEmpty(judgement.note)

  def test_a_clear_regression_is_slower(self):
    judgement = self._judge([1.0] * 10, [1.5, 1.6, 1.4] * 3 + [1.5])
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_SLOWER)

  def test_few_stable_samples_are_no_change(self):
    # A verdict needs the whole interval clear of the band, and 4 pairs give
    # no interval at 95%.
    judgement = self._judge([2.0] * 4, [1.0] * 4)
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertIsNone(judgement.interval)
    self.assertIn("too few", judgement.note)

  def test_six_stable_samples_are_enough_for_a_verdict(self):
    judgement = self._judge([2.0] * 6, [1.0] * 6)
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertIsNotNone(judgement.interval)

  def test_few_noisy_samples_are_no_change(self):
    judgement = self._judge([2.0, 3.0, 2.5, 4.0], [1.0, 1.4, 1.1, 1.8])
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertIsNone(judgement.interval)
    self.assertIn("too few", judgement.note)

  def test_within_the_band_is_no_change_without_a_note(self):
    judgement = self._judge([1.01] * 8, [1.0] * 8)
    self.assertEqual(judgement.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertEmpty(judgement.note)


class AggregateReportTest(absltest.TestCase):

  def test_speedup_is_reference_over_custom(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0), (2.0, 1.0)]))
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.gmean_speedup_over_reference, 2.0)

  def test_speedups_are_geometric_not_arithmetic(self):
    # 2x and 0.5x must average to 1.0, not to 1.25.
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0), (1.0, 2.0)]))
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.gmean_speedup_over_reference, 1.0)

  def test_configs_are_pooled(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["fast"].CopyFrom(_result([(4.0, 1.0)]))
    item.execution_results["slow"].CopyFrom(_result([(1.0, 4.0)]))
    report = summarize_results_lib.aggregate_report(item)
    # A slow config cannot be hidden behind a fast one.
    self.assertAlmostEqual(report.gmean_speedup_over_reference, 1.0)
    self.assertAlmostEqual(report.median_speedup_over_reference, 1.0)

  def test_report_only_configs_do_not_decide_the_report(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["scored"].CopyFrom(_result([(2.0, 1.0)] * 8))
    item.execution_results["slow"].CopyFrom(_result([(1.0, 4.0)] * 8))
    item.execution_results["failed"].CopyFrom(
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
            error_message="reference block 0: boom",
        )
    )
    alone = xloop_item_pb2.XLoopItem()
    alone.execution_results["scored"].CopyFrom(item.execution_results["scored"])

    report = summarize_results_lib.aggregate_report(item, scored=["scored"])
    # Only `config_speedups` lists the report-only configs.
    self.assertEqual(
        {name: entry.scored for name, entry in report.config_speedups.items()},
        {"scored": True, "slow": False, "failed": False},
    )
    report.ClearField("config_speedups")
    alone_report = summarize_results_lib.aggregate_report(alone)
    alone_report.ClearField("config_speedups")

    self.assertEqual(report, alone_report)
    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertAlmostEqual(report.median_speedup_over_reference, 2.0)

  def test_scoring_every_config_keeps_the_report(self):
    failed = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    cases = {
        "one config": {"a": _result([(2.0, 1.0)] * 8)},
        "pooled": {
            "fast": _result([(4.0, 1.0)] * 8),
            "slow": _result([(1.0, 4.0)] * 8),
        },
        "a failed config": {"a": _result([(2.0, 1.0)] * 8), "b": failed},
        "a mismatch": {
            "a": _result([(2.0, 1.0)] * 8),
            "b": _result([(2.0, 1.0)] * 8, match=False),
        },
    }
    for name, results in cases.items():
      with self.subTest(name):
        item = xloop_item_pb2.XLoopItem()
        for config, result in results.items():
          item.execution_results[config].CopyFrom(result)
        self.assertEqual(
            summarize_results_lib.aggregate_report(item, scored=list(results)),
            summarize_results_lib.aggregate_report(item),
        )

  def test_median_speedup_is_the_median_paired_ratio(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(
        _result([(2.0, 1.0), (3.0, 1.0), (1.0, 4.0)])
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.median_speedup_over_reference, 2.0, places=6)
    # With one config, the geometric mean of the config medians is the median.
    self.assertAlmostEqual(report.gmean_speedup_over_reference, 2.0, places=6)

  def test_gmean_is_over_the_config_medians(self):
    # Config a has 3 samples with median 2x, config b has 1 sample at 8x. Each
    # config has the same weight: sqrt(2 * 8) = 4.
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(
        _result([(2.0, 1.0), (3.0, 1.0), (1.0, 1.0)])
    )
    item.execution_results["b"].CopyFrom(_result([(8.0, 1.0)]))
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.gmean_speedup_over_reference, 4.0, places=5)

  def test_a_few_slow_samples_do_not_move_the_speedup(self):
    # Regression: an A/A run reported 0.989x with a 1.011-1.068 interval,
    # because the verdict used the geometric mean and the interval the median.
    pooled_geomean = _geomean_speedup(
        list(_SKEWED_AA_REF_US), list(_SKEWED_AA_CUSTOM_US)
    )
    self.assertLess(pooled_geomean, 0.9)
    item = _item_from_times(_SKEWED_AA_REF_US, _SKEWED_AA_CUSTOM_US)
    report = summarize_results_lib.aggregate_report(item)
    self.assertGreater(report.gmean_speedup_over_reference, 0.99)
    self.assertGreater(report.median_speedup_over_reference, 1.0)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertEmpty(report.verdict_note)
    summary = summarize_results_lib.format_summary([
        _named(item, report),
    ])
    self.assertIn("1.00x", summary)
    self.assertNotIn("0.58x", summary)

  def test_the_median_speedup_lies_inside_its_interval(self):
    for ref_us, custom_us in (
        (_IDENTICAL_NOISY_REF_US, _IDENTICAL_NOISY_CUSTOM_US),
        (_CALIBRATION_REF_US, _CALIBRATION_CUSTOM_US),
        (_SKEWED_AA_REF_US, _SKEWED_AA_CUSTOM_US),
        ((200.0, 260.0, 190.0, 240.0, 210.0, 300.0, 220.0), (100.0,) * 7),
    ):
      report = summarize_results_lib.aggregate_report(
          _item_from_times(ref_us, custom_us)
      )
      self.assertGreater(report.speedup_upper_bound, 0.0)
      self.assertBetween(
          report.median_speedup_over_reference,
          report.speedup_lower_bound,
          report.speedup_upper_bound,
      )

  def test_any_mismatch_fails_the_item(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["ok"].CopyFrom(_result([(1.0, 1.0)], match=True))
    item.execution_results["bad"].CopyFrom(_result([(1.0, 1.0)], match=False))
    report = summarize_results_lib.aggregate_report(item)
    self.assertFalse(report.custom_outputs_match_reference)

  def test_correctness_is_false_when_nothing_ran(self):
    # Absence of evidence must not read as a pass.
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
        )
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertFalse(report.custom_outputs_match_reference)

  def test_a_failing_config_propagates_its_status(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["ok"].CopyFrom(_result([(1.0, 1.0)]))
    item.execution_results["bad"].CopyFrom(
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR
        )
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )

  def test_report_holds_the_mean_trace_matched_time(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(
        summarize_results_lib.build_execution_result({
            "num_executions": 2,
            "reference_active_sec": 1.0,
            "reference_trace_matched_execution_times_sec": [2e-6, 4e-6],
        })
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(
        report.reference_trace_matched_execution_times[
            summarize_results_lib.TOTAL_EXEC_TIME_NAME
        ],
        3.0,
        places=5,
    )
    self.assertEmpty(report.custom_trace_matched_execution_times)

  def test_zero_times_do_not_produce_a_speedup(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(0.0, 0.0)]))
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(report.gmean_speedup_over_reference, 0.0)


def _named(
    item: xloop_item_pb2.XLoopItem, report: xloop_item_pb2.ExecutionReport
) -> xloop_item_pb2.XLoopItem:
  item.execution_report.CopyFrom(report)
  return item


class RelativeSqnrVerdictTest(parameterized.TestCase):
  """A failed relative SQNR gate is a wrong candidate output."""

  def _item(
      self,
      reference_db: float | None,
      custom_db: float | None,
      custom_oracle: str = "float64-reference",
  ) -> xloop_item_pb2.XLoopItem:
    """An item whose samples match and whose roles have these oracle SQNRs."""
    item = xloop_item_pb2.XLoopItem()
    result = _result([(2.0, 1.0)] * 8)
    for role, db, oracle in (
        (result.reference_role_result, reference_db, "float64-reference"),
        (result.custom_role_result, custom_db, custom_oracle),
    ):
      role.timing_source = _TRACE
      if db is not None:
        role.oracle_error.sqnr_db = db
        role.oracle_error.oracle = oracle
    item.execution_results["a"].CopyFrom(result)
    return item

  def test_a_failed_gate_invalidates_the_verdict(self):
    report = summarize_results_lib.aggregate_report(
        self._item(60.0, 50.0), max_sqnr_drop_db=1.0
    )

    self.assertFalse(report.custom_outputs_match_reference)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("sqnr_drop_vs_reference: config 'a'", report.verdict_note)
    self.assertFalse(report.HasField("gmean_speedup_over_reference"))

  def test_without_the_gate_the_oracle_errors_are_information_only(self):
    report = summarize_results_lib.aggregate_report(self._item(60.0, 50.0))

    self.assertTrue(report.custom_outputs_match_reference)
    self.assertNotEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  @parameterized.named_parameters(
      # More accurate than a lossy reference against a float64 oracle: the
      # drop is negative, so the gate passes.
      ("more_accurate_than_the_reference", 42.48, 53.72, "float64-reference"),
      ("within_the_drop", 60.0, 59.5, "float64-reference"),
      # Not a measured drop: the scoring library reports these.
      ("no_candidate_sqnr", 60.0, None, "float64-reference"),
      ("nan_reference", math.nan, 50.0, "float64-reference"),
      ("minus_inf_reference", -math.inf, -math.inf, "float64-reference"),
      ("other_oracle", 60.0, 50.0, "float32-highest-reference"),
  )
  def test_no_measured_drop_keeps_the_match(
      self,
      reference_db: float,
      custom_db: float | None,
      custom_oracle: str,
  ):
    item = self._item(reference_db, custom_db, custom_oracle)

    report = summarize_results_lib.aggregate_report(item, max_sqnr_drop_db=1.0)

    self.assertTrue(report.custom_outputs_match_reference)
    self.assertEqual(
        summarize_results_lib.sqnr_drop_failure(
            item.execution_results["a"], 1.0
        ),
        "",
    )


class BuildExecutionResultTest(absltest.TestCase):

  def test_per_sample_times_are_read(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 2,
        "reference_active_sec": 3.0,
        "reference_per_sample_sec": [1.0, 2.0],
        "custom_active_sec": 1.0,
        "custom_per_sample_sec": [0.4, 0.6],
    })
    self.assertLen(result.sample_execution_results, 2)
    # The payload is in seconds and the proto in microseconds.
    self.assertAlmostEqual(
        result.sample_execution_results[0].reference_execution_time, 1e6
    )
    self.assertAlmostEqual(
        result.sample_execution_results[1].custom_execution_time, 6e5
    )
    # Wall-clock times are not trace matched.
    self.assertEmpty(
        result.sample_execution_results[
            0
        ].reference_trace_matched_execution_times
    )

  def test_aggregate_time_is_spread_when_no_detail(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 4,
        "reference_active_sec": 8.0,
    })
    self.assertLen(result.sample_execution_results, 4)
    for sample in result.sample_execution_results:
      self.assertAlmostEqual(sample.reference_execution_time, 2e6)

  def test_absent_roles_are_skipped(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "custom_active_sec": 1.0,
    })
    self.assertEqual(
        result.sample_execution_results[0].reference_execution_time, 0.0
    )

  def test_environment_is_carried(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "custom_active_sec": 1.0,
        "environment": {
            "platform": "tpu",
            "device_kind": "TPU v6 lite",
            "device_count": 8,
            "xla_flags": ["--xla_foo=1"],
            "not_a_field": "ignored",
        },
    })
    self.assertEqual(result.environment.platform, "tpu")
    self.assertEqual(result.environment.device_kind, "TPU v6 lite")
    self.assertEqual(result.environment.device_count, 8)
    self.assertEqual(list(result.environment.xla_flags), ["--xla_foo=1"])

  def test_malformed_environment_values_are_skipped(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "custom_active_sec": 1.0,
        "environment": {"device_count": "many", "xla_flags": "--not-a-list"},
    })
    self.assertEqual(result.environment.device_count, 0)
    self.assertEmpty(result.environment.xla_flags)

  def test_multi_device_trace_fills_device_maps(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 2,
        "reference_active_sec": 1.0,
        "reference_trace_matched_execution_times_sec": [3e-6, 4e-6],
        "reference_timing_device": "0",
        "reference_device_execution_times_sec": {
            "0": [1e-6, 4e-6],
            "1": [3e-6, 2e-6],
        },
    })
    self.assertEqual(result.reference_role_result.timing_source, _TRACE)
    self.assertEqual(result.reference_role_result.timing_device, "0")
    first, second = result.sample_execution_results
    self.assertAlmostEqual(first.reference_execution_time, 3.0, places=5)
    self.assertAlmostEqual(second.reference_execution_time, 4.0, places=5)
    self.assertAlmostEqual(
        first.reference_trace_matched_execution_times[
            summarize_results_lib.TOTAL_EXEC_TIME_NAME
        ],
        3.0,
        places=5,
    )
    self.assertCountEqual(first.reference_device_execution_times, ["0", "1"])
    self.assertAlmostEqual(
        first.reference_device_execution_times["1"], 3.0, places=5
    )
    self.assertAlmostEqual(
        second.reference_device_execution_times["0"], 4.0, places=5
    )

  def test_timing_module_and_notes_are_recorded(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_trace_matched_execution_times_sec": [2e-6],
        "reference_timing_device": "0",
        "reference_timing_module": "jit__matmul",
        "reference_timing_notes": ["device 1 is left out", "second note"],
    })
    self.assertEqual(
        list(result.reference_role_result.timing_modules), ["jit__matmul"]
    )
    self.assertEqual(
        list(result.reference_role_result.timing_notes),
        ["device 1 is left out", "second note"],
    )
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["default"].CopyFrom(result)
    self.assertIn(
        "timing note (reference): device 1 is left out",
        summarize_results_lib.format_detail(item),
    )

  def test_notes_are_kept_for_a_wall_clock_fallback(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_per_sample_sec": [1.0],
        "reference_timing_module": "jit__matmul",
        "reference_timing_notes": ["the trace cannot be read"],
    })
    self.assertEqual(result.reference_role_result.timing_source, _WALL_CLOCK)
    self.assertEmpty(result.reference_role_result.timing_modules)
    # The worker's note is kept, and the engine adds that wall-clock times
    # are not device time.
    self.assertEqual(
        list(result.reference_role_result.timing_notes),
        [
            "the trace cannot be read",
            (
                "timing_suspect: wall-clock times hold host dispatch and host"
                " noise, not device time; use them as a smoke test only"
            ),
        ],
    )

  def test_single_device_trace_names_the_device_only(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_trace_matched_execution_times_sec": [2e-6],
        "reference_timing_device": "0",
    })
    self.assertEqual(result.reference_role_result.timing_device, "0")
    self.assertEmpty(
        result.sample_execution_results[0].reference_device_execution_times
    )

  def test_wall_clock_fallback_has_no_device_detail(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_per_sample_sec": [1.0],
        "reference_timing_device": "0",
        "reference_device_execution_times_sec": {"0": [1.0], "1": [2.0]},
    })
    self.assertEqual(result.reference_role_result.timing_source, _WALL_CLOCK)
    self.assertFalse(result.reference_role_result.HasField("timing_device"))
    self.assertEmpty(
        result.sample_execution_results[0].reference_device_execution_times
    )

  def test_malformed_device_times_are_skipped(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_trace_matched_execution_times_sec": [2e-6],
        "reference_device_execution_times_sec": {
            "0": [2e-6],
            "1": "not a list",
            "2": ["bad"],
        },
    })
    self.assertEqual(
        list(
            result.sample_execution_results[0].reference_device_execution_times
        ),
        ["0"],
    )


class NoiseBandTest(absltest.TestCase):

  def test_report_records_noise_band_and_verdict(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0)] * 8))
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(
        report.speedup_noise_band, summarize_results_lib.MIN_SPEEDUP_EPSILON
    )
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)

  def test_small_change_is_no_change(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(1.01, 1.0)] * 4))
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)

  def test_regression_is_slower(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(1.0, 2.0)] * 8))
    self.assertEqual(
        summarize_results_lib.aggregate_report(item).verdict,
        summarize_results_lib.VERDICT_SLOWER,
    )

  def test_no_paired_sample_leaves_verdict_unset(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(
        summarize_results_lib.build_execution_result({
            "num_executions": 2,
            "reference_active_sec": 2e-5,
            "reference_per_sample_sec": [1e-5, 1e-5],
        })
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertFalse(report.HasField("verdict"))
    self.assertFalse(report.HasField("speedup_noise_band"))

  def test_zero_times_fail_closed(self):
    # A config that ran but has no usable time must not be skipped.
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0)] * 8))
    item.execution_results["b"].CopyFrom(_result([(0.0, 0.0)] * 8))
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("config 'b' has no usable time", report.verdict_note)
    self.assertFalse(report.HasField("gmean_speedup_over_reference"))

  def test_report_records_the_interval(self):
    pooled_geomean = _geomean_speedup(
        list(_IDENTICAL_NOISY_REF_US), list(_IDENTICAL_NOISY_CUSTOM_US)
    )
    self.assertGreater(
        pooled_geomean, 1.0 + summarize_results_lib.MAX_SPEEDUP_EPSILON
    )
    item = _item_from_times(_IDENTICAL_NOISY_REF_US, _IDENTICAL_NOISY_CUSTOM_US)
    report = summarize_results_lib.aggregate_report(item)
    # The median, 1.0995x, is inside the capped 10% band.
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertLess(report.speedup_lower_bound, 1.0)
    self.assertGreater(report.speedup_upper_bound, 1.0)

  def test_report_records_the_note(self):
    # The median, 1.3x, is outside the band, but one pair at 0.9x keeps 1.0
    # inside the 6-pair interval.
    item = _item_from_times(
        (90.0, 130.0, 130.0, 130.0, 130.0, 130.0), (100.0,) * 6
    )
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.median_speedup_over_reference, 1.3, places=5)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertIn("includes 1.0", report.verdict_note)

  def test_summary_judges_old_reports_the_same_way(self):
    item = _item_from_times(_IDENTICAL_NOISY_REF_US, _IDENTICAL_NOISY_CUSTOM_US)
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    item.execution_report.ClearField("verdict")
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("no change", summary)
    self.assertNotIn("faster", summary)

  def test_summary_uses_the_recorded_verdict(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0)] * 4))
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    item.execution_report.verdict = summarize_results_lib.VERDICT_SLOWER
    self.assertIn("slower", summarize_results_lib.format_summary([item]))


class ChipNoiseBandTest(parameterized.TestCase):

  def _item_on(self, device_kind: str) -> xloop_item_pb2.XLoopItem:
    """An item whose paired ratios are all 1.05, measured on the chip."""
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(_result([(1.05, 1.0)] * 8))
    item.execution_results["a"].environment.device_kind = device_kind
    return item

  def test_a_v6e_chip_keeps_the_engine_band(self):
    report = summarize_results_lib.aggregate_report(
        self._item_on("TPU v6 lite")
    )

    self.assertAlmostEqual(report.speedup_noise_band, 0.02)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)

  def test_a_tpu7x_chip_widens_the_band(self):
    # A TPU7x A/A run of one kernel against itself reached 1.08x, so 1.05x
    # with a tight interval is not a win there.
    report = summarize_results_lib.aggregate_report(self._item_on("TPU7x"))

    self.assertAlmostEqual(report.speedup_noise_band, 0.08)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertAlmostEqual(report.speedup_lower_bound, 1.05, places=5)

  def test_the_caller_sets_the_band_of_a_chip(self):
    report = summarize_results_lib.aggregate_report(
        self._item_on("TPU7x"), {"tpu7x": 0.03}
    )

    self.assertAlmostEqual(report.speedup_noise_band, 0.03)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)

  @parameterized.parameters(
      ("TPU v6 lite", "v6e"),
      ("v6e-8", "v6e"),
      ("TPU7x", "tpu7x"),
      ("tpu7x-standard-1t", "tpu7x"),
      ("TPU v5 lite", "v5e"),
      ("v5p-8", "v5p"),
      ("h100", "h100"),
      ("l4-1", "l4"),
      ("cpu", "cpu"),
      ("", ""),
  )
  def test_chip_family(self, name: str, family: str):
    self.assertEqual(summarize_results_lib.chip_family(name), family)

  def test_the_accelerator_type_comes_before_the_device_kind(self):
    item = self._item_on("TPU v6 lite")
    item.execution_results["a"].environment.accelerator_type = "tpu7x-8"

    self.assertEqual(summarize_results_lib.item_chip_family(item), "tpu7x")


class FormattingTest(absltest.TestCase):

  def test_summary_of_nothing_is_empty(self):
    self.assertEqual(summarize_results_lib.format_summary([]), "")

  def test_summary_names_the_item_and_its_speedup(self):
    item = xloop_item_pb2.XLoopItem(name="flash_attention")
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0)] * 8))
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("flash_attention", summary)
    self.assertIn("2.00x", summary)
    self.assertIn("faster", summary)

  def test_summary_reports_a_correctness_failure(self):
    item = xloop_item_pb2.XLoopItem(name="broken")
    item.execution_results["a"].CopyFrom(_result([(1.0, 1.0)], match=False))
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    self.assertIn("FAIL", summarize_results_lib.format_summary([item]))

  def test_detail_lists_each_config_and_the_error(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["small"].CopyFrom(_result([(1.0, 0.5)]))
    item.execution_results["large"].CopyFrom(
        xloop_item_pb2.ExecutionResult(
            execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR,
            error_message="out of memory",
        )
    )
    detail = summarize_results_lib.format_detail(item)
    self.assertIn("small", detail)
    self.assertIn("large", detail)
    self.assertIn("out of memory", detail)

  def test_detail_uses_readable_time_units(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(_result([(10.0, 2500.0)]))
    detail = summarize_results_lib.format_detail(item)
    self.assertIn("10.0us", detail)
    self.assertIn("2.50ms", detail)

  def test_detail_gives_a_median_for_every_role(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(
        _result([(10.0, 1.0), (30.0, 3.0), (20.0, 2.0)])
    )
    detail = summarize_results_lib.format_detail(item)
    median_rows = [
        line.split() for line in detail.splitlines() if "median" in line
    ]
    self.assertEqual(median_rows, [["median", "20.0us", "2.0us"]])


def _paired_results(**extra: Any) -> dict[str, Any]:
  """A results payload with 8 samples of reference and custom device times."""
  results: dict[str, Any] = {
      "num_executions": 8,
      "reference_active_sec": 8e-5,
      "custom_active_sec": 4e-5,
      "reference_trace_matched_execution_times_sec": [1e-5] * 8,
      "custom_trace_matched_execution_times_sec": [5e-6] * 8,
      "custom_per_sample_match": [True] * 8,
      "custom_outputs_match_reference": True,
  }
  results.update(extra)
  return results


def _item_from_results(
    *configs: dict[str, Any],
) -> xloop_item_pb2.XLoopItem:
  """An item with one config per payload, and its report filled in."""
  item = xloop_item_pb2.XLoopItem(name="k")
  for index, results in enumerate(configs):
    item.execution_results[f"c{index}"].CopyFrom(
        summarize_results_lib.build_execution_result(results)
    )
  item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
  return item


class SpeedupGateTest(absltest.TestCase):

  def test_valid_trace_timing_gives_a_verdict(self):
    item = _item_from_results(_paired_results())
    self.assertEqual(
        item.execution_report.verdict, summarize_results_lib.VERDICT_FASTER
    )
    self.assertAlmostEqual(
        item.execution_report.median_speedup_over_reference, 2.0, places=5
    )

  def test_an_incorrect_config_gets_no_speedup(self):
    wrong = _paired_results(
        custom_per_sample_match=[True] * 7 + [False],
        custom_outputs_match_reference=False,
    )
    item = _item_from_results(_paired_results(), wrong)
    report = item.execution_report
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("do not match", report.verdict_note)
    self.assertEqual(report.gmean_speedup_over_reference, 0.0)
    self.assertEqual(report.median_speedup_over_reference, 0.0)
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("FAIL", summary)
    self.assertIn("invalid", summary)
    self.assertNotIn("2.00x", summary)

  def test_trace_and_wall_clock_roles_are_never_paired(self):
    mixed = _paired_results(custom_per_sample_sec=[5e-6] * 8)
    del mixed["custom_trace_matched_execution_times_sec"]
    result = summarize_results_lib.build_execution_result(mixed)
    self.assertEqual(
        _sources(result), {"reference": _INVALID, "custom": _INVALID}
    )
    self.assertTrue(result.error_message.startswith("FAIL_TIMING"))
    self.assertIn("different timing sources", result.error_message)
    self.assertEqual(
        result.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    for sample in result.sample_execution_results:
      self.assertEqual(sample.reference_execution_time, 0.0)
      self.assertEqual(sample.custom_execution_time, 0.0)
    report = _item_from_results(mixed).execution_report
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertEqual(report.gmean_speedup_over_reference, 0.0)

  def test_a_timing_integrity_failure_invalidates_every_role(self):
    failed = _paired_results(
        timing_integrity_failures={"custom": ["separator nonce not found"]}
    )
    result = summarize_results_lib.build_execution_result(failed)
    self.assertEqual(set(_sources(result).values()), {_INVALID})
    self.assertIn("separator nonce not found", result.error_message)
    self.assertIn(
        "separator nonce not found", result.custom_role_result.timing_notes
    )
    report = _item_from_results(failed).execution_report
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("invalid timing", report.verdict_note)

  def test_a_role_timing_failure_invalidates_every_role(self):
    failed = _paired_results(reference_timing_failure="7 windows, expected 8")
    result = summarize_results_lib.build_execution_result(failed)
    self.assertEqual(set(_sources(result).values()), {_INVALID})
    self.assertTrue(result.error_message.startswith("FAIL_TIMING"))
    self.assertIn("7 windows, expected 8", result.error_message)

  def test_a_timeout_is_its_own_status(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(timeout=True)
    )
    self.assertEqual(result.execution_status, xloop_item_pb2.CodeStatus.TIMEOUT)
    self.assertTrue(result.error_message.startswith("TIMEOUT"))
    report = _item_from_results(_paired_results(timeout=True)).execution_report
    self.assertEqual(report.execution_status, xloop_item_pb2.CodeStatus.TIMEOUT)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  def test_without_a_reference_correctness_is_not_applicable(self):
    results = {
        "num_executions": 4,
        "custom_active_sec": 4e-5,
        "custom_trace_matched_execution_times_sec": [1e-5] * 4,
        "correctness_not_applicable": True,
    }
    item = _item_from_results(results)
    self.assertIsNone(summarize_results_lib.role_correctness(item, "custom"))
    rows = summarize_results_lib.format_summary([item]).splitlines()
    self.assertEqual(rows[2].split()[2], "-")

  def test_the_most_severe_status_wins_over_busy(self):
    item = xloop_item_pb2.XLoopItem()
    for name, status in (
        ("a", xloop_item_pb2.CodeStatus.EXECUTE_ERROR),
        ("b", xloop_item_pb2.CodeStatus.BUSY),
    ):
      item.execution_results[name].CopyFrom(
          xloop_item_pb2.ExecutionResult(execution_status=status)
      )
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )

  def test_speedup_reliable_is_false_only_with_the_module_mode_note(self):
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["c0"].CopyFrom(
        summarize_results_lib.build_execution_result(
            _paired_results(custom_skip_jit=True)
        )
    )
    self.assertFalse(summarize_results_lib.speedup_reliable(item))
    item.execution_results["c0"].CopyFrom(
        summarize_results_lib.build_execution_result(_paired_results())
    )
    self.assertTrue(summarize_results_lib.speedup_reliable(item))

  def test_a_mesh_in_module_mode_is_suspect(self):
    results = _paired_results()
    results["custom_mesh_device_count"] = 8
    result = summarize_results_lib.build_execution_result(results)
    self.assertTrue(
        any("launch skew" in n for n in result.custom_role_result.timing_notes)
    )
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["c0"].CopyFrom(result)
    self.assertFalse(summarize_results_lib.speedup_reliable(item))
    results["custom_timing_mode"] = "window"
    window = summarize_results_lib.build_execution_result(results)
    self.assertEmpty(window.custom_role_result.timing_notes)

  def test_a_wall_gate_that_did_not_decide_is_in_the_row(self):
    note = (
        "wall-clock gate not applied: 2 of 20 paired samples above the 200 us"
        " floor"
    )
    results = _paired_results(custom_timing_notes=[note])
    result = summarize_results_lib.build_execution_result(results)
    self.assertIn(note, result.custom_role_result.timing_notes)
    item = xloop_item_pb2.XLoopItem(name="gate")
    item.execution_results["c0"].CopyFrom(result)
    self.assertIn(note, summarize_results_lib.format_detail(item))

  def test_skip_jit_in_module_mode_is_noted(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(custom_skip_jit=True)
    )
    self.assertTrue(
        any(
            n.startswith("timing_suspect")
            for n in result.custom_role_result.timing_notes
        )
    )
    self.assertEmpty(result.reference_role_result.timing_notes)
    window = summarize_results_lib.build_execution_result(
        _paired_results(custom_skip_jit=True, custom_timing_mode="window")
    )
    self.assertEmpty(window.custom_role_result.timing_notes)


class NewResultFieldsTest(absltest.TestCase):

  def test_window_mode_keys_fill_the_result(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(
            custom_timing_mode="window",
            custom_modules_per_sample=3,
            custom_engine_modules=["jit__multi_slice", "jit_convert"],
            custom_separator_median_us=0.95,
            custom_per_sample_sec=[2e-5] * 8,
            custom_input_sha256=["a", "b"],
            reference_input_sha256="abc",
        )
    )
    custom = result.custom_role_result
    self.assertEqual(
        custom.timing_mode, xloop_item_pb2.RoleResult.TIMING_MODE_WINDOW
    )
    self.assertEqual(custom.modules_per_sample, 3)
    self.assertEqual(
        list(custom.engine_modules), ["jit__multi_slice", "jit_convert"]
    )
    self.assertAlmostEqual(custom.separator_median_us, 0.95, 5)
    # Wall clock is 2e-5 per sample, the device time 5e-6.
    self.assertAlmostEqual(custom.wall_to_device_ratio, 4.0, 5)
    self.assertLen(custom.input_sha256, 64)
    self.assertEqual(result.reference_role_result.input_sha256, "abc")

  def test_sqnr_goes_into_the_result_and_the_report(self):
    first = _paired_results(
        custom_outputs_sqnr_db=40.0, custom_outputs_sqnr_status="ok"
    )
    second = _paired_results(
        custom_outputs_sqnr_db=25.5, custom_outputs_sqnr_status="ok"
    )
    item = _item_from_results(first, second)
    self.assertAlmostEqual(
        item.execution_results["c0"].custom_role_result.outputs_sqnr_db, 40.0
    )
    self.assertAlmostEqual(
        item.execution_results["c1"].custom_role_result.outputs_sqnr_db, 25.5
    )
    self.assertAlmostEqual(
        item.execution_report.custom_outputs_min_sqnr_db, 25.5
    )

  def test_no_status_means_no_sqnr_report(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(custom_outputs_sqnr_db=40.0)
    )
    custom = result.custom_role_result
    self.assertFalse(custom.HasField("outputs_sqnr_status"))
    self.assertFalse(custom.HasField("outputs_sqnr_db"))
    self.assertFalse(custom.HasField("outputs_sqnr"))

  def test_the_oracle_note_reaches_each_role_without_an_oracle_error(self):
    note = "oracle not measured: ValueError: x"
    result = summarize_results_lib.build_execution_result(
        _paired_results(
            oracle_note=note,
            custom_oracle_error={"maxAbs": 0.5, "sqnrDb": 30.0},
        )
    )

    self.assertIn(note, result.reference_role_result.timing_notes)
    self.assertFalse(result.reference_role_result.HasField("oracle_error"))
    self.assertNotIn(note, result.custom_role_result.timing_notes)
    self.assertAlmostEqual(result.custom_role_result.oracle_error.sqnr_db, 30.0)

  def test_no_oracle_note_adds_no_timing_note(self):
    with_note = summarize_results_lib.build_execution_result(
        _paired_results(oracle_note="oracle not measured: x")
    )
    without_note = summarize_results_lib.build_execution_result(
        _paired_results()
    )

    self.assertEqual(
        list(without_note.custom_role_result.timing_notes),
        list(with_note.custom_role_result.timing_notes)[:-1],
    )

  def test_identical_outputs_have_a_status_and_no_value(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(custom_outputs_sqnr_status="exact")
    )
    custom = result.custom_role_result
    self.assertEqual(
        custom.outputs_sqnr_status, summarize_results_lib.SQNR_STATUS_IDENTICAL
    )
    self.assertFalse(custom.HasField("outputs_sqnr_db"))
    self.assertFalse(
        result.reference_role_result.HasField("outputs_sqnr_status")
    )

  def test_only_a_finite_value_is_kept(self):
    for value, kept in ((12.0, True), (float("inf"), False), (None, False)):
      with self.subTest(value=value):
        result = summarize_results_lib.build_execution_result(
            _paired_results(
                custom_outputs_sqnr_db=value,
                custom_outputs_sqnr_status="dtype_mismatch",
            )
        )
        self.assertEqual(
            result.custom_role_result.HasField("outputs_sqnr_db"), kept
        )

  def test_every_xparity_status_has_a_proto_value(self):
    for status in (
        "discrete_exact",
        "no_finite_elements",
        "exact",
        "ok",
        "skipped_over_budget",
        "zero_signal",
        "non_finite_mismatch",
        "discrete_mismatch",
        "shape_mismatch",
        "dtype_mismatch",
        "tree_mismatch",
        "error",
    ):
      with self.subTest(status=status):
        result = summarize_results_lib.build_execution_result(
            _paired_results(custom_outputs_sqnr_status=status)
        )
        recorded = result.custom_role_result.outputs_sqnr_status
        self.assertNotEqual(
            recorded, summarize_results_lib.SQNR_STATUS_UNSPECIFIED
        )
        self.assertEqual(
            summarize_results_lib.sqnr_status_label(recorded), status
        )

  def test_the_report_keeps_the_worst_sqnr_status(self):
    exact = _paired_results(custom_outputs_sqnr_status="exact")
    ok = _paired_results(
        custom_outputs_sqnr_db=30.0, custom_outputs_sqnr_status="ok"
    )
    mismatch = _paired_results(custom_outputs_sqnr_status="shape_mismatch")
    cases = (
        ((exact, exact), summarize_results_lib.SQNR_STATUS_IDENTICAL),
        ((exact, ok), summarize_results_lib.SQNR_STATUS_OK),
        (
            (ok, mismatch, exact),
            summarize_results_lib.SQNR_STATUS_SHAPE_MISMATCH,
        ),
    )
    for configs, expected in cases:
      with self.subTest(expected=expected):
        report = _item_from_results(*configs).execution_report
        self.assertEqual(report.custom_outputs_sqnr_status, expected)
        if any(c is ok for c in configs):
          self.assertAlmostEqual(report.custom_outputs_min_sqnr_db, 30.0)
        else:
          self.assertFalse(report.HasField("custom_outputs_min_sqnr_db"))
    self.assertEqual(
        summarize_results_lib.sqnr_status_label(
            summarize_results_lib.SQNR_STATUS_IDENTICAL
        ),
        "exact",
    )
    self.assertEqual(summarize_results_lib.sqnr_status_label(0), "")

  def test_the_sqnr_report_summary_is_kept(self):
    report = {
        "status": "ok",
        "sqnr_status": "ok",
        "passed": False,
        "enforced": True,
        "strict": True,
        "sqnr_db": 40.5,
        "threshold_db": 49.6,
        "threshold_source": "auto:bfloat16:55.6=55.6dB-6dB",
        "thresholds": [
            {"threshold_db": 45.0, "threshold_source": "default"},
            {
                "threshold_db": 49.6,
                "threshold_source": "auto:bfloat16:55.6=55.6dB-6dB",
            },
        ],
        "worst_sqnr_sample": 1,
        "worst_sqnr_leaf": "[0]",
        "gate_math": "derived",
        "budget_bytes": None,
        "samples_total": 2,
        "min_db": "auto",
        "floor_source": "env",
        "floor_env": "XLOOP_MIN_SQNR_DB",
        "failed_reasons": [f"reason {i}" for i in range(30)],
        "warnings": ["w"],
        "samples": [
            {"leaves": [{"sqnr_status": "ok"}, {"sqnr_status": "exact"}]},
            {
                "leaves": [
                    {"sqnr_status": "ok"},
                    {"sqnr_status": "skipped_over_budget"},
                ]
            },
        ],
    }
    passing = dict(report, passed=True, failed_reasons=[])
    item = _item_from_results(
        _paired_results(
            custom_outputs_sqnr_db=40.5,
            custom_outputs_sqnr_status="ok",
            custom_outputs_sqnr=report,
        ),
        _paired_results(
            custom_outputs_sqnr_db=50.0,
            custom_outputs_sqnr_status="ok",
            custom_outputs_sqnr=passing,
        ),
    )
    recorded = item.execution_results["c0"].custom_role_result.outputs_sqnr
    self.assertEqual(recorded.status, xloop_item_pb2.SqnrReport.STATUS_OK)
    self.assertEqual(recorded.sqnr_status, summarize_results_lib.SQNR_STATUS_OK)
    self.assertFalse(recorded.passed)
    self.assertTrue(recorded.enforced)
    self.assertTrue(recorded.strict)
    self.assertAlmostEqual(recorded.threshold_db, 49.6)
    self.assertLen(recorded.thresholds, 2)
    self.assertEqual((recorded.worst_sample, recorded.worst_leaf), (1, "[0]"))
    self.assertFalse(recorded.HasField("budget_bytes"))
    self.assertEqual(
        (recorded.min_db, recorded.floor_source, recorded.floor_env),
        ("auto", "env", "XLOOP_MIN_SQNR_DB"),
    )
    self.assertEqual(
        (
            recorded.leaves_total,
            recorded.leaves_measured,
            recorded.leaves_skipped,
        ),
        (4, 3, 1),
    )
    self.assertLen(recorded.failed_reasons, 20)
    self.assertFalse(item.execution_report.custom_outputs_sqnr_passed)
    passed_item = _item_from_results(
        _paired_results(
            custom_outputs_sqnr_status="ok", custom_outputs_sqnr=passing
        )
    )
    self.assertTrue(passed_item.execution_report.custom_outputs_sqnr_passed)
    self.assertFalse(
        _item_from_results(_paired_results()).execution_report.HasField(
            "custom_outputs_sqnr_passed"
        )
    )

  def test_an_empty_floor_env_stays_unset(self):
    out = xloop_item_pb2.SqnrReport()
    summarize_results_lib.fill_sqnr_report(
        {"floor_source": "flag", "floor_env": ""}, out
    )
    self.assertEqual(out.floor_source, "flag")
    self.assertFalse(out.HasField("floor_env"))

  def test_the_summary_shows_the_sqnr_report(self):
    plain = _item_from_results(_paired_results())
    self.assertNotIn("SQNR", summarize_results_lib.format_summary([plain]))
    failed = {
        "status": "ok",
        "sqnr_status": "ok",
        "passed": False,
        "enforced": True,
        "samples": [{"leaves": [{"sqnr_status": "skipped_over_budget"}]}],
    }
    item = _item_from_results(
        _paired_results(
            custom_outputs_sqnr_db=40.25,
            custom_outputs_sqnr_status="ok",
            custom_outputs_sqnr=dict(failed, sqnr_db=40.25),
        ),
        _paired_results(
            custom_outputs_sqnr_status="exact",
            custom_outputs_sqnr={
                "status": "ok",
                "sqnr_status": "exact",
                "passed": True,
                "samples": [],
            },
        ),
    )
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("SQNR", summary)
    self.assertIn("40.2 dB (fail, enforced; partial)", summary)
    exact = _item_from_results(
        _paired_results(
            custom_outputs_sqnr_status="exact",
            custom_outputs_sqnr={"status": "ok", "passed": True},
        )
    )
    self.assertIn("exact", summarize_results_lib.format_summary([exact]))

  def test_an_unset_sqnr_status_does_not_hide_an_error(self):
    item = _item_from_results(
        _paired_results(
            custom_outputs_sqnr_status="error",
            custom_outputs_sqnr={"status": "error", "sqnr_status": "error"},
        ),
        _paired_results(
            custom_outputs_sqnr_status="exact",
            custom_outputs_sqnr={"status": "ok", "passed": True},
        ),
    )
    # A stored item can hold a report whose status is unset, for example one
    # written by a version that did not know the status.
    unset = item.execution_results["c1"].custom_role_result
    unset.ClearField("outputs_sqnr_status")
    self.assertTrue(unset.HasField("outputs_sqnr"))
    cell = summarize_results_lib._sqnr_cell(item, "custom")
    self.assertStartsWith(cell, "error")

  def test_active_tensor_cores_and_scopes_fill_the_result(self):
    scopes = {
        "scopes": {
            "attn": {
                "status": "ok",
                "times_sec": [1e-6, 2e-6],
                "per_device_sec": {"/device:TPU:0": [1e-6, 2e-6]},
            },
            "re:mlp.*": {"status": "not_found", "times_sec": []},
            "bad": "not a record",
        },
        "discovered_scopes": {
            "z_scope": {"status": "ok", "times_sec": [3e-6, 3e-6]},
            "a_scope": {"status": "weird", "times_sec": []},
        },
        "all_scopes_min_fraction": 0.1,
    }
    result = summarize_results_lib.build_execution_result(
        _paired_results(
            custom_active_tensor_cores=["/device:TPU:0", "/device:TPU:1"],
            custom_scope_measurements=scopes,
        )
    )
    custom = result.custom_role_result
    self.assertEqual(
        list(custom.active_tensor_cores), ["/device:TPU:0", "/device:TPU:1"]
    )
    self.assertEqual(
        [(m.matcher, m.discovered) for m in custom.scope_measurements],
        [
            ("attn", False),
            ("re:mlp.*", False),
            ("a_scope", True),
            ("z_scope", True),
        ],
    )
    attn = custom.scope_measurements[0]
    self.assertEqual(attn.status, xloop_item_pb2.ScopeMeasurement.STATUS_OK)
    self.assertSequenceAlmostEqual(attn.times_us, [1.0, 2.0], places=4)
    self.assertSequenceAlmostEqual(
        attn.per_device_us["/device:TPU:0"].times_us, [1.0, 2.0], places=4
    )
    self.assertEqual(
        custom.scope_measurements[1].status,
        xloop_item_pb2.ScopeMeasurement.STATUS_NOT_FOUND,
    )
    # An unknown status is left unset.
    self.assertFalse(custom.scope_measurements[2].HasField("status"))
    self.assertAlmostEqual(custom.scope_min_fraction, 0.1, 5)


def _ulp_item(
    reports: dict[str, dict[str, Any]], match: bool = True
) -> xloop_item_pb2.XLoopItem:
  """Builds an item with one config per ULP report of the custom role."""
  item = xloop_item_pb2.XLoopItem(name="k")
  for config_name, ulp_report in reports.items():
    result = item.execution_results[config_name]
    result.CopyFrom(_result([(1.0, 1.0)], match=match))
    result.reference_role_result.timing_source = _TRACE
    result.custom_role_result.timing_source = _TRACE
    summarize_results_lib._fill_ulp_report(
        ulp_report, result.custom_role_result.outputs_ulp
    )
  item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
  return item


class UlpReportTest(absltest.TestCase):

  def test_the_checks_and_the_enforced_report_reach_the_candidates(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "custom_active_sec": 1.0,
        "correctness_checks": ["ulp", "sqnr"],
        "correctness_checks_source": "item",
        "custom_outputs_ulp": {
            "status": "ok",
            "max_ulp": 9,
            "enforced": True,
            "passed": False,
            "limit_source": "flag",
            "max_ulp_limit": 4,
        },
    })
    custom = result.custom_role_result
    self.assertEqual(list(custom.correctness_checks), ["ulp", "sqnr"])
    self.assertEqual(custom.correctness_checks_source, "item")
    self.assertFalse(result.reference_role_result.correctness_checks)
    self.assertTrue(custom.outputs_ulp.enforced)
    self.assertFalse(custom.outputs_ulp.passed)
    self.assertEqual(custom.outputs_ulp.limit_source, "flag")
    self.assertEqual(custom.outputs_ulp.max_ulp_limit, 4)

  def test_build_execution_result_carries_the_report(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "custom_active_sec": 1.0,
        "custom_outputs_ulp": {
            "status": "ok",
            "max_ulp": 3,
            "median_ulp": 0.5,
            "contract_ulp": 2,
            "dtype": "bfloat16",
            "within_contract": False,
            "nan_count": 1,
            "worst_index": [4, 7],
            "worst_output_value": 0.25,
            "not_a_field": "ignored",
        },
    })
    ulp_report = result.custom_role_result.outputs_ulp
    self.assertEqual(ulp_report.status, xloop_item_pb2.UlpReport.STATUS_OK)
    self.assertEqual(ulp_report.max_ulp, 3)
    self.assertEqual(ulp_report.median_ulp, 0.5)
    self.assertEqual(ulp_report.dtype, "bfloat16")
    self.assertFalse(ulp_report.within_contract)
    self.assertEqual(ulp_report.nan_count, 1)
    self.assertEqual(list(ulp_report.worst_index), [4, 7])
    self.assertEqual(ulp_report.worst_output_value, 0.25)

  def test_a_sampled_check_is_declared_in_the_report(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "custom_active_sec": 1.0,
        "custom_outputs_ulp": {
            "status": "ok",
            "max_ulp": 1,
            "enforced": True,
            "sampled": True,
            "sampled_check_elements": 1000,
            "detail": "sampled check: a budget of 1000 elements in all",
        },
        "optimized_outputs_ulp": {"status": "ok", "max_ulp": 0},
    })
    sampled = result.custom_role_result.outputs_ulp
    self.assertTrue(sampled.sampled)
    self.assertEqual(sampled.sampled_check_elements, 1000)
    self.assertIn("a budget of 1000 elements", sampled.detail)
    # A report of every element does not say that it was sampled.
    full = result.optimized_role_result.outputs_ulp
    self.assertFalse(full.HasField("sampled"))
    self.assertFalse(full.HasField("sampled_check_elements"))

  def test_without_a_report_no_ulp_is_recorded(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "custom_active_sec": 1.0,
    })
    self.assertFalse(result.custom_role_result.HasField("outputs_ulp"))

  def test_a_not_measured_report_leaves_max_ulp_unset(self):
    item = _ulp_item({"a": {"status": "not_measured", "max_ulp": None}})
    ulp_report = item.execution_results["a"].custom_role_result.outputs_ulp
    self.assertEqual(
        ulp_report.status, xloop_item_pb2.UlpReport.STATUS_NOT_MEASURED
    )
    self.assertFalse(ulp_report.HasField("max_ulp"))
    self.assertFalse(item.execution_report.HasField("custom_outputs_max_ulp"))

  def test_the_report_keeps_the_largest_distance_over_configs(self):
    item = _ulp_item({
        "small": {"status": "ok", "max_ulp": 1, "contract_ulp": 2},
        "large": {"status": "ok", "max_ulp": 5, "contract_ulp": 2},
    })
    self.assertEqual(item.execution_report.custom_outputs_max_ulp, 5)

  def test_the_report_does_not_change_correctness(self):
    item = _ulp_item(
        {"a": {"status": "ok", "max_ulp": 0, "contract_ulp": 2}}, match=False
    )
    self.assertFalse(item.execution_report.custom_outputs_match_reference)

  def test_summary_has_no_ulp_column_without_reports(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(_result([(1.0, 1.0)]))
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    self.assertNotIn("max ULP", summarize_results_lib.format_summary([item]))

  def test_summary_shows_a_distance_within_the_contract(self):
    item = _ulp_item({"a": {"status": "ok", "max_ulp": 1, "contract_ulp": 2}})
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("max ULP", summary)
    self.assertEqual(summarize_results_lib._ulp_cell(item, "custom"), "1")

  def test_summary_marks_a_distance_over_the_contract(self):
    item = _ulp_item({"a": {"status": "ok", "max_ulp": 64, "contract_ulp": 2}})
    self.assertEqual(
        summarize_results_lib._ulp_cell(item, "custom"), "64 (32x contract)"
    )

  def test_summary_marks_a_partial_report(self):
    item = _ulp_item(
        {"a": {"status": "partial", "max_ulp": 0, "contract_ulp": 2}}
    )
    self.assertEqual(
        summarize_results_lib._ulp_cell(item, "custom"), "0 (partial)"
    )

  def test_summary_shows_a_dash_when_nothing_was_measured(self):
    item = _ulp_item({"a": {"status": "not_measured"}})
    self.assertEqual(summarize_results_lib._ulp_cell(item, "custom"), "-")


def _three_role_results(
    custom_match: bool, optimized_match: bool
) -> dict[str, Any]:
  """A payload with 8 samples of all three roles, with given correctness."""
  return _paired_results(
      optimized_active_sec=8e-5,
      optimized_trace_matched_execution_times_sec=[1e-5] * 8,
      custom_per_sample_match=[custom_match] * 8,
      custom_outputs_match_reference=custom_match,
      optimized_per_sample_match=[optimized_match] * 8,
      optimized_outputs_match_reference=optimized_match,
  )


class AuditFixesTest(absltest.TestCase):

  def test_wall_clock_times_make_the_speedup_unreliable(self):
    # A CPU run has no device trace, so both roles are timed by the host
    # clock. Host noise can give an A/A run a confident "faster".
    wall = _paired_results()
    del wall["reference_trace_matched_execution_times_sec"]
    del wall["custom_trace_matched_execution_times_sec"]
    wall["reference_per_sample_sec"] = [1.4e-5] * 8
    wall["custom_per_sample_sec"] = [1e-5] * 8
    item = _item_from_results(wall)
    result = item.execution_results["c0"]
    self.assertEqual(
        result.reference_role_result.timing_source,
        summarize_results_lib.TIMING_SOURCE_WALL_CLOCK,
    )
    for recorded in (result.reference_role_result, result.custom_role_result):
      self.assertTrue(
          any(n.startswith("timing_suspect:") for n in recorded.timing_notes),
          recorded.timing_notes,
      )
    self.assertFalse(summarize_results_lib.speedup_reliable(item))
    # Trace times of the same item stay reliable.
    self.assertTrue(
        summarize_results_lib.speedup_reliable(
            _item_from_results(_paired_results())
        )
    )

  def test_unchecked_outputs_are_skipped_not_failed(self):
    unchecked = _paired_results(correctness_not_applicable=True)
    del unchecked["custom_per_sample_match"]
    del unchecked["custom_outputs_match_reference"]
    item = _item_from_results(unchecked)
    sample = item.execution_results["c0"].sample_execution_results[0]
    self.assertFalse(sample.HasField("custom_outputs_match_reference"))
    self.assertIsNone(summarize_results_lib.role_correctness(item, "custom"))
    self.assertTrue(
        summarize_results_lib.role_correctness_skipped(item, "custom")
    )
    report = item.execution_report
    self.assertFalse(report.HasField("custom_outputs_match_reference"))
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    row = summarize_results_lib.format_summary([item]).splitlines()[2]
    self.assertEqual(row.split()[2], "SKIPPED")

  def test_a_failed_spec_check_fails_when_values_are_not_compared(self):
    # `CORRECTNESS = 'none'`: the worker still checks the structure, shapes
    # and dtypes, and records a failure in `per_sample_match`.
    wrong_spec = _paired_results(
        correctness_not_applicable=True,
        custom_per_sample_match=[True] * 7 + [False],
        custom_outputs_match_reference=False,
    )
    item = _item_from_results(wrong_spec)
    samples = item.execution_results["c0"].sample_execution_results
    self.assertFalse(samples[0].HasField("custom_outputs_match_reference"))
    self.assertTrue(samples[7].HasField("custom_outputs_match_reference"))
    self.assertFalse(samples[7].custom_outputs_match_reference)
    self.assertFalse(summarize_results_lib.role_correctness(item, "custom"))
    report = item.execution_report
    self.assertFalse(report.custom_outputs_match_reference)
    self.assertFalse(report.HasField("gmean_speedup_over_reference"))
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  def test_passed_spec_checks_stay_unchecked_when_values_are_not_compared(
      self,
  ):
    item = _item_from_results(_paired_results(correctness_not_applicable=True))
    self.assertIsNone(summarize_results_lib.role_correctness(item, "custom"))
    self.assertTrue(
        summarize_results_lib.role_correctness_skipped(item, "custom")
    )
    self.assertEqual(
        item.execution_report.verdict, summarize_results_lib.VERDICT_FASTER
    )

  def test_a_partly_checked_config_fails_closed(self):
    item = _item_from_results(_paired_results())
    sample = item.execution_results["c0"].sample_execution_results[3]
    sample.ClearField("custom_outputs_match_reference")
    self.assertFalse(summarize_results_lib.role_correctness(item, "custom"))

  def test_a_short_trace_list_is_invalid_timing(self):
    short = _paired_results(custom_trace_matched_execution_times_sec=[5e-6] * 6)
    result = summarize_results_lib.build_execution_result(short)
    self.assertEqual(set(_sources(result).values()), {_INVALID})
    self.assertIn("6 per-sample times for 8 samples", result.error_message)
    for sample in result.sample_execution_results:
      self.assertEqual(sample.custom_execution_time, 0.0)

  def test_a_window_failure_is_reported_once(self):
    failed = _paired_results(
        custom_timing_failure="7 windows, expected 8",
        timing_integrity_failures={
            "custom": ["FAIL_TIMING: 7 windows, expected 8"]
        },
    )
    result = summarize_results_lib.build_execution_result(failed)
    self.assertEqual(result.error_message.count("7 windows, expected 8"), 1)
    self.assertEqual(
        list(result.custom_role_result.timing_notes), ["7 windows, expected 8"]
    )

  def test_an_incorrect_optimized_role_does_not_void_the_custom_verdict(self):
    item = _item_from_results(_three_role_results(True, False))
    report = item.execution_report
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertFalse(report.optimized_outputs_match_reference)
    self.assertFalse(report.HasField("gmean_speedup_optimized_over_reference"))
    self.assertFalse(report.HasField("gmean_speedup_over_optimized"))
    summary = summarize_results_lib.format_summary([item])
    header, _, row = summary.splitlines()
    self.assertIn("opt correct", header)
    self.assertIn("custom vs opt", header)
    self.assertEqual(row.split()[2:4], ["pass", "FAIL"])

  def test_an_incorrect_custom_role_keeps_the_optimized_speedup(self):
    item = _item_from_results(_three_role_results(False, True))
    report = item.execution_report
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertAlmostEqual(
        report.gmean_speedup_optimized_over_reference, 1.0, places=5
    )
    row = summarize_results_lib.format_summary([item]).splitlines()[2]
    self.assertEqual(row.split()[2:4], ["FAIL", "pass"])
    self.assertIn("1.00x", row)

  def test_an_incorrect_optimized_role_alone_is_invalid(self):
    results = _three_role_results(True, False)
    for key in [k for k in results if k.startswith("custom_")]:
      del results[key]
    item = _item_from_results(results)
    self.assertEqual(
        item.execution_report.verdict, summarize_results_lib.VERDICT_INVALID
    )
    self.assertIn("optimized outputs", item.execution_report.verdict_note)

  def test_a_derived_invalid_verdict_hides_the_speedup(self):
    wrong = _paired_results(
        custom_per_sample_match=[False] * 8,
        custom_outputs_match_reference=False,
    )
    item = _item_from_results(wrong)
    item.execution_report.ClearField("verdict")
    item.execution_report.median_speedup_over_reference = 2.0
    summary = summarize_results_lib.format_summary([item])
    self.assertIn("invalid", summary)
    self.assertNotIn("2.00x", summary)

  def test_no_configs_give_an_unknown_status(self):
    report = summarize_results_lib.aggregate_report(xloop_item_pb2.XLoopItem())
    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.UNKNOWN_STATUS
    )

  def test_configs_have_the_same_weight_in_the_pooled_median(self):
    # 20 samples at 2x and 4 at 0.5x: pooling raw samples would say 2x.
    item = xloop_item_pb2.XLoopItem()
    item.execution_results["a"].CopyFrom(_result([(2.0, 1.0)] * 20))
    item.execution_results["b"].CopyFrom(_result([(1.0, 2.0)] * 4))
    report = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(report.median_speedup_over_reference, 1.0)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertLess(report.speedup_lower_bound, 1.0)
    self.assertGreater(report.speedup_upper_bound, 1.0)

  def test_equal_sample_counts_keep_every_pair(self):
    paired = [([1.0, 2.0, 3.0], [1.0] * 3), ([4.0, 5.0, 6.0], [1.0] * 3)]
    pooled = summarize_results_lib._equal_weight_log_ratios(paired)
    self.assertLen(pooled, 6)

  def test_bad_trace_details_do_not_crash_and_stay_with_trace_times(self):
    results = _paired_results(
        custom_modules_per_sample=float("nan"),
        custom_mesh_device_count="many",
        reference_modules_per_sample=float("inf"),
    )
    result = summarize_results_lib.build_execution_result(results)
    self.assertFalse(result.custom_role_result.HasField("modules_per_sample"))
    wall = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "reference_active_sec": 1.0,
        "reference_per_sample_sec": [1.0],
        "reference_modules_per_sample": 3,
        "reference_engine_modules": ["jit_x"],
        "reference_separator_median_us": 1.0,
    })
    recorded = wall.reference_role_result
    self.assertFalse(recorded.HasField("modules_per_sample"))
    self.assertEmpty(recorded.engine_modules)
    self.assertFalse(recorded.HasField("separator_median_us"))

  def test_module_lists_are_sorted_base_names(self):
    result = summarize_results_lib.build_execution_result(
        _paired_results(
            custom_timing_module=["jit_b(12)", "jit_a"],
            custom_engine_modules=[
                {"jit__multi_slice(3)": 2},
                {"jit__multi_slice(3)": 1, "jit_convert": 1},
            ],
        )
    )
    custom = result.custom_role_result
    self.assertEqual(list(custom.timing_modules), ["jit_a", "jit_b"])
    self.assertEqual(
        list(custom.engine_modules), ["jit__multi_slice", "jit_convert"]
    )

  def test_the_ulp_cell_shows_a_contract_overage(self):
    # The larger distance is within its contract, the smaller one is not.
    item = _ulp_item({
        "a": {"status": "ok", "max_ulp": 5, "contract_ulp": 1},
        "b": {"status": "ok", "max_ulp": 6, "contract_ulp": 10},
    })
    self.assertEqual(
        summarize_results_lib._ulp_cell(item, "custom"), "5 (5.0x contract)"
    )

  def test_the_ulp_cell_marks_a_bit_exact_contract(self):
    item = _ulp_item({"a": {"status": "ok", "max_ulp": 3, "contract_ulp": 0}})
    self.assertEqual(
        summarize_results_lib._ulp_cell(item, "custom"),
        "3 (bit-exact contract)",
    )

  def test_an_unknown_ulp_status_is_kept_in_the_detail(self):
    out = xloop_item_pb2.UlpReport()
    summarize_results_lib._fill_ulp_report(
        {"status": "shape_mismatch", "detail": "leaf 0"}, out
    )
    self.assertEqual(out.status, xloop_item_pb2.UlpReport.STATUS_UNSPECIFIED)
    self.assertEqual(out.detail, "leaf 0; status shape_mismatch")

  def test_the_newer_ulp_report_keys_are_copied(self):
    out = xloop_item_pb2.UlpReport()
    summarize_results_lib._fill_ulp_report(
        {
            "status": "ok",
            "samples": 4,
            "samples_total": 4,
            "samples_measured": 3,
            "truncated": False,
            "max_tolerance_ratio": 0.25,
            "worst_max_ulp": 7,
            "measured_on": "host",
            "histogram": {"0": 10, "1": 2, ">256": 0, "bad": "x"},
            "per_sample": [{"status": "ok", "leaves": []}],
        },
        out,
    )
    self.assertEqual(out.samples_total, 4)
    self.assertEqual(out.samples_measured, 3)
    # An explicit False is kept.
    self.assertTrue(out.HasField("truncated"))
    self.assertFalse(out.truncated)
    self.assertAlmostEqual(out.max_tolerance_ratio, 0.25)
    self.assertEqual(out.worst_max_ulp, 7)
    self.assertEqual(out.measured_on, xloop_item_pb2.UlpReport.MEASURED_ON_HOST)
    self.assertEqual(dict(out.histogram), {"0": 10, "1": 2, ">256": 0})

  def test_an_unbounded_tolerance_ratio_is_left_unset(self):
    out = xloop_item_pb2.UlpReport()
    summarize_results_lib._fill_ulp_report(
        {"max_tolerance_ratio": float("inf"), "measured_on": "device"}, out
    )
    self.assertFalse(out.HasField("max_tolerance_ratio"))
    self.assertFalse(out.HasField("measured_on"))

  def test_a_bad_confidence_is_refused(self):
    for confidence in (1.0, 0.0, float("nan")):
      with self.subTest(confidence=confidence):
        with self.assertRaisesRegex(ValueError, "confidence"):
          summarize_results_lib._min_pairs(confidence)

  def test_the_band_is_symmetric_in_log_space(self):
    # 1 / 1.02 is about 0.98039: 0.9802 is outside the band, 0.9805 inside.
    self.assertEqual(
        summarize_results_lib.classify_speedup(0.9802, 0.02),
        summarize_results_lib.VERDICT_SLOWER,
    )
    self.assertEqual(
        summarize_results_lib.classify_speedup(0.9805, 0.02),
        summarize_results_lib.VERDICT_NO_CHANGE,
    )

  def test_detail_skips_non_finite_times(self):
    item = xloop_item_pb2.XLoopItem(name="k")
    item.execution_results["a"].CopyFrom(
        _result([(float("nan"), 2.0), (float("inf"), 4.0), (-1.0, 6.0)])
    )
    detail = summarize_results_lib.format_detail(item)
    median_rows = [
        line.split() for line in detail.splitlines() if "median" in line
    ]
    self.assertEqual(median_rows, [["median", "4.0us"]])

  def test_zero_trace_matched_times_are_not_averaged(self):
    item = xloop_item_pb2.XLoopItem()
    result = item.execution_results["a"]
    for value in (0.0, 4.0, -2.0):
      sample = result.sample_execution_results.add()
      sample.reference_trace_matched_execution_times["total_exec_time"] = value
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(
        report.reference_trace_matched_execution_times["total_exec_time"], 4.0
    )

  def test_a_nan_sqnr_does_not_hide_the_minimum(self):
    for order in ((float("nan"), 30.0), (30.0, float("nan"))):
      with self.subTest(order=order):
        configs = [
            _paired_results(
                custom_outputs_sqnr_db=v, custom_outputs_sqnr_status="ok"
            )
            for v in order
        ]
        item = _item_from_results(*configs)
        self.assertEqual(item.execution_report.custom_outputs_min_sqnr_db, 30.0)

  def test_a_config_without_a_timing_source_is_not_paired(self):
    item = _item_from_results(_paired_results())
    item.execution_results["legacy"].CopyFrom(_result([(2.0, 1.0)] * 8))
    report = summarize_results_lib.aggregate_report(item)
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("different timing sources", report.verdict_note)

  def test_only_suspect_notes_make_the_speedup_unreliable(self):
    item = _item_from_results(
        _paired_results(
            custom_timing_notes=[
                f"copied: {summarize_results_lib._TIMING_SUSPECT_SKIP_JIT}"
            ]
        )
    )
    self.assertTrue(summarize_results_lib.speedup_reliable(item))

  def test_environment_keeps_zero_and_the_device_scope(self):
    result = summarize_results_lib.build_execution_result({
        "num_executions": 1,
        "custom_active_sec": 1.0,
        "environment": {"numa_node": 0, "device_scope": "tensorcore"},
    })
    self.assertTrue(result.environment.HasField("numa_node"))
    self.assertEqual(
        result.environment.device_scope,
        xloop_item_pb2.RunEnvironment.DEVICE_SCOPE_TENSORCORE,
    )

  def test_verdict_labels(self):
    self.assertEqual(
        summarize_results_lib.verdict_label(
            summarize_results_lib.VERDICT_NO_CHANGE
        ),
        "no change",
    )
    self.assertEqual(
        summarize_results_lib.verdict_label(
            summarize_results_lib.VERDICT_UNSPECIFIED
        ),
        "",
    )


_ConfigSpeedup = xloop_item_pb2.ExecutionReport.ConfigSpeedup


def _item_with(
    **configs: xloop_item_pb2.ExecutionResult,
) -> xloop_item_pb2.XLoopItem:
  """An item with one config per keyword."""
  item = xloop_item_pb2.XLoopItem(name="k")
  for name, result in configs.items():
    item.execution_results[name].CopyFrom(result)
  return item


class ConfigSpeedupTest(parameterized.TestCase):
  """`ExecutionReport.config_speedups` judges each config."""

  def test_each_config_gets_its_own_verdict(self):
    item = _item_with(a=_result([(2.0, 1.0)] * 8), b=_result([(1.0, 2.0)] * 8))

    report = summarize_results_lib.aggregate_report(item)

    # The pooled median of +log 2 and -log 2 is 1.0.
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    speedups = report.config_speedups
    self.assertEqual(
        speedups["a"].verdict, summarize_results_lib.VERDICT_FASTER
    )
    self.assertEqual(
        speedups["b"].verdict, summarize_results_lib.VERDICT_SLOWER
    )
    self.assertAlmostEqual(speedups["a"].median_speedup_over_reference, 2.0)
    self.assertAlmostEqual(speedups["b"].median_speedup_over_reference, 0.5)
    self.assertEqual(speedups["a"].paired_samples, 8)
    self.assertTrue(speedups["a"].scored)
    self.assertAlmostEqual(speedups["a"].speedup_lower_bound, 2.0, places=5)

  @parameterized.named_parameters(
      ("tpu7x", "TPU7x", 0.08, summarize_results_lib.VERDICT_NO_CHANGE),
      ("v6e", "TPU v6 lite", 0.02, summarize_results_lib.VERDICT_FASTER),
  )
  def test_the_chip_floor_applies_to_each_config(
      self, device_kind: str, band: float, verdict: int
  ):
    item = _item_with(a=_result([(1.05, 1.0)] * 8))
    item.execution_results["a"].environment.device_kind = device_kind

    entry = summarize_results_lib.aggregate_report(item).config_speedups["a"]

    self.assertAlmostEqual(entry.speedup_noise_band, band)
    self.assertEqual(entry.verdict, verdict)

  def test_too_few_pairs_give_no_change_and_no_interval(self):
    item = _item_with(a=_result([(2.0, 1.0)] * 4))

    entry = summarize_results_lib.aggregate_report(item).config_speedups["a"]

    self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertIn("too few", entry.verdict_note)
    self.assertFalse(entry.HasField("speedup_lower_bound"))
    self.assertEqual(entry.paired_samples, 4)

  def _assert_all_invalid(self, report: xloop_item_pb2.ExecutionReport):
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertNotEmpty(report.config_speedups)
    for name, entry in report.config_speedups.items():
      with self.subTest(config=name):
        self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_INVALID)
        self.assertEqual(
            entry.verdict_note, "The item is invalid: " + report.verdict_note
        )
        self.assertFalse(entry.HasField("median_speedup_over_reference"))
        self.assertFalse(entry.HasField("speedup_noise_band"))

  def test_a_failed_config_makes_every_config_invalid(self):
    bad = _result([(1.0, 1.0)] * 8)
    bad.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    item = _item_with(bad=bad, good=_result([(2.0, 1.0)] * 8))

    report = summarize_results_lib.aggregate_report(item)

    self._assert_all_invalid(report)
    self.assertIn("'bad' did not run successfully", report.verdict_note)

  def test_wrong_outputs_in_one_config_make_every_config_invalid(self):
    item = _item_with(
        wrong=_result([(2.0, 1.0)] * 8, match=False),
        good=_result([(2.0, 1.0)] * 8),
    )

    self._assert_all_invalid(summarize_results_lib.aggregate_report(item))

  def _with_oracle_sqnrs(
      self, result: xloop_item_pb2.ExecutionResult, ref_db: float, db: float
  ) -> xloop_item_pb2.ExecutionResult:
    for role, value in (
        (result.reference_role_result, ref_db),
        (result.custom_role_result, db),
    ):
      role.timing_source = _TRACE
      role.oracle_error.sqnr_db = value
      role.oracle_error.oracle = "float64-reference"
    return result

  def test_a_failed_relative_sqnr_gate_makes_every_config_invalid(self):
    good = self._with_oracle_sqnrs(_result([(2.0, 1.0)] * 8), 60.0, 59.5)
    drop = self._with_oracle_sqnrs(_result([(2.0, 1.0)] * 8), 60.0, 50.0)
    item = _item_with(drop=drop, good=good)

    report = summarize_results_lib.aggregate_report(item, max_sqnr_drop_db=1.0)

    self._assert_all_invalid(report)
    self.assertIn("sqnr_drop_vs_reference", report.verdict_note)

  def test_a_report_only_config_is_listed_and_not_scored(self):
    item = _item_with(
        scored=_result([(2.0, 1.0)] * 8), extra=_result([(1.0, 2.0)] * 8)
    )

    report = summarize_results_lib.aggregate_report(item, scored=["scored"])

    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    extra = report.config_speedups["extra"]
    self.assertTrue(extra.HasField("scored"))
    self.assertFalse(extra.scored)
    self.assertEqual(extra.verdict, summarize_results_lib.VERDICT_SLOWER)
    self.assertTrue(report.config_speedups["scored"].scored)

  def test_only_report_only_configs_still_get_entries(self):
    item = _item_with(extra=_result([(2.0, 1.0)] * 8))

    report = summarize_results_lib.aggregate_report(item, scored=[])

    self.assertEqual(
        report.execution_status, xloop_item_pb2.CodeStatus.UNKNOWN_STATUS
    )
    self.assertEqual(
        report.config_speedups["extra"].verdict,
        summarize_results_lib.VERDICT_FASTER,
    )

  def test_a_failed_report_only_config_is_invalid_on_its_own(self):
    bad = _result([(1.0, 1.0)] * 8)
    bad.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    item = _item_with(scored=_result([(2.0, 1.0)] * 8), bad=bad)

    report = summarize_results_lib.aggregate_report(item, scored=["scored"])

    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    entry = report.config_speedups["bad"]
    self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertEqual(
        entry.verdict_note,
        "No speedup: config 'bad' did not run successfully (EXECUTE_ERROR).",
    )
    self.assertFalse(entry.HasField("median_speedup_over_reference"))

  @parameterized.named_parameters(
      (
          "enforced_ulp",
          {
              "custom_outputs_ulp": {
                  "status": "ok",
                  "max_ulp": 9,
                  "enforced": True,
                  "passed": False,
                  "limit_source": "flag",
                  "max_ulp_limit": 4,
              }
          },
      ),
      ("enforced_sqnr", {"custom_outputs_sqnr_db": 12.0}),
  )
  def test_an_enforced_check_failure_makes_the_config_invalid(
      self, report_fields: dict[str, Any]
  ):
    # The worker fails each sample over the enforced limit in
    # `custom_per_sample_match`, as it does for allclose.
    failed = summarize_results_lib.build_execution_result(
        _paired_results(
            custom_per_sample_match=[True] * 7 + [False],
            custom_outputs_match_reference=False,
            **report_fields,
        )
    )
    item = _item_with(
        scored=summarize_results_lib.build_execution_result(_paired_results()),
        failed=failed,
    )

    report = summarize_results_lib.aggregate_report(item, scored=["scored"])

    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)
    entry = report.config_speedups["failed"]
    self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn(
        "the custom outputs do not match the reference", entry.verdict_note
    )

  def test_a_reference_only_run_has_no_config_speedups(self):
    result = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS
    )
    for _ in range(8):
      result.sample_execution_results.add(reference_execution_time=1.0)

    report = summarize_results_lib.aggregate_report(_item_with(a=result))

    self.assertEmpty(report.config_speedups)

  @parameterized.named_parameters(
      ("identical_noisy", _IDENTICAL_NOISY_REF_US, _IDENTICAL_NOISY_CUSTOM_US),
      ("calibration", _CALIBRATION_REF_US, _CALIBRATION_CUSTOM_US),
      ("skewed_aa", _SKEWED_AA_REF_US, _SKEWED_AA_CUSTOM_US),
  )
  def test_the_item_fields_do_not_change(
      self, ref_us: tuple[float, ...], custom_us: tuple[float, ...]
  ):
    item = _item_from_times(ref_us, custom_us)
    item.execution_results["b"].CopyFrom(_result([(2.0, 1.0)] * 8))

    report = summarize_results_lib.aggregate_report(item, {"": 0.03})
    report.ClearField("config_speedups")

    self.assertEqual(
        report,
        summarize_results_lib._item_report(item, {"": 0.03}, None, None),
    )

  def test_the_config_speedups_survive_json_and_text(self):
    report = summarize_results_lib.aggregate_report(
        _item_with(a=_result([(2.0, 1.0)] * 8))
    )
    report.config_speedups["zero"].CopyFrom(
        _ConfigSpeedup(paired_samples=0, scored=False)
    )

    as_json = json_format.MessageToJson(report)
    from_json = json_format.Parse(as_json, xloop_item_pb2.ExecutionReport())
    from_text = text_format.Parse(
        text_format.MessageToString(report), xloop_item_pb2.ExecutionReport()
    )

    self.assertIn("configSpeedups", as_json)
    for parsed in (from_json, from_text):
      self.assertEqual(parsed, report)
      zero = parsed.config_speedups["zero"]
      self.assertTrue(zero.HasField("paired_samples"))
      self.assertTrue(zero.HasField("scored"))

  def test_the_detail_prints_each_config_speedup(self):
    bad = _result([(1.0, 1.0)] * 8)
    bad.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    item = _item_with(a=_result([(2.0, 1.0)] * 8), extra=bad)
    item.execution_report.CopyFrom(
        summarize_results_lib.aggregate_report(item, scored=["a"])
    )

    lines = summarize_results_lib.format_detail(item).splitlines()

    self.assertIn(
        "    speedup: 2.00x [2.00, 2.00] faster (band 2.0%, 8 pairs)", lines
    )
    self.assertIn(
        "    speedup (report-only): invalid: No speedup: config 'extra' did"
        " not run successfully (EXECUTE_ERROR).",
        lines,
    )


def _three_role_result(
    triples: list[tuple[float, float, float]], optimized_match: bool = True
) -> xloop_item_pb2.ExecutionResult:
  """Builds a result from (reference, custom, optimized) times in us."""
  out = _result([(reference, custom) for reference, custom, _ in triples])
  for sample, (_, _, optimized) in zip(
      out.sample_execution_results, triples, strict=True
  ):
    sample.optimized_execution_time = optimized
    sample.optimized_outputs_match_reference = optimized_match
  return out


# Twelve samples whose paired ratios spread, so that the interval and the
# band are not trivial.
_SPREAD = [
    (10.0 + i, 5.0 + (i % 5) * 0.3, 5.0 + (i % 5) * 0.3) for i in range(12)
]


class OptimizedSpeedupTest(absltest.TestCase):
  """`optimized_speedup` and `optimized_config_speedups`."""

  def test_an_exact_reference_copy_is_no_change_around_one(self):
    copy = [(10.0 + i % 3, 5.0, 10.0 + i % 3) for i in range(8)]
    item = _item_with(a=_three_role_result(copy))

    report = summarize_results_lib.aggregate_report(item)

    for entry in (
        report.optimized_speedup,
        report.optimized_config_speedups["a"],
    ):
      self.assertEqual(entry.median_speedup_over_reference, 1.0)
      self.assertLessEqual(entry.speedup_lower_bound, 1.0)
      self.assertGreaterEqual(entry.speedup_upper_bound, 1.0)
      self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
      self.assertEqual(entry.paired_samples, 8)
    self.assertFalse(report.optimized_speedup.HasField("scored"))
    self.assertTrue(report.optimized_config_speedups["a"].scored)
    # The custom role keeps its own verdict.
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_FASTER)

  def test_the_optimized_numbers_equal_the_custom_path(self):
    # The optimized role has the custom role's times, so both must get the
    # same numbers from the same statistics.
    item = _item_with(
        a=_three_role_result(_SPREAD),
        b=_three_role_result([(r * 2, c, o) for r, c, o in _SPREAD[:9]]),
    )

    report = summarize_results_lib.aggregate_report(item, {"": 0.01})

    optimized = report.optimized_speedup
    self.assertEqual(
        optimized.median_speedup_over_reference,
        report.median_speedup_over_reference,
    )
    self.assertEqual(optimized.speedup_lower_bound, report.speedup_lower_bound)
    self.assertEqual(optimized.speedup_upper_bound, report.speedup_upper_bound)
    self.assertEqual(optimized.speedup_noise_band, report.speedup_noise_band)
    self.assertEqual(optimized.verdict, report.verdict)
    self.assertEqual(optimized.verdict_note, report.verdict_note)
    self.assertEqual(
        dict(report.optimized_config_speedups), dict(report.config_speedups)
    )
    self.assertLen(report.optimized_config_speedups, 2)

  def test_wrong_optimized_outputs_get_no_speedup(self):
    item = _item_with(
        a=_three_role_result(_SPREAD, optimized_match=False),
    )

    report = summarize_results_lib.aggregate_report(item)

    optimized = report.optimized_speedup
    self.assertEqual(optimized.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertIn("optimized outputs do not match", optimized.verdict_note)
    self.assertFalse(optimized.HasField("median_speedup_over_reference"))
    entry = report.optimized_config_speedups["a"]
    self.assertEqual(entry.verdict, summarize_results_lib.VERDICT_INVALID)
    self.assertStartsWith(entry.verdict_note, "The item is invalid: ")
    # The custom role is not affected.
    self.assertNotEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  def test_a_failed_config_voids_the_optimized_speedup(self):
    bad = _three_role_result(_SPREAD)
    bad.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    item = _item_with(a=_three_role_result(_SPREAD), bad=bad)

    report = summarize_results_lib.aggregate_report(item)

    self.assertEqual(
        report.optimized_speedup.verdict, summarize_results_lib.VERDICT_INVALID
    )
    self.assertEqual(report.verdict, summarize_results_lib.VERDICT_INVALID)

  def test_a_report_only_config_is_listed_but_not_pooled(self):
    item = _item_with(
        a=_three_role_result([(10.0, 5.0, 10.0)] * 8),
        extra=_three_role_result([(10.0, 5.0, 5.0)] * 8),
    )

    report = summarize_results_lib.aggregate_report(item, scored=["a"])

    self.assertEqual(
        report.optimized_speedup.median_speedup_over_reference, 1.0
    )
    extra = report.optimized_config_speedups["extra"]
    self.assertFalse(extra.scored)
    self.assertEqual(extra.median_speedup_over_reference, 2.0)

  def test_without_an_optimized_role_nothing_is_set(self):
    report = summarize_results_lib.aggregate_report(
        _item_with(a=_result([(2.0, 1.0)] * 8))
    )

    self.assertFalse(report.HasField("optimized_speedup"))
    self.assertEmpty(report.optimized_config_speedups)

  def test_the_summary_and_the_detail_show_the_optimized_role(self):
    item = _item_with(
        a=_three_role_result(
            [(10.0 + i % 3, 5.0, 10.0 + i % 3) for i in range(8)]
        )
    )
    item.optimized_code = "copy of the reference"
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))

    header, _, row = summarize_results_lib.format_summary([item]).splitlines()
    detail = summarize_results_lib.format_detail(item).splitlines()

    self.assertIn("opt verdict", header)
    self.assertIn("no change", row)
    self.assertTrue(
        any(
            line.startswith(
                "    optimized speedup: 1.00x [1.00, 1.00] no change"
            )
            for line in detail
        ),
        detail,
    )

  def test_the_summary_keeps_a_report_with_only_the_optimized_speedup(self):
    item = _item_with(a=_three_role_result(_SPREAD))
    item.optimized_code = "copy of the reference"
    item.execution_report.CopyFrom(summarize_results_lib.aggregate_report(item))
    # A report with no custom verdict, for example when the custom role has
    # no paired samples in the scored configs. The summary must show the
    # recorded optimized speedup, not a new one from all configs.
    item.execution_report.ClearField("verdict")
    optimized = item.execution_report.optimized_speedup
    optimized.median_speedup_over_reference = 7.5
    optimized.verdict = summarize_results_lib.VERDICT_FASTER

    _, _, row = summarize_results_lib.format_summary([item]).splitlines()

    self.assertIn("7.50x", row)
    self.assertIn("faster", row)

  def test_the_optimized_fields_survive_json_and_text(self):
    report = summarize_results_lib.aggregate_report(
        _item_with(a=_three_role_result(_SPREAD))
    )

    as_json = json_format.MessageToJson(report)
    from_json = json_format.Parse(as_json, xloop_item_pb2.ExecutionReport())
    from_text = text_format.Parse(
        text_format.MessageToString(report), xloop_item_pb2.ExecutionReport()
    )

    self.assertIn("optimizedSpeedup", as_json)
    self.assertIn("optimizedConfigSpeedups", as_json)
    for parsed in (from_json, from_text):
      self.assertEqual(parsed, report)


class ConfigGateTest(absltest.TestCase):

  def test_the_item_gate_keeps_its_reasons(self):
    error = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    )
    invalid = _result([(1.0, 1.0)])
    invalid.custom_role_result.timing_source = _INVALID
    invalid.error_message = "clock moved"
    no_custom = _result([(1.0, 1.0)])
    no_custom.sample_execution_results[0].custom_execution_time = 0.0
    no_custom.reference_role_result.timing_source = _TRACE
    no_custom.custom_role_result.timing_source = _TRACE
    wall = _result([(1.0, 1.0)])
    wall.reference_role_result.timing_source = _WALL_CLOCK
    wall.custom_role_result.timing_source = _WALL_CLOCK
    item = _item_with(a=error, b=invalid, c=no_custom, d=wall)

    self.assertEqual(
        summarize_results_lib._speedup_gate(item),
        [
            "config 'a' did not run successfully (EXECUTE_ERROR)",
            "config 'b' has invalid timing: clock moved",
            "config 'c' has no usable time for the custom role",
            "the configs have different timing sources (trace, wall_clock)",
        ],
    )
    self.assertEqual(
        summarize_results_lib._config_gate("c", no_custom),
        ["config 'c' has no usable time for the custom role"],
    )
    self.assertEmpty(summarize_results_lib._config_gate("d", wall))


class JudgeSpeedupChipBandTest(absltest.TestCase):

  def test_the_chip_band_is_a_floor(self):
    ref, custom = [1.05] * 8, [1.0] * 8

    default = summarize_results_lib.judge_speedup(ref, custom, 1.05)
    floored = summarize_results_lib.judge_speedup(
        ref, custom, 1.05, chip_band=0.08
    )

    self.assertEqual(default.verdict, summarize_results_lib.VERDICT_FASTER)
    self.assertAlmostEqual(default.noise_band, 0.02)
    self.assertEqual(floored.verdict, summarize_results_lib.VERDICT_NO_CHANGE)
    self.assertAlmostEqual(floored.noise_band, 0.08)


if __name__ == "__main__":
  absltest.main()
