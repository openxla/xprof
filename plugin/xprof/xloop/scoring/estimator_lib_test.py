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
from collections.abc import Sequence
import math

from absl.testing import absltest
from absl.testing import parameterized

from xprof.xloop import summarize_results_lib
from xprof.xloop.scoring import estimator_lib

_MEDIAN = estimator_lib.Estimator.MEDIAN
_GEOMEAN = estimator_lib.Estimator.GEOMEAN


def _checked(
    estimate: estimator_lib.Estimate | None,
) -> estimator_lib.Estimate:
  """Returns `estimate`, failing the test when it is None."""
  if estimate is None:
    raise AssertionError("expected an estimate, got None")
  return estimate


def _interval(estimate: estimator_lib.Estimate) -> tuple[float, float]:
  """Returns the interval of `estimate`, failing the test without one."""
  if estimate.ci_low is None or estimate.ci_high is None:
    raise AssertionError(f"expected an interval, got {estimate}")
  return estimate.ci_low, estimate.ci_high


def _estimate(
    numerators: Sequence[float],
    denominators: Sequence[float],
    estimator: estimator_lib.Estimator,
) -> estimator_lib.Estimate:
  return _checked(estimator_lib.estimate(numerators, denominators, estimator))


def _geomean_of_estimates(
    estimates: Sequence[estimator_lib.Estimate],
) -> estimator_lib.Estimate:
  return _checked(estimator_lib.geomean_of_estimates(estimates))


def _pooled_estimate(
    paired: Sequence[tuple[Sequence[float], Sequence[float]]],
    estimator: estimator_lib.Estimator,
) -> estimator_lib.Estimate:
  return _checked(estimator_lib.pooled_estimate(paired, estimator))


class UsablePairsTest(absltest.TestCase):

  def test_drops_pairs_with_a_bad_time(self):
    numerators, denominators = estimator_lib.usable_pairs(
        [1.0, math.nan, 3.0, 4.0, -1.0, 6.0],
        [1.0, 2.0, math.inf, 0.0, 5.0, 3.0],
    )

    self.assertEqual(numerators, [1.0, 6.0])
    self.assertEqual(denominators, [1.0, 3.0])


class EstimateTest(parameterized.TestCase):

  def test_median_is_the_median_ratio(self):
    # Ratios 1, 2, 4, 8, 16, 32, 64: the median is 8.
    numerators = [2.0**k for k in range(7)]

    result = _estimate(numerators, [1.0] * 7, _MEDIAN)

    self.assertAlmostEqual(result.speedup, 8.0)
    self.assertEqual(result.pairs, 7)

  def test_median_interval_is_the_engine_sign_test_interval(self):
    numerators = [100.0 + i for i in range(12)]
    denominators = [50.0 + (i * 7) % 5 for i in range(12)]

    result = _estimate(numerators, denominators, _MEDIAN)

    expected = summarize_results_lib.speedup_interval(numerators, denominators)
    self.assertEqual((result.ci_low, result.ci_high), expected)
    low, high = _interval(result)
    self.assertLessEqual(low, result.speedup)
    self.assertLessEqual(result.speedup, high)

  def test_geomean_is_the_mean_log_ratio(self):
    # Ratios 1, 2, 4, 8: the geometric mean is 8 ** 0.5.
    result = _estimate([1.0, 2.0, 4.0, 8.0], [1.0] * 4, _GEOMEAN)

    self.assertAlmostEqual(result.speedup, math.sqrt(8.0))

  def test_geomean_interval_is_a_t_interval(self):
    # Log ratios -1, 0, 1, -1, 0, 1: mean 0, sample standard deviation
    # sqrt(4 / 5), n = 6, t(0.975, 5) = 2.5706.
    numerators = [math.exp(x) for x in (-1.0, 0.0, 1.0, -1.0, 0.0, 1.0)]

    result = _estimate(numerators, [1.0] * 6, _GEOMEAN)

    half_width = 2.5706 * math.sqrt(0.8) / math.sqrt(6.0)
    self.assertAlmostEqual(result.speedup, 1.0)
    low, high = _interval(result)
    self.assertAlmostEqual(low, math.exp(-half_width), places=3)
    self.assertAlmostEqual(high, math.exp(half_width), places=3)

  @parameterized.parameters(_MEDIAN, _GEOMEAN)
  def test_no_interval_below_six_pairs(self, estimator):
    result = _estimate([2.0] * 5, [1.0] * 5, estimator)

    self.assertAlmostEqual(result.speedup, 2.0)
    self.assertIsNone(result.ci_low)
    self.assertIsNone(result.ci_high)

  @parameterized.parameters(_MEDIAN, _GEOMEAN)
  def test_no_usable_pair_gives_none(self, estimator):
    self.assertIsNone(
        estimator_lib.estimate([math.nan, 0.0], [1.0, 1.0], estimator)
    )

  def test_nan_samples_are_dropped(self):
    result = _estimate(
        [2.0, 2.0, math.nan, 2.0], [1.0, 1.0, 1.0, math.nan], _MEDIAN
    )

    self.assertEqual(result.pairs, 2)
    self.assertAlmostEqual(result.speedup, 2.0)


class TQuantileTest(parameterized.TestCase):

  @parameterized.parameters(
      # Exact values from a t table.
      (5, 2.5706),
      (9, 2.2622),
      (19, 2.0930),
      (99, 1.9842),
  )
  def test_matches_table(self, degrees_of_freedom, expected):
    self.assertAlmostEqual(
        estimator_lib.t_quantile(0.975, degrees_of_freedom), expected, places=3
    )

  def test_rejects_bad_arguments(self):
    with self.assertRaisesRegex(ValueError, "probability"):
      estimator_lib.t_quantile(1.0, 5)
    with self.assertRaisesRegex(ValueError, "degrees_of_freedom"):
      estimator_lib.t_quantile(0.975, 0)


class CombineTest(absltest.TestCase):

  def test_geomean_of_estimates(self):
    combined = _geomean_of_estimates([
        estimator_lib.Estimate(2.0, 1.0, 4.0, 10),
        estimator_lib.Estimate(8.0, 4.0, 16.0, 20),
    ])

    self.assertAlmostEqual(combined.speedup, 4.0)
    low, high = _interval(combined)
    self.assertAlmostEqual(low, 2.0)
    self.assertAlmostEqual(high, 8.0)
    self.assertEqual(combined.pairs, 30)

  def test_geomean_of_estimates_matches_the_engine(self):
    paired = [
        ([100.0] * 10, [50.0 + i for i in range(10)]),
        ([80.0] * 12, [60.0 + (i % 3) for i in range(12)]),
    ]

    per_config = [_estimate(n, d, _MEDIAN) for n, d in paired]
    combined = _geomean_of_estimates(per_config)

    engine = summarize_results_lib.geomean_of_config_medians(paired)
    self.assertIsNotNone(engine)
    self.assertAlmostEqual(combined.speedup, engine or 0.0)

  def test_geomean_of_estimates_without_an_interval(self):
    combined = _geomean_of_estimates([
        estimator_lib.Estimate(2.0, 1.0, 4.0, 10),
        estimator_lib.Estimate(8.0, None, None, 3),
    ])

    self.assertAlmostEqual(combined.speedup, 4.0)
    self.assertIsNone(combined.ci_low)

  def test_geomean_of_no_estimates(self):
    self.assertIsNone(estimator_lib.geomean_of_estimates([]))

  def test_pooled_weighs_each_pair_once(self):
    # 10 pairs at ratio 2 and 2 pairs at ratio 8: a pooled geometric mean of
    # exp((10 ln 2 + 2 ln 8) / 12) = 2 ** (16 / 12).
    paired = [([2.0] * 10, [1.0] * 10), ([8.0] * 2, [1.0] * 2)]

    pooled = _pooled_estimate(paired, _GEOMEAN)

    self.assertAlmostEqual(pooled.speedup, 2.0 ** (16.0 / 12.0))
    self.assertEqual(pooled.pairs, 12)

  def test_pooled_median(self):
    paired = [([2.0] * 10, [1.0] * 10), ([8.0] * 2, [1.0] * 2)]

    pooled = _pooled_estimate(paired, _MEDIAN)

    self.assertAlmostEqual(pooled.speedup, 2.0)


class VerdictTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("faster", 1.1, 1.3, summarize_results_lib.VERDICT_FASTER),
      ("slower", 0.7, 0.9, summarize_results_lib.VERDICT_SLOWER),
      ("straddles", 0.9, 1.1, summarize_results_lib.VERDICT_NO_CHANGE),
      ("inside_band", 1.01, 1.02, summarize_results_lib.VERDICT_NO_CHANGE),
      ("no_interval", None, None, summarize_results_lib.VERDICT_NO_CHANGE),
  )
  def test_verdict(self, low, high, expected):
    self.assertEqual(estimator_lib.verdict(low, high, 0.03), expected)

  def test_noise_band_is_the_engine_band(self):
    paired = [([100.0] * 10, [50.0 + i for i in range(10)])]

    self.assertEqual(
        estimator_lib.noise_band(paired),
        summarize_results_lib.pooled_speedup_epsilon(paired),
    )


if __name__ == "__main__":
  absltest.main()
