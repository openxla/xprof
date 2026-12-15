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
"""Shows that a policy alone can express a pooled-geomean target-ratio score.

The rules: pool the paired reference-over-candidate ratios of every config
(a config with more usable samples weighs more), take their geometric mean
`s`, and reward `max(0, 0.1 + 0.9 * (1 - P / s))` for a correct candidate,
`-10` for a failed one. The expected values below are computed by hand from
those rules, not by the library.

Fixture:
  config "small", 10 samples, reference 100 us, candidate times giving the
  ratios 2 (x6), 2.5 (x2) and 1.6 (x2). Since 2.5 * 1.6 = 4, the log sum is
  10 ln 2.
  config "large", 13 samples, reference 90 us: ratio 1.5 (x10), 2 (x1),
  1.25 (x1), and one NaN candidate time that is dropped. Since 2 * 1.25 = 2.5,
  the log sum is 10 ln 1.5 + ln 2.5.
  Pooled: 22 pairs, s = (2^10 * 1.5^10 * 2.5)^(1/22) = 147622.5^(1/22)
  = 1.7177560222949697.
  P = 1.5 for both configs, so r = s / P = 1.1451706815299798,
  1 - 1/r = 0.12676772455965057, reward = 0.1 + 0.9 * 0.12676772455965057
  = 0.2140909521036855, and the log headroom ln(s) / ln(2 * 1.5)
  = 0.49245653487029395.
"""

import math

from absl.testing import absltest

from xprof.protobuf import xloop_item_pb2
from xprof.xloop.scoring import scoring_lib
from xprof.xloop.scoring import scoring_test_util

_POLICY = b"""
    schema: "scoring_policy.v1"
    name: "pooled_geomean_target_ratio"
    version: "test"
    samples { min_pairs: 10 }
    gates { allclose: true }
    failure { speedup_on_failure: 0.0 reward_on_failure: -10.0 }
    estimator: ESTIMATOR_GEOMEAN_PAIRED_RATIO
    basis: BASIS_REFERENCE
    config_combine: CONFIG_COMBINE_POOLED_SAMPLES
    config_targets { key: "small" value: 1.5 }
    config_targets { key: "large" value: 1.5 }
    reward {
      formula: "target_ratio"
      params { key: "a" value: 0.1 }
      params { key: "b" value: 0.9 }
    }
"""

_SMALL_CUSTOM = (50.0, 50.0, 50.0, 50.0, 50.0, 40.0, 40.0, 62.5, 62.5, 50.0)
_LARGE_CUSTOM = (
    60.0,
    60.0,
    60.0,
    60.0,
    60.0,
    60.0,
    math.nan,
    60.0,
    60.0,
    60.0,
    45.0,
    72.0,
    60.0,
)


def _fixture(
    small_matches: bool | list[bool] = True,
    blame: xloop_item_pb2.KernelResult.Blame = (
        xloop_item_pb2.KernelResult.BLAME_NONE
    ),
) -> xloop_item_pb2.KernelResult:
  small = scoring_test_util.config_result(
      [100.0] * 10,
      _SMALL_CUSTOM,
      optimized=[100.0] * 10,
      matches=small_matches,
  )
  large = scoring_test_util.config_result(
      [90.0] * 13, _LARGE_CUSTOM, optimized=[90.0] * 13
  )
  return scoring_test_util.kernel_result(
      {"small": small, "large": large}, blame=blame
  )


class PooledGeomeanTargetRatioTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.policy = scoring_lib.load_policy(_POLICY)

  def test_correct_candidate(self):
    record = scoring_lib.score(_fixture(), self.policy)

    self.assertTrue(record.passed)
    self.assertEmpty(record.gate_failures)
    self.assertAlmostEqual(record.speedup, 1.7177560222949697, places=12)
    self.assertAlmostEqual(record.reward, 0.2140909521036855, places=12)
    self.assertAlmostEqual(record.metrics["target"], 1.5)
    self.assertAlmostEqual(
        record.metrics["headroom_score"], 0.49245653487029395, places=12
    )
    self.assertEqual(record.metrics["is_fast"], 1.0)
    self.assertEqual(record.metrics["pairs"], 22)
    self.assertEqual(record.policy_name, "pooled_geomean_target_ratio")

  def test_wrong_output_gets_the_failure_values(self):
    matches = [True] * 10
    matches[3] = False

    record = scoring_lib.score(
        _fixture(matches, xloop_item_pb2.KernelResult.BLAME_CANDIDATE),
        self.policy,
    )

    self.assertFalse(record.passed)
    self.assertEqual(record.speedup, 0.0)
    self.assertEqual(record.reward, -10.0)
    self.assertEqual(record.metrics["is_fast"], 0.0)
    self.assertLen(record.gate_failures, 1)
    self.assertStartsWith(record.gate_failures[0], "allclose: ")


if __name__ == "__main__":
  absltest.main()
