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
from collections.abc import Mapping
import math

from absl.testing import absltest
from absl.testing import parameterized

from xprof.xloop.scoring import reward_lib


def _reward(
    formula: str, params: Mapping[str, float], speedup: float, target: float
) -> float:
  """Returns the reward of a formula that gives one, failing otherwise."""
  value = reward_lib.reward(formula, params, speedup, target)
  if value is None:
    raise AssertionError(f"formula {formula!r} gave no reward")
  return value


class HeadroomScoreTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # ln(2) / ln(4) = 0.5 with P = 2 and c = 2.
      ("half_way", 2.0, 2.0, 2.0, 0.5),
      ("at_ceiling", 4.0, 2.0, 2.0, 1.0),
      ("above_ceiling", 9.0, 2.0, 2.0, 1.0),
      ("no_speedup", 1.0, 2.0, 2.0, 0.0),
      ("slower", 0.5, 2.0, 2.0, 0.0),
      # c * P = 0.8 <= 1: any speedup above 1 scores 1.
      ("low_ceiling_faster", 1.01, 0.4, 2.0, 1.0),
      ("low_ceiling_not_faster", 1.0, 0.4, 2.0, 0.0),
      ("nan_speedup", math.nan, 2.0, 2.0, 0.0),
      # ln(1.5) / ln(3 * 1.5).
      ("other_scale", 1.5, 1.5, 3.0, math.log(1.5) / math.log(4.5)),
  )
  def test_headroom_score(self, speedup, target, scale, expected):
    self.assertAlmostEqual(
        reward_lib.headroom_score(speedup, target, scale), expected
    )


class TargetRatioTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # r = 1: the reward is a.
      ("at_target", 1.5, 1.5, 0.1),
      # r = 2: 0.1 + 0.9 * 0.5.
      ("twice_target", 3.0, 1.5, 0.55),
      # r = 0.5: 0.1 + 0.9 * (1 - 2) < 0, clipped to 0.
      ("half_target", 0.75, 1.5, 0.0),
      ("zero_speedup", 0.0, 1.5, 0.0),
  )
  def test_target_ratio_reward(self, speedup, target, expected):
    self.assertAlmostEqual(
        reward_lib.target_ratio_reward(speedup, target, 0.1, 0.9), expected
    )


class ReachesTargetTest(parameterized.TestCase):

  @parameterized.parameters(
      (2.0, 2.0, True),
      (1.99, 2.0, False),
      (1.01, 0.9, True),
      (1.0, 0.9, False),
      (math.nan, 2.0, False),
  )
  def test_reaches_target(self, speedup, target, expected):
    self.assertEqual(reward_lib.reaches_target(speedup, target), expected)


class RewardTest(absltest.TestCase):

  def test_none_gives_no_reward(self):
    self.assertIsNone(reward_lib.reward("none", {}, 2.0, None))
    self.assertIsNone(reward_lib.reward("", {}, 2.0, None))

  def test_headroom_log_default_scale(self):
    self.assertAlmostEqual(_reward("headroom_log", {}, 2.0, 2.0), 0.5)

  def test_target_ratio(self):
    self.assertAlmostEqual(
        _reward("target_ratio", {"a": 0.1, "b": 0.9}, 3.0, 1.5),
        0.55,
    )

  def test_needs_a_target(self):
    with self.assertRaisesRegex(ValueError, "needs a target"):
      reward_lib.reward("headroom_log", {}, 2.0, None)


class CheckFormulaTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("none", "none", {}),
      ("empty", "", {}),
      ("headroom", "headroom_log", {"c": 2.0, "provisional_target": 1.05}),
      ("target_ratio", "target_ratio", {"a": 0.1, "b": 0.9}),
  )
  def test_accepts(self, formula, params):
    reward_lib.check_formula(formula, params)

  @parameterized.named_parameters(
      ("unknown_formula", "speed", {}, "unknown reward formula"),
      ("unknown_param", "headroom_log", {"d": 1.0}, "does not take"),
      (
          "failure_param",
          "target_ratio",
          {"a": 0.1, "b": 0.9, "failure": -1.0},
          "does not take",
      ),
      ("missing_param", "target_ratio", {"a": 0.1}, "needs parameters"),
      ("nan_param", "target_ratio", {"a": math.nan, "b": 0.9}, "not finite"),
      ("zero_scale", "headroom_log", {"c": 0.0}, "must be positive"),
  )
  def test_rejects(self, formula, params, message):
    with self.assertRaisesRegex(ValueError, message):
      reward_lib.check_formula(formula, params)


if __name__ == "__main__":
  absltest.main()
