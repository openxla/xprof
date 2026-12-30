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
import json
import math
import os
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.protobuf import json_format
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import baseline_lib
from xprof.xloop import summarize_results_lib
from xprof.xloop.scoring import scoring_lib
from xprof.xloop.scoring import scoring_test_util

_Policy = xloop_item_pb2.ScoringPolicy
_RoleResult = xloop_item_pb2.RoleResult
_KernelResult = xloop_item_pb2.KernelResult

_config = scoring_test_util.config_result
_constant = scoring_test_util.constant_config
_result = scoring_test_util.kernel_result
_policy = scoring_test_util.policy

# Candidate times around 50 us against a 100 us reference: the median paired
# ratio is 100 / 50 = 2.
_JITTERED = (50.0, 49.0, 51.0, 50.0, 48.0, 52.0, 50.0, 50.5, 49.5, 50.0)


def _keys(record: xloop_item_pb2.ScoreRecord) -> list[str]:
  return [failure.partition(":")[0] for failure in record.gate_failures]


def _baseline_result(
    candidate_error: float = 1e-3,
    baseline_error: float = 1e-3,
    outputs_match: bool = True,
    digest_match: bool = True,
    ratio: float = 1.4,
) -> xloop_item_pb2.KernelResult:
  """A result of an item graded against a baseline record."""
  result = _result({"a": _constant(100.0, 50.0)})
  result.item.baseline_uri = "gs://bucket/reference.textproto"
  custom = result.item.execution_results["a"].custom_role_result
  custom.oracle_error.max_abs = candidate_error
  custom.golden_compare.outputs_match = outputs_match
  custom.golden_compare.input_digest_match = digest_match
  custom.golden_compare.baseline_oracle_error.max_abs = baseline_error
  cross = result.item.execution_report.cross_platform
  cross.ratio = ratio
  cross.ratio_ci_low = ratio * 0.9
  cross.ratio_ci_high = ratio * 1.1
  return result


class DefaultPolicyTest(absltest.TestCase):

  def test_default_policy_is_neutral(self):
    policy = scoring_lib.default_policy()

    self.assertEqual(policy.schema, "scoring_policy.v1")
    self.assertEqual(policy.estimator, _Policy.ESTIMATOR_MEDIAN_PAIRED_RATIO)
    self.assertEqual(policy.basis, _Policy.BASIS_REFERENCE)
    self.assertEqual(
        policy.config_combine, _Policy.CONFIG_COMBINE_GEOMEAN_EQUAL_WEIGHT
    )
    self.assertTrue(policy.gates.allclose)
    self.assertFalse(policy.gates.HasField("max_ulp"))
    self.assertFalse(policy.gates.HasField("min_sqnr_db"))
    self.assertEqual(policy.samples.min_pairs, 10)
    self.assertEqual(policy.samples.warmups_per_block, 2)
    self.assertEqual(policy.reward.formula, "none")
    self.assertFalse(policy.HasField("failure"))

  def test_score_without_policy_uses_default(self):
    record = scoring_lib.score(_result({"a": _constant(100.0, 50.0)}))

    self.assertEqual(record.policy_name, "xloop-neutral-default")
    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, 2.0)
    self.assertFalse(record.HasField("reward"))

  def test_default_policy_returns_a_new_message(self):
    scoring_lib.default_policy().name = "changed"

    self.assertEqual(scoring_lib.default_policy().name, "xloop-neutral-default")


class EstimatorAndCombineTest(parameterized.TestCase):

  def _two_configs(self) -> xloop_item_pb2.KernelResult:
    # Config "a": 10 pairs with ratio 2. Config "b": 20 pairs, 16 with ratio
    # 4 and 4 with ratio 1.
    return _result({
        "a": _constant(100.0, 50.0),
        "b": _config([100.0] * 20, [25.0] * 16 + [100.0] * 4),
    })

  @parameterized.named_parameters(
      # Equal weight: geomean(2, median_b = 4) = sqrt(8).
      (
          "median_equal_weight",
          "ESTIMATOR_MEDIAN_PAIRED_RATIO",
          "CONFIG_COMBINE_GEOMEAN_EQUAL_WEIGHT",
          math.sqrt(8.0),
      ),
      # geomean_b = 4 ** 0.8 = 2 ** 1.6, so geomean(2, 2 ** 1.6) = 2 ** 1.3.
      (
          "geomean_equal_weight",
          "ESTIMATOR_GEOMEAN_PAIRED_RATIO",
          "CONFIG_COMBINE_GEOMEAN_EQUAL_WEIGHT",
          2.0**1.3,
      ),
      # 30 pooled pairs: 4 at 1, 10 at 2, 16 at 4. The 15th and 16th smallest
      # are both 4.
      (
          "median_pooled",
          "ESTIMATOR_MEDIAN_PAIRED_RATIO",
          "CONFIG_COMBINE_POOLED_SAMPLES",
          4.0,
      ),
      # exp((10 ln 2 + 16 ln 4) / 30) = 2 ** (42 / 30).
      (
          "geomean_pooled",
          "ESTIMATOR_GEOMEAN_PAIRED_RATIO",
          "CONFIG_COMBINE_POOLED_SAMPLES",
          2.0 ** (42.0 / 30.0),
      ),
  )
  def test_speedup(self, estimator, combine, expected):
    policy = _policy(f"estimator: {estimator} config_combine: {combine}")

    record = scoring_lib.score(self._two_configs(), policy)

    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, expected)
    self.assertLessEqual(record.speedup_ci_low, record.speedup)
    self.assertGreaterEqual(record.speedup_ci_high, record.speedup)
    self.assertEqual(record.metrics["pairs"], 30)

  def test_equal_weight_matches_engine_gmean(self):
    result = _result({
        "a": _config([100.0] * 10, _JITTERED),
        "b": _config([80.0] * 12, [60.0 + (i % 3) for i in range(12)]),
    })
    item = result.item

    record = scoring_lib.score(result)

    engine = summarize_results_lib.aggregate_report(item)
    self.assertAlmostEqual(
        record.speedup, engine.gmean_speedup_over_reference, places=5
    )

  def test_score_from_ci_low(self):
    policy = _policy("score_from_ci_low: true")
    result = _result({"a": _config([100.0] * 10, _JITTERED)})

    record = scoring_lib.score(result, policy)

    self.assertEqual(record.speedup, record.speedup_ci_low)
    self.assertLess(record.speedup, record.metrics["point_speedup"])

  def test_score_from_ci_low_needs_an_interval(self):
    policy = _policy("score_from_ci_low: true samples { min_pairs: 3 }")
    result = _result({"a": _constant(100.0, 50.0, count=4)})

    record = scoring_lib.score(result, policy)

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_verdict_and_noise_band(self):
    record = scoring_lib.score(_result({"a": _config([100.0] * 10, _JITTERED)}))

    self.assertEqual(
        record.metrics["verdict"], summarize_results_lib.VERDICT_FASTER
    )
    self.assertBetween(record.metrics["noise_band"], 0.02, 0.10)

  def test_policy_noise_band(self):
    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}), _policy("noise_band: 0.05")
    )

    self.assertEqual(record.metrics["noise_band"], 0.05)

  @parameterized.named_parameters(
      # One device: no device times, so the recorded time counts, as before.
      dict(
          testcase_name="single_device",
          custom_us=50.0,
          devices={},
          expected=100.0 / 50.0,
      ),
      # A synchronized run over two devices records 60 us from the latest
      # device start. The slowest raw device time (80 us) holds the launch
      # skew, and before this rule it gave a speedup of 100 / 80.
      dict(
          testcase_name="synchronized_mesh",
          custom_us=60.0,
          devices={"0": 50.0, "1": 80.0},
          expected=100.0 / 60.0,
      ),
      # Without a recorded time, the slowest device time counts.
      dict(
          testcase_name="no_recorded_time",
          custom_us=None,
          devices={"0": 50.0, "1": 80.0},
          expected=100.0 / 80.0,
      ),
  )
  def test_sample_time(self, custom_us, devices, expected):
    config = _constant(100.0, 50.0)
    for sample in config.sample_execution_results:
      if custom_us is None:
        sample.ClearField("custom_execution_time")
      else:
        sample.custom_execution_time = custom_us
      sample.custom_device_execution_times.update(devices)

    record = scoring_lib.score(_result({"a": config}))

    self.assertAlmostEqual(record.speedup, expected, places=5)

  @parameterized.named_parameters(
      ("zero", 0.0),
      ("nan", math.nan),
      ("negative", -5.0),
  )
  def test_a_bad_device_time_makes_the_sample_invalid(self, bad_us):
    # The recorded time (60 us) does not hide a broken device time.
    config = _constant(100.0, 60.0)
    for sample in config.sample_execution_results:
      sample.custom_device_execution_times.update({"0": 50.0, "1": bad_us})

    record = scoring_lib.score(_result({"a": config}))

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertEqual(record.metrics["infra"], 1.0)


class BasisTest(absltest.TestCase):

  def test_optimized_basis(self):
    config = _config([100.0] * 10, [50.0] * 10, optimized=[75.0] * 10)

    record = scoring_lib.score(
        _result({"a": config}), _policy("basis: BASIS_OPTIMIZED")
    )

    self.assertAlmostEqual(record.speedup, 1.5)

  def test_optimized_basis_without_optimized_times(self):
    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}),
        _policy("basis: BASIS_OPTIMIZED"),
    )

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_baseline_record_basis_uses_the_cross_platform_ratio(self):
    record = scoring_lib.score(
        _baseline_result(ratio=1.4), _policy("basis: BASIS_BASELINE_RECORD")
    )

    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, 1.4)
    self.assertAlmostEqual(record.speedup_ci_low, 1.26)
    self.assertAlmostEqual(record.speedup_ci_high, 1.54)
    self.assertAlmostEqual(record.metrics["cross_platform_ratio"], 1.4)
    self.assertAlmostEqual(record.metrics["config/a/speedup"], 2.0)

  def test_baseline_record_normalization_must_match(self):
    result = _baseline_result()
    result.item.execution_report.cross_platform.normalization = (
        xloop_item_pb2.CROSS_NORMALIZATION_PER_CHIP
    )

    record = scoring_lib.score(result, _policy("basis: BASIS_BASELINE_RECORD"))

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_baseline_record_without_cross_platform_ratio(self):
    result = _baseline_result()
    result.item.execution_report.ClearField("cross_platform")

    record = scoring_lib.score(result, _policy("basis: BASIS_BASELINE_RECORD"))

    self.assertEqual(_keys(record), ["missing_config"])


class GateTest(parameterized.TestCase):

  def test_allclose_mismatch(self):
    config = _config([100.0] * 10, [50.0] * 10, matches=[True] * 9 + [False])

    record = scoring_lib.score(_result({"a": config}))

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["allclose"])
    self.assertNotIn("infra", record.metrics)
    self.assertFalse(record.HasField("speedup"))
    self.assertFalse(record.HasField("reward"))

  def test_allclose_unchecked_sample(self):
    config = _config([100.0] * 10, [50.0] * 10, matches=[True] * 9 + [None])

    record = scoring_lib.score(_result({"a": config}))

    self.assertEqual(_keys(record), ["allclose"])

  def test_allclose_off(self):
    config = _config([100.0] * 10, [50.0] * 10, matches=False)

    record = scoring_lib.score(
        _result({"a": config}), _policy("gates { allclose: false }")
    )

    self.assertTrue(record.passed)

  def test_max_ulp(self):
    result = _result({"a": _constant(100.0, 50.0)})
    custom = result.item.execution_results["a"].custom_role_result
    custom.outputs_ulp.max_ulp = 9

    passing = scoring_lib.score(result, _policy("gates { max_ulp: 9 }"))
    failing = scoring_lib.score(result, _policy("gates { max_ulp: 8 }"))

    self.assertTrue(passing.passed)
    self.assertEqual(_keys(failing), ["max_ulp"])
    self.assertEqual(passing.metrics["config/a/max_ulp"], 9)

  def test_max_ulp_without_report_is_not_gated(self):
    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}), _policy("gates { max_ulp: 1 }")
    )

    self.assertTrue(record.passed)

  def test_require_ulp_report_with_a_complete_report(self):
    result = _result({"a": _constant(100.0, 50.0)})
    ulp = result.item.execution_results["a"].custom_role_result.outputs_ulp
    ulp.status = xloop_item_pb2.UlpReport.STATUS_PARTIAL
    ulp.max_ulp = 0
    policy = _policy("gates { require_ulp_report: true }")

    partial = scoring_lib.score(result, policy)
    ulp.status = xloop_item_pb2.UlpReport.STATUS_OK
    complete = scoring_lib.score(result, policy)

    self.assertEqual(_keys(partial), ["require_ulp_report"])
    self.assertTrue(complete.passed)

  def test_require_ulp_report_is_no_measurement(self):
    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}),
        _policy("gates { require_ulp_report: true }"),
    )

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["require_ulp_report"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def _sqnr_result(self, **report: Any) -> xloop_item_pb2.KernelResult:
    result = _result({"a": _constant(100.0, 50.0)})
    custom = result.item.execution_results["a"].custom_role_result
    fields: dict[str, Any] = dict(
        status=xloop_item_pb2.SqnrReport.STATUS_OK,
        sqnr_status=_RoleResult.OUTPUTS_SQNR_STATUS_OK,
        passed=True,
        enforced=True,
        strict=True,
        min_db="40.0",
        sqnr_db=41.0,
    )
    fields.update(report)
    for name, value in fields.items():
      if value is None:
        custom.outputs_sqnr.ClearField(name)
      else:
        setattr(custom.outputs_sqnr, name, value)
    return result

  @parameterized.named_parameters(
      ("passed", {}, []),
      ("failed", {"passed": False}, ["min_sqnr_db"]),
      # A report made with other settings, or not measured, says nothing about
      # the candidate's outputs: the run has no measurement for the gate.
      ("report_only", {"enforced": False}, ["missing_config"]),
      ("over_a_byte_budget", {"budget_bytes": 64 << 20}, ["missing_config"]),
      ("not_strict", {"strict": False}, ["missing_config"]),
      ("another_floor", {"min_db": "30"}, ["missing_config"]),
      ("same_floor_as_text", {"min_db": "40"}, []),
      ("auto_floor", {"min_db": "auto"}, ["missing_config"]),
      (
          "error",
          {"status": xloop_item_pb2.SqnrReport.STATUS_ERROR},
          ["missing_config"],
      ),
  )
  def test_min_sqnr_db(self, report: dict[str, Any], keys: list[str]):
    record = scoring_lib.score(
        self._sqnr_result(**report), _policy("gates { min_sqnr_db: 40 }")
    )

    self.assertEqual(record.passed, not keys)
    self.assertEqual(_keys(record), keys)

  def test_an_unmeasured_sqnr_gate_gets_no_penalty(self):
    failed = scoring_lib.score(
        self._sqnr_result(passed=False), _policy("gates { min_sqnr_db: 40 }")
    )
    unmeasured = scoring_lib.score(
        self._sqnr_result(enforced=False), _policy("gates { min_sqnr_db: 40 }")
    )

    self.assertNotIn("infra", failed.metrics)
    self.assertEqual(unmeasured.metrics["infra"], 1.0)

  def test_min_sqnr_db_without_a_report_is_not_measured(self):
    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}),
        _policy("gates { min_sqnr_db: 40 }"),
    )
    self.assertEqual(_keys(record), ["missing_config"])
    self.assertIn("has no SQNR report", record.gate_failures[0])

  @parameterized.named_parameters(
      ("explicit", "min_sqnr_db: 40"), ("auto", "min_sqnr_db_auto: true")
  )
  def test_an_sqnr_gate_needs_a_reference_run(self, gate: str):
    with self.assertRaisesRegex(ValueError, "needs a reference run"):
      scoring_lib.check_policy(
          _policy(f"basis: BASIS_BASELINE_RECORD gates {{ {gate} }}")
      )

  def test_a_failed_report_names_its_first_reason(self):
    result = self._sqnr_result(passed=False)
    result.item.execution_results[
        "a"
    ].custom_role_result.outputs_sqnr.failed_reasons.append(
        "output: sqnr_db 30.00 < 40.00"
    )
    record = scoring_lib.score(result, _policy("gates { min_sqnr_db: 40 }"))
    self.assertIn("sqnr_db 30.00 < 40.00", record.gate_failures[0])

  @parameterized.named_parameters(
      ("auto_report", "auto", []),
      ("explicit_report", "40.0", ["missing_config"]),
  )
  def test_min_sqnr_db_auto(self, min_db: str, keys: list[str]):
    record = scoring_lib.score(
        self._sqnr_result(min_db=min_db),
        _policy("gates { min_sqnr_db_auto: true }"),
    )
    self.assertEqual(record.passed, not keys)
    self.assertEqual(_keys(record), keys)

  def test_both_sqnr_floors_are_refused(self):
    with self.assertRaisesRegex(ValueError, "both set the SQNR floor"):
      scoring_lib.check_policy(
          _policy("gates { min_sqnr_db: 40 min_sqnr_db_auto: true }")
      )

  @parameterized.named_parameters(
      ("per_chip", "CROSS_NORMALIZATION_PER_CHIP"),
      ("per_dollar", "CROSS_NORMALIZATION_PER_DOLLAR"),
  )
  def test_check_policy_rejects_unimplemented_normalization(self, name: str):
    with self.assertRaisesRegex(ValueError, f"{name} is not implemented"):
      scoring_lib.check_policy(_policy(f"cross_normalization: {name}"))

  @parameterized.named_parameters(
      ("none", "CROSS_NORMALIZATION_NONE"),
      ("unspecified", "CROSS_NORMALIZATION_UNSPECIFIED"),
  )
  def test_check_policy_accepts_no_normalization(self, name: str):
    scoring_lib.check_policy(_policy(f"cross_normalization: {name}"))

  @parameterized.named_parameters(("zero", "0"), ("negative", "-3"))
  def test_a_floor_must_be_positive(self, value: str):
    with self.assertRaisesRegex(ValueError, "finite and positive"):
      scoring_lib.check_policy(_policy(f"gates {{ min_sqnr_db: {value} }}"))

  @parameterized.named_parameters(
      ("one_core", ["/device:TPU:0"], 0, True),
      ("two_cores", ["/device:TPU:0", "/device:TPU:1"], 0, False),
      ("megacore", ["TPU:0+TPU:1"], 0, False),
      ("no_list_on_one_core_chip", [], 1, True),
      ("no_list_on_two_core_chip", [], 2, False),
  )
  def test_single_core(self, cores, device_scope, passes):
    result = _result({"a": _constant(100.0, 50.0)})
    config = result.item.execution_results["a"]
    config.custom_role_result.active_tensor_cores.extend(cores)
    config.environment.device_scope = device_scope

    record = scoring_lib.score(result, _policy("gates { single_core: true }"))

    self.assertEqual(record.passed, passes)
    self.assertEqual(_keys(record), [] if passes else ["single_core"])

  def test_single_core_skips_multi_device_configs(self):
    result = _result({"a": _constant(100.0, 50.0)})
    result.item.input_generation_configs["a"].mesh.axes.add(name="x", size=4)
    custom = result.item.execution_results["a"].custom_role_result
    custom.active_tensor_cores.extend(["TPU:0", "TPU:1", "TPU:2", "TPU:3"])

    record = scoring_lib.score(result, _policy("gates { single_core: true }"))

    self.assertTrue(record.passed)

  def test_single_core_counts_an_unset_axis_as_one_device(self):
    # The worker runs this mesh on two devices, as `mesh_device_count` says.
    result = _result({"a": _constant(100.0, 50.0)})
    mesh = result.item.input_generation_configs["a"].mesh
    mesh.axes.add(name="unset")
    mesh.axes.add(name="x", size=2)
    custom = result.item.execution_results["a"].custom_role_result
    custom.active_tensor_cores.extend(["TPU:0", "TPU:1"])

    record = scoring_lib.score(result, _policy("gates { single_core: true }"))

    self.assertTrue(record.passed)


class BaselineGateTest(parameterized.TestCase):

  _BASIS = "basis: BASIS_BASELINE_RECORD "

  def test_honest_candidate_passes(self):
    record = scoring_lib.score(_baseline_result(), _policy(self._BASIS))

    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, 1.4)

  def _without_reference_role(
      self, custom_times: list[float] | None = None
  ) -> xloop_item_pb2.KernelResult:
    """A result as the engine writes it for this basis: no reference role."""
    result = _baseline_result()
    config = result.item.execution_results["a"]
    config.ClearField("reference_role_result")
    config.ClearField("sample_execution_results")
    for time_us in [50.0] * 10 if custom_times is None else custom_times:
      config.sample_execution_results.add(custom_execution_time=time_us)
    return result

  def test_a_result_without_a_reference_role_passes(self):
    record = scoring_lib.score(
        self._without_reference_role(), _policy(self._BASIS)
    )

    self.assertTrue(record.passed, record.gate_failures)
    self.assertAlmostEqual(record.speedup, 1.4)
    self.assertEqual(record.metrics["config/a/gates_passed"], 1.0)
    self.assertNotIn("config/a/speedup", record.metrics)

  def test_without_a_reference_role_few_custom_samples_are_not_measured(self):
    record = scoring_lib.score(
        self._without_reference_role([50.0] * 5), _policy(self._BASIS)
    )

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertIn("5 usable custom samples", record.gate_failures[0])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_without_a_reference_role_the_custom_timing_is_still_gated(self):
    result = self._without_reference_role()
    custom = result.item.execution_results["a"].custom_role_result
    custom.timing_source = _RoleResult.TIMING_SOURCE_WALL_CLOCK

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertEqual(_keys(record), ["timing_invalid"])

  def test_without_a_reference_role_a_failed_comparison_still_fails(self):
    result = self._without_reference_role()
    sample = result.item.execution_results["a"].sample_execution_results[0]
    sample.custom_outputs_match_reference = False

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertEqual(_keys(record), ["allclose"])

  def test_without_a_reference_role_a_golden_mismatch_fails(self):
    result = self._without_reference_role()
    custom = result.item.execution_results["a"].custom_role_result
    custom.golden_compare.outputs_match = False

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertEqual(_keys(record), ["golden_mismatch"])
    self.assertNotIn("infra", record.metrics)

  def test_without_a_reference_role_no_golden_comparison_is_not_measured(self):
    result = self._without_reference_role()
    custom = result.item.execution_results["a"].custom_role_result
    custom.ClearField("golden_compare")

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["missing_config"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_golden_gates_need_the_baseline_basis(self):
    result = _baseline_result(candidate_error=1.0, outputs_match=False)

    record = scoring_lib.score(result)

    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, 2.0)

  def test_golden_mismatch(self):
    record = scoring_lib.score(
        _baseline_result(outputs_match=False), _policy(self._BASIS)
    )

    self.assertEqual(_keys(record), ["golden_mismatch"])
    self.assertNotIn("infra", record.metrics)

  def test_input_digest_mismatch(self):
    record = scoring_lib.score(
        _baseline_result(digest_match=False), _policy(self._BASIS)
    )

    self.assertEqual(_keys(record), ["input_digest"])

  @parameterized.named_parameters(
      # Default k = 2: 2e-3 <= 2 * 1e-3 passes, 2.1e-3 fails.
      ("at_limit", 2e-3, 1e-3, "", True),
      ("above_limit", 2.1e-3, 1e-3, "", False),
      (
          "policy_ratio",
          1.5e-3,
          1e-3,
          "gates { golden_error_ratio_max: 1.0 }",
          False,
      ),
      ("floor", 2.5e-3, 1e-3, "gates { golden_error_abs_floor: 1e-3 }", True),
      ("zero_baseline_exact", 0.0, 0.0, "", True),
      ("zero_baseline_inexact", 1e-9, 0.0, "", False),
      ("nan_candidate", math.nan, 1e-3, "", False),
      ("inf_candidate", math.inf, 1e-3, "", False),
  )
  def test_golden_error_ratio(
      self, candidate_error, baseline_error, policy_text, passes
  ):
    result = _baseline_result(candidate_error, baseline_error)

    record = scoring_lib.score(result, _policy(self._BASIS + policy_text))

    self.assertEqual(record.passed, passes)
    self.assertEqual(_keys(record), [] if passes else ["golden_error_ratio"])

  @parameterized.named_parameters(
      ("both_inf", math.inf, math.inf),
      ("both_nan", math.nan, math.nan),
      ("finite_candidate", 1e-3, math.inf),
  )
  def test_a_nonfinite_baseline_error_is_no_measurement(
      self, candidate_error, baseline_error
  ):
    # Even a result that blames the candidate: the reference is broken.
    result = _baseline_result(candidate_error, baseline_error)
    result.blame = _KernelResult.BLAME_CANDIDATE

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["reference_golden_error_nonfinite"])
    self.assertEqual(record.metrics["infra"], 1.0)
    self.assertFalse(record.HasField("reward"))

  def test_missing_oracle_error_is_no_measurement(self):
    result = _baseline_result()
    custom = result.item.execution_results["a"].custom_role_result
    custom.ClearField("oracle_error")

    record = scoring_lib.score(result, _policy(self._BASIS))

    self.assertEqual(_keys(record), ["missing_config"])
    self.assertEqual(record.metrics["infra"], 1.0)


class TimingTest(absltest.TestCase):

  def test_nan_samples_are_dropped_up_to_the_cap(self):
    # 1 NaN in 11 samples is under the 10% cap and leaves 10 pairs.
    config = _config([100.0] * 11, [50.0] * 10 + [math.nan])

    record = scoring_lib.score(_result({"a": config}))

    self.assertTrue(record.passed)
    self.assertEqual(record.metrics["pairs"], 10)

  def test_too_many_nan_samples(self):
    config = _config([100.0] * 12, [50.0] * 10 + [math.nan] * 2)

    record = scoring_lib.score(_result({"a": config}))

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertEqual(record.metrics["infra"], 1.0)

  def test_too_few_pairs(self):
    record = scoring_lib.score(_result({"a": _constant(100.0, 50.0, count=9)}))

    self.assertEqual(_keys(record), ["timing_invalid"])

  def test_invalid_timing_source(self):
    config = _constant(100.0, 50.0)
    config.custom_role_result.timing_source = _RoleResult.TIMING_SOURCE_INVALID
    config.error_message = "separator count mismatch"

    record = scoring_lib.score(_result({"a": config}))

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertIn("separator count mismatch", record.gate_failures[0])

  def test_role_without_a_timing_source(self):
    config = _constant(100.0, 50.0)
    config.ClearField("reference_role_result")

    record = scoring_lib.score(_result({"a": config}))

    self.assertEqual(_keys(record), ["timing_invalid"])
    self.assertIn("TIMING_SOURCE_UNSPECIFIED", record.gate_failures[0])

  def test_wall_clock_timing_is_not_scored(self):
    wall = _config(
        [100.0] * 10,
        [50.0] * 10,
        timing_source=_RoleResult.TIMING_SOURCE_WALL_CLOCK,
    )

    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0), "b": wall})
    )

    # One failure for the reference role and one for the candidate role.
    self.assertEqual(_keys(record), ["timing_invalid", "timing_invalid"])
    self.assertIn("'b' reference", record.gate_failures[0])

  def test_failed_config(self):
    config = xloop_item_pb2.ExecutionResult(
        execution_status=xloop_item_pb2.CodeStatus.COMPILE_ERROR
    )

    record = scoring_lib.score(
        _result({"a": config}),
        _policy("gates { require_ulp_report: true single_core: true }"),
    )

    self.assertEqual(_keys(record), ["execution"])
    self.assertIn("COMPILE_ERROR", record.gate_failures[0])
    self.assertEqual(record.metrics["infra"], 1.0)
    self.assertFalse(record.HasField("reward"))

  def test_missing_config(self):
    result = _result({"a": _constant(100.0, 50.0)})
    result.request.configs.add(name="a")
    result.request.configs.add(name="b")

    record = scoring_lib.score(result)

    self.assertEqual(_keys(record), ["missing_config"])
    self.assertEqual(record.metrics["infra"], 1.0)


class BlameTest(absltest.TestCase):

  _PENALTY = _policy(
      "failure { speedup_on_failure: 0.0 reward_on_failure: -1 }"
  )

  def test_infra_blame_gives_no_score(self):
    result = _result(
        {"a": _constant(100.0, 50.0)}, blame=_KernelResult.BLAME_INFRA
    )

    record = scoring_lib.score(result, self._PENALTY)

    self.assertFalse(record.passed)
    self.assertEqual(record.metrics["infra"], 1.0)
    self.assertEmpty(record.gate_failures)
    self.assertFalse(record.HasField("speedup"))
    self.assertFalse(record.HasField("reward"))

  def test_candidate_blame_gets_the_penalty(self):
    result = _result(
        {"a": _constant(100.0, 50.0)}, blame=_KernelResult.BLAME_CANDIDATE
    )

    record = scoring_lib.score(result, self._PENALTY)

    self.assertFalse(record.passed)
    self.assertEqual(record.speedup, 0.0)
    self.assertEqual(record.reward, -1.0)
    self.assertNotIn("infra", record.metrics)

  def test_execution_failure_follows_candidate_blame(self):
    config = _constant(100.0, 50.0)
    config.execution_status = xloop_item_pb2.CodeStatus.EXECUTE_ERROR
    result = _result({"a": config}, blame=_KernelResult.BLAME_CANDIDATE)

    record = scoring_lib.score(result, self._PENALTY)

    self.assertEqual(_keys(record), ["execution"])
    self.assertEqual(record.reward, -1.0)
    self.assertNotIn("infra", record.metrics)

  def test_timing_invalid_follows_blame(self):
    config = _constant(100.0, 50.0)
    config.custom_role_result.timing_source = _RoleResult.TIMING_SOURCE_INVALID

    candidate = scoring_lib.score(
        _result({"a": config}, blame=_KernelResult.BLAME_CANDIDATE),
        self._PENALTY,
    )
    unblamed = scoring_lib.score(_result({"a": config}), self._PENALTY)

    self.assertEqual(candidate.reward, -1.0)
    self.assertEqual(_keys(unblamed), ["timing_invalid"])
    self.assertEqual(unblamed.metrics["infra"], 1.0)
    self.assertFalse(unblamed.HasField("reward"))

  def test_missing_config_follows_blame(self):
    result = _result(
        {"a": _constant(100.0, 50.0)}, blame=_KernelResult.BLAME_CANDIDATE
    )
    result.request.configs.add(name="a")
    result.request.configs.add(name="b")

    record = scoring_lib.score(result, self._PENALTY)

    self.assertEqual(_keys(record), ["missing_config"])
    self.assertEqual(record.reward, -1.0)
    self.assertNotIn("infra", record.metrics)

  def test_correctness_failure_without_blame_gets_the_penalty(self):
    config = _config([100.0] * 10, [50.0] * 10, matches=False)

    record = scoring_lib.score(_result({"a": config}), self._PENALTY)

    self.assertEqual(record.reward, -1.0)

  def test_formal_failure_without_blame_gets_the_penalty(self):
    # No check sets the formal gate yet, so the test adds its failure where
    # the correctness gates run. Replace this mock with a real input once a
    # formal check reports through this key.
    self.enter_context(
        mock.patch.object(
            scoring_lib,
            "_correctness_failures",
            autospec=True,
            return_value=[f"{scoring_lib.GATE_FORMAL}: config 'a' finding"],
        )
    )

    record = scoring_lib.score(
        _result({"a": _constant(100.0, 50.0)}), self._PENALTY
    )

    self.assertFalse(record.passed)
    self.assertEqual(_keys(record), ["formal"])
    self.assertEqual(record.reward, -1.0)
    self.assertNotIn("infra", record.metrics)

  def test_neutral_failure_leaves_speedup_and_reward_unset(self):
    result = _result(
        {"a": _constant(100.0, 50.0)}, blame=_KernelResult.BLAME_CANDIDATE
    )

    record = scoring_lib.score(result)

    self.assertFalse(record.passed)
    self.assertFalse(record.HasField("speedup"))
    self.assertFalse(record.HasField("reward"))

  def test_integrity_findings_are_counted(self):
    result = _result({"a": _constant(100.0, 50.0)})
    result.integrity_findings.extend(["one", "two"])

    record = scoring_lib.score(result)

    self.assertEqual(record.metrics["integrity_findings"], 2)


class ReportOnlyTest(absltest.TestCase):

  def test_report_only_config_never_changes_the_score(self):
    wrong = _config([100.0] * 10, [10.0] * 10, matches=False)
    result = _result(
        {"a": _constant(100.0, 50.0), "held_out": wrong},
        report_only=["held_out"],
    )

    record = scoring_lib.score(result)

    self.assertTrue(record.passed)
    self.assertAlmostEqual(record.speedup, 2.0)
    self.assertEqual(record.metrics["pairs"], 10)
    self.assertEqual(record.metrics["config/held_out/report_only"], 1.0)
    self.assertEqual(record.metrics["config/held_out/gates_passed"], 0.0)
    self.assertEqual(record.metrics["config/held_out/allclose"], 0.0)
    self.assertAlmostEqual(record.metrics["config/held_out/speedup"], 10.0)
    self.assertEqual(record.metrics["config/a/report_only"], 0.0)

  def test_missing_report_only_config_is_ignored(self):
    result = _result({"a": _constant(100.0, 50.0)})
    result.request.configs.add(name="a")
    result.request.configs.add(
        name="b", role=xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY
    )

    record = scoring_lib.score(result)

    self.assertTrue(record.passed)


class RewardPolicyTest(absltest.TestCase):

  def test_headroom_log(self):
    policy = _policy("""
        config_targets { key: "a" value: 2.0 }
        reward { formula: "headroom_log" params { key: "c" value: 2.0 } }
    """)

    record = scoring_lib.score(_result({"a": _constant(100.0, 50.0)}), policy)

    # ln(2) / ln(2 * 2) = 0.5.
    self.assertAlmostEqual(record.reward, 0.5)
    self.assertAlmostEqual(record.metrics["headroom_score"], 0.5)
    self.assertEqual(record.metrics["target"], 2.0)
    self.assertEqual(record.metrics["is_fast"], 1.0)

  def test_provisional_target(self):
    policy = _policy("""
        config_targets { key: "a" value: 2.0 }
        reward {
          formula: "headroom_log"
          params { key: "provisional_target" value: 8.0 }
        }
    """)
    result = _result({"a": _constant(100.0, 50.0), "b": _constant(100.0, 50.0)})

    record = scoring_lib.score(result, policy)

    # P = sqrt(2 * 8) = 4, so ln(2) / ln(8) = 1 / 3.
    self.assertAlmostEqual(record.metrics["target"], 4.0)
    self.assertAlmostEqual(record.reward, 1.0 / 3.0)
    self.assertEqual(record.metrics["is_fast"], 0.0)

  def test_missing_target_is_no_measurement(self):
    policy = _policy('reward { formula: "headroom_log" }')

    record = scoring_lib.score(_result({"a": _constant(100.0, 50.0)}), policy)

    self.assertEqual(_keys(record), ["missing_config"])
    self.assertFalse(record.HasField("reward"))

  def test_failure_reward_with_targets(self):
    policy = _policy("""
        config_targets { key: "a" value: 2.0 }
        failure { reward_on_failure: 0.0 }
        reward { formula: "headroom_log" }
    """)
    config = _config([100.0] * 10, [50.0] * 10, matches=False)

    record = scoring_lib.score(_result({"a": config}), policy)

    self.assertEqual(record.reward, 0.0)
    self.assertEqual(record.metrics["headroom_score"], 0.0)
    self.assertEqual(record.metrics["is_fast"], 0.0)


class PolicyLoadingTest(parameterized.TestCase):

  def test_load_policy_from_bytes_and_path(self):
    text = b'name: "x" estimator: ESTIMATOR_GEOMEAN_PAIRED_RATIO'
    path = self.create_tempfile(content=text.decode()).full_path

    from_bytes = scoring_lib.load_policy(text)
    from_path = scoring_lib.load_policy(path)

    self.assertEqual(from_bytes, from_path)
    self.assertEqual(
        from_path.estimator, _Policy.ESTIMATOR_GEOMEAN_PAIRED_RATIO
    )

  @parameterized.named_parameters(
      ("schema", 'schema: "scoring_policy.v2"', "schema"),
      ("estimator", "estimator: 7", "estimator"),
      ("target", 'config_targets { key: "a" value: -1 }', "config target"),
      ("noise_band", "noise_band: 1.5", "noise_band"),
      ("min_pairs", "samples { min_pairs: 0 }", "min_pairs"),
      (
          "ratio",
          "gates { golden_error_ratio_max: 0 }",
          "golden_error_ratio_max",
      ),
      (
          "floor",
          "gates { golden_error_abs_floor: -1 }",
          "golden_error_abs_floor",
      ),
      (
          "normalization",
          "cross_normalization: 9",
          "cross_normalization",
      ),
      ("formula", 'reward { formula: "linear" }', "unknown reward formula"),
  )
  def test_rejects_invalid_policy(self, text, message):
    with self.assertRaisesRegex(ValueError, message):
      scoring_lib.score(_result({"a": _constant(100.0, 50.0)}), _policy(text))


class ScoreJsonTest(absltest.TestCase):

  def test_matches_proto_api(self):
    result = _result({"a": _config([100.0] * 10, _JITTERED)})
    as_json = json_format.MessageToDict(
        result, preserving_proto_field_name=True
    )

    record = scoring_lib.score_json(as_json, b'name: "json"')

    expected = scoring_lib.score(result, _policy('name: "json"'))
    self.assertEqual(
        record,
        json_format.MessageToDict(expected, preserving_proto_field_name=True),
    )
    self.assertTrue(record["passed"])

  def test_rejects_unknown_fields(self):
    with self.assertRaises(json_format.ParseError):
      scoring_lib.score_json({"not_a_field": 1})

  def test_reads_the_earlier_not_comparable_sqnr_status(self):
    # Earlier engines wrote OUTPUTS_SQNR_STATUS_NOT_COMPARABLE (6) for a
    # candidate whose outputs had another structure. Such a record parses, and
    # its verdict does not change.
    result = _result({"a": _config([100.0] * 10, [50.0] * 10, matches=False)})
    as_json = json_format.MessageToDict(
        result, preserving_proto_field_name=True
    )
    expected = scoring_lib.score_json(as_json)
    custom = as_json["item"]["execution_results"]["a"]["custom_role_result"]
    custom["outputs_sqnr_status"] = "OUTPUTS_SQNR_STATUS_NOT_COMPARABLE"
    as_json_by_number = json_format.MessageToDict(
        result, preserving_proto_field_name=True
    )
    as_json_by_number["item"]["execution_results"]["a"]["custom_role_result"][
        "outputs_sqnr_status"
    ] = 6

    for record in (
        scoring_lib.score_json(as_json),
        scoring_lib.score_json(as_json_by_number),
    ):
      self.assertEqual(record, expected)
      self.assertFalse(record["passed"])


_ORACLE_DEVICE = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_F32_HIGHEST
_ORACLE_CPU = xloop_item_pb2.OracleDevice.ORACLE_DEVICE_CPU_F64


class RelativeSqnrGateTest(parameterized.TestCase):

  def _drop_result(
      self, reference_db: float | None, custom_db: float | None
  ) -> _KernelResult:
    """A result whose roles have these SQNRs against the float64 oracle."""
    result = _result({"a": _constant(100.0, 50.0)})
    config = result.item.execution_results["a"]
    if reference_db is not None:
      config.reference_role_result.oracle_error.sqnr_db = reference_db
    if custom_db is not None:
      config.custom_role_result.oracle_error.sqnr_db = custom_db
    return result

  @parameterized.named_parameters(
      ("same", 60.0, 60.0, []),
      ("within_the_drop", 60.0, 59.5, []),
      ("above_the_reference", 60.0, 80.0, []),
      # A candidate 11 dB more accurate than a lossy reference against a
      # float64 oracle: the drop is negative, so the gate passes where an
      # absolute floor measured against the reference may fail it.
      ("more_accurate_than_a_lossy_reference", 42.48, 53.72, []),
      ("below_the_drop", 60.0, 58.9, ["sqnr_drop_vs_reference"]),
      ("nan_candidate", 60.0, math.nan, ["sqnr_drop_vs_reference"]),
      ("no_candidate_sqnr", 60.0, None, ["missing_config"]),
      ("no_reference_sqnr", None, 60.0, ["missing_config"]),
      ("nan_reference", math.nan, 60.0, ["reference_golden_error_nonfinite"]),
      # A reference with a non-finite error against the oracle is broken too:
      # without this check, every candidate SQNR would pass the bound.
      (
          "minus_inf_reference",
          -math.inf,
          60.0,
          ["reference_golden_error_nonfinite"],
      ),
      (
          "minus_inf_reference_and_candidate",
          -math.inf,
          -math.inf,
          ["reference_golden_error_nonfinite"],
      ),
      # A reference that matches the oracle exactly allows no drop at all.
      ("exact_reference", math.inf, 60.0, ["sqnr_drop_vs_reference"]),
      ("both_exact", math.inf, math.inf, []),
  )
  def test_gate(
      self,
      reference_db: float | None,
      custom_db: float | None,
      keys: list[str],
  ):
    record = scoring_lib.score(
        self._drop_result(reference_db, custom_db),
        _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }"),
    )

    self.assertEqual(_keys(record), keys)
    self.assertEqual(record.passed, not keys)

  def test_no_gate_ignores_the_oracle_errors(self):
    record = scoring_lib.score(self._drop_result(60.0, 10.0))

    self.assertTrue(record.passed)

  @parameterized.named_parameters(
      ("both_exact", None, None, []),
      ("exact_reference", None, 40.0, ["sqnr_drop_vs_reference"]),
      ("exact_candidate", 60.0, None, []),
  )
  def test_an_exact_match_without_an_sqnr_counts_as_infinite(
      self,
      reference_db: float | None,
      custom_db: float | None,
      keys: list[str],
  ):
    # `baseline_lib.oracle_error` sets no SQNR when a role matches the oracle
    # exactly, for example an f32 reference against itself on the device.
    result = self._drop_result(reference_db, custom_db)
    config = result.item.execution_results["a"]
    for role, db in (
        (config.reference_role_result, reference_db),
        (config.custom_role_result, custom_db),
    ):
      role.oracle_error.max_abs = 0.0 if db is None else 1e-3

    record = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )

    self.assertEqual(_keys(record), keys)

  def test_an_oracle_error_without_max_abs_is_not_an_exact_match(self):
    # For example a partial `kernel_result.json`: proto3 reads an unset
    # `max_abs` as 0, which must not count as an exact match.
    result = self._drop_result(60.0, None)
    custom = result.item.execution_results["a"].custom_role_result
    custom.oracle_error.oracle = "float64-reference"

    record = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )

    self.assertEqual(_keys(record), ["missing_config"])

  def test_a_missing_sqnr_cites_the_oracle_note(self):
    result = self._drop_result(60.0, None)
    note = "oracle not measured: ValueError: x"
    custom = result.item.execution_results["a"].custom_role_result
    custom.timing_notes.extend(["another note", note])

    record = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )

    self.assertEqual(_keys(record), ["missing_config"])
    self.assertIn(f"({note})", record.gate_failures[0])
    self.assertNotIn("another note", record.gate_failures[0])

  def test_a_missing_measurement_is_not_a_penalty(self):
    record = scoring_lib.score(
        self._drop_result(None, 60.0),
        _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }"),
    )

    self.assertEqual(record.metrics["infra"], 1.0)

  def test_a_planted_scale_fails_the_relative_gate(self):
    # A candidate that scales the outputs by 1.004 is about 48 dB from the
    # oracle. That clears a 40 dB absolute floor, but it is far below an f32
    # reference, so the relative gate fails it.
    rng = np.random.default_rng(0)
    exact = rng.standard_normal(4096)
    oracle = {0: [exact]}
    reference_error, _ = baseline_lib.oracle_error(
        {0: [exact.astype(np.float32)]}, oracle
    )
    planted_error, _ = baseline_lib.oracle_error(
        {0: [(exact * 1.004).astype(np.float32)]}, oracle
    )
    self.assertIsNotNone(reference_error)
    self.assertIsNotNone(planted_error)
    self.assertBetween(planted_error.sqnr_db, 47.0, 49.0)
    self.assertGreater(reference_error.sqnr_db, 100.0)
    result = self._drop_result(reference_error.sqnr_db, planted_error.sqnr_db)

    record = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )

    self.assertEqual(_keys(record), ["sqnr_drop_vs_reference"])
    self.assertFalse(record.passed)

  @parameterized.named_parameters(
      ("other_device", "float64-reference", _ORACLE_CPU, _ORACLE_DEVICE),
      (
          "other_oracle",
          "float32-highest-oracle-code",
          _ORACLE_DEVICE,
          _ORACLE_DEVICE,
      ),
  )
  def test_the_roles_must_share_one_oracle(
      self,
      custom_oracle: str,
      custom_device: xloop_item_pb2.OracleDevice,
      reference_device: xloop_item_pb2.OracleDevice,
  ):
    result = self._drop_result(60.0, 60.0)
    config = result.item.execution_results["a"]
    config.reference_role_result.oracle_error.oracle = (
        "float32-highest-reference"
    )
    config.reference_role_result.oracle_error.device = reference_device
    config.custom_role_result.oracle_error.oracle = custom_oracle
    config.custom_role_result.oracle_error.device = custom_device

    gated = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )
    ungated = scoring_lib.score(result)

    self.assertEqual(_keys(gated), ["sqnr_drop_vs_reference"])
    self.assertIn("different oracles", "\n".join(gated.gate_failures))
    # Without the gate, the oracle errors stay information only.
    self.assertTrue(ungated.passed)

  def test_one_device_oracle_for_both_roles_passes(self):
    result = self._drop_result(30.0, 29.5)
    config = result.item.execution_results["a"]
    for role in (config.reference_role_result, config.custom_role_result):
      role.oracle_error.oracle = "float32-highest-reference"
      role.oracle_error.device = _ORACLE_DEVICE

    record = scoring_lib.score(
        result, _policy("gates { max_sqnr_drop_db_vs_reference: 1.0 }")
    )

    self.assertTrue(record.passed, record.gate_failures)

  @parameterized.named_parameters(
      ("negative", "-1"), ("infinite", "inf"), ("nan", "nan")
  )
  def test_a_bad_drop_is_refused(self, drop: str):
    with self.assertRaisesRegex(ValueError, "max_sqnr_drop_db_vs_reference"):
      scoring_lib.check_policy(
          _policy(f"gates {{ max_sqnr_drop_db_vs_reference: {drop} }}")
      )

  def test_the_gate_needs_a_reference_run(self):
    with self.assertRaisesRegex(ValueError, "needs a reference run"):
      scoring_lib.check_policy(
          _policy(
              "basis: BASIS_BASELINE_RECORD"
              " gates { max_sqnr_drop_db_vs_reference: 1.0 }"
          )
      )


class ChipNoiseBandTest(parameterized.TestCase):

  def _result_on(
      self, device_kind: str = "", accelerator: str = ""
  ) -> _KernelResult:
    """A 1.05x result with no spread, measured on the named chip."""
    result = _result({"a": _constant(105.0, 100.0, count=20)})
    if device_kind:
      result.item.execution_results["a"].environment.device_kind = device_kind
    if accelerator:
      result.request.accelerator = accelerator
    return result

  @parameterized.named_parameters(
      # The engine band of 2% holds on a v6e chip, so 1.05x is faster.
      ("v6e", "TPU v6 lite", "", 0.02, summarize_results_lib.VERDICT_FASTER),
      # A TPU7x A/A run reached 1.08x, so 1.05x is within the noise there.
      ("tpu7x", "TPU7x", "", 0.08, summarize_results_lib.VERDICT_NO_CHANGE),
      (
          "tpu7x_from_the_request",
          "",
          "tpu7x",
          0.08,
          summarize_results_lib.VERDICT_NO_CHANGE,
      ),
      ("unknown_chip", "", "", 0.02, summarize_results_lib.VERDICT_FASTER),
  )
  def test_band_of_the_chip(
      self, device_kind: str, accelerator: str, band: float, verdict: int
  ):
    record = scoring_lib.score(self._result_on(device_kind, accelerator))

    self.assertAlmostEqual(record.metrics["noise_band"], band)
    self.assertEqual(record.metrics["verdict"], verdict)

  def test_the_policy_sets_the_band_of_a_chip(self):
    record = scoring_lib.score(
        self._result_on("TPU7x"),
        _policy('chip_noise_bands { key: "tpu7x" value: 0.03 }'),
    )

    self.assertAlmostEqual(record.metrics["noise_band"], 0.03)
    self.assertEqual(
        record.metrics["verdict"], summarize_results_lib.VERDICT_FASTER
    )

  def test_the_chip_band_is_a_floor_under_the_policy_band(self):
    record = scoring_lib.score(
        self._result_on("TPU7x"), _policy("noise_band: 0.02")
    )

    self.assertAlmostEqual(record.metrics["noise_band"], 0.08)

  @parameterized.named_parameters(("negative", -0.1), ("one", 1.0))
  def test_a_bad_chip_band_is_refused(self, band: float):
    with self.assertRaisesRegex(ValueError, "chip_noise_bands"):
      scoring_lib.check_policy(
          _policy(f'chip_noise_bands {{ key: "v6e" value: {band} }}')
      )


# A result that the engine wrote before the oracle, chip band and slice shape
# fields existed: a CPU run of one item, scored by the neutral policy.
_RESULT_BEFORE_ORACLE = os.path.join(
    os.path.dirname(__file__), "testdata", "kernel_result_before_oracle.json"
)


class StoredResultTest(absltest.TestCase):

  def test_a_result_from_before_the_new_fields_parses_strictly(self):
    with open(_RESULT_BEFORE_ORACLE, encoding="utf-8") as f:
      stored = json.load(f)

    result = json_format.ParseDict(
        stored, _KernelResult(), ignore_unknown_fields=False
    )

    self.assertFalse(result.item.HasField("oracle_code"))
    self.assertFalse(result.item.HasField("oracle_device"))
    self.assertFalse(result.request.HasField("slice_shape"))
    for config in result.item.execution_results.values():
      for role in (config.reference_role_result, config.custom_role_result):
        self.assertFalse(role.oracle_error.HasField("device"))
    self.assertEqual(
        result.item.execution_report.verdict,
        summarize_results_lib.VERDICT_NO_CHANGE,
    )

  def test_a_result_from_before_the_new_fields_scores_the_same(self):
    with open(_RESULT_BEFORE_ORACLE, encoding="utf-8") as f:
      stored = json.load(f)
    recorded = stored.pop("score")

    self.assertEqual(scoring_lib.score_json(stored), recorded)


class GateKeyTest(absltest.TestCase):

  def test_every_failure_uses_a_known_key(self):
    config = _config([100.0] * 10, [50.0] * 10, matches=False)
    config.custom_role_result.active_tensor_cores.extend(["TPU:0", "TPU:1"])
    config.custom_role_result.outputs_ulp.max_ulp = 100
    result = _baseline_result(candidate_error=1.0, outputs_match=False)
    result.item.execution_results["a"].CopyFrom(config)

    record = scoring_lib.score(
        result,
        _policy(
            "basis: BASIS_BASELINE_RECORD"
            " gates { single_core: true max_ulp: 1 }"
        ),
    )

    self.assertNotEmpty(record.gate_failures)
    for key in _keys(record):
      self.assertIn(key, scoring_lib.GATE_KEYS)


class ImportTest(absltest.TestCase):

  def test_import_loads_no_ml_framework(self):
    # Graders import the library where no framework is installed. This test
    # imports only the library, its engine modules and the test tools, so a
    # framework in `sys.modules` came from one of them.
    loaded = [name for name in ("jax", "torch") if name in sys.modules]

    self.assertEmpty(loaded)


if __name__ == "__main__":
  absltest.main()
