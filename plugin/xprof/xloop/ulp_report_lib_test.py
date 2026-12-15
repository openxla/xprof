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
"""Unit tests for the ULP report."""

import json
from typing import Any
from unittest import mock
import warnings

from absl.testing import absltest
import ml_dtypes
import numpy as np

from xprof.xloop import compare_lib
from xprof.xloop import ulp_report_lib


def _bf16(values: object) -> np.ndarray:
  return np.asarray(values, dtype=np.float32).astype(ml_dtypes.bfloat16)


class CompareOutputsTest(absltest.TestCase):

  def test_identical_outputs_are_bit_identical(self):
    leaf = _bf16([1.0, -2.5, 3.0])
    report = ulp_report_lib.compare_outputs([[leaf]], [[leaf.copy()]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["max_ulp"], 0)
    self.assertEqual(report["median_ulp"], 0.0)
    self.assertTrue(report["bit_identical"])
    self.assertTrue(report["within_contract"])
    self.assertNotIn("worst_index", report)
    self.assertFalse(report["truncated"])
    self.assertEqual(report["measured_on"], "host")
    json.dumps(report, allow_nan=False)

  def test_one_ulp_off_reports_the_worst_element(self):
    reference = _bf16([1.0, 2.0, 4.0, 8.0])
    candidate = reference.copy()
    # The next bfloat16 above 4.0.
    candidate[2] = _bf16([4.03125])[0]
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["max_ulp"], 1)
    self.assertEqual(report["median_ulp"], 0.0)
    self.assertEqual(report["contract_ulp"], 2)
    self.assertEqual(report["dtype"], "bfloat16")
    self.assertTrue(report["within_contract"])
    self.assertFalse(report["bit_identical"])
    self.assertEqual(report["worst_sample"], 0)
    self.assertEqual(report["worst_leaf"], 0)
    self.assertEqual(report["worst_index"], [2])
    self.assertEqual(report["worst_reference_value"], 4.0)
    self.assertEqual(report["worst_output_value"], 4.03125)
    self.assertEqual(
        report["histogram"],
        {
            "0": 3,
            "1": 1,
            "2": 0,
            "3-4": 0,
            "5-8": 0,
            "9-16": 0,
            "17-256": 0,
            ">256": 0,
        },
    )
    [leaf] = report["per_sample"][0]["leaves"]
    self.assertEqual(leaf["status"], "ok")
    self.assertEqual(leaf["max_ulp"], 1)
    self.assertEqual(leaf["histogram"]["1"], 1)

  def test_a_zeroed_tail_is_far_over_the_contract(self):
    reference = _bf16(np.linspace(1.0, 2.0, 16))
    candidate = reference.copy()
    candidate[8:] = 0
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertGreater(report["max_ulp"], 1000)
    self.assertFalse(report["within_contract"])
    self.assertGreaterEqual(report["worst_index"][0], 8)
    self.assertEqual(report["worst_output_value"], 0.0)

  def test_nan_and_inf_are_counted_and_left_out_of_the_distances(self):
    reference = np.asarray([1.0, 2.0, np.inf, 4.0], dtype=np.float32)
    candidate = np.asarray([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["nan_count"], 1)
    self.assertEqual(report["inf_count"], 2)
    self.assertEqual(report["reference_nan_count"], 0)
    self.assertEqual(report["reference_inf_count"], 1)
    # The matching +inf is not a mismatch. The NaN and the -inf are.
    self.assertEqual(report["non_finite_mismatch_count"], 2)
    self.assertEqual(report["max_ulp"], 0)
    self.assertFalse(report["within_contract"])

  def test_a_finite_output_out_of_the_reference_range_is_a_mismatch(self):
    reference = np.asarray([np.inf, 1.0], dtype=np.float16)
    candidate = np.asarray([1e5, 1.0], dtype=np.float32)
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["non_finite_mismatch_count"], 1)
    self.assertEqual(report["inf_count"], 0)
    self.assertFalse(report["within_contract"])

  def test_a_wider_output_is_measured_in_the_reference_dtype(self):
    reference = _bf16([1.0, 2.0])
    candidate = np.asarray([1.0, 2.0], dtype=np.float32)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["dtype_mismatch_count"], 1)
    self.assertEqual(report["max_ulp"], 0)
    self.assertFalse(report["bit_identical"])

  def test_an_integer_output_against_a_float_reference_is_not_measured(self):
    reference = np.asarray([1.0, 2.0], dtype=np.float32)
    candidate = np.asarray([1, 2], dtype=np.int32)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "not_measured")
    self.assertIn("dtype_mismatch", report["detail"])
    self.assertIsNone(report["max_ulp"])
    self.assertIsNone(report["within_contract"])

  def test_integers_measure_the_difference(self):
    reference = np.asarray([0, 10, 200], dtype=np.uint8)
    candidate = np.asarray([3, 10, 190], dtype=np.uint8)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["max_ulp"], 10)
    self.assertEqual(report["worst_index"], [2])
    self.assertEqual(report["contract_ulp"], 0)

  def test_sub_byte_integers_are_measured(self):
    reference = np.asarray([0, 1, -2], dtype=ml_dtypes.int4)
    candidate = np.asarray([0, 3, -2], dtype=ml_dtypes.int4)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["max_ulp"], 2)
    self.assertEqual(report["contract_ulp"], 0)
    self.assertEqual(report["worst_output_value"], 3)
    self.assertFalse(report["within_contract"])

  def test_float64_values_of_opposite_signs_do_not_overflow(self):
    reference = np.asarray([2.0, 4.0, 1.0], dtype=np.float64)
    candidate = np.asarray([-2.0, -4.0, 1.0], dtype=np.float64)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["status"], "ok")
    self.assertEqual(report["max_ulp"], np.iinfo(np.int64).max)
    self.assertEqual(report["worst_index"], [0])
    self.assertFalse(report["within_contract"])

  def test_typed_keys_are_not_measured(self):
    keys = compare_lib.HostKeys("key<fry>", np.zeros((2, 2), np.uint32))
    report = ulp_report_lib.compare_outputs([[keys]], [[keys]])
    self.assertEqual(report["status"], "not_measured")
    self.assertIn("PRNG keys", report["detail"])

  def test_one_unmeasured_leaf_makes_the_report_partial(self):
    good = np.asarray([1.0], dtype=np.float32)
    report = ulp_report_lib.compare_outputs(
        [[good, np.zeros((2,), np.float32)]],
        [[good, np.zeros((3,), np.float32)]],
    )
    self.assertEqual(report["status"], "partial")
    self.assertIn("shape_mismatch", report["detail"])
    self.assertEqual(report["leaves_total"], 2)
    self.assertEqual(report["leaves_measured"], 1)
    self.assertIsNone(report["within_contract"])
    self.assertFalse(report["bit_identical"])
    self.assertEqual(report["dtype_mismatch_count"], 0)

  def test_a_leaf_count_mismatch_keeps_the_other_samples(self):
    leaf = np.asarray([1.0], dtype=np.float32)
    report = ulp_report_lib.compare_outputs(
        [[leaf], [leaf]], [[leaf], [leaf, leaf]]
    )
    self.assertEqual(report["status"], "partial")
    self.assertEqual(report["samples_measured"], 1)
    self.assertEqual(report["leaves_measured"], 1)
    self.assertIsNone(report["within_contract"])
    self.assertEqual(report["per_sample"][1]["status"], "error")
    self.assertIn("2 candidate leaves vs 1", report["detail"])

  def test_the_worst_leaf_is_the_one_furthest_over_its_contract(self):
    reference = _bf16([4.0])
    candidate = _bf16([4.0625])  # 2 ULPs: at the bfloat16 contract.
    report = ulp_report_lib.compare_outputs(
        [[reference, np.asarray([5], np.int32)]],
        [[candidate, np.asarray([6], np.int32)]],
    )
    self.assertFalse(report["within_contract"])
    self.assertEqual(report["max_ulp"], 2)
    self.assertEqual(report["dtype"], "int32")
    self.assertEqual(report["contract_ulp"], 0)
    self.assertEqual(report["worst_max_ulp"], 1)
    self.assertEqual(report["worst_leaf"], 1)

  def test_the_worst_leaf_and_sample_are_reported(self):
    reference = np.asarray([1.0, 1.0], dtype=np.float32)
    off = np.nextafter(np.float32(1.0), np.float32(2.0))
    report = ulp_report_lib.compare_outputs(
        [[reference, reference], [reference, reference]],
        [
            [reference, reference],
            [reference, np.asarray([1.0, off], np.float32)],
        ],
    )
    self.assertEqual(report["max_ulp"], 1)
    self.assertEqual(report["worst_sample"], 1)
    self.assertEqual(report["worst_leaf"], 1)
    self.assertEqual(report["worst_index"], [1])

  def test_a_sample_count_mismatch_is_not_measured(self):
    leaf = np.zeros((1,), np.float32)
    report = ulp_report_lib.compare_outputs([[leaf]], [[leaf], [leaf]])
    self.assertEqual(report["status"], "not_measured")

  def test_the_median_matches_numpy_for_small_distances(self):
    reference = np.zeros(7, dtype=np.int32)
    candidate = np.asarray([0, 1, 1, 2, 5, 9, 300], dtype=np.int32)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["median_ulp"], 2.0)
    even = ulp_report_lib.compare_outputs([[reference[:6]]], [[candidate[:6]]])
    self.assertEqual(even["median_ulp"], 1.5)

  def test_a_large_median_falls_in_its_power_of_two_bucket(self):
    reference = np.zeros(5, dtype=np.int64)
    candidate = np.asarray([0, 3000, 3000, 5000, 9000], dtype=np.int64)
    report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    # 3000 is in [2048, 4096).
    self.assertEqual(report["median_ulp"], 2048.0)
    self.assertEqual(report["max_ulp"], 9000)

  def test_empty_and_all_non_finite_leaves_have_no_median(self):
    for leaf in (np.zeros(0, np.float32), np.asarray([np.nan], np.float32)):
      with self.subTest(leaf=leaf):
        report = ulp_report_lib.compare_outputs([[leaf]], [[leaf.copy()]])
        self.assertEqual(report["status"], "ok")
        self.assertIsNone(report["median_ulp"])

  def test_the_median_needs_no_copy_of_the_distances(self):
    # Regression: every finite distance was kept for one global median.
    histogram = ulp_report_lib._distance_histogram(  # pylint: disable=protected-access
        np.arange(1_000_000, dtype=np.int64)
    )
    self.assertLen(histogram, 1024 + 64)
    self.assertEqual(int(histogram.sum()), 1_000_000)

  def test_large_distances_fall_in_exact_power_of_two_buckets(self):
    histogram = ulp_report_lib._distance_histogram(  # pylint: disable=protected-access
        np.asarray([2**53 - 1, 2**53, 2**63 - 1], dtype=np.int64)
    )
    self.assertEqual(histogram[1024 + 52], 1)
    self.assertEqual(histogram[1024 + 53], 1)
    self.assertEqual(histogram[1024 + 62], 1)
    self.assertEqual(int(histogram.sum()), 3)

  def test_a_leaf_with_no_budget_left_is_skipped(self):
    small = np.zeros(3, np.float32)
    with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 2):
      report = ulp_report_lib.compare_outputs(
          [[small, small], [small]], [[small, small], [small]]
      )
    self.assertEqual(report["status"], "partial")
    self.assertTrue(report["truncated"])
    self.assertEqual(report["leaves_measured"], 2)
    # Skipped leaves do not make the contract unknown.
    self.assertTrue(report["within_contract"])
    self.assertFalse(report["bit_identical"])
    self.assertEqual(report["per_sample"][1]["leaves"][0]["status"], "skipped")

  def test_leaves_over_their_share_are_sampled_and_the_report_is_ok(self):
    # As 10 kept samples of an 8192 x 28672 output against 2**24 elements.
    leaf = np.arange(40, dtype=np.float32)
    samples = [[leaf] for _ in range(10)]
    with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 16):
      report = ulp_report_lib.compare_outputs(samples, samples)
    self.assertEqual(report["status"], "ok")
    self.assertFalse(report["truncated"])
    self.assertEqual(report["leaves_measured"], 10)
    self.assertEqual(report["leaves_sampled"], 10)
    self.assertEqual(report["elements_total"], 400)
    self.assertLessEqual(report["elements_measured"], 16)
    self.assertEqual(report["max_ulp"], 0)
    # Unsampled elements were not compared, so bit identity is unknown.
    self.assertIsNone(report["bit_identical"])
    self.assertIn("strided sample", report["detail"])
    record = report["per_sample"][0]["leaves"][0]
    self.assertEqual(record["sample_stride"], 40)
    self.assertEqual(record["elements_measured"], 1)

  def test_a_sampled_error_reports_its_index_in_the_whole_leaf(self):
    reference = np.zeros((4, 5), np.int32)
    candidate = reference.copy()
    candidate[1, 3] = 9  # Flat index 8.
    with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 10):
      # Seed 0 starts sample 0 / leaf 0 at 0, so stride 2 measures index 8.
      report = ulp_report_lib.compare_outputs(
          [[reference]], [[candidate]], sample_seed=0
      )
    self.assertEqual(report["leaves_sampled"], 1)
    self.assertEqual(report["max_ulp"], 9)
    self.assertEqual(report["worst_index"], [1, 3])
    self.assertFalse(report["bit_identical"])

  def test_the_seed_moves_the_measured_elements(self):
    leaf = np.zeros(100, np.float32)
    starts = set()
    for seed in range(8):
      with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 10):
        report = ulp_report_lib.compare_outputs(
            [[leaf]], [[leaf]], sample_seed=seed
        )
      starts.add(report["per_sample"][0]["leaves"][0]["sample_start"])
    # The code under test cannot pick elements that are never measured.
    self.assertGreater(len(starts), 1)

  def test_blocks_keep_the_indices_of_the_whole_leaf(self):
    reference = np.zeros((3, 3), np.int32)
    candidate = reference.copy()
    candidate[2, 1] = 7
    with mock.patch.object(ulp_report_lib, "_BLOCK_ELEMENTS", 2):
      report = ulp_report_lib.compare_outputs([[reference]], [[candidate]])
    self.assertEqual(report["max_ulp"], 7)
    self.assertEqual(report["worst_index"], [2, 1])
    self.assertEqual(report["histogram"]["0"], 8)

  def test_scalar_tolerances_give_the_tolerance_ratio(self):
    reference = np.zeros(2, np.float32)
    candidate = np.asarray([0.0, 0.5], np.float32)
    report = ulp_report_lib.compare_outputs(
        [[reference]], [[candidate]], atol=1.0, rtol=0.0
    )
    self.assertAlmostEqual(report["max_tolerance_ratio"], 0.5)
    without = ulp_report_lib.compare_outputs(
        [[reference]], [[candidate]], atol=np.ones(2), rtol=0.0
    )
    self.assertNotIn("max_tolerance_ratio", without)

  def test_bad_input_is_an_error_not_an_exception(self):
    # Typed as Any on purpose: the input breaks the declared contract.
    bad: Any = [[object()]]
    report = ulp_report_lib.compare_outputs(bad, bad)
    self.assertIn(report["status"], ("error", "not_measured"))


class EnforceVerdictsTest(absltest.TestCase):
  """The enforced ULP check."""

  def _report(self, reference: Any, candidate: Any) -> dict[str, Any]:
    return ulp_report_lib.compare_outputs(
        [[np.asarray(r)] for r in reference],
        [[np.asarray(c)] for c in candidate],
        full=True,
    )

  def test_a_full_report_measures_every_element_of_a_large_leaf(self):
    big = np.arange(64, dtype=np.float32)
    with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 16):
      sampled = ulp_report_lib.compare_outputs([[big]], [[big]])
      report = ulp_report_lib.compare_outputs([[big]], [[big]], full=True)
    self.assertEqual(sampled["leaves_sampled"], 1)
    self.assertEqual(report["elements_measured"], big.size)
    self.assertEqual(report["leaves_sampled"], 0)

  def test_a_full_report_measures_a_bfloat16_leaf(self):
    # A bfloat16 array has no buffer view (`.data` raises ValueError).
    leaf = _bf16(np.arange(8))
    report = ulp_report_lib.compare_outputs([[leaf]], [[leaf]], full=True)
    self.assertEqual(report["status"], "ok", report)
    self.assertEqual(report["elements_measured"], leaf.size)

  def test_samples_over_the_contract_fail(self):
    ref = np.asarray([1.0, 2.0], np.float32)
    near = np.nextafter(ref, np.float32(9))
    far = ref * np.float32(1.001)
    report = self._report([ref, ref], [near, far])
    failures = ulp_report_lib.enforce_verdicts(report, 2)
    self.assertEqual(failures[0], "")
    self.assertStartsWith(failures[1], "ULP check failed: leaf 0 (float32)")
    self.assertIn("> contract 2 ULP", failures[1])
    # A limit for float leaves passes it.
    self.assertEqual(
        ulp_report_lib.enforce_verdicts(report, 2, max_ulp=10**6), ["", ""]
    )

  def test_integer_leaves_keep_a_limit_of_zero(self):
    report = self._report(
        [np.asarray([1, 2], np.int32)], [np.asarray([1, 3], np.int32)]
    )
    (failure,) = ulp_report_lib.enforce_verdicts(report, 1, max_ulp=10**6)
    self.assertIn("> contract 0 ULP", failure)

  def test_nan_in_another_place_fails(self):
    report = self._report(
        [np.asarray([1.0, 2.0], np.float32)],
        [np.asarray([1.0, np.nan], np.float32)],
    )
    (failure,) = ulp_report_lib.enforce_verdicts(report, 1, max_ulp=10**6)
    self.assertIn("NaN or infinity in other places", failure)

  def test_an_unmeasurable_leaf_is_a_measurement_error(self):
    report = self._report(
        [np.asarray([1j], np.complex64)], [np.asarray([1j], np.complex64)]
    )
    (failure,) = ulp_report_lib.enforce_verdicts(report, 1)
    self.assertTrue(ulp_report_lib.is_measurement_error(failure))
    self.assertStartsWith(failure, "ULP measurement error")

  def test_keys_are_left_to_the_exact_checks(self):
    keys = compare_lib.HostKeys("key<fry>", np.zeros((2,), np.uint32))
    report = ulp_report_lib.compare_outputs([[keys]], [[keys]], full=True)
    self.assertEqual(ulp_report_lib.enforce_verdicts(report, 1), [""])

  def test_a_report_without_one_entry_per_sample_fails_every_sample(self):
    failures = ulp_report_lib.enforce_verdicts({"status": "error"}, 3)
    self.assertLen(failures, 3)
    self.assertTrue(all(map(ulp_report_lib.is_measurement_error, failures)))

  def test_mark_enforced(self):
    report: dict[str, Any] = {}
    ulp_report_lib.mark_enforced(report, ["", "ULP check failed: x"], 3, "flag")
    self.assertEqual(
        report,
        {
            "enforced": True,
            "limit_source": "flag",
            "max_ulp_limit": 3,
            "passed": False,
        },
    )

  def test_a_declared_sample_is_not_a_measurement_error(self):
    big = np.arange(1, 1001, dtype=np.float32)
    small = np.arange(1, 4, dtype=np.float32)

    report = ulp_report_lib.compare_outputs(
        [[big, small]], [[big, small]], sample_seed=7, max_elements=10
    )

    self.assertIs(report["sampled"], True)
    self.assertEqual(report["sampled_check_elements"], 10)
    self.assertStartsWith(
        report["detail"], "sampled check: a budget of 10 elements in all"
    )
    self.assertEqual(report["leaves_sampled"], 1)
    big_record, small_record = report["per_sample"][0]["leaves"]
    self.assertGreater(big_record["sample_stride"], 1)
    self.assertLess(big_record["elements_measured"], big.size)
    # A leaf within its share is measured in full.
    self.assertEqual(small_record["elements_measured"], small.size)
    self.assertEqual(ulp_report_lib.enforce_verdicts(report, 1), [""])

  def test_an_undeclared_sample_stays_a_measurement_error(self):
    big = np.arange(64, dtype=np.float32)
    with mock.patch.object(ulp_report_lib, "_MAX_ELEMENTS", 16):
      report = ulp_report_lib.compare_outputs([[big]], [[big]])

    self.assertNotIn("sampled", report)
    self.assertNotIn("sampled check", report.get("detail", ""))
    (failure,) = ulp_report_lib.enforce_verdicts(report, 1)
    self.assertStartsWith(failure, "ULP measurement error")

  def test_a_sampled_check_still_fails_a_wrong_leaf(self):
    big = np.arange(1, 1001, dtype=np.float32)

    report = ulp_report_lib.compare_outputs(
        [[big]], [[big * np.float32(1.001)]], max_elements=10
    )

    (failure,) = ulp_report_lib.enforce_verdicts(report, 1)
    self.assertStartsWith(failure, "ULP check failed: leaf 0 (float32)")

  def test_a_sampled_check_is_declared_when_no_leaf_needs_a_sample(self):
    small = np.arange(1, 4, dtype=np.float32)

    report = ulp_report_lib.compare_outputs(
        [[small]], [[small]], max_elements=100
    )

    self.assertEqual(report["leaves_sampled"], 0)
    self.assertIs(report["sampled"], True)
    self.assertEqual(
        report["detail"], "sampled check: a budget of 100 elements in all"
    )

  def test_a_sampled_check_skips_no_leaf(self):
    leaves = [np.arange(1, 9, dtype=np.float32) for _ in range(4)]

    # A budget below the number of leaves still measures every leaf.
    report = ulp_report_lib.compare_outputs([leaves], [leaves], max_elements=2)

    self.assertFalse(report["truncated"])
    self.assertEqual(report["leaves_measured"], 4)
    self.assertEqual(ulp_report_lib.enforce_verdicts(report, 1), [""])


if __name__ == "__main__":
  absltest.main()
