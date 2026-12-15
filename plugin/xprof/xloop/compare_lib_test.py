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
"""Tests for the host-side output comparison."""

from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from xprof.xloop import compare_lib

# The sub-byte integer types that this ml_dtypes release has.
_SUB_BYTE_INTEGERS = tuple(
    getattr(ml_dtypes, name)
    for name in ("int2", "uint2", "int4", "uint4")
    if hasattr(ml_dtypes, name)
)


def _keys(dtype_name: str = "key<fry>", seed: int = 0) -> compare_lib.HostKeys:
  data = np.arange(seed, seed + 6, dtype=np.uint32).reshape(3, 2)
  return compare_lib.HostKeys(dtype_name, data)


class WireLeafTest(absltest.TestCase):

  def test_native_arrays_travel_as_they_are(self):
    array = np.arange(4, dtype=np.float32)
    self.assertIs(compare_lib.encode_leaf(array), array)

  def test_bfloat16_round_trips_through_its_bits(self):
    array = np.array([1.5, -2.0, 3.25], dtype=ml_dtypes.bfloat16)
    bits, dtype_name = compare_lib.encode_leaf(array)
    self.assertEqual(bits.dtype, np.uint16)
    self.assertEqual(dtype_name, "bfloat16")
    decoded = compare_lib.decode_leaf((bits, dtype_name))
    self.assertEqual(decoded.dtype, array.dtype)
    np.testing.assert_array_equal(decoded, array)

  def test_float8_e5m2_travels_as_bits(self):
    # ml_dtypes gives float8_e5m2 the kind "f", not "V", so a rule on the kind
    # alone would send it as a NumPy array that a receiver cannot read.
    array = np.array([0.5, -1.0, 2.0], dtype=ml_dtypes.float8_e5m2)
    self.assertEqual(array.dtype.kind, "f")
    self.assertTrue(compare_lib.needs_bit_view(array.dtype))
    bits, dtype_name = compare_lib.encode_leaf(array)
    self.assertEqual(bits.dtype, np.uint8)
    self.assertEqual(dtype_name, "float8_e5m2")
    decoded = compare_lib.decode_leaf((bits, dtype_name))
    self.assertEqual(decoded.dtype, array.dtype)
    np.testing.assert_array_equal(decoded, array)

  def test_native_dtypes_need_no_bit_view(self):
    for dtype in (np.float16, np.float32, np.int8, np.bool_):
      self.assertFalse(compare_lib.needs_bit_view(np.dtype(dtype)), dtype)

  def test_a_mapping_leaf_is_decoded(self):
    array = np.array([0.5, 1.0], dtype=ml_dtypes.float8_e4m3fn)
    bits, _ = compare_lib.encode_leaf(array)
    decoded = compare_lib.decode_leaf(
        {"bits": bits.tolist(), "dtype": "float8_e4m3fn"}
    )
    self.assertEqual(decoded.dtype, array.dtype)

  def test_bits_of_the_wrong_width_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "cannot hold bfloat16"):
      compare_lib.decode_leaf((np.zeros(2, np.uint32), "bfloat16"))

  def test_complex128_round_trips_through_its_bits(self):
    array = np.array([[1 + 2j, -3.5j]], np.complex128)
    bits = compare_lib.bit_view(array)
    self.assertEqual(bits.dtype, np.uint64)
    self.assertEqual(bits.shape, (1, 2, 2))
    for leaf in (
        (bits, "complex128"),
        {"bits": bits.tolist(), "dtype": "complex128"},
    ):
      decoded = compare_lib.decode_leaf(leaf)
      self.assertEqual(decoded.dtype, np.complex128)
      np.testing.assert_array_equal(decoded, array)

  def test_a_plain_pair_of_values_is_not_read_as_bits(self):
    np.testing.assert_array_equal(
        compare_lib.decode_leaf(["a", "b"]), np.array(["a", "b"])
    )
    np.testing.assert_array_equal(
        compare_lib.decode_leaf([1, "b"]), np.array([1, "b"])
    )

  def test_sub_byte_integers_round_trip_through_their_bits(self):
    for dtype in _SUB_BYTE_INTEGERS:
      with self.subTest(dtype=np.dtype(dtype).name):
        array = np.array([0, 1], dtype=dtype)
        decoded = compare_lib.decode_leaf(compare_lib.encode_leaf(array))
        self.assertEqual(decoded.dtype, array.dtype)
        np.testing.assert_array_equal(decoded, array)

  def test_typed_keys_round_trip_with_their_implementation(self):
    keys = _keys()
    data, dtype_name = compare_lib.encode_leaf(keys)
    self.assertEqual(dtype_name, "key<fry>")
    for leaf in (
        (data, dtype_name),
        {"bits": data.tolist(), "dtype": dtype_name},
    ):
      decoded = compare_lib.decode_leaf(leaf)
      self.assertIsInstance(decoded, compare_lib.HostKeys)
      self.assertEqual(decoded.dtype_name, "key<fry>")
      np.testing.assert_array_equal(decoded.data, keys.data)

  def test_host_keys_need_a_key_dtype_name(self):
    with self.assertRaisesRegex(ValueError, "not a PRNG key"):
      compare_lib.HostKeys("uint32", np.zeros(2, np.uint32))


class LeafMismatchTest(parameterized.TestCase):

  def test_identical_leaves_match(self):
    array = np.ones((2, 3), np.float32)
    self.assertEmpty(compare_lib.leaf_mismatch(array, array.copy(), 0.0, 0.0))

  def test_a_dtype_mismatch_fails_even_when_the_values_are_close(self):
    reference = np.ones(4, dtype=ml_dtypes.bfloat16)
    candidate = np.ones(4, dtype=np.float32)
    self.assertIn(
        "dtype float32 vs reference bfloat16",
        compare_lib.leaf_mismatch(reference, candidate, 1.0, 1.0),
    )

  def test_a_shape_mismatch_fails(self):
    self.assertIn(
        "shape",
        compare_lib.leaf_mismatch(np.ones(4), np.ones(5), 1.0, 1.0),
    )

  def test_a_scalar_does_not_broadcast_against_an_array(self):
    self.assertIn(
        "shape (3,) vs reference ()",
        compare_lib.leaf_mismatch(np.float32(1), np.ones(3, np.float32), 1, 1),
    )

  def test_the_tolerance_is_applied(self):
    reference = np.ones(4, np.float32)
    candidate = reference + np.float32(1e-6)
    self.assertEmpty(compare_lib.leaf_mismatch(reference, candidate, 1e-3, 0))
    self.assertIn(
        "not close", compare_lib.leaf_mismatch(reference, candidate, 0, 0)
    )

  def test_integers_must_be_equal(self):
    reference = np.array([1, 2, 3], np.int32)
    self.assertIn(
        "1 / 3 elements (33.33%) differ",
        compare_lib.leaf_mismatch(
            reference, np.array([1, 2, 4], np.int32), 10.0, 10.0
        ),
    )

  def test_sub_byte_integers_must_be_equal(self):
    for dtype in _SUB_BYTE_INTEGERS:
      with self.subTest(dtype=np.dtype(dtype).name):
        reference = np.array([0, 1], dtype=dtype)
        candidate = np.array([1, 1], dtype=dtype)
        self.assertIn(
            "differ",
            compare_lib.leaf_mismatch(reference, candidate, 1.0, 1.0),
        )
        self.assertEmpty(
            compare_lib.leaf_mismatch(reference, reference.copy(), 0, 0)
        )

  def test_nan_in_the_same_place_matches(self):
    array = np.array([np.nan, 1.0], np.float32)
    self.assertEmpty(compare_lib.leaf_mismatch(array, array.copy(), 0.0, 0.0))

  def test_a_new_nan_is_described_without_a_warning(self):
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      reason = compare_lib.leaf_mismatch(
          np.array([1.0], np.float32), np.array([np.nan], np.float32), 0, 0
      )
    self.assertIn("1 of them involve NaN or infinity", reason)
    self.assertIn("reference 1.0 vs output nan", reason)
    self.assertNotIn("Max absolute difference", reason)

  @parameterized.named_parameters(
      ("infinite_atol", 0.0, np.inf),
      ("infinite_rtol", np.inf, 0.0),
      ("both_infinite", np.inf, np.inf),
  )
  def test_an_infinite_tolerance_does_not_accept_infinity(self, rtol, atol):
    reference = np.array([1.0, 2.0], np.float32)
    candidate = np.array([1.0, np.inf], np.float32)
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      reason = compare_lib.leaf_mismatch(reference, candidate, rtol, atol)
    self.assertIn("involve NaN or infinity", reason)

  def test_float32_is_compared_in_float32(self):
    # In float32, atol + rtol * |output| rounds up to the difference of these
    # neighbours, so numpy accepts them. In float64 it does not.
    reference = np.array([1.4554427], np.float32)
    candidate = np.array([1.4554425], np.float32)
    rtol = 8.190587090635482e-08
    self.assertEmpty(compare_lib.leaf_mismatch(reference, candidate, rtol, 0))
    self.assertTrue(np.isclose(reference, candidate, rtol=rtol, atol=0)[0])
    self.assertFalse(
        np.isclose(
            reference.astype(np.float64),
            candidate.astype(np.float64),
            rtol=rtol,
            atol=0,
        )[0]
    )

  def test_complex_outputs_that_differ_only_in_the_imaginary_part_fail(self):
    reference = np.array([1 + 1j, 2 + 2j], np.complex64)
    candidate = np.array([1 - 1j, 2 + 2j], np.complex64)
    self.assertIn(
        "Max absolute difference among finite violations: 2.0",
        compare_lib.leaf_mismatch(reference, candidate, 1e-3, 1e-3),
    )
    self.assertEmpty(
        compare_lib.leaf_mismatch(reference, reference.copy(), 0.0, 0.0)
    )

  def test_wire_leaves_compare_like_arrays(self):
    reference = np.array([1.0, 2.0], dtype=ml_dtypes.bfloat16)
    self.assertEmpty(
        compare_lib.leaf_mismatch(
            compare_lib.encode_leaf(reference), reference, 0.0, 0.0
        )
    )

  def test_the_reason_counts_and_locates_the_violations(self):
    reference = np.zeros((2, 5), np.float32)
    candidate = reference.copy()
    candidate[0, 3] = 0.5
    candidate[1, 2] = 2.0
    reason = compare_lib.leaf_mismatch(reference, candidate, 0.0, 0.0)
    self.assertIn("2 / 10 elements (20%) are not close", reason)
    self.assertIn(
        "Max absolute difference among finite violations: 2.0 at index [1, 2]",
        reason,
    )
    self.assertIn("Max relative difference", reason)
    self.assertIn("First mismatch at index [0, 3]", reason)
    self.assertIn("Dtype: float32", reason)

  def test_blocks_keep_the_indices_of_the_whole_leaf(self):
    reference = np.zeros((3, 4), np.float32)
    candidate = reference.copy()
    candidate[1, 2] = 1.0
    candidate[2, 3] = 3.0
    with mock.patch.object(compare_lib, "_HOST_BLOCK_ELEMENTS", 4):
      reason = compare_lib.leaf_mismatch(reference, candidate, 0.0, 0.0)
    self.assertIn("2 / 12 elements", reason)
    self.assertIn("at index [2, 3]", reason)
    self.assertIn("First mismatch at index [1, 2]", reason)

  def test_array_tolerances_apply_per_element(self):
    reference = np.zeros(6, np.float32)
    candidate = np.full(6, 0.5, np.float32)
    atol = np.array([0, 1, 1, 1, 1, 0], np.float32)
    with mock.patch.object(compare_lib, "_HOST_BLOCK_ELEMENTS", 4):
      reason = compare_lib.leaf_mismatch(reference, candidate, 0.0, atol)
    self.assertIn("2 / 6 elements", reason)
    self.assertIn("per-element", reason)
    self.assertIn("First mismatch at index [0]", reason)
    self.assertEmpty(
        compare_lib.leaf_mismatch(
            reference, candidate, np.zeros((1,)), np.ones(6)
        )
    )

  def test_typed_keys_match_only_the_same_implementation_and_data(self):
    keys = _keys()
    self.assertEqual(
        compare_lib.compare_leaf(keys, _keys(), 1.0, 1.0), (True, "")
    )
    for other, message in (
        (_keys(seed=1), "differ"),
        (_keys("key<rbg>"), "same implementation"),
        (keys.data, "same implementation"),
        (
            compare_lib.HostKeys("key<fry>", keys.data.reshape(6)),
            "key data shape",
        ),
    ):
      verdict, reason = compare_lib.compare_leaf(keys, other, 1.0, 1.0)
      self.assertFalse(verdict)
      self.assertIn(message, reason)

  def test_a_comparison_that_fails_is_an_error_not_a_mismatch(self):
    verdict, reason = compare_lib.compare_leaf(
        np.zeros(2), np.zeros(2), np.zeros(3), 0.0
    )
    self.assertIsNone(verdict)
    self.assertIn("does not broadcast", reason)
    self.assertIn(
        "comparison error",
        compare_lib.sample_mismatch([np.zeros(2)], [np.zeros(2)], -1.0, 0.0),
    )


class DeviceCompareTest(absltest.TestCase):
  """Leaves larger than `_DEVICE_MIN_ELEMENTS` that are `jax.Array`s."""

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(compare_lib, "_DEVICE_MIN_ELEMENTS", 16)
    )

  def test_matching_leaves_never_reach_the_host(self):
    reference = jnp.arange(64, dtype=jnp.bfloat16)
    with mock.patch.object(
        compare_lib, "_host_mismatch", autospec=True
    ) as host:
      self.assertEqual(
          compare_lib.compare_leaf(reference, reference + 0, 0.0, 0.0),
          (True, ""),
      )
    host.assert_not_called()

  def test_a_mismatch_is_described_by_the_host(self):
    reference = jnp.zeros(64, jnp.float32)
    candidate = reference.at[40].set(2.0)
    verdict, reason = compare_lib.compare_leaf(reference, candidate, 0.0, 0.0)
    self.assertFalse(verdict)
    self.assertIn("1 / 64 elements", reason)
    self.assertIn("First mismatch at index [40]", reason)

  def test_a_tolerance_the_device_cannot_apply_goes_to_the_host(self):
    reference = jnp.zeros(64, jnp.float32)
    candidate = reference + 1e-6
    with mock.patch.object(
        compare_lib, "_host_mismatch", autospec=True, return_value=""
    ) as host:
      self.assertEqual(
          compare_lib.compare_leaf(reference, candidate, 0.0, 1e-40),
          (True, ""),
      )
    host.assert_called_once()

  def test_typed_keys_on_device_compare_exactly(self):
    keys = jax.random.split(jax.random.key(0), 4)
    self.assertEqual(compare_lib.compare_leaf(keys, keys, 0, 0), (True, ""))
    verdict, reason = compare_lib.compare_leaf(
        keys, jax.random.key_data(keys), 1.0, 1.0
    )
    self.assertFalse(verdict)
    self.assertIn("same implementation", reason)


class CheckEqualTest(absltest.TestCase):

  def test_one_verdict_per_sample(self):
    good = [np.ones(2, np.float32)]
    bad = [np.zeros(2, np.float32)]
    self.assertEqual(
        compare_lib.check_equal([good, good], [good, bad], 0.0, 0.0),
        [True, False],
    )

  def test_no_reference_is_not_applicable(self):
    self.assertIsNone(compare_lib.check_equal(None, [[np.ones(2)]], 0.0, 0.0))

  def test_a_sample_count_mismatch_fails_every_sample(self):
    leaves = [np.ones(2)]
    self.assertEqual(
        compare_lib.check_equal([leaves], [leaves, leaves], 0.0, 0.0),
        [False, False],
    )

  def test_a_leaf_count_mismatch_fails(self):
    self.assertIn(
        "output leaves",
        compare_lib.sample_mismatch(
            [np.ones(2)], [np.ones(2), np.ones(2)], 0.0, 0.0
        ),
    )

  def test_the_reason_names_the_leaf_path(self):
    verdict, reason = compare_lib.compare_sample(
        [np.ones(2), np.ones(2)],
        [np.ones(2), np.zeros(2)],
        0.0,
        0.0,
        paths=["['a']", "['b']"],
    )
    self.assertFalse(verdict)
    self.assertStartsWith(reason, "leaf 1 (['b']): 2 / 2 elements")


class CheckSetTest(parameterized.TestCase):
  """The check set: parsing, the item hooks and the precedence."""

  def test_the_default_tolerances_reject_a_1e_4_error(self):
    # Fails at the earlier 1e-3 default, passes at 1e-5.
    verdict, _ = compare_lib.compare_sample(
        [np.ones(4, np.float32)], [np.full(4, 1 + 1e-4, np.float32)], 1e-5, 1e-5
    )
    self.assertFalse(verdict)

  @parameterized.parameters(
      ("allclose", ("allclose",)),
      ("sqnr, ulp", ("ulp", "sqnr")),
      (["sqnr", "allclose", "sqnr"], ("allclose", "sqnr")),
      (("ulp",), ("ulp",)),
  )
  def test_parse_checks(self, value, expected):
    self.assertEqual(compare_lib.parse_checks(value, "x"), expected)

  @parameterized.parameters(
      ("",), (",",), ([],), ("none",), (["allclose", "close"],), (3,)
  )
  def test_parse_checks_rejects(self, value):
    with self.assertRaises(ValueError):
      compare_lib.parse_checks(value, "x")

  def test_item_checks_reads_literals_without_running_the_code(self):
    code = (
        "import sys\nsys.exit(1)\n"
        'CORRECTNESS: list[str] = ["sqnr", "ulp"]\nMAX_ULP = 8\n'
    )
    self.assertEqual(
        compare_lib.item_checks(code),
        compare_lib.ItemChecks(checks=("ulp", "sqnr"), max_ulp=8),
    )
    self.assertEqual(
        compare_lib.item_checks("CORRECTNESS = 'none'"),
        compare_lib.ItemChecks(values_compared=False),
    )
    self.assertEqual(compare_lib.item_checks("x = ("), compare_lib.ItemChecks())

  @parameterized.parameters(
      ("CORRECTNESS = make()", "literal"),
      ("CORRECTNESS = []", "at least one"),
      ("MAX_ULP = 2", "must pick it"),
      ("CORRECTNESS = 'ulp'\nMAX_ULP = -1", "0 or more"),
      ("CORRECTNESS = 'ulp'\nMAX_ULP = True", "integer"),
      # `ast.literal_eval` raises TypeError for an unhashable dict key.
      ("CORRECTNESS = {[1]: 2}", "literal"),
      ("MAX_ULP = {{}}", "literal"),
  )
  def test_item_checks_rejects(self, code, message):
    with self.assertRaisesRegex(ValueError, message):
      compare_lib.item_checks(code)

  @parameterized.parameters(
      (None, True),
      ({}, True),
      ({"CORRECTNESS": "allclose"}, True),
      ({"CORRECTNESS": ["allclose", "sqnr"]}, True),
      ({"CORRECTNESS": "none"}, False),
  )
  def test_values_compared_from_hooks(self, hooks, expected):
    self.assertEqual(compare_lib.values_compared_from_hooks(hooks), expected)

  @parameterized.parameters(
      ({"CORRECTNESS": "close"},),
      ({"CORRECTNESS": ["sqnr", "close"]},),
      ({"CORRECTNESS": None},),
      ({"CORRECTNESS": []},),
  )
  def test_values_compared_from_hooks_rejects(self, hooks):
    with self.assertRaisesRegex(ValueError, "CORRECTNESS must be one of"):
      compare_lib.values_compared_from_hooks(hooks)

  def test_item_checks_leaves_code_that_does_not_parse_to_the_child(self):
    # Too complex for the parser: it raises MemoryError, not SyntaxError. The
    # child that runs the code reports it.
    code = "x = " + "-" * 200_000 + "1"
    self.assertEqual(compare_lib.item_checks(code), compare_lib.ItemChecks())

  def test_precedence(self):
    item = compare_lib.ItemChecks(checks=("sqnr",))
    self.assertEqual(
        compare_lib.resolve_checks(compare_lib.ItemChecks()),
        compare_lib.OutputChecks(),
    )
    self.assertEqual(compare_lib.resolve_checks(item).checks, ("sqnr",))
    flagged = compare_lib.resolve_checks(item, flag_checks=("allclose",))
    self.assertEqual(flagged.checks, ("allclose",))
    self.assertEqual(flagged.source, "flag")

  def test_enforcing_flags_add_their_check_to_the_item_set(self):
    checks = compare_lib.resolve_checks(
        compare_lib.ItemChecks(), sqnr_enforced=True, flag_max_ulp=5
    )
    self.assertEqual(checks.checks, ("allclose", "ulp", "sqnr"))
    self.assertEqual(checks.source, "default")
    self.assertEqual((checks.max_ulp, checks.max_ulp_source), (5, "flag"))

  def test_the_item_limit_needs_the_ulp_check(self):
    item = compare_lib.ItemChecks(checks=("ulp",), max_ulp=3)
    self.assertEqual(compare_lib.resolve_checks(item).max_ulp, 3)
    self.assertIsNone(
        compare_lib.resolve_checks(item, flag_checks=("sqnr",)).max_ulp
    )

  @parameterized.named_parameters(
      ("sqnr", {"flag_checks": ("allclose",), "sqnr_enforced": True}, "sqnr"),
      ("ulp", {"flag_checks": ("sqnr",), "flag_max_ulp": 2}, "ulp"),
  )
  def test_contradicting_flags_are_errors(self, kwargs, message):
    with self.assertRaisesRegex(ValueError, f"must include {message}"):
      compare_lib.resolve_checks(compare_lib.ItemChecks(), **kwargs)

  def test_output_checks_json_round_trip(self):
    checks = compare_lib.OutputChecks(
        checks=("ulp",), source="item", max_ulp=2, max_ulp_source="item"
    )
    self.assertEqual(
        compare_lib.OutputChecks.from_json(checks.to_json()), checks
    )

  def test_without_allclose_only_the_exact_checks_decide(self):
    checks = compare_lib.OutputChecks(checks=("sqnr",))
    rtol_atol = compare_lib.float_tolerances(checks, 1e-5, 1e-5)[::-1]
    ref = np.asarray([1.0, np.inf, np.nan, 2.0], np.float32)
    far = np.asarray([9.0, np.inf, np.nan, -7.0], np.float32)
    self.assertEqual(
        compare_lib.compare_sample([ref], [far], *rtol_atol), (True, "")
    )
    for bad in (
        np.asarray([1.0, 3.0, np.nan, 2.0], np.float32),
        np.asarray([1.0, np.inf, 5.0, 2.0], np.float32),
        np.asarray([1.0, -np.inf, np.nan, 2.0], np.float32),
    ):
      verdict, reason = compare_lib.compare_sample([ref], [bad], *rtol_atol)
      self.assertFalse(verdict)
      self.assertIn("NaN or infinity in other places", reason)
    ints = [np.asarray([1, 2], np.int32)], [np.asarray([1, 3], np.int32)]
    self.assertFalse(compare_lib.compare_sample(*ints, *rtol_atol)[0])

  @parameterized.parameters(
      ("60", "60"), ("62.5", "62.5"), ("'auto'", "auto"), ("'AUTO'", "auto")
  )
  def test_item_checks_reads_the_sqnr_floor(self, value, expected):
    code = f'CORRECTNESS = ["allclose", "sqnr"]\nMIN_SQNR_DB = {value}\n'

    self.assertEqual(
        compare_lib.item_checks(code),
        compare_lib.ItemChecks(
            checks=("allclose", "sqnr"), min_sqnr_db=expected
        ),
    )

  @parameterized.parameters(
      ("MIN_SQNR_DB = 60", "must pick it"),
      ("CORRECTNESS = 'ulp'\nMIN_SQNR_DB = 60", "must pick it"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = 0", "positive finite"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = -3", "positive finite"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = 1e999", "positive finite"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = True", "positive finite"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = '60'", "positive finite"),
      ("CORRECTNESS = 'sqnr'\nMIN_SQNR_DB = floor()", "literal"),
  )
  def test_item_checks_rejects_a_bad_sqnr_floor(self, code, message):
    with self.assertRaisesRegex(ValueError, message):
      compare_lib.item_checks(code)

  def test_the_sampled_ulp_budget_needs_the_ulp_check(self):
    with_ulp = compare_lib.resolve_checks(
        compare_lib.ItemChecks(checks=("ulp",)), flag_sampled_check_elements=8
    )
    without_ulp = compare_lib.resolve_checks(
        compare_lib.ItemChecks(), flag_sampled_check_elements=8
    )

    self.assertEqual(with_ulp.sampled_check_elements, 8)
    self.assertIsNone(without_ulp.sampled_check_elements)
    self.assertEqual(
        compare_lib.OutputChecks.from_json(with_ulp.to_json()), with_ulp
    )

  @parameterized.parameters((0,), (-1,), (True,), (2.5,))
  def test_a_bad_sampled_ulp_budget_is_an_error(self, value):
    with self.assertRaisesRegex(ValueError, "--sampled_check_elements"):
      compare_lib.resolve_checks(
          compare_lib.ItemChecks(checks=("ulp",)),
          flag_sampled_check_elements=value,
      )


if __name__ == "__main__":
  absltest.main()
