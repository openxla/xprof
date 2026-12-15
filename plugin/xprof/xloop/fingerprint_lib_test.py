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
"""Checks what output fingerprints detect, and that they never reject allclose.

Runs the JAX fingerprint on CPU and the NumPy-only host functions. The PyTorch
fingerprint has its own test, which also checks that both give equal values.
"""

from collections.abc import Mapping
import json
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from xprof.xloop import fingerprint_lib

_SEED = 1234
# Tolerances that suit softmax outputs, whose values are about 1 / CHUNK. The
# fingerprint detects a change whose root mean square is well above
# `sqrt(CHUNK) * atol`, so a looser atol hides these changes (the full check
# of the picked samples covers them).
_ATOL = 1e-6
_RTOL = 1e-3

_HostFingerprint = Mapping[str, np.ndarray]


def _host_fingerprint(outputs: Any, key: Any = _SEED) -> _HostFingerprint:
  """Returns the host copy of the JAX fingerprint of `outputs`."""
  return fingerprint_lib.to_host(
      fingerprint_lib.device_fingerprint(outputs, key)
  )


def _compare(
    reference: Any, candidate: Any, *, atol: float = _ATOL, rtol: float = _RTOL
) -> bool | None:
  """Fingerprints two outputs and returns the `ok` value of `compare`."""
  ok, _ = fingerprint_lib.compare(
      _host_fingerprint(reference),
      _host_fingerprint(candidate),
      fingerprint_lib.leaf_meta(reference),
      atol=atol,
      rtol=rtol,
      equal_nan=True,
  )
  return ok


def _softmax(logits: np.ndarray) -> np.ndarray:
  """Returns the float32 softmax of each row."""
  shifted = logits - logits.max(axis=-1, keepdims=True)
  weights = np.exp(shifted)
  return (weights / weights.sum(axis=-1, keepdims=True)).astype(np.float32)


def _logits(sample: int) -> np.ndarray:
  """Returns the logits of one sample: 4 rows of one chunk each."""
  rng = np.random.default_rng(sample)
  return 4.0 * rng.standard_normal((4, fingerprint_lib.CHUNK))


def _permuted(sample: int) -> tuple[np.ndarray, np.ndarray]:
  """Returns a softmax output and the same output with each row shuffled."""
  reference = _softmax(_logits(sample))
  rng = np.random.default_rng(sample + 100)
  return reference, np.stack([rng.permutation(row) for row in reference])


def _previous_sample(sample: int) -> tuple[np.ndarray, np.ndarray]:
  """Returns the softmax output of sample i and that of sample i - 1."""
  return _softmax(_logits(sample)), _softmax(_logits(sample - 1))


def _sign_flipped(sample: int) -> tuple[np.ndarray, np.ndarray]:
  """Returns zero-mean rows and the same rows with the sign flipped."""
  rows = np.random.default_rng(sample).standard_normal(
      (4, fingerprint_lib.CHUNK)
  )
  rows = (rows - rows.mean(axis=-1, keepdims=True)) / rows.std(
      axis=-1, keepdims=True
  )
  rows = rows.astype(np.float32)
  return rows, -rows


def _plain_sums_only(
    candidate: _HostFingerprint, reference: _HostFingerprint
) -> _HostFingerprint:
  """Gives the candidate the reference's signed sums, to model plain sums.

  The float array holds (sum, abs sum, signed sum) per chunk, so the result
  differs from the reference only in its plain sums and abs sums.

  Args:
    candidate: The candidate fingerprint.
    reference: The reference fingerprint.

  Returns:
    A copy of `candidate` with the signed sums of `reference`.
  """
  floats = np.array(candidate[fingerprint_lib.FLOAT_KEY])
  floats[2::3] = reference[fingerprint_lib.FLOAT_KEY][2::3]
  return {
      fingerprint_lib.FLOAT_KEY: floats,
      fingerprint_lib.INT_KEY: candidate[fingerprint_lib.INT_KEY],
  }


def _int_words(values: np.ndarray) -> list[int]:
  """Returns the 32-bit words of integer values as unsigned Python ints."""
  little_endian = values.astype(values.dtype.newbyteorder("<"))
  return [int(word) for word in little_endian.reshape(-1).view("<u4")]


_DETECTION_CASES = (
    ("permutation", _permuted),
    ("previous_sample", _previous_sample),
    ("sign_flip", _sign_flipped),
)


class DetectionTest(parameterized.TestCase):

  @parameterized.named_parameters(*_DETECTION_CASES)
  def test_outputs_are_not_allclose(self, make_pair):
    reference, candidate = make_pair(7)
    self.assertFalse(np.allclose(reference, candidate, rtol=_RTOL, atol=_ATOL))

  @parameterized.named_parameters(*_DETECTION_CASES)
  def test_signed_chunk_sums_detect_it(self, make_pair):
    reference, candidate = make_pair(7)
    self.assertIs(_compare(reference, candidate), False)

  @parameterized.named_parameters(*_DETECTION_CASES)
  def test_plain_sums_miss_it(self, make_pair):
    reference, candidate = make_pair(7)
    reference_fp = _host_fingerprint(reference)
    ok, detail = fingerprint_lib.compare(
        reference_fp,
        _plain_sums_only(_host_fingerprint(candidate), reference_fp),
        fingerprint_lib.leaf_meta(reference),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertTrue(ok, detail)

  def test_chunks_localize_a_change(self):
    reference = np.ones((3 * fingerprint_lib.CHUNK,), np.float32)
    candidate = reference.copy()
    # Stale or unwritten outputs move many values of a chunk.
    candidate[fingerprint_lib.CHUNK : 2 * fingerprint_lib.CHUNK] = 0.0
    ok, detail = fingerprint_lib.compare(
        _host_fingerprint(reference),
        _host_fingerprint(candidate),
        fingerprint_lib.leaf_meta(reference),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, False)
    self.assertIn("chunk 1:", detail)

  def test_single_small_change_is_left_to_the_full_check(self):
    # One value that moves by less than `n * atol + rtol * A` per chunk is
    # within the bound by design. The module docstring says so.
    reference = np.ones((fingerprint_lib.CHUNK,), np.float32)
    candidate = reference.copy()
    candidate[5] = 2.0
    self.assertIs(_compare(reference, candidate), True)

  def test_swapped_leaves_are_detected(self):
    first, second = _previous_sample(3)
    self.assertIs(_compare((first, second), (second, first)), False)


class NoFalseRejectionTest(parameterized.TestCase):
  """`compare` accepts every pair that `numpy.allclose` accepts."""

  @parameterized.named_parameters(
      ("float32", np.float32, 1e-5, 1e-3),
      ("float32_atol_only", np.float32, 1e-3, 0.0),
      ("float16", np.float16, 1e-3, 1e-2),
      ("bfloat16", ml_dtypes.bfloat16, 1e-2, 1e-2),
      ("float8_e5m2", ml_dtypes.float8_e5m2, 0.1, 0.25),
      ("float64", np.float64, 1e-6, 1e-6),
      ("float4_e2m1fn", ml_dtypes.float4_e2m1fn, 0.5, 0.25),
      ("float4_e2m1fn_rtol_only", ml_dtypes.float4_e2m1fn, 0.0, 0.5),
      ("float6_e2m3fn", ml_dtypes.float6_e2m3fn, 0.25, 0.125),
      ("float6_e3m2fn", ml_dtypes.float6_e3m2fn, 0.25, 0.25),
  )
  def test_allclose_pairs_at_the_edge_match(self, dtype, atol, rtol):
    rng = np.random.default_rng(5)
    candidate = rng.standard_normal(3 * fingerprint_lib.CHUNK + 17)
    # Each reference value is as far from the candidate value as allclose
    # allows, all in the same direction or in random directions.
    edge = 0.999 * (atol + rtol * np.abs(candidate))
    directions = np.where(rng.random(candidate.shape) < 0.9, 1.0, -1.0)
    reference = (candidate + directions * edge).astype(dtype)
    candidate = candidate.astype(dtype)
    # Keep only the pairs that allclose accepts in both the leaf dtype (as
    # NumPy evaluates it) and in float64 (as the full check evaluates it).
    keep = np.isclose(reference, candidate, rtol=rtol, atol=atol) & np.isclose(
        reference.astype(np.float64),
        candidate.astype(np.float64),
        rtol=rtol,
        atol=atol,
    )
    reference = np.where(keep, reference, candidate)
    self.assertTrue(np.allclose(reference, candidate, rtol=rtol, atol=atol))
    self.assertIs(_compare(reference, candidate, atol=atol, rtol=rtol), True)

  def test_complex_allclose_pair_matches(self):
    rng = np.random.default_rng(6)
    candidate = (
        rng.standard_normal(5000) + 1j * rng.standard_normal(5000)
    ).astype(np.complex64)
    reference = candidate * np.complex64(1 + 0.9e-3j)
    self.assertTrue(np.allclose(reference, candidate, rtol=1e-3, atol=0.0))
    self.assertIs(_compare(reference, candidate, atol=0.0, rtol=1e-3), True)

  def test_complex_conjugate_is_detected(self):
    rng = np.random.default_rng(6)
    values = (
        rng.standard_normal(5000) + 1j * rng.standard_normal(5000)
    ).astype(np.complex64)
    self.assertIs(_compare(values, np.conj(values), atol=1e-5), False)


_NAN = float("nan")
_INF = float("inf")


class ComplexNonFiniteTest(parameterized.TestCase):
  """Complex NaN and inf follow `numpy.allclose` on complex arrays."""

  @parameterized.product(
      pair=(
          (complex(_NAN, 1.0), complex(_NAN, 999999.0)),
          (complex(_NAN, 0.0), complex(0.0, _NAN)),
          (complex(_INF, _NAN), complex(0.0, _NAN)),
          (complex(_INF, 1.0), complex(_INF, 1.0)),
      ),
      dtype=(np.complex64, np.complex128),
  )
  def test_allclose_pair_matches(self, pair, dtype):
    reference = np.array([pair[0], 2.0 + 3.0j], dtype)
    candidate = np.array([pair[1], 2.0 + 3.0j], dtype)
    self.assertTrue(
        np.allclose(
            reference, candidate, rtol=_RTOL, atol=_ATOL, equal_nan=True
        )
    )
    self.assertIs(_compare(reference, candidate), True)

  def test_moved_nan_element_is_detected(self):
    reference = np.array([complex(_NAN, 1.0), 2.0 + 3.0j], np.complex64)
    candidate = np.array([2.0 + 3.0j, complex(1.0, _NAN)], np.complex64)
    self.assertIs(_compare(reference, candidate), False)

  def test_both_words_of_a_nan_element_are_counted(self):
    values = np.array([complex(_INF, _NAN), 1.0 + 1.0j], np.complex64)
    counts = _host_fingerprint(values)[fingerprint_lib.INT_KEY]
    self.assertEqual(counts[:3].tolist(), [2, 0, 0])


class StridedIntegerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("int64", np.int64),
      ("uint64", np.uint64),
  )
  def test_strided_view_equals_its_copy(self, dtype):
    view = np.arange(10, dtype=dtype)[::2]
    np.testing.assert_array_equal(
        _host_fingerprint(view)[fingerprint_lib.INT_KEY],
        _host_fingerprint(view.copy())[fingerprint_lib.INT_KEY],
    )


class IntegerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("int32", np.int32),
      ("uint32", np.uint32),
      ("int64", np.int64),
      ("uint64", np.uint64),
  )
  def test_word_sums_are_exact(self, dtype):
    info = np.iinfo(dtype)
    # The extreme values make any float or wrapping sum lose bits.
    values = np.full((fingerprint_lib.CHUNK,), info.max, dtype)
    values[::3] = info.min
    words = np.array(_int_words(values), dtype=np.int64)
    _, weights = fingerprint_lib.host_chunk_signs(_SEED, 0, 1)
    weights = weights[0].astype(np.int64)
    first_chunk = words[: fingerprint_lib.CHUNK]
    expected = [
        int(np.sum(weights * ((first_chunk >> shift) & 0xFF)))
        for shift in (0, 8, 16, 24)
    ]
    fingerprint = _host_fingerprint(values)
    self.assertEqual(
        fingerprint[fingerprint_lib.INT_KEY][:4].tolist(), expected
    )

  @parameterized.named_parameters(
      ("int8", np.int8),
      ("uint16", np.uint16),
      ("int32", np.int32),
      ("int64", np.int64),
  )
  def test_a_change_of_one_is_detected(self, dtype):
    values = np.arange(5000).astype(dtype)
    changed = values.copy()
    changed[4321] += 1
    self.assertIs(_compare(values, changed), False)

  def test_swapped_values_are_detected(self):
    values = np.arange(100, dtype=np.int32)
    swapped = values.copy()
    swapped[[3, 70]] = swapped[[70, 3]]
    self.assertIs(_compare(values, swapped), False)

  def test_bool_change_is_detected(self):
    values = np.arange(50) % 3 == 0
    changed = values.copy()
    changed[10] = not changed[10]
    self.assertIs(_compare(values, changed), False)


def _compare_with_seed(
    reference: Any, candidate: Any, seed: int
) -> bool | None:
  """Returns the `ok` value of `compare` with fingerprints of seed `seed`."""
  ok, _ = fingerprint_lib.compare(
      _host_fingerprint(reference, seed),
      _host_fingerprint(candidate, seed),
      fingerprint_lib.leaf_meta(reference),
      atol=_ATOL,
      rtol=_RTOL,
      equal_nan=True,
  )
  return ok


class SwapTest(absltest.TestCase):
  """One swap of two different values in a chunk is nearly always detected.

  A swap is missed only when both positions get the same weight, with
  probability 1 / 2048 per seed.
  """

  _SEEDS = range(20)

  def test_integer_swap_is_detected_for_nearly_all_seeds(self):
    values = np.arange(fingerprint_lib.CHUNK, dtype=np.int32)
    swapped = values.copy()
    swapped[[3, 70]] = swapped[[70, 3]]
    results = [
        _compare_with_seed(values, swapped, seed) for seed in self._SEEDS
    ]
    # None means "not checked", so only an explicit mismatch counts.
    detected = [ok is not None and not ok for ok in results]
    self.assertGreaterEqual(sum(detected), len(self._SEEDS) - 1)

  def test_non_finite_swap_is_detected_for_nearly_all_seeds(self):
    values = np.ones(100, np.float32)
    values[[1, 2]] = [np.nan, np.inf]
    swapped = values.copy()
    swapped[[1, 2]] = swapped[[2, 1]]
    results = [
        _compare_with_seed(values, swapped, seed) for seed in self._SEEDS
    ]
    # None means "not checked", so only an explicit mismatch counts.
    detected = [ok is not None and not ok for ok in results]
    self.assertGreaterEqual(sum(detected), len(self._SEEDS) - 1)

  def test_chunks_have_different_signs(self):
    signs, weights = fingerprint_lib.host_chunk_signs(_SEED, 0, 2)
    self.assertTrue(np.any(signs[0] != signs[1]))
    self.assertTrue(np.any(weights[0] != weights[1]))

  def test_weights_stay_in_range(self):
    _, weights = fingerprint_lib.host_chunk_signs(_SEED, 3, 70000)
    self.assertEqual((int(weights.min()), int(weights.max())), (1, 2048))


class NonFiniteTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.values = np.array([1.5, np.nan, np.inf, -np.inf, 2.5, -np.inf])

  def test_non_finite_values_count_as_zero(self):
    floats = _host_fingerprint(self.values.astype(np.float32))[
        fingerprint_lib.FLOAT_KEY
    ]
    self.assertEqual(floats[:2].tolist(), [4.0, 4.0])

  def test_non_finite_values_are_counted(self):
    counts = _host_fingerprint(self.values.astype(np.float32))[
        fingerprint_lib.INT_KEY
    ]
    self.assertEqual(counts[:3].tolist(), [1, 1, 2])

  def test_moved_nan_is_detected(self):
    moved = self.values.copy()
    moved[[1, 2]] = moved[[2, 1]]
    self.assertIs(
        _compare(self.values.astype(np.float32), moved.astype(np.float32)),
        False,
    )

  def test_nan_fails_without_equal_nan(self):
    values = self.values.astype(np.float32)
    fingerprint = _host_fingerprint(values)
    ok, detail = fingerprint_lib.compare(
        fingerprint,
        fingerprint,
        fingerprint_lib.leaf_meta(values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=False,
    )
    self.assertIs(ok, False)
    self.assertIn("equal_nan=False", detail)


class NarrowFloatTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bfloat16", jnp.bfloat16, "bfloat16"),
      ("float16", jnp.float16, "float16"),
      ("float8_e4m3fn", jnp.float8_e4m3fn, "float8_e4m3fn"),
      ("float8_e5m2", jnp.float8_e5m2, "float8_e5m2"),
  )
  def test_leaf_meta_names_the_dtype(self, dtype, name):
    leaf = jnp.ones((3, 5), dtype)
    self.assertEqual(fingerprint_lib.leaf_meta(leaf), [(name, 15)])

  @parameterized.named_parameters(
      ("bfloat16", ml_dtypes.bfloat16),
      ("float8_e4m3fn", ml_dtypes.float8_e4m3fn),
      ("float8_e5m2", ml_dtypes.float8_e5m2),
  )
  def test_fingerprint_equals_that_of_the_float32_values(self, dtype):
    values = np.random.default_rng(2).standard_normal(5000).astype(dtype)
    narrow = _host_fingerprint(values)
    wide = _host_fingerprint(values.astype(np.float32))
    np.testing.assert_array_equal(
        narrow[fingerprint_lib.FLOAT_KEY], wide[fingerprint_lib.FLOAT_KEY]
    )

  @parameterized.named_parameters(
      ("bfloat16", ml_dtypes.bfloat16),
      ("float8_e4m3fn", ml_dtypes.float8_e4m3fn),
      ("float8_e5m2", ml_dtypes.float8_e5m2),
  )
  def test_numpy_and_jax_leaves_give_equal_fingerprints(self, dtype):
    values = np.random.default_rng(2).standard_normal(5000).astype(dtype)
    from_numpy = _host_fingerprint(values)
    from_jax = _host_fingerprint(jnp.asarray(values))
    np.testing.assert_array_equal(
        from_numpy[fingerprint_lib.FLOAT_KEY],
        from_jax[fingerprint_lib.FLOAT_KEY],
    )

  @parameterized.named_parameters(
      ("bfloat16", ml_dtypes.bfloat16, 1e-2),
      ("float8_e4m3fn", ml_dtypes.float8_e4m3fn, 1e-3),
      ("float8_e5m2", ml_dtypes.float8_e5m2, 1e-3),
  )
  def test_sign_flip_is_detected(self, dtype, atol):
    reference, candidate = _sign_flipped(4)
    self.assertIs(
        _compare(reference.astype(dtype), candidate.astype(dtype), atol=atol),
        False,
    )

  @parameterized.named_parameters(
      ("float4_e2m1fn", ml_dtypes.float4_e2m1fn),
      ("float6_e2m3fn", ml_dtypes.float6_e2m3fn),
      ("float6_e3m2fn", ml_dtypes.float6_e3m2fn),
  )
  def test_zeros_are_detected_at_zero_tolerance(self, dtype):
    rng = np.random.default_rng(8)
    reference = rng.uniform(-1.0, 1.0, 5000).astype(dtype)
    candidate = np.zeros_like(reference)
    self.assertIs(_compare(reference, candidate, atol=0.0, rtol=0.0), False)

  def test_wrong_float8_e8m0fnu_scales_are_detected(self):
    rng = np.random.default_rng(8)
    reference = (2.0 ** -rng.integers(0, 10, 5000)).astype(
        ml_dtypes.float8_e8m0fnu
    )
    candidate = np.full_like(reference, 2.0**-127)
    self.assertIs(_compare(reference, candidate, atol=0.0, rtol=0.0), False)

  def test_precision_table_matches_finfo(self):
    precision = fingerprint_lib._FLOAT_PRECISION  # pylint: disable=protected-access
    for name, entry in precision.items():
      with self.subTest(name=name):
        component = name
        if name.startswith("complex"):
          # A complex dtype has the precision of its parts.
          component = f"float{int(name.removeprefix('complex')) // 2}"
        info = ml_dtypes.finfo(getattr(ml_dtypes, component, component))
        self.assertEqual(
            entry, (float(info.eps) / 2.0, float(info.smallest_subnormal))
        )

  def test_every_ml_dtypes_float_has_a_precision(self):
    precision = fingerprint_lib._FLOAT_PRECISION  # pylint: disable=protected-access
    names = [
        name
        for name in dir(ml_dtypes)
        if name.startswith(("float", "bfloat", "complex"))
        and isinstance(getattr(ml_dtypes, name), type)
    ]
    self.assertNotEmpty(names)
    self.assertEmpty([name for name in names if name not in precision])


class UnknownFloatTest(absltest.TestCase):
  """A floating-point dtype of unknown precision forces the full check."""

  def setUp(self):
    super().setUp()
    if np.dtype(np.longdouble).name == "float64":
      self.skipTest("long double is float64 on this platform")
    self.values = np.arange(10).astype(np.longdouble)

  def test_sample_is_flagged(self):
    self.assertTrue(fingerprint_lib.overflowed(_host_fingerprint(self.values)))

  def test_sums_are_not_compared(self):
    ok, detail = fingerprint_lib.compare(
        _host_fingerprint(self.values),
        _host_fingerprint(self.values * 2),
        fingerprint_lib.leaf_meta(self.values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIsNone(ok)
    self.assertIn("unknown precision", detail)

  def test_unknown_name_in_leaf_meta_is_not_compared(self):
    ok, detail = fingerprint_lib.compare(
        {
            fingerprint_lib.FLOAT_KEY: [1.0, 1.0, 1.0],
            fingerprint_lib.INT_KEY: [0] * 4,
        },
        {
            fingerprint_lib.FLOAT_KEY: [9.0, 9.0, 9.0],
            fingerprint_lib.INT_KEY: [0] * 4,
        },
        [("float9_e5m3", 5)],
        atol=0.0,
        rtol=0.0,
        equal_nan=True,
    )
    self.assertIsNone(ok)
    self.assertIn("unknown precision", detail)

  def test_packed_dtype_is_rejected(self):
    ok, detail = fingerprint_lib.compare(
        {
            fingerprint_lib.FLOAT_KEY: [0.0] * 3,
            fingerprint_lib.INT_KEY: [0] * 4,
        },
        {
            fingerprint_lib.FLOAT_KEY: [0.0] * 3,
            fingerprint_lib.INT_KEY: [0] * 4,
        },
        [("float4_e2m1fn_x2", 4)],
        atol=0.0,
        rtol=0.0,
        equal_nan=True,
    )
    self.assertIs(ok, False)
    self.assertIn("packs two values", detail)


class TreeTest(absltest.TestCase):

  def test_dict_keys_are_sorted(self):
    first, second = _previous_sample(2)
    np.testing.assert_array_equal(
        _host_fingerprint({"b": first, "a": second})[fingerprint_lib.FLOAT_KEY],
        _host_fingerprint({"a": second, "b": first})[fingerprint_lib.FLOAT_KEY],
    )

  def test_leaf_meta_follows_the_tree_order(self):
    outputs = {
        "b": (jnp.ones(3, jnp.int32), None, [jnp.ones((2, 2), jnp.bfloat16)]),
        "a": jnp.ones(7, jnp.float32),
    }
    self.assertEqual(
        fingerprint_lib.leaf_meta(outputs),
        [("float32", 7), ("int32", 3), ("bfloat16", 4)],
    )

  def test_leaf_meta_with_shape_tells_reshapes_apart(self):
    values = np.arange(32, dtype=np.float32)
    metas = [
        fingerprint_lib.leaf_meta_with_shape(values.reshape(shape))
        for shape in ((4, 8), (8, 4), (32,))
    ]
    self.assertEqual(metas[0], [("float32", 32, (4, 8))])
    self.assertLen({str(meta) for meta in metas}, 3)

  def test_compare_accepts_leaf_meta_with_shape_from_json(self):
    values = np.arange(32, dtype=np.float32).reshape(4, 8)
    meta = json.loads(json.dumps(fingerprint_lib.leaf_meta_with_shape(values)))
    fingerprint = _host_fingerprint(values)
    ok, detail = fingerprint_lib.compare(
        fingerprint, fingerprint, meta, atol=_ATOL, rtol=_RTOL, equal_nan=True
    )
    self.assertIs(ok, True, detail)

  def test_shape_that_does_not_match_the_size_fails(self):
    values = np.ones(32, np.float32)
    fingerprint = _host_fingerprint(values)
    ok, detail = fingerprint_lib.compare(
        fingerprint,
        fingerprint,
        [("float32", 32, (4, 4))],
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, False)
    self.assertIn("does not match its size", detail)

  def test_mixed_dict_keys_have_a_fixed_order(self):
    first = np.ones(3, np.float32)
    second = np.ones(2, np.int32)
    self.assertEqual(
        fingerprint_lib.leaf_meta({1: first, "x": second}),
        fingerprint_lib.leaf_meta({"x": second, 1: first}),
    )
    self.assertEqual(
        fingerprint_lib.leaf_meta({"x": second, 1: first}),
        [("float32", 3), ("int32", 2)],
    )

  def test_nested_tree_matches_itself(self):
    first, second = _previous_sample(2)
    outputs = {"x": (first, None), "y": [np.arange(9), {"z": second}]}
    self.assertIs(_compare(outputs, outputs), True)

  def test_change_in_a_nested_leaf_is_detected(self):
    first, second = _previous_sample(2)
    changed = np.arange(9)
    changed[4] = 99
    self.assertIs(
        _compare(
            {"x": first, "y": [np.arange(9), second]},
            {"x": first, "y": [changed, second]},
        ),
        False,
    )

  def test_no_leaves_give_empty_arrays(self):
    fingerprint = _host_fingerprint((None, {}))
    self.assertEqual(
        {key: value.size for key, value in fingerprint.items()},
        {fingerprint_lib.FLOAT_KEY: 0, fingerprint_lib.INT_KEY: 0},
    )

  def test_non_array_leaf_is_rejected(self):
    with self.assertRaisesRegex(TypeError, "not an array"):
      fingerprint_lib.leaf_meta({"x": "text"})


class SeedTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.outputs = _softmax(_logits(1))

  def test_same_seed_gives_same_fingerprint(self):
    first = _host_fingerprint(self.outputs, 5)
    second = _host_fingerprint(self.outputs, 5)
    np.testing.assert_array_equal(
        first[fingerprint_lib.FLOAT_KEY], second[fingerprint_lib.FLOAT_KEY]
    )

  def test_other_seed_changes_only_the_signed_sums(self):
    first = _host_fingerprint(self.outputs, 5)[fingerprint_lib.FLOAT_KEY]
    second = _host_fingerprint(self.outputs, 6)[fingerprint_lib.FLOAT_KEY]
    np.testing.assert_array_equal(first[0::3], second[0::3])
    self.assertFalse(np.any(first[2::3] == second[2::3]))

  def test_prng_key_gives_the_signs_of_its_seed(self):
    from_int = _host_fingerprint(self.outputs, 5)
    from_key = _host_fingerprint(self.outputs, jax.random.key(5))
    np.testing.assert_array_equal(
        from_int[fingerprint_lib.FLOAT_KEY], from_key[fingerprint_lib.FLOAT_KEY]
    )

  def test_host_signs_are_the_device_signs(self):
    values = np.ones((fingerprint_lib.CHUNK,), np.float32)
    signs, _ = fingerprint_lib.host_chunk_signs(5, 0, 1)
    signed_sum = _host_fingerprint(values, 5)[fingerprint_lib.FLOAT_KEY][2]
    self.assertEqual(signed_sum, 2 * int(signs[0].sum()) - signs[0].size)

  def test_bad_seeds_are_rejected(self):
    values = np.ones(3, np.float32)
    for key in ("5", None, 1.5, True, np.zeros((0,), np.uint32)):
      with self.subTest(key=repr(key)):
        with self.assertRaises(TypeError):
          fingerprint_lib.device_fingerprint(values, key)

  def test_bad_host_seed_is_rejected(self):
    with self.assertRaises(TypeError):
      fingerprint_lib.host_signs(True, 1)

  def test_fingerprint_runs_under_jit(self):
    jitted = jax.jit(fingerprint_lib.device_fingerprint)(
        jnp.asarray(self.outputs), jnp.uint32(5)
    )
    np.testing.assert_array_equal(
        fingerprint_lib.to_host(jitted)[fingerprint_lib.FLOAT_KEY],
        _host_fingerprint(self.outputs, 5)[fingerprint_lib.FLOAT_KEY],
    )


class OverflowTest(absltest.TestCase):

  def test_normal_outputs_are_not_flagged(self):
    self.assertFalse(
        fingerprint_lib.overflowed(_host_fingerprint(_softmax(_logits(1))))
    )

  def test_overflowed_sum_is_flagged(self):
    values = np.full((fingerprint_lib.CHUNK,), 1e38, np.float32)
    self.assertTrue(fingerprint_lib.overflowed(_host_fingerprint(values)))

  def test_overflowed_sum_cannot_be_compared(self):
    values = np.full((fingerprint_lib.CHUNK,), 1e38, np.float32)
    fingerprint = _host_fingerprint(values)
    ok, detail = fingerprint_lib.compare(
        fingerprint,
        fingerprint,
        fingerprint_lib.leaf_meta(values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIsNone(ok)
    self.assertIn("overflowed", detail)

  def test_finite_side_of_an_overflowed_pair_is_flagged(self):
    # The reference sum is finite and the candidate sum overflows, but the
    # pair is allclose: both must be kept so that the parent can check them.
    reference = np.full((fingerprint_lib.CHUNK,), 8.3e34, np.float32)
    candidate = reference * np.float32(1.0005)
    reference_fp = _host_fingerprint(reference)
    candidate_fp = _host_fingerprint(candidate)
    self.assertTrue(np.allclose(reference, candidate, rtol=_RTOL, atol=_ATOL))
    self.assertTrue(np.isfinite(reference_fp[fingerprint_lib.FLOAT_KEY]).all())
    self.assertEqual(
        [
            fingerprint_lib.overflowed(reference_fp),
            fingerprint_lib.overflowed(candidate_fp),
        ],
        [True, True],
    )

  def test_float64_values_beyond_float32_are_flagged(self):
    values = np.array([1.0, 1e300, 2.0])
    self.assertTrue(fingerprint_lib.overflowed(_host_fingerprint(values)))

  def test_undecidable_overflow_names_the_loose_tolerance(self):
    # Allclose holds at rtol=0.8, but only the candidate is flagged, so the
    # parent may lack the reference output. The detail says why.
    reference = np.array([0.4e38, 0.4e38], np.float32)
    candidate = np.array([2e38, 2e38], np.float32)
    self.assertTrue(np.allclose(reference, candidate, rtol=0.8, atol=0.0))
    ok, detail = fingerprint_lib.compare(
        _host_fingerprint(reference),
        _host_fingerprint(candidate),
        fingerprint_lib.leaf_meta(reference),
        atol=0.0,
        rtol=0.8,
        equal_nan=True,
    )
    self.assertIsNone(ok)
    self.assertIn("rtol=0.8", detail)

  def test_overflow_against_small_values_is_a_mismatch(self):
    reference = np.array([1.0, 1.0], np.float32)
    candidate = np.array([2e38, 2e38], np.float32)
    for rtol in (_RTOL, 0.8):
      with self.subTest(rtol=rtol):
        ok, detail = fingerprint_lib.compare(
            _host_fingerprint(reference),
            _host_fingerprint(candidate),
            fingerprint_lib.leaf_meta(reference),
            atol=0.0,
            rtol=rtol,
            equal_nan=True,
        )
        self.assertIs(ok, False)
        self.assertIn("too small for allclose", detail)

  def test_reference_overflow_against_small_values_is_a_mismatch(self):
    reference = np.array([2e38, 2e38], np.float32)
    candidate = np.array([1.0, 1.0], np.float32)
    ok, _ = fingerprint_lib.compare(
        _host_fingerprint(reference),
        _host_fingerprint(candidate),
        fingerprint_lib.leaf_meta(reference),
        atol=0.0,
        rtol=0.8,
        equal_nan=True,
    )
    self.assertIs(ok, False)

  def test_device_fingerprint_is_accepted(self):
    values = jnp.full((10,), 1e38, jnp.float32)
    self.assertTrue(
        fingerprint_lib.overflowed(
            fingerprint_lib.device_fingerprint(values, _SEED)
        )
    )

  def test_malformed_float_array_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "multiple of 3"):
      fingerprint_lib.overflowed({
          fingerprint_lib.FLOAT_KEY: np.zeros(4, np.float32),
          fingerprint_lib.INT_KEY: np.zeros(0, np.int32),
      })


class CompareInputTest(parameterized.TestCase):

  def test_json_lists_are_accepted(self):
    values = _softmax(_logits(1))
    fingerprint = _host_fingerprint(values)
    as_lists = {key: value.tolist() for key, value in fingerprint.items()}
    ok, detail = fingerprint_lib.compare(
        as_lists,
        as_lists,
        fingerprint_lib.leaf_meta(values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, True, detail)

  def test_size_mismatch_fails(self):
    values = np.ones(10, np.float32)
    ok, detail = fingerprint_lib.compare(
        _host_fingerprint(values),
        _host_fingerprint(values),
        [("float32", 5000)],
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, False)
    self.assertIn("leaf meta needs", detail)

  def test_missing_key_fails(self):
    values = np.ones(10, np.float32)
    fingerprint = _host_fingerprint(values)
    ok, _ = fingerprint_lib.compare(
        fingerprint,
        {fingerprint_lib.FLOAT_KEY: fingerprint[fingerprint_lib.FLOAT_KEY]},
        fingerprint_lib.leaf_meta(values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, False)

  @parameterized.product(
      name=("atol", "rtol"), value=(float("nan"), float("inf"), -1e-3)
  )
  def test_bad_tolerance_is_rejected(self, name, value):
    values = np.ones(10, np.float32)
    fingerprint = _host_fingerprint(values)
    atol = value if name == "atol" else _ATOL
    rtol = value if name == "rtol" else _RTOL
    with self.assertRaisesRegex(ValueError, name):
      fingerprint_lib.compare(
          fingerprint,
          fingerprint,
          fingerprint_lib.leaf_meta(values),
          atol=atol,
          rtol=rtol,
          equal_nan=True,
      )

  @parameterized.named_parameters(
      ("negative_size", [("float32", -4096), ("float32", 4096)]),
      ("bool_size", [("float32", True)]),
      ("float_size", [("float32", 1.5)]),
      ("int0", [("int0", 4)]),
      ("uint0", [("uint0", 4)]),
      ("one_item", [("float32",)]),
  )
  def test_malformed_leaf_meta_fails(self, meta):
    fingerprint = _host_fingerprint(np.ones(4096, np.float32))
    ok, detail = fingerprint_lib.compare(
        fingerprint, fingerprint, meta, atol=_ATOL, rtol=_RTOL, equal_nan=True
    )
    self.assertIs(ok, False)
    self.assertIn("malformed", detail)

  def test_float_values_in_the_int_array_fail(self):
    values = np.arange(10, dtype=np.int32)
    fingerprint = {
        key: value.tolist() for key, value in _host_fingerprint(values).items()
    }
    truncated = dict(fingerprint)
    truncated[fingerprint_lib.INT_KEY] = [
        word + 0.5 for word in fingerprint[fingerprint_lib.INT_KEY]
    ]
    ok, detail = fingerprint_lib.compare(
        fingerprint,
        truncated,
        fingerprint_lib.leaf_meta(values),
        atol=_ATOL,
        rtol=_RTOL,
        equal_nan=True,
    )
    self.assertIs(ok, False)
    self.assertIn("not integers", detail)


class PickCheckedSamplesTest(absltest.TestCase):

  def test_one_sample_per_block(self):
    picked = fingerprint_lib.pick_checked_samples(20, 4, run_key=9)
    self.assertEqual([sample // 5 for sample in picked], [0, 1, 2, 3])

  def test_pick_depends_only_on_the_arguments(self):
    self.assertEqual(
        fingerprint_lib.pick_checked_samples(50, 2, run_key=9, per_block=3),
        fingerprint_lib.pick_checked_samples(50, 2, run_key=9, per_block=3),
    )

  def test_other_run_key_gives_another_pick(self):
    picks = {
        tuple(fingerprint_lib.pick_checked_samples(100, 1, run_key=key))
        for key in range(10)
    }
    self.assertGreater(len(picks), 1)

  def test_bad_arguments_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "num_blocks"):
      fingerprint_lib.pick_checked_samples(10, 0, run_key=1)


if __name__ == "__main__":
  absltest.main()
