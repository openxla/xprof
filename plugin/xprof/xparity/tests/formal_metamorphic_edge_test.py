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
"""Edge case tests for the metamorphic check."""

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_eval
from xprof.xparity.formal import kernel_run
from xprof.xparity.formal import metamorphic

_SCOPE = findings.Scope(shapes=("f32[8,128]",), target="cpu")
_X = np.random.default_rng(0).standard_normal((8, 128)).astype(np.float32)
# Float32 values: just above the normal limit, and subnormal.
_TINY_PLUS = 2.0**-126 + 3 * 2.0**-149
_SUBNORMAL = 2.0**-137 + 2.0**-147


def _run(fn, args, budget_s=120.0):
  return metamorphic.run(fn, args, _SCOPE, reference=None, budget_s=budget_s)


def _double(x):
  return x * 2.0


def _minus_max(x):
  return x - jnp.max(x, axis=-1, keepdims=True)


def _assert_out_of_scope(test, result, prop):
  """Asserts that `prop` was not judged and that no rule failed."""
  test.assertIn(f"{prop}:out_of_scope", result.reasons)
  test.assertFalse(
      any(r.startswith(f"{prop}:analysis_error:") for r in result.reasons),
      result.reasons,
  )


class LinearityTest(absltest.TestCase):

  def test_huge_degree_does_not_raise_and_judges_nothing(self):
    result = _run(lambda x: x**350, (np.full((8, 128), 1.01, np.float32),))
    self.assertIn(f"{metamorphic.LINEARITY}:no_normal_elements", result.reasons)
    self.assertEmpty(result.findings)

  def test_checkpoint_body_gives_the_same_result(self):
    # `jax.checkpoint` traces to a call primitive (`remat_p` in
    # jax/_src/ad_checkpoint.py:549). The check evaluates its body.
    plain = _run(_double, (_X,))
    wrapped = _run(jax.checkpoint(_double), (_X,))
    self.assertEqual(plain.verdict, wrapped.verdict)
    self.assertEqual(plain.reasons, wrapped.reasons)

  def test_cast_that_narrows_the_exponent_is_not_homogeneous(self):
    def round_trip(x):
      return x.astype(jnp.float16).astype(jnp.float32)

    result = _run(round_trip, (_X * 1e-5,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_reduce_precision_that_narrows_the_exponent_is_not_homogeneous(self):
    def narrow(x):
      return jax.lax.reduce_precision(x, exponent_bits=5, mantissa_bits=10)

    result = _run(narrow, (_X,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_is_finite_of_a_scaled_value_has_no_degree(self):
    # (8 x)^2 can overflow where x^2 does not, so the predicate may flip.
    def guarded(x):
      return jnp.where(jnp.isfinite(x * x), x, 0.0)

    result = _run(guarded, (_X,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings)

  def test_underflow_to_zero_in_base_run_is_skipped(self):
    # In float16, x**4 underflows to 0.0 while (8*x)**4 is normal (~1e-4).
    x = np.full((8, 128), 0.0125, dtype=np.float16)
    result = _run(lambda a: a**4, (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(f"{metamorphic.LINEARITY}:no_normal_elements", result.reasons)

  def test_negative_huge_degree_underflow_is_skipped(self):
    # JAX computes x**-350 as 1 / x**350. (8 x)**350 overflows in the scaled
    # run, so the output has no degree.
    x = np.full((8, 128), 1.01, dtype=np.float32)
    result = _run(lambda a: a**-350, (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_gather_with_nonzero_fill_value_is_not_homogeneous(self):
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idx = np.array([0, 99], dtype=np.int32)

    def gather_nonzero(a):
      return a.at[idx].get(mode="fill", fill_value=5.0)

    result = _run(gather_nonzero, (x,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_gather_with_zero_fill_value_remains_homogeneous(self):
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idx = np.array([0, 99], dtype=np.int32)

    def gather_zero(a):
      return a.at[idx].get(mode="fill", fill_value=0.0)

    result = _run(gather_zero, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertTrue(
        any(
            r.startswith(f"{metamorphic.LINEARITY}:inputs=[0]:pass")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_clamped_linearity_mismatch_not_dropped_by_unscaled_range(self):
    x = np.array([0.0, 0.5], dtype=np.float16)

    def ref(a):
      return a**4

    def buggy(a):
      return jnp.minimum(a**4, np.float16(0.0625))

    result = metamorphic.run(buggy, (x,), _SCOPE, reference=ref, budget_s=120.0)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual([f.rule for f in result.findings], [metamorphic.LINEARITY])

  def test_dot_whose_products_overflow_when_scaled_is_not_homogeneous(self):
    # 1e37 * 10 - 1e37 * 10 is 0, but 8e37 * 10 overflows to inf, and
    # inf - inf is NaN, so the comparison flips in the scaled run.
    x = np.array([[1e37, -1e37]], dtype=np.float32)
    w = np.array([[10.0], [10.0]], dtype=np.float32)
    result = _run(lambda a: jnp.where((a @ w) == 0.0, a, 0.0), (x,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_degree_beyond_the_ldexp_range_does_not_raise(self):
    # The degree 2**70 gives a scale exponent beyond the C long range of
    # np.ldexp. 1**d is 1, and 8**d overflows, so no element is judged.
    x = np.ones((8, 128), dtype=np.float32)
    result = _run(lambda a: jax.lax.integer_pow(a, 2**70), (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(f"{metamorphic.LINEARITY}:no_normal_elements", result.reasons)

  def test_dot_whose_products_underflow_when_scaled_down_is_not_homogeneous(
      self,
  ):
    # The products cancel to 0 in the base run. 1 / (8 x) scales them into
    # the subnormal range, where they round, so the sum is not 0 there.
    x = np.ones((1, 3), dtype=np.float32)
    u = np.float32(2.0**-126 + 3 * 2.0**-149)
    w = np.array([[u], [u], [-2 * u]], dtype=np.float32)
    result = _run(lambda a: jnp.sign((1.0 / a) @ w) * a, (x,))
    self.assertEmpty(result.findings, result)

  def test_negative_degree_dot_output_with_underflowing_products_is_skipped(
      self,
  ):
    # 1 / (8 x) scales the small products further into the subnormal range,
    # where they round or flush. The output stays normal, so a check of the
    # output element cannot see the lost bits.
    x = np.ones((1, 3), dtype=np.float32)
    w = np.array([[2.0**-123], [_SUBNORMAL], [_SUBNORMAL]], dtype=np.float32)
    result = _run(lambda a: (1.0 / a) @ w, (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_positive_degree_dot_with_subnormal_product_is_skipped(self):
    # a * 2**-149 is subnormal in the base run, so it rounds on a coarse
    # grid. 8 a * 2**-149 rounds on a finer grid, so the output may not
    # scale exactly.
    x = np.full((1, 2), 1.5 + 2.0**-23, dtype=np.float32)
    w = np.array([[2.0**-126], [2.0**-149]], dtype=np.float32)
    result = _run(lambda a: a @ w, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_sum_with_subnormal_partial_sum_is_skipped(self):
    # The partial sum 2**-125 - 1.75 * 2**-126 = 2**-128 is subnormal in the
    # base run and normal in the scaled run. A CPU that flushes subnormals
    # drops it in the base run only.
    x = np.array([[2.0**-125, -1.75 * 2.0**-126, 2.0**-120]], np.float32)
    result = _run(lambda a: jnp.sum(a, axis=-1), (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_add_that_flushes_to_zero_is_skipped(self):
    # The first add gives the subnormal 2**-128. The CPU flushes it to 0 in
    # the base run, but keeps 8 times it, a normal value, in the scaled run.
    x = np.array([[2.0**-125, -1.75 * 2.0**-126, 2.0**-120]], np.float32)
    result = _run(lambda a: (a[:, :1] + a[:, 1:2]) + a[:, 2:], (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )

  def test_negative_power_with_subnormal_intermediate_is_skipped(self):
    # JAX computes x**-2 as 1 / (x * x). Here x * x is subnormal in the base
    # run and normal in the scaled run, so it rounds on another grid, though
    # the output is normal in both runs.
    x = np.array([[(1.5 + 2.0**-22) * 2.0**-64]], dtype=np.float32)
    result = _run(lambda a: jax.lax.integer_pow(a, -2), (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_dot_with_subnormal_base_products_is_skipped(self):
    # Each base product 2**-128 + 2**-151 is subnormal and rounds to 2**-128.
    # The scaled products are normal and exact, so the sums do not scale.
    x = np.full((1, 4), 2.0**-100, dtype=np.float32)
    w = np.full((4, 1), 2.0**-28 + 2.0**-51, dtype=np.float32)
    result = _run(lambda a: a @ w, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_dot_with_a_narrow_algorithm_is_not_homogeneous(self):
    # F16_F16_F32 casts the operands to float16. 1e-5 is subnormal in
    # float16, but 8e-5 is normal, so the output does not scale exactly.
    x = np.array([[1e-5]], dtype=np.float32)
    w = np.array([[1.0]], dtype=np.float32)

    def kernel(a):
      return jax.lax.dot_general(
          a,
          w,
          (((1,), (0,)), ((), ())),
          precision=jax.lax.DotAlgorithmPreset.F16_F16_F32,
      )

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_dot_whose_accumulation_type_is_narrow_is_not_homogeneous(self):
    # F16_F16_F16 accumulates in float16, though the result is float32. The
    # base product 2**-16 * (1 + 2**-10) is subnormal in float16, but 8
    # times it is normal, so the output does not scale exactly.
    x = np.array([[2.0**-8]], dtype=np.float16)
    w = np.array([[2.0**-8 * (1.0 + 2.0**-10)]], dtype=np.float16)

    def kernel(a):
      return jax.lax.dot_general(
          a,
          w,
          (((1,), (0,)), ((), ())),
          precision=jax.lax.DotAlgorithmPreset.F16_F16_F16,
          preferred_element_type=jnp.float32,
      )

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_mul_with_a_narrow_out_dtype_is_not_homogeneous(self):
    # mul with out_dtype casts both operands first. 1e-5 is subnormal in
    # float16, and 0.5 truncates to 0 in int32, but 8 times each does not.
    x = np.array([1e-5, 0.5], dtype=np.float32)
    kernels = {
        "float16": lambda a: jax.lax.mul(
            a, np.float32(1024.0), out_dtype=jnp.float16
        ),
        "int32": (
            lambda a: jax.lax.mul(
                a, np.float32(1.0), out_dtype=jnp.int32
            ).astype(jnp.float32)
        ),
    }
    for name, kernel in kernels.items():
      with self.subTest(name):
        result = _run(kernel, (x,))
        self.assertNotIn(
            metamorphic.LINEARITY, [f.rule for f in result.findings], result
        )
        _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_bfloat16_dot_algorithm_near_the_bfloat16_max_is_skipped(self):
    # bfloat16 has the exponent range of float32 but a smaller max. 8 x stays
    # finite in float32. BF16_BF16_F32 casts 8 x to bfloat16, which rounds it
    # to inf, so d < x is True in the base run and False in the scaled run.
    x = np.array([[4.246e37]], dtype=np.float32)
    w = np.array([[0.5]], dtype=np.float32)

    def kernel(a):
      d = jax.lax.dot_general(
          a,
          w,
          (((1,), (0,)), ((), ())),
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
      )
      return jnp.where(d < a, a, np.float32(0.0))

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_mul_with_a_bfloat16_out_dtype_near_the_bfloat16_max_is_skipped(
      self,
  ):
    # mul with out_dtype casts 8 x to bfloat16 first, which rounds it to inf.
    x = np.array([[4.246e37]], dtype=np.float32)
    w = np.array([[0.5]], dtype=np.float32)

    def kernel(a):
      d = jax.lax.mul(a, w, out_dtype=jnp.bfloat16).astype(jnp.float32)
      return jnp.where(d < a, a, np.float32(0.0))

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_reduce_precision_of_the_mantissa_near_its_max_is_skipped(self):
    # Fewer mantissa bits also lower the largest finite value. 8 x rounds to
    # inf with 7 mantissa bits. This cast has a result to test: x rounds up
    # to 2**125, and 8 times that leaves the float32 range, so the check
    # skips the output.
    x = np.array([[4.246e37]], dtype=np.float32)

    def kernel(a):
      return jax.lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7) - a

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_cancelled_sum_of_a_negative_degree_is_skipped(self):
    # The reference sum cancels to 0 in each run. The kernel adds the even
    # terms first. In the base run they overflow and s is NaN. In the run
    # with 8 x they are finite and s is 0, so the predicate flips.
    x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)

    def reference(a):
      t = 2e38 / a
      return jnp.where(jnp.sum(t) == 0.0, t, np.float32(0.0))

    def kernel(a):
      t = 2e38 / a
      s = jnp.sum(t[0::2]) + jnp.sum(t[1::2])
      return jnp.where(s == 0.0, t, np.float32(0.0))

    result = metamorphic.run(
        kernel, (x,), _SCOPE, reference=reference, budget_s=120.0
    )
    self.assertNotIn(
        metamorphic.LINEARITY, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.LINEARITY)

  def test_product_that_rounds_up_to_tiny_is_skipped(self):
    # 11 * 2**-10 * c is just below the smallest normal float16 and rounds up
    # to it on the coarse subnormal grid. 8 times that value rounds down on
    # the finer normal grid, so the output does not scale exactly.
    x = np.array([11 * 2.0**-10], dtype=np.float16)
    c = np.float16(1489 * 2.0**-18)
    kernels = {
        "product": lambda a: a * c,
        "doubled": lambda a: (a * c) * np.float16(2.0),
    }
    for name, kernel in kernels.items():
      with self.subTest(name):
        result = _run(kernel, (x,))
        self.assertNotIn(
            metamorphic.LINEARITY, [f.rule for f in result.findings], result
        )

  def test_float64_subnormal_under_x32_skips_linearity(self):
    if jax.config.jax_enable_x64:
      self.skipTest("Only applies when jax_enable_x64 is False")
    x = np.array([[1e-40, 1.0]], dtype=np.float64)
    result = _run(lambda a: a * 1e10, (x,))
    self.assertIn(
        f"{metamorphic.LINEARITY}:input_0_leaves_normal_range", result.reasons
    )
    self.assertEmpty(result.findings, result)


class RunnerTest(absltest.TestCase):

  def test_zero_budget_skips_the_base_run(self):
    with mock.patch.object(
        kernel_run, "run_interpret", autospec=True
    ) as run_interpret:
      result = _run(_double, (_X,), budget_s=0.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertIn("budget_exceeded_before_base_run", result.reasons)
    run_interpret.assert_not_called()

  def test_run_with_another_output_shape_is_unknown(self):
    real_run = kernel_run.run_interpret
    calls = []

    def shape_changes_after_base(fn, args, **kwargs):
      calls.append(1)
      out = real_run(fn, args, **kwargs)
      return out if len(calls) == 1 else [o[:-1] for o in out]

    with mock.patch.object(
        kernel_run,
        "run_interpret",
        autospec=True,
        side_effect=shape_changes_after_base,
    ):
      result = _run(_double, (_X,))
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertIn(
        f"{metamorphic.BATCH}:output_shape_mismatch:0", result.reasons
    )
    self.assertIn(
        f"{metamorphic.LINEARITY}:output_shape_mismatch:0", result.reasons
    )

  def test_decider_evaluates_jaxpr_once_across_all_candidates(self):
    def dot_add(a, b, c):
      return a + b + c

    args = (_X, _X * 2.0, _X * 3.0)
    with mock.patch.object(
        jaxpr_eval, "evaluate", wraps=jaxpr_eval.evaluate
    ) as evaluate_mock:
      result = _run(dot_add, args)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(evaluate_mock.call_count, 1)

  def test_plans_over_the_run_limit_are_reported(self):
    # Each of the 3 inputs gives a shift plan, but only 2 plans run for each
    # property. The third plan gets a reason, so the skip is visible.
    result = _run(lambda a, b, c: a + b + c, (_X, _X * 2.0, _X * 3.0))
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:inputs=[2]:skipped_run_limit",
        result.reasons,
    )

  def test_signed_zero_constant_is_not_constant_along_the_batch_axis(self):
    # c holds +0 and -0. They compare equal, but 1 / (a * c) gives +inf and
    # -inf, so c is not the same along axis 0.
    a = np.array([1.0, 2.0], np.float32)
    c = np.array([0.0, -0.0], np.float32)
    result = _run(lambda v: 1.0 / (v * c), (a,))
    self.assertNotIn(
        metamorphic.BATCH, [f.rule for f in result.findings], result
    )

  def test_host_callback_in_the_walked_function_is_not_run(self):
    # The analysis must not run a host callback of the reference. A callback
    # without operands is not a constant either.
    calls = []

    def host_scale(v):
      calls.append("pure")
      return np.asarray(v) * 2.0

    def host_constant():
      calls.append("debug")

    def pure_reference(x):
      shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
      return jax.pure_callback(host_scale, shape, x)

    def debug_reference(x):
      # A callback without operands must not be taken for a constant.
      jax.debug.callback(host_constant)
      return x * 2.0

    references = {
        "pure_callback": pure_reference,
        "debug_callback": debug_reference,
    }
    for name, reference in references.items():
      with self.subTest(name):
        result = metamorphic.run(
            _double, (_X,), _SCOPE, reference=reference, budget_s=120.0
        )
        self.assertEmpty(calls)
        self.assertEmpty(result.findings, result)
        self.assertTrue(
            any(f"unsupported_primitive:{name}" in r for r in result.reasons),
            result.reasons,
        )

  def test_findings_are_report_only(self):
    x = np.array([0.0, 0.5], dtype=np.float16)

    def ref(a):
      return a**4

    def buggy(a):
      return jnp.minimum(a**4, np.float16(0.0625))

    result = metamorphic.run(buggy, (x,), _SCOPE, reference=ref, budget_s=120.0)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    for finding in result.findings:
      self.assertEqual(finding.severity, findings.Severity.WARNING)
      self.assertTrue(finding.witness["report_only"])
      self.assertTrue(finding.message.startswith("Report only."))
    self.assertTrue(
        any(a.startswith("report only:") for a in result.scope.assumptions)
    )

  def test_optional_none_argument_is_supported(self):
    def add_optional(a, mask, b):
      del mask
      return a + b

    result = _run(add_optional, (_X, None, _X * 0.5))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_vmapped_pallas_kernel_runs_and_passes(self):
    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...] * 2.0

    def single(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid=(1,),
          in_specs=[pl.BlockSpec(x.shape, lambda i: (i, 0))],
          out_specs=pl.BlockSpec(x.shape, lambda i: (i, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(x)

    x = np.linspace(0.5, 2.0, 2 * 8 * 128, dtype=np.float32).reshape(2, 8, 128)
    result = metamorphic.run(
        jax.vmap(single),
        (x,),
        _SCOPE,
        reference=lambda a: a * 2.0,
        budget_s=120.0,
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn(
        "vmapped grid axes marked parallel, as the TPU lowering does",
        result.scope.assumptions,
    )

  def test_batch_size_two_uses_non_identity_permutation(self):
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    def position_dependent(a):
      offset = jnp.array([[0.0], [10.0]], dtype=jnp.float32)
      return a + offset

    result = metamorphic.run(
        position_dependent,
        (x,),
        _SCOPE,
        reference=_double,
        budget_s=120.0,
    )
    batch_findings = [f for f in result.findings if f.rule == metamorphic.BATCH]
    self.assertLen(batch_findings, 1, result)
    self.assertEqual(batch_findings[0].witness["permutation"], [1, 0])

  def test_opaque_call_in_reference_is_not_run(self):
    def reference(a):
      return jax.ffi.ffi_call(
          "xparity_test_missing_target", jax.ShapeDtypeStruct(a.shape, a.dtype)
      )(a)

    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      result = metamorphic.run(
          _double, (_X,), _SCOPE, reference=reference, budget_s=120.0
      )
    bound = [call.args[0].primitive.name for call in bind.call_args_list]
    self.assertNotIn("ffi_call", bound)
    self.assertEmpty(result.findings, result)
    self.assertIn(
        f"{metamorphic.LINEARITY}:undecided:unsupported_primitive:ffi_call",
        result.reasons,
    )

  def test_opaque_call_inside_control_flow_is_not_run(self):
    def opaque(a):
      return jax.ffi.ffi_call(
          "xparity_test_missing_target", jax.ShapeDtypeStruct(a.shape, a.dtype)
      )(a)

    def in_cond(a):
      return jax.lax.cond(a[0, 0] > 0.0, opaque, lambda t: t, a)

    def in_scan(a):
      def step(carry, row):
        return carry, opaque(row)

      return jax.lax.scan(step, np.float32(0.0), a)[1]

    for name, reference in (("cond", in_cond), ("scan", in_scan)):
      with self.subTest(name=name):
        with mock.patch.object(
            jaxpr_eval, "bind", wraps=jaxpr_eval.bind
        ) as bind:
          result = metamorphic.run(
              _double, (_X,), _SCOPE, reference=reference, budget_s=120.0
          )
        bound = {call.args[0].primitive.name for call in bind.call_args_list}
        self.assertNotIn(name, bound)
        self.assertEmpty(result.findings, result)
        self.assertIn(
            f"{metamorphic.LINEARITY}:undecided:unsupported_primitive:ffi_call",
            result.reasons,
        )

  def test_batch_output_axis_mismatch_skips_second_run(self):
    x = np.ones((4, 8), dtype=np.float32)
    runner = metamorphic._Runner(  # pylint: disable=protected-access
        fn=_double,
        args=(x,),
        base=[np.ones((2, 8), dtype=np.float32)],
        scope=_SCOPE,
        location="kernel",
    )
    plan = metamorphic._Plan(  # pylint: disable=protected-access
        prop=metamorphic.BATCH,
        inputs=(0,),
        expected=(0,),
        how="test",
    )
    with mock.patch.object(
        kernel_run, "run_interpret", autospec=True
    ) as run_interpret:
      outcome = runner.run(plan)
    self.assertEqual(outcome, f"{metamorphic.BATCH}:output_axis_mismatch:0")
    run_interpret.assert_not_called()


def _log_exp_guarded(x):
  return jnp.where(jnp.isfinite(jnp.log(jnp.exp(x))), _minus_max(x), 0.0)


def _near_max_invariant(x):
  big = float(jnp.finfo(np.float32).max)
  inv = _minus_max(x) * 0.0 + np.float32(big)
  return jnp.where(jnp.isfinite(inv), _minus_max(x), 0.0)


class ShiftTest(parameterized.TestCase):

  def test_small_invariant_output_has_a_tolerance_floor(self):
    # The outputs are 0 and about -0.001, but x + 100 rounds by about 4e-6.
    x = np.tile(np.array([[1.0, 0.999]], np.float32), (8, 1))
    result = _run(_minus_max, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_float64_input_under_x32_canonicalizes_shift_tolerance(self):
    if jax.config.jax_enable_x64:
      self.skipTest("Only applies when jax_enable_x64 is False")
    x = np.array([[1.0, 0.999]], dtype=np.float64)
    result = _run(_minus_max, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEmpty(result.findings, result)

  def test_bfloat16_input_is_too_coarse_to_shift(self):
    result = _run(_minus_max, (_X.astype(jnp.bfloat16),))
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:input_0_precision_too_low", result.reasons
    )
    self.assertEmpty(result.findings)

  @parameterized.named_parameters(
      (
          "is_finite_of_scaled",
          lambda x: jnp.where(jnp.isfinite(jnp.exp(x)), _minus_max(x), 0.0),
      ),
      (
          "coarser_cast_of_shifted",
          lambda x: jax.nn.softmax(x.astype(jnp.bfloat16).astype(jnp.float32)),
      ),
      (
          "reduce_precision_of_shifted",
          lambda x: jax.nn.softmax(
              jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
          ),
      ),
      (
          "coarser_cast_of_invariant",
          lambda x: _minus_max(x).astype(jnp.bfloat16).astype(jnp.float32),
      ),
      (
          "float_to_int_cast_of_invariant",
          lambda x: _minus_max(x).astype(jnp.int32),
      ),
      ("sign_of_scaled", lambda x: jnp.sign(1.0 / jnp.exp(x))),
      ("sign_of_invariant", lambda x: jnp.sign(_minus_max(x))),
      ("floor_of_invariant", lambda x: jnp.floor(_minus_max(x))),
      ("ceil_of_invariant", lambda x: jnp.ceil(_minus_max(x))),
      ("round_of_invariant", lambda x: jnp.round(_minus_max(x))),
      ("remainder_of_invariant", lambda x: jnp.remainder(_minus_max(x), 1.0)),
      ("is_finite_of_log_exp_overflow", _log_exp_guarded),
      ("is_finite_of_near_max_invariant", _near_max_invariant),
  )
  def test_unsafe_op_is_not_shift_judged(self, fn):
    result = _run(fn, (_X,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings)

  def test_close_comparison_under_shift_is_not_shift_judged(self):
    x = np.array([[1.0, 1.0 - 1e-6]], dtype=np.float32)

    def pick_max(a):
      return jnp.where(a == jnp.max(a, axis=-1, keepdims=True), 1.0, 0.0)

    result = _run(pick_max, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings)

  def test_well_separated_comparison_remains_shift_invariant(self):
    x = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    def safe_mask(a):
      shifted = _minus_max(a)
      return jnp.where(shifted > -10.0, shifted, 0.0)

    result = _run(safe_mask, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertTrue(
        any(
            r.startswith(f"{metamorphic.SHIFT_RULE}:inputs=[0]:pass")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_is_finite_of_near_max_shifted_value_is_not_shift_judged(self):
    x = np.array([[10.0, 11.0], [12.0, 13.0]], dtype=np.float16)

    def near_overflow(a):
      shifted = a + np.float16(65450.0)
      return jnp.where(jnp.isfinite(shifted), _minus_max(a), 0.0)

    result = _run(near_overflow, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings)

  def test_is_finite_of_overflowed_shifted_value_is_not_shift_judged(self):
    x = np.array([[-50.0, -51.0], [-52.0, -53.0]], dtype=np.float16)

    def underflowed_to_neg_inf(a):
      shifted = a - np.float16(65504.0)
      return jnp.where(jnp.isfinite(shifted), np.float16(10.0), np.float16(0.0))

    result = _run(underflowed_to_neg_inf, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)
    self.assertFalse(
        any(
            r.startswith(f"{metamorphic.SHIFT_RULE}:analysis_error:")
            for r in result.reasons
        ),
        result.reasons,
    )

  @parameterized.named_parameters(
      ("neg_one", lambda a: jax.lax.select_n(jnp.int32(-1), a, a)),
      (
          "neg_two",
          lambda a: jax.lax.select_n(jnp.int32(-2), a, jnp.zeros_like(a)),
      ),
      (
          "past_end",
          lambda a: jax.lax.select_n(jnp.int32(5), a, jnp.zeros_like(a)),
      ),
      ("single_case_true", lambda a: jax.lax.select_n(jnp.bool_(True), a)),
  )
  def test_select_n_out_of_range_selector_is_not_shift_judged(self, fn):
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    result = _run(fn, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)
    self.assertFalse(
        any(
            r.startswith(f"{metamorphic.SHIFT_RULE}:analysis_error:")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_select_n_uint64_max_selector_is_mixed(self):
    rule = metamorphic._ShiftRule(margin=1e-4)  # pylint: disable=protected-access
    selector = np.array([2**64 - 1], dtype=np.uint64)
    dummy = np.array([1.0], dtype=np.float32)
    state = rule._select(  # pylint: disable=protected-access
        values=(selector, dummy, dummy),
        states=(
            metamorphic._CONST,  # pylint: disable=protected-access
            metamorphic._SHIFTED,  # pylint: disable=protected-access
            metamorphic._CONST,  # pylint: disable=protected-access
        ),
    )
    self.assertEqual(
        state, metamorphic._MIXED  # pylint: disable=protected-access
    )

  def test_amplified_invariant_comparison_is_not_shift_judged(self):
    # x + 100 rounds both elements to 101, so the difference -3e-6 becomes
    # 0. The factor 1e5 makes that rounding error larger than the margin.
    x = np.array([[1.0, 0.999997]], dtype=np.float32)

    def scaled_mask(a):
      diff = _minus_max(a) * np.float32(1e5)
      return jnp.where(diff < np.float32(-0.15), np.float32(1.0), 0.0)

    result = _run(scaled_mask, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_amplified_invariant_output_is_not_shift_judged(self):
    # x + 100 rounds the difference -3e-6 to 0. The factor 1e5 makes the
    # output move by 0.3, far above the tolerance of the shift rounding.
    x = np.array([[1.0, 0.999997]], dtype=np.float32)
    result = _run(lambda a: _minus_max(a) * np.float32(1e5), (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:output_0_amplified", result.reasons
    )
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)

  def test_tight_output_is_judged_next_to_an_amplified_output(self):
    x = np.array([[1.0, 0.999997]], dtype=np.float32)

    def two_outputs(a):
      diff = _minus_max(a)
      return diff, diff * np.float32(1e5)

    result = _run(two_outputs, (x,))
    self.assertEmpty(result.findings, result)
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:output_1_amplified", result.reasons
    )
    self.assertTrue(
        any(
            r.startswith(f"{metamorphic.SHIFT_RULE}:inputs=[0]:pass")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_amplified_intermediate_that_overflows_is_not_a_finding(self):
    # The base intermediate is -2.5e38. x + 100 rounds the difference from
    # -5e-6 to -7.6e-6, so the intermediate overflows to -inf there, and the
    # factor 1e-44 cannot bring it back.
    x = np.array([[1.0, 0.999995]], dtype=np.float32)

    def fn(a):
      big = (_minus_max(a) * np.float32(1e30)) * np.float32(5e13)
      return big * np.float32(1e-44)

    result = _run(fn, (x,))
    self.assertEmpty(result.findings, result)

  def test_intermediate_that_overflows_in_the_base_run_is_not_a_finding(self):
    # The base intermediate is -3e39, so it overflows to -inf. x + 100 rounds
    # the difference to 0, so it is 0 in the shifted run.
    x = np.array([[1.0, 0.999997]], dtype=np.float32)

    def fn(a):
      big = (_minus_max(a) * np.float32(1e30)) * np.float32(1e15)
      return big * np.float32(1e-45)

    result = _run(fn, (x,))
    self.assertEmpty(result.findings, result)

  def test_sum_with_overflowing_shifted_partial_sums_is_not_a_finding(self):
    # Each term is -5e37 in the base run and -7.6e37 in the shifted run, so
    # five of them overflow there before the negated terms cancel them.
    x = np.array([[1.0, 0.999995]], dtype=np.float32)

    def fn(a):
      term = (_minus_max(a)[:, 1:2] * np.float32(1e30)) * np.float32(1e13)
      terms = jnp.concatenate([term] * 5 + [-term] * 5, axis=-1)
      return jnp.sum(terms, axis=-1) * np.float32(1e-44)

    result = _run(fn, (x,))
    self.assertEmpty(result.findings, result)

  def test_large_offset_rounding_is_not_a_finding(self):
    # x + 1e4 rounds to a 2**-10 grid, which is far coarser than the shift
    # rounding of x. The magic number 1.5 * 2**23 rounds to an integer.
    big = np.float32(1e4)
    magic = np.float32(12582912.0)
    near = np.array([[0.0, 2.0**-11 + 2.0**-20]], dtype=np.float32)
    half = np.array([[1.0, 0.5 - 2.0**-20]], dtype=np.float32)
    cases = (
        ("minus_max", lambda a: _minus_max(a + big), near),
        ("softmax", lambda a: jax.nn.softmax(a + big, axis=-1), near),
        ("magic", lambda a: (_minus_max(a) + magic) - magic, half),
    )
    for name, fn, x in cases:
      with self.subTest(name=name):
        self.assertEmpty(_run(fn, (x,)).findings)

  def test_shifted_output_near_minus_half_shift_is_not_a_finding(self):
    # x + 1852 rounds to a 2**-12 grid near 2048. The output is near -50, so
    # the output term of the runner uses 50, not 50 + SHIFT.
    x = np.array([[196.00035095214844]], dtype=np.float32)
    result = _run(lambda a: (a + np.float32(1852.0)) - np.float32(2098.0), (x,))
    self.assertEmpty(result.findings, result)

  def test_exp_of_amplified_invariant_is_not_a_finding(self):
    # exp moves by exp(d) - 1, which is far above d for this large d.
    x = np.array([[1.0, 1.0 - 2.0**-18 + 2.0**-24]], dtype=np.float32)

    def fn(a):
      e = jnp.exp(np.float32(1e6) * _minus_max(a))
      return np.float32(1.7e-4) * jax.lax.slice(e, (0, 1), (1, 2))

    self.assertEmpty(_run(fn, (x,)).findings)

  def test_operand_near_zero_guard_is_not_a_finding(self):
    # d is 15 * 2**-19 in the base run and 2**-16 in the shifted run, so
    # 1 / d and log(d) move by more than their first-order bounds.
    x = np.array([[28.0 + 20 * 2.0**-19, 28.0 + 5 * 2.0**-19]], np.float32)

    def d(a):
      return jax.lax.slice(a, (0, 0), (1, 1)) - jax.lax.slice(a, (0, 1), (1, 2))

    cases = (
        ("div", lambda a: np.float32(3.2e-9) / d(a)),
        ("log", lambda a: np.float32(1.14e-4) * jnp.log(d(a))),
    )
    for name, fn in cases:
      with self.subTest(name=name):
        self.assertEmpty(_run(fn, (x,)).findings)

  def test_is_finite_of_amplified_invariant_is_not_shift_judged(self):
    # The base value is -2.5e38. x + 100 rounds the difference from -5e-6
    # to -7.6e-6, so the scaled value overflows to -inf.
    x = np.array([[1.0, 0.999995]], dtype=np.float32)

    def guard(a):
      big = (_minus_max(a) * np.float32(1e30)) * np.float32(5e13)
      return jnp.where(jnp.isfinite(big), np.float32(1.0), 0.0)

    result = _run(guard, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_dot_with_cancelling_shifted_products_is_not_a_finding(self):
    # The base products cancel. With x + 100 a product or a partial sum is
    # above the float32 max, though each operand and the result are not.
    a = np.full((4,), -11.5, dtype=np.float32)
    w = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    x = np.array([[-12.0, -12.0]], dtype=np.float32)
    v = np.array([[3.0], [-2.0]], dtype=np.float32)

    def cancel(t):
      e = jnp.exp(t)
      return jnp.log(jnp.dot(e, w) + e[0])

    cases = (
        ("cancel", cancel, a),
        ("product", lambda t: jnp.log(jnp.exp(t) @ v), x),
    )
    for name, fn, arg in cases:
      with self.subTest(name=name):
        result = _run(fn, (arg,))
        self.assertEmpty(result.findings, result)

  def test_sum_with_cancelling_shifted_terms_is_not_a_finding(self):
    x = np.array([-12.0], dtype=np.float32)
    y = np.full((1, 12), -15.0, dtype=np.float32)
    w = np.array([10.0] * 6 + [-10.0] * 5 + [-9.9], dtype=np.float32)

    def concat_sum(t):
      e = jnp.exp(t)
      return jnp.log(jnp.sum(jnp.concatenate([e, e, e, e, -e, -e, -e])))

    cases = (
        ("concatenate", concat_sum, x),
        ("weighted", lambda t: jnp.log(jnp.sum(jnp.exp(t) * w, axis=-1)), y),
    )
    for name, fn, arg in cases:
      with self.subTest(name=name):
        result = _run(fn, (arg,))
        self.assertEmpty(result.findings, result)

  def test_shrinking_factor_that_underflows_is_not_a_finding(self):
    # exp(-x) * 1e-20 is normal in the base run, but times exp(-100) it
    # underflows to 0 in the shifted run, so the product with exp(x) is 0.
    x = np.array([[-30.0, -29.0]], dtype=np.float32)

    def cancel(a):
      shrink = (np.float32(1.0) / jnp.exp(a)) * np.float32(1e-20)
      return (shrink * jnp.exp(a)) * np.float32(1e20)

    result = _run(cancel, (x,))
    self.assertEmpty(result.findings, result)

  def test_divisor_or_log_operand_near_zero_is_not_a_finding(self):
    # x - max(x) is -1e-6 in the base run and 0 in the shifted run, so a
    # division by it or its log becomes NaN or inf there.
    x = np.array([[1.0, 1.0 - 1e-6]], dtype=np.float32)

    def divide(a):
      return np.float32(0.0) / _minus_max(a)[:, 1:2]

    def log(a):
      return np.float32(0.0) * jnp.log(-_minus_max(a)[:, 1:2])

    for name, fn in (("div", divide), ("log", log)):
      with self.subTest(name=name):
        result = _run(fn, (x,))
        self.assertEmpty(result.findings, result)
        self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)

  def test_is_finite_of_safe_shifted_value_remains_shift_invariant(self):
    x = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    def logsumexp_guard(a):
      peak = jnp.max(a, axis=-1, keepdims=True)
      safe = jnp.where(jnp.isfinite(peak), peak, np.float32(0.0))
      return a - safe

    result = _run(logsumexp_guard, (x,))
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertTrue(
        any(
            r.startswith(f"{metamorphic.SHIFT_RULE}:inputs=[0]:pass")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_log_mean_exp_upstream_sum_overflow_is_not_false_finding(self):
    x = np.full((2, 10000), -15.0, dtype=np.float32)

    def log_mean_exp(a):
      return jnp.log(jnp.mean(jnp.exp(a), axis=-1))

    result = _run(log_mean_exp, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_is_finite_after_upstream_exp_overflow_is_not_false_finding(self):
    x = np.array([[0.0, 1.0]], dtype=np.float32)

    def scaled_log_exp(a):
      return jnp.where(
          jnp.isfinite(jnp.log(jnp.exp(a) * np.float32(1e-20))),
          _minus_max(a),
          np.float32(0.0),
      )

    def ratio_exp(a):
      return jnp.where(
          jnp.isfinite(jnp.exp(a) / jnp.exp(a)),
          _minus_max(a),
          np.float32(0.0),
      )

    for fn in (scaled_log_exp, ratio_exp):
      result = _run(fn, (x,))
      self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
      self.assertEmpty(result.findings, result)

  def test_shifted_output_overflow_and_neg_inf_recovery_are_unknown(self):
    hi = np.array([[10.0, 11.0]], dtype=np.float16)
    res_hi = _run(lambda a: a + np.float16(65450.0), (hi,))
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:output_0_leaves_range", res_hi.reasons
    )
    self.assertEmpty(res_hi.findings, res_hi)

    lo = np.array([[-50.0, -51.0]], dtype=np.float16)
    res_lo = _run(lambda a: a - np.float16(65504.0), (lo,))
    self.assertIn(
        f"{metamorphic.SHIFT_RULE}:output_0_leaves_range", res_lo.reasons
    )
    self.assertEmpty(res_lo.findings, res_lo)

  def test_complex_inputs_and_outputs_and_exact_int64_witness(self):
    # Complex identity should not emit a false finding on NaN elements.
    nan_z = np.array(
        [[complex(np.nan, 1.0)], [complex(2.0, 3.0)]], np.complex64
    )
    res_c = _run(lambda a: a, (nan_z,))
    self.assertEmpty(res_c.findings, res_c)

    # Exact _compare_close on complex preserves NaN == NaN and imaginary diff.
    c_base = [np.array([complex(np.nan, 1.0), complex(1.0, 2.0)], np.complex64)]
    c_same = [np.array([complex(np.nan, 1.0), complex(1.0, 2.0)], np.complex64)]
    c_imag = [np.array([complex(np.nan, 1.0), complex(1.0, 9.0)], np.complex64)]

    def _noop(idx, arr):
      del idx
      return arr

    def _zero_tol(idx, base_arr, want_arr):
      del idx, base_arr, want_arr
      return 0.0

    self.assertIsNone(
        metamorphic._compare_close(c_base, c_same, _noop, _zero_tol)  # pylint: disable=protected-access
    )
    imag_mm = metamorphic._compare_close(c_base, c_imag, _noop, _zero_tol)  # pylint: disable=protected-access
    self.assertIsNotNone(imag_mm)
    self.assertNotEqual(imag_mm.expected, imag_mm.got)

    # Purely imaginary values should scale tolerance with imaginary magnitude.
    pure_imag = [np.array([complex(0.0, 1000.0)], np.complex64)]
    pure_imag_jitter = [np.array([complex(0.0, 1000.0 + 1e-4)], np.complex64)]
    self.assertIsNone(
        metamorphic._compare_close(  # pylint: disable=protected-access
            pure_imag,
            pure_imag_jitter,
            _noop,
            metamorphic._permutation_tolerance,  # pylint: disable=protected-access
        )
    )

    # Exact int64 values > 2**53 stay distinct in the witness.
    v1 = (1 << 55) + 1
    v2 = (1 << 55) + 2
    mm = metamorphic._compare_close(  # pylint: disable=protected-access
        [np.array([v1], dtype=np.int64)],
        [np.array([v2], dtype=np.int64)],
        _noop,
        _zero_tol,
    )
    self.assertIsNotNone(mm)
    self.assertEqual(mm.expected, v1)
    self.assertEqual(mm.got, v2)

  def test_naive_softmax_without_reference_is_still_caught(self):
    x = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    def naive_softmax(a):
      e = jnp.exp(a)
      return e / jnp.sum(e, axis=-1, keepdims=True)

    result = _run(naive_softmax, (x,))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(
        [f.rule for f in result.findings], [metamorphic.SHIFT_RULE]
    )

  def test_log_of_subnormal_exp_is_not_a_finding(self):
    # exp(-100) is a float32 subnormal, so log(exp(x)) loses precision in the
    # base run but not in the shifted run.
    x = np.array([[-100.0, -95.0]], dtype=np.float32)
    result = _run(lambda a: jnp.log(jnp.exp(a)), (x,))
    self.assertEmpty(result.findings, result)

  def test_subnormal_product_of_a_factor_is_not_a_finding(self):
    x = np.array([[-50.0, -49.0]], dtype=np.float32)

    def fn(a):
      e = jnp.exp(a)
      return ((e * np.float32(1e-23)) / e) * np.float32(1e25)

    result = _run(fn, (x,))
    self.assertEmpty(result.findings, result)

  def test_shifted_intermediate_that_overflows_is_not_a_finding(self):
    x = np.array([[0.0, 32.0]], dtype=np.float16)
    result = _run(lambda a: jax.nn.softmax(a + np.float16(65440.0)), (x,))
    self.assertEmpty(result.findings, result)

  def test_narrowing_dot_general_is_not_shift_judged(self):
    x = np.array([[0.5, -0.51171675]], dtype=np.float32)

    def fn(a):
      y = _minus_max(a)
      return jax.lax.dot_general(
          y,
          jnp.eye(2, dtype=jnp.float32),
          (((1,), (0,)), ((), ())),
          preferred_element_type=jnp.bfloat16,
      ).astype(jnp.float32)

    result = _run(fn, (x,))
    self.assertIn(f"{metamorphic.SHIFT_RULE}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_subnormal_intermediate_before_a_sum_is_not_a_finding(self):
    # x * x is a float16 subnormal, while (8 x) * (8 x) is normal.
    x = np.full((8, 4), 0.005, dtype=np.float16)
    result = _run(lambda a: jnp.sum(a * a, axis=-1), (x,))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)
    self.assertEmpty(result.findings, result)

  def test_comparison_of_an_overflowing_intermediate_is_not_a_finding(self):
    x = np.full((2, 3), 1e19, dtype=np.float32)
    result = _run(lambda a: jnp.where(a * a < 2.0 * a * a, a, 0.0), (x,))
    self.assertEmpty(result.findings, result)

  def test_integer_pow_that_underflows_to_zero_is_not_a_finding(self):
    # In float16, a**4 underflows to 0 while (8 a)**4 is normal.
    x = np.full((2, 2), 0.0125, dtype=np.float16)
    for name, fn in (
        ("scaled", lambda a: (a**4) * np.float16(1e4)),
        ("sign", lambda a: jnp.sign(a**4) * a),
    ):
      with self.subTest(name=name):
        result = _run(fn, (x,))
        self.assertEmpty(result.findings, result)

  def test_square_that_underflows_to_zero_is_not_a_finding(self):
    x = np.full((2, 2), 1e-4, dtype=np.float16)
    result = _run(lambda a: jnp.sign(jax.lax.square(a)) * a, (x,))
    self.assertEmpty(result.findings, result)

  def test_dot_that_underflows_to_zero_is_not_a_finding(self):
    x = np.full((1, 1), 1e-4, dtype=np.float16)
    result = _run(lambda a: jnp.sign(a @ a) * a, (x,))
    self.assertEmpty(result.findings, result)

  def test_dot_of_a_shift_factor_that_underflows_is_not_a_finding(self):
    x = np.array([[-50.0, -49.0]], dtype=np.float32)
    w = np.full((2, 1), 1e-25, dtype=np.float32)

    def fn(a):
      e = jnp.exp(a)
      return ((e @ w) / jnp.sum(e, axis=-1, keepdims=True)) * np.float32(1e25)

    result = _run(fn, (x,))
    self.assertEmpty(result.findings, result)

  def test_dot_with_exact_cancellation_stays_homogeneous(self):
    # A zero from cancelling normal products is exact in both runs.
    x = np.array([[1.0, 1.0]], dtype=np.float32)
    w = np.array([[1.0], [-1.0]], dtype=np.float32)
    result = _run(lambda a: (a @ w) + a[:, :1], (x,))
    self.assertTrue(
        any(
            r.startswith(f"{metamorphic.LINEARITY}:inputs=[0]:pass")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_sign_of_an_underflowed_product_is_not_a_finding(self):
    x = np.full((2, 3), 1e-26, dtype=np.float32)
    result = _run(lambda a: jnp.sign(a * np.float32(1e-20)) * a, (x,))
    self.assertEmpty(result.findings, result)

  def test_exp_that_underflows_to_zero_is_not_a_finding(self):
    # exp(-105) underflows to 0 in float32, but exp(-5) does not. So the
    # ratio is 0 in the base run and about 1.3 in the shifted run.
    x = np.array([-105.0, -50.0], np.float32)

    def kernel(a):
      return (jnp.exp(a[0:1]) / jnp.exp(a[1:2])) * np.float32(1e24)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_zero_factor_value_that_overflows_is_not_a_finding(self):
    # c is 0 in the base run and 2**-19 in the shifted run, so z is 0 in the
    # base run and overflows to inf in the shifted run.
    x = np.array([-20.0, -20.0 - 2.0**-19], np.float32)

    def kernel(a):
      c = (a[1:2] - a[0:1]) + np.float32(2.0**-19)
      e = jnp.exp(a[0:1])
      z = e * (c * np.float32(1e10))
      return jnp.log(z * np.float32(1e-10) + e)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_shifted_output_near_the_range_limit_is_not_a_finding(self):
    # The base output 65376 plus SHIFT is below 65504, but the shifted run
    # gives 65573 within the tolerance, which overflows float16.
    x = np.array([1.03, 0.97], np.float16)

    def kernel(a):
      moved = a[0:1] + (a[1:2] - a[0:1]) * np.float16(1400.0)
      return moved + np.float16(65472.0)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_exp_that_flushes_with_a_large_relative_gain_is_not_a_finding(
      self,
  ):
    # exp(-19.9) underflows to 0 in float16. In the shifted run the input
    # rounding makes the argument 0, so the output is 1.
    x = np.array([1.0, 0.975], np.float16)

    def kernel(a):
      return jnp.exp((a - jnp.max(a))[1:2] * np.float16(800.0))

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_max_with_an_unbounded_operand_is_not_a_finding(self):
    # f1 has an unbounded gain. The max must keep it, so the output is not
    # judged as invariant.
    x = np.array([-20.0, -20.0 - 2.0**-19], np.float32)

    def kernel(a):
      e = jnp.exp(a)
      f1 = jnp.exp(a + (a - jnp.max(a)) * np.float32(2e7)) * np.float32(2.0)
      return jnp.maximum(e * np.float32(0.5), f1) / e

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_cancelled_overflowing_factor_is_not_a_finding(self):
    # z is 0 in the base run and overflows to inf in the shifted run. The
    # sum with e and the division by e cancel the factor, so the output
    # looks invariant, but it is 1 in one run and inf in the other.
    x = np.array([-20.0, -20.0 - 2.0**-19], np.float32)

    def kernel(a):
      c = (a[1:2] - a[0:1]) + np.float32(2.0**-19)
      e = jnp.exp(a[0:1])
      z = e * (c * np.float32(1e10))
      return (z * np.float32(1e-10) + e) / e

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_cancelled_factor_with_a_small_bound_is_not_a_finding(self):
    # As above, but the smaller scale-back gives a bound below the limit,
    # so a factor that overflows only through its move must not be judged.
    x = np.array([-20.0, -20.0 - 2.0**-19], np.float32)

    def kernel(a):
      c = (a[1:2] - a[0:1]) + np.float32(2.0**-19)
      e = jnp.exp(a[0:1])
      z = e * (c * np.float32(1e10))
      return (z * np.float32(1e-11) + e) / e

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_cancelled_dot_that_overflows_through_its_moves_is_not_a_finding(
      self,
  ):
    # Each term z is 0 in the base run and about 6e36 in the shifted run.
    # The sum of 64 terms overflows to inf there, though no term does. The
    # sum with e and the division by e cancel the factor.
    x = np.array([-20.0, -20.0 - 2.0**-19], np.float32)
    ones = np.ones((64, 1), np.float32)

    def kernel(a):
      c = (a[1:2] - a[0:1]) + np.float32(2.0**-19)
      e = jnp.exp(a[0:1])
      z = e * (c * np.float32(6e7))
      total = jnp.broadcast_to(z, (1, 64)) @ ones
      return (total[0] * np.float32(1e-10) + e) / e

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_dot_with_a_bfloat16_algorithm_is_not_a_finding(self):
    # BF16_BF16_F32 casts the operands to bfloat16. The shift rounding moves
    # x - max(x) across a bfloat16 midpoint, so the output jumps by 2**-7.
    x = np.array([[0.5, -0.51171675]], dtype=np.float32)
    eye = np.eye(2, dtype=np.float32)

    def kernel(a):
      return jax.lax.dot_general(
          _minus_max(a),
          eye,
          (((1,), (0,)), ((), ())),
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
      )

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.SHIFT_RULE)

  def test_bfloat16_algorithm_reference_with_bfloat16_kernel_is_skipped(self):
    # The reference asks for a bfloat16 dot on float32 storage. The kernel
    # casts to bfloat16, as a TPU does, so the shift rounding moves the
    # output across a bfloat16 midpoint.
    x = np.array([[0.5, -0.51171675]], dtype=np.float32)
    eye = np.eye(2, dtype=np.float32)
    dims = (((1,), (0,)), ((), ()))

    def reference(a):
      return jax.lax.dot_general(
          _minus_max(a),
          eye,
          dims,
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
      )

    def kernel(a):
      rounded = _minus_max(a).astype(jnp.bfloat16).astype(jnp.float32)
      return jax.lax.dot_general(rounded, eye, dims)

    result = metamorphic.run(
        kernel, (x,), _SCOPE, reference=reference, budget_s=120.0
    )
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.SHIFT_RULE)

  def test_cancelled_sum_of_a_shrinking_factor_is_not_a_finding(self):
    # exp(-x) shrinks in the shifted run. The reference dot cancels to a
    # finite sum. The kernel adds two positive terms first, which overflow
    # in the base run only, so its output is inf there and finite after the
    # shift.
    x = np.array([-87.3], dtype=np.float32)
    w = np.array([2.1, -2.1, 2.1, -2.1, 3.0], dtype=np.float32)

    def reference(a):
      total = jnp.broadcast_to(1.0 / jnp.exp(a), (1, 5)) @ w
      return total * jnp.exp(a)

    def kernel(a):
      t = 1.0 / jnp.exp(a)
      total = (t * w[0] + t * w[2]) + t * w[4] + t * w[1] + t * w[3]
      return total * jnp.exp(a)

    result = metamorphic.run(
        kernel, (x,), _SCOPE, reference=reference, budget_s=120.0
    )
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )
    _assert_out_of_scope(self, result, metamorphic.SHIFT_RULE)

  def test_mul_with_an_int_out_dtype_is_not_a_finding(self):
    # The int32 selector of select_n is [1, 0] in the base run. The shift
    # rounds x[1] + 100 to 101, so the selector is [1, 1] in the shifted run.
    x = np.array([[1.0, 1.0 - 1e-6]], dtype=np.float32)

    def kernel(a):
      centered = _minus_max(a)
      which = jax.lax.mul(
          centered + np.float32(1.0), np.float32(1.0), out_dtype=jnp.int32
      )
      return jax.lax.select_n(which, centered * 0.0, centered * 0.0 + 1.0)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_flushed_dot_products_are_not_a_finding(self):
    # Each of the 1000 products is below the normal range in the base run,
    # so the CPU flushes it to 0. In the shifted run every product is
    # normal. The loss is 1000 times the smallest normal value, not once.
    x = np.array([1.0 - 2.0**-19, 0.0], np.float32)
    w = np.full((1000, 1), 2.0**-63 * (1.0 + 2.0**-20), np.float32)

    def kernel(a):
      row = (a[0:1] - a[1:2]) * np.float32(2.0**-63)
      lhs = jnp.broadcast_to(row, (1, 1000))
      return (lhs @ w) * np.float32(2.0**126 * 2e-5)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_shrinking_factor_that_overflows_is_not_a_finding(self):
    # 1 / e is a shrinking factor. c is 0 in the base run, so the product is
    # 0, but in the shifted run the scaled product overflows to inf.
    x = np.array([-80.0, 20.0, 20.0 - 2.0**-18], np.float32)

    def kernel(a):
      c = (a[2:3] - a[1:2]) + np.float32(2.0**-18)
      e = jnp.exp(a[0:1])
      z = (np.float32(1.0) / e) * c
      for scale in (1e30, 1e30, 1e-30, 1e-30):
        z = z * np.float32(scale)
      return z * e

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_dot_with_subnormal_base_products_in_a_factor_is_not_a_finding(
      self,
  ):
    # 9 of the 10 base products are below the normal range and flush to 0.
    # The last one keeps the sum normal. In the shifted run all products are
    # normal, so the log moves by log(5.5).
    x = np.full((1, 10), -50.0, np.float32)
    w = np.array([[5e-17]] * 9 + [[1e-16]], np.float32)
    result = _run(lambda a: jnp.log(jnp.exp(a) @ w), (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_lane_that_overflows_beside_an_infinite_operand_is_not_a_finding(
      self,
  ):
    # Lane 1 of y - t overflows in the base run only. Lane 0 of y is inf, but
    # that must not hide the overflow of lane 1.
    x = np.array([1.0, 1.0 - 2.0**-19, 1.0], np.float32)
    big = np.finfo(np.float32).max
    y = np.array([np.inf, big, 3.0e38], np.float32)
    offset = np.array([1.0, 0.0, 0.0], np.float32)

    def kernel(a):
      t = (a - jnp.max(a)) * np.float32(1e37) + offset
      return y - t

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_output_recovered_from_positive_inf_is_not_a_finding(self):
    # Output 0 is +inf in the base run. In the shifted run it moves down
    # within the tolerance and becomes finite.
    x = np.array([28.0625, 28.1875], np.float16)
    offset = np.array([65408.0, -64000.0], np.float16)

    def kernel(a):
      moved = a[0:1] + (a[0:1] - a[1:2]) * np.float16(1100.0)
      moved = moved + np.float16(250.0)
      return jnp.concatenate([moved, a[0:1]]) + offset

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )

  def test_shifted_output_below_the_range_is_not_a_finding(self):
    # The base output -65472 is finite. In the shifted run it moves down
    # within the tolerance, below -65520, and overflows to -inf.
    x = np.array([28.0625, 28.1875], np.float16)

    def kernel(a):
      moved = a[0:1] + (a[0:1] - a[1:2]) * np.float16(1100.0)
      return moved - np.float16(65376.0)

    result = _run(kernel, (x,))
    self.assertNotIn(
        metamorphic.SHIFT_RULE, [f.rule for f in result.findings], result
    )


class CompareCloseTest(absltest.TestCase):

  def test_partly_non_finite_complex_uses_the_tolerance(self):
    # The tolerance must scale with the finite part, 1000, not drop to 0
    # because the other part is NaN.
    base = [np.array([complex(np.nan, 1000.0)], dtype=np.complex64)]
    got = [np.array([complex(np.nan, 1000.0 + 1e-4)], dtype=np.complex64)]
    mismatch = metamorphic._compare_close(  # pylint: disable=protected-access
        base, got, lambda i, b: b, metamorphic._permutation_tolerance  # pylint: disable=protected-access
    )
    self.assertIsNone(mismatch)

  def test_partly_infinite_complex_still_catches_a_large_change(self):
    base = [np.array([complex(np.inf, 1000.0)], dtype=np.complex64)]
    got = [np.array([complex(np.inf, 1001.0)], dtype=np.complex64)]
    mismatch = metamorphic._compare_close(  # pylint: disable=protected-access
        base, got, lambda i, b: b, metamorphic._permutation_tolerance  # pylint: disable=protected-access
    )
    self.assertIsNotNone(mismatch)

  def test_large_finite_complex128_keeps_a_finite_scale(self):
    # abs() of this value overflows to inf, which must not make the
    # tolerance infinite and hide a real change.
    want = np.array([complex(1.5e308, 1.5e308)], dtype=np.complex128)
    got = np.array([complex(1.5e308, 1.4e308)], dtype=np.complex128)
    mismatch = metamorphic._compare_close(  # pylint: disable=protected-access
        [want], [got], lambda i, b: b, metamorphic._permutation_tolerance  # pylint: disable=protected-access
    )
    self.assertIsNotNone(mismatch)

  def test_integer_base_with_complex_result_does_not_raise(self):
    base = [np.array([1, 2], dtype=np.int32)]
    got = [np.array([1.0 + 0.0j, 2.0 + 0.0j], dtype=np.complex64)]

    def tolerance_of(index, b, want):
      del index, want
      return float(jnp.finfo(b.dtype).eps)

    mismatch = metamorphic._compare_close(  # pylint: disable=protected-access
        base, got, lambda i, b: b, tolerance_of
    )
    self.assertIsNone(mismatch)


class HelperTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_to_f16",
          src=jnp.bfloat16,
          dst=jnp.float16,
          exponent=True,
          any_bits=True,
      ),
      dict(
          testcase_name="f32_to_bf16",
          src=jnp.float32,
          dst=jnp.bfloat16,
          exponent=False,
          any_bits=True,
      ),
      dict(
          testcase_name="f16_to_f32",
          src=jnp.float16,
          dst=jnp.float32,
          exponent=False,
          any_bits=False,
      ),
  )
  def test_cast_narrows(self, src, dst, exponent, any_bits):
    x = jnp.ones((2,), src)
    eqn = jax.make_jaxpr(lambda t: t.astype(dst))(x).jaxpr.eqns[0]
    y = x.astype(dst)
    self.assertEqual(
        metamorphic._cast_narrows(eqn, x, y, exponent_only=True),  # pylint: disable=protected-access
        exponent,
    )
    self.assertEqual(
        metamorphic._cast_narrows(eqn, x, y, exponent_only=False),  # pylint: disable=protected-access
        any_bits,
    )

  def test_reduce_precision_narrows_only_the_mantissa(self):
    def fn(t):
      return jax.lax.reduce_precision(t, exponent_bits=8, mantissa_bits=10)

    x = jnp.ones((2,), jnp.float32)
    eqn = jax.make_jaxpr(fn)(x).jaxpr.eqns[0]
    y = fn(x)
    self.assertFalse(
        metamorphic._cast_narrows(eqn, x, y, exponent_only=True)  # pylint: disable=protected-access
    )
    self.assertTrue(
        metamorphic._cast_narrows(eqn, x, y, exponent_only=False)  # pylint: disable=protected-access
    )

  def test_non_cast_does_not_narrow(self):
    x = jnp.ones((2,), jnp.float32)
    eqn = jax.make_jaxpr(jnp.negative)(x).jaxpr.eqns[0]
    self.assertFalse(
        metamorphic._cast_narrows(eqn, x, -x, exponent_only=False)  # pylint: disable=protected-access
    )

  def test_scaled_compare_is_exact_near_float64_limits(self):
    top = float(np.finfo(np.float64).max)
    tiny = float(np.finfo(np.float64).tiny)
    # 2**1023 * 2 is 2**1024, above the float64 max. math.log2 rounds
    # log2(top) up to 1024.0, so a log2 comparison says that it fits.
    self.assertEqual(metamorphic._scaled_compare(2.0**1023, 1, top), 1)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._scaled_compare(top / 2.0, 1, top), 0)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._scaled_compare(top, 0, top), 0)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._scaled_compare(tiny, -1, tiny), -1)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._scaled_compare(2.0 * tiny, -1, tiny), 0)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._scaled_compare(1.0, 10**6, top), 1)  # pylint: disable=protected-access

  def test_float64_dot_underflow_is_detected(self):
    # The float64 product 1e-162 * 1e-162 underflows to 0.0, which must not
    # hide the underflow of the products.
    underflows = metamorphic._underflows_to_zero  # pylint: disable=protected-access
    with jax.enable_x64(True):
      tiny = np.full((1, 1), 1e-162, dtype=np.float64)
      zero = np.zeros((1, 1), dtype=np.float64)
      self.assertTrue(underflows("dot_general", [tiny, tiny], [zero]))
      one = np.ones((1, 2), dtype=np.float64)
      cancel = np.array([[1.0], [-1.0]], dtype=np.float64)
      self.assertFalse(underflows("dot_general", [one, cancel], [zero]))
      self.assertFalse(
          underflows("dot_general", [np.zeros((1, 1)), tiny], [zero])
      )

  def test_signed_zeros_are_not_constant_along_an_axis(self):
    constant_along = metamorphic._constant_along  # pylint: disable=protected-access
    self.assertFalse(constant_along(np.array([0.0, -0.0], np.float32), 0))
    self.assertTrue(constant_along(np.array([-0.0, -0.0], np.float32), 0))
    self.assertTrue(constant_along(np.array([np.nan, np.nan], np.float32), 0))

  def test_sum_whose_partial_sums_overflow_when_scaled_is_detected(self):
    # 4 terms of 4e37 are at most 1.6e38, but 8 times that overflows.
    may_overflow = metamorphic._accumulation_may_overflow  # pylint: disable=protected-access
    x = np.array([4e37, 4e37, -4e37, -4e37], dtype=np.float32)

    def total(t):
      return jax.lax.reduce(t, np.float32(0.0), jax.lax.add, (0,))

    eqn = jax.make_jaxpr(total)(x).jaxpr.eqns[0]
    self.assertEqual(eqn.primitive.name, "reduce_sum")
    out = [total(x)]
    self.assertTrue(may_overflow(eqn, [x], out, 3))
    self.assertFalse(may_overflow(eqn, [x], out, 0))
    self.assertFalse(may_overflow(eqn, [x * 1e-30], out, 3))

  @parameterized.named_parameters(
      # The products cancel to 0 in the base run.
      ("cancelling", (_TINY_PLUS, _TINY_PLUS, -2 * _TINY_PLUS)),
      # The sum is normal, but two products lose bits in the scaled run.
      ("normal_sum", (2.0**-123, _SUBNORMAL, _SUBNORMAL)),
  )
  def test_negative_degree_dot_with_underflowing_products_has_no_degree(
      self, column
  ):
    # 1 / (8 x) scales the products into the subnormal range. The output
    # check cannot see this, so the output has no degree, not an unsafe one.
    y = np.ones((1, 3), dtype=np.float32)
    w = np.array(column, dtype=np.float32).reshape(3, 1)
    eqn = jax.make_jaxpr(lambda a, b: a @ b)(y, w).jaxpr.eqns[0]
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    out = rule(eqn, [y, w], [y @ w], [-1, 0])
    self.assertEqual(out, [None])

  def test_positive_degree_dot_with_subnormal_product_has_no_degree(self):
    # a * 2**-149 is subnormal in the base run. 8 a * 2**-149 is not.
    x = np.full((1, 2), 1.5 + 2.0**-23, dtype=np.float32)
    w = np.array([[2.0**-126], [2.0**-149]], dtype=np.float32)
    eqn = jax.make_jaxpr(lambda a, b: a @ b)(x, w).jaxpr.eqns[0]
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    self.assertEqual(rule(eqn, [x, w], [x @ w], [1, 0]), [None])

  @parameterized.named_parameters(
      ("reduce_sum", "reduce_sum", lambda a: jnp.sum(a, axis=-1)),
      ("cumsum", "cumsum", lambda a: jax.lax.cumsum(a, axis=1)),
  )
  def test_sum_with_subnormal_partial_sum_has_no_degree(self, name, fn):
    # The first two terms cancel to 2**-128, which is subnormal in the base
    # run only.
    x = np.array([[2.0**-125, -1.75 * 2.0**-126, 2.0**-120]], np.float32)
    eqns = jax.make_jaxpr(fn)(x).jaxpr.eqns
    eqn = next(e for e in eqns if e.primitive.name == name)
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    self.assertEqual(rule(eqn, [x], [np.asarray(fn(x))], [1]), [None])

  @parameterized.named_parameters(
      ("reduce_sum", "reduce_sum", lambda a: jnp.sum(a, axis=-1)),
      ("dot", "dot_general", lambda a: a @ a.T),
  )
  def test_sum_of_normal_values_keeps_its_degree(self, name, fn):
    eqns = jax.make_jaxpr(fn)(_X).jaxpr.eqns
    eqn = next(e for e in eqns if e.primitive.name == name)
    operands = [_X] if name == "reduce_sum" else [_X, _X.T]
    degree = 1 if name == "reduce_sum" else 2
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    out = rule(eqn, operands, [np.asarray(fn(_X))], [1] * len(operands))
    self.assertEqual(out, [degree])

  @parameterized.named_parameters(
      # x * x is subnormal in the base run, though 1 / (x * x) is normal.
      ("subnormal_power", (1.5 + 2.0**-22) * 2.0**-64, -2, None),
      ("normal_power", 1.5, -2, -2),
      ("positive_power", (1.5 + 2.0**-22) * 2.0**-40, 3, 3),
  )
  def test_integer_pow_checks_the_range_of_the_power(
      self, element, y, expected
  ):
    # NumPy keeps subnormals, like a platform without flush to zero. The CPU
    # backend flushes x * x to zero, so its output is inf.
    x = np.array([element], dtype=np.float32)
    out = np.power(x, np.float32(y))
    eqn = jax.make_jaxpr(lambda a: jax.lax.integer_pow(a, y))(x).jaxpr.eqns[0]
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    self.assertEqual(rule(eqn, [x], [out], [1]), [expected])

  @parameterized.named_parameters(("add", 1.0), ("sub", -1.0))
  def test_add_that_flushes_to_zero_is_unsafe(self, sign):
    # 2**-125 - 1.75 * 2**-126 is subnormal. With flush to zero the base run
    # gives 0, but the scaled run gives a normal 2**-125.
    a = np.array([2.0**-125], dtype=np.float32)
    b = np.array([-1.75 * 2.0**-126 * sign], dtype=np.float32)
    fn = jnp.add if sign > 0 else jnp.subtract
    eqn = jax.make_jaxpr(fn)(a, b).jaxpr.eqns[0]
    rule = metamorphic._DegreeRule()  # pylint: disable=protected-access
    out = rule(eqn, [a, b], [np.zeros(1, np.float32)], [1, 1])
    self.assertEqual(out, [(metamorphic._UNSAFE, 1)])  # pylint: disable=protected-access

  def test_dot_gain_keeps_float64_precision(self):
    # 2.5e-9 * 1.2e-38 is below the float32 range, but not the float64 range.
    lhs = np.array([[1.0, -1.0]], dtype=np.float32)
    rhs = np.full((2, 1), 1.2e-38, dtype=np.float32)
    eqn = jax.make_jaxpr(lambda a, b: a @ b)(lhs, rhs).jaxpr.eqns[0]
    loose = metamorphic._Loose(False, True, 2.5e-9, 0.0)  # pylint: disable=protected-access
    absolute, relative = metamorphic._dot_gain(  # pylint: disable=protected-access
        eqn, (loose, metamorphic._CONST), (lhs, rhs), 1e-4  # pylint: disable=protected-access
    )
    expected = 2 * 2.5e-9 * float(rhs[0, 0])
    self.assertAlmostEqual(absolute, expected, delta=expected * 1e-9)
    self.assertEqual(relative, 0.0)

  def test_is_finite_of_a_shifted_value_is_not_scanned_again(self):
    # The rule checks every shifted operand before `_state`, so
    # `_stays_finite` does not convert or scan a shifted value again.
    rule = metamorphic._ShiftRule(margin=1e-4)  # pylint: disable=protected-access
    value = np.array([1.0, 2.0], dtype=np.float32)
    with mock.patch.object(
        kernel_run, "as_float64", wraps=kernel_run.as_float64
    ) as as_float64:
      self.assertTrue(
          rule._stays_finite(value, metamorphic._SHIFTED)  # pylint: disable=protected-access
      )
    as_float64.assert_not_called()

  def test_invariant_value_without_headroom_does_not_stay_finite(self):
    rule = metamorphic._ShiftRule(margin=1e-4)  # pylint: disable=protected-access
    invariant = metamorphic._INVARIANT  # pylint: disable=protected-access
    big = np.array([np.finfo(np.float32).max], dtype=np.float32)
    self.assertFalse(rule._stays_finite(big, invariant))  # pylint: disable=protected-access
    inf = np.array([np.inf], dtype=np.float32)
    self.assertFalse(rule._stays_finite(inf, invariant))  # pylint: disable=protected-access
    one = np.array([1.0], dtype=np.float32)
    self.assertTrue(rule._stays_finite(one, invariant))  # pylint: disable=protected-access
    nan = np.array([np.nan], dtype=np.float32)
    self.assertIsNone(rule._finite_headroom(nan))  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("minus_one", -1.0, False),
      ("minus_ten", -10.0, False),
      ("minus_half_shift", -50.0, True),
      ("near_minus_shift", -99.0, False),
  )
  def test_negative_shifted_value_checks_upper_headroom(
      self, element, stays_finite
  ):
    # In the shifted run a negative element x becomes x + SHIFT + d. With a
    # move d of 65453 in float16, x = -1 or -10 goes past 65504 though x < 0.
    # x = -50 reaches 65503 and stays finite. Near -SHIFT the same move fails
    # the lower limit in the base run.
    margin = 1e-4
    rule = metamorphic._ShiftRule(margin=margin)  # pylint: disable=protected-access
    value = np.array([element], dtype=np.float16)
    wide = metamorphic._Loose(True, True, 65453.0 / margin, 0.0)  # pylint: disable=protected-access
    self.assertEqual(rule._shifted_stays_finite(value, wide), stays_finite)  # pylint: disable=protected-access
    narrow = metamorphic._Loose(True, True, 100.0 / margin, 0.0)  # pylint: disable=protected-access
    self.assertTrue(rule._shifted_stays_finite(value, narrow))  # pylint: disable=protected-access

  def test_product_gain_of_an_unbounded_operand_is_not_nan(self):
    unbounded = metamorphic._Loose(False, True, np.inf, np.inf)  # pylint: disable=protected-access
    const = metamorphic._CONST  # pylint: disable=protected-access
    ones = np.ones(2, np.float32)
    gain = metamorphic._product_gain(1, (unbounded, const), (ones, ones), 1e-4)  # pylint: disable=protected-access
    self.assertEqual(gain, (np.inf, np.inf))

  def test_quotient_gain_by_an_infinite_divisor_is_not_nan(self):
    # inf / inf in the ratio must not give a NaN relative gain.
    loose = metamorphic._Loose(False, True, 1.0, 1.0)  # pylint: disable=protected-access
    const = metamorphic._CONST  # pylint: disable=protected-access
    a = np.ones(2, np.float32)
    b = np.array([1.0, np.inf], np.float32)
    gain = metamorphic._product_gain(-1, (loose, const), (a, b), 1e-4)  # pylint: disable=protected-access
    self.assertFalse(any(np.isnan(g) for g in gain), gain)

  def test_times_of_an_unbounded_gain_is_inf(self):
    self.assertEqual(metamorphic._times(np.inf, 0.0), np.inf)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._times(np.nan, 1.0), np.inf)  # pylint: disable=protected-access
    self.assertEqual(metamorphic._times(0.0, np.inf), 0.0)  # pylint: disable=protected-access

  @parameterized.named_parameters(("add", "add", -1.0), ("sub", "sub", 1.0))
  def test_add_gain_sees_opposite_signs_of_tiny_float64_values(
      self, name, sign
  ):
    # 1e-200 * 1e-200 underflows to 0 in float64, but the signs still
    # differ, so the terms can cancel.
    loose = metamorphic._Loose(False, True, 0.0, 1.0)  # pylint: disable=protected-access
    lhs = np.array([1e-200], np.float64)
    rhs = np.array([sign * 1e-200], np.float64)
    _, relative = metamorphic._add_gain(name, (loose, loose), (lhs, rhs))  # pylint: disable=protected-access
    self.assertEqual(relative, 0.0)

  def test_join_keeps_an_unbounded_nan_gain(self):
    finite = metamorphic._Factor(1, False, 0.0, 0.13)  # pylint: disable=protected-access
    nan = metamorphic._Factor(1, False, np.nan, np.nan)  # pylint: disable=protected-access
    joined = metamorphic._join_shift_states([finite, nan])  # pylint: disable=protected-access
    self.assertEqual(metamorphic._gain(joined), (np.inf, np.inf))  # pylint: disable=protected-access

  def test_shifted_rounding_of_a_huge_float64_value_is_counted(self):
    # |r| + |r + SHIFT| overflows float64 for r = 1e308. The rounding term
    # must not drop to 0, and it must stay finite.
    margin = 1e-4
    rule = metamorphic._ShiftRule(margin=margin)  # pylint: disable=protected-access
    shifted = metamorphic._Loose(True, True, 0.0, 0.0)  # pylint: disable=protected-access
    with jax.enable_x64(True):
      x = np.array([1.0], np.float64)
      eqn = jax.make_jaxpr(lambda a: a + 1.0)(x).jaxpr.eqns[0]
      out = np.array([1e308], np.float64)
      state = rule._rounded(  # pylint: disable=protected-access
          eqn,
          shifted,
          [metamorphic._SHIFTED, metamorphic._CONST],  # pylint: disable=protected-access
          [out, np.float64(0.0)],
          [out],
      )
    # 2 u * 1e308 / margin with the float64 unit roundoff u = 2**-53.
    self.assertGreater(state.absolute, 1e296)
    self.assertTrue(np.isfinite(state.absolute))

  def test_dot_whose_partial_sums_overflow_only_through_moves_is_mixed(self):
    # Two terms z and -z cancel. Their base bound 2 z exp(100) is 0.99 of
    # the largest float32, and a 5 percent move pushes it past the largest
    # value, though the output 0 and its move stay small.
    margin = 1e-4
    rule = metamorphic._ShiftRule(margin=margin)  # pylint: disable=protected-access
    largest = float(np.finfo(np.float32).max)
    z = np.float32(0.99 * largest / (2.0 * np.exp(metamorphic.SHIFT)))
    lhs = np.array([[z, z]], dtype=np.float32)
    rhs = np.array([[1.0], [-1.0]], dtype=np.float32)
    out = lhs @ rhs
    eqn = jax.make_jaxpr(lambda a, b: a @ b)(lhs, rhs).jaxpr.eqns[0]
    factor = metamorphic._Factor  # pylint: disable=protected-access
    moved = factor(1, True, 0.0, 0.05 / margin)
    state = rule._checked_factor(  # pylint: disable=protected-access
        eqn,
        factor(1, True, 0.0, 0.0),
        [moved, metamorphic._CONST],  # pylint: disable=protected-access
        [lhs, rhs],
        [out],
    )
    self.assertEqual(state, metamorphic._MIXED)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      dict(
          testcase_name="explicit_narrow_accumulation",
          precision=jax.lax.DotAlgorithm(
              lhs_precision_type=np.float32,
              rhs_precision_type=np.float32,
              accumulation_type=np.float16,
          ),
          narrows=True,
      ),
      dict(
          testcase_name="explicit_split",
          precision=jax.lax.DotAlgorithm(
              lhs_precision_type=np.float32,
              rhs_precision_type=np.float32,
              accumulation_type=np.float32,
              lhs_component_count=3,
          ),
          narrows=True,
      ),
      dict(
          testcase_name="explicit_integer_type",
          precision=jax.lax.DotAlgorithm(
              lhs_precision_type=np.int8,
              rhs_precision_type=np.int8,
              accumulation_type=np.int32,
          ),
          narrows=True,
      ),
      dict(
          testcase_name="explicit_float32",
          precision=jax.lax.DotAlgorithm(
              lhs_precision_type=np.float32,
              rhs_precision_type=np.float32,
              accumulation_type=np.float32,
          ),
          narrows=False,
      ),
      dict(
          testcase_name="tf32_preset",
          precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32,
          narrows=True,
      ),
      dict(
          testcase_name="bf16_preset_on_float32",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          narrows=True,
      ),
      dict(
          testcase_name="f32_preset",
          precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          narrows=False,
      ),
      dict(
          testcase_name="default_preset",
          precision=jax.lax.DotAlgorithmPreset.DEFAULT,
          narrows=False,
      ),
      dict(testcase_name="no_algorithm", precision=None, narrows=False),
  )
  def test_dot_algorithm_narrows(self, precision, narrows):
    eqn = types.SimpleNamespace(params={"precision": precision})
    values = [np.ones((1, 2), np.float32), np.ones((2, 1), np.float32)]
    got = metamorphic._dot_algorithm_narrows(  # pylint: disable=protected-access
        eqn, values, [True, False], exponent_only=False
    )
    self.assertEqual(got, narrows)


if __name__ == "__main__":
  absltest.main()
