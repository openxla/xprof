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
"""Edge case tests for the rounding_bound check and its bound rules."""

import contextlib
import dataclasses
import functools
import io
import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_eval
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_run
from xprof.xparity.formal import rounding_bound

_SCOPE = findings.Scope(shapes=("f32[8,128]",), target="cpu")
_X = np.linspace(0.5, 4.0, 8 * 128, dtype=np.float32).reshape(8, 128)


def _times_three(x):
  return x * 3.0


def _bounds(fn, x):
  """Returns the per-model error bounds of the first output of `fn(x)`."""
  rule = rounding_bound._BoundRule((rounding_bound._Model(None),))  # pylint: disable=protected-access
  _, states = jaxpr_eval.evaluate(
      jax.make_jaxpr(fn)(x),
      [x],
      [rule.zero_state(x)],
      rule=rule,
      const_state=rule.zero_state,
  )
  return states[0]


def _run(fn, args, reference):
  return rounding_bound.run(
      fn,
      args,
      _SCOPE,
      reference=reference,
      is_tpu_target=False,
      budget_s=120.0,
  )


def _narrow_store_body(x_ref, o_ref):
  o_ref[...] = (x_ref[...] * 3.0).astype(o_ref.dtype)


def _narrow_store(x):
  return pl.pallas_call(
      _narrow_store_body,
      out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
  )(x)


class MinBoundTest(parameterized.TestCase):

  # Use non-monotonic values (including 0.0) so min, max, identity, and
  # reverse=True produce distinct arrays along axis=1.
  def test_min_takes_the_largest_operand_bound(self):
    x = np.array(
        [
            [0.0, 4.0, 1.0, 2.0, 0.5, 8.0, 3.0],
            [5.0, 0.0, 2.0, 7.0, 1.0, 0.25, 6.0],
        ],
        dtype=np.float32,
    )
    (base,) = _bounds(_times_three, x)
    self.assertGreater(float(np.max(base)), 0.0)
    self.assertEqual(float(base[0, 0]), 0.0)

    (min_bound,) = _bounds(lambda a: jnp.minimum(_times_three(a), 10.0), x)
    np.testing.assert_array_equal(min_bound, base)

    (reduce_min_bound,) = _bounds(lambda a: jnp.min(_times_three(a), axis=1), x)
    np.testing.assert_array_equal(reduce_min_bound, np.max(base, axis=1))

    (cummin_bound,) = _bounds(
        lambda a: jax.lax.cummin(_times_three(a), axis=1), x
    )
    np.testing.assert_array_equal(
        cummin_bound, np.maximum.accumulate(base, axis=1)
    )

    (cummin_rev_bound,) = _bounds(
        lambda a: jax.lax.cummin(_times_three(a), axis=1, reverse=True), x
    )
    expected_rev = np.flip(
        np.maximum.accumulate(np.flip(base, axis=1), axis=1), axis=1
    )
    np.testing.assert_array_equal(cummin_rev_bound, expected_rev)
    self.assertFalse(np.array_equal(cummin_rev_bound, cummin_bound))

  def test_max_family_keeps_subnormal_float32_bounds(self):
    # The bound of x * 3 is about 1.8e-39, a float32 subnormal. A float32 max
    # on the CPU flushes it to 0, so the max family stays in float64.
    x = np.full((2, 7), 1e-32, dtype=np.float32)
    (base,) = _bounds(_times_three, x)
    self.assertTrue(np.all(base > 0.0))
    self.assertTrue(np.all(base < np.finfo(np.float32).tiny))

    (max_bound,) = _bounds(lambda a: jnp.maximum(_times_three(a), 0.0), x)
    np.testing.assert_array_equal(max_bound, base)

    (reduce_max_bound,) = _bounds(lambda a: jnp.max(_times_three(a), axis=1), x)
    np.testing.assert_array_equal(reduce_max_bound, np.max(base, axis=1))

    (cummax_bound,) = _bounds(
        lambda a: jax.lax.cummax(_times_three(a), axis=1), x
    )
    np.testing.assert_array_equal(
        cummax_bound, np.maximum.accumulate(base, axis=1)
    )

  def test_reduce_max_over_empty_axis_has_zero_bound(self):
    x = np.zeros((2, 0), dtype=np.float32)
    (bound,) = _bounds(
        lambda a: jax.lax.reduce_max(_times_three(a), axes=(1,)), x
    )
    np.testing.assert_array_equal(bound, np.zeros(2))


class ValueDtypeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="value_dtype",
          value=np.zeros((2,), np.float16),
          expected=np.float16,
      ),
      dict(testcase_name="atom_dtype", value=1.0, expected=np.float32),
  )
  def test_value_dtype(self, value, expected):
    # The atom is float32. A float16 value keeps its own dtype, and a bare
    # Python float falls back to the atom dtype.
    closed = jax.make_jaxpr(lambda x: x + 1.0)(np.zeros((2,), np.float32))
    atom = closed.jaxpr.invars[0]
    got = rounding_bound._value_dtype(value, atom)  # pylint: disable=protected-access
    self.assertEqual(np.dtype(expected), got)


class DiscreteResultTest(absltest.TestCase):

  def test_is_finite_of_an_overflow_with_error_is_undecided(self):
    def fn(x):
      return jnp.where(jnp.isfinite(x * 1e38), x, 0.0)

    with self.assertRaisesRegex(
        jaxpr_eval.UndecidedError, "is_finite_within_error_bound"
    ):
      _bounds(fn, np.full((2,), 10.0, np.float32))


class OutputMatchTest(absltest.TestCase):

  def test_transposed_output_is_a_shape_mismatch(self):
    x = np.ones((2, 4), np.float32)
    result = _run(lambda v: v.T * 1.0, (x,), lambda v: v * 1.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("output_shape_mismatch:0",))

  def test_integer_kernel_output_for_a_float_reference_is_unknown(self):
    x = np.ones((2, 4), np.float32)
    result = _run(
        lambda v: (v * 2.0).astype(jnp.int32), (x,), lambda v: v * 2.0
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("output_dtype_mismatch:0",))

  def test_abstract_inputs_are_seeded_random(self):
    args = (jax.ShapeDtypeStruct((8, 128), jnp.float32),)
    result = _run(_times_three, args, _times_three)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn("inputs: seeded random", result.scope.assumptions)

  def test_exact_minus_inf_mask_must_match(self):
    def reference(v):
      return jnp.where(v > 2.0, v * 3.0, -jnp.inf)

    def dropped_mask(v):
      return jnp.where(v > 2.0, v * 3.0, -1e30)

    self.assertEqual(
        _run(reference, (_X,), reference).verdict,
        findings.Verdict.BOUNDED_PASS,
    )
    result = _run(dropped_mask, (_X,), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    witness = result.findings[0].witness
    self.assertIsNone(witness["reference_value"])
    self.assertEqual(witness["bound"], 0.0)

  def test_exact_nan_fill_must_match(self):
    def reference(v):
      return jnp.where(v > 2.0, v * 3.0, jnp.nan)

    def zero_fill(v):
      return jnp.where(v > 2.0, v * 3.0, 0.0)

    self.assertEqual(
        _run(reference, (_X,), reference).verdict,
        findings.Verdict.BOUNDED_PASS,
    )
    result = _run(zero_fill, (_X,), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_default_nan_gather_fill_must_match(self):
    x = np.linspace(1.0, 2.0, 8, dtype=np.float32)
    index = np.array([0, 3, 100], dtype=np.int32)

    def reference(v):
      return v.at[index].get(mode="fill")

    def zero_fill(v):
      return v.at[index].get(mode="fill", fill_value=0.0)

    result = _run(zero_fill, (x,), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEqual(result.findings[0].witness["index"], [2])

  def test_overflowed_reference_elements_are_counted(self):
    def reference(v):
      return jnp.exp(v * 30.0)

    result = _run(reference, (_X,), reference)
    self.assertTrue(
        any(
            r.startswith("nonfinite_reference_elements_skipped:0=")
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_output_count_mismatch_is_unknown(self):
    x = np.ones((2, 4), np.float32)
    result = _run(lambda v: (v * 2.0, v), (x,), lambda v: v * 2.0)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("output_count_mismatch:2!=1",))

  def test_integer_outputs_on_both_sides_are_skipped(self):
    x = np.ones((2, 4), np.float32)

    def fn(v):
      return v * 2.0, jnp.argmax(v, axis=1)

    result = _run(fn, (x,), fn)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn("non_float_output_skipped:1", result.reasons)

  def test_trace_error_is_unknown(self):
    def broken(v):
      raise ValueError("cannot trace")

    result = _run(broken, (_X,), _times_three)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertTrue(result.reasons[0].startswith("trace_error:ValueError"))

  def test_zero_budget_stops_before_the_reference(self):
    result = rounding_bound.run(
        _times_three,
        (_X,),
        _SCOPE,
        reference=_times_three,
        is_tpu_target=False,
        budget_s=0.0,
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(result.reasons, ("budget_exceeded_before_reference",))

  def test_kernel_prints_do_not_reach_stdout(self):
    def printing_kernel(v):
      jax.debug.print("kernel says hello")
      return v * 3.0

    outer = io.StringIO()
    with contextlib.redirect_stdout(outer):
      result = _run(printing_kernel, (_X,), _times_three)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertEqual(outer.getvalue(), "")


class KernelRoundingTest(absltest.TestCase):

  def test_narrow_store_that_is_the_output_is_not_a_compute_dtype(self):
    traced = jaxpr_util.trace(_narrow_store, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "float32")

  def test_narrow_store_widened_later_is_a_compute_dtype(self):
    def widened(x):
      return _narrow_store(x).astype(jnp.float32)

    traced = jaxpr_util.trace(widened, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_narrow_store_to_scratch_is_a_compute_dtype(self):
    # The narrow value goes to a scratch buffer and is read back, so the cast
    # is a compute rounding even though the output is also bfloat16.
    def body(x_ref, o_ref, s_ref):
      s_ref[...] = (x_ref[...] * 3.0).astype(jnp.bfloat16)
      o_ref[...] = jnp.exp(s_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)

    def kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
          scratch_shapes=[pltpu.VMEM(x.shape, jnp.bfloat16)],
      )(x)

    traced = jaxpr_util.trace(kernel, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_narrow_pallas_output_read_by_a_later_kernel_is_a_compute_dtype(
      self,
  ):
    # Stage 1 stores a bfloat16 result that stage 2 widens again. The other
    # bfloat16 output must not make the stage 1 cast look like a final store.
    def widen_body(m_ref, o_ref):
      o_ref[...] = m_ref[...].astype(jnp.float32) * 2.0

    def two_stage(x):
      mid = _narrow_store(x)
      out = pl.pallas_call(
          widen_body, out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32)
      )(mid)
      return out, x.astype(jnp.bfloat16)

    traced = jaxpr_util.trace(two_stage, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")
    res = _run(two_stage, (_X,), lambda x: (x * 6.0, x.astype(jnp.bfloat16)))
    self.assertNotEqual(res.verdict, findings.Verdict.FINDING, res)

  def test_narrow_store_to_an_output_that_is_read_back_is_a_compute_dtype(
      self,
  ):
    # The output ref is used as a narrow accumulator and read back.
    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...].astype(jnp.bfloat16)
      o_ref[...] = (o_ref[...].astype(jnp.float32) * 3.0).astype(jnp.bfloat16)

    def kernel(x):
      return pl.pallas_call(
          body, out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16)
      )(x)

    traced = jaxpr_util.trace(kernel, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_narrow_store_to_an_aliased_output_is_a_compute_dtype(self):
    # The output aliases the input, so the kernel can read the narrow store
    # back through the input ref, for example on a later grid step.
    def body(x_ref, o_ref):
      o_ref[...] = (x_ref[...].astype(jnp.float32) * 3.0).astype(jnp.bfloat16)

    def kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
          input_output_aliases={0: 0},
      )(x)

    traced = jaxpr_util.trace(kernel, (_X.astype(jnp.bfloat16),))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_shared_helper_at_a_final_and_a_widened_site_is_a_compute_dtype(
      self,
  ):
    # JAX reuses the jaxpr of `narrow` for both calls. Only the first call
    # result is a final output, and the second one is widened again. So the
    # narrowing cast in the shared body is a compute rounding.
    @jax.jit
    def narrow(x):
      return (x * 3.0).astype(jnp.bfloat16)

    def kernel(x):
      return narrow(x), narrow(x).astype(jnp.float32) * 2.0

    traced = jaxpr_util.trace(kernel, (_X,))
    bodies = []
    for eqn in traced.jaxpr.eqns:
      bodies.extend(body for _, body in jaxpr_util.sub_jaxprs(eqn))
    self.assertLen(bodies, 2)
    self.assertIs(bodies[0], bodies[1])
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_shared_kernel_body_widened_at_one_site_is_a_compute_dtype(
      self,
  ):
    # Both pallas_calls use one kernel body. The second result is widened
    # again, so the narrow store in the shared body is a compute rounding.
    def kernel(x):
      first = _narrow_store(x)
      second = _narrow_store(x).astype(jnp.float32) * 2.0
      return first, second

    traced = jaxpr_util.trace(kernel, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")

  def test_write_only_branch_before_a_read_back_is_a_compute_dtype(self):
    # The first cond only stores to o_ref. The second cond reads o_ref back
    # and widens it. So the narrowing cast in the first cond is a compute
    # rounding, although its own branch never reads the ref.
    def store(x_ref, o_ref, p_ref):
      del p_ref
      o_ref[...] = (x_ref[...] * 3.0).astype(jnp.bfloat16)

    def read_back(x_ref, o_ref, p_ref):
      del x_ref
      p_ref[...] = o_ref[...].astype(jnp.float32) * 2.0

    def body(x_ref, o_ref, p_ref):
      pred = x_ref[0, 0] > 0.0
      jax.lax.cond(pred, store, store, x_ref, o_ref, p_ref)
      jax.lax.cond(pred, read_back, read_back, x_ref, o_ref, p_ref)

    def kernel(x):
      return pl.pallas_call(
          body,
          out_shape=(
              jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
              jax.ShapeDtypeStruct(x.shape, jnp.float32),
          ),
      )(x)

    traced = jaxpr_util.trace(kernel, (_X,))
    *_, dtype = rounding_bound.kernel_rounding(traced, is_tpu_target=False)
    self.assertEqual(dtype, "bfloat16")


class OpaqueReferenceTest(parameterized.TestCase):

  def _ffi_reference(self, x):
    return jax.ffi.ffi_call(
        "xparity_test_missing_target", jax.ShapeDtypeStruct(x.shape, x.dtype)
    )(x)

  def test_opaque_reference_call_is_not_run(self):
    # An FFI call in the reference may be TPU-only or have side effects, so it
    # must give UNKNOWN without being bound on the CPU.
    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      res = _run(_times_three, (_X,), self._ffi_reference)
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("unsupported_primitive:ffi_call", res.reasons)
    bound = [c.args[0].primitive.name for c in bind.call_args_list]
    self.assertNotIn("ffi_call", bound)

  def test_evaluate_skips_not_evaluated_primitives_at_any_depth(self):
    closed = jax.make_jaxpr(jax.jit(self._ffi_reference))(_X)
    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      with self.assertRaisesRegex(
          jaxpr_eval.UndecidedError, "unsupported_primitive:ffi_call"
      ):
        jaxpr_eval.evaluate(
            closed,
            [_X],
            [None],
            rule=lambda eqn, ins, outs, states: [None] * len(outs),
            const_state=lambda v: None,
            not_evaluated={"ffi_call"},
        )
    bound = [c.args[0].primitive.name for c in bind.call_args_list]
    self.assertNotIn("ffi_call", bound)

  def _ffi_in_cond(self, x):
    return jax.lax.cond(
        x[0, 0] > 0.0, self._ffi_reference, lambda v: v * 3.0, x
    )

  def _ffi_in_scan(self, x):
    def step(carry, row):
      return carry, self._ffi_reference(row)

    return jax.lax.scan(step, 0.0, x)[1]

  @parameterized.parameters("cond", "scan")
  def test_opaque_call_inside_control_flow_is_not_run(self, outer):
    # `bind` of the control flow equation would run the FFI call inside it.
    reference = {"cond": self._ffi_in_cond, "scan": self._ffi_in_scan}[outer]
    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      res = _run(_times_three, (_X,), reference)
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("unsupported_primitive:ffi_call", res.reasons)
    bound = [c.args[0].primitive.name for c in bind.call_args_list]
    self.assertNotIn(outer, bound)
    self.assertNotIn("ffi_call", bound)

  def test_evaluate_rejects_a_primitive_inside_cond_before_bind(self):
    closed = jax.make_jaxpr(self._ffi_in_cond)(_X)
    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      with self.assertRaisesRegex(
          jaxpr_eval.UndecidedError, "unsupported_primitive:ffi_call"
      ):
        jaxpr_eval.evaluate(
            closed,
            [_X],
            [None],
            rule=lambda eqn, ins, outs, states: [None] * len(outs),
            const_state=lambda v: None,
            not_evaluated={"ffi_call"},
        )
    bound = [c.args[0].primitive.name for c in bind.call_args_list]
    self.assertNotIn("cond", bound)

  @parameterized.parameters("pure_callback", "debug_callback")
  def test_host_callback_in_reference_is_not_run(self, name):
    # The check cannot see the Python body of a host callback. It must not
    # run it, and a discrete result from it is not exact.
    calls = []

    def positive(v):
      calls.append(name)
      return np.asarray(v) > 0

    mask_shape = jax.ShapeDtypeStruct(_X.shape, jnp.bool_)

    def reference(x):
      if name == "pure_callback":
        mask = jax.pure_callback(positive, mask_shape, x)
      else:
        jax.debug.callback(positive, x)
        mask = x > 0
      return jnp.where(mask, x * 3.0, 0.0)

    res = _run(_times_three, (_X,), reference)
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn(f"unsupported_primitive:{name}", res.reasons)
    self.assertEmpty(calls)

  def test_exported_call_in_reference_is_not_run(self):
    # The body of an exported call is a serialized module, not a jaxpr. It must
    # not run, and its discrete result is not exact.
    exported = export.export(jax.jit(lambda v: v * 3.0 > 1.5))(
        jax.ShapeDtypeStruct(_X.shape, _X.dtype)
    )

    def reference(x):
      return jnp.where(exported.call(x), x * 3.0, 0.0)

    with mock.patch.object(jaxpr_eval, "bind", wraps=jaxpr_eval.bind) as bind:
      res = _run(
          lambda x: jnp.where(x * 3.0 > 1.5, x * 3.0, 0.0), (_X,), reference
      )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("unsupported_primitive:call_exported", res.reasons)
    bound = [c.args[0].primitive.name for c in bind.call_args_list]
    self.assertNotIn("call_exported", bound)

  def test_opaque_primitives_include_the_shared_set(self):
    # io_callback has no end-to-end test here: its import needs another dep.
    self.assertContainsSubset(
        jaxpr_eval.OPAQUE_PRIMITIVES | {"pallas_call", "io_callback"},
        rounding_bound._OPAQUE_PRIMITIVES,  # pylint: disable=protected-access
    )

  def test_evaluate_rejects_a_call_primitive_in_not_evaluated(self):
    closed = jax.make_jaxpr(jax.nn.relu)(_X)
    names = [eqn.primitive.name for eqn in closed.jaxpr.eqns]
    self.assertIn("custom_jvp_call", names)
    with self.assertRaisesRegex(
        jaxpr_eval.UndecidedError, "^unsupported_primitive:custom_jvp_call$"
    ):
      jaxpr_eval.evaluate(
          closed,
          [_X],
          [None],
          rule=lambda eqn, ins, outs, states: [None] * len(outs),
          const_state=lambda v: None,
          not_evaluated={"custom_jvp_call"},
      )

  def test_pallas_call_in_reference_has_unsupported_reason(self):
    res = _run(_times_three, (_X,), _narrow_store)
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("unsupported_primitive:pallas_call", res.reasons)

  @parameterized.named_parameters(
      dict(
          testcase_name="caller_list",
          not_evaluated=frozenset({"pallas_call"}),
          reason="unsupported_primitive:pallas_call",
      ),
      dict(
          testcase_name="default",
          not_evaluated=frozenset(),
          reason="primitive:pallas_call",
      ),
  )
  def test_evaluate_pallas_call_reason(self, not_evaluated, reason):
    closed = jax.make_jaxpr(_narrow_store)(_X)
    with self.assertRaisesRegex(jaxpr_eval.UndecidedError, f"^{reason}$"):
      jaxpr_eval.evaluate(
          closed,
          [_X],
          [None],
          rule=lambda eqn, ins, outs, states: [None] * len(outs),
          const_state=lambda v: None,
          not_evaluated=not_evaluated,
      )


class SmallErrorTest(parameterized.TestCase):
  """Errors below the rounding unit of a value still count."""

  @parameterized.named_parameters(
      dict(testcase_name="square", power=jax.lax.square),
      dict(
          testcase_name="integer_pow",
          power=lambda v: jax.lax.integer_pow(v, 2),
      ),
  )
  def test_repeated_square_keeps_float64_error_under_x64(self, power):
    # 49 * (1 / 49) is 1 - 2**-53 in float64, and 10 squares give about
    # 1 - 2**-43. The reference 49 / 49 is 1. An error bound of 2**-53 at 1.0
    # must grow with each square, not round away.
    def chain(v):
      for _ in range(10):
        v = power(v)
      return v

    with jax.enable_x64(True):
      x = np.array([49.0], dtype=np.float64)
      y = np.array([49.0], dtype=np.float64)
      res = _run(
          lambda a, b: chain(a * (1.0 / b)),
          (x, y),
          lambda a, b: chain(a / b),
      )
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  @parameterized.named_parameters(
      dict(testcase_name="float32", source=np.float32),
      dict(testcase_name="bfloat16", source=jnp.bfloat16),
  )
  def test_float16_output_cast_allows_subnormal_rounding(self, source):
    # 3e-6 is a float16 subnormal and 3e-9 underflows to 0 in float16. A
    # correct cast to a float16 output must pass.
    x = np.array([3e-6, 3e-9], dtype=source)
    res = _run(lambda a: a.astype(jnp.float16), (x,), lambda a: a)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  def test_reduce_precision_bounds_underflow(self):
    # 3e-9 is below the smallest normal number 2**-14 of a 5 bit exponent, so
    # the reference gives 0 or a subnormal. The bound must cover the error.
    x = np.array([3e-9, 1.0], dtype=np.float32)
    res = _run(
        lambda a: a,
        (x,),
        lambda a: jax.lax.reduce_precision(
            a, exponent_bits=5, mantissa_bits=10
        ),
    )
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  @parameterized.named_parameters(
      dict(
          testcase_name="convert",
          narrow=lambda v: v.astype(jnp.bfloat16),
      ),
      dict(
          testcase_name="reduce_precision",
          narrow=lambda v: jax.lax.reduce_precision(
              v, exponent_bits=8, mantissa_bits=7
          ),
      ),
  )
  def test_narrowing_keeps_an_exact_infinity_exact(self, narrow):
    x = np.array([1.0, 3.0], dtype=np.float32)
    (bound,) = _bounds(
        lambda v: narrow(jnp.where(v > 2.0, v * 3.0, -jnp.inf)), x
    )
    self.assertEqual(float(bound[0]), 0.0)
    self.assertTrue(np.isfinite(bound[1]), bound)

  def test_convert_floor_uses_the_reference_margin(self):
    # The computed operand is 0, but the exact one can be up to 1e-9 away. It
    # can round as a float16 subnormal, so the floor u * tiny applies.
    op = _op(
        lambda v: v.astype(jnp.float16),
        "convert_element_type",
        _f32(0.0),
        _f64(0.0),
        2.0**-24,
    )
    shifted = dataclasses.replace(op, ref_bounds=_f64(1e-9))
    got = rounding_bound._bound_convert(shifted)  # pylint: disable=protected-access
    self.assertGreaterEqual(float(got[0]), 2.0**-11 * 2.0**-14)

  def test_negative_power_bound_has_no_overflow_or_underflow(self):
    # |1/a - 1/a'| is about e / a**2 = 1e-210 here.
    big = rounding_bound._power_bound(  # pylint: disable=protected-access
        np.array([1e200]), np.array([1e190]), -1
    )
    self.assertGreater(float(big[0]), 0.9e-210)
    small = rounding_bound._power_bound(  # pylint: disable=protected-access
        np.array([1e-200]), np.array([0.0]), -1
    )
    self.assertEqual(float(small[0]), 0.0)

  def test_reordered_add_chain_is_outside_the_model(self):
    # Each 2**25 + 2 in the kernel rounds to 2**25, so the kernel gives 0 and
    # the reference gives 20. A binary add or sub charges rounding on its
    # computed operands, so a reordered chain of them can exceed the bound.
    # The module docstring and the run scope state this limit. This test
    # pins it, so a later change that covers such chains must update it.
    big = np.array([2.0**25], dtype=np.float32)
    two = np.array([2.0], dtype=np.float32)

    def reference(a, b, *c):
      out = a - b
      for term in c:
        out = out + term
      return out

    def kernel(a, b, *c):
      out = a
      for term in c:
        out = out + term
      return out - b

    res = _run(kernel, (big, big) + (two,) * 10, reference)
    self.assertEqual(res.verdict, findings.Verdict.FINDING, res)
    self.assertIn(
        "the kernel may reorder the terms of one add, sub, reduce_sum, cumsum"
        " or dot_general, not a chain of adds and subs",
        res.scope.assumptions,
    )

  def test_float64_kernel_without_rounding_uses_float64(self):
    # The kernel misses the + 1e-8. A float32 unit roundoff would hide this
    # float64 error.
    with jax.enable_x64(True):
      x = np.array([1.0], dtype=np.float64)
      *_, dtype = rounding_bound.kernel_rounding(
          jaxpr_util.trace(lambda a: a, (x,)), is_tpu_target=False
      )
      res = _run(lambda a: a, (x,), lambda a: a + 1e-8)
    self.assertEqual(dtype, "float64")
    self.assertEqual(res.verdict, findings.Verdict.FINDING, res)

  def test_output_cast_that_overflows_is_not_a_finding(self):
    # 1e5 is above the float16 maximum 65504, so a correct float16 output is
    # inf. That element has no finite bound. The 1.0 element is still judged.
    x = np.array([1e5, 1.0], dtype=np.float32)
    res = _run(lambda a: a.astype(jnp.float16), (x,), lambda a: a)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)
    self.assertIn("unbounded_elements:0=1", res.reasons)

  def test_float64_default_dot_has_no_bf16_operand_rounding(self):
    # A plain precision does not cast float64 operands to bfloat16, so a
    # default float64 dot on a TPU target adds no operand rounding.
    with jax.enable_x64(True):
      x = np.ones((8, 16), dtype=np.float64)
      y = np.ones((16, 8), dtype=np.float64)
      _, dot_roundoff, _ = rounding_bound.kernel_rounding(
          jaxpr_util.trace(jnp.dot, (x, y)), is_tpu_target=True
      )
    self.assertEqual(0.0, dot_roundoff)

  def test_cast_to_a_smaller_max_narrows(self):
    # float8_e4m3 has the same precision as float8_e4m3fn and the same
    # smallest normal number, but a smaller largest value: 240, not 448.
    self.assertTrue(
        rounding_bound._cast_narrows(  # pylint: disable=protected-access
            jnp.float8_e4m3fn, jnp.float8_e4m3
        )
    )

  def test_output_cast_to_a_smaller_max_is_not_a_finding(self):
    # 448 is above the float8_e4m3 maximum 240, so a correct output is inf.
    # That element has no finite bound. The 1.0 element is still judged.
    x = np.array([448.0, 1.0], dtype=jnp.float8_e4m3fn)
    res = _run(lambda a: a.astype(jnp.float8_e4m3), (x,), lambda a: a)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)
    self.assertIn("unbounded_elements:0=1", res.reasons)

  def test_reduce_precision_that_can_overflow_is_unbounded(self):
    # The reference gives 65504, the largest value with 5 exponent bits and
    # 10 mantissa bits. The reordered kernel rounds 2**29 + 65504 up, and
    # reduce_precision makes it inf. The bound must not stay finite.
    x, y, z = _f32(65504.0, 2.0**29, -(2.0**29))

    def narrow(v):
      return jax.lax.reduce_precision(v, exponent_bits=5, mantissa_bits=10)

    res = _run(
        lambda a, b, c: narrow((a + b) + c),
        (x, y, z),
        lambda a, b, c: narrow(a + (b + c)),
    )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("no_finite_bound", res.reasons)

  def test_reference_cast_that_can_overflow_is_unbounded(self):
    # The reference gives 65504, the float16 maximum, with an error of about
    # 128 from y + z. The reordered kernel rounds 2**29 + 65504 up and
    # overflows to inf. The bound must not stay finite.
    x, y, z = _f32(65504.0, 2.0**29, -(2.0**29))
    res = _run(
        lambda a, b, c: ((a + b) + c).astype(jnp.float16),
        (x, y, z),
        lambda a, b, c: (a + (b + c)).astype(jnp.float16),
    )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("no_finite_bound", res.reasons)

  def test_reference_cast_to_float16_bounds_underflow(self):
    x = np.array([3e-9], dtype=np.float32)
    (bound,) = _bounds(lambda a: a.astype(jnp.float16), x)
    self.assertGreaterEqual(float(bound[0]), 3e-9)

  @parameterized.named_parameters(
      dict(testcase_name="sub", combine=lambda s: s - 1.0),
      dict(testcase_name="add", combine=lambda s: s + 1.0),
      dict(testcase_name="two_infinities", combine=lambda s: s + s),
  )
  def test_add_of_an_exact_infinity_is_exact(self, combine):
    # A masked value is -inf with no error. -inf plus a finite value, or plus
    # -inf again, is -inf with no error.
    x = np.array([1.0, 3.0], dtype=np.float32)
    (bound,) = _bounds(
        lambda v: combine(jnp.where(v > 2.0, v * 3.0, -jnp.inf)), x
    )
    self.assertEqual(float(bound[0]), 0.0)
    self.assertTrue(np.isfinite(bound[1]), bound)

  def test_masked_softmax_is_bounded(self):
    # Every row has masked -inf logits. They must not make the row sum, and
    # so the whole row, unbounded.
    def masked_softmax(v):
      s = jnp.where(jnp.arange(v.shape[-1]) % 2 == 0, v, -jnp.inf)
      e = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
      return e / jnp.sum(e, axis=-1, keepdims=True)

    res = _run(masked_softmax, (_X,), masked_softmax)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)
    self.assertFalse(
        [r for r in res.reasons if r.startswith("unbounded_elements")], res
    )

  def test_reduce_precision_wider_exponent_bounds_float16_underflow(self):
    # exponent_bits=8 is more than the 5 exponent bits of float16, so the
    # smallest normal number stays 2**-14. With 7 mantissa bits, the float16
    # subnormals 2**-24 and 3e-6 lose bits in the reference.
    x = np.array([2.0**-24, 3e-6, 1.0], dtype=np.float16)
    res = _run(
        lambda a: a,
        (x,),
        lambda a: jax.lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7),
    )
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  @parameterized.named_parameters(
      dict(testcase_name="max", sign=1.0),
      dict(testcase_name="min", sign=-1.0),
  )
  def test_same_dtype_output_that_can_overflow_is_unbounded(self, sign):
    # In float16, 65504 + 64 rounds past the largest value 65504 to inf. The
    # reference a + (b + c) gives 65504 with a bound of about 32. So the
    # reordered kernel can correctly give inf, and the element must have no
    # finite bound, also when both outputs are float16.
    x, y, z = (
        np.array([sign * v], dtype=np.float16) for v in (65504.0, 64.0, -64.0)
    )
    res = _run(
        lambda a, b, c: (a + b) + c,
        (x, y, z),
        lambda a, b, c: a + (b + c),
    )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("no_finite_bound", res.reasons)


class DotAlgorithmTest(parameterized.TestCase):
  """Explicit dot algorithms round operands and the accumulation."""

  @parameterized.named_parameters(
      dict(
          testcase_name="f16_f16_f32",
          preset=jax.lax.DotAlgorithmPreset.F16_F16_F32,
          dtype=np.float32,
          is_tpu_target=True,
          want_u=2.0**-24,
          want_dot=2.0**-11,
      ),
      dict(
          testcase_name="f16_f16_f16",
          preset=jax.lax.DotAlgorithmPreset.F16_F16_F16,
          dtype=np.float32,
          is_tpu_target=True,
          want_u=2.0**-11,
          want_dot=2.0**-11,
      ),
      dict(
          testcase_name="bf16_bf16_f32_on_float16_cpu",
          preset=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          dtype=np.float16,
          is_tpu_target=False,
          want_u=2.0**-24,
          want_dot=2.0**-8,
      ),
  )
  def test_kernel_rounding_reads_the_algorithm(
      self, preset, dtype, is_tpu_target, want_u, want_dot
  ):
    x = np.ones((8, 16), dtype=dtype)
    y = np.ones((16, 8), dtype=dtype)

    def kernel(a, b):
      return jax.lax.dot(
          a, b, precision=preset, preferred_element_type=jnp.float32
      )

    u, dot_roundoff, _ = rounding_bound.kernel_rounding(
        jaxpr_util.trace(kernel, (x, y)), is_tpu_target=is_tpu_target
    )
    self.assertEqual(want_u, u)
    self.assertEqual(want_dot, dot_roundoff)

  def test_reference_dot_algorithm_rounding_is_bounded(self):
    # On the CPU, F16_F16_F32 casts the float32 operands to float16.
    y = np.ascontiguousarray(_X.T)

    def reference(a, b):
      return jax.lax.dot(
          a,
          b,
          precision=jax.lax.DotAlgorithmPreset.F16_F16_F32,
          preferred_element_type=jnp.float32,
      )

    def kernel(a, b):
      return jax.lax.dot(a, b, precision=jax.lax.Precision.HIGHEST)

    res = _run(kernel, (_X, y), reference)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  # 2.9e-8 is below half the float16 subnormal spacing 2**-24, so a cast to
  # float16 makes it 0. The cast error is at most u * tiny = 2**-25.
  @parameterized.named_parameters(
      dict(testcase_name="in_reference", algorithm_in_reference=True),
      dict(testcase_name="in_kernel", algorithm_in_reference=False),
  )
  def test_algorithm_operand_underflow_is_bounded(self, algorithm_in_reference):
    a = np.array([[2.9e-8]], dtype=np.float32)
    b = np.array([[1.0]], dtype=np.float32)
    narrow = functools.partial(
        _dot_with, jax.lax.DotAlgorithmPreset.F16_F16_F32
    )
    wide = functools.partial(_dot_with, jax.lax.Precision.HIGHEST)
    if algorithm_in_reference:
      res = _run(wide, (a, b), narrow)
    else:
      res = _run(narrow, (a, b), wide)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  def test_algorithm_operand_overflow_is_unbounded(self):
    # 1e5 is above the float16 maximum 65504, so the kernel gives inf. The
    # element must have no finite bound.
    a = np.array([[1e5]], dtype=np.float32)
    b = np.array([[1.0]], dtype=np.float32)
    res = _run(
        functools.partial(_dot_with, jax.lax.DotAlgorithmPreset.F16_F16_F32),
        (a, b),
        functools.partial(_dot_with, jax.lax.Precision.HIGHEST),
    )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertIn("no_finite_bound", res.reasons)

  def test_bfloat16_to_float16_algorithm_cast_is_bounded(self):
    # float16 has a larger smallest normal number than bfloat16. 3e-8 in
    # bfloat16 becomes 0 in float16, though float16 has more mantissa bits.
    a = np.array([[3e-8]], dtype=jnp.bfloat16)
    b = np.array([[1.0]], dtype=jnp.bfloat16)
    res = _run(
        functools.partial(_dot_with, jax.lax.Precision.HIGHEST),
        (a, b),
        functools.partial(_dot_with, jax.lax.DotAlgorithmPreset.F16_F16_F32),
    )
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  @parameterized.named_parameters(
      dict(
          testcase_name="underflow",
          value=3e-8,
          verdict=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="overflow",
          value=1e5,
          verdict=findings.Verdict.UNKNOWN,
      ),
  )
  def test_bfloat16_to_float16_cast_before_a_dot(self, value, verdict):
    # The cast has a finer unit roundoff, but a smaller range. 3e-8 becomes 0
    # and 1e5 becomes inf in float16.
    a = np.array([[value]], dtype=jnp.bfloat16)
    b = np.array([[1.0]], dtype=jnp.bfloat16)

    def kernel(x, y):
      return _dot_with(
          jax.lax.Precision.HIGHEST,
          x.astype(jnp.float16),
          y.astype(jnp.float16),
      )

    res = _run(
        kernel,
        (a, b),
        functools.partial(_dot_with, jax.lax.Precision.HIGHEST),
    )
    self.assertEqual(res.verdict, verdict, res)


def _dot_with(precision, a, b):
  return jax.lax.dot(
      a, b, precision=precision, preferred_element_type=jnp.float32
  )


def _op(fn, name, operands, bounds, u):
  """Builds the `_Op` of the `name` equation of `fn` traced on `operands`."""
  closed = jax.make_jaxpr(fn)(*operands)
  eqn = next(
      s.eqn for s in jaxpr_util.walk(closed) if s.eqn.primitive.name == name
  )
  value = np.asarray(fn(*operands), dtype=np.float64)
  return rounding_bound._Op(  # pylint: disable=protected-access
      eqn=eqn,
      operands=[np.asarray(o, np.float64) for o in operands],
      bounds=list(bounds),
      value=value,
      u=u,
      model=rounding_bound._Model(None),  # pylint: disable=protected-access
  )


class SumRoundingTest(absltest.TestCase):
  """The rounding term of a sum covers the error already in its terms."""

  def setUp(self):
    super().setUp()
    self.a = np.linspace(-1.0, 2.0, 200).astype(np.float32)
    self.e = np.full(200, 0.5)
    self.u = 2.0**-8
    self.g = kernel_run.gamma(199, self.u)

  def test_reduce_sum(self):
    op = _op(jnp.sum, "reduce_sum", [self.a], [self.e], self.u)
    want = self.e.sum() + self.g * (np.abs(self.a) + self.e).sum()
    got = rounding_bound._bound_reduce_sum(op)  # pylint: disable=protected-access
    np.testing.assert_allclose(got, want)

  def test_cumsum(self):
    op = _op(jnp.cumsum, "cumsum", [self.a], [self.e], self.u)
    want = np.cumsum(self.e) + self.g * np.cumsum(np.abs(self.a) + self.e)
    got = rounding_bound._bound_cumsum(op)  # pylint: disable=protected-access
    np.testing.assert_allclose(got, want)

  def test_dot_general(self):
    lhs = self.a.reshape(1, 200)
    rhs = np.ones((200, 1), np.float32)
    e_lhs, e_rhs = self.e.reshape(1, 200), np.zeros((200, 1))
    op = _op(jnp.dot, "dot_general", [lhs, rhs], [e_lhs, e_rhs], self.u)
    moved = e_lhs @ np.abs(rhs)
    want = moved + kernel_run.gamma(200, self.u) * (
        (np.abs(lhs) + e_lhs) @ np.abs(rhs)
    )
    got = rounding_bound._bound_dot_general(op)  # pylint: disable=protected-access
    np.testing.assert_allclose(got, want)

  def test_add_cancelling_sum_reassociation_passes(self):
    a = np.array([2.0**25], dtype=np.float32)
    b = np.array([-(2.0**25)], dtype=np.float32)
    c = np.array([1.0], dtype=np.float32)
    result = _run(
        lambda x, y, z: x + (y + z),
        (a, b, c),
        lambda x, y, z: (x + y) + z,
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_sub_cancelling_sum_reassociation_passes(self):
    # In float32, 1 - 2**25 rounds to -2**25, so the kernel gives 0 and the
    # reference gives 1. The kernel only reorders the reference, so the
    # bound must cover this error.
    a = np.array([2.0**25], dtype=np.float32)
    b = np.array([2.0**25], dtype=np.float32)
    c = np.array([1.0], dtype=np.float32)
    result = _run(
        lambda x, y, z: x + (z - y),
        (a, b, c),
        lambda x, y, z: (x - y) + z,
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_sub_uses_operand_magnitude_rounding(self):
    # The result is 0, but the rounding term uses |a| + |b|, like an add.
    a = np.array([10.0], dtype=np.float32)
    b = np.array([10.0], dtype=np.float32)
    zero = np.array([0.0], dtype=np.float64)
    op = _op(lambda x, y: x - y, "sub", [a, b], [zero, zero], 2.0**-24)
    got = rounding_bound._bound_sub(op)  # pylint: disable=protected-access
    np.testing.assert_array_equal(got, np.array([20.0 * 2.0**-24]))

  def test_sqrt_reaches_zero_is_infinite_and_exact_zero_is_finite(self):
    a = np.array([0.0, 1e-6, 4.0], dtype=np.float32)
    e = np.array([0.0, 2e-6, 0.5], dtype=np.float64)
    op = _op(jnp.sqrt, "sqrt", [a], [e], 2.0**-24)
    got = rounding_bound._bound_sqrt(op)  # pylint: disable=protected-access
    self.assertEqual(got[0], 0.0)
    self.assertTrue(np.isinf(got[1]), got)
    self.assertTrue(np.isfinite(got[2]), got)

  def test_dot_general_operand_roundoff_counts_finer_float_dtypes(self):
    lhs_f16 = np.ones((1, 4), np.float16)
    rhs_bf16 = np.ones((4, 1), jnp.bfloat16)
    # Use identical input dtypes for a clean dot equation: float16 vs bf16.
    f16_op = _op(
        lambda x, y: jax.lax.dot_general(
            x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ),
        "dot_general",
        [lhs_f16, lhs_f16.T],
        [np.zeros((1, 4)), np.zeros((4, 1))],
        2.0**-24,
    )
    bf16_u = kernel_run.unit_roundoff(jnp.bfloat16)
    f16_with_bf16 = rounding_bound._Op(  # pylint: disable=protected-access
        eqn=f16_op.eqn,
        operands=f16_op.operands,
        bounds=f16_op.bounds,
        value=f16_op.value,
        u=f16_op.u,
        model=rounding_bound._Model(None, dot_operand_dtypes=(jnp.bfloat16,)),  # pylint: disable=protected-access
    )
    got_f16 = rounding_bound._bound_dot_general(f16_with_bf16)  # pylint: disable=protected-access
    # float16 has u = 2^-11 < 2^-8, so both operands get bf16 rounding.
    self.assertGreater(float(got_f16[0, 0]), 2.0 * bf16_u * 4.0)

    bf16_op = _op(
        lambda x, y: jax.lax.dot_general(
            x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ),
        "dot_general",
        [rhs_bf16.T, rhs_bf16],
        [np.zeros((1, 4)), np.zeros((4, 1))],
        2.0**-24,
    )
    bf16_with_bf16 = rounding_bound._Op(  # pylint: disable=protected-access
        eqn=bf16_op.eqn,
        operands=bf16_op.operands,
        bounds=bf16_op.bounds,
        value=bf16_op.value,
        u=bf16_op.u,
        model=rounding_bound._Model(None, dot_operand_dtypes=(jnp.bfloat16,)),  # pylint: disable=protected-access
    )
    got_bf16 = rounding_bound._bound_dot_general(bf16_with_bf16)  # pylint: disable=protected-access
    # bfloat16 operands are not finer than bf16_u, so only accumulation counts.
    self.assertLess(float(got_bf16[0, 0]), 1e-4)


def _f32(*values):
  return [np.array([v], dtype=np.float32) for v in values]


def _f64(*values):
  return [np.array([v], dtype=np.float64) for v in values]


class RefBoundsTest(parameterized.TestCase):
  """The kernel model shifts operands by the reference bound `e_ref`."""

  # In each case e_ref < margin < e_ref + e_ker, so only the kernel model with
  # `ref_bounds` reaches the pole or leaves the domain.
  @parameterized.named_parameters(
      dict(
          testcase_name="sqrt",
          fn=jnp.sqrt,
          name="sqrt",
          operands=_f32(1.5),
          bounds=_f64(1.0),
          ref_bounds=_f64(1.0),
      ),
      dict(
          testcase_name="rsqrt",
          fn=jax.lax.rsqrt,
          name="rsqrt",
          operands=_f32(1.5),
          bounds=_f64(1.0),
          ref_bounds=_f64(1.0),
      ),
      dict(
          testcase_name="log",
          fn=jnp.log,
          name="log",
          operands=_f32(1.5),
          bounds=_f64(1.0),
          ref_bounds=_f64(1.0),
      ),
      dict(
          testcase_name="log1p",
          fn=jnp.log1p,
          name="log1p",
          operands=_f32(0.5),
          bounds=_f64(1.0),
          ref_bounds=_f64(1.0),
      ),
      dict(
          testcase_name="div",
          fn=lambda x, y: x / y,
          name="div",
          operands=_f32(1.0, 1.5),
          bounds=_f64(0.0, 1.0),
          ref_bounds=_f64(0.0, 1.0),
      ),
      dict(
          testcase_name="integer_pow",
          fn=lambda x: jax.lax.integer_pow(x, -1),
          name="integer_pow",
          operands=_f32(1.5),
          bounds=_f64(1.0),
          ref_bounds=_f64(1.0),
      ),
  )
  def test_ref_bounds_reach_the_pole(
      self, fn, name, operands, bounds, ref_bounds
  ):
    op = _op(fn, name, operands, bounds, 2.0**-24)
    handler = rounding_bound._HANDLERS[name]  # pylint: disable=protected-access
    self.assertTrue(np.all(np.isfinite(handler(op))))
    shifted = dataclasses.replace(op, ref_bounds=ref_bounds)
    self.assertTrue(np.all(np.isinf(handler(shifted))))

  def test_ref_bounds_widen_mul(self):
    # r = 0 and e_ref = e_ker = 1: a * e_b + b * e_a + e_a * e_b = 1 + 1 + 1.
    op = _op(
        lambda x, y: x * y, "mul", _f32(0.0, 0.0), _f64(1.0, 1.0), 2.0**-24
    )
    shifted = dataclasses.replace(op, ref_bounds=_f64(1.0, 1.0))
    np.testing.assert_array_equal(rounding_bound._bound_mul(op), [1.0])  # pylint: disable=protected-access
    np.testing.assert_array_equal(rounding_bound._bound_mul(shifted), [3.0])  # pylint: disable=protected-access

  def test_ref_bounds_widen_dot_general(self):
    # u = 0 removes the rounding term, so only the moved errors remain.
    zero = np.zeros((1, 1), np.float32)
    one = np.ones((1, 1))
    op = _op(jnp.dot, "dot_general", [zero, zero], [one, one], 0.0)
    shifted = dataclasses.replace(op, ref_bounds=[one, one])
    np.testing.assert_array_equal(
        rounding_bound._bound_dot_general(op), [[1.0]]  # pylint: disable=protected-access
    )
    np.testing.assert_array_equal(
        rounding_bound._bound_dot_general(shifted), [[3.0]]  # pylint: disable=protected-access
    )


class RobustnessTest(absltest.TestCase):

  def test_jaxpr_eval_rejects_arity_mismatch(self):
    closed = jax.make_jaxpr(lambda x, y: x + y)(
        np.ones((2,), np.float32), np.ones((2,), np.float32)
    )
    with self.assertRaises(ValueError):
      jaxpr_eval.evaluate(
          closed,
          [np.ones((2,), np.float32)],
          [None],
          rule=lambda eqn, iv, ov, is_: [None] * len(ov),
          const_state=lambda v: None,
      )

  def test_jaxpr_eval_places_nested_call_consts_on_cpu(self):
    bias = jnp.ones((4,), jnp.float32)

    @jax.jit
    def add_bias(x):
      return x + bias

    def outer(x):
      return add_bias(x) * 2.0

    x = np.ones((4,), np.float32)
    real_device_put = jax.device_put
    put_arrays = []

    def tracking_put(val, device=None, **kwargs):
      put_arrays.append(val)
      return real_device_put(val, device, **kwargs)

    seen = []
    with mock.patch.object(
        jax, "device_put", autospec=True, side_effect=tracking_put
    ):
      values, _ = jaxpr_eval.evaluate(
          jax.make_jaxpr(outer)(x),
          [x],
          [None],
          rule=lambda eqn, iv, ov, is_: (
              seen.append(eqn.primitive.name) or [None] * len(ov)
          ),
          const_state=lambda v: None,
      )
    np.testing.assert_allclose(np.asarray(values[0]), np.full((4,), 4.0))
    self.assertIn("add", seen)
    self.assertTrue(
        any(isinstance(v, jax.Array) for v in put_arrays), put_arrays
    )

  def test_move_preserves_tiny_positive_bounds_without_underflow(self):
    rule = rounding_bound._BoundRule((rounding_bound._Model(None),))  # pylint: disable=protected-access
    a = np.ones((2, 2), np.float32)
    eqn = jax.make_jaxpr(lambda t: t.reshape(4))(a).jaxpr.eqns[0]
    tiny = np.array([[0.0, 1e-47], [1e-40, 1.0 + 2.0**-50]], dtype=np.float64)
    (moved_state,) = rule._move(eqn, [a], [a.reshape(4)], [(tiny,)])  # pylint: disable=protected-access
    moved = moved_state[0]
    self.assertEqual(moved[0], 0.0)
    self.assertGreater(moved[1], 0.0)
    self.assertTrue(np.all(moved >= tiny.reshape(4)), moved)

  def test_move_keeps_float64_bounds_under_x64(self):
    # With jax_enable_x64, a float64 bound below the float32 range stays
    # exact. It is not rounded up to the smallest float32 subnormal.
    # The new shape makes JAX emit a reshape, so the bound goes through `_move`.
    with jax.enable_x64(True):
      x = np.array([1e-100, 2e-100], dtype=np.float64)
      bounds = _bounds(lambda t: (t * 3.0).reshape(1, 2), x)
    self.assertEqual(bounds[0].shape, (1, 2))
    self.assertEqual(bounds[0].dtype, np.float64)
    self.assertTrue(np.all(bounds[0] > 0.0), bounds)
    self.assertTrue(np.all(bounds[0] < 1e-110), bounds)

  def test_round_up_float32_preserves_tiny_positive_bounds(self):
    tiny = np.array([0.0, 1e-47, 1e-40, 1.0 + 2.0**-50], dtype=np.float64)
    up = rounding_bound._round_up_float32(tiny)  # pylint: disable=protected-access
    self.assertEqual(up.dtype, np.float32)
    self.assertEqual(up[0], 0.0)
    self.assertGreater(up[1], 0.0)
    self.assertTrue(np.all(up.astype(np.float64) >= tiny), up)

  def test_discrete_comparison_combines_bounds_across_models(self):
    rule = rounding_bound._BoundRule(  # pylint: disable=protected-access
        (rounding_bound._Model(None), rounding_bound._Model(None))  # pylint: disable=protected-access
    )
    closed = jax.make_jaxpr(lambda a, b: a > b)(
        np.array([1.0], np.float32), np.array([0.0], np.float32)
    )
    eqn = closed.jaxpr.eqns[0]
    # Gap is 0.75: exceeds each individual bound (0.5), inside sum (1.0).
    a = np.array([0.75], np.float32)
    b = np.array([0.0], np.float32)
    state_a = (np.array([0.5]), np.array([0.5]))
    state_b = (np.array([0.0]), np.array([0.0]))
    with self.assertRaisesRegex(
        jaxpr_eval.UndecidedError, "comparison_within_error_bound"
    ):
      rule._check_discrete(eqn, [a, b], [state_a, state_b])  # pylint: disable=protected-access

  def test_discrete_is_finite_combines_bounds_across_models(self):
    rule = rounding_bound._BoundRule(  # pylint: disable=protected-access
        (rounding_bound._Model(None), rounding_bound._Model(None))  # pylint: disable=protected-access
    )
    fmax = float(jnp.finfo(np.float32).max)
    closed = jax.make_jaxpr(jnp.isfinite)(np.array([fmax], np.float32))
    eqn = closed.jaxpr.eqns[0]
    half_margin = np.array([fmax * 0.6], dtype=np.float64)
    val = np.array([fmax * 0.2], dtype=np.float32)
    # val + 0.6*fmax <= fmax per model, but val + 1.2*fmax > fmax combined.
    with self.assertRaisesRegex(
        jaxpr_eval.UndecidedError, "is_finite_within_error_bound"
    ):
      rule._check_discrete(eqn, [val], [(half_margin, half_margin)])  # pylint: disable=protected-access

  def test_optional_none_and_nested_pytree_args_supported(self):
    x = np.linspace(0.5, 2.0, 8, dtype=np.float32)
    y = np.linspace(1.0, 3.0, 8, dtype=np.float32)

    def fn(a, mask, pair):
      del mask
      return a + pair["v"]

    result = _run(fn, (x, None, {"v": y}), fn)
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
    result = _run(jax.vmap(single), (x,), lambda a: a * 2.0)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn(
        "vmapped grid axes marked parallel, as the TPU lowering does",
        result.scope.assumptions,
    )

  def test_gather_fill_negative_value_has_zero_oob_bound(self):
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idx = np.array([0, 2, 99], dtype=np.int32)

    def ref(a, i):
      return a.at[i].get(mode="fill", fill_value=-1.0)

    result = _run(ref, (x, idx), ref)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_gather_fill_positive_value_does_not_mask_oob_error(self):
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    idx = np.array([0, 2, 99], dtype=np.int32)

    def ref(a, i):
      return a.at[i].get(mode="fill", fill_value=5.0)

    def buggy(a, i):
      return a.at[i].get(mode="fill", fill_value=4.0)

    clean_res = _run(ref, (x, idx), ref)
    self.assertEqual(
        clean_res.verdict, findings.Verdict.BOUNDED_PASS, clean_res
    )
    bug_res = _run(buggy, (x, idx), ref)
    self.assertEqual(bug_res.verdict, findings.Verdict.FINDING, bug_res)
    self.assertEqual(bug_res.findings[0].witness["bound"], 0.0)
    # Zero-bound violation has ratio inf -> sanitized to None for RFC 8259 JSON.
    self.assertIsNone(bug_res.findings[0].witness["ratio"])
    json.dumps(
        findings.Report(target="cpu", results=(bug_res,)).to_dict(),
        allow_nan=False,
    )

  def test_nan_kernel_output_witness_is_strict_json_compliant(self):
    x = np.array([1.0, 2.0], dtype=np.float32)
    res = _run(lambda a: jnp.full_like(a, jnp.nan), (x,), lambda a: a * 1.0)
    self.assertEqual(res.verdict, findings.Verdict.FINDING, res)
    witness = res.findings[0].witness
    self.assertIsNone(witness["kernel_value"])
    self.assertIsNone(witness["abs_error"])
    self.assertIsNone(witness["ratio"])
    json.dumps(
        findings.Report(target="cpu", results=(res,)).to_dict(),
        allow_nan=False,
    )

  def test_remat2_checkpoint_is_evaluated_and_checked(self):
    x = np.array([0.5, 1.0], dtype=np.float32)

    def float_ckpt(a):
      return jax.checkpoint(lambda t: t * 3.0)(a)

    res = _run(float_ckpt, (x,), float_ckpt)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

    def discrete_ckpt(a):
      return jnp.where(jax.checkpoint(lambda t: t * 3.0 > 1.5)(a), a, 0.0)

    res_disc = _run(discrete_ckpt, (x,), discrete_ckpt)
    self.assertEqual(res_disc.verdict, findings.Verdict.UNKNOWN, res_disc)
    self.assertEqual(res_disc.reasons, ("comparison_within_error_bound:gt",))

  def test_complex_inputs_and_intermediates_return_unknown(self):
    x = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float32)
    res_exp = _run(
        lambda a: jnp.abs(jnp.exp(1j * a)),
        (x,),
        lambda a: jnp.abs(jnp.exp(1j * a)),
    )
    self.assertEqual(res_exp.verdict, findings.Verdict.UNKNOWN, res_exp)
    self.assertTrue(
        res_exp.reasons[0].startswith("unsupported_complex:"), res_exp.reasons
    )

    z = np.array([1.0 + 2.0j, -0.5 + 0.25j], dtype=np.complex64)
    res_abs = _run(jax.lax.abs, (z,), jax.lax.abs)
    self.assertEqual(res_abs.verdict, findings.Verdict.UNKNOWN, res_abs)
    self.assertEqual(res_abs.reasons, ("unsupported_complex:abs",))

    res_fft = _run(
        lambda a: jax.lax.abs(jnp.fft.rfft(a)),
        (x,),
        lambda a: jax.lax.abs(jnp.fft.rfft(a)),
    )
    self.assertEqual(res_fft.verdict, findings.Verdict.UNKNOWN, res_fft)
    self.assertTrue(
        res_fft.reasons[0].startswith("unsupported_complex:"), res_fft.reasons
    )

  def test_dot_general_int8_min_does_not_overflow_or_false_finding(self):
    lhs_min = np.full((2, 3), -128, dtype=np.int8)
    rhs_one = np.ones((3, 2), dtype=np.int8)

    def ref(a, b):
      return jax.lax.dot_general(
          a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
      )

    for a_in, b_in in (
        (lhs_min, rhs_one),
        (np.ones((2, 3), dtype=np.int8), np.full((3, 2), -128, dtype=np.int8)),
    ):
      rule = rounding_bound._BoundRule((rounding_bound._Model(None),))  # pylint: disable=protected-access
      _, states = jaxpr_eval.evaluate(
          jax.make_jaxpr(ref)(a_in, b_in),
          [a_in, b_in],
          [rule.zero_state(a_in), rule.zero_state(b_in)],
          rule=rule,
          const_state=rule.zero_state,
      )
      expected = kernel_run.gamma(3, 2.0**-24) * 3 * 128
      np.testing.assert_allclose(states[0][0], expected, rtol=1e-12)
      res = _run(ref, (a_in, b_in), ref)
      self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

  def test_float16_default_and_dot_algorithm_presets_in_kernel_rounding(self):
    f16_x = np.ones((8, 16), dtype=np.float16)
    f16_y = np.ones((16, 8), dtype=np.float16)

    def f16_default(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    _, f16_roundoff, _ = rounding_bound.kernel_rounding(
        jaxpr_util.trace(f16_default, (f16_x, f16_y)), is_tpu_target=True
    )
    self.assertEqual(f16_roundoff, 2.0**-8)

    f32_x = np.ones((8, 16), dtype=np.float32)
    f32_y = np.ones((16, 8), dtype=np.float32)

    def preset_dot(x, y):
      return jnp.dot(x, y, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32)

    _, preset_roundoff, _ = rounding_bound.kernel_rounding(
        jaxpr_util.trace(preset_dot, (f32_x, f32_y)), is_tpu_target=True
    )
    self.assertEqual(preset_roundoff, 2.0**-8)

    scope_res = rounding_bound.run(
        f16_default,
        (f16_x, f16_y),
        _SCOPE,
        reference=f16_default,
        is_tpu_target=True,
        budget_s=120.0,
    )
    self.assertTrue(
        any(
            "dot_general float operands finer than unit roundoff" in a
            for a in scope_res.scope.assumptions
        ),
        scope_res.scope.assumptions,
    )

  def test_cross_model_margin_catches_pole_and_sign_crossing(self):
    # r = (((x + y) - z) - w) + 0.5 ~ 1.499 and e_ref ~ e_ker ~ 3.0, because
    # sub uses the add bound. k = ((x - (z + w)) + y) + 0.5 ~ -0.498 crosses 0.
    # RefBoundsTest checks the effect of `ref_bounds` directly.
    big = np.float32(2**24 + 2)
    x = np.array([big], dtype=np.float32)
    z = np.array([big], dtype=np.float32)
    y = np.array([np.float32(1.0 + 2.0**-9)], dtype=np.float32)
    w = np.array([np.float32(1.0 + 2.0**-10)], dtype=np.float32)

    def s_ref(a, b, c, d, shift):
      return (((a + b) - c) - d) + shift

    def s_ker(a, b, c, d, shift):
      return ((a - (c + d)) + b) + shift

    for op_fn in (jnp.sqrt, jnp.log, jax.lax.rsqrt):
      res = _run(
          lambda a, b, c, d, f=op_fn: f(s_ker(a, b, c, d, np.float32(0.5))),
          (x, y, z, w),
          lambda a, b, c, d, f=op_fn: f(s_ref(a, b, c, d, np.float32(0.5))),
      )
      self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
      self.assertIn("no_finite_bound", res.reasons)

    sign_res = _run(
        lambda a, b, c, d: jnp.sign(s_ker(a, b, c, d, np.float32(0.5))),
        (x, y, z, w),
        lambda a, b, c, d: jnp.sign(s_ref(a, b, c, d, np.float32(0.5))),
    )
    self.assertEqual(sign_res.verdict, findings.Verdict.BOUNDED_PASS, sign_res)

    # sign() of a value with an infinite bound (it may be NaN in the kernel)
    # must stay unbounded, not get the finite bound 2.
    for inner in (jnp.sqrt, jnp.log):
      with self.subTest(inner=inner.__name__):
        res = _run(
            lambda a, b, c, d, f=inner: jnp.sign(
                f(s_ker(a, b, c, d, np.float32(0.5)))
            ),
            (x, y, z, w),
            lambda a, b, c, d, f=inner: jnp.sign(
                f(s_ref(a, b, c, d, np.float32(0.5)))
            ),
        )
        self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
        self.assertIn("no_finite_bound", res.reasons)

    div_res = _run(
        lambda a, b, c, d: 1.0 / s_ker(a, b, c, d, np.float32(1.0)),
        (x, y, z, w),
        lambda a, b, c, d: 1.0 / s_ref(a, b, c, d, np.float32(1.0)),
    )
    self.assertNotEqual(div_res.verdict, findings.Verdict.FINDING, div_res)

    log1p_res = _run(
        lambda a, b, c, d: jnp.log1p(s_ker(a, b, c, d, np.float32(-0.5))),
        (x, y, z, w),
        lambda a, b, c, d: jnp.log1p(s_ref(a, b, c, d, np.float32(-0.5))),
    )
    self.assertEqual(log1p_res.verdict, findings.Verdict.UNKNOWN, log1p_res)

    inv_pow_res = _run(
        lambda a, b, c, d: jax.lax.integer_pow(
            s_ker(a, b, c, d, np.float32(1.0)), -1
        ),
        (x, y, z, w),
        lambda a, b, c, d: jax.lax.integer_pow(
            s_ref(a, b, c, d, np.float32(1.0)), -1
        ),
    )
    self.assertNotEqual(inv_pow_res.verdict, findings.Verdict.FINDING)

  def test_cross_model_mul_and_dot_account_for_reference_cancellation(self):
    big = np.float32(2**24 + 2)
    x = np.array([[big]], dtype=np.float32)
    z = np.array([[big]], dtype=np.float32)
    y = np.array([[np.float32(1.0 + 2.0**-9)]], dtype=np.float32)
    w = np.array([[np.float32(1.0 + 2.0**-10)]], dtype=np.float32)

    def s_ref(a, b, c, d):
      return (((a + b) - c) - d) - np.float32(1.0)

    def s_ker(a, b, c, d):
      return ((a - (c + d)) + b) - np.float32(1.0)

    mul_cube_res = _run(
        lambda a, b, c, d: (s_ker(a, b, c, d) * s_ker(a, b, c, d))
        * s_ker(a, b, c, d),
        (x, y, z, w),
        lambda a, b, c, d: (s_ref(a, b, c, d) * s_ref(a, b, c, d))
        * s_ref(a, b, c, d),
    )
    self.assertEqual(
        mul_cube_res.verdict, findings.Verdict.BOUNDED_PASS, mul_cube_res
    )

    def dot_chain(fn):
      def inner(a, b, c, d):
        s = fn(a, b, c, d)
        t = s @ s
        return t @ t

      return inner

    dot_res = _run(
        dot_chain(s_ker),
        (x, y, z, w),
        dot_chain(s_ref),
    )
    self.assertEqual(dot_res.verdict, findings.Verdict.BOUNDED_PASS, dot_res)

  def test_dot_general_gamma_inf_short_circuits_without_contractions(self):
    a = np.zeros((2, 256), dtype=jnp.bfloat16)
    b = np.zeros((256, 2), dtype=jnp.bfloat16)

    def fn(x, y):
      return jax.lax.dot_general(
          x,
          y,
          (((1,), (0,)), ((), ())),
          preferred_element_type=jnp.bfloat16,
      )

    with mock.patch.object(
        jaxpr_util, "np_dot_general", autospec=True
    ) as dot_mock:
      rule = rounding_bound._BoundRule((rounding_bound._Model(None),))  # pylint: disable=protected-access
      _, states = jaxpr_eval.evaluate(
          jax.make_jaxpr(fn)(a, b),
          [a, b],
          [rule.zero_state(a), rule.zero_state(b)],
          rule=rule,
          const_state=rule.zero_state,
      )
    dot_mock.assert_not_called()
    self.assertTrue(np.all(np.isposinf(states[0][0])))

  def test_ragged_dot_general_in_kernel_rounding(self):
    lhs = jax.ShapeDtypeStruct((8, 16), jnp.float32)
    rhs = jax.ShapeDtypeStruct((2, 16, 8), jnp.float32)
    gs = jax.ShapeDtypeStruct((2,), jnp.int32)

    def narrow_out(a, b, group_sizes):
      out = jax.lax.ragged_dot(
          a,
          b,
          group_sizes,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.bfloat16,
      )
      return out.astype(jnp.float32)

    u_out, _, dtype_out = rounding_bound.kernel_rounding(
        jaxpr_util.trace(narrow_out, (lhs, rhs, gs)), is_tpu_target=False
    )
    self.assertEqual(u_out, 2.0**-8)
    self.assertEqual(dtype_out, "bfloat16")

    def narrow_operands(a, b, group_sizes):
      return jax.lax.ragged_dot(
          a.astype(jnp.bfloat16),
          b.astype(jnp.bfloat16),
          group_sizes,
          preferred_element_type=jnp.float32,
      )

    u_in, dot_u, dtype_in = rounding_bound.kernel_rounding(
        jaxpr_util.trace(narrow_operands, (lhs, rhs, gs)), is_tpu_target=False
    )
    self.assertEqual(u_in, 2.0**-24)
    self.assertEqual(dot_u, 2.0**-8)
    self.assertEqual(dtype_in, "float32")

  def test_stop_gradient_on_python_float_scalar_keeps_zero_state(self):
    def fn(x):
      return jax.lax.reshape(jax.lax.stop_gradient(x), (1,))

    res = _run(fn, (-5.0,), fn)
    self.assertEqual(res.verdict, findings.Verdict.BOUNDED_PASS, res)

    direct = _run(jax.lax.stop_gradient, (-5.0,), jax.lax.stop_gradient)
    self.assertEqual(direct.verdict, findings.Verdict.BOUNDED_PASS, direct)

  def test_discrete_cond_with_nested_float_math_is_unknown(self):
    x = np.array([0.5, 1.0], dtype=np.float32)
    pred = np.array(True)

    def ref_float_cond(p, a):
      flag = jax.lax.cond(
          p, lambda t: jnp.all(t * 3.0 > 1.5), lambda t: jnp.all(t > 0.0), a
      )
      return jnp.where(flag, a, jnp.float32(0.0))

    res = _run(ref_float_cond, (pred, x), ref_float_cond)
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN, res)
    self.assertEqual(res.reasons, ("unsupported_primitive:cond",))

    def ref_int_cond(p, a):
      idx = jax.lax.cond(p, lambda: jnp.int32(1), lambda: jnp.int32(0))
      return jnp.where(idx == 1, a, jnp.float32(0.0))

    int_res = _run(ref_int_cond, (pred, x), ref_int_cond)
    self.assertEqual(int_res.verdict, findings.Verdict.BOUNDED_PASS, int_res)


if __name__ == "__main__":
  absltest.main()
