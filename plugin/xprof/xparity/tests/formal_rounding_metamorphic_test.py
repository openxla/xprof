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
"""Tests for the rounding_bound and metamorphic formal checks."""

import json
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import kernel_run
from xprof.xparity.formal import metamorphic
from xprof.xparity.formal import rounding_bound

_ROWS = 64
_COLS = 128
_BLOCK = 32
_DIM = 64
_BUDGET_S = 120.0
_SCOPE = findings.Scope(shapes=(), target="tpu7x")


def _row_blocked(body, x, out_cols=_COLS):
  rows, cols = x.shape
  return pl.pallas_call(
      body,
      grid=(rows // _BLOCK,),
      in_specs=[pl.BlockSpec((_BLOCK, cols), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_BLOCK, out_cols), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((rows, out_cols), x.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,)
      ),
  )(x)


def _softmax_body(x_ref, o_ref):
  x = x_ref[...]
  weights = jnp.exp(x - jnp.max(x, axis=-1, keepdims=True))
  o_ref[...] = weights / jnp.sum(weights, axis=-1, keepdims=True)


def _softmax_no_max_body(x_ref, o_ref):
  weights = jnp.exp(x_ref[...])
  o_ref[...] = weights / jnp.sum(weights, axis=-1, keepdims=True)


def softmax_kernel(x):
  return _row_blocked(_softmax_body, x)


def softmax_no_max_kernel(x):
  return _row_blocked(_softmax_no_max_body, x)


def _default_dot_body(x_ref, y_ref, o_ref):
  o_ref[...] = jnp.dot(x_ref[...], y_ref[...])


def default_dot_kernel(x, y):
  out_shape = jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), x.dtype)
  return pl.pallas_call(_default_dot_body, out_shape=out_shape)(x, y)


def highest_dot_reference(x, y):
  return jnp.dot(x, y, precision=jax.lax.Precision.HIGHEST)


def softmax_reference(x):
  return jax.nn.softmax(x, axis=-1)


def _logsumexp_body(x_ref, o_ref):
  x = x_ref[...]
  peak = jnp.max(x, axis=-1, keepdims=True)
  o_ref[...] = peak + jnp.log(
      jnp.sum(jnp.exp(x - peak), axis=-1, keepdims=True)
  )


def logsumexp_kernel(x):
  return _row_blocked(_logsumexp_body, x, out_cols=1)


def logsumexp_reference(x):
  return jax.nn.logsumexp(x, axis=-1, keepdims=True)


def _scores_body(scale, q_ref, k_ref, o_ref):
  o_ref[...] = (
      jax.lax.dot_general(
          q_ref[...],
          k_ref[...],
          (((1,), (1,)), ((), ())),
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      * scale
  )


def _scores(q, k, scale):
  rows, dim = q.shape
  keys = k.shape[0]
  return pl.pallas_call(
      lambda q_ref, k_ref, o_ref: _scores_body(scale, q_ref, k_ref, o_ref),
      grid=(rows // _BLOCK,),
      in_specs=[
          pl.BlockSpec((_BLOCK, dim), lambda i: (i, 0)),
          pl.BlockSpec((keys, dim), lambda i: (0, 0)),
      ],
      out_specs=pl.BlockSpec((_BLOCK, keys), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((rows, keys), jnp.float32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,)
      ),
  )(q, k)


def scores_kernel(q, k):
  return _scores(q, k, 1.0 / math.sqrt(q.shape[-1]))


def wrong_scale_scores_kernel(q, k):
  # Scales by 1/d instead of 1/sqrt(d).
  return _scores(q, k, 1.0 / q.shape[-1])


def scores_reference(q, k):
  return jnp.dot(q, k.T, precision=jax.lax.Precision.HIGHEST) / math.sqrt(
      q.shape[-1]
  )


def _offset_body(x_ref, o_ref):
  # Adds a value that depends on the grid position: not batch-wise, not linear.
  o_ref[...] = x_ref[...] + 1e-3 * pl.program_id(0).astype(jnp.float32)


def offset_kernel(x):
  return _row_blocked(_offset_body, x)


def identity_reference(x):
  return x * 1.0


def sort_reference(x):
  return jnp.sort(x, axis=-1)


def _normal(shape, seed):
  rng = np.random.default_rng(seed)
  return jnp.asarray(rng.standard_normal(shape, dtype=np.float32))


def _positive(shape, seed):
  rng = np.random.default_rng(seed)
  return jnp.asarray(rng.uniform(0.5, 2.0, shape).astype(np.float32))


def _sqrt_of_square(x):
  return jnp.sqrt(x * x)


def _rsqrt_of_square(x):
  return jax.lax.rsqrt(x * x)


def _cube(x):
  return x**3


def _row_cumsum(x):
  return jnp.cumsum(x, axis=-1)


def _bf16_round_trip(x):
  return x.astype(jnp.bfloat16).astype(jnp.float32)


def _bf16_reduce_precision(x):
  return jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)


def _inverse_of_cancelling_sum(x):
  return jnp.sum(x) ** -1


def _threshold_at_one_and_a_half(x):
  return jnp.where(x * 3.0 > 1.5, x, 0.0)


def _split_and_merge_rows(x):
  rows, cols = x.shape
  return (x.reshape(rows, 2, cols // 2) * 2.0).reshape(rows, cols)


def _flatten_and_restore(x):
  return (x.reshape(-1) * 2.0).reshape(x.shape)


def _rules(result):
  return sorted({f.rule for f in result.findings})


class RoundingBoundTest(parameterized.TestCase):

  def _run(self, fn, args, reference, is_tpu_target=False):
    return rounding_bound.run(
        fn,
        args,
        _SCOPE,
        reference=reference,
        is_tpu_target=is_tpu_target,
        budget_s=_BUDGET_S,
    )

  @parameterized.named_parameters(
      ("softmax", softmax_kernel, softmax_reference, 1),
      ("logsumexp", logsumexp_kernel, logsumexp_reference, 1),
      ("scores", scores_kernel, scores_reference, 2),
  )
  def test_correct_kernel_passes(self, fn, reference, arity):
    args = [
        _normal((_ROWS, _COLS if arity == 1 else _DIM), s) for s in range(arity)
    ]
    result = self._run(fn, args, reference)
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertTrue(any("report only" in a for a in result.scope.assumptions))

  def test_wrong_scale_is_a_finding(self):
    args = [_normal((_ROWS, _DIM), 0), _normal((_ROWS, _DIM), 1)]
    result = self._run(wrong_scale_scores_kernel, args, scores_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    finding = result.findings[0]
    self.assertEqual(finding.rule, "exceeds_rounding_bound")
    self.assertEqual(finding.severity, findings.Severity.WARNING)
    self.assertTrue(finding.witness["report_only"])
    self.assertGreater(finding.witness["abs_error"], finding.witness["bound"])
    self.assertLen(finding.witness["index"], 2)

  def test_without_reference_is_out_of_scope(self):
    result = self._run(softmax_kernel, [_normal((_ROWS, _COLS), 0)], None)
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertEqual(result.reasons, ("no_reference",))

  def test_unsupported_reference_op_is_unknown(self):
    result = self._run(
        softmax_kernel, [_normal((_ROWS, _COLS), 0)], sort_reference
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertTrue(result.reasons[0].startswith("unsupported_primitive:"))

  def test_f32_default_dot_on_tpu_uses_bf16_operands(self):
    def default_dot(x, w):
      return jnp.dot(x, w)

    args = [_normal((8, 16), 0), _normal((16, 8), 1)]
    closed = jax.make_jaxpr(default_dot)(*args)
    u, dot_roundoff, dtype = rounding_bound.kernel_rounding(
        closed, is_tpu_target=True
    )
    self.assertEqual(u, 2.0**-24)
    self.assertEqual(dot_roundoff, 2.0**-8)
    self.assertEqual(dtype, "float32")
    _, cpu_roundoff, _ = rounding_bound.kernel_rounding(
        closed, is_tpu_target=False
    )
    self.assertEqual(cpu_roundoff, 0.0)

  @parameterized.named_parameters(
      ("sqrt", jnp.sqrt),
      ("rsqrt", jax.lax.rsqrt),
      ("exp2", jnp.exp2),
      ("expm1", jnp.expm1),
      ("log1p", jnp.log1p),
      ("tanh", jnp.tanh),
      ("logistic", jax.lax.logistic),
      ("erf", jax.lax.erf),
      ("square", jnp.square),
      ("clamp", lambda x: jax.lax.clamp(0.25, x, 1.5)),
      ("neg", jnp.negative),
      ("abs", jnp.abs),
      ("sign", jnp.sign),
      ("integer_pow", _cube),
      ("cumsum", _row_cumsum),
      ("convert_element_type", _bf16_round_trip),
      ("reduce_precision", _bf16_reduce_precision),
  )
  def test_bound_rule_gives_finite_bound(self, fn):
    result = self._run(fn, [_positive((8, 16), 0)], fn)
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertIn("max_error_over_bound=0", result.reasons)
    self.assertFalse(
        any(r.startswith("unbounded_elements") for r in result.reasons),
        result.reasons,
    )

  def test_sign_bound_handles_zero_crossing_boundary(self):
    # 0.5 > 0.4 per model, but combined cross-model margin is 0.4 + 0.4 = 0.8.
    a = np.array([0.5, 1.0, 0.0], dtype=np.float32)
    e = np.array([0.4, 0.4, 0.0], dtype=np.float64)
    closed = jax.make_jaxpr(jnp.sign)(a)
    eqn = closed.jaxpr.eqns[0]
    op_ref = rounding_bound._Op(  # pylint: disable=protected-access
        eqn=eqn,
        operands=[a.astype(np.float64)],
        bounds=[e],
        value=np.sign(a).astype(np.float64),
        u=2.0**-24,
        model=rounding_bound._Model(None),  # pylint: disable=protected-access
    )
    np.testing.assert_array_equal(
        rounding_bound._bound_sign(op_ref),  # pylint: disable=protected-access
        np.array([0.0, 0.0, 0.0]),
    )
    op_ker = rounding_bound._Op(  # pylint: disable=protected-access
        eqn=eqn,
        operands=[a.astype(np.float64)],
        bounds=[e],
        value=np.sign(a).astype(np.float64),
        u=2.0**-24,
        model=rounding_bound._Model(None),  # pylint: disable=protected-access
        ref_bounds=[e],
    )
    np.testing.assert_array_equal(
        rounding_bound._bound_sign(op_ker),  # pylint: disable=protected-access
        np.array([2.0, 0.0, 0.0]),
    )

  def test_negative_power_at_the_pole_is_unbounded(self):
    # Every order of the float32 sum is exact and gives 4. The rounding bound
    # of the sum is about 8, so the bound of 1/sum reaches the pole at 0.
    x = jnp.asarray([2.0**25, -(2.0**25), 4.0], dtype=jnp.float32)
    result = self._run(
        _inverse_of_cancelling_sum, [x], _inverse_of_cancelling_sum
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result.reasons)
    self.assertIn("unbounded_elements:0=1", result.reasons)
    self.assertIn("no_finite_bound", result.reasons)

  def test_comparison_within_error_bound_is_unknown(self):
    # 0.5 * 3 is exactly 1.5, so the comparison is within the bound of mul.
    x = jnp.asarray([0.5, 1.0], dtype=jnp.float32)
    result = self._run(
        _threshold_at_one_and_a_half, [x], _threshold_at_one_and_a_half
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result.reasons)
    self.assertEqual(result.reasons, ("comparison_within_error_bound:gt",))

  def test_gamma(self):
    self.assertEqual(kernel_run.gamma(0, 0.5), 0.0)
    self.assertAlmostEqual(kernel_run.gamma(4, 0.125), 1.0)
    self.assertEqual(kernel_run.gamma(8, 0.125), math.inf)


class MetamorphicTest(parameterized.TestCase):

  def _run(self, fn, args, reference):
    return metamorphic.run(
        fn, args, _SCOPE, reference=reference, budget_s=_BUDGET_S
    )

  def test_correct_softmax_passes_batch_and_shift(self):
    result = self._run(
        softmax_kernel, [_normal((_ROWS, _COLS), 0)], softmax_reference
    )
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    passed = [r for r in result.reasons if ":pass" in r]
    self.assertTrue(any(r.startswith(metamorphic.BATCH) for r in passed))
    self.assertTrue(any(r.startswith(metamorphic.SHIFT_RULE) for r in passed))
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_softmax_without_max_fails_shift(self):
    result = self._run(
        softmax_no_max_kernel, [_normal((_ROWS, _COLS), 0)], softmax_reference
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    self.assertEqual(_rules(result), [metamorphic.SHIFT_RULE])
    witness = result.findings[0].witness
    self.assertFalse(math.isfinite(witness["got"]))
    self.assertEqual(witness["shift"], metamorphic.SHIFT)
    # Report.to_json() must emit strict RFC-8259 JSON for non-finite witnesses.
    text = findings.Report(target="tpu7x", results=(result,)).to_json()

    def reject_constant(token: str):
      raise ValueError(f"non-RFC-8259 token: {token}")

    parsed = json.loads(text, parse_constant=reject_constant)
    self.assertIsNone(parsed["results"][0]["findings"][0]["witness"]["got"])

  def test_logsumexp_shift_moves_output(self):
    result = self._run(
        logsumexp_kernel, [_normal((_ROWS, _COLS), 0)], logsumexp_reference
    )
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertTrue(
        any(
            r.startswith(metamorphic.SHIFT_RULE) and ":pass" in r
            for r in result.reasons
        )
    )

  def test_scores_linear_in_each_input(self):
    args = [_normal((_ROWS, _DIM), 0), _normal((_ROWS, _DIM), 1)]
    for fn in (scores_kernel, wrong_scale_scores_kernel):
      result = self._run(fn, args, scores_reference)
      self.assertEqual(
          result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
      )
      linear = [
          r
          for r in result.reasons
          if r.startswith(metamorphic.LINEARITY) and ":pass" in r
      ]
      self.assertLen(linear, 2)

  def test_position_dependent_kernel_fails_batch_and_linearity(self):
    result = self._run(
        offset_kernel, [_normal((_ROWS, _COLS), 0)], identity_reference
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    self.assertEqual(
        _rules(result), sorted([metamorphic.BATCH, metamorphic.LINEARITY])
    )

  @parameterized.named_parameters(
      ("sqrt_of_square", _sqrt_of_square, 1),
      ("rsqrt_of_square", _rsqrt_of_square, -1),
      ("integer_pow", _cube, 3),
  )
  def test_degree_rule_finds_homogeneous_output(self, fn, degree):
    result = self._run(fn, [_normal((_ROWS, _COLS), 0)], fn)
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertTrue(
        any(
            r.startswith(metamorphic.LINEARITY)
            and ":pass" in r
            and f"output degrees [{degree}] in input 0" in r
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_sqrt_of_odd_degree_is_not_homogeneous(self):
    result = self._run(jnp.sqrt, [_positive((_ROWS, _COLS), 0)], jnp.sqrt)
    self.assertIn(f"{metamorphic.LINEARITY}:out_of_scope", result.reasons)

  def test_reshape_that_keeps_axis_0_keeps_the_batch_axis(self):
    result = self._run(
        _split_and_merge_rows,
        [_normal((_ROWS, _COLS), 0)],
        _split_and_merge_rows,
    )
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertTrue(
        any(
            r.startswith(metamorphic.BATCH) and ":pass" in r
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_reshape_that_merges_axis_0_has_no_batch_axis(self):
    result = self._run(
        _flatten_and_restore,
        [_normal((_ROWS, _COLS), 0)],
        _flatten_and_restore,
    )
    self.assertIn(f"{metamorphic.BATCH}:out_of_scope", result.reasons)

  def test_pallas_kernel_without_reference_is_out_of_scope(self):
    result = self._run(softmax_kernel, [_normal((_ROWS, _COLS), 0)], None)
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertTrue(
        any("undecided:primitive:pallas_call" in r for r in result.reasons)
    )

  def test_plain_jax_kernel_without_reference_decides_from_kernel(self):
    result = self._run(softmax_reference, [_normal((_ROWS, _COLS), 0)], None)
    self.assertEqual(
        result.verdict, findings.Verdict.BOUNDED_PASS, result.reasons
    )
    self.assertIn(
        "applicability decided from the kernel jaxpr",
        result.scope.assumptions,
    )


class ApiTest(absltest.TestCase):

  def test_default_checks_stay_static(self):
    self.assertNotIn(rounding_bound.CHECK, api.DEFAULT_CHECKS)
    self.assertNotIn(metamorphic.CHECK, api.DEFAULT_CHECKS)
    self.assertIn(rounding_bound.CHECK, api.AVAILABLE_CHECKS)
    self.assertIn(metamorphic.CHECK, api.AVAILABLE_CHECKS)

  def test_check_passes_the_reference(self):
    args = [_normal((_ROWS, _DIM), 0), _normal((_ROWS, _DIM), 1)]
    report = api.check(
        wrong_scale_scores_kernel,
        args,
        checks=(rounding_bound.CHECK, metamorphic.CHECK),
        reference=scores_reference,
    )
    self.assertEqual(
        report.result(rounding_bound.CHECK).verdict, findings.Verdict.FINDING
    )
    self.assertEqual(
        report.result(metamorphic.CHECK).verdict,
        findings.Verdict.BOUNDED_PASS,
    )


class ReportOnlyTest(absltest.TestCase):
  """Report-only checks report findings, but only gating checks fail."""

  results: dict[str, findings.CheckResult]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    dot_args = [_normal((_BLOCK, _COLS), 0), _normal((_COLS, _COLS), 1)]
    score_args = [_normal((_ROWS, _DIM), 0), _normal((_ROWS, _DIM), 1)]
    runs = {
        "precision_lint": (
            default_dot_kernel,
            dot_args,
            highest_dot_reference,
        ),
        metamorphic.CHECK: (
            softmax_no_max_kernel,
            [_normal((_ROWS, _COLS), 0)],
            softmax_reference,
        ),
        rounding_bound.CHECK: (
            wrong_scale_scores_kernel,
            score_args,
            scores_reference,
        ),
    }
    cls.results = {
        check: (
            api.check(
                kernel,
                args,
                checks=(check,),
                target="tpu7x",
                reference=reference,
            ).result(check)
        )
        for check, (kernel, args, reference) in runs.items()
    }

  def test_every_check_gives_a_finding(self):
    for check, result in self.results.items():
      with self.subTest(check):
        self.assertEqual(
            result.verdict, findings.Verdict.FINDING, result.reasons
        )

  def test_only_gating_findings_fail_the_report(self):
    lint = self.results["precision_lint"]
    meta = self.results[metamorphic.CHECK]
    bound = self.results[rounding_bound.CHECK]
    report = findings.Report(target="tpu7x", results=(meta, lint, bound))
    self.assertTrue(report.has_findings)
    self.assertTrue(report.has_gating_findings)
    self.assertEqual(report.gating_findings, lint.findings)
    report_only = findings.Report(target="tpu7x", results=(meta, bound))
    self.assertTrue(report_only.has_findings)
    self.assertFalse(report_only.has_gating_findings)
    self.assertEmpty(report_only.gating_findings)

  def test_severity_matches_the_gate(self):
    for check, result in self.results.items():
      report_only = check in findings.REPORT_ONLY_CHECKS
      for finding in result.findings:
        with self.subTest(check=check, rule=finding.rule):
          if report_only:
            self.assertEqual(finding.severity, findings.Severity.WARNING)
            self.assertTrue(finding.message.startswith("Report only."))
            self.assertTrue(finding.witness["report_only"])
          else:
            self.assertEqual(finding.severity, findings.Severity.ERROR)


if __name__ == "__main__":
  absltest.main()
