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
"""Tests for the static formal checks: precision_lint and output_collision."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import api
from xprof.xparity.formal import findings

_M = _N = _K = 256
_BLOCK = 128


def _matmul_body(precision, preferred, acc_dtype, x_ref, y_ref, o_ref, acc_ref):
  @pl.when(pl.program_id(2) == 0)
  def _():
    acc_ref[...] = jnp.zeros_like(acc_ref)

  partial = jnp.dot(
      x_ref[...],
      y_ref[...],
      precision=precision,
      preferred_element_type=preferred,
  )
  acc_ref[...] += partial.astype(acc_dtype)

  @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
  def _():
    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _matmul(
    x,
    y,
    *,
    precision=None,
    preferred=jnp.float32,
    acc_dtype=jnp.float32,
    semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
    out_index_map=lambda i, j, k: (i, j),
):
  grid = (_M // _BLOCK, _N // _BLOCK, _K // _BLOCK)
  return pl.pallas_call(
      functools.partial(_matmul_body, precision, preferred, acc_dtype),
      out_shape=jax.ShapeDtypeStruct((_M, _N), x.dtype),
      grid=grid,
      in_specs=[
          pl.BlockSpec((_BLOCK, _BLOCK), lambda i, j, k: (i, k)),
          pl.BlockSpec((_BLOCK, _BLOCK), lambda i, j, k: (k, j)),
      ],
      out_specs=pl.BlockSpec((_BLOCK, _BLOCK), out_index_map),
      scratch_shapes=[pltpu.VMEM((_BLOCK, _BLOCK), acc_dtype)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=semantics),
  )(x, y)


def _args(dtype):
  return (
      jax.ShapeDtypeStruct((_M, _K), dtype),
      jax.ShapeDtypeStruct((_K, _N), dtype),
  )


def _rules(result):
  return sorted({f.rule for f in result.findings})


def _note_rules(result):
  return sorted({n.rule for n in result.notes})


def _highest_reference(x, y):
  return jnp.dot(x, y, precision=jax.lax.Precision.HIGHEST)


def _default_reference(x, y):
  return jnp.dot(x, y)


def _f32_reference(x, y):
  return jnp.dot(
      x.astype(jnp.float32),
      y.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
  )


def _precision(kernel, dtype, reference, target="tpu7x"):
  return api.check(
      kernel,
      _args(dtype),
      checks=("precision_lint",),
      target=target,
      reference=reference,
  ).result("precision_lint")


class PrecisionLintTest(parameterized.TestCase):

  def test_default_kernel_against_highest_reference_is_a_finding(self):
    result = _precision(_matmul, jnp.float32, _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    self.assertEqual(_rules(result), ["f32_dot_default_precision"])
    finding = result.findings[0]
    self.assertEqual(finding.severity, findings.Severity.ERROR)
    self.assertIn("pallas_call", finding.location)
    self.assertEqual(
        finding.witness["kernel_min_precision_class"], "bf16_1pass"
    )
    self.assertEqual(finding.witness["reference_min_precision_class"], "f32")

  def test_high_kernel_against_highest_reference_is_a_finding(self):
    kernel = functools.partial(_matmul, precision=jax.lax.Precision.HIGH)
    result = _precision(kernel, jnp.float32, _highest_reference)
    self.assertEqual(_rules(result), ["f32_dot_default_precision"])
    self.assertEqual(
        result.findings[0].witness["kernel_precision_class"], "bf16_3pass"
    )

  def test_default_kernel_and_default_reference_is_a_note(self):
    result = _precision(_matmul, jnp.float32, _default_reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.findings)
    self.assertEqual(_note_rules(result), ["f32_dot_default_precision"])
    self.assertEqual(result.notes[0].severity, findings.Severity.WARNING)

  def test_without_reference_hits_are_notes(self):
    result = _precision(_matmul, jnp.float32, None)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.findings)
    self.assertEqual(_note_rules(result), ["f32_dot_default_precision"])
    self.assertIn(
        "no reference: absolute rule reported as notes",
        result.scope.assumptions,
    )

  def test_reference_trace_error_with_hits_is_unknown(self):
    def broken(x, y):
      raise RuntimeError("cannot trace")

    result = _precision(_matmul, jnp.float32, broken)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertStartsWith(result.reasons[0], "reference_trace_error:")

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_highest",
          dtype=jnp.float32,
          precision=jax.lax.Precision.HIGHEST,
      ),
      dict(
          testcase_name="bf16_f32_accumulation",
          dtype=jnp.bfloat16,
          precision=None,
      ),
  )
  def test_clean_kernel_passes(self, dtype, precision):
    kernel = functools.partial(_matmul, precision=precision)
    result = _precision(kernel, dtype, _f32_reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.findings)
    self.assertEmpty(result.notes)

  def test_f32_rule_skips_non_tpu_target(self):
    result = _precision(_matmul, jnp.float32, _highest_reference, "cpu")
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertIn(
        "f32_dot_default_precision_skipped_non_tpu_target", result.reasons
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_accumulator_ref",
          preferred=jnp.float32,
          acc_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name="bf16_partial_product",
          preferred=jnp.bfloat16,
          acc_dtype=jnp.float32,
      ),
  )
  def test_low_precision_accumulation_against_f32_reference(
      self, preferred, acc_dtype
  ):
    kernel = functools.partial(
        _matmul, preferred=preferred, acc_dtype=acc_dtype
    )
    result = _precision(kernel, jnp.bfloat16, _f32_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    self.assertEqual(_rules(result), ["low_precision_accumulation"])
    self.assertEqual(result.findings[0].severity, findings.Severity.ERROR)

  def test_low_precision_accumulation_with_bf16_reference_is_unknown(self):
    # The accumulation type of the one-shot bfloat16 reference dot is not
    # public, so the carried bfloat16 sum of the kernel is a note.
    kernel = functools.partial(_matmul, preferred=jnp.bfloat16)
    result = _precision(kernel, jnp.bfloat16, _default_reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEqual(_note_rules(result), ["low_precision_accumulation"])

  def test_one_shot_bf16_dot_is_not_flagged(self):
    result = _precision(_default_reference, jnp.bfloat16, _f32_reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.notes)

  def test_bf16_loop_carry_accumulation(self):
    def chunked(x, y):
      def step(k, acc):
        xs = jax.lax.dynamic_slice_in_dim(x, k * _BLOCK, _BLOCK, axis=1)
        ys = jax.lax.dynamic_slice_in_dim(y, k * _BLOCK, _BLOCK, axis=0)
        return acc + jnp.dot(xs, ys)

      return jax.lax.fori_loop(
          0, _K // _BLOCK, step, jnp.zeros((_M, _N), jnp.bfloat16)
      )

    result = _precision(chunked, jnp.bfloat16, _f32_reference)
    self.assertEqual(_rules(result), ["low_precision_accumulation"])


class OutputCollisionTest(parameterized.TestCase):

  def test_reduction_axis_marked_parallel_is_a_finding(self):
    kernel = functools.partial(
        _matmul, semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.PARALLEL)
    )
    result = api.check(
        kernel, _args(jnp.bfloat16), checks=("output_collision",)
    ).result("output_collision")
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    witness = result.findings[0].witness
    self.assertEqual(witness["grid"], [2, 2, 2])
    self.assertNotEqual(witness["grid_point_a"][2], witness["grid_point_b"][2])
    self.assertEqual(witness["grid_point_a"][:2], witness["grid_point_b"][:2])
    self.assertEqual(result.findings[0].scope.grid, (2, 2, 2))

  def test_shared_output_block_on_parallel_axis_is_a_finding(self):
    kernel = functools.partial(_matmul, out_index_map=lambda i, j, k: (0, j))
    result = api.check(
        kernel, _args(jnp.bfloat16), checks=("output_collision",)
    ).result("output_collision")
    self.assertEqual(_rules(result), ["parallel_output_block_collision"])

  @parameterized.named_parameters(
      dict(
          testcase_name="arbitrary_reduction",
          semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
      ),
      dict(
          testcase_name="all_arbitrary",
          semantics=(pltpu.ARBITRARY, pltpu.ARBITRARY, pltpu.ARBITRARY),
      ),
  )
  def test_clean_grid_passes(self, semantics):
    kernel = functools.partial(_matmul, semantics=semantics)
    result = api.check(
        kernel, _args(jnp.bfloat16), checks=("output_collision",)
    ).result("output_collision")
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)

  def test_no_pallas_call_is_out_of_scope(self):
    result = api.check(
        jnp.dot, _args(jnp.float32), checks=("output_collision",)
    ).result("output_collision")
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertEqual(result.reasons, ("no_pallas_call",))

  def test_any_memory_space_output_is_out_of_scope(self):
    def body(x_ref, o_ref):
      del x_ref, o_ref

    def kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid=(4,),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(x)

    result = api.check(
        kernel,
        (jax.ShapeDtypeStruct((8, 128), jnp.float32),),
        checks=("output_collision",),
    ).result("output_collision")
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)

  def test_scalar_prefetch_index_map_is_unknown(self):
    def body(idx_ref, x_ref, o_ref):
      del idx_ref
      o_ref[...] = x_ref[...]

    def kernel(idx, x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              grid=(4,),
              in_specs=[pl.BlockSpec((8, 128), lambda i, idx: (idx[i], 0))],
              out_specs=pl.BlockSpec((8, 128), lambda i, idx: (idx[i], 0)),
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(idx, x)

    args = (
        np.arange(4, dtype=np.int32),
        jax.ShapeDtypeStruct((32, 128), jnp.float32),
    )
    result = api.check(kernel, args, checks=("output_collision",)).result(
        "output_collision"
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertTrue(any("scalar_prefetch" in r for r in result.reasons))


class ApiTest(absltest.TestCase):

  def test_unknown_check_raises(self):
    with self.assertRaisesRegex(ValueError, "unknown checks"):
      api.check(jnp.dot, _args(jnp.float32), checks=("no_such_check",))

  def test_trace_error_gives_unknown(self):
    def broken(x, y):
      raise RuntimeError("cannot trace")

    report = api.check(broken, _args(jnp.float32))
    for result in report.results:
      self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
      self.assertStartsWith(result.reasons[0], "trace_error:RuntimeError")
    self.assertFalse(report.has_findings)

  def test_report_json_has_the_schema_fields(self):
    report = api.check(
        _matmul, _args(jnp.float32), reference=_highest_reference
    )
    data = report.to_dict()
    self.assertEqual(data["schema"], "xparity.formal.report/v1")
    self.assertTrue(data["has_findings"])
    self.assertIn("notes", data["results"][0])
    finding = data["results"][0]["findings"][0]
    self.assertContainsSubset(
        {
            "check",
            "rule",
            "severity",
            "verdict",
            "scope",
            "location",
            "witness",
        },
        finding,
    )
    self.assertEqual(finding["scope"]["shapes"], ["f32[256,256]"] * 2)


class FindingsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="finding_wins",
          verdicts=["BOUNDED_PASS", "FINDING", "UNKNOWN"],
          expected="FINDING",
      ),
      dict(
          testcase_name="unknown_over_pass",
          verdicts=["BOUNDED_PASS", "UNKNOWN"],
          expected="UNKNOWN",
      ),
      dict(
          testcase_name="pass_over_out_of_scope",
          verdicts=["OUT_OF_SCOPE", "BOUNDED_PASS"],
          expected="BOUNDED_PASS",
      ),
      dict(testcase_name="empty", verdicts=[], expected="OUT_OF_SCOPE"),
  )
  def test_combine_verdicts(self, verdicts, expected):
    combined = findings.combine_verdicts(
        [findings.Verdict(v) for v in verdicts]
    )
    self.assertEqual(combined, findings.Verdict(expected))

  def test_finding_verdict_needs_findings(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    with self.assertRaisesRegex(ValueError, "no findings"):
      findings.CheckResult(
          check="x", verdict=findings.Verdict.FINDING, scope=scope
      )


if __name__ == "__main__":
  absltest.main()
