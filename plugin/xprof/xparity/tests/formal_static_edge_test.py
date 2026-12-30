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
"""Edge case tests for the static formal checks and their API wiring."""

import functools
import time
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import api
from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import output_collision
from xprof.xparity.formal import precision_lint
from xprof.xparity.formal import precision_sources

_ROWS = 8
_COLS = 128
_STEPS = 4


def _f32_args():
  return (
      jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
      jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
  )


def _bf16_args():
  return (
      jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
      jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
  )


def _f32_of_bf16_ref(x, y):
  return jnp.dot(
      x.astype(jnp.float32),
      y.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
  )


def _scan_with_xs_ys(x, y):
  """Accumulates a bfloat16 dot in a scan with a const, xs and ys."""
  xs = jnp.stack([x, x])
  scale = jnp.float32(1.0)

  def body(acc, xi):
    updated = acc + (jnp.dot(xi, y) * scale).astype(jnp.bfloat16)
    return updated, updated[0, 0]

  out, ys = jax.lax.scan(body, jnp.zeros((_COLS, _COLS), jnp.bfloat16), xs)
  return out, ys


def _ragged_f32_args():
  return (
      jax.ShapeDtypeStruct((8, _COLS), jnp.float32),
      jax.ShapeDtypeStruct((2, _COLS, _COLS), jnp.float32),
      jax.ShapeDtypeStruct((2,), jnp.int32),
  )


def _ragged_default(lhs, rhs, group_sizes):
  return jax.lax.ragged_dot(
      lhs, rhs, group_sizes, preferred_element_type=jnp.float32
  )


def _ragged_highest(lhs, rhs, group_sizes):
  return jax.lax.ragged_dot(
      lhs,
      rhs,
      group_sizes,
      precision=jax.lax.Precision.HIGHEST,
      preferred_element_type=jnp.float32,
  )


def _raw_algorithm(lhs_type, rhs_type, passes=1):
  """Returns a `DotAlgorithm` with operand types that JAX may not know."""
  return jax.lax.DotAlgorithm._make(
      (lhs_type, rhs_type, jnp.float32, 1, 1, passes, False)
  )


def _highest_reference(x, y):
  return jnp.dot(x, y, precision=jax.lax.Precision.HIGHEST)


def _precision_result(kernel, args, reference):
  return api.check(
      kernel, args, checks=(precision_lint.CHECK,), reference=reference
  ).result(precision_lint.CHECK)


def _dot_classes(fn, args):
  """Returns `(in_pallas_call, class, default_sides)` for each float dot."""
  closed = jax.make_jaxpr(fn)(*args)
  levels = precision_sources.levels_of(closed)
  dots = precision_lint._collect_float_dots(  # pylint: disable=protected-access
      precision_sources.Sources(levels)
  )
  return [
      (d.site.pallas_call is not None, d.precision_class, d.default_sides)
      for d in dots
  ]


def _pallas_contraction(op, precision, dtype):
  """Returns a kernel and its args with one `op` inside a `pallas_call`."""
  if op == "dot":
    shapes = ((8, 128), (128, 128))
    out_shape = (8, 128)

    def contract(x, y):
      return jax.lax.dot_general(
          x,
          y,
          (((1,), (0,)), ((), ())),
          precision=precision,
          preferred_element_type=jnp.float32,
      )

  else:
    shapes = ((1, 8, 8, 4), (3, 3, 4, 4))
    out_shape = (1, 8, 8, 4)

    def contract(x, y):
      return jax.lax.conv_general_dilated(
          x,
          y,
          (1, 1),
          "SAME",
          dimension_numbers=("NHWC", "HWIO", "NHWC"),
          precision=precision,
          preferred_element_type=jnp.float32,
      )

  def body(x_ref, y_ref, o_ref):
    o_ref[...] = contract(x_ref[...], y_ref[...])

  def kernel(x, y):
    return pl.pallas_call(
        body, out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32)
    )(x, y)

  return kernel, tuple(jax.ShapeDtypeStruct(s, dtype) for s in shapes)


def _parallel_axes_of(eqn, rank):
  semantics = output_collision._semantics_from_params(  # pylint: disable=protected-access
      eqn.params.get("compiler_params")
  )
  return output_collision._parallel_axes(semantics, rank)  # pylint: disable=protected-access


def _collision_result(kernel, args):
  return api.check(kernel, args, checks=("output_collision",)).result(
      "output_collision"
  )


def _copy_to_block_zero_no_semantics(x):
  """Copies each step's block into output block 0 without semantics."""

  def body(x_ref, o_ref):
    o_ref[...] = x_ref[...]

  return pl.pallas_call(
      body,
      out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
      grid=(_STEPS,),
      in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i: (0, 0)),
  )(x)


def _copy_to_block_zero(x):
  """Copies each step's block into output block 0 on a PARALLEL grid axis."""

  def body(x_ref, o_ref):
    o_ref[...] = x_ref[...]

  return pl.pallas_call(
      body,
      out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
      grid=(_STEPS,),
      in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i: (0, 0)),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.PARALLEL,)
      ),
  )(x)


class IsTpuTargetTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="tpu7x", target="tpu7x", expected=True),
      dict(testcase_name="v6e", target="v6e", expected=True),
      dict(testcase_name="padded_upper", target=" TPU ", expected=True),
      dict(testcase_name="cpu", target="cpu", expected=False),
      dict(testcase_name="gpu", target="gpu", expected=False),
  )
  def test_is_tpu_target(self, target, expected):
    self.assertEqual(api.is_tpu_target(target), expected)


class PrecisionLintEdgeTest(parameterized.TestCase):

  def test_reference_is_not_traced_when_the_kernel_fails(self):
    calls = []

    def broken(x, y):
      raise RuntimeError("cannot trace")

    def reference(x, y):
      calls.append(1)
      return _highest_reference(x, y)

    result = _precision_result(broken, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
    self.assertEmpty(calls)

  def test_f32_emulation_preset_counts_as_f32(self):
    def kernel(x, y):
      return jnp.dot(
          x, y, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.findings)

  def test_float8_dot_is_lower_than_an_f32_reference(self):
    def kernel(x, y):
      return jnp.dot(
          x.astype(jnp.float8_e4m3fn),
          y.astype(jnp.float8_e4m3fn),
          preferred_element_type=jnp.float32,
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    self.assertEqual(
        result.findings[0].witness["kernel_min_precision_class"], "bf16_1pass"
    )

  def test_extended_dtype_name_does_not_raise(self):
    closed = jax.make_jaxpr(lambda: jax.random.key(0))()
    name = precision_sources.dtype_name(closed.jaxpr.outvars[0])
    self.assertIn("key", name)

  @parameterized.named_parameters(
      dict(
          testcase_name="f8_x3_preset",
          entry=jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="f8_x4_preset",
          entry=jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="any_f8_preset",
          entry=jax.lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="tf32_preset",
          entry=jax.lax.DotAlgorithmPreset.TF32_TF32_F32,
          expected=precision_lint.BF16_3PASS,
      ),
      dict(
          testcase_name="tf32_x3_preset",
          entry=jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3,
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="float32_string",
          entry="float32",
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="bf16_one_pass",
          entry=jax.lax.DotAlgorithm(jnp.bfloat16, jnp.bfloat16, jnp.float32),
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="float16_one_pass",
          entry=jax.lax.DotAlgorithm(jnp.float16, jnp.float16, jnp.float32),
          expected=precision_lint.BF16_3PASS,
      ),
      dict(
          testcase_name="float64",
          entry=jax.lax.DotAlgorithm(jnp.float64, jnp.float64, jnp.float64),
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="float64_six_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float64, jnp.float64, jnp.float64, 1, 1, 6
          ),
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="float8_one_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float8_e5m2, jnp.float8_e5m2, jnp.float32
          ),
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="float8_e4m3fn_three_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32, 1, 1, 3
          ),
          expected=precision_lint.BF16_1PASS,
      ),
  )
  def test_precision_class_is_known(self, entry, expected):
    self.assertEqual(precision_lint.precision_class(entry), expected)

  @parameterized.named_parameters(
      dict(testcase_name="future_preset", entry="FUTURE_UNKNOWN_PRESET"),
      dict(testcase_name="bf16_x4_preset", entry="BF16_BF16_F32_X4"),
      dict(testcase_name="bf16_x12_preset", entry="BF16_BF16_F32_X12"),
      dict(testcase_name="new_f8_preset", entry="ANY_F8_NEW_PRESET"),
      dict(testcase_name="f8_x6_preset", entry="F8E4M3FN_F8E4M3FN_F32_X6"),
      dict(
          testcase_name="float8_e4m3fn_six_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32, 1, 1, 6
          ),
      ),
      dict(
          testcase_name="float8_e5m2_three_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float8_e5m2, jnp.float8_e5m2, jnp.float32, 1, 1, 3
          ),
      ),
      dict(
          testcase_name="float4_six_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float4_e2m1fn, jnp.float4_e2m1fn, jnp.float32, 1, 1, 6
          ),
      ),
      dict(
          testcase_name="float16_three_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.float16, jnp.float16, jnp.float32, 1, 1, 3
          ),
      ),
      dict(
          testcase_name="bf16_two_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.bfloat16, jnp.bfloat16, jnp.float32, 1, 1, 2
          ),
      ),
      dict(
          testcase_name="bf16_four_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.bfloat16, jnp.bfloat16, jnp.float32, 1, 1, 4
          ),
      ),
      dict(
          testcase_name="bf16_twelve_pass",
          entry=jax.lax.DotAlgorithm(
              jnp.bfloat16, jnp.bfloat16, jnp.float32, 1, 1, 12
          ),
      ),
  )
  def test_precision_class_is_unknown(self, entry):
    self.assertIsNone(precision_lint.precision_class(entry))

  @parameterized.named_parameters(
      dict(
          testcase_name="asymmetric_lhs",
          entry=jax.lax.DotAlgorithm(jnp.float32, jnp.bfloat16, jnp.float32),
          side="lhs",
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="asymmetric_rhs",
          entry=jax.lax.DotAlgorithm(jnp.float32, jnp.bfloat16, jnp.float32),
          side="rhs",
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="none_type_rhs",
          entry=_raw_algorithm(None, jnp.float32),
          side="rhs",
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="unknown_type_rhs",
          entry=_raw_algorithm("custom_f2", "float32"),
          side="rhs",
          expected=precision_lint.F32,
      ),
  )
  def test_precision_class_per_side(self, entry, side, expected):
    self.assertEqual(precision_lint.precision_class(entry, side=side), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="none_type",
          entry=_raw_algorithm(None, jnp.float32),
      ),
      dict(
          testcase_name="unknown_type",
          entry=_raw_algorithm("custom_f2", "float32"),
      ),
  )
  def test_precision_class_lhs_side_is_unknown(self, entry):
    self.assertIsNone(precision_lint.precision_class(entry, side="lhs"))

  @parameterized.named_parameters(
      dict(testcase_name="float64", name="float64", low=False, fits=False),
      dict(testcase_name="float32", name="float32", low=False, fits=False),
      dict(testcase_name="float16", name="float16", low=True, fits=False),
      dict(testcase_name="bfloat16", name="bfloat16", low=True, fits=True),
      dict(
          testcase_name="float8_e4m3fn",
          name="float8_e4m3fn",
          low=True,
          fits=True,
      ),
      dict(
          testcase_name="float6_e3m2fn",
          name="float6_e3m2fn",
          low=True,
          fits=True,
      ),
      dict(
          testcase_name="float4_e2m1fn",
          name="float4_e2m1fn",
          low=True,
          fits=True,
      ),
  )
  def test_low_float_and_bf16_fit_by_dtype_name(self, name, low, fits):
    self.assertEqual(precision_lint._is_low_float(name), low)  # pylint: disable=protected-access
    self.assertEqual(precision_sources._fits_in_bf16(name), fits)  # pylint: disable=protected-access

  def test_default_conv_reference_matches_default_dot_kernel(self):
    # A convolution at DEFAULT precision runs one bfloat16 pass on a TPU,
    # like a dot, so a DEFAULT dot kernel is not lower than it.
    args = (
        jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32),
        jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32),
    )

    def conv_reference(x, w):
      return jax.lax.conv_general_dilated(
          x, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
      )

    def dot_kernel(x, w):
      return jnp.dot(x, w[1, 1])

    result = _precision_result(dot_kernel, args, conv_reference)
    self.assertNotEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertEmpty(result.findings)
    self.assertIn("reference_min_dot_precision=bf16_1pass", result.reasons)

  def test_default_conv_kernel_is_lower_than_highest_reference(self):
    args = (
        jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32),
        jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32),
    )

    def conv(x, w, precision=None):
      return jax.lax.conv_general_dilated(
          x,
          w,
          (1, 1),
          "SAME",
          dimension_numbers=("NHWC", "HWIO", "NHWC"),
          precision=precision,
      )

    result = _precision_result(
        conv, args, lambda x, w: conv(x, w, jax.lax.Precision.HIGHEST)
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertIn("conv_general_dilated", result.findings[0].message)

  def test_bf16_conv_reference_makes_bf16_accumulation_unknown(self):
    # The reference convolution returns bfloat16, and its accumulation type is
    # not public. A kernel that sums the taps in a bfloat16 carry is then a
    # note, and the verdict is UNKNOWN.
    args = (
        jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.bfloat16),
        jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.bfloat16),
    )

    def conv_reference(x, w):
      return jax.lax.conv_general_dilated(
          x, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
      )

    def tap_sum_kernel(x, w):
      def step(k, acc):
        return acc + jnp.dot(x, w[k // 3, k % 3])

      return jax.lax.fori_loop(0, 9, step, jnp.zeros(x.shape, jnp.bfloat16))

    result = _precision_result(tap_sum_kernel, args, conv_reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    notes = [n for n in result.notes if n.rule == "low_precision_accumulation"]
    self.assertNotEmpty(notes, result)
    self.assertEqual(
        notes[0].witness["reference_low_precision_reduction_outputs"],
        ["bfloat16"],
    )

  def test_tpu_lowering_keeps_a_preset_only_for_dot_general(self):
    # On a TPU, `conv_general_dilated` and `ragged_dot_general` lower a
    # `DotAlgorithmPreset` to DEFAULT precision with no algorithm attribute.
    # `dot_general` keeps the algorithm. The attribute prints as
    # `algorithm = <...>`.
    preset = jax.lax.DotAlgorithmPreset.F32_F32_F32
    x = jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32)
    w = jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32)

    def conv(x, w):
      return jax.lax.conv_general_dilated(
          x,
          w,
          (1, 1),
          "SAME",
          dimension_numbers=("NHWC", "HWIO", "NHWC"),
          precision=preset,
      )

    def dot(x, w):
      return jnp.dot(x, w[1, 1], precision=preset)

    def ragged(lhs, rhs, group_sizes):
      return jax.lax.ragged_dot(lhs, rhs, group_sizes, precision=preset)

    def lowered(fn, *args):
      return export.export(jax.jit(fn), platforms=("tpu",))(*args).mlir_module()

    self.assertIn("algorithm = <", lowered(dot, x, w))
    for text in (lowered(conv, x, w), lowered(ragged, *_ragged_f32_args())):
      self.assertNotIn("algorithm = <", text)
      self.assertNotIn("HIGHEST", text)

  def test_conv_dot_algorithm_kernel_is_lower_than_highest_reference(self):
    args = (
        jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32),
        jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32),
    )

    def conv(x, w, precision):
      return jax.lax.conv_general_dilated(
          x,
          w,
          (1, 1),
          "SAME",
          dimension_numbers=("NHWC", "HWIO", "NHWC"),
          precision=precision,
      )

    result = _precision_result(
        lambda x, w: conv(x, w, jax.lax.DotAlgorithmPreset.F32_F32_F32),
        args,
        lambda x, w: conv(x, w, jax.lax.Precision.HIGHEST),
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    witness = result.findings[0].witness
    self.assertEqual(witness["kernel_precision_class"], "bf16_1pass")
    self.assertEqual(witness["default_precision_operands"], ["lhs", "rhs"])

  def test_conv_dot_algorithm_reference_matches_default_dot_kernel(self):
    args = (
        jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32),
        jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32),
    )

    def conv_reference(x, w):
      return jax.lax.conv_general_dilated(
          x,
          w,
          (1, 1),
          "SAME",
          dimension_numbers=("NHWC", "HWIO", "NHWC"),
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      )

    def dot_kernel(x, w):
      return jnp.dot(x, w[1, 1])

    result = _precision_result(dot_kernel, args, conv_reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn("reference_min_dot_precision=bf16_1pass", result.reasons)

  @parameterized.named_parameters(
      dict(
          testcase_name="dot_keeps_the_algorithm",
          primitive="dot_general",
          entry=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          expected="keep",
      ),
      dict(
          testcase_name="dot_default_preset_is_default",
          primitive="dot_general",
          entry=jax.lax.DotAlgorithmPreset.DEFAULT,
          expected="default",
      ),
      dict(
          testcase_name="conv_uses_default",
          primitive="conv_general_dilated",
          entry=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
          expected="default",
      ),
      dict(
          testcase_name="ragged_dot_is_unsupported",
          primitive="ragged_dot_general",
          entry=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          expected="unsupported",
      ),
      dict(
          testcase_name="ragged_dot_default_preset_is_default",
          primitive="ragged_dot_general",
          entry=jax.lax.DotAlgorithmPreset.DEFAULT,
          expected="default",
      ),
      dict(
          testcase_name="ragged_dot_float64_cast_keeps_the_algorithm",
          primitive="ragged_dot_general",
          entry=jax.lax.DotAlgorithmPreset.F64_F64_F64,
          expected="keep",
      ),
      dict(
          testcase_name="conv_keeps_a_precision_value",
          primitive="conv_general_dilated",
          entry=jax.lax.Precision.HIGHEST,
          expected="keep",
      ),
  )
  def test_lowered_entry(self, primitive, entry, expected):
    lowered = precision_lint._lowered_entry(primitive, entry, "lhs")  # pylint: disable=protected-access
    if expected == "keep":
      self.assertIs(lowered, entry)
    elif expected == "default":
      self.assertIsNone(lowered)
    else:
      self.assertIs(lowered, precision_lint._UNSUPPORTED_ENTRY)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      dict(
          testcase_name="ragged_dot_has_no_mosaic_rule",
          primitive="ragged_dot_general",
          precision=None,
          dtypes=("float32", "float32"),
          expected=False,
      ),
      dict(
          testcase_name="x3_preset_on_bfloat16",
          primitive="dot_general",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          dtypes=("bfloat16", "float32"),
          expected=True,
      ),
      dict(
          testcase_name="x3_preset_on_float8",
          primitive="dot_general",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          dtypes=("float8_e4m3fn", "float32"),
          expected=False,
      ),
      dict(
          testcase_name="conv_default",
          primitive="conv_general_dilated",
          precision=jax.lax.Precision.DEFAULT,
          dtypes=("float32", "float32"),
          expected=True,
      ),
  )
  def test_mosaic_accepts(self, primitive, precision, dtypes, expected):
    lhs_dtype, rhs_dtype = dtypes
    self.assertEqual(
        precision_lint._mosaic_accepts(  # pylint: disable=protected-access
            primitive, precision, precision, lhs_dtype, rhs_dtype, "float32"
        ),
        expected,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="dot_f32_f32_f32_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="dot_bf16_bf16_f32_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="dot_default_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.DEFAULT,
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="dot_raw_algorithm",
          op="dot",
          precision=jax.lax.DotAlgorithm(jnp.float32, jnp.float32, jnp.float32),
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="dot_mismatched_per_operand",
          op="dot",
          precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT),
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="dot_x3_preset_on_float16",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          dtype=jnp.float16,
          expected=None,
      ),
      dict(
          testcase_name="dot_highest_on_float16_drops_the_attribute",
          op="dot",
          precision=jax.lax.Precision.HIGHEST,
          dtype=jnp.float16,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="dot_x6_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
          dtype=jnp.float32,
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="dot_x9_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
          dtype=jnp.float32,
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="dot_high",
          op="dot",
          precision=jax.lax.Precision.HIGH,
          dtype=jnp.float32,
          expected=precision_lint.BF16_3PASS,
      ),
      dict(
          testcase_name="dot_highest",
          op="dot",
          precision=jax.lax.Precision.HIGHEST,
          dtype=jnp.float32,
          expected=precision_lint.F32,
      ),
      dict(
          testcase_name="conv_high",
          op="conv",
          precision=jax.lax.Precision.HIGH,
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="conv_mismatched_per_operand",
          op="conv",
          precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT),
          dtype=jnp.float32,
          expected=None,
      ),
      dict(
          testcase_name="conv_highest",
          op="conv",
          precision=jax.lax.Precision.HIGHEST,
          dtype=jnp.float32,
          expected=precision_lint.F32,
      ),
  )
  def test_pallas_call_class_follows_mosaic(
      self, op, precision, dtype, expected
  ):
    kernel, args = _pallas_contraction(op, precision, dtype)
    classes = _dot_classes(kernel, args)
    self.assertLen(classes, 1)
    in_pallas_call, precision_class, _ = classes[0]
    self.assertTrue(in_pallas_call)
    self.assertEqual(precision_class, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_bf16_f32_preset",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="f16_f16_f32_preset",
          precision=jax.lax.DotAlgorithmPreset.F16_F16_F32,
          expected=None,
      ),
      dict(
          testcase_name="x3_preset",
          precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          expected=precision_lint.BF16_3PASS,
      ),
      dict(
          testcase_name="raw_bf16_algorithm",
          precision=jax.lax.DotAlgorithm(
              jnp.bfloat16, jnp.bfloat16, jnp.float32
          ),
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="any_f8_preset_keeps_float64",
          precision=jax.lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32,
          expected=None,
      ),
      dict(
          testcase_name="f64_preset",
          precision=jax.lax.DotAlgorithmPreset.F64_F64_F64,
          expected=None,
      ),
      dict(
          testcase_name="default_preset",
          precision=jax.lax.DotAlgorithmPreset.DEFAULT,
          expected=None,
      ),
      dict(
          testcase_name="default_precision",
          precision=None,
          expected=None,
      ),
      dict(
          testcase_name="highest_precision",
          precision=jax.lax.Precision.HIGHEST,
          expected=None,
      ),
  )
  def test_float64_dot_class_follows_the_algorithm_cast(
      self, precision, expected
  ):
    # `get_algorithm_compute_types` casts float64 operands to the algorithm
    # type. A `Precision` value, the DEFAULT preset or the float64 preset keeps
    # them as float64, and the class of a float64 dot on a TPU is not public.
    def kernel(x, y):
      return jnp.dot(x, y, precision=precision)

    with jax.enable_x64(True):
      args = (
          jax.ShapeDtypeStruct((8, _COLS), jnp.float64),
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float64),
      )
      classes = _dot_classes(kernel, args)
    self.assertEqual(classes, [(False, expected, ())])

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_preset_is_unknown",
          precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          expected=None,
      ),
      dict(
          testcase_name="f64_preset_keeps_float64",
          precision=jax.lax.DotAlgorithmPreset.F64_F64_F64,
          expected=None,
      ),
  )
  def test_float64_ragged_dot_class(self, precision, expected):
    def kernel(lhs, rhs, group_sizes):
      return jax.lax.ragged_dot(lhs, rhs, group_sizes, precision=precision)

    with jax.enable_x64(True):
      args = (
          jax.ShapeDtypeStruct((8, _COLS), jnp.float64),
          jax.ShapeDtypeStruct((2, _COLS, _COLS), jnp.float64),
          jax.ShapeDtypeStruct((2,), jnp.int32),
      )
      classes = _dot_classes(kernel, args)
    self.assertEqual(classes, [(False, expected, ())])

  @parameterized.named_parameters(
      dict(
          testcase_name="default_kernel_vs_highest_mixed_reference",
          kernel=("bfloat16", None),
          reference=("bfloat16", jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="high_kernel_vs_highest_mixed_reference",
          kernel=("float32", jax.lax.Precision.HIGH),
          reference=("bfloat16", jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="mixed_highest_kernel_vs_f32_highest_reference",
          kernel=("bfloat16", jax.lax.Precision.HIGHEST),
          reference=("float32", jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="f32_highest_kernel_vs_mixed_highest_reference",
          kernel=("float32", jax.lax.Precision.HIGHEST),
          reference=("bfloat16", jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="mixed_default_kernel_vs_f32_default_reference",
          kernel=("bfloat16", None),
          reference=("float32", None),
          expected=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="mixed_highest_kernel_vs_bf16_reference",
          kernel=("bfloat16", jax.lax.Precision.HIGHEST),
          reference=("bfloat16-both", None),
          expected=findings.Verdict.BOUNDED_PASS,
      ),
  )
  def test_mixed_bf16_f32_dot_keeps_the_f32_operand_class(
      self, kernel, reference, expected
  ):
    # The lhs is `kind` data: bfloat16 upcast to float32, or float32. The rhs
    # is float32, or bfloat16 for `bfloat16-both`. A bfloat16 operand loses no
    # bits at any precision, so the float32 operand sets the rounding.
    def make(kind, precision):
      def fn(x, y):
        lhs = x.astype(jnp.bfloat16) if kind.startswith("bfloat16") else x
        rhs = y.astype(jnp.bfloat16) if kind == "bfloat16-both" else y
        return jnp.dot(
            lhs, rhs, precision=precision, preferred_element_type=jnp.float32
        )

      return fn

    result = _precision_result(make(*kernel), _f32_args(), make(*reference))
    self.assertEqual(result.verdict, expected, result)

  @parameterized.named_parameters(
      dict(
          testcase_name="dot_f32_preset",
          op="dot",
          precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
          expected=(precision_lint.BF16_1PASS, precision_lint.F32),
      ),
      dict(
          testcase_name="ragged_dot_highest",
          op="ragged",
          precision=jax.lax.Precision.HIGHEST,
          expected=(precision_lint.BF16_1PASS, precision_lint.F32),
      ),
      dict(
          testcase_name="pallas_dot_highest",
          op="pallas",
          precision=jax.lax.Precision.HIGHEST,
          expected=(precision_lint.BF16_1PASS, precision_lint.F32),
      ),
      dict(
          testcase_name="conv_mismatched_tuple",
          op="conv",
          precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT),
          expected=(None, None),
      ),
      dict(
          testcase_name="ragged_dot_mismatched_tuple",
          op="ragged_f32",
          precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT),
          expected=(None, None),
      ),
  )
  def test_dot_classes_per_path(self, op, precision, expected):
    # Mixed cases: the lhs is a bfloat16 input and the rhs is float32.
    if op == "dot":
      args = (
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
      )

      def fn(x, y):
        return jnp.dot(x, y, precision=precision)

    elif op.startswith("ragged"):
      args = _ragged_f32_args()
      if op == "ragged":
        args = (
            jax.ShapeDtypeStruct((8, _COLS), jnp.bfloat16),
            *args[1:],
        )

      def fn(lhs, rhs, group_sizes):
        return jax.lax.ragged_dot(
            lhs.astype(jnp.float32), rhs, group_sizes, precision=precision
        )

    elif op == "pallas":
      args = (
          jax.ShapeDtypeStruct((8, _COLS), jnp.bfloat16),
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
      )

      def body(x_ref, y_ref, o_ref):
        o_ref[...] = jnp.dot(
            x_ref[...].astype(jnp.float32), y_ref[...], precision=precision
        )

      def fn(x, y):
        return pl.pallas_call(
            body, out_shape=jax.ShapeDtypeStruct((8, _COLS), jnp.float32)
        )(x, y)

    else:
      args = (
          jax.ShapeDtypeStruct((1, 8, 8, 4), jnp.float32),
          jax.ShapeDtypeStruct((3, 3, 4, 4), jnp.float32),
      )

      def fn(x, w):
        return jax.lax.conv_general_dilated(
            x,
            w,
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            precision=precision,
        )

    closed = jax.make_jaxpr(fn)(*args)
    levels = precision_sources.levels_of(closed)
    dots = precision_lint._collect_float_dots(  # pylint: disable=protected-access
        precision_sources.Sources(levels)
    )
    self.assertLen(dots, 1)
    self.assertEqual((dots[0].precision_class, dots[0].f32_class), expected)

  def test_mismatched_precision_tuple_in_reference_is_unknown(self):
    # The open-source XLA TPU path does not show how a TPU combines different
    # operand precisions, so the reference class is unknown.
    def reference(x, y):
      return jnp.dot(
          x,
          y,
          precision=(jax.lax.Precision.HIGHEST, jax.lax.Precision.DEFAULT),
      )

    result = _precision_result(jnp.dot, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  @parameterized.named_parameters(
      dict(testcase_name="float16_output", dtype=jnp.float16),
      dict(testcase_name="float64_output", dtype=jnp.float64),
  )
  def test_pallas_dot_with_unsupported_accumulator_is_unknown(self, dtype):
    # Mosaic raises for a dot whose accumulator is not float32, float8 or an
    # integer type.
    def body(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.dot(x_ref[...], y_ref[...], preferred_element_type=dtype)

    def kernel(x, y):
      return pl.pallas_call(
          body, out_shape=jax.ShapeDtypeStruct((8, 128), dtype)
      )(x, y)

    with jax.enable_x64(True):
      args = (
          jax.ShapeDtypeStruct((8, 128), dtype),
          jax.ShapeDtypeStruct((128, 128), dtype),
      )
      classes = _dot_classes(kernel, args)
    self.assertEqual(classes, [(True, None, ())])

  def test_ragged_dot_algorithm_kernel_is_unknown_against_highest(self):
    def ragged(lhs, rhs, group_sizes, precision):
      return jax.lax.ragged_dot(
          lhs,
          rhs,
          group_sizes,
          precision=precision,
          preferred_element_type=jnp.float32,
      )

    result = _precision_result(
        functools.partial(
            ragged, precision=jax.lax.DotAlgorithmPreset.F32_F32_F32
        ),
        _ragged_f32_args(),
        functools.partial(ragged, precision=jax.lax.Precision.HIGHEST),
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEmpty(result.findings)

  @parameterized.named_parameters(
      dict(testcase_name="two_components_three_pass", counts=(2, 2, 3)),
      dict(testcase_name="three_components_six_pass", counts=(3, 3, 6)),
      dict(testcase_name="three_components_nine_pass", counts=(3, 3, 9)),
      dict(testcase_name="asymmetric_three_pass", counts=(3, 1, 3)),
  )
  def test_dot_algorithm_with_several_components_is_unknown(self, counts):
    # StableHLO knows no dot algorithm with a component count other than 1.
    entry = jax.lax.DotAlgorithm(
        jnp.bfloat16, jnp.bfloat16, jnp.float32, *counts
    )
    self.assertIsNone(precision_lint.precision_class(entry, side="lhs"))
    self.assertIsNone(precision_lint.precision_class(entry, side="rhs"))

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_three_pass",
          ptype=jnp.bfloat16,
          passes=3,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="bf16_six_pass",
          ptype=jnp.bfloat16,
          passes=6,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="bf16_nine_pass",
          ptype=jnp.bfloat16,
          passes=9,
          expected=precision_lint.BF16_1PASS,
      ),
      dict(
          testcase_name="tf32_one_pass",
          ptype="tf32",
          passes=1,
          expected=precision_lint.BF16_3PASS,
      ),
      dict(
          testcase_name="tf32_three_pass",
          ptype="tf32",
          passes=3,
          expected=precision_lint.BF16_3PASS,
      ),
  )
  def test_raw_dot_algorithm_class_is_the_class_of_its_cast_type(
      self, ptype, passes, expected
  ):
    # The lowering casts both operands to `ptype`, so more passes do not add
    # operand bits.
    entry = _raw_algorithm(ptype, ptype, passes)
    for side in ("lhs", "rhs"):
      self.assertEqual(
          precision_lint.precision_class(entry, side=side), expected
      )

  def test_raw_dot_algorithm_lowering_casts_operands_to_bf16(self):
    # This is why a raw bfloat16 `DotAlgorithm` keeps only bfloat16 operand
    # bits, whatever its pass count.
    algorithm = jax.lax.DotAlgorithm(
        jnp.bfloat16, jnp.bfloat16, jnp.float32, 1, 1, 6
    )

    def kernel(x, y):
      return jax.lax.dot(
          x, y, precision=algorithm, preferred_element_type=jnp.float32
      )

    exported = export.export(jax.jit(kernel), platforms=("tpu",))(*_f32_args())
    self.assertRegex(
        exported.mlir_module(),
        rf"stablehlo\.convert %arg0 : \(tensor<{_COLS}x{_COLS}xf32>\) ->"
        rf" tensor<{_COLS}x{_COLS}xbf16>",
    )

  def test_f8_x4_preset_flagged_against_highest_reference(self):
    def kernel(x, y):
      return jnp.dot(
          x, y, precision=jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_float16_upcast_default_flagged_against_highest(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
    )

    def kernel(x, y):
      return jnp.dot(x.astype(jnp.float32), y.astype(jnp.float32))

    def reference(x, y):
      return jnp.dot(
          x.astype(jnp.float32),
          y.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_direct_float16_default_dot_against_highest_is_unknown(self):
    # The Precision docstring says precision affects float32 only, so the
    # class of a float16 dot at DEFAULT lies between one bfloat16 pass and
    # the float16 cap.
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
    )

    def kernel(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    def reference(x, y):
      return jnp.dot(
          x,
          y,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEqual(
        result.notes[0].witness["default_precision_operands"], ["lhs", "rhs"]
    )

  def test_float8_upcast_matches_float8_kernel(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float8_e4m3fn),
    )

    def kernel(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    def reference(x, y):
      return jnp.dot(
          x.astype(jnp.float32),
          y.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)

  def test_float32_quantized_to_float8_upcast_flagged_against_highest(self):
    def kernel(x, y):
      return jnp.dot(
          x.astype(jnp.float8_e4m3fn).astype(jnp.float32),
          y.astype(jnp.float8_e4m3fn).astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_reference_trace_error_with_high_or_float8_is_unknown(self):
    def broken(x, y):
      del x, y
      raise RuntimeError("ref failed")

    def high_kernel(x, y):
      return jnp.dot(x, y, precision=jax.lax.Precision.HIGH)

    def fp8_kernel(x, y):
      return jnp.dot(
          x.astype(jnp.float8_e4m3fn),
          y.astype(jnp.float8_e4m3fn),
          preferred_element_type=jnp.float32,
      )

    for kernel in (high_kernel, fp8_kernel):
      with self.subTest(kernel=kernel.__name__):
        result = _precision_result(kernel, _f32_args(), broken)
        self.assertEqual(result.verdict, findings.Verdict.UNKNOWN)
        self.assertNotIn(
            "no reference: absolute rule reported as notes",
            result.scope.assumptions,
        )

  def test_ragged_dot_bf16_reference_matches_bf16_dot_kernel(self):
    args = (
        jax.ShapeDtypeStruct((8, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, _COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    )

    def reference(lhs, rhs, group_sizes):
      return jax.lax.ragged_dot(
          lhs, rhs, group_sizes, preferred_element_type=jnp.float32
      )

    def kernel(lhs, rhs, group_sizes):
      del group_sizes
      return jnp.dot(lhs, rhs[0], preferred_element_type=jnp.float32)

    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertEmpty(result.findings)

  def test_default_dot_against_highest_ragged_dot_is_finding(self):
    args = (
        jax.ShapeDtypeStruct((8, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((2, _COLS, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    )

    def reference(lhs, rhs, group_sizes):
      return jax.lax.ragged_dot(
          lhs,
          rhs,
          group_sizes,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    def kernel(lhs, rhs, group_sizes):
      del group_sizes
      return jnp.dot(lhs, rhs[0], preferred_element_type=jnp.float32)

    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_float32_quantized_to_float16_highest_flagged_against_highest(self):
    def direct_f16(x, y):
      return jnp.dot(
          x.astype(jnp.float16),
          y.astype(jnp.float16),
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    def upcast_f16(x, y):
      return jnp.dot(
          x.astype(jnp.float16).astype(jnp.float32),
          y.astype(jnp.float16).astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    for kernel in (direct_f16, upcast_f16):
      with self.subTest(kernel=kernel.__name__):
        result = _precision_result(kernel, _f32_args(), _highest_reference)
        self.assertEqual(result.verdict, findings.Verdict.FINDING)
        self.assertEqual(
            result.findings[0].witness["kernel_precision_class"], "bf16_3pass"
        )
        err_result = precision_lint.run(
            jaxpr_util.trace(kernel, _f32_args()),
            findings.Scope(shapes=(), target="tpu7x"),
            is_tpu_target=True,
            reference_error="reference_trace_error:RuntimeError:boom",
        )
        self.assertEqual(err_result.verdict, findings.Verdict.UNKNOWN)

  def test_float16_dot_algorithm_matches_float16_highest_reference(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
    )

    def ref_direct(x, y):
      return jnp.dot(
          x,
          y,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    def ref_upcast(x, y):
      return jnp.dot(
          x.astype(jnp.float32),
          y.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    def kernel_preset(x, y):
      return jnp.dot(
          x,
          y,
          precision=jax.lax.DotAlgorithmPreset.F16_F16_F32,
          preferred_element_type=jnp.float32,
      )

    for ref in (ref_direct, ref_upcast):
      with self.subTest(reference=ref.__name__):
        result = _precision_result(kernel_preset, args, ref)
        self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
        self.assertEmpty(result.findings)

  def test_bf16_to_float16_to_float32_chain_stays_bf16_1pass(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )

    def kernel(x, y):
      return jnp.dot(
          x.astype(jnp.float16).astype(jnp.float32),
          y.astype(jnp.float16).astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    def bf16_ref(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, args, bf16_ref)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertIn("kernel_min_dot_precision=bf16_1pass", result.reasons)

  def test_asymmetric_dot_precision_checked_end_to_end(self):
    def tuple_kernel(x, y):
      return jnp.dot(
          x,
          y,
          precision=(
              jax.lax.Precision.HIGHEST,
              jax.lax.Precision.DEFAULT,
          ),
      )

    # How a TPU combines different operand precisions is not open source, so
    # the kernel class is unknown against a HIGHEST reference.
    result = _precision_result(tuple_kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertIn(
        "unknown_kernel_dot_precision=lhs:HIGHEST,rhs:DEFAULT", result.reasons
    )

    def algo_kernel(x, y):
      return jnp.dot(
          x,
          y,
          precision=jax.lax.DotAlgorithm(
              jnp.float32, jnp.bfloat16, jnp.float32
          ),
      )

    result_algo = _precision_result(
        algo_kernel, _f32_args(), _highest_reference
    )
    self.assertEqual(result_algo.verdict, findings.Verdict.FINDING)
    self.assertEqual(
        result_algo.findings[0].witness["kernel_precision_class"], "bf16_1pass"
    )

  def test_unrecognized_precision_preset_yields_unknown_when_compared(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    base_jaxpr = jaxpr_util.trace(
        lambda x, y: jnp.dot(x, y, precision=jax.lax.Precision.HIGHEST),
        _f32_args(),
    )
    orig_eqn = base_jaxpr.jaxpr.eqns[0]
    unknown_eqn = types.SimpleNamespace(
        primitive=orig_eqn.primitive,
        invars=orig_eqn.invars,
        outvars=orig_eqn.outvars,
        params={**orig_eqn.params, "precision": "FUTURE_UNKNOWN_PRESET"},
        source_info=orig_eqn.source_info,
    )
    unknown_jaxpr = types.SimpleNamespace(
        eqns=[unknown_eqn],
        invars=base_jaxpr.jaxpr.invars,
        outvars=base_jaxpr.jaxpr.outvars,
    )
    default_jaxpr = jaxpr_util.trace(jnp.dot, _f32_args())

    # Unknown reference preset against a DEFAULT kernel must be UNKNOWN, not a
    # false-positive FINDING.
    res_ref_unknown = precision_lint.run(
        default_jaxpr, scope, is_tpu_target=True, reference_jaxpr=unknown_jaxpr
    )
    self.assertEqual(res_ref_unknown.verdict, findings.Verdict.UNKNOWN)
    self.assertEmpty(res_ref_unknown.findings)
    self.assertIn("unrecognized", res_ref_unknown.notes[0].message)

    # Known HIGHEST (f32) kernel is at the top of the lattice, so it passes.
    res_f32_vs_unknown = precision_lint.run(
        base_jaxpr, scope, is_tpu_target=True, reference_jaxpr=unknown_jaxpr
    )
    self.assertEqual(res_f32_vs_unknown.verdict, findings.Verdict.BOUNDED_PASS)

    # Unknown kernel preset against a HIGHEST reference cannot be proven safe.
    res_kern_unknown = precision_lint.run(
        unknown_jaxpr, scope, is_tpu_target=True, reference_jaxpr=base_jaxpr
    )
    self.assertEqual(res_kern_unknown.verdict, findings.Verdict.UNKNOWN)

    # An unknown kernel preset may lose more bits than one bfloat16 pass, as
    # the float8 slice presets can, so a DEFAULT reference does not prove it
    # safe.
    res_kern_unknown_low_ref = precision_lint.run(
        unknown_jaxpr, scope, is_tpu_target=True, reference_jaxpr=default_jaxpr
    )
    self.assertEqual(res_kern_unknown_low_ref.verdict, findings.Verdict.UNKNOWN)

  def test_fp8_low_precision_accumulation_and_reference_output(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float8_e4m3fn),
    )

    def f32_out_ref(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    def f8_out_ref(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float8_e4m3fn)

    def loop_f8_dot(x, y):
      def step(k, acc):
        del k
        partial = jnp.dot(x, y, preferred_element_type=jnp.float8_e4m3fn)
        return acc + partial.astype(jnp.float32)

      return jax.lax.fori_loop(
          0, 2, step, jnp.zeros((_COLS, _COLS), jnp.float32)
      )

    res_finding = _precision_result(loop_f8_dot, args, f32_out_ref)
    self.assertEqual(res_finding.verdict, findings.Verdict.FINDING)
    self.assertEqual(res_finding.findings[0].rule, "low_precision_accumulation")

    res_note = _precision_result(loop_f8_dot, args, f8_out_ref)
    self.assertEqual(res_note.verdict, findings.Verdict.UNKNOWN)
    self.assertEmpty(res_note.findings)
    self.assertEqual(
        res_note.notes[0].witness["reference_low_precision_reduction_outputs"],
        ["float8_e4m3fn"],
    )

  def test_while_loop_accumulation_is_finding(self):
    def while_kernel(x, y):
      def cond(state):
        i, _ = state
        return i < 2

      def body(state):
        i, acc = state
        return i + 1, acc + jnp.dot(x, y)

      _, out = jax.lax.while_loop(
          cond, body, (jnp.int32(0), jnp.zeros((_COLS, _COLS), jnp.bfloat16))
      )
      return out

    res_while = _precision_result(while_kernel, _bf16_args(), _f32_of_bf16_ref)
    self.assertEqual(res_while.verdict, findings.Verdict.FINDING)
    self.assertEqual(res_while.findings[0].rule, "low_precision_accumulation")

  def test_scan_carry_layout_fallback_with_consts_xs_and_ys(self):
    closed_scan = jaxpr_util.trace(_scan_with_xs_ys, _bf16_args())
    scan_eqn = next(
        s.eqn
        for s in jaxpr_util.walk(closed_scan)
        if s.eqn.primitive.name == "scan"
    )
    scan_body = jaxpr_util.as_jaxpr(scan_eqn.params["jaxpr"])
    no_layout_params = {
        k: v
        for k, v in scan_eqn.params.items()
        if k not in ("num_consts", "num_carry")
    }
    stripped_eqn = types.SimpleNamespace(
        primitive=scan_eqn.primitive,
        invars=scan_eqn.invars,
        outvars=scan_eqn.outvars,
        params=no_layout_params,
    )
    # pylint: disable=protected-access
    layout = precision_sources.scan_carry_layout(stripped_eqn, scan_body)
    # pylint: enable=protected-access
    self.assertIsNotNone(layout)
    first, count = layout
    self.assertEqual(count, 1)
    self.assertGreaterEqual(first, 1)

  def test_scan_xs_ys_accumulation_is_finding(self):
    res_scan = _precision_result(
        _scan_with_xs_ys, _bf16_args(), _f32_of_bf16_ref
    )
    self.assertEqual(res_scan.verdict, findings.Verdict.FINDING)
    self.assertEqual(res_scan.findings[0].rule, "low_precision_accumulation")

  def test_pallas_addupdate_accumulation_is_finding(self):
    def addupdate_body(x_ref, y_ref, o_ref, acc_ref):
      acc_ref.addupdate(
          jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.bfloat16)
      )
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def addupdate_kernel(x, y):
      return pl.pallas_call(
          addupdate_body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
          grid=(1,),
          in_specs=[
              pl.BlockSpec((_COLS, _COLS), lambda i: (0, 0)),
              pl.BlockSpec((_COLS, _COLS), lambda i: (0, 0)),
          ],
          out_specs=pl.BlockSpec((_COLS, _COLS), lambda i: (0, 0)),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.bfloat16)],
      )(x, y)

    res_add = _precision_result(
        addupdate_kernel, _bf16_args(), _f32_of_bf16_ref
    )
    self.assertEqual(res_add.verdict, findings.Verdict.FINDING)
    self.assertEqual(res_add.findings[0].rule, "low_precision_accumulation")

  def test_default_ragged_dot_finding_names_the_primitive(self):
    res_find = _precision_result(
        _ragged_default, _ragged_f32_args(), _ragged_highest
    )
    self.assertEqual(res_find.verdict, findings.Verdict.FINDING)
    self.assertIn("ragged_dot_general", res_find.findings[0].message)

  def test_broken_reference_note_names_the_ragged_dot(self):
    def broken_ref(lhs, rhs, group_sizes):
      del lhs, rhs, group_sizes
      raise RuntimeError("boom")

    res_broken = _precision_result(
        _ragged_default, _ragged_f32_args(), broken_ref
    )
    self.assertEqual(res_broken.verdict, findings.Verdict.UNKNOWN)
    self.assertIn("failed to trace", res_broken.notes[0].message)
    self.assertNotIn("There is no reference", res_broken.notes[0].message)
    self.assertIn("ragged_dot_general", res_broken.notes[0].message)

  def test_float16_dot_without_reference_note(self):
    f16_args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
    )
    res_f16_note = _precision_result(
        lambda x, y: jnp.dot(x, y, preferred_element_type=jnp.float32),
        f16_args,
        None,
    )
    self.assertIn("float16 dot_general", res_f16_note.notes[0].message)
    self.assertIn("There is no reference", res_f16_note.notes[0].message)

  def test_ragged_dot_accumulation_finding_names_the_primitive(self):
    bf16_args = (
        jax.ShapeDtypeStruct((8, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, _COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    )

    def ragged_loop(lhs, rhs, group_sizes):
      def step(k, acc):
        del k
        return acc + jax.lax.ragged_dot(
            lhs, rhs, group_sizes, preferred_element_type=jnp.bfloat16
        )

      return jax.lax.fori_loop(0, 2, step, jnp.zeros((8, _COLS), jnp.bfloat16))

    res_r_acc = _precision_result(ragged_loop, bf16_args, _ragged_default)
    self.assertEqual(res_r_acc.verdict, findings.Verdict.FINDING)
    self.assertIn("ragged_dot_general", res_r_acc.findings[0].message)

  def test_ref_accumulation_uses_written_value_dtype_for_bitcast_ref(self):
    f32_mat = jax.ShapeDtypeStruct((8, 8), jnp.float32)
    bf16_mat = jax.ShapeDtypeStruct((16, 8), jnp.bfloat16)

    def _swap_and_dot(ref_aval, val_dtype):
      def inner(x, y):
        d = jnp.dot(x, y, preferred_element_type=jnp.float32)
        return d.astype(val_dtype)

      traced = jax.make_jaxpr(inner)(
          jax.ShapeDtypeStruct((8, 8), jnp.bfloat16),
          jax.ShapeDtypeStruct((8, 8), jnp.bfloat16),
      ).jaxpr
      dot_var = traced.outvars[0]
      ref_var = types.SimpleNamespace(aval=ref_aval)
      add_eqn = types.SimpleNamespace(
          primitive=types.SimpleNamespace(name="addupdate"),
          invars=[ref_var, dot_var],
          outvars=[],
          params={},
          source_info=None,
      )
      fake_jaxpr = types.SimpleNamespace(
          eqns=[*traced.eqns, add_eqn],
          invars=traced.invars,
          outvars=traced.outvars,
      )
      return precision_sources.Level(
          prefix="",
          jaxpr=fake_jaxpr,
          pallas_call=None,
          producers=precision_sources.Producers(fake_jaxpr),
      )

    scope = findings.Scope(shapes=(), target="tpu7x")
    # bf16 base ref bitcast to f32: value written is float32 -> no finding.
    safe_level = _swap_and_dot(bf16_mat, jnp.float32)
    self.assertEmpty(
        precision_lint._ref_accumulations(  # pylint: disable=protected-access
            precision_sources.Sources([safe_level]), 0, scope, []
        )
    )
    # f32 base ref bitcast to bf16: value written is bfloat16 -> flagged.
    bad_level = _swap_and_dot(f32_mat, jnp.bfloat16)
    hits = precision_lint._ref_accumulations(  # pylint: disable=protected-access
        precision_sources.Sources([bad_level]), 0, scope, []
    )
    self.assertLen(hits, 1)
    self.assertEqual(hits[0].witness["carried_dtype"], "bfloat16")

  def test_site_paths_match_jaxpr_util_walk(self):
    x = jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32)
    closed = jax.make_jaxpr(_copy_to_block_zero)(x)
    levels = precision_sources.levels_of(closed)
    sites = precision_sources.sites_from_levels(levels)
    self.assertEqual(
        [(s.path, s.pallas_call) for s in sites],
        [(s.path, s.pallas_call) for s in jaxpr_util.walk(closed)],
    )
    self.assertTrue(any(s.pallas_call for s in sites))

  def test_site_builds_path_from_level_prefix_and_index(self):
    eqn = types.SimpleNamespace(
        primitive=types.SimpleNamespace(name="dot"), outvars=[]
    )
    jaxpr = types.SimpleNamespace(eqns=[eqn], invars=[], outvars=[])
    level = precision_sources.Level(
        prefix="pallas_call[k]/jaxpr/",
        jaxpr=jaxpr,
        producers=precision_sources.Producers(jaxpr),
        pallas_call="k",
    )
    site = precision_sources.site(level, 3, eqn)
    self.assertEqual(site.path, "pallas_call[k]/jaxpr/dot#3")
    self.assertEqual(site.pallas_call, "k")
    self.assertIs(site.eqn, eqn)

  def test_location_adds_the_source_line_only_when_known(self):
    eqn = types.SimpleNamespace(source_info=None)
    self.assertEqual(precision_lint._location("dot#0", eqn), "dot#0")  # pylint: disable=protected-access
    closed = jax.make_jaxpr(lambda a: a + 1.0)(1.0)
    add = closed.jaxpr.eqns[0]
    line = jaxpr_util.source_line(add)
    self.assertNotEmpty(line)
    self.assertEqual(
        precision_lint._location("add#0", add),  # pylint: disable=protected-access
        f"add#0 ({line})",
    )


def _attention(q, k, v, *, narrow_scores):
  """Scores at HIGHEST or on bfloat16 data, then a bfloat16 value dot."""
  if narrow_scores:
    s = jnp.dot(
        q.astype(jnp.bfloat16),
        k.astype(jnp.bfloat16).T,
        preferred_element_type=jnp.float32,
    )
  else:
    s = jnp.dot(q, k.T, precision=jax.lax.Precision.HIGHEST)
  p = jax.nn.softmax(s, axis=-1)
  return jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)


def _bf16_and_f32_dots(x, y, a, b, *, precision):
  """A dot on bfloat16 inputs and a dot on float32 inputs at `precision`."""
  return jnp.dot(x, y, preferred_element_type=jnp.float32) + jnp.dot(
      a, b, precision=precision
  )


def _when_accumulator_kernel(*, dot_inside_when, acc_dtype, dot_dtype):
  """A gemm with a scratch accumulator that `pl.when` branches update."""

  def body(a_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    def contribution():
      return jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=dot_dtype
      ).astype(acc_dtype)

    value = None if dot_inside_when else contribution()

    @pl.when(k == 0)
    def _():
      acc_ref[...] = contribution() if value is None else value

    @pl.when(k > 0)
    def _():
      acc_ref[...] += contribution() if value is None else value

    @pl.when(k == pl.num_programs(2) - 1)
    def _():
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

  def kernel(a, b):
    m, depth = a.shape
    n = b.shape[1]
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(m // _COLS, n // _COLS, depth // _COLS),
        in_specs=[
            pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (i, k)),
            pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((_COLS, _COLS), acc_dtype)],
    )(a, b)

  return kernel


class PrecisionLintSourceAndMatchTest(parameterized.TestCase):
  """Source caps across jaxpr levels and the dot-by-dot comparison."""

  @parameterized.named_parameters(
      dict(
          testcase_name="bf16_dot_outside_when",
          dot_inside_when=False,
          acc_dtype=jnp.bfloat16,
          dot_dtype=jnp.bfloat16,
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="bf16_dot_inside_when",
          dot_inside_when=True,
          acc_dtype=jnp.bfloat16,
          dot_dtype=jnp.bfloat16,
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="f32_dot_into_bf16_acc_outside_when",
          dot_inside_when=False,
          acc_dtype=jnp.bfloat16,
          dot_dtype=jnp.float32,
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="f32_dot_into_bf16_acc_inside_when",
          dot_inside_when=True,
          acc_dtype=jnp.bfloat16,
          dot_dtype=jnp.float32,
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="f32_acc_outside_when",
          dot_inside_when=False,
          acc_dtype=jnp.float32,
          dot_dtype=jnp.float32,
          expected=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="f32_acc_inside_when",
          dot_inside_when=True,
          acc_dtype=jnp.float32,
          dot_dtype=jnp.float32,
          expected=findings.Verdict.BOUNDED_PASS,
      ),
  )
  def test_accumulator_updated_in_when_branches(
      self, dot_inside_when, acc_dtype, dot_dtype, expected
  ):
    kernel = _when_accumulator_kernel(
        dot_inside_when=dot_inside_when,
        acc_dtype=acc_dtype,
        dot_dtype=dot_dtype,
    )

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    args = (
        jax.ShapeDtypeStruct((2 * _COLS, 4 * _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((4 * _COLS, 2 * _COLS), jnp.bfloat16),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, expected, result)
    if expected == findings.Verdict.FINDING:
      self.assertEqual(
          [f.rule for f in result.findings], ["low_precision_accumulation"]
      )

  def test_loop_adds_a_dot_from_outside_the_loop(self):
    def kernel(x, y):
      partial = jnp.dot(x, y, preferred_element_type=jnp.bfloat16)

      def body(_, acc):
        return acc + partial

      return jax.lax.fori_loop(
          0, _STEPS, body, jnp.zeros((_COLS, _COLS), jnp.bfloat16)
      ).astype(jnp.float32)

    def reference(x, y):
      return _STEPS * jnp.dot(x, y, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_low_reference_dot_does_not_hide_a_narrowed_kernel_dot(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )
    result = _precision_result(
        functools.partial(_attention, narrow_scores=True),
        args,
        functools.partial(_attention, narrow_scores=False),
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_low_reference_dot_does_not_hide_a_default_kernel_dot(self):
    args = (*_bf16_args(), *_f32_args())
    result = _precision_result(
        functools.partial(_bf16_and_f32_dots, precision=None),
        args,
        functools.partial(
            _bf16_and_f32_dots, precision=jax.lax.Precision.HIGHEST
        ),
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_same_dots_in_another_order_pass(self):
    args = (*_bf16_args(), *_f32_args())

    def reordered(x, y, a, b):
      return jnp.dot(a, b, precision=jax.lax.Precision.HIGHEST) + jnp.dot(
          x, y, preferred_element_type=jnp.float32
      )

    result = _precision_result(
        reordered,
        args,
        functools.partial(
            _bf16_and_f32_dots, precision=jax.lax.Precision.HIGHEST
        ),
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)
    self.assertIn("reference_precision_model=tpu_lowering", result.reasons)
    self.assertIn(
        precision_lint._REFERENCE_TPU_MODEL,  # pylint: disable=protected-access
        result.scope.assumptions,
    )

  def test_float16_operand_does_not_hide_the_float32_operand(self):
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
    )

    def dot(x, w, precision):
      return jax.lax.dot_general(
          x,
          w,
          (((1,), (0,)), ((), ())),
          precision=precision,
          preferred_element_type=jnp.float32,
      )

    result = _precision_result(
        functools.partial(dot, precision=jax.lax.Precision.HIGH),
        args,
        functools.partial(dot, precision=jax.lax.Precision.HIGHEST),
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_narrowing_before_a_pallas_call_is_seen_in_the_body(self):
    def body(x_ref, w_ref, o_ref):
      o_ref[...] = jnp.dot(
          x_ref[...], w_ref[...], precision=jax.lax.Precision.HIGHEST
      )

    def kernel(x, w):
      xq = x.astype(jnp.bfloat16).astype(jnp.float32)
      return pl.pallas_call(
          body, out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32)
      )(xq, w)

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_narrowing_inside_a_jit_call_is_seen(self):
    @jax.jit
    def quantize(x):
      return x.astype(jnp.bfloat16).astype(jnp.float32)

    def kernel(x, w):
      return jnp.dot(quantize(x), w, precision=jax.lax.Precision.HIGHEST)

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_reduce_precision_caps_the_operand(self):
    def kernel(x, w):
      xq = jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
      return jnp.dot(xq, w, precision=jax.lax.Precision.HIGHEST)

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_reference_jit_call_keeps_the_source_cap(self):
    @jax.jit
    def matmul(a, b):
      return jnp.dot(a, b, precision=jax.lax.Precision.HIGHEST)

    def reference(x, w):
      return matmul(x.astype(jnp.float32), w)

    def kernel(x, w):
      return jnp.dot(
          x.astype(jnp.float32), w, precision=jax.lax.Precision.HIGHEST
      )

    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  @parameterized.named_parameters(
      dict(testcase_name="int8", dtype=jnp.int8),
      dict(testcase_name="uint8", dtype=jnp.uint8),
      dict(testcase_name="bool", dtype=jnp.bool_),
  )
  def test_small_integer_sources_fit_in_bfloat16(self, dtype):
    # Every value of an 8-bit integer or a bool is exact in bfloat16.
    def reference(x, w_q):
      return jnp.dot(
          x.astype(jnp.float32),
          w_q.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )

    def kernel(x, w_q):
      return jnp.dot(
          x, w_q.astype(jnp.bfloat16), preferred_element_type=jnp.float32
      )

    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_sixteen_bit_integer_source_caps_at_three_passes(self):
    def kernel(x, w):
      return jnp.dot(
          x.astype(jnp.float32), w, precision=jax.lax.Precision.HIGHEST
      )

    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.int16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
    )
    classes = _dot_classes(kernel, args)
    self.assertEqual(classes, [(False, precision_lint.BF16_3PASS, ())])

  def test_exact_kernel_dot_against_a_reference_without_dots_passes(self):
    # The one-hot and the bfloat16 table are exact in one bfloat16 pass.
    def reference(ids, table):
      return table[ids].astype(jnp.float32)

    def kernel(ids, table):
      one_hot = jax.nn.one_hot(ids, table.shape[0], dtype=jnp.bfloat16)
      return jnp.dot(one_hot, table, preferred_element_type=jnp.float32)

    args = (
        jax.ShapeDtypeStruct((_ROWS,), jnp.int32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_float64_reference_against_float32_kernel_is_unknown(self):
    def reference(x, w):
      return jnp.dot(x, w)

    def kernel(x, w):
      return jnp.dot(
          x.astype(jnp.float32),
          w.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      ).astype(jnp.float64)

    with jax.enable_x64(True):
      args = (
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float64),
          jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float64),
      )
      result = _precision_result(kernel, args, reference)
      same = _precision_result(reference, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertEqual(same.verdict, findings.Verdict.BOUNDED_PASS, same)

  @parameterized.named_parameters(
      dict(
          testcase_name="x3",
          preset=jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
      ),
      dict(
          testcase_name="x4",
          preset=jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
      ),
  )
  def test_float8_slice_presets_are_unknown_against_bf16(self, preset):
    # The preset splits each operand into two scaled float8_e4m3fn terms. The
    # shared scale can lose bits that one bfloat16 pass keeps.
    def kernel(x, w):
      return jnp.dot(x, w, precision=preset, preferred_element_type=jnp.float32)

    def reference(x, w):
      return jnp.dot(x, w, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_kernel_body_uses_the_mosaic_rules(self):
    mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

    def body(x_ref, w_ref, o_ref):
      o_ref[...] = jax.lax.dot_general(
          x_ref[...],
          w_ref[...],
          (((1,), (0,)), ((), ())),
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    def kernel(x, w):
      return pl.kernel(
          body,
          out_type=jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),
          mesh=mesh,
      )(x, w)

    def reference(x, w):
      return jax.lax.dot_general(
          x,
          w,
          (((1,), (0,)), ((), ())),
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    args = (
        jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float16),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_mosaic_matrix_vector_product_runs_in_float32(self):
    # Mosaic computes this shape with float32 multiplies and adds, and does
    # not use the precision attribute.
    dims = (((1,), (1,)), ((), ()))

    def body(x_ref, w_ref, o_ref):
      o_ref[...] = jax.lax.dot_general(
          x_ref[...], w_ref[...], dims, preferred_element_type=jnp.float32
      )

    def kernel(x, w):
      return pl.pallas_call(
          body, out_shape=jax.ShapeDtypeStruct((_ROWS, 1), jnp.float32)
      )(x, w)

    def reference(x, w):
      return jax.lax.dot_general(
          x,
          w,
          dims,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    args = (
        jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, _COLS), jnp.float32),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  @parameterized.named_parameters(
      dict(
          testcase_name="float16_highest",
          dtypes=(jnp.float16, jnp.float16),
          precision=jax.lax.Precision.HIGHEST,
      ),
      dict(
          testcase_name="float16_float32_default",
          dtypes=(jnp.float16, jnp.float32),
          precision=None,
      ),
  )
  def test_mosaic_matrix_vector_product_keeps_float16_bits(
      self, dtypes, precision
  ):
    # Mosaic casts both operands of this shape to float32 and does not use the
    # precision attribute, so a float16 operand keeps all its bits.
    dims = (((1,), (1,)), ((), ()))

    def body(x_ref, w_ref, o_ref):
      o_ref[...] = jax.lax.dot_general(
          x_ref[...],
          w_ref[...],
          dims,
          precision=precision,
          preferred_element_type=jnp.float32,
      )

    def kernel(x, w):
      return pl.pallas_call(
          body, out_shape=jax.ShapeDtypeStruct((_ROWS, 1), jnp.float32)
      )(x, w)

    def reference(x, w):
      return jax.lax.dot_general(
          x,
          w,
          dims,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    args = (
        jax.ShapeDtypeStruct((_ROWS, _COLS), dtypes[0]),
        jax.ShapeDtypeStruct((1, _COLS), dtypes[1]),
    )
    self.assertEqual(
        _dot_classes(kernel, args), [(True, precision_lint.BF16_3PASS, ())]
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  @parameterized.named_parameters(
      dict(testcase_name="float32_kernel", dtype=jnp.float32, in_kernel=True),
      dict(testcase_name="float16_kernel", dtype=jnp.float16, in_kernel=True),
      dict(
          testcase_name="float32_reference", dtype=jnp.float32, in_kernel=False
      ),
      dict(
          testcase_name="float16_reference", dtype=jnp.float16, in_kernel=False
      ),
  )
  def test_any_f8_preset_on_wider_floats_is_unknown(self, dtype, in_kernel):
    # The lowering of an ANY_F8 preset raises unless both operands are float8
    # (`DotAlgorithmPreset._convert_to_hlo_attr` in jax/_src/lax/lax.py).
    def with_preset(x, w):
      return jnp.dot(
          x,
          w,
          precision=jax.lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32,
          preferred_element_type=jnp.float32,
      )

    def highest(x, w):
      return jnp.dot(
          x,
          w,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    def default(x, w):
      return jnp.dot(x, w, preferred_element_type=jnp.float32)

    if in_kernel:
      kernel, reference = with_preset, highest
    else:
      kernel, reference = default, with_preset
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  @parameterized.named_parameters(
      dict(testcase_name="string", precision="highest"),
      dict(testcase_name="string_pair", precision=("high", "default")),
      dict(testcase_name="preset_name", precision="BF16_BF16_F32_X3"),
      dict(testcase_name="unset", precision=None),
  )
  def test_jaxpr_precision_params_are_jax_types(self, precision):
    # `canonicalize_precision` in jax/_src/lax/lax.py turns strings into
    # `Precision` values or presets before it makes the equation.
    def kernel(x, y):
      return jax.lax.dot(x, y, precision=precision)

    [eqn] = jax.make_jaxpr(kernel)(*_f32_args()).jaxpr.eqns
    for entry in precision_lint.per_operand_precisions(eqn.params["precision"]):
      self.assertTrue(
          entry is None
          or isinstance(
              entry,
              (
                  jax.lax.Precision,
                  jax.lax.DotAlgorithmPreset,
                  jax.lax.DotAlgorithm,
              ),
          ),
          entry,
      )

  def test_precision_entry_kinds_follow_the_jax_types(self):
    # pylint: disable=protected-access
    for preset in jax.lax.DotAlgorithmPreset:
      self.assertTrue(precision_lint._is_preset(preset), preset)
      self.assertTrue(precision_lint._is_dot_algorithm(preset), preset)
      self.assertFalse(precision_lint._is_plain_precision(preset), preset)
    for value in jax.lax.Precision:
      self.assertFalse(precision_lint._is_dot_algorithm(value), value)
      self.assertTrue(precision_lint._is_plain_precision(value), value)
    algorithm = jax.lax.DotAlgorithm(jnp.float32, jnp.float32, jnp.float32)
    self.assertTrue(precision_lint._is_dot_algorithm(algorithm))
    self.assertFalse(precision_lint._is_preset(algorithm))
    # Mosaic matches the entry against the `Precision` and preset members
    # (`_parse_dot_precision_attr` and `_parse_precision_attr` in
    # jax/_src/pallas/mosaic/lowering.py), so it raises for a plain string.
    for primitive in ("dot_general", "conv_general_dilated"):
      self.assertFalse(
          precision_lint._mosaic_accepts(
              primitive, "HIGHEST", "HIGHEST", "float32", "float32", "float32"
          ),
          primitive,
      )
    # pylint: enable=protected-access


def _grid_accumulator_kernel(update, acc_dtype=jnp.bfloat16):
  """A gemm whose scratch accumulator `update(acc_ref, partial, k)` changes."""

  def body(a_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _():
      acc_ref[...] = jnp.zeros(acc_ref.shape, acc_ref.dtype)

    partial = jnp.dot(
        a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
    ).astype(acc_dtype)
    update(acc_ref, partial, k)

    @pl.when(k == pl.num_programs(2) - 1)
    def _():
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

  def kernel(a, b):
    m, depth = a.shape
    n = b.shape[1]
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(m // _COLS, n // _COLS, depth // _COLS),
        in_specs=[
            pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (i, k)),
            pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((_COLS, _COLS), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((_COLS, _COLS), acc_dtype)],
    )(a, b)

  return kernel


def _gemm_args():
  return (
      jax.ShapeDtypeStruct((2 * _COLS, 4 * _COLS), jnp.bfloat16),
      jax.ShapeDtypeStruct((4 * _COLS, 2 * _COLS), jnp.bfloat16),
  )


def _layer_loop(x, ws, *, precision, unroll):
  """A loop over layers whose carry starts from a bfloat16 input."""
  h = x.astype(jnp.float32)
  if unroll:
    for i in range(ws.shape[0]):
      h = jnp.dot(h, ws[i].astype(jnp.float32), precision=precision)
    return h

  def step(carry, w):
    return jnp.dot(carry, w.astype(jnp.float32), precision=precision), None

  return jax.lax.scan(step, h, ws)[0]


def _layer_args():
  return (
      jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.bfloat16),
      jax.ShapeDtypeStruct((3, _COLS, _COLS), jnp.bfloat16),
  )


def _swapped_attention(q, k, v, *, scores_precision, values_precision):
  s = jnp.dot(q, k.T, precision=scores_precision)
  return jnp.dot(jax.nn.softmax(s, axis=-1), v, precision=values_precision)


class PrecisionLintAlternativesTest(parameterized.TestCase):
  """Values with several sources, upstream narrowing and the order pairing."""

  def test_loop_carry_keeps_the_float32_class_of_later_steps(self):
    highest = jax.lax.Precision.HIGHEST
    result = _precision_result(
        functools.partial(_layer_loop, precision=None, unroll=False),
        _layer_args(),
        functools.partial(_layer_loop, precision=highest, unroll=False),
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_concatenated_cache_keeps_the_narrowed_part(self):
    highest = jax.lax.Precision.HIGHEST

    def make(narrow):
      def fn(q, cache, new):
        if narrow:
          new = new.astype(jnp.bfloat16).astype(jnp.float32)
        k = jnp.concatenate([cache.astype(jnp.float32), new])
        return jnp.dot(q, k.T, precision=highest)

      return fn

    args = (
        jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),
    )
    result = _precision_result(make(True), args, make(False))
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_scan_matches_the_unrolled_loop(self):
    highest = jax.lax.Precision.HIGHEST
    result = _precision_result(
        functools.partial(_layer_loop, precision=highest, unroll=False),
        _layer_args(),
        functools.partial(_layer_loop, precision=highest, unroll=True),
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_relu_of_a_narrowed_operand_keeps_the_narrowing(self):
    # The literal 0.0 is exact in bfloat16, so it does not widen the operand.
    def kernel(x, w):
      xq = x.astype(jnp.bfloat16).astype(jnp.float32)
      return jnp.dot(
          jnp.maximum(xq, 0.0), w, precision=jax.lax.Precision.HIGHEST
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  @parameterized.named_parameters(
      dict(testcase_name="no_when", in_when=False),
      dict(testcase_name="dot_outside_when", in_when=True),
  )
  def test_bfloat16_output_reference_does_not_hide_an_accumulation(
      self, in_when
  ):
    def update(acc_ref, partial, k):
      if not in_when:
        acc_ref[...] += partial
        return

      @pl.when(k > 0)
      def _():
        acc_ref[...] += partial

    def reference(a, b):
      return jnp.dot(a, b)

    result = _precision_result(
        _grid_accumulator_kernel(update), _gemm_args(), reference
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_exact_one_hot_dot_is_not_a_finding(self):
    highest = jax.lax.Precision.HIGHEST

    def reference(ids, table, x, w):
      return table[ids].astype(jnp.float32) + jnp.dot(x, w, precision=highest)

    def kernel(ids, table, x, w):
      one_hot = jax.nn.one_hot(ids, table.shape[0], dtype=jnp.bfloat16)
      return jnp.dot(
          one_hot, table, preferred_element_type=jnp.float32
      ) + jnp.dot(x, w, precision=highest)

    args = (
        jax.ShapeDtypeStruct((_COLS,), jnp.int32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
        *_f32_args(),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_float32_kernel_dot_against_a_reference_without_dots_is_unknown(
      self,
  ):
    def reference(x, w):
      return x + w

    result = _precision_result(jnp.dot, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_swapped_dot_precisions_are_unknown(self):
    highest = jax.lax.Precision.HIGHEST
    args = (*_f32_args(), jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32))
    result = _precision_result(
        functools.partial(
            _swapped_attention,
            scores_precision=None,
            values_precision=highest,
        ),
        args,
        functools.partial(
            _swapped_attention,
            scores_precision=highest,
            values_precision=None,
        ),
    )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def _scaled(self, narrow, precision):
    def fn(x, w, scale):
      if narrow:
        x = x.astype(jnp.bfloat16).astype(jnp.float32)
      return jnp.dot(x * scale, w, precision=precision)

    return fn

  @parameterized.named_parameters(
      dict(
          testcase_name="kernel_only",
          kernel=(True, jax.lax.Precision.HIGHEST),
          reference=(False, jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.UNKNOWN,
      ),
      dict(
          testcase_name="both",
          kernel=(True, jax.lax.Precision.HIGHEST),
          reference=(True, jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="both_kernel_default",
          kernel=(True, None),
          reference=(True, jax.lax.Precision.HIGHEST),
          expected=findings.Verdict.FINDING,
      ),
  )
  def test_arithmetic_after_a_narrowing(self, kernel, reference, expected):
    args = (*_f32_args(), jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32))
    result = _precision_result(
        self._scaled(*kernel), args, self._scaled(*reference)
    )
    self.assertEqual(result.verdict, expected, result)

  @parameterized.named_parameters(
      dict(testcase_name="select", kind="select"),
      dict(testcase_name="subtract", kind="subtract"),
  )
  def test_accumulation_through_select_and_subtract(self, kind):
    def update(acc_ref, partial, k):
      if kind == "select":
        acc = acc_ref[...]
        acc_ref[...] = jnp.where(k == 0, jnp.zeros_like(acc), acc) + partial
      else:
        acc_ref[...] -= partial

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(
        _grid_accumulator_kernel(update), _gemm_args(), reference
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertIn(
        "low_precision_accumulation", [f.rule for f in result.findings]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tf32",
          preset=jax.lax.DotAlgorithmPreset.TF32_TF32_F32,
          dtype=jnp.float32,
          reference_precision=jax.lax.Precision.HIGH,
      ),
      dict(
          testcase_name="f16_on_float32",
          preset=jax.lax.DotAlgorithmPreset.F16_F16_F32,
          dtype=jnp.float32,
          reference_precision=jax.lax.Precision.HIGH,
      ),
      dict(
          testcase_name="bf16_accumulation",
          preset=jax.lax.DotAlgorithmPreset.BF16_BF16_BF16,
          dtype=jnp.bfloat16,
          reference_precision=None,
      ),
      dict(
          testcase_name="any_f8",
          preset=jax.lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32,
          dtype=jnp.bfloat16,
          reference_precision=None,
      ),
  )
  def test_presets_below_their_name_are_unknown(
      self, preset, dtype, reference_precision
  ):
    def kernel(x, w):
      return jnp.dot(x, w, precision=preset)

    def reference(x, w):
      return jnp.dot(
          x,
          w,
          precision=reference_precision,
          preferred_element_type=jnp.float32,
      )

    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  @parameterized.named_parameters(
      dict(testcase_name="narrowed", narrow=True),
      dict(testcase_name="plain", narrow=False),
  )
  def test_aliased_output_ref_takes_the_aliased_input(self, narrow):
    def body(x_ref, w_ref, o_ref):
      del x_ref
      o_ref[...] = jnp.dot(
          o_ref[...], w_ref[...], precision=jax.lax.Precision.HIGHEST
      )

    def kernel(x, w):
      if narrow:
        x = x.astype(jnp.bfloat16).astype(jnp.float32)
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          input_output_aliases={0: 0},
      )(x, w)

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    # The check does not follow program order, so the narrowed output ref may
    # also hold the float32 dot result. That gives UNKNOWN, not a pass.
    expected = (
        findings.Verdict.UNKNOWN if narrow else findings.Verdict.BOUNDED_PASS
    )
    self.assertEqual(result.verdict, expected, result)

  def test_emit_pipeline_kernel_matches_its_reference(self):
    highest = jax.lax.Precision.HIGHEST

    def inner(*refs):
      # The pipeline may pass its step as the first argument.
      *_, x_ref, w_ref, o_ref = refs
      o_ref[...] = jnp.dot(x_ref[...], w_ref[...], precision=highest)

    def outer(x_hbm, w_hbm, o_hbm):
      pltpu.emit_pipeline(
          inner,
          grid=(2,),
          in_specs=[
              pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0)),
              pl.BlockSpec((_COLS, _COLS), lambda i: (0, 0)),
          ],
          out_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0))],
      )(x_hbm, w_hbm, o_hbm)

    def kernel(x, w):
      return pl.pallas_call(
          outer,
          out_shape=jax.ShapeDtypeStruct((2 * _ROWS, _COLS), jnp.float32),
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
      )(x, w)

    def reference(x, w):
      return jnp.dot(x, w, precision=highest)

    args = (
        jax.ShapeDtypeStruct((2 * _ROWS, _COLS), jnp.float32),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  def test_accumulation_inside_run_scoped_is_followed(self):
    def body(a_ref, b_ref, o_ref, acc_ref):
      partial = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
      )

      def scoped(unused_ref):
        del unused_ref
        acc_ref[...] += partial

      pl.run_scoped(scoped, pltpu.VMEM((_COLS, _COLS), jnp.bfloat16))
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.bfloat16)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_accumulation_through_an_opaque_call_is_unknown(self):
    # The walk does not look inside `custom_vmap`, so it cannot see the add.
    @jax.custom_batching.custom_vmap
    def add(acc, partial):
      return acc + partial

    @add.def_vmap
    def _(axis_size, in_batched, acc, partial):
      del axis_size
      return add(acc, partial), any(in_batched)

    def body(a_ref, b_ref, o_ref, acc_ref):
      partial = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
      )
      acc_ref[...] = add(acc_ref[...], partial)
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.bfloat16)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_kernel_ref_operand_takes_its_initial_value(self):
    mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)
    highest = jax.lax.Precision.HIGHEST

    def body(x_ref, w_ref, o_ref):
      o_ref[...] = jnp.dot(x_ref[...], w_ref[...], precision=highest)

    def kernel(x, w):
      x_ref = jax.new_ref(x.astype(jnp.bfloat16).astype(jnp.float32))
      return pl.kernel(
          body,
          out_type=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          mesh=mesh,
      )(x_ref, w)

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertIn(
        result.verdict,
        (findings.Verdict.FINDING, findings.Verdict.UNKNOWN),
        result,
    )

  def test_dense_loop_carries_finish_quickly(self):
    count = 7

    def fn(x, w):
      def step(_, carries):
        top = functools.reduce(jnp.maximum, carries)
        return tuple(jnp.maximum(c, top) for c in carries)

      carries = jax.lax.fori_loop(
          0, 2, step, tuple(x + float(i) for i in range(count))
      )
      return sum(
          jnp.dot(c, w, precision=jax.lax.Precision.HIGHEST) for c in carries
      )

    start = time.monotonic()
    result = _precision_result(fn, _f32_args(), fn)
    self.assertLess(time.monotonic() - start, 60.0)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)


def _fake_float_dot(*operands):
  """Returns a float dot with `operands` and no real equation behind it."""
  eqn = types.SimpleNamespace(
      primitive=types.SimpleNamespace(name="conv_general_dilated")
  )
  return precision_lint._FloatDot(  # pylint: disable=protected-access
      site=jaxpr_util.Site(eqn=eqn, path="conv#0", pallas_call=None),
      operands=operands,
      narrowed_operands=operands,
      default_sides=(),
      default_dtypes=(),
  )


def _f32_operand(cls, float64_dot=False):
  return precision_lint._Operand(  # pylint: disable=protected-access
      side="lhs", channel="f32", low=cls, high=cls, float64_dot=float64_dot
  )


class PrecisionLintSoundnessTest(parameterized.TestCase):

  def test_arithmetic_on_narrowed_data_keeps_its_channel(self):
    # The kernel narrows float32 data to bfloat16 and adds in bfloat16. The
    # result holds only bfloat16 bits of float32 data.
    def kernel(x, w):
      narrow = x.astype(jnp.bfloat16)
      return jnp.dot(
          narrow + narrow,
          w,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )

    result = _precision_result(kernel, _f32_args(), _highest_reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_accumulation_in_a_later_cond_branch_is_found(self):
    def kernel(x, w):
      def body(i, acc):
        partial = jnp.dot(x[i], w)
        return jax.lax.cond(
            i > 0, lambda a, p: a + p, lambda a, p: p, acc, partial
        )

      return jax.lax.fori_loop(
          0, _STEPS, body, jnp.zeros((_ROWS, _COLS), jnp.bfloat16)
      )

    def reference(x, w):
      return jnp.einsum("kij,jl->il", x, w, preferred_element_type=jnp.float32)

    args = (
        jax.ShapeDtypeStruct((_STEPS, _ROWS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertIn(
        "low_precision_accumulation", [f.rule for f in result.findings]
    )

  def test_large_float64_literal_keeps_the_float64_cap(self):
    # 1e50 is finite in float64 but overflows float32 and bfloat16.
    with jax.enable_x64(True):
      closed = jax.make_jaxpr(lambda x: x * 1e50)(
          jax.ShapeDtypeStruct((2,), jnp.float64)
      )
    [eqn] = closed.jaxpr.eqns
    self.assertEqual(
        precision_sources._literal_cap(eqn.invars[1]),  # pylint: disable=protected-access
        precision_sources.F64_CAP,
    )

  def test_lower_dot_that_depends_on_the_float64_class_is_not_attributed(
      self,
  ):
    # For a float64 class below one bfloat16 pass, kernel dot 0 is the lower
    # one. For a higher class, kernel dot 1 is the lower one. So the kernel is
    # lower in every case, but no one dot is lower in every case.
    kernel = [
        _fake_float_dot(_f32_operand(precision_lint.BF16_1PASS)),
        _fake_float_dot(_f32_operand(precision_lint.BF16_1PASS, True)),
    ]
    reference = [
        _fake_float_dot(_f32_operand(precision_lint.BF16_1PASS, True)),
        _fake_float_dot(_f32_operand(precision_lint.BF16_3PASS)),
    ]
    comparison = precision_lint._compare_dots(kernel, reference)  # pylint: disable=protected-access
    self.assertEqual(comparison.lower, {})
    self.assertEqual(comparison.float64_dependent, (0, 1))
    self.assertFalse(comparison.unknown)


def _algorithm(lhs, rhs, acc, lhs_count=1, rhs_count=1, passes=1):
  """Returns a `DotAlgorithm` with all fields set, also for odd values."""
  return jax.lax.DotAlgorithm._make(
      (lhs, rhs, acc, lhs_count, rhs_count, passes, False)
  )


def _narrow_then_scale(x, w, *, narrow_dtype):
  scaled = x.astype(narrow_dtype).astype(jnp.float32) * 2
  return jnp.dot(scaled, w, precision=jax.lax.Precision.HIGHEST)


def _narrow_on_two_paths_then_scale(x, w):
  """Narrows `x` to bfloat16 on one select path and to float16 on the other."""
  as_bf16 = x.astype(jnp.bfloat16).astype(jnp.float32)
  as_f16 = x.astype(jnp.float16).astype(jnp.float32)
  scaled = jnp.where(x > 0, as_bf16, as_f16) * 2
  return jnp.dot(scaled, w, precision=jax.lax.Precision.HIGHEST)


class PrecisionLintBoundsAndWalkTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="tf32_with_odd_counts",
          entry=_algorithm("tf32", "tf32", jnp.bfloat16, 2, 2, 5),
          dtype="float32",
          expected=(-1, 3),
      ),
      dict(
          testcase_name="float16_with_odd_counts",
          entry=_algorithm(jnp.float16, jnp.float16, jnp.float32, 2, 2, 6),
          dtype="float32",
          expected=(-1, 3),
      ),
      dict(
          testcase_name="float8_three_slices",
          entry=_algorithm(
              jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32, passes=3
          ),
          dtype="float32",
          expected=(-1, 0),
      ),
      dict(
          testcase_name="float4_cast_from_float32",
          entry=_algorithm(jnp.float4_e2m1fn, jnp.float4_e2m1fn, jnp.float32),
          dtype="float32",
          expected=(-1, 0),
      ),
      dict(
          testcase_name="float8_on_its_own_dtype",
          entry=_algorithm(jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32),
          dtype="float8_e4m3fn",
          expected=(0, 0),
      ),
  )
  def test_raw_dot_algorithm_bounds(self, entry, dtype, expected):
    self.assertEqual(
        precision_lint._entry_bounds(entry, "lhs", dtype),  # pylint: disable=protected-access
        expected,
    )

  def test_float8_algorithm_on_bfloat16_data_is_unknown(self):
    algorithm = _algorithm(jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float32)

    def kernel(x, y):
      return jax.lax.dot(
          x, y, precision=algorithm, preferred_element_type=jnp.float32
      )

    def reference(x, y):
      return jnp.dot(x, y, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_unrelated_sum_in_an_earlier_cond_branch_does_not_hide_one(self):
    def kernel(x, w):
      def body(i, acc):
        partial = jnp.dot(x[i], w)
        return jax.lax.cond(
            i > 0, lambda a, p: a + p, lambda a, p: a + 1.0, acc, partial
        )

      return jax.lax.fori_loop(
          0, _STEPS, body, jnp.zeros((_ROWS, _COLS), jnp.bfloat16)
      )

    def reference(x, w):
      return jnp.einsum("kij,jl->il", x, w, preferred_element_type=jnp.float32)

    args = (
        jax.ShapeDtypeStruct((_STEPS, _ROWS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )
    result = _precision_result(kernel, args, reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertIn(
        "low_precision_accumulation", [f.rule for f in result.findings]
    )

  def test_scan_with_unknown_carry_layout_is_untraced(self):
    def kernel(x, w):
      def step(acc, xi):
        return acc + jnp.dot(xi, w), None

      return jax.lax.scan(step, jnp.zeros((_ROWS, _COLS), jnp.bfloat16), x)[0]

    closed = jax.make_jaxpr(kernel)(
        jax.ShapeDtypeStruct((_STEPS, _ROWS, _COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
    )
    sources = precision_sources.Sources(precision_sources.levels_of(closed))
    scope = findings.Scope(shapes=(), target="tpu7x")
    with mock.patch.object(
        precision_sources, "scan_carry_layout", autospec=True, return_value=None
    ):
      _, untraced = precision_lint._accumulation_hits(sources, scope)  # pylint: disable=protected-access
    self.assertNotEmpty(untraced)

  def test_narrowing_further_than_the_reference_is_not_explained(self):
    # Both programs scale narrowed data, but the kernel narrows to bfloat16
    # and the reference only to float16.
    kernel = functools.partial(_narrow_then_scale, narrow_dtype=jnp.bfloat16)
    reference = functools.partial(_narrow_then_scale, narrow_dtype=jnp.float16)
    result = _precision_result(kernel, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_reference_narrowing_less_on_one_path_does_not_explain(self):
    # The reference narrows to bfloat16 on one path only. On the other path it
    # keeps float16 bits, so it does not explain a kernel that always narrows
    # to bfloat16.
    kernel = functools.partial(_narrow_then_scale, narrow_dtype=jnp.bfloat16)
    result = _precision_result(
        kernel, _f32_args(), _narrow_on_two_paths_then_scale
    )
    self.assertIn(
        result.verdict,
        (findings.Verdict.UNKNOWN, findings.Verdict.FINDING),
        result,
    )

  @parameterized.named_parameters(
      dict(testcase_name="float16", out_dtype="float16", expected=False),
      dict(testcase_name="float64", out_dtype="float64", expected=False),
      dict(testcase_name="bfloat16", out_dtype="bfloat16", expected=True),
      dict(testcase_name="float32", out_dtype="float32", expected=True),
      dict(testcase_name="int32", out_dtype="int32", expected=True),
  )
  def test_mosaic_conv_output_dtype(self, out_dtype, expected):
    self.assertEqual(
        precision_lint._mosaic_accepts(  # pylint: disable=protected-access
            "conv_general_dilated", None, None, "float32", "float32", out_dtype
        ),
        expected,
    )

  @parameterized.named_parameters(
      dict(testcase_name="same_count", reference=[4, 4]),
      dict(testcase_name="other_count", reference=[4]),
  )
  def test_lower_pairs_keep_the_lowest_operand_of_a_dot(self, reference):
    lower, _ = precision_lint._lower_pairs(  # pylint: disable=protected-access
        [(0, 0), (0, 2)], reference, empty_top=None
    )
    self.assertEqual(lower, {0: (0, 4)})

  @parameterized.named_parameters(
      dict(testcase_name="plain_dot", in_kernel=False),
      dict(testcase_name="dot_in_pallas_call", in_kernel=True),
  )
  def test_bfloat16_loop_sum_of_dots_is_not_a_pass(self, in_kernel):
    # The loop adds a dot result to a bfloat16 carry. With `in_kernel`, the
    # dot runs inside a `pallas_call` that the loop calls on each step.
    def dot_body(x_ref, w_ref, o_ref):
      o_ref[...] = jnp.dot(x_ref[...], w_ref[...])

    def addend(x, w):
      if not in_kernel:
        return jnp.dot(x, w)
      return pl.pallas_call(
          dot_body, out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16)
      )(x, w)

    def kernel(x, w):
      def step(_, acc):
        return acc + addend(x, w)

      return jax.lax.fori_loop(0, 4, step, jnp.zeros(x.shape, jnp.bfloat16))

    def reference(x, w):
      def step(_, acc):
        return acc + jnp.dot(x, w, preferred_element_type=jnp.float32)

      acc = jax.lax.fori_loop(0, 4, step, jnp.zeros(x.shape, jnp.float32))
      return acc.astype(jnp.bfloat16)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertNotEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)


def _loop_sum_kernel(step_value):
  """Returns a kernel whose bfloat16 loop carry takes `step_value` each step."""

  def kernel(x, w):
    def body(i, acc):
      return step_value(i, acc, x[i], w)

    return jax.lax.fori_loop(
        0, _STEPS, body, jnp.zeros((_ROWS, _COLS), jnp.bfloat16)
    )

  return kernel


def _f32_loop_sum_reference(x, w):
  return jnp.einsum("kij,jl->il", x, w, preferred_element_type=jnp.float32)


def _loop_sum_args():
  return (
      jax.ShapeDtypeStruct((_STEPS, _ROWS, _COLS), jnp.bfloat16),
      jax.ShapeDtypeStruct((_COLS, _COLS), jnp.bfloat16),
  )


def _opaque_identity():
  """Returns an identity function that the walk cannot look inside."""

  @jax.custom_batching.custom_vmap
  def identity(value):
    return value

  @identity.def_vmap
  def _(axis_size, in_batched, value):
    del axis_size
    return identity(value), in_batched[0]

  return identity


class PrecisionLintAccumulationShapesTest(parameterized.TestCase):
  """Accumulation shapes, pairing bounds and the missing reference."""

  @parameterized.named_parameters(
      dict(
          testcase_name="select_on_the_first_step",
          step_value=lambda i, acc, xi, w: jnp.where(
              i == 0, jnp.dot(xi, w), acc + jnp.dot(xi, w)
          ),
      ),
      dict(
          testcase_name="two_dots_in_a_chain",
          step_value=lambda i, acc, xi, w: acc
          + jnp.dot(xi, w)
          + jnp.dot(xi, w),
      ),
      dict(
          testcase_name="dot_then_bias",
          step_value=lambda i, acc, xi, w: acc + jnp.dot(xi, w) + 1.0,
      ),
      dict(
          testcase_name="sum_of_two_dots",
          step_value=lambda i, acc, xi, w: acc
          + (jnp.dot(xi, w) + jnp.dot(xi, w)),
      ),
  )
  def test_bfloat16_loop_accumulation_shape_is_a_finding(self, step_value):
    result = _precision_result(
        _loop_sum_kernel(step_value), _loop_sum_args(), _f32_loop_sum_reference
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)
    self.assertIn(
        "low_precision_accumulation", [f.rule for f in result.findings]
    )

  def test_ref_accumulation_with_a_select_on_the_first_step(self):
    def body(a_ref, b_ref, o_ref, acc_ref):
      k = pl.program_id(0)
      partial = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
      )
      acc_ref[...] = jnp.where(k == 0, partial, acc_ref[...] + partial)
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          grid=(_STEPS,),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.bfloat16)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.FINDING, result)

  def test_float32_sum_of_an_opaque_value_is_unknown(self):
    # The float32 accumulator adds a bfloat16 dot result that an opaque call
    # hides, so the walk cannot rule out a low-precision addend.
    identity = _opaque_identity()

    def body(a_ref, b_ref, o_ref, acc_ref):
      partial = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
      )
      acc_ref[...] = acc_ref[...] + identity(partial).astype(jnp.float32)
      o_ref[...] = acc_ref[...]

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.float32)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_opaque_operand_with_a_shallow_narrowing_is_not_explained(self):
    # With the opaque value taken as narrowed float32 data, the kernel
    # narrows to bfloat16, deeper than the float16 of the reference.
    identity = _opaque_identity()

    def kernel(x, w):
      mixed = x.astype(jnp.float16).astype(jnp.float32) + identity(x)
      return jnp.dot(mixed, w, precision=jax.lax.Precision.HIGHEST)

    reference = functools.partial(_narrow_then_scale, narrow_dtype=jnp.float16)
    result = _precision_result(kernel, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_swap_in_program_order_with_uncertain_bounds_is_unknown(self):
    # The first kernel dot may see bfloat16 data where the reference keeps
    # float32. The second dot is the other way around. The sorted match
    # hides the first dot.
    highest = jax.lax.Precision.HIGHEST

    def kernel(x, w):
      maybe_narrow = jnp.where(
          x > 0, x, x.astype(jnp.bfloat16).astype(jnp.float32)
      )
      return jnp.dot(maybe_narrow, w, precision=highest) + jnp.dot(
          x, w, precision=highest
      )

    def reference(x, w):
      return jnp.dot(x, w, precision=highest) + jnp.dot(x, w)

    result = _precision_result(kernel, _f32_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  @parameterized.named_parameters(
      dict(testcase_name="upstream_narrowing", wide=False),
      dict(testcase_name="float64_to_float32", wide=True),
  )
  def test_narrowed_input_without_a_reference_is_unknown(self, wide):
    def kernel(x, w):
      if wide:
        data = x.astype(jnp.float32)
      else:
        data = x.astype(jnp.bfloat16).astype(jnp.float32) * 2
      return jnp.dot(
          data, w.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
      )

    dtype = jnp.float64 if wide else jnp.float32
    args = (
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
        jax.ShapeDtypeStruct((_COLS, _COLS), dtype),
    )
    with jax.enable_x64(wide):
      result = precision_lint.run(
          jaxpr_util.trace(kernel, args),
          findings.Scope(shapes=(), target="tpu7x"),
          is_tpu_target=True,
          reference_error="reference_trace_error:RuntimeError:boom",
      )
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  @parameterized.named_parameters(
      dict(
          testcase_name="bfloat16_sum",
          acc_dtype=jnp.bfloat16,
          expected=findings.Verdict.FINDING,
      ),
      dict(
          testcase_name="float32_sum",
          acc_dtype=jnp.float32,
          expected=findings.Verdict.BOUNDED_PASS,
      ),
  )
  def test_scaled_carried_sum(self, acc_dtype, expected):
    # The sum is rescaled after the add, as in an online softmax that keeps
    # its normalized output in the carried ref.
    def body(a_ref, b_ref, o_ref, acc_ref):
      acc = acc_ref[...]
      pv = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.float32
      ) + (acc * 0.5).astype(jnp.float32)
      acc_ref[...] = pv.astype(acc_dtype) * 2.0
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          grid=(_STEPS,),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), acc_dtype)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, expected, result)

  def test_carried_sum_times_a_dot_result_is_unknown(self):
    # The factor after the add is a dot result, so it is not a scale.
    def body(a_ref, b_ref, o_ref, acc_ref):
      partial = jnp.dot(
          a_ref[...], b_ref[...], preferred_element_type=jnp.bfloat16
      )
      acc_ref[...] = (acc_ref[...] + partial) * partial
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

    def kernel(a, b):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_COLS, _COLS), jnp.float32),
          grid=(_STEPS,),
          scratch_shapes=[pltpu.VMEM((_COLS, _COLS), jnp.bfloat16)],
      )(a, b)

    def reference(a, b):
      return jnp.dot(a, b, preferred_element_type=jnp.float32)

    result = _precision_result(kernel, _bf16_args(), reference)
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)

  def test_clean_kernel_skips_the_reference_walk(self):
    def kernel(x, w):
      return jnp.dot(x, w, preferred_element_type=jnp.float32)

    with mock.patch.object(
        precision_lint,
        "_low_precision_outputs",
        autospec=True,
        side_effect=AssertionError("reference walked"),
    ):
      result = _precision_result(kernel, _bf16_args(), kernel)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)


class PrecisionLintIndexAndPredicateTest(parameterized.TestCase):
  """A predicate or an index that reads the carry does not carry a sum."""

  @parameterized.named_parameters(
      dict(
          testcase_name="compare_predicate",
          step_value=lambda i, acc, xi, w: jnp.where(acc > 0, xi, -xi)
          + jnp.dot(xi, w),
      ),
      dict(
          testcase_name="cast_predicate",
          step_value=lambda i, acc, xi, w: jax.lax.select_n(
              acc.astype(jnp.int32), xi, -xi
          )
          + jnp.dot(xi, w),
      ),
      dict(
          testcase_name="dynamic_slice_index",
          step_value=lambda i, acc, xi, w: jax.lax.dynamic_slice_in_dim(
              xi, acc[0, 0].astype(jnp.int32), _ROWS
          )
          + jnp.dot(xi, w),
      ),
      dict(
          testcase_name="dynamic_update_slice_index",
          step_value=lambda i, acc, xi, w: jax.lax.dynamic_update_slice_in_dim(
              xi, xi[:1], acc[0, 0].astype(jnp.int32), axis=0
          )
          + jnp.dot(xi, w),
      ),
      dict(
          testcase_name="gather_index",
          step_value=lambda i, acc, xi, w: xi[acc[:, 0].astype(jnp.int32)]
          + jnp.dot(xi, w),
      ),
  )
  def test_carry_read_only_as_predicate_or_index_is_not_a_sum(self, step_value):
    result = _precision_result(
        _loop_sum_kernel(step_value), _loop_sum_args(), _f32_loop_sum_reference
    )
    rules = [f.rule for f in [*result.findings, *result.notes]]
    self.assertNotIn("low_precision_accumulation", rules, result)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS, result)

  @parameterized.named_parameters(
      dict(
          testcase_name="float32_carry",
          dtype=jnp.float32,
          expected=findings.Verdict.BOUNDED_PASS,
      ),
      dict(
          testcase_name="bfloat16_carry",
          dtype=jnp.bfloat16,
          expected=findings.Verdict.FINDING,
      ),
  )
  def test_opaque_select_predicate_does_not_hide_the_sum(self, dtype, expected):
    identity = _opaque_identity()

    def kernel(x, w):
      def body(i, acc):
        which = identity(x[i]).astype(jnp.int32)
        added = acc + jnp.dot(x[i], w, preferred_element_type=dtype)
        return jax.lax.select_n(which, added, acc)

      return jax.lax.fori_loop(
          0, _STEPS, body, jnp.zeros((_ROWS, _COLS), dtype)
      )

    result = _precision_result(
        kernel, _loop_sum_args(), _f32_loop_sum_reference
    )
    self.assertEqual(result.verdict, expected, result)


class OutputCollisionEdgeTest(parameterized.TestCase):

  def test_index_map_error_reason_keeps_the_message(self):
    x = jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32)
    with mock.patch.object(
        output_collision,
        "_eval_index_map",
        autospec=True,
        side_effect=ValueError("bad index map"),
    ):
      result = _collision_result(_copy_to_block_zero, (x,))
    self.assertEqual(result.verdict, findings.Verdict.UNKNOWN, result)
    self.assertTrue(
        any(
            "output0_index_map_eval_error:ValueError:bad index map" in r
            for r in result.reasons
        ),
        result.reasons,
    )

  def test_shared_block_on_parallel_axis_is_a_finding(self):
    args = (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),)
    result = _collision_result(_copy_to_block_zero, args)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_vmapped_axis_keeps_the_user_semantics(self):
    args = (jax.ShapeDtypeStruct((2, _ROWS * _STEPS, _COLS), jnp.float32),)
    result = _collision_result(jax.vmap(_copy_to_block_zero), args)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)
    witness = result.findings[0].witness
    self.assertEqual(witness["grid"], [2, _STEPS])
    self.assertEqual(witness["grid_point_a"][0], witness["grid_point_b"][0])
    self.assertEqual(witness["parallel_axes"], [0, 1])
    self.assertIn("differ on parallel axes [1] ", result.findings[0].message)

  def test_singleton_parallel_axes_pass_without_enumeration(self):
    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    def batch_one_kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
          grid=(1, _STEPS),
          in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i, j: (j, 0))],
          out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i, j: (0, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY)
          ),
      )(x)

    args = (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),)
    closed = jaxpr_util.trace(batch_one_kernel, args)
    scope = findings.Scope(shapes=(), target="tpu7x")
    # The grid has more points than the limit, but the parallel axis has
    # extent 1, so no collision is possible and nothing is enumerated.
    result = output_collision.run(
        closed, scope, is_tpu_target=True, enumeration_limit=2
    )
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertTrue(any("singleton_parallel_axes" in r for r in result.reasons))

  def test_scalar_output_written_on_a_parallel_axis_is_a_finding(self):
    def body(x_ref, o_ref):
      o_ref[...] = jnp.sum(x_ref[...])

    def kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((), jnp.float32),
          grid=(_STEPS,),
          in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0))],
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(x)

    args = (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),)
    result = _collision_result(kernel, args)
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_block_dims_allowlist_rejects_unknown_and_indirect(self):
    mapping = types.SimpleNamespace(
        block_shape=(None, 8, np.int32(16), pl.Blocked(4), pl.Squeezed())
    )
    self.assertTrue(output_collision._block_dims_supported(mapping))  # pylint: disable=protected-access
    for bad in (
        True,
        object(),
        pl.Element(4),
        pl.BoundedSlice(4),
    ):
      with self.subTest(block_dim=repr(bad)):
        bad_map = types.SimpleNamespace(block_shape=(8, bad))
        self.assertFalse(output_collision._block_dims_supported(bad_map))  # pylint: disable=protected-access
    indirect_cls = getattr(pl, "Indirect", None)
    if indirect_cls is not None:
      bad_map = types.SimpleNamespace(block_shape=(8, indirect_cls(4)))
      self.assertFalse(output_collision._block_dims_supported(bad_map))  # pylint: disable=protected-access

  @parameterized.named_parameters(
      dict(testcase_name="semaphore", space=pltpu.SEMAPHORE, expected=True),
      dict(
          testcase_name="semaphore_core",
          space="semaphore_mem@sc",
          expected=True,
      ),
      dict(testcase_name="any", space=pl.ANY, expected=True),
      dict(testcase_name="any_core", space="any@tc", expected=True),
      dict(testcase_name="vmem", space=pltpu.VMEM, expected=False),
      dict(testcase_name="smem", space=pltpu.SMEM, expected=False),
  )
  def test_unwindowed_memory_spaces(self, space, expected):
    mapping = types.SimpleNamespace(
        block_aval=types.SimpleNamespace(memory_space=space)
    )
    self.assertEqual(
        output_collision._is_any_memory_space(mapping), expected  # pylint: disable=protected-access
    )

  def test_semaphore_output_is_out_of_scope(self):
    # A semaphore output has the default index map (0, ...), which would look
    # like a collision on a parallel axis if it were windowed.
    mapping = types.SimpleNamespace(
        block_aval=types.SimpleNamespace(memory_space=pltpu.SEMAPHORE)
    )
    result = output_collision._static_output_result(  # pylint: disable=protected-access
        0, mapping, grid_rank=1, num_index_operands=0
    )
    self.assertIsNotNone(result)
    assert result is not None
    self.assertEqual(result.verdict, findings.Verdict.OUT_OF_SCOPE)

  def test_parallel_axes_supports_mapping_and_nested_dict_params(self):
    nested_mapping = types.MappingProxyType({
        "mosaic": types.MappingProxyType(
            {"dimension_semantics": ("parallel", "arbitrary")}
        )
    })
    eqn = types.SimpleNamespace(params={"compiler_params": nested_mapping})
    self.assertEqual(_parallel_axes_of(eqn, 2), [0])  # pylint: disable=protected-access
    direct_mapping = types.MappingProxyType(
        {"dimension_semantics": ("arbitrary", "parallel")}
    )
    eqn2 = types.SimpleNamespace(params={"compiler_params": direct_mapping})
    self.assertEqual(_parallel_axes_of(eqn2, 2), [1])  # pylint: disable=protected-access
    valid_extra = types.MappingProxyType({
        "dimension_semantics": (
            "core_parallel",
            "subcore_parallel",
            "sequential",
            None,
        )
    })
    eqn3 = types.SimpleNamespace(params={"compiler_params": valid_extra})
    self.assertEqual(_parallel_axes_of(eqn3, 4), [0, 1])  # pylint: disable=protected-access
    for bad_sem in (
        ("not_a_semantics",),
        ("non_parallel",),
        tuple("parallel"),
    ):
      with self.subTest(semantics=bad_sem):
        bad_eqn = types.SimpleNamespace(
            params={"compiler_params": {"dimension_semantics": bad_sem}}
        )
        self.assertIsNone(
            _parallel_axes_of(bad_eqn, len(bad_sem))  # pylint: disable=protected-access
        )

  def test_parallel_axes_rejects_string_and_mismatched_length(self):
    # pylint: disable=protected-access
    str_eqn = types.SimpleNamespace(
        params={"compiler_params": {"dimension_semantics": "parallel"}}
    )
    self.assertIsNone(_parallel_axes_of(str_eqn, 1))
    bytes_eqn = types.SimpleNamespace(
        params={"compiler_params": {"dimension_semantics": b"parallel"}}
    )
    self.assertIsNone(_parallel_axes_of(bytes_eqn, 1))
    short_eqn = types.SimpleNamespace(
        params={"compiler_params": {"dimension_semantics": (pltpu.ARBITRARY,)}}
    )
    self.assertIsNone(_parallel_axes_of(short_eqn, 2))
    # pylint: enable=protected-access

    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    def bad_semantics_kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
          grid=(2, 2),
          in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i, j: (0, 0))],
          out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i, j: (0, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.ARBITRARY,)
          ),
      )(x)

    res = _collision_result(
        bad_semantics_kernel,
        (jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),),
    )
    self.assertEqual(res.verdict, findings.Verdict.UNKNOWN)
    self.assertTrue(
        any("dimension_semantics_mismatch" in r for r in res.reasons)
    )

  def test_vmapped_axis_with_arbitrary_user_axis_passes(self):
    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    def seq_copy(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
          grid=(_STEPS,),
          in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i: (i, 0))],
          out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i: (0, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.ARBITRARY,)
          ),
      )(x)

    args = (jax.ShapeDtypeStruct((2, _ROWS * _STEPS, _COLS), jnp.float32),)
    result = _collision_result(jax.vmap(seq_copy), args)
    self.assertEqual(result.verdict, findings.Verdict.BOUNDED_PASS)

  def test_empty_large_grid_short_circuits_without_allocating(self):
    def body(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    def two_d_kernel(x):
      return pl.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((_ROWS, _COLS), x.dtype),
          grid=(1, 1),
          in_specs=[pl.BlockSpec((_ROWS, _COLS), lambda i, j: (0, 0))],
          out_specs=pl.BlockSpec((_ROWS, _COLS), lambda i, j: (0, 0)),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL)
          ),
      )(x)

    scope = findings.Scope(shapes=(), target="tpu7x")
    base_jaxpr = jaxpr_util.trace(
        two_d_kernel,
        (jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),),
    )
    site = jaxpr_util.pallas_calls(base_jaxpr)[0]
    base_gm = site.eqn.params["grid_mapping"]
    fake_gm = types.SimpleNamespace(
        grid=(0, 10**10),
        num_inputs=base_gm.num_inputs,
        num_outputs=base_gm.num_outputs,
        block_mappings=base_gm.block_mappings,
        num_index_operands=0,
        vmapped_dims=(),
    )
    fake_eqn = types.SimpleNamespace(
        primitive=site.eqn.primitive,
        params={**site.eqn.params, "grid_mapping": fake_gm},
    )
    fake_site = jaxpr_util.Site(eqn=fake_eqn, path=site.path, pallas_call=None)
    # pylint: disable=protected-access
    verdicts, found, reasons = output_collision._check_call(
        fake_site,
        scope,
        output_collision.DEFAULT_ENUMERATION_LIMIT,
        is_tpu_target=True,
    )
    # pylint: enable=protected-access
    self.assertEqual(verdicts, [findings.Verdict.BOUNDED_PASS])
    self.assertEmpty(found)
    self.assertTrue(any("empty_grid" in r for r in reasons))
    # Direct `_grid_points` also handles zero dims without allocating 10**10.
    self.assertEqual(
        output_collision._grid_points((0, 10**10)).shape, (0, 2)  # pylint: disable=protected-access
    )

  def test_negative_bool_dynamic_and_mesh_grids(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    base_jaxpr = jaxpr_util.trace(
        _copy_to_block_zero,
        (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),),
    )
    site = jaxpr_util.pallas_calls(base_jaxpr)[0]
    base_gm = site.eqn.params["grid_mapping"]

    for grid, expected_verdict, expected_tag in (
        ((-1, 4), findings.Verdict.UNKNOWN, "invalid_grid"),
        ((True, 2), findings.Verdict.UNKNOWN, "dynamic_grid"),
        (("n",), findings.Verdict.UNKNOWN, "dynamic_grid"),
    ):
      with self.subTest(grid=grid):
        fake_gm = types.SimpleNamespace(
            grid=grid,
            num_inputs=base_gm.num_inputs,
            num_outputs=base_gm.num_outputs,
            block_mappings=base_gm.block_mappings,
            num_index_operands=0,
            vmapped_dims=(),
        )
        fake_eqn = types.SimpleNamespace(
            primitive=site.eqn.primitive,
            params={**site.eqn.params, "grid_mapping": fake_gm},
        )
        fake_site = jaxpr_util.Site(
            eqn=fake_eqn, path=site.path, pallas_call=None
        )
        # pylint: disable=protected-access
        verdicts, _, reasons = output_collision._check_call(
            fake_site, scope, 16, is_tpu_target=True
        )
        # pylint: enable=protected-access
        self.assertEqual(verdicts, [expected_verdict])
        self.assertTrue(any(expected_tag in r for r in reasons))

    mesh_eqn = types.SimpleNamespace(
        primitive=site.eqn.primitive,
        params={**site.eqn.params, "mesh": object()},
    )
    mesh_site = jaxpr_util.Site(eqn=mesh_eqn, path=site.path, pallas_call=None)
    # pylint: disable=protected-access
    verdicts, _, reasons = output_collision._check_call(
        mesh_site, scope, 16, is_tpu_target=True
    )
    # pylint: enable=protected-access
    self.assertEqual(verdicts, [findings.Verdict.OUT_OF_SCOPE])
    self.assertTrue(any("mesh_pallas_call" in r for r in reasons))

  def test_non_tpu_target_without_semantics_is_out_of_scope(self):
    # Without `dimension_semantics`, only the TPU lowering runs the grid in
    # order. A GPU backend may run every axis in parallel.
    args = (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),)
    closed = jaxpr_util.trace(_copy_to_block_zero_no_semantics, args)
    gpu = output_collision.run(
        closed, findings.Scope(shapes=(), target="gpu"), is_tpu_target=False
    )
    self.assertEqual(gpu.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertTrue(
        any(
            "non_tpu_target_missing_dimension_semantics" in r
            for r in gpu.reasons
        ),
        gpu.reasons,
    )
    tpu = output_collision.run(
        closed, findings.Scope(shapes=(), target="tpu7x"), is_tpu_target=True
    )
    self.assertEqual(tpu.verdict, findings.Verdict.BOUNDED_PASS)
    self.assertTrue(any("no_parallel_axes" in r for r in tpu.reasons))
    report = api.check(
        _copy_to_block_zero_no_semantics,
        args,
        checks=[output_collision.CHECK],
        target="gpu",
    )
    (check,) = report.results
    self.assertEqual(check.verdict, findings.Verdict.OUT_OF_SCOPE)

  def test_non_tpu_target_with_explicit_semantics_is_checked(self):
    closed = jaxpr_util.trace(
        _copy_to_block_zero,
        (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),),
    )
    result = output_collision.run(
        closed, findings.Scope(shapes=(), target="cpu"), is_tpu_target=False
    )
    self.assertEqual(result.verdict, findings.Verdict.FINDING)

  def test_enumeration_limit_and_any_only_over_limit_out_of_scope(self):
    scope = findings.Scope(shapes=(), target="tpu7x")
    closed = jaxpr_util.trace(
        _copy_to_block_zero,
        (jax.ShapeDtypeStruct((_ROWS * _STEPS, _COLS), jnp.float32),),
    )
    over_limit = output_collision.run(
        closed, scope, is_tpu_target=True, enumeration_limit=2
    )
    self.assertEqual(over_limit.verdict, findings.Verdict.UNKNOWN)
    self.assertTrue(
        any(f"grid_size_{_STEPS}_over_limit" in r for r in over_limit.reasons)
    )

    def any_body(x_ref, o_ref):
      del x_ref, o_ref

    def any_kernel(x):
      return pl.pallas_call(
          any_body,
          out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
          grid=(16,),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=(pltpu.PARALLEL,)
          ),
      )(x)

    any_closed = jaxpr_util.trace(
        any_kernel, (jax.ShapeDtypeStruct((_ROWS, _COLS), jnp.float32),)
    )
    any_over_limit = output_collision.run(
        any_closed, scope, is_tpu_target=True, enumeration_limit=2
    )
    self.assertEqual(any_over_limit.verdict, findings.Verdict.OUT_OF_SCOPE)
    self.assertTrue(
        any("any_memory_space" in r for r in any_over_limit.reasons)
    )


if __name__ == "__main__":
  absltest.main()
