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
"""metamorphic: checks properties that relate two runs of the kernel.

Report only. Findings have severity WARNING. Each property check is a model of
floating-point rounding, not a proof.

Each property runs the kernel on the given inputs and on transformed inputs,
and compares the outputs. A property runs only when the check decides that it
applies. It decides from the reference jaxpr when a reference is given, else
from the kernel jaxpr. The walk does not enter `pallas_call` bodies, so without
a reference only plain JAX kernels can be decided. When the check cannot
decide, the property is OUT_OF_SCOPE.

  linearity_scaling
      The jaxpr shows that each output is homogeneous of integer degree d in
      input i: every path from input i goes through ops such as add of equal
      degrees, mul, div, dot_general, reductions and data movement. Scaling
      input i by 2^k must then scale each output by exactly 2^(k d), because
      scaling by a power of two commutes with rounding. Elements that are not
      zero or a normal number in either run are skipped.
  batch_permutation
      The jaxpr shows that axis 0 of the permuted inputs maps to one axis of
      each output and that no op mixes values along it: no reduction,
      contraction, cumulative op, slice or position mask along that axis.
      Permuting axis 0 of those inputs must permute the outputs the same way,
      within PERMUTATION_TOLERANCE_ULPS units of roundoff of the output dtype
      times max |output|.
  softmax_shift
      The jaxpr shows that adding a constant to input i leaves each output
      unchanged (like softmax) or adds the same constant to it (like
      logsumexp). For example x - max(x) cancels the shift, and exp, sum and
      log carry it as a common factor. A comparison or is_finite decides
      only on values that the shift rounding moves by at most a margin. Each
      op also carries a first-order bound of how far the shift rounding
      moves its value. An output whose bound is above the tolerance, such as
      (x - max(x)) * 1e5, is not checked. The kernel runs with SHIFT added
      to input i. An output that becomes inf or NaN, or that moves by more
      than the tolerance, is a finding.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import math
import time
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_eval
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_run

CHECK = "metamorphic"
LINEARITY = "linearity_scaling"
BATCH = "batch_permutation"
SHIFT_RULE = "softmax_shift"
SCALE_EXPONENT = 3
SHIFT = 100.0
PERMUTATION_SEED = 0
PERMUTATION_TOLERANCE_ULPS = 16.0
# Tolerance of the shift property: the shifted input loses about
# (SHIFT + max |x|) units of roundoff of the input dtype.
_SHIFT_INPUT_ULPS = 8.0
_SHIFT_OUTPUT_ULPS = 32.0
_MAX_RUNS_PER_PROPERTY = 2

# Marks a value that mixes the property: not homogeneous, not batch-wise, or
# not shift invariant.
_MIXED = "mixed"
# Shift states: independent of the input (`_CONST`), invariant, shifted by
# the constant, or multiplied by `exp(k * constant)` (`_Factor`).
# `_INVARIANT` and `_SHIFTED` are tight: the shift rounding moves them by at
# most the rule margin. Only exact ops (data movement, neg, abs, max, min,
# select) and one subtraction of two tight shifted values give tight values.
# Other ops, for example a product, a sum or exp, can amplify the rounding,
# so they give a `_Loose` state with a bound of the move. Only tight operands
# can decide a comparison or `is_finite`. The runner checks a loose output
# only if its bound fits in the tolerance.
_CONST = "C"
_INVARIANT = "I"
_SHIFTED = "S"
# Marks a planned output that the runner does not check: its shift rounding
# can grow past the tolerance.
_AMPLIFIED = "amplified"
# Bounds of the move of the tight states, in units of the rule margin.
# Rounding x + SHIFT moves x by at most u * (SHIFT + |x|), which is
# 1 / _SHIFT_INPUT_ULPS of the margin. A tight invariant is the difference of
# two tight shifted values: two input roundings, plus the rounding of the
# base-run subtraction, at most 2 u |x - max| <= 4 u max|x|. The last term is
# below half the margin.
_SHIFTED_INPUT_GAIN = 1.0 / _SHIFT_INPUT_ULPS
_TIGHT_INVARIANT_GAIN = 2.0 * _SHIFTED_INPUT_GAIN + 0.5
# Marks an unsafe degree `(_UNSAFE, d)` of the linearity rule.
_UNSAFE = "unsafe"
# A power of two that moves every nonzero finite float64 out of range:
# float64 magnitudes lie in [2^-1074, 2^1024).
_LDEXP_LIMIT = 4096
# Primitives whose result can underflow to an exact zero from nonzero inputs.
_UNDERFLOW_PRIMITIVES = frozenset({
    "add",
    "sub",
    "mul",
    "div",
    "integer_pow",
    "square",
    "dot_general",
    "exp",
})
# Primitives that add up terms: a contraction or a sum along axes.
_SUM_PRIMITIVES = frozenset({"dot_general", "reduce_sum", "cumsum"})

# exp(x) overflows float64 above about 709.
_MAX_EXP_ARGUMENT = 700.0
# Units of roundoff of one rounding, for ops that XLA does not round
# correctly. Measured on CPU: exp up to 1.41 u, log up to 2.0 u.
_ROUNDING_UNITS = types.MappingProxyType({"exp": 2.0, "log": 2.5})
# Primitives whose result rounds, so a subnormal result can flush to zero.
_ROUNDING_PRIMITIVES = frozenset({
    "add",
    "sub",
    "mul",
    "div",
    "dot_general",
    "reduce_sum",
    "cumsum",
    "exp",
    "log",
})

_DISCONTINUOUS = frozenset({"floor", "ceil", "round", "rem"})
_ELEMENTWISE = (
    frozenset({
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "max",
        "min",
        "neg",
        "sign",
        "is_finite",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log1p",
        "tanh",
        "logistic",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "asinh",
        "acosh",
        "atanh",
        "sqrt",
        "rsqrt",
        "cbrt",
        "integer_pow",
        "square",
        "abs",
        "erf",
        "erfc",
        "erf_inv",
        "lgamma",
        "digamma",
        "select_n",
        "clamp",
        "and",
        "or",
        "not",
        "xor",
        "convert_element_type",
        "reduce_precision",
        "copy",
        "copy_p",
        "stop_gradient",
        "nextafter",
        "shift_left",
        "shift_right_logical",
        "shift_right_arithmetic",
        "population_count",
    })
    | jaxpr_eval.COMPARISON_PRIMITIVES
    | _DISCONTINUOUS
)
# Reduction and cumulative ops that are neither homogeneous nor
# shift-preserving.
_NONLINEAR_REDUCTIONS = frozenset({"reduce_prod", "cumprod", "cumlogsumexp"})
# Ops whose result has the degree, batch axis or shift state of operand 0.
_FOLLOWS_OPERAND = frozenset({
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "slice",
    "rev",
    "copy",
    "copy_p",
    "reduce_precision",
    "stop_gradient",
})
_REDUCTIONS = frozenset({
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "reduce_prod",
    "reduce_and",
    "reduce_or",
    "argmax",
    "argmin",
})
_CUMULATIVE = frozenset(
    {"cumsum", "cummax", "cummin", "cumprod", "cumlogsumexp"}
)


def _all_zero(value: Any) -> bool:
  return not np.any(np.asarray(value))


def _is_identity(name: str, value: Any) -> bool:
  """True if `value` is all -inf for `max`, or all +inf for `min`."""
  if name not in ("max", "min") or not kernel_run.is_float(np.asarray(value)):
    return False
  array = kernel_run.as_float64(value)
  return bool(np.all(array == (-np.inf if name == "max" else np.inf)))


# Degree of homogeneity -------------------------------------------------------


def _same_degree(
    states: Sequence[Any], values: Sequence[Any], name: str = ""
) -> int | None:
  """The common degree of operands, ignoring constant zeros, or None.

  Args:
    states: The operand degrees.
    values: The operand values.
    name: The primitive. For `max` and `min`, a constant identity element (-inf
      or +inf) is ignored too.

  Returns:
    The common degree, 0 if every operand is ignored, or None if the operands
    that are not ignored have different degrees.
  """
  degrees = {
      s
      for s, v in zip(states, values)
      if not (s == 0 and (_all_zero(v) or _is_identity(name, v)))
  }
  if not degrees:
    return 0
  return degrees.pop() if len(degrees) == 1 else None


def _float_info(value: Any) -> Any:
  """Returns `jnp.finfo` of a float value's dtype after canonicalization."""
  return jnp.finfo(jax.dtypes.canonicalize_dtype(value.dtype))


def _unit_roundoff(value: Any) -> float:
  """Returns the unit roundoff of a float value's canonical dtype."""
  return kernel_run.unit_roundoff(jax.dtypes.canonicalize_dtype(value.dtype))


def _summed_axes(
    eqn: Any, shape: Sequence[int]
) -> tuple[tuple[int, ...], int] | None:
  """Returns the summed axes of the first operand and the number of terms.

  Args:
    eqn: The equation.
    shape: The shape of its first operand.

  Returns:
    The contracted axes of the lhs of a `dot_general`, the axes of a
    `reduce_sum` or the axis of a `cumsum`, and the number of terms in each
    sum. None for other equations.
  """
  name = eqn.primitive.name
  if name == "dot_general":
    (lhs_contract, _), _ = eqn.params["dimension_numbers"]
    axes = tuple(int(d) for d in lhs_contract)
  elif name == "reduce_sum":
    axes = tuple(int(a) for a in eqn.params["axes"])
  elif name == "cumsum":
    axes = (int(eqn.params["axis"]),)
  else:
    return None
  return axes, math.prod(int(shape[a]) for a in axes)


def _finfo_narrows(source: Any, target: Any, *, exponent_only: bool) -> bool:
  """Returns whether `target` is coarser than `source`.

  A narrower exponent range rounds small values to subnormals or zero, and
  large values to infinity. Fewer mantissa bits round every value.

  Args:
    source: The `jnp.finfo` of the operand.
    target: The `jnp.finfo` of the result.
    exponent_only: Check only the exponent range, not the mantissa bits.

  Returns:
    True if `target` has a narrower exponent range or, unless
    `exponent_only`, fewer mantissa bits than `source`.
  """
  if target.minexp > source.minexp or target.maxexp < source.maxexp:
    return True
  return not exponent_only and target.nmant < source.nmant


def _hidden_cast_narrows(
    source: Any, target: Any, *, exponent_only: bool
) -> bool:
  """Returns whether a cast that has no result value may be coarser.

  A visible cast is safe with `exponent_only`, because the check tests its
  rounded result against the range of the result type. A cast inside a
  `dot_general` or a `mul` has no result to test. bfloat16 has the exponent
  range of float32 but a smaller largest value, so such a cast can round a
  finite float32 value to infinity.

  Args:
    source: The `jnp.finfo` of the operand.
    target: The `jnp.finfo` of the type that the operation casts to.
    exponent_only: Check only the range, not the mantissa bits.

  Returns:
    True if `_finfo_narrows` is True, or if the largest finite value of
    `target` is below that of `source`.
  """
  if float(target.max) < float(source.max):
    return True
  return _finfo_narrows(source, target, exponent_only=exponent_only)


def _cast_narrows(
    eqn: Any, value: Any, out_value: Any, *, exponent_only: bool
) -> bool:
  """Returns whether a cast or `reduce_precision` rounds to a coarser format.

  Args:
    eqn: The equation.
    value: Its operand.
    out_value: Its result.
    exponent_only: Check only the exponent range, not the mantissa bits.

  Returns:
    True for a float-to-float `convert_element_type` or `reduce_precision`
    that keeps a narrower exponent range or, unless `exponent_only`, fewer
    mantissa bits than its operand.
  """
  name = eqn.primitive.name
  if name not in ("convert_element_type", "reduce_precision"):
    return False
  if not (kernel_run.is_float(value) and kernel_run.is_float(out_value)):
    return False
  source = _float_info(value)
  if name == "reduce_precision":
    if int(eqn.params["exponent_bits"]) < source.nexp:
      return True
    return not exponent_only and int(eqn.params["mantissa_bits"]) < source.nmant
  return _finfo_narrows(
      source, _float_info(out_value), exponent_only=exponent_only
  )


def _dot_algorithm_narrows(
    eqn: Any,
    values: Sequence[Any],
    varies: Sequence[bool],
    *,
    exponent_only: bool,
) -> bool:
  """True if an explicit dot algorithm may compute in a coarser type.

  On the CPU, JAX casts each operand of a `dot_general` with an explicit
  `DotAlgorithm` or `DotAlgorithmPreset` to a type that the algorithm
  supports, and accumulates in the accumulation type of the algorithm.

  Args:
    eqn: A `dot_general` equation.
    values: Its operands.
    varies: For each operand, whether it depends on the transformed input.
    exponent_only: Check only the exponent range, not the mantissa bits.

  Returns:
    True if an operand or accumulation type of the algorithm is narrower
    than a varying float operand, if the type is not a real float type, or
    if the algorithm splits operands into parts or uses TF32. False without
    an explicit algorithm. A preset that allows several operand types, such
    as `BF16_BF16_F32` with bfloat16 or float32 storage, counts as casting
    to its first type: a backend may compute in that type.
  """
  precision = eqn.params.get("precision")
  if isinstance(precision, jax.lax.DotAlgorithm):
    split = (
        getattr(precision, "lhs_component_count", 1) != 1
        or getattr(precision, "rhs_component_count", 1) != 1
        or getattr(precision, "num_primitive_operations", 1) != 1
    )
    casts = [
        precision.lhs_precision_type,
        precision.rhs_precision_type,
        precision.accumulation_type,
    ]
  elif (
      isinstance(precision, jax.lax.DotAlgorithmPreset)
      and precision != jax.lax.DotAlgorithmPreset.DEFAULT
  ):
    split = "TF32" in precision.name or "_X" in precision.name
    supported = (precision.supported_lhs_types, precision.supported_rhs_types)
    casts: list[Any] = []
    for value, allowed in zip(values[:2], supported):
      if allowed:
        casts.append(allowed[0])
      else:
        casts.append(jax.dtypes.canonicalize_dtype(np.asarray(value).dtype))
    casts.append(precision.accumulation_type)
  else:
    return False
  if split:
    return True
  for value, vary in zip(values[:2], varies[:2]):
    if not vary or not kernel_run.is_float(value):
      continue
    source = _float_info(value)
    for dtype in casts:
      if dtype is None:
        continue
      if not kernel_run.is_float_dtype(dtype):
        return True
      if _hidden_cast_narrows(
          source, jnp.finfo(dtype), exponent_only=exponent_only
      ):
        return True
  return False


def _dot_accumulation_narrows(
    eqn: Any, out: Any, *, exponent_only: bool
) -> bool:
  """True if an explicit dot algorithm accumulates in a type below `out`.

  The CPU lowering computes the dot in the accumulation type and converts
  the result to the output type afterward, so a float32 result can carry
  the range and rounding of a float16 accumulation.

  Args:
    eqn: A `dot_general` equation.
    out: Its result.
    exponent_only: Check only the exponent range, not the mantissa bits.

  Returns:
    True if the result is a float and the accumulation type is not a real
    float type or is narrower than the result. False without an explicit
    algorithm or accumulation type.
  """
  precision = eqn.params.get("precision")
  if not isinstance(
      precision, (jax.lax.DotAlgorithm, jax.lax.DotAlgorithmPreset)
  ):
    return False
  accumulation = getattr(precision, "accumulation_type", None)
  if accumulation is None or not kernel_run.is_float(out):
    return False
  if not kernel_run.is_float_dtype(accumulation):
    return True
  return _hidden_cast_narrows(
      _float_info(out), jnp.finfo(accumulation), exponent_only=exponent_only
  )


def _dot_narrows(
    eqn: Any,
    values: Sequence[Any],
    out_values: Sequence[Any],
    varies: Sequence[bool],
    *,
    exponent_only: bool,
) -> bool:
  """Returns whether a product result is coarser than a varying operand.

  Used for `dot_general` and for `mul` with an explicit `out_dtype`, which
  casts both operands to the output type before the product.

  Args:
    eqn: The `dot_general` or `mul` equation.
    values: The operands.
    out_values: The results.
    varies: For each operand, whether it depends on the transformed input.
    exponent_only: Check only the exponent range, not the mantissa bits.

  Returns:
    True if the result has a narrower range (or, unless `exponent_only`,
    fewer mantissa bits) than a varying float operand, if the result is not
    a float, or if an explicit dot algorithm computes or
    accumulates in a narrower type (see `_dot_algorithm_narrows` and
    `_dot_accumulation_narrows`).
  """
  if _dot_algorithm_narrows(eqn, values, varies, exponent_only=exponent_only):
    return True
  out = out_values[0]
  if any(varies[:2]) and _dot_accumulation_narrows(
      eqn, out, exponent_only=exponent_only
  ):
    return True
  target = None
  for value, vary in zip(values[:2], varies[:2]):
    if not vary or not kernel_run.is_float(value):
      continue
    if not kernel_run.is_float(out):
      return True
    if target is None:
      target = _float_info(out)
    if _hidden_cast_narrows(
        _float_info(value), target, exponent_only=exponent_only
    ):
      return True
  return False


def _degree_value_is_safe(value: Any, degree: int) -> bool:
  """True if a value of `degree` stays finite and normal in both runs.

  The base run uses the given inputs. The scaled run multiplies the value by
  2^(SCALE_EXPONENT * degree). A subnormal, infinite or NaN element in either
  run rounds differently, so the value is not exactly homogeneous.

  Args:
    value: A value computed from the scaled input.
    degree: Its degree.

  Returns:
    True if the value is not a float, or if every nonzero element is normal
    and finite in both runs.
  """
  if not kernel_run.is_float(value):
    return True
  arr = kernel_run.as_float64(value)
  if not np.all(np.isfinite(arr)):
    return False
  magnitude = np.abs(arr)
  nonzero = magnitude[magnitude > 0.0]
  if not nonzero.size:
    return True
  info = _float_info(value)
  low = float(nonzero.min())
  high = float(nonzero.max())
  tiny = float(info.tiny)
  top = float(info.max)
  shift = SCALE_EXPONENT * degree
  # A value of exactly tiny can be an exact value below tiny that rounded up
  # on the coarser subnormal grid. The other run rounds it on a finer grid,
  # so the smaller of the two runs must stay above tiny.
  base_low = _scaled_compare(low, 0, tiny)
  scaled_low = _scaled_compare(low, shift, tiny)
  return (
      (base_low > 0 if degree > 0 else base_low >= 0)
      and _scaled_compare(high, 0, top) <= 0
      and (scaled_low > 0 if degree < 0 else scaled_low >= 0)
      and _scaled_compare(high, shift, top) <= 0
  )


def _scaled_compare(x: float, shift: int, bound: float) -> int:
  """Compares `x * 2**shift` with `bound` exactly, without overflow.

  `math.frexp` splits each number into a mantissa in [0.5, 1) and an integer
  exponent, so the comparison is exact for every finite float64, also near
  the float64 range limits where `math.log2` rounds.

  Args:
    x: A positive finite number.
    shift: An integer power of two to scale `x` by.
    bound: A positive finite number.

  Returns:
    -1, 0 or 1 if `x * 2**shift` is less than, equal to or greater than
    `bound`.
  """
  mantissa, exponent = math.frexp(x)
  bound_mantissa, bound_exponent = math.frexp(bound)
  lhs = (exponent + shift, mantissa)
  rhs = (bound_exponent, bound_mantissa)
  return (lhs > rhs) - (lhs < rhs)


def _min_nonzero(value: np.ndarray) -> float:
  """Returns the smallest nonzero magnitude in `value`, or 0 if none."""
  magnitude = np.abs(value)
  nonzero = magnitude[magnitude > 0.0]
  return float(nonzero.min()) if nonzero.size else 0.0


def _dot_products_may_underflow(
    values: Sequence[Any], out_values: Sequence[Any]
) -> bool:
  """True if a `dot_general` product may leave the normal range.

  A product below the normal range rounds with less precision, or flushes
  to zero, so a sum of such products is not exact.

  Args:
    values: The operands.
    out_values: The results.

  Returns:
    True if the product of the smallest nonzero operand magnitudes is below
    the normal range of the float result.
  """
  if not kernel_run.is_float(out_values[0]):
    return False
  min_a = _min_nonzero(kernel_run.as_float64(values[0]))
  min_b = _min_nonzero(kernel_run.as_float64(values[1]))
  if not (0.0 < min_a < math.inf and 0.0 < min_b < math.inf):
    return False
  mantissa_a, exponent_a = math.frexp(min_a)
  mantissa_b, exponent_b = math.frexp(min_b)
  tiny = float(_float_info(out_values[0]).tiny)
  return (
      _scaled_compare(mantissa_a * mantissa_b, exponent_a + exponent_b, tiny)
      < 0
  )


def _underflows_to_zero(
    name: str, values: Sequence[Any], out_values: Sequence[Any]
) -> bool:
  """True if a product-like op of nonzero inputs may give an exact zero.

  A zero from an underflow in one run can be a normal value in the other run,
  so the result is not exactly scaled or shifted.

  Args:
    name: The primitive name.
    values: The operands.
    out_values: The results.

  Returns:
    For `add` and `sub`, True if a result element is zero while the exact
    finite sum or difference of its operands is not: a subnormal result that
    the hardware flushed to zero. For `mul` and `div`, True if a result
    element is zero while its operands
    are nonzero (and finite for the divisor). For `integer_pow` and `square`,
    True if a result element is zero while its finite operand is nonzero. For
    `exp`, True if a result element is zero while its operand is finite: exp
    is never zero, so the result underflowed. For
    `dot_general`, True if a result element is zero and the product of the
    smallest nonzero operand magnitudes is below the normal range of the
    result, so a product may have underflowed. Exact cancellation of normal
    products is not flagged. False for other primitives.
  """
  if name not in _UNDERFLOW_PRIMITIVES or not kernel_run.is_float(
      out_values[0]
  ):
    return False
  out = kernel_run.as_float64(out_values[0])
  if not np.any(out == 0.0):
    return False
  a = kernel_run.as_float64(values[0])
  if name in ("integer_pow", "square"):
    return bool(np.any((out == 0.0) & (a != 0.0) & np.isfinite(a)))
  if name == "exp":
    return bool(np.any((out == 0.0) & np.isfinite(a)))
  if name == "dot_general":
    return _dot_products_may_underflow(values, out_values)
  b = kernel_run.as_float64(values[1])
  a = np.broadcast_to(a, out.shape)
  b = np.broadcast_to(b, out.shape)
  if name in ("add", "sub"):
    # Float64 holds the exact sign of a float32 sum: it is zero only if the
    # exact sum is zero.
    with np.errstate(invalid="ignore"):
      exact = a + b if name == "add" else a - b
    return bool(np.any((out == 0.0) & (exact != 0.0) & np.isfinite(exact)))
  b_ok = (b != 0.0) if name == "mul" else np.isfinite(b)
  return bool(np.any((out == 0.0) & (a != 0.0) & b_ok))


def _accumulation_may_overflow(
    eqn: Any,
    values: Sequence[Any],
    out_values: Sequence[Any],
    scale_exponent: int,
    scale_mantissa: float = 1.0,
) -> bool:
  """True if a partial sum of a contraction or a sum may overflow when scaled.

  A sum such as `1e38 - 1e38` is finite, but the same terms scaled by 2^3
  overflow to inf and give NaN. The output check sees only the final sum, so
  this check bounds every product and partial sum by the number of terms
  times the largest terms.

  Args:
    eqn: The equation.
    values: Its operands.
    out_values: Its results.
    scale_exponent: The integer power of two of the scale of the other run.
    scale_mantissa: A positive factor of the scale, for a scale that is not a
      power of two.

  Returns:
    True for a `dot_general`, `reduce_sum` or `cumsum` with a float result,
    if an operand is not finite or if the bound times
    `scale_mantissa * 2**scale_exponent` is above the largest finite value of
    the result dtype. False for other equations.
  """
  if not kernel_run.is_float(out_values[0]):
    return False
  summed = _summed_axes(eqn, np.shape(values[0]))
  if summed is None:
    return False
  _, count = summed
  operands = values[:2] if eqn.primitive.name == "dot_general" else values[:1]
  factors = [float(count)]
  for operand in operands:
    magnitude = np.abs(kernel_run.as_float64(operand))
    if not np.all(np.isfinite(magnitude)):
      return True
    factors.append(float(magnitude.max()) if magnitude.size else 0.0)
  if min(factors) == 0.0:
    return False
  # Multiply mantissas and add exponents, so the bound cannot overflow.
  mantissa, exponent = scale_mantissa, scale_exponent
  for factor in factors:
    factor_mantissa, factor_exponent = math.frexp(factor)
    mantissa *= factor_mantissa
    exponent += factor_exponent
  top = float(_float_info(out_values[0]).max)
  return _scaled_compare(mantissa, exponent, top) > 0


def _finite_operand_lanes(
    values: Sequence[Any], shape: tuple[int, ...]
) -> np.ndarray | None:
  """Returns, for each result element, whether every float operand is finite.

  Args:
    values: The operands of an elementwise equation.
    shape: The shape of its result.

  Returns:
    A boolean array of `shape`, or None if an operand does not broadcast to
    `shape`.
  """
  lanes = np.ones(shape, dtype=bool)
  for value in values:
    if not kernel_run.is_float(value):
      continue
    finite = np.isfinite(kernel_run.as_float64(value))
    try:
      lanes &= np.broadcast_to(finite, shape)
    except ValueError:
      return None
  return lanes


def _has_subnormal(value: Any) -> bool:
  """True if a float value has a nonzero element below the normal range."""
  if not kernel_run.is_float(value):
    return False
  magnitude = np.abs(kernel_run.as_float64(value))
  info = _float_info(value)
  return bool(np.any((magnitude > 0.0) & (magnitude < float(info.tiny))))


def _half(degree: int) -> int | None:
  return degree // 2 if degree % 2 == 0 else None


def _spacing_exponent(value: Any) -> int | None:
  """Returns the exponent of the float spacing at the smallest |element|.

  Every element of `value` is a whole multiple of this power of two.

  Args:
    value: An operand.

  Returns:
    e such that 2^e is the spacing of the dtype at the smallest nonzero
    finite magnitude, 0 for an integer or bool value with a nonzero element,
    or None if no element is nonzero and finite.
  """
  if not kernel_run.is_float(value):
    return 0 if np.any(np.asarray(value)) else None
  magnitude = np.abs(kernel_run.as_float64(value))
  finite = magnitude[np.isfinite(magnitude) & (magnitude > 0.0)]
  if not finite.size:
    return None
  info = _float_info(value)
  _, exponent = math.frexp(float(finite.min()))
  return max(exponent - 1, int(info.minexp)) - int(info.nmant)


def _sum_may_reach_subnormal(
    eqn: Any,
    values: Sequence[Any],
    out_values: Sequence[Any],
    scale_exponent: int,
) -> bool:
  """True if a product or partial sum of a sum may be subnormal in one run.

  Each operand element is a multiple of the spacing 2^e at its smallest
  nonzero magnitude. So each product of a `dot_general` is a multiple of
  2^(e_lhs + e_rhs), and each partial sum, rounded or not, is a multiple of
  the same power of two. A nonzero product or partial sum is at least that
  large. If that bound is below the normal range in a run, a partial sum can
  be subnormal there. It then rounds on a coarser grid (for example in a
  fused multiply-add), or flushes to zero, in that run only. The output
  does not show this, so an output check cannot catch it.

  Args:
    eqn: The equation.
    values: Its operands in the base run.
    out_values: Its results.
    scale_exponent: The integer power of two of the scale of the other run.

  Returns:
    True for a `dot_general`, `reduce_sum` or `cumsum` with a float result,
    if the bound in the base run or in the scaled run is below the smallest
    normal value of the result dtype. False for other equations, and if an
    operand has no nonzero finite element.
  """
  name = eqn.primitive.name
  if name not in _SUM_PRIMITIVES:
    return False
  if not kernel_run.is_float(out_values[0]):
    return False
  operands = values[:2] if name == "dot_general" else values[:1]
  exponent = min(0, scale_exponent)
  for operand in operands:
    spacing = _spacing_exponent(operand)
    if spacing is None:
      return False
    exponent += spacing
  return exponent < int(_float_info(out_values[0]).minexp)


def _inverse_power_is_normal(
    eqn: Any, values: Sequence[Any], degree: int
) -> bool:
  """True if x^|y| of an `integer_pow` with y < 0 stays normal in both runs.

  JAX computes x^y for y < 0 as 1 / x^|y|. The power x^|y| can be subnormal
  or overflow while its reciprocal, the output, is normal. For y > 0, each
  partial power lies between |x| and |x^y|, and the operand and output
  checks bound both of them.

  Args:
    eqn: An `integer_pow` equation.
    values: Its operand.
    degree: The degree of its result.

  Returns:
    True if y > 0, or if every nonzero |x|^|y| is at least twice the
    smallest normal value and at most half the largest finite value of the
    dtype in both runs. The factor 2 covers the rounding of the partial
    powers, which stays below a factor e^0.25 when |y| u <= 0.25.
  """
  y = int(eqn.params["y"])
  value = values[0]
  if y >= 0 or not kernel_run.is_float(value):
    return True
  magnitude = np.abs(kernel_run.as_float64(value))
  nonzero = magnitude[magnitude > 0.0]
  if not nonzero.size:
    return True
  if -y * _unit_roundoff(value) > 0.25:
    return False
  with np.errstate(over="ignore", under="ignore"):
    low = float(np.power(nonzero.min(), -y))
    high = float(np.power(nonzero.max(), -y))
  if not 0.0 < low <= high < math.inf:
    return False
  info = _float_info(value)
  tiny = 2.0 * float(info.tiny)
  top = 0.5 * float(info.max)
  # The power has the degree -degree, so the scaled run scales it by
  # 2^(-SCALE_EXPONENT * degree).
  return all(
      _scaled_compare(low, shift, tiny) >= 0
      and _scaled_compare(high, shift, top) <= 0
      for shift in (0, -SCALE_EXPONENT * degree)
  )


class _DegreeRule:
  """`jaxpr_eval` rule: the degree of homogeneity in one input, or None.

  A degree `d` whose value leaves the finite normal range in the base or the
  scaled run, or whose partial sums may overflow, becomes `(_UNSAFE, d)`. An
  equation that reads such a value has no degree. `_Decider.decide` turns an
  unsafe degree of an output back into `d`, because `_compare_linearity`
  judges outputs element by element. An equation with a hidden intermediate
  that may leave the normal range in one run has no degree, because its
  output does not show the error.
  """

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    count = len(out_values)
    if any(kernel_run.is_complex(v) for v in (*in_values, *out_values)):
      return [None] * count
    if all(s == 0 for s in in_states):
      return [0] * count
    if any(s is None or isinstance(s, tuple) for s in in_states):
      return [None] * count
    degree = self._degree(eqn, in_values, out_values, in_states)
    # A hidden intermediate result can leave the normal range in one run
    # while the output stays normal: a product or partial sum of a sum, or
    # the power x^|y| of `integer_pow` with y < 0. It then rounds or flushes
    # in that run only. An element check of the output cannot see that, so
    # the value has no degree, also as an output.
    if degree and (
        _sum_may_reach_subnormal(
            eqn, in_values, out_values, SCALE_EXPONENT * degree
        )
        or (
            eqn.primitive.name == "integer_pow"
            and not _inverse_power_is_normal(eqn, in_values, degree)
        )
    ):
      return [None] * count
    if degree and (
        not all(_degree_value_is_safe(v, degree) for v in out_values)
        or _underflows_to_zero(eqn.primitive.name, in_values, out_values)
        # A sum can cancel to a finite value, while a kernel that adds its
        # terms in another order overflows a partial sum. Check the base
        # run, and also the scaled run for a scale up.
        or _accumulation_may_overflow(
            eqn, in_values, out_values, max(0, SCALE_EXPONENT * degree)
        )
    ):
      degree = (_UNSAFE, degree)
    return [degree] * count

  def _degree(
      self,
      eqn: Any,
      values: Sequence[Any],
      out_values: Sequence[Any],
      states: Sequence[Any],
  ) -> Any:
    """Returns the degree of one equation whose inputs have degrees."""
    name = eqn.primitive.name
    if name in (
        "convert_element_type",
        "reduce_precision",
    ) and _cast_narrows(eqn, values[0], out_values[0], exponent_only=True):
      return None
    if name == "dot_general" and _dot_narrows(
        eqn, values, out_values, [s != 0 for s in states], exponent_only=True
    ):
      return None
    if (
        name == "mul"
        and eqn.params.get("out_dtype") is not None
        and _dot_narrows(
            eqn,
            values,
            out_values,
            [s != 0 for s in states],
            exponent_only=True,
        )
    ):
      # Same as a narrowing `convert_element_type` of the operands.
      return None
    if name in ("add", "sub", "max", "min", "clamp", "concatenate"):
      return _same_degree(states, values, name)
    if name == "select_n":
      if states[0] != 0:
        return None
      return _same_degree(states[1:], values[1:])
    if name in ("mul", "dot_general"):
      return states[0] + states[1]
    if name == "div":
      return states[0] - states[1]
    if (
        name in ("neg", "abs")
        or name in _FOLLOWS_OPERAND
        or name in (
            "reduce_sum",
            "reduce_max",
            "reduce_min",
            "cumsum",
            "cummax",
            "cummin",
            "dynamic_slice",
        )
    ):
      return states[0] if all(s == 0 for s in states[1:]) else None
    if name == "gather":
      fill_value = eqn.params.get("fill_value")
      if fill_value is not None and not _all_zero(fill_value):
        return None
      return states[0] if all(s == 0 for s in states[1:]) else None
    if name == "convert_element_type":
      return states[0] if kernel_run.is_float(out_values[0]) else None
    if name == "pad":
      if states[1] != 0 or not _all_zero(values[1]):
        return None
      return states[0]
    if name == "integer_pow":
      return states[0] * int(eqn.params["y"])
    if name == "square":
      return 2 * states[0]
    if name == "sqrt":
      return _half(states[0])
    if name == "rsqrt":
      half = _half(states[0])
      return None if half is None else -half
    if name in jaxpr_eval.COMPARISON_PRIMITIVES:
      return 0 if _same_degree(states, values) is not None else None
    if name == "sign":
      return 0
    if name in _NONLINEAR_REDUCTIONS or name in _ELEMENTWISE:
      return None
    raise jaxpr_eval.UndecidedError(f"primitive:{name}")


# Batch axis ------------------------------------------------------------------


def _constant_along(value: Any, axis: int) -> bool:
  """True if `value` does not change along `axis` (or is a scalar)."""
  array = np.asarray(value)
  if array.ndim == 0:
    return True
  if axis >= array.ndim:
    return False
  if array.shape[axis] <= 1:
    return True
  if kernel_run.is_float(array):
    array = kernel_run.as_float64(array)
  first = np.take(array, [0], axis=axis)
  same = array == first
  if array.dtype == np.float64:
    # +0 and -0 compare equal, but 1 / x and atan2 tell them apart.
    same &= np.signbit(array) == np.signbit(first)
    same |= np.isnan(array) & np.isnan(first)
  return bool(np.all(same))


def _reshape_axis(old: Sequence[int], new: Sequence[int], axis: int) -> Any:
  """Returns the axis of `new` that keeps axis `axis` of `old`, or mixed.

  The axis is kept when a reshape from shape `old` to shape `new` has a
  dimension of the same size whose leading dimensions hold the same number of
  elements as the leading dimensions of `axis` in `old`.

  Args:
    old: The shape before the reshape.
    new: The shape after the reshape.
    axis: The batch axis in `old`.
  """
  prefix = int(np.prod(old[:axis]))
  product = 1
  for j, size in enumerate(new):
    if product == prefix and size == old[axis]:
      return j
    product *= size
  return _MIXED


def _dot_axis(dims: Any, lhs: Any, rhs: Any, ndims: tuple[int, int]) -> Any:
  """Returns the output batch axis of a dot_general, or mixed."""
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dims
  lhs_batch, rhs_batch = list(lhs_batch), list(rhs_batch)
  lhs_free = [
      i for i in range(ndims[0]) if i not in lhs_contract and i not in lhs_batch
  ]
  rhs_free = [
      i for i in range(ndims[1]) if i not in rhs_contract and i not in rhs_batch
  ]
  if lhs is not None and rhs is not None:
    if (
        lhs in lhs_batch
        and rhs in rhs_batch
        and lhs_batch.index(lhs) == rhs_batch.index(rhs)
    ):
      return lhs_batch.index(lhs)
    return _MIXED
  if lhs is not None:
    if lhs not in lhs_free:
      return _MIXED
    return len(lhs_batch) + lhs_free.index(lhs)
  if rhs not in rhs_free:
    return _MIXED
  return len(lhs_batch) + len(lhs_free) + rhs_free.index(rhs)


class _BatchRule:
  """`jaxpr_eval` rule: the axis that carries the batch, None, or mixed."""

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    count = len(out_values)
    if any(kernel_run.is_complex(v) for v in (*in_values, *out_values)):
      return [_MIXED] * count
    if any(isinstance(s, str) for s in in_states):
      return [_MIXED] * count
    if all(s is None for s in in_states):
      return [None] * count
    return [self._axis(eqn, in_values, in_states)] * count

  def _elementwise(
      self, values: Sequence[Any], states: Sequence[Any], skip: int = -1
  ) -> Any:
    """Returns the batch axis of an elementwise op, or mixed."""
    axes = {s for s in states if s is not None}
    if len(axes) != 1:
      return _MIXED
    axis = axes.pop()
    if axis == skip:
      return _MIXED
    for value, state in zip(values, states):
      if state is None and not _constant_along(value, axis):
        return _MIXED
    return axis

  def _axis(
      self, eqn: Any, values: Sequence[Any], states: Sequence[Any]
  ) -> Any:
    """Returns the output batch axis of one equation, or mixed."""
    name = eqn.primitive.name
    params = eqn.params
    if name in _ELEMENTWISE:
      return self._elementwise(values, states)
    if name == "concatenate":
      return self._elementwise(values, states, skip=int(params["dimension"]))
    if name == "dot_general":
      return _dot_axis(
          params["dimension_numbers"],
          states[0],
          states[1],
          (np.ndim(values[0]), np.ndim(values[1])),
      )
    axis = states[0]
    if axis is None or any(s is not None for s in states[1:]):
      return _MIXED
    shape = np.shape(values[0])
    if name == "broadcast_in_dim":
      out_axis = params["broadcast_dimensions"][axis]
      return out_axis if params["shape"][out_axis] == shape[axis] else _MIXED
    if name == "reshape":
      if params.get("dimensions") is not None:
        return _MIXED
      return _reshape_axis(shape, tuple(params["new_sizes"]), axis)
    if name == "transpose":
      return list(params["permutation"]).index(axis)
    if name == "squeeze":
      dims = tuple(params["dimensions"])
      return _MIXED if axis in dims else axis - sum(d < axis for d in dims)
    if name in _REDUCTIONS:
      axes = tuple(params["axes"])
      return _MIXED if axis in axes else axis - sum(a < axis for a in axes)
    if name in _CUMULATIVE:
      return _MIXED if int(params["axis"]) == axis else axis
    if name == "rev":
      return _MIXED if axis in tuple(params["dimensions"]) else axis
    if name == "slice":
      start, limit = params["start_indices"], params["limit_indices"]
      strides = params.get("strides")
      whole = start[axis] == 0 and limit[axis] == shape[axis]
      if whole and (strides is None or strides[axis] == 1):
        return axis
      return _MIXED
    if name == "pad":
      return (
          axis
          if tuple(params["padding_config"][axis]) == (0, 0, 0)
          else (_MIXED)
      )
    raise jaxpr_eval.UndecidedError(f"primitive:{name}")


# Shift invariance ------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Loose:
  """An invariant or shifted value whose shift rounding has a bound.

  In the shifted run the value is `v + d`, or `v + d + SHIFT` if it is
  shifted, where `v` is the value in the base run. To first order, each
  element has |d| <= margin * (absolute + relative * |v|).

  Attributes:
    shifted: Whether the value moves by SHIFT.
    safe: Whether every intermediate stays in the finite normal range.
    absolute: The absolute part of the bound, in units of the margin.
    relative: The relative part of the bound, in units of the margin.
  """

  shifted: bool
  safe: bool
  absolute: float
  relative: float


@dataclasses.dataclass(frozen=True)
class _Factor:
  """A value that the shifted run multiplies by exp(k * SHIFT).

  In the shifted run the value is `exp(k * SHIFT) * (v + d)`, with `d`
  bounded as for `_Loose`.

  Attributes:
    k: The exponent of the factor.
    safe: Whether every intermediate stays in the finite normal range.
    absolute: The absolute part of the bound, in units of the margin.
    relative: The relative part of the bound, in units of the margin.
  """

  k: int
  safe: bool
  absolute: float
  relative: float


_UNBOUNDED = (math.inf, math.inf)


def _factor(k: int, safe: bool, gain: tuple[float, float]) -> Any:
  """Returns a factor state, or a loose invariant when the factors cancel."""
  if k:
    return _Factor(k, safe, *gain)
  return _Loose(False, safe, *gain)


def _is_factor(state: Any) -> bool:
  return isinstance(state, _Factor)


def _is_shifted(state: Any) -> bool:
  return state == _SHIFTED or (isinstance(state, _Loose) and state.shifted)


def _is_invariant(state: Any) -> bool:
  if isinstance(state, _Loose):
    return not state.shifted
  return state in (_CONST, _INVARIANT)


def _is_safe(state: Any) -> bool:
  if isinstance(state, (_Loose, _Factor)):
    return state.safe
  return state in (_CONST, _INVARIANT, _SHIFTED)


def _is_safe_invariant(state: Any) -> bool:
  return _is_invariant(state) and _is_safe(state)


def _is_tight_invariant(state: Any) -> bool:
  return state in (_CONST, _INVARIANT)


def _gain(state: Any) -> tuple[float, float]:
  """Returns the (absolute, relative) bound of the move of a state."""
  if state == _CONST:
    return 0.0, 0.0
  if state == _INVARIANT:
    return _TIGHT_INVARIANT_GAIN, 0.0
  if state == _SHIFTED:
    return _SHIFTED_INPUT_GAIN, 0.0
  if isinstance(state, (_Loose, _Factor)):
    return state.absolute, state.relative
  return _UNBOUNDED


def _times(gain: float, size: Any) -> Any:
  """Returns `gain * size`.

  A zero gain gives 0, also if `size` is inf. An unbounded gain (inf or NaN)
  gives inf, also if `size` is 0, so that no NaN comes out.

  Args:
    gain: A gain, in units of the margin.
    size: A magnitude or an array of magnitudes.

  Returns:
    The product.
  """
  if gain == 0.0:
    return 0.0
  if not math.isfinite(gain):
    return math.inf
  return gain * size


def _array_max(values: np.ndarray) -> float:
  """Returns the largest element, 0 if empty, or inf if one is not finite."""
  if not values.size:
    return 0.0
  if not np.all(np.isfinite(values)):
    return math.inf
  return float(values.max())


def _max_abs(value: Any) -> float:
  """Returns max |value|, 0 if empty, or inf if an element is not finite."""
  return _array_max(np.abs(kernel_run.as_float64(value)))


def _one_signed(value: Any) -> bool:
  """True if no two elements of `value` have opposite signs."""
  array = kernel_run.as_float64(value)
  return bool(np.all(array >= 0.0) or np.all(array <= 0.0))


def _bound(state: Any, value: Any) -> float:
  """Returns the largest move of `value` in units of the margin."""
  absolute, relative = _gain(state)
  return absolute + _times(relative, _max_abs(value))


def _with_gain(kind: Any, safe: bool, gain: tuple[float, float]) -> Any:
  """Returns a loose or factor state of the same kind as `kind`."""
  if isinstance(kind, _Factor):
    return _factor(kind.k, safe, gain)
  return _Loose(_is_shifted(kind), safe, *gain)


def _add_gain(
    name: str, states: Sequence[Any], values: Sequence[Any]
) -> tuple[float, float]:
  """Returns the bound of the move of `add` or `sub`.

  The moves of the operands add up. If no two terms have opposite signs, the
  relative parts stay relative to the result.

  Args:
    name: `add` or `sub`.
    states: The states of the two operands.
    values: The two operands.

  Returns:
    The (absolute, relative) bound of the result.
  """
  (abs_a, rel_a), (abs_b, rel_b) = _gain(states[0]), _gain(states[1])
  lhs = kernel_run.as_float64(values[0])
  rhs = kernel_run.as_float64(values[1])
  with np.errstate(all="ignore"):
    # Multiply signs, not values: a product of tiny values can underflow to
    # a zero of either sign.
    signs = np.sign(lhs) * np.sign(rhs)
    same_sign = bool(
        np.all(signs >= 0.0) if name == "add" else np.all(signs <= 0.0)
    )
  if same_sign:
    return abs_a + abs_b, max(rel_a, rel_b)
  absolute = (
      abs_a
      + abs_b
      + _times(rel_a, _max_abs(lhs))
      + _times(rel_b, _max_abs(rhs))
  )
  return absolute, 0.0


def _product_gain(
    sign: int, states: Sequence[Any], values: Sequence[Any], margin: float
) -> tuple[float, float]:
  """Returns the bound of the move of `mul` (sign 1) or `div` (sign -1).

  `a * b` moves by |b| d_a + |a| d_b + d_a d_b. `a / b` moves by at most
  (d_a + |a / b| d_b) / (|b| - d_b). Both bounds hold for moves of any size,
  not only to first order.

  Args:
    sign: 1 for `mul`, -1 for `div`.
    states: The states of the two operands.
    values: The two operands.
    margin: The rule margin.

  Returns:
    The (absolute, relative) bound of the result. A divisor that its move
    can bring to zero gives an unbounded result.
  """
  (abs_a, rel_a), (abs_b, rel_b) = _gain(states[0]), _gain(states[1])
  if not all(math.isfinite(g) for g in (abs_a, rel_a, abs_b, rel_b)):
    return _UNBOUNDED
  if sign > 0:
    size_a, size_b = _max_abs(values[0]), _max_abs(values[1])
    absolute = _times(abs_a, size_b) + _times(abs_b, size_a)
    # The second-order term d_a d_b, in units of the margin.
    absolute += margin * (
        _times(abs_a, abs_b)
        + _times(_times(abs_a, rel_b), size_b)
        + _times(_times(rel_a, abs_b), size_a)
    )
    return absolute, rel_a + rel_b + margin * _times(rel_a, rel_b)
  divisor = np.abs(kernel_run.as_float64(values[1]))
  if not divisor.size:
    return abs_a, rel_a + rel_b
  with np.errstate(all="ignore"):
    room = divisor - margin * (abs_b + _times(rel_b, divisor))
    if not np.all(room > 0.0):
      return _UNBOUNDED
    inverse = _array_max(1.0 / room)
    ratio = _array_max(divisor / room)
  return (
      _times(abs_a, inverse),
      _times(rel_a + rel_b, ratio) + _times(abs_b, inverse),
  )


def _dot_gain(
    eqn: Any, states: Sequence[Any], values: Sequence[Any], margin: float
) -> tuple[float, float]:
  """Returns the bound of the move of a `dot_general`.

  Each product moves as in `_product_gain`, with its second-order term, and
  the contraction adds up the moves. If neither operand has elements of
  opposite signs, the first-order relative parts stay relative to the
  result.

  Args:
    eqn: The `dot_general` equation.
    states: The states of the two operands.
    values: The two operands.
    margin: The rule margin.

  Returns:
    The (absolute, relative) bound of the result.
  """
  (abs_a, rel_a), (abs_b, rel_b) = _gain(states[0]), _gain(states[1])
  if not all(math.isfinite(g) for g in (abs_a, rel_a, abs_b, rel_b)):
    return _UNBOUNDED
  lhs = np.abs(kernel_run.as_float64(values[0]))
  rhs = np.abs(kernel_run.as_float64(values[1]))
  if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
    return _UNBOUNDED
  move_a = abs_a + rel_a * lhs
  move_b = abs_b + rel_b * rhs
  dims = eqn.params["dimension_numbers"]
  dot = jaxpr_util.np_dot_general
  # The second-order term: the sum of d_a d_b, in units of the margin.
  second = 0.0
  if (abs_a or rel_a) and (abs_b or rel_b):
    second = margin * _array_max(dot(move_a, move_b, dims))
  if _one_signed(values[0]) and _one_signed(values[1]):
    # Contracting with ones sums the other operand over its contracted axes.
    (lhs_contract, rhs_contract), _ = dims
    absolute = second
    if abs_a and lhs.size:
      summed = np.sum(rhs, axis=tuple(int(d) for d in rhs_contract))
      absolute += abs_a * _array_max(summed)
    if abs_b and rhs.size:
      summed = np.sum(lhs, axis=tuple(int(d) for d in lhs_contract))
      absolute += abs_b * _array_max(summed)
    return absolute, rel_a + rel_b
  move = 0.0
  if abs_a or rel_a:
    move = move + dot(move_a, rhs, dims)
  if abs_b or rel_b:
    move = move + dot(lhs, move_b, dims)
  return _array_max(np.asarray(move, np.float64)) + second, 0.0


def _reduce_gain(eqn: Any, state: Any, value: Any) -> tuple[float, float]:
  """Returns the bound of the move of a `reduce_sum` or `cumsum`.

  A sum of n terms moves by at most n times the absolute part plus the
  relative part times the sum of |terms|. If no two terms have opposite
  signs, the sum of |terms| is |sum|, so the relative part stays relative.

  Args:
    eqn: The equation.
    state: The state of the operand.
    value: The operand.

  Returns:
    The (absolute, relative) bound of the result.
  """
  absolute, relative = _gain(state)
  array = kernel_run.as_float64(value)
  summed = _summed_axes(eqn, array.shape)
  if summed is None:
    raise ValueError(f"not a sum: {eqn.primitive.name}")
  axes, count = summed
  if _one_signed(array):
    return _times(absolute, count), relative
  total = np.sum(np.abs(array), axis=axes)
  return _times(absolute, count) + _times(relative, _array_max(total)), 0.0


def _join_shift_states(states: Sequence[Any]) -> Any:
  """Returns the state of a value equal to one of `states` per element.

  Max, min, select and concatenate pick one operand per element, so the
  result moves by at most the largest move of the operands.

  Args:
    states: The states of the operands.

  Returns:
    The common state, or `_MIXED` if the operands move differently.
  """
  if states and all(s == states[0] for s in states[1:]):
    return states[0]
  # Python max() can skip a NaN, so a NaN (unbounded) gain counts as inf.
  gains = [
      tuple(math.inf if math.isnan(g) else g for g in _gain(s)) for s in states
  ]
  gain = (
      max((g[0] for g in gains), default=0.0),
      max((g[1] for g in gains), default=0.0),
  )
  safe = all(_is_safe(s) for s in states)
  if all(_is_invariant(s) for s in states):
    if all(_is_tight_invariant(s) for s in states):
      return _INVARIANT
    return _Loose(False, safe, *gain)
  if all(_is_factor(s) and s.k == states[0].k for s in states):
    return _Factor(states[0].k, safe, *gain)
  if all(_is_shifted(s) for s in states):
    if all(s == _SHIFTED for s in states):
      return _SHIFTED
    return _Loose(True, safe, *gain)
  return _MIXED


def _shift_add_sub(
    name: str, states: Sequence[Any], values: Sequence[Any]
) -> Any:
  """Returns the shift state of `add` or `sub`.

  Only the difference of two tight shifted values is tight: it rounds once,
  by less than the rule margin. Every other sum is loose.

  Args:
    name: `add` or `sub`.
    states: The states of the two operands.
    values: The two operands.

  Returns:
    The shift state of the result.
  """
  a, b = states
  if name == "sub" and a == b == _SHIFTED:
    return _INVARIANT
  gain = _add_gain(name, states, values)
  safe = _is_safe(a) and _is_safe(b)
  if _is_invariant(a) and _is_invariant(b):
    return _Loose(False, safe, *gain)
  if name == "sub" and _is_shifted(a) and _is_shifted(b):
    return _Loose(False, safe, *gain)
  if _is_shifted(a) and _is_safe_invariant(b):
    return _Loose(True, True, *gain)
  if name == "add" and _is_shifted(b) and _is_safe_invariant(a):
    return _Loose(True, True, *gain)
  if _is_factor(a) and _is_factor(b) and a.k == b.k:
    return _factor(a.k, safe, gain)
  return _MIXED


def _shift_follows_operand(
    eqn: Any,
    values: Sequence[Any],
    out_values: Sequence[Any],
    states: Sequence[Any],
) -> Any:
  """Returns the shift state for data-movement and conversion ops."""
  if not all(_is_invariant(s) for s in states[1:]):
    return _MIXED
  first = states[0]
  if first != _CONST and _cast_narrows(
      eqn, values[0], out_values[0], exponent_only=False
  ):
    # Shifting rounds inputs by O(u_in * (SHIFT + max|x|)); a coarser
    # cast of any shift-dependent value can flip across rounding midpoints.
    return _MIXED
  if (
      first != _CONST
      and kernel_run.is_float(values[0])
      and not kernel_run.is_float(out_values[0])
  ):
    return _MIXED
  return first


def _shift_scale(k: int) -> tuple[int, float]:
  """Returns (exponent, mantissa) with mantissa * 2**exponent = exp(k * SHIFT).

  Args:
    k: The exponent of a factor state.

  Returns:
    The integer power of two and a mantissa in [1, 2).
  """
  log2_scale = k * SHIFT / math.log(2.0)
  exponent = math.floor(log2_scale)
  return exponent, 2.0 ** (log2_scale - exponent)


class _ShiftRule:
  """`jaxpr_eval` rule: how a value moves when one input is shifted."""

  def __init__(self, margin: float = 0.0):
    """Initializes the rule with the shift-rounding perturbation margin."""
    self._margin = margin

  @property
  def margin(self) -> float:
    """The rounding margin of the shifted input."""
    return self._margin

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    count = len(out_values)
    if any(kernel_run.is_complex(v) for v in (*in_values, *out_values)):
      return [_MIXED] * count
    if any(s == _MIXED for s in in_states):
      return [_MIXED] * count
    if all(s == _CONST for s in in_states):
      return [_CONST] * count
    # A shifted value without headroom, for example `x + 65440` in float16,
    # overflows in the shifted run, so an equation that reads it is mixed.
    # A shifted output itself is still checked by the runner's range guard.
    if any(
        _is_shifted(s) and not self._shifted_stays_finite(v, s)
        for v, s in zip(in_values, in_states, strict=True)
    ):
      return [_MIXED] * count
    state = self._state(eqn, in_values, out_values, in_states)
    state = self._rounded(eqn, state, in_states, in_values, out_values)
    if _is_invariant(state) and state != _CONST:
      state = self._checked_invariant(
          eqn, state, in_states, in_values, out_values
      )
    elif _is_factor(state):
      state = self._checked_factor(eqn, state, in_states, in_values, out_values)
    return [state] * count

  def _checked_factor(
      self,
      eqn: Any,
      state: Any,
      in_states: Sequence[Any],
      in_values: Sequence[Any],
      out_values: Sequence[Any],
  ) -> Any:
    """Returns a factor result state, or `_MIXED` if it can leave range.

    Args:
      eqn: The equation.
      state: The factor state that `_state` gives for its results.
      in_states: The states of its operands.
      in_values: Its operands.
      out_values: Its results.

    Returns:
      `_MIXED` if a result is subnormal or underflows to zero, if a
      shrinking factor can leave the normal range, if a product or partial
      sum of a shrinking `dot_general`, `reduce_sum` or `cumsum` can leave
      the normal range, or if a growing factor overflows only through its
      move. Else `state`, marked unsafe if a growing factor overflows by
      its base value, in the result or in a partial sum.
    """
    # A subnormal factor value already lost precision in the base run, and
    # the shifted run rounds it differently. A product that underflows to
    # zero (the CPU may flush subnormals) loses the value completely. These
    # are not overflows that the shift property is meant to catch, so the
    # value is mixed.
    if any(_has_subnormal(v) for v in out_values) or _underflows_to_zero(
        eqn.primitive.name, in_values, out_values
    ):
      return _MIXED
    name = eqn.primitive.name
    if name in _SUM_PRIMITIVES:
      # A hidden product or partial sum can flush to zero in the base run.
      state = dataclasses.replace(
          state,
          absolute=state.absolute
          + self._flush_gain(eqn, state, in_values, out_values),
      )
    if state.k >= 0 and not state.safe:
      # An unsafe growing factor stays as it is: no check below changes it.
      return state
    require_positive = name == "exp"
    stays_finite = all(
        self._factor_value_stays_finite(
            out_value,
            state.k,
            require_positive=require_positive,
            state=state,
        )
        for out_value in out_values
    )
    if not stays_finite and state.k < 0:
      # A shrinking factor can only underflow in the shifted run. That is
      # not the overflow the property catches, and a later product with a
      # growing factor can hide it, so the value is mixed.
      return _MIXED
    if state.safe and not stays_finite:
      if all(
          self._factor_value_stays_finite(
              out_value, state.k, require_positive=require_positive
          )
          for out_value in out_values
      ):
        # Only the move of the value overflows, not the base value times
        # the factor. That is rounding, not the unstabilized overflow that
        # the property catches, and a later division can cancel the factor.
        return _MIXED
      state = dataclasses.replace(state, safe=False)
    if name not in _SUM_PRIMITIVES:
      return state
    return self._checked_factor_sum(
        eqn, state, in_states, in_values, out_values
    )

  def _checked_factor_sum(
      self,
      eqn: Any,
      state: Any,
      in_states: Sequence[Any],
      in_values: Sequence[Any],
      out_values: Sequence[Any],
  ) -> Any:
    """Checks the products and partial sums of a factor sum.

    Args:
      eqn: A `dot_general`, `reduce_sum` or `cumsum` equation.
      state: The factor state of its results, after the result checks.
      in_states: The states of its operands.
      in_values: Its operands.
      out_values: Its results.

    Returns:
      `_MIXED` if a product or partial sum of a shrinking factor can leave
      the normal range, or if a partial sum of a growing factor overflows
      only through the moves. Else `state`, marked unsafe if a partial sum
      of a growing factor overflows by the base values.
    """
    scale_exponent, scale_mantissa = _shift_scale(state.k)
    if state.k < 0:
      # In the shifted run a shrinking factor can move a product or a
      # partial sum below the normal range. With the moves, a partial sum
      # can also overflow, though the result does not. A partial sum of
      # the base run can overflow too, though its terms cancel.
      if (
          self._shifted_sum_may_reach_subnormal(
              eqn, in_states, in_values, out_values, scale_exponent
          )
          or _accumulation_may_overflow(
              eqn,
              self._inflated(in_states, in_values),
              out_values,
              scale_exponent,
              scale_mantissa,
          )
          or _accumulation_may_overflow(eqn, in_values, out_values, 0)
      ):
        return _MIXED
      return state
    # Signed terms can cancel in the base run while a product or a partial
    # sum overflows in the shifted run, though the result does not.
    if state.safe and _accumulation_may_overflow(
        eqn,
        self._inflated(in_states, in_values),
        out_values,
        scale_exponent,
        scale_mantissa,
    ):
      if not _accumulation_may_overflow(
          eqn, in_values, out_values, scale_exponent, scale_mantissa
      ):
        # Only the moves overflow, as for the result value above.
        return _MIXED
      state = dataclasses.replace(state, safe=False)
    return state

  def _flush_gain(
      self,
      eqn: Any,
      state: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
  ) -> float:
    """Returns the move from results that flush to zero, in margin units.

    A result below the normal range can round to zero, or flush, in one run
    only. Its exact value is below tiny, so it moves by at most tiny plus
    its rounding, and the relative bound of `state` applies to tiny, not to
    the rounded zero. A `dot_general` of n terms has 2n - 1 such roundings,
    and a `reduce_sum` or `cumsum` has n - 1.

    Args:
      eqn: A rounding equation.
      state: The loose or factor state of its results.
      in_values: Its operands.
      out_values: Its results.

    Returns:
      The bound, or inf if the margin is 0 or the result is not a float.
    """
    out = out_values[0]
    if self._margin <= 0.0 or not kernel_run.is_float(out):
      return math.inf
    name = eqn.primitive.name
    unit = _unit_roundoff(out) * _ROUNDING_UNITS.get(name, 1.0)
    steps = 1
    if name in _SUM_PRIMITIVES:
      summed = _summed_axes(eqn, np.shape(in_values[0]))
      count = 0 if summed is None else summed[1]
      steps = 2 * count - 1 if name == "dot_general" else count - 1
      unit = kernel_run.gamma(count, _unit_roundoff(out))
    if steps <= 0:
      return 0.0
    tiny = float(_float_info(out).tiny)
    return (
        steps
        * (1.0 + unit)
        * tiny
        * (1.0 / self._margin + _times(state.relative, 1.0))
    )

  def _shifted_sum_may_reach_subnormal(
      self,
      eqn: Any,
      in_states: Sequence[Any],
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      scale_exponent: int,
  ) -> bool:
    """True if a product or partial sum may be subnormal in the shifted run.

    Each operand element moves by its bound, so in the shifted run its
    magnitude is at least |value| - move. The spacing of the float grid at
    that smallest magnitude bounds every product and partial sum from below,
    as in `_sum_may_reach_subnormal`.

    Args:
      eqn: A `dot_general`, `reduce_sum` or `cumsum` equation.
      in_states: The states of its operands.
      in_values: Its operands.
      out_values: Its results.
      scale_exponent: The integer power of two of the shift scale, at most the
        true scale.

    Returns:
      True if an element can move to zero, or if the bound times the scale is
      below the smallest normal value of the result dtype.
    """
    if not kernel_run.is_float(out_values[0]):
      return False
    count = 2 if eqn.primitive.name == "dot_general" else 1
    exponent = min(0, scale_exponent)
    for state, value in zip(in_states[:count], in_values[:count], strict=True):
      if not kernel_run.is_float(value):
        continue
      magnitude = np.abs(kernel_run.as_float64(value))
      move = self._move(state, value, magnitude)
      live = (magnitude > 0.0) | (move > 0.0)
      if not np.any(live):
        return False
      with np.errstate(invalid="ignore"):
        low = magnitude[live] - move[live]
      if not np.all(low > 0.0):
        return True
      info = _float_info(value)
      _, low_exponent = math.frexp(float(low.min()))
      exponent += max(low_exponent - 1, int(info.minexp)) - int(info.nmant)
    return exponent < int(_float_info(out_values[0]).minexp)

  def _move(
      self, state: Any, value: Any, magnitude: np.ndarray | None = None
  ) -> np.ndarray:
    """Returns the largest move of each element of `value` in the shifted run.

    Args:
      state: The shift state of the value.
      value: The value in the base run.
      magnitude: |value| as float64, if the caller has it already.

    Returns:
      margin * (absolute + relative * |value|) for each element, from the
      bound of `state`. The elements are inf or NaN where no bound is known.
    """
    absolute, relative = _gain(state)
    if magnitude is None:
      magnitude = np.abs(kernel_run.as_float64(value))
    with np.errstate(all="ignore"):
      move = self._margin * (absolute + _times(relative, magnitude))
    return np.broadcast_to(np.asarray(move, np.float64), magnitude.shape)

  def _inflated(
      self, states: Sequence[Any], values: Sequence[Any]
  ) -> list[np.ndarray]:
    """Returns |value| plus its largest move, for each operand."""
    inflated = []
    for state, value in zip(states, values, strict=True):
      magnitude = np.abs(kernel_run.as_float64(value))
      inflated.append(magnitude + self._move(state, value, magnitude))
    return inflated

  def _checked_invariant(
      self,
      eqn: Any,
      state: Any,
      in_states: Sequence[Any],
      in_values: Sequence[Any],
      out_values: Sequence[Any],
  ) -> Any:
    """Returns an invariant result state, or `_MIXED` if it can leave range.

    The rule bounds the move of a value, but a move that reaches the float
    range limit is not a small move: the value overflows in one run only,
    and a later op can scale it back into range.

    Args:
      eqn: The equation.
      state: The invariant state that `_state` gives for its results.
      in_states: The states of its operands.
      in_values: Its operands.
      out_values: Its results.

    Returns:
      `_MIXED` if a float result is inf or NaN while every operand is
      finite (an overflow in the base run only), if a finite element plus
      its move can reach the largest finite value, or if a partial sum of a
      `reduce_sum`, `cumsum` or `dot_general` can overflow. Else `state`,
      with the flush-to-zero error of a rounding op added to a loose bound.
    """
    name = eqn.primitive.name
    if isinstance(state, _Loose) and name in _ROUNDING_PRIMITIVES:
      state = dataclasses.replace(
          state,
          absolute=state.absolute
          + self._flush_gain(eqn, state, in_values, out_values),
      )
    # The operand scans run only for a result with a non-finite element.
    operands_finite = None
    for value in out_values:
      if not kernel_run.is_float(value):
        continue
      array = kernel_run.as_float64(value)
      finite = np.isfinite(array)
      if not np.all(finite):
        lanes = None
        if name in _ELEMENTWISE:
          lanes = _finite_operand_lanes(in_values, array.shape)
        if lanes is not None:
          # An infinite operand in one lane must not hide a base-run
          # overflow in another lane.
          if np.any(lanes & ~finite):
            return _MIXED
        else:
          if operands_finite is None:
            operands_finite = all(
                not kernel_run.is_float(v)
                or bool(np.all(np.isfinite(kernel_run.as_float64(v))))
                for v in in_values
            )
          if operands_finite:
            return _MIXED
      headroom = float(_float_info(value).max) - np.abs(array)
      with np.errstate(invalid="ignore"):
        move = self._move(state, value, np.abs(array))
        if not np.all(~finite | (headroom > move)):
          return _MIXED
    if name in _SUM_PRIMITIVES and (
        _accumulation_may_overflow(
            eqn, self._inflated(in_states, in_values), out_values, 0
        )
    ):
      return _MIXED
    return state

  def _operands_separated(
      self, values: Sequence[Any], states: Sequence[Any]
  ) -> bool:
    """True when comparison operands stay separated beyond shift rounding.

    `_compare` passes only tight operands. The shift rounding moves each of
    them by at most the margin times max(1, |value|).

    Args:
      values: The two operands.
      states: Their shift states.

    Returns:
      True if both operands are finite floats and differ by more than the
      sum of their margins, scaled by max(1, |value|).
    """
    if not (kernel_run.is_float(values[0]) and kernel_run.is_float(values[1])):
      return False
    lhs = kernel_run.as_float64(values[0])
    rhs = kernel_run.as_float64(values[1])
    if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
      return False
    slack = (0.0 if states[0] == _CONST else self._margin) + (
        0.0 if states[1] == _CONST else self._margin
    )
    if slack <= 0.0:
      return False
    scale = np.maximum(np.abs(lhs), np.abs(rhs))
    return bool(np.all(np.abs(lhs - rhs) > slack * np.maximum(1.0, scale)))

  def _finite_headroom(
      self, value: Any
  ) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Returns the data a finite-range check of `value` needs.

    Args:
      value: A value.

    Returns:
      None if `value` is not a float or has a non-finite element. Else the
      elements as float64, the largest finite value of the dtype, and the
      rounding slack of each element.
    """
    if not kernel_run.is_float(value):
      return None
    arr = kernel_run.as_float64(value)
    # Non-finite values in derived intermediates (e.g. an overflow to -inf)
    # may become finite after adding SHIFT or perturbing operands.
    if not np.all(np.isfinite(arr)):
      return None
    largest = float(_float_info(value).max)
    margin = max(self._margin, _unit_roundoff(value))
    return arr, largest, margin * np.maximum(1.0, np.abs(arr))

  def _stays_finite(self, value: Any, state: Any) -> bool:
    """True when `is_finite(value)` cannot flip under shifting by `SHIFT`.

    `__call__` checks every shifted operand with `_shifted_stays_finite`
    before it calls `_state`, so a shifted value is not scanned again here.

    Args:
      value: The operand of `is_finite`.
      state: Its shift state.

    Returns:
      True if the value is constant, or if it is a tight float that stays
      finite in the base and shifted runs. A loose value can move by more
      than the margin, so it gives False.
    """
    if state == _CONST:
      return True
    if self._margin <= 0.0 or not kernel_run.is_float(value):
      return False
    if state == _SHIFTED:
      return True
    if state != _INVARIANT:
      return False
    headroom = self._finite_headroom(value)
    if headroom is None:
      return False
    arr, largest, slack = headroom
    return bool(np.all((largest - np.abs(arr)) > slack))

  def _shifted_stays_finite(self, value: Any, state: Any) -> bool:
    """True when a shifted value stays finite in the base and shifted runs.

    Args:
      value: The value in the base run.
      state: Its shift state, tight or loose.

    Returns:
      True if every element is finite and, moved by the larger of the
      rounding slack and the bound of `state`, stays finite in both runs.
      The lower limit is checked in the base run and the upper limit in the
      shifted run, for every element of either sign: a negative element
      with a large move can still go above the upper limit after the shift.
    """
    headroom = self._finite_headroom(value)
    if headroom is None:
      return False
    arr, largest, slack = headroom
    with np.errstate(invalid="ignore", over="ignore"):
      slack = np.maximum(slack, self._move(state, value, np.abs(arr)))
      low_ok = (largest + arr) > slack
      high_ok = (largest - arr) - SHIFT > slack
    return bool(np.all(low_ok & high_ok))

  def _factor_value_stays_finite(
      self,
      value: Any,
      k: int,
      *,
      require_positive: bool = False,
      state: Any = None,
  ) -> bool:
    """True when `value * exp(k * SHIFT)` stays finite and normal.

    A base value that is already subnormal fails too: it rounds with less
    precision than the same value scaled up into the normal range.

    Args:
      value: The value of a factor state.
      k: The exponent of the factor.
      require_positive: Also require every element to be positive.
      state: The factor state. Its bound moves each element before the
        check: up for a growing factor, down for a shrinking one. None checks
          the base value only.

    Returns:
      True if every element stays finite and normal after the shift.
    """
    if not kernel_run.is_float(value) or self._margin <= 0.0:
      return False
    arr = kernel_run.as_float64(value)
    if not arr.size:
      return True
    if not np.all(np.isfinite(arr)):
      return False
    if require_positive and not np.all(arr > 0.0):
      return False
    info = _float_info(value)
    mag = np.abs(arr)
    nonzero = mag > 0.0
    nz = mag[nonzero]
    full_move = (
        np.zeros_like(mag) if state is None else self._move(state, value, mag)
    )
    shift = k * SHIFT
    margin = max(self._margin, _unit_roundoff(value))
    # A zero or small element can move far, and the factor scales that move
    # too. So the upper limit counts every element with its move, for a
    # growing and for a shrinking factor.
    with np.errstate(invalid="ignore", over="ignore"):
      top = float(np.max(mag + full_move))
    if not math.isfinite(top):
      return False
    if top > 0.0:
      max_log = math.log(float(info.max))
      top_log = math.log(top)
      slack = margin * max(1.0, abs(top_log) + abs(shift))
      if not (max_log - top_log) - shift > slack:
        return False
    if shift > 0.0:
      if top == 0.0:
        return not require_positive
      return not (nz.size and float(nz.min()) < float(info.tiny))
    if not nz.size:
      return not require_positive
    with np.errstate(invalid="ignore"):
      low = float(np.min(nz - full_move[nonzero]))
    if not math.isfinite(low) or low <= 0.0:
      return False
    tiny_log = math.log(float(info.tiny))
    low_log = math.log(low)
    slack = margin * max(1.0, abs(low_log) + abs(shift))
    return (low_log + shift) - tiny_log > slack

  def _product(
      self, states: Sequence[Any], sign: int, gain: tuple[float, float]
  ) -> Any:
    """Returns the shift state of a * b (sign 1) or a / b (sign -1).

    Args:
      states: The states of `a` and `b`.
      sign: 1 for a product, -1 for a quotient.
      gain: The bound of the move of the result.

    Returns:
      The shift state of the result.
    """
    a, b = states
    if _is_invariant(a) and _is_invariant(b):
      return _Loose(False, _is_safe(a) and _is_safe(b), *gain)
    if _is_factor(a) and _is_invariant(b):
      return _factor(a.k, a.safe and _is_safe(b), gain)
    if _is_invariant(a) and _is_factor(b):
      return _factor(sign * b.k, b.safe and _is_safe(a), gain)
    if _is_factor(a) and _is_factor(b):
      return _factor(a.k + sign * b.k, a.safe and b.safe, gain)
    return _MIXED

  def _product_state(
      self,
      eqn: Any,
      values: Sequence[Any],
      out_values: Sequence[Any],
      states: Sequence[Any],
  ) -> Any:
    """Returns the shift state of `mul`, `div` or `dot_general`.

    The operand checks and the gain run only for operand states that can
    combine: invariants and factors.

    Args:
      eqn: The equation.
      values: Its operands.
      out_values: Its results.
      states: The states of its operands.

    Returns:
      The shift state of the result.
    """
    if not all(_is_invariant(s) or _is_factor(s) for s in states[:2]):
      return _MIXED
    name = eqn.primitive.name
    if name == "dot_general":
      if _dot_narrows(
          eqn,
          values,
          out_values,
          [s != _CONST for s in states],
          exponent_only=False,
      ):
        # Same rounding risk as a narrowing `convert_element_type`.
        return _MIXED
      out = out_values[0]
      summed = _summed_axes(eqn, np.shape(values[0]))
      if (
          self._margin <= 0.0
          or not kernel_run.is_float(out)
          or summed is None
          or not math.isfinite(kernel_run.gamma(summed[1], _unit_roundoff(out)))
      ):
        # `_rounded` makes this gain unbounded anyway, so skip the
        # contractions of `_dot_gain`.
        return self._product(states, 1, _UNBOUNDED)
      return self._product(
          states, 1, _dot_gain(eqn, states, values, self._margin)
      )
    if name == "mul":
      if eqn.params.get("out_dtype") is not None and _dot_narrows(
          eqn,
          values,
          out_values,
          [s != _CONST for s in states],
          exponent_only=False,
      ):
        # `out_dtype` casts the operands first, like a narrowing
        # `convert_element_type`.
        return _MIXED
      return self._product(
          states, 1, _product_gain(1, states, values, self._margin)
      )
    # A divisor that the shift rounding can move to zero gives inf or NaN in
    # the shifted run only.
    if self._may_reach_zero(states[1], values[1]):
      return _MIXED
    return self._product(
        states, -1, _product_gain(-1, states, values, self._margin)
    )

  def _exp_gain(self, bound: float) -> float:
    """Returns the relative move of exp(v + d) for |d| <= margin * bound."""
    if self._margin <= 0.0:
      return math.inf
    exponent = self._margin * bound
    if not exponent < _MAX_EXP_ARGUMENT:
      return math.inf
    return math.expm1(exponent) / self._margin

  def _log_gain(self, state: Any, value: Any) -> float:
    """Returns the absolute move of log(v + d), in units of the margin.

    Args:
      state: The state of the positive operand `v`.
      value: The operand.

    Returns:
      The largest -log(1 - |d| / v) over the elements, divided by the
      margin, or inf if the move can reach v.
    """
    if self._margin <= 0.0:
      return math.inf
    absolute, relative = _gain(state)
    array = kernel_run.as_float64(value)
    if not array.size:
      return 0.0
    with np.errstate(all="ignore"):
      ratio = self._margin * (_times(absolute, 1.0 / array) + relative)
      if not np.all(ratio < 1.0):
        return math.inf
      return float(np.max(-np.log1p(-ratio))) / self._margin

  def _summed_terms(
      self,
      eqn: Any,
      states: Sequence[Any],
      values: Sequence[Any],
      axes: tuple[int, ...],
  ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Returns the data that the rounding bound of a sum needs.

    Args:
      eqn: A `reduce_sum`, `cumsum` or `dot_general` equation.
      states: The states of its operands.
      values: Its operands.
      axes: The summed axes of the first operand, from `_summed_axes`.

    Returns:
      The sum of |terms| in the base run and with the moves, for each
      result, and whether no two terms have opposite signs.
    """
    inflated = self._inflated(states, values)
    if eqn.primitive.name == "dot_general":
      dims = eqn.params["dimension_numbers"]
      lhs = np.abs(kernel_run.as_float64(values[0]))
      rhs = np.abs(kernel_run.as_float64(values[1]))
      terms = jaxpr_util.np_dot_general(lhs, rhs, dims)
      moved = jaxpr_util.np_dot_general(inflated[0], inflated[1], dims)
      one_signed = _one_signed(values[0]) and _one_signed(values[1])
      return terms, moved, one_signed
    magnitude = np.abs(kernel_run.as_float64(values[0]))
    terms = np.sum(magnitude, axis=axes)
    moved = np.sum(inflated[0], axis=axes)
    return terms, moved, _one_signed(values[0])

  def _rounded(
      self,
      eqn: Any,
      state: Any,
      in_states: Sequence[Any],
      in_values: Sequence[Any],
      out_values: Sequence[Any],
  ) -> Any:
    """Adds the rounding of a rounding op in each run to the bound of `state`.

    The operand moves do not count the new rounding of the result. That
    rounding is relative to the result, which can be much larger than a
    later result: for example (x + 1e4) - 1e4.

    Args:
      eqn: The equation.
      state: The state that `_state` gives for its results.
      in_states: The states of its operands.
      in_values: Its operands.
      out_values: Its results.

    Returns:
      `state` with u * (|r| + |r'|) added to its bound for one rounding of
      a result r, or gamma_n times the sums of |terms| for a sum of n terms.
      A tight, constant or mixed state does not change.
    """
    name = eqn.primitive.name
    if name not in _ROUNDING_PRIMITIVES or not isinstance(
        state, (_Loose, _Factor)
    ):
      return state
    out = out_values[0]
    if self._margin <= 0.0 or not kernel_run.is_float(out):
      return _with_gain(state, state.safe, _UNBOUNDED)
    unit = _unit_roundoff(out)
    absolute, relative = _gain(state)
    if name in _SUM_PRIMITIVES:
      summed = _summed_axes(eqn, np.shape(in_values[0]))
      gamma = math.inf if summed is None else kernel_run.gamma(summed[1], unit)
      # An unbounded gain or gamma gives an unbounded result, so skip the
      # contractions of `_summed_terms`.
      if summed is None or not all(
          math.isfinite(g) for g in (absolute, relative, gamma)
      ):
        return _with_gain(state, state.safe, _UNBOUNDED)
      terms, moved, one_signed = self._summed_terms(
          eqn, in_states, in_values, summed[0]
      )
      if one_signed:
        # The sum of |terms| is |result|, so this part stays relative.
        relative += 2.0 * gamma / self._margin
        absolute += _times(gamma, _array_max(moved - terms)) / self._margin
      else:
        absolute += _times(gamma, _array_max(terms + moved)) / self._margin
      return _with_gain(state, state.safe, (absolute, relative))
    # XLA exp and log are not correctly rounded: count more units for them.
    unit *= _ROUNDING_UNITS.get(name, 1.0)
    move = unit * _bound(state, out)
    if _is_shifted(state):
      # The result is r in the base run and about r + SHIFT in the shifted
      # run. An infinite element stays infinite. It does not round. The
      # unit scales each term first, so a huge finite r gives a finite
      # term, or inf if r + SHIFT overflows.
      array = kernel_run.as_float64(out)
      finite = array[np.isfinite(array)]
      with np.errstate(over="ignore"):
        terms = unit * np.abs(finite) + unit * np.abs(finite + SHIFT)
      absolute += _array_max(terms) / self._margin + move
    else:
      relative += 2.0 * unit / self._margin
      absolute += move
    return _with_gain(state, state.safe, (absolute, relative))

  def _may_reach_zero(
      self, state: Any, value: Any, *, positive: bool = False
  ) -> bool:
    """True if the shift rounding can move `value` to zero or past it.

    Args:
      state: The shift state of the value.
      value: The value in the base run.
      positive: Also count a value that is not positive.

    Returns:
      False for a constant. Else True unless every element is a finite float
      whose distance from zero (or whose value, if `positive`) is larger
      than the margin times the bound of its move.
    """
    if state == _CONST:
      return False
    if not kernel_run.is_float(value):
      return True
    array = kernel_run.as_float64(value)
    magnitude = np.abs(array)
    move = self._move(state, value, magnitude)
    size = array if positive else magnitude
    with np.errstate(invalid="ignore"):
      return not bool(np.all(np.isfinite(array) & (size > move)))

  def _compare(self, values: Sequence[Any], states: Sequence[Any]) -> Any:
    """Returns the shift state of a comparison equation."""
    a, b = states
    if _is_factor(a) or _is_factor(b):
      # Scaled values can overflow to the same infinity.
      return _MIXED
    # Only tight operands: an op such as a product amplifies the shift
    # rounding beyond the margin that `_operands_separated` uses.
    if (
        (_is_tight_invariant(a) and _is_tight_invariant(b))
        or (a == b == _SHIFTED)
    ) and self._operands_separated(values, states):
      return _INVARIANT
    return _MIXED

  def _log_state(
      self, values: Sequence[Any], out_values: Sequence[Any], first: Any
  ) -> Any:
    """Returns the shift state of `log`.

    log(v + d) moves by at most -log(1 - |d| / v) for a positive v.

    Args:
      values: The operand.
      out_values: The result.
      first: The state of the operand.

    Returns:
      A loose shifted state for the log of a factor exp(SHIFT), a loose
      invariant state for the log of an invariant, else `_MIXED`. An operand
      that the shift rounding can move to zero or below is `_MIXED`.
    """
    if self._may_reach_zero(first, values[0], positive=True):
      return _MIXED
    gain = (self._log_gain(first, values[0]), 0.0)
    if _is_factor(first) and first.k == 1:
      if (
          first.safe
          and kernel_run.is_float(out_values[0])
          and np.all(np.isfinite(kernel_run.as_float64(out_values[0])))
          and self._factor_value_stays_finite(
              values[0], 1, require_positive=True, state=first
          )
      ):
        return _Loose(True, True, *gain)
      return _MIXED
    if _is_invariant(first):
      return _Loose(False, _is_safe(first), *gain)
    return _MIXED

  def _state(
      self,
      eqn: Any,
      values: Sequence[Any],
      out_values: Sequence[Any],
      states: Sequence[Any],
  ) -> Any:
    """Returns the shift state of one equation."""
    name = eqn.primitive.name
    first = states[0]
    if name in ("add", "sub"):
      return _shift_add_sub(name, states, values)
    if name in ("dot_general", "mul", "div"):
      return self._product_state(eqn, values, out_values, states)
    if name in ("max", "min"):
      kept = [
          s
          for s, v in zip(states, values, strict=True)
          if not (s == _CONST and _is_identity(name, v))
      ]
      return _join_shift_states(kept)
    if name in ("reduce_max", "reduce_min", "cummax", "cummin"):
      return first
    if name in ("reduce_sum", "cumsum", "neg", "abs"):
      if _is_shifted(first):
        return _MIXED
      if name in ("neg", "abs"):
        return first
      # A sum adds up the shift rounding of its terms.
      return _with_gain(
          first, _is_safe(first), _reduce_gain(eqn, first, values[0])
      )
    if name == "exp":
      # exp(v + d) moves by exp(v) * (exp(|d|) - 1): relative to exp(v).
      gain = (0.0, self._exp_gain(_bound(first, values[0])))
      if _is_shifted(first):
        return _factor(1, True, gain)
      if _is_invariant(first):
        return _Loose(False, _is_safe(first), *gain)
      return _MIXED
    if name == "log":
      return self._log_state(values, out_values, first)
    if name == "sign" or name in _DISCONTINUOUS:
      return _MIXED
    if name == "is_finite":
      if (
          _is_tight_invariant(first) or first == _SHIFTED
      ) and self._stays_finite(values[0], first):
        return _INVARIANT
      return _MIXED
    if name in jaxpr_eval.COMPARISON_PRIMITIVES:
      return self._compare(values, states)
    if name == "select_n":
      return self._select(values, states)
    if name in _FOLLOWS_OPERAND or name == "convert_element_type":
      return _shift_follows_operand(eqn, values, out_values, states)
    if name == "concatenate":
      return _join_shift_states(states)
    if name in _NONLINEAR_REDUCTIONS or name in _ELEMENTWISE:
      # No bound of how far such an op moves its value is tracked.
      if all(_is_invariant(s) for s in states):
        return _Loose(False, all(_is_safe(s) for s in states), *_UNBOUNDED)
      return _MIXED
    raise jaxpr_eval.UndecidedError(f"primitive:{name}")

  def _select(self, values: Sequence[Any], states: Sequence[Any]) -> Any:
    """Returns the shift state of `select_n` from the cases it picks."""
    if not _is_safe_invariant(states[0]):
      return _MIXED
    case_states = states[1:]
    if not case_states:
      return _MIXED
    raw = np.asarray(values[0])
    if raw.dtype != np.bool_ and not np.issubdtype(raw.dtype, np.integer):
      return _MIXED
    if raw.size and (int(raw.min()) < 0 or int(raw.max()) >= len(case_states)):
      return _MIXED
    chosen = np.unique(raw.astype(np.int64))
    return _join_shift_states([case_states[int(c)] for c in chosen])


# Plans and runs --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Plan:
  """One property to run: the inputs it transforms and what to expect.

  Attributes:
    prop: The property name.
    inputs: The transformed inputs.
    expected: One entry per output: a degree, a batch axis, or a shift state.
    how: How the check decided that the property applies.
  """

  prop: str
  inputs: tuple[int, ...]
  expected: tuple[Any, ...]
  how: str


class _BudgetExceededError(Exception):
  """Stops the batched applicability walk once `budget_s` runs out."""


class _AllFailedError(Exception):
  """Stops the batched walk when every candidate rule has failed."""


@dataclasses.dataclass
class _Candidate:
  """One property candidate propagated during the single-pass jaxpr walk."""

  prop: str
  inputs: tuple[int, ...]
  rule: jaxpr_eval.Rule
  const_state: Any
  in_states: list[Any]
  failed: str | None = None


def _shift_input_term(dtype: Any, largest: float) -> float:
  """Returns the rounding margin added by `(value + SHIFT).astype(dtype)`.

  Args:
    dtype: The dtype of the input as given. A dtype that JAX narrows, such as
      float64 without x64, rounds the input in both runs, so the input moves by
      up to u * (SHIFT + 2 * largest).
    largest: The largest finite magnitude of the input.

  Returns:
    _SHIFT_INPUT_ULPS units of roundoff of that move.
  """
  canonical = jax.dtypes.canonicalize_dtype(dtype)
  spread = largest if canonical == jnp.dtype(dtype) else 2.0 * largest
  return (
      _SHIFT_INPUT_ULPS * kernel_run.unit_roundoff(canonical) * (SHIFT + spread)
  )


def _is_array_arg(value: Any, leaves: Sequence[Any]) -> bool:
  """True for a single-leaf array argument (skipping None and containers)."""
  return (
      len(leaves) == 1 and hasattr(value, "shape") and hasattr(value, "dtype")
  )


def _batched_rule(
    candidates: Sequence[_Candidate],
    record_note: Callable[[str], None],
    deadline: float | None,
) -> jaxpr_eval.Rule:
  """Propagates all candidate states together through one `jaxpr_eval` pass."""

  def step(
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[tuple[Any, ...]],
  ) -> list[tuple[Any, ...]]:
    if deadline is not None and time.monotonic() >= deadline:
      raise _BudgetExceededError()
    count = len(out_values)
    per_candidate: list[list[Any]] = []
    any_alive = False
    for k, cand in enumerate(candidates):
      if cand.failed is not None:
        per_candidate.append([None] * count)
        continue
      c_in = [s[k] for s in in_states]
      try:
        out = list(cand.rule(eqn, in_values, out_values, c_in))
      except jaxpr_eval.UndecidedError as e:
        cand.failed = f"{cand.prop}:undecided:{e}"
        record_note(cand.failed)
        per_candidate.append([None] * count)
        continue
      # Reference code is untrusted; one rule failure must not abort others.
      except Exception as e:  # pylint: disable=broad-exception-caught
        cand.failed = findings.format_error(f"{cand.prop}:analysis_error", e)
        record_note(cand.failed)
        per_candidate.append([None] * count)
        continue
      if len(out) != count:
        cand.failed = f"{cand.prop}:output_count_mismatch"
        record_note(cand.failed)
        per_candidate.append([None] * count)
        continue
      per_candidate.append(out)
      any_alive = True
    if not any_alive:
      raise _AllFailedError()
    return [
        tuple(per_candidate[k][out_i] for k in range(len(candidates)))
        for out_i in range(count)
    ]

  return step


@dataclasses.dataclass
class _Decider:
  """Decides which properties apply, in one pass over the jaxpr."""

  closed_jaxpr: Any
  args: Sequence[Any]
  source: str
  output_count: int
  deadline: float | None = None
  notes: list[str] = dataclasses.field(default_factory=list)
  budget_exceeded: bool = False

  def _add_note(self, note: str) -> None:
    if note not in self.notes:
      self.notes.append(note)

  def _build_candidates(self) -> tuple[list[Any], list[_Candidate]]:
    """Builds all linearity, batch, and shift candidates and flattened args."""
    leaf_lists = [jax.tree.leaves(a) for a in self.args]
    flat_args: list[Any] = []
    arg_leaf_index: list[int | None] = []
    for arg, leaves in zip(self.args, leaf_lists, strict=True):
      start = len(flat_args)
      flat_args.extend(leaves)
      arg_leaf_index.append(start if _is_array_arg(arg, leaves) else None)
    num_leaves = len(flat_args)
    candidates: list[_Candidate] = []
    degree_rule = _DegreeRule()
    for i, leaf_i in enumerate(arg_leaf_index):
      if leaf_i is None or not kernel_run.is_float(self.args[i]):
        continue
      in_states = [1 if j == leaf_i else 0 for j in range(num_leaves)]
      candidates.append(_Candidate(LINEARITY, (i,), degree_rule, 0, in_states))

    shapes: dict[int, tuple[int, ...]] = {
        i: tuple(np.shape(self.args[i]))
        for i, leaf_i in enumerate(arg_leaf_index)
        if leaf_i is not None
    }
    singles = [(i,) for i, s in shapes.items() if len(s) >= 1 and s[0] >= 2]
    groups: list[tuple[int, ...]] = list(singles)
    for size in sorted({shapes[g[0]][0] for g in singles}):
      joint = tuple(i for i, s in shapes.items() if s and s[0] == size)
      if len(joint) > 1:
        groups.append(joint)
    batch_rule = _BatchRule()
    for group in groups:
      active = {arg_leaf_index[i] for i in group}
      in_states = [0 if j in active else None for j in range(num_leaves)]
      candidates.append(_Candidate(BATCH, group, batch_rule, None, in_states))

    for i, leaf_i in enumerate(arg_leaf_index):
      if leaf_i is None:
        continue
      arg = self.args[i]
      if not kernel_run.is_float(arg) or np.ndim(arg) < 1:
        continue
      in_states = [
          _SHIFTED if j == leaf_i else _CONST for j in range(num_leaves)
      ]
      largest = _max_finite(kernel_run.as_float64(arg))
      rule = _ShiftRule(margin=_shift_input_term(arg.dtype, largest))
      candidates.append(_Candidate(SHIFT_RULE, (i,), rule, _CONST, in_states))
    return flat_args, candidates

  def _note_alive(self, candidates: Sequence[_Candidate], reason: str) -> None:
    """Notes `<property>:<reason>` once per property with a live candidate."""
    for prop in dict.fromkeys(c.prop for c in candidates if c.failed is None):
      self._add_note(f"{prop}:{reason}")

  def _plan_for_candidate(
      self, cand: _Candidate, out: Sequence[Any], values: Sequence[Any]
  ) -> _Plan | None:
    """Returns the plan of one candidate from the states of the outputs.

    Args:
      cand: A candidate that did not fail.
      out: The state of each output for `cand`.
      values: The value of each output in the analysis run.

    Returns:
      The plan, or None if the output states do not support the property.
    """
    if cand.prop == LINEARITY:
      degrees = [d[1] if isinstance(d, tuple) else d for d in out]
      if any(d is None for d in degrees) or not any(degrees):
        return None
      (i,) = cand.inputs
      return _Plan(
          LINEARITY,
          cand.inputs,
          tuple(degrees),
          f"{self.source} jaxpr: output degrees {degrees} in input {i}",
      )
    if cand.prop == BATCH:
      if any(isinstance(a, str) for a in out) or all(a is None for a in out):
        return None
      return _Plan(
          BATCH,
          cand.inputs,
          tuple(out),
          f"{self.source} jaxpr: axis 0 of inputs {list(cand.inputs)}"
          f" maps to output axes {list(out)} and is not mixed",
      )
    margin = cand.rule.margin if isinstance(cand.rule, _ShiftRule) else 0.0
    expected: list[str] = []
    for state, value in zip(out, values, strict=True):
      judged = _judged_shift_state(state, value, margin)
      if judged is None:
        return None
      expected.append(judged)
    for index, state in enumerate(expected):
      if state == _AMPLIFIED:
        self._add_note(f"{SHIFT_RULE}:output_{index}_amplified")
    if not any(s in (_INVARIANT, _SHIFTED) for s in expected):
      return None
    (i,) = cand.inputs
    words = {_SHIFTED: "shifted", _AMPLIFIED: "not checked"}
    return _Plan(
        SHIFT_RULE,
        cand.inputs,
        tuple(expected),
        f"{self.source} jaxpr: a constant added to input {i} leaves"
        f" the outputs {[words.get(s, 'unchanged') for s in expected]}",
    )

  def decide(self) -> dict[str, list[_Plan]]:
    """Evaluates `closed_jaxpr` once and builds plans for every property."""
    by_property: dict[str, list[_Plan]] = {
        LINEARITY: [],
        BATCH: [],
        SHIFT_RULE: [],
    }
    flat_args, candidates = self._build_candidates()
    if not candidates:
      return by_property
    in_states = [
        tuple(cand.in_states[leaf_i] for cand in candidates)
        for leaf_i in range(len(flat_args))
    ]
    const_tuple = tuple(cand.const_state for cand in candidates)
    try:
      out_values, out_states = jaxpr_eval.evaluate(
          self.closed_jaxpr,
          flat_args,
          in_states,
          rule=_batched_rule(candidates, self._add_note, self.deadline),
          const_state=lambda v: const_tuple,
          not_evaluated=jaxpr_eval.OPAQUE_PRIMITIVES,
      )
    except _BudgetExceededError:
      self.budget_exceeded = True
      return by_property
    except _AllFailedError:
      return by_property
    except jaxpr_eval.UndecidedError as e:
      self._note_alive(candidates, f"undecided:{e}")
      return by_property
    # Reference code is untrusted; a failed evaluation decides nothing.
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._note_alive(candidates, findings.format_error("analysis_error", e))
      return by_property
    if len(out_states) != self.output_count:
      self._note_alive(candidates, "output_count_mismatch")
      return by_property
    for k, cand in enumerate(candidates):
      if cand.failed is not None:
        continue
      plan = self._plan_for_candidate(
          cand, [s[k] for s in out_states], out_values
      )
      if plan is not None:
        by_property[cand.prop].append(plan)
    return by_property


def _judged_shift_state(state: Any, value: Any, margin: float) -> str | None:
  """Returns how the runner checks an output of a shift plan.

  The runner allows the margin plus _SHIFT_OUTPUT_ULPS units of roundoff of
  the output scale for a shifted output, and the margin times
  max(1, max |output|) plus the same output term for an invariant output.
  The bound may use half the output term: it counts the rounding of the
  analysis jaxpr, and the other half stays for a kernel that rounds in a
  different order.

  Args:
    state: The shift state of the output.
    value: The output in the analysis run.
    margin: The rule margin.

  Returns:
    `_CONST`, `_INVARIANT` or `_SHIFTED` for an output that the runner
    checks that way, `_AMPLIFIED` for a loose output whose bound is above
    the tolerance, or None for any other state.
  """
  if state in (_CONST, _INVARIANT, _SHIFTED):
    return state
  if not isinstance(state, _Loose):
    return None
  size = _max_finite(kernel_run.as_float64(value))
  absolute, relative = _gain(state)
  bound = absolute + _times(relative, size)
  limit = 1.0 if state.shifted else max(1.0, size)
  if margin > 0.0 and kernel_run.is_float(value):
    # The runner scales its output term by max(|b|, |expected|).
    scale = size
    if state.shifted:
      scale = max(size, _max_finite(kernel_run.as_float64(value) + SHIFT))
    unit = _unit_roundoff(value)
    limit += 0.5 * _SHIFT_OUTPUT_ULPS * unit * scale / margin
  if not bound <= limit:
    return _AMPLIFIED
  return _SHIFTED if state.shifted else _INVARIANT


def _normal_or_zero(x: np.ndarray, info: Any) -> np.ndarray:
  magnitude = np.abs(x)
  return (magnitude == 0) | (
      (magnitude >= float(info.tiny)) & (magnitude <= float(info.max))
  )


def _scaled_input(value: Any, exponent: int) -> np.ndarray | None:
  """Scales `value` by 2^exponent, or returns None if it leaves the range."""
  array = np.asarray(value)
  dtype = jax.dtypes.canonicalize_dtype(array.dtype)
  info = _float_info(array)
  arr64 = kernel_run.as_float64(array)
  magnitude = np.abs(arr64)
  nonzero = magnitude[magnitude > 0]
  if nonzero.size and (
      nonzero.max() * 2.0**exponent > float(info.max)
      or nonzero.min() < float(info.tiny)
  ):
    return None
  return (arr64 * 2.0**exponent).astype(dtype)


@dataclasses.dataclass(frozen=True)
class _Mismatch:
  """The first, worst element where a run disagrees with the expectation."""

  output_index: int
  index: list[int]
  expected: float | int | bool | str
  got: float | int | bool | str
  count: int
  extra: dict[str, Any]


def _worst_index(bad: np.ndarray, size: np.ndarray) -> tuple[int, ...]:
  """Returns the index of the largest `size` among the `bad` elements."""
  flat = int(np.argmax(np.where(bad, size, -1.0)))
  return tuple(int(i) for i in np.unravel_index(flat, bad.shape))


def _worst(
    bad: np.ndarray, size: np.ndarray, expected: np.ndarray, got: np.ndarray
) -> tuple[list[int], float, float]:
  index = _worst_index(bad, size)
  return list(index), float(expected[index]), float(got[index])


def _compare_linearity(
    plan: _Plan, base: Sequence[np.ndarray], got: Sequence[np.ndarray]
) -> tuple[_Mismatch | None, int]:
  """Checks exact 2^(k d) scaling of each output.

  Args:
    plan: The linearity plan. `plan.expected` holds one degree per output.
    base: The outputs of the run on the given inputs.
    got: The outputs of the run on the scaled inputs.

  Returns:
    The first mismatch, or None if every judged element scales exactly, and
    the number of judged elements: elements that are zero or normal in the
    base run, in the scaled run and in the expected value.
  """
  skipped = 0
  judged = 0
  for index, (b, g, degree) in enumerate(zip(base, got, plan.expected)):
    if not kernel_run.is_float(b):
      continue
    info = jnp.finfo(b.dtype)
    b64, g64 = kernel_run.as_float64(b), kernel_run.as_float64(g)
    with np.errstate(all="ignore"):
      # ldexp gives infinity where 2^(k d) overflows; skip elements that enter
      # subnormal/overflow range or underflow to zero in either direction.
      shift = SCALE_EXPONENT * int(degree)
      # 2^±_LDEXP_LIMIT moves every nonzero finite float64 out of range, so
      # the clip does not change the result. It keeps a huge degree inside
      # the integer range of np.ldexp.
      ldexp_shift = max(-_LDEXP_LIMIT, min(_LDEXP_LIMIT, shift))
      expected = np.ldexp(b64, ldexp_shift)
      unscaled = np.ldexp(g64, -ldexp_shift)
      # A base value of tiny can be an exact value below tiny that rounded
      # up on the coarser subnormal grid. Its scaled value rounds on a finer
      # grid, so for a scale up it must be checked like a zero.
      unscaled_ok = (
          (np.abs(b64) > float(info.tiny))
          | (shift <= 0)
          | (_normal_or_zero(unscaled, info) & ((g64 == 0) == (unscaled == 0)))
      )
      valid = (
          np.isfinite(b64)
          & np.isfinite(g64)
          & _normal_or_zero(b64, info)
          & _normal_or_zero(g64, info)
          & _normal_or_zero(expected, info)
          & ((b64 == 0) == (expected == 0))
          & unscaled_ok
          # The same holds for a scaled value of tiny under a scale down.
          & ((shift >= 0) | (np.abs(g64) != float(info.tiny)))
      )
    skipped += int(valid.size - valid.sum())
    judged += int(valid.sum())
    bad = valid & (g64 != expected)
    if bad.any():
      where, want, have = _worst(bad, np.abs(g64 - expected), expected, g64)
      return (
          _Mismatch(
              index,
              where,
              want,
              have,
              int(bad.sum()),
              {"degree": int(degree), "skipped_elements": skipped},
          ),
          judged,
      )
  return None, judged


def _float_elements_match(
    want: np.ndarray, got: np.ndarray, tolerance: float
) -> np.ndarray:
  """Elementwise: NaN matches NaN, infinity matches itself, else within tol."""
  with np.errstate(all="ignore"):
    finite = np.isfinite(want) & np.isfinite(got)
    return (
        (np.isnan(want) & np.isnan(got))
        | (np.isinf(want) & (want == got))
        | (finite & (np.abs(got - want) <= tolerance))
    )


def _real_float_dtype(base: np.ndarray, got: np.ndarray) -> Any:
  """Returns a real float dtype for the tolerance of a complex comparison."""
  if kernel_run.is_complex(base):
    return base.real.dtype
  if kernel_run.is_float(base):
    return base.dtype
  # A non-float base paired with a complex result: use the result's precision.
  return got.real.dtype


def _finite_part_magnitude(value: np.ndarray) -> np.ndarray:
  """Returns max(|real|, |imag|) per element, counting only finite parts."""
  parts = []
  for part in (np.real(value), np.imag(value)):
    part64 = kernel_run.as_float64(part)
    parts.append(np.where(np.isfinite(part64), np.abs(part64), 0.0))
  return np.maximum(parts[0], parts[1])


def _compare_complex_output(
    index: int,
    base: np.ndarray,
    want: Any,
    got: np.ndarray,
    tolerance_of: Callable[[int, np.ndarray, np.ndarray], float],
) -> _Mismatch | None:
  """Compares a complex output: each part matches as a float."""
  wc = np.asarray(want, dtype=np.complex128)
  gc = np.asarray(got, dtype=np.complex128)
  base_arr = np.asarray(base)
  dtype = _real_float_dtype(base_arr, np.asarray(got))
  with np.errstate(all="ignore"):
    # Scale by the finite parts only. A NaN or infinite part, or an overflow
    # of abs() on a large finite complex128, must not drop the scale of the
    # finite part.
    base_mag = _finite_part_magnitude(base_arr).astype(dtype)
    want_abs = np.abs(wc)
    want_mag = np.where(
        np.isfinite(want_abs), want_abs, _finite_part_magnitude(wc)
    )
    tol = tolerance_of(index, base_mag, want_mag)
    finite = np.isfinite(wc) & np.isfinite(gc)
    # A partly non-finite element matches part by part, with the same
    # tolerance on the finite part.
    parts_ok = _float_elements_match(
        wc.real, gc.real, tol
    ) & _float_elements_match(wc.imag, gc.imag, tol)
    ok = np.where(finite, np.abs(gc - wc) <= tol, parts_ok)
    size = np.where(finite, np.abs(gc - wc), np.inf)
  bad = ~ok
  if not bad.any():
    return None
  where_idx = _worst_index(bad, size)
  return _Mismatch(
      index,
      list(where_idx),
      str(complex(wc[where_idx])),
      str(complex(gc[where_idx])),
      int(bad.sum()),
      {"tolerance": float(tol)},
  )


def _compare_exact_output(
    index: int, want: Any, got: np.ndarray
) -> _Mismatch | None:
  """Compares a non-float output, which must match exactly."""
  want_arr = np.asarray(want)
  got_arr = np.asarray(got)
  bad = got_arr != want_arr
  if not bad.any():
    return None
  where_idx = np.unravel_index(int(np.argmax(bad)), bad.shape)
  return _Mismatch(
      index,
      [int(i) for i in where_idx],
      want_arr[where_idx].item(),
      got_arr[where_idx].item(),
      int(bad.sum()),
      {},
  )


def _compare_float_output(
    index: int,
    base: np.ndarray,
    want: Any,
    got: np.ndarray,
    tolerance_of: Callable[[int, np.ndarray, np.ndarray], float],
) -> _Mismatch | None:
  """Compares a real float output within the tolerance."""
  w64, g64 = kernel_run.as_float64(want), kernel_run.as_float64(got)
  tolerance = tolerance_of(index, base, w64)
  ok = _float_elements_match(w64, g64, tolerance)
  with np.errstate(all="ignore"):
    finite = np.isfinite(w64) & np.isfinite(g64)
    size = np.where(finite, np.abs(g64 - w64), np.inf)
  bad = ~ok
  if not bad.any():
    return None
  where, e, h = _worst(bad, size, w64, g64)
  return _Mismatch(
      index, where, e, h, int(bad.sum()), {"tolerance": float(tolerance)}
  )


def _compare_close(
    base: Sequence[np.ndarray],
    got: Sequence[np.ndarray],
    expected_of: Callable[[int, np.ndarray], np.ndarray],
    tolerance_of: Callable[[int, np.ndarray, np.ndarray], float],
    skip: Collection[int] = (),
) -> _Mismatch | None:
  """Compares runs elementwise within a tolerance per output.

  Args:
    base: The outputs of the run on the given inputs.
    got: The outputs of the run on the transformed inputs.
    expected_of: Maps an output index and its base value to the expected value.
    tolerance_of: Maps an output index, its base value and its expected value to
      the absolute tolerance. Not used for non-float outputs, which must match
      exactly.
    skip: The indices of outputs that are not compared.

  Returns:
    The first mismatch, or None if every output matches.
  """
  for index, (b, g) in enumerate(zip(base, got)):
    if index in skip:
      continue
    want = expected_of(index, b)
    if kernel_run.is_complex(b) or kernel_run.is_complex(g):
      mismatch = _compare_complex_output(index, b, want, g, tolerance_of)
    elif not kernel_run.is_float(b):
      mismatch = _compare_exact_output(index, want, g)
    else:
      mismatch = _compare_float_output(index, b, want, g, tolerance_of)
    if mismatch is not None:
      return mismatch
  return None


def _max_finite(x: np.ndarray) -> float:
  finite = np.abs(x[np.isfinite(x)])
  return float(finite.max()) if finite.size else 0.0


def _permutation_tolerance(
    index: int, b: np.ndarray, want: np.ndarray
) -> float:
  """Returns elementwise tolerance for batch-permutation output checks."""
  del index
  u = kernel_run.unit_roundoff(b.dtype)
  return PERMUTATION_TOLERANCE_ULPS * u * _max_finite(want)


def _shift_overflow_reason(
    base: Sequence[np.ndarray],
    shifted: Mapping[int, np.ndarray],
    input_term: float,
) -> str | None:
  """Returns an UNKNOWN reason if a shifted output could overflow.

  Args:
    base: The outputs of the run on the given inputs.
    shifted: The float64 values of the outputs that the plan expects to move by
      SHIFT, by output index.
    input_term: The rounding margin of the shifted input.

  Returns:
    The reason for the first float output with a finite element that is
    above the largest finite value of its dtype after adding SHIFT and the
    tolerance of the output, or below its negative after adding SHIFT and
    subtracting the tolerance, or None.
  """
  for index, b64 in shifted.items():
    b = base[index]
    if not kernel_run.is_float(b):
      continue
    top = float(_float_info(b).max)
    with np.errstate(over="ignore", invalid="ignore"):
      want = b64 + SHIFT
      tol = _shift_tolerance(_SHIFTED, input_term, b, want)
      out = (want + tol > top) | (want - tol < -top)
    if np.any(np.isfinite(b64) & out):
      return f"{SHIFT_RULE}:output_{index}_leaves_range"
  return None


def _shift_recovery_reason(
    base: Sequence[np.ndarray],
    shifted: Mapping[int, np.ndarray],
    got: Sequence[np.ndarray],
    input_term: float,
) -> str | None:
  """Returns an UNKNOWN reason if a shifted output recovers from inf.

  A base element of -inf whose shifted value is finite but, less SHIFT and
  the tolerance, below the dtype range: the base run overflowed, and the
  shifted run did not. The same holds for +inf above the range.

  Args:
    base: The outputs of the run on the given inputs.
    shifted: The float64 values of the outputs that the plan expects to move by
      SHIFT, by output index.
    got: The outputs of the shifted run.
    input_term: The rounding margin of the shifted input.

  Returns:
    The reason for the first float output with such an element, or None.
  """
  for index, b64 in shifted.items():
    b, g = base[index], got[index]
    if not (kernel_run.is_float(b) and kernel_run.is_float(g)):
      continue
    g64 = kernel_run.as_float64(g)
    top = float(_float_info(b).max)
    tol = _shift_tolerance(_SHIFTED, input_term, b, g64)
    with np.errstate(over="ignore", invalid="ignore"):
      unshifted = g64 - SHIFT
      below = np.isfinite(g64) & (unshifted - tol < -top)
      above = np.isfinite(g64) & (unshifted + tol > top)
    if np.any(((b64 == -np.inf) & below) | ((b64 == np.inf) & above)):
      return f"{SHIFT_RULE}:output_{index}_leaves_range"
  return None


def _shift_tolerance(
    state: Any, input_term: float, b: np.ndarray, want: np.ndarray
) -> float:
  """Returns the absolute tolerance of one output of the shifted run.

  Args:
    state: The expected shift state of the output: shifted or invariant.
    input_term: The rounding margin of the shifted input.
    b: The base output, or for a complex output the magnitude of its parts.
    want: The expected output.

  Returns:
    The input margin plus a few units of roundoff of the output scale. An
    invariant output gets the input margin times its scale.
  """
  scale = max(_max_finite(kernel_run.as_float64(b)), _max_finite(want))
  output_term = _SHIFT_OUTPUT_ULPS * kernel_run.unit_roundoff(b.dtype) * scale
  if state == _SHIFTED:
    return input_term + output_term
  # An invariant output such as softmax changes in proportion to its value.
  # The floor of 1 keeps small outputs from a zero tolerance.
  return input_term * max(1.0, scale) + output_term


@dataclasses.dataclass
class _Runner:
  """Runs the kernel on transformed inputs and judges each plan."""

  fn: Callable[..., Any]
  args: Sequence[Any]
  base: Sequence[np.ndarray]
  scope: findings.Scope
  location: str
  vmap_semantics: bool = False

  def run(self, plan: _Plan) -> findings.Finding | str | None:
    """Runs one plan.

    Args:
      plan: The property to run.

    Returns:
      A finding, an UNKNOWN reason, or None if the property holds.
    """
    if plan.prop == LINEARITY:
      return self._linearity(plan)
    if plan.prop == BATCH:
      return self._batch(plan)
    return self._shift(plan)

  def _execute(self, args: Sequence[Any]) -> list[np.ndarray] | str:
    """Runs the kernel.

    Args:
      args: The transformed inputs.

    Returns:
      The outputs, or an UNKNOWN reason if the run fails or its outputs do
      not have the count and shapes of the base run.
    """
    try:
      got = kernel_run.run_interpret(
          self.fn, args, vmap_semantics=self.vmap_semantics
      )
    # Kernel code is untrusted; a failed run is UNKNOWN for the property.
    except Exception as e:  # pylint: disable=broad-exception-caught
      return findings.format_error("interpret_error", e)
    if len(got) != len(self.base):
      return f"output_count_mismatch:{len(got)}!={len(self.base)}"
    for index, (b, g) in enumerate(zip(self.base, got)):
      if np.shape(b) != np.shape(g):
        return f"output_shape_mismatch:{index}"
    return got

  def _finding(
      self,
      plan: _Plan,
      mismatch: _Mismatch,
      message: str,
      witness: dict[str, Any],
  ) -> findings.Finding:
    return findings.Finding(
        check=CHECK,
        rule=plan.prop,
        severity=findings.Severity.WARNING,
        scope=self.scope,
        location=f"{self.location} output {mismatch.output_index}",
        message=f"Report only. {message}",
        witness={
            "report_only": True,
            "inputs": list(plan.inputs),
            "decided_by": plan.how,
            "output_index": mismatch.output_index,
            "index": mismatch.index,
            "expected": mismatch.expected,
            "got": mismatch.got,
            "mismatched_elements": mismatch.count,
            **witness,
            **mismatch.extra,
        },
    )

  def _linearity(self, plan: _Plan) -> findings.Finding | str | None:
    """Runs the kernel with one input scaled by 2^SCALE_EXPONENT.

    Args:
      plan: The linearity plan.

    Returns:
      A finding, an UNKNOWN reason, or None if every output scales exactly.
    """
    (i,) = plan.inputs
    scaled = _scaled_input(self.args[i], SCALE_EXPONENT)
    if scaled is None:
      return f"{LINEARITY}:input_{i}_leaves_normal_range"
    args = list(self.args)
    args[i] = scaled
    got = self._execute(args)
    if isinstance(got, str):
      return f"{LINEARITY}:{got}"
    mismatch, judged = _compare_linearity(plan, self.base, got)
    if mismatch is None:
      return None if judged else f"{LINEARITY}:no_normal_elements"
    return self._finding(
        plan,
        mismatch,
        f"Scaling input {i} by 2^{SCALE_EXPONENT} does not scale output"
        f" {mismatch.output_index} by 2^"
        f"{SCALE_EXPONENT * mismatch.extra['degree']} exactly, though the"
        " output is homogeneous in that input.",
        {"scale": f"2^{SCALE_EXPONENT}"},
    )

  def _batch(self, plan: _Plan) -> findings.Finding | str | None:
    """Runs the kernel with axis 0 of some inputs permuted.

    Args:
      plan: The batch plan.

    Returns:
      A finding, an UNKNOWN reason, or None if the outputs are permuted the
      same way.
    """
    size = np.shape(self.args[plan.inputs[0]])[0]
    for index, b in enumerate(self.base):
      axis = plan.expected[index]
      if axis is not None and (axis >= np.ndim(b) or np.shape(b)[axis] != size):
        return f"{BATCH}:output_axis_mismatch:{index}"
    perm = np.random.default_rng(PERMUTATION_SEED).permutation(size)
    adjusted = size >= 2 and np.array_equal(perm, np.arange(size))
    if adjusted:
      perm = np.roll(perm, 1)
    args = [
        np.take(np.asarray(a), perm, axis=0) if j in plan.inputs else a
        for j, a in enumerate(self.args)
    ]
    got = self._execute(args)
    if isinstance(got, str):
      return f"{BATCH}:{got}"

    def expected_of(index: int, b: np.ndarray) -> np.ndarray:
      axis = plan.expected[index]
      return b if axis is None else np.take(b, perm, axis=axis)

    mismatch = _compare_close(
        self.base, got, expected_of, _permutation_tolerance
    )
    if mismatch is None:
      return None
    witness: dict[str, Any] = {
        "permutation_seed": PERMUTATION_SEED,
        "output_axis": plan.expected[mismatch.output_index],
    }
    if adjusted:
      witness["permutation"] = perm.tolist()
    return self._finding(
        plan,
        mismatch,
        f"Permuting axis 0 of inputs {list(plan.inputs)} does not permute"
        f" output {mismatch.output_index} the same way, though no op mixes"
        " values along that axis.",
        witness,
    )

  def _shift(self, plan: _Plan) -> findings.Finding | str | None:
    """Runs the kernel with SHIFT added to one input.

    Args:
      plan: The shift plan.

    Returns:
      A finding, an UNKNOWN reason, or None if every output stays the same or
      moves by SHIFT, as `plan.expected` says.
    """
    (i,) = plan.inputs
    x = np.asarray(self.args[i])
    dtype = jax.dtypes.canonicalize_dtype(x.dtype)
    x64 = kernel_run.as_float64(x)
    largest = _max_finite(x64)
    if largest + SHIFT > float(_float_info(x).max):
      return f"{SHIFT_RULE}:input_{i}_leaves_range"
    # Rounding x + SHIFT moves each input by up to u_in * (SHIFT + largest).
    # The outputs move by about as much: log-sum-exp by at most that, softmax
    # by at most that times its value.
    input_term = _shift_input_term(x.dtype, largest)
    if input_term >= 1.0:
      return f"{SHIFT_RULE}:input_{i}_precision_too_low"
    shifted = {
        index: kernel_run.as_float64(b)
        for index, (state, b) in enumerate(zip(plan.expected, self.base))
        if state == _SHIFTED
    }
    reason = _shift_overflow_reason(self.base, shifted, input_term)
    if reason is not None:
      return reason
    args = list(self.args)
    args[i] = (x64 + SHIFT).astype(dtype)
    got = self._execute(args)
    if isinstance(got, str):
      return f"{SHIFT_RULE}:{got}"
    reason = _shift_recovery_reason(self.base, shifted, got, input_term)
    if reason is not None:
      return reason

    def expected_of(index: int, b: np.ndarray) -> np.ndarray:
      return shifted[index] + SHIFT if index in shifted else b

    def tolerance_of(index: int, b: np.ndarray, want: np.ndarray) -> float:
      return _shift_tolerance(plan.expected[index], input_term, b, want)

    mismatch = _compare_close(
        self.base,
        got,
        expected_of,
        tolerance_of,
        skip={
            index
            for index, state in enumerate(plan.expected)
            if state == _AMPLIFIED
        },
    )
    if mismatch is None:
      return None
    return self._shift_finding(plan, mismatch)

  def _shift_finding(
      self, plan: _Plan, mismatch: _Mismatch
  ) -> findings.Finding:
    """Returns the finding of a shift run that does not match the plan."""
    (i,) = plan.inputs
    want = (
        "shift by the same constant"
        if plan.expected[mismatch.output_index] == _SHIFTED
        else "stay the same"
    )
    got_str = (
        f"{mismatch.got:g}"
        if isinstance(mismatch.got, float)
        else str(mismatch.got)
    )
    return self._finding(
        plan,
        mismatch,
        f"Adding {SHIFT:g} to input {i} changes output"
        f" {mismatch.output_index} to {got_str} at {mismatch.index}."
        f" The output should {want}. A softmax or log-sum-exp that does not"
        " subtract the running max overflows like this.",
        {"shift": SHIFT},
    )


def _run_scope(
    scope: findings.Scope,
    source: str,
    generated: bool,
    *,
    vmap_semantics: bool = False,
) -> findings.Scope:
  """Returns `scope` augmented with the assumptions for a metamorphic run."""
  assumptions = [
      (
          "report only: the property check is a model of floating-point"
          " rounding, not a proof"
      ),
      f"applicability decided from the {source} jaxpr",
      "kernel ran on CPU in Pallas TPU interpret mode",
      "verdict covers the given inputs only",
  ]
  if generated:
    assumptions.append("inputs: seeded random")
  if vmap_semantics:
    assumptions.append(
        "vmapped grid axes marked parallel, as the TPU lowering does"
    )
  return dataclasses.replace(
      scope, assumptions=scope.assumptions + tuple(assumptions)
  )


def _check_result(
    scope: findings.Scope,
    start: float,
    verdict: findings.Verdict,
    reasons: Sequence[str],
    found: Sequence[findings.Finding] = (),
) -> findings.CheckResult:
  """Builds a `CheckResult` for the metamorphic check."""
  return findings.CheckResult(
      check=CHECK,
      verdict=verdict,
      scope=scope,
      findings=tuple(found),
      reasons=tuple(reasons),
      elapsed_s=time.monotonic() - start,
  )


def _execute_plans(
    runner: _Runner,
    plans: Sequence[_Plan],
    verdicts: list[findings.Verdict],
    reasons: list[str],
    deadline: float,
) -> tuple[list[findings.Verdict], list[str], list[findings.Finding]]:
  """Runs each planned metamorphic check while within `deadline`."""
  found: list[findings.Finding] = []
  for plan in plans:
    if time.monotonic() >= deadline:
      reasons.append(f"{plan.prop}:budget_exceeded")
      verdicts.append(findings.Verdict.UNKNOWN)
      continue
    outcome = runner.run(plan)
    label = f"{plan.prop}:inputs={list(plan.inputs)}"
    if isinstance(outcome, findings.Finding):
      found.append(outcome)
      verdicts.append(findings.Verdict.FINDING)
      reasons.append(f"{label}:finding ({plan.how})")
    elif isinstance(outcome, str):
      verdicts.append(findings.Verdict.UNKNOWN)
      reasons.append(outcome)
    else:
      verdicts.append(findings.Verdict.BOUNDED_PASS)
      reasons.append(f"{label}:pass ({plan.how})")
  return verdicts, reasons, found


def run(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    scope: findings.Scope,
    *,
    reference: Callable[..., Any] | None,
    budget_s: float,
    input_seed: int = 0,
) -> findings.CheckResult:
  """Runs the metamorphic properties that apply to a kernel.

  Args:
    fn: The kernel wrapper.
    example_args: Arrays, or `jax.ShapeDtypeStruct` values that are replaced
      with seeded random arrays.
    scope: Shapes, target and assumptions of the run.
    reference: A plain JAX function with the same signature and outputs, used
      only to decide which properties apply. None uses the kernel jaxpr.
    budget_s: Time budget in seconds, checked between kernel runs.
    input_seed: Seed for the random inputs.

  Returns:
    FINDING if a property fails, UNKNOWN if a run fails or the budget runs
    out, OUT_OF_SCOPE if no property applies, else BOUNDED_PASS.
  """
  start = time.monotonic()
  deadline = start + budget_s
  args, generated = kernel_run.concrete_args(example_args, input_seed)
  source = "kernel" if reference is None else "reference"
  try:
    kernel_jaxpr = jaxpr_util.trace(fn, args)
    analysis_jaxpr = (
        kernel_jaxpr if reference is None else jaxpr_util.trace(reference, args)
    )
  # Kernel and reference code are untrusted; a trace failure is UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _check_result(
        _run_scope(scope, source, generated),
        start,
        findings.Verdict.UNKNOWN,
        [findings.format_error("trace_error", e)],
    )
  calls = jaxpr_util.pallas_calls(kernel_jaxpr)
  vmap_semantics = kernel_run.needs_vmap_semantics(calls)
  result_scope = _run_scope(
      scope, source, generated, vmap_semantics=vmap_semantics
  )
  if time.monotonic() >= deadline:
    return _check_result(
        result_scope,
        start,
        findings.Verdict.UNKNOWN,
        ["budget_exceeded_before_base_run"],
    )
  kernel_body = jaxpr_util.as_jaxpr(kernel_jaxpr)
  output_count = 0 if kernel_body is None else len(kernel_body.outvars)
  decider = _Decider(analysis_jaxpr, args, source, output_count, deadline)
  by_property = decider.decide()
  reasons = list(decider.notes)
  if decider.budget_exceeded:
    return _check_result(
        result_scope,
        start,
        findings.Verdict.UNKNOWN,
        reasons + ["budget_exceeded_before_base_run"],
    )
  verdicts = []
  plans: list[_Plan] = []
  for prop, prop_plans in by_property.items():
    if not prop_plans:
      reasons.append(f"{prop}:out_of_scope")
      verdicts.append(findings.Verdict.OUT_OF_SCOPE)
    else:
      plans.extend(prop_plans[:_MAX_RUNS_PER_PROPERTY])
      # Name each plan over the run limit, so the result shows what did not
      # run.
      reasons.extend(
          f"{prop}:inputs={list(p.inputs)}:skipped_run_limit"
          for p in prop_plans[_MAX_RUNS_PER_PROPERTY:]
      )
  if not plans:
    return _check_result(
        result_scope, start, findings.Verdict.OUT_OF_SCOPE, reasons
    )
  if time.monotonic() >= deadline:
    return _check_result(
        result_scope,
        start,
        findings.Verdict.UNKNOWN,
        reasons + ["budget_exceeded_before_base_run"],
    )
  try:
    base = kernel_run.run_interpret(fn, args, vmap_semantics=vmap_semantics)
  # Kernel code is untrusted; without a base run nothing can be compared.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return _check_result(
        result_scope,
        start,
        findings.Verdict.UNKNOWN,
        reasons + [findings.format_error("interpret_error", e)],
    )
  runner = _Runner(
      fn,
      args,
      base,
      result_scope,
      kernel_run.pallas_calls_location(calls),
      vmap_semantics=vmap_semantics,
  )
  verdicts, reasons, found = _execute_plans(
      runner, plans, verdicts, reasons, deadline
  )
  return _check_result(
      result_scope, start, findings.combine_verdicts(verdicts), reasons, found
  )
