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
"""rounding_bound: checks kernel vs reference error against a rounding bound.

Report only. Findings have severity WARNING. The bound is a model of worst-case
rounding, not a proof.

The check evaluates the reference on the given inputs one equation at a time
and carries a worst-case absolute error bound for every float value. It
carries two bounds. The reference bound models the reference as it runs on the
CPU: each equation rounds with the unit roundoff of its own dtype. The kernel
bound models the kernel: each equation rounds with the unit roundoff of the
kernel's compute dtype, and on a TPU target a float32 `dot_general` at DEFAULT
precision also rounds its operands to bfloat16. A `dot_general` with an
explicit algorithm also rounds its operands and its accumulation to the types
of that algorithm, as the CPU does. The rules:

  add, sub, mul, dot_general, reduce_sum, cumsum
      Absolute value propagation. The rounding term of a reduce_sum, cumsum or
      dot_general over n terms is gamma_n * sum(|terms|) with
      gamma_n = n u / (1 - n u), for any order of the terms of that op. A
      binary add or sub charges u * (|a| + |b|) on its computed operands, so it
      holds for any order of that one op. A sub is an add with one negated
      term. The bound does not cover a kernel that reorders a chain of binary
      adds and subs: a cancelled partial sum hides the size of its terms.
  div, exp, log, sqrt, rsqrt, integer_pow, tanh, logistic, erf
      First-order perturbation bounds that use the computed operands, for
      example |exp(a) - exp(a')| <= exp(a) * expm1(e) when |a - a'| <= e.
      Division and the square roots give an infinite bound when the error can
      reach the pole. Transcendental ops add TRANSCENDENTAL_ULPS of rounding.
  select_n, reshape, slice and other data movement
      The bound moves with the data.
  max, reduce_max, cummax, min, reduce_min, cummin
      The largest operand bound, because a small error can change which
      operand is selected. These bounds stay in float64, so a tiny bound is
      not flushed to zero, and a reduction over an empty axis has bound 0.

Any other primitive, or a comparison whose operands are closer than their
error bounds, makes the check UNKNOWN with the reason.

The kernel runs once on the CPU in Pallas TPU interpret mode. An output element
is a finding when |kernel - reference| > SAFETY_FACTOR * (reference bound +
kernel bound). Elements with an infinite bound are counted and not judged. A
non-finite reference element with a zero bound (for example a -inf mask or a
NaN fill value) is judged exactly: the kernel must give the same value. Other
non-finite reference elements are counted in a reason and not judged.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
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
from xprof.xparity.formal import precision_lint

CHECK = "rounding_bound"
SAFETY_FACTOR = 2.0
TRANSCENDENTAL_ULPS = 4.0

_BF16_UNIT_ROUNDOFF = 2.0**-8
_MESSAGE_PRECISION = 4

# Equations whose float result is rounded in the kernel's compute dtype.
_ROUNDING_PRIMITIVES = precision_lint.DOT_PRIMITIVES | frozenset({
    "add",
    "sub",
    "mul",
    "div",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log1p",
    "reduce_sum",
    "cumsum",
    "rsqrt",
    "sqrt",
    "tanh",
    "logistic",
    "erf",
    "integer_pow",
    "square",
    "pow",
    "addupdate",
})
# Ops whose bound is the same op applied to the operand bounds.
_MOVEMENT = frozenset({
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "slice",
    "dynamic_slice",
    "dynamic_update_slice",
    "concatenate",
    "pad",
    "rev",
    "copy",
    "copy_p",
    "gather",
    "select_n",
    "stop_gradient",
    "optimization_barrier",
})
# Primitives whose body the check cannot see, or that run host code. They are
# not run, and any use of them is UNKNOWN. A `pallas_call` in the reference is
# opaque here too: only the kernel runs in interpret mode.
_OPAQUE_PRIMITIVES = jaxpr_eval.OPAQUE_PRIMITIVES | frozenset({"pallas_call"})
# `_power_bound` uses the mean value bound when e < this * base, where
# (base + e)**y - base**y can round to 0.
_SMALL_RELATIVE_ERROR = 1e-4


@dataclasses.dataclass(frozen=True)
class _Model:
  """How one computation rounds.

  Attributes:
    unit_roundoff: The unit roundoff of every equation, or None to use the unit
      roundoff of each equation's dtype.
    dot_operand_dtypes: Float dtypes to which a `dot_general` may cast its
      operands first. Each operand gets the largest cast error over them.
  """

  unit_roundoff: float | None
  dot_operand_dtypes: tuple[Any, ...] = ()

  @property
  def dot_operand_roundoff(self) -> float:
    """The largest unit roundoff of `dot_operand_dtypes`, or 0 for none."""
    return max(
        (kernel_run.unit_roundoff(d) for d in self.dot_operand_dtypes),
        default=0.0,
    )

  def roundoff(self, dtype: Any) -> float:
    if self.unit_roundoff is not None:
      return self.unit_roundoff
    return kernel_run.unit_roundoff(dtype)


@dataclasses.dataclass(frozen=True)
class _Op:
  """One float equation as a bound handler sees it, for one model.

  Attributes:
    eqn: The equation.
    operands: The operand values, float64 for float operands.
    bounds: The operand error bounds, None for non-float operands.
    value: The result as float64.
    u: The unit roundoff of the result for this model.
    model: The model.
    ref_bounds: Reference error bounds (`|r - x*| <= ref_bound`) used to shift
      operand magnitudes, domain, pole, and discontinuity checks for
      non-reference models (`m > 0`) without double-counting `e_ref` into
      propagated equation errors.
  """

  eqn: Any
  operands: list[np.ndarray]
  bounds: list[np.ndarray | None]
  value: np.ndarray
  u: float
  model: _Model
  ref_bounds: Sequence[np.ndarray | None] = ()

  def bound(self, i: int) -> np.ndarray:
    b = self.bounds[i]
    return np.zeros(np.shape(self.operands[i])) if b is None else b

  def ref_bound(self, i: int) -> np.ndarray:
    if not self.ref_bounds:
      return np.zeros(np.shape(self.operands[i]))
    b = self.ref_bounds[i]
    return np.zeros(np.shape(self.operands[i])) if b is None else b

  def margin(self, i: int) -> np.ndarray:
    """Returns `e_ref + e_model`, the max shift from `operands[i]`."""
    return self.ref_bound(i) + self.bound(i)

  def rounding(self, ulps: float = 1.0) -> np.ndarray:
    return ulps * self.u * np.abs(self.value)


def _dtype_of(atom: Any) -> Any:
  return getattr(getattr(atom, "aval", None), "dtype", None)


def _value_dtype(value: Any, atom: Any) -> Any:
  """Returns the dtype of `value`, or the aval dtype of `atom` if it has none.

  The check uses `is None` and not truthiness: a plain `np.dtype` has no
  fields, so `bool(np.dtype("float32"))` is False.

  Args:
    value: A runtime value, for example an array or a bare Python float.
    atom: The jaxpr atom of `value`.
  """
  dtype = getattr(value, "dtype", None)
  if dtype is None:
    return _dtype_of(atom)
  return dtype


def _is_float_value(value: Any) -> bool:
  """Returns whether `value` is a real float array or a bare Python float."""
  return kernel_run.is_float(value) or isinstance(value, float)


def _sub_jaxpr_has_float_or_opaque(eqn: Any) -> bool:
  """True if any nested jaxpr of `eqn` has float/complex or opaque ops."""
  for _, sub in jaxpr_util.sub_jaxprs(eqn):
    for _, inner, _ in jaxpr_util.walk_jaxprs(sub):
      if any(
          kernel_run.is_float_dtype(_dtype_of(a))
          or kernel_run.is_complex_dtype(_dtype_of(a))
          for a in (*inner.invars, *inner.outvars)
      ):
        return True
      for sub_eqn in inner.eqns:
        if sub_eqn.primitive.name in _OPAQUE_PRIMITIVES:
          return True
        if any(
            kernel_run.is_float_dtype(_dtype_of(a))
            or kernel_run.is_complex_dtype(_dtype_of(a))
            for a in (*sub_eqn.invars, *sub_eqn.outvars)
        ):
          return True
  return False


def _json_float(value: float) -> float | None:
  """Converts non-finite floats to None for RFC-8259 JSON compliance."""
  return value if math.isfinite(value) else None


def _transcendental(op: _Op) -> np.ndarray:
  return op.rounding(TRANSCENDENTAL_ULPS)


def _exact_infinite_sum(op: _Op) -> np.ndarray:
  """Returns where an add gives an infinity with no error.

  The sum is exact where one operand is an infinity with no error, and the
  other operand is the same infinity with no error, or a finite value that
  stays inside the finite range of the result dtype. This keeps a masked
  `-inf` exact through `s - max(s)` or `s + mask`.

  Args:
    op: The `add` or `sub` equation and its operand bounds.
  """
  largest = float(jnp.finfo(_dtype_of(op.eqn.outvars[0])).max)
  infinite, finite = [], []
  for i, x in enumerate(op.operands[:2]):
    margin = op.margin(i)
    infinite.append(np.isinf(x) & (margin == 0))
    finite.append(np.isfinite(x) & (np.abs(x) + margin <= largest))
  return np.isinf(op.value) & (
      (infinite[0] & (infinite[1] | finite[1])) | (finite[0] & infinite[1])
  )


def _bound_add(op: _Op) -> np.ndarray:
  a, b = np.abs(op.operands[0]), np.abs(op.operands[1])
  ea, eb = op.bound(0), op.bound(1)
  bound = ea + eb + op.u * (a + op.margin(0) + b + op.margin(1))
  return np.where(_exact_infinite_sum(op), 0.0, bound)


def _bound_sub(op: _Op) -> np.ndarray:
  """Bounds a - b as a + (-b).

  The rounding term uses |a| + |b|, not |a - b|. A kernel that reorders this
  sub with one more term can round a large partial result, even when a - b
  cancels exactly. Longer reordered chains are not covered (see the module
  docstring).

  Args:
    op: The `sub` equation and its operand bounds.

  Returns:
    The bound of each result element.
  """
  return _bound_add(op)


def _bound_mul(op: _Op) -> np.ndarray:
  a = np.abs(op.operands[0]) + op.ref_bound(0)
  b = np.abs(op.operands[1]) + op.ref_bound(1)
  ea, eb = op.bound(0), op.bound(1)
  return a * eb + b * ea + ea * eb + op.rounding()


def _bound_div(op: _Op) -> np.ndarray:
  """Bounds a / b using `e_ref + e_model` margin to guard against the pole."""
  ea, eb = op.bound(0), op.bound(1)
  r_ea, r_eb = op.ref_bound(0), op.ref_bound(1)
  abs_b = np.abs(op.operands[1])
  base_b = abs_b - r_eb
  denominator = base_b - eb
  safe_den = np.where(denominator > 0, denominator, 1.0)
  safe_base = np.where(base_b > 0, base_b, 1.0)
  ratio = np.where(
      (r_ea > 0) | (r_eb > 0),
      np.maximum(np.abs(op.value), (np.abs(op.operands[0]) + r_ea) / safe_base),
      np.abs(op.value),
  )
  moved = np.where(denominator > 0, (ea + ratio * eb) / safe_den, np.inf)
  return moved + op.rounding()


def _bound_same(op: _Op) -> np.ndarray:
  return op.bound(0)


def _bound_sign(op: _Op) -> np.ndarray:
  """Bounds sign(a): 0 if neither ref nor model can reach zero, else 2.

  An infinite margin means the operand may be NaN, so the bound is infinite.

  Args:
    op: The `sign` equation and its operand bounds.

  Returns:
    The bound of each result element.
  """
  margin = op.margin(0)
  crossing = np.where(
      (margin == 0) | (np.abs(op.operands[0]) > margin), 0.0, 2.0
  )
  return np.where(np.isfinite(margin), crossing, np.inf)


def _bound_exp(op: _Op) -> np.ndarray:
  a = op.operands[0] + op.ref_bound(0)
  e = op.bound(0)
  moved = np.where(e <= 1, np.exp(a) * np.expm1(e), np.exp(a + e))
  return moved + _transcendental(op)


def _bound_exp2(op: _Op) -> np.ndarray:
  a = op.operands[0] + op.ref_bound(0)
  e = op.bound(0)
  moved = np.where(
      e <= 1, np.exp2(a) * np.expm1(e * math.log(2.0)), np.exp2(a + e)
  )
  return moved + _transcendental(op)


def _log_bound(op: _Op, base: np.ndarray) -> np.ndarray:
  """Bounds a log of `base`, where `base` is the operand of the log.

  The moved error is -log1p(-e / base). The bound is infinite where
  base - e <= 0, because the error can reach the pole at 0.

  Args:
    op: The `log` or `log1p` equation and its operand bounds.
    base: The argument of the log, already shifted by the reference bound.

  Returns:
    The bound of each result element.
  """
  e = op.bound(0)
  low = base - e
  ratio = np.where(low > 0, e / np.where(base > 0, base, 1.0), 0.0)
  moved = np.where(low > 0, -np.log1p(-ratio), np.inf)
  return moved + _transcendental(op)


def _bound_log(op: _Op) -> np.ndarray:
  """Bounds log(a): infinite if a - (e_ref + e) <= 0."""
  return _log_bound(op, op.operands[0] - op.ref_bound(0))


def _bound_log1p(op: _Op) -> np.ndarray:
  """Bounds log1p(a): infinite if 1 + a - (e_ref + e) <= 0."""
  return _log_bound(op, 1.0 + op.operands[0] - op.ref_bound(0))


def _bound_sqrt(op: _Op) -> np.ndarray:
  """Bounds sqrt(a): infinite if a - (e_ref + e) < 0."""
  a, e = op.operands[0], op.bound(0)
  base = a - op.ref_bound(0)
  low = base - e
  in_domain = low >= 0
  safe_base = np.where(in_domain, np.maximum(base, 0.0), 0.0)
  safe_low = np.where(in_domain, low, 0.0)
  denominator = np.sqrt(safe_base) + np.sqrt(safe_low)
  sqrt_e = np.sqrt(np.maximum(e, 0.0))
  quotient = np.where(
      denominator > 0, e / np.where(denominator > 0, denominator, 1.0), sqrt_e
  )
  moved = np.where(in_domain, np.minimum(quotient, sqrt_e), np.inf)
  return moved + _transcendental(op)


def _bound_rsqrt(op: _Op) -> np.ndarray:
  """Bounds rsqrt(a): infinite if a - (e_ref + e) <= 0."""
  a, e = op.operands[0], op.bound(0)
  base = a - op.ref_bound(0)
  low = base - e
  safe_low = np.where(low > 0, low, 1.0)
  safe_base = np.where(low > 0, base, 1.0)
  moved = np.where(low > 0, safe_low**-0.5 - safe_base**-0.5, np.inf)
  return moved + _transcendental(op)


def _bound_lipschitz(slope: float) -> Callable[[_Op], np.ndarray]:
  def bound(op: _Op) -> np.ndarray:
    return slope * op.bound(0) + _transcendental(op)

  return bound


def _power_bound(
    a: np.ndarray,
    e: np.ndarray,
    y: int,
    ref_e: np.ndarray | None = None,
) -> np.ndarray:
  """Bounds |a^y - a'^y| for |a - a'| <= e, shifted by `ref_e` for exact x*.

  When e is very small next to the base, base + e can round to the base, so
  the direct difference is 0. Then the mean value bound
  |y| * max(|t|)**(y - 1) * e over the interval is used. It has no
  cancellation and is never smaller than the true difference.

  Args:
    a: The computed operand.
    e: The error bound of the operand.
    y: The integer power.
    ref_e: The reference error bound, which shifts the operand magnitude.

  Returns:
    The bound of each element, infinite where the interval reaches 0 and y < 0.
  """
  magnitude = np.abs(a)
  offset = 0.0 if ref_e is None else ref_e
  if y == 0:
    return np.zeros_like(magnitude)
  if y > 0:
    base = magnitude + offset
    direct = (base + e) ** y - base**y
    slope = y * (base + e) ** (y - 1) * e
    return np.where(e < _SMALL_RELATIVE_ERROR * base, slope, direct)
  base = magnitude - offset
  low = base - e
  safe_low = np.where(low > 0, low, 1.0)
  safe_base = np.where(low > 0, base, 1.0)
  direct = safe_low**y - safe_base**y
  # |y| * low**(y - 1) * e, in an order that does not overflow or underflow
  # when low**y is finite.
  slope = safe_low**y * (-y * (e / safe_low))
  moved = np.where(e < _SMALL_RELATIVE_ERROR * safe_base, slope, direct)
  return np.where(low > 0, moved, np.inf)


def _bound_integer_pow(op: _Op) -> np.ndarray:
  y = int(op.eqn.params["y"])
  moved = _power_bound(op.operands[0], op.bound(0), y, op.ref_bound(0))
  return moved + kernel_run.gamma(abs(y), op.u) * np.abs(op.value)


def _bound_square(op: _Op) -> np.ndarray:
  return (
      _power_bound(op.operands[0], op.bound(0), 2, op.ref_bound(0))
      + op.rounding()
  )


def _bound_clamp(op: _Op) -> np.ndarray:
  return np.maximum(np.maximum(op.bound(0), op.bound(1)), op.bound(2))


def _bound_select_extreme(op: _Op) -> np.ndarray:
  """Bounds min(a, b) or max(a, b) by max(e_a, e_b)."""
  return np.maximum(op.bound(0), op.bound(1))


def _bound_reduce_extreme(op: _Op) -> np.ndarray:
  """Bounds a minimum or maximum over axes by the largest bound over them.

  An empty axis gives bound 0, not an error.

  Args:
    op: The `reduce_min` or `reduce_max` equation and its operand bounds.

  Returns:
    The bound of each result element.
  """
  axes = tuple(int(a) for a in op.eqn.params["axes"])
  return np.max(op.bound(0), axis=axes, initial=0.0) if axes else op.bound(0)


def _bound_cumulative_extreme(op: _Op) -> np.ndarray:
  """Bounds a running minimum or maximum by the running maximum of bounds."""
  axis = int(op.eqn.params["axis"])
  e = op.bound(0)
  if op.eqn.params.get("reverse", False):
    return np.flip(np.maximum.accumulate(np.flip(e, axis), axis=axis), axis)
  return np.maximum.accumulate(e, axis=axis)


def _bound_reduce_sum(op: _Op) -> np.ndarray:
  """Bounds a sum over axes: moved errors plus gamma_{n-1} rounding."""
  axes = tuple(int(a) for a in op.eqn.params["axes"])
  a = op.operands[0]
  n = int(np.prod([a.shape[ax] for ax in axes])) if axes else 1
  e = op.bound(0)
  # The sum rounds the computed terms, whose magnitude is up to |a| + e_ref + e.
  return np.sum(e, axis=axes) + kernel_run.gamma(n - 1, op.u) * np.sum(
      np.abs(a) + op.margin(0), axis=axes
  )


def _bound_cumsum(op: _Op) -> np.ndarray:
  """Bounds a running sum: moved errors plus gamma_{n-1} rounding."""
  axis = int(op.eqn.params["axis"])
  reverse = bool(op.eqn.params.get("reverse", False))
  a = op.operands[0]

  def running(x: np.ndarray) -> np.ndarray:
    if reverse:
      return np.flip(np.cumsum(np.flip(x, axis), axis=axis), axis)
    return np.cumsum(x, axis=axis)

  n = a.shape[axis]
  e = op.bound(0)
  return running(e) + kernel_run.gamma(n - 1, op.u) * running(
      np.abs(a) + op.margin(0)
  )


def _dot_algorithm_types(eqn: Any) -> tuple[Any, Any, Any] | None:
  """Returns the types that an explicit dot algorithm uses on the CPU.

  JAX casts each operand to a type that the algorithm supports, and
  accumulates in the accumulation type of the algorithm.

  Args:
    eqn: A `dot_general` equation.

  Returns:
    (lhs dtype, rhs dtype, accumulation dtype or None), or None when the
    equation has no explicit algorithm.
  """
  precision = eqn.params.get("precision")
  if isinstance(precision, jax.lax.DotAlgorithm):
    return (
        precision.lhs_precision_type,
        precision.rhs_precision_type,
        precision.accumulation_type,
    )
  if (
      not isinstance(precision, jax.lax.DotAlgorithmPreset)
      or precision == jax.lax.DotAlgorithmPreset.DEFAULT
  ):
    return None

  def operand_type(atom: Any, supported: Sequence[Any] | None) -> Any:
    dtype = _dtype_of(atom)
    if supported is None or np.dtype(dtype) in supported:
      return dtype
    return supported[0]

  return (
      operand_type(eqn.invars[0], precision.supported_lhs_types),
      operand_type(eqn.invars[1], precision.supported_rhs_types),
      precision.accumulation_type,
  )


def _operand_cast_error(op: _Op, index: int, target: Any) -> np.ndarray:
  """Returns the error of casting dot operand `index` to the dtype `target`.

  The cast rounds the computed operand, which can be up to `margin` from the
  reference value. A normal value rounds by u * (|x| + margin), a subnormal
  value by u * tiny, and a value that can leave the range of `target` gets an
  infinite error. A cast that cannot change a value adds no error.

  Args:
    op: The `dot_general` equation and its operand bounds.
    index: 0 for the left operand, 1 for the right operand.
    target: The dtype of the cast.

  Returns:
    The error bound of each operand element.
  """
  operand = op.operands[index]
  source = _dtype_of(op.eqn.invars[index])
  if not kernel_run.is_float_dtype(target) or not _cast_narrows(source, target):
    return np.zeros(np.shape(operand))
  margin = op.margin(index)
  magnitude = np.abs(kernel_run.as_float64(operand)) + margin
  return _format_rounding(target, operand, magnitude, margin)


def _bound_dot_general(op: _Op) -> np.ndarray:
  """Bounds a dot_general: moved operand errors plus gamma_K rounding.

  The reference model also counts the operand casts and the accumulation type
  of an explicit dot algorithm, because the reference runs them on the CPU.
  An operand cast adds to the operand error bound, so it covers subnormal
  rounding and overflow, not only relative rounding.

  Args:
    op: The `dot_general` equation and its operand bounds.

  Returns:
    The bound of each result element.
  """
  dims = op.eqn.params["dimension_numbers"]
  lhs, rhs = op.operands
  contract = dims[0][0]
  k = math.prod(lhs.shape[c] for c in contract) if contract else 1
  u_accumulation = op.u
  cast_targets: list[list[Any]] = [
      list(op.model.dot_operand_dtypes),
      list(op.model.dot_operand_dtypes),
  ]
  algorithm_types = _dot_algorithm_types(op.eqn)
  if op.model.unit_roundoff is None and algorithm_types is not None:
    for i in range(2):
      cast_targets[i].append(algorithm_types[i])
    if kernel_run.is_float_dtype(algorithm_types[2]):
      u_accumulation = max(
          u_accumulation, kernel_run.unit_roundoff(algorithm_types[2])
      )
  accumulation = kernel_run.gamma(k, u_accumulation)
  if math.isinf(accumulation):
    return np.full(op.value.shape, np.inf, dtype=np.float64)
  e_lhs, e_rhs = [
      functools.reduce(
          np.maximum,
          [_operand_cast_error(op, i, t) for t in cast_targets[i]],
          np.zeros(np.shape(op.operands[i])),
      )
      + op.bound(i)
      for i in range(2)
  ]
  # Convert integer operands to float64 before `np.abs` so INT_MIN (for example
  # int8(-128)) does not overflow and remain negative.
  abs_lhs = np.abs(kernel_run.as_float64(lhs)) + op.ref_bound(0)
  abs_rhs = np.abs(kernel_run.as_float64(rhs)) + op.ref_bound(1)
  has_elhs = bool(np.any(e_lhs))
  has_erhs = bool(np.any(e_rhs))
  rhs_total = abs_rhs + e_rhs if has_erhs else abs_rhs
  lhs_total = abs_lhs + e_lhs if has_elhs else abs_lhs
  moved = np.zeros(op.value.shape, dtype=np.float64)
  if has_erhs:
    moved = moved + jaxpr_util.np_dot_general(abs_lhs, e_rhs, dims)
  if has_elhs:
    moved = moved + jaxpr_util.np_dot_general(e_lhs, rhs_total, dims)
  if accumulation == 0.0:
    return moved
  # The products round the computed operands, up to |x| + e in magnitude.
  return moved + accumulation * jaxpr_util.np_dot_general(
      lhs_total, rhs_total, dims
  )


def _cast_narrows(source: Any, target: Any) -> bool:
  """Returns whether a cast to the float `target` can change a value.

  A float cast can round when the target has a larger unit roundoff or a
  larger smallest normal number. It can overflow when the target has a
  smaller range: a smaller largest value or a larger lowest value.

  Args:
    source: The dtype before the cast.
    target: The float dtype after the cast.
  """
  if not kernel_run.is_float_dtype(source):
    return True
  source_info, target_info = jnp.finfo(source), jnp.finfo(target)
  return (
      kernel_run.unit_roundoff(target) > kernel_run.unit_roundoff(source)
      or float(target_info.tiny) > float(source_info.tiny)
      or float(target_info.max) < float(source_info.max)
      or float(target_info.min) > float(source_info.min)
  )


def _format_rounding(
    target: Any,
    operand: Any,
    value: Any,
    margin: Any,
) -> np.ndarray:
  """Returns the error of rounding values to the float dtype `target`.

  A normal result rounds by at most u * |value|. Below the smallest normal
  number `tiny`, the result rounds by at most u * tiny, half the subnormal
  spacing. A nonzero operand, or an operand with an error, can round there or
  underflow to 0. A non-finite operand is exact. The error is infinite where
  a finite operand, moved by up to `margin`, can leave the finite range of
  `target`, or where the rounded value is not finite.

  Args:
    target: The float dtype to round to.
    operand: The values before rounding.
    value: The values after rounding, or `operand` again when the rounded values
      are not known.
    margin: The error bound of the operand.

  Returns:
    The error bound of each element.
  """
  info = jnp.finfo(target)
  operand = np.asarray(operand)
  if np.issubdtype(operand.dtype, np.inexact):
    finite = np.isfinite(operand)
  else:
    finite = np.ones(operand.shape, dtype=bool)
  # float64 first, so an integer minimum does not overflow.
  operand64 = operand.astype(np.float64)
  magnitude = np.where(finite, np.abs(value), 0.0)
  rounds = finite & ((operand != 0) | (margin > 0))
  rounding = kernel_run.unit_roundoff(target) * np.where(
      rounds, np.maximum(magnitude, float(info.tiny)), magnitude
  )
  overflows = finite & (
      (operand64 + margin > float(info.max))
      | (operand64 - margin < float(info.min))
      | ~np.isfinite(magnitude)
  )
  return np.where(overflows, np.inf, rounding)


def _bound_convert(op: _Op) -> np.ndarray:
  """Bounds a dtype cast: adds the target rounding when the cast narrows."""
  source = _dtype_of(op.eqn.invars[0])
  target = op.eqn.params["new_dtype"]
  moved = op.bound(0)
  if not _cast_narrows(source, target):
    return moved
  return moved + _format_rounding(
      target, op.operands[0], op.value, op.margin(0)
  )


def _reduced_max(exponent_bits: int, mantissa_bits: int, dtype: Any) -> float:
  """Returns the largest finite value after `reduce_precision` on `dtype`.

  The result has at most the exponent and mantissa bits of `dtype` too. With
  one exponent bit or fewer, the format has no finite nonzero normal value,
  so the function returns 0 and every nonzero value counts as an overflow.

  Args:
    exponent_bits: The `exponent_bits` param of the equation.
    mantissa_bits: The `mantissa_bits` param of the equation.
    dtype: The float dtype of the operand.
  """
  info = jnp.finfo(dtype)
  exponent = min(exponent_bits, int(info.nexp))
  mantissa = min(mantissa_bits, int(info.nmant))
  if exponent <= 1:
    return 0.0
  largest = math.ldexp(2.0 - 2.0**-mantissa, 2 ** (exponent - 1) - 1)
  return min(largest, float(info.max))


def _bound_reduce_precision(op: _Op) -> np.ndarray:
  """Bounds rounding to a format with fewer mantissa and exponent bits.

  A normal result rounds by at most u * |value|. A value below the smallest
  normal number of the format may become 0, so its error can be as large as
  the value itself, but not larger than that number. A non-finite operand is
  exact. The bound is infinite where a finite operand, moved by up to its
  margin, can go past the largest finite value of the format, or where the
  result is not finite.

  Args:
    op: The `reduce_precision` equation and its operand bounds.

  Returns:
    The bound of each result element.
  """
  mantissa_bits = int(op.eqn.params["mantissa_bits"])
  exponent_bits = int(op.eqn.params["exponent_bits"])
  a = np.asarray(op.operands[0])
  margin = op.margin(0)
  finite = np.isfinite(a)
  rounding = 2.0 ** -(mantissa_bits + 1) * np.where(
      finite, np.abs(op.value), 0.0
  )
  # The result keeps at most the exponent bits of the operand dtype, as in
  # `_reduced_max`.
  info = jnp.finfo(_dtype_of(op.eqn.invars[0]))
  exponent = min(exponent_bits, int(info.nexp))
  tiny = max(float(info.tiny), 2.0 ** (2 - 2 ** (exponent - 1)))
  small = finite & (np.abs(a) - margin < tiny)
  rounding = rounding + np.where(
      small, np.minimum(tiny, np.abs(a) + margin), 0.0
  )
  largest = _reduced_max(
      exponent_bits, mantissa_bits, _dtype_of(op.eqn.invars[0])
  )
  overflows = finite & ((np.abs(a) + margin > largest) | ~np.isfinite(op.value))
  return op.bound(0) + np.where(overflows, np.inf, rounding)


_HANDLERS: Mapping[str, Callable[[_Op], np.ndarray]] = types.MappingProxyType({
    "add": _bound_add,
    "sub": _bound_sub,
    "mul": _bound_mul,
    "div": _bound_div,
    "neg": _bound_same,
    "abs": _bound_same,
    "sign": _bound_sign,
    "exp": _bound_exp,
    "exp2": _bound_exp2,
    "expm1": _bound_exp,
    "log": _bound_log,
    "log1p": _bound_log1p,
    "sqrt": _bound_sqrt,
    "rsqrt": _bound_rsqrt,
    "tanh": _bound_lipschitz(1.0),
    "logistic": _bound_lipschitz(0.25),
    "erf": _bound_lipschitz(2.0 / math.sqrt(math.pi)),
    "integer_pow": _bound_integer_pow,
    "square": _bound_square,
    "clamp": _bound_clamp,
    "min": _bound_select_extreme,
    "max": _bound_select_extreme,
    "reduce_min": _bound_reduce_extreme,
    "reduce_max": _bound_reduce_extreme,
    "cummin": _bound_cumulative_extreme,
    "cummax": _bound_cumulative_extreme,
    "reduce_sum": _bound_reduce_sum,
    "cumsum": _bound_cumsum,
    "dot_general": _bound_dot_general,
    "convert_element_type": _bound_convert,
    "reduce_precision": _bound_reduce_precision,
})


def _round_up_float32(bound: np.ndarray) -> np.ndarray:
  """Rounds float64 error bounds upward into float32 without underflow to 0."""
  arr = np.asarray(bound, dtype=np.float64)
  f32 = arr.astype(np.float32)
  needs_bump = f32.astype(np.float64) < arr
  return np.where(needs_bump, np.nextafter(f32, np.float32(np.inf)), f32)


def _bound_operand(bound: np.ndarray) -> np.ndarray:
  """Returns an error bound in the dtype that `jaxpr_eval.bind` keeps.

  Without `jax_enable_x64`, JAX canonicalizes float64 operands to float32, so
  the bound is rounded upward into float32 first. With `jax_enable_x64`, the
  bound stays float64 and keeps its full range and precision.

  Args:
    bound: A float64 error bound.

  Returns:
    The bound as float64 with `jax_enable_x64`, else rounded up to float32.
  """
  if jax.config.jax_enable_x64:
    return np.asarray(bound, dtype=np.float64)
  return _round_up_float32(bound)


def _clean(bound: Any, shape: tuple[int, ...]) -> np.ndarray:
  """Broadcasts a bound to `shape` and turns NaN into infinity."""
  out = np.broadcast_to(np.asarray(bound, dtype=np.float64), shape).copy()
  out[np.isnan(out)] = np.inf
  return out


class _BoundRule:
  """A `jaxpr_eval` rule: one error bound per model for each float value."""

  def __init__(self, models: Sequence[_Model]):
    """Initializes the rule for the given rounding models."""
    self._models = tuple(models)

  def zero_state(self, value: Any) -> tuple[np.ndarray, ...] | None:
    """The state of an exact value: zero bounds, or None if not float."""
    if not _is_float_value(value):
      return None
    return tuple(np.zeros(np.shape(value)) for _ in self._models)

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    if any(kernel_run.is_complex(v) for v in (*in_values, *out_values)):
      raise jaxpr_eval.UndecidedError(
          f"unsupported_complex:{eqn.primitive.name}"
      )
    if not any(_is_float_value(v) for v in out_values):
      self._check_discrete(eqn, in_values, in_states)
      return [None] * len(out_values)
    name = eqn.primitive.name
    with np.errstate(all="ignore"):
      if name in _MOVEMENT:
        return self._move(eqn, in_values, out_values, in_states)
      handler = _HANDLERS.get(name)
      if handler is None or len(out_values) != 1:
        raise jaxpr_eval.UndecidedError(f"unsupported_primitive:{name}")
      operands = [
          kernel_run.as_float64(v) if _is_float_value(v) else np.asarray(v)
          for v in in_values
      ]
      value = kernel_run.as_float64(out_values[0])
      dtype = _value_dtype(out_values[0], eqn.outvars[0])
      bounds = []
      ref_bounds = [None if s is None else s[0] for s in in_states]
      for m, model in enumerate(self._models):
        op = _Op(
            eqn=eqn,
            operands=operands,
            bounds=[None if s is None else s[m] for s in in_states],
            value=value,
            u=model.roundoff(dtype),
            model=model,
            ref_bounds=ref_bounds if m > 0 else (),
        )
        bounds.append(_clean(handler(op), value.shape))
    return [tuple(bounds)]

  def _move(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    """Bounds a data movement op by applying it to the operand bounds."""
    params_override = None
    # Out-of-bounds elements of a fill gather get the fill value exactly, so
    # their bound is 0. This holds for the default NaN fill too.
    if eqn.primitive.name == "gather" and (
        eqn.params.get("fill_value") is not None
        or eqn.params.get("mode") == jax.lax.GatherScatterMode.FILL_OR_DROP
    ):
      params_override = {"fill_value": 0.0}
    per_model = []
    for m in range(len(self._models)):
      operands = [
          v if s is None else _bound_operand(s[m])
          for v, s in zip(in_values, in_states, strict=True)
      ]
      per_model.append(
          jaxpr_eval.bind(eqn, operands, params_override=params_override)
      )
    states = []
    for i, value in enumerate(out_values):
      if not _is_float_value(value):
        states.append(None)
        continue
      states.append(
          tuple(
              _clean(np.asarray(outs[i], dtype=np.float64), np.shape(value))
              for outs in per_model
          )
      )
    return states

  def _check_discrete(
      self, eqn: Any, in_values: Sequence[Any], in_states: Sequence[Any]
  ) -> None:
    """Raises if a discrete result may differ from the exact one."""
    name = eqn.primitive.name
    # The body of an opaque call is not visible, so even an integer-only call
    # may not be exact. This matches `_sub_jaxpr_has_float_or_opaque`.
    if name in _OPAQUE_PRIMITIVES or _sub_jaxpr_has_float_or_opaque(eqn):
      raise jaxpr_eval.UndecidedError(f"unsupported_primitive:{name}")
    exact = all(s is None or all(not np.any(b) for b in s) for s in in_states)
    if exact:
      return
    zero = np.zeros(())
    if name in jaxpr_eval.COMPARISON_PRIMITIVES and len(in_values) == 2:
      a = [kernel_run.as_float64(v) for v in in_values]
      combined = [
          zero if s is None else functools.reduce(np.add, s) for s in in_states
      ]
      slack = combined[0] + combined[1]
      if not np.all((np.abs(a[0] - a[1]) > slack) | (slack == 0)):
        raise jaxpr_eval.UndecidedError(f"comparison_within_error_bound:{name}")
      return
    if name == "is_finite":
      a = kernel_run.as_float64(in_values[0])
      in_dtype = _value_dtype(in_values[0], eqn.invars[0])
      largest = float(jnp.finfo(in_dtype).max)
      combined = functools.reduce(np.add, in_states[0])
      if not np.all(
          (combined == 0) | (np.isfinite(a) & (np.abs(a) + combined <= largest))
      ):
        raise jaxpr_eval.UndecidedError("is_finite_within_error_bound")
      return
    raise jaxpr_eval.UndecidedError(f"float_to_discrete_with_error:{name}")


def _has_bf16_dot_operand(eqn: Any) -> bool:
  """True when a TPU dot runs a finer-than-bf16 float operand at bf16_1pass."""
  lhs_prec, rhs_prec = precision_lint.per_operand_precisions(
      eqn.params.get("precision")
  )
  for side, atom, entry in (
      ("lhs", eqn.invars[0], lhs_prec),
      ("rhs", eqn.invars[1], rhs_prec),
  ):
    dtype = _dtype_of(atom)
    # A plain precision does not cast an operand finer than float32, such as
    # float64, to bfloat16. Explicit dot algorithms go through
    # `_dot_algorithm_types` instead.
    if (
        not kernel_run.is_float_dtype(dtype)
        or kernel_run.unit_roundoff(dtype) >= _BF16_UNIT_ROUNDOFF
        or kernel_run.unit_roundoff(dtype)
        < kernel_run.unit_roundoff(np.float32)
    ):
      continue
    if precision_lint.precision_class(entry, side=side) == (
        precision_lint.BF16_1PASS
    ):
      return True
  return False


def _jaxprs(closed_jaxpr: Any) -> list[Any]:
  """Returns the top jaxpr and every nested one."""
  return [jaxpr for _, jaxpr, _ in jaxpr_util.walk_jaxprs(closed_jaxpr)]


def _is_literal(atom: Any) -> bool:
  """Returns whether a jaxpr atom is a literal, not a variable.

  This is duck typed: the public `jax.core` has no `Literal` class, and
  `jax.extend.core` is not available in every JAX build.

  Args:
    atom: An input or output atom of a jaxpr equation.
  """
  return hasattr(atom, "val")


@dataclasses.dataclass(frozen=True)
class _Uses:
  """Where each variable of one jaxpr is read.

  Attributes:
    reads: For each variable, the equations that read it, in order, each with
      the input positions that hold the variable.
    outputs: For each variable, its positions in the jaxpr outputs.
  """

  reads: Mapping[Any, Sequence[tuple[Any, tuple[int, ...]]]]
  outputs: Mapping[Any, tuple[int, ...]]

  def is_read(self, var: Any) -> bool:
    """Returns whether an equation or the jaxpr outputs read `var`."""
    return var in self.reads or var in self.outputs

  def reader_names(self, var: Any) -> set[str]:
    """Returns the names of the primitives that read `var`."""
    return {eqn.primitive.name for eqn, _ in self.reads.get(var, ())}


def _build_uses(jaxpr: Any) -> _Uses:
  """Indexes the uses of every variable of a jaxpr in one pass."""
  reads: dict[Any, list[tuple[Any, tuple[int, ...]]]] = {}
  for eqn in jaxpr.eqns:
    positions: dict[Any, list[int]] = {}
    for i, atom in enumerate(eqn.invars):
      if not _is_literal(atom):
        positions.setdefault(atom, []).append(i)
    for var, where in positions.items():
      reads.setdefault(var, []).append((eqn, tuple(where)))
  outputs: dict[Any, list[int]] = {}
  for k, atom in enumerate(jaxpr.outvars):
    if not _is_literal(atom):
      outputs.setdefault(atom, []).append(k)
  return _Uses(
      reads=reads, outputs={var: tuple(ks) for var, ks in outputs.items()}
  )


class _UseIndex:
  """Gives the `_Uses` of each jaxpr, built once per jaxpr.

  The cache key is `id(jaxpr)`. The caller keeps every jaxpr alive while it
  uses the index, so an id cannot refer to a different jaxpr.
  """

  def __init__(self) -> None:
    self._cache: dict[int, _Uses] = {}

  def __call__(self, jaxpr: Any) -> _Uses:
    uses = self._cache.get(id(jaxpr))
    if uses is None:
      uses = _build_uses(jaxpr)
      self._cache[id(jaxpr)] = uses
    return uses


# Unit roundoffs recorded for each (jaxpr id, variable), one per visit of a
# call site. See `_resolve_visits`.
_Visits = dict[tuple[int, Any], list[float]]


def _ref_only_stored(
    jaxpr: Any,
    ref: Any,
    u: float,
    refs: _Visits,
    uses: _UseIndex,
) -> bool:
  """Returns whether a kernel only writes `ref` and never reads it back.

  A narrow value that the kernel reads back from the ref is widened again,
  so its rounding is part of the computation, not the final store. `cond`
  branches and call bodies that get the ref are checked too, and their copy
  of the ref is added to `refs`.

  Args:
    jaxpr: The jaxpr that holds `ref` as a variable.
    ref: The ref variable.
    u: Unit roundoff of the output that the ref holds.
    refs: Final output refs, one entry per visit. Updated in place, but only
      when the result is True, so a failed check adds no entry for a nested
      copy.
    uses: The use index of the jaxprs.

  Returns:
    True if every use of `ref` is a `swap` whose old value is unused, or a
    nested jaxpr that only does such stores.
  """
  staged: list[tuple[int, Any, float]] = []
  if not _stage_stored_ref(jaxpr, ref, u, staged, uses):
    return False
  for key, found, found_u in staged:
    refs.setdefault((key, found), []).append(found_u)
  return True


def _stage_stored_ref(
    jaxpr: Any,
    ref: Any,
    u: float,
    staged: list[tuple[int, Any, float]],
    uses: _UseIndex,
) -> bool:
  """Does the work of `_ref_only_stored` and records refs in `staged`."""
  jaxpr_uses = uses(jaxpr)
  inner: list[tuple[Any, Any]] = []
  for eqn, positions in jaxpr_uses.reads.get(ref, ()):
    name = eqn.primitive.name
    if name == "swap":
      if positions != (0,) or any(jaxpr_uses.is_read(v) for v in eqn.outvars):
        return False
      continue
    bodies = []
    if name == "cond" and 0 not in positions:
      bodies = [
          (jaxpr_util.as_jaxpr(branch), -1)
          for branch in eqn.params.get("branches", ())
      ]
    elif name in jaxpr_util.CALL_PRIMITIVES:
      bodies = [(body, 0) for _, body in jaxpr_util.sub_jaxprs(eqn)]
    if not bodies:
      return False
    for body, shift in bodies:
      if body is None or len(body.invars) != len(eqn.invars) + shift:
        return False
      inner.extend((body, body.invars[i + shift]) for i in positions)
  for body, inner_ref in inner:
    if not _stage_stored_ref(body, inner_ref, u, staged, uses):
      return False
  staged.append((id(jaxpr), ref, u))
  return True


def _mark_final(
    jaxpr: Any,
    final_out: dict[int, float],
    final_vars: _Visits,
    final_refs: _Visits,
    uses: _UseIndex,
) -> None:
  """Marks the values and refs that hold a final kernel output.

  A value is final when it is only returned, at a position whose output is
  final. The outputs of the top jaxpr are final. An output of a call is
  final when the call result is final. An output ref of a `pallas_call` is
  final when the matching result is final, the kernel never reads it, and it
  does not alias an input: through an aliased input ref, the kernel can read
  the stored value back.

  Each visit of a jaxpr adds one entry per final value or ref. A jaxpr can be
  shared by several call sites, so `_resolve_visits` keeps only what is final
  at every call site.

  Args:
    jaxpr: A jaxpr.
    final_out: Unit roundoff of each final output position of `jaxpr`.
    final_vars: Final values, one entry per visit. Updated in place.
    final_refs: Final output refs, one entry per visit. Updated in place.
    uses: The use index of the jaxprs.
  """
  jaxpr_uses = uses(jaxpr)
  marked: dict[Any, float] = {}
  for atom, positions in jaxpr_uses.outputs.items():
    if atom not in jaxpr_uses.reads and all(k in final_out for k in positions):
      marked[atom] = min(final_out[k] for k in positions)
  for atom, u in marked.items():
    final_vars.setdefault((id(jaxpr), atom), []).append(u)
  for eqn in jaxpr.eqns:
    outs = {k: marked[v] for k, v in enumerate(eqn.outvars) if v in marked}
    if not outs:
      continue
    name = eqn.primitive.name
    if name == "pallas_call":
      body = jaxpr_util.as_jaxpr(eqn.params.get("jaxpr"))
      mapping = eqn.params.get("grid_mapping")
      if body is None or mapping is None:
        continue
      start = mapping.num_index_operands + mapping.num_inputs
      if len(body.invars) < start + mapping.num_outputs:
        continue
      aliased = {
          out_index
          for _, out_index in eqn.params.get("input_output_aliases") or ()
      }
      for k, u in outs.items():
        if k not in aliased:
          _ref_only_stored(body, body.invars[start + k], u, final_refs, uses)
    elif name in jaxpr_util.CALL_PRIMITIVES:
      for _, body in jaxpr_util.sub_jaxprs(eqn):
        if len(body.outvars) == len(eqn.outvars):
          _mark_final(body, outs, final_vars, final_refs, uses)


def _resolve_visits(
    visits: _Visits, site_counts: Mapping[int, int]
) -> dict[int, dict[Any, float]]:
  """Keeps the variables that are final at every call site of their jaxpr.

  A shared jaxpr can be final at one call site and widened again at another,
  or at a call site that `_mark_final` does not enter, for example a loop
  body. Such a variable has fewer visits than call sites and is dropped.

  Args:
    visits: Unit roundoffs per (jaxpr id, variable), one per visit.
    site_counts: The call sites per jaxpr id: the number of times `_jaxprs`
      gives the jaxpr, once per path from the top.

  Returns:
    The final variables and their unit roundoff, per jaxpr id.
  """
  out: dict[int, dict[Any, float]] = {}
  for (key, var), us in visits.items():
    if len(us) >= site_counts.get(key, 1):
      out.setdefault(key, {})[var] = min(us)
  return out


def _is_final_store(
    jaxpr_uses: _Uses,
    var: Any,
    u: float,
    final_vars: dict[Any, float],
    final_refs: dict[Any, float],
) -> bool:
  """Returns whether every non-dot use of `var` stores a final output.

  Args:
    jaxpr_uses: The uses of the variables of the jaxpr that defines `var`.
    var: The result of a narrowing cast.
    u: Unit roundoff of the cast target.
    final_vars: Final values of the jaxpr, see `_mark_final`.
    final_refs: Final output refs of the jaxpr.

  Returns:
    True if `var` is only read by dots, returned as a final output at least
    as coarse as the cast, or stored to such a final output ref.
  """
  for eqn, positions in jaxpr_uses.reads.get(var, ()):
    if eqn.primitive.name in precision_lint.DOT_PRIMITIVES:
      continue
    if eqn.primitive.name != "swap" or positions != (1,):
      return False
    ref = eqn.invars[0]
    if _is_literal(ref) or final_refs.get(ref, 0.0) < u:
      return False
  if var in jaxpr_uses.outputs:
    return final_vars.get(var, 0.0) >= u
  return True


def _narrows(eqn: Any) -> bool:
  """Returns whether a cast between float dtypes can change a value."""
  source, target = _dtype_of(eqn.invars[0]), _dtype_of(eqn.outvars[0])
  return (
      kernel_run.is_float_dtype(source)
      and kernel_run.is_float_dtype(target)
      and _cast_narrows(source, target)
  )


def _cast_rounding(
    eqn: Any,
    jaxpr_uses: _Uses,
    final_vars: dict[Any, float],
    final_refs: dict[Any, float],
) -> tuple[list[Any], list[Any]]:
  """Sorts a narrowing cast into a compute dtype or dot operand rounding.

  Args:
    eqn: A narrowing `convert_element_type` equation.
    jaxpr_uses: The uses of the variables of the jaxpr that holds `eqn`.
    final_vars: Final values of that jaxpr, see `_mark_final`.
    final_refs: Final output refs of that jaxpr.

  Returns:
    (compute dtypes, dot operand dtypes). A cast that only stores a final
    output adds no compute dtype. If it also feeds a dot, its target is a dot
    operand dtype.
  """
  target = _dtype_of(eqn.outvars[0])
  target_u = kernel_run.unit_roundoff(target)
  if not _is_final_store(
      jaxpr_uses, eqn.outvars[0], target_u, final_vars, final_refs
  ):
    return [target], []
  readers = jaxpr_uses.reader_names(eqn.outvars[0])
  if readers & precision_lint.DOT_PRIMITIVES:
    return [], [target]
  return [], []


def _dot_rounding(
    eqn: Any, *, is_tpu_target: bool
) -> tuple[list[Any], list[Any]]:
  """Returns the rounding that a dot equation adds in the kernel.

  The kernel runs on the CPU, which casts the operands and accumulates in the
  types of an explicit algorithm on any target. On a TPU target, a plain
  precision may also round float32 or float16 operands to bfloat16.

  Args:
    eqn: A dot equation.
    is_tpu_target: Whether the target is a TPU.

  Returns:
    (compute dtypes, dot operand dtypes). A dot operand dtype is a float
    dtype that a cast can change an operand value to.
  """
  dtypes = []
  dot_dtypes = []
  algorithm_types = _dot_algorithm_types(eqn)
  if algorithm_types is not None:
    for atom, operand_type in zip(eqn.invars[:2], algorithm_types[:2]):
      if kernel_run.is_float_dtype(operand_type) and _cast_narrows(
          _dtype_of(atom), operand_type
      ):
        dot_dtypes.append(operand_type)
    dtypes.append(algorithm_types[2])
  if is_tpu_target and _has_bf16_dot_operand(eqn):
    dot_dtypes.append(jnp.bfloat16)
  return dtypes, dot_dtypes


def _equation_rounding(
    eqn: Any,
    jaxpr_uses: _Uses,
    final_vars: dict[Any, float],
    final_refs: dict[Any, float],
    *,
    is_tpu_target: bool,
) -> tuple[list[Any], list[Any]]:
  """Returns the candidate compute dtypes and dot operand dtypes of one eqn.

  Args:
    eqn: An equation of the kernel.
    jaxpr_uses: The uses of the variables of the jaxpr that holds `eqn`.
    final_vars: Final values of that jaxpr, see `_mark_final`.
    final_refs: Final output refs of that jaxpr.
    is_tpu_target: Whether the target is a TPU.

  Returns:
    (compute dtypes, dot operand dtypes). The compute dtypes can include
    dtypes that are not float. The caller drops them.
  """
  name = eqn.primitive.name
  dtypes = []
  dot_dtypes = []
  if name == "addupdate" and len(eqn.invars) > 1:
    dtypes = [_dtype_of(eqn.invars[1])]
  elif name in _ROUNDING_PRIMITIVES:
    dtypes = [_dtype_of(v) for v in eqn.outvars]
  elif name == "convert_element_type" and _narrows(eqn):
    dtypes, dot_dtypes = _cast_rounding(eqn, jaxpr_uses, final_vars, final_refs)
  if name in precision_lint.DOT_PRIMITIVES:
    algorithm_dtypes, operand_dtypes = _dot_rounding(
        eqn, is_tpu_target=is_tpu_target
    )
    dtypes = [*dtypes, *algorithm_dtypes]
    dot_dtypes = [*dot_dtypes, *operand_dtypes]
  return dtypes, dot_dtypes


def _final_values(
    jaxprs: Sequence[Any], uses: _UseIndex
) -> tuple[dict[int, dict[Any, float]], dict[int, dict[Any, float]]]:
  """Returns the final values and final output refs per jaxpr id.

  Args:
    jaxprs: The top jaxpr first, then every nested jaxpr, one entry per path
      from the top.
    uses: The use index of the jaxprs.

  Returns:
    (final values, final output refs), each keyed by jaxpr id. See
    `_mark_final` and `_resolve_visits`.
  """
  top = jaxprs[0]
  top_out = {
      k: kernel_run.unit_roundoff(_dtype_of(v))
      for k, v in enumerate(top.outvars)
      if kernel_run.is_float_dtype(_dtype_of(v))
  }
  var_visits: _Visits = {}
  ref_visits: _Visits = {}
  _mark_final(top, top_out, var_visits, ref_visits, uses)
  site_counts = collections.Counter(id(j) for j in jaxprs)
  return (
      _resolve_visits(var_visits, site_counts),
      _resolve_visits(ref_visits, site_counts),
  )


def kernel_rounding(
    closed_jaxpr: Any, *, is_tpu_target: bool
) -> tuple[float, float, str]:
  """Finds how the kernel rounds.

  The compute dtype is the float dtype with the largest unit roundoff among
  the results of the kernel's arithmetic equations and of its narrowing casts.
  A narrowing cast whose result only feeds `dot_general` operands is operand
  rounding, not a compute dtype. A narrowing cast whose result is only stored
  (`swap`) or returned is the final rounding to the output dtype, but only
  when it goes to a final kernel output that is as coarse as the cast: a
  top-level result, or a `pallas_call` output ref that the kernel never reads
  back and whose result is returned unchanged (see `_mark_final`). Otherwise
  the narrow value may be widened again, for example from a scratch buffer or
  a narrow `pallas_call` result, and the cast is a compute dtype.

  Args:
    closed_jaxpr: The traced kernel.
    is_tpu_target: Whether the target is a TPU.

  Returns:
    (unit roundoff of the compute dtype, operand roundoff applied to finer
    float operands in `dot_general` or 0, name of the compute dtype).
  """
  worst, dot_dtypes = _kernel_rounding_dtypes(
      closed_jaxpr, is_tpu_target=is_tpu_target
  )
  dot_roundoff = _Model(None, dot_dtypes).dot_operand_roundoff
  return kernel_run.unit_roundoff(worst), dot_roundoff, np.dtype(worst).name


def _kernel_rounding_dtypes(
    closed_jaxpr: Any, *, is_tpu_target: bool
) -> tuple[Any, tuple[Any, ...]]:
  """Returns the compute dtype and the dot operand dtypes of the kernel.

  See `kernel_rounding`.

  Args:
    closed_jaxpr: The traced kernel.
    is_tpu_target: Whether the target is a TPU.

  Returns:
    (compute dtype, dot operand dtypes). The dot operand dtypes are the float
    dtypes to which the kernel may cast `dot_general` operands, once each.
  """
  dot_dtypes = {}
  compute_dtypes = []
  uses = _UseIndex()
  # One entry per path from the top. The list keeps every jaxpr alive, so the
  # `id` keys below stay valid.
  jaxprs = _jaxprs(closed_jaxpr)
  final_vars, final_refs = _final_values(jaxprs, uses)
  # Scan each jaxpr once, in the order first seen.
  for jaxpr in {id(j): j for j in jaxprs}.values():
    jaxpr_uses = uses(jaxpr)
    for eqn in jaxpr.eqns:
      dtypes, eqn_dot = _equation_rounding(
          eqn,
          jaxpr_uses,
          final_vars.get(id(jaxpr), {}),
          final_refs.get(id(jaxpr), {}),
          is_tpu_target=is_tpu_target,
      )
      for dtype in eqn_dot:
        dot_dtypes.setdefault(np.dtype(dtype), dtype)
      compute_dtypes.extend(d for d in dtypes if kernel_run.is_float_dtype(d))
  if compute_dtypes:
    # `max` keeps the first of equal dtypes, so ties go to the first seen.
    worst = max(compute_dtypes, key=kernel_run.unit_roundoff)
  else:
    worst = _default_compute_dtype(jaxprs[0])
  return worst, tuple(dot_dtypes.values())


def _default_compute_dtype(top: Any) -> Any:
  """Returns the compute dtype of a kernel without a rounding equation.

  The default is float32. When every float input and output of the kernel is
  finer than float32, for example all float64, the coarsest of them is used,
  so a float32 unit roundoff does not hide a float64 error.

  Args:
    top: The top jaxpr of the kernel.
  """
  dtypes = [
      _dtype_of(v)
      for v in (*top.invars, *top.outvars)
      if kernel_run.is_float_dtype(_dtype_of(v))
  ]
  float32_u = kernel_run.unit_roundoff(np.float32)
  if dtypes and all(kernel_run.unit_roundoff(d) < float32_u for d in dtypes):
    return max(dtypes, key=kernel_run.unit_roundoff)
  return np.float32


@dataclasses.dataclass(frozen=True)
class _Comparison:
  """Result of comparing one output with the reference."""

  judged: int
  unbounded: int
  max_ratio: float
  finding: findings.Finding | None = None
  nonfinite_reference: int = 0


def _compare(
    index: int,
    kernel: np.ndarray,
    reference: Any,
    state: tuple[np.ndarray, ...],
    scope: findings.Scope,
    location: str,
    u_kernel: float,
) -> _Comparison:
  """Compares one kernel output with the reference value and its bound."""
  r = kernel_run.as_float64(reference)
  k = kernel_run.as_float64(kernel)
  bound = state[0] + state[1]
  finite_r = np.isfinite(r)
  if _cast_narrows(np.asarray(reference).dtype, kernel.dtype):
    # The kernel output dtype rounds the reference value. A reference value
    # that can go past the largest finite output value gets no finite bound.
    bound = bound + _format_rounding(kernel.dtype, r, r, bound)
  # A finite reference value that can go past the finite range of the output
  # dtype gets no finite bound, also when the dtypes are the same. A correct
  # kernel can give an infinity there.
  info = jnp.finfo(kernel.dtype)
  with np.errstate(invalid="ignore"):
    leaves_range = finite_r & (
        (r + bound > float(info.max)) | (r - bound < float(info.min))
    )
  bound = np.where(leaves_range, np.inf, bound)
  threshold = SAFETY_FACTOR * bound
  # A non-finite reference element with a zero bound is exact, so the kernel
  # must match it: the same signed infinity, or NaN for NaN.
  exact_nonfinite = ~finite_r & (threshold == 0)
  with np.errstate(all="ignore"):
    same = (k == r) | (np.isnan(k) & np.isnan(r))
    error = np.where(np.isfinite(k), np.abs(k - r), np.inf)
    error = np.where(exact_nonfinite, np.where(same, 0.0, np.inf), error)
    judged = (finite_r & np.isfinite(threshold)) | exact_nonfinite
    ratio = np.where(
        threshold > 0, error / np.where(threshold > 0, threshold, 1), np.inf
    )
    ratio = np.where(error == 0, 0.0, ratio)
  violation = judged & (error > threshold)
  unbounded = int((finite_r & ~np.isfinite(threshold)).sum())
  nonfinite_reference = int((~finite_r & ~exact_nonfinite).sum())
  max_ratio = float(ratio[judged].max()) if judged.any() else 0.0
  if not violation.any():
    return _Comparison(
        int(judged.sum()),
        unbounded,
        max_ratio,
        nonfinite_reference=nonfinite_reference,
    )
  worst = np.unravel_index(
      int(np.argmax(np.where(violation, ratio, -1.0))), r.shape
  )
  p = _MESSAGE_PRECISION
  finding = findings.Finding(
      check=CHECK,
      rule="exceeds_rounding_bound",
      severity=findings.Severity.WARNING,
      scope=scope,
      location=f"{location} output {index}",
      message=(
          f"Report only. Output {index} differs from the reference by more"
          " than the rounding bound: error"
          f" {float(error[worst]):.{p}g} at {[int(i) for i in worst]}, bound"
          f" {float(threshold[worst]):.{p}g}. The kernel may compute a"
          " different function, or lose more precision than its compute"
          " dtype allows."
      ),
      witness={
          "report_only": True,
          "output_index": index,
          "index": [int(i) for i in worst],
          "kernel_value": _json_float(float(k[worst])),
          "reference_value": _json_float(float(r[worst])),
          "abs_error": _json_float(float(error[worst])),
          "bound": _json_float(float(threshold[worst])),
          "ratio": _json_float(float(ratio[worst])),
          "violating_elements": int(violation.sum()),
          "judged_elements": int(judged.sum()),
          "safety_factor": SAFETY_FACTOR,
          "kernel_unit_roundoff": u_kernel,
      },
  )
  return _Comparison(
      int(judged.sum()),
      unbounded,
      max_ratio,
      finding,
      nonfinite_reference=nonfinite_reference,
  )


def _run_scope(
    scope: findings.Scope,
    *,
    u_kernel: float,
    compute_dtype: str,
    dot_roundoff: float,
    generated: bool,
    vmap_semantics: bool = False,
) -> findings.Scope:
  """Returns `scope` with the assumptions of one rounding-bound run.

  Args:
    scope: The scope that `run` got.
    u_kernel: The unit roundoff of the kernel's compute dtype.
    compute_dtype: The name of the kernel's compute dtype.
    dot_roundoff: Operand roundoff to which finer float `dot_general` operands
      are rounded, or 0 for none.
    generated: Whether the inputs were made at random.
    vmap_semantics: Whether vmapped grid axes were marked parallel.
  """
  assumptions = [
      "report only: the bound is a rounding model, not a proof",
      (
          "the kernel computes the reference expression with unit roundoff"
          f" {u_kernel:.3g} ({compute_dtype})"
      ),
      (
          "the kernel may reorder the terms of one add, sub, reduce_sum,"
          " cumsum or dot_general, not a chain of adds and subs"
      ),
      f"transcendental ops are accurate to {TRANSCENDENTAL_ULPS:g} ulps",
      (
          f"finding threshold: {SAFETY_FACTOR:g} x (reference bound + kernel"
          " bound)"
      ),
      "float32 HIGHEST dots on a TPU are treated as float32",
      "kernel ran on CPU in Pallas TPU interpret mode",
      "verdict covers the given inputs only",
  ]
  if dot_roundoff:
    assumptions.append(
        "dot_general float operands finer than unit roundoff"
        f" {dot_roundoff:.3g} are rounded to {dot_roundoff:.3g}"
    )
  if generated:
    assumptions.append("inputs: seeded random")
  if vmap_semantics:
    assumptions.append(
        "vmapped grid axes marked parallel, as the TPU lowering does"
    )
  return dataclasses.replace(
      scope, assumptions=scope.assumptions + tuple(assumptions)
  )


def _compare_outputs(
    kernel_out: Sequence[np.ndarray],
    ref_values: Sequence[Any],
    ref_states: Sequence[Any],
    scope: findings.Scope,
    location: str,
    u_kernel: float,
) -> tuple[findings.Verdict, list[str], list[findings.Finding]]:
  """Compares every kernel output with the reference value and its bound.

  Args:
    kernel_out: The kernel outputs.
    ref_values: The reference outputs.
    ref_states: The reference bounds, None for a non-float output.
    scope: The scope of the findings.
    location: The location of the findings.
    u_kernel: The unit roundoff of the kernel's compute dtype.

  Returns:
    (verdict, reasons, findings). A mismatch in output count, shape or float
    dtype category is UNKNOWN.
  """
  if len(kernel_out) != len(ref_values):
    return (
        findings.Verdict.UNKNOWN,
        [f"output_count_mismatch:{len(kernel_out)}!={len(ref_values)}"],
        [],
    )
  reasons = [f"kernel_unit_roundoff={u_kernel:.3g}"]
  found = []
  judged = 0
  max_ratio = 0.0
  for index, (k, r, state) in enumerate(
      zip(kernel_out, ref_values, ref_states)
  ):
    is_float = kernel_run.is_float(k)
    if state is None and not is_float:
      reasons.append(f"non_float_output_skipped:{index}")
      continue
    if state is None or not is_float:
      return findings.Verdict.UNKNOWN, [f"output_dtype_mismatch:{index}"], []
    if np.shape(k) != np.shape(r):
      return findings.Verdict.UNKNOWN, [f"output_shape_mismatch:{index}"], []
    comparison = _compare(index, k, r, state, scope, location, u_kernel)
    judged += comparison.judged
    max_ratio = max(max_ratio, comparison.max_ratio)
    if comparison.unbounded:
      reasons.append(f"unbounded_elements:{index}={comparison.unbounded}")
    if comparison.nonfinite_reference:
      reasons.append(
          "nonfinite_reference_elements_skipped:"
          f"{index}={comparison.nonfinite_reference}"
      )
    if comparison.finding is not None:
      found.append(comparison.finding)
  reasons.append(f"max_error_over_bound={max_ratio:.3g}")
  if found:
    return findings.Verdict.FINDING, reasons, found
  if not judged:
    return findings.Verdict.UNKNOWN, reasons + ["no_finite_bound"], []
  return findings.Verdict.BOUNDED_PASS, reasons, []


def run(
    fn: Callable[..., Any],
    example_args: Sequence[Any],
    scope: findings.Scope,
    *,
    reference: Callable[..., Any] | None,
    is_tpu_target: bool,
    budget_s: float,
    input_seed: int = 0,
) -> findings.CheckResult:
  """Runs the rounding-bound comparison of a kernel with its reference.

  Args:
    fn: The kernel wrapper.
    example_args: Arrays, or `jax.ShapeDtypeStruct` values that are replaced
      with seeded random arrays.
    scope: Shapes, target and assumptions of the run.
    reference: A plain JAX function with the same signature and outputs, or
      None, which makes the verdict OUT_OF_SCOPE.
    is_tpu_target: Whether the target is a TPU. Then float32 dots at DEFAULT
      precision in the kernel round their operands to bfloat16.
    budget_s: Time budget in seconds, checked between the stages.
    input_seed: Seed for the random inputs.

  Returns:
    FINDING if an output element exceeds the bound, UNKNOWN if the reference
    has an op without a bound rule or the kernel fails to run, OUT_OF_SCOPE
    without a reference, else BOUNDED_PASS.
  """
  start = time.monotonic()

  def result(
      verdict: findings.Verdict,
      result_scope: findings.Scope,
      reasons: Sequence[str],
      found: Sequence[findings.Finding] = (),
  ) -> findings.CheckResult:
    return findings.CheckResult(
        check=CHECK,
        verdict=verdict,
        scope=result_scope,
        findings=tuple(found),
        reasons=tuple(reasons),
        elapsed_s=time.monotonic() - start,
    )

  if reference is None:
    return result(findings.Verdict.OUT_OF_SCOPE, scope, ["no_reference"])
  args, generated = kernel_run.concrete_args(example_args, input_seed)
  try:
    kernel_jaxpr = jaxpr_util.trace(fn, args)
    reference_jaxpr = jaxpr_util.trace(reference, args)
  # Kernel and reference code are untrusted; a trace failure is UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        scope,
        [findings.format_error("trace_error", e)],
    )
  worst, dot_dtypes = _kernel_rounding_dtypes(
      kernel_jaxpr, is_tpu_target=is_tpu_target
  )
  u_kernel = kernel_run.unit_roundoff(worst)
  kernel_model = _Model(u_kernel, dot_dtypes)
  calls = jaxpr_util.pallas_calls(kernel_jaxpr)
  vmap_semantics = kernel_run.needs_vmap_semantics(calls)
  run_scope = _run_scope(
      scope,
      u_kernel=u_kernel,
      compute_dtype=np.dtype(worst).name,
      dot_roundoff=kernel_model.dot_operand_roundoff,
      generated=generated,
      vmap_semantics=vmap_semantics,
  )
  if time.monotonic() - start >= budget_s:
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        ["budget_exceeded_before_reference"],
    )
  rule = _BoundRule((_Model(None), kernel_model))
  arg_leaves = jax.tree.leaves(list(args))
  try:
    ref_values, ref_states = jaxpr_eval.evaluate(
        reference_jaxpr,
        arg_leaves,
        [rule.zero_state(a) for a in arg_leaves],
        rule=rule,
        const_state=rule.zero_state,
        not_evaluated=_OPAQUE_PRIMITIVES,
    )
  except jaxpr_eval.UndecidedError as e:
    return result(findings.Verdict.UNKNOWN, run_scope, [str(e)])
  # Reference code is untrusted; an evaluation failure is UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        [findings.format_error("reference_error", e)],
    )
  if time.monotonic() - start >= budget_s:
    return result(
        findings.Verdict.UNKNOWN, run_scope, ["budget_exceeded_before_kernel"]
    )
  try:
    kernel_out = kernel_run.run_interpret(
        fn, args, vmap_semantics=vmap_semantics
    )
  # Kernel code is untrusted; a failed run is UNKNOWN here. The
  # interpret_sweep check classifies such errors.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        [findings.format_error("interpret_error", e)],
    )
  verdict, reasons, found = _compare_outputs(
      kernel_out,
      ref_values,
      ref_states,
      run_scope,
      kernel_run.pallas_calls_location(calls),
      u_kernel,
  )
  return result(verdict, run_scope, reasons, found)
