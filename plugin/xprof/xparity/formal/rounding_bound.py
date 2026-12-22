"""rounding_bound: checks kernel vs reference error against a rounding bound.

Report only. Findings have severity WARNING. The bound is a model of worst-case
rounding, not a proof.

The check evaluates the reference on the given inputs one equation at a time
and carries a worst-case absolute error bound for every float value. It
carries two bounds. The reference bound models the reference as it runs on the
CPU: each equation rounds with the unit roundoff of its own dtype. The kernel
bound models the kernel: each equation rounds with the unit roundoff of the
kernel's compute dtype, and on a TPU target a float32 `dot_general` at DEFAULT
precision also rounds its operands to bfloat16. The rules:

  add, mul, dot_general, reduce_sum, cumsum
      Absolute value propagation. The rounding term of a sum of n terms is
      gamma_n * sum(|terms|) with gamma_n = n u / (1 - n u), for any order of
      the sum. A reference made only of these ops gets the bound gamma_n * M,
      where M is the reference evaluated on |inputs|.
  sub, div, exp, log, sqrt, rsqrt, integer_pow, tanh, logistic, erf
      First-order perturbation bounds that use the computed operands, for
      example |exp(a) - exp(a')| <= exp(a) * expm1(e) when |a - a'| <= e.
      Division and the square roots give an infinite bound when the error can
      reach the pole. Transcendental ops add TRANSCENDENTAL_ULPS of rounding.
  max, min, reduce_max, select_n, reshape, slice and other data movement
      The bound moves with the data.

Any other primitive, or a comparison whose operands are closer than their
error bounds, makes the check UNKNOWN with the reason.

The kernel runs once on the CPU in Pallas TPU interpret mode. An output element
is a finding when |kernel - reference| > SAFETY_FACTOR * (reference bound +
kernel bound). Elements with an infinite bound are counted and not judged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import time
from typing import Any

import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_eval
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_run

CHECK = "rounding_bound"
SAFETY_FACTOR = 2.0
TRANSCENDENTAL_ULPS = 4.0

_BF16_UNIT_ROUNDOFF = 2.0**-8
# Bounds of data movement ops are moved in float32. Rounding to nearest
# changes a value by at most 2^-24 of it, so this factor keeps them upper
# bounds.
_FLOAT32_MOVE_FACTOR = 1.0 + 2.0**-22
_MESSAGE_PRECISION = 4
# Longest exception text kept in a reason token.
_MAX_ERROR_CHARS = 200

# Equations whose float result is rounded in the kernel's compute dtype.
_ROUNDING_PRIMITIVES = frozenset({
    "add",
    "sub",
    "mul",
    "div",
    "dot_general",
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
    "max",
    "min",
    "reduce_max",
    "reduce_min",
    "cummax",
    "cummin",
    "stop_gradient",
    "optimization_barrier",
})
_COMPARISONS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})


@dataclasses.dataclass(frozen=True)
class _Model:
  """How one computation rounds.

  Attributes:
    unit_roundoff: The unit roundoff of every equation, or None to use the unit
      roundoff of each equation's dtype.
    dot_operand_roundoff: The unit roundoff to which a float32 operand of a
      `dot_general` is rounded first, or 0 for none.
  """

  unit_roundoff: float | None
  dot_operand_roundoff: float = 0.0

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
  """

  eqn: Any
  operands: list[np.ndarray]
  bounds: list[np.ndarray | None]
  value: np.ndarray
  u: float
  model: _Model

  def bound(self, i: int) -> np.ndarray:
    b = self.bounds[i]
    return np.zeros(np.shape(self.operands[i])) if b is None else b

  def rounding(self, ulps: float = 1.0) -> np.ndarray:
    return ulps * self.u * np.abs(self.value)


def gamma(n: int, u: float) -> float:
  """Returns gamma_n = n u / (1 - n u), or infinity when n u >= 1."""
  if n <= 0:
    return 0.0
  nu = n * u
  return math.inf if nu >= 1.0 else nu / (1.0 - nu)


def _dtype_of(atom: Any) -> Any:
  return getattr(getattr(atom, "aval", None), "dtype", None)


def _is_float_dtype(dtype: Any) -> bool:
  return dtype is not None and bool(jnp.issubdtype(dtype, jnp.floating))


def _transcendental(op: _Op) -> np.ndarray:
  return op.rounding(TRANSCENDENTAL_ULPS)


def _bound_add(op: _Op) -> np.ndarray:
  return op.bound(0) + op.bound(1) + op.rounding()


def _bound_mul(op: _Op) -> np.ndarray:
  a, b = np.abs(op.operands[0]), np.abs(op.operands[1])
  ea, eb = op.bound(0), op.bound(1)
  return a * eb + b * ea + ea * eb + op.rounding()


def _bound_div(op: _Op) -> np.ndarray:
  """Bounds a / b: (e_a + |a/b| e_b) / (|b| - e_b), infinite at the pole."""
  ea, eb = op.bound(0), op.bound(1)
  denominator = np.abs(op.operands[1]) - eb
  safe = np.where(denominator > 0, denominator, 1.0)
  moved = np.where(denominator > 0, (ea + np.abs(op.value) * eb) / safe, np.inf)
  return moved + op.rounding()


def _bound_same(op: _Op) -> np.ndarray:
  return op.bound(0)


def _bound_sign(op: _Op) -> np.ndarray:
  """Bounds sign(a): 0 if the error cannot reach zero, else 2."""
  e = op.bound(0)
  return np.where((e == 0) | (np.abs(op.operands[0]) > e), 0.0, 2.0)


def _bound_exp(op: _Op) -> np.ndarray:
  a, e = op.operands[0], op.bound(0)
  moved = np.where(e <= 1, np.exp(a) * np.expm1(e), np.exp(a + e))
  return moved + _transcendental(op)


def _bound_exp2(op: _Op) -> np.ndarray:
  a, e = op.operands[0], op.bound(0)
  moved = np.where(
      e <= 1, np.exp2(a) * np.expm1(e * math.log(2.0)), np.exp2(a + e)
  )
  return moved + _transcendental(op)


def _bound_log(op: _Op) -> np.ndarray:
  """Bounds log(a): -log1p(-e/a), infinite if a - e can reach zero."""
  a, e = op.operands[0], op.bound(0)
  low = a - e
  ratio = np.where(low > 0, e / np.where(a > 0, a, 1.0), 0.0)
  moved = np.where(low > 0, -np.log1p(-ratio), np.inf)
  return moved + _transcendental(op)


def _bound_log1p(op: _Op) -> np.ndarray:
  """Bounds log1p(a): -log1p(-e/(1+a)), infinite if 1 + a - e <= 0."""
  a, e = op.operands[0], op.bound(0)
  low = 1.0 + a - e
  ratio = np.where(low > 0, e / np.where(1.0 + a > 0, 1.0 + a, 1.0), 0.0)
  moved = np.where(low > 0, -np.log1p(-ratio), np.inf)
  return moved + _transcendental(op)


def _bound_sqrt(op: _Op) -> np.ndarray:
  """Bounds sqrt(a): min(e / (sqrt(a) + sqrt(a - e)), sqrt(e))."""
  a, e = op.operands[0], op.bound(0)
  low = np.maximum(a - e, 0.0)
  denominator = np.sqrt(np.maximum(a, 0.0)) + np.sqrt(low)
  moved = np.minimum(
      np.where(
          denominator > 0, e / np.where(denominator > 0, denominator, 1), np.inf
      ),
      np.sqrt(e),
  )
  return moved + _transcendental(op)


def _bound_rsqrt(op: _Op) -> np.ndarray:
  """Bounds rsqrt(a): (a - e)^-1/2 - a^-1/2, infinite if a - e <= 0."""
  a, e = op.operands[0], op.bound(0)
  low = a - e
  safe_low = np.where(low > 0, low, 1.0)
  safe_a = np.where(low > 0, a, 1.0)
  moved = np.where(low > 0, safe_low**-0.5 - safe_a**-0.5, np.inf)
  return moved + _transcendental(op)


def _bound_lipschitz(slope: float) -> Callable[[_Op], np.ndarray]:
  def bound(op: _Op) -> np.ndarray:
    return slope * op.bound(0) + _transcendental(op)

  return bound


def _power_bound(a: np.ndarray, e: np.ndarray, y: int) -> np.ndarray:
  """Bounds |a^y - a'^y| for |a - a'| <= e and an integer y."""
  magnitude = np.abs(a)
  if y == 0:
    return np.zeros_like(magnitude)
  if y > 0:
    return (magnitude + e) ** y - magnitude**y
  low = magnitude - e
  safe_low = np.where(low > 0, low, 1.0)
  safe_magnitude = np.where(low > 0, magnitude, 1.0)
  return np.where(low > 0, safe_low**y - safe_magnitude**y, np.inf)


def _bound_integer_pow(op: _Op) -> np.ndarray:
  y = int(op.eqn.params["y"])
  moved = _power_bound(op.operands[0], op.bound(0), y)
  return moved + gamma(abs(y), op.u) * np.abs(op.value)


def _bound_square(op: _Op) -> np.ndarray:
  return _power_bound(op.operands[0], op.bound(0), 2) + op.rounding()


def _bound_clamp(op: _Op) -> np.ndarray:
  return np.maximum(np.maximum(op.bound(0), op.bound(1)), op.bound(2))


def _bound_reduce_sum(op: _Op) -> np.ndarray:
  axes = tuple(int(a) for a in op.eqn.params["axes"])
  a = op.operands[0]
  n = int(np.prod([a.shape[ax] for ax in axes])) if axes else 1
  return np.sum(op.bound(0), axis=axes) + gamma(n - 1, op.u) * np.sum(
      np.abs(a), axis=axes
  )


def _bound_cumsum(op: _Op) -> np.ndarray:
  axis = int(op.eqn.params["axis"])
  reverse = bool(op.eqn.params.get("reverse", False))
  a = op.operands[0]

  def running(x: np.ndarray) -> np.ndarray:
    if reverse:
      return np.flip(np.cumsum(np.flip(x, axis), axis=axis), axis)
    return np.cumsum(x, axis=axis)

  n = a.shape[axis]
  return running(op.bound(0)) + gamma(n - 1, op.u) * running(np.abs(a))


def _np_dot_general(lhs: np.ndarray, rhs: np.ndarray, dims: Any) -> np.ndarray:
  """Computes `lax.dot_general` in numpy float64."""
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dims
  letters = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
  lhs_labels = [next(letters) for _ in range(lhs.ndim)]
  rhs_labels = [""] * rhs.ndim
  for l, r in zip(lhs_contract, rhs_contract):
    rhs_labels[r] = lhs_labels[l]
  for l, r in zip(lhs_batch, rhs_batch):
    rhs_labels[r] = lhs_labels[l]
  for i in range(rhs.ndim):
    if not rhs_labels[i]:
      rhs_labels[i] = next(letters)
  lhs_free = [
      i for i in range(lhs.ndim) if i not in lhs_contract and i not in lhs_batch
  ]
  rhs_free = [
      i for i in range(rhs.ndim) if i not in rhs_contract and i not in rhs_batch
  ]
  out = (
      [lhs_labels[i] for i in lhs_batch]
      + [lhs_labels[i] for i in lhs_free]
      + [rhs_labels[i] for i in rhs_free]
  )
  spec = f"{''.join(lhs_labels)},{''.join(rhs_labels)}->{''.join(out)}"
  return np.einsum(spec, lhs, rhs)


def _bound_dot_general(op: _Op) -> np.ndarray:
  """Bounds a dot_general: moved operand errors plus gamma_K rounding."""
  dims = op.eqn.params["dimension_numbers"]
  lhs, rhs = op.operands
  e_lhs, e_rhs = op.bound(0), op.bound(1)
  abs_lhs, abs_rhs = np.abs(lhs), np.abs(rhs)
  moved = (
      _np_dot_general(abs_lhs, e_rhs, dims)
      + _np_dot_general(e_lhs, abs_rhs, dims)
      + _np_dot_general(e_lhs, e_rhs, dims)
  )
  contract = dims[0][0]
  k = int(np.prod([lhs.shape[c] for c in contract])) if contract else 1
  accumulation = gamma(k, op.u)
  float32_operands = 0
  if op.model.dot_operand_roundoff:
    float32_operands = sum(
        1
        for atom in op.eqn.invars[:2]
        if _dtype_of(atom) is not None
        and np.dtype(_dtype_of(atom)) == np.float32
    )
  operand = (1.0 + op.model.dot_operand_roundoff) ** float32_operands - 1.0
  relative = accumulation + operand + accumulation * operand
  return moved + relative * _np_dot_general(abs_lhs, abs_rhs, dims)


def _bound_convert(op: _Op) -> np.ndarray:
  """Bounds a dtype cast: adds the target unit roundoff when it narrows."""
  source = _dtype_of(op.eqn.invars[0])
  target = op.eqn.params["new_dtype"]
  moved = op.bound(0)
  narrows = not _is_float_dtype(source) or kernel_run.unit_roundoff(
      target
  ) > kernel_run.unit_roundoff(source)
  if narrows:
    return moved + kernel_run.unit_roundoff(target) * np.abs(op.value)
  return moved


def _bound_reduce_precision(op: _Op) -> np.ndarray:
  mantissa_bits = int(op.eqn.params["mantissa_bits"])
  return op.bound(0) + 2.0 ** -(mantissa_bits + 1) * np.abs(op.value)


_HANDLERS: Mapping[str, Callable[[_Op], np.ndarray]] = {
    "add": _bound_add,
    "sub": _bound_add,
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
    "reduce_sum": _bound_reduce_sum,
    "cumsum": _bound_cumsum,
    "dot_general": _bound_dot_general,
    "convert_element_type": _bound_convert,
    "reduce_precision": _bound_reduce_precision,
}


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
    if not (kernel_run.is_float(value) or isinstance(value, float)):
      return None
    return tuple(np.zeros(np.shape(value)) for _ in self._models)

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    if not any(kernel_run.is_float(v) for v in out_values):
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
          kernel_run.as_float64(v) if kernel_run.is_float(v) else np.asarray(v)
          for v in in_values
      ]
      value = kernel_run.as_float64(out_values[0])
      dtype = out_values[0].dtype
      bounds = []
      for m, model in enumerate(self._models):
        op = _Op(
            eqn=eqn,
            operands=operands,
            bounds=[None if s is None else s[m] for s in in_states],
            value=value,
            u=model.roundoff(dtype),
            model=model,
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
    per_model = []
    for m in range(len(self._models)):
      operands = [
          v if s is None else np.asarray(s[m], dtype=np.float32)
          for v, s in zip(in_values, in_states)
      ]
      per_model.append(jaxpr_eval.bind(eqn, operands))
    states = []
    for i, value in enumerate(out_values):
      if not kernel_run.is_float(value):
        states.append(None)
        continue
      states.append(
          tuple(
              _clean(
                  np.asarray(outs[i], dtype=np.float64) * _FLOAT32_MOVE_FACTOR,
                  np.shape(value),
              )
              for outs in per_model
          )
      )
    return states

  def _check_discrete(
      self, eqn: Any, in_values: Sequence[Any], in_states: Sequence[Any]
  ) -> None:
    """Raises if a discrete result may differ from the exact one."""
    exact = all(s is None or all(not np.any(b) for b in s) for s in in_states)
    if exact:
      return
    name = eqn.primitive.name
    zero = np.zeros(())
    if name in _COMPARISONS and len(in_values) == 2:
      a = [kernel_run.as_float64(v) for v in in_values]
      for m in range(len(self._models)):
        e = [zero if s is None else s[m] for s in in_states]
        slack = e[0] + e[1]
        if not np.all((np.abs(a[0] - a[1]) > slack) | (slack == 0)):
          raise jaxpr_eval.UndecidedError(
              f"comparison_within_error_bound:{name}"
          )
      return
    if name == "is_finite":
      a = kernel_run.as_float64(in_values[0])
      largest = float(jnp.finfo(in_values[0].dtype).max)
      for m in range(len(self._models)):
        e = in_states[0][m]
        if not np.all(~np.isfinite(a) | (np.abs(a) + e <= largest)):
          raise jaxpr_eval.UndecidedError("is_finite_within_error_bound")
      return
    raise jaxpr_eval.UndecidedError(f"float_to_discrete_with_error:{name}")


def _is_f32_default_dot(eqn: Any) -> bool:
  """True for a `dot_general` with a float32 operand at DEFAULT precision."""
  precision = eqn.params.get("precision")
  if isinstance(precision, (tuple, list)) and len(precision) == 2:
    entries = tuple(precision)
  else:
    entries = (precision, precision)
  for atom, entry in zip(eqn.invars[:2], entries):
    default = entry is None or getattr(entry, "name", None) == "DEFAULT"
    dtype = _dtype_of(atom)
    if default and dtype is not None and np.dtype(dtype) == np.float32:
      return True
  return False


def _jaxprs(closed_jaxpr: Any) -> list[Any]:
  """Returns the top jaxpr and every nested one."""
  out = [jaxpr_util.as_jaxpr(closed_jaxpr)]
  for site in jaxpr_util.walk(closed_jaxpr):
    out.extend(sub for _, sub in jaxpr_util.sub_jaxprs(site.eqn))
  return out


def _is_literal(atom: Any) -> bool:
  """Returns whether a jaxpr atom is a literal, not a variable.

  This is duck typed: the public `jax.core` has no `Literal` class, and
  `jax.extend.core` is not available in every JAX build.

  Args:
    atom: An input or output atom of a jaxpr equation.
  """
  return hasattr(atom, "val")


def _consumers(jaxpr: Any) -> dict[Any, list[str]]:
  """Maps each variable of a jaxpr to the primitives that read it."""
  out: dict[Any, list[str]] = {}
  for eqn in jaxpr.eqns:
    for atom in eqn.invars:
      if _is_literal(atom):
        continue
      out.setdefault(atom, []).append(eqn.primitive.name)
  for atom in jaxpr.outvars:
    if not _is_literal(atom):
      out.setdefault(atom, []).append("output")
  return out


def _narrows(eqn: Any) -> bool:
  source, target = _dtype_of(eqn.invars[0]), _dtype_of(eqn.outvars[0])
  return (
      _is_float_dtype(source)
      and _is_float_dtype(target)
      and kernel_run.unit_roundoff(target) > kernel_run.unit_roundoff(source)
  )


def kernel_rounding(
    closed_jaxpr: Any, *, is_tpu_target: bool
) -> tuple[float, float, str]:
  """Finds how the kernel rounds.

  The compute dtype is the float dtype with the largest unit roundoff among
  the results of the kernel's arithmetic equations and of its narrowing casts.
  A narrowing cast whose result only feeds `dot_general` operands, or only
  the output, is not a compute dtype: before a dot it is operand rounding, and
  at the output it is the final rounding to the output dtype.

  Args:
    closed_jaxpr: The traced kernel.
    is_tpu_target: Whether the target is a TPU.

  Returns:
    (unit roundoff of the compute dtype, operand roundoff of float32 dots or
    0, name of the compute dtype).
  """
  worst = None
  dot_roundoff = 0.0
  for jaxpr in _jaxprs(closed_jaxpr):
    consumers = _consumers(jaxpr)
    for eqn in jaxpr.eqns:
      name = eqn.primitive.name
      dtypes = []
      if name == "addupdate" and len(eqn.invars) > 1:
        dtypes = [_dtype_of(eqn.invars[1])]
      elif name in _ROUNDING_PRIMITIVES:
        dtypes = [_dtype_of(v) for v in eqn.outvars]
      elif name == "convert_element_type" and _narrows(eqn):
        target = _dtype_of(eqn.outvars[0])
        readers = set(consumers.get(eqn.outvars[0], ()))
        if readers and readers <= {"dot_general", "swap", "output"}:
          if "dot_general" in readers:
            dot_roundoff = max(dot_roundoff, kernel_run.unit_roundoff(target))
        else:
          dtypes = [target]
      for dtype in dtypes:
        if not _is_float_dtype(dtype):
          continue
        if worst is None or kernel_run.unit_roundoff(
            dtype
        ) > kernel_run.unit_roundoff(worst):
          worst = dtype
      if name == "dot_general" and is_tpu_target and _is_f32_default_dot(eqn):
        dot_roundoff = max(dot_roundoff, _BF16_UNIT_ROUNDOFF)
  if worst is None:
    worst = np.float32
  return kernel_run.unit_roundoff(worst), dot_roundoff, np.dtype(worst).name


@dataclasses.dataclass(frozen=True)
class _Comparison:
  """Result of comparing one output with the reference."""

  judged: int
  unbounded: int
  max_ratio: float
  finding: findings.Finding | None = None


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
  k = kernel_run.as_float64(kernel).reshape(r.shape)
  bound = state[0] + state[1]
  u_out = kernel_run.unit_roundoff(kernel.dtype)
  if u_out > kernel_run.unit_roundoff(reference.dtype):
    bound = bound + u_out * np.abs(r)
  threshold = SAFETY_FACTOR * bound
  with np.errstate(all="ignore"):
    error = np.where(np.isfinite(k), np.abs(k - r), np.inf)
    judged = np.isfinite(r) & np.isfinite(threshold)
    ratio = np.where(
        threshold > 0, error / np.where(threshold > 0, threshold, 1), np.inf
    )
    ratio = np.where(error == 0, 0.0, ratio)
  violation = judged & (error > threshold)
  unbounded = int((np.isfinite(r) & ~np.isfinite(threshold)).sum())
  max_ratio = float(ratio[judged].max()) if judged.any() else 0.0
  if not violation.any():
    return _Comparison(int(judged.sum()), unbounded, max_ratio)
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
          "kernel_value": float(k[worst]),
          "reference_value": float(r[worst]),
          "abs_error": float(error[worst]),
          "bound": float(threshold[worst]),
          "ratio": float(ratio[worst]),
          "violating_elements": int(violation.sum()),
          "judged_elements": int(judged.sum()),
          "safety_factor": SAFETY_FACTOR,
          "kernel_unit_roundoff": u_kernel,
      },
  )
  return _Comparison(int(judged.sum()), unbounded, max_ratio, finding)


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
        [f"trace_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"],
    )
  u_kernel, dot_roundoff, compute_dtype = kernel_rounding(
      kernel_jaxpr, is_tpu_target=is_tpu_target
  )
  assumptions = [
      "report only: the bound is a rounding model, not a proof",
      (
          "the kernel computes the reference expression, in any order, with"
          f" unit roundoff {u_kernel:.3g} ({compute_dtype})"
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
        "float32 dots at DEFAULT precision round operands to bfloat16"
    )
  if generated:
    assumptions.append("inputs: seeded random")
  run_scope = dataclasses.replace(
      scope, assumptions=scope.assumptions + tuple(assumptions)
  )
  rule = _BoundRule((_Model(None), _Model(u_kernel, dot_roundoff)))
  try:
    ref_values, ref_states = jaxpr_eval.evaluate(
        reference_jaxpr,
        args,
        [rule.zero_state(a) for a in args],
        rule=rule,
        const_state=rule.zero_state,
    )
  except jaxpr_eval.UndecidedError as e:
    return result(findings.Verdict.UNKNOWN, run_scope, [str(e)])
  # Reference code is untrusted; an evaluation failure is UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        [f"reference_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"],
    )
  if time.monotonic() - start >= budget_s:
    return result(
        findings.Verdict.UNKNOWN, run_scope, ["budget_exceeded_before_kernel"]
    )
  try:
    kernel_out = kernel_run.run_interpret(fn, args)
  # Kernel code is untrusted; a failed run is UNKNOWN here. The
  # interpret_sweep check classifies such errors.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        [f"interpret_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"],
    )
  if len(kernel_out) != len(ref_values):
    return result(
        findings.Verdict.UNKNOWN,
        run_scope,
        [f"output_count_mismatch:{len(kernel_out)}!={len(ref_values)}"],
    )
  location = kernel_run.pallas_location(kernel_jaxpr)
  reasons = [f"kernel_unit_roundoff={u_kernel:.3g}"]
  found = []
  judged = 0
  max_ratio = 0.0
  for index, (k, r, state) in enumerate(
      zip(kernel_out, ref_values, ref_states)
  ):
    if state is None or not kernel_run.is_float(k):
      reasons.append(f"non_float_output_skipped:{index}")
      continue
    if np.size(k) != np.size(r):
      return result(
          findings.Verdict.UNKNOWN,
          run_scope,
          [f"output_shape_mismatch:{index}"],
      )
    comparison = _compare(index, k, r, state, run_scope, location, u_kernel)
    judged += comparison.judged
    max_ratio = max(max_ratio, comparison.max_ratio)
    if comparison.unbounded:
      reasons.append(f"unbounded_elements:{index}={comparison.unbounded}")
    if comparison.finding is not None:
      found.append(comparison.finding)
  reasons.append(f"max_error_over_bound={max_ratio:.3g}")
  if found:
    return result(findings.Verdict.FINDING, run_scope, reasons, found)
  if not judged:
    return result(
        findings.Verdict.UNKNOWN, run_scope, reasons + ["no_finite_bound"]
    )
  return result(findings.Verdict.BOUNDED_PASS, run_scope, reasons)
