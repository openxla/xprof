"""metamorphic: checks properties that relate two runs of the kernel.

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
      log carry it as a common factor. The kernel runs with SHIFT added to
      input i. An output that becomes inf or NaN, or that moves by more than
      the tolerance, is a finding.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import time
from typing import Any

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
# Longest exception text kept in a reason token.
_MAX_ERROR_CHARS = 200

# Marks a value that mixes the property: not homogeneous, not batch-wise, or
# not shift invariant.
_MIXED = "mixed"
# Shift states: independent of the input, invariant, shifted by the constant.
# ("M", k) is a value multiplied by exp(k * constant).
_CONST = "C"
_INVARIANT = "I"
_SHIFTED = "S"

_COMPARISONS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
_ELEMENTWISE = (
    frozenset({
        "add",
        "sub",
        "mul",
        "div",
        "rem",
        "pow",
        "max",
        "min",
        "neg",
        "sign",
        "floor",
        "ceil",
        "round",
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
    | _COMPARISONS
)
# Elementwise ops that are neither homogeneous nor shift-preserving.
_NONLINEAR = frozenset({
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
    "cbrt",
    "erf",
    "erfc",
    "erf_inv",
    "lgamma",
    "digamma",
    "floor",
    "ceil",
    "round",
    "pow",
    "rem",
    "nextafter",
    "reduce_prod",
    "cumprod",
    "cumlogsumexp",
})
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


def _half(degree: int) -> int | None:
  return degree // 2 if degree % 2 == 0 else None


class _DegreeRule:
  """`jaxpr_eval` rule: the degree of homogeneity in one input, or None."""

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    count = len(out_values)
    if all(s == 0 for s in in_states):
      return [0] * count
    if any(s is None for s in in_states):
      return [None] * count
    return [self._degree(eqn, in_values, out_values, in_states)] * count

  def _degree(
      self,
      eqn: Any,
      values: Sequence[Any],
      out_values: Sequence[Any],
      states: Sequence[Any],
  ) -> Any:
    """Returns the degree of one equation whose inputs have degrees."""
    name = eqn.primitive.name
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
            "gather",
        )
    ):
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
    if name in _COMPARISONS:
      return 0 if _same_degree(states, values) is not None else None
    if name in ("sign", "is_finite"):
      return 0
    if name in _NONLINEAR or name in _ELEMENTWISE:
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
    array = array.astype(np.float64)
  first = np.take(array, [0], axis=axis)
  same = array == first
  if array.dtype == np.float64:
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


def _factor(k: int) -> Any:
  return ("M", k) if k else _INVARIANT


def _is_factor(state: Any) -> bool:
  return isinstance(state, tuple)


def _is_invariant(state: Any) -> bool:
  return state in (_CONST, _INVARIANT)


class _ShiftRule:
  """`jaxpr_eval` rule: how a value moves when one input is shifted."""

  def __call__(
      self,
      eqn: Any,
      in_values: Sequence[Any],
      out_values: Sequence[Any],
      in_states: Sequence[Any],
  ) -> list[Any]:
    count = len(out_values)
    if any(s == _MIXED for s in in_states):
      return [_MIXED] * count
    if all(s == _CONST for s in in_states):
      return [_CONST] * count
    return [self._state(eqn, in_values, out_values, in_states)] * count

  def _product(self, a: Any, b: Any, sign: int) -> Any:
    """Returns the shift state of a * b (sign 1) or a / b (sign -1)."""
    if _is_invariant(a) and _is_invariant(b):
      return _INVARIANT
    if _is_factor(a) and _is_invariant(b):
      return a
    if _is_invariant(a) and _is_factor(b):
      return _factor(sign * b[1])
    if _is_factor(a) and _is_factor(b):
      return _factor(a[1] + sign * b[1])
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
      a, b = states
      if _is_invariant(a) and _is_invariant(b):
        return _INVARIANT
      if name == "sub" and a == _SHIFTED and b == _SHIFTED:
        return _INVARIANT
      if a == _SHIFTED and _is_invariant(b):
        return _SHIFTED
      if name == "add" and b == _SHIFTED and _is_invariant(a):
        return _SHIFTED
      if _is_factor(a) and a == b:
        return a
      return _MIXED
    if name in ("mul", "dot_general"):
      return self._product(states[0], states[1], 1)
    if name == "div":
      return self._product(states[0], states[1], -1)
    if name in ("max", "min"):
      kept = [
          s
          for s, v in zip(states, values)
          if not (s == _CONST and _is_identity(name, v))
      ]
      if not kept or all(_is_invariant(s) for s in kept):
        return _INVARIANT
      return kept[0] if all(s == kept[0] for s in kept) else _MIXED
    if name in ("reduce_max", "reduce_min", "cummax", "cummin"):
      return first
    if name in ("reduce_sum", "cumsum", "neg", "abs"):
      return _MIXED if first == _SHIFTED else first
    if name == "exp":
      if first == _SHIFTED:
        return _factor(1)
      return _INVARIANT if _is_invariant(first) else _MIXED
    if name == "log":
      if first == ("M", 1):
        return _SHIFTED
      return _INVARIANT if _is_invariant(first) else _MIXED
    if name == "sign":
      return _MIXED if first == _SHIFTED else _INVARIANT
    if name == "is_finite":
      return _INVARIANT
    if name in _COMPARISONS:
      a, b = states
      if (_is_invariant(a) and _is_invariant(b)) or a == b:
        return _INVARIANT
      return _MIXED
    if name == "select_n":
      return self._select(values, states)
    if name in _FOLLOWS_OPERAND or name == "convert_element_type":
      if not all(_is_invariant(s) for s in states[1:]):
        return _MIXED
      if not kernel_run.is_float(out_values[0]) and not _is_invariant(first):
        return _MIXED
      return first
    if name == "concatenate":
      if all(_is_invariant(s) for s in states):
        return _INVARIANT
      return first if all(s == first for s in states) else _MIXED
    if name in _NONLINEAR or name in _ELEMENTWISE:
      return _INVARIANT if all(_is_invariant(s) for s in states) else _MIXED
    raise jaxpr_eval.UndecidedError(f"primitive:{name}")

  def _select(self, values: Sequence[Any], states: Sequence[Any]) -> Any:
    """Returns the shift state of `select_n` from the cases it picks."""
    if not _is_invariant(states[0]):
      return _MIXED
    chosen = np.unique(np.asarray(values[0]).astype(np.int64))
    cases = [states[1 + int(c)] for c in chosen]
    if all(_is_invariant(s) for s in cases):
      return _INVARIANT
    return cases[0] if all(s == cases[0] for s in cases) else _MIXED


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


def _analyze(
    closed_jaxpr: Any,
    args: Sequence[Any],
    in_states: Sequence[Any],
    rule: jaxpr_eval.Rule,
    const_state: Any,
) -> list[Any]:
  """Evaluates the jaxpr with one rule and returns the output states."""
  _, states = jaxpr_eval.evaluate(
      closed_jaxpr,
      args,
      in_states,
      rule=rule,
      const_state=lambda v: const_state,
  )
  return states


@dataclasses.dataclass
class _Decider:
  """Decides which properties apply, from one jaxpr."""

  closed_jaxpr: Any
  args: Sequence[Any]
  source: str
  output_count: int
  notes: list[str] = dataclasses.field(default_factory=list)

  def states(
      self, prop: str, in_states: Sequence[Any], rule: Any, const_state: Any
  ) -> list[Any] | None:
    """Analyzes one candidate.

    Args:
      prop: The property name, used in notes.
      in_states: One state per input of the jaxpr.
      rule: The `jaxpr_eval` rule of the property.
      const_state: The state of every constant of the jaxpr.

    Returns:
      The output states, or None if the analysis is undecided, fails, or gives
      the wrong number of outputs. A note in `notes` then says which.
    """
    try:
      out = _analyze(self.closed_jaxpr, self.args, in_states, rule, const_state)
    except jaxpr_eval.UndecidedError as e:
      self.notes.append(f"{prop}:undecided:{e}")
      return None
    # Reference code is untrusted; a failed analysis decides nothing.
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.notes.append(f"{prop}:analysis_error:{type(e).__name__}")
      return None
    if len(out) != self.output_count:
      self.notes.append(f"{prop}:output_count_mismatch")
      return None
    return out

  def linearity(self) -> list[_Plan]:
    """Returns one plan per input in which every output is homogeneous."""
    plans = []
    for i, arg in enumerate(self.args):
      if not kernel_run.is_float(arg):
        continue
      in_states = [1 if j == i else 0 for j in range(len(self.args))]
      degrees = self.states(LINEARITY, in_states, _DegreeRule(), 0)
      if degrees is None:
        continue
      if any(d is None for d in degrees) or not any(degrees):
        continue
      plans.append(
          _Plan(
              LINEARITY,
              (i,),
              tuple(degrees),
              f"{self.source} jaxpr: output degrees {list(degrees)} in input"
              f" {i}",
          )
      )
    return plans

  def batch(self) -> list[_Plan]:
    """Returns one plan per input group whose axis 0 is a batch axis."""
    shapes = [np.shape(a) for a in self.args]
    singles = [(i,) for i, s in enumerate(shapes) if len(s) >= 1 and s[0] >= 2]
    groups: list[tuple[int, ...]] = list(singles)
    for size in sorted({shapes[g[0]][0] for g in singles}):
      joint = tuple(i for i, s in enumerate(shapes) if s and s[0] == size)
      if len(joint) > 1:
        groups.append(joint)
    plans = []
    for group in groups:
      in_states = [0 if j in group else None for j in range(len(self.args))]
      axes = self.states(BATCH, in_states, _BatchRule(), None)
      if axes is None:
        continue
      if any(isinstance(a, str) for a in axes) or all(a is None for a in axes):
        continue
      plans.append(
          _Plan(
              BATCH,
              group,
              tuple(axes),
              f"{self.source} jaxpr: axis 0 of inputs {list(group)} maps to"
              f" output axes {list(axes)} and is not mixed",
          )
      )
    return plans

  def shift(self) -> list[_Plan]:
    """Returns one plan per input that a constant shift cancels in."""
    plans = []
    for i, arg in enumerate(self.args):
      if not kernel_run.is_float(arg) or np.ndim(arg) < 1:
        continue
      in_states = [
          _SHIFTED if j == i else _CONST for j in range(len(self.args))
      ]
      out = self.states(SHIFT_RULE, in_states, _ShiftRule(), _CONST)
      if out is None:
        continue
      allowed = (_CONST, _INVARIANT, _SHIFTED)
      if any(s not in allowed for s in out) or all(s == _CONST for s in out):
        continue
      words = ["shifted" if s == _SHIFTED else "unchanged" for s in out]
      plans.append(
          _Plan(
              SHIFT_RULE,
              (i,),
              tuple(out),
              f"{self.source} jaxpr: a constant added to input {i} leaves the"
              f" outputs {words}",
          )
      )
    return plans


def _normal_or_zero(x: np.ndarray, info: Any) -> np.ndarray:
  magnitude = np.abs(x)
  return (magnitude == 0) | (
      (magnitude >= float(info.tiny)) & (magnitude <= float(info.max))
  )


def _scaled_input(value: Any, exponent: int) -> np.ndarray | None:
  """Scales `value` by 2^exponent, or returns None if it leaves the range."""
  array = np.asarray(value)
  info = jnp.finfo(array.dtype)
  magnitude = np.abs(array.astype(np.float64))
  nonzero = magnitude[magnitude > 0]
  if nonzero.size and (
      nonzero.max() * 2.0**exponent > float(info.max)
      or nonzero.min() < float(info.tiny)
  ):
    return None
  return (array.astype(np.float64) * 2.0**exponent).astype(array.dtype)


@dataclasses.dataclass(frozen=True)
class _Mismatch:
  """The first, worst element where a run disagrees with the expectation."""

  output_index: int
  index: list[int]
  expected: float
  got: float
  count: int
  extra: dict[str, Any]


def _worst(
    bad: np.ndarray, size: np.ndarray, expected: np.ndarray, got: np.ndarray
) -> tuple[list[int], float, float]:
  flat = int(np.argmax(np.where(bad, size, -1.0)))
  index = np.unravel_index(flat, bad.shape)
  return [int(i) for i in index], float(expected[index]), float(got[index])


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
    the number of elements skipped because they are not zero or normal.
  """
  skipped = 0
  for index, (b, g, degree) in enumerate(zip(base, got, plan.expected)):
    if not kernel_run.is_float(b):
      continue
    info = jnp.finfo(b.dtype)
    b64, g64 = kernel_run.as_float64(b), kernel_run.as_float64(g)
    expected = b64 * 2.0 ** (SCALE_EXPONENT * degree)
    with np.errstate(all="ignore"):
      valid = (
          np.isfinite(b64)
          & np.isfinite(g64)
          & _normal_or_zero(b64, info)
          & _normal_or_zero(g64, info)
          & _normal_or_zero(expected, info)
      )
    skipped += int(valid.size - valid.sum())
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
          skipped,
      )
  return None, skipped


def _compare_close(
    base: Sequence[np.ndarray],
    got: Sequence[np.ndarray],
    expected_of: Callable[[int, np.ndarray], np.ndarray],
    tolerance_of: Callable[[int, np.ndarray, np.ndarray], float],
) -> _Mismatch | None:
  """Compares runs elementwise within a tolerance per output.

  Args:
    base: The outputs of the run on the given inputs.
    got: The outputs of the run on the transformed inputs.
    expected_of: Maps an output index and its base value to the expected value.
    tolerance_of: Maps an output index, its base value and its expected value to
      the absolute tolerance. Not used for non-float outputs, which must match
      exactly.

  Returns:
    The first mismatch, or None if every output matches.
  """
  for index, (b, g) in enumerate(zip(base, got)):
    want = expected_of(index, b)
    if not kernel_run.is_float(b):
      bad = np.asarray(g) != np.asarray(want)
      if bad.any():
        w64, g64 = want.astype(np.float64), np.asarray(g).astype(np.float64)
        where, e, h = _worst(bad, np.ones(bad.shape), w64, g64)
        return _Mismatch(index, where, e, h, int(bad.sum()), {})
      continue
    w64, g64 = kernel_run.as_float64(want), kernel_run.as_float64(g)
    tolerance = tolerance_of(index, b, w64)
    with np.errstate(all="ignore"):
      finite = np.isfinite(w64) & np.isfinite(g64)
      ok = (
          (np.isnan(w64) & np.isnan(g64))
          | (np.isinf(w64) & (w64 == g64))
          | (finite & (np.abs(g64 - w64) <= tolerance))
      )
      size = np.where(finite, np.abs(g64 - w64), np.inf)
    bad = ~ok
    if bad.any():
      where, e, h = _worst(bad, size, w64, g64)
      return _Mismatch(
          index, where, e, h, int(bad.sum()), {"tolerance": float(tolerance)}
      )
  return None


def _max_finite(x: np.ndarray) -> float:
  finite = np.abs(x[np.isfinite(x)])
  return float(finite.max()) if finite.size else 0.0


@dataclasses.dataclass
class _Runner:
  """Runs the kernel on transformed inputs and judges each plan."""

  fn: Callable[..., Any]
  args: Sequence[Any]
  base: Sequence[np.ndarray]
  scope: findings.Scope
  location: str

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
    """Runs the kernel. Returns the outputs, or the error as a reason."""
    try:
      return kernel_run.run_interpret(self.fn, args)
    # Kernel code is untrusted; a failed run is UNKNOWN for the property.
    except Exception as e:  # pylint: disable=broad-exception-caught
      return f"interpret_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"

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
        severity=findings.Severity.ERROR,
        scope=self.scope,
        location=f"{self.location} output {mismatch.output_index}",
        message=message,
        witness={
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
    mismatch, _ = _compare_linearity(plan, self.base, got)
    if mismatch is None:
      return None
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
    perm = np.random.default_rng(PERMUTATION_SEED).permutation(size)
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

    def tolerance_of(index: int, b: np.ndarray, want: np.ndarray) -> float:
      del index, want
      u = kernel_run.unit_roundoff(b.dtype)
      return (
          PERMUTATION_TOLERANCE_ULPS * u * _max_finite(kernel_run.as_float64(b))
      )

    mismatch = _compare_close(self.base, got, expected_of, tolerance_of)
    if mismatch is None:
      return None
    return self._finding(
        plan,
        mismatch,
        f"Permuting axis 0 of inputs {list(plan.inputs)} does not permute"
        f" output {mismatch.output_index} the same way, though no op mixes"
        " values along that axis.",
        {
            "permutation_seed": PERMUTATION_SEED,
            "output_axis": plan.expected[mismatch.output_index],
        },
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
    info = jnp.finfo(x.dtype)
    x64 = x.astype(np.float64)
    largest = _max_finite(x64)
    if largest + SHIFT > float(info.max):
      return f"{SHIFT_RULE}:input_{i}_leaves_range"
    args = list(self.args)
    args[i] = (x64 + SHIFT).astype(x.dtype)
    got = self._execute(args)
    if isinstance(got, str):
      return f"{SHIFT_RULE}:{got}"
    u_in = kernel_run.unit_roundoff(x.dtype)

    def expected_of(index: int, b: np.ndarray) -> np.ndarray:
      if plan.expected[index] == _SHIFTED:
        return kernel_run.as_float64(b) + SHIFT
      return b

    def tolerance_of(index: int, b: np.ndarray, want: np.ndarray) -> float:
      del index
      rtol = _SHIFT_INPUT_ULPS * u_in * (
          SHIFT + largest
      ) + _SHIFT_OUTPUT_ULPS * kernel_run.unit_roundoff(b.dtype)
      return rtol * _max_finite(want)

    mismatch = _compare_close(self.base, got, expected_of, tolerance_of)
    if mismatch is None:
      return None
    want = (
        "shift by the same constant"
        if plan.expected[mismatch.output_index] == _SHIFTED
        else "stay the same"
    )
    return self._finding(
        plan,
        mismatch,
        f"Adding {SHIFT:g} to input {i} changes output"
        f" {mismatch.output_index} to {mismatch.got:g} at {mismatch.index}."
        f" The output should {want}. A softmax or log-sum-exp that does not"
        " subtract the running max overflows like this.",
        {"shift": SHIFT},
    )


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
  args, generated = kernel_run.concrete_args(example_args, input_seed)
  source = "kernel" if reference is None else "reference"
  assumptions = [
      f"applicability decided from the {source} jaxpr",
      "kernel ran on CPU in Pallas TPU interpret mode",
      "verdict covers the given inputs only",
  ]
  if generated:
    assumptions.append("inputs: seeded random")
  run_scope = dataclasses.replace(
      scope, assumptions=scope.assumptions + tuple(assumptions)
  )

  def result(
      verdict: findings.Verdict,
      reasons: Sequence[str],
      found: Sequence[findings.Finding] = (),
  ) -> findings.CheckResult:
    return findings.CheckResult(
        check=CHECK,
        verdict=verdict,
        scope=run_scope,
        findings=tuple(found),
        reasons=tuple(reasons),
        elapsed_s=time.monotonic() - start,
    )

  try:
    kernel_jaxpr = jaxpr_util.trace(fn, args)
    analysis_jaxpr = (
        kernel_jaxpr if reference is None else jaxpr_util.trace(reference, args)
    )
  # Kernel and reference code are untrusted; a trace failure is UNKNOWN.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        [f"trace_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"],
    )
  kernel_body = jaxpr_util.as_jaxpr(kernel_jaxpr)
  output_count = 0 if kernel_body is None else len(kernel_body.outvars)
  decider = _Decider(analysis_jaxpr, args, source, output_count)
  by_property = {
      LINEARITY: decider.linearity(),
      BATCH: decider.batch(),
      SHIFT_RULE: decider.shift(),
  }
  reasons = list(decider.notes)
  verdicts = []
  for prop, plans in by_property.items():
    if not plans:
      reasons.append(f"{prop}:out_of_scope")
      verdicts.append(findings.Verdict.OUT_OF_SCOPE)
  plans = []
  for property_plans in by_property.values():
    plans.extend(property_plans[:_MAX_RUNS_PER_PROPERTY])
  if not plans:
    return result(findings.Verdict.OUT_OF_SCOPE, reasons)
  base = None
  try:
    base = kernel_run.run_interpret(fn, args)
  # Kernel code is untrusted; without a base run nothing can be compared.
  except Exception as e:  # pylint: disable=broad-exception-caught
    return result(
        findings.Verdict.UNKNOWN,
        reasons
        + [f"interpret_error:{type(e).__name__}:{str(e)[:_MAX_ERROR_CHARS]}"],
    )
  runner = _Runner(
      fn, args, base, run_scope, kernel_run.pallas_location(kernel_jaxpr)
  )
  found = []
  for plan in plans:
    if time.monotonic() - start >= budget_s:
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
  return result(findings.combine_verdicts(verdicts), reasons, found)
