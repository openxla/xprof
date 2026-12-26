"""Evaluates a jaxpr on the CPU and carries an abstract state per value.

Some checks need the concrete value of every intermediate of a reference
function together with extra state: an error bound, a degree of homogeneity,
or the axis that carries a batch. `evaluate` walks the jaxpr one equation at a
time, computes each result with the primitive itself, and asks a rule for the
state of each result. It enters `pjit`, `custom_jvp_call` and other call
primitives, so rules never see them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax

from xprof.xparity.formal import jaxpr_util

# Primitives that call one nested jaxpr on their own inputs.
_CALL_PRIMITIVES = frozenset({
    "pjit",
    "jit",
    "closed_call",
    "core_call",
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
    "remat",
    "checkpoint",
})
_CALL_PARAMS = ("jaxpr", "call_jaxpr", "fun_jaxpr")
# Primitives that cannot run eagerly on a CPU outside interpret mode.
_NOT_EVALUATED = frozenset({"pallas_call"})

# rule(eqn, in_values, out_values, in_states) -> one state per result.
Rule = Callable[
    [Any, Sequence[Any], Sequence[Any], Sequence[Any]], Sequence[Any]
]
# const_state(value) -> the state of a literal or a constant.
ConstState = Callable[[Any], Any]


class UndecidedError(Exception):
  """A rule or the walk cannot handle an equation.

  The message is a stable reason token, for example `primitive:while`.
  """


def evaluate(
    closed_jaxpr: Any,
    args: Sequence[Any],
    in_states: Sequence[Any],
    *,
    rule: Rule,
    const_state: ConstState,
) -> tuple[list[Any], list[Any]]:
  """Evaluates a closed jaxpr on the CPU with a state per value.

  Args:
    closed_jaxpr: The result of `jaxpr_util.trace`.
    args: Concrete input arrays.
    in_states: The state of each input.
    rule: Gives the states of the results of one equation.
    const_state: Gives the state of a literal or a constant.

  Returns:
    The output values and the output states.

  Raises:
    UndecidedError: A rule cannot handle an equation, or the jaxpr has a
      primitive that cannot run eagerly here.
  """
  jaxpr = jaxpr_util.as_jaxpr(closed_jaxpr)
  if jaxpr is None:
    raise TypeError(f"not a jaxpr: {type(closed_jaxpr).__name__}")
  cpu = jax.devices("cpu")[0]
  with jax.default_device(cpu):
    return _evaluate(
        jaxpr,
        jaxpr_util.consts_of(closed_jaxpr),
        list(args),
        list(in_states),
        rule,
        const_state,
    )


def _call_body(eqn: Any) -> tuple[Any, list[Any]] | None:
  """Returns (jaxpr, consts) of the nested jaxpr a call primitive runs.

  Args:
    eqn: The equation of a call primitive, for example `pjit`.

  Returns:
    The body jaxpr and its consts, or None if no param in `_CALL_PARAMS` holds
    a jaxpr with one input per operand of `eqn`.
  """
  for key in _CALL_PARAMS:
    if key not in eqn.params:
      continue
    value = eqn.params[key]
    body = jaxpr_util.as_jaxpr(value)
    if body is not None and len(body.invars) == len(eqn.invars):
      return body, jaxpr_util.consts_of(value)
  return None


def bind(eqn: Any, values: Sequence[Any]) -> list[Any]:
  """Binds the primitive of `eqn` to `values` with the equation's params.

  Args:
    eqn: The equation.
    values: One value per operand.

  Returns:
    The results, always as a list.
  """
  # Newer JAX versions return only the params. Older ones return
  # (subfuns, params).
  bind_params = eqn.primitive.get_bind_params(eqn.params)
  if isinstance(bind_params, Mapping):
    subfuns, params = [], bind_params
  else:
    subfuns, params = bind_params
  out = eqn.primitive.bind(*subfuns, *values, **params)
  return list(out) if eqn.primitive.multiple_results else [out]


def _evaluate(
    jaxpr: Any,
    consts: Sequence[Any],
    args: Sequence[Any],
    states: Sequence[Any],
    rule: Rule,
    const_state: ConstState,
) -> tuple[list[Any], list[Any]]:
  """Evaluates an open jaxpr with its constants. See `evaluate`."""
  env: dict[Any, tuple[Any, Any]] = {}

  def write(var: Any, value: Any, state: Any) -> None:
    if type(var).__name__ == "DropVar":
      return
    env[var] = (value, state)

  def read(atom: Any) -> tuple[Any, Any]:
    try:
      return env[atom]
    except (KeyError, TypeError):
      # Literals are not in the map, and some JAX versions cannot hash them.
      if not hasattr(atom, "val"):
        raise
      return atom.val, const_state(atom.val)

  for var, value in zip(jaxpr.constvars, consts):
    write(var, value, const_state(value))
  for var, value, state in zip(jaxpr.invars, args, states):
    write(var, value, state)
  for eqn in jaxpr.eqns:
    pairs = [read(a) for a in eqn.invars]
    in_values = [p[0] for p in pairs]
    in_states = [p[1] for p in pairs]
    name = eqn.primitive.name
    body = _call_body(eqn) if name in _CALL_PRIMITIVES else None
    if body is not None:
      out_values, out_states = _evaluate(
          body[0], body[1], in_values, in_states, rule, const_state
      )
    elif name in _NOT_EVALUATED:
      raise UndecidedError(f"primitive:{name}")
    else:
      out_values = bind(eqn, in_values)
      out_states = list(rule(eqn, in_values, out_values, in_states))
    for var, value, state in zip(eqn.outvars, out_values, out_states):
      write(var, value, state)
  pairs = [read(a) for a in jaxpr.outvars]
  return [p[0] for p in pairs], [p[1] for p in pairs]
