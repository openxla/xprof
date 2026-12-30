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
"""Runs a kernel once on the CPU for the checks that compare outputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import io
import math
from typing import Any

from absl import logging
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_loader


def is_float_dtype(dtype: Any) -> bool:
  """True if `dtype` is a real floating-point dtype (bfloat16 included).

  Extended JAX dtypes, such as PRNG keys or semaphores, are not NumPy dtypes
  and give False.

  Args:
    dtype: A dtype, or None.

  Returns:
    Whether `dtype` is a real floating-point dtype.
  """
  if dtype is None:
    return False
  try:
    return bool(jnp.issubdtype(dtype, jnp.floating))
  except TypeError:
    return False


def is_float(x: Any) -> bool:
  """True if `x` has a real floating-point dtype (bfloat16 included)."""
  return is_float_dtype(getattr(x, "dtype", None))


def is_complex_dtype(dtype: Any) -> bool:
  """True if `dtype` is a complex floating-point dtype.

  Args:
    dtype: A dtype, or None. Extended JAX dtypes give False.

  Returns:
    Whether `dtype` is a complex floating-point dtype.
  """
  if dtype is None:
    return False
  try:
    return bool(jnp.issubdtype(dtype, jnp.complexfloating))
  except TypeError:
    return False


def is_complex(value: Any) -> bool:
  """True if `value` is a Python complex or has a complex dtype."""
  if isinstance(value, complex):
    return True
  return is_complex_dtype(getattr(value, "dtype", None))


def unit_roundoff(dtype: Any) -> float:
  """Returns the unit roundoff u of a float dtype, half its machine epsilon."""
  return float(jnp.finfo(dtype).eps) / 2.0


def gamma(n: int, u: float) -> float:
  """Returns gamma_n = n u / (1 - n u), or infinity when n u >= 1."""
  if n <= 0:
    return 0.0
  nu = n * u
  return math.inf if nu >= 1.0 else nu / (1.0 - nu)


def concrete_args(
    example_args: Sequence[Any], seed: int
) -> tuple[list[Any], bool]:
  """Replaces `jax.ShapeDtypeStruct` leaves with seeded random arrays.

  Args:
    example_args: Arrays, `jax.ShapeDtypeStruct` values, nested PyTrees, or
      other values.
    seed: Seed for the random arrays.

  Returns:
    The arguments, and True if any leaf was generated at random.
  """
  leaves, treedef = jax.tree.flatten(list(example_args))
  abstract = [a for a in leaves if isinstance(a, jax.ShapeDtypeStruct)]
  if not abstract:
    return list(example_args), False
  made = iter(
      kernel_loader.random_args([(a.shape, a.dtype) for a in abstract], seed)
  )
  filled = [
      next(made) if isinstance(a, jax.ShapeDtypeStruct) else a for a in leaves
  ]
  return treedef.unflatten(filled), True


def _vmap_semantics(eqn: Any) -> tuple[Any, ...] | None:
  """Returns full dimension semantics for a `pallas_call` under `jax.vmap`.

  `jax.vmap` adds grid axes to a `pallas_call` but keeps the user's
  `dimension_semantics`, which then has fewer entries than the grid. The TPU
  lowering marks each added axis parallel. Interpret mode does not, and
  fails on the length mismatch. This function applies the lowering rule.

  Args:
    eqn: A `pallas_call` equation.

  Returns:
    The semantics with one entry per grid axis, or None if the equation
    needs no change.
  """
  grid_mapping = eqn.params["grid_mapping"]
  vmapped = set(grid_mapping.vmapped_dims)
  semantics = getattr(
      eqn.params.get("compiler_params"), "dimension_semantics", None
  )
  grid_rank = len(grid_mapping.grid)
  if not vmapped or semantics is None:
    return None
  if len(semantics) + len(vmapped) != grid_rank:
    return None
  user = iter(semantics)
  return tuple(
      pltpu.PARALLEL if axis in vmapped else next(user)
      for axis in range(grid_rank)
  )


def needs_vmap_semantics(calls: Sequence[jaxpr_util.Site]) -> bool:
  """Returns True if any `pallas_call` site needs `jax.vmap` semantics."""
  return any(_vmap_semantics(s.eqn) is not None for s in calls)


def _with_vmap_semantics(value: Any) -> Any:
  """Returns `value` with `_vmap_semantics` applied to every `pallas_call`."""
  jaxpr = jaxpr_util.as_jaxpr(value)
  if jaxpr is None:
    return value
  eqns = []
  changed = False
  for eqn in jaxpr.eqns:
    new_eqn = eqn
    if eqn.primitive.name == "pallas_call":
      semantics = _vmap_semantics(eqn)
      if semantics is not None:
        params = dict(eqn.params)
        params["compiler_params"] = dataclasses.replace(
            params["compiler_params"], dimension_semantics=semantics
        )
        new_eqn = eqn.replace(params=params)
    else:
      params = {k: _with_vmap_params(v) for k, v in eqn.params.items()}
      if any(params[k] is not v for k, v in eqn.params.items()):
        new_eqn = eqn.replace(params=params)
    changed |= new_eqn is not eqn
    eqns.append(new_eqn)
  if not changed:
    return value
  new_jaxpr = jaxpr.replace(eqns=eqns)
  if jaxpr is value:
    return new_jaxpr
  return value.replace(jaxpr=new_jaxpr)


def _with_vmap_params(value: Any) -> Any:
  """Applies `_with_vmap_semantics` to a parameter that may hold jaxprs."""
  if jaxpr_util.as_jaxpr(value) is not None:
    return _with_vmap_semantics(value)
  if isinstance(value, (tuple, list)):
    items = [_with_vmap_params(v) for v in value]
    if any(new is not old for new, old in zip(items, value)):
      return type(value)(items)
  return value


def _call_with_vmap_semantics(
    fn: Callable[..., Any], args: Sequence[Any]
) -> list[Any]:
  """Traces `fn`, applies `_vmap_semantics`, and evaluates the result."""
  closed = jax.make_jaxpr(fn)(*args)
  return jaxpr_util.eval_closed(
      _with_vmap_semantics(closed), *jax.tree.leaves(list(args))
  )


def flush_effects(*, raising: bool) -> None:
  """Waits for pending JAX effects, for example interpret-mode prints.

  Call it before leaving `contextlib.redirect_stdout`, also when the kernel
  raised, so that a late print cannot reach the real stdout or the buffer of
  the next run.

  Args:
    raising: Whether another exception is already propagating. Then an error
      from the barrier is logged, not raised, so that it does not hide the first
      error.
  """
  try:
    jax.effects_barrier()
  # The barrier re-raises errors of pending effects of untrusted kernel code.
  except Exception:  # pylint: disable=broad-exception-caught
    if not raising:
      raise
    logging.info("kernel_run: effects barrier failed after an error")


def run_interpret(
    fn: Callable[..., Any],
    args: Sequence[Any],
    *,
    params: Any = None,
    vmap_semantics: bool = False,
    stdout: io.StringIO | None = None,
) -> list[np.ndarray]:
  """Runs `fn(*args)` once on the CPU device, in Pallas TPU interpret mode.

  Plain JAX code runs as usual. Exceptions from the kernel reach the caller.
  Text that the kernel or interpret mode prints goes to `stdout`, never to
  `sys.stdout`, so it cannot corrupt JSON output of the caller.

  Args:
    fn: The kernel wrapper.
    args: Concrete arguments.
    params: `pltpu.InterpretParams` to activate, or None for default params.
    vmap_semantics: When True, rewrites vmapped `pallas_call` nodes to fill in
      parallel semantics for `jax.vmap` grid axes before running.
    stdout: Buffer that receives the printed text. If None, the text is written
      to the info log.

  Returns:
    The output leaves as numpy arrays.
  """
  interpret_params = pltpu.InterpretParams() if params is None else params
  captured = io.StringIO() if stdout is None else stdout
  pltpu.reset_tpu_interpret_mode_state()
  try:
    cpu = jax.devices("cpu")[0]
    with (
        contextlib.redirect_stdout(captured),
        jax.default_device(cpu),
        pltpu.force_tpu_interpret_mode(interpret_params),
    ):

      def _place_on_cpu(arg: Any) -> Any:
        if isinstance(arg, jax.Array):
          # Copy so donated inputs do not alias or delete the caller's array.
          return jax.device_put(arg, cpu).copy()
        if hasattr(arg, "shape"):
          return jax.device_put(arg, cpu)
        return arg

      failed = True
      try:
        device_args = jax.tree.map(_place_on_cpu, list(args))
        if vmap_semantics:
          out = _call_with_vmap_semantics(fn, device_args)
        else:
          out = fn(*device_args)
        out = jax.block_until_ready(out)
        failed = False
      finally:
        flush_effects(raising=failed)
    return [np.asarray(x) for x in jax.tree.leaves(out)]
  finally:
    pltpu.reset_tpu_interpret_mode_state()
    if stdout is None and captured.getvalue():
      logging.info(
          "kernel_run: interpret mode printed: %s", captured.getvalue()
      )


def as_float64(x: Any) -> np.ndarray:
  """Returns `x` as a float64 numpy array (bfloat16 included)."""
  return np.asarray(x).astype(np.float64)


def pallas_calls_location(calls: Sequence[jaxpr_util.Site]) -> str:
  """Returns `pallas_call[name], ...` for `calls`, or `kernel` when empty."""
  names = sorted({jaxpr_util.pallas_call_name(s.eqn) for s in calls})
  if not names:
    return "kernel"
  return ", ".join(f"pallas_call[{n}]" for n in names)
