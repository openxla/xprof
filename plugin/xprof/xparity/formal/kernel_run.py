"""Runs a kernel once on the CPU for the checks that compare outputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import kernel_loader


def is_float(x: Any) -> bool:
  """True if `x` has a real floating-point dtype (bfloat16 included)."""
  dtype = getattr(x, "dtype", None)
  return dtype is not None and bool(jnp.issubdtype(dtype, jnp.floating))


def unit_roundoff(dtype: Any) -> float:
  """Returns the unit roundoff u of a float dtype, half its machine epsilon."""
  return float(jnp.finfo(dtype).eps) / 2.0


def concrete_args(
    example_args: Sequence[Any], seed: int
) -> tuple[list[Any], bool]:
  """Replaces `jax.ShapeDtypeStruct` values with seeded random arrays.

  Args:
    example_args: Arrays, `jax.ShapeDtypeStruct` values or other values.
    seed: Seed for the random arrays.

  Returns:
    The arguments, and True if any of them was made at random.
  """
  abstract = [a for a in example_args if isinstance(a, jax.ShapeDtypeStruct)]
  if not abstract:
    return list(example_args), False
  made = iter(
      kernel_loader.random_args([(a.shape, a.dtype) for a in abstract], seed)
  )
  return [
      next(made) if isinstance(a, jax.ShapeDtypeStruct) else a
      for a in example_args
  ], True


def run_interpret(
    fn: Callable[..., Any], args: Sequence[Any]
) -> list[np.ndarray]:
  """Runs `fn(*args)` once on the CPU device, in Pallas TPU interpret mode.

  Plain JAX code runs as usual. Exceptions from the kernel reach the caller.

  Args:
    fn: The kernel wrapper.
    args: Concrete arguments.

  Returns:
    The output leaves as numpy arrays.
  """
  pltpu.reset_tpu_interpret_mode_state()
  try:
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu), pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams()
    ):
      device_args = [
          jax.device_put(a, cpu) if hasattr(a, "shape") else a for a in args
      ]
      out = jax.block_until_ready(fn(*device_args))
    return [np.asarray(x) for x in jax.tree.leaves(out)]
  finally:
    pltpu.reset_tpu_interpret_mode_state()


def as_float64(x: Any) -> np.ndarray:
  """Returns `x` as a float64 numpy array (bfloat16 included)."""
  return np.asarray(x).astype(np.float64)


def pallas_location(closed_jaxpr: Any) -> str:
  """Returns `pallas_call[name], ...` for a traced kernel, or `kernel`."""
  names = sorted({
      jaxpr_util.pallas_call_name(s.eqn)
      for s in jaxpr_util.pallas_calls(closed_jaxpr)
  })
  if not names:
    return "kernel"
  return ", ".join(f"pallas_call[{n}]" for n in names)
