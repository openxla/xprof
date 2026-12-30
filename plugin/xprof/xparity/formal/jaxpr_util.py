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
"""Tracing and jaxpr walking helpers shared by the static checks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import dataclasses
import types
from typing import Any

import jax
from jax.extend import source_info_util
import numpy as np

from xprof.xparity.formal import findings

# Primitives that give their operands in order to their only sub-jaxpr and
# return its results in order. `jax.checkpoint` traces to `remat_p`, which is
# `remat2` in jax/_src/ad_checkpoint.py:549. The set also has `checkpoint`, a
# name that other JAX versions can give to the same primitive.
CALL_PRIMITIVES = frozenset({
    "jit",
    "pjit",
    "closed_call",
    "core_call",
    "remat2",
    "checkpoint",
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
})


@dataclasses.dataclass(frozen=True)
class Site:
  """One equation and where it sits in the nest of jaxprs.

  Attributes:
    eqn: The equation.
    path: Readable path from the top jaxpr, for example
      `pallas_call[matmul_kernel]/dot_general#2`.
    pallas_call: Name of the enclosing `pallas_call`, or None at the top level.
  """

  eqn: Any
  path: str
  pallas_call: str | None


def shape_string(x: Any) -> str:
  """Formats the shape and dtype of an array, for example `f32[8,128]`.

  Args:
    x: An array, a `jax.ShapeDtypeStruct`, or a Python scalar.

  Returns:
    The formatted string. Values without a shape give their type name.
  """
  shape = getattr(x, "shape", None)
  dtype = getattr(x, "dtype", None)
  if shape is None or dtype is None:
    return type(x).__name__
  try:
    name = np.dtype(dtype).name
  except TypeError:
    name = getattr(dtype, "name", str(dtype))
  short = findings.SHORT_DTYPE_NAMES.get(name, name)
  return f"{short}[{','.join(str(d) for d in shape)}]"


def np_dot_general(lhs: Any, rhs: Any, dimension_numbers: Any) -> np.ndarray:
  """Computes `jax.lax.dot_general` in numpy float64.

  The checks use it for error bounds, which must not round, underflow or
  overflow in a narrower dtype.

  Args:
    lhs: The left operand.
    rhs: The right operand.
    dimension_numbers: `((lhs_contract, rhs_contract), (lhs_batch, rhs_batch))`,
      as in the `dot_general` equation params.

  Returns:
    The float64 result, with the output axes of `dot_general`: batch, then the
    free axes of `lhs`, then the free axes of `rhs`.
  """
  lhs = np.asarray(lhs, np.float64)
  rhs = np.asarray(rhs, np.float64)
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
  lhs_axes = list(range(lhs.ndim))
  rhs_axes = list(range(lhs.ndim, lhs.ndim + rhs.ndim))
  for l, r in zip(lhs_contract, rhs_contract):
    rhs_axes[int(r)] = lhs_axes[int(l)]
  for l, r in zip(lhs_batch, rhs_batch):
    rhs_axes[int(r)] = lhs_axes[int(l)]
  lhs_skip = {int(d) for d in (*lhs_contract, *lhs_batch)}
  rhs_skip = {int(d) for d in (*rhs_contract, *rhs_batch)}
  out_axes = (
      [lhs_axes[int(d)] for d in lhs_batch]
      + [lhs_axes[d] for d in range(lhs.ndim) if d not in lhs_skip]
      + [rhs_axes[d] for d in range(rhs.ndim) if d not in rhs_skip]
  )
  return np.einsum(lhs, lhs_axes, rhs, rhs_axes, out_axes)


# Device kinds that JAX reports for TPU targets, for the abstract mesh.
_TPU_DEVICE_KINDS = types.MappingProxyType({
    "tpu7x": "TPU7x",
    "v7x": "TPU7x",
    "v6e": "TPU v6 lite",
    "v5e": "TPU v5 lite",
    "v5p": "TPU v5p",
    "v4": "TPU v4",
})


def target_device_context(
    target: str,
) -> contextlib.AbstractContextManager[None]:
  """Returns a context that makes tracing on a CPU host see a TPU device.

  Some Pallas TPU code asks for the TPU device kind while it traces (for
  example to pick block sizes or a lowering rule). With no TPU attached, that
  fails unless an abstract mesh names a TPU device. The mesh has one device
  and an Auto axis, so it does not change how inputs are sharded.

  Args:
    target: The target name, for example `tpu7x`. Non-TPU targets and JAX
      versions without abstract meshes get a null context.
  """
  kind = _TPU_DEVICE_KINDS.get(target.strip().lower())
  sharding = jax.sharding
  if kind is None or not all(
      hasattr(sharding, name)
      for name in (
          "AbstractDevice",
          "AbstractMesh",
          "AxisType",
          "use_abstract_mesh",
      )
  ):
    return contextlib.nullcontext()
  device = sharding.AbstractDevice(kind, 1, "tpu")
  prev = (
      sharding.get_abstract_mesh()
      if hasattr(sharding, "get_abstract_mesh")
      else None
  )
  if prev is not None and not prev.empty and hasattr(prev, "update"):
    mesh = prev.update(abstract_device=device)
  else:
    mesh = sharding.AbstractMesh(
        (1,), ("x",), (sharding.AxisType.Auto,), abstract_device=device
    )
  return sharding.use_abstract_mesh(mesh)


def abstract_args(example_args: Sequence[Any]) -> list[Any]:
  """Replaces arrays with `jax.ShapeDtypeStruct`, keeping other values."""
  out = []
  for a in example_args:
    if hasattr(a, "shape") and hasattr(a, "dtype"):
      out.append(jax.ShapeDtypeStruct(a.shape, a.dtype))
    else:
      out.append(a)
  return out


def trace(fn: Callable[..., Any], example_args: Sequence[Any]) -> Any:
  """Traces `fn` to a closed jaxpr without running it.

  Args:
    fn: The kernel wrapper.
    example_args: Arrays or `jax.ShapeDtypeStruct` values.

  Returns:
    The closed jaxpr.
  """
  return jax.make_jaxpr(fn)(*abstract_args(example_args))


def as_jaxpr(value: Any) -> Any | None:
  """Returns the open jaxpr inside `value`, or None if it holds none.

  JAX has no public jaxpr class outside `jax.extend`, and newer versions merge
  `ClosedJaxpr` into `Jaxpr`. So this test uses the attributes that every
  version has: a jaxpr has `eqns` and `invars`, and an old `ClosedJaxpr` holds
  one in `jaxpr`.

  Args:
    value: Any equation parameter.
  """
  if hasattr(value, "eqns") and hasattr(value, "invars"):
    return value
  inner = getattr(value, "jaxpr", None)
  if hasattr(inner, "eqns") and hasattr(inner, "invars"):
    return inner
  return None


def consts_of(value: Any) -> list[Any]:
  """Returns the constants of a closed jaxpr, or [] if it has none."""
  return list(getattr(value, "consts", None) or ())


def eval_closed(value: Any, *args: Any) -> list[Any]:
  """Evaluates a closed jaxpr on `args` with public `jax.core.eval_jaxpr`."""
  jaxpr = as_jaxpr(value)
  if jaxpr is None:
    raise TypeError(f"not a jaxpr: {type(value).__name__}")
  return jax.core.eval_jaxpr(jaxpr, consts_of(value), *args)


def sub_jaxprs(eqn: Any) -> Iterator[tuple[str, Any]]:
  """Yields (param name, jaxpr) for each jaxpr held in the params of `eqn`."""
  for key, value in eqn.params.items():
    inner = as_jaxpr(value)
    if inner is not None:
      yield key, inner
    elif isinstance(value, (tuple, list)):
      for i, item in enumerate(value):
        inner = as_jaxpr(item)
        if inner is not None:
          yield f"{key}[{i}]", inner


def pallas_call_name(eqn: Any) -> str:
  """Returns a readable name for a `pallas_call` equation."""
  name = eqn.params.get("name")
  if name:
    return str(name)
  metadata = eqn.params.get("name_and_src_info")
  if metadata is not None:
    return str(getattr(metadata, "name", metadata))
  return "pallas_call"


def source_line(eqn: Any) -> str:
  """Returns the summarized user frame of an equation, or "" if unknown.

  Formats frames as returned by `jax.extend.source_info_util.summarize`, for
  example `file:line:col (func)` (or `file:line (func)` when the start column
  is zero).

  Args:
    eqn: The equation whose `source_info` is summarized.
  """
  try:
    return source_info_util.summarize(eqn.source_info)
  except (AttributeError, TypeError):
    return ""


def child_context(
    prefix: str, eqn: Any, index: int, pallas_call: str | None
) -> tuple[str, str | None]:
  """Returns the path and the kernel name for the sub-jaxprs of an equation.

  `walk`, `walk_jaxprs` and `precision_sources.levels_of` use it, so they give
  the same paths.

  Args:
    prefix: The path prefix of the jaxpr that holds the equation.
    eqn: The equation.
    index: The position of the equation in its jaxpr.
    pallas_call: The name of the enclosing `pallas_call`, or None.

  Returns:
    `(path, pallas_call)` for the sub-jaxprs.
  """
  prim = eqn.primitive.name
  if prim == "pallas_call":
    inner_call = pallas_call_name(eqn)
    return f"{prefix}pallas_call[{inner_call}]", inner_call
  return f"{prefix}{prim}#{index}", pallas_call


def walk_jaxprs(closed_jaxpr: Any) -> Iterator[tuple[str, Any, str | None]]:
  """Yields `(prefix, jaxpr, pallas_call)` for the top and every nested jaxpr.

  Uses the same pre-order traversal and path prefix format as `walk()`.

  Args:
    closed_jaxpr: The result of `trace`.

  Yields:
    `(prefix, jaxpr, pallas_call)` tuples in pre-order.
  """
  top = as_jaxpr(closed_jaxpr)
  if top is None:
    raise TypeError(f"not a jaxpr: {type(closed_jaxpr).__name__}")
  yield from _walk_jaxprs(top, "", None)


def _walk_jaxprs(
    jaxpr: Any, prefix: str, pallas_call: str | None
) -> Iterator[tuple[str, Any, str | None]]:
  yield prefix, jaxpr, pallas_call
  for i, eqn in enumerate(jaxpr.eqns):
    path, inner_call = child_context(prefix, eqn, i, pallas_call)
    for key, sub in sub_jaxprs(eqn):
      yield from _walk_jaxprs(sub, f"{path}/{key}/", inner_call)


def walk(closed_jaxpr: Any) -> Iterator[Site]:
  """Yields every equation in a closed jaxpr and in all nested jaxprs.

  The walk enters `pallas_call` kernel bodies, `cond` branches, loop bodies,
  `pjit` calls and custom-derivative rules.

  Args:
    closed_jaxpr: The result of `trace`.

  Yields:
    One `Site` per equation, parents before children.
  """
  top = as_jaxpr(closed_jaxpr)
  if top is None:
    raise TypeError(f"not a jaxpr: {type(closed_jaxpr).__name__}")
  yield from _walk(top, "", None)


def _walk(jaxpr: Any, prefix: str, pallas_call: str | None) -> Iterator[Site]:
  for i, eqn in enumerate(jaxpr.eqns):
    prim = eqn.primitive.name
    path = f"{prefix}{prim}#{i}"
    yield Site(eqn=eqn, path=path, pallas_call=pallas_call)
    child_path, inner_call = child_context(prefix, eqn, i, pallas_call)
    for key, sub in sub_jaxprs(eqn):
      yield from _walk(sub, f"{child_path}/{key}/", inner_call)


def pallas_calls(closed_jaxpr: Any) -> list[Site]:
  """Returns the sites of every `pallas_call` equation, nested ones too."""
  return [
      s for s in walk(closed_jaxpr) if s.eqn.primitive.name == "pallas_call"
  ]
