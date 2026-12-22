"""Tracing and jaxpr walking helpers shared by the static checks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import dataclasses
from typing import Any

import jax
import numpy as np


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
  name = np.dtype(dtype).name
  short = {
      "float32": "f32",
      "float64": "f64",
      "bfloat16": "bf16",
      "float16": "f16",
      "int32": "s32",
      "int64": "s64",
      "int8": "s8",
      "uint8": "u8",
      "uint32": "u32",
      "bool": "pred",
  }.get(name, name)
  return f"{short}[{','.join(str(d) for d in shape)}]"


# Device kinds that JAX reports for TPU targets, for the abstract mesh.
_TPU_DEVICE_KINDS = {
    "tpu7x": "TPU7x",
    "v7x": "TPU7x",
    "v6e": "TPU v6 lite",
    "v5e": "TPU v5 lite",
    "v5p": "TPU v5p",
    "v4": "TPU v4",
}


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
  """Returns `file:line` of the user frame of an equation, or "" if unknown."""
  try:
    # The public `jax.extend.source_info_util` is not available in every JAX
    # build, so this uses the private module, which may move between JAX
    # versions. The import is local so that a move only loses source lines.
    # pylint: disable-next=g-import-not-at-top  # Private JAX module, see above.
    from jax._src import source_info_util

    return source_info_util.summarize(eqn.source_info)
  except (ImportError, AttributeError, TypeError):
    return ""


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
    inner_call = pallas_call
    if prim == "pallas_call":
      inner_call = pallas_call_name(eqn)
      path = f"{prefix}pallas_call[{inner_call}]"
    for key, sub in sub_jaxprs(eqn):
      yield from _walk(sub, f"{path}/{key}/", inner_call)


def pallas_calls(closed_jaxpr: Any) -> list[Site]:
  """Returns the sites of every `pallas_call` equation, nested ones too."""
  return [
      s for s in walk(closed_jaxpr) if s.eqn.primitive.name == "pallas_call"
  ]
