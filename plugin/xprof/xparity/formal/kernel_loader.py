"""Loads a kernel and its example inputs from command-line strings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import importlib
import importlib.util
import os
import re
import sys
from typing import Any

import ml_dtypes
import numpy as np

_SHAPE_RE = re.compile(r"^\s*([a-z0-9_]+)\[([0-9,\s]*)\]\s*$")
_DTYPES = {
    "f32": np.float32,
    "float32": np.float32,
    "f64": np.float64,
    "bf16": ml_dtypes.bfloat16,
    "bfloat16": ml_dtypes.bfloat16,
    "f16": np.float16,
    "float16": np.float16,
    "s32": np.int32,
    "int32": np.int32,
    "s8": np.int8,
    "int8": np.int8,
    "u8": np.uint8,
    "pred": np.bool_,
    "bool": np.bool_,
}


def _load_module(spec: str) -> Any:
  """Imports a module from a dotted name or a `.py` file path."""
  if spec.endswith(".py") or os.sep in spec:
    path = os.path.abspath(spec)
    if not os.path.isfile(path):
      raise FileNotFoundError(path)
    name = "_xparity_formal_" + re.sub(r"\W", "_", path)
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
      raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module
  return importlib.import_module(spec)


def load_callable(target: str) -> Callable[..., Any]:
  """Loads `module:name` or `path/to/file.py:name`.

  Args:
    target: The module (dotted name or file path) and the attribute name,
      separated by the last `:`.

  Returns:
    The attribute.

  Raises:
    ValueError: `target` has no `:`.
    FileNotFoundError: The file does not exist.
  """
  module_spec, sep, attr = target.rpartition(":")
  if not sep or not module_spec or not attr:
    raise ValueError(f"expected module:name or file.py:name, got {target!r}")
  return getattr(_load_module(module_spec), attr)


def parse_shapes(text: str) -> list[tuple[tuple[int, ...], Any]]:
  """Parses `f32[256,512];bf16[8,128]` into (shape, dtype) pairs.

  Args:
    text: Shapes separated by `;`.

  Returns:
    The (shape, numpy dtype) pairs.

  Raises:
    ValueError: A shape or dtype cannot be parsed.
  """
  out = []
  for part in text.split(";"):
    if not part.strip():
      continue
    match = _SHAPE_RE.match(part)
    if match is None or match.group(1) not in _DTYPES:
      raise ValueError(f"bad shape {part!r}; expected for example f32[8,128]")
    dims = tuple(int(d) for d in match.group(2).split(",") if d.strip())
    out.append((dims, _DTYPES[match.group(1)]))
  return out


def random_args(
    shapes: Sequence[tuple[tuple[int, ...], Any]], seed: int = 0
) -> tuple[np.ndarray, ...]:
  """Makes seeded random arrays: normal floats, small ints, random bools."""
  rng = np.random.default_rng(seed)
  out = []
  for shape, dtype in shapes:
    kind = np.dtype(dtype).kind
    if kind == "b":
      out.append(rng.random(shape) < 0.5)
    elif kind in "iu":
      out.append(rng.integers(0, 8, size=shape).astype(dtype))
    else:
      out.append(rng.standard_normal(shape).astype(np.float32).astype(dtype))
  return tuple(out)


def load_args(args: str, shapes: str, seed: int) -> tuple[Any, ...]:
  """Builds example arguments from `--args` or `--shapes`.

  Args:
    args: `module:name` of a zero-argument function that returns the example
      arguments, or empty.
    shapes: Shapes for seeded random inputs, used when `args` is empty.
    seed: Seed for the random inputs.

  Returns:
    The example arguments.

  Raises:
    ValueError: Neither or both of `args` and `shapes` are given.
  """
  if bool(args) == bool(shapes):
    raise ValueError("give exactly one of --args and --shapes")
  if args:
    return tuple(load_callable(args)())
  return random_args(parse_shapes(shapes), seed)
