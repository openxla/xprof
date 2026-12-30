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
"""Loads a kernel and its example inputs from command-line strings."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import importlib
import importlib.util
import os
import re
import sys
import types
from typing import Any

import ml_dtypes
import numpy as np

from xprof.xparity.formal import findings

_SHAPE_RE = re.compile(r"^\s*([a-z0-9_]+)\[([0-9,\s]*)\]\s*$")
_CANONICAL_DTYPES = types.MappingProxyType({
    "float32": np.float32,
    "float64": np.float64,
    "bfloat16": ml_dtypes.bfloat16,
    "float16": np.float16,
    "int64": np.int64,
    "int32": np.int32,
    "int8": np.int8,
    "uint32": np.uint32,
    "uint8": np.uint8,
    "bool": np.bool_,
})


def _with_short_names(
    canonical: Mapping[str, Any],
) -> types.MappingProxyType[str, Any]:
  """Adds the short name of each dtype, for example `f32`, to `canonical`."""
  out = dict(canonical)
  for name, short in findings.SHORT_DTYPE_NAMES.items():
    if name in canonical:
      out[short] = canonical[name]
  return types.MappingProxyType(out)


_DTYPES = _with_short_names(_CANONICAL_DTYPES)
_SHAPE_EXAMPLE = "f32[8,128]"


def _module_name(canonical_path: str) -> str:
  """Returns a collision-free module name for a canonical `.py` path."""
  digest = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()[:16]
  stem = os.path.splitext(os.path.basename(canonical_path))[0]
  safe_stem = re.sub(r"\W", "_", stem)
  return f"_xparity_formal_{safe_stem}_{digest}"


def _load_module(spec: str) -> Any:
  """Imports a module from a dotted name or a `.py` file path."""
  if spec.endswith(".py") or os.sep in spec:
    path = os.path.abspath(spec)
    if not os.path.isfile(path):
      raise FileNotFoundError(path)
    # Key on the canonical target so symlinks share one module cache entry,
    # while keeping `path` for `spec_from_file_location` because a symlink
    # target inside content-addressed storage can lack a `.py` suffix.
    canonical = os.path.realpath(path)
    name = _module_name(canonical)
    cached = sys.modules.get(name)
    if cached is not None:
      return cached
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
      raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    try:
      module_spec.loader.exec_module(module)
    except BaseException:
      sys.modules.pop(name, None)
      raise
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
    ValueError: `target` is not a string with a `:`.
    FileNotFoundError: The file does not exist.
    TypeError: The attribute is not callable.
  """
  if not isinstance(target, str):
    raise ValueError(f"expected module:name or file.py:name, got {target!r}")
  module_spec, sep, attr = target.strip().rpartition(":")
  if not sep or not module_spec or not attr:
    raise ValueError(f"expected module:name or file.py:name, got {target!r}")
  obj = getattr(_load_module(module_spec), attr)
  if not callable(obj):
    raise TypeError(f"{target!r} is not callable")
  return obj


def parse_shapes(text: str) -> list[tuple[tuple[int, ...], Any]]:
  """Parses `f32[256,512];bf16[8,128]` into (shape, dtype) pairs.

  Args:
    text: Shapes separated by `;`.

  Returns:
    The (shape, numpy dtype) pairs.

  Raises:
    ValueError: `text` is not a string, holds no shape, or a shape or dtype
      cannot be parsed.
  """
  if not isinstance(text, str):
    raise ValueError(
        f"shapes must be a string such as {_SHAPE_EXAMPLE}, got {text!r}"
    )
  out = []
  for part in text.split(";"):
    if not part.strip():
      continue
    match = _SHAPE_RE.match(part)
    if match is None or match.group(1) not in _DTYPES:
      raise ValueError(
          f"bad shape {part!r}; expected for example {_SHAPE_EXAMPLE}"
      )
    out.append((_parse_dims(part, match.group(2)), _DTYPES[match.group(1)]))
  if not out:
    raise ValueError(
        f"no shape in {text!r}; expected for example {_SHAPE_EXAMPLE}"
    )
  return out


def _parse_dims(part: str, text: str) -> tuple[int, ...]:
  """Parses the dimensions inside `[...]`. An empty list is a scalar."""
  if not text.strip():
    return ()
  tokens = [t.strip() for t in text.split(",")]
  if not all(tokens):
    raise ValueError(f"empty dimension in shape {part!r}")
  return tuple(int(t) for t in tokens)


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
      out.append(rng.standard_normal(shape).astype(dtype, copy=False))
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
    ValueError: Neither or both of `args` and `shapes` are given, or the
      `args` function does not return a tuple or list.
  """
  given_args = args.strip() if isinstance(args, str) else args
  given_shapes = shapes.strip() if isinstance(shapes, str) else shapes
  if bool(given_args) == bool(given_shapes):
    raise ValueError("give exactly one of --args and --shapes")
  if given_args:
    values = load_callable(given_args)()
    if not isinstance(values, (tuple, list)):
      raise ValueError(
          f"{given_args!r} must return a tuple or list of arguments, got"
          f" {type(values).__name__}"
      )
    return tuple(values)
  return random_args(parse_shapes(given_shapes), seed)
