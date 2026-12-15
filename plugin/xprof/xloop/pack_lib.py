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
"""Builds an `XLoopItem` from source files, for `xloop pack`.

For example, a PyTorch reference, a candidate that calls a Pallas kernel, and
one input-generation module:

  item = pack_lib.pack(
      kernel_type=xloop_item_pb2.KernelType.TORCH,
      reference_path="ref.py",
      custom_path="cand.py",
      optimized_path="",
      inputs={"t4096_h8192": "inputs.py"},
      aux_dirs={"custom": "kernels/"},
      env={},
      atol=None,
      rtol=None,
  )

Auxiliary modules come from two places:

* An auxiliary directory holds extra modules for one role. Every `.py` file in
  it becomes a module named by its path relative to the directory, so
  `kernels/pallas/rmsnorm.py` becomes `pallas.rmsnorm` and
  `kernels/pallas/__init__.py` becomes `pallas.__init__`. The `inputs`
  directory gives its modules to every input-generation config.
* Import following. Starting from each source, `pack` reads the `import`
  statements and packs every module that they name and that is a file below
  the search roots: the role's auxiliary directory first, then the directory
  of the source file. It follows the imports of those modules too, up to
  `MAX_IMPORT_DEPTH` levels. Standard library modules and modules that are not
  below a search root, such as installed packages, are not packed.

`pack` also reads the static mesh declaration of each input-generation module
(`get_mesh_axes()` and `get_mesh_axis_types()`) into the config's `mesh`, so
that the engine knows how many chips the config needs.

This module needs only the item schema: it reads source files as text and
never imports them, so it runs without JAX or torch.
"""

from __future__ import annotations

import ast
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import keyword
import logging
import math
import os
import pathlib
import re
import sys
import types
from typing import Any

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import env_lib

# The roles of an item, in the order of `input_utils.ROLES`.
_CODE_ROLES = ("reference", "custom", "optimized")
# Roles that an auxiliary directory may name: the code roles and the
# input-generation configs.
AUX_ROLES = (*_CODE_ROLES, "inputs")

# Directory names that never hold item modules.
_SKIPPED_DIRS = frozenset({"__pycache__", ".git", ".hg", ".svn"})

# The last part of the module name of a package's `__init__.py`. The worker
# writes module `pkg.__init__` to `pkg/__init__.py`.
_INIT = "__init__"

# How many levels of imports `pack` follows from a source. Each module is read
# once, so cyclic imports end the walk early. The large limit is a safeguard.
MAX_IMPORT_DEPTH = 1000

# Allowed environment variable names: what a POSIX shell accepts.
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Allowed compiler flags: `--name` or `--name=value`. The worker joins the
# flags with spaces, so a value must not hold whitespace.
_XLA_FLAG_RE = re.compile(r"--[A-Za-z_][A-Za-z0-9_]*(=\S*)?")

# Allowed `TorchOptions.min_torch_tpu_version` values, such as "0.3.0".
_VERSION_RE = re.compile(r"[0-9]+(\.[0-9]+)*([.+-]?[0-9A-Za-z]+)*")

# The `TorchOptions.compile_mode` and `TorchOptions.weight_transfer` enum
# values, by the name that the CLI and the torch evaluator use. Empty leaves the
# field unset, so the engine picks.
_TORCH_COMPILE_MODES = types.MappingProxyType({
    "": xloop_item_pb2.TorchOptions.COMPILE_MODE_UNSPECIFIED,
    "compiled": xloop_item_pb2.TorchOptions.COMPILE_MODE_COMPILED,
    "eager": xloop_item_pb2.TorchOptions.COMPILE_MODE_EAGER,
})
_TORCH_WEIGHT_TRANSFERS = types.MappingProxyType({
    "": xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_UNSPECIFIED,
    "strict_load": xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_STRICT_LOAD,
    "transform_state": (
        xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_TRANSFORM_STATE
    ),
    "same_seed": xloop_item_pb2.TorchOptions.WEIGHT_TRANSFER_SAME_SEED,
})

# The largest finite float32. The proto stores tolerances as float32, so a
# larger value becomes infinity.
_FLOAT32_MAX = 3.4028234663852886e38

# Names of the mesh hooks in input-generation code.
_MESH_AXES_HOOK = "get_mesh_axes"
_MESH_AXIS_TYPES_HOOK = "get_mesh_axis_types"
_INPUT_SHARDINGS_HOOK = "get_input_shardings"
_MESH_HOOKS = (_MESH_AXES_HOOK, _MESH_AXIS_TYPES_HOOK, _INPUT_SHARDINGS_HOOK)

# Marks a `from module import *`, which may bind any name.
_STAR_IMPORT = "*"


@dataclasses.dataclass(frozen=True)
class _AxisType:
  """A `jax.sharding.AxisType` written in `get_mesh_axis_types()`.

  Attributes:
    value: The matching `MeshAxis.Type`.
  """

  value: xloop_item_pb2.MeshAxis.Type


@dataclasses.dataclass(frozen=True)
class _Unreadable:
  """A module-level assignment whose value is not a literal expression.

  Attributes:
    reason: Why the value cannot be read.
  """

  reason: str


# The spellings of `jax.sharding.AxisType` that `get_mesh_axis_types()` may
# use.
_AXIS_TYPES = {
    "jax.sharding.AxisType.Auto": _AxisType(xloop_item_pb2.MeshAxis.TYPE_AUTO),
    "jax.sharding.AxisType.Explicit": _AxisType(
        xloop_item_pb2.MeshAxis.TYPE_EXPLICIT
    ),
    "AxisType.Auto": _AxisType(xloop_item_pb2.MeshAxis.TYPE_AUTO),
    "AxisType.Explicit": _AxisType(xloop_item_pb2.MeshAxis.TYPE_EXPLICIT),
}


def _read_source(path: str, what: str) -> str:
  """Returns the text of a source file.

  Args:
    path: The file.
    what: What the file is, for the error message.

  Raises:
    FileNotFoundError: If the file does not exist.
    ValueError: If the file is empty.
  """
  if not os.path.isfile(path):
    raise FileNotFoundError(f"{what}: no such file: {path}")
  text = pathlib.Path(path).read_text(encoding="utf-8")
  if not text.strip():
    raise ValueError(f"{what}: {path} is empty")
  return text


def _check_module_parts(parts: Sequence[str], path: pathlib.Path) -> None:
  """Checks that each part of a module name can be imported.

  Args:
    parts: The parts of the dotted module name.
    path: The file, for the error message.

  Raises:
    ValueError: If a part is not a Python identifier or is a keyword.
  """
  for part in parts:
    if not part.isidentifier() or keyword.iskeyword(part):
      raise ValueError(
          f"{path}: {part!r} is not a Python identifier, or is a keyword, so"
          " the file is not an importable module"
      )


def _module_name(root: pathlib.Path, path: pathlib.Path) -> str:
  """Returns the dotted module name of `path` below `root`.

  A package's `__init__.py` keeps its `__init__` part, so that the worker
  writes it back to `pkg/__init__.py`.

  Args:
    root: The auxiliary directory.
    path: A `.py` file below it.

  Raises:
    ValueError: If a part of the name is not a Python identifier or is a
      keyword, or if `path` is the `__init__.py` of `root` itself.
  """
  parts = path.relative_to(root).with_suffix("").parts
  if parts == (_INIT,):
    raise ValueError(f"{path}: an __init__.py at the top of {root} has no name")
  _check_module_parts(parts, path)
  return ".".join(parts)


def _check_inside(root: pathlib.Path, path: pathlib.Path) -> None:
  """Checks that `path` resolves to a location below `root`.

  Args:
    root: The directory, already resolved.
    path: A file or directory below `root`, which may be a symlink.

  Raises:
    ValueError: If the real path of `path` is not below `root`.
  """
  real = path.resolve()
  if real != root and root not in real.parents:
    raise ValueError(f"{path} is a symlink to {real}, outside {root}")


def read_aux_dir(directory: str) -> dict[str, str]:
  """Reads every module of an auxiliary directory.

  Args:
    directory: The directory.

  Returns:
    The source of each `.py` file, keyed by its dotted module name. An
    `__init__.py` is keyed as `<package>.__init__`.

  Raises:
    FileNotFoundError: If the directory does not exist.
    ValueError: If a file name is not a module name, two files give the same
      module name, or a file or directory is a symlink to a location outside
      the directory.
  """
  root = pathlib.Path(directory)
  if not root.is_dir():
    raise FileNotFoundError(f"no such directory: {directory}")
  real_root = root.resolve()
  modules: dict[str, str] = {}
  for dir_path, dir_names, file_names in os.walk(root):
    dir_names[:] = sorted(d for d in dir_names if d not in _SKIPPED_DIRS)
    for dir_name in dir_names:
      # `os.walk` does not descend into symlinked directories, but one that
      # leaves the directory is a mistake that should not pass silently.
      _check_inside(real_root, pathlib.Path(dir_path, dir_name))
    for file_name in sorted(file_names):
      if not file_name.endswith(".py"):
        continue
      path = pathlib.Path(dir_path, file_name)
      _check_inside(real_root, path)
      name = _module_name(root, path)
      if name in modules:
        raise ValueError(f"{directory}: two files give module {name!r}")
      modules[name] = path.read_text(encoding="utf-8")
  return modules


def _package_of(module_name: str) -> str:
  """Returns the package that relative imports in a module start from.

  Args:
    module_name: The module's dotted name. A package's `__init__` module ends in
      `.__init__`.

  Returns:
    The dotted package name, or "" for a top-level module.
  """
  if module_name.endswith(f".{_INIT}"):
    return module_name.removesuffix(f".{_INIT}")
  return module_name.rpartition(".")[0]


def _imported_names(source: str, module_name: str | None) -> set[str]:
  """Returns the absolute module names that the imports of a source name.

  A `from a import b` names both `a` and `a.b`, since `b` may be a submodule.
  Relative imports are made absolute from the module's package.

  Args:
    source: The module source.
    module_name: The module's dotted name, or None for a role or
      input-generation source. The engine loads those as top-level scripts, so
      their relative imports cannot run and are not followed.

  Returns:
    The names. Empty if the source does not parse.
  """
  try:
    tree = ast.parse(source)
  except SyntaxError as e:
    logging.warning(
        "Not following the imports of %s: %s", module_name or "a source", e
    )
    return set()
  package = _package_of(module_name) if module_name else ""
  names = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      names.update(alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
      if node.level:
        package_parts = package.split(".") if package else []
        if len(package_parts) < node.level:
          continue  # Beyond the top-level package: fails when it runs.
        base_parts = package_parts[: len(package_parts) - node.level + 1]
        if node.module:
          base_parts.append(node.module)
        base = ".".join(base_parts)
      else:
        base = node.module or ""
      if base:
        names.add(base)
      for alias in node.names:
        if alias.name != _STAR_IMPORT:
          names.add(f"{base}.{alias.name}" if base else alias.name)
  return names


def _root_of(top: str, roots: Sequence[pathlib.Path]) -> pathlib.Path | None:
  """Returns the search root that a top-level module is imported from.

  As in Python's path finder, a regular package or a module file in any root
  wins over a namespace package (a directory without `__init__.py`).

  Args:
    top: The top-level module name.
    roots: The search roots, in order.

  Returns:
    The root, or None if no root holds the module.
  """
  for root in roots:
    if (root / top / f"{_INIT}.py").is_file() or (root / f"{top}.py").is_file():
      return root
  for root in roots:
    if (root / top).is_dir():
      return root
  return None


def _resolve_module(
    name: str, roots: Sequence[pathlib.Path]
) -> tuple[pathlib.Path, list[tuple[str, pathlib.Path]]] | None:
  """Finds the files that importing a module runs, below the search roots.

  As on `sys.path`, the first root that holds the top-level module or package
  holds every module below it.

  Args:
    name: The dotted module name.
    roots: The search roots, in order.

  Returns:
    The root, and each module that importing `name` runs with its file: the
    `__init__` module of every package on the way that has one, then the
    module itself. A part of `name` that is not a module, such as a function
    in `from module import function`, ends the list. None if `name` is a
    standard library module or no root holds its top-level part.
  """
  parts = name.split(".")
  if parts[0] in sys.stdlib_module_names:
    return None
  root = _root_of(parts[0], roots)
  if root is None:
    return None
  modules = []
  directory = root
  for i, part in enumerate(parts):
    dotted = ".".join(parts[: i + 1])
    # As in Python's path finder: a package with an `__init__.py` wins over a
    # module file, which wins over a namespace package.
    init_file = directory / part / f"{_INIT}.py"
    module_file = directory / f"{part}.py"
    if init_file.is_file():
      modules.append((f"{dotted}.{_INIT}", init_file))
    elif module_file.is_file():
      modules.append((dotted, module_file))
      break  # Later parts are attributes of the module.
    elif not (directory / part).is_dir():
      break  # Not a module: an attribute of the package above.
    directory /= part
  return root, modules


def follow_imports(
    sources: Mapping[str | None, str],
    roots: Sequence[str],
    known: Mapping[str, str] | None = None,
    max_depth: int = MAX_IMPORT_DEPTH,
) -> dict[str, str]:
  """Finds the local modules that sources import, directly or not.

  Reads the sources as text and never executes them.

  Args:
    sources: The sources to start from, keyed by dotted module name, or by None
      for one role or input-generation source.
    roots: The directories to look modules up in, in order.
    known: Modules that are packed already, by name. They are not read again,
      and their own imports are followed.
    max_depth: How many levels of imports to follow. The modules that the
      sources import are level 1. Modules at level `max_depth` are packed, but
      their imports are not followed, and a warning names each such module.

  Returns:
    The source of each module found, keyed by dotted module name. Packages
    are keyed as `<package>.__init__`. Modules in `known` are left out.

  Raises:
    ValueError: If a module file is a symlink to a location outside its root.
  """
  resolved_roots = [pathlib.Path(r) for r in roots if r]
  real_roots = {root: root.resolve() for root in resolved_roots}
  found: dict[str, str] = {}
  seen = set(known or {})
  queue = collections.deque(
      (name, source, 0) for name, source in sources.items()
  )
  queue.extend((name, source, 1) for name, source in (known or {}).items())
  while queue:
    module_name, source, depth = queue.popleft()
    if depth >= max_depth:
      logging.warning(
          "Not following the imports of %s: at the import depth limit %d",
          module_name or "a source",
          max_depth,
      )
      continue
    for imported in sorted(_imported_names(source, module_name)):
      resolution = _resolve_module(imported, resolved_roots)
      if resolution is None:
        continue
      root, modules = resolution
      for name, path in modules:
        if name in seen:
          continue
        seen.add(name)
        _check_inside(real_roots[root], path)
        _check_module_parts(name.split("."), path)
        text = path.read_text(encoding="utf-8")
        found[name] = text
        queue.append((name, text, depth + 1))
  return found


def check_env(env: Mapping[str, str]) -> dict[str, str]:
  """Checks the environment variables that an item sets.

  Args:
    env: Variable names and values.

  Returns:
    A copy of `env`.

  Raises:
    ValueError: If a name is not a valid variable name, or names a variable
      that the engine owns.
  """
  checked = {}
  for name, value in env.items():
    if not _ENV_NAME_RE.fullmatch(name):
      raise ValueError(f"env: {name!r} is not a valid variable name")
    if env_lib.is_engine_owned(name):
      raise ValueError(
          f"env: {name} is set by the engine for each run, so an item cannot"
          " set it"
      )
    checked[name] = str(value)
  return checked


def check_xla_flags(xla_flags: Sequence[str]) -> list[str]:
  """Checks the compiler flags that an item sets.

  Args:
    xla_flags: Flags in `--name=value` form.

  Returns:
    A copy of `xla_flags`.

  Raises:
    ValueError: If a flag is not in `--name` or `--name=value` form, or holds
      whitespace.
  """
  for flag in xla_flags:
    if not _XLA_FLAG_RE.fullmatch(flag):
      raise ValueError(
          f"xla_flags: {flag!r} is not a flag of the form --name=value"
          " without whitespace"
      )
  return list(xla_flags)


def _check_tolerance(value: float | None, what: str) -> None:
  """Checks a tolerance.

  Args:
    value: The tolerance, or None for the default.
    what: What the tolerance is, for the error message.

  Raises:
    ValueError: If `value` is not a number, or is negative, NaN, infinite or
      too large for float32.
  """
  if value is None:
    return
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or not math.isfinite(value)
      or not 0 <= value <= _FLOAT32_MAX
  ):
    raise ValueError(
        f"{what} must be a finite, non-negative number, got {value!r}"
    )


def _item_name(
    reference_path: str, custom_path: str, optimized_path: str
) -> str:
  """Returns a name for the item, from the stems of its source files."""
  stems = [
      pathlib.Path(p).stem
      for p in (reference_path, custom_path, optimized_path)
      if p
  ]
  return "_vs_".join(stems)


def _bound_names(node: ast.AST) -> list[str]:
  """Returns the names that the node itself binds, not counting children."""
  if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
    return [node.id]
  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
    return [node.name]
  if isinstance(node, (ast.Import, ast.ImportFrom)):
    return [
        _STAR_IMPORT
        if alias.name == _STAR_IMPORT
        else alias.asname or alias.name.split(".")[0]
        for alias in node.names
    ]
  if isinstance(node, (ast.Global, ast.Nonlocal)):
    return list(node.names)
  if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
    return [node.name] if node.name else []
  if isinstance(node, ast.MatchMapping):
    return [node.rest] if node.rest else []
  return []


def _module_scope_bindings(statement: ast.stmt) -> list[str]:
  """Returns the module-level names that a module-level statement binds.

  Function, class and lambda bodies have their own scope, so only the name of
  a def or class counts.

  Args:
    statement: A statement of the module body.
  """
  names = []
  stack: list[ast.AST] = [statement]
  while stack:
    node = stack.pop()
    names.extend(_bound_names(node))
    if not isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
    ):
      stack.extend(ast.iter_child_nodes(node))
  return names


def _static_eval(
    node: ast.AST, constants: Mapping[str, Any], attributes: Mapping[str, Any]
) -> Any:
  """Evaluates a literal expression without executing it.

  Args:
    node: The expression.
    constants: The module-level literal bindings that names may refer to.
    attributes: The attribute expressions allowed, by their source, such as
      "AxisType.Auto", and what each evaluates to.

  Returns:
    The value.

  Raises:
    ValueError: If the expression is not such a literal, or is a dict literal
      with a repeated or unhashable key.
  """
  if isinstance(node, ast.Attribute):
    source = ast.unparse(node)
    if source not in attributes:
      raise ValueError(f"{source!r} is not a literal expression")
    return attributes[source]
  if isinstance(node, ast.Name):
    value = constants.get(node.id, _Unreadable(""))
    if isinstance(value, _Unreadable):
      reason = f" ({value.reason})" if value.reason else ""
      raise ValueError(
          f"{node.id!r} is not bound to a module-level literal{reason}, so it"
          " cannot be read without executing the code"
      )
    return value
  if isinstance(node, ast.Dict):
    entries = {}
    for key, value in zip(node.keys, node.values, strict=True):
      if key is None:
        raise ValueError("dict unpacking (`**`) cannot be read statically")
      key_value = _static_eval(key, constants, attributes)
      try:
        hash(key_value)
      except TypeError as e:
        raise ValueError(f"the dict key {key_value!r} is not hashable") from e
      if key_value in entries:
        raise ValueError(f"the dict repeats the key {key_value!r}")
      entries[key_value] = _static_eval(value, constants, attributes)
    return entries
  if isinstance(node, (ast.Tuple, ast.List)):
    elements = [
        _static_eval(element, constants, attributes) for element in node.elts
    ]
    return elements if isinstance(node, ast.List) else tuple(elements)
  try:
    return ast.literal_eval(node)
  except (ValueError, TypeError, SyntaxError) as e:
    raise ValueError(
        f"{ast.unparse(node)!r} is not a literal expression"
    ) from e


def _module_constants(tree: ast.Module) -> dict[str, Any]:
  """Returns the module-level `NAME = <literal>` bindings of the code.

  Statements are taken in order, so a literal may name earlier constants. An
  assignment of anything else binds the name to an `_Unreadable`. A later
  binding of a name by anything but an assignment (an import, a def, a loop
  target and so on) removes it, as does a `global` declaration of it anywhere.

  Args:
    tree: The module.
  """
  constants: dict[str, Any] = {}
  for statement in tree.body:
    for name in _module_scope_bindings(statement):
      if name == _STAR_IMPORT:
        constants.clear()
      constants.pop(name, None)
    if isinstance(statement, ast.Assign):
      targets, value = statement.targets, statement.value
    elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
      targets, value = [statement.target], statement.value
    else:
      continue
    try:
      literal = _static_eval(value, constants, _AXIS_TYPES)
    except (ValueError, RecursionError) as e:
      literal = _Unreadable(str(e))
    for target in targets:
      if isinstance(target, ast.Name):
        constants[target.id] = literal
  # A function may rebind a name that it declares global.
  for node in ast.walk(tree):
    if isinstance(node, ast.Global):
      for name in node.names:
        constants.pop(name, None)
  return constants


def _mesh_hooks(tree: ast.Module) -> dict[str, ast.FunctionDef]:
  """Returns the mesh hooks that the code defines, by name.

  Args:
    tree: The module.

  Raises:
    ValueError: If a hook name is bound other than by exactly one module-level
      def, so that it cannot be read statically.
  """
  bindings = collections.defaultdict(list)
  for node in ast.walk(tree):
    for name in _bound_names(node):
      if name in _MESH_HOOKS:
        bindings[name].append(node)
  hooks = {}
  for name in _MESH_HOOKS:
    nodes = bindings.get(name)
    if not nodes:
      continue
    if (
        len(nodes) != 1
        or not isinstance(nodes[0], ast.FunctionDef)
        or nodes[0] not in tree.body
    ):
      lines = ", ".join(str(getattr(node, "lineno", "?")) for node in nodes)
      raise ValueError(
          f"{name} must be bound exactly once, by a module-level def, so that"
          " it can be read without executing the code. It is bound on line(s)"
          f" {lines}."
      )
    hooks[name] = nodes[0]
  return hooks


def _declared_value(
    function: ast.FunctionDef,
    constants: Mapping[str, Any],
    attributes: Mapping[str, Any],
) -> Any:
  """Statically evaluates what a module-level hook returns.

  Args:
    function: The hook, such as `get_mesh_axes`.
    constants: The module-level literal bindings of the code.
    attributes: The attribute expressions that the literal may use.

  Returns:
    The returned value.

  Raises:
    ValueError: If the function is decorated or takes parameters, or its body
      is anything but an optional docstring and `return <literal>`.
  """
  if function.decorator_list:
    raise ValueError(
        f"{function.name}() must not be decorated, so that the value read is"
        " what the engine calls"
    )
  args = function.args
  if (
      args.posonlyargs
      or args.args
      or args.vararg
      or args.kwonlyargs
      or args.kwarg
  ):
    raise ValueError(
        f"{function.name}() must take no parameters, since the engine calls"
        " it with none"
    )
  body = function.body
  if (
      body
      and isinstance(body[0], ast.Expr)
      and isinstance(body[0].value, ast.Constant)
      and isinstance(body[0].value.value, str)
  ):
    body = body[1:]  # The docstring.
  if (
      len(body) != 1
      or not isinstance(body[0], ast.Return)
      or body[0].value is None
  ):
    raise ValueError(
        f"{function.name}() must consist of `return <literal>`, so that it"
        " can be read without executing the code"
    )
  try:
    return _static_eval(body[0].value, constants, attributes)
  except ValueError as e:
    raise ValueError(f"{function.name}() cannot be read: {e}") from e


def _check_mesh_axes(mesh_axes: Any) -> None:
  """Checks what `get_mesh_axes()` returns."""
  if not isinstance(mesh_axes, dict) or not mesh_axes:
    raise ValueError(
        f"{_MESH_AXES_HOOK}() must return a non-empty dict of mesh axis name"
        f" to axis size, got {mesh_axes!r}"
    )
  for axis_name, axis_size in mesh_axes.items():
    if not isinstance(axis_name, str) or not axis_name:
      raise ValueError(
          f"{_MESH_AXES_HOOK}() names an axis {axis_name!r}. Axis names must"
          " be non-empty strings."
      )
    if (
        not isinstance(axis_size, int)
        or isinstance(axis_size, bool)
        or axis_size < 1
    ):
      raise ValueError(
          f"{_MESH_AXES_HOOK}() gives axis {axis_name!r} the size"
          f" {axis_size!r}. Sizes must be positive integers."
      )


def _check_axis_types(axis_types: Any, mesh_axes: Mapping[str, int]) -> None:
  """Checks what `get_mesh_axis_types()` returns against the mesh axes."""
  if not isinstance(axis_types, (tuple, list)) or not all(
      isinstance(axis_type, _AxisType) for axis_type in axis_types
  ):
    raise ValueError(
        f"{_MESH_AXIS_TYPES_HOOK}() must return a tuple or list of"
        " jax.sharding.AxisType.Auto or .Explicit entries"
    )
  if len(axis_types) != len(mesh_axes):
    raise ValueError(
        f"{_MESH_AXIS_TYPES_HOOK}() gives {len(axis_types)} axis types, but"
        f" {_MESH_AXES_HOOK}() declares {len(mesh_axes)} axes"
        f" {list(mesh_axes)}. There must be one type per axis."
    )


def read_mesh(code: str) -> xloop_item_pb2.MeshSpec:
  """Reads the mesh hooks of input-generation code without executing it.

  `get_mesh_axes()` and `get_mesh_axis_types()` must each consist of
  `return <literal>`, where the literal may name module-level literal
  constants. Axis types are written `jax.sharding.AxisType.Auto` or
  `AxisType.Auto` (or `.Explicit`). `get_mesh_axes()` is required when
  `get_mesh_axis_types()` or `get_input_shardings()` is defined.

  Args:
    code: The input-generation code of one config.

  Returns:
    The mesh, with one axis per `get_mesh_axes()` entry in order, and a type
    for each (Explicit when `get_mesh_axis_types()` is not defined, as in
    `jax.make_mesh`). Empty when the code defines no mesh hook.

  Raises:
    ValueError: If the code does not parse, a hook cannot be read without
      executing the code, or the declaration is malformed.
  """
  try:
    tree = ast.parse(code)
  except SyntaxError as e:
    raise ValueError(f"the code does not parse: {e}") from e
  hooks = _mesh_hooks(tree)
  mesh = xloop_item_pb2.MeshSpec()
  if not hooks:
    return mesh
  if _MESH_AXES_HOOK not in hooks:
    raise ValueError(
        f"the code defines {', '.join(f'{name}()' for name in hooks)} but not"
        f" {_MESH_AXES_HOOK}(), which declares the mesh they refer to"
    )
  constants = _module_constants(tree)
  mesh_axes = _declared_value(hooks[_MESH_AXES_HOOK], constants, {})
  _check_mesh_axes(mesh_axes)
  if _MESH_AXIS_TYPES_HOOK in hooks:
    axis_types = _declared_value(
        hooks[_MESH_AXIS_TYPES_HOOK], constants, _AXIS_TYPES
    )
    _check_axis_types(axis_types, mesh_axes)
  else:
    axis_types = (_AxisType(xloop_item_pb2.MeshAxis.TYPE_EXPLICIT),) * len(
        mesh_axes
    )
  for (axis_name, axis_size), axis_type in zip(
      mesh_axes.items(), axis_types, strict=True
  ):
    mesh.axes.add(name=axis_name, size=axis_size, type=axis_type.value)
  return mesh


def _check_names(names: Sequence[str], what: str) -> None:
  """Checks that names are distinct Python identifiers.

  Args:
    names: The names.
    what: What the names are, for the error message.

  Raises:
    ValueError: If a name is not an identifier, or repeats.
  """
  for name in names:
    if not name.isidentifier() or keyword.iskeyword(name):
      raise ValueError(f"{what}: {name!r} is not a Python identifier")
  if len(set(names)) != len(names):
    raise ValueError(f"{what}: names repeat in {list(names)}")


def _input_options(
    donate_argnames: Sequence[str], input_layout: xloop_item_pb2.InputLayout
) -> xloop_item_pb2.InputOptions:
  """Returns the checked input options of an item.

  Args:
    donate_argnames: Arguments whose buffers may be donated.
    input_layout: How the engine lays out the inputs.

  Raises:
    ValueError: If a name is not an identifier or repeats, or the layout is
      not an `InputLayout` value.
  """
  _check_names(donate_argnames, "donate_argnames")
  if input_layout not in xloop_item_pb2.InputLayout.values():
    raise ValueError(f"input_layout {input_layout!r} is not an InputLayout")
  options = xloop_item_pb2.InputOptions(donate_argnames=donate_argnames)
  if input_layout != xloop_item_pb2.INPUT_LAYOUT_UNSPECIFIED:
    options.layout = input_layout
  return options


def _torch_options(
    compile_mode: str,
    fullgraph: bool | None,
    min_torch_tpu_version: str,
    weight_transfer: str,
) -> xloop_item_pb2.TorchOptions:
  """Returns the checked torch options of an item.

  Only the options that are given are set, so an item without torch options
  has an empty message.

  Args:
    compile_mode: A key of `_TORCH_COMPILE_MODES`.
    fullgraph: Whether each role must compile to one graph, or None for the
      engine default (true).
    min_torch_tpu_version: The oldest torch_tpu version, or "" for any.
    weight_transfer: A key of `_TORCH_WEIGHT_TRANSFERS`.

  Raises:
    ValueError: If a mode or the version is not valid.
  """
  if compile_mode not in _TORCH_COMPILE_MODES:
    raise ValueError(
        f"torch compile_mode {compile_mode!r} is not one of"
        f" {tuple(_TORCH_COMPILE_MODES)}"
    )
  if weight_transfer not in _TORCH_WEIGHT_TRANSFERS:
    raise ValueError(
        f"torch weight_transfer {weight_transfer!r} is not one of"
        f" {tuple(_TORCH_WEIGHT_TRANSFERS)}"
    )
  if min_torch_tpu_version and not _VERSION_RE.fullmatch(min_torch_tpu_version):
    raise ValueError(
        f"min_torch_tpu_version {min_torch_tpu_version!r} is not a version,"
        " such as 0.3.0"
    )
  options = xloop_item_pb2.TorchOptions()
  if min_torch_tpu_version:
    options.min_torch_tpu_version = min_torch_tpu_version
  if compile_mode:
    options.compile_mode = _TORCH_COMPILE_MODES[compile_mode]
  if weight_transfer:
    options.weight_transfer = _TORCH_WEIGHT_TRANSFERS[weight_transfer]
  if fullgraph is not None:
    options.fullgraph = fullgraph
  return options


def _modules_for_source(
    path: str,
    source: str,
    aux_dir: str | None,
    follow: bool,
) -> dict[str, str]:
  """Returns the auxiliary modules of one source.

  Args:
    path: The source file.
    source: Its text.
    aux_dir: The auxiliary directory of its role, or None for none.
    follow: Whether to follow imports.

  Returns:
    The modules of `aux_dir`, then the modules that import following finds
    below `aux_dir` and the directory of `path`.
  """
  modules = read_aux_dir(aux_dir) if aux_dir else {}
  if follow:
    roots = [aux_dir or "", os.path.dirname(os.path.abspath(path))]
    modules.update(follow_imports({None: source}, roots, known=modules))
  return modules


def pack(
    kernel_type: xloop_item_pb2.KernelType,
    reference_path: str,
    custom_path: str,
    optimized_path: str,
    inputs: Mapping[str, str],
    aux_dirs: Mapping[str, str],
    env: Mapping[str, str],
    atol: float | None,
    rtol: float | None,
    *,
    config_atol: Mapping[str, float] | None = None,
    config_rtol: Mapping[str, float] | None = None,
    xla_flags: Sequence[str] = (),
    donate_argnames: Sequence[str] = (),
    input_layout: xloop_item_pb2.InputLayout = (
        xloop_item_pb2.INPUT_LAYOUT_UNSPECIFIED
    ),
    torch_compile_mode: str = "",
    torch_fullgraph: bool | None = None,
    min_torch_tpu_version: str = "",
    weight_transfer: str = "",
    follow: bool = True,
) -> xloop_item_pb2.XLoopItem:
  """Builds an item from source files.

  Args:
    kernel_type: `KernelType.JAX` or `KernelType.TORCH`.
    reference_path: The reference module.
    custom_path: The module under test.
    optimized_path: A known-good module, or "" for none.
    inputs: The input-generation module of each config, by config name.
    aux_dirs: An auxiliary directory per role, where role is one of `AUX_ROLES`.
    env: Environment variables to set before the framework loads.
    atol: Absolute tolerance for every config, or None for the default.
    rtol: Relative tolerance for every config, or None for the default.
    config_atol: Absolute tolerances of single configs, by config name. They
      replace `atol` for those configs.
    config_rtol: Relative tolerances of single configs, by config name. They
      replace `rtol` for those configs.
    xla_flags: Compiler flags in `--name=value` form.
    donate_argnames: Arguments whose buffers may be donated.
    input_layout: How the engine lays out the inputs.
    torch_compile_mode: `TorchOptions.compile_mode`, "" for the default. Only
      for `KernelType.TORCH`, as are the other torch options.
    torch_fullgraph: `TorchOptions.fullgraph`, None to leave it unset (the
      engine then compiles each role as one graph).
    min_torch_tpu_version: `TorchOptions.min_torch_tpu_version`, "" for any.
    weight_transfer: `TorchOptions.weight_transfer`, "" for the default.
    follow: Whether to pack the local modules that the sources import.

  Returns:
    The item. Its name comes from the names of its source files.

  Raises:
    ValueError: If the kernel type, a role, a config name, a tolerance, an
      environment variable, a flag, an option or a mesh declaration is not
      valid, if there is no reference, no candidate or no config, or if a
      module file is a symlink out of its directory.
    FileNotFoundError: If a file or directory does not exist.
  """
  if kernel_type not in (
      xloop_item_pb2.KernelType.JAX,
      xloop_item_pb2.KernelType.TORCH,
  ):
    raise ValueError(f"kernel_type must be JAX or TORCH, got {kernel_type!r}")
  if not reference_path:
    raise ValueError("an item needs a reference module")
  if not custom_path and not optimized_path:
    raise ValueError("an item needs a custom or an optimized module")
  if not inputs:
    raise ValueError("an item needs at least one input-generation config")
  for role in aux_dirs:
    if role not in AUX_ROLES:
      raise ValueError(
          f"aux_dirs: unknown role {role!r}, expected one of {AUX_ROLES}"
      )
  _check_tolerance(atol, "atol")
  _check_tolerance(rtol, "rtol")
  per_config = {"atol": config_atol or {}, "rtol": config_rtol or {}}
  for field, tolerances in per_config.items():
    for config_name, value in tolerances.items():
      if config_name not in inputs:
        raise ValueError(f"config_{field}: no config named {config_name!r}")
      _check_tolerance(value, f"{field} of config {config_name!r}")
  torch_options = _torch_options(
      torch_compile_mode,
      torch_fullgraph,
      min_torch_tpu_version,
      weight_transfer,
  )
  if (
      torch_options.ByteSize()
      and kernel_type != xloop_item_pb2.KernelType.TORCH
  ):
    raise ValueError("torch options apply only to TORCH items")
  input_options = _input_options(donate_argnames, input_layout)
  checked_env = check_env(env)
  checked_flags = check_xla_flags(xla_flags)

  item = xloop_item_pb2.XLoopItem(
      name=_item_name(reference_path, custom_path, optimized_path),
      kernel_type=kernel_type,
  )
  paths = {
      "reference": reference_path,
      "custom": custom_path,
      "optimized": optimized_path,
  }
  for role in _CODE_ROLES:
    source = ""
    if paths[role]:
      source = _read_source(paths[role], f"{role} code")
      setattr(item, f"{role}_code", source)
      modules = _modules_for_source(
          paths[role], source, aux_dirs.get(role), follow
      )
    elif role in aux_dirs:
      modules = read_aux_dir(aux_dirs[role])
    else:
      continue
    getattr(item, f"{role}_auxiliary_modules").modules.update(modules)

  for config_name, path in sorted(inputs.items()):
    if not config_name or not config_name.strip():
      raise ValueError("inputs: a config name is empty")
    config = item.input_generation_configs[config_name]
    config.name = config_name
    code = _read_source(path, f"inputs for {config_name}")
    config.input_generation_code = code
    config.auxiliary_modules.modules.update(
        _modules_for_source(path, code, aux_dirs.get("inputs"), follow)
    )
    config_tolerances = {
        "atol": per_config["atol"].get(config_name, atol),
        "rtol": per_config["rtol"].get(config_name, rtol),
    }
    for field, value in config_tolerances.items():
      if value is not None:
        setattr(config, field, value)
    try:
      mesh = read_mesh(code)
    except ValueError as e:
      raise ValueError(
          f"inputs for {config_name}: malformed mesh declaration: {e}"
      ) from e
    if mesh.axes:
      config.mesh.CopyFrom(mesh)

  if checked_env or checked_flags:
    environment = item.execution_environments.add()
    environment.env.update(checked_env)
    environment.xla_flags.extend(checked_flags)
  if input_options.ByteSize():
    item.input_options.CopyFrom(input_options)
  if torch_options.ByteSize():
    item.torch_options.CopyFrom(torch_options)
  return item
