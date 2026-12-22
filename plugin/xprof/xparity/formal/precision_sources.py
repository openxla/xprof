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
"""Finds where the values of a traced JAX program come from.

The precision rules of `precision_lint` need to know which data a dot operand
holds: the dtypes on the way, the narrowing casts, and whether the program
made it by arithmetic. This module follows each value back through the jaxprs
of one traced program and gives it a `Source`.

- `levels_of` lists the top jaxpr and every nested jaxpr in one pre-order
  walk: `pallas_call` and `mpmd_map` bodies, `cond` branches, `scan` and
  `while` bodies, calls and `run_scoped` bodies.
- `Sources` follows a value into and out of nested jaxprs, through refs and
  their stores, copies and kernel aliases, and through loop carries. The
  values of a loop or a ref can depend on themselves. Each strongly connected
  group of values is solved once by a fixed-point loop (Tarjan's method).
- A value that the walk cannot follow gets an unknown source. The caller
  chooses how to fill it in: as data of its own dtype, or as float32 data that
  the program narrowed to bfloat16.

The caps in this module are the precision classes of `precision_lint`, from
lowest to highest. A value with at most 8 significant bits is exact in one
bfloat16 pass. The class facts come from the JAX and Pallas sources that the
docstrings name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import functools
import re
import types
from typing import Any

import numpy as np

from xprof.xparity.formal import jaxpr_util

# Floats narrower than 16 bits. A dot on them is never more precise than one
# bfloat16 pass. The underscore keeps `float64` out.
SUB_16BIT_FLOAT_PREFIXES = ("float8_", "float6_", "float4_")
# Dot primitives evaluated by precision rules.
DOT_PRIMITIVES = frozenset({"dot_general", "ragged_dot_general"})
# Primitives that run on the MXU and take a `precision` param, so they get a
# precision class. A convolution rounds its operands like a dot.
CONTRACTION_PRIMITIVES = DOT_PRIMITIVES | frozenset({"conv_general_dilated"})
# Effective precision classes of a float dot operand on a TPU, from lowest to
# highest.
BF16_1PASS = 0
BF16_3PASS = 1
F32 = 2
# The cap of data wider than float32. No precision entry gives this class.
F64_CAP = 3
_MAX_DEPTH = 12
# Ref reads and writes. `ref[...]` traces to `get` and `swap`
# (jax/_src/state/primitives.py:164,263). `pltpu.load` and `pltpu.store` trace
# to `masked_load` and `masked_swap` (jax/_src/pallas/primitives.py:142,292),
# and Mosaic lowers both (jax/_src/pallas/mosaic/lowering.py:2809,3006). The
# ref is always the first operand. Use `ref_write_value` for the stored value.
_MASKED_SWAP = "masked_swap"
REF_READS = frozenset({"get", "masked_load"})
REF_WRITES = frozenset({"swap", _MASKED_SWAP})
REF_ADDS = frozenset({"addupdate"})


def ref_write_value(eqn: Any) -> Any | None:
  """Returns the value that a `REF_WRITES` equation stores, or None.

  `swap` takes `(ref, value, *indexers)`. `masked_swap` takes the leaves of
  `(ref, transforms, value, mask)` in the order of its `args_tree` param
  (jax/_src/pallas/primitives.py:451).

  Args:
    eqn: A `REF_WRITES` equation.

  Returns:
    The stored value, or None when the operands cannot be read.
  """
  if eqn.primitive.name != _MASKED_SWAP:
    return eqn.invars[1] if len(eqn.invars) > 1 else None
  try:
    _, _, value, _ = eqn.params["args_tree"].unflatten(eqn.invars)
  except (KeyError, AttributeError, TypeError, ValueError):
    return None
  return value


def raw_dtype_name(dtype: Any) -> str:
  """Returns the numpy dtype name, a string fallback, or "" for None."""
  if dtype is None:
    return ""
  try:
    return np.dtype(dtype).name
  except TypeError:
    return str(dtype)


def dtype_name(atom: Any) -> str:
  """Returns the dtype name of a jaxpr variable, or "" if it has none.

  JAX extended dtypes (for example PRNG keys and semaphores) are not numpy
  dtypes, so they give their `str` form.

  Args:
    atom: A jaxpr variable.

  Returns:
    The numpy dtype name, the `str` form of an extended dtype, or "".
  """
  return raw_dtype_name(getattr(atom.aval, "dtype", None))


def _fits_in_bf16(name: str) -> bool:
  """True if `name` fits losslessly inside a single bfloat16 pass."""
  return name == "bfloat16" or name.startswith(SUB_16BIT_FLOAT_PREFIXES)


class Producers:
  """Maps each variable of one jaxpr to the equation that defines it."""

  def __init__(self, jaxpr: Any):
    """Initializes the map from the equations of `jaxpr`."""
    self._by_var: dict[Any, Any] = {}
    for eqn in jaxpr.eqns:
      for var in eqn.outvars:
        self._by_var[var] = eqn

  def get(self, atom: Any) -> Any | None:
    try:
      return self._by_var.get(atom)
    except TypeError:
      # Literals are not hashable, and no equation defines them.
      return None


# Ops whose result holds only values of their first operand. A cast is in the
# list because the dtype cap of its result covers the bits that it drops.
LOSSLESS = frozenset({
    "convert_element_type",
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "copy",
    "copy_p",
    "slice",
    "dynamic_slice",
    "rev",
    "gather",
    "neg",
    "abs",
    "reduce_max",
    "reduce_min",
})
# Ops whose result holds only values of some of their operands, with the slice
# of `eqn.invars` that holds those operands.
SELECTING = types.MappingProxyType({
    "select_n": slice(1, None),
    "concatenate": slice(None),
    "pad": slice(0, 2),
    "dynamic_update_slice": slice(0, 2),
    "max": slice(None),
    "min": slice(None),
    "clamp": slice(None),
})


def _data_operands(eqn: Any) -> Sequence[Any]:
  """Returns the operands of `eqn` whose values its result can hold.

  A `LOSSLESS` op holds values of its first operand only. The other operands
  of `dynamic_slice` and `gather` are indices. A `SELECTING` op holds values
  of its `SELECTING` operands only, so the `select_n` predicate and the
  `dynamic_update_slice` indices are left out. Any other op returns all of
  its operands.

  Args:
    eqn: An equation.
  """
  prim = eqn.primitive.name
  if prim in LOSSLESS:
    return eqn.invars[:1]
  if prim in SELECTING:
    return eqn.invars[SELECTING[prim]]
  return eqn.invars


# Primitives whose bodies Mosaic lowers on a TPU. `pl.kernel` and
# `pl.core_map` trace to `mpmd_map` (jax/_src/pallas/helpers.py and
# jax/_src/pallas/core.py), and `_mpmd_map_tpu_lowering` in
# jax/_src/pallas/mpmd.py lowers it with Mosaic.
_KERNEL_PRIMITIVES = frozenset({"pallas_call", "mpmd_map"})
_DMA_START = "dma_start"
# Primitives whose sub-jaxprs hold concrete constants in their constvars.
_CONST_PRIMITIVES = jaxpr_util.CALL_PRIMITIVES | frozenset(
    {"cond", "scan", "while"}
)
_MAX_SOURCE_DEPTH = 64


@dataclasses.dataclass(frozen=True)
class Level:
  """One jaxpr of a traced function, with its producer map.

  Attributes:
    prefix: The path prefix of its equations, for example
      `pallas_call[matmul]/jaxpr/`.
    jaxpr: The jaxpr.
    producers: The map from its variables to their equations.
    pallas_call: The name of the enclosing `pallas_call`, or None at the top.
    parent: The index of the jaxpr that holds this one in the level list, or
      None at the top.
    parent_eqn: The equation of `parent` that holds this jaxpr, or None.
    key: The parameter of `parent_eqn` that holds this jaxpr.
    mosaic: Whether Mosaic lowers this jaxpr, because it is in the body of a
      `pallas_call` or an `mpmd_map`.
  """

  prefix: str
  jaxpr: Any
  producers: Producers
  pallas_call: str | None
  parent: int | None = None
  parent_eqn: Any = None
  key: str = ""
  mosaic: bool = False


def levels_of(closed_jaxpr: Any) -> list[Level]:
  """Returns the top jaxpr and every nested one of a traced function.

  One pre-order walk builds the levels. The path prefixes use the format of
  `jaxpr_util.walk`.

  Args:
    closed_jaxpr: The traced function.

  Returns:
    One `Level` per jaxpr, the top jaxpr first, in walk order.

  Raises:
    TypeError: If `closed_jaxpr` is not a jaxpr.
  """
  top = jaxpr_util.as_jaxpr(closed_jaxpr)
  if top is None:
    raise TypeError(f"not a jaxpr: {type(closed_jaxpr).__name__}")
  levels: list[Level] = []
  _add_level(levels, top, prefix="", pallas_call=None)
  return levels


def _add_level(
    levels: list[Level],
    jaxpr: Any,
    *,
    prefix: str,
    pallas_call: str | None,
    parent: int | None = None,
    parent_eqn: Any = None,
    key: str = "",
) -> None:
  """Adds `jaxpr` and then each jaxpr nested in it to `levels`.

  Args:
    levels: The levels so far.
    jaxpr: The jaxpr to add.
    prefix: The path prefix of its equations.
    pallas_call: The name of the enclosing `pallas_call`, or None.
    parent: The index of the level that holds `jaxpr`, or None at the top.
    parent_eqn: The equation of `parent` that holds `jaxpr`, or None.
    key: The parameter of `parent_eqn` that holds `jaxpr`.
  """
  mosaic = pallas_call is not None or (
      parent is not None
      and (
          parent_eqn.primitive.name in _KERNEL_PRIMITIVES
          or levels[parent].mosaic
      )
  )
  index = len(levels)
  levels.append(
      Level(
          prefix=prefix,
          jaxpr=jaxpr,
          producers=Producers(jaxpr),
          pallas_call=pallas_call,
          parent=parent,
          parent_eqn=parent_eqn,
          key=key,
          mosaic=mosaic,
      )
  )
  for i, eqn in enumerate(jaxpr.eqns):
    path, inner_call = jaxpr_util.child_context(prefix, eqn, i, pallas_call)
    for sub_key, sub in jaxpr_util.sub_jaxprs(eqn):
      _add_level(
          levels,
          sub,
          prefix=f"{path}/{sub_key}/",
          pallas_call=inner_call,
          parent=index,
          parent_eqn=eqn,
          key=sub_key,
      )


def site(level: Level, index: int, eqn: Any) -> jaxpr_util.Site:
  """Returns the site of equation `index` of `level`.

  The path uses the same format as `jaxpr_util.walk`.

  Args:
    level: The jaxpr that holds the equation.
    index: The position of the equation in `level.jaxpr.eqns`.
    eqn: The equation.

  Returns:
    The site, with the path and the name of the enclosing kernel.
  """
  return jaxpr_util.Site(
      eqn=eqn,
      path=f"{level.prefix}{eqn.primitive.name}#{index}",
      pallas_call=level.pallas_call,
  )


def sites_from_levels(levels: Sequence[Level]) -> list[jaxpr_util.Site]:
  """Builds equation sites from `levels` and does not walk sub-jaxprs again."""
  out: list[jaxpr_util.Site] = []
  for level in levels:
    for i, eqn in enumerate(level.jaxpr.eqns):
      out.append(site(level, i, eqn))
  return out


def _integer_bits(name: str) -> int | None:
  """Returns the bit width of an integer dtype name, or None for other names."""
  match = re.fullmatch(r"u?int(\d+)", name)
  return int(match.group(1)) if match else None


def _dtype_cap(name: str) -> int:
  """Returns the highest class that a value of `name` can need.

  A value with at most 8 significant bits (bfloat16, a sub-16-bit float, a
  bool, or an integer of 8 bits or less) is exact in one bfloat16 pass. A
  value with at most 16 significant bits (float16, or a 16-bit integer) caps at
  `BF16_3PASS`. A float32 value caps at `F32`. Wider data caps at `F64_CAP`.

  Args:
    name: A dtype name.

  Returns:
    `BF16_1PASS`, `BF16_3PASS`, `F32` or `F64_CAP`.
  """
  if name == "bool" or _fits_in_bf16(name):
    return BF16_1PASS
  bits = _integer_bits(name)
  if bits is not None:
    if bits <= 8:
      return BF16_1PASS
    return BF16_3PASS if bits <= 16 else F64_CAP
  if name == "float16":
    return BF16_3PASS
  if name == "float64":
    return F64_CAP
  return F32


def _reduce_precision_cap(params: Any) -> int:
  """Returns the cap of the result of `lax.reduce_precision`.

  A result with at most 8 significant bits and at most the bfloat16 exponent
  range is exact in one bfloat16 pass. A result with at most 16 significant
  bits in that range caps at `BF16_3PASS`.

  Args:
    params: The params of the equation.

  Returns:
    `BF16_1PASS` or `BF16_3PASS` for a narrow result. `F64_CAP` when the
    result is not narrow or the params cannot be read.
  """
  try:
    exponent_bits = int(params["exponent_bits"])
    mantissa_bits = int(params["mantissa_bits"])
  except (KeyError, TypeError, ValueError):
    return F64_CAP
  if exponent_bits > 8:
    return F64_CAP
  if mantissa_bits + 1 <= 8:
    return BF16_1PASS
  return BF16_3PASS if mantissa_bits + 1 <= 16 else F64_CAP


def _is_data_ref(atom: Any) -> bool:
  """True if `atom` is a ref that holds numbers, not a semaphore."""
  aval = getattr(atom, "aval", None)
  inner = getattr(aval, "inner_aval", None)
  if inner is None:
    return False
  name = raw_dtype_name(getattr(inner, "dtype", None))
  return name == "bool" or name.startswith(("float", "bfloat", "int", "uint"))


def _ref_dtype_name(atom: Any) -> str:
  """Returns the dtype name of the values that a ref holds."""
  aval = getattr(atom, "aval", None)
  inner = getattr(aval, "inner_aval", aval)
  return raw_dtype_name(getattr(inner, "dtype", None))


def _literal_cap(atom: Any) -> int | None:
  """Returns the cap of a literal from its value, or None for a variable.

  A float32 value whose low 16 bits are zero is exact in one bfloat16 pass. A
  value whose low 8 bits are zero has at most 16 significant bits. This holds
  for 0.0, the infinities and small integers (arithmetic).

  Args:
    atom: A jaxpr atom.

  Returns:
    The cap, which is at most the cap of the literal dtype, or None when
    `atom` is not a literal.
  """
  if type(atom).__name__ != "Literal":
    return None
  cap = _dtype_cap(dtype_name(atom))
  try:
    value = np.asarray(atom.val)
    if value.size != 1:
      return cap
    scalar = value.reshape(())
    as_float = float(scalar)
  except (TypeError, ValueError, OverflowError):
    return cap
  if np.isnan(as_float) or np.isinf(as_float):
    return BF16_1PASS
  with np.errstate(over="ignore", invalid="ignore"):
    single = np.float32(as_float)
  if float(single) != as_float:
    # The value needs more than float32, for example a finite float64 value
    # above the float32 range.
    return cap
  if value.dtype.kind in ("i", "u") and int(single) != int(scalar):
    # `float` rounds an integer above 2**53, so compare the integers.
    return cap
  bits = int(single.view(np.uint32))
  if bits & 0xFFFF == 0:
    return min(cap, BF16_1PASS)
  if bits & 0xFF == 0:
    return min(cap, BF16_3PASS)
  return cap


def _is_ref_atom(atom: Any) -> bool:
  """True if `atom` is a ref, not an array value."""
  return getattr(getattr(atom, "aval", None), "inner_aval", None) is not None


@dataclasses.dataclass(frozen=True)
class Source:
  """Where the values of a float dot operand come from.

  Attributes:
    cap: The highest dtype cap that the values may need. Along one path of
      value-keeping ops it is the lowest cap on the path. Over the places that a
      value may come from (loop carries, cond results, selects, refs with
      several stores) it is the highest cap.
    low: The lowest cap that the values may have. It is below `cap` only when
      one of the places narrows wider data inside the program.
    origin: The highest dtype cap where the paths start. It is above `low` when
      the program narrows wider data on the way.
    upstream: Whether arithmetic made the values from data that the program
      narrowed.
    upstream_low: The lowest cap of the narrowed data that arithmetic used to
      make the values, or None when `upstream` is False.
    upstream_shallow: The highest cap of narrowed data over the alternative
      paths that make the values, or None when some path has no narrowed data.
  """

  cap: int
  low: int
  origin: int
  upstream: bool = False
  upstream_low: int | None = None
  upstream_shallow: int | None = None

  @property
  def narrowed(self) -> bool:
    """Whether the program narrows wider data on the way to the values."""
    return self.low < self.origin


def _fresh(cap: int, upstream: bool = False) -> Source:
  """Returns the source of new values of dtype cap `cap`."""
  return Source(cap=cap, low=cap, origin=cap, upstream=upstream)


def _merge(sources: Iterable[Source | None]) -> Source | None:
  """Merges the sources of a value that can come from several places.

  The value may hold data from any of the places, so the cap is the highest
  cap. The low bound is the lowest low bound only when one of the places
  narrows data inside the program. None is a path that only leads back to the
  value itself, so it adds no data.

  Args:
    sources: The sources of each path.

  Returns:
    The merged source, or None when every path is None.
  """
  known = [s for s in sources if s is not None]
  if not known:
    return None
  cap = max(s.cap for s in known)
  if any(s.narrowed for s in known):
    low = min(s.low for s in known)
  else:
    low = cap
  return Source(
      cap=cap,
      low=low,
      origin=max(s.origin for s in known),
      upstream=any(s.upstream for s in known),
      upstream_low=_lowest(s.upstream_low for s in known),
      upstream_shallow=_shallowest(s.upstream_shallow for s in known),
  )


def _shallowest(caps: Iterable[int | None]) -> int | None:
  """Returns the highest cap in `caps`, or None if any cap is None."""
  known: list[int] = []
  for c in caps:
    if c is None:
      return None
    known.append(c)
  return max(known, default=None)


def _lowest(caps: Iterable[int | None]) -> int | None:
  """Returns the lowest cap in `caps` that is not None, or None."""
  return min((c for c in caps if c is not None), default=None)


def _derived(cap: int, inputs: Iterable[Source | None]) -> Source:
  """Returns the source of new values that arithmetic makes from `inputs`.

  The new values have dtype cap `cap`. When an input holds data that the
  program narrowed, the new values keep a mark and the highest origin of the
  marked inputs. So they stay in the channel of the data before the narrowing.

  Args:
    cap: The dtype cap of the new values.
    inputs: The sources of the operands. None is a path back to the value.

  Returns:
    The source of the new values.
  """
  marked = [s for s in inputs if s is not None and (s.narrowed or s.upstream)]
  if not marked:
    return _fresh(cap)
  return Source(
      cap=cap,
      low=cap,
      origin=max(cap, max(s.origin for s in marked)),
      upstream=True,
      # An input can be narrowed again after an earlier narrowing, so both
      # marks count.
      upstream_low=_lowest(_lowest(_upstream_lows(s)) for s in marked),
      upstream_shallow=_lowest(_lowest(_upstream_shallows(s)) for s in marked),
  )


def _upstream_lows(source: Source) -> tuple[int | None, int | None]:
  """Returns the narrowed caps that `source` adds to `upstream_low`."""
  return (source.low if source.narrowed else None), source.upstream_low


def _upstream_shallows(source: Source) -> tuple[int | None, int | None]:
  """Returns the narrowed caps that `source` adds to `upstream_shallow`.

  A narrowed input can merge paths that hold wider data, so its cap and not
  its low bound limits the narrowing on every path.

  Args:
    source: A marked input of arithmetic.
  """
  return (source.cap if source.narrowed else None), source.upstream_shallow


def _narrowed(cap: int, source: Source | None) -> Source | None:
  """Returns `source` after a value of dtype cap `cap` holds it."""
  if source is None:
    return None
  return Source(
      cap=min(cap, source.cap),
      low=min(cap, source.low),
      origin=source.origin,
      upstream=source.upstream,
      upstream_low=source.upstream_low,
      upstream_shallow=source.upstream_shallow,
  )


@dataclasses.dataclass(frozen=True)
class Walk:
  """The result of `Sources.walk_back`.

  Attributes:
    eqns: `(level, equation)` for each equation that the walk reaches, once
      each, in the depth-first order of the first visit.
    reached: `(level, id(variable))` for each variable that the walk reaches.
    untraced: Whether the walk reached a value that it could not follow.
  """

  eqns: list[tuple[int, Any]]
  reached: set[tuple[int, int]]
  untraced: bool


@dataclasses.dataclass(frozen=True)
class _KernelRefs:
  """The output refs of a kernel that hold one of its results."""

  roots: tuple[tuple[int, Any], ...]


# How a variable of a nested jaxpr gets its values (`Sources.binding`).
_TOP = "top"
_FRESH = "fresh"
_MAPPED = "mapped"
_KERNEL = "kernel"
_UNMAPPED = "unmapped"
_NEW_REF_PRIMITIVES = frozenset({"new_ref", "mutable_array"})
_MAX_SETTLE_ROUNDS = 16


class Sources:
  """Finds the sources of values across the jaxprs of one traced program.

  A value that enters a nested jaxpr is followed to the operand of the
  equation that holds the jaxpr. A result of such an equation is followed to
  the results of the jaxpr. A read of a ref is followed to the initial value
  of the ref, to the kernel operand, and to the stores and copies into the
  ref. Where the walk cannot follow a value, its source is unknown. `source`
  fills it in as data of its own dtype, or with `narrowed` set, as float32
  data that the program narrowed to bfloat16. One `Sources` serves every rule
  of a program: the two fills share the maps of the program, and each fill is
  solved once.

  Attributes:
    levels: The jaxprs of the traced program (`levels_of`).
    unmapped: The primitives where the walk could not follow a value.
  """

  def __init__(self, levels: Sequence[Level]):
    """Initializes the walker.

    Args:
      levels: The jaxprs of the traced program (`levels_of`).
    """
    self.levels = levels
    self.unmapped: set[str] = set()
    self._children: dict[tuple[int, int], list[int]] = {}
    for i, level in enumerate(levels):
      if level.parent is not None:
        self._children.setdefault(
            (level.parent, id(level.parent_eqn)), []
        ).append(i)
    self._positions: dict[int, dict[int, int]] = {}
    self._stores: dict[tuple[int, int], list[tuple[str, int, Any]]] | None = (
        None
    )
    self._unfollowed: frozenset[tuple[int, int]] | None = None
    self._fills = (
        _Solver(self, assume_narrowed=False),
        _Solver(self, assume_narrowed=True),
    )

  def source(self, index: int, atom: Any, *, narrowed: bool = False) -> Source:
    """Returns the source of `atom`, a variable of level `index`.

    Args:
      index: The level of `atom`.
      atom: A variable or a literal.
      narrowed: Whether an unknown source is float32 data that the program
        narrowed to bfloat16. Otherwise it is data of its own dtype.

    Returns:
      The source.
    """
    return self._fills[int(narrowed)].source(index, atom)

  def has_children(self, index: int, eqn: Any) -> bool:
    """True if equation `eqn` of level `index` holds nested jaxprs."""
    return (index, id(eqn)) in self._children

  def position(self, index: int, atom: Any) -> int | None:
    """Returns the position of `atom` in the invars of level `index`."""
    positions = self._positions.get(index)
    if positions is None:
      positions = {
          id(v): i for i, v in enumerate(self.levels[index].jaxpr.invars)
      }
      self._positions[index] = positions
    return positions.get(id(atom))

  def child(self, index: int, eqn: Any, key: str) -> int | None:
    """Returns the level that parameter `key` of `eqn` holds."""
    for child in self._children.get((index, id(eqn)), ()):
      if self.levels[child].key == key:
        return child
    return None

  def binding(self, index: int, atom: Any) -> tuple[str, list[tuple[int, Any]]]:
    """Returns how a variable without a producer gets its values.

    Args:
      index: A level.
      atom: A variable of the level with no producer.

    Returns:
      `(kind, values)`. `_TOP` is a literal, a constant, or an input of the
      traced program. `_FRESH` is a new `run_scoped` allocation, with no
      initial content (`run_scoped_p` in jax/_src/pallas/primitives.py).
      `_MAPPED` lists the `(level, atom)` values that the variable takes.
      `_KERNEL` is a ref of a kernel body that holds a kernel operand or an
      output. `_UNMAPPED` is a value that the walk cannot follow.
    """
    level = self.levels[index]
    if level.parent is None:
      return _TOP, []
    eqn, parent = level.parent_eqn, level.parent
    prim = eqn.primitive.name
    position = self.position(index, atom)
    constvars = list(getattr(level.jaxpr, "constvars", ()) or ())
    if position is None:
      const = next((i for i, v in enumerate(constvars) if v is atom), None)
      if const is None or prim in _CONST_PRIMITIVES:
        return _TOP, []
      if prim == "run_scoped" and len(constvars) == len(eqn.invars):
        return _MAPPED, [(parent, eqn.invars[const])]
      return _UNMAPPED, []
    if prim == "run_scoped":
      if constvars or position >= len(eqn.invars):
        return _FRESH, []
      return _MAPPED, [(parent, eqn.invars[position])]
    if prim in _KERNEL_PRIMITIVES:
      operand = _kernel_input_operand(eqn, level.jaxpr, position)
      if operand is None:
        operand = _aliased_input_operand(eqn, position)
      if operand is not None and _is_ref_atom(operand):
        return _MAPPED, [(parent, operand)]
      return _KERNEL, []
    outer = self._outer_values(index, position)
    if outer is None:
      return _UNMAPPED, []
    return _MAPPED, outer

  def _outer_values(
      self, index: int, position: int
  ) -> list[tuple[int, Any]] | None:
    """Returns the values that invar `position` of level `index` takes.

    Args:
      index: A nested level.
      position: The position of the invar.

    Returns:
      `(level, atom)` pairs, or None when the primitive is not mapped.
    """
    level = self.levels[index]
    eqn, parent = level.parent_eqn, level.parent
    assert parent is not None
    prim = eqn.primitive.name
    inner = level.jaxpr
    if prim in jaxpr_util.CALL_PRIMITIVES:
      if len(eqn.invars) != len(inner.invars):
        return None
      return [(parent, eqn.invars[position])]
    if prim == "cond":
      if len(eqn.invars) != len(inner.invars) + 1:
        return None
      return [(parent, eqn.invars[position + 1])]
    if prim == "scan":
      layout = scan_carry_layout(eqn, inner)
      if layout is None or len(eqn.invars) != len(inner.invars):
        return None
      first, count = layout
      values = [(parent, eqn.invars[position])]
      if first <= position < first + count:
        values.append((index, inner.outvars[position - first]))
      return values
    if prim == "while":
      return self._while_values(index, position)
    return None

  def _while_values(
      self, index: int, position: int
  ) -> list[tuple[int, Any]] | None:
    """Maps an invar of a `while` cond or body to its consts or carries."""
    level = self.levels[index]
    eqn, parent = level.parent_eqn, level.parent
    assert parent is not None
    cond_consts = int(eqn.params.get("cond_nconsts", -1))
    body_consts = int(eqn.params.get("body_nconsts", -1))
    if cond_consts < 0 or body_consts < 0:
      return None
    if level.key == "cond_jaxpr":
      consts, offset = cond_consts, 0
    elif level.key == "body_jaxpr":
      consts, offset = body_consts, cond_consts
    else:
      return None
    if position < consts:
      return [(parent, eqn.invars[offset + position])]
    return self._carry_values(parent, eqn, position - consts)

  def _carry_values(
      self, index: int, eqn: Any, k: int
  ) -> list[tuple[int, Any]] | None:
    """Returns the initial value and the body result of `while` carry `k`."""
    init = (
        int(eqn.params.get("cond_nconsts", 0))
        + int(eqn.params.get("body_nconsts", 0))
        + k
    )
    body = self.child(index, eqn, "body_jaxpr")
    if body is None or init >= len(eqn.invars):
      return None
    outvars = self.levels[body].jaxpr.outvars
    if k >= len(outvars):
      return None
    return [(index, eqn.invars[init]), (body, outvars[k])]

  def result_values(
      self, index: int, eqn: Any, k: int
  ) -> list[tuple[int, Any]] | _KernelRefs | None:
    """Maps result `k` of an equation with sub-jaxprs into the sub-jaxprs.

    Args:
      index: The level of `eqn`.
      eqn: An equation with sub-jaxprs.
      k: The position of the result.

    Returns:
      `(level, atom)` pairs that the result takes, the output ref roots of a
      kernel, or None when the primitive is not mapped.
    """
    prim = eqn.primitive.name
    children = self._children.get((index, id(eqn)), [])
    if prim in jaxpr_util.CALL_PRIMITIVES and len(children) == 1:
      outvars = self.levels[children[0]].jaxpr.outvars
      if len(outvars) == len(eqn.outvars):
        return [(children[0], outvars[k])]
      return None
    if prim == "cond":
      if children and all(
          len(self.levels[c].jaxpr.outvars) == len(eqn.outvars)
          for c in children
      ):
        return [(c, self.levels[c].jaxpr.outvars[k]) for c in children]
      return None
    if prim == "scan" and len(children) == 1:
      body = self.levels[children[0]].jaxpr
      layout = scan_carry_layout(eqn, body)
      if layout is None or len(body.outvars) != len(eqn.outvars):
        return None
      first, count = layout
      values = [(children[0], body.outvars[k])]
      if k < count:
        values.append((index, eqn.invars[first + k]))
      return values
    if prim == "while":
      return self._carry_values(index, eqn, k)
    if prim in _KERNEL_PRIMITIVES and children:
      roots = []
      for child in children:
        body = self.levels[child].jaxpr
        position = _kernel_output_position(eqn, body, k)
        if position is None:
          return None
        roots.append(self.root(child, body.invars[position]))
      return _KernelRefs(tuple(roots))
    return None

  def root(self, index: int, ref: Any) -> tuple[int, Any]:
    """Follows a ref into outer jaxprs up to the jaxpr that makes it."""
    for _ in range(len(self.levels) + 1):
      if self.levels[index].producers.get(ref) is not None:
        return index, ref
      kind, values = self.binding(index, ref)
      if kind != _MAPPED or len(values) != 1:
        return index, ref
      index, ref = values[0]
    return index, ref

  def root_key(self, index: int, ref: Any) -> tuple[int, int]:
    """Returns a key that is equal for two names of the same ref."""
    root_index, root = self.root(index, ref)
    return root_index, id(root)

  def walk_back(self, index: int, atom: Any, through: frozenset[str]) -> Walk:
    """Walks back from `atom` through `through` ops and nested jaxprs.

    The walk goes depth first, in operand order. An invar of a nested jaxpr
    continues at the values that it takes, and a result of a call, cond or
    loop continues at the results of its sub-jaxpr. At a `LOSSLESS` or a
    `SELECTING` op, the walk continues only at the operands whose values the
    result holds (`_data_operands`). It does not follow a `select_n`
    predicate or the indices of a slice, an update or a gather.

    Args:
      index: The level of `atom`.
      atom: The variable to start from.
      through: The primitives that the walk passes through.

    Returns:
      The walk.
    """
    eqns: list[tuple[int, Any]] = []
    # A shorter path can reach an equation again. It is expanded again for
    # the depth limit, but listed once.
    listed: set[tuple[int, int]] = set()
    reached: set[tuple[int, int]] = set()
    untraced = False
    best: dict[tuple[int, int], int] = {}
    # Keys whose predecessors the depth limit kept out of the walk.
    truncated: set[tuple[int, int]] = set()
    stack = [(index, atom, 0)]
    while stack:
      i, var, depth = stack.pop()
      if _literal_cap(var) is not None:
        continue
      key = (i, id(var))
      if best.get(key, _MAX_DEPTH + 2) <= depth:
        continue
      best[key] = depth
      reached.add(key)
      eqn = self.levels[i].producers.get(var)
      if eqn is None:
        kind, values = self.binding(i, var)
        if kind == _UNMAPPED:
          untraced = True
        elif kind == _MAPPED and depth <= _MAX_DEPTH:
          stack.extend((j, v, depth + 1) for j, v in reversed(values))
        elif kind == _MAPPED:
          truncated.add(key)
        continue
      if (i, id(eqn)) in self._children and eqn.primitive.name not in through:
        k = next(n for n, v in enumerate(eqn.outvars) if v is var)
        values = self.result_values(i, eqn, k)
        if isinstance(values, list):
          if depth <= _MAX_DEPTH:
            stack.extend((j, v, depth + 1) for j, v in reversed(values))
          else:
            truncated.add(key)
          continue
        # A kernel result (`_KernelRefs`) is the content of a ref of the
        # kernel body, and None is a result that is not mapped. The walk
        # follows neither, so the values behind them are unknown.
        untraced = True
      if (i, id(eqn)) not in listed:
        listed.add((i, id(eqn)))
        eqns.append((i, eqn))
      if eqn.primitive.name in through:
        if depth <= _MAX_DEPTH:
          operands = _data_operands(eqn)
          stack.extend((i, v, depth + 1) for v in reversed(operands))
        else:
          truncated.add(key)
    # A path is cut only if no shorter path reached the same key later.
    if any(best[key] > _MAX_DEPTH for key in truncated):
      untraced = True
    return Walk(eqns=eqns, reached=reached, untraced=untraced)

  def stores_into(self, root: tuple[int, Any]) -> list[tuple[str, int, Any]]:
    """Returns the `(kind, level, value)` writes into the ref `root`."""
    if self._stores is None:
      self._stores = {}
      for i, level in enumerate(self.levels):
        for eqn in level.jaxpr.eqns:
          self._add_stores(i, eqn)
    return self._stores.get((root[0], id(root[1])), [])

  def _add_stores(self, index: int, eqn: Any) -> None:
    """Adds the writes of `eqn` into refs to `self._stores`.

    Args:
      index: The level of `eqn`.
      eqn: An equation. Only ref writes, ref adds and copies add entries.
    """
    assert self._stores is not None
    prim = eqn.primitive.name
    writes: list[tuple[Any, str, Any]] = []
    if prim in REF_WRITES:
      value = ref_write_value(eqn)
      kind = "unknown" if value is None else "value"
      writes.append((eqn.invars[0], kind, value))
    elif prim in REF_ADDS:
      writes.append((eqn.invars[0], "sum", eqn.invars[1]))
    elif prim == _DMA_START:
      # A copy moves the data of one ref into another. The operand order
      # depends on the JAX version, so each data ref takes the data of the
      # others.
      refs = [v for v in eqn.invars if _is_data_ref(v)]
      kind = "ref_sum" if eqn.params.get("add") else "ref"
      for ref in refs:
        writes.extend((ref, kind, other) for other in refs if other is not ref)
    for ref, kind, value in writes:
      root = self.root(index, ref)
      self._stores.setdefault((root[0], id(root[1])), []).append(
          (kind, index, value)
      )

  def is_followed(self, root: tuple[int, Any]) -> bool:
    """True if every nested jaxpr that takes the ref `root` maps it.

    The writes in a nested jaxpr that maps the ref are joined into `root`
    (`_root`). Any other nested jaxpr may write data that the walk does not
    see.

    Args:
      root: A ref root.

    Returns:
      True if each nested jaxpr that takes the ref maps it to `root`.
    """
    if self._unfollowed is None:
      self._unfollowed = self._unfollowed_roots()
    return (root[0], id(root[1])) not in self._unfollowed

  def _unfollowed_roots(self) -> frozenset[tuple[int, int]]:
    """Returns the root keys of refs that some nested jaxpr does not map."""
    out: set[tuple[int, int]] = set()
    for child, level in enumerate(self.levels):
      if level.parent is None:
        continue
      outer = {
          self.root_key(level.parent, operand)
          for operand in _child_operands(level)
          if _is_ref_atom(operand)
      }
      if not outer:
        continue
      inner = {
          self.root_key(child, v)
          for v in [
              *level.jaxpr.invars,
              *(getattr(level.jaxpr, "constvars", ()) or ()),
          ]
      }
      out |= outer - inner
    return frozenset(out)


class _Solver:
  """Solves the sources of one program for one fill of unknown sources.

  The values of a loop or a ref with stores can depend on themselves. Each
  strongly connected group of values is solved once, by repeating the merge
  until no value changes.
  """

  def __init__(self, sources: Sources, *, assume_narrowed: bool):
    """Initializes the solver.

    Args:
      sources: The maps of the program.
      assume_narrowed: How to fill in an unknown source.
    """
    self._sources = sources
    self._assume_narrowed = assume_narrowed
    self._memo: dict[Any, Source | None] = {}
    self._index: dict[Any, int] = {}
    self._lowlink: dict[Any, int] = {}
    self._estimate: dict[Any, Source | None] = {}
    self._computers: dict[Any, Callable[[], Source | None]] = {}
    # The dtype cap of each key that is on the Tarjan stack.
    self._caps: dict[Any, int] = {}
    self._group: list[Any] = []
    self._active: list[Any] = []
    self._cyclic: set[Any] = set()
    self._counter = 0

  def source(self, index: int, atom: Any) -> Source:
    """Returns the source of `atom`, a variable of level `index`."""
    found = self._value(index, atom)
    if found is None:
      return _fresh(_dtype_cap(dtype_name(atom)))
    return found

  def _unknown(self, cap: int, why: str) -> Source:
    self._sources.unmapped.add(why)
    if self._assume_narrowed:
      return Source(cap=BF16_1PASS, low=BF16_1PASS, origin=max(cap, F32))
    return _fresh(cap)

  def _visit(
      self, key: Any, compute: Callable[[], Source | None], cap: int
  ) -> Source | None:
    """Returns the memoized source of `key`, computed with Tarjan's method."""
    if key in self._memo:
      return self._memo[key]
    if key in self._index:
      self._cyclic.add(key)
      if self._active:
        parent = self._active[-1]
        self._lowlink[parent] = min(self._lowlink[parent], self._index[key])
      return self._estimate.get(key)
    if len(self._active) > _MAX_SOURCE_DEPTH:
      return self._unknown(cap, "depth_limit")
    order = self._counter
    self._counter += 1
    self._index[key] = order
    self._lowlink[key] = order
    self._group.append(key)
    self._active.append(key)
    self._computers[key] = compute
    self._caps[key] = cap
    try:
      self._estimate[key] = compute()
    finally:
      self._active.pop()
    if self._active:
      parent = self._active[-1]
      self._lowlink[parent] = min(self._lowlink[parent], self._lowlink[key])
    if self._lowlink[key] != order:
      return self._estimate[key]
    members = []
    while True:
      member = self._group.pop()
      members.append(member)
      if member == key:
        break
    members.reverse()
    if any(m in self._cyclic for m in members):
      self._settle(members)
    for member in members:
      self._memo[member] = self._estimate.pop(member)
      del self._index[member], self._lowlink[member], self._computers[member]
      del self._caps[member]
      self._cyclic.discard(member)
    return self._memo[key]

  def _settle(self, members: list[Any]) -> None:
    """Repeats the computation of a cyclic group until it does not change."""
    base = len(self._group)
    for _ in range(_MAX_SETTLE_ROUNDS):
      changed = False
      for member in list(members):
        self._active.append(member)
        try:
          updated = self._computers[member]()
        finally:
          self._active.pop()
        if len(self._group) > base:
          # Values first reached here join the group.
          members.extend(self._group[base:])
          del self._group[base:]
          changed = True
        if updated != self._estimate[member]:
          self._estimate[member] = updated
          changed = True
      if not changed:
        return
    # Each member gets an unknown source of its own dtype cap.
    for member in members:
      unknown = self._unknown(self._caps[member], "no_fixed_point")
      self._estimate[member] = _merge([self._estimate[member], unknown])

  def _value(self, index: int, atom: Any) -> Source | None:
    """Returns the source of the variable or literal `atom` of level `index`."""
    literal = _literal_cap(atom)
    if literal is not None:
      return _fresh(literal)
    cap = _dtype_cap(dtype_name(atom))
    return self._visit(
        ("value", index, id(atom)),
        functools.partial(self._compute, index, atom, cap),
        cap,
    )

  def _values(self, values: Iterable[tuple[int, Any]]) -> Source | None:
    """Merges the sources of `(level, atom)` pairs."""
    return _merge([self._value(i, atom) for i, atom in values])

  def _compute(self, index: int, atom: Any, cap: int) -> Source | None:
    """Finds the source of `atom` of level `index` (the work of `_value`).

    Args:
      index: The level of `atom`.
      atom: A variable.
      cap: The cap of the dtype of `atom`.

    Returns:
      The source of `atom`, or None for a path that leads back to itself.
    """
    level = self._sources.levels[index]
    eqn = level.producers.get(atom)
    if eqn is None:
      return self._from_binding(index, atom, cap)
    prim = eqn.primitive.name
    if prim in LOSSLESS:
      return _narrowed(cap, self._value(index, eqn.invars[0]))
    if prim == "reduce_precision":
      cap = min(cap, _reduce_precision_cap(eqn.params))
      return _narrowed(cap, self._value(index, eqn.invars[0]))
    if prim in SELECTING:
      operands = eqn.invars[SELECTING[prim]]
      return _narrowed(cap, self._values((index, v) for v in operands))
    if prim in REF_READS or prim in REF_WRITES:
      return _narrowed(
          cap, self._ref_content(self._sources.root(index, eqn.invars[0]))
      )
    if self._sources.has_children(index, eqn):
      k = next(i for i, v in enumerate(eqn.outvars) if v is atom)
      values = self._sources.result_values(index, eqn, k)
      if values is None:
        return self._unknown(cap, prim)
      if isinstance(values, _KernelRefs):
        return _narrowed(
            cap, _merge([self._ref_content(r) for r in values.roots])
        )
      return _narrowed(cap, self._values(values))
    if prim in CONTRACTION_PRIMITIVES or not eqn.invars:
      return _fresh(cap)
    # Arithmetic makes new values. They keep a mark when they come from data
    # that the program narrowed.
    return _derived(cap, [self._value(index, v) for v in eqn.invars])

  def _from_binding(self, index: int, atom: Any, cap: int) -> Source | None:
    kind, values = self._sources.binding(index, atom)
    if kind in (_TOP, _FRESH):
      return _fresh(cap)
    if kind == _MAPPED:
      return _narrowed(cap, self._values(values))
    level = self._sources.levels[index]
    return self._unknown(cap, level.parent_eqn.primitive.name)

  def _ref_content(self, root: tuple[int, Any]) -> Source | None:
    """Returns the source of the values that the ref `root` holds.

    The memo key has no cap, so the source uses the dtype cap of the ref. A
    caller that reads the ref through a narrower view narrows the result.

    Args:
      root: A ref root.

    Returns:
      The source, or None for a path that leads back to itself.
    """
    own = _dtype_cap(_ref_dtype_name(root[1]))
    return self._visit(
        ("ref", root[0], id(root[1])),
        functools.partial(self._compute_ref_content, root, own),
        own,
    )

  def _compute_ref_content(
      self, root: tuple[int, Any], own: int
  ) -> Source | None:
    """Finds the source of the values in the ref `root` (see `_ref_content`).

    Args:
      root: A ref root.
      own: The dtype cap of the values that the ref holds.

    Returns:
      The merged source of the initial value and of each write into the ref,
      or None for a path that leads back to itself.
    """
    index, ref = root
    level = self._sources.levels[index]
    found: list[Source | None] = []
    producer = level.producers.get(ref)
    if producer is not None:
      if producer.primitive.name in _NEW_REF_PRIMITIVES and producer.invars:
        found.append(self._value(index, producer.invars[0]))
      elif producer.primitive.name != "empty_ref":
        found.append(self._unknown(own, producer.primitive.name))
    else:
      kind, _ = self._sources.binding(index, ref)
      if kind == _TOP and self._sources.position(index, ref) is not None:
        found.append(_fresh(own))
      elif kind == _KERNEL:
        eqn = level.parent_eqn
        position = self._sources.position(index, ref)
        operand = None
        if position is not None:
          operand = _kernel_input_operand(eqn, level.jaxpr, position)
          if operand is None:
            operand = _aliased_input_operand(eqn, position)
          if operand is None and _aliases_unknown(eqn):
            found.append(self._unknown(own, eqn.primitive.name))
        if operand is not None and level.parent is not None:
          found.append(self._value(level.parent, operand))
      elif kind in (_UNMAPPED, _MAPPED):
        found.append(self._unknown(own, level.parent_eqn.primitive.name))
    for kind, store_index, value in self._sources.stores_into(root):
      if kind == "value":
        found.append(self._value(store_index, value))
      elif kind == "unknown":
        found.append(self._unknown(own, "ref_write"))
      elif kind == "ref":
        found.append(
            _narrowed(
                own,
                self._ref_content(self._sources.root(store_index, value)),
            )
        )
      else:
        # A sum makes new values of the ref dtype. They keep a mark when the
        # added data was narrowed in the program.
        if kind == "sum":
          added = self._value(store_index, value)
        else:
          added = self._ref_content(self._sources.root(store_index, value))
        found.append(_derived(own, [added]))
    if not self._sources.is_followed(root):
      found.append(self._unknown(own, "ref_operand"))
    if not found:
      return self._unknown(own, "ref")
    return _merge(found)


def _kernel_counts(eqn: Any) -> tuple[int, int] | None:
  """Returns `(first input, input count)` of a kernel among its body invars.

  The body of a `pallas_call` takes the index operands and the inputs, then
  the outputs and the scratch refs. The equation has the dynamic grid bounds
  first (`pallas_call_p` in jax/_src/pallas/pallas_call.py). The body of an
  `mpmd_map` takes the operands of the equation, then the outputs and the
  scratch refs (`_mpmd_map_tpu_lowering` in jax/_src/pallas/mpmd.py).

  Args:
    eqn: A `pallas_call` or `mpmd_map` equation.

  Returns:
    The position in `eqn.invars` of the first body input and the number of
    body inputs, or None when the layout is not known.
  """
  if eqn.primitive.name == "mpmd_map":
    return 0, len(eqn.invars)
  grid_mapping = eqn.params.get("grid_mapping")
  try:
    count = int(grid_mapping.num_index_operands) + int(grid_mapping.num_inputs)
  except (AttributeError, TypeError, ValueError):
    return None
  first = len(eqn.invars) - count
  return (first, count) if first >= 0 else None


def _kernel_input_operand(eqn: Any, body: Any, position: int) -> Any | None:
  """Returns the operand of a kernel that body invar `position` holds."""
  counts = _kernel_counts(eqn)
  if counts is None or position >= min(counts[1], len(body.invars)):
    return None
  return eqn.invars[counts[0] + position]


def _kernel_output_position(eqn: Any, body: Any, k: int) -> int | None:
  """Returns the position of output ref `k` among the body invars."""
  counts = _kernel_counts(eqn)
  if counts is None:
    return None
  position = counts[1] + k
  return position if position < len(body.invars) else None


def _alias_map(eqn: Any) -> dict[int, int] | None:
  """Returns the input-to-output map of a kernel, or None if not readable.

  The input index counts the index operands and the inputs, which are the
  last operands of the equation (`_pallas_call_abstract_eval` in
  jax/_src/pallas/pallas_call.py).

  Args:
    eqn: A kernel equation.

  Returns:
    A map from input index to output index, or None when
    `input_output_aliases` cannot be read.
  """
  try:
    return {
        int(i): int(o)
        for i, o in dict(eqn.params.get("input_output_aliases") or ()).items()
    }
  except (TypeError, ValueError):
    return None


def _aliases_unknown(eqn: Any) -> bool:
  """True if the aliases of a kernel cannot be read."""
  return _alias_map(eqn) is None or _kernel_counts(eqn) is None


def _aliased_input_operand(eqn: Any, position: int) -> Any | None:
  """Returns the input that an aliased output ref at `position` starts with."""
  counts = _kernel_counts(eqn)
  aliases = _alias_map(eqn)
  if counts is None or aliases is None:
    return None
  output = position - counts[1]
  for i, o in aliases.items():
    if o == output and 0 <= counts[0] + i < len(eqn.invars):
      return eqn.invars[counts[0] + i]
  return None


def _child_operands(level: Level) -> Sequence[Any]:
  """Returns the operands of `level.parent_eqn` that `level` can take.

  A `while` equation takes the cond consts, the body consts and the carries
  (`_while_loop_abstract_eval`, jax/_src/lax/control_flow/loops.py:1801). The
  cond jaxpr takes the cond consts and the carries, and the body jaxpr takes
  the body consts and the carries. Every other nested jaxpr can take any
  operand.

  Args:
    level: A nested level.
  """
  eqn = level.parent_eqn
  if eqn.primitive.name != "while":
    return eqn.invars
  try:
    cond_consts = int(eqn.params["cond_nconsts"])
    body_consts = int(eqn.params["body_nconsts"])
  except (KeyError, TypeError, ValueError):
    return eqn.invars
  if level.key == "cond_jaxpr":
    return [
        *eqn.invars[:cond_consts],
        *eqn.invars[cond_consts + body_consts :],
    ]
  if level.key == "body_jaxpr":
    return eqn.invars[cond_consts:]
  return eqn.invars


def _rank(atom: Any) -> int:
  """Returns the number of dimensions of a jaxpr variable, 0 for scalars."""
  return len(getattr(atom.aval, "shape", ()))


def scan_carry_layout(eqn: Any, body: Any) -> tuple[int, int] | None:
  """Returns (index of the first carry input, carry count) of a scan body.

  Older JAX versions store `num_consts` and `num_carry` in the params. Newer
  ones do not, so this falls back to shapes: a scanned input or output has
  one more dimension outside the body than inside it, and constants and
  carries keep their shape.

  Args:
    eqn: The `scan` equation.
    body: Its body jaxpr.

  Returns:
    The layout, or None if it cannot be decided.
  """
  if "num_consts" in eqn.params and "num_carry" in eqn.params:
    return eqn.params["num_consts"], eqn.params["num_carry"]
  if len(eqn.invars) != len(body.invars):
    return None
  num_carry = 0
  for outer, inner in zip(eqn.outvars, body.outvars):
    if _rank(outer) != _rank(inner):
      break
    num_carry += 1
  num_xs = 0
  for outer, inner in zip(reversed(eqn.invars), reversed(body.invars)):
    if _rank(outer) != _rank(inner) + 1:
      break
    num_xs += 1
  first = len(body.invars) - num_xs - num_carry
  if first < 0:
    return None
  return first, num_carry
