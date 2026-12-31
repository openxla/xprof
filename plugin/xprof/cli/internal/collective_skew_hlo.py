"""Bytes and replica group size of each collective HLO instruction.

The rules read `xla.HloProto` messages:

- Bytes: operand bytes per execution. An async-done that ends a wrapped
  all-gather or reduce-scatter counts the chain data operands that the
  collective reads (the shard of an all-gather, the full input of a
  reduce-scatter). Any other async-done, and a collective-permute-done, with an
  array result count that result. A native `*-done` whose operand is its
  `*-start` counts the operands of that start. Any other instruction sums the
  shapes of its operands. Sub-byte arrays count packed: ceil(elements x bits /
  8). A shape with an unknown element type makes the bytes unknown (None).
- Participants: the size of one replica group, from (in this order)
  source_target_pairs, replica_groups, collective_device_list,
  iota_collective_device_list or mesh_axes_replica_group_list, following the
  async chain and the called computations. Without a group field it is the
  number of ranks.
"""

import collections
from collections.abc import Iterable, Mapping, Sequence
import math
import types
from typing import Any

# Bits per element of each array type, by xla_data.proto PrimitiveType number.
# Non-array types (tuple, opaque, token, buffer) hold no data and count 0.
_TYPE_BITS = types.MappingProxyType({
    1: 8,  # pred
    2: 8,  # s8
    3: 16,  # s16
    4: 32,  # s32
    5: 64,  # s64
    6: 8,  # u8
    7: 16,  # u16
    8: 32,  # u32
    9: 64,  # u64
    10: 16,  # f16
    11: 32,  # f32
    12: 64,  # f64
    13: 0,  # tuple
    14: 0,  # opaque
    15: 64,  # c64
    16: 16,  # bf16
    17: 0,  # token
    18: 128,  # c128
    19: 8,  # f8e5m2
    20: 8,  # f8e4m3fn
    21: 4,  # s4
    22: 4,  # u4
    23: 8,  # f8e4m3b11fnuz
    24: 8,  # f8e5m2fnuz
    25: 8,  # f8e4m3fnuz
    26: 2,  # s2
    27: 2,  # u2
    28: 8,  # f8e4m3
    29: 8,  # f8e3m4
    30: 1,  # s1
    31: 1,  # u1
    32: 4,  # f4e2m1fn
    33: 8,  # f8e8m0fnu
    34: 0,  # buffer
    35: 8,  # f6e3m2fn
    36: 8,  # f6e2m3fn
    37: 8,  # f8e5m3fnu
})

# Wrapped collective kinds whose async-done result is not the bytes moved per
# execution: an all-gather result is N times its shard, and a reduce-scatter
# result is 1/N of its input.
_OPERAND_SIZED_WRAPPED_KINDS = frozenset({"all-gather", "reduce-scatter"})

# Depth limit of the async chain and called computation walk.
_MAX_GROUP_DEPTH = 6


def _has_field(message: Any, field: str) -> bool:
  """Returns whether a proto message has a set singular field.

  A field that the message's descriptor does not define counts as unset, so
  older HLO descriptors are read the same way.

  Args:
    message: A proto message.
    field: The field name.
  """
  try:
    return message.HasField(field)
  except ValueError:
    return False


def shape_bytes(shape: Any) -> int | None:
  """Returns the packed byte size of an xla ShapeProto.

  Args:
    shape: An xla ShapeProto, or None.

  Returns:
    The byte count: 0 for None and for non-array shapes, the sum of the leaves
    for a tuple. None when a leaf has an unknown element type or a negative
    dimension.
  """
  if not shape:
    return 0
  if shape.tuple_shapes:
    return _sum_or_none(shape_bytes(leaf) for leaf in shape.tuple_shapes)
  bits = _TYPE_BITS.get(shape.element_type)
  if bits is None or any(d < 0 for d in shape.dimensions):
    return None
  return (math.prod(shape.dimensions) * bits + 7) // 8


def _sum_or_none(parts: Iterable[int | None]) -> int | None:
  total = 0
  for part in parts:
    if part is None:
      return None
    total += part
  return total


def _async_chain(
    done: Any, id_map: Mapping[int, Any]
) -> tuple[Any | None, list[Any]]:
  """Returns (async-start, async-updates) of the chain that `done` ends."""
  current, updates, seen = done, [], set()
  while current.operand_ids and current.id not in seen:
    seen.add(current.id)
    operand = id_map.get(current.operand_ids[0])
    if operand is None:
      break
    if operand.opcode == "async-start":
      return operand, updates
    if operand.opcode != "async-update":
      break
    updates.append(operand)
    current = operand
  return None, updates


def _wrapped_kind(
    start: Any, id_map: Mapping[int, Any], comp_map: Mapping[int, Any]
) -> str:
  """Returns the opcode that an async-start wraps, or '' if unknown."""
  inst, seen = start, set()
  while inst.called_computation_ids and inst.id not in seen:
    seen.add(inst.id)
    comp = comp_map.get(inst.called_computation_ids[0])
    root = id_map.get(comp.root_id) if comp is not None else None
    if root is None:
      return ""
    if root.opcode != "call":
      return root.opcode
    inst = root
  return ""


def _chain_operand_ids(start: Any, updates: Sequence[Any]) -> list[int]:
  """Returns the data operand ids of an async chain."""
  if start.operand_ids:
    return list(start.operand_ids)
  chain_ids = {start.id} | {u.id for u in updates}
  for update in reversed(updates):
    ids = [o for o in update.operand_ids if o not in chain_ids]
    if ids:
      return ids
  return []


def _read_operand_indices(
    start: Any, id_map: Mapping[int, Any], comp_map: Mapping[int, Any]
) -> list[int] | None:
  """Returns the chain data operands that the wrapped collective reads.

  Args:
    start: An async-start HloInstructionProto.
    id_map: Instruction id -> instruction of the module of `start`.
    comp_map: Computation id -> computation of the same module.

  Returns:
    For each operand of the wrapped collective, the index of the chain data
    operand that it reads; or None when the mapping is missing or ambiguous.
  """
  index_of: dict[int, int] = {}
  inst, seen = start, set()
  while inst.called_computation_ids and inst.id not in seen:
    seen.add(inst.id)
    comp = comp_map.get(inst.called_computation_ids[0])
    if comp is None:
      return None
    outer, index_of = index_of, {}
    for param in comp.instructions:
      if param.opcode != "parameter":
        continue
      if inst is start:
        index_of[param.id] = param.parameter_number
      elif (
          0 <= param.parameter_number < len(inst.operand_ids)
          and inst.operand_ids[param.parameter_number] in outer
      ):
        index_of[param.id] = outer[inst.operand_ids[param.parameter_number]]
    root = id_map.get(comp.root_id)
    if root is None:
      return None
    if root.opcode != "call":
      if not root.operand_ids or any(
          o not in index_of for o in root.operand_ids
      ):
        return None
      return [index_of[o] for o in root.operand_ids]
    inst = root
  return None


def _same_shape(a: Any, b: Any) -> bool:
  """Returns whether two ShapeProtos have the same types and dimensions."""
  if len(a.tuple_shapes) != len(b.tuple_shapes):
    return False
  if a.tuple_shapes:
    return all(
        _same_shape(x, y)
        for x, y in zip(a.tuple_shapes, b.tuple_shapes, strict=True)
    )
  return a.element_type == b.element_type and list(a.dimensions) == list(
      b.dimensions
  )


def _wrapped_operand_ids(
    start: Any,
    updates: Sequence[Any],
    id_map: Mapping[int, Any],
    comp_map: Mapping[int, Any],
) -> list[int] | None:
  """Returns the operand ids whose bytes a wrapped async collective moves."""
  ids = _chain_operand_ids(start, updates)
  indices = _read_operand_indices(start, id_map, comp_map)
  if indices is None or any(not 0 <= k < len(ids) for k in indices):
    return None
  params = {
      p.parameter_number: p.shape
      for p in comp_map[start.called_computation_ids[0]].instructions
      if p.opcode == "parameter"
  }
  for k in set(indices):
    operand = id_map.get(ids[k])
    if (
        operand is None
        or k not in params
        or not _same_shape(operand.shape, params[k])
    ):
      return None
  return [ids[k] for k in indices]


def operand_bytes(
    inst: Any,
    id_map: Mapping[int, Any],
    comp_map: Mapping[int, Any] | None = None,
) -> int | None:
  """Returns the operand bytes per execution of a collective instruction.

  Args:
    inst: An xla HloInstructionProto.
    id_map: Instruction id -> instruction of the module of `inst`.
    comp_map: Computation id -> computation of the same module, or None (then an
      async-done counts its result).

  Returns:
    The byte count, or None when a counted shape has an unknown element type.
  """
  if inst.opcode in ("async-done", "collective-permute-done"):
    if _has_field(inst, "shape") and inst.shape.dimensions:
      if inst.opcode == "async-done" and comp_map:
        start, updates = _async_chain(inst, id_map)
        if (
            start is not None
            and _wrapped_kind(start, id_map, comp_map)
            in _OPERAND_SIZED_WRAPPED_KINDS
        ):
          ids = _wrapped_operand_ids(start, updates, id_map, comp_map)
          if ids is not None:
            return _sum_or_none(
                shape_bytes(id_map[o].shape)
                for o in ids
                if o in id_map and _has_field(id_map[o], "shape")
            )
      return shape_bytes(inst.shape)
  native_done = inst.opcode.endswith("-done") and inst.opcode != "async-done"
  parts: list[int | None] = []
  for operand_id in inst.operand_ids:
    operand = id_map.get(operand_id)
    if (
        native_done
        and operand is not None
        and operand.opcode.endswith("-start")
    ):
      parts.extend(
          shape_bytes(id_map[o].shape)
          for o in operand.operand_ids
          if o in id_map and _has_field(id_map[o], "shape")
      )
    elif operand is not None and _has_field(operand, "shape"):
      parts.append(shape_bytes(operand.shape))
  return _sum_or_none(parts)


def collective_group_size(
    inst: Any, num_devices: int
) -> tuple[int | None, bool]:
  """Returns the number of devices in one replica group of a collective.

  Args:
    inst: An HloInstructionProto of a collective (or its async start).
    num_devices: Ranks that run the program, used without a group field.

  Returns:
    (group size or None, whether the size comes from a group field).
  """
  if inst.source_target_pairs:
    ids = {p.source for p in inst.source_target_pairs} | {
        p.target for p in inst.source_target_pairs
    }
    return len(ids), True
  if inst.replica_groups and inst.replica_groups[0].replica_ids:
    return len(inst.replica_groups[0].replica_ids), True
  if (
      _has_field(inst, "collective_device_list")
      and inst.collective_device_list.replica_groups
      and inst.collective_device_list.replica_groups[0].replica_ids
  ):
    return len(inst.collective_device_list.replica_groups[0].replica_ids), True
  if (
      _has_field(inst, "iota_collective_device_list")
      and inst.iota_collective_device_list.num_devices_per_group
  ):
    return int(inst.iota_collective_device_list.num_devices_per_group), True
  if _has_field(inst, "mesh_axes_replica_group_list"):
    mesh = inst.mesh_axes_replica_group_list.mesh
    size = 1
    for axis in inst.mesh_axes_replica_group_list.axes:
      if _has_field(axis, "sub_axis_info"):
        size *= int(axis.sub_axis_info.size)
      elif 0 <= axis.mesh_axis_index < len(mesh.axes):
        size *= int(mesh.axes[axis.mesh_axis_index].size)
      else:
        return None, True
    return size, True
  return (num_devices or None), False


class CollectiveHloTable:
  """Bytes and replica group size of each instruction of a session's HLO."""

  def __init__(self, hlo_protos: Iterable[Any], num_devices: int):
    """Initializes the table.

    Args:
      hlo_protos: `xla.HloProto` messages. When two modules hold an instruction
        of the same name, the later module wins.
      num_devices: Ranks that run the program (the group size when an
        instruction declares no group).
    """
    self._num_devices = num_devices
    self._insts: dict[str, tuple[Any, dict[int, Any], dict[int, Any]]] = {}
    for proto in hlo_protos:
      computations = proto.hlo_module.computations
      id_map = {}
      for comp in computations:
        for inst in comp.instructions:
          id_map[inst.id] = inst
      comp_map = {comp.id: comp for comp in computations}
      for comp in computations:
        for inst in comp.instructions:
          self._insts[inst.name] = (inst, id_map, comp_map)

  def has(self, inst_name: str) -> bool:
    """Returns whether the HLO holds the instruction."""
    return inst_name in self._insts

  def operand_bytes(self, inst_name: str) -> int | None:
    """Returns the operand bytes of one execution of an instruction.

    Args:
      inst_name: HLO instruction name.

    Returns:
      The bytes; 0 when the HLO does not hold the instruction; None when an
      operand type has no known size.
    """
    entry = self._insts.get(inst_name)
    if entry is None:
      return 0
    inst, id_map, comp_map = entry
    return operand_bytes(inst, id_map, comp_map)

  def participants(self, inst_name: str) -> int:
    """Returns the size of one replica group of an instruction."""
    entry = self._insts.get(inst_name)
    if entry is None:
      return self._num_devices
    inst, id_map, comp_map = entry
    # Follow only the async chain (done -> update -> start) and the called
    # computations, never data operands: their producers can be other
    # collectives with other groups.
    todo, seen = collections.deque([(inst, 0)]), set()
    while todo:
      current, depth = todo.popleft()
      if current.id in seen:
        continue
      seen.add(current.id)
      size, from_group = collective_group_size(current, self._num_devices)
      if size and from_group:
        return size
      if depth >= _MAX_GROUP_DEPTH:
        continue
      if (
          current.opcode in ("async-done", "async-update")
          and current.operand_ids
          and current.operand_ids[0] in id_map
      ):
        todo.append((id_map[current.operand_ids[0]], depth + 1))
      if current.opcode in ("async-start", "call"):
        for comp_id in current.called_computation_ids:
          comp = comp_map.get(comp_id)
          if comp is not None:
            todo.extend((i, depth + 1) for i in comp.instructions)
    return self._num_devices
