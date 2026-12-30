"""GPU HLO bytes-accessed estimation following XLA GpuHloCostAnalysis.

Implements the byte-count rules of XLA's `GpuHloCostAnalysis` and
`HloCostAnalysis` with default options (8-byte pointers, no repeated input
access counting, float32 property rounding, and `sanitize_byte_cost` mapping -1
to 0). Proto parameters use `Any` because the open-source package loads
`HloProto` dynamically from a private descriptor pool.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import re
import struct
import types
from typing import Any, TypeAlias

from xprof.cli.internal import roofline_gpu_cost
from xprof.cli.internal import roofline_shape_cost

TUPLE_POINTER_BYTES = 8
INLINE_CONSTANT_ELEMENT_LIMIT = 8
UNKNOWN_BYTE_COST = -1.0
_TUPLE_DTYPE_ID = 13
_OPAQUE_DTYPE_ID = 14
_TOKEN_DTYPE_ID = 17

ZERO_BYTE_OPCODES = frozenset({
    "parameter",
    "constant",
    "get-tuple-element",
    "bitcast",
    "after-all",
    "add-dependency",
})
_BYTES_OVERRIDE_PATTERN = re.compile(
    rf"bytes_accessed{roofline_gpu_cost.QUOTE_ESCAPE}\s*[=:]\s*"
    rf"{roofline_gpu_cost.QUOTE_ESCAPE}(-?[0-9]+)"
)


def round_float32(value: float) -> float:
  """Returns `value` rounded to the nearest IEEE-754 float32."""
  try:
    return struct.unpack("f", struct.pack("f", value))[0]
  except OverflowError:
    return math.copysign(math.inf, value)


def _sum_f32(total: float, value: float) -> float:
  return round_float32(total + round_float32(value))


def _shape_is_tuple(shape: Any) -> bool:
  return shape.element_type == _TUPLE_DTYPE_ID or bool(shape.tuple_shapes)


def _tensor_element_count(shape: Any) -> int:
  return math.prod(shape.dimensions)


def _shape_has_layout(shape: Any) -> bool:
  if _shape_is_tuple(shape):
    return all(_shape_has_layout(sub) for sub in shape.tuple_shapes)
  if shape.element_type in (_OPAQUE_DTYPE_ID, _TOKEN_DTYPE_ID):
    return True
  return shape.HasField("layout")


def unaligned_shape_bytes(shape: Any) -> int:
  """Returns `ShapeUtil::ByteSizeOf` with 8-byte pointers."""
  if _shape_is_tuple(shape):
    return TUPLE_POINTER_BYTES * len(shape.tuple_shapes)
  if shape.element_type == _TOKEN_DTYPE_ID:
    return 0
  if shape.element_type == _OPAQUE_DTYPE_ID:
    return TUPLE_POINTER_BYTES
  layout_bits = shape.layout.element_size_in_bits
  if layout_bits:
    return -(-_tensor_element_count(shape) * layout_bits // 8)
  bits = roofline_shape_cost.proto_type_bits(shape.element_type)
  if bits is None:
    return 0
  return _tensor_element_count(shape) * (-(-bits // 8))


def aligned_shape_bytes(shape: Any) -> int:
  """Returns `raw_size(shape)`, or 0 when any array leaf lacks a layout."""
  return unaligned_shape_bytes(shape) if _shape_has_layout(shape) else 0


def _iter_shape_leaves(shape: Any) -> list[Any]:
  if not _shape_is_tuple(shape):
    return [shape]
  out: list[Any] = []
  for sub in shape.tuple_shapes:
    out.extend(_iter_shape_leaves(sub))
  return out


def _iter_subshapes(
    shape: Any, index: tuple[int, ...] = ()
) -> list[tuple[tuple[int, ...], Any]]:
  out: list[tuple[tuple[int, ...], Any]] = [(index, shape)]
  if _shape_is_tuple(shape):
    for i, sub in enumerate(shape.tuple_shapes):
      out.extend(_iter_subshapes(sub, index + (i,)))
  return out


def _dense_array_bytes(shape: Any, *, skip_first: bool = False) -> int:
  if skip_first and _shape_is_tuple(shape):
    return sum(_dense_array_bytes(sub) for sub in list(shape.tuple_shapes)[1:])
  return sum(
      unaligned_shape_bytes(leaf)
      for leaf in _iter_shape_leaves(shape)
      if leaf.element_type not in (_OPAQUE_DTYPE_ID, _TOKEN_DTYPE_ID)
  )


def _clamp_to_int64(value: float) -> int:
  if math.isnan(value):
    return 0
  if value >= float(roofline_gpu_cost.MAX_SIGNED_INT64):
    return roofline_gpu_cost.MAX_SIGNED_INT64
  if value <= -float(roofline_gpu_cost.MAX_SIGNED_INT64):
    return -roofline_gpu_cost.MAX_SIGNED_INT64 - 1
  return int(value)


def sanitize_byte_cost(value: float) -> int:
  """Saturates a float byte property to int64 and maps -1 (unknown) to 0."""
  saturated = _clamp_to_int64(value)
  return 0 if saturated == -1 else saturated


def _bytes_estimate(backend_config: str) -> int | None:
  """Parses `bytes_accessed` from cost_estimate_json, or None if invalid."""
  if "cost_estimate_json" not in backend_config:
    return None
  match = _BYTES_OVERRIDE_PATTERN.search(backend_config)
  if match is None:
    return None
  value = int(match.group(1))
  return value if 0 <= value <= roofline_gpu_cost.MAX_SIGNED_INT64 else None


def _bitcast_is_transpose(inst: Any, operand: Any) -> bool:
  """Returns whether a transpose keeps the exact physical layout order."""
  in_shape = operand.shape
  out_shape = inst.shape
  if not (in_shape.HasField("layout") and out_shape.HasField("layout")):
    return False
  if in_shape.element_type != out_shape.element_type:
    return False
  perm = list(inst.dimensions)
  out_m2m = list(out_shape.layout.minor_to_major)
  if len(perm) != len(out_m2m):
    return False
  if any(not 0 <= idx < len(perm) for idx in out_m2m):
    return False
  return [perm[idx] for idx in out_m2m] == list(in_shape.layout.minor_to_major)


def _iota_mesh_axis_width(axis: Any, mesh_axes: Sequence[Any]) -> int:
  if axis.HasField("sub_axis_info"):
    return int(axis.sub_axis_info.size)
  if 0 <= axis.mesh_axis_index < len(mesh_axes):
    return int(mesh_axes[axis.mesh_axis_index].size)
  return 1


def _replica_group_width(inst: Any) -> int:
  """Returns the largest replica group size on `inst`, at least 1."""
  sizes = [len(group.replica_ids) for group in inst.replica_groups]
  for group in inst.collective_device_list.replica_groups:
    sizes.append(len(group.replica_ids))
  iota = inst.iota_collective_device_list
  if iota.num_devices_per_group:
    sizes.append(int(iota.num_devices_per_group))
  mesh = inst.mesh_axes_replica_group_list
  if mesh.axes:
    mesh_axes = list(mesh.mesh.axes)
    sizes.append(
        math.prod(_iota_mesh_axis_width(axis, mesh_axes) for axis in mesh.axes)
    )
  return max([1, *sizes])


def _post_order_from(
    starts: Sequence[int], by_id: Mapping[int, Any]
) -> list[Any]:
  """Returns instructions reachable from `starts` in iterative post-order."""
  order: list[Any] = []
  seen: set[int] = set()
  for start in starts:
    stack: list[tuple[int, bool]] = [(start, False)]
    while stack:
      node_id, done = stack.pop()
      if done:
        order.append(by_id[node_id])
        continue
      if node_id in seen or node_id not in by_id:
        continue
      seen.add(node_id)
      stack.append((node_id, True))
      node = by_id[node_id]
      kids = [*node.operand_ids, *node.control_predecessor_ids]
      stack.extend((kid, False) for kid in reversed(kids) if kid not in seen)
  return order


def _fusion_topo_order(comp: Any, by_id: Mapping[int, Any]) -> list[Any]:
  used: set[int] = set()
  for inst in comp.instructions:
    used.update(inst.operand_ids)
  starts = [inst.id for inst in comp.instructions if inst.id not in used]
  return _post_order_from(starts, by_id)


class _ByteCostPass:
  """Runs one GpuHloCostAnalysis byte and utilization pass over a module."""

  def __init__(self, comps: Mapping[int, Any]):
    """Initializes the instance for one module's computations by id."""
    self._comps = comps
    self._by_id = {
        comp.id: {inst.id: inst for inst in comp.instructions}
        for comp in comps.values()
    }
    self.bytes_by_key: dict[tuple[int, int], float] = {}
    self._util: dict[tuple[int, int], float] = {}
    self._op_util: dict[tuple[int, int, int], float] = {}
    self._gte_users: dict[int, dict[tuple[int, int], Any]] = {}
    self._sums: dict[int, float] = {}
    self._visiting: set[int] = set()

  def get_computation(self, comp_id: int | None) -> Any | None:
    """Returns the computation for `comp_id`, or None when absent."""
    if comp_id is None:
      return None
    return self._comps.get(comp_id)

  def visit_computation(self, comp_id: int | None) -> float:
    """Visits `comp_id` once and returns its float32 byte sum."""
    if comp_id is None or comp_id not in self._comps:
      return 0.0
    cached = self._sums.get(comp_id)
    if cached is not None:
      return cached
    if comp_id in self._visiting:
      return 0.0
    self._visiting.add(comp_id)
    total = 0.0
    try:
      for inst in self._computation_topo_order(comp_id):
        value = self._score_instruction_bytes(comp_id, inst)
        self.bytes_by_key[(comp_id, inst.id)] = value
        total = round_float32(total + value)
    finally:
      self._visiting.remove(comp_id)
    self._sums[comp_id] = total
    return total

  def default_bytes(self, inst: Any, ops: Sequence[Any]) -> float:
    """Returns result leaf sizes plus operand sizes in float32 order."""
    total = 0.0
    for leaf in _iter_shape_leaves(inst.shape):
      total = _sum_f32(total, aligned_shape_bytes(leaf))
    for operand in ops:
      total = _sum_f32(total, aligned_shape_bytes(operand.shape))
    return total

  def record_operand_use(
      self, comp_id: int, inst: Any, idx: int, value: float
  ) -> None:
    """Stores the float32 utilization of one operand."""
    self._op_util[(comp_id, inst.id, idx)] = round_float32(value)

  def visit_fusion(self, comp_id: int, inst: Any, ops: Sequence[Any]) -> float:
    """Computes fused output, large constant, and parameter read bytes."""
    del comp_id
    ids = inst.called_computation_ids
    fid = ids[0] if ids else None
    fused = self.get_computation(fid)
    if fid is None or fused is None:
      return self.default_bytes(inst, ops)
    if inst.fusion_kind == "kCustom":
      for sub in fused.instructions:
        if sub.opcode in ("gather", "scatter"):
          return _OPCODE_BYTE_HANDLERS[sub.opcode](
              self, fid, sub, self._resolve_operands(fid, sub)
          )
    self.visit_computation(fid)
    by_id = self._by_id[fid]
    total = self._fusion_result_bytes(fid, inst, by_id)
    self._compute_fusion_uses(fid)
    for sub in fused.instructions:
      if (
          sub.opcode == "constant"
          and not _shape_is_tuple(sub.shape)
          and _tensor_element_count(sub.shape) > INLINE_CONSTANT_ELEMENT_LIMIT
      ):
        util = min(self._util.get((fid, sub.id), 0.0), 1.0)
        total = round_float32(
            total
            + round_float32(
                round_float32(aligned_shape_bytes(sub.shape)) * util
            )
        )
    params = {
        sub.parameter_number: sub
        for sub in fused.instructions
        if sub.opcode == "parameter"
    }
    for i in range(len(params)):
      param = params.get(i)
      if param is not None:
        total = _sum_f32(total, self._parameter_read_bytes(fid, param))
    return total

  def _computation_topo_order(self, comp_id: int) -> list[Any]:
    """Returns computation instructions in root-last post-order."""
    comp = self._comps[comp_id]
    if not comp.instructions:
      return []
    used: set[int] = set()
    ctrl_succ: set[int] = set()
    for inst in comp.instructions:
      used.update(inst.operand_ids)
      ctrl_succ.update(inst.control_predecessor_ids)
    by_id = self._by_id[comp_id]
    root_id = roofline_gpu_cost.resolve_root_id(comp, by_id)
    roots = [
        inst.id
        for inst in comp.instructions
        if inst.id != root_id
        and inst.id not in used
        and inst.id not in ctrl_succ
    ]
    starts = [*roots, root_id] if root_id is not None else roots
    return _post_order_from(starts, by_id)

  def _resolve_operands(self, comp_id: int, inst: Any) -> list[Any]:
    by_id = self._by_id[comp_id]
    return [by_id[oid] for oid in inst.operand_ids if oid in by_id]

  def _score_instruction_bytes(self, comp_id: int, inst: Any) -> float:
    """Computes float32 bytes accessed for one instruction."""
    ops = self._resolve_operands(comp_id, inst)
    for i, _ in enumerate(ops):
      self._op_util[(comp_id, inst.id, i)] = 1.0
    opcode = inst.opcode
    if opcode in ZERO_BYTE_OPCODES:
      return 0.0
    if opcode == "transpose" and ops and _bitcast_is_transpose(inst, ops[0]):
      return 0.0
    rule = _OPCODE_BYTE_HANDLERS.get(opcode)
    if rule is not None:
      return rule(self, comp_id, inst, ops)
    return self.default_bytes(inst, ops)

  def _fusion_result_bytes(
      self, fid: int, inst: Any, by_id: Mapping[int, Any]
  ) -> float:
    """Sums output bytes of a fusion, accounting for in-place slice updates."""
    total = 0.0
    root_id = roofline_gpu_cost.resolve_root_id(self._comps[fid], by_id)
    root = by_id.get(root_id) if root_id is not None else None
    if root is None:
      return 0.0
    for index, sub in _iter_subshapes(inst.shape):
      if _shape_is_tuple(sub):
        continue
      node = root
      if (
          len(index) == 1
          and root.opcode == "tuple"
          and index[0] < len(root.operand_ids)
      ):
        node = by_id.get(root.operand_ids[index[0]], root)
      if node.opcode == "dynamic-update-slice" and len(node.operand_ids) > 1:
        update = by_id.get(node.operand_ids[1])
        total = _sum_f32(
            total,
            aligned_shape_bytes(update.shape) if update is not None else 0,
        )
        self._op_util[(fid, node.id, 0)] = 0.0
        continue
      total = _sum_f32(total, aligned_shape_bytes(sub))
    return total

  def _gte_index(self, fid: int) -> Mapping[tuple[int, int], Any]:
    """Maps `(operand_id, tuple_index)` to the first `get-tuple-element`."""
    cached = self._gte_users.get(fid)
    if cached is not None:
      return cached
    index: dict[tuple[int, int], Any] = {}
    for user in self._comps[fid].instructions:
      if user.opcode != "get-tuple-element":
        continue
      for oid in user.operand_ids:
        index.setdefault((oid, user.tuple_index), user)
    self._gte_users[fid] = index
    return index

  def _parameter_read_bytes(self, fid: int, param: Any) -> int:
    """Returns utilization-scaled bytes read for one fusion parameter."""
    if not _shape_is_tuple(param.shape):
      return self._parameter_leaf_bytes(fid, param)
    total = 0
    gte_users = self._gte_index(fid)
    for path, sub in _iter_subshapes(param.shape):
      if _shape_is_tuple(sub):
        continue
      node = param
      for sub_index in path:
        node = gte_users.get((node.id, sub_index), node)
      total += self._parameter_leaf_bytes(fid, node)
    return total

  def _parameter_leaf_bytes(self, fid: int, node: Any) -> int:
    util = min(self._util.get((fid, node.id), 0.0), 1.0)
    prod = round_float32(round_float32(aligned_shape_bytes(node.shape)) * util)
    if not math.isfinite(prod):
      return _clamp_to_int64(prod)
    if prod >= 0:
      return int(math.floor(prod + 0.5))
    return -int(math.floor(-prod + 0.5))

  def _compute_fusion_uses(self, fid: int) -> None:
    """Propagates float32 element utilization backward through a fusion."""
    comp = self._comps[fid]
    if not comp.instructions:
      return
    by_id = self._by_id[fid]
    root_id = roofline_gpu_cost.resolve_root_id(comp, by_id)
    if root_id is None:
      return
    order = _fusion_topo_order(comp, by_id)
    pos = {inst.id: i for i, inst in enumerate(comp.instructions)}
    roots: dict[int, set[int]] = {inst.id: set() for inst in comp.instructions}
    root_util: dict[int, float] = {inst.id: 0.0 for inst in comp.instructions}
    root_util[root_id] = 1.0
    roots[root_id].add(root_id)
    for inst in reversed(order):
      util = 0.0
      for rid in sorted(roots[inst.id], key=lambda item: pos[item]):
        util = round_float32(util + root_util[rid])
      self._util[(fid, inst.id)] = util
      transparent = roofline_gpu_cost.is_elementwise_propagation(inst, by_id)
      for idx, oid in enumerate(inst.operand_ids):
        operand = by_id.get(oid)
        if operand is None:
          continue
        if transparent:
          roots[oid].update(roots[inst.id])
          continue
        roots[oid].add(oid)
        op_util = round_float32(
            util * self._op_util.get((fid, inst.id, idx), 1.0)
        )
        op_util = _round_operand_util(op_util, operand.shape)
        root_util[oid] = round_float32(root_util[oid] + op_util)


def _round_operand_util(op_util: float, shape: Any) -> float:
  """Rounds operand utilization up to a whole-element fraction in float32."""
  if _shape_is_tuple(shape):
    count = sum(
        _tensor_element_count(leaf) for leaf in _iter_shape_leaves(shape)
    )
  else:
    count = _tensor_element_count(shape)
  if count == 0:
    return 0.0
  scaled = round_float32(op_util * round_float32(count))
  if not math.isfinite(scaled):
    return op_util
  return round_float32(float(math.ceil(scaled)) / round_float32(count))


def _bytes_slice(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  out = aligned_shape_bytes(inst.shape)
  if ops and _tensor_element_count(ops[0].shape) != 0:
    ratio = _tensor_element_count(inst.shape) / _tensor_element_count(
        ops[0].shape
    )
    analysis.record_operand_use(cid, inst, 0, ratio)
  return round_float32(out * 2)


def _indexed_slice(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  out = aligned_shape_bytes(inst.shape)
  idx_bytes = aligned_shape_bytes(ops[1].shape) if len(ops) > 1 else 0
  if ops and _tensor_element_count(ops[0].shape) != 0:
    ratio = _tensor_element_count(inst.shape) / _tensor_element_count(
        ops[0].shape
    )
    analysis.record_operand_use(cid, inst, 0, ratio)
  return round_float32(out * 2 + idx_bytes)


def _bytes_dynamic_update_slice(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  upd = aligned_shape_bytes(ops[1].shape) if len(ops) > 1 else 0
  idx_bytes = aligned_shape_bytes(ops[2].shape) if len(ops) > 2 else 0
  count = _tensor_element_count(inst.shape)
  if count != 0 and len(ops) > 1:
    analysis.record_operand_use(
        cid, inst, 0, (count - _tensor_element_count(ops[1].shape)) / count
    )
  return round_float32(upd * 2 + idx_bytes)


def _bytes_tuple(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del analysis, cid, ops
  return round_float32(aligned_shape_bytes(inst.shape))


def _bytes_scatter(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  """Returns scatter bytes after visiting its called computations."""
  del cid
  for comp_id in inst.called_computation_ids:
    analysis.visit_computation(comp_id)
  if not ops:
    return 0.0
  count = (len(ops) - 1) // 2
  updates = sum(
      aligned_shape_bytes(op.shape) for op in ops[count + 1 : count + 1 + count]
  )
  idx_bytes = aligned_shape_bytes(ops[count].shape) if count < len(ops) else 0
  return round_float32(updates * 3 + idx_bytes)


def _bytes_reduce(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  """Returns reduce bytes and records init-value operand utilization."""
  called = (
      inst.called_computation_ids[0] if inst.called_computation_ids else None
  )
  analysis.visit_computation(called)
  num_inputs = len(ops) // 2
  out_shape = inst.shape
  if _shape_is_tuple(out_shape) and out_shape.tuple_shapes:
    out_shape = out_shape.tuple_shapes[0]
  out_elems = _tensor_element_count(out_shape)
  total = sum(
      aligned_shape_bytes(leaf) for leaf in _iter_shape_leaves(inst.shape)
  )
  for operand in ops[:num_inputs]:
    summed = round_float32(
        round_float32(total) + round_float32(aligned_shape_bytes(operand.shape))
    )
    total = int(summed) if math.isfinite(summed) else _clamp_to_int64(summed)
  for i, operand in enumerate(ops[num_inputs:], start=num_inputs):
    total += out_elems * aligned_shape_bytes(operand.shape)
    analysis.record_operand_use(cid, inst, i, out_elems)
  return round_float32(total)


def _bytes_all_reduce(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del analysis, cid
  out = sum(
      aligned_shape_bytes(sub)
      for _, sub in _iter_subshapes(inst.shape)
      if not _shape_is_tuple(sub)
  )
  return round_float32(
      out + sum(aligned_shape_bytes(operand.shape) for operand in ops)
  )


def _bytes_all_reduce_start(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del analysis, cid, ops
  return round_float32(_dense_array_bytes(inst.shape))


def _ring_collective_bytes(
    *, bytes_transferred: int, ranks: int, is_gather: bool
) -> float:
  per_rank = bytes_transferred // ranks
  write = per_rank * (2 * ranks - 1) if is_gather else per_rank * ranks
  read = per_rank * ranks if is_gather else per_rank * (2 * ranks - 1)
  return round_float32(write + read)


def _bytes_all_gather(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del analysis, cid, ops
  is_start = inst.opcode == "all-gather-start"
  transferred = _dense_array_bytes(inst.shape, skip_first=is_start)
  return _ring_collective_bytes(
      bytes_transferred=transferred,
      ranks=_replica_group_width(inst),
      is_gather=True,
  )


def _bytes_reduce_scatter(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del analysis, cid
  transferred = sum(_dense_array_bytes(operand.shape) for operand in ops)
  return _ring_collective_bytes(
      bytes_transferred=transferred,
      ranks=_replica_group_width(inst),
      is_gather=False,
  )


def _walk_called_computations(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del cid
  for comp_id in inst.called_computation_ids:
    analysis.visit_computation(comp_id)
  return analysis.default_bytes(inst, ops)


def _bytes_call(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del cid, ops
  called = (
      inst.called_computation_ids[0] if inst.called_computation_ids else None
  )
  return analysis.visit_computation(called)


def _bytes_async_start(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  """Returns async-start bytes, using ring bytes for reduce-scatter roots."""
  del cid, ops
  wid = inst.called_computation_ids[0] if inst.called_computation_ids else None
  total = analysis.visit_computation(wid)
  wrapped = analysis.get_computation(wid)
  if wid is not None and wrapped is not None:
    by_id = {sub.id: sub for sub in wrapped.instructions}
    root_id = roofline_gpu_cost.resolve_root_id(wrapped, by_id)
    root = by_id.get(root_id) if root_id is not None else None
    if root is not None and root.opcode == "reduce-scatter":
      root_ops = [by_id[oid] for oid in root.operand_ids if oid in by_id]
      return _bytes_reduce_scatter(analysis, wid, root, root_ops)
  return total


def _bytes_while(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del cid, ops
  ids = list(inst.called_computation_ids)
  body = analysis.visit_computation(ids[1]) if len(ids) > 1 else 0.0
  cond = analysis.visit_computation(ids[0]) if ids else 0.0
  return round_float32(body + cond)


def _bytes_conditional(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  del cid, ops
  sums = [
      analysis.visit_computation(sub_id)
      for sub_id in inst.called_computation_ids
  ]
  return max(sums, default=0.0)


def _bytes_custom_call(
    analysis: _ByteCostPass, cid: int, inst: Any, ops: Sequence[Any]
) -> float:
  """Returns custom-call bytes for cuBLASLt, cuDNN, markers, or estimates."""
  del cid
  target = inst.custom_call_target
  is_tuple = _shape_is_tuple(inst.shape)
  first = (
      inst.shape.tuple_shapes[0]
      if (is_tuple and inst.shape.tuple_shapes)
      else inst.shape
  )
  if target in roofline_gpu_cost.CUBLAS_LT_CALL_TARGETS or (
      target in roofline_gpu_cost.CUDNN_CONV_CALL_TARGETS and is_tuple
  ):
    total = analysis.default_bytes(inst, ops)
    out = 0.0
    for leaf in _iter_shape_leaves(inst.shape):
      out = round_float32(out + aligned_shape_bytes(leaf))
    return round_float32(
        round_float32(total - out) + round_float32(unaligned_shape_bytes(first))
    )
  if target in roofline_gpu_cost.CUDNN_CONV_CALL_TARGETS:
    return analysis.default_bytes(inst, ops)
  is_marker = target in roofline_gpu_cost.MARKER_CALL_TARGETS
  value = 0.0 if is_marker else UNKNOWN_BYTE_COST
  estimate = _bytes_estimate(inst.backend_config.decode("utf-8", "replace"))
  return round_float32(estimate) if estimate is not None else value


_RuleFn: TypeAlias = Callable[[_ByteCostPass, int, Any, Sequence[Any]], float]
_OPCODE_BYTE_HANDLERS: Mapping[str, _RuleFn] = types.MappingProxyType({
    "slice": _bytes_slice,
    "dynamic-slice": _indexed_slice,
    "dynamic-update-slice": _bytes_dynamic_update_slice,
    "tuple": _bytes_tuple,
    "gather": _indexed_slice,
    "scatter": _bytes_scatter,
    "reduce": _bytes_reduce,
    "all-reduce": _bytes_all_reduce,
    "all-reduce-start": _bytes_all_reduce_start,
    "all-gather": _bytes_all_gather,
    "all-gather-start": _bytes_all_gather,
    "reduce-scatter": _bytes_reduce_scatter,
    "call": _bytes_call,
    "async-start": _bytes_async_start,
    "while": _bytes_while,
    "conditional": _bytes_conditional,
    "custom-call": _bytes_custom_call,
    "fusion": _ByteCostPass.visit_fusion,
    "map": _walk_called_computations,
    "reduce-window": _walk_called_computations,
    "select-and-scatter": _walk_called_computations,
    "scan": _walk_called_computations,
})


def estimate_module_bytes(module: Any) -> Mapping[tuple[str, str], int]:
  """Computes GPU bytes accessed for every visited instruction of a module.

  Args:
    module: An XLA HloModuleProto.

  Returns:
    Mapping of `(computation_name, instruction_name)` to bytes accessed after
    `sanitize_byte_cost`. Empty when no entry computation matches.
  """
  comps = {comp.id: comp for comp in module.computations}
  entry = roofline_gpu_cost.entry_computation_id(module, comps)
  analysis = _ByteCostPass(comps)
  analysis.visit_computation(entry)
  names: dict[tuple[int, int], tuple[str, str]] = {}
  for comp in module.computations:
    for inst in comp.instructions:
      names[(comp.id, inst.id)] = (comp.name, inst.name.lstrip("%"))
  return {
      names[key]: sanitize_byte_cost(val)
      for key, val in analysis.bytes_by_key.items()
  }
