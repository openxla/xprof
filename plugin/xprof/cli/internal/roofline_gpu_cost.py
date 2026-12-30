"""GPU HLO FLOP estimation following XLA GpuHloCostAnalysis (sm_86 profile).

GPU traces omit per-event FLOP stats, so roofline impact derives FLOPs from
`HloModuleProto` using the rules of XLA's `GpuHloCostAnalysis` and
`HloCostAnalysis` (including cuBLASLt GEMM and cuDNN convolution custom calls,
real-tap convolution counts, and fusion utilization propagation). Proto
parameters use `Any` because the open-source package loads `HloProto`
dynamically from a private descriptor pool.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
import types
from typing import Any

from xprof.cli.internal import roofline_shape_cost

MAX_SIGNED_INT64 = 2**63 - 1
GPU_WARP_THREADS = 32
BASE_ELEMENT_FLOPS = 3
_CONCAT_BASE_FLOPS = 6
_CONCAT_UNALIGNED_FLOPS = 400
_TUPLE_DTYPE_ID = 13
_MAX_TAP_WALK_WINDOW_SIZE = 1 << 24

DOT_FAMILY_OPCODES = frozenset({"dot", "dot-general", "scaled-dot"})

# Matches XLA's IsCublasLtGemm (legacy __cublas$gemm uses cost_estimate_json).
CUBLAS_LT_CALL_TARGETS = frozenset({
    "__cublas$lt$matmul",
    "__cublas$lt$matmul$f8",
    "__cublas$lt$matmul$mx",
    "__cublas$lt$groupedMatmul",
})

CUDNN_CONV_CALL_TARGETS = frozenset({
    "__cudnn$convForward",
    "__cudnn$convForwardGraph",
    "__cudnn$convBackwardInput",
    "__cudnn$convBackwardFilter",
    "__cudnn$convBiasActivationForward",
})

MARKER_CALL_TARGETS = frozenset({
    "__xla_internal_call_marker_before",
    "__xla_internal_call_marker_after",
})

POINTWISE_FLOP_OPCODES = frozenset({
    "abs",
    "acos",
    "acosh",
    "add",
    "and",
    "asin",
    "asinh",
    "atan2",
    "atanh",
    "bitcast-convert",
    "cbrt",
    "ceil",
    "clamp",
    "compare",
    "complex",
    "convert",
    "cosine",
    "cosh",
    "count-leading-zeros",
    "divide",
    "erf",
    "exp2",
    "exponential",
    "exponential-minus-one",
    "floor",
    "fma",
    "imag",
    "is-finite",
    "log",
    "log-plus-one",
    "log2",
    "logistic",
    "maximum",
    "minimum",
    "mulhi",
    "multiply",
    "negate",
    "not",
    "or",
    "popcnt",
    "power",
    "real",
    "reduce-precision",
    "remainder",
    "round-nearest-afz",
    "round-nearest-even",
    "rsqrt",
    "select",
    "shift-left",
    "shift-right-arithmetic",
    "shift-right-logical",
    "sign",
    "sine",
    "sinh",
    "sqrt",
    "stochastic-convert",
    "subtract",
    "tan",
    "tanh",
    "xor",
})

_DTYPE_NAME_BY_ID: Mapping[int, str] = types.MappingProxyType({
    2: "S8",
    3: "S16",
    4: "S32",
    5: "S64",
    6: "U8",
    7: "U16",
    8: "U32",
    9: "U64",
    10: "F16",
    11: "F32",
    12: "F64",
    15: "C64",
    18: "C128",
})

# Default sm_86 clock cycles per element from XLA's hlo_op_profiles_data.h.
SM86_ELEMENT_FLOPS: Mapping[tuple[str, str], int] = types.MappingProxyType({
    ("divide", "S8"): 370,
    ("power", "S8"): 392,
    ("divide", "S16"): 367,
    ("power", "S16"): 396,
    ("divide", "S32"): 306,
    ("divide", "S64"): 918,
    ("power", "S64"): 601,
    ("divide", "U8"): 306,
    ("power", "U8"): 388,
    ("divide", "U16"): 302,
    ("power", "U16"): 399,
    ("divide", "U32"): 115,
    ("divide", "U64"): 838,
    ("power", "U64"): 604,
    ("cbrt", "F16"): 925,
    ("cosine", "F16"): 691,
    ("exponential", "F16"): 108,
    ("exponential-minus-one", "F16"): 396,
    ("log", "F16"): 266,
    ("log-plus-one", "F16"): 284,
    ("logistic", "F16"): 226,
    ("rsqrt", "F16"): 97,
    ("sqrt", "F16"): 97,
    ("tanh", "F16"): 212,
    ("atan2", "F16"): 482,
    ("power", "F16"): 975,
    ("cbrt", "F32"): 867,
    ("cosine", "F32"): 662,
    ("exponential", "F32"): 86,
    ("exponential-minus-one", "F32"): 381,
    ("log", "F32"): 244,
    ("log-plus-one", "F32"): 262,
    ("logistic", "F32"): 176,
    ("rsqrt", "F32"): 75,
    ("sine", "F32"): 662,
    ("sqrt", "F32"): 75,
    ("tanh", "F32"): 190,
    ("atan2", "F32"): 486,
    ("power", "F32"): 925,
    ("cbrt", "F64"): 6339,
    ("cosine", "F64"): 1717,
    ("exponential", "F64"): 1652,
    ("exponential-minus-one", "F64"): 1900,
    ("log", "F64"): 608,
    ("log-plus-one", "F64"): 2073,
    ("logistic", "F64"): 2412,
    ("rsqrt", "F64"): 698,
    ("sine", "F64"): 1789,
    ("sqrt", "F64"): 986,
    ("tanh", "F64"): 1609,
    ("add", "F64"): 97,
    ("atan2", "F64"): 3747,
    ("divide", "F64"): 2016,
    ("multiply", "F64"): 97,
    ("power", "F64"): 5511,
    ("subtract", "F64"): 97,
    ("exponential", "C64"): 1360,
    ("exponential-minus-one", "C64"): 1400,
    ("log", "C64"): 950,
    ("log-plus-one", "C64"): 842,
    ("rsqrt", "C64"): 2383,
    ("sqrt", "C64"): 3193,
    ("atan2", "C64"): 5353,
    ("divide", "C64"): 687,
    ("power", "C64"): 3351,
    ("cosine", "C128"): 6613,
    ("exponential", "C128"): 4028,
    ("exponential-minus-one", "C128"): 4161,
    ("log", "C128"): 7599,
    ("log-plus-one", "C128"): 6962,
    ("rsqrt", "C128"): 11318,
    ("sine", "C128"): 5878,
    ("sqrt", "C128"): 15606,
    ("tanh", "C128"): 9939,
    ("add", "C128"): 97,
    ("atan2", "C128"): 39027,
    ("divide", "C128"): 7941,
    ("multiply", "C128"): 270,
    ("power", "C128"): 18205,
    ("subtract", "C128"): 97,
})

# Matches XLA's kQuoteEscapePattern in gpu_hlo_cost_analysis.cc.
QUOTE_ESCAPE = r'(?:\\)?(?:"|22|[xX]22|[uU]0022|[uU]00000022)?'
_FLOPS_OVERRIDE_PATTERN = re.compile(
    rf"flops{QUOTE_ESCAPE}\s*[=:]\s*{QUOTE_ESCAPE}(-?[0-9]+)"
)


def _shape_element_count(shape: Any) -> int:
  if shape.element_type == _TUPLE_DTYPE_ID or shape.tuple_shapes:
    return sum(_shape_element_count(sub) for sub in shape.tuple_shapes)
  return math.prod(shape.dimensions)


def _first_array_shape(shape: Any) -> Any:
  if shape.element_type == _TUPLE_DTYPE_ID and shape.tuple_shapes:
    return shape.tuple_shapes[0]
  return shape


def _fetch_operand(
    inst: Any, by_id: Mapping[int, Any], index: int
) -> Any | None:
  """Returns operand `index` of `inst`, or None when absent."""
  ids = inst.operand_ids
  return by_id.get(ids[index]) if index < len(ids) else None


def _dot_flops(lhs: Any, out: Any, contracting: Sequence[int]) -> int:
  dims = list(lhs.dimensions)
  if any(not 0 <= dim < len(dims) for dim in contracting):
    return 0
  k_elems = math.prod(dims[dim] for dim in contracting)
  return 2 * math.prod(out.dimensions) * k_elems


def _count_aligned_taps(
    *, out_lo: int, out_hi: int, stride: int, offset: int, base_dil: int
) -> int:
  """Counts output indices in `[out_lo, out_hi]` hitting non-dilated inputs."""
  if base_dil == 1:
    return out_hi - out_lo + 1
  divisor = math.gcd(stride, base_dil)
  if offset % divisor != 0:
    return 0
  modulus = base_dil // divisor
  if modulus > 1:
    base = (-offset // divisor) * pow(stride // divisor, -1, modulus) % modulus
  else:
    base = 0
  first = out_lo + (base - out_lo) % modulus
  return 0 if first > out_hi else (out_hi - first) // modulus + 1


def _active_conv_taps(
    *, in_size: int, out_size: int, window_dim: Any
) -> int | None:
  """Counts real-input taps for one axis, or None for invalid window dims."""
  size = window_dim.size or 1
  stride = window_dim.stride or 1
  win_dil = window_dim.window_dilation or 1
  base_dil = window_dim.base_dilation or 1
  if (
      size < 0
      or size > _MAX_TAP_WALK_WINDOW_SIZE
      or stride <= 0
      or base_dil <= 0
  ):
    return None
  upper = (in_size - 1) * base_dil
  total = 0
  for k in range(size):
    offset = k * win_dil - window_dim.padding_low
    if offset > upper:
      continue
    out_lo = (-offset + stride - 1) // stride if offset < 0 else 0
    out_hi = min(out_size - 1, (upper - offset) // stride)
    if out_hi >= out_lo:
      total += _count_aligned_taps(
          out_lo=out_lo,
          out_hi=out_hi,
          stride=stride,
          offset=offset,
          base_dil=base_dil,
      )
  return total


def _requires_tap_scan(window: Any) -> bool:
  return any(
      dim.padding_low != 0
      or dim.padding_high != 0
      or (dim.base_dilation or 1) > 1
      for dim in window.dimensions
  )


def _padded_conv_taps(
    dnums: Any, window: Any, lhs: Sequence[int], out: Sequence[int]
) -> tuple[int, int] | None:
  """Returns (non_spatial, taps), or None when spatial dims are invalid."""
  in_sp = list(dnums.input_spatial_dimensions)
  out_sp = list(dnums.output_spatial_dimensions)
  wins = list(window.dimensions)
  in_range = all(0 <= dim < len(lhs) for dim in in_sp) and all(
      0 <= dim < len(out) for dim in out_sp
  )
  if not in_range or not len(in_sp) == len(out_sp) == len(wins):
    return None
  taps = 1
  for in_idx, out_idx, win in zip(in_sp, out_sp, wins, strict=True):
    dim_taps = _active_conv_taps(
        in_size=lhs[in_idx], out_size=out[out_idx], window_dim=win
    )
    if dim_taps is None:
      return None
    taps *= dim_taps
  non_spatial = math.prod(
      extent for i, extent in enumerate(out) if i not in out_sp
  )
  return non_spatial, taps


def _conv_real_tap_flops(
    inst: Any, by_id: Mapping[int, Any], out_shape: Any
) -> int:
  """Returns convolution FLOPs counting only taps on real input elements."""
  lhs_inst = _fetch_operand(inst, by_id, 0)
  rhs_inst = _fetch_operand(inst, by_id, 1)
  if lhs_inst is None or rhs_inst is None:
    return 0
  if not inst.HasField("convolution_dimension_numbers"):
    return 0
  dnums = inst.convolution_dimension_numbers
  lhs = list(lhs_inst.shape.dimensions)
  rhs = list(rhs_inst.shape.dimensions)
  out = list(out_shape.dimensions)
  kof = dnums.kernel_output_feature_dimension
  kif = dnums.kernel_input_feature_dimension
  if not (0 <= kof < len(rhs) and 0 <= kif < len(rhs)):
    return 0
  if any(min(dims, default=0) < 0 for dims in (out, lhs, rhs)):
    return 0
  if not _requires_tap_scan(inst.window):
    rest = math.prod(extent for i, extent in enumerate(rhs) if i != kof)
    return 2 * math.prod(out) * rest
  padded = _padded_conv_taps(dnums, inst.window, lhs, out)
  if padded is None:
    return 0
  non_spatial, taps = padded
  return 2 * non_spatial * rhs[kif] * taps


def _custom_call_flops_estimate(backend_config: str) -> int | None:
  """Parses `flops` from cost_estimate_json, or None when absent or invalid."""
  if "cost_estimate_json" not in backend_config:
    return None
  match = _FLOPS_OVERRIDE_PATTERN.search(backend_config)
  if match is None:
    return None
  flops = int(match.group(1))
  return flops if 0 <= flops <= MAX_SIGNED_INT64 else None


def _gemm_contracting_axes(backend_config: str) -> list[int] | None:
  """Parses LHS contracting dims from GEMM JSON, or None when malformed."""
  try:
    config = json.loads(backend_config)
    dnums = config["gemm_backend_config"]["dot_dimension_numbers"]
    return [int(dim) for dim in dnums.get("lhs_contracting_dimensions", [])]
  except (ValueError, KeyError, TypeError, AttributeError):
    return None


def _same_shape_ignoring_dtype(first: Any, second: Any) -> bool:
  """Returns whether two shapes share tuple structure, dims, and layout."""
  first_tuple = first.element_type == _TUPLE_DTYPE_ID or bool(
      first.tuple_shapes
  )
  second_tuple = second.element_type == _TUPLE_DTYPE_ID or bool(
      second.tuple_shapes
  )
  if first_tuple != second_tuple:
    return False
  if first_tuple:
    if len(first.tuple_shapes) != len(second.tuple_shapes):
      return False
    return all(
        _same_shape_ignoring_dtype(sub_a, sub_b)
        for sub_a, sub_b in zip(
            first.tuple_shapes, second.tuple_shapes, strict=True
        )
    )
  if list(first.dimensions) != list(second.dimensions):
    return False
  if first.HasField("layout") and second.HasField("layout"):
    return list(first.layout.minor_to_major) == list(
        second.layout.minor_to_major
    )
  return True


def is_elementwise_propagation(inst: Any, by_id: Mapping[int, Any]) -> bool:
  """Returns whether `inst` forwards fusion elementwise use roots."""
  opcode = inst.opcode
  if opcode in ("tuple", "get-tuple-element"):
    return True
  if opcode == "bitcast":
    op0 = _fetch_operand(inst, by_id, 0)
    return op0 is not None and _same_shape_ignoring_dtype(op0.shape, inst.shape)
  if opcode == "bitcast-convert":
    op0 = _fetch_operand(inst, by_id, 0)
    if op0 is None:
      return False
    out_bits = roofline_shape_cost.proto_type_bits(inst.shape.element_type)
    in_bits = roofline_shape_cost.proto_type_bits(op0.shape.element_type)
    return out_bits is not None and out_bits > 0 and out_bits == in_bits
  return opcode in POINTWISE_FLOP_OPCODES or opcode == "copy"


def _operand_use_factor(
    inst: Any, operand_idx: int, operand: Any, by_id: Mapping[int, Any]
) -> float:
  """Returns the fraction or repeat factor of `operand` read by `inst`."""
  opcode = inst.opcode
  if opcode in ("slice", "dynamic-slice", "gather") and operand_idx == 0:
    denom = _shape_element_count(operand.shape)
    return _shape_element_count(inst.shape) / denom if denom > 0 else 1.0
  if opcode == "dynamic-update-slice" and operand_idx == 0:
    denom = _shape_element_count(inst.shape)
    update = _fetch_operand(inst, by_id, 1)
    if denom > 0 and update is not None:
      return (denom - _shape_element_count(update.shape)) / denom
    return 1.0
  if opcode == "reduce" and operand_idx >= len(inst.operand_ids) // 2:
    return float(_shape_element_count(_first_array_shape(inst.shape)))
  return 1.0


def resolve_root_id(comp: Any, by_id: Mapping[int, Any]) -> int | None:
  """Returns the root instruction id of `comp`, or None when unresolved.

  Proto3 defaults an unset `root_id` to 0, which is also a valid XLA instruction
  id. When `comp.root_id` is in `by_id`, this returns it even when 0. When
  `comp.root_id` is 0 and absent from `by_id`, this falls back to the last
  instruction id.

  Args:
    comp: An HloComputationProto.
    by_id: Instructions of `comp` keyed by id.

  Returns:
    The resolved root instruction id, or None when `comp.instructions` is empty
    or a non-zero `root_id` is absent from `by_id`.
  """
  if not comp.instructions:
    return None
  if comp.root_id in by_id:
    return comp.root_id
  if comp.root_id == 0:
    return comp.instructions[-1].id
  return None


def _root_post_order(root_id: int, by_id: Mapping[int, Any]) -> list[int]:
  """Returns instruction ids reachable from `root_id` in post-order."""
  post_order: list[int] = []
  seen: set[int] = set()
  stack: list[tuple[int, bool]] = [(root_id, False)]
  while stack:
    node_id, ready = stack.pop()
    if ready:
      post_order.append(node_id)
      continue
    if node_id in seen or node_id not in by_id:
      continue
    seen.add(node_id)
    stack.append((node_id, True))
    for operand_id in by_id[node_id].operand_ids:
      if operand_id not in seen and operand_id in by_id:
        stack.append((operand_id, False))
  return post_order


class GpuFlopEstimator:
  """Estimates GPU HLO FLOPs with per-module computation caching."""

  def __init__(self, comps: Mapping[int, Any]):
    """Initializes the instance for one module's computations by id."""
    self._comps = comps
    self._comp_cache: dict[int, int] = {}
    self._fusion_cache: dict[int, int] = {}
    self._visiting: set[int] = set()

  def estimate_instruction(self, inst: Any, by_id: Mapping[int, Any]) -> int:
    """Returns estimated GPU FLOPs for one instruction."""
    opcode = inst.opcode
    if opcode in POINTWISE_FLOP_OPCODES:
      key = (opcode, _DTYPE_NAME_BY_ID.get(inst.shape.element_type, ""))
      per_elem = SM86_ELEMENT_FLOPS.get(key, BASE_ELEMENT_FLOPS)
      return per_elem * _shape_element_count(inst.shape)
    if opcode in DOT_FAMILY_OPCODES:
      lhs = _fetch_operand(inst, by_id, 0)
      if lhs is None:
        return 0
      contracting = list(inst.dot_dimension_numbers.lhs_contracting_dimensions)
      return _dot_flops(lhs.shape, inst.shape, contracting)
    if opcode == "convolution":
      return _conv_real_tap_flops(inst, by_id, inst.shape)
    if opcode == "custom-call":
      return self._flops_custom_call(inst, by_id)
    if opcode == "fusion":
      return self._flops_fusion(inst)
    if opcode in ("call", "async-start"):
      return self._called_computation_flops(inst)
    if opcode == "while":
      return self._called_computation_flops(
          inst, 0
      ) + self._called_computation_flops(inst, 1)
    if opcode == "conditional":
      branches = [self._computation(cid) for cid in inst.called_computation_ids]
      return max(branches, default=0)
    if opcode == "reduce":
      src = _fetch_operand(inst, by_id, 0)
      if src is None:
        return 0
      count = _shape_element_count(src.shape) - _shape_element_count(
          _first_array_shape(inst.shape)
      )
      return self._called_computation_flops(inst) * count
    if opcode == "sort":
      src = _fetch_operand(inst, by_id, 0)
      count = _shape_element_count(src.shape) if src is not None else 0
      return count * (count - 1).bit_length() if count > 0 else 0
    if opcode == "concatenate":
      return self._flops_concatenate(inst, by_id)
    return 0

  def _computation(self, comp_id: int) -> int:
    """Returns cached total FLOPs for `comp_id`, guarding against cycles."""
    cached = self._comp_cache.get(comp_id)
    if cached is not None:
      return cached
    if comp_id in self._visiting:
      return 0
    comp = self._comps.get(comp_id)
    if comp is None:
      return 0
    self._visiting.add(comp_id)
    try:
      by_id = {inst.id: inst for inst in comp.instructions}
      total = sum(
          self.estimate_instruction(inst, by_id) for inst in comp.instructions
      )
    finally:
      self._visiting.remove(comp_id)
    self._comp_cache[comp_id] = total
    return total

  def _called_computation_flops(self, inst: Any, index: int = 0) -> int:
    ids = inst.called_computation_ids
    return self._computation(ids[index]) if index < len(ids) else 0

  def _flops_fusion(self, inst: Any) -> int:
    """Returns cached utilization-weighted FLOPs for a fusion instruction."""
    if not inst.called_computation_ids:
      return 0
    comp_id = inst.called_computation_ids[0]
    cached = self._fusion_cache.get(comp_id)
    if cached is not None:
      return cached
    if comp_id in self._visiting:
      return 0
    comp = self._comps.get(comp_id)
    if comp is None or not comp.instructions:
      return 0
    by_id = {sub.id: sub for sub in comp.instructions}
    root_id = resolve_root_id(comp, by_id)
    if root_id is None:
      return 0
    self._visiting.add(comp_id)
    try:
      result = self._fusion_body(root_id, by_id)
    finally:
      self._visiting.remove(comp_id)
    self._fusion_cache[comp_id] = result
    return result

  def _fusion_body(self, root_id: int, by_id: Mapping[int, Any]) -> int:
    """Sums FLOPs over a fusion body using backward utilization roots."""
    post_order = _root_post_order(root_id, by_id)
    root_utils: dict[int, float] = {root_id: 1.0}
    use_roots: dict[int, set[int]] = {iid: set() for iid in post_order}
    use_roots[root_id].add(root_id)
    total_flops = 0.0
    for iid in reversed(post_order):
      sub = by_id[iid]
      cur_util = sum(root_utils[rid] for rid in sorted(use_roots[iid]))
      total_flops += cur_util * self.estimate_instruction(sub, by_id)
      transparent = is_elementwise_propagation(sub, by_id)
      for op_idx, oid in enumerate(sub.operand_ids):
        operand = by_id.get(oid)
        if operand is None:
          continue
        if transparent:
          use_roots[oid].update(use_roots[iid])
          continue
        use_roots[oid].add(oid)
        op_util = cur_util * _operand_use_factor(sub, op_idx, operand, by_id)
        op_elems = _shape_element_count(operand.shape)
        if op_elems == 0:
          op_util = 0.0
        else:
          op_util = math.ceil(op_util * op_elems) / op_elems
        root_utils[oid] = root_utils.get(oid, 0.0) + op_util
    return int(round(total_flops))

  def _flops_custom_call(self, inst: Any, by_id: Mapping[int, Any]) -> int:
    """Returns FLOPs for cuBLASLt, cuDNN, marker, or estimated custom calls."""
    target = inst.custom_call_target
    config = inst.backend_config.decode("utf-8", errors="replace")
    if target in CUBLAS_LT_CALL_TARGETS:
      lhs = _fetch_operand(inst, by_id, 0)
      contracting = _gemm_contracting_axes(config)
      if lhs is None or contracting is None:
        return 0
      return _dot_flops(lhs.shape, _first_array_shape(inst.shape), contracting)
    if target in CUDNN_CONV_CALL_TARGETS:
      return _conv_real_tap_flops(inst, by_id, _first_array_shape(inst.shape))
    if target in MARKER_CALL_TARGETS:
      return 0
    estimate = _custom_call_flops_estimate(config)
    return estimate if estimate is not None else 0

  def _flops_concatenate(self, inst: Any, by_id: Mapping[int, Any]) -> int:
    per_elem = _CONCAT_BASE_FLOPS
    first = _fetch_operand(inst, by_id, 0)
    dim = inst.dimensions[0] if inst.dimensions else 0
    if dim > 0 and first is not None and dim < len(first.shape.dimensions):
      if first.shape.dimensions[dim] % GPU_WARP_THREADS != 0:
        per_elem = _CONCAT_UNALIGNED_FLOPS
    return per_elem * _shape_element_count(inst.shape)


def entry_computation_id(module: Any, comps: Mapping[int, Any]) -> int | None:
  """Returns the entry computation id of `module`, or None when absent."""
  if module.entry_computation_id in comps:
    return module.entry_computation_id
  for comp in module.computations:
    if comp.name == module.entry_computation_name:
      return comp.id
  return None


def estimate_instruction_flops(
    inst: Any, comps: Mapping[int, Any], by_id: Mapping[int, Any]
) -> int:
  """Returns estimated GPU FLOPs for one HLO instruction.

  Args:
    inst: An HloInstructionProto.
    comps: The module's computations keyed by id.
    by_id: Instructions of the enclosing computation keyed by id.

  Returns:
    Estimated FLOP count, including called computations.
  """
  return GpuFlopEstimator(comps).estimate_instruction(inst, by_id)
