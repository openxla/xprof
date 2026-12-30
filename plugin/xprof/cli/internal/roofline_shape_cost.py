"""XLA dtype widths, TPU shape-derived costs, and HBM breakdown decoding.

HLO and XPlane proto parameters use `Any` because the open-source package loads
those message classes dynamically from private descriptor pools instead of
importing generated `hlo_pb2` or `xplane_pb2` modules.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
import re
import types
from typing import Any, NamedTuple, TypeAlias

from google.protobuf import message

from xprof.protobuf import op_metrics_pb2

# Bits per element for XLA array types, keyed by lower-case XLA name.
# F6 types and PRED use 8-bit storage. Only F4E2M1FN and F8E8M0FNU use MX
# native bit widths. Uses MappingProxyType to avoid extra runtime dependencies.
XLA_DTYPE_BIT_WIDTHS: Mapping[str, int] = types.MappingProxyType({
    "pred": 8,
    "s1": 1,
    "s2": 2,
    "s4": 4,
    "s8": 8,
    "s16": 16,
    "s32": 32,
    "s64": 64,
    "u1": 1,
    "u2": 2,
    "u4": 4,
    "u8": 8,
    "u16": 16,
    "u32": 32,
    "u64": 64,
    "f16": 16,
    "f32": 32,
    "bf16": 16,
    "f64": 64,
    "f8e5m2": 8,
    "f8e4m3": 8,
    "f8e4m3fn": 8,
    "f8e4m3b11fnuz": 8,
    "f8e3m4": 8,
    "f8e5m2fnuz": 8,
    "f8e4m3fnuz": 8,
    "f4e2m1fn": 4,
    "f8e8m0fnu": 8,
    "f6e3m2fn": 8,
    "f6e2m3fn": 8,
    "f8e5m3fnu": 8,
    "c64": 64,
    "c128": 128,
})

# XLA types that hold no array data. They count 0 bits.
NON_TENSOR_DTYPES = frozenset({"tuple", "opaque", "token", "buffer"})

# Lower-case XLA name by xla_data.proto PrimitiveType number.
# Number 0 (PRIMITIVE_TYPE_INVALID) is absent and stays unknown.
PRIMITIVE_TYPE_NAMES: Mapping[int, str] = types.MappingProxyType({
    1: "pred",
    2: "s8",
    3: "s16",
    4: "s32",
    5: "s64",
    6: "u8",
    7: "u16",
    8: "u32",
    9: "u64",
    10: "f16",
    11: "f32",
    12: "f64",
    13: "tuple",
    14: "opaque",
    15: "c64",
    16: "bf16",
    17: "token",
    18: "c128",
    19: "f8e5m2",
    20: "f8e4m3fn",
    21: "s4",
    22: "u4",
    23: "f8e4m3b11fnuz",
    24: "f8e5m2fnuz",
    25: "f8e4m3fnuz",
    26: "s2",
    27: "u2",
    28: "f8e4m3",
    29: "f8e3m4",
    30: "s1",
    31: "u1",
    32: "f4e2m1fn",
    33: "f8e8m0fnu",
    34: "buffer",
    35: "f6e3m2fn",
    36: "f6e2m3fn",
    37: "f8e5m3fnu",
})

_OPCODE_RE = re.compile(r"=\s*.*?\s([a-z][a-z0-9\-]*)\((?!\d)")
_SHAPE_PREFIX_RE = re.compile(r"([a-z0-9_]+)\[([0-9,\s]+)\]")
_RESULT_SHAPE_RE = re.compile(r"=\s*([a-z0-9_]+\[[0-9,\s]+\])")
_SHAPE_TOKEN_RE = re.compile(r"([a-z0-9_]+\[[0-9,\s]+\])")
_LHS_CONTRACTING_RE = re.compile(r"lhs_contracting_dims=\{([0-9,\s]+)\}")
_CUSTOM_CALL_PREFIX = "custom-call("

XStatValue: TypeAlias = str | bytes | int | float | None


class _ParsedShape(NamedTuple):
  dtype: str
  dims: tuple[int, ...]


def dtype_bit_width(dtype: str) -> int | None:
  """Returns the bit width of an XLA type name, or None when unknown.

  Args:
    dtype: Case-insensitive XLA type name, such as 'bf16'.

  Returns:
    The bit width, 0 for a non-array type, or None when not in DTYPE_BITS.
  """
  name = dtype.lower()
  if name in NON_TENSOR_DTYPES:
    return 0
  return XLA_DTYPE_BIT_WIDTHS.get(name)


def proto_type_bits(element_type: int) -> int | None:
  """Returns the bit width of a PrimitiveType number, or None when unknown."""
  name = PRIMITIVE_TYPE_NAMES.get(element_type)
  if name is None:
    return None
  return dtype_bit_width(name)


def packed_tensor_bytes(dtype: str, elements: int) -> int | None:
  """Returns ceil(elements * bits / 8), or None for an unknown dtype."""
  bits = dtype_bit_width(dtype)
  if bits is None:
    return None
  return (elements * bits + 7) // 8


def tensor_shape_bytes(shape: Any | None) -> int | None:
  """Returns packed bytes of an XLA ShapeProto, or None for an unknown dtype.

  Args:
    shape: An XLA ShapeProto, or None (treated as 0 bytes).

  Returns:
    Packed byte count summed over tuple leaves, 0 for None or non-array types,
    or None when any leaf has an unknown element type.
  """
  if shape is None:
    return 0
  if shape.tuple_shapes:
    total = 0
    for leaf in shape.tuple_shapes:
      leaf_bytes = tensor_shape_bytes(leaf)
      if leaf_bytes is None:
        return None
      total += leaf_bytes
    return total
  name = PRIMITIVE_TYPE_NAMES.get(shape.element_type)
  if name is None:
    return None
  return packed_tensor_bytes(name, math.prod(shape.dimensions))


def _sum_or_none(parts: Iterable[int | None]) -> int | None:
  """Returns the sum of `parts`, or None when any entry is None."""
  total = 0
  for part in parts:
    if part is None:
      return None
    total += part
  return total


def _tensor_bytes_from_proto(shape: Any | None) -> int | None:
  """Returns packed bytes (0 without dims), or None for an unknown dtype."""
  if shape is None or not shape.dimensions:
    return 0
  return tensor_shape_bytes(shape)


def _tensor_bytes_from_text(dtype: str, dims: Sequence[int]) -> int | None:
  """Returns packed bytes for parsed text dims, or None for unknown dtype."""
  return packed_tensor_bytes(dtype, math.prod(dims))


def parse_hlo_opcode(instruction_text: str) -> str:
  """Returns the HLO opcode parsed from instruction text, or '' if absent."""
  match = _OPCODE_RE.search(instruction_text)
  return match.group(1) if match is not None else ""


def _decode_tensor_shape(text: str) -> _ParsedShape | None:
  """Parses a leading `dtype[dims]` token, or None when malformed."""
  match = _SHAPE_PREFIX_RE.match(text.strip())
  if match is None:
    return None
  try:
    dims = tuple(int(part.strip()) for part in match.group(2).split(","))
  except ValueError:
    return None
  return _ParsedShape(dtype=match.group(1), dims=dims)


def _split_custom_call_args(text: str) -> str | None:
  """Returns text inside `custom-call(...)`, or None if absent or unclosed."""
  idx = text.find(_CUSTOM_CALL_PREFIX)
  if idx == -1:
    return None
  start = idx + len(_CUSTOM_CALL_PREFIX)
  depth = 1
  pos = start
  while pos < len(text) and depth > 0:
    char = text[pos]
    if char == "(":
      depth += 1
    elif char == ")":
      depth -= 1
    pos += 1
  if depth == 0:
    return text[start : pos - 1]
  return None


def _parse_result_shape(inst_text: str) -> _ParsedShape | None:
  """Parses the first result shape after `=`, or None if absent or invalid."""
  match = _RESULT_SHAPE_RE.search(inst_text)
  if match is None:
    return None
  return _decode_tensor_shape(match.group(1))


def _all_dtypes_known(dtypes: Iterable[str]) -> bool:
  return all(dtype_bit_width(dtype) is not None for dtype in dtypes)


def _is_2d_matmul_shape(
    result: _ParsedShape, args: Sequence[_ParsedShape]
) -> bool:
  if len(result.dims) != 2 or len(args) != 2:
    return False
  lhs, rhs = args
  if len(lhs.dims) != 2 or len(rhs.dims) != 2:
    return False
  if lhs.dims[1] != rhs.dims[0] or result.dims != (lhs.dims[0], rhs.dims[1]):
    return False
  return _all_dtypes_known((lhs.dtype, rhs.dtype, result.dtype))


def _is_4d_mha_shape(
    inst_text: str, result: _ParsedShape, args: Sequence[_ParsedShape]
) -> bool:
  """Returns whether shapes match a 4D attention call with known dtypes."""
  lower = inst_text.lower()
  if "attention" not in lower and "mha" not in lower:
    return False
  if len(result.dims) != 4 or len(args) < 3:
    return False
  query, key, value = args[:3]
  if len(query.dims) != 4 or len(key.dims) != 4 or len(value.dims) != 4:
    return False
  batch, heads, seq_q, head_dim = query.dims
  if (
      (batch, heads, head_dim) != (key.dims[0], key.dims[1], key.dims[3])
      or (batch, heads) != (value.dims[0], value.dims[1])
      or result.dims != (batch, heads, seq_q, head_dim)
  ):
    return False
  return _all_dtypes_known((query.dtype, key.dtype, value.dtype, result.dtype))


def has_shape_derived_custom_call_cost(
    inst_text: str, *, is_custom_call: bool
) -> bool:
  """Returns whether a custom call has known 2D-matmul or 4D-MHA shape cost.

  Event-metadata entries that match this check do not supply a breakdown-based
  HBM byte count. Both FLOPs and all tensor dtype widths must be known.

  Args:
    inst_text: HLO instruction text from event metadata.
    is_custom_call: Whether the metadata opcode or category is 'custom-call'.

  Returns:
    True for an identified 2D matmul or 4D attention custom call with known
    dtypes, and False otherwise.
  """
  if not is_custom_call:
    return False
  result = _parse_result_shape(inst_text)
  args_str = _split_custom_call_args(inst_text)
  if result is None or args_str is None or not args_str:
    return False
  raw_args = _SHAPE_TOKEN_RE.findall(args_str)
  if not raw_args:
    return False
  parsed_args: list[_ParsedShape] = []
  for raw in raw_args:
    parsed = _decode_tensor_shape(raw)
    if parsed is None:
      return False
    parsed_args.append(parsed)
  return _is_2d_matmul_shape(result, parsed_args) or _is_4d_mha_shape(
      inst_text, result, parsed_args
  )


def _matmul_call_flops(
    dims0: Sequence[int], dims1: Sequence[int]
) -> int | None:
  """Returns batched matmul FLOPs, or None when inner dims do not match."""
  if len(dims0) < 2 or len(dims1) < 2 or dims0[-1] != dims1[-2]:
    return None
  batch = math.prod(dims0[:-2]) if len(dims0) > 2 else 1
  return 2 * dims0[-2] * dims1[-1] * dims0[-1] * batch


def _proto_pair_bytes(lhs: Any, rhs: Any, out: Any) -> int | None:
  """Sums packed bytes of three proto shapes, or None for unknown dtype."""
  return _sum_or_none((
      _tensor_bytes_from_proto(lhs),
      _tensor_bytes_from_proto(rhs),
      _tensor_bytes_from_proto(out),
  ))


def _proto_dot_flops(inst_proto: Any, lhs: Any) -> int | None:
  """Returns dot FLOPs from proto shapes, or None for out-of-range dims."""
  lhs_dims = list(lhs.shape.dimensions)
  has_dnums = inst_proto.HasField("dot_dimension_numbers") and bool(
      inst_proto.dot_dimension_numbers.lhs_contracting_dimensions
  )
  if has_dnums:
    indices = list(inst_proto.dot_dimension_numbers.lhs_contracting_dimensions)
    if any(not 0 <= idx < len(lhs_dims) for idx in indices):
      return None
    contracting = [lhs_dims[idx] for idx in indices]
  else:
    contracting = [lhs_dims[-1]] if lhs_dims else [1]
  return 2 * math.prod(inst_proto.shape.dimensions) * math.prod(contracting)


def _proto_conv_flops(inst_proto: Any, rhs: Any) -> int | None:
  """Returns conv FLOPs from proto shapes, or None for out-of-range dims."""
  kernel_dims = list(rhs.shape.dimensions)
  dnums = inst_proto.convolution_dimension_numbers
  spatial_idx = list(dnums.kernel_spatial_dimensions)
  in_feat_idx = dnums.kernel_input_feature_dimension
  if not 0 <= in_feat_idx < len(kernel_dims):
    return None
  if any(not 0 <= idx < len(kernel_dims) for idx in spatial_idx):
    return None
  spatial = [kernel_dims[idx] for idx in spatial_idx] if spatial_idx else [1]
  out_elems = math.prod(inst_proto.shape.dimensions)
  return 2 * out_elems * math.prod(spatial) * kernel_dims[in_feat_idx]


def _derive_from_proto(
    inst_proto: Any, comp_map: Mapping[int, Any] | None
) -> tuple[int | None, int | None] | None:
  """Derives (flops, bytes) from an HloInstructionProto, or None to skip."""
  if comp_map is None or not comp_map or len(inst_proto.operand_ids) < 2:
    return None
  opcode = inst_proto.opcode
  if opcode not in ("dot", "convolution", "custom-call"):
    return None
  lhs = comp_map.get(inst_proto.operand_ids[0])
  rhs = comp_map.get(inst_proto.operand_ids[1])
  if lhs is None or rhs is None:
    return None
  if opcode == "dot":
    flops = _proto_dot_flops(inst_proto, lhs)
  elif opcode == "convolution":
    flops = _proto_conv_flops(inst_proto, rhs)
  elif len(inst_proto.operand_ids) == 2:
    flops = _matmul_call_flops(
        list(lhs.shape.dimensions), list(rhs.shape.dimensions)
    )
  else:
    return None
  if flops is None:
    return None
  return flops, _proto_pair_bytes(lhs.shape, rhs.shape, inst_proto.shape)


def _text_pair_bytes(
    lhs: _ParsedShape, rhs: _ParsedShape, out: _ParsedShape
) -> int | None:
  """Sums packed bytes of three parsed shapes, or None for unknown dtype."""
  return _sum_or_none((
      _tensor_bytes_from_text(lhs.dtype, lhs.dims),
      _tensor_bytes_from_text(rhs.dtype, rhs.dims),
      _tensor_bytes_from_text(out.dtype, out.dims),
  ))


def _derive_from_text(inst_text: str) -> tuple[int | None, int | None]:
  """Derives (flops, bytes) from HLO instruction text, or (None, None)."""
  opcode = parse_hlo_opcode(inst_text)
  if opcode in ("dot", "convolution"):
    result = _parse_result_shape(inst_text)
    call_pos = inst_text.find(f"{opcode}(")
    if result is not None and call_pos != -1:
      raw_args = _SHAPE_TOKEN_RE.findall(inst_text[call_pos:])
      if len(raw_args) >= 2:
        lhs = _decode_tensor_shape(raw_args[0])
        rhs = _decode_tensor_shape(raw_args[1])
        if lhs is not None and rhs is not None:
          if opcode == "dot":
            return _dot_from_text(inst_text, lhs, rhs, result)
          return _conv_from_text(lhs, rhs, result)

  if "custom-call" in inst_text or opcode == "custom-call":
    result = _parse_result_shape(inst_text)
    args_str = _split_custom_call_args(inst_text)
    if result is not None and args_str is not None and args_str:
      raw_args = _SHAPE_TOKEN_RE.findall(args_str)
      if len(raw_args) == 2:
        lhs = _decode_tensor_shape(raw_args[0])
        rhs = _decode_tensor_shape(raw_args[1])
        if lhs is not None and rhs is not None:
          flops = _matmul_call_flops(lhs.dims, rhs.dims)
          if flops is not None:
            return flops, _text_pair_bytes(lhs, rhs, result)
  return None, None


def _dot_from_text(
    inst_text: str,
    lhs: _ParsedShape,
    rhs: _ParsedShape,
    result: _ParsedShape,
) -> tuple[int | None, int | None]:
  """Returns dot (flops, bytes) from text, with None when invalid/unknown."""
  lhs_dims = lhs.dims
  match = _LHS_CONTRACTING_RE.search(inst_text)
  if match is not None:
    try:
      indices = [int(part.strip()) for part in match.group(1).split(",")]
    except ValueError:
      return None, None
    if any(not 0 <= idx < len(lhs_dims) for idx in indices):
      return None, None
    contracting = [lhs_dims[idx] for idx in indices]
  else:
    contracting = [lhs_dims[-1]] if lhs_dims else [1]
  flops = 2 * math.prod(result.dims) * math.prod(contracting)
  return flops, _text_pair_bytes(lhs, rhs, result)


def _conv_from_text(
    lhs: _ParsedShape, rhs: _ParsedShape, result: _ParsedShape
) -> tuple[int | None, int | None]:
  """Returns conv (flops, bytes) from text, with None bytes if unknown."""
  kernel_dims = rhs.dims
  if len(kernel_dims) >= 4:
    spatial_size = kernel_dims[0] * kernel_dims[1]
    in_feat = kernel_dims[2]
  else:
    spatial_size = 1
    in_feat = kernel_dims[0] if kernel_dims else 1
  flops = 2 * math.prod(result.dims) * spatial_size * in_feat
  return flops, _text_pair_bytes(lhs, rhs, result)


def derive_tpu_shape_cost(
    *,
    inst_proto: Any | None = None,
    comp_map: Mapping[int, Any] | None = None,
    inst_text: str | None = None,
) -> tuple[int | None, int | None]:
  """Derives FLOPs and lower-bound bytes from HLO shapes for one TPU op.

  Checks `inst_proto` first, then falls back to `inst_text`. Supports dot,
  convolution, and two-operand matmul-like custom calls.

  Args:
    inst_proto: An HloInstructionProto, or None to parse `inst_text` only.
    comp_map: Instructions of the enclosing computation by id, or None.
    inst_text: HLO instruction text, or None when unavailable.

  Returns:
    `(flops, bytes_accessed)`. Either entry is None when not derivable. Bytes
    are None while FLOPs stay set when an operand or result dtype is unknown.
  """
  if inst_proto is not None:
    derived = _derive_from_proto(inst_proto, comp_map)
    if derived is not None:
      return derived
  if inst_text is not None and inst_text:
    return _derive_from_text(inst_text)
  return None, None


def read_xstat_value(stat: Any, stat_meta: Mapping[int, Any]) -> XStatValue:
  """Decodes one XStat value, resolving ref_value, or None when unset."""
  which = stat.WhichOneof("value")
  if which == "ref_value":
    ref = stat_meta.get(stat.ref_value)
    return ref.name if ref is not None else ""
  if which == "str_value":
    return stat.str_value
  if which == "bytes_value":
    return stat.bytes_value
  if which == "double_value":
    return stat.double_value
  if which == "int64_value":
    return stat.int64_value
  if which == "uint64_value":
    return stat.uint64_value
  return None


def decode_hbm_breakdown_bytes(blob: bytes) -> int | None:
  """Sums HBM bytes from a serialized MemoryAccessBreakdown proto.

  Args:
    blob: Raw serialized `MemoryAccessBreakdown` bytes.

  Returns:
    Total bytes with `memory_space == MEMORY_SPACE_HBM` (may be 0 when the
    breakdown records only non-HBM spaces), or None when `blob` is empty or
    cannot be decoded.
  """
  if not blob:
    return None
  breakdown = op_metrics_pb2.MemoryAccessBreakdown()
  try:
    breakdown.ParseFromString(blob)
  except message.DecodeError:
    return None
  return sum(
      int(entry.bytes_accessed)
      for entry in breakdown.memory_accessed
      if entry.memory_space == op_metrics_pb2.MEMORY_SPACE_HBM
  )


def resolve_event_hbm_bytes(
    blob: XStatValue, event_name: str, hlo_category: str
) -> int | None:
  """Decodes one TPU event's HBM breakdown bytes, or None when excluded.

  Returns None when `blob` is not a non-empty `bytes` value, when decoding
  fails, or when the event is a custom call with an identified 2D-matmul or
  4D-MHA shape cost.

  Args:
    blob: Decoded `memory_access_breakdown` stat value (raw bytes when set).
    event_name: Raw event-metadata name (HLO instruction text).
    hlo_category: Resolved `hlo_category` stat string, or empty when absent.

  Returns:
    Total HBM bytes (may be 0 for non-HBM-only breakdowns), or None.
  """
  if not isinstance(blob, bytes) or not blob:
    return None
  if hlo_category == "custom-call" or "custom-call" in event_name:
    opcode = parse_hlo_opcode(event_name) or hlo_category
    is_custom_call = opcode == "custom-call" or hlo_category == "custom-call"
    if has_shape_derived_custom_call_cost(
        event_name, is_custom_call=is_custom_call
    ):
      return None
  return decode_hbm_breakdown_bytes(blob)
