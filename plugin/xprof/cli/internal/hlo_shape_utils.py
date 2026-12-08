"""Utilities for deriving FLOPs and bytes from HLO shape expressions."""

import json
import math
import re
from typing import Any

# Element byte widths for XLA primitive types.
DTYPE_BYTES: dict[str, int | float] = {
    "pred": 1,
    "s1": 0.125,
    "u1": 0.125,
    "s2": 0.25,
    "u2": 0.25,
    "s4": 0.5,
    "u4": 0.5,
    "f4e2m1fn": 0.5,
    "f6e3m2fn": 0.75,
    "f6e2m3fn": 0.75,
    "s8": 1,
    "u8": 1,
    "f8e4m3": 1,
    "f8e3m4": 1,
    "f8e8m0fnu": 1,
    "f8e4m3fn": 1,
    "f8e4m3b11fnuz": 1,
    "f8e4m3fnuz": 1,
    "f8e5m2": 1,
    "f8e5m2fnuz": 1,
    "f8e5m3fnu": 1,
    "bf16": 2,
    "f16": 2,
    "s16": 2,
    "u16": 2,
    "f32": 4,
    "s32": 4,
    "u32": 4,
    "f64": 8,
    "c64": 8,
    "s64": 8,
    "u64": 8,
    "c128": 16,
    "buffer": 0,
}

_CUSTOM_CALL_TARGET_RE = re.compile(
    r'custom_call_target="([^"]*)"', re.IGNORECASE
)

_ANNOTATION_TARGETS = (
    "analyzelayout",
    "allocatebuffer",
    "sharding",
    "spmd",
    "x64combine",
    "x64split",
    "pinned_host",
    "annotate",
    "device_barrier",
)

_ATTENTION_HINTS = (
    "attention",
    "splash",
    "flash",
    "sdpa",
    "mha",
    "gqa",
    "paged",
    "qk",
    "softmax",
)

# Matches shapes like "bf16[4,4096,2048]" or "f32[1024,1024]{1,0}".
TENSOR_SHAPE_RE = re.compile(
    r"\b([a-z][a-z0-9_]*)\[([0-9,\s]+)\]", re.IGNORECASE
)
_TENSOR_SHAPE_RE = TENSOR_SHAPE_RE

# Matches the 'ROOT' and '%name =' prefixes of an HLO instruction, e.g.
# 'ROOT %add.1 ='. Both are optional.
_HLO_LHS_RE = re.compile(
    r"\s*(?:ROOT\s+)?(?:%?[\w.\-]+\s*=)?", re.IGNORECASE
)


def _split_at_operand_list(expression: str) -> tuple[str, str]:
  """Splits an HLO instruction into its header and its operand list.

  Drops a leading 'ROOT' and '%name =' and splits at the '(' that opens the
  operand list. Parentheses in a leading tuple or buffer output shape, such as
  '(f32[8], s32[])' or 'b(f32[8])', and inside layout braces, such as
  '{1,0:T(8,128)}', are skipped.

  Args:
    expression: The HLO instruction text.

  Returns:
    A (header, operands) tuple, such as ('f32[8]{0} custom-call',
    '(f32[8]{0} %p0)'). If there is no operand list, operands is empty.
  """
  lhs = _HLO_LHS_RE.match(expression)
  rhs = (expression[lhs.end() :] if lhs else expression).strip()
  # A tuple output shape opens with '(' and a buffer output shape with 'b('.
  shape_paren_idx = 1 if rhs.startswith("b(") else 0
  depth = 0
  for idx, ch in enumerate(rhs):
    if ch == "(" and depth == 0 and idx > shape_paren_idx:
      return rhs[:idx], rhs[idx:]
    if ch in "({":
      depth += 1
    elif ch in ")}":
      depth -= 1
  return rhs, ""


def parse_hlo_tensor_shapes(
    expression: str,
) -> tuple[tuple[str, list[int]] | None, list[tuple[str, list[int]]]]:
  """Extracts output shape and operand shapes from an HLO instruction string.

  Args:
    expression: The HLO instruction text (e.g., '%custom-call.1 =
      bf16[4,4096,4096] custom-call(bf16[4,4096,2048] %p0, bf16[2048,4096]
      %p1)').

  Returns:
    A tuple of (output_shape, operand_shapes), where each shape is a tuple of
    (dtype_str, dims_list). Returns (None, []) if no shapes can be parsed.
  """
  if not expression:
    return None, []

  header_part, operands_part = _split_at_operand_list(expression)
  if not operands_part:
    return None, []

  out_matches = _TENSOR_SHAPE_RE.findall(header_part)
  output_shape: tuple[str, list[int]] | None = None
  if out_matches:
    if len(out_matches) == 1:
      out_dtype, out_dims_str = out_matches[0]
      out_dims = [
          int(d.strip()) for d in out_dims_str.split(",") if d.strip().isdigit()
      ]
      output_shape = (out_dtype.lower(), out_dims)
    else:
      parsed_outs: list[tuple[str, list[int]]] = []
      for dt, dims_str in out_matches:
        dims = [
            int(d.strip()) for d in dims_str.split(",") if d.strip().isdigit()
        ]
        if dims:
          parsed_outs.append((dt.lower(), dims))
      if parsed_outs:
        output_shape = max(
            parsed_outs, key=lambda item: (len(item[1]), math.prod(item[1]))
        )

  operand_shapes: list[tuple[str, list[int]]] = []
  for dt, dims_str in _TENSOR_SHAPE_RE.findall(operands_part):
    dims = [int(d.strip()) for d in dims_str.split(",") if d.strip().isdigit()]
    if dims:
      operand_shapes.append((dt.lower(), dims))

  return output_shape, operand_shapes


def _try_match_contraction(
    out_dims: list[int],
    dims_a: list[int],
    dims_b: list[int],
) -> int | None:
  """Returns contraction dimension K if dims_a and dims_b form a matmul."""
  if len(out_dims) < 2 or len(dims_a) < 2 or len(dims_b) < 2:
    return None

  m_out, n_out = out_dims[-2], out_dims[-1]
  a_last2 = dims_a[-2:]
  b_last2 = dims_b[-2:]

  # Standard ordering: A has m_out, B has n_out
  if m_out in a_last2 and n_out in b_last2:
    k_a = a_last2[1] if a_last2[0] == m_out else a_last2[0]
    k_b = b_last2[0] if b_last2[1] == n_out else b_last2[1]
    if k_a == k_b and k_a > 0:
      return k_a

  # Transposed ordering: A has n_out, B has m_out
  if n_out in a_last2 and m_out in b_last2:
    k_a = a_last2[1] if a_last2[0] == n_out else a_last2[0]
    k_b = b_last2[0] if b_last2[1] == m_out else b_last2[1]
    if k_a == k_b and k_a > 0:
      return k_a

  return None


try_match_contraction = _try_match_contraction


def _try_parse_cost_estimate(
    expression: str,
) -> tuple[float, float] | None:
  """Extracts (flops, bytes_accessed) from backend_config cost_estimate JSON."""
  if not expression or "cost_estimate" not in expression:
    return None
  m = re.search(
      r'"cost_estimate"\s*:\s*(\{[^{}]*\})',
      expression,
  )
  if not m:
    return None
  try:
    est = json.loads(m.group(1))
    if isinstance(est, dict):
      flops = float(est.get("flops", 0.0) or 0.0)
      bytes_acc = float(est.get("bytes_accessed", 0.0) or 0.0)
      if flops > 0.0 or bytes_acc > 0.0:
        return flops, bytes_acc
  except (ValueError, TypeError):
    pass
  return None


def is_custom_call_op(
    op_name: str,
    op_category: str = "",
    expr: str = "",
) -> bool:
  """Returns True if an op name, category, or expression is a custom call.

  Args:
    op_name: The HLO operation name (e.g. '%custom-call.1').
    op_category: The HLO category string (e.g. 'custom-call').
    expr: The HLO expression string.

  Returns:
    True when the operation matches a custom-call name, category, or
    expression opcode/target.
  """
  cat_lower = (op_category or "").lower()
  name_lower = (op_name or "").lower()
  expr_lower = (expr or "").lower()
  header_lower, _ = _split_at_operand_list(expr_lower)
  return (
      "custom-call" in cat_lower
      or "custom_call" in cat_lower
      or "custom-call" in name_lower
      or "custom_call" in name_lower
      or "custom-call" in header_lower
      or "custom_call" in header_lower
      or "custom_call_target" in expr_lower
  )


def derive_custom_call_flops_and_bytes(
    expression: str,
    category: str = "",
    name: str = "",
) -> tuple[float | None, float | None, str]:
  """Derives FLOPs and bytes accessed from tensor shapes for custom calls.

  For custom-call contraction/matmul operations (e.g. Pallas or Mosaic kernels),
  XLA's static cost model emits 0 FLOPs. This function parses the instruction's
  output and operand tensor shapes and derives 2 * B * M * N * K FLOPs and total
  tensor bytes accessed when the shapes match a matrix contraction.

  Args:
    expression: The HLO expression string containing tensor shapes.
    category: The HLO category string (e.g. 'custom-call').
    name: The HLO operation name (e.g. '%custom-call.1').

  Returns:
    A tuple of (flops, bytes_accessed, provenance), where provenance is one of:
      - 'derived_from_shapes': Successfully derived contraction FLOPs/bytes.
      - 'opaque_custom_call': Operation is a custom call with unresolvable
        FLOPs.
      - 'xla_cost_model': Standard XLA operation, compiler annotation custom
        call, or custom call with an explicit backend cost_estimate.
  """
  if not is_custom_call_op(name, category, expression):
    return None, None, "xla_cost_model"
  name_lower = (name or "").lower()
  expr_lower = (expression or "").lower()

  target_match = _CUSTOM_CALL_TARGET_RE.search(expression or "")
  target_lower = target_match.group(1).lower() if target_match else ""
  if any(
      tok in target_lower or tok in name_lower for tok in _ANNOTATION_TARGETS
  ):
    return 0.0, 0.0, "xla_cost_model"

  est = _try_parse_cost_estimate(expression)
  if est is not None:
    return est[0], est[1], "xla_cost_model"

  output_shape, operand_shapes = parse_hlo_tensor_shapes(expression)
  tensor_operands = [op for op in operand_shapes if len(op[1]) >= 2]
  if output_shape is None and len(tensor_operands) >= 3:
    # Pallas/TPU custom-calls returning c64[]/token[] pass output via out_ref;
    # slice out_ref off tensor_operands so it is not reused as an input operand!
    output_shape = tensor_operands[-1]
    tensor_operands = tensor_operands[:-1]

  if output_shape is not None and len(tensor_operands) >= 2:
    _, out_dims = output_shape
    if len(out_dims) >= 2:
      # 1. Check pairs of 2D+ tensor operands for 2*B*M*N*K contraction
      max_check = min(len(tensor_operands), 10)
      for i in range(max_check):
        for j in range(i + 1, max_check):
          _, dims_a = tensor_operands[i]
          _, dims_b = tensor_operands[j]
          k_dim = _try_match_contraction(out_dims, dims_a, dims_b)
          if k_dim is not None:
            batch_elems = math.prod(out_dims[:-2]) if len(out_dims) > 2 else 1
            m_out, n_out = out_dims[-2], out_dims[-1]
            flops = float(2 * batch_elems * m_out * n_out * k_dim)

            all_shapes = [output_shape, tensor_operands[i], tensor_operands[j]]
            total_bytes = 0.0
            for dt, dims in all_shapes:
              elem_bytes = DTYPE_BYTES.get(dt, 2)
              total_bytes += float(elem_bytes * math.prod(dims))
            return flops, total_bytes, "derived_from_shapes"

      # 2. Check 3-operand Flash/Splash/Paged Attention contraction (Q, K, V)
      has_attention_hint = any(
          tok in expr_lower or tok in name_lower for tok in _ATTENTION_HINTS
      )
      if has_attention_hint and len(tensor_operands) >= 3:
        s_q, d_out = out_dims[-2], out_dims[-1]
        for i in range(max_check):
          _, dims_q = tensor_operands[i]
          if dims_q[-2:] != [s_q, d_out]:
            continue
          for j in range(max_check):
            if j == i:
              continue
            _, dims_k = tensor_operands[j]
            if dims_k[-1] != d_out:
              continue
            s_kv = dims_k[-2]
            for m in range(max_check):
              if m in (i, j):
                continue
              _, dims_v = tensor_operands[m]
              if dims_v[-2:] == [s_kv, d_out]:
                batch_elems = (
                    math.prod(out_dims[:-2]) if len(out_dims) > 2 else 1
                )
                flops = float(4 * batch_elems * s_q * s_kv * d_out)
                all_shapes = [
                    output_shape,
                    tensor_operands[i],
                    tensor_operands[j],
                    tensor_operands[m],
                ]
                total_bytes = 0.0
                for dt, dims in all_shapes:
                  elem_bytes = DTYPE_BYTES.get(dt, 2)
                  total_bytes += float(elem_bytes * math.prod(dims))
                return flops, total_bytes, "derived_from_shapes"

  return None, None, "opaque_custom_call"


def extract_expressions_from_op_profile_node(
    node: Any, expressions_by_name: dict[str, str]
) -> None:
  """Recursively populates op name -> HLO expression map from an op_profile."""
  if hasattr(node, "name") and node.name:
    if hasattr(node, "xla") and getattr(node.xla, "expression", ""):
      expr = node.xla.expression
      expressions_by_name[node.name] = expr
      expressions_by_name[node.name.lstrip("%")] = expr
  if hasattr(node, "children"):
    for child in node.children:
      extract_expressions_from_op_profile_node(child, expressions_by_name)
