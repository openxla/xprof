"""Semantic 12-category classification and rollup for TPU and GPU XLA ops.

Assigns each positive-duration XLA Ops event on every device plane to the
first matching category in CATEGORIES. Covers XLA TPU (HLO opcodes, fused
computations, Pallas custom calls, and op_name scopes) and XLA GPU (cuBLAS,
cuDNN, Triton, NCCL, and kernel-name fallbacks for unattributed kernels).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import re
import statistics
import types
from typing import Any, TypedDict

from xprof.cli.internal import hlo_op_loader

NO_BUSY_TIME_REASON = "no_busy_time: no XLA Ops event has positive self time"

# Ordered list of the 12 semantic buckets, checked from first to last.
CATEGORIES: tuple[str, ...] = (
    "collective",
    "attention",
    "moe_grouped_matmul",
    "matmul_conv",
    "norm",
    "reduction",
    "gather_scatter",
    "sort_topk",
    "copy_transpose",
    "elementwise",
    "custom_other",
    "other",
)

# Fixed vocabulary of the 6 legacy coarse op categories.
COARSE_CATEGORY_VOCABULARY: tuple[str, ...] = (
    "collective",
    "matmul/convolution fusion",
    "loop fusion",
    "custom call",
    "copy/transpose",
    "other",
)

# Canonical mapping from each semantic category to COARSE_CATEGORY_VOCABULARY.
COARSE_CATEGORY_MAP: Mapping[str, str] = types.MappingProxyType({
    "collective": "collective",
    "attention": "custom call",
    "moe_grouped_matmul": "matmul/convolution fusion",
    "matmul_conv": "matmul/convolution fusion",
    "norm": "loop fusion",
    "reduction": "loop fusion",
    "gather_scatter": "loop fusion",
    "sort_topk": "other",
    "copy_transpose": "copy/transpose",
    "elementwise": "loop fusion",
    "custom_other": "custom call",
    "other": "other",
})

CATEGORY_STATS = frozenset({
    "hlo_category",
    "offload_type",
    "program_id",
    "tf_op",
})

_COMM_OPCODES = (
    hlo_op_loader.SYNC_COLLECTIVES
    | hlo_op_loader.ASYNC_COLLECTIVE_START
    | hlo_op_loader.ASYNC_COLLECTIVE_DONE
)
_COMM_CALL_TARGETS = frozenset({"AsyncCollectiveStart", "AsyncCollectiveDone"})
_CUBLAS_GROUPED_GEMM_TARGET = "__cublas$lt$groupedMatmul"
_MATMUL_AND_CONV_OPCODES = frozenset(
    {"dot", "dot-general", "scaled-dot", "convolution"}
)
_GEMM_CONV_CALL_TARGETS = frozenset({
    "__cublas$gemm",
    "__cublas$lt$matmul",
    "__cublas$lt$matmul$f8",
    "__cublas$lt$matmul$mx",
    "__cudnn$convForward",
    "__cudnn$convForwardGraph",
    "__cudnn$convBackwardInput",
    "__cudnn$convBackwardFilter",
    "__cudnn$convBiasActivationForward",
    "__cudnn$blockScaledDot",
})
_TRITON_GEMM_BACKENDS = frozenset({
    "__triton_gemm",
    "__triton_nested_gemm_fusion",
})
_GEMM_CONV_HLO_LABELS = frozenset({
    "convolution",
    "convolution fusion",
    "dot",
    "dot fusion",
})
_BATCH_NORM_OPCODES = frozenset({
    "batch-norm-grad",
    "batch-norm-inference",
    "batch-norm-training",
})
_NORM_CALL_TARGET = "__cudnn$norm"
_REDUCE_FAMILY_OPCODES = frozenset({"reduce", "reduce-window"})
_INDEXING_OPCODES = frozenset({
    "dynamic-slice",
    "dynamic-update-slice",
    "gather",
    "scatter",
    "select-and-scatter",
})
_ORDERING_OPCODES = frozenset({"sort", "topk"})
_LAYOUT_MOVE_OPCODES = frozenset({
    "bitcast",
    "bitcast-convert",
    "concat",
    "concatenate",
    "copy",
    "copy-done",
    "copy-start",
    "reshape",
    "slice",
    "transpose",
})
_LAYOUT_MOVE_HLO_LABELS = frozenset(
    {"copy-done", "copy-start", "data formatting"}
)
_POINTWISE_OPCODES = frozenset({
    "abs",
    "acos",
    "acosh",
    "add",
    "and",
    "asin",
    "asinh",
    "atan2",
    "atanh",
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
_OTHER_CUSTOM_BACKENDS = frozenset({"__cudnn$fusion", "__custom_fusion"})
_POINTWISE_FUSION_KINDS = frozenset({"kInput", "kLoop"})
_COARSE_COLLECTIVE_CATEGORIES = frozenset({
    "all-reduce",
    "all-gather",
    "all-to-all",
    "collective-permute-done",
    "collective-permute-start",
})
_COARSE_COPY_OPCODES = frozenset({
    "copy",
    "copy-start",
    "copy-done",
    "transpose",
    "reshape",
    "bitcast",
    "slice",
    "concat",
})

_CUSTOM_CALL_TARGET_PATTERN = re.compile(
    r'custom_call_target="(?P<target>[^"]+)"'
)
_FUSION_KIND_PATTERN = re.compile(r"kind=(?P<kind>[a-zA-Z0-9_]+)")
_ATTENTION_KERNEL_PATTERN = re.compile(
    r"flash_?(?:attn|attention|decod)"
    r"|splash_?(?:attn|attention|mha)"
    r"|paged_?(?:attn|attention)"
    r"|ragged_?(?:paged_?)?(?:attn|attention)"
    r"|dot_product_attention"
    r"|fmha"
    r"|(?:^|[^a-z])sdpa(?:$|[^a-z])"
    r"|^rpa[dm]?(?:[-_.]|$)",
    re.IGNORECASE,
)
_ATTENTION_SCOPE_PATTERN = re.compile(
    r"(?:^|[/\s(])_?(?:dot_product_|scaled_dot_product_|flash_|splash_"
    r"|paged_|ragged_|ragged_paged_|self_|cross_|multi_?head_)?attention"
    r"(?:$|[/\s):])",
    re.IGNORECASE,
)
_GROUPED_GEMM_KERNEL_PATTERN = re.compile(
    r"ragged[_-]dot|grouped[_-](?:matmul|gemm)"
    r"|(?:^|[^a-z])[dt]?gmm(?:$|[^a-z])|megablox|megablocks",
    re.IGNORECASE,
)
_GROUPED_GEMM_SCOPE_PATTERN = re.compile(
    r"(?:^|[/\s(])_?(?:ragged_dot|grouped_matmul|grouped_gemm|t?gmm)"
    r"(?:$|[/\s):])",
    re.IGNORECASE,
)
_GEMM_CONV_NAME_PATTERN = re.compile(r"conv|dot|matmul", re.IGNORECASE)
# Reject a following ASCII letter so model names like 'gemma' stay excluded.
_UNATTRIBUTED_GEMM_PATTERN = re.compile(
    r"gemm(?:$|[^a-z])|cublas", re.IGNORECASE
)
_NORMALIZATION_SCOPE_PATTERN = re.compile(
    r"(?:^|[/\s(])_?(?:[a-z0-9_]*_)?"
    r"(?:rms_?norm|layer_?norm|group_?norm|batch_?norm|norm)"
    r"(?:_\d+)?(?:$|[/\s):])",
    re.IGNORECASE,
)
_TOPK_NAME_PATTERN = re.compile(
    r"(?:^|[^a-z])top_?k(?:$|[^a-z])", re.IGNORECASE
)


class CategoryRow(TypedDict):
  """Self-time and count summary for a single semantic bucket."""

  category: str
  coarse_category: str
  event_count: int
  fraction: float | None
  instruction_count: int
  self_time_ms: float


class CoarseCategoryRow(TypedDict):
  """Aggregated metrics for one legacy coarse category."""

  category: str
  event_count: int
  fraction: float | None
  self_time_ms: float


@dataclasses.dataclass(frozen=True, kw_only=True)
class OpFeatures:
  """Extracted attributes inspected by the semantic category rules.

  Attributes:
    instruction_name: Resolved HLO instruction label, or the GPU kernel name.
    opcode: Parsed event-text opcode, else the proto opcode, or empty string.
    hlo_category: Value of the event hlo_category stat, or empty string.
    op_name: Cleaned scope string from HLO metadata or tf_op, or empty string.
    custom_call_target: Target name of a custom call, or empty string.
    fusion_kind: Fusion kind tag from the proto or event text, or empty string.
    backend_fusion_kind: Kind field from GPU fusion_backend_config JSON, or
      empty string.
    fused_root_opcode: Opcode of the fused computation root, or empty string.
    fused_opcodes: Set of opcodes found across the fused body and nested call or
      fusion computations.
    fused_custom_call_targets: Non-empty custom-call targets found inside the
      fused computation tree.
    kernel_name: Unmodified GPU stream kernel name, or empty string on TPU.
    is_hlo_collective: Whether collective_kind matched the event.
    has_proto: True when an HloInstructionProto matched this event.
  """

  instruction_name: str = ""
  opcode: str = ""
  hlo_category: str = ""
  op_name: str = ""
  custom_call_target: str = ""
  fusion_kind: str = ""
  backend_fusion_kind: str = ""
  fused_root_opcode: str = ""
  fused_opcodes: frozenset[str] = frozenset()
  fused_custom_call_targets: frozenset[str] = frozenset()
  kernel_name: str = ""
  is_hlo_collective: bool = False
  has_proto: bool = False

  @property
  def is_custom_call(self) -> bool:
    """True when the opcode, target, or hlo_category marks a custom call."""
    return (
        self.opcode == "custom-call"
        or bool(self.custom_call_target)
        or self.hlo_category == "custom-call"
    )

  @property
  def is_unattributed_gpu(self) -> bool:
    """True for a GPU stream kernel that lacks both a proto and an opcode."""
    return not self.has_proto and not self.opcode and bool(self.kernel_name)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ClassifiedEvent:
  """Per-event semantic classification result.

  Attributes:
    category: Matched semantic category from CATEGORIES.
    coarse_category: Direct legacy coarse category of the event.
    op_key: Grouping key (kernel name for unattributed GPU, else instruction).
    features: Extracted OpFeatures used for classification.
  """

  category: str
  coarse_category: str
  op_key: str
  features: OpFeatures


def _match_collective(features: OpFeatures) -> bool:
  """Returns True when `features` belongs to the collective bucket."""
  # A TPU kOutput convolution fusion can embed an overlapped collective such as
  # all-gather. Leave fusions that carry matmul, conv, or ragged-dot compute to
  # the later MoE and matmul_conv rules.
  contains_matmul = (
      bool(features.fused_opcodes & _MATMUL_AND_CONV_OPCODES)
      or "ragged-dot" in features.fused_opcodes
      or features.hlo_category in _GEMM_CONV_HLO_LABELS
  )
  pure_fused_comm = not contains_matmul and (
      bool(features.fused_custom_call_targets & _COMM_CALL_TARGETS)
      or bool(features.fused_opcodes & _COMM_OPCODES)
  )
  return (
      features.is_hlo_collective
      or features.opcode in _COMM_OPCODES
      or features.hlo_category in _COMM_OPCODES
      or features.custom_call_target in _COMM_CALL_TARGETS
      or pure_fused_comm
      or features.backend_fusion_kind == "__triton_collective"
      or features.instruction_name.startswith("async-collective-")
      or "nccl" in features.kernel_name.lower()
      or (
          features.is_unattributed_gpu
          and hlo_op_loader.is_collective_name(features.instruction_name)
      )
  )


def _kernel_or_target_matches(
    features: OpFeatures, pattern: re.Pattern[str]
) -> bool:
  if features.is_custom_call and (
      pattern.search(features.custom_call_target)
      or pattern.search(features.instruction_name)
  ):
    return True
  return features.is_unattributed_gpu and bool(
      pattern.search(features.kernel_name)
  )


def _match_attention(features: OpFeatures) -> bool:
  return (
      features.custom_call_target.startswith("__cudnn$fmha")
      or any(
          target.startswith("__cudnn$fmha")
          for target in features.fused_custom_call_targets
      )
      or _kernel_or_target_matches(features, _ATTENTION_KERNEL_PATTERN)
      or bool(_ATTENTION_SCOPE_PATTERN.search(features.op_name))
  )


def _match_moe_grouped_matmul(features: OpFeatures) -> bool:
  return (
      features.opcode == "ragged-dot"
      or "ragged-dot" in features.fused_opcodes
      or features.custom_call_target == _CUBLAS_GROUPED_GEMM_TARGET
      or _CUBLAS_GROUPED_GEMM_TARGET in features.fused_custom_call_targets
      or _kernel_or_target_matches(features, _GROUPED_GEMM_KERNEL_PATTERN)
      or bool(_GROUPED_GEMM_SCOPE_PATTERN.search(features.op_name))
  )


def _match_matmul_conv(features: OpFeatures) -> bool:
  """Returns True when `features` belongs to the matmul_conv bucket."""
  if (
      features.opcode in _MATMUL_AND_CONV_OPCODES
      or features.custom_call_target in _GEMM_CONV_CALL_TARGETS
      or features.fused_custom_call_targets & _GEMM_CONV_CALL_TARGETS
      or features.backend_fusion_kind in _TRITON_GEMM_BACKENDS
      or features.fused_opcodes & _MATMUL_AND_CONV_OPCODES
      or features.hlo_category in _GEMM_CONV_HLO_LABELS
  ):
    return True
  if (
      features.opcode == "fusion"
      and not features.has_proto
      and not features.hlo_category
      and not features.fusion_kind
  ):
    return bool(_GEMM_CONV_NAME_PATTERN.search(features.instruction_name))
  return features.is_unattributed_gpu and bool(
      _UNATTRIBUTED_GEMM_PATTERN.search(features.kernel_name)
  )


def _match_norm(features: OpFeatures) -> bool:
  return (
      features.opcode in _BATCH_NORM_OPCODES
      or features.custom_call_target == _NORM_CALL_TARGET
      or _NORM_CALL_TARGET in features.fused_custom_call_targets
      or bool(_NORMALIZATION_SCOPE_PATTERN.search(features.op_name))
      or (
          features.opcode == "fusion"
          and bool(features.fused_opcodes & _REDUCE_FAMILY_OPCODES)
          and "rsqrt" in features.fused_opcodes
      )
  )


def _match_reduction(features: OpFeatures) -> bool:
  return (
      features.opcode in _REDUCE_FAMILY_OPCODES
      or (
          features.opcode == "fusion"
          and bool(features.fused_opcodes & _REDUCE_FAMILY_OPCODES)
      )
      or (
          not features.has_proto
          and features.hlo_category in _REDUCE_FAMILY_OPCODES
      )
  )


def _match_gather_scatter(features: OpFeatures) -> bool:
  return (
      features.opcode in _INDEXING_OPCODES
      or (
          features.opcode == "fusion"
          and bool(features.fused_opcodes & _INDEXING_OPCODES)
      )
      or (not features.has_proto and features.hlo_category in _INDEXING_OPCODES)
  )


def _match_sort_topk(features: OpFeatures) -> bool:
  if features.opcode in _ORDERING_OPCODES:
    return True
  if features.opcode == "fusion" and features.fused_opcodes & _ORDERING_OPCODES:
    return True
  if features.is_custom_call and (
      _TOPK_NAME_PATTERN.search(features.custom_call_target)
      or _TOPK_NAME_PATTERN.search(features.instruction_name)
  ):
    return True
  return not features.has_proto and features.hlo_category in _ORDERING_OPCODES


def _match_copy_transpose(features: OpFeatures) -> bool:
  if (
      features.opcode in _LAYOUT_MOVE_OPCODES
      or features.hlo_category in _LAYOUT_MOVE_HLO_LABELS
  ):
    return True
  return (
      features.opcode == "fusion"
      and features.fused_root_opcode in _LAYOUT_MOVE_OPCODES
      and not (features.fused_opcodes & _POINTWISE_OPCODES)
  )


def _match_elementwise(features: OpFeatures) -> bool:
  if (
      features.opcode in _POINTWISE_OPCODES
      or features.hlo_category == "non-fusion elementwise"
  ):
    return True
  return features.opcode == "fusion" and (
      features.fusion_kind in _POINTWISE_FUSION_KINDS
      or features.hlo_category == "loop fusion"
      or features.backend_fusion_kind == "__triton"
  )


def _match_custom_other(features: OpFeatures) -> bool:
  return features.is_custom_call or (
      features.opcode == "fusion"
      and features.fusion_kind == "kCustom"
      and features.backend_fusion_kind in _OTHER_CUSTOM_BACKENDS
  )


_CATEGORY_MATCHERS: tuple[tuple[str, Callable[[OpFeatures], bool]], ...] = (
    ("collective", _match_collective),
    ("attention", _match_attention),
    ("moe_grouped_matmul", _match_moe_grouped_matmul),
    ("matmul_conv", _match_matmul_conv),
    ("norm", _match_norm),
    ("reduction", _match_reduction),
    ("gather_scatter", _match_gather_scatter),
    ("sort_topk", _match_sort_topk),
    ("copy_transpose", _match_copy_transpose),
    ("elementwise", _match_elementwise),
    ("custom_other", _match_custom_other),
)


def classify_op(features: OpFeatures) -> str:
  """Returns the first semantic bucket matching `features`, or 'other'."""
  for bucket, matcher in _CATEGORY_MATCHERS:
    if matcher(features):
      return bucket
  return "other"


def build_features(
    event: hlo_op_loader.OpEvent,
    inst_name: str,
    info: hlo_op_loader.HloInstructionInfo | None,
) -> OpFeatures:
  """Builds OpFeatures for one XLA Ops event and its optional HLO metadata.

  Args:
    event: Decoded XLA Ops event with stats.
    inst_name: Canonical instruction name from hlo_op_loader.instruction_name.
    info: Resolved HloInstructionInfo, or None to fall back to event text and
      stats.

  Returns:
    The OpFeatures ready for classify_op.
  """
  stats = event.stats
  text_opcode = hlo_op_loader.parse_hlo_opcode(event.name)
  opcode = text_opcode or (info.opcode if info is not None else "")
  cc_target = info.custom_call_target if info is not None else ""
  if not cc_target:
    target_match = _CUSTOM_CALL_TARGET_PATTERN.search(event.name)
    cc_target = target_match.group("target") if target_match is not None else ""
  fusion_kind = info.fusion_kind if info is not None else ""
  if not fusion_kind and opcode == "fusion":
    kind_match = _FUSION_KIND_PATTERN.search(event.name)
    fusion_kind = kind_match.group("kind") if kind_match is not None else ""
  op_name = info.op_name if (info is not None and info.op_name) else ""
  if not op_name:
    op_name = hlo_op_loader.clean_op_name(str(stats.get("tf_op") or ""))
  return OpFeatures(
      instruction_name=inst_name,
      opcode=opcode,
      hlo_category=str(stats.get("hlo_category") or ""),
      op_name=op_name,
      custom_call_target=cc_target,
      fusion_kind=fusion_kind,
      backend_fusion_kind=info.backend_fusion_kind if info is not None else "",
      fused_root_opcode=info.fused_root_opcode if info is not None else "",
      fused_opcodes=info.fused_opcodes if info is not None else frozenset(),
      fused_custom_call_targets=(
          info.fused_custom_call_targets if info is not None else frozenset()
      ),
      kernel_name=event.kernel,
      is_hlo_collective=hlo_op_loader.collective_kind(event) is not None,
      has_proto=info is not None,
  )


def event_op_key(features: OpFeatures) -> str:
  """Returns the grouping key: kernel name when unattributed, else op name."""
  if features.is_unattributed_gpu:
    return features.kernel_name
  return features.instruction_name


def _coarse_fusion_family(inst_name: str, event_name: str, hlo_cat: str) -> str:
  """Returns the legacy coarse fusion family for a fusion event."""
  if hlo_cat in ("convolution fusion", "loop fusion", "custom fusion"):
    return hlo_cat
  kind_match = _FUSION_KIND_PATTERN.search(event_name)
  if kind_match is not None:
    kind = kind_match.group("kind")
    if kind in ("kLoop", "kOutput", "kInput"):
      return "loop fusion"
    if kind == "kCustom":
      return "custom fusion"
  lower = inst_name.lower()
  if any(word in lower for word in ("conv", "dot", "matmul")):
    return "convolution fusion"
  return "loop fusion"


def coarse_category(
    event: hlo_op_loader.OpEvent,
    *,
    inst_name: str | None = None,
    text_opcode: str | None = None,
) -> str:
  """Returns the direct legacy 6-category label for one XLA Ops event.

  Args:
    event: Decoded XLA Ops event with stats.
    inst_name: Canonical instruction name, or None to derive it from `event`.
    text_opcode: Opcode parsed from event.name, or None to parse it.

  Returns:
    One label from COARSE_CATEGORY_VOCABULARY.
  """
  name = (
      inst_name
      if inst_name is not None
      else hlo_op_loader.instruction_name(event)
  )
  opcode = (
      text_opcode
      if text_opcode is not None
      else hlo_op_loader.parse_hlo_opcode(event.name)
  )
  raw_cat = event.stats.get("hlo_category", "")
  hlo_cat = raw_cat if isinstance(raw_cat, str) else ""
  if (
      hlo_op_loader.collective_kind(event) is not None
      or opcode in hlo_op_loader.SYNC_COLLECTIVES
      or opcode.startswith("all-")
      or "collective" in opcode
      or hlo_cat in _COARSE_COLLECTIVE_CATEGORIES
  ):
    return "collective"
  if (
      opcode == "custom-call"
      or _CUSTOM_CALL_TARGET_PATTERN.search(event.name) is not None
      or hlo_cat == "custom-call"
  ):
    return "custom call"
  if opcode == "fusion":
    family = _coarse_fusion_family(name, event.name, hlo_cat)
    if family == "convolution fusion":
      return "matmul/convolution fusion"
    if family == "loop fusion":
      return "loop fusion"
    return "other"
  if opcode in _COARSE_COPY_OPCODES or hlo_cat in _LAYOUT_MOVE_HLO_LABELS:
    return "copy/transpose"
  return "other"


def classify_event(
    event: hlo_op_loader.OpEvent,
    *,
    program: str,
    program_id: str | None,
    index: hlo_op_loader.HloIndex,
) -> ClassifiedEvent:
  """Classifies one XLA Ops event using its resolved program and HLO index.

  Args:
    event: Decoded XLA Ops event with CATEGORY_STATS populated.
    program: Bare module name, or 'unknown'.
    program_id: Decimal program identifier, or None if unavailable.
    index: HloIndex built from the session's HloProto messages.

  Returns:
    A ClassifiedEvent with semantic category, coarse category, op_key, and
    features.
  """
  inst_name = hlo_op_loader.instruction_name(event)
  info = index.lookup(program_id, program, inst_name)
  features = build_features(event, inst_name, info)
  return ClassifiedEvent(
      category=classify_op(features),
      coarse_category=coarse_category(event, inst_name=inst_name),
      op_key=event_op_key(features),
      features=features,
  )


@dataclasses.dataclass
class _BucketTotals:
  """Mutable self-time and count totals summed over all device planes."""

  semantic_ps: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  semantic_events: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  semantic_ops: dict[str, set[tuple[str | None, str]]] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(set)
  )
  legacy_ps: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  legacy_events: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  core_ps: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
  # Plain scalar keys and labels only, so no XSpace or submessage stays alive.
  label_memo: dict[tuple[Any, ...], tuple[str, str, str]] = dataclasses.field(
      default_factory=dict
  )


def _fold_device_plane(
    plane: Any,
    index: hlo_op_loader.HloIndex,
    gpu_table: hlo_op_loader.GpuInstructionTable | None,
    totals: _BucketTotals,
) -> dict[str, int]:
  """Adds one device plane's XLA Ops into `totals` and returns its buckets."""
  core_buckets = dict.fromkeys(CATEGORIES, 0)
  events = hlo_op_loader.load_positive_op_events(
      plane, CATEGORY_STATS, gpu_table=gpu_table
  )
  self_times = hlo_op_loader.compute_self_times(events)
  gpu_ops = (
      events if hlo_op_loader.first_line(plane, "XLA Ops") is None else None
  )
  finder = hlo_op_loader.ModuleFinder(
      hlo_op_loader.load_module_events(plane, gpu_ops=gpu_ops)
  )
  memo = totals.label_memo
  for event, self_ps in zip(events, self_times, strict=True):
    program, pid_text = hlo_op_loader.resolve_event_program(event, finder)
    stats = event.stats
    memo_key = (
        pid_text,
        program,
        event.name,
        event.display_name,
        event.kernel,
        stats.get("hlo_category"),
        stats.get("offload_type"),
        stats.get("tf_op"),
    )
    resolved = memo.get(memo_key)
    if resolved is None:
      classified = classify_event(
          event, program=program, program_id=pid_text, index=index
      )
      resolved = (
          classified.category,
          classified.coarse_category,
          classified.op_key,
      )
      memo[memo_key] = resolved
    semantic, coarse, op_key = resolved
    totals.semantic_ps[semantic] += self_ps
    totals.semantic_events[semantic] += 1
    totals.semantic_ops[semantic].add((pid_text, op_key))
    totals.legacy_ps[coarse] += self_ps
    totals.legacy_events[coarse] += 1
    core_buckets[semantic] += self_ps
  return core_buckets


def _fold_trace(
    file_name: str,
    xspace: Any,
    protos: Mapping[str, Any],
    index: hlo_op_loader.HloIndex,
    gpu_table: hlo_op_loader.GpuInstructionTable | None,
    totals: _BucketTotals,
) -> tuple[
    str,
    hlo_op_loader.GpuInstructionTable | None,
    list[tuple[hlo_op_loader.PlaneKeyInfo, dict[str, int]]],
]:
  """Folds one trace so plane submessage references drop on return."""
  host = hlo_op_loader.trace_host(file_name, xspace)
  rows: list[tuple[hlo_op_loader.PlaneKeyInfo, dict[str, int]]] = []
  for plane in xspace.planes:
    if not hlo_op_loader.is_device_plane(plane):
      continue
    if gpu_table is None and hlo_op_loader.is_gpu_plane(plane):
      gpu_table = hlo_op_loader.build_gpu_instruction_table(protos)
    info = hlo_op_loader.plane_key_info(file_name, host, plane)
    rows.append((info, _fold_device_plane(plane, index, gpu_table, totals)))
  return host, gpu_table, rows


def _merge_core_buckets(
    plane_rows: Sequence[tuple[hlo_op_loader.PlaneKeyInfo, Mapping[str, int]]],
    *,
    is_multihost: bool,
) -> dict[str, dict[str, int]]:
  """Resolves final core keys and sums per-plane picosecond buckets."""
  keys = hlo_op_loader.resolve_core_keys(
      [info for info, _ in plane_rows], is_multihost=is_multihost
  )
  core_ps: dict[str, dict[str, int]] = {}
  for core_key, (_, buckets) in zip(keys, plane_rows, strict=True):
    target = core_ps.get(core_key)
    if target is None:
      core_ps[core_key] = dict(buckets)
    else:
      for bucket, ps in buckets.items():
        target[bucket] += ps
  return core_ps


def _format_bucket_rows(
    totals: _BucketTotals, total_ps: int
) -> tuple[dict[str, CategoryRow], list[CategoryRow], list[CoarseCategoryRow]]:
  """Formats semantic and legacy coarse rows from `totals`."""
  categories: dict[str, CategoryRow] = {
      bucket: {
          "category": bucket,
          "coarse_category": COARSE_CATEGORY_MAP[bucket],
          "event_count": totals.semantic_events[bucket],
          "fraction": hlo_op_loader.share(totals.semantic_ps[bucket], total_ps),
          "instruction_count": len(totals.semantic_ops[bucket]),
          "self_time_ms": totals.semantic_ps[bucket] / hlo_op_loader.PS_PER_MS,
      }
      for bucket in CATEGORIES
  }
  by_category = sorted(
      (entry for entry in categories.values() if entry["event_count"] > 0),
      key=lambda entry: (-entry["self_time_ms"], entry["category"]),
  )
  by_coarse: list[CoarseCategoryRow] = sorted(
      (
          {
              "category": bucket,
              "event_count": totals.legacy_events[bucket],
              "fraction": hlo_op_loader.share(
                  totals.legacy_ps[bucket], total_ps
              ),
              "self_time_ms": (
                  totals.legacy_ps[bucket] / hlo_op_loader.PS_PER_MS
              ),
          }
          for bucket in COARSE_CATEGORY_VOCABULARY
          if totals.legacy_events[bucket] > 0
      ),
      key=lambda entry: (-entry["self_time_ms"], entry["category"]),
  )
  return categories, by_category, by_coarse


def _format_per_core_ms(
    core_ps: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, dict[str, float]], float]:
  """Converts per-core picosecond totals to sorted ms maps and their mean."""
  per_core_ms: dict[str, dict[str, float]] = {}
  core_sums_ms: list[float] = []
  for core_key, buckets in sorted(core_ps.items()):
    per_core_ms[core_key] = {
        bucket: ps / hlo_op_loader.PS_PER_MS for bucket, ps in buckets.items()
    }
    core_sums_ms.append(sum(buckets.values()) / hlo_op_loader.PS_PER_MS)
  mean_ms = statistics.fmean(core_sums_ms) if core_sums_ms else 0.0
  return per_core_ms, mean_ms


def _assemble_rollup_payload(
    totals: _BucketTotals, *, has_hlo_proto: bool
) -> dict[str, Any]:
  """Builds the final JSON-serializable rollup dictionary from `totals`."""
  total_ps = sum(totals.semantic_ps.values())
  categories, by_category, by_coarse = _format_bucket_rows(totals, total_ps)
  per_core_ms, mean_ms = _format_per_core_ms(totals.core_ps)
  other_ps = totals.semantic_ps["other"]
  custom_ps = totals.semantic_ps["custom_other"]
  payload: dict[str, Any] = {
      "by_category": by_category,
      "by_coarse_category": by_coarse,
      "categories": categories,
      "coarse_category_map": dict(COARSE_CATEGORY_MAP),
      "core_count": len(totals.core_ps),
      "custom_other_fraction": hlo_op_loader.share(custom_ps, total_ps),
      "custom_other_ms": custom_ps / hlo_op_loader.PS_PER_MS,
      "has_hlo_proto": has_hlo_proto,
      "mean_per_core_ms": mean_ms,
      "other_ms": other_ps / hlo_op_loader.PS_PER_MS,
      "per_core_ms": per_core_ms,
      "total_event_count": sum(totals.semantic_events.values()),
      "total_self_time_ms": total_ps / hlo_op_loader.PS_PER_MS,
      "unclassified_fraction": hlo_op_loader.share(other_ps, total_ps),
  }
  if total_ps <= 0:
    payload["meta"] = {
        "null_reasons": {
            "custom_other_fraction": NO_BUSY_TIME_REASON,
            "unclassified_fraction": NO_BUSY_TIME_REASON,
        }
    }
  return payload


def compute_op_categories(
    traces: Iterable[tuple[str, Any]],
    hlo_protos: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Computes the 12-category semantic self-time breakdown for a session.

  Args:
    traces: Ordered iterable of (distinct file name, parsed XSpace message)
      pairs. Each trace is folded and released before reading the next pair.
    hlo_protos: Parsed HloProto messages keyed by module identifier, or None
      when the session has no HLO protos.

  Returns:
    A JSON-serializable dict with by_category, by_coarse_category, categories,
    coarse_category_map, per_core_ms, totals, and optional meta.null_reasons.
  """
  protos = hlo_protos if hlo_protos is not None else {}
  index = hlo_op_loader.HloIndex(protos)
  gpu_table: hlo_op_loader.GpuInstructionTable | None = None
  totals = _BucketTotals()
  hosts: set[str] = set()
  plane_rows: list[tuple[hlo_op_loader.PlaneKeyInfo, dict[str, int]]] = []
  for file_name, xspace in traces:
    host, gpu_table, rows = _fold_trace(
        file_name, xspace, protos, index, gpu_table, totals
    )
    del xspace
    hosts.add(host)
    plane_rows.extend(rows)
  totals.core_ps = _merge_core_buckets(plane_rows, is_multihost=len(hosts) > 1)
  return _assemble_rollup_payload(totals, has_hlo_proto=index.has_protos)
