# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Ordered anchor pairing and self-time coverage for two XLA traces.

This module pairs anchor ops (attention, collective, matmul_conv, and
moe_grouped_matmul) in execution order. Each anchor category runs its own
dynamic-programming pass to maximize the total pair score. All other ops group
by their normalized op_name scope. Feed classified events into SideAccumulator,
then pass both built sides to compute_diff_coverage.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
import dataclasses
import re
import types
from typing import Protocol, TypeAlias, TypedDict

ALIGN_ORDERED = "ordered"
PICOSECONDS_PER_MS = 1e9
ANCHOR_CATEGORIES = frozenset({
    "attention",
    "collective",
    "matmul_conv",
    "moe_grouped_matmul",
})
_SORTED_ANCHOR_CATEGORIES = tuple(sorted(ANCHOR_CATEGORIES))

_MATCH_SCOPE_AND_SHAPE = "scope+shape"
_MATCH_SHAPE = "shape"
_MATCH_SCOPE = "scope"
_MATCH_CLASS = "class"
_MATCH_SCOPE_ROLLUP = "scope_rollup"
_MATCH_UNMATCHED = "unmatched"
_PAIRED_ANCHOR_TIERS = (
    _MATCH_SCOPE_AND_SHAPE,
    _MATCH_SHAPE,
    _MATCH_SCOPE,
    _MATCH_CLASS,
)
_REPORTED_TIERS = (
    *_PAIRED_ANCHOR_TIERS,
    _MATCH_SCOPE_ROLLUP,
    _MATCH_UNMATCHED,
)
NO_SCOPE_LABEL = "(no scope)"
MAX_REPORTED_ROWS = 50
# One byte per DP cell caps the direction buffer at 256 MiB per anchor class.
# This caps memory, not wall time. A pure-Python grid near the cap may take
# several minutes.
MAX_ALIGNMENT_CELLS = 256 * 1024 * 1024

_TUPLE_ELEMENT_TYPE = 13
# MappingProxyType keeps this module stdlib-only for standalone packaging.
_XLA_DTYPE_BY_CODE: Mapping[int, str] = types.MappingProxyType({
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

_CANONICAL_COLLECTIVES = frozenset({
    "all-gather",
    "all-reduce",
    "all-to-all",
    "collective-broadcast",
    "collective-permute",
    "ragged-all-to-all",
    "recv",
    "reduce-scatter",
    "send",
})
_ASYNC_OPCODE_SUFFIXES = ("-start", "-done", "-update")
_INSTRUCTION_PREFIX_ORDER = (
    "ragged-all-to-all",
    "all-reduce",
    "all-gather",
    "reduce-scatter",
    "all-to-all",
    "collective-permute",
    "collective-broadcast",
    "send",
    "recv",
)
_INSTRUCTION_COLLECTIVE_RE = re.compile(
    "("
    + "|".join(name.replace("-", "[-_]") for name in _INSTRUCTION_PREFIX_ORDER)
    + r")(?:[-_.].*)?",
    re.IGNORECASE | re.DOTALL,
)
_KERNEL_COLLECTIVE_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(token, re.IGNORECASE), kind)
    for token, kind in (
        ("allreduce", "all-reduce"),
        ("allgather", "all-gather"),
        ("reducescatter", "reduce-scatter"),
        ("alltoall", "all-to-all"),
        ("broadcast", "collective-broadcast"),
        ("sendrecv", "send-recv"),
    )
)

_REASON_NO_COMBINED_TIME = (
    "no_busy_time: neither trace has positive XLA Ops self time"
)
_REASON_NO_SIDE_TIME = "no_busy_time: side has no positive XLA Ops self time"
_REASON_NO_ANCHOR_TIME = "no_anchor_ops: side has no positive anchor self time"

_DIR_LEFT = 0
_DIR_UP = 1
_DIR_DIAG = 2
_ABSENT_ID = -1

_InternedAnchor: TypeAlias = tuple[int, int, int, int, int]
_OrderKey: TypeAlias = tuple[int, int, str, str, str]


class ShapeProtoLike(Protocol):
  """Read-only structural view of an XLA ShapeProto message."""

  @property
  def element_type(self) -> int:
    """Numeric XLA PrimitiveType enum value."""
    ...

  @property
  def dimensions(self) -> Sequence[int]:
    """Dimension sizes of a non-tuple shape."""
    ...

  @property
  def tuple_shapes(self) -> Sequence[ShapeProtoLike]:
    """Child shapes of a tuple shape."""
    ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class CoverageEvent:
  """One classified XLA op event passed to SideAccumulator.

  Attributes:
    program_id: Program identifier as base-10 text, or None if unavailable.
    program: Module name without a trailing numeric ID suffix.
    op_key: HLO instruction name, or GPU kernel name when no HLO op applies.
    category: Semantic op category label.
    op_name: Normalized framework scope text, or empty string when absent.
    shape_sig: Operand-to-result HLO shape text without layout, or None if
      missing.
    collective_kind: Normalized collective type, or None if unresolved. Ignored
      when category is not 'collective'.
    start_ps: Event start timestamp in picoseconds.
    duration_ps: Event duration in picoseconds.
    self_time_ps: Event self time in picoseconds.
    is_primary: True when the event comes from the primary device plane.
  """

  program_id: str | None
  program: str
  op_key: str
  category: str
  op_name: str
  shape_sig: str | None
  collective_kind: str | None
  start_ps: int
  duration_ps: int
  self_time_ps: int
  is_primary: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class AnchorRecord:
  """Grouped anchor op used as one item in sequence pairing.

  Attributes:
    op_class: Anchor category chosen from ANCHOR_CATEGORIES.
    name: Grouping key, either an HLO instruction name or a GPU kernel name.
    program: Module name without a trailing ID suffix.
    program_id: Program identifier as base-10 text, or None if unavailable.
    scope: Cleaned framework scope label, or None if the op has no scope.
    shape_sig: Operand-to-result HLO shape text without layout, or None if
      missing.
    collective_kind: Normalized collective type, or None if unresolved.
    self_time_ps: Summed self time in picoseconds across kept events.
    event_count: Count of kept events with positive self time.
    order_key: Sort tuple using earliest primary-plane, else any-plane, start.
  """

  op_class: str
  name: str
  program: str = ""
  program_id: str | None = None
  scope: str | None = None
  shape_sig: str | None = None
  collective_kind: str | None = None
  self_time_ps: int = 0
  event_count: int = 0
  order_key: _OrderKey = (1, 0, "", "", "")


@dataclasses.dataclass(frozen=True, kw_only=True)
class NonAnchorScopeSum:
  """Summed self time and counts for one non-anchor scope in a trace.

  Attributes:
    self_time_ps: Summed self time in picoseconds across kept events.
    event_count: Count of kept events with positive self time.
    instruction_count: Count of distinct grouped op keys in this scope.
  """

  self_time_ps: int = 0
  event_count: int = 0
  instruction_count: int = 0


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExtractedSide:
  """Sorted anchor list and grouped scope map for a single trace.

  Attributes:
    anchors: Anchor items sorted in deterministic execution order.
    scopes: Per-scope non-anchor sums keyed by scope label.
  """

  anchors: tuple[AnchorRecord, ...]
  scopes: Mapping[str, NonAnchorScopeSum]


class TierCoverage(TypedDict):
  """Per-tier millisecond sums and fractions for baseline, candidate, or sum."""

  anchor_self_time_ms: float
  anchor_tier_shares: dict[str, float | None]
  tier_ms: dict[str, float]
  tier_shares: dict[str, float | None]
  total_self_time_ms: float
  unmatched_anchor_ms: float
  unmatched_non_anchor_ms: float


class CoverageBySide(TypedDict):
  """Coverage breakdown for baseline, candidate, and combined time."""

  baseline: TierCoverage
  candidate: TierCoverage
  combined: TierCoverage


class AlignedAnchorEntry(TypedDict):
  """Single paired or unpaired entry in the anchor_pairs output list."""

  baseline_ms: float
  baseline_name: str | None
  candidate_ms: float
  candidate_name: str | None
  delta_ms: float
  op_class: str
  score: int
  tier: str


class ScopeRegionEntry(TypedDict):
  """Single scope-level entry in the scope_regions output list."""

  baseline_event_count: int
  baseline_instruction_count: int
  baseline_ms: float
  candidate_event_count: int
  candidate_instruction_count: int
  candidate_ms: float
  delta_ms: float
  scope: str
  tier: str


class CoverageSummary(TypedDict):
  """Flat top-level summary metrics without '+' characters in keys."""

  baseline_scope_shape_share: float | None
  baseline_total_ms: float
  baseline_unmatched_share: float | None
  candidate_scope_shape_share: float | None
  candidate_total_ms: float
  candidate_unmatched_share: float | None
  class_share: float
  combined_total_ms: float
  matched_anchor_count: int
  matched_share: float
  scope_rollup_share: float
  scope_shape_share: float
  scope_share: float
  shape_share: float
  unmatched_baseline_anchor_count: int
  unmatched_candidate_anchor_count: int
  unmatched_share: float


class CoverageMeta(TypedDict):
  """Optional metadata block carrying reasons for null fields."""

  null_reasons: dict[str, str]


class _DiffCoverageRequired(TypedDict):
  """Required fields of the ordered diff coverage payload."""

  anchor_pair_count: int
  anchor_pairs: list[AlignedAnchorEntry]
  anchor_pairs_truncated: bool
  coverage: CoverageBySide
  matched_anchor_count: int
  scope_region_count: int
  scope_regions: list[ScopeRegionEntry]
  scope_regions_truncated: bool
  summary: CoverageSummary | None
  trace_a: str
  trace_b: str
  unmatched_baseline_anchor_count: int
  unmatched_candidate_anchor_count: int


class DiffCoverageResult(_DiffCoverageRequired, total=False):
  """Ordered diff coverage payload with optional meta when nulls occur."""

  meta: CoverageMeta


@dataclasses.dataclass
class _MutableRecord:
  """Mutable stats for one grouped op key during event streaming."""

  program_id: str | None
  program: str
  op_key: str
  category: str
  scope: str | None
  shape_sig: str | None
  collective_kind: str | None
  self_time_ps: int = 0
  event_count: int = 0
  first_primary_ps: int | None = None
  first_any_ps: int | None = None


@dataclasses.dataclass
class _ScopeCounter:
  """Mutable accumulator for a single non-anchor scope label."""

  self_time_ps: int = 0
  event_count: int = 0
  instruction_count: int = 0


@dataclasses.dataclass(frozen=True)
class _AnchorAlignment:
  """Sorted anchor entries, per-tier picoseconds, and match counts."""

  rows: list[AlignedAnchorEntry]
  base_ps: collections.Counter[str]
  cand_ps: collections.Counter[str]
  matched: int
  unmatched_base: int
  unmatched_cand: int


@dataclasses.dataclass(frozen=True)
class _ScopeRollup:
  """Sorted scope entries and per-side shared or unpaired picoseconds."""

  rows: list[ScopeRegionEntry]
  base_rollup_ps: int
  base_unmatched_ps: int
  cand_rollup_ps: int
  cand_unmatched_ps: int


@dataclasses.dataclass(frozen=True)
class _ComputedTierCoverage:
  """Formatted tier coverage paired with exact picosecond denominators."""

  coverage: TierCoverage
  tier_ps: Mapping[str, int]
  total_ps: int
  anchor_total_ps: int
  unmatched_ps: int


class SideAccumulator:
  """Streaming aggregator for one trace's classified XLA op events."""

  def __init__(self):
    """Initializes an empty accumulator."""
    self._records: dict[tuple[str | None, str, str], _MutableRecord] = {}

  def add(self, event: CoverageEvent) -> None:
    """Adds one event when both duration_ps and self_time_ps are positive.

    The first seen event for each (program_id, op_key, category) key sets its
    program, scope, shape_sig, and collective_kind.

    Args:
      event: Classified XLA op event to record.
    """
    if event.duration_ps <= 0 or event.self_time_ps <= 0:
      return
    key = (event.program_id, event.op_key, event.category)
    record = self._records.get(key)
    if record is None:
      coll = event.collective_kind if event.category == "collective" else None
      record = _MutableRecord(
          program_id=event.program_id,
          program=event.program,
          op_key=event.op_key,
          category=event.category,
          scope=event.op_name or None,
          shape_sig=event.shape_sig,
          collective_kind=coll,
      )
      self._records[key] = record
    record.self_time_ps += event.self_time_ps
    record.event_count += 1
    if record.first_any_ps is None or event.start_ps < record.first_any_ps:
      record.first_any_ps = event.start_ps
    if event.is_primary and (
        record.first_primary_ps is None
        or event.start_ps < record.first_primary_ps
    ):
      record.first_primary_ps = event.start_ps

  def build(self) -> ExtractedSide:
    """Returns sorted anchor items and frozen per-scope non-anchor sums."""
    anchors: list[AnchorRecord] = []
    scopes: dict[str, _ScopeCounter] = collections.defaultdict(_ScopeCounter)
    for record in self._records.values():
      if record.category in ANCHOR_CATEGORIES:
        anchors.append(_to_anchor_record(record))
      else:
        scope_key = NO_SCOPE_LABEL if record.scope is None else record.scope
        bucket = scopes[scope_key]
        bucket.self_time_ps += record.self_time_ps
        bucket.event_count += record.event_count
        bucket.instruction_count += 1
    anchors.sort(key=lambda anchor: anchor.order_key)
    frozen_scopes = {
        name: NonAnchorScopeSum(
            self_time_ps=totals.self_time_ps,
            event_count=totals.event_count,
            instruction_count=totals.instruction_count,
        )
        for name, totals in sorted(scopes.items())
    }
    return ExtractedSide(
        anchors=tuple(anchors),
        scopes=types.MappingProxyType(frozen_scopes),
    )


def _to_anchor_record(record: _MutableRecord) -> AnchorRecord:
  """Converts one grouped anchor record with its deterministic order key."""
  if record.first_primary_ps is not None:
    rank, first_ps = 0, record.first_primary_ps
  else:
    rank = 1
    first_ps = 0 if record.first_any_ps is None else record.first_any_ps
  order_key = (
      rank,
      first_ps,
      record.program,
      record.op_key,
      "" if record.program_id is None else record.program_id,
  )
  return AnchorRecord(
      op_class=record.category,
      name=record.op_key,
      program=record.program,
      program_id=record.program_id,
      scope=record.scope,
      shape_sig=record.shape_sig,
      collective_kind=record.collective_kind,
      self_time_ps=record.self_time_ps,
      event_count=record.event_count,
      order_key=order_key,
  )


def validate_align(align: str | None) -> None:
  """Validates the diff_sessions align option.

  Args:
    align: Alignment mode, or None to keep the default diff behavior.

  Raises:
    ValueError: If align is neither None nor 'ordered'.
  """
  if align is not None and align != ALIGN_ORDERED:
    raise ValueError(
        f"Unsupported align mode {align!r}. Expected None or {ALIGN_ORDERED!r}."
    )


def trace_label(session_id: str) -> str:
  """Returns the trailing path segment of a session ID, or the ID itself."""
  trimmed = session_id.rstrip("/")
  if not trimmed:
    return session_id
  _, sep, tail = trimmed.rpartition("/")
  return tail if sep else trimmed


def format_proto_shape(shape: ShapeProtoLike) -> str | None:
  """Formats a layout-free XLA ShapeProto, or None if any leaf type is unknown.

  Args:
    shape: XLA ShapeProto message to format.

  Returns:
    Layout-free shape text such as 'bf16[128,512]' or '(f32[4], s32[])', or
    None when any non-tuple leaf has an unknown element_type.
  """
  if shape.tuple_shapes or shape.element_type == _TUPLE_ELEMENT_TYPE:
    parts: list[str] = []
    for child in shape.tuple_shapes:
      formatted = format_proto_shape(child)
      if formatted is None:
        return None
      parts.append(formatted)
    return f"({', '.join(parts)})"
  dtype = _XLA_DTYPE_BY_CODE.get(shape.element_type)
  if dtype is None:
    return None
  dims = ",".join(str(dim) for dim in shape.dimensions)
  return f"{dtype}[{dims}]"


def extract_proto_shape_signature(
    *,
    opcode: str,
    result_shape: ShapeProtoLike | None,
    operand_ids: Iterable[int],
    shapes_by_id: Mapping[int, ShapeProtoLike | None],
) -> str | None:
  """Returns the layout-free shape signature of an HLO instruction, or None.

  Callers pass None for any instruction whose protobuf shape field is unset
  (that is, when HasField('shape') is False).

  Args:
    opcode: HLO opcode string from the instruction proto.
    result_shape: Result ShapeProto, or None when the shape field is unset.
    operand_ids: Operand instruction IDs in operand order.
    shapes_by_id: Owning computation's instruction shapes keyed by ID. A value
      is None when that instruction's shape field is unset.

  Returns:
    Operand shapes joined by ',', then '->', then the result shape. Returns
    None when opcode is empty, result_shape is None or has an unknown element
    type, or any operand is missing, None, or has an unknown element type.
  """
  if not opcode or result_shape is None:
    return None
  formatted_result = format_proto_shape(result_shape)
  if formatted_result is None:
    return None
  operand_shapes: list[str] = []
  for operand_id in operand_ids:
    operand_shape_proto = shapes_by_id.get(operand_id)
    if operand_shape_proto is None:
      return None
    operand_shape = format_proto_shape(operand_shape_proto)
    if operand_shape is None:
      return None
    operand_shapes.append(operand_shape)
  return f"{','.join(operand_shapes)}->{formatted_result}"


def _base_collective_opcode(opcode: str) -> str | None:
  """Strips one async suffix and returns a known collective opcode, or None."""
  stem = opcode
  for suffix in _ASYNC_OPCODE_SUFFIXES:
    if stem.endswith(suffix):
      stem = stem.removesuffix(suffix)
      break
  return stem if stem in _CANONICAL_COLLECTIVES else None


def resolve_collective_kind(
    *,
    opcode: str,
    fused_opcodes: Iterable[str],
    instruction_name: str,
    kernel_name: str,
) -> str | None:
  """Infers a normalized collective type from HLO and kernel metadata.

  Checks the opcode (minus one async suffix) first, then a single unique type
  across fused_opcodes, then an instruction_name prefix, and last a kernel_name
  substring.

  Args:
    opcode: HLO opcode string (case-sensitive).
    fused_opcodes: Opcodes inside a fused computation.
    instruction_name: HLO instruction name.
    kernel_name: Device kernel name, or empty string when absent.

  Returns:
    Normalized collective label such as 'all-reduce' or 'send-recv', or None
    when no rule selects a single collective type.
  """
  direct = _base_collective_opcode(opcode)
  if direct is not None:
    return direct
  fused = {
      kind
      for fused_opcode in fused_opcodes
      if (kind := _base_collective_opcode(fused_opcode)) is not None
  }
  if len(fused) == 1:
    return next(iter(fused))
  prefix_hit = _INSTRUCTION_COLLECTIVE_RE.fullmatch(instruction_name)
  if prefix_hit is not None:
    return prefix_hit.group(1).lower().replace("_", "-")
  if kernel_name:
    for pattern, kind in _KERNEL_COLLECTIVE_RULES:
      if pattern.search(kernel_name):
        return kind
  return None


def _shares_shape(left: AnchorRecord, right: AnchorRecord) -> bool:
  return (
      left.shape_sig is not None
      and left.shape_sig == right.shape_sig
      and left.collective_kind == right.collective_kind
  )


def _shares_scope(left: AnchorRecord, right: AnchorRecord) -> bool:
  return left.scope is not None and left.scope == right.scope


def _has_collective_mismatch(left: AnchorRecord, right: AnchorRecord) -> bool:
  return (
      left.collective_kind is not None
      and right.collective_kind is not None
      and left.collective_kind != right.collective_kind
  )


def score_anchor_pair(base: AnchorRecord, cand: AnchorRecord) -> int:
  """Scores a candidate anchor pairing, returning 0 when pairing is blocked."""
  if base.op_class != cand.op_class or _has_collective_mismatch(base, cand):
    return 0
  shape_matches = _shares_shape(base, cand)
  scope_matches = _shares_scope(base, cand)
  has_unshaped_side = base.shape_sig is None or cand.shape_sig is None
  if not (shape_matches or scope_matches or has_unshaped_side):
    return 0
  name_matches = bool(base.name) and base.name == cand.name
  return 1 + 2 * int(shape_matches) + 2 * int(scope_matches) + int(name_matches)


def classify_anchor_tier(base: AnchorRecord, cand: AnchorRecord) -> str:
  """Selects the match-tier label for two already paired anchors."""
  shape_matches = _shares_shape(base, cand)
  scope_matches = _shares_scope(base, cand)
  if shape_matches and scope_matches:
    return _MATCH_SCOPE_AND_SHAPE
  if shape_matches:
    return _MATCH_SHAPE
  return _MATCH_SCOPE if scope_matches else _MATCH_CLASS


def _intern_optional(
    table: MutableMapping[str, int],
    value: str | None,
    *,
    skip_empty: bool = False,
) -> int:
  """Maps a string to a dense ID, or _ABSENT_ID for None (or empty)."""
  if value is None or (skip_empty and not value):
    return _ABSENT_ID
  existing = table.get(value)
  if existing is not None:
    return existing
  next_id = len(table)
  table[value] = next_id
  return next_id


def _intern_anchors(
    anchors: Sequence[AnchorRecord], table: MutableMapping[str, int]
) -> list[_InternedAnchor]:
  """Encodes anchor comparison fields into dense integer tuples."""
  return [
      (
          _intern_optional(table, anchor.op_class),
          _intern_optional(table, anchor.shape_sig),
          _intern_optional(table, anchor.scope),
          _intern_optional(table, anchor.collective_kind),
          _intern_optional(table, anchor.name, skip_empty=True),
      )
      for anchor in anchors
  ]


def _fill_direction_grid(
    base_ids: Sequence[_InternedAnchor],
    cand_ids: Sequence[_InternedAnchor],
) -> bytearray:
  """Fills a flat 1-byte-per-cell DP direction grid using two rolling rows."""
  cols = len(cand_ids)
  directions = bytearray(len(base_ids) * cols)
  prev = [0] * (cols + 1)
  curr = [0] * (cols + 1)
  for i, (b_cls, b_sig, b_scp, b_col, b_name) in enumerate(base_ids):
    curr[0] = 0
    row_offset = i * cols
    for j, (c_cls, c_sig, c_scp, c_col, c_name) in enumerate(cand_ids):
      up = prev[j + 1]
      left = curr[j]
      if up >= left:
        best, direction = up, _DIR_UP
      else:
        best, direction = left, _DIR_LEFT
      # Compare interned integer IDs directly to avoid per-cell call overhead.
      if b_cls == c_cls and not (b_col >= 0 and c_col >= 0 and b_col != c_col):
        sig_eq = b_sig >= 0 and b_sig == c_sig and b_col == c_col
        scp_eq = b_scp >= 0 and b_scp == c_scp
        if sig_eq or scp_eq or b_sig < 0 or c_sig < 0:
          pair_score = 1 + (2 if sig_eq else 0) + (2 if scp_eq else 0)
          if b_name >= 0 and b_name == c_name:
            pair_score += 1
          diag = prev[j] + pair_score
          if diag >= best:
            best, direction = diag, _DIR_DIAG
      curr[j + 1] = best
      directions[row_offset + j] = direction
    prev, curr = curr, prev
  return directions


def _backtrack_directions(
    directions: bytearray, *, rows: int, cols: int
) -> list[tuple[int | None, int | None]]:
  """Reconstructs ordered index pairs from a flat DP direction grid."""
  pairs: list[tuple[int | None, int | None]] = []
  i, j = rows, cols
  while i > 0 and j > 0:
    direction = directions[(i - 1) * cols + (j - 1)]
    if direction == _DIR_DIAG:
      pairs.append((i - 1, j - 1))
      i -= 1
      j -= 1
    elif direction == _DIR_UP:
      pairs.append((i - 1, None))
      i -= 1
    else:
      pairs.append((None, j - 1))
      j -= 1
  while i > 0:
    i -= 1
    pairs.append((i, None))
  while j > 0:
    j -= 1
    pairs.append((None, j))
  pairs.reverse()
  return pairs


def align_anchor_sequences(
    base: Sequence[AnchorRecord],
    cand: Sequence[AnchorRecord],
    *,
    max_cells: int = MAX_ALIGNMENT_CELLS,
) -> list[tuple[int | None, int | None]]:
  """Pairs two anchor lists in order to maximize their total match score.

  Runs in O(n*m) time with a flat O(n*m)-byte direction buffer and two rolling
  score rows. Equal-score backtracking picks a diagonal pair (i - 1, j - 1)
  first, then an unpaired baseline item (i - 1, None), then an unpaired
  candidate item (None, j - 1).

  Args:
    base: Baseline anchors sorted by execution order.
    cand: Candidate anchors sorted by execution order.
    max_cells: Upper bound on len(base) * len(cand) DP cells. The default cap
      limits memory (256 MiB), not wall time. In pure Python, a grid near the
      cap may take several minutes.

  Returns:
    Index tuples (base_index, cand_index) in forward order. A None element
    marks a gap where only the other trace contributes an anchor.

  Raises:
    ValueError: If max_cells is negative or len(base) * len(cand) exceeds it.
  """
  if max_cells < 0:
    raise ValueError(f"max_cells must be non-negative, got {max_cells}.")
  rows, cols = len(base), len(cand)
  if rows == 0:
    return [(None, j) for j in range(cols)]
  if cols == 0:
    return [(i, None) for i in range(rows)]
  if rows > max_cells // cols:
    raise ValueError(
        f"Anchor alignment grid {rows}x{cols} exceeds max_cells={max_cells}."
    )
  table: dict[str, int] = {}
  base_ids = _intern_anchors(base, table)
  cand_ids = _intern_anchors(cand, table)
  directions = _fill_direction_grid(base_ids, cand_ids)
  return _backtrack_directions(directions, rows=rows, cols=cols)


def _make_pair_row(
    *,
    op_class: str,
    base_op: AnchorRecord | None,
    cand_op: AnchorRecord | None,
    tier: str,
    score: int,
) -> AlignedAnchorEntry:
  """Builds one output entry for a paired or unpaired anchor step."""
  base_ps = base_op.self_time_ps if base_op is not None else 0
  cand_ps = cand_op.self_time_ps if cand_op is not None else 0
  base_ms = base_ps / PICOSECONDS_PER_MS
  cand_ms = cand_ps / PICOSECONDS_PER_MS
  return {
      "baseline_ms": base_ms,
      "baseline_name": base_op.name if base_op is not None else None,
      "candidate_ms": cand_ms,
      "candidate_name": cand_op.name if cand_op is not None else None,
      "delta_ms": cand_ms - base_ms,
      "op_class": op_class,
      "score": score,
      "tier": tier,
  }


def _group_anchors_by_class(
    anchors: Sequence[AnchorRecord],
) -> Mapping[str, list[AnchorRecord]]:
  """Groups anchors by op_class while keeping their input order."""
  grouped: dict[str, list[AnchorRecord]] = collections.defaultdict(list)
  for anchor in anchors:
    grouped[anchor.op_class].append(anchor)
  return grouped


def _pair_row_sort_key(
    entry: AlignedAnchorEntry,
) -> tuple[float, float, str, str, str]:
  """Returns the deterministic sort key for one anchor entry."""
  base_name = entry["baseline_name"]
  cand_name = entry["candidate_name"]
  return (
      -abs(entry["delta_ms"]),
      -max(entry["baseline_ms"], entry["candidate_ms"]),
      entry["op_class"],
      "" if base_name is None else base_name,
      "" if cand_name is None else cand_name,
  )


def _build_step_entry(
    op_class: str,
    base_op: AnchorRecord | None,
    cand_op: AnchorRecord | None,
) -> AlignedAnchorEntry:
  """Scores one aligned anchor step and builds its output entry."""
  if base_op is not None and cand_op is not None:
    tier = classify_anchor_tier(base_op, cand_op)
    score = score_anchor_pair(base_op, cand_op)
  else:
    tier, score = _MATCH_UNMATCHED, 0
  return _make_pair_row(
      op_class=op_class,
      base_op=base_op,
      cand_op=cand_op,
      tier=tier,
      score=score,
  )


def _align_anchors_by_class(
    base_anchors: Sequence[AnchorRecord],
    cand_anchors: Sequence[AnchorRecord],
    *,
    max_cells: int,
) -> _AnchorAlignment:
  """Pairs each anchor category separately and collects sorted output entries."""
  base_by = _group_anchors_by_class(base_anchors)
  cand_by = _group_anchors_by_class(cand_anchors)
  entries: list[AlignedAnchorEntry] = []
  base_tier_ps: collections.Counter[str] = collections.Counter()
  cand_tier_ps: collections.Counter[str] = collections.Counter()
  matched = unmatched_base = unmatched_cand = 0
  for op_class in _SORTED_ANCHOR_CATEGORIES:
    seq_b = base_by.get(op_class, ())
    seq_c = cand_by.get(op_class, ())
    for base_idx, cand_idx in align_anchor_sequences(
        seq_b, seq_c, max_cells=max_cells
    ):
      base_op = seq_b[base_idx] if base_idx is not None else None
      cand_op = seq_c[cand_idx] if cand_idx is not None else None
      entry = _build_step_entry(op_class, base_op, cand_op)
      tier = entry["tier"]
      if base_op is not None and cand_op is not None:
        matched += 1
      else:
        unmatched_base += int(base_op is not None)
        unmatched_cand += int(cand_op is not None)
      base_tier_ps[tier] += base_op.self_time_ps if base_op is not None else 0
      cand_tier_ps[tier] += cand_op.self_time_ps if cand_op is not None else 0
      entries.append(entry)
  entries.sort(key=_pair_row_sort_key)
  return _AnchorAlignment(
      entries,
      base_tier_ps,
      cand_tier_ps,
      matched,
      unmatched_base,
      unmatched_cand,
  )


def _make_scope_row(
    *,
    scope: str,
    tier: str,
    base_sum: NonAnchorScopeSum,
    cand_sum: NonAnchorScopeSum,
) -> ScopeRegionEntry:
  """Builds one output entry for a grouped non-anchor scope."""
  base_ms = base_sum.self_time_ps / PICOSECONDS_PER_MS
  cand_ms = cand_sum.self_time_ps / PICOSECONDS_PER_MS
  return {
      "baseline_event_count": base_sum.event_count,
      "baseline_instruction_count": base_sum.instruction_count,
      "baseline_ms": base_ms,
      "candidate_event_count": cand_sum.event_count,
      "candidate_instruction_count": cand_sum.instruction_count,
      "candidate_ms": cand_ms,
      "delta_ms": cand_ms - base_ms,
      "scope": scope,
      "tier": tier,
  }


def _scope_row_sort_key(entry: ScopeRegionEntry) -> tuple[float, float, str]:
  """Returns the deterministic sort key for one scope region entry."""
  return (
      -max(entry["baseline_ms"], entry["candidate_ms"]),
      -abs(entry["delta_ms"]),
      entry["scope"],
  )


def _merge_scope_regions(
    base_scopes: Mapping[str, NonAnchorScopeSum],
    cand_scopes: Mapping[str, NonAnchorScopeSum],
) -> _ScopeRollup:
  """Joins non-anchor scope maps and labels each scope shared or unmatched."""
  empty = NonAnchorScopeSum()
  entries: list[ScopeRegionEntry] = []
  base_shared_ps = base_unpaired_ps = 0
  cand_shared_ps = cand_unpaired_ps = 0
  for scope in sorted(base_scopes.keys() | cand_scopes.keys()):
    base_sum = base_scopes.get(scope, empty)
    cand_sum = cand_scopes.get(scope, empty)
    is_shared = (
        scope != NO_SCOPE_LABEL
        and base_sum.self_time_ps > 0
        and cand_sum.self_time_ps > 0
    )
    if is_shared:
      tier = _MATCH_SCOPE_ROLLUP
      base_shared_ps += base_sum.self_time_ps
      cand_shared_ps += cand_sum.self_time_ps
    else:
      tier = _MATCH_UNMATCHED
      base_unpaired_ps += base_sum.self_time_ps
      cand_unpaired_ps += cand_sum.self_time_ps
    entries.append(
        _make_scope_row(
            scope=scope, tier=tier, base_sum=base_sum, cand_sum=cand_sum
        )
    )
  entries.sort(key=_scope_row_sort_key)
  return _ScopeRollup(
      entries,
      base_shared_ps,
      base_unpaired_ps,
      cand_shared_ps,
      cand_unpaired_ps,
  )


def _safe_ratio(*, numerator_ps: int, denominator_ps: int) -> float | None:
  """Divides numerator_ps by denominator_ps, or returns None if non-positive."""
  return numerator_ps / denominator_ps if denominator_ps > 0 else None


def _build_side_coverage(
    anchor_ps: Mapping[str, int],
    *,
    rollup_ps: int,
    unmatched_non_anchor_ps: int,
) -> _ComputedTierCoverage:
  """Computes one side's tier coverage dict and exact picosecond sums."""
  unmatched_anchor_ps = anchor_ps.get(_MATCH_UNMATCHED, 0)
  paired_anchor_ps = sum(
      anchor_ps.get(tier, 0) for tier in _PAIRED_ANCHOR_TIERS
  )
  anchor_sum_ps = paired_anchor_ps + unmatched_anchor_ps
  unmatched_total_ps = unmatched_anchor_ps + unmatched_non_anchor_ps
  tier_ps = {tier: anchor_ps.get(tier, 0) for tier in _PAIRED_ANCHOR_TIERS}
  tier_ps[_MATCH_SCOPE_ROLLUP] = rollup_ps
  tier_ps[_MATCH_UNMATCHED] = unmatched_total_ps
  side_total_ps = anchor_sum_ps + rollup_ps + unmatched_non_anchor_ps
  coverage: TierCoverage = {
      "anchor_self_time_ms": anchor_sum_ps / PICOSECONDS_PER_MS,
      "anchor_tier_shares": {
          tier: _safe_ratio(
              numerator_ps=anchor_ps.get(tier, 0), denominator_ps=anchor_sum_ps
          )
          for tier in (*_PAIRED_ANCHOR_TIERS, _MATCH_UNMATCHED)
      },
      "tier_ms": {
          tier: tier_ps[tier] / PICOSECONDS_PER_MS for tier in _REPORTED_TIERS
      },
      "tier_shares": {
          tier: _safe_ratio(
              numerator_ps=tier_ps[tier], denominator_ps=side_total_ps
          )
          for tier in _REPORTED_TIERS
      },
      "total_self_time_ms": side_total_ps / PICOSECONDS_PER_MS,
      "unmatched_anchor_ms": unmatched_anchor_ps / PICOSECONDS_PER_MS,
      "unmatched_non_anchor_ms": unmatched_non_anchor_ps / PICOSECONDS_PER_MS,
  }
  return _ComputedTierCoverage(
      coverage=coverage,
      tier_ps=tier_ps,
      total_ps=side_total_ps,
      anchor_total_ps=anchor_sum_ps,
      unmatched_ps=unmatched_total_ps,
  )


def _build_all_coverages(
    alignment: _AnchorAlignment, rollup: _ScopeRollup
) -> tuple[_ComputedTierCoverage, _ComputedTierCoverage, _ComputedTierCoverage]:
  """Builds baseline, candidate, and combined tier coverage records."""
  base_side = _build_side_coverage(
      alignment.base_ps,
      rollup_ps=rollup.base_rollup_ps,
      unmatched_non_anchor_ps=rollup.base_unmatched_ps,
  )
  cand_side = _build_side_coverage(
      alignment.cand_ps,
      rollup_ps=rollup.cand_rollup_ps,
      unmatched_non_anchor_ps=rollup.cand_unmatched_ps,
  )
  comb_side = _build_side_coverage(
      alignment.base_ps + alignment.cand_ps,
      rollup_ps=rollup.base_rollup_ps + rollup.cand_rollup_ps,
      unmatched_non_anchor_ps=(
          rollup.base_unmatched_ps + rollup.cand_unmatched_ps
      ),
  )
  return base_side, cand_side, comb_side


def _format_coverage_summary(
    *,
    base_side: _ComputedTierCoverage,
    cand_side: _ComputedTierCoverage,
    comb_side: _ComputedTierCoverage,
    alignment: _AnchorAlignment,
) -> CoverageSummary | None:
  """Returns the flat summary, or None when combined total_ps is at most 0."""
  combined_ps = comb_side.total_ps
  if combined_ps <= 0:
    return None
  baseline_cov = base_side.coverage
  candidate_cov = cand_side.coverage
  combined_tiers = comb_side.tier_ps
  return {
      "baseline_scope_shape_share": baseline_cov["tier_shares"][
          _MATCH_SCOPE_AND_SHAPE
      ],
      "baseline_total_ms": baseline_cov["total_self_time_ms"],
      "baseline_unmatched_share": baseline_cov["tier_shares"][_MATCH_UNMATCHED],
      "candidate_scope_shape_share": candidate_cov["tier_shares"][
          _MATCH_SCOPE_AND_SHAPE
      ],
      "candidate_total_ms": candidate_cov["total_self_time_ms"],
      "candidate_unmatched_share": candidate_cov["tier_shares"][
          _MATCH_UNMATCHED
      ],
      "class_share": combined_tiers[_MATCH_CLASS] / combined_ps,
      "combined_total_ms": comb_side.coverage["total_self_time_ms"],
      "matched_anchor_count": alignment.matched,
      "matched_share": (combined_ps - comb_side.unmatched_ps) / combined_ps,
      "scope_rollup_share": combined_tiers[_MATCH_SCOPE_ROLLUP] / combined_ps,
      "scope_shape_share": combined_tiers[_MATCH_SCOPE_AND_SHAPE] / combined_ps,
      "scope_share": combined_tiers[_MATCH_SCOPE] / combined_ps,
      "shape_share": combined_tiers[_MATCH_SHAPE] / combined_ps,
      "unmatched_baseline_anchor_count": alignment.unmatched_base,
      "unmatched_candidate_anchor_count": alignment.unmatched_cand,
      "unmatched_share": combined_tiers[_MATCH_UNMATCHED] / combined_ps,
  }


def _collect_null_reasons(
    *,
    summary_is_null: bool,
    sides: Sequence[tuple[str, _ComputedTierCoverage]],
) -> dict[str, str]:
  """Returns null-reason entries for empty summary or share groups."""
  reasons: dict[str, str] = {}
  if summary_is_null:
    reasons["summary"] = _REASON_NO_COMBINED_TIME
  for label, side in sides:
    if side.total_ps <= 0:
      reasons[f"coverage.{label}.tier_shares"] = _REASON_NO_SIDE_TIME
    if side.anchor_total_ps <= 0:
      reasons[f"coverage.{label}.anchor_tier_shares"] = _REASON_NO_ANCHOR_TIME
  return reasons


def _assemble_coverage_payload(
    *,
    trace_a: str,
    trace_b: str,
    alignment: _AnchorAlignment,
    rollup: _ScopeRollup,
    base_side: _ComputedTierCoverage,
    cand_side: _ComputedTierCoverage,
    comb_side: _ComputedTierCoverage,
    summary: CoverageSummary | None,
) -> DiffCoverageResult:
  """Builds the top-level ordered diff coverage dict with capped row lists."""
  return {
      "anchor_pair_count": len(alignment.rows),
      "anchor_pairs": alignment.rows[:MAX_REPORTED_ROWS],
      "anchor_pairs_truncated": len(alignment.rows) > MAX_REPORTED_ROWS,
      "coverage": {
          "baseline": base_side.coverage,
          "candidate": cand_side.coverage,
          "combined": comb_side.coverage,
      },
      "matched_anchor_count": alignment.matched,
      "scope_region_count": len(rollup.rows),
      "scope_regions": rollup.rows[:MAX_REPORTED_ROWS],
      "scope_regions_truncated": len(rollup.rows) > MAX_REPORTED_ROWS,
      "summary": summary,
      "trace_a": trace_a,
      "trace_b": trace_b,
      "unmatched_baseline_anchor_count": alignment.unmatched_base,
      "unmatched_candidate_anchor_count": alignment.unmatched_cand,
  }


def compute_diff_coverage(
    baseline: ExtractedSide,
    candidate: ExtractedSide,
    *,
    trace_a: str,
    trace_b: str,
    max_cells: int = MAX_ALIGNMENT_CELLS,
) -> DiffCoverageResult:
  """Aligns two extracted traces and computes ordered diff tier coverage.

  Args:
    baseline: Extracted baseline trace.
    candidate: Extracted candidate trace.
    trace_a: Display label for the baseline trace.
    trace_b: Display label for the candidate trace.
    max_cells: Maximum allowed DP cells per anchor class. The default cap limits
      memory (256 MiB), not wall time. In pure Python, a grid near the cap may
      take several minutes.

  Returns:
    Ordered diff coverage payload with baseline, candidate, and combined tier
    coverage, a flat summary (None when combined self time is zero), top 50
    anchor_pairs, top 50 scope_regions, match counts, and optional
    meta.null_reasons when any summary or share group is null.

  Raises:
    ValueError: If max_cells is negative or any anchor class exceeds max_cells.
  """
  alignment = _align_anchors_by_class(
      baseline.anchors, candidate.anchors, max_cells=max_cells
  )
  rollup = _merge_scope_regions(baseline.scopes, candidate.scopes)
  base_side, cand_side, comb_side = _build_all_coverages(alignment, rollup)
  summary = _format_coverage_summary(
      base_side=base_side,
      cand_side=cand_side,
      comb_side=comb_side,
      alignment=alignment,
  )
  reasons = _collect_null_reasons(
      summary_is_null=summary is None,
      sides=(
          ("baseline", base_side),
          ("candidate", cand_side),
          ("combined", comb_side),
      ),
  )
  result = _assemble_coverage_payload(
      trace_a=trace_a,
      trace_b=trace_b,
      alignment=alignment,
      rollup=rollup,
      base_side=base_side,
      cand_side=cand_side,
      comb_side=comb_side,
      summary=summary,
  )
  if reasons:
    result["meta"] = {"null_reasons": reasons}
  return result
