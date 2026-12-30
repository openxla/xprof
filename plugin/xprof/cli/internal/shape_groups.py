"""Self-time rollups grouped by HLO proto shape for XLA device operations.

This module reads XLA Ops events with positive duration and positive self time
across all TPU and GPU device planes. It groups each event by its layout-free
(opcode, operand_shapes, result_shape, dtype) tuple from HloProto messages.
It never parses shapes from event text. Events without a complete known proto
shape count under unshaped_reasons.
"""

from __future__ import annotations

import array
import bisect
import collections
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence, Set as AbstractSet
import dataclasses
import functools
import itertools
import logging
import math
import pathlib
import re
import statistics
import types
from typing import Any, TypeAlias, TypedDict

from google.protobuf import message as proto_message

from xprof.cli.internal.oss import descriptor_sets
from xprof.protobuf import op_stats_pb2

SHAPE_VARIANCE_MIN_COUNT = 10
SHAPE_HIGH_VARIANCE_COV = 1.0
POPULATION_STD_LABEL = "population"
UNSHAPED_REASON_ORDER = (
    "no_hlo_proto",
    "no_module",
    "instruction_not_found",
    "missing_shape",
)

_PICOSECONDS_PER_MS = 1e9
_PICOSECONDS_PER_NS = 1000
_STANDALONE_HLO_EXTENSIONS = (".hlo_proto.pb", ".hlo.pb")
_HLO_DESCRIPTOR_SET_FILENAME = "hlo_descriptor_set.pb"
_HLO_PROTO_MESSAGE = "xla.HloProto"
_PRIMITIVE_TYPE_ENUM = "xla.PrimitiveType"
_INVALID_PRIMITIVE_NAME = "PRIMITIVE_TYPE_INVALID"
_TUPLE_PRIMITIVE_NAME = "TUPLE"
_EMPTY_MODULE_MARKER = "NO_MODULE"
_MIN_SUFFIX_ID_DIGITS = 10
_LOWER_HEX_DIGITS = frozenset("0123456789abcdef")

_TPU_PLANE_PREFIX = "/device:TPU:"
_GPU_PLANE_PREFIX = "/device:GPU:"
_HOST_METADATA_PLANE_NAME = "/host:metadata"
_TASK_ENV_PLANE_NAME = "Task Environment"
_EMBEDDED_HLO_STAT_NAME = "Hlo Proto"
_CORE_DETAILS_STAT_NAME = "core_details"
_XLA_OPS_LINE = "XLA Ops"
_XLA_MODULES_LINE = "XLA Modules"
_STREAM_LINE_PREFIX = "Stream #"
_MODULE_TF_OP_PREFIX = "XlaModule:"
_GPU_FALLBACK_KEYWORDS = ("Compute", "Memcpy", "Memset")
_GPU_TRANSFER_MARKERS = ("MemcpyH2D", "MemcpyD2H")

_WINDOW_SLACK_NS = 1_000_000_000
_EPOCH_TIMESTAMP_NS = 1 << 50
_OFFSET_LIMIT_PS = _EPOCH_TIMESTAMP_NS * _PICOSECONDS_PER_NS
_MAX_SIGNED_64 = (1 << 63) - 1
_UINT64_MOD = 1 << 64
_STREAM_MERGE_GAP_PS = 20_000_000
_MAX_GPU_RUN_GAP_PS = 10_000_000_000

_TPU_STAT_NAMES = frozenset({"program_id"})
_GPU_STAT_NAMES = frozenset({"hlo_op", "hlo_module", "program_id", "tf_op"})
_TRAILING_PID_RE = re.compile(r".*\(([0-9]+)\)\s*", re.DOTALL)
_EMPTY_INDICES: frozenset[int] = frozenset()

_REASON_NO_BUSY_TIME = "no_busy_time: no XLA Ops event has positive self time"
_REASON_NO_SHAPED = "no_shaped_groups: no event resolved to an HLO proto shape"
_REASON_NO_ELIGIBLE = (
    "no_group_above_min_count: no shape group has count >"
    f" {SHAPE_VARIANCE_MIN_COUNT}"
)

# Enum names in xla.PrimitiveType whose XLA dtype label is not plain lowercase.
_PRIMITIVE_LABEL_OVERRIDES: Mapping[str, str] = types.MappingProxyType({
    "OPAQUE_TYPE": "opaque",
})

_StatScalar: TypeAlias = int | float | str
_StatMap: TypeAlias = Mapping[str, _StatScalar | None]
_GpuAttrKey: TypeAlias = tuple[
    str, _StatScalar | None, _StatScalar | None, _StatScalar | None, str
]
_OpMemoKey: TypeAlias = tuple[_StatScalar | None, str | None, str, str]
_ShapeSortTuple: TypeAlias = tuple[str, list[str], str, str]
_SubcompEntries: TypeAlias = Sequence[tuple[str, str]]
_GpuAliasEntry: TypeAlias = tuple[
    str, dict[str, str], dict[str, list[tuple[str, str]]]
]
_HLO_READ_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    proto_message.DecodeError,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ShapeKey:
  """Grouping identity for one HLO instruction without layout details.

  Attributes:
    opcode: Opcode string read from HloInstructionProto.
    operand_shapes: Formatted operand shapes without layouts, in input order.
    result_shape: Formatted output shape without layout.
    dtype: Output element dtype name, or 'tuple' when the output is a tuple.
  """

  opcode: str
  operand_shapes: tuple[str, ...]
  result_shape: str
  dtype: str

  @property
  def signature(self) -> str:
    """Comma-joined input shapes followed by '->' and the output shape."""
    joined_inputs = ",".join(self.operand_shapes)
    return f"{joined_inputs}->{self.result_shape}"


class ShapeGroupStats(TypedDict):
  """Aggregated self-time statistics for one distinct HLO shape group.

  Attributes:
    count: Count of events with positive self time in the group.
    cov: Population coefficient of variation (std divided by mean).
    dtype: Output element dtype name, or 'tuple' when the output is a tuple.
    example_instruction: Smallest instruction name in lexicographic order.
    high_variance: True only when count > 10 and cov > 1.0.
    instruction_count: Number of distinct (program_id, instruction_name) pairs.
    max_ms: Largest event self time in milliseconds, unrounded.
    mean_ms: Average event self time in milliseconds, unrounded.
    median_ms: Median event self time in milliseconds, unrounded.
    min_ms: Smallest event self time in milliseconds, unrounded.
    opcode: Opcode string read from HloInstructionProto.
    operand_shapes: Formatted operand shapes without layouts, in input order.
    result_shape: Formatted output shape without layout.
    shape_signature: Comma-joined input shapes, '->', and the output shape.
    std_ms: Population standard deviation (ddof = 0) in milliseconds.
    sum_ms: Total self time for the group in milliseconds, unrounded.
  """

  count: int
  cov: float
  dtype: str
  example_instruction: str
  high_variance: bool
  instruction_count: int
  max_ms: float
  mean_ms: float
  median_ms: float
  min_ms: float
  opcode: str
  operand_shapes: list[str]
  result_shape: str
  shape_signature: str
  std_ms: float
  sum_ms: float


class UnshapedReasonTally(TypedDict):
  """Totals for events that share one unshaped classification reason.

  Attributes:
    event_count: Count of positive-self-time events assigned to this reason.
    self_time_ms: Summed self time for those events in milliseconds.
  """

  event_count: int
  self_time_ms: float


class ShapeThresholds(TypedDict):
  """Strict bounds that control the high_variance flag.

  Attributes:
    high_variance_cov: Exclusive lower bound on cov.
    min_count_exclusive: Exclusive lower bound on event count.
  """

  high_variance_cov: float
  min_count_exclusive: int


class ShapeGroupsMeta(TypedDict):
  """Metadata attached when one or more top-level fields are None.

  Attributes:
    null_reasons: Reason string for each top-level field whose value is None.
  """

  null_reasons: dict[str, str]


class _ShapeGroupsRequired(TypedDict):
  """Required fields of a shape-grouped self-time payload."""

  group_count: int
  groups: list[ShapeGroupStats]
  has_hlo_proto: bool
  high_variance_count: int
  high_variance_groups: list[ShapeGroupStats]
  num_occurrences_gt1_count: int
  shaped_event_count: int
  shaped_self_time_ms: float
  std_definition: str
  thresholds: ShapeThresholds
  top_by_cov: ShapeGroupStats | None
  top_by_cov_all: ShapeGroupStats | None
  total_self_time_ms: float
  unshaped_event_count: int
  unshaped_fraction: float | None
  unshaped_reasons: dict[str, UnshapedReasonTally]
  unshaped_self_time_ms: float


class ShapeGroupsResult(_ShapeGroupsRequired, total=False):
  """Session-wide self-time summary grouped by HLO proto shape.

  Attributes:
    group_count: Total distinct shape groups before any limit slice.
    groups: Groups ordered by descending total self time, then shape key.
    has_hlo_proto: True when at least one usable HLO proto exists.
    high_variance_count: Number of groups with high_variance equal to True.
    high_variance_groups: High-variance groups ordered by descending cov.
    num_occurrences_gt1_count: Raw aggregated op events with positive duration
      and num_occurrences > 1.
    shaped_event_count: Count of positive-self-time events with a known shape.
    shaped_self_time_ms: Total self time of shaped events in milliseconds.
    std_definition: Standard deviation mode, always 'population'.
    thresholds: Strict bounds that control the high_variance flag.
    top_by_cov: Highest-cov group with count > 10, or None when none qualifies.
    top_by_cov_all: Highest-cov group over all groups, or None when empty.
    total_self_time_ms: Combined shaped and unshaped self time in milliseconds.
    unshaped_event_count: Count of positive-self-time events without a shape.
    unshaped_fraction: Unshaped share of total self time, or None when total
      self time is zero.
    unshaped_reasons: Per-reason counts and self times in check order.
    unshaped_self_time_ms: Total self time of unshaped events in milliseconds.
    groups_truncated: Optional flag set when a caller slices groups to a limit.
    meta: Optional metadata with null_reasons when any top-level field is None.
  """

  groups_truncated: bool
  meta: ShapeGroupsMeta


@dataclasses.dataclass(frozen=True, slots=True)
class _TimedOp:
  """Decoded XLA Ops event with a positive duration."""

  name: str
  display_name: str
  start_ps: int
  duration_ps: int
  program_id: _StatScalar | None
  hlo_module: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _ModuleSpan:
  """Decoded XLA Modules interval with a positive duration."""

  name: str
  start_ps: int
  end_ps: int


@dataclasses.dataclass(frozen=True, slots=True)
class _TaggedSpan:
  """Module interval paired with the index of its source line."""

  span: _ModuleSpan
  line_index: int


@dataclasses.dataclass(slots=True)
class _MergedInvocation:
  """GPU module invocation combined across distinct stream lines."""

  name: str
  start_ps: int
  end_ps: int
  lines: set[int]


@dataclasses.dataclass(frozen=True, slots=True)
class _ActiveInterval:
  """Enclosing event held on the self-time nesting stack."""

  index: int
  end_ps: int


@dataclasses.dataclass(frozen=True, slots=True)
class _RankedBin:
  """Finished group statistics paired with the exact integer sum in ps."""

  total_ps: int
  stats: ShapeGroupStats


@dataclasses.dataclass(frozen=True, slots=True)
class _RankedRollup:
  """Sorted group views derived from all collected sample bins."""

  groups: list[ShapeGroupStats]
  by_cov: list[ShapeGroupStats]
  qualified: list[ShapeGroupStats]
  flagged: list[ShapeGroupStats]


@dataclasses.dataclass(frozen=True, slots=True)
class _IndexedInstruction:
  """HloInstructionProto paired with its computation's id-to-instruction map."""

  instruction: Any
  peers_by_id: Mapping[int, Any]


@dataclasses.dataclass(frozen=True, slots=True)
class _GpuLookupTables:
  """Per-module tables that map GPU kernel names to HLO instructions."""

  instructions: Mapping[str, Mapping[str, str]]
  call_subcomps: Mapping[str, Mapping[str, _SubcompEntries]]


@dataclasses.dataclass(frozen=True, slots=True)
class _GpuStreamContext:
  """Shared metadata and caches for decoding GPU stream lines on one plane."""

  stat_meta: Mapping[int, Any]
  event_meta: Mapping[int, Any]
  wanted_ids: Mapping[int, str]
  gpu_tables: _GpuLookupTables
  meta_cache: MutableMapping[int, _StatMap]
  attr_cache: MutableMapping[_GpuAttrKey, str]


@dataclasses.dataclass(frozen=True, slots=True)
class _ResolvedOp:
  """Cached program identity, label, and shape outcome for one event key."""

  pid_text: str | None
  op_label: str
  shape_key: ShapeKey | None
  reason: str | None


@dataclasses.dataclass
class _ShapeSampleBin:
  """Stored self-time samples and instruction names for one shape key."""

  first_name: str
  durations_ps: array.array[int] = dataclasses.field(
      default_factory=lambda: array.array("q")
  )
  seen_ops: set[tuple[str | None, str]] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class _ShapeFoldState:
  """Mutable rollup totals gathered across all tracked device planes."""

  bins: dict[ShapeKey, _ShapeSampleBin] = dataclasses.field(
      default_factory=dict
  )
  unshaped_counts: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  unshaped_ps: collections.Counter[str] = dataclasses.field(
      default_factory=collections.Counter
  )
  shaped_events: int = 0
  shaped_total_ps: int = 0
  multi_occ_gt1: int = 0


@functools.cache
def hlo_proto_class() -> type[Any]:
  """Returns the xla.HloProto message class built in a private pool.

  Raises:
    FileNotFoundError: If hlo_descriptor_set.pb is missing from package data.
  """
  return descriptor_sets.message_class(
      descriptor_sets.read_descriptor_set(
          descriptor_sets.__package__, _HLO_DESCRIPTOR_SET_FILENAME
      ),
      _HLO_PROTO_MESSAGE,
  )


@functools.cache
def _primitive_type_enum() -> Any:
  """Returns the xla.PrimitiveType enum descriptor from hlo_proto_class()."""
  return hlo_proto_class().DESCRIPTOR.file.pool.FindEnumTypeByName(
      _PRIMITIVE_TYPE_ENUM
  )


@functools.cache
def _primitive_dtype_labels() -> Mapping[int, str]:
  """Maps valid xla.PrimitiveType numbers to lowercase XLA dtype names."""
  labels: dict[int, str] = {}
  for entry in _primitive_type_enum().values:
    if entry.name == _INVALID_PRIMITIVE_NAME:
      continue
    labels[entry.number] = _PRIMITIVE_LABEL_OVERRIDES.get(
        entry.name, entry.name.lower()
    )
  return types.MappingProxyType(labels)


@functools.cache
def _tuple_primitive_id() -> int:
  """Returns the xla.PrimitiveType.TUPLE enum number."""
  return int(
      _primitive_type_enum().values_by_name[_TUPLE_PRIMITIVE_NAME].number
  )


def _trim_hex_suffix(text: str, *, after_paren: bool) -> str:
  """Drops a trailing dot and eight lowercase hex characters when present."""
  required_len = 12 if after_paren else 10
  if len(text) < required_len:
    return text
  dot_pos = len(text) - 9
  if text[dot_pos] != "." or (after_paren and text[dot_pos - 1] != ")"):
    return text
  if all(char in _LOWER_HEX_DIGITS for char in text[dot_pos + 1 :]):
    return text[:dot_pos]
  return text


def _is_ascii_digits(text: str) -> bool:
  """Returns True when `text` is non-empty and contains only ASCII digits."""
  return bool(text) and text.isascii() and text.isdigit()


def _split_trailing_pid_suffix(raw: str) -> tuple[str, str | None]:
  """Splits a trailing ASCII-digit '(<pid>)' suffix, or returns (raw, None)."""
  trimmed = raw.rstrip()
  if trimmed.endswith(")"):
    open_pos = trimmed.rfind("(")
    if open_pos > 0:
      bare = trimmed[:open_pos].strip()
      token = trimmed[open_pos + 1 : -1]
      if bare and _is_ascii_digits(token):
        return bare, token
  return raw, None


def _split_module_label(raw: str) -> tuple[str, str | None]:
  """Splits a module key or file stem into (bare_name, program_id)."""
  cleaned = _trim_hex_suffix(raw.strip(), after_paren=True)
  bare, token = _split_trailing_pid_suffix(cleaned)
  if token is not None:
    return bare, token
  sep_pos = cleaned.rfind("_")
  if sep_pos > 0:
    token = cleaned[sep_pos + 1 :]
    if _is_ascii_digits(token) and len(token) >= _MIN_SUFFIX_ID_DIGITS:
      return cleaned[:sep_pos], token
  return _trim_hex_suffix(cleaned, after_paren=False), None


def _strip_hlo_extension(filename: str) -> str | None:
  """Removes a known standalone HLO proto suffix, or returns None."""
  for ext in _STANDALONE_HLO_EXTENSIONS:
    if filename.endswith(ext):
      return filename[: -len(ext)]
  return None


def _read_standalone_hlo_protos(
    session_dir: pathlib.Path, hlo_proto_cls: type[Any]
) -> dict[str, Any] | None:
  """Reads standalone HLO proto files, or returns None when none exist."""
  try:
    if not session_dir.is_dir():
      return None
    proto_files = sorted(
        entry
        for entry in session_dir.iterdir()
        if entry.is_file() and _strip_hlo_extension(entry.name) is not None
    )
  except OSError as e:
    logging.warning("Could not list HLO protos in %r: %r", session_dir, e)
    return None
  if not proto_files:
    return None
  loaded: dict[str, Any] = {}
  for proto_path in proto_files:
    stem = _strip_hlo_extension(proto_path.name)
    if stem is None:
      continue
    try:
      message = hlo_proto_cls()
      message.ParseFromString(proto_path.read_bytes())
    except _HLO_READ_ERRORS as e:
      logging.warning(
          "Skipping unreadable HLO proto %r: %r", proto_path.name, e
      )
      continue
    loaded[stem] = message
  return dict(sorted(loaded.items()))


def _collect_embedded_hlo_protos(
    xspace: Any, hlo_proto_cls: type[Any], out: MutableMapping[str, Any]
) -> None:
  """Adds embedded /host:metadata HloProto blobs to `out` (first wins)."""
  for plane in xspace.planes:
    if plane.name != _HOST_METADATA_PLANE_NAME:
      continue
    hlo_stat_ids = {
        stat_id
        for stat_id, meta in plane.stat_metadata.items()
        if meta.name == _EMBEDDED_HLO_STAT_NAME
    }
    if not hlo_stat_ids:
      continue
    for event_meta in plane.event_metadata.values():
      if event_meta.name in out:
        continue
      for stat in event_meta.stats:
        if stat.metadata_id not in hlo_stat_ids or not stat.bytes_value:
          continue
        try:
          message = hlo_proto_cls()
          message.ParseFromString(stat.bytes_value)
        except _HLO_READ_ERRORS as e:
          logging.warning(
              "Skipping unreadable embedded HLO proto %r: %r",
              event_meta.name,
              e,
          )
          continue
        out[event_meta.name] = message
        break


def _filter_usable_protos(raw_protos: Mapping[str, Any]) -> dict[str, Any]:
  """Drops the NO_MODULE placeholder and protos with no computations."""
  return {
      module_key: message
      for module_key, message in sorted(raw_protos.items())
      if module_key != _EMPTY_MODULE_MARKER and message.hlo_module.computations
  }


class _ProtoShapeCatalog:
  """Indexes HLO instructions by program ID, then unique bare module name."""

  def __init__(self, usable_protos: Mapping[str, Any]):
    """Builds lookup tables from sorted usable HloProto messages."""
    self._by_program_id: dict[tuple[str, str], _IndexedInstruction] = {}
    self._by_unique_name: dict[tuple[str, str], _IndexedInstruction] = {}
    self._program_ids: set[str] = set()
    self._unique_names: set[str] = set()
    self._non_empty = bool(usable_protos)

    labels: dict[str, tuple[str, str | None]] = {}
    bare_counts: collections.Counter[str] = collections.Counter()
    for module_key, message in usable_protos.items():
      bare_name, _ = _split_module_label(message.hlo_module.name or module_key)
      _, module_id = _split_module_label(module_key)
      labels[module_key] = (bare_name, module_id)
      bare_counts[bare_name] += 1

    for module_key, message in usable_protos.items():
      bare_name, module_id = labels[module_key]
      unique_name = bare_name if bare_counts[bare_name] == 1 else None
      self._add_module(message, module_id=module_id, unique_name=unique_name)

  def _add_module(
      self, message: Any, *, module_id: str | None, unique_name: str | None
  ) -> None:
    """Registers all instructions of one HloProto (first entry wins)."""
    if module_id is not None:
      self._program_ids.add(module_id)
    if unique_name is not None:
      self._unique_names.add(unique_name)
    for computation in message.hlo_module.computations:
      peers = {node.id: node for node in computation.instructions}
      for node in computation.instructions:
        record = _IndexedInstruction(instruction=node, peers_by_id=peers)
        op_name = node.name.lstrip("%")
        if module_id is not None:
          self._by_program_id.setdefault((module_id, op_name), record)
        if unique_name is not None:
          self._by_unique_name.setdefault((unique_name, op_name), record)

  @property
  def is_populated(self) -> bool:
    """True when at least one usable HloProto is present."""
    return self._non_empty

  def contains_module(self, *, pid: str | None, bare_name: str) -> bool:
    """Returns True when `pid` or a unique `bare_name` is registered."""
    if pid is not None and pid in self._program_ids:
      return True
    return bare_name in self._unique_names

  def find_instruction(
      self, *, pid: str | None, bare_name: str, op_label: str
  ) -> _IndexedInstruction | None:
    """Looks up an instruction by program ID, then unique bare module name."""
    stripped = op_label.lstrip("%")
    if pid is not None:
      found = self._by_program_id.get((pid, stripped))
      if found is not None:
        return found
    return self._by_unique_name.get((bare_name, stripped))


def _extract_gpu_module_maps(
    message: Any,
) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
  """Extracts instruction and called-computation maps for one HloProto."""
  comps_by_id = {
      computation.id: computation
      for computation in message.hlo_module.computations
  }
  names_by_alias: dict[str, str] = {}
  calls_by_alias: dict[str, list[tuple[str, str]]] = {}
  for computation in message.hlo_module.computations:
    for node in computation.instructions:
      names_by_alias[node.name] = node.name
      names_by_alias[node.name.replace(".", "_")] = node.name
      sub_items: list[tuple[str, str]] = []
      for called_id in node.called_computation_ids:
        called = comps_by_id.get(called_id)
        if called is None:
          continue
        for sub_node in called.instructions:
          op_name = (
              sub_node.metadata.op_name if sub_node.HasField("metadata") else ""
          )
          sub_items.append((sub_node.name, op_name))
      if sub_items:
        calls_by_alias[node.name] = sub_items
        calls_by_alias[node.name.replace(".", "_")] = sub_items
  return names_by_alias, calls_by_alias


def _build_gpu_tables(usable_protos: Mapping[str, Any]) -> _GpuLookupTables:
  """Builds GPU kernel-name and called-computation tables from HloProtos."""
  name_tables: dict[str, dict[str, str]] = {}
  call_tables: dict[str, dict[str, list[tuple[str, str]]]] = {}
  fp_aliases: list[_GpuAliasEntry] = []
  id_aliases: list[_GpuAliasEntry] = []
  bare_aliases: list[_GpuAliasEntry] = []
  for key, proto in usable_protos.items():
    name_map, call_map = _extract_gpu_module_maps(proto)
    mod_name = proto.hlo_module.name
    # Skip empty keys so kernels without hlo_module never match "".
    for exact in (key, mod_name):
      if exact:
        name_tables[exact] = name_map
        call_tables[exact] = call_map
    bare, _ = _split_module_label(mod_name or key)
    key_bare, fingerprint = _split_module_label(key)
    if bare and fingerprint is not None:
      fp_aliases.append((f"{bare}({fingerprint})", name_map, call_map))
    if mod_name:
      id_aliases.append(
          (f"{mod_name}({proto.hlo_module.id})", name_map, call_map)
      )
    for fallback in (bare, key_bare):
      if fallback:
        bare_aliases.append((fallback, name_map, call_map))
  # Add derived aliases in priority order so exact keys always win.
  for alias, name_map, call_map in (*fp_aliases, *id_aliases, *bare_aliases):
    name_tables.setdefault(alias, name_map)
    call_tables.setdefault(alias, call_map)
  return _GpuLookupTables(instructions=name_tables, call_subcomps=call_tables)


def _shape_is_tuple(shape_proto: Any) -> bool:
  """Returns True when a ShapeProto represents a tuple."""
  return (
      bool(shape_proto.tuple_shapes)
      or shape_proto.element_type == _tuple_primitive_id()
  )


def _render_shape_text(shape_proto: Any) -> str | None:
  """Renders a ShapeProto without layout, or returns None on unknown dtypes."""
  if _shape_is_tuple(shape_proto):
    rendered_parts: list[str] = []
    for element in shape_proto.tuple_shapes:
      rendered = _render_shape_text(element)
      if rendered is None:
        return None
      rendered_parts.append(rendered)
    return f"({', '.join(rendered_parts)})"
  dtype_label = _primitive_dtype_labels().get(shape_proto.element_type)
  if dtype_label is None:
    return None
  dims = ",".join(str(dim) for dim in shape_proto.dimensions)
  return f"{dtype_label}[{dims}]"


def _build_shape_key(
    node: Any, peers_by_id: Mapping[int, Any]
) -> ShapeKey | None:
  """Builds a ShapeKey when the result and every operand have known shapes."""
  if not node.opcode or not node.HasField("shape"):
    return None
  output_text = _render_shape_text(node.shape)
  if output_text is None:
    return None
  dtype_label = (
      "tuple"
      if _shape_is_tuple(node.shape)
      else _primitive_dtype_labels().get(node.shape.element_type)
  )
  if dtype_label is None:
    return None
  input_texts: list[str] = []
  for input_id in node.operand_ids:
    input_node = peers_by_id.get(input_id)
    if input_node is None or not input_node.HasField("shape"):
      return None
    rendered = _render_shape_text(input_node.shape)
    if rendered is None:
      return None
    input_texts.append(rendered)
  return ShapeKey(
      opcode=node.opcode,
      operand_shapes=tuple(input_texts),
      result_shape=output_text,
      dtype=dtype_label,
  )


def _classify_instruction_shape(
    catalog: _ProtoShapeCatalog,
    *,
    pid: str | None,
    bare_name: str,
    op_label: str,
) -> tuple[ShapeKey | None, str | None]:
  """Returns either a resolved ShapeKey or the first matching unshaped reason."""
  if not catalog.is_populated:
    return (None, "no_hlo_proto")
  record = catalog.find_instruction(
      pid=pid, bare_name=bare_name, op_label=op_label
  )
  if record is None:
    if catalog.contains_module(pid=pid, bare_name=bare_name):
      return (None, "instruction_not_found")
    return (None, "no_module")
  shape_key = _build_shape_key(record.instruction, record.peers_by_id)
  if shape_key is None:
    return (None, "missing_shape")
  return (shape_key, None)


def _has_numeric_plane_suffix(name: str, prefix: str) -> bool:
  """Returns True when `name` is `prefix` followed only by ASCII digits."""
  if not name.startswith(prefix):
    return False
  return _is_ascii_digits(name[len(prefix) :])


def _is_gpu_device_plane(plane: Any) -> bool:
  """Returns True for a numbered GPU device plane."""
  return _has_numeric_plane_suffix(plane.name, _GPU_PLANE_PREFIX)


def _read_stat_bytes(stat_proto: Any, stat_table: Mapping[int, Any]) -> bytes:
  """Reads raw bytes from a bytes, string, or ref XStat value."""
  match stat_proto.WhichOneof("value"):
    case "bytes_value":
      return bytes(stat_proto.bytes_value)
    case "str_value":
      return stat_proto.str_value.encode("utf-8")
    case "ref_value":
      target = stat_table.get(stat_proto.ref_value)
      return target.name.encode("utf-8") if target is not None else b""
    case _:
      return b""


def _plane_marks_sparse_core(plane: Any) -> bool:
  """Returns True when a TPU plane's core_details stat marks a SparseCore."""
  is_sparse = False
  stat_table = plane.stat_metadata
  for stat_proto in plane.stats:
    stat_info = stat_table.get(stat_proto.metadata_id)
    if stat_info is None or stat_info.name != _CORE_DETAILS_STAT_NAME:
      continue
    details = op_stats_pb2.CoreDetails()
    try:
      details.ParseFromString(_read_stat_bytes(stat_proto, stat_table))
    except proto_message.DecodeError as e:
      logging.warning(
          "Ignoring unreadable core_details on %r: %r", plane.name, e
      )
      is_sparse = False
      continue
    is_sparse = details.is_sparse_core
  return is_sparse


def _is_tracked_device_plane(plane: Any) -> bool:
  """Returns True for a numbered non-SparseCore TPU or GPU device plane."""
  if _is_gpu_device_plane(plane):
    return True
  return _has_numeric_plane_suffix(
      plane.name, _TPU_PLANE_PREFIX
  ) and not _plane_marks_sparse_core(plane)


def _locate_line(plane: Any, line_name: str) -> Any | None:
  """Returns the first line on `plane` with `line_name`, or None."""
  for line in plane.lines:
    if line.name == line_name:
      return line
  return None


def _read_task_env_ns(xspace: Any, stat_name: str) -> int | None:
  """Reads a non-zero integer timestamp stat from Task Environment."""
  for plane in xspace.planes:
    if plane.name != _TASK_ENV_PLANE_NAME:
      continue
    for stat in plane.stats:
      stat_info = plane.stat_metadata.get(stat.metadata_id)
      if stat_info is not None and stat_info.name == stat_name:
        raw_ns = stat.uint64_value or stat.int64_value
        return int(raw_ns) if raw_ns != 0 else None
  return None


def _profile_span_ns(xspace: Any) -> int | None:
  """Returns the positive capture length in nanoseconds, or None."""
  start_ns = _read_task_env_ns(xspace, "profile_start_time")
  stop_ns = _read_task_env_ns(xspace, "profile_stop_time")
  if start_ns is None or stop_ns is None or stop_ns <= start_ns:
    return None
  return stop_ns - start_ns


def _exceeds_offset_limit(offset_ps: int, duration_ps: int) -> bool:
  """Returns True when an event start or end falls outside the offset bound."""
  stop_ps = offset_ps + duration_ps
  return abs(offset_ps) > _OFFSET_LIMIT_PS or abs(stop_ps) > _OFFSET_LIMIT_PS


def _latest_valid_end_ps(xspace: Any, limit_ps: int) -> int | None:
  """Returns the latest in-bound event end in ps, or None on mixed clocks."""
  latest_end: int | None = None
  clocks: set[bool] = set()
  for plane in xspace.planes:
    for line in plane.lines:
      if not line.events:
        continue
      clocks.add(line.timestamp_ns >= _EPOCH_TIMESTAMP_NS)
      if len(clocks) > 1:
        return None
      base_ps = line.timestamp_ns * _PICOSECONDS_PER_NS
      for item in line.events:
        offset_ps = item.offset_ps
        duration_ps = item.duration_ps
        if duration_ps > limit_ps or _exceeds_offset_limit(
            offset_ps, duration_ps
        ):
          continue
        stop_ps = base_ps + offset_ps + duration_ps
        if latest_end is None or stop_ps > latest_end:
          latest_end = stop_ps
  return latest_end


class _SuspectFilter:
  """Lazy per-file filter for outlier events that leaves the XSpace intact.

  It scans the full file for the latest in-bound end only when a read line
  holds an event past the capture duration bound or offset limit.
  """

  def __init__(self, xspace: Any):
    """Stores the capture duration bound for one XSpace."""
    self._xspace = xspace
    span_ns = _profile_span_ns(xspace)
    if span_ns is None:
      self._limit_ps: int | None = None
    else:
      bound_ns = max(2 * span_ns, span_ns + _WINDOW_SLACK_NS)
      self._limit_ps = min(_PICOSECONDS_PER_NS * bound_ns, _MAX_SIGNED_64)
    self._end_computed = False
    self._latest_end_ps: int | None = None

  def excluded_indices(self, line: Any) -> AbstractSet[int]:
    """Returns indices of suspect events on `line`."""
    limit_ps = self._limit_ps
    if limit_ps is None:
      return _EMPTY_INDICES
    suspect_ids: list[int] = []
    for i, item in enumerate(line.events):
      if item.duration_ps > limit_ps or _exceeds_offset_limit(
          item.offset_ps, item.duration_ps
      ):
        suspect_ids.append(i)
    if not suspect_ids:
      return _EMPTY_INDICES
    if not self._end_computed:
      self._latest_end_ps = _latest_valid_end_ps(self._xspace, limit_ps)
      self._end_computed = True
    latest_end = self._latest_end_ps
    if latest_end is None:
      return _EMPTY_INDICES
    base_ps = line.timestamp_ns * _PICOSECONDS_PER_NS
    excluded: set[int] = set()
    for i in suspect_ids:
      item = line.events[i]
      offset_ps = item.offset_ps
      duration_ps = item.duration_ps
      if _exceeds_offset_limit(offset_ps, duration_ps) or (
          duration_ps > limit_ps
          and base_ps + offset_ps + duration_ps > latest_end
      ):
        excluded.add(i)
    return excluded


def _effective_duration_ps(event_proto: Any) -> int:
  """Returns 0 for aggregated num_occurrences events, else raw duration_ps."""
  if event_proto.WhichOneof("data") == "num_occurrences":
    return 0
  return event_proto.duration_ps


def _read_stat_scalar(
    stat_proto: Any, stat_table: Mapping[int, Any]
) -> _StatScalar | None:
  """Reads one XStat value into a scalar, or returns None when unset."""
  match stat_proto.WhichOneof("value"):
    case "double_value":
      return stat_proto.double_value
    case "uint64_value":
      return stat_proto.uint64_value
    case "int64_value":
      return stat_proto.int64_value
    case "str_value":
      return stat_proto.str_value
    case "ref_value":
      target = stat_table.get(stat_proto.ref_value)
      if target is not None and target.name:
        return target.name
      return str(stat_proto.ref_value)
    case "bytes_value":
      return f"<{len(stat_proto.bytes_value)} bytes>"
    case _:
      return None


def _select_stat_ids(
    stat_table: Mapping[int, Any], names: AbstractSet[str]
) -> dict[int, str]:
  """Maps stat metadata IDs to names for the requested stat set."""
  return {
      stat_id: meta.name
      for stat_id, meta in stat_table.items()
      if meta.name in names
  }


def _read_event_stats(
    event_proto: Any,
    meta: Any | None,
    *,
    wanted_ids: Mapping[int, str],
    stat_table: Mapping[int, Any],
    meta_cache: MutableMapping[int, _StatMap],
) -> _StatMap:
  """Reads requested stats for one event, with event stats overriding meta."""
  metadata_id = event_proto.metadata_id
  base_stats = meta_cache.get(metadata_id)
  if base_stats is None:
    built: dict[str, _StatScalar | None] = {}
    if meta is not None:
      for stat_proto in meta.stats:
        stat_name = wanted_ids.get(stat_proto.metadata_id)
        if stat_name is not None:
          built[stat_name] = _read_stat_scalar(stat_proto, stat_table)
    meta_cache[metadata_id] = built
    base_stats = built
  merged: dict[str, _StatScalar | None] | None = None
  for stat_proto in event_proto.stats:
    stat_name = wanted_ids.get(stat_proto.metadata_id)
    if stat_name is not None:
      if merged is None:
        merged = dict(base_stats)
      merged[stat_name] = _read_stat_scalar(stat_proto, stat_table)
  return merged if merged is not None else base_stats


def _tally_multi_occ_line(line: Any, excluded: AbstractSet[int]) -> int:
  """Counts raw positive-duration events with num_occurrences above one."""
  count = 0
  for i, event_proto in enumerate(line.events):
    if i in excluded:
      continue
    if (
        event_proto.WhichOneof("data") == "num_occurrences"
        and event_proto.duration_ps > 0
        and event_proto.num_occurrences > 1
    ):
      count += 1
  return count


def _read_physical_ops(
    plane: Any, line: Any, excluded: AbstractSet[int]
) -> list[_TimedOp]:
  """Reads positive-duration timed events from a physical XLA Ops line."""
  stat_table = plane.stat_metadata
  wanted_ids = _select_stat_ids(stat_table, _TPU_STAT_NAMES)
  event_table = plane.event_metadata
  meta_cache: dict[int, _StatMap] = {}
  base_ps = line.timestamp_ns * _PICOSECONDS_PER_NS
  ops: list[_TimedOp] = []
  for i, event_proto in enumerate(line.events):
    if i in excluded:
      continue
    duration_ps = _effective_duration_ps(event_proto)
    if duration_ps <= 0:
      continue
    meta = event_table.get(event_proto.metadata_id)
    stats = _read_event_stats(
        event_proto,
        meta,
        wanted_ids=wanted_ids,
        stat_table=stat_table,
        meta_cache=meta_cache,
    )
    ops.append(
        _TimedOp(
            name=meta.name if meta is not None else "",
            display_name=meta.display_name if meta is not None else "",
            start_ps=base_ps + event_proto.offset_ps,
            duration_ps=duration_ps,
            program_id=stats.get("program_id"),
        )
    )
  return ops


def _compute_nested_self_times(ops: Sequence[_TimedOp]) -> list[int]:
  """Computes nested self times in ps for positive-duration events."""
  order = sorted(
      range(len(ops)),
      key=lambda i: (ops[i].start_ps, -ops[i].duration_ps),
  )
  self_ps = [op.duration_ps for op in ops]
  stack: list[_ActiveInterval] = []
  for i in order:
    op = ops[i]
    start_ps = op.start_ps
    end_ps = start_ps + op.duration_ps
    while stack and stack[-1].end_ps <= start_ps:
      stack.pop()
    if stack and end_ps <= stack[-1].end_ps:
      self_ps[stack[-1].index] -= op.duration_ps
    stack.append(_ActiveInterval(index=i, end_ps=end_ps))
  return [max(0, value) for value in self_ps]


def _gpu_stream_lines(plane: Any) -> list[Any]:
  """Selects GPU stream lines in priority order for one device plane."""
  lines = [
      line for line in plane.lines if line.name.startswith(_STREAM_LINE_PREFIX)
  ]
  if lines:
    return lines
  lines = [
      line
      for line in plane.lines
      if any(keyword in line.name for keyword in _GPU_FALLBACK_KEYWORDS)
  ]
  if lines:
    return lines
  return [line for line in plane.lines if line.name.startswith(_XLA_OPS_LINE)]


def _match_called_instruction(
    sub_insts: _SubcompEntries, *, kernel_name: str, tf_op: str
) -> str:
  """Matches a GPU kernel to one unique called-computation instruction."""
  cleaned_tf = tf_op
  if cleaned_tf.startswith(_MODULE_TF_OP_PREFIX):
    cleaned_tf = cleaned_tf[len(_MODULE_TF_OP_PREFIX) :].strip()
  dotted_kernel = kernel_name.replace("_", ".")
  matches: list[str] = []
  for sub_name, sub_meta_op in sub_insts:
    if not sub_name:
      continue
    if (
        kernel_name == sub_name
        or dotted_kernel == sub_name
        or sub_name in kernel_name
    ):
      matches.append(sub_name)
    elif (
        cleaned_tf
        and sub_meta_op
        and (sub_meta_op in cleaned_tf or cleaned_tf in sub_meta_op)
    ):
      matches.append(sub_name)
  return matches[0] if len(matches) == 1 else ""


def _format_unsigned_pid(raw_pid: _StatScalar | None) -> str | None:
  """Formats a non-bool numeric program ID as unsigned 64-bit, or None."""
  if raw_pid is None or isinstance(raw_pid, bool):
    return None
  try:
    return str(int(raw_pid) % _UINT64_MOD)
  except (OverflowError, TypeError, ValueError):
    return None


def _format_gpu_pid_token(raw_pid: _StatScalar | None) -> str | None:
  """Formats a GPU program ID as unsigned 64-bit, else str, or None."""
  if raw_pid is None:
    return None
  formatted = _format_unsigned_pid(raw_pid)
  return formatted if formatted is not None else str(raw_pid)


def _lookup_gpu_module_maps(
    gpu_tables: _GpuLookupTables, candidates: Sequence[str]
) -> tuple[Mapping[str, str], Mapping[str, _SubcompEntries]]:
  """Returns instruction and call maps for the first matching module key."""
  for candidate in candidates:
    if not candidate:
      continue
    name_map = gpu_tables.instructions.get(candidate)
    if name_map is not None:
      return name_map, gpu_tables.call_subcomps.get(candidate, {})
  return {}, {}


def _attribute_gpu_kernel(
    attr_key: _GpuAttrKey, gpu_tables: _GpuLookupTables
) -> str:
  """Maps one GPU kernel event key to an HLO instruction name."""
  kernel_name, hlo_op, hlo_mod, program_id, tf_op = attr_key
  mod_key = str(hlo_mod) if hlo_mod else ""
  bare_mod, _ = _split_trailing_pid_suffix(mod_key) if mod_key else ("", None)
  pid_token = _format_gpu_pid_token(program_id)
  prog_key = (
      f"{bare_mod}({pid_token})" if (bare_mod and pid_token is not None) else ""
  )
  name_map, call_map = _lookup_gpu_module_maps(
      gpu_tables, (prog_key, mod_key, bare_mod)
  )
  direct = name_map.get(kernel_name)
  if direct is not None:
    return direct
  if not hlo_op:
    return kernel_name
  op_str = str(hlo_op)
  sub_insts = call_map.get(op_str) or call_map.get(op_str.replace(".", "_"))
  if sub_insts:
    matched = _match_called_instruction(
        sub_insts, kernel_name=kernel_name, tf_op=tf_op
    )
    if matched:
      return matched
  if name_map:
    return name_map.get(op_str, "") or kernel_name
  return op_str


def _read_gpu_stream_event(
    event_proto: Any,
    *,
    duration_ps: int,
    base_ps: int,
    is_transfer: bool,
    ctx: _GpuStreamContext,
) -> _TimedOp | None:
  """Decodes one GPU stream event, or returns None for untagged transfers."""
  meta = ctx.event_meta.get(event_proto.metadata_id)
  stats = _read_event_stats(
      event_proto,
      meta,
      wanted_ids=ctx.wanted_ids,
      stat_table=ctx.stat_meta,
      meta_cache=ctx.meta_cache,
  )
  hlo_op = stats.get("hlo_op")
  hlo_mod = stats.get("hlo_module")
  if is_transfer and not (hlo_op or hlo_mod):
    return None
  kernel_name = meta.name if meta is not None else str(event_proto.metadata_id)
  program_id = stats.get("program_id")
  raw_tf_op = stats.get("tf_op")
  tf_op = str(raw_tf_op) if raw_tf_op else ""
  attr_key = (kernel_name, hlo_op, hlo_mod, program_id, tf_op)
  op_name = ctx.attr_cache.get(attr_key)
  if op_name is None:
    op_name = _attribute_gpu_kernel(attr_key, ctx.gpu_tables)
    ctx.attr_cache[attr_key] = op_name
  return _TimedOp(
      name=op_name,
      display_name=op_name,
      start_ps=base_ps + event_proto.offset_ps,
      duration_ps=duration_ps,
      program_id=program_id,
      hlo_module=str(hlo_mod) if hlo_mod else None,
  )


def _read_gpu_stream_line(
    line: Any, *, excluded: AbstractSet[int], ctx: _GpuStreamContext
) -> list[_TimedOp]:
  """Reads positive-duration timed ops from one GPU stream line."""
  is_transfer = any(marker in line.name for marker in _GPU_TRANSFER_MARKERS)
  base_ps = line.timestamp_ns * _PICOSECONDS_PER_NS
  ops: list[_TimedOp] = []
  for i, event_proto in enumerate(line.events):
    if i in excluded:
      continue
    duration_ps = _effective_duration_ps(event_proto)
    if duration_ps <= 0:
      continue
    decoded = _read_gpu_stream_event(
        event_proto,
        duration_ps=duration_ps,
        base_ps=base_ps,
        is_transfer=is_transfer,
        ctx=ctx,
    )
    if decoded is not None:
      ops.append(decoded)
  return ops


def _read_gpu_ops(
    plane: Any,
    gpu_tables: _GpuLookupTables,
    suspect_filter: _SuspectFilter,
) -> tuple[list[_TimedOp], int]:
  """Reads positive-duration GPU stream ops and the multi-occurrence count."""
  stream_lines = _gpu_stream_lines(plane)
  if not stream_lines:
    return [], 0
  ctx = _GpuStreamContext(
      stat_meta=plane.stat_metadata,
      event_meta=plane.event_metadata,
      wanted_ids=_select_stat_ids(plane.stat_metadata, _GPU_STAT_NAMES),
      gpu_tables=gpu_tables,
      meta_cache={},
      attr_cache={},
  )
  ops: list[_TimedOp] = []
  multi_occ = 0
  for line in stream_lines:
    excluded = suspect_filter.excluded_indices(line)
    if line.name.startswith(_STREAM_LINE_PREFIX):
      multi_occ += _tally_multi_occ_line(line, excluded)
    ops.extend(_read_gpu_stream_line(line, excluded=excluded, ctx=ctx))
  ops.sort(key=lambda op: (op.start_ps, op.duration_ps))
  return ops, multi_occ


def _read_module_line(
    plane: Any, line: Any, suspect_filter: _SuspectFilter
) -> list[_ModuleSpan]:
  """Reads positive-duration timed module spans from one line."""
  excluded = suspect_filter.excluded_indices(line)
  event_table = plane.event_metadata
  base_ps = line.timestamp_ns * _PICOSECONDS_PER_NS
  spans: list[_ModuleSpan] = []
  for i, event_proto in enumerate(line.events):
    if i in excluded:
      continue
    duration_ps = _effective_duration_ps(event_proto)
    if duration_ps <= 0:
      continue
    meta = event_table.get(event_proto.metadata_id)
    name = meta.name if meta is not None else ""
    start_ps = base_ps + event_proto.offset_ps
    spans.append(
        _ModuleSpan(name=name, start_ps=start_ps, end_ps=start_ps + duration_ps)
    )
  return spans


def _select_merge_target(
    merged: Sequence[_MergedInvocation],
    open_ids: Sequence[int],
    start_ps: int,
    line_index: int,
) -> int | None:
  """Selects the best open invocation to absorb a GPU module span."""
  overlap_id: int | None = None
  nearest_id: int | None = None
  nearest_gap = _STREAM_MERGE_GAP_PS + 1
  for slot in open_ids:
    invocation = merged[slot]
    if line_index in invocation.lines:
      continue
    if invocation.end_ps > start_ps or invocation.start_ps == start_ps:
      if overlap_id is None:
        overlap_id = slot
    else:
      gap_ps = start_ps - invocation.end_ps
      if gap_ps <= _STREAM_MERGE_GAP_PS and gap_ps < nearest_gap:
        nearest_gap = gap_ps
        nearest_id = slot
  return overlap_id if overlap_id is not None else nearest_id


def _coalesce_module_spans(entries: Sequence[_TaggedSpan]) -> list[_ModuleSpan]:
  """Combines same-name GPU module spans across distinct stream lines."""
  ordered = sorted(
      entries,
      key=lambda entry: (
          entry.span.start_ps,
          -(entry.span.end_ps - entry.span.start_ps),
          entry.line_index,
      ),
  )
  merged: list[_MergedInvocation] = []
  open_ids: list[int] = []
  for entry in ordered:
    span = entry.span
    open_ids = [
        slot
        for slot in open_ids
        if span.start_ps <= merged[slot].end_ps + _STREAM_MERGE_GAP_PS
    ]
    target = _select_merge_target(
        merged, open_ids, span.start_ps, entry.line_index
    )
    if target is not None:
      merged[target].end_ps = max(merged[target].end_ps, span.end_ps)
      merged[target].lines.add(entry.line_index)
      continue
    open_ids.append(len(merged))
    merged.append(
        _MergedInvocation(
            span.name, span.start_ps, span.end_ps, {entry.line_index}
        )
    )
  return [
      _ModuleSpan(name=inv.name, start_ps=inv.start_ps, end_ps=inv.end_ps)
      for inv in merged
  ]


def _merge_gpu_module_lines(
    plane: Any, mod_lines: Sequence[Any], suspect_filter: _SuspectFilter
) -> list[_ModuleSpan]:
  """Reads and merges GPU module spans from all module lines."""
  grouped: collections.defaultdict[str, list[_TaggedSpan]] = (
      collections.defaultdict(list)
  )
  for line_index, line in enumerate(mod_lines):
    for span in _read_module_line(plane, line, suspect_filter):
      grouped[span.name].append(_TaggedSpan(span=span, line_index=line_index))
  kept: list[_ModuleSpan] = []
  for group in grouped.values():
    kept.extend(_coalesce_module_spans(group))
  kept.sort(key=lambda span: span.start_ps)
  return kept


def _format_run_label(mod_name: str, pid: str | None) -> str:
  """Formats a synthesized GPU module label with its optional program ID."""
  return f"{mod_name}({pid})" if pid is not None else mod_name


def _gpu_op_run_identity(op: _TimedOp) -> tuple[str, str | None] | None:
  """Returns (bare_module, pid_token) for a GPU op, or None if unnamed."""
  if op.hlo_module is None:
    return None
  bare_mod, suffix_pid = _split_trailing_pid_suffix(op.hlo_module)
  pid_token = _format_gpu_pid_token(op.program_id)
  if pid_token is None and suffix_pid is not None:
    pid_token = str(int(suffix_pid))
  return bare_mod, pid_token


def _synthesize_gpu_modules_from_ops(
    gpu_ops: Sequence[_TimedOp],
) -> list[_ModuleSpan]:
  """Builds contiguous GPU module spans from decoded stream ops."""
  runs: list[_ModuleSpan] = []
  cur_mod: str | None = None
  cur_pid: str | None = None
  cur_start = 0
  cur_end = 0
  for op in gpu_ops:
    identity = _gpu_op_run_identity(op)
    if identity is None:
      continue
    mod, op_pid = identity
    end_ps = op.start_ps + op.duration_ps
    pid_differs = (
        cur_pid is not None and op_pid is not None and op_pid != cur_pid
    )
    gap_exceeded = op.start_ps > cur_end + _MAX_GPU_RUN_GAP_PS
    if mod != cur_mod or pid_differs or gap_exceeded:
      if cur_mod is not None:
        label = _format_run_label(cur_mod, cur_pid)
        runs.append(_ModuleSpan(name=label, start_ps=cur_start, end_ps=cur_end))
      cur_mod, cur_pid, cur_start, cur_end = mod, op_pid, op.start_ps, end_ps
    else:
      cur_end = max(cur_end, end_ps)
      if cur_pid is None:
        cur_pid = op_pid
  if cur_mod is not None:
    label = _format_run_label(cur_mod, cur_pid)
    runs.append(_ModuleSpan(name=label, start_ps=cur_start, end_ps=cur_end))
  runs.sort(key=lambda span: span.start_ps)
  return runs


def _load_module_spans(
    plane: Any,
    *,
    is_gpu: bool,
    gpu_ops: Sequence[_TimedOp] | None,
    suspect_filter: _SuspectFilter,
) -> list[_ModuleSpan]:
  """Loads or synthesizes module spans for one device plane."""
  raw_line = _locate_line(plane, _XLA_MODULES_LINE)
  if raw_line is not None:
    return _read_module_line(plane, raw_line, suspect_filter)
  if not is_gpu:
    return []
  mod_lines = [
      line for line in plane.lines if line.name.startswith(_XLA_MODULES_LINE)
  ]
  if mod_lines:
    return _merge_gpu_module_lines(plane, mod_lines, suspect_filter)
  if gpu_ops is not None:
    return _synthesize_gpu_modules_from_ops(gpu_ops)
  return []


class _ModuleSpanLookup:
  """Interval index returning the first containing or overlapping module span."""

  def __init__(self, spans: Sequence[_ModuleSpan]):
    """Sorts module spans by start time and stores prefix maximum ends."""
    self._spans = spans
    self._order = sorted(range(len(spans)), key=lambda i: spans[i].start_ps)
    self._starts = [spans[i].start_ps for i in self._order]
    self._ends = [spans[i].end_ps for i in self._order]
    self._prefix_max = (
        list(itertools.accumulate(self._ends, max)) if self._ends else []
    )

  def enclosing(self, start_ps: int, end_ps: int) -> _ModuleSpan | None:
    """Returns the earliest containing span, else earliest overlapping span."""
    upper = max(
        bisect.bisect_left(self._starts, end_ps),
        bisect.bisect_right(self._starts, start_ps),
    )
    contain_idx: int | None = None
    overlap_idx: int | None = None
    pos = upper - 1
    while pos >= 0 and self._prefix_max[pos] >= start_ps:
      orig_idx = self._order[pos]
      span_start = self._starts[pos]
      span_end = self._ends[pos]
      if span_start <= start_ps and span_end >= end_ps:
        if contain_idx is None or orig_idx < contain_idx:
          contain_idx = orig_idx
      if span_start < end_ps and span_end > start_ps:
        if overlap_idx is None or orig_idx < overlap_idx:
          overlap_idx = orig_idx
      pos -= 1
    if contain_idx is not None:
      return self._spans[contain_idx]
    if overlap_idx is not None:
      return self._spans[overlap_idx]
    return None


def _extract_op_label(*, name: str, display_name: str) -> str:
  """Returns the display name, or the HLO instruction label from `name`."""
  if display_name:
    return display_name
  if "=" in name:
    return name.split("=", 1)[0].strip().lstrip("%")
  return name


def _format_program_id(
    raw_pid: _StatScalar | None, module_name: str | None
) -> str | None:
  """Formats an unsigned 64-bit program ID from a stat or module name."""
  formatted = _format_unsigned_pid(raw_pid)
  if formatted is not None:
    return formatted
  if module_name is not None:
    match = _TRAILING_PID_RE.fullmatch(module_name)
    if match is not None:
      return str(int(match.group(1)))
  return None


def _load_plane_ops(
    plane: Any,
    *,
    is_gpu: bool,
    gpu_tables: _GpuLookupTables | None,
    suspect_filter: _SuspectFilter,
    state: _ShapeFoldState,
) -> tuple[list[_TimedOp], list[int], list[_TimedOp] | None] | None:
  """Loads device ops and self times for one plane, or returns None."""
  raw_ops_line = _locate_line(plane, _XLA_OPS_LINE)
  if raw_ops_line is not None:
    excluded = suspect_filter.excluded_indices(raw_ops_line)
    state.multi_occ_gt1 += _tally_multi_occ_line(raw_ops_line, excluded)
    ops = _read_physical_ops(plane, raw_ops_line, excluded)
    return ops, _compute_nested_self_times(ops), None
  if not is_gpu:
    return None
  tables = (
      gpu_tables
      if gpu_tables is not None
      else _GpuLookupTables(instructions={}, call_subcomps={})
  )
  gpu_ops, multi_occ = _read_gpu_ops(plane, tables, suspect_filter)
  state.multi_occ_gt1 += multi_occ
  return gpu_ops, [op.duration_ps for op in gpu_ops], gpu_ops


def _record_sample(
    state: _ShapeFoldState, outcome: _ResolvedOp, self_ps: int
) -> None:
  """Adds one positive self-time sample to a shape bin or unshaped tally."""
  shape_key = outcome.shape_key
  if shape_key is None:
    reason = outcome.reason if outcome.reason is not None else "missing_shape"
    state.unshaped_counts[reason] += 1
    state.unshaped_ps[reason] += self_ps
    return
  sample_bin = state.bins.get(shape_key)
  if sample_bin is None:
    sample_bin = _ShapeSampleBin(first_name=outcome.op_label)
    state.bins[shape_key] = sample_bin
  elif outcome.op_label < sample_bin.first_name:
    sample_bin.first_name = outcome.op_label
  sample_bin.durations_ps.append(self_ps)
  sample_bin.seen_ops.add((outcome.pid_text, outcome.op_label))
  state.shaped_events += 1
  state.shaped_total_ps += self_ps


def _resolve_cached_op(
    op: _TimedOp,
    module_name: str | None,
    *,
    catalog: _ProtoShapeCatalog,
    memo: MutableMapping[_OpMemoKey, _ResolvedOp],
) -> _ResolvedOp:
  """Resolves and caches the shape outcome for one event and module name."""
  memo_key = (op.program_id, module_name, op.name, op.display_name)
  cached = memo.get(memo_key)
  if cached is not None:
    return cached
  bare_name = (
      module_name.split("(", 1)[0] if module_name is not None else "unknown"
  )
  pid_text = _format_program_id(op.program_id, module_name)
  op_label = _extract_op_label(name=op.name, display_name=op.display_name)
  shape_key, reason = _classify_instruction_shape(
      catalog, pid=pid_text, bare_name=bare_name, op_label=op_label
  )
  outcome = _ResolvedOp(
      pid_text=pid_text, op_label=op_label, shape_key=shape_key, reason=reason
  )
  memo[memo_key] = outcome
  return outcome


def _fold_plane_events(
    ops: Sequence[_TimedOp],
    self_times: Sequence[int],
    *,
    span_lookup: _ModuleSpanLookup,
    catalog: _ProtoShapeCatalog,
    state: _ShapeFoldState,
) -> None:
  """Records every positive-self-time event on a plane with HLO protos."""
  memo: dict[_OpMemoKey, _ResolvedOp] = {}
  for op, self_ps in zip(ops, self_times, strict=True):
    if self_ps <= 0:
      continue
    module = span_lookup.enclosing(op.start_ps, op.start_ps + op.duration_ps)
    module_name = module.name if module is not None else None
    outcome = _resolve_cached_op(op, module_name, catalog=catalog, memo=memo)
    _record_sample(state, outcome, self_ps)


def _fold_device_plane(
    plane: Any,
    *,
    catalog: _ProtoShapeCatalog,
    gpu_tables: _GpuLookupTables | None,
    suspect_filter: _SuspectFilter,
    state: _ShapeFoldState,
) -> None:
  """Folds shape-group samples from one TPU or GPU device plane."""
  is_gpu = _is_gpu_device_plane(plane)
  loaded = _load_plane_ops(
      plane,
      is_gpu=is_gpu,
      gpu_tables=gpu_tables,
      suspect_filter=suspect_filter,
      state=state,
  )
  if loaded is None:
    return
  ops, self_times, gpu_ops = loaded
  if not catalog.is_populated:
    for self_ps in self_times:
      if self_ps > 0:
        state.unshaped_counts["no_hlo_proto"] += 1
        state.unshaped_ps["no_hlo_proto"] += self_ps
    return
  spans = _load_module_spans(
      plane, is_gpu=is_gpu, gpu_ops=gpu_ops, suspect_filter=suspect_filter
  )
  _fold_plane_events(
      ops,
      self_times,
      span_lookup=_ModuleSpanLookup(spans),
      catalog=catalog,
      state=state,
  )


def _finalize_sample_bin(
    shape_key: ShapeKey, sample_bin: _ShapeSampleBin
) -> _RankedBin:
  """Computes population self-time statistics for one shape bin."""
  values = sample_bin.durations_ps
  sample_count = len(values)
  total_ps = sum(values)
  squared_sum_ps = sum(val * val for val in values)
  # Compute the population variance numerator in exact Python integers so
  # floating-point rounding cannot cancel terms or shift the cov == 1.0 bound.
  variance_num = sample_count * squared_sum_ps - total_ps * total_ps
  std_ms = (
      math.sqrt(variance_num / (sample_count * sample_count))
      / _PICOSECONDS_PER_MS
  )
  cov = math.sqrt(variance_num / (total_ps * total_ps))
  is_high_var = (
      sample_count > SHAPE_VARIANCE_MIN_COUNT and cov > SHAPE_HIGH_VARIANCE_COV
  )
  stats: ShapeGroupStats = {
      "count": sample_count,
      "cov": cov,
      "dtype": shape_key.dtype,
      "example_instruction": sample_bin.first_name,
      "high_variance": is_high_var,
      "instruction_count": len(sample_bin.seen_ops),
      "max_ms": max(values) / _PICOSECONDS_PER_MS,
      "mean_ms": (total_ps / sample_count) / _PICOSECONDS_PER_MS,
      "median_ms": statistics.median(values) / _PICOSECONDS_PER_MS,
      "min_ms": min(values) / _PICOSECONDS_PER_MS,
      "opcode": shape_key.opcode,
      "operand_shapes": list(shape_key.operand_shapes),
      "result_shape": shape_key.result_shape,
      "shape_signature": shape_key.signature,
      "std_ms": std_ms,
      "sum_ms": total_ps / _PICOSECONDS_PER_MS,
  }
  return _RankedBin(total_ps=total_ps, stats=stats)


def _shape_sort_key(stats: ShapeGroupStats) -> _ShapeSortTuple:
  """Returns the lexicographic tie-break key for one shape group."""
  return (
      stats["opcode"],
      stats["operand_shapes"],
      stats["result_shape"],
      stats["dtype"],
  )


def _cov_sort_key(
    stats: ShapeGroupStats,
) -> tuple[float, float, _ShapeSortTuple]:
  """Returns the descending-CoV sort key for one shape group."""
  return (-stats["cov"], -stats["sum_ms"], _shape_sort_key(stats))


def _build_null_reasons(
    *, total_ps: int, has_groups: bool, has_qualified: bool
) -> dict[str, str]:
  """Builds the null_reasons map for any top-level field set to None."""
  null_map: dict[str, str] = {}
  if total_ps <= 0:
    null_map["unshaped_fraction"] = _REASON_NO_BUSY_TIME
  if not has_groups:
    null_map["top_by_cov"] = _REASON_NO_SHAPED
    null_map["top_by_cov_all"] = _REASON_NO_SHAPED
  elif not has_qualified:
    null_map["top_by_cov"] = _REASON_NO_ELIGIBLE
  return null_map


def _rank_shape_bins(
    bins: Mapping[ShapeKey, _ShapeSampleBin],
) -> _RankedRollup:
  """Finalizes and sorts shape bins by total self time and by CoV."""
  ranked = [
      _finalize_sample_bin(shape_key, sample_bin)
      for shape_key, sample_bin in bins.items()
  ]
  ranked.sort(key=lambda item: (-item.total_ps, _shape_sort_key(item.stats)))
  groups = [item.stats for item in ranked]
  by_cov = sorted(groups, key=_cov_sort_key)
  qualified = [
      stats for stats in by_cov if stats["count"] > SHAPE_VARIANCE_MIN_COUNT
  ]
  flagged = [stats for stats in qualified if stats["high_variance"]]
  return _RankedRollup(
      groups=groups, by_cov=by_cov, qualified=qualified, flagged=flagged
  )


def _build_unshaped_tallies(
    state: _ShapeFoldState,
) -> dict[str, UnshapedReasonTally]:
  """Builds the unshaped_reasons dictionary in canonical check order."""
  return {
      reason: {
          "event_count": state.unshaped_counts[reason],
          "self_time_ms": state.unshaped_ps[reason] / _PICOSECONDS_PER_MS,
      }
      for reason in UNSHAPED_REASON_ORDER
  }


def _build_shape_result(
    state: _ShapeFoldState, *, has_hlo_proto: bool
) -> ShapeGroupsResult:
  """Assembles the sorted shape-groups payload from folded rollup state."""
  rollup = _rank_shape_bins(state.bins)
  unshaped_total_ps = sum(state.unshaped_ps.values())
  all_ps = state.shaped_total_ps + unshaped_total_ps
  payload: ShapeGroupsResult = {
      "group_count": len(rollup.groups),
      "groups": rollup.groups,
      "has_hlo_proto": has_hlo_proto,
      "high_variance_count": len(rollup.flagged),
      "high_variance_groups": rollup.flagged,
      "num_occurrences_gt1_count": state.multi_occ_gt1,
      "shaped_event_count": state.shaped_events,
      "shaped_self_time_ms": state.shaped_total_ps / _PICOSECONDS_PER_MS,
      "std_definition": POPULATION_STD_LABEL,
      "thresholds": {
          "high_variance_cov": SHAPE_HIGH_VARIANCE_COV,
          "min_count_exclusive": SHAPE_VARIANCE_MIN_COUNT,
      },
      "top_by_cov": rollup.qualified[0] if rollup.qualified else None,
      "top_by_cov_all": rollup.by_cov[0] if rollup.by_cov else None,
      "total_self_time_ms": all_ps / _PICOSECONDS_PER_MS,
      "unshaped_event_count": sum(state.unshaped_counts.values()),
      "unshaped_fraction": unshaped_total_ps / all_ps if all_ps > 0 else None,
      "unshaped_reasons": _build_unshaped_tallies(state),
      "unshaped_self_time_ms": unshaped_total_ps / _PICOSECONDS_PER_MS,
  }
  null_map = _build_null_reasons(
      total_ps=all_ps,
      has_groups=bool(rollup.groups),
      has_qualified=bool(rollup.qualified),
  )
  if null_map:
    payload["meta"] = {"null_reasons": null_map}
  return payload


def _fold_xspace(
    xspace: Any,
    *,
    usable_protos: Mapping[str, Any],
    catalog: _ProtoShapeCatalog,
    gpu_tables: _GpuLookupTables | None,
    state: _ShapeFoldState,
) -> _GpuLookupTables | None:
  """Folds shape-group samples from all tracked device planes in an XSpace."""
  suspect_filter = _SuspectFilter(xspace)
  for plane in xspace.planes:
    if not _is_tracked_device_plane(plane):
      continue
    if _is_gpu_device_plane(plane) and gpu_tables is None and usable_protos:
      gpu_tables = _build_gpu_tables(usable_protos)
    _fold_device_plane(
        plane,
        catalog=catalog,
        gpu_tables=gpu_tables,
        suspect_filter=suspect_filter,
        state=state,
    )
  return gpu_tables


def collect_embedded_hlo_protos(
    xspaces: Iterable[Any],
    *,
    hlo_proto_cls: type[Any] | None = None,
) -> Mapping[str, Any]:
  """Collects embedded HLO protos from a stream of parsed XSpaces.

  Reads '/host:metadata' 'Hlo Proto' blobs from each XSpace in order and
  releases each XSpace reference before requesting the next item.

  Args:
    xspaces: Iterable of parsed XSpace messages, consumed once.
    hlo_proto_cls: Optional HloProto message class. When None, calls
      `hlo_proto_class()`.

  Returns:
    Embedded HloProto messages keyed by module identifier.
  """
  proto_cls = hlo_proto_cls if hlo_proto_cls is not None else hlo_proto_class()
  embedded: dict[str, Any] = {}
  for xspace in xspaces:
    _collect_embedded_hlo_protos(xspace, proto_cls, embedded)
    del xspace
  return embedded


def _gather_hlo_protos(
    iter_xspaces: Callable[[], Iterable[Any]],
    *,
    session_dir: pathlib.Path | None,
    hlo_proto_cls: type[Any],
) -> Mapping[str, Any]:
  """Loads usable standalone HLO protos, else embedded metadata protos."""
  if session_dir is not None:
    standalone = _read_standalone_hlo_protos(session_dir, hlo_proto_cls)
    if standalone is not None:
      usable = _filter_usable_protos(standalone)
      if usable:
        return usable
  return collect_embedded_hlo_protos(
      iter_xspaces(), hlo_proto_cls=hlo_proto_cls
  )


def _run_shape_rollup(
    iter_xspaces: Callable[[], Iterable[Any]],
    *,
    hlo_protos: Mapping[str, Any] | None,
    session_dir: pathlib.Path | None,
    hlo_proto_cls: type[Any] | None,
) -> ShapeGroupsResult:
  """Loads HLO protos if needed and folds every XSpace from `iter_xspaces`."""
  if hlo_protos is None:
    proto_cls = (
        hlo_proto_cls if hlo_proto_cls is not None else hlo_proto_class()
    )
    hlo_protos = _gather_hlo_protos(
        iter_xspaces, session_dir=session_dir, hlo_proto_cls=proto_cls
    )
  usable = _filter_usable_protos(hlo_protos)
  catalog = _ProtoShapeCatalog(usable)
  state = _ShapeFoldState()
  gpu_tables: _GpuLookupTables | None = None
  for xspace in iter_xspaces():
    gpu_tables = _fold_xspace(
        xspace,
        usable_protos=usable,
        catalog=catalog,
        gpu_tables=gpu_tables,
        state=state,
    )
    del xspace
  return _build_shape_result(state, has_hlo_proto=catalog.is_populated)


def compute_shape_groups(
    xspaces: Sequence[Any],
    *,
    hlo_protos: Mapping[str, Any] | None = None,
    session_dir: pathlib.Path | None = None,
    hlo_proto_cls: type[Any] | None = None,
) -> ShapeGroupsResult:
  """Computes shape-grouped self-time distributions from parsed XSpaces.

  Args:
    xspaces: Parsed XSpace messages, one per trace file.
    hlo_protos: Preloaded HloProto messages keyed by module identifier. When
      None, reads standalone HLO proto files from `session_dir` when at least
      one is usable, otherwise reads embedded '/host:metadata' 'Hlo Proto'
      blobs.
    session_dir: Optional directory holding standalone '*.hlo_proto.pb' or
      '*.hlo.pb' files. Ignored when `hlo_protos` is given or when None.
    hlo_proto_cls: Optional HloProto message class. When None, calls
      `hlo_proto_class()` when loading HLO protos. Formatting HLO shapes also
      reads `xla.PrimitiveType` lazily from `hlo_proto_class()`.

  Returns:
    Shape-grouped self-time metrics across all TPU and GPU device planes.
  """
  return _run_shape_rollup(
      lambda: xspaces,
      hlo_protos=hlo_protos,
      session_dir=session_dir,
      hlo_proto_cls=hlo_proto_cls,
  )


def compute_shape_groups_from_stream(
    xspaces: Iterable[Any],
    *,
    hlo_protos: Mapping[str, Any],
) -> ShapeGroupsResult:
  """Computes shape groups in one pass over a stream of parsed XSpaces.

  Folds each XSpace against `hlo_protos` and releases its reference before
  requesting the next item.

  Args:
    xspaces: Iterable of parsed XSpace messages, consumed once.
    hlo_protos: Preloaded HloProto messages keyed by module identifier. Pass an
      empty mapping when the session has no HLO protos.

  Returns:
    Shape-grouped self-time metrics across all TPU and GPU device planes.
  """
  return _run_shape_rollup(
      lambda: xspaces,
      hlo_protos=hlo_protos,
      session_dir=None,
      hlo_proto_cls=None,
  )


def _parse_xspace_file(path: pathlib.Path, xspace_cls: type[Any]) -> Any:
  """Reads and parses one local XSpace file."""
  raw_bytes = path.read_bytes()
  try:
    return xspace_cls.FromString(raw_bytes)
  except proto_message.DecodeError as e:
    raise ValueError(f"{path.name!r} is not a valid XSpace: {e!r}") from e


def compute_shape_groups_from_paths(
    paths: Sequence[str | pathlib.Path],
    *,
    session_dir: pathlib.Path | None,
    xspace_cls: type[Any],
    hlo_proto_cls: type[Any],
) -> ShapeGroupsResult:
  """Computes shape groups from local XSpace files, one parsed file at a time.

  Args:
    paths: Local XSpace file paths in deterministic order.
    session_dir: Directory to scan for standalone HLO proto files, or None to
      read only embedded '/host:metadata' HLO protos.
    xspace_cls: XSpace message class from `xplane_proto.xspace_class()`.
    hlo_proto_cls: HloProto message class from `hlo_proto_class()`.

  Returns:
    Shape-grouped self-time metrics across all files.

  Raises:
    OSError: If a trace file cannot be read.
    ValueError: If a trace file is not a valid XSpace.
  """
  file_paths = [pathlib.Path(path) for path in paths]
  if len(file_paths) <= 1:
    parsed = [_parse_xspace_file(path, xspace_cls) for path in file_paths]
    return compute_shape_groups(
        parsed, session_dir=session_dir, hlo_proto_cls=hlo_proto_cls
    )
  return _run_shape_rollup(
      lambda: (_parse_xspace_file(path, xspace_cls) for path in file_paths),
      hlo_protos=None,
      session_dir=session_dir,
      hlo_proto_cls=hlo_proto_cls,
  )
