"""Shared XSpace XLA Ops loader and HLO instruction index for CLI tools.

Reads XSpace and HloProto messages for local and remote sessions using the
descriptor sets shipped with xprof. Provides selective stat decoding for
positive-duration XLA Ops events on TPU TensorCore planes and GPU virtual
stream planes, self-time computation, enclosing XLA module lookup, and lazy
HLO instruction indexing by program fingerprint or unique bare module name.
"""

from __future__ import annotations

import bisect
import collections
from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence, Set as AbstractSet
import dataclasses
import functools
import itertools
import json
import logging
import os
import pathlib
import re
import types
from typing import Any, TypeAlias

from google.protobuf import message

from xprof.cli.internal import time_breakdown
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import descriptor_sets
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.internal.oss import xprof_client

REMOTE_FETCH_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError)

DecodedStat: TypeAlias = int | float | str | bytes

PS_PER_NS = time_breakdown.PS_PER_NS
PS_PER_MS = time_breakdown.PS_PER_MS
NO_MODULE_SENTINEL = "NO_MODULE"
HLO_PROTO_SUFFIXES = time_breakdown.HLO_PROTO_SUFFIXES
MIN_UNDERSCORE_FINGERPRINT_DIGITS = 10

SYNC_COLLECTIVES = time_breakdown.SYNC_COLLECTIVES
ASYNC_COLLECTIVE_DONE = time_breakdown.ASYNC_COLLECTIVE_DONE
ASYNC_COLLECTIVE_START = time_breakdown.ASYNC_COLLECTIVE_START
GENERIC_ASYNC_OPS = time_breakdown.GENERIC_ASYNC_OPS

_HLO_DESCRIPTOR_SET_FILENAME = "hlo_descriptor_set.pb"
_HLO_PROTO_MESSAGE = "xla.HloProto"
_TPU_PLANE_PREFIX = "/device:TPU:"
_TASK_ENVIRONMENT_PLANE = "Task Environment"
_MODULE_SCOPE_PREFIX = "XlaModule:"
_CORE_DETAILS_STAT = "core_details"
_WINDOW_MARGIN_NS = 1_000_000_000
_EPOCH_LINE_NS = 1 << 50
_MAX_OFFSET_PS = _EPOCH_LINE_NS * PS_PER_NS
_INT64_MAX = (1 << 63) - 1
_UINT64_MOD = 1 << 64
_CROSS_STREAM_MERGE_GAP_PS = 20_000_000
_MAX_SYNTH_MODULE_GAP_PS = 10_000_000_000
_LOWER_HEX_DIGITS = frozenset("0123456789abcdef")
_FUSED_CALLEE_OPCODES = frozenset({"call", "fusion"})
_GPU_REQUIRED_STATS = frozenset({"hlo_op", "hlo_module", "program_id", "tf_op"})
_DEFAULT_EMPTY_STATS: Mapping[str, DecodedStat | None] = types.MappingProxyType(
    {}
)

_MODULE_ID_RE = re.compile(r"\((\d+)\)\s*$")

_logger = logging.getLogger(__name__)


class InvalidTraceError(ValueError):
  """A trace file of the session is not a valid XSpace."""


@dataclasses.dataclass(frozen=True, slots=True)
class OpEvent:
  """One decoded timeline event on a device plane.

  Attributes:
    name: Event metadata name, or synthesized HLO text on GPU streams.
    display_name: Event display name, or resolved instruction/kernel name.
    start_ps: Event start timestamp in picoseconds.
    duration_ps: Event duration in picoseconds (0 for aggregated events).
    stats: Decoded stats with event stats overriding metadata stats.
    kernel: Raw GPU stream kernel name, or empty on physical lines.
    non_nesting: Whether concurrent events never nest (GPU virtual streams).
  """

  name: str
  display_name: str
  start_ps: int
  duration_ps: int
  stats: Mapping[str, DecodedStat | None] = _DEFAULT_EMPTY_STATS
  kernel: str = ""
  non_nesting: bool = False

  @property
  def end_ps(self) -> int:
    """The exclusive event end timestamp in picoseconds."""
    return self.start_ps + self.duration_ps


@dataclasses.dataclass(frozen=True, kw_only=True)
class DevicePlane:
  """One device XPlane paired with its host and unique core key.

  Attributes:
    host: Host name of the owning trace file.
    core_key: Effective core identifier across the session.
    plane: The parsed XPlane message.
    file_name: Distinct file label of the owning trace file.
  """

  host: str
  core_key: str
  plane: Any
  file_name: str


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PlaneKeyInfo:
  """Metadata used to resolve a unique core key without keeping the XPlane.

  Attributes:
    file_name: Distinct file label of the owning trace file.
    host: Host name of the owning trace file.
    plane_name: Raw XPlane name.
    global_core_id: TensorCore global_core_id from core_details, or None when
      absent or not a TensorCore plane.
  """

  file_name: str
  host: str
  plane_name: str
  global_core_id: int | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedSession:
  """Parsed XSpace traces and HloProto messages for one session.

  Attributes:
    traces: Ordered pairs of (distinct file name, parsed XSpace message).
    hlo_protos: Parsed HloProto messages keyed by module identifier.
    trace_dirs: Unique parent directories of local trace files, or empty.
    is_local: Whether the session was read from local trace files.
    dropped_suspect_events: Total suspect events removed across all traces.
  """

  traces: tuple[tuple[str, Any], ...]
  hlo_protos: Mapping[str, Any]
  trace_dirs: tuple[pathlib.Path, ...]
  is_local: bool
  dropped_suspect_events: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class HloInstructionInfo:
  """Summary fields read from a single HloInstructionProto for op labeling.

  Attributes:
    opcode: HLO opcode string.
    op_name: Cleaned metadata.op_name scope, or empty string when missing.
    custom_call_target: Target name on a custom call, or empty string.
    fusion_kind: Fusion kind tag (such as 'kLoop'), or empty string.
    backend_fusion_kind: Kind field from GPU fusion_backend_config JSON, or
      empty string.
    fused_root_opcode: Opcode of the fused computation root, or empty string.
    fused_opcodes: Set of opcodes in the fused body and nested call or fusion
      computations.
    fused_custom_call_targets: Non-empty custom-call targets in the fused
      computation tree.
  """

  opcode: str
  op_name: str
  custom_call_target: str
  fusion_kind: str
  backend_fusion_kind: str
  fused_root_opcode: str
  fused_opcodes: frozenset[str]
  fused_custom_call_targets: frozenset[str]


@dataclasses.dataclass(frozen=True, kw_only=True)
class HloEntry:
  """Indexed HloInstructionProto paired with its enclosing computation maps.

  Attributes:
    module_key: Key of the owning HloProto.
    comp_name: Name of the containing HloComputationProto.
    inst: Underlying HloInstructionProto message.
    by_id: Map from instruction id to instruction in the same computation.
    comps: Map from computation id to computation in the same module.
  """

  module_key: str
  comp_name: str
  inst: Any
  by_id: Mapping[int, Any]
  comps: Mapping[int, Any]


@dataclasses.dataclass(frozen=True, kw_only=True)
class GpuInstructionTable:
  """HLO lookup tables for attributing GPU stream kernels to instructions.

  Attributes:
    instruction_map: Module key to {name: (canonical_name, opcode)}.
    call_subcomps: Module key to {name: [(sub_name, opcode, op_name), ...]}.
  """

  instruction_map: Mapping[str, Mapping[str, tuple[str, str]]] = (
      types.MappingProxyType({})
  )
  call_subcomps: Mapping[str, Mapping[str, Sequence[tuple[str, str, str]]]] = (
      types.MappingProxyType({})
  )


@functools.cache
def hlo_proto_class() -> type[Any]:
  """Returns the xla.HloProto message class built from a private pool.

  Raises:
    FileNotFoundError: If hlo_descriptor_set.pb is not installed.
  """
  return descriptor_sets.message_class(
      descriptor_sets.read_descriptor_set(
          descriptor_sets.__package__, _HLO_DESCRIPTOR_SET_FILENAME
      ),
      _HLO_PROTO_MESSAGE,
  )


def _drop_collision_hex_suffix(text: str, *, require_paren: bool) -> str:
  """Removes an optional trailing dot and eight lowercase hex digits."""
  min_len = 12 if require_paren else 10
  if len(text) < min_len:
    return text
  dot = len(text) - 9
  if text[dot] != "." or (require_paren and text[dot - 1] != ")"):
    return text
  tail = text[dot + 1 :]
  if all(char in _LOWER_HEX_DIGITS for char in tail):
    return text[:dot]
  return text


def parse_module_name(raw: str) -> tuple[str, str | None]:
  """Parses (bare_name, fingerprint) from a module key, event, or file stem.

  Recognizes '<name>(<digits>)' (with an optional '.<8 lower hex>' suffix),
  '<name>_<digits>' with at least 10 ASCII digits, or a plain name.

  Args:
    raw: Module key, XLA Modules event name, or file stem.

  Returns:
    A pair of (bare_name, fingerprint). fingerprint is None when `raw` does
    not carry a recognized numeric fingerprint suffix.
  """
  text = _drop_collision_hex_suffix(raw.strip(), require_paren=True)
  if text.endswith(")"):
    left_paren = text.rfind("(")
    if left_paren > 0:
      digits = text[left_paren + 1 : -1]
      if digits and digits.isdigit() and digits.isascii():
        return text[:left_paren].strip(), digits
  underscore = text.rfind("_")
  if underscore > 0:
    digits = text[underscore + 1 :]
    if (
        digits.isdigit()
        and digits.isascii()
        and len(digits) >= MIN_UNDERSCORE_FINGERPRINT_DIGITS
    ):
      return text[:underscore], digits
  return _drop_collision_hex_suffix(text, require_paren=False), None


def clean_op_name(raw: str) -> str:
  """Strips one leading 'XlaModule:' prefix and trailing colons."""
  text = raw.strip().removeprefix(_MODULE_SCOPE_PREFIX).strip()
  return text.rstrip(":").strip()


def share(part_ps: int, total_ps: int) -> float | None:
  """Returns the ratio part_ps / total_ps, or None if total_ps <= 0."""
  return part_ps / total_ps if total_ps > 0 else None


def backend_fusion_kind(raw_config: bytes) -> str:
  """Extracts fusion_backend_config.kind from a JSON backend_config payload.

  Args:
    raw_config: Raw HloInstructionProto.backend_config bytes.

  Returns:
    The string fusion_backend_config.kind, or empty when `raw_config` does not
    start with '{', is not valid JSON, or lacks a string kind field.
  """
  if not raw_config.startswith(b"{"):
    return ""
  try:
    config = json.loads(raw_config.decode("utf-8", errors="replace"))
  except json.JSONDecodeError:
    # Non-JSON binary configs may begin with 0x7b, so treat them as absent.
    return ""
  if not isinstance(config, dict):
    return ""
  fusion_cfg = config.get("fusion_backend_config")
  if not isinstance(fusion_cfg, dict):
    return ""
  kind = fusion_cfg.get("kind")
  return kind if isinstance(kind, str) else ""


def _collect_fused_body(
    root_comp_id: int, comps: Mapping[int, Any]
) -> tuple[str, frozenset[str], frozenset[str]]:
  """Walks a fusion and returns its root opcode, opcodes, and call targets."""
  root_comp = comps.get(root_comp_id)
  if root_comp is None:
    return "", frozenset(), frozenset()
  root_opcode = ""
  for inst in root_comp.instructions:
    if inst.id == root_comp.root_id:
      root_opcode = inst.opcode
      break
  opcodes: set[str] = set()
  targets: set[str] = set()
  stack = [root_comp_id]
  visited: set[int] = set()
  while stack:
    comp_id = stack.pop()
    if comp_id in visited:
      continue
    visited.add(comp_id)
    comp = comps.get(comp_id)
    if comp is None:
      continue
    for inst in comp.instructions:
      opcodes.add(inst.opcode)
      if inst.custom_call_target:
        targets.add(inst.custom_call_target)
      if inst.opcode in _FUSED_CALLEE_OPCODES:
        stack.extend(inst.called_computation_ids)
  return root_opcode, frozenset(opcodes), frozenset(targets)


def _build_instruction_info(
    inst: Any, comps: Mapping[int, Any]
) -> HloInstructionInfo:
  """Constructs summary metadata for a single HloInstructionProto."""
  fusion_backend = ""
  root_opcode = ""
  fused_opcodes: frozenset[str] = frozenset()
  fused_targets: frozenset[str] = frozenset()
  if inst.opcode == "fusion":
    fusion_backend = backend_fusion_kind(inst.backend_config)
    if inst.called_computation_ids:
      root_opcode, fused_opcodes, fused_targets = _collect_fused_body(
          inst.called_computation_ids[0], comps
      )
  return HloInstructionInfo(
      opcode=inst.opcode,
      op_name=clean_op_name(inst.metadata.op_name),
      custom_call_target=inst.custom_call_target,
      fusion_kind=inst.fusion_kind,
      backend_fusion_kind=fusion_backend,
      fused_root_opcode=root_opcode,
      fused_opcodes=fused_opcodes,
      fused_custom_call_targets=fused_targets,
  )


def _is_active_hlo_proto(key: str, proto: Any) -> bool:
  """Returns whether `proto` is a non-sentinel module with computations."""
  return key != NO_MODULE_SENTINEL and bool(proto.hlo_module.computations)


class HloIndex:
  """Index of active HLO instructions keyed by fingerprint or unique name."""

  def __init__(self, protos: Mapping[str, Any]):
    """Initializes the instance.

    Skips the 'NO_MODULE' sentinel and any HloProto with empty computations
    before setting has_protos or counting unique bare module names.

    Args:
      protos: HloProto messages keyed by module identifier.
    """
    self._by_fp: dict[tuple[str, str], HloEntry] = {}
    self._by_prog: dict[tuple[str, str], HloEntry] = {}
    self._known_fps: set[str] = set()
    self._unique_progs: set[str] = set()
    self._info_cache: dict[int, HloInstructionInfo] = {}
    active = {
        key: proto
        for key, proto in protos.items()
        if _is_active_hlo_proto(key, proto)
    }
    self._has_protos = bool(active)
    parsed: dict[str, tuple[str, str | None]] = {}
    name_counts: collections.Counter[str] = collections.Counter()
    for key, proto in active.items():
      bare, _ = parse_module_name(proto.hlo_module.name or key)
      _, fingerprint = parse_module_name(key)
      parsed[key] = (bare, fingerprint)
      name_counts[bare] += 1
    for key, proto in active.items():
      bare, fingerprint = parsed[key]
      if fingerprint is not None:
        self._known_fps.add(fingerprint)
      is_unique = name_counts[bare] == 1
      if is_unique:
        self._unique_progs.add(bare)
      self._index_module(key, proto, bare, fingerprint, is_unique)

  @property
  def has_protos(self) -> bool:
    """Whether at least one active HloProto was loaded."""
    return self._has_protos

  def has_module(self, program_id: str | None, program: str) -> bool:
    """Returns True if an active module matches `program_id` or `program`.

    Args:
      program_id: Decimal program id string, or None to check only the unique
        bare module name.
      program: Module name with any trailing '(id)' suffix removed.
    """
    if program_id is not None and program_id in self._known_fps:
      return True
    return program in self._unique_progs

  def lookup_entry(
      self, program_id: str | None, program: str, inst_name: str
  ) -> HloEntry | None:
    """Returns the HloEntry for `program_id`, else for a unique `program`.

    Args:
      program_id: Decimal program id string, or None to skip fingerprint lookup.
      program: Module name with any trailing '(id)' suffix removed.
      inst_name: Instruction name, with or without a leading '%'.

    Returns:
      The matching HloEntry, or None when no matching module or instruction
      exists.
    """
    clean_name = inst_name.lstrip("%")
    if program_id is not None:
      hit = self._by_fp.get((program_id, clean_name))
      if hit is not None:
        return hit
    return self._by_prog.get((program, clean_name))

  def lookup(
      self, program_id: str | None, program: str, inst_name: str
  ) -> HloInstructionInfo | None:
    """Returns cached instruction metadata by fingerprint, else unique name.

    Args:
      program_id: Decimal program id string, or None to skip fingerprint lookup.
      program: Module name with any trailing '(id)' suffix removed.
      inst_name: Instruction name, with or without a leading '%'.

    Returns:
      The matching HloInstructionInfo, or None when no matching module or
      instruction exists.
    """
    entry = self.lookup_entry(program_id, program, inst_name)
    if entry is None:
      return None
    cache_key = id(entry)
    info = self._info_cache.get(cache_key)
    if info is None:
      info = _build_instruction_info(entry.inst, entry.comps)
      self._info_cache[cache_key] = info
    return info

  def _index_module(
      self,
      key: str,
      proto: Any,
      bare: str,
      fingerprint: str | None,
      is_unique: bool,
  ) -> None:
    """Indexes every instruction in one active HloProto module."""
    comps = {comp.id: comp for comp in proto.hlo_module.computations}
    for comp in proto.hlo_module.computations:
      by_id = {inst.id: inst for inst in comp.instructions}
      for inst in comp.instructions:
        entry = HloEntry(
            module_key=key,
            comp_name=comp.name,
            inst=inst,
            by_id=by_id,
            comps=comps,
        )
        clean_name = inst.name.lstrip("%")
        if fingerprint is not None:
          self._by_fp.setdefault((fingerprint, clean_name), entry)
        if is_unique:
          self._by_prog.setdefault((bare, clean_name), entry)


def _gpu_module_alias_keys(key: str, proto: Any) -> Sequence[str]:
  """Returns derived 'name(id)' lookup keys for one active HloProto."""
  aliases: list[str] = []
  bare, fingerprint = parse_module_name(key)
  if bare and fingerprint is not None:
    aliases.append(f"{bare}({fingerprint})")
  module_name = proto.hlo_module.name
  if module_name:
    aliases.append(f"{module_name}({proto.hlo_module.id})")
  return aliases


def _extract_gpu_module_maps(
    proto: Any,
) -> tuple[
    Mapping[str, tuple[str, str]],
    Mapping[str, Sequence[tuple[str, str, str]]],
]:
  """Returns instruction and called-subcomputation maps for one HloProto."""
  single = time_breakdown.instruction_table([proto])
  module_name = proto.hlo_module.name
  return single.instructions[module_name], single.called[module_name]


def build_gpu_instruction_table(
    protos: Mapping[str, Any],
) -> GpuInstructionTable:
  """Builds GPU kernel-to-instruction lookup tables from active HloProtos.

  Args:
    protos: HloProto messages keyed by module identifier.

  Returns:
    A GpuInstructionTable keyed by module key, hlo_module.name, and derived
    'name(id)' aliases from parsed fingerprints and hlo_module.id.
  """
  inst_tables: dict[str, Mapping[str, tuple[str, str]]] = {}
  call_tables: dict[str, Mapping[str, Sequence[tuple[str, str, str]]]] = {}
  inst_aliases: dict[str, Mapping[str, tuple[str, str]]] = {}
  call_aliases: dict[str, Mapping[str, Sequence[tuple[str, str, str]]]] = {}
  for key, proto in protos.items():
    if not _is_active_hlo_proto(key, proto):
      continue
    inst_map, call_subcomps = _extract_gpu_module_maps(proto)
    if key:
      inst_tables[key] = inst_map
      call_tables[key] = call_subcomps
    module_name = proto.hlo_module.name
    if module_name:
      inst_tables[module_name] = inst_map
      call_tables[module_name] = call_subcomps
    for alias in _gpu_module_alias_keys(key, proto):
      inst_aliases.setdefault(alias, inst_map)
      call_aliases.setdefault(alias, call_subcomps)
  # Insert derived aliases in a second pass so exact keys always win.
  for alias, inst_map in inst_aliases.items():
    inst_tables.setdefault(alias, inst_map)
    call_tables.setdefault(alias, call_aliases[alias])
  return GpuInstructionTable(
      instruction_map=inst_tables, call_subcomps=call_tables
  )


def instruction_name(event: OpEvent) -> str:
  """Returns the canonical instruction name of an XLA Ops event."""
  if event.display_name:
    return event.display_name
  if "=" in event.name:
    return event.name.split("=", 1)[0].strip().lstrip("%")
  return event.name


def is_collective_name(name: str) -> bool:
  """Returns whether an instruction name or text names a collective leaf op."""
  return time_breakdown.is_collective_name(name)


def parse_hlo_opcode(instruction_text: str) -> str:
  """Returns the HLO opcode parsed from instruction text, or empty string."""
  return time_breakdown.opcode(instruction_text)


def collective_kind(event: OpEvent) -> str | None:
  """Classifies an XLA Ops event as a collective communication phase.

  Args:
    event: Decoded XLA Ops event with optional offload_type stat.

  Returns:
    'sync', 'async_done', or 'async_start' for collective events, or None for
    non-collective events.
  """
  return time_breakdown.collective_kind(
      time_breakdown.Event(event.name, "", 0, 0, event.stats)
  )


def is_tpu_plane(plane: Any) -> bool:
  """Returns whether `plane` is a numbered TPU TensorCore plane."""
  return plane.name.isascii() and time_breakdown.is_tensor_core_plane(
      plane.name
  )


def is_gpu_plane(plane: Any) -> bool:
  """Returns whether `plane` is a numbered GPU device plane."""
  return plane.name.isascii() and time_breakdown.is_gpu_plane(plane.name)


def is_device_plane(plane: Any) -> bool:
  """Returns whether `plane` is a numbered TPU TensorCore or GPU plane."""
  return is_tpu_plane(plane) or is_gpu_plane(plane)


def first_line(plane: Any, name: str) -> Any | None:
  """Returns the first XLine named `name` on `plane`, or None when absent."""
  return next((line for line in plane.lines if line.name == name), None)


def timed_duration_ps(raw_event: Any) -> int:
  """Returns 0 when `raw_event` sets num_occurrences, else duration_ps."""
  if raw_event.WhichOneof("data") == "num_occurrences":
    return 0
  return raw_event.duration_ps


def decode_stat_value(
    stat: Any,
    stat_meta: Mapping[int, Any],
    *,
    keep_raw_bytes: bool = False,
) -> DecodedStat | None:
  """Decodes one XStat value.

  Args:
    stat: The XStat protobuf message.
    stat_meta: The owning plane's stat_metadata mapping.
    keep_raw_bytes: When True, returns raw bytes for bytes_value instead of a
      length placeholder string.

  Returns:
    The decoded scalar value, or None when the value oneof is unset.
  """
  match stat.WhichOneof("value"):
    case "double_value":
      return stat.double_value
    case "uint64_value":
      return stat.uint64_value
    case "int64_value":
      return stat.int64_value
    case "str_value":
      return stat.str_value
    case "ref_value":
      ref = stat_meta.get(stat.ref_value)
      return ref.name if (ref is not None and ref.name) else str(stat.ref_value)
    case "bytes_value":
      if keep_raw_bytes:
        return stat.bytes_value
      return f"<{len(stat.bytes_value)} bytes>"
    case _:
      return None


def _decode_event_stats(
    raw_event: Any,
    meta: Any | None,
    stat_meta: Mapping[int, Any],
    wanted_ids: Mapping[int, str],
    raw_bytes_stats: AbstractSet[str],
    meta_cache: MutableMapping[int, Mapping[str, DecodedStat | None]],
) -> Mapping[str, DecodedStat | None]:
  """Decodes wanted stats for one event, with event overriding metadata."""
  mid = raw_event.metadata_id
  base_stats = meta_cache.get(mid)
  if base_stats is None:
    built: dict[str, DecodedStat | None] = {}
    if meta is not None:
      for stat in meta.stats:
        sname = wanted_ids.get(stat.metadata_id)
        if sname is not None:
          built[sname] = decode_stat_value(
              stat, stat_meta, keep_raw_bytes=sname in raw_bytes_stats
          )
    meta_cache[mid] = built
    base_stats = built
  merged: dict[str, DecodedStat | None] | None = None
  for stat in raw_event.stats:
    sname = wanted_ids.get(stat.metadata_id)
    if sname is not None:
      if merged is None:
        merged = dict(base_stats)
      merged[sname] = decode_stat_value(
          stat, stat_meta, keep_raw_bytes=sname in raw_bytes_stats
      )
  return merged if merged is not None else base_stats


def _select_gpu_stream_lines(plane: Any) -> list[Any]:
  """Returns the GPU stream lines used for the virtual XLA Ops view."""
  stream_lines = [
      line for line in plane.lines if line.name.startswith("Stream #")
  ]
  if stream_lines:
    return stream_lines
  stream_lines = [
      line
      for line in plane.lines
      if any(tag in line.name for tag in ("Compute", "Memcpy", "Memset"))
  ]
  if stream_lines:
    return stream_lines
  return [
      line
      for line in plane.lines
      if line.name.startswith(time_breakdown.XLA_OPS_LINE)
  ]


def _match_gpu_subcomp(
    kernel_name: str,
    tf_op_raw: str,
    sub_insts: Sequence[tuple[str, str, str]],
) -> tuple[str, str]:
  """Returns the unique matching (name, opcode) inside a called computation."""
  tf_op = tf_op_raw
  if tf_op.startswith(_MODULE_SCOPE_PREFIX):
    tf_op = tf_op[len(_MODULE_SCOPE_PREFIX) :].strip()
  kernel_dots = kernel_name.replace("_", ".")
  matches: list[tuple[str, str]] = []
  for sub_name, sub_opcode, sub_meta_op in sub_insts:
    if not sub_name:
      continue
    if (
        kernel_name == sub_name
        or kernel_dots == sub_name
        or sub_name in kernel_name
    ):
      matches.append((sub_name, sub_opcode))
    elif (
        tf_op and sub_meta_op and (sub_meta_op in tf_op or tf_op in sub_meta_op)
    ):
      matches.append((sub_name, sub_opcode))
  return matches[0] if len(matches) == 1 else ("", "")


def _format_program_id(raw_pid: DecodedStat | None) -> str | None:
  """Returns `raw_pid` as an unsigned 64-bit decimal string, or None."""
  if raw_pid is None or isinstance(raw_pid, (bool, bytes)):
    return None
  try:
    return str(int(raw_pid) % _UINT64_MOD)
  except (TypeError, ValueError, OverflowError):
    # Non-numeric or non-finite program_id stats carry no valid fingerprint.
    return None


def _gpu_program_label(mod: str, raw_pid: DecodedStat | None) -> str:
  """Returns `mod(pid)` with unsigned 64-bit numeric `pid`, else `mod`."""
  if not mod or raw_pid is None:
    return mod
  pid_text = _format_program_id(raw_pid)
  return f"{mod}({pid_text if pid_text is not None else raw_pid})"


def _attribute_gpu_kernel(
    kernel_name: str,
    stats: Mapping[str, DecodedStat | None],
    table: GpuInstructionTable,
) -> tuple[str, str]:
  """Returns (event_name, display_name) for one GPU stream kernel."""
  hlo_op = stats.get("hlo_op")
  hlo_mod = stats.get("hlo_module")
  mod_str = str(hlo_mod) if hlo_mod else ""
  prog_key = _gpu_program_label(mod_str, stats.get("program_id"))
  inst_map = table.instruction_map.get(prog_key)
  if inst_map is not None:
    call_subcomps = table.call_subcomps.get(prog_key, {})
  else:
    inst_map = table.instruction_map.get(mod_str, {})
    call_subcomps = table.call_subcomps.get(mod_str, {})
  resolved_inst = ""
  opcode = ""
  direct = inst_map.get(kernel_name) if inst_map else None
  if direct is not None:
    resolved_inst, opcode = direct
  elif hlo_op:
    op_str = str(hlo_op)
    sub_insts = (
        call_subcomps.get(op_str)
        or call_subcomps.get(op_str.replace(".", "_"))
        or ()
    )
    if sub_insts:
      resolved_inst, opcode = _match_gpu_subcomp(
          kernel_name, str(stats.get("tf_op") or ""), sub_insts
      )
    if not resolved_inst and inst_map:
      resolved_inst, opcode = inst_map.get(op_str, ("", ""))
    elif not resolved_inst:
      resolved_inst = op_str
  if not resolved_inst:
    return kernel_name, kernel_name
  if opcode:
    return f"%{resolved_inst} = {opcode}()", resolved_inst
  return f"%{resolved_inst} = ()", resolved_inst


def _load_gpu_stream_events(
    plane: Any,
    wanted_stats: AbstractSet[str],
    raw_bytes_stats: AbstractSet[str],
    table: GpuInstructionTable,
) -> list[OpEvent]:
  """Loads positive-duration GPU virtual stream events in sorted order."""
  stream_lines = _select_gpu_stream_lines(plane)
  if not stream_lines:
    return []
  needed = wanted_stats | raw_bytes_stats | _GPU_REQUIRED_STATS
  stat_meta = plane.stat_metadata
  wanted_ids = {
      sid: meta.name for sid, meta in stat_meta.items() if meta.name in needed
  }
  event_meta = plane.event_metadata
  meta_cache: dict[int, Mapping[str, DecodedStat | None]] = {}
  out: list[OpEvent] = []
  for stream_line in stream_lines:
    is_host_copy = (
        "MemcpyH2D" in stream_line.name or "MemcpyD2H" in stream_line.name
    )
    base_ps = stream_line.timestamp_ns * PS_PER_NS
    for raw_event in stream_line.events:
      duration_ps = timed_duration_ps(raw_event)
      if duration_ps <= 0:
        continue
      meta = event_meta.get(raw_event.metadata_id)
      stats = _decode_event_stats(
          raw_event, meta, stat_meta, wanted_ids, raw_bytes_stats, meta_cache
      )
      if (
          is_host_copy
          and not stats.get("hlo_op")
          and not stats.get("hlo_module")
      ):
        continue
      kernel_name = (
          meta.name if meta is not None else str(raw_event.metadata_id)
      )
      ev_name, disp_name = _attribute_gpu_kernel(kernel_name, stats, table)
      out.append(
          OpEvent(
              ev_name,
              disp_name,
              base_ps + raw_event.offset_ps,
              duration_ps,
              stats,
              kernel_name,
              True,
          )
      )
  out.sort(key=lambda event: (event.start_ps, event.duration_ps))
  return out


def load_positive_op_events(
    plane: Any,
    wanted_stats: AbstractSet[str],
    *,
    gpu_table: GpuInstructionTable | None = None,
    raw_bytes_stats: AbstractSet[str] = frozenset(),
) -> list[OpEvent]:
  """Loads positive-duration XLA Ops events, decoding only requested stats.

  Reads the physical 'XLA Ops' line when present. On a GPU plane without a
  physical 'XLA Ops' line, builds the non-nesting virtual stream view. Events
  whose 'data' oneof is 'num_occurrences' get duration 0 and are dropped.

  Args:
    plane: A TPU or GPU device XPlane message.
    wanted_stats: Stat names to decode on each event.
    gpu_table: Optional GPU HLO attribution table, or None to use an empty table
      when decoding a GPU virtual stream plane.
    raw_bytes_stats: Stat names to decode with raw bytes preserved.

  Returns:
    Positive-duration OpEvent items in line order, or sorted by
    (start_ps, duration_ps) for GPU virtual streams.
  """
  raw_line = first_line(plane, time_breakdown.XLA_OPS_LINE)
  if raw_line is None:
    if not is_gpu_plane(plane):
      return []
    table = gpu_table if gpu_table is not None else GpuInstructionTable()
    return _load_gpu_stream_events(plane, wanted_stats, raw_bytes_stats, table)
  needed = wanted_stats | raw_bytes_stats
  stat_meta = plane.stat_metadata
  wanted_ids = {
      sid: meta.name for sid, meta in stat_meta.items() if meta.name in needed
  }
  event_meta = plane.event_metadata
  meta_cache: dict[int, Mapping[str, DecodedStat | None]] = {}
  base_ps = raw_line.timestamp_ns * PS_PER_NS
  out: list[OpEvent] = []
  for raw_event in raw_line.events:
    duration_ps = timed_duration_ps(raw_event)
    if duration_ps <= 0:
      continue
    meta = event_meta.get(raw_event.metadata_id)
    stats = _decode_event_stats(
        raw_event, meta, stat_meta, wanted_ids, raw_bytes_stats, meta_cache
    )
    out.append(
        OpEvent(
            meta.name if meta is not None else "",
            meta.display_name if meta is not None else "",
            base_ps + raw_event.offset_ps,
            duration_ps,
            stats,
        )
    )
  return out


def compute_self_times(events: Sequence[OpEvent]) -> list[int]:
  """Returns self time in picoseconds aligned with `events`.

  On physical lines, subtracts each child event from the innermost earlier
  event that fully contains it, clamped at 0. Non-nesting GPU virtual stream
  events keep their full duration.

  Args:
    events: Events from one device plane's XLA Ops view.

  Returns:
    A list of non-negative self-time durations in picoseconds.
  """
  if not events:
    return []
  if all(event.non_nesting for event in events):
    return [max(0, event.duration_ps) for event in events]
  order = sorted(
      (i for i, _ in enumerate(events)),
      key=lambda i: (events[i].start_ps, -events[i].duration_ps),
  )
  self_ps = [event.duration_ps for event in events]
  stack: list[int] = []
  for i in order:
    event = events[i]
    while stack and events[stack[-1]].end_ps <= event.start_ps:
      stack.pop()
    if stack:
      parent = events[stack[-1]]
      can_nest = not (event.non_nesting and parent.non_nesting)
      if can_nest and event.end_ps <= parent.end_ps:
        self_ps[stack[-1]] -= event.duration_ps
    stack.append(i)
  return [max(0, value) for value in self_ps]


def _decode_positive_spans(plane: Any, raw_line: Any) -> list[OpEvent]:
  """Decodes positive-duration events on one line without stat payloads."""
  base_ps = raw_line.timestamp_ns * PS_PER_NS
  event_meta = plane.event_metadata
  out: list[OpEvent] = []
  for raw_event in raw_line.events:
    duration_ps = timed_duration_ps(raw_event)
    if duration_ps <= 0:
      continue
    meta = event_meta.get(raw_event.metadata_id)
    out.append(
        OpEvent(
            meta.name if meta is not None else "",
            meta.display_name if meta is not None else "",
            base_ps + raw_event.offset_ps,
            duration_ps,
        )
    )
  return out


@dataclasses.dataclass
class _ModuleCluster:
  """One merged GPU XLA Modules span across disjoint stream lines."""

  rep: OpEvent
  start_ps: int
  end_ps: int
  lines: set[int]


def _select_merge_cluster(
    clusters: Sequence[_ModuleCluster],
    active: Sequence[int],
    event: OpEvent,
    line_index: int,
) -> int | None:
  """Selects the active GPU module cluster that should absorb `event`."""
  best_overlap: int | None = None
  best_gap_index: int | None = None
  best_gap = _CROSS_STREAM_MERGE_GAP_PS + 1
  for cluster_index in active:
    cluster = clusters[cluster_index]
    if line_index in cluster.lines:
      continue
    if cluster.end_ps > event.start_ps or cluster.start_ps == event.start_ps:
      if best_overlap is None:
        best_overlap = cluster_index
    else:
      gap = event.start_ps - cluster.end_ps
      if gap <= _CROSS_STREAM_MERGE_GAP_PS and gap < best_gap:
        best_gap = gap
        best_gap_index = cluster_index
  return best_overlap if best_overlap is not None else best_gap_index


def _merge_gpu_module_lines(
    plane: Any, mod_lines: Sequence[Any]
) -> list[OpEvent]:
  """Merges per-stream GPU XLA Modules lines into unified module spans."""
  by_name: dict[str, list[tuple[OpEvent, int]]] = collections.defaultdict(list)
  for line_index, mod_line in enumerate(mod_lines):
    for event in _decode_positive_spans(plane, mod_line):
      by_name[event.name].append((event, line_index))
  kept: list[OpEvent] = []
  for items in by_name.values():
    items.sort(
        key=lambda item: (item[0].start_ps, -item[0].duration_ps, item[1])
    )
    clusters: list[_ModuleCluster] = []
    active: list[int] = []
    for event, line_index in items:
      active = [
          idx
          for idx in active
          if event.start_ps <= clusters[idx].end_ps + _CROSS_STREAM_MERGE_GAP_PS
      ]
      hit = _select_merge_cluster(clusters, active, event, line_index)
      if hit is not None:
        cluster = clusters[hit]
        cluster.end_ps = max(cluster.end_ps, event.end_ps)
        cluster.lines.add(line_index)
      else:
        active.append(len(clusters))
        clusters.append(
            _ModuleCluster(event, event.start_ps, event.end_ps, {line_index})
        )
    for cluster in clusters:
      duration = cluster.end_ps - cluster.start_ps
      if duration != cluster.rep.duration_ps:
        kept.append(dataclasses.replace(cluster.rep, duration_ps=duration))
      else:
        kept.append(cluster.rep)
  kept.sort(key=lambda event: event.start_ps)
  return kept


def _synthesize_gpu_modules(op_events: Sequence[OpEvent]) -> list[OpEvent]:
  """Builds contiguous module spans from GPU op hlo_module stats."""
  runs: list[OpEvent] = []
  cur_mod = ""
  cur_pid: DecodedStat | None = None
  cur_start = 0
  cur_end = 0
  for event in op_events:
    if event.duration_ps <= 0:
      continue
    raw_mod = event.stats.get("hlo_module")
    if not raw_mod:
      continue
    mod = str(raw_mod)
    pid = event.stats.get("program_id")
    if mod != cur_mod or event.start_ps > cur_end + _MAX_SYNTH_MODULE_GAP_PS:
      if cur_mod:
        pname = _gpu_program_label(cur_mod, cur_pid)
        runs.append(OpEvent(pname, cur_mod, cur_start, cur_end - cur_start))
      cur_mod = mod
      cur_pid = pid
      cur_start = event.start_ps
      cur_end = event.end_ps
    else:
      cur_end = max(cur_end, event.end_ps)
  if cur_mod:
    pname = _gpu_program_label(cur_mod, cur_pid)
    runs.append(OpEvent(pname, cur_mod, cur_start, cur_end - cur_start))
  runs.sort(key=lambda event: event.start_ps)
  return runs


def load_module_events(
    plane: Any,
    *,
    gpu_ops: Sequence[OpEvent] | None = None,
) -> list[OpEvent]:
  """Loads positive-duration XLA Modules spans for one device plane.

  Args:
    plane: A TPU or GPU device XPlane message.
    gpu_ops: Already-loaded GPU virtual stream events (with hlo_module and
      program_id stats), or None to decode them if synthesis is needed.

  Returns:
    Positive-duration module OpEvent spans.
  """
  raw_line = first_line(plane, time_breakdown.XLA_MODULES_LINE)
  if raw_line is not None:
    return _decode_positive_spans(plane, raw_line)
  if not is_gpu_plane(plane):
    return []
  mod_lines = [
      line
      for line in plane.lines
      if line.name.startswith(time_breakdown.XLA_MODULES_LINE)
  ]
  if mod_lines:
    return _merge_gpu_module_lines(plane, mod_lines)
  ops = gpu_ops
  if ops is None:
    ops = _load_gpu_stream_events(
        plane, frozenset(), frozenset(), GpuInstructionTable()
    )
  return _synthesize_gpu_modules(ops)


class ModuleFinder:
  """Indexed lookup for the enclosing or overlapping XLA Modules event."""

  def __init__(self, modules: Sequence[OpEvent]):
    """Initializes the instance.

    Args:
      modules: XLA Modules events of one plane, in line order.
    """
    self._modules = [mod for mod in modules if mod.duration_ps > 0]
    self._order = sorted(
        (i for i, _ in enumerate(self._modules)),
        key=lambda i: self._modules[i].start_ps,
    )
    self._starts = [self._modules[i].start_ps for i in self._order]
    self._ends = [self._modules[i].end_ps for i in self._order]
    self._max_end = (
        list(itertools.accumulate(self._ends, max)) if self._ends else []
    )

  def find(self, start_ps: int, end_ps: int) -> OpEvent | None:
    """Returns the first containing module, else the first overlapping one.

    Args:
      start_ps: Inclusive op start timestamp in picoseconds.
      end_ps: Exclusive op end timestamp in picoseconds.

    Returns:
      The matching module OpEvent, or None when no module contains or overlaps
      [start_ps, end_ps].
    """
    hi_overlap = bisect.bisect_left(self._starts, end_ps)
    hi_contain = bisect.bisect_right(self._starts, start_ps)
    best_contain: int | None = None
    best_overlap: int | None = None
    j = max(hi_overlap, hi_contain) - 1
    while j >= 0 and self._max_end[j] >= start_ps:
      i = self._order[j]
      m_start = self._starts[j]
      m_end = self._ends[j]
      if m_start <= start_ps and m_end >= end_ps:
        if best_contain is None or i < best_contain:
          best_contain = i
      if m_start < end_ps and m_end > start_ps:
        if best_overlap is None or i < best_overlap:
          best_overlap = i
      j -= 1
    if best_contain is not None:
      return self._modules[best_contain]
    if best_overlap is not None:
      return self._modules[best_overlap]
    return None


def resolve_event_program(
    event: OpEvent, finder: ModuleFinder
) -> tuple[str, str | None]:
  """Resolves (bare_program_name, program_id_text) for one XLA Ops event.

  Args:
    event: Decoded XLA Ops event.
    finder: ModuleFinder built from the plane's XLA Modules events.

  Returns:
    A pair of (program, program_id_text). program is 'unknown' when no module
    matches. program_id_text is None when neither the event program_id stat
    nor the enclosing module name carries an id.
  """
  module = finder.find(event.start_ps, event.end_ps)
  program = module.name.split("(", 1)[0] if module is not None else "unknown"
  pid_text = _format_program_id(event.stats.get("program_id"))
  if pid_text is not None:
    return program, pid_text
  if module is not None:
    matched = _MODULE_ID_RE.search(module.name)
    if matched is not None:
      return program, str(int(matched.group(1)))
  return program, None


def _decode_proto_varint(raw: bytes, index: int) -> tuple[int, int]:
  value = 0
  shift = 0
  while True:
    byte = raw[index]
    index += 1
    value |= (byte & 0x7F) << shift
    if byte & 0x80 == 0:
      return value, index
    shift += 7


def _tensor_core_global_id(plane: Any) -> int | None:
  """Reads CoreDetails field 6 (global_core_id) for a TensorCore plane."""
  for stat in plane.stats:
    stat_meta = plane.stat_metadata.get(stat.metadata_id)
    if stat_meta is None or stat_meta.name != _CORE_DETAILS_STAT:
      continue
    raw = stat.bytes_value or stat.str_value.encode("latin-1")
    fields: dict[int, int] = {}
    index = 0
    try:
      while index < len(raw):
        tag, index = _decode_proto_varint(raw, index)
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type == 0:
          fields[field_num], index = _decode_proto_varint(raw, index)
        elif wire_type == 2:
          length, index = _decode_proto_varint(raw, index)
          index += length
        elif wire_type == 1:
          index += 8
        elif wire_type == 5:
          index += 4
        else:
          break
    except IndexError:
      return None
    if fields.get(7, 0) != 0:
      return None
    return int(fields.get(6, 0))
  return None


def trace_host(file_name: str, xspace: Any) -> str:
  """Returns the host name of `xspace`, or the stem of `file_name`."""
  if xspace.hostnames:
    return xspace.hostnames[0]
  return file_name.removesuffix(".xplane.pb")


def plane_key_info(file_name: str, host: str, plane: Any) -> PlaneKeyInfo:
  """Returns core-key metadata for `plane` without retaining the XPlane."""
  return PlaneKeyInfo(
      file_name=file_name,
      host=host,
      plane_name=plane.name,
      global_core_id=_tensor_core_global_id(plane),
  )


def resolve_core_keys(
    entries: Sequence[PlaneKeyInfo], *, is_multihost: bool
) -> list[str]:
  """Resolves unique core keys for `entries` in input order.

  When two entries share (host, plane_name), entries with a TensorCore
  global_core_id are renamed to '/device:TPU:<global_core_id>'. Multi-host
  sessions prefix keys with '<host>/'. If keys still collide across files
  without core_details, the colliding keys are prefixed with '<file_name>/'.

  Args:
    entries: Ordered PlaneKeyInfo records across all traces in the session.
    is_multihost: Whether the session spans more than one distinct host.

  Returns:
    Resolved core keys matching the order of `entries`.
  """
  pair_counts = collections.Counter(
      (entry.host, entry.plane_name) for entry in entries
  )
  has_collision = any(count > 1 for count in pair_counts.values())
  staged: list[tuple[str, str, str]] = []
  key_counts: collections.Counter[str] = collections.Counter()
  for entry in entries:
    core_name = entry.plane_name
    if has_collision and entry.global_core_id is not None:
      core_name = f"{_TPU_PLANE_PREFIX}{entry.global_core_id}"
    core_key = f"{entry.host}/{core_name}" if is_multihost else core_name
    staged.append((entry.file_name, core_name, core_key))
    key_counts[core_key] += 1
  return [
      f"{file_name}/{core_name}" if key_counts[core_key] > 1 else core_key
      for file_name, core_name, core_key in staged
  ]


def list_device_planes(
    traces: Sequence[tuple[str, Any]],
) -> list[DevicePlane]:
  """Returns all device planes across `traces` with unique core keys.

  When two device planes share (host, plane.name), planes with a TensorCore
  core_details stat are renamed to '/device:TPU:<global_core_id>'. Multi-host
  sessions prefix keys with '<host>/'. If keys still collide across files
  without core_details, the colliding keys are prefixed with '<file_name>/'.

  Args:
    traces: Ordered pairs of (distinct file name, parsed XSpace message).

  Returns:
    DevicePlane entries in trace and plane order.
  """
  hosts: set[str] = set()
  infos: list[PlaneKeyInfo] = []
  planes: list[Any] = []
  for file_name, xspace in traces:
    host = trace_host(file_name, xspace)
    hosts.add(host)
    for plane in xspace.planes:
      if is_device_plane(plane):
        infos.append(plane_key_info(file_name, host, plane))
        planes.append(plane)
  keys = resolve_core_keys(infos, is_multihost=len(hosts) > 1)
  return [
      DevicePlane(
          host=info.host,
          core_key=core_key,
          plane=plane,
          file_name=info.file_name,
      )
      for info, core_key, plane in zip(infos, keys, planes, strict=True)
  ]


def _capture_window_ns(xspace: Any) -> int | None:
  """Returns the positive capture duration in ns from Task Environment."""
  values: dict[str, int | None] = {}
  for plane in xspace.planes:
    if plane.name != _TASK_ENVIRONMENT_PLANE:
      continue
    for stat in plane.stats:
      meta = plane.stat_metadata.get(stat.metadata_id)
      name = meta.name if meta is not None else ""
      if name in ("profile_start_time", "profile_stop_time"):
        raw_val = stat.uint64_value or stat.int64_value
        values.setdefault(name, int(raw_val) if raw_val != 0 else None)
  start = values.get("profile_start_time")
  stop = values.get("profile_stop_time")
  if start is None or stop is None or stop <= start:
    return None
  return stop - start


def _offset_out_of_range(offset_ps: int, duration_ps: int) -> bool:
  end_ps = offset_ps + duration_ps
  return abs(offset_ps) > _MAX_OFFSET_PS or abs(end_ps) > _MAX_OFFSET_PS


def _scan_suspect_candidates(
    xspace: Any, limit_ps: int
) -> tuple[list[tuple[Any, list[int]]], int | None]:
  """Finds candidate suspect event indices and the latest valid event end."""
  over_lines: list[tuple[Any, list[int]]] = []
  latest_end: int | None = None
  clocks: set[bool] = set()
  for plane in xspace.planes:
    for line in plane.lines:
      if not line.events:
        continue
      clocks.add(line.timestamp_ns >= _EPOCH_LINE_NS)
      base_ps = line.timestamp_ns * PS_PER_NS
      over: list[int] = []
      for i, event in enumerate(line.events):
        if (
            _offset_out_of_range(event.offset_ps, event.duration_ps)
            or event.duration_ps > limit_ps
        ):
          over.append(i)
        else:
          end_ps = base_ps + event.offset_ps + event.duration_ps
          latest_end = end_ps if latest_end is None else max(latest_end, end_ps)
      if over:
        over_lines.append((line, over))
  if len(clocks) > 1:
    return [], None
  return over_lines, latest_end


def drop_suspect_events(xspace: Any) -> int:
  """Removes events longer than the capture window allows from `xspace`.

  Args:
    xspace: A parsed XSpace message, mutated in place.

  Returns:
    The number of removed events.
  """
  window_ns = _capture_window_ns(xspace)
  if window_ns is None:
    return 0
  limit_ps = min(
      PS_PER_NS * max(2 * window_ns, window_ns + _WINDOW_MARGIN_NS),
      _INT64_MAX,
  )
  over_lines, latest_end = _scan_suspect_candidates(xspace, limit_ps)
  if latest_end is None:
    return 0
  dropped = 0
  for line, over in over_lines:
    base_ps = line.timestamp_ns * PS_PER_NS
    gone: list[int] = []
    for i in over:
      event = line.events[i]
      end_ps = base_ps + event.offset_ps + event.duration_ps
      if (event.duration_ps > limit_ps and end_ps > latest_end) or (
          _offset_out_of_range(event.offset_ps, event.duration_ps)
      ):
        gone.append(i)
    for i in reversed(gone):
      del line.events[i]
    dropped += len(gone)
  return dropped


def _expand_session_id(session_id: str) -> str:
  text = str(session_id)
  if text.startswith("~"):
    return str(pathlib.Path(text).expanduser())
  return text


def _local_trace_paths(source: str, host: str) -> list[str]:
  trace = pathlib.Path(source)
  if trace.is_file() and (
      not host
      or host in (
          trace_selection.trace_stem(trace),
          trace_selection.trace_host_name(trace),
      )
  ):
    return [str(trace)]
  return list(xprof_client.get_client().select_paths(source, host=host or None))


def _distinct_file_names(paths: Sequence[str]) -> list[str]:
  names = [os.path.basename(path) for path in paths]
  if len(set(names)) == len(names):
    return names
  root = os.path.commonpath(paths)
  return [os.path.relpath(path, root) for path in paths]


def _hlo_proto_stem(file_name: str) -> str | None:
  for suffix in HLO_PROTO_SUFFIXES:
    if file_name.endswith(suffix):
      return file_name[: -len(suffix)]
  return None


def _load_standalone_hlo_protos(
    trace_dirs: Sequence[pathlib.Path],
) -> dict[str, Any]:
  """Loads standalone *.hlo_proto.pb and *.hlo.pb files from `trace_dirs`."""
  candidates: list[tuple[str, pathlib.Path]] = []
  for directory in trace_dirs:
    if not directory.is_dir():
      continue
    try:
      entries = sorted(directory.iterdir())
    except OSError as e:
      _logger.warning("Could not list HLO directory %r: %r", directory, e)
      continue
    for entry in entries:
      stem = _hlo_proto_stem(entry.name)
      if stem is None or stem == NO_MODULE_SENTINEL or not entry.is_file():
        continue
      candidates.append((stem, entry))
  if not candidates:
    return {}
  proto_cls = hlo_proto_class()
  protos: dict[str, Any] = {}
  for stem, path in candidates:
    if stem in protos:
      continue
    try:
      raw = path.read_bytes()
      if not raw:
        continue
      proto = proto_cls()
      proto.ParseFromString(raw)
    except (OSError, ValueError, RuntimeError, message.DecodeError) as e:
      _logger.warning("Skipping unreadable HLO proto %r: %r", path.name, e)
      continue
    protos[stem] = proto
  return dict(sorted(protos.items()))


def _collect_embedded_hlo_protos(
    xspace: Any, protos: MutableMapping[str, Any]
) -> None:
  """Adds embedded 'Hlo Proto' blobs from `xspace` into `protos`."""
  proto_cls: type[Any] | None = None
  for name, raw in time_breakdown.embedded_hlo_blobs(xspace):
    if name in protos or name == NO_MODULE_SENTINEL:
      continue
    if proto_cls is None:
      proto_cls = hlo_proto_class()
    try:
      proto = proto_cls()
      proto.ParseFromString(raw)
    except (ValueError, RuntimeError, message.DecodeError) as e:
      _logger.warning("Skipping unreadable embedded HLO proto %r: %r", name, e)
      continue
    protos[name] = proto


def _load_embedded_hlo_protos(
    traces: Iterable[tuple[str, Any]],
) -> dict[str, Any]:
  """Loads embedded 'Hlo Proto' blobs from '/host:metadata' planes."""
  protos: dict[str, Any] = {}
  for _, xspace in traces:
    _collect_embedded_hlo_protos(xspace, protos)
    del xspace
  return dict(sorted(protos.items()))


def _has_active_hlo_proto(protos: Mapping[str, Any]) -> bool:
  """Returns True when `protos` holds at least one active HloProto."""
  return any(_is_active_hlo_proto(key, proto) for key, proto in protos.items())


def _load_embedded_hlo_protos_or_empty(
    session_id: str, traces: Iterable[tuple[str, Any]]
) -> dict[str, Any]:
  """Loads embedded HloProto blobs, returning {} on HLO loader failure."""
  protos: dict[str, Any] = {}
  # Iterate outside try/except so trace fetch and decode errors propagate.
  for _, xspace in traces:
    try:
      _collect_embedded_hlo_protos(xspace, protos)
    except (OSError, ValueError, RuntimeError) as e:
      _logger.warning(
          "Could not load embedded HLO protos for %r: %r", session_id, e
      )
      return {}
    del xspace
  return dict(sorted(protos.items()))


def _fetch_remote_hlo_protos(
    session_id: str, *, bypass_cache: bool = False
) -> dict[str, Any]:
  """Fetches HloProto messages from a remote profile server when available."""
  del session_id, bypass_cache
  return {}


def load_session_hlo_protos(
    session_id: str,
    traces: Sequence[tuple[str, Any]],
    *,
    trace_dirs: Sequence[pathlib.Path] = (),
    is_local: bool | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
  """Loads HloProto messages for a session without writing sidecar files.

  For local sessions, reads standalone '*.hlo_proto.pb' or '*.hlo.pb' files
  from `trace_dirs` first, then falls back to embedded '/host:metadata' blobs
  when no active standalone HLO proto exists.
  For remote sessions, fetches HLO protos from the profile server first, then
  falls back to embedded blobs when no active remote HLO proto exists.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    traces: Parsed (file name, XSpace) pairs of the session.
    trace_dirs: Local directories to scan for standalone HLO proto files.
    is_local: Whether the session is local, or None to ask the client.
    bypass_cache: Whether to bypass the client cache on remote HLO fetches.

  Returns:
    A dict mapping module identifier to parsed HloProto, sorted by key.
  """
  source = _expand_session_id(session_id)
  local = (
      is_local
      if is_local is not None
      else xprof_client.get_client().is_local_session(source)
  )
  if local:
    try:
      standalone = _load_standalone_hlo_protos(trace_dirs)
      if _has_active_hlo_proto(standalone):
        return standalone
      return _load_embedded_hlo_protos(traces)
    except (OSError, ValueError, RuntimeError) as e:
      _logger.warning("Could not load local HLO protos for %r: %r", source, e)
      return {}
  remote = _fetch_remote_hlo_protos(str(session_id), bypass_cache=bypass_cache)
  if _has_active_hlo_proto(remote):
    return remote
  return _load_embedded_hlo_protos_or_empty(session_id, traces)


def _parse_xspace_bytes(
    xspace_cls: type[Any], name: str, payload: bytes
) -> tuple[Any, int]:
  try:
    xspace = xspace_cls.FromString(payload)
  except message.DecodeError as e:
    raise InvalidTraceError(f"{name!r} is not a valid XSpace: {e!r}") from e
  return xspace, drop_suspect_events(xspace)


def _iter_trace_pairs(
    items: Iterable[tuple[str, Any, int]],
) -> Iterator[tuple[str, Any]]:
  """Yields (file name, XSpace) pairs and releases each XSpace on resume."""
  for name, xspace, _ in items:
    yield name, xspace
    del xspace


def _iter_local_traces(
    xspace_cls: type[Any], paths: Sequence[str]
) -> Iterator[tuple[str, Any, int]]:
  """Yields one parsed local (file name, XSpace, dropped count) per file."""
  for path, name in zip(paths, _distinct_file_names(paths), strict=True):
    with open(path, "rb") as trace_file:
      payload = trace_file.read()
    xspace, removed = _parse_xspace_bytes(xspace_cls, name, payload)
    del payload
    yield name, xspace, removed
    del xspace


def _iter_remote_traces(
    client: Any,
    xspace_cls: type[Any],
    session_key: str,
    hosts: Sequence[str],
    *,
    bypass_cache: bool,
    include_hlo: str,
) -> Iterator[tuple[str, Any, int]]:
  """Yields one parsed remote (file name, XSpace, dropped count) per host."""
  for host_name in hosts:
    name = f"{host_name or 'session'}.xplane.pb"
    payload = client.get_serialized_xspace(
        session_key,
        host=host_name,
        bypass_cache=bypass_cache,
        include_hlo=include_hlo,
    )
    xspace, removed = _parse_xspace_bytes(xspace_cls, name, payload)
    del payload
    yield name, xspace, removed
    del xspace


def _remote_hosts(client: Any, session_key: str, host: str) -> list[str]:
  if host:
    return [host]
  return sorted(client.get_hosts(session_key) or []) or [""]


def _open_local_session_stream(
    xspace_cls: type[Any], source: str, host: str
) -> tuple[dict[str, Any], Iterable[tuple[str, Any]]]:
  """Resolves local HLO protos and returns a one-file-at-a-time stream."""
  paths = sorted(_local_trace_paths(source, host))
  trace_dirs = sorted({pathlib.Path(path).parent for path in paths})
  try:
    standalone = _load_standalone_hlo_protos(trace_dirs)
  except (OSError, ValueError, RuntimeError) as e:
    _logger.warning("Could not load local HLO protos for %r: %r", source, e)
    return {}, _iter_trace_pairs(_iter_local_traces(xspace_cls, paths))
  if _has_active_hlo_proto(standalone):
    return standalone, _iter_trace_pairs(_iter_local_traces(xspace_cls, paths))
  first_pass = _iter_trace_pairs(_iter_local_traces(xspace_cls, paths))
  if len(paths) <= 1:
    traces = list(first_pass)
    return _load_embedded_hlo_protos_or_empty(source, traces), traces
  embedded = _load_embedded_hlo_protos_or_empty(source, first_pass)
  return embedded, _iter_trace_pairs(_iter_local_traces(xspace_cls, paths))


def _open_remote_session_stream(
    client: Any,
    xspace_cls: type[Any],
    session_key: str,
    *,
    host: str,
    bypass_cache: bool,
) -> tuple[dict[str, Any], Iterable[tuple[str, Any]]]:
  """Resolves remote HLO protos and returns a one-host-at-a-time stream."""
  hosts = _remote_hosts(client, session_key, host)
  remote_hlos = _fetch_remote_hlo_protos(session_key, bypass_cache=bypass_cache)
  make_stream = functools.partial(
      _iter_remote_traces,
      client,
      xspace_cls,
      session_key,
      hosts,
      bypass_cache=bypass_cache,
  )
  if _has_active_hlo_proto(remote_hlos):
    return remote_hlos, _iter_trace_pairs(make_stream(include_hlo="false"))
  hlo_stream = _iter_trace_pairs(make_stream(include_hlo="true"))
  if len(hosts) <= 1:
    traces = list(hlo_stream)
    return _load_embedded_hlo_protos_or_empty(session_key, traces), traces
  # Without active remote HLO, collect embedded HLO from every host first
  # because hosts can run different programs. This trades a second fetch pass
  # (without HLO) for keeping only one parsed XSpace in memory.
  embedded = _load_embedded_hlo_protos_or_empty(session_key, hlo_stream)
  return embedded, _iter_trace_pairs(make_stream(include_hlo="false"))


def open_session_stream(
    session_id: str, *, host: str = "", bypass_cache: bool = False
) -> tuple[Mapping[str, Any], Iterable[tuple[str, Any]]]:
  """Resolves HLO protos and opens a single-use stream of session traces.

  Yields one parsed XSpace at a time (with suspect events removed) so callers
  can fold each trace and release it before reading the next one. When a
  multi-trace session has no active standalone or active remote HLO protos, a
  first pass collects embedded HLO protos across all traces before the returned
  iterable streams each trace for folding.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file. When
      empty on a remote session, reads every host returned by get_hosts in
      sorted order, or the default empty host when get_hosts returns no hosts.
    bypass_cache: Whether to bypass caches on remote XSpace and HLO fetches.

  Returns:
    A pair of (HloProto mapping keyed by module identifier, single-use iterable
    of (distinct file name, parsed XSpace) pairs).

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
    InvalidTraceError: If a trace file is not a valid XSpace.
  """
  xspace_cls = xplane_proto.xspace_class()
  source = _expand_session_id(session_id)
  client = xprof_client.get_client()
  if client.is_local_session(source):
    return _open_local_session_stream(xspace_cls, source, host)
  return _open_remote_session_stream(
      client,
      xspace_cls,
      str(session_id),
      host=host,
      bypass_cache=bypass_cache,
  )


def _load_remote_session_data(
    client: Any,
    xspace_cls: type[Any],
    session_key: str,
    *,
    host: str,
    bypass_cache: bool,
) -> tuple[list[tuple[str, Any]], dict[str, Any], int]:
  """Fetches remote XSpace traces across hosts and resolves their HLO protos."""
  hosts = _remote_hosts(client, session_key, host)
  remote_hlos = _fetch_remote_hlo_protos(session_key, bypass_cache=bypass_cache)
  has_active_hlo = _has_active_hlo_proto(remote_hlos)
  include_hlo = "false" if has_active_hlo else "true"
  traces: list[tuple[str, Any]] = []
  dropped = 0
  for name, xspace, removed in _iter_remote_traces(
      client,
      xspace_cls,
      session_key,
      hosts,
      bypass_cache=bypass_cache,
      include_hlo=include_hlo,
  ):
    dropped += removed
    traces.append((name, xspace))
  if has_active_hlo:
    return traces, remote_hlos, dropped
  embedded = _load_embedded_hlo_protos_or_empty(session_key, traces)
  return traces, embedded, dropped


def load_session(
    session_id: str, *, host: str = "", bypass_cache: bool = False
) -> LoadedSession:
  """Loads and parses XSpace traces and HloProto messages for one session.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file. When
      empty on a remote session, fetches every host returned by get_hosts in
      sorted order, or the default empty host when get_hosts returns no hosts.
    bypass_cache: Whether to bypass caches on remote XSpace and HLO fetches.

  Returns:
    A LoadedSession containing parsed traces (with suspect events removed) and
    HloProto messages.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
    InvalidTraceError: If a trace file is not a valid XSpace.
  """
  xspace_cls = xplane_proto.xspace_class()
  source = _expand_session_id(session_id)
  client = xprof_client.get_client()
  is_local = client.is_local_session(source)
  traces: list[tuple[str, Any]] = []
  trace_dirs: list[pathlib.Path] = []
  dropped = 0
  if is_local:
    paths = sorted(_local_trace_paths(source, host))
    trace_dirs = sorted({pathlib.Path(path).parent for path in paths})
    for name, xspace, removed in _iter_local_traces(xspace_cls, paths):
      dropped += removed
      traces.append((name, xspace))
    hlo_protos = load_session_hlo_protos(
        session_id, traces, trace_dirs=trace_dirs, is_local=True
    )
  else:
    traces, hlo_protos, dropped = _load_remote_session_data(
        client,
        xspace_cls,
        str(session_id),
        host=host,
        bypass_cache=bypass_cache,
    )
  return LoadedSession(
      traces=tuple(traces),
      hlo_protos=hlo_protos,
      trace_dirs=tuple(trace_dirs),
      is_local=is_local,
      dropped_suspect_events=dropped,
  )
