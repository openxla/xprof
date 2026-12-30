"""Loads XSpace traces and computes semantic-category roofline impact.

XSpace and HLO proto values use `Any` because the open-source package loads
those message classes dynamically from private descriptor pools.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
import dataclasses
from typing import Any, NamedTuple

from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
from xprof.cli.internal import roofline_impact
from xprof.cli.internal import roofline_impact_types as rit
from xprof.cli.internal import roofline_shape_cost

_IMPACT_EVENT_STATS = op_category.CATEGORY_STATS | frozenset(
    {"flops", "bytes_accessed"}
)
_TPU_RAW_BYTES_STATS = frozenset({"memory_access_breakdown"})
_XLA_OPS_LINE = "XLA Ops"


class _CachedEventMeta(NamedTuple):
  """Cached classification and async-phase fields for one event signature."""

  inst_name: str
  op_key: str
  category: str
  opcode: str
  is_custom_call: bool
  is_async: bool


class _EventCacheKey(NamedTuple):
  """Session-wide scalar memo key for event classification."""

  program_id: str | None
  program: str
  name: str
  display_name: str
  kernel: str
  hlo_category: hlo_op_loader.DecodedStat | None
  offload_type: hlo_op_loader.DecodedStat | None
  tf_op: hlo_op_loader.DecodedStat | None


class _HbmCacheKey(NamedTuple):
  """Session-wide scalar memo key for decoded TPU HBM breakdown bytes."""

  blob: bytes
  name: str
  hlo_category: hlo_op_loader.DecodedStat | None


@dataclasses.dataclass
class _ImpactStreamState:
  """Mutable per-session state holding no XSpace or submessage references."""

  protos: Mapping[str, Any]
  index: hlo_op_loader.HloIndex
  accumulator: roofline_impact.RooflineImpactAccumulator = dataclasses.field(
      default_factory=roofline_impact.RooflineImpactAccumulator
  )
  peak_inputs: list[rit.PlanePeakInput] = dataclasses.field(
      default_factory=list
  )
  event_cache: dict[_EventCacheKey, _CachedEventMeta] = dataclasses.field(
      default_factory=dict
  )
  hbm_cache: dict[_HbmCacheKey, int | None] = dataclasses.field(
      default_factory=dict
  )
  gpu_table: hlo_op_loader.GpuInstructionTable | None = None


def _coerce_stat_int(value: hlo_op_loader.DecodedStat | None) -> int:
  """Converts a decoded numeric stat to int, returning 0 when absent."""
  if value is None or isinstance(value, bool):
    return 0
  try:
    return int(value)
  except (ValueError, TypeError):
    return 0


def _container_flags(events: Sequence[hlo_op_loader.OpEvent]) -> Sequence[bool]:
  """Computes container flags with cached opcode parsing per event name."""
  opcode_cache: dict[tuple[str, hlo_op_loader.DecodedStat | None], str] = {}
  opcodes: list[str] = []
  for event in events:
    raw_cat = event.stats.get("hlo_category")
    key = (event.name, raw_cat)
    opcode = opcode_cache.get(key)
    if opcode is None:
      fallback = "" if not raw_cat else str(raw_cat)
      opcode = hlo_op_loader.parse_hlo_opcode(event.name) or fallback
      opcode_cache[key] = opcode
    opcodes.append(opcode)
  # Concurrent GPU virtual stream events never nest, so only control-flow
  # opcodes mark containers on those lines.
  if all(event.non_nesting for event in events):
    return [opcode in rit.CONTAINER_FLOW_OPCODES for opcode in opcodes]
  spans = [(event.start_ps, event.duration_ps) for event in events]
  return rit.compute_container_flags(spans, opcodes)


def _classify_cached_event(
    event: hlo_op_loader.OpEvent,
    *,
    program: str,
    program_id: str | None,
    index: hlo_op_loader.HloIndex,
    cache: MutableMapping[_EventCacheKey, _CachedEventMeta],
) -> _CachedEventMeta:
  """Returns cached classification and async-phase metadata for `event`."""
  stats = event.stats
  key = _EventCacheKey(
      program_id=program_id,
      program=program,
      name=event.name,
      display_name=event.display_name,
      kernel=event.kernel,
      hlo_category=stats.get("hlo_category"),
      offload_type=stats.get("offload_type"),
      tf_op=stats.get("tf_op"),
  )
  cached = cache.get(key)
  if cached is not None:
    return cached
  inst_name = hlo_op_loader.instruction_name(event)
  info = index.lookup(program_id, program, inst_name)
  features = op_category.build_features(event, inst_name, info)
  resolved = _CachedEventMeta(
      inst_name=inst_name,
      op_key=op_category.event_op_key(features),
      category=op_category.classify_op(features),
      opcode=features.opcode or features.hlo_category,
      is_custom_call=features.is_custom_call,
      is_async=rit.is_async_phase(
          inst_name=inst_name,
          hlo_category=features.hlo_category,
          opcode=features.opcode,
      ),
  )
  cache[key] = resolved
  return resolved


def _resolve_cached_hbm_bytes(
    event: hlo_op_loader.OpEvent,
    hbm_cache: MutableMapping[_HbmCacheKey, int | None],
) -> int | None:
  """Returns cached HBM breakdown bytes for one TPU leaf event, or None."""
  blob = event.stats.get("memory_access_breakdown")
  if not isinstance(blob, bytes) or not blob:
    return None
  raw_cat = event.stats.get("hlo_category")
  key = _HbmCacheKey(blob=blob, name=event.name, hlo_category=raw_cat)
  try:
    return hbm_cache[key]
  except KeyError:
    cat_text = "" if raw_cat is None else str(raw_cat)
    resolved = roofline_shape_cost.resolve_event_hbm_bytes(
        blob, event.name, cat_text
    )
    hbm_cache[key] = resolved
    return resolved


def _fold_plane_events(
    plane: Any, *, is_gpu: bool, state: _ImpactStreamState
) -> None:
  """Folds one device plane's positive-duration `XLA Ops` into `state`."""
  raw_bytes = frozenset() if is_gpu else _TPU_RAW_BYTES_STATS
  events = hlo_op_loader.load_positive_op_events(
      plane,
      _IMPACT_EVENT_STATS,
      gpu_table=state.gpu_table,
      raw_bytes_stats=raw_bytes,
  )
  if not events:
    return
  self_times = hlo_op_loader.compute_self_times(events)
  containers = _container_flags(events)
  gpu_ops = (
      events if hlo_op_loader.first_line(plane, _XLA_OPS_LINE) is None else None
  )
  finder = hlo_op_loader.ModuleFinder(
      hlo_op_loader.load_module_events(plane, gpu_ops=gpu_ops)
  )
  for event, self_ps, is_container in zip(
      events, self_times, containers, strict=True
  ):
    program, pid_text = hlo_op_loader.resolve_event_program(event, finder)
    meta = _classify_cached_event(
        event,
        program=program,
        program_id=pid_text,
        index=state.index,
        cache=state.event_cache,
    )
    is_tpu_leaf = not is_gpu and not is_container
    flops = _coerce_stat_int(event.stats.get("flops")) if is_tpu_leaf else 0
    bytes_val = (
        _coerce_stat_int(event.stats.get("bytes_accessed"))
        if is_tpu_leaf
        else 0
    )
    hbm_val = (
        _resolve_cached_hbm_bytes(event, state.hbm_cache)
        if bytes_val > 0
        else None
    )
    state.accumulator.add_raw(
        program_id=pid_text,
        program=program,
        inst_name=meta.inst_name,
        op_key=meta.op_key,
        category=meta.category,
        opcode=meta.opcode,
        is_custom_call=meta.is_custom_call,
        is_async=meta.is_async,
        inst_text=event.name,
        is_gpu=is_gpu,
        duration_ps=event.duration_ps,
        self_time_ps=self_ps,
        is_container=is_container,
        flops=flops,
        bytes_accessed=bytes_val,
        hbm_breakdown_bytes=hbm_val,
    )


def _fold_trace_planes(xspace: Any, state: _ImpactStreamState) -> None:
  """Folds one trace's device planes so submessage references drop on return."""
  for plane in xspace.planes:
    if not hlo_op_loader.is_device_plane(plane):
      continue
    is_gpu = hlo_op_loader.is_gpu_plane(plane)
    state.peak_inputs.append(
        rit.plane_peak_input_from_xplane(plane, is_gpu=is_gpu)
    )
    if is_gpu and state.gpu_table is None:
      state.gpu_table = hlo_op_loader.build_gpu_instruction_table(state.protos)
    _fold_plane_events(plane, is_gpu=is_gpu, state=state)


def _make_hlo_lookup(index: hlo_op_loader.HloIndex) -> rit.HloLookup:
  """Adapts `HloIndex.lookup_entry` to return `HloCostEntry` records."""

  def find_cost_entry(
      program_id: str | None, program: str, inst_name: str
  ) -> rit.HloCostEntry | None:
    entry = index.lookup_entry(program_id, program, inst_name)
    if entry is None:
      return None
    return rit.HloCostEntry(
        module_key=entry.module_key,
        comp_name=entry.comp_name,
        inst=entry.inst,
        by_id=entry.by_id,
        comps=entry.comps,
    )

  return find_cost_entry


def compute_roofline_impact_from_traces(
    traces: Iterable[tuple[str, Any]],
    hlo_protos: Mapping[str, Any] | None = None,
) -> rit.RooflineImpactResult:
  """Computes HBM-only roofline impact across all device planes in `traces`.

  Consumes `traces` in one pass and releases each parsed XSpace after folding
  its device planes.

  Args:
    traces: Ordered iterable of (distinct file name, parsed XSpace message).
    hlo_protos: Parsed HloProto messages keyed by module identifier, or None
      when the session has no HLO protos.

  Returns:
    The assembled `RooflineImpactResult` across the 12 semantic categories.
  """
  protos = hlo_protos if hlo_protos is not None else {}
  state = _ImpactStreamState(
      protos=protos, index=hlo_op_loader.HloIndex(protos)
  )
  for _, xspace in traces:
    _fold_trace_planes(xspace, state)
    del xspace
  device = rit.resolve_device(state.peak_inputs)
  return state.accumulator.build(
      device=device,
      categories=op_category.CATEGORIES,
      lookup_hlo=_make_hlo_lookup(state.index),
      hlo_protos=protos,
  )
