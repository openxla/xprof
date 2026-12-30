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
"""Session loader and runner for ordered anchor diff coverage."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
import contextlib
import dataclasses
import json
from typing import Any, TypeAlias

from google.protobuf import message

from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
from xprof.cli.internal import trace_diff_coverage
from xprof.cli.internal.oss import xplane_proto

_XLA_OPS_LINE = "XLA Ops"
_COLLECTIVE_CATEGORY = "collective"
_ENV_PLANE_NAME = "Task Environment"
_START_TIME_STAT = "profile_start_time"
_DEVICE_PLANE_PREFIX = "/device:"
_MAX_RELATIVE_LINE_NS = 1 << 50
_MIN_SIGNED_64 = -(1 << 63)
_MAX_SIGNED_64 = (1 << 63) - 1
_UINT64_SPAN = 1 << 64

_AnchorKey: TypeAlias = tuple[str | None, str, str]

_EventCacheKey: TypeAlias = tuple[
    str | None,
    str,
    str,
    str,
    str,
    hlo_op_loader.DecodedStat | None,
    hlo_op_loader.DecodedStat | None,
    hlo_op_loader.DecodedStat | None,
]


@dataclasses.dataclass(frozen=True, slots=True)
class _ResolvedEvent:
  """Cached classification, shape signature, and collective kind for an op."""

  op_key: str
  category: str
  op_name: str
  shape_sig: str | None
  collective_kind: str | None
  is_anchor: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _LineStamp:
  """Timestamp and device flag for one non-empty XLine."""

  timestamp_ns: int
  on_device: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _TraceClock:
  """Per-trace line origin (ps) and wall-clock origin of time zero (ns)."""

  base_ps: int
  wall_ns: int


def _extract_entry_shape_sig(entry: hlo_op_loader.HloEntry) -> str | None:
  """Extracts the layout-free shape signature for one indexed instruction."""
  inst = entry.inst
  result_shape = inst.shape if inst.HasField("shape") else None
  operand_shapes: dict[int, trace_diff_coverage.ShapeProtoLike | None] = {}
  for operand_id in inst.operand_ids:
    operand = entry.by_id.get(operand_id)
    if operand is not None:
      operand_shapes[operand_id] = (
          operand.shape if operand.HasField("shape") else None
      )
  return trace_diff_coverage.extract_proto_shape_signature(
      opcode=inst.opcode,
      result_shape=result_shape,
      operand_ids=inst.operand_ids,
      shapes_by_id=operand_shapes,
  )


def _resolve_event(
    event: hlo_op_loader.OpEvent,
    *,
    program: str,
    program_id: str | None,
    index: hlo_op_loader.HloIndex,
) -> _ResolvedEvent:
  """Classifies one XLA op event and resolves anchor-only metadata."""
  inst_name = hlo_op_loader.instruction_name(event)
  info = index.lookup(program_id, program, inst_name)
  features = op_category.build_features(event, inst_name, info)
  category = op_category.classify_op(features)
  is_anchor = category in trace_diff_coverage.ANCHOR_CATEGORIES
  shape_sig: str | None = None
  if is_anchor:
    entry = index.lookup_entry(program_id, program, inst_name)
    if entry is not None:
      shape_sig = _extract_entry_shape_sig(entry)
  collective_kind: str | None = None
  if category == _COLLECTIVE_CATEGORY:
    collective_kind = trace_diff_coverage.resolve_collective_kind(
        opcode=features.opcode,
        fused_opcodes=features.fused_opcodes,
        instruction_name=features.instruction_name,
        kernel_name=features.kernel_name,
    )
  return _ResolvedEvent(
      op_key=op_category.event_op_key(features),
      category=category,
      op_name=features.op_name,
      shape_sig=shape_sig,
      collective_kind=collective_kind,
      is_anchor=is_anchor,
  )


def _lookup_resolved_event(
    event: hlo_op_loader.OpEvent,
    *,
    program: str,
    program_id: str | None,
    index: hlo_op_loader.HloIndex,
    cache: MutableMapping[_EventCacheKey, _ResolvedEvent],
) -> _ResolvedEvent:
  """Returns the cached classification for `event`, resolving on a miss."""
  stats = event.stats
  cache_key: _EventCacheKey = (
      program_id,
      program,
      event.name,
      event.display_name,
      event.kernel,
      stats.get("hlo_category"),
      stats.get("offload_type"),
      stats.get("tf_op"),
  )
  resolved = cache.get(cache_key)
  if resolved is None:
    resolved = _resolve_event(
        event, program=program, program_id=program_id, index=index
    )
    cache[cache_key] = resolved
  return resolved


def _read_plane_start_ns(plane: Any) -> int:
  """Returns the last positive profile_start_time stat in ns, or 0."""
  stat_meta = plane.stat_metadata
  found = 0
  for stat in plane.stats:
    meta = stat_meta.get(stat.metadata_id)
    if meta is None or meta.name != _START_TIME_STAT:
      continue
    kind = stat.WhichOneof("value")
    if kind == "int64_value":
      value = int(stat.int64_value)
    elif kind == "uint64_value":
      value = int(stat.uint64_value)
      if value > _MAX_SIGNED_64:
        value -= _UINT64_SPAN
    else:
      continue
    if value > 0:
      found = value
  return found


def _timestamp_within_origin(timestamp_ns: int, origin_ns: int) -> bool:
  """Returns whether `timestamp_ns` fits in range relative to `origin_ns`."""
  if origin_ns == 0:
    return -_MAX_RELATIVE_LINE_NS <= timestamp_ns <= _MAX_RELATIVE_LINE_NS
  delta_ps = (timestamp_ns - origin_ns) * hlo_op_loader.PS_PER_NS
  return _MIN_SIGNED_64 <= delta_ps <= _MAX_SIGNED_64


def _count_matching_lines(
    lines: Sequence[_LineStamp], origin_ns: int
) -> tuple[int, int]:
  """Returns (device, total) counts of lines fitting `origin_ns`."""
  device_hits = 0
  total_hits = 0
  for stamp in lines:
    if _timestamp_within_origin(stamp.timestamp_ns, origin_ns):
      total_hits += 1
      if stamp.on_device:
        device_hits += 1
  return device_hits, total_hits


def _pick_majority_origin_ns(
    lines: Sequence[_LineStamp], start_ns: int, min_ns: int
) -> int:
  """Picks the candidate origin fitting the most device lines, then all."""
  candidates: list[int] = []
  if start_ns > 0:
    candidates.append(start_ns)
  candidates.extend((0, min_ns))
  large = [
      stamp.timestamp_ns
      for stamp in lines
      if stamp.timestamp_ns > _MAX_RELATIVE_LINE_NS
  ]
  if large:
    candidates.append(min(large))
  best_origin = candidates[0]
  best_score = _count_matching_lines(lines, best_origin)
  for candidate in candidates[1:]:
    score = _count_matching_lines(lines, candidate)
    if score > best_score:
      best_origin = candidate
      best_score = score
  return best_origin


def _select_line_origin_ns(lines: Sequence[_LineStamp], start_ns: int) -> int:
  """Chooses the per-trace line time base in ns for `lines`."""
  if not lines:
    return 0
  min_ns = min(stamp.timestamp_ns for stamp in lines)
  max_ns = max(stamp.timestamp_ns for stamp in lines)
  if -_MAX_RELATIVE_LINE_NS <= min_ns and max_ns <= _MAX_RELATIVE_LINE_NS:
    return 0
  if (
      start_ns > 0
      and _timestamp_within_origin(min_ns, start_ns)
      and _timestamp_within_origin(max_ns, start_ns)
  ):
    return start_ns
  if _timestamp_within_origin(max_ns, min_ns):
    return min_ns
  return _pick_majority_origin_ns(lines, start_ns, min_ns)


def _trace_clock_origin(xspace: Any) -> _TraceClock:
  """Computes the line base and wall-clock origin for one parsed XSpace."""
  start_ns = 0
  lines: list[_LineStamp] = []
  for plane in xspace.planes:
    plane_name = plane.name
    if start_ns == 0 and plane_name == _ENV_PLANE_NAME:
      start_ns = _read_plane_start_ns(plane)
    on_device = plane_name.startswith(_DEVICE_PLANE_PREFIX)
    for line in plane.lines:
      if line.events:
        lines.append(_LineStamp(int(line.timestamp_ns), on_device))
  base_ns = _select_line_origin_ns(lines, start_ns)
  raw_wall_ns = base_ns if base_ns != 0 else start_ns
  wall_ns = raw_wall_ns if raw_wall_ns > 0 else 0
  return _TraceClock(
      base_ps=base_ns * hlo_op_loader.PS_PER_NS,
      wall_ns=wall_ns,
  )


def _record_min_start(
    starts: MutableMapping[_AnchorKey, int], key: _AnchorKey, start_ps: int
) -> None:
  """Stores `start_ps` when it is earlier than the recorded value for `key`."""
  previous = starts.get(key)
  if previous is None or start_ps < previous:
    starts[key] = start_ps


def _resolve_secondary_start_ps(
    key: _AnchorKey,
    *,
    origin_ps: int,
    walled_starts: Mapping[_AnchorKey, int],
    unwalled_starts: Mapping[_AnchorKey, int],
) -> int:
  """Returns the earliest non-primary start in ps on the session wall basis."""
  walled = walled_starts.get(key)
  unwalled = unwalled_starts.get(key)
  shifted = None if walled is None else walled - origin_ps
  if shifted is None:
    return 0 if unwalled is None else unwalled
  if unwalled is None:
    return shifted
  return min(shifted, unwalled)


@dataclasses.dataclass(slots=True)
class _FoldState:
  """Per-session extraction state shared across streamed traces."""

  protos: Mapping[str, message.Message]
  index: hlo_op_loader.HloIndex
  # Plain scalar keys and values only, so no XSpace or submessage stays alive.
  cache: dict[_EventCacheKey, _ResolvedEvent] = dataclasses.field(
      default_factory=dict
  )
  accumulator: trace_diff_coverage.SideAccumulator = dataclasses.field(
      default_factory=trace_diff_coverage.SideAccumulator
  )
  walled_any_ps: dict[_AnchorKey, int] = dataclasses.field(default_factory=dict)
  unwalled_any_ps: dict[_AnchorKey, int] = dataclasses.field(
      default_factory=dict
  )
  min_wall_ns: int = 0
  primary_wall_ns: int = 0
  gpu_table: hlo_op_loader.GpuInstructionTable | None = None
  seen_plane: bool = False


def _apply_wall_origin(
    side: trace_diff_coverage.ExtractedSide, state: _FoldState
) -> trace_diff_coverage.ExtractedSide:
  """Shifts anchor order keys to the session's earliest positive wall origin."""
  if state.min_wall_ns <= 0 or not side.anchors:
    return side
  origin_ps = state.min_wall_ns * hlo_op_loader.PS_PER_NS
  updated: list[trace_diff_coverage.AnchorRecord] = []
  for anchor in side.anchors:
    rank, first_ps, program, op_key, pid_key = anchor.order_key
    if rank == 0:
      new_first = (
          first_ps - origin_ps if state.primary_wall_ns > 0 else first_ps
      )
    else:
      key = (anchor.program_id, anchor.name, anchor.op_class)
      new_first = _resolve_secondary_start_ps(
          key,
          origin_ps=origin_ps,
          walled_starts=state.walled_any_ps,
          unwalled_starts=state.unwalled_any_ps,
      )
    updated.append(
        dataclasses.replace(
            anchor, order_key=(rank, new_first, program, op_key, pid_key)
        )
    )
  updated.sort(key=lambda anchor: anchor.order_key)
  return trace_diff_coverage.ExtractedSide(
      anchors=tuple(updated), scopes=side.scopes
  )


def _add_resolved_event(
    resolved: _ResolvedEvent,
    *,
    program: str,
    program_id: str | None,
    start_ps: int,
    duration_ps: int,
    self_ps: int,
    is_primary: bool,
    secondary_starts: MutableMapping[_AnchorKey, int],
    accumulator: trace_diff_coverage.SideAccumulator,
) -> None:
  """Records one classified event and tracks secondary anchor start times."""
  if not is_primary and resolved.is_anchor:
    _record_min_start(
        secondary_starts,
        (program_id, resolved.op_key, resolved.category),
        start_ps,
    )
  accumulator.add(
      trace_diff_coverage.CoverageEvent(
          program_id=program_id,
          program=program,
          op_key=resolved.op_key,
          category=resolved.category,
          op_name=resolved.op_name,
          shape_sig=resolved.shape_sig,
          collective_kind=resolved.collective_kind,
          start_ps=start_ps,
          duration_ps=duration_ps,
          self_time_ps=self_ps,
          is_primary=is_primary,
      )
  )


def _fold_device_plane(
    plane: message.Message,
    *,
    is_primary: bool,
    clock: _TraceClock,
    state: _FoldState,
) -> None:
  """Records events with positive duration and self time from one plane."""
  events = hlo_op_loader.load_positive_op_events(
      plane, op_category.CATEGORY_STATS, gpu_table=state.gpu_table
  )
  self_times = hlo_op_loader.compute_self_times(events)
  has_ops_line = hlo_op_loader.first_line(plane, _XLA_OPS_LINE) is not None
  gpu_ops = None if has_ops_line else events
  finder = hlo_op_loader.ModuleFinder(
      hlo_op_loader.load_module_events(plane, gpu_ops=gpu_ops)
  )
  shift_ps = clock.wall_ns * hlo_op_loader.PS_PER_NS - clock.base_ps
  secondary_starts = (
      state.walled_any_ps if clock.wall_ns > 0 else state.unwalled_any_ps
  )
  for event, self_ps in zip(events, self_times, strict=True):
    if event.duration_ps <= 0 or self_ps <= 0:
      continue
    program, pid_text = hlo_op_loader.resolve_event_program(event, finder)
    resolved = _lookup_resolved_event(
        event,
        program=program,
        program_id=pid_text,
        index=state.index,
        cache=state.cache,
    )
    _add_resolved_event(
        resolved,
        program=program,
        program_id=pid_text,
        start_ps=int(event.start_ps) + shift_ps,
        duration_ps=event.duration_ps,
        self_ps=self_ps,
        is_primary=is_primary,
        secondary_starts=secondary_starts,
        accumulator=state.accumulator,
    )


def _fold_trace(xspace: Any, state: _FoldState) -> None:
  """Folds one trace so plane submessage references drop on return."""
  clock = _trace_clock_origin(xspace)
  if clock.wall_ns > 0 and (
      state.min_wall_ns == 0 or clock.wall_ns < state.min_wall_ns
  ):
    state.min_wall_ns = clock.wall_ns
  for plane in xspace.planes:
    if not hlo_op_loader.is_device_plane(plane):
      continue
    if state.gpu_table is None and hlo_op_loader.is_gpu_plane(plane):
      state.gpu_table = hlo_op_loader.build_gpu_instruction_table(state.protos)
    is_primary = not state.seen_plane
    if is_primary:
      state.primary_wall_ns = clock.wall_ns
    _fold_device_plane(plane, is_primary=is_primary, clock=clock, state=state)
    state.seen_plane = True


def extract_side_from_traces(
    traces: Iterable[tuple[str, Any]],
    hlo_protos: Mapping[str, message.Message] | None = None,
) -> trace_diff_coverage.ExtractedSide:
  """Builds sorted anchor items and grouped scope sums from parsed traces.

  The first numbered TPU TensorCore or GPU plane in `traces` order (sorted file
  name when loaded from disk), then XSpace plane order, is the primary plane for
  anchor ordering, even when it has no XLA Ops events. Non-device planes and
  SparseCore planes are skipped. Anchor ordering starts use the session wall
  basis: each trace's wall origin is its nonzero line time base, else its Task
  Environment `profile_start_time`, shifted relative to the earliest positive
  origin in the session. Traces without a positive wall origin keep their
  relative starts.

  Args:
    traces: Ordered iterable of (distinct file name, parsed XSpace message)
      pairs. Each trace is folded and released before reading the next pair.
    hlo_protos: Parsed HloProto messages keyed by module identifier, or None
      when the session has no HLO protos.

  Returns:
    An ExtractedSide holding the sorted anchor list and grouped scope map.
  """
  protos: Mapping[str, message.Message] = (
      hlo_protos if hlo_protos is not None else {}
  )
  state = _FoldState(protos=protos, index=hlo_op_loader.HloIndex(protos))
  for _, xspace in traces:
    _fold_trace(xspace, state)
    del xspace
  return _apply_wall_origin(state.accumulator.build(), state)


@contextlib.contextmanager
def _wrap_fetch_errors(session_id: str) -> Iterator[None]:
  """Wraps remote RPC fetch errors for `session_id` in RuntimeError."""
  try:
    yield
  except (OSError, ValueError):
    raise
  except hlo_op_loader.REMOTE_FETCH_ERRORS as e:
    raise RuntimeError(f"Could not read session {session_id!r}: {e!r}") from e
  # Match RPC exceptions across remote transports without importing them.
  except Exception as e:  # pylint: disable=broad-exception-caught
    if not decorators.is_rpc_exception(e):
      raise
    raise RuntimeError(f"Could not read session {session_id!r}: {e!r}") from e


def _guard_trace_stream(
    session_id: str,
    traces: Iterable[tuple[str, Any]],
) -> Iterator[tuple[str, Any]]:
  """Yields traces while wrapping only fetch errors from each stream step."""
  with _wrap_fetch_errors(session_id):
    iterator = iter(traces)
  while True:
    with _wrap_fetch_errors(session_id):
      try:
        name, xspace = next(iterator)
      except StopIteration:
        return
    yield name, xspace
    del xspace


def _load_side(
    session_id: str, *, bypass_cache: bool = False
) -> trace_diff_coverage.ExtractedSide:
  """Streams one session and extracts its side one XSpace at a time."""
  with _wrap_fetch_errors(session_id):
    hlo_protos, traces = hlo_op_loader.open_session_stream(
        session_id, bypass_cache=bypass_cache
    )
  return extract_side_from_traces(
      _guard_trace_stream(session_id, traces), hlo_protos
  )


def diff_sessions_ordered(
    *,
    baseline_session_id: str,
    optimized_session_id: str,
    bypass_cache: bool = False,
) -> str:
  """Computes ordered anchor alignment and tier coverage for two sessions.

  Streams each session one trace at a time and drops each parsed XSpace before
  reading the next. When a multi-trace session has no active standalone or
  remote HLO protos, a first pass reads embedded HLO protos before folding.
  Frees baseline HLO state before reading the optimized session. When both
  session identifiers match, it streams and extracts the session once. The
  default 268,435,456-cell alignment limit caps memory (256 MiB) per anchor
  class, not wall time. In pure Python, a grid near that limit may take several
  minutes.

  Args:
    baseline_session_id: Baseline XProf session ID or local trace path.
    optimized_session_id: Optimized XProf session ID or local trace path.
    bypass_cache: Whether to bypass caches on remote XSpace and HLO fetches.

  Returns:
    A JSON string containing the ordered diff coverage payload.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed or a local
      trace path does not exist.
    OSError: If a local trace file cannot be read.
    ValueError: If a trace file is not a valid XSpace, a session path is
      invalid, or an anchor class exceeds the alignment cell limit.
    RuntimeError: If a remote RPC fetch fails for either session.
  """
  xplane_proto.xspace_class()  # An install error, not a session error.
  base_id = str(baseline_session_id)
  opt_id = str(optimized_session_id)
  baseline_side = _load_side(base_id, bypass_cache=bypass_cache)
  candidate_side = (
      baseline_side
      if opt_id == base_id
      else _load_side(opt_id, bypass_cache=bypass_cache)
  )
  result = trace_diff_coverage.compute_diff_coverage(
      baseline_side,
      candidate_side,
      trace_a=trace_diff_coverage.trace_label(base_id),
      trace_b=trace_diff_coverage.trace_label(opt_id),
  )
  return json.dumps(result, indent=2)
