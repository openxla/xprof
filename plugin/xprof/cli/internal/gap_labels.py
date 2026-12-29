"""Labels the idle gaps between device program runs by host activity.

Each idle gap between two compiled program runs on a device core is split by
what the host thread that launched the next run did during the gap: the launch
call, queued wait, runtime events, other host ops, untraced time, or
unattributed time when no launch call is in the trace. Idle time inside one
program run (or, on a GPU, between kernels of one launch) is device internal
and is not blamed on the host.

All times are integer picoseconds until the result converts them to ms.
"""

import bisect
import collections
from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import functools
import os
import re
from typing import Any

from xprof.cli.internal import gap_labels_xspace

_PS_PER_MS = 1e9
_PS_PER_US = 1e6

# The number of (label, drain_type, covering_op) groups in the result.
_TOP_GROUP_COUNT = 5

# Gaps shorter than the noise floor are counted, not labelled.
GAP_NOISE_PS = 5_000_000  # 5 us.
# Time from the end of a launch call until the device can start. It counts as
# launch_call, not queued_wait.
LAUNCH_LATENCY_PS = 15_000_000  # 15 us.
# A sync call drains the device when it spans the point 5 us after the gap
# start.
DRAIN_OVERLAP_PS = 5_000_000  # 5 us.
# When the launching thread is untraced for more than this share of a gap,
# another thread that covers this share of the gap is reported.
OTHER_THREAD_FRACTION = 0.5

GAP_LABELS = (
    "host_op",
    "runtime",
    "untraced",
    "launch_call",
    "queued_wait",
    "unattributed",
)

# Host events of the PjRt, TPU or CUDA runtime (not framework or user code).
_RUNTIME_RE = re.compile(
    r"PjRt|PJRT|pjrt|tpu::|Tpu|Execute|Wait for|AllocateRawBuffer"
    r"|TransferFromDevice|TransferToDevice|ToLiteral|Transpose::"
    r"|LocalDeviceState|ThenExecuteCallback|^cu[A-Z]|^cuda|Memcpy|Memset"
    r"|command_buffer|Thunk|[Rr]endezvous"
)


@functools.lru_cache(maxsize=4096)
def _is_runtime_name(name: str) -> bool:
  """Whether `name` is a runtime host event (_RUNTIME_RE), cached by name."""
  return _RUNTIME_RE.search(name) is not None


# Host calls that block until device work finishes (they drain the device).
_SYNC_RE = re.compile(
    r"block_until_ready|TransferFromDevice|ToLiteral|MemcpyD2H"
    r"|StreamSynchronize|CtxSynchronize|DeviceSynchronize|device_get"
)
# The HLO opcode of an XLA op event name ('%x = f32[] fusion(...)').
_OPCODE_RE = re.compile(r"=.*?\s([a-z][a-z0-9\-]*)\((?!\d)")
_CONTROL_FLOW_OPCODES = frozenset({"while", "conditional", "call"})

_TPU_ENQUEUE = "DoEnqueueProgram"

# The missing_events entries. _null_reason reads _MISSING_HOST_PLANE.
_MISSING_HOST_PLANE = f"{gap_labels_xspace.HOST_CPU_PLANE} plane"
_MISSING_CORRELATION = "host correlation_id"
_MISSING_ENQUEUE = f"{_TPU_ENQUEUE} with run_id and device_ordinal"


@dataclasses.dataclass(frozen=True)
class _HostSpan:
  """One host event on one host thread.

  Attributes:
    start_ps: Start in ps.
    end_ps: End in ps.
    name: Event name.
    thread: Index of the host thread (line) in the /host:CPU plane.
  """

  start_ps: int
  end_ps: int
  name: str
  thread: int


class _ThreadTimeline:
  """The innermost event at each instant of one host thread.

  Host events of one thread nest (a call contains its callees). The timeline
  flattens them into disjoint segments, each owned by the innermost event that
  covers it. An event that overlaps the end of its parent is cut there.
  """

  def __init__(self, spans: Sequence[tuple[int, int, str]]):
    """Initializes the timeline.

    Args:
      spans: (start_ps, end_ps, name) of the events of the thread, any order.
    """
    segments: list[tuple[int, int, str]] = []
    stack: list[tuple[int, int, str]] = []
    cursor = 0
    ordered = sorted(
        (x for x in spans if x[1] > x[0]), key=lambda x: (x[0], -x[1])
    )
    for start, end, name in ordered:
      while stack and stack[-1][1] <= start:
        _, top_end, top_name = stack.pop()
        if cursor < top_end:
          segments.append((cursor, top_end, top_name))
        cursor = max(cursor, top_end)
      if stack:
        if cursor < start:
          segments.append((cursor, start, stack[-1][2]))
        end = min(end, stack[-1][1])
      stack.append((start, end, name))
      cursor = start
    while stack:
      _, top_end, top_name = stack.pop()
      if cursor < top_end:
        segments.append((cursor, top_end, top_name))
      cursor = max(cursor, top_end)
    self._segs = segments
    self._starts = [s for s, _, _ in segments]

  def _overlaps(self, start: int, end: int) -> Iterator[tuple[str, int]]:
    """(name, ps) of each segment that overlaps [start, end)."""
    i = max(0, bisect.bisect_right(self._starts, start) - 1)
    while i < len(self._segs) and self._segs[i][0] < end:
      seg_start, seg_end, name = self._segs[i]
      overlap = min(seg_end, end) - max(seg_start, start)
      if overlap > 0:
        yield name, overlap
      i += 1

  def coverage(self, start: int, end: int) -> Mapping[str, int]:
    """Returns the ps of [start, end) owned by each innermost event name."""
    out: collections.Counter[str] = collections.Counter()
    for name, overlap in self._overlaps(start, end):
      out[name] += overlap
    return out

  def total_coverage(self, start: int, end: int) -> int:
    """Returns the ps of [start, end) that any event of the thread covers."""
    return sum(overlap for _, overlap in self._overlaps(start, end))


@dataclasses.dataclass
class _HostIndex:
  """Host events of one trace file that the gap labels use.

  Attributes:
    threads: Timeline of each /host:CPU line, by line index.
    thread_names: Name of each /host:CPU line, by line index.
    enqueues: TPU enqueue calls by (device_ordinal, run_id).
    launches: First GPU launch call by (device_id, correlation_id).
    syncs: Host calls that wait for the device, sorted by start.
    sync_starts: Start of each call in `syncs`.
    max_sync_ps: Longest sync call. A call that starts earlier than the gap
      start minus this value cannot cover the gap.
  """

  threads: list[_ThreadTimeline]
  thread_names: list[str]
  enqueues: dict[tuple[int, int], list[_HostSpan]]
  launches: dict[tuple[int, int], _HostSpan]
  syncs: list[_HostSpan]
  sync_starts: list[int]
  max_sync_ps: int


_Gap = tuple[int, int]
_InterGap = tuple[_Gap, _HostSpan | None]


class _WindowClipper:
  """Clips intervals to a list of iteration windows."""

  def __init__(self, windows: Sequence[_Gap]):
    """Initializes the clipper.

    Args:
      windows: (start_ps, end_ps) of each window.
    """
    self._windows = sorted(
        (w for w in windows if w[1] > w[0]), key=lambda w: w[0]
    )
    self._starts = [w[0] for w in self._windows]
    self._max_len = max((e - s for s, e in self._windows), default=0)

  def clip(self, gap: _Gap) -> list[_Gap]:
    """Returns the parts of `gap` inside each window, in window order."""
    lo = bisect.bisect_right(self._starts, gap[0] - self._max_len - 1)
    hi = bisect.bisect_left(self._starts, gap[1])
    out = []
    for window_start, window_end in self._windows[lo:hi]:
      start, end = max(gap[0], window_start), min(gap[1], window_end)
      if end > start:
        out.append((start, end))
    return out


class _EventStats:
  """The integer host stats of the events of one plane.

  The stats of an event are its metadata stats, with its own stats on top.
  The metadata stats are read once per metadata id.
  """

  def __init__(self, plane: Any):
    self._plane = plane
    self._stat_ids = gap_labels_xspace.int_stat_ids(plane)
    self._by_metadata: dict[int, dict[str, int]] = {}

  def of(self, event: Any) -> Mapping[str, int]:
    """The integer host stats of `event` (an XEvent of the plane)."""
    stats = self._by_metadata.get(event.metadata_id)
    if stats is None:
      meta = self._plane.event_metadata.get(event.metadata_id)
      stats = gap_labels_xspace.int_stats(
          meta.stats if meta is not None else (), self._stat_ids
      )
      self._by_metadata[event.metadata_id] = stats
    if event.stats:
      own = gap_labels_xspace.int_stats(event.stats, self._stat_ids)
      if own:
        return {**stats, **own}
    return stats


def _host_index(host_cpu: Any) -> _HostIndex:
  """Threads, TPU enqueues, GPU launches and sync calls of a /host:CPU."""
  threads, names = [], []
  enqueues: dict[tuple[int, int], list[_HostSpan]] = collections.defaultdict(
      list
  )
  launches: dict[tuple[int, int], _HostSpan] = {}
  syncs = []
  event_stats = _EventStats(host_cpu)
  # (name, is a sync call) by event metadata id.
  kinds: dict[int, tuple[str, bool]] = {}
  for idx, line in enumerate(host_cpu.lines):
    spans = []
    base = line.timestamp_ns * gap_labels_xspace.PS_PER_NS
    for event in line.events:
      kind = kinds.get(event.metadata_id)
      if kind is None:
        meta = host_cpu.event_metadata.get(event.metadata_id)
        meta_name = meta.name if meta is not None else ""
        kind = (meta_name, bool(_SYNC_RE.search(meta_name)))
        kinds[event.metadata_id] = kind
      name, is_sync = kind
      stats = event_stats.of(event)
      start = base + event.offset_ps
      end = start + gap_labels_xspace.event_duration_ps(event)
      span = _HostSpan(start, end, name, idx)
      spans.append((start, end, name))
      if name == _TPU_ENQUEUE:
        run, ordinal = stats.get("run_id"), stats.get("device_ordinal")
        if run is not None and ordinal is not None:
          enqueues[(ordinal, run)].append(span)
      corr, device = stats.get("correlation_id"), stats.get("device_id")
      if corr is not None and device is not None:
        launches.setdefault((device, corr), span)
      if is_sync:
        syncs.append(span)
    threads.append(_ThreadTimeline(spans))
    names.append(line.name)
  syncs.sort(key=lambda s: s.start_ps)
  return _HostIndex(
      threads=threads,
      thread_names=names,
      enqueues=enqueues,
      launches=launches,
      syncs=syncs,
      sync_starts=[s.start_ps for s in syncs],
      max_sync_ps=max((s.end_ps - s.start_ps for s in syncs), default=0),
  )


def _subtract_one(pieces: Sequence[_Gap], cut: _Gap) -> list[_Gap]:
  """Disjoint `pieces` minus one interval."""
  out = []
  for start, end in pieces:
    if cut[1] <= start or cut[0] >= end:
      out.append((start, end))
      continue
    if start < cut[0]:
      out.append((start, cut[0]))
    if cut[1] < end:
      out.append((cut[1], end))
  return out


def _attribute_gap(
    gap: _Gap,
    launch: _HostSpan | None,
    thread: _ThreadTimeline | None,
) -> tuple[dict[str, int], str | None]:
  """Splits one device idle gap into the GAP_LABELS parts, in ps.

  Args:
    gap: (start_ps, end_ps) of the idle gap.
    launch: The host call that launched the work after the gap, or None when it
      is not in the trace.
    thread: Timeline of the launching thread, or None when it is not known.

  Returns:
    (parts, covering op). queued_wait is the time after the launch call ended
    plus LAUNCH_LATENCY_PS. launch_call is the launch call (and its latency)
    inside the gap. The rest of the gap is runtime, host_op or untraced by the
    innermost event of the launching thread. Without a launch call the whole
    gap is unattributed. The covering op is the host event that owns the most
    of the gap, or None when no event covers it.
  """
  gap_start, gap_end = gap
  parts = dict.fromkeys(GAP_LABELS, 0)
  if launch is None or thread is None:
    parts["unattributed"] = gap_end - gap_start
    return parts, None
  host_end = min(gap_end, launch.end_ps + LAUNCH_LATENCY_PS)
  parts["queued_wait"] = max(0, gap_end - max(gap_start, host_end))
  if host_end <= gap_start:
    return parts, None
  call = (
      max(gap_start, launch.start_ps),
      min(host_end, launch.end_ps + LAUNCH_LATENCY_PS),
  )
  parts["launch_call"] = max(0, call[1] - call[0])
  covered: collections.Counter[str] = collections.Counter()
  if parts["launch_call"] > 0:
    covered[launch.name] += parts["launch_call"]
  for start, end in _subtract_one([(gap_start, host_end)], call):
    for name, ps in thread.coverage(start, end).items():
      parts["runtime" if _is_runtime_name(name) else "host_op"] += ps
      covered[name] += ps
      parts["untraced"] -= ps
    parts["untraced"] += end - start
  top = max(covered.items(), key=lambda kv: (kv[1], kv[0]), default=None)
  return parts, top[0] if top is not None else None


def _gap_label(parts: Mapping[str, int]) -> str:
  """The largest part of a gap; ties go to the earlier GAP_LABELS entry."""
  return max(GAP_LABELS, key=lambda k: (parts[k], -GAP_LABELS.index(k)))


def _drain(gap: _Gap, host: _HostIndex) -> tuple[str, int, str | None]:
  """Returns (drain_type, sync_gain_ps, sync call) of one gap.

  Args:
    gap: (start_ps, end_ps) of the idle gap.
    host: The host index of the file.

  Returns:
    'sync_drain' when a sync call spans the point gap_start +
    DRAIN_OVERLAP_PS (it starts at or before that point and ends at or after
    it; the gain is min(sync duration, gap) of the longest such call), else
    'starved' with gain 0 and no call.
  """
  gap_start, gap_end = gap
  probe = gap_start + DRAIN_OVERLAP_PS
  lo = bisect.bisect_left(host.sync_starts, gap_start - host.max_sync_ps)
  hi = bisect.bisect_right(host.sync_starts, probe)
  best = None
  for span in host.syncs[lo:hi]:
    if span.end_ps >= probe and (
        best is None
        or span.end_ps - span.start_ps > best.end_ps - best.start_ps
    ):
      best = span
  if best is None:
    return "starved", 0, None
  gain = min(best.end_ps - best.start_ps, gap_end - gap_start)
  return "sync_drain", gain, best.name


def _stat_int(stats: Mapping[str, Any], key: str) -> int | None:
  value = stats.get(key)
  return int(value) if isinstance(value, (int, float)) else None


def _merge(intervals: Sequence[_Gap]) -> list[_Gap]:
  """Merges overlapping or touching [start, end) intervals."""
  if not intervals:
    return []
  ordered = sorted(intervals)
  out = [ordered[0]]
  for start, end in ordered[1:]:
    if start <= out[-1][1]:
      out[-1] = (out[-1][0], max(out[-1][1], end))
    else:
      out.append((start, end))
  return out


def _complement(start: int, end: int, busy: Sequence[_Gap]) -> list[_Gap]:
  """Intervals inside [start, end] outside the merged `busy` intervals."""
  gaps = []
  cursor = start
  for busy_start, busy_end in busy:
    clip_start = max(start, busy_start)
    clip_end = min(end, busy_end)
    if clip_start > cursor:
      gaps.append((cursor, clip_start))
    if clip_end > cursor:
      cursor = clip_end
  if cursor < end:
    gaps.append((cursor, end))
  return gaps


def _leaf_ops(plane: Any) -> list[_Gap]:
  """Merged busy intervals of the leaf (non-container) XLA ops of a plane.

  A container encloses another op of the line with duration > 0, or is a
  while, conditional or call op.

  Args:
    plane: A TPU TensorCore plane.

  Returns:
    The merged [start, end) intervals of the other ops with duration > 0.
  """
  line = gap_labels_xspace.first_line(plane, "XLA Ops")
  ops = (
      gap_labels_xspace.line_events(plane, line, with_stats=False)
      if line is not None
      else []
  )
  order = sorted(
      range(len(ops)),
      key=lambda i: (ops[i].start_ps, ops[i].start_ps - ops[i].end_ps),
  )
  has_child = [False] * len(ops)
  # Ops that can still hold a later op: open, without a known child yet.
  open_ops: list[int] = []
  for i in order:
    op = ops[i]
    if op.end_ps <= op.start_ps:
      continue  # A zero-length op holds nothing and is not a leaf.
    kept = []
    for j in open_ops:
      parent = ops[j]
      if parent.end_ps <= op.start_ps:
        continue  # Ended: later ops start at or after this op.
      if op.end_ps <= parent.end_ps:
        has_child[j] = True  # Holds this op; nothing more to learn.
        continue
      kept.append(j)
    kept.append(i)
    open_ops = kept
  leaves = []
  for i, op in enumerate(ops):
    if has_child[i] or op.end_ps <= op.start_ps:
      continue
    match = _OPCODE_RE.search(op.name or "")
    if match and match.group(1) in _CONTROL_FLOW_OPCODES:
      continue
    leaves.append((op.start_ps, op.end_ps))
  return _merge(leaves)


def _tpu_gaps(
    plane: Any, clipper: _WindowClipper, host: _HostIndex
) -> tuple[list[_InterGap], list[int], list[str]]:
  """Inter-program gaps (with their launch call) and intra-program gaps.

  Args:
    plane: A TPU TensorCore plane.
    clipper: Its iteration windows.
    host: The host index of its file.

  Returns:
    ([(gap, launch call or None)], [intra-program gap lengths in ps],
    [missing host or device events]).
  """
  missing = []
  runs = sorted(
      gap_labels_xspace.module_runs(plane, with_stats=True),
      key=lambda e: e.start_ps,
  )
  if runs and all(_stat_int(r.stats, "run_id") is None for r in runs):
    missing.append("XLA Modules run_id stat")
  if not host.enqueues:
    missing.append(_MISSING_ENQUEUE)
  ordinal = gap_labels_xspace.plane_ordinal(plane)
  inter: list[_InterGap] = []
  end = None
  for run in runs:
    if end is not None and run.start_ps > end:
      run_id = _stat_int(run.stats, "run_id")
      candidates = (
          host.enqueues.get((ordinal, run_id), []) if run_id is not None else []
      )
      before = [c for c in candidates if c.end_ps <= run.start_ps]
      if before:
        launch = max(before, key=lambda c: c.end_ps)
      else:
        launch = (
            min(candidates, key=lambda c: c.start_ps) if candidates else None
        )
      for piece in clipper.clip((end, run.start_ps)):
        inter.append((piece, launch))
    end = run.end_ps if end is None else max(end, run.end_ps)
  leaves = _leaf_ops(plane)
  leaf_starts = [s for s, _ in leaves]
  intra = []
  for run in runs:
    lo = max(0, bisect.bisect_right(leaf_starts, run.start_ps) - 1)
    hi = bisect.bisect_left(leaf_starts, run.end_ps)
    busy = [iv for iv in leaves[lo:hi] if iv[1] > run.start_ps]
    for gap in _complement(run.start_ps, run.end_ps, busy):
      intra.extend(e - s for s, e in clipper.clip(gap))
  return inter, intra, missing


def _gpu_gaps(
    plane: Any, clipper: _WindowClipper, host: _HostIndex
) -> tuple[list[_InterGap], list[int], list[str]]:
  """Kernel-to-kernel gaps (with their launch call) on one GPU.

  A gap between two kernels of the same launch (equal correlation id, for
  example one CUDA graph) is device internal.

  Args:
    plane: A GPU plane.
    clipper: Its iteration windows.
    host: The host index of its file.

  Returns:
    ([(gap, launch call or None)], [device internal gap lengths in ps],
    [missing host events]).
  """
  missing = [] if host.launches else [_MISSING_CORRELATION]
  kernels = []
  event_stats = _EventStats(plane)
  for line in plane.lines:
    if not line.name.startswith("Stream #"):
      continue
    base = line.timestamp_ns * gap_labels_xspace.PS_PER_NS
    for event in line.events:
      duration_ps = gap_labels_xspace.event_duration_ps(event)
      if duration_ps <= 0:
        continue
      stats = event_stats.of(event)
      start = base + event.offset_ps
      kernels.append((start, start + duration_ps, stats.get("correlation_id")))
  kernels.sort(key=lambda k: (k[0], k[1], k[2] is not None, k[2] or 0))
  device = gap_labels_xspace.plane_ordinal(plane)
  inter: list[_InterGap] = []
  intra: list[int] = []
  end, end_corr = None, None
  for start, kernel_end, corr in kernels:
    if end is not None and start > end:
      pieces = clipper.clip((end, start))
      if corr is not None and corr == end_corr:
        intra.extend(
            piece_end - piece_start for piece_start, piece_end in pieces
        )
      else:
        launch = host.launches.get((device, corr)) if corr is not None else None
        inter.extend((p, launch) for p in pieces)
    if end is None or kernel_end >= end:
      end, end_corr = kernel_end, corr
  return inter, intra, missing


@dataclasses.dataclass
class _Totals:
  """Gap totals of one core or of the session.

  The ms fields add each gap's ms (ps / _PS_PER_MS) in gap order, and the
  session adds the cores in order, as the reference does, so the float sums
  are the same. The fields are in output order.

  Attributes:
    below_noise_count: Gaps shorter than GAP_NOISE_PS.
    count_by_label: Labelled gaps by label.
    device_internal_count: Gaps inside one run of at least GAP_NOISE_PS.
    device_internal_ms: Their total ms.
    idle_ms_by_label: ms of the labelled gaps by part.
    inter_program_gap_ms: ms of the labelled gaps.
    starved_ms: ms of the labelled gaps that are not sync drains.
    sync_drain_ms: ms of the labelled sync-drain gaps.
    sync_gain_ms: ms that the sync calls of the sync drains cover.
  """

  below_noise_count: int = 0
  count_by_label: dict[str, int] = dataclasses.field(
      default_factory=lambda: dict.fromkeys(GAP_LABELS, 0)
  )
  device_internal_count: int = 0
  device_internal_ms: float = 0.0
  idle_ms_by_label: dict[str, float] = dataclasses.field(
      default_factory=lambda: dict.fromkeys(GAP_LABELS, 0.0)
  )
  inter_program_gap_ms: float = 0.0
  starved_ms: float = 0.0
  sync_drain_ms: float = 0.0
  sync_gain_ms: float = 0.0

  def add(self, other: "_Totals") -> None:
    """Adds the totals of `other` to these totals."""
    self.below_noise_count += other.below_noise_count
    self.device_internal_count += other.device_internal_count
    self.device_internal_ms += other.device_internal_ms
    self.inter_program_gap_ms += other.inter_program_gap_ms
    self.starved_ms += other.starved_ms
    self.sync_drain_ms += other.sync_drain_ms
    self.sync_gain_ms += other.sync_gain_ms
    for label in GAP_LABELS:
      self.count_by_label[label] += other.count_by_label[label]
      self.idle_ms_by_label[label] += other.idle_ms_by_label[label]

  def as_dict(self) -> dict[str, Any]:
    """The totals as a JSON object, keys in field order."""
    return dataclasses.asdict(self)


def _other_thread(
    gap: _Gap, host: _HostIndex, launch: _HostSpan | None
) -> str | None:
  """The thread (not the launching one) that owns most of the gap.

  Args:
    gap: (start_ps, end_ps) of the gap.
    host: The host index.
    launch: The launch call, or None.

  Returns:
    The thread name, or None when no other thread covers at least
    OTHER_THREAD_FRACTION of the gap.
  """
  length = gap[1] - gap[0]
  best, best_ps = None, 0
  for idx, timeline in enumerate(host.threads):
    if launch is not None and idx == launch.thread:
      continue
    ps = timeline.total_coverage(*gap)
    if ps > best_ps:
      best, best_ps = idx, ps
  if best is None or best_ps < OTHER_THREAD_FRACTION * length:
    return None
  return host.thread_names[best]


def _record_gap(
    core: _Totals,
    groups: dict[tuple[str, str, str], dict[str, Any]],
    gap: _Gap,
    launch: _HostSpan | None,
    host: _HostIndex,
) -> None:
  """Splits and labels one inter-program gap and adds it to the totals."""
  length = gap[1] - gap[0]
  thread = host.threads[launch.thread] if launch is not None else None
  parts, cover = _attribute_gap(gap, launch, thread)
  label = _gap_label(parts)
  kind, gain, sync_call = _drain(gap, host)
  core.inter_program_gap_ms += length / _PS_PER_MS
  core.count_by_label[label] += 1
  for key, value in parts.items():
    core.idle_ms_by_label[key] += value / _PS_PER_MS
  if kind == "sync_drain":
    core.sync_drain_ms += length / _PS_PER_MS
  else:
    core.starved_ms += length / _PS_PER_MS
  core.sync_gain_ms += gain / _PS_PER_MS
  other = None
  if parts["untraced"] > OTHER_THREAD_FRACTION * length:
    other = _other_thread(gap, host, launch)
  group = groups.setdefault(
      (label, kind, cover or sync_call or ""),
      {"count": 0, "ms": 0.0, "sync_gain_ms": 0.0, "other_thread": None},
  )
  group["count"] += 1
  group["ms"] += length / _PS_PER_MS
  group["sync_gain_ms"] += gain / _PS_PER_MS
  group["other_thread"] = group["other_thread"] or other


def _label_core(
    inter: Sequence[_InterGap],
    intra: Sequence[int],
    host: _HostIndex,
    groups: dict[tuple[str, str, str], dict[str, Any]],
) -> _Totals:
  """Totals of one core from its inter-program and intra-run gaps."""
  core = _Totals()
  for length in intra:
    if length >= GAP_NOISE_PS:
      core.device_internal_count += 1
      core.device_internal_ms += length / _PS_PER_MS
    else:
      core.below_noise_count += 1
  for gap, launch in inter:
    if gap[1] - gap[0] < GAP_NOISE_PS:
      core.below_noise_count += 1
    else:
      _record_gap(core, groups, gap, launch, host)
  return core


def _core_names(
    traces: Sequence[tuple[str, Any]], hosts: Sequence[str]
) -> dict[tuple[int, int], str]:
  """Name of each device plane, by (trace index, plane index).

  When two device planes share a (host, plane name) pair, every TensorCore
  plane is renamed /device:TPU:<global_core_id>.

  Args:
    traces: (file name, XSpace) of each trace file.
    hosts: Host name of each trace file.

  Returns:
    The effective name of each device plane.
  """
  seen: set[tuple[str, str]] = set()
  collision = False
  planes = []
  for trace_index, ((_, xspace), host) in enumerate(zip(traces, hosts)):
    for plane_index, plane in enumerate(xspace.planes):
      if gap_labels_xspace.is_device_plane(plane):
        planes.append(((trace_index, plane_index), plane))
        collision = collision or (host, plane.name) in seen
        seen.add((host, plane.name))
  names = {}
  for key, plane in planes:
    global_core_id = (
        gap_labels_xspace.tensor_core_global_id(plane) if collision else None
    )
    names[key] = (
        f"{gap_labels_xspace.TPU_PLANE_PREFIX}{global_core_id}"
        if global_core_id is not None
        else plane.name
    )
  return names


def _trace_stem(file_name: str) -> str:
  """The base name of a trace file without its trace suffix."""
  name = file_name.rsplit("/", 1)[-1]
  for suffix in (".xplane.pb", ".xspace.pb"):
    if name.endswith(suffix):
      return name.removesuffix(suffix)
  return name


def _file_labels(file_names: Sequence[str]) -> list[str]:
  """The path of each trace file relative to the directory of all of them.

  As in trace_selection.trace_labels: the files of one directory keep their
  base names, and 'rank0/host.xplane.pb' and 'rank1/host.xplane.pb' keep
  their directories.

  Args:
    file_names: The name or path of each trace file.

  Returns:
    The label of each trace file.
  """
  dirs = [os.path.dirname(name) for name in file_names]
  root = os.path.commonpath(dirs) if dirs and all(dirs) else ""
  if not root:
    return list(file_names)
  return [os.path.relpath(name, root) for name in file_names]


def _core_keys(
    labels: Sequence[str],
    hosts: Sequence[str],
    core_names: Mapping[tuple[int, int], str],
) -> dict[tuple[int, int], str]:
  """The per_core key of each device plane, by (trace index, plane index).

  The key is '<host>/<core name>' in a multi-host session, else the core name.
  When two planes still get the same key (for example rank files of one host
  without core details), each of these keys starts with '<file stem>/'. When
  these keys still collide (for example host.xplane.pb and host.xspace.pb, or
  rank0/host.xplane.pb and rank1/host.xplane.pb), each starts with
  '<file label>/' instead, so per_core keeps every core. The keys of other
  sessions do not change.

  Args:
    labels: The label of each trace file (_file_labels).
    hosts: Host name of each trace file.
    core_names: The effective name of each device plane (_core_names).

  Returns:
    The per_core key of each device plane.
  """
  multi_host = len(set(hosts)) > 1
  keys = {
      (t, p): f"{hosts[t]}/{name}" if multi_host else name
      for (t, p), name in core_names.items()
  }
  counts = collections.Counter(keys.values())
  stem_keys = {
      (t, p): f"{_trace_stem(labels[t])}/{key}" if counts[key] > 1 else key
      for (t, p), key in keys.items()
  }
  stem_counts = collections.Counter(stem_keys.values())
  return {
      (t, p): f"{labels[t]}/{keys[(t, p)]}" if stem_counts[key] > 1 else key
      for (t, p), key in stem_keys.items()
  }


def _summarize(
    per_core: dict[str, Any],
    totals: dict[str, Any],
    groups: Mapping[tuple[str, str, str], Mapping[str, Any]],
    missing: dict[str, list[str]],
    null_reason: str | None,
) -> dict[str, Any]:
  """The result: top label, top 5 groups, thresholds and totals."""
  ranked = sorted(
      totals["idle_ms_by_label"].items(),
      key=lambda kv: (-kv[1], GAP_LABELS.index(kv[0])),
  )
  totals["top_label"] = ranked[0][0] if ranked and ranked[0][1] > 0 else None
  top_groups = [
      {"covering_op": k[2] or None, "drain_type": k[1], "label": k[0], **v}
      for k, v in sorted(groups.items(), key=lambda kv: (-kv[1]["ms"], kv[0]))
  ][:_TOP_GROUP_COUNT]
  return {
      "available": bool(per_core),
      "missing_events": missing,
      "null_reason": null_reason,
      "per_core": per_core,
      "thresholds_us": {
          "drain_overlap": DRAIN_OVERLAP_PS / _PS_PER_US,
          "launch_latency": LAUNCH_LATENCY_PS / _PS_PER_US,
          "noise": GAP_NOISE_PS / _PS_PER_US,
          "other_thread_fraction": OTHER_THREAD_FRACTION,
      },
      "top_groups": top_groups,
      "totals": totals,
  }


def compute_idle_gaps(traces: Sequence[tuple[str, Any]]) -> dict[str, Any]:
  """Labels the idle gaps of every device core of a session.

  Iterations are the full training steps of each core, else the periods
  between consecutive starts of its main program. Every gap is clipped to
  them. On a TPU, a gap between two 'XLA Modules' runs is split by the host
  thread of the DoEnqueueProgram call with the same run_id and device_ordinal.
  On a GPU, a gap between kernels of two launches is split by the host thread
  of the call with the next kernel's correlation_id and device_id. Idle time
  of at least GAP_NOISE_PS inside one run (one launch on a GPU) is device
  internal. Shorter gaps are only counted.

  Args:
    traces: (file name, XSpace) of each trace file of the session. Events longer
      than the capture window should already be dropped (drop_suspect_events).

  Returns:
    available, missing_events (per file label, _file_labels), null_reason,
    per_core, thresholds_us,
    top_groups (the 5 largest (label, drain_type, covering_op) groups by ms)
    and totals (gap ms and count by label, device internal ms and count,
    sync_drain_ms, starved_ms, sync_gain_ms and top_label).
  """
  hosts = [gap_labels_xspace.host_name(name, xspace) for name, xspace in traces]
  labels = _file_labels([name for name, _ in traces])
  core_keys = _core_keys(labels, hosts, _core_names(traces, hosts))
  per_core: dict[str, Any] = {}
  totals = _Totals()
  groups: dict[tuple[str, str, str], dict[str, Any]] = {}
  missing: dict[str, list[str]] = {}
  for trace_index, (label, (_, xspace)) in enumerate(
      zip(labels, traces, strict=True)
  ):
    ctx = gap_labels_xspace.FileContext(xspace)
    if ctx.host_cpu is None:
      missing[label] = [_MISSING_HOST_PLANE]
      continue
    host = None
    for plane_index, plane in enumerate(xspace.planes):
      if not gap_labels_xspace.is_device_plane(plane):
        continue
      windows = gap_labels_xspace.iteration_windows(plane, ctx)
      if not windows or not gap_labels_xspace.has_xla_ops(plane):
        continue
      if host is None:
        host = _host_index(ctx.host_cpu)
      find_gaps = (
          _gpu_gaps if gap_labels_xspace.is_gpu_plane(plane) else _tpu_gaps
      )
      inter, intra, miss = find_gaps(plane, _WindowClipper(windows), host)
      for reason in miss:
        if reason not in missing.setdefault(label, []):
          missing[label].append(reason)
      core = _label_core(inter, intra, host, groups)
      per_core[core_keys[(trace_index, plane_index)]] = core.as_dict()
      totals.add(core)
  return _summarize(
      per_core,
      totals.as_dict(),
      groups,
      missing,
      _null_reason(traces, per_core, missing),
  )


def _null_reason(
    traces: Sequence[tuple[str, Any]],
    per_core: Mapping[str, Any],
    missing: Mapping[str, Sequence[str]],
) -> str | None:
  """Why the result has no data, or None when it has data.

  A result with data has no null reason: a missing launch correlation or
  enqueue makes gaps unattributed and is listed in missing_events. No trace
  file at all counts as no host CPU plane.

  Args:
    traces: (file name, XSpace) of each trace file of the session.
    per_core: The labelled cores, by core key.
    missing: The missing host events, by file label.

  Returns:
    no_host_cpu_plane, no_iteration_windows, or None.
  """
  if per_core:
    return None
  if all(_MISSING_HOST_PLANE in m for m in missing.values()) and (
      len(missing) == len(traces)
  ):
    return "no_host_cpu_plane"
  return "no_iteration_windows"


def unavailable_result(null_reason: str) -> dict[str, Any]:
  """The result of a session that could not be read: no data, a reason."""
  return _summarize({}, _Totals().as_dict(), {}, {}, null_reason)
