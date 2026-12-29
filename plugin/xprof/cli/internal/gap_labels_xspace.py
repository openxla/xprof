"""Reads the events that the idle gap labels need from XSpace protos.

All times are integer picoseconds from the clock of the trace file: the line
timestamp plus the event offset.
"""

import bisect
import collections
from collections.abc import Mapping, Sequence
import enum
import itertools
from typing import Any, NamedTuple

PS_PER_NS = 1000

HOST_CPU_PLANE = "/host:CPU"
TPU_PLANE_PREFIX = "/device:TPU:"
_GPU_PLANE_PREFIX = "/device:GPU:"
# The integer host stats that join host calls to device work.
_HOST_INT_STATS = frozenset(
    {"run_id", "device_ordinal", "correlation_id", "device_id"}
)

# Capture-window check for events that are too long to be real.
_TASK_ENVIRONMENT_PLANE = "Task Environment"
_EPOCH_LINE_NS = 1 << 50
_MAX_OFFSET_PS = _EPOCH_LINE_NS * PS_PER_NS
_WINDOW_MARGIN_NS = 1_000_000_000
_INT64_MAX = 2**63 - 1

# GPU: module events of two stream lines that are this close join one run.
_MAX_CROSS_STREAM_GAP_PS = 20_000_000
# GPU: kernels of one module more than this far apart start a new run.
_GPU_RUN_SPLIT_PS = 10_000_000_000

# (start_ps, end_ps) of a time interval.
Interval = tuple[int, int]


class Event(NamedTuple):
  """One timeline event, in absolute picoseconds of its file."""

  start_ps: int
  end_ps: int
  name: str
  stats: Mapping[str, Any]


class _ModuleCluster(NamedTuple):
  """Same-name GPU module events of several stream lines that join one run.

  Attributes:
    first: The first event of the cluster.
    start_ps: Start of the cluster.
    end_ps: Latest end of an event of the cluster.
    lines: Indexes of the module lines that have an event in the cluster.
  """

  first: Event
  start_ps: int
  end_ps: int
  lines: set[int]


class _OpenRun(NamedTuple):
  """The GPU module run that consecutive kernels are building."""

  module: Any
  program_id: Any
  start_ps: int
  end_ps: int


def event_duration_ps(event: Any) -> int:
  """The timeline duration of an XEvent; an aggregated event has none."""
  if event.WhichOneof("data") == "num_occurrences":
    return 0
  return event.duration_ps


def _stat_value(stat: Any, plane: Any) -> Any:
  """The value of one XStat; a reference stat gives its metadata name."""
  which = stat.WhichOneof("value")
  if which == "ref_value":
    meta = plane.stat_metadata.get(stat.ref_value)
    return meta.name if meta is not None and meta.name else str(stat.ref_value)
  if which == "bytes_value":
    return f"<{len(stat.bytes_value)} bytes>"
  if which:
    return getattr(stat, which)
  return None


def _decode_stats(stats: Any, plane: Any) -> dict[str, Any]:
  """Decodes XStats by stat name."""
  out = {}
  for stat in stats:
    meta = plane.stat_metadata.get(stat.metadata_id)
    if meta is not None and meta.name:
      out[meta.name] = _stat_value(stat, plane)
  return out


def line_events(plane: Any, line: Any, with_stats: bool) -> list[Event]:
  """The events of one line; event stats override the metadata stats."""
  base = line.timestamp_ns * PS_PER_NS
  meta_stats: dict[int, dict[str, Any]] = {}
  out = []
  for event in line.events:
    meta = plane.event_metadata.get(event.metadata_id)
    stats: Mapping[str, Any] = {}
    if with_stats:
      if event.metadata_id not in meta_stats:
        meta_stats[event.metadata_id] = _decode_stats(
            meta.stats if meta is not None else (), plane
        )
      stats = meta_stats[event.metadata_id]
      if event.stats:
        stats = {**stats, **_decode_stats(event.stats, plane)}
    start = base + event.offset_ps
    out.append(
        Event(
            start,
            start + event_duration_ps(event),
            meta.name if meta is not None else "",
            stats,
        )
    )
  return out


def first_line(plane: Any, name: str) -> Any | None:
  return next((line for line in plane.lines if line.name == name), None)


def is_tpu_plane(plane: Any) -> bool:
  suffix = plane.name[len(TPU_PLANE_PREFIX) :]
  return plane.name.startswith(TPU_PLANE_PREFIX) and suffix.isdigit()


def is_gpu_plane(plane: Any) -> bool:
  suffix = plane.name[len(_GPU_PLANE_PREFIX) :]
  return plane.name.startswith(_GPU_PLANE_PREFIX) and suffix.isdigit()


def is_device_plane(plane: Any) -> bool:
  return is_tpu_plane(plane) or is_gpu_plane(plane)


def plane_ordinal(plane: Any) -> int:
  return int(plane.name.rsplit(":", 1)[1])


def _capture_window_ns(xspace: Any) -> int | None:
  """profile_stop_time - profile_start_time of the file, or None."""
  values = {}
  for plane in xspace.planes:
    if plane.name != _TASK_ENVIRONMENT_PLANE:
      continue
    for stat in plane.stats:
      meta = plane.stat_metadata.get(stat.metadata_id)
      name = meta.name if meta is not None else ""
      if name in ("profile_start_time", "profile_stop_time"):
        values.setdefault(name, stat.uint64_value or stat.int64_value or None)
  start = values.get("profile_start_time")
  stop = values.get("profile_stop_time")
  if start is None or stop is None or stop <= start:
    return None
  return stop - start


def _offset_out_of_range(offset_ps: int, duration_ps: int) -> bool:
  end = offset_ps + duration_ps
  return abs(offset_ps) > _MAX_OFFSET_PS or abs(end) > _MAX_OFFSET_PS


def drop_suspect_events(xspace: Any) -> int:
  """Deletes events that are longer than the capture window allows.

  An event is dropped when its duration is more than max(2 W, W + 1 s) for
  the capture window W of the file and it ends after the latest end of the
  other events, or when its offset is more than 2^50 ns from its line. A file
  without a capture window, or with lines on two clocks, keeps every event.

  Args:
    xspace: A parsed XSpace; changed in place.

  Returns:
    The number of dropped events.
  """
  window_ns = _capture_window_ns(xspace)
  if window_ns is None:
    return 0
  limit_ps = min(
      PS_PER_NS * max(2 * window_ns, window_ns + _WINDOW_MARGIN_NS),
      _INT64_MAX,
  )
  over_lines = []
  latest_end = None
  clocks = set()
  for plane in xspace.planes:
    for line in plane.lines:
      if not line.events:
        continue
      clocks.add(line.timestamp_ns >= _EPOCH_LINE_NS)
      base = line.timestamp_ns * PS_PER_NS
      over = []
      for i, event in enumerate(line.events):
        if (
            _offset_out_of_range(event.offset_ps, event.duration_ps)
            or event.duration_ps > limit_ps
        ):
          over.append(i)
        else:
          end = base + event.offset_ps + event.duration_ps
          latest_end = end if latest_end is None else max(latest_end, end)
      if over:
        over_lines.append((line, over))
  if len(clocks) > 1 or latest_end is None:
    return 0
  dropped = 0
  for line, over in over_lines:
    base = line.timestamp_ns * PS_PER_NS
    gone = []
    for i in over:
      event = line.events[i]
      end = base + event.offset_ps + event.duration_ps
      if (event.duration_ps > limit_ps and end > latest_end) or (
          _offset_out_of_range(event.offset_ps, event.duration_ps)
      ):
        gone.append(i)
    for i in reversed(gone):
      del line.events[i]
    dropped += len(gone)
  return dropped


def _varint(buf: bytes, i: int) -> tuple[int, int]:
  shift = value = 0
  while True:
    byte = buf[i]
    i += 1
    value |= (byte & 0x7F) << shift
    if not byte & 0x80:
      return value, i
    shift += 7


def tensor_core_global_id(plane: Any) -> int | None:
  """global_core_id of the TensorCore `core_details` stat, or None.

  Args:
    plane: An XPlane.

  Returns:
    Field 6 of the stat (0 when absent), or None without the stat or when the
    stat marks a SparseCore (field 7).
  """
  for stat in plane.stats:
    meta = plane.stat_metadata.get(stat.metadata_id)
    if meta is None or meta.name != "core_details":
      continue
    raw = stat.bytes_value or stat.str_value.encode("latin-1")
    fields: dict[int, int] = {}
    i = 0
    try:
      while i < len(raw):
        key, i = _varint(raw, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
          fields[field], i = _varint(raw, i)
        elif wire == 2:
          size, i = _varint(raw, i)
          i += size
        elif wire == 1:
          i += 8
        elif wire == 5:
          i += 4
        else:
          break
    except IndexError:
      return None
    if fields.get(7):
      return None
    return int(fields.get(6, 0))
  return None


class _NotRead(enum.Enum):
  """A FileContext value that is not read yet (None is a valid value)."""

  TOKEN = 0


class FileContext:
  """Per-file events that several device planes of one file share.

  Attributes:
    xspace: The XSpace of the file.
    host_cpu: The /host:CPU plane of the file, or None when it has none.
  """

  def __init__(self, xspace: Any):
    """Initializes the context.

    Args:
      xspace: The XSpace of the file.
    """
    self.xspace = xspace
    self.host_cpu = next(
        (p for p in xspace.planes if p.name == HOST_CPU_PLANE), None
    )
    self._host_steps: list[Event] | None = None
    self._capture_end: int | None | _NotRead = _NotRead.TOKEN
    self._host_cpu_min_start: int | None | _NotRead = _NotRead.TOKEN

  def host_steps(self) -> list[Event]:
    """Step events of the host planes (the GPU 'Steps' view), by start."""
    if self._host_steps is None:
      steps = []
      for plane in self.xspace.planes:
        if not plane.name.startswith("/host:"):
          continue
        for line in plane.lines:
          if not (
              line.name in ("python", "Steps") or "step" in line.name.lower()
          ):
            continue
          for event in line_events(plane, line, with_stats=True):
            if (
                event.stats.get("step_num") is not None
                or event.name.startswith("Step ")
                or event.name.startswith("step ")
            ):
              steps.append(event)
      steps.sort(key=lambda e: e.start_ps)
      self._host_steps = steps
    return self._host_steps

  def capture_end(self) -> int | None:
    """Latest end of a timed event over every plane of the file."""
    if isinstance(self._capture_end, _NotRead):
      ends = [_max_end(plane) for plane in self.xspace.planes]
      known = [e for e in ends if e is not None]
      self._capture_end = max(known) if known else None
    return self._capture_end

  def host_cpu_min_start(self) -> int | None:
    """First start of a timed event of the /host:CPU plane, or None."""
    if isinstance(self._host_cpu_min_start, _NotRead):
      self._host_cpu_min_start = (
          None if self.host_cpu is None else _min_start(self.host_cpu)
      )
    return self._host_cpu_min_start


def _min_start(plane: Any) -> int | None:
  best = None
  for line in plane.lines:
    base = line.timestamp_ns * PS_PER_NS
    for event in line.events:
      if event_duration_ps(event) > 0:
        start = base + event.offset_ps
        best = start if best is None else min(best, start)
  return best


def _max_end(plane: Any) -> int | None:
  best = None
  for line in plane.lines:
    base = line.timestamp_ns * PS_PER_NS
    for event in line.events:
      if event_duration_ps(event) > 0:
        end = base + event.offset_ps + event.duration_ps
        best = end if best is None else max(best, end)
  return best


def _gpu_stream_lines(plane: Any) -> list[Any]:
  """The kernel lines of a GPU plane.

  Args:
    plane: A GPU plane.

  Returns:
    The 'Stream #' lines; else the Compute, Memcpy and Memset lines; else the
    'XLA Ops' lines.
  """
  lines = [line for line in plane.lines if line.name.startswith("Stream #")]
  if not lines:
    lines = [
        line
        for line in plane.lines
        if any(k in line.name for k in ("Compute", "Memcpy", "Memset"))
    ]
  if not lines:
    lines = [line for line in plane.lines if line.name.startswith("XLA Ops")]
  return lines


def _gpu_ops(plane: Any) -> list[Event]:
  """Kernel events of a GPU plane, without non-HLO host-device copies."""
  out = []
  for line in _gpu_stream_lines(plane):
    is_copy_line = "MemcpyH2D" in line.name or "MemcpyD2H" in line.name
    for event in line_events(plane, line, with_stats=True):
      has_hlo = event.stats.get("hlo_op") or event.stats.get("hlo_module")
      if not has_hlo and is_copy_line:
        continue
      out.append(event)
  out.sort(key=lambda e: (e.start_ps, e.end_ps - e.start_ps))
  return out


def has_xla_ops(plane: Any) -> bool:
  """Whether the plane has an XLA op (on a GPU, an HLO kernel or a kernel)."""
  line = first_line(plane, "XLA Ops")
  if line is not None:
    return bool(line.events)
  if not is_gpu_plane(plane):
    return False
  for stream in _gpu_stream_lines(plane):
    if not stream.events:
      continue
    if "MemcpyH2D" not in stream.name and "MemcpyD2H" not in stream.name:
      return True
    for event in line_events(plane, stream, with_stats=True):
      if event.stats.get("hlo_op") or event.stats.get("hlo_module"):
        return True
  return False


def _pick_gpu_module_cluster(
    clusters: Sequence[_ModuleCluster],
    active: Sequence[int],
    event: Event,
    line_index: int,
) -> int | None:
  """An active cluster that overlaps `event`, or one <= 20 us before it.

  Args:
    clusters: The clusters of one module name.
    active: Indexes of the clusters that `event` can still join.
    event: The next module event.
    line_index: Index of the module line of `event`.

  Returns:
    The index of the first overlapping cluster, else of the nearest cluster
    that ends at most 20 us before `event`, or None when no cluster qualifies.
  """
  best_overlap = None
  best_gap_index = None
  best_gap = _MAX_CROSS_STREAM_GAP_PS + 1
  for cluster_index in active:
    cluster = clusters[cluster_index]
    if line_index in cluster.lines:
      continue
    if cluster.end_ps > event.start_ps or cluster.start_ps == event.start_ps:
      if best_overlap is None:
        best_overlap = cluster_index
    else:
      gap = event.start_ps - cluster.end_ps
      if gap <= _MAX_CROSS_STREAM_GAP_PS and gap < best_gap:
        best_gap = gap
        best_gap_index = cluster_index
  return best_overlap if best_overlap is not None else best_gap_index


def _gpu_module_lines_runs(mod_lines: Sequence[Any], plane: Any) -> list[Event]:
  """Joins same-name module events of several lines into runs."""
  by_name: dict[str, list[tuple[Event, int]]] = {}
  for line_index, line in enumerate(mod_lines):
    for event in line_events(plane, line, with_stats=False):
      by_name.setdefault(event.name, []).append((event, line_index))
  kept: list[Event] = []
  for items in by_name.values():
    items.sort(
        key=lambda it: (it[0].start_ps, it[0].start_ps - it[0].end_ps, it[1])
    )
    clusters: list[_ModuleCluster] = []
    active: list[int] = []
    for event, line_index in items:
      active = [
          cluster_index
          for cluster_index in active
          if event.start_ps <= clusters[
              cluster_index
          ].end_ps + _MAX_CROSS_STREAM_GAP_PS
      ]
      hit = _pick_gpu_module_cluster(clusters, active, event, line_index)
      if hit is not None:
        cluster = clusters[hit]
        clusters[hit] = cluster._replace(
            end_ps=max(cluster.end_ps, event.end_ps)
        )
        cluster.lines.add(line_index)
      else:
        active.append(len(clusters))
        clusters.append(
            _ModuleCluster(event, event.start_ps, event.end_ps, {line_index})
        )
    for cluster in clusters:
      first = cluster.first
      kept.append(
          first._replace(
              end_ps=first.start_ps + (cluster.end_ps - cluster.start_ps)
          )
      )
  kept.sort(key=lambda e: e.start_ps)
  return kept


def _gpu_kernel_runs(plane: Any) -> list[Event]:
  """Module runs built from the hlo_module stat of consecutive kernels."""
  runs = []
  current: _OpenRun | None = None
  for event in _gpu_ops(plane):
    module = event.stats.get("hlo_module")
    if not module:
      continue
    if (
        current is None
        or module != current.module
        or event.start_ps > current.end_ps + _GPU_RUN_SPLIT_PS
    ):
      if current is not None:
        runs.append(_gpu_run_event(*current))
      current = _OpenRun(
          module,
          event.stats.get("program_id"),
          event.start_ps,
          event.end_ps,
      )
    else:
      current = current._replace(end_ps=max(current.end_ps, event.end_ps))
  if current is not None:
    runs.append(_gpu_run_event(*current))
  runs.sort(key=lambda e: e.start_ps)
  return runs


def _gpu_run_event(
    module: Any, program_id: Any, start_ps: int, end_ps: int
) -> Event:
  name = f"{module}({program_id})" if program_id is not None else module
  return Event(start_ps, end_ps, str(name), {})


def module_runs(plane: Any, with_stats: bool = False) -> list[Event]:
  """The 'XLA Modules' events of a device plane (synthesized on a GPU)."""
  line = first_line(plane, "XLA Modules")
  if line is not None:
    return line_events(plane, line, with_stats)
  if not is_gpu_plane(plane):
    return []
  mod_lines = [
      line for line in plane.lines if line.name.startswith("XLA Modules")
  ]
  if mod_lines:
    return _gpu_module_lines_runs(mod_lines, plane)
  return _gpu_kernel_runs(plane)


def _steps(plane: Any, ctx: FileContext) -> list[Event]:
  line = first_line(plane, "Steps")
  if line is not None:
    return line_events(plane, line, with_stats=False)
  if is_gpu_plane(plane):
    return list(ctx.host_steps())
  return []


def _main_program(runs: Sequence[Event]) -> str | None:
  """The module with the largest total device time; ties by name."""
  total: collections.Counter[str] = collections.Counter()
  for run in runs:
    total[run.name.split("(")[0]] += run.end_ps - run.start_ps
  if not total:
    return None
  return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _training_steps(
    plane: Any, runs: Sequence[Event], ctx: FileContext
) -> list[Event]:
  """'Steps' events that overlap a run of the main program, by start."""
  program = _main_program(runs)
  main_runs = sorted(
      (r for r in runs if r.name.split("(")[0] == program),
      key=lambda r: r.start_ps,
  )
  starts = [r.start_ps for r in main_runs]
  # max_end[k] is the latest end of main_runs[:k + 1].
  max_end = list(itertools.accumulate((r.end_ps for r in main_runs), max))

  def overlaps_a_run(step: Event) -> bool:
    # The runs that start before the step ends are main_runs[:k]; one of them
    # overlaps the step when the latest of their ends is after its start.
    k = bisect.bisect_left(starts, step.end_ps)
    return k > 0 and max_end[k - 1] > step.start_ps

  steps = [s for s in _steps(plane, ctx) if overlaps_a_run(s)]
  return sorted(steps, key=lambda s: s.start_ps)


def _full_steps(
    plane: Any, steps: Sequence[Event], ctx: FileContext
) -> list[Event]:
  """Steps that the capture start or end does not clip.

  The first step is clipped when it starts at or before the first timed event
  of the plane its markers come from (the host CPU plane on a GPU). The last
  step is clipped when it ends at or after the last timed event of the file.

  Args:
    plane: The device plane.
    steps: Its training steps, by start.
    ctx: The context of its file.

  Returns:
    The full steps.
  """
  if is_gpu_plane(plane) and ctx.host_cpu is not None:
    plane_min_start = ctx.host_cpu_min_start()
  else:
    plane_min_start = _min_start(plane)
  if plane_min_start is None:
    return []
  capture_end = ctx.capture_end()
  if capture_end is None:
    capture_end = _max_end(plane)
  full = []
  for i, step in enumerate(steps):
    clipped_start = i == 0 and step.start_ps <= plane_min_start
    clipped_end = (
        i == len(steps) - 1
        and capture_end is not None
        and step.end_ps >= capture_end
    )
    if not clipped_start and not clipped_end:
      full.append(step)
  return full


def iteration_windows(plane: Any, ctx: FileContext) -> list[Interval]:
  """Iterations: full training steps, else main-program run periods.

  Args:
    plane: A device plane.
    ctx: The context of its file.

  Returns:
    The full steps when any exist; else every training step; else the periods
    between consecutive starts of the main program (by total time).
  """
  runs = module_runs(plane)
  steps = _training_steps(plane, runs, ctx)
  if steps:
    full = _full_steps(plane, steps, ctx)
    return [(s.start_ps, s.end_ps) for s in full or steps]
  total: collections.Counter[str] = collections.Counter()
  for run in runs:
    total[run.name.split("(", 1)[0].strip()] += run.end_ps - run.start_ps
  if not total:
    return []
  main = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
  starts = sorted(
      r.start_ps for r in runs if r.name.split("(", 1)[0].strip() == main
  )
  return list(zip(starts, starts[1:]))


def int_stat_ids(plane: Any) -> dict[int, str]:
  """The names of the integer host stats of `plane`, by stat metadata id."""
  return {
      stat_id: meta.name
      for stat_id, meta in plane.stat_metadata.items()
      if meta.name in _HOST_INT_STATS
  }


def int_stats(stats: Any, stat_ids: Mapping[int, str]) -> dict[str, int]:
  """The integer host stats in `stats`; `stat_ids` comes from int_stat_ids."""
  out = {}
  for stat in stats:
    name = stat_ids.get(stat.metadata_id)
    if name is not None:
      which = stat.WhichOneof("value")
      if which in ("int64_value", "uint64_value"):
        out[name] = int(getattr(stat, which))
  return out


def host_name(file_name: str, xspace: Any) -> str:
  if xspace.hostnames:
    return xspace.hostnames[0]
  return file_name.removesuffix(".xplane.pb")
