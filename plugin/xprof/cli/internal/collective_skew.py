"""Collective wait versus transfer split across ranks.

Each collective instance is matched across ranks (TPU TensorCores or GPUs, on
every host). The shortest duration over the ranks is the transfer time. The
rest of the duration of each rank is wait for the latest rank. The rule
follows the common open-source NCCL trace analysis: `comm_latency =
min(dur)`, `wait_r = latest_start - start_r`, and the straggler is the rank
with the least wait.

Definition:

- Ranks: device planes (TPU TensorCores, GPUs) with at least one rank
  collective event: a sync collective or an async collective done op, or a GPU
  kernel whose name contains `nccl`. In a multi-host session the rank key is
  `<host>/<plane>`, else it is the plane name. Times are on the session wall
  basis (see `DevicePlane.wall_shift_ps`).
- Windows: training steps aligned by ordinal across ranks, kept when they are
  full on every rank. Else main-program runs aligned by ordinal. A collective
  belongs to the window that holds its start.
- Rank event: a sync collective, or the start-to-done span of an async
  collective. A GPU collective kernel covers the whole transfer.
- Instance: the k-th event of one instruction name inside one window. It is
  matched only when every rank has the same number of events of that name in
  the window. Else the name is skipped in that window (`unmatched_events`).
- Per instance: transfer = min duration over ranks, wait_r = latest start -
  start_r, start skew = latest - earliest start, end skew = latest - earliest
  end.
- Per instruction: `transfer_ms` (sum over instances), `transfer_ms_mean`,
  `mean_duration_ms` (mean rank duration), `start_skew_ms` and `end_skew_ms`
  (p50, max), `avg_wait_ms`, `bytes` and `participants` (from the HLO),
  `algbw_gbps` = bytes / transfer_ms_mean (decimal GB/s),
  `busbw_transfer_gbps` = algbw x bus factor (2(n-1)/n for all-reduce,
  (n-1)/n for all-gather, reduce-scatter and all-to-all, 1 otherwise), and
  `busbw_mean_duration_gbps` on the mean rank duration instead.
- Collective-permute rows are point to point: their ranks share no
  completion, so they keep their own row but add no wait to the ranks, no
  straggler evidence and no `top_by_start_skew` candidate.
- Per rank: `total_wait_ms`, `times_arrived_last`, `times_arrived_first`.
  `straggler_rank` is the rank with the least total wait (ties: name).
  `straggler_verdict` is `straggler_detected` when the per-window gap between
  the most and the least total wait, after each rank's constant start offset
  is removed, is at least max(5% of the mean window, 1 ms). Else it is
  `gap_below_threshold`.
- Multi-host: `per_host_mean_total_wait_ms` and `straggler_host`.
- A multi-host session whose clock skew check is not healthy keeps the
  durations, transfer and bandwidth fields. It sets every wait, skew and
  straggler field to null (`meta.null_reasons.clock_skew`).
"""

import bisect
import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import re
import statistics
import string
from typing import Any

from xprof.cli.internal import collective_skew_hlo
from xprof.cli.internal import time_breakdown

# A JSON object of the tool output.
Json = dict[str, Any]

PS_PER_MS = 1e9

# A straggler is reported only when the per-window gap between the most and
# the least total wait reaches max(this share of the mean window, the floor).
STRAGGLER_SHARE_OF_WINDOW = 0.05
STRAGGLER_FLOOR_MS = 1.0

# Clock skew check between the files of a multi-host session. A pair is
# healthy when its median start or end offset is within the floor.
CLOCK_SKEW_FLOOR_MS = 1.0
CLOCK_SKEW_INVALID_MS = 10.0
CLOCK_SKEW_MIN_PAIRS = 10
CLOCK_SKEW_HEALTHY = "healthy"
CLOCK_SKEW_DEGRADED = "degraded"
CLOCK_SKEW_INVALID = "invalid"
_CLOCK_SKEW_RANK = {
    CLOCK_SKEW_HEALTHY: 0,
    CLOCK_SKEW_DEGRADED: 1,
    CLOCK_SKEW_INVALID: 2,
}
# B-run shifts tried, in order, when the unshifted run pairing is not healthy.
_RUN_SHIFTS = (1, -1, 2, -2)

CLOCK_SKEW_REASON = (
    "clock_skew: the session's CLOCK_SKEW health is not healthy, so"
    " cross-host start and end times are not comparable"
)
_SKEW_FIELDS = ("avg_wait_ms", "end_skew_ms", "start_skew_ms")
_SKEW_SUMMARY_FIELDS = (
    "straggler_rank",
    "straggler_verdict",
    "straggler_threshold_ms",
    "wait_gap_per_window_ms",
    "straggler_host",
    "per_host_mean_total_wait_ms",
    "top_by_start_skew",
    "median_instance_start_skew_ms",
    "rank_offset_spread_ms",
    "wait_gap_per_window_offset_corrected_ms",
)

# The collective opcode sets, the opcode parser and the collective name family
# are the ones of `time_breakdown`, so both tools classify an op the same way.
# Collective names of the clock skew check, on the normalized event name.
_CLOCK_SKEW_COLLECTIVE_RE = re.compile(
    r"all[-_]?reduce|all[-_]?gather|reduce[-_]?scatter|collective[-_]?permute"
    r"|all[-_]?to[-_]?all|send|recv",
    flags=re.I,
)
_TPU_TENSOR_CORE_RE = re.compile(r"^/device:TPU:(\d+)$")

# The default number of `collectives` rows in the output.
DEFAULT_ROW_LIMIT = 10
# The keys of a row filter term, and the row field that each one reads.
_FILTER_FIELDS = {"name": "instruction_name", "kind": "kind"}
_FILTER_KEY_CHARS = frozenset(string.ascii_letters + string.digits + "_")
# Characters of the shared filter grammar that this tool does not take.
_FILTER_UNSUPPORTED = frozenset('|!();"')

SYNC = "sync"
ASYNC_DONE = "async_done"
ASYNC_START = "async_start"


@dataclasses.dataclass(frozen=True)
class OpEvent:
  """One op event of a device plane, on the clock of its trace file.

  Attributes:
    name: Event name. For XLA ops this is the full HLO instruction text, e.g.
      `%all-reduce.3 = f32[8] all-reduce(...)`.
    start_ps: Start time in picoseconds.
    duration_ps: Duration in picoseconds.
    display_name: The HLO instruction name, or '' when unknown.
    kernel: The GPU kernel name, or '' on TPU.
    offload_type: The `offload_type` stat of the event, or ''.
  """

  name: str
  start_ps: int
  duration_ps: int
  display_name: str = ""
  kernel: str = ""
  offload_type: str = ""

  @property
  def end_ps(self) -> int:
    """End time in picoseconds."""
    return self.start_ps + self.duration_ps


@dataclasses.dataclass(frozen=True)
class DevicePlane:
  """The events of one TPU TensorCore or GPU plane that the analysis reads.

  Attributes:
    host: Host (trace file label) of the plane.
    name: Plane name, e.g. `/device:TPU:0`.
    ops: Collective op events of the plane (`XLA Ops`), every async start
      included, in any order.
    modules: `XLA Modules` events of the plane.
    steps: `Steps` events of the plane (host step markers on GPU).
    wall_shift_ps: Shift from the file clock to the session wall basis.
    step_bounds: Returns (earliest start of a timed event on the plane that
      holds the step markers, latest end of a timed event of the file), in ps,
      or None without timed events. It can be expensive, so it is called only
      when every rank has training steps.
    clock_skew_ops: Every `XLA Ops` event whose name is in the clock skew
      collective family (`is_clock_skew_collective`), send and recv included,
      whatever its opcode. The clock skew check reads these, not `ops`.
  """

  host: str
  name: str
  ops: Sequence[OpEvent]
  modules: Sequence[OpEvent]
  steps: Sequence[OpEvent]
  wall_shift_ps: int = 0
  step_bounds: Callable[[], tuple[int, int] | None] | None = None
  clock_skew_ops: Sequence[OpEvent] = ()


@dataclasses.dataclass(frozen=True)
class TraceFile:
  """One trace file (host) of a session.

  Attributes:
    host: Host label of the file.
    profile_start_time_ns: `profile_start_time` of the file, or None.
    planes: The device planes of the file.
  """

  host: str
  profile_start_time_ns: int | None
  planes: Sequence[DevicePlane]


@dataclasses.dataclass(frozen=True)
class _RankEvent:
  """One rank's event of a collective instance, on the session wall basis."""

  start_ps: int
  end_ps: int

  @property
  def duration_ps(self) -> int:
    return self.end_ps - self.start_ps


@dataclasses.dataclass(frozen=True)
class _InstanceMetrics:
  """Transfer, wait and skew of one collective instance.

  Attributes:
    transfer_ps: Shortest duration over the ranks.
    mean_duration_ps: Mean duration over the ranks.
    start_skew_ps: Latest minus earliest start.
    end_skew_ps: Latest minus earliest end.
    wait_ps: Rank -> latest start minus the rank's start.
    first_rank: Rank that started first (ties: smallest name).
    last_rank: Rank that started last (ties: smallest name).
  """

  transfer_ps: int
  mean_duration_ps: float
  start_skew_ps: int
  end_skew_ps: int
  wait_ps: Mapping[str, int]
  first_rank: str
  last_rank: str


def collective_kind(event: OpEvent) -> str | None:
  """Classifies an op event as a collective communication op.

  The opcode in the instruction text decides first. A generic async-start,
  async-update or async-done is a collective when its `offload_type` is
  `OFFLOAD_COLLECTIVE` or its canonical name is in the collective name family.

  Args:
    event: The op event.

  Returns:
    `SYNC`, `ASYNC_DONE`, `ASYNC_START`, or None for any other op.
  """
  op = time_breakdown.opcode(event.name)
  if op in time_breakdown.SYNC_COLLECTIVES:
    return SYNC
  if op in time_breakdown.ASYNC_COLLECTIVE_DONE:
    return ASYNC_DONE
  if op in time_breakdown.ASYNC_COLLECTIVE_START:
    return ASYNC_START
  if op not in time_breakdown.GENERIC_ASYNC_OPS:
    return None
  offloaded = event.offload_type == time_breakdown.OFFLOAD_COLLECTIVE
  if offloaded or time_breakdown.is_collective_name(event.name):
    return ASYNC_DONE if op == "async-done" else ASYNC_START
  return None


def is_gpu_collective_kernel(event: OpEvent) -> bool:
  """Returns whether an event is a GPU collective (NCCL) kernel.

  An NCCL kernel covers the whole transfer. When the HLO is loaded, the
  kernel can resolve to an async start op, and no done op runs on the GPU
  streams. So the kernel is a rank event with its own span, whatever its
  HLO op.

  Args:
    event: The op event.
  """
  return time_breakdown.GPU_COLLECTIVE_KERNEL_KEY in event.kernel.lower()


def is_rank_collective(event: OpEvent) -> bool:
  """Returns whether an op event is where a rank waits for a collective."""
  if is_gpu_collective_kernel(event):
    return True
  kind = collective_kind(event)
  if kind in (SYNC, ASYNC_DONE):
    return True
  return (
      kind is None
      and not event.kernel
      and time_breakdown.GPU_COLLECTIVE_KERNEL_KEY in event.name.lower()
  )


def is_collective_related(event: OpEvent) -> bool:
  """Returns whether the analysis reads the event (rank op or async start)."""
  return collective_kind(event) is not None or is_rank_collective(event)


def instruction_name(event: OpEvent) -> str:
  """Returns the HLO instruction name of an op event (without the '%')."""
  if event.display_name:
    return event.display_name
  name = event.name
  if "=" in name:
    name = name.split("=")[0].strip().lstrip("%")
  return name


def done_name_for_start(start_name: str) -> str:
  """Returns the name of the done op of an async start op, or ''."""
  if ".call-start" in start_name:
    return start_name.replace(".call-start", ".call-done")
  if start_name.endswith("-start"):
    return start_name[: -len("-start")] + "-done"
  if "-start." in start_name:
    return start_name.replace("-start.", "-done.")
  return ""


def bus_kind(inst_name: str, op: str) -> str:
  """Returns the bus bandwidth kind of an instruction (all-reduce, ...)."""
  name = inst_name.lower()
  op = op.lower()
  for kind in (
      "all-reduce",
      "all-gather",
      "reduce-scatter",
      "all-to-all",
      "collective-permute",
  ):
    if kind in name or kind in op:
      return kind
  return "all-reduce"


def bus_factor(kind: str, n_parts: int) -> float:
  """Returns the bus bandwidth factor of a collective kind.

  Args:
    kind: Kind from `bus_kind`.
    n_parts: Members of one replica group.

  Returns:
    2(n - 1) / n for all-reduce, (n - 1) / n for all-gather, reduce-scatter
    and all-to-all (0 for these when n <= 0), 1 otherwise.
  """
  if kind == "all-reduce":
    return 2.0 * (n_parts - 1) / n_parts if n_parts > 0 else 0.0
  if kind in ("all-gather", "reduce-scatter", "all-to-all"):
    return float(n_parts - 1) / n_parts if n_parts > 0 else 0.0
  return 1.0


def _instance_metrics(events: Mapping[str, _RankEvent]) -> _InstanceMetrics:
  """Returns transfer, wait and skew of one collective instance."""
  latest_start = max(e.start_ps for e in events.values())
  earliest_start = min(e.start_ps for e in events.values())
  durations = [e.duration_ps for e in events.values()]
  ordered = sorted(events.items(), key=lambda kv: (kv[1].start_ps, kv[0]))
  last_start = ordered[-1][1].start_ps
  return _InstanceMetrics(
      transfer_ps=min(durations),
      mean_duration_ps=sum(durations) / len(durations),
      start_skew_ps=latest_start - earliest_start,
      end_skew_ps=(
          max(e.end_ps for e in events.values())
          - min(e.end_ps for e in events.values())
      ),
      wait_ps={r: latest_start - e.start_ps for r, e in events.items()},
      first_rank=ordered[0][0],
      last_rank=min(r for r, e in ordered if e.start_ps == last_start),
  )


def _overlaps(event: OpEvent, start_ps: int, end_ps: int) -> bool:
  return event.start_ps < end_ps and event.end_ps > start_ps


def main_program(plane: DevicePlane) -> str | None:
  """Returns the XLA module with the largest total device time on a plane.

  Only `XLA Modules` events with a positive duration count, as in the
  reference main program rule.

  Args:
    plane: The device plane.

  Returns:
    The bare module name, or None when no module event has a positive
    duration.
  """
  total: collections.Counter[str] = collections.Counter()
  for module in plane.modules:
    if module.duration_ps > 0:
      total[module.name.split("(")[0]] += module.duration_ps
  if not total:
    return None
  return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _main_program_runs(plane: DevicePlane) -> list[OpEvent]:
  program = main_program(plane)
  return [
      m
      for m in plane.modules
      if m.duration_ps > 0 and m.name.split("(")[0] == program
  ]


def training_steps(plane: DevicePlane) -> list[OpEvent]:
  """Returns the steps of a plane that overlap a main-program run."""
  runs = _main_program_runs(plane)
  steps = [
      s
      for s in plane.steps
      if any(_overlaps(r, s.start_ps, s.end_ps) for r in runs)
  ]
  return sorted(steps, key=lambda s: s.start_ps)


def full_steps(plane: DevicePlane) -> list[OpEvent]:
  """Returns the training steps of a plane that the capture does not clip.

  The first step is clipped when it starts at or before the earliest timed
  event of the plane that holds the step markers. The last step is clipped
  when it ends at or after the latest timed event of its trace file.

  Args:
    plane: The device plane.

  Returns:
    The full steps in time order.
  """
  steps = training_steps(plane)
  if not steps:
    return []
  bounds = plane.step_bounds() if plane.step_bounds else None
  if bounds is None:
    return []
  min_start, capture_end = bounds
  full = []
  for i, step in enumerate(steps):
    clipped_start = i == 0 and step.start_ps <= min_start
    clipped_end = i == len(steps) - 1 and step.end_ps >= capture_end
    if not clipped_start and not clipped_end:
      full.append(step)
  return full


def _aligned_windows(
    ranks: Mapping[str, DevicePlane],
) -> tuple[str, dict[str, list[tuple[int, int]]]]:
  """Iteration windows of each rank, aligned by index across ranks.

  Steps are aligned by ordinal and kept only when full on every rank. Without
  steps on every rank, main-program runs are aligned by ordinal.

  Args:
    ranks: Rank key -> device plane.

  Returns:
    (window kind, rank key -> [(start_ps, end_ps)] on the rank's own clock).
  """
  steps = {k: training_steps(p) for k, p in ranks.items()}
  if all(steps.values()):
    n = min(len(v) for v in steps.values())
    full = {}
    for k, plane in ranks.items():
      starts = {s.start_ps for s in full_steps(plane)}
      full[k] = {i for i, s in enumerate(steps[k][:n]) if s.start_ps in starts}
    keep = [i for i in range(n) if all(i in f for f in full.values())]
    return "training_steps", {
        k: [(steps[k][i].start_ps, steps[k][i].end_ps) for i in keep]
        for k in ranks
    }
  runs = {
      k: [(m.start_ps, m.end_ps) for m in _main_program_runs(p)]
      for k, p in ranks.items()
  }
  n = min((len(v) for v in runs.values()), default=0)
  return "main_program_runs", {k: v[:n] for k, v in runs.items()}


def _rank_instances(
    events: Sequence[OpEvent],
    windows: Sequence[tuple[int, int]],
    shift_ps: int,
) -> list[dict[str, list[_RankEvent]]]:
  """Per window: instruction name -> its rank events in time order.

  A sync collective (or GPU collective kernel) is one event. An async
  collective is its start-to-done span: its done op pairs with the first
  unused start of the done's name that starts at or before the done. A done
  without a start keeps its own span. A GPU collective kernel keeps its own
  span and is never a start, whatever HLO op it resolves to. The window holds
  the instance when it
  holds the done (or sync) start.

  Args:
    events: Op events of one rank.
    windows: Windows of the rank on its own clock.
    shift_ps: The rank's wall shift.

  Returns:
    One dict per window.
  """
  ordered = sorted(events, key=lambda e: e.start_ps)
  starts_by_target: dict[str, collections.deque[OpEvent]] = (
      collections.defaultdict(collections.deque)
  )
  for event in ordered:
    if collective_kind(event) == ASYNC_START and not is_gpu_collective_kernel(
        event
    ):
      target = done_name_for_start(instruction_name(event))
      if target:
        starts_by_target[target].append(event)
  spans = []
  for event in ordered:
    if not is_rank_collective(event) or event.duration_ps <= 0:
      continue
    name = instruction_name(event)
    begin = event.start_ps
    if collective_kind(event) == ASYNC_DONE and not is_gpu_collective_kernel(
        event
    ):
      # The starts are in time order, so only the first can pair.
      pending = starts_by_target.get(name)
      if pending and pending[0].start_ps <= event.start_ps:
        begin = pending.popleft().start_ps
    spans.append((
        event.start_ps,
        name,
        _RankEvent(begin + shift_ps, event.end_ps + shift_ps),
    ))
  # The spans are in anchor order, so each window is a contiguous slice.
  anchors = [span[0] for span in spans]
  out = []
  for window_start, window_end in windows:
    by_name: dict[str, list[_RankEvent]] = collections.defaultdict(list)
    for i in range(bisect.bisect_left(anchors, window_start), len(spans)):
      anchor, name, rank_event = spans[i]
      if anchor >= window_end:
        break
      by_name[name].append(rank_event)
    out.append(by_name)
  return out


@dataclasses.dataclass
class _PerRank:
  """Wait totals and arrival counts of one rank.

  Attributes:
    instances: Matched non point-to-point instances of the rank.
    times_arrived_first: Instances where the rank started first.
    times_arrived_last: Instances where the rank started last.
    total_wait_ms: Sum of the rank's waits for the latest rank.
  """

  instances: int = 0
  times_arrived_first: int = 0
  times_arrived_last: int = 0
  total_wait_ms: float = 0.0


@dataclasses.dataclass
class _Matched:
  """Matched instances of every rank collective in a session.

  Attributes:
    by_name: Instruction name -> metrics of each matched instance.
    per_rank: Rank -> instances, arrival counts and total wait.
    instance_starts: Per non point-to-point instance, rank -> start in ps.
    unmatched: Events of names whose per-window counts differ across ranks.
  """

  by_name: dict[str, list[_InstanceMetrics]]
  per_rank: dict[str, _PerRank]
  instance_starts: list[dict[str, int]]
  unmatched: int = 0


def _add_instance(
    matched: _Matched,
    name: str,
    events: Mapping[str, _RankEvent],
    point_to_point: bool,
) -> None:
  """Adds one matched instance to the per-name and per-rank totals."""
  metrics = _instance_metrics(events)
  matched.by_name[name].append(metrics)
  if point_to_point:
    # The ranks share no completion, so there is no wait for the latest rank.
    return
  matched.instance_starts.append({k: e.start_ps for k, e in events.items()})
  for rank, wait in metrics.wait_ps.items():
    matched.per_rank[rank].total_wait_ms += wait / PS_PER_MS
    matched.per_rank[rank].instances += 1
  matched.per_rank[metrics.first_rank].times_arrived_first += 1
  matched.per_rank[metrics.last_rank].times_arrived_last += 1


def _match(
    ranks: Sequence[str],
    per_rank_windows: Mapping[str, Sequence[Mapping[str, list[_RankEvent]]]],
    n_windows: int,
    opcode_of: Mapping[str, str],
) -> _Matched:
  """Matches the k-th event of each name per window across the ranks."""
  matched = _Matched(
      by_name=collections.defaultdict(list),
      per_rank={k: _PerRank() for k in ranks},
      instance_starts=[],
  )
  for w in range(n_windows):
    names = set()
    for k in ranks:
      names.update(per_rank_windows[k][w])
    for name in sorted(names):
      lists = {k: per_rank_windows[k][w].get(name, []) for k in ranks}
      counts = {len(v) for v in lists.values()}
      if len(counts) != 1:
        matched.unmatched += sum(len(v) for v in lists.values())
        continue
      point_to_point = (
          bus_kind(name, opcode_of.get(name, "")) == "collective-permute"
      )
      for i in range(counts.pop()):
        _add_instance(
            matched, name, {k: v[i] for k, v in lists.items()}, point_to_point
        )
  return matched


def _median_or_none(values: Sequence[float]) -> float | None:
  return statistics.median(values) if values else None


def _collective_row(
    name: str,
    metrics: Sequence[_InstanceMetrics],
    table: collective_skew_hlo.CollectiveHloTable,
    op: str,
) -> Json:
  """Returns the per-instruction aggregate over its matched instances."""
  n = len(metrics)
  transfer_ms = [m.transfer_ps / PS_PER_MS for m in metrics]
  mean_ms = [m.mean_duration_ps / PS_PER_MS for m in metrics]
  start_skew = [m.start_skew_ps / PS_PER_MS for m in metrics]
  end_skew = [m.end_skew_ps / PS_PER_MS for m in metrics]
  waits = []
  for m in metrics:
    waits.extend(w / PS_PER_MS for w in m.wait_ps.values())
  kind = bus_kind(name, op)
  n_bytes = table.operand_bytes(name) if table.has(name) else None
  n_parts = table.participants(name)
  factor = bus_factor(kind, n_parts)
  transfer_mean = sum(transfer_ms) / n
  duration_mean = sum(mean_ms) / n
  algbw = n_bytes / (transfer_mean * 1e6) if n_bytes and transfer_mean else None
  busbw_mean = (
      n_bytes * factor / (duration_mean * 1e6)
      if n_bytes and duration_mean
      else None
  )
  return {
      "algbw_gbps": algbw,
      "avg_wait_ms": sum(waits) / len(waits),
      "busbw_mean_duration_gbps": busbw_mean,
      "busbw_transfer_gbps": algbw * factor if algbw is not None else None,
      "bytes": n_bytes,
      "end_skew_ms": {"max": max(end_skew), "p50": _median_or_none(end_skew)},
      "instances": n,
      "instruction_name": name,
      "kind": kind,
      "mean_duration_ms": duration_mean,
      "participants": n_parts,
      "point_to_point": kind == "collective-permute",
      "start_skew_ms": {
          "max": max(start_skew),
          "p50": _median_or_none(start_skew),
      },
      "transfer_ms": sum(transfer_ms),
      "transfer_ms_mean": transfer_mean,
  }


def rank_offsets_ps(
    instance_starts: Sequence[Mapping[str, int]],
) -> dict[str, float]:
  """Returns the constant start offset of each rank.

  A rank that starts every collective the same amount late, whatever the work
  between collectives, shows a clock offset rather than slow work.

  Args:
    instance_starts: Per matched instance, rank -> start in ps.

  Returns:
    Rank -> median of (start - instance mean start) in ps.
  """
  deviations: dict[str, list[float]] = collections.defaultdict(list)
  for starts in instance_starts:
    mean = sum(starts.values()) / len(starts)
    for rank, start in starts.items():
      deviations[rank].append(start - mean)
  return {r: statistics.median(v) for r, v in deviations.items()}


def _corrected_wait_ms(
    instance_starts: Sequence[Mapping[str, int]],
    offsets: Mapping[str, float],
) -> dict[str, float]:
  """Total wait per rank after each rank's constant offset is removed."""
  out: dict[str, float] = collections.defaultdict(float)
  for starts in instance_starts:
    shifted = {r: s - offsets[r] for r, s in starts.items()}
    latest = max(shifted.values())
    for rank, start in shifted.items():
      out[rank] += (latest - start) / PS_PER_MS
  return dict(out)


def _straggler(
    per_rank: Mapping[str, _PerRank],
    instance_starts: Sequence[Mapping[str, int]],
    n_windows: int,
    mean_window_ms: float,
) -> Json:
  """Returns the straggler rank (least total wait) and its gap verdict."""
  ordered = sorted(
      per_rank.items(), key=lambda kv: (kv[1].total_wait_ms, kv[0])
  )
  gap = ordered[-1][1].total_wait_ms - ordered[0][1].total_wait_ms
  offsets = rank_offsets_ps(instance_starts)
  corrected = _corrected_wait_ms(instance_starts, offsets)
  corrected_gap = max(corrected.values()) - min(corrected.values())
  threshold = max(
      STRAGGLER_SHARE_OF_WINDOW * mean_window_ms, STRAGGLER_FLOOR_MS
  )
  per_window = corrected_gap / n_windows if n_windows else 0.0
  return {
      "rank_offset_spread_ms": (
          (max(offsets.values()) - min(offsets.values())) / PS_PER_MS
      ),
      "straggler_rank": ordered[0][0],
      "straggler_threshold_ms": threshold,
      "straggler_verdict": (
          "straggler_detected"
          if per_window >= threshold
          else "gap_below_threshold"
      ),
      "wait_gap_per_window_ms": gap / n_windows if n_windows else 0.0,
      "wait_gap_per_window_offset_corrected_ms": per_window,
  }


def _summary(rows: Sequence[Json], matched: _Matched) -> Json:
  """Returns the top start-skew instruction and the median instance skew."""
  candidates = [
      (r["start_skew_ms"]["max"], r["instruction_name"])
      for r in rows
      if not r["point_to_point"]
  ]
  out: Json = {
      "top_by_start_skew": max(candidates)[1] if candidates else None,
  }
  all_skews = []
  for row in rows:
    if not row["point_to_point"]:
      all_skews.extend(
          m.start_skew_ps / PS_PER_MS
          for m in matched.by_name[row["instruction_name"]]
      )
  if all_skews:
    out["median_instance_start_skew_ms"] = statistics.median(all_skews)
  return out


def _per_host(
    ranks: Mapping[str, DevicePlane], per_rank: Mapping[str, _PerRank]
) -> dict[str, float]:
  """Returns host -> mean total wait of its ranks."""
  hosts: dict[str, list[float]] = collections.defaultdict(list)
  for key, plane in ranks.items():
    hosts[plane.host].append(per_rank[key].total_wait_ms)
  return {h: sum(v) / len(v) for h, v in sorted(hosts.items())}


def _null_skew_fields(
    out: Json, rows: Sequence[Json], per_rank: Json, reason: str
) -> None:
  """Sets every wait, skew and straggler field to null, with the reason."""
  nulls = {}
  for row in rows:
    for field in _SKEW_FIELDS:
      row[field] = None
  for rank in per_rank.values():
    for field in ("total_wait_ms", "times_arrived_first", "times_arrived_last"):
      rank[field] = None
  for field in _SKEW_SUMMARY_FIELDS:
    if field in out:
      out[field] = None
      nulls[field] = reason
  nulls["collectives[].skew"] = reason
  nulls["per_rank.*.waits"] = reason
  out.setdefault("meta", {}).setdefault("null_reasons", {}).update(nulls)


# Clock skew check between trace files.

_Collectives = list[tuple[str, int, int]]
_Runs = dict[str, list[tuple[int, int]]]


def is_clock_skew_collective(event_name: str) -> bool:
  """Returns whether the clock skew check pairs an `XLA Ops` event.

  The name is normalized (leading '%' dropped, cut at the first space) and
  searched for a collective name, send and recv included.

  Args:
    event_name: The event name (HLO instruction text for XLA ops).
  """
  return bool(
      _CLOCK_SKEW_COLLECTIVE_RE.search(event_name.lstrip("%").split(" ", 1)[0])
  )


def _primary_plane(trace: TraceFile) -> DevicePlane | None:
  """Returns the TensorCore plane with the smallest index, or None."""
  cores = []
  for plane in trace.planes:
    match = _TPU_TENSOR_CORE_RE.match(plane.name)
    if match:
      cores.append((int(match.group(1)), plane))
  return min(cores, key=lambda c: c[0])[1] if cores else None


def _collectives_and_runs(trace: TraceFile) -> tuple[_Collectives, _Runs]:
  """Returns the collectives and program runs of the primary TensorCore.

  Times are put on the session wall basis with the plane's `wall_shift_ps`,
  the same shift as the rank events, so a file whose events carry wall-clock
  timestamps is not shifted by its start time twice.

  Args:
    trace: One trace file.

  Returns:
    (collectives as (normalized name, wall start, wall end) in time order,
    program -> [(wall start, wall end)] of its runs with duration > 0).
  """
  plane = _primary_plane(trace)
  if plane is None:
    return [], {}
  offset_ps = plane.wall_shift_ps
  colls = []
  for event in plane.clock_skew_ops:
    name = event.name.lstrip("%").split(" ", 1)[0]
    if _CLOCK_SKEW_COLLECTIVE_RE.search(name):
      start = event.start_ps + offset_ps
      colls.append((name, start, start + event.duration_ps))
  runs: _Runs = {}
  for module in plane.modules:
    if module.duration_ps <= 0:
      continue
    start = module.start_ps + offset_ps
    runs.setdefault(module.name.split("(", 1)[0], []).append(
        (start, start + module.duration_ps)
    )
  colls.sort(key=lambda c: (c[1], c[2], c[0]))
  for v in runs.values():
    v.sort()
  return colls, runs


def _run_stems(
    colls: _Collectives, starts: Sequence[int], run: tuple[int, int]
) -> dict[str, list[tuple[int, int]]]:
  """Returns name -> (start, end) of the collectives that start in `run`.

  Args:
    colls: Collectives in start order.
    starts: The start of each collective in `colls`.
    run: (start, end) of the program run.
  """
  out: dict[str, list[tuple[int, int]]] = {}
  for i in range(bisect.bisect_left(starts, run[0]), len(colls)):
    name, start, end = colls[i]
    if start >= run[1]:
      break
    out.setdefault(name, []).append((start, end))
  return out


def _matched_collectives(
    anchor: tuple[_Collectives, _Runs],
    other: tuple[_Collectives, _Runs],
    shift: int = 0,
) -> tuple[list[tuple[int, int, int, int]], int]:
  """Pairs the collectives of two files per matching program run."""
  colls_a, runs_a = anchor
  colls_b, runs_b = other
  shared = sorted(set(runs_a) & set(runs_b))
  starts_a = [c[1] for c in colls_a]
  starts_b = [c[1] for c in colls_b]
  pairs = []
  for program in shared:
    runs = runs_b[program]
    for k, run_a in enumerate(runs_a[program]):
      if not 0 <= k + shift < len(runs):
        continue
      stems_a = _run_stems(colls_a, starts_a, run_a)
      stems_b = _run_stems(colls_b, starts_b, runs[k + shift])
      for stem in sorted(set(stems_a) & set(stems_b)):
        if len(stems_a[stem]) != len(stems_b[stem]):
          continue
        for (a_start, a_end), (b_start, b_end) in zip(
            stems_a[stem], stems_b[stem]
        ):
          pairs.append((a_start, a_end, b_start, b_end))
  return pairs, len(shared)


def _median_skews(
    matched: Sequence[tuple[int, int, int, int]],
) -> tuple[float, float]:
  """Returns the median start and end offsets, other minus anchor, in ms.

  Args:
    matched: (anchor start, anchor end, other start, other end) per pair.
  """
  start = statistics.median(
      (b_start - a_start) / PS_PER_MS for a_start, _, b_start, _ in matched
  )
  end = statistics.median(
      (b_end - a_end) / PS_PER_MS for _, a_end, _, b_end in matched
  )
  return start, end


def _skew_severity(start_ms: float, end_ms: float) -> str:
  """Returns the status of a pair from its median start and end offsets.

  A real clock offset moves starts and ends alike, so the pair is healthy
  when either offset is within the floor. It is invalid only when both
  offsets are above the invalid limit in the same direction.

  Args:
    start_ms: Median start offset in ms.
    end_ms: Median end offset in ms.
  """
  if abs(start_ms) <= CLOCK_SKEW_FLOOR_MS or abs(end_ms) <= CLOCK_SKEW_FLOOR_MS:
    return CLOCK_SKEW_HEALTHY
  if (
      abs(start_ms) > CLOCK_SKEW_INVALID_MS
      and abs(end_ms) > CLOCK_SKEW_INVALID_MS
      and (start_ms > 0) == (end_ms > 0)
  ):
    return CLOCK_SKEW_INVALID
  return CLOCK_SKEW_DEGRADED


def _pair_offsets(
    anchor: tuple[_Collectives, _Runs],
    other: tuple[_Collectives, _Runs],
) -> tuple[float, float] | None:
  """Returns the median (start, end) offsets of a pair in ms, or None.

  The offsets are other minus anchor. When the runs do not line up at shift
  0, the first run shift whose offsets are both within the floor is used.

  Args:
    anchor: Collectives and runs of the anchor file.
    other: Collectives and runs of the other file.

  Returns:
    The signed offsets, or None if the pair cannot be evaluated.
  """
  matched, shared = _matched_collectives(anchor, other)
  if not anchor[1] or not other[1] or not shared:
    return None
  if len(matched) < CLOCK_SKEW_MIN_PAIRS:
    return None
  start, end = _median_skews(matched)
  if _skew_severity(start, end) == CLOCK_SKEW_HEALTHY:
    return start, end
  for shift in _RUN_SHIFTS:
    shifted, _ = _matched_collectives(anchor, other, shift)
    if len(shifted) < CLOCK_SKEW_MIN_PAIRS:
      continue
    shifted_start, shifted_end = _median_skews(shifted)
    if (
        abs(shifted_start) <= CLOCK_SKEW_FLOOR_MS
        and abs(shifted_end) <= CLOCK_SKEW_FLOOR_MS
    ):
      return shifted_start, shifted_end
  return start, end


def clock_skew_status(traces: Sequence[TraceFile]) -> str:
  """Returns the clock skew status of a session: its worst file pair.

  The anchor is the first file with primary-plane collectives; every other
  file is paired with it. Collectives pair per matching program run, and
  each pair gives the medians of the start and end offsets, other minus
  anchor. Each evaluated pair gets a status from its own offsets, and the
  session gets the worst one. A pair that cannot be evaluated adds nothing.

  Args:
    traces: The trace files of the session, in session order.

  Returns:
    `CLOCK_SKEW_HEALTHY`, `CLOCK_SKEW_DEGRADED` or `CLOCK_SKEW_INVALID`.
  """
  has_start = [
      t.profile_start_time_ns is not None and t.profile_start_time_ns > 0
      for t in traces
  ]
  data = [_collectives_and_runs(t) for t in traces]
  anchor = next((i for i, d in enumerate(data) if d[0]), None)
  if anchor is None:
    return CLOCK_SKEW_HEALTHY
  worst = CLOCK_SKEW_HEALTHY
  for i in range(len(traces)):
    if i == anchor:
      continue
    if any(has_start) and not (has_start[anchor] and has_start[i]):
      continue
    pair = _pair_offsets(data[anchor], data[i])
    if pair is None:
      continue
    status = _skew_severity(*pair)
    if _CLOCK_SKEW_RANK[status] > _CLOCK_SKEW_RANK[worst]:
      worst = status
  return worst


def rank_key(plane: DevicePlane, multi_host: bool) -> str:
  """Returns the rank key of a plane: `<host>/<plane>` on multi-host."""
  return f"{plane.host}/{plane.name}" if multi_host else plane.name


def _ranks(
    traces: Sequence[TraceFile], multi_host: bool
) -> dict[str, DevicePlane]:
  """Returns rank key -> device plane, for planes with a rank collective."""
  ranks: dict[str, DevicePlane] = {}
  for trace in traces:
    for plane in trace.planes:
      if any(is_rank_collective(e) for e in plane.ops):
        ranks[rank_key(plane, multi_host)] = plane
  return ranks


def _opcode_table(ranks: Mapping[str, DevicePlane]) -> dict[str, str]:
  """Returns instruction name -> HLO opcode (first event of the name wins)."""
  opcode_of: dict[str, str] = {}
  for plane in ranks.values():
    for event in plane.ops:
      opcode_of.setdefault(
          instruction_name(event), time_breakdown.opcode(event.name)
      )
  return opcode_of


def _mean_window_ms(windows: Mapping[str, Sequence[tuple[int, int]]]) -> float:
  """Returns the mean window length over every rank, in ms (0 without one)."""
  window_ms = []
  for v in windows.values():
    window_ms.extend((end - start) / PS_PER_MS for start, end in v)
  return sum(window_ms) / len(window_ms) if window_ms else 0.0


def _add_bytes_null_reason(out: Json, rows: Sequence[Json]) -> None:
  """Adds the null reason of the rows whose bytes are unknown, if any."""
  no_bytes = sorted(r["instruction_name"] for r in rows if r["bytes"] is None)
  if no_bytes:
    out.setdefault("meta", {}).setdefault("null_reasons", {})[
        "collectives[].bytes"
    ] = (
        f"bytes_unknown: {len(no_bytes)} instruction(s) are not in the"
        " session's HLO protos; algbw and busbw are null"
    )


def _add_per_host(
    out: Json, ranks: Mapping[str, DevicePlane], matched: _Matched
) -> None:
  """Adds the mean total wait per host and the straggler host."""
  # Point-to-point rows add no wait, so they give no host evidence.
  if not matched.instance_starts:
    return
  per_host = _per_host(ranks, matched.per_rank)
  out["per_host_mean_total_wait_ms"] = per_host
  out["straggler_host"] = min(per_host.items(), key=lambda kv: (kv[1], kv[0]))[
      0
  ]


def analyze(
    traces: Sequence[TraceFile],
    load_hlo_protos: Callable[[], Sequence[Any]],
) -> Json:
  """Returns collective wait versus transfer per instruction and per rank.

  The module docstring holds the definition.

  Args:
    traces: The trace files of the session, in session order.
    load_hlo_protos: Returns the session's `xla.HloProto` messages, in the order
      in which later modules override earlier ones. It is called only when the
      session has at least two ranks.

  Returns:
    The result, or `{"unavailable": reason}` with fewer than two ranks.
  """
  multi_host = len({t.host for t in traces}) > 1
  ranks = _ranks(traces, multi_host)
  if len(ranks) < 2:
    return {
        "unavailable": (
            f"fewer_than_two_ranks: {len(ranks)} device plane(s) have"
            " collective events"
        ),
    }
  kind, windows = _aligned_windows(ranks)
  per_rank_windows = {
      k: _rank_instances(p.ops, windows[k], p.wall_shift_ps)
      for k, p in ranks.items()
  }
  n_windows = min(len(v) for v in windows.values())
  opcode_of = _opcode_table(ranks)
  matched = _match(list(ranks), per_rank_windows, n_windows, opcode_of)
  table = collective_skew_hlo.CollectiveHloTable(load_hlo_protos(), len(ranks))
  rows = [
      _collective_row(name, metrics, table, opcode_of.get(name, ""))
      for name, metrics in matched.by_name.items()
  ]
  rows.sort(key=lambda r: (-r["transfer_ms"], r["instruction_name"]))
  per_rank = {k: dataclasses.asdict(v) for k, v in matched.per_rank.items()}
  out: Json = {
      "collectives": rows,
      "n_ranks": len(ranks),
      "n_windows": n_windows,
      "per_rank": per_rank,
      "unmatched_events": matched.unmatched,
      "window_kind": kind,
  }
  out.update(_summary(rows, matched))
  if matched.instance_starts:
    out.update(
        _straggler(
            matched.per_rank,
            matched.instance_starts,
            n_windows,
            _mean_window_ms(windows),
        )
    )
  _add_bytes_null_reason(out, rows)
  if multi_host:
    _add_per_host(out, ranks, matched)
    if clock_skew_status(traces) != CLOCK_SKEW_HEALTHY:
      _null_skew_fields(out, rows, per_rank, CLOCK_SKEW_REASON)
  return out


def _filter_error(text: str, what: str, at: int) -> ValueError:
  """Returns the error of a bad filter, in the shared filter error text."""
  where = f" at '{text[at:at + 16]}'" if at < len(text) else " at the end"
  return ValueError(
      f"Invalid --filter expression '{text}': {what}{where}. Write"
      " key:value terms joined by & (and). Keys: name, kind."
  )


def parse_row_filter(text: str) -> list[tuple[str, str]]:
  """Parses a row filter into its (key, value) terms.

  The filter is the `&` subset of the shared filter grammar: `key:value` (or
  `key=value`) terms joined by `&`. The keys are `name` (the instruction
  name) and `kind`. A value that holds `*` or `?` is a glob that must match
  the whole text; otherwise it matches exactly.

  Args:
    text: The filter.

  Returns:
    The terms, in order.

  Raises:
    ValueError: If the filter is not valid. The message names the first bad
      character or term.
  """
  terms = []
  pos = 0
  for part in text.split("&"):
    start = pos + len(part) - len(part.lstrip())
    pos += len(part) + 1
    term = part.strip()
    key_end = 0
    while key_end < len(term) and term[key_end] in _FILTER_KEY_CHARS:
      key_end += 1
    key = term[:key_end]
    if not key or len(key) == len(term) or term[len(key)] not in ":=":
      if not term:
        raise _filter_error(text, "missing term", start)
      if not key and term[0] in _FILTER_UNSUPPORTED:
        raise _filter_error(text, f"unexpected '{term[0]}'", start)
      raise _filter_error(text, f"term '{key}' has no ':' or '='", start)
    if key not in _FILTER_FIELDS:
      raise _filter_error(text, f"unknown key '{key}'", start)
    value = term[len(key) + 1 :]
    bad = next(
        (
            i
            for i, c in enumerate(value)
            if c in _FILTER_UNSUPPORTED or c.isspace()
        ),
        None,
    )
    if bad is not None:
      # Name the operator after a space, not the space (the term is stripped).
      while value[bad].isspace():
        bad += 1
      at = start + len(key) + 1 + bad
      raise _filter_error(text, f"unexpected '{value[bad]}'", at)
    if not value:
      raise _filter_error(text, f"empty value for key '{key}'", start)
    terms.append((key, value))
  return terms


def _term_matches(term: tuple[str, str], row: Json) -> bool:
  """Returns whether a row matches one filter term."""
  key, value = term
  text = str(row.get(_FILTER_FIELDS[key], ""))
  if "*" not in value and "?" not in value:
    return text == value
  return _glob_matches(value, text)


def _glob_matches(pattern: str, text: str) -> bool:
  """Returns whether `pattern` matches all of `text`.

  `*` matches any run of characters (also an empty one) and `?` matches one
  character. Every other character, `[` included, matches only itself. The
  match keeps one backtrack point (the last `*`), so it takes at most
  len(pattern) * len(text) steps and does not use a regex.

  Args:
    pattern: The glob.
    text: The text to match.

  Returns:
    Whether the glob matches the whole text.
  """
  pi = ti = 0
  star_p = -1
  star_t = 0
  while ti < len(text):
    if (
        pi < len(pattern)
        and pattern[pi] != "*"
        and (pattern[pi] in ("?", text[ti]))
    ):
      pi += 1
      ti += 1
    elif pi < len(pattern) and pattern[pi] == "*":
      star_p = pi
      pi += 1
      star_t = ti
    elif star_p >= 0:
      pi = star_p + 1
      star_t += 1
      ti = star_t
    else:
      return False
  while pi < len(pattern) and pattern[pi] == "*":
    pi += 1
  return pi == len(pattern)


def select_rows(
    result: Json,
    limit: int = DEFAULT_ROW_LIMIT,
    terms: Sequence[tuple[str, str]] = (),
) -> Json:
  """Returns `result` with its `collectives` rows filtered and cut.

  The filter applies first, then the limit, in the `transfer_ms` order of
  the rows. The summary fields read every row, so they do not change.
  `rows_total` is the number of rows that match the filter, and `truncated`
  tells whether the limit cut some of them. Both follow `collectives`.

  Args:
    result: The result of `analyze`.
    limit: The most rows to keep. 0 keeps every row.
    terms: The terms of `parse_row_filter`. A row must match all of them.

  Returns:
    The result with the kept rows. A result without rows (`unavailable`)
    does not change.
  """
  if "collectives" not in result:
    return result
  rows = [
      r
      for r in result["collectives"]
      if all(_term_matches(t, r) for t in terms)
  ]
  kept = rows if limit == 0 else rows[:limit]
  out: Json = {}
  for key, value in result.items():
    out[key] = kept if key == "collectives" else value
    if key == "collectives":
      out["rows_total"] = len(rows)
      out["truncated"] = len(kept) < len(rows)
  return out
