"""Step-window extraction and steady-state dispersion helpers for trace quality.

Selects positive iteration windows from a TPU or GPU XPlane and finds the
fastest fixed-length sliding window whose population CV stays strictly below
the configured limit.
"""

from __future__ import annotations

import bisect
import collections
from collections.abc import Container, Iterable, Mapping, MutableMapping, MutableSet, Sequence
import dataclasses
import itertools
import math
import statistics
from typing import Any, NamedTuple, TypedDict

from xprof.cli.internal import hlo_op_loader

STABLE_WINDOW_STEPS = 4
STABLE_WINDOW_CV_LIMIT = 0.15
STEPS_LINE_NAME = "Steps"

_CPU_HOST_PLANE_NAME = "/host:CPU"
_HOST_PLANE_PREFIX = "/host:"


class StableStepWindow(TypedDict):
  """Selected half-open slice of consecutive steps with low population CV."""

  cv: float
  end_index: int
  length: int
  mean_ms: float
  start_index: int


class TimeSpan(NamedTuple):
  """Half-open timeline interval in picoseconds.

  Attributes:
    start_ps: Interval start time in picoseconds.
    end_ps: Interval end time in picoseconds.
  """

  start_ps: int
  end_ps: int


class WindowDispersion(NamedTuple):
  """Mean duration in milliseconds and population CV of a step slice.

  Attributes:
    mean_ms: Correctly rounded arithmetic mean in milliseconds.
    cv: Population standard deviation divided by mean_ms, or 0.0 when mean_ms is
      not positive.
  """

  mean_ms: float
  cv: float


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepSeries:
  """Positive iteration window durations selected from one device plane.

  Attributes:
    source: Window basis name ('training_steps', 'training_steps_all',
      'main_program_periods', or 'none').
    core_key: Identifier of the chosen device plane. Required when durations_ms
      is non-empty, and None when no plane has a positive iteration window.
    durations_ms: Positive window durations in milliseconds, in time order.
  """

  source: str = "none"
  core_key: str | None = None
  durations_ms: tuple[float, ...] = ()

  def __post_init__(self) -> None:
    if self.durations_ms and self.core_key is None:
      raise ValueError("StepSeries with durations_ms requires core_key.")


def first_host_cpu_plane(space: Any) -> Any | None:
  """Returns the first /host:CPU plane in `space`, or None when absent."""
  return next(
      (cand for cand in space.planes if cand.name == _CPU_HOST_PLANE_NAME), None
  )


def _is_valid_step_num(stat: Any, stat_metadata: Mapping[int, Any]) -> bool:
  """Returns whether a step_num XStat encodes an integer >= 0."""
  if stat.WhichOneof("value") == "ref_value":
    ref = stat_metadata.get(stat.ref_value)
    if ref is None or not ref.name:
      return False
  value = hlo_op_loader.decode_stat_value(stat, stat_metadata)
  if value is None or isinstance(value, bool):
    return False
  if isinstance(value, float):
    return math.isfinite(value) and value >= 0.0 and value.is_integer()
  try:
    return int(value) >= 0
  except (TypeError, ValueError):
    return False


def _apply_step_num_presence(
    stats: Iterable[Any],
    step_num_ids: Container[int],
    stat_metadata: Mapping[int, Any],
    present: bool,
) -> bool:
  """Updates whether step_num is an integer >= 0, with later stats winning."""
  for stat in stats:
    if stat.metadata_id in step_num_ids:
      present = _is_valid_step_num(stat, stat_metadata)
  return present


def _host_event_meta(
    host_plane: Any,
    meta_id: int,
    step_num_ids: Container[int],
    meta_cache: MutableMapping[int, tuple[str, bool]],
) -> tuple[str, bool]:
  """Returns cached (name, has_valid_step_num) for one host event metadata."""
  cached = meta_cache.get(meta_id)
  if cached is not None:
    return cached
  meta = host_plane.event_metadata.get(meta_id)
  name = meta.name if meta is not None else ""
  has_step = _apply_step_num_presence(
      meta.stats if meta is not None else (),
      step_num_ids,
      host_plane.stat_metadata,
      False,
  )
  cached = (name, has_step)
  meta_cache[meta_id] = cached
  return cached


def _collect_host_plane_steps(
    host_plane: Any, seen: MutableSet[tuple[str, int]]
) -> list[TimeSpan]:
  """Collects unique positive step marker spans from one /host:* plane."""
  stat_metadata = host_plane.stat_metadata
  step_num_ids = {
      stat_id
      for stat_id, stat_meta in stat_metadata.items()
      if stat_meta.name == "step_num"
  }
  meta_cache: dict[int, tuple[str, bool]] = {}
  spans: list[TimeSpan] = []
  for line in host_plane.lines:
    if line.name not in ("python", STEPS_LINE_NAME) and (
        "step" not in line.name.lower()
    ):
      continue
    base_ps = line.timestamp_ns * hlo_op_loader.PS_PER_NS
    for event in line.events:
      duration_ps = hlo_op_loader.timed_duration_ps(event)
      if duration_ps <= 0:
        continue
      name, has_step = _host_event_meta(
          host_plane, event.metadata_id, step_num_ids, meta_cache
      )
      if step_num_ids:
        has_step = _apply_step_num_presence(
            event.stats, step_num_ids, stat_metadata, has_step
        )
      if not (has_step or name.startswith(("Step ", "step "))):
        continue
      start_ps = base_ps + event.offset_ps
      key = (name, start_ps)
      if key in seen:
        continue
      seen.add(key)
      spans.append(TimeSpan(start_ps, start_ps + duration_ps))
  return spans


def extract_gpu_host_steps(space: Any) -> Sequence[TimeSpan]:
  """Extracts host step marker spans for GPU planes in an XSpace.

  Keeps positive-duration markers that carry an integer step_num >= 0 or a name
  starting with 'Step ' or 'step '. Keeps only the first positive-duration span
  for each (name, start_ps) pair across /host:* planes and lines.

  Args:
    space: XSpace containing host planes to scan.

  Returns:
    Deduplicated positive step marker spans sorted by start_ps.
  """
  spans: list[TimeSpan] = []
  seen: set[tuple[str, int]] = set()
  for host_plane in space.planes:
    if host_plane.name.startswith(_HOST_PLANE_PREFIX):
      spans.extend(_collect_host_plane_steps(host_plane, seen))
  spans.sort(key=lambda span: span.start_ps)
  return spans


def _plane_timed_bounds(plane: Any) -> tuple[int | None, int | None]:
  """Returns (min_start_ps, max_end_ps) over positive timed events on a plane.

  Args:
    plane: XPlane to scan.

  Returns:
    (min_start_ps, max_end_ps), or (None, None) when the plane has no event
    with positive timed duration.
  """
  min_start: int | None = None
  max_end: int | None = None
  for line in plane.lines:
    base_ps = line.timestamp_ns * hlo_op_loader.PS_PER_NS
    for event in line.events:
      duration_ps = hlo_op_loader.timed_duration_ps(event)
      if duration_ps <= 0:
        continue
      start_ps = base_ps + event.offset_ps
      end_ps = start_ps + duration_ps
      if min_start is None or start_ps < min_start:
        min_start = start_ps
      if max_end is None or end_ps > max_end:
        max_end = end_ps
  return min_start, max_end


def space_capture_end_ps(space: Any) -> int | None:
  """Returns the latest positive-duration event end across all planes in space.

  Args:
    space: XSpace to scan.

  Returns:
    Latest end time in picoseconds, or None when no plane has a positive timed
    event.
  """
  capture_end: int | None = None
  for plane in space.planes:
    _, plane_end = _plane_timed_bounds(plane)
    if plane_end is not None and (
        capture_end is None or plane_end > capture_end
    ):
      capture_end = plane_end
  return capture_end


def _program_prefix(name: str, *, strip_name: bool) -> str:
  """Returns the module name before the first '(', optionally stripped."""
  prefix, _, _ = name.partition("(")
  return prefix.strip() if strip_name else prefix


def _pick_main_program(
    module_runs: Sequence[hlo_op_loader.OpEvent], *, strip_name: bool
) -> str | None:
  """Returns the module name with the largest positive duration, tied by name.

  Args:
    module_runs: XLA Modules spans on one device plane.
    strip_name: Whether to strip whitespace around the prefix before '('.

  Returns:
    Winning program name, or None when no run has positive duration.
  """
  duration_totals: collections.Counter[str] = collections.Counter()
  for run in module_runs:
    if run.duration_ps <= 0:
      continue
    program_key = _program_prefix(run.name, strip_name=strip_name)
    duration_totals[program_key] += run.duration_ps
  if not duration_totals:
    return None
  return min(duration_totals, key=lambda name: (-duration_totals[name], name))


def _filter_overlapping_steps(
    step_spans: Sequence[TimeSpan],
    module_runs: Sequence[hlo_op_loader.OpEvent],
) -> list[TimeSpan]:
  """Returns positive steps overlapping a positive main-program run.

  When no positive-duration module run exists, keeps every positive step.

  Args:
    step_spans: Candidate step spans from the device or host step line.
    module_runs: Events from the plane's XLA Modules line.
  """
  if not step_spans:
    return []
  main_name = _pick_main_program(module_runs, strip_name=False)
  if main_name is None:
    return sorted(
        (step for step in step_spans if step.end_ps > step.start_ps),
        key=lambda span: span.start_ps,
    )
  runs = sorted(
      (
          TimeSpan(run.start_ps, run.end_ps)
          for run in module_runs
          if run.duration_ps > 0
          and _program_prefix(run.name, strip_name=False) == main_name
      ),
      key=lambda span: span.start_ps,
  )
  run_starts = [span.start_ps for span in runs]
  prefix_max_end: list[int] = []
  for span in runs:
    if not prefix_max_end or span.end_ps > prefix_max_end[-1]:
      prefix_max_end.append(span.end_ps)
    else:
      prefix_max_end.append(prefix_max_end[-1])
  matched: list[TimeSpan] = []
  for step in step_spans:
    if step.end_ps <= step.start_ps:
      continue
    idx = bisect.bisect_left(run_starts, step.end_ps)
    if idx > 0 and prefix_max_end[idx - 1] > step.start_ps:
      matched.append(step)
  matched.sort(key=lambda span: span.start_ps)
  return matched


def _select_unclipped_steps(
    steps: Sequence[TimeSpan],
    *,
    plane: Any,
    space: Any | None,
    is_gpu: bool,
    capture_end_ps: int | None,
) -> list[TimeSpan]:
  """Returns training steps that do not touch the capture start or end.

  Args:
    steps: Non-empty training step spans sorted by start_ps.
    plane: Device plane owning the steps.
    space: Owning XSpace, or None to use only the device plane bounds.
    is_gpu: Whether plane is a GPU device plane.
    capture_end_ps: Precomputed latest event end in space, or None to compute it
      from space or plane.

  Returns:
    Unclipped step spans in time order.
  """
  plane_min_start: int | None = None
  plane_max_end: int | None = None
  if is_gpu and space is not None:
    host_cpu = first_host_cpu_plane(space)
    if host_cpu is not None:
      plane_min_start, _ = _plane_timed_bounds(host_cpu)
  if plane_min_start is None:
    plane_min_start, plane_max_end = _plane_timed_bounds(plane)
  if plane_min_start is None:
    return []
  capture_end = capture_end_ps
  if capture_end is None and space is not None:
    capture_end = space_capture_end_ps(space)
  if capture_end is None:
    capture_end = plane_max_end
  if capture_end is None:
    return []
  last_index = len(steps) - 1
  return [
      step
      for i, step in enumerate(steps)
      if not (i == 0 and step.start_ps <= plane_min_start)
      and not (i == last_index and step.end_ps >= capture_end)
  ]


def _raw_step_spans(
    plane: Any,
    *,
    space: Any | None,
    is_gpu: bool,
    host_steps: Sequence[TimeSpan] | None,
) -> Sequence[TimeSpan]:
  """Returns raw step spans from a physical Steps line or GPU host markers.

  Args:
    plane: Device plane to inspect.
    space: Owning XSpace, or None when unavailable.
    is_gpu: Whether plane is a GPU device plane.
    host_steps: Precomputed GPU host step markers, or None to extract them from
      space when needed.

  Returns:
    Raw (start_ps, end_ps) step spans.
  """
  steps_line = hlo_op_loader.first_line(plane, STEPS_LINE_NAME)
  if steps_line is not None:
    base_ps = steps_line.timestamp_ns * hlo_op_loader.PS_PER_NS
    return [
        TimeSpan(
            base_ps + event.offset_ps,
            base_ps + event.offset_ps + hlo_op_loader.timed_duration_ps(event),
        )
        for event in steps_line.events
    ]
  if not is_gpu:
    return ()
  if host_steps is not None:
    return host_steps
  return extract_gpu_host_steps(space) if space is not None else ()


def extract_plane_step_series(
    plane: Any,
    *,
    core_key: str,
    is_gpu: bool,
    module_runs: Sequence[hlo_op_loader.OpEvent],
    space: Any | None = None,
    host_steps: Sequence[TimeSpan] | None = None,
    capture_end_ps: int | None = None,
) -> StepSeries | None:
  """Extracts positive iteration window durations for one device plane.

  Uses full training steps first, then all training steps when none are full,
  and otherwise consecutive starts of positive-duration runs of the main XLA
  Modules program.

  Args:
    plane: TPU or GPU device plane.
    core_key: Core identifier recorded when this plane supplies windows.
    is_gpu: Whether plane is a GPU device plane.
    module_runs: XLA Modules spans for this plane.
    space: Owning XSpace for GPU host steps and capture bounds, or None to use
      only the device plane.
    host_steps: Precomputed GPU host step markers, or None to read from space
      when needed.
    capture_end_ps: Precomputed latest timed event end in space, or None to
      compute it when needed.

  Returns:
    StepSeries with at least one positive duration, or None when the plane has
    no positive iteration window.
  """
  raw_steps = _raw_step_spans(
      plane, space=space, is_gpu=is_gpu, host_steps=host_steps
  )
  steps = _filter_overlapping_steps(raw_steps, module_runs)
  windows: Iterable[tuple[int, int]]
  if steps:
    full = _select_unclipped_steps(
        steps,
        plane=plane,
        space=space,
        is_gpu=is_gpu,
        capture_end_ps=capture_end_ps,
    )
    if full:
      source, windows = "training_steps", full
    else:
      source, windows = "training_steps_all", steps
  else:
    main_name = _pick_main_program(module_runs, strip_name=True)
    if main_name is None:
      return None
    starts = sorted(
        run.start_ps
        for run in module_runs
        if run.duration_ps > 0
        and _program_prefix(run.name, strip_name=True) == main_name
    )
    source, windows = "main_program_periods", itertools.pairwise(starts)
  durations = tuple(
      (end_ps - start_ps) / hlo_op_loader.PS_PER_MS
      for start_ps, end_ps in windows
      if end_ps > start_ps
  )
  if not durations:
    return None
  return StepSeries(source=source, core_key=core_key, durations_ms=durations)


def compute_window_dispersion(samples_ms: Sequence[float]) -> WindowDispersion:
  """Returns the mean and population CV of a non-empty step-duration slice."""
  mean_ms = statistics.fmean(samples_ms)
  if mean_ms <= 0.0:
    return WindowDispersion(mean_ms=mean_ms, cv=0.0)
  return WindowDispersion(
      mean_ms=mean_ms, cv=statistics.pstdev(samples_ms, mu=mean_ms) / mean_ms
  )


def select_fastest_stable_window(
    step_durations_ms: Sequence[float],
    *,
    span_length: int = STABLE_WINDOW_STEPS,
    cv_limit: float = STABLE_WINDOW_CV_LIMIT,
) -> tuple[StableStepWindow | None, float | None]:
  """Selects the lowest-mean sliding step slice whose CV stays under cv_limit.

  Evaluates every stride-1 slice of length span_length with half-open indices
  [start_index, end_index). Keeps slices with population CV strictly less than
  cv_limit. Picks the lowest mean_ms and breaks ties by the earliest
  start_index.

  Args:
    step_durations_ms: Ordered positive step lengths in milliseconds.
    span_length: Number of consecutive steps in each candidate slice.
    cv_limit: Exclusive upper limit on population CV.

  Returns:
    A pair of (selected_window, min_window_cv). Both entries are None when
    span_length is below 1 or step_durations_ms is shorter than span_length.
    When no slice meets cv_limit, selected_window is None and min_window_cv
    holds the smallest observed CV.
  """
  if span_length < 1 or len(step_durations_ms) < span_length:
    return None, None
  min_window_cv: float | None = None
  chosen: StableStepWindow | None = None
  for offset in range(len(step_durations_ms) - span_length + 1):
    stop = offset + span_length
    stats = compute_window_dispersion(step_durations_ms[offset:stop])
    if min_window_cv is None or stats.cv < min_window_cv:
      min_window_cv = stats.cv
    if stats.cv < cv_limit and (
        chosen is None or stats.mean_ms < chosen["mean_ms"]
    ):
      chosen = {
          "cv": stats.cv,
          "end_index": stop,
          "length": span_length,
          "mean_ms": stats.mean_ms,
          "start_index": offset,
      }
  return chosen, min_window_cv
