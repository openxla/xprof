"""Reads the trace events that the collective skew analysis needs.

The reader uses the public `ProfileData` API, so it works in open-source
builds. For each trace file it keeps:

- TPU TensorCore planes (`/device:TPU:<n>`): the collective events of the
  `XLA Ops` line, the `XLA Modules` events and the `Steps` events.
- GPU planes (`/device:GPU:<n>`): an `XLA Ops` view built from the stream
  lines (each kernel is attributed to its HLO instruction), `XLA Modules` runs
  joined across the per-stream module lines, and the host step markers of the
  same file.
- The `profile_start_time` of the `Task Environment` plane, which puts the
  files of a multi-host capture on one wall-time basis.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import functools
from typing import Any

from xprof.cli.internal import collective_skew
from xprof.cli.internal import time_breakdown
from xprof.cli.internal import trace_selection

# The profile_data module has a different path in each build, so the first
# import that works is used.
# pylint: disable=g-import-not-at-top
try:
  # This import path exists only in the open-source package.
  from xprof import profile_data as profiler  # pyrefly: ignore[missing-import,missing-module-attribute]
except ImportError:
  raise
# pylint: enable=g-import-not-at-top

_TASK_ENVIRONMENT_PLANE = "Task Environment"
_PROFILE_START_TIME_STAT = "profile_start_time"
# Line timestamps within this many ns of 0 are relative to the profile start;
# such a file needs no time base correction.
_BASE0_LIMIT_NS = 1 << 50
# Module events of one invocation on several GPU streams that start within
# this gap of each other join one run.
_MAX_CROSS_STREAM_GAP_PS = 20_000_000
# A module run on a GPU plane without module lines ends at a gap this long.
_MAX_MODULE_GAP_PS = 10_000_000_000
_INT64_SIGN = 1 << 63

# Instruction name -> (canonical name, opcode), per module key.
InstructionTables = Mapping[str, Mapping[str, tuple[str, str]]]
# Instruction name -> [(sub name, sub opcode, op_name)], per module key.
CallTables = Mapping[str, Mapping[str, Sequence[tuple[str, str, str]]]]


def _ps(ns: float) -> int:
  return int(round(ns * 1000))


def _line(plane: Any, name: str) -> Any | None:
  return next((line for line in plane.lines if line.name == name), None)


def _line_events(line: Any) -> list[collective_skew.OpEvent]:
  return [
      collective_skew.OpEvent(raw.name, _ps(raw.start_ns), _ps(raw.duration_ns))
      for raw in line.events
  ]


def _stat(event: Any, name: str) -> str:
  for stat_name, value in event.stats:
    if stat_name == name:
      return value
  return ""


def _tpu_collective_ops(line: Any) -> list[collective_skew.OpEvent]:
  """Returns the collective events of a TPU `XLA Ops` line.

  Whether an event is a collective depends on its name only, except for a
  generic async op, which also depends on its `offload_type` stat.

  Args:
    line: The `XLA Ops` line.
  """
  keep_by_name: dict[str, bool] = {}
  generic_async: set[str] = set()
  out = []
  for raw in line.events:
    name = raw.name
    if name not in keep_by_name:
      op = time_breakdown.opcode(name)
      if op in time_breakdown.GENERIC_ASYNC_OPS:
        generic_async.add(name)
      keep_by_name[name] = collective_skew.is_collective_related(
          collective_skew.OpEvent(name, 0, 0)
      )
    is_generic = name in generic_async
    if not keep_by_name[name] and not is_generic:
      continue
    event = collective_skew.OpEvent(
        name,
        _ps(raw.start_ns),
        _ps(raw.duration_ns),
        offload_type=_stat(raw, "offload_type") if is_generic else "",
    )
    if not is_generic or collective_skew.is_collective_related(event):
      out.append(event)
  return out


def _clock_skew_ops(line: Any) -> list[collective_skew.OpEvent]:
  """Returns every event of an `XLA Ops` line that the clock skew check pairs.

  Args:
    line: The `XLA Ops` line.
  """
  keep_by_name: dict[str, bool] = {}
  out = []
  for raw in line.events:
    name = raw.name
    if name not in keep_by_name:
      keep_by_name[name] = collective_skew.is_clock_skew_collective(name)
    if keep_by_name[name]:
      out.append(
          collective_skew.OpEvent(name, _ps(raw.start_ns), _ps(raw.duration_ns))
      )
  return out


def instruction_tables(
    hlo_protos: Iterable[Any], program_ids: Iterable[int | None]
) -> tuple[InstructionTables, CallTables]:
  """Returns the instruction and call tables of HLO modules.

  Args:
    hlo_protos: `xla.HloProto` messages.
    program_ids: Program id of each message, or None.

  Returns:
    (module key -> instruction name -> (name, opcode), module key ->
    instruction name -> sub instructions of its called computations). Each
    module is keyed by its name and by `<name>(<program id>)`. Instruction
    names are also keyed with dots replaced by underscores, as in GPU kernel
    names. A module without a program id is keyed by its module id instead,
    when it has one.
  """
  inst_tables: dict[str, dict[str, tuple[str, str]]] = {}
  call_tables: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
  for proto, program_id in zip(hlo_protos, program_ids, strict=True):
    module = proto.hlo_module
    comp_by_id = {comp.id: comp for comp in module.computations}
    inst_map: dict[str, tuple[str, str]] = {}
    call_map: dict[str, list[tuple[str, str, str]]] = {}
    for comp in module.computations:
      for inst in comp.instructions:
        inst_map[inst.name] = (inst.name, inst.opcode)
        inst_map[inst.name.replace(".", "_")] = (inst.name, inst.opcode)
        subs = []
        for comp_id in inst.called_computation_ids:
          called = comp_by_id.get(comp_id)
          if called is None:
            continue
          for sub in called.instructions:
            subs.append((sub.name, sub.opcode, sub.metadata.op_name))
        if subs:
          call_map[inst.name] = subs
          call_map[inst.name.replace(".", "_")] = subs
    keys = [module.name]
    # Without a program id the module id keys the module, as `<name>(<id>)`.
    if program_id is None and getattr(module, "id", 0):
      program_id = module.id
    if program_id is not None:
      keys.append(f"{module.name}({program_id})")
    for key in keys:
      inst_tables[key] = inst_map
      call_tables[key] = call_map
  return inst_tables, call_tables


def _gpu_stream_lines(plane: Any) -> list[Any]:
  """Returns the kernel lines of a GPU plane (stream lines, else fallbacks)."""
  lines = [line for line in plane.lines if line.name.startswith("Stream #")]
  if not lines:
    lines = [
        line
        for line in plane.lines
        if any(k in line.name for k in ("Compute", "Memcpy", "Memset"))
    ]
  if not lines:
    lines = [
        line
        for line in plane.lines
        if line.name.startswith(time_breakdown.XLA_OPS_LINE)
    ]
  return lines


def _resolve_kernel(
    kernel: str,
    stats: Mapping[str, str],
    inst_tables: InstructionTables,
    call_tables: CallTables,
) -> tuple[str, str]:
  """Returns (instruction name or '', opcode) of a GPU kernel event.

  The kernel name is looked up in its module first. Else, when `hlo_op` names
  a call-like instruction, its called computation must hold exactly one
  instruction that matches the kernel name or the `tf_op` stat. Else the
  `hlo_op` instruction is used, unless the module does not hold it.

  Args:
    kernel: The kernel name.
    stats: The event stats.
    inst_tables: Instruction tables of the session.
    call_tables: Call tables of the session.
  """
  hlo_op = stats.get("hlo_op", "")
  module = stats.get("hlo_module", "")
  program_id = stats.get("program_id", "")
  key = f"{module}({program_id})" if module and program_id else module
  # Both tables come from the same module: the keyed one when it exists.
  table_key = key if key in inst_tables else module
  inst_map = inst_tables.get(table_key) or {}
  call_map = call_tables.get(table_key) or {}
  if inst_map and kernel in inst_map:
    return inst_map[kernel]
  if not hlo_op:
    return "", ""
  subs = call_map.get(hlo_op) or call_map.get(hlo_op.replace(".", "_")) or []
  if subs:
    tf_op = stats.get("tf_op", "")
    tf_op = tf_op.removeprefix("XlaModule:").strip()
    matches = []
    for sub_name, sub_opcode, sub_op_name in subs:
      if (
          kernel == sub_name
          or kernel.replace("_", ".") == sub_name
          or sub_name in kernel
      ):
        matches.append((sub_name, sub_opcode))
      elif (
          tf_op
          and sub_op_name
          and (sub_op_name in tf_op or tf_op in sub_op_name)
      ):
        matches.append((sub_name, sub_opcode))
    if len(matches) == 1:
      return matches[0]
  if inst_map:
    return inst_map.get(hlo_op, ("", ""))
  return hlo_op, ""


def _gpu_ops(
    plane: Any, inst_tables: InstructionTables, call_tables: CallTables
) -> list[collective_skew.OpEvent]:
  """Returns the collective events of the `XLA Ops` view of a GPU plane.

  Each stream kernel is attributed to an HLO instruction (`_resolve_kernel`).
  Its event name is `%<instruction> = <opcode>()`, so the opcode rules of TPU
  events apply. Without HLO tables a kernel can be a collective only when its
  name contains `nccl`, so other kernels are skipped before their stats are
  read.

  Args:
    plane: A GPU plane.
    inst_tables: Instruction tables of the session.
    call_tables: Call tables of the session.
  """
  out = []
  for line in _gpu_stream_lines(plane):
    transfer_line = "MemcpyH2D" in line.name or "MemcpyD2H" in line.name
    for raw in line.events:
      kernel = raw.name
      if not inst_tables and "nccl" not in kernel.lower():
        continue
      stats = dict(raw.stats)
      if transfer_line and not (stats.get("hlo_op") or stats.get("hlo_module")):
        continue
      inst, op = _resolve_kernel(kernel, stats, inst_tables, call_tables)
      if inst:
        name = f"%{inst} = {op}()" if op else f"%{inst} = ()"
      else:
        name = kernel
      event = collective_skew.OpEvent(
          name,
          _ps(raw.start_ns),
          _ps(raw.duration_ns),
          display_name=inst or kernel,
          kernel=kernel,
      )
      if collective_skew.is_collective_related(event):
        out.append(event)
  out.sort(key=lambda ev: (ev.start_ps, ev.duration_ps))
  return out


def _join_module_lines(lines: Sequence[Any]) -> list[collective_skew.OpEvent]:
  """Joins the module events of one invocation on several GPU streams.

  Same-name events on different lines that overlap, or that follow within
  20 us, join one run [min start, max end]. Events of one line never share a
  run.

  Args:
    lines: The `XLA Modules` lines of a GPU plane.

  Returns:
    The module runs in time order.
  """
  by_name: dict[str, list[tuple[collective_skew.OpEvent, int]]] = {}
  for index, line in enumerate(lines):
    for event in _line_events(line):
      by_name.setdefault(event.name, []).append((event, index))
  kept = []
  for items in by_name.values():
    items.sort(key=lambda it: (it[0].start_ps, -it[0].duration_ps, it[1]))
    # Each cluster: [representative, start, end, line indices].
    clusters: list[list[Any]] = []
    active: list[int] = []
    for event, index in items:
      active = [
          cluster
          for cluster in active
          if event.start_ps <= clusters[cluster][2] + _MAX_CROSS_STREAM_GAP_PS
      ]
      hit = _pick_cluster(clusters, active, event, index)
      if hit is None:
        active.append(len(clusters))
        clusters.append([event, event.start_ps, event.end_ps, {index}])
      else:
        clusters[hit][2] = max(clusters[hit][2], event.end_ps)
        clusters[hit][3].add(index)
    for rep, start, end, _ in clusters:
      kept.append(dataclasses.replace(rep, duration_ps=end - start))
  kept.sort(key=lambda ev: ev.start_ps)
  return kept


def _pick_cluster(
    clusters: Sequence[Sequence[Any]],
    active: Sequence[int],
    event: collective_skew.OpEvent,
    index: int,
) -> int | None:
  """Returns an overlapping, or else the closest near, active cluster."""
  best_overlap = None
  best_gap_cluster = None
  best_gap = _MAX_CROSS_STREAM_GAP_PS + 1
  for cluster in active:
    _, start, end, lines = clusters[cluster]
    if index in lines:
      continue
    if end > event.start_ps or start == event.start_ps:
      if best_overlap is None:
        best_overlap = cluster
    else:
      gap = event.start_ps - end
      if gap <= _MAX_CROSS_STREAM_GAP_PS and gap < best_gap:
        best_gap = gap
        best_gap_cluster = cluster
  return best_overlap if best_overlap is not None else best_gap_cluster


def _modules_from_kernels(plane: Any) -> list[collective_skew.OpEvent]:
  """Returns module runs of a GPU plane built from kernel module stats."""
  kernels = []
  for line in _gpu_stream_lines(plane):
    for raw in line.events:
      stats = dict(raw.stats)
      if stats.get("hlo_module"):
        kernels.append((
            _ps(raw.start_ns),
            _ps(raw.duration_ns),
            stats["hlo_module"],
            stats.get("program_id", ""),
        ))
  kernels.sort()
  runs = []
  current = None
  for start, duration, module, program_id in kernels:
    end = start + duration
    if (
        current is None
        or module != current[0]
        or start > current[3] + _MAX_MODULE_GAP_PS
    ):
      if current is not None:
        runs.append(current)
      current = [module, program_id, start, end]
    else:
      current[3] = max(current[3], end)
  if current is not None:
    runs.append(current)
  return [
      collective_skew.OpEvent(
          f"{module}({program_id})" if program_id else module,
          start,
          end - start,
      )
      for module, program_id, start, end in runs
  ]


def _gpu_modules(plane: Any) -> list[collective_skew.OpEvent]:
  lines = [
      line
      for line in plane.lines
      if line.name.startswith(time_breakdown.XLA_MODULES_LINE)
  ]
  if lines:
    return _join_module_lines(lines)
  return _modules_from_kernels(plane)


def _is_step_number(value: str) -> bool:
  """Returns whether a `step_num` stat value is a step (an integer >= 0)."""
  try:
    return int(value) >= 0
  except ValueError:
    return False


def _host_steps(planes: Sequence[Any]) -> list[collective_skew.OpEvent]:
  """Returns the host step markers of a trace file, in time order.

  Markers with no duration are skipped. A marker on more than one line (same
  name and start) is kept once.

  Args:
    planes: The planes of one trace file.

  Returns:
    The step markers sorted by start.
  """
  steps = []
  seen: set[tuple[str, int]] = set()
  for plane in planes:
    if not plane.name.startswith("/host:"):
      continue
    for line in plane.lines:
      if (
          line.name not in ("python", "Steps")
          and "step" not in line.name.lower()
      ):
        continue
      for raw in line.events:
        if raw.duration_ns <= 0:
          continue
        name = raw.name
        if not name.startswith(("Step ", "step ")) and not any(
            s == "step_num" and _is_step_number(v) for s, v in raw.stats
        ):
          continue
        start = _ps(raw.start_ns)
        if (name, start) in seen:
          continue
        seen.add((name, start))
        steps.append(collective_skew.OpEvent(name, start, _ps(raw.duration_ns)))
  steps.sort(key=lambda ev: ev.start_ps)
  return steps


def profile_start_time_ns(planes: Sequence[Any]) -> int | None:
  """Returns the `profile_start_time` of a trace file, or None if not set."""
  for plane in planes:
    if plane.name != _TASK_ENVIRONMENT_PLANE:
      continue
    for name, value in plane.stats:
      if name == _PROFILE_START_TIME_STAT:
        try:
          start = int(value)
        except ValueError:
          return None
        if start >= _INT64_SIGN:
          start -= 1 << 64
        return start if start > 0 else None
  return None


def read_planes(
    planes: Sequence[Any],
    host: str,
    tables: Callable[[], tuple[InstructionTables, CallTables]],
    step_bounds: Callable[[str], Callable[[], tuple[int, int] | None] | None],
) -> collective_skew.TraceFile:
  """Returns the trace file data of the planes of one trace file.

  Args:
    planes: The planes of the file (`ProfilePlane` or the same interface).
    host: Host label of the file.
    tables: Returns the instruction and call tables of the session (GPU
      attribution). It is called only for a GPU plane without an `XLA Ops` line.
    step_bounds: Plane name -> the plane's `DevicePlane.step_bounds`, or None
      when the plane has no step bounds.

  Returns:
    The file data. Its wall shifts are 0; `load_traces` sets them.
  """
  device_planes = []
  host_steps = None
  for plane in planes:
    name = plane.name
    clock_skew_ops = []
    if time_breakdown.is_tensor_core_plane(name):
      ops_line = _line(plane, time_breakdown.XLA_OPS_LINE)
      ops = _tpu_collective_ops(ops_line) if ops_line is not None else []
      if ops_line is not None:
        clock_skew_ops = _clock_skew_ops(ops_line)
    elif time_breakdown.is_gpu_plane(name):
      ops_line = _line(plane, time_breakdown.XLA_OPS_LINE)
      if ops_line is not None:
        ops = _tpu_collective_ops(ops_line)
      else:
        ops = _gpu_ops(plane, *tables())
    else:
      continue
    modules_line = _line(plane, time_breakdown.XLA_MODULES_LINE)
    if modules_line is not None:
      modules = _line_events(modules_line)
    elif time_breakdown.is_gpu_plane(name):
      modules = _gpu_modules(plane)
    else:
      modules = []
    steps_line = _line(plane, time_breakdown.STEPS_LINE)
    if steps_line is not None:
      steps = _line_events(steps_line)
    elif time_breakdown.is_gpu_plane(name):
      if host_steps is None:
        host_steps = _host_steps(planes)
      steps = host_steps
    else:
      steps = []
    device_planes.append(
        collective_skew.DevicePlane(
            host=host,
            name=name,
            ops=ops,
            modules=modules,
            steps=steps,
            step_bounds=step_bounds(name),
            clock_skew_ops=clock_skew_ops,
        )
    )
  return collective_skew.TraceFile(
      host=host,
      profile_start_time_ns=profile_start_time_ns(planes),
      planes=device_planes,
  )


# Per-call cache of _timed_bounds: path -> (plane -> earliest timed start,
# latest timed end).
_BoundsCache = dict[str, tuple[dict[str, int], int | None]]


def _timed_bounds(
    path: str, cache: _BoundsCache
) -> tuple[dict[str, int], int | None]:
  """Returns (plane -> earliest timed start, latest timed end) of a file.

  The file is read once per `cache`. `load_traces` makes one cache for each
  call, so a later call reads the file again and sees its current content.

  Args:
    path: The trace file.
    cache: Bounds already read in this `load_traces` call.
  """
  cached = cache.get(path)
  if cached is not None:
    return cached
  min_start: dict[str, int] = {}
  max_end = None
  with profiler.ProfileData.from_file(path) as data:
    for plane in data.planes:
      for line in plane.lines:
        for raw in line.events:
          if raw.duration_ns <= 0:
            continue
          start = _ps(raw.start_ns)
          end = start + _ps(raw.duration_ns)
          current = min_start.get(plane.name)
          if current is None or start < current:
            min_start[plane.name] = start
          if max_end is None or end > max_end:
            max_end = end
        line.close()
  cache[path] = (min_start, max_end)
  return min_start, max_end


def _file_step_bounds(
    path: str, plane_name: str, host_cpu: bool, cache: _BoundsCache
) -> tuple[int, int] | None:
  """Returns `DevicePlane.step_bounds` of a plane of a trace file."""
  min_start, max_end = _timed_bounds(path, cache)
  start = None
  if time_breakdown.is_gpu_plane(plane_name) and host_cpu:
    # A GPU plane starts on /host:CPU when that plane has a timed event.
    start = min_start.get(time_breakdown.HOST_CPU_PLANE)
  if start is None:
    start = min_start.get(plane_name)
  if start is None or max_end is None:
    return None
  return start, max_end


def _time_base_ns(
    trace: collective_skew.TraceFile, start_ns: int | None
) -> int:
  """Returns the time base of a file: 0 for profile-relative timestamps."""
  starts = []
  for plane in trace.planes:
    starts.extend(e.start_ps for e in plane.ops)
    starts.extend(e.start_ps for e in plane.modules)
  if not starts:
    return 0
  lo, hi = min(starts) // 1000, max(starts) // 1000
  if -_BASE0_LIMIT_NS <= lo and hi <= _BASE0_LIMIT_NS:
    return 0
  return start_ns if start_ns is not None else lo


def load_traces(
    paths: Sequence[str],
    hlo_protos: Sequence[Any] = (),
    program_ids: Sequence[int | None] | None = None,
    labels: Sequence[str] | None = None,
) -> list[collective_skew.TraceFile]:
  """Reads trace files into the data of the collective skew analysis.

  Args:
    paths: The `.xplane.pb` files of the session, in session order.
    hlo_protos: `xla.HloProto` messages of the session (GPU attribution).
    program_ids: Program id of each message, or None. None for the whole
      argument means no program id for any message.
    labels: The host label of each path. None labels the paths as
      `trace_selection.trace_labels` does.

  Returns:
    One `TraceFile` per path. A file's wall start is its time base, else its
    `profile_start_time`, so a file of wall-clock events needs no start
    time. Each plane's wall shift is the file's offset from the earliest wall
    start of the session, minus the file's time base. The file's
    `profile_start_time_ns` is set to its wall start, or None.
  """
  if program_ids is None:
    program_ids = [None] * len(hlo_protos)
  # Only a GPU plane without an XLA Ops line needs the HLO tables. They are
  # built at most once per call.
  tables = functools.cache(lambda: instruction_tables(hlo_protos, program_ids))
  if labels is None:
    labels = trace_selection.trace_labels(paths)
  bounds_cache: _BoundsCache = {}
  traces = []
  for label, path in zip(labels, paths, strict=True):
    with profiler.ProfileData.from_file(path) as data:
      planes = data.planes
      host_cpu = any(p.name == time_breakdown.HOST_CPU_PLANE for p in planes)
      traces.append(
          read_planes(
              planes,
              label,
              tables,
              lambda name, p=path, h=host_cpu: functools.partial(
                  _file_step_bounds, p, name, h, bounds_cache
              ),
          )
      )
  # The wall time of each file's time 0: its time base, else its start time.
  bases = [_time_base_ns(t, t.profile_start_time_ns) for t in traces]
  wall_starts = [
      max(base if base != 0 else (t.profile_start_time_ns or 0), 0)
      for t, base in zip(traces, bases)
  ]
  origin = min((w for w in wall_starts if w > 0), default=0)
  out = []
  for trace, base, wall_start in zip(traces, bases, wall_starts):
    offset_ns = wall_start - origin if wall_start > 0 and origin > 0 else 0
    shift_ps = (offset_ns - base) * 1000
    out.append(
        dataclasses.replace(
            trace,
            profile_start_time_ns=wall_start or None,
            planes=[
                dataclasses.replace(p, wall_shift_ps=shift_ps)
                for p in trace.planes
            ],
        )
    )
  return out
