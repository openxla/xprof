"""Exclusive time breakdown of each iteration window of a device core.

Every window of a core is split into five exclusive parts that add up to the
window: compute, exposed collective, exposed transfer, micro idle and macro
idle. The rule is the common timeline breakdown

  compute + (COLL - COMP) + (XFER - COMP - COLL) + idle == window,

where COMP, COLL and XFER are the merged busy intervals of the compute,
collective and transfer ops of the core. A TPU core is its TensorCore plane
(`XLA Ops` line). A GPU core is its device plane, read from its `Stream #*`
lines.

Windows are the full training steps of the core, else all its steps, else the
periods between consecutive starts of the main program (the XLA module with
the largest total time).

The module has two layers:

- Readers (`raw_planes_from_xspace`, `raw_planes_from_profile_data`) turn the
  planes of one trace file into `RawPlane`s with plain `Event`s. They keep
  only the lines this analysis reads.
- `device_planes` builds the per-core views (ops, transfers, modules, steps,
  capture bounds) from the raw planes of one trace file, and `breakdown`
  computes the result from the views of all trace files.
"""

import bisect
import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import pathlib
import re
from typing import Any, TypeAlias

PS_PER_MS = 1e9
PS_PER_NS = 1000
# An idle gap shorter than this is micro idle (dispatch and op-boundary
# overhead). A longer gap is macro idle.
MICRO_IDLE_THRESHOLD_PS = 10_000_000  # 10 us.
# The five parts must add up to the window within this relative error.
INVARIANT_REL_TOL = 1e-6

PARTS = (
    "compute_ms",
    "exposed_collective_interval_ms",
    "exposed_transfer_ms",
    "idle_micro_ms",
    "idle_macro_ms",
)
WINDOW_FIELD = "window_ms"

WINDOW_TRAINING_STEPS = "training_steps"
WINDOW_TRAINING_STEPS_ALL = "training_steps_all"
WINDOW_MAIN_PROGRAM_PERIODS = "main_program_periods"
WINDOW_NONE = "none"

XLA_OPS_LINE = "XLA Ops"
XLA_MODULES_LINE = "XLA Modules"
STEPS_LINE = "Steps"
TRANSFERS_LINE = "Transfers"
HOST_CPU_PLANE = "/host:CPU"

_TPU_PLANE_PREFIX = "/device:TPU:"
_GPU_PLANE_PREFIX = "/device:GPU:"
_HOST_PLANE_PREFIX = "/host:"
_GPU_STREAM_LINE_PREFIX = "Stream #"
_GPU_FALLBACK_LINE_KEYS = ("Compute", "Memcpy", "Memset")
_GPU_HOST_TRANSFER_KEYS = ("MemcpyH2D", "MemcpyD2H")
_HOST_STEP_LINES = frozenset({"python", STEPS_LINE})

# Opcodes that move data between the host and the device (or over DCN).
TRANSFER_OPCODES = frozenset({
    "infeed",
    "outfeed",
    "send",
    "send-done",
    "recv",
    "recv-done",
})
# Memory space annotation of host memory in an HLO layout ('{...:S(5)}').
HOST_MEMORY_SPACE = "S(5)"
# Substring of the GPU kernel names of NCCL collectives.
GPU_COLLECTIVE_KERNEL_KEY = "nccl"

SYNC_COLLECTIVES = frozenset({
    "all-reduce",
    "all-gather",
    "reduce-scatter",
    "collective-permute",
    "all-to-all",
    "collective-broadcast",
    "ragged-all-to-all",
})
ASYNC_COLLECTIVE_DONE = frozenset(f"{op}-done" for op in SYNC_COLLECTIVES)
ASYNC_COLLECTIVE_START = frozenset(f"{op}-start" for op in SYNC_COLLECTIVES)
# Generic async ops: one chain of start, updates and done that runs a wrapped
# computation.
GENERIC_ASYNC_OPS = frozenset({"async-start", "async-update", "async-done"})
OFFLOAD_COLLECTIVE = "OFFLOAD_COLLECTIVE"
# HLO opcodes whose events hold inner ops (control flow). Such an event is a
# container even when no child event lands on its line.
CONTROL_FLOW_OPCODES = frozenset({"while", "conditional", "call"})

# '%name = <shape> opcode(operands), attrs' -> opcode.
_OPCODE_RE = re.compile(r"=\s*.*?\s([a-z][a-z0-9\-]*)\((?!\d)")
# Collective leaf ops (synchronous or the async phases), matched on the
# canonical instruction name.
_COLLECTIVE_NAME_RE = re.compile(
    r"^(?:all-reduce|all-gather|reduce-scatter|all-to-all|ragged-all-to-all"
    r"|collective-permute|collective-broadcast|send|recv)"
    r"(?:-start|-done|-update)?(?:[.\-]|$)"
)
# Matched with fullmatch.
_ASYNC_START_RE = re.compile(r"([a-z0-9_\-]+)-start(\..+)?")
_ASYNC_DONE_RE = re.compile(r"([a-z0-9_\-]+)-done(\..+)?")
_CALL_START_SUFFIX = ".call-start"
_CALL_DONE_SUFFIX = ".call-done"
_ASYNC_COLLECTIVE_FAMILY_PREFIX = "async-collective"

# Plane and stat that embed the HLO protos of a capture.
HLO_METADATA_PLANE = "/host:metadata"
HLO_PROTO_STAT = "Hlo Proto"
# File name suffixes of standalone HLO proto files next to the trace files.
HLO_PROTO_SUFFIXES = (".hlo_proto.pb", ".hlo.pb")
# Module key of the empty HLO proto file written for a trace with no module.
_NO_MODULE_KEY = "NO_MODULE"
# '<module>(<program id>)' -> program id.
_PROGRAM_ID_RE = re.compile(r"\((\d+)\)$")

# Host step markers on GPU captures.
_STEP_NUM_STAT = "step_num"
_STEP_NAME_PREFIXES = ("Step ", "step ")

# Event stats this analysis reads. Readers decode only these.
STATS_READ = frozenset({
    "hlo_category",
    "hlo_module",
    "hlo_op",
    "offload_type",
    "program_id",
    _STEP_NUM_STAT,
    "tf_op",
})
_TF_OP_MODULE_PREFIX = "XlaModule:"
# Same-name module events of different GPU lines that overlap or follow within
# this gap join one module run.
_MAX_CROSS_STREAM_GAP_PS = 20_000_000
# Kernels of one module more than this apart start a new synthesized run.
_MAX_MODULE_RUN_GAP_PS = 10_000_000_000

Interval: TypeAlias = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Event:
  """One timeline event with absolute times in picoseconds.

  Attributes:
    name: Event metadata name. For TPU XLA ops it is the HLO instruction text;
      for synthesized GPU ops it is `%<instruction> = <opcode>()`.
    display_name: Event metadata display name (or the instruction name).
    start_ps: Absolute start time.
    duration_ps: Duration.
    stats: Decoded stats (only `STATS_READ`).
    kernel: Original kernel name of a GPU op.
  """

  name: str
  display_name: str
  start_ps: int
  duration_ps: int
  stats: Mapping[str, Any] = dataclasses.field(default_factory=dict)
  kernel: str = ""

  @property
  def end_ps(self) -> int:
    """Absolute end time in picoseconds."""
    return self.start_ps + self.duration_ps


def is_timed(event: Event) -> bool:
  """Whether an event has a positive duration.

  This is the rule for every loop over events, steps, modules and windows.
  The one exception is `pair_async_chains`, which pairs chain ops by name as
  the reference definition does; its spans must still end after they start.

  Args:
    event: The event.

  Returns:
    True when the event has a positive duration.
  """
  return event.duration_ps > 0


def timed(events: Iterable[Event]) -> list[Event]:
  """The events with a positive duration, in input order."""
  return [e for e in events if is_timed(e)]


@dataclasses.dataclass(frozen=True)
class RawLine:
  """The events of one kept line of a plane."""

  name: str
  events: Sequence[Event]


@dataclasses.dataclass(frozen=True)
class RawPlane:
  """One plane of a trace file, with only the lines this analysis reads.

  Attributes:
    name: Plane name.
    lines: Kept lines, in trace order.
    min_start_ps: Earliest start of a timed event (duration > 0) on any line of
      the plane, kept or not; None without timed events.
    max_end_ps: Latest end of a timed event on any line of the plane.
  """

  name: str
  lines: Sequence[RawLine]
  min_start_ps: int | None
  max_end_ps: int | None

  def line(self, name: str) -> RawLine | None:
    """The first line with this name, or None."""
    return next((l for l in self.lines if l.name == name), None)


@dataclasses.dataclass(frozen=True)
class DevicePlane:
  """The views of one device core that the breakdown reads.

  Attributes:
    name: Plane name, e.g. `/device:TPU:0`.
    is_gpu: Whether the plane is a GPU device plane.
    ops: The core's XLA op events (TPU `XLA Ops` line, or GPU kernels).
    ops_nest: Whether ops may nest (TPU, or a GPU `XLA Ops` line). GPU kernels
      of different streams never nest.
    transfers: GPU memory copies with no HLO op (empty on TPU).
    modules: XLA module runs.
    steps: Step marker events (TPU `Steps` line, or GPU host step markers).
    first_start_ps: Earliest timed event start on the plane the steps come from
      (the device plane on TPU, the host CPU plane on GPU).
    last_end_ps: Latest timed event end on the device plane.
    capture_end_ps: Latest timed event end on any plane of the trace file.
  """

  name: str
  is_gpu: bool
  ops: Sequence[Event]
  ops_nest: bool
  transfers: Sequence[Event]
  modules: Sequence[Event]
  steps: Sequence[Event]
  first_start_ps: int | None
  last_end_ps: int | None
  capture_end_ps: int | None


@dataclasses.dataclass(frozen=True)
class ClassIntervals:
  """Merged [start, end) picosecond intervals of each event class on a core.

  Attributes:
    compute: Leaf ops that are neither collectives nor transfers.
    collective: Collective ops and the start-to-done span of each paired async
      collective.
    transfer: Host-device transfer ops and GPU memory copies.
  """

  compute: Sequence[Interval]
  collective: Sequence[Interval]
  transfer: Sequence[Interval]


# ----------------------------------------------------------------------------
# Plane kinds.


def is_tensor_core_plane(name: str) -> bool:
  """TPU TensorCore planes are `/device:TPU:<n>`; SparseCores add a suffix."""
  return (
      name.startswith(_TPU_PLANE_PREFIX)
      and name[len(_TPU_PLANE_PREFIX) :].isdigit()
  )


def is_gpu_plane(name: str) -> bool:
  """GPU device planes are `/device:GPU:<n>`."""
  return (
      name.startswith(_GPU_PLANE_PREFIX)
      and name[len(_GPU_PLANE_PREFIX) :].isdigit()
  )


def _keep_line(plane_name: str, line_name: str) -> bool:
  """Whether a reader keeps the events of a line."""
  if is_tensor_core_plane(plane_name):
    return line_name in (XLA_OPS_LINE, XLA_MODULES_LINE, STEPS_LINE)
  if is_gpu_plane(plane_name):
    return (
        line_name.startswith(
            (_GPU_STREAM_LINE_PREFIX, XLA_OPS_LINE, XLA_MODULES_LINE)
        )
        or line_name in (STEPS_LINE, TRANSFERS_LINE)
        or any(k in line_name for k in _GPU_FALLBACK_LINE_KEYS)
    )
  if plane_name.startswith(_HOST_PLANE_PREFIX):
    return line_name in _HOST_STEP_LINES or "step" in line_name.lower()
  return False


# ----------------------------------------------------------------------------
# Readers.


def _proto_stat_value(stat: Any, stat_metadata: Mapping[int, Any]) -> Any:
  """Decodes one XStat proto; a ref_value resolves to its metadata name."""
  which = stat.WhichOneof("value")
  if which == "ref_value":
    meta = stat_metadata.get(stat.ref_value)
    return meta.name if meta is not None and meta.name else str(stat.ref_value)
  if which == "bytes_value":
    return f"<{len(stat.bytes_value)} bytes>"
  if which:
    return getattr(stat, which)
  return None


def _proto_stats(
    stats: Iterable[Any], stat_metadata: Mapping[int, Any]
) -> dict[str, Any]:
  out = {}
  for stat in stats:
    meta = stat_metadata.get(stat.metadata_id)
    if meta is not None and meta.name in STATS_READ:
      out[meta.name] = _proto_stat_value(stat, stat_metadata)
  return out


def _proto_event_duration_ps(event: Any) -> int:
  """The duration of one XEvent proto in picoseconds.

  The `data` oneof holds offset_ps or num_occurrences. An aggregated event
  (num_occurrences set) has no place on the timeline, so its duration is 0.

  Args:
    event: An `XEvent` proto message.

  Returns:
    0 for an aggregated event, else `event.duration_ps`.
  """
  if event.WhichOneof("data") == "num_occurrences":
    return 0
  return event.duration_ps


def raw_planes_from_xspace(xspace: Any) -> list[RawPlane]:
  """Reads the planes of one XSpace proto into `RawPlane`s.

  Args:
    xspace: An `XSpace` proto message (or an object with the same fields).

  Returns:
    One `RawPlane` per plane of the XSpace.
  """
  planes = []
  for plane in xspace.planes:
    event_metadata = plane.event_metadata
    stat_metadata = plane.stat_metadata
    meta_stats: dict[int, dict[str, Any]] = {}
    lines = []
    lo = hi = None
    for line in plane.lines:
      base = line.timestamp_ns * PS_PER_NS
      for e in line.events:
        duration = _proto_event_duration_ps(e)
        if duration > 0:
          start = base + e.offset_ps
          end = start + duration
          lo = start if lo is None or start < lo else lo
          hi = end if hi is None or end > hi else hi
      if not _keep_line(plane.name, line.name):
        continue
      events = []
      for e in line.events:
        mid = e.metadata_id
        meta = event_metadata.get(mid)
        if mid not in meta_stats:
          meta_stats[mid] = (
              _proto_stats(meta.stats, stat_metadata) if meta else {}
          )
        stats = meta_stats[mid]
        if e.stats:
          stats = {**stats, **_proto_stats(e.stats, stat_metadata)}
        name = meta.name if meta else str(mid)
        events.append(
            Event(
                name=name,
                display_name=(meta.display_name if meta else "") or "",
                start_ps=base + e.offset_ps,
                duration_ps=_proto_event_duration_ps(e),
                stats=stats,
            )
        )
      lines.append(RawLine(line.name, events))
    planes.append(RawPlane(plane.name, lines, lo, hi))
  return planes


def raw_planes_from_profile_data(planes: Iterable[Any]) -> list[RawPlane]:
  """Reads `ProfileData` planes (the OSS trace reader) into `RawPlane`s.

  `ProfileData` gives event names, float nanosecond times and event-level
  string stats only, so times are rounded to the nearest picosecond and
  metadata-level stats are not read.

  Args:
    planes: `ProfilePlane`s of one trace file.

  Returns:
    One `RawPlane` per plane.
  """
  out = []
  for plane in planes:
    lines = []
    lo = hi = None
    for line in plane.lines:
      keep = _keep_line(plane.name, line.name)
      events = []
      for e in line.events:
        start = int(round(e.start_ns * PS_PER_NS))
        duration = int(round(e.duration_ns * PS_PER_NS))
        if duration > 0:
          lo = start if lo is None or start < lo else lo
          hi = start + duration if hi is None or start + duration > hi else hi
        if keep:
          stats = {k: v for k, v in e.stats if k in STATS_READ}
          events.append(Event(e.name, e.name, start, duration, stats))
      if keep:
        lines.append(RawLine(line.name, events))
    out.append(RawPlane(plane.name, lines, lo, hi))
  return out


# ----------------------------------------------------------------------------
# HLO instruction table (GPU kernel attribution).


@dataclasses.dataclass(frozen=True)
class InstructionTable:
  """HLO instructions of each module, for GPU kernel attribution.

  Attributes:
    instructions: Module key -> {instruction name (also with '.' replaced by
      '_') -> (instruction name, opcode)}.
    called: Module key -> {instruction name -> [(name, opcode, op_name)] of the
      instructions of the computations it calls}.
  """

  instructions: Mapping[str, Mapping[str, tuple[str, str]]] = dataclasses.field(
      default_factory=dict
  )
  called: Mapping[str, Mapping[str, Sequence[tuple[str, str, str]]]] = (
      dataclasses.field(default_factory=dict)
  )


def program_id_of(key: str) -> int | None:
  """Program id in a module key such as `jit_step(123)`, or None."""
  m = _PROGRAM_ID_RE.search(key)
  return int(m.group(1)) if m else None


def embedded_hlo_blobs(xspace: Any) -> list[tuple[str, bytes]]:
  """(module key, serialized HloProto) of each HLO proto in an XSpace.

  Captures can embed the HLO protos of their modules as `Hlo Proto` stats of
  the event metadata of the `/host:metadata` plane.

  Args:
    xspace: An `XSpace` proto message (or an object with the same fields).

  Returns:
    The pairs, in trace order, at most one per module key.
  """
  out = []
  seen = set()
  for plane in xspace.planes:
    if plane.name != HLO_METADATA_PLANE:
      continue
    for meta in plane.event_metadata.values():
      for stat in meta.stats:
        stat_meta = plane.stat_metadata.get(stat.metadata_id)
        if (
            stat_meta is not None
            and stat_meta.name == HLO_PROTO_STAT
            and stat.bytes_value
            and meta.name not in seen
        ):
          seen.add(meta.name)
          out.append((meta.name, stat.bytes_value))
  return out


def standalone_hlo_blobs(paths: Sequence[str]) -> list[tuple[str, bytes]]:
  """(module key, serialized HloProto) of the HLO proto files of trace dirs.

  Args:
    paths: Local trace files. Their directories are searched for
      `*.hlo_proto.pb` and `*.hlo.pb` files.

  Returns:
    The pairs, sorted by directory and file name. Empty files and the
    placeholder file of a trace with no module (`NO_MODULE`) are skipped.
  """
  out = []
  for directory in sorted({pathlib.Path(p).parent for p in paths}):
    for f in sorted(directory.iterdir()):
      for suffix in HLO_PROTO_SUFFIXES:
        if f.is_file() and f.name.endswith(suffix):
          key = f.name[: -len(suffix)]
          if key != _NO_MODULE_KEY and f.stat().st_size > 0:
            out.append((key, f.read_bytes()))
          break
  return out


def instruction_table(
    hlo_protos: Sequence[Any], program_ids: Sequence[int | None] = ()
) -> InstructionTable:
  """Builds the instruction table of `HloProto` messages.

  Args:
    hlo_protos: `xla.HloProto` messages (or objects with the same fields).
    program_ids: Program id of each proto, aligned with `hlo_protos`, if known.

  Returns:
    The table, keyed by module name and by `<name>(<program id>)`.
  """
  instructions: dict[str, dict[str, tuple[str, str]]] = {}
  called: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
  for i, proto in enumerate(hlo_protos):
    module = proto.hlo_module
    comp_by_id = {c.id: c for c in module.computations}
    inst_map: dict[str, tuple[str, str]] = {}
    call_map: dict[str, list[tuple[str, str, str]]] = {}
    for comp in module.computations:
      for inst in comp.instructions:
        entry = (inst.name, inst.opcode)
        inst_map[inst.name] = entry
        inst_map[inst.name.replace(".", "_")] = entry
        subs = []
        for cid in inst.called_computation_ids:
          sub_comp = comp_by_id.get(cid)
          if sub_comp is None:
            continue
          for sub in sub_comp.instructions:
            subs.append((sub.name, sub.opcode, sub.metadata.op_name or ""))
        if subs:
          call_map[inst.name] = subs
          call_map[inst.name.replace(".", "_")] = subs
    keys = [module.name]
    pid = program_ids[i] if i < len(program_ids) else None
    if pid is None and module.id:
      # XLA uses the module's unique id as the program id of its runs.
      pid = module.id
    if pid is not None:
      keys.append(f"{module.name}({pid})")
    for key in keys:
      instructions[key] = inst_map
      called[key] = call_map
  return InstructionTable(instructions, called)


# ----------------------------------------------------------------------------
# Device plane views.


def _gpu_stream_lines(plane: RawPlane) -> list[RawLine]:
  lines = [l for l in plane.lines if l.name.startswith(_GPU_STREAM_LINE_PREFIX)]
  if not lines:
    lines = [
        l
        for l in plane.lines
        if any(k in l.name for k in _GPU_FALLBACK_LINE_KEYS)
    ]
  if not lines:
    lines = [l for l in plane.lines if l.name.startswith(XLA_OPS_LINE)]
  return lines


def _resolve_gpu_kernel(
    kernel: str, stats: Mapping[str, Any], table: InstructionTable
) -> tuple[str, str]:
  """(instruction name, opcode) a GPU kernel implements ('' when unknown).

  Rules, in order: a program instruction named like the kernel; for an `hlo_op`
  that calls computations, the single called instruction the kernel matches
  by name or by `tf_op`; else `hlo_op` itself (no instruction when the loaded
  module lacks it).

  Args:
    kernel: Kernel name.
    stats: Kernel stats.
    table: HLO instruction table.

  Returns:
    The instruction name and opcode.
  """
  hlo_op = stats.get("hlo_op")
  hlo_mod = str(stats.get("hlo_module") or "")
  pid = stats.get("program_id")
  prog_key = f"{hlo_mod}({pid})" if hlo_mod and pid is not None else hlo_mod
  if prog_key in table.instructions:
    key = prog_key
  elif hlo_mod in table.instructions:
    key = hlo_mod
  else:
    key = None
  inst_map = table.instructions.get(key, {}) if key is not None else {}
  call_map = table.called.get(key, {}) if key is not None else {}
  if inst_map and kernel in inst_map:
    return inst_map[kernel]
  if not hlo_op:
    return "", ""
  op = str(hlo_op)
  subs = call_map.get(op) or call_map.get(op.replace(".", "_")) or []
  if subs:
    tf_op = str(stats.get("tf_op") or "")
    if tf_op.startswith(_TF_OP_MODULE_PREFIX):
      tf_op = tf_op[len(_TF_OP_MODULE_PREFIX) :].strip()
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
    return inst_map.get(op, ("", ""))
  return op, ""


def gpu_ops(plane: RawPlane, table: InstructionTable) -> list[Event]:
  """The XLA op view of a GPU plane: its kernels, with HLO attribution.

  Kernels on the `Stream #*` lines (or the fallback lines) are named after the
  HLO instruction they implement (`%<instruction> = <opcode>()`). Memory
  copies with no HLO op or module (MemcpyH2D, MemcpyD2H) are not ops.

  Args:
    plane: A GPU device plane.
    table: HLO instruction table.

  Returns:
    Kernel events sorted by start time.
  """
  out = []
  for line in _gpu_stream_lines(plane):
    host_copy_line = any(k in line.name for k in _GPU_HOST_TRANSFER_KEYS)
    for e in timed(line.events):
      st = e.stats
      if not (st.get("hlo_op") or st.get("hlo_module")) and host_copy_line:
        continue
      inst, inst_opcode = _resolve_gpu_kernel(e.name, st, table)
      if inst:
        name = f"%{inst} = {inst_opcode}()" if inst_opcode else f"%{inst} = ()"
        display = inst
      else:
        name = display = e.name
      out.append(
          Event(name, display, e.start_ps, e.duration_ps, st, kernel=e.name)
      )
  out.sort(key=lambda ev: (ev.start_ps, ev.duration_ps))
  return out


def gpu_transfers(plane: RawPlane) -> list[Event]:
  """Memory copies with no HLO op or module on a GPU plane's stream lines."""
  out = []
  for line in _gpu_stream_lines(plane):
    if not any(k in line.name for k in _GPU_HOST_TRANSFER_KEYS):
      continue
    for e in timed(line.events):
      if e.stats.get("hlo_op") or e.stats.get("hlo_module"):
        continue
      out.append(
          Event(
              e.name,
              e.display_name or e.name,
              e.start_ps,
              e.duration_ps,
              e.stats,
              kernel=e.name,
          )
      )
  out.sort(key=lambda ev: (ev.start_ps, ev.duration_ps))
  return out


@dataclasses.dataclass
class _ModuleCluster:
  """Same-name module events of disjoint GPU lines, joined into one run.

  Attributes:
    rep: The first event of the run. It gives the name and the stats.
    start_ps: Start of the run.
    end_ps: Latest end of the joined events.
    lines: Indices of the lines that have an event in the run.
  """

  rep: Event
  start_ps: int
  end_ps: int
  lines: set[int]


def _pick_module_cluster(
    clusters: Sequence[_ModuleCluster],
    active: Sequence[int],
    ev: Event,
    line_index: int,
) -> int | None:
  """An overlapping, or <= 20 us later, cluster of disjoint lines."""
  best_overlap = None
  best_gap_ci = None
  best_gap = _MAX_CROSS_STREAM_GAP_PS + 1
  for ci in active:
    cluster = clusters[ci]
    if line_index in cluster.lines:
      continue
    if cluster.end_ps > ev.start_ps or cluster.start_ps == ev.start_ps:
      if best_overlap is None:
        best_overlap = ci
    else:
      gap = ev.start_ps - cluster.end_ps
      if gap <= _MAX_CROSS_STREAM_GAP_PS and gap < best_gap:
        best_gap = gap
        best_gap_ci = ci
  return best_overlap if best_overlap is not None else best_gap_ci


def _gpu_modules_from_lines(lines: Sequence[RawLine]) -> list[Event]:
  """Joins same-name module events of several GPU lines into runs."""
  by_name: dict[str, list[tuple[Event, int]]] = collections.defaultdict(list)
  for li, line in enumerate(lines):
    for ev in timed(line.events):
      by_name[ev.name].append((ev, li))
  kept = []
  for items in by_name.values():
    items.sort(key=lambda it: (it[0].start_ps, -it[0].duration_ps, it[1]))
    clusters: list[_ModuleCluster] = []
    active: list[int] = []
    for ev, li in items:
      active = [
          ci
          for ci in active
          if ev.start_ps <= clusters[ci].end_ps + _MAX_CROSS_STREAM_GAP_PS
      ]
      hit = _pick_module_cluster(clusters, active, ev, li)
      if hit is not None:
        cluster = clusters[hit]
        cluster.end_ps = max(cluster.end_ps, ev.end_ps)
        cluster.lines.add(li)
      else:
        active.append(len(clusters))
        clusters.append(_ModuleCluster(ev, ev.start_ps, ev.end_ps, {li}))
    for cluster in clusters:
      kept.append(
          dataclasses.replace(
              cluster.rep, duration_ps=cluster.end_ps - cluster.start_ps
          )
      )
  kept.sort(key=lambda ev: ev.start_ps)
  return kept


def _gpu_modules_from_ops(ops: Sequence[Event]) -> list[Event]:
  """Synthesizes module runs from the `hlo_module` stats of GPU kernels."""
  runs = []
  cur_mod = cur_pid = None
  cur_start = cur_end = 0

  def close() -> None:
    name = f"{cur_mod}({cur_pid})" if cur_pid is not None else str(cur_mod)
    stats = {"program_id": cur_pid} if cur_pid is not None else {}
    runs.append(
        Event(name, str(cur_mod), cur_start, cur_end - cur_start, stats)
    )

  for e in timed(ops):
    mod = e.stats.get("hlo_module")
    if not mod:
      continue
    if mod != cur_mod or (
        cur_mod is not None and e.start_ps > cur_end + _MAX_MODULE_RUN_GAP_PS
    ):
      if cur_mod:
        close()
      cur_mod, cur_pid = mod, e.stats.get("program_id")
      cur_start, cur_end = e.start_ps, e.end_ps
    else:
      cur_end = max(cur_end, e.end_ps)
  if cur_mod:
    close()
  runs.sort(key=lambda ev: ev.start_ps)
  return runs


def _valid_step_num(value: Any) -> bool:
  """Whether a `step_num` stat names a step (an integer >= 0)."""
  try:
    return value is not None and int(value) >= 0
  except (TypeError, ValueError):
    return False


def _is_host_step(event: Event) -> bool:
  return _valid_step_num(
      event.stats.get(_STEP_NUM_STAT)
  ) or event.name.startswith(_STEP_NAME_PREFIXES)


def _host_steps(planes: Sequence[RawPlane]) -> list[Event]:
  """Step markers of the host planes of one trace file (GPU captures).

  Markers with no duration are dropped, and a marker with the same name and
  start as an earlier one is read once.

  Args:
    planes: Raw planes of one trace file.

  Returns:
    The step markers, in time order.
  """
  steps = []
  seen: set[tuple[str, int]] = set()
  for plane in planes:
    if not plane.name.startswith(_HOST_PLANE_PREFIX):
      continue
    for line in plane.lines:
      for e in line.events:
        if not is_timed(e) or not _is_host_step(e):
          continue
        if (e.name, e.start_ps) in seen:
          continue
        seen.add((e.name, e.start_ps))
        steps.append(
            Event(
                e.name,
                e.display_name or e.name,
                e.start_ps,
                e.duration_ps,
                e.stats,
            )
        )
  steps.sort(key=lambda ev: ev.start_ps)
  return steps


def _line_events(plane: RawPlane, name: str) -> list[Event] | None:
  line = plane.line(name)
  return list(line.events) if line is not None else None


def _gpu_device_plane(
    plane: RawPlane,
    table: InstructionTable,
    steps: list[Event],
    first_start_ps: int | None,
    capture_end_ps: int | None,
) -> DevicePlane:
  """Builds the core view of one GPU device plane.

  The ops, transfers and module runs come from the XLA lines of the plane
  when it has them. Else they are made from the kernels on its stream lines.

  Args:
    plane: A GPU device plane.
    table: HLO instruction table for GPU kernel attribution.
    steps: Step markers of the core.
    first_start_ps: Start of the capture for this core.
    capture_end_ps: End of the capture.

  Returns:
    The core view.
  """
  ops = _line_events(plane, XLA_OPS_LINE)
  ops_nest = ops is not None
  synthesized = None
  if ops is None:
    ops = synthesized = gpu_ops(plane, table)
  transfers = _line_events(plane, TRANSFERS_LINE)
  if transfers is None:
    transfers = gpu_transfers(plane)
  modules = _line_events(plane, XLA_MODULES_LINE)
  if modules is None:
    mod_lines = [l for l in plane.lines if l.name.startswith(XLA_MODULES_LINE)]
    if mod_lines:
      modules = _gpu_modules_from_lines(mod_lines)
    else:
      if synthesized is None:
        synthesized = gpu_ops(plane, table)
      modules = _gpu_modules_from_ops(synthesized)
  return DevicePlane(
      name=plane.name,
      is_gpu=True,
      ops=ops,
      ops_nest=ops_nest,
      transfers=transfers,
      modules=modules,
      steps=steps,
      first_start_ps=first_start_ps,
      last_end_ps=plane.max_end_ps,
      capture_end_ps=capture_end_ps,
  )


def device_planes(
    planes: Sequence[RawPlane], table: InstructionTable | None = None
) -> list[DevicePlane]:
  """Builds the device core views of one trace file.

  Args:
    planes: Raw planes of one trace file (device and host planes).
    table: HLO instruction table for GPU kernel attribution.

  Returns:
    One view per TPU TensorCore plane and GPU device plane, in trace order.
  """
  if table is None:
    table = InstructionTable()
  ends = [p.max_end_ps for p in planes if p.max_end_ps is not None]
  capture_end = max(ends) if ends else None
  host_cpu = next((p for p in planes if p.name == HOST_CPU_PLANE), None)
  host_start = host_cpu.min_start_ps if host_cpu is not None else None
  host_steps: list[Event] | None = None
  out = []
  for plane in planes:
    if is_tensor_core_plane(plane.name):
      out.append(
          DevicePlane(
              name=plane.name,
              is_gpu=False,
              ops=_line_events(plane, XLA_OPS_LINE) or [],
              ops_nest=True,
              transfers=[],
              modules=_line_events(plane, XLA_MODULES_LINE) or [],
              steps=_line_events(plane, STEPS_LINE) or [],
              first_start_ps=plane.min_start_ps,
              last_end_ps=plane.max_end_ps,
              capture_end_ps=capture_end,
          )
      )
    elif is_gpu_plane(plane.name):
      steps = _line_events(plane, STEPS_LINE)
      if steps is None:
        if host_steps is None:
          host_steps = _host_steps(planes)
        steps = host_steps
      first_start = host_start if host_start is not None else plane.min_start_ps
      out.append(
          _gpu_device_plane(plane, table, steps, first_start, capture_end)
      )
  return out


# ----------------------------------------------------------------------------
# HLO classification.


def opcode(instruction_text: str) -> str:
  """HLO opcode of instruction text, e.g. 'fusion'; '' if it does not parse."""
  m = _OPCODE_RE.search(instruction_text)
  return m.group(1) if m else ""


def canon_name(name: str) -> str:
  """Canonical HLO instruction name: no '%', no '= ...', no '(...)'."""
  s = name.strip()
  if "=" in s:
    s = s.split("=", 1)[0].strip()
  if "(" in s:
    s = s.split("(", 1)[0].strip()
  return s.lstrip("%")


def is_collective_name(name: str) -> bool:
  """Whether an instruction name (or text) names a collective leaf op."""
  return bool(_COLLECTIVE_NAME_RE.match(canon_name(name)))


def collective_kind(event: Event) -> str | None:
  """'sync', 'async_start', 'async_done', or None for a non-collective op.

  The parsed opcode decides first. A generic async-start, async-update or
  async-done is a collective when its stat `offload_type` is
  OFFLOAD_COLLECTIVE or its instruction name is in the collective name family.

  Args:
    event: An XLA op event.

  Returns:
    The collective kind, or None.
  """
  op = opcode(event.name)
  if op in SYNC_COLLECTIVES:
    return "sync"
  if op in ASYNC_COLLECTIVE_DONE:
    return "async_done"
  if op in ASYNC_COLLECTIVE_START:
    return "async_start"
  if op not in GENERIC_ASYNC_OPS:
    return None
  offloaded = event.stats.get("offload_type") == OFFLOAD_COLLECTIVE
  if offloaded or is_collective_name(event.name):
    return "async_done" if op == "async-done" else "async_start"
  return None


def is_transfer(event: Event) -> bool:
  """Whether an op moves data between the host and the device.

  Args:
    event: An XLA op event.

  Returns:
    True for infeed, outfeed, send and recv (and their done ops), and for an
    async copy whose instruction text names host memory (S(5)).
  """
  op = opcode(event.name)
  if op in TRANSFER_OPCODES:
    return True
  return op in ("copy-start", "copy-done") and HOST_MEMORY_SPACE in event.name


def is_gpu_collective_kernel(event: Event) -> bool:
  """Whether a GPU kernel is a collective with no HLO collective opcode."""
  return GPU_COLLECTIVE_KERNEL_KEY in (event.kernel or event.name).lower()


def _event_opcode(event: Event) -> str:
  return opcode(event.name or "") or str(event.stats.get("hlo_category") or "")


def container_indices(evts: Sequence[Event], nest: bool = True) -> set[int]:
  """Indices of the container events of one line.

  A container encloses another event or is a control-flow op.
  An event encloses another event of the line with duration > 0 that lies
  fully inside it. Events that do not nest (GPU kernels of concurrent streams)
  enclose nothing.

  Args:
    evts: Events of one line.
    nest: Whether events may nest.

  Returns:
    The container indices.
  """
  kids = [False] * len(evts)
  if nest:
    order = sorted(
        range(len(evts)), key=lambda i: (evts[i].start_ps, -evts[i].duration_ps)
    )
    # Open events that do not yet enclose another event, in start order.
    # Their ends strictly increase: an event that ends at or after a new
    # event's end encloses it, so it is marked and dropped. Ended events are
    # at the front and enclosing events at the back, which makes the scan
    # linear after the sort. Events with no duration are never pushed (they
    # contain nothing).
    open_events: collections.deque[int] = collections.deque()
    for i in order:
      e = evts[i]
      if not is_timed(e):
        continue
      start, end = e.start_ps, e.end_ps
      while open_events and evts[open_events[0]].end_ps <= start:
        open_events.popleft()
      while open_events and evts[open_events[-1]].end_ps >= end:
        kids[open_events.pop()] = True
      open_events.append(i)
  return {
      i
      for i, e in enumerate(evts)
      if kids[i] or _event_opcode(e) in CONTROL_FLOW_OPCODES
  }


def _async_chain_role(cname: str) -> tuple[str, str] | None:
  """(chain family, 'start' | 'done') of an async start or done op name."""
  if cname.endswith(_CALL_START_SUFFIX):
    return cname[: -len(_CALL_START_SUFFIX)], "start"
  if cname.endswith(_CALL_DONE_SUFFIX):
    return cname[: -len(_CALL_DONE_SUFFIX)], "done"
  m = _ASYNC_START_RE.fullmatch(cname)
  if m:
    return m.group(1) + (m.group(2) or ""), "start"
  m = _ASYNC_DONE_RE.fullmatch(cname)
  if m:
    return m.group(1) + (m.group(2) or ""), "done"
  return None


def pair_async_chains(evts: Sequence[Event]) -> list[tuple[str, Event, Event]]:
  """(family, start, done) of each paired async chain of one core.

  Each start pairs with the next unused done of the same family that starts at
  or after the start's end. All chain ops take part, also ops with no duration,
  because the reference definition of the breakdown pairs them that way; the
  caller keeps only spans that end after they start.

  Args:
    evts: XLA op events of one core.

  Returns:
    The pairs, families in sorted order.
  """
  starts: dict[str, list[Event]] = collections.defaultdict(list)
  dones: dict[str, list[Event]] = collections.defaultdict(list)
  for ev in evts:
    role = _async_chain_role(canon_name(ev.display_name or ev.name))
    if role is None:
      continue
    family, kind = role
    (starts if kind == "start" else dones)[family].append(ev)
  out = []
  for family in sorted(set(starts) & set(dones)):
    s_list = sorted(starts[family], key=lambda e: e.start_ps)
    d_list = sorted(dones[family], key=lambda e: e.start_ps)
    di = 0
    for s in s_list:
      while di < len(d_list) and d_list[di].start_ps < s.end_ps:
        di += 1
      if di >= len(d_list):
        break
      out.append((family, s, d_list[di]))
      di += 1
  return out


def _is_collective_family(family: str) -> bool:
  return is_collective_name(family) or family.startswith(
      _ASYNC_COLLECTIVE_FAMILY_PREFIX
  )


def merge(ivs: Iterable[Interval]) -> list[Interval]:
  """Merges overlapping or adjacent [start, end) intervals."""
  out: list[Interval] = []
  for s, e in sorted(ivs):
    if out and s <= out[-1][1]:
      out[-1] = (out[-1][0], max(out[-1][1], e))
    else:
      out.append((s, e))
  return out


def classify(
    evts: Sequence[Event], transfers: Sequence[Event] = (), nest: bool = True
) -> ClassIntervals:
  """Splits the ops of one core into compute, collective and transfer.

  Args:
    evts: XLA op events of one core.
    transfers: Extra transfer events (GPU memory copies with no HLO op).
    nest: Whether `evts` may nest (see `container_indices`).

  Returns:
    The merged intervals of each class. Container events count in no class.
  """
  containers = container_indices(evts, nest)
  collective = [
      (s.start_ps, d.end_ps)
      for family, s, d in pair_async_chains(evts)
      if d.end_ps > s.start_ps
      and (
          _is_collective_family(family)
          or collective_kind(s) is not None
          or collective_kind(d) is not None
      )
  ]
  compute, transfer = [], []
  for i, e in enumerate(evts):
    if not is_timed(e) or i in containers:
      continue
    iv = (e.start_ps, e.end_ps)
    if collective_kind(e) is not None or is_gpu_collective_kernel(e):
      collective.append(iv)
    elif is_transfer(e):
      transfer.append(iv)
    else:
      compute.append(iv)
  transfer.extend((e.start_ps, e.end_ps) for e in timed(transfers))
  return ClassIntervals(merge(compute), merge(collective), merge(transfer))


# ----------------------------------------------------------------------------
# Windows.


def _module_base(name: str) -> str:
  """Module name without its '(<program id>)' suffix or outer spaces."""
  return name.split("(", 1)[0].strip()


def main_program(modules: Sequence[Event]) -> str | None:
  """The module with the largest total time (ties broken by name)."""
  total: collections.Counter[str] = collections.Counter()
  for e in timed(modules):
    total[_module_base(e.name)] += e.duration_ps
  if not total:
    return None
  return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def training_steps(plane: DevicePlane) -> list[Event]:
  """Timed steps that overlap a run of the main program, in time order.

  Without any timed main-program run, every timed step is kept.

  Args:
    plane: The device core.

  Returns:
    The steps, sorted by start time.
  """
  candidates = timed(plane.steps)
  prog = main_program(plane.modules)
  if prog is None:
    return sorted(candidates, key=lambda s: s.start_ps)
  runs = sorted(
      (r.start_ps, r.end_ps)
      for r in timed(plane.modules)
      if _module_base(r.name) == prog
  )
  starts = [start for start, _ in runs]
  prefix_max_end = []
  cur = None
  for _, end in runs:
    cur = end if cur is None or end > cur else cur
    prefix_max_end.append(cur)
  steps = []
  for s in candidates:
    # A run overlaps [s.start, s.end) when run.start < s.end and run.end >
    # s.start: the latest end among runs starting before s.end decides.
    k = bisect.bisect_left(starts, s.end_ps)
    if k and prefix_max_end[k - 1] > s.start_ps:
      steps.append(s)
  return sorted(steps, key=lambda s: s.start_ps)


def full_steps(plane: DevicePlane, steps: Sequence[Event]) -> list[Event]:
  """Steps not clipped by the capture start or end.

  The first step is clipped when it starts at or before the earliest timed
  event of the plane its markers come from. The last step is clipped when it
  ends at or after the capture end of the trace file. A single step clipped at
  either end is partial.

  Args:
    plane: The device core.
    steps: Its training steps, in time order.

  Returns:
    The full steps.
  """
  if not steps or plane.first_start_ps is None:
    return []
  capture_end = plane.capture_end_ps
  if capture_end is None:
    capture_end = plane.last_end_ps
  out = []
  n = len(steps)
  for i, s in enumerate(steps):
    clipped_start = i == 0 and s.start_ps <= plane.first_start_ps
    clipped_end = (
        i == n - 1 and capture_end is not None and s.end_ps >= capture_end
    )
    if not (clipped_start or clipped_end):
      out.append(s)
  return out


def windows(plane: DevicePlane) -> tuple[str, list[Interval]]:
  """Iteration windows of a core and their kind.

  Args:
    plane: The device core.

  Returns:
    (kind, [(start_ps, end_ps)]): full training steps, else all training
    steps, else the periods between consecutive main-program run starts.
  """
  steps = training_steps(plane)
  if steps:
    full = full_steps(plane, steps)
    if full:
      return WINDOW_TRAINING_STEPS, [(s.start_ps, s.end_ps) for s in full]
    return WINDOW_TRAINING_STEPS_ALL, [(s.start_ps, s.end_ps) for s in steps]
  runs = timed(plane.modules)
  main = main_program(runs)
  if main is None:
    return WINDOW_NONE, []
  starts = sorted(ev.start_ps for ev in runs if _module_base(ev.name) == main)
  periods = [(a, b) for a, b in zip(starts, starts[1:]) if b > a]
  if not periods:
    return WINDOW_NONE, []
  return WINDOW_MAIN_PROGRAM_PERIODS, periods


# ----------------------------------------------------------------------------
# Breakdown.


def _clip(ivs: Sequence[Interval], start: int, end: int) -> list[Interval]:
  """The parts of sorted merged intervals that lie inside [start, end)."""
  out = []
  k = bisect.bisect_right(ivs, (start, start)) - 1
  for i in range(max(k, 0), len(ivs)):
    s, e = ivs[i]
    if s >= end:
      break
    cs, ce = max(s, start), min(e, end)
    if ce > cs:
      out.append((cs, ce))
  return out


def _length(ivs: Iterable[Interval]) -> int:
  return sum(e - s for s, e in ivs)


def _subtract(
    ivs: Sequence[Interval], minus: Sequence[Interval]
) -> list[Interval]:
  """Merged `ivs` minus merged `minus`."""
  out = []
  j = 0
  for s, e in ivs:
    cur = s
    while j < len(minus) and minus[j][1] <= cur:
      j += 1
    k = j
    while k < len(minus) and minus[k][0] < e:
      ms, me = minus[k]
      if ms > cur:
        out.append((cur, ms))
      cur = max(cur, me)
      k += 1
    if cur < e:
      out.append((cur, e))
  return out


def _gaps(busy: Sequence[Interval], start: int, end: int) -> list[int]:
  """Lengths of the idle gaps of [start, end) outside merged `busy`."""
  out = []
  cur = start
  for s, e in busy:
    if s > cur:
      out.append(s - cur)
    cur = max(cur, e)
  if cur < end:
    out.append(end - cur)
  return out


def window_breakdown(
    classes: ClassIntervals,
    start: int,
    end: int,
    micro_threshold_ps: int = MICRO_IDLE_THRESHOLD_PS,
) -> dict[str, float]:
  """The five exclusive parts of one window, in ms.

  Args:
    classes: Merged class intervals of the core.
    start: Window start in ps.
    end: Window end in ps.
    micro_threshold_ps: Idle gaps shorter than this are micro idle.

  Returns:
    compute_ms, exposed_collective_interval_ms, exposed_transfer_ms,
    idle_micro_ms, idle_macro_ms and window_ms.
  """
  if end <= start:
    return dict.fromkeys((*PARTS, WINDOW_FIELD), 0.0)
  comp = _clip(classes.compute, start, end)
  coll = _clip(classes.collective, start, end)
  xfer = _clip(classes.transfer, start, end)
  exposed_coll = _subtract(coll, comp)
  exposed_xfer = _subtract(_subtract(xfer, comp), coll)
  gaps = _gaps(merge(comp + coll + xfer), start, end)
  micro = sum(g for g in gaps if g < micro_threshold_ps)
  macro = sum(g for g in gaps if g >= micro_threshold_ps)
  return {
      "compute_ms": _length(comp) / PS_PER_MS,
      "exposed_collective_interval_ms": _length(exposed_coll) / PS_PER_MS,
      "exposed_transfer_ms": _length(exposed_xfer) / PS_PER_MS,
      "idle_micro_ms": micro / PS_PER_MS,
      "idle_macro_ms": macro / PS_PER_MS,
      WINDOW_FIELD: (end - start) / PS_PER_MS,
  }


def invariant_rel_error(parts: Mapping[str, float]) -> float:
  """|sum of the five parts - window| / window (0 for an empty window)."""
  window = parts[WINDOW_FIELD]
  if window <= 0:
    return 0.0
  return abs(sum(parts[k] for k in PARTS) - window) / window


def core_breakdown(plane: DevicePlane) -> dict[str, Any] | None:
  """Mean per-window breakdown of one core, or None without windows."""
  kind, wins = windows(plane)
  if not wins:
    return None
  classes = classify(plane.ops, plane.transfers, plane.ops_nest)
  rows = [window_breakdown(classes, s, e) for s, e in wins]
  n = len(rows)
  return {
      "max_invariant_rel_error": max(invariant_rel_error(r) for r in rows),
      "n_windows": n,
      "per_window_ms": {
          k: sum(r[k] for r in rows) / n for k in (*PARTS, WINDOW_FIELD)
      },
      "window_kind": kind,
  }


def core_key(host: str, plane: str, multi_host: bool) -> str:
  """'<host>/<plane>' for multi-host captures, else the plane name."""
  return f"{host}/{plane}" if multi_host else plane


def breakdown(
    hosts: Sequence[tuple[str, Sequence[DevicePlane]]],
) -> dict[str, Any]:
  """Exclusive time breakdown per core and iteration window.

  Args:
    hosts: (host label, device planes) of each trace file.

  Returns:
    `micro_idle_threshold_us`, `per_core` (mean per-window parts of each core,
    `n_windows`, `window_kind`, `max_invariant_rel_error`) and `summary`
    (mean, max and max core of each part over cores, `idle_micro_share`,
    `max_invariant_rel_error`, `window_kinds`). Without any window, `summary`
    is None and `meta.null_reasons.summary` says why.
  """
  multi_host = len(hosts) > 1
  per_core: dict[str, Any] = {}
  for host, planes in hosts:
    for plane in planes:
      core = core_breakdown(plane)
      if core is not None:
        per_core[core_key(host, plane.name, multi_host)] = core
  if not per_core:
    return {
        "per_core": {},
        "summary": None,
        "meta": {
            "null_reasons": {
                "summary": (
                    "no_windows: no core has a training step or main-program"
                    " run period"
                )
            }
        },
    }
  summary: dict[str, Any] = {}
  for key in (*PARTS, WINDOW_FIELD):
    vals = {c: v["per_window_ms"][key] for c, v in per_core.items()}
    max_core = sorted(vals.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    summary[key] = {
        "max": vals[max_core],
        "max_core": max_core,
        "mean": sum(vals.values()) / len(vals),
    }
  idle = summary["idle_micro_ms"]["mean"] + summary["idle_macro_ms"]["mean"]
  summary["idle_micro_share"] = (
      summary["idle_micro_ms"]["mean"] / idle if idle > 0 else None
  )
  summary["max_invariant_rel_error"] = max(
      v["max_invariant_rel_error"] for v in per_core.values()
  )
  summary["window_kinds"] = sorted(
      {v["window_kind"] for v in per_core.values()}
  )
  return {
      "micro_idle_threshold_us": MICRO_IDLE_THRESHOLD_PS / 1e6,
      "per_core": per_core,
      "summary": summary,
  }


def invariant_holds(result: Mapping[str, Any]) -> bool:
  """Whether every window of a result adds up within `INVARIANT_REL_TOL`."""
  summary = result.get("summary")
  return summary is None or (
      summary["max_invariant_rel_error"] <= INVARIANT_REL_TOL
  )
