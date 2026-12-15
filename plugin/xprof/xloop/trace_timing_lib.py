# Copyright 2026 The XProf Authors. All Rights Reserved.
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
"""Per-sample device execution times, read back out of an emitted trace.

Wall-clock timing around a jitted call cannot measure a microbenchmark. The
timed region spans a Python call, JAX dispatch, the driver, a host-device
round trip and a synchronisation, and on a v6e those cost ~160us in total
against ~2.5us for a 1024-cube matmul. Fitting a chain of K such matmuls gives
`160 + 2.5K` microseconds: the floor is roughly 64x the operation under test,
so a real 128x improvement shows up as 1.7x.

The device plane of the trace the harness already writes carries the number we
actually want. The accelerator timestamps each XLA module execution itself, so
a duration taken from there contains no host dispatch at all. This module reads
those durations back and hands them to the summarizer.

The reader reads the planes named `/device:TPU:<n>`, one per TensorCore. A
trace without such planes is read from its `/device:GPU:<n>` planes instead.
Other planes of a device, such as its SparseCores, are not read. Every line of
a plane whose name starts with `XLA Modules` is read and merged.

A GPU trace as the profiler writes it has no `XLA Modules` line: XProf derives
that line later, when it converts the trace. The plane holds one
`Stream #<n>(...)` line per CUDA stream, with one event per kernel, and each
kernel event carries the `hlo_module` and `program_id` of the module that
launched it. For a GPU plane without `XLA Modules` events, the reader merges
the kernels of all its stream lines in start order and makes one module
execution of each run of kernels of the same module and program. An
execution spans its first kernel start to its last kernel end, so the gaps
between its kernels count, as in the line that XProf derives. Copies and
memsets, which have no `kernel_details`, are not counted. The time that
an XLA module spends in its launch barrier between the cores (a
`barrier-cores` event on the `XLA TraceMe` line that starts with the module)
is not counted. A plane whose
`dropped_traces` stat is above zero lost trace events, so its samples could
look shorter: such a trace gives no times.

Matching is positional. `eval_jax_lib.profile` interposes
`eval_jax_lib.dummy_op` between samples, so a run of N samples appears on the
`XLA Modules` line as N module executions separated by N-1 dummies. A dummy is
a module whose name, without its program id, is exactly `jit_dummy_op`, or the
separator module that the role records. Each execution is placed relative to
the dummies of its device: one execution before the first dummy, one in each
gap between two dummies, and one after the last. A dummy that runs before the
first sample, when the trace opens early, is not counted. Executions before
the first dummy that are more than one are residual warmup: the earliest are
dropped, with a note. Two executions in one gap, or more than one after the
last dummy, mean that the module ran more than once for a sample, so the
device cannot be aligned. A trace without dummies (one sample, or a trace
written before the dummies) keeps only a leading surplus. That is
deterministic, and unlike correlating against the host-side `xloop_sample_N`
annotations it does not depend on the host and device clocks being comparable
-- on GCE those annotations land in a different plane and no common time base
is guaranteed. A known limit: without a dummy before sample 0, a sample 0 that
ran twice looks like residual warmup, and its first execution is dropped.

Only the benchmarked computation counts. A sample can run more than one XLA
module: for example, JAX can run a small `jit__multi_slice` module to move a
sharded input before the computation itself. The harness records the name of
the benchmarked module, and only that module's executions are matched to
samples. If the name is not known, the module that runs on the most devices
is used. Ties go to the module with the most executions, then to the larger
total device time.

A chip can expose more than one TensorCore, each with its own plane. When one
JAX device spans several TensorCores (megacore), the planes
`<cores_per_device * d + i>` belong to device `d` and count as one device,
timed by the slowest of its cores. Every device that holds executions of the
module is read. A computation that spans several devices is done only when its
last device is done, so the time reported for a sample is the slowest device's
time for that sample. Each device's own times are kept as well.

A device that cannot be matched to the samples is left out, and the reason is
recorded as a note in the results, so a reader can see that the reported time
does not include that device.

When several implementations are compared, `eval_jax_lib.profile_funcs` runs
the samples of each one in blocks, and each block writes a trace of its own.
Each block is aligned on its own with the number of samples it ran, and the
blocks are joined in order. If one block cannot be aligned, the role gets no
trace times at all: a missing block would move every later sample out of its
position, and sample i of one role must stay paired with sample i of the
other.

All of the above is module mode, the default. Window mode (`timing_mode` set
to "window" in the results) does not pick one module. The harness runs a
separator, a module whose name holds a random per-run nonce, on every device
of the role before each sample and once after the last one: N+1 separators
for N samples. The window between two separators is one sample, and the time
of a sample on a device is the sum of the durations of the modules that ran
in its window. Engine modules, such as the input moves above, are recorded but
not counted. Modules that are neither the role's own nor engine modules are
counted, with a note. Window mode is strict: a device with the wrong number of
separators, overlapping modules, a device set that is not the expected one, or
a sample that ran other modules than the first sample fails the role, with a
reason, and the role gets no times. It never falls back to wall clock.

Start times come from absolute nanosecond timestamps held in a double. Far
from the start of the trace's clock, such a double rounds a start by up to a
few hundred nanoseconds, so two modules that ran one after the other can get
the same start. Events are therefore ordered by start, then the short events
(those no longer than that rounding) before the long ones, then in the order
of the trace. A long event cannot come first among events with the same
rounded start, since it would overlap the next one.
"""

from __future__ import annotations

import bisect
import collections
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
import dataclasses
import functools
import itertools
import math
import os
import re
import statistics
from typing import Any, NamedTuple, TypeVar

from absl import logging

# Mirrors the C++ XPlane schema (xplane_schema.cc).
_TPU_PLANE_PREFIX = "/device:TPU:"
_GPU_PLANE_PREFIX = "/device:GPU:"
# Read in this order: the GPU planes only when no TPU plane holds modules.
_DEVICE_PLANE_PREFIXES = (_TPU_PLANE_PREFIX, _GPU_PLANE_PREFIX)
_MODULE_LINE_NAME = "XLA Modules"
_TRACE_ME_LINE_NAME = "XLA TraceMe"
_SCOPE_LINE_NAME = "Framework Name Scope"
# XLA puts the launch barriers between the cores on the `XLA TraceMe` line.
_BARRIER_EVENT_NAME = "barrier-cores"
# A launch barrier starts with its module execution. Only a `barrier-cores`
# event that starts this close to the start of a module execution is left out
# of the module time. Any other event of that name, such as one that kernel
# code adds with its own trace annotation, is module work.
_LAUNCH_BARRIER_TOLERANCE_NS = 1_000.0
# The plane stat that counts the trace events a device dropped.
_DROPPED_TRACES_STAT = "dropped_traces"
# A raw GPU plane has one line per CUDA stream, named `Stream #<n>` with an
# optional `(<event types>)` suffix (cupti_collector.cc).
_GPU_STREAM_LINE_PREFIX = "Stream #"
# The event stats of a GPU kernel that name the XLA module that launched it.
_HLO_MODULE_STAT = "hlo_module"
_PROGRAM_ID_STAT = "program_id"
# Only kernel events carry this stat; copies and memsets do not.
_KERNEL_DETAILS_STAT = "kernel_details"

# XLA names a module after the jitted callable that produced it, suffixed with
# a program id: `jit_dummy_op(3223885384320152505)`. The module-mode separator
# interposed by `eval_jax_lib.dummy_op` has exactly this base name. The worker
# also refuses a role module named like it, which the reader would take for a
# separator.
SEPARATOR_MODULE = "jit_dummy_op"

_TRACE_SUFFIX = ".xplane.pb"

_NANOSECONDS_PER_SECOND = 1e9
_MICROSECONDS_PER_SECOND = 1e6

# The values of `{role}_timing_mode` in a results payload.
TIMING_MODE_MODULE = "module"
TIMING_MODE_WINDOW = "window"
TIMING_MODES = (TIMING_MODE_MODULE, TIMING_MODE_WINDOW)

# Base-name prefixes of the modules that the frameworks themselves run between
# separators: they move or copy the inputs of a computation, so they are not
# the role's work. Window mode records them but does not count them. The
# prefix of the separators is deliberately not here: a module that looks like
# a separator but does not carry the run's nonce is counted.
DEFAULT_ENGINE_MODULE_PREFIXES = (
    # JAX: moves a sharded input before the computation that reads it.
    "jit__multi_slice",
    # JAX: copies an array to another layout or device order.
    "jit__identity_fn",
    # PyTorch on TPU: an eager copy of a tensor to the device.
    "tt_jit_to_copy",
)

# Two modules on one device overlap if one starts before the other ends by
# more than this. Start times come from absolute nanosecond timestamps held in
# a double, which rounds them by up to a few hundred nanoseconds, so a smaller
# tolerance would report rounding as overlap.
_OVERLAP_TOLERANCE_NS = 1_000.0

# The largest rounding of a start time held in a double: one unit in the last
# place of a nanosecond timestamp of the Unix epoch around 2026.
_START_ROUNDING_NS = 256.0

# The devices of a synchronized sample end their work together if their last
# ends are this close, or this fraction of the sample apart.
_SYNC_END_TOLERANCE_NS = 1_000.0
_SYNC_END_RELATIVE_TOLERANCE = 0.01

_NANOSECONDS_PER_MICROSECOND = 1e3

# A scope matcher with this prefix is a regex that must match a whole scope
# name. Any other matcher must equal the name.
SCOPE_REGEX_PREFIX = "re:"
# The status of a named-scope measurement.
SCOPE_OK = "ok"
SCOPE_NOT_FOUND = "not_found"
SCOPE_NOT_NESTED = "not_nested"
SCOPE_PARTIAL_SAMPLES = "partial_samples"
SCOPE_NOT_ON_ALL_DEVICES = "not_on_all_devices"
SCOPE_NO_SCOPE_LINE = "no_scope_line"
SCOPE_BAD_MATCHER = "bad_matcher"
# A scope that is not ok on every block or device gets the first of these.
_SCOPE_STATUS_ORDER = (
    SCOPE_BAD_MATCHER,
    SCOPE_NO_SCOPE_LINE,
    SCOPE_NOT_NESTED,
    SCOPE_PARTIAL_SAMPLES,
    SCOPE_NOT_ON_ALL_DEVICES,
    SCOPE_NOT_FOUND,
)

# The results keys that hold times or details of a role's trace, without the
# `{role}_` prefix. `_drop_trace_times` removes all of them.
_TRACE_RESULT_KEYS = (
    "trace_matched_execution_times_sec",
    "device_execution_times_sec",
    "slowest_device_execution_times_sec",
    "timing_device",
    "timing_module",
    "modules_per_sample",
    "engine_modules",
    "engine_times_sec",
    "fingerprint_times_sec",
    "window_span_sec",
    "separator_median_us",
    "scope_measurements",
)

_T = TypeVar("_T")


def module_base_name(event_name: str) -> str:
  """Returns an XLA module event name without its program id.

  Args:
    event_name: A name from the `XLA Modules` line, such as
      `jit__matmul(11694009845663015448)`.

  Returns:
    The module name, such as `jit__matmul`. A name without a trailing
    `(<digits>)` is returned unchanged.
  """
  head, separator, tail = event_name.rpartition("(")
  if separator and tail.endswith(")") and tail[:-1].isdigit():
    return head
  return event_name


def find_trace_file(trace_dir: str) -> str | None:
  """Locates the trace `eval_jax_lib.trace_context` wrote under `trace_dir`.

  Args:
    trace_dir: A role's profile directory, as returned by
      `xloop_lib.profile_dir`. The layout beneath it is
      `plugins/profile/<run>/<host>.xplane.pb`. The path of a trace file is also
      accepted, and is returned as it is.

  Returns:
    The path of the newest trace file, or None if there is none. Newest rather
    than first because a directory reused across runs accumulates one run
    subdirectory per invocation, and the current run is the one wanted. Files
    with the same modification time go to the path that sorts last, so the
    choice does not depend on the order of the directory listing.
  """
  if trace_dir and trace_dir.endswith(_TRACE_SUFFIX):
    return trace_dir if os.path.isfile(trace_dir) else None
  if not trace_dir or not os.path.isdir(trace_dir):
    return None
  candidates = []
  for root, _, files in os.walk(trace_dir):
    for name in files:
      if name.endswith(_TRACE_SUFFIX):
        candidates.append(os.path.join(root, name))
  if not candidates:
    return None
  return max(candidates, key=lambda path: (os.path.getmtime(path), path))


class _ModuleEvent(NamedTuple):
  """One event on a line of one device plane.

  Attributes:
    name: The module name, without its program id. For a scope event, the scope
      name.
    start_ns: Start time, in nanoseconds.
    duration_ns: Duration, in nanoseconds.
    order: The position of the event in the trace: its line, then its index on
      the line. It breaks ties between equal start times.
  """

  name: str
  start_ns: float
  duration_ns: float
  order: tuple[int, int] = (0, 0)

  @property
  def end_ns(self) -> float:
    """End time, in nanoseconds."""
    return self.start_ns + self.duration_ns


def _event_sort_key(event: _ModuleEvent) -> tuple[float, bool, tuple[int, int]]:
  """Orders events by start, then short before long, then trace order.

  See the module docstring: a start held in a double can be rounded to the
  start of the next event. Of two events with the same rounded start, only a
  short one can have run first.

  Args:
    event: The event.

  Returns:
    The sort key.
  """
  return (event.start_ns, event.duration_ns > _START_ROUNDING_NS, event.order)


class _CoreTrace(NamedTuple):
  """What the reader needs from the plane of one TensorCore.

  Attributes:
    events: The module executions of every `XLA Modules` line, in the order of
      `_event_sort_key`.
    barriers: The disjoint, sorted launch-barrier intervals of the plane: the
      `barrier-cores` events that start with a module execution.
    scopes: The events of the `Framework Name Scope` line, in the order of
      `_event_sort_key`. Empty unless scopes were asked for.
    has_scope_line: Whether the plane has a `Framework Name Scope` line.
    dropped_traces: The value of the plane's `dropped_traces` stat: 0 if the
      plane has none, -1 if the value cannot be read.
  """

  events: list[_ModuleEvent]
  barriers: list[tuple[float, float]]
  scopes: list[_ModuleEvent]
  has_scope_line: bool
  dropped_traces: int


def _plane_core(plane_name: str, prefix: str) -> str | None:
  """Returns the TensorCore id of a plane named `<prefix><digits>`, or None."""
  if not plane_name.startswith(prefix):
    return None
  core = plane_name[len(prefix) :]
  return core if core.isascii() and core.isdigit() else None


def _merged_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
  """Returns the union of (start, end) intervals as disjoint sorted intervals."""
  merged: list[tuple[float, float]] = []
  for start, end in sorted(intervals):
    if merged and start <= merged[-1][1]:
      merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    else:
      merged.append((start, end))
  return merged


def _overlap_ns(
    start: float, end: float, intervals: Sequence[tuple[float, float]]
) -> float:
  """Returns how long [start, end] overlaps disjoint sorted intervals."""
  if not intervals or end <= start:
    return 0.0
  total = 0.0
  # The first interval that can overlap is the last one that starts before
  # `start`, or the one after it.
  index = max(0, bisect.bisect_right(intervals, (start, math.inf)) - 1)
  # islice does not copy the tail of `intervals`.
  for low, high in itertools.islice(intervals, index, None):
    if low >= end:
      break
    total += max(0.0, min(high, end) - max(low, start))
  return total


def _busy_ns(
    event: _ModuleEvent, barriers: Sequence[tuple[float, float]]
) -> float:
  """Returns the time of `event` that is not inside a barrier, never < 0.

  At epoch-nanosecond scale, `event.end_ns` can round up past
  `start_ns + duration_ns`, so the barrier overlap can be a little longer than
  the event itself.

  Args:
    event: One module execution.
    barriers: The disjoint, sorted barrier intervals of its core.
  """
  return max(
      0.0,
      event.duration_ns - _overlap_ns(event.start_ns, event.end_ns, barriers),
  )


def _launch_barriers(
    barriers: Iterable[tuple[float, float]],
    module_starts: Sequence[float],
) -> list[tuple[float, float]]:
  """Returns the barriers that start with a module execution, merged.

  Args:
    barriers: The (start, end) intervals of the plane's `barrier-cores` events.
    module_starts: The sorted start times of the plane's module executions.

  Returns:
    The disjoint, sorted intervals of the barriers that start within
    `_LAUNCH_BARRIER_TOLERANCE_NS` of a module start.
  """
  kept = []
  for start, end in barriers:
    index = bisect.bisect_left(
        module_starts, start - _LAUNCH_BARRIER_TOLERANCE_NS
    )
    if (
        index < len(module_starts)
        and module_starts[index] <= start + _LAUNCH_BARRIER_TOLERANCE_NS
    ):
      kept.append((start, end))
  return _merged_intervals(kept)


def _dropped_traces(plane: Any) -> int:
  """Returns the plane's `dropped_traces` stat, 0 if absent, -1 if unreadable."""
  for name, value in plane.stats:
    if name == _DROPPED_TRACES_STAT:
      try:
        return int(float(value))
      except ValueError:
        return -1
  return 0


def _gpu_kernel_module_events(plane: Any) -> list[_ModuleEvent]:
  """Returns the module executions of a GPU plane, built from its kernels.

  See the module docstring. A GPU plane as the profiler writes it has no
  `XLA Modules` line. Its kernels are merged across the stream lines in start
  order, and each run of kernels of the same module and program becomes one
  execution, from its first kernel start to its last kernel end. A run ends
  where a kernel of another module or program starts, so two executions of
  one module with nothing in between are read as one; the harness interposes a
  separator between samples, which prevents that.

  Args:
    plane: A `/device:GPU:<n>` plane, as a `profile_data.ProfilePlane`.

  Returns:
    The executions, named by module without a program id, in start order.
    Their `order` is the trace position of their first kernel.
  """
  # Each kernel with the program id of its module.
  kernels: list[tuple[_ModuleEvent, str]] = []
  for line_index, line in enumerate(plane.lines):
    if not line.name.startswith(_GPU_STREAM_LINE_PREFIX):
      continue
    for index, event in enumerate(line.events):
      stats = dict(event.stats)
      module = stats.get(_HLO_MODULE_STAT)
      if not module or _KERNEL_DETAILS_STAT not in stats:
        continue
      kernel = _ModuleEvent(
          module_base_name(module),
          event.start_ns,
          event.duration_ns,
          (line_index, index),
      )
      kernels.append((kernel, stats.get(_PROGRAM_ID_STAT, "")))
  kernels.sort(key=lambda kernel: _event_sort_key(kernel[0]))
  executions: list[_ModuleEvent] = []
  run_key = None
  for kernel, program_id in kernels:
    key = (kernel.name, program_id)
    if executions and key == run_key:
      first = executions[-1]
      end = max(first.end_ns, kernel.end_ns)
      executions[-1] = first._replace(duration_ns=end - first.start_ns)
    else:
      executions.append(kernel)
      run_key = key
  return executions


def _read_cores(
    planes: Iterable[Any], with_scopes: bool = False
) -> dict[str, _CoreTrace]:
  """Returns the module executions of each TensorCore that ran any.

  Args:
    planes: The planes of a parsed trace, as `profile_data.ProfilePlane`s.
    with_scopes: Whether to read the `Framework Name Scope` lines too.

  Returns:
    The traces keyed by TensorCore id: the digits after `/device:TPU:`. A trace
    without TPU planes that hold modules is read from its `/device:GPU:`
    planes; a GPU plane without `XLA Modules` events is read from its kernels
    (`_gpu_kernel_module_events`). Only planes whose name is the prefix and an
    ASCII number are read, so other planes of a device, such as its
    SparseCores, are not. Only TensorCores with module executions are
    present.
  """
  by_prefix: dict[str, dict[str, _CoreTrace]] = {
      prefix: {} for prefix in _DEVICE_PLANE_PREFIXES
  }
  for plane in planes:
    for prefix in _DEVICE_PLANE_PREFIXES:
      core = _plane_core(plane.name, prefix)
      if core is not None:
        break
    else:
      continue
    events: list[_ModuleEvent] = []
    barriers: list[tuple[float, float]] = []
    scopes: list[_ModuleEvent] = []
    has_scope_line = False
    for line_index, line in enumerate(plane.lines):
      if line.name.startswith(_MODULE_LINE_NAME):
        events.extend(
            _ModuleEvent(
                module_base_name(event.name),
                event.start_ns,
                event.duration_ns,
                (line_index, index),
            )
            for index, event in enumerate(line.events)
        )
      elif line.name == _TRACE_ME_LINE_NAME:
        barriers.extend(
            (event.start_ns, event.start_ns + event.duration_ns)
            for event in line.events
            if event.name == _BARRIER_EVENT_NAME
        )
      elif with_scopes and line.name == _SCOPE_LINE_NAME:
        has_scope_line = True
        scopes.extend(
            _ModuleEvent(
                event.name,
                event.start_ns,
                event.duration_ns,
                (line_index, index),
            )
            for index, event in enumerate(line.events)
        )
    if not events and prefix == _GPU_PLANE_PREFIX:
      events = _gpu_kernel_module_events(plane)
    if not events:
      continue
    events.sort(key=_event_sort_key)
    by_prefix[prefix][core] = _CoreTrace(
        events=events,
        barriers=_launch_barriers(
            barriers, [event.start_ns for event in events]
        ),
        scopes=sorted(scopes, key=_event_sort_key),
        has_scope_line=has_scope_line,
        dropped_traces=_dropped_traces(plane),
    )
  for prefix in _DEVICE_PLANE_PREFIXES:
    if by_prefix[prefix]:
      return by_prefix[prefix]
  return {}


def _trace_problem(cores: Mapping[str, _CoreTrace]) -> str:
  """Returns why the module executions cannot be timed, or "" if they can.

  Args:
    cores: The traces of the TensorCores.
  """
  for core in sorted(cores, key=_device_sort_key):
    trace = cores[core]
    if trace.dropped_traces:
      count = (
          "an unreadable number of"
          if trace.dropped_traces < 0
          else str(trace.dropped_traces)
      )
      return (
          f"device {core} dropped {count} trace events, so its modules may"
          " look shorter"
      )
    for event in trace.events:
      if not (
          math.isfinite(event.start_ns) and math.isfinite(event.duration_ns)
      ):
        return (
            f"device {core} holds {event.name} with a time that is not finite"
        )
      if event.duration_ns < 0:
        return f"device {core} holds {event.name} with a negative duration"
  return ""


def _device_sort_key(device: str) -> tuple[int, int | str]:
  return (
      (0, int(device)) if device.isascii() and device.isdigit() else (1, device)
  )


def _core_device(core: str, cores_per_device: int) -> str:
  """Returns the JAX device of a TensorCore plane id."""
  if cores_per_device <= 1 or not (core.isascii() and core.isdigit()):
    return core
  return str(int(core) // cores_per_device)


def _group_cores(
    per_core: Mapping[str, Sequence[float]], cores_per_device: int
) -> dict[str, list[float]]:
  """Times each JAX device by the slowest of its TensorCores in each sample.

  Args:
    per_core: Each TensorCore's time for each sample. Every list has the same
      length.
    cores_per_device: The TensorCores of each JAX device.

  Returns:
    Each device's time for each sample, keyed by device id in the order of
    `_device_sort_key`.
  """
  by_device: dict[str, list[Sequence[float]]] = collections.defaultdict(list)
  for core in sorted(per_core, key=_device_sort_key):
    by_device[_core_device(core, cores_per_device)].append(per_core[core])
  return {
      device: [max(row) for row in zip(*by_device[device])]
      for device in sorted(by_device, key=_device_sort_key)
  }


def _slowest(
    per_device: Mapping[str, Sequence[float]],
) -> tuple[list[float], list[str]]:
  """Takes the slowest device per sample.

  Args:
    per_device: Each device's time for each sample, in the order of
      `_device_sort_key`. Not empty, and every list has the same length.

  Returns:
    The time of each sample, and the device that set it. Ties go to the device
    that sorts first.
  """
  devices = list(per_device)
  samples: list[float] = []
  setters: list[str] = []
  for row in zip(*(per_device[device] for device in devices)):
    # `max` keeps the first of equal values, so ties go to the device that
    # sorts first.
    position = max(range(len(row)), key=row.__getitem__)
    samples.append(row[position])
    setters.append(devices[position])
  return samples, setters


def _most_frequent_device(setters: Sequence[str]) -> str:
  """Returns the device that set the most samples, the lowest id on a tie."""
  counts = collections.Counter(setters)
  if not counts:
    return ""
  return min(
      counts, key=lambda device: (-counts[device], _device_sort_key(device))
  )


@dataclasses.dataclass(frozen=True)
class ScopeTiming:
  """The per-sample time of one named scope.

  Attributes:
    status: `SCOPE_OK`, or why the scope has no times.
    samples_sec: The time of each sample, in seconds: the slowest device's time.
      The time on a device is the union of the scope's events in the sample,
      without the `barrier-cores` time in them. Empty unless `status` is ok.
    per_device_sec: Each device's time for each sample, keyed by TensorCore id.
  """

  status: str
  samples_sec: list[float] = dataclasses.field(default_factory=list)
  per_device_sec: dict[str, list[float]] = dataclasses.field(
      default_factory=dict
  )

  def to_json(self) -> dict[str, Any]:
    """Returns the measurement as it is written to the results."""
    return {
        "status": self.status,
        "times_sec": list(self.samples_sec),
        "per_device_sec": {
            core: list(times) for core, times in self.per_device_sec.items()
        },
    }


@dataclasses.dataclass(frozen=True)
class _ScopeRequest:
  """The named scopes that a run asks to time.

  Attributes:
    matchers: Exact scope names, or regexes with `SCOPE_REGEX_PREFIX`.
    min_fraction: Also time every scope that runs in the samples for at least
      this fraction of the median sample time, or None not to.
  """

  matchers: tuple[str, ...] = ()
  min_fraction: float | None = None

  @property
  def wanted(self) -> bool:
    """Whether any scope is to be timed."""
    return bool(self.matchers) or self.min_fraction is not None


def _scope_matcher(matcher: str) -> Callable[[str], bool] | None:
  """Returns a predicate on scope names, or None if the regex is invalid."""
  if not matcher.startswith(SCOPE_REGEX_PREFIX):
    return lambda name: name == matcher
  try:
    pattern = re.compile(matcher[len(SCOPE_REGEX_PREFIX) :])
  except re.error:
    return None
  return lambda name: pattern.fullmatch(name) is not None


def _worst_scope_status(statuses: Iterable[str]) -> str:
  """Returns the first status of `_SCOPE_STATUS_ORDER` among `statuses`."""
  present = set(statuses)
  for status in _SCOPE_STATUS_ORDER:
    if status in present:
      return status
  return SCOPE_OK


def _time_scope(
    matches: Callable[[str], bool],
    cores: Mapping[str, _CoreTrace],
    bounds: Mapping[str, Sequence[tuple[float, float]]],
) -> ScopeTiming:
  """Times one scope in the samples of every TensorCore.

  A scope event counts in a sample if it lies inside the sample's bounds. An
  event that crosses a bound makes the scope `SCOPE_NOT_NESTED`, since part of
  it would belong to another sample. The scope must run in every sample of
  every TensorCore that is timed, or it gets no times.

  Args:
    matches: Whether a scope name is the scope.
    cores: The traces of the TensorCores, read with scopes.
    bounds: For each timed TensorCore, the (start, end) of each sample, in
      nanoseconds.

  Returns:
    The scope's times, or a status without times.
  """
  return _time_scope_events(
      {
          core: [event for event in cores[core].scopes if matches(event.name)]
          for core in bounds
      },
      cores,
      bounds,
  )


def _time_scope_events(
    events: Mapping[str, Sequence[_ModuleEvent]],
    cores: Mapping[str, _CoreTrace],
    bounds: Mapping[str, Sequence[tuple[float, float]]],
) -> ScopeTiming:
  """Times the scope events of one scope in the samples of every TensorCore.

  See `_time_scope`, which picks the events.

  Args:
    events: For each timed TensorCore, the events of the scope, in the order of
      their start, as in `_CoreTrace.scopes`.
    cores: The traces of the TensorCores, read with scopes.
    bounds: For each timed TensorCore, the (start, end) of each sample, in
      nanoseconds.

  Returns:
    The scope's times, or a status without times.
  """
  per_core: dict[str, list[float]] = {}
  statuses: list[str] = []
  for core in sorted(bounds, key=_device_sort_key):
    trace = cores[core]
    if not trace.has_scope_line:
      return ScopeTiming(SCOPE_NO_SCOPE_LINE)
    core_events = events.get(core, ())
    starts = [event.start_ns for event in core_events]
    core_bounds = bounds[core]
    # With samples in time order, an event that ends before one sample starts
    # ends before every later sample starts too, so it is never read again.
    in_order = all(
        earlier[0] <= later[0]
        for earlier, later in zip(core_bounds, core_bounds[1:])
    )
    first = 0
    times: list[float] = []
    missing = 0
    for low, high in core_bounds:
      if not in_order:
        first = 0
      while first < len(core_events) and core_events[first].end_ns <= low:
        first += 1
      intervals: list[tuple[float, float]] = []
      # Every event that starts before the sample ends: one that starts long
      # before it and crosses into it must be seen too.
      for index in range(first, bisect.bisect_left(starts, high)):
        event = core_events[index]
        if event.end_ns <= low:
          continue
        if (
            event.start_ns < low - _START_ROUNDING_NS
            or event.end_ns > high + _START_ROUNDING_NS
        ):
          return ScopeTiming(SCOPE_NOT_NESTED)
        intervals.append((event.start_ns, event.end_ns))
      if not intervals:
        missing += 1
        times.append(0.0)
        continue
      merged = _merged_intervals(intervals)
      busy = sum(end - start for start, end in merged)
      busy -= sum(
          _overlap_ns(start, end, trace.barriers) for start, end in merged
      )
      times.append(busy / _NANOSECONDS_PER_SECOND)
    if missing == len(times):
      statuses.append(SCOPE_NOT_FOUND)
    elif missing:
      statuses.append(SCOPE_PARTIAL_SAMPLES)
    else:
      per_core[core] = times
  if not per_core:
    return ScopeTiming(_worst_scope_status(statuses))
  if statuses:
    status = _worst_scope_status(statuses)
    if status == SCOPE_NOT_FOUND:
      status = SCOPE_NOT_ON_ALL_DEVICES
    return ScopeTiming(status)
  samples, _ = _slowest(per_core)
  return ScopeTiming(SCOPE_OK, samples, per_core)


def _time_scopes(
    request: _ScopeRequest,
    cores: Mapping[str, _CoreTrace],
    bounds: Mapping[str, Sequence[tuple[float, float]]],
    samples_sec: Sequence[float],
) -> tuple[dict[str, ScopeTiming], dict[str, ScopeTiming]]:
  """Times the requested scopes and discovers the others.

  Args:
    request: The scopes to time.
    cores: The traces of the TensorCores, read with scopes.
    bounds: For each timed TensorCore, the (start, end) of each sample, in
      nanoseconds.
    samples_sec: The time of each sample, for `request.min_fraction`.

  Returns:
    The requested scopes keyed by matcher, and the discovered scopes keyed by
    name: every other scope inside the samples whose median time is at least
    `request.min_fraction` of the median sample time.
  """
  requested: dict[str, ScopeTiming] = {}
  for matcher in request.matchers:
    matches = _scope_matcher(matcher)
    requested[matcher] = (
        ScopeTiming(SCOPE_BAD_MATCHER)
        if matches is None
        else _time_scope(matches, cores, bounds)
    )
  discovered: dict[str, ScopeTiming] = {}
  if request.min_fraction is None or not samples_sec:
    return requested, discovered
  # The events of each scope name, split once. A name with no event inside a
  # sample gets `SCOPE_NOT_FOUND`, so timing every name finds the same scopes
  # as timing only the names seen inside the samples.
  by_name: dict[str, dict[str, list[_ModuleEvent]]] = collections.defaultdict(
      lambda: collections.defaultdict(list)
  )
  for core in bounds:
    for event in cores[core].scopes:
      by_name[event.name][core].append(event)
  floor = request.min_fraction * statistics.median(samples_sec)
  for name in sorted(set(by_name) - set(request.matchers)):
    timing = _time_scope_events(by_name[name], cores, bounds)
    if (
        timing.status == SCOPE_OK
        and statistics.median(timing.samples_sec) >= floor
    ):
      discovered[name] = timing
  return requested, discovered


def _join_scopes(
    blocks: Sequence[Mapping[str, ScopeTiming]], keep_partial: bool
) -> dict[str, ScopeTiming]:
  """Joins the scope times of the blocks of one role, in block order.

  Args:
    blocks: The scope times of each block.
    keep_partial: Whether a scope that some block lacks is kept, with the status
      of the worst block. Otherwise it is left out.

  Returns:
    The joined scope times.
  """
  names: list[str] = []
  for block in blocks:
    names.extend(name for name in block if name not in names)
  joined: dict[str, ScopeTiming] = {}
  for name in names:
    if any(name not in block for block in blocks):
      if keep_partial:
        joined[name] = ScopeTiming(SCOPE_PARTIAL_SAMPLES)
      continue
    timings = [block[name] for block in blocks]
    statuses = [timing.status for timing in timings]
    if any(status != SCOPE_OK for status in statuses):
      joined[name] = ScopeTiming(_worst_scope_status(statuses))
      continue
    cores = set(timings[0].per_device_sec)
    if any(set(timing.per_device_sec) != cores for timing in timings):
      joined[name] = ScopeTiming(SCOPE_NOT_ON_ALL_DEVICES)
      continue
    joined[name] = ScopeTiming(
        SCOPE_OK,
        _flatten(timing.samples_sec for timing in timings),
        {
            core: _flatten(timing.per_device_sec[core] for timing in timings)
            for core in sorted(cores, key=_device_sort_key)
        },
    )
  return joined


@dataclasses.dataclass(frozen=True)
class DeviceTiming:
  """Per-sample device execution times for one role.

  Attributes:
    samples_sec: The reported time of each sample, in seconds: the slowest
      device's time for that sample.
    per_device_sec: Each device's time for each sample, keyed by JAX device id.
      Holds only the devices whose samples were used.
    timing_device: The device that set the reported time in the most samples.
      Ties go to the device with the lowest id.
    module_name: The XLA module whose executions were timed, without its program
      id.
    notes: Why a device or a module was not used, one sentence each. Empty when
      the trace matched the samples without any exclusion.
    engine_sec: For each sample, the largest time on one TensorCore of the
      engine modules (see `DEFAULT_ENGINE_MODULE_PREFIXES`) that ran for that
      sample. Module mode does not time these modules, so a role that names its
      work like one must not look faster for it.
    engine_modules: For each sample, the engine modules that ran for it on the
      timed TensorCores, with counts.
    active_cores: Every TensorCore that ran a module other than a separator,
      sorted by id.
    timed_cores: The TensorCores whose executions were timed, sorted by id.
    scopes: The requested named scopes, keyed by matcher.
    discovered_scopes: The discovered named scopes, keyed by name.
  """

  samples_sec: list[float]
  per_device_sec: dict[str, list[float]]
  timing_device: str
  module_name: str = ""
  notes: tuple[str, ...] = ()
  engine_sec: list[float] = dataclasses.field(default_factory=list)
  engine_modules: list[dict[str, int]] = dataclasses.field(default_factory=list)
  active_cores: tuple[str, ...] = ()
  timed_cores: tuple[str, ...] = ()
  scopes: dict[str, ScopeTiming] = dataclasses.field(default_factory=dict)
  discovered_scopes: dict[str, ScopeTiming] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass(frozen=True)
class _ModuleOptions:
  """How module mode reads a trace.

  Attributes:
    separator_module: The base name of the separator between samples.
    cores_per_device: The TensorCores of each JAX device.
    scopes: The named scopes to time.
  """

  separator_module: str = SEPARATOR_MODULE
  cores_per_device: int = 1
  scopes: _ScopeRequest = _ScopeRequest()


class _Alignment(NamedTuple):
  """How one TensorCore's executions of the module match the samples.

  Attributes:
    samples: The durations of the samples, or None if the core cannot be
      aligned.
    problem: Why the core cannot be aligned, what was dropped, or "".
    dropped: The number of leading executions dropped as residual warmup.
    leading_separators: The separators before the first sample that are not
      counted.
  """

  samples: list[float] | None
  problem: str
  dropped: int = 0
  leading_separators: int = 0


# Part of the reason `_align_device` gives for a module that ran more than once
# for a sample.
_EXTRA_EXECUTIONS = "extra executions"


def _align_device(
    samples: Sequence[float],
    gaps: Sequence[int] | None,
    target: int,
    module_name: str,
    separators: int = 0,
) -> _Alignment:
  """Matches one device's executions of the module to the samples.

  The harness runs a separator between two samples, so sample i is the one
  execution after the i-th separator of the device. A separator before every
  execution, when there are as many separators as samples, ran before the
  first sample and is not counted. Executions before the first separator
  beyond the first are residual warmup: the earliest of them are dropped.
  More than one execution between two separators, or after the last
  separator, means that the module ran more than once for a sample. The
  position of each sample is then a guess, so the device is not aligned. A
  window without its execution also leaves the device out. A device whose
  trace holds no separator keeps only a leading surplus.

  Args:
    samples: Durations in seconds, in execution order.
    gaps: For each execution, the number of separators before it on the device,
      or None if the trace holds no separator for the device.
    target: The number of samples that ran. Positive.
    module_name: The module whose executions these are.
    separators: The number of separators on the device.

  Returns:
    The alignment.
  """
  if gaps is None:
    if len(samples) < target:
      # A short trace cannot be aligned with the samples that produced it: the
      # profiler may have dropped events anywhere, so position i in the trace
      # is not necessarily sample i. Reject rather than silently mismatch.
      return _Alignment(
          None,
          f"holds {len(samples)} executions of {module_name} but {target}"
          " samples ran",
      )
    dropped = len(samples) - target
    if not dropped:
      return _Alignment(list(samples), "")
    return _Alignment(
        list(samples[dropped:]),
        f"dropped {dropped} executions before the first sample; the trace"
        " holds no separator",
        dropped,
    )

  leading = 0
  if gaps and separators == target and min(gaps) >= 1:
    # The separator that `_prepare_separator` runs before the first block can
    # land in the trace, before the first sample.
    leading = 1
    gaps = [gap - leading for gap in gaps]
  counts = collections.Counter(gaps)
  last_gap = target - 1
  for gap in range(1, last_gap):
    if counts[gap] > 1:
      return _Alignment(
          None,
          f"holds {counts[gap] - 1} {_EXTRA_EXECUTIONS} of {module_name} in"
          f" window {gap}",
      )
  after_last = sum(count for gap, count in counts.items() if gap > last_gap)
  if last_gap > 0:
    after_last += max(0, counts[last_gap] - 1)
  if after_last:
    return _Alignment(
        None,
        f"holds {after_last} {_EXTRA_EXECUTIONS} of {module_name} after the"
        " last separator",
    )
  empty = [gap for gap in range(last_gap + 1) if counts[gap] == 0]
  if empty:
    # A window without its execution: the profiler dropped an event, or the
    # separators are not where the samples are.
    return _Alignment(
        None, f"holds no execution of {module_name} in window {empty[0]}"
    )
  dropped = counts[0] - 1
  notes = []
  if leading:
    notes.append("a separator before the first sample is not counted")
  if dropped:
    notes.append(f"dropped {dropped} executions before the first separator")
  return _Alignment(list(samples[dropped:]), "; ".join(notes), dropped, leading)


def _choose_module(
    events_by_device: Mapping[str, Sequence[_ModuleEvent]],
    module_name: str,
    notes: list[str],
) -> str | None:
  """Chooses the module whose executions are the samples.

  Args:
    events_by_device: Module executions without separators, keyed by device.
    module_name: The benchmarked module as the harness recorded it, or "".
    notes: Receives a sentence when no module is chosen.

  Returns:
    `module_name` if any device ran it. If `module_name` is given but no device
    ran it, None: the recorded module is the only one that can be the samples,
    and any other choice may time an input move instead. If `module_name` is
    empty, the module that ran on the most devices, leaving out the modules of
    `DEFAULT_ENGINE_MODULE_PREFIXES`. Ties go to the module with the most
    executions, then to the larger total device time, then to the name that
    sorts first. None if there are no executions.
  """
  device_count: collections.Counter[str] = collections.Counter()
  executions: collections.Counter[str] = collections.Counter()
  total_ns: collections.defaultdict[str, float] = collections.defaultdict(float)
  for events in events_by_device.values():
    names = set()
    for event in events:
      names.add(event.name)
      executions[event.name] += 1
      total_ns[event.name] += event.duration_ns
    device_count.update(names)
  if not device_count:
    notes.append(f"no device plane holds {_MODULE_LINE_NAME!r} events")
    return None
  if module_name:
    if module_name in device_count:
      return module_name
    notes.append(
        f"module {module_name} is not in the trace, so there are no trace times"
    )
    return None
  candidates = [
      name
      for name in sorted(device_count)
      if not name.startswith(DEFAULT_ENGINE_MODULE_PREFIXES)
  ]
  if not candidates:
    notes.append(
        "only modules that move inputs ran, so there are no trace times"
    )
    return None
  return max(
      candidates,
      key=lambda name: (device_count[name], executions[name], total_ns[name]),
  )


def _read_trace(
    trace_dir: str,
    extract: Callable[[Sequence[Any]], _T],
    notes: list[str],
) -> tuple[str, _T | None]:
  """Parses the trace under `trace_dir` and extracts data from its planes.

  Args:
    trace_dir: A trace directory or the path of a trace file; see
      `find_trace_file`.
    extract: Called once with the planes of the parsed trace, while they are
      still open.
    notes: Receives one sentence when there is no result.

  Returns:
    The path of the trace file, or "" if there is none, and what `extract`
    returned, or None if the trace is missing or cannot be read.
  """
  path = find_trace_file(trace_dir)
  if path is None:
    logging.warning("No %s under %s.", _TRACE_SUFFIX, trace_dir)
    notes.append(f"no {_TRACE_SUFFIX} file was written")
    return "", None

  try:
    # Imported at call time so that a missing or unloadable native extension
    # degrades to wall-clock timing instead of failing the worker at import.
    from xprof import profile_data  # pylint: disable=g-import-not-at-top
  except (ImportError, OSError) as error:
    logging.warning("Cannot load the XSpace reader: %s", error)
    notes.append(f"the trace reader cannot be loaded: {error}")
    return path, None

  try:
    with open(path, "rb") as handle:
      data = handle.read()
    with profile_data.ProfileData.from_serialized_xspace(data) as profile:
      return path, extract(profile.planes)
  except (OSError, ValueError) as error:
    logging.warning("Could not read trace %s: %s", path, error)
    notes.append(f"the trace cannot be read: {error}")
    return path, None


def count_timed_module_executions(trace_dir: str) -> tuple[int, str]:
  """Counts the module executions that the reader can time in a trace.

  `xloop doctor` uses this to check that the profiler of a host writes traces
  that the engine can time, before a run depends on it.

  Args:
    trace_dir: A trace directory or the path of a trace file; see
      `find_trace_file`.

  Returns:
    The number of module executions on every TPU or GPU device, and why it is
    0, or "" if it is not.
  """
  notes: list[str] = []
  _, cores = _read_trace(trace_dir, _read_cores, notes)
  if cores is None:
    return 0, notes[0] if notes else "the trace cannot be read"
  problem = _trace_problem(cores)
  if problem:
    return 0, problem
  count = sum(len(trace.events) for trace in cores.values())
  if not count:
    return 0, "no TPU or GPU device of the trace holds a module execution"
  return count, ""


def read_device_timing(
    trace_dir: str, expected_samples: int = 0, module_name: str = ""
) -> DeviceTiming | None:
  """Reads per-sample device execution times out of a role's trace.

  Every TensorCore plane that holds executions of the benchmarked module is
  read. With one device, its times are the result. With several, each
  sample's time is the slowest device's time for that sample.

  Args:
    trace_dir: The role's profile directory.
    expected_samples: Number of timed samples the harness ran. When positive, a
      device that holds more executions drops those before its first separator,
      and a device that holds fewer, or extra executions between or after its
      separators, is left out (see `_align_device`). Pass it whenever it is
      known.
    module_name: The benchmarked XLA module, without its program id, as
      `eval_jax_lib.profile` records it. Executions of other modules, such as
      input moves that JAX runs before a sharded computation, are not samples.
      When empty, the module is chosen as `_choose_module` describes.

  Returns:
    The timing, or None if the trace is missing, unreadable, holds no device
    plane, dropped trace events, or no device can be reconciled with
    `expected_samples`. Callers treat None as "fall back to wall clock" rather
    than as an error: a trace is a diagnostic artifact, and a run that produced
    valid outputs should still report something.
  """
  timing, _ = _read_device_timing(trace_dir, expected_samples, module_name)
  return timing


class _CoreSamples(NamedTuple):
  """The timed executions of the module on one TensorCore.

  Attributes:
    samples: The duration of each execution, in seconds, without the
      `barrier-cores` time in it.
    positions: The index of each execution in the core's events.
    gaps: The number of separators before each execution.
    separators: The number of separators on the core.
  """

  samples: list[float]
  positions: list[int]
  gaps: list[int]
  separators: int


def _core_samples(
    trace: _CoreTrace, chosen: str, separator_module: str
) -> _CoreSamples:
  """Returns the executions of `chosen` on one TensorCore."""
  samples: list[float] = []
  positions: list[int] = []
  gaps: list[int] = []
  separators = 0
  for position, event in enumerate(trace.events):
    if event.name == separator_module:
      separators += 1
    elif event.name == chosen:
      busy = _busy_ns(event, trace.barriers)
      samples.append(busy / _NANOSECONDS_PER_SECOND)
      positions.append(position)
      gaps.append(separators)
  return _CoreSamples(samples, positions, gaps, separators)


def _core_engine(
    trace: _CoreTrace,
    executions: _CoreSamples,
    alignment: _Alignment,
    chosen: str,
    separator_module: str,
    target: int,
) -> tuple[list[float], list[collections.Counter[str]]]:
  """Assigns the engine modules of one TensorCore to the samples.

  An engine module before the last dropped execution is residual warmup and
  is not assigned. With separators, an engine module belongs to the sample of
  its window. Without them, it belongs to the sample of the next execution of
  the module. One after the last window, or after the last execution, belongs
  to the last sample, so it is never lost.

  Args:
    trace: The core's trace.
    executions: The core's executions of the module.
    alignment: How they match the samples.
    chosen: The module.
    separator_module: The base name of the separator.
    target: The number of samples.

  Returns:
    For each sample, the time of its engine modules in seconds, and their
    names with counts.
  """
  engine_ns = [0.0] * target
  names: list[collections.Counter[str]] = [
      collections.Counter() for _ in range(target)
  ]
  kept = executions.positions[alignment.dropped :]
  warmup_end = (
      executions.positions[alignment.dropped - 1] if alignment.dropped else -1
  )
  with_windows = executions.separators > 0
  separators = 0
  for position, event in enumerate(trace.events):
    if event.name == separator_module:
      separators += 1
      continue
    if (
        event.name == chosen
        or not event.name.startswith(DEFAULT_ENGINE_MODULE_PREFIXES)
        or position < warmup_end
    ):
      continue
    if with_windows:
      sample = separators - alignment.leading_separators
      if sample < 0:
        # Before the separator that ran before the first sample.
        continue
    else:
      sample = bisect.bisect_left(kept, position)
    sample = min(sample, target - 1)
    engine_ns[sample] += event.duration_ns
    names[sample][event.name] += 1
  return [ns / _NANOSECONDS_PER_SECOND for ns in engine_ns], names


def _read_device_timing(
    trace_dir: str,
    expected_samples: int,
    module_name: str,
    options: _ModuleOptions = _ModuleOptions(),
) -> tuple[DeviceTiming | None, list[str]]:
  """Does the work of `read_device_timing`, and also returns its notes.

  Args:
    trace_dir: See `read_device_timing`.
    expected_samples: See `read_device_timing`. A negative count gives no
      timing.
    module_name: See `read_device_timing`.
    options: How to read the trace.

  Returns:
    The timing or None, and one sentence for each device or module that was
    not used, or for why there is no timing.
  """
  notes: list[str] = []
  if expected_samples < 0:
    notes.append(f"{expected_samples} samples ran; there is nothing to time")
    return None, notes
  path, cores = _read_trace(
      trace_dir,
      functools.partial(_read_cores, with_scopes=options.scopes.wanted),
      notes,
  )
  if cores is None:
    return None, notes
  problem = _trace_problem(cores)
  if problem:
    notes.append(problem)
    logging.warning("Trace %s cannot be timed: %s", path, problem)
    return None, notes

  separator = options.separator_module
  events_by_core = {
      core: [event for event in trace.events if event.name != separator]
      for core, trace in cores.items()
  }
  active = tuple(
      sorted(
          (core for core, events in events_by_core.items() if events),
          key=_device_sort_key,
      )
  )
  chosen = _choose_module(events_by_core, module_name, notes)
  if chosen is None:
    logging.warning("Trace %s holds no module to time: %s", path, notes[-1])
    return None, notes

  executions: dict[str, _CoreSamples] = {}
  for core in sorted(cores, key=_device_sort_key):
    core_executions = _core_samples(cores[core], chosen, separator)
    # A device that never ran the module took no part in the computation, so
    # it is not a device that was left out.
    if core_executions.samples:
      executions[core] = core_executions
  target = expected_samples or max(
      len(core_executions.samples) for core_executions in executions.values()
  )

  alignments: dict[str, _Alignment] = {}
  for core, core_executions in executions.items():
    alignment = _align_device(
        core_executions.samples,
        core_executions.gaps if core_executions.separators else None,
        target,
        chosen,
        core_executions.separators,
    )
    if alignment.samples is None and _EXTRA_EXECUTIONS in alignment.problem:
      note = f"device {core} {alignment.problem}, so no sample time is certain"
      logging.warning("Trace %s: %s.", path, note)
      notes.append(note)
      return None, notes
    if alignment.samples is None:
      note = f"device {core} {alignment.problem}; it is left out"
      logging.warning("Trace %s: %s.", path, note)
      notes.append(note)
      continue
    if alignment.problem:
      note = f"device {core}: {alignment.problem}"
      logging.info("Trace %s: %s.", path, note)
      notes.append(note)
    alignments[core] = alignment

  if not alignments:
    logging.warning(
        "Trace %s cannot be aligned with %d samples; falling back to"
        " wall-clock timing.",
        path,
        expected_samples,
    )
    return None, notes

  per_core = {
      core: alignment.samples
      for core, alignment in alignments.items()
      if alignment.samples is not None
  }
  per_device = _group_cores(per_core, options.cores_per_device)
  samples_sec, setters = _slowest(per_device)

  engine_sec = [0.0] * target
  engine_modules: list[collections.Counter[str]] = [
      collections.Counter() for _ in range(target)
  ]
  bounds: dict[str, list[tuple[float, float]]] = {}
  for core, alignment in alignments.items():
    core_engine_sec, core_engine_names = _core_engine(
        cores[core], executions[core], alignment, chosen, separator, target
    )
    engine_sec = [max(a, b) for a, b in zip(engine_sec, core_engine_sec)]
    for sample, counter in enumerate(core_engine_names):
      engine_modules[sample].update(counter)
    bounds[core] = [
        (
            cores[core].events[position].start_ns,
            cores[core].events[position].end_ns,
        )
        for position in executions[core].positions[alignment.dropped :]
    ]

  scopes: dict[str, ScopeTiming] = {}
  discovered: dict[str, ScopeTiming] = {}
  if options.scopes.wanted:
    scopes, discovered = _time_scopes(
        options.scopes, cores, bounds, samples_sec
    )

  timing = DeviceTiming(
      samples_sec=samples_sec,
      per_device_sec=per_device,
      timing_device=_most_frequent_device(setters),
      module_name=chosen,
      notes=tuple(notes),
      engine_sec=engine_sec,
      engine_modules=[
          dict(sorted(counter.items())) for counter in engine_modules
      ],
      active_cores=active,
      timed_cores=tuple(sorted(alignments, key=_device_sort_key)),
      scopes=scopes,
      discovered_scopes=discovered,
  )
  return timing, notes


def _read_block_timing(
    trace_dirs: Sequence[str],
    block_sample_counts: Sequence[int],
    module_name: str,
    options: _ModuleOptions = _ModuleOptions(),
) -> tuple[DeviceTiming | None, list[str]]:
  """Reads the traces of the blocks of one role and joins them in order.

  Each block is aligned on its own, with the number of samples it ran. The
  joined timing keeps only the devices that every block used, and each
  sample's time is the slowest of those devices.

  Args:
    trace_dirs: The trace directory of each block, in block order.
    block_sample_counts: The number of samples of each block, in block order.
    module_name: See `read_device_timing`.
    options: How to read the traces.

  Returns:
    The timing, or None if a block cannot be aligned, if the blocks timed
    different modules, or if no device was used by every block. Also one
    sentence for each device, module or block that was not used, with the
    block named when there is more than one block.
  """
  if len(trace_dirs) == 1:
    return _read_device_timing(
        trace_dirs[0], block_sample_counts[0], module_name, options
    )

  notes: list[str] = []
  timings: list[DeviceTiming] = []
  for block, (trace_dir, count) in enumerate(
      zip(trace_dirs, block_sample_counts)
  ):
    timing, block_notes = _read_device_timing(
        trace_dir, count, module_name, options
    )
    notes.extend(f"block {block}: {note}" for note in block_notes)
    if timing is None:
      notes.append(
          f"block {block} cannot be aligned with its {count} samples; no"
          " block is used, so that samples stay paired by position"
      )
      return None, notes
    timings.append(timing)

  chosen = timings[0].module_name
  for block, timing in enumerate(timings):
    if timing.module_name != chosen:
      notes.append(
          f"block {block} timed {timing.module_name} but block 0 timed"
          f" {chosen}; no block is used"
      )
      return None, notes

  joined = _join_shared_devices(timings, notes)
  if not joined:
    notes.append("no device is used in every block")
    return None, notes
  samples_sec, setters = _slowest(joined)
  timed: set[str] = set()
  active: set[str] = set()
  for timing in timings:
    timed.update(
        core
        for core in timing.timed_cores
        if _core_device(core, options.cores_per_device) in joined
    )
    active.update(timing.active_cores)
  return (
      DeviceTiming(
          samples_sec=samples_sec,
          per_device_sec=joined,
          timing_device=_most_frequent_device(setters),
          module_name=chosen,
          notes=tuple(notes),
          engine_sec=_flatten(timing.engine_sec for timing in timings),
          engine_modules=_flatten(timing.engine_modules for timing in timings),
          active_cores=tuple(sorted(active, key=_device_sort_key)),
          timed_cores=tuple(sorted(timed, key=_device_sort_key)),
          scopes=_join_scopes(
              [timing.scopes for timing in timings], keep_partial=True
          ),
          discovered_scopes=_join_scopes(
              [timing.discovered_scopes for timing in timings],
              keep_partial=False,
          ),
      ),
      notes,
  )


def _join_shared_devices(
    timings: Sequence[DeviceTiming], notes: list[str]
) -> dict[str, list[float]]:
  """Joins in order the per-sample times of the devices that every block used.

  Args:
    timings: The timing of each block, in block order.
    notes: Receives one sentence for each device that a block used but another
      block did not.

  Returns:
    Each shared device's times over all blocks, keyed by device id in the order
    of `_device_sort_key`. Empty if no device is shared by every block.
  """
  shared = set(timings[0].per_device_sec)
  for timing in timings[1:]:
    shared &= set(timing.per_device_sec)
  for block, timing in enumerate(timings):
    for device in sorted(
        set(timing.per_device_sec) - shared, key=_device_sort_key
    ):
      notes.append(
          f"device {device} is used in block {block} but not in every block;"
          " it is left out"
      )
  joined: dict[str, list[float]] = {}
  for device in sorted(shared, key=_device_sort_key):
    joined[device] = []
    for timing in timings:
      joined[device].extend(timing.per_device_sec[device])
  return joined


def _flatten(lists: Iterable[Iterable[_T]]) -> list[_T]:
  """Returns the items of `lists`, in order, in one list."""
  flat: list[_T] = []
  for items in lists:
    flat.extend(items)
  return flat


# How window mode classifies a module.
_SEPARATOR = "separator"
_ROLE = "role"
_ENGINE = "engine"
_FINGERPRINT = "fingerprint"
_UNKNOWN = "unknown"

# Newer torch_tpu releases name a compiled module
# `tt_jit_<file stem>_L<line>C<column>_<op>`, for example
# `tt_jit_xloop_torch_separator_<nonce>_L12C0_start_add`, where older ones
# name it `<base>_split<k>_fwd`. The prefixes of the separators and of the
# role's modules are written in the older form, so a name in the newer form is
# also matched without this leading part. The engine module prefixes of JAX
# (`DEFAULT_ENGINE_MODULE_PREFIXES`) are not torch_tpu names, so a name in the
# newer form never matches them without this leading part.
TORCH_TPU_JIT_PREFIX = "tt_jit_"

# The end of a prefix that holds the line of the first op: `<stem>_L<line>`
# followed by `_split`. In the newer form the line is followed by `C<column>_`.
_LINE_SPLIT_SUFFIX = re.compile(r"_L\d+_split$")
# The column digits and the underscore after them.
_COLUMN_THEN_UNDERSCORE = re.compile(r"\d+_")


def module_matches_prefix(
    name: str, prefix: str, *, strip_jit_prefix: bool = True
) -> bool:
  """Returns whether module `name` starts with `prefix`, in a torch_tpu form.

  The match stays strict: the whole prefix (and so the run's nonce, if the
  prefix holds one) must match. Only two things may differ from a plain
  `startswith`: a leading `TORCH_TPU_JIT_PREFIX` on the name, if the prefix
  does not have it itself and `strip_jit_prefix` is set, and, for a prefix
  that ends in `_L<line>_split`, `_L<line>C<column>_` in place of
  `_L<line>_split`.

  Args:
    name: A module name without its program id.
    prefix: A prefix in the older form. An empty prefix matches nothing.
    strip_jit_prefix: Whether a name may also match without a leading
      `TORCH_TPU_JIT_PREFIX`.

  Returns:
    True if the name matches.
  """
  if not prefix:
    return False
  names = [name]
  if (
      strip_jit_prefix
      and name.startswith(TORCH_TPU_JIT_PREFIX)
      and not prefix.startswith(TORCH_TPU_JIT_PREFIX)
  ):
    names.append(name[len(TORCH_TPU_JIT_PREFIX) :])
  column_prefix = ""
  if _LINE_SPLIT_SUFFIX.search(prefix):
    column_prefix = prefix[: -len("_split")] + "C"
  for candidate in names:
    if candidate.startswith(prefix):
      return True
    if (
        column_prefix
        and candidate.startswith(column_prefix)
        and _COLUMN_THEN_UNDERSCORE.match(candidate, len(column_prefix))
    ):
      return True
  return False


@dataclasses.dataclass(frozen=True)
class _Classifier:
  """Classifies the modules of a trace by the prefixes of their names.

  The separator, role, fingerprint and engine prefixes match by
  `module_matches_prefix`, so both torch_tpu module name forms are read. A
  prefix of `DEFAULT_ENGINE_MODULE_PREFIXES` is matched without the dropped
  `TORCH_TPU_JIT_PREFIX`: those are JAX names, and a torch_tpu module named
  after a candidate's file must not match them.

  Attributes:
    separator_prefix: Names of the run's separators start with this.
    role_prefixes: Names of the role's own modules start with one of these. None
      if the role does not know its modules, for example because it manages its
      own jit boundary: then every module that is not a separator, a fingerprint
      or an engine module is the role's.
    engine_prefixes: Names of the modules the frameworks run to move inputs
      start with one of these.
    fingerprint_prefix: Names of the engine's output fingerprint modules start
      with this, or "" if there are none.
  """

  separator_prefix: str
  role_prefixes: tuple[str, ...] | None
  engine_prefixes: tuple[str, ...]
  fingerprint_prefix: str = ""

  def kind(self, name: str) -> str:
    """Returns how the module named `name` is classified.

    A role's own module wins over a fingerprint or an engine prefix, so a role
    whose function happens to have the name of an engine module is still
    timed.

    Args:
      name: A module name without its program id.

    Returns:
      `_SEPARATOR`, `_ROLE`, `_FINGERPRINT`, `_ENGINE` or `_UNKNOWN`.
    """
    if module_matches_prefix(name, self.separator_prefix):
      return _SEPARATOR
    if self.role_prefixes is not None and any(
        module_matches_prefix(name, prefix) for prefix in self.role_prefixes
    ):
      return _ROLE
    if module_matches_prefix(name, self.fingerprint_prefix):
      return _FINGERPRINT
    if any(
        module_matches_prefix(
            name,
            prefix,
            strip_jit_prefix=prefix not in DEFAULT_ENGINE_MODULE_PREFIXES,
        )
        for prefix in self.engine_prefixes
    ):
      return _ENGINE
    return _ROLE if self.role_prefixes is None else _UNKNOWN


@dataclasses.dataclass(frozen=True)
class WindowTiming:
  """Per-sample device times of one role, cut into windows by separators.

  A failed reading has a `failure_reason` and no times.

  Attributes:
    samples_sec: The time of each sample, in seconds: the slowest device's time,
      or the synchronized time (see `read_window_timing`). The time of a sample
      on a device is the sum of the durations of the role's modules and unknown
      modules in the sample's window, without their `barrier-cores` time.
    per_device_sec: Each device's time for each sample, keyed by JAX device id.
    timing_device: The device that set the time in the most samples. Ties go to
      the device with the lowest id.
    sample_devices: The device that set the time of each sample.
    device_modules: The counted modules of one sample on each TensorCore,
      sorted, keyed by TensorCore id. Every sample of a core ran the same
      modules.
    modules_per_sample: The largest number of counted modules that one sample
      ran on one TensorCore.
    engine_modules: The engine modules that ran in a window and were not
      counted, sorted, each name once.
    engine_module_counts: For each sample, the engine modules of its window on
      every TensorCore, with counts.
    engine_sec: For each sample, the largest time that the engine modules of its
      window took on one TensorCore, in seconds. The fingerprint modules are not
      in it.
    fingerprint_sec: For each sample, the largest time that the fingerprint
      modules of its window took on one TensorCore, in seconds. Empty when the
      reading had no fingerprint prefix. The fingerprint modules are counted in
      `engine_modules` and `engine_module_counts` too, but their time is only
      here.
    span_sec: For each sample, the largest time on one TensorCore from the start
      of its first counted module to the latest end of its counted modules, in
      seconds.
    separator_sec: The duration of every separator on every core, in seconds.
    notes: One sentence for each module, event or device that was not timed, or
      that was timed but is not the role's.
    failure_reason: Why the trace cannot give times, or "" if it can.
    trace_path: The trace file that was read, or "" if there is none.
    synchronized: Whether `samples_sec` is timed from the last device's start
      (see `read_window_timing`), not by the slowest device's module time.
    sample_bounds_sec: For each sample, the latest start of the role's work and
      the latest end of it over the trace's cores, in seconds after the latest
      end of the separator that opens the window. Empty unless every core ran
      the same modules. The separator is a collective, so it ends at nearly the
      same time on every device of every trace. Bounds taken from it therefore
      compare across traces whose clocks differ, such as the traces of different
      hosts or processes.
    active_cores: Every TensorCore that ran a module other than a separator,
      sorted by id.
    timed_cores: The TensorCores whose windows were timed, sorted by id.
    scopes: The requested named scopes, keyed by matcher.
    discovered_scopes: The discovered named scopes, keyed by name.
  """

  samples_sec: list[float] = dataclasses.field(default_factory=list)
  per_device_sec: dict[str, list[float]] = dataclasses.field(
      default_factory=dict
  )
  timing_device: str = ""
  sample_devices: list[str] = dataclasses.field(default_factory=list)
  device_modules: dict[str, tuple[str, ...]] = dataclasses.field(
      default_factory=dict
  )
  modules_per_sample: int = 0
  engine_modules: tuple[str, ...] = ()
  engine_module_counts: list[dict[str, int]] = dataclasses.field(
      default_factory=list
  )
  engine_sec: list[float] = dataclasses.field(default_factory=list)
  fingerprint_sec: list[float] = dataclasses.field(default_factory=list)
  span_sec: list[float] = dataclasses.field(default_factory=list)
  separator_sec: list[float] = dataclasses.field(default_factory=list)
  notes: list[str] = dataclasses.field(default_factory=list)
  failure_reason: str = ""
  trace_path: str = ""
  synchronized: bool = False
  sample_bounds_sec: list[tuple[float, float]] = dataclasses.field(
      default_factory=list
  )
  active_cores: tuple[str, ...] = ()
  timed_cores: tuple[str, ...] = ()
  scopes: dict[str, ScopeTiming] = dataclasses.field(default_factory=dict)
  discovered_scopes: dict[str, ScopeTiming] = dataclasses.field(
      default_factory=dict
  )

  @property
  def module_names(self) -> tuple[str, ...]:
    """The counted modules over all devices, sorted, each name once."""
    names: set[str] = set()
    for modules in self.device_modules.values():
      names.update(modules)
    return tuple(sorted(names))

  @property
  def separator_median_us(self) -> float:
    """The median separator duration in microseconds, or 0 if there is none."""
    if not self.separator_sec:
      return 0.0
    return statistics.median(self.separator_sec) * _MICROSECONDS_PER_SECOND


class _DeviceWindows(NamedTuple):
  """The windows of one TensorCore.

  Attributes:
    counted_sec: The time of the counted modules of each window, without their
      `barrier-cores` time.
    engine_sec: The time of the engine modules of each window.
    fingerprint_sec: The time of the fingerprint modules of each window.
    engine_counts: The engine and fingerprint modules of each window, with
      counts.
    span_sec: From the start of the first counted module of each window to the
      latest end of its counted modules, or 0 if the window has none.
    modules: The counted modules of each window, sorted.
    engine_modules: The engine and fingerprint modules that ran in any window.
    unknown_modules: The modules that ran in a window and are neither the role's
      nor engine modules.
    separator_sec: The duration of each separator.
    outside: The number of executions before the first separator or after the
      last one.
    first_start_ns: The start of the first counted module of each window, or
      None if the window has none.
    last_end_ns: The latest end of the counted modules of each window, or None
      if the window has none.
    counted_ns: The (start, end) of each counted module of each window.
    opened_ns: The end of the separator that opens each window.
    closed_ns: The start of the separator that closes each window.
  """

  counted_sec: list[float]
  engine_sec: list[float]
  fingerprint_sec: list[float]
  engine_counts: list[collections.Counter[str]]
  span_sec: list[float]
  modules: list[tuple[str, ...]]
  engine_modules: set[str]
  unknown_modules: set[str]
  separator_sec: list[float]
  outside: int
  first_start_ns: list[float | None]
  last_end_ns: list[float | None]
  counted_ns: list[list[tuple[float, float]]]
  opened_ns: list[float]
  closed_ns: list[float]


def _overlap(events: Sequence[_ModuleEvent]) -> str:
  """Returns why two of the events overlap, or "" if none do.

  An event overlaps the next one if it ends after the next one starts, by more
  than the tolerance. The latest end so far is used, so an event that starts
  inside a long earlier event is caught even if a short event lies between
  them.

  Args:
    events: Executions on one device, in order of start time.
  """
  latest: _ModuleEvent | None = None
  for event in events:
    if latest is not None and event.start_ns < (
        latest.end_ns - _OVERLAP_TOLERANCE_NS
    ):
      return (
          f"{latest.name} and {event.name} overlap by"
          f" {(latest.end_ns - event.start_ns) / _NANOSECONDS_PER_MICROSECOND:.3f}us"
      )
    if latest is None or event.end_ns > latest.end_ns:
      latest = event
  return ""


def _device_windows(
    device: str,
    trace: _CoreTrace,
    expected_samples: int,
    classifier: _Classifier,
) -> tuple[_DeviceWindows | None, str]:
  """Cuts the executions of one TensorCore into one window per sample.

  Args:
    device: The TensorCore id, for messages.
    trace: The core's trace.
    expected_samples: The number of samples that ran.
    classifier: Classifies the modules.

  Returns:
    The windows, or None and the reason why the core cannot be cut into
    `expected_samples` windows.
  """
  events = trace.events
  separators = [
      index
      for index, event in enumerate(events)
      if classifier.kind(event.name) == _SEPARATOR
  ]
  if len(separators) != expected_samples + 1:
    return None, (
        f"device {device} holds {len(separators)} separators but"
        f" {expected_samples} samples need {expected_samples + 1}"
    )
  overlap = _overlap(events[separators[0] : separators[-1] + 1])
  if overlap:
    return None, f"modules overlap on device {device}: {overlap}"

  windows = _DeviceWindows(
      counted_sec=[],
      engine_sec=[],
      fingerprint_sec=[],
      engine_counts=[],
      span_sec=[],
      modules=[],
      engine_modules=set(),
      unknown_modules=set(),
      separator_sec=[
          events[index].duration_ns / _NANOSECONDS_PER_SECOND
          for index in separators
      ],
      outside=separators[0] + len(events) - 1 - separators[-1],
      first_start_ns=[],
      last_end_ns=[],
      counted_ns=[],
      opened_ns=[],
      closed_ns=[],
  )
  for begin, end in zip(separators, separators[1:]):
    windows.opened_ns.append(events[begin].end_ns)
    windows.closed_ns.append(events[end].start_ns)
    counted: list[_ModuleEvent] = []
    engine_ns = 0.0
    fingerprint_ns = 0.0
    engine_counts: collections.Counter[str] = collections.Counter()
    for event in events[begin + 1 : end]:
      kind = classifier.kind(event.name)
      if kind in (_ENGINE, _FINGERPRINT):
        # A fingerprint module is counted with the engine modules, so the
        # roles must run the same ones, but its time is kept apart.
        if kind == _ENGINE:
          engine_ns += event.duration_ns
        else:
          fingerprint_ns += event.duration_ns
        engine_counts[event.name] += 1
        windows.engine_modules.add(event.name)
        continue
      if kind == _UNKNOWN:
        windows.unknown_modules.add(event.name)
      counted.append(event)
    busy_ns = sum(_busy_ns(event, trace.barriers) for event in counted)
    windows.counted_sec.append(busy_ns / _NANOSECONDS_PER_SECOND)
    windows.engine_sec.append(engine_ns / _NANOSECONDS_PER_SECOND)
    windows.fingerprint_sec.append(fingerprint_ns / _NANOSECONDS_PER_SECOND)
    windows.engine_counts.append(engine_counts)
    first_start = min((event.start_ns for event in counted), default=None)
    last_end = max((event.end_ns for event in counted), default=None)
    span_ns = (
        last_end - first_start
        if first_start is not None and last_end is not None
        else 0.0
    )
    windows.span_sec.append(span_ns / _NANOSECONDS_PER_SECOND)
    windows.modules.append(tuple(sorted(event.name for event in counted)))
    windows.first_start_ns.append(first_start)
    windows.last_end_ns.append(last_end)
    windows.counted_ns.append(
        [(event.start_ns, event.end_ns) for event in counted]
    )
  return windows, ""


def _failed_window(reason: str, notes: list[str], path: str) -> WindowTiming:
  """Returns a failed reading, and logs why."""
  logging.warning("Window timing of %s failed: %s", path or "a role", reason)
  return WindowTiming(notes=notes, failure_reason=reason, trace_path=path)


def _check_device_set(
    devices: Set[str], expected_devices: Set[str] | None
) -> str:
  """Returns why `devices` is not the expected set, or "" if it is."""
  if not devices:
    return f"no device plane holds {_MODULE_LINE_NAME!r} events"
  if expected_devices is not None and devices != expected_devices:
    return (
        f"devices {sorted(devices, key=_device_sort_key)} ran modules but the"
        f" role runs on {sorted(expected_devices, key=_device_sort_key)}"
    )
  return ""


def _window_timing_from_devices(
    windows_by_core: dict[str, _DeviceWindows],
    cores: Mapping[str, _CoreTrace],
    path: str,
    notes: list[str],
    synchronized_start: bool = False,
    cores_per_device: int = 1,
) -> WindowTiming:
  """Combines the windows of the TensorCores, after the strict checks.

  Args:
    windows_by_core: The windows of each TensorCore, keyed by core id in the
      order of `_device_sort_key`.
    cores: The traces of the TensorCores.
    path: The trace file.
    notes: The notes so far. Receives a sentence for each module that was not
      the role's.
    synchronized_start: Time each sample from the latest start of the role's
      work over the cores, as `read_window_timing` describes.
    cores_per_device: The TensorCores of each JAX device.

  Returns:
    The timing, or a failed one if a sample ran other modules than the first
    sample of the same core, or if no sample ran any counted module.
  """
  for core, windows in windows_by_core.items():
    for sample, modules in enumerate(windows.modules):
      if modules != windows.modules[0]:
        return _failed_window(
            f"device {core} ran {list(modules)} in sample {sample} but"
            f" {list(windows.modules[0])} in sample 0",
            notes,
            path,
        )
    if windows.outside:
      notes.append(
          f"device {core} ran {windows.outside} modules before the first or"
          " after the last separator; they are not timed"
      )
  if not any(windows.modules[0] for windows in windows_by_core.values()):
    return _failed_window(
        "no module ran between the separators on any device", notes, path
    )
  for core, windows in windows_by_core.items():
    if not windows.modules[0]:
      notes.append(
          f"device {core} ran no counted module between its separators"
      )

  engine: set[str] = set()
  unknown: set[str] = set()
  for windows in windows_by_core.values():
    engine |= windows.engine_modules
    unknown |= windows.unknown_modules
  for name in sorted(unknown):
    notes.append(
        f"module {name} is neither the role's module nor an engine module;"
        " it is counted"
    )
  if engine:
    notes.append(
        f"engine modules {sorted(engine)} ran between the separators; they"
        " are not counted"
    )

  per_core = {core: w.counted_sec for core, w in windows_by_core.items()}
  per_device = _group_cores(per_core, cores_per_device)
  samples_sec, setters = _slowest(per_device)
  same_program = len({w.modules[0] for w in windows_by_core.values()}) == 1
  synchronized = (
      synchronized_start and len(windows_by_core) > 1 and same_program
  )
  if synchronized:
    samples_sec, setter_cores, fallback = _synchronized_samples(
        windows_by_core, cores
    )
    setters = [_core_device(core, cores_per_device) for core in setter_cores]
    notes.append(
        "samples are timed from the latest start of the role's work over the"
        " devices; see the synchronized rule"
    )
    if fallback:
      notes.append(
          f"the devices did not end their work together in samples {fallback},"
          " so those are the slowest device's module time"
      )
  elif synchronized_start and len(windows_by_core) > 1:
    notes.append(
        "the devices ran different modules, so each sample is the slowest"
        " device's module time"
    )
  engine_counts: list[collections.Counter[str]] = []
  for row in zip(*(w.engine_counts for w in windows_by_core.values())):
    total: collections.Counter[str] = collections.Counter()
    for counter in row:
      total.update(counter)
    engine_counts.append(total)
  return WindowTiming(
      samples_sec=samples_sec,
      per_device_sec=per_device,
      timing_device=_most_frequent_device(setters),
      sample_devices=setters,
      synchronized=synchronized,
      sample_bounds_sec=_sample_bounds(windows_by_core) if same_program else [],
      device_modules={c: w.modules[0] for c, w in windows_by_core.items()},
      modules_per_sample=max(
          len(w.modules[0]) for w in windows_by_core.values()
      ),
      engine_modules=tuple(sorted(engine)),
      engine_module_counts=[
          dict(sorted(counter.items())) for counter in engine_counts
      ],
      engine_sec=[
          max(row)
          for row in zip(*(w.engine_sec for w in windows_by_core.values()))
      ],
      fingerprint_sec=[
          max(row)
          for row in zip(*(w.fingerprint_sec for w in windows_by_core.values()))
      ],
      span_sec=[
          max(row)
          for row in zip(*(w.span_sec for w in windows_by_core.values()))
      ],
      separator_sec=_flatten(w.separator_sec for w in windows_by_core.values()),
      notes=notes,
      trace_path=path,
      timed_cores=tuple(windows_by_core),
  )


def _clipped_busy_ns(
    intervals: Sequence[tuple[float, float]],
    start: float,
    barriers: Sequence[tuple[float, float]],
) -> float:
  """Returns the time of the intervals after `start`, without barrier time."""
  busy = 0.0
  for low, high in intervals:
    low = max(low, start)
    if high > low:
      busy += (high - low) - _overlap_ns(low, high, barriers)
  return busy


def _synchronized_samples(
    windows_by_core: Mapping[str, _DeviceWindows],
    cores: Mapping[str, _CoreTrace],
) -> tuple[list[float], list[str], list[int]]:
  """Times each sample from the latest start of the role's work.

  After the separator, the host launches the program on each device in turn,
  so the devices start the role's work at different times. In a program with
  collectives, a device that starts early waits inside its module for the
  others, and its module time holds that wait. A final collective then makes
  the devices end together.

  The rule, for each sample: let `start` be the latest start of a counted
  module over the cores. If the latest ends of the counted modules of the
  cores lie within `_SYNC_END_TOLERANCE_NS`, or within
  `_SYNC_END_RELATIVE_TOLERANCE` of the time from `start` to the latest end,
  the devices ended together. The sample is then the largest time, over the
  cores, of the core's counted modules after `start`, without their
  `barrier-cores` time. Host gaps and engine modules are never in it. If the
  devices did not end together, nothing shows that a device waited, for
  example in imbalanced work without collectives. The sample is then the
  slowest core's counted module time, as without the rule.

  Args:
    windows_by_core: The windows of each TensorCore, in the order of
      `_device_sort_key`. Every core ran the same counted modules, so every
      window of every core holds one.
    cores: The traces of the TensorCores.

  Returns:
    The time of each sample in seconds, the core that set it (the lowest id on
    a tie), and the samples that used the slowest core's module time.
  """
  ordered = list(windows_by_core)
  samples: list[float] = []
  setters: list[str] = []
  fallback: list[int] = []
  for index in range(len(windows_by_core[ordered[0]].counted_sec)):
    starts = [windows_by_core[c].first_start_ns[index] for c in ordered]
    ends = [windows_by_core[c].last_end_ns[index] for c in ordered]
    present = [
        core
        for core, start, end in zip(ordered, starts, ends)
        if start is not None and end is not None
    ]
    latest_start = max(
        windows_by_core[c].first_start_ns[index] or 0.0 for c in present
    )
    core_ends = [windows_by_core[c].last_end_ns[index] or 0.0 for c in present]
    tolerance = max(
        _SYNC_END_TOLERANCE_NS,
        _SYNC_END_RELATIVE_TOLERANCE * (max(core_ends) - latest_start),
    )
    if max(core_ends) - min(core_ends) <= tolerance:
      values = {
          core: (
              _clipped_busy_ns(
                  windows_by_core[core].counted_ns[index],
                  latest_start,
                  cores[core].barriers,
              )
              / _NANOSECONDS_PER_SECOND
          )
          for core in present
      }
    else:
      fallback.append(index)
      values = {
          core: windows_by_core[core].counted_sec[index] for core in present
      }
    best = present[0]
    for core in present[1:]:
      if values[core] > values[best]:
        best = core
    samples.append(values[best])
    setters.append(best)
  return samples, setters, fallback


def _sample_bounds(
    windows_by_core: Mapping[str, _DeviceWindows],
) -> list[tuple[float, float]]:
  """Returns the latest start and end of each sample, after its separator.

  Args:
    windows_by_core: The windows of each TensorCore. Every core ran the same
      modules, so every window of every core holds a counted module.

  Returns:
    For each sample, the latest start of the role's work and the latest end of
    it over the cores, in seconds after the latest end of the separator that
    opens the window. Empty if a window holds no counted module.
  """
  all_windows = list(windows_by_core.values())
  bounds: list[tuple[float, float]] = []
  for index in range(len(all_windows[0].span_sec)):
    opened_ns = max(windows.opened_ns[index] for windows in all_windows)
    starts: list[float] = []
    ends: list[float] = []
    for windows in all_windows:
      start = windows.first_start_ns[index]
      end = windows.last_end_ns[index]
      if start is None or end is None:
        return []
      starts.append(start)
      ends.append(end)
    bounds.append((
        (max(starts) - opened_ns) / _NANOSECONDS_PER_SECOND,
        (max(ends) - opened_ns) / _NANOSECONDS_PER_SECOND,
    ))
  return bounds


def read_window_timing(
    trace_dir: str,
    expected_samples: int,
    separator_module: str,
    role_modules: Set[str] | None = None,
    engine_module_prefixes: Sequence[str] = DEFAULT_ENGINE_MODULE_PREFIXES,
    expected_devices: Set[str] | None = None,
    synchronized_start: bool = False,
    *,
    cores_per_device: int = 1,
    scope_measurements: Sequence[str] = (),
    all_scopes_min_fraction: float | None = None,
    fingerprint_module: str = "",
) -> WindowTiming:
  """Reads per-sample device times out of one trace, by separator windows.

  The trace must hold, on every TensorCore, exactly `expected_samples + 1`
  separators. Executions before the first and after the last separator are
  not timed. The executions between separator k and separator k + 1 are
  sample k. In a window, the role's modules and unknown modules are counted,
  and engine and fingerprint modules are not. A sample's time on a core is the
  sum of the durations of its counted modules, without their `barrier-cores`
  time. A JAX device's time is the slowest of its cores, and the sample's
  time is the slowest device's time.

  With `synchronized_start`, a sample over several cores that all run the same
  modules is timed by the rule of `_synchronized_samples`: from the latest
  start of the role's work over the cores, when the devices end together. The
  host launches the program on one device after the other, and a device that
  starts early waits inside a collective for the others. That wait is launch
  skew, not work, but it is in that device's module time.

  Args:
    trace_dir: The trace directory of one block, or the path of its trace file.
    expected_samples: The number of samples the block ran. Must be positive.
    separator_module: A module is a separator if its name, without the program
      id, matches this prefix by `module_matches_prefix`. It holds the run's
      nonce, so a module that only looks like a separator is not one.
    role_modules: A module is the role's if its name matches one of these
      prefixes by `module_matches_prefix`. None or empty if the role does not
      know its modules: then every module that is not a separator, a fingerprint
      or an engine module is the role's.
    engine_module_prefixes: A module is an engine module if its name matches one
      of these prefixes by `module_matches_prefix` and it is not the role's.
      Empty prefixes are ignored.
    expected_devices: The ids of the JAX devices the role runs on. When given,
      the devices that ran modules must be exactly these.
    synchronized_start: See above. For a role over a mesh.
    cores_per_device: The TensorCores of each JAX device: 2 on megacore chips.
    scope_measurements: Named scopes to time in each sample: exact names, or
      regexes with `SCOPE_REGEX_PREFIX`.
    all_scopes_min_fraction: Also time every other scope that runs for at least
      this fraction of the median sample, or None not to.
    fingerprint_module: A module is a fingerprint module if its name matches
      this prefix by `module_matches_prefix` and it is not the role's. The
      engine runs it after each sample, to fingerprint the sample's outputs. It
      is listed with the engine modules, but its time is kept in
      `fingerprint_sec`, not in `engine_sec`. "" if there is none.

  Returns:
    The timing. Its `failure_reason` is set, and it holds no times, if the
    trace is missing or unreadable, if a core dropped trace events, if no
    separator holds the nonce, if a core does not hold `expected_samples + 1`
    separators, if two modules overlap on a core between its first and last
    separator, if the devices are not the expected ones, if a sample of a core
    ran other modules than its first sample, or if no counted module ran.
  """
  notes: list[str] = []
  if expected_samples < 1:
    return _failed_window(
        f"{expected_samples} samples ran; there is nothing to time", notes, ""
    )
  if not separator_module:
    return _failed_window("no separator module is recorded", notes, "")
  scopes = _ScopeRequest(tuple(scope_measurements), all_scopes_min_fraction)
  path, cores = _read_trace(
      trace_dir,
      functools.partial(_read_cores, with_scopes=scopes.wanted),
      notes,
  )
  if cores is None:
    return _failed_window(notes.pop(), notes, path)
  problem = _trace_problem(cores)
  if problem:
    return _failed_window(problem, notes, path)

  device_set_problem = _check_device_set(
      {_core_device(core, cores_per_device) for core in cores},
      expected_devices,
  )
  if device_set_problem:
    return _failed_window(device_set_problem, notes, path)

  classifier = _Classifier(
      separator_prefix=separator_module,
      role_prefixes=tuple(sorted(name for name in role_modules or () if name))
      or None,
      engine_prefixes=tuple(
          prefix for prefix in engine_module_prefixes if prefix
      ),
      fingerprint_prefix=fingerprint_module,
  )
  if not any(
      classifier.kind(event.name) == _SEPARATOR
      for event in _flatten(trace.events for trace in cores.values())
  ):
    return _failed_window(
        "separator nonce not found (stale compile cache?): no module starts"
        f" with {separator_module}",
        notes,
        path,
    )

  windows_by_core: dict[str, _DeviceWindows] = {}
  for core in sorted(cores, key=_device_sort_key):
    windows, problem = _device_windows(
        core, cores[core], expected_samples, classifier
    )
    if windows is None:
      return _failed_window(problem, notes, path)
    windows_by_core[core] = windows
  timing = _window_timing_from_devices(
      windows_by_core,
      cores,
      path,
      notes,
      synchronized_start=synchronized_start,
      cores_per_device=cores_per_device,
  )
  if timing.failure_reason:
    return timing
  active = tuple(
      core
      for core in sorted(cores, key=_device_sort_key)
      if any(
          classifier.kind(event.name) != _SEPARATOR
          for event in cores[core].events
      )
  )
  requested: dict[str, ScopeTiming] = {}
  discovered: dict[str, ScopeTiming] = {}
  if scopes.wanted:
    bounds = {
        core: list(zip(windows.opened_ns, windows.closed_ns))
        for core, windows in windows_by_core.items()
    }
    requested, discovered = _time_scopes(
        scopes, cores, bounds, timing.samples_sec
    )
  return dataclasses.replace(
      timing,
      fingerprint_sec=timing.fingerprint_sec if fingerprint_module else [],
      active_cores=active,
      scopes=requested,
      discovered_scopes=discovered,
  )


def _join_window_blocks(
    timings: Sequence[WindowTiming], counts: Sequence[int]
) -> WindowTiming:
  """Joins the window timings of the blocks of one role, in block order.

  Args:
    timings: The timing of each block, in block order. Not empty.
    counts: The number of samples of each block, for messages.

  Returns:
    The joined timing, or a failed one if a block failed, if the blocks ran on
    different devices, or if a device ran other modules in one block than in
    the first block. Notes and reasons name the block when there is more than
    one.
  """
  if len(timings) == 1:
    return timings[0]
  notes: list[str] = []
  for block, timing in enumerate(timings):
    notes.extend(f"block {block}: {note}" for note in timing.notes)
  for block, timing in enumerate(timings):
    if timing.failure_reason:
      return _failed_window(
          f"block {block} ({counts[block]} samples): {timing.failure_reason}",
          notes,
          timing.trace_path,
      )
  first = timings[0]
  for block, timing in enumerate(timings[1:], start=1):
    if timing.device_modules != first.device_modules:
      return _failed_window(
          f"block {block} ran modules {timing.device_modules} but block 0 ran"
          f" {first.device_modules}",
          notes,
          timing.trace_path,
      )

  per_device = {
      device: _flatten(timing.per_device_sec[device] for timing in timings)
      for device in first.per_device_sec
  }
  synchronized = all(timing.synchronized for timing in timings)
  if synchronized:
    # Each block timed its samples from the latest start; the module times of
    # single devices would bring the launch skew back.
    samples_sec = _flatten(timing.samples_sec for timing in timings)
    setters = _flatten(timing.sample_devices for timing in timings)
  else:
    samples_sec, setters = _slowest(per_device)
  bounds: list[tuple[float, float]] = []
  if all(
      len(timing.sample_bounds_sec) == count
      for timing, count in zip(timings, counts)
  ):
    bounds = _flatten(timing.sample_bounds_sec for timing in timings)
  engine: set[str] = set()
  active: set[str] = set()
  for timing in timings:
    engine.update(timing.engine_modules)
    active.update(timing.active_cores)
  return WindowTiming(
      samples_sec=samples_sec,
      per_device_sec=per_device,
      timing_device=_most_frequent_device(setters),
      sample_devices=setters,
      synchronized=synchronized,
      sample_bounds_sec=bounds,
      device_modules=first.device_modules,
      modules_per_sample=first.modules_per_sample,
      engine_modules=tuple(sorted(engine)),
      engine_module_counts=_flatten(
          timing.engine_module_counts for timing in timings
      ),
      engine_sec=_flatten(timing.engine_sec for timing in timings),
      fingerprint_sec=_flatten(timing.fingerprint_sec for timing in timings),
      span_sec=_flatten(timing.span_sec for timing in timings),
      separator_sec=_flatten(timing.separator_sec for timing in timings),
      notes=notes,
      trace_path=first.trace_path,
      active_cores=tuple(sorted(active, key=_device_sort_key)),
      timed_cores=first.timed_cores,
      scopes=_join_scopes(
          [timing.scopes for timing in timings], keep_partial=True
      ),
      discovered_scopes=_join_scopes(
          [timing.discovered_scopes for timing in timings], keep_partial=False
      ),
  )


def _block_traces(
    results: dict[str, Any],
    role: str,
    expected_samples: int,
    paths_key: str = "trace_dirs",
) -> tuple[list[str], list[int], list[str]]:
  """Returns the trace directory and sample count of each block of a role.

  Args:
    results: See `annotate_results`.
    role: The role.
    expected_samples: See `annotate_results`.
    paths_key: The suffix of the results key that lists the trace of each
      block: `trace_dirs` for directories, `trace_paths` for files.

  Returns:
    The trace directories, the sample counts and the notes. The lists are
    empty if the role has no usable trace. A payload without block entries,
    as written before blocks existed, has one block in `{role}_trace_dir`
    that holds `expected_samples` samples. A payload with block entries that
    are malformed, or that do not add up to `expected_samples`, has no usable
    trace and never falls back to `{role}_trace_dir`.
  """
  trace_dirs = results.get(f"{role}_{paths_key}")
  counts = results.get(f"{role}_block_sample_counts")
  if trace_dirs is None:
    trace_dir = results.get(f"{role}_trace_dir")
    if counts is not None or not isinstance(trace_dir, str):
      return [], [], []
    return [trace_dir], [expected_samples], []
  if not (
      isinstance(trace_dirs, list)
      and trace_dirs
      and all(isinstance(path, str) for path in trace_dirs)
      and isinstance(counts, list)
      and len(counts) == len(trace_dirs)
      and all(
          isinstance(count, int) and not isinstance(count, bool) and count > 0
          for count in counts
      )
  ):
    return (
        [],
        [],
        [
            f"the block entries {paths_key} and block_sample_counts are"
            " malformed; no block is used"
        ],
    )
  if expected_samples and sum(counts) != expected_samples:
    note = (
        f"the blocks hold {sum(counts)} samples but {expected_samples} ran;"
        " no block is used"
    )
    return [], [], [note]
  return list(trace_dirs), list(counts), []


def read_device_execution_times_sec(
    trace_dir: str, expected_samples: int = 0, module_name: str = ""
) -> list[float]:
  """Returns `read_device_timing(...).samples_sec`, or [] if there is none.

  Args:
    trace_dir: The role's profile directory.
    expected_samples: Number of timed samples the harness ran, or 0.
    module_name: The benchmarked module, or "".

  Returns:
    One duration in seconds per sample, in execution order.
  """
  timing = read_device_timing(trace_dir, expected_samples, module_name)
  return timing.samples_sec if timing else []


def _role_prefixes(results: dict[str, Any], role: str) -> set[str] | None:
  """Returns the module-name prefixes of a role, or None if it has none.

  A role that manages its own jit boundary (`{role}_skip_jit`) may run any
  modules, so it has none, and every module that is not a separator or an
  engine module is the role's.

  Args:
    results: See `annotate_results`.
    role: The role.
  """
  if results.get(f"{role}_skip_jit"):
    return None
  module_name = results.get(f"{role}_module_name")
  if isinstance(module_name, str) and module_name:
    return {module_name}
  return None


def _expected_devices(results: dict[str, Any], role: str) -> set[str] | None:
  """Returns the device ids the role ran on, or None if they are not known."""
  devices = results.get(f"{role}_device_ids")
  if isinstance(devices, list) and devices:
    return {str(device) for device in devices}
  return None


def _cores_per_device(results: dict[str, Any], role: str) -> int:
  """Returns `{role}_cores_per_device`, or 1 if it is absent or invalid."""
  value = results.get(f"{role}_cores_per_device")
  if isinstance(value, int) and not isinstance(value, bool) and value > 0:
    return value
  return 1


def _scope_request(results: dict[str, Any]) -> tuple[_ScopeRequest, str]:
  """Returns the named scopes the run asks for, and why a part is ignored."""
  matchers = results.get("scope_measurements") or ()
  if not isinstance(matchers, (list, tuple)) or not all(
      isinstance(matcher, str) and matcher for matcher in matchers
  ):
    return _ScopeRequest(), "scope_measurements is not a list of names"
  fraction = results.get("all_scopes_min_fraction")
  if fraction is None:
    return _ScopeRequest(tuple(matchers)), ""
  if (
      isinstance(fraction, bool)
      or not isinstance(fraction, (int, float))
      or not 0 < fraction <= 1
  ):
    return (
        _ScopeRequest(tuple(matchers)),
        (
            f"all_scopes_min_fraction {fraction!r} is not in (0, 1]; no scope"
            " is discovered"
        ),
    )
  return _ScopeRequest(tuple(matchers), float(fraction)), ""


def _scope_results(
    request: _ScopeRequest,
    scopes: Mapping[str, ScopeTiming],
    discovered: Mapping[str, ScopeTiming],
) -> dict[str, Any]:
  """Returns `{role}_scope_measurements` as it is written to the results."""
  payload: dict[str, Any] = {
      "scopes": {name: timing.to_json() for name, timing in scopes.items()},
      "discovered_scopes": {
          name: timing.to_json() for name, timing in discovered.items()
      },
  }
  if request.min_fraction is not None:
    payload["all_scopes_min_fraction"] = request.min_fraction
  return payload


def _one_tensor_core_problem(
    results: dict[str, Any],
    role: str,
    active_cores: Sequence[str],
    timed_cores: Sequence[str],
) -> str:
  """Returns why a one-TensorCore role broke its rule, or "" if it did not.

  A role of an item that may use one TensorCore (`one_tensor_core` or
  `{role}_one_tensor_core` in the results) must be timed on one TensorCore,
  and no other TensorCore may run a module while it is profiled. Work that the
  role moves to another core, for example the other core of its chip, is not
  in its timed module, so it would look faster.

  Args:
    results: See `annotate_results`.
    role: The role.
    active_cores: The TensorCores that ran a module other than a separator.
    timed_cores: The TensorCores that were timed.
  """
  if not (
      results.get("one_tensor_core") or results.get(f"{role}_one_tensor_core")
  ):
    return ""
  if len(timed_cores) > 1:
    return (
        "the item may use one TensorCore, but the role was timed on"
        f" TensorCores {list(timed_cores)}"
    )
  others = sorted(set(active_cores) - set(timed_cores), key=_device_sort_key)
  if others:
    return (
        "the item may use one TensorCore, but TensorCores"
        f" {others} also ran modules while the role ran on {list(timed_cores)}"
    )
  return ""


def _record_failure(results: dict[str, Any], role: str, reason: str) -> None:
  """Records why the trace timing of a role failed."""
  results[f"{role}_timing_failure"] = reason
  failures = results.setdefault("timing_integrity_failures", {})
  failures.setdefault(role, []).append(f"FAIL_TIMING: {reason}")


def _annotate_window_role(
    results: dict[str, Any], role: str, expected_samples: int
) -> bool:
  """Adds the window timing of one role to `results`.

  Args:
    results: See `annotate_results`.
    role: A role whose `{role}_timing_mode` is "window".
    expected_samples: See `annotate_results`.

  Returns:
    Whether the role got trace times. A role that did not has a
    `{role}_timing_failure`.
  """
  if f"{role}_trace_paths" in results:
    paths, counts, notes = _block_traces(
        results, role, expected_samples, paths_key="trace_paths"
    )
  else:
    paths, counts, notes = _block_traces(results, role, expected_samples)
  if not paths:
    reason = notes[0] if notes else "the role has no trace"
    _record_failure(results, role, reason)
    return False
  separator = results.get(f"{role}_separator_module")
  fingerprint = results.get(f"{role}_fingerprint_module")
  if not isinstance(fingerprint, str):
    fingerprint = ""
  scopes, scope_note = _scope_request(results)
  read = functools.partial(
      read_window_timing,
      separator_module=separator if isinstance(separator, str) else "",
      role_modules=_role_prefixes(results, role),
      engine_module_prefixes=DEFAULT_ENGINE_MODULE_PREFIXES,
      expected_devices=_expected_devices(results, role),
      # A role over a mesh starts each sample on its devices one after the
      # other; see `read_window_timing`.
      synchronized_start=bool(results.get(f"{role}_mesh_device_count")),
      cores_per_device=_cores_per_device(results, role),
      scope_measurements=scopes.matchers,
      all_scopes_min_fraction=scopes.min_fraction,
      # The output fingerprint after each sample is the engine's own work.
      fingerprint_module=fingerprint,
  )
  timing = _join_window_blocks(
      [read(path, count) for path, count in zip(paths, counts)], counts
  )
  timing_notes = list(timing.notes) + ([scope_note] if scope_note else [])
  if timing.separator_sec:
    results[f"{role}_separator_median_us"] = timing.separator_median_us
  if not timing.failure_reason:
    problem = _one_tensor_core_problem(
        results, role, timing.active_cores, timing.timed_cores
    )
    if problem:
      timing_notes.append(problem)
      timing = dataclasses.replace(timing, failure_reason=problem)
  if timing_notes:
    results[f"{role}_timing_notes"] = timing_notes
  if timing.active_cores:
    results[f"{role}_active_tensor_cores"] = list(timing.active_cores)
  if timing.failure_reason:
    _record_failure(results, role, timing.failure_reason)
    return False
  results[f"{role}_trace_matched_execution_times_sec"] = timing.samples_sec
  if timing.synchronized:
    # The rule before the synchronized start, for side-by-side reports.
    results[f"{role}_slowest_device_execution_times_sec"] = [
        max(row) for row in zip(*timing.per_device_sec.values())
    ]
  results[f"{role}_timing_device"] = timing.timing_device
  results[f"{role}_timing_module"] = list(timing.module_names)
  results[f"{role}_modules_per_sample"] = timing.modules_per_sample
  results[f"{role}_engine_modules"] = timing.engine_module_counts
  results[f"{role}_engine_times_sec"] = timing.engine_sec
  if fingerprint:
    # Only a role with a fingerprint module has the key, so other results keep
    # their key set.
    results[f"{role}_fingerprint_times_sec"] = timing.fingerprint_sec
  results[f"{role}_window_span_sec"] = timing.span_sec
  if len(timing.per_device_sec) > 1:
    results[f"{role}_device_execution_times_sec"] = timing.per_device_sec
  if scopes.wanted:
    results[f"{role}_scope_measurements"] = _scope_results(
        scopes, timing.scopes, timing.discovered_scopes
    )
  return True


def _annotate_module_role(
    results: dict[str, Any], role: str, expected_samples: int
) -> bool:
  """Adds the module-mode timing of one role to `results`.

  Args:
    results: See `annotate_results`.
    role: A role in module mode.
    expected_samples: See `annotate_results`.

  Returns:
    Whether the role got trace times.
  """
  trace_dirs, counts, notes = _block_traces(results, role, expected_samples)
  scopes, scope_note = _scope_request(results)
  separator = results.get(f"{role}_separator_module")
  options = _ModuleOptions(
      separator_module=separator
      if isinstance(separator, str) and separator
      else SEPARATOR_MODULE,
      cores_per_device=_cores_per_device(results, role),
      scopes=scopes,
  )
  timing = None
  if trace_dirs:
    module_name = results.get(f"{role}_module_name")
    timing, notes = _read_block_timing(
        trace_dirs,
        counts,
        module_name if isinstance(module_name, str) else "",
        options,
    )
  if scope_note:
    notes = list(notes) + [scope_note]
  if timing is not None:
    results[f"{role}_active_tensor_cores"] = list(timing.active_cores)
    problem = _one_tensor_core_problem(
        results, role, timing.active_cores, timing.timed_cores
    )
    if problem:
      notes = list(notes) + [problem]
      _record_failure(results, role, problem)
      timing = None
  if notes:
    results[f"{role}_timing_notes"] = list(notes)
  if timing is None:
    return False
  expected_devices = _expected_devices(results, role)
  if expected_devices is not None:
    # A role with a mesh: every device of the mesh must hold every sample, as
    # in window mode. A device left out would hide part of the work.
    problem = _check_device_set(set(timing.per_device_sec), expected_devices)
    if problem:
      _record_failure(results, role, problem)
      return False
  results[f"{role}_trace_matched_execution_times_sec"] = timing.samples_sec
  results[f"{role}_timing_device"] = timing.timing_device
  results[f"{role}_timing_module"] = [timing.module_name]
  # Checked against the reference by the worker, as in window mode.
  results[f"{role}_engine_times_sec"] = timing.engine_sec
  results[f"{role}_engine_modules"] = timing.engine_modules
  if len(timing.per_device_sec) > 1:
    results[f"{role}_device_execution_times_sec"] = timing.per_device_sec
  if scopes.wanted:
    results[f"{role}_scope_measurements"] = _scope_results(
        scopes, timing.scopes, timing.discovered_scopes
    )
  return True


def timing_mode(results: dict[str, Any], role: str) -> str:
  """Returns the timing mode of a role: "window" if recorded, else "module"."""
  mode = results.get(f"{role}_timing_mode")
  return (
      TIMING_MODE_WINDOW if mode == TIMING_MODE_WINDOW else TIMING_MODE_MODULE
  )


def _drop_trace_times(
    results: dict[str, Any], roles: Sequence[str], timed: Sequence[str]
) -> None:
  """Removes the trace times of `timed` because some role has none.

  Device times of one role must never be compared with wall-clock times of
  another, so either every role has trace times or no role has. Every key
  that holds a time or a detail of the trace timing goes, so that nothing
  reads a part of it.

  Args:
    results: See `annotate_results`.
    roles: All roles.
    timed: The roles that got trace times.
  """
  missing = [role for role in roles if role not in timed]
  for role in timed:
    for key in _TRACE_RESULT_KEYS:
      results.pop(f"{role}_{key}", None)
    results.setdefault(f"{role}_timing_notes", []).append(
        f"roles {missing} have no trace times, so no role reports trace times"
    )


def annotate_results(
    results: dict[str, Any],
    roles: Sequence[str],
    expected_samples: int | None = None,
) -> list[str]:
  """Adds trace-derived timing to a results payload.

  Each role is read in the mode its `{role}_timing_mode` names: "window", or
  "module" when the entry is absent (see the module docstring).

  For each role whose trace can be read, this adds:

    * `{role}_trace_matched_execution_times_sec`: the reported time of each
      sample.
    * `{role}_timing_device`: the JAX device that set those times most often.
    * `{role}_timing_module`: the list of XLA modules whose executions were
      timed: one module in module mode, the counted modules in window mode.
    * `{role}_engine_modules`: for each sample, the engine modules that ran for
      it, as a dict from module name to count.
    * `{role}_engine_times_sec`: for each sample, the time of those modules.
    * `{role}_device_execution_times_sec`: each JAX device's times, keyed by
      device id. Only when more than one device was used.
    * `{role}_active_tensor_cores`: every TensorCore id that ran a module other
      than a separator during the role's blocks.
    * `{role}_scope_measurements`: the named-scope times, when the results ask
      for them (see below).

  In window mode, it also adds `{role}_modules_per_sample`,
  `{role}_window_span_sec` and `{role}_separator_median_us`, and
  `{role}_slowest_device_execution_times_sec` for a synchronized role. A role
  with a `{role}_fingerprint_module` also gets
  `{role}_fingerprint_times_sec`: for each sample, the time of its
  fingerprint modules, which is not in `{role}_engine_times_sec`. A role
  whose window timing fails gets `{role}_timing_failure` and an entry in
  `timing_integrity_failures`, and no times: window mode never falls back to
  wall clock.

  For each role with a trace directory, this also adds
  `{role}_timing_notes` when a device, module or block was not used, or when
  the trace gave no timing at all.

  Trace times are all or nothing: if one role has none, no role keeps them,
  so the summarizer never pairs device times with wall-clock times.

  A role that ran in blocks has one trace per block. Each block is read with
  its own sample count, and the blocks are joined in order (see
  `_read_block_timing`). A block that cannot be read leaves the role without
  trace times.

  Args:
    results: The dictionary from `eval_jax_lib.profile_funcs`, modified in
      place. Each role's traces are read from its `{role}_trace_paths` (window
      mode only) or `{role}_trace_dirs` entries with
      `{role}_block_sample_counts`, or from `{role}_trace_dir` when those are
      absent, so this stays consistent with wherever the harness chose to write.
      Its module is read from `{role}_module_name`, its separator from
      `{role}_separator_module`, its devices from `{role}_device_ids`, and the
      TensorCores of each device from `{role}_cores_per_device` (default 1).
      Named scopes are timed when `scope_measurements` (a list of names, or
      regexes with `SCOPE_REGEX_PREFIX`) or `all_scopes_min_fraction` (in (0,
      1]) is set. A role is held to one TensorCore when `one_tensor_core` or
      `{role}_one_tensor_core` is true: it fails when it was timed on more than
      one TensorCore, or when another TensorCore ran a module.
    roles: Roles that were profiled.
    expected_samples: Number of timed samples the harness ran. If None, it is
      read from `results["num_executions"]`. Pass it explicitly: without it, a
      device that holds extra executions sets the count, and the devices that
      hold the right count are left out.

  Returns:
    The roles whose own traces gave times, in `roles` order. It includes a
    role whose times were then dropped because another role had none, so the
    caller can fail only the roles that had no times of their own.
  """
  if expected_samples is None:
    expected_samples = int(results.get("num_executions", 0) or 0)
  timed: list[str] = []
  for role in roles:
    mode = timing_mode(results, role)
    if mode == TIMING_MODE_WINDOW:
      ok = _annotate_window_role(results, role, expected_samples)
    else:
      ok = _annotate_module_role(results, role, expected_samples)
    if ok:
      timed.append(role)
  if len(timed) != len(roles):
    _drop_trace_times(results, roles, timed)
  return timed
