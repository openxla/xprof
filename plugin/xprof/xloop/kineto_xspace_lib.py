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
"""Turns a PyTorch profiler (Kineto) trace of CUDA work into an XSpace.

`torch.profiler` writes a Chrome trace: CUPTI device activities (kernels,
memsets, memcpys) and the host events that launched them. The engine's reader,
`trace_timing_lib`, reads XSpaces. This module writes one `/device:GPU:<n>`
plane per CUDA device, each with one `XLA Modules` line, so the reader times
CUDA samples by separator windows without a change.

The engine marks the work of each sample and each separator with a host range
(`torch.profiler.record_function`) named by `range_name`. A device activity is
charged to a range in this order:

1.  By its CUPTI correlation id: the launch call on the host (for example
    `cudaLaunchKernel` or `cudaGraphLaunch`) lies inside the innermost engine
    range of its thread. This works when the callable opens ranges of its own,
    such as torch.compile's `## Call CompiledFxGraph ##`: Kineto puts only the
    innermost range on the device timeline, so that range hides the engine one
    there.
2.  Otherwise by the innermost engine range on the device timeline that
    contains it.
3.  Otherwise it is not charged, and it is written as `unattributed/<kernel>`.

All activities of one separator range become one event, named after the range,
so a separator that runs several kernels is still one separator. Every other
activity becomes an event of its own, named `<range>/<kernel>`. The reader sums
the durations of a window's events (busy time) and reports their span.

The XSpace is encoded by hand, field by field, so the module needs no protobuf
runtime: the open-source wheel does not ship the XPlane message classes.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import gzip
import itertools
import json
import math
import os
import time
from typing import Any

# Host range name prefixes; see `range_name`.
ROLE_RANGE_PREFIX = "xloop.role/"
SEPARATOR_RANGE_PREFIX = "xloop.sep/"
_RANGE_PREFIXES = (ROLE_RANGE_PREFIX, SEPARATOR_RANGE_PREFIX)
# The kinds that `range_name` accepts, as in `eval_torch_tpu_lib`.
ROLE = "role"
SEPARATOR = "separator"

# Mirrors the XPlane schema (xplane_schema.cc) and the engine reader.
_GPU_PLANE_PREFIX = "/device:GPU:"
_MODULE_LINE_NAME = "XLA Modules"
_TRACE_SUFFIX = ".xplane.pb"
UNATTRIBUTED = "unattributed"

# Kineto categories of device activities, and of the host events that
# launch them.
_DEVICE_CATEGORIES = frozenset({"kernel", "gpu_memset", "gpu_memcpy"})
_LAUNCH_CATEGORIES = frozenset({"cuda_runtime", "cuda_driver"})
_HOST_RANGE_CATEGORY = "user_annotation"
_DEVICE_RANGE_CATEGORY = "gpu_user_annotation"
# Kineto writes microseconds with three decimals. Containment checks allow
# this much rounding.
_TOLERANCE_US = 0.002
_MAX_KERNEL_NAME = 96
_PICOSECONDS_PER_MICROSECOND = 1_000_000
_NANOSECONDS_PER_MICROSECOND = 1_000

_run_counter = itertools.count()


def range_name(kind: str, name: str) -> str:
  """Returns the host range name that marks a role or a separator call.

  Args:
    kind: `ROLE` or `SEPARATOR`.
    name: The module name prefix that the results report, such as
      `xloop_reference_<nonce>`.

  Returns:
    `xloop.role/<name>` or `xloop.sep/<name>`.

  Raises:
    ValueError: If `kind` is neither.
  """
  if kind == ROLE:
    return f"{ROLE_RANGE_PREFIX}{name}"
  if kind == SEPARATOR:
    return f"{SEPARATOR_RANGE_PREFIX}{name}"
  raise ValueError(f"unknown range kind {kind!r}")


@dataclasses.dataclass(frozen=True)
class PlaneStats:
  """How the device activities of one plane were charged.

  Attributes:
    activities: Kernels, memsets and memcpys on the device.
    by_correlation: Charged by the host range around their launch.
    by_device_range: Charged by a device range only.
    unattributed: Charged to no engine range.
    separators: Separator events written.
  """

  activities: int
  by_correlation: int
  by_device_range: int
  unattributed: int
  separators: int


@dataclasses.dataclass(frozen=True)
class _Range:
  """One engine range."""

  name: str
  start_us: float
  end_us: float

  @property
  def is_separator(self) -> bool:
    return self.name.startswith(SEPARATOR_RANGE_PREFIX)

  @property
  def module(self) -> str:
    """The range name without its prefix."""
    for prefix in _RANGE_PREFIXES:
      if self.name.startswith(prefix):
        return self.name[len(prefix) :]
    return self.name


def _is_engine_range(event: Mapping[str, Any]) -> bool:
  return str(event.get("name", "")).startswith(_RANGE_PREFIXES)


def _innermost(
    ranges: Sequence[_Range], start_us: float, end_us: float
) -> _Range | None:
  """Returns the shortest range that holds [start_us, end_us], or None."""
  best = None
  for candidate in ranges:
    if candidate.start_us > start_us + _TOLERANCE_US:
      break
    if (
        candidate.start_us - _TOLERANCE_US <= start_us
        and end_us <= candidate.end_us + _TOLERANCE_US
    ):
      if best is None or (
          candidate.end_us - candidate.start_us < best.end_us - best.start_us
      ):
        best = candidate
  return best


class _InnermostFinder:
  """Answers `_innermost` for queries in order of their start, in one sweep.

  `_innermost` scans every range from the first one on each call, so R ranges
  and M queries take O(R * M) time. This keeps a cursor into the ranges and the
  ranges that can still hold a query, so a query costs only the ranges that
  overlap it. Each answer is the one `_innermost` gives, ties included.
  """

  def __init__(self, ranges: Sequence[_Range]) -> None:
    """Initializes the finder.

    Args:
      ranges: The ranges, sorted by start, as `_innermost` takes them.
    """
    self._ranges = ranges
    # `ranges[:_next]` holds every range that `_innermost` reads for the
    # last query: it stops at the first range that starts after the query.
    self._next = 0
    # The ranges of `ranges[:_next]` that can still hold a query, in order.
    self._active: list[_Range] = []
    self._last_start_us = -math.inf

  def find(self, start_us: float, end_us: float) -> _Range | None:
    """Returns `_innermost(ranges, start_us, end_us)`.

    Args:
      start_us: The start of the query.
      end_us: The end of the query.

    Returns:
      The shortest range that holds [start_us, end_us], or None.
    """
    if not self._last_start_us <= start_us <= end_us:
      # Out of order, a negative duration or NaN: the sweep may have dropped
      # a range that holds this query, so scan them all.
      return _innermost(self._ranges, start_us, end_us)
    self._last_start_us = start_us
    limit_us = start_us + _TOLERANCE_US
    while self._next < len(self._ranges) and not (
        self._ranges[self._next].start_us > limit_us
    ):
      self._active.append(self._ranges[self._next])
      self._next += 1
    best = None
    active = []
    for candidate in self._active:
      if candidate.end_us + _TOLERANCE_US < start_us:
        # Ends before this query, so before every later one, whose end is
        # not before its start.
        continue
      active.append(candidate)
      if (
          candidate.start_us - _TOLERANCE_US <= start_us
          and end_us <= candidate.end_us + _TOLERANCE_US
      ):
        if best is None or (
            candidate.end_us - candidate.start_us < best.end_us - best.start_us
        ):
          best = candidate
    self._active = active
    return best


def _to_range(event: Mapping[str, Any]) -> _Range:
  start = float(event["ts"])
  return _Range(str(event["name"]), start, start + float(event.get("dur", 0)))


def _host_ranges_by_correlation(
    events: Iterable[Mapping[str, Any]],
) -> dict[Any, _Range]:
  """Maps each launch's correlation id to the engine range around it."""
  ranges: dict[Any, list[_Range]] = collections.defaultdict(list)
  launches: list[Mapping[str, Any]] = []
  for event in events:
    category = event.get("cat")
    if category == _HOST_RANGE_CATEGORY and _is_engine_range(event):
      ranges[(event.get("pid"), event.get("tid"))].append(_to_range(event))
    elif category in _LAUNCH_CATEGORIES:
      launches.append(event)
  for thread_ranges in ranges.values():
    thread_ranges.sort(key=lambda r: r.start_us)
  # (correlation, thread, start) of each launch, in trace order.
  queries: list[tuple[Any, Any, float]] = []
  for launch in launches:
    correlation = launch.get("args", {}).get("correlation")
    if correlation is None:
      continue
    thread = (launch.get("pid"), launch.get("tid"))
    queries.append((correlation, thread, float(launch["ts"])))
  finders = {
      thread: _InnermostFinder(thread_ranges)
      for thread, thread_ranges in ranges.items()
  }
  matches: list[_Range | None] = [None] * len(queries)
  # The launches of each thread in order of their start, for the sweep.
  for index in sorted(range(len(queries)), key=lambda i: queries[i][2]):
    _, thread, start = queries[index]
    finder = finders.get(thread)
    if finder is not None:
      matches[index] = finder.find(start, start)
  found: dict[Any, _Range] = {}
  # In trace order, so that of two launches with one correlation id, the
  # later one wins, as before.
  for (correlation, _, _), match in zip(queries, matches):
    if match is not None:
      found[correlation] = match
  return found


def _kernel_label(name: str) -> str:
  """Returns a short label for a kernel: its name without the signature."""
  label = name.split("(", 1)[0].strip() or name
  return label[:_MAX_KERNEL_NAME]


def _device_of(event: Mapping[str, Any]) -> int:
  device = event.get("args", {}).get("device", event.get("pid", 0))
  return int(device)


@dataclasses.dataclass
class _PlaneEvents:
  """The events of one device plane, before encoding."""

  events: list[tuple[float, float, str]] = dataclasses.field(
      default_factory=list
  )
  stats: PlaneStats | None = None


def _plane_events(
    activities: Sequence[Mapping[str, Any]],
    device_ranges: Sequence[_Range],
    host_ranges: Mapping[Any, _Range],
) -> _PlaneEvents:
  """Charges the activities of one device to ranges and names the events."""
  separators: dict[tuple[str, float], list[float]] = {}
  events: list[tuple[float, float, str]] = []
  by_correlation = by_device_range = unattributed = 0
  device_finder = _InnermostFinder(device_ranges)
  for activity in sorted(activities, key=lambda e: float(e["ts"])):
    start = float(activity["ts"])
    end = start + float(activity.get("dur", 0))
    owner = host_ranges.get(activity.get("args", {}).get("correlation"))
    if owner is not None:
      by_correlation += 1
    else:
      owner = device_finder.find(start, end)
      if owner is not None:
        by_device_range += 1
    label = _kernel_label(str(activity.get("name", "")))
    if owner is None:
      unattributed += 1
      events.append((start, end, f"{UNATTRIBUTED}/{label}"))
    elif owner.is_separator:
      span = separators.setdefault((owner.name, owner.start_us), [start, end])
      span[0], span[1] = min(span[0], start), max(span[1], end)
    else:
      events.append((start, end, f"{owner.module}/{label}"))
  for (name, _), (start, end) in separators.items():
    events.append((start, end, name[len(SEPARATOR_RANGE_PREFIX) :]))
  events.sort(key=lambda e: (e[0], e[1]))
  return _PlaneEvents(
      events=events,
      stats=PlaneStats(
          activities=len(activities),
          by_correlation=by_correlation,
          by_device_range=by_device_range,
          unattributed=unattributed,
          separators=len(separators),
      ),
  )


def _varint(value: int) -> bytes:
  """Encodes a protobuf varint; negative values take ten bytes."""
  value &= (1 << 64) - 1
  out = bytearray()
  while True:
    byte = value & 0x7F
    value >>= 7
    if value:
      out.append(byte | 0x80)
    else:
      out.append(byte)
      return bytes(out)


def _int_field(number: int, value: int) -> bytes:
  return _varint(number << 3) + _varint(value) if value else b""


def _bytes_field(number: int, value: bytes) -> bytes:
  return _varint((number << 3) | 2) + _varint(len(value)) + value


def _encode_plane(plane_id: int, plane: _PlaneEvents) -> bytes:
  """Encodes one XPlane with one `XLA Modules` line."""
  metadata_ids: dict[str, int] = {}
  base_us = plane.events[0][0] if plane.events else 0.0
  base_ns = int(base_us * _NANOSECONDS_PER_MICROSECOND)
  encoded_events = bytearray()
  for start, end, name in plane.events:
    metadata_id = metadata_ids.setdefault(name, len(metadata_ids) + 1)
    offset_ps = round(
        (start - base_ns / _NANOSECONDS_PER_MICROSECOND)
        * _PICOSECONDS_PER_MICROSECOND
    )
    duration_ps = round((end - start) * _PICOSECONDS_PER_MICROSECOND)
    event = (
        _int_field(1, metadata_id)
        + _int_field(2, offset_ps)
        + _int_field(3, duration_ps)
    )
    encoded_events += _bytes_field(4, event)
  line = (
      _int_field(1, 1)
      + _bytes_field(2, _MODULE_LINE_NAME.encode())
      + _int_field(3, base_ns)
      + bytes(encoded_events)
  )
  out = bytearray(_int_field(1, plane_id))
  out += _bytes_field(2, f"{_GPU_PLANE_PREFIX}{plane_id}".encode())
  out += _bytes_field(3, line)
  for name, metadata_id in metadata_ids.items():
    metadata = _int_field(1, metadata_id) + _bytes_field(2, name.encode())
    entry = _int_field(1, metadata_id) + _bytes_field(2, metadata)
    out += _bytes_field(4, entry)
  return bytes(out)


def convert(trace: Mapping[str, Any]) -> tuple[bytes, dict[str, PlaneStats]]:
  """Converts a Kineto Chrome trace into a serialized XSpace.

  Args:
    trace: The parsed JSON of `torch.profiler.profile.export_chrome_trace`.

  Returns:
    The XSpace bytes, and how the activities of each plane were charged, keyed
    by plane name.
  """
  events = [
      event
      for event in trace.get("traceEvents", ())
      if isinstance(event, Mapping) and event.get("ph") == "X"
  ]
  host_ranges = _host_ranges_by_correlation(events)
  activities: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
  device_ranges: dict[int, list[_Range]] = collections.defaultdict(list)
  for event in events:
    category = event.get("cat")
    if category in _DEVICE_CATEGORIES:
      activities[_device_of(event)].append(event)
    elif category == _DEVICE_RANGE_CATEGORY and _is_engine_range(event):
      device_ranges[_device_of(event)].append(_to_range(event))
  space = bytearray()
  stats: dict[str, PlaneStats] = {}
  for device in sorted(activities):
    ranges = sorted(device_ranges[device], key=lambda r: r.start_us)
    plane = _plane_events(activities[device], ranges, host_ranges)
    space += _bytes_field(1, _encode_plane(device, plane))
    if plane.stats is not None:
      stats[f"{_GPU_PLANE_PREFIX}{device}"] = plane.stats
  return bytes(space), stats


def read_chrome_trace(path: str) -> dict[str, Any]:
  """Reads a Kineto Chrome trace, plain or gzipped JSON."""
  with open(path, "rb") as f:
    data = f.read()
  if data[:2] == b"\x1f\x8b":
    data = gzip.decompress(data)
  return json.loads(data)


def write_trace(
    trace_path: str, run_dir: str, host: str = "localhost"
) -> tuple[str, dict[str, PlaneStats]]:
  """Converts a Kineto trace file and writes it in the profiler layout.

  The XSpace goes to `<run_dir>/plugins/profile/<run>/<host>.xplane.pb`, where
  `trace_timing_lib.find_trace_file` finds it. `<run>` is new for every call,
  so two captures within one second do not overwrite each other.

  Args:
    trace_path: The Chrome trace that `export_chrome_trace` wrote.
    run_dir: The capture directory of the block.
    host: The host name in the file name.

  Returns:
    The path of the XSpace file, and the charge statistics per plane.
  """
  space, stats = convert(read_chrome_trace(trace_path))
  run = (
      f"{time.strftime('%Y_%m_%d_%H_%M_%S', time.gmtime())}"
      f"_{os.getpid()}_{next(_run_counter)}"
  )
  stamp_dir = os.path.join(run_dir, "plugins", "profile", run)
  os.makedirs(stamp_dir, exist_ok=True)
  path = os.path.join(stamp_dir, f"{host}{_TRACE_SUFFIX}")
  with open(path, "wb") as f:
    f.write(space)
  return path, stats
