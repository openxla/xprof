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
"""Tests for trace_timing_lib.

The fixtures here reproduce the structure observed on a real Cloud TPU v6e-8:
a `/device:TPU:0` plane carrying an `XLA Modules` line, on which samples of the
benchmarked computation alternate with `jit_dummy_op` separators.
"""

import bisect
import os
import random
import statistics
from typing import Any

from absl.testing import absltest

from tensorflow.tsl.profiler.protobuf import xplane_pb2  # pylint: disable=g-direct-tensorflow-import
from xprof.xloop import trace_timing_lib


def _add_device_plane(
    space: xplane_pb2.XSpace,
    module_durations_ps,
    *,
    plane_name: str = "/device:TPU:0",
    line_name: str = "XLA Modules",
    module_name: str = "jit__softmax(123)",
    separators: bool = True,
    line_timestamp_ns: int = 1_000,
) -> None:
  """Adds one device plane in the layout `trace_context` produces.

  Args:
    space: The trace to add the plane to.
    module_durations_ps: Duration of each benchmarked sample, in picoseconds.
    plane_name: Name of the plane to place the events on.
    line_name: Name of the line to place the events on.
    module_name: Event name used for the benchmarked samples.
    separators: Whether to interpose `jit_dummy_op` events between samples, as
      the harness does.
    line_timestamp_ns: Line base timestamp, which offsets are relative to.
  """
  plane = space.planes.add()
  plane.name = plane_name
  plane.event_metadata[1].id = 1
  plane.event_metadata[1].name = module_name
  plane.event_metadata[2].id = 2
  plane.event_metadata[2].name = "jit_dummy_op(999)"

  line = plane.lines.add()
  line.name = line_name
  line.timestamp_ns = line_timestamp_ns

  offset = 0
  for index, duration in enumerate(module_durations_ps):
    if separators and index:
      event = line.events.add()
      event.metadata_id = 2
      event.offset_ps = offset
      event.duration_ps = 28_000_000  # ~28us, as measured on v6e.
      offset += 28_000_000
    event = line.events.add()
    event.metadata_id = 1
    event.offset_ps = offset
    event.duration_ps = duration
    offset += duration


def _save(directory: str, space: xplane_pb2.XSpace) -> str:
  """Writes `space` where `trace_context` would, and returns the path."""
  run_dir = os.path.join(directory, "plugins", "profile", "run0")
  os.makedirs(run_dir, exist_ok=True)
  path = os.path.join(run_dir, "host.xplane.pb")
  with open(path, "wb") as handle:
    handle.write(space.SerializeToString())
  return path


def _write_trace(directory: str, module_durations_ps, **kwargs) -> str:
  """Writes a synthetic one-device trace; see `_add_device_plane`."""
  space = xplane_pb2.XSpace()
  _add_device_plane(space, module_durations_ps, **kwargs)
  return _save(directory, space)


def _write_multi_device_trace(directory: str, durations_by_device) -> str:
  """Writes a trace with one plane per device id in `durations_by_device`."""
  space = xplane_pb2.XSpace()
  for device, durations in durations_by_device.items():
    _add_device_plane(space, durations, plane_name=f"/device:TPU:{device}")
  return _save(directory, space)


def _add_plane_events(
    space: xplane_pb2.XSpace,
    device: str,
    events,
) -> None:
  """Adds one device plane that holds the given module executions in order.

  Args:
    space: The trace to add the plane to.
    device: The device id, the part of the plane name after `/device:TPU:`.
    events: `(module event name, duration in picoseconds)` pairs, in execution
      order.
  """
  plane = space.planes.add()
  plane.name = f"/device:TPU:{device}"
  ids: dict[str, int] = {}
  line = plane.lines.add()
  line.name = "XLA Modules"
  line.timestamp_ns = 1_000
  offset = 0
  for name, duration in events:
    if name not in ids:
      ids[name] = len(ids) + 1
      plane.event_metadata[ids[name]].id = ids[name]
      plane.event_metadata[ids[name]].name = name
    event = line.events.add()
    event.metadata_id = ids[name]
    event.offset_ps = offset
    event.duration_ps = duration
    offset += duration + 1_000_000


_MATMUL = "jit__matmul(11694009845663015448)"
_SLICE = "jit__multi_slice(1516952095172282025)"
_DUMMY = "jit_dummy_op(4086281167137480546)"
_SOFTMAX = "jit__softmax(123)"


def _sharded_sample_events(matmul_durations_ps, with_slice: bool):
  """Events of one device for a sharded run, as recorded on a TPU7x host.

  Args:
    matmul_durations_ps: Duration of the benchmarked module in each sample.
    with_slice: Whether each sample also runs a `jit__multi_slice` input move
      before the benchmarked module, as device 0 does on that host.

  Returns:
    `(name, duration)` pairs with a separator between samples.
  """
  events = []
  for index, duration in enumerate(matmul_durations_ps):
    if index:
      events.append((_DUMMY, 26_000_000))
    if with_slice:
      events.append((_SLICE, 44_000_000))
    events.append((_MATMUL, duration))
  return events


class ModuleMatchesPrefixTest(absltest.TestCase):

  def test_older_split_form(self):
    match = trace_timing_lib.module_matches_prefix
    self.assertTrue(match("ref_module_L12_split0_fwd", "ref_module_L"))
    self.assertTrue(match("ref_module_L12_split0_fwd", "ref_module_L12_split"))
    self.assertTrue(match("xloop_sep_0123_split1_fwd", "xloop_sep_0123_split"))
    self.assertFalse(match("ref_module_L13_split0_fwd", "ref_module_L12_split"))

  def test_newer_tt_jit_form(self):
    match = trace_timing_lib.module_matches_prefix
    sep = "xloop_torch_separator_8a8bde94913f331d_L"
    self.assertTrue(match(f"tt_jit_{sep}12C0_start_add", sep))
    self.assertTrue(
        match("tt_jit_reference_code_L120C0_forward_cat", "reference_code_L")
    )
    self.assertTrue(
        match(
            "tt_jit_reference_code_L120C0_forward_cat",
            "reference_code_L120_split",
        )
    )

  def test_stays_strict(self):
    match = trace_timing_lib.module_matches_prefix
    sep = "xloop_torch_separator_8a8bde94913f331d_L"
    # Another nonce, another line, another file, an empty prefix.
    self.assertFalse(
        match("tt_jit_xloop_torch_separator_cf328a2ead058c89_L12C0_x", sep)
    )
    self.assertFalse(
        match(
            "tt_jit_reference_code_L121C0_forward_cat",
            "reference_code_L120_split",
        )
    )
    self.assertFalse(
        match(
            "tt_jit_reference_code_L120Cx_forward", "reference_code_L120_split"
        )
    )
    self.assertFalse(
        match("tt_jit_fingerprint_lib_L1133C0_cat", "reference_code_L")
    )
    self.assertFalse(match("tt_jit_reference_code_L1C0_f", ""))
    # The leading part is only dropped from the name, never from the middle.
    self.assertFalse(
        match("x_tt_jit_reference_code_L1C0_f", "reference_code_L")
    )
    # A prefix that has the leading part itself is matched as it is.
    self.assertTrue(match("tt_jit_to_copy", "tt_jit_to_copy"))
    self.assertFalse(match("to_copy", "tt_jit_to_copy"))

  def test_the_leading_part_can_be_kept(self):
    match = trace_timing_lib.module_matches_prefix
    name = "tt_jit_jit__identity_fn_L5C0_x"
    self.assertTrue(match(name, "jit__identity_fn"))
    self.assertFalse(match(name, "jit__identity_fn", strip_jit_prefix=False))
    self.assertTrue(
        match("tt_jit_to_copy", "tt_jit_to_copy", strip_jit_prefix=False)
    )


class ModuleBaseNameTest(absltest.TestCase):

  def test_removes_the_program_id(self):
    self.assertEqual(trace_timing_lib.module_base_name(_MATMUL), "jit__matmul")

  def test_keeps_a_name_without_a_program_id(self):
    self.assertEqual(
        trace_timing_lib.module_base_name("jit_f(abc)"), "jit_f(abc)"
    )
    self.assertEqual(trace_timing_lib.module_base_name("jit_f"), "jit_f")


class FindTraceFileTest(absltest.TestCase):

  def test_returns_none_for_missing_directory(self):
    self.assertIsNone(
        trace_timing_lib.find_trace_file("/nonexistent/profile/dir")
    )

  def test_returns_none_when_no_trace_present(self):
    self.assertIsNone(
        trace_timing_lib.find_trace_file(self.create_tempdir().full_path)
    )

  def test_finds_trace_nested_under_run_directory(self):
    directory = self.create_tempdir().full_path
    path = _write_trace(directory, [1_000_000])
    self.assertEqual(trace_timing_lib.find_trace_file(directory), path)

  def test_prefers_newest_when_directory_reused_across_runs(self):
    directory = self.create_tempdir().full_path
    old = os.path.join(directory, "plugins", "profile", "run_old")
    os.makedirs(old)
    stale = os.path.join(old, "host.xplane.pb")
    with open(stale, "wb") as handle:
      handle.write(b"")
    os.utime(stale, (1, 1))
    fresh = _write_trace(directory, [1_000_000])
    self.assertEqual(trace_timing_lib.find_trace_file(directory), fresh)


class CountTimedModuleExecutionsTest(absltest.TestCase):

  def test_counts_the_modules_of_a_torch_tpu_trace(self):
    # The planes, lines and module names of a torch_tpu capture on a v6e.
    space = xplane_pb2.XSpace()
    space.planes.add().name = "/host:metadata"
    _add_plane_events(
        space,
        "0",
        [
            ("tt_jit_xloop_torch_separator_8a8b_L12C0_start_add(30)", 28_000),
            ("tt_jit_custom_code_L120C0_forward_cat(10)", 2_000_000),
            ("tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat(76)", 9_000),
        ],
    )
    space.planes.add().name = "/device:CUSTOM:Megascale Trace"
    directory = self.create_tempdir().full_path
    _save(directory, space)
    self.assertEqual(
        trace_timing_lib.count_timed_module_executions(directory), (3, "")
    )

  def test_a_device_plane_without_modules_counts_none(self):
    space = xplane_pb2.XSpace()
    plane = space.planes.add()
    plane.name = "/device:TPU:0"
    plane.lines.add().name = "XLA Ops"
    directory = self.create_tempdir().full_path
    _save(directory, space)
    self.assertEqual(
        trace_timing_lib.count_timed_module_executions(directory),
        (0, "no TPU or GPU device of the trace holds a module execution"),
    )

  def test_a_missing_trace_counts_none(self):
    count, problem = trace_timing_lib.count_timed_module_executions(
        self.create_tempdir().full_path
    )
    self.assertEqual(count, 0)
    self.assertIn("no .xplane.pb file was written", problem)


class ReadDeviceExecutionTimesTest(absltest.TestCase):

  def test_reads_durations_in_seconds(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [13_010_000, 12_990_000, 13_000_000])
    self.assertSequenceAlmostEqual(
        trace_timing_lib.read_device_execution_times_sec(directory),
        [13.01e-6, 12.99e-6, 13.0e-6],
    )

  def test_excludes_separator_modules(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000] * 4)
    # Four samples with three interposed separators: only the samples count.
    self.assertLen(
        trace_timing_lib.read_device_execution_times_sec(directory), 4
    )

  def test_orders_by_start_not_by_position(self):
    directory = self.create_tempdir().full_path
    path = _write_trace(directory, [1_000_000])
    space = xplane_pb2.XSpace()
    with open(path, "rb") as handle:
      space.ParseFromString(handle.read())
    line = space.planes[0].lines[0]
    # Append an event that started earlier than the one already present.
    event = line.events.add()
    event.metadata_id = 1
    event.offset_ps = -500_000
    event.duration_ps = 7_000_000
    with open(path, "wb") as handle:
      handle.write(space.SerializeToString())
    self.assertSequenceAlmostEqual(
        trace_timing_lib.read_device_execution_times_sec(directory),
        [7e-6, 1e-6],
    )

  def test_returns_empty_when_no_device_plane(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000], plane_name="/host:CPU")
    self.assertEmpty(
        trace_timing_lib.read_device_execution_times_sec(directory)
    )

  def test_returns_empty_when_no_module_line(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000], line_name="XLA Ops")
    self.assertEmpty(
        trace_timing_lib.read_device_execution_times_sec(directory)
    )

  def test_returns_empty_for_unreadable_trace(self):
    directory = self.create_tempdir().full_path
    run_dir = os.path.join(directory, "plugins", "profile", "run0")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "host.xplane.pb"), "wb") as handle:
      handle.write(b"not a protobuf at all, not even close")
    self.assertEmpty(
        trace_timing_lib.read_device_execution_times_sec(directory)
    )

  def test_rejects_short_trace_rather_than_mismatching_samples(self):
    # A dropped event would silently shift every subsequent sample, so a short
    # trace must not be used at all.
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000] * 3)
    self.assertEmpty(
        trace_timing_lib.read_device_execution_times_sec(
            directory, expected_samples=5
        )
    )

  def test_drops_a_leading_surplus_before_the_first_separator(self):
    # Two executions of residual warmup run before sample 0.
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        [
            (_MATMUL, 9_000_000),
            (_MATMUL, 8_000_000),
            (_MATMUL, 1_000_000),
            (_DUMMY, 26_000_000),
            (_MATMUL, 2_000_000),
            (_DUMMY, 26_000_000),
            (_MATMUL, 3_000_000),
        ],
    )
    _save(directory, space)
    timing, notes = trace_timing_lib._read_device_timing(
        directory, 3, "jit__matmul"
    )
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6, 3e-6])
    self.assertEqual(
        notes, ["device 0: dropped 2 executions before the first separator"]
    )

  def test_a_trailing_extra_execution_fails_the_trace(self):
    # The module ran once more after the last sample's separator.
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000, 3_000_000, 4_000_000])
    timing, notes = trace_timing_lib._read_device_timing(
        directory, 3, "jit__softmax"
    )
    self.assertIsNone(timing)
    self.assertIn(
        "1 extra executions of jit__softmax after the last separator",
        notes[-1],
    )

  def test_two_executions_in_one_window_fail_the_trace(self):
    # Sample 1 ran the module twice. Keeping any 3 of the 4 would shift a
    # sample, so the trace gives no times.
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        [
            (_MATMUL, 1_000_000),
            (_DUMMY, 26_000_000),
            (_MATMUL, 2_000_000),
            (_MATMUL, 2_000_000),
            (_DUMMY, 26_000_000),
            (_MATMUL, 3_000_000),
        ],
    )
    _save(directory, space)
    timing, notes = trace_timing_lib._read_device_timing(
        directory, 3, "jit__matmul"
    )
    self.assertIsNone(timing)
    self.assertIn("1 extra executions of jit__matmul in window 1", notes[-1])

  def test_an_extra_execution_on_one_device_fails_every_device(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space, "0", _sharded_sample_events([1_000_000] * 2, with_slice=False)
    )
    _add_plane_events(
        space,
        "1",
        _sharded_sample_events([1_000_000] * 2, with_slice=False)
        + [(_MATMUL, 1_000_000)],
    )
    _save(directory, space)
    self.assertIsNone(
        trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    )

  def test_a_trace_without_separators_keeps_only_a_leading_surplus(self):
    # Old-style trace: no separators, so every surplus is taken as leading.
    directory = self.create_tempdir().full_path
    _write_trace(directory, [9_000_000, 1_000_000, 2_000_000], separators=False)
    timing, notes = trace_timing_lib._read_device_timing(directory, 2, "")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])
    self.assertEqual(
        notes,
        [
            "device 0: dropped 1 executions before the first sample; the"
            " trace holds no separator"
        ],
    )

  def test_a_window_without_its_execution_is_left_out(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        [
            (_MATMUL, 9_000_000),
            (_MATMUL, 1_000_000),
            (_DUMMY, 26_000_000),
            (_DUMMY, 26_000_000),
            (_MATMUL, 3_000_000),
        ],
    )
    _save(directory, space)
    self.assertIsNone(
        trace_timing_lib.read_device_timing(directory, 3, "jit__matmul")
    )

  def test_exact_match_is_returned_whole(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000])
    self.assertLen(
        trace_timing_lib.read_device_execution_times_sec(
            directory, expected_samples=2
        ),
        2,
    )

  def test_a_device_with_fewer_samples_is_left_out(self):
    # A plane with fewer module executions than the others cannot be aligned
    # by position, so it does not take part.
    directory = self.create_tempdir().full_path
    path = _write_trace(directory, [1_000_000, 2_000_000])
    space = xplane_pb2.XSpace()
    with open(path, "rb") as handle:
      space.ParseFromString(handle.read())
    _add_device_plane(
        space, [99_000_000], plane_name="/device:TPU:1", module_name="jit_o(7)"
    )
    _save(directory, space)
    self.assertSequenceAlmostEqual(
        trace_timing_lib.read_device_execution_times_sec(directory),
        [1e-6, 2e-6],
    )

  def test_ignores_non_core_planes(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_device_plane(space, [1_000_000], plane_name="#Chip 0")
    _save(directory, space)
    self.assertIsNone(trace_timing_lib.read_device_timing(directory))


class MultiDeviceTimingTest(absltest.TestCase):

  def test_single_device_names_its_device(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000])
    timing = trace_timing_lib.read_device_timing(directory, 2)
    self.assertIsNotNone(timing)
    self.assertEqual(timing.timing_device, "0")
    self.assertEqual(list(timing.per_device_sec), ["0"])
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])

  def test_reports_the_slowest_device_per_sample(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory,
        {
            "0": [1_000_000, 5_000_000, 3_000_000],
            "1": [2_000_000, 4_000_000, 6_000_000],
        },
    )
    timing = trace_timing_lib.read_device_timing(directory, 3)
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [2e-6, 5e-6, 6e-6])
    # Device 1 is slowest in two samples of three.
    self.assertEqual(timing.timing_device, "1")
    self.assertSequenceAlmostEqual(
        timing.per_device_sec["0"], [1e-6, 5e-6, 3e-6]
    )
    self.assertSequenceAlmostEqual(
        timing.per_device_sec["1"], [2e-6, 4e-6, 6e-6]
    )

  def test_equal_devices_go_to_the_first_device(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory, {"1": [1_000_000, 1_000_000], "0": [1_000_000, 1_000_000]}
    )
    timing = trace_timing_lib.read_device_timing(directory, 2)
    self.assertIsNotNone(timing)
    self.assertEqual(timing.timing_device, "0")

  def test_devices_sort_by_number(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(directory, {"10": [1_000_000], "2": [1_000_000]})
    timing = trace_timing_lib.read_device_timing(directory, 1)
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), ["2", "10"])
    self.assertEqual(timing.timing_device, "2")

  def test_a_device_with_missing_samples_is_left_out(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory,
        {"0": [1_000_000, 2_000_000, 3_000_000], "1": [9_000_000, 9_000_000]},
    )
    timing = trace_timing_lib.read_device_timing(directory, 3)
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), ["0"])
    self.assertEqual(timing.timing_device, "0")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6, 3e-6])

  def test_surplus_is_trimmed_per_device(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        [(_MATMUL, 7_000_000)]
        + _sharded_sample_events([1_000_000] * 2, with_slice=False),
    )
    _add_plane_events(
        space, "1", _sharded_sample_events([2_000_000] * 2, with_slice=False)
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2)
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.per_device_sec["0"], [1e-6, 1e-6])
    self.assertSequenceAlmostEqual(timing.samples_sec, [2e-6, 2e-6])

  def test_no_device_can_be_aligned(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(directory, {"0": [1_000_000], "1": [1_000_000]})
    self.assertIsNone(trace_timing_lib.read_device_timing(directory, 3))


class OtherModulesTest(absltest.TestCase):
  """Only the benchmarked module counts as a sample.

  Reproduces a sharded matmul on a TPU7x host with 8 devices: device 0 also
  runs a `jit__multi_slice` input move in every sample, with the same count as
  the matmul. Counting every module made device 0 hold twice the samples, so
  the other 7 devices were left out and the first sample read the input move.
  """

  def _write(self, num_devices: int = 2, num_samples: int = 3) -> str:
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    for device in range(num_devices):
      durations = [
          (1_000 + 100 * device + sample) * 1_000_000
          for sample in range(num_samples)
      ]
      _add_plane_events(
          space,
          str(device),
          _sharded_sample_events(durations, with_slice=device == 0),
      )
    _save(directory, space)
    return directory

  def test_named_module_uses_every_device(self):
    directory = self._write()
    timing = trace_timing_lib.read_device_timing(directory, 3, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), ["0", "1"])
    self.assertSequenceAlmostEqual(
        timing.samples_sec, [1.1e-3, 1.101e-3, 1.102e-3]
    )
    self.assertEqual(timing.timing_device, "1")
    self.assertEqual(timing.module_name, "jit__matmul")
    self.assertEmpty(timing.notes)

  def test_unnamed_module_is_the_one_on_the_most_devices(self):
    directory = self._write()
    for expected in (3, 0):
      timing = trace_timing_lib.read_device_timing(directory, expected)
      self.assertIsNotNone(timing)
      self.assertEqual(timing.module_name, "jit__matmul")
      self.assertEqual(list(timing.per_device_sec), ["0", "1"])

  def test_a_named_module_that_is_absent_gives_no_timing(self):
    # Another module may be an input move, so it is never timed instead.
    directory = self._write()
    timing = trace_timing_lib.read_device_timing(directory, 3, "jit_other")
    self.assertIsNone(timing)

  def test_eight_devices_with_equal_counts_all_take_part(self):
    directory = self._write(num_devices=8, num_samples=10)
    timing = trace_timing_lib.read_device_timing(directory, 10, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), [str(d) for d in range(8)])
    # Device 7 is slowest in every sample.
    self.assertEqual(timing.timing_device, "7")
    self.assertAlmostEqual(timing.samples_sec[0], 1.7e-3)
    self.assertLen(timing.samples_sec, 10)

  def test_a_module_on_more_devices_wins_over_a_longer_one(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(space, "0", [("jit_big(1)", 9_000_000), (_MATMUL, 1)])
    _add_plane_events(space, "1", [(_MATMUL, 1_000_000)])
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 1)
    self.assertIsNotNone(timing)
    self.assertEqual(timing.module_name, "jit__matmul")


class AnnotateResultsTest(absltest.TestCase):

  def _surplus_trace(self) -> str:
    """Device 0 holds 2 extra executions of the module from residual warmup."""
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space, "0", [(_MATMUL, d) for d in (9_000_000, 9_000_000, 1, 2, 3)]
    )
    _add_plane_events(space, "1", [(_MATMUL, d) for d in (4, 5, 6)])
    _save(directory, space)
    return directory

  def test_a_known_sample_count_keeps_every_device(self):
    # Regression: the worker called this before it set `num_executions`, so
    # the busiest device set the count and the others were left out.
    results: dict[str, Any] = {"reference_trace_dir": self._surplus_trace()}
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=3
    )
    self.assertCountEqual(
        results["reference_device_execution_times_sec"], ["0", "1"]
    )
    # The trace has no separators, so the surplus counts as leading warmup.
    self.assertEqual(
        results["reference_timing_notes"],
        [
            "device 0: dropped 2 executions before the first sample; the"
            " trace holds no separator"
        ],
    )
    self.assertEqual(results["reference_timing_module"], ["jit__matmul"])

  def test_an_explicit_count_wins_over_the_payload(self):
    results: dict[str, Any] = {
        "num_executions": 0,
        "reference_trace_dir": self._surplus_trace(),
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=3
    )
    self.assertLen(results["reference_trace_matched_execution_times_sec"], 3)

  def test_an_unknown_sample_count_records_the_left_out_device(self):
    results: dict[str, Any] = {"reference_trace_dir": self._surplus_trace()}
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertLen(results["reference_trace_matched_execution_times_sec"], 5)
    self.assertNotIn("reference_device_execution_times_sec", results)
    [note] = results["reference_timing_notes"]
    self.assertIn("device 1", note)
    self.assertIn("left out", note)

  def test_the_recorded_module_name_is_used(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        _sharded_sample_events([1_000_000, 2_000_000], with_slice=True),
    )
    _save(directory, space)
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "reference_module_name": "jit__matmul",
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [1e-6, 2e-6]
    )

  def test_a_missing_trace_records_a_note(self):
    results: dict[str, Any] = {"reference_trace_dir": "/nonexistent"}
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertNotEmpty(results["reference_timing_notes"])

  def test_populates_no_role_unless_every_trace_is_readable(self):
    good = self.create_tempdir().full_path
    _write_trace(good, [1_000_000, 2_000_000])
    results = {
        "num_executions": 2,
        "reference_trace_dir": good,
        "custom_trace_dir": "/nonexistent",
    }
    trace_timing_lib.annotate_results(results, ["reference", "custom"])
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertNotIn("custom_trace_matched_execution_times_sec", results)

  def test_tolerates_absent_trace_dir_entry(self):
    results = {"num_executions": 2}
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)

  def test_records_devices_for_a_multi_device_run(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory, {"0": [1_000_000, 4_000_000], "1": [3_000_000, 2_000_000]}
    )
    results: dict[str, Any] = {
        "num_executions": 2,
        "reference_trace_dir": directory,
    }
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [3e-6, 4e-6]
    )
    self.assertEqual(results["reference_timing_device"], "0")
    self.assertCountEqual(
        results["reference_device_execution_times_sec"], ["0", "1"]
    )

  def test_one_device_records_no_per_device_times(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000])
    results = {"num_executions": 2, "reference_trace_dir": directory}
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertEqual(results["reference_timing_device"], "0")
    self.assertNotIn("reference_device_execution_times_sec", results)

  def test_module_mode_keeps_every_mesh_device(self):
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory, {"0": [1_000_000, 4_000_000], "1": [3_000_000, 2_000_000]}
    )
    results: dict[str, Any] = {
        "num_executions": 2,
        "reference_trace_dir": directory,
        "reference_device_ids": [0, 1],
    }
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [3e-6, 4e-6]
    )
    self.assertNotIn("timing_integrity_failures", results)

  def test_module_mode_fails_a_mesh_device_without_samples(self):
    # The mesh has 4 devices, but only 2 hold the module: the others did not
    # take part, so the time of 2 devices is not the time of the mesh.
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(
        directory, {"0": [1_000_000, 4_000_000], "1": [3_000_000, 2_000_000]}
    )
    results: dict[str, Any] = {
        "num_executions": 2,
        "reference_trace_dir": directory,
        "reference_device_ids": [0, 1, 2, 3],
    }
    trace_timing_lib.annotate_results(results, ["reference"])
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    [reason] = results["timing_integrity_failures"]["reference"]
    self.assertIn("the role runs on", reason)


class BlockTimingTest(absltest.TestCase):
  """A role that ran in blocks has one trace per block."""

  def _block(self, durations_by_device) -> str:
    """Writes the multi-device trace of one block and returns its dir."""
    directory = self.create_tempdir().full_path
    _write_multi_device_trace(directory, durations_by_device)
    return directory

  def test_blocks_are_aligned_on_their_own_and_joined_in_order(self):
    # Block 1 holds a residual warmup execution on device 0. Only that block
    # drops it: a single count over both blocks would drop a real sample.
    block0 = self._block(
        {"0": [1_000_000, 4_000_000], "1": [3_000_000, 2_000_000]}
    )
    block1 = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space,
        "0",
        [
            (_SOFTMAX, 9_000_000),
            (_SOFTMAX, 5_000_000),
            (_DUMMY, 26_000_000),
            (_SOFTMAX, 6_000_000),
        ],
    )
    _add_plane_events(
        space,
        "1",
        [(_SOFTMAX, 7_000_000), (_DUMMY, 26_000_000), (_SOFTMAX, 1_000_000)],
    )
    _save(block1, space)
    results: dict[str, Any] = {
        "reference_trace_dir": block0,
        "reference_trace_dirs": [block0, block1],
        "reference_block_sample_counts": [2, 2],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=4
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"],
        [3e-6, 4e-6, 7e-6, 6e-6],
    )
    per_device = results["reference_device_execution_times_sec"]
    self.assertSequenceAlmostEqual(per_device["0"], [1e-6, 4e-6, 5e-6, 6e-6])
    self.assertSequenceAlmostEqual(per_device["1"], [3e-6, 2e-6, 7e-6, 1e-6])
    # Device 1 is the slowest in 2 samples and device 0 in 2: the tie goes to
    # the device that sorts first.
    self.assertEqual(results["reference_timing_device"], "0")
    self.assertEqual(results["reference_timing_module"], ["jit__softmax"])
    self.assertEqual(
        results["reference_timing_notes"],
        ["block 1: device 0: dropped 1 executions before the first separator"],
    )

  def test_a_block_with_missing_samples_drops_the_whole_role(self):
    # Joining the rest would move every later sample out of its pair.
    block0 = self._block({"0": [1_000_000, 2_000_000]})
    block1 = self._block({"0": [3_000_000]})
    results: dict[str, Any] = {
        "reference_trace_dir": block0,
        "reference_trace_dirs": [block0, block1],
        "reference_block_sample_counts": [2, 2],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=4
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    notes = results["reference_timing_notes"]
    self.assertTrue(any(note.startswith("block 1: device 0") for note in notes))
    self.assertTrue(any("block 1 cannot be aligned" in note for note in notes))

  def test_a_device_missing_from_one_block_is_left_out_with_a_note(self):
    block0 = self._block(
        {"0": [1_000_000, 2_000_000], "1": [5_000_000, 5_000_000]}
    )
    block1 = self._block({"0": [3_000_000, 4_000_000]})
    results: dict[str, Any] = {
        "reference_trace_dir": block0,
        "reference_trace_dirs": [block0, block1],
        "reference_block_sample_counts": [2, 2],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=4
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"],
        [1e-6, 2e-6, 3e-6, 4e-6],
    )
    self.assertNotIn("reference_device_execution_times_sec", results)
    [note] = results["reference_timing_notes"]
    self.assertIn("device 1", note)
    self.assertIn("block 0", note)

  def test_counts_that_do_not_add_up_drop_the_role(self):
    block0 = self._block({"0": [1_000_000]})
    block1 = self._block({"0": [2_000_000]})
    results: dict[str, Any] = {
        "reference_trace_dir": block0,
        "reference_trace_dirs": [block0, block1],
        "reference_block_sample_counts": [1, 1],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=3
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    [note] = results["reference_timing_notes"]
    self.assertIn("2 samples but 3 ran", note)

  def test_each_role_is_read_from_its_own_blocks(self):
    reference = [
        self._block({"0": [1_000_000]}),
        self._block({"0": [2_000_000]}),
    ]
    custom = [
        self._block({"0": [3_000_000]}),
        self._block({"0": [4_000_000]}),
    ]
    results: dict[str, Any] = {}
    for role, directories in (("reference", reference), ("custom", custom)):
      results[f"{role}_trace_dir"] = directories[0]
      results[f"{role}_trace_dirs"] = directories
      results[f"{role}_block_sample_counts"] = [1, 1]
    trace_timing_lib.annotate_results(
        results, ["reference", "custom"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [1e-6, 2e-6]
    )
    self.assertSequenceAlmostEqual(
        results["custom_trace_matched_execution_times_sec"], [3e-6, 4e-6]
    )

  def test_one_block_is_read_as_before(self):
    directory = self._block({"0": [1_000_000, 2_000_000]})
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "reference_trace_dirs": [directory],
        "reference_block_sample_counts": [2],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [1e-6, 2e-6]
    )
    self.assertNotIn("reference_timing_notes", results)


class ModuleModeFixesTest(absltest.TestCase):

  def test_a_recorded_module_that_is_absent_gives_no_times(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(
        space, "0", _sharded_sample_events([1_000_000], with_slice=True)
    )
    _save(directory, space)
    timing, notes = trace_timing_lib._read_device_timing(
        directory, 1, "jit_other"
    )
    self.assertIsNone(timing)
    self.assertIn("jit_other", notes[-1])

  def test_an_unnamed_choice_skips_input_moves(self):
    # The input move runs on more devices than the computation, but it is
    # never the samples.
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(space, "0", [(_SLICE, 1), (_MATMUL, 1_000_000)])
    _add_plane_events(space, "1", [(_SLICE, 1)])
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 1)
    self.assertIsNotNone(timing)
    self.assertEqual(timing.module_name, "jit__matmul")

  def test_trace_times_are_all_or_nothing_over_roles(self):
    good = self.create_tempdir().full_path
    _write_trace(good, [1_000_000, 2_000_000])
    results: dict[str, Any] = {
        "reference_trace_dir": good,
        "custom_trace_dir": "/nonexistent",
    }
    trace_timing_lib.annotate_results(
        results, ["reference", "custom"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertNotIn("custom_trace_matched_execution_times_sec", results)
    self.assertIn("custom", results["reference_timing_notes"][-1])


class ModuleModeEngineTimeTest(absltest.TestCase):

  def test_engine_module_time_is_recorded_per_sample(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    # A candidate that hides 40 us of work per sample in a module named like
    # the JAX input move.
    events = []
    for index in range(3):
      if index:
        events.append((_DUMMY, 26_000_000))
      events.append((_SLICE, 40_000_000))
      events.append((_MATMUL, 10_000_000))
    _add_plane_events(space, "0", events)
    _save(directory, space)
    results: dict[str, Any] = {
        "custom_trace_dir": directory,
        "custom_module_name": "jit__matmul",
    }
    trace_timing_lib.annotate_results(results, ["custom"], expected_samples=3)
    self.assertEqual(
        results["custom_trace_matched_execution_times_sec"], [10e-6] * 3
    )
    for value in results["custom_engine_times_sec"]:
      self.assertAlmostEqual(value, 40e-6)

  def test_a_role_without_engine_modules_records_zero(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000])
    results: dict[str, Any] = {"reference_trace_dir": directory}
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertEqual(results["reference_engine_times_sec"], [0.0, 0.0])


_NONCE = "0123abcd"
_SEP = f"jit_xloop_sep_{_NONCE}"


def _window_events(
    samples,
    *,
    separator: str = _SEP,
    leading=(),
    trailing=(),
    separator_ps: int = 2_000_000,
):
  """Events of one device in window mode: N+1 separators around N samples.

  Args:
    samples: Per sample, the `(module event name, duration in picoseconds)`
      pairs it runs, in order.
    separator: The separator's module event name, without a program id.
    leading: Events before the first separator.
    trailing: Events after the last separator.
    separator_ps: Duration of each separator.

  Returns:
    `(name, duration)` pairs in execution order.
  """
  events = list(leading)
  sep = (f"{separator}(42)", separator_ps)
  events.append(sep)
  for sample in samples:
    events.extend(sample)
    events.append(sep)
  events.extend(trailing)
  return events


def _write_window_trace(directory: str, events_by_device) -> str:
  """Writes a trace with one plane per device; see `_add_plane_events`."""
  space = xplane_pb2.XSpace()
  for device, events in events_by_device.items():
    _add_plane_events(space, device, events)
  return _save(directory, space)


class ReadWindowTimingTest(absltest.TestCase):

  def _read(self, events_by_device, expected_samples, **kwargs):
    directory = self.create_tempdir().full_path
    _write_window_trace(directory, events_by_device)
    kwargs.setdefault("separator_module", _SEP)
    return trace_timing_lib.read_window_timing(
        directory, expected_samples, **kwargs
    )

  def _skewed_mesh_trace(self) -> dict[str, list[tuple[str, int]]]:
    """Two devices of one mesh. Device 1 starts each sample 40us later.

    Device 0 starts first and waits in the collective for device 1, so its
    module takes 40us longer. Both end at the same time. The work is 100us.

    Returns:
      The events of each device, keyed by device id.
    """
    early = [(_SEP + "(42)", 2_000_000)]
    late = [(_SEP + "(42)", 2_000_000)]
    for _ in range(2):
      early += [(_MATMUL, 140_000_000), (_SEP + "(42)", 2_000_000)]
      late += [
          ("jit_idle(7)", 39_000_000),
          (_MATMUL, 100_000_000),
          (_SEP + "(42)", 2_000_000),
      ]
    return {"0": early, "1": late}

  def test_module_times_of_a_mesh_hold_the_launch_skew(self):
    timing = self._read(
        self._skewed_mesh_trace(),
        2,
        role_modules={"jit__matmul"},
        engine_module_prefixes=("jit_idle",),
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [140e-6, 140e-6])
    self.assertFalse(timing.synchronized)

  def test_a_synchronized_start_drops_the_launch_skew(self):
    timing = self._read(
        self._skewed_mesh_trace(),
        2,
        role_modules={"jit__matmul"},
        engine_module_prefixes=("jit_idle",),
        synchronized_start=True,
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    # From device 1's start to the common end: the 100us of work.
    self.assertSequenceAlmostEqual(timing.samples_sec, [100e-6, 100e-6])
    # The per-device module times stay as they are.
    self.assertSequenceAlmostEqual(timing.per_device_sec["0"], [140e-6] * 2)
    # Device 1 starts 41us after the separator ends (39us idle and two 1us
    # gaps that `_add_plane_events` puts after each event), and both end
    # 141us after it.
    for start, end in timing.sample_bounds_sec:
      self.assertAlmostEqual(start, 41e-6)
      self.assertAlmostEqual(end, 141e-6)

  def test_different_modules_per_device_keep_the_slowest_device(self):
    trace = self._skewed_mesh_trace()
    trace["1"] = [
        (name.replace("jit__matmul", "jit_other"), duration)
        for name, duration in trace["1"]
    ]
    timing = self._read(trace, 2, role_modules=None, synchronized_start=True)
    self.assertFalse(timing.synchronized)
    self.assertIn("ran different modules", " ".join(timing.notes))

  def test_one_module_per_sample_equals_module_mode(self):
    durations = [13_010_000, 12_990_000, 13_000_000]
    directory = self.create_tempdir().full_path
    _write_trace(directory, durations)
    module_mode = trace_timing_lib.read_device_timing(directory, 3)
    window = self._read(
        {"0": _window_events([[("jit__softmax(123)", d)] for d in durations])},
        3,
        role_modules={"jit__softmax"},
    )
    self.assertIsNotNone(module_mode)
    self.assertEqual(window.failure_reason, "")
    self.assertSequenceAlmostEqual(window.samples_sec, module_mode.samples_sec)
    self.assertEqual(window.modules_per_sample, 1)
    self.assertEqual(window.module_names, ("jit__softmax",))
    self.assertEmpty(window.engine_modules)

  def test_k_modules_of_a_skip_jit_role_are_summed(self):
    samples = [
        [("jit_a(1)", 1_000_000), ("jit_b(2)", 2_000_000)],
        [("jit_a(1)", 1_500_000), ("jit_b(2)", 2_500_000)],
    ]
    timing = self._read({"0": _window_events(samples)}, 2, role_modules=None)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [3e-6, 4e-6])
    self.assertEqual(timing.modules_per_sample, 2)
    self.assertEqual(timing.device_modules["0"], ("jit_a", "jit_b"))

  def test_residual_warmup_before_the_first_separator_is_discarded(self):
    timing = self._read(
        {
            "0": _window_events(
                [[(_MATMUL, 1_000_000)], [(_MATMUL, 2_000_000)]],
                leading=[(_MATMUL, 9_000_000), (_MATMUL, 9_000_000)],
                trailing=[(_MATMUL, 9_000_000)],
            )
        },
        2,
        role_modules={"jit__matmul"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])
    self.assertTrue(any("3 modules before" in n for n in timing.notes))

  def test_an_input_move_is_recorded_but_not_counted(self):
    def device_events(with_slice):
      return _window_events([
          ([(_SLICE, 44_000_000)] if with_slice else []) + [(_MATMUL, d)]
          for d in (1_000_000, 2_000_000)
      ])

    timing = self._read(
        {"0": device_events(True), "1": device_events(False)},
        2,
        role_modules={"jit__matmul"},
        expected_devices={"0", "1"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])
    self.assertEqual(timing.engine_modules, ("jit__multi_slice",))
    self.assertSequenceAlmostEqual(timing.engine_sec, [44e-6, 44e-6])
    self.assertEqual(timing.modules_per_sample, 1)
    self.assertCountEqual(timing.per_device_sec, ["0", "1"])

  def test_a_missing_separator_on_one_device_fails(self):
    good = _window_events([[(_MATMUL, 1_000_000)]] * 2)
    short = good[1:]  # The first separator is missing.
    timing = self._read(
        {"0": good, "1": short}, 2, role_modules={"jit__matmul"}
    )
    self.assertIn("device 1 holds 2 separators", timing.failure_reason)
    self.assertEmpty(timing.samples_sec)

  def test_an_extra_separator_fails(self):
    events = _window_events([[(_MATMUL, 1_000_000)]] * 2)
    events.append((f"{_SEP}(42)", 2_000_000))
    timing = self._read({"0": events}, 2)
    self.assertIn("4 separators", timing.failure_reason)

  def test_a_spoofed_separator_is_counted_as_a_module(self):
    # A candidate that names its function like a separator, without the
    # nonce, cannot cut a window: its module is timed with the sample.
    samples = [
        [(_MATMUL, 1_000_000), ("jit_xloop_sep_other(7)", 5_000_000)],
        [(_MATMUL, 1_000_000), ("jit_dummy_op(8)", 5_000_000)],
    ]
    timing = self._read({"0": _window_events(samples)}, 2, role_modules=None)
    # The two samples ran different modules, so the strict check fails.
    self.assertIn("in sample 1", timing.failure_reason)

  def test_a_spoofed_separator_in_every_sample_is_timed(self):
    samples = [
        [(_MATMUL, 1_000_000), ("jit_xloop_sep_other(7)", 5_000_000)]
    ] * 2
    timing = self._read(
        {"0": _window_events(samples)}, 2, role_modules={"jit__matmul"}
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [6e-6, 6e-6])
    self.assertTrue(any("jit_xloop_sep_other" in note for note in timing.notes))

  def test_no_separator_with_the_nonce_fails_with_a_cache_hint(self):
    events = _window_events(
        [[(_MATMUL, 1_000_000)]], separator="jit_xloop_sep_stale"
    )
    timing = self._read({"0": events}, 1)
    self.assertIn("separator nonce not found", timing.failure_reason)

  def test_overlapping_modules_fail(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(space, "0", _window_events([[(_MATMUL, 10_000_000)]] * 2))
    # A module that starts 2us into the first sample, which lasts 10us.
    plane = space.planes[0]
    event = plane.lines[0].events.add()
    event.metadata_id = 2
    event.offset_ps = plane.lines[0].events[1].offset_ps + 2_000_000
    event.duration_ps = 1_000_000
    _save(directory, space)
    timing = trace_timing_lib.read_window_timing(directory, 2, _SEP)
    self.assertIn("overlap", timing.failure_reason)

  def test_every_xla_modules_line_is_merged(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(space, "0", _window_events([[(_MATMUL, 1_000_000)]] * 2))
    plane = space.planes[0]
    # A second line holds one more module inside each window.
    plane.event_metadata[99].id = 99
    plane.event_metadata[99].name = "jit_extra(5)"
    line = plane.lines.add()
    line.name = "XLA Modules:1"
    line.timestamp_ns = 1_000
    for event in list(plane.lines[0].events):
      if plane.event_metadata[event.metadata_id].name == _MATMUL:
        extra = line.events.add()
        extra.metadata_id = 99
        extra.offset_ps = event.offset_ps + event.duration_ps + 100_000
        extra.duration_ps = 300_000
    _save(directory, space)
    timing = trace_timing_lib.read_window_timing(
        directory, 2, _SEP, role_modules=None
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1.3e-6, 1.3e-6])
    self.assertEqual(timing.modules_per_sample, 2)

  def test_an_unknown_module_is_counted_with_a_note(self):
    eager = "tt_jit_execute_force_strides_as_strided_inverse(3)"
    samples = [[(_MATMUL, 1_000_000), (eager, 500_000)]] * 2
    timing = self._read(
        {"0": _window_events(samples)}, 2, role_modules={"jit__matmul"}
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1.5e-6, 1.5e-6])
    self.assertTrue(
        any(
            "tt_jit_execute_force_strides_as_strided_inverse" in note
            and "counted" in note
            for note in timing.notes
        )
    )

  def test_a_device_set_mismatch_fails(self):
    events = _window_events([[(_MATMUL, 1_000_000)]])
    timing = self._read({"0": events}, 1, expected_devices={"0", "1"})
    self.assertIn("runs on ['0', '1']", timing.failure_reason)

  def test_a_module_count_change_between_samples_fails(self):
    samples = [
        [(_MATMUL, 1_000_000)],
        [(_MATMUL, 1_000_000), (_MATMUL, 1_000_000)],
    ]
    timing = self._read({"0": _window_events(samples)}, 2)
    self.assertIn("in sample 1", timing.failure_reason)

  def test_torch_style_names_are_matched_by_prefix(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    role = "ref_module_L"
    samples = [
        [("ref_module_L12_split0_fwd(111)", 6_700_000)],
        [("ref_module_L12_split0_fwd(111)", 6_800_000)],
    ]
    events = _window_events(samples, separator=f"{sep}7_split3_fwd")
    timing = self._read(
        {"0": events}, 2, separator_module=sep, role_modules={role}
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [6.7e-6, 6.8e-6])

  def test_named_torch_compiles_are_matched_by_prefix(self):
    sep = f"xloop_sep_{_NONCE}_split"
    role = f"xloop_reference_{_NONCE}_split"
    samples = [[(f"{role}0_fwd(9)", 1_000_000), ("tt_jit_to_copy(4)", 10)]] * 2
    events = _window_events(samples, separator=f"{sep}1_fwd")
    timing = self._read(
        {"0": events}, 2, separator_module=sep, role_modules={role}
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 1e-6])
    self.assertEqual(timing.engine_modules, ("tt_jit_to_copy",))

  def test_tt_jit_names_of_newer_torch_tpu_are_matched(self):
    # Module names as a torch_tpu TPU7x trace holds them (real run, 2026-12).
    nonce = "8a8bde94913f331d"
    sep = f"xloop_torch_separator_{nonce}_L"
    samples = [
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1061)", 2_000_000),
            ("tt_jit_to_copy(4)", 10),
        ],
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1061)", 2_100_000),
            ("tt_jit_to_copy(4)", 10),
        ],
    ]
    events = _window_events(samples, separator=f"tt_jit_{sep}12C0_start_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"reference_code_L"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [2.0e-6, 2.1e-6])
    self.assertEqual(timing.engine_modules, ("tt_jit_to_copy",))
    # The role's module is the role's, not an unknown module.
    self.assertFalse(any("reference_code" in note for note in timing.notes))

  def test_tt_jit_separator_with_another_nonce_is_not_a_separator(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    events = _window_events(
        [[("tt_jit_reference_code_L120C0_forward_cat(1)", 1_000_000)]],
        separator="tt_jit_xloop_torch_separator_ffffffff_L12C0_start_add",
    )
    timing = self._read(
        {"0": events},
        1,
        separator_module=sep,
        role_modules={"reference_code_L"},
    )
    self.assertIn("separator nonce not found", timing.failure_reason)

  def test_tt_jit_module_of_no_role_is_counted_with_a_note(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    other = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat(7)"
    samples = [[
        ("tt_jit_reference_code_L120C0_forward_cat(1)", 1_000_000),
        (other, 500_000),
    ]] * 2
    events = _window_events(samples, separator=f"tt_jit_{sep}12C0_start_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"reference_code_L"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1.5e-6, 1.5e-6])
    self.assertTrue(
        any(
            "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat" in note
            and "counted" in note
            for note in timing.notes
        )
    )

  def test_separate_fingerprint_module_is_an_engine_module(self):
    # The new layout: every separator holds the nonce, and the
    # fingerprint of each sample runs as a module of its own before the
    # separator that closes the sample.
    nonce = "8a8bde94913f331d"
    sep = f"xloop_torch_separator_{nonce}_L"
    fp = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat(7)"
    samples = [
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1)", 70_000_000),
            (fp, 292_000_000),
        ],
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1)", 71_000_000),
            (fp, 293_000_000),
        ],
    ]
    events = _window_events(samples, separator=f"tt_jit_{sep}16C0_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"reference_code_L"},
        engine_module_prefixes=trace_timing_lib.DEFAULT_ENGINE_MODULE_PREFIXES
        + ("fingerprint_lib_L",),
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [70e-6, 71e-6])
    self.assertEqual(
        timing.engine_modules,
        ("tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat",),
    )
    # Noted as an engine module that is not counted, not as an unknown one.
    self.assertEqual(
        timing.notes,
        [
            "engine modules"
            " ['tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat'] ran"
            " between the separators; they are not counted"
        ],
    )

  def test_a_role_module_wins_over_the_fingerprint_prefix(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    samples = [[("tt_jit_fingerprint_lib_L5C0_mine(1)", 1_000_000)]] * 2
    events = _window_events(samples, separator=f"tt_jit_{sep}16C0_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"fingerprint_lib_L"},
        engine_module_prefixes=("fingerprint_lib_L",),
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 1e-6])

  def test_a_fingerprint_module_is_listed_but_timed_apart(self):
    nonce = "8a8bde94913f331d"
    sep = f"xloop_torch_separator_{nonce}_L"
    fp = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat"
    samples = [
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1)", 70_000_000),
            ("tt_jit_to_copy(4)", 5_000_000),
            (f"{fp}(7)", 292_000_000),
        ],
        [
            ("tt_jit_reference_code_L120C0_forward_cat(1)", 71_000_000),
            ("tt_jit_to_copy(4)", 5_000_000),
            (f"{fp}(7)", 293_000_000),
        ],
    ]
    events = _window_events(samples, separator=f"tt_jit_{sep}16C0_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"reference_code_L"},
        fingerprint_module="fingerprint_lib_L",
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [70e-6, 71e-6])
    # Only the copy is engine time. The fingerprint has a time of its own.
    self.assertSequenceAlmostEqual(timing.engine_sec, [5e-6, 5e-6])
    self.assertSequenceAlmostEqual(timing.fingerprint_sec, [292e-6, 293e-6])
    # The fingerprint is still counted with the engine modules.
    self.assertEqual(timing.engine_modules, (fp, "tt_jit_to_copy"))
    self.assertEqual(
        timing.engine_module_counts, [{fp: 1, "tt_jit_to_copy": 1}] * 2
    )

  def test_without_a_fingerprint_module_no_fingerprint_time_is_read(self):
    samples = [[(_MATMUL, 1_000_000), (_SLICE, 44_000)]] * 2
    timing = self._read(
        {"0": _window_events(samples)}, 2, role_modules={"jit__matmul"}
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertEqual(timing.fingerprint_sec, [])
    self.assertSequenceAlmostEqual(timing.engine_sec, [44e-9, 44e-9])

  def test_a_torch_module_named_like_a_jax_engine_module_is_counted(self):
    # A candidate file whose stem starts with `jit__identity_fn` gives a
    # torch_tpu module that only matches the JAX engine name without
    # `tt_jit_`. It is the candidate's work, so it is counted.
    sep = f"xloop_torch_separator_{_NONCE}_L"
    helper = "tt_jit_jit__identity_fn_L5C0_x"
    samples = [[
        ("tt_jit_reference_code_L120C0_forward_cat(1)", 1_000_000),
        (f"{helper}(3)", 500_000),
    ]] * 2
    events = _window_events(samples, separator=f"tt_jit_{sep}16C0_add")
    timing = self._read(
        {"0": events},
        2,
        separator_module=sep,
        role_modules={"reference_code_L"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1.5e-6, 1.5e-6])
    self.assertEqual(timing.engine_modules, ())
    self.assertTrue(
        any(helper in note and "counted" in note for note in timing.notes)
    )

  def test_non_core_planes_are_ignored(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_plane_events(space, "0", _window_events([[(_MATMUL, 1_000_000)]]))
    megascale = space.planes.add()
    megascale.name = "/device:CUSTOM:Megascale Trace"
    sparse = space.planes.add()
    sparse.name = "/device:TPU:0 SparseCore 0"
    _save(directory, space)
    timing = trace_timing_lib.read_window_timing(
        directory, 1, _SEP, expected_devices={"0"}
    )
    self.assertEqual(timing.failure_reason, "")

  def test_the_separator_median_is_reported(self):
    timing = self._read({"0": _window_events([[(_MATMUL, 1_000_000)]] * 3)}, 3)
    self.assertEqual(timing.failure_reason, "")
    self.assertLen(timing.separator_sec, 4)
    self.assertAlmostEqual(timing.separator_median_us, 2.0)


class AnnotateWindowResultsTest(absltest.TestCase):

  def _block(self, samples, **kwargs) -> str:
    directory = self.create_tempdir().full_path
    return _write_window_trace(
        directory, {"0": _window_events(samples, **kwargs)}
    )

  def _results(self, paths, counts, **extra) -> dict[str, Any]:
    results: dict[str, Any] = {
        "reference_timing_mode": "window",
        "reference_separator_module": _SEP,
        "reference_module_name": "jit__matmul",
        "reference_trace_paths": paths,
        "reference_trace_dirs": [os.path.dirname(p) for p in paths],
        "reference_block_sample_counts": counts,
        "reference_device_ids": [0],
    }
    results.update(extra)
    return results

  def test_fingerprint_module_of_the_results_is_not_counted(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    fp = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat(7)"
    block = self._block(
        [[(_MATMUL, 1_000_000), (fp, 9_000_000)]] * 2,
        separator=f"tt_jit_{sep}16C0_add",
    )
    results = self._results(
        [block],
        [2],
        reference_separator_module=sep,
        reference_fingerprint_module="fingerprint_lib_L",
    )
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_timing_failure", results)
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [1e-6, 1e-6]
    )
    # Without the key, the fingerprint is an unknown module and is counted.
    results = self._results([block], [2], reference_separator_module=sep)
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [10e-6, 10e-6]
    )

  def test_fingerprint_time_is_reported_apart_from_engine_time(self):
    sep = f"xloop_torch_separator_{_NONCE}_L"
    fp = "tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat(7)"
    block = self._block(
        [[(_MATMUL, 1_000_000), (fp, 9_000_000)]] * 2,
        separator=f"tt_jit_{sep}16C0_add",
    )
    results = self._results(
        [block],
        [2],
        reference_separator_module=sep,
        reference_fingerprint_module="fingerprint_lib_L",
    )
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_fingerprint_times_sec"], [9e-6, 9e-6]
    )
    self.assertSequenceAlmostEqual(
        results["reference_engine_times_sec"], [0.0, 0.0]
    )
    self.assertEqual(
        results["reference_engine_modules"],
        [{"tt_jit_fingerprint_lib_L1133C0_torch_fingerprint_cat": 1}] * 2,
    )

  def test_blocks_are_joined_in_order(self):
    block0 = self._block([[(_MATMUL, 1_000_000)], [(_MATMUL, 2_000_000)]])
    block1 = self._block(
        [[(_MATMUL, 3_000_000)], [(_MATMUL, 4_000_000)]],
        leading=[(_MATMUL, 9_000_000)],
    )
    results = self._results([block0, block1], [2, 2])
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=4
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"],
        [1e-6, 2e-6, 3e-6, 4e-6],
    )
    self.assertEqual(results["reference_modules_per_sample"], 1)
    self.assertEqual(results["reference_timing_module"], ["jit__matmul"])
    self.assertAlmostEqual(results["reference_separator_median_us"], 2.0)
    self.assertEqual(results["reference_engine_modules"], [{}] * 4)
    self.assertLen(results["reference_window_span_sec"], 4)
    # A result without a fingerprint module, as JAX writes, keeps its keys.
    self.assertNotIn("reference_fingerprint_times_sec", results)
    self.assertNotIn("reference_timing_failure", results)
    self.assertNotIn("timing_integrity_failures", results)

  def test_a_module_change_between_blocks_fails(self):
    block0 = self._block([[(_MATMUL, 1_000_000)]])
    block1 = self._block([[(_MATMUL, 1_000_000), ("jit_x(1)", 1)]])
    results = self._results([block0, block1], [1, 1])
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("block 1 ran modules", results["reference_timing_failure"])
    self.assertTrue(
        results["timing_integrity_failures"]["reference"][0].startswith(
            "FAIL_TIMING: "
        )
    )

  def test_a_failed_block_names_the_block(self):
    block0 = self._block([[(_MATMUL, 1_000_000)]])
    block1 = self._block([[(_MATMUL, 1_000_000)]] * 2)
    results = self._results([block0, block1], [1, 1])
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertStartsWith(
        results["reference_timing_failure"], "block 1 (1 samples)"
    )

  def test_window_mode_never_falls_back_to_wall_clock(self):
    results = self._results(["/nonexistent/x.xplane.pb"], [1])
    results["reference_per_sample_sec"] = [1.0]
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=1
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("reference", results["timing_integrity_failures"])

  def test_module_mode_roles_are_read_as_before(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000, 2_000_000])
    results: dict[str, Any] = {
        "reference_timing_mode": "module",
        "reference_trace_dir": directory,
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [1e-6, 2e-6]
    )
    self.assertNotIn("reference_modules_per_sample", results)

  def test_a_skip_jit_role_counts_every_module(self):
    block = self._block([[("jit_a(1)", 1_000_000), ("jit_b(2)", 1_000_000)]])
    results = self._results(
        [block], [1], reference_skip_jit=True, reference_module_name=""
    )
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=1
    )
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [2e-6]
    )
    self.assertEqual(results["reference_timing_module"], ["jit_a", "jit_b"])


_SEP_EVENT = f"{_SEP}(42)"
_SLICE_BASE = "jit__multi_slice"


def _ps(microseconds: float) -> int:
  """Returns `microseconds` in picoseconds."""
  return round(microseconds * 1_000_000)


def _add_timed_plane(
    space: xplane_pb2.XSpace,
    plane_name: str,
    lines,
    dropped_traces: int | None = None,
) -> xplane_pb2.XPlane:
  """Adds one plane whose events have explicit times.

  Args:
    space: The trace to add the plane to.
    plane_name: The name of the plane.
    lines: `(line name, line timestamp in ns, events)` triples. Each event is
      `(event name, offset in picoseconds, duration in picoseconds)`.
    dropped_traces: The value of the plane's `dropped_traces` stat, or None for
      no stat.

  Returns:
    The plane.
  """
  plane = space.planes.add()
  plane.name = plane_name
  ids: dict[str, int] = {}
  for line_name, timestamp_ns, events in lines:
    line = plane.lines.add()
    line.name = line_name
    line.timestamp_ns = timestamp_ns
    for name, offset_ps, duration_ps in events:
      if name not in ids:
        ids[name] = len(ids) + 1
        plane.event_metadata[ids[name]].id = ids[name]
        plane.event_metadata[ids[name]].name = name
      event = line.events.add()
      event.metadata_id = ids[name]
      event.offset_ps = offset_ps
      event.duration_ps = duration_ps
  if dropped_traces is not None:
    plane.stat_metadata[1].id = 1
    plane.stat_metadata[1].name = "dropped_traces"
    stat = plane.stats.add()
    stat.metadata_id = 1
    stat.int64_value = dropped_traces
  return plane


def _modules_line(events_us, timestamp_ns: int = 1_000):
  """An `XLA Modules` line from `(name, start in us, duration in us)`."""
  return (
      "XLA Modules",
      timestamp_ns,
      [
          (name, _ps(start), _ps(duration))
          for name, start, duration in events_us
      ],
  )


def _sequence(events, gap_us: float = 1.0):
  """Places `(name, duration in us)` events one after the other.

  Args:
    events: The events, in order.
    gap_us: The idle time after each event.

  Returns:
    `(name, start in us, duration in us)` triples.
  """
  placed = []
  start = 0.0
  for name, duration in events:
    placed.append((name, start, duration))
    start += duration + gap_us
  return placed


class ModuleModeAlignmentFixesTest(absltest.TestCase):

  def _timing(self, events, samples, module_name="jit__matmul", **kwargs):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(space, "/device:TPU:0", [_modules_line(_sequence(events))])
    _save(directory, space)
    return trace_timing_lib._read_device_timing(
        directory, samples, module_name, **kwargs
    )

  def test_executions_before_every_separator_fail_the_alignment(self):
    # The separators between the samples are missing: every execution comes
    # before the only separator, so no execution is known to be a sample.
    events = [(_MATMUL, 1), (_MATMUL, 2), (_MATMUL, 3), (_DUMMY, 26)]
    for samples in (3, 2):
      timing, notes = self._timing(events, samples)
      self.assertIsNone(timing)
      self.assertIn("holds no execution of jit__matmul in window 1", notes[-1])

  def test_a_separator_before_the_first_sample_is_not_counted(self):
    events = [
        (_DUMMY, 26),
        (_MATMUL, 1),
        (_DUMMY, 26),
        (_MATMUL, 2),
        (_DUMMY, 26),
        (_MATMUL, 3),
    ]
    timing, notes = self._timing(events, 3)
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6, 3e-6])
    self.assertIn("a separator before the first sample", notes[0])
    timing, _ = self._timing([(_DUMMY, 26), (_MATMUL, 4)], 1)
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [4e-6])

  def test_an_empty_window_names_the_window(self):
    events = [(_MATMUL, 1), (_DUMMY, 26), (_DUMMY, 26), (_MATMUL, 3)]
    timing, notes = self._timing(events, 3)
    self.assertIsNone(timing)
    self.assertIn("holds no execution of jit__matmul in window 1", notes[-1])

  def test_a_module_named_like_the_separator_is_not_a_separator(self):
    fast = "jit_dummy_op_fast(5)"
    timing, _ = self._timing(
        [(fast, 1), (_DUMMY, 26), (fast, 2)], 2, module_name="jit_dummy_op_fast"
    )
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])

  def test_the_recorded_separator_is_matched_by_its_exact_name(self):
    separator = "jit_xloop_sep_1234"
    options = trace_timing_lib._ModuleOptions(separator_module=separator)
    timing, _ = self._timing(
        [(_MATMUL, 1), (f"{separator}(3)", 26), (_MATMUL, 2)],
        2,
        options=options,
    )
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])

  def test_a_negative_sample_count_gives_no_timing(self):
    timing, notes = self._timing([(_MATMUL, 1)], -1)
    self.assertIsNone(timing)
    self.assertIn("-1 samples ran", notes[-1])

  def test_sparse_core_planes_are_not_read(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [_modules_line(_sequence([(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)]))],
    )
    _add_timed_plane(
        space,
        "/device:TPU:0 SparseCore 0",
        [_modules_line(_sequence([(_MATMUL, 5)] * 3))],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), ["0"])
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])

  def test_planes_with_non_ascii_digits_are_not_read(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space, "/device:TPU:\u0663", [_modules_line(_sequence([(_MATMUL, 1)]))]
    )
    _save(directory, space)
    self.assertIsNone(trace_timing_lib.read_device_timing(directory, 1))

  def test_every_module_line_is_merged(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [
            _modules_line(
                [(_MATMUL, 10, 1), (_DUMMY, 20, 2), (_MATMUL, 30, 1)]
            ),
            (
                "XLA Modules:1",
                1_000,
                [(_SLICE, _ps(5), _ps(3)), (_SLICE, _ps(25), _ps(3))],
            ),
        ],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.engine_sec, [3e-6, 3e-6])
    self.assertEqual(timing.engine_modules, [{_SLICE_BASE: 1}] * 2)

  def test_engine_time_leaves_out_warmup_and_devices_left_out(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [
            _modules_line(
                _sequence([
                    (_SLICE, 44),
                    (_MATMUL, 9),
                    (_SLICE, 44),
                    (_MATMUL, 1),
                    (_DUMMY, 26),
                    (_SLICE, 44),
                    (_MATMUL, 2),
                ])
            )
        ],
    )
    # Device 1 has one execution for two samples, so it is left out.
    _add_timed_plane(
        space,
        "/device:TPU:1",
        [_modules_line(_sequence([(_SLICE, 500), (_MATMUL, 1)]))],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertEqual(list(timing.per_device_sec), ["0"])
    self.assertSequenceAlmostEqual(timing.engine_sec, [44e-6, 44e-6])
    self.assertEqual(timing.engine_modules, [{_SLICE_BASE: 1}] * 2)

  def test_barrier_time_is_not_counted(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [
            _modules_line(
                [(_MATMUL, 10, 10), (_DUMMY, 30, 2), (_MATMUL, 40, 10)]
            ),
            ("XLA TraceMe", 1_000, [("barrier-cores", _ps(10), _ps(4))]),
            # Only the barriers that XLA records count.
            (
                "Framework Name Scope",
                1_000,
                [("barrier-cores", _ps(42), _ps(4))],
            ),
        ],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [6e-6, 10e-6])

  def test_a_barrier_inside_a_module_is_counted(self):
    # A `barrier-cores` event that does not start with the module, such as
    # one that kernel code adds itself, is module work.
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [
            _modules_line(
                [(_MATMUL, 10, 10), (_DUMMY, 30, 2), (_MATMUL, 40, 10)]
            ),
            (
                "XLA TraceMe",
                1_000,
                [
                    ("barrier-cores", _ps(10.5), _ps(1)),
                    ("barrier-cores", _ps(13), _ps(5)),
                    ("barrier-cores", _ps(42), _ps(6)),
                ],
            ),
        ],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [9e-6, 10e-6])

  def test_dropped_trace_events_give_no_timing(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [_modules_line(_sequence([(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)]))],
        dropped_traces=5,
    )
    _save(directory, space)
    timing, notes = trace_timing_lib._read_device_timing(
        directory, 2, "jit__matmul"
    )
    self.assertIsNone(timing)
    self.assertIn("dropped 5 trace events", notes[-1])

  def test_gpu_planes_are_read_when_there_is_no_tpu_plane(self):
    events = _sequence([(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)])
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(space, "/device:GPU:0", [_modules_line(events)])
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])

    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:GPU:0",
        [_modules_line(_sequence([(_MATMUL, 7), (_DUMMY, 26), (_MATMUL, 7)]))],
    )
    _add_timed_plane(space, "/device:TPU:0", [_modules_line(events)])
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])


def _add_gpu_stream_plane(
    space: xplane_pb2.XSpace,
    kernels,
    line_name: str = "Stream #7(Kernel)",
    plane_name: str = "/device:GPU:0",
) -> xplane_pb2.XPlane:
  """Adds a GPU plane in the layout the CUPTI collector writes.

  Args:
    space: The trace to add the plane to.
    kernels: `(event name, hlo_module or None, program_id, start in us, duration
      in us, is_kernel)` tuples. A kernel carries `kernel_details`; a copy or
      memset does not.
    line_name: The name of the stream line.
    plane_name: The name of the plane.

  Returns:
    The plane.
  """
  plane = space.planes.add()
  plane.name = plane_name
  stat_ids: dict[str, int] = {}
  event_ids: dict[str, int] = {}

  def add_stat(event, key: str, value: str) -> None:
    if key not in stat_ids:
      stat_ids[key] = len(stat_ids) + 1
      plane.stat_metadata[stat_ids[key]].id = stat_ids[key]
      plane.stat_metadata[stat_ids[key]].name = key
    stat = event.stats.add()
    stat.metadata_id = stat_ids[key]
    stat.str_value = value

  line = plane.lines.add()
  line.name = line_name
  line.timestamp_ns = 1_000
  for name, module, program_id, start, duration, is_kernel in kernels:
    if name not in event_ids:
      event_ids[name] = len(event_ids) + 1
      plane.event_metadata[event_ids[name]].id = event_ids[name]
      plane.event_metadata[event_ids[name]].name = name
    event = line.events.add()
    event.metadata_id = event_ids[name]
    event.offset_ps = _ps(start)
    event.duration_ps = _ps(duration)
    if module is not None:
      add_stat(event, "hlo_module", module)
      add_stat(event, "program_id", program_id)
    if is_kernel:
      add_stat(event, "kernel_details", "regs:32 grid:1,1,1 block:128,1,1")
  return plane


def _gpu_sample_kernels(samples_us, gap_us: float = 2.0):
  """Kernels of `jit__matmul` samples split by `jit_dummy_op` separators.

  Each sample is two kernels of half its duration, with a 1 us gap between
  them, so a sample spans its duration plus 1 us.

  Args:
    samples_us: The kernel time of each sample, in us.
    gap_us: The idle time between modules.

  Returns:
    Tuples for `_add_gpu_stream_plane`.
  """
  kernels = []
  start = 0.0
  for index, duration in enumerate(samples_us):
    if index:
      kernels.append(("dummy_fusion", "jit_dummy_op", "4086", start, 3.0, True))
      start += 3.0 + gap_us
    half = duration / 2
    kernels.append(("gemm", "jit__matmul", "1169", start, half, True))
    kernels.append(
        ("add_fusion", "jit__matmul", "1169", start + half + 1.0, half, True)
    )
    start += duration + 1.0 + gap_us
  return kernels


class GpuKernelTimingTest(absltest.TestCase):
  """GPU planes as the profiler writes them, without an `XLA Modules` line."""

  def test_samples_are_built_from_kernels_of_stream_lines(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_gpu_stream_plane(space, _gpu_sample_kernels([10.0, 12.0, 14.0]))
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 3, "jit__matmul")
    self.assertIsNotNone(timing)
    # Each sample spans its two kernels and the 1 us gap between them.
    self.assertSequenceAlmostEqual(
        timing.samples_sec, [11e-6, 13e-6, 15e-6], delta=1e-12
    )

  def test_kernels_of_several_streams_are_merged(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    plane = _add_gpu_stream_plane(space, _gpu_sample_kernels([10.0, 10.0]))
    # A second stream runs a kernel of the second sample past its end.
    line = plane.lines.add()
    line.name = "Stream #9(Kernel)"
    line.timestamp_ns = 1_000
    event = line.events.add()
    event.metadata_id = 1
    first_sample_end_us = 10.0 + 1.0
    second_start_us = first_sample_end_us + 2.0 + 3.0 + 2.0
    event.offset_ps = _ps(second_start_us + 1.0)
    event.duration_ps = _ps(20.0)
    for key, value in (
        ("hlo_module", "jit__matmul"),
        ("program_id", "1169"),
        ("kernel_details", "regs:32"),
    ):
      stat = event.stats.add()
      stat.metadata_id = next(
          i for i, m in plane.stat_metadata.items() if m.name == key
      )
      stat.str_value = value
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(
        timing.samples_sec, [11e-6, 21e-6], delta=1e-12
    )

  def test_copies_and_memsets_are_not_counted(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    kernels = _gpu_sample_kernels([10.0, 10.0])
    # A memset of the module before its first kernel, and a copy without a
    # module: neither has `kernel_details`.
    kernels.insert(0, ("Memset", "jit__matmul", "1169", -5.0, 4.0, False))
    kernels.append(("MemcpyD2H", None, "", 100.0, 50.0, False))
    _add_gpu_stream_plane(
        space, kernels, line_name="Stream #13(MemcpyD2D,Memset,Compute)"
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(
        timing.samples_sec, [11e-6, 11e-6], delta=1e-12
    )

  def test_an_xla_modules_line_takes_precedence_over_kernels(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:GPU:0",
        [_modules_line(_sequence([(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)]))],
    )
    _add_gpu_stream_plane(
        space, _gpu_sample_kernels([50.0, 60.0]), plane_name="/device:GPU:1"
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    # GPU:0 is read from its `XLA Modules` line, GPU:1 from its kernels.
    self.assertSequenceAlmostEqual(
        timing.per_device_sec["0"], [1e-6, 2e-6], delta=1e-12
    )
    self.assertSequenceAlmostEqual(
        timing.per_device_sec["1"], [51e-6, 61e-6], delta=1e-12
    )

  def test_a_tpu_plane_with_modules_wins_over_gpu_kernels(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_gpu_stream_plane(space, _gpu_sample_kernels([50.0, 60.0]))
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [_modules_line(_sequence([(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)]))],
    )
    _save(directory, space)
    timing = trace_timing_lib.read_device_timing(directory, 2, "jit__matmul")
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6, 2e-6])


def _testdata(name: str) -> str:
  # Test data is read relative to this file, so the test also runs from the
  # exported source tree.
  return os.path.join(os.path.dirname(__file__), "testdata", name)


class RawGpuTraceTest(absltest.TestCase):
  """Raw JAX traces from an NVIDIA H100, as `jax.profiler.trace` wrote them.

  Each holds the `/device:GPU:0` plane of 4 samples of one jitted function
  split by 3 `jit_dummy_op` separators, captured with JAX 0.12.1 and the
  engine's profiler options. The expected sample times are the durations of
  the `XLA Modules` events that XProf's trace viewer derives from the full
  trace.
  """

  def test_jax_matmul(self):
    timing = trace_timing_lib.read_device_timing(
        _testdata("gpu_raw_matmul.xplane.pb"), 4, "jit_matmul"
    )
    self.assertIsNotNone(timing)
    self.assertEqual(timing.module_name, "jit_matmul")
    self.assertSequenceAlmostEqual(
        [s * 1e6 for s in timing.samples_sec],
        [6.688, 6.72, 6.783, 6.688],
        delta=1e-3,
    )

  def test_the_doctor_counts_the_timed_executions(self):
    count, problem = trace_timing_lib.count_timed_module_executions(
        _testdata("gpu_raw_matmul.xplane.pb")
    )
    # 4 samples and 3 separators, at least.
    self.assertGreaterEqual(count, 7)
    self.assertEqual(problem, "")

  def test_the_doctor_reports_a_missing_trace(self):
    self.assertEqual(
        trace_timing_lib.count_timed_module_executions(
            self.create_tempdir().full_path
        ),
        (0, "no .xplane.pb file was written"),
    )

  def test_pallas_triton_kernel(self):
    # The kernel of the Pallas call is a Triton kernel launched by the
    # `jit_pallas_softmax` module.
    timing = trace_timing_lib.read_device_timing(
        _testdata("gpu_raw_pallas_softmax.xplane.pb"), 4, "jit_pallas_softmax"
    )
    self.assertIsNotNone(timing)
    self.assertSequenceAlmostEqual(
        [s * 1e6 for s in timing.samples_sec],
        [1.792, 1.664, 1.632, 1.664],
        delta=1e-3,
    )


class ModuleModeResultsFixesTest(absltest.TestCase):

  def _trace(self, events_by_core) -> str:
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    for core, events in events_by_core.items():
      _add_timed_plane(
          space, f"/device:TPU:{core}", [_modules_line(_sequence(events))]
      )
    _save(directory, space)
    return directory

  def test_megacore_cores_are_timed_as_one_device(self):
    directory = self._trace({
        "0": [(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 4)],
        "1": [(_MATMUL, 3), (_DUMMY, 26), (_MATMUL, 2)],
    })
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "reference_device_ids": [0],
        "reference_cores_per_device": 2,
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("timing_integrity_failures", results)
    self.assertSequenceAlmostEqual(
        results["reference_trace_matched_execution_times_sec"], [3e-6, 4e-6]
    )
    self.assertEqual(results["reference_timing_device"], "0")
    self.assertNotIn("reference_device_execution_times_sec", results)
    self.assertEqual(results["reference_active_tensor_cores"], ["0", "1"])

  def test_engine_modules_are_recorded_per_sample(self):
    directory = self._trace({
        "0": [
            (_SLICE, 4),
            (_MATMUL, 1),
            (_DUMMY, 26),
            (_SLICE, 4),
            (_SLICE, 4),
            (_MATMUL, 2),
        ]
    })
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "reference_module_name": "jit__matmul",
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertEqual(
        results["reference_engine_modules"],
        [{_SLICE_BASE: 1}, {_SLICE_BASE: 2}],
    )
    self.assertSequenceAlmostEqual(
        results["reference_engine_times_sec"], [4e-6, 8e-6]
    )
    self.assertEqual(results["reference_timing_module"], ["jit__matmul"])

  def test_another_active_core_fails_a_one_tensor_core_role(self):
    events = {
        "0": [(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)],
        "1": [("jit_hidden(4)", 50)],
    }
    results: dict[str, Any] = {
        "reference_trace_dir": self._trace(events),
        "reference_module_name": "jit__matmul",
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertEqual(results["reference_active_tensor_cores"], ["0", "1"])
    self.assertLen(results["reference_trace_matched_execution_times_sec"], 2)

    results = {
        "reference_trace_dir": self._trace(events),
        "reference_module_name": "jit__matmul",
        "one_tensor_core": True,
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("TensorCores ['1']", results["reference_timing_failure"])
    self.assertIn(
        results["reference_timing_failure"],
        " ".join(results["reference_timing_notes"]),
    )

  def test_a_one_tensor_core_role_timed_on_two_cores_fails(self):
    events = [(_MATMUL, 1), (_DUMMY, 26), (_MATMUL, 2)]
    results: dict[str, Any] = {
        "reference_trace_dir": self._trace({"0": events, "1": events}),
        "reference_one_tensor_core": True,
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("timed on", results["reference_timing_failure"])

  def test_named_scopes_are_timed_inside_each_execution(self):
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    _add_timed_plane(
        space,
        "/device:TPU:0",
        [
            _modules_line(
                [(_MATMUL, 10, 10), (_DUMMY, 30, 2), (_MATMUL, 40, 10)]
            ),
            (
                "Framework Name Scope",
                1_000,
                [
                    ("attn", _ps(11), _ps(3)),
                    ("attn", _ps(41), _ps(5)),
                ],
            ),
        ],
    )
    _save(directory, space)
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "scope_measurements": ["attn"],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    attn = results["reference_scope_measurements"]["scopes"]["attn"]
    self.assertEqual(attn["status"], "ok")
    self.assertSequenceAlmostEqual(attn["times_sec"], [3e-6, 5e-6])
    self.assertEqual(
        results["reference_scope_measurements"]["discovered_scopes"], {}
    )


class WindowModeFixesTest(absltest.TestCase):

  def _read(self, planes, expected_samples, **kwargs):
    """Writes planes of `(name, lines)` and reads them by windows."""
    directory = self.create_tempdir().full_path
    space = xplane_pb2.XSpace()
    for plane_name, lines, *dropped in planes:
      _add_timed_plane(space, plane_name, lines, *dropped)
    _save(directory, space)
    kwargs.setdefault("separator_module", _SEP)
    return trace_timing_lib.read_window_timing(
        directory, expected_samples, **kwargs
    )

  def test_events_in_one_rounding_bucket_keep_their_order(self):
    # Far from the start of the clock, a start held in a double rounds to a
    # multiple of 256 ns. The opening separator (100 ns) and the module after
    # it (50 ns) then get the same start.
    timestamp_ns = 1_796_000_000_000_000_000
    events = [
        (_SEP_EVENT, 1_024_000, 100_000),
        (_MATMUL, 1_124_000, 50_000),
        (_SEP_EVENT, 5_000_000, 2_000_000),
    ]
    timing = self._read(
        [("/device:TPU:0", [("XLA Modules", timestamp_ns, events)])],
        1,
        role_modules={"jit__matmul"},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [50e-9])

  def test_the_span_ends_at_the_latest_end(self):
    # Module b starts inside module a, within the overlap tolerance, and ends
    # before it.
    lines = [
        _modules_line([
            (_SEP_EVENT, 0, 2),
            ("jit_a(1)", 3, 1.5),
            ("jit_b(2)", 3.6, 0.1),
            (_SEP_EVENT, 6, 2),
        ])
    ]
    timing = self._read([("/device:TPU:0", lines)], 1)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.span_sec, [1.5e-6])

  def test_engine_modules_are_counted_per_sample(self):
    def core(slices):
      return (
          "/device:TPU:0" if slices == 1 else "/device:TPU:1",
          [
              _modules_line(
                  _sequence(
                      _window_events(
                          [
                              [(_SLICE, 4)] * slices + [(_MATMUL, 1)],
                              [(_MATMUL, 2)],
                          ],
                          separator_ps=2,
                      )
                  )
              )
          ],
      )

    timing = self._read([core(1), core(2)], 2, role_modules={"jit__matmul"})
    self.assertEqual(timing.failure_reason, "")
    self.assertEqual(timing.engine_module_counts, [{_SLICE_BASE: 3}, {}])

  def _two_core_window(self, core0, core1):
    """Two cores of one mesh, with one window from 0 to 200 us."""
    planes = []
    for core, events in (("0", core0), ("1", core1)):
      planes.append((
          f"/device:TPU:{core}",
          [
              _modules_line(
                  [(_SEP_EVENT, -2, 2)] + events + [(_SEP_EVENT, 200, 2)]
              )
          ],
      ))
    return planes

  def test_a_synchronized_sample_leaves_out_host_gaps_and_engine_modules(self):
    planes = self._two_core_window(
        [("jit_a(1)", 10, 50), (_SLICE, 70, 20), ("jit_b(2)", 100, 50)],
        [("jit_a(1)", 30, 30), (_SLICE, 70, 20), ("jit_b(2)", 100, 50)],
    )
    timing = self._read(planes, 1, synchronized_start=True)
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(timing.synchronized)
    # From the latest start (30 us), each core ran 30 + 50 us of counted work.
    self.assertSequenceAlmostEqual(timing.samples_sec, [80e-6])

  def test_imbalanced_work_without_collectives_keeps_the_slowest_device(self):
    planes = self._two_core_window(
        [("jit_a(1)", 0, 100)], [("jit_a(1)", 50, 10)]
    )
    timing = self._read(planes, 1, synchronized_start=True)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [100e-6])
    self.assertTrue(
        any("did not end their work together" in n for n in timing.notes)
    )

  def test_a_synchronized_tie_goes_to_the_lowest_device(self):
    planes = [
        (
            f"/device:TPU:{core}",
            [
                _modules_line([
                    (_SEP_EVENT, -2, 2),
                    ("jit_a(1)", 10, 50),
                    (_SEP_EVENT, 100, 2),
                ])
            ],
        )
        for core in ("10", "9", "0")
    ]
    timing = self._read(planes, 1, synchronized_start=True)
    self.assertEqual(timing.failure_reason, "")
    self.assertEqual(timing.timing_device, "0")

  def test_joined_synchronized_blocks_keep_their_device_and_bounds(self):
    # Core 0 starts first and waits; core 1 ends 1 us later, so it sets the
    # synchronized time. Core 0 has the longest module time.
    planes = self._two_core_window(
        [("jit_a(1)", 0, 140)], [("jit_a(1)", 40, 100.5)]
    )
    blocks = [self._read(planes, 1, synchronized_start=True) for _ in range(2)]
    joined = trace_timing_lib._join_window_blocks(blocks, [1, 1])
    self.assertEqual(joined.failure_reason, "")
    self.assertEqual(joined.timing_device, "1")
    self.assertLen(joined.sample_bounds_sec, 2)

  def test_a_core_with_only_separators_gets_a_note(self):
    planes = self._two_core_window([("jit_a(1)", 10, 50)], [])
    timing = self._read(planes, 1)
    self.assertEqual(timing.failure_reason, "")
    self.assertTrue(
        any("device 1 ran no counted module" in n for n in timing.notes)
    )

  def test_an_empty_engine_prefix_is_ignored(self):
    lines = [
        _modules_line(
            _sequence(_window_events([[(_MATMUL, 1)]], separator_ps=2))
        )
    ]
    timing = self._read(
        [("/device:TPU:0", lines)], 1, engine_module_prefixes=("",)
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [1e-6])

  def test_a_negative_duration_fails(self):
    lines = [(
        "XLA Modules",
        1_000,
        [
            (_SEP_EVENT, 0, _ps(2)),
            (_MATMUL, _ps(3), -_ps(1)),
            (_SEP_EVENT, _ps(5), _ps(2)),
        ],
    )]
    timing = self._read([("/device:TPU:0", lines)], 1)
    self.assertIn("negative duration", timing.failure_reason)

  def test_dropped_trace_events_fail_the_role(self):
    lines = [
        _modules_line(
            _sequence(_window_events([[(_MATMUL, 1)]], separator_ps=2))
        )
    ]
    timing = self._read([("/device:TPU:0", lines, 3)], 1)
    self.assertIn("dropped 3 trace events", timing.failure_reason)

  def test_megacore_cores_are_one_device(self):
    planes = [
        (
            f"/device:TPU:{core}",
            [
                _modules_line(
                    _sequence(
                        _window_events([[(_MATMUL, duration)]], separator_ps=2)
                    )
                )
            ],
        )
        for core, duration in (("0", 1), ("1", 3))
    ]
    timing = self._read(planes, 1, expected_devices={"0"}, cores_per_device=2)
    self.assertEqual(timing.failure_reason, "")
    self.assertEqual(list(timing.per_device_sec), ["0"])
    self.assertSequenceAlmostEqual(timing.samples_sec, [3e-6])

  def test_barrier_time_is_not_counted_in_a_window(self):
    lines = [
        _modules_line(
            [(_SEP_EVENT, 0, 2), (_MATMUL, 5, 10), (_SEP_EVENT, 20, 2)]
        ),
        ("XLA TraceMe", 1_000, [("barrier-cores", _ps(5), _ps(3))]),
    ]
    timing = self._read([("/device:TPU:0", lines)], 1)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [7e-6])

  def test_a_barrier_inside_a_module_is_counted_in_a_window(self):
    lines = [
        _modules_line(
            [(_SEP_EVENT, 0, 2), (_MATMUL, 5, 10), (_SEP_EVENT, 20, 2)]
        ),
        ("XLA TraceMe", 1_000, [("barrier-cores", _ps(9), _ps(4))]),
    ]
    timing = self._read([("/device:TPU:0", lines)], 1)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(timing.samples_sec, [10e-6])

  def test_named_scopes(self):
    def plane(core):
      modules = [
          (_SEP_EVENT, 0, 2),
          (_MATMUL, 5, 10),
          (_SEP_EVENT, 20, 2),
          (_MATMUL, 25, 10),
          (_SEP_EVENT, 40, 2),
      ]
      scopes = [
          ("attn", 6, 2),
          ("big", 6, 8),
          ("small", 6, 0.5),
          ("mlp", 9, 1),
          ("attn", 26, 3),
          ("big", 26, 8),
          ("small", 26, 0.5),
          ("outer", 30, 15),
      ]
      return (
          f"/device:TPU:{core}",
          [
              _modules_line(modules),
              (
                  "Framework Name Scope",
                  1_000,
                  [(name, _ps(start), _ps(d)) for name, start, d in scopes],
              ),
          ],
      )

    timing = self._read(
        [plane("0"), plane("1")],
        2,
        scope_measurements=["attn", "re:at.*", "mlp", "outer", "none", "re:("],
        all_scopes_min_fraction=0.5,
    )
    self.assertEqual(timing.failure_reason, "")
    statuses = {name: scope.status for name, scope in timing.scopes.items()}
    self.assertEqual(
        statuses,
        {
            "attn": "ok",
            "re:at.*": "ok",
            "mlp": "partial_samples",
            "outer": "not_nested",
            "none": "not_found",
            "re:(": "bad_matcher",
        },
    )
    self.assertSequenceAlmostEqual(
        timing.scopes["attn"].samples_sec, [2e-6, 3e-6]
    )
    self.assertCountEqual(timing.scopes["attn"].per_device_sec, ["0", "1"])
    # `big` runs for 80% of each 10 us sample, `small` for 5%.
    self.assertEqual(list(timing.discovered_scopes), ["big"])

  def test_scopes_without_a_scope_line(self):
    lines = [
        _modules_line(
            _sequence(_window_events([[(_MATMUL, 1)]], separator_ps=2))
        )
    ]
    timing = self._read(
        [("/device:TPU:0", lines)], 1, scope_measurements=["attn"]
    )
    self.assertEqual(timing.scopes["attn"].status, "no_scope_line")


class AnnotateFixesTest(absltest.TestCase):

  def _window_block(self, samples) -> str:
    directory = self.create_tempdir().full_path
    return _write_window_trace(directory, {"0": _window_events(samples)})

  def _window_results(self, role, paths, counts, **extra) -> dict[str, Any]:
    results: dict[str, Any] = {
        f"{role}_timing_mode": "window",
        f"{role}_separator_module": _SEP,
        f"{role}_module_name": "jit__matmul",
        f"{role}_trace_paths": paths,
        f"{role}_trace_dirs": [os.path.dirname(p) for p in paths],
        f"{role}_block_sample_counts": counts,
    }
    results.update(extra)
    return results

  def test_dropping_trace_times_clears_every_trace_key(self):
    good = self._window_block([[(_SLICE, 4), (_MATMUL, 1_000_000)]])
    bad = self._window_block([[(_MATMUL, 1_000_000)]] * 2)
    results = self._window_results("reference", [good], [1])
    results.update(self._window_results("custom", [bad], [1]))
    traced = trace_timing_lib.annotate_results(
        results, ["reference", "custom"], expected_samples=1
    )
    # The reference's own trace gave times, so it is returned as traced.
    self.assertEqual(traced, ["reference"])
    for key in (
        "trace_matched_execution_times_sec",
        "timing_device",
        "timing_module",
        "modules_per_sample",
        "engine_modules",
        "engine_times_sec",
        "window_span_sec",
        "separator_median_us",
    ):
      self.assertNotIn(f"reference_{key}", results)
    self.assertIn("custom", results["timing_integrity_failures"])

  def test_bad_block_entries_never_fall_back_to_the_trace_dir(self):
    path = self._window_block([[(_MATMUL, 1_000_000)]] * 2)
    results = self._window_results(
        "reference", [path], [1], reference_trace_dir=os.path.dirname(path)
    )
    # Without block directories, the old reader fell back to the trace dir.
    del results["reference_trace_dirs"]
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("1 samples but 2 ran", results["reference_timing_failure"])

  def test_bool_block_counts_are_malformed(self):
    directory = self.create_tempdir().full_path
    _write_trace(directory, [1_000_000])
    results: dict[str, Any] = {
        "reference_trace_dir": directory,
        "reference_trace_dirs": [directory],
        "reference_block_sample_counts": [True],
    }
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=1
    )
    self.assertNotIn("reference_trace_matched_execution_times_sec", results)
    self.assertIn("malformed", results["reference_timing_notes"][0])

  def test_trace_files_with_equal_times_go_to_the_last_path(self):
    directory = self.create_tempdir().full_path
    paths = []
    for run in ("run_b", "run_a", "run_c"):
      run_dir = os.path.join(directory, "plugins", "profile", run)
      os.makedirs(run_dir)
      path = os.path.join(run_dir, "host.xplane.pb")
      with open(path, "wb") as handle:
        handle.write(b"")
      os.utime(path, (5, 5))
      paths.append(path)
    self.assertEqual(trace_timing_lib.find_trace_file(directory), max(paths))

  def test_window_engine_modules_are_per_sample_dicts(self):
    path = self._window_block([
        [(_SLICE, 4), (_MATMUL, 1_000_000)],
        [(_SLICE, 4), (_SLICE, 4), (_MATMUL, 1_000_000)],
    ])
    results = self._window_results("reference", [path], [2])
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=2
    )
    self.assertEqual(
        results["reference_engine_modules"],
        [{_SLICE_BASE: 1}, {_SLICE_BASE: 2}],
    )
    self.assertEqual(results["reference_active_tensor_cores"], ["0"])

  def test_scope_results_are_written(self):
    path = self._window_block([[(_MATMUL, 1_000_000)]])
    results = self._window_results(
        "reference",
        [path],
        [1],
        scope_measurements=["attn"],
        all_scopes_min_fraction=2.0,
    )
    trace_timing_lib.annotate_results(
        results, ["reference"], expected_samples=1
    )
    self.assertEqual(
        results["reference_scope_measurements"],
        {
            "scopes": {
                "attn": {
                    "status": "no_scope_line",
                    "times_sec": [],
                    "per_device_sec": {},
                }
            },
            "discovered_scopes": {},
        },
    )
    self.assertTrue(
        any(
            "all_scopes_min_fraction 2.0" in note
            for note in results["reference_timing_notes"]
        )
    )


def _full_scan_time_scope(matches, cores, bounds):
  """Times scopes with a full scan, as before the split by name."""
  # The scope timing before the events were split by name: every sample
  # scans every scope event that starts before the sample ends.
  lib = trace_timing_lib
  per_core = {}
  statuses = []
  for core in sorted(bounds, key=lib._device_sort_key):
    trace = cores[core]
    if not trace.has_scope_line:
      return lib.ScopeTiming(lib.SCOPE_NO_SCOPE_LINE)
    starts = [event.start_ns for event in trace.scopes]
    times = []
    missing = 0
    for low, high in bounds[core]:
      intervals = []
      for event in trace.scopes[: bisect.bisect_left(starts, high)]:
        if event.end_ns <= low or not matches(event.name):
          continue
        if (
            event.start_ns < low - lib._START_ROUNDING_NS
            or event.end_ns > high + lib._START_ROUNDING_NS
        ):
          return lib.ScopeTiming(lib.SCOPE_NOT_NESTED)
        intervals.append((event.start_ns, event.end_ns))
      if not intervals:
        missing += 1
        times.append(0.0)
        continue
      merged = lib._merged_intervals(intervals)
      busy = sum(end - start for start, end in merged)
      busy -= sum(
          lib._overlap_ns(start, end, trace.barriers) for start, end in merged
      )
      times.append(busy / lib._NANOSECONDS_PER_SECOND)
    if missing == len(times):
      statuses.append(lib.SCOPE_NOT_FOUND)
    elif missing:
      statuses.append(lib.SCOPE_PARTIAL_SAMPLES)
    else:
      per_core[core] = times
  if not per_core:
    return lib.ScopeTiming(lib._worst_scope_status(statuses))
  if statuses:
    status = lib._worst_scope_status(statuses)
    if status == lib.SCOPE_NOT_FOUND:
      status = lib.SCOPE_NOT_ON_ALL_DEVICES
    return lib.ScopeTiming(status)
  samples, _ = lib._slowest(per_core)
  return lib.ScopeTiming(lib.SCOPE_OK, samples, per_core)


def _random_case(rng):
  """Returns a random (cores, bounds, samples_sec) scope timing case."""
  lib = trace_timing_lib
  names = ["a", "b", "c", "d", "e"]
  num_samples = rng.randint(1, 6)
  sample_bounds = []
  start = 1000.0
  for _ in range(num_samples):
    length = rng.uniform(2000.0, 8000.0)
    sample_bounds.append((start, start + length))
    start += length + rng.uniform(500.0, 3000.0)
  cores = {}
  bounds = {}
  for core in rng.sample(["0", "1", "2"], rng.randint(1, 3)):
    core_bounds = list(sample_bounds)
    if rng.random() < 0.2:
      rng.shuffle(core_bounds)
    bounds[core] = core_bounds
    scopes = []
    for low, high in sample_bounds:
      for name in names:
        if rng.random() < 0.3:
          continue
        for _ in range(rng.randint(1, 3)):
          event_start = rng.uniform(low, high)
          event_end = rng.uniform(event_start, high)
          if rng.random() < 0.03:
            event_end = high + 1000.0  # Crosses the end of the sample.
          scopes.append(
              lib._ModuleEvent(name, event_start, event_end - event_start)
          )
      if rng.random() < 0.3:
        gap = rng.uniform(high + 1.0, high + 400.0)
        scopes.append(lib._ModuleEvent(rng.choice(names), gap, 50.0))
    scopes.sort(key=lib._event_sort_key)
    barriers = []
    for low, _ in sample_bounds:
      if rng.random() < 0.5:
        barriers.append((low, low + rng.uniform(10.0, 300.0)))
    cores[core] = lib._CoreTrace(
        events=[],
        barriers=barriers,
        scopes=scopes,
        has_scope_line=rng.random() > 0.05,
        dropped_traces=0,
    )
  samples_sec = [(high - low) / 1e9 for low, high in sample_bounds]
  return cores, bounds, samples_sec


class ScopeTimingEquivalenceTest(absltest.TestCase):
  """The split-by-name scope timing gives the results of a full scan."""

  def _full_scan_time_scopes(self, request, cores, bounds, samples_sec):
    lib = trace_timing_lib
    requested = {}
    for matcher in request.matchers:
      matches = lib._scope_matcher(matcher)
      requested[matcher] = (
          lib.ScopeTiming(lib.SCOPE_BAD_MATCHER)
          if matches is None
          else _full_scan_time_scope(matches, cores, bounds)
      )
    discovered = {}
    names = set()
    for core, core_bounds in bounds.items():
      for event in cores[core].scopes:
        if any(
            event.start_ns < high and event.end_ns > low
            for low, high in core_bounds
        ):
          names.add(event.name)
    floor = request.min_fraction * statistics.median(samples_sec)
    for name in sorted(names - set(request.matchers)):
      timing = _full_scan_time_scope(
          lambda other, name=name: other == name, cores, bounds
      )
      if (
          timing.status == lib.SCOPE_OK
          and statistics.median(timing.samples_sec) >= floor
      ):
        discovered[name] = timing
    return requested, discovered

  def test_matches_full_scan_on_random_traces(self):
    rng = random.Random(20261211)
    request = trace_timing_lib._ScopeRequest(
        matchers=("a", trace_timing_lib.SCOPE_REGEX_PREFIX + "b|c"),
        min_fraction=0.01,
    )
    statuses = set()
    for case in range(300):
      cores, bounds, samples_sec = _random_case(rng)
      with self.subTest(case=case):
        got = trace_timing_lib._time_scopes(request, cores, bounds, samples_sec)
        want = self._full_scan_time_scopes(request, cores, bounds, samples_sec)
        self.assertEqual(got, want)
      statuses.update(timing.status for timing in want[0].values())
    # The random traces reach the main statuses.
    self.assertContainsSubset(
        {
            trace_timing_lib.SCOPE_OK,
            trace_timing_lib.SCOPE_NOT_NESTED,
            trace_timing_lib.SCOPE_PARTIAL_SAMPLES,
            trace_timing_lib.SCOPE_NO_SCOPE_LINE,
        },
        statuses,
    )


class OverlapTest(absltest.TestCase):

  def test_overlap_ns_matches_a_sum_over_every_interval(self):
    rng = random.Random(7)
    for _ in range(200):
      points = sorted(rng.sample(range(1000), 2 * rng.randint(0, 8)))
      intervals = [
          (float(points[i]), float(points[i + 1]))
          for i in range(0, len(points), 2)
      ]
      start = float(rng.randint(0, 1000))
      end = float(rng.randint(0, 1000))
      expected = sum(
          max(0.0, min(high, end) - max(low, start)) for low, high in intervals
      )
      self.assertEqual(
          trace_timing_lib._overlap_ns(start, end, intervals),
          expected if end > start else 0.0,
          msg=f"{start=} {end=} {intervals=}",
      )


# An epoch time in nanoseconds. A float64 there has a step of 256 ns, so the
# end of a 200 ns event rounds up to `start + 256`.
_EPOCH_NS = 1.77e18


class BarrierRoundingTest(absltest.TestCase):

  def _trace(self, events, barriers):
    return trace_timing_lib._CoreTrace(
        events=events,
        barriers=barriers,
        scopes=[],
        has_scope_line=False,
        dropped_traces=0,
    )

  def test_rounded_end_does_not_make_a_negative_module_sample(self):
    event = trace_timing_lib._ModuleEvent("jit_f", _EPOCH_NS, 200.0)
    # The overlap is the rounded length, which is longer than the event.
    self.assertGreater(event.end_ns - event.start_ns, event.duration_ns)
    trace = self._trace([event], [(_EPOCH_NS, _EPOCH_NS + 512.0)])
    samples = trace_timing_lib._core_samples(trace, "jit_f", "jit_sep")
    self.assertEqual(samples.samples, [0.0])

  def test_rounded_end_does_not_reduce_a_window(self):
    events = [
        trace_timing_lib._ModuleEvent(_SEP, _EPOCH_NS - 1024.0, 256.0),
        trace_timing_lib._ModuleEvent("jit_f", _EPOCH_NS, 200.0),
        trace_timing_lib._ModuleEvent("jit_f", _EPOCH_NS + 1024.0, 1024.0),
        trace_timing_lib._ModuleEvent(_SEP, _EPOCH_NS + 4096.0, 256.0),
    ]
    trace = self._trace(events, [(_EPOCH_NS, _EPOCH_NS + 512.0)])
    classifier = trace_timing_lib._Classifier(
        separator_prefix=_SEP, role_prefixes=("jit_f",), engine_prefixes=()
    )
    windows, reason = trace_timing_lib._device_windows(
        "0", trace, 1, classifier
    )
    self.assertEqual(reason, "")
    self.assertIsNotNone(windows)
    self.assertEqual(windows.counted_sec, [1024.0 / 1e9])


if __name__ == "__main__":
  absltest.main()
