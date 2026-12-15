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
import json
import os
import random
import statistics
from unittest import mock

from absl.testing import absltest

from tensorflow.tsl.profiler.protobuf import xplane_pb2  # pylint: disable=g-direct-tensorflow-import
from xprof.xloop import kineto_xspace_lib
from xprof.xloop import trace_timing_lib

_ROLE = "xloop_reference_feedbeef0001"
_SEP = "xloop_sep_feedbeef0001"
# Test data is read relative to this file, so the test also runs from the
# exported source tree.
_TESTDATA = os.path.join(os.path.dirname(__file__), "testdata", "kineto")
# Recorded on one H100 with eval_torch_cuda_lib.run_role_block: one block of
# 10 samples (cut from 25) of a bf16 4096^3 matmul compiled by inductor. So
# each call also opens torch.compile's own "## Call CompiledFxGraph ##" range.
_MATMUL_FIXTURE = "matmul_compiled_block.pt.trace.json"


def _host_range(name, ts, dur, tid=1):
  return {
      "ph": "X",
      "cat": "user_annotation",
      "name": name,
      "pid": 9,
      "tid": tid,
      "ts": ts,
      "dur": dur,
  }


def _launch(ts, correlation, tid=1, name="cudaLaunchKernel"):
  return {
      "ph": "X",
      "cat": "cuda_runtime",
      "name": name,
      "pid": 9,
      "tid": tid,
      "ts": ts,
      "dur": 1.0,
      "args": {"correlation": correlation},
  }


def _kernel(name, ts, dur, correlation=None, device=0, cat="kernel"):
  args = {"device": device, "stream": 7}
  if correlation is not None:
    args["correlation"] = correlation
  return {
      "ph": "X",
      "cat": cat,
      "name": name,
      "pid": device,
      "tid": 7,
      "ts": ts,
      "dur": dur,
      "args": args,
  }


def _device_range(name, ts, dur, device=0):
  return {
      "ph": "X",
      "cat": "gpu_user_annotation",
      "name": name,
      "pid": device,
      "tid": 7,
      "ts": ts,
      "dur": dur,
      "args": {"device": device},
  }


class _Trace:
  """Builds a Kineto-like trace: separator, then (sample, separator) * n."""

  def __init__(self):
    self.events = []
    self._host_ts = 100.0
    self._device_ts = 10_000.0
    self._correlation = 0

  def _next_correlation(self):
    self._correlation += 1
    return self._correlation

  def call(self, kind, name, kernels, inner_range=None, gap_us=3.0):
    """Adds one engine range whose launches run `kernels` (name, dur)."""
    host_start = self._host_ts
    range_name = kineto_xspace_lib.range_name(kind, name)
    launches = []
    for kernel_name, dur in kernels:
      correlation = self._next_correlation()
      self.events.append(_launch(self._host_ts + 0.5, correlation))
      self._host_ts += 2.0
      launches.append(_kernel(kernel_name, self._device_ts, dur, correlation))
      self._device_ts += dur + 0.2
    self.events.append(
        _host_range(range_name, host_start, self._host_ts - host_start)
    )
    if inner_range is not None:
      self.events.append(
          _host_range(
              inner_range, host_start + 0.1, self._host_ts - host_start - 0.2
          )
      )
    self.events.extend(launches)
    self._host_ts += 1.0
    self._device_ts += gap_us

  def kernel_without_range(self, kernel_name, dur):
    self.events.append(_kernel(kernel_name, self._device_ts, dur))
    self._device_ts += dur + 0.2

  def json(self):
    return {"traceEvents": self.events}


def _block(samples_us, **kwargs):
  trace = _Trace()
  sep_kernels = [("Memset (Device)", 0.8), ("spin_kernel(long)", 1.9)]
  trace.call(kineto_xspace_lib.SEPARATOR, _SEP, sep_kernels)
  for sample in samples_us:
    trace.call(
        kineto_xspace_lib.ROLE,
        _ROLE,
        [("gemm_kernel<bf16>(int)", sample)],
        **kwargs,
    )
    trace.call(kineto_xspace_lib.SEPARATOR, _SEP, sep_kernels)
  return trace


def _linear_innermost(ranges, start_us, end_us):
  """A copy of the linear scan that `_InnermostFinder` replaces."""
  tolerance = kineto_xspace_lib._TOLERANCE_US
  best = None
  for candidate in ranges:
    if candidate.start_us > start_us + tolerance:
      break
    if (
        candidate.start_us - tolerance <= start_us
        and end_us <= candidate.end_us + tolerance
    ):
      if best is None or (
          candidate.end_us - candidate.start_us < best.end_us - best.start_us
      ):
        best = candidate
  return best


def _linear_host_ranges_by_correlation(events):
  """A copy of `_host_ranges_by_correlation` with the linear scan."""
  ranges = {}
  launches = []
  for event in events:
    category = event.get("cat")
    if category == "user_annotation" and kineto_xspace_lib._is_engine_range(
        event
    ):
      ranges.setdefault((event.get("pid"), event.get("tid")), []).append(
          kineto_xspace_lib._to_range(event)
      )
    elif category in ("cuda_runtime", "cuda_driver"):
      launches.append(event)
  for thread_ranges in ranges.values():
    thread_ranges.sort(key=lambda r: r.start_us)
  found = {}
  for launch in launches:
    correlation = launch.get("args", {}).get("correlation")
    if correlation is None:
      continue
    thread_ranges = ranges.get((launch.get("pid"), launch.get("tid")), [])
    start = float(launch["ts"])
    match = _linear_innermost(thread_ranges, start, start)
    if match is not None:
      found[correlation] = match
  return found


def _random_time(rng, anchors):
  """Returns a time at or near an anchor, or a random time."""
  if anchors and rng.random() < 0.7:
    return rng.choice(anchors) + rng.choice(
        [0.0, 0.001, -0.001, 0.002, -0.002, 0.003, -0.003, 0.5, -0.5]
    )
  return round(rng.uniform(0.0, 30.0), 3)


def _random_ranges(rng, count):
  """Returns ranges sorted by start, with ties, nesting and zero lengths."""
  ranges = []
  for index in range(count):
    start = rng.choice(
        [rng.randint(0, 40) * 0.5, round(rng.uniform(0.0, 20.0), 3)]
    )
    duration = rng.choice([
        0.0,
        0.001,
        0.002,
        0.003,
        rng.randint(0, 10) * 0.5,
        round(rng.uniform(0.0, 15.0), 3),
    ])
    ranges.append(
        kineto_xspace_lib._Range(
            f"xloop.role/r{index}", start, start + duration
        )
    )
  ranges.sort(key=lambda r: r.start_us)
  return ranges


def _random_queries(rng, ranges, count):
  """Returns (start, end) queries, a few with a negative duration."""
  anchors = [r.start_us for r in ranges] + [r.end_us for r in ranges]
  queries = []
  for _ in range(count):
    start = _random_time(rng, anchors)
    if rng.random() < 0.05:
      end = start - rng.choice([0.001, 0.5, 3.0])
    elif rng.random() < 0.4:
      end = start
    else:
      end = max(start, _random_time(rng, anchors))
    queries.append((start, end))
  return queries


class KinetoXSpaceTest(absltest.TestCase):

  def _timing(self, trace, samples):
    path = self.create_tempfile(
        "t.pt.trace.json", content=json.dumps(trace)
    ).full_path
    run_dir = self.create_tempdir().full_path
    xspace_path, stats = kineto_xspace_lib.write_trace(path, run_dir)
    timing = trace_timing_lib.read_window_timing(
        run_dir,
        expected_samples=samples,
        separator_module=_SEP,
        role_modules={_ROLE},
    )
    return timing, stats, xspace_path

  def test_times_each_window_and_merges_separator_kernels(self):
    timing, stats, _ = self._timing(_block([10.0, 11.0, 12.5]).json(), 3)
    self.assertEqual(timing.failure_reason, "")
    self.assertSequenceAlmostEqual(
        [s * 1e6 for s in timing.samples_sec], [10.0, 11.0, 12.5], places=3
    )
    # Memset + spin kernel, 0.2 us apart: one separator of 2.9 us each.
    self.assertLen(timing.separator_sec, 4)
    for seconds in timing.separator_sec:
      self.assertAlmostEqual(seconds * 1e6, 2.9, places=3)
    self.assertEqual(
        stats["/device:GPU:0"],
        kineto_xspace_lib.PlaneStats(
            activities=11,
            by_correlation=11,
            by_device_range=0,
            unattributed=0,
            separators=4,
        ),
    )

  def test_inner_range_of_the_callable_does_not_hide_the_role(self):
    trace = _block([10.0, 20.0], inner_range="## Call CompiledFxGraph f00 ##")
    timing, _, _ = self._timing(trace.json(), 2)
    self.assertEqual(timing.failure_reason, "")
    self.assertEqual(timing.module_names, (f"{_ROLE}/gemm_kernel<bf16>",))

  def test_busy_time_and_span_of_two_kernels(self):
    trace = _Trace()
    sep = [("spin_kernel", 1.0)]
    trace.call(kineto_xspace_lib.SEPARATOR, _SEP, sep)
    trace.call(kineto_xspace_lib.ROLE, _ROLE, [("k1", 4.0), ("k2", 5.0)])
    trace.call(kineto_xspace_lib.SEPARATOR, _SEP, sep)
    timing, _, _ = self._timing(trace.json(), 1)
    self.assertAlmostEqual(timing.samples_sec[0] * 1e6, 9.0, places=3)
    self.assertAlmostEqual(timing.span_sec[0] * 1e6, 9.2, places=3)

  def test_device_range_is_the_fallback_without_correlation(self):
    trace = {
        "traceEvents": [
            _device_range(f"xloop.sep/{_SEP}", 0.0, 1.0),
            _kernel("spin", 0.0, 1.0),
            _device_range(f"xloop.role/{_ROLE}", 5.0, 7.0),
            _kernel("gemm", 5.0, 7.0),
            _device_range(f"xloop.sep/{_SEP}", 20.0, 1.0),
            _kernel("spin", 20.0, 1.0),
        ]
    }
    timing, stats, _ = self._timing(trace, 1)
    self.assertEqual(timing.failure_reason, "")
    self.assertAlmostEqual(timing.samples_sec[0] * 1e6, 7.0, places=3)
    self.assertEqual(stats["/device:GPU:0"].by_device_range, 3)

  def test_missing_separator_fails_the_role(self):
    trace = _block([10.0, 11.0])
    del trace.events[-4:]  # The last separator: launches, range, kernels.
    timing, _, _ = self._timing(trace.json(), 2)
    self.assertIn("separators", timing.failure_reason)

  def test_kernel_outside_every_range_is_unattributed(self):
    trace = _block([10.0])
    trace.events.insert(0, _kernel("stray", 10_005.0, 0.5))
    timing, stats, _ = self._timing(trace.json(), 1)
    self.assertEqual(stats["/device:GPU:0"].unattributed, 1)
    self.assertTrue(
        timing.failure_reason or any("unattributed" in n for n in timing.notes)
    )

  def test_one_plane_per_device_in_the_xplane_schema(self):
    trace = _block([10.0]).json()
    trace["traceEvents"].append(_kernel("other", 50.0, 1.0, device=1))
    space_bytes, stats = kineto_xspace_lib.convert(trace)
    space = xplane_pb2.XSpace.FromString(space_bytes)
    self.assertEqual(
        [plane.name for plane in space.planes],
        ["/device:GPU:0", "/device:GPU:1"],
    )
    line = space.planes[0].lines[0]
    self.assertEqual(line.name, "XLA Modules")
    names = {m.name for m in space.planes[0].event_metadata.values()}
    self.assertIn(_SEP, names)
    self.assertIn(f"{_ROLE}/gemm_kernel<bf16>", names)
    self.assertEqual(stats["/device:GPU:1"].unattributed, 1)

  def test_range_name_rejects_unknown_kinds(self):
    with self.assertRaisesRegex(ValueError, "unknown range kind"):
      kineto_xspace_lib.range_name("module", "x")

  def test_innermost_finder_matches_the_linear_scan(self):
    rng = random.Random(20261213)
    for trial in range(400):
      ranges = _random_ranges(rng, rng.randint(0, 30))
      queries = _random_queries(rng, ranges, rng.randint(1, 40))
      # In order of the start, as the callers ask, and in a random order,
      # which takes the fallback for the queries that go back in time.
      shuffled = list(queries)
      rng.shuffle(shuffled)
      for order in (sorted(queries, key=lambda q: q[0]), shuffled):
        finder = kineto_xspace_lib._InnermostFinder(ranges)
        for start, end in order:
          with self.subTest(trial=trial, start=start, end=end):
            # The same object: of two equal ranges, the first one wins.
            self.assertIs(
                finder.find(start, end),
                _linear_innermost(ranges, start, end),
            )

  def test_host_ranges_match_the_linear_scan(self):
    rng = random.Random(1213)
    for trial in range(200):
      events = []
      for tid in (1, 2):
        for host_range in _random_ranges(rng, rng.randint(0, 12)):
          events.append(
              _host_range(
                  host_range.name,
                  host_range.start_us,
                  host_range.end_us - host_range.start_us,
                  tid=tid,
              )
          )
      anchors = [float(e["ts"]) for e in events]
      for _ in range(rng.randint(0, 30)):
        # Few correlation ids, so that some repeat and the later one wins.
        events.append(
            _launch(
                _random_time(rng, anchors),
                rng.randint(0, 8),
                tid=rng.choice((1, 2, 3)),
            )
        )
      rng.shuffle(events)
      with self.subTest(trial=trial):
        # Each call builds its own ranges, so they are compared by value. The
        # names in a thread differ, so a different tie-break would show.
        self.assertEqual(
            kineto_xspace_lib._host_ranges_by_correlation(events),
            _linear_host_ranges_by_correlation(events),
        )

  def test_sorted_queries_do_not_rescan_the_ranges(self):
    block_trace = _block(
        [10.0, 11.0, 12.5], inner_range="## Call CompiledFxGraph ##"
    ).json()
    device_trace = {
        "traceEvents": [
            _device_range(f"xloop.sep/{_SEP}", 0.0, 1.0),
            _kernel("spin", 0.0, 1.0),
            _device_range(f"xloop.role/{_ROLE}", 5.0, 7.0),
            _kernel("gemm", 5.0, 7.0),
            _device_range(f"xloop.sep/{_SEP}", 20.0, 1.0),
            _kernel("spin", 20.0, 1.0),
        ]
    }
    with mock.patch.object(
        kineto_xspace_lib,
        "_innermost",
        autospec=True,
        side_effect=kineto_xspace_lib._innermost,
    ) as linear_scan:
      _, block_stats = kineto_xspace_lib.convert(block_trace)
      _, device_stats = kineto_xspace_lib.convert(device_trace)
    # Launches and activities come in order of their start, so the sweep
    # answers every query without the linear scan.
    linear_scan.assert_not_called()
    self.assertEqual(block_stats["/device:GPU:0"].by_correlation, 11)
    self.assertEqual(device_stats["/device:GPU:0"].by_device_range, 3)

  def test_recorded_h100_block(self):
    trace = kineto_xspace_lib.read_chrome_trace(
        os.path.join(_TESTDATA, _MATMUL_FIXTURE)
    )
    space, stats = kineto_xspace_lib.convert(trace)
    del space
    plane = stats["/device:GPU:0"]
    # One eager kernel of the harness runs before the first separator, outside
    # every range, where the reader times nothing. All others are charged by
    # their correlation id.
    self.assertEqual(plane.unattributed, 1)
    self.assertEqual(plane.by_correlation, plane.activities - 1)
    names = [
        e["name"]
        for e in trace["traceEvents"]
        if e.get("cat") == "user_annotation"
    ]
    role = next(n for n in names if n.startswith("xloop.role/"))
    sep = next(n for n in names if n.startswith("xloop.sep/"))
    samples = sum(1 for n in names if n == role)
    path = self.create_tempfile(
        "h100.pt.trace.json", content=json.dumps(trace)
    ).full_path
    run_dir = self.create_tempdir().full_path
    kineto_xspace_lib.write_trace(path, run_dir)
    timing = trace_timing_lib.read_window_timing(
        run_dir,
        expected_samples=samples,
        separator_module=sep.removeprefix("xloop.sep/"),
        role_modules={role.removeprefix("xloop.role/")},
    )
    self.assertEqual(timing.failure_reason, "")
    self.assertLen(timing.samples_sec, samples)
    self.assertTrue(any("before the first" in note for note in timing.notes))
    # bf16 4096^3 on H100 took 168-171 us per sample in every recorded run.
    self.assertBetween(statistics.median(timing.samples_sec) * 1e6, 150, 200)


if __name__ == "__main__":
  absltest.main()
