"""Unit tests for gap_labels."""

from collections.abc import Sequence
from typing import Any

from absl.testing import absltest

from xprof.cli.internal import gap_labels
try:
  from xprof.cli.tests import gap_labels_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import gap_labels_test_utils as test_utils

_MS_PER_US = 1e-3


def _gpu_space(with_correlation: bool) -> Any:
  """A GPU trace: runs at 0, 200 and 400 us and five kernels."""
  xspace = test_utils.new_space()
  host = test_utils.PlaneBuilder(xspace.planes.add(name="/host:CPU"))
  gpu = test_utils.PlaneBuilder(xspace.planes.add(name="/device:GPU:0"))
  modules = gpu.line("XLA Modules")
  for start in (0, 200, 400):
    gpu.event(modules, "jit_train(1)", start, start + 100)
  stream = gpu.line("Stream #1(Compute)")
  for name, start, end, corr in (
      ("k1", 0, 100, 10),
      ("k2", 150, 200, 11),
      ("k3", 220, 300, 12),
      ("k4", 310, 400, 12),
      ("k5", 400, 500, 13),
  ):
    gpu.event(stream, name, start, end, correlation_id=corr)
  launches = host.line("python")
  for corr, start, end in ((11, 120, 130), (12, 140, 141)):
    if with_correlation:
      host.event(
          launches,
          "cuLaunchKernel",
          start,
          end,
          correlation_id=corr,
          device_id=0,
      )
    else:
      host.event(launches, "cuLaunchKernel", start, end)
  return xspace


def _host_h_traces(file_names: Sequence[str]) -> list[tuple[str, Any]]:
  """One TPU trace of host 'h' without core details per file name."""
  traces = []
  for file_name in file_names:
    xspace, host, device = test_utils.space()
    xspace.hostnames.append("h")
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    host.line("main")
    traces.append((file_name, xspace))
  return traces


class GapLabelsTest(absltest.TestCase):

  def assertMs(self, actual: float, expected_us: float) -> None:
    self.assertAlmostEqual(actual, expected_us * _MS_PER_US, places=9)

  def test_tpu_gap_is_split_by_the_launching_thread(self):
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    main = host.line("main")
    host.event(main, "PjRtStreamExecutorClient::Execute", 100, 120)
    host.event(main, "train_step_python", 120, 140)
    host.event(main, "DoEnqueueProgram", 150, 160, run_id=2, device_ordinal=0)
    # The run with run_id 3 has no enqueue call: its gap is unattributed.

    result = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])

    totals = result["totals"]
    self.assertTrue(result["available"])
    self.assertIsNone(result["null_reason"])
    self.assertMs(totals["inter_program_gap_ms"], 200)
    parts = totals["idle_ms_by_label"]
    self.assertMs(parts["runtime"], 20)
    self.assertMs(parts["host_op"], 20)
    self.assertMs(parts["untraced"], 10)
    self.assertMs(parts["launch_call"], 25)
    self.assertMs(parts["queued_wait"], 25)
    self.assertMs(parts["unattributed"], 100)
    self.assertEqual(totals["top_label"], "unattributed")
    self.assertEqual(totals["count_by_label"]["launch_call"], 1)
    self.assertEqual(totals["count_by_label"]["unattributed"], 1)
    # Both groups hold one 100 us gap; ties go by (label, drain, op).
    self.assertEqual(
        [(g["label"], g["covering_op"]) for g in result["top_groups"]],
        [("launch_call", "DoEnqueueProgram"), ("unattributed", None)],
    )
    self.assertEqual(list(result["per_core"]), ["/device:TPU:0"])

  def test_tpu_gap_inside_one_run_is_device_internal(self):
    xspace, host, device = test_utils.space()
    modules = device.line("XLA Modules")
    ops = device.line("XLA Ops")
    for start, run_id in ((0, 1), (200, 2), (400, 3)):
      device.event(modules, "jit_step(7)", start, start + 100, run_id=run_id)
    # Run 1: a 2 us gap (below the noise floor). Run 2: a 10 us gap. The
    # while op contains its body and is not a leaf.
    device.event(ops, "%a = f32[8] fusion(%p)", 0, 50)
    device.event(ops, "%b = f32[8] fusion(%p)", 52, 100)
    device.event(ops, "%w = (f32[8]) while(%t), body=%body", 200, 300)
    device.event(ops, "%c = f32[8] fusion(%p)", 200, 240)
    device.event(ops, "%d = f32[8] fusion(%p)", 250, 300)
    device.event(ops, "%e = f32[8] fusion(%p)", 400, 500)
    enqueues = host.line("main")
    for run_id, start in ((2, 100), (3, 300)):
      host.event(
          enqueues,
          "DoEnqueueProgram",
          start,
          start + 1,
          run_id=run_id,
          device_ordinal=0,
      )

    totals = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

    self.assertEqual(totals["device_internal_count"], 1)
    self.assertMs(totals["device_internal_ms"], 10)
    self.assertEqual(totals["below_noise_count"], 1)
    self.assertMs(totals["inter_program_gap_ms"], 200)

  def test_tpu_gap_below_noise_floor_is_counted_not_labelled(self):
    xspace, _, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (103, 200, 2), (300, 400, 3)])

    totals = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

    self.assertEqual(totals["below_noise_count"], 1)
    self.assertMs(totals["inter_program_gap_ms"], 100)
    self.assertEqual(sum(totals["count_by_label"].values()), 1)

  def test_sync_call_over_gap_start_is_a_sync_drain(self):
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    main = host.line("main")
    host.event(main, "$api.py:2464 block_until_ready", 95, 130)
    host.event(main, "DoEnqueueProgram", 199, 200, run_id=2, device_ordinal=0)
    host.event(main, "DoEnqueueProgram", 399, 400, run_id=3, device_ordinal=0)

    result = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])

    totals = result["totals"]
    self.assertMs(totals["sync_drain_ms"], 100)
    self.assertMs(totals["starved_ms"], 100)
    self.assertMs(totals["sync_gain_ms"], 35)
    drain_group = next(
        g for g in result["top_groups"] if g["drain_type"] == "sync_drain"
    )
    self.assertMs(drain_group["sync_gain_ms"], 35)

  def test_untraced_gap_reports_the_busy_other_thread(self):
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    main = host.line("main")
    host.event(main, "DoEnqueueProgram", 199, 200, run_id=2, device_ordinal=0)
    host.event(main, "DoEnqueueProgram", 399, 400, run_id=3, device_ordinal=0)
    worker = host.line("input_worker")
    host.event(worker, "decode_batch", 100, 200)

    result = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])

    top = result["top_groups"][0]
    self.assertEqual(top["label"], "untraced")
    self.assertEqual(top["other_thread"], "input_worker")

  def test_top_groups_keep_the_five_largest(self):
    xspace, host, device = test_utils.space()
    modules = device.line("XLA Modules")
    ops = device.line("XLA Ops")
    main = host.line("main")
    start = 0
    for run_id in range(1, 8):
      device.event(modules, "jit_step(7)", start, start + 100, run_id=run_id)
      device.event(ops, "%f = f32[8] fusion(%p)", start, start + 100)
      gap = 10 * run_id
      if run_id < 7:
        host.event(main, f"host_op_{run_id}", start + 100, start + 100 + gap)
        host.event(
            main,
            "DoEnqueueProgram",
            start + 99 + gap,
            start + 100 + gap,
            run_id=run_id + 1,
            device_ordinal=0,
        )
      start += 100 + gap

    groups = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])[
        "top_groups"
    ]

    self.assertEqual(
        [g["covering_op"] for g in groups],
        [f"host_op_{k}" for k in (6, 5, 4, 3, 2)],
    )
    self.assertTrue(all(g["label"] == "host_op" for g in groups))

  def test_gpu_gap_is_joined_by_correlation_id(self):
    xspace = _gpu_space(with_correlation=True)

    result = gap_labels.compute_idle_gaps([("g.xplane.pb", xspace)])

    totals = result["totals"]
    self.assertIsNone(result["null_reason"])
    self.assertMs(totals["inter_program_gap_ms"], 70)
    parts = totals["idle_ms_by_label"]
    self.assertMs(parts["untraced"], 20)
    self.assertMs(parts["launch_call"], 25)
    self.assertMs(parts["queued_wait"], 25)
    self.assertMs(parts["unattributed"], 0)
    # k3 and k4 share correlation id 12: their 10 us gap is device internal.
    self.assertEqual(totals["device_internal_count"], 1)
    self.assertMs(totals["device_internal_ms"], 10)
    self.assertEqual(list(result["per_core"]), ["/device:GPU:0"])

  def test_gpu_without_host_correlation_is_unattributed(self):
    xspace = _gpu_space(with_correlation=False)

    result = gap_labels.compute_idle_gaps([("g.xplane.pb", xspace)])

    self.assertTrue(result["available"])
    self.assertIsNone(result["null_reason"])
    self.assertEqual(
        result["missing_events"], {"g.xplane.pb": ["host correlation_id"]}
    )
    self.assertMs(result["totals"]["idle_ms_by_label"]["unattributed"], 70)

  def test_session_without_trace_files_has_no_host_cpu_plane(self):
    result = gap_labels.compute_idle_gaps([])

    self.assertFalse(result["available"])
    self.assertEqual(result["null_reason"], "no_host_cpu_plane")

  def test_capture_without_host_plane_is_not_available(self):
    xspace = test_utils.new_space()
    device = test_utils.PlaneBuilder(xspace.planes.add(name="/device:TPU:0"))
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])

    result = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])

    self.assertFalse(result["available"])
    self.assertEqual(result["null_reason"], "no_host_cpu_plane")

  def test_full_training_steps_are_the_windows(self):
    xspace, _, device = test_utils.space()
    test_utils.tpu_runs(
        device, [(0, 100, 1), (200, 300, 2), (400, 500, 3), (600, 700, 4)]
    )
    steps = device.line("Steps")
    for start, end in ((0, 200), (200, 400), (400, 600), (600, 700)):
      device.event(steps, f"{start}", start, end)

    totals = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

    # The capture clips the first and the last step. Only the gaps inside
    # the two full steps count, not the gap at 100-200 us.
    self.assertMs(totals["inter_program_gap_ms"], 200)

  def test_multi_host_cores_are_keyed_by_host(self):
    traces = []
    for host_name in ("h0", "h1"):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append(host_name)
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      traces.append((f"{host_name}.xplane.pb", xspace))

    result = gap_labels.compute_idle_gaps(traces)

    self.assertEqual(
        list(result["per_core"]), ["h0//device:TPU:0", "h1//device:TPU:0"]
    )

  def test_colliding_planes_take_the_global_core_id(self):
    traces = []
    for file_name, global_core_id in (("a.xplane.pb", 3), ("b.xplane.pb", 5)):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append("h")
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      # core_details: field 6 (global_core_id) as a varint.
      test_utils.add_plane_stat(
          xspace.planes[1],
          "core_details",
          bytes_value=bytes([6 << 3, global_core_id]),
      )
      host.line("main")
      traces.append((file_name, xspace))

    result = gap_labels.compute_idle_gaps(traces)

    self.assertEqual(
        sorted(result["per_core"]), ["/device:TPU:3", "/device:TPU:5"]
    )

  def test_colliding_planes_without_core_details_keep_every_core(self):
    traces = []
    for file_name in ("rank0.xplane.pb", "rank1.xplane.pb"):
      xspace, host, device = test_utils.space()
      xspace.hostnames.append("h")
      test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
      host.line("main")
      traces.append((file_name, xspace))

    result = gap_labels.compute_idle_gaps(traces)

    self.assertEqual(
        sorted(result["per_core"]),
        ["rank0//device:TPU:0", "rank1//device:TPU:0"],
    )
    self.assertMs(
        result["totals"]["inter_program_gap_ms"],
        2 * 200,
    )
    self.assertMs(
        sum(c["inter_program_gap_ms"] for c in result["per_core"].values()),
        2 * 200,
    )

  def test_colliding_file_stems_are_keyed_by_file_name(self):
    # The '<file stem>/' keys still collide.
    result = gap_labels.compute_idle_gaps(
        _host_h_traces(("host.xplane.pb", "host.xspace.pb"))
    )

    self.assertEqual(
        sorted(result["per_core"]),
        ["host.xplane.pb//device:TPU:0", "host.xspace.pb//device:TPU:0"],
    )

  def test_same_file_name_in_two_directories_keeps_every_core(self):
    result = gap_labels.compute_idle_gaps(
        _host_h_traces(
            ("/run/rank0/host.xplane.pb", "/run/rank1/host.xplane.pb")
        )
    )

    self.assertEqual(
        sorted(result["per_core"]),
        [
            "rank0/host.xplane.pb//device:TPU:0",
            "rank1/host.xplane.pb//device:TPU:0",
        ],
    )
    self.assertMs(
        sum(c["inter_program_gap_ms"] for c in result["per_core"].values()),
        2 * 200,
    )

  def test_session_totals_are_the_sum_of_the_core_totals(self):
    result = gap_labels.compute_idle_gaps(
        _host_h_traces(("rank0.xplane.pb", "rank1.xplane.pb"))
    )

    totals = result["totals"]
    cores = list(result["per_core"].values())
    self.assertEqual(list(totals)[: len(cores[0])], list(cores[0]))
    for label in gap_labels.GAP_LABELS:
      self.assertEqual(
          totals["idle_ms_by_label"][label],
          sum(c["idle_ms_by_label"][label] for c in cores),
      )
    self.assertEqual(
        totals["below_noise_count"],
        sum(c["below_noise_count"] for c in cores),
    )

  def test_zero_duration_events_do_not_count_as_busy(self):
    xspace, host, device = test_utils.space()
    modules = device.line("XLA Modules")
    ops = device.line("XLA Ops")
    for start, run_id in ((0, 1), (200, 2), (400, 3)):
      device.event(modules, "jit_step(7)", start, start + 100, run_id=run_id)
    device.event(ops, "%a = f32[8] fusion(%p)", 0, 100)
    # A 10 us gap inside run 2 with a zero-duration op in it.
    device.event(ops, "%c = f32[8] fusion(%p)", 200, 240)
    device.event(ops, "%z = f32[8] fusion(%p)", 245, 245)
    device.event(ops, "%d = f32[8] fusion(%p)", 250, 300)
    device.event(ops, "%e = f32[8] fusion(%p)", 400, 500)
    main = host.line("main")
    # A zero-duration host event at the gap start covers nothing.
    host.event(main, "train_step_python", 100, 100)
    host.event(main, "DoEnqueueProgram", 199, 200, run_id=2, device_ordinal=0)
    host.event(main, "DoEnqueueProgram", 399, 400, run_id=3, device_ordinal=0)

    totals = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

    self.assertMs(totals["device_internal_ms"], 10)
    self.assertMs(totals["idle_ms_by_label"]["host_op"], 0)
    self.assertMs(totals["idle_ms_by_label"]["untraced"], 198)
    self.assertMs(totals["idle_ms_by_label"]["launch_call"], 2)

  def test_aggregated_host_event_has_zero_duration(self):
    # An event with num_occurrences (even 0 or 1) has no timeline span: it
    # starts at its line start and its duration is 0.
    for num_occurrences in (0, 1, 3):
      with self.subTest(num_occurrences=num_occurrences):
        xspace, host, device = test_utils.space()
        test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
        main = host.line("main")
        host.event(main, "train_step_python", 120, 270)
        main.events[-1].num_occurrences = num_occurrences
        host.event(
            main, "DoEnqueueProgram", 199, 200, run_id=2, device_ordinal=0
        )
        host.event(
            main, "DoEnqueueProgram", 399, 400, run_id=3, device_ordinal=0
        )

        result = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])

        labels = result["totals"]["idle_ms_by_label"]
        self.assertMs(labels["host_op"], 0)
        self.assertMs(labels["untraced"], 198)

  def test_leaf_ops_skip_containers_behind_a_longer_overlapping_op(self):
    # a [0, 100) and b [10, 200) overlap; c [20, 30) is inside both and d
    # [150, 160) is inside b only, so c and d are the leaves. The zero-length
    # z is not a leaf.
    xspace, _, device = test_utils.space()
    ops = device.line("XLA Ops")
    for name, start, end in (
        ("%a = f32[8] fusion(%p)", 0, 100),
        ("%b = f32[8] fusion(%p)", 10, 200),
        ("%c = f32[8] add(%p)", 20, 30),
        ("%z = f32[8] add(%p)", 40, 40),
        ("%d = f32[8] add(%p)", 150, 160),
    ):
      device.event(ops, name, start, end)

    leaves = gap_labels._leaf_ops(xspace.planes[1])  # pylint: disable=protected-access

    ps = test_utils.PS_PER_US
    self.assertEqual(leaves, [(20 * ps, 30 * ps), (150 * ps, 160 * ps)])

  def test_total_coverage_is_the_sum_of_the_coverage(self):
    timeline = gap_labels._ThreadTimeline(  # pylint: disable=protected-access
        [(0, 10, "a"), (2, 4, "b"), (20, 30, "c")]
    )

    self.assertEqual(timeline.total_coverage(1, 25), 14)
    self.assertEqual(
        timeline.total_coverage(1, 25), sum(timeline.coverage(1, 25).values())
    )

  def test_unavailable_result_has_no_data(self):
    result = gap_labels.unavailable_result("session_fetch_failed")

    self.assertFalse(result["available"])
    self.assertEqual(result["null_reason"], "session_fetch_failed")
    self.assertEqual(result["per_core"], {})
    self.assertIsNone(result["totals"]["top_label"])
    self.assertEqual(result["top_groups"], [])

  def test_control_flow_op_without_a_shape_is_not_a_leaf(self):
    xspace, host, device = test_utils.space()
    modules = device.line("XLA Modules")
    ops = device.line("XLA Ops")
    for start, run_id in ((0, 1), (200, 2), (400, 3), (600, 4)):
      device.event(modules, "jit_step(7)", start, start + 100, run_id=run_id)
      if start != 200:
        device.event(ops, "%f = f32[8] fusion(%p)", start, start + 100)
    # Run 2 holds only a while op with no shape before its opcode. It is a
    # container, so the whole run is device internal idle time.
    device.event(ops, "%w = while(%t),   body=%body", 200, 300)
    host.line("main")

    totals = gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

    self.assertEqual(totals["device_internal_count"], 1)
    self.assertMs(totals["device_internal_ms"], 100)

  def _drain_totals(self, sync_start: float, sync_end: float) -> Any:
    """Totals of a trace with one sync call near the gap [100, 200) us."""
    xspace, host, device = test_utils.space()
    test_utils.tpu_runs(device, [(0, 100, 1), (200, 300, 2), (400, 500, 3)])
    main = host.line("main")
    host.event(main, "$api.py:1 block_until_ready", sync_start, sync_end)
    host.event(main, "DoEnqueueProgram", 199, 200, run_id=2, device_ordinal=0)
    host.event(main, "DoEnqueueProgram", 399, 400, run_id=3, device_ordinal=0)
    return gap_labels.compute_idle_gaps([("h.xplane.pb", xspace)])["totals"]

  def test_sync_call_starting_before_the_probe_point_drains(self):
    # The probe point is 105 us: a call [104, 106) spans it.
    totals = self._drain_totals(104, 106)

    self.assertMs(totals["sync_drain_ms"], 100)
    self.assertMs(totals["sync_gain_ms"], 2)

  def test_zero_length_sync_call_at_the_probe_point_drains(self):
    totals = self._drain_totals(105, 105)

    self.assertMs(totals["sync_drain_ms"], 100)
    self.assertMs(totals["sync_gain_ms"], 0)

  def test_sync_call_ending_at_the_probe_point_drains(self):
    totals = self._drain_totals(90, 105)

    self.assertMs(totals["sync_drain_ms"], 100)
    self.assertMs(totals["sync_gain_ms"], 15)

  def test_sync_call_ending_before_the_probe_point_is_starved(self):
    totals = self._drain_totals(90, 104)

    self.assertMs(totals["sync_drain_ms"], 0)
    self.assertMs(totals["starved_ms"], 200)


if __name__ == "__main__":
  absltest.main()
