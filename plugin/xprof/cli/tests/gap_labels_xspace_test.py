"""Unit tests for gap_labels_xspace."""

from absl.testing import absltest

from xprof.cli.internal import gap_labels_xspace
try:
  from xprof.cli.tests import gap_labels_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import gap_labels_test_utils as test_utils


class GapLabelsXspaceTest(absltest.TestCase):

  def test_drop_suspect_events_drops_events_longer_than_the_capture(self):
    xspace, host, _ = test_utils.space()
    environment = xspace.planes.add(name="Task Environment")
    test_utils.add_plane_stat(
        environment, "profile_start_time", uint64_value=1000
    )
    test_utils.add_plane_stat(
        environment, "profile_stop_time", uint64_value=2000
    )
    main = host.line("main")
    host.event(main, "kept", 0, 100)
    # 2 s is longer than max(2 W, W + 1 s) for the 1 us capture window W.
    host.event(main, "too_long", 0, 2_000_000)
    # An offset of more than 2^50 ns from the line start.
    host.event(main, "far_offset", 1.2e12, 1.2e12 + 1)

    dropped = gap_labels_xspace.drop_suspect_events(xspace)

    self.assertEqual(dropped, 2)
    self.assertLen(main.events, 1)

  def test_drop_suspect_events_keeps_events_without_a_capture_window(self):
    xspace, host, _ = test_utils.space()
    main = host.line("main")
    host.event(main, "kept", 0, 100)
    host.event(main, "too_long", 0, 2_000_000)

    self.assertEqual(gap_labels_xspace.drop_suspect_events(xspace), 0)
    self.assertLen(main.events, 2)

  def test_capture_window_uses_the_first_stat_like_the_reference(self):
    # Like the reference time basis: the first profile_start_time stat wins
    # and a 0 value counts as absent, so this file has no capture window.
    xspace, host, _ = test_utils.space()
    environment = xspace.planes.add(name="Task Environment")
    test_utils.add_plane_stat(environment, "profile_start_time", uint64_value=0)
    test_utils.add_plane_stat(
        environment, "profile_start_time", uint64_value=1000
    )
    test_utils.add_plane_stat(
        environment, "profile_stop_time", uint64_value=2000
    )
    main = host.line("main")
    host.event(main, "kept", 0, 100)
    host.event(main, "too_long", 0, 2_000_000)

    self.assertEqual(gap_labels_xspace.drop_suspect_events(xspace), 0)
    self.assertLen(main.events, 2)

  def test_gpu_plane_with_an_xla_modules_line_reads_only_that_line(self):
    # Like the reference: a line named exactly "XLA Modules" is read as it
    # is, on any plane. Runs are built only when that line is absent.
    xspace = test_utils.new_space()
    gpu = test_utils.PlaneBuilder(xspace.planes.add(name="/device:GPU:0"))
    gpu.event(gpu.line("XLA Modules"), "a(1)", 0, 10)
    gpu.event(gpu.line("XLA Modules #2"), "b(2)", 20, 30)

    runs = gap_labels_xspace.module_runs(xspace.planes[0])

    self.assertEqual(
        [(r.name, r.start_ps, r.end_ps) for r in runs],
        [("a(1)", 0, 10 * test_utils.PS_PER_US)],
    )

  def test_step_overlaps_a_long_earlier_run(self):
    # The run [0, 1000) starts before the short run [100, 110) and covers the
    # step [500, 600); the step [2000, 2100) overlaps no run.
    xspace, _, device = test_utils.space()
    modules = device.line("XLA Modules")
    device.event(modules, "jit_step(1)", 0, 1000)
    device.event(modules, "jit_step(1)", 100, 110)
    steps = device.line("Steps")
    device.event(steps, "1", 500, 600)
    device.event(steps, "2", 2000, 2100)
    plane = xspace.planes[1]

    got = gap_labels_xspace._training_steps(  # pylint: disable=protected-access
        plane,
        gap_labels_xspace.module_runs(plane),
        gap_labels_xspace.FileContext(xspace),
    )

    self.assertEqual([s.name for s in got], ["1"])

  def test_tensor_core_global_id_reads_field_6(self):
    xspace, _, _ = test_utils.space()
    plane = xspace.planes[1]
    test_utils.add_plane_stat(
        plane, "core_details", bytes_value=bytes([6 << 3, 9])
    )

    self.assertEqual(gap_labels_xspace.tensor_core_global_id(plane), 9)

  def test_sparse_core_has_no_tensor_core_global_id(self):
    xspace, _, _ = test_utils.space()
    plane = xspace.planes[1]
    # Field 7 marks a SparseCore.
    test_utils.add_plane_stat(
        plane, "core_details", bytes_value=bytes([6 << 3, 9, 7 << 3, 1])
    )

    self.assertIsNone(gap_labels_xspace.tensor_core_global_id(plane))

  def test_steps_without_module_runs_give_no_windows(self):
    # Like the reference rule: a step counts only when it overlaps a run of
    # the main program, so without "XLA Modules" runs there is no window.
    xspace, _, device = test_utils.space()
    steps = device.line("Steps")
    ops = device.line("XLA Ops")
    for start in (0, 200, 400):
      device.event(steps, f"{start}", start, start + 200)
      device.event(ops, "%f = f32[8] fusion(%p)", start, start + 100)

    windows = gap_labels_xspace.iteration_windows(
        xspace.planes[1], gap_labels_xspace.FileContext(xspace)
    )

    self.assertEqual(windows, [])

  def test_host_cpu_min_start_is_the_first_timed_host_event(self):
    xspace, host, _ = test_utils.space()
    main = host.line("main")
    host.event(main, "empty", 10, 10)
    host.event(main, "timed", 20, 30)
    without_host = test_utils.new_space()
    without_host.planes.add(name="/device:TPU:0")

    self.assertEqual(
        gap_labels_xspace.FileContext(xspace).host_cpu_min_start(),
        20 * test_utils.PS_PER_US,
    )
    self.assertIsNone(
        gap_labels_xspace.FileContext(without_host).host_cpu_min_start()
    )

  def test_host_steps_keep_every_marker_like_the_reference(self):
    # The reference GPU "Steps" view keeps each host step marker as it is:
    # copies on two lines and zero-length markers stay.
    xspace, host, _ = test_utils.space()
    python = host.line("python")
    steps = host.line("Steps")
    host.event(python, "Step 1", 0, 100)
    host.event(steps, "Step 1", 0, 100)
    host.event(steps, "Step 2", 100, 100)
    host.event(steps, "other", 100, 200)

    markers = gap_labels_xspace.FileContext(xspace).host_steps()

    self.assertEqual(
        [(m.name, m.start_ps, m.end_ps) for m in markers],
        [
            ("Step 1", 0, 100 * test_utils.PS_PER_US),
            ("Step 1", 0, 100 * test_utils.PS_PER_US),
            ("Step 2", 100 * test_utils.PS_PER_US, 100 * test_utils.PS_PER_US),
        ],
    )


if __name__ == "__main__":
  absltest.main()
