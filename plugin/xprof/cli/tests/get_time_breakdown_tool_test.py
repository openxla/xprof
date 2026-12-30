"""Unit tests for time_breakdown and get_time_breakdown_tool."""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import os
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal import time_breakdown
from xprof.cli.internal import trace_selection
from xprof.cli.tools import get_time_breakdown_tool

try:
  from tensorflow.compiler.xla.service import hlo_pb2  # pylint: disable=g-direct-tensorflow-import,g-import-not-at-top
except ImportError:
  hlo_pb2 = None
try:
  from tensorflow.tsl.profiler.protobuf import xplane_pb2  # pylint: disable=g-direct-tensorflow-import,g-import-not-at-top
except ImportError:
  xplane_pb2 = None

# Tests that build XSpace or HLO protos run only where those protos exist.
_needs_protos = unittest.skipIf(
    xplane_pb2 is None or hlo_pb2 is None,
    "XSpace or HLO proto modules are not available.",
)

_US = 1_000_000  # Picoseconds per microsecond.
_MS_PER_US = 1e-3
_TPU = "/device:TPU:0"
_GPU = "/device:GPU:0"
_MAIN = "jit_main(1)"


def _event(
    name: str, start_us: float, dur_us: float, **stats
) -> time_breakdown.Event:
  return time_breakdown.Event(
      name=name,
      display_name="",
      start_ps=int(start_us * _US),
      duration_ps=int(dur_us * _US),
      stats=stats,
  )


def _op(
    inst: str, opcode: str, start_us: float, dur_us: float, **stats
) -> time_breakdown.Event:
  """An XLA op whose name is HLO text, e.g. `%fusion.1 = f32[8] fusion(...)`."""
  return _event(
      f"%{inst} = f32[8]{{0}} {opcode}(f32[8]{{0}} %p0)",
      start_us,
      dur_us,
      **stats,
  )


def _tpu_plane(
    ops: Sequence[time_breakdown.Event],
    module_starts_us: tuple[float, ...] = (0, 100),
    steps: Sequence[time_breakdown.Event] | None = None,
    first_start_us: float = 0,
    capture_end_us: float = 1000,
) -> time_breakdown.DevicePlane:
  """A TPU core whose windows are main-program periods (or the given steps)."""
  return time_breakdown.DevicePlane(
      name=_TPU,
      is_gpu=False,
      ops=list(ops),
      ops_nest=True,
      transfers=[],
      modules=[_event(_MAIN, s, 50) for s in module_starts_us],
      steps=list(steps or []),
      first_start_ps=int(first_start_us * _US),
      last_end_ps=int(capture_end_us * _US),
      capture_end_ps=int(capture_end_us * _US),
  )


def _core(result: Mapping[str, Any], key: str = _TPU) -> Mapping[str, float]:
  return result["per_core"][key]["per_window_ms"]


class TimeBreakdownTest(parameterized.TestCase):

  def assertParts(self, parts, **expected_us):
    for key, value_us in expected_us.items():
      self.assertAlmostEqual(parts[key], value_us * _MS_PER_US, msg=key)

  def test_parts_add_up_to_the_window(self):
    plane = _tpu_plane([
        _op("fusion.1", "fusion", 0, 40),
        _op("fusion.2", "fusion", 45, 35),
    ])
    result = time_breakdown.breakdown([("", [plane])])
    self.assertParts(
        _core(result),
        compute_ms=75,
        exposed_collective_interval_ms=0,
        exposed_transfer_ms=0,
        idle_micro_ms=5,
        idle_macro_ms=20,
        window_ms=100,
    )
    self.assertEqual(
        result["per_core"][_TPU]["window_kind"],
        time_breakdown.WINDOW_MAIN_PROGRAM_PERIODS,
    )
    self.assertEqual(result["per_core"][_TPU]["n_windows"], 1)
    self.assertTrue(time_breakdown.invariant_holds(result))
    self.assertAlmostEqual(result["summary"]["idle_micro_share"], 0.2)

  def test_async_collective_span_counts_as_collective(self):
    plane = _tpu_plane([
        _op("fusion.1", "fusion", 0, 10),
        _op("all-gather-start.1", "all-gather-start", 10, 2),
        _op("fusion.2", "fusion", 12, 18),
        _op("all-gather-done.1", "all-gather-done", 50, 2),
    ])
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    # Span [10, 52) minus compute [0, 10) and [12, 30) leaves [10, 12) and
    # [30, 52).
    self.assertParts(
        parts,
        compute_ms=28,
        exposed_collective_interval_ms=24,
        idle_macro_ms=48,
    )

  def test_collective_hidden_by_compute_is_not_exposed(self):
    plane = _tpu_plane([
        _op("all-reduce-start.1", "all-reduce-start", 0, 1),
        _op("fusion.1", "fusion", 1, 39),
        _op("all-reduce-done.1", "all-reduce-done", 40, 1),
        _op("all-reduce.2", "all-reduce", 60, 10),
    ])
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    # Only the start and done ops of the async chain stick out of compute;
    # the synchronous all-reduce is fully exposed.
    self.assertParts(parts, compute_ms=39, exposed_collective_interval_ms=12)

  def test_generic_async_collective_by_offload_stat(self):
    plane = _tpu_plane([
        _op(
            "async-start.1",
            "async-start",
            0,
            5,
            offload_type=time_breakdown.OFFLOAD_COLLECTIVE,
        ),
        _op("async-start.2", "async-start", 10, 5),
    ])
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    self.assertParts(parts, compute_ms=5, exposed_collective_interval_ms=5)

  def test_transfers(self):
    host_copy = _event(
        "%copy-start.1 = (f32[8]{0:S(5)}, f32[8]{0}) copy-start(f32[8]{0} %p)",
        70,
        5,
    )
    plane = _tpu_plane([
        _op("fusion.1", "fusion", 0, 50),
        _op("infeed.1", "infeed", 40, 20),
        host_copy,
        _op("copy-start.2", "copy-start", 80, 5),
    ])
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    # The infeed is exposed on [50, 60); the device copy is compute.
    self.assertParts(parts, compute_ms=55, exposed_transfer_ms=15)

  @parameterized.named_parameters(
      ("below_threshold_is_micro", 9.999, 9.999, 0),
      ("at_threshold_is_macro", 10, 0, 10),
  )
  def test_idle_split_at_10us(self, gap_us, micro_us, macro_us):
    plane = _tpu_plane(
        [
            _op("fusion.1", "fusion", 0, 50),
            _op("fusion.2", "fusion", 50 + gap_us, 50 - gap_us),
        ],
    )
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    self.assertParts(parts, idle_micro_ms=micro_us, idle_macro_ms=macro_us)

  def test_container_ops_are_excluded(self):
    plane = _tpu_plane([
        _op("while.1", "while", 0, 50),
        _op("fusion.1", "fusion", 10, 10),
        _op("call.1", "call", 60, 10),
    ])
    parts = _core(time_breakdown.breakdown([("", [plane])]))
    self.assertParts(parts, compute_ms=10, idle_macro_ms=90)

  def test_training_steps_drop_clipped_steps(self):
    steps = [
        _event("1", 0, 100),
        _event("2", 100, 100),
        _event("3", 200, 100),
    ]
    plane = _tpu_plane(
        [_op("fusion.1", "fusion", 120, 30)],
        module_starts_us=(10, 110, 210),
        steps=steps,
        first_start_us=0,
        capture_end_us=300,
    )
    core = time_breakdown.breakdown([("", [plane])])["per_core"][_TPU]
    self.assertEqual(core["window_kind"], time_breakdown.WINDOW_TRAINING_STEPS)
    self.assertEqual(core["n_windows"], 1)
    self.assertParts(core["per_window_ms"], compute_ms=30, window_ms=100)

  def test_no_windows(self):
    plane = _tpu_plane([_op("fusion.1", "fusion", 0, 10)], module_starts_us=())
    result = time_breakdown.breakdown([("", [plane])])
    self.assertIsNone(result["summary"])
    self.assertIn("no_windows", result["meta"]["null_reasons"]["summary"])

  def test_summary_over_cores_and_hosts(self):
    a = _tpu_plane([_op("fusion.1", "fusion", 0, 20)])
    b = _tpu_plane([_op("fusion.1", "fusion", 0, 60)])
    result = time_breakdown.breakdown([("h0", [a]), ("h1", [b])])
    compute = result["summary"]["compute_ms"]
    self.assertAlmostEqual(compute["mean"], 0.04)
    self.assertAlmostEqual(compute["max"], 0.06)
    self.assertEqual(compute["max_core"], f"h1/{_TPU}")
    self.assertEqual(
        result["summary"]["window_kinds"],
        [time_breakdown.WINDOW_MAIN_PROGRAM_PERIODS],
    )


def _gpu_raw_planes() -> list[time_breakdown.RawPlane]:
  """A GPU capture: one step with compute, an NCCL kernel and a host copy."""
  host = time_breakdown.RawPlane(
      name=time_breakdown.HOST_CPU_PLANE,
      lines=[
          time_breakdown.RawLine(
              "python",
              [
                  _event("setup", 0, 5),
                  _event("Step 1", 10, 100),
                  _event("teardown", 400, 10),
              ],
          )
      ],
      min_start_ps=0,
      max_end_ps=410 * _US,
  )
  kernels = dict(hlo_module="jit_m", program_id=7)
  device = time_breakdown.RawPlane(
      name=_GPU,
      lines=[
          time_breakdown.RawLine(
              "Stream #1(Compute)",
              [
                  _event("fusion_1", 10, 20, hlo_op="fusion.1", **kernels),
                  _event("loop_body", 80, 10, hlo_op="while.1", **kernels),
              ],
          ),
          time_breakdown.RawLine(
              "Stream #2(Nccl)",
              [
                  _event(
                      "ncclDevKernel_AllReduce_Sum_f32",
                      20,
                      30,
                      hlo_op="all-reduce-start.1",
                      **kernels,
                  )
              ],
          ),
          time_breakdown.RawLine(
              "Stream #3(MemcpyH2D)", [_event("MemcpyH2D", 60, 10)]
          ),
      ],
      min_start_ps=10 * _US,
      max_end_ps=90 * _US,
  )
  return [host, device]


def _hlo_proto() -> Any:
  if hlo_pb2 is None:
    raise RuntimeError("The HLO proto module is not available.")
  return hlo_pb2.HloProto(
      hlo_module=hlo_pb2.HloModuleProto(
          name="jit_m",
          computations=[
              hlo_pb2.HloComputationProto(
                  id=1,
                  instructions=[
                      hlo_pb2.HloInstructionProto(
                          name="fusion.1", opcode="fusion"
                      ),
                      hlo_pb2.HloInstructionProto(
                          name="while.1", opcode="while"
                      ),
                      hlo_pb2.HloInstructionProto(
                          name="all-reduce-start.1", opcode="all-reduce-start"
                      ),
                  ],
              )
          ],
      )
  )


class GpuTimeBreakdownTest(parameterized.TestCase):

  def test_gpu_nccl_kernel_and_host_copy(self):
    planes = time_breakdown.device_planes(_gpu_raw_planes())
    self.assertLen(planes, 1)
    result = time_breakdown.breakdown([("", planes)])
    core = result["per_core"][_GPU]
    self.assertEqual(core["window_kind"], time_breakdown.WINDOW_TRAINING_STEPS)
    # Without HLO protos the while kernel counts as compute.
    parts = core["per_window_ms"]
    self.assertAlmostEqual(parts["compute_ms"], 0.030)
    self.assertAlmostEqual(parts["exposed_collective_interval_ms"], 0.020)
    self.assertAlmostEqual(parts["exposed_transfer_ms"], 0.010)
    self.assertAlmostEqual(parts["idle_macro_ms"], 0.040)
    self.assertTrue(time_breakdown.invariant_holds(result))

  @_needs_protos
  def test_gpu_kernels_take_hlo_opcodes(self):
    table = time_breakdown.instruction_table([_hlo_proto()], [7])
    planes = time_breakdown.device_planes(_gpu_raw_planes(), table)
    names = sorted(e.name for e in planes[0].ops)
    self.assertEqual(
        names,
        [
            "%all-reduce-start.1 = all-reduce-start()",
            "%fusion.1 = fusion()",
            "%while.1 = while()",
        ],
    )
    parts = time_breakdown.breakdown([("", planes)])["per_core"][_GPU][
        "per_window_ms"
    ]
    # The while kernel is a container now.
    self.assertAlmostEqual(parts["compute_ms"], 0.020)
    self.assertAlmostEqual(parts["exposed_collective_interval_ms"], 0.020)


def _add_line(
    plane: Any,
    name: str,
    events: Sequence[tuple[int, float, float]],
) -> None:
  line = plane.lines.add(name=name, timestamp_ns=1000)
  for metadata_id, start_us, dur_us in events:
    line.events.add(
        metadata_id=metadata_id,
        offset_ps=int(start_us * _US),
        duration_ps=int(dur_us * _US),
    )


def _new_xspace() -> Any:
  """An empty XSpace proto."""
  if xplane_pb2 is None:
    raise RuntimeError("The XSpace proto module is not available.")
  return xplane_pb2.XSpace()


def _tpu_xspace() -> Any:
  xspace = _new_xspace()
  plane = xspace.planes.add(name=_TPU)
  names = {
      1: _MAIN,
      2: "%fusion.1 = f32[8]{0} fusion(f32[8]{0} %p0)",
      3: "%all-reduce.1 = f32[8]{0} all-reduce(f32[8]{0} %p0)",
  }
  for mid, name in names.items():
    plane.event_metadata[mid].id = mid
    plane.event_metadata[mid].name = name
  _add_line(plane, "XLA Modules", [(1, 0, 90), (1, 100, 90)])
  _add_line(plane, "XLA Ops", [(2, 0, 40), (3, 40, 20)])
  return xspace


@_needs_protos
class XSpaceReaderTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("zero", 0),
      ("one", 1),
      ("many", 7),
  )
  def test_aggregated_event_has_zero_duration(self, num_occurrences):
    xspace = _new_xspace()
    plane = xspace.planes.add(name=_TPU)
    plane.event_metadata[1].name = "%fusion.1 = f32[8]{0} fusion(f32[8]{0} %p)"
    line = plane.lines.add(name=time_breakdown.XLA_OPS_LINE, timestamp_ns=1)
    line.events.add(metadata_id=1, offset_ps=2 * _US, duration_ps=3 * _US)
    aggregated = line.events.add(metadata_id=1, duration_ps=5 * _US)
    aggregated.num_occurrences = num_occurrences
    self.assertEqual(aggregated.WhichOneof("data"), "num_occurrences")

    (tpu,) = time_breakdown.raw_planes_from_xspace(xspace)

    timed, counted = tpu.lines[0].events
    self.assertEqual(timed.duration_ps, 3 * _US)
    self.assertEqual(counted.duration_ps, 0)
    # Only the timed event sets the plane bounds: base 1 ns plus [2, 5) us.
    self.assertEqual(
        (tpu.min_start_ps, tpu.max_end_ps), (1000 + 2 * _US, 1000 + 5 * _US)
    )


@_needs_protos
class GetTimeBreakdownToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )

  def test_tpu_trace_file(self):
    path = self.create_tempfile(
        "host.xplane.pb", content=_tpu_xspace().SerializeToString(), mode="wb"
    ).full_path
    result = json.loads(get_time_breakdown_tool.get_time_breakdown(path))
    self.assertEqual(result["status"], "OK")
    summary = result["summary"]
    self.assertAlmostEqual(summary["compute_ms"]["mean"], 0.040)
    self.assertAlmostEqual(
        summary["exposed_collective_interval_ms"]["mean"], 0.020
    )
    self.assertAlmostEqual(summary["idle_macro_ms"]["mean"], 0.040)
    self.assertAlmostEqual(summary["window_ms"]["mean"], 0.100)
    self.assertLessEqual(
        summary["max_invariant_rel_error"], time_breakdown.INVARIANT_REL_TOL
    )

  def test_no_device_planes(self):
    xspace = _new_xspace()
    xspace.planes.add(name=time_breakdown.HOST_CPU_PLANE)
    path = self.create_tempfile(
        "host.xplane.pb", content=xspace.SerializeToString(), mode="wb"
    ).full_path
    result = json.loads(get_time_breakdown_tool.get_time_breakdown(path))
    self.assertEqual(result["status"], "NO_DEVICE_PLANES")

  def test_gpu_trace_without_hlo_protos_has_note(self):
    xspace = _new_xspace()
    plane = xspace.planes.add(name=_GPU)
    plane.event_metadata[1].name = "ncclDevKernel_AllGather"
    _add_line(plane, "Stream #1(Nccl)", [(1, 0, 10), (1, 50, 10)])
    path = self.create_tempfile(
        "host.xplane.pb", content=xspace.SerializeToString(), mode="wb"
    ).full_path
    with mock.patch.object(
        get_time_breakdown_tool,
        "_hlo_protos",
        autospec=True,
        return_value=([], []),
    ):
      result = json.loads(get_time_breakdown_tool.get_time_breakdown(path))
    # Kernels without an HLO module form no program, so no window exists.
    self.assertEqual(result["status"], "NO_WINDOWS")
    self.assertLen(result["notes"], 1)


class _FakeRpcError(Exception):
  """Stands in for the RPC exception class (matched by class name)."""


_FakeRpcError.__name__ = "RPCException"


def _module_proto(name: str, opcode_of_op1: str) -> Any:
  if hlo_pb2 is None:
    raise RuntimeError("The HLO proto module is not available.")
  return hlo_pb2.HloProto(
      hlo_module=hlo_pb2.HloModuleProto(
          name=name,
          computations=[
              hlo_pb2.HloComputationProto(
                  id=1,
                  instructions=[
                      hlo_pb2.HloInstructionProto(
                          name="op.1", opcode=opcode_of_op1
                      ),
                      hlo_pb2.HloInstructionProto(
                          name="fus.1", opcode="fusion"
                      ),
                  ],
              )
          ],
      )
  )


def _gpu_xspace_with_embedded_hlo() -> Any:
  """A GPU capture whose two modules share the name `jit_m`.

  In program 2, `op.1` is a while loop (a container). In program 1 it is a
  fusion. The kernels run in program 2.

  Returns:
    The XSpace.
  """
  xspace = _new_xspace()
  meta = xspace.planes.add(name="/host:metadata")
  meta.stat_metadata[1].name = "Hlo Proto"
  for mid, pid, op1 in ((1, 2, "while"), (2, 1, "fusion")):
    meta.event_metadata[mid].name = f"jit_m({pid})"
    meta.event_metadata[mid].stats.add(
        metadata_id=1,
        bytes_value=_module_proto("jit_m", op1).SerializeToString(),
    )
  plane = xspace.planes.add(name=_GPU)
  for sid, name in ((1, "hlo_op"), (2, "hlo_module"), (3, "program_id")):
    plane.stat_metadata[sid].name = name
  plane.event_metadata[1].name = "jit_m(2)"
  for mid, kernel, hlo_op in ((2, "k_loop", "op.1"), (3, "k_fus", "fus.1")):
    em = plane.event_metadata[mid]
    em.name = kernel
    em.stats.add(metadata_id=1, str_value=hlo_op)
    em.stats.add(metadata_id=2, str_value="jit_m")
    em.stats.add(metadata_id=3, int64_value=2)
  _add_line(plane, "XLA Modules", [(1, 0, 90), (1, 100, 90)])
  _add_line(plane, "Stream #1(Compute)", [(2, 10, 20), (3, 40, 10)])
  return xspace


class LocalSessionAndHloTest(parameterized.TestCase):
  """Covers local sessions, HLO proto loading and host step reading."""

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )

  @_needs_protos
  def test_local_gpu_trace_reads_embedded_hlo_by_program_id(self):
    path = self.create_tempfile(
        "host.xplane.pb",
        content=_gpu_xspace_with_embedded_hlo().SerializeToString(),
        mode="wb",
    ).full_path
    result = json.loads(get_time_breakdown_tool.get_time_breakdown(path))
    self.assertEqual(result["status"], "OK")
    self.assertNotIn("notes", result)
    # Program 2 makes `op.1` a while loop, so only the fusion is compute.
    self.assertAlmostEqual(result["summary"]["compute_ms"]["mean"], 0.010)

  @_needs_protos
  def test_no_module_hlo_file_does_not_hide_embedded_hlo(self):
    trace_dir = self.create_tempdir()
    path = trace_dir.create_file(
        "host.xplane.pb",
        content=_gpu_xspace_with_embedded_hlo().SerializeToString(),
        mode="wb",
    ).full_path
    # The empty placeholder file of a trace with no module.
    trace_dir.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")
    # A corrupt standalone file must not hide the embedded protos.
    trace_dir.create_file(
        "jit_x(9).hlo_proto.pb", content=b"\xff\xff", mode="wb"
    )
    self.assertEqual(
        [key for key, _ in time_breakdown.standalone_hlo_blobs([path])],
        ["jit_x(9)"],
    )
    result = json.loads(get_time_breakdown_tool.get_time_breakdown(path))
    self.assertEqual(result["status"], "OK")
    self.assertNotIn("notes", result)
    self.assertAlmostEqual(result["summary"]["compute_ms"]["mean"], 0.010)

  @_needs_protos
  def test_remote_rpc_error_on_hlo_protos_gives_note(self):
    xspace = _new_xspace()
    plane = xspace.planes.add(name=_GPU)
    plane.event_metadata[1].name = "ncclDevKernel_AllGather"
    _add_line(plane, "Stream #1(Nccl)", [(1, 0, 10)])
    client = mock.create_autospec(
        get_time_breakdown_tool.xprof_client.CachedXprofClient, instance=True
    )
    client.is_local_session.return_value = False
    client.get_hosts.return_value = []
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xprof_client,
            "get_client",
            autospec=True,
            return_value=client,
        )
    )
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xplane_tools,
            "get_xspace_proto",
            autospec=True,
            return_value=xspace.SerializeToString(),
        )
    )
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.hlo_tools,
            "get_hlo_proto_files",
            autospec=True,
            side_effect=_FakeRpcError("no hlo"),
        )
    )
    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("remote_session")
    )
    self.assertEqual(result["status"], "NO_WINDOWS")
    self.assertLen(result["notes"], 1)

  @_needs_protos
  def test_instruction_table_keeps_program_ids_apart(self):
    table = time_breakdown.instruction_table(
        [_module_proto("jit_m", "while"), _module_proto("jit_m", "fusion")],
        [2, 1],
    )
    self.assertEqual(table.instructions["jit_m(2)"]["op.1"], ("op.1", "while"))
    self.assertEqual(table.instructions["jit_m(1)"]["op.1"], ("op.1", "fusion"))

  @_needs_protos
  def test_local_run_name_reads_every_host(self):
    tmp = self.create_tempdir()
    paths = [
        tmp.create_file(
            f"{name}.xplane.pb",
            content=_tpu_xspace().SerializeToString(),
            mode="wb",
        ).full_path
        for name in ("host_a", "host_b")
    ]
    client = mock.create_autospec(
        get_time_breakdown_tool.xprof_client.CachedXprofClient, instance=True
    )
    client.is_local_session.return_value = True
    client.select_paths.return_value = paths
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xprof_client,
            "get_client",
            autospec=True,
            return_value=client,
        )
    )
    result = json.loads(get_time_breakdown_tool.get_time_breakdown("my_run"))
    self.assertEqual(result["status"], "OK")
    self.assertLen(result["per_core"], 2)
    for core_key in result["per_core"]:
      self.assertEndsWith(core_key, f"/{_TPU}")

  def test_host_steps_drop_zero_duration_and_duplicates(self):
    host, device = _gpu_raw_planes()
    host = dataclasses.replace(
        host,
        lines=[
            time_breakdown.RawLine(
                "python",
                list(host.lines[0].events)
                + [_event("Step 1", 10, 100), _event("Step 2", 50, 0)],
            )
        ],
    )
    planes = time_breakdown.device_planes([host, device])
    core = time_breakdown.breakdown([("", planes)])["per_core"][_GPU]
    self.assertEqual(core["n_windows"], 1)

  def test_host_cpu_without_timed_events_uses_the_device_start(self):
    host, device = _gpu_raw_planes()
    empty_cpu = time_breakdown.RawPlane(
        time_breakdown.HOST_CPU_PLANE, [], None, None
    )
    steps_plane = dataclasses.replace(host, name="/host:python")
    # The device plane has an event before the first step starts.
    device = dataclasses.replace(device, min_start_ps=5 * _US)
    planes = time_breakdown.device_planes([empty_cpu, steps_plane, device])
    self.assertEqual(planes[0].first_start_ps, 5 * _US)
    core = time_breakdown.breakdown([("", planes)])["per_core"][_GPU]
    self.assertEqual(core["window_kind"], time_breakdown.WINDOW_TRAINING_STEPS)

  @_needs_protos
  def test_tilde_path_reads_the_local_file(self):
    home = self.create_tempdir()
    home.create_file(
        "host.xplane.pb", content=_tpu_xspace().SerializeToString(), mode="wb"
    )
    client = mock.create_autospec(
        get_time_breakdown_tool.xprof_client.CachedXprofClient, instance=True
    )
    client.is_local_session.return_value = False
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xprof_client,
            "get_client",
            autospec=True,
            return_value=client,
        )
    )
    self.enter_context(mock.patch.dict(os.environ, {"HOME": home.full_path}))
    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("~/host.xplane.pb")
    )
    self.assertEqual(result["status"], "OK")
    self.assertAlmostEqual(result["summary"]["compute_ms"]["mean"], 0.040)

  def test_coincident_module_starts_make_no_empty_window(self):
    plane = _tpu_plane(
        [_op("fusion.1", "fusion", 0, 40)], module_starts_us=(0, 0, 100)
    )
    core = time_breakdown.breakdown([("", [plane])])["per_core"][_TPU]
    self.assertEqual(core["n_windows"], 1)
    self.assertAlmostEqual(core["per_window_ms"]["window_ms"], 0.100)

  def test_module_names_are_compared_without_spaces(self):
    plane = dataclasses.replace(
        _tpu_plane([_op("fusion.1", "fusion", 0, 40)], module_starts_us=()),
        modules=[
            _event("jit_main (1)", 0, 50),
            _event("jit_main(1)", 100, 50),
            _event("jit_main (1)", 200, 50),
        ],
    )
    self.assertEqual(time_breakdown.main_program(plane.modules), "jit_main")
    self.assertLen(time_breakdown.windows(plane)[1], 2)

  def test_negative_duration_transfer_is_ignored(self):
    classes = time_breakdown.classify(
        [], transfers=[_event("MemcpyH2D", 60, -5)]
    )
    self.assertEmpty(classes.transfer)

  @parameterized.named_parameters(
      ("zero", 0, True),
      ("zero_text", "0", True),
      ("positive", 3, True),
      ("negative", -1, False),
      ("empty", "", False),
  )
  def test_host_step_num_must_be_non_negative(self, step_num, is_step):
    host, device = _gpu_raw_planes()
    host = dataclasses.replace(
        host,
        lines=[
            time_breakdown.RawLine(
                "python",
                [
                    _event("setup", 0, 5),
                    _event("train", 10, 100, step_num=step_num),
                    _event("teardown", 400, 10),
                ],
            )
        ],
    )
    planes = time_breakdown.device_planes([host, device])
    self.assertLen(planes[0].steps, 1 if is_step else 0)

  def test_gpu_kernels_not_attributed_when_op_lines_exist(self):
    _, device = _gpu_raw_planes()
    device = dataclasses.replace(
        device,
        lines=list(device.lines)
        + [
            time_breakdown.RawLine(
                "XLA Ops", [_op("fusion.1", "fusion", 0, 5)]
            ),
            time_breakdown.RawLine("XLA Modules", [_event(_MAIN, 0, 50)]),
        ],
    )
    with mock.patch.object(
        time_breakdown, "gpu_ops", autospec=True, return_value=[]
    ) as gpu_ops:
      planes = time_breakdown.device_planes([device])
    gpu_ops.assert_not_called()
    self.assertLen(planes[0].ops, 1)

  def test_clip_keeps_only_the_window(self):
    ivs = [(0, 10), (20, 30), (40, 50), (60, 70)]
    self.assertEqual(
        time_breakdown._clip(ivs, 25, 45),  # pylint: disable=protected-access
        [(25, 30), (40, 45)],
    )

  def test_zero_duration_module_runs_start_no_window(self):
    plane = dataclasses.replace(
        _tpu_plane([_op("fusion.1", "fusion", 0, 40)], module_starts_us=()),
        modules=[
            _event(_MAIN, 0, 50),
            _event(_MAIN, 50, 0),
            _event(_MAIN, 100, 50),
        ],
    )
    self.assertEqual(time_breakdown.windows(plane)[1], [(0, 100 * _US)])


@_needs_protos
class RemoteSessionTest(parameterized.TestCase):
  """Covers sessions that are fetched host by host from an XProf server."""

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )
    self.client = mock.create_autospec(
        get_time_breakdown_tool.xprof_client.CachedXprofClient, instance=True
    )
    self.client.is_local_session.return_value = False
    self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xprof_client,
            "get_client",
            autospec=True,
            return_value=self.client,
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="every_listed_host",
          listed_hosts=["host_b", "host_a"],
          fetched_hosts=["host_a", "host_b"],
          core_keys=[f"host_a/{_TPU}", f"host_b/{_TPU}"],
      ),
      dict(
          testcase_name="no_listed_host",
          listed_hosts=[],
          fetched_hosts=[""],
          core_keys=[_TPU],
      ),
  )
  def test_session_without_host_reads_each_host(
      self, listed_hosts, fetched_hosts, core_keys
  ):
    self.client.get_hosts.return_value = listed_hosts
    get_xspace_proto = self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xplane_tools,
            "get_xspace_proto",
            autospec=True,
            return_value=_tpu_xspace().SerializeToString(),
        )
    )

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown(
            "remote_session", bypass_cache=True
        )
    )

    self.client.get_hosts.assert_called_once_with("remote_session")
    self.assertSequenceEqual(
        get_xspace_proto.call_args_list,
        [
            mock.call(
                "remote_session",
                host=name,
                include_hlo="false",
                bypass_cache=True,
            )
            for name in fetched_hosts
        ],
    )
    self.assertEqual(result["status"], "OK")
    self.assertCountEqual(result["per_core"], core_keys)

  def test_host_listing_rpc_error_reads_the_default_host(self):
    self.client.get_hosts.side_effect = _FakeRpcError("no hosts")
    get_xspace_proto = self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xplane_tools,
            "get_xspace_proto",
            autospec=True,
            return_value=_tpu_xspace().SerializeToString(),
        )
    )

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("remote_session")
    )

    get_xspace_proto.assert_called_once_with(
        "remote_session", host="", include_hlo="false", bypass_cache=False
    )
    self.assertEqual(result["status"], "OK")
    self.assertCountEqual(result["per_core"], [_TPU])

  def test_named_host_reads_only_that_host(self):
    get_xspace_proto = self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xplane_tools,
            "get_xspace_proto",
            autospec=True,
            return_value=_tpu_xspace().SerializeToString(),
        )
    )

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown(
            "remote_session", host="host_b"
        )
    )

    self.client.get_hosts.assert_not_called()
    get_xspace_proto.assert_called_once_with(
        "remote_session", host="host_b", include_hlo="false", bypass_cache=False
    )
    self.assertEqual(result["status"], "OK")
    self.assertEqual(result["host"], "host_b")
    self.assertCountEqual(result["per_core"], [_TPU])

  def _patch_gpu_fetches(self, hlo_response: Any) -> Any:
    """Patches the server fetch for the GPU capture.

    A fetch without HLO protos returns the capture without its metadata
    plane. A fetch with HLO protos returns `hlo_response`, or raises it when
    it is an exception.

    Args:
      hlo_response: The XSpace or exception for a fetch with HLO protos.

    Returns:
      The patched `get_xspace_proto`.
    """
    without_hlo = _new_xspace()
    for plane in _gpu_xspace_with_embedded_hlo().planes:
      if plane.name != time_breakdown.HLO_METADATA_PLANE:
        without_hlo.planes.add().CopyFrom(plane)

    def fetch(session_id, host, include_hlo, bypass_cache):
      del session_id, host, bypass_cache
      if include_hlo != "true":
        return without_hlo.SerializeToString()
      if isinstance(hlo_response, Exception):
        raise hlo_response
      return hlo_response.SerializeToString()

    return self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.xplane_tools,
            "get_xspace_proto",
            autospec=True,
            side_effect=fetch,
        )
    )

  def _patch_server_hlo_files(self) -> Any:
    return self.enter_context(
        mock.patch.object(
            get_time_breakdown_tool.hlo_tools,
            "get_hlo_proto_files",
            autospec=True,
            return_value=[],
        )
    )

  def test_only_the_first_gpu_host_is_read_again_with_hlo_protos(self):
    self.client.get_hosts.return_value = ["host_a", "host_b"]
    get_xspace_proto = self._patch_gpu_fetches(_gpu_xspace_with_embedded_hlo())
    get_hlo_proto_files = self._patch_server_hlo_files()

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("remote_session")
    )

    self.assertSequenceEqual(
        get_xspace_proto.call_args_list,
        [
            mock.call(
                "remote_session",
                host="host_a",
                include_hlo="false",
                bypass_cache=False,
            ),
            mock.call(
                "remote_session",
                host="host_a",
                include_hlo="true",
                bypass_cache=False,
            ),
            mock.call(
                "remote_session",
                host="host_b",
                include_hlo="false",
                bypass_cache=False,
            ),
        ],
    )
    get_hlo_proto_files.assert_not_called()
    self.assertEqual(result["status"], "OK")
    self.assertNotIn("notes", result)
    self.assertAlmostEqual(
        result["summary"]["compute_ms"]["mean"],
        0.010,
        msg="Only the fusion is compute: program 2 makes `op.1` a while loop.",
    )

  def test_planes_come_from_the_fetch_without_hlo_protos(self):
    self.client.get_hosts.return_value = ["host_a"]
    # The server can drop events to fit a large XSpace with HLO protos.
    metadata_only = _new_xspace()
    for plane in _gpu_xspace_with_embedded_hlo().planes:
      if plane.name == time_breakdown.HLO_METADATA_PLANE:
        metadata_only.planes.add().CopyFrom(plane)
    self._patch_gpu_fetches(metadata_only)
    get_hlo_proto_files = self._patch_server_hlo_files()

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("remote_session")
    )

    get_hlo_proto_files.assert_not_called()
    self.assertEqual(result["status"], "OK")
    self.assertNotIn("notes", result)
    self.assertAlmostEqual(result["summary"]["compute_ms"]["mean"], 0.010)

  @parameterized.named_parameters(
      ("runtime_error", RuntimeError("response too large")),
      ("file_not_found", FileNotFoundError("no xspace")),
  )
  def test_hlo_fetch_error_keeps_planes_and_uses_server_hlo_files(self, error):
    self.client.get_hosts.return_value = ["host_a"]
    self._patch_gpu_fetches(error)
    get_hlo_proto_files = self._patch_server_hlo_files()

    result = json.loads(
        get_time_breakdown_tool.get_time_breakdown("remote_session")
    )

    get_hlo_proto_files.assert_called_once_with("remote_session")
    self.assertEqual(result["status"], "OK")
    self.assertLen(result["notes"], 1)
    self.assertAlmostEqual(
        result["summary"]["compute_ms"]["mean"],
        0.030,
        msg="Without HLO protos the loop kernel counts as compute too.",
    )


@dataclasses.dataclass
class _ReadCounter:
  """Counts reads of event end times in one test."""

  reads: int = 0


@dataclasses.dataclass(frozen=True)
class _CountingEvent(time_breakdown.Event):
  """An event that counts how often its end time is read.

  Attributes:
    counter: The counter of the test, shared by its events.
  """

  counter: _ReadCounter = dataclasses.field(
      default_factory=_ReadCounter, compare=False
  )

  @property
  def end_ps(self) -> int:
    """Absolute end time in picoseconds; counts each read."""
    self.counter.reads += 1
    return self.start_ps + self.duration_ps


@dataclasses.dataclass(frozen=True)
class _ProfileEvent:
  """A fake `ProfileData` event (the OSS trace reader)."""

  name: str
  start_ns: float
  duration_ns: float
  stats: tuple[tuple[str, Any], ...] = ()


@dataclasses.dataclass(frozen=True)
class _ProfileLine:
  """A fake `ProfileData` line."""

  name: str
  events: tuple[_ProfileEvent, ...]


@dataclasses.dataclass(frozen=True)
class _ProfilePlane:
  """A fake `ProfileData` plane."""

  name: str
  lines: tuple[_ProfileLine, ...]


class EmptyTimeAndIndexingTest(parameterized.TestCase):
  """Covers empty times, empty files, key lookup and the OSS reader."""

  def test_profile_data_reader_keeps_lines_and_skips_untimed_bounds(self):
    planes = [
        _ProfilePlane(
            "/device:TPU:0",
            (
                _ProfileLine(
                    "XLA Ops",
                    (
                        _ProfileEvent(
                            "fusion.1",
                            1.0,
                            2.5,
                            (("hlo_category", "convolution"), ("x", "y")),
                        ),
                        _ProfileEvent("zero", 30.0, 0.0),
                    ),
                ),
                _ProfileLine("Other", (_ProfileEvent("late", 20.0, 1.0),)),
            ),
        ),
        _ProfilePlane(
            "/host:CPU", (_ProfileLine("python", (_ProfileEvent("s", 5, 0),)),)
        ),
    ]
    tpu, host = time_breakdown.raw_planes_from_profile_data(planes)
    self.assertEqual([line.name for line in tpu.lines], ["XLA Ops"])
    op, zero = tpu.lines[0].events
    self.assertEqual(
        (op.name, op.start_ps, op.duration_ps, dict(op.stats)),
        ("fusion.1", 1000, 2500, {"hlo_category": "convolution"}),
    )
    self.assertEqual((zero.start_ps, zero.duration_ps), (30000, 0))
    self.assertEqual(
        [e.name for e in time_breakdown.timed(tpu.lines[0].events)],
        ["fusion.1"],
    )
    # The dropped line sets the bounds; the zero-duration event does not.
    self.assertEqual((tpu.min_start_ps, tpu.max_end_ps), (1000, 21000))
    self.assertEqual([line.name for line in host.lines], ["python"])
    self.assertIsNone(host.min_start_ps)
    self.assertIsNone(host.max_end_ps)

  def test_empty_or_no_module_hlo_files_are_skipped(self):
    tmp = self.create_tempdir()
    trace = tmp.create_file("host.xplane.pb", content=b"", mode="wb")
    tmp.create_file("NO_MODULE.hlo_proto.pb", content=b"", mode="wb")
    tmp.create_file("empty(3).hlo_proto.pb", content=b"", mode="wb")
    tmp.create_file("jit_m(2).hlo_proto.pb", content=b"x", mode="wb")
    self.assertEqual(
        time_breakdown.standalone_hlo_blobs([trace.full_path]),
        [("jit_m(2)", b"x")],
    )

  def test_zero_duration_step_marker_makes_no_window(self):
    steps = [
        _event("1", 0, 100),
        _event("2", 100, 100),
        _event("2b", 150, 0),
        _event("3", 200, 100),
    ]
    plane = _tpu_plane(
        [_op("fusion.1", "fusion", 120, 30)],
        module_starts_us=(10, 110, 210),
        steps=steps,
        capture_end_us=300,
    )
    self.assertEqual(
        [s.name for s in time_breakdown.training_steps(plane)],
        ["1", "2", "3"],
    )

  def test_zero_duration_module_run_is_not_the_main_program(self):
    self.assertIsNone(
        time_breakdown.main_program([_event("jit_marker(1)", 0, 0)])
    )

  def test_steps_without_timed_module_runs_are_kept(self):
    steps = [_event("1", 10, 100), _event("2", 110, 100)]
    plane = _tpu_plane(
        [_op("fusion.1", "fusion", 20, 30)],
        module_starts_us=(),
        steps=steps,
        capture_end_us=400,
    )
    self.assertEqual(
        [s.name for s in time_breakdown.training_steps(plane)], ["1", "2"]
    )

  def test_zero_duration_gpu_kernel_is_not_an_op(self):
    _, device = _gpu_raw_planes()
    device = dataclasses.replace(
        device,
        lines=[
            time_breakdown.RawLine(
                "Stream #1(Compute)",
                [
                    _event("k_marker", 5, 0, hlo_module="jit_other"),
                    _event("fusion_1", 10, 20, hlo_module="jit_m"),
                ],
            )
        ],
    )
    planes = time_breakdown.device_planes([device])
    self.assertEqual([e.kernel for e in planes[0].ops], ["fusion_1"])
    self.assertEqual([m.name for m in planes[0].modules], ["jit_m"])

  def test_empty_window_has_zero_parts(self):
    classes = time_breakdown.ClassIntervals([], [], [])
    parts = time_breakdown.window_breakdown(classes, 100, 50)
    self.assertEqual(set(parts.values()), {0.0})

  def test_program_key_is_resolved_by_membership(self):
    table = time_breakdown.InstructionTable(
        instructions={
            "jit_m(1)": {"op.1": ("op.1", "while")},
            "jit_m": {"op.1": ("op.1", "while")},
        },
        called={"jit_m(1)": {}, "jit_m": {"op.1": [("fus.1", "fusion", "")]}},
    )
    plane = time_breakdown.RawPlane(
        name=_GPU,
        lines=[
            time_breakdown.RawLine(
                "Stream #1(Compute)",
                [
                    _event(
                        "fus.1",
                        0,
                        10,
                        hlo_op="op.1",
                        hlo_module="jit_m",
                        program_id=1,
                    )
                ],
            )
        ],
        min_start_ps=0,
        max_end_ps=10 * _US,
    )
    ops = time_breakdown.gpu_ops(plane, table)
    self.assertEqual([e.name for e in ops], ["%op.1 = while()"])

  def test_fallback_memcpy_lines_give_transfers(self):
    # No "Stream #" line: the copy lines of the fallback view still give the
    # untagged host copies as transfers, and gpu_ops leaves them out.
    plane = time_breakdown.RawPlane(
        name=_GPU,
        lines=[
            time_breakdown.RawLine(
                "MemcpyH2D", [_event("MemcpyH2D", 0, 10), _event("x", 20, 0)]
            ),
            time_breakdown.RawLine(
                "Compute", [_event("fus.1", 30, 10, hlo_op="fus.1")]
            ),
        ],
        min_start_ps=0,
        max_end_ps=40 * _US,
    )
    transfers = time_breakdown.gpu_transfers(plane)
    self.assertEqual(
        [(e.start_ps, e.end_ps) for e in transfers], [(0, 10 * _US)]
    )
    ops = time_breakdown.gpu_ops(plane, time_breakdown.instruction_table([]))
    self.assertEqual([e.kernel for e in ops], ["fus.1"])

  def test_tool_keeps_hosts_apart_in_capture(self):
    self.assertEqual(
        trace_selection.traits_for("get_time_breakdown").combine, "none"
    )

  def test_container_scan_drops_ended_events(self):
    # Each event overlaps the next one only in part, so without pruning every
    # ended event stays under the open one and the scan is quadratic.
    n = 2000
    counter = _ReadCounter()
    evts = [
        _CountingEvent(
            f"%e.{i} = f32[] fusion()", "", i * 10, 15, counter=counter
        )
        for i in range(n)
    ]
    self.assertEmpty(time_breakdown.container_indices(evts))
    self.assertLess(counter.reads, 20 * n)

  def test_container_scan_is_linear_for_deep_nesting(self):
    # n nested events and n events with the same span: each enclosing event
    # leaves the scan once it is marked, so the scan stays linear.
    n = 2000
    counter = _ReadCounter()
    nested = [
        _CountingEvent(
            f"%n.{i} = f32[] fusion()", "", i, 2 * (n - i), counter=counter
        )
        for i in range(n)
    ]
    same = [
        _CountingEvent(
            f"%s.{i} = f32[] fusion()", "", 10 * n, 5, counter=counter
        )
        for i in range(n)
    ]
    containers = time_breakdown.container_indices(nested + same)
    self.assertLess(counter.reads, 20 * n)
    # Every nested event but the innermost one encloses the next, and every
    # same-span event but the last one in scan order encloses the next.
    self.assertLen(containers, 2 * n - 2)
    self.assertNotIn(n - 1, containers)

  def test_container_scan_marks_partial_and_full_overlaps(self):
    evts = [
        _event("%a = f32[] fusion()", 0, 10),
        _event("%b = f32[] fusion()", 2, 3),
        _event("%c = f32[] fusion()", 8, 10),
        _event("%d = f32[] fusion()", 9, 2),
        _event("%e = f32[] fusion()", 30, 5),
    ]
    # a encloses b; c (8-18) starts inside a but ends later; c encloses d.
    self.assertEqual(time_breakdown.container_indices(evts), {0, 2})


if __name__ == "__main__":
  absltest.main()
