"""Unit tests for the collective skew analysis and get_collective_stats_tool."""

import dataclasses
import json
import os
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import collective_skew
from xprof.cli.internal import collective_skew_hlo
from xprof.cli.internal import collective_skew_xspace
from xprof.cli.internal import decorators
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import hlo_tools
from xprof.cli.tools import get_collective_stats_tool

_US = 1_000_000  # ps per microsecond.

_ALL_REDUCE = "%all-reduce.1 = f32[8]{0} all-reduce(f32[8]{0} %p)"
_ALL_GATHER_START = (
    "%all-gather-start.2 = (f32[4]{0}, f32[8]{0}) all-gather-start(f32[4]{0}"
    " %p)"
)
_ALL_GATHER_DONE = (
    "%all-gather-done.2 = f32[8]{0} all-gather-done((f32[4]{0}, f32[8]{0})"
    " %all-gather-start.2)"
)
_PERMUTE = "%collective-permute.3 = f32[8]{0} collective-permute(f32[8]{0} %p)"
_UNMATCHED = "%all-reduce.9 = f32[8]{0} all-reduce(f32[8]{0} %p)"


def _op(
    name: str, start_us: float, duration_us: float
) -> collective_skew.OpEvent:
  return collective_skew.OpEvent(
      name, int(start_us * _US), int(duration_us * _US)
  )


def _runs(*bounds_us: tuple[float, float]) -> list[collective_skew.OpEvent]:
  return [_op("jit_step(1)", s, e - s) for s, e in bounds_us]


def _two_rank_trace() -> collective_skew.TraceFile:
  """Two TPU ranks, two main-program runs of 100 us each."""
  modules = _runs((0, 100), (100, 200))
  rank0 = [
      _op(_ALL_REDUCE, 10, 5),
      _op(_ALL_GATHER_START, 20, 1),
      _op(_ALL_GATHER_DONE, 30, 2),
      _op(_ALL_REDUCE, 110, 4),
      _op(_PERMUTE, 150, 2),
      _op(_UNMATCHED, 160, 1),
      _op(_ALL_REDUCE, 500, 1),  # Outside every window.
  ]
  rank1 = [
      _op(_ALL_REDUCE, 12, 3),
      _op(_ALL_GATHER_START, 25, 1),
      _op(_ALL_GATHER_DONE, 30, 1),
      _op(_ALL_REDUCE, 111, 3),
      _op(_PERMUTE, 151, 2),
  ]
  return collective_skew.TraceFile(
      host="",
      profile_start_time_ns=None,
      planes=[
          collective_skew.DevicePlane("", "/device:TPU:0", rank0, modules, []),
          collective_skew.DevicePlane("", "/device:TPU:1", rank1, modules, []),
      ],
  )


def _row(result: dict[str, Any], name: str) -> dict[str, Any]:
  return next(r for r in result["collectives"] if r["instruction_name"] == name)


_OPTIONAL_GROUP_FIELDS = (
    "collective_device_list",
    "iota_collective_device_list",
    "mesh_axes_replica_group_list",
)


def _fake_inst(
    inst_id: int,
    name: str,
    opcode: str,
    unset_fields: tuple[str, ...] = (),
    **fields: Any,
) -> types.SimpleNamespace:
  """Returns the HloInstructionProto fields that the HLO table reads.

  Args:
    inst_id: Instruction id.
    name: Instruction name.
    opcode: Instruction opcode.
    unset_fields: Fields that HasField reports as unset, as a proto does for a
      field that holds its default value.
    **fields: Values of the other fields (shape, operand_ids, group fields).
  """
  values = {
      "shape": None,
      "operand_ids": (),
      "called_computation_ids": (),
      "source_target_pairs": (),
      "replica_groups": (),
      "parameter_number": 0,
      "collective_device_list": None,
      "iota_collective_device_list": None,
      "mesh_axes_replica_group_list": None,
  }
  values.update(fields)
  return types.SimpleNamespace(
      id=inst_id,
      name=name,
      opcode=opcode,
      HasField=lambda field: (
          field in (*_OPTIONAL_GROUP_FIELDS, "shape")
          and field not in unset_fields
          and values[field] is not None
      ),
      **values,
  )


def _fake_axis(
    mesh_axis_index: int = 0, sub_axis_info: Any = None
) -> types.SimpleNamespace:
  """Returns one axis of a mesh_axes_replica_group_list."""
  return types.SimpleNamespace(
      mesh_axis_index=mesh_axis_index,
      sub_axis_info=sub_axis_info,
      HasField=lambda field: (
          field == "sub_axis_info" and sub_axis_info is not None
      ),
  )


def _async_chain(
    kind: str,
    operand_dims: tuple[int, ...],
    param_dims: tuple[int, ...],
    done_dims: tuple[int, ...],
) -> tuple[types.SimpleNamespace, dict[int, Any], dict[int, Any]]:
  """Returns (async-done, id map, computation map) of a wrapped collective.

  All shapes are bf16 (2 bytes per element).

  Args:
    kind: Opcode of the wrapped collective.
    operand_dims: Dimensions of the async-start operand.
    param_dims: Dimensions of the parameter of the wrapped computation.
    done_dims: Dimensions of the async-done result.
  """
  operand = _fake_inst(1, "p", "parameter", shape=_shape(16, *operand_dims))
  start = _fake_inst(
      2,
      "start",
      "async-start",
      operand_ids=(1,),
      called_computation_ids=(10,),
  )
  done = _fake_inst(
      3, "done", "async-done", shape=_shape(16, *done_dims), operand_ids=(2,)
  )
  param = _fake_inst(11, "x", "parameter", shape=_shape(16, *param_dims))
  wrapped = _fake_inst(
      12, "c", kind, shape=_shape(16, *done_dims), operand_ids=(11,)
  )
  comp = types.SimpleNamespace(id=10, root_id=12, instructions=(param, wrapped))
  id_map = {i.id: i for i in (operand, start, done, param, wrapped)}
  return done, id_map, {10: comp}


# A wall-clock epoch time in ns, above the profile-relative limit.
_WALL_BASE_NS = 1 << 51


# Earliest profile start time of the clock skew test sessions.
_SKEW_ORIGIN_NS = 1_000_000_000


def _skew_trace(
    host: str,
    start_ns: int,
    run_starts_us: tuple[int, ...],
    dur_us: float = 500,
    opcode: str = "all-reduce",
) -> collective_skew.TraceFile:
  """One host with 100 ms runs, each with 10 collectives 1 ms apart.

  Args:
    host: The host label.
    start_ns: The profile start of the file; its offset from `_SKEW_ORIGIN_NS`
      shifts every event.
    run_starts_us: The start of each run.
    dur_us: The duration of each collective.
    opcode: The opcode of the collectives. Only the opcodes that the analysis
      reads are in `ops`; all of them are in `clock_skew_ops`.

  Returns:
    The trace file of `host`.
  """
  skew_ops = []
  for run_start in run_starts_us:
    for i in range(10):
      skew_ops.append(
          _op(
              f"%{opcode}.{i} = f32[8] {opcode}(f32[8] %p)",
              run_start + 10_000 + i * 1000,
              dur_us,
          )
      )
  ops = [e for e in skew_ops if collective_skew.is_collective_related(e)]
  runs = _runs(*((s, s + 100_000) for s in run_starts_us))
  plane = collective_skew.DevicePlane(
      host,
      "/device:TPU:0",
      ops,
      runs,
      [],
      wall_shift_ps=(start_ns - _SKEW_ORIGIN_NS) * 1000,
      clock_skew_ops=skew_ops,
  )
  return collective_skew.TraceFile(host, start_ns, [plane])


def _shape(element_type: int, *dims: int) -> types.SimpleNamespace:
  return types.SimpleNamespace(
      tuple_shapes=[], element_type=element_type, dimensions=list(dims)
  )


def _hlo_proto(*insts: types.SimpleNamespace) -> types.SimpleNamespace:
  comp = types.SimpleNamespace(id=1, root_id=insts[-1].id, instructions=insts)
  return types.SimpleNamespace(
      hlo_module=types.SimpleNamespace(name="jit_step", computations=[comp])
  )


@dataclasses.dataclass
class _FakeEvent:
  name: str
  start_ns: float
  duration_ns: float
  stats: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass
class _FakeLine:
  name: str
  events: list[_FakeEvent]

  def close(self) -> None:
    pass


@dataclasses.dataclass
class _FakePlane:
  name: str
  lines: list[_FakeLine]
  stats: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass
class _FakeProfileData:
  """A ProfileData context manager over fake planes."""

  planes: list[_FakePlane]

  def __enter__(self) -> "_FakeProfileData":
    return self

  def __exit__(self, *unused_args: object) -> None:
    pass


def _tpu_file(start_time: str, base_ns: int = 0) -> _FakeProfileData:
  """One trace file with a TPU core, a host CPU plane and its start time.

  Args:
    start_time: The `profile_start_time` stat ("0" for none).
    base_ns: Added to every event start, for files of wall-clock events.

  Returns:
    The fake file.
  """
  tpu = _FakePlane(
      "/device:TPU:0",
      [
          _FakeLine("XLA Ops", [_FakeEvent(_ALL_REDUCE, base_ns + 10, 4)]),
          _FakeLine("XLA Modules", [_FakeEvent("jit_step(1)", base_ns, 100)]),
          _FakeLine("Steps", [_FakeEvent("1", base_ns + 5, 50)]),
      ],
  )
  host = _FakePlane(
      "/host:CPU", [_FakeLine("python", [_FakeEvent("x", base_ns + 1, 200)])]
  )
  env = _FakePlane(
      "Task Environment", [], (("profile_start_time", start_time),)
  )
  return _FakeProfileData([tpu, host, env])


class CollectiveSkewTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("sync", _ALL_REDUCE, collective_skew.SYNC),
      ("async_start", _ALL_GATHER_START, collective_skew.ASYNC_START),
      ("async_done", _ALL_GATHER_DONE, collective_skew.ASYNC_DONE),
      (
          "generic_done_by_name",
          "%all-reduce.4.call-done = f32[8] async-done(f32[8] %s)",
          collective_skew.ASYNC_DONE,
      ),
      ("fusion", "%fusion.1 = f32[8] fusion(f32[8] %p), kind=kLoop", None),
  )
  def test_collective_kind(self, name, expected):
    self.assertEqual(
        collective_skew.collective_kind(collective_skew.OpEvent(name, 0, 1)),
        expected,
    )

  def test_generic_async_done_with_offload_type_is_collective(self):
    event = collective_skew.OpEvent(
        "%copy.7-done = f32[8] async-done(f32[8] %s)",
        0,
        1,
        offload_type="OFFLOAD_COLLECTIVE",
    )
    self.assertEqual(
        collective_skew.collective_kind(event), collective_skew.ASYNC_DONE
    )

  def test_gpu_nccl_kernel_of_async_start_is_its_own_instance(self):
    # On GPU the done op has no kernel, so the NCCL kernel resolves to the
    # async start. The kernel is the instance, with its own span.
    start = "%all-reduce-start.2 = all-reduce-start()"
    planes = [
        collective_skew.DevicePlane(
            "",
            f"/device:GPU:{rank}",
            [
                collective_skew.OpEvent(
                    start, (10 + rank) * _US, 4 * _US, kernel="ncclKernel"
                )
            ],
            _runs((0, 100)),
            [],
        )
        for rank in range(2)
    ]
    trace = collective_skew.TraceFile("", None, planes)

    result = collective_skew.analyze([trace], lambda: [])

    self.assertEqual(result["n_ranks"], 2)
    self.assertEqual(result["unmatched_events"], 0)
    row = _row(result, "all-reduce-start.2")
    self.assertEqual(row["instances"], 1)
    self.assertAlmostEqual(row["transfer_ms"], 0.004)
    self.assertAlmostEqual(row["start_skew_ms"]["max"], 0.001)

  def test_gpu_nccl_kernel_is_rank_collective(self):
    event = collective_skew.OpEvent(
        "%all-gather.5 = ()", 0, 1, kernel="ncclDevKernel_AllGather_RING"
    )
    self.assertIsNone(collective_skew.collective_kind(event))
    self.assertTrue(collective_skew.is_rank_collective(event))

  @parameterized.named_parameters(
      ("dash_suffix", "all-gather-start", "all-gather-done"),
      ("dot_number", "all-gather-start.2", "all-gather-done.2"),
      ("call", "all-reduce.4.call-start", "all-reduce.4.call-done"),
      ("not_a_start", "fusion.1", ""),
  )
  def test_done_name_for_start(self, start, done):
    self.assertEqual(collective_skew.done_name_for_start(start), done)

  @parameterized.named_parameters(
      ("all_reduce", "all-reduce", 4, 1.5),
      ("all_gather", "all-gather", 4, 0.75),
      ("permute", "collective-permute", 4, 1.0),
      ("no_members", "all-reduce", 0, 0.0),
  )
  def test_bus_factor(self, kind, n_parts, expected):
    self.assertAlmostEqual(collective_skew.bus_factor(kind, n_parts), expected)

  def test_analyze_two_ranks(self):
    result = collective_skew.analyze([_two_rank_trace()], lambda: [])

    self.assertEqual(result["n_ranks"], 2)
    self.assertEqual(result["n_windows"], 2)
    self.assertEqual(result["window_kind"], "main_program_runs")
    self.assertEqual(result["unmatched_events"], 1)
    self.assertEqual(
        [r["instruction_name"] for r in result["collectives"]],
        ["all-gather-done.2", "all-reduce.1", "collective-permute.3"],
    )
    gather = _row(result, "all-gather-done.2")
    self.assertEqual(gather["kind"], "all-gather")
    self.assertAlmostEqual(gather["transfer_ms"], 0.006)
    self.assertAlmostEqual(gather["mean_duration_ms"], 0.009)
    self.assertAlmostEqual(gather["start_skew_ms"]["max"], 0.005)
    self.assertAlmostEqual(gather["end_skew_ms"]["max"], 0.001)
    reduce_row = _row(result, "all-reduce.1")
    self.assertEqual(reduce_row["instances"], 2)
    self.assertAlmostEqual(reduce_row["transfer_ms_mean"], 0.003)
    self.assertAlmostEqual(reduce_row["mean_duration_ms"], 0.00375)
    self.assertAlmostEqual(reduce_row["start_skew_ms"]["p50"], 0.0015)
    self.assertAlmostEqual(reduce_row["avg_wait_ms"], 0.00075)
    self.assertEqual(reduce_row["participants"], 2)
    self.assertIsNone(reduce_row["bytes"])
    self.assertIsNone(reduce_row["busbw_transfer_gbps"])
    self.assertTrue(_row(result, "collective-permute.3")["point_to_point"])

    rank0 = result["per_rank"]["/device:TPU:0"]
    self.assertEqual(rank0["instances"], 3)
    self.assertEqual(rank0["times_arrived_first"], 3)
    self.assertAlmostEqual(rank0["total_wait_ms"], 0.008)
    rank1 = result["per_rank"]["/device:TPU:1"]
    self.assertEqual(rank1["times_arrived_last"], 3)
    self.assertAlmostEqual(rank1["total_wait_ms"], 0.0)

    self.assertEqual(result["top_by_start_skew"], "all-gather-done.2")
    self.assertAlmostEqual(result["median_instance_start_skew_ms"], 0.002)
    self.assertEqual(result["straggler_rank"], "/device:TPU:1")
    self.assertAlmostEqual(result["wait_gap_per_window_ms"], 0.004)
    self.assertAlmostEqual(result["rank_offset_spread_ms"], 0.002)
    self.assertAlmostEqual(
        result["wait_gap_per_window_offset_corrected_ms"], 0.001
    )
    self.assertAlmostEqual(result["straggler_threshold_ms"], 1.0)
    self.assertEqual(result["straggler_verdict"], "gap_below_threshold")
    self.assertIn("collectives[].bytes", result["meta"]["null_reasons"])
    self.assertNotIn("straggler_host", result)

  def test_analyze_bytes_and_bandwidth_from_hlo(self):
    proto = _hlo_proto(
        _fake_inst(1, "p", "parameter", shape=_shape(11, 8)),
        _fake_inst(
            2,
            "all-reduce.1",
            "all-reduce",
            shape=_shape(11, 8),
            operand_ids=(1,),
            replica_groups=(types.SimpleNamespace(replica_ids=[0, 1]),),
        ),
    )

    result = collective_skew.analyze([_two_rank_trace()], lambda: [proto])

    reduce_row = _row(result, "all-reduce.1")
    self.assertEqual(reduce_row["bytes"], 32)
    self.assertEqual(reduce_row["participants"], 2)
    # 32 bytes / 0.003 ms = 0.010667 GB/s; all-reduce factor 2(n-1)/n = 1.
    self.assertAlmostEqual(reduce_row["algbw_gbps"], 32 / 3e3)
    self.assertAlmostEqual(reduce_row["busbw_transfer_gbps"], 32 / 3e3)
    self.assertAlmostEqual(reduce_row["busbw_mean_duration_gbps"], 32 / 3.75e3)

  def test_analyze_fewer_than_two_ranks_is_unavailable(self):
    trace = _two_rank_trace()
    single = dataclasses.replace(
        trace,
        planes=[
            trace.planes[0],
            dataclasses.replace(trace.planes[1], ops=[]),
        ],
    )

    result = collective_skew.analyze([single], lambda: [])

    self.assertEqual(
        result,
        {
            "unavailable": (
                "fewer_than_two_ranks: 1 device plane(s) have collective events"
            )
        },
    )

  def test_analyze_skips_zero_duration_module_runs(self):
    trace = _two_rank_trace()
    planes = [
        dataclasses.replace(
            p,
            modules=sorted(
                [*p.modules, _op("jit_step(1)", 50, 0)],
                key=lambda m: m.start_ps,
            ),
        )
        for p in trace.planes
    ]

    result = collective_skew.analyze(
        [dataclasses.replace(trace, planes=planes)], lambda: []
    )

    # A zero-duration XLA Modules event is not a main-program run, so it adds
    # no window.
    self.assertEqual(result["window_kind"], "main_program_runs")
    self.assertEqual(result["n_windows"], 2)

  def test_analyze_keeps_only_full_training_steps(self):
    trace = _two_rank_trace()
    modules = _runs((0, 300))
    steps = [_op("1", 0, 100), _op("2", 100, 100), _op("3", 200, 100)]
    planes = [
        dataclasses.replace(
            p,
            modules=modules,
            steps=steps,
            step_bounds=lambda: (0, 300 * _US),
        )
        for p in trace.planes
    ]

    result = collective_skew.analyze(
        [dataclasses.replace(trace, planes=planes)], lambda: []
    )

    # The first and the last step touch the capture bounds, so only the
    # second step [100 us, 200 us) is a window.
    self.assertEqual(result["window_kind"], "training_steps")
    self.assertEqual(result["n_windows"], 1)
    self.assertEqual(_row(result, "all-reduce.1")["instances"], 1)

  @parameterized.named_parameters(
      ("healthy", 1_000, False),
      ("clock_skew", 5_000_000, True),
  )
  def test_analyze_multi_host(self, start_offset_ns, nulled):
    runs = _runs((0, 1000))
    ops_a = [
        _op(f"%all-reduce.{i} = f32[8] all-reduce(f32[8] %p)", i * 10, 2)
        for i in range(1, 11)
    ]
    ops_b = [dataclasses.replace(e, start_ps=e.start_ps + _US) for e in ops_a]
    traces = [
        collective_skew.TraceFile(
            host="host-a",
            profile_start_time_ns=1_000_000_000,
            planes=[
                collective_skew.DevicePlane(
                    "host-a",
                    "/device:TPU:0",
                    ops_a,
                    runs,
                    [],
                    clock_skew_ops=ops_a,
                )
            ],
        ),
        collective_skew.TraceFile(
            host="host-b",
            profile_start_time_ns=1_000_000_000 + start_offset_ns,
            planes=[
                collective_skew.DevicePlane(
                    "host-b",
                    "/device:TPU:0",
                    ops_b,
                    runs,
                    [],
                    wall_shift_ps=start_offset_ns * 1000,
                    clock_skew_ops=ops_b,
                )
            ],
        ),
    ]

    result = collective_skew.analyze(traces, lambda: [])

    self.assertCountEqual(
        result["per_rank"], ["host-a//device:TPU:0", "host-b//device:TPU:0"]
    )
    if nulled:
      self.assertIsNone(result["straggler_host"])
      self.assertIsNone(result["straggler_rank"])
      self.assertIsNone(_row(result, "all-reduce.1")["avg_wait_ms"])
      self.assertIn("straggler_rank", result["meta"]["null_reasons"])
      self.assertIsNone(result["straggler_threshold_ms"])
      self.assertIn("straggler_threshold_ms", result["meta"]["null_reasons"])
      self.assertIn("per_host_mean_total_wait_ms", result)
      self.assertIsNone(result["per_host_mean_total_wait_ms"])
      self.assertEqual(
          result["meta"]["null_reasons"]["per_host_mean_total_wait_ms"],
          collective_skew.CLOCK_SKEW_REASON,
      )
      self.assertIsNotNone(_row(result, "all-reduce.1")["transfer_ms"])
    else:
      self.assertEqual(result["straggler_host"], "host-b")
      self.assertEqual(result["straggler_rank"], "host-b//device:TPU:0")
      self.assertCountEqual(
          result["per_host_mean_total_wait_ms"], ["host-a", "host-b"]
      )

  def test_clock_skew_invalid_when_both_offsets_exceed_limit(self):
    traces = [
        _skew_trace("host-a", 1_000_000_000, (0,)),
        _skew_trace("host-b", 1_020_000_000, (0,)),
    ]

    # Both median offsets are +20 ms, above the 10 ms limit with one sign.
    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_INVALID,
    )

  def test_clock_skew_is_healthy_when_each_pair_is_within_the_floor(self):
    # The anchor is in the middle: each host is 0.8 ms from it, within the
    # floor. The earliest and latest hosts are 1.6 ms apart, but only pairs
    # with the anchor count.
    traces = [
        _skew_trace("host-a", _SKEW_ORIGIN_NS + 800_000, (0,)),
        _skew_trace("host-b", _SKEW_ORIGIN_NS, (0,)),
        _skew_trace("host-c", _SKEW_ORIGIN_NS + 1_600_000, (0,)),
    ]

    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_HEALTHY,
    )

  def test_clock_skew_takes_the_worst_pair(self):
    # Host B is (+2, +2) ms from the anchor: degraded. Host C starts 3 ms
    # early and ends 2.5 ms late: (-3, +2.5) ms, degraded. The spread from C
    # to B would be (+5, -0.5) ms, which is healthy, but the worst pair is
    # degraded.
    traces = [
        _skew_trace("host-a", _SKEW_ORIGIN_NS, (0,)),
        _skew_trace("host-b", _SKEW_ORIGIN_NS + 2_000_000, (0,)),
        _skew_trace("host-c", _SKEW_ORIGIN_NS - 3_000_000, (0,), dur_us=6000),
    ]

    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_DEGRADED,
    )

  def test_clock_skew_pairs_send_and_recv(self):
    # Recv-done is not an op that the analysis reads, but the clock skew
    # check pairs it: both offsets are +20 ms.
    traces = [
        _skew_trace("host-a", _SKEW_ORIGIN_NS, (0,), opcode="recv-done"),
        _skew_trace(
            "host-b", _SKEW_ORIGIN_NS + 20_000_000, (0,), opcode="recv-done"
        ),
    ]

    self.assertEmpty(traces[0].planes[0].ops)
    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_INVALID,
    )

  def test_clock_skew_run_shift_restores_pairing(self):
    # Host B's capture opened one 100 ms run earlier, so run k of A pairs
    # with run k + 1 of B.
    traces = [
        _skew_trace("host-a", 1_000_000_000, (100_000, 200_000)),
        _skew_trace("host-b", 1_000_000_000, (0, 100_000, 200_000)),
    ]

    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_HEALTHY,
    )

  def test_analyze_multi_host_point_to_point_only_has_no_host_fields(self):
    # Point-to-point rows add no wait, so no host is a straggler.
    runs = _runs((0, 1000))
    traces = [
        collective_skew.TraceFile(
            host=host,
            profile_start_time_ns=1_000_000_000,
            planes=[
                collective_skew.DevicePlane(
                    host, "/device:TPU:0", [_op(_PERMUTE, 10, 2)], runs, []
                )
            ],
        )
        for host in ("host-a", "host-b")
    ]

    result = collective_skew.analyze(traces, lambda: [])

    self.assertEqual(result["n_ranks"], 2)
    self.assertTrue(_row(result, "collective-permute.3")["point_to_point"])
    self.assertNotIn("straggler_host", result)
    self.assertNotIn("per_host_mean_total_wait_ms", result)

  def test_async_dones_pair_with_starts_in_time_order(self):
    def rank_ops(offset_us: float) -> list[collective_skew.OpEvent]:
      return [
          _op(_ALL_GATHER_START, 10 + offset_us, 1),
          _op(_ALL_GATHER_START, 20 + offset_us, 1),
          _op(_ALL_GATHER_DONE, 30 + offset_us, 2),
          _op(_ALL_GATHER_DONE, 40 + offset_us, 2),
      ]

    runs = _runs((0, 100))
    trace = collective_skew.TraceFile(
        "",
        None,
        [
            collective_skew.DevicePlane(
                "", f"/device:TPU:{rank}", rank_ops(rank), runs, []
            )
            for rank in range(2)
        ],
    )

    result = collective_skew.analyze([trace], lambda: [])

    # Done 30 us pairs with start 10 us and done 40 us with start 20 us,
    # so both spans are 22 us long.
    row = _row(result, "all-gather-done.2")
    self.assertEqual(row["instances"], 2)
    self.assertAlmostEqual(row["mean_duration_ms"], 0.022)
    self.assertEqual(result["unmatched_events"], 0)

  def test_collective_stats_traits_keep_hosts_apart(self):
    self.assertEqual(
        trace_selection.traits_for("get_collective_stats").combine, "none"
    )

  def test_clock_skew_healthy_for_wall_clock_files(self):
    # The events of both files carry wall time, so their wall shift is 0 even
    # though the start times differ by 5 ms.
    traces = [
        _skew_trace("host-a", _SKEW_ORIGIN_NS, (0,)),
        _skew_trace("host-b", _SKEW_ORIGIN_NS, (0,)),
    ]
    traces[1] = dataclasses.replace(
        traces[1], profile_start_time_ns=_SKEW_ORIGIN_NS + 5_000_000
    )

    self.assertEqual(
        collective_skew.clock_skew_status(traces),
        collective_skew.CLOCK_SKEW_HEALTHY,
    )

  def test_analyze_skips_zero_duration_events(self):
    trace = _two_rank_trace()
    rank0 = dataclasses.replace(
        trace.planes[0],
        ops=[*trace.planes[0].ops, _op(_UNMATCHED.replace("9", "8"), 120, 0)],
    )

    result = collective_skew.analyze(
        [dataclasses.replace(trace, planes=[rank0, trace.planes[1]])],
        lambda: [],
    )

    # A zero-duration event is not a rank event, so it is neither matched nor
    # counted as unmatched.
    self.assertEqual(result["unmatched_events"], 1)
    self.assertNotIn(
        "all-reduce.8", [r["instruction_name"] for r in result["collectives"]]
    )


class CollectiveSkewHloTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("f32", _shape(11, 4, 8), 128),
      ("s4_packed", _shape(21, 3), 2),
      ("token", _shape(17), 0),
      ("unknown_type", _shape(99, 4), None),
      ("negative_dimension", _shape(11, -1, 8), None),
  )
  def test_shape_bytes(self, shape, expected):
    self.assertEqual(collective_skew_hlo.shape_bytes(shape), expected)

  def test_native_done_counts_start_operands(self):
    param = _fake_inst(1, "p", "parameter", shape=_shape(16, 64))
    start = _fake_inst(
        2,
        "all-gather-start.2",
        "all-gather-start",
        shape=_shape(16, 256),
        operand_ids=(1,),
        replica_groups=(types.SimpleNamespace(replica_ids=[0, 1, 2, 3]),),
    )
    done = _fake_inst(
        3,
        "all-gather-done.2",
        "all-gather-done",
        shape=_shape(16, 256),
        operand_ids=(2,),
    )
    table = collective_skew_hlo.CollectiveHloTable(
        [_hlo_proto(param, start, done)], num_devices=8
    )

    self.assertTrue(table.has("all-gather-done.2"))
    self.assertEqual(table.operand_bytes("all-gather-done.2"), 128)
    self.assertEqual(table.participants("all-gather-done.2"), 8)
    self.assertEqual(table.participants("all-gather-start.2"), 4)
    self.assertEqual(table.operand_bytes("missing"), 0)
    self.assertEqual(table.participants("missing"), 8)

  def test_operand_with_unset_shape_is_skipped(self):
    known = _fake_inst(1, "p", "parameter", shape=_shape(11, 8))
    # A proto reads an unset shape as a default ShapeProto (element type 0).
    unset = _fake_inst(
        2, "q", "parameter", unset_fields=("shape",), shape=_shape(0)
    )
    reduce = _fake_inst(
        3, "all-reduce.1", "all-reduce", shape=_shape(11, 8), operand_ids=(1, 2)
    )
    id_map = {i.id: i for i in (known, unset, reduce)}

    # Only the f32[8] operand counts: 32 bytes, not None.
    self.assertEqual(collective_skew_hlo.operand_bytes(reduce, id_map), 32)

  def test_permute_group_from_source_target_pairs(self):
    pairs = tuple(
        types.SimpleNamespace(source=s, target=t)
        for s, t in ((0, 1), (1, 2), (2, 0))
    )
    permute = _fake_inst(
        1,
        "collective-permute.3",
        "collective-permute",
        source_target_pairs=pairs,
    )

    size, from_group = collective_skew_hlo.collective_group_size(permute, 8)

    self.assertEqual((size, from_group), (3, True))

  @parameterized.named_parameters(
      ("all_gather_counts_shard", "all-gather", (64,), (64,), (256,), 128),
      (
          "reduce_scatter_counts_input",
          "reduce-scatter",
          (256,),
          (256,),
          (64,),
          512,
      ),
      ("shape_mismatch_counts_result", "all-gather", (64,), (32,), (256,), 512),
      ("all_reduce_counts_result", "all-reduce", (64,), (64,), (64,), 128),
  )
  def test_operand_bytes_of_wrapped_async_done(
      self, kind, operand_dims, param_dims, done_dims, expected
  ):
    done, id_map, comp_map = _async_chain(
        kind, operand_dims, param_dims, done_dims
    )

    self.assertEqual(
        collective_skew_hlo.operand_bytes(done, id_map, comp_map), expected
    )

  @parameterized.named_parameters(
      (
          "iota",
          _fake_inst(
              1,
              "a",
              "all-reduce",
              iota_collective_device_list=types.SimpleNamespace(
                  num_devices_per_group=4
              ),
          ),
          (4, True),
      ),
      (
          "mesh_axes",
          _fake_inst(
              1,
              "a",
              "all-reduce",
              mesh_axes_replica_group_list=types.SimpleNamespace(
                  mesh=types.SimpleNamespace(
                      axes=[
                          types.SimpleNamespace(size=4),
                          types.SimpleNamespace(size=3),
                      ]
                  ),
                  axes=[
                      _fake_axis(mesh_axis_index=0),
                      _fake_axis(sub_axis_info=types.SimpleNamespace(size=2)),
                  ],
              ),
          ),
          (8, True),
      ),
      (
          "mesh_axis_out_of_range",
          _fake_inst(
              1,
              "a",
              "all-reduce",
              mesh_axes_replica_group_list=types.SimpleNamespace(
                  mesh=types.SimpleNamespace(axes=[]),
                  axes=[_fake_axis(mesh_axis_index=5)],
              ),
          ),
          (None, True),
      ),
      (
          "mesh_axis_negative",
          _fake_inst(
              1,
              "a",
              "all-reduce",
              mesh_axes_replica_group_list=types.SimpleNamespace(
                  mesh=types.SimpleNamespace(
                      axes=[types.SimpleNamespace(size=8)]
                  ),
                  axes=[_fake_axis(mesh_axis_index=-1)],
              ),
          ),
          (None, True),
      ),
      ("no_group_field", _fake_inst(1, "a", "all-reduce"), (8, False)),
  )
  def test_collective_group_size(self, inst, expected):
    self.assertEqual(
        collective_skew_hlo.collective_group_size(inst, 8), expected
    )


class CollectiveSkewXspaceTest(parameterized.TestCase):

  def test_read_planes_keeps_send_and_recv_for_the_clock_skew_check(self):
    recv = "%recv-done.1 = f32[8] recv-done(f32[8] %p)"
    plane = _FakePlane(
        "/device:TPU:0",
        [
            _FakeLine(
                "XLA Ops",
                [
                    _FakeEvent(recv, 10, 5),
                    _FakeEvent("%fusion.1 = f32[8] fusion(f32[8] %p)", 20, 5),
                ],
            )
        ],
    )

    trace = collective_skew_xspace.read_planes(
        [plane], "h", lambda: ({}, {}), lambda name: None
    )

    (device_plane,) = trace.planes
    self.assertEmpty(device_plane.ops)
    self.assertEqual([e.name for e in device_plane.clock_skew_ops], [recv])
    self.assertEqual(device_plane.clock_skew_ops[0].start_ps, 10_000)

  def test_read_planes(self):
    tpu = _FakePlane(
        "/device:TPU:0",
        [
            _FakeLine(
                "XLA Ops",
                [
                    _FakeEvent("%fusion.1 = f32[8] fusion(f32[8] %p)", 1, 2),
                    _FakeEvent(_ALL_REDUCE, 10.5, 4),
                    _FakeEvent(
                        "%x.1 = f32[8] async-done(f32[8] %s)",
                        20,
                        1,
                        (("offload_type", "OFFLOAD_COLLECTIVE"),),
                    ),
                    _FakeEvent("%x.2 = f32[8] async-done(f32[8] %s)", 30, 1),
                ],
            ),
            _FakeLine("XLA Modules", [_FakeEvent("jit_step(1)", 0, 100)]),
            _FakeLine("Steps", [_FakeEvent("1", 0, 100)]),
        ],
    )
    gpu = _FakePlane(
        "/device:GPU:0",
        [
            _FakeLine(
                "Stream #1(Compute)",
                [
                    _FakeEvent("gemm_fusion_1", 5, 1),
                    _FakeEvent(
                        "ncclDevKernel_AllGather_RING_LL",
                        40,
                        3,
                        (("hlo_op", "all-gather.5"), ("hlo_module", "jit_x")),
                    ),
                ],
            ),
            _FakeLine("XLA Modules - from #1", [_FakeEvent("jit_x(7)", 0, 50)]),
            _FakeLine(
                "XLA Modules - from #2", [_FakeEvent("jit_x(7)", 10, 60)]
            ),
        ],
    )
    host = _FakePlane(
        "/host:CPU", [_FakeLine("python", [_FakeEvent("Step 1", 0, 80)])]
    )
    env = _FakePlane("Task Environment", [], (("profile_start_time", "12345"),))

    trace = collective_skew_xspace.read_planes(
        [tpu, gpu, host, env], "h0", lambda: ({}, {}), lambda name: None
    )

    self.assertEqual(trace.profile_start_time_ns, 12345)
    tpu_plane, gpu_plane = trace.planes
    self.assertEqual(
        [e.name for e in tpu_plane.ops],
        [_ALL_REDUCE, "%x.1 = f32[8] async-done(f32[8] %s)"],
    )
    self.assertEqual(tpu_plane.ops[0].start_ps, 10_500)
    self.assertLen(tpu_plane.modules, 1)
    self.assertLen(tpu_plane.steps, 1)
    self.assertEqual(
        gpu_plane.ops,
        [
            collective_skew.OpEvent(
                "%all-gather.5 = ()",
                40_000,
                3_000,
                display_name="all-gather.5",
                kernel="ncclDevKernel_AllGather_RING_LL",
            )
        ],
    )
    self.assertEqual(
        gpu_plane.modules,
        [collective_skew.OpEvent("jit_x(7)", 0, 70_000)],
    )
    self.assertEqual([s.name for s in gpu_plane.steps], ["Step 1"])

  @parameterized.named_parameters(
      (
          "kernel_name_in_module",
          "nccl_all-reduce-start_3",
          "all-reduce-start_3",
          "",
          "%all-reduce-start.3 = all-reduce-start()",
      ),
      (
          "kernel_name_in_called_computation",
          "ncclKernel_all-reduce-start.3_ring",
          "command_buffer.1",
          "",
          "%all-reduce-start.3 = all-reduce-start()",
      ),
      (
          "tf_op_in_called_computation",
          "ncclKernel_ring",
          "command_buffer.1",
          "XlaModule: jit(f)/psum",
          "%all-reduce-start.3 = all-reduce-start()",
      ),
      (
          "ambiguous_tf_op_falls_back_to_hlo_op",
          "ncclKernel_ring",
          "command_buffer.1",
          "jit(f)",
          "%command_buffer.1 = call()",
      ),
  )
  def test_gpu_kernel_resolved_through_call_table(
      self, kernel, hlo_op, tf_op, expected_name
  ):
    reduce_start = _fake_inst(
        11,
        "all-reduce-start.3",
        "all-reduce-start",
        metadata=types.SimpleNamespace(op_name="jit(f)/psum"),
    )
    fusion = _fake_inst(
        12,
        "fusion.4",
        "fusion",
        metadata=types.SimpleNamespace(op_name="jit(f)/mul"),
    )
    command_buffer = _fake_inst(
        1, "command_buffer.1", "call", called_computation_ids=(2,)
    )
    entry = types.SimpleNamespace(
        id=1, root_id=1, instructions=(command_buffer,)
    )
    called = types.SimpleNamespace(
        id=2, root_id=12, instructions=(reduce_start, fusion)
    )
    proto = types.SimpleNamespace(
        hlo_module=types.SimpleNamespace(
            name="jit_step", computations=[entry, called]
        )
    )
    inst_tables, call_tables = collective_skew_xspace.instruction_tables(
        [proto], [None]
    )
    stats = (("hlo_op", hlo_op), ("hlo_module", "jit_step"))
    if tf_op:
      stats += (("tf_op", tf_op),)
    gpu = _FakePlane(
        "/device:GPU:0",
        [_FakeLine("Stream #1(Compute)", [_FakeEvent(kernel, 1, 2, stats)])],
    )

    trace = collective_skew_xspace.read_planes(
        [gpu], "", lambda: (inst_tables, call_tables), lambda name: None
    )

    (event,) = trace.planes[0].ops
    self.assertEqual(event.name, expected_name)
    self.assertEqual(event.kernel, kernel)

  def test_gpu_kernel_uses_tables_of_one_module_key(self):
    # The program-keyed module has no call table; the bare-name module (of
    # another program) has one. Only the keyed module's tables are read.
    inst_tables = {
        "jit_step(3)": {"fusion.1": ("fusion.1", "fusion")},
        "jit_step": {"fusion.1": ("fusion.1", "fusion")},
    }
    call_tables = {
        "jit_step(3)": {},
        "jit_step": {"fusion.1": [("all-reduce.7", "all-reduce", "")]},
    }
    stats = {"hlo_op": "fusion.1", "hlo_module": "jit_step", "program_id": "3"}

    self.assertEqual(
        collective_skew_xspace._resolve_kernel(  # pylint: disable=protected-access
            "all-reduce.7", stats, inst_tables, call_tables
        ),
        ("fusion.1", "fusion"),
    )

  def test_module_without_program_id_is_keyed_by_its_module_id(self):
    keyed = _hlo_proto(_fake_inst(1, "fusion.1", "fusion"))
    keyed.hlo_module.id = 5
    no_id = _hlo_proto(_fake_inst(1, "fusion.2", "fusion"))
    no_id.hlo_module.name = "jit_other"
    no_id.hlo_module.id = 0

    inst_tables, call_tables = collective_skew_xspace.instruction_tables(
        [keyed, no_id], [None, None]
    )

    self.assertCountEqual(inst_tables, ["jit_step", "jit_step(5)", "jit_other"])
    self.assertCountEqual(call_tables, inst_tables)
    self.assertEqual(
        inst_tables["jit_step(5)"]["fusion.1"], ("fusion.1", "fusion")
    )

  def test_gpu_kernel_resolved_from_hlo_tables(self):
    proto = _hlo_proto(_fake_inst(1, "all-reduce-start.2", "all-reduce-start"))
    inst_tables, call_tables = collective_skew_xspace.instruction_tables(
        [proto], [3]
    )
    gpu = _FakePlane(
        "/device:GPU:0",
        [
            _FakeLine(
                "Stream #1(Compute)",
                [
                    _FakeEvent(
                        "ncclKernel",
                        1,
                        2,
                        (
                            ("hlo_op", "all-reduce-start.2"),
                            ("hlo_module", "jit_step"),
                            ("program_id", "3"),
                        ),
                    )
                ],
            )
        ],
    )

    trace = collective_skew_xspace.read_planes(
        [gpu], "", lambda: (inst_tables, call_tables), lambda name: None
    )

    (event,) = trace.planes[0].ops
    self.assertEqual(event.name, "%all-reduce-start.2 = all-reduce-start()")
    self.assertEqual(
        collective_skew.collective_kind(event), collective_skew.ASYNC_START
    )

  @parameterized.named_parameters(
      (
          "zero_duration_marker_is_skipped",
          [(
              "python",
              [_FakeEvent("Step 1", 0, 80), _FakeEvent("Step 2", 90, 0)],
          )],
      ),
      (
          "marker_on_two_lines_is_kept_once",
          [
              ("python", [_FakeEvent("Step 1", 0, 80)]),
              ("Steps", [_FakeEvent("Step 1", 0, 80)]),
          ],
      ),
      (
          "negative_step_num_is_not_a_step",
          [(
              "python",
              [
                  _FakeEvent("Step 1", 0, 80),
                  _FakeEvent("train", 90, 10, (("step_num", "-1"),)),
              ],
          )],
      ),
  )
  def test_gpu_host_steps(self, host_lines):
    gpu = _FakePlane(
        "/device:GPU:0",
        [_FakeLine("Stream #1(Compute)", [_FakeEvent("k1", 0, 10)])],
    )
    host = _FakePlane(
        "/host:CPU",
        [_FakeLine(name, events) for name, events in host_lines],
    )

    trace = collective_skew_xspace.read_planes(
        [gpu, host], "", lambda: ({}, {}), lambda name: None
    )

    self.assertEqual(
        trace.planes[0].steps, [collective_skew.OpEvent("Step 1", 0, 80_000)]
    )

  def test_gpu_modules_from_kernel_stats(self):
    module_stats = (("hlo_module", "jit_x"), ("program_id", "7"))
    gpu = _FakePlane(
        "/device:GPU:0",
        [
            _FakeLine(
                "Stream #1(Compute)",
                [
                    _FakeEvent("k1", 0, 10, module_stats),
                    _FakeEvent("memset", 12, 1),
                    _FakeEvent("k2", 20, 10, module_stats),
                ],
            )
        ],
    )

    trace = collective_skew_xspace.read_planes(
        [gpu], "", lambda: ({}, {}), lambda name: None
    )

    self.assertEqual(
        trace.planes[0].modules,
        [collective_skew.OpEvent("jit_x(7)", 0, 30_000)],
    )

  @parameterized.named_parameters(
      ("plain", "123", 123),
      ("uint64_wraps_negative", str((1 << 64) - 1), None),
      ("zero", "0", None),
      ("not_a_number", "abc", None),
  )
  def test_profile_start_time_ns(self, value, expected):
    env = _FakePlane("Task Environment", [], (("profile_start_time", value),))

    self.assertEqual(
        collective_skew_xspace.profile_start_time_ns([env]), expected
    )

  @parameterized.named_parameters(
      ("profile_relative", 1_000, 777, 0),
      ("wall_clock_with_start_time", 1 << 51, 777, 777),
      ("wall_clock_without_start_time", 1 << 51, None, 1 << 51),
  )
  def test_time_base_ns(self, start_ns, profile_start_ns, expected):
    event = collective_skew.OpEvent(_ALL_REDUCE, start_ns * 1000, 1000)
    plane = collective_skew.DevicePlane("", "/device:TPU:0", [event], [], [])
    trace = collective_skew.TraceFile("", None, [plane])

    self.assertEqual(
        collective_skew_xspace._time_base_ns(trace, profile_start_ns),  # pylint: disable=protected-access
        expected,
    )


class LoadTracesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    files = {
        "/t/host-a.xplane.pb": _tpu_file("1000"),
        "/t/host-b.xplane.pb": _tpu_file("1500"),
    }
    self.mock_from_file = self.enter_context(
        mock.patch.object(
            collective_skew_xspace.profiler.ProfileData,
            "from_file",
            autospec=True,
            side_effect=lambda path: files[path],
        )
    )

  def test_load_traces_sets_hosts_and_wall_shift(self):
    traces = collective_skew_xspace.load_traces(
        ["/t/host-a.xplane.pb", "/t/host-b.xplane.pb"]
    )

    self.assertEqual([t.host for t in traces], ["host-a", "host-b"])
    self.assertEqual([t.profile_start_time_ns for t in traces], [1000, 1500])
    plane_a, plane_b = traces[0].planes[0], traces[1].planes[0]
    self.assertEqual(plane_a.wall_shift_ps, 0)
    # Host B starts 500 ns after host A.
    self.assertEqual(plane_b.wall_shift_ps, 500_000)
    self.assertEqual([e.name for e in plane_a.ops], [_ALL_REDUCE])

  @parameterized.named_parameters(
      ("all_start_times_missing", "0", "0"),
      ("one_start_time_missing", str(_WALL_BASE_NS), "0"),
  )
  def test_load_traces_aligns_wall_clock_files(self, start_a, start_b):
    # Both files hold wall-clock events; host B's run starts 500 ns later.
    files = {
        "/w/host-a.xplane.pb": _tpu_file(start_a, _WALL_BASE_NS),
        "/w/host-b.xplane.pb": _tpu_file(start_b, _WALL_BASE_NS + 500),
    }
    self.mock_from_file.side_effect = lambda path: files[path]

    traces = collective_skew_xspace.load_traces(
        ["/w/host-a.xplane.pb", "/w/host-b.xplane.pb"]
    )

    # The events already share the epoch, so both files get the same shift
    # and keep their 500 ns difference.
    self.assertEqual(
        [t.planes[0].wall_shift_ps for t in traces],
        [-_WALL_BASE_NS * 1000] * 2,
    )
    self.assertEqual(
        [t.profile_start_time_ns for t in traces],
        [_WALL_BASE_NS, _WALL_BASE_NS + 500],
    )

  def test_load_traces_without_program_ids(self):
    proto = _hlo_proto(_fake_inst(1, "p", "parameter"))

    traces = collective_skew_xspace.load_traces(
        ["/t/host-a.xplane.pb"], [proto]
    )

    self.assertLen(traces, 1)

  def test_load_traces_builds_no_hlo_tables_for_tpu_files(self):
    proto = _hlo_proto(_fake_inst(1, "p", "parameter"))

    with mock.patch.object(
        collective_skew_xspace, "instruction_tables", autospec=True
    ) as tables:
      traces = collective_skew_xspace.load_traces(
          ["/t/host-a.xplane.pb", "/t/host-b.xplane.pb"], [proto]
      )

    tables.assert_not_called()
    self.assertEqual([e.name for e in traces[0].planes[0].ops], [_ALL_REDUCE])

  def test_load_traces_builds_hlo_tables_once_for_gpu_kernel_views(self):
    # Two files, each with a GPU plane that has no XLA Ops line, so the
    # kernels are attributed through the HLO tables.
    proto = _hlo_proto(_fake_inst(1, "all-reduce.1", "all-reduce"))
    kernel = _FakeEvent(
        "ncclDevKernel_AllReduce",
        10,
        5,
        (("hlo_op", "all-reduce.1"), ("hlo_module", "jit_step")),
    )
    self.mock_from_file.side_effect = lambda path: _FakeProfileData([
        _FakePlane("/device:GPU:0", [_FakeLine("Stream #1(Compute)", [kernel])])
    ])
    build = collective_skew_xspace.instruction_tables

    with mock.patch.object(
        collective_skew_xspace,
        "instruction_tables",
        autospec=True,
        side_effect=build,
    ) as tables:
      traces = collective_skew_xspace.load_traces(
          ["/g/host-a.xplane.pb", "/g/host-b.xplane.pb"], [proto], [None]
      )

    tables.assert_called_once()
    self.assertLen(traces, 2)
    for trace in traces:
      self.assertEqual(
          [e.display_name for e in trace.planes[0].ops], ["all-reduce.1"]
      )

  def test_gpu_step_bounds_fall_back_to_the_gpu_plane(self):
    # /host:CPU has only a zero-length event, so the step bounds start at the
    # GPU plane's earliest timed event (0 ns). The capture ends at 400 ns.
    def gpu(index: int, lag_ns: int) -> _FakePlane:
      kernel = lambda start: _FakeEvent(
          "ncclDevKernel_AllReduce",
          start + lag_ns,
          10 - lag_ns,
          (("hlo_op", "all-reduce.1"), ("hlo_module", "jit_step")),
      )
      return _FakePlane(
          f"/device:GPU:{index}",
          [
              _FakeLine(
                  "Stream #1(Compute)",
                  [_FakeEvent("gemm", 0, 5), kernel(120), kernel(220)],
              ),
              _FakeLine(
                  "XLA Modules - from #1", [_FakeEvent("jit_step(1)", 0, 400)]
              ),
          ],
      )

    host_cpu = _FakePlane(
        "/host:CPU", [_FakeLine("python", [_FakeEvent("idle", 50, 0)])]
    )
    steps = _FakePlane(
        "/host:python",
        [
            _FakeLine(
                "Steps",
                [
                    _FakeEvent("Step 1", 100, 100),
                    _FakeEvent("Step 2", 200, 100),
                    _FakeEvent("Step 3", 300, 100),
                ],
            )
        ],
    )
    self.mock_from_file.side_effect = lambda path: _FakeProfileData(
        [gpu(0, 0), gpu(1, 2), host_cpu, steps]
    )

    (trace,) = collective_skew_xspace.load_traces(["/g/host-a.xplane.pb"])
    result = collective_skew.analyze([trace], lambda: [])

    plane = trace.planes[0]
    self.assertIsNotNone(plane.step_bounds)
    self.assertEqual(plane.step_bounds(), (0, 400_000))
    # Step 3 ends at the capture end, so the windows are steps 1 and 2.
    self.assertEqual(
        [(s.start_ps, s.end_ps) for s in collective_skew.full_steps(plane)],
        [(100_000, 200_000), (200_000, 300_000)],
    )
    self.assertEqual(result["window_kind"], "training_steps")
    self.assertEqual(result["n_windows"], 2)

  def test_step_bounds_reads_timed_events_once_per_file(self):
    (trace,) = collective_skew_xspace.load_traces(["/t/host-a.xplane.pb"])
    step_bounds = trace.planes[0].step_bounds
    self.assertIsNotNone(step_bounds)

    # Earliest timed start on the TPU plane is the module at 0 ns; the latest
    # end of the file is the host event that ends at 201 ns.
    self.assertEqual(step_bounds(), (0, 201_000))
    self.assertEqual(step_bounds(), (0, 201_000))
    # One read for load_traces and one, cached, for the bounds.
    self.assertEqual(self.mock_from_file.call_count, 2)

  def test_step_bounds_are_read_again_by_each_load(self):
    for _ in range(2):
      (trace,) = collective_skew_xspace.load_traces(["/t/host-a.xplane.pb"])
      step_bounds = trace.planes[0].step_bounds
      self.assertIsNotNone(step_bounds)
      self.assertEqual(step_bounds(), (0, 201_000))

    # Each load reads the file once for the planes and once for the bounds,
    # so a file that changed between calls gives fresh bounds.
    self.assertEqual(self.mock_from_file.call_count, 4)

  def test_file_step_bounds_of_gpu_plane_starts_on_host_cpu(self):
    self.assertEqual(
        collective_skew_xspace._file_step_bounds(  # pylint: disable=protected-access
            "/t/host-a.xplane.pb", "/device:GPU:0", True, {}
        ),
        (1_000, 201_000),
    )
    self.assertIsNone(
        collective_skew_xspace._file_step_bounds(  # pylint: disable=protected-access
            "/t/host-a.xplane.pb", "/device:GPU:0", False, {}
        )
    )


class GetCollectiveStatsToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )
    mock_get_client = self.enter_context(
        mock.patch.object(
            get_collective_stats_tool.xprof_client, "get_client", autospec=True
        )
    )
    mock_get_client.return_value.is_local_session.return_value = True
    mock_get_client.return_value.select_paths.return_value = [
        "/trace/b.xplane.pb",
        "/trace/a.xplane.pb",
    ]
    self.enter_context(
        mock.patch.object(
            hlo_tools,
            "fetch_debug_info",
            autospec=True,
            side_effect=FileNotFoundError("No HLO proto found."),
        )
    )
    self.mock_load = self.enter_context(
        mock.patch.object(collective_skew_xspace, "load_traces", autospec=True)
    )

  def test_get_collective_stats(self):
    self.mock_load.return_value = [_two_rank_trace()]

    result = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace")
    )

    self.mock_load.assert_called_once_with(
        ["/trace/a.xplane.pb", "/trace/b.xplane.pb"], [], []
    )
    self.assertEqual(result["n_ranks"], 2)
    self.assertEqual(result["top_by_start_skew"], "all-gather-done.2")
    self.assertEqual(result["straggler_rank"], "/device:TPU:1")

  def test_get_collective_stats_unavailable(self):
    self.mock_load.return_value = []

    result = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace")
    )

    self.assertEqual(
        result,
        {
            "unavailable": (
                "fewer_than_two_ranks: 0 device plane(s) have collective events"
            )
        },
    )

  def test_rows_total_and_truncated_follow_the_rows(self):
    self.mock_load.return_value = [_two_rank_trace()]

    result = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace")
    )

    # Three rows are under the default limit.
    self.assertEqual(
        list(result)[:4], ["collectives", "rows_total", "truncated", "n_ranks"]
    )
    self.assertLen(result["collectives"], 3)
    self.assertEqual(result["rows_total"], 3)
    self.assertFalse(result["truncated"])

  def test_limit_cuts_rows_in_transfer_order(self):
    self.mock_load.return_value = [_two_rank_trace()]
    every = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace", limit=0)
    )

    result = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace", limit=1)
    )

    self.assertEqual(result["collectives"], every["collectives"][:1])
    self.assertEqual(result["rows_total"], 3)
    self.assertTrue(result["truncated"])
    self.assertFalse(every["truncated"])
    # The summary reads every row, so the limit does not change it.
    self.assertEqual(result["top_by_start_skew"], every["top_by_start_skew"])

  @parameterized.named_parameters(
      ("name_glob", "name:collective-permute.*", ["collective-permute.3"]),
      ("name_exact", "name=all-reduce.1", ["all-reduce.1"]),
      ("kind", "kind:all-gather", ["all-gather-done.2"]),
      ("and", "kind:all-* & name:*.1", ["all-reduce.1"]),
      ("miss", "name:no-such-collective", []),
  )
  def test_filter_keeps_matching_rows(self, text, names):
    self.mock_load.return_value = [_two_rank_trace()]

    result = json.loads(
        get_collective_stats_tool.get_collective_stats("/trace", filter=text)
    )

    self.assertEqual(
        [r["instruction_name"] for r in result["collectives"]], names
    )
    self.assertLen(names, result["rows_total"])
    self.assertFalse(result["truncated"])
    self.assertEqual(result["top_by_start_skew"], "all-gather-done.2")

  def test_filter_applies_before_the_limit(self):
    self.mock_load.return_value = [_two_rank_trace()]

    result = json.loads(
        get_collective_stats_tool.get_collective_stats(
            "/trace", limit=1, filter="kind:all-reduce"
        )
    )

    # all-reduce.1 is the second row, so a limit applied first would keep
    # no row.
    self.assertEqual(
        [r["instruction_name"] for r in result["collectives"]],
        ["all-reduce.1"],
    )
    self.assertEqual(result["rows_total"], 1)
    self.assertFalse(result["truncated"])

  @parameterized.named_parameters(
      (
          "unknown_key",
          "opcode:all-reduce",
          (
              "Invalid --filter expression 'opcode:all-reduce': unknown key"
              " 'opcode' at 'opcode:all-reduc'."
          ),
      ),
      (
          "no_separator",
          "all-reduce.1",
          (
              "Invalid --filter expression 'all-reduce.1': term 'all' has no"
              " ':' or '=' at 'all-reduce.1'."
          ),
      ),
      (
          "missing_term",
          "name:a&",
          "Invalid --filter expression 'name:a&': missing term at the end.",
      ),
      (
          "or",
          "name:a|b",
          "Invalid --filter expression 'name:a|b': unexpected '|' at '|b'.",
      ),
      (
          "leading_not",
          "!name:a",
          "Invalid --filter expression '!name:a': unexpected '!' at '!name:a'.",
      ),
      (
          "leading_paren",
          "(name:a)",
          (
              "Invalid --filter expression '(name:a)': unexpected '(' at"
              " '(name:a)'."
          ),
      ),
      (
          "spaced_or",
          "name:a | name:b",
          (
              "Invalid --filter expression 'name:a | name:b': unexpected '|'"
              " at '| name:b'."
          ),
      ),
      (
          "empty_value",
          "kind:",
          (
              "Invalid --filter expression 'kind:': empty value for key 'kind'"
              " at 'kind:'."
          ),
      ),
  )
  def test_bad_filter_raises(self, text, message):
    with self.assertRaises(ValueError) as e:
      get_collective_stats_tool.get_collective_stats("/trace", filter=text)

    self.assertStartsWith(str(e.exception), message)
    self.mock_load.assert_not_called()

  @parameterized.named_parameters(("negative", -1), ("text", "all"))
  def test_bad_limit_raises(self, limit):
    with self.assertRaisesRegex(ValueError, "Invalid value for --limit"):
      get_collective_stats_tool.get_collective_stats("/trace", limit=limit)

    self.mock_load.assert_not_called()


class SelectRowsTest(parameterized.TestCase):

  # The reference skew rows test checks the same table, so both
  # implementations match a name the same way.
  @parameterized.parameters(
      ("all-reduce.3?", "all-reduce.39", True),
      ("all-reduce.3?", "all-reduceX39", False),
      ("a(b*", "a(bc)", True),
      ("x+y*", "x+yz", True),
      ("x+y*", "xxyz", False),
      ("$*", "$1", True),
      ("[ab]*", "[ab]c", True),
      ("[ab]*", "ac", False),
      ("*.^*", "a.^b", True),
      ("a\\*", "a\\bc", True),
      ("*", "", True),
      ("?", "", False),
      ("*a*a*a*a*a*a*a*a*a*a*b", "a" * 5000, False),
  )
  def test_glob_treats_other_characters_as_literals(self, pattern, text, want):
    rows = [{"instruction_name": text}]

    selected = collective_skew.select_rows(
        {"collectives": rows}, 0, [("name", pattern)]
    )

    self.assertEqual(selected["rows_total"], int(want))

  def test_default_limit_keeps_the_first_rows(self):
    rows = [{"instruction_name": f"all-reduce.{i}"} for i in range(12)]
    result = {"collectives": rows, "n_ranks": 2}

    selected = collective_skew.select_rows(result)

    self.assertEqual(selected["collectives"], rows[:10])
    self.assertEqual(selected["rows_total"], 12)
    self.assertTrue(selected["truncated"])
    self.assertEqual(selected["n_ranks"], 2)
    # The input does not change.
    self.assertLen(result["collectives"], 12)

  def test_unavailable_result_does_not_change(self):
    result = {"unavailable": "fewer_than_two_ranks"}

    self.assertEqual(collective_skew.select_rows(result, 1), result)


class LocalSessionToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )
    self.mock_fetch_debug_info = self.enter_context(
        mock.patch.object(
            hlo_tools,
            "fetch_debug_info",
            autospec=True,
            side_effect=FileNotFoundError("No HLO proto found."),
        )
    )
    files = {
        "host-a.xplane.pb": _tpu_file("1000"),
        "host-b.xplane.pb": _tpu_file("1000"),
    }
    self.enter_context(
        mock.patch.object(
            collective_skew_xspace.profiler.ProfileData,
            "from_file",
            autospec=True,
            side_effect=lambda path: files[os.path.basename(path)],
        )
    )
    self.home = self.create_tempdir()
    run_dir = self.home.mkdir("run")
    for name in files:
      run_dir.create_file(name)

  @parameterized.named_parameters(
      ("absolute_path", False),
      ("home_relative_path", True),
  )
  def test_local_multi_host_dir_keeps_hosts_apart(self, home_relative):
    if home_relative:
      self.enter_context(
          mock.patch.dict(os.environ, {"HOME": self.home.full_path})
      )
      session_id = "~/run"
    else:
      session_id = os.path.join(self.home.full_path, "run")

    result = json.loads(
        get_collective_stats_tool.get_collective_stats(session_id)
    )

    self.assertCountEqual(
        result["per_rank"], ["host-a//device:TPU:0", "host-b//device:TPU:0"]
    )
    self.assertEqual(result["n_ranks"], 2)
    self.assertIn("collectives[].bytes", result["meta"]["null_reasons"])

  def test_local_session_pads_missing_program_ids(self):
    protos = [_hlo_proto(_fake_inst(i, "p", "parameter")) for i in (1, 2)]
    self.mock_fetch_debug_info.side_effect = None
    self.mock_fetch_debug_info.return_value = types.SimpleNamespace(
        hlo_proto=protos, program_id=[7]
    )
    mock_load = self.enter_context(
        mock.patch.object(
            collective_skew_xspace,
            "load_traces",
            autospec=True,
            return_value=[],
        )
    )

    get_collective_stats_tool.get_collective_stats(
        os.path.join(self.home.full_path, "run")
    )

    (_, hlo_protos, program_ids), _ = mock_load.call_args
    self.assertEqual(hlo_protos, protos)
    # The second proto has no program id, so it gets None.
    self.assertEqual(program_ids, [7, None])


if __name__ == "__main__":
  absltest.main()
