"""Unit tests for roofline impact, shape cost, and GPU HLO cost helpers."""

from collections.abc import Iterator, Sequence
import dataclasses
import gc
import json
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import roofline_gpu_bytes
from xprof.cli.internal import roofline_gpu_cost
from xprof.cli.internal import roofline_impact
from xprof.cli.internal import roofline_impact_loader
from xprof.cli.internal import roofline_impact_types as rit
from xprof.cli.internal import roofline_shape_cost
from xprof.cli.internal.oss import xplane_proto
from xprof.protobuf import op_metrics_pb2

_MS_PS = 1_000_000_000
_US_PS = 1_000_000
_SAMPLE_CATEGORIES = (
    "matmul",
    "attention",
    "elementwise",
    "copy",
    "collective",
    "other",
)
_BF16 = 16
_F32 = 11
_S32 = 4
_TUPLE_DTYPE_ID = 13


def _tpu_device(
    *, peak_tflops: float = 100.0, peak_hbm_gbps: float = 1000.0
) -> rit.ImpactDeviceSummary:
  return rit.resolve_device([
      rit.PlanePeakInput(
          is_gpu=False,
          device_type="TPU v6e",
          peak_tflops=peak_tflops,
          peak_hbm_gbps=peak_hbm_gbps,
      )
  ])


def _event(
    *,
    name: str = "fusion.1",
    op_key: str | None = None,
    category: str = "matmul",
    opcode: str = "fusion",
    hlo_category: str = "",
    is_custom_call: bool = False,
    inst_text: str | None = None,
    program_id: str | None = "7",
    program: str = "jit_step",
    is_gpu: bool = False,
    duration_ps: int = _MS_PS,
    self_time_ps: int | None = None,
    is_container: bool = False,
    flops: int = 0,
    bytes_accessed: int = 0,
    hbm_breakdown_bytes: int | None = None,
) -> rit.ClassifiedOpEvent:
  return rit.ClassifiedOpEvent(
      program_id=program_id,
      program=program,
      inst_name=name,
      op_key=name if op_key is None else op_key,
      category=category,
      opcode=opcode,
      hlo_category=hlo_category,
      is_custom_call=is_custom_call,
      inst_text=name if inst_text is None else inst_text,
      is_gpu=is_gpu,
      duration_ps=duration_ps,
      self_time_ps=duration_ps if self_time_ps is None else self_time_ps,
      is_container=is_container,
      flops=flops,
      bytes_accessed=bytes_accessed,
      hbm_breakdown_bytes=hbm_breakdown_bytes,
  )


def _breakdown_bytes(entries: Sequence[tuple[int, int]]) -> bytes:
  proto = op_metrics_pb2.MemoryAccessBreakdown()
  for space, count in entries:
    item = proto.memory_accessed.add()
    item.memory_space = space
    item.bytes_accessed = count
  return proto.SerializeToString()


def _set_array_shape(
    shape: Any,
    element_type: int,
    dims: Sequence[int],
    *,
    with_layout: bool = True,
    minor_to_major: Sequence[int] | None = None,
) -> None:
  shape.element_type = element_type
  shape.dimensions.extend(dims)
  if with_layout:
    order = (
        list(reversed(range(len(dims))))
        if minor_to_major is None
        else list(minor_to_major)
    )
    shape.layout.SetInParent()
    shape.layout.minor_to_major.extend(order)


def _add_inst(
    comp: Any,
    *,
    inst_id: int,
    name: str,
    opcode: str,
    element_type: int,
    dims: Sequence[int],
    operands: Sequence[int] = (),
    with_layout: bool = True,
    minor_to_major: Sequence[int] | None = None,
) -> Any:
  inst = comp.instructions.add()
  inst.id = inst_id
  inst.name = name
  inst.opcode = opcode
  inst.operand_ids.extend(operands)
  _set_array_shape(
      inst.shape,
      element_type,
      dims,
      with_layout=with_layout,
      minor_to_major=minor_to_major,
  )
  return inst


def _add_fused_slice(mod: Any) -> None:
  # Fused computation: negate p0, then slice half (f32: 3 FLOP/elem).
  fused = mod.computations.add()
  fused.id = 2
  fused.name = "fused_slice"
  fp0 = _add_inst(
      fused,
      inst_id=10,
      name="fp0",
      opcode="parameter",
      element_type=_F32,
      dims=(8,),
  )
  fp0.parameter_number = 0
  _add_inst(
      fused,
      inst_id=11,
      name="neg",
      opcode="negate",
      element_type=_F32,
      dims=(8,),
      operands=(10,),
  )
  _add_inst(
      fused,
      inst_id=12,
      name="sl",
      opcode="slice",
      element_type=_F32,
      dims=(4,),
      operands=(11,),
  )
  fused.root_id = 12


def _add_f32_reducer(mod: Any) -> None:
  reducer = mod.computations.add()
  reducer.id = 3
  reducer.name = "add_f32"
  _add_inst(
      reducer,
      inst_id=20,
      name="r0",
      opcode="parameter",
      element_type=_F32,
      dims=(),
  )
  _add_inst(
      reducer,
      inst_id=21,
      name="r1",
      opcode="parameter",
      element_type=_F32,
      dims=(),
  )
  _add_inst(
      reducer,
      inst_id=22,
      name="add",
      opcode="add",
      element_type=_F32,
      dims=(),
      operands=(20, 21),
  )
  reducer.root_id = 22


def _add_cublas_gemm(entry: Any) -> None:
  gemm = entry.instructions.add()
  gemm.id = 4
  gemm.name = "gemm.1"
  gemm.opcode = "custom-call"
  gemm.custom_call_target = "__cublas$lt$matmul"
  gemm.operand_ids.extend((1, 2))
  gemm.shape.element_type = _TUPLE_DTYPE_ID
  _set_array_shape(gemm.shape.tuple_shapes.add(), _F32, (4, 16))
  _set_array_shape(gemm.shape.tuple_shapes.add(), _S32, (1024,))
  gemm.backend_config = json.dumps({
      "gemm_backend_config": {
          "dot_dimension_numbers": {"lhs_contracting_dimensions": [1]}
      }
  }).encode("utf-8")


def _add_padded_conv(entry: Any) -> None:
  # 1D padded conv: in [1, 3, 1], kernel [3, 1, 1], out [1, 3, 1], pad 1/1.
  # Real taps: o=0 -> 2, o=1 -> 3, o=2 -> 2, so 7 taps and 14 FLOPs.
  _add_inst(
      entry,
      inst_id=9,
      name="cin",
      opcode="parameter",
      element_type=_F32,
      dims=(1, 3, 1),
  )
  _add_inst(
      entry,
      inst_id=13,
      name="ck",
      opcode="parameter",
      element_type=_F32,
      dims=(3, 1, 1),
  )
  conv = _add_inst(
      entry,
      inst_id=14,
      name="conv.1",
      opcode="convolution",
      element_type=_F32,
      dims=(1, 3, 1),
      operands=(9, 13),
  )
  dnums = conv.convolution_dimension_numbers
  dnums.input_spatial_dimensions.append(1)
  dnums.output_spatial_dimensions.append(1)
  dnums.kernel_spatial_dimensions.append(0)
  dnums.kernel_input_feature_dimension = 1
  dnums.kernel_output_feature_dimension = 2
  wdim = conv.window.dimensions.add()
  wdim.size = 3
  wdim.stride = 1
  wdim.padding_low = 1
  wdim.padding_high = 1


def _build_gpu_hlo_proto() -> tuple[Any, dict[int, Any], dict[str, Any]]:
  proto = hlo_op_loader.hlo_proto_class()()
  mod = proto.hlo_module
  mod.name = "jit_gpu"
  mod.entry_computation_id = 1
  _add_fused_slice(mod)
  _add_f32_reducer(mod)

  entry = mod.computations.add()
  entry.id = 1
  entry.name = "main"
  _add_inst(
      entry,
      inst_id=1,
      name="a",
      opcode="parameter",
      element_type=_BF16,
      dims=(4, 8),
  )
  _add_inst(
      entry,
      inst_id=2,
      name="b",
      opcode="parameter",
      element_type=_BF16,
      dims=(8, 16),
  )
  dot = _add_inst(
      entry,
      inst_id=3,
      name="dot.1",
      opcode="dot",
      element_type=_F32,
      dims=(4, 16),
      operands=(1, 2),
  )
  dot.dot_dimension_numbers.lhs_contracting_dimensions.append(1)
  _add_cublas_gemm(entry)
  _add_inst(
      entry,
      inst_id=5,
      name="v",
      opcode="parameter",
      element_type=_F32,
      dims=(8,),
  )
  fus = _add_inst(
      entry,
      inst_id=6,
      name="fusion.1",
      opcode="fusion",
      element_type=_F32,
      dims=(4,),
      operands=(5,),
  )
  fus.fusion_kind = "kLoop"
  fus.called_computation_ids.append(2)
  _add_inst(
      entry,
      inst_id=7,
      name="init",
      opcode="constant",
      element_type=_F32,
      dims=(),
  )
  red = _add_inst(
      entry,
      inst_id=8,
      name="reduce.1",
      opcode="reduce",
      element_type=_F32,
      dims=(),
      operands=(5, 7),
  )
  red.called_computation_ids.append(3)
  _add_padded_conv(entry)
  entry.root_id = 3
  comps = {comp.id: comp for comp in mod.computations}
  by_name = {inst.name: inst for inst in entry.instructions}
  return proto, comps, by_name


class RooflineImpactTest(parameterized.TestCase):

  def _require_float(self, value: float | None) -> float:
    if value is None:
      self.fail("Expected a float value, got None.")
    return value

  @parameterized.named_parameters(
      dict(
          testcase_name="below_peak_0_6",
          flops=60_000_000_000,
          expected_eff=0.6,
          expected_band=(0.3, 0.35, 0.4),
      ),
      dict(
          testcase_name="slightly_above_1_05",
          flops=105_000_000_000,
          expected_eff=1.05,
          expected_band=(0.0, 0.0, 0.0),
      ),
      dict(
          testcase_name="exact_boundary_1_10",
          flops=110_000_000_000,
          expected_eff=1.10,
          expected_band=(0.0, 0.0, 0.0),
      ),
  )
  def test_quantified_efficiency_boundary(
      self,
      flops: int,
      expected_eff: float,
      expected_band: tuple[float, float, float],
  ):
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=[_event(flops=flops)],
        categories=_SAMPLE_CATEGORIES,
    )
    row = result["ops"][0]
    self.assertEqual("quantified", row["estimate_method"])
    self.assertIsNone(row["anomaly"])
    self.assertIsNone(row["unmodeled_reason"])
    exp_low, exp_mid, exp_high = expected_band
    self.assertAlmostEqual(
        expected_eff, self._require_float(row["efficiency"]), places=12
    )
    self.assertAlmostEqual(exp_low, row["impact_ms_low"], places=12)
    self.assertAlmostEqual(exp_mid, row["impact_ms_mid"], places=12)
    self.assertAlmostEqual(exp_high, row["impact_ms_high"], places=12)
    self.assertFalse(result["has_above_peak"])
    self.assertEqual(0, result["anomaly_count"])

  def test_strictly_above_peak_1_11_is_anomaly(self):
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=[
            _event(
                name="fast.1",
                flops=111_000_000_000,
                bytes_accessed=500_000_000,
                hbm_breakdown_bytes=200_000_000,
            )
        ],
        categories=_SAMPLE_CATEGORIES,
    )
    row = result["ops"][0]
    self.assertEqual("above_peak", row["anomaly"])
    self.assertEqual("heuristic", row["estimate_method"])
    self.assertEqual("above_peak_anomaly", row["unmodeled_reason"])
    self.assertAlmostEqual(
        1.11, self._require_float(row["efficiency"]), places=12
    )
    self.assertAlmostEqual(
        111.0, self._require_float(row["achieved_tflops"]), places=12
    )
    self.assertAlmostEqual(
        200.0, self._require_float(row["achieved_hbm_gbps"]), places=12
    )
    self.assertAlmostEqual(
        1.11, self._require_float(row["roofline_time_ms"]), places=12
    )
    self.assertAlmostEqual(0.15, row["impact_ms_low"], places=12)
    self.assertAlmostEqual(0.30, row["impact_ms_mid"], places=12)
    self.assertAlmostEqual(0.45, row["impact_ms_high"], places=12)
    self.assertTrue(result["has_above_peak"])
    self.assertEqual("fast.1", result["top_anomaly"])
    self.assertEqual(1, result["totals"]["evaluated_op_count"])
    self.assertIsNone(result["totals"]["pct_roofline"])
    self.assertEqual(
        {"totals.pct_roofline": rit.NO_QUANTIFIED_REASON},
        result.get("meta", {}).get("null_reasons"),
    )

  def test_hbm_only_breakdown_and_zero_vs_missing_denominator(self):
    # Peak is 100 TFLOP/s and 1000 GB/s. Each op runs 1 ms.
    # op_a: 400 MB HBM (400 GB/s). op_b: 0 B HBM from breakdown (included in
    # denominator -> 400 MB / 2 ms = 200 GB/s). op_c: huge raw bytes with no
    # breakdown (excluded from denominator and never divided by HBM peak).
    events = [
        _event(
            name="op_a",
            flops=50_000_000_000,
            bytes_accessed=9_000_000_000,
            hbm_breakdown_bytes=400_000_000,
        ),
        _event(
            name="op_b",
            flops=50_000_000_000,
            bytes_accessed=9_000_000_000,
            hbm_breakdown_bytes=0,
        ),
        _event(
            name="op_c",
            flops=50_000_000_000,
            bytes_accessed=9_000_000_000,
            hbm_breakdown_bytes=None,
        ),
    ]
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(), events=events, categories=_SAMPLE_CATEGORIES
    )
    by_name = {row["instruction_name"]: row for row in result["ops"]}
    self.assertEqual(0, by_name["op_b"]["hbm_bytes"])
    self.assertEqual("hbm_breakdown", by_name["op_b"]["bytes_source"])
    self.assertIsNone(by_name["op_c"]["hbm_bytes"])
    self.assertEqual("none", by_name["op_c"]["bytes_source"])
    self.assertAlmostEqual(
        0.5, self._require_float(by_name["op_c"]["efficiency"]), places=12
    )
    self.assertEqual(0, result["anomaly_count"])
    cat = result["categories"]["matmul"]
    self.assertAlmostEqual(
        200.0, self._require_float(cat["achieved_hbm_gbps"]), places=12
    )
    self.assertAlmostEqual(
        50.0, self._require_float(cat["achieved_tflops"]), places=12
    )
    self.assertAlmostEqual(
        50.0, self._require_float(cat["pct_roofline"]), places=12
    )

  def test_partial_missing_breakdown_drops_hbm_bytes(self):
    events = [
        _event(name="mix", bytes_accessed=100, hbm_breakdown_bytes=100),
        _event(name="mix", bytes_accessed=100, hbm_breakdown_bytes=None),
    ]
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(), events=events, categories=_SAMPLE_CATEGORIES
    )
    row = result["ops"][0]
    self.assertIsNone(row["hbm_bytes"])
    self.assertEqual("none", row["bytes_source"])
    self.assertEqual("no_cost_data", row["unmodeled_reason"])

  @parameterized.named_parameters(
      dict(
          testcase_name="copy_start_launch_only_680x",
          name="copy-start.42",
          opcode="copy-start",
      ),
      dict(
          testcase_name="copy_done_wait_only_680x",
          name="copy-done.42",
          opcode="copy-done",
      ),
      dict(
          testcase_name="copy_start_by_opcode_only",
          name="dma_launch.1",
          opcode="copy-start",
      ),
      dict(
          testcase_name="copy_done_by_opcode_only",
          name="dma_finish.1",
          opcode="copy-done",
      ),
  )
  def test_copy_start_and_copy_done_excluded_as_async_not_above_peak(
      self, name: str, opcode: str
  ):
    # 1 us duration, 680 MB HBM at 1000 GB/s would be 680x (68,000%) peak.
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=[
            _event(
                name=name,
                category="copy",
                opcode=opcode,
                duration_ps=_US_PS,
                bytes_accessed=680_000_000,
                hbm_breakdown_bytes=680_000_000,
            )
        ],
        categories=_SAMPLE_CATEGORIES,
    )
    row = result["ops"][0]
    self.assertEqual("async_phase", row["unmodeled_reason"])
    self.assertEqual("heuristic", row["estimate_method"])
    self.assertIsNone(row["anomaly"])
    self.assertIsNone(row["efficiency"])
    self.assertIsNone(row["flops"])
    self.assertIsNone(row["hbm_bytes"])
    self.assertEqual("none", row["bytes_source"])
    self.assertEqual(0, result["anomaly_count"])
    self.assertEqual(1, result["async_phase_excluded_count"])
    self.assertIsNone(result["has_above_peak"])

  def test_update_name_guard_and_evaluation_order(self):
    events = [
        _event(
            name="cache-update.3",
            category="elementwise",
            opcode="fusion",
            hlo_category="loop fusion",
            flops=50_000_000_000,
        ),
        _event(
            name="all-reduce-start.1",
            category="collective",
            opcode="all-reduce-start",
            flops=50_000_000_000,
        ),
        _event(
            name="async-update.2",
            category="copy",
            opcode="",
            hlo_category="async-update",
            flops=50_000_000_000,
        ),
    ]
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(), events=events, categories=_SAMPLE_CATEGORIES
    )
    by_name = {row["instruction_name"]: row for row in result["ops"]}
    self.assertEqual("quantified", by_name["cache-update.3"]["estimate_method"])
    self.assertEqual(
        "collective_not_hbm_modeled",
        by_name["all-reduce-start.1"]["unmodeled_reason"],
    )
    self.assertIsNone(by_name["all-reduce-start.1"]["flops"])
    self.assertEqual(
        "async_phase", by_name["async-update.2"]["unmodeled_reason"]
    )
    self.assertEqual("async-update", by_name["async-update.2"]["opcode"])

  def test_no_device_peaks_and_no_cost_data_keep_resolved_cost(self):
    no_peaks = _tpu_device(peak_tflops=0.0, peak_hbm_gbps=0.0)
    res = roofline_impact.compute_roofline_impact(
        device=no_peaks,
        events=[
            _event(
                name="dot.1",
                flops=1000,
                bytes_accessed=500,
                hbm_breakdown_bytes=250,
            )
        ],
        categories=_SAMPLE_CATEGORIES,
    )
    row = res["ops"][0]
    self.assertEqual("no_device_peaks", row["unmodeled_reason"])
    self.assertEqual(1000, row["flops"])
    self.assertEqual(250, row["hbm_bytes"])
    self.assertEqual(
        rit.NO_PEAKS_REASON,
        res.get("meta", {}).get("null_reasons", {}).get("device.peak_tflops"),
    )
    zero_hbm = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=[
            _event(name="vmem.1", bytes_accessed=500, hbm_breakdown_bytes=0)
        ],
        categories=_SAMPLE_CATEGORIES,
    )
    self.assertEqual("no_cost_data", zero_hbm["ops"][0]["unmodeled_reason"])
    self.assertEqual(0, zero_hbm["ops"][0]["hbm_bytes"])
    self.assertEqual("hbm_breakdown", zero_hbm["ops"][0]["bytes_source"])

  def test_raw_flops_no_self_time_floor_three_anomalies(self):
    # Peak 100 TFLOP/s = 1e11 FLOP/ms = 1e8 FLOP/us.
    events = [
        _event(
            name="custom-call.implausible",
            duration_ps=_MS_PS,
            flops=60_000_000_000_000,  # 600.0x
        ),
        _event(
            name="fusion.floor",
            duration_ps=2 * _US_PS,  # below 10 us, still flagged
            flops=3_000_000_000,  # 15.0x
        ),
        _event(
            name="convolution.int8",
            duration_ps=_MS_PS,
            flops=390_000_000_000,  # 3.9x
        ),
        _event(
            name="fusion.ok",
            duration_ps=_MS_PS,
            flops=50_000_000_000,  # 0.5x
        ),
    ]
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(), events=events, categories=_SAMPLE_CATEGORIES
    )
    self.assertEqual(3, result["anomaly_count"])
    self.assertFalse(result["anomalies_truncated"])
    self.assertSequenceEqual(
        ["custom-call.implausible", "fusion.floor", "convolution.int8"],
        [row["instruction_name"] for row in result["anomalies"]],
    )
    self.assertAlmostEqual(
        600.0, self._require_float(result["top_anomaly_efficiency"]), places=9
    )
    self.assertAlmostEqual(
        15.0,
        self._require_float(result["anomalies"][1]["efficiency"]),
        places=9,
    )
    self.assertAlmostEqual(
        3.9,
        self._require_float(result["anomalies"][2]["efficiency"]),
        places=9,
    )
    self.assertNotIn("meta", result)

  def test_containers_and_non_positive_durations(self):
    spans = [(10, 100), (20, 200), (30, 10), (300, 10), (400, 10), (400, 10)]
    opcodes = ["fusion", "fusion", "fusion", "conditional", "copy", "copy"]
    flags = rit.compute_container_flags(spans, opcodes)
    self.assertSequenceEqual([True, True, False, True, True, False], flags)
    with self.assertRaisesRegex(ValueError, "does not match"):
      rit.compute_container_flags([(0, 10)], [])

    events = [
        _event(
            name="while.1",
            category="other",
            opcode="while",
            duration_ps=10 * _MS_PS,
            self_time_ps=_MS_PS,
            is_container=True,
            flops=999_000_000_000,
        ),
        _event(name="zero.1", duration_ps=0, self_time_ps=0, flops=100),
        _event(name="neg.1", duration_ps=-5, self_time_ps=10, flops=100),
        _event(name="covered.1", duration_ps=_MS_PS, self_time_ps=0),
    ]
    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(), events=events, categories=_SAMPLE_CATEGORIES
    )
    self.assertLen(result["ops"], 1)
    row = result["ops"][0]
    self.assertEqual(1, row["count"])
    self.assertEqual(0, row["leaf_count"])
    self.assertIsNone(row["flops"])
    self.assertEqual("no_cost_data", row["unmodeled_reason"])

  def test_ops_and_anomalies_capped_at_50_and_tie_break(self):
    def make_events(count: int) -> list[rit.ClassifiedOpEvent]:
      return [
          _event(
              name=f"anom_{i:02d}",
              program_id=str(i % 2),
              flops=(200 + i) * 1_000_000_000,
          )
          for i in range(count)
      ]

    exact = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=make_events(50),
        categories=_SAMPLE_CATEGORIES,
    )
    self.assertLen(exact["ops"], 50)
    self.assertFalse(exact["ops_truncated"])
    self.assertLen(exact["anomalies"], 50)
    self.assertFalse(exact["anomalies_truncated"])
    self.assertEqual(50, exact["anomaly_count"])

    result = roofline_impact.compute_roofline_impact(
        device=_tpu_device(),
        events=make_events(60),
        categories=_SAMPLE_CATEGORIES,
    )
    self.assertLen(result["ops"], 50)
    self.assertTrue(result["ops_truncated"])
    self.assertLen(result["anomalies"], 50)
    self.assertTrue(result["anomalies_truncated"])
    self.assertEqual(60, result["anomaly_count"])
    self.assertEqual(60, result["totals"]["anomaly_count"])
    self.assertEqual("anom_59", result["anomalies"][0]["instruction_name"])
    self.assertEqual("anom_10", result["anomalies"][-1]["instruction_name"])
    self.assertEqual("anom_59", result["top_anomaly"])
    # All 60 share the same 1 ms heuristic band, so ops sort by name asc.
    self.assertEqual("anom_00", result["ops"][0]["instruction_name"])

  @parameterized.named_parameters(
      dict(
          testcase_name="a100_alias",
          device_type=" NVIDIA A100-SXM4-40GB ",
          expected_tflops=312.0,
          expected_hbm=1555.0,
      ),
      dict(
          testcase_name="h100_alias",
          device_type="NVIDIA H100 80GB HBM3",
          expected_tflops=989.4,
          expected_hbm=3350.0,
      ),
      dict(
          testcase_name="gb300_alias",
          device_type="gb300",
          expected_tflops=2500.0,
          expected_hbm=8000.0,
      ),
  )
  def test_gpu_public_spec_peaks(
      self, device_type: str, expected_tflops: float, expected_hbm: float
  ):
    device = rit.resolve_device(
        [rit.PlanePeakInput(is_gpu=True, device_type=device_type)]
    )
    self.assertEqual("gpu", device["platform"])
    self.assertEqual("device_specs_bf16", device["peak_source"])
    self.assertAlmostEqual(
        expected_tflops, self._require_float(device["peak_tflops"])
    )
    self.assertAlmostEqual(
        expected_hbm, self._require_float(device["peak_hbm_gbps"])
    )
    self.assertAlmostEqual(
        expected_tflops * 1000.0 / expected_hbm,
        self._require_float(device["critical_intensity"]),
    )

  def test_device_resolution_empty_ambiguous_and_unknown(self):
    empty = rit.resolve_device([])
    self.assertEqual("none", empty["platform"])
    self.assertEqual("none", empty["peak_source"])
    ambiguous = rit.resolve_device([
        rit.PlanePeakInput(is_gpu=True, device_type="NVIDIA A100-SXM4-40GB"),
        rit.PlanePeakInput(is_gpu=True, device_type="NVIDIA GB300"),
    ])
    self.assertIsNone(ambiguous["device_type"])
    self.assertIsNone(ambiguous["peak_tflops"])
    unknown = rit.resolve_device(
        [rit.PlanePeakInput(is_gpu=True, device_type="NVIDIA T4")]
    )
    self.assertEqual("NVIDIA T4", unknown["device_type"])
    self.assertIsNone(unknown["peak_tflops"])

  def test_decode_hbm_breakdown_and_packed_bytes(self):
    self.assertIsNone(roofline_shape_cost.decode_hbm_breakdown_bytes(b""))
    self.assertIsNone(
        roofline_shape_cost.decode_hbm_breakdown_bytes(b"\xff\xff")
    )
    self.assertEqual(
        0,
        roofline_shape_cost.decode_hbm_breakdown_bytes(
            _breakdown_bytes([(2, 4096)])
        ),
    )
    self.assertEqual(
        300,
        roofline_shape_cost.decode_hbm_breakdown_bytes(
            _breakdown_bytes([(1, 100), (2, 9999), (1, 200)])
        ),
    )
    self.assertEqual(8, roofline_shape_cost.packed_tensor_bytes("f6e3m2fn", 8))
    self.assertEqual(4, roofline_shape_cost.packed_tensor_bytes("f4e2m1fn", 8))
    self.assertIsNone(roofline_shape_cost.packed_tensor_bytes("mystery8", 8))

  def test_shape_costs_from_text(self):
    mha_text = (
        "%flash_attention.1 = bf16[2,4,8,16]{3,2,1,0} custom-call("
        "bf16[2,4,8,16] %q, bf16[2,4,8,16] %k, bf16[2,4,8,16] %v)"
    )
    self.assertTrue(
        roofline_shape_cost.has_shape_derived_custom_call_cost(
            mha_text, is_custom_call=True
        )
    )
    self.assertEqual(
        (None, None),
        roofline_shape_cost.derive_tpu_shape_cost(inst_text=mha_text),
    )
    dot_text = (
        "%d = mystery[4,8] dot(bf16[4,16] %a, bf16[16,8] %b),"
        " lhs_contracting_dims={1}"
    )
    self.assertEqual(
        (2 * 4 * 8 * 16, None),
        roofline_shape_cost.derive_tpu_shape_cost(inst_text=dot_text),
    )
    cc_text = "%cc = bf16[2,4,8] custom-call(bf16[2,4,16] %a, bf16[2,16,8] %b)"
    self.assertEqual(
        (2 * 2 * 4 * 8 * 16, (2 * 4 * 16 + 2 * 16 * 8 + 2 * 4 * 8) * 2),
        roofline_shape_cost.derive_tpu_shape_cost(inst_text=cc_text),
    )

  def test_xplane_ref_value_and_mha_breakdown_exclusion(self):
    plane = xplane_proto.xspace_class()().planes.add()
    plane.stat_metadata[1].id = 1
    plane.stat_metadata[1].name = "gpu_device_name"
    plane.stat_metadata[2].id = 2
    plane.stat_metadata[2].name = "NVIDIA A100-SXM4-40GB"
    plane.stat_metadata[3].id = 3
    plane.stat_metadata[3].name = "memory_access_breakdown"
    plane.stat_metadata[4].id = 4
    plane.stat_metadata[4].name = "hlo_category"
    stat = plane.stats.add()
    stat.metadata_id = 1
    stat.ref_value = 2
    peak_in = rit.plane_peak_input_from_xplane(plane, is_gpu=True)
    self.assertEqual("NVIDIA A100-SXM4-40GB", peak_in.device_type)

    mha_name = (
        "%flash_attention.1 = bf16[2,4,8,16] custom-call("
        "bf16[2,4,8,16] %q, bf16[2,4,8,16] %k, bf16[2,4,8,16] %v)"
    )
    self.assertIsNone(
        roofline_shape_cost.resolve_event_hbm_bytes(
            _breakdown_bytes([(1, 1024)]), mha_name, ""
        )
    )
    fus_name = "%fusion.1 = bf16[8] fusion(bf16[8] %p)"
    self.assertEqual(
        0,
        roofline_shape_cost.resolve_event_hbm_bytes(
            _breakdown_bytes([(2, 512)]), fus_name, "loop fusion"
        ),
    )
    self.assertIsNone(
        roofline_shape_cost.resolve_event_hbm_bytes(b"", fus_name, "")
    )
    self.assertIsNone(
        roofline_shape_cost.resolve_event_hbm_bytes("<4 bytes>", fus_name, "")
    )

  def test_gpu_hlo_flops(self):
    _, comps, by_name = _build_gpu_hlo_proto()
    by_id = {inst.id: inst for inst in by_name.values()}
    self.assertEqual(
        2 * 4 * 8 * 16,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["dot.1"], comps, by_id
        ),
    )
    self.assertEqual(
        2 * 4 * 8 * 16,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["gemm.1"], comps, by_id
        ),
    )
    # Slice reads 0.5 of neg (8 elems * 3 FLOP/elem * 0.5 = 12).
    self.assertEqual(
        12,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["fusion.1"], comps, by_id
        ),
    )
    self.assertEqual(
        (8 - 1) * 3,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["reduce.1"], comps, by_id
        ),
    )
    self.assertEqual(
        14,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["conv.1"], comps, by_id
        ),
    )

  def test_gpu_hlo_bytes_and_tpu_conv_proto(self):
    proto, _, by_name = _build_gpu_hlo_proto()
    by_id = {inst.id: inst for inst in by_name.values()}
    mb = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    expected_dot_bytes = 4 * 16 * 4 + 4 * 8 * 2 + 8 * 16 * 2
    self.assertEqual(expected_dot_bytes, mb[("main", "dot.1")])
    # cuBLASLt excludes the scratch tuple element 1.
    self.assertEqual(expected_dot_bytes, mb[("main", "gemm.1")])
    # Fusion writes 4 f32 (16 B) and reads 0.5 of 8 f32 (16 B) = 32 B.
    self.assertEqual(32, mb[("main", "fusion.1")])
    # Reduce: out 4 + in 32 + 1 * init 4 = 40 B.
    self.assertEqual(40, mb[("main", "reduce.1")])
    empty_module = hlo_op_loader.hlo_proto_class()().hlo_module
    self.assertEmpty(roofline_gpu_bytes.estimate_module_bytes(empty_module))
    # TPU shape cost from proto uses all taps (2 * 3 * 3 * 1 = 18).
    self.assertEqual(
        (18, (3 + 3 + 3) * 4),
        roofline_shape_cost.derive_tpu_shape_cost(
            inst_proto=by_name["conv.1"], comp_map=by_id
        ),
    )

  def test_gpu_hlo_fusion_root_id_unset_zero_and_missing(self):
    proto, comps, by_name = _build_gpu_hlo_proto()
    by_id = {inst.id: inst for inst in by_name.values()}
    fused = comps[2]
    # Unset root_id (0) with positive ids falls back to the last instruction.
    fused.ClearField("root_id")
    self.assertEqual(
        12,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["fusion.1"], comps, by_id
        ),
    )
    mb_unset = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    self.assertEqual(32, mb_unset[("main", "fusion.1")])

    # Valid root_id 0 wins even when instruction 0 is not the last instruction.
    fused.instructions[2].id = 0
    _add_inst(
        fused,
        inst_id=13,
        name="unused_neg",
        opcode="negate",
        element_type=_F32,
        dims=(8,),
        operands=(10,),
    )
    fused.root_id = 0
    self.assertEqual(
        12,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["fusion.1"], comps, by_id
        ),
    )
    mb_zero = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    self.assertEqual(32, mb_zero[("main", "fusion.1")])

    # A non-zero missing root_id stays unresolved instead of guessing the tail.
    fused.root_id = 999
    self.assertEqual(
        0,
        roofline_gpu_cost.estimate_instruction_flops(
            by_name["fusion.1"], comps, by_id
        ),
    )
    mb_missing = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    self.assertEqual(0, mb_missing[("main", "fusion.1")])
    empty_comp = hlo_op_loader.hlo_proto_class()().hlo_module.computations.add()
    self.assertIsNone(roofline_gpu_cost.resolve_root_id(empty_comp, {}))

  def test_gpu_hlo_legacy_cublas_gemm_requires_cost_estimate(self):
    proto, comps, by_name = _build_gpu_hlo_proto()
    by_id = {inst.id: inst for inst in by_name.values()}
    gemm = by_name["gemm.1"]
    gemm.custom_call_target = "__cublas$gemm"
    self.assertEqual(
        0, roofline_gpu_cost.estimate_instruction_flops(gemm, comps, by_id)
    )
    mb_default = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    self.assertEqual(0, mb_default[("main", "gemm.1")])

    gemm.backend_config = json.dumps(
        {"cost_estimate_json": {"flops": 2048, "bytes_accessed": 512}}
    ).encode("utf-8")
    self.assertEqual(
        2048, roofline_gpu_cost.estimate_instruction_flops(gemm, comps, by_id)
    )
    mb_override = roofline_gpu_bytes.estimate_module_bytes(proto.hlo_module)
    self.assertEqual(512, mb_override[("main", "gemm.1")])

  def test_gpu_hlo_fusion_tuple_param_uses_first_gte_and_fallback(self):
    # First GTE for index 0 is used (16 B), GTE for index 1 is unused (0 B),
    # and output is 16 B -> 32 B.
    mod = _build_tuple_param_fusion_module(
        first_gte_used=True, include_second_leaf_gte=True
    )
    self.assertEqual(
        32, roofline_gpu_bytes.estimate_module_bytes(mod)[("main", "tfus")]
    )
    # First GTE for index 0 is unused (0 B) and wins over the second used GTE.
    # Missing GTE for index 1 falls back to the 2-element tuple param (16 B
    # pointer table at util 1.0), plus 16 B output -> 32 B.
    mod_fallback = _build_tuple_param_fusion_module(
        first_gte_used=False, include_second_leaf_gte=False
    )
    self.assertEqual(
        32,
        roofline_gpu_bytes.estimate_module_bytes(mod_fallback)[
            ("main", "tfus")
        ],
    )
    # With an unused GTE for index 1 too, only the 16 B output counts.
    mod_first_unused = _build_tuple_param_fusion_module(
        first_gte_used=False, include_second_leaf_gte=True
    )
    self.assertEqual(
        16,
        roofline_gpu_bytes.estimate_module_bytes(mod_first_unused)[
            ("main", "tfus")
        ],
    )

  def test_gpu_hlo_end_to_end_impact(self):
    proto, comps, by_name = _build_gpu_hlo_proto()
    by_id = {inst.id: inst for inst in by_name.values()}
    expected_dot_bytes = 4 * 16 * 4 + 4 * 8 * 2 + 8 * 16 * 2

    def find_cost_entry(
        pid: str | None, program: str, inst_name: str
    ) -> rit.HloCostEntry | None:
      del pid, program
      if inst_name != "dot.1":
        return None
      return rit.HloCostEntry(
          module_key="jit_gpu(1)",
          comp_name="main",
          inst=by_name["dot.1"],
          by_id=by_id,
          comps=comps,
      )

    gpu_dev = rit.resolve_device(
        [rit.PlanePeakInput(is_gpu=True, device_type="NVIDIA A100-SXM4-40GB")]
    )
    result = roofline_impact.compute_roofline_impact(
        device=gpu_dev,
        events=[
            _event(name="dot.1", op_key="dot.1::k", is_gpu=True),
            _event(name="dot.1", op_key="dot.1::k", is_gpu=True),
        ],
        categories=_SAMPLE_CATEGORIES,
        lookup_hlo=find_cost_entry,
        hlo_protos={"jit_gpu(1)": proto},
    )
    row = result["ops"][0]
    self.assertEqual("dot.1::k", row["instruction_name"])
    self.assertEqual(2 * 2 * 4 * 8 * 16, row["flops"])
    self.assertEqual("gpu_hlo_cost", row["flops_source"])
    self.assertEqual(2 * expected_dot_bytes, row["hbm_bytes"])
    self.assertEqual("gpu_hlo_cost", row["bytes_source"])
    self.assertEqual("quantified", row["estimate_method"])

  def test_loader_drops_num_occurrences_and_keeps_data_not_set(self):
    space = _build_tpu_loader_xspace()
    result = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("host0.xplane.pb", space)]
    )
    self.assertEqual("tpu", result["device"]["platform"])
    self.assertLen(result["ops"], 1)
    row = result["ops"][0]
    self.assertEqual("fusion.1", row["instruction_name"])
    self.assertEqual(1, row["count"])
    self.assertEqual(1, row["leaf_count"])
    self.assertEqual(1.0, row["self_time_ms"])
    self.assertEqual(50_000_000_000, row["flops"])
    self.assertEqual("quantified", row["estimate_method"])
    self.assertFalse(result["has_above_peak"])

  def test_loader_ignores_no_module_and_empty_hlo_protos(self):
    space = _build_gpu_stream_xspace()
    populated, _, _ = _build_gpu_hlo_proto()
    empty = hlo_op_loader.hlo_proto_class()()
    empty.hlo_module.name = "jit_gpu"
    result = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("gpu0.xplane.pb", space)],
        hlo_protos={"NO_MODULE": populated, "jit_gpu(9)": empty},
    )
    self.assertEqual("gpu", result["device"]["platform"])
    self.assertEqual("device_specs_bf16", result["device"]["peak_source"])
    self.assertEqual(0, result["totals"]["evaluated_op_count"])
    self.assertIsNone(result["has_above_peak"])
    self.assertEqual(
        rit.NO_MODELED_REASON, result["meta"]["null_reasons"]["has_above_peak"]
    )

  def test_loader_gpu_virtual_stream_keeps_concurrent_kernels_flat(self):
    space = _build_gpu_stream_xspace()
    plane = space.planes[0]
    _add_stat_meta(plane, 4, "hlo_category")
    plane.event_metadata[12].id = 12
    plane.event_metadata[12].name = "while_kernel"
    while_event = plane.lines[0].events.add(
        metadata_id=12, offset_ps=12 * _MS_PS, duration_ps=2 * _MS_PS
    )
    while_event.stats.add(metadata_id=4, str_value="while")
    proto, _, _ = _build_gpu_hlo_proto()
    result = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("gpu0.xplane.pb", space)],
        hlo_protos={"jit_gpu(1)": proto},
    )
    by_name = {row["instruction_name"]: row for row in result["ops"]}
    self.assertEqual(10.0, by_name["dot.1"]["self_time_ms"])
    self.assertEqual(1, by_name["dot.1"]["leaf_count"])
    self.assertEqual(2 * 4 * 8 * 16, by_name["dot.1"]["flops"])
    self.assertEqual("quantified", by_name["dot.1"]["estimate_method"])
    self.assertEqual(3.0, by_name["fusion.1"]["self_time_ms"])
    self.assertEqual(1, by_name["fusion.1"]["leaf_count"])
    self.assertEqual(12, by_name["fusion.1"]["flops"])
    self.assertEqual("quantified", by_name["fusion.1"]["estimate_method"])
    self.assertEqual(2.0, by_name["while_kernel"]["self_time_ms"])
    self.assertEqual(0, by_name["while_kernel"]["leaf_count"])

  def test_loader_no_module_beside_real_hlo_and_gpu_anomaly(self):
    space = _build_gpu_stream_xspace()
    # Shrink dot.1 to 1 ps so its HLO cost exceeds A100 peak (above_peak).
    space.planes[0].lines[0].events[0].duration_ps = 1
    proto, _, _ = _build_gpu_hlo_proto()
    decoy, _, _ = _build_gpu_hlo_proto()
    for comp in decoy.hlo_module.computations:
      for inst in comp.instructions:
        if inst.name == "dot.1":
          inst.shape.dimensions[0] = 99
    result = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("gpu0.xplane.pb", space)],
        hlo_protos={"NO_MODULE": decoy, "jit_gpu(1)": proto},
    )
    self.assertEqual(2, result["totals"]["evaluated_op_count"])
    self.assertTrue(result["has_above_peak"])
    self.assertEqual(1, result["anomaly_count"])
    self.assertFalse(result["anomalies_truncated"])
    self.assertEqual("dot.1", result["top_anomaly"])
    self.assertEqual(2 * 4 * 8 * 16, result["anomalies"][0]["flops"])
    self.assertGreater(
        self._require_float(result["top_anomaly_efficiency"]), 1.10
    )
    self.assertEqual(
        "above_peak_anomaly", result["anomalies"][0]["unmodeled_reason"]
    )

  def test_loader_missing_peaks_on_tpu_and_unknown_gpu(self):
    tpu_space = _build_tpu_loader_xspace()
    del tpu_space.planes[0].stats[:]
    tpu_res = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("host0.xplane.pb", tpu_space)]
    )
    self.assertEqual("none", tpu_res["device"]["peak_source"])
    self.assertEqual("no_device_peaks", tpu_res["ops"][0]["unmodeled_reason"])
    self.assertEqual(
        rit.NO_PEAKS_REASON,
        tpu_res["meta"]["null_reasons"]["device.peak_tflops"],
    )

    gpu_space = _build_gpu_stream_xspace()
    gpu_space.planes[0].stats[0].str_value = "NVIDIA T4"
    gpu_res = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("gpu0.xplane.pb", gpu_space)]
    )
    self.assertEqual("none", gpu_res["device"]["peak_source"])
    self.assertEqual("no_device_peaks", gpu_res["ops"][0]["unmodeled_reason"])
    self.assertIsNone(gpu_res["has_above_peak"])

  def test_loader_reads_per_event_hbm_and_isolates_duplicate_names(self):
    space = _build_tpu_hbm_stats_xspace()
    result = roofline_impact_loader.compute_roofline_impact_from_traces(
        [("host0.xplane.pb", space)]
    )
    by_name = {row["instruction_name"]: row for row in result["ops"]}
    self.assertEqual(400, by_name["shared"]["hbm_bytes"])
    self.assertEqual("hbm_breakdown", by_name["shared"]["bytes_source"])
    self.assertEqual(700, by_name["per_ev"]["hbm_bytes"])
    self.assertEqual("hbm_breakdown", by_name["per_ev"]["bytes_source"])
    self.assertIsNone(by_name["override"]["hbm_bytes"])
    self.assertEqual("none", by_name["override"]["bytes_source"])
    self.assertIsNone(by_name["flash_attention.1"]["hbm_bytes"])
    self.assertEqual("none", by_name["flash_attention.1"]["bytes_source"])

  def test_loader_streams_traces_and_releases_each_xspace(self):
    released_before_next: list[bool] = []

    def trace_stream() -> Iterator[tuple[str, Any]]:
      first = _WeakrefTrace(planes=_build_tpu_loader_xspace().planes)
      first_ref = weakref.ref(first)
      yield "host0.xplane.pb", first
      del first
      gc.collect()
      released_before_next.append(first_ref() is None)
      yield "host1.xplane.pb", _build_tpu_loader_xspace()

    with mock.patch.object(
        hlo_op_loader, "build_gpu_instruction_table", autospec=True
    ) as build_gpu:
      result = roofline_impact_loader.compute_roofline_impact_from_traces(
          trace_stream()
      )

    self.assertSequenceEqual([True], released_before_next)
    build_gpu.assert_not_called()
    self.assertLen(result["ops"], 1)
    self.assertEqual(2, result["ops"][0]["count"])
    self.assertEqual(2.0, result["ops"][0]["self_time_ms"])


@dataclasses.dataclass(frozen=True)
class _WeakrefTrace:
  """Weak-referenceable XSpace wrapper for streaming release checks."""

  planes: Any


def _add_stat_meta(plane: Any, stat_id: int, name: str) -> None:
  """Registers one stat metadata entry on `plane`."""
  plane.stat_metadata[stat_id].id = stat_id
  plane.stat_metadata[stat_id].name = name


def _build_tpu_loader_xspace() -> Any:
  """Builds a TPU XSpace with one DATA_NOT_SET op and three aggregated ops."""
  space = xplane_proto.xspace_class()()
  plane = space.planes.add()
  plane.name = "/device:TPU:0"
  _add_stat_meta(plane, 1, "peak_teraflops_per_second")
  _add_stat_meta(plane, 2, "peak_hbm_bw_gigabytes_per_second")
  _add_stat_meta(plane, 3, "flops")
  _add_stat_meta(plane, 4, "hlo_category")
  plane.stats.add(metadata_id=1, double_value=100.0)
  plane.stats.add(metadata_id=2, double_value=1000.0)
  meta = plane.event_metadata[10]
  meta.id = 10
  meta.name = "%fusion.1 = bf16[8] fusion(bf16[8] %p), kind=kLoop"
  meta.display_name = "fusion.1"
  meta.stats.add(metadata_id=3, int64_value=50_000_000_000)
  meta.stats.add(metadata_id=4, str_value="loop fusion")
  line = plane.lines.add()
  line.name = "XLA Ops"
  # Leave offset_ps unset (DATA_NOT_SET) with positive duration.
  kept = line.events.add()
  kept.metadata_id = 10
  kept.duration_ps = _MS_PS
  # Aggregated events (0, 1, 3) must be dropped even with positive duration_ps.
  for occ in (0, 1, 3):
    dropped = line.events.add()
    dropped.metadata_id = 10
    dropped.num_occurrences = occ
    dropped.duration_ps = 2 * _MS_PS
  return space


def _build_gpu_stream_xspace() -> Any:
  """Builds a GPU XSpace with outer dot.1 enclosing inner fusion.1."""
  space = xplane_proto.xspace_class()()
  plane = space.planes.add()
  plane.name = "/device:GPU:0"
  _add_stat_meta(plane, 1, "gpu_device_name")
  _add_stat_meta(plane, 2, "hlo_module")
  _add_stat_meta(plane, 3, "hlo_op")
  plane.stats.add(metadata_id=1, str_value="NVIDIA A100-SXM4-40GB")
  plane.event_metadata[10].id = 10
  plane.event_metadata[10].name = "gemm_kernel"
  plane.event_metadata[11].id = 11
  plane.event_metadata[11].name = "fusion_kernel"
  line = plane.lines.add()
  line.name = "Stream #1"
  outer = line.events.add(metadata_id=10, offset_ps=0, duration_ps=10 * _MS_PS)
  outer.stats.add(metadata_id=2, str_value="jit_gpu")
  outer.stats.add(metadata_id=3, str_value="dot.1")
  inner = line.events.add(
      metadata_id=11, offset_ps=2 * _MS_PS, duration_ps=3 * _MS_PS
  )
  inner.stats.add(metadata_id=2, str_value="jit_gpu")
  inner.stats.add(metadata_id=3, str_value="fusion.1")
  return space


def _build_tuple_param_fusion_module(
    *, first_gte_used: bool, include_second_leaf_gte: bool
) -> Any:
  """Builds a module whose fusion takes a (f32[4], f32[8]) tuple parameter."""
  mod = hlo_op_loader.hlo_proto_class()().hlo_module
  mod.name = "jit_tuple"
  mod.entry_computation_id = 1
  fused = mod.computations.add(id=2, name="fused_tuple")
  fp0 = fused.instructions.add(
      id=10, name="fp0", opcode="parameter", parameter_number=0
  )
  fp0.shape.element_type = _TUPLE_DTYPE_ID
  _set_array_shape(fp0.shape.tuple_shapes.add(), _F32, (4,))
  _set_array_shape(fp0.shape.tuple_shapes.add(), _F32, (8,))
  for inst_id, name in ((11, "gte0_a"), (12, "gte0_b")):
    gte = _add_inst(
        fused,
        inst_id=inst_id,
        name=name,
        opcode="get-tuple-element",
        element_type=_F32,
        dims=(4,),
        operands=(10,),
    )
    gte.tuple_index = 0
  if include_second_leaf_gte:
    gte1 = _add_inst(
        fused,
        inst_id=13,
        name="gte1",
        opcode="get-tuple-element",
        element_type=_F32,
        dims=(8,),
        operands=(10,),
    )
    gte1.tuple_index = 1
  _add_inst(
      fused,
      inst_id=14,
      name="neg",
      opcode="negate",
      element_type=_F32,
      dims=(4,),
      operands=(11 if first_gte_used else 12,),
  )
  fused.root_id = 14
  entry = mod.computations.add(id=1, name="main")
  p0 = entry.instructions.add(id=1, name="p0", opcode="parameter")
  p0.shape.CopyFrom(fp0.shape)
  tfus = _add_inst(
      entry,
      inst_id=2,
      name="tfus",
      opcode="fusion",
      element_type=_F32,
      dims=(4,),
      operands=(1,),
  )
  tfus.fusion_kind = "kLoop"
  tfus.called_computation_ids.append(2)
  entry.root_id = 2
  return mod


def _build_tpu_hbm_stats_xspace() -> Any:
  """Builds a TPU XSpace testing per-event and duplicate-name HBM stats."""
  space = xplane_proto.xspace_class()()
  plane = space.planes.add(name="/device:TPU:0")
  _add_stat_meta(plane, 1, "peak_teraflops_per_second")
  _add_stat_meta(plane, 2, "peak_hbm_bw_gigabytes_per_second")
  _add_stat_meta(plane, 3, "bytes_accessed")
  _add_stat_meta(plane, 4, "memory_access_breakdown")
  plane.stats.add(metadata_id=1, double_value=100.0)
  plane.stats.add(metadata_id=2, double_value=1000.0)
  shared = plane.event_metadata[10]
  shared.id = 10
  shared.name = "%shared = bf16[8] fusion(%p)"
  shared.stats.add(metadata_id=3, int64_value=1000)
  shared.stats.add(metadata_id=4, bytes_value=_breakdown_bytes([(1, 400)]))
  # Higher metadata_id with the same name and no breakdown must not clobber 10.
  dup = plane.event_metadata[11]
  dup.id = 11
  dup.name = shared.name
  per_ev = plane.event_metadata[12]
  per_ev.id = 12
  per_ev.name = "%per_ev = bf16[8] fusion(%p)"
  override = plane.event_metadata[13]
  override.id = 13
  override.name = "%override = bf16[8] fusion(%p)"
  override.stats.add(metadata_id=3, int64_value=1000)
  override.stats.add(metadata_id=4, bytes_value=_breakdown_bytes([(1, 500)]))
  mha = plane.event_metadata[14]
  mha.id = 14
  mha.name = (
      "%flash_attention.1 = bf16[2,4,8,16] custom-call("
      "bf16[2,4,8,16] %q, bf16[2,4,8,16] %k, bf16[2,4,8,16] %v)"
  )
  mha.stats.add(metadata_id=3, int64_value=4096)
  mha.stats.add(metadata_id=4, bytes_value=_breakdown_bytes([(1, 1024)]))
  line = plane.lines.add(name="XLA Ops")
  line.events.add(metadata_id=10, offset_ps=0, duration_ps=_MS_PS)
  ev_per = line.events.add(metadata_id=12, offset_ps=_MS_PS, duration_ps=_MS_PS)
  ev_per.stats.add(metadata_id=3, int64_value=2000)
  ev_per.stats.add(metadata_id=4, bytes_value=_breakdown_bytes([(1, 700)]))
  ev_ovr = line.events.add(
      metadata_id=13, offset_ps=2 * _MS_PS, duration_ps=_MS_PS
  )
  ev_ovr.stats.add(metadata_id=4, bytes_value=b"")
  line.events.add(metadata_id=14, offset_ps=3 * _MS_PS, duration_ps=_MS_PS)
  return space


if __name__ == "__main__":
  absltest.main()
