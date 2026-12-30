from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import gc
import math
from typing import Any, Literal
import weakref

from absl.testing import absltest
from absl.testing import parameterized

from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
from xprof.cli.internal import trace_quality
from xprof.cli.internal import trace_quality_steps
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils

_F32_ELEMENT_TYPE = 11

_MS_PS = 1_000_000_000
_EXPECTED_TOP_KEYS = frozenset({
    "correlation_id_present_coverage",
    "custom_other_fraction",
    "has_hlo_proto",
    "hlo_name_coverage",
    "launch_correlation_coverage",
    "launch_correlation_event_count",
    "launch_correlation_matched_count",
    "launch_correlation_present_count",
    "lowest_window_cv",
    "metadata_coverage",
    "metadata_status",
    "op_name_coverage",
    "shape_coverage",
    "steady_state_window",
    "step_core",
    "step_count",
    "step_source",
    "step_time_cv",
    "suitable_for_root_cause",
    "thresholds",
    "total_self_time_ms",
    "unclassified_fraction",
})


def _module_span(
    *, name: str, start_ps: int, duration_ps: int
) -> hlo_op_loader.OpEvent:
  return hlo_op_loader.OpEvent(
      name=name, display_name="", start_ps=start_ps, duration_ps=duration_ps
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeShape:
  element_type: int = 0
  tuple_shapes: Sequence[_FakeShape] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeInstruction:
  opcode: str = "add"
  shape: _FakeShape = dataclasses.field(default_factory=_FakeShape)
  has_shape: bool = True
  operand_ids: Sequence[int] = ()

  def HasField(self, field_name: Literal["shape"]) -> bool:  # pylint: disable=invalid-name
    return field_name == "shape" and self.has_shape


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeStat:
  metadata_id: int
  kind: str | None = None
  int64_value: int = 0
  uint64_value: int = 0
  double_value: float = 0.0
  str_value: str = ""
  ref_value: int = 0
  bytes_value: bytes = b""

  def WhichOneof(self, oneof_group: Literal["value"]) -> str | None:  # pylint: disable=invalid-name
    return self.kind if oneof_group == "value" else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeStatMeta:
  name: str


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeEventMeta:
  name: str = ""
  stats: Sequence[_FakeStat] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeEvent:
  metadata_id: int = 0
  offset_ps: int = 0
  duration_ps: int = 0
  data_kind: str | None = "offset_ps"
  stats: Sequence[_FakeStat] = ()

  def WhichOneof(self, oneof_group: Literal["data"]) -> str | None:  # pylint: disable=invalid-name
    return self.data_kind if oneof_group == "data" else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeLine:
  name: str
  timestamp_ns: int = 0
  events: Sequence[_FakeEvent] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakePlane:
  name: str
  lines: Sequence[_FakeLine] = ()
  event_metadata: Mapping[int, _FakeEventMeta] = dataclasses.field(
      default_factory=dict
  )
  stat_metadata: Mapping[int, _FakeStatMeta] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeSpace:
  planes: Sequence[_FakePlane] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WeakSpace:
  """Weak-referenceable XSpace view for streaming lifetime tests."""

  hostnames: Any
  planes: Any


def _make_wrapped_space(*, with_steps: bool) -> _WeakSpace:
  raw = test_utils.new_space("same_host")
  dev = test_utils.PlaneBuilder(raw.planes.add(name="/device:TPU:0"))
  if with_steps:
    mods = dev.line("XLA Modules")
    dev.event(mods, "jit_step(1)", offset_ps=0, duration_ps=2 * _MS_PS)
    dev.event(
        mods, "jit_step(1)", offset_ps=10 * _MS_PS, duration_ps=2 * _MS_PS
    )
  ops = dev.line("XLA Ops")
  dev.event(ops, "%d = f32[] dot(%a, %b)", duration_ps=3 * _MS_PS)
  return _WeakSpace(hostnames=raw.hostnames, planes=raw.planes)


def _int64_stat(stat_id: int, value: int) -> _FakeStat:
  return _FakeStat(metadata_id=stat_id, kind="int64_value", int64_value=value)


def _uint64_stat(stat_id: int, value: int) -> _FakeStat:
  return _FakeStat(metadata_id=stat_id, kind="uint64_value", uint64_value=value)


class TraceQualityTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="none", coverage=None, expected=None),
      dict(testcase_name="zero", coverage=0.0, expected="flag"),
      dict(testcase_name="below_flag", coverage=0.3999, expected="flag"),
      dict(testcase_name="at_flag", coverage=0.40, expected="warn"),
      dict(testcase_name="mid_warn", coverage=0.79, expected="warn"),
      dict(testcase_name="below_warn", coverage=0.7999, expected="warn"),
      dict(testcase_name="at_warn", coverage=0.80, expected="ok"),
      dict(testcase_name="full", coverage=1.0, expected="ok"),
  )
  def test_rate_metadata_coverage_boundaries(
      self, coverage: float | None, expected: str | None
  ):
    self.assertEqual(expected, trace_quality.rate_metadata_coverage(coverage))

  @parameterized.named_parameters(
      dict(
          testcase_name="below_flag", covered_ps=3999, status="flag", ok=False
      ),
      dict(testcase_name="at_flag", covered_ps=4000, status="warn", ok=True),
      dict(testcase_name="warn_79", covered_ps=7900, status="warn", ok=True),
      dict(testcase_name="at_warn", covered_ps=8000, status="ok", ok=True),
  )
  def test_result_metadata_status_and_suitability(
      self, covered_ps: int, status: str, ok: bool
  ):
    acc = trace_quality.QualityAccumulator()
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=covered_ps,
            event_name="dot.1",
            instruction_name="dot.1",
            op_name="jit/dot",
            has_proto=True,
            has_shape=True,
            category="matmul",
        )
    )
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=10000 - covered_ps,
            event_name="raw",
            instruction_name="",
            op_name="",
            has_proto=False,
            has_shape=False,
            category="other",
        )
    )
    result = trace_quality.build_trace_quality_result(acc, has_hlo_proto=True)
    self.assertEqual(status, result["metadata_status"])
    self.assertEqual(ok, result["suitable_for_root_cause"])

  @parameterized.named_parameters(
      dict(testcase_name="none", raw=None, expected=None),
      dict(testcase_name="bool_true", raw=True, expected=None),
      dict(testcase_name="bool_false", raw=False, expected=None),
      dict(testcase_name="zero_int", raw=0, expected=None),
      dict(testcase_name="negative_int", raw=-7, expected=None),
      dict(testcase_name="positive_int", raw=42, expected=42),
      dict(testcase_name="float_truncated", raw=10.9, expected=10),
      dict(testcase_name="float_below_one", raw=0.9, expected=None),
      dict(testcase_name="float_negative", raw=-3.5, expected=None),
      dict(testcase_name="float_nan", raw=math.nan, expected=None),
      dict(testcase_name="float_inf", raw=math.inf, expected=None),
      dict(testcase_name="float_neg_inf", raw=-math.inf, expected=None),
      dict(testcase_name="string_digits", raw="42", expected=None),
  )
  def test_parse_correlation_id(self, raw: object, expected: int | None):
    self.assertEqual(expected, trace_quality.parse_correlation_id(raw))

  @parameterized.named_parameters(
      dict(testcase_name="gpu_zero", name="/device:GPU:0", expected=0),
      dict(testcase_name="gpu_twelve", name="/device:GPU:12", expected=12),
      dict(testcase_name="tpu", name="/device:TPU:0", expected=None),
      dict(testcase_name="empty_suffix", name="/device:GPU:", expected=None),
      dict(testcase_name="extra_colon", name="/device:GPU:0:1", expected=None),
      dict(testcase_name="suffix_text", name="/device:GPU:0 SC", expected=None),
      dict(testcase_name="unicode_digit", name="/device:GPU:²", expected=None),
  )
  def test_parse_gpu_ordinal(self, name: str, expected: int | None):
    self.assertEqual(expected, trace_quality.parse_gpu_ordinal(name))

  @parameterized.named_parameters(*[
      dict(testcase_name=f"type_{code}", element_type=code)
      for code in range(1, 38)
  ])
  def test_has_valid_instruction_shape_accepts_known_primitive_types(
      self, element_type: int
  ):
    inst = _FakeInstruction(shape=_FakeShape(element_type=element_type))
    self.assertTrue(trace_quality.has_valid_instruction_shape(inst, {}))

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_tuple",
          inst=_FakeInstruction(shape=_FakeShape(element_type=13)),
          by_id={},
          expected=True,
      ),
      dict(
          testcase_name="nested_tuple_and_valid_operand",
          inst=_FakeInstruction(
              shape=_FakeShape(
                  element_type=13,
                  tuple_shapes=(
                      _FakeShape(element_type=11),
                      _FakeShape(
                          element_type=13,
                          tuple_shapes=(_FakeShape(element_type=16),),
                      ),
                  ),
              ),
              operand_ids=(7,),
          ),
          by_id={7: _FakeInstruction(shape=_FakeShape(element_type=17))},
          expected=True,
      ),
      dict(
          testcase_name="buffer_with_valid_tuple_leaf",
          inst=_FakeInstruction(
              shape=_FakeShape(
                  element_type=34, tuple_shapes=(_FakeShape(element_type=11),)
              )
          ),
          by_id={},
          expected=True,
      ),
      dict(
          testcase_name="tuple_with_invalid_leaf",
          inst=_FakeInstruction(
              shape=_FakeShape(
                  element_type=13, tuple_shapes=(_FakeShape(element_type=0),)
              )
          ),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="invalid_type_zero",
          inst=_FakeInstruction(shape=_FakeShape(element_type=0)),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="unknown_type_38",
          inst=_FakeInstruction(shape=_FakeShape(element_type=38)),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="empty_opcode",
          inst=_FakeInstruction(opcode="", shape=_FakeShape(element_type=11)),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="unset_result_shape",
          inst=_FakeInstruction(
              shape=_FakeShape(element_type=11), has_shape=False
          ),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="missing_operand",
          inst=_FakeInstruction(
              shape=_FakeShape(element_type=11), operand_ids=(9,)
          ),
          by_id={},
          expected=False,
      ),
      dict(
          testcase_name="operand_without_shape",
          inst=_FakeInstruction(
              shape=_FakeShape(element_type=11), operand_ids=(9,)
          ),
          by_id={
              9: _FakeInstruction(
                  shape=_FakeShape(element_type=11), has_shape=False
              )
          },
          expected=False,
      ),
      dict(
          testcase_name="operand_with_unknown_leaf",
          inst=_FakeInstruction(
              shape=_FakeShape(element_type=11), operand_ids=(9,)
          ),
          by_id={9: _FakeInstruction(shape=_FakeShape(element_type=38))},
          expected=False,
      ),
  )
  def test_has_valid_instruction_shape_cases(
      self,
      inst: _FakeInstruction,
      by_id: Mapping[int, _FakeInstruction],
      expected: bool,
  ):
    self.assertEqual(
        expected, trace_quality.has_valid_instruction_shape(inst, by_id)
    )

  def test_steady_state_window_rejects_exact_cv_threshold(self):
    window, lowest_cv = trace_quality_steps.select_fastest_stable_window(
        [85.0, 85.0, 115.0, 115.0]
    )
    self.assertIsNone(window)
    self.assertEqual(0.15, lowest_cv)

  def test_steady_state_window_picks_smallest_mean_then_earliest_start(self):
    durations = [20.0, 20.0, 20.0, 20.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    window, lowest_cv = trace_quality_steps.select_fastest_stable_window(
        durations
    )
    self.assertEqual(0.0, lowest_cv)
    self.assertEqual(
        {
            "cv": 0.0,
            "end_index": 8,
            "length": 4,
            "mean_ms": 10.0,
            "start_index": 4,
        },
        window,
    )

  def test_steady_state_window_alternating_tie_picks_earliest_start(self):
    window, _ = trace_quality_steps.select_fastest_stable_window(
        [1.3, 1.4, 1.3, 1.4, 1.3]
    )
    self.assertIsNotNone(window)
    self.assertEqual(0, window["start_index"])
    self.assertEqual(4, window["end_index"])
    self.assertEqual(1.35, window["mean_ms"])

  def test_steady_state_window_keeps_lowest_cv_when_none_passes(self):
    window, lowest_cv = trace_quality_steps.select_fastest_stable_window(
        [10.0, 100.0, 100.0, 10.0, 80.0, 80.0, 120.0, 120.0]
    )
    self.assertIsNone(window)
    self.assertIsNotNone(lowest_cv)
    self.assertAlmostEqual(0.2, lowest_cv, places=12)

  def test_steady_state_window_rejects_non_positive_span_length(self):
    window, lowest_cv = trace_quality_steps.select_fastest_stable_window(
        [10.0, 10.0], span_length=0
    )
    self.assertIsNone(window)
    self.assertIsNone(lowest_cv)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_steps",
          durations=(),
          expected_reasons={
              "step_core": trace_quality.REASON_NO_STEPS,
              "step_time_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_CV,
              "steady_state_window": (
                  trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW
              ),
              "lowest_window_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW,
          },
      ),
      dict(
          testcase_name="one_step",
          durations=(10.0,),
          expected_reasons={
              "step_time_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_CV,
              "steady_state_window": (
                  trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW
              ),
              "lowest_window_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW,
          },
      ),
      dict(
          testcase_name="two_steps",
          durations=(10.0, 10.0),
          expected_reasons={
              "steady_state_window": (
                  trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW
              ),
              "lowest_window_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW,
          },
      ),
      dict(
          testcase_name="three_steps",
          durations=(10.0, 10.0, 10.0),
          expected_reasons={
              "steady_state_window": (
                  trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW
              ),
              "lowest_window_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW,
          },
      ),
      dict(
          testcase_name="four_unstable_steps",
          durations=(85.0, 85.0, 115.0, 115.0),
          expected_reasons={
              "steady_state_window": trace_quality.REASON_NO_STABLE_WINDOW,
          },
      ),
  )
  def test_step_count_null_reasons(
      self, durations: tuple[float, ...], expected_reasons: Mapping[str, str]
  ):
    acc = trace_quality.QualityAccumulator()
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=_MS_PS,
            event_name="%a = dot()",
            instruction_name="a",
            op_name="op",
            has_proto=True,
            has_shape=True,
            category="matmul",
            is_gpu=True,
            gpu_ordinal=0,
            correlation_id=1,
        ),
        launch_keys={(0, 1)},
    )
    series = trace_quality_steps.StepSeries(
        source="training_steps",
        core_key="/device:GPU:0",
        durations_ms=durations,
    )
    result = trace_quality.build_trace_quality_result(
        acc, has_hlo_proto=True, step_series=series
    )
    expected_count = len(durations)
    self.assertEqual(expected_count, result["step_count"])
    meta = result.get("meta")
    self.assertIsNotNone(meta)
    self.assertEqual(dict(expected_reasons), meta["null_reasons"])

  def test_complete_gpu_result_omits_meta_and_has_exact_keys(self):
    acc = trace_quality.QualityAccumulator()
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=3 * _MS_PS,
            event_name="%a = dot()",
            instruction_name="a",
            op_name="jit/a",
            has_proto=True,
            has_shape=True,
            category="matmul",
            is_gpu=True,
            gpu_ordinal=1,
            correlation_id=10.9,
        ),
        launch_keys={(1, 10)},
    )
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=_MS_PS,
            event_name="%b = ()",
            instruction_name="b",
            op_name="",
            has_proto=False,
            has_shape=False,
            category="custom_other",
            is_gpu=True,
            gpu_ordinal=1,
            correlation_id=10,
        ),
        launch_keys={(0, 10)},
    )
    series = trace_quality_steps.StepSeries(
        source="training_steps",
        core_key="/device:GPU:1",
        durations_ms=(10.0, 10.0, 10.0, 10.0),
    )
    result = trace_quality.build_trace_quality_result(
        acc, has_hlo_proto=True, step_series=series
    )
    self.assertEqual(_EXPECTED_TOP_KEYS, set(result.keys()))
    self.assertNotIn("meta", result)
    self.assertEqual(4.0, result["total_self_time_ms"])
    self.assertEqual(1.0, result["hlo_name_coverage"])
    self.assertEqual(0.75, result["op_name_coverage"])
    self.assertEqual(0.75, result["shape_coverage"])
    self.assertEqual(0.75, result["metadata_coverage"])
    self.assertEqual("warn", result["metadata_status"])
    self.assertTrue(result["suitable_for_root_cause"])
    self.assertEqual(0.0, result["unclassified_fraction"])
    self.assertEqual(0.25, result["custom_other_fraction"])
    self.assertEqual(1.0, result["correlation_id_present_coverage"])
    self.assertEqual(0.75, result["launch_correlation_coverage"])
    self.assertEqual(2, result["launch_correlation_event_count"])
    self.assertEqual(2, result["launch_correlation_present_count"])
    self.assertEqual(1, result["launch_correlation_matched_count"])
    self.assertEqual(
        {
            "metadata_flag": 0.40,
            "metadata_warn": 0.80,
            "min_steady_window": 4,
            "steady_state_cv": 0.15,
        },
        result["thresholds"],
    )

  def test_no_xla_ops_tpu_sets_all_null_reasons(self):
    acc = trace_quality.QualityAccumulator()
    result = trace_quality.build_trace_quality_result(acc, has_hlo_proto=False)
    self.assertEqual(0.0, result["total_self_time_ms"])
    self.assertFalse(result["has_hlo_proto"])
    self.assertIsNone(result["metadata_coverage"])
    self.assertIsNone(result["metadata_status"])
    self.assertIsNone(result["suitable_for_root_cause"])
    self.assertIsNone(result["step_core"])
    self.assertEqual("none", result["step_source"])
    self.assertIsNone(result["launch_correlation_coverage"])
    self.assertIsNone(result["correlation_id_present_coverage"])
    meta = result.get("meta")
    self.assertIsNotNone(meta)
    self.assertEqual(
        {
            "metadata_coverage": op_category.NO_BUSY_TIME_REASON,
            "hlo_name_coverage": op_category.NO_BUSY_TIME_REASON,
            "op_name_coverage": op_category.NO_BUSY_TIME_REASON,
            "shape_coverage": op_category.NO_BUSY_TIME_REASON,
            "metadata_status": op_category.NO_BUSY_TIME_REASON,
            "suitable_for_root_cause": op_category.NO_BUSY_TIME_REASON,
            "unclassified_fraction": op_category.NO_BUSY_TIME_REASON,
            "custom_other_fraction": op_category.NO_BUSY_TIME_REASON,
            "step_core": trace_quality.REASON_NO_STEPS,
            "step_time_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_CV,
            "steady_state_window": (
                trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW
            ),
            "lowest_window_cv": trace_quality.REASON_TOO_FEW_STEPS_FOR_WINDOW,
            "launch_correlation_coverage": trace_quality.REASON_NOT_GPU,
            "correlation_id_present_coverage": trace_quality.REASON_NOT_GPU,
        },
        meta["null_reasons"],
    )

  def test_gpu_plane_without_positive_self_time_reports_no_gpu_busy_time(self):
    acc = trace_quality.QualityAccumulator()
    acc.record_gpu_plane()
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=0,
            event_name="%a = ()",
            instruction_name="a",
            op_name="op",
            has_proto=False,
            has_shape=False,
            category="other",
            is_gpu=True,
            gpu_ordinal=0,
            correlation_id=5,
        ),
        launch_keys={(0, 5)},
    )
    result = trace_quality.build_trace_quality_result(acc, has_hlo_proto=False)
    self.assertEqual(0, result["launch_correlation_event_count"])
    meta = result.get("meta")
    self.assertIsNotNone(meta)
    self.assertEqual(
        trace_quality.REASON_NO_GPU_BUSY_TIME,
        meta["null_reasons"]["launch_correlation_coverage"],
    )
    self.assertEqual(
        trace_quality.REASON_NO_GPU_BUSY_TIME,
        meta["null_reasons"]["correlation_id_present_coverage"],
    )

  def test_hlo_name_requires_instruction_and_proto_or_equals(self):
    acc = trace_quality.QualityAccumulator()
    # Ignored negative self_ps.
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=-100,
            event_name="%x = add()",
            instruction_name="x",
            op_name="op",
            has_proto=True,
            has_shape=True,
            category="other",
        )
    )
    # Counted: proto match without '='.
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=100,
            event_name="fusion.1",
            instruction_name="fusion.1",
            op_name="op",
            has_proto=True,
            has_shape=False,
            category="other",
        )
    )
    # Counted: '=' without proto.
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=100,
            event_name="%fusion.2 = ()",
            instruction_name="fusion.2",
            op_name="",
            has_proto=False,
            has_shape=False,
            category="custom_other",
        )
    )
    # Not counted: empty instruction_name despite '=' and proto.
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=100,
            event_name="= add()",
            instruction_name="",
            op_name="op",
            has_proto=True,
            has_shape=True,
            category="elementwise",
        )
    )
    # Not counted: neither proto nor '='.
    acc.add_event(
        trace_quality.QualityEvent(
            self_ps=100,
            event_name="cuda_kernel",
            instruction_name="cuda_kernel",
            op_name="op",
            has_proto=False,
            has_shape=True,
            category="elementwise",
        )
    )
    result = trace_quality.build_trace_quality_result(acc, has_hlo_proto=True)
    self.assertEqual(0.5, result["hlo_name_coverage"])
    self.assertEqual(0.75, result["op_name_coverage"])
    self.assertEqual(0.5, result["shape_coverage"])
    self.assertEqual(0.0, result["metadata_coverage"])
    self.assertEqual(0.25, result["unclassified_fraction"])
    self.assertEqual(0.25, result["custom_other_fraction"])

  def test_collect_host_launch_keys_overrides_and_zero_duration(self):
    host = _FakePlane(
        name="/host:CPU",
        stat_metadata={
            1: _FakeStatMeta(name="device_id"),
            2: _FakeStatMeta(name="correlation_id"),
        },
        event_metadata={
            10: _FakeEventMeta(
                name="cuLaunchKernel",
                stats=(_int64_stat(1, 0), _int64_stat(2, 100)),
            ),
            11: _FakeEventMeta(name="cuLaunchKernel"),
        },
        lines=(
            _FakeLine(
                name="thread",
                events=(
                    # Non-int event stats do not clear prior int metadata.
                    _FakeEvent(
                        metadata_id=10,
                        duration_ps=0,
                        data_kind="num_occurrences",
                        stats=(
                            _FakeStat(metadata_id=1, kind="double_value"),
                            _FakeStat(metadata_id=2, kind="str_value"),
                        ),
                    ),
                    # Zero/negative int event stat clears prior metadata.
                    _FakeEvent(
                        metadata_id=10,
                        stats=(_int64_stat(1, -1), _int64_stat(2, 200)),
                    ),
                    _FakeEvent(
                        metadata_id=10,
                        stats=(_int64_stat(1, 2), _int64_stat(2, 0)),
                    ),
                    # uint64 values and zero-duration event are kept.
                    _FakeEvent(
                        metadata_id=11,
                        duration_ps=0,
                        stats=(
                            _uint64_stat(1, 1),
                            _uint64_stat(2, (1 << 63) + 5),
                        ),
                    ),
                    # Double-only host correlation_id is ignored.
                    _FakeEvent(
                        metadata_id=11,
                        stats=(
                            _int64_stat(1, 3),
                            _FakeStat(metadata_id=2, kind="double_value"),
                        ),
                    ),
                ),
            ),
            # Duplicate line name is still scanned.
            _FakeLine(
                name="thread",
                events=(
                    _FakeEvent(
                        metadata_id=10,
                        stats=(_int64_stat(2, 300),),
                    ),
                ),
            ),
        ),
    )
    self.assertEqual(
        frozenset({(0, 100), (0, 300), (1, (1 << 63) + 5)}),
        trace_quality.collect_host_launch_keys(host),
    )

  def test_extract_plane_step_series_training_steps_clips_boundaries(self):
    plane = _FakePlane(
        name="/device:TPU:0",
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(offset_ps=0, duration_ps=10 * _MS_PS),
                    _FakeEvent(offset_ps=10 * _MS_PS, duration_ps=20 * _MS_PS),
                    _FakeEvent(offset_ps=30 * _MS_PS, duration_ps=15 * _MS_PS),
                    # Helper-only step (no overlap with main program).
                    _FakeEvent(offset_ps=45 * _MS_PS, duration_ps=5 * _MS_PS),
                ),
            ),
            # num_occurrences event must not extend capture_end or min_start.
            _FakeLine(
                name="Other",
                events=(
                    _FakeEvent(
                        offset_ps=-10 * _MS_PS,
                        duration_ps=100 * _MS_PS,
                        data_kind="num_occurrences",
                    ),
                ),
            ),
        ),
    )
    modules = (
        _module_span(
            name="jit_train(1)", start_ps=1 * _MS_PS, duration_ps=8 * _MS_PS
        ),
        _module_span(
            name="jit_train(1)", start_ps=12 * _MS_PS, duration_ps=10 * _MS_PS
        ),
        _module_span(
            name="jit_train(1)", start_ps=32 * _MS_PS, duration_ps=10 * _MS_PS
        ),
        _module_span(
            name="rng(2)", start_ps=46 * _MS_PS, duration_ps=2 * _MS_PS
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        plane,
        core_key="/device:TPU:0",
        is_gpu=False,
        module_runs=modules,
        space=_FakeSpace(planes=(plane,)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps",
            core_key="/device:TPU:0",
            durations_ms=(20.0, 15.0),
        ),
        series,
    )

  def test_extract_plane_step_series_falls_back_to_training_steps_all(self):
    plane = _FakePlane(
        name="/device:TPU:0",
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(offset_ps=0, duration_ps=10 * _MS_PS),
                    _FakeEvent(offset_ps=10 * _MS_PS, duration_ps=12 * _MS_PS),
                ),
            ),
        ),
    )
    modules = (
        _module_span(
            name="jit_train(1)", start_ps=2 * _MS_PS, duration_ps=5 * _MS_PS
        ),
        _module_span(
            name="jit_train(1)", start_ps=12 * _MS_PS, duration_ps=5 * _MS_PS
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        plane,
        core_key="/device:TPU:0",
        is_gpu=False,
        module_runs=modules,
        space=_FakeSpace(planes=(plane,)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps_all",
            core_key="/device:TPU:0",
            durations_ms=(10.0, 12.0),
        ),
        series,
    )

  def test_extract_plane_step_series_main_program_periods_and_tie_break(self):
    plane = _FakePlane(name="/device:TPU:0")
    modules = (
        _module_span(name="beta (1)", start_ps=0, duration_ps=20 * _MS_PS),
        _module_span(
            name="alpha (1)", start_ps=5 * _MS_PS, duration_ps=10 * _MS_PS
        ),
        # Zero-duration runs at a distinct start must not split the period.
        _module_span(name="alpha (1)", start_ps=15 * _MS_PS, duration_ps=0),
        _module_span(
            name="alpha (1)", start_ps=25 * _MS_PS, duration_ps=10 * _MS_PS
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        plane, core_key="/device:TPU:0", is_gpu=False, module_runs=modules
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="main_program_periods",
            core_key="/device:TPU:0",
            durations_ms=(20.0,),
        ),
        series,
    )

  def test_extract_plane_step_series_returns_none_without_positive_window(self):
    plane = _FakePlane(name="/device:TPU:0")
    modules = (
        _module_span(
            name="alpha(1)", start_ps=5 * _MS_PS, duration_ps=10 * _MS_PS
        ),
    )
    self.assertIsNone(
        trace_quality_steps.extract_plane_step_series(
            plane, core_key="/device:TPU:0", is_gpu=False, module_runs=modules
        )
    )

  def test_extract_plane_step_series_gpu_uses_host_cpu_start_and_steps(self):
    host = _FakePlane(
        name="/host:CPU",
        stat_metadata={1: _FakeStatMeta(name="step_num")},
        event_metadata={
            1: _FakeEventMeta(name="warmup"),
            2: _FakeEventMeta(name="train", stats=(_int64_stat(1, 0),)),
            3: _FakeEventMeta(name="Step 2"),
        },
        lines=(
            _FakeLine(
                name="python",
                events=(
                    _FakeEvent(
                        metadata_id=1, offset_ps=0, duration_ps=5 * _MS_PS
                    ),
                    _FakeEvent(
                        metadata_id=2,
                        offset_ps=10 * _MS_PS,
                        duration_ps=20 * _MS_PS,
                    ),
                    # Unset event-level step_num clears metadata step_num.
                    _FakeEvent(
                        metadata_id=2,
                        offset_ps=30 * _MS_PS,
                        duration_ps=5 * _MS_PS,
                        stats=(_FakeStat(metadata_id=1, kind=None),),
                    ),
                    _FakeEvent(
                        metadata_id=3,
                        offset_ps=40 * _MS_PS,
                        duration_ps=20 * _MS_PS,
                    ),
                ),
            ),
        ),
    )
    # GPU starts at 12 ms (after step 1 opens at 10 ms). Host starts at 0 ms,
    # so step 1 stays unclipped. Step 2 ends at 60 ms == capture_end (clipped).
    gpu = _FakePlane(
        name="/device:GPU:0",
        lines=(
            _FakeLine(
                name="Stream #1",
                events=(
                    _FakeEvent(offset_ps=12 * _MS_PS, duration_ps=10 * _MS_PS),
                ),
            ),
        ),
    )
    modules = (
        _module_span(
            name="jit_step(1)", start_ps=12 * _MS_PS, duration_ps=10 * _MS_PS
        ),
        _module_span(
            name="jit_step(1)", start_ps=31 * _MS_PS, duration_ps=2 * _MS_PS
        ),
        _module_span(
            name="jit_step(1)", start_ps=42 * _MS_PS, duration_ps=10 * _MS_PS
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        gpu,
        core_key="/device:GPU:0",
        is_gpu=True,
        module_runs=modules,
        space=_FakeSpace(planes=(host, gpu)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps",
            core_key="/device:GPU:0",
            durations_ms=(20.0,),
        ),
        series,
    )

  @parameterized.named_parameters(
      dict(testcase_name="empty_host_cpu", host_cpu_lines=()),
      dict(
          testcase_name="zero_duration_only",
          host_cpu_lines=(
              _FakeLine(
                  name="thread0",
                  events=(_FakeEvent(offset_ps=0, duration_ps=0),),
              ),
          ),
      ),
      dict(
          testcase_name="num_occurrences_only",
          host_cpu_lines=(
              _FakeLine(
                  name="thread0",
                  events=(
                      _FakeEvent(
                          offset_ps=0,
                          duration_ps=5 * _MS_PS,
                          data_kind="num_occurrences",
                      ),
                  ),
              ),
          ),
      ),
  )
  def test_extract_plane_step_series_gpu_untimed_host_cpu_uses_gpu_start(
      self, host_cpu_lines: Sequence[_FakeLine]
  ):
    host_cpu = _FakePlane(name="/host:CPU", lines=host_cpu_lines)
    host_py = _FakePlane(
        name="/host:python",
        event_metadata={
            1: _FakeEventMeta(name="Step 0"),
            2: _FakeEventMeta(name="Step 1"),
            3: _FakeEventMeta(name="Step 2"),
        },
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(
                        metadata_id=1,
                        offset_ps=10 * _MS_PS,
                        duration_ps=10 * _MS_PS,
                    ),
                    _FakeEvent(
                        metadata_id=2,
                        offset_ps=20 * _MS_PS,
                        duration_ps=20 * _MS_PS,
                    ),
                    _FakeEvent(
                        metadata_id=3,
                        offset_ps=40 * _MS_PS,
                        duration_ps=15 * _MS_PS,
                    ),
                ),
            ),
        ),
    )
    gpu = _FakePlane(
        name="/device:GPU:0",
        lines=(
            _FakeLine(
                name="Stream #1(Compute)",
                events=(
                    _FakeEvent(offset_ps=10 * _MS_PS, duration_ps=5 * _MS_PS),
                    _FakeEvent(offset_ps=25 * _MS_PS, duration_ps=5 * _MS_PS),
                    _FakeEvent(offset_ps=45 * _MS_PS, duration_ps=5 * _MS_PS),
                ),
            ),
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        gpu,
        core_key="/device:GPU:0",
        is_gpu=True,
        module_runs=(),
        space=_FakeSpace(planes=(host_cpu, host_py, gpu)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps",
            core_key="/device:GPU:0",
            durations_ms=(20.0,),
        ),
        series,
    )

  def test_extract_plane_step_series_gpu_untimed_host_cpu_with_gpu_steps_line(
      self,
  ):
    host_cpu = _FakePlane(name="/host:CPU")
    gpu = _FakePlane(
        name="/device:GPU:0",
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(offset_ps=10 * _MS_PS, duration_ps=10 * _MS_PS),
                    _FakeEvent(offset_ps=20 * _MS_PS, duration_ps=15 * _MS_PS),
                ),
            ),
            _FakeLine(
                name="Stream #1(Compute)",
                events=(
                    _FakeEvent(offset_ps=50 * _MS_PS, duration_ps=10 * _MS_PS),
                ),
            ),
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        gpu,
        core_key="/device:GPU:0",
        is_gpu=True,
        module_runs=(),
        space=_FakeSpace(planes=(host_cpu, gpu)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps",
            core_key="/device:GPU:0",
            durations_ms=(15.0,),
        ),
        series,
    )

  def test_extract_plane_step_series_gpu_untimed_host_and_gpu_keeps_all(self):
    host_cpu = _FakePlane(name="/host:CPU")
    host_py = _FakePlane(
        name="/host:python",
        event_metadata={
            1: _FakeEventMeta(name="Step 0"),
            2: _FakeEventMeta(name="Step 1"),
            3: _FakeEventMeta(name="Step 2"),
        },
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(
                        metadata_id=1,
                        offset_ps=10 * _MS_PS,
                        duration_ps=10 * _MS_PS,
                    ),
                    _FakeEvent(
                        metadata_id=2,
                        offset_ps=20 * _MS_PS,
                        duration_ps=20 * _MS_PS,
                    ),
                    _FakeEvent(
                        metadata_id=3,
                        offset_ps=40 * _MS_PS,
                        duration_ps=15 * _MS_PS,
                    ),
                ),
            ),
        ),
    )
    gpu = _FakePlane(name="/device:GPU:0")
    series = trace_quality_steps.extract_plane_step_series(
        gpu,
        core_key="/device:GPU:0",
        is_gpu=True,
        module_runs=(),
        space=_FakeSpace(planes=(host_cpu, host_py, gpu)),
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps_all",
            core_key="/device:GPU:0",
            durations_ms=(10.0, 20.0, 15.0),
        ),
        series,
    )

  @parameterized.named_parameters(
      dict(testcase_name="empty_modules", modules=()),
      dict(
          testcase_name="zero_duration_module_only",
          modules=(
              _module_span(
                  name="jit_step(1)", start_ps=15 * _MS_PS, duration_ps=0
              ),
          ),
      ),
  )
  def test_extract_plane_step_series_keeps_steps_without_module_runs(
      self, modules: Sequence[hlo_op_loader.OpEvent]
  ):
    plane = _FakePlane(
        name="/device:TPU:0",
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(offset_ps=30 * _MS_PS, duration_ps=10 * _MS_PS),
                    _FakeEvent(offset_ps=0, duration_ps=10 * _MS_PS),
                    _FakeEvent(offset_ps=20 * _MS_PS, duration_ps=0),
                    _FakeEvent(offset_ps=10 * _MS_PS, duration_ps=20 * _MS_PS),
                ),
            ),
            _FakeLine(
                name="XLA Ops",
                events=(
                    _FakeEvent(offset_ps=45 * _MS_PS, duration_ps=5 * _MS_PS),
                ),
            ),
        ),
    )
    series = trace_quality_steps.extract_plane_step_series(
        plane, core_key="/device:TPU:0", is_gpu=False, module_runs=modules
    )
    self.assertEqual(
        trace_quality_steps.StepSeries(
            source="training_steps",
            core_key="/device:TPU:0",
            durations_ms=(20.0, 10.0),
        ),
        series,
    )

  @parameterized.named_parameters(
      dict(testcase_name="int64_zero", stat=_int64_stat(1, 0), expected_len=1),
      dict(testcase_name="int64_pos", stat=_int64_stat(1, 3), expected_len=1),
      dict(testcase_name="int64_neg", stat=_int64_stat(1, -1), expected_len=0),
      dict(
          testcase_name="uint64_pos",
          stat=_FakeStat(metadata_id=1, kind="uint64_value", uint64_value=5),
          expected_len=1,
      ),
      dict(
          testcase_name="str_zero",
          stat=_FakeStat(metadata_id=1, kind="str_value", str_value="0"),
          expected_len=1,
      ),
      dict(
          testcase_name="str_neg",
          stat=_FakeStat(metadata_id=1, kind="str_value", str_value="-1"),
          expected_len=0,
      ),
      dict(
          testcase_name="str_empty",
          stat=_FakeStat(metadata_id=1, kind="str_value", str_value=""),
          expected_len=0,
      ),
      dict(
          testcase_name="str_text",
          stat=_FakeStat(metadata_id=1, kind="str_value", str_value="warmup"),
          expected_len=0,
      ),
      dict(
          testcase_name="double_int",
          stat=_FakeStat(metadata_id=1, kind="double_value", double_value=2.0),
          expected_len=1,
      ),
      dict(
          testcase_name="double_frac",
          stat=_FakeStat(metadata_id=1, kind="double_value", double_value=1.5),
          expected_len=0,
      ),
      dict(
          testcase_name="double_neg",
          stat=_FakeStat(metadata_id=1, kind="double_value", double_value=-0.5),
          expected_len=0,
      ),
      dict(
          testcase_name="double_nan",
          stat=_FakeStat(
              metadata_id=1, kind="double_value", double_value=math.nan
          ),
          expected_len=0,
      ),
      dict(
          testcase_name="double_inf",
          stat=_FakeStat(
              metadata_id=1, kind="double_value", double_value=math.inf
          ),
          expected_len=0,
      ),
      dict(
          testcase_name="ref_valid",
          stat=_FakeStat(metadata_id=1, kind="ref_value", ref_value=10),
          expected_len=1,
      ),
      dict(
          testcase_name="ref_text",
          stat=_FakeStat(metadata_id=1, kind="ref_value", ref_value=11),
          expected_len=0,
      ),
      dict(
          testcase_name="ref_missing",
          stat=_FakeStat(metadata_id=1, kind="ref_value", ref_value=99),
          expected_len=0,
      ),
      dict(
          testcase_name="bytes_value",
          stat=_FakeStat(metadata_id=1, kind="bytes_value", bytes_value=b"1"),
          expected_len=0,
      ),
      dict(
          testcase_name="unset",
          stat=_FakeStat(metadata_id=1, kind=None),
          expected_len=0,
      ),
  )
  def test_extract_gpu_host_steps_validates_step_num(
      self, stat: _FakeStat, expected_len: int
  ):
    host = _FakePlane(
        name="/host:CPU",
        stat_metadata={
            1: _FakeStatMeta(name="step_num"),
            10: _FakeStatMeta(name="4"),
            11: _FakeStatMeta(name="bad"),
        },
        event_metadata={1: _FakeEventMeta(name="train")},
        lines=(
            _FakeLine(
                name="python",
                events=(
                    _FakeEvent(
                        metadata_id=1,
                        offset_ps=10 * _MS_PS,
                        duration_ps=5 * _MS_PS,
                        stats=(stat,),
                    ),
                ),
            ),
        ),
    )
    spans = trace_quality_steps.extract_gpu_host_steps(
        _FakeSpace(planes=(host,))
    )
    self.assertLen(spans, expected_len)

  def test_extract_gpu_host_steps_deduplicates_and_drops_non_positive(self):
    host_cpu = _FakePlane(
        name="/host:CPU",
        event_metadata={
            1: _FakeEventMeta(name="Step 1"),
            2: _FakeEventMeta(name="Step 2"),
        },
        lines=(
            _FakeLine(
                name="python",
                events=(
                    # Zero-duration marker must not shadow the positive span.
                    _FakeEvent(metadata_id=1, offset_ps=100, duration_ps=0),
                    _FakeEvent(metadata_id=1, offset_ps=100, duration_ps=50),
                    _FakeEvent(metadata_id=1, offset_ps=100, duration_ps=90),
                    _FakeEvent(metadata_id=2, offset_ps=100, duration_ps=40),
                ),
            ),
        ),
    )
    host_py = _FakePlane(
        name="/host:python",
        event_metadata={1: _FakeEventMeta(name="Step 1")},
        lines=(
            _FakeLine(
                name="Steps",
                events=(
                    _FakeEvent(metadata_id=1, offset_ps=100, duration_ps=70),
                    _FakeEvent(metadata_id=1, offset_ps=200, duration_ps=30),
                ),
            ),
        ),
    )
    spans = trace_quality_steps.extract_gpu_host_steps(
        _FakeSpace(planes=(host_cpu, host_py))
    )
    self.assertEqual(
        [
            trace_quality_steps.TimeSpan(100, 150),
            trace_quality_steps.TimeSpan(100, 140),
            trace_quality_steps.TimeSpan(200, 230),
        ],
        spans,
    )

  def test_step_series_rejects_durations_without_core_key(self):
    with self.assertRaisesRegex(ValueError, "requires core_key"):
      trace_quality_steps.StepSeries(
          source="training_steps", core_key=None, durations_ms=(10.0,)
      )

  def test_compute_trace_quality_tpu_skips_empty_leading_core_and_no_module(
      self,
  ):
    space = test_utils.new_space("host0")
    # Leading core has no XLA Ops and no steps.
    space.planes.add(name="/device:TPU:0")
    core1 = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:1"))
    mods = core1.line("XLA Modules")
    for idx in range(5):
      core1.event(
          mods,
          "jit_step(7)",
          offset_ps=idx * 10 * _MS_PS,
          duration_ps=8 * _MS_PS,
      )
    ops = core1.line("XLA Ops")
    # DATA_NOT_SET event with positive duration stays counted at offset 0.
    dot_event = core1.event(
        ops,
        "%dot.1 = f32[4,4] dot(%p0, %p0)",
        display_name="dot.1",
        offset_ps=None,
        duration_ps=6 * _MS_PS,
        stats={"program_id": 7},
    )
    self.assertIsNone(dot_event.WhichOneof("data"))
    core1.event(
        ops,
        '%cc.1 = f32[4] custom-call(%p0), custom_call_target="my_op"',
        display_name="cc.1",
        offset_ps=6 * _MS_PS,
        duration_ps=2 * _MS_PS,
        stats={"program_id": 7},
    )
    core1.event(
        ops,
        "%unk.1 = f32[] while(%p0)",
        display_name="unk.1",
        offset_ps=10 * _MS_PS,
        duration_ps=2 * _MS_PS,
    )
    # Aggregated events (including num_occurrences=1) must not count.
    core1.event(
        ops,
        "%agg1 = f32[] while(%p0)",
        duration_ps=25 * _MS_PS,
        num_occurrences=1,
    )
    core1.event(
        ops,
        "%agg = f32[] while(%p0)",
        duration_ps=50 * _MS_PS,
        num_occurrences=3,
    )
    hlo = test_utils.new_hlo("jit_step", module_id=7)
    comp = hlo.hlo_module.computations.add(id=1, name="main")
    param = comp.instructions.add(id=0, name="p0", opcode="parameter")
    param.shape.element_type = _F32_ELEMENT_TYPE
    dot = comp.instructions.add(id=1, name="dot.1", opcode="dot")
    dot.shape.element_type = _F32_ELEMENT_TYPE
    dot.operand_ids.extend([0, 0])
    dot.metadata.op_name = "jit(step)/dense/dot"

    result = trace_quality.compute_trace_quality(
        [("host0.xplane.pb", space)],
        {
            "NO_MODULE": test_utils.new_hlo("NO_MODULE"),
            "jit_step(7)": hlo,
        },
    )

    self.assertTrue(result["has_hlo_proto"])
    self.assertAlmostEqual(10.0, result["total_self_time_ms"], places=12)
    self.assertEqual(1.0, result["hlo_name_coverage"])
    self.assertEqual(0.6, result["op_name_coverage"])
    self.assertEqual(0.6, result["shape_coverage"])
    self.assertEqual(0.6, result["metadata_coverage"])
    self.assertEqual("warn", result["metadata_status"])
    self.assertTrue(result["suitable_for_root_cause"])
    self.assertEqual(0.2, result["custom_other_fraction"])
    self.assertEqual(0.2, result["unclassified_fraction"])
    self.assertEqual("/device:TPU:1", result["step_core"])
    self.assertEqual("main_program_periods", result["step_source"])
    self.assertEqual(4, result["step_count"])
    window = result["steady_state_window"]
    self.assertIsNotNone(window)
    self.assertEqual(0, window["start_index"])
    self.assertEqual(4, window["end_index"])
    self.assertIsNone(result["launch_correlation_coverage"])
    meta = result.get("meta")
    self.assertIsNotNone(meta)
    self.assertEqual(
        trace_quality.REASON_NOT_GPU,
        meta["null_reasons"]["launch_correlation_coverage"],
    )

  def test_compute_trace_quality_gpu_launch_corr_and_xla_module_prefix(self):
    space = test_utils.new_space("gpu0")
    host = test_utils.PlaneBuilder(space.planes.add(name="/host:CPU"))
    host_line = host.line("thread0")
    host.event(
        host_line,
        "cuLaunchKernel",
        duration_ps=0,
        stats={"device_id": 1, "correlation_id": 42},
    )
    gpu = test_utils.PlaneBuilder(space.planes.add(name="/device:GPU:1"))
    stream = gpu.line("Stream #1(Compute)")
    # DATA_NOT_SET GPU stream event with positive duration stays counted.
    first_gpu_event = gpu.event(
        stream,
        "ampere_sgemm_128",
        offset_ps=None,
        duration_ps=3 * _MS_PS,
        stats={
            "hlo_op": "fusion.1",
            "tf_op": "XlaModule:",
            "correlation_id": 42,
        },
    )
    self.assertIsNone(first_gpu_event.WhichOneof("data"))
    gpu.event(
        stream,
        "ampere_sgemm_128",
        offset_ps=4 * _MS_PS,
        duration_ps=1 * _MS_PS,
        stats={
            "hlo_op": "fusion.2",
            "tf_op": "XlaModule:",
            "correlation_id": 99,
        },
    )
    gpu.event(
        stream,
        "ampere_sgemm_128",
        duration_ps=7 * _MS_PS,
        num_occurrences=1,
        stats={"hlo_op": "fusion.3a", "correlation_id": 42},
    )
    gpu.event(
        stream,
        "ampere_sgemm_128",
        duration_ps=9 * _MS_PS,
        num_occurrences=2,
        stats={"hlo_op": "fusion.3", "correlation_id": 42},
    )

    result = trace_quality.compute_trace_quality(
        [("gpu0.xplane.pb", space)],
        {"NO_MODULE": test_utils.new_hlo("NO_MODULE")},
    )

    self.assertFalse(result["has_hlo_proto"])
    self.assertAlmostEqual(4.0, result["total_self_time_ms"], places=12)
    self.assertEqual(1.0, result["hlo_name_coverage"])
    self.assertEqual(0.0, result["op_name_coverage"])
    self.assertEqual(0.0, result["shape_coverage"])
    self.assertEqual("flag", result["metadata_status"])
    self.assertFalse(result["suitable_for_root_cause"])
    self.assertEqual(0.0, result["unclassified_fraction"])
    self.assertEqual(1.0, result["correlation_id_present_coverage"])
    self.assertEqual(0.75, result["launch_correlation_coverage"])
    self.assertEqual(2, result["launch_correlation_event_count"])
    self.assertEqual(2, result["launch_correlation_present_count"])
    self.assertEqual(1, result["launch_correlation_matched_count"])

  def test_compute_trace_quality_gpu_without_xla_ops_reports_no_gpu_busy(self):
    space = test_utils.new_space("gpu0")
    space.planes.add(name="/device:GPU:0")

    result = trace_quality.compute_trace_quality([("gpu0.xplane.pb", space)])

    self.assertEqual(0.0, result["total_self_time_ms"])
    self.assertIsNone(result["metadata_coverage"])
    self.assertIsNone(result["launch_correlation_coverage"])
    self.assertIsNone(result["correlation_id_present_coverage"])
    self.assertEqual(0, result["step_count"])
    self.assertEqual("none", result["step_source"])
    meta = result.get("meta")
    self.assertIsNotNone(meta)
    self.assertEqual(
        trace_quality.REASON_NO_GPU_BUSY_TIME,
        meta["null_reasons"]["launch_correlation_coverage"],
    )
    self.assertEqual(
        op_category.NO_BUSY_TIME_REASON,
        meta["null_reasons"]["metadata_coverage"],
    )

  def test_compute_trace_quality_streams_and_resolves_colliding_step_core(self):
    released_before_second: list[bool] = []

    def stream() -> Iterator[tuple[str, _WeakSpace]]:
      first = _make_wrapped_space(with_steps=True)
      first_ref = weakref.ref(first)
      yield "a.xplane.pb", first
      del first
      gc.collect()
      released_before_second.append(first_ref() is None)
      yield "b.xplane.pb", _make_wrapped_space(with_steps=False)

    result = trace_quality.compute_trace_quality(stream())

    self.assertEqual([True], released_before_second)
    self.assertEqual("a.xplane.pb//device:TPU:0", result["step_core"])
    self.assertEqual(1, result["step_count"])
    self.assertAlmostEqual(6.0, result["total_self_time_ms"], places=12)


if __name__ == "__main__":
  absltest.main()
