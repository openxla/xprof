# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Unit tests for ordered anchor diff alignment and tier coverage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import trace_diff_coverage as tdc

_MS = 1_000_000_000


@dataclasses.dataclass(frozen=True)
class _FakeShape:
  element_type: int = 0
  dimensions: tuple[int, ...] = ()
  tuple_shapes: tuple[_FakeShape, ...] = ()


def _event(
    *,
    op_key: str,
    category: str,
    self_ms: int = 1,
    duration_ps: int | None = None,
    start_ps: int = 0,
    is_primary: bool = True,
    program_id: str | None = "1",
    program: str = "jit_step",
    op_name: str = "",
    shape_sig: str | None = None,
    collective_kind: str | None = None,
) -> tdc.CoverageEvent:
  self_ps = self_ms * _MS
  return tdc.CoverageEvent(
      program_id=program_id,
      program=program,
      op_key=op_key,
      category=category,
      op_name=op_name,
      shape_sig=shape_sig,
      collective_kind=collective_kind,
      start_ps=start_ps,
      duration_ps=self_ps if duration_ps is None else duration_ps,
      self_time_ps=self_ps,
      is_primary=is_primary,
  )


def _build_side(*events: tdc.CoverageEvent) -> tdc.ExtractedSide:
  acc = tdc.SideAccumulator()
  for event in events:
    acc.add(event)
  return acc.build()


def _build_rollup_sides() -> tuple[tdc.ExtractedSide, tdc.ExtractedSide]:
  base = _build_side(
      _event(
          op_key="dot.1",
          category="matmul_conv",
          self_ms=5,
          op_name="mlp",
          shape_sig="f32[4]->f32[4]",
      ),
      _event(op_key="add.1", category="elementwise", self_ms=2, op_name="s"),
      _event(op_key="add.1", category="elementwise", self_ms=1, op_name="s"),
      _event(op_key="mul.1", category="elementwise", self_ms=1, op_name="s"),
      _event(op_key="anon.1", category="elementwise", self_ms=1, op_name=""),
  )
  cand = _build_side(
      _event(
          op_key="dot.2",
          category="matmul_conv",
          self_ms=3,
          op_name="mlp",
          shape_sig="f32[4]->f32[4]",
      ),
      _event(op_key="add.2", category="elementwise", self_ms=2, op_name="s"),
      _event(op_key="anon.2", category="elementwise", self_ms=3, op_name=""),
      _event(op_key="only", category="copy", self_ms=2, op_name="cand_only"),
  )
  return base, cand


class TraceDiffCoverageTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="none", align=None),
      dict(testcase_name="ordered", align="ordered"),
  )
  def test_validate_align_accepts_supported_values(self, align: str | None):
    tdc.validate_align(align)

  @parameterized.named_parameters(
      dict(testcase_name="empty", align=""),
      dict(testcase_name="unknown", align="greedy"),
      dict(testcase_name="uppercase", align="ORDERED"),
  )
  def test_validate_align_rejects_invalid_values(self, align: str):
    with self.assertRaisesRegex(ValueError, "Unsupported align mode"):
      tdc.validate_align(align)

  @parameterized.named_parameters(
      dict(testcase_name="dir_path", session_id="/a/b/run1", expected="run1"),
      dict(
          testcase_name="trailing_slash",
          session_id="/a/b/run1///",
          expected="run1",
      ),
      dict(testcase_name="bare_id", session_id="sess_123", expected="sess_123"),
      dict(testcase_name="root", session_id="/", expected="/"),
      dict(testcase_name="empty", session_id="", expected=""),
  )
  def test_trace_label(self, session_id: str, expected: str):
    self.assertEqual(expected, tdc.trace_label(session_id))

  @parameterized.named_parameters(
      dict(
          testcase_name="direct_opcode_strips_start",
          opcode="all-reduce-start",
          fused=("all-gather",),
          name="reduce-scatter.1",
          kernel="ncclAllToAll",
          expected="all-reduce",
      ),
      dict(
          testcase_name="direct_opcode_strips_done",
          opcode="collective-permute-done",
          fused=(),
          name="x",
          kernel="",
          expected="collective-permute",
      ),
      dict(
          testcase_name="direct_opcode_strips_update",
          opcode="ragged-all-to-all-update",
          fused=(),
          name="x",
          kernel="",
          expected="ragged-all-to-all",
      ),
      dict(
          testcase_name="direct_opcode_strips_only_one_suffix",
          opcode="all-reduce-start-done",
          fused=(),
          name="x",
          kernel="",
          expected=None,
      ),
      dict(
          testcase_name="direct_opcode_case_sensitive",
          opcode="All-Reduce",
          fused=(),
          name="x",
          kernel="",
          expected=None,
      ),
      dict(
          testcase_name="unique_fused_family_wins_over_name",
          opcode="fusion",
          fused=("add", "all-gather-start", "all-gather-done"),
          name="all-reduce.1",
          kernel="ncclBroadcast",
          expected="all-gather",
      ),
      dict(
          testcase_name="ambiguous_fused_falls_back_to_name",
          opcode="fusion",
          fused=("all-reduce", "all-gather"),
          name="Reduce_Scatter.4",
          kernel="ncclAllToAll",
          expected="reduce-scatter",
      ),
      dict(
          testcase_name="name_prefix_exact_end",
          opcode="custom-call",
          fused=(),
          name="RAGGED_ALL_TO_ALL",
          kernel="",
          expected="ragged-all-to-all",
      ),
      dict(
          testcase_name="sendrecv_does_not_match_send_prefix",
          opcode="custom-call",
          fused=(),
          name="sendrecv.0",
          kernel="",
          expected=None,
      ),
      dict(
          testcase_name="send_with_dot_matches",
          opcode="custom-call",
          fused=(),
          name="send.0",
          kernel="",
          expected="send",
      ),
      dict(
          testcase_name="kernel_allreduce",
          opcode="",
          fused=(),
          name="k",
          kernel="ncclDevKernel_AllReduce_Sum_bf16",
          expected="all-reduce",
      ),
      dict(
          testcase_name="kernel_broadcast_before_sendrecv",
          opcode="",
          fused=(),
          name="k",
          kernel="nccl_broadcast_sendrecv",
          expected="collective-broadcast",
      ),
      dict(
          testcase_name="kernel_sendrecv",
          opcode="",
          fused=(),
          name="sendrecv_kernel",
          kernel="ncclDevKernel_SendRecv",
          expected="send-recv",
      ),
      dict(
          testcase_name="unknown",
          opcode="fusion",
          fused=("dot",),
          name="fusion.7",
          kernel="gemm_bf16",
          expected=None,
      ),
  )
  def test_resolve_collective_kind(
      self,
      opcode: str,
      fused: Sequence[str],
      name: str,
      kernel: str,
      expected: str | None,
  ):
    actual = tdc.resolve_collective_kind(
        opcode=opcode,
        fused_opcodes=fused,
        instruction_name=name,
        kernel_name=kernel,
    )
    self.assertEqual(expected, actual)

  @parameterized.named_parameters(
      dict(
          testcase_name="scalar_zero_operands",
          opcode="constant",
          result_shape=_FakeShape(11),
          operand_ids=(),
          shapes_by_id={},
          expected="->f32[]",
      ),
      dict(
          testcase_name="array_two_operands_no_space",
          opcode="dot",
          result_shape=_FakeShape(16, (4, 8)),
          operand_ids=(1, 2),
          shapes_by_id={
              1: _FakeShape(16, (4, 16)),
              2: _FakeShape(37, (16, 8)),
          },
          expected="bf16[4,16],f8e5m3fnu[16,8]->bf16[4,8]",
      ),
      dict(
          testcase_name="empty_tuple",
          opcode="tuple",
          result_shape=_FakeShape(13),
          operand_ids=(),
          shapes_by_id={},
          expected="->()",
      ),
      dict(
          testcase_name="nested_tuple_and_non_array_types",
          opcode="tuple",
          result_shape=_FakeShape(
              13,
              tuple_shapes=(
                  _FakeShape(14),
                  _FakeShape(
                      34,
                      tuple_shapes=(_FakeShape(17), _FakeShape(34)),
                  ),
              ),
          ),
          operand_ids=(),
          shapes_by_id={},
          expected="->(opaque[], (token[], buffer[]))",
      ),
      dict(
          testcase_name="empty_opcode",
          opcode="",
          result_shape=_FakeShape(11, (2,)),
          operand_ids=(),
          shapes_by_id={},
          expected=None,
      ),
      dict(
          testcase_name="unset_result_shape",
          opcode="add",
          result_shape=None,
          operand_ids=(),
          shapes_by_id={},
          expected=None,
      ),
      dict(
          testcase_name="unknown_dtype_zero",
          opcode="add",
          result_shape=_FakeShape(0, (2,)),
          operand_ids=(),
          shapes_by_id={},
          expected=None,
      ),
      dict(
          testcase_name="unknown_dtype_99_in_tuple",
          opcode="tuple",
          result_shape=_FakeShape(
              13, tuple_shapes=(_FakeShape(11), _FakeShape(99))
          ),
          operand_ids=(),
          shapes_by_id={},
          expected=None,
      ),
      dict(
          testcase_name="missing_operand",
          opcode="copy",
          result_shape=_FakeShape(11, (2,)),
          operand_ids=(9,),
          shapes_by_id={},
          expected=None,
      ),
      dict(
          testcase_name="unshaped_operand",
          opcode="copy",
          result_shape=_FakeShape(11, (2,)),
          operand_ids=(1,),
          shapes_by_id={1: None},
          expected=None,
      ),
      dict(
          testcase_name="unknown_operand_dtype",
          opcode="copy",
          result_shape=_FakeShape(11, (2,)),
          operand_ids=(1,),
          shapes_by_id={1: _FakeShape(0, (2,))},
          expected=None,
      ),
  )
  def test_extract_proto_shape_signature(
      self,
      opcode: str,
      result_shape: _FakeShape | None,
      operand_ids: Sequence[int],
      shapes_by_id: Mapping[int, _FakeShape | None],
      expected: str | None,
  ):
    actual = tdc.extract_proto_shape_signature(
        opcode=opcode,
        result_shape=result_shape,
        operand_ids=operand_ids,
        shapes_by_id=shapes_by_id,
    )
    self.assertEqual(expected, actual)

  @parameterized.named_parameters(
      dict(
          testcase_name="scope_shape_and_name",
          base=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="dot.1",
              scope="mlp/fc1",
              shape_sig="bf16[4,4]->bf16[4,4]",
          ),
          cand=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="dot.1",
              scope="mlp/fc1",
              shape_sig="bf16[4,4]->bf16[4,4]",
          ),
          expected_score=6,
          expected_tier="scope+shape",
      ),
      dict(
          testcase_name="empty_name_gives_no_bonus",
          base=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="",
              shape_sig="bf16[4,4]->bf16[4,4]",
          ),
          cand=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="",
              shape_sig="bf16[4,4]->bf16[4,4]",
          ),
          expected_score=3,
          expected_tier="shape",
      ),
      dict(
          testcase_name="collective_kind_mismatch_with_none_drops_same_shape",
          base=tdc.AnchorRecord(
              op_class="collective",
              name="ar.1",
              scope="attn/ar",
              shape_sig="f32[8]->f32[8]",
              collective_kind="all-reduce",
          ),
          cand=tdc.AnchorRecord(
              op_class="collective",
              name="ar.2",
              scope="attn/ar",
              shape_sig="f32[8]->f32[8]",
              collective_kind=None,
          ),
          expected_score=3,
          expected_tier="scope",
      ),
      dict(
          testcase_name="one_unshaped_side_allows_class_tier",
          base=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="dot.1",
              scope="a",
              shape_sig="f32[4]->f32[4]",
          ),
          cand=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="gemm",
              scope="b",
              shape_sig=None,
          ),
          expected_score=1,
          expected_tier="class",
      ),
  )
  def test_score_and_tier_matched(
      self,
      base: tdc.AnchorRecord,
      cand: tdc.AnchorRecord,
      expected_score: int,
      expected_tier: str,
  ):
    self.assertEqual(expected_score, tdc.score_anchor_pair(base, cand))
    self.assertEqual(expected_tier, tdc.classify_anchor_tier(base, cand))

  @parameterized.named_parameters(
      dict(
          testcase_name="different_class",
          base=tdc.AnchorRecord(op_class="attention", name="a"),
          cand=tdc.AnchorRecord(op_class="matmul_conv", name="a"),
      ),
      dict(
          testcase_name="conflicting_collective_kinds",
          base=tdc.AnchorRecord(
              op_class="collective", name="c", collective_kind="all-reduce"
          ),
          cand=tdc.AnchorRecord(
              op_class="collective", name="c", collective_kind="all-gather"
          ),
      ),
      dict(
          testcase_name="both_shaped_different_shape_and_scope",
          base=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="dot.1",
              scope="mlp/a",
              shape_sig="f32[2]->f32[2]",
          ),
          cand=tdc.AnchorRecord(
              op_class="matmul_conv",
              name="dot.1",
              scope="mlp/b",
              shape_sig="f32[4]->f32[4]",
          ),
      ),
      dict(
          testcase_name="both_shaped_same_sig_one_unknown_collective_no_scope",
          base=tdc.AnchorRecord(
              op_class="collective",
              name="c.1",
              shape_sig="f32[4]->f32[4]",
              collective_kind="all-reduce",
          ),
          cand=tdc.AnchorRecord(
              op_class="collective",
              name="c.1",
              shape_sig="f32[4]->f32[4]",
              collective_kind=None,
          ),
      ),
  )
  def test_score_forbids_pairing(
      self, base: tdc.AnchorRecord, cand: tdc.AnchorRecord
  ):
    self.assertEqual(0, tdc.score_anchor_pair(base, cand))

  def test_unknown_side_rule_leaves_two_shaped_matmuls_unmatched(self):
    base = _build_side(
        _event(
            op_key="dot.1",
            category="matmul_conv",
            self_ms=4,
            op_name="mlp/a",
            shape_sig="bf16[4,4]->bf16[4,4]",
        )
    )
    cand = _build_side(
        _event(
            op_key="dot.1",
            category="matmul_conv",
            self_ms=6,
            op_name="mlp/b",
            shape_sig="bf16[8,8]->bf16[8,8]",
        )
    )
    result = tdc.compute_diff_coverage(base, cand, trace_a="a", trace_b="b")
    self.assertEqual(0, result["matched_anchor_count"])
    self.assertEqual(1, result["unmatched_baseline_anchor_count"])
    self.assertEqual(1, result["unmatched_candidate_anchor_count"])
    summary = result["summary"]
    self.assertIsNotNone(summary)
    self.assertEqual(1.0, summary["unmatched_share"])
    self.assertEqual(0.0, summary["matched_share"])
    self.assertEqual(0.0, summary["class_share"])

  @parameterized.named_parameters(
      dict(
          testcase_name="diag_beats_up",
          base=(
              tdc.AnchorRecord(op_class="matmul_conv", name="a"),
              tdc.AnchorRecord(op_class="matmul_conv", name="b"),
          ),
          cand=(tdc.AnchorRecord(op_class="matmul_conv", name="c"),),
          expected=[(0, None), (1, 0)],
      ),
      dict(
          testcase_name="diag_beats_left",
          base=(tdc.AnchorRecord(op_class="matmul_conv", name="a"),),
          cand=(
              tdc.AnchorRecord(op_class="matmul_conv", name="b"),
              tdc.AnchorRecord(op_class="matmul_conv", name="c"),
          ),
          expected=[(None, 0), (0, 1)],
      ),
      dict(
          testcase_name="up_beats_left_when_unmatched",
          base=(
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="a", shape_sig="f32[1]->f32[1]"
              ),
          ),
          cand=(
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="b", shape_sig="f32[2]->f32[2]"
              ),
          ),
          expected=[(None, 0), (0, None)],
      ),
      dict(
          testcase_name="multi_step_prefers_higher_total_score",
          base=(
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="x", shape_sig="f32[1]->f32[1]"
              ),
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="y", shape_sig="f32[2]->f32[2]"
              ),
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="z", shape_sig="f32[1]->f32[1]"
              ),
          ),
          cand=(
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="z", shape_sig="f32[1]->f32[1]"
              ),
              tdc.AnchorRecord(
                  op_class="matmul_conv", name="y", shape_sig="f32[2]->f32[2]"
              ),
          ),
          expected=[(0, 0), (1, 1), (2, None)],
      ),
      dict(
          testcase_name="empty_base",
          base=(),
          cand=(tdc.AnchorRecord(op_class="attention", name="a"),),
          expected=[(None, 0)],
      ),
      dict(
          testcase_name="empty_cand",
          base=(tdc.AnchorRecord(op_class="attention", name="a"),),
          cand=(),
          expected=[(0, None)],
      ),
  )
  def test_align_anchor_sequences_tie_breaks(
      self,
      base: Sequence[tdc.AnchorRecord],
      cand: Sequence[tdc.AnchorRecord],
      expected: Sequence[tuple[int | None, int | None]],
  ):
    self.assertEqual(expected, tdc.align_anchor_sequences(base, cand))

  def test_align_anchor_sequences_max_cells_guard(self):
    seq = [tdc.AnchorRecord(op_class="matmul_conv", name="a")] * 3
    self.assertLen(tdc.align_anchor_sequences(seq, seq, max_cells=9), 3)
    self.assertLen(tdc.align_anchor_sequences((), seq, max_cells=0), 3)
    with self.assertRaisesRegex(ValueError, "exceeds max_cells=8"):
      tdc.align_anchor_sequences(seq, seq, max_cells=8)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      tdc.align_anchor_sequences((), (), max_cells=-1)

  def test_accumulator_filters_non_positive_and_orders_keys(self):
    side = _build_side(
        _event(op_key="zero_dur", category="matmul_conv", duration_ps=0),
        _event(op_key="neg_dur", category="matmul_conv", duration_ps=-5),
        _event(
            op_key="zero_self",
            category="matmul_conv",
            self_ms=0,
            duration_ps=100,
        ),
        _event(
            op_key="sec_early",
            category="matmul_conv",
            start_ps=10,
            is_primary=False,
        ),
        _event(
            op_key="dup",
            category="matmul_conv",
            start_ps=200,
            program="first_prog",
        ),
        _event(
            op_key="same",
            category="attention",
            start_ps=200,
            program_id=None,
            program="p",
        ),
        _event(
            op_key="same",
            category="attention",
            start_ps=200,
            program_id="",
            program="p",
        ),
    )
    self.assertEqual(
        [("dup", "1"), ("same", None), ("same", ""), ("sec_early", "1")],
        [(anchor.name, anchor.program_id) for anchor in side.anchors],
    )

  def test_accumulator_keeps_first_seen_metadata_and_sums_time(self):
    side = _build_side(
        _event(
            op_key="dup",
            category="matmul_conv",
            self_ms=2,
            start_ps=500,
            is_primary=False,
            program="first_prog",
            op_name="first_scope",
            shape_sig="f32[2]->f32[2]",
            collective_kind="all-reduce",
        ),
        _event(
            op_key="dup",
            category="matmul_conv",
            self_ms=3,
            start_ps=200,
            is_primary=True,
            program="second_prog",
            op_name="second_scope",
            shape_sig="f32[9]->f32[9]",
            collective_kind="all-gather",
        ),
    )
    self.assertLen(side.anchors, 1)
    dup = side.anchors[0]
    self.assertEqual(5 * _MS, dup.self_time_ps)
    self.assertEqual(2, dup.event_count)
    self.assertEqual("first_prog", dup.program)
    self.assertEqual("first_scope", dup.scope)
    self.assertEqual("f32[2]->f32[2]", dup.shape_sig)
    self.assertIsNone(dup.collective_kind)
    self.assertEqual((0, 200, "first_prog", "dup", "1"), dup.order_key)

  def test_scope_rollup_regions_and_counts(self):
    base, cand = _build_rollup_sides()
    result = tdc.compute_diff_coverage(base, cand, trace_a="A", trace_b="B")
    self.assertNotIn("meta", result)
    self.assertEqual("A", result["trace_a"])
    self.assertEqual("B", result["trace_b"])
    self.assertEqual(
        [
            ("s", "scope_rollup"),
            ("(no scope)", "unmatched"),
            ("cand_only", "unmatched"),
        ],
        [(row["scope"], row["tier"]) for row in result["scope_regions"]],
    )
    shared_row = result["scope_regions"][0]
    self.assertEqual(3, shared_row["baseline_event_count"])
    self.assertEqual(2, shared_row["baseline_instruction_count"])
    self.assertEqual(-2.0, shared_row["delta_ms"])
    self.assertEqual(-2.0, result["anchor_pairs"][0]["delta_ms"])
    self.assertEqual(5, result["anchor_pairs"][0]["score"])

  def test_scope_rollup_summary_shares(self):
    base, cand = _build_rollup_sides()
    result = tdc.compute_diff_coverage(base, cand, trace_a="A", trace_b="B")
    summary = result["summary"]
    self.assertIsNotNone(summary)
    self.assertLen(summary, 17)
    self.assertAlmostEqual(0.4, summary["scope_shape_share"])
    self.assertAlmostEqual(0.3, summary["scope_rollup_share"])
    self.assertAlmostEqual(0.3, summary["unmatched_share"])
    self.assertAlmostEqual(0.7, summary["matched_share"])
    base_ss = summary["baseline_scope_shape_share"]
    base_unm = summary["baseline_unmatched_share"]
    cand_ss = summary["candidate_scope_shape_share"]
    cand_unm = summary["candidate_unmatched_share"]
    self.assertIsNotNone(base_ss)
    self.assertIsNotNone(base_unm)
    self.assertIsNotNone(cand_ss)
    self.assertIsNotNone(cand_unm)
    self.assertAlmostEqual(0.5, base_ss)
    self.assertAlmostEqual(0.1, base_unm)
    self.assertAlmostEqual(0.3, cand_ss)
    self.assertAlmostEqual(0.5, cand_unm)

  def test_anchor_pairs_sort_and_truncate_at_50(self):
    base_events = []
    cand_events = []
    for i in range(55):
      base_events.append(
          _event(
              op_key=f"dot.{i:02d}",
              category="matmul_conv",
              self_ms=1,
              start_ps=i,
              shape_sig=f"f32[{i}]->f32[{i}]",
          )
      )
      cand_events.append(
          _event(
              op_key=f"dot.{i:02d}",
              category="matmul_conv",
              self_ms=1 + i,
              start_ps=i,
              shape_sig=f"f32[{i}]->f32[{i}]",
          )
      )
    result = tdc.compute_diff_coverage(
        _build_side(*base_events),
        _build_side(*cand_events),
        trace_a="a",
        trace_b="b",
    )
    self.assertEqual(55, result["anchor_pair_count"])
    self.assertTrue(result["anchor_pairs_truncated"])
    self.assertLen(result["anchor_pairs"], 50)
    self.assertEqual("dot.54", result["anchor_pairs"][0]["baseline_name"])
    self.assertEqual("dot.05", result["anchor_pairs"][-1]["baseline_name"])

  def test_scope_regions_sort_and_truncate_at_50(self):
    base_events = [
        _event(
            op_key=f"add.{i:02d}",
            category="elementwise",
            self_ms=1 + i,
            op_name=f"scope.{i:02d}",
        )
        for i in range(55)
    ]
    result = tdc.compute_diff_coverage(
        _build_side(*base_events), _build_side(), trace_a="a", trace_b="b"
    )
    self.assertEqual(55, result["scope_region_count"])
    self.assertTrue(result["scope_regions_truncated"])
    self.assertLen(result["scope_regions"], 50)
    self.assertEqual("scope.54", result["scope_regions"][0]["scope"])
    self.assertEqual("scope.05", result["scope_regions"][-1]["scope"])

  def test_both_empty_null_reasons(self):
    empty = _build_side()
    both = tdc.compute_diff_coverage(empty, empty, trace_a="a", trace_b="b")
    self.assertIsNone(both["summary"])
    self.assertFalse(both["anchor_pairs_truncated"])
    self.assertFalse(both["scope_regions_truncated"])
    self.assertEqual(
        {
            "summary": (
                "no_busy_time: neither trace has positive XLA Ops self time"
            ),
            "coverage.baseline.tier_shares": (
                "no_busy_time: side has no positive XLA Ops self time"
            ),
            "coverage.baseline.anchor_tier_shares": (
                "no_anchor_ops: side has no positive anchor self time"
            ),
            "coverage.candidate.tier_shares": (
                "no_busy_time: side has no positive XLA Ops self time"
            ),
            "coverage.candidate.anchor_tier_shares": (
                "no_anchor_ops: side has no positive anchor self time"
            ),
            "coverage.combined.tier_shares": (
                "no_busy_time: side has no positive XLA Ops self time"
            ),
            "coverage.combined.anchor_tier_shares": (
                "no_anchor_ops: side has no positive anchor self time"
            ),
        },
        both["meta"]["null_reasons"],
    )

  def test_one_sided_empty_null_reasons(self):
    non_anchor = _build_side(
        _event(op_key="add", category="elementwise", self_ms=2, op_name="s")
    )
    one = tdc.compute_diff_coverage(
        _build_side(), non_anchor, trace_a="a", trace_b="b"
    )
    summary = one["summary"]
    self.assertIsNotNone(summary)
    self.assertIsNone(summary["baseline_scope_shape_share"])
    self.assertIsNone(summary["baseline_unmatched_share"])
    self.assertEqual(0.0, summary["candidate_scope_shape_share"])
    self.assertEqual(1.0, summary["candidate_unmatched_share"])
    self.assertCountEqual(
        [
            "coverage.baseline.tier_shares",
            "coverage.baseline.anchor_tier_shares",
            "coverage.candidate.anchor_tier_shares",
            "coverage.combined.anchor_tier_shares",
        ],
        one["meta"]["null_reasons"].keys(),
    )

  def test_large_picoseconds_uses_float_division(self):
    large_ps = (1 << 53) + 3
    expected_ms = large_ps / 1e9
    self.assertNotEqual(large_ps / _MS, expected_ms)
    side = _build_side(
        tdc.CoverageEvent(
            program_id="1",
            program="jit_step",
            op_key="dot.big",
            category="matmul_conv",
            op_name="mlp",
            shape_sig=None,
            collective_kind=None,
            start_ps=0,
            duration_ps=large_ps,
            self_time_ps=large_ps,
            is_primary=True,
        )
    )
    result = tdc.compute_diff_coverage(side, side, trace_a="a", trace_b="b")
    self.assertEqual(expected_ms, result["anchor_pairs"][0]["baseline_ms"])
    self.assertEqual(
        expected_ms, result["coverage"]["baseline"]["total_self_time_ms"]
    )
    summary = result["summary"]
    self.assertIsNotNone(summary)
    self.assertEqual(expected_ms, summary["baseline_total_ms"])

  def test_self_diff_matches_all_anchors(self):
    side = _build_side(
        _event(
            op_key="gmm.1",
            category="moe_grouped_matmul",
            self_ms=4,
            op_name="moe/gmm",
            shape_sig="bf16[8,8]->bf16[8,8]",
        ),
        _event(op_key="attn.1", category="attention", self_ms=6),
    )
    result = tdc.compute_diff_coverage(side, side, trace_a="r", trace_b="r")
    self.assertEqual(2, result["matched_anchor_count"])
    self.assertEqual(0, result["unmatched_baseline_anchor_count"])
    self.assertEqual(0, result["unmatched_candidate_anchor_count"])
    summary = result["summary"]
    self.assertIsNotNone(summary)
    self.assertAlmostEqual(0.4, summary["scope_shape_share"])
    self.assertAlmostEqual(0.6, summary["class_share"])
    self.assertAlmostEqual(1.0, summary["matched_share"])


if __name__ == "__main__":
  absltest.main()
