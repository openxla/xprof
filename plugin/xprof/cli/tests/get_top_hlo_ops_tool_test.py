"""Unit tests for get_top_hlo_ops_tool.

These tests verify that the tool correctly flattens the HLO OpProfile tree
and sorts operations by different criteria (Time, FLOPs, Memory).
"""

from collections.abc import Callable
import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_top_hlo_ops_tool
from xprof.protobuf import hlo_stats_pb2
from xprof.protobuf import op_profile_pb2


def _hlo_stats_bytes() -> bytes:
  """Returns a serialized HloStatsDatabase with three top-level ops."""
  db = hlo_stats_pb2.HloStatsDatabase()
  rows = [
      # (rank, name, category, self_time_us, flops, parent_op_name)
      (1, "fusion.53", "loop fusion", 300.0, 10.0, ""),
      (2, "convolution.1", "convolution", 200.0, 1000.0, ""),
      (3, "copy.2", "data formatting", 100.0, 50.0, ""),
      # Nested rows are time on another core and must not be ranked.
      (0, "sc_op.1", "sparse", 900.0, 9000.0, "fusion.53"),
  ]
  for rank, name, category, self_us, flops, parent in rows:
    record = db.hlo_stats_record.add()
    record.rank = rank
    record.hlo_expression = f"%{name} = f32[8] {category}(f32[8] %p0)"
    record.hlo_category = category
    record.occurrences = 4
    record.total_self_time_in_us = self_us
    record.flops_v2 = flops
    record.parent_op_name = parent
  return db.SerializeToString()


def _fetch_with(
    *,
    op_profile_error: Exception | None = None,
    op_profile_result: Any = (None, None),
    hlo_stats_error: Exception | None = None,
    hlo_stats_bytes: bytes | None = None,
) -> Callable[..., Any]:
  """Returns a fake `fetch` that serves op_profile and hlo_stats results.

  Args:
    op_profile_error: Error raised for op_profile fetches, if set.
    op_profile_result: Result returned for op_profile fetches.
    hlo_stats_error: Error raised for hlo_stats fetches, if set.
    hlo_stats_bytes: Serialized hlo_stats data; defaults to
      `_hlo_stats_bytes()`.
  """
  hlo_stats = _hlo_stats_bytes() if hlo_stats_bytes is None else hlo_stats_bytes

  def _fetch(tool_name, **unused_kwargs):
    if tool_name == "hlo_stats.json":
      if hlo_stats_error:
        raise hlo_stats_error
      return (None, hlo_stats)
    if op_profile_error:
      raise op_profile_error
    return op_profile_result

  return _fetch


class GetTopHloOpsToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(
        decorators.Cache, instance=True, spec_set=True
    )
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators,
            "get_cache",
            return_value=mock_cache,
            autospec=True,
        )
    )
    self.mock_client = mock.create_autospec(xprof_client.CachedXprofClient)
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            return_value=self.mock_client,
            autospec=True,
        )
    )

  def _create_fake_profile(self) -> op_profile_pb2.Profile:
    real_profile = op_profile_pb2.Profile()
    root = real_profile.by_category
    root.name = "root"
    root.metrics.raw_time = 1

    # Op 1: High Time, Low FLOPs, Med Memory
    op1 = root.children.add()
    op1.name = "Op1"
    op1.xla.SetInParent()
    op1.xla.category = "Fusion"
    op1.metrics.raw_time = 60_000_000_000  # 60ms
    op1.metrics.occurrences = 1
    op1.metrics.raw_flops = 100
    op1.metrics.raw_bytes_accessed_array.append(200)
    op1.xla.source_info.file_name = "/path/to/model.py"
    op1.xla.source_info.line_number = 42
    op1.xla.source_info.stack_frame = "main()\n"

    # Op 2: Med Time, High FLOPs, Low Memory
    op2 = root.children.add()
    op2.name = "Op2"
    op2.xla.SetInParent()
    op2.xla.category = "Convolution"
    op2.metrics.raw_time = 30_000_000_000  # 30ms
    op2.metrics.occurrences = 1
    op2.metrics.raw_flops = 1_000
    op2.metrics.raw_bytes_accessed_array.append(50)

    # Op 3: Low Time, Low FLOPs, High Memory
    op3 = root.children.add()
    op3.name = "Op3"
    op3.xla.SetInParent()
    op3.xla.category = "Tuple"
    op3.metrics.raw_time = 10_000_000_000  # 10ms
    op3.metrics.occurrences = 1
    op3.metrics.raw_flops = 10
    op3.metrics.raw_bytes_accessed_array.append(1_000)

    return real_profile

  def test_get_top_hlo_ops_by_time(self):
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result_json = get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=2)
    result = json.loads(result_json)

    self.assertNotIn("error", result)
    self.assertLen(result["top_by_time"], 2)
    self.assertEqual(result["top_by_time"][0]["name"], "root/Op1")
    self.assertEqual(result["top_by_time"][1]["name"], "root/Op2")
    self.mock_client.fetch.assert_called_with(
        tool_name="op_profile", session_id="test_session", format="pb"
    )

  def test_get_top_hlo_ops_by_flops(self):
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result_json = get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=2)
    result = json.loads(result_json)

    self.assertNotIn("error", result)
    self.assertLen(result["top_by_flops"], 2)
    self.assertEqual(result["top_by_flops"][0]["name"], "root/Op2")
    self.assertEqual(result["top_by_flops"][1]["name"], "root/Op1")

  def test_get_top_hlo_ops_by_bytes(self):
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result_json = get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=2)
    result = json.loads(result_json)

    self.assertNotIn("error", result)
    self.assertLen(result["top_by_bytes_accessed"], 2)
    self.assertEqual(result["top_by_bytes_accessed"][0]["name"], "root/Op3")
    self.assertEqual(result["top_by_bytes_accessed"][1]["name"], "root/Op1")

  def test_get_top_hlo_ops_limit_marks_truncation(self):
    self.mock_client.fetch.return_value = (
        None,
        self._create_fake_profile().SerializeToString(),
    )

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=2)
    )

    self.assertTrue(result["truncated"])
    self.assertEqual(result["total_records"], 3)
    self.assertEqual(result["returned_records"], 2)
    # 60 + 30 + 10 ms over all ops, not the 90 ms of the two returned rows.
    self.assertEqual(result["total_self_time_ms_all_records"], 100.0)

  @parameterized.named_parameters(
      ("limit_above_count", 10),
      ("limit_equals_count", 3),
      ("no_limit", 0),
  )
  def test_get_top_hlo_ops_limit_not_truncated(self, limit):
    self.mock_client.fetch.return_value = (
        None,
        self._create_fake_profile().SerializeToString(),
    )

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=limit)
    )

    self.assertFalse(result["truncated"])
    self.assertEqual(result["total_records"], 3)
    self.assertEqual(result["returned_records"], 3)
    self.assertEqual(result["total_self_time_ms_all_records"], 100.0)

  def test_get_top_hlo_ops_no_ops(self):
    real_profile = op_profile_pb2.Profile()
    real_profile.by_category.metrics.raw_time = 0

    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result_json = get_top_hlo_ops_tool.get_top_hlo_ops("test_session")
    result = json.loads(result_json)

    self.assertEqual(result["top_by_time"], [])
    self.assertEqual(result["total_matched"], 0)
    self.assertFalse(result["truncated"])
    self.assertEqual(result["total_records"], 0)

  def test_get_top_hlo_ops_fetch_error(self):
    self.mock_client.fetch.return_value = None

    with self.assertRaises(RuntimeError) as cm:
      get_top_hlo_ops_tool.get_top_hlo_ops("test_session")
    self.assertIn("Failed to fetch op_profile", str(cm.exception))

  def test_get_top_hlo_ops_missing_op_profile_returns_no_data(self):
    self.mock_client.fetch.side_effect = Exception(
        "/XprofAnalysisService.GetProfileData to [::1]:4501 : APP_ERROR(5)"
        " op_profile not found"
    )

    result = json.loads(get_top_hlo_ops_tool.get_top_hlo_ops("test_session"))

    self.assertEqual(result["status"], "NO_DATA")
    self.assertIn("op_profile not found", result["error"])
    self.assertEqual(result["top_by_time"], [])
    self.assertEqual(result["top_by_flops"], [])
    self.assertEqual(result["top_by_bytes_accessed"], [])
    self.assertEqual(result["total_matched"], 0)
    self.assertEqual(result["total_records"], 0)
    self.assertFalse(result["truncated"])

  def test_get_top_hlo_ops_other_rpc_error_raises(self):
    self.mock_client.fetch.side_effect = Exception(
        "/XprofAnalysisService.GetProfileData to [::1]:4501 : DEADLINE_EXCEEDED"
    )

    with self.assertRaises(RuntimeError) as cm:
      get_top_hlo_ops_tool.get_top_hlo_ops("test_session")
    self.assertIn("Error fetching top HLO ops", str(cm.exception))

  def test_get_top_hlo_ops_source_info(self):
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=1)
    )
    op = result["top_by_time"][0]
    self.assertEqual(op["source_file"], "/path/to/model.py")
    self.assertEqual(op["source_line"], 42)
    self.assertEqual(op["stack_frame"], "main()\n")

  def _fetch_profile_with_long_stack(self) -> str:
    """Sets the fake profile with a 10-frame stack on Op1; returns the stack."""
    profile = self._create_fake_profile()
    stack = "\n".join(f"/src/layer_{i}.py:{i}:0" for i in range(10))
    profile.by_category.children[0].xla.source_info.stack_frame = stack
    self.mock_client.fetch.return_value = (None, profile.SerializeToString())
    return stack

  def test_summary_shortens_long_stack_frame(self):
    stack = self._fetch_profile_with_long_stack()

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=1)
    )

    self.assertEqual(result["detail"], "summary")
    self.assertEqual(
        result["top_by_time"][0]["stack_frame"].splitlines(),
        stack.splitlines()[:3]
        + [
            f"... (7 more frames, {len(stack)} characters in total; pass"
            " --detail=full for the complete stack)"
        ],
    )

  @parameterized.named_parameters(
      (
          "long_frames_drop_whole_frames",
          ["a" * 300, "b" * 300, "c" * 10, "d" * 10],
          ["a" * 300],
          "3 more frames, 623 characters in total",
      ),
      (
          "few_long_frames_count_dropped_frames",
          ["a" * 300, "b" * 300],
          ["a" * 300],
          "1 more frames, 601 characters in total",
      ),
      (
          "first_frame_too_long_is_cut",
          ["a" * 600, "b"],
          ["a" * 512],
          "first frame cut, 1 more frames, 602 characters in total",
      ),
  )
  def test_shorten_stack_frame_counts_left_out_frames(
      self, frames, expected_kept, expected_marker
  ):
    result = get_top_hlo_ops_tool._shorten_stack_frame("\n".join(frames))

    self.assertEqual(
        result.splitlines(),
        expected_kept
        + [
            f"... ({expected_marker}; pass --detail=full for the complete"
            " stack)"
        ],
    )

  def test_full_detail_keeps_long_stack_frame(self):
    stack = self._fetch_profile_with_long_stack()

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", limit=1, detail="full"
        )
    )

    self.assertEqual(result["top_by_time"][0]["stack_frame"], stack)

  def test_max_rows_caps_rows_over_all_lists(self):
    self.mock_client.fetch.return_value = (
        None,
        self._create_fake_profile().SerializeToString(),
    )

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", limit=3, max_rows=4
        )
    )

    self.assertEqual(
        {
            key: [op["name"] for op in result[key]]
            for key in ("top_by_time", "top_by_flops", "top_by_bytes_accessed")
        },
        {
            "top_by_time": ["root/Op1", "root/Op2"],
            "top_by_flops": ["root/Op2"],
            "top_by_bytes_accessed": ["root/Op3"],
        },
    )
    self.assertEqual(
        (result["truncated"], result["returned_records"]), (True, 2)
    )

  @parameterized.named_parameters(
      ("negative_max_rows", {"max_rows": -1}, "max_rows must be"),
      ("unknown_detail", {"detail": "compact"}, "detail must be"),
  )
  def test_invalid_arguments_raise(self, kwargs, message):
    with self.assertRaisesRegex(ValueError, message):
      get_top_hlo_ops_tool.get_top_hlo_ops("test_session", **kwargs)

  def test_get_top_hlo_ops_category_filter(self):
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", limit=10, category_filter="Convolution"
        )
    )
    self.assertLen(result["top_by_time"], 1)
    self.assertEqual(result["top_by_time"][0]["name"], "root/Op2")

  def test_get_top_hlo_ops_custom_call_provenance(self):
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.metrics.raw_time = 1000000000

    child = root.children.add()
    child.name = "IDLE"
    child.metrics.raw_time = 1000000000
    child.metrics.raw_flops = 0
    child.xla.category = "custom-call"
    child.xla.provenance = "pallas_call"

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=5)
    )
    self.assertLen(result["top_by_time"], 1)
    op = result["top_by_time"][0]
    self.assertEqual(op["name"], "IDLE [pallas_call]")
    self.assertIsNone(op["flops"])
    self.assertIsNone(op["bytes_accessed"])
    self.assertEqual(op["flops_provenance"], "opaque_custom_call")
    # Opaque custom calls with None FLOPs/bytes must be excluded from
    # FLOP/byte rankings.
    self.assertEmpty(result["top_by_flops"])
    self.assertEmpty(result["top_by_bytes_accessed"])
    self.assertIn("guidance", result)
    self.assertIn("excluded from top_by_flops", result["guidance"])

  def test_get_top_hlo_ops_custom_call_derived_from_shapes(self):
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.metrics.raw_time = 1000000000

    child = root.children.add()
    child.name = "%custom-call.1"
    child.metrics.raw_time = 1000000000
    child.metrics.raw_flops = 0
    child.xla.category = "custom-call"
    child.xla.expression = (
        "%custom-call.1 = bf16[4,4096,4096] custom-call("
        "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
    )

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=5)
    )
    self.assertLen(result["top_by_time"], 1)
    self.assertLen(result["top_by_flops"], 1)
    self.assertLen(result["top_by_bytes_accessed"], 1)
    op = result["top_by_flops"][0]
    self.assertEqual(op["flops_provenance"], "derived_from_shapes")
    self.assertNotIn("guidance", result)

  def test_get_top_hlo_ops_fusion_with_custom_call_operand_keeps_cost_model(
      self,
  ):
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.metrics.raw_time = 1_000_000_000

    child = root.children.add()
    child.name = "%fusion.1"
    child.metrics.raw_time = 1_000_000_000
    child.metrics.occurrences = 1
    child.metrics.raw_flops = 10_000
    child.metrics.raw_bytes_accessed_array.append(2_048)
    child.xla.category = "loop fusion"
    child.xla.expression = (
        "%fusion.1 = f32[8] fusion(f32[8] %custom-call.1, f32[8] %p0)"
    )

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=5)
    )
    self.assertLen(result["top_by_time"], 1)
    self.assertLen(result["top_by_flops"], 1)
    self.assertLen(result["top_by_bytes_accessed"], 1)
    op = result["top_by_time"][0]
    self.assertEqual(op["flops_provenance"], "xla_cost_model")
    self.assertEqual(op["flops"], 10_000.0)
    self.assertEqual(op["bytes_accessed"], 2_048.0)
    self.assertNotIn("guidance", result)

  def test_get_top_hlo_ops_excludes_idle_from_flops_and_bytes(self):
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.metrics.raw_time = 2000000000

    child1 = root.children.add()
    child1.name = "IDLE"
    child1.metrics.raw_time = 1500000000
    child1.metrics.raw_flops = 0
    child1.metrics.raw_bytes_accessed_array.append(0)
    child1.xla.category = "idle"

    child2 = root.children.add()
    child2.name = "%multiply.1"
    child2.metrics.raw_time = 500000000
    child2.metrics.raw_flops = 10000
    child2.metrics.raw_bytes_accessed_array.append(2048)
    child2.xla.category = "Elementwise"

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=5)
    )
    time_names = [op["name"] for op in result["top_by_time"]]
    self.assertIn("IDLE", time_names)

    flop_names = [op["name"] for op in result["top_by_flops"]]
    self.assertNotIn("IDLE", flop_names)
    self.assertIn("%multiply.1", flop_names)

    byte_names = [op["name"] for op in result["top_by_bytes_accessed"]]
    self.assertNotIn("IDLE", byte_names)
    self.assertIn("%multiply.1", byte_names)

  def test_missing_hlo_returns_clean_diagnostic(self):
    """Verifies trace without HLO raises FileNotFoundError."""
    self.mock_client.fetch.return_value = (None, None)
    with self.assertRaises(FileNotFoundError) as cm:
      get_top_hlo_ops_tool.get_top_hlo_ops("session_without_hlo")
    self.assertIn("No HLO op_profile found in trace", str(cm.exception))

  def test_excludes_duplicate_wrapper_nodes_and_preserves_fusion_leaves(self):
    """Verifies '<op> and its duplicate(s)' wrappers are excluded while children and fusion leaves are emitted."""
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.name = "by_category"
    root.metrics.raw_time = 3_000_000_000

    cat = root.children.add()
    cat.name = "convolution"
    cat.metrics.raw_time = 3_000_000_000

    # Grouping wrapper node with xla set and raw_time > 0
    # (like op_profile_builder.cc:116)
    dup_wrapper = cat.children.add()
    dup_wrapper.name = "%convolution.1 and its duplicate(s)"
    dup_wrapper.xla.SetInParent()
    dup_wrapper.xla.category = "convolution"
    dup_wrapper.metrics.raw_time = 2_000_000_000
    dup_wrapper.metrics.raw_flops = 20_000

    dup_child1 = dup_wrapper.children.add()
    dup_child1.name = "%convolution.1"
    dup_child1.xla.SetInParent()
    dup_child1.xla.category = "convolution"
    dup_child1.metrics.raw_time = 1_200_000_000
    dup_child1.metrics.raw_flops = 12_000

    dup_child2 = dup_wrapper.children.add()
    dup_child2.name = "%convolution.2"
    dup_child2.xla.SetInParent()
    dup_child2.xla.category = "convolution"
    dup_child2.metrics.raw_time = 800_000_000
    dup_child2.metrics.raw_flops = 8_000

    # Fusion node whose children have raw_time == 0 (must be emitted as leaf)
    fusion_node = cat.children.add()
    fusion_node.name = "%fusion.5"
    fusion_node.xla.SetInParent()
    fusion_node.xla.category = "fusion"
    fusion_node.metrics.raw_time = 1_000_000_000
    fusion_node.metrics.raw_flops = 5_000
    sub_instr = fusion_node.children.add()
    sub_instr.name = "%add.1"
    sub_instr.xla.SetInParent()
    sub_instr.xla.category = "add"
    sub_instr.metrics.raw_time = 0

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())
    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=10)
    )
    names = [op["name"] for op in result["top_by_time"]]
    self.assertFalse(
        any("and its duplicate(s)" in n for n in names),
        f"Expected no 'and its duplicate(s)' rows, got: {names}",
    )
    self.assertEqual(
        names,
        [
            "by_category/convolution/%convolution.1",
            "by_category/convolution/%fusion.5",
            "by_category/convolution/%convolution.2",
        ],
    )

  def test_get_top_hlo_ops_op_name_filter_before_limit(self):
    """Verifies op_name filters before limit truncation so low-rank ops return."""
    real_profile = self._create_fake_profile()
    fake_bytes = real_profile.SerializeToString()
    self.mock_client.fetch.return_value = (None, fake_bytes)

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", limit=1, op_name="Op3"
        )
    )
    self.assertEqual(result["total_matched"], 1)
    self.assertLen(result["top_by_time"], 1)
    self.assertEqual(result["top_by_time"][0]["name"], "root/Op3")

  def test_get_top_hlo_ops_op_name_base_prefix_and_percent_strip(self):
    """Verifies op_name matches %-prefixed and .N-suffixed HLO ops with source info."""
    profile = op_profile_pb2.Profile()
    root = profile.by_category
    root.name = "fusion"
    root.metrics.raw_time = 1000000000

    child = root.children.add()
    child.name = "%broadcast_select_fusion.4"
    child.metrics.raw_time = 100000000
    child.xla.category = "fusion"
    child.xla.source_info.file_name = "jax/experimental/pallas/ops.py"
    child.xla.source_info.line_number = 128
    child.xla.source_info.stack_frame = "run_step -> pallas_call"

    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", op_name="broadcast_select_fusion"
        )
    )
    self.assertEqual(result["total_matched"], 1)
    op = result["top_by_time"][0]
    self.assertEqual(op["name"], "fusion/%broadcast_select_fusion.4")
    self.assertEqual(op["source_file"], "jax/experimental/pallas/ops.py")
    self.assertEqual(op["source_line"], 128)
    self.assertEqual(op["stack_frame"], "run_step -> pallas_call")

  def _fetched_tools(self):
    return [
        c.kwargs["tool_name"] for c in self.mock_client.fetch.call_args_list
    ]

  @parameterized.named_parameters(
      dict(
          testcase_name="rpc_not_found_status",
          error_factory=lambda: RPCException("op_profile not found", 5),
      ),
      dict(
          testcase_name="rpc_not_found_other_message",
          error_factory=lambda: RPCException("missing profile data", 5),
      ),
      dict(
          testcase_name="missing_op_profile_message",
          error_factory=lambda: Exception(
              "/XprofAnalysisService.GetProfileData : APP_ERROR(5)"
              " op_profile not found"
          ),
      ),
  )
  def test_op_profile_not_found_falls_back_to_hlo_stats(self, error_factory):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_error=error_factory()
    )

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", limit=2)
    )

    self.assertContainsSubset(
        {
            "source": "hlo_stats",
            "top_by_bytes_accessed": [],
            "unavailable_metrics": ["bytes_accessed"],
            "truncated": True,
            "total_records": 3,
            "total_self_time_ms_all_records": 0.6,
        },
        result,
    )
    self.assertIn("op_profile is unavailable", result["note"])
    self.assertEqual(
        {
            "top_by_time": [
                (op["name"], op["total_self_time_ms"])
                for op in result["top_by_time"]
            ],
            "top_by_flops": [op["name"] for op in result["top_by_flops"]],
        },
        {
            "top_by_time": [("fusion.53", 0.3), ("convolution.1", 0.2)],
            "top_by_flops": ["convolution.1", "copy.2"],
        },
    )
    self.assertEqual(self._fetched_tools(), ["op_profile", "hlo_stats.json"])

  def test_empty_op_profile_falls_back_to_hlo_stats_with_filters(self):
    self.mock_client.fetch.side_effect = _fetch_with()

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session",
            category_filter="Convolution",
            op_name="%convolution",
        )
    )

    self.assertEqual(result["source"], "hlo_stats")
    self.assertEqual(
        [op["name"] for op in result["top_by_time"]], ["convolution.1"]
    )
    self.assertEqual(
        self._fetched_tools(),
        ["op_profile", "hlo_op_profile.json", "hlo_stats.json"],
    )

  def test_op_profile_available_does_not_use_hlo_stats(self):
    self.mock_client.fetch.return_value = (
        None,
        self._create_fake_profile().SerializeToString(),
    )

    result = json.loads(get_top_hlo_ops_tool.get_top_hlo_ops("test_session"))

    self.assertNotIn("source", result)
    self.assertEqual(result["metric_semantics"]["source"], "op_profile")
    self.assertEqual(self._fetched_tools(), ["op_profile"])

  @parameterized.named_parameters(
      dict(
          testcase_name="rpc_not_found_and_hlo_stats_rpc_error",
          op_error_factory=lambda: RPCException("op_profile not found", 5),
          hlo_error_factory=lambda: RPCException("hlo_stats not found", 5),
          hlo_stats_bytes=None,
          expected_op_error="op_profile not found",
          expected_hlo_error="hlo_stats not found",
      ),
      dict(
          testcase_name="message_match_and_empty_hlo_stats",
          op_error_factory=lambda: Exception(
              "/XprofAnalysisService.GetProfileData : APP_ERROR(5)"
              " op_profile not found"
          ),
          hlo_error_factory=lambda: None,
          hlo_stats_bytes=b"",
          expected_op_error="op_profile not found",
          expected_hlo_error="No HLO stats records found",
      ),
  )
  def test_op_profile_and_hlo_stats_missing_returns_no_data(
      self,
      op_error_factory,
      hlo_error_factory,
      hlo_stats_bytes,
      expected_op_error,
      expected_hlo_error,
  ):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_error=op_error_factory(),
        hlo_stats_error=hlo_error_factory(),
        hlo_stats_bytes=hlo_stats_bytes,
    )

    result = json.loads(get_top_hlo_ops_tool.get_top_hlo_ops("test_session"))

    self.assertContainsSubset(
        {
            "status": "NO_DATA",
            "top_by_time": [],
            "top_by_flops": [],
            "top_by_bytes_accessed": [],
            "total_matched": 0,
            "total_records": 0,
            "returned_records": 0,
            "total_self_time_ms_all_records": 0.0,
            "truncated": False,
        },
        result,
    )
    self.assertRegex(
        result["error"],
        f"(?s){expected_op_error}.*hlo_stats fallback also failed.*"
        f"{expected_hlo_error}",
    )
    self.assertEqual(self._fetched_tools(), ["op_profile", "hlo_stats.json"])

  @parameterized.named_parameters(
      dict(
          testcase_name="rpc_deadline_exceeded",
          error_factory=lambda: RPCException("deadline exceeded", 4),
          expected_regex="deadline exceeded",
      ),
      dict(
          testcase_name="non_rpc_backend_error",
          error_factory=lambda: Exception("INTERNAL: backend crashed"),
          expected_regex="backend crashed",
      ),
  )
  def test_other_op_profile_error_raises_runtime_error_without_fallback(
      self, error_factory, expected_regex
  ):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_error=error_factory()
    )

    with self.assertRaisesRegex(RuntimeError, expected_regex):
      get_top_hlo_ops_tool.get_top_hlo_ops("test_session")
    self.assertEqual(self._fetched_tools(), ["op_profile"])

  def test_file_not_found_re_raises_without_fallback(self):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_error=FileNotFoundError("Path not found: /nonexistent")
    )

    with self.assertRaisesRegex(FileNotFoundError, "Path not found"):
      get_top_hlo_ops_tool.get_top_hlo_ops("/nonexistent")
    self.assertEqual(self._fetched_tools(), ["op_profile"])

  def test_generic_rpc_not_found_and_hlo_stats_error_re_raises_rpc_error(self):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_error=RPCException("session not found", 5),
        hlo_stats_error=RPCException("session not found", 5),
    )

    with self.assertRaisesRegex(RPCException, "session not found"):
      get_top_hlo_ops_tool.get_top_hlo_ops("missing_session")
    self.assertEqual(self._fetched_tools(), ["op_profile", "hlo_stats.json"])

  @parameterized.named_parameters(
      dict(testcase_name="tuple_empty_bytes", op_profile_result=(0, b"")),
      dict(testcase_name="tuple_empty_str", op_profile_result=(0, "")),
      dict(testcase_name="tuple_none", op_profile_result=(0, None)),
      dict(testcase_name="raw_empty_bytes", op_profile_result=b""),
  )
  def test_empty_op_profile_and_failed_hlo_stats_raises_file_not_found(
      self, op_profile_result
  ):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_result=op_profile_result,
        hlo_stats_error=RuntimeError("hlo_stats unavailable"),
    )

    with self.assertRaisesRegex(
        FileNotFoundError,
        r"No HLO op_profile found.*The hlo_stats fallback also failed:.*"
        r"hlo_stats unavailable",
    ):
      get_top_hlo_ops_tool.get_top_hlo_ops("empty_session")
    self.assertEqual(
        self._fetched_tools(),
        ["op_profile", "hlo_op_profile.json", "hlo_stats.json"],
    )

  def test_none_op_profile_and_failed_hlo_stats_raises_runtime_error(self):
    self.mock_client.fetch.side_effect = _fetch_with(
        op_profile_result=None,
        hlo_stats_error=RuntimeError("hlo_stats unavailable"),
    )

    with self.assertRaisesRegex(
        RuntimeError,
        r"Failed to fetch op_profile: None\..*The hlo_stats fallback also"
        r" failed:.*hlo_stats unavailable",
    ):
      get_top_hlo_ops_tool.get_top_hlo_ops("none_session")
    self.assertEqual(
        self._fetched_tools(),
        ["op_profile", "hlo_op_profile.json", "hlo_stats.json"],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="positive_int",
          op_name_arg=123,
          raw_time=100000000,
          expected_name="fusion/123",
      ),
      dict(
          testcase_name="zero_int_zero_time",
          op_name_arg=0,
          raw_time=0,
          expected_name="fusion/0",
      ),
  )
  def test_get_top_hlo_ops_op_name_accepts_non_string(
      self, op_name_arg, raw_time, expected_name
  ):
    profile = op_profile_pb2.Profile(
        by_category=op_profile_pb2.Node(
            name="fusion",
            metrics=op_profile_pb2.Metrics(raw_time=1_000_000_000),
            children=[
                op_profile_pb2.Node(
                    name=str(op_name_arg),
                    metrics=op_profile_pb2.Metrics(raw_time=raw_time),
                    xla=op_profile_pb2.Node.XLAInstruction(category="fusion"),
                ),
                op_profile_pb2.Node(
                    name="other_op",
                    metrics=op_profile_pb2.Metrics(raw_time=500_000_000),
                    xla=op_profile_pb2.Node.XLAInstruction(category="fusion"),
                ),
            ],
        )
    )
    self.mock_client.fetch.return_value = (None, profile.SerializeToString())

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops(
            "test_session", op_name=op_name_arg
        )
    )
    self.assertEqual(result["total_matched"], 1)
    self.assertEqual(result["top_by_time"][0]["name"], expected_name)

  def test_hlo_stats_fallback_applies_zero_op_name_filter(self):
    self.mock_client.fetch.side_effect = _fetch_with()

    result = json.loads(
        get_top_hlo_ops_tool.get_top_hlo_ops("test_session", op_name=0)
    )

    self.assertEqual(result["source"], "hlo_stats")
    self.assertEqual(result["total_matched"], 0)


class RPCException(Exception):  # pylint: disable=g-bad-exception-name
  """Stand-in for an RPC library exception, matched by class name."""

  def __init__(self, message: str, application_error: int):
    super().__init__(message)
    self.application_error = application_error


if __name__ == "__main__":
  absltest.main()
