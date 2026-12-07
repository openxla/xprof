"""Unit tests for get_top_hlo_ops_tool.

These tests verify that the tool correctly flattens the HLO OpProfile tree
and sorts operations by different criteria (Time, FLOPs, Memory).
"""

import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_top_hlo_ops_tool
from xprof.protobuf import op_profile_pb2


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


if __name__ == "__main__":
  absltest.main()
