"""Unit tests for get_hlo_stats_tool.

These tests verify that get_hlo_stats parses the hlo_stats tool response
correctly, handles sorting by different metrics, supports Markdown and JSON
formatting, and has proper error response paths.
"""

import io
import json
import pathlib
import sys
from unittest import mock

from google.protobuf import json_format

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal import shape_groups
from xprof.cli.internal.oss import xprof_client
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.tools import get_hlo_stats_tool
from xprof.protobuf import hlo_stats_pb2


class GetHloStatsToolTest(parameterized.TestCase):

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
            spec_set=True,
        )
    )
    self.mock_client = mock.create_autospec(
        xprof_client.CachedXprofClient, instance=True, spec_set=True
    )
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            return_value=self.mock_client,
            autospec=True,
            spec_set=True,
        )
    )

  def _create_fake_database(self) -> hlo_stats_pb2.HloStatsDatabase:
    db = hlo_stats_pb2.HloStatsDatabase()

    # Record 1: Self Time = 1000us, occurrences = 10, category = Convolution
    r1 = db.hlo_stats_record.add()
    r1.rank = 1
    r1.program_id = 1111111111111111111
    r1.hlo_category = "Convolution"
    r1.hlo_expression = "%convolution.1 = ... calls=conv_sub"
    r1.tf_op_name = "conv2d"
    r1.occurrences = 10
    r1.total_time_in_us = 1200.0
    r1.avg_time_in_us = 120.0
    r1.total_self_time_in_us = 1000.0
    r1.avg_self_time_in_us = 100.0
    r1.total_self_time_as_fraction = 0.5
    r1.measured_flop_rate = 0.8
    r1.flops_v2 = 500.0
    r1.measured_memory_bw = 50.0
    r1.bound_by = "Compute"
    r1.source_info.file_name = "model.py"
    r1.source_info.line_number = 42

    # Record 2: Self Time = 800us, occurrences = 5, category = Fusion
    r2 = db.hlo_stats_record.add()
    r2.rank = 2
    r2.program_id = 2222222222222222222
    r2.hlo_category = "Fusion"
    r2.hlo_expression = "%fusion.2 = ... calls=fusion_sub"
    r2.tf_op_name = "gelu"
    r2.occurrences = 5
    r2.total_time_in_us = 900.0
    r2.avg_time_in_us = 180.0
    r2.total_self_time_in_us = 800.0
    r2.avg_self_time_in_us = 160.0
    r2.total_self_time_as_fraction = 0.4
    r2.measured_flop_rate = 0.2
    r2.flops_v2 = 100.0
    r2.measured_memory_bw = 80.0
    r2.bound_by = "HBM"

    # Record 3: Self Time = 200us, occurrences = 20, category = Tuple
    r3 = db.hlo_stats_record.add()
    r3.rank = 3
    r3.program_id = 3333333333333333333
    r3.hlo_category = "Tuple"
    r3.hlo_expression = "%tuple.3 = tuple()"
    r3.tf_op_name = ""
    r3.occurrences = 20
    r3.total_time_in_us = 200.0
    r3.avg_time_in_us = 10.0
    r3.total_self_time_in_us = 200.0
    r3.avg_self_time_in_us = 10.0
    r3.total_self_time_as_fraction = 0.1
    r3.measured_flop_rate = 0.0
    r3.flops = 10  # Test fallback to flops
    r3.measured_memory_bw = 10.0
    r3.bound_by = "Unknown"

    return db

  def test_get_hlo_stats_json_default(self):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    result = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result)["records"]

    self.assertLen(records, 3)
    self.assertEqual(records[0]["op_name"], "convolution.1")
    self.assertEqual(records[1]["op_name"], "fusion.2")
    self.assertEqual(records[2]["op_name"], "tuple.3")
    self.assertEqual(records[0]["self_time_percent"], 50.0)
    self.assertEqual(records[0]["source_file"], "model.py")
    self.assertEqual(records[0]["source_line"], 42)

  def test_get_hlo_stats_bypass_cache_forwarded(self):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    get_hlo_stats_tool.get_hlo_stats("session_123", bypass_cache=True)
    self.mock_client.fetch.assert_called_with(
        tool_name="hlo_stats.json",
        session_id="session_123",
        format="json",
        tqx="out:pb",
        bypass_cache=True,
    )

  def test_json_fallback_parsing(self):
    db = self._create_fake_database()
    json_str = json_format.MessageToJson(db)
    self.mock_client.fetch.return_value = (None, json_str.encode("utf-8"))

    result_str = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 3)
    self.assertEqual(records[0]["op_name"], "convolution.1")

  def test_direct_return_value_non_tuple(self):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = db.SerializeToString()

    result_str = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 3)
    self.assertEqual(records[0]["op_name"], "convolution.1")

  def test_op_name_fallback(self):
    db = hlo_stats_pb2.HloStatsDatabase()
    r = db.hlo_stats_record.add()
    r.rank = 1
    r.program_id = 100
    r.hlo_category = "Custom"
    r.hlo_expression = (
        "custom_op_instruction_without_standard_hlo_format_that_is_very_long"
    )
    r.total_self_time_in_us = 500.0

    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    result_str = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 1)
    self.assertEqual(
        records[0]["op_name"],
        "custom_op_instruction_without_standard_hlo_format_that_is_very_long"[
            :80
        ],
    )

  def test_op_name_regex_no_redos_on_multiple_percents(self):
    db = hlo_stats_pb2.HloStatsDatabase()
    r = db.hlo_stats_record.add()
    r.rank = 1
    r.program_id = 100
    r.hlo_category = "Custom"
    r.hlo_expression = "%foo %bar %baz %qux = f32[10] add(%foo, %bar)"
    r.total_self_time_in_us = 500.0

    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    result_str = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 1)
    # %qux is the single token immediately preceding ' =' without internal '%'
    self.assertEqual(records[0]["op_name"], "qux")

  @parameterized.named_parameters(
      ("self_time", "self_time", ["convolution.1", "fusion.2", "tuple.3"]),
      ("total_time", "total_time", ["convolution.1", "fusion.2", "tuple.3"]),
      ("occurrences", "occurrences", ["tuple.3", "convolution.1", "fusion.2"]),
      ("flops", "flops", ["convolution.1", "fusion.2", "tuple.3"]),
      ("bandwidth", "bandwidth", ["fusion.2", "convolution.1", "tuple.3"]),
  )
  def test_sorting(self, sort_by, expected_order):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    result_str = get_hlo_stats_tool.get_hlo_stats(
        "session_123", sort_by=sort_by
    )
    records = json.loads(result_str)["records"]
    actual_order = [r["op_name"] for r in records]
    self.assertEqual(actual_order, expected_order)

  def test_category_filter(self):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    result_str = get_hlo_stats_tool.get_hlo_stats(
        "session_123", category_filter="Convolution"
    )
    records = json.loads(result_str)["records"]
    self.assertLen(records, 1)
    self.assertEqual(records[0]["op_name"], "convolution.1")

  def test_limit_marks_truncation_and_keeps_totals(self):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    payload = json.loads(
        get_hlo_stats_tool.get_hlo_stats("session_123", limit=2)
    )

    self.assertLen(payload["records"], 2)
    self.assertTrue(payload["truncated"])
    self.assertEqual(payload["total_records"], 3)
    self.assertEqual(payload["returned_records"], 2)
    # 1000 + 800 + 200 us over all rows, not the 1800 us of the two rows.
    self.assertEqual(payload["total_self_time_ms_all_records"], 2.0)

  @parameterized.named_parameters(
      ("limit_above_count", 20),
      ("limit_equals_count", 3),
      ("no_limit", 0),
  )
  def test_limit_not_truncated(self, limit):
    db = self._create_fake_database()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    payload = json.loads(
        get_hlo_stats_tool.get_hlo_stats("session_123", limit=limit)
    )

    self.assertLen(payload["records"], 3)
    self.assertFalse(payload["truncated"])
    self.assertEqual(payload["total_records"], 3)
    self.assertEqual(payload["returned_records"], 3)
    self.assertEqual(payload["total_self_time_ms_all_records"], 2.0)

  def test_total_self_time_excludes_nested_rows(self):
    db = self._create_database_with_nested()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    payload = json.loads(
        get_hlo_stats_tool.get_hlo_stats(
            "session_123", include_nested=True, limit=1
        )
    )

    self.assertTrue(payload["truncated"])
    self.assertEqual(payload["total_records"], 3)
    self.assertEqual(payload["top_level_records"], 2)
    self.assertEqual(payload["returned_records"], 1)
    # 800 + 200 us of top-level rows; the 500 us SparseCore row is excluded.
    self.assertEqual(payload["total_self_time_ms_all_records"], 1.0)

  def test_error_fetch_failure(self):
    self.mock_client.fetch.side_effect = RuntimeError("Connection Refused")

    with self.assertRaises(RuntimeError) as cm:
      get_hlo_stats_tool.get_hlo_stats("session_123")
    self.assertIn("Connection Refused", str(cm.exception))

  def test_error_empty_result(self):
    self.mock_client.fetch.return_value = None

    with self.assertRaises(RuntimeError) as cm:
      get_hlo_stats_tool.get_hlo_stats("session_123")
    self.assertIn("Failed to fetch hlo_stats", str(cm.exception))

  def test_get_hlo_stats_datatable_json_success(self):
    datatable_json = {
        "cols": [
            {"id": "rank", "label": "Rank", "type": "number"},
            {"id": "program_id", "label": "Program ID", "type": "number"},
            {"id": "hlo_category", "label": "Category", "type": "string"},
            {
                "id": "hlo_expression",
                "label": "HLO Expression",
                "type": "string",
            },
            {"id": "tf_op_name", "label": "TF Op Name", "type": "string"},
            {"id": "occurrences", "label": "Occurrences", "type": "number"},
            {
                "id": "total_time_in_us",
                "label": "Total Time (us)",
                "type": "number",
            },
            {
                "id": "total_self_time_in_us",
                "label": "Total Self Time (us)",
                "type": "number",
            },
            {
                "id": "total_self_time_as_fraction",
                "label": "Fraction",
                "type": "number",
            },
            {
                "id": "measured_flop_rate",
                "label": "FLOP Rate",
                "type": "number",
            },
            {"id": "flops", "label": "FLOPs", "type": "number"},
            {
                "id": "measured_memory_bw",
                "label": "Memory BW",
                "type": "number",
            },
            {"id": "bound_by", "label": "Bound By", "type": "string"},
            {"id": "source_file", "label": "Source File", "type": "string"},
            {"id": "source_line", "label": "Source Line", "type": "number"},
        ],
        "rows": [
            {
                "c": [
                    {"v": 1},
                    {"v": 11111},
                    {"v": "Convolution"},
                    {"v": "%convolution.1 = ..."},
                    {"v": "conv2d"},
                    {"v": 10},
                    {"v": 1200.0},
                    {"v": 1000.0},
                    {"v": 0.5},
                    {"v": 0.8},
                    {"v": 500.0},
                    {"v": 50.0},
                    {"v": "Compute"},
                    {"v": "model.py"},
                    {"v": 42},
                ]
            },
            {
                "c": [
                    {"v": 2},
                    {"v": 22222},
                    {"v": "Fusion"},
                    {"v": "%fusion.2 = ..."},
                    {"v": "gelu"},
                    {"v": 5},
                    {"v": 900.0},
                    {"v": 800.0},
                    {"v": 0.4},
                    {"v": 0.2},
                    {"v": 100.0},
                    {"v": 80.0},
                    {"v": "HBM"},
                    {"v": ""},
                    {"v": 0},
                ]
            },
        ],
    }
    self.mock_client.fetch.return_value = (
        None,
        json.dumps(datatable_json).encode("utf-8"),
    )

    result_str = get_hlo_stats_tool.get_hlo_stats("session_123")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 2)
    self.assertEqual(records[0]["op_name"], "convolution.1")
    self.assertEqual(records[1]["op_name"], "fusion.2")
    self.assertEqual(records[0]["self_time_percent"], 50.0)
    self.assertEqual(records[0]["flops"], 500.0)

  def test_get_hlo_stats_server_datatable_schema_exact(self):
    """Tests the exact DataTable column IDs produced by C++ op_stats_to_hlo_stats."""
    server_datatable_json = {
        "cols": [
            {"id": "rank", "label": "Rank", "type": "number"},
            {"id": "program_id", "label": "Program id", "type": "string"},
            {"id": "category", "label": "HLO op category", "type": "string"},
            {"id": "hlo_op_name", "label": "HLO op name", "type": "string"},
            {
                "id": "hlo_op_expression",
                "label": "HLO op text",
                "type": "string",
            },
            {
                "id": "tf_op_name",
                "label": "Framework op name",
                "type": "string",
            },
            {"id": "occurrences", "label": "#Occurrences", "type": "number"},
            {"id": "total_time", "label": "Total time (us)", "type": "number"},
            {"id": "avg_time", "label": "Avg. time (us)", "type": "number"},
            {
                "id": "total_self_time",
                "label": "Total self time (us)",
                "type": "number",
            },
            {
                "id": "avg_self_time",
                "label": "Avg. self time (us)",
                "type": "number",
            },
            {
                "id": "total_self_time_percent",
                "label": "Total self time (%)",
                "type": "number",
            },
            {
                "id": "cumulative_total_self_time_percent",
                "label": "Cumulative total self time (%)",
                "type": "number",
            },
            {
                "id": "dma_stall_percent",
                "label": "%time stalled by DMA",
                "type": "number",
            },
            {
                "id": "model_flop_rate",
                "label": "Model GFLOP/s",
                "type": "number",
            },
            {
                "id": "normalized_flop_rate",
                "label": "Normalized GFLOP/s",
                "type": "number",
            },
            {
                "id": "measured_memory_bw",
                "label": "Measured memory BW (GiB/s)",
                "type": "number",
            },
            {"id": "hbm_bw", "label": "HBM BW (GiB/s)", "type": "number"},
            {
                "id": "cmem_read_bw",
                "label": "CMEM Read BW (GiB/s)",
                "type": "number",
            },
            {
                "id": "cmem_write_bw",
                "label": "CMEM Write BW (GiB/s)",
                "type": "number",
            },
            {
                "id": "operational_intensity",
                "label": "Operational intensity (FLOPS/Byte)",
                "type": "number",
            },
            {"id": "bound_by", "label": "Bound by", "type": "string"},
            {
                "id": "hlo_rematerialization",
                "label": "Rematerialization",
                "type": "string",
            },
            {
                "id": "outside_compilation",
                "label": "Outside Compilation",
                "type": "string",
            },
            {"id": "autotuned", "label": "Autotuned", "type": "string"},
            {"id": "source_info", "label": "Source Info", "type": "string"},
            {"id": "core_type", "label": "TPU core type", "type": "string"},
            {
                "id": "parent_op_name",
                "label": "Parent op name",
                "type": "string",
            },
            {"id": "vdd_energy", "label": "VDD Energy (J)", "type": "number"},
        ],
        "rows": [{
            "c": [
                {"v": 1},
                {"v": "15845321592809624413"},
                {"v": "convolution fusion"},
                {"v": "fusion.12341"},
                {
                    "v": (
                        "%fusion.12341 ="
                        " (f32[32,128,128], f32[32,128,128])"
                        " fusion(%arg0, %arg1), kind=kCustom,"
                        " calls=%fused_computation.12341"
                    )
                },
                {"v": "conv2d"},
                {"v": 3},
                {"v": 1318200.0},
                {"v": 439400.0},
                {"v": 974132.5},
                {"v": 324710.8},
                {"v": 99.77},
                {"v": 99.77},
                {"v": 0.0},
                {"v": 1200.5},
                {"v": 1150.0},
                {"v": 650.2},
                {"v": 650.2},
                {"v": 0.0},
                {"v": 0.0},
                {"v": 15.8},
                {"v": "Compute"},
                {"v": "No"},
                {"v": "No"},
                {"v": "No"},
                {"v": "transformer.py:5841"},
                {"v": "TensorCore"},
                {"v": "root"},
                {"v": 0.0},
            ]
        }],
    }
    self.mock_client.fetch.return_value = (
        None,
        json.dumps(server_datatable_json).encode("utf-8"),
    )

    result_str = get_hlo_stats_tool.get_hlo_stats("session_server_datatable")
    records = json.loads(result_str)["records"]

    self.assertLen(records, 1)
    self.assertEqual(records[0]["rank"], 1)
    self.assertEqual(records[0]["program_id"], 15845321592809624413)
    self.assertEqual(records[0]["category"], "convolution fusion")
    self.assertEqual(records[0]["op_name"], "fusion.12341")
    self.assertEqual(records[0]["tf_op_name"], "conv2d")
    self.assertEqual(records[0]["occurrences"], 3)
    self.assertEqual(records[0]["total_time_us"], 1318200.0)
    self.assertEqual(records[0]["total_self_time_us"], 974132.5)
    self.assertEqual(records[0]["self_time_percent"], 99.77)
    self.assertEqual(records[0]["measured_flop_rate"], 1200.5)
    self.assertEqual(records[0]["measured_memory_bw_gbs"], 650.2)
    self.assertEqual(records[0]["bound_by"], "Compute")
    self.assertEqual(records[0]["source_file"], "transformer.py")
    self.assertEqual(records[0]["source_line"], 5841)
    self.assertEqual(records[0]["core_type"], "TensorCore")

  def test_empty_records_returns_no_data_envelope(self):
    db = hlo_stats_pb2.HloStatsDatabase()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    payload = json.loads(get_hlo_stats_tool.get_hlo_stats("session_123"))

    self.assertEqual(payload["status"], "NO_DATA")
    self.assertEmpty(payload["records"])
    self.assertFalse(payload["truncated"])
    self.assertEqual(payload["total_records"], 0)
    self.assertEqual(payload["top_level_records"], 0)
    self.assertEqual(payload["returned_records"], 0)
    self.assertEqual(payload["total_self_time_ms_all_records"], 0.0)
    self.assertIn("No HLO stats records found", payload["message"])
    self.assertIn("custom_call_tracing", payload["guidance"].replace("-", "_"))

  def _create_database_with_nested(self) -> hlo_stats_pb2.HloStatsDatabase:
    """Mirrors ConvertOpStatsToHloStats output for a SparseCore offload."""
    db = hlo_stats_pb2.HloStatsDatabase()
    parent = db.hlo_stats_record.add()
    parent.rank = 1
    parent.hlo_category = "async-done"
    parent.hlo_expression = "%reduce-scatter.1.call-done = f32[8] async-done()"
    parent.occurrences = 2
    parent.total_self_time_in_us = 800.0
    parent.total_self_time_as_fraction = 0.8
    parent.core_type = "TensorCore"
    # Child SparseCore op: unranked, fraction 0; its time is on the SparseCore.
    child = db.hlo_stats_record.add()
    child.rank = 0
    child.hlo_category = "reduce-scatter"
    child.hlo_expression = "%reduce-scatter.1 = f32[8] reduce-scatter()"
    child.occurrences = 1
    child.total_self_time_in_us = 500.0
    child.core_type = "SparseCore"
    child.parent_op_name = "reduce-scatter.1.call-done"
    other = db.hlo_stats_record.add()
    other.rank = 2
    other.hlo_category = "fusion"
    other.hlo_expression = "%fusion.2 = f32[8] fusion()"
    other.occurrences = 1
    other.total_self_time_in_us = 200.0
    other.total_self_time_as_fraction = 0.2
    other.core_type = "TensorCore"
    return db

  def test_nested_operations_hidden_by_default(self):
    db = self._create_database_with_nested()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
      records = json.loads(get_hlo_stats_tool.get_hlo_stats("session_123"))[
          "records"
      ]

    self.assertEqual(
        [r["op_name"] for r in records],
        ["reduce-scatter.1.call-done", "fusion.2"],
    )
    self.assertEqual([r["rank"] for r in records], [1, 2])
    self.assertEqual(records[0]["core_type"], "TensorCore")
    self.assertEqual(records[0]["parent_op_name"], "")
    self.assertIn("xprof-note: hid 1 nested operation(s)", stderr.getvalue())
    self.assertIn("--include_nested=True", stderr.getvalue())

  def test_include_nested_marks_child_rows(self):
    db = self._create_database_with_nested()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    with mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
      records = json.loads(
          get_hlo_stats_tool.get_hlo_stats("session_123", include_nested=True)
      )["records"]

    self.assertNotIn("xprof-note", stderr.getvalue())
    self.assertEqual(
        [r["op_name"] for r in records],
        ["reduce-scatter.1.call-done", "reduce-scatter.1", "fusion.2"],
    )
    child = records[1]
    self.assertEqual(child["rank"], 0)
    self.assertEqual(child["self_time_percent"], 0.0)
    self.assertEqual(child["core_type"], "SparseCore")
    self.assertEqual(child["parent_op_name"], "reduce-scatter.1.call-done")

  def test_only_nested_match_returns_no_data_with_hint(self):
    db = self._create_database_with_nested()
    self.mock_client.fetch.return_value = (None, db.SerializeToString())

    payload = json.loads(
        get_hlo_stats_tool.get_hlo_stats(
            "session_123", category_filter="reduce-scatter"
        )
    )

    self.assertEqual(payload["status"], "NO_DATA")
    self.assertEmpty(payload["records"])
    self.assertFalse(payload["truncated"])
    self.assertEqual(payload["total_records"], 0)
    self.assertEqual(payload["top_level_records"], 0)
    self.assertEqual(payload["returned_records"], 0)
    self.assertEqual(payload["total_self_time_ms_all_records"], 0.0)
    self.assertIn("--include_nested=True", payload["message"])

  def test_datatable_nested_row_hidden_by_default(self):
    datatable_json = {
        "cols": [
            {"id": "rank", "type": "number"},
            {"id": "category", "type": "string"},
            {"id": "hlo_op_expression", "type": "string"},
            {"id": "total_self_time", "type": "number"},
            {"id": "core_type", "type": "string"},
            {"id": "parent_op_name", "type": "string"},
        ],
        "rows": [
            {
                "c": [
                    {"v": 1},
                    {"v": "async-done"},
                    {"v": "%rs.1.call-done = f32[8] async-done()"},
                    {"v": 800.0},
                    {"v": "TensorCore"},
                    {"v": ""},
                ]
            },
            {
                "c": [
                    {"v": 0},
                    {"v": "reduce-scatter"},
                    {"v": "%rs.1 = f32[8] reduce-scatter()"},
                    {"v": 500.0},
                    {"v": "SparseCore"},
                    {"v": "rs.1.call-done"},
                ]
            },
        ],
    }
    self.mock_client.fetch.return_value = (
        None,
        json.dumps(datatable_json).encode("utf-8"),
    )

    records = json.loads(get_hlo_stats_tool.get_hlo_stats("session_dt"))[
        "records"
    ]
    self.assertEqual([r["op_name"] for r in records], ["rs.1.call-done"])

    records = json.loads(
        get_hlo_stats_tool.get_hlo_stats("session_dt", include_nested=True)
    )["records"]
    self.assertEqual(records[1]["parent_op_name"], "rs.1.call-done")
    self.assertEqual(records[1]["core_type"], "SparseCore")

  def _write_two_group_trace(self, directory: pathlib.Path) -> pathlib.Path:
    proto = shape_groups.hlo_proto_class()()
    proto.hlo_module.name = "jit_step"
    comp = proto.hlo_module.computations.add()
    comp.id = 1
    p0 = comp.instructions.add()
    p0.id = 1
    p0.name = "p0"
    p0.opcode = "parameter"
    p0.shape.element_type = 11
    p0.shape.dimensions.append(4)
    cp = comp.instructions.add()
    cp.id = 2
    cp.name = "copy.1"
    cp.opcode = "copy"
    cp.operand_ids.append(1)
    cp.shape.element_type = 11
    cp.shape.dimensions.append(4)
    (directory / "jit_step(5).hlo_proto.pb").write_bytes(
        proto.SerializeToString()
    )

    xspace = xplane_proto.xspace_class()()
    plane = xspace.planes.add()
    plane.name = "/device:TPU:0"
    plane.event_metadata[1].name = "jit_step(5)"
    plane.event_metadata[2].name = "p0"
    plane.event_metadata[3].name = "copy.1"
    ops = plane.lines.add()
    ops.name = "XLA Ops"
    ev_p0 = ops.events.add()
    ev_p0.metadata_id = 2
    ev_p0.offset_ps = 0
    ev_p0.duration_ps = 500
    cursor = 600
    for dur in [1] * 10 + [100]:
      ev = ops.events.add()
      ev.metadata_id = 3
      ev.offset_ps = cursor
      ev.duration_ps = dur
      cursor += dur + 10
    mods = plane.lines.add()
    mods.name = "XLA Modules"
    mod_ev = mods.events.add()
    mod_ev.metadata_id = 1
    mod_ev.offset_ps = 0
    mod_ev.duration_ps = cursor + 10
    trace_path = directory / "host0.xplane.pb"
    trace_path.write_bytes(xspace.SerializeToString())
    return trace_path

  def test_default_group_by_does_not_load_xspace(self):
    self.mock_client.fetch.return_value = (None, b"{}")
    mock_xspace = self.enter_context(
        mock.patch.object(xplane_proto, "xspace_class", autospec=True)
    )
    get_hlo_stats_tool.get_hlo_stats("session_default")
    mock_xspace.assert_not_called()

  def test_group_by_shape_slices_groups_and_keeps_full_totals(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    trace_path = self._write_two_group_trace(temp_dir)
    self.mock_client.is_local_session.return_value = True
    self.mock_client.select_paths.return_value = [str(trace_path)]

    limited = json.loads(
        get_hlo_stats_tool.get_hlo_stats(
            str(temp_dir), group_by="shape", limit=1
        )
    )
    self.assertEqual(limited["group_count"], 2)
    self.assertLen(limited["groups"], 1)
    self.assertTrue(limited["groups_truncated"])
    self.assertEqual(limited["groups"][0]["opcode"], "parameter")
    self.assertEqual(limited["high_variance_count"], 1)
    self.assertLen(limited["high_variance_groups"], 1)
    self.assertEqual(limited["top_by_cov"]["opcode"], "copy")
    self.assertEqual(limited["total_self_time_ms"], 610 / 1e9)

    full = json.loads(
        get_hlo_stats_tool.get_hlo_stats(
            str(temp_dir), group_by="shape", limit=0
        )
    )
    self.assertLen(full["groups"], 2)
    self.assertFalse(full["groups_truncated"])

  @parameterized.named_parameters(
      dict(
          testcase_name="unsupported_group_by",
          kwargs={"group_by": "opcode"},
          pattern="Unsupported group_by",
      ),
      dict(
          testcase_name="negative_limit",
          kwargs={"group_by": "shape", "limit": -1},
          pattern="limit must be non-negative",
      ),
      dict(
          testcase_name="unsupported_sort_by",
          kwargs={"group_by": "shape", "sort_by": "flops"},
          pattern="sort_by=",
      ),
      dict(
          testcase_name="unsupported_category_filter",
          kwargs={"group_by": "shape", "category_filter": "fusion"},
          pattern="category_filter",
      ),
      dict(
          testcase_name="unsupported_include_nested",
          kwargs={"group_by": "shape", "include_nested": True},
          pattern="include_nested",
      ),
  )
  def test_group_by_shape_rejects_invalid_options(self, kwargs, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      get_hlo_stats_tool.get_hlo_stats("session_1", **kwargs)

  def test_group_by_shape_propagates_missing_descriptor_set(self):
    self.enter_context(
        mock.patch.object(
            xplane_proto,
            "xspace_class",
            side_effect=FileNotFoundError("Missing xplane_descriptor_set.pb"),
            autospec=True,
        )
    )
    with self.assertRaisesRegex(
        FileNotFoundError, "Missing xplane_descriptor_set.pb"
    ):
      get_hlo_stats_tool.get_hlo_stats("session_missing", group_by="shape")


if __name__ == "__main__":
  absltest.main()
