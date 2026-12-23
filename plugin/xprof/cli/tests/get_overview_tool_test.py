import json
import pathlib
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_overview_tool
from xprof.protobuf import op_stats_pb2

# MXU and HBM overview values for the tests where the overview page reports
# hardware_utilization_unavailable="true".
_FLAG_TRUE_CASES = (
    dict(testcase_name="both_zero", mxu="0.0%", hbm="0.0%"),
    dict(testcase_name="measured_mxu", mxu="41.0%", hbm="35.2%"),
    dict(testcase_name="keys_missing", mxu=None, hbm=None),
)


class GetOverviewToolTest(parameterized.TestCase):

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

  def _set_overview_properties(
      self,
      *,
      mxu: str | float | None,
      hbm: str | float | None,
      device_type: str = "TPU v4",
      hardware_unavailable: str | None = None,
  ) -> None:
    """Makes every fetch return one overview section with MXU and HBM values.

    Args:
      mxu: The `mxu_utilization_percent` property value. If None, the property
        is left out.
      hbm: The `hbm_utilization_percent` property value. If None, the property
        is left out.
      device_type: The `device_type` property value.
      hardware_unavailable: The `hardware_utilization_unavailable` property
        value. If None, the property is left out.
    """
    properties = {
        "flop_rate_utilization_relative_to_roofline": "20.0%",
        "memory_bw_utilization_relative_to_hw_limit": "30.0%",
        "device_type": device_type,
    }
    if mxu is not None:
      properties["mxu_utilization_percent"] = mxu
    if hbm is not None:
      properties["hbm_utilization_percent"] = hbm
    if hardware_unavailable is not None:
      properties["hardware_utilization_unavailable"] = hardware_unavailable
    self.mock_client.fetch.return_value = (
        81,
        json.dumps([{"p": properties}]).encode("utf-8"),
    )

  def test_get_overview_success(self):
    overview_data = [
        {
            "p": {
                "stat_memory_bw": "800 GiB/s",
                "stat_step_time": "15ms",
                "run_environment": "TPU v4",
                "idle_percent%": "15.5",
                "compute_percent%": "84.5",
                "invalid_percent%": "not_a_number",
                "device_type": "TPU v4",
            }
        },
        {
            "cols": [
                {"id": "host_id", "type": "string"},
                {"id": "bns_address", "type": "string"},
                {"id": "command_line", "type": "string"},
            ],
            "rows": [{
                "c": [
                    {"v": "test_host"},
                    {"v": "/bns/test/address"},
                    {
                        "v": (
                            "test command"
                        )
                    },
                ]
            }],
        },
    ]
    overview_json = json.dumps(overview_data).encode("utf-8")
    self.mock_client.fetch.return_value = (81, overview_json)

    # Test without command line
    result = get_overview_tool.get_overview(
        "session_123", include_command=False
    )
    result_json = json.loads(result)

    self.assertEqual(
        result_json["performance_summary"]["stat_memory_bw"], "800 GiB/s"
    )
    self.assertEqual(
        result_json["performance_summary"]["stat_step_time"], "15ms"
    )
    self.assertEqual(
        result_json["run_environment"]["run_environment"], "TPU v4"
    )
    self.assertEqual(result_json["run_environment"]["device_type"], "TPU v4")
    self.assertEqual(result_json["run_environment"]["hostname"], "test_host")
    self.assertEqual(result_json["run_environment"]["bns"], "/bns/test/address")
    self.assertNotIn("run_command", result_json["run_environment"])

    # Test with command line
    result_with_cmd = get_overview_tool.get_overview(
        "session_123", include_command=True
    )
    result_with_cmd_json = json.loads(result_with_cmd)
    self.assertEqual(
        result_with_cmd_json["run_environment"]["run_command"],
        "test command",
    )
    self.assertEqual(
        result_with_cmd_json["run_environment"]["hostname"], "test_host"
    )
    self.assertEqual(
        result_with_cmd_json["run_environment"]["bns"], "/bns/test/address"
    )

  def test_get_overview_error(self):
    self.mock_client.fetch.side_effect = Exception("RPC Fail")

    with self.assertRaises(RuntimeError) as cm:
      get_overview_tool.get_overview("session_123")
    self.assertIn("RPC Fail", str(cm.exception))

  def test_get_overview_roofline_fallback(self):
    overview_data = [{
        "p": {
            "flop_rate_utilization_relative_to_roofline": "0.0%",
            "memory_bw_utilization_relative_to_hw_limit": "0.0%",
            "device_type": "TPU v6 Lite",
        }
    }]
    roofline_raw_data = [{
        "cols": [
            {"id": "category", "type": "string"},
            {"id": "roofline_efficiency", "type": "number"},
            {"id": "compute_efficiency", "type": "number"},
            {"id": "max_mem_bw_utilization", "type": "number"},
            {"id": "bound_by", "type": "string"},
            {"id": "operational_intensity", "type": "number"},
        ],
        "rows": [{
            "c": [
                {"v": "Program"},
                {"v": 0.1349},
                {"v": 0.0076},
                {"v": 0.1349},
                {"v": "HBM"},
                {"v": 25.89},
            ]
        }],
    }]

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("roofline_model", "roofline_model.json"):
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect

    result = get_overview_tool.get_overview("session_123")
    result_json = json.loads(result)

    perf = result_json["performance_summary"]
    self.assertEqual(
        perf["flop_rate_utilization_relative_to_roofline"], "13.49%"
    )
    self.assertEqual(perf["roofline_efficiency_percent"], "13.49%")
    self.assertEqual(perf["compute_efficiency_percent"], "0.76%")
    self.assertEqual(
        perf["memory_bw_utilization_relative_to_hw_limit"], "13.49%"
    )
    self.assertEqual(perf["bound_by"], "HBM")
    self.assertEqual(perf["operational_intensity_flop_per_byte"], 25.89)

  def test_get_overview_custom_call_warning_with_nonzero_flop(self):
    overview_data = [{
        "p": {
            "flop_rate_utilization_relative_to_roofline": "20.0%",
            "memory_bw_utilization_relative_to_hw_limit": "30.0%",
            "device_type": "TPU v6 Lite",
        }
    }]
    roofline_raw_data = [{
        "cols": [
            {"id": "rank", "type": "number"},
            {"id": "operation", "type": "string"},
            {"id": "category", "type": "string"},
            {"id": "total_self_time_percent", "type": "number"},
        ],
        "rows": [
            {"c": [{"v": 0}, {"v": "Program"}, {"v": "Program"}, {"v": 1.0}]},
            {
                "c": [
                    {"v": 1},
                    {"v": "custom-call.1"},
                    {"v": "custom-call"},
                    {"v": 0.45},
                ]
            },
            {
                "c": [
                    {"v": 1},
                    {"v": "custom-call.1"},
                    {"v": "custom-call"},
                    {"v": 0.45},
                ]
            },
        ],
    }]

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("roofline_model", "roofline_model.json"):
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect
    result_json = json.loads(get_overview_tool.get_overview("session_cc"))
    perf = result_json["performance_summary"]
    self.assertEqual(perf["custom_call_share_pct"], 45.0)
    self.assertIn("custom_call_warning", perf)
    self.assertEqual(
        perf["flop_rate_utilization_relative_to_roofline"], "20.0%"
    )

  def test_get_overview_custom_call_share_matches_case_and_op_profile(self):
    overview_data = [{
        "p": {
            "flop_rate_utilization_relative_to_roofline": "20.0%",
            "memory_bw_utilization_relative_to_hw_limit": "30.0%",
            "device_type": "TPU v6 Lite",
        }
    }]
    # Real roofline_model tables do not carry an expression column; expressions
    # are resolved lazily from op_profile.
    roofline_raw_data = [{
        "cols": [
            {"id": "rank", "type": "number"},
            {"id": "operation", "type": "string"},
            {"id": "category", "type": "string"},
            {"id": "total_self_time_percent", "type": "number"},
        ],
        "rows": [
            {"c": [{"v": 0}, {"v": "Program"}, {"v": "Program"}, {"v": 1.0}]},
            {
                "c": [
                    {"v": 1},
                    {"v": "%CUSTOM_CALL.2"},
                    {"v": "other"},
                    {"v": 0.3},
                ]
            },
            {"c": [{"v": 2}, {"v": "my_kernel"}, {"v": "other"}, {"v": 0.2}]},
            {
                "c": [
                    {"v": 3},
                    {"v": "fusion.1"},
                    {"v": "loop fusion"},
                    {"v": 0.5},
                ]
            },
        ],
    }]
    op_profile_data = {
        "byCategory": {
            "children": [{
                "name": "other",
                "children": [
                    {
                        "name": "my_kernel",
                        "xla": {
                            "expression": (
                                "%my_kernel = f32[8] custom-call(f32[8] %p0)"
                            )
                        },
                    },
                    {
                        "name": "fusion.1",
                        "xla": {
                            "expression": (
                                "%fusion.1 = f32[8] add(%custom_call_arg, %p0)"
                            )
                        },
                    },
                ],
            }]
        }
    }

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("roofline_model", "roofline_model.json"):
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      if tool_name in ("hlo_op_profile.json", "op_profile"):
        return (
            "application/json",
            json.dumps(op_profile_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect
    result_json = json.loads(
        get_overview_tool.get_overview("session_cc2", bypass_cache=True)
    )
    perf = result_json["performance_summary"]
    self.assertEqual(perf["custom_call_share_pct"], 50.0)
    self.assertIn("custom_call_warning", perf)
    roofline_and_op_calls = [
        call
        for call in self.mock_client.fetch.call_args_list
        if call.kwargs.get("tool_name")
        in ("roofline_model.json", "hlo_op_profile.json")
    ]
    self.assertLen(roofline_and_op_calls, 2)
    for call in roofline_and_op_calls:
      self.assertTrue(call.kwargs.get("bypass_cache"))

  def test_get_overview_skips_op_profile_when_rows_classified_by_category(self):
    overview_data = [{
        "p": {
            "flop_rate_utilization_relative_to_roofline": "20.0%",
            "memory_bw_utilization_relative_to_hw_limit": "30.0%",
            "device_type": "TPU v6 Lite",
        }
    }]
    roofline_raw_data = [{
        "cols": [
            {"id": "rank", "type": "number"},
            {"id": "operation", "type": "string"},
            {"id": "category", "type": "string"},
            {"id": "total_self_time_percent", "type": "number"},
        ],
        "rows": [
            {"c": [{"v": 0}, {"v": "Program"}, {"v": "Program"}, {"v": 1.0}]},
            {
                "c": [
                    {"v": 1},
                    {"v": "fusion.1"},
                    {"v": "loop fusion"},
                    {"v": 0.7},
                ]
            },
            {
                "c": [
                    {"v": 2},
                    {"v": "conv.1"},
                    {"v": "convolution"},
                    {"v": 0.3},
                ]
            },
            {
                "c": [
                    {"v": 3},
                    {"v": "zero_row"},
                    {"v": "other"},
                    {"v": 0.0},
                ]
            },
        ],
    }]

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("roofline_model", "roofline_model.json"):
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      raise AssertionError(f"Unexpected tool fetch: {tool_name}")

    self.mock_client.fetch.side_effect = fetch_side_effect
    result_json = json.loads(get_overview_tool.get_overview("session_no_op"))
    perf = result_json["performance_summary"]
    self.assertNotIn("custom_call_share_pct", perf)
    fetched_tools = [
        call.kwargs.get("tool_name")
        for call in self.mock_client.fetch.call_args_list
    ]
    self.assertNotIn("hlo_op_profile.json", fetched_tools)
    self.assertNotIn("op_profile", fetched_tools)

  @parameterized.named_parameters(
      dict(testcase_name="both_zero", mxu="0.0%", hbm="0.0%"),
      dict(testcase_name="both_numeric_zero", mxu=0, hbm=0.0),
      dict(testcase_name="mxu_unknown", mxu="unknown", hbm="35.2%"),
      dict(testcase_name="hbm_unknown", mxu="0.0%", hbm="unknown"),
      dict(testcase_name="keys_missing", mxu=None, hbm=None),
  )
  def test_get_overview_mxu_null_when_counters_absent(self, mxu, hbm):
    self._set_overview_properties(mxu=mxu, hbm=hbm)

    result_json = json.loads(get_overview_tool.get_overview("session_mxu"))

    perf = result_json["performance_summary"]
    self.assertIn("mxu_utilization_percent", perf)
    self.assertIsNone(perf["mxu_utilization_percent"])
    self.assertEqual(perf["mxu_utilization_status"]["status"], "unavailable")
    self.assertNotIn("hbm_utilization_percent", perf)

  def test_get_overview_mxu_status_text_on_tpu(self):
    self._set_overview_properties(mxu="0.0%", hbm="0.0%")

    result_json = json.loads(get_overview_tool.get_overview("session_mxu"))

    self.assertEqual(
        result_json["performance_summary"]["mxu_utilization_status"],
        {
            "status": "unavailable",
            "reason": (
                "Hardware performance counters were not captured or not"
                " reduced, or the device was nearly idle, so the MXU"
                " utilization is unknown. Do not report it as a measured 0%."
            ),
            "how_to_get": (
                "On TPU, run get_kernel_utilization for the measured MXU"
                " utilization. If it has no data, capture the profile again"
                " with the profiler option tpu_perf_counters=True."
                " compute_efficiency_percent is a cost-model FLOP rate, not"
                " MXU utilization (counts VPU FLOPs, 0 FLOPs for Pallas and"
                " custom calls)."
            ),
        },
    )

  @parameterized.named_parameters(
      dict(testcase_name="tpu_without_tpu_in_name", device_type="ExampleChip"),
      dict(testcase_name="tpu_with_tpu_in_name", device_type="TPU v6 Lite"),
      dict(testcase_name="device_type_empty", device_type=""),
  )
  def test_get_overview_mxu_status_has_tpu_hint_on_tpu(self, device_type):
    self._set_overview_properties(
        mxu="0.0%", hbm="0.0%", device_type=device_type
    )

    result_json = json.loads(get_overview_tool.get_overview("session_tpu"))

    how_to_get = result_json["performance_summary"]["mxu_utilization_status"][
        "how_to_get"
    ]
    self.assertIn("tpu_perf_counters=True", how_to_get)
    self.assertIn("get_kernel_utilization", how_to_get)

  @parameterized.named_parameters(
      dict(testcase_name="nvidia_gpu", device_type="Nvidia GPU (Hopper)"),
      dict(testcase_name="amd_gpu", device_type="AMD GPU - gfx942"),
      dict(testcase_name="generic_gpu", device_type="GPU"),
      dict(testcase_name="cpu", device_type="CPU"),
  )
  def test_get_overview_mxu_status_has_no_tpu_hint_on_gpu_or_cpu(
      self, device_type
  ):
    self._set_overview_properties(
        mxu="0.0%", hbm="0.0%", device_type=device_type
    )

    result_json = json.loads(get_overview_tool.get_overview("session_gpu"))

    how_to_get = result_json["performance_summary"]["mxu_utilization_status"][
        "how_to_get"
    ]
    self.assertNotIn("tpu_perf_counters", how_to_get)
    self.assertNotIn("get_kernel_utilization", how_to_get)
    self.assertIn("a cost-model FLOP rate, not MXU utilization", how_to_get)

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_mxu_with_hbm_counter",
          mxu="0.0%",
          hbm="35.2%",
      ),
      dict(testcase_name="measured_mxu", mxu="41.0%", hbm="0.0%"),
      dict(
          testcase_name="measured_mxu_hbm_unknown",
          mxu="41.0%",
          hbm="unknown",
      ),
  )
  def test_get_overview_mxu_kept_when_counters_present(self, mxu, hbm):
    self._set_overview_properties(mxu=mxu, hbm=hbm)

    result_json = json.loads(get_overview_tool.get_overview("session_mxu"))

    perf = result_json["performance_summary"]
    self.assertEqual(perf["mxu_utilization_percent"], mxu)
    self.assertNotIn("mxu_utilization_status", perf)

  @parameterized.named_parameters(*_FLAG_TRUE_CASES)
  def test_get_overview_mxu_null_when_flag_true(self, mxu, hbm):
    self._set_overview_properties(mxu=mxu, hbm=hbm, hardware_unavailable="true")

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    perf = result_json["performance_summary"]
    self.assertIsNone(perf["mxu_utilization_percent"])
    self.assertEqual(perf["mxu_utilization_status"]["status"], "unavailable")

  @parameterized.named_parameters(*_FLAG_TRUE_CASES)
  def test_get_overview_mxu_status_text_when_flag_true(self, mxu, hbm):
    self._set_overview_properties(mxu=mxu, hbm=hbm, hardware_unavailable="true")

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    status = result_json["performance_summary"]["mxu_utilization_status"]
    self.assertIn("Do not report it as a measured 0%.", status["reason"])
    self.assertIn("tpu_perf_counters=True", status["how_to_get"])

  @parameterized.named_parameters(*_FLAG_TRUE_CASES)
  def test_get_overview_hardware_flag_not_in_summary(self, mxu, hbm):
    self._set_overview_properties(mxu=mxu, hbm=hbm, hardware_unavailable="true")

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    self.assertNotIn(
        "hardware_utilization_unavailable", result_json["performance_summary"]
    )

  @parameterized.named_parameters(
      dict(testcase_name="both_zero", mxu="0.0%", hbm="0.0%"),
      dict(testcase_name="both_short_zero", mxu="0%", hbm="0%"),
      dict(testcase_name="measured_mxu", mxu="41.0%", hbm="35.2%"),
  )
  def test_get_overview_mxu_kept_when_flag_false(self, mxu, hbm):
    self._set_overview_properties(
        mxu=mxu, hbm=hbm, hardware_unavailable="false"
    )

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    perf = result_json["performance_summary"]
    self.assertEqual(perf["mxu_utilization_percent"], mxu)
    self.assertNotIn("mxu_utilization_status", perf)

  def test_get_overview_mxu_unknown_null_when_flag_false(self):
    self._set_overview_properties(
        mxu="unknown", hbm="0.0%", hardware_unavailable="false"
    )

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    perf = result_json["performance_summary"]
    self.assertIsNone(perf["mxu_utilization_percent"])
    self.assertEqual(perf["mxu_utilization_status"]["status"], "unavailable")

  @parameterized.named_parameters(
      dict(testcase_name="no_flag_both_zero", flag=None, hbm="0.0%"),
      dict(testcase_name="empty_flag_both_zero", flag="", hbm="0.0%"),
      dict(testcase_name="bad_flag_both_zero", flag="maybe", hbm="0.0%"),
      dict(testcase_name="no_flag_hbm_measured", flag=None, hbm="35.2%"),
  )
  def test_get_overview_mxu_heuristic_when_flag_missing_or_unrecognized(
      self, flag, hbm
  ):
    self._set_overview_properties(
        mxu="0.0%", hbm=hbm, hardware_unavailable=flag
    )
    expected_null = hbm == "0.0%"

    result_json = json.loads(get_overview_tool.get_overview("session_flag"))

    perf = result_json["performance_summary"]
    self.assertEqual(perf["mxu_utilization_percent"] is None, expected_null)
    self.assertEqual("mxu_utilization_status" in perf, expected_null)

  @parameterized.named_parameters(
      dict(testcase_name="flag_true", flag="true"),
      dict(testcase_name="flag_false", flag="false"),
  )
  def test_get_overview_mxu_not_applicable_on_gpu_with_flag(self, flag):
    self._set_overview_properties(
        mxu="0.0%",
        hbm="0.0%",
        device_type="Nvidia GPU (Hopper)",
        hardware_unavailable=flag,
    )

    result_json = json.loads(get_overview_tool.get_overview("session_gpu"))

    perf = result_json["performance_summary"]
    self.assertIsNone(perf["mxu_utilization_percent"])
    self.assertEqual(perf["mxu_utilization_status"]["status"], "not_applicable")

  @parameterized.named_parameters(
      dict(testcase_name="no_counters", mxu="0.0%", hbm="0.0%"),
      dict(testcase_name="keys_missing", mxu=None, hbm=None),
      dict(testcase_name="nonzero_value", mxu="41.0%", hbm="35.2%"),
  )
  def test_get_overview_mxu_not_applicable_on_gpu(self, mxu, hbm):
    self._set_overview_properties(
        mxu=mxu, hbm=hbm, device_type="Nvidia GPU (Hopper)"
    )

    result_json = json.loads(get_overview_tool.get_overview("session_gpu"))

    perf = result_json["performance_summary"]
    self.assertIsNone(perf["mxu_utilization_percent"])
    status = perf["mxu_utilization_status"]
    self.assertEqual(status["status"], "not_applicable")
    self.assertIn("GPU", status["reason"])
    self.assertNotIn("tpu_perf_counters", status["how_to_get"])

  @parameterized.named_parameters(
      dict(
          testcase_name="nvidia", device_type="Nvidia GPU (Hopper)", is_gpu=True
      ),
      dict(testcase_name="amd", device_type="AMD GPU (MI300)", is_gpu=True),
      dict(testcase_name="tpu", device_type="TPU v5p", is_gpu=False),
      dict(testcase_name="cpu", device_type="CPU", is_gpu=False),
      dict(testcase_name="none", device_type=None, is_gpu=False),
  )
  def test_is_gpu_device_type(self, device_type, is_gpu):
    self.assertEqual(get_overview_tool.is_gpu_device_type(device_type), is_gpu)

  def test_get_overview_compute_efficiency_with_nonzero_flop(self):
    overview_data = [{
        "p": {
            "flop_rate_utilization_relative_to_roofline": "20.0%",
            "memory_bw_utilization_relative_to_hw_limit": "30.0%",
            "mxu_utilization_percent": "41.0%",
            "device_type": "TPU v6 Lite",
        }
    }]
    roofline_raw_data = [{
        "cols": [
            {"id": "category", "type": "string"},
            {"id": "roofline_efficiency", "type": "number"},
            {"id": "compute_efficiency", "type": "number"},
        ],
        "rows": [{"c": [{"v": "Program"}, {"v": 0.2}, {"v": 0.0076}]}],
    }]

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("roofline_model", "roofline_model.json"):
        return (
            "application/json",
            json.dumps(roofline_raw_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect

    result_json = json.loads(get_overview_tool.get_overview("session_ce"))

    perf = result_json["performance_summary"]
    self.assertEqual(perf["compute_efficiency_percent"], "0.76%")
    self.assertEqual(
        perf["flop_rate_utilization_relative_to_roofline"], "20.0%"
    )
    self.assertNotIn("roofline_efficiency_percent", perf)
    self.assertEqual(perf["mxu_utilization_percent"], "41.0%")

  def test_get_overview_multi_host_step_time_with_slower_second_host(self):
    overview_data = [{
        "p": {
            "steptime_ms_average": "22.00",
            "steptime_ms_standard_deviation": "2.83",
            "tc_idle_ms_average": "8.00",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "2",
        }
    }]
    single_host_overviews = {
        "a_fast_host": [{
            "p": {
                "steptime_ms_average": "12.00",
                "steptime_ms_standard_deviation": "2.83",
                "flop_rate_utilization_relative_to_roofline": "50.0%",
                "memory_bw_utilization_relative_to_hw_limit": "50.0%",
                "device_type": "TPU v7x",
                "host_count": "1",
            }
        }],
        "z_slow_host": [{
            "p": {
                "steptime_ms_average": "22.00",
                "steptime_ms_standard_deviation": "2.83",
                "flop_rate_utilization_relative_to_roofline": "50.0%",
                "memory_bw_utilization_relative_to_hw_limit": "50.0%",
                "device_type": "TPU v7x",
                "host_count": "1",
            }
        }],
    }
    pod_viewer_data = {
        "podStatsSequence": {
            "podStatsMap": [
                {
                    "stepNum": 0,
                    "podStatsPerCore": {
                        "0": {
                            "hostName": "a_fast_host",
                            "stepNum": 0,
                            "totalDurationUs": 9500.0,
                        },
                        "1": {
                            "hostName": "a_fast_host",
                            "stepNum": 0,
                            "totalDurationUs": 10000.0,
                        },
                        "1000": {
                            "hostName": "z_slow_host",
                            "stepNum": 0,
                            "totalDurationUs": 19000.0,
                        },
                        "1001": {
                            "hostName": "z_slow_host",
                            "stepNum": 0,
                            "totalDurationUs": 20000.0,
                        },
                    },
                },
                {
                    "stepNum": 1,
                    "podStatsPerCore": {
                        "0": {
                            "hostName": "a_fast_host",
                            "stepNum": 1,
                            "totalDurationUs": 14000.0,
                        },
                        "1": {
                            "hostName": "a_fast_host",
                            "stepNum": 1,
                            "totalDurationUs": 13500.0,
                        },
                        "1000": {
                            "hostName": "z_slow_host",
                            "stepNum": 1,
                            "totalDurationUs": 24000.0,
                        },
                        "1001": {
                            "hostName": "z_slow_host",
                            "stepNum": 1,
                            "totalDurationUs": 23000.0,
                        },
                    },
                },
            ]
        }
    }

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        if session_id in single_host_overviews:
          return (
              81,
              json.dumps(single_host_overviews[session_id]).encode("utf-8"),
          )
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("pod_viewer", "pod_viewer.json"):
        return (
            "application/json",
            json.dumps(pod_viewer_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect
    result_json = json.loads(get_overview_tool.get_overview("remote_multi"))
    perf = result_json["performance_summary"]
    self.assertEqual(perf["steptime_ms_average"], "22.00")
    self.assertEqual(perf["step_time_scope"], "per_step_max_across_hosts")
    self.assertIn("steptime_ms_average", perf["step_time_warning"])
    self.assertIn("steptime_ms_standard_deviation", perf["step_time_warning"])
    self.assertIn("tc_idle_ms_average", perf["step_time_warning"])
    self.assertNotRegex(
        perf["step_time_warning"], r"(?<!per_host_)\bstep_time_ms\b"
    )
    self.assertNotIn("steptime_ms_minimum", perf["step_time_warning"])
    self.assertEqual(
        perf["per_host_step_time_ms"],
        {
            "a_fast_host": {
                "steptime_ms_average": "12.00",
                "steptime_ms_standard_deviation": "2.83",
                "steptime_ms_minimum": "10.00",
                "steptime_ms_maximum": "14.00",
            },
            "z_slow_host": {
                "steptime_ms_average": "22.00",
                "steptime_ms_standard_deviation": "2.83",
                "steptime_ms_minimum": "20.00",
                "steptime_ms_maximum": "24.00",
            },
        },
    )
    for host_name in ("a_fast_host", "z_slow_host"):
      host_perf = json.loads(get_overview_tool.get_overview(host_name))[
          "performance_summary"
      ]
      self.assertEqual(
          perf["per_host_step_time_ms"][host_name]["steptime_ms_average"],
          host_perf["steptime_ms_average"],
      )
      self.assertEqual(
          perf["per_host_step_time_ms"][host_name][
              "steptime_ms_standard_deviation"
          ],
          host_perf["steptime_ms_standard_deviation"],
      )

  def test_get_overview_local_multi_trace_uses_trace_stems(self):
    overview_data = [{
        "p": {
            "steptime_ms_average": "25.00",
            "steptime_ms_standard_deviation": "0.00",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "1",
        }
    }]
    pod_viewer_data = {
        "podStatsSequence": {
            "podStatsMap": [{
                "stepNum": 0,
                "podStatsPerCore": {
                    "0": {
                        "hostName": "shared_node",
                        "stepNum": 0,
                        "totalDurationUs": 15000.0,
                    },
                    "1000": {
                        "hostName": "shared_node",
                        "stepNum": 0,
                        "totalDurationUs": 25000.0,
                    },
                },
            }]
        }
    }

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("pod_viewer", "pod_viewer.json"):
        return (
            "application/json",
            json.dumps(pod_viewer_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.is_local_session.return_value = True
    self.mock_client.select_paths.return_value = [
        "/tmp/run/a_rank0_node0.xplane.pb",
        "/tmp/run/z_rank2_node0.xplane.pb",
    ]
    self.mock_client.fetch.side_effect = fetch_side_effect
    result_json = json.loads(get_overview_tool.get_overview("/tmp/run"))
    perf = result_json["performance_summary"]
    self.assertEqual(perf["step_time_scope"], "per_step_max_across_hosts")
    self.assertEqual(
        perf["per_host_step_time_ms"]["a_rank0_node0"]["steptime_ms_average"],
        "15.00",
    )
    self.assertEqual(
        perf["per_host_step_time_ms"]["z_rank2_node0"]["steptime_ms_average"],
        "25.00",
    )

  def test_get_overview_local_multi_trace_reads_all_hosts_op_stats_pb(self):
    run_dir = pathlib.Path(self.create_tempdir().full_path)
    op_stats = op_stats_pb2.OpStats()
    op_stats.run_environment.host_count = 2
    op_stats.core_id_to_details[0].hostname = "node0"
    op_stats.core_id_to_details[1000].hostname = "node1"
    op_stats.core_id_to_details[1_000_000].hostname = "node0"
    seq0 = op_stats.step_db.step_sequence.add()
    seq0.step_num = 1
    seq0.step_info_per_core[0].duration_ps = 10_000_000_000
    seq0.step_info_per_core[1000].duration_ps = 20_000_000_000
    seq0.step_info_per_core[1_000_000].duration_ps = 99_000_000_000
    seq1 = op_stats.step_db.step_sequence.add()
    seq1.step_num = 2
    seq1.step_info_per_core[0].duration_ps = 14_000_000_000
    seq1.step_info_per_core[1000].duration_ps = 24_000_000_000
    seq1.step_info_per_core[1_000_000].duration_ps = 99_000_000_000
    op_stats_path = run_dir / "ALL_HOSTS.op_stats_v2.pb"
    op_stats_path.write_bytes(op_stats.SerializeToString())

    overview_data = [{
        "p": {
            "steptime_ms_average": "22.00",
            "steptime_ms_standard_deviation": "2.83",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "2",
        }
    }]
    self.mock_client.is_local_session.return_value = True
    self.mock_client.select_paths.return_value = [
        str(run_dir / "host0.xplane.pb"),
        str(run_dir / "host1.xplane.pb"),
    ]
    self.mock_client.get_owned_op_stats_path.return_value = op_stats_path
    self.mock_client.fetch.return_value = (
        81,
        json.dumps(overview_data).encode("utf-8"),
    )

    result_json = json.loads(get_overview_tool.get_overview(str(run_dir)))
    perf = result_json["performance_summary"]
    self.assertEqual(perf["step_time_scope"], "per_step_max_across_hosts")
    self.assertEqual(
        perf["per_host_step_time_ms"]["host0"],
        {
            "steptime_ms_average": "12.00",
            "steptime_ms_standard_deviation": "2.83",
            "steptime_ms_minimum": "10.00",
            "steptime_ms_maximum": "14.00",
        },
    )
    self.assertEqual(
        perf["per_host_step_time_ms"]["host1"],
        {
            "steptime_ms_average": "22.00",
            "steptime_ms_standard_deviation": "2.83",
            "steptime_ms_minimum": "20.00",
            "steptime_ms_maximum": "24.00",
        },
    )

  def test_get_overview_rejects_unowned_or_mismatched_op_stats_file(self):
    run_dir = pathlib.Path(self.create_tempdir().full_path)
    single_host_op_stats = op_stats_pb2.OpStats()
    single_host_op_stats.run_environment.host_count = 1
    single_host_op_stats.core_id_to_details[0].hostname = "node0"
    seq = single_host_op_stats.step_db.step_sequence.add()
    seq.step_num = 1
    seq.step_info_per_core[0].duration_ps = 99_000_000_000
    op_stats_path = run_dir / "ALL_HOSTS.op_stats_v2.pb"
    op_stats_path.write_bytes(single_host_op_stats.SerializeToString())

    overview_data = [{
        "p": {
            "steptime_ms_average": "25.00",
            "steptime_ms_standard_deviation": "0.00",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "2",
        }
    }]
    pod_viewer_data = {
        "podStatsSequence": {
            "podStatsMap": [{
                "stepNum": 0,
                "podStatsPerCore": {
                    "0": {
                        "hostName": "node0",
                        "stepNum": 0,
                        "totalDurationUs": 15000.0,
                    },
                    "1000": {
                        "hostName": "node1",
                        "stepNum": 0,
                        "totalDurationUs": 25000.0,
                    },
                },
            }]
        }
    }

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("pod_viewer", "pod_viewer.json"):
        return (
            "application/json",
            json.dumps(pod_viewer_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.is_local_session.return_value = True
    self.mock_client.select_paths.return_value = [
        str(run_dir / "sub0" / "host0.xplane.pb"),
        str(run_dir / "sub1" / "host1.xplane.pb"),
    ]
    self.mock_client.fetch.side_effect = fetch_side_effect

    # Case 1: unowned op_stats file (get_owned_op_stats_path returns None).
    self.mock_client.get_owned_op_stats_path.return_value = None
    result_unowned = json.loads(get_overview_tool.get_overview(str(run_dir)))
    self.assertEqual(
        result_unowned["performance_summary"]["per_host_step_time_ms"]["host0"][
            "steptime_ms_average"
        ],
        "15.00",
    )

    # Case 2: op_stats file holds 1 host while 2 local traces were selected.
    self.mock_client.get_owned_op_stats_path.return_value = op_stats_path
    result_mismatch = json.loads(
        get_overview_tool.get_overview(str(run_dir), bypass_cache=True)
    )
    self.assertEqual(
        result_mismatch["performance_summary"]["per_host_step_time_ms"][
            "host0"
        ]["steptime_ms_average"],
        "15.00",
    )
    self.assertEqual(
        result_mismatch["performance_summary"]["per_host_step_time_ms"][
            "host1"
        ]["steptime_ms_average"],
        "25.00",
    )

  def test_get_overview_straggler_step_time_cross_host_breakdown(self):
    # Host 0 waits inside a collective on device (30 ms step time: 28 ms
    # compute, 2 ms idle); Host 1 is a CPU straggler (12 ms device step time:
    # 10 ms compute, 2 ms idle). XProf's merged overview takes both the step
    # duration (30.00 ms) and the mutually exclusive TPU breakdown (28.00 ms
    # TensorCore compute time, tc_idle_ms_average = 2.00 ms) from the slowest
    # non-SparseCore core on Host 0.
    overview_data = [{
        "p": {
            "steptime_ms_average": "30.00",
            "steptime_ms_standard_deviation": "0.00",
            "tc_idle_ms_average": "2.00",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "2",
        }
    }]
    pod_viewer_data = {
        "podStatsSequence": {
            "podStatsMap": [{
                "stepNum": 0,
                "podStatsPerCore": {
                    "0": {
                        "hostName": "host0_waiting_on_collective",
                        "stepNum": 0,
                        "totalDurationUs": 30000.0,
                    },
                    "1000": {
                        "hostName": "host1_cpu_straggler",
                        "stepNum": 0,
                        "totalDurationUs": 12000.0,
                    },
                },
            }]
        }
    }

    def fetch_side_effect(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name in ("overview_page", "overview_page.json"):
        return (81, json.dumps(overview_data).encode("utf-8"))
      if tool_name in ("pod_viewer", "pod_viewer.json"):
        return (
            "application/json",
            json.dumps(pod_viewer_data).encode("utf-8"),
        )
      return (None, None)

    self.mock_client.fetch.side_effect = fetch_side_effect
    result = json.loads(get_overview_tool.get_overview("straggler_session"))
    perf = result["performance_summary"]
    self.assertEqual(perf["steptime_ms_average"], "30.00")
    self.assertEqual(perf["tc_idle_ms_average"], "2.00")
    self.assertEqual(
        perf["per_host_step_time_ms"]["host0_waiting_on_collective"][
            "steptime_ms_average"
        ],
        "30.00",
    )
    self.assertEqual(
        perf["per_host_step_time_ms"]["host1_cpu_straggler"][
            "steptime_ms_average"
        ],
        "12.00",
    )
    self.assertEqual(
        perf["step_time_warning"],
        trace_selection.format_step_time_warning(
            ("steptime_ms_average", "steptime_ms_standard_deviation"),
            num_hosts=2,
        ),
    )
    # PERFORMANCE_SUMMARY_KEYS omits tc_compute_ms_average, so the warning must
    # not name that unemitted key.
    self.assertNotIn("tc_compute_ms_average", perf["step_time_warning"])

  def test_get_overview_local_single_trace_ignores_job_host_count(self):
    overview_data = [{
        "p": {
            "steptime_ms_average": "22.07",
            "steptime_ms_standard_deviation": "4.66",
            "flop_rate_utilization_relative_to_roofline": "50.0%",
            "memory_bw_utilization_relative_to_hw_limit": "50.0%",
            "device_type": "TPU v7x",
            "host_count": "2",
        }
    }]
    self.mock_client.is_local_session.return_value = True
    self.mock_client.select_paths.return_value = [
        "/tmp/run/host0.xplane.pb",
    ]
    self.mock_client.fetch.return_value = (
        81,
        json.dumps(overview_data).encode("utf-8"),
    )

    result_json = json.loads(get_overview_tool.get_overview("/tmp/run"))
    perf = result_json["performance_summary"]
    self.assertNotIn("step_time_scope", perf)
    self.assertNotIn("step_time_warning", perf)
    self.assertNotIn("per_host_step_time_ms", perf)

  def test_get_overview_active_step_time_fields(self):
    """Verifies active step time fields are extracted into performance_summary."""
    overview_data = [
        {
            "p": {
                "device_type": "TPU v5p",
            }
        },
        {
            "p": {
                "steptime_ms_average": "50.00",
                "active_steptime_ms_average": "22.50",
                "tc_active_ms_average": "20.00",
                "sc_active_ms_average": "22.50",
            }
        },
    ]
    self.mock_client.fetch.return_value = (
        81,
        json.dumps(overview_data).encode("utf-8"),
    )
    result_json = json.loads(get_overview_tool.get_overview("session_active"))
    perf = result_json["performance_summary"]
    self.assertEqual(perf["steptime_ms_average"], "50.00")
    self.assertEqual(perf["active_steptime_ms_average"], "22.50")
    self.assertEqual(perf["tc_active_ms_average"], "20.00")
    self.assertEqual(perf["sc_active_ms_average"], "22.50")

    tc_only_data = [
        {
            "p": {
                "device_type": "TPU v4",
            }
        },
        {
            "p": {
                "steptime_ms_average": "40.00",
                "active_steptime_ms_average": "18.00",
                "tc_active_ms_average": "18.00",
            }
        },
    ]
    self.mock_client.fetch.return_value = (
        81,
        json.dumps(tc_only_data).encode("utf-8"),
    )
    tc_only_result = json.loads(
        get_overview_tool.get_overview("session_tc_only")
    )
    perf_tc_only = tc_only_result["performance_summary"]
    self.assertEqual(perf_tc_only["steptime_ms_average"], "40.00")
    self.assertEqual(perf_tc_only["active_steptime_ms_average"], "18.00")
    self.assertEqual(perf_tc_only["tc_active_ms_average"], "18.00")
    self.assertNotIn("sc_active_ms_average", perf_tc_only)


_OVERVIEW_BYTES = json.dumps(
    [{"p": {"steptime_ms_average": "12.00", "device_type": "TPU v5"}}]
).encode("utf-8")

_MULTI_HOST_OVERVIEW_BYTES = json.dumps([{
    "p": {
        "steptime_ms_average": "12.00",
        "device_type": "TPU v5",
        "host_count": "4",
    }
}]).encode("utf-8")


# Canonical RPC status codes and the message used by the RPC stand-in.
_DEADLINE_EXCEEDED_CODE = 4
_UNAVAILABLE_CODE = 14
_DEADLINE_EXCEEDED_MESSAGE = "deadline exceeded"


class RPCException(Exception):  # pylint: disable=g-bad-exception-name
  """Stand-in for an RPC library exception, matched by class name."""

  def __init__(self, message: str, canonical_code: int):
    super().__init__(message)
    self.application_error = 0
    self.util_status = mock.Mock(spec_set=["CanonicalCode", "code_int"])
    self.util_status.CanonicalCode.return_value = canonical_code
    self.util_status.code_int.return_value = canonical_code


class GetOverviewDeadlineTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.cache = decorators.Cache(pathlib.Path(self.create_tempdir().full_path))
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", return_value=self.cache, autospec=True
        )
    )
    self.mock_client = mock.create_autospec(xprof_client.CachedXprofClient)
    self.mock_client.is_local_session.return_value = False
    self.enter_context(
        mock.patch.object(
            xprof_client,
            "get_client",
            return_value=self.mock_client,
            autospec=True,
        )
    )

  def _fetched(self) -> list[tuple[str, object]]:
    return [
        (c.kwargs["tool_name"], c.kwargs.get("rpc_deadline_s"))
        for c in self.mock_client.fetch.call_args_list
    ]

  def _fetch_with(
      self,
      overview_error: Exception | None = None,
      roofline_error: Exception | None = None,
      overview_bytes: bytes = _OVERVIEW_BYTES,
  ):
    def fetch(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name.startswith("overview_page"):
        if overview_error is not None:
          raise overview_error
        return (81, overview_bytes)
      if tool_name.startswith("roofline_model") and roofline_error is not None:
        raise roofline_error
      return (None, None)

    return fetch

  def test_single_overview_fetch_with_default_deadline(self):
    self.mock_client.fetch.side_effect = self._fetch_with()

    out = json.loads(get_overview_tool.get_overview("s1"))

    self.assertEqual(out["performance_summary"]["steptime_ms_average"], "12.00")
    overview_calls = [t for t, _ in self._fetched() if "overview" in t]
    self.assertEqual(overview_calls, ["overview_page.json"])
    self.assertTrue(
        all(
            d == get_overview_tool.DEFAULT_RPC_DEADLINE_S
            for _, d in self._fetched()
        ),
        self._fetched(),
    )

  def test_deadline_passed_to_every_fetch(self):
    self.mock_client.fetch.side_effect = self._fetch_with()

    get_overview_tool.get_overview("s1", rpc_deadline_s=45)

    self.assertNotEmpty(self._fetched())
    self.assertTrue(all(d == 45 for _, d in self._fetched()), self._fetched())

  def test_deadline_exceeded_returns_timeout_result(self):
    self.mock_client.fetch.side_effect = self._fetch_with(
        RPCException(_DEADLINE_EXCEEDED_MESSAGE, _DEADLINE_EXCEEDED_CODE)
    )

    out = json.loads(get_overview_tool.get_overview("s1", rpc_deadline_s=60))

    self.assertEqual(out["status"], "TIMEOUT")
    self.assertEqual(out["tool"], "overview_page.json")
    self.assertEqual(out["deadline_s"], 60)
    self.assertIn("get_hosts", out["hint"])
    self.assertIn("--rpc_deadline_s", out["hint"])

  def test_timeout_result_is_not_cached(self):
    self.mock_client.fetch.side_effect = self._fetch_with(
        RPCException(_DEADLINE_EXCEEDED_MESSAGE, _DEADLINE_EXCEEDED_CODE)
    )
    get_overview_tool.get_overview("s1")
    self.mock_client.fetch.side_effect = self._fetch_with()

    out = json.loads(get_overview_tool.get_overview("s1"))

    self.assertEqual(out["performance_summary"]["steptime_ms_average"], "12.00")
    self.assertNotIn("__cached__", out)

  def test_success_cached_across_deadlines(self):
    self.mock_client.fetch.side_effect = self._fetch_with()
    get_overview_tool.get_overview("s1", rpc_deadline_s=30)
    calls = self.mock_client.fetch.call_count

    out = json.loads(get_overview_tool.get_overview("s1", rpc_deadline_s=90))

    self.assertTrue(out["__cached__"])
    self.assertEqual(self.mock_client.fetch.call_count, calls)

  def test_optional_request_timeout_returns_partial_overview(self):
    self.mock_client.fetch.side_effect = self._fetch_with(
        roofline_error=RPCException(
            _DEADLINE_EXCEEDED_MESSAGE, _DEADLINE_EXCEEDED_CODE
        ),
        overview_bytes=_MULTI_HOST_OVERVIEW_BYTES,
    )

    out = json.loads(get_overview_tool.get_overview("s1", rpc_deadline_s=60))

    self.assertContainsSubset(
        {
            "status": "PARTIAL",
            "timed_out_requests": ["roofline_model.json"],
            "deadline_s": 60,
        },
        out,
    )
    self.assertIn("--rpc_deadline_s", out["note"])
    # The multi-host scope annotation is kept; the per-host fetch is skipped.
    self.assertEqual(
        {
            "steptime_ms_average": out["performance_summary"][
                "steptime_ms_average"
            ],
            "step_time_scope": out["performance_summary"]["step_time_scope"],
            "host_count": out["run_environment"]["host_count"],
            "has_per_host_step_time": (
                "per_host_step_time_ms" in out["performance_summary"]
            ),
        },
        {
            "steptime_ms_average": "12.00",
            "step_time_scope": "per_step_max_across_hosts",
            "host_count": "4",
            "has_per_host_step_time": False,
        },
    )
    self.assertEqual(
        [t for t, _ in self._fetched()],
        ["overview_page.json", "roofline_model.json"],
    )

  def test_per_host_request_timeout_returns_partial_overview(self):
    def fetch(tool_name, session_id, **kwargs):
      del session_id, kwargs
      if tool_name.startswith("overview_page"):
        return (81, _MULTI_HOST_OVERVIEW_BYTES)
      if tool_name.startswith("pod_viewer"):
        raise RPCException(_DEADLINE_EXCEEDED_MESSAGE, _DEADLINE_EXCEEDED_CODE)
      return (None, None)

    self.mock_client.fetch.side_effect = fetch

    out = json.loads(get_overview_tool.get_overview("s1"))

    self.assertEqual(out["status"], "PARTIAL")
    self.assertEqual(out["timed_out_requests"], ["pod_viewer.json"])
    self.assertEqual(out["performance_summary"]["steptime_ms_average"], "12.00")

  def test_partial_overview_is_not_cached(self):
    self.mock_client.fetch.side_effect = self._fetch_with(
        roofline_error=RPCException(
            _DEADLINE_EXCEEDED_MESSAGE, _DEADLINE_EXCEEDED_CODE
        )
    )
    get_overview_tool.get_overview("s1")
    self.mock_client.fetch.side_effect = self._fetch_with()

    out = json.loads(get_overview_tool.get_overview("s1"))

    self.assertNotIn("status", out)
    self.assertNotIn("__cached__", out)

  def test_other_rpc_error_still_raises(self):
    self.mock_client.fetch.side_effect = self._fetch_with(
        RPCException("unavailable", _UNAVAILABLE_CODE)
    )

    with self.assertRaisesRegex(RuntimeError, "unavailable"):
      get_overview_tool.get_overview("s1")


if __name__ == "__main__":
  absltest.main()
