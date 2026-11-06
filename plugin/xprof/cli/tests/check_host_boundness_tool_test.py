"""Unit tests for check_host_boundness_tool."""

import json
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import check_host_boundness_tool
from xprof.cli.tools import get_utilization_viewer_tool


class CheckHostBoundnessToolTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    mock_cache = mock.create_autospec(decorators.Cache, instance=True)
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(decorators, "get_cache", return_value=mock_cache)
    )
    self.mock_client = mock.create_autospec(
        xprof_client.CachedXprofClient, instance=True
    )
    self.enter_context(
        mock.patch.object(
            xprof_client, "get_client", return_value=self.mock_client
        )
    )

  def test_insufficient_data_when_zero_duration(self):
    zero_duration_overview = [
        {
            "p": {
                "device_duty_cycle_percent": "0.0%",
                "device_idle_time_percent": "100.0%",
            }
        },
        {"p": {"steptime_ms_average": "0.0"}, "rows": []},
        {"p": {"device_core_count": "8"}},
    ]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(zero_duration_overview)),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness("test-session")
    )
    self.assertEqual(result["status"], "INSUFFICIENT_DATA")
    self.assertIn(
        "lacks valid step timing duration telemetry", result["reasons"][0]
    )

  def test_unknown_by_missing_hlo_when_duty_cycle_high(self):
    high_dc_overview = [
        {"p": {"device_duty_cycle_percent": "98.3%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    # overview returns high dc, hlo returns empty
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(high_dc_overview)),  # overview
        ("application/json", b"{}"),  # hlo
        ("application/json", b"{}"),  # trace
    ]
    self.mock_client.get_hosts.return_value = []

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 10.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertEqual(result["metrics"]["tpu_duty_cycle_percent"], 98.3)
    self.assertIn("TPU duty cycle is high", result["reasons"][0])

  def test_host_bound_success_all_thresholds_met(self):
    low_dc_overview = [
        {
            "p": {
                "device_duty_cycle_percent": "15.0%",
                "device_idle_time_percent": "85.0%",
            }
        },
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},  # 3000 ps
            }]
        }
    }
    dummy_trace = {
        "traceEvents": [
            {"name": "barrier-cores", "dur": 50000.0},  # 50 ms
        ]
    }

    self.mock_client.get_hosts.return_value = [
        {"hostname": "test-host", "hasDeviceTrace": True}
    ]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),  # overview
        ("application/json", json.dumps(hlo_data)),  # hlo
        ("application/json", json.dumps(dummy_trace)),  # trace
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 99.52,
            "hbm_bandwidth_utilization_percent": 2.98,
            "ici_read_utilization_percent": 16.88,
            "ici_write_utilization_percent": 16.88,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 50.0)
    self.assertEqual(result["metrics"]["idle_to_active_compute_ratio"], 1.0)
    self.assertEqual(result["metrics"]["equivalent_idle_chips"], 4.0)
    self.assertEqual(result["metrics"]["mxu_idleness_percent"], 99.52)
    self.assertEqual(
        result["metrics"]["hbm_bandwidth_utilization_percent"], 2.98
    )
    self.assertEqual(result["metrics"]["ici_read_utilization_percent"], 16.88)
    self.assertEqual(result["metrics"]["scaled_barrier_time_ms"], 500.0)
    self.assertIn("Workload is host-bound", result["reasons"][0])
    self.assertIn(
        "Hardware waste = 4.0 idle chips", result["recommendations"][0]
    )

  def test_host_bound_despite_high_duty_cycle(self):
    high_dc_overview = [
        {"p": {"device_duty_cycle_percent": "90.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    dummy_trace = {
        "traceEvents": [
            {"name": "barrier-cores", "dur": 50000.0},
        ]
    }

    self.mock_client.get_hosts.return_value = [
        {"hostname": "test-host", "hasDeviceTrace": True}
    ]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(high_dc_overview)),  # overview
        ("application/json", json.dumps(hlo_data)),  # hlo
        ("application/json", json.dumps(dummy_trace)),  # trace
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 99.52,
            "hbm_bandwidth_utilization_percent": 2.98,
            "ici_read_utilization_percent": 16.88,
            "ici_write_utilization_percent": 16.88,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["tpu_duty_cycle_percent"], 90.0)
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 50.0)
    self.assertEqual(result["metrics"]["idle_to_active_compute_ratio"], 1.0)
    self.assertEqual(result["metrics"]["equivalent_idle_chips"], 4.0)

  def test_not_host_bound_by_low_idle_ratio(self):
    high_dc_overview = [
        {"p": {"device_duty_cycle_percent": "90.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_low_idle = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {
                    "occurrences": 1,
                    "rawTime": (
                        7360000000000.0
                    ),  # 7.36s / 8 cores = 920ms (8% idle)
                },
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(high_dc_overview)),
        ("application/json", json.dumps(hlo_low_idle)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 10.0,
            "hbm_bandwidth_utilization_percent": 50.0,
            "ici_read_utilization_percent": 10.0,
            "ici_write_utilization_percent": 10.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertEqual(result["metrics"]["tpu_duty_cycle_percent"], 90.0)
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 8.0)
    self.assertAlmostEqual(
        result["metrics"]["idle_to_active_compute_ratio"], 0.087, places=3
    )
    self.assertIn(
        "TPU duty cycle (90.0%) is high and idle ratio is low.",
        result["reasons"][0],
    )

  def test_idle_time_ratio_percent_bounded_under_extreme_idleness(self):
    """Verifies idle_time_ratio_percent never exceeds 100% (556.65% bug)."""
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.23%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}]},  # 1 step = 100ms
        {"p": {"device_core_count": "1", "host_count": "1"}},
    ]
    # 15.23 ms active compute out of 100.0 ms -> 84.77 ms pure idle
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {
                    "occurrences": 1,
                    "rawTime": 15230000000.0,  # 15.23 ms in ps
                },
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 95.0,
            "hbm_bandwidth_utilization_percent": 5.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 84.77)
    self.assertAlmostEqual(
        result["metrics"]["idle_to_active_compute_ratio"], 5.566, places=3
    )

  def test_not_host_bound_hbm_bottleneck(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 65.0,  # >= 30% HBM bottleneck
            "ici_read_utilization_percent": 10.0,
            "ici_write_utilization_percent": 10.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertIn(
        "HBM Bandwidth Utilization (65.0%) is >= 30.0%", result["reasons"][1]
    )

  def test_not_host_bound_ici_bottleneck(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 15.0,
            "ici_read_utilization_percent": 45.0,  # >= 30% ICI bottleneck
            "ici_write_utilization_percent": 10.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertIn(
        "ICI Utilization (Read: 45.0%, Write: 10.0%) is >= 30.0%",
        result["reasons"][1],
    )

  def test_multi_host_utilization_fallback(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "2"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    def mock_util_side_effect(session_id, host=0, **kwargs):
      del session_id, kwargs
      if host == 0:
        return json.dumps({"message": "No data found for Host 0"})
      return json.dumps({
          "idleness_percent": 95.0,
          "hbm_bandwidth_utilization_percent": 10.0,
          "ici_read_utilization_percent": 10.0,
          "ici_write_utilization_percent": 10.0,
      })

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        side_effect=mock_util_side_effect,
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["mxu_idleness_percent"], 95.0)

  def test_error_handling_when_overview_empty(self):
    self.mock_client.fetch.return_value = ("application/json", b"")
    with self.assertRaises(FileNotFoundError):
      check_host_boundness_tool.check_host_boundness("sess_missing")

  def test_bypass_cache_plumbing(self):
    high_dc_overview = [
        {"p": {"device_duty_cycle_percent": "98.3%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(high_dc_overview)),
        ("application/json", b"{}"),
        ("application/json", b"{}"),
    ]
    self.mock_client.get_hosts.return_value = []
    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 10.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ) as mock_util:
      check_host_boundness_tool.check_host_boundness(
          "test-session", bypass_cache=True
      )
      self.mock_client.fetch.assert_any_call(
          tool_name="overview_page.json",
          session_id="test-session",
          format="json",
          bypass_cache=True,
      )
      mock_util.assert_called_with("test-session", host=0, bypass_cache=True)

  def test_func_name_argument_support(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 99.0,
            "hbm_bandwidth_utilization_percent": 5.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness(
              "test-session", func_name="train_step"
          )
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertIn(
        "Use Lumini xprof_check_host_boundness with func_name",
        result["recommendations"][2],
    )

  def test_parse_json_safely_comprehensive(self):
    # Empty inputs
    self.assertEqual(check_host_boundness_tool._parse_json_safely(""), {})
    self.assertEqual(check_host_boundness_tool._parse_json_safely(None), {})
    self.assertEqual(check_host_boundness_tool._parse_json_safely([]), {})
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely([1, 2, 3]), {}
    )

    # Valid dict and list of dicts
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely('{"a": 1}'), {"a": 1}
    )
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely('[{"a": 1}]'), {"a": 1}
    )
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely({"a": 1}), {"a": 1}
    )
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely([{"a": 1}]), {"a": 1}
    )

    # Bytes input
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely(b'{"a": 1}'), {"a": 1}
    )

    # Malformed JSON
    self.assertEqual(
        check_host_boundness_tool._parse_json_safely("invalid json"), {}
    )

  def test_traverse_and_sum_hlo_times_comprehensive(self):
    # Non-dict node
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(None),
        (0.0, 0.0, 0.0),
    )
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times({}),
        (0.0, 0.0, 0.0),
    )

    # Node with compute, HBM, and ICI ops
    tree = {
        "children": [
            {
                "name": "all-reduce",
                "metrics": {"occurrences": 1, "rawTime": 500.0},
            },
            {
                "name": "copy-start",
                "metrics": {"occurrences": 1, "rawTime": 300.0},
            },
            {
                "name": "custom-call",
                "xla": {"category": "convolution"},
                "metrics": {"occurrences": 2, "rawTime": 1200.0},
            },
            {
                "name": "zero-occurrences-op",
                "metrics": {"occurrences": 0, "rawTime": 9999.0},
            },
        ]
    }
    c_time, m_time, i_time = (
        check_host_boundness_tool._traverse_and_sum_hlo_times(tree)
    )
    self.assertEqual(c_time, 1200.0)
    self.assertEqual(m_time, 300.0)
    self.assertEqual(i_time, 500.0)

    # Fusion node with zero-rawTime fused sub-instruction children must count
    # the fusion parent's own rawTime instead of dropping it.
    fusion_tree = {
        "children": [{
            "name": "fusion.1",
            "xla": {"category": "loop fusion"},
            "metrics": {"occurrences": 4, "rawTime": 2500.0},
            "children": [
                {
                    "name": "add.1",
                    "metrics": {"occurrences": 1, "rawTime": 0.0},
                },
                {
                    "name": "multiply.1",
                    "metrics": {"occurrences": 1, "rawTime": 0.0},
                },
            ],
        }]
    }
    fc_time, fm_time, fi_time = (
        check_host_boundness_tool._traverse_and_sum_hlo_times(fusion_tree)
    )
    self.assertEqual(fc_time, 2500.0)
    self.assertEqual(fm_time, 0.0)
    self.assertEqual(fi_time, 0.0)

  def test_traverse_and_sum_hlo_times_grouping_and_malformed_nodes(self):
    # A grouping node with positive-time children counts only the children.
    grouping_tree = {
        "name": "dot.1 and its duplicate(s)",
        "metrics": {"occurrences": 2, "rawTime": 1500.0},
        "children": [
            {"name": "dot.1", "metrics": {"occurrences": 1, "rawTime": 1000.0}},
            {"name": "dot.2", "metrics": {"occurrences": 1, "rawTime": 500.0}},
        ],
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(grouping_tree),
        (1500.0, 0.0, 0.0),
    )

    # Children with positive raw time but zero occurrences mark the parent as
    # a grouping node, so the parent's raw time is not counted as a leaf.
    zero_occurrence_children_tree = {
        "name": "group",
        "metrics": {"occurrences": 2, "rawTime": 1000.0},
        "children": [
            {"name": "op.1", "metrics": {"occurrences": 0, "rawTime": 600.0}},
            {"name": "op.2", "metrics": {"occurrences": 0, "rawTime": 400.0}},
        ],
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(
            zero_occurrence_children_tree
        ),
        (0.0, 0.0, 0.0),
    )

    # Null occurrences are treated as zero instead of raising a TypeError.
    null_occurrences_node = {
        "name": "fusion.3",
        "metrics": {"occurrences": None, "rawTime": 100.0},
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(
            null_occurrences_node
        ),
        (0.0, 0.0, 0.0),
    )

    # Snake_case `raw_time` is read like camelCase `rawTime`.
    snake_case_node = {
        "name": "copy.1",
        "metrics": {"occurrences": 1, "raw_time": 700.0},
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(snake_case_node),
        (0.0, 700.0, 0.0),
    )

  def test_traverse_and_sum_hlo_times_tc_op_with_timed_sparsecore_child(self):
    tc_with_sc_tree = {
        "name": "by_category",
        "metrics": {"occurrences": 1, "rawTime": 1000.0},
        "children": [{
            "name": "tc_op.1",
            "xla": {"category": "convolution"},
            "metrics": {"occurrences": 1, "rawTime": 1000.0},
            "children": [{
                "name": "sc_op.1",
                "xla": {"category": "gather"},
                "metrics": {"occurrences": 1, "rawTime": 500.0},
            }],
        }],
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(tc_with_sc_tree),
        (1000.0, 0.0, 0.0),
    )

  def test_traverse_and_sum_hlo_times_duplicate_wrapper_with_xla_recurses(self):
    dedup_wrapper_tree = {
        "name": "dot.1 and its duplicate(s)",
        "xla": {"category": "convolution"},
        "metrics": {"occurrences": 3, "rawTime": 2000.0},
        "children": [
            {
                "name": "dot.1",
                "xla": {"category": "convolution"},
                "metrics": {"occurrences": 1, "rawTime": 1000.0},
                "children": [{
                    "name": "sc_offload.1",
                    "xla": {"category": "gather"},
                    "metrics": {"occurrences": 1, "rawTime": 400.0},
                }],
            },
            {
                "name": "dot.2",
                "xla": {"category": "convolution"},
                "metrics": {"occurrences": 1, "rawTime": 500.0},
            },
        ],
    }
    self.assertEqual(
        check_host_boundness_tool._traverse_and_sum_hlo_times(
            dedup_wrapper_tree
        ),
        (1500.0, 0.0, 0.0),
    )

  @parameterized.named_parameters(
      ("non_list_children", {"children": "invalid"}, False),
      (
          "zero_time_and_non_dict_children",
          {
              "children": [
                  "not-a-dict",
                  {"name": "IDLE", "metrics": None},
                  {"name": "IDLE", "metrics": {"occurrences": 0, "rawTime": 0}},
              ]
          },
          False,
      ),
      (
          "child_xla_idle_category",
          {
              "children": [{
                  "name": "other",
                  "xla": {"category": "IDLE"},
                  "metrics": {"occurrences": 0, "rawTime": 100.0},
              }]
          },
          True,
      ),
      (
          "child_snake_case_raw_time",
          {
              "children": [{
                  "name": "IDLE",
                  "metrics": {"occurrences": 0, "raw_time": 100.0},
              }]
          },
          True,
      ),
      (
          "collapsed_root_idle_positive_time",
          {
              "name": "IDLE",
              "xla": {"category": "IDLE"},
              "metrics": {"occurrences": 0, "rawTime": 8.0e12},
          },
          True,
      ),
      (
          "collapsed_root_xla_idle_category",
          {
              "name": "other",
              "xla": {"category": "IDLE"},
              "metrics": {"occurrences": 0, "rawTime": 100.0},
          },
          True,
      ),
      (
          "collapsed_root_zero_time",
          {
              "name": "IDLE",
              "xla": {"category": "IDLE"},
              "metrics": {"occurrences": 0, "rawTime": 0.0},
          },
          False,
      ),
  )
  def test_has_idle_op_time(self, start_node, expected):
    self.assertEqual(
        check_host_boundness_tool._has_idle_op_time(start_node), expected
    )

  def test_gpu_malformed_hlo_profile_is_unknown_not_host_bound(self):
    overview = [
        {"p": {"device_duty_cycle_percent": "N/A"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "Nvidia GPU (Hopper)",
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "fusion",
                "metrics": {"occurrences": "malformed", "rawTime": 1.0e12},
            }]
        }
    }
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness("gpu-session")
    )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertIn("HLO op telemetry is missing", result["reasons"][0])
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    self.mock_client.get_hosts.assert_not_called()

  def test_gpu_empty_by_category_is_unknown(self):
    overview = [
        {"p": {"device_duty_cycle_percent": "N/A"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "Nvidia GPU (Hopper)",
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "name": "by_category",
            "metrics": {"rawTime": 0},
            "children": [],
        }
    }
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness("gpu-empty-hlo")
    )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertIn("HLO op telemetry is missing", result["reasons"][0])
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    self.mock_client.get_hosts.assert_not_called()

  @parameterized.named_parameters(
      (
          "idle_child",
          "gpu-idle-session",
          {
              "byCategory": {
                  "name": "by_category",
                  "metrics": {"rawTime": 8.0e12},
                  "children": [{
                      "name": "IDLE",
                      "xla": {"category": "IDLE"},
                      "metrics": {"occurrences": 0, "rawTime": 8.0e12},
                  }],
              }
          },
      ),
      (
          "collapsed_idle_root",
          "gpu-collapsed-idle-session",
          {
              "byCategory": {
                  "name": "IDLE",
                  "xla": {"category": "IDLE"},
                  "metrics": {"occurrences": 0, "rawTime": 8.0e12},
              }
          },
      ),
  )
  def test_gpu_100_percent_idle_is_host_bound(self, session_id, hlo_data):
    overview = [
        {"p": {"device_duty_cycle_percent": "N/A"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "Nvidia GPU (Hopper)",
            }
        },
    ]
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness(session_id)
    )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 100.0)
    self.assertEqual(result["metrics"]["scaled_compute_time_ms"], 0.0)
    self.assertEqual(result["metrics"]["scaled_hbm_time_ms"], 0.0)
    self.assertEqual(result["metrics"]["scaled_ici_time_ms"], 0.0)

  def test_gpu_zero_occurrence_non_idle_child_is_unknown(self):
    overview = [
        {"p": {"device_duty_cycle_percent": "N/A"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "Nvidia GPU (Hopper)",
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "name": "by_category",
            "metrics": {"rawTime": 8.0e12},
            "children": [{
                "name": "matmul",
                "xla": {"category": "convolution"},
                "metrics": {"occurrences": 0, "rawTime": 8.0e12},
            }],
        }
    }
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness("gpu-malformed-zero-occ")
    )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertIn("HLO op telemetry is missing", result["reasons"][0])
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    self.mock_client.get_hosts.assert_not_called()

  def test_tpu_missing_hlo_with_low_duty_cycle_is_unknown(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "50.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "TPU v5p",
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "name": "by_category",
            "metrics": {"rawTime": 0},
            "children": [],
        }
    }
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        autospec=True,
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 10.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("tpu-low-dc-no-hlo")
      )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertEqual(result["metrics"]["tpu_duty_cycle_percent"], 50.0)
    self.assertIn("HLO op telemetry is missing", result["reasons"][0])
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    self.mock_client.get_hosts.assert_not_called()

  @parameterized.named_parameters(
      (
          "idle_child",
          "tpu-idle-session",
          {
              "byCategory": {
                  "name": "by_category",
                  "metrics": {"rawTime": 8.0e12},
                  "children": [{
                      "name": "IDLE",
                      "xla": {"category": "IDLE"},
                      "metrics": {"occurrences": 0, "rawTime": 8.0e12},
                  }],
              }
          },
      ),
      (
          "collapsed_idle_root",
          "tpu-collapsed-idle-session",
          {
              "byCategory": {
                  "name": "IDLE",
                  "xla": {"category": "IDLE"},
                  "metrics": {"occurrences": 0, "rawTime": 8.0e12},
              }
          },
      ),
  )
  def test_tpu_100_percent_idle_is_host_bound(self, session_id, hlo_data):
    overview = [
        {"p": {"device_duty_cycle_percent": "0.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "TPU v5p",
            }
        },
    ]
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        autospec=True,
        return_value=json.dumps({
            "idleness_percent": 99.0,
            "hbm_bandwidth_utilization_percent": 2.0,
            "ici_read_utilization_percent": 1.0,
            "ici_write_utilization_percent": 1.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness(session_id)
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 100.0)
    self.assertEqual(result["metrics"]["equivalent_idle_chips"], 8.0)

  def test_dict_overview_format_success(self):
    dict_overview = {
        "performance_summary": {
            "device_duty_cycle_percent": "15.0%",
        },
        "step_time": {
            "steptime_ms_average": "100.0",
        },
        "run_environment": {
            "device_core_count": "8",
            "host_count": "1",
        },
        "rows": [{}] * 10,
    }
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = ["host-0"]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(dict_overview)),  # overview
        ("application/json", json.dumps(hlo_data)),  # hlo
        ("application/json", b"{}"),  # trace
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 99.52,
            "hbm_bandwidth_utilization_percent": 2.98,
            "ici_read_utilization_percent": 16.88,
            "ici_write_utilization_percent": 16.88,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["tpu_duty_cycle_percent"], 15.0)
    self.assertEqual(result["metrics"]["mxu_idleness_percent"], 99.52)

  def test_utilization_with_none_and_missing_values(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "0", "host_count": "0"}},  # 0 core count
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": None,
            "hbm_bandwidth_utilization_percent": None,
            "ici_read_utilization_percent": None,
            "ici_write_utilization_percent": None,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    # Because idleness_percent is 0.0 (< 70.0%), it is NOT_HOST_BOUND
    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertEqual(result["metrics"]["core_count"], 1)  # Fallback to 1

  def test_get_utilization_metrics_short_circuits_on_error(self):
    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({"error": "RPC backend error"}),
    ) as mock_get_util:
      metrics = check_host_boundness_tool._get_utilization_metrics(
          "test-session", host_count=16
      )
      self.assertEqual(mock_get_util.call_count, 1)
      self.assertEqual(metrics["idleness_percent"], 0.0)

  def test_get_utilization_metrics_short_circuits_on_session_no_data(self):
    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "status": "NO_DATA",
            "message": "No data returned for session test-session",
        }),
    ) as mock_get_util:
      metrics = check_host_boundness_tool._get_utilization_metrics(
          "test-session", host_count=16
      )
      self.assertEqual(mock_get_util.call_count, 1)
      self.assertEqual(metrics["idleness_percent"], 0.0)

  def test_get_utilization_metrics_falls_back_on_host_filter_miss(self):
    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        side_effect=[
            json.dumps({
                "status": "NO_DATA",
                "message": "No data found for Host 0 Device 0 Node 0",
            }),
            json.dumps({
                "idleness_percent": 85.0,
                "hbm_bandwidth_utilization_percent": 12.0,
                "ici_read_utilization_percent": 4.0,
                "ici_write_utilization_percent": 4.0,
            }),
        ],
    ) as mock_get_util:
      metrics = check_host_boundness_tool._get_utilization_metrics(
          "test-session", host_count=16
      )
      self.assertEqual(mock_get_util.call_count, 2)
      self.assertEqual(metrics["idleness_percent"], 85.0)
      self.assertEqual(metrics["hbm_bandwidth_utilization_percent"], 12.0)

  def _set_session(
      self, raw_time_ps: float, device_type: str = "Nvidia GPU (Hopper)"
  ) -> None:
    """Makes the mock client return an overview and one HLO op.

    The overview has 10 steps of 100 ms on 8 cores, so the total duration is
    1000 ms.

    Args:
      raw_time_ps: The total HLO op time across all cores, in picoseconds.
      device_type: The `device_type` value of the run environment.
    """
    overview = [
        {"p": {"device_duty_cycle_percent": "N/A"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": device_type,
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "fusion",
                "metrics": {"occurrences": 1, "rawTime": raw_time_ps},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
    ]

  def test_gpu_host_bound_uses_only_idle_time_condition(self):
    # 4000 ms of op time / 8 cores = 500 ms busy, so 50% of 1000 ms is idle.
    self._set_session(raw_time_ps=4.0e12)

    with mock.patch.object(
        get_utilization_viewer_tool, "get_utilization_viewer"
    ) as mock_get_util:
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("gpu-session")
      )

    mock_get_util.assert_not_called()
    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 50.0)
    for key in (
        "tpu_duty_cycle_percent",
        "mxu_idleness_percent",
        "hbm_bandwidth_utilization_percent",
        "ici_read_utilization_percent",
        "ici_write_utilization_percent",
    ):
      self.assertIsNone(result["metrics"][key], key)
    self.assertIn(
        "mxu_idleness_percent", result["not_applicable_metrics"]["metrics"]
    )
    self.assertIn("GPU", result["not_applicable_metrics"]["reason"])

  def test_gpu_not_host_bound_reasons_do_not_cite_tpu_counters(self):
    # 7360 ms of op time / 8 cores = 920 ms busy, so 8% of 1000 ms is idle.
    self._set_session(raw_time_ps=7.36e12)

    with mock.patch.object(
        get_utilization_viewer_tool, "get_utilization_viewer"
    ) as mock_get_util:
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("gpu-session")
      )

    mock_get_util.assert_not_called()
    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertEqual(result["metrics"]["idle_time_ratio_percent"], 8.0)
    self.assertIsNone(result["metrics"]["mxu_idleness_percent"])
    self.assertLen(result["reasons"], 1)
    self.assertIn("Idle Time Ratio (8.0%)", result["reasons"][0])
    for reason in result["reasons"]:
      self.assertNotIn("MXU", reason)
      self.assertNotIn("ICI", reason)

  def test_tpu_output_has_no_not_applicable_metrics(self):
    self._set_session(raw_time_ps=4.0e12, device_type="TPU v5p")

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 10.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ) as mock_get_util:
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("tpu-session")
      )

    mock_get_util.assert_called_once()
    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["mxu_idleness_percent"], 90.0)
    self.assertNotIn("not_applicable_metrics", result)

  def test_barrier_cores_lookup_uses_short_rpc_deadline(self):
    self.mock_client.get_hosts.return_value = [
        {"hostname": "test-host", "hasDeviceTrace": True}
    ]
    self.mock_client.fetch.return_value = (
        "application/json",
        json.dumps({"traceEvents": [{"name": "barrier-cores", "dur": 2000.0}]}),
    )

    avg_ms, count = (
        check_host_boundness_tool._get_avg_barrier_cores_time_per_event(
            "test-session", self.mock_client
        )
    )

    self.assertEqual((avg_ms, count), (2.0, 1))
    deadline = check_host_boundness_tool._BARRIER_CORES_RPC_DEADLINE_S
    self.mock_client.get_hosts.assert_called_once_with(
        "test-session", rpc_deadline_s=deadline, with_metadata=True
    )
    self.mock_client.fetch.assert_called_once_with(
        tool_name="trace_viewer.json",
        session_id="test-session",
        rpc_deadline_s=deadline,
        trace_filter_config=mock.ANY,
        hosts="test-host",
    )

  def test_trace_viewer_timeout_falls_back_to_no_barrier_time(self):
    overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", json.dumps(hlo_data)),
        TimeoutError("trace_viewer.json deadline exceeded"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 99.0,
            "hbm_bandwidth_utilization_percent": 3.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "HOST_BOUND")
    self.assertEqual(result["metrics"]["scaled_barrier_time_ms"], 0.0)
    self.assertEqual(self.mock_client.fetch.call_count, 3)

  def test_skips_trace_viewer_when_hlo_data_missing(self):
    overview = [
        {"p": {"device_duty_cycle_percent": "98.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {"p": {"device_core_count": "8", "host_count": "1"}},
    ]
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(overview)),
        ("application/json", b"{}"),
    ]

    with mock.patch.object(
        get_utilization_viewer_tool,
        "get_utilization_viewer",
        return_value=json.dumps({
            "idleness_percent": 90.0,
            "hbm_bandwidth_utilization_percent": 10.0,
            "ici_read_utilization_percent": 5.0,
            "ici_write_utilization_percent": 5.0,
        }),
    ):
      result = json.loads(
          check_host_boundness_tool.check_host_boundness("test-session")
      )

    self.assertEqual(result["status"], "UNKNOWN")
    self.assertEqual(self.mock_client.fetch.call_count, 2)
    for call in self.mock_client.fetch.call_args_list:
      self.assertNotEqual(call.kwargs["tool_name"], "trace_viewer.json")
    self.mock_client.get_hosts.assert_not_called()

  def test_not_host_bound_when_utilization_viewer_lacks_mxu_counters(self):
    low_dc_overview = [
        {"p": {"device_duty_cycle_percent": "15.0%"}},
        {"p": {"steptime_ms_average": "100.0"}, "rows": [{}] * 10},
        {
            "p": {
                "device_core_count": "8",
                "host_count": "1",
                "device_type": "TPU v5p",
            }
        },
    ]
    hlo_data = {
        "byCategory": {
            "children": [{
                "name": "matmul",
                "metrics": {"occurrences": 1, "rawTime": 3000.0},
            }]
        }
    }
    util_csv_without_mxu = (
        "Host,Device,Sample,Node,Name,Achieved,Peak,Unit\n"
        "0,0,0,0,HBM Rd+Wr,5.0,100.0,bytes\n"
        "0,0,0,0,ICI (Read),5.0,100.0,bytes\n"
        "0,0,0,0,ICI (Write),5.0,100.0,bytes\n"
        "0,0,0,0,Scalar Unit,50.0,100.0,instructions\n"
    )
    self.mock_client.get_hosts.return_value = []
    self.mock_client.fetch.side_effect = [
        ("application/json", json.dumps(low_dc_overview)),
        ("application/json", json.dumps(hlo_data)),
        ("application/json", b"{}"),
        ("text/csv", util_csv_without_mxu.encode("utf-8")),
    ]

    result = json.loads(
        check_host_boundness_tool.check_host_boundness("tpu-no-mxu-session")
    )

    self.assertEqual(result["status"], "NOT_HOST_BOUND")
    self.assertEqual(result["metrics"]["mxu_idleness_percent"], 0.0)
    self.assertEqual(
        result["metrics"]["hbm_bandwidth_utilization_percent"], 5.0
    )
    self.assertEqual(result["metrics"]["ici_read_utilization_percent"], 5.0)
    self.assertEqual(result["metrics"]["ici_write_utilization_percent"], 5.0)


if __name__ == "__main__":
  absltest.main()
