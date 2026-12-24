# Copyright 2025 The TensorFlow Authors. All Rights Reserved.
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

"""Tests for the raw_to_tool_data module."""

import ctypes
import os
from unittest import mock

from absl.testing import absltest

from xprof.convert import (
    raw_to_tool_data,
)
from xprof.protobuf import (
    trace_events_old_pb2,
)
from xprof.convert import _pywrap_profiler_plugin


class RawToToolDataTest(absltest.TestCase):
  """Tests for the raw_to_tool_data module."""

  def test_using_old_tool_format_maps_to_new_format(self):
    wrapper_func = mock.MagicMock(return_value=(b"trace_viewer@", True))
    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer@^",
        params={},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"trace_viewer@")
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"use_saved_result": True, "hosts": []},
    )

  def test_using_new_tool_format_does_not_map_to_old_format(self):
    wrapper_func = mock.MagicMock(return_value=(b"trace_viewer@", True))
    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer@",
        params={},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"trace_viewer@")
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"use_saved_result": True, "hosts": []},
    )

  def test_xspace_to_tool_data_trace_viewer_format_pb_returns_pb_data(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"compressed_pb", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"compressed_pb")
    self.assertEqual(content_type, "application/octet-stream")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer",
        {"format": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_trace_viewer_streaming_pb_returns_pb_data(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"compressed_pb", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer@",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"compressed_pb")
    self.assertEqual(content_type, "application/octet-stream")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"format": "pb", "use_saved_result": True, "hosts": []},
    )

  def test_xspace_to_tool_data_trace_viewer_streaming_json_returns_raw_data(
      self,
  ):
    params = {"trace_viewer_options": {"format": "json"}}
    wrapper_func = mock.MagicMock(return_value=(b"raw_json_data", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer@",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"raw_json_data")
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"format": "json", "use_saved_result": True, "hosts": []},
    )

  def test_xspace_to_tool_data_trace_viewer_json_returns_json_string(self):
    trace = trace_events_old_pb2.Trace()
    raw_trace = trace.SerializeToString()
    params = {"trace_viewer_options": {"format": "json"}}
    wrapper_func = mock.MagicMock(return_value=(raw_trace, True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertIsInstance(data, str)
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer",
        {"format": "json", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_trace_viewer_failure_returns_none(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"error", False))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertIsNone(data)
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer",
        {"format": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_trace_viewer_streaming_fail_returns_none(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"error", False))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer@",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertIsNone(data)
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"format": "pb", "use_saved_result": True, "hosts": []},
    )

  def test_xspace_to_tools_data_from_bytes_valid_input_returns_tool_data(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data_from_byte_string",
            return_value=(b"result", True),
            autospec=True,
        )
    )
    params = {"trace_viewer_options": {"format": "pb"}}

    data, content_type = raw_to_tool_data.xspace_to_tools_data_from_byte_string(
        xspace_byte_list=[b"xspace"],
        filenames=["file.pb"],
        tool="trace_viewer",
        params=params,
    )

    self.assertEqual(data, b"result")
    self.assertEqual(content_type, "application/octet-stream")
    mock_func.assert_called_once_with(
        [b"xspace"],
        ["file.pb"],
        "trace_viewer",
        {"format": "pb", "use_saved_result": True},
    )

  def test_json_to_csv_string_valid_json_returns_csv_string(self):
    json_data = {
        "cols": [{"label": "a"}, {"label": "b"}],
        "rows": [{"c": [{"v": 1}, {"v": 2}]}],
    }

    csv_str = raw_to_tool_data.json_to_csv_string(json_data)

    self.assertIsInstance(csv_str, str)

  def test_xspace_to_tool_data_default_wrapper_valid_returns_tool_data(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"result", True),
            autospec=True,
        )
    )
    params = {"trace_viewer_options": {"format": "pb"}}

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="trace_viewer",
        params=params,
    )

    self.assertEqual(data, b"result")
    self.assertEqual(content_type, "application/octet-stream")
    mock_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer",
        {"format": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_names_valid_xspace_returns_tool_names(self):
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(raw_to_tool_data.DCN_ANALYZER_ENV_VAR, None)
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"trace_viewer,op_profile", True),
            autospec=True,
        )
    )

    names = raw_to_tool_data.xspace_to_tool_names(["/path/to/xspace"])

    self.assertEqual(names, ["trace_viewer", "op_profile"])
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": False}
    )

  def test_xspace_to_tool_names_invalid_xspace_returns_empty_list(self):
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(raw_to_tool_data.DCN_ANALYZER_ENV_VAR, None)
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"error", False),
            autospec=True,
        )
    )

    names = raw_to_tool_data.xspace_to_tool_names(["/path/to/xspace"])

    self.assertEmpty(names)
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": False}
    )

  def test_xspace_to_tool_names_passes_dcn_analyzer_switch(self):
    # The environment variable turns the DCN Analyzer on in the tool list.
    self.enter_context(
        mock.patch.dict(
            os.environ, {raw_to_tool_data.DCN_ANALYZER_ENV_VAR: "1"}
        )
    )
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"trace_viewer,grpc_metrics", True),
            autospec=True,
        )
    )

    names = raw_to_tool_data.xspace_to_tool_names(["/path/to/xspace"])

    self.assertEqual(names, ["trace_viewer", "grpc_metrics"])
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": True}
    )

  def test_is_dcn_analyzer_enabled_reads_environment_variable(self):
    # Off when unset; on and off values in any case; other values keep the
    # default.
    self.enter_context(mock.patch.dict(os.environ))
    env_var = raw_to_tool_data.DCN_ANALYZER_ENV_VAR
    os.environ.pop(env_var, None)
    self.assertFalse(raw_to_tool_data.is_dcn_analyzer_enabled())
    for value in ("1", "true", "True", " YES ", "on"):
      os.environ[env_var] = value
      self.assertTrue(raw_to_tool_data.is_dcn_analyzer_enabled(), value)
    for value in ("0", "false", "No", "OFF"):
      os.environ[env_var] = value
      self.assertFalse(raw_to_tool_data.is_dcn_analyzer_enabled(), value)
    os.environ[env_var] = "maybe"
    self.assertFalse(raw_to_tool_data.is_dcn_analyzer_enabled())

  def test_parse_dcn_analyzer_flag_and_per_request_override(self):
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(raw_to_tool_data.DCN_ANALYZER_ENV_VAR, None)

    self.assertIsNone(raw_to_tool_data.parse_dcn_analyzer_flag(None))
    self.assertIsNone(raw_to_tool_data.parse_dcn_analyzer_flag("maybe"))
    self.assertTrue(raw_to_tool_data.parse_dcn_analyzer_flag("True"))
    self.assertFalse(raw_to_tool_data.parse_dcn_analyzer_flag("0"))

    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"trace_viewer,grpc_metrics", True),
            autospec=True,
        )
    )
    names = raw_to_tool_data.xspace_to_tool_names(
        ["/path/to/xspace"], enable_dcn_analyzer=True
    )
    self.assertEqual(names, ["trace_viewer", "grpc_metrics"])
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": True}
    )

    mock_func.reset_mock()
    os.environ[raw_to_tool_data.DCN_ANALYZER_ENV_VAR] = "1"
    raw_to_tool_data.xspace_to_tool_names(
        ["/path/to/xspace"], enable_dcn_analyzer=False
    )
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": False}
    )

    # Explicit falsy env var is a hard kill-switch that blocks URL overrides.
    mock_func.reset_mock()
    os.environ[raw_to_tool_data.DCN_ANALYZER_ENV_VAR] = "0"
    self.assertTrue(raw_to_tool_data.is_dcn_analyzer_hard_disabled())
    self.assertFalse(raw_to_tool_data.is_dcn_analyzer_enabled(override=True))
    raw_to_tool_data.xspace_to_tool_names(
        ["/path/to/xspace"], enable_dcn_analyzer=True
    )
    mock_func.assert_called_once_with(
        ["/path/to/xspace"], "tool_names", {"enable_dcn_analyzer": False}
    )

  def test_xspace_to_tool_data_grpc_metrics_returns_json(self):
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(raw_to_tool_data.DCN_ANALYZER_ENV_VAR, None)
    wrapper_func = mock.MagicMock(return_value=(b'{"top_stragglers":[]}', True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="grpc_metrics",
        params={},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b'{"top_stragglers":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"], "grpc_metrics", {"use_saved_result": True}
    )

  def test_xspace_to_tool_data_grpc_metrics_failure_raises_value_error(self):
    self.enter_context(mock.patch.dict(os.environ))
    os.environ.pop(raw_to_tool_data.DCN_ANALYZER_ENV_VAR, None)
    wrapper_func = mock.MagicMock(
        return_value=(b"DCN Analyzer payload exceeds limit", False)
    )

    with self.assertRaisesRegex(
        ValueError, "DCN Analyzer payload exceeds limit"
    ):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="grpc_metrics",
          params={},
          xspace_wrapper_func=wrapper_func,
      )

  def test_xspace_to_tool_data_grpc_metrics_hard_disabled_blocks_data(self):
    self.enter_context(mock.patch.dict(os.environ))
    for off_value in ("0", "false", "no", "off"):
      os.environ[raw_to_tool_data.DCN_ANALYZER_ENV_VAR] = off_value
      wrapper_func = mock.MagicMock(return_value=(b"{}", True))

      with self.assertRaisesRegex(
          ValueError, raw_to_tool_data.DCN_ANALYZER_ENV_VAR
      ):
        raw_to_tool_data.xspace_to_tool_data(
            xspace_paths=["/path/to/xspace"],
            tool="grpc_metrics",
            params={},
            xspace_wrapper_func=wrapper_func,
        )
      wrapper_func.assert_not_called()

  def test_xspace_to_tool_data_graph_viewer_pb_returns_octet_stream(self):
    params = {"graph_viewer_options": {"type": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"pb_data", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="graph_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"pb_data")
    self.assertEqual(content_type, "application/octet-stream")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "graph_viewer",
        {"type": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_graph_viewer_graph_returns_html(self):
    params = {"graph_viewer_options": {"type": "graph"}}
    wrapper_func = mock.MagicMock(return_value=(b"<html>", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="graph_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"<html>")
    self.assertEqual(content_type, "text/html")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "graph_viewer",
        {"type": "graph", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_graph_viewer_unknown_returns_plain_text(self):
    params = {"graph_viewer_options": {"type": "unknown"}}
    wrapper_func = mock.MagicMock(return_value=(b"text_data", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="graph_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"text_data")
    self.assertEqual(content_type, "text/plain")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "graph_viewer",
        {"type": "unknown", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_graph_viewer_failure_raises_value_error(self):
    params = {"graph_viewer_options": {"type": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"mock error bytes", False))

    with self.assertRaisesRegex(ValueError, "mock error bytes"):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="graph_viewer",
          params=params,
          xspace_wrapper_func=wrapper_func,
      )
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "graph_viewer",
        {"type": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_megascale_stats_forwards_group_tiny_events(self):
    params = {
        "host": "host0",
        "perfetto": True,
        "group_tiny_events": False,
    }
    wrapper_func = mock.MagicMock(return_value=(b"perfetto_bytes", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="megascale_stats",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"perfetto_bytes")
    self.assertEqual(content_type, "application/octet-stream")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "megascale_stats",
        {
            "host_name": "host0",
            "perfetto": True,
            "group_tiny_events": False,
        },
    )

  def test_xspace_to_tool_data_megascale_stats_perfetto_returns_octet_stream(
      self,
  ):
    params = {
        "host": "host0",
        "perfetto": True,
    }
    wrapper_func = mock.MagicMock(return_value=(b"perfetto_bytes", True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="megascale_stats",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"perfetto_bytes")
    self.assertEqual(content_type, "application/octet-stream")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "megascale_stats",
        {
            "host_name": "host0",
            "perfetto": True,
        },
    )

  def test_xspace_to_tool_data_megascale_stats_failure_raises_value_error(self):
    params = {"host": "missing_host", "perfetto": True}
    wrapper_func = mock.MagicMock(
        return_value=(b"No profile for missing_host", False)
    )

    with self.assertRaisesRegex(ValueError, "No profile for missing_host"):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="megascale_stats",
          params=params,
          xspace_wrapper_func=wrapper_func,
      )
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "megascale_stats",
        {"host_name": "missing_host", "perfetto": True},
    )

  def test_xspace_to_tool_data_kernel_viewer_forwards_request_params(self):
    params = {
        "request_type": "trace",
        "kernel_name": "fusion.1",
        "hlo_module": "jit_step",
        "host": "host_a",
    }
    wrapper_func = mock.MagicMock(return_value=(b'{"traceEvents":[]}', True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="kernel_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b'{"traceEvents":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "kernel_viewer",
        {
            "use_saved_result": True,
            "request_type": "trace",
            "kernel_name": "fusion.1",
            "hlo_module": "jit_step",
            "host_name": "host_a",
        },
    )

  def test_xspace_to_tool_data_kernel_viewer_defaults_to_empty_params(self):
    wrapper_func = mock.MagicMock(return_value=(b"{}", True))

    raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="kernel_viewer",
        params={"host": None},
        xspace_wrapper_func=wrapper_func,
    )

    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "kernel_viewer",
        {
            "use_saved_result": True,
            "request_type": "",
            "kernel_name": "",
            "hlo_module": "",
            "host_name": "",
        },
    )

  def test_xspace_to_tool_data_kernel_viewer_preserves_cache_and_all_hosts(
      self,
  ):
    wrapper_func = mock.MagicMock(return_value=(b"{}", True))

    raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="kernel_viewer",
        params={"host": "ALL_HOSTS", "use_saved_result": False},
        xspace_wrapper_func=wrapper_func,
    )

    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "kernel_viewer",
        {
            "use_saved_result": False,
            "request_type": "",
            "kernel_name": "",
            "hlo_module": "",
            "host_name": "",
        },
    )

  def test_profile_data_to_tool_data(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"result", True),
            autospec=True,
        )
    )

    def fake_export(target_dir):
      plugins_dir = os.path.join(
          target_dir, "plugins", "profile", "test_session"
      )
      os.makedirs(plugins_dir, exist_ok=True)
      with open(os.path.join(plugins_dir, "test.xplane.pb"), "w") as f:
        f.write("dummy")

    mock_profile_data = mock.MagicMock()
    mock_profile_data.export_profile_data.side_effect = fake_export

    data, content_type = raw_to_tool_data.profile_data_to_tool_data(
        mock_profile_data,
        "trace_viewer",
        {"trace_viewer_options": {"format": "pb"}},
    )

    self.assertEqual(data, b"result")
    self.assertEqual(content_type, "application/octet-stream")
    self.assertTrue(mock_func.called)

  def test_profile_data_to_tool_names(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"trace_viewer,op_profile", True),
            autospec=True,
        )
    )

    def fake_export(target_dir):
      plugins_dir = os.path.join(
          target_dir, "plugins", "profile", "test_session"
      )
      os.makedirs(plugins_dir, exist_ok=True)
      with open(os.path.join(plugins_dir, "test.xplane.pb"), "w") as f:
        f.write("dummy")

    mock_session = mock.MagicMock()
    mock_session.export_profile_data.side_effect = fake_export

    names = raw_to_tool_data.profile_data_to_tool_names(mock_session)

    self.assertEqual(names, ["trace_viewer", "op_profile"])
    self.assertTrue(mock_func.called)

  def test_profile_data_to_tool_data_riegeli(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"result", True),
            autospec=True,
        )
    )

    def fake_export(target_dir):
      plugins_dir = os.path.join(
          target_dir, "plugins", "profile", "test_session"
      )
      os.makedirs(plugins_dir, exist_ok=True)
      with open(os.path.join(plugins_dir, "test.xplane.riegeli"), "w") as f:
        f.write("dummy")

    mock_profile_data = mock.MagicMock()
    mock_profile_data.export_profile_data.side_effect = fake_export

    data, content_type = raw_to_tool_data.profile_data_to_tool_data(
        mock_profile_data,
        "trace_viewer",
        {"trace_viewer_options": {"format": "pb"}},
    )

    self.assertEqual(data, b"result")
    self.assertEqual(content_type, "application/octet-stream")
    self.assertTrue(mock_func.called)
    called_paths = mock_func.call_args[0][0]
    self.assertLen(called_paths, 1)
    self.assertTrue(called_paths[0].endswith("test.xplane.riegeli"))

  def test_profile_data_to_tool_names_riegeli(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data",
            return_value=(b"trace_viewer,op_profile", True),
            autospec=True,
        )
    )

    def fake_export(target_dir):
      plugins_dir = os.path.join(
          target_dir, "plugins", "profile", "test_session"
      )
      os.makedirs(plugins_dir, exist_ok=True)
      with open(os.path.join(plugins_dir, "test.xplane.riegeli"), "w") as f:
        f.write("dummy")

    mock_session = mock.MagicMock()
    mock_session.export_profile_data.side_effect = fake_export

    names = raw_to_tool_data.profile_data_to_tool_names(mock_session)

    self.assertEqual(names, ["trace_viewer", "op_profile"])
    self.assertTrue(mock_func.called)
    called_paths = mock_func.call_args[0][0]
    self.assertLen(called_paths, 1)
    self.assertTrue(called_paths[0].endswith("test.xplane.riegeli"))

  def test_xspace_to_tool_data_hlo_op_stats_alias_maps_to_hlo_stats(self):
    """Verifies hlo_op_stats alias dispatches hlo_stats to C++ wrapper."""
    wrapper_func = mock.MagicMock(return_value=('{"rows":[]}', True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="hlo_op_stats",
        params={},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "hlo_stats",
        {"use_saved_result": True},
    )

  def test_xspace_to_tool_data_perf_counters_forwards_show_zeros(self):
    """Verifies perf_counters forwards show_zeros option when specified."""
    wrapper_func = mock.MagicMock(return_value=('{"rows":[]}', True))

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="perf_counters",
        params={"show_zeros": False},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "perf_counters",
        {"use_saved_result": True, "show_zeros": False},
    )

  def test_pywrap_dlopen_mode_excludes_rtld_deepbind(self):
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(os, "RTLD_DEEPBIND", 0x8, create=True),
    ):
      mode = _pywrap_profiler_plugin._get_dlopen_mode()
      self.assertEqual(mode, getattr(os, "RTLD_LAZY", 1) | ctypes.RTLD_LOCAL)
      self.assertEqual(mode & getattr(ctypes, "RTLD_GLOBAL", 0), 0)
      self.assertEqual(mode & os.RTLD_DEEPBIND, 0)


if __name__ == "__main__":
  absltest.main()
