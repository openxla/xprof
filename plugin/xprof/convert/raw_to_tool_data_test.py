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
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from xprof.convert import (
    raw_to_tool_data,
)
from xprof.protobuf import (
    trace_events_old_pb2,
)
from xprof.convert import _pywrap_profiler_plugin


class RawToToolDataTest(parameterized.TestCase):
  """Tests for the raw_to_tool_data module."""

  def test_using_old_tool_format_maps_to_new_format(self):
    wrapper_func = mock.MagicMock(return_value=(b"trace_viewer@", True, 0))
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
    wrapper_func = mock.MagicMock(return_value=(b"trace_viewer@", True, 0))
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
    wrapper_func = mock.MagicMock(return_value=(b"compressed_pb", True, 0))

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
    wrapper_func = mock.MagicMock(return_value=(b"compressed_pb", True, 0))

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
    wrapper_func = mock.MagicMock(return_value=(b"raw_json_data", True, 0))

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
    wrapper_func = mock.MagicMock(return_value=(raw_trace, True, 0))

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

  def test_xspace_to_tool_data_trace_viewer_failure_raises_error(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(
            b"bad option",
            False,
            _pywrap_profiler_plugin.StatusCode.INVALID_ARGUMENT,
        ),
    )

    with self.assertRaisesRegex(
        raw_to_tool_data.BadRequestError,
        "bad option",
    ):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="trace_viewer",
          params=params,
          xspace_wrapper_func=wrapper_func,
      )
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer",
        {"format": "pb", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_trace_viewer_streaming_fail_raises_error(self):
    params = {"trace_viewer_options": {"format": "pb"}}
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(
            b"resolution must be a number",
            False,
            _pywrap_profiler_plugin.StatusCode.INVALID_ARGUMENT,
        ),
    )

    with self.assertRaisesRegex(
        raw_to_tool_data.BadRequestError,
        "resolution must be a number",
    ):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="trace_viewer@",
          params=params,
          xspace_wrapper_func=wrapper_func,
      )
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "trace_viewer@",
        {"format": "pb", "use_saved_result": True, "hosts": []},
    )

  def test_xspace_to_tools_data_from_bytes_valid_input_returns_tool_data(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data_from_byte_string_with_status",
            return_value=(b"result", True, 0),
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

  def test_json_to_csv_string_forwards_table_index(self):
    json_data = [
        {"cols": [{"label": "a"}], "rows": [{"c": [{"v": 1}]}]},
        {"cols": [{"label": "b"}], "rows": [{"c": [{"v": 2}]}]},
    ]
    self.assertEqual(
        raw_to_tool_data.json_to_csv_string(json_data, table_index=1),
        '"b"\n"2"\n',
    )

  @parameterized.named_parameters(
      ("non_tabular", {"byProgram": {}}, 0, "Data format not suitable for CSV"),
      (
          "table_index_out_of_range",
          [{"cols": [{"label": "a"}], "rows": [{"c": [{"v": 1}]}]}],
          1,
          "table_index 1 out of range",
      ),
  )
  def test_json_to_csv_string_invalid_data_raises_bad_request(
      self, json_data, table_index, msg_regex
  ):
    with self.assertRaisesRegex(
        raw_to_tool_data.BadRequestError, msg_regex
    ) as ctx:
      raw_to_tool_data.json_to_csv_string(json_data, table_index=table_index)
    self.assertEqual(ctx.exception.http_status, 400)

  def test_json_to_csv_string_malformed_json_raises_value_error(self):
    with self.assertRaises(ValueError) as ctx:
      raw_to_tool_data.json_to_csv_string("{bad json")
    self.assertNotIsInstance(ctx.exception, raw_to_tool_data.HttpStatusError)

  def test_xspace_to_tool_data_default_wrapper_valid_returns_tool_data(self):
    mock_func = self.enter_context(
        mock.patch.object(
            _pywrap_profiler_plugin,
            "xspace_to_tools_data_with_status",
            return_value=(b"result", True, 0),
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
    mock_func.assert_called_once_with(["/path/to/xspace"], "tool_names")

  def test_xspace_to_tool_names_invalid_xspace_returns_empty_list(self):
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
    mock_func.assert_called_once_with(["/path/to/xspace"], "tool_names")

  def test_xspace_to_tool_data_graph_viewer_pb_returns_octet_stream(self):
    params = {"graph_viewer_options": {"type": "pb"}}
    wrapper_func = mock.MagicMock(return_value=(b"pb_data", True, 0))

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
    params = {"graph_viewer_options": {"type": "graph", "format": "html"}}
    wrapper_func = mock.MagicMock(return_value=(b"<html>", True, 0))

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
        {"type": "graph", "format": "html", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_graph_viewer_graph_dot_returns_plain_text(self):
    params = {"graph_viewer_options": {"type": "graph", "format": "dot"}}
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(b"digraph G {}", True, 0),
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="graph_viewer",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, b"digraph G {}")
    self.assertEqual(content_type, "text/plain")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "graph_viewer",
        {"type": "graph", "format": "dot", "use_saved_result": True},
    )

  def test_xspace_to_tool_data_graph_viewer_unknown_returns_plain_text(self):
    params = {"graph_viewer_options": {"type": "unknown"}}
    wrapper_func = mock.MagicMock(return_value=(b"text_data", True, 0))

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
    wrapper_func = mock.MagicMock(
        return_value=(
            b"mock error bytes",
            False,
            _pywrap_profiler_plugin.StatusCode.INTERNAL,
        )
    )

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
    wrapper_func = mock.MagicMock(return_value=(b"perfetto_bytes", True, 0))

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
            "use_saved_result": True,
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
    wrapper_func = mock.MagicMock(return_value=(b"perfetto_bytes", True, 0))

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
            "use_saved_result": True,
            "host_name": "host0",
            "perfetto": True,
        },
    )

  def test_xspace_to_tool_data_megascale_stats_failure_raises_value_error(self):
    params = {"host": "missing_host", "perfetto": True}
    wrapper_func = mock.MagicMock(
        return_value=(
            b"No profile for missing_host",
            False,
            _pywrap_profiler_plugin.StatusCode.INTERNAL,
        )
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
        {
            "use_saved_result": True,
            "host_name": "missing_host",
            "perfetto": True,
        },
    )

  def test_xspace_to_tool_data_memory_viewer_and_megascale_preserve_use_saved_result(
      self,
  ):
    mv_wrapper = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(b"{}", True, 0),
    )
    raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="memory_viewer",
        params={"module_name": "m1", "use_saved_result": False},
        xspace_wrapper_func=mv_wrapper,
    )
    mv_wrapper.assert_called_once_with(
        ["/path/to/xspace"],
        "memory_viewer",
        {
            "use_saved_result": False,
            "module_name": "m1",
            "program_id": None,
            "view_memory_allocation_timeline": False,
            "memory_space": "",
        },
    )

    ms_wrapper = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(b"{}", True, 0),
    )
    raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="megascale_stats",
        params={"host": "ALL_HOSTS", "use_saved_result": False},
        xspace_wrapper_func=ms_wrapper,
    )
    ms_wrapper.assert_called_once_with(
        ["/path/to/xspace"],
        "megascale_stats",
        {
            "use_saved_result": False,
            "host_name": "ALL_HOSTS",
            "perfetto": False,
        },
    )

  def test_xspace_to_tool_data_kernel_viewer_forwards_request_params(self):
    params = {
        "request_type": "trace",
        "kernel_name": "fusion.1",
        "hlo_module": "jit_step",
        "host": "host_a",
    }
    wrapper_func = mock.MagicMock(return_value=(b'{"traceEvents":[]}', True, 0))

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
    wrapper_func = mock.MagicMock(return_value=(b"{}", True, 0))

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
    wrapper_func = mock.MagicMock(return_value=(b"{}", True, 0))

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
            "xspace_to_tools_data_with_status",
            return_value=(b"result", True, 0),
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
            "xspace_to_tools_data_with_status",
            return_value=(b"result", True, 0),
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

  def test_canonical_tool_name_resolves_aliases_and_passes_through_others(self):
    for alias, canonical in raw_to_tool_data.TOOL_ALIASES.items():
      self.assertEqual(raw_to_tool_data.canonical_tool_name(alias), canonical)
      self.assertEqual(
          raw_to_tool_data.canonical_tool_name(canonical), canonical
      )
    self.assertEqual(
        raw_to_tool_data.canonical_tool_name("overview_page"), "overview_page"
    )

  def test_xspace_to_tool_data_hlo_op_stats_alias_maps_to_hlo_stats(self):
    """Verifies hlo_op_stats alias dispatches hlo_stats to C++ wrapper."""
    wrapper_func = mock.MagicMock(return_value=('{"rows":[]}', True, 0))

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

  def test_xspace_to_tool_data_hlo_op_profile_alias_forwards_serving_metadata(
      self,
  ):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=('{"byProgram":{}}', True, 0),
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="hlo_op_profile",
        params={"group_by": "category", "program_serving_metadata": True},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"byProgram":{}}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "op_profile",
        {
            "use_saved_result": True,
            "group_by": "category",
            "program_serving_metadata": True,
        },
    )

  @parameterized.named_parameters(
      ("input_pipeline", "input_pipeline", "input_pipeline_analyzer"),
      ("tensorflow_stats", "tensorflow_stats", "framework_op_stats"),
  )
  def test_xspace_to_tool_data_normalizes_alias(self, alias, canonical):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=('{"ok":true}', True, 0),
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool=alias,
        params={},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"ok":true}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"], canonical, {"use_saved_result": True}
    )

  def test_xspace_to_tool_data_normalizes_alias_before_profile_data_dispatch(
      self,
  ):
    fake_profile_data = types.SimpleNamespace(
        export_profile_data=lambda _: None
    )
    with mock.patch.object(
        raw_to_tool_data,
        "profile_data_to_tool_data",
        return_value=("{}", "application/json"),
        autospec=True,
    ) as mock_dispatch:
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=fake_profile_data,
          tool="hlo_op_profile",
          params={"program_serving_metadata": True},
      )
    mock_dispatch.assert_called_once_with(
        fake_profile_data, "op_profile", {"program_serving_metadata": True}
    )

  @parameterized.named_parameters(
      ("omitted", None, {"use_saved_result": True}),
      (
          "bool_true",
          True,
          {"use_saved_result": True, "apply_time_scale_multiplier": True},
      ),
      (
          "bool_false",
          False,
          {"use_saved_result": True, "apply_time_scale_multiplier": False},
      ),
      (
          "str_true",
          "true",
          {"use_saved_result": True, "apply_time_scale_multiplier": True},
      ),
      (
          "str_false",
          "false",
          {"use_saved_result": True, "apply_time_scale_multiplier": False},
      ),
      (
          "str_1",
          "1",
          {"use_saved_result": True, "apply_time_scale_multiplier": True},
      ),
      (
          "str_0",
          "0",
          {"use_saved_result": True, "apply_time_scale_multiplier": False},
      ),
  )
  def test_xspace_to_tool_data_roofline_model_forwards_apply_time_scale(
      self, raw_param, expected_options
  ):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=('{"rows":[]}', True, 0),
    )
    params = (
        {} if raw_param is None else {"apply_time_scale_multiplier": raw_param}
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="roofline_model",
        params=params,
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"], "roofline_model", expected_options
    )

  def test_xspace_to_tool_data_perf_counters_forwards_show_zeros(self):
    """Verifies perf_counters forwards show_zeros option when specified."""
    wrapper_func = mock.MagicMock(return_value=('{"rows":[]}', True, 0))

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

  def test_xspace_to_tool_data_inference_profile_forwards_session_and_columns(
      self,
  ):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=('{"rows":[]}', True, 0),
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="inference_profile",
        params={
            "session_id": "train/run1",
            "request_column": "Total Latency",
            "batch_column": "Batch Latency",
        },
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "inference_profile",
        {
            "use_saved_result": True,
            "session_id": "train/run1",
            "request_column": "Total Latency",
            "batch_column": "Batch Latency",
        },
    )

  def test_xspace_to_tool_data_inference_profile_omits_empty_options(self):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=('{"rows":[]}', True, 0),
    )

    data, content_type = raw_to_tool_data.xspace_to_tool_data(
        xspace_paths=["/path/to/xspace"],
        tool="inference_profile",
        params={"session_id": "", "request_column": None},
        xspace_wrapper_func=wrapper_func,
    )

    self.assertEqual(data, '{"rows":[]}')
    self.assertEqual(content_type, "application/json")
    wrapper_func.assert_called_once_with(
        ["/path/to/xspace"],
        "inference_profile",
        {"use_saved_result": True},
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

  def test_graph_viewer_failure_replaces_invalid_utf8_bytes(self):
    wrapper_func = mock.create_autospec(
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
        return_value=(
            b"\xff\xfe error",
            False,
            _pywrap_profiler_plugin.StatusCode.INVALID_ARGUMENT,
        ),
    )

    with self.assertRaisesRegex(
        raw_to_tool_data.BadRequestError, "\ufffd\ufffd error"
    ):
      raw_to_tool_data.xspace_to_tool_data(
          xspace_paths=["/path/to/xspace"],
          tool="graph_viewer",
          params={"graph_viewer_options": {}},
          xspace_wrapper_func=wrapper_func,
      )

  def test_status_codes_map_to_typed_errors_for_tools(self):
    for tool in (
        "trace_viewer",
        "trace_viewer@",
        "graph_viewer",
        "megascale_stats",
    ):
      for status_code, exc_type in (
          (
              _pywrap_profiler_plugin.StatusCode.INVALID_ARGUMENT,
              raw_to_tool_data.BadRequestError,
          ),
          (
              _pywrap_profiler_plugin.StatusCode.NOT_FOUND,
              raw_to_tool_data.NotFoundError,
          ),
          (_pywrap_profiler_plugin.StatusCode.INTERNAL, ValueError),
      ):
        with self.subTest(tool=tool, status_code=status_code):
          wrapper_func = mock.create_autospec(
              _pywrap_profiler_plugin.xspace_to_tools_data_with_status,
              return_value=(b"converter message", False, status_code),
          )
          with self.assertRaisesRegex(exc_type, "converter message") as ctx:
            raw_to_tool_data.xspace_to_tool_data(
                xspace_paths=["/path/to/xspace"],
                tool=tool,
                params={},
                xspace_wrapper_func=wrapper_func,
            )
          self.assertIs(type(ctx.exception), exc_type)


if __name__ == "__main__":
  absltest.main()
