# Copyright 2020 The TensorFlow Authors. All Rights Reserved.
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
"""For conversion of raw files to tool data.

Usage:
    data = xspace_to_tool_data(xplane, tool, params)
    data = tool_proto_to_tool_data(tool_proto, tool, params)
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections.abc import Callable, Mapping, Sequence
import glob
import logging
import os
import tempfile
from typing import Any

from xprof.convert import csv_writer
from xprof.convert import trace_events_json
from xprof.protobuf import (
    trace_events_old_pb2,
)
from xprof.convert import _pywrap_profiler_plugin


logger = logging.getLogger('tensorboard')

_ALL_HOSTS = 'ALL_HOSTS'

# Environment variable that turns the DCN Analyzer tool (grpc_metrics) on or
# off: 1/true/yes/on or 0/false/no/off, in any case.
DCN_ANALYZER_ENV_VAR = 'XPROF_ENABLE_DCN_ANALYZER'

# Whether the DCN Analyzer is listed when DCN_ANALYZER_ENV_VAR is not set.
# Launching the tool means setting this to True.
_DCN_ANALYZER_ENABLED_BY_DEFAULT = False

_TRUE_VALUES = frozenset(['1', 'true', 'yes', 'on'])
_FALSE_VALUES = frozenset(['0', 'false', 'no', 'off'])


def parse_dcn_analyzer_flag(value: str | None) -> bool | None:
  """Parses a boolean DCN Analyzer switch value, or returns None if invalid."""
  if value is None:
    return None
  normalized_value = value.strip().lower()
  if normalized_value in _TRUE_VALUES:
    return True
  if normalized_value in _FALSE_VALUES:
    return False
  return None


def is_dcn_analyzer_hard_disabled() -> bool:
  """Returns True when XPROF_ENABLE_DCN_ANALYZER is explicitly falsy.

  An explicit falsy value (0/false/no/off) acts as an operator hard kill-switch
  that blocks both per-request `?enable_dcn_analyzer=true` menu overrides and
  direct `/data?tag=grpc_metrics` requests.
  """
  parsed_value = parse_dcn_analyzer_flag(os.environ.get(DCN_ANALYZER_ENV_VAR))
  return parsed_value is not None and not parsed_value


def get_tool_disabled_reason(tool: str | None) -> str | None:
  """Returns why the server refuses to serve `tool`, or None if it serves it."""
  if tool != 'grpc_metrics' or not is_dcn_analyzer_hard_disabled():
    return None
  return (
      'DCN Analyzer (grpc_metrics) is disabled by server configuration'
      f' ({DCN_ANALYZER_ENV_VAR} is explicitly set to off).'
  )


def is_dcn_analyzer_enabled(override: bool | None = None) -> bool:
  """Returns whether the DCN Analyzer tool (grpc_metrics) is listed.

  Three-state behavior for DCN_ANALYZER_ENV_VAR:
    - Explicitly falsy (0/false/no/off): hard kill-switch. Returns False even
      when `override=True` is passed, and `/data?tag=grpc_metrics` is rejected.
    - Explicitly truthy (1/true/yes/on): listed by default, overridable via
      `override=False` (`?enable_dcn_analyzer=false`).
    - Unset (default): hidden from default Tools menu, opt-in via
      `override=True` (`?enable_dcn_analyzer=true`), while direct links to
      `/grpc_metrics` and `/data?tag=grpc_metrics` still work.

  Args:
    override: Optional per-request boolean override (e.g. from a URL query
      parameter). Ignored if DCN_ANALYZER_ENV_VAR is explicitly falsy.
  """
  value = os.environ.get(DCN_ANALYZER_ENV_VAR)
  parsed_value = parse_dcn_analyzer_flag(value)
  if parsed_value is not None and not parsed_value:
    return False
  if override is not None:
    return override
  if parsed_value:
    return True
  if value is not None:
    logger.warning(
        'Ignoring %s=%r: expected one of %s or %s.',
        DCN_ANALYZER_ENV_VAR,
        value,
        sorted(_TRUE_VALUES),
        sorted(_FALSE_VALUES),
    )
  return _DCN_ANALYZER_ENABLED_BY_DEFAULT


def process_raw_trace(raw_trace: bytes) -> str:
  """Processes raw trace data and returns the UI data."""
  trace = trace_events_old_pb2.Trace()
  trace.ParseFromString(raw_trace)
  return ''.join(trace_events_json.TraceEventsJsonStream(trace))


def xspace_to_tools_data_from_byte_string(
    xspace_byte_list: Sequence[bytes],
    filenames: Sequence[str],
    tool: str,
    params: Mapping[str, Any],
) -> tuple[Any, str]:
  """Helper function for getting an XSpace tool from a bytes string.

  Args:
    xspace_byte_list: A list of byte strings read from a XSpace proto file.
    filenames: Names of the read files.
    tool: A string of tool name.
    params: user input parameters.

  Returns:
    Returns a string of tool data.
  """

  def xspace_wrapper_func(
      xspace_arg: Sequence[bytes],
      tool_arg: str,
      options: Mapping[str, Any],
  ) -> tuple[Any, bool]:
    return _pywrap_profiler_plugin.xspace_to_tools_data_from_byte_string(
        xspace_arg, filenames, tool_arg, options
    )

  return xspace_to_tool_data(
      xspace_byte_list, tool, params, xspace_wrapper_func
  )


def _is_profile_data_or_session(item: Any) -> bool:
  if isinstance(item, (str, os.PathLike, bytes)):
    return False
  if isinstance(item, (list, tuple)):
    return any(_is_profile_data_or_session(x) for x in item)
  return (
      hasattr(item, 'profile_data')
      or hasattr(item, 'planes')
      or hasattr(item, 'export_profile_data')
  )


def profile_data_to_tool_data(
    profile_data: Any,
    tool: str,
    params: Mapping[str, Any] | None = None,
) -> tuple[Any, str]:
  """Converts ProfileData or ProfileSession to tool data string.

  Args:
    profile_data: A ProfileData or ProfileSession object, or a sequence of them.
    tool: A string of tool name.
    params: user input parameters.

  Returns:
    Returns a string of tool data and the content type for the response.
  """
  if params is None:
    params = {}
  if not isinstance(profile_data, (list, tuple)):
    items = [profile_data]
  else:
    items = list(profile_data)

  with tempfile.TemporaryDirectory() as temp_dir:
    for item in items:
      if hasattr(item, 'export_profile_data') and callable(
          item.export_profile_data
      ):
        item.export_profile_data(temp_dir)
      else:
        import jax  # pylint: disable=g-import-not-at-top

        jax.profiler.export_profile_data(item, temp_dir)

    xplane_files = glob.glob(
        os.path.join(temp_dir, 'plugins', 'profile', '*', '*.xplane.pb')
    ) + glob.glob(
        os.path.join(temp_dir, 'plugins', 'profile', '*', '*.xplane.riegeli')
    )
    return xspace_to_tool_data(xplane_files, tool, params)


def profile_data_to_tool_names(
    profile_data: Any,
    *,
    enable_dcn_analyzer: bool | None = None,
) -> list[str]:
  """Converts ProfileData or ProfileSession to all the available tool names.

  Args:
    profile_data: A ProfileData or ProfileSession object, or a sequence of them.
    enable_dcn_analyzer: Optional per-request override for listing the DCN
      Analyzer tool.

  Returns:
    Returns a list of tool names.
  """
  if not isinstance(profile_data, (list, tuple)):
    items = [profile_data]
  else:
    items = list(profile_data)

  with tempfile.TemporaryDirectory() as temp_dir:
    for item in items:
      if hasattr(item, 'export_profile_data') and callable(
          item.export_profile_data
      ):
        item.export_profile_data(temp_dir)
      else:
        import jax  # pylint: disable=g-import-not-at-top

        jax.profiler.export_profile_data(item, temp_dir)

    xplane_files = glob.glob(
        os.path.join(temp_dir, 'plugins', 'profile', '*', '*.xplane.pb')
    ) + glob.glob(
        os.path.join(temp_dir, 'plugins', 'profile', '*', '*.xplane.riegeli')
    )
    return xspace_to_tool_names(
        xplane_files, enable_dcn_analyzer=enable_dcn_analyzer
    )


def xspace_to_tool_names(
    xspace_paths: Sequence[Any] | Any,
    *,
    enable_dcn_analyzer: bool | None = None,
) -> list[str]:
  """Converts XSpace to all the available tool names.

  Args:
    xspace_paths: A list of XSpace paths, or ProfileData/ProfileSession objects.
    enable_dcn_analyzer: Optional per-request override for listing the DCN
      Analyzer tool.

  Returns:
    Returns a list of tool names.
  """
  if _is_profile_data_or_session(xspace_paths):
    return profile_data_to_tool_names(
        xspace_paths, enable_dcn_analyzer=enable_dcn_analyzer
    )

  raw_data, success = _pywrap_profiler_plugin.xspace_to_tools_data(
      xspace_paths,
      'tool_names',
      {'enable_dcn_analyzer': is_dcn_analyzer_enabled(enable_dcn_analyzer)},
  )
  if success:
    return raw_data.decode().split(',')
  return []


def xspace_to_tool_data(
    xspace_paths: Sequence[Any] | Any,
    tool: str,
    params: Mapping[str, Any],
    xspace_wrapper_func: Callable[..., tuple[Any, bool]] | None = None,
) -> tuple[Any, str]:
  """Converts XSpace to tool data string.

  Args:
    xspace_paths: A list of XSpace paths, or ProfileData/ProfileSession objects.
    tool: A string of tool name.
    params: user input parameters.
    xspace_wrapper_func: A callable that takes a list of strings and a tool and
      returns the raw data. If failed, raw data contains the error message.

  Returns:
    Returns a string of tool data and the content type for the response.
  """
  if xspace_wrapper_func is None and _is_profile_data_or_session(xspace_paths):
    return profile_data_to_tool_data(xspace_paths, tool, params)

  if xspace_wrapper_func is None:
    xspace_wrapper_func = _pywrap_profiler_plugin.xspace_to_tools_data
  if tool.endswith('^'):
    old_tool = tool
    tool = tool[:-1]  # Remove the trailing '^'
    logger.warning(
        'Received old tool format: %s; mapped to new format: %s', old_tool, tool
    )
  data = None
  content_type = 'application/json'
  options = {}
  options['use_saved_result'] = params.get('use_saved_result', True)
  if tool == 'trace_viewer':
    options = dict(params.get('trace_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      if options.get('format') == 'pb':
        data = raw_data
        content_type = 'application/octet-stream'
      else:
        data = process_raw_trace(raw_data)
  elif tool == 'trace_viewer@':
    options = dict(params.get('trace_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    options['hosts'] = params.get('hosts', [])
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
      if options.get('format') == 'pb':
        content_type = 'application/octet-stream'
  elif tool == 'overview_page':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'input_pipeline_analyzer':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'framework_op_stats':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
    # Try legacy tool name: Handle backward compatibility with lower TF version
  elif tool == 'kernel_stats':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'memory_profile':
    # Memory profile handles one host at a time.
    assert len(xspace_paths) == 1
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
  elif tool == 'pod_viewer':
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
  elif tool == 'op_profile':
    options['group_by'] = params.get('group_by', 'program')
    if params.get('program_serving_metadata') is not None:
      options['program_serving_metadata'] = params['program_serving_metadata']
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
  elif tool == 'hlo_op_profile':
    options['group_by'] = params.get('group_by', 'program')
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
  elif tool in ('hlo_stats', 'hlo_op_stats'):
    json_data, success = xspace_wrapper_func(xspace_paths, 'hlo_stats', options)
    if success:
      data = json_data
  elif tool == 'roofline_model':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'graph_viewer':
    download_hlo_types = ['pb', 'pbtxt', 'json', 'short_txt', 'long_txt']
    graph_html_type = 'graph'
    options = dict(params.get('graph_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
      content_type = 'text/plain'
      data_type = options.get('type', '')
      if data_type in download_hlo_types:
        content_type = 'application/octet-stream'
      if data_type == graph_html_type:
        content_type = 'text/html'
    else:
      # TODO(tf-profiler) Handle errors for other tools as well,
      # to pass along the error message to client
      if isinstance(raw_data, bytes):
        raw_data = raw_data.decode('utf-8')
      raise ValueError(raw_data)
  elif tool == 'memory_viewer':
    view_memory_allocation_timeline = params.get(
        'view_memory_allocation_timeline', False
    )
    options = {
        'module_name': params.get('module_name'),
        'program_id': params.get('program_id'),
        'view_memory_allocation_timeline': view_memory_allocation_timeline,
        'memory_space': params.get('memory_space', ''),
    }
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
      if view_memory_allocation_timeline:
        content_type = 'text/html'
  elif tool == 'megascale_stats':
    options = {
        'host_name': params.get('host'),
        'perfetto': params.get('perfetto', False),
    }
    if 'group_tiny_events' in params:
      options['group_tiny_events'] = params['group_tiny_events']
    raw_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = raw_data
      if options['perfetto']:
        content_type = 'application/octet-stream'
    else:
      if isinstance(raw_data, bytes):
        raw_data = raw_data.decode('utf-8', errors='replace')
      raise ValueError(raw_data)
  elif tool == 'inference_profile':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'perf_counters':
    if 'show_zeros' in params:
      options['show_zeros'] = params['show_zeros']
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'kernel_utilization':
    options.update(params)
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'utilization_viewer':
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'smart_suggestion':
    options['refresh_suggestion'] = params.get('refresh_suggestion', False)
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'kernel_viewer':
    host = params.get('host')
    options.update({
        'request_type': params.get('request_type', ''),
        'kernel_name': params.get('kernel_name', ''),
        'hlo_module': params.get('hlo_module', ''),
        'host_name': '' if host in (None, _ALL_HOSTS) else host,
    })
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
  elif tool == 'grpc_metrics':
    disabled_reason = get_tool_disabled_reason(tool)
    if disabled_reason is not None:
      raise ValueError(disabled_reason)
    json_data, success = xspace_wrapper_func(xspace_paths, tool, options)
    if success:
      data = json_data
    else:
      if isinstance(json_data, bytes):
        json_data = json_data.decode('utf-8', errors='replace')
      raise ValueError(json_data)
  else:
    logger.warning('%s is not a known xplane tool', tool)
  return data, content_type


def json_to_csv_string(json_data: Any) -> str:
  """Converts internal profile JSON format to a CSV string."""
  return csv_writer.json_to_csv_string(json_data)
