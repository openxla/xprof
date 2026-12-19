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
import types
from typing import Any, ClassVar, NoReturn

from xprof.convert import csv_writer
from xprof.convert import trace_events_json
from xprof.protobuf import (
    trace_events_old_pb2,
)
from xprof.convert import _pywrap_profiler_plugin


logger = logging.getLogger('tensorboard')

_ALL_HOSTS = 'ALL_HOSTS'

# Maps legacy or alternate client tool tags (keys) to canonical XProf tool names
# in `profile_plugin.XPLANE_TOOLS` (values), so `xspace_to_tool_data` dispatch
# branches and `XPLANE_TOOLS_*` host sets only need canonical names.
TOOL_ALIASES = types.MappingProxyType({
    'hlo_op_stats': 'hlo_stats',
    'hlo_op_profile': 'op_profile',
    'input_pipeline': 'input_pipeline_analyzer',
    'tensorflow_stats': 'framework_op_stats',
})

_ERROR_RAISING_TOOLS = frozenset({
    'trace_viewer',
    'trace_viewer@',
    'graph_viewer',
    'megascale_stats',
})
_SIMPLE_XPLANE_TOOLS = frozenset({
    'overview_page',
    'input_pipeline_analyzer',
    'framework_op_stats',
    'kernel_stats',
    'pod_viewer',
    'hlo_stats',
    'utilization_viewer',
})
_DOWNLOAD_HLO_TYPES = frozenset(
    {'pb', 'pbtxt', 'json', 'short_txt', 'long_txt'}
)
_GRAPH_HTML_TYPE = 'graph'


class HttpStatusError(Exception):
  """Base exception for request and converter errors mapped to HTTP statuses.

  Attributes:
    http_status: HTTP status code returned by route handlers for this error.
  """

  http_status: ClassVar[int]


class BadRequestError(HttpStatusError, ValueError):
  """Client request contains invalid or missing parameters.

  Attributes:
    http_status: HTTP status code mapped by route handlers (400).
  """

  http_status: ClassVar[int] = 400


class NotFoundError(HttpStatusError, ValueError):
  """Requested profiling entity or artifact was not found.

  Attributes:
    http_status: HTTP status code mapped by route handlers (404).
  """

  http_status: ClassVar[int] = 404


def _decode_error_message(raw_data: Any) -> str:
  """Decodes raw converter error output to a UTF-8 string safely."""
  if isinstance(raw_data, bytes):
    return raw_data.decode('utf-8', errors='replace')
  return '' if raw_data is None else str(raw_data)


def _raise_tool_error(raw_data: Any, status_code: int) -> NoReturn:
  """Raises a typed exception matching a converter failure status code."""
  message = _decode_error_message(raw_data)
  if status_code == _pywrap_profiler_plugin.StatusCode.INVALID_ARGUMENT:
    raise BadRequestError(message)
  if status_code == _pywrap_profiler_plugin.StatusCode.NOT_FOUND:
    raise NotFoundError(message)
  raise ValueError(message)


def _build_tool_options(
    tool: str, params: Mapping[str, Any], xspace_paths: Any
) -> dict[str, Any] | None:
  """Builds converter options for a canonical XPlane tool, or None if unknown."""
  options: dict[str, Any] = {
      'use_saved_result': params.get('use_saved_result', True)
  }
  if tool in _SIMPLE_XPLANE_TOOLS:
    return options
  if tool == 'memory_profile':
    # Memory profile handles one host at a time.
    assert len(xspace_paths) == 1
    return options
  if tool == 'trace_viewer':
    options = dict(params.get('trace_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    return options
  if tool == 'trace_viewer@':
    options = dict(params.get('trace_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    options['hosts'] = params.get('hosts', [])
    return options
  if tool == 'op_profile':
    options['group_by'] = params.get('group_by', 'program')
    if params.get('program_serving_metadata') is not None:
      options['program_serving_metadata'] = params['program_serving_metadata']
    return options
  if tool == 'roofline_model':
    if params.get('apply_time_scale_multiplier') is not None:
      options['apply_time_scale_multiplier'] = parse_bool_option(
          params['apply_time_scale_multiplier']
      )
    return options
  if tool == 'graph_viewer':
    options = dict(params.get('graph_viewer_options', {}))
    options['use_saved_result'] = params.get('use_saved_result', True)
    return options
  if tool == 'memory_viewer':
    options.update({
        'module_name': params.get('module_name'),
        'program_id': params.get('program_id'),
        'view_memory_allocation_timeline': params.get(
            'view_memory_allocation_timeline', False
        ),
        'memory_space': params.get('memory_space', ''),
    })
    return options
  if tool == 'megascale_stats':
    options.update({
        'host_name': params.get('host'),
        'perfetto': params.get('perfetto', False),
    })
    if 'group_tiny_events' in params:
      options['group_tiny_events'] = params['group_tiny_events']
    return options
  if tool == 'inference_profile':
    for key in ('session_id', 'request_column', 'batch_column'):
      if params.get(key):
        options[key] = params[key]
    return options
  if tool == 'perf_counters':
    if 'show_zeros' in params:
      options['show_zeros'] = params['show_zeros']
    return options
  if tool == 'kernel_utilization':
    options.update(params)
    return options
  if tool == 'smart_suggestion':
    options['refresh_suggestion'] = params.get('refresh_suggestion', False)
    return options
  if tool == 'kernel_viewer':
    host = params.get('host')
    options.update({
        'request_type': params.get('request_type', ''),
        'kernel_name': params.get('kernel_name', ''),
        'hlo_module': params.get('hlo_module', ''),
        'host_name': '' if host in (None, _ALL_HOSTS) else host,
    })
    return options
  return None


def _format_tool_response(
    tool: str, raw_data: Any, options: Mapping[str, Any]
) -> tuple[Any, str]:
  """Formats converter output and determines its HTTP content type."""
  if tool == 'trace_viewer':
    if options.get('format') == 'pb':
      return raw_data, 'application/octet-stream'
    return process_raw_trace(raw_data), 'application/json'
  if tool == 'trace_viewer@':
    content_type = (
        'application/octet-stream'
        if options.get('format') == 'pb'
        else 'application/json'
    )
    return raw_data, content_type
  if tool == 'graph_viewer':
    content_type = 'text/plain'
    data_type = options.get('type', '')
    if data_type in _DOWNLOAD_HLO_TYPES:
      content_type = 'application/octet-stream'
    if data_type == _GRAPH_HTML_TYPE and options.get('format') == 'html':
      content_type = 'text/html'
    return raw_data, content_type
  if tool == 'memory_viewer':
    content_type = (
        'text/html'
        if options.get('view_memory_allocation_timeline')
        else 'application/json'
    )
    return raw_data, content_type
  if tool == 'megascale_stats':
    content_type = (
        'application/octet-stream'
        if options.get('perfetto')
        else 'application/json'
    )
    return raw_data, content_type
  return raw_data, 'application/json'


def canonical_tool_name(tool: str) -> str:
  """Resolves a legacy or alternate tool name to its canonical XProf name."""
  return TOOL_ALIASES.get(tool, tool)


def parse_bool_option(value: Any) -> bool:
  """Parses a boolean tool option from a bool, string, or scalar."""
  if isinstance(value, bool):
    return value
  if isinstance(value, str):
    return value.lower() in ('true', '1')
  return bool(value)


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
  ) -> tuple[Any, bool, int]:
    return _pywrap_profiler_plugin.xspace_to_tools_data_from_byte_string_with_status(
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


def profile_data_to_tool_names(profile_data: Any) -> list[str]:
  """Converts ProfileData or ProfileSession to all the available tool names.

  Args:
    profile_data: A ProfileData or ProfileSession object, or a sequence of them.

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
    return xspace_to_tool_names(xplane_files)


def xspace_to_tool_names(xspace_paths: Sequence[Any] | Any) -> list[str]:
  """Converts XSpace to all the available tool names.

  Args:
    xspace_paths: A list of XSpace paths, or ProfileData/ProfileSession objects.

  Returns:
    Returns a list of tool names.
  """
  if _is_profile_data_or_session(xspace_paths):
    return profile_data_to_tool_names(xspace_paths)

  raw_data, success = _pywrap_profiler_plugin.xspace_to_tools_data(
      xspace_paths, 'tool_names'
  )
  if success:
    return raw_data.decode().split(',')
  return []


def xspace_to_tool_data(
    xspace_paths: Sequence[Any] | Any,
    tool: str,
    params: Mapping[str, Any],
    xspace_wrapper_func: Callable[..., tuple[Any, bool, int]] | None = None,
) -> tuple[Any, str]:
  """Converts XSpace to tool data string.

  Args:
    xspace_paths: A list of XSpace paths, or ProfileData/ProfileSession objects.
    tool: A string of tool name.
    params: user input parameters.
    xspace_wrapper_func: A callable that takes `(xspace_paths, tool, options)`
      and returns `(data, ok, status_code)`. When `ok` is False, `data` contains
      the converter error message and `status_code` is a canonical `StatusCode`.

  Returns:
    Returns a string of tool data and the content type for the response.

  Raises:
    BadRequestError: If a tool in `_ERROR_RAISING_TOOLS` fails with
      `StatusCode.INVALID_ARGUMENT`.
    NotFoundError: If a tool in `_ERROR_RAISING_TOOLS` fails with
      `StatusCode.NOT_FOUND`.
    ValueError: If a tool in `_ERROR_RAISING_TOOLS` fails with any other status
      code.
  """
  if tool.endswith('^'):
    old_tool = tool
    tool = tool[:-1]  # Remove the trailing '^'
    logger.warning(
        'Received old tool format: %s; mapped to new format: %s', old_tool, tool
    )
  tool = canonical_tool_name(tool)

  if xspace_wrapper_func is None and _is_profile_data_or_session(xspace_paths):
    return profile_data_to_tool_data(xspace_paths, tool, params)

  if xspace_wrapper_func is None:
    xspace_wrapper_func = (
        _pywrap_profiler_plugin.xspace_to_tools_data_with_status
    )

  options = _build_tool_options(tool, params, xspace_paths)
  if options is None:
    logger.warning('%s is not a known xplane tool', tool)
    return None, 'application/json'

  raw_data, success, status_code = xspace_wrapper_func(
      xspace_paths, tool, options
  )
  if not success:
    if tool in _ERROR_RAISING_TOOLS:
      _raise_tool_error(raw_data, status_code)
    return None, 'application/json'

  return _format_tool_response(tool, raw_data, options)


def json_to_csv_string(json_data: Any, table_index: int = 0) -> str:
  """Converts internal profile JSON format to a CSV string."""
  try:
    return csv_writer.json_to_csv_string(json_data, table_index=table_index)
  except csv_writer.InvalidCsvDataError as e:
    raise BadRequestError(str(e)) from e
