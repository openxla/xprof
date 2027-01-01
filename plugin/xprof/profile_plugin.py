# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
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
"""The TensorBoard plugin for performance profiling."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import getpass
import gzip
import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from typing import Any, ClassVar, TextIO, TypedDict
import urllib.parse

from etils import epath
import etils.epath.backend
from werkzeug import wrappers

from xprof.convert.events_db.python import pywrap_events_db_c_api
from xprof import profile_io
from xprof import version
from xprof.convert import counter_extractor
from xprof.convert import raw_to_tool_data as convert
from xprof.standalone.tensorboard_shim import base_plugin
from xprof.standalone.tensorboard_shim import plugin_asset_util
from xprof.convert import _pywrap_profiler_plugin

logger = logging.getLogger('tensorboard.plugins.profile')
logger.setLevel(logging.INFO)
if not logger.handlers:
  handler = logging.StreamHandler(sys.stderr)
  formatter = logging.Formatter(
      '%(levelname)s %(asctime)s [%(filename)s:%(lineno)d] %(message)s'
  )
  handler.setFormatter(formatter)
  logger.addHandler(handler)
  logger.propagate = False

try:
  import tensorflow.compat.v2 as tf  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  tf.enable_v2_behavior()
except ImportError:
  logger.info(
      'Disabling some remote capture features as tensorflow is not available'
  )
  tf = None

# The prefix of routes provided by this plugin.
TB_NAME = 'plugins'
PLUGIN_NAME = 'profile'

BASE_ROUTE = '/'
INDEX_JS_ROUTE = '/index.js'
INDEX_HTML_ROUTE = '/index.html'
BUNDLE_JS_ROUTE = '/bundle.js'
STYLES_CSS_ROUTE = '/styles.css'
MATERIALICONS_WOFF2_ROUTE = '/materialicons.woff2'
MATERIAL_SYMBOLS_WOFF2_ROUTE = '/material_symbols_outlined.woff2'
TRACE_VIEWER_INDEX_HTML_ROUTE = '/trace_viewer_index.html'
TRACE_VIEWER_INDEX_JS_ROUTE = '/trace_viewer_index.js'
TRACE_VIEWER_V2_JS_ROUTE = '/trace_viewer_v2.js'
TRACE_VIEWER_V2_WASM_ROUTE = '/trace_viewer_v2.wasm'
ZONE_JS_ROUTE = '/zone.js'
RUNTIME_JS_ROUTE = '/runtime.js'
DATA_ROUTE = '/data'
DATA_CSV_ROUTE = '/data_csv'
VERSION_ROUTE = '/version'
RUNS_ROUTE = '/runs'
RUN_TOOLS_ROUTE = '/run_tools'
HOSTS_ROUTE = '/hosts'
HLO_MODULE_LIST_ROUTE = '/module_list'
CAPTURE_ROUTE = '/capture_profile'
LOCAL_ROUTE = '/local'
CONFIG_ROUTE = '/config'
CACHE_VERSION_FILE = 'cache_version.txt'
EVENTS_DB_CACHE_VERSION_FILE = 'events_db_cache_version.txt'
_EVENTS_DB_CACHE_VERSION = 2
_EVENTS_PARQUET_SUFFIX = '.events.parquet'
_PERF_COUNTERS_PARQUET_SUFFIX = '.perf_counters.parquet'
_HLO_OPS_PARQUET_FILE = 'all-hosts.hlo_ops.parquet'
_HLO_OPS_META_FILE = 'all-hosts.hlo_ops.meta.json'
_HLO_OPS_META_VERSION = 1
# Cache artifacts cleared by C++ `SessionSnapshot::ClearCacheFiles()`
# (`convert/repository.cc`, excluding `.xplane.riegeli`) plus Events DB Parquet
# caches and cache version/metadata files. `.hlo_proto.pb` is excluded because
# `ClearCacheFiles()` does not delete it and `run_tools_imp()` writes it during
# tool discovery.
_CACHE_ARTIFACT_SUFFIXES = (
    '.dcn_collective_stats.pb',
    '.op_stats_v2.pb',
    '.flat_op_stats_v2.pb',
    '.smart_suggestion.pb',
    '.SSTABLE',
    '.llo_xplane.pb',
    _EVENTS_PARQUET_SUFFIX,
    _PERF_COUNTERS_PARQUET_SUFFIX,
)
_CACHE_ARTIFACT_NAMES = frozenset({
    CACHE_VERSION_FILE,
    EVENTS_DB_CACHE_VERSION_FILE,
    _HLO_OPS_PARQUET_FILE,
    _HLO_OPS_META_FILE,
})


def _is_cache_artifact(basename: str) -> bool:
  """Returns True if `basename` is a known XProf or Events DB cache artifact."""
  return basename in _CACHE_ARTIFACT_NAMES or basename.endswith(
      _CACHE_ARTIFACT_SUFFIXES
  )


_EVENTS_DB_PARQUET_OPTIONS = pywrap_events_db_c_api.ParquetExportOptions(
    compression_type=pywrap_events_db_c_api.ArrowCompressionType.ZSTD,
    compression_level=3,
)
GENERATE_CACHE_ROUTE = '/generate_cache'
CROSS_ORIGIN_VARY_HEADER = (
    'Origin, Sec-Fetch-Site, Sec-Fetch-Mode, Sec-Fetch-Dest'
)

# Suffixes of "^, #, @" symbols represent different input data formats for the
# same tool.
# 1) '^': data generate from XPlane.
# 2) '#': data is in gzip format.
# 3) '@': data generate from proto, or tracetable for streaming trace viewer.
# 4) no suffix: data is in json format, ready to feed to frontend.
TOOLS = {
    'xplane': 'xplane.pb',
    'hlo_proto': 'hlo_proto.pb',
}

ALL_HOSTS = 'ALL_HOSTS'

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

_STANDARD_CAPTURE_ARGS = frozenset({
    'service_addr',
    'duration',
    'is_tpu_name',
    'worker_list',
    'num_retry',
    'host_tracer_level',
    'device_tracer_level',
    'python_tracer_level',
    'delay',
    'delay_ms',
})

_STRING_CAPTURE_OPTIONS = frozenset({
    'session_id',
    'override_hostname',
    'override_hostnames',
    'tpu_trace_mode',
    'tpu_cpu_perf_counter_profile_events',
    'tpu_cpu_perf_counter_configs',
    'tpu_perf_counter_sets',
})

_SAFE_PATH_SEGMENT_RE = re.compile(r'^[A-Za-z0-9._-]{1,128}$')


def _is_safe_path_segment(value: str) -> bool:
  """Returns True if value is a single safe filename/directory segment."""
  return bool(_SAFE_PATH_SEGMENT_RE.fullmatch(value)) and value not in (
      '.',
      '..',
  )


_INVALID_RUN_ERROR = 'Invalid "run" parameter'
_INVALID_MODULE_NAME_ERROR = 'Invalid "module_name" parameter'
_RUN_NOT_FOUND_ERROR = 'Run not found'
_PROFILE_DATA_READ_ERROR = 'Failed to read profile data.'
_MULTI_SLASH_RE = re.compile(r'/+')


class _RequestError(Exception):
  """Base exception for client request errors mapped to HTTP status codes.

  Attributes:
    http_status: HTTP status code returned by route handlers for this error.
  """

  http_status: ClassVar[int]


class InvalidParameterError(_RequestError, ValueError):
  """A request query parameter is invalid or unsafe."""

  http_status: ClassVar[int] = 400


class RunNotFoundError(_RequestError, FileNotFoundError, RuntimeError):
  """A requested profile run directory does not exist.

  Route handlers map this error to HTTP 404 via `_RequestError.http_status`.
  Inherits from FileNotFoundError and RuntimeError for backwards compatibility
  with callers and downstream code that catch either exception on unknown runs.
  """

  http_status: ClassVar[int] = 404


def _parse_uri(path: str) -> tuple[str, str] | None:
  """Splits a URI into (lowercase_scheme, rest) if syntactically well-formed.

  Args:
    path: Candidate URI string.

  Returns:
    A `(scheme, rest)` tuple with `scheme` lowercased, or None if `path` lacks
    a valid scheme separator or contains NUL bytes, backslashes, or slashes in
    the scheme.
  """
  if '://' not in path or '\x00' in path or '\\' in path:
    return None
  scheme, rest = path.split('://', 1)
  if not scheme or '/' in scheme:
    return None
  return scheme.lower(), rest


def _to_local_path(path: str) -> str | None:
  """Returns a local filesystem path for local paths and file:/// URIs.

  Args:
    path: Local filesystem path or URI string.

  Returns:
    The local filesystem path, or None if `path` is empty, contains NUL bytes,
    uses a remote URI scheme, has a non-empty file:// authority (such as
    file://evilhost/path), or is a UNC-style file://// path.
  """
  if not path or '\x00' in path:
    return None
  if '://' not in path:
    return path
  parsed = _parse_uri(path)
  if parsed is None:
    return None
  scheme, rest = parsed
  if scheme != 'file' or not rest.startswith('/') or rest.startswith('//'):
    return None
  return rest


def _parse_remote_uri(path: str) -> tuple[str, str] | None:
  """Parses a non-file URI into (lowercase_scheme, normalized_rest).

  Args:
    path: Candidate remote URI string.

  Returns:
    A `(scheme, normalized_rest)` tuple with trailing slashes stripped from the
    remainder, or None if `path` is not a valid non-file URI or has an empty
    or slash-prefixed authority/path.
  """
  parsed = _parse_uri(path)
  if parsed is None:
    return None
  scheme, rest = parsed
  if scheme == 'file':
    return None
  normalized = rest.rstrip('/')
  if not normalized or normalized.startswith('/'):
    return None
  return scheme, normalized


def _parse_valid_remote_uri_root(path: str) -> tuple[str, str] | None:
  """Parses a remote URI root and rejects traversal segments ('.', '..').

  Args:
    path: Candidate remote URI root directory string.

  Returns:
    A `(scheme, norm_root)` tuple, or None if `path` is not a valid remote URI
    or contains '.' or '..' path segments.
  """
  parsed = _parse_remote_uri(path)
  if parsed is None:
    return None
  scheme, norm_root = parsed
  if any(seg in ('.', '..') for seg in norm_root.split('/')):
    return None
  return scheme, norm_root


def _is_safe_remote_uri_path(path: str) -> bool:
  """Checks whether a path is a non-file URI without traversal segments.

  Args:
    path: Candidate remote URI path.

  Returns:
    True if `path` is a valid remote URI containing no empty, '.', or '..'
    segments; False otherwise.
  """
  parsed = _parse_remote_uri(path)
  if parsed is None:
    return False
  _, normalized = parsed
  return all(seg not in ('', '.', '..') for seg in normalized.split('/'))


def _is_within_uri_root(
    target: str, root: str, *, allow_equal: bool = False
) -> bool:
  """Returns True if remote URI target is lexically contained within root.

  Allows benign repeated slashes in the configured root (e.g.
  gs://bucket//logs) and targets matching either the exact or collapsed-slash
  root prefix, while rejecting traversal segments in the root and any empty
  or traversal segments in the relative suffix.

  Args:
    target: Candidate remote URI path to validate.
    root: Configured remote URI root directory.
    allow_equal: Whether target equal to root is permitted.
  """
  parsed_target = _parse_remote_uri(target)
  parsed_root = _parse_valid_remote_uri_root(root)
  if parsed_target is None or parsed_root is None:
    return False
  target_scheme, norm_target = parsed_target
  root_scheme, norm_root = parsed_root
  if target_scheme != root_scheme:
    return False
  collapsed_root = _MULTI_SLASH_RE.sub('/', norm_root)
  prefixes = (
      (norm_root,)
      if collapsed_root == norm_root
      else (norm_root, collapsed_root)
  )
  for prefix in prefixes:
    if allow_equal and norm_target == prefix:
      return True
    if norm_target.startswith(prefix + '/'):
      rel_suffix = norm_target[len(prefix) + 1 :]
      if rel_suffix and all(
          seg not in ('', '.', '..') for seg in rel_suffix.split('/')
      ):
        return True
  return False


def _is_within_local_root(
    target: str, root: str, *, allow_equal: bool = False
) -> bool:
  """Returns True if target resolves within root after resolving symlinks."""
  if not target or not root:
    return False
  real_root = os.path.realpath(root)
  real_target = os.path.realpath(target)
  try:
    if os.path.commonpath([real_root, real_target]) != real_root:
      return False
  except ValueError:
    return False
  return allow_equal or real_target != real_root


def _is_within_root(
    target: str, root: str, *, allow_equal: bool = False
) -> bool:
  """Returns True if target is within root (local, file:///, or remote URI)."""
  local_root = _to_local_path(root)
  if local_root is not None:
    local_target = _to_local_path(target)
    if local_target is None:
      return False
    return _is_within_local_root(
        local_target, local_root, allow_equal=allow_equal
    )
  return _is_within_uri_root(target, root, allow_equal=allow_equal)


# Keep in sync with IsSafeFilenameComponent in file_utils.cc.
def _is_safe_filename_component(value: str) -> bool:
  """Returns True if value is a single safe filename component.

  Unlike _is_safe_path_segment (which uses a strict allowlist regex for
  generated filenames), this permits characters such as spaces, parentheses, and
  non-drive colons that appear in valid HLO module names and timestamped run
  names while rejecting path separators, NUL bytes, traversal dots, and drive
  prefixes.

  Args:
    value: Candidate filename or path component string.
  """
  if (
      not value
      or value in ('.', '..')
      or '/' in value
      or '\\' in value
      or '\x00' in value
  ):
    return False
  return not (
      len(value) >= 2
      and value[0].isascii()
      and value[0].isalpha()
      and value[1] == ':'
  )


def _split_safe_relative_segments(path: str) -> tuple[str, ...] | None:
  """Splits a POSIX relative path into validated safe filename components.

  Args:
    path: Relative path string using POSIX '/' separators.

  Returns:
    A tuple of validated segments, or None if `path` is empty, starts or ends
    with '/', contains empty segments (so `scheme://` forms are rejected), or
    has any unsafe segment.
  """
  segments = tuple(path.split('/'))
  if not all(_is_safe_filename_component(segment) for segment in segments):
    return None
  return segments


def _validate_run_name(run: str) -> tuple[str, ...]:
  """Validates a frontend run name and returns its non-empty path segments.

  Args:
    run: Frontend run name using POSIX '/' separators.

  Returns:
    A tuple of validated non-empty path segments.

  Raises:
    InvalidParameterError: If `run` is empty, starts with '/', contains empty
      segments (so `scheme://` forms are rejected), or has any unsafe path
      segment.
  """
  segments = _split_safe_relative_segments(run.removesuffix('/'))
  if segments is None:
    raise InvalidParameterError(_INVALID_RUN_ERROR)
  return segments


def _normalize_tb_run_name(tb_run: str) -> str | None:
  """Normalizes a discovered TensorBoard run name to POSIX '/' separators.

  Args:
    tb_run: Relative TensorBoard run path (e.g. '.', 'train', or 'a/b').

  Returns:
    '.' for the root run, a validated POSIX '/'-separated run name, or None if
    `tb_run` is empty, starts or ends with '/', contains empty segments (so
    `scheme://` forms are rejected), or has any unsafe path segment.
  """
  if tb_run == '.':
    return '.'
  segments = _split_safe_relative_segments(tb_run.replace(os.sep, '/'))
  if segments is None:
    return None
  return '/'.join(segments)


def _join_logdir_path(base: str, *parts: str) -> str:
  """Joins path segments onto a local logdir path or remote URI.

  Args:
    base: Local filesystem directory path or remote URI prefix.
    *parts: Relative path segments to append to `base`.

  Returns:
    The joined path using POSIX '/' separators when `base` is a remote URI, or
    `os.path.join(base, *parts)` for local paths.
  """
  if not parts:
    return base
  if _parse_remote_uri(base) is not None:
    normalized_parts = [part.replace(os.sep, '/') for part in parts]
    return '/'.join([base.rstrip('/'), *normalized_parts])
  return os.path.join(base, *parts)


def _get_validated_module_name(request: wrappers.Request) -> str | None:
  """Extracts and validates the optional module_name query parameter.

  Args:
    request: Incoming Werkzeug HTTP request.

  Returns:
    The validated `module_name` query parameter string, or None if omitted.

  Raises:
    InvalidParameterError: If `module_name` is non-empty and not a safe
      filename component.
  """
  module_name = request.args.get('module_name')
  if module_name and not _is_safe_filename_component(module_name):
    raise InvalidParameterError(_INVALID_MODULE_NAME_ERROR)
  return module_name


HostMetadata = TypedDict('HostMetadata', {'hostname': str})

_EXTENSION_TO_TOOL = {extension: tool for tool, extension in TOOLS.items()}
_EXTENSION_TO_TOOL['xplane.riegeli'] = 'xplane'

_FILENAME_RE = re.compile(
    r"""
    (?:            # Start optional non-capturing group for the host.
      (.*)         #   Capture group 1: The host name.
      \.           #   A literal dot.
    )?             # End optional non-capturing group.
    (              # Start capture group 2: The tool extension.
    """
    + '|'.join(re.escape(v) for v in _EXTENSION_TO_TOOL.keys())
    + r"""
    )              # End capture group 2.
    """,
    re.VERBOSE,
)


# Tools that can be generated from xplane end with ^.
XPLANE_TOOLS = [
    'trace_viewer',  # non-streaming before TF 2.13
    'trace_viewer@',  # streaming since TF 2.14
    'overview_page',
    'input_pipeline_analyzer',
    'framework_op_stats',
    'kernel_stats',
    'memory_profile',
    'pod_viewer',
    'op_profile',
    'hlo_stats',
    'roofline_model',
    'inference_profile',
    'memory_viewer',
    'graph_viewer',
    'megascale_stats',
    'perf_counters',
    'utilization_viewer',
    'kernel_utilization',
    'smart_suggestion',
    'kernel_viewer',
    'events_db',
]

XPLANE_TOOLS_SET = frozenset(XPLANE_TOOLS)
DEFAULT_CACHE_TOOLS = ('overview_page', 'trace_viewer@')

# XPlane generated tools that support all host mode.
XPLANE_TOOLS_ALL_HOSTS_SUPPORTED = frozenset([
    'input_pipeline_analyzer',
    'framework_op_stats',
    'kernel_stats',
    'overview_page',
    'pod_viewer',
    'megascale_stats',
])

# XPlane generated tools that only support all host mode.
XPLANE_TOOLS_ALL_HOSTS_ONLY = frozenset(
    ['events_db', 'overview_page', 'pod_viewer', 'smart_suggestion']
)

# XPlane /data converters that require a single XSpace and must resolve to a
# single default host when host is ALL_HOSTS or omitted (distinct from
# XPLANE_TOOLS_ALL_HOSTS_SUPPORTED, which only controls whether /hosts
# advertises an ALL_HOSTS dropdown entry).
XPLANE_TOOLS_SINGLE_HOST_ONLY = frozenset([
    'trace_viewer',
    'memory_profile',
    'utilization_viewer',
    'kernel_utilization',
    'kernel_viewer',
])

# Rate limiter constants, the GCS quota defined below
# https://cloud.google.com/storage/quotas#rate-quotas.
# currently set to 1000 request per minute.
# TODO(kcai): The assumption on the average number of subdirs is not
# always true. If this is not sufficient, we can consider a token-based
# approach that counts the number of subdirs after calling iterdir.
MAX_GCS_REQUESTS = 1000
LIMIT_WINDOW_SECONDS = 60
AVERAGE_SUBDIR_NUMBER = 10


def use_xplane(tool: str) -> bool:
  return tool in XPLANE_TOOLS


# HLO generated tools.
HLO_TOOLS = frozenset(['graph_viewer', 'memory_viewer'])


def use_hlo(tool: str) -> bool:
  return tool in HLO_TOOLS


def make_filename(host: str, tool: str) -> str:
  """Returns the name of the file containing data for the given host and tool.

  Args:
    host: Name of the host that produced the profile data, e.g., 'localhost'.
    tool: Name of the tool, e.g., 'trace_viewer'.

  Returns:
    The host name concatenated with the tool-specific extension, e.g.,
    'localhost.trace'.
  """
  filename = str(host) + '.' if host else ''
  if use_hlo(tool):
    tool = 'hlo_proto'
  elif use_xplane(tool):
    tool = 'xplane'
  return filename + TOOLS[tool]


def _parse_filename(filename: str) -> tuple[str | None, str | None]:
  """Returns the host and tool encoded in a filename in the run directory.

  Args:
    filename: Name of a file in the run directory. The name might encode a host
      and tool, e.g., 'host.tracetable', 'host.domain.op_profile.json', or just
      a tool, e.g., 'trace', 'tensorflow_stats.pb'.

  Returns:
    A tuple (host, tool) containing the names of the host and tool, e.g.,
    ('localhost', 'trace_viewer'). Either of the tuple's components can be None.
  """
  m = _FILENAME_RE.fullmatch(filename)
  if m is None:
    return filename, None
  return m.group(1), _EXTENSION_TO_TOOL[m.group(2)]


def _get_hosts(filenames: Sequence[str]) -> set[str]:
  """Parses a sequence of filenames and returns the set of hosts.

  Args:
    filenames: A sequence of filenames (just basenames, no directory).

  Returns:
    A set of host names encoded in the filenames.
  """
  hosts = set()
  for name in filenames:
    host, _ = _parse_filename(name)
    if host:
      hosts.add(host)
  return hosts


def _get_tools(filenames: Sequence[str], profile_run_dir: str) -> set[str]:
  """Parses a sequence of filenames and returns the set of tools.

  If xplane is present in the repository, add tools that can be generated by
  xplane if we don't have a file for the tool.

  Args:
    filenames: A sequence of filenames.
    profile_run_dir: The run directory of the profile.

  Returns:
    A set of tool names encoded in the filenames.
  """
  tools = set()
  found = set()
  xplane_files = []
  for name in filenames:
    host, tool = _parse_filename(name)
    if tool == 'xplane':
      xplane_files.append((host is None, host or '', name))
      continue
    elif tool == 'hlo_proto':
      continue
    elif tool:
      tools.add(tool)
      if tool[-1] in ('@'):
        found.add(tool[:-1])
      else:
        found.add(tool)
  # Sort by parsed hostname so xspace_to_tool_names pre-warms the first sorted
  # host selected by single-host tools such as kernel_viewer.
  xplane_filenames = [
      os.path.join(profile_run_dir, name)
      for _, _, name in sorted(xplane_files)
  ]
  # profile_run_dir might be empty, like in cloud AI use case.
  if not profile_run_dir:
    if xplane_filenames:
      for item in XPLANE_TOOLS:
        if item[:-1] not in found:
          tools.add(item)
  else:
    try:
      if xplane_filenames:
        return set(convert.xspace_to_tool_names(xplane_filenames))
    except AttributeError:
      logger.warning('XPlane converters are available after Tensorflow 2.4')
  return tools


@wrappers.Request.application
def version_route(_: wrappers.Request) -> wrappers.Response:
  return respond(version.__version__, 'text/plain')


def respond(
    body: Any,
    content_type: str,
    code: int = 200,
    content_encoding: tuple[str, str] | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> wrappers.Response:
  """Create a Werkzeug response, handling JSON serialization and CSP.

  Args:
    body: For JSON responses, a JSON-serializable object; otherwise, a raw
      `bytes` string or Unicode `str` (which will be encoded as UTF-8).
    content_type: Response content-type (`str`); use `application/json` to
      automatically serialize structures.
    code: HTTP status code (`int`).
    content_encoding: Response Content-Encoding header ('str'); e.g. 'gzip'. If
      the content type is not set, The data would be compressed and the content
      encoding would be set to gzip.
    extra_headers: Optional additional headers to add to the response.

  Returns:
    A `werkzeug.wrappers.Response` object.
  """
  if content_type == 'application/json' and isinstance(
      body, (dict, list, set, tuple)
  ):
    body = json.dumps(body, sort_keys=True)
  if not isinstance(body, bytes):
    body = body.encode('utf-8')
  csp_parts = {
      'default-src': ["'self'"],
      'script-src': [
          "'self'",
          "'unsafe-eval'",
          "'unsafe-inline'",
          'https://www.gstatic.com',
      ],
      'object-src': ["'none'"],
      'style-src': [
          "'self'",
          "'unsafe-inline'",
          'https://fonts.googleapis.com',
          'https://www.gstatic.com',
      ],
      'font-src': [
          "'self'",
          'https://fonts.googleapis.com',
          'https://fonts.gstatic.com',
          'data:',
      ],
      'connect-src': [
          "'self'",
          'data:',
          'www.gstatic.com',
      ],
      'img-src': [
          "'self'",
          'blob:',
          'data:',
      ],
      'frame-src': [
          "'self'",
          'https://ui.perfetto.dev',
      ],
      'worker-src': [
          "'self'",
          'blob:',
      ],
      'script-src-elem': [
          "'self'",
          "'unsafe-inline'",
          # Remember to restrict on integrity when importing from jsdelivr
          # Whitelist this domain to support hlo_graph_dumper html format
          'https://cdn.jsdelivr.net/npm/',
          'https://www.gstatic.com',
      ],
  }
  csp = ';'.join((' '.join([k] + v) for (k, v) in csp_parts.items()))
  headers = [
      ('Content-Security-Policy', csp),
      ('X-Content-Type-Options', 'nosniff'),
  ]
  if not extra_headers or not any(
      key.lower() == 'vary' for key in extra_headers
  ):
    headers.append(('Vary', CROSS_ORIGIN_VARY_HEADER))
  if content_encoding:
    headers.append(('Content-Encoding', content_encoding))  # pyrefly: ignore[bad-argument-type]
  else:
    headers.append(('Content-Encoding', 'gzip'))
    body = gzip.compress(body)

  if extra_headers is not None:
    headers.extend(extra_headers.items())

  return wrappers.Response(
      body, content_type=content_type, status=code, headers=headers
  )


def _respond_for_request_error(err: _RequestError) -> wrappers.Response:
  """Maps request validation and lookup errors to HTTP error responses."""
  return respond(str(err), 'text/plain', code=err.http_status)


def _plugin_assets(
    session_dir: str, runs: Sequence[str], plugin_name: str
) -> dict[str, Sequence[str]]:
  result = {}
  for run in runs:
    run_path = _tb_run_directory(session_dir, run)
    assets = plugin_asset_util.ListAssets(run_path, plugin_name)
    result[run] = assets
  return result


def _tb_run_directory(session_dir: str, run: str) -> str:
  """Returns the TensorBoard run directory for a TensorBoard run name.

  This helper returns the TensorBoard-level run directory (the one that would)
  contain tfevents files) for a given TensorBoard run name (aka the relative
  path from the session_dir root to this directory). For the root run '.'
  this is the bare session_dir path; for all other runs this is the
  session_dir joined with the run name.

  Args:
    session_dir: the TensorBoard log directory root path
    run: the TensorBoard run name, e.g. '.' or 'train'

  Returns:
    The TensorBoard run directory path, e.g. my/session_dir or
    my/session_dir/train.
  """
  return session_dir if run == '.' else _join_logdir_path(session_dir, run)


def _remote_plugin_dir(tb_run_directory: str) -> str:
  """Returns the normalized POSIX plugin directory URI for a remote run dir."""
  return (
      plugin_asset_util.PluginDirectory(
          tb_run_directory.rstrip('/'), PLUGIN_NAME
      )
      .replace('\\', '/')
      .rstrip('/')
  )


def hosts_from_xplane_filenames(
    filenames: Sequence[str], tool: str
) -> Sequence[str]:
  """Converts a sequence of filenames to a list of host names given a tool.

  Args:
    filenames: A sequence of filenames.
    tool: A string representing the profiling tool.

  Returns:
    A list of hostnames.
  """
  hosts = _get_hosts(filenames)
  if len(hosts) > 1:
    if tool in XPLANE_TOOLS_ALL_HOSTS_ONLY:
      hosts = [ALL_HOSTS]
    elif tool in XPLANE_TOOLS_ALL_HOSTS_SUPPORTED:
      hosts.add(ALL_HOSTS)
  return sorted(hosts)


def _get_bool_arg(
    args: Mapping[str, Any], arg_name: str, default: bool
) -> bool:
  """Gets a boolean argument from a request.

  Args:
    args: The werkzeug request arguments.
    arg_name: The name of the argument.
    default: The default value if the argument is not present.

  Returns:
    The boolean value of the argument.
  """
  arg_str = args.get(arg_name)
  if arg_str is None:
    return default
  return arg_str.lower() == 'true'


def _events_db_session_key(session_path: str) -> str:
  """Returns a canonical key matching `_events_db_dir_lock` for local dirs."""
  local_dir = _to_local_path(session_path)
  if local_dir is not None:
    return os.path.normcase(os.path.realpath(local_dir))
  return session_path.rstrip('/')


def _read_text_nofollow(path: str) -> str | None:
  """Reads UTF-8 text from `path`, or returns `None` if `path` is a symlink."""
  if os.path.islink(path):
    return None
  nofollow = getattr(os, 'O_NOFOLLOW', 0)
  # `open` owns the descriptor returned by `opener` and closes it even when
  # `path` cannot be read as a file (e.g., it is a directory).
  with open(
      path,
      'r',
      encoding='utf-8',
      opener=lambda target, flags: os.open(target, flags | nofollow),
  ) as f:
    return f.read()


def _atomic_write_text(path: str, content: str) -> None:
  """Atomically writes UTF-8 text to `path` via a dot-prefixed temp file."""
  directory = os.path.dirname(path) or '.'
  basename = os.path.basename(path)
  tmp_path: str | None = None
  try:
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=directory,
        prefix=f'.{basename}.',
        suffix='.tmp',
        delete=False,
    ) as f:
      tmp_path = f.name
      f.write(content)
    os.replace(tmp_path, path)
    tmp_path = None
  finally:
    if tmp_path is not None:
      # Best-effort cleanup so a secondary unlink failure never masks an error.
      with contextlib.suppress(OSError):
        os.unlink(tmp_path)


def _read_hlo_ops_meta(
    marker_path: str, sorted_hosts: Sequence[str]
) -> int | None:
  """Returns the cached HLO ops record count, or `None` if invalid.

  Args:
    marker_path: Path to the HLO ops completion marker JSON file.
    sorted_hosts: Expected sorted host names for the run.

  Returns:
    The non-negative integer record count from `marker_path`, or `None` if the
    marker is missing, unreadable, a symlink, or fails schema validation.
  """
  try:
    content = _read_text_nofollow(marker_path)
    if content is None:
      logger.warning(
          'Refusing to read symlink HLO ops marker file: %s', marker_path
      )
      return None
    metadata = json.loads(content)
  except (OSError, ValueError):
    return None
  if not isinstance(metadata, dict):
    return None
  meta_version = metadata.get('version')
  hosts = metadata.get('hosts')
  record_count = metadata.get('record_count')
  if (
      not isinstance(meta_version, int)
      or isinstance(meta_version, bool)
      or meta_version != _HLO_OPS_META_VERSION
  ):
    return None
  if not isinstance(hosts, list) or hosts != list(sorted_hosts):
    return None
  if (
      not isinstance(record_count, int)
      or isinstance(record_count, bool)
      or record_count < 0
  ):
    return None
  return record_count


def _write_hlo_ops_meta(
    marker_path: str, sorted_hosts: Sequence[str], record_count: int
) -> None:
  """Atomically writes the HLO ops completion marker JSON file."""
  payload = json.dumps({
      'version': _HLO_OPS_META_VERSION,
      'hosts': list(sorted_hosts),
      'record_count': record_count,
  })
  _atomic_write_text(marker_path, payload)


def _is_hlo_ops_aggregate_valid(
    marker_path: str, hlo_ops_path: str, sorted_hosts: Sequence[str]
) -> bool:
  """Returns whether the cached HLO ops aggregate matches `marker_path`."""
  record_count = _read_hlo_ops_meta(marker_path, sorted_hosts)
  return (
      record_count is not None
      and not os.path.islink(hlo_ops_path)
      and (os.path.exists(hlo_ops_path) == (record_count > 0))
  )


@contextlib.contextmanager
def _staged_xplane_path(
    xplane_path: epath.PathLike, staging_dir: str | None = None
) -> Iterator[str]:
  """Yields a local or `gs://` path readable by the Events DB converter.

  The converter reads local and `gs://` files directly, so only files on other
  remote file systems are copied to a local temporary file that is removed when
  the context exits.

  Args:
    xplane_path: The host's `.xplane.pb` file.
    staging_dir: Optional local directory in which to create the temporary
      staging directory. When `None`, uses the system default temp directory.

  Yields:
    A local or `gs://` path pointing to the `.xplane.pb` file.
  """
  input_path = str(xplane_path)
  if '://' not in input_path or input_path.startswith('gs://'):
    yield input_path
    return
  remote_path = (
      xplane_path
      if isinstance(xplane_path, epath.Path)
      else epath.Path(xplane_path)
  )
  with tempfile.TemporaryDirectory(
      dir=staging_dir, prefix='.xplane_stage.'
  ) as stage_dir:
    staged_input_path = os.path.join(stage_dir, 'input.xplane.pb')
    with (
        remote_path.open('rb') as remote_file,
        open(staged_input_path, 'wb') as staged_file,
    ):
      shutil.copyfileobj(remote_file, staged_file)
    yield staged_input_path


def _open_hlo_ops_writer(
    output_path: str,
) -> pywrap_events_db_c_api.HloOpsParquetWriter:
  """Opens a ZSTD-compressed multi-host HLO ops Parquet writer."""
  return pywrap_events_db_c_api.HloOpsParquetWriter(
      output_path=output_path,
      skip_if_empty=True,
      options=_EVENTS_DB_PARQUET_OPTIONS,
  )


def _append_hlo_ops_to_writer(
    input_path: epath.PathLike,
    writer: pywrap_events_db_c_api.HloOpsParquetWriter,
    *,
    staging_dir: str | None = None,
) -> None:
  """Appends deduplicated HLO ops metadata from one XSpace file to `writer`.

  Args:
    input_path: Path to the input `.xplane.pb` file.
    writer: Open multi-host HLO ops Parquet writer to append into.
    staging_dir: Optional local directory for staging non-`gs://` remote files.
      When `None`, uses the system default temp directory.
  """
  with _staged_xplane_path(input_path, staging_dir=staging_dir) as staged_path:
    pywrap_events_db_c_api.xspace_to_parquet_tables(
        input_path=staged_path,
        tables=(),
        hlo_ops_writer=writer,
    )


def _convert_xspace_to_parquet(
    input_path: str,
    events_path: str,
    perf_counters_path: str,
    hlo_ops_writer: pywrap_events_db_c_api.HloOpsParquetWriter | None = None,
) -> int:
  """Converts a single XSpace file to ZSTD-compressed Parquet tables.

  Reads `input_path` once and exports the trace events table, the performance
  counters table (when non-empty), and optionally appends HLO ops metadata into
  `hlo_ops_writer`.

  Args:
    input_path: Path to the input `.xplane.pb` file.
    events_path: Destination path for the trace events Parquet file.
    perf_counters_path: Destination path for the performance counters Parquet
      file (skipped when empty).
    hlo_ops_writer: Optional open multi-host HLO ops writer. When `None`, only
      events and performance counters are exported.

  Returns:
    The number of performance counter records written.
  """
  tables = (
      pywrap_events_db_c_api.TableExport(
          table_name=pywrap_events_db_c_api.EVENTS_TABLE,
          output_path=events_path,
      ),
      pywrap_events_db_c_api.TableExport(
          table_name=pywrap_events_db_c_api.PERF_COUNTERS_TABLE,
          output_path=perf_counters_path,
          skip_if_empty=True,
      ),
  )
  _, perf_counter_count = pywrap_events_db_c_api.xspace_to_parquet_tables(
      input_path=input_path,
      tables=tables,
      options=_EVENTS_DB_PARQUET_OPTIONS,
      hlo_ops_writer=hlo_ops_writer,
  )
  return perf_counter_count


def _write_events_parquet(
    host_name: str,
    xplane_path: epath.Path,
    parquet_path: str,
    perf_counters_parquet_path: str,
    hlo_ops_writer: pywrap_events_db_c_api.HloOpsParquetWriter | None = None,
) -> None:
  """Converts one host's XSpace file to Events DB Parquet files.

  Both tables are written to temporary files from one read of `xplane_path` and
  then renamed, so a failed conversion never leaves partial output. The
  performance counters file is renamed (or any stale copy deleted) before
  `parquet_path` is renamed last, keeping `parquet_path` as the per-host
  completion marker. The converter reads local and `gs://` files directly, so
  only files on other remote file systems are first copied to a local temporary
  file.

  Args:
    host_name: The host name, used in temporary file names and error messages.
    xplane_path: The host's `.xplane.pb` file.
    parquet_path: The local path of the events Parquet file to write.
    perf_counters_parquet_path: The local path of the performance counters
      Parquet file to write when counters are present.
    hlo_ops_writer: Optional open multi-host HLO ops writer to feed during the
      same XSpace read. When `None`, HLO ops metadata is not written.

  Raises:
    OSError: If a file cannot be read or written.
    ValueError: If converting the XSpace to Parquet fails.
  """
  output_dir = os.path.dirname(parquet_path)
  with tempfile.TemporaryDirectory(
      dir=output_dir, prefix=f'.{host_name}.events_db.'
  ) as tmp_dir:
    events_tmp_path = os.path.join(tmp_dir, 'events.parquet')
    perf_counters_tmp_path = os.path.join(tmp_dir, 'perf_counters.parquet')

    with _staged_xplane_path(xplane_path, staging_dir=tmp_dir) as input_path:
      try:
        perf_counter_count = _convert_xspace_to_parquet(
            input_path,
            events_tmp_path,
            perf_counters_tmp_path,
            hlo_ops_writer=hlo_ops_writer,
        )
      except RuntimeError as e:
        raise ValueError(
            f'Failed to convert host {host_name} to Events DB Parquet: {e}'
        ) from e

    if perf_counter_count > 0:
      os.replace(perf_counters_tmp_path, perf_counters_parquet_path)
    else:
      with contextlib.suppress(FileNotFoundError):
        os.unlink(perf_counters_parquet_path)
    os.replace(events_tmp_path, parquet_path)


@dataclasses.dataclass(frozen=True)
class _HostEventsDbPaths:
  """Input XSpace path and per-host Events DB Parquet output paths."""

  host_name: str
  xplane_path: epath.Path
  events_path: str
  perf_counters_path: str


def _build_host_events_db_paths(
    xplane_paths: Mapping[str, epath.Path], output_dir: str
) -> list[_HostEventsDbPaths]:
  """Validates host names and returns sorted per-host Events DB path entries."""
  host_entries: list[_HostEventsDbPaths] = []
  for host_name in sorted(xplane_paths):
    if not _is_safe_filename_component(host_name):
      raise ValueError(f'Invalid host name for Events DB output: {host_name}')
    host_entries.append(
        _HostEventsDbPaths(
            host_name=host_name,
            xplane_path=xplane_paths[host_name],
            events_path=os.path.join(
                output_dir, f'{host_name}{_EVENTS_PARQUET_SUFFIX}'
            ),
            perf_counters_path=os.path.join(
                output_dir, f'{host_name}{_PERF_COUNTERS_PARQUET_SUFFIX}'
            ),
        )
    )
  return host_entries


def _rebuild_hlo_ops_aggregate(
    *,
    output_dir: str,
    sorted_hosts: Sequence[str],
    uncached_hosts: Sequence[_HostEventsDbPaths],
    cached_hosts: Sequence[_HostEventsDbPaths],
    hlo_ops_path: str,
    marker_path: str,
) -> None:
  """Rebuilds the HLO ops Parquet file and converts uncached hosts.

  Unlinks `marker_path` before starting so a mid-run failure cannot leave a
  stale matching marker behind, converts `uncached_hosts` first in a single
  read each, then feeds `cached_hosts` for HLO ops only. Writes `marker_path`
  only after `hlo_ops_path` is atomically replaced or removed.

  Args:
    output_dir: Writable local directory holding the Events DB Parquet files.
    sorted_hosts: Sorted list of all host names in the run.
    uncached_hosts: Hosts whose per-host Parquet files must be written.
    cached_hosts: Hosts whose per-host Parquet files are already cached.
    hlo_ops_path: Destination path for `all-hosts.hlo_ops.parquet`.
    marker_path: Destination path for `all-hosts.hlo_ops.meta.json`.

  Raises:
    OSError: If a file cannot be read, written, replaced, or unlinked.
    ValueError: If opening, appending to, or finalizing conversion fails.
  """
  with contextlib.suppress(FileNotFoundError):
    os.unlink(marker_path)
  with tempfile.TemporaryDirectory(
      dir=output_dir, prefix='.all-hosts.events_db.'
  ) as tmp_dir:
    tmp_hlo_ops_path = os.path.join(tmp_dir, _HLO_OPS_PARQUET_FILE)
    try:
      with _open_hlo_ops_writer(tmp_hlo_ops_path) as writer:
        for entry in uncached_hosts:
          _write_events_parquet(
              entry.host_name,
              entry.xplane_path,
              entry.events_path,
              entry.perf_counters_path,
              hlo_ops_writer=writer,
          )
        for entry in cached_hosts:
          try:
            _append_hlo_ops_to_writer(
                entry.xplane_path, writer, staging_dir=tmp_dir
            )
          except RuntimeError as e:
            raise ValueError(
                f'Failed to extract HLO ops for host {entry.host_name} to'
                f' Events DB Parquet: {e}'
            ) from e
        record_count = writer.finalize()
    except RuntimeError as e:
      raise ValueError(f'Failed to write HLO ops Events DB Parquet: {e}') from e

    if record_count > 0:
      os.replace(tmp_hlo_ops_path, hlo_ops_path)
    else:
      with contextlib.suppress(FileNotFoundError):
        os.unlink(hlo_ops_path)
  _write_hlo_ops_meta(marker_path, sorted_hosts, record_count)


@dataclasses.dataclass(frozen=True)
class _EventsDbSession:
  """Location of the Events DB Parquet files generated for a run.

  The non-None fields are serialized as the JSON response of
  `/data?tag=events_db`.

  Attributes:
    session_path: A glob matching every host's events Parquet file.
    session_root: The directory containing the Parquet files.
    total_hosts: The number of hosts, each with one events Parquet file.
    perf_counter_session_path: A glob matching performance counter Parquet files
      when at least one host has counters, or None otherwise (omitted from the
      JSON response).
    hlo_ops_session_path: Path to the deduplicated all-hosts HLO ops Parquet
      file when at least one host has HLO ops metadata, or None otherwise
      (omitted from the JSON response).
  """

  session_path: str
  session_root: str
  total_hosts: int
  perf_counter_session_path: str | None = None
  hlo_ops_session_path: str | None = None


def _generate_csv_filename(request: wrappers.Request) -> str:
  """Generates a sanitized filename for the CSV export."""
  tool = request.args.get('tag', 'data')
  run = request.args.get('run', '')
  host = request.args.get('host', '')

  safe_tool = re.sub(r'[^a-zA-Z0-9_\-]', '_', tool)
  safe_run = re.sub(r'[^a-zA-Z0-9_\-]', '_', run)

  host_suffix = host.split('-')[-1] if host else ''
  safe_host_suffix = re.sub(r'[^a-zA-Z0-9_\-]', '_', host_suffix)

  filename_parts = (p for p in [safe_tool, safe_run, safe_host_suffix] if p)
  return '_'.join(filename_parts) + '.csv'


def _is_demo_run_dir(run_dir: str) -> bool:
  """Returns whether `run_dir` is one of the demo profiles in the repository.

  Files derived from the demo profiles go to `_user_temp_dir()`, so the
  checked-in demo directories stay unmodified.

  Args:
    run_dir: The profile run directory.

  Returns:
    True if `run_dir` is under `demo/plugins/profile`.
  """
  return re.search(r'(^|/)demo/plugins/profile(/|$)', run_dir) is not None


def _user_temp_dir() -> epath.Path:
  """Returns the private per-user XProf directory in the system temp directory.

  Creates the directory if needed. Where the OS has user IDs, the directory
  must be a real directory owned by the current user that only this user can
  write to, and its permissions are restricted to that user, so other local
  users cannot read or plant files in it.

  Returns:
    The path of the directory.

  Raises:
    OSError: If the directory cannot be created, or the path is a symlink, is
      owned by another user, or is writable by the group or other users.
  """
  user_id = os.getuid() if hasattr(os, 'getuid') else getpass.getuser()
  path = os.path.join(tempfile.gettempdir(), f'xprof_{user_id}')
  os.makedirs(path, mode=0o700, exist_ok=True)
  if hasattr(os, 'getuid'):
    path_stat = os.lstat(path)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or path_stat.st_uid != os.getuid()
        or path_stat.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    ):
      raise OSError(
          f'Unsafe XProf temp directory: {path}. Remove it so that XProf can'
          ' recreate it with owner-only permissions.'
      )
    if stat.S_IMODE(path_stat.st_mode) != 0o700:
      os.chmod(path, 0o700)
  return epath.Path(path)


def _run_dir_cache_key(run_dir: str) -> str:
  """Returns a short, stable key for `run_dir` to use in temp file names."""
  return hashlib.sha256(run_dir.encode()).hexdigest()[:16]


class ToolsCache:
  """A cache for tool lists based on file content hashes or mtimes.

  Attributes:
    CACHE_FILE_NAME: The name of the cache file.
    CACHE_VERSION: The version of the cache. Bump it when the cache format or
      the tool detection logic changes, so lists cached by older versions are
      recomputed.
  """

  CACHE_FILE_NAME = '.cached_tools.json'
  CACHE_VERSION = 2

  def __init__(
      self, profile_run_dir: epath.Path, fs: profile_io.ProfileFileSystem
  ):
    """Initializes the ToolsCache.

    Args:
      profile_run_dir: The directory containing the profile run data.
      fs: The file system object to use for file operations.
    """
    self._profile_run_dir = profile_run_dir
    run_dir_str = str(profile_run_dir)
    if _is_demo_run_dir(run_dir_str):
      cache_key = _run_dir_cache_key(run_dir_str)
      try:
        temp_dir = _user_temp_dir()
      except OSError:
        # The cache only saves time, so list the tools without it.
        logger.warning('ToolsCache disabled for %s', run_dir_str, exc_info=True)
        self._cache_file = None
        self._cache_fs = fs
      else:
        self._cache_file = (
            temp_dir / f'xprof_{cache_key}_{self.CACHE_FILE_NAME}'
        )
        self._cache_fs = profile_io.get_file_system(str(self._cache_file))
    else:
      self._cache_file = self._profile_run_dir / self.CACHE_FILE_NAME
      self._cache_fs = fs
    self._fs = fs
    logger.info('ToolsCache initialized for %s', self._cache_file)

  def load(self) -> list[str] | None:
    """Loads the cached list of tools if the cache is valid.

    The cache is valid if the cache file exists, the version matches, and
    the file states (hashes/mtimes) of the XPlane files have not changed.

    Returns:
      A list of tool names if the cache is valid, otherwise None.
    """
    if self._cache_file is None:
      return None
    cached_data = self._cache_fs.read_json(str(self._cache_file))
    if cached_data is None:
      return None

    if cached_data.get('version') != self.CACHE_VERSION:
      logger.info(
          'ToolsCache invalid: version mismatch, expected %s, got %s.'
          ' Invalidating %s',
          self.CACHE_VERSION,
          cached_data.get('version'),
          self._cache_file,
      )
      self.invalidate()
      return None

    current_files = self._fs.get_xplane_file_states(str(self._profile_run_dir))
    if current_files is None:
      logger.info(
          'ToolsCache invalid: could not determine current file states.'
          ' Invalidating %s',
          self._cache_file,
      )
      self.invalidate()
      return None

    if cached_data.get('files') != current_files:
      logger.info(
          'ToolsCache invalid: file states differ. Invalidating %s',
          self._cache_file,
      )
      self.invalidate()
      return None

    logger.info('ToolsCache hit: %s', self._cache_file)
    return cached_data.get('tools')

  def save(self, tools: Sequence[str]) -> None:
    """Saves the list of tools and the current file states to the cache file.

    Args:
      tools: The list of tool names to cache.
    """
    if self._cache_file is None:
      return
    current_files_for_cache = self._fs.get_xplane_file_states(
        str(self._profile_run_dir)
    )
    if current_files_for_cache is None:
      logger.warning(
          'ToolsCache not saved: could not get file states %s', self._cache_file
      )
      return

    new_cache_data = {
        'version': self.CACHE_VERSION,
        'files': current_files_for_cache,
        'tools': tools,
    }
    self._cache_fs.write_json(str(self._cache_file), new_cache_data)

  def invalidate(self) -> None:
    """Deletes the cache file, forcing regeneration on the next load."""
    if self._cache_file is None:
      return
    self._cache_fs.delete_file(str(self._cache_file))


class _TfProfiler:
  """A helper class to encapsulate all TensorFlow-dependent profiler logic."""

  def __init__(self, tf_module):
    if not tf_module:
      raise ImportError('TensorFlow module is not available.')
    self.tf = tf_module

  def _get_worker_list(self, cluster_resolver) -> str:
    """Parses TPU workers list from the cluster resolver."""
    cluster_spec = cluster_resolver.cluster_spec()
    task_indices = cluster_spec.task_indices('worker')
    worker_list = [
        cluster_spec.task_address('worker', i).replace(':8470', ':8466')
        for i in task_indices
    ]
    return ','.join(worker_list)

  def resolve_tpu_name(
      self, tpu_name: str, worker_list: str
  ) -> tuple[str, str, str]:
    """Resolves a TPU name to its master IP, service address, and worker list.

    Args:
      tpu_name: The name of the TPU to resolve.
      worker_list: A comma-separated list of worker addresses.

    Returns:
      A tuple containing (service_addr, worker_list, master_ip).
    """
    try:
      resolver = self.tf.distribute.cluster_resolver.TPUClusterResolver(
          tpu_name
      )
      master_grpc_addr = resolver.get_master()
    except RuntimeError as err:
      # Propagate error to be handled by the caller.
      raise RuntimeError(
          f'Error initializing TPUClusterResolver: {err}'
      ) from err
    except (ValueError, TypeError) as e:
      # Handle cases where the TPU name is invalid.
      raise ValueError(f'No TPU found with the name: {tpu_name}') from e

    if not worker_list:
      worker_list = self._get_worker_list(resolver)

    # TPU cluster resolver always returns port 8470. Replace it with 8466
    # on which profiler service is running.
    master_ip = master_grpc_addr.replace('grpc://', '').replace(':8470', '')
    service_addr = f'{master_ip}:8466'
    return service_addr, worker_list, master_ip


def _logging_wrapper(
    app: Callable[
        [
            Mapping[str, Any],
            Callable[[str, Sequence[tuple[str, str]], Any | None], Any],
        ],
        Iterable[bytes],
    ],
    clock: Callable[[], float] = time.time,
    writer: TextIO = sys.stderr,
) -> Callable[
    [
        Mapping[str, Any],
        Callable[[str, Sequence[tuple[str, str]], Any | None], Any],
    ],
    Iterable[bytes],
]:
  """Wraps a WSGI application to log request timing in GKE-friendly JSON format.

  Args:
    app: The WSGI application to wrap.
    clock: A function that returns the current time. Defaults to `time.time`.
    writer: A file-like object to write logs to. Defaults to `sys.stderr`.

  Returns:
    A new WSGI application that logs request timing.
  """

  def wrapper(
      environ: Mapping[str, Any],
      start_response: Callable[
          [str, Sequence[tuple[str, str]], Any | None], Any
      ],
  ) -> Iterable[bytes]:
    start_time = clock()
    request_method = environ.get('REQUEST_METHOD', '')
    # Reconstruct the URL as best as possible from WSGI environ.
    url_path = environ.get('SCRIPT_NAME', '') + environ.get('PATH_INFO', '')
    query_string = environ.get('QUERY_STRING')
    request_url = f'{url_path}?{query_string}' if query_string else url_path

    # container for status code captured from start_response
    status_info = {'code': 200}  # Default to 200 if not captured (unlikely)

    def custom_start_response(
        status: str,
        headers: Sequence[tuple[str, str]],
        exc_info: Any | None = None,
    ) -> Any:
      try:
        status_code_str, *_ = status.split(' ', 1)
        status_info['code'] = int(status_code_str)
      except (ValueError, IndexError):
        logger.warning(
            'Failed to parse status code from %r', status, exc_info=True
        )
      return start_response(status, headers, exc_info)

    response = app(environ, custom_start_response)
    try:
      yield from response
    finally:
      duration = clock() - start_time
      log_entry = {
          'httpRequest': {
              'requestMethod': request_method,
              'requestUrl': request_url,
              'status': status_info['code'],
              'latency': f'{duration:.9f}s',
          }
      }
      # Write raw JSON to stderr for GKE/Cloud Logging to pick up as structured
      # payload. We use sys.stderr instead of the logging module because the
      # latter would add text prefixes (timestamp, level, etc.) that break the
      # JSON parsing required for the "httpRequest" field to be recognized by
      # GKE.
      writer.write(json.dumps(log_entry) + '\n')
      writer.flush()
      if hasattr(response, 'close'):
        response.close()

  return wrapper


def is_loopback_host(hostname: str) -> bool:
  """Returns True if hostname is localhost or a loopback IP address."""
  candidate = hostname.strip().rstrip('.').lower()
  if not candidate:
    return False
  if candidate == 'localhost':
    return True
  try:
    ip = ipaddress.ip_address(candidate)
  except ValueError:
    return False
  mapped = getattr(ip, 'ipv4_mapped', None)
  return ip.is_loopback or bool(mapped and mapped.is_loopback)


def _is_unspecified_host(hostname: str) -> bool:
  """Returns True if hostname is a wildcard/unspecified IP address."""
  candidate = hostname.strip()
  if candidate.startswith('[') and candidate.endswith(']'):
    candidate = candidate[1:-1]
  try:
    ip = ipaddress.ip_address(candidate)
  except ValueError:
    return False
  mapped = getattr(ip, 'ipv4_mapped', None)
  return ip.is_unspecified or bool(mapped and mapped.is_unspecified)


def normalize_authority(
    authority: str, scheme: str = 'http'
) -> tuple[str, str] | None:
  """Normalizes a host[:port] authority to (hostname, host[:port]).

  Args:
    authority: Raw host, host[:port], or bare IPv6 literal string.
    scheme: URL scheme ('http' or 'https') used for default-port elision.

  Returns:
    A (canonical_hostname, canonical_authority) tuple, or None if invalid.
  """
  if isinstance(authority, bool) or not isinstance(authority, str):
    return None
  candidate = authority.strip()
  if (
      not candidate
      or any(ch in candidate for ch in '/?#@\\,')
      or any(ch.isspace() for ch in candidate)
  ):
    return None
  if ':' in candidate and not candidate.startswith('['):
    try:
      ipv6 = ipaddress.IPv6Address(candidate)
    except ValueError:
      pass
    else:
      canonical_ipv6 = str(ipv6).lower()
      return canonical_ipv6, f'[{canonical_ipv6}]'
  if candidate.endswith(':'):
    return None
  try:
    parsed = urllib.parse.urlsplit(f'http://{candidate}')
    port = parsed.port
  except ValueError:
    return None
  if (
      parsed.path
      or parsed.query
      or parsed.fragment
      or parsed.username is not None
      or parsed.password is not None
  ):
    return None
  raw_hostname = (parsed.hostname or '').rstrip('.').lower()
  if not raw_hostname:
    return None
  is_bracketed = candidate.startswith('[')
  try:
    ip = ipaddress.ip_address(raw_hostname)
  except ValueError:
    if is_bracketed or ':' in raw_hostname:
      return None
    canonical_hostname = raw_hostname
    formatted_host = canonical_hostname
  else:
    if is_bracketed and ip.version != 6:
      return None
    if not is_bracketed and ip.version == 6:
      return None
    canonical_hostname = str(ip).lower()
    formatted_host = (
        f'[{canonical_hostname}]' if ip.version == 6 else canonical_hostname
    )
  if (scheme == 'http' and port == 80) or (scheme == 'https' and port == 443):
    port = None
  canonical_authority = (
      f'{formatted_host}:{port}' if port is not None else formatted_host
  )
  return canonical_hostname, canonical_authority


def _extract_expected_host(environ: Mapping[str, Any]) -> str:
  """Extracts expected host[:port] from HTTP_HOST or SERVER_NAME."""
  expected_host = (environ.get('HTTP_HOST') or '').strip()
  if expected_host or not environ.get('SERVER_NAME'):
    return expected_host
  server_name = str(environ['SERVER_NAME']).strip().lower()
  if (
      not server_name
      or '/' in server_name
      or any(ch.isspace() for ch in server_name)
      or _is_unspecified_host(server_name)
  ):
    return ''
  if ':' in server_name and not server_name.startswith('['):
    server_name = f'[{server_name}]'
  server_port = str(environ.get('SERVER_PORT') or '').strip()
  return f'{server_name}:{server_port}' if server_port else server_name


def _parse_origin_or_referer(
    header_name: str,
    header_value: str,
    server_is_https: bool,
) -> tuple[str, str, str] | None:
  """Validates and normalizes an HTTP_ORIGIN or HTTP_REFERER header value."""
  if header_value.lower() == 'null' or any(
      ch.isspace() for ch in header_value
  ):
    return None
  try:
    parsed = urllib.parse.urlsplit(header_value)
    _ = parsed.port
  except ValueError:
    return None
  scheme = parsed.scheme.lower()
  if (
      scheme not in ('http', 'https')
      or not parsed.netloc
      or '@' in parsed.netloc
      or '\\' in parsed.netloc
      or ',' in parsed.netloc
  ):
    return None
  if header_name == 'HTTP_ORIGIN' and (
      parsed.path or parsed.query or parsed.fragment
  ):
    return None
  if server_is_https and scheme == 'http':
    return None
  normalized = normalize_authority(parsed.netloc, scheme)
  if normalized is None:
    return None
  return scheme, normalized[0], normalized[1]


def is_cross_origin_request(environ: Mapping[str, Any]) -> bool:
  """Returns True if WSGI environ headers indicate a cross-origin request."""
  sec_fetch_site = (environ.get('HTTP_SEC_FETCH_SITE') or '').strip().lower()
  if sec_fetch_site and sec_fetch_site not in ('same-origin', 'none'):
    return True

  raw_forwarded_proto = environ.get('HTTP_X_FORWARDED_PROTO') or ''
  forwarded_proto = raw_forwarded_proto.split(',')[0].strip().lower()
  server_is_https = (
      environ.get('wsgi.url_scheme') or ''
  ).strip().lower() == 'https' or forwarded_proto == 'https'

  validated_headers: list[tuple[str, str, str]] = []
  for header_name in ('HTTP_ORIGIN', 'HTTP_REFERER'):
    header_value = (environ.get(header_name) or '').strip()
    if not header_value:
      continue
    parsed_header = _parse_origin_or_referer(
        header_name, header_value, server_is_https
    )
    if parsed_header is None:
      return True
    validated_headers.append(parsed_header)

  if sec_fetch_site == 'same-origin':
    return False

  expected_host = _extract_expected_host(environ)
  for scheme, parsed_hostname, request_authority in validated_headers:
    if expected_host:
      expected_norm = normalize_authority(expected_host, scheme)
      if expected_norm is None or request_authority != expected_norm[1]:
        return True
    elif not is_loopback_host(parsed_hostname):
      return True

  return False


def _reject_cross_origin_wrapper(
    app: Callable[..., Iterable[bytes]],
) -> Callable[..., Iterable[bytes]]:
  """Wraps an API WSGI route to reject cross-origin requests with HTTP 403."""

  def wrapper(environ: dict[str, Any], start_response: Any) -> Iterable[bytes]:
    if is_cross_origin_request(environ):
      return respond('Forbidden', 'text/plain', code=403)(
          environ, start_response
      )
    return app(environ, start_response)

  return wrapper


def _validate_same_origin_post(
    request: wrappers.Request,
) -> wrappers.Response | None:
  """Returns a 405 or 403 response if request is not a same-origin POST."""
  if request.method != 'POST':
    return respond(
        'Method Not Allowed',
        'text/plain',
        code=405,
        extra_headers={'Allow': 'POST'},
    )
  if is_cross_origin_request(request.environ):
    return respond('Forbidden', 'text/plain', code=403)
  return None


class ProfilePlugin(base_plugin.TBPlugin):  # pyrefly: ignore[invalid-inheritance]
  """Profile Plugin for TensorBoard."""

  plugin_name = PLUGIN_NAME

  def __init__(
      self,
      context,
      *,
      epath_module: Any = epath,
      xspace_to_tool_data_fn: Callable[
          [Sequence[epath.Path], str, dict[str, Any]],
          tuple[bytes | str | None, str],
      ] = convert.xspace_to_tool_data,
      version_module: Any = version,
      cache_generation_executor: concurrent.futures.Executor | None = None,
  ):
    """Constructs a profiler plugin for TensorBoard.

    This plugin adds handlers for performance-related frontends.
    Args:
      context: A base_plugin.TBContext instance.
      epath_module: The epath module to use, can be injected for testing.
      xspace_to_tool_data_fn: Function to convert xspace to tool data.
      version_module: The version module to use, can be injected for testing.
      cache_generation_executor: A `concurrent.futures.Executor` instance for
        async cache generation. If None, a default executor is created.
    """
    self.logdir = context.logdir
    self.data_provider = context.data_provider
    self.master_tpu_unsecure_channel = context.flags.master_tpu_unsecure_channel
    self.hide_capture_profile_button = getattr(
        context, 'hide_capture_profile_button', False
    )
    self.enable_tab_name_label = getattr(
        context, 'enable_tab_name_label', False
    )
    self.src_prefix = getattr(context, 'src_prefix', '')
    self._epath = epath_module
    self._xspace_to_tool_data = xspace_to_tool_data_fn
    self._version = version_module

    # Whether the plugin is active. This is an expensive computation, so we
    # compute this asynchronously and cache positive results indefinitely.
    self._is_active = False
    # Lock to ensure at most one thread computes _is_active at a time.
    self._is_active_lock = threading.Lock()
    # Lock to protect access to _run_to_profile_run_dir.
    self._run_dir_cache_lock = threading.Lock()
    # Cache to map profile run name to corresponding tensorboard dir name
    self._run_to_profile_run_dir = {}
    # Guards `_events_db_locks`, which maps a canonical local output directory
    # to `(lock, users)`. `users` counts callers holding or waiting for `lock`,
    # so an entry is removed as soon as the last caller leaves.
    self._events_db_locks_guard = threading.Lock()
    self._events_db_locks: dict[str, tuple[threading.Lock, int]] = {}
    self._pending_events_db_sessions: dict[str, int] = {}
    self._tf_profiler = _TfProfiler(tf) if tf else None
    # Limit to 1 worker to prevent potential Out-of-Memory (OOM) errors.
    # Cache generation, especially for tools like trace viewer, can be
    # memory-intensive when processing large XPlane files. Running multiple
    # cache generation tasks in parallel increases the risk of excessive
    # memory consumption.
    self._cache_generation_pool = cache_generation_executor or (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='XprofCacheGen'
        )
    )

  def _get_xplane_basenames(self, path_str: str) -> Sequence[str]:
    """Returns a list of .xplane.pb base filenames in the given path."""
    fs = profile_io.get_file_system(path_str, self._epath)
    return fs.get_xplane_basenames(path_str)

  def _dir_has_xplane_files(self, path_str: str) -> bool:
    """Checks if the directory contains any .xplane.pb files."""
    fs = profile_io.get_file_system(path_str, self._epath)
    return fs.dir_has_xplane_files(path_str)

  def _get_all_basenames(
      self, path_str: str, *, raise_on_error: bool = False
  ) -> Sequence[str]:
    """Returns a list of all base filenames in the given path."""
    fs = profile_io.get_file_system(path_str, self._epath)
    return fs.get_all_basenames(path_str, raise_on_error=raise_on_error)

  def is_active(self) -> bool:
    """Whether this plugin is active and has any profile data to show.

    Returns:
      Whether any run has profile data.
    """
    if not self._is_active:
      self._is_active = any(self.generate_runs())
    return self._is_active

  def _does_tool_support_multi_hosts_processing(self, tool: str) -> bool:
    """Returns true if the tool supports multi-hosts processing."""
    return tool == 'trace_viewer@' or tool == 'trace_viewer'

  def get_plugin_apps(
      self,
  ) -> dict[str, Callable[[wrappers.Request], wrappers.Response]]:
    return {  # pyrefly: ignore[bad-return]
        route: _logging_wrapper(app)  # pyrefly: ignore[bad-argument-type]
        for route, app in {
            BASE_ROUTE: self.default_handler,
            INDEX_JS_ROUTE: self.static_file_route,
            INDEX_HTML_ROUTE: self.static_file_route,
            BUNDLE_JS_ROUTE: self.static_file_route,
            STYLES_CSS_ROUTE: self.static_file_route,
            MATERIALICONS_WOFF2_ROUTE: self.static_file_route,
            MATERIAL_SYMBOLS_WOFF2_ROUTE: self.static_file_route,
            TRACE_VIEWER_INDEX_HTML_ROUTE: self.static_file_route,
            TRACE_VIEWER_INDEX_JS_ROUTE: self.static_file_route,
            TRACE_VIEWER_V2_JS_ROUTE: self.static_file_route,
            TRACE_VIEWER_V2_WASM_ROUTE: self.static_file_route,
            ZONE_JS_ROUTE: self.static_file_route,
            RUNTIME_JS_ROUTE: self.static_file_route,
            RUNS_ROUTE: _reject_cross_origin_wrapper(self.runs_route),  # pyrefly: ignore[bad-argument-type]
            RUN_TOOLS_ROUTE: _reject_cross_origin_wrapper(self.run_tools_route),  # pyrefly: ignore[bad-argument-type]
            HOSTS_ROUTE: _reject_cross_origin_wrapper(self.hosts_route),  # pyrefly: ignore[bad-argument-type]
            DATA_ROUTE: _reject_cross_origin_wrapper(self.data_route),  # pyrefly: ignore[bad-argument-type]
            DATA_CSV_ROUTE: _reject_cross_origin_wrapper(self.data_csv_route),  # pyrefly: ignore[bad-argument-type]
            VERSION_ROUTE: _reject_cross_origin_wrapper(version_route),  # pyrefly: ignore[bad-argument-type]
            HLO_MODULE_LIST_ROUTE: _reject_cross_origin_wrapper(
                self.hlo_module_list_route  # pyrefly: ignore[bad-argument-type]
            ),
            CAPTURE_ROUTE: self.capture_route,
            LOCAL_ROUTE: self.default_handler,
            CONFIG_ROUTE: _reject_cross_origin_wrapper(self.config_route),  # pyrefly: ignore[bad-argument-type]
            GENERATE_CACHE_ROUTE: self.generate_cache_route,
        }.items()
    }

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def default_handler(self, _: wrappers.Request) -> wrappers.Response:
    contents = self._read_static_file_impl('index.html')
    return respond(contents, 'text/html')

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def config_route(self, _: wrappers.Request) -> wrappers.Response:
    """Returns UI configuration details."""
    config_data = {
        'hideCaptureProfileButton': self.hide_capture_profile_button,
        'srcPathPrefix': self.src_prefix,
        'enableTabNameLabel': self.enable_tab_name_label,
    }
    logger.info('config_route: %s', config_data)
    return respond(config_data, 'application/json')

  def frontend_metadata(self):
    return base_plugin.FrontendMetadata(es_module_path='/index.js')

  def _read_static_file_impl(self, filename: str) -> bytes:
    """Reads contents from a filename.

    Args:
      filename: Name of the file.

    Returns:
      Contents of the file.
    Raises:
      IOError: File could not be read or found.
    """
    static_dir = os.environ.get('XPROF_STATIC_DIR')
    if static_dir and os.path.isdir(static_dir):
      base_dir = static_dir
    else:
      base_dir = os.path.join(os.path.dirname(__file__), 'static')

    resolved_base = os.path.abspath(base_dir)
    filepath = os.path.abspath(os.path.join(resolved_base, filename))
    if os.path.commonpath([resolved_base, filepath]) != resolved_base:
      raise IOError('Access denied: path traversal detected.')

    try:
      with open(filepath, 'rb') as infile:
        contents = infile.read()
    except IOError as io_error:
      raise io_error
    return contents

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def static_file_route(self, request: wrappers.Request) -> wrappers.Response:
    """Handles static files."""
    filename = os.path.basename(request.path)
    extension = os.path.splitext(filename)[1]
    if extension == '.html':
      mimetype = 'text/html'
    elif extension == '.css':
      mimetype = 'text/css'
    elif extension == '.js':
      mimetype = 'application/javascript'
    elif extension == '.wasm':
      mimetype = 'application/wasm'
    else:
      mimetype = 'application/octet-stream'
    try:
      contents = self._read_static_file_impl(filename)
    except IOError:
      return respond('Fail to read the files.', 'text/plain', code=404)
    return respond(contents, mimetype)

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def runs_route(self, request: wrappers.Request) -> wrappers.Response:
    runs = self.runs_imp(request)
    return respond(runs, 'application/json')

  def _session_dir_by_run_name_from_request(
      self, request: wrappers.Request | None = None
  ) -> Mapping[str, str] | None:
    """Returns a map of run names to session directories from the request.

    Args:
      request: Optional; werkzeug request used for grabbing session_path and
        run_path arguments.
    """
    session_path_arg = request.args.get('session_path') if request else None
    run_path_arg = (
        request.args.get('run_path')
        if request and not session_path_arg
        else None
    )
    session_dir_by_run_name = None
    if session_path_arg:
      session_dir_by_run_name = {}
      if self._dir_has_xplane_files(session_path_arg):
        run_name = self._epath.Path(session_path_arg).name
        session_dir_by_run_name[run_name] = session_path_arg
    elif run_path_arg:
      fs = profile_io.get_file_system(run_path_arg, self._epath)
      session_dir_by_run_name = fs.get_session_paths(run_path_arg)
    return session_dir_by_run_name

  def _resolve_local_run_dir(
      self,
      local_logdir: str,
      tb_run_segments: tuple[str, ...],
      profile_run_name: str,
  ) -> str:
    """Resolves and validates a run directory under a local logdir root."""
    tb_run_name = '.' if not tb_run_segments else os.path.join(*tb_run_segments)
    tb_run_directory = _tb_run_directory(local_logdir, tb_run_name)
    if not _is_within_local_root(
        tb_run_directory, local_logdir, allow_equal=True
    ):
      raise InvalidParameterError(_INVALID_RUN_ERROR)
    if not self._epath.Path(tb_run_directory).is_dir():
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)
    plugin_directory = plugin_asset_util.PluginDirectory(
        tb_run_directory, PLUGIN_NAME
    )
    if not _is_within_local_root(
        plugin_directory, local_logdir, allow_equal=False
    ):
      raise InvalidParameterError(_INVALID_RUN_ERROR)
    profile_run_dir = os.path.join(plugin_directory, profile_run_name)
    if not _is_within_local_root(
        profile_run_dir, local_logdir, allow_equal=False
    ):
      raise InvalidParameterError(_INVALID_RUN_ERROR)
    if not self._epath.Path(profile_run_dir).is_dir():
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)
    return profile_run_dir

  def _resolve_uri_run_dir(
      self,
      tb_run_segments: tuple[str, ...],
      profile_run_name: str,
  ) -> str:
    """Resolves and validates a run directory under a remote URI logdir root."""
    tb_run_directory = _join_logdir_path(self.logdir, *tb_run_segments)
    if not _is_within_uri_root(tb_run_directory, self.logdir, allow_equal=True):
      raise InvalidParameterError(_INVALID_RUN_ERROR)
    if not self._epath.Path(tb_run_directory).is_dir():
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)
    plugin_directory = _remote_plugin_dir(tb_run_directory)
    profile_run_dir = _join_logdir_path(plugin_directory, profile_run_name)
    if not _is_within_uri_root(profile_run_dir, self.logdir, allow_equal=False):
      raise InvalidParameterError(_INVALID_RUN_ERROR)
    if not self._epath.Path(profile_run_dir).is_dir():
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)
    return profile_run_dir

  def _run_dir(
      self, run: str | None, request: wrappers.Request | None = None
  ) -> str | None:
    """Helper that maps a frontend run name to a profile "run" directory.

    The frontend run name consists of the TensorBoard run name (aka the relative
    path from the logdir root to the directory containing the data) path-joined
    to the Profile plugin's "run" concept (which is a subdirectory of the
    plugins/profile directory representing an individual run of the tool), with
    the special case that TensorBoard run is the logdir root (which is the run
    named '.') then only the Profile plugin "run" name is used, for backwards
    compatibility.

    Args:
      run: The frontend run name, as described above (e.g. train/run1), or None
        if omitted.
      request: Optional; werkzeug request used for grabbing session_path and
        run_path arguments.

    Returns:
      The resolved directory path (e.g. /logdir/train/plugins/profile/run1),
      or None if run is empty or None.

    Raises:
      InvalidParameterError: If the run name is unsafe or resolves outside
        logdir.
      RunNotFoundError: If the run is not found in the run map or logdir.
    """
    if not run:
      return None
    segments = _validate_run_name(run)
    session_dir_by_run_name = self._session_dir_by_run_name_from_request(
        request
    )
    # Dynamic session_path/run_path is not confined to self.logdir by design.
    if session_dir_by_run_name is not None:
      if run in session_dir_by_run_name:
        return session_dir_by_run_name[run]
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)

    with self._run_dir_cache_lock:
      cached_run_dir = self._run_to_profile_run_dir.get(run)
    if cached_run_dir is not None:
      if self.logdir:
        if not _is_within_root(cached_run_dir, self.logdir, allow_equal=False):
          raise InvalidParameterError(_INVALID_RUN_ERROR)
      elif not _is_safe_remote_uri_path(cached_run_dir):
        raise InvalidParameterError(_INVALID_RUN_ERROR)
      local_cached = _to_local_path(cached_run_dir)
      return local_cached if local_cached is not None else cached_run_dir

    if not self.logdir:
      raise RunNotFoundError(_RUN_NOT_FOUND_ERROR)

    tb_run_segments, profile_run_name = segments[:-1], segments[-1]
    local_logdir = _to_local_path(self.logdir)
    if local_logdir is not None:
      return self._resolve_local_run_dir(
          local_logdir, tb_run_segments, profile_run_name
      )
    return self._resolve_uri_run_dir(tb_run_segments, profile_run_name)

  def runs_imp(self, request: wrappers.Request | None = None) -> list[str]:
    """Returns a list all runs for the profile plugin.

    Args:
      request: Optional; werkzeug request used for grabbing ctx and experiment
        id for other host implementations
    """
    session_dir_by_run_name = self._session_dir_by_run_name_from_request(
        request
    )
    if session_dir_by_run_name is not None:
      runs = session_dir_by_run_name.keys()
    else:
      runs = self.generate_runs()
    return sorted(runs, reverse=True)

  def _respond_for_run_route(
      self, fn: Callable[[], Any], content_type: str
  ) -> wrappers.Response:
    """Invokes a run-scoped route handler and maps validation/lookup errors."""
    try:
      result = fn()
    except _RequestError as e:
      return _respond_for_request_error(e)
    return respond(result, content_type)

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def run_tools_route(self, request: wrappers.Request) -> wrappers.Response:
    run = request.args.get('run')
    if not run:
      return respond('Missing "run" parameter', 'text/plain', code=400)
    return self._respond_for_run_route(
        lambda: self.run_tools_imp(run, request), 'application/json'
    )

  def run_tools_imp(
      self, run, request: wrappers.Request | None = None
  ) -> list[str]:
    """Returns a list of tools given a single run.

    Args:
      run: the frontend run name, item is list returned by runs_imp
      request: Optional; werkzeug request used for grabbing ctx and experiment
        id for other host implementations
    """
    run_dir = self._run_dir(run, request)
    return list(self.generate_tools_of_run(run, run_dir))  # pyrefly: ignore[bad-argument-type]

  def _run_host_impl(
      self, run: str, run_dir: str, tool: str
  ) -> list[HostMetadata]:
    if not run_dir:
      logger.warning('Cannot find asset directory for: %s', run)
      return []
    return [
        {'hostname': host}
        for host in hosts_from_xplane_filenames(
            self._get_xplane_basenames(run_dir), tool
        )
    ]

  def host_impl(
      self, run: str, tool: str, request: wrappers.Request | None = None
  ) -> list[HostMetadata]:
    """Returns hosts metadata for the run and tool in log directory.

    In the plugin log directory, each directory contains profile data for a
    single run (identified by the directory name), and files in the run
    directory contains data for different tools and hosts. The file that
    contains profile for a specific tool "x" will have extension TOOLS["x"].

    Example:
      log/
        run1/
          plugins/
            profile/
              host1.trace
              host2.trace
              module1.hlo_proto.pb
              module2.hlo_proto.pb
        run2/
          plugins/
            profile/
              host1.trace
              host2.trace

    Args:
      run: the frontend run name, e.g., 'run1' or 'run2' for the example above.
      tool: the requested tool, e.g., 'trace_viewer' for the example above.
      request: Optional; werkzeug request used for grabbing ctx and experiment
        id for other host implementations

    Returns:
      A list of host names, e.g.:
        host_impl(run1, trace_viewer) --> [{"hostname": "host1"}, {"hostname":
        "host2"}]
        host_impl(run1, memory_viewer) --> [{"hostname": "module1"},
        {"hostname":
        "module2"}]
    """
    run_dir = self._run_dir(run, request)
    return self._run_host_impl(run, run_dir, tool)  # pyrefly: ignore[bad-argument-type]

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def hosts_route(self, request: wrappers.Request) -> wrappers.Response:
    run = request.args.get('run')
    if not run:
      return respond('Missing "run" parameter', 'text/plain', code=400)
    tool = request.args.get('tag')
    return self._respond_for_run_route(
        lambda: self.host_impl(run, tool, request), 'application/json'
    )

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def hlo_module_list_route(
      self, request: wrappers.Request
  ) -> wrappers.Response:
    if not request.args.get('run'):
      return respond('Missing "run" parameter', 'text/plain', code=400)
    return self._respond_for_run_route(
        lambda: self.hlo_module_list_impl(request), 'text/plain'
    )

  def _get_valid_hosts(
      self,
      run_dir: str,
      run: str,
      tool: str,
      hosts_param: str | None,
      host: str | None,
      perfetto: bool = False,
  ) -> tuple[Sequence[str], Sequence[epath.Path]]:
    """Retrieves and validates the hosts and asset paths for a run and tool.

    Args:
      run_dir: The run directory.
      run: The frontend run name.
      tool: The requested tool.
      hosts_param: Comma-separated list of selected hosts, or None if
        unspecified.
      host: The single host parameter, or None if unspecified.
      perfetto: Whether the request is for a Perfetto trace.

    Returns:
      A tuple containing (selected_hosts, asset_paths).

    Raises:
      FileNotFoundError: If a required xplane file for the specified host(s)
        is not found.
      IOError: If there is an error reading asset directories.
    """
    asset_paths = []
    selected_hosts = []
    all_xplane_files = {}  # Map host to path

    # Find all available xplane files for the run and map them by host.
    try:
      xplane_basenames = self._get_xplane_basenames(run_dir)
      for basename in xplane_basenames:
        host_name, _ = _parse_filename(basename)
        if host_name:
          all_xplane_files[host_name] = self._epath.Path(
              os.path.join(run_dir, basename)
          )
    except OSError as e:
      logger.warning('Cannot read asset directory: %s, OpError %r', run_dir, e)
      raise IOError(
          'Cannot read asset directory: %s, OpError %r' % (run_dir, e)
      ) from e
    if not all_xplane_files:
      logger.warning('no xplane files found for run: %s, tool: %s', run, tool)
      raise FileNotFoundError(
          'No xplane file found for run: %s, tool: %s' % (run, tool)
      )

    if (
        tool == 'kernel_viewer'
        and host == 'default'
        and host not in all_xplane_files
    ):
      host = ''

    if tool in XPLANE_TOOLS_ALL_HOSTS_ONLY:
      selected_hosts = list(all_xplane_files.keys())
      asset_paths = list(all_xplane_files.values())
    elif hosts_param and self._does_tool_support_multi_hosts_processing(tool):
      selected_hosts = hosts_param.split(',')
      for selected_host in selected_hosts:
        if selected_host in all_xplane_files:
          asset_paths.append(all_xplane_files[selected_host])
        else:
          raise FileNotFoundError(
              'No xplane file found for host: %s in run: %s'
              % (selected_host, run)
          )
    elif host == ALL_HOSTS or not host:
      # Only single-host XPlane converters and Megascale Perfetto trace
      # generation require a concrete default host; all other XPlane tools
      # aggregate across all hosts and must not write single-host OpStats to
      # ALL_HOSTS.op_stats_v2.pb.
      if tool in XPLANE_TOOLS_SINGLE_HOST_ONLY or (
          tool == 'megascale_stats' and perfetto
      ):
        default_host = min(all_xplane_files.keys())
        selected_hosts = [default_host]
        asset_paths = [all_xplane_files[default_host]]
      else:
        selected_hosts = list(all_xplane_files.keys())
        asset_paths = list(all_xplane_files.values())
    elif host in all_xplane_files:
      selected_hosts = [host]
      asset_paths = [all_xplane_files[host]]
    else:
      logger.warning('No xplane file found for host: %s in run: %s', host, run)
      raise FileNotFoundError(
          'No xplane file found for host: %s in run: %s' % (host, run)
      )

    return selected_hosts, asset_paths

  def _write_cache_version_file(self, run_dir: str) -> None:
    """Writes the current version to the cache version file."""
    try:
      local_dir = _to_local_path(run_dir)
      if local_dir is not None and self._epath is epath:
        _atomic_write_text(
            os.path.join(local_dir, CACHE_VERSION_FILE),
            self._version.__version__,
        )
      else:
        with self._epath.Path(
            _join_logdir_path(run_dir, CACHE_VERSION_FILE)
        ).open('w') as f:
          f.write(self._version.__version__)
    # Remote epath backends (e.g. GCS/fsspec) can raise non-OSError exceptions,
    # and best-effort version stamping after `submit()` must not fail an
    # already-queued `/generate_cache` request.
    except Exception:  # pylint: disable=broad-except
      logger.warning(
          'Cannot write cache version file to %r', run_dir, exc_info=True
      )

  def _resolve_events_db_output_dir(self, run_dir: str) -> str:
    """Returns a writable local directory for Events DB Parquet files."""
    # Write next to the XPlane files only in a local, writable, non-demo run
    # directory: the converter writes local files, and the checked-in demo
    # profiles must stay unmodified.
    if (
        '://' not in run_dir
        and not _is_demo_run_dir(run_dir)
        and os.path.isdir(run_dir)
        and os.access(run_dir, os.W_OK)
    ):
      return os.path.abspath(run_dir)

    # Normalize the run directory so that equivalent paths, such as a GCS
    # session with and without a trailing slash, share one cache directory.
    if '://' in run_dir:
      normalized_run_dir = run_dir.rstrip('/')
    else:
      normalized_run_dir = os.path.abspath(run_dir)
    fallback_dir = (
        _user_temp_dir() / 'events_db' / _run_dir_cache_key(normalized_run_dir)
    )
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return os.path.abspath(fallback_dir)

  def _has_valid_cache_version(self, directory: str) -> bool:
    """Returns True if `directory` contains an up-to-date cache version file."""
    try:
      local_dir = _to_local_path(directory)
      if local_dir is not None and self._epath is epath:
        version_path = os.path.join(local_dir, CACHE_VERSION_FILE)
        content = _read_text_nofollow(version_path)
        if content is None:
          logger.warning(
              'Refusing to read symlink cache version file: %r', version_path
          )
          return False
      else:
        with self._epath.Path(
            _join_logdir_path(directory, CACHE_VERSION_FILE)
        ).open('r') as f:
          content = f.read()
      return content.strip() >= self._version.__version__
    except FileNotFoundError:
      logger.info('Cache version file not found, invalidating cache.')
      return False
    # Remote epath backends (e.g. GCS/fsspec) can raise non-OSError exceptions;
    # treat unreadable remote version files as invalid rather than failing the
    # caller.
    except Exception:  # pylint: disable=broad-except
      logger.warning(
          'Cannot read cache version file from %r', directory, exc_info=True
      )
      return False

  def _needs_cache_invalidation(self, session_path: str) -> bool:
    """Returns True if `session_path` may contain stale cache artifacts."""
    if self._has_valid_cache_version(session_path):
      return False
    try:
      all_basenames = self._get_all_basenames(
          session_path, raise_on_error=True
      )
    # Remote filesystem clients (e.g. GCS listing or client initialization) can
    # raise non-OSError exceptions; fail closed so stale artifacts are cleared.
    except Exception:  # pylint: disable=broad-except
      logger.warning(
          'Cannot list %r to check cache state; assuming invalidation needed.',
          session_path,
          exc_info=True,
      )
      return True
    return any(_is_cache_artifact(name) for name in all_basenames)

  def _invalidate_events_db_cache_version(self, run_dir: str) -> None:
    """Removes the Events DB cache version stamp so the next call rebuilds."""
    try:
      output_dir = self._resolve_events_db_output_dir(run_dir)
    except OSError:
      logger.warning(
          'Cannot resolve Events DB output dir to invalidate stamp for %r',
          run_dir,
          exc_info=True,
      )
      return
    version_path = os.path.join(output_dir, EVENTS_DB_CACHE_VERSION_FILE)
    with self._events_db_dir_lock(output_dir):
      try:
        os.unlink(version_path)
      except FileNotFoundError:
        pass
      except OSError:
        logger.warning(
            'Cannot remove Events DB cache version file %r',
            version_path,
            exc_info=True,
        )

  def _has_active_or_pending_events_db(self, session_path: str) -> bool:
    """Returns True if Events DB work is active or queued for `session_path`."""
    key = _events_db_session_key(session_path)
    with self._events_db_locks_guard:
      return (
          key in self._events_db_locks
          or self._pending_events_db_sessions.get(key, 0) > 0
      )

  def _release_pending_events_db(self, key: str) -> None:
    """Decrements the queued Events DB counter for `key`."""
    with self._events_db_locks_guard:
      remaining = self._pending_events_db_sessions.get(key, 0)
      if remaining <= 1:
        self._pending_events_db_sessions.pop(key, None)
      else:
        self._pending_events_db_sessions[key] = remaining - 1

  def _has_valid_events_db_cache_version(self, directory: str) -> bool:
    """Returns True if `directory` has an up-to-date Events DB cache stamp."""
    version_path = os.path.join(directory, EVENTS_DB_CACHE_VERSION_FILE)
    try:
      content = _read_text_nofollow(version_path)
      if content is None:
        logger.warning(
            'Refusing to read symlink Events DB cache version file: %s',
            version_path,
        )
        return False
      return int(content.strip()) >= _EVENTS_DB_CACHE_VERSION
    except (FileNotFoundError, ValueError):
      logger.info(
          'Events DB cache version file missing or invalid, invalidating'
          ' Events DB cache.'
      )
      return False
    except OSError:
      logger.warning(
          'Cannot read Events DB cache version file', exc_info=True
      )
      return False

  def _write_events_db_cache_version_file(self, directory: str) -> None:
    """Writes the current Events DB cache version stamp to `directory`."""
    version_path = os.path.join(directory, EVENTS_DB_CACHE_VERSION_FILE)
    try:
      _atomic_write_text(version_path, str(_EVENTS_DB_CACHE_VERSION))
    except OSError:
      logger.warning(
          'Cannot write Events DB cache version file to %s',
          directory,
          exc_info=True,
      )

  @contextlib.contextmanager
  def _events_db_dir_lock(self, output_dir: str) -> Iterator[None]:
    """Serializes in-process Events DB cache work for `output_dir`."""
    # Resolve symlinks so aliases of the same local directory share one lock.
    key = os.path.normcase(os.path.realpath(output_dir))
    with self._events_db_locks_guard:
      entry = self._events_db_locks.get(key)
      lock, users = entry if entry is not None else (threading.Lock(), 0)
      self._events_db_locks[key] = (lock, users + 1)
    try:
      with lock:
        yield
    finally:
      with self._events_db_locks_guard:
        _, remaining = self._events_db_locks[key]
        if remaining == 1:
          del self._events_db_locks[key]
        else:
          self._events_db_locks[key] = (lock, remaining - 1)

  def _events_db_data_impl(
      self,
      *,
      run_dir: str,
      run: str,
      use_saved_result: bool,
      defer_session_cache_version: bool = False,
  ) -> _EventsDbSession:
    """Generates or reuses Events DB Parquet files for a run.

    Converts every host's `.xplane.pb` file in `run_dir` to
    `<host>.events.parquet` and (when counters are present)
    `<host>.perf_counters.parquet`, plus a single deduplicated
    `all-hosts.hlo_ops.parquet` (tracked by `all-hosts.hlo_ops.meta.json`) when
    HLO ops metadata is present. Skips `.xplane.riegeli` files because the
    converter reads binary protos only. The files go to `run_dir` when it is a
    local, writable, non-demo directory, and to a per-user temporary directory
    otherwise. Calls for the same output directory are serialized within this
    process.

    Args:
      run_dir: The profile run directory containing the `.xplane.pb` files.
      run: The frontend run name, used in error messages.
      use_saved_result: Whether existing Parquet files may be reused. They are
        reused only if both the plugin and Events DB cache versions in the
        output directory are current.
      defer_session_cache_version: When True and `output_dir` is `run_dir`,
        skips writing `CACHE_VERSION_FILE` so the caller can clear stale
        non-Events-DB cache files before stamping the session directory.

    Returns:
      The location of the Parquet files.

    Raises:
      FileNotFoundError: If `run_dir` has no `.xplane.pb` files.
      OSError: If `run_dir` cannot be read or a Parquet file cannot be written.
      ValueError: If converting a host's XSpace to Parquet fails, or a host
        name is not a single safe filename component.
    """
    # The host list is read before waiting for the lock: listing can be a slow
    # remote call, and an empty run must fail before the output directory is
    # created. A caller that waited may rebuild from an older list; the marker's
    # `hosts` let the next request detect and repair that.
    xplane_paths = {}
    for basename in self._get_xplane_basenames(run_dir):
      host_name, _ = _parse_filename(basename)
      if host_name and basename.endswith('.xplane.pb'):
        xplane_paths[host_name] = self._epath.Path(
            _join_logdir_path(run_dir, basename)
        )
    if not xplane_paths:
      raise FileNotFoundError(f'No .xplane.pb file found for run: {run}')

    output_dir = self._resolve_events_db_output_dir(run_dir)
    with self._events_db_dir_lock(output_dir):
      plugin_cache_valid = self._has_valid_cache_version(output_dir)
      events_db_cache_valid = self._has_valid_events_db_cache_version(
          output_dir
      )
      use_saved_result = (
          use_saved_result and plugin_cache_valid and events_db_cache_valid
      )

      host_entries = _build_host_events_db_paths(xplane_paths, output_dir)
      sorted_hosts = [entry.host_name for entry in host_entries]

      hlo_ops_path = os.path.join(output_dir, _HLO_OPS_PARQUET_FILE)
      marker_path = os.path.join(output_dir, _HLO_OPS_META_FILE)
      aggregate_ok = use_saved_result and _is_hlo_ops_aggregate_valid(
          marker_path, hlo_ops_path, sorted_hosts
      )

      uncached_hosts: list[_HostEventsDbPaths] = []
      cached_hosts: list[_HostEventsDbPaths] = []
      for entry in host_entries:
        if use_saved_result and os.path.exists(entry.events_path):
          cached_hosts.append(entry)
        else:
          uncached_hosts.append(entry)

      wrote_any = False
      if aggregate_ok:
        for entry in uncached_hosts:
          _write_events_parquet(
              entry.host_name,
              entry.xplane_path,
              entry.events_path,
              entry.perf_counters_path,
          )
          wrote_any = True
      else:
        _rebuild_hlo_ops_aggregate(
            output_dir=output_dir,
            sorted_hosts=sorted_hosts,
            uncached_hosts=uncached_hosts,
            cached_hosts=cached_hosts,
            hlo_ops_path=hlo_ops_path,
            marker_path=marker_path,
        )
        wrote_any = True

      skip_plugin_version_write = (
          defer_session_cache_version
          and os.path.normcase(os.path.realpath(output_dir))
          == _events_db_session_key(run_dir)
      )
      if not skip_plugin_version_write and (
          wrote_any or not plugin_cache_valid
      ):
        self._write_cache_version_file(output_dir)
      if wrote_any or not events_db_cache_valid:
        self._write_events_db_cache_version_file(output_dir)

      has_perf_counters = any(
          os.path.exists(entry.perf_counters_path) for entry in host_entries
      )
      perf_counter_session_path = (
          os.path.join(output_dir, f'*{_PERF_COUNTERS_PARQUET_SUFFIX}')
          if has_perf_counters
          else None
      )
      hlo_ops_session_path = (
          hlo_ops_path if os.path.exists(hlo_ops_path) else None
      )
      return _EventsDbSession(
          session_path=os.path.join(output_dir, f'*{_EVENTS_PARQUET_SUFFIX}'),
          session_root=output_dir,
          total_hosts=len(xplane_paths),
          perf_counter_session_path=perf_counter_session_path,
          hlo_ops_session_path=hlo_ops_session_path,
      )

  def data_impl(
      self, request: wrappers.Request
  ) -> tuple[bytes | str | None, str, str | None]:
    """Retrieves and processes the tool data for a run and a host.

    Args:
      request: XMLHttpRequest

    Returns:
      A string that can be served to the frontend tool or None if tool,
        run or host is invalid.

    Raises:
      InvalidParameterError: If a request parameter such as run or module_name
        is unsafe or resolves outside logdir.
      RunNotFoundError: If the requested run directory does not exist.
      FileNotFoundError: If a required xplane file for the specified host(s)
        is not found.
      IOError: If there is an error reading asset directories.
      AttributeError: If there is an error during xplane to tool data conversion
      ValueError: If xplane conversion fails due to invalid data.
    """
    run = request.args.get('run')
    tool = request.args.get('tag')

    if tool == 'perf_counters' and request.args.get('names_only') == '1':
      device_type = request.args.get('device_type')
      if not device_type:
        raise ValueError(
            'device_type is required for perf_counters with names_only'
        )
      try:
        names = counter_extractor.get_all_counters(device_type)
      except FileNotFoundError:
        logger.warning(
            'Failed to get counter names for device type: %s', device_type
        )
        names = []
      return json.dumps(names), 'application/json', None

    hosts_param = request.args.get('hosts')
    host = request.args.get('host')
    module_name = _get_validated_module_name(request)
    program_id = request.args.get('program_id')
    tqx = request.args.get('tqx')
    perfetto = _get_bool_arg(request.args, 'perfetto', False)
    use_saved_result = _get_bool_arg(request.args, 'use_saved_result', True)
    full_dma = _get_bool_arg(request.args, 'full_dma', False)
    run_dir = self._run_dir(run, request)
    if not run_dir:
      logger.warning('Cannot find asset directory for: %s', run)
      return None, 'application/json', None

    if tool == 'events_db':
      session = self._events_db_data_impl(
          run_dir=run_dir, run=run or '', use_saved_result=use_saved_result
      )
      payload = {
          key: value
          for key, value in dataclasses.asdict(session).items()
          if value is not None
      }
      return json.dumps(payload), 'application/json', None

    # Check if the cache file exists and if the cache file version is less
    # than the current plugin version, clear the cache.
    if not self._has_valid_cache_version(run_dir):
      use_saved_result = False

    graph_viewer_options = self._get_graph_viewer_options(request)
    # Host param is used by HLO tools to identify the module.
    params = {
        'graph_viewer_options': graph_viewer_options,
        'tqx': tqx,
        'perfetto': perfetto,
        'host': host,
        'module_name': module_name,
        'program_id': program_id,
        'use_saved_result': use_saved_result,
    }
    if request.args.get('group_by'):
      params['group_by'] = request.args.get('group_by')
    if request.args.get('program_serving_metadata') is not None:
      params['program_serving_metadata'] = _get_bool_arg(
          request.args, 'program_serving_metadata', False
      )
    if request.args.get('group_tiny_events') is not None:
      params['group_tiny_events'] = _get_bool_arg(
          request.args, 'group_tiny_events', True
      )
    if request.args.get('refresh_suggestion'):
      params['refresh_suggestion'] = request.args.get('refresh_suggestion')
    show_zeros = request.args.get('show_zeros')
    if show_zeros is not None:
      params['show_zeros'] = show_zeros.lower() in ('true', '1')
    if tool == 'hlo_op_stats':
      tool = 'hlo_stats'
    if tool == 'kernel_viewer':
      for arg in ('request_type', 'kernel_name', 'hlo_module'):
        params[arg] = request.args.get(arg, '')
    content_type = 'application/json'

    if tool not in TOOLS and not use_xplane(tool):
      return None, content_type, None
    if tool == 'memory_viewer' and request.args.get(
        'view_memory_allocation_timeline'
    ):
      params['view_memory_allocation_timeline'] = True

    params['memory_space'] = request.args.get('memory_space', '0')

    if tool in ('trace_viewer', 'trace_viewer@'):
      options = {}
      options['resolution'] = request.args.get('resolution', 8000)
      options['full_dma'] = full_dma
      if request.args.get('start_time_ms') is not None:
        options['start_time_ms'] = request.args.get('start_time_ms')
      if request.args.get('end_time_ms') is not None:
        options['end_time_ms'] = request.args.get('end_time_ms')
      event_name = request.args.get('event_name')
      format_arg = request.args.get('format')
      if event_name is not None:
        options['event_name'] = event_name
        # For event selection (fetching event details), do not use the
        # compressed protobuf path; use the regular JSON path instead.
        options['format'] = 'json'
      elif format_arg is not None:
        options['format'] = format_arg
      if request.args.get('duration_ms') is not None:
        options['duration_ms'] = request.args.get('duration_ms')
      if request.args.get('unique_id') is not None:
        options['unique_id'] = request.args.get('unique_id')
      if request.args.get('search_prefix') is not None:
        options['search_prefix'] = request.args.get('search_prefix')
      if request.args.get('search_metadata') is not None:
        # Retrigger presubmits (second attempt).
        options['search_metadata'] = _get_bool_arg(
            request.args, 'search_metadata', False
        )
      params['trace_viewer_options'] = options

    _, content_encoding = None, None
    if use_xplane(tool):
      selected_hosts, asset_paths = self._get_valid_hosts(
          run_dir, run, tool, hosts_param, host, perfetto=perfetto
      )
      if tool == 'kernel_viewer' and selected_hosts:
        params['host'] = selected_hosts[0]
      params['hosts'] = selected_hosts
      if tool == 'megascale_stats':
        # MegascaleStatsProcessor requires a non-empty host_name option: a
        # concrete host name for Perfetto trace generation, or ALL_HOSTS when
        # aggregating DCN slack analysis across all hosts.
        if perfetto and (host == ALL_HOSTS or not host):
          params['host'] = selected_hosts[0]
        elif not perfetto and not host:
          params['host'] = ALL_HOSTS
      try:
        data, content_type = self._xspace_to_tool_data(
            asset_paths,
            tool,
            params,
        )
      except AttributeError as e:
        logger.warning('Error generating analysis results due to %r', e)
        raise AttributeError(
            'Error generating analysis results due to %r' % e
        ) from e
      except ValueError as e:
        logger.warning('XPlane convert to tool data failed as %r', e)
        raise
      except FileNotFoundError as e:
        logger.warning('XPlane convert to tool data failed as %r', e)
        raise

      # Write cache version file if use_saved_result is False.
      if not use_saved_result:
        self._write_cache_version_file(run_dir)

      return data, content_type, content_encoding

    logger.info('%s does not use xplane', tool)
    return None, content_type, None

  def hlo_module_list_impl(self, request: wrappers.Request) -> str:
    """Returns a string of HLO module names concatenated by comma for the given run."""
    run = request.args.get('run')
    run_dir = self._run_dir(run, request)
    if not run_dir:
      logger.warning('Cannot find asset directory for: %s', run)
      return ''
    try:
      all_basenames = self._get_all_basenames(run_dir)
      module_list = [
          name
          for f in all_basenames
          if f.endswith('.hlo_proto.pb') and (name := _parse_filename(f)[0])
      ]

      if not module_list:
        xplane_basenames = self._get_xplane_basenames(run_dir)
        xplane_filenames = [os.path.join(run_dir, f) for f in xplane_basenames]
        if xplane_filenames:
          try:
            # This triggers ConvertMultiXSpaceToHloProto in the C++ backend.
            convert.xspace_to_tool_names(xplane_filenames)
          except AttributeError:
            logger.warning(
                'XPlane converters are available after Tensorflow 2.4'
            )

          all_basenames = self._get_all_basenames(run_dir)
          module_list = [
              name
              for f in all_basenames
              if f.endswith('.hlo_proto.pb') and (name := _parse_filename(f)[0])
          ]

      # `_get_all_basenames` returns filesystem order, which varies between
      # hosts and runs; clients default to the first entry, so sort here.
      return ','.join(sorted(module_list))
    except OSError as e:
      logger.warning('Cannot read asset directory: %s, OpError %r', run_dir, e)
      return ''

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def data_route(self, request: wrappers.Request) -> wrappers.Response:
    """Handlers for data."""
    # params
    #   request: XMLHTTPRequest.
    if not request.args.get('run') and not (
        request.args.get('tag') == 'perf_counters'
        and request.args.get('names_only') == '1'
    ):
      return respond('Missing "run" parameter', 'text/plain', code=400)
    try:
      data, content_type, content_encoding = self.data_impl(request)
      if data is None:
        return respond('No Data', 'text/plain', code=404)
      return respond(data, content_type, content_encoding=content_encoding)  # pyrefly: ignore[bad-argument-type]
    # Data fetch error handler.
    # Catch 4xx exceptions before 500 handlers because InvalidParameterError
    # inherits from ValueError.
    except _RequestError as e:
      return _respond_for_request_error(e)
    except (KeyError, FileNotFoundError) as e:
      return respond(str(e), 'text/plain', code=404)
    except TimeoutError as e:
      return respond(str(e), 'text/plain', code=500)
    except AttributeError as e:
      return respond(str(e), 'text/plain', code=500)
    except ValueError as e:
      return respond(str(e), 'text/plain', code=500)
    # Catch IOError after FileNotFoundError and TimeoutError (both are OSError
    # subclasses) so server filesystem paths are not disclosed in 500 responses.
    except IOError:
      logger.exception('Failed to read profile data')
      return respond(_PROFILE_DATA_READ_ERROR, 'text/plain', code=500)

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def data_csv_route(self, request: wrappers.Request) -> wrappers.Response:
    """Retrieves tool data and converts it to CSV before responding."""
    if not request.args.get('run'):
      return respond('Missing "run" parameter', 'text/plain', code=400)
    try:
      data, content_type, _ = self.data_impl(request)

      if data is None:
        return respond('No Data Found', 'text/plain', code=404)

      if content_type != 'application/json':
        return respond(
            'CSV format not supported for this tool type',
            'text/plain',
            code=400,
        )

      csv_data = convert.json_to_csv_string(data)
      filename = _generate_csv_filename(request)

      return respond(
          csv_data,
          'text/csv',
          content_encoding=None,
          extra_headers={
              'Content-Disposition': f'attachment; filename="{filename}"'
          },
      )

    # Catch 4xx exceptions before 500 handlers because InvalidParameterError
    # inherits from ValueError.
    except _RequestError as e:
      return _respond_for_request_error(e)
    except (KeyError, FileNotFoundError) as e:
      return respond(str(e), 'text/plain', code=404)
    except (
        TimeoutError,
        AttributeError,
        ValueError,
        TypeError,
    ) as e:
      logger.exception('CSV conversion error')
      return respond(str(e), 'text/plain', code=500)
    # Catch IOError after FileNotFoundError and TimeoutError (both are OSError
    # subclasses) so server filesystem paths are not disclosed in 500 responses.
    except IOError:
      logger.exception('CSV conversion error')
      return respond(_PROFILE_DATA_READ_ERROR, 'text/plain', code=500)

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def capture_route(self, request: wrappers.Request) -> wrappers.Response:
    error_response = _validate_same_origin_post(request)
    if error_response is not None:
      return error_response
    return self.capture_route_impl(request)

  def capture_route_impl(self, request: wrappers.Request) -> wrappers.Response:
    """Runs the client trace for capturing profiling information."""
    error_response = _validate_same_origin_post(request)
    if error_response is not None:
      return error_response
    service_addr = (request.args.get('service_addr') or '').strip()
    if not service_addr:
      return respond(
          {'error': 'service_addr is required.'},
          'application/json',
          code=400,
      )

    def _parse_int_arg(name: str, default: int) -> int:
      raw = request.args.get(name)
      if not raw:
        return default
      val = int(raw)
      if not _INT32_MIN <= val <= _INT32_MAX:
        raise ValueError(f'{name} out of 32-bit range')
      return val

    try:
      duration = _parse_int_arg('duration', 1000)
      num_retry = _parse_int_arg('num_retry', 0)
      host_tracer_level = _parse_int_arg('host_tracer_level', 2)
      device_tracer_level = _parse_int_arg('device_tracer_level', 1)
      python_tracer_level = _parse_int_arg('python_tracer_level', 0)
      delay = _parse_int_arg('delay', 0)
    except (TypeError, ValueError) as err:
      return respond(
          {'error': f'Invalid numeric capture parameter: {err}'},
          'application/json',
          code=400,
      )

    if (
        duration <= 0
        or num_retry < 0
        or num_retry >= _INT32_MAX
        or host_tracer_level < 0
        or device_tracer_level < 0
        or python_tracer_level < 0
        or delay < 0
    ):
      return respond(
          {
              'error': (
                  'duration must be positive, tracer levels and delay must be'
                  ' non-negative, and num_retry must be in [0, 2147483646].'
              )
          },
          'application/json',
          code=400,
      )

    is_tpu_name = request.args.get('is_tpu_name') == 'true'
    worker_list = request.args.get('worker_list')
    num_tracing_attempts = num_retry + 1
    options: dict[str, str | int | bool] = {
        'host_tracer_level': host_tracer_level,
        'device_tracer_level': device_tracer_level,
        'python_tracer_level': python_tracer_level,
        'delay_ms': delay,
    }
    for raw_key, raw_val in request.args.items():
      key = raw_key.strip()
      if not key or key in _STANDARD_CAPTURE_ARGS:
        continue
      if key in ('session_id', 'override_hostname'):
        if not _is_safe_path_segment(raw_val):
          return respond(
              {'error': f'Invalid {key}: must be a single safe path segment.'},
              'application/json',
              code=400,
          )
        options[key] = raw_val
        continue
      if key == 'override_hostnames':
        hostnames = raw_val.split(',')
        if not hostnames or not all(
            _is_safe_path_segment(h) for h in hostnames
        ):
          return respond(
              {
                  'error': (
                      'Invalid override_hostnames: each entry must be a single'
                      ' safe path segment.'
                  )
              },
              'application/json',
              code=400,
          )
        options[key] = raw_val
        continue
      if key in _STRING_CAPTURE_OPTIONS or key.endswith('_sampling_options'):
        options[key] = raw_val
        continue
      lower_val = raw_val.lower()
      if lower_val == 'true':
        options[key] = True
      elif lower_val == 'false':
        options[key] = False
      else:
        try:
          int_val = int(raw_val)
        except ValueError:
          options[key] = raw_val
        else:
          if not _INT32_MIN <= int_val <= _INT32_MAX:
            return respond(
                {'error': f'Integer option out of 32-bit range: {key}'},
                'application/json',
                code=400,
            )
          options[key] = int_val

    if is_tpu_name:
      if self._tf_profiler is None:
        return respond(
            {
                'error': (
                    'TensorFlow is not installed, but is required to use TPU'
                    ' names.'
                )
            },
            'application/json',
            code=500,
        )
      try:
        # Delegate to the helper class for all TF-related logic.
        service_addr, worker_list, master_ip = (
            self._tf_profiler.resolve_tpu_name(service_addr, worker_list or '')
        )
        self.master_tpu_unsecure_channel = master_ip
      except (RuntimeError, ValueError) as err:
        return respond({'error': str(err)}, 'application/json', code=500)

    if not self.logdir:
      return respond(
          {'error': 'logdir is not set, abort capturing.'},
          'application/json',
          code=500,
      )
    try:
      # The core trace call remains, now with cleanly resolved parameters.
      _pywrap_profiler_plugin.trace(
          service_addr.removeprefix('grpc://'),
          str(self.logdir),
          worker_list,
          True,
          duration,
          num_tracing_attempts,
          options,
      )
      return respond(
          {'result': 'Capture profile successfully. Please refresh.'},
          'application/json',
      )
    except Exception as e:  # pylint: disable=broad-except
      return respond({'error': str(e)}, 'application/json', code=500)

  def _get_graph_viewer_options(
      self, request: wrappers.Request
  ) -> dict[str, Any]:
    node_name = request.args.get('node_name')
    module_name = _get_validated_module_name(request)
    graph_width_str = request.args.get('graph_width') or ''
    graph_width = int(graph_width_str) if graph_width_str.isdigit() else 3
    show_metadata = int(request.args.get('show_metadata') == 'true')
    merge_fusion = int(request.args.get('merge_fusion') == 'true')
    program_id = request.args.get('program_id')
    return {
        'node_name': node_name,
        'module_name': module_name,
        'program_id': program_id,
        'graph_width': graph_width,
        'show_metadata': show_metadata,
        'merge_fusion': merge_fusion,
        'format': request.args.get('format'),
        'type': request.args.get('type'),
    }

  def generate_runs(self) -> Iterator[str]:
    """Generator for a list of runs.

    The "run name" here is a "frontend run name" - see _tb_run_directory() for
    the definition of a "frontend run name" and how it maps to a directory of
    profile data for a specific profile "run". The profile plugin concept of
    "run" is different from the normal TensorBoard run; each run in this case
    represents a single instance of profile data collection, more similar to a
    "step" of data in typical TensorBoard semantics. These runs reside in
    subdirectories of the plugins/profile directory within any regular
    TensorBoard run directory or within the session_dir root directory
    itself (even if it contains no tfevents file and would thus not be
    considered a normal TensorBoard run, for backwards compatibility).

    `generate_runs` will get all runs first, and get tools list from
    `generate_tools_of_run` for a single run due to expensive processing for
    xspace data to parse the tools.
    Example:
      logs/
        plugins/
          profile/
            run1/
              hostA.trace
        train/
          events.out.tfevents.foo
          plugins/
            profile/
              run1/
                hostA.trace
                hostB.trace
              run2/
                hostA.trace
        validation/
          events.out.tfevents.foo
          plugins/
            profile/
              run1/
                hostA.trace
        new_job/
          tensorboard/
            plugins/
              profile/
                run1/
                  hostA.xplane.pb
    Yields:
    A sequence of string that are "frontend run names".
    For the above example, this would be:
        "run1", "train/run1", "train/run2", "validation/run1",
        "new_job/tensorboard/run1"
    """
    if not self.logdir:
      return
    local_logdir = _to_local_path(self.logdir)
    if local_logdir is None:
      if _parse_valid_remote_uri_root(self.logdir) is None:
        return
      effective_logdir = self.logdir
    else:
      effective_logdir = local_logdir

    # Ensure that we check the root logdir and all subdirectories.
    # Note that we check if logdir is a directory to handle case where
    # it's actually a multipart directory spec, which this plugin does not
    # support.
    #
    # This change still enforce the requirement that the subdirectories must
    # end with plugins/profile directory, as enforced by TensorBoard.
    logdir_path = self._epath.Path(effective_logdir)
    schemeless_logdir = str(logdir_path)
    if '://' in schemeless_logdir:
      schemeless_logdir = schemeless_logdir.split('://', 1)[1]
    tb_runs = {'.'}

    if logdir_path.is_dir():
      try:
        fs = etils.epath.backend.fsspec_backend.fs(effective_logdir)
        for path_str in fs.glob(
            _join_logdir_path(effective_logdir, '**', PLUGIN_NAME)
        ):
          path = self._epath.Path(path_str)
          if fs.isdir(path) and path.parent.name == TB_NAME:
            tb_run_dir = path.parent.parent
            tb_run = tb_run_dir.relative_to(schemeless_logdir)
            tb_runs.add(str(tb_run))
      except ValueError:
        # gcsfs not available, fall back to legacy path walk.
        for cur_dir, _, _ in logdir_path.walk():
          if cur_dir.name == PLUGIN_NAME and cur_dir.parent.name == TB_NAME:
            tb_run_dir = cur_dir.parent.parent
            tb_run = tb_run_dir.relative_to(logdir_path)
            tb_runs.add(str(tb_run))
    tb_run_entries = {}
    for run in tb_runs:
      normalized_tb_run_name = _normalize_tb_run_name(run)
      if normalized_tb_run_name is None:
        continue
      tb_run_dir = _tb_run_directory(effective_logdir, run)
      # Remote URI traversal is already blocked by _parse_valid_remote_uri_root
      # and _normalize_tb_run_name; local logdirs additionally require symlink
      # containment checks before ListAssets.
      if local_logdir is not None and not (
          _is_within_local_root(tb_run_dir, local_logdir, allow_equal=True)
          and _is_within_local_root(
              plugin_asset_util.PluginDirectory(tb_run_dir, PLUGIN_NAME),
              local_logdir,
              allow_equal=False,
          )
      ):
        continue
      tb_run_entries[run] = (normalized_tb_run_name, tb_run_dir)
    plugin_assets = _plugin_assets(
        effective_logdir, list(tb_run_entries), PLUGIN_NAME
    )
    visited_runs = set()
    for raw_tb_run, profile_runs in plugin_assets.items():
      normalized_tb_run_name, tb_run_dir = tb_run_entries[raw_tb_run]
      if local_logdir is None:
        tb_plugin_dir = _remote_plugin_dir(tb_run_dir)
      else:
        tb_plugin_dir = plugin_asset_util.PluginDirectory(
            tb_run_dir, PLUGIN_NAME
        )

      for profile_run in profile_runs:
        # Remove trailing separator; some filesystem implementations emit this.
        profile_run = profile_run.rstrip(
            '/' if local_logdir is None else os.sep
        )
        if not _is_safe_filename_component(profile_run):
          continue
        if normalized_tb_run_name == '.':
          frontend_run = profile_run
        else:
          frontend_run = f'{normalized_tb_run_name}/{profile_run}'
        if local_logdir is not None:
          profile_run_dir = str(self._epath.Path(tb_plugin_dir) / profile_run)
          if not _is_within_local_root(
              profile_run_dir, local_logdir, allow_equal=False
          ):
            continue
        else:
          # Avoid str(epath.Path(...)) for remote URIs, which rewrites scheme
          # prefixes in some environments and collapses repeated slashes.
          profile_run_dir = _join_logdir_path(tb_plugin_dir, profile_run)
          if not _is_within_uri_root(
              profile_run_dir, self.logdir, allow_equal=False
          ):
            continue
        if self._epath.Path(profile_run_dir).is_dir():
          with self._run_dir_cache_lock:
            self._run_to_profile_run_dir[frontend_run] = profile_run_dir
          if frontend_run not in visited_runs:
            visited_runs.add(frontend_run)
            yield frontend_run

  def generate_tools_of_run(self, run: str, run_dir: str) -> Iterator[str]:
    """Generate a list of tools given a certain run."""
    if not run_dir:
      logger.warning('Cannot find asset directory for: %s', run)
      return
    profile_run_dir = self._epath.Path(run_dir)
    fs = profile_io.get_file_system(run_dir, self._epath)
    cache = ToolsCache(profile_run_dir, fs)

    cached_tools = cache.load()

    if cached_tools is not None:
      for tool in cached_tools:
        yield tool
      return

    # Cache is invalid or doesn't exist, regenerate
    tools = []
    all_filenames = self._get_all_basenames(run_dir)

    if all_filenames:
      tools = self._get_active_tools(all_filenames, str(profile_run_dir))
      cache.save(tools)

    for tool in tools:
      yield tool

  def _get_active_tools(self, filenames, profile_run_dir=''):
    """Get a list of tools available given the filenames created by profiler.

    Args:
      filenames: List of strings that represent filenames
      profile_run_dir: The run directory of the profile.

    Returns:
      A list of strings representing the available tools
    """
    tool_sort_order = [
        'overview_page',
        'trace_viewer',
        'trace_viewer@',
        'graph_viewer',
        'kernel_viewer',
        'op_profile',
        'hlo_op_profile',
        'input_pipeline_analyzer',
        'input_pipeline',
        'kernel_stats',
        'memory_profile',
        'memory_viewer',
        'roofline_model',
        'events_db',
        'perf_counters',
        'pod_viewer',
        'framework_op_stats',
        'tensorflow_stats',  # Legacy name for framework_op_stats
        'hlo_op_stats',
        'hlo_stats',  # Legacy name for hlo_op_stats
        'inference_profile',
        'megascale_stats',
    ]
    tools = _get_tools(filenames, profile_run_dir)
    # The Events DB converter reads binary XSpace protos, not Riegeli files.
    if any(name.endswith('.xplane.pb') for name in filenames):
      tools.add('events_db')
    else:
      # `_get_tools` lists every XPlane tool when `profile_run_dir` is empty.
      tools.discard('events_db')
    if 'trace_viewer@' in tools:
      # streaming trace viewer always override normal trace viewer.
      # the trailing '@' is to inform tf-profile-dashboard.html and
      # tf-trace-viewer.html that stream trace viewer should be used.
      tools.discard('trace_viewer')

    sorted_tools = [t for t in tool_sort_order if t in tools]
    remaining_tools = tools.difference(sorted_tools)
    sorted_tools.extend(sorted(remaining_tools))

    return sorted_tools

  @wrappers.Request.application  # pyrefly: ignore[bad-argument-type]
  def generate_cache_route(
      self, request: wrappers.Request
  ) -> wrappers.Response:
    """Generates tool data cache in the background."""
    error_response = _validate_same_origin_post(request)
    if error_response is not None:
      return error_response
    return self._generate_cache_impl(request)

  def _generate_cache_impl(
      self, request: wrappers.Request
  ) -> wrappers.Response:
    """Generates tool data cache in the background.

    Args:
      request: The Werkzeug request object. `request.args` may contain the
        following parameters: - session_path: The path to the session directory
        containing XPlane files. (Required) - tools: An optional comma-separated
        list of tool names to generate cache for. If not provided, defaults to
        `DEFAULT_CACHE_TOOLS`.

    Returns:
      A JSON response indicating whether the task was accepted.
    """
    logger.info('Received generate_cache request.')
    error_response = _validate_same_origin_post(request)
    if error_response is not None:
      return error_response

    params = request.args
    session_path = params.get('session_path')
    logger.info('generate_cache called with params: %s', params)

    if not session_path:
      return respond('Missing "session_path" parameter', 'text/plain', code=400)

    try:
      path = self._epath.Path(session_path)
      xplane_basenames = self._get_xplane_basenames(session_path)
      asset_paths = sorted(
          str(path / basename) for basename in xplane_basenames
      )
      if not asset_paths:
        return respond(
            'No XPlane files found in session_path', 'text/plain', code=404
        )
      logger.info(
          'Found %d *.xplane.pb files in %s.', len(asset_paths), session_path
      )
    except OSError as e:
      logger.exception('Error listing files in session_path: %s', session_path)
      return respond(
          f'Error listing files in session_path: {e!r}', 'text/plain', code=500
      )

    # Evaluate before `run_tools_imp` because tool discovery may write fresh
    # `.hlo_proto.pb` and `.llo_xplane.pb` files into `session_path`.
    needs_cache_invalidation = self._needs_cache_invalidation(session_path)

    runs = self.runs_imp(request)
    if len(runs) != 1:
      # When 'session_path' is provided, runs_imp should return exactly one run
      # corresponding to the session_path's name.
      return respond(
          'Expected exactly one run for the provided session_path, but found'
          ' %d: %s. Please ensure session_path points to a valid profile run'
          ' directory.' % (len(runs), runs),
          'text/plain',
          code=400,
      )
    run_name = runs[0]
    logger.info(
        'Querying available tools for run %s via run_tools_imp.',
        run_name,
    )
    try:
      available_run_tools = set(self.run_tools_imp(run_name, request))
    except _RequestError as e:
      return _respond_for_request_error(e)
    logger.info(
        'Discovered tools for cache generation: %s for run %s',
        available_run_tools,
        run_name,
    )

    tools_str = params.get('tools')
    requested_tools = (
        set(t.strip() for t in tools_str.split(',') if t.strip())
        if tools_str
        else set(DEFAULT_CACHE_TOOLS)
    )
    if tools_str:
      logger.info('Request tools for cache generation: %s', requested_tools)
    else:
      logger.info(
          'No tools specified in request, using default tools: %s',
          DEFAULT_CACHE_TOOLS,
      )

    available_xplane_tools = available_run_tools.intersection(XPLANE_TOOLS_SET)

    filtered_tools = requested_tools.intersection(available_xplane_tools)

    skipped_tools = requested_tools.difference(filtered_tools)
    for tool in skipped_tools:
      if tool not in available_run_tools:
        logger.info(
            'Tool %s was requested for caching but is not available for run %s,'
            ' skipping.',
            tool,
            run_name,
        )
      else:
        logger.warning(
            'Tool %s is available for run %s but not in XPLANE_TOOLS_SET,'
            ' skipping cache generation.',
            tool,
            run_name,
        )

    if not filtered_tools:
      return respond(
          'No valid XPlane tools found or specified for caching in run %s.'
          % run_name,
          'text/plain',
          code=400,
      )

    logger.info(
        'Filtered tools for cache generation: %s for session %s',
        filtered_tools,
        session_path,
    )

    tool_list = sorted(list(filtered_tools))
    has_events_db = 'events_db' in filtered_tools
    use_saved_result = _get_bool_arg(params, 'use_saved_result', True)
    pre_write_cache_version = (
        not has_events_db
        and use_saved_result
        and not self._has_active_or_pending_events_db(session_path)
        and not needs_cache_invalidation
    )

    stamp_cache_version: Callable[[], None] | None = None
    if pre_write_cache_version:
      stamp_lock = threading.Lock()
      stamped = False

      def _stamp_once() -> None:
        nonlocal stamped
        with stamp_lock:
          if stamped:
            return
          logger.info('Writing cache version file to %r', session_path)
          self._write_cache_version_file(session_path)
          stamped = True

      stamp_cache_version = _stamp_once

    events_db_pending_key: str | None = None
    if has_events_db:
      events_db_pending_key = _events_db_session_key(session_path)
      with self._events_db_locks_guard:
        self._pending_events_db_sessions[events_db_pending_key] = (
            self._pending_events_db_sessions.get(events_db_pending_key, 0) + 1
        )

    try:
      logger.info(
          'Submitting cache generation task to thread pool for session %s...',
          session_path,
      )
      self._cache_generation_pool.submit(
          self._generate_cache_task,
          asset_paths=asset_paths,
          tool_list=tool_list,
          params=params,
          session_path=session_path,
          write_cache_version_fn=stamp_cache_version,
          events_db_pending_key=events_db_pending_key,
          needs_cache_invalidation=needs_cache_invalidation,
      )
    except RuntimeError as e:
      if events_db_pending_key is not None:
        self._release_pending_events_db(events_db_pending_key)
      logger.exception(
          'Failed to schedule cache generation task for session_path: %s',
          session_path,
      )
      return respond(f'Failed to schedule task: {e!r}', 'text/plain', code=500)
    else:
      if stamp_cache_version is not None:
        stamp_cache_version()
      return respond(
          {'status': 'ACCEPTED', 'message': 'Cache generation started'},
          'application/json',
          code=202,
      )

  def _run_cache_generation_tool(
      self,
      *,
      tool: str,
      asset_paths: Sequence[str],
      filenames: Sequence[str],
      base_tool_params: Mapping[str, Any],
      session_path: str,
      use_saved_result: bool,
      defer_session_cache_version: bool = False,
      use_saved_result_override: bool | None = None,
  ) -> bool:
    """Generates cached data for a single tool; returns True on success."""
    try:
      logger.info('Generating cache for tool %r...', tool)
      if tool == 'events_db':
        self._events_db_data_impl(
            run_dir=session_path,
            run=session_path,
            use_saved_result=use_saved_result,
            defer_session_cache_version=defer_session_cache_version,
        )
      else:
        tool_params = dict(base_tool_params)
        tool_params['hosts'] = hosts_from_xplane_filenames(filenames, tool)
        if use_saved_result_override is not None:
          tool_params['use_saved_result'] = use_saved_result_override
        self._xspace_to_tool_data(
            [self._epath.Path(p) for p in asset_paths], tool, tool_params
        )
      logger.info(
          'Successfully generated cache for tool %r for %d files.',
          tool,
          len(asset_paths),
      )
      return True
    # Catch all exceptions to prevent the background thread from crashing.
    # This ensures that even if one tool fails to generate, other tools
    # can still be processed. The error is logged for debugging.
    except (AttributeError, ValueError, OSError):
      logger.exception(
          'Background cache generation failed for tool %r in session %r',
          tool,
          session_path,
      )
    except Exception:  # pylint: disable=broad-except
      logger.exception(
          'Unexpected error during background cache generation for tool %r'
          ' in session %r',
          tool,
          session_path,
      )
    return False

  def _generate_cache_task(
      self,
      *,
      asset_paths: Sequence[str],
      tool_list: Sequence[str],
      params: Mapping[str, Any],
      session_path: str,
      write_cache_version_fn: Callable[[], None] | None = None,
      events_db_pending_key: str | None = None,
      needs_cache_invalidation: bool | None = None,
  ) -> None:
    """Generates and caches tool data from XPlane files in a background thread.

    Args:
      asset_paths: A list of paths to the XPlane files.
      tool_list: A list of tool names for which to generate cache.
      params: Additional parameters from the request.
      session_path: The path to the session directory.
      write_cache_version_fn: Optional single-shot thread-safe stamper shared
        with `_generate_cache_impl` so `cache_version.txt` is written exactly
        once before either non-Events-DB tools start or 202 Accepted returns.
        When `None`, this task writes `cache_version.txt` directly via
        `_write_cache_version_file`.
      events_db_pending_key: Optional canonical key in
        `_pending_events_db_sessions` to release after Events DB finishes.
      needs_cache_invalidation: Optional pre-computed invalidation check from
        `_generate_cache_impl` taken before tool discovery mutates
        `session_path`. When `None`, `_needs_cache_invalidation(session_path)`
        is evaluated here.
    """
    start_time = time.time()
    logger.info(
        'Background cache generation task started for tools: %s', tool_list
    )

    filenames = [os.path.basename(p) for p in asset_paths]
    base_tool_params = dict(params)
    use_saved_result = _get_bool_arg(params, 'use_saved_result', True)
    events_db_tools = [tool for tool in tool_list if tool == 'events_db']
    other_tools = [tool for tool in tool_list if tool != 'events_db']

    # Check whether stale cache artifacts must be cleared before stamping (do
    # this before Events DB potentially updates a local `cache_version.txt`).
    # When `needs_cache_invalidation` was pre-computed on the request thread,
    # re-check `_has_valid_cache_version` in case an earlier queued task already
    # finished and stamped `cache_version.txt`.
    if not use_saved_result:
      needs_invalidation = True
    elif needs_cache_invalidation is not None:
      needs_invalidation = (
          needs_cache_invalidation
          and not self._has_valid_cache_version(session_path)
      )
    else:
      needs_invalidation = self._needs_cache_invalidation(session_path)

    def _stamp_version() -> None:
      if write_cache_version_fn is not None:
        write_cache_version_fn()
      else:
        logger.info('Writing cache version file to %r', session_path)
        self._write_cache_version_file(session_path)

    # Run Events DB first so it checks any previous cache version file and
    # regenerates stale Parquet files before the current version is stamped.
    # If Events DB fails, remove its version stamp so the next Events DB call
    # rebuilds Parquet files while still stamping `cache_version.txt` for
    # non-Events-DB tools.
    try:
      for tool in events_db_tools:
        if not self._run_cache_generation_tool(
            tool=tool,
            asset_paths=asset_paths,
            filenames=filenames,
            base_tool_params=base_tool_params,
            session_path=session_path,
            use_saved_result=use_saved_result,
            defer_session_cache_version=bool(
                other_tools and needs_invalidation
            ),
        ):
          self._invalidate_events_db_cache_version(session_path)
    finally:
      if events_db_pending_key is not None:
        self._release_pending_events_db(events_db_pending_key)

    if other_tools:
      if needs_invalidation:
        # Clear stale cache on the first succeeding non-Events-DB tool before
        # stamping `cache_version.txt`, then reuse the fresh cache for any
        # subsequent tools (e.g., `trace_viewer@`).
        invalidation_pending = True
        for tool in other_tools:
          succeeded = self._run_cache_generation_tool(
              tool=tool,
              asset_paths=asset_paths,
              filenames=filenames,
              base_tool_params=base_tool_params,
              session_path=session_path,
              use_saved_result=use_saved_result,
              use_saved_result_override=not invalidation_pending,
          )
          if succeeded and invalidation_pending:
            invalidation_pending = False
            _stamp_version()
      else:
        # Write the cache version file before non-Events-DB tools run so
        # concurrent `/data` requests arriving while cache generation is in
        # progress do not treat the missing file as a cache miss and wipe newly
        # written cache files via `ClearCacheFiles()`. `_events_db_data_impl`
        # stamps its output directory itself, so skip the write when Events DB
        # is the only tool.
        _stamp_version()
        for tool in other_tools:
          self._run_cache_generation_tool(
              tool=tool,
              asset_paths=asset_paths,
              filenames=filenames,
              base_tool_params=base_tool_params,
              session_path=session_path,
              use_saved_result=use_saved_result,
          )

    total_duration_s = time.time() - start_time
    logger.info(
        'Completed cache generation for session %s in %.3fs for tools: %s',
        session_path,
        total_duration_s,
        tool_list,
    )
