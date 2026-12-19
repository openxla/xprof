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
"""Utility functions for plugin assets."""

import logging
import os
import posixpath
import re
import urllib.parse
import fsspec

logger = logging.getLogger("tensorboard.plugins.profile")

_PLUGINS_DIR = "plugins"
# In the future, if S3 support is needed, "s3://" can be added here.
_PROTOCOL_PREFIXES = ("gs://",)
_MULTI_SLASH_RE = re.compile(r"/+")


def _get_protocol_from_parsed_url_scheme(scheme: str) -> str:
  """Returns the protocol from the parsed URL scheme.

  If the scheme is not recognized, returns "file" as the default protocol.

  Args:
    scheme: The parsed URL scheme.

  Returns:
    The protocol from the parsed URL scheme.
  """
  if not scheme:
    return "file"
  for prefix in _PROTOCOL_PREFIXES:
    if prefix.startswith(scheme):
      return scheme
  return "file"


def get_fs_protocol(path):
  string_path = str(path)
  parsed_url = urllib.parse.urlparse(string_path)
  protocol = _get_protocol_from_parsed_url_scheme(parsed_url.scheme)
  return fsspec.filesystem(protocol)


def PluginDirectory(logdir, plugin_name):  # pylint: disable=invalid-name
  return os.path.join(logdir, _PLUGINS_DIR, plugin_name)


def walk_with_fsspec(top):
  """Mimics os.walk using fsspec."""
  try:
    fs = get_fs_protocol(top)
    if not fs.isdir(top):
      return
  except OSError as e:
    logger.warning("Error walking %s: %s", top, e)
    return

  visited = set()
  stack = [top]
  while stack:
    current_dir = stack.pop()
    norm_current = _normalize_path_for_comparison(current_dir) or "/"
    if norm_current in visited:
      continue
    visited.add(norm_current)

    try:
      # Walk one level at a time because AbstractFileSystem.walk drops on_error
      # on recursive calls.
      entry = next(
          fs.walk(current_dir, maxdepth=1, detail=True, on_error="raise"),
          None,
      )
    except OSError as e:
      logger.warning("Error walking %s: %s", current_dir, e)
      continue
    if entry is None:
      continue

    dirpath, dir_infos, file_infos = entry
    norm_dirpath = _normalize_path_for_comparison(dirpath) or "/"
    if norm_dirpath != norm_current and norm_dirpath in visited:
      continue
    visited.add(norm_dirpath)

    child_dirs = {}
    for name, info in dir_infos.items():
      raw_child_path = str(info.get("name", ""))
      if not raw_child_path or info.get("islink"):
        continue
      child_path = _normalize_path_for_comparison(raw_child_path) or "/"
      reconstructed_child = _reconstruct_path(top, raw_child_path)
      norm_reconstructed = (
          _normalize_path_for_comparison(reconstructed_child) or "/"
      )
      if child_path in visited or norm_reconstructed in visited:
        continue
      child_dirs[name] = reconstructed_child

    dirnames = list(child_dirs.keys())
    filenames = [
        name
        for name, info in file_infos.items()
        if name
        and not info.get("islink")
        and info.get("type", "file") == "file"
    ]
    yield (_reconstruct_path(top, dirpath), dirnames, filenames)
    # Honor in-place caller pruning of dirnames and preserve DFS order.
    for name in reversed(dirnames):
      if name in child_dirs:
        stack.append(child_dirs[name])


def _reconstruct_path(base_path: str, item_path: str) -> str:
  """Prepends a protocol to the item path if the base path has one.

  This handles inconsistencies in fsspec's listdir output:
  - GCS: returns paths without the 'gs://' protocol.
  - Local: returns absolute paths.
  This function reconstructs the full path by adding the protocol if needed.

  Args:
    base_path: The base path that may have a protocol (e.g., 'gs://...').
    item_path: The path to an item, which may be missing the protocol.

  Returns:
    The item path, with the protocol prepended if necessary.
  """
  prefix = next((p for p in _PROTOCOL_PREFIXES if base_path.startswith(p)), "")
  if prefix and not item_path.startswith(prefix):
    return prefix + item_path
  return item_path


def _normalize_path_for_comparison(path: str) -> str:
  """Collapses repeated slashes after any URI scheme and strips trailing ones."""
  text = str(path).replace("\\", "/")
  scheme_sep = text.find("://")
  if scheme_sep != -1:
    scheme = text[: scheme_sep + 3]
    remainder = _MULTI_SLASH_RE.sub("/", text[scheme_sep + 3 :])
    return (scheme + remainder).rstrip("/")
  return _MULTI_SLASH_RE.sub("/", text).rstrip("/")


def iterate_directory_with_fsspec(plugin_dir):
  """Replaces upath.UPath(plugin_dir).iterdir() with fsspec."""
  try:
    fs = get_fs_protocol(plugin_dir)
    if not fs.isdir(plugin_dir):
      return
    normalized_plugin_dir = _normalize_path_for_comparison(plugin_dir)
    for item in fs.listdir(plugin_dir):
      item_name = item["name"] if isinstance(item, dict) else item
      reconstructed = _reconstruct_path(plugin_dir, item_name)
      if _normalize_path_for_comparison(reconstructed) == normalized_plugin_dir:
        continue
      yield reconstructed
  except FileNotFoundError:
    logger.debug("Directory not found: %s", plugin_dir)
    return
  except OSError as e:
    logger.warning("Cannot read directory %s: %s", plugin_dir, e)
    return


def ListAssets(logdir, plugin_name):  # pylint: disable=invalid-name
  """Lists asset names available for the given plugin under logdir."""
  plugin_dir = PluginDirectory(logdir, plugin_name)
  # Strip trailing slashes, which listdir() includes for some filesystems.
  assets = []
  for path in iterate_directory_with_fsspec(plugin_dir):
    normalized = path.replace("\\", "/").rstrip("/")
    name = posixpath.basename(normalized)
    if name:
      assets.append(name)
  return assets
