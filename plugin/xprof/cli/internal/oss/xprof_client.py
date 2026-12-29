"""Local XProf Client using OSS xprof converters."""

import collections
from collections.abc import Iterable, Iterator, MutableMapping, Sequence
import contextlib
import dataclasses
import errno
import hashlib
import logging
import os
import pathlib
import shutil
import stat
import tempfile
import time
from typing import Any

from xprof.cli.internal import trace_selection

# pylint: disable=g-import-not-at-top
try:
  import fcntl
except ImportError:  # pragma: no cover
  fcntl = None  # type: ignore[assignment]

try:
  from xprof.convert import raw_to_tool_data as convert  # pyrefly: ignore[missing-import]
except ImportError:
  from xprof.convert import raw_to_tool_data as convert  # pyrefly: ignore[missing-import]


KNOWN_TOOLS: frozenset[str] = frozenset({
    "overview_page",
    "input_pipeline_analyzer",
    "framework_op_stats",
    "kernel_stats",
    "memory_profile",
    "pod_viewer",
    "op_profile",
    "hlo_op_profile",
    "hlo_stats",
    "roofline_model",
    "graph_viewer",
    "memory_viewer",
    "megascale_stats",
    "inference_profile",
    "perf_counters",
    "utilization_viewer",
    "kernel_utilization",
    "smart_suggestion",
    "trace_viewer",
    "trace_viewer@",
})

# Converters that reject more than one XSpace (`XSpaceSize() != 1` in
# `convert/xplane_to_tools_data.cc`).
SINGLE_HOST_TB_TOOLS: frozenset[str] = frozenset({
    "memory_profile",
    "kernel_utilization",
    "utilization_viewer",
})

# Converters that read or write shared per-directory `*op_stats*.pb` (or
# `*smart_suggestion*.pb`) files in the run directory.
OP_STATS_TB_TOOLS: frozenset[str] = frozenset({
    "overview_page",
    "input_pipeline_analyzer",
    "framework_op_stats",
    "kernel_stats",
    "pod_viewer",
    "op_profile",
    "hlo_stats",
    "roofline_model",
    "smart_suggestion",
})

# Converters that read `*.hlo_proto.pb` directly from
# `Dirname(xspace_paths[0])`.
HLO_PROTO_TB_TOOLS: frozenset[str] = frozenset({
    "graph_viewer",
    "memory_viewer",
})

NO_MODULE_HLO_PROTO = "NO_MODULE.hlo_proto.pb"
_HLO_PROTO_SUFFIX = ".hlo_proto.pb"
_HLO_PROTO_GLOB = "*.hlo_proto.pb"
_TRACE_SUFFIXES = (".xplane.pb", ".xspace.pb")
_HLO_PROTO_CACHE_SUBDIR = "hlo_protos"
# Matches decorators.get_cache() (1 GiB) and list_hlo_modules (24 h TTL).
_HLO_PROTO_CACHE_MAX_BYTES = 1024 * 1024 * 1024
_HLO_PROTO_CACHE_MAX_ENTRIES = 128
_HLO_PROTO_CACHE_MAX_AGE_SECONDS = 86_400
_LOCK_OPEN_MAX_ATTEMPTS = 8

trace_stem = trace_selection.trace_stem
trace_host_name = trace_selection.trace_host_name
trace_labels = trace_selection.trace_labels
format_trace_list = trace_selection.format_trace_list


class LocalXprofClient:
  """A client for processing local trace files using OSS converters."""

  def __init__(self, logdir: str | None = None):
    """Initializes the instance.

    Args:
      logdir: The base directory where profile runs are stored. Typically, runs
        are in <logdir>/plugins/profile/<run_name>.
    """
    self._logdir = pathlib.Path(logdir).expanduser() if logdir else None

  def set_logdir(self, logdir: str | None):
    """Sets the log directory for the client.

    Args:
      logdir: The base directory where profile runs are stored.
    """
    self._logdir = (
        pathlib.Path(logdir).expanduser() if logdir is not None else None
    )

  @property
  def logdir(self) -> pathlib.Path | None:
    """The current logdir."""
    return self._logdir

  def is_local_session(self, session_id: str) -> bool:
    """Returns True; every OSS session is served from local trace files."""
    del session_id
    return True

  def get_run_dir(self, session_id: str | None = None) -> pathlib.Path:
    """Resolves the run directory for a given session_id (run name).

    Args:
      session_id: The session ID, run name, or direct directory/file path.

    Returns:
      A pathlib.Path to the run directory.

    Raises:
      ValueError: If neither session_id nor logdir is specified.
      FileNotFoundError: If the run directory cannot be found.
    """
    if session_id:
      try:
        session_path = pathlib.Path(str(session_id)).expanduser()
        if session_path.is_file() and session_path.exists():
          return session_path.parent
        if session_path.is_dir() and session_path.exists():
          plugins_dir = session_path / "plugins" / "profile"
          if plugins_dir.is_dir() and plugins_dir.exists():
            subdirs = sorted([d for d in plugins_dir.iterdir() if d.is_dir()])
            if subdirs:
              return subdirs[-1]
          return session_path
      except (ValueError, TypeError, RuntimeError, OSError):
        pass

    if not self._logdir:
      if session_id:
        raise FileNotFoundError(f"Path not found: {session_id}")
      raise ValueError("Logdir not set. Please configure logdir first.")

    if not session_id:
      plugins_dir = self._logdir / "plugins" / "profile"
      if plugins_dir.is_dir() and plugins_dir.exists():
        subdirs = sorted([d for d in plugins_dir.iterdir() if d.is_dir()])
        if subdirs:
          return subdirs[-1]
      return self._logdir

    # Session ID is treated as the run name.
    # Standard TensorBoard structure: <logdir>/plugins/profile/<run>/.
    run_dir = self._logdir / "plugins" / "profile" / str(session_id)
    if not run_dir.exists():
      # Try fallback to formatted date string if fire stripped underscores.
      session_id_str = str(session_id)
      if len(session_id_str) == 14 and session_id_str.isdigit():
        formatted_id = (
            f"{session_id_str[:4]}_{session_id_str[4:6]}_{session_id_str[6:8]}"
            f"_{session_id_str[8:10]}_{session_id_str[10:12]}_{session_id_str[12:14]}"
        )
        formatted_dir = self._logdir / "plugins" / "profile" / formatted_id
        if formatted_dir.exists():
          return formatted_dir

      # Try fallback to direct logdir/run if plugins/profile is missing.
      fallback_dir = self._logdir / str(session_id)
      if fallback_dir.exists():
        return fallback_dir
      raise FileNotFoundError(
          f"Run directory not found for session {session_id!r} in"
          f" {self._logdir}"
      )
    return run_dir

  def get_xspace_paths(self, run_dir: pathlib.Path | str) -> Sequence[str]:
    """Finds all .xplane.pb or .xspace.pb files in the run directory or path.

    Args:
      run_dir: The session ID, directory, or file path to search within.

    Returns:
      A sorted list of paths to the found files.

    Raises:
      FileNotFoundError: If no .xplane.pb or .xspace.pb files are found.
    """
    p = pathlib.Path(run_dir).expanduser()
    if p.is_file() and (
        p.name.endswith(".xplane.pb") or p.name.endswith(".xspace.pb")
    ):
      return [str(p)]
    # Everything else (including plain directories) is resolved by
    # `get_run_dir`, which maps a logdir root to its latest
    # `plugins/profile/<run>` subdirectory and returns other directories
    # unchanged. Short-circuiting on `p.is_dir()` here would silently merge
    # every run under a logdir root.
    p = self.get_run_dir(str(run_dir))

    paths = []
    for pattern in ("**/*.xplane.pb", "**/*.xspace.pb"):
      paths.extend(str(x) for x in p.glob(pattern))
    if not paths:
      raise FileNotFoundError(
          f"No .xplane.pb or .xspace.pb files found in {run_dir}"
      )
    return _dedup_by_realpath(paths)

  def list_run_traces(self, session_id: str) -> Sequence[str]:
    """Lists every trace in the run directory that `session_id` resolves to.

    Unlike `get_xspace_paths`, a file input lists all of its siblings, so the
    caller can report which traces were left out.

    Args:
      session_id: The session ID, run name, or direct directory/file path.

    Returns:
      A sorted list of trace paths, with symlinked duplicates removed.
    """
    run_dir = self.get_run_dir(session_id)
    paths = []
    for pattern in ("**/*.xplane.pb", "**/*.xspace.pb"):
      paths.extend(str(x) for x in run_dir.glob(pattern))
    return _dedup_by_realpath(paths)

  def resolve_host_path(self, session_id: str, host: str) -> str:
    """Resolves `--host` to exactly one trace file of the session's run.

    A host matches a trace when it equals the file stem or the name that
    `get_hosts` reports for the file.

    Args:
      session_id: The session ID, run name, or direct directory/file path.
      host: The host name or file stem to select.

    Returns:
      The path of the matching trace file.

    Raises:
      ValueError: If no trace or more than one trace matches `host`, or if
        `session_id` names a different trace file.
    """
    candidates = self.list_run_traces(session_id)
    matches = [
        p for p in candidates if host in (trace_stem(p), trace_host_name(p))
    ]
    if len(matches) > 1:
      exact = [p for p in matches if trace_stem(p) == host]
      matches = exact or matches
    if not matches:
      raise ValueError(
          f"Unknown host {host!r}. Available traces (pass a file stem or a"
          f" `get_hosts` name):\n{format_trace_list(candidates)}"
      )
    if len(matches) > 1:
      raise ValueError(
          f"Host {host!r} matches {len(matches)} traces; pass the full file"
          f" stem instead:\n{format_trace_list(matches)}"
      )
    selected = matches[0]
    session_path = pathlib.Path(str(session_id)).expanduser()
    if session_path.is_file() and os.path.realpath(
        session_path
    ) != os.path.realpath(selected):
      raise ValueError(
          f"Conflicting selection: session is {trace_stem(session_path)!r}"
          f" but --host selects {trace_stem(selected)!r}. Pass either a file"
          " path or a directory with --host."
      )
    return selected

  def select_paths(
      self,
      session_id: str,
      host: str | None = None,
      hosts: Sequence[str] | str | None = None,
  ) -> Sequence[str]:
    """Returns the traces a tool reads, honouring `host` / `hosts` filters.

    Args:
      session_id: The session ID, run name, or direct directory/file path.
      host: Optional single host name or file stem.
      hosts: Optional host names or file stems, as a list or comma-separated
        string.

    Returns:
      The sorted list of selected trace paths.

    Raises:
      ValueError: If a requested host does not match any trace.
      FileNotFoundError: If no traces are found.
    """
    names: list[str] = []
    if host:
      names.append(str(host))
    if isinstance(hosts, str):
      # Fire leaves `--hosts=[a-b,c]` unparsed when names contain hyphens.
      names.extend(
          h.strip().strip("'\"")
          for h in hosts.strip().strip("[]").split(",")
          if h.strip().strip("'\"")
      )
    elif hosts:
      names.extend(str(h) for h in hosts if h)
    if not names:
      return self.get_xspace_paths(session_id)
    return sorted({self.resolve_host_path(session_id, n) for n in names})

  def _resolve_op_stats_scope(
      self,
      session_id: str,
      xspace_paths: Sequence[str] | None = None,
  ) -> tuple[pathlib.Path, "_OpStatsScope"] | None:
    """Resolves the run directory and op_stats scope metadata for `session_id`."""
    try:
      run_dir = self.get_run_dir(session_id)
      paths = (
          list(xspace_paths)
          if xspace_paths is not None
          else list(self.select_paths(session_id))
      )
    except (OSError, ValueError):
      return None
    if not paths:
      return None
    run_dir_path = pathlib.Path(run_dir)
    return run_dir_path, _compute_op_stats_scope(run_dir_path, paths)

  def get_owned_op_stats_path(
      self,
      session_id: str,
      xspace_paths: Sequence[str] | None = None,
  ) -> pathlib.Path | None:
    """Returns `ALL_HOSTS.op_stats_v2.pb` if owned by the given trace scope.

    Verifies under the run-directory lock that the saved
    `ALL_HOSTS.op_stats_v2.pb` in the session's run directory was written for
    the exact `xspace_paths` scope and current trace fingerprint.

    Args:
      session_id: The session ID, run name, or direct directory/file path.
      xspace_paths: Selected trace paths. Defaults to
        `select_paths(session_id)`.

    Returns:
      Path to `ALL_HOSTS.op_stats_v2.pb` when owned by this scope, or None.
    """
    resolved = self._resolve_op_stats_scope(session_id, xspace_paths)
    if resolved is None:
      return None
    run_dir_path, scope = resolved
    with _lock_run_dir(scope.owner_dir, scope.run_dir_hash):
      return _find_owned_op_stats_unlocked(run_dir_path, scope)

  def read_owned_op_stats_bytes(
      self,
      session_id: str,
      xspace_paths: Sequence[str] | None = None,
  ) -> bytes | None:
    """Reads `ALL_HOSTS.op_stats_v2.pb` under the run-directory lock if owned.

    Holds `_lock_run_dir` across both the ownership check and file read so a
    concurrent CLI invocation cannot swap the file between check and read.

    Args:
      session_id: The session ID, run name, or direct directory/file path.
      xspace_paths: Selected trace paths. Defaults to
        `select_paths(session_id)`.

    Returns:
      Raw bytes of `ALL_HOSTS.op_stats_v2.pb` when owned by this scope, or None.
    """
    resolved = self._resolve_op_stats_scope(session_id, xspace_paths)
    if resolved is None:
      return None
    run_dir_path, scope = resolved
    with _lock_run_dir(scope.owner_dir, scope.run_dir_hash):
      op_stats_path = _find_owned_op_stats_unlocked(run_dir_path, scope)
      if op_stats_path is None:
        return None
      try:
        return op_stats_path.read_bytes()
      except OSError:
        logging.exception("Failed to read %s", op_stats_path)
        return None

  def describe_capture(
      self,
      session_id: str,
      paths: Sequence[str] | None = None,
      combine: str = "merged",
  ) -> dict[str, Any]:
    """Describes which traces a local tool call reads.

    Args:
      session_id: The session ID, run name, or direct directory/file path.
      paths: The traces the tool reads. Defaults to `get_xspace_paths`.
      combine: How the tool combines several traces: "summed" (Python plane
        tools add values), "listed" (rows from every trace are concatenated),
        "merged" (C++ all-hosts view; totals across hosts), or "none" (no
        combine warning, e.g. `get_hosts`).

    Returns:
      A dict with `input`, `run`, `files_used`, `files_available`,
      `combined` and `warnings`.
    """
    run_dir = self.get_run_dir(session_id)
    used = (
        list(paths) if paths is not None else self.get_xspace_paths(session_id)
    )
    available = self.list_run_traces(session_id)
    warnings: list[str] = []

    input_path = pathlib.Path(str(session_id)).expanduser()
    plugins_dir = input_path / "plugins" / "profile"
    if input_path.is_dir() and plugins_dir.is_dir():
      other_runs = sorted(
          d.name
          for d in plugins_dir.iterdir()
          if d.is_dir() and d.resolve() != run_dir.resolve()
      )
      if other_runs:
        warnings.append(
            f"Used latest run {run_dir.name!r}; ignored"
            f" {len(other_runs)} other run(s): {other_runs}. Pass a run"
            " directory to choose a different run."
        )

    combined = len(used) > 1
    if combined and combine == "summed":
      warnings.append(
          f"Values combined across {len(used)} traces (summed for counts"
          " and durations). Pass one .xplane.pb file or --host=<name> to"
          " analyze a single host/rank."
      )
    elif combined and combine == "listed":
      warnings.append(
          f"Events listed from {len(used)} traces; rows from different"
          " hosts/ranks are mixed. Pass one .xplane.pb file or"
          " --host=<name> for a single host/rank."
      )
    elif combined and combine == "merged":
      warnings.append(
          f"Results merged across {len(used)} traces (XProf all-hosts"
          " view): times and counts are totals across hosts, not per-host"
          " values. Pass one .xplane.pb file or --host=<name> for a single"
          " host/rank."
      )

    return {
        "input": str(session_id),
        "run": run_dir.name,
        "files_used": [trace_stem(p) for p in used],
        "files_available": [trace_stem(p) for p in available],
        "combined": combined,
        "warnings": warnings,
    }

  def fetch(
      self,
      tool_name: str,
      session_id: str,
      rpc_deadline_s: int = 600,
      **kwargs,
  ) -> tuple[Any, Any]:
    """Fetches tool data by converting local traces.

    Args:
      tool_name: e.g. 'overview_page.json', 'memory_profile.json'
      session_id: The run name (directory name under logdir/plugins/profile/)
      rpc_deadline_s: Ignored in local mode.
      **kwargs: Additional tool parameters.

    Returns:
      A tuple (content_type, data), where content_type is the MIME type string
      of the returned data, and data is the tool data payload.

    Raises:
      ValueError: If the logdir has not been set (from `get_run_dir`).
      FileNotFoundError: If the run directory or trace files are not found
        (from `get_run_dir` or `get_xspace_paths`).
    """
    del rpc_deadline_s  # Ignored in local mode.
    logging.info(
        "Fetching profile data locally: tool=%s, run=%s",
        tool_name,
        session_id,
    )

    # Map CLI tool names to TB plugin tool names if needed.
    # Standard tools: overview_page.json, memory_profile.json,
    # hlo_op_profile.json, graph_viewer.
    # Convert accepts: overview_page, memory_profile, op_profile, etc.
    tb_tool = tool_name[:-5] if tool_name.endswith(".json") else tool_name
    if tb_tool == "hlo_op_profile":
      tb_tool = "op_profile"

    if tb_tool not in KNOWN_TOOLS:
      raise ValueError(f"Unknown XProf tool name: {tool_name!r}")

    run_dir = self.get_run_dir(session_id)
    xspace_paths = self.select_paths(
        session_id, host=kwargs.get("host"), hosts=kwargs.get("hosts")
    )
    if tb_tool in SINGLE_HOST_TB_TOOLS and len(xspace_paths) > 1:
      raise ValueError(
          f"{tb_tool} needs exactly one trace, but {len(xspace_paths)} were"
          f" found in {run_dir}:\n{format_trace_list(xspace_paths)}\nPass one"
          " .xplane.pb file path or --host=<name>."
      )

    fetch_params = dict(kwargs)
    bypass_cache = fetch_params.pop("bypass_cache", False)
    run_dir_path = pathlib.Path(run_dir)
    if tb_tool in HLO_PROTO_TB_TOOLS:
      return _fetch_hlo_proto_tool(
          tb_tool=tb_tool,
          run_dir=run_dir_path,
          xspace_paths=xspace_paths,
          fetch_params=fetch_params,
          bypass_cache=bool(bypass_cache),
      )

    scope = _compute_op_stats_scope(run_dir_path, xspace_paths)

    if tb_tool not in OP_STATS_TB_TOOLS:
      stored_fp = _read_text_or_none(scope.fp_file)
      is_fresh = (
          (stored_fp is None)
          or (scope.current_fp == "NO_TRACE_INPUTS")
          or (stored_fp != scope.current_fp)
      )
      if (
          is_fresh
          and scope.current_fp
          and scope.current_fp != "NO_TRACE_INPUTS"
      ):
        _atomic_write_text(scope.fp_dir, scope.fp_file, scope.current_fp)
      if bypass_cache:
        fetch_params["use_saved_result"] = "0"
        _unlink_quietly(scope.owner_file)
        _remove_op_stats_files(run_dir_path)
      else:
        # Non-op_stats tools do not read `ALL_HOSTS.op_stats_v2.pb`, and
        # passing `use_saved_result='0'` to C++ calls `ClearCacheFiles()` on
        # the whole run directory.
        fetch_params["use_saved_result"] = "1"
      data, content_type = convert.xspace_to_tool_data(
          xspace_paths=xspace_paths, tool=tb_tool, params=fetch_params
      )
      return content_type, data

    # The native converter saves one set of `*op_stats*.pb` files per run
    # directory (e.g. `ALL_HOSTS.op_stats_v2.pb`), whatever the selected
    # scope. Serialize conversions per run directory and reuse the saved
    # files only when this scope and trace fingerprint wrote the exact files
    # currently on disk.
    with _lock_run_dir(scope.owner_dir, scope.run_dir_hash):
      stored_fp = _read_text_or_none(scope.fp_file)
      is_fresh = (
          (stored_fp is None)
          or (scope.current_fp == "NO_TRACE_INPUTS")
          or (stored_fp != scope.current_fp)
      )
      reuse_saved_result = (
          not bypass_cache
          and not is_fresh
          and _has_valid_op_stats_owner(scope, run_dir_path)
      )

      claim_saved_result = False
      if reuse_saved_result:
        fetch_params["use_saved_result"] = "1"
      else:
        fetch_params["use_saved_result"] = "0"
        _unlink_quietly(scope.owner_file)
        # Claim the saved files after conversion only if no foreign op_stats
        # file survived the reset (e.g. in a read-only directory); then any
        # op_stats file in run_dir comes from this conversion.
        claim_saved_result = _remove_op_stats_files(run_dir_path)

        if scope.current_fp and scope.current_fp != "NO_TRACE_INPUTS":
          _atomic_write_text(scope.fp_dir, scope.fp_file, scope.current_fp)
        else:
          claim_saved_result = False

      data, content_type = convert.xspace_to_tool_data(
          xspace_paths=xspace_paths, tool=tb_tool, params=fetch_params
      )

      if claim_saved_result:
        post_sig = _op_stats_signature(run_dir_path)
        if post_sig:
          _atomic_write_text(
              scope.owner_dir,
              scope.owner_file,
              f"{scope.scope_hash}:{scope.current_fp}:{post_sig}",
          )

    return content_type, data

  def get_hosts(
      self,
      session_id: str,
      rpc_deadline_s: int = 600,
      with_metadata: bool = False,
  ) -> Any:
    """Returns hostnames from the trace files in the run directory.

    Args:
      session_id: The run name (directory name under logdir/plugins/profile/).
      rpc_deadline_s: Ignored in local mode.
      with_metadata: If true, returns a list of dictionaries with 'hostname'
        keys. Otherwise, returns a list of hostnames.

    Returns:
      A list of hostnames or hostname metadata.

    Raises:
      ValueError: If the logdir has not been set (from `get_run_dir`).
      FileNotFoundError: If the run directory or trace files are not found
        (from `get_run_dir` or `get_xspace_paths`).
    """
    del rpc_deadline_s  # Ignored in local mode.
    xspace_paths = self.get_xspace_paths(session_id)

    hosts = sorted({trace_host_name(p) for p in xspace_paths})
    if with_metadata:
      return [{"hostname": h} for h in hosts]
    return hosts

  def get_serialized_xspace(
      self, session_id: str, host: str = "", **kwargs
  ) -> bytes:
    """Returns the raw serialized XSpace data for the session.

    Args:
      session_id: The run name (directory name under logdir/plugins/profile/).
      host: The specific host to fetch data for.
      **kwargs: Additional parameters (ignored in OSS).

    Returns:
      The raw bytes of the serialized XSpace.

    Raises:
      ValueError: If the logdir has not been set (from `get_run_dir`), if
        `host` is unknown, or if more than one trace is selected.
      FileNotFoundError: If the run directory or trace files are not found.
    """
    del kwargs
    xspace_paths = self.select_paths(session_id, host=host)
    if not xspace_paths:
      raise FileNotFoundError(f"No traces found for session {session_id!r}")

    # For single-host, just return the raw file bytes directly.
    if len(xspace_paths) == 1:
      with open(xspace_paths[0], "rb") as f:
        return f.read()

    raise ValueError(
        f"Raw XSpace export needs exactly one trace, but {len(xspace_paths)}"
        f" were found:\n{format_trace_list(xspace_paths)}\nPass one"
        " .xplane.pb file path or --host=<name>."
    )


def _dedup_by_realpath(paths: Sequence[str]) -> list[str]:
  """Sorts paths and drops later entries that resolve to the same file."""
  seen: set[str] = set()
  result: list[str] = []
  for path in sorted(set(paths)):
    real = os.path.realpath(path)
    if real not in seen:
      seen.add(real)
      result.append(path)
  return result


# Global instance
_INSTANCE: LocalXprofClient | None = None


@dataclasses.dataclass(frozen=True)
class _OpStatsScope:
  """Resolved fingerprint and ownership metadata for a run directory scope."""

  cache_dir: pathlib.Path
  current_fp: str
  fp_dir: pathlib.Path
  fp_file: pathlib.Path
  scope_hash: str
  owner_dir: pathlib.Path
  run_dir_hash: str
  owner_file: pathlib.Path


def _compute_op_stats_scope(
    run_dir: pathlib.Path, xspace_paths: Sequence[str]
) -> _OpStatsScope:
  """Computes trace fingerprint and owner-file paths for a local trace scope."""
  try:
    from xprof.cli.internal import decorators  # pyrefly: ignore[missing-import]
  except ImportError:
    from xprof.cli.internal import decorators  # pyrefly: ignore[missing-import]

  if xspace_paths:
    try:
      current_fp = decorators.compute_path_fingerprint(
          run_dir, xspace_paths=xspace_paths
      )
    except Exception:  # pylint: disable=broad-exception-caught
      current_fp = "NO_TRACE_INPUTS"
  else:
    current_fp = "NO_TRACE_INPUTS"

  cache_dir = decorators.get_cache_dir()
  fp_dir = cache_dir / "fingerprints"
  # Canonicalize paths so `./run`, `/abs/run`, and symlinks share one key,
  # and key on the resolved trace scope rather than the directory alone.
  real_run_dir = os.path.realpath(run_dir)
  real_xspace_paths = [os.path.realpath(p) for p in xspace_paths]
  scope_key = "|".join([real_run_dir, *real_xspace_paths])
  scope_hash = hashlib.sha256(scope_key.encode("utf-8")).hexdigest()[:16]
  fp_file = fp_dir / f"{scope_hash}.fp"

  owner_dir = cache_dir / "op_stats_owners"
  run_dir_hash = hashlib.sha256(real_run_dir.encode("utf-8")).hexdigest()[:16]
  owner_file = owner_dir / f"{run_dir_hash}.owner"
  return _OpStatsScope(
      cache_dir=cache_dir,
      current_fp=current_fp,
      fp_dir=fp_dir,
      fp_file=fp_file,
      scope_hash=scope_hash,
      owner_dir=owner_dir,
      run_dir_hash=run_dir_hash,
      owner_file=owner_file,
  )


def _has_valid_op_stats_owner(
    scope: _OpStatsScope, run_dir_path: pathlib.Path
) -> bool:
  """Returns True if `scope.owner_file` matches the current scope and files."""
  if not scope.current_fp or scope.current_fp == "NO_TRACE_INPUTS":
    return False
  saved_sig = _op_stats_signature(run_dir_path)
  return (
      bool(saved_sig)
      and _read_text_or_none(scope.owner_file)
      == f"{scope.scope_hash}:{scope.current_fp}:{saved_sig}"
  )


def _find_owned_op_stats_unlocked(
    run_dir_path: pathlib.Path, scope: _OpStatsScope
) -> pathlib.Path | None:
  """Returns `ALL_HOSTS.op_stats_v2.pb` in `run_dir_path` if owned by `scope`."""
  op_stats_path = next(
      (
          p
          for p in _op_stats_files(run_dir_path) or []
          if p.name == "ALL_HOSTS.op_stats_v2.pb"
      ),
      None,
  )
  if op_stats_path is None or not _has_valid_op_stats_owner(
      scope, run_dir_path
  ):
    return None
  return op_stats_path


def _read_text_or_none(path: pathlib.Path) -> str | None:
  """Returns stripped text from a safe cache file, or None if unavailable."""
  if not _ensure_cache_subdir(path.parent, create=False):
    return None
  open_flags = os.O_RDONLY
  if os.name == "posix":
    open_flags |= os.O_NOFOLLOW
  try:
    fd = os.open(path, open_flags)
    with os.fdopen(fd, "r", encoding="utf-8") as f:
      file_stat = os.fstat(fd)
      if not stat.S_ISREG(file_stat.st_mode):
        return None
      if os.name == "posix" and file_stat.st_uid != os.geteuid():
        return None
      return f.read().strip()
  except FileNotFoundError:
    return None
  except (OSError, UnicodeDecodeError):
    logging.exception("Failed to read %s", path)
    return None


def _unlink_quietly(path: pathlib.Path) -> None:
  """Removes `path` from a safe cache subdirectory, logging on failure."""
  if not _ensure_cache_subdir(path.parent, create=False):
    return
  try:
    path.unlink(missing_ok=True)
  except OSError:
    logging.exception("Failed to remove %s", path)


def _op_stats_files(run_dir: pathlib.Path) -> list[pathlib.Path] | None:
  """Lists saved op_stats and smart_suggestion files in `run_dir`."""
  try:
    files: list[pathlib.Path] = []
    for pattern in ("**/*op_stats*.pb", "**/*smart_suggestion*.pb"):
      files.extend(p for p in run_dir.glob(pattern) if p.is_file())
    return sorted(set(files))
  except OSError:
    logging.exception("Failed to list op_stats files in %s", run_dir)
    return None


def _op_stats_signature(run_dir: pathlib.Path) -> str:
  """Returns a stat and content digest of saved op_stats files in `run_dir`."""
  files = _op_stats_files(run_dir)
  if not files:
    return ""
  hasher = hashlib.sha256()
  for path in files:
    try:
      st = path.stat()
      hasher.update(
          f"{path.name}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}:".encode(
              "utf-8"
          )
      )
      with open(path, "rb") as f:
        hasher.update(f.read(64 * 1024))
        if st.st_size > 128 * 1024:
          f.seek(-64 * 1024, os.SEEK_END)
          hasher.update(f.read(64 * 1024))
    except OSError:
      logging.exception("Failed to stat op_stats file %s", path)
      return ""
  return hasher.hexdigest()[:16]


def _remove_op_stats_files(run_dir: pathlib.Path) -> bool:
  """Removes saved `*op_stats*.pb` and `*smart_suggestion*.pb` files.

  Args:
    run_dir: The run directory that the native converter writes into.

  Returns:
    True if no op_stats file remains in `run_dir`. False if a file could not
    be removed, e.g. because the directory is read-only.
  """
  stale_files = _op_stats_files(run_dir)
  if stale_files is None:
    return False
  if not stale_files:
    return True
  if not os.access(run_dir, os.W_OK):
    logging.warning(
        "Run directory %s is read-only; cannot remove %d stale op_stats"
        " file(s).",
        run_dir,
        len(stale_files),
    )
    return False
  all_removed = True
  for path in stale_files:
    try:
      path.unlink(missing_ok=True)
    except OSError:
      logging.exception("Failed to reset stale op_stats file %s", path)
      all_removed = False
  return all_removed


def _is_safe_cache_dir(directory: pathlib.Path, *, forbidden_mode: int) -> bool:
  """Returns True if `directory` is a non-symlink directory with safe mode."""
  try:
    dir_stat = os.lstat(directory)
  except OSError:
    return False
  if not stat.S_ISDIR(dir_stat.st_mode):
    return False
  if os.name == "posix":
    if dir_stat.st_uid != os.geteuid():
      return False
    if (dir_stat.st_mode & forbidden_mode) != 0:
      return False
  return True


def _tighten_private_dir(directory: pathlib.Path) -> bool:
  """Tightens a user-owned non-symlink directory to mode 0o700 on POSIX."""
  if os.name != "posix":
    return False
  open_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
  try:
    dir_fd = os.open(directory, open_flags)
  except OSError:
    return False
  try:
    dir_stat = os.fstat(dir_fd)
    if not stat.S_ISDIR(dir_stat.st_mode) or dir_stat.st_uid != os.geteuid():
      return False
    os.fchmod(dir_fd, 0o700)
  except OSError:
    return False
  finally:
    os.close(dir_fd)
  return True


def _ensure_cache_subdir(
    directory: pathlib.Path, *, create: bool = True
) -> bool:
  """Checks and optionally creates a safe cache subdirectory."""
  if create:
    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  elif not os.path.lexists(directory.parent):
    return False
  if not _is_safe_cache_dir(directory.parent, forbidden_mode=0o022):
    logging.warning(
        "Skipping cache directory %r: expected a non-symlink parent directory"
        " owned by the current user without group or other write access.",
        directory,
    )
    return False
  if create:
    directory.mkdir(mode=0o700, exist_ok=True)
  elif not os.path.lexists(directory):
    return False
  # Allow 0o755 so existing metadata directories still work.
  if _is_safe_cache_dir(directory, forbidden_mode=0o022):
    return True
  # Prior versions created metadata directories with default mode (for example
  # 0o775 under umask 0o002). Tighten them only under an owner-only parent,
  # which other users cannot traverse.
  if (
      _is_safe_cache_dir(directory.parent, forbidden_mode=0o077)
      and _tighten_private_dir(directory)
      and _is_safe_cache_dir(directory, forbidden_mode=0o022)
  ):
    return True
  logging.warning(
      "Skipping cache directory %r: expected a non-symlink directory owned by"
      " the current user without group or other write access.",
      directory,
  )
  return False


def _open_and_lock_fd(
    lock_path: pathlib.Path, *, blocking: bool, create: bool = True
) -> int | None:
  """Opens and locks `lock_path` without following symlinks.

  Retries if a concurrent eviction unlinks the lock inode before locking.

  Args:
    lock_path: Lock file path inside an already-checked directory.
    blocking: Whether to wait for the lock or return None when busy.
    create: Whether to create `lock_path` when it does not exist.

  Returns:
    An open, locked file descriptor. Returns None when `fcntl` is unavailable,
    a non-blocking lock is busy, `create` is False and the file is missing, or
    retries are exhausted after concurrent unlinks.
  """
  if fcntl is None:
    return None
  open_flags = os.O_RDWR | (os.O_CREAT if create else 0)
  if os.name == "posix":
    open_flags |= os.O_NOFOLLOW
  lock_flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
  for _ in range(_LOCK_OPEN_MAX_ATTEMPTS):
    try:
      lock_fd = os.open(lock_path, open_flags, 0o600)
    except FileNotFoundError:
      if not create:
        return None
      raise
    try:
      fcntl.flock(lock_fd, lock_flags)
      if os.path.samestat(os.fstat(lock_fd), os.lstat(lock_path)):
        return lock_fd
    except BlockingIOError:
      os.close(lock_fd)
      return None
    except FileNotFoundError:
      pass  # Unlinked by a concurrent eviction. Retry on a fresh inode.
    except BaseException:
      os.close(lock_fd)
      raise
    os.close(lock_fd)
  if blocking:
    logging.warning(
        "Could not lock %r after %d attempts.",
        lock_path,
        _LOCK_OPEN_MAX_ATTEMPTS,
    )
  return None


def _unlock_and_close_fd(lock_fd: int, lock_dir: pathlib.Path) -> None:
  """Releases `lock_fd` and closes it, logging unlock errors."""
  try:
    if fcntl is not None:
      fcntl.flock(lock_fd, fcntl.LOCK_UN)
  except OSError:
    logging.exception("Failed to unlock %r", lock_dir)
  finally:
    os.close(lock_fd)


@contextlib.contextmanager
def _lock_run_dir(
    lock_dir: pathlib.Path, run_dir_hash: str
) -> Iterator[None]:
  """Serializes cache operations for the same directory key."""
  if fcntl is None:
    yield
    return
  lock_fd = None
  try:
    if _ensure_cache_subdir(lock_dir):
      lock_fd = _open_and_lock_fd(
          lock_dir / f"{run_dir_hash}.lock", blocking=True
      )
  except OSError:
    logging.exception("Failed to lock %s", lock_dir)
  try:
    yield
  finally:
    if lock_fd is not None:
      _unlock_and_close_fd(lock_fd, lock_dir)


def _atomic_write_text(
    tmp_dir: pathlib.Path, path: pathlib.Path, text: str
) -> None:
  """Writes `text` to `path` via a temp file in `tmp_dir`; logs on failure."""
  tmp_path = None
  try:
    if not _ensure_cache_subdir(tmp_dir):
      return
    if path.parent != tmp_dir and not _ensure_cache_subdir(path.parent):
      return
    fd, tmp_path = tempfile.mkstemp(dir=tmp_dir, prefix="fp_tmp_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
      f.write(text)
    os.replace(tmp_path, path)
  except OSError:
    logging.exception("Failed to write %s", path)
    if tmp_path is not None:
      _unlink_quietly(pathlib.Path(tmp_path))


class HloProtoCacheError(OSError):
  """The HLO proto cache could not be prepared or used."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class HloProtoCacheResult:
  """Prepared HLO proto cache directory and its symlinked trace paths.

  Attributes:
    cache_dir: Directory containing trace symlinks and HLO proto files or the
      cache-local `NO_MODULE.hlo_proto.pb` sentinel.
    xspace_paths: Symlinked trace paths directly inside `cache_dir`, in the same
      order as the input trace paths.
    generated: True when this call ran the converter and published new output.
    hlo_proto_files: Sorted real HLO proto paths listed inside `cache_dir` while
      holding the cache-key lock.
  """

  cache_dir: pathlib.Path
  xspace_paths: tuple[str, ...]
  generated: bool
  hlo_proto_files: tuple[pathlib.Path, ...]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HloCacheTarget:
  """Resolved destination and expected symlinks for one HLO proto cache key."""

  hlo_root: pathlib.Path
  cache_key: str
  cache_dir: pathlib.Path
  can_reuse: bool
  xspace_links: tuple[tuple[str, str], ...]
  hlo_links: tuple[tuple[str, str], ...]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _HloCacheEntry:
  """Metadata for one published HLO proto cache directory during pruning."""

  key: str
  mtime_ns: int
  size_bytes: int


def _real_hlo_proto_files(
    directory: pathlib.Path, pattern: str
) -> Sequence[pathlib.Path]:
  """Returns sorted HLO proto files matching `pattern`, without the sentinel."""
  return sorted({
      path
      for path in directory.glob(pattern)
      if path.name != NO_MODULE_HLO_PROTO and path.is_file()
  })


def _dir_has_trace_file(directory: pathlib.Path) -> bool:
  """Returns True if `directory` directly holds an XPlane or XSpace file."""
  try:
    with os.scandir(directory) as entries:
      return any(
          entry.name.endswith(_TRACE_SUFFIXES) and entry.is_file()
          for entry in entries
      )
  except OSError:
    return False


def _nested_hlo_proto_files(
    directory: pathlib.Path, *, skip_trace_subdirs: bool
) -> Sequence[pathlib.Path]:
  """Returns sorted real HLO proto files nested under `directory`."""
  found: set[pathlib.Path] = set()
  for root, dirnames, filenames in os.walk(directory, followlinks=False):
    root_path = pathlib.Path(root)
    if root_path == directory:
      continue
    if skip_trace_subdirs and any(
        name.endswith(_TRACE_SUFFIXES) and (root_path / name).is_file()
        for name in filenames
    ):
      # A subdirectory with its own trace files belongs to another session.
      dirnames.clear()
      continue
    for name in filenames:
      if name == NO_MODULE_HLO_PROTO or not name.endswith(_HLO_PROTO_SUFFIX):
        continue
      candidate = root_path / name
      if candidate.is_file():
        found.add(candidate)
  return sorted(found)


def find_hlo_proto_files(
    directory: pathlib.Path, *, recursive: bool = True
) -> Sequence[pathlib.Path]:
  """Finds real HLO proto files in `directory`, ignoring the empty sentinel.

  Checks the top level first and filters out `NO_MODULE.hlo_proto.pb` before
  searching subdirectories. This prevents a stale top-level sentinel from hiding
  nested HLO proto files. Does not follow symlinked subdirectories.

  Args:
    directory: Directory to search.
    recursive: Whether to search subdirectories when the top level has no real
      HLO proto files.

  Returns:
    Sorted unique paths to real `*.hlo_proto.pb` files.
  """
  files = _real_hlo_proto_files(directory, _HLO_PROTO_GLOB)
  if not files and recursive:
    files = _nested_hlo_proto_files(directory, skip_trace_subdirs=False)
  return files


def find_session_hlo_proto_files(
    run_dir: pathlib.Path, xspace_paths: Sequence[str]
) -> Sequence[pathlib.Path]:
  """Finds real HLO proto files bounded to the current session directory.

  When `xspace_paths` is non-empty, searches the parent directory of the first
  trace (matching the native converter's session directory). Skips sibling
  subdirectories of `run_dir`, symlinked subdirectories, and nested
  subdirectories that hold their own trace files. If the session directory is
  nested under `run_dir` and has no real HLO proto files, checks the top level
  of `run_dir` only when `run_dir` holds no trace files of its own. When
  `xspace_paths` is empty, delegates to `find_hlo_proto_files(run_dir)`.

  Args:
    run_dir: Resolved run directory for the session.
    xspace_paths: Selected trace file paths for the session.

  Returns:
    Sorted unique paths to real `*.hlo_proto.pb` files for the session.
  """
  if not xspace_paths:
    return find_hlo_proto_files(run_dir)
  session_dir = pathlib.Path(xspace_paths[0]).parent
  files = _real_hlo_proto_files(session_dir, _HLO_PROTO_GLOB)
  if files:
    return files
  files = _nested_hlo_proto_files(session_dir, skip_trace_subdirs=True)
  if files:
    return files
  real_run_dir = os.path.realpath(run_dir)
  real_session_dir = os.path.realpath(session_dir)
  if (
      real_session_dir != real_run_dir
      and pathlib.Path(real_session_dir).is_relative_to(real_run_dir)
      and not _dir_has_trace_file(run_dir)
  ):
    return _real_hlo_proto_files(run_dir, _HLO_PROTO_GLOB)
  return []


def _has_hlo_proto_marker(directory: pathlib.Path) -> bool:
  """Returns True if `directory` holds an HLO proto file or empty sentinel."""
  return any(path.is_file() for path in directory.glob(_HLO_PROTO_GLOB))


def _build_xspace_links(
    real_xspace_paths: Sequence[str],
) -> tuple[tuple[str, str], ...]:
  """Assigns deterministic, collision-free symlink names in one directory."""
  basenames = [os.path.basename(path) for path in real_xspace_paths]
  counts = collections.Counter(basenames)
  # Reserve unique basenames first so prefixed duplicates cannot take them.
  used = {name for name, count in counts.items() if count == 1}
  links: list[tuple[str, str]] = []
  for index, (name, real_path) in enumerate(
      zip(basenames, real_xspace_paths, strict=True)
  ):
    if counts[name] == 1:
      links.append((name, real_path))
      continue
    prefix = index
    candidate = f"{prefix}_{name}"
    while candidate in used:
      prefix += 1
      candidate = f"{prefix}_{name}"
    used.add(candidate)
    links.append((candidate, real_path))
  return tuple(links)


def _build_hlo_links(
    existing_hlo_files: Sequence[pathlib.Path],
    reserved_names: Iterable[str],
) -> tuple[tuple[str, str], ...]:
  """Builds `(link_name, real_target)` pairs for existing HLO proto files."""
  seen = set(reserved_names)
  links: list[tuple[str, str]] = []
  for path in existing_hlo_files:
    if path.name in seen:
      logging.warning(
          "Skipping duplicate HLO proto filename %r from %r.", path.name, path
      )
      continue
    seen.add(path.name)
    links.append((path.name, os.path.realpath(path)))
  return tuple(links)


def _resolve_hlo_cache_target(
    run_dir: pathlib.Path,
    xspace_paths: Sequence[str],
    *,
    existing_hlo_files: Sequence[pathlib.Path] = (),
) -> _HloCacheTarget | None:
  """Resolves the HLO proto cache target for a trace scope.

  Args:
    run_dir: Trace run directory.
    xspace_paths: Selected trace file paths for the session.
    existing_hlo_files: Existing real HLO proto files to symlink, if any.

  Returns:
    The resolved target, or None if `xspace_paths` is empty.

  Raises:
    HloProtoCacheError: If resolving the cache root raises `OSError`.
  """
  if not xspace_paths:
    return None
  try:
    scope = _compute_op_stats_scope(run_dir, xspace_paths)
  except OSError as err:
    raise HloProtoCacheError(
        f"Could not resolve HLO proto cache directory for {str(run_dir)!r}:"
        f" {err!r}. Set TMPDIR to a private writable directory."
    ) from err

  real_run_dir = os.path.realpath(run_dir)
  real_xspace_paths = [os.path.realpath(path) for path in xspace_paths]
  xspace_links = _build_xspace_links(real_xspace_paths)
  hlo_links = _build_hlo_links(
      existing_hlo_files, {name for name, _ in xspace_links}
  )
  mode = "linked" if hlo_links else "generated"
  key_parts = [
      mode,
      real_run_dir,
      scope.current_fp,
      str(len(real_xspace_paths)),
      *real_xspace_paths,
      *(real_target for _, real_target in hlo_links),
  ]
  cache_key = hashlib.sha256("\0".join(key_parts).encode("utf-8")).hexdigest()[
      :32
  ]
  hlo_root = scope.cache_dir / _HLO_PROTO_CACHE_SUBDIR
  can_reuse = bool(scope.current_fp) and scope.current_fp != "NO_TRACE_INPUTS"
  return _HloCacheTarget(
      hlo_root=hlo_root,
      cache_key=cache_key,
      cache_dir=hlo_root / cache_key,
      can_reuse=can_reuse,
      xspace_links=xspace_links,
      hlo_links=hlo_links,
  )


def _is_hlo_cache_ready(
    cache_dir: pathlib.Path,
    expected_links: Sequence[tuple[str, str]],
) -> bool:
  """Returns True if `cache_dir` has matching symlinks and an HLO marker."""
  if not _is_safe_cache_dir(
      cache_dir, forbidden_mode=0o077
  ) or not _has_hlo_proto_marker(cache_dir):
    return False
  for link_name, real_target in expected_links:
    try:
      if os.readlink(cache_dir / link_name) != real_target:
        return False
    except OSError:
      return False
  return True


def _ensure_hlo_cache_root(
    hlo_root: pathlib.Path, run_dir: pathlib.Path
) -> None:
  """Creates `hlo_root` and verifies that it and its parent are private."""
  try:
    hlo_root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _is_safe_cache_dir(hlo_root.parent, forbidden_mode=0o022):
      raise HloProtoCacheError(
          f"Skipping HLO proto cache directory {str(hlo_root.parent)!r} for"
          f" {str(run_dir)!r}: expected a non-symlink directory owned by the"
          " current user without group or other write access. Set TMPDIR to a"
          " private writable directory."
      )
    hlo_root.mkdir(mode=0o700, exist_ok=True)
  except HloProtoCacheError:
    raise
  except OSError as err:
    raise HloProtoCacheError(
        f"Could not create HLO proto cache directory {str(hlo_root)!r} for"
        f" {str(run_dir)!r}: {err!r}. Set TMPDIR to a private writable"
        " directory."
    ) from err
  if not _is_safe_cache_dir(hlo_root, forbidden_mode=0o077):
    raise HloProtoCacheError(
        f"Skipping HLO proto cache directory {str(hlo_root)!r} for"
        f" {str(run_dir)!r}: expected an owner-only non-symlink directory."
        " Set TMPDIR to a private writable directory."
    )


def _stage_hlo_cache(
    staging_dir: pathlib.Path,
    target: _HloCacheTarget,
    run_dir: pathlib.Path,
) -> None:
  """Populates `staging_dir` with symlinks and generated or linked HLO files."""
  for link_name, real_target in (*target.xspace_links, *target.hlo_links):
    (staging_dir / link_name).symlink_to(real_target)
  if target.hlo_links:
    if not _has_hlo_proto_marker(staging_dir):
      raise HloProtoCacheError(
          f"Linked HLO proto files are missing for {str(run_dir)!r}."
      )
    return

  staged_paths = [str(staging_dir / name) for name, _ in target.xspace_links]
  tool_names = convert.xspace_to_tool_names(staged_paths)
  # The converter returns [] on failure and writes NO_MODULE.hlo_proto.pb on
  # valid traces without HLO. Skip publishing partial or empty staging output.
  if not tool_names or not _has_hlo_proto_marker(staging_dir):
    raise HloProtoCacheError(
        "HLO proto generation produced no complete output for"
        f" {str(run_dir)!r}."
    )


def _publish_hlo_cache_dir(
    *,
    staging_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    backup_dir: pathlib.Path,
    expected_links: Sequence[tuple[str, str]],
    allow_reuse: bool,
) -> bool:
  """Moves `staging_dir` into `cache_dir`, returning True if published."""
  try:
    os.rename(staging_dir, cache_dir)
    return True
  except OSError as err:
    if err.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
      raise
  if allow_reuse and _is_hlo_cache_ready(cache_dir, expected_links):
    return False
  try:
    os.rename(cache_dir, backup_dir)
  except FileNotFoundError:
    pass  # A concurrent writer moved the old directory aside first.
  try:
    os.rename(staging_dir, cache_dir)
    return True
  except OSError as err:
    if (
        allow_reuse
        and err.errno in (errno.EEXIST, errno.ENOTEMPTY)
        and _is_hlo_cache_ready(cache_dir, expected_links)
    ):
      return False
    if os.path.lexists(backup_dir) and not os.path.lexists(cache_dir):
      try:
        os.rename(backup_dir, cache_dir)
      except OSError:
        logging.exception("Failed to restore HLO proto cache %r", cache_dir)
    raise


def _touch_cache_dir(cache_dir: pathlib.Path) -> None:
  """Updates `cache_dir` mtime for LRU ordering, ignoring `OSError`."""
  try:
    if os.utime in os.supports_follow_symlinks:
      os.utime(cache_dir, None, follow_symlinks=False)
    else:
      os.utime(cache_dir, None)
  except OSError:
    pass  # Best-effort LRU refresh. Do not fail a valid cache hit.


def _hlo_cache_entry_bytes(entry_dir: pathlib.Path) -> int:
  """Returns total bytes of regular files in `entry_dir`, skipping symlinks."""
  total = 0
  for root, _, filenames in os.walk(entry_dir, followlinks=False):
    root_path = pathlib.Path(root)
    for filename in filenames:
      try:
        file_stat = os.lstat(root_path / filename)
      except OSError:
        continue
      if stat.S_ISREG(file_stat.st_mode):
        total += file_stat.st_size
  return total


def _scan_hlo_cache_entries(
    hlo_root: pathlib.Path,
) -> tuple[Sequence[_HloCacheEntry], Sequence[pathlib.Path]]:
  """Returns cache entries sorted oldest-first and lock file paths."""
  entries: list[_HloCacheEntry] = []
  lock_paths: list[pathlib.Path] = []
  with os.scandir(hlo_root) as items:
    for item in items:
      if item.name.startswith("."):
        continue
      item_path = pathlib.Path(item.path)
      if item.name.endswith(".lock"):
        lock_paths.append(item_path)
        continue
      if not _is_safe_cache_dir(item_path, forbidden_mode=0o077):
        continue
      try:
        entry_stat = item.stat(follow_symlinks=False)
      except OSError:
        continue
      entries.append(
          _HloCacheEntry(
              key=item.name,
              mtime_ns=entry_stat.st_mtime_ns,
              size_bytes=_hlo_cache_entry_bytes(item_path),
          )
      )
  entries.sort(key=lambda entry: (entry.mtime_ns, entry.key))
  return entries, lock_paths


def _try_evict_hlo_cache_key(
    hlo_root: pathlib.Path,
    key: str,
    *,
    remove_dir: bool,
    max_mtime_ns: int | None = None,
) -> bool:
  """Removes an unlocked cache entry and its lock file.

  Args:
    hlo_root: Already-checked HLO proto cache root directory.
    key: Cache entry key name.
    remove_dir: Whether to remove the entry directory, or only an orphan lock.
    max_mtime_ns: Optional upper bound on directory mtime. When None, skips the
      mtime check.

  Returns:
    True when the entry or orphan lock was removed, or False when skipped.
  """
  lock_path = hlo_root / f"{key}.lock"
  entry_dir = hlo_root / key
  lock_fd = None
  try:
    if fcntl is not None:
      lock_fd = _open_and_lock_fd(lock_path, blocking=False, create=remove_dir)
      if lock_fd is None:
        return False
    if remove_dir:
      if os.path.lexists(entry_dir):
        if not _is_safe_cache_dir(entry_dir, forbidden_mode=0o077):
          return False
        if (
            max_mtime_ns is not None
            and os.lstat(entry_dir).st_mtime_ns > max_mtime_ns
        ):
          return False
        shutil.rmtree(entry_dir)
    elif os.path.lexists(entry_dir):
      return False
    lock_path.unlink(missing_ok=True)
    return True
  except OSError as err:
    logging.warning("Could not evict HLO proto cache entry %r: %r", key, err)
    return False
  finally:
    if lock_fd is not None:
      _unlock_and_close_fd(lock_fd, hlo_root)


def _prune_hlo_proto_cache(hlo_root: pathlib.Path, *, keep_key: str) -> None:
  """Prunes expired, excess, and orphan entries in `hlo_root` best-effort."""
  try:
    entries, lock_paths = _scan_hlo_cache_entries(hlo_root)
  except OSError as err:
    logging.warning("Could not scan HLO proto cache %r: %r", hlo_root, err)
    return
  cutoff_ns = time.time_ns() - _HLO_PROTO_CACHE_MAX_AGE_SECONDS * 1_000_000_000
  total_bytes = sum(entry.size_bytes for entry in entries)
  entry_count = len(entries)
  active_keys = {entry.key for entry in entries}
  for entry in entries:
    if entry.key == keep_key:
      continue
    expired = entry.mtime_ns < cutoff_ns
    over_limit = (
        entry_count > _HLO_PROTO_CACHE_MAX_ENTRIES
        or total_bytes > _HLO_PROTO_CACHE_MAX_BYTES
    )
    if not expired and not over_limit:
      break
    if _try_evict_hlo_cache_key(
        hlo_root, entry.key, remove_dir=True, max_mtime_ns=entry.mtime_ns
    ):
      total_bytes -= entry.size_bytes
      entry_count -= 1
  for lock_path in lock_paths:
    key = lock_path.name.removesuffix(".lock")
    if key == keep_key or key in active_keys:
      continue
    _try_evict_hlo_cache_key(hlo_root, key, remove_dir=False)


def _build_hlo_cache_result(
    target: _HloCacheTarget,
    expected_links: Sequence[tuple[str, str]],
    *,
    run_dir: pathlib.Path,
    generated: bool,
) -> HloProtoCacheResult:
  """Builds a cache result and lists real HLO proto files under the lock."""
  error_message = (
      f"HLO proto cache directory {str(target.cache_dir)!r} is no longer"
      f" ready for {str(run_dir)!r}."
  )
  if not (
      _is_safe_cache_dir(target.hlo_root.parent, forbidden_mode=0o022)
      and _is_safe_cache_dir(target.hlo_root, forbidden_mode=0o077)
      and _is_hlo_cache_ready(target.cache_dir, expected_links)
  ):
    raise HloProtoCacheError(error_message)
  try:
    files = tuple(find_hlo_proto_files(target.cache_dir, recursive=False))
    has_sentinel = (
        not files
        and _is_safe_cache_dir(target.cache_dir, forbidden_mode=0o077)
        and (target.cache_dir / NO_MODULE_HLO_PROTO).is_file()
    )
  except OSError as err:
    raise HloProtoCacheError(f"{error_message} {err!r}") from err
  if not files and not has_sentinel:
    raise HloProtoCacheError(error_message)
  linked_paths = tuple(
      str(target.cache_dir / name) for name, _ in target.xspace_links
  )
  return HloProtoCacheResult(
      cache_dir=target.cache_dir,
      xspace_paths=linked_paths,
      generated=generated,
      hlo_proto_files=files,
  )


def _ensure_hlo_proto_cache_unlocked(
    target: _HloCacheTarget,
    *,
    run_dir: pathlib.Path,
    force_refresh: bool,
) -> HloProtoCacheResult:
  """Prepares `target.cache_dir` while the caller holds its cache lock.

  Args:
    target: Resolved cache destination and expected symlinks.
    run_dir: Trace run directory, used only in error messages.
    force_refresh: Whether to rebuild and replace an existing cache directory.

  Returns:
    The prepared cache result, with HLO proto files listed under the lock.

  Raises:
    HloProtoCacheError: If staging or renaming raises `OSError`, the converter
      produces incomplete output, or the cache directory is no longer ready
      before listing.
  """
  expected_links = (*target.xspace_links, *target.hlo_links)
  allow_reuse = not force_refresh and target.can_reuse
  if allow_reuse and _is_hlo_cache_ready(target.cache_dir, expected_links):
    _touch_cache_dir(target.cache_dir)
    return _build_hlo_cache_result(
        target, expected_links, run_dir=run_dir, generated=False
    )

  try:
    with tempfile.TemporaryDirectory(
        dir=target.hlo_root,
        prefix=f".{target.cache_key}_tmp_",
        ignore_cleanup_errors=True,
    ) as tmp_root_str:
      tmp_root = pathlib.Path(tmp_root_str)
      staging_dir = tmp_root / "staging"
      staging_dir.mkdir(mode=0o700)
      _stage_hlo_cache(staging_dir, target, run_dir)
      published = _publish_hlo_cache_dir(
          staging_dir=staging_dir,
          cache_dir=target.cache_dir,
          backup_dir=tmp_root / "backup",
          expected_links=expected_links,
          allow_reuse=allow_reuse,
      )
  except HloProtoCacheError:
    raise
  except OSError as err:
    raise HloProtoCacheError(
        f"Could not prepare HLO proto cache for {str(run_dir)!r}: {err!r}."
        " Set TMPDIR to a private writable directory that supports symlinks."
    ) from err

  if published:
    _prune_hlo_proto_cache(target.hlo_root, keep_key=target.cache_key)

  return _build_hlo_cache_result(
      target,
      expected_links,
      run_dir=run_dir,
      generated=published and not target.hlo_links,
  )


def _resolve_safe_hlo_cache_target(
    run_dir: pathlib.Path, xspace_paths: Sequence[str]
) -> _HloCacheTarget | None:
  """Returns the cache target when `hlo_root` and its parent are safe.

  Args:
    run_dir: Trace run directory.
    xspace_paths: Selected trace file paths for the session.

  Returns:
    The resolved target. Returns None when `xspace_paths` is empty, resolving
    the cache root raises `OSError`, or `hlo_root` or its parent is missing, a
    symlink, or fails ownership and mode checks.
  """
  try:
    target = _resolve_hlo_cache_target(run_dir, xspace_paths)
  except HloProtoCacheError as err:
    logging.warning("%s", err)
    return None
  if target is None:
    return None
  if not _is_safe_cache_dir(
      target.hlo_root.parent, forbidden_mode=0o022
  ) or not _is_safe_cache_dir(target.hlo_root, forbidden_mode=0o077):
    return None
  return target


def get_hlo_proto_cache_dir(
    run_dir: pathlib.Path, xspace_paths: Sequence[str]
) -> pathlib.Path | None:
  """Returns the ready generated HLO proto cache directory for a trace scope.

  Args:
    run_dir: Trace run directory.
    xspace_paths: Selected trace file paths for the session.

  Returns:
    The cache directory path when it holds matching trace symlinks and an HLO
    proto file or `NO_MODULE.hlo_proto.pb` sentinel. Returns None when
    `xspace_paths` is empty, resolving the cache root raises `OSError`, a cache
    directory is a symlink or fails ownership and mode checks, or no ready cache
    directory exists.
  """
  target = _resolve_safe_hlo_cache_target(run_dir, xspace_paths)
  if target is None:
    return None
  with _lock_run_dir(target.hlo_root, target.cache_key):
    if not _is_hlo_cache_ready(target.cache_dir, target.xspace_links):
      return None
    _touch_cache_dir(target.cache_dir)
    return target.cache_dir


def get_cached_hlo_proto_files(
    run_dir: pathlib.Path, xspace_paths: Sequence[str]
) -> Sequence[pathlib.Path]:
  """Returns real HLO proto files from a ready cache entry under its lock.

  Holds the cache-key lock across the readiness check and directory listing so
  readers do not observe the rename gap of a concurrent cache refresh.

  Args:
    run_dir: Trace run directory.
    xspace_paths: Selected trace file paths for the session.

  Returns:
    Sorted unique paths to cached real `*.hlo_proto.pb` files, or an empty
    sequence when no safe, ready cache directory exists.
  """
  target = _resolve_safe_hlo_cache_target(run_dir, xspace_paths)
  if target is None:
    return []
  with _lock_run_dir(target.hlo_root, target.cache_key):
    if not _is_hlo_cache_ready(target.cache_dir, target.xspace_links):
      return []
    _touch_cache_dir(target.cache_dir)
    return find_hlo_proto_files(target.cache_dir, recursive=False)


@contextlib.contextmanager
def _locked_hlo_proto_cache(
    run_dir: pathlib.Path,
    xspace_paths: Sequence[str],
    *,
    force_refresh: bool = False,
    existing_hlo_files: Sequence[pathlib.Path] = (),
) -> Iterator[HloProtoCacheResult | None]:
  """Returns a context holding the lock around a prepared HLO proto cache.

  Args:
    run_dir: Trace run directory.
    xspace_paths: Selected trace file paths for the session.
    force_refresh: Whether to rebuild and replace an existing cache directory.
    existing_hlo_files: Existing real HLO proto files to symlink, if any.

  Returns:
    A context manager yielding the prepared cache result, or None if
    `xspace_paths` is empty.

  Raises:
    HloProtoCacheError: If cache setup fails or is rejected, or converter
      output is incomplete.
  """
  target = _resolve_hlo_cache_target(
      run_dir, xspace_paths, existing_hlo_files=existing_hlo_files
  )
  if target is None:
    yield None
    return
  _ensure_hlo_cache_root(target.hlo_root, run_dir)
  with _lock_run_dir(target.hlo_root, target.cache_key):
    yield _ensure_hlo_proto_cache_unlocked(
        target, run_dir=run_dir, force_refresh=force_refresh
    )


def prepare_hlo_proto_cache(
    run_dir: pathlib.Path,
    xspace_paths: Sequence[str],
    *,
    force_refresh: bool = False,
    existing_hlo_files: Sequence[pathlib.Path] = (),
) -> HloProtoCacheResult | None:
  """Prepares a symlinked HLO proto cache directory, raising on failure.

  Runs `convert.xspace_to_tool_names` in a staging directory under the CLI cache
  root and renames it into place. When `existing_hlo_files` is non-empty,
  symlinks those files instead of running the converter.

  Args:
    run_dir: Trace run directory. This function never writes to it.
    xspace_paths: Selected trace file paths to symlink into the cache directory.
    force_refresh: Whether to rebuild and replace an existing cache directory.
    existing_hlo_files: Real HLO proto files already in `run_dir` to symlink
      instead of generating new ones.

  Returns:
    The prepared `HloProtoCacheResult`, or None when `xspace_paths` is empty.

  Raises:
    HloProtoCacheError: If cache creation or symlinking raises `OSError`, a
      cache directory is a symlink or fails ownership and mode checks, the
      converter does not produce a complete HLO proto output or
      `NO_MODULE.hlo_proto.pb`, or the cache directory is no longer ready
      before listing.
  """
  with _locked_hlo_proto_cache(
      run_dir,
      xspace_paths,
      force_refresh=force_refresh,
      existing_hlo_files=existing_hlo_files,
  ) as cached:
    return cached


def ensure_hlo_proto_cache(
    run_dir: pathlib.Path,
    xspace_paths: Sequence[str],
    *,
    force_refresh: bool = False,
    existing_hlo_files: Sequence[pathlib.Path] = (),
) -> HloProtoCacheResult | None:
  """Prepares a symlinked HLO proto cache directory without writing `run_dir`.

  Logs a warning and returns None instead of raising `HloProtoCacheError`.

  Args:
    run_dir: Trace run directory. This function never writes to it.
    xspace_paths: Selected trace file paths to symlink into the cache directory.
    force_refresh: Whether to rebuild and replace an existing cache directory.
    existing_hlo_files: Real HLO proto files already in `run_dir` to symlink
      instead of generating new ones.

  Returns:
    The prepared `HloProtoCacheResult`. Returns None when `xspace_paths` is
    empty, cache creation or symlinking raises `OSError`, a cache directory is a
    symlink or fails ownership and mode checks, or the converter does not
    produce a complete HLO proto output or `NO_MODULE.hlo_proto.pb`.
  """
  try:
    return prepare_hlo_proto_cache(
        run_dir,
        xspace_paths,
        force_refresh=force_refresh,
        existing_hlo_files=existing_hlo_files,
    )
  except HloProtoCacheError as err:
    logging.warning("%s", err)
    return None


def _fetch_hlo_proto_tool(
    *,
    tb_tool: str,
    run_dir: pathlib.Path,
    xspace_paths: Sequence[str],
    fetch_params: MutableMapping[str, Any],
    bypass_cache: bool,
) -> tuple[Any, Any]:
  """Fetches `graph_viewer` or `memory_viewer` without mutating `run_dir`."""
  existing = find_session_hlo_proto_files(run_dir, xspace_paths)
  in_session_dir = False
  if existing and xspace_paths:
    session_dir = os.path.realpath(pathlib.Path(xspace_paths[0]).parent)
    in_session_dir = all(
        os.path.realpath(path.parent) == session_dir for path in existing
    )

  if bypass_cache or not in_session_dir:
    try:
      with _locked_hlo_proto_cache(
          run_dir,
          xspace_paths,
          force_refresh=bypass_cache,
          existing_hlo_files=existing,
      ) as cached:
        if cached is not None:
          if bypass_cache:
            fetch_params["use_saved_result"] = "0"
            _remove_op_stats_files(cached.cache_dir)
          else:
            fetch_params["use_saved_result"] = "1"
          data, content_type = convert.xspace_to_tool_data(
              xspace_paths=list(cached.xspace_paths),
              tool=tb_tool,
              params=fetch_params,
          )
          return content_type, data
    except HloProtoCacheError as err:
      logging.warning("%s", err)

  # Keep direct reads and cache-failure fallbacks read-only so C++
  # ClearCacheFiles() never runs on run_dir.
  fetch_params["use_saved_result"] = "1"
  data, content_type = convert.xspace_to_tool_data(
      xspace_paths=list(xspace_paths), tool=tb_tool, params=fetch_params
  )
  return content_type, data


def get_client() -> LocalXprofClient:
  """Gets the global singleton instance of LocalXprofClient.

  Returns:
    A LocalXprofClient instance.
  """
  global _INSTANCE
  if _INSTANCE is None:
    _INSTANCE = XprofAnalysisClient()
  return _INSTANCE


def set_client(client: LocalXprofClient):
  """Sets the global singleton instance of LocalXprofClient.

  Args:
    client: A LocalXprofClient instance.
  """
  global _INSTANCE
  _INSTANCE = client


# Compatibility aliases for older test imports.
CachedXprofClient = LocalXprofClient
XprofAnalysisClient = LocalXprofClient
set_client_override = set_client
