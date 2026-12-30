"""Tool to label the idle gaps between device program runs by host activity.

The tool reads the XSpace files of a session and runs the gap labels of
internal/gap_labels.py on them.
"""

from collections.abc import Iterator, Sequence
import json
import os
import pathlib
from typing import Any

from google.protobuf import message

from xprof.cli.internal import decorators
from xprof.cli.internal import gap_labels
from xprof.cli.internal import gap_labels_xspace
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import xplane_proto
from xprof.cli.internal.oss import xprof_client
_REMOTE_FETCH_ERRORS = (OSError, ValueError)

# The per_core rows that get_idle_gaps keeps without per_core_limit.
_PER_CORE_ROWS = 8


def _local_trace_paths(trace: pathlib.Path, host: str) -> list[str]:
  """The local trace files of `trace` (a file or directory), by `host`."""
  if trace.is_file() and (
      not host
      or host in (
          trace_selection.trace_stem(trace),
          trace_selection.trace_host_name(trace),
      )
  ):
    return [str(trace)]
  return list(
      xprof_client.get_client().select_paths(str(trace), host=host or None)
  )


def _file_names(paths: Sequence[str]) -> list[str]:
  """A distinct file name for each trace path, in order.

  The name is the base name. When two paths have the same base name (for
  example rank0/host.xplane.pb and rank1/host.xplane.pb), each name is the
  path relative to the directory the paths have in common, as in
  trace_selection.trace_labels.

  Args:
    paths: Paths to trace files.

  Returns:
    One name per path.
  """
  names = [os.path.basename(path) for path in paths]
  if len(set(names)) == len(names):
    return names
  root = os.path.commonpath(paths)
  return [os.path.relpath(path, root) for path in paths]


def _read_session(
    session_id: str, host: str, bypass_cache: bool = False
) -> Iterator[tuple[str, bytes]]:
  """Reads the serialized XSpace of each trace file of a session, one by one.

  A local session (an existing path, or a session that the client serves
  from local files) is read file by file, so the hosts of a multi-host run
  stay apart. Any other session is fetched from the profile server host by
  host: the server gives only its first host when the host is empty.

  Args:
    session_id: The session ID, or a local trace file or directory (`~` is
      expanded).
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether the server fetch bypasses the client cache.

  Yields:
    (name, serialized XSpace) of each trace file or host, sorted by path or
    host. A local name is the file name (_file_names). A remote name is the
    host name itself, so two hosts never share a name and the gap labels
    report the real host.
  """
  trace = pathlib.Path(session_id).expanduser()
  client = xprof_client.get_client()
  if trace.exists() or client.is_local_session(session_id):
    local = trace if trace.exists() else pathlib.Path(session_id)
    paths = sorted(_local_trace_paths(local, host))
    for path, name in zip(paths, _file_names(paths), strict=True):
      with open(path, "rb") as f:
        yield name, f.read()
    return
  hosts = [host] if host else sorted(client.get_hosts(session_id) or []) or [""]
  # The gap labels read no HLO, so the fetch keeps the client default (no
  # HLO in the XSpace).
  for h in hosts:
    yield h or "session.xplane.pb", client.get_serialized_xspace(
        session_id, host=h, bypass_cache=bypass_cache
    )


class InvalidTraceError(ValueError):
  """A trace file of the session is not a valid XSpace."""


def load_traces(
    session_id: str, host: str = "", bypass_cache: bool = False
) -> list[tuple[str, Any]]:
  """Parses the XSpace files of a session and drops too-long events.

  Args:
    session_id: The session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether a server fetch bypasses the client cache.

  Returns:
    (name, XSpace) of each selected trace file or host, in the order of
    _read_session. Reading stops at the first file that is not valid.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
    InvalidTraceError: If a trace file is not a valid XSpace.
  """
  xspace_class = xplane_proto.xspace_class()
  traces = []
  for name, data in _read_session(str(session_id), host, bypass_cache):
    try:
      xspace = xspace_class.FromString(data)
    except message.DecodeError as e:
      raise InvalidTraceError(f"{name} is not a valid XSpace: {e}") from e
    gap_labels_xspace.drop_suspect_events(xspace)
    traces.append((name, xspace))
  return traces


def _error_result(null_reason: str, note: str) -> dict[str, Any]:
  """The result of a session that could not be read, with the error."""
  result = gap_labels.unavailable_result(null_reason)
  result["note"] = note
  result["status"] = "ERROR"
  return result


@decorators.cached(expire=86400)
def _idle_gaps_json(
    session_id: str, host: str = "", bypass_cache: bool = False
) -> str:
  """The gap labels of every core of a session, as a JSON string.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether to bypass the cache and recompute.

  Returns:
    The result of get_idle_gaps with every per_core row.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
  """
  xplane_proto.xspace_class()  # An install error, not a session error.
  try:
    traces = load_traces(session_id, host, bypass_cache)
  except InvalidTraceError as e:
    result = _error_result("invalid_trace_file", f"{e}")
  except _REMOTE_FETCH_ERRORS as e:
    result = _error_result(
        "session_fetch_failed", f"Could not read the session: {e}"
    )
  else:
    result = gap_labels.compute_idle_gaps(traces)
  result["session_id"] = str(session_id)
  return json.dumps(result, indent=2)


def cap_per_core(result: dict[str, Any], per_core_limit: int) -> dict[str, Any]:
  """`result` with at most `per_core_limit` per_core rows.

  The kept rows are the cores with the most inter_program_gap_ms (ties: the
  earlier core), in the order of `result`. The other fields do not change.
  core_count (the number of cores) and per_core_truncated (whether rows are
  left out) follow per_core.

  Args:
    result: A get_idle_gaps result with every per_core row.
    per_core_limit: The number of per_core rows to keep, or 0 for all.

  Returns:
    A new result with the kept rows, core_count and per_core_truncated.
  """
  per_core = result["per_core"]
  kept = set(per_core)
  if 0 < per_core_limit < len(per_core):
    ranked = sorted(
        per_core, key=lambda core: -per_core[core]["inter_program_gap_ms"]
    )
    kept = set(ranked[:per_core_limit])
  out = {}
  for key, value in result.items():
    if key != "per_core":
      out[key] = value
      continue
    out["per_core"] = {k: v for k, v in per_core.items() if k in kept}
    out["core_count"] = len(per_core)
    out["per_core_truncated"] = len(kept) < len(per_core)
  return out


def get_idle_gaps(
    session_id: str,
    host: str = "",
    bypass_cache: bool = False,
    per_core_limit: int = _PER_CORE_ROWS,
) -> str:
  """Labels the idle gaps between device program runs by host activity.

  On every device core, finds the idle gaps between two program runs inside
  the iterations (full training steps, else main-program periods): on a TPU
  between two 'XLA Modules' runs, on a GPU between kernels of two launches.
  Each gap of at least 5 us is split by what the host thread that launched the
  next run did: `launch_call` (the call and 15 us after it), `queued_wait`
  (the rest after it), `runtime` (a device runtime event), `host_op` (another
  host event), `untraced` (no event), or `unattributed` (no launch call in the
  trace). A gap is a `sync_drain` when a host call that waits for the device
  spans the point 5 us after the gap start, else `starved`. Idle time of at
  least 5 us inside one
  run is `device_internal_ms`, not a host gap.

  `per_core` keeps the `per_core_limit` cores with the most idle gap time
  (8 by default, 0 for all), in core order. The totals and `top_groups`
  always count every core.

  Args:
    session_id: The XProf session ID, or a local trace file or directory.
    host: Optional host name or file stem that selects one trace file.
    bypass_cache: Whether to bypass the cache and recompute.
    per_core_limit: The number of `per_core` rows, or 0 for all cores.

  Returns:
    A JSON string with `available`, `missing_events`, `null_reason`,
    `per_core`, `core_count`, `per_core_truncated`, `thresholds_us`,
    `top_groups` and `totals` (all times in ms). `core_count` is the number
    of cores, and `per_core_truncated` tells whether `per_core` leaves cores
    out. When a trace file is not a valid XSpace, `null_reason` is
    `invalid_trace_file`. When the session cannot be read, it is
    `session_fetch_failed`. In both cases `note` gives the error and `status`
    is `ERROR`, so the cache does not keep the result.

  Raises:
    FileNotFoundError: If the XSpace descriptor set is not installed.
    ValueError: If `per_core_limit` is negative.
  """
  if per_core_limit < 0:
    raise ValueError(
        f"per_core_limit must be 0 (all cores) or more, not {per_core_limit}"
    )
  result = json.loads(
      _idle_gaps_json(session_id, host=host, bypass_cache=bypass_cache)
  )
  return json.dumps(cap_per_core(result, per_core_limit), indent=2)
