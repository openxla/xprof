"""Tool to split each iteration window of a device core into exclusive parts."""

from collections.abc import Sequence
import json
import pathlib
from typing import Any, TypeAlias

from xprof.cli.internal import decorators
from xprof.cli.internal import time_breakdown
from xprof.cli.internal import trace_selection
from xprof.cli.internal.oss import hlo_tools
from xprof.cli.internal.oss import xplane_tools
from xprof.cli.internal.oss import xprof_client

_NO_HLO_NOTE = (
    "No HLO protos were found, so GPU kernels are not mapped to HLO opcodes."
    " Collectives are then found from kernel names only."
)


# (host label, raw planes, embedded HLO proto blobs) of one trace file.
_TraceFile: TypeAlias = tuple[
    str, list[time_breakdown.RawPlane], list[tuple[str, bytes]]
]
# HLO protos and the program id of each (None when unknown).
_HloProtos: TypeAlias = tuple[list[Any], list[int | None]]


def _planes_of_file(
    path: str,
) -> tuple[list[time_breakdown.RawPlane], list[tuple[str, bytes]]]:
  """Reads the planes of one local trace file (no embedded HLO protos)."""
  planes = time_breakdown.raw_planes_from_profile_data(
      xplane_tools.iter_planes(path)
  )
  return planes, []


def _session_files(
    session_id: str, host: str, bypass_cache: bool
) -> list[_TraceFile]:
  """Reads the planes of a session from its trace files."""
  del host, bypass_cache
  planes = time_breakdown.raw_planes_from_profile_data(
      xplane_tools.iter_planes(session_id)
  )
  return [("", planes, [])]


def _hlo_protos(
    session_id: str,
    paths: Sequence[str],
    blobs: Sequence[tuple[str, bytes]],
) -> _HloProtos:
  """The HLO protos of a session (empty if none can be read)."""
  del paths, blobs
  try:
    info = hlo_tools.fetch_debug_info(session_id)
  except (OSError, ValueError, RuntimeError):
    return [], []
  return list(info.hlo_proto), list(info.program_id)


def _read_hosts(
    session_id: str, host: str, bypass_cache: bool
) -> tuple[list[_TraceFile], list[str]]:
  """Reads the raw planes of each trace file (host) of a session.

  Args:
    session_id: The XProf session ID, a local trace file or directory, or a run
      name under the local logdir.
    host: Optional host. For local traces it selects one trace file, by file
      stem or `get_hosts` name.
    bypass_cache: Whether to bypass the cache when fetching from the server.

  Returns:
    The trace files read, and their local paths (empty for a server session).
    The host label is the trace file stem for local sessions with several
    files, the host name for server sessions with several hosts, else empty.
  """
  client = xprof_client.get_client()
  trace = pathlib.Path(str(session_id)).expanduser()
  exists = trace.exists()
  if not exists and not client.is_local_session(str(session_id)):
    return _session_files(session_id, host, bypass_cache), []
  if (
      exists
      and trace.is_file()
      and (
          not host
          or host in (
              trace_selection.trace_stem(trace),
              trace_selection.trace_host_name(trace),
          )
      )
  ):
    paths = [str(trace)]
  else:
    source = str(trace) if exists else str(session_id)
    paths = list(client.select_paths(source, host=host or None))
  labels = trace_selection.trace_labels(paths)
  files = []
  for label, path in zip(labels, paths):
    planes, blobs = _planes_of_file(path)
    files.append((label, planes, blobs))
  return files, paths


@decorators.cached(expire=86400)
def get_time_breakdown(
    session_id: str,
    *,
    host: str = "",
    bypass_cache: bool = False,
) -> str:
  """Splits each iteration window of every device core into exclusive parts.

  Each window is split into five parts that add up to the window:

  - `compute_ms`: time of the core's compute ops (merged).
  - `exposed_collective_interval_ms`: collective time that no compute op
    covers. Collectives are synchronous collectives, every phase of an async
    collective, the start-to-done span of each paired async collective, and
    GPU kernels named `*nccl*`. In-flight async time that compute does not
    hide counts here.
  - `exposed_transfer_ms`: host-device transfer time (infeed, outfeed, send,
    recv, async copies to or from host memory, GPU host memory copies) that
    no compute or collective covers.
  - `idle_micro_ms` / `idle_macro_ms`: time with no op, split per idle gap at
    10 us.

  Windows are the core's full training steps, else all its steps, else the
  periods between consecutive starts of its main program (the XLA module with
  the largest total time). A TPU core is a TensorCore plane (`XLA Ops` line);
  a GPU core is a GPU device plane (its `Stream #*` lines). Container ops (a
  while loop that encloses its body) count in no part.

  Args:
    session_id: The XProf session ID or path to a local XPlane file/directory.
    host: Optional host. It selects the host fetched from an XProf server, or
      one trace file (by file stem or `get_hosts` name) of a local trace
      directory. Without it, every host or trace file is read; core keys are
      then `<host>/<plane>` when there are several.
    bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
    A JSON string with `status`, `session_id`, `micro_idle_threshold_us`,
    `per_core` (per core: `per_window_ms` mean parts and `window_ms`,
    `n_windows`, `window_kind`, `max_invariant_rel_error`) and `summary` (per
    part and `window_ms`: `mean`, `max`, `max_core` over cores;
    `idle_micro_share`, `max_invariant_rel_error`, `window_kinds`).
  """
  files, paths = _read_hosts(session_id, host, bypass_cache)
  notes = []
  table = None
  has_gpu = any(
      any(time_breakdown.is_gpu_plane(p.name) for p in planes)
      for _, planes, _ in files
  )
  if has_gpu:
    blobs = []
    for _, _, file_blobs in files:
      blobs.extend(file_blobs)
    protos, program_ids = _hlo_protos(session_id, paths, blobs)
    if not protos:
      notes.append(_NO_HLO_NOTE)
    table = time_breakdown.instruction_table(protos, program_ids)
  views = [
      (label, time_breakdown.device_planes(planes, table))
      for label, planes, _ in files
  ]
  result: dict[str, Any] = {"session_id": str(session_id)}
  if not any(planes for _, planes in views):
    result["status"] = "NO_DEVICE_PLANES"
    result["reason"] = (
        "No TPU TensorCore plane or GPU device plane was found in the capture."
    )
    return json.dumps(result, indent=2)
  result.update(time_breakdown.breakdown(views))
  result["status"] = "OK" if result["summary"] is not None else "NO_WINDOWS"
  if host:
    result["host"] = host
  if notes:
    result["notes"] = notes
  return json.dumps(result, indent=2)
