"""Tool to calculate TPU hardware kernel compute utilization in OSS."""

import json
import pathlib
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal import kernel_utilization_utils
from xprof.cli.internal.oss import kernel_stats_tools
from xprof.cli.internal.oss import xprof_client
from xprof.convert import raw_to_tool_data as convert


def _load_local_trace_files(session_id: str) -> tuple[list[bytes], list[str]]:
  """Reads local .xplane.pb / .xspace.pb bytes once for Mode 2."""
  file_path = pathlib.Path(session_id)
  if not file_path.exists():
    raise FileNotFoundError(f"Path does not exist: {session_id!r}")

  if file_path.is_dir():
    all_files = sorted(
        set(
            [str(p) for p in file_path.glob("**/*.xplane.pb")]
            + [str(p) for p in file_path.glob("**/*.xspace.pb")]
        )
    )
    if not all_files:
      raise FileNotFoundError(
          "No .xplane.pb or .xspace.pb files found in directory:"
          f" {session_id!r}"
      )
    file_bytes_list = []
    for p in all_files:
      with open(p, "rb") as f:
        file_bytes_list.append(f.read())
    return file_bytes_list, all_files

  with open(session_id, "rb") as f:
    return [f.read()], [session_id]


@decorators.cached(expire=86400)
def get_kernel_utilization(
    session_id: str,
    *,
    kernel_name: str | None = None,
    duration_us: float | None = None,
    force_duration: bool = False,
    host: str = "",
    device: int | None = None,
    output_format: str = "json",
    raw_bytes: bytes | None = None,
    bypass_cache: bool = False,
) -> str | dict[str, Any]:
  """Calculates hardware compute utilization from performance counters in OSS.

  Args:
    session_id: The XProf session ID, run name, directory, or file path.
    kernel_name: Optional filter for a specific kernel name.
    duration_us: Optional benchmark duration override in microseconds.
    force_duration: Whether to force duration_us override over hardware cycle
      counters.
    host: Host filter.
    device: The 0-based device ID filter. None reads every chip, and the
      kernel_stats fallback then reads the first chip.
    output_format: "json" (default) or "dict".
    raw_bytes: Optional raw XSpace protobuf bytes.
    bypass_cache: Whether to bypass cache.

  Returns:
    A JSON string or Python dict containing structured utilization metrics.

  Raises:
    ValueError: If neither session_id nor raw_bytes is provided.
    FileNotFoundError: If no utilization data is found for the session.
    RuntimeError: If computing or fetching utilization fails, or if any kernel
      duration remains 0.0 after fallback.
  """
  del host
  if not session_id and raw_bytes is None:
    raise ValueError("session_id or raw_bytes must be provided.")

  loaded_files: tuple[list[bytes], list[str]] | None = None
  if raw_bytes is None and (
      session_id.startswith("/") or session_id.startswith("./")
  ):
    loaded_files = _load_local_trace_files(session_id)

  parsed = kernel_utilization_utils.compute_kernel_utilization(
      session_id,
      kernel_name=kernel_name,
      duration_us=duration_us,
      force_duration=force_duration,
      device=device,
      raw_bytes=raw_bytes,
      bypass_cache=bypass_cache,
      loaded_files=loaded_files,
      file_error_label=session_id,
      convert_fn=convert.xspace_to_tools_data_from_byte_string,
      get_client_fn=xprof_client.get_client,
      get_kernel_stats_fn=kernel_stats_tools.get_kernel_stats,
  )
  if output_format == "dict":
    return parsed
  return json.dumps(parsed, indent=2)
