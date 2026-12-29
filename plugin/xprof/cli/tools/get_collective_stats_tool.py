"""Tool to split collective time into transfer and wait across ranks."""

import json
import logging
import pathlib

from typing import Any

from xprof.cli.internal import collective_skew
from xprof.cli.internal import collective_skew_xspace
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import hlo_tools
from xprof.cli.internal.oss import xprof_client

_NO_HLO_WARNING = "No HLO protos for session %s; collective bytes are null."


def _protos_and_program_ids(
    debug_info: Any,
) -> tuple[list[Any], list[int | None]]:
  """Returns the HLO protos of a debug info collection and their program ids.

  Args:
    debug_info: A `DebugInfoCollection` (or an object with its `hlo_proto` and
      `program_id` fields).

  Returns:
    (`xla.HloProto` messages, program id of each). The lists have the same
    length: a proto without a program id gets None.
  """
  hlo_protos = list(debug_info.hlo_proto)
  known_ids = list(debug_info.program_id)
  program_ids = [
      known_ids[i] if i < len(known_ids) else None
      for i in range(len(hlo_protos))
  ]
  return hlo_protos, program_ids


def _load_hlo_protos(session_id: str) -> tuple[list[Any], list[int | None]]:
  """Returns the session's HLO protos and their program ids.

  Args:
    session_id: The session ID or local trace path.

  Returns:
    (`xla.HloProto` messages, program id of each), both empty when the
    session has no HLO. Collective bytes and bandwidths are then null.
  """
  try:
    debug_info = hlo_tools.fetch_debug_info(session_id)
  except (FileNotFoundError, ValueError, OSError, RuntimeError):
    # The HLO is optional: without it the bytes are null with a reason.
    logging.warning(_NO_HLO_WARNING, session_id)
    return [], []
  return _protos_and_program_ids(debug_info)


@decorators.cached(expire=86400)
def get_collective_stats(
    session_id: str,
    bypass_cache: bool = False,
    limit: int = collective_skew.DEFAULT_ROW_LIMIT,
    filter: str | None = None,  # pylint: disable=redefined-builtin
) -> str:
  """Splits collective time into transfer and wait, per instruction and rank.

  Matches each collective instance across ranks (TPU TensorCores or GPUs, on
  every host of the session). The shortest rank duration of an instance is
  its transfer time; the rest of each rank's duration is wait for the latest
  rank. The rank that waits least is the straggler. A straggler is reported
  only when the per-window wait gap, after each rank's constant start offset
  is removed, is at least max(5% of the mean window, 1 ms).

  Windows are training steps that are full on every rank, else main-program
  runs, aligned by ordinal across ranks. An async collective is its
  start-to-done span; a GPU collective is its NCCL kernel.

  Args:
    session_id: The XProf session ID or path to a local trace file or directory.
      Every trace file (or host) of the session is read, each as its own host.
    bypass_cache: Whether to bypass the cache and recompute.
    limit: The most `collectives` rows to return, in `transfer_ms` order. 0
      returns every row.
    filter: Keeps `collectives` rows matching key:value (e.g. name:all-reduce.*)
      or key=value terms joined by &, before the limit. Keys are name
      (instruction name) and kind. A value with * or ? is a whole-text glob.
      This tool accepts the & subset of the shared filter grammar. It refuses |,
      !, and parentheses.

  Returns:
    A JSON string. With fewer than two ranks: `{"unavailable": reason}`.
    Otherwise: `collectives` (rows sorted by `transfer_ms`, each with
    `instruction_name`, `kind`, `point_to_point`, `instances`, `transfer_ms`,
    `transfer_ms_mean`, `mean_duration_ms`, `start_skew_ms` and `end_skew_ms`
    (`p50`, `max`), `avg_wait_ms`, `bytes`, `participants`, `algbw_gbps`,
    `busbw_transfer_gbps`, `busbw_mean_duration_gbps`), `rows_total` (the
    rows that match the filter), `truncated` (whether the limit cut some of
    them), `per_rank`
    (`total_wait_ms`, `times_arrived_first`, `times_arrived_last`,
    `instances`), `n_ranks`, `n_windows`, `window_kind`, `unmatched_events`,
    `top_by_start_skew`, `median_instance_start_skew_ms`, `straggler_rank`,
    `straggler_verdict`, `straggler_threshold_ms`, `wait_gap_per_window_ms`,
    `wait_gap_per_window_offset_corrected_ms`, `rank_offset_spread_ms`, on
    multi-host sessions `per_host_mean_total_wait_ms` and `straggler_host`,
    and `meta.null_reasons` for null fields. The summary fields read every
    row, so the limit and the filter do not change them.

  Raises:
    FileNotFoundError: If the session has no trace files.
    ValueError: If `limit` is negative or `filter` is not valid.
  """
  if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
    raise ValueError(
        f"Invalid value for --limit: {limit}. Provide 0 (every row) or a"
        " positive integer such as --limit=20."
    )
  terms = (
      collective_skew.parse_row_filter(str(filter))
      if filter is not None
      else []
  )
  session_id = str(session_id)
  client = xprof_client.get_client()
  trace = pathlib.Path(session_id).expanduser()
  if trace.exists():
    session_id = str(trace)
  # The local path reads its files directly, so only the cache decorator
  # reads `bypass_cache`.
  del bypass_cache
  # Only local sessions have trace paths to select.
  paths = sorted(client.select_paths(session_id))
  hlo_protos, program_ids = _load_hlo_protos(session_id)
  traces = collective_skew_xspace.load_traces(paths, hlo_protos, program_ids)
  result = collective_skew.analyze(traces, lambda: hlo_protos)
  return json.dumps(collective_skew.select_rows(result, limit, terms), indent=2)
