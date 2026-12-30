"""Tool to analyze LLO from XProf xspace."""

import collections
from collections.abc import Mapping, Sequence
import json
import logging
import os
import tempfile
from typing import Any, Literal

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.convert import _pywrap_profiler_plugin

_LLO_DATA_ABSENT_ERROR = (
    "Failed to analyze LLO from xspace (LLO trace data is not available in"
    " this session)."
)

# Rows kept per table when `detail` is "summary".
_DEFAULT_LIMIT = 20

# Per-instruction maps that `detail="summary"` replaces with
# `top_source_lines`.
_SUMMARY_OMITTED_FIELDS = ("source_map", "source_map_by_kernel")

_SUMMARY_NOTE = (
    "Summary view: modules, opcode histograms and source lines are sorted by"
    " count and cut to `limit` rows; the per-instruction `source_map` and"
    " `source_map_by_kernel` maps are left out. Pass --detail=full for the"
    " complete analysis, or --limit=0 to keep all summary rows."
)


@decorators.cached(expire=86400)
def _get_full_llo_analysis(
    session_id: str,
    host: str = "",
    kernel: str = "",
    bypass_cache: bool = False,
) -> str:
  """Fetches xspace and runs the complete LLO analysis.

  Args:
      session_id: The unique XProf session ID or xplane file path.
      host: The host to get the xspace for.
      kernel: Optional kernel name filter (e.g. 'mm.1' or 'custom-call').
      bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
      A JSON-formatted string containing all LLO analysis details.

  Raises:
      ValueError: If an invalid host is specified.
      RuntimeError: If fetching or analyzing LLO data fails.
  """
  session_id = str(session_id)
  client = xprof_client.get_client()
  try:
    if not _pywrap_profiler_plugin.built_with_embedded():
      return json.dumps(
          dict(
              status="UNAVAILABLE",
              reason="LLO_ANALYSIS_UNSUPPORTED_IN_OSS",
              message=(
                  "LLO analysis is not supported in this standard OSS build"
                  " (requires a TPU profiler binary with embedded LLO analysis"
                  " support)."
              ),
          ),
          indent=2,
      )

    session_str = str(session_id)
    if (
        os.path.exists(session_str)
        or session_str.startswith(("/", ".", "\\"))
        or session_str.endswith((".xplane.pb", ".xspace.pb"))
    ):
      target_file = session_str
      if os.path.isdir(target_file):
        for root, _, files in os.walk(target_file):
          for f in files:
            if f.endswith((".xplane.pb", ".xspace.pb")):
              target_file = os.path.join(root, f)
              break
          if target_file != session_str:
            break
      analysis = _pywrap_profiler_plugin.analyze_llo(target_file, kernel=kernel)
      if not analysis.get("success", False):
        return json.dumps(
            decorators.llo_data_absent_response(_LLO_DATA_ABSENT_ERROR),
            indent=2,
        )
      return json.dumps(analysis, indent=2)

    hosts = client.get_hosts(session_id, with_metadata=False)
    available_hosts = hosts if hosts else []

    if not host:
      if available_hosts:
        host = available_hosts[0]
      else:
        host = ""
    elif host not in available_hosts:
      raise ValueError(
          f"Invalid host: '{host}'. Available hosts: {available_hosts}"
      )

    serialized_xspace = client.get_serialized_xspace(
        session_id, host, bypass_cache=bypass_cache
    )

    with tempfile.NamedTemporaryFile() as temp_file:
      temp_file.write(serialized_xspace)
      temp_file.flush()

      analysis = _pywrap_profiler_plugin.analyze_llo(
          temp_file.name, kernel=kernel
      )

      if not analysis.get("success", False):
        return json.dumps(
            decorators.llo_data_absent_response(_LLO_DATA_ABSENT_ERROR),
            indent=2,
        )

      return json.dumps(analysis, indent=2)

  except (FileNotFoundError, ValueError):
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception(
        "Error fetching/analyzing LLO data for session %s", session_id
    )
    raise RuntimeError(f"Error analyzing LLO data: {e}") from e


def _top_counts(counts: Mapping[str, float], limit: int) -> dict[str, float]:
  """Returns the entries of a name-to-count map with the largest counts.

  Args:
    counts: Map from a name, such as an opcode, to its count.
    limit: Number of entries to keep. 0 keeps all entries.
  """
  ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
  return dict(ordered[:limit] if limit else ordered)


def _top_source_lines(
    source_map: Mapping[str, str], limit: int
) -> tuple[list[dict[str, Any]], int]:
  """Counts instructions per source location, largest count first.

  Args:
    source_map: Map from an instruction ID to its `file:line` source location.
    limit: Number of locations to keep. 0 keeps all locations.

  Returns:
    Rows with `location` and `instructions` keys, and the number of distinct
    source locations before the cut.
  """
  counts = collections.Counter(source_map.values())
  rows = [
      {"location": location, "instructions": count}
      for location, count in counts.most_common(limit or None)
  ]
  return rows, len(counts)


def _summarize_module(module: Mapping[str, Any], limit: int) -> dict[str, Any]:
  """Returns one module of the analysis with its tables cut to `limit` rows.

  Args:
    module: One entry of the `modules` list of the full analysis.
    limit: Rows kept per table. 0 keeps all rows.

  Returns:
    The module without `source_map`, with a sorted `opcode_histogram`, the
    `top_source_lines` rows and `source_lines_total`, the number of distinct
    source locations before the cut.
  """
  summary = {
      key: value
      for key, value in module.items()
      if key not in ("source_map", "opcode_histogram")
  }
  summary["opcode_histogram"] = _top_counts(
      module.get("opcode_histogram") or {}, limit
  )
  source_lines, source_lines_total = _top_source_lines(
      module.get("source_map") or {}, limit
  )
  summary["top_source_lines"] = source_lines
  summary["source_lines_total"] = source_lines_total
  return summary


def _summarize_analysis(
    analysis: Mapping[str, Any], limit: int
) -> dict[str, Any]:
  """Returns the summary view of a successful full LLO analysis.

  Args:
    analysis: The parsed result of `_get_full_llo_analysis`.
    limit: Rows kept per table. 0 keeps all rows.

  Returns:
    The analysis with modules sorted by `total_instructions`, every table cut
    to `limit` rows, the per-instruction maps left out, `source_map_modules`
    (how many modules have a source map), and the standard truncation fields
    counted over modules.
  """
  modules: Sequence[Mapping[str, Any]] = sorted(
      analysis.get("modules") or [],
      key=lambda module: module.get("total_instructions", 0),
      reverse=True,
  )
  kept_modules = modules[:limit] if limit else modules
  summary_modules = [
      _summarize_module(module, limit) for module in kept_modules
  ]
  histogram = analysis.get("opcode_histogram") or {}

  summary = {
      key: value
      for key, value in analysis.items()
      if key not in (*_SUMMARY_OMITTED_FIELDS, "modules", "opcode_histogram")
  }
  summary["opcode_histogram"] = _top_counts(histogram, limit)
  summary["modules"] = summary_modules
  # Only modules with a source map have `top_source_lines` rows. Say how many
  # so that a reader does not take the rows as full coverage.
  with_source_map = sum(1 for module in modules if module.get("source_map"))
  summary["source_map_modules"] = f"{with_source_map} of {len(modules)}"
  truncated = (
      len(kept_modules) < len(modules)
      or len(summary["opcode_histogram"]) < len(histogram)
      or any(
          len(module.get("opcode_histogram") or {}) > limit > 0
          for module in kept_modules
      )
      or any(
          module["source_lines_total"] > len(module["top_source_lines"])
          for module in summary_modules
      )
  )
  summary.update(
      decorators.build_truncation_fields(
          total_records=len(modules),
          returned_records=len(kept_modules),
          truncated=truncated,
      )
  )
  summary["detail"] = "summary"
  summary["note"] = _SUMMARY_NOTE
  return summary


def get_llo_analysis(
    session_id: str,
    host: str = "",
    kernel: str = "",
    bypass_cache: bool = False,
    limit: int = _DEFAULT_LIMIT,
    detail: Literal["summary", "full"] = "summary",
) -> str:
  """Fetches xspace and runs LLO analysis.

  Args:
      session_id: The unique XProf session ID or xplane file path.
      host: The host to get the xspace for.
      kernel: Optional kernel name filter (e.g. 'mm.1' or 'custom-call').
      bypass_cache: Whether to bypass cache and recompute metrics.
      limit: Rows kept per table in the summary view: modules, opcode histogram
        entries, and source lines per module. 0 keeps all rows. Not used when
        `detail` is "full".
      detail: "summary" sorts modules, opcode histograms and source lines by
        count, cuts each to `limit` rows, and replaces the per-instruction
        `source_map` and `source_map_by_kernel` maps with per-module
        `top_source_lines`. "full" returns the complete analysis.

  Returns:
      A JSON-formatted string containing LLO analysis details. A summary has
      `detail`, `note`, and the truncation fields `truncated` (True if any
      table was cut), `total_records` and `returned_records` (both counted
      over modules). Error and UNAVAILABLE payloads are returned unchanged.

  Raises:
      ValueError: If an invalid host, a negative `limit`, or an unknown
        `detail` is specified.
      RuntimeError: If fetching or analyzing LLO data fails.
  """
  if detail not in ("summary", "full"):
    raise ValueError(f"detail must be 'summary' or 'full', got {detail!r}.")
  if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
    raise ValueError(f"limit must be a non-negative integer, got {limit!r}.")
  result = _get_full_llo_analysis(
      session_id, host=host, kernel=kernel, bypass_cache=bypass_cache
  )
  if detail == "full":
    return result
  try:
    analysis = json.loads(result)
  except json.JSONDecodeError:
    return result
  if not isinstance(analysis, dict) or not analysis.get("success"):
    return result
  return json.dumps(_summarize_analysis(analysis, limit), indent=2)
