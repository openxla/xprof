"""Tool to fetch kernel performance statistics in every build."""

import json
import sys
from typing import Any, Literal
import warnings

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import kernel_stats_tools

# The `device_to_use` value that aggregates every device on every host.
ALL_DEVICES = kernel_stats_tools.ALL_DEVICES

# Fields of a summary row that hold the complete HLO instruction text, and the
# number of characters that a summary keeps. The instruction name is also in
# `short_name`, `canonical_name` and `hlo_op_name`, which are not cut.
_SUMMARY_MAX_CHARS = {"kernel_name": 64, "raw_name": 64}

# Fields of a summary row that are left out when they are empty or False.
_SUMMARY_OPTIONAL_FIELDS = frozenset({"is_intra_kernel_region"})


def compute_kernel_stats(
    source: Any = None,
    session_id: str | None = None,
    *,
    kernel_name: str | None = None,
    limit: int = 10,
    output_format: Literal["json", "markdown", "dict"] = "json",
    include_summary: bool = False,
    device_to_use: str | None = None,
    trace_matchers: tuple[str, ...] | None = None,
    include_intra_kernel_regions: bool = False,
    bypass_cache: bool = False,
) -> Any:
  """Unconditional real-time evaluation without caching or rate limiting.

  Supports polymorphic inputs: XProf session IDs (str), local file/directory
  paths, serialized XSpace bytes, in-memory ProfileData/XSpace objects, or
  pre-computed statistical records.

  Args:
      source: XProf session ID, local file/directory path, serialized XSpace
        bytes, in-memory ProfileData/XSpace object, or pre-computed records.
      session_id: Alias for source representing an XProf session ID or path.
      kernel_name: Optional specific tf_op_name / kernel name to filter by.
      limit: Number of top kernels to return when kernel_name is not provided.
      output_format: Output format - 'json' (JSON string) or 'markdown'
        (markdown table string). 'dict' is deprecated and will be removed: it
        returns the parsed 'json' output.
      include_summary: If True, computes ground-truth timing via Disjoint
        Interval Union alongside per-kernel records.
      device_to_use: Device to aggregate. None (default) picks the first
        accelerator chip in the profile, TPU before GPU and then by index (e.g.
        "/device:GPU:0" on a GPU profile). Pass a device such as "TPU:1" or
        "GPU:3" to select it, or "all" to sum every device.
      trace_matchers: Optional tuple of event name matchers for filtering.
      include_intra_kernel_regions: If True, also emits events from TPU lines
        holding regions *inside* a kernel ("LLO Ops", "Pallas Primitives",
        "<unit> Instructions"). Excluded by default because they overlap the
        kernel that contains them.
      bypass_cache: Whether to bypass cache.

  Returns:
      A JSON or markdown string containing kernel statistics, or the parsed
      JSON for the deprecated 'dict' format.

  Raises:
      ValueError: If neither source nor session_id is provided.
  """
  source = source or session_id
  if source is None:
    raise ValueError("Must provide either 'source' or 'session_id'.")
  if isinstance(source, (int, float)):
    source = str(source)
  legacy_dict = output_format == "dict"
  if legacy_dict:
    warnings.warn(
        "output_format='dict' is deprecated; use 'json' and json.loads().",
        DeprecationWarning,
        stacklevel=2,
    )
  engine_format: Literal["json", "markdown"] = (
      "markdown" if output_format == "markdown" else "json"
  )
  result = kernel_stats_tools.get_kernel_stats(
      source,
      kernel_name=kernel_name,
      limit=limit,
      output_format=engine_format,
      include_summary=include_summary,
      device_to_use=device_to_use,
      trace_matchers=trace_matchers,
      include_intra_kernel_regions=include_intra_kernel_regions,
      bypass_cache=bypass_cache,
  )
  return json.loads(result) if legacy_dict else result


@decorators.cached(expire=86400)
def _get_full_kernel_stats(
    source: Any = None,
    session_id: str | None = None,
    *,
    kernel_name: str | None = None,
    limit: int = 10,
    output_format: Literal["json", "markdown"] = "json",
    include_summary: bool = False,
    device_to_use: str | None = None,
    trace_matchers: tuple[str, ...] | None = None,
    include_intra_kernel_regions: bool = False,
    bypass_cache: bool = False,
) -> Any:
  """Returns the complete result of `get_kernel_stats` (`detail="full"`).

  Supports polymorphic inputs: XProf session IDs (str), local file/directory
  paths, serialized XSpace bytes, in-memory ProfileData/XSpace objects, or
  pre-computed statistical records.

  Args:
      source: XProf session ID, local file/directory path, serialized XSpace
        bytes, in-memory ProfileData/XSpace object, or pre-computed records.
      session_id: Alias for source representing an XProf session ID or path.
      kernel_name: Optional specific tf_op_name / kernel name to filter by.
      limit: Number of top kernels to return when kernel_name is not provided.
      output_format: Output format - 'json' (JSON string) or 'markdown'
        (markdown table string).
      include_summary: If True, computes ground-truth timing via Disjoint
        Interval Union alongside per-kernel records.
      device_to_use: Device to aggregate. None (default) picks the first
        accelerator chip in the profile, TPU before GPU and then by index (e.g.
        "/device:GPU:0" on a GPU profile). Pass a device such as "TPU:1" or
        "GPU:3" to select it, or "all" to sum every device.
      trace_matchers: Optional tuple of event name matchers for filtering.
      include_intra_kernel_regions: If True, also emits events from TPU lines
        holding regions *inside* a kernel ("LLO Ops", "Pallas Primitives",
        "<unit> Instructions"). Excluded by default because they overlap the
        kernel that contains them.
      bypass_cache: Whether to bypass cache.

  Returns:
      A JSON or markdown string containing kernel statistics.

  Raises:
      ValueError: If neither source nor session_id is provided.
  """
  source = source or session_id
  if source is None:
    raise ValueError("Must provide either 'source' or 'session_id'.")
  if isinstance(source, (int, float)):
    source = str(source)
  return compute_kernel_stats(
      source,
      kernel_name=kernel_name,
      limit=limit,
      output_format=output_format,
      include_summary=include_summary,
      device_to_use=device_to_use,
      trace_matchers=trace_matchers,
      include_intra_kernel_regions=include_intra_kernel_regions,
      bypass_cache=bypass_cache,
  )


def _summarize_records(records: list[Any]) -> tuple[list[Any], bool]:
  """Returns the compact form of kernel rows.

  Args:
    records: The complete kernel rows.

  Returns:
    The compact rows, and whether a name was cut.
  """
  compact: list[Any] = []
  was_cut = False
  for record in records:
    if not isinstance(record, dict):
      compact.append(record)
      continue
    compact.append(
        decorators.compact_record(
            record,
            optional_fields=_SUMMARY_OPTIONAL_FIELDS,
            max_chars=_SUMMARY_MAX_CHARS,
        )
    )
    was_cut = was_cut or any(
        len(str(record.get(field, ""))) > max_chars
        for field, max_chars in _SUMMARY_MAX_CHARS.items()
    )
  return compact, was_cut


def get_kernel_stats(
    source: Any = None,
    session_id: str | None = None,
    *,
    kernel_name: str | None = None,
    limit: int = 10,
    output_format: Literal["json", "markdown"] = "json",
    include_summary: bool = False,
    device_to_use: str | None = None,
    trace_matchers: tuple[str, ...] | None = None,
    include_intra_kernel_regions: bool = False,
    bypass_cache: bool = False,
    detail: decorators.Detail = "summary",
) -> Any:
  """Fetches performance metrics for operations from XProf or local traces.

  Supports polymorphic inputs: XProf session IDs (str), local file/directory
  paths, serialized XSpace bytes, in-memory ProfileData/XSpace objects, or
  pre-computed statistical records.

  Args:
      source: XProf session ID, local file/directory path, serialized XSpace
        bytes, in-memory ProfileData/XSpace object, or pre-computed records.
      session_id: Alias for source representing an XProf session ID or path.
      kernel_name: Optional specific tf_op_name / kernel name to filter by.
      limit: Number of top kernels to return when kernel_name is not provided. 0
        returns all kernels.
      output_format: Output format - 'json' (JSON string) or 'markdown'
        (markdown table string).
      include_summary: If True, computes ground-truth timing via Disjoint
        Interval Union alongside per-kernel records.
      device_to_use: Device to aggregate. None (default) picks the first
        accelerator chip in the profile, TPU before GPU and then by index (e.g.
        "/device:GPU:0" on a GPU profile). Pass a device such as "TPU:1" or
        "GPU:3" to select it, or "all" to sum every device.
      trace_matchers: Optional tuple of event name matchers for filtering.
      include_intra_kernel_regions: If True, also emits events from TPU lines
        holding regions *inside* a kernel ("LLO Ops", "Pallas Primitives",
        "<unit> Instructions"). Excluded by default because they overlap the
        kernel that contains them.
      bypass_cache: Whether to bypass cache.
      detail: "summary" (the default) returns the same JSON rows in compact
        form: `kernel_name` and `raw_name` (the complete HLO instruction text)
          are cut to 64 characters, and `is_intra_kernel_region` is left out
          when False. The instruction name stays complete in `short_name`,
          `canonical_name` and `hlo_op_name`. "full" returns the complete rows.
          Markdown output does not change.

  Returns:
      A JSON or markdown string containing kernel statistics. With
      `include_summary`, a JSON summary also has `detail` and a `note`, and
      `unbounded` set to True when `limit` is 0 and `kernel_name` is not
      set.

  Raises:
      ValueError: If neither source nor session_id is provided, or if `detail`
        is unknown.
  """
  decorators.check_detail(detail)
  result = _get_full_kernel_stats(
      source,
      session_id,
      kernel_name=kernel_name,
      limit=limit,
      output_format=output_format,
      include_summary=include_summary,
      device_to_use=device_to_use,
      trace_matchers=trace_matchers,
      include_intra_kernel_regions=include_intra_kernel_regions,
      bypass_cache=bypass_cache,
  )
  if detail == decorators.DETAIL_FULL or output_format != "json":
    return result
  try:
    payload = json.loads(result)
  except (TypeError, json.JSONDecodeError):
    return result
  if isinstance(payload, list):
    records, was_cut = _summarize_records(payload)
    if was_cut:
      # The JSON result is a plain list, so report the cut on stderr, like
      # the `xprof-note: truncated` line.
      sys.stderr.write(
          "xprof-note: kernel_name and raw_name are cut to 64 characters;"
          " pass --detail=full for the complete HLO instruction text.\n"
      )
    return json.dumps(records, indent=2)
  if isinstance(payload, dict) and isinstance(
      payload.get("kernel_records"), list
  ):
    payload["kernel_records"], _ = _summarize_records(payload["kernel_records"])
    payload["detail"] = detail
    payload["note"] = decorators.SUMMARY_NOTE
    if limit <= 0 and not kernel_name:
      decorators.mark_unbounded(payload, "--limit")
    return json.dumps(payload, indent=2)
  return result
