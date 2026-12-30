"""Tool to fetch top HLO operations from XProf sorted by different criteria.

This tool flattens the HLO operation profile tree and returns the top operations
sorted by Self Time, FLOPs, and Bytes Accessed.
"""

from collections.abc import Mapping, Sequence
import heapq
import json
import logging
import re
from typing import Any, Dict, Generator, Literal

from google.protobuf import json_format
from google.protobuf import message

from xprof.cli.internal import decorators
from xprof.cli.internal import hlo_shape_utils
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools import get_hlo_stats_tool
from xprof.protobuf import op_profile_pb2

DecodeError = message.DecodeError


_CUSTOM_CALL_TARGET_RE = re.compile(r'custom_call_target="([^"]+)"')

# Text of the XProf server error for a session that has no op profile.
_MISSING_OP_PROFILE_MESSAGE = "op_profile not found"

_NO_OP_PROFILE_FOUND_MESSAGE = (
    "No HLO op_profile found in trace. For JAX traces, ensure"
    " compilation is captured in the trace or pass"
    " XLA_FLAGS='--xla_dump_to=<path> --xla_dump_hlo_as_proto'."
)

# Canonical NOT_FOUND status code.
_NOT_FOUND_CODE = 5

# Keys of the three ranked lists in a top-ops payload.
_RANKED_LIST_KEYS = ("top_by_time", "top_by_flops", "top_by_bytes_accessed")

# In the summary view, a `stack_frame` keeps this many frames (lines) and at
# most this many characters.
_SUMMARY_STACK_FRAMES = 3
_SUMMARY_MAX_TEXT_CHARS = 512


def _is_not_found_error(error: BaseException) -> bool:
  """Returns True if `error` is an RPC NOT_FOUND or missing-op_profile error.

  Matches the server's missing-op_profile message and the RPC NOT_FOUND status
  code. Does not match `FileNotFoundError`, which indicates a nonexistent local
  trace path rather than a trace without op_profile data.

  Args:
    error: Exception raised while fetching op_profile data.
  """
  if _MISSING_OP_PROFILE_MESSAGE in str(error):
    return True
  if not decorators.is_rpc_exception(error):
    return False
  codes = [getattr(error, "application_error", None)]
  status = getattr(error, "util_status", None)
  for getter_name in ("CanonicalCode", "code_int"):
    getter = getattr(status, getter_name, None)
    if callable(getter):
      try:
        codes.append(getter())
      except (AttributeError, TypeError, ValueError):
        pass
  return _NOT_FOUND_CODE in codes


def _no_data_response(session_id: str, error: str) -> str:
  """Builds the NO_DATA JSON payload when neither source has op data."""
  return json.dumps(
      {
          "status": "NO_DATA",
          "message": f"No HLO op profile found for session {session_id!r}.",
          "error": error,
          "top_by_time": [],
          "top_by_flops": [],
          "top_by_bytes_accessed": [],
          "total_matched": 0,
          **decorators.build_truncation_fields(
              total_records=0,
              returned_records=0,
              total_field="total_self_time_ms_all_records",
              total_value=0.0,
          ),
      },
      indent=2,
  )


def _is_empty_result(result: Any) -> bool:
  """Returns True if a fetch result carries no op_profile payload."""
  return not result or (isinstance(result, tuple) and not result[-1])


def _top_ops_from_hlo_stats(
    session_id: str,
    *,
    limit: int,
    category_filter: str | None,
    op_name: str | None,
    bypass_cache: bool,
) -> str:
  """Builds the top-ops payload from hlo_stats when op_profile is unavailable.

  Args:
    session_id: The unique XProf session ID.
    limit: Number of top operations to return per list; 0 returns all.
    category_filter: Optional exact (case-insensitive) HLO category filter.
    op_name: Optional HLO instruction name filter (see `_matches_op_name`).
    bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
    A JSON string with the same top-level keys as the op_profile path, plus
    `source` and `note`. `top_by_bytes_accessed` is empty because the parsed
    hlo_stats rows carry no per-op bytes accessed.

  Raises:
    FileNotFoundError: If hlo_stats has no HLO operations either.
  """
  stats = json.loads(
      get_hlo_stats_tool.get_hlo_stats(
          session_id, limit=0, include_nested=True, bypass_cache=bypass_cache
      )
  )
  # Nested rows (rank 0 with a parent op) are time on another core; keep only
  # top-level rows, as get_hlo_stats does by default.
  records = [
      r
      for r in stats.get("records", [])
      if not (r.get("parent_op_name") and not r.get("rank"))
  ]
  if not records:
    raise FileNotFoundError(stats.get("message") or "hlo_stats has no records")

  target_cat = (category_filter or "").strip().lower()
  flat_ops = []
  for r in records:
    name = r.get("op_name", "")
    category = r.get("category", "")
    if target_cat and category.strip().lower() != target_cat:
      continue
    if op_name and not _matches_op_name(name, name, name, op_name):
      continue
    item = {
        "name": name,
        "category": category,
        "total_self_time_ms": r.get("total_self_time_us", 0.0) / 1000.0,
        "occurrences": r.get("occurrences", 0),
        "flops": r.get("flops"),
        "bytes_accessed": None,
        "flops_provenance": "hlo_stats",
    }
    if r.get("source_file"):
      item["source_file"] = r["source_file"]
      item["source_line"] = r.get("source_line", 0)
    flat_ops.append(item)

  flops_candidates = [
      op for op in flat_ops if not _is_idle_op(op) and op["flops"] is not None
  ]
  n = limit if limit > 0 else len(flat_ops)
  top_by_time = heapq.nlargest(
      n, flat_ops, key=lambda x: x["total_self_time_ms"]
  )
  top_by_flops = heapq.nlargest(n, flops_candidates, key=lambda x: x["flops"])
  return json.dumps(
      {
          "source": "hlo_stats",
          "note": (
              "op_profile is unavailable for this session; ops are ranked"
              " from hlo_stats instead. top_by_bytes_accessed is empty"
              " because hlo_stats rows carry no per-op bytes accessed."
          ),
          "top_by_time": top_by_time,
          "top_by_flops": top_by_flops,
          "top_by_bytes_accessed": [],
          "total_matched": len(flat_ops),
          **decorators.build_truncation_fields(
              total_records=len(flat_ops),
              returned_records=len(top_by_time),
              truncated=(
                  len(top_by_time) < len(flat_ops)
                  or len(top_by_flops) < len(flops_candidates)
              ),
              total_field="total_self_time_ms_all_records",
              total_value=sum(op["total_self_time_ms"] for op in flat_ops),
          ),
          "unavailable_metrics": ["bytes_accessed"],
          "metric_semantics": {
              "source": "hlo_stats",
              "total_self_time_ms": (
                  "hlo_stats total_self_time_in_us, converted to ms."
              ),
              "flops": (
                  "hlo_stats flops_v2 (bf16-normalized), or the legacy flops"
                  " field when flops_v2 is absent. Not comparable with"
                  " op_profile raw_flops."
              ),
              "bytes_accessed": "Unavailable in this fallback.",
          },
      },
      indent=2,
  )


def _is_idle_op(op: dict[str, Any]) -> bool:
  """Returns True if the operation represents an idle category or node."""
  category = op.get("category", "").strip().lower()
  name = op.get("name", "").strip().lower()
  return (
      category == "idle"
      or name == "idle"
      or name.endswith("/idle")
      or "/idle/" in name
  )


def _normalize_op_name(op_name: str | int | None) -> str | None:
  """Returns `op_name` as a stripped string, or None if it sets no filter.

  Fire parses `--op_name=123` as an int, so non-string values are converted to
  strings. `0` becomes `"0"`; None and whitespace-only values return None.

  Args:
    op_name: Op name filter as passed to `get_top_hlo_ops`.
  """
  if op_name is None:
    return None
  return str(op_name).strip() or None


def _matches_op_name(
    full_name: str,
    raw_full_name: str,
    raw_leaf_name: str,
    target_op_name: str,
) -> bool:
  """Returns True if an HLO op matches target_op_name.

  An op matches if the target equals the full name, is a `/`-separated suffix
  of it, or names the base of a numbered instruction (`fusion` matches
  `fusion.12`). A leading `%` on either side is optional, and `-` and `_` are
  treated interchangeably.

  Args:
    full_name: Normalized full HLO name.
    raw_full_name: Full HLO name as reported by XProf.
    raw_leaf_name: Trailing component of the raw full name.
    target_op_name: Op name to match against.
  """
  target = target_op_name.strip()
  if not target:
    return True
  leaf_clean = raw_leaf_name.strip().lstrip("%")
  for candidate in dict.fromkeys(
      (target, target.replace("_", "-"), target.replace("-", "_"))
  ):
    if (
        full_name == candidate
        or full_name.endswith(f"/{candidate}")
        or raw_full_name == candidate
        or raw_full_name.endswith(f"/{candidate}")
    ):
      return True
    cand_clean = candidate.lstrip("%")
    if leaf_clean == cand_clean or leaf_clean.startswith(f"{cand_clean}."):
      return True
  return False


@decorators.cached(expire=86400)
def _get_full_top_hlo_ops(
    session_id: str,
    *,
    limit: int = 10,
    category_filter: str | None = None,
    op_name: str | int | None = None,
    bypass_cache: bool = False,
) -> str:
  """Fetches top HLO operations sorted by Time, FLOPs, and Bytes Accessed.

  This is the uncut result of `get_top_hlo_ops` (`detail="full"`,
  `max_rows=0`).

  Args:
      session_id: The unique XProf session ID.
      limit: Number of top operations to return per list (default is 10).
      category_filter: Optional HLO op category name to filter by (e.g.,
        'convolution' or 'fusion').
      op_name: Optional HLO instruction name to filter by, applied before top-N
        truncation. A leading '%' is optional. Matches the exact name, a
        '/'-separated path suffix, or a base name that covers all numbered
        variants ('fusion' matches 'fusion.12').
      bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
      A JSON-formatted string containing three lists of top operations with
      mandatory source provenance metadata whenever available. `truncated` is
      True if `limit` dropped rows from any list; `total_records`,
      `returned_records` (length of `top_by_time`) and
      `total_self_time_ms_all_records` describe all matched ops before
      `limit`. Read totals from these fields, not by summing a list. If the
      session has no op_profile data, ops are ranked from hlo_stats instead
      and the result has `"source": "hlo_stats"` and a `note`. If op_profile
      reports `"op_profile not found"` and hlo_stats also fails or has no
      records, `status` is `NO_DATA`, `error` holds both errors, and the lists
      are empty.

  Raises:
      FileNotFoundError: If the local trace path does not exist, or if
        op_profile returns an empty payload and hlo_stats also fails.
      RuntimeError: If fetching or parsing op_profile data fails.
      Exception: If op_profile raises an RPC NOT_FOUND error that does not
        indicate a missing op_profile and the hlo_stats fallback also fails.
  """
  op_name_filter = _normalize_op_name(op_name)
  client = xprof_client.get_client()
  fetch_kwargs: dict[str, Any] = {
      "tool_name": "op_profile",
      "session_id": session_id,
      "format": "pb",
  }
  if bypass_cache:
    fetch_kwargs["bypass_cache"] = True
  op_profile_result = None
  op_profile_error: Exception | None = None
  try:
    op_profile_result = client.fetch(**fetch_kwargs)
    if _is_empty_result(op_profile_result):
      fetch_kwargs["tool_name"] = "hlo_op_profile.json"
      op_profile_result = client.fetch(**fetch_kwargs)
  except (FileNotFoundError, ValueError):
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    if _is_not_found_error(e):
      op_profile_error = e
    else:
      logging.exception("Error fetching top HLO ops for session %r", session_id)
      raise RuntimeError(
          f"Error fetching top HLO ops for session {session_id!r}: {e!r}"
      ) from e

  # Without op_profile data, rank ops from hlo_stats. If that fails too and
  # op_profile specifically reported missing op_profile, return NO_DATA with
  # both errors; otherwise re-raise the RPC error so nonexistent sessions
  # surface as PATH_ERROR.
  hlo_stats_note = ""
  if op_profile_error is not None or _is_empty_result(op_profile_result):
    try:
      return _top_ops_from_hlo_stats(
          session_id,
          limit=limit,
          category_filter=category_filter,
          op_name=op_name_filter,
          bypass_cache=bypass_cache,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      hlo_stats_note = f" The hlo_stats fallback also failed: {e!r}"
    if op_profile_error is not None:
      if _MISSING_OP_PROFILE_MESSAGE in str(op_profile_error):
        op_error_text = str(op_profile_error).rstrip(".")
        combined_error = f"{op_error_text}.{hlo_stats_note}"
        logging.warning(
            "No op profile or hlo_stats for session %r: %s",
            session_id,
            combined_error,
        )
        return _no_data_response(session_id, combined_error)
      raise op_profile_error

  op_profile = op_profile_pb2.Profile()

  # Guard clauses for op_profile_result processing
  if not isinstance(op_profile_result, (tuple, bytes)):
    raise RuntimeError(
        f"Failed to fetch op_profile: {op_profile_result}.{hlo_stats_note}"
    )

  if isinstance(op_profile_result, tuple):
    if len(op_profile_result) != 2:
      raise RuntimeError("Unexpected tuple length")
    content_type, data = op_profile_result
    if isinstance(data, str):
      data = data.encode("utf-8")
    if not isinstance(data, bytes):
      if data is None or not data:
        raise FileNotFoundError(
            f"{_NO_OP_PROFILE_FOUND_MESSAGE}{hlo_stats_note}"
        )
      raise RuntimeError(f"Unexpected data type: {type(data)}")
    if not data:
      raise FileNotFoundError(f"{_NO_OP_PROFILE_FOUND_MESSAGE}{hlo_stats_note}")

    if content_type == 81 or data.strip().startswith(b"{"):
      try:
        json_format.Parse(data.decode("utf-8", errors="replace"), op_profile)
      except json_format.ParseError as e:
        return json.dumps(
            dict(error=f"Failed to parse JSON proto: {e}"), indent=2
        )
    else:
      try:
        op_profile.ParseFromString(data)
      except DecodeError as e:
        return json.dumps(
            dict(error=f"Failed to parse binary proto: {e}"), indent=2
        )
  else:  # bytes
    if not op_profile_result:
      raise FileNotFoundError(f"{_NO_OP_PROFILE_FOUND_MESSAGE}{hlo_stats_note}")
    try:
      op_profile.ParseFromString(op_profile_result)
    except DecodeError as e:
      return json.dumps(
          dict(error=f"Failed to parse binary proto: {e}"), indent=2
      )

  def traverse(
      node: op_profile_pb2.Node, current_name_prefix: str = ""
  ) -> Generator[Dict[str, Any], None, None]:
    name = node.name
    metrics = node.metrics

    # Grouping nodes (such as '<op> and its duplicate(s)') have children whose
    # raw_time > 0. Fusion nodes have sub-instruction children with 0 raw_time
    # and must be treated as leaf instructions.
    children_time = (
        sum(c.metrics.raw_time for c in node.children)
        if node.children
        else 0
    )
    is_leaf_instruction = not (node.children and children_time > 0)

    # Only add leaf nodes (instructions) that have XLA info
    if (
        is_leaf_instruction
        and node.HasField("xla")
        and (metrics.raw_time > 0 or op_name_filter)
    ):
      category = node.xla.category
      op_label = name
      if node.xla.provenance:
        if name in ("IDLE", "idle", "unknown", "") or category.lower() in (
            "custom-call",
            "custom_call",
        ):
          op_label = (
              f"{name} [{node.xla.provenance}]"
              if name != node.xla.provenance
              else name
          )
      elif node.xla.expression and category.lower() in (
          "custom-call",
          "custom_call",
      ):
        match = _CUSTOM_CALL_TARGET_RE.search(node.xla.expression)
        if match:
          target = match.group(1)
          op_label = f"{name} [{target}]" if name != target else name

      full_name = (
          f"{current_name_prefix}/{op_label}"
          if current_name_prefix
          else op_label
      )
      raw_full_name = (
          f"{current_name_prefix}/{name}" if current_name_prefix else name
      )
      total_bytes: float | None = (
          float(sum(metrics.raw_bytes_accessed_array))
          if metrics.raw_bytes_accessed_array
          else 0.0
      )
      flops_val: float | None = float(metrics.raw_flops)
      provenance = "xla_cost_model"

      expr_str = node.xla.expression if node.xla.expression else ""
      is_custom = hlo_shape_utils.is_custom_call_op(name, category, expr_str)
      if is_custom:
        derived_flops, derived_bytes, prov = (
            hlo_shape_utils.derive_custom_call_flops_and_bytes(
                expr_str, category, name
            )
        )
        if prov == "derived_from_shapes" and derived_flops is not None:
          flops_val = derived_flops
          if derived_bytes is not None:
            total_bytes = derived_bytes
          provenance = "derived_from_shapes"
        else:
          flops_val = None
          total_bytes = None
          provenance = "opaque_custom_call"

      if not op_name_filter or _matches_op_name(
          full_name, raw_full_name, name, op_name_filter
      ):
        item = {
            "name": full_name,
            "category": category,
            "total_self_time_ms": metrics.raw_time / 1e9,
            "occurrences": metrics.occurrences,
            "flops": flops_val,
            "bytes_accessed": total_bytes,
            "flops_provenance": provenance,
        }
        if node.xla.HasField("source_info"):
          item["source_file"] = node.xla.source_info.file_name
          item["source_line"] = node.xla.source_info.line_number
          if node.xla.source_info.stack_frame:
            item["stack_frame"] = node.xla.source_info.stack_frame
        yield item

    if not is_leaf_instruction:
      is_dup_wrapper = name.endswith(" and its duplicate(s)")
      if is_dup_wrapper:
        child_prefix = current_name_prefix
      elif current_name_prefix:
        child_prefix = f"{current_name_prefix}/{name}"
      else:
        child_prefix = name
      for child in node.children:
        yield from traverse(child, child_prefix)

  if (
      op_profile.HasField("by_category")
      and op_profile.by_category.metrics.raw_time > 0
  ):
    ops_iterable = traverse(op_profile.by_category)
  elif op_profile.HasField("by_program"):
    ops_iterable = traverse(op_profile.by_program)
  else:
    ops_iterable = []

  flat_ops = list(ops_iterable)
  if category_filter:
    target_cat = category_filter.strip().lower()
    flat_ops = [
        op
        for op in flat_ops
        if op.get("category", "").strip().lower() == target_cat
    ]

  if not flat_ops:
    return json.dumps(
        {
            "top_by_time": [],
            "top_by_flops": [],
            "top_by_bytes_accessed": [],
            "total_matched": 0,
            **decorators.build_truncation_fields(
                total_records=0,
                returned_records=0,
                total_field="total_self_time_ms_all_records",
                total_value=0.0,
            ),
            "has_by_program": op_profile.HasField("by_program"),
        },
        indent=2,
    )

  flops_candidates = [
      op
      for op in flat_ops
      if not _is_idle_op(op)
      and op.get("flops_provenance") != "opaque_custom_call"
      and op.get("flops") is not None
  ]
  bytes_candidates = [
      op
      for op in flat_ops
      if not _is_idle_op(op)
      and op.get("flops_provenance") != "opaque_custom_call"
      and op.get("bytes_accessed") is not None
  ]

  if limit > 0:
    top_by_time = heapq.nlargest(
        limit, flat_ops, key=lambda x: x["total_self_time_ms"]
    )
    top_by_flops = heapq.nlargest(
        limit, flops_candidates, key=lambda x: x["flops"]
    )
    top_by_bytes = heapq.nlargest(
        limit, bytes_candidates, key=lambda x: x["bytes_accessed"]
    )
  else:
    top_by_time = sorted(
        flat_ops, key=lambda x: x["total_self_time_ms"], reverse=True
    )
    top_by_flops = sorted(
        flops_candidates, key=lambda x: x["flops"], reverse=True
    )
    top_by_bytes = sorted(
        bytes_candidates, key=lambda x: x["bytes_accessed"], reverse=True
    )

  has_opaque_custom_call = any(
      op.get("flops_provenance") == "opaque_custom_call" for op in top_by_time
  )

  result_payload: dict[str, Any] = {
      "top_by_time": top_by_time,
      "top_by_flops": top_by_flops,
      "top_by_bytes_accessed": top_by_bytes,
      "total_matched": len(flat_ops),
      # Truncation markers. `limit` applies to each list separately; the
      # totals cover every matched op, before `limit` drops any.
      **decorators.build_truncation_fields(
          total_records=len(flat_ops),
          returned_records=len(top_by_time),
          truncated=(
              len(top_by_time) < len(flat_ops)
              or len(top_by_flops) < len(flops_candidates)
              or len(top_by_bytes) < len(bytes_candidates)
          ),
          total_field="total_self_time_ms_all_records",
          total_value=sum(op["total_self_time_ms"] for op in flat_ops),
      ),
      "metric_semantics": {
          "source": "op_profile",
          "total_self_time_ms": (
              "op_profile raw_time (elapsed core-time) for this node, converted"
              " from picoseconds. For a leaf HLO instruction this is the time"
              " the op occupied the core."
          ),
          "flops": (
              "XLA cost-model FLOPs for the op as emitted by op_profile, or"
              " shape-derived FLOPs for custom calls (see flops_provenance)."
              " These are NOT the bf16-normalized flops_v2 the roofline model"
              " uses."
          ),
          "bytes_accessed": (
              "Sum of the op_profile per-memory-space breakdown. The roofline"
              " model instead uses the raw all-memory-spaces bytes_accessed"
              " scalar, which also includes spaces with no breakdown entry."
          ),
          "comparability_with_get_roofline_model": (
              "Operational intensity computed from these fields will not match"
              " get_roofline_model's operational_intensity_flop_per_byte,"
              " because the two tools read different tables with different"
              " FLOP and byte definitions. Use get_roofline_model for"
              " roofline placement and this tool for ranking by time."
          ),
      },
  }
  if has_opaque_custom_call:
    result_payload["guidance"] = (
        "Op-level FLOP/byte metrics are unavailable for opaque custom calls and"
        " excluded from top_by_flops and top_by_bytes_accessed rankings. Use"
        " get_llo_analysis, get_llo_debug_string, and aggregate_xplane_events"
        " for Pallas kernels."
    )

  return json.dumps(result_payload, indent=2)


def _shorten_stack_frame(stack_frame: str) -> str:
  """Keeps the first frames of a newline-separated stack, with a marker.

  Args:
    stack_frame: The `stack_frame` value of one op row.

  Returns:
    `stack_frame` unchanged if it has at most `_SUMMARY_STACK_FRAMES` frames
    and `_SUMMARY_MAX_TEXT_CHARS` characters. Otherwise the first complete
    frames that fit in both limits, and a last line that gives the number of
    frames left out. If the first frame alone is too long, it is cut.
  """
  frames = stack_frame.splitlines()
  if (
      len(frames) <= _SUMMARY_STACK_FRAMES
      and len(stack_frame) <= _SUMMARY_MAX_TEXT_CHARS
  ):
    return stack_frame
  kept: list[str] = []
  kept_chars = 0
  for frame in frames[:_SUMMARY_STACK_FRAMES]:
    added_chars = len(frame) + (1 if kept else 0)
    if kept_chars + added_chars > _SUMMARY_MAX_TEXT_CHARS:
      break
    kept.append(frame)
    kept_chars += added_chars
  first_frame_cut = not kept
  if first_frame_cut:
    kept = [frames[0][:_SUMMARY_MAX_TEXT_CHARS]]
  omitted = len(frames) - len(kept)
  parts = []
  if first_frame_cut:
    parts.append("first frame cut")
  if omitted:
    parts.append(f"{omitted} more frames")
  parts.append(f"{len(stack_frame)} characters in total")
  return (
      "\n".join(kept)
      + f"\n... ({', '.join(parts)}; pass --detail=full for the complete stack)"
  )


def _summarize_row(row: Mapping[str, Any]) -> dict[str, Any]:
  """Returns a copy of one op row with a shortened `stack_frame`."""
  summary = dict(row)
  stack_frame = summary.get("stack_frame")
  if isinstance(stack_frame, str):
    summary["stack_frame"] = _shorten_stack_frame(stack_frame)
  return summary


def _cap_total_rows(
    ranked_lists: Sequence[Sequence[Any]], max_rows: int
) -> list[list[Any]]:
  """Keeps at most `max_rows` rows over all lists, taking rows in turn.

  Row 1 of each list comes first, then row 2 of each list, and so on, so
  every non-empty list keeps its best rows.

  Args:
    ranked_lists: The ranked lists, each sorted best first.
    max_rows: The maximum total number of rows to keep.

  Returns:
    The cut lists, in the same order as `ranked_lists`.
  """
  capped: list[list[Any]] = [[] for _ in ranked_lists]
  remaining = max_rows
  for rank in range(max((len(rows) for rows in ranked_lists), default=0)):
    for rows, kept in zip(ranked_lists, capped, strict=True):
      if remaining == 0:
        return capped
      if rank < len(rows):
        kept.append(rows[rank])
        remaining -= 1
  return capped


def get_top_hlo_ops(
    session_id: str,
    *,
    limit: int = 10,
    category_filter: str | None = None,
    op_name: str | int | None = None,
    bypass_cache: bool = False,
    max_rows: int = 0,
    detail: Literal["summary", "full"] = "summary",
) -> str:
  """Fetches top HLO operations sorted by Time, FLOPs, and Bytes Accessed.

  Args:
      session_id: The unique XProf session ID.
      limit: Number of top operations to return per list (default is 10).
      category_filter: Optional HLO op category name to filter by (e.g.,
        'convolution' or 'fusion').
      op_name: Optional HLO instruction name to filter by, applied before top-N
        truncation. A leading '%' is optional. Matches the exact name, a
        '/'-separated path suffix, or a base name that covers all numbered
        variants ('fusion' matches 'fusion.12').
      bypass_cache: Whether to bypass cache and recompute metrics.
      max_rows: Maximum total number of rows over the three lists, applied after
        `limit`. Rows are taken in turn from each list, best first. 0 (the
        default) sets no total cap.
      detail: "summary" (the default) keeps the first 3 frames of each
        `stack_frame`, at most 512 characters, and adds a line that gives the
        size of the complete stack. "full" returns every field unchanged.

  Returns:
      A JSON-formatted string containing three lists of top operations with
      mandatory source provenance metadata whenever available. `truncated` is
      True if `limit` or `max_rows` dropped rows from any list;
      `total_records`, `returned_records` (length of `top_by_time`) and
      `total_self_time_ms_all_records` describe all matched ops before
      `limit`. Read totals from these fields, not by summing a list. If the
      session has no op_profile data, ops are ranked from hlo_stats instead
      and the result has `"source": "hlo_stats"` and a `note`. If op_profile
      reports `"op_profile not found"` and hlo_stats also fails or has no
      records, `status` is `NO_DATA`, `error` holds both errors, and the lists
      are empty. Results with the three lists also have `detail`.

  Raises:
      FileNotFoundError: If the local trace path does not exist, or if
        op_profile returns an empty payload and hlo_stats also fails.
      RuntimeError: If fetching or parsing op_profile data fails.
      ValueError: If `max_rows` is negative or `detail` is unknown.
      Exception: If op_profile raises an RPC NOT_FOUND error that does not
        indicate a missing op_profile and the hlo_stats fallback also fails.
  """
  if detail not in ("summary", "full"):
    raise ValueError(f"detail must be 'summary' or 'full', got {detail!r}.")
  if (
      isinstance(max_rows, bool)
      or not isinstance(max_rows, int)
      or max_rows < 0
  ):
    raise ValueError(
        f"max_rows must be a non-negative integer, got {max_rows!r}."
    )
  result = _get_full_top_hlo_ops(
      session_id,
      limit=limit,
      category_filter=category_filter,
      op_name=op_name,
      bypass_cache=bypass_cache,
  )
  try:
    payload = json.loads(result)
  except json.JSONDecodeError:
    return result
  if not isinstance(payload, dict) or "top_by_time" not in payload:
    return result

  ranked_lists = [payload.get(key) or [] for key in _RANKED_LIST_KEYS]
  if max_rows:
    capped_lists = _cap_total_rows(ranked_lists, max_rows)
    if sum(map(len, capped_lists)) < sum(map(len, ranked_lists)):
      payload["truncated"] = True
    ranked_lists = capped_lists
  if detail == "summary":
    ranked_lists = [[_summarize_row(r) for r in rows] for rows in ranked_lists]
  for key, rows in zip(_RANKED_LIST_KEYS, ranked_lists, strict=True):
    payload[key] = rows
  payload["returned_records"] = len(payload["top_by_time"])
  payload["detail"] = detail
  return json.dumps(payload, indent=2)
