"""Tool to fetch hardware performance counters from XProf."""

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
tpu_stall_groups = None


_UINT64_MAX = 0xFFFFFFFFFFFFFFFF

# Fields that a summary counter row leaves out. `description` repeats fixed
# text for each counter, and `value_hex` repeats `value`.
_SUMMARY_DROPPED_FIELDS = frozenset({"description", "value_hex"})

# Fields that a summary moves to `shared_fields` when all returned rows have
# the same value.
_SUMMARY_SHAREABLE_FIELDS = ("host", "chip", "kernel", "sample", "set")


def _parse_counter_value(raw_val: Any) -> tuple[int, str]:
  """Parses a hex or numeric performance counter cell into (int, hex_str)."""
  if raw_val is None:
    return 0, "0x0"
  if isinstance(raw_val, (int, float)):
    int_val = max(0, min(int(raw_val), _UINT64_MAX))
    return int_val, hex(int_val)
  val_str = str(raw_val).strip()
  if not val_str:
    return 0, "0x0"
  try:
    if val_str.lower().startswith("0x"):
      int_val = max(0, min(int(val_str, 16), _UINT64_MAX))
      return int_val, hex(int_val)
    int_val = max(0, min(int(float(val_str)), _UINT64_MAX))
    return int_val, hex(int_val)
  except ValueError:
    return 0, val_str


def _matches_filter(text: str, pattern: str | None) -> bool:
  """Checks whether text matches an optional regex or substring filter."""
  if not pattern:
    return True
  try:
    return bool(re.search(pattern, text, re.IGNORECASE))
  except re.error:
    return pattern.lower() in text.lower()


def _parse_perf_counters_datatable(raw_data: str) -> list[dict[str, Any]]:
  """Parses XProf perf_counters Google DataTable JSON into structured rows."""
  raw_trimmed = raw_data.strip()
  if not raw_trimmed or raw_trimmed == "null":
    return []
  try:
    table = json.loads(raw_trimmed)
  except json.JSONDecodeError:
    return []
  if not isinstance(table, dict):
    return []

  cols = [
      col.get("id") or col.get("label") or f"col_{i}"
      for i, col in enumerate(table.get("cols", []))
  ]
  parsed_rows: list[dict[str, Any]] = []
  for row in table.get("rows", []):
    cells = row.get("c", []) if isinstance(row, dict) else []
    row_map: dict[str, Any] = {}
    for idx, col_name in enumerate(cols):
      cell = cells[idx] if idx < len(cells) else None
      if col_name == "Value" and isinstance(cell, dict):
        # DataTable AddHexCell stores the exact 64-bit hex string in "f" and a
        # 53-bit lossy IEEE-754 double in "v" (which rounds 0xffffffffffffffff
        # up to 2^64 = 18446744073709551616.0). Always prefer "f".
        val = cell.get("f") if cell.get("f") is not None else cell.get("v")
      else:
        val = cell.get("v") if isinstance(cell, dict) else cell
      row_map[col_name] = val

    raw_val = row_map.get("Value")
    int_val, hex_val = _parse_counter_value(raw_val)
    chip_raw = row_map.get("Chip")
    try:
      chip_int = int(chip_raw) if chip_raw is not None else -1
    except (ValueError, TypeError):
      chip_int = -1

    sample_raw = row_map.get("Sample")
    try:
      sample_int = int(sample_raw) if sample_raw is not None else 0
    except (ValueError, TypeError):
      sample_int = 0

    parsed_rows.append({
        "host": str(row_map.get("Host") or ""),
        "chip": chip_int,
        "kernel": str(row_map.get("Kernel") or ""),
        "sample": sample_int,
        "counter": str(row_map.get("Counter") or ""),
        "value": int_val,
        "value_hex": hex_val,
        "description": str(row_map.get("Description") or ""),
        "set": str(row_map.get("Set") or ""),
    })
  return parsed_rows


@decorators.cached(expire=86_400)
def _get_full_perf_counters(
    session_id: str,
    hosts: list[str] | None = None,
    kernel_filter: str | None = None,
    counter_filter: str | None = None,
    set_filter: str | None = None,
    chip_id: int | None = None,
    non_zero_only: bool = True,
    limit: int = 50,
    bypass_cache: bool = False,
    *,
    stall_groups: bool = False,
) -> str:
  """Returns the complete result of `get_perf_counters` (`detail="full"`).

  Queries the internal `perf_counters` engine endpoint and returns a bounded,
  sorted summary of hardware performance counters without dumping multi-megabyte
  DataTables directly to stdout.

  Args:
    session_id: The XProf session ID or trace directory path.
    hosts: Optional list of hostnames to filter by.
    kernel_filter: Optional case-insensitive regex/substring for Kernel name.
    counter_filter: Optional case-insensitive regex/substring for Counter or
      Description.
    set_filter: Optional case-insensitive regex/substring for Counter Set.
    chip_id: Optional chip ID to filter by (e.g., 0).
    non_zero_only: If True (default), excludes rows whose counter value is 0 or
      the uninitialized all-ones hardware sentinel (0xffffffffffffffff).
    limit: Maximum number of counter rows to return (default: 50).
    bypass_cache: Whether to bypass cache and recompute metrics.
    stall_groups: If True, adds a `stall_groups` section with the percent of
      TensorCore cycles in each issue and stall group. It uses the rows that
      match `hosts`, `chip_id` and `kernel_filter`, and ignores the other
      filters and `limit`. Builds and captures without support get an
      `UNAVAILABLE` section with the reason. If False (default), the output is
      unchanged.

  Returns:
    A JSON string containing `status`, `summary` statistics, and bounded
    `counters` rows sorted descending by integer counter value. With
    `stall_groups`, it also contains the `stall_groups` section.
  """
  client = xprof_client.get_client()
  fetch_kwargs: dict[str, Any] = {
      "tool_name": "perf_counters",
      "session_id": session_id,
      "bypass_cache": bypass_cache,
  }
  if hosts is not None:
    fetch_kwargs["hosts"] = hosts
  result = client.fetch(**fetch_kwargs)
  if isinstance(result, tuple) and len(result) == 2:
    _, raw_data = result
  else:
    raw_data = result

  if isinstance(raw_data, bytes):
    raw_data = raw_data.decode("utf-8", errors="replace")

  rows = _parse_perf_counters_datatable(str(raw_data or ""))
  total_rows = len(rows)
  sentinel_rows = sum(1 for r in rows if r["value"] == _UINT64_MAX)
  non_zero_rows = sum(
      1 for r in rows if 0 < r["value"] < _UINT64_MAX
  )
  unique_hosts = sorted({r["host"] for r in rows if r["host"]})
  unique_chips = sorted({r["chip"] for r in rows if r["chip"] >= 0})
  unique_kernels = len({r["kernel"] for r in rows if r["kernel"]})
  unique_counters = len({r["counter"] for r in rows if r["counter"]})

  filtered: list[dict[str, Any]] = []
  for r in rows:
    if non_zero_only and (r["value"] == 0 or r["value"] == _UINT64_MAX):
      continue
    if chip_id is not None and r["chip"] != int(chip_id):
      continue
    if not _matches_filter(r["kernel"], kernel_filter):
      continue
    if counter_filter and not (
        _matches_filter(r["counter"], counter_filter)
        or _matches_filter(r["description"], counter_filter)
    ):
      continue
    if not _matches_filter(r["set"], set_filter):
      continue
    filtered.append(r)

  filtered.sort(
      key=lambda r: (
          r["value"] != _UINT64_MAX,
          r["value"],
          r["counter"],
          r["kernel"],
      ),
      reverse=True,
  )
  bounded = filtered[: max(0, int(limit))] if limit >= 0 else filtered

  status = "OK" if total_rows > 0 else "NO_PERF_COUNTERS"
  response: dict[str, Any] = {
      "status": status,
      "summary": {
          "total_rows": total_rows,
          "non_zero_rows": non_zero_rows,
          "sentinel_all_ones_rows": sentinel_rows,
          "matched_rows": len(filtered),
          "returned_rows": len(bounded),
          "unique_kernels": unique_kernels,
          "unique_counters": unique_counters,
          "hosts": unique_hosts,
          "chips": unique_chips,
      },
      "counters": bounded,
  }
  if stall_groups:
    response["stall_groups"] = _stall_groups_section(
        rows, chip_id=chip_id, kernel_filter=kernel_filter
    )
  return json.dumps(response, indent=2)


def _stall_groups_section(
    rows: Sequence[Mapping[str, Any]],
    *,
    chip_id: int | None,
    kernel_filter: str | None,
) -> dict[str, Any]:
  """Computes the opt-in `stall_groups` section from the parsed rows.

  Args:
    rows: All parsed counter rows.
    chip_id: The chip ID to keep, or None to keep all chips.
    kernel_filter: A regex or substring for the Kernel names to keep, or None to
      keep all kernels.

  Returns:
    The section. It is an `UNAVAILABLE` section when this build has no
    support, or when no row matches `chip_id` and `kernel_filter`.
  """
  # The open-source build replaces the `tpu_stall_groups` import with None.
  if tpu_stall_groups is None:
    return {
        "status": "UNAVAILABLE",
        "reason": "STALL_GROUPS_UNSUPPORTED_IN_BUILD",
        "message": "Stall groups are not supported in this build.",
    }
  selected = [
      r
      for r in rows
      if (chip_id is None or r["chip"] == int(chip_id))
      and _matches_filter(r["kernel"], kernel_filter)
  ]
  if rows and not selected:
    return {
        "status": "UNAVAILABLE",
        "reason": "NO_ROWS_MATCH_FILTERS",
        "message": "No counter rows match `chip_id` and `kernel_filter`.",
    }
  return tpu_stall_groups.compute_stall_groups(selected)


def get_perf_counters(
    session_id: str,
    hosts: list[str] | None = None,
    kernel_filter: str | None = None,
    counter_filter: str | None = None,
    set_filter: str | None = None,
    chip_id: int | None = None,
    non_zero_only: bool = True,
    limit: int = 50,
    bypass_cache: bool = False,
    *,
    stall_groups: bool = False,
    detail: decorators.Detail = "summary",
) -> str:
  """Fetches hardware performance counters from XProf with filtering.

  Queries the internal `perf_counters` engine endpoint and returns a bounded,
  sorted summary of hardware performance counters without dumping multi-megabyte
  DataTables directly to stdout.

  Args:
    session_id: The XProf session ID or trace directory path.
    hosts: Optional list of hostnames to filter by.
    kernel_filter: Optional case-insensitive regex/substring for Kernel name.
    counter_filter: Optional case-insensitive regex/substring for Counter or
      Description.
    set_filter: Optional case-insensitive regex/substring for Counter Set.
    chip_id: Optional chip ID to filter by (e.g., 0).
    non_zero_only: If True (default), excludes rows whose counter value is 0 or
      the uninitialized all-ones hardware sentinel (0xffffffffffffffff).
    limit: Maximum number of counter rows to return (default: 50). A negative
      value returns all matching rows.
    bypass_cache: Whether to bypass cache and recompute metrics.
    stall_groups: If True, adds a `stall_groups` section with the percent of
      TensorCore cycles in each issue and stall group. It uses the rows that
      match `hosts`, `chip_id` and `kernel_filter`, and ignores the other
      filters and `limit`. Builds and captures without support get an
      `UNAVAILABLE` section with the reason. If False (default), the output is
      unchanged.
    detail: "summary" (the default) returns the same rows in compact form: rows
      leave out `description` and `value_hex`, and `host`, `chip`, `kernel`,
      `sample` and `set` move to `shared_fields` when all returned rows have the
      same value. "full" returns the complete rows.

  Returns:
    A JSON string containing `status`, `summary` statistics, and bounded
    `counters` rows sorted descending by integer counter value. With
    `stall_groups`, it also contains the `stall_groups` section. When there
    are counter rows, a summary also has `shared_fields` (if any), the
    standard `truncated`, `total_records` (matching rows) and
    `returned_records` fields, `detail` and a `note`. When `limit` is
    negative, a summary also has `unbounded` set to True.

  Raises:
    ValueError: If `detail` is unknown.
  """
  decorators.check_detail(detail)
  result = _get_full_perf_counters(
      session_id,
      hosts,
      kernel_filter,
      counter_filter,
      set_filter,
      chip_id,
      non_zero_only,
      limit,
      bypass_cache,
      stall_groups=stall_groups,
  )
  if detail == decorators.DETAIL_FULL:
    return result
  payload = json.loads(result)
  counters = payload.get("counters")
  if not counters:
    return result
  payload["counters"], shared = decorators.split_shared_fields(
      [
          {
              field: value
              for field, value in row.items()
              if field not in _SUMMARY_DROPPED_FIELDS
          }
          for row in counters
      ],
      _SUMMARY_SHAREABLE_FIELDS,
  )
  if shared:
    payload["shared_fields"] = shared
  summary = payload.get("summary") or {}
  payload.update(
      decorators.build_truncation_fields(
          total_records=int(summary.get("matched_rows", len(counters))),
          returned_records=len(counters),
      )
  )
  payload["detail"] = detail
  payload["note"] = decorators.SUMMARY_NOTE
  if limit < 0:
    decorators.mark_unbounded(payload, "--limit")
  return json.dumps(payload, indent=2)
