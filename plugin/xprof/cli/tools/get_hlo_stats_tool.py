"""Tool to fetch detailed HLO performance statistics from XProf."""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import functools
import json
import logging
import pathlib
import re
from typing import Any

from google.protobuf import json_format
from google.protobuf import message as proto_message

from xprof.cli.internal import decorators
from xprof.cli.internal import shape_groups
from xprof.cli.internal.oss import xprof_client
from xprof.cli.internal.oss import xplane_proto
from xprof.protobuf import hlo_stats_pb2

_OP_NAME_REGEX = re.compile(r"%([^%=]+) =")


@dataclasses.dataclass
class HloOperationStats:
  """Statistics for an HLO operation.

  Attributes:
    rank: The rank of the operation by self time among top-level operations.
      Nested operations (see `parent_op_name`) are not ranked and have rank 0.
    program_id: Program ID for the operation.
    category: HLO category.
    op_name: Extracted HLO operation name.
    tf_op_name: Framework operation name.
    occurrences: Number of occurrences.
    total_time_us: Total accumulated time in microseconds.
    total_self_time_us: Total self time in microseconds.
    self_time_percent: Self time as a percentage of total device time. Always 0
      for nested operations, whose time is on another core (e.g. SparseCore).
    measured_flop_rate: Measured FLOP rate.
    flops: Number of FLOPs.
    measured_memory_bw_gbs: Measured memory bandwidth in GiB/s.
    bound_by: Bottleneck resource according to Roofline model.
    source_file: Source file path if available.
    source_line: Source line number if available.
    core_type: TPU core type ("TensorCore" or "SparseCore"), if known.
    parent_op_name: For a nested operation (e.g. a SparseCore op inside a
      TensorCore offload op), the name of the enclosing operation. Empty for
      top-level operations.
  """

  rank: int
  program_id: int
  category: str
  op_name: str
  tf_op_name: str
  occurrences: int
  total_time_us: float
  total_self_time_us: float
  self_time_percent: float
  measured_flop_rate: float
  flops: float
  measured_memory_bw_gbs: float
  bound_by: str
  source_file: str
  source_line: int
  core_type: str = ""
  parent_op_name: str = ""

  @property
  def is_nested(self) -> bool:
    """Whether this is an unranked child of another operation."""
    return bool(self.parent_op_name) and self.rank == 0


def _extract_records_from_proto(
    hlo_stats_db: hlo_stats_pb2.HloStatsDatabase,
    category_filter: str | None = None,
) -> list[HloOperationStats]:
  """Extracts HloOperationStats instances from HloStatsDatabase proto."""
  records = hlo_stats_db.hlo_stats_record
  extracted_records: list[HloOperationStats] = []
  for row in records:
    if category_filter:
      row_cat = row.hlo_category or ""
      if category_filter.strip().lower() not in row_cat.lower():
        continue

    hlo_expr = row.hlo_expression or ""
    op_name_matches = _OP_NAME_REGEX.findall(hlo_expr)
    op_name = op_name_matches[0] if op_name_matches else hlo_expr[:80]

    source_file = ""
    source_line = 0
    if row.HasField("source_info"):
      source_file = row.source_info.file_name
      source_line = row.source_info.line_number

    self_time_fraction = row.total_self_time_as_fraction
    flops_val = row.flops_v2 if row.HasField("flops_v2") else float(row.flops)

    extracted_records.append(
        HloOperationStats(
            rank=row.rank,
            program_id=row.program_id,
            category=row.hlo_category,
            op_name=op_name.strip(),
            tf_op_name=row.tf_op_name.strip() if row.tf_op_name else "",
            occurrences=row.occurrences,
            total_time_us=row.total_time_in_us,
            total_self_time_us=row.total_self_time_in_us,
            self_time_percent=self_time_fraction * 100.0,
            measured_flop_rate=row.measured_flop_rate,
            flops=flops_val,
            measured_memory_bw_gbs=row.measured_memory_bw,
            bound_by=row.bound_by,
            source_file=source_file,
            source_line=source_line,
            core_type=row.core_type,
            parent_op_name=row.parent_op_name,
        )
    )
  return extracted_records


def _safe_float(val: Any, default: float = 0.0) -> float:
  """Safely converts a value to float, returning default on failure."""
  if val is None:
    return default
  try:
    return float(val)
  except (ValueError, TypeError):
    return default


def _safe_int(val: Any, default: int = 0) -> int:
  """Safely converts a value to int without 64-bit float precision loss."""
  if val is None:
    return default
  try:
    if isinstance(val, int):
      return val
    if isinstance(val, str) and "." not in val:
      return int(val)
    return int(float(val))
  except (ValueError, TypeError):
    return default


def _get_cell_val(
    row_cells: list[Any],
    col_indices: dict[str, int],
    *keys: str,
    default: Any = None,
) -> Any:
  """Returns the first non-empty cell value matching any candidate key."""
  for key in keys:
    idx = col_indices.get(key.lower())
    if idx is not None and idx < len(row_cells):
      cell = row_cells[idx]
      val = cell.get("v", default) if isinstance(cell, dict) else cell
      if val is not None:
        if isinstance(val, str) and not val.strip():
          continue
        return val
  return default


def _parse_hlo_stats_datatable(
    table_json: dict[str, Any],
    category_filter: str | None = None,
) -> list[HloOperationStats]:
  """Parses HLO operation statistics from Google DataTable JSON."""
  cols = [
      c.get("id") or c.get("label", f"col_{i}")
      for i, c in enumerate(table_json.get("cols", []))
  ]
  col_indices = {col.lower(): i for i, col in enumerate(cols)}

  records: list[HloOperationStats] = []
  for row in table_json.get("rows", []):
    cells = row.get("c", [])
    category = str(
        _get_cell_val(
            cells, col_indices, "hlo_category", "category", default=""
        )
    )
    if category_filter:
      if category_filter.strip().lower() not in category.lower():
        continue

    hlo_expr = str(
        _get_cell_val(
            cells,
            col_indices,
            "hlo_op_expression",
            "hlo_expression",
            "expression",
            default="",
        )
    )
    op_name_matches = _OP_NAME_REGEX.findall(hlo_expr)
    if op_name_matches:
      op_name = op_name_matches[0]
    elif hlo_expr:
      op_name = hlo_expr[:80]
    else:
      op_name = str(
          _get_cell_val(
              cells, col_indices, "hlo_op_name", "op_name", default=""
          )
      )

    rank = _safe_int(_get_cell_val(cells, col_indices, "rank"))
    program_id = _safe_int(_get_cell_val(cells, col_indices, "program_id"))
    tf_op_name = str(
        _get_cell_val(
            cells,
            col_indices,
            "tf_op_name",
            "framework_op_name",
            default="",
        )
    )
    occurrences = _safe_int(_get_cell_val(cells, col_indices, "occurrences"))
    total_time_us = _safe_float(
        _get_cell_val(
            cells,
            col_indices,
            "total_time_in_us",
            "total_time_us",
            "total_time",
        )
    )
    total_self_time_us = _safe_float(
        _get_cell_val(
            cells,
            col_indices,
            "total_self_time_in_us",
            "total_self_time_us",
            "total_self_time",
            "self_time",
        )
    )

    self_time_frac_val = _get_cell_val(
        cells, col_indices, "total_self_time_as_fraction"
    )
    if self_time_frac_val is not None:
      self_time_percent = _safe_float(self_time_frac_val) * 100.0
    else:
      self_time_percent = _safe_float(
          _get_cell_val(
              cells,
              col_indices,
              "total_self_time_percent",
              "self_time_percent",
              "self_time_pct",
          )
      )

    measured_flop_rate = _safe_float(
        _get_cell_val(
            cells,
            col_indices,
            "measured_flop_rate",
            "model_flop_rate",
            "normalized_flop_rate",
            "flop_rate",
        )
    )
    flops = _safe_float(_get_cell_val(cells, col_indices, "flops_v2", "flops"))
    measured_memory_bw_gbs = _safe_float(
        _get_cell_val(
            cells,
            col_indices,
            "measured_memory_bw",
            "hbm_bw",
            "memory_bw",
            "bandwidth",
        )
    )
    bound_by = str(
        _get_cell_val(cells, col_indices, "bound_by", default="Unknown")
    )
    source_file = str(
        _get_cell_val(
            cells, col_indices, "source_file", "file_name", default=""
        )
    )
    source_line = _safe_int(
        _get_cell_val(cells, col_indices, "source_line", "line_number")
    )
    if not source_file:
      source_info = str(
          _get_cell_val(cells, col_indices, "source_info", default="")
      )
      if ":" in source_info:
        parts = source_info.rsplit(":", 1)
        source_file = parts[0]
        if not source_line and parts[1].isdigit():
          source_line = int(parts[1])
      elif source_info:
        source_file = source_info
    core_type = str(_get_cell_val(cells, col_indices, "core_type", default=""))
    parent_op_name = str(
        _get_cell_val(cells, col_indices, "parent_op_name", default="")
    )

    records.append(
        HloOperationStats(
            rank=rank,
            program_id=program_id,
            category=category,
            op_name=op_name.strip(),
            tf_op_name=tf_op_name.strip(),
            occurrences=occurrences,
            total_time_us=total_time_us,
            total_self_time_us=total_self_time_us,
            self_time_percent=self_time_percent,
            measured_flop_rate=measured_flop_rate,
            flops=flops,
            measured_memory_bw_gbs=measured_memory_bw_gbs,
            bound_by=bound_by,
            source_file=source_file,
            source_line=source_line,
            core_type=core_type.strip(),
            parent_op_name=parent_op_name.strip(),
        )
    )
  return records


def _parse_hlo_stats_payload(
    data: bytes | str,
    category_filter: str | None = None,
) -> list[HloOperationStats]:
  """Parses raw payload into HloOperationStats records."""
  hlo_stats_db = hlo_stats_pb2.HloStatsDatabase()
  if isinstance(data, bytes):
    try:
      hlo_stats_db.ParseFromString(data)
      return _extract_records_from_proto(hlo_stats_db, category_filter)
    except proto_message.DecodeError:
      decoded_data = data.decode("utf-8", errors="replace")
  else:
    decoded_data = data

  decoded_data_trimmed = decoded_data.strip()
  if decoded_data_trimmed.startswith("{"):
    try:
      parsed_json = json.loads(decoded_data_trimmed)
      if isinstance(parsed_json, dict) and "cols" in parsed_json:
        return _parse_hlo_stats_datatable(parsed_json, category_filter)
    except (ValueError, TypeError, json.JSONDecodeError):
      pass

  try:
    json_format.Parse(decoded_data, hlo_stats_db)
    return _extract_records_from_proto(hlo_stats_db, category_filter)
  except (json_format.ParseError, json.JSONDecodeError) as parse_err:
    logging.exception("Failed to parse data as HloStatsDatabase proto")
    raise ValueError(
        f"Failed to parse HloStatsDatabase proto: {parse_err!r}"
    ) from parse_err


def _fetch_remote_hlo_protos(
    client: Any, session_id: str, *, bypass_cache: bool
) -> dict[str, Any] | None:
  """Returns None so callers read embedded HLO protos from the XSpace."""
  del client, session_id, bypass_cache
  return None


def _validate_shape_options(
    *,
    limit: int,
    sort_by: str,
    category_filter: str | None,
    include_nested: bool,
    group_by: str,
) -> None:
  """Validates option combinations when `group_by` is set."""
  if group_by != "shape":
    raise ValueError(
        f"Unsupported group_by value {group_by!r}. Expected 'shape' or None."
    )
  if limit < 0:
    raise ValueError(f"limit must be non-negative, got {limit}.")
  if sort_by != "self_time":
    raise ValueError(
        f"sort_by={sort_by!r} is not supported with group_by='shape'."
    )
  if category_filter is not None:
    raise ValueError("category_filter is not supported with group_by='shape'.")
  if include_nested:
    raise ValueError("include_nested is not supported with group_by='shape'.")


def _fetch_remote_xspace(
    client: Any,
    session_id: str,
    host_name: str,
    *,
    xspace_cls: type[Any],
    bypass_cache: bool,
    include_hlo: str,
) -> Any:
  """Fetches and parses one remote host's XSpace proto."""
  raw_xspace = client.get_serialized_xspace(
      session_id,
      host=host_name,
      bypass_cache=bypass_cache,
      include_hlo=include_hlo,
  )
  try:
    return xspace_cls.FromString(raw_xspace)
  except proto_message.DecodeError as e:
    raise ValueError(
        f"Session {session_id!r} (host {host_name!r}) is not a valid"
        f" XSpace: {e!r}"
    ) from e


def _iter_remote_xspaces(
    client: Any,
    session_id: str,
    hosts: Sequence[str],
    *,
    xspace_cls: type[Any],
    bypass_cache: bool,
    include_hlo: str,
) -> Iterator[Any]:
  """Yields one parsed remote XSpace per host in order."""
  for host_name in hosts:
    yield _fetch_remote_xspace(
        client,
        session_id,
        host_name,
        xspace_cls=xspace_cls,
        bypass_cache=bypass_cache,
        include_hlo=include_hlo,
    )


def _load_remote_shape_groups(
    client: Any,
    session_id: str,
    *,
    xspace_cls: type[Any],
    hlo_proto_cls: type[Any],
    bypass_cache: bool,
) -> shape_groups.ShapeGroupsResult:
  """Streams XSpace data for every remote host and computes shape groups."""
  hlo_protos: Mapping[str, Any] | None = _fetch_remote_hlo_protos(
      client, session_id, bypass_cache=bypass_cache
  )
  hosts = sorted(client.get_hosts(session_id) or []) or [""]
  stream = functools.partial(
      _iter_remote_xspaces,
      client,
      session_id,
      hosts,
      xspace_cls=xspace_cls,
      bypass_cache=bypass_cache,
  )
  if hlo_protos is None and len(hosts) == 1:
    return shape_groups.compute_shape_groups(
        list(stream(include_hlo="true")),
        hlo_protos=None,
        hlo_proto_cls=hlo_proto_cls,
    )
  if hlo_protos is None:
    # Trade a second fetch per host for bounded RAM so embedded HLO protos
    # from all hosts are indexed before folding, with one XSpace live at once.
    hlo_protos = shape_groups.collect_embedded_hlo_protos(
        stream(include_hlo="true"),
        hlo_proto_cls=hlo_proto_cls,
    )
  return shape_groups.compute_shape_groups_from_stream(
      stream(include_hlo="false"),
      hlo_protos=hlo_protos,
  )


def _load_shape_groups_result(
    session_id: str,
    *,
    xspace_cls: type[Any],
    hlo_proto_cls: type[Any],
    bypass_cache: bool,
) -> shape_groups.ShapeGroupsResult:
  """Loads local or remote XSpace data and computes shape groups."""
  session_str = str(session_id)
  local_id = (
      str(pathlib.Path(session_str).expanduser())
      if session_str.startswith("~")
      else session_str
  )
  client = xprof_client.get_client()
  if client.is_local_session(local_id):
    paths = sorted(client.select_paths(local_id))
    if not paths:
      raise FileNotFoundError(
          f"No XSpace trace files found for session {session_id!r}."
      )
    return shape_groups.compute_shape_groups_from_paths(
        paths,
        session_dir=pathlib.Path(paths[0]).parent,
        xspace_cls=xspace_cls,
        hlo_proto_cls=hlo_proto_cls,
    )
  return _load_remote_shape_groups(
      client,
      session_str,
      xspace_cls=xspace_cls,
      hlo_proto_cls=hlo_proto_cls,
      bypass_cache=bypass_cache,
  )


def _get_shape_grouped_hlo_stats(
    session_id: str,
    *,
    limit: int,
    sort_by: str,
    category_filter: str | None,
    include_nested: bool,
    group_by: str,
    bypass_cache: bool,
) -> str:
  """Computes and serializes shape-grouped HLO self-time statistics."""
  _validate_shape_options(
      limit=limit,
      sort_by=sort_by,
      category_filter=category_filter,
      include_nested=include_nested,
      group_by=group_by,
  )
  # Load descriptor sets before the session-read try block so a missing
  # descriptor file surfaces as FileNotFoundError (PATH_ERROR).
  xspace_cls = xplane_proto.xspace_class()
  hlo_proto_cls = shape_groups.hlo_proto_class()
  try:
    result = _load_shape_groups_result(
        session_id,
        xspace_cls=xspace_cls,
        hlo_proto_cls=hlo_proto_cls,
        bypass_cache=bypass_cache,
    )
  except FileNotFoundError:
    raise
  except (ValueError, OSError, RuntimeError) as e:
    logging.exception("Error computing shape groups for session %r", session_id)
    raise RuntimeError(
        f"Error fetching HLO shape groups for session {session_id!r}: {e!r}"
    ) from e

  all_groups = result["groups"]
  if limit > 0 and len(all_groups) > limit:
    result["groups"] = all_groups[:limit]
    result["groups_truncated"] = True
  else:
    result["groups_truncated"] = False
  return json.dumps(result, indent=2)


@decorators.cached(expire=86400)
def get_hlo_stats(
    session_id: str,
    *,
    limit: int = 20,
    sort_by: str = "self_time",
    category_filter: str | None = None,
    include_nested: bool = False,
    group_by: str | None = None,
    bypass_cache: bool = False,
) -> str:
  """Fetches detailed performance statistics for HLO operations.

  By default only top-level operations are returned. Nested operations, such
  as SparseCore ops inside a TensorCore offload op, have `rank` 0,
  `self_time_percent` 0 and a non-empty `parent_op_name`. Their time is spent
  on the SparseCore, not the TensorCore, so it is not part of the device time
  that top-level rows are ranked against; never add it to top-level rows.

  Args:
    session_id: The unique XProf session ID.
    limit: The maximum number of records to return. Defaults to 20.
    sort_by: The metric to sort by. Options: 'self_time', 'total_time',
      'occurrences', 'flops', 'bandwidth'. Defaults to 'self_time'.
    category_filter: Optional category name to filter operations.
    include_nested: Whether to also return nested operations, sorted together
      with top-level ones and marked by `parent_op_name`. Defaults to False.
    group_by: Optional grouping mode. When None (default), returns the standard
      per-operation HLO stats records without loading XSpace. When 'shape',
      groups positive-self-time XLA Ops events by layout-free HLO proto shape
      signature and returns unrounded millisecond distributions and population
      CoV variance flags. With 'shape', `limit=0` returns all groups, and
      `sort_by`, `category_filter`, and `include_nested` must stay at their
      defaults.
    bypass_cache: Whether to bypass cache and recompute metrics.

  Returns:
    A JSON-formatted string. On success this is an object whose `records`
    key holds the HLO operation statistics, sorted by `sort_by` and cut to
    `limit` rows. The object also has `truncated` (True if `limit` dropped
    rows), `total_records` (matching rows before `limit`),
    `top_level_records` (matching non-nested rows before `limit`),
    `returned_records`, and `total_self_time_ms_all_records` (self time of
    all matching top-level rows before `limit`; nested rows are excluded).
    Read totals from these fields, not by summing `records`. When the trace
    parses but contains no HLO-level operations, a Tier 2 envelope
    ``{"status": "NO_DATA", "records": [], ...}`` with zeroed truncation
    fields is returned instead, with exit code 0. When `group_by='shape'`,
    returns `groups` (sliced to `limit` when `limit > 0`), `groups_truncated`,
    and whole-session `group_count`, `high_variance_count`,
    `high_variance_groups`, `top_by_cov`, `top_by_cov_all`,
    `num_occurrences_gt1_count`, `shaped_*`, `unshaped_*`, and
    `total_self_time_ms` computed across all groups.

  Raises:
    FileNotFoundError: If `group_by='shape'` cannot find a required descriptor
      set or local trace file.
    RuntimeError: If fetching or parsing HLO stats fails.
    ValueError: If `group_by` is unsupported, or if `limit` or another option
      is invalid with `group_by='shape'`.
  """
  if group_by is not None:
    return _get_shape_grouped_hlo_stats(
        session_id,
        limit=limit,
        sort_by=sort_by,
        category_filter=category_filter,
        include_nested=include_nested,
        group_by=group_by,
        bypass_cache=bypass_cache,
    )

  fetch_errors: list[type[Exception]] = [ValueError, OSError, RuntimeError]

  client = xprof_client.get_client()
  fetch_kwargs: dict[str, Any] = dict(
      tool_name="hlo_stats.json",
      session_id=session_id,
      format="json",
      tqx="out:pb",
  )
  if bypass_cache:
    fetch_kwargs["bypass_cache"] = True

  try:
    result = client.fetch(**fetch_kwargs)
  except tuple(fetch_errors) as e:
    logging.exception("Error fetching HLO stats for session %s", session_id)
    raise RuntimeError(
        f"Error fetching HLO stats for session {session_id}: {e!r}"
    ) from e

  if result is None:
    raise RuntimeError(f"Failed to fetch hlo_stats for session {session_id}")

  if isinstance(result, tuple) and len(result) == 2:
    _, data = result
  else:
    data = result

  if not isinstance(data, (bytes, str)):
    raise RuntimeError(f"Unexpected data type returned: {type(data)}")

  extracted_records = _parse_hlo_stats_payload(
      data, category_filter=category_filter
  )
  num_nested = sum(1 for record in extracted_records if record.is_nested)
  empty_truncation = decorators.build_truncation_fields(
      total_records=0,
      returned_records=0,
      top_level_records=0,
      total_field="total_self_time_ms_all_records",
      total_value=0.0,
  )
  if not include_nested and num_nested:
    top_level = [record for record in extracted_records if not record.is_nested]
    if not top_level:
      return json.dumps(
          {
              "status": "NO_DATA",
              "message": (
                  f"Only nested operations ({num_nested}) matched for session"
                  f" {session_id!r}. Nested operations (e.g. SparseCore ops"
                  " inside a TensorCore offload op) are hidden by default;"
                  " pass --include_nested=True to list them."
              ),
              "records": [],
              **empty_truncation,
          },
          indent=2,
      )
    extracted_records = top_level
    # Report hidden rows on stderr, in the same style as the
    # `xprof-capture:` line.
    decorators.emit_stderr_note(
        f"xprof-note: hid {num_nested} nested operation(s) (e.g. SparseCore"
        " ops inside a TensorCore offload op; their time is SparseCore time,"
        " not TensorCore time). Pass --include_nested=True to list them.\n"
    )

  if not extracted_records:
    # An empty HLO stats table is a valid data outcome, not a path failure.
    # Raising FileNotFoundError here surfaces as PATH_ERROR (exit 3) and makes
    # agents pointlessly retry a path that is already readable.
    message = f"No HLO stats records found for session {session_id!r}."
    if category_filter:
      message += f" No operation matched category filter {category_filter!r}."
    return json.dumps(
        {
            "status": "NO_DATA",
            "message": message,
            "records": [],
            **empty_truncation,
            "guidance": (
                "The trace parsed successfully but contains no HLO-level"
                " operations. On traces captured with"
                " --xla_xprof_enable_custom_call_tracing=true, fine-grained"
                " bundle-level LLO tracing increases trace size and can"
                " overflow the hardware trace buffer, dropping the outer HLO"
                " Begin/End events. Tune the vtrace frequency"
                " (trace_best_effort_frequency / trace_guaranteed_frequency in"
                " xla_tpu_bundle_instrumentation_options), recapture with"
                " --xla_xprof_register_llo_debug_info=true alone, or use"
                " get_llo_analysis, get_llo_debug_string, and"
                " aggregate_xplane_events to analyze the kernel."
            ),
        },
        indent=2,
    )

  # Sort the records
  sort_key_map = {
      "self_time": lambda x: x.total_self_time_us,
      "total_time": lambda x: x.total_time_us,
      "occurrences": lambda x: x.occurrences,
      "flops": lambda x: x.flops,
      "bandwidth": lambda x: x.measured_memory_bw_gbs,
  }
  sort_fn = sort_key_map.get(
      sort_by.strip().lower(), lambda x: x.total_self_time_us
  )
  extracted_records.sort(key=sort_fn, reverse=True)

  # Totals come from every matching record, before `limit` drops any. Nested
  # rows are SparseCore time and never add to the top-level total.
  total_records = len(extracted_records)
  top_level_records = [
      record for record in extracted_records if not record.is_nested
  ]
  total_self_time_us = sum(
      record.total_self_time_us for record in top_level_records
  )
  if limit > 0:
    extracted_records = extracted_records[:limit]

  return json.dumps(
      {
          "records": [
              dataclasses.asdict(record) for record in extracted_records
          ],
          **decorators.build_truncation_fields(
              total_records=total_records,
              returned_records=len(extracted_records),
              top_level_records=len(top_level_records),
              total_field="total_self_time_ms_all_records",
              total_value=total_self_time_us / 1000.0,
          ),
      },
      indent=2,
  )
