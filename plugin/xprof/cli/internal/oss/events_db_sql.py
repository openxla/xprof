"""Runs Events DB SQL for a local trace with DuckDB over parquet files."""

from collections.abc import Mapping
import json
import pathlib
from typing import Any

import duckdb

from xprof.cli.tools.oss import events_db_tool

# SQL dialect of `run_query`.
DIALECT = "duckdb"
# The parquet files hold one trace, so rows carry no host.
HOST_COLUMN = None
# Name of the `HloOpMeta` view that `run_query` defines.
HLO_META_TABLE = events_db_tool.HLO_META_TABLE
# Name of the `PerfCounter` view that `run_query` defines.
PERF_COUNTER_TABLE = events_db_tool.PERF_COUNTER_TABLE


def _create(session_id: str, *, bypass_cache: bool) -> str:
  """Creates the Events DB parquet files if needed; returns `events.parquet`."""
  created = json.loads(
      events_db_tool.create_events_db(session_id, bypass_cache=bypass_cache)
  )
  return str(created["path"])


def describe_source(
    session_id: str, *, bypass_cache: bool = False
) -> dict[str, Any]:
  """Returns where the trace's Events DB is.

  Args:
    session_id: Session ID, logdir path, run directory, or trace file.
    bypass_cache: Whether to rebuild the parquet files from the trace instead of
      reusing them.

  Returns:
    `events_db_path`, the path of the Events DB `events.parquet` file.
  """
  return {"events_db_path": _create(session_id, bypass_cache=bypass_cache)}


def run_query(
    session_id: str,
    sql: str,
    *,
    parameters: Mapping[str, str] | None = None,
    bypass_cache: bool = False,
) -> list[dict[str, Any]]:
  """Runs `sql` against `Events`, `HloOpMeta`, and `PerfCounter` views.

  The Events DB parquet files are created on first use and then reused, see
  `events_db_tool.create_events_db`.

  Args:
    session_id: Session ID, logdir path, run directory, or trace file.
    sql: A query over `Events`, `HloOpMeta`, or `PerfCounter`.
    parameters: Optional query parameters, referenced as `$name`.
    bypass_cache: Whether to rebuild the parquet files from the trace instead of
      reusing them.

  Returns:
    The result rows.
  """
  db_path = _create(session_id, bypass_cache=bypass_cache)
  with duckdb.connect(":memory:") as con:
    events_db_tool.configure_readonly_connection(con, pathlib.Path(db_path))
    cursor = con.execute(sql, dict(parameters) if parameters else None)
    columns = [d[0] for d in cursor.description or ()]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]
