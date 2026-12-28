"""Tool to create and query an events DB."""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
import pathlib
import pprint
import tempfile
import textwrap

import duckdb

from xprof.convert.events_db.python import pywrap_events_db_c_api as events_db
from xprof import version
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client

_CACHE_SUBDIR = "events_db"
_DB_FILENAME = "events.parquet"
_PERF_COUNTERS_FILENAME = "perf_counters.parquet"
_HLO_OPS_FILENAME = "hlo_ops.parquet"
_KEY_PATH = "path"
_KEY_SKIPPED = "skipped"
_MAX_DISPLAY_FILES = 10
_VERSION = "2"

# DuckDB SQL view names registered by `configure_readonly_connection`
# (distinct from the lowercase Parquet export keys on `events_db`).
_EVENTS_TABLE = "Events"
HLO_META_TABLE = "HloOpMeta"
PERF_COUNTER_TABLE = "PerfCounter"

# Leave `batch_size` unset (`None`) so the exporter applies the HLO op metadata
# streaming preset; `ParquetExportOptions` rejects `0`.
_PARQUET_OPTIONS = events_db.ParquetExportOptions(
    compression_type=events_db.ArrowCompressionType.ZSTD,
    compression_level=3,
)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class _EventsDbTablePaths:
  """Parquet file paths for the tables of a cached Events DB.

  Attributes:
    events: Path to the `Events` table Parquet file.
    perf_counters: Path to the `PerfCounter` table Parquet file.
    hlo_ops: Path to the `HloOpMeta` table Parquet file.
  """

  events: pathlib.Path
  perf_counters: pathlib.Path
  hlo_ops: pathlib.Path


def _table_paths_for(events_path: pathlib.Path) -> _EventsDbTablePaths:
  """Returns the Events DB Parquet paths rooted next to `events_path`."""
  cache_dir = events_path.parent
  return _EventsDbTablePaths(
      events=events_path,
      perf_counters=cache_dir / _PERF_COUNTERS_FILENAME,
      hlo_ops=cache_dir / _HLO_OPS_FILENAME,
  )


def _views(paths: _EventsDbTablePaths) -> tuple[tuple[str, pathlib.Path], ...]:
  return (
      (_EVENTS_TABLE, paths.events),
      (HLO_META_TABLE, paths.hlo_ops),
      (PERF_COUNTER_TABLE, paths.perf_counters),
  )


def _escape_sql_path(path: pathlib.Path) -> str:
  return str(path.resolve()).replace("'", "''")


def configure_readonly_connection(
    con: duckdb.DuckDBPyConnection,
    events_path: pathlib.Path,
    *,
    extra_allowed_paths: Sequence[pathlib.Path] = (),
) -> None:
  """Registers Events DB views on `con` and locks external filesystem access.

  Registers `Events`, `HloOpMeta`, and `PerfCounter` views over the Parquet
  files rooted next to `events_path`, restricts `allowed_paths` to those files
  plus `extra_allowed_paths`, disables external access, and locks configuration.

  Args:
    con: Open DuckDB connection to configure.
    events_path: Path to the cached `events.parquet` file.
    extra_allowed_paths: Additional paths to allow (for example, a temporary
      output file written by `COPY`).
  """
  allowed_paths: list[str] = []
  for view_name, table_path in _views(_table_paths_for(events_path)):
    escaped = _escape_sql_path(table_path)
    con.execute(
        f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}')"
    )
    allowed_paths.append(escaped)
  allowed_paths.extend(_escape_sql_path(path) for path in extra_allowed_paths)
  allowed_sql = ", ".join(f"'{path}'" for path in allowed_paths)
  con.execute(textwrap.dedent(f"""\
      SET allowed_paths = [{allowed_sql}];
      SET enable_external_access = false;
      SET lock_configuration = true;"""))


def _digest(*parts: str) -> str:
  """Returns a stable hash of `parts` for use in cache file or folder names."""
  hasher = hashlib.sha256()
  for part in parts:
    encoded = part.encode("utf-8")
    hasher.update(len(encoded).to_bytes(4, "big"))
    hasher.update(encoded)
  return hasher.hexdigest()


def _cache_path_for_create(source_path: pathlib.Path) -> pathlib.Path:
  path = source_path.expanduser().resolve()
  digest = _digest(
      version.__version__,
      _VERSION,
      str(path),
      str(path.stat().st_mtime_ns),
      str(path.stat().st_size),
  )
  return decorators.get_cache_dir() / _CACHE_SUBDIR / digest / _DB_FILENAME


def _cache_path_for_query(parent: pathlib.Path, query: str) -> pathlib.Path:
  return parent / f"{_digest(query)}.json"


def _create_multi_file_error(
    search_target: pathlib.Path, all_files: Sequence[str]
) -> NotImplementedError:
  displayed_files = pprint.pformat(all_files[:_MAX_DISPLAY_FILES], indent=2)
  truncation_msg = (
      f"\n... and {len(all_files) - _MAX_DISPLAY_FILES} more."
      if len(all_files) > _MAX_DISPLAY_FILES
      else ""
  )
  return NotImplementedError(
      f"Multiple ({len(all_files)}) trace files found in {search_target}:\n"
      f"{displayed_files}{truncation_msg}\n"
      "Multi-file Events DB generation is not supported yet. Please pass a "
      "single .xplane.pb or .xspace.pb file path directly."
  )


def _resolve_input_path(
    client: xprof_client.LocalXprofClient,
    source: str | None,
) -> pathlib.Path:
  """Resolves the input trace file path for the events DB."""
  if source and (source_path := pathlib.Path(source).expanduser()).is_file():
    search_target = source_path
  else:
    search_target = client.get_run_dir(source)

  input_path, *must_be_empty = client.get_xspace_paths(search_target)
  if must_be_empty:
    raise _create_multi_file_error(search_target, (input_path, *must_be_empty))
  return pathlib.Path(input_path)


def _to_json_str(path: pathlib.Path, skipped: bool) -> str:
  return json.dumps({_KEY_PATH: str(path), _KEY_SKIPPED: skipped})


def _create_events_db_impl(
    session_id: str | None = None,
    *,
    bypass_cache: bool = False,
) -> tuple[pathlib.Path, bool]:
  """Implementation of create_events_db."""
  client = xprof_client.get_client()
  source_path = _resolve_input_path(client, session_id)
  target_path = _cache_path_for_create(source_path)
  target_paths = _table_paths_for(target_path)
  if not bypass_cache and all(
      path.is_file() for _, path in _views(target_paths)
  ):
    return (target_path, True)

  target_path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(
      dir=target_path.parent,
      prefix=".events_db_build.",
  ) as tmp_dir:
    tmp_dir_path = pathlib.Path(tmp_dir)
    staged_events = tmp_dir_path / _DB_FILENAME
    staged_perf_counters = tmp_dir_path / _PERF_COUNTERS_FILENAME
    staged_hlo_ops = tmp_dir_path / _HLO_OPS_FILENAME
    events_db.xspace_to_parquet_tables(
        input_path=source_path,
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=staged_events,
                skip_if_empty=False,
            ),
            events_db.TableExport(
                table_name=events_db.PERF_COUNTERS_TABLE,
                output_path=staged_perf_counters,
                skip_if_empty=False,
            ),
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=staged_hlo_ops,
                skip_if_empty=False,
            ),
        ),
        options=_PARQUET_OPTIONS,
    )
    # Rename `events.parquet` last so it marks a completed three-table build.
    staged_perf_counters.replace(target_paths.perf_counters)
    staged_hlo_ops.replace(target_paths.hlo_ops)
    staged_events.replace(target_paths.events)

  return (target_path, False)


def create_events_db(
    session_id: str | None = None,
    *,
    bypass_cache: bool = False,
) -> str:
  """Converts an XProf XSpace to Events DB Parquet files.

  Exports the `Events`, `PerfCounter`, and `HloOpMeta` tables into a cached
  directory keyed by the input trace. Tables with zero rows are still written as
  empty Parquet files preserving their full schema. If all three files already
  exist and `bypass_cache` is `False`, creation is skipped and `skipped=True` is
  returned.

  Args:
    session_id: Session ID, logdir path, run directory, or direct `.xplane.pb` /
      `.xspace.pb` trace file. When `None`, resolves the default run from the
      configured logdir.
    bypass_cache: Whether to bypass cache and overwrite existing Parquet files.

  Returns:
    A JSON-formatted string containing:
      - path: Path to the generated or existing `events.parquet` file.
      - skipped: True if creation was skipped because all cached files already
        exist.
  """
  output_path, skipped = _create_events_db_impl(
      session_id, bypass_cache=bypass_cache
  )
  return _to_json_str(output_path, skipped)


def _extract_select_query(query: str | None) -> str:
  """Validates that `query` is a single SELECT statement and returns clean SQL."""
  if not query or not query.strip():
    raise ValueError("SQL query must not be empty.")
  try:
    statements = duckdb.extract_statements(query.strip())
  except duckdb.Error as e:
    raise ValueError(f"Invalid SQL query: {e!r}") from e

  # Queries containing only comments (e.g. "-- comment") or semicolons parse
  # without error but produce an empty statement list.
  if not statements:
    raise ValueError("SQL query must not be empty.")
  if len(statements) > 1:
    raise ValueError(
        f"Expected a single SQL statement, got {len(statements)} statements."
    )
  stmt = statements[0]
  if stmt.type != duckdb.StatementType.SELECT:
    raise ValueError(
        f"Only SELECT queries are allowed, got {stmt.type.name!r}."
    )
  return stmt.query


def _is_select_query(text: str) -> bool:
  """Returns True if `text` parses as a valid DuckDB SELECT statement."""
  try:
    _extract_select_query(text)
    return True
  except ValueError:
    return False


def _query_events_db_impl(
    session_id: str | None = None,
    query: str | None = None,
    *,
    bypass_cache: bool = False,
) -> tuple[pathlib.Path, bool]:
  """Implementation of query_events_db."""
  if (
      (not query or not query.strip())
      and session_id
      and _is_select_query(session_id)
  ):
    query, session_id = session_id, None

  clean_query = _extract_select_query(query)
  db_path, _ = _create_events_db_impl(session_id, bypass_cache=False)

  target_path = _cache_path_for_query(db_path.parent, clean_query)
  if target_path.exists() and not bypass_cache:
    return target_path, True

  target_path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(
      dir=target_path.parent,
      prefix=f".{target_path.name}.",
      suffix=".tmp",
      delete=False,
  ) as tmp_file:
    tmp_path = pathlib.Path(tmp_file.name)

  tmp_path_escaped = _escape_sql_path(tmp_path)

  try:
    with duckdb.connect(":memory:") as con:
      configure_readonly_connection(
          con, db_path, extra_allowed_paths=(tmp_path,)
      )
      # Define a temporary view first rather than interpolating `clean_query`
      # inside `COPY (...)`. `stmt.query` from `extract_statements()` retains
      # trailing semicolons and single-line `--` comments: inside `COPY (...)`,
      # a semicolon raises a syntax error (`COPY (SELECT ...;)`) and a trailing
      # `--` comment swallows the closing `) TO ...` clause. At the end of
      # `CREATE TEMP VIEW ... AS`, both are valid top-level SQL, and the
      # subsequent `COPY` statement remains completely static.
      view_name = f"QueryResult_{target_path.stem}"
      con.execute(f"CREATE TEMP VIEW {view_name} AS {clean_query}")
      con.execute(
          f"COPY (SELECT * FROM {view_name}) TO '{tmp_path_escaped}' "
          "(FORMAT JSON, ARRAY true, USE_TMP_FILE false)"
      )
    tmp_path.replace(target_path)
  finally:
    tmp_path.unlink(missing_ok=True)

  return target_path, False


def query_events_db(
    session_id: str | None = None,
    query: str | None = None,
    *,
    bypass_cache: bool = False,
) -> str:
  """Executes a SQL query against an XProf Events DB and saves results to JSON.

  Registers the cached Events DB Parquet files as SQL views named `Events`,
  `HloOpMeta`, and `PerfCounter` so queries can reference them directly. If the
  Parquet files do not exist yet, they are generated automatically. Example
  query:
  ```sql
  SELECT kernel_name, COUNT(*) FROM Events GROUP BY kernel_name
  ```

  Query results are cached in the events DB directory. If the query result
  already exists and `bypass_cache` is `False`, it is returned immediately
  with `skipped=True`. Note that `bypass_cache` only applies to the query
  result cache; it does not regenerate the underlying Events DB Parquet files.
  To force regeneration of the Parquet files themselves, use `create_events_db`
  with `bypass_cache=True`.

  Args:
    session_id: Session ID, logdir path, run directory, or direct `.xplane.pb` /
      `.xspace.pb` trace file. When `None`, the default run of the configured
      logdir is used. If `query` is empty and this argument is a single SQL
      `SELECT` statement, it is used as the query.
    query: SQL query to execute against the `Events`, `HloOpMeta`, or
      `PerfCounter` views. Must be non-empty unless supplied in `session_id`.
    bypass_cache: Whether to bypass the query result cache and re-execute the
      SQL query. Note that this does not regenerate the underlying Parquet
      database (use `create_events_db` with `bypass_cache=True` for that).

  Returns:
    A JSON-formatted string containing:
      - path: Path to the generated or existing JSON query result file.
      - skipped: True if query execution was skipped because the cached result
        already exists.
  """
  output_path, skipped = _query_events_db_impl(
      session_id, query, bypass_cache=bypass_cache
  )
  return _to_json_str(output_path, skipped)
