# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import json
import os
import pathlib
import tempfile
from typing import Any, NoReturn
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from python.runfiles import runfiles

from xprof.convert.events_db.python import pywrap_events_db_c_api as events_db
from xprof.cli.internal import decorators
from xprof.cli.internal.oss import xprof_client
from xprof.cli.tools.oss import events_db_tool

_DEMO_TRACE_REL_PATH = (
    "org_xprof/xprof/demo/plugins/profile/v6e-4-training/"
    "t1v-n-9bfa07b4-w-0.xplane.pb"
)
_TEST_DATA_DIR = "org_xprof/xprof/convert/events_db/python/test_data"
_EVENTS_ONLY_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/test.xplane.pb"
_PERF_COUNTERS_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/perf_counters.xplane.pb"
_HLO_OPS_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/hlo_ops.xplane.pb"
_HLO_OPS_GPU_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/hlo_ops_gpu.xplane.pb"

_EXPECTED_TABLE_FILENAMES = (
    "events.parquet",
    "hlo_ops.parquet",
    "perf_counters.parquet",
)

_EXPECTED_PERF_COUNTER_SCHEMA = (
    ("device", "VARCHAR"),
    ("counter_name", "VARCHAR"),
    ("timestamp_ns", "BIGINT"),
    ("self_time_ns", "DOUBLE"),
    ("double_value", "DOUBLE"),
    ("uint64_value", "UBIGINT"),
    ("int64_value", "BIGINT"),
    ("unit", "VARCHAR"),
)

_EXPECTED_HLO_OP_META_SCHEMA = (
    ("module_name", "VARCHAR"),
    ("module_id", "UBIGINT"),
    ("op_fingerprint", "UBIGINT"),
    ("op_name", "VARCHAR"),
    ("dedup_op_name", "VARCHAR"),
    ("op_fulltext", "VARCHAR"),
    ("tf_op_name", "VARCHAR"),
    ("tf_op_type", "VARCHAR"),
    ("source_line", "VARCHAR"),
    ("op_category", "VARCHAR"),
    ("flops", "UBIGINT"),
    ("bytes_accessed", "UBIGINT"),
    ("hbm_bytes_read", "UBIGINT"),
    ("hbm_bytes_write", "UBIGINT"),
    ("cmem_bytes_read", "UBIGINT"),
    ("cmem_bytes_write", "UBIGINT"),
    ("vmem_bytes_read", "UBIGINT"),
    ("vmem_bytes_write", "UBIGINT"),
    ("precision_bits", "UINTEGER"),
    ("input_shapes", "VARCHAR[]"),
    ("output_shapes", "VARCHAR[]"),
    ("backend_config", "VARCHAR"),
    ("device_flops", "UBIGINT"),
    ("computational_primitive_bitwidth", "UINTEGER"),
    ("input_bitwidths", "UINTEGER[]"),
)

_HLO_OP_META_NON_GPU_MEMORY_COLUMNS = (
    "cmem_bytes_read",
    "cmem_bytes_write",
    "vmem_bytes_read",
    "vmem_bytes_write",
)

_HLO_OP_META_COST_COLUMNS = (
    "flops",
    "bytes_accessed",
    "hbm_bytes_read",
    "hbm_bytes_write",
    *_HLO_OP_META_NON_GPU_MEMORY_COLUMNS,
    "device_flops",
    "computational_primitive_bitwidth",
    "input_bitwidths",
)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class _CachedParquetBytes:
  events: bytes
  perf_counters: bytes
  hlo_ops: bytes


_PARQUET_MAGIC = b"PAR1"


_STALE_SENTINELS = _CachedParquetBytes(
    events=b"PAR1_STALE_EVENTS_PAR1",
    perf_counters=b"PAR1_STALE_PERF_COUNTERS_PAR1",
    hlo_ops=b"PAR1_STALE_HLO_OPS_PAR1",
)

_PREEXISTING_SENTINELS = _CachedParquetBytes(
    events=b"PAR1_PREEXISTING_EVENTS_PAR1",
    perf_counters=b"PAR1_PREEXISTING_PERF_COUNTERS_PAR1",
    hlo_ops=b"PAR1_PREEXISTING_HLO_OPS_PAR1",
)


@functools.cache
def _load_runfile_bytes(rel_path: str) -> bytes:
  runfiles_resolver = runfiles.Create()
  trace_file = runfiles_resolver.Rlocation(rel_path)
  if not trace_file or not os.path.exists(trace_file):
    raise FileNotFoundError(
        f"Test fixture not found via runfiles: {rel_path!r}"
    )
  return pathlib.Path(trace_file).read_bytes()


def _trace_bytes() -> bytes:
  return _load_runfile_bytes(_DEMO_TRACE_REL_PATH)


@functools.cache
def _parquet_table_bytes() -> _CachedParquetBytes:
  with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_path = pathlib.Path(tmp_dir)
    trace_path = tmp_path / "trace.xplane.pb"
    staged = events_db_tool._table_paths_for(
        tmp_path / events_db_tool._DB_FILENAME
    )
    trace_path.write_bytes(_trace_bytes())
    events_db.xspace_to_parquet_tables(
        input_path=trace_path,
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=staged.events,
                skip_if_empty=False,
            ),
            events_db.TableExport(
                table_name=events_db.PERF_COUNTERS_TABLE,
                output_path=staged.perf_counters,
                skip_if_empty=False,
            ),
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=staged.hlo_ops,
                skip_if_empty=False,
            ),
        ),
        options=events_db_tool._PARQUET_OPTIONS,
    )
    return _CachedParquetBytes(
        events=staged.events.read_bytes(),
        perf_counters=staged.perf_counters.read_bytes(),
        hlo_ops=staged.hlo_ops.read_bytes(),
    )


def _seed_cached_tables(
    events_path: pathlib.Path, blobs: _CachedParquetBytes
) -> None:
  table_paths = events_db_tool._table_paths_for(events_path)
  events_path.parent.mkdir(parents=True, exist_ok=True)
  table_paths.events.write_bytes(blobs.events)
  table_paths.perf_counters.write_bytes(blobs.perf_counters)
  table_paths.hlo_ops.write_bytes(blobs.hlo_ops)


def _read_cached_tables(
    events_path: pathlib.Path,
) -> _CachedParquetBytes:
  table_paths = events_db_tool._table_paths_for(events_path)
  return _CachedParquetBytes(
      events=table_paths.events.read_bytes(),
      perf_counters=table_paths.perf_counters.read_bytes(),
      hlo_ops=table_paths.hlo_ops.read_bytes(),
  )


def _parquet_freshness_error(*, blob: bytes, stale: bytes) -> str | None:
  if blob == stale:
    return "matched stale sentinel"
  if not (blob.startswith(_PARQUET_MAGIC) and blob.endswith(_PARQUET_MAGIC)):
    return "missing PAR1 magic bytes"
  return None


def _freshness_errors(
    *, blobs: _CachedParquetBytes, stale: _CachedParquetBytes
) -> Mapping[str, str]:
  checks = (
      ("events", blobs.events, stale.events),
      ("perf_counters", blobs.perf_counters, stale.perf_counters),
      ("hlo_ops", blobs.hlo_ops, stale.hlo_ops),
  )
  errors: dict[str, str] = {}
  for name, blob, stale_blob in checks:
    error = _parquet_freshness_error(blob=blob, stale=stale_blob)
    if error is not None:
      errors[name] = error
  return errors


def _failing_export(
    *,
    input_path: object,
    tables: Sequence[events_db.TableExport],
    options: object = None,
    hlo_ops_writer: object = None,
) -> NoReturn:
  del input_path, options, hlo_ops_writer
  pathlib.Path(os.fspath(tables[0].output_path)).write_bytes(b"PARTIAL")
  pathlib.Path(os.fspath(tables[1].output_path)).write_bytes(b"PARTIAL")
  raise RuntimeError("export failed")


def _run_query(source: str | pathlib.Path, query: str) -> list[dict[str, Any]]:
  response = json.loads(
      events_db_tool.query_events_db(session_id=str(source), query=query)
  )
  return json.loads(
      pathlib.Path(response[events_db_tool._KEY_PATH]).read_text(
          encoding="utf-8"
      )
  )


def _non_null_counts(
    source: pathlib.Path, view_name: str, columns: Sequence[str]
) -> dict[str, int]:
  select_list = ", ".join(f"COUNT({col}) AS {col}" for col in columns)
  return _run_query(source, f"SELECT {select_list} FROM {view_name}")[0]


class OssCreateEventsDbToolTest(parameterized.TestCase):
  """Tests for create_events_db tool in OSS mode."""

  def setUp(self) -> None:
    super().setUp()
    self._root = pathlib.Path(self.create_tempdir().full_path)
    self._cache_dir = self._root / "cache"
    self._cache_dir.mkdir()
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache_dir", return_value=self._cache_dir
        )
    )

    # 1. Directory with a single trace file
    self._single_dir = self._root / "single_run"
    self._single_dir.mkdir()
    self._single_trace = self._single_dir / "trace.xplane.pb"
    self._single_trace.write_bytes(_trace_bytes())

    # 2. Directory with multiple trace files (worker0 invalid, worker1 valid)
    self._multi_dir = self._root / "multi_run"
    self._multi_dir.mkdir()
    (self._multi_dir / "worker0.xplane.pb").write_bytes(b"invalid_proto_bytes")
    self._multi_worker1 = self._multi_dir / "worker1.xplane.pb"
    self._multi_worker1.write_bytes(_trace_bytes())

    # 3. Empty directory
    self._empty_dir = self._root / "empty_run"
    self._empty_dir.mkdir()

    # 4. TensorBoard logdir structure with session "session_1"
    self._logdir = self._root / "tb_logdir"
    self._session_dir = self._logdir / "plugins" / "profile" / "session_1"
    self._session_dir.mkdir(parents=True)
    (self._session_dir / "trace.xplane.pb").write_bytes(_trace_bytes())
    xprof_client.get_client().set_logdir(str(self._logdir))

    self._logdirs: Mapping[str, str | None] = {
        "configured": str(self._logdir),
        "none": None,
    }
    self._sources: Mapping[str, str | None] = {
        "file": str(self._single_trace),
        "single_dir": str(self._single_dir),
        "specific_file_in_multi_dir": str(self._multi_worker1),
        "multi_dir": str(self._multi_dir),
        "session_id": "session_1",
        "empty_dir": str(self._empty_dir),
        "nonexistent": str(self._root / "does_not_exist"),
        "none": None,
    }
    self._expected_sources: Mapping[str, pathlib.Path] = {
        "file": self._single_trace,
        "single_dir": self._single_trace,
        "specific_file_in_multi_dir": self._multi_worker1,
        "session_id": self._session_dir / "trace.xplane.pb",
        "none": self._session_dir / "trace.xplane.pb",
    }

  def tearDown(self) -> None:
    xprof_client.get_client().set_logdir(None)
    super().tearDown()

  @parameterized.named_parameters(
      dict(
          testcase_name="below_display_limit",
          num_files=3,
          expected_substrings=(
              "Multiple (3) trace files found in /test/search/dir:",
              "file_000.xplane.pb",
              "file_002.xplane.pb",
              "Multi-file Events DB generation is not supported yet.",
          ),
          excluded_substrings=("... and",),
      ),
      dict(
          testcase_name="exact_display_limit",
          num_files=10,
          expected_substrings=(
              "Multiple (10) trace files found in /test/search/dir:",
              "file_000.xplane.pb",
              "file_009.xplane.pb",
              "Multi-file Events DB generation is not supported yet.",
          ),
          excluded_substrings=("... and",),
      ),
      dict(
          testcase_name="exceeds_display_limit_truncates",
          num_files=12,
          expected_substrings=(
              "Multiple (12) trace files found in /test/search/dir:",
              "file_009.xplane.pb",
              "... and 2 more.",
          ),
          excluded_substrings=("file_010.xplane.pb", "file_011.xplane.pb"),
      ),
  )
  def test_create_multi_file_error_formatting(
      self,
      num_files: int,
      expected_substrings: Sequence[str],
      excluded_substrings: Sequence[str],
  ) -> None:
    files = tuple(
        f"/test/search/dir/file_{i:03d}.xplane.pb" for i in range(num_files)
    )
    err = events_db_tool._create_multi_file_error(
        pathlib.Path("/test/search/dir"), files
    )
    msg = str(err)

    self.assertIsInstance(err, NotImplementedError)
    self.assertContainsInOrder(expected_substrings, msg)
    self.assertEmpty([s for s in excluded_substrings if s in msg])

  @parameterized.named_parameters(
      dict(
          testcase_name="from_file",
          source_key="file",
          prepopulate=False,
          bypass_cache=False,
      ),
      dict(
          testcase_name="from_single_dir",
          source_key="single_dir",
          prepopulate=False,
          bypass_cache=False,
      ),
      dict(
          testcase_name="from_session_id_via_logdir",
          source_key="session_id",
          prepopulate=False,
          bypass_cache=False,
      ),
      dict(
          testcase_name="from_specific_file_in_multi_trace_dir",
          source_key="specific_file_in_multi_dir",
          prepopulate=False,
          bypass_cache=False,
      ),
      dict(
          testcase_name="from_none_source_via_logdir",
          source_key="none",
          prepopulate=False,
          bypass_cache=False,
      ),
      dict(
          testcase_name="regenerates_existing_file_when_bypass_cache_true",
          source_key="file",
          prepopulate=True,
          bypass_cache=True,
      ),
  )
  def test_create_events_db_generates_parquet(
      self,
      source_key: str,
      prepopulate: bool,
      bypass_cache: bool,
  ) -> None:
    session_id = self._sources[source_key]
    expected_source = self._expected_sources[source_key]
    expected_path = events_db_tool._cache_path_for_create(expected_source)
    if prepopulate:
      _seed_cached_tables(expected_path, _STALE_SENTINELS)

    raw_res = events_db_tool.create_events_db(
        session_id=session_id,
        bypass_cache=bypass_cache,
    )
    res = json.loads(raw_res)

    self.assertEqual(
        res,
        {
            events_db_tool._KEY_PATH: str(expected_path),
            events_db_tool._KEY_SKIPPED: False,
        },
    )
    self.assertEmpty(
        _freshness_errors(
            blobs=_read_cached_tables(expected_path),
            stale=_STALE_SENTINELS,
        )
    )
    self.assertCountEqual(
        [path.name for path in expected_path.parent.iterdir()],
        _EXPECTED_TABLE_FILENAMES,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="from_file",
          source_key="file",
      ),
      dict(
          testcase_name="from_single_dir",
          source_key="single_dir",
      ),
      dict(
          testcase_name="from_session_id_via_logdir",
          source_key="session_id",
      ),
      dict(
          testcase_name="from_specific_file_in_multi_dir",
          source_key="specific_file_in_multi_dir",
      ),
      dict(
          testcase_name="from_none_source_via_logdir",
          source_key="none",
      ),
  )
  def test_create_events_db_skips_existing_parquet(
      self, source_key: str
  ) -> None:
    session_id = self._sources[source_key]
    expected_source = self._expected_sources[source_key]
    expected_path = events_db_tool._cache_path_for_create(expected_source)
    _seed_cached_tables(expected_path, _PREEXISTING_SENTINELS)

    raw_res = events_db_tool.create_events_db(
        session_id=session_id,
        bypass_cache=False,
    )
    res = json.loads(raw_res)

    self.assertEqual(
        res,
        {
            events_db_tool._KEY_PATH: str(expected_path),
            events_db_tool._KEY_SKIPPED: True,
        },
    )
    self.assertEqual(_read_cached_tables(expected_path), _PREEXISTING_SENTINELS)

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_events",
          missing_filename=events_db_tool._DB_FILENAME,
      ),
      dict(
          testcase_name="missing_perf_counters",
          missing_filename=events_db_tool._PERF_COUNTERS_FILENAME,
      ),
      dict(
          testcase_name="missing_hlo_ops",
          missing_filename=events_db_tool._HLO_OPS_FILENAME,
      ),
  )
  def test_create_events_db_rebuilds_when_table_missing(
      self, missing_filename: str
  ) -> None:
    expected_path = events_db_tool._cache_path_for_create(self._single_trace)
    _seed_cached_tables(expected_path, _STALE_SENTINELS)
    (expected_path.parent / missing_filename).unlink()

    res = json.loads(
        events_db_tool.create_events_db(
            session_id=str(self._single_trace),
            bypass_cache=False,
        )
    )

    self.assertFalse(res[events_db_tool._KEY_SKIPPED])
    self.assertEmpty(
        _freshness_errors(
            blobs=_read_cached_tables(expected_path),
            stale=_STALE_SENTINELS,
        )
    )

  def test_cache_path_changes_when_version_changes(self) -> None:
    path_v2 = events_db_tool._cache_path_for_create(self._single_trace)
    with mock.patch.object(events_db_tool, "_VERSION", "1"):
      path_v1 = events_db_tool._cache_path_for_create(self._single_trace)

    self.assertNotEqual(path_v2, path_v1)

  def test_create_events_db_failure_leaves_cold_cache_empty(self) -> None:
    expected_path = events_db_tool._cache_path_for_create(self._single_trace)
    with mock.patch.object(
        events_db,
        "xspace_to_parquet_tables",
        autospec=True,
        side_effect=_failing_export,
    ):
      with self.assertRaisesRegex(RuntimeError, "export failed"):
        events_db_tool.create_events_db(session_id=str(self._single_trace))

    self.assertEmpty(list(expected_path.parent.iterdir()))

  def test_create_events_db_failure_preserves_existing_cache(self) -> None:
    expected_path = events_db_tool._cache_path_for_create(self._single_trace)
    _seed_cached_tables(expected_path, _PREEXISTING_SENTINELS)
    with mock.patch.object(
        events_db,
        "xspace_to_parquet_tables",
        autospec=True,
        side_effect=_failing_export,
    ):
      with self.assertRaisesRegex(RuntimeError, "export failed"):
        events_db_tool.create_events_db(
            session_id=str(self._single_trace), bypass_cache=True
        )

    self.assertEqual(_read_cached_tables(expected_path), _PREEXISTING_SENTINELS)
    self.assertCountEqual(
        [path.name for path in expected_path.parent.iterdir()],
        _EXPECTED_TABLE_FILENAMES,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_dir_raises_file_not_found",
          source_key="empty_dir",
          logdir_key="configured",
          expected_exception=FileNotFoundError,
          expected_regex=r"No \.xplane\.pb or \.xspace\.pb files found",
      ),
      dict(
          testcase_name="nonexistent_path_raises_file_not_found",
          source_key="nonexistent",
          logdir_key="configured",
          expected_exception=FileNotFoundError,
          expected_regex=r"not found",
      ),
      dict(
          testcase_name="no_source_and_no_logdir_raises_value_error",
          source_key="none",
          logdir_key="none",
          expected_exception=ValueError,
          expected_regex=r"Logdir not set",
      ),
      dict(
          testcase_name="multi_trace_dir_raises_not_implemented_error",
          source_key="multi_dir",
          logdir_key="configured",
          expected_exception=NotImplementedError,
          expected_regex=r"Multiple \(2\) trace files found",
      ),
  )
  def test_create_events_db_raises_error(
      self,
      source_key: str,
      logdir_key: str,
      expected_exception: type[Exception],
      expected_regex: str,
  ) -> None:
    xprof_client.get_client().set_logdir(self._logdirs[logdir_key])
    session_id = self._sources[source_key]

    with self.assertRaisesRegex(expected_exception, expected_regex):
      events_db_tool.create_events_db(
          session_id=session_id,
          bypass_cache=False,
      )


class OssQueryEventsDbToolTest(parameterized.TestCase):
  """Tests for query_events_db tool in OSS mode."""

  def setUp(self) -> None:
    super().setUp()
    self._root = pathlib.Path(self.create_tempdir().full_path)
    self._cache_dir = self._root / "cache"
    self._cache_dir.mkdir()
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache_dir", return_value=self._cache_dir
        )
    )

    # 1. Directory with a single trace file
    self._single_dir = self._root / "single_run"
    self._single_dir.mkdir()
    self._single_trace = self._single_dir / "trace.xplane.pb"
    self._single_trace.write_bytes(_trace_bytes())

    # 2. TensorBoard logdir structure with session "session_1"
    self._logdir = self._root / "tb_logdir"
    self._session_dir = self._logdir / "plugins" / "profile" / "session_1"
    self._session_dir.mkdir(parents=True)
    self._session_trace = self._session_dir / "trace.xplane.pb"
    self._session_trace.write_bytes(_trace_bytes())
    xprof_client.get_client().set_logdir(str(self._logdir))

    # Pre-populate cached Parquet files to avoid redundant C++ XSpace-to-Parquet
    # conversions across query test cases.
    for trace_path in (self._single_trace, self._session_trace):
      cache_path = events_db_tool._cache_path_for_create(trace_path)
      _seed_cached_tables(cache_path, _parquet_table_bytes())
    self._single_db_path = events_db_tool._cache_path_for_create(
        self._single_trace
    )
    self._single_table_paths = events_db_tool._table_paths_for(
        self._single_db_path
    )

    # 3. Unauthorized files for security sandbox tests
    self._secret_file = self._root / "secret.txt"
    self._secret_file.write_text("top_secret_data", encoding="utf-8")
    self._exfil_file = self._root / "exfil.json"

  def tearDown(self) -> None:
    xprof_client.get_client().set_logdir(None)
    super().tearDown()

  def _write_fixture(self, rel_path: str) -> pathlib.Path:
    trace_path = self._root / pathlib.PurePosixPath(rel_path).name
    trace_path.write_bytes(_load_runfile_bytes(rel_path))
    return trace_path

  @parameterized.named_parameters(
      dict(testcase_name="empty", query=""),
      dict(testcase_name="whitespace", query="   \n\t  "),
      dict(testcase_name="only_line_comment", query="-- just a comment"),
      dict(testcase_name="only_block_comment", query="/* block comment */"),
      dict(testcase_name="only_semicolons", query=";;;"),
  )
  def test_query_events_db_raises_value_error_for_empty_query(
      self, query: str
  ) -> None:
    with self.assertRaisesRegex(ValueError, "SQL query must not be empty"):
      events_db_tool.query_events_db(
          session_id=str(self._single_trace),
          query=query,
      )

  def test_query_events_db_with_real_duckdb_counts_events(self) -> None:
    raw_res = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query="SELECT count(*) AS total_count FROM Events",
    )
    res = json.loads(raw_res)
    self.assertIn(events_db_tool._KEY_PATH, res)
    self.assertFalse(res[events_db_tool._KEY_SKIPPED])
    res_file = pathlib.Path(res[events_db_tool._KEY_PATH])
    self.assertTrue(res_file.is_file())

    data = json.loads(res_file.read_text(encoding="utf-8"))
    self.assertLen(data, 1)
    self.assertIn("total_count", data[0])
    self.assertGreater(data[0]["total_count"], 0)

  def test_query_events_db_caches_and_skips_duplicate_query(self) -> None:
    raw_res1 = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query="SELECT count(*) AS total_count FROM Events",
    )
    res1 = json.loads(raw_res1)
    self.assertFalse(res1[events_db_tool._KEY_SKIPPED])

    raw_res2 = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query="SELECT count(*) AS total_count FROM Events",
        bypass_cache=False,
    )
    res2 = json.loads(raw_res2)
    self.assertEqual(
        res1[events_db_tool._KEY_PATH], res2[events_db_tool._KEY_PATH]
    )
    self.assertTrue(res2[events_db_tool._KEY_SKIPPED])

    raw_res3 = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query="SELECT count(*) AS total_count FROM Events",
        bypass_cache=True,
    )
    res3 = json.loads(raw_res3)
    self.assertEqual(
        res1[events_db_tool._KEY_PATH], res3[events_db_tool._KEY_PATH]
    )
    self.assertFalse(res3[events_db_tool._KEY_SKIPPED])

  def test_query_events_db_generates_missing_parquet_automatically(
      self,
  ) -> None:
    self._single_table_paths.events.unlink()
    self._single_table_paths.perf_counters.unlink()
    self._single_table_paths.hlo_ops.unlink()

    data = _run_query(self._single_trace, "SELECT category FROM Events LIMIT 3")
    self.assertEqual(
        (
            self._single_table_paths.events.is_file(),
            self._single_table_paths.perf_counters.is_file(),
            self._single_table_paths.hlo_ops.is_file(),
        ),
        (True, True, True),
    )
    self.assertNotEmpty(data)
    self.assertIn("category", data[0])

  def test_query_events_db_reads_perf_counters(self) -> None:
    trace_path = self._write_fixture(_PERF_COUNTERS_TRACE_REL_PATH)

    rows = _run_query(
        trace_path,
        "SELECT device, counter_name, timestamp_ns, self_time_ns,"
        " double_value, uint64_value, int64_value, unit"
        " FROM PerfCounter ORDER BY device, counter_name",
    )

    self.assertEqual(
        rows,
        [
            {
                "device": "cpu",
                "counter_name": "cpu_utilization",
                "timestamp_ns": 2000,
                "self_time_ns": 1000.0,
                "double_value": 42.5,
                "uint64_value": None,
                "int64_value": None,
                "unit": "pct",
            },
            {
                "device": "gpu:0",
                "counter_name": "sm_cycles",
                "timestamp_ns": 3000,
                "self_time_ns": 0.0,
                "double_value": None,
                "uint64_value": 1000,
                "int64_value": None,
                "unit": "count",
            },
        ],
    )

  def test_query_events_db_reads_hlo_ops_without_gpu_cost_columns(self) -> None:
    trace_path = self._write_fixture(_HLO_OPS_TRACE_REL_PATH)

    rows = _run_query(
        trace_path,
        "SELECT module_name, op_name, dedup_op_name, tf_op_type, tf_op_name,"
        " source_line, input_shapes, output_shapes"
        " FROM HloOpMeta ORDER BY op_name",
    )
    rows_by_op = {row["op_name"]: row for row in rows}

    self.assertEqual(
        {
            "op_names": [row["op_name"] for row in rows],
            "module_names": {row["module_name"] for row in rows},
            "lhs_input_shapes": rows_by_op["lhs"]["input_shapes"],
        },
        {
            "op_names": ["lhs", "prod", "rhs", "sum"],
            "module_names": {"sample_module(42)"},
            "lhs_input_shapes": None,
        },
    )
    self.assertEqual(
        rows_by_op["sum"],
        {
            "module_name": "sample_module(42)",
            "op_name": "sum",
            "dedup_op_name": "sum_dedup",
            "tf_op_type": "AddV2",
            "tf_op_name": "layer/add",
            "source_line": "model.py:12",
            "input_shapes": ["f32[2,2]", "f32[2,2]"],
            "output_shapes": ["f32[2,2]"],
        },
    )
    self.assertEqual(
        _non_null_counts(trace_path, "HloOpMeta", _HLO_OP_META_COST_COLUMNS),
        dict.fromkeys(_HLO_OP_META_COST_COLUMNS, 0),
    )

  def test_query_events_db_reads_hlo_ops_gpu_cost_columns(self) -> None:
    trace_path = self._write_fixture(_HLO_OPS_GPU_TRACE_REL_PATH)

    rows = _run_query(
        trace_path,
        "SELECT op_name, flops, bytes_accessed, device_flops,"
        " computational_primitive_bitwidth, input_bitwidths,"
        " hbm_bytes_read, hbm_bytes_write"
        " FROM HloOpMeta ORDER BY op_name",
    )
    rows_by_op = {row["op_name"]: row for row in rows}

    self.assertLen(rows, 4)
    self.assertEqual(
        _non_null_counts(
            trace_path, "HloOpMeta", _HLO_OP_META_NON_GPU_MEMORY_COLUMNS
        ),
        dict.fromkeys(_HLO_OP_META_NON_GPU_MEMORY_COLUMNS, 0),
    )
    self.assertEqual(
        rows_by_op["sum"],
        {
            "op_name": "sum",
            "flops": 12,
            "bytes_accessed": 48,
            "device_flops": 12,
            "computational_primitive_bitwidth": 0,
            "input_bitwidths": [32, 32],
            "hbm_bytes_read": 32,
            "hbm_bytes_write": 16,
        },
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="perf_counter",
          view_name="PerfCounter",
          expected_schema=_EXPECTED_PERF_COUNTER_SCHEMA,
      ),
      dict(
          testcase_name="hlo_op_meta",
          view_name="HloOpMeta",
          expected_schema=_EXPECTED_HLO_OP_META_SCHEMA,
      ),
  )
  def test_query_events_db_empty_table_preserves_schema(
      self,
      view_name: str,
      expected_schema: Sequence[tuple[str, str]],
  ) -> None:
    trace_path = self._write_fixture(_EVENTS_ONLY_TRACE_REL_PATH)

    count_rows = _run_query(
        trace_path, f"SELECT COUNT(*) AS row_count FROM {view_name}"
    )
    schema_rows = _run_query(
        trace_path,
        "SELECT column_name, data_type FROM information_schema.columns"
        f" WHERE table_name = '{view_name}' ORDER BY ordinal_position",
    )

    self.assertEqual(count_rows, [{"row_count": 0}])
    self.assertEqual(
        [(row["column_name"], row["data_type"]) for row in schema_rows],
        list(expected_schema),
    )

  def test_query_events_db_joins_events_and_hlo_op_meta_on_demo_trace(
      self,
  ) -> None:
    rows = _run_query(
        self._single_trace,
        "SELECT COUNT(*) AS matched"
        " FROM Events AS E"
        " INNER JOIN (SELECT DISTINCT module_name, op_name FROM HloOpMeta)"
        " AS HOM"
        " ON E.hlo_module = HOM.module_name AND E.hlo_op = HOM.op_name"
        " WHERE E.category = 'XLA Ops'",
    )

    self.assertGreater(rows[0]["matched"], 0)

  def test_query_events_db_reads_perf_counters_on_demo_trace(self) -> None:
    rows = _run_query(
        self._single_trace,
        "SELECT COUNT(*) AS row_count FROM PerfCounter",
    )

    self.assertGreater(rows[0]["row_count"], 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_positional_sql",
          args=("SELECT count(*) AS c FROM Events",),
      ),
      dict(
          testcase_name="single_positional_sql_with_leading_comment",
          args=("/* header */ SELECT count(*) AS c FROM Events",),
      ),
      dict(
          testcase_name="single_positional_sql_with_trailing_comment",
          args=("SELECT count(*) AS c FROM Events -- trailing comment",),
      ),
      dict(
          testcase_name="single_positional_sql_with_semicolon_and_comment",
          args=("SELECT count(*) AS c FROM Events; -- trailing comment",),
      ),
      dict(
          testcase_name="single_positional_from_first_sql",
          args=("FROM Events SELECT count(*) AS c",),
      ),
      dict(
          testcase_name="single_positional_sql_with_empty_second_arg",
          args=("SELECT count(*) AS c FROM Events", ""),
      ),
      dict(
          testcase_name="query_as_second_positional",
          args=("session_1", "SELECT count(*) AS c FROM Events"),
      ),
  )
  def test_query_events_db_positional_arguments_resolution(
      self, args: Sequence[str | None]
  ) -> None:
    raw_res = events_db_tool.query_events_db(*args)
    res = json.loads(raw_res)
    data = json.loads(
        pathlib.Path(res[events_db_tool._KEY_PATH]).read_text(encoding="utf-8")
    )
    self.assertLen(data, 1)
    self.assertGreater(data[0]["c"], 0)

  def test_query_events_db_raises_error_on_invalid_sql(self) -> None:
    with self.assertRaises(Exception):
      events_db_tool.query_events_db(
          session_id=str(self._single_trace),
          query="SELECT * FROM TableThatDoesNotExist",
      )

  def test_query_events_db_preserves_order_by(self) -> None:
    raw_res = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query="SELECT start_ns FROM Events ORDER BY start_ns DESC",
    )
    res = json.loads(raw_res)
    data = json.loads(
        pathlib.Path(res[events_db_tool._KEY_PATH]).read_text(encoding="utf-8")
    )

    self.assertNotEmpty(data)
    keys = [row["start_ns"] for row in data]
    self.assertEqual(keys, sorted(keys, reverse=True))

  def test_query_events_db_serializes_sql_data_types(self) -> None:
    raw_res = events_db_tool.query_events_db(
        session_id=str(self._single_trace),
        query=(
            "SELECT 123.45::DECIMAL(10,2) AS dec_val, "
            "DATE '2026-09-16' AS date_val, "
            "INTERVAL 10 SECOND AS duration_val, "
            "'sample_bytes'::BLOB AS blob_val"
        ),
    )
    res = json.loads(raw_res)
    data = json.loads(
        pathlib.Path(res[events_db_tool._KEY_PATH]).read_text(encoding="utf-8")
    )
    self.assertLen(data, 1)
    row = data[0]
    self.assertAlmostEqual(row["dec_val"], 123.45)
    self.assertEqual(row["date_val"], "2026-09-16")
    self.assertEqual(row["duration_val"], "00:00:10")
    self.assertEqual(row["blob_val"], "sample_bytes")

  @parameterized.named_parameters(
      dict(
          testcase_name="read_unauthorized_file_via_read_text",
          query_template="SELECT * FROM read_text('{secret}')",
          error_regex="Permission Error",
      ),
      dict(
          testcase_name="read_unauthorized_file_via_read_csv",
          query_template="SELECT * FROM read_csv('{secret}')",
          error_regex="Permission Error",
      ),
      dict(
          testcase_name="copy_breakout_to_unauthorized_file",
          query_template="SELECT 1) TO '{exfil}' (FORMAT JSON, ARRAY true); --",
          error_regex="Invalid SQL query",
      ),
      dict(
          testcase_name="copy_breakout_to_cached_parquet_db",
          query_template=(
              "SELECT 1) TO '{db_path}' (FORMAT JSON, ARRAY true); --"
          ),
          error_regex="Invalid SQL query",
      ),
      dict(
          testcase_name="copy_breakout_to_cached_perf_counters_db",
          query_template=(
              "SELECT 1) TO '{perf_counters_path}'"
              " (FORMAT JSON, ARRAY true); --"
          ),
          error_regex="Invalid SQL query",
      ),
      dict(
          testcase_name="copy_breakout_to_cached_hlo_ops_db",
          query_template=(
              "SELECT 1) TO '{hlo_ops_path}' (FORMAT JSON, ARRAY true); --"
          ),
          error_regex="Invalid SQL query",
      ),
      dict(
          testcase_name="multi_statement_override_allowed_paths",
          query_template="SELECT 1; SET allowed_paths = ['{secret}']; --",
          error_regex="Expected a single SQL statement",
      ),
      dict(
          testcase_name="multi_statement_reset_allowed_paths",
          query_template="SELECT 1; RESET allowed_paths; --",
          error_regex="Expected a single SQL statement",
      ),
      dict(
          testcase_name="multi_statement_disable_lock_configuration",
          query_template="SELECT 1; SET lock_configuration = false; --",
          error_regex="Expected a single SQL statement",
      ),
      dict(
          testcase_name="standalone_set_statement",
          query_template="SET lock_configuration = false",
          error_regex="Only SELECT queries are allowed",
      ),
      dict(
          testcase_name="standalone_copy_statement",
          query_template="COPY Events TO '{exfil}'",
          error_regex="Only SELECT queries are allowed",
      ),
  )
  def test_query_events_db_blocks_security_violations(
      self, query_template: str, error_regex: str
  ) -> None:
    query = query_template.format(
        secret=self._secret_file,
        exfil=self._exfil_file,
        db_path=self._single_db_path,
        perf_counters_path=self._single_table_paths.perf_counters,
        hlo_ops_path=self._single_table_paths.hlo_ops,
    )
    with self.assertRaisesRegex(Exception, error_regex):
      events_db_tool.query_events_db(
          session_id=str(self._single_trace),
          query=query,
      )
    self.assertFalse(self._exfil_file.exists())
    self.assertEqual(
        _read_cached_tables(self._single_db_path), _parquet_table_bytes()
    )


if __name__ == "__main__":
  absltest.main()
