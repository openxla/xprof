"""Tests for the local DuckDB `events_db_sql` backend and its CLI tools."""

from collections.abc import Mapping, Sequence
import json
import os
import pathlib
import shutil
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import duckdb

from python.runfiles import runfiles

from xprof.cli.internal import decorators
from xprof.cli.internal.oss import events_db_sql as oss_events_db_sql
from xprof.cli.tools import events_db_info_tool
from xprof.cli.tools import events_db_top_ops_tool

_DEMO_TRACE_REL_PATH = (
    "org_xprof/xprof/demo/plugins/profile/v6e-4-training/"
    "t1v-n-9bfa07b4-w-0.xplane.pb"
)
_TEST_DATA_DIR = "org_xprof/xprof/convert/events_db/python/test_data"
_EVENTS_ONLY_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/test.xplane.pb"
_PERF_COUNTERS_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/perf_counters.xplane.pb"
_HLO_OPS_TRACE_REL_PATH = f"{_TEST_DATA_DIR}/hlo_ops.xplane.pb"


def _copy_fixture(dest_dir: pathlib.Path, rel_path: str) -> pathlib.Path:
  src = runfiles.Create().Rlocation(rel_path)
  if not src or not os.path.exists(src):
    raise FileNotFoundError(f"Missing test fixture: {rel_path!r}")
  dest_dir.mkdir(parents=True, exist_ok=True)
  dest = dest_dir / pathlib.PurePosixPath(rel_path).name
  shutil.copyfile(src, dest)
  return dest


class OssEventsDbSqlTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self._root = pathlib.Path(self.create_tempdir().full_path)
    self._cache_dir = self._root / "cache"
    self._cache_dir.mkdir()
    mock_cache = mock.create_autospec(
        decorators.Cache, instance=True, spec_set=True
    )
    mock_cache.get.return_value = decorators.Cache.UNKNOWN
    self.enter_context(
        mock.patch.object(
            decorators, "get_cache", autospec=True, return_value=mock_cache
        )
    )
    self._mock_get_cache_dir = self.enter_context(
        mock.patch.object(
            decorators,
            "get_cache_dir",
            autospec=True,
            return_value=self._cache_dir,
        )
    )
    self.enter_context(
        mock.patch.object(
            events_db_info_tool, "events_db_sql", new=oss_events_db_sql
        )
    )
    self.enter_context(
        mock.patch.object(
            events_db_top_ops_tool, "events_db_sql", new=oss_events_db_sql
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="events",
          rel_path=_EVENTS_ONLY_TRACE_REL_PATH,
          sql="SELECT device, category FROM Events ORDER BY start_ns",
          expected=[{"device": "cpu:0", "category": "host"}],
      ),
      dict(
          testcase_name="hlo_op_meta",
          rel_path=_HLO_OPS_TRACE_REL_PATH,
          sql="SELECT op_name FROM HloOpMeta ORDER BY op_name",
          expected=[
              {"op_name": "lhs"},
              {"op_name": "prod"},
              {"op_name": "rhs"},
              {"op_name": "sum"},
          ],
      ),
      dict(
          testcase_name="perf_counter",
          rel_path=_PERF_COUNTERS_TRACE_REL_PATH,
          sql="SELECT counter_name FROM PerfCounter ORDER BY counter_name",
          expected=[
              {"counter_name": "cpu_utilization"},
              {"counter_name": "sm_cycles"},
          ],
      ),
  )
  def test_run_query_reads_all_three_views(
      self,
      rel_path: str,
      sql: str,
      expected: Sequence[Mapping[str, str]],
  ) -> None:
    trace_path = _copy_fixture(self._root, rel_path)

    rows = oss_events_db_sql.run_query(str(trace_path), sql)

    self.assertEqual(rows, expected)

  def test_run_query_handles_single_quote_in_trace_and_cache_paths(
      self,
  ) -> None:
    quoted_cache_dir = self._root / "user's cache"
    quoted_cache_dir.mkdir()
    trace_path = _copy_fixture(
        self._root / "user's trace", _PERF_COUNTERS_TRACE_REL_PATH
    )
    self._mock_get_cache_dir.return_value = quoted_cache_dir
    source = oss_events_db_sql.describe_source(str(trace_path))
    rows = oss_events_db_sql.run_query(
        str(trace_path),
        "SELECT"
        " (SELECT COUNT(*) FROM Events) AS events,"
        " (SELECT COUNT(*) FROM HloOpMeta) AS hlo_ops,"
        " (SELECT COUNT(*) FROM PerfCounter) AS perf_counters",
    )

    self.assertIn("'", source["events_db_path"])
    self.assertEqual(rows, [{"events": 2, "hlo_ops": 0, "perf_counters": 2}])

  def test_run_query_blocks_unauthorized_read_text(self) -> None:
    trace_path = _copy_fixture(self._root, _EVENTS_ONLY_TRACE_REL_PATH)
    secret_path = self._root / "secret.txt"
    secret_path.write_text("secret", encoding="utf-8")

    with self.assertRaisesRegex(duckdb.PermissionException, "Permission Error"):
      oss_events_db_sql.run_query(
          str(trace_path),
          f"SELECT * FROM read_text('{secret_path}')",
      )

  def test_events_db_info_reports_duckdb_metadata(self) -> None:
    trace_path = _copy_fixture(self._root, _EVENTS_ONLY_TRACE_REL_PATH)

    out = json.loads(events_db_info_tool.events_db_info(str(trace_path)))

    self.assertEqual(
        {
            "dialect": out["dialect"],
            "tables": out["tables"],
            "events_db_exists": pathlib.Path(out["events_db_path"]).is_file(),
        },
        {
            "dialect": "duckdb",
            "tables": ["Events", "HloOpMeta", "PerfCounter"],
            "events_db_exists": True,
        },
    )

  def test_events_db_info_includes_gpu_join_rule(self) -> None:
    trace_path = _copy_fixture(self._root, _EVENTS_ONLY_TRACE_REL_PATH)

    out = json.loads(events_db_info_tool.events_db_info(str(trace_path)))

    self.assertLen(out["rules"], 3)
    self.assertContainsInOrder(
        ["hlo_fingerprint = op_fingerprint", "op_name", "op_fingerprint"],
        out["rules"][2],
    )

  def test_events_db_top_ops_with_hlo_meta_populates_op_category_on_tpu(
      self,
  ) -> None:
    trace_path = _copy_fixture(self._root, _DEMO_TRACE_REL_PATH)

    out = json.loads(
        events_db_top_ops_tool.events_db_top_ops(
            str(trace_path),
            device="TPU:0",
            category="XLA Ops",
            with_hlo_meta=True,
        )
    )

    self.assertEqual(out["status"], "OK")
    self.assertNotEmpty(out["ops"])
    self.assertNotIn("", [op["op_category"] for op in out["ops"]])

  def test_events_db_top_ops_with_hlo_meta_empty_category_without_hlo(
      self,
  ) -> None:
    trace_path = _copy_fixture(self._root, _EVENTS_ONLY_TRACE_REL_PATH)

    out = json.loads(
        events_db_top_ops_tool.events_db_top_ops(
            str(trace_path),
            device="cpu:0",
            category="host",
            with_hlo_meta=True,
        )
    )

    self.assertEqual(out["status"], "OK")
    self.assertEqual([op["op_category"] for op in out["ops"]], [""])

  def test_events_db_top_ops_with_hlo_meta_raises_when_table_unavailable(
      self,
  ) -> None:
    trace_path = _copy_fixture(self._root, _EVENTS_ONLY_TRACE_REL_PATH)

    with mock.patch.object(oss_events_db_sql, "HLO_META_TABLE", None):
      with self.assertRaisesRegex(
          ValueError,
          "requires an HloOpMeta table, which this Events DB backend does not"
          " provide",
      ):
        events_db_top_ops_tool.events_db_top_ops(
            str(trace_path), with_hlo_meta=True
        )


if __name__ == "__main__":
  absltest.main()
