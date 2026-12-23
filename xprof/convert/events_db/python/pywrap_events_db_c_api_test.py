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
"""Tests for Events DB C API Python bindings."""

import ctypes
import dataclasses
import functools
import gc
import os
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import parameterized

from python.runfiles import runfiles

from xprof.convert.events_db.python import pywrap_events_db_c_api as events_db

_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/test.xplane.pb"
)
_HLO_OPS_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/hlo_ops.xplane.pb"
)
_PERF_COUNTERS_TEST_DATA_PATH = (
    "org_xprof/xprof/convert/events_db/python/test_data/"
    "perf_counters.xplane.pb"
)

_EXPECTED_HLO_OPS_COLUMNS = (
    b"module_name",
    b"module_id",
    b"op_fingerprint",
    b"op_name",
    b"dedup_op_name",
    b"op_fulltext",
    b"tf_op_name",
    b"tf_op_type",
    b"source_line",
    b"op_category",
    b"flops",
    b"bytes_accessed",
    b"hbm_bytes_read",
    b"hbm_bytes_write",
    b"cmem_bytes_read",
    b"cmem_bytes_write",
    b"vmem_bytes_read",
    b"vmem_bytes_write",
    b"precision_bits",
    b"input_shapes",
    b"output_shapes",
    b"backend_config",
    b"device_flops",
    b"computational_primitive_bitwidth",
    b"input_bitwidths",
)


class ParquetExportOptionsTest(parameterized.TestCase):

  def test_default_options(self):
    opts = events_db.ParquetExportOptions()
    self.assertIsNone(opts.batch_size)
    self.assertIsNone(opts.max_record_count)
    self.assertIsNone(opts.compression_type)
    self.assertIsNone(opts.compression_level)

  def test_explicit_none_batch_size(self):
    opts = events_db.ParquetExportOptions(batch_size=None)
    self.assertIsNone(opts.batch_size)

  def test_custom_options(self):
    opts = events_db.ParquetExportOptions(
        max_record_count=1000,
        batch_size=1024,
        compression_type=events_db.ArrowCompressionType.SNAPPY,
        compression_level=3,
    )
    self.assertEqual(opts.max_record_count, 1000)
    self.assertEqual(opts.batch_size, 1024)
    self.assertEqual(
        opts.compression_type,
        events_db.ArrowCompressionType.SNAPPY,
    )
    self.assertEqual(opts.compression_level, 3)

  @parameterized.parameters(0, -1)
  def test_rejects_non_positive_batch_size(self, batch_size: int):
    with self.assertRaisesRegex(
        ValueError, f"batch_size must be positive, got {batch_size}"
    ):
      events_db.ParquetExportOptions(batch_size=batch_size)

  @parameterized.parameters(0, -1)
  def test_rejects_non_positive_max_record_count(self, max_record_count: int):
    with self.assertRaisesRegex(
        ValueError, f"max_record_count must be positive, got {max_record_count}"
    ):
      events_db.ParquetExportOptions(max_record_count=max_record_count)

  def test_rejects_compression_level_without_type(self):
    with self.assertRaisesRegex(
        ValueError, "compression_level requires compression_type to be set."
    ):
      events_db.ParquetExportOptions(compression_level=3)


class ArrowCompressionTypeTest(parameterized.TestCase):

  @parameterized.parameters(
      ("SNAPPY", "SNAPPY"),
      ("UNCOMPRESSED", "UNCOMPRESSED"),
      ("ZSTD", "ZSTD"),
  )
  def test_enum_values(self, member_name: str, expected_val: str):
    self.assertEqual(
        events_db.ArrowCompressionType[member_name].value,
        expected_val,
    )


class XSpaceToParquetTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    file_path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
    cls._xspace_path = file_path

  def test_xspace_to_parquet_default_options(self):
    output_path = self.create_tempfile("test_default.parquet").full_path
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=output_path,
    )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)
    with open(output_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_xspace_to_parquet_explicit_none_options(self):
    output_path = self.create_tempfile("test_none_options.parquet").full_path
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=output_path,
        options=None,
    )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)
    with open(output_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_xspace_to_parquet_explicit_none_batch_size(self):
    output_path = self.create_tempfile("test_none_batch.parquet").full_path
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=output_path,
        options=events_db.ParquetExportOptions(batch_size=None),
    )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)
    with open(output_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  @parameterized.named_parameters(
      (
          "uncompressed",
          events_db.ArrowCompressionType.UNCOMPRESSED,
          False,
      ),
      (
          "snappy",
          events_db.ArrowCompressionType.SNAPPY,
          True,
      ),
      (
          "zstd",
          events_db.ArrowCompressionType.ZSTD,
          True,
      ),
  )
  def test_xspace_to_parquet_compression(
      self,
      compression_type: events_db.ArrowCompressionType,
      expect_diff_from_uncompressed: bool,
  ):
    default_output_path = self.create_tempfile("test_default.parquet").full_path
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=default_output_path,
    )
    with open(default_output_path, "rb") as f:
      default_content = f.read()

    output_path = self.create_tempfile(
        f"test_{compression_type.value.lower()}.parquet"
    ).full_path
    options = events_db.ParquetExportOptions(
        compression_type=compression_type,
    )
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=output_path,
        options=options,
    )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)
    with open(output_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

    if expect_diff_from_uncompressed:
      self.assertNotEqual(content, default_content)

  def test_xspace_to_parquet_custom_options(self):
    output_path = self.create_tempfile("test_custom.parquet").full_path
    options = events_db.ParquetExportOptions(
        max_record_count=1,
        batch_size=1024,
        compression_type=events_db.ArrowCompressionType.ZSTD,
        compression_level=3,
    )
    events_db.xspace_to_parquet(
        input_path=self._xspace_path,
        output_path=output_path,
        options=options,
    )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)
    with open(output_path, "rb") as f:
      content = f.read()
      self.assertTrue(content.startswith(b"PAR1"))
      self.assertTrue(content.endswith(b"PAR1"))

  def test_xspace_to_parquet_rejects_empty_input_path(self):
    with self.assertRaisesRegex(
        ValueError, "input_path must not be null or empty."
    ):
      events_db.xspace_to_parquet(
          input_path="",
          output_path="/tmp/output.parquet",
      )

  def test_xspace_to_parquet_rejects_empty_output_path(self):
    with self.assertRaisesRegex(
        ValueError, "output_path must not be null or empty."
    ):
      events_db.xspace_to_parquet(
          input_path=self._xspace_path,
          output_path="",
      )

  def test_xspace_to_parquet_c_api_failure_raises_runtime_error(self):
    output_path = self.create_tempfile("test_error.parquet").full_path
    with self.assertRaisesRegex(RuntimeError, "file.xplane.pb"):
      events_db.xspace_to_parquet(
          input_path="/nonexistent/invalid/file.xplane.pb",
          output_path=output_path,
      )


@functools.cache
def _test_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _hlo_ops_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_HLO_OPS_TEST_DATA_PATH)
  assert path is not None
  return path


@functools.cache
def _perf_counters_xspace_path() -> str:
  path = runfiles.Create().Rlocation(_PERF_COUNTERS_TEST_DATA_PATH)
  assert path is not None
  return path


class TableExportTest(parameterized.TestCase):

  def test_defaults_and_frozen(self):
    export = events_db.TableExport(
        table_name=events_db.EVENTS_TABLE,
        output_path="/tmp/events.parquet",
    )
    self.assertEqual(export.table_name, "events")
    self.assertEqual(export.output_path, "/tmp/events.parquet")
    self.assertFalse(export.skip_if_empty)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      export.skip_if_empty = True  # type: ignore[misc]

  def test_rejects_empty_table_name(self):
    with self.assertRaisesRegex(
        ValueError, "table_name must not be null or empty."
    ):
      events_db.TableExport(
          table_name="",
          output_path="/tmp/events.parquet",
      )

  def test_rejects_empty_output_path(self):
    with self.assertRaisesRegex(
        ValueError, "output_path must not be null or empty."
    ):
      events_db.TableExport(
          table_name=events_db.EVENTS_TABLE,
          output_path="",
      )


class XSpaceToParquetTablesTest(parameterized.TestCase):

  def test_exports_events_table_and_returns_record_count(self):
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=_test_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=output_path,
            ),
        ),
    )
    self.assertLen(counts, 1)
    self.assertGreater(counts[0], 0)
    self.assertTrue(os.path.exists(output_path))
    with open(output_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))

  def test_max_record_count_caps_returned_count(self):
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=_test_xspace_path(),
        tables=[
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=output_path,
            ),
        ],
        options=events_db.ParquetExportOptions(
            max_record_count=1,
            compression_type=events_db.ArrowCompressionType.ZSTD,
            compression_level=3,
        ),
    )
    self.assertEqual(counts, (1,))
    self.assertTrue(os.path.exists(output_path))

  def test_empty_profile_skip_if_empty_omits_output_file(self):
    empty_input = self.create_tempfile("empty.xplane.pb").full_path
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=empty_input,
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=output_path,
                skip_if_empty=True,
            ),
        ),
    )
    self.assertEqual(counts, (0,))
    self.assertFalse(os.path.exists(output_path))

  def test_empty_profile_without_skip_if_empty_writes_valid_parquet(self):
    empty_input = self.create_tempfile("empty.xplane.pb").full_path
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=empty_input,
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=output_path,
                skip_if_empty=False,
            ),
        ),
    )
    self.assertEqual(counts, (0,))
    self.assertTrue(os.path.exists(output_path))
    with open(output_path, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))

  def test_rejects_empty_input_path(self):
    with self.assertRaisesRegex(
        ValueError, "input_path must not be null or empty."
    ):
      events_db.xspace_to_parquet_tables(
          input_path="",
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path="/tmp/events.parquet",
              ),
          ),
      )

  def test_rejects_empty_tables(self):
    with self.assertRaisesRegex(ValueError, "tables must not be empty."):
      events_db.xspace_to_parquet_tables(
          input_path=_test_xspace_path(),
          tables=(),
      )

  def test_rejects_unknown_table_name(self):
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    with self.assertRaisesRegex(RuntimeError, "Unknown table_name: 'bogus'"):
      events_db.xspace_to_parquet_tables(
          input_path=_test_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name="bogus",
                  output_path=output_path,
              ),
          ),
      )
    self.assertFalse(os.path.exists(output_path))

  def test_rejects_duplicate_table_name(self):
    tmpdir = self.create_tempdir().full_path
    out_a = os.path.join(tmpdir, "a.parquet")
    out_b = os.path.join(tmpdir, "b.parquet")
    with self.assertRaisesRegex(RuntimeError, "Duplicate table_name: 'events'"):
      events_db.xspace_to_parquet_tables(
          input_path=_test_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=out_a,
              ),
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=out_b,
              ),
          ),
      )
    self.assertFalse(os.path.exists(out_a))
    self.assertFalse(os.path.exists(out_b))

  def test_rejects_duplicate_output_path(self):
    shared_out = os.path.join(self.create_tempdir().full_path, "same.parquet")
    with self.assertRaisesRegex(RuntimeError, "Duplicate output_path"):
      events_db.xspace_to_parquet_tables(
          input_path=_test_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=shared_out,
              ),
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=shared_out,
              ),
          ),
      )
    self.assertFalse(os.path.exists(shared_out))

  def test_missing_input_file_raises_runtime_error(self):
    output_path = os.path.join(self.create_tempdir().full_path, "out.parquet")
    with self.assertRaisesRegex(RuntimeError, "missing.xplane.pb"):
      events_db.xspace_to_parquet_tables(
          input_path="/nonexistent/invalid/missing.xplane.pb",
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=output_path,
              ),
          ),
      )
    self.assertFalse(os.path.exists(output_path))

  def test_perf_counters_table_export_with_counters(self):
    tmpdir = self.create_tempdir().full_path
    events_solo = os.path.join(tmpdir, "events_solo.parquet")
    counters_solo = os.path.join(tmpdir, "counters_solo.parquet")
    events_both = os.path.join(tmpdir, "events_both.parquet")
    counters_both = os.path.join(tmpdir, "counters_both.parquet")
    opts = events_db.ParquetExportOptions(
        compression_type=events_db.ArrowCompressionType.UNCOMPRESSED
    )

    (solo_events_count,) = events_db.xspace_to_parquet_tables(
        input_path=_perf_counters_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=events_solo,
            ),
        ),
        options=opts,
    )
    (solo_counters_count,) = events_db.xspace_to_parquet_tables(
        input_path=_perf_counters_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.PERF_COUNTERS_TABLE,
                output_path=counters_solo,
                skip_if_empty=True,
            ),
        ),
        options=opts,
    )
    combined_counts = events_db.xspace_to_parquet_tables(
        input_path=_perf_counters_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=events_both,
            ),
            events_db.TableExport(
                table_name=events_db.PERF_COUNTERS_TABLE,
                output_path=counters_both,
                skip_if_empty=True,
            ),
        ),
        options=opts,
    )

    self.assertEqual(solo_counters_count, 2)
    self.assertEqual(combined_counts, (solo_events_count, solo_counters_count))
    with open(counters_both, "rb") as f:
      content = f.read()
    self.assertTrue(content.startswith(b"PAR1"))
    self.assertTrue(content.endswith(b"PAR1"))
    self.assertIn(b"cpu_utilization", content)
    self.assertIn(b"sm_cycles", content)

  def test_perf_counters_skipped_when_absent(self):
    tmpdir = self.create_tempdir().full_path
    events_path = os.path.join(tmpdir, "events.parquet")
    counters_path = os.path.join(tmpdir, "counters.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=_test_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=events_path,
            ),
            events_db.TableExport(
                table_name=events_db.PERF_COUNTERS_TABLE,
                output_path=counters_path,
                skip_if_empty=True,
            ),
        ),
    )
    self.assertLen(counts, 2)
    self.assertGreater(counts[0], 0)
    self.assertEqual(counts[1], 0)
    self.assertTrue(os.path.exists(events_path))
    self.assertFalse(os.path.exists(counters_path))

  def test_hlo_ops_table_export_and_combined_with_events(self):
    self.assertEqual(events_db.HLO_OPS_TABLE, "hlo_ops")
    tmpdir = self.create_tempdir().full_path
    events_solo = os.path.join(tmpdir, "events_solo.parquet")
    hlo_solo = os.path.join(tmpdir, "hlo_solo.parquet")
    events_both = os.path.join(tmpdir, "events_both.parquet")
    hlo_both = os.path.join(tmpdir, "hlo_both.parquet")
    opts = events_db.ParquetExportOptions(
        compression_type=events_db.ArrowCompressionType.UNCOMPRESSED
    )

    (solo_events_count,) = events_db.xspace_to_parquet_tables(
        input_path=_hlo_ops_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=events_solo,
            ),
        ),
        options=opts,
    )
    (solo_hlo_count,) = events_db.xspace_to_parquet_tables(
        input_path=_hlo_ops_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=hlo_solo,
                skip_if_empty=True,
            ),
        ),
        options=opts,
    )
    combined_counts = events_db.xspace_to_parquet_tables(
        input_path=_hlo_ops_xspace_path(),
        tables=(
            events_db.TableExport(
                table_name=events_db.EVENTS_TABLE,
                output_path=events_both,
            ),
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=hlo_both,
                skip_if_empty=True,
            ),
        ),
        options=opts,
    )

    self.assertEqual(solo_events_count, 1)
    self.assertEqual(solo_hlo_count, 4)
    self.assertEqual(combined_counts, (solo_events_count, solo_hlo_count))
    with open(hlo_both, "rb") as f:
      content = f.read()
    self.assertStartsWith(content, b"PAR1")
    self.assertEndsWith(content, b"PAR1")
    missing_columns = [
        col for col in _EXPECTED_HLO_OPS_COLUMNS if col not in content
    ]
    self.assertEmpty(missing_columns)
    expected_values = (
        b"sample_module(42)",
        b"sum_dedup",
        b"AddV2",
        b"layer/add",
        b"MatMul",
        b"layer/dot",
        b"model.py:12",
        b"model.py:13",
    )
    missing_values = [
        value for value in expected_values if value not in content
    ]
    self.assertEmpty(missing_values)

  @parameterized.named_parameters(
      dict(testcase_name="non_hlo_fixture", use_empty_file=False),
      dict(testcase_name="empty_file", use_empty_file=True),
  )
  def test_hlo_ops_skip_if_empty_omits_output_file(self, use_empty_file: bool):
    input_path = (
        self.create_tempfile("empty.xplane.pb").full_path
        if use_empty_file
        else _test_xspace_path()
    )
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=input_path,
        tables=(
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=output_path,
                skip_if_empty=True,
            ),
        ),
    )
    self.assertEqual(counts, (0,))
    self.assertFalse(os.path.exists(output_path))

  @parameterized.named_parameters(
      dict(testcase_name="non_hlo_fixture", use_empty_file=False),
      dict(testcase_name="empty_file", use_empty_file=True),
  )
  def test_hlo_ops_without_skip_if_empty_writes_valid_parquet(
      self, use_empty_file: bool
  ):
    input_path = (
        self.create_tempfile("empty.xplane.pb").full_path
        if use_empty_file
        else _test_xspace_path()
    )
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    counts = events_db.xspace_to_parquet_tables(
        input_path=input_path,
        tables=(
            events_db.TableExport(
                table_name=events_db.HLO_OPS_TABLE,
                output_path=output_path,
                skip_if_empty=False,
            ),
        ),
    )
    self.assertEqual(counts, (0,))
    self.assertTrue(os.path.exists(output_path))
    with open(output_path, "rb") as f:
      content = f.read()
    self.assertStartsWith(content, b"PAR1")
    self.assertEndsWith(content, b"PAR1")
    missing_columns = [
        col for col in _EXPECTED_HLO_OPS_COLUMNS if col not in content
    ]
    self.assertEmpty(missing_columns)

  def test_rejects_duplicate_hlo_ops_table_name(self):
    tmpdir = self.create_tempdir().full_path
    out_a = os.path.join(tmpdir, "a.parquet")
    out_b = os.path.join(tmpdir, "b.parquet")
    with self.assertRaisesRegex(
        RuntimeError, "Duplicate table_name: 'hlo_ops'"
    ):
      events_db.xspace_to_parquet_tables(
          input_path=_hlo_ops_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name=events_db.HLO_OPS_TABLE,
                  output_path=out_a,
              ),
              events_db.TableExport(
                  table_name=events_db.HLO_OPS_TABLE,
                  output_path=out_b,
              ),
          ),
      )
    self.assertFalse(os.path.exists(out_a))
    self.assertFalse(os.path.exists(out_b))

  def test_rejects_duplicate_output_path_across_tables(self):
    shared_out = os.path.join(self.create_tempdir().full_path, "same.parquet")
    with self.assertRaisesRegex(RuntimeError, "Duplicate output_path"):
      events_db.xspace_to_parquet_tables(
          input_path=_perf_counters_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=shared_out,
              ),
              events_db.TableExport(
                  table_name=events_db.PERF_COUNTERS_TABLE,
                  output_path=shared_out,
                  skip_if_empty=True,
              ),
          ),
      )
    self.assertFalse(os.path.exists(shared_out))


class HloOpsParquetWriterTest(parameterized.TestCase):

  def test_cross_host_dedup_with_empty_tables(self):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    opts = events_db.ParquetExportOptions(
        compression_type=events_db.ArrowCompressionType.UNCOMPRESSED
    )
    with events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=True, options=opts
    ) as writer:
      self.assertEqual(
          events_db.xspace_to_parquet_tables(
              input_path=_hlo_ops_xspace_path(),
              tables=(),
              hlo_ops_writer=writer,
          ),
          (),
      )
      self.assertEqual(
          events_db.xspace_to_parquet_tables(
              input_path=_hlo_ops_xspace_path(),
              tables=(),
              hlo_ops_writer=writer,
          ),
          (),
      )
      self.assertEqual(writer.finalize(), 4)

    with open(output_path, "rb") as f:
      content = f.read()
    self.assertStartsWith(content, b"PAR1")
    self.assertEndsWith(content, b"PAR1")
    self.assertEmpty(
        [col for col in _EXPECTED_HLO_OPS_COLUMNS if col not in content]
    )
    self.assertIn(b"sample_module(42)", content)
    self.assertIn(b"sum_dedup", content)

  def test_combined_with_events_and_max_record_count(self):
    tmpdir = self.create_tempdir().full_path
    events_path = os.path.join(tmpdir, "events.parquet")
    hlo_path = os.path.join(tmpdir, "hlo.parquet")
    with events_db.HloOpsParquetWriter(
        output_path=hlo_path,
        skip_if_empty=True,
        options=events_db.ParquetExportOptions(
            max_record_count=3,
            batch_size=2,
            compression_type=events_db.ArrowCompressionType.ZSTD,
            compression_level=3,
        ),
    ) as writer:
      counts = events_db.xspace_to_parquet_tables(
          input_path=_hlo_ops_xspace_path(),
          tables=(
              events_db.TableExport(
                  table_name=events_db.EVENTS_TABLE,
                  output_path=events_path,
              ),
          ),
          options=events_db.ParquetExportOptions(max_record_count=1),
          hlo_ops_writer=writer,
      )
      self.assertEqual(counts, (1,))
      self.assertEqual(writer.finalize(), 3)
    self.assertTrue(os.path.exists(events_path))
    self.assertTrue(os.path.exists(hlo_path))

  @parameterized.named_parameters(
      dict(testcase_name="no_writes", write_non_hlo=False),
      dict(testcase_name="non_hlo_fixture", write_non_hlo=True),
  )
  def test_skip_if_empty_omits_output_file(self, write_non_hlo: bool):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    with events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=True
    ) as writer:
      if write_non_hlo:
        events_db.xspace_to_parquet_tables(
            input_path=_test_xspace_path(),
            tables=(),
            hlo_ops_writer=writer,
        )
      self.assertEqual(writer.finalize(), 0)
    self.assertFalse(os.path.exists(output_path))

  def test_without_skip_if_empty_writes_valid_empty_parquet(self):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    with events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=False
    ) as writer:
      self.assertEqual(writer.finalize(), 0)
    self.assertTrue(os.path.exists(output_path))
    with open(output_path, "rb") as f:
      content = f.read()
    self.assertStartsWith(content, b"PAR1")
    self.assertEndsWith(content, b"PAR1")
    self.assertEmpty(
        [col for col in _EXPECTED_HLO_OPS_COLUMNS if col not in content]
    )

  def test_double_finalize_and_write_after_finalize_preserve_file(self):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    with events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=True
    ) as writer:
      events_db.xspace_to_parquet_tables(
          input_path=_hlo_ops_xspace_path(),
          tables=(),
          hlo_ops_writer=writer,
      )
      self.assertEqual(writer.finalize(), 4)
      with self.assertRaisesRegex(RuntimeError, "already been finalized"):
        writer.finalize()
      with self.assertRaisesRegex(RuntimeError, "already been finalized"):
        events_db.xspace_to_parquet_tables(
            input_path=_hlo_ops_xspace_path(),
            tables=(),
            hlo_ops_writer=writer,
        )
    self.assertTrue(os.path.exists(output_path))
    self.assertGreater(os.path.getsize(output_path), 0)

  def test_exit_without_finalize_deletes_opened_file(self):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    with events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=False
    ) as writer:
      events_db.xspace_to_parquet_tables(
          input_path=_hlo_ops_xspace_path(),
          tables=(),
          hlo_ops_writer=writer,
      )
      self.assertTrue(os.path.exists(output_path))
    self.assertFalse(os.path.exists(output_path))

  def test_rejects_empty_output_path_and_use_after_close(self):
    with self.assertRaisesRegex(
        ValueError, "output_path must not be null or empty."
    ):
      events_db.HloOpsParquetWriter(output_path="")

    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    writer = events_db.HloOpsParquetWriter(output_path=output_path)
    self.assertFalse(writer.closed)
    writer.close()
    self.assertTrue(writer.closed)
    writer.close()  # Idempotent.
    with self.assertRaisesRegex(ValueError, "closed"):
      with writer:
        pass
    with self.assertRaisesRegex(ValueError, "closed"):
      writer.finalize()
    with self.assertRaisesRegex(ValueError, "closed"):
      events_db.xspace_to_parquet_tables(
          input_path=_hlo_ops_xspace_path(),
          tables=(),
          hlo_ops_writer=writer,
      )

  def test_rejects_hlo_ops_table_and_colliding_path_and_poisons(self):
    tmpdir = self.create_tempdir().full_path
    hlo_path = os.path.join(tmpdir, "hlo.parquet")
    other_path = os.path.join(tmpdir, "other.parquet")
    with events_db.HloOpsParquetWriter(output_path=hlo_path) as writer:
      with self.assertRaisesRegex(
          RuntimeError, "Cannot include 'hlo_ops' in tables"
      ):
        events_db.xspace_to_parquet_tables(
            input_path=_hlo_ops_xspace_path(),
            tables=(
                events_db.TableExport(
                    table_name=events_db.HLO_OPS_TABLE,
                    output_path=other_path,
                ),
            ),
            hlo_ops_writer=writer,
        )
      with self.assertRaisesRegex(RuntimeError, "poisoned"):
        writer.finalize()

    with events_db.HloOpsParquetWriter(output_path=hlo_path) as writer:
      with self.assertRaisesRegex(
          RuntimeError, "colliding with hlo_ops_writer"
      ):
        events_db.xspace_to_parquet_tables(
            input_path=_hlo_ops_xspace_path(),
            tables=(
                events_db.TableExport(
                    table_name=events_db.EVENTS_TABLE,
                    output_path=hlo_path,
                ),
            ),
            hlo_ops_writer=writer,
        )

  def test_gc_without_close_deletes_unfinalized_opened_file(self):
    output_path = os.path.join(self.create_tempdir().full_path, "hlo.parquet")
    writer = events_db.HloOpsParquetWriter(
        output_path=output_path, skip_if_empty=False
    )
    events_db.xspace_to_parquet_tables(
        input_path=_hlo_ops_xspace_path(),
        tables=(),
        hlo_ops_writer=writer,
    )
    self.assertTrue(os.path.exists(output_path))
    ref = weakref.ref(writer)
    del writer
    gc.collect()
    self.assertIsNone(ref())
    self.assertFalse(os.path.exists(output_path))


class DlopenModeTest(absltest.TestCase):

  def test_uses_rtld_local_without_global_or_deepbind(self):
    self.assertEqual(
        events_db._get_dlopen_mode(),
        getattr(os, "RTLD_LAZY", 1) | ctypes.RTLD_LOCAL,
    )
    with (
        mock.patch.object(os, "RTLD_LAZY", 0x1, create=True),
        mock.patch.object(os, "RTLD_DEEPBIND", 0x8, create=True),
        mock.patch.object(ctypes, "RTLD_GLOBAL", 0x2, create=True),
        mock.patch.object(ctypes, "RTLD_LOCAL", 0x4, create=True),
    ):
      mode = events_db._get_dlopen_mode()
      self.assertEqual(mode, 0x1 | 0x4)
      self.assertEqual(mode & 0x2, 0)
      self.assertEqual(mode & 0x8, 0)


if __name__ == "__main__":
  absltest.main()
