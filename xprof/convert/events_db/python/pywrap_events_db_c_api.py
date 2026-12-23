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
"""Python ctypes wrapper for the Events DB C API."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import ctypes.util
import dataclasses
import enum
import functools
import glob
import itertools
import os
from typing import Final

from etils import epath


EVENTS_TABLE: Final[str] = "events"
HLO_OPS_TABLE: Final[str] = "hlo_ops"
PERF_COUNTERS_TABLE: Final[str] = "perf_counters"


class ArrowCompressionType(enum.Enum):
  """Compression codec applied to Parquet data pages."""

  # go/keep-sorted start
  SNAPPY = "SNAPPY"
  UNCOMPRESSED = "UNCOMPRESSED"
  ZSTD = "ZSTD"
  # go/keep-sorted end


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class ParquetExportOptions:
  """Configuration options for exporting events DB records to Apache Parquet.

  Attributes:
    max_record_count: If set, at most this many records will be written before
      early stopping.
    batch_size: Number of records buffered before flushing a batch to disk.
    compression_type: Compression codec applied to Parquet data pages.
    compression_level: Compressor-specific compression level.
  """

  max_record_count: int | None = None
  batch_size: int | None = None
  compression_type: ArrowCompressionType | None = None
  compression_level: int | None = None

  def __post_init__(self) -> None:
    """Validate the options."""
    if self.max_record_count is not None and self.max_record_count <= 0:
      raise ValueError(
          f"max_record_count must be positive, got {self.max_record_count}"
      )
    if self.batch_size is not None and self.batch_size <= 0:
      raise ValueError(f"batch_size must be positive, got {self.batch_size}")
    if self.compression_level is not None and self.compression_type is None:
      raise ValueError("compression_level requires compression_type to be set.")


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class TableExport:
  """Description of a single table to export from an XSpace trace file.

  Attributes:
    table_name: Name of the table to export (e.g. `EVENTS_TABLE`,
      `PERF_COUNTERS_TABLE`, or `HLO_OPS_TABLE`).
    output_path: Destination path for the generated `.parquet` file.
    skip_if_empty: If True, omit writing a Parquet file when the table has zero
      records. A pre-existing file at `output_path` may still be overwritten and
      deleted; see `xspace_to_parquet_tables`.
  """

  table_name: str
  output_path: epath.PathLike
  skip_if_empty: bool = False

  def __post_init__(self) -> None:
    """Validate the table export descriptor."""
    if not self.table_name:
      raise ValueError("table_name must not be null or empty.")
    if not self.output_path or not os.fspath(self.output_path):
      raise ValueError("output_path must not be null or empty.")


class _XProfEventsDbTableExport(ctypes.Structure):
  _fields_ = [
      ("table_name", ctypes.c_char_p),
      ("output_path", ctypes.c_char_p),
      ("skip_if_empty", ctypes.c_bool),
      ("record_count", ctypes.c_uint64),
  ]


def _find_lib_paths() -> tuple[str, ...]:
  """Discovers available paths for the Events DB C API shared library.

  Searches for the compiled shared library (`pywrap_events_db_c_api` /
  `events_db_c_api` `.so`, `.pyd`, `.dylib`, or `.dll`).

  Returns:
    A tuple of existing filesystem paths where the library was found.
  """
  paths = tuple(
      p
      for p in itertools.chain.from_iterable(
          glob.glob(os.path.join(os.path.dirname(__file__), pattern))
          for pattern in (
              "*pywrap_events_db_c_api*.so",
              "*pywrap_events_db_c_api*.pyd",
              "*pywrap_events_db_c_api*.dylib",
              "*pywrap_events_db_c_api*.dll",
              "*events_db_c_api*.so",
              "*events_db_c_api*.pyd",
              "*events_db_c_api*.dylib",
              "*events_db_c_api*.dll",
          )
      )
  )
  if paths:
    return paths

  try:
    from python.runfiles import runfiles  # pylint: disable=g-import-not-at-top

    runfiles_inst = runfiles.Create()
  except (ImportError, ModuleNotFoundError, IOError, AttributeError):
    runfiles_inst = None

  if runfiles_inst:
    for runfiles_path in (
        "org_xprof/xprof/convert/events_db/python/libpywrap_events_db_c_api.so",
        "org_xprof/xprof/convert/events_db/python/pywrap_events_db_c_api.so",
    ):
      resolved = runfiles_inst.Rlocation(runfiles_path)
      if resolved and os.path.exists(resolved):
        return (resolved,)

  found = ctypes.util.find_library("pywrap_events_db_c_api")
  if found and os.path.exists(found):
    return (found,)

  return ()


def _get_dlopen_mode() -> int:
  """Returns dlopen flags for loading the C API library."""
  return getattr(os, "RTLD_LAZY", 1) | getattr(ctypes, "RTLD_GLOBAL", 0)


@functools.cache
def _get_lib() -> ctypes.CDLL:
  """Loads and initializes the Events DB C API shared library."""
  lib_paths: tuple[str, ...] = _find_lib_paths()

  if not lib_paths:
    raise ImportError(
        "Could not find pywrap_events_db_c_api.* at "
        f"{os.path.dirname(__file__)!r}"
    )

  lib = ctypes.CDLL(min(lib_paths), mode=_get_dlopen_mode())

  lib.XProfEventsDbFreeString.argtypes = [ctypes.c_void_p]
  lib.XProfEventsDbFreeString.restype = None

  lib.XProfEventsDbXSpaceToParquet.argtypes = [
      ctypes.c_char_p,
      ctypes.c_char_p,
      ctypes.c_uint32,
      ctypes.c_char_p,
      ctypes.c_int,
      ctypes.c_uint64,
      ctypes.POINTER(ctypes.c_void_p),
  ]
  lib.XProfEventsDbXSpaceToParquet.restype = ctypes.c_bool

  lib.XProfEventsDbXSpaceToParquetTables.argtypes = [
      ctypes.c_char_p,
      ctypes.POINTER(_XProfEventsDbTableExport),
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_char_p,
      ctypes.c_int,
      ctypes.c_uint64,
      ctypes.POINTER(ctypes.c_void_p),
  ]
  lib.XProfEventsDbXSpaceToParquetTables.restype = ctypes.c_bool
  return lib


def _get_and_free_error(
    lib: ctypes.CDLL, error_ptr: ctypes.c_void_p
) -> str | None:
  """Extracts error message from pointer and frees C-allocated memory."""
  if not error_ptr.value:
    return None
  msg = ctypes.string_at(error_ptr.value).decode("utf-8")
  lib.XProfEventsDbFreeString(error_ptr)
  return msg


def _marshal_export_options(
    options: ParquetExportOptions | None,
) -> tuple[int, bytes | None, int, int]:
  """Converts `ParquetExportOptions` into C API scalar arguments."""
  opts = options or ParquetExportOptions()
  c_batch_size = opts.batch_size if opts.batch_size is not None else 0
  c_compression_level = (
      opts.compression_level if opts.compression_level is not None else -1
  )
  c_max_record_count = (
      opts.max_record_count if opts.max_record_count is not None else 0
  )
  c_compression_type: bytes | None = None
  if opts.compression_type is not None:
    c_compression_type = str(opts.compression_type.value).encode("utf-8")
  return (
      c_batch_size,
      c_compression_type,
      c_compression_level,
      c_max_record_count,
  )


def xspace_to_parquet(
    *,
    input_path: epath.PathLike,
    output_path: epath.PathLike,
    options: ParquetExportOptions | None = None,
) -> None:
  """Converts an XSpace trace file to an Events DB Parquet file.

  Args:
    input_path: Path to the input XSpace/trace file (e.g. `.xplane.pb`).
    output_path: Destination path for the generated `.parquet` file.
    options: Optional `ParquetExportOptions` configuring batch size, compression
      codec, compression level, and maximum record count.

  Raises:
    RuntimeError: If the C API conversion fails.
    ValueError: If argument values are invalid.
  """
  if not input_path or not os.fspath(input_path):
    raise ValueError("input_path must not be null or empty.")
  if not output_path or not os.fspath(output_path):
    raise ValueError("output_path must not be null or empty.")

  c_input_path = os.fspath(input_path).encode("utf-8")
  c_output_path = os.fspath(output_path).encode("utf-8")
  (
      c_batch_size,
      c_compression_type,
      c_compression_level,
      c_max_record_count,
  ) = _marshal_export_options(options)

  lib = _get_lib()
  error_ptr = ctypes.c_void_p()
  success = lib.XProfEventsDbXSpaceToParquet(
      c_input_path,
      c_output_path,
      c_batch_size,
      c_compression_type,
      c_compression_level,
      c_max_record_count,
      ctypes.byref(error_ptr),
  )

  err_msg = _get_and_free_error(lib, error_ptr)
  if not success:
    if err_msg:
      raise RuntimeError(err_msg)
    raise RuntimeError("XProfEventsDbXSpaceToParquet failed.")


def xspace_to_parquet_tables(
    *,
    input_path: epath.PathLike,
    tables: Sequence[TableExport],
    options: ParquetExportOptions | None = None,
) -> tuple[int, ...]:
  """Converts an XSpace trace file into one or more Parquet tables.

  Reads the input XSpace protobuf once and exports all requested tables.

  If a `TableExport` sets `skip_if_empty=True` and produces zero records, no
  Parquet table is written: if the exporter opened `output_path` (overwriting
  any pre-existing file), it deletes the file after closing it, whereas if
  writing is skipped before opening `output_path`, any pre-existing file at
  `output_path` is left untouched. Callers should check the returned record
  counts rather than testing file existence.

  Args:
    input_path: Path to the input XSpace/trace file (e.g. `.xplane.pb`).
    tables: Non-empty sequence of `TableExport` descriptors specifying the
      tables to export.
    options: Optional `ParquetExportOptions` configuring batch size, compression
      codec, compression level, and maximum record count per table. `batch_size`
      is shared across all `tables`: for `HLO_OPS_TABLE`, an explicit positive
      value sets `max_row_group_rows` (`None` uses the 262,144 preset default,
      so passing `65536` for `EVENTS_TABLE` in the same call yields 4x smaller
      `HLO_OPS_TABLE` row groups), while keeping the in-memory batch buffer
      capped at 1,024 rows and allowing earlier splits for memory or 32-bit
      encoding limits. Omit `batch_size` to use each table's independent
      default.

  Returns:
    A tuple of record counts written for each table, in the same order as
    `tables`.

  Raises:
    RuntimeError: If the C API conversion fails.
    ValueError: If argument values are invalid.
  """
  if not input_path or not os.fspath(input_path):
    raise ValueError("input_path must not be null or empty.")
  if not tables:
    raise ValueError("tables must not be empty.")

  c_input_path = os.fspath(input_path).encode("utf-8")
  (
      c_batch_size,
      c_compression_type,
      c_compression_level,
      c_max_record_count,
  ) = _marshal_export_options(options)

  table_array_type = _XProfEventsDbTableExport * len(tables)
  c_tables = table_array_type()
  encoded_strings: list[bytes] = []
  for i, table in enumerate(tables):
    c_table_name = table.table_name.encode("utf-8")
    c_output_path = os.fspath(table.output_path).encode("utf-8")
    encoded_strings.append(c_table_name)
    encoded_strings.append(c_output_path)
    c_tables[i].table_name = c_table_name
    c_tables[i].output_path = c_output_path
    c_tables[i].skip_if_empty = table.skip_if_empty
    c_tables[i].record_count = 0

  lib = _get_lib()
  error_ptr = ctypes.c_void_p()
  success = lib.XProfEventsDbXSpaceToParquetTables(
      c_input_path,
      c_tables,
      len(tables),
      c_batch_size,
      c_compression_type,
      c_compression_level,
      c_max_record_count,
      ctypes.byref(error_ptr),
  )

  err_msg = _get_and_free_error(lib, error_ptr)
  if not success:
    if err_msg:
      raise RuntimeError(err_msg)
    raise RuntimeError("XProfEventsDbXSpaceToParquetTables failed.")

  return tuple(int(c_tables[i].record_count) for i in range(len(tables)))


__all__ = [
    # go/keep-sorted start
    "ArrowCompressionType",
    "EVENTS_TABLE",
    "HLO_OPS_TABLE",
    "PERF_COUNTERS_TABLE",
    "ParquetExportOptions",
    "TableExport",
    "xspace_to_parquet",
    "xspace_to_parquet_tables",
    # go/keep-sorted end
]
