/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XPROF_CONVERT_EVENTS_DB_PYTHON_PYWRAP_EVENTS_DB_C_API_H_
#define XPROF_CONVERT_EVENTS_DB_PYTHON_PYWRAP_EVENTS_DB_C_API_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef EXPORT_C
#ifdef _WIN32
#define EXPORT_C __declspec(dllexport)
#else
#define EXPORT_C __attribute__((visibility("default")))
#endif
#endif

// Frees memory allocated for strings returned by the C API (e.g. error
// strings).
EXPORT_C void XProfEventsDbFreeString(char* str);

// Describes a single table to export from an XSpace trace file.
typedef struct XProfEventsDbTableExport {
  const char* table_name;   // in: "events", "perf_counters", or "hlo_ops"
  const char* output_path;  // in: destination path for the `.parquet` file
  bool skip_if_empty;       // in: omit output if zero records are written
  uint64_t record_count;    // out: number of records written to this table
} XProfEventsDbTableExport;

// Converts an XSpace trace file into one or more Events DB Parquet tables from
// a single read of the input file.
//
// Parameters:
//   input_path: Path to the input XSpace/trace file (e.g. `.xplane.pb`).
//   tables: Array of `num_tables` table export descriptors. On each call,
//     `record_count` is initialized to 0 and updated with the number of
//     records written for that table. When `skip_if_empty` is `true` and a
//     table has zero records, no Parquet table is produced: if the exporter
//     opened `output_path` (overwriting any pre-existing file), it deletes
//     the file after closing it, whereas if writing is skipped before
//     opening `output_path`, any pre-existing file at `output_path` is left
//     untouched. Callers should inspect `record_count` rather than checking
//     file existence.
//   num_tables: Number of entries in `tables` (must be >= 1).
//   batch_size: Shared across all `tables` (`0` for unspecified).
//     For `"events"` and `"perf_counters"`, sets the number of records per
//     Parquet batch (and row group). For `"hlo_ops"`, an explicit positive
//     value sets `max_row_group_rows` (e.g., passing `65536` for `"events"` in
//     the same call gives `"hlo_ops"` 65,536-row groups, whereas `0` uses the
//     262,144 preset default), while keeping the in-memory batch buffer capped
//     at 1,024 rows and allowing earlier splits for memory or 32-bit encoding
//     limits.
//     `"hlo_ops"` also uses a 64 MiB dictionary limit and disabled statistics
//     without affecting other tables in the same call.
//   compression_type: Codec name (`"SNAPPY"` or `"ZSTD"`), or `NULL` for
//     unspecified.
//   compression_level: Compression level (`-1` for unspecified).
//   max_record_count: Max records to write per table (`0` for unlimited).
//   out_error_message: Optional pointer to a `char*`. If not `NULL`, receives a
//     heap-allocated error string on failure that must be freed by the caller
//     using `XProfEventsDbFreeString`. On success, `*out_error_message` is set
//     to `NULL`. If memory allocation fails on error, `*out_error_message` is
//     set to `NULL`.
//
// Returns:
//   `true` on success, or `false` on failure. On failure, partial output files
//   written before the error may remain on disk.
EXPORT_C bool XProfEventsDbXSpaceToParquetTables(
    const char* input_path, XProfEventsDbTableExport* tables,
    uint32_t num_tables, uint32_t batch_size, const char* compression_type,
    int compression_level, uint64_t max_record_count, char** out_error_message);

// Opaque writer for streaming deduplicated HLO operation metadata from multiple
// XSpace trace files into a single Parquet file.
//
// Not thread-safe: callers (including Python wrappers using `ctypes`, which
// releases the GIL) must not share a handle concurrently across threads.
typedef struct XProfEventsDbHloOpsWriter XProfEventsDbHloOpsWriter;

// Creates a lazy multi-host HLO ops Parquet writer targeting `output_path`.
//
// `output_path` is not opened until
// `XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter` encounters an unseen HLO
// metadata entry while below `max_record_count`, or until
// `XProfEventsDbFinalizeHloOpsWriter` runs with `skip_if_empty == false`. The
// returned handle must be released with `XProfEventsDbDestroyHloOpsWriter`.
//
// Parameters:
//   output_path: Destination path for the generated `.parquet` file (non-null,
//     non-empty).
//   skip_if_empty: If `true` and zero records are written, omit output on
//     finalize (deleting `output_path` if opened; leaving any pre-existing file
//     untouched if never opened). If `false`, finalize writes a valid 0-row
//     Parquet file.
//   batch_size: Explicit positive values (at most `INT32_MAX`) set
//     `max_row_group_rows` (`0` uses the 262,144 preset default), while keeping
//     the in-memory batch buffer capped at 1,024 rows and allowing earlier
//     splits for memory or 32-bit encoding limits. Also uses a 64 MiB
//     dictionary limit and disabled statistics.
//   compression_type: Codec name (`"SNAPPY"` or `"ZSTD"`), or `NULL` / `""`
//     for unspecified.
//   compression_level: Compression level (`-1` for unspecified).
//   max_record_count: Cumulative max records to write across all inputs (`0`
//     for unlimited).
//   out_error_message: Optional pointer receiving a heap-allocated error string
//     on failure (free with `XProfEventsDbFreeString`), or `NULL` on success.
//
// Returns:
//   A new writer handle on success, or `NULL` on failure.
EXPORT_C XProfEventsDbHloOpsWriter* XProfEventsDbCreateHloOpsWriter(
    const char* output_path, bool skip_if_empty, uint32_t batch_size,
    const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message);

// Flushes buffered records, closes the underlying Parquet consumer, and
// finalizes `writer`.
//
// Initializes `*out_record_count = 0` when non-null before checking `writer`.
// Fails if `writer` is `NULL`, already finalized, or poisoned by a prior error.
// A second finalize after success returns `false` without deleting the
// finalized output file.
//
// Parameters:
//   writer: Writer handle to finalize.
//   out_record_count: Optional output receiving total records written on
//     success (`0` on failure or when empty).
//   out_error_message: Optional pointer receiving a heap-allocated error string
//     on failure (free with `XProfEventsDbFreeString`), or `NULL` on success.
//
// Returns:
//   `true` on success, or `false` on failure.
EXPORT_C bool XProfEventsDbFinalizeHloOpsWriter(
    XProfEventsDbHloOpsWriter* writer, uint64_t* out_record_count,
    char** out_error_message);

// Closes any open underlying consumer and frees `writer`.
//
// Passing `NULL` is a no-op. If `writer` opened `output_path` and was not
// successfully finalized, deletes `output_path` after closing the consumer.
EXPORT_C void XProfEventsDbDestroyHloOpsWriter(
    XProfEventsDbHloOpsWriter* writer);

// Converts an XSpace trace file into zero or more per-call Parquet tables
// and/or appends deduplicated HLO ops metadata into `hlo_ops_writer` from a
// single read of `input_path`.
//
// Requirements and behavior:
//   - `(num_tables > 0) == (tables != NULL)` is required, and at least one of
//     `num_tables > 0` or `hlo_ops_writer != NULL` must hold.
//   - When `hlo_ops_writer == NULL`, behaves like
//     `XProfEventsDbXSpaceToParquetTables`.
//   - When `hlo_ops_writer != NULL`, `tables` must not contain `"hlo_ops"` and
//     no `tables[i].output_path` may equal the writer's `output_path`.
//   - `hlo_ops_writer` uses the `batch_size`, `compression_type`,
//     `compression_level`, `max_record_count`, and `skip_if_empty` passed to
//     `XProfEventsDbCreateHloOpsWriter`. The per-call options apply only to
//     `tables` and are ignored (not parsed or validated) when
//     `num_tables == 0`.
//   - HLO ops are read before `"events"` (which mutates `XSpace` in place).
//   - Once `hlo_ops_writer` reaches `max_record_count` (`> 0`), subsequent
//     calls succeed without appending or parsing HLO ops while still exporting
//     any requested `tables`. If `num_tables == 0` and the cap is already
//     reached, `input_path` is not read after non-empty validation.
//   - Any failed call while `hlo_ops_writer != NULL` and not yet finalized
//     poisons the writer so subsequent writes and finalize fail. A write
//     attempted after a successful finalize fails without causing
//     `XProfEventsDbDestroyHloOpsWriter` to delete the finalized file.
//   - When `tables != NULL`, `tables[i].record_count` is initialized to `0` for
//     `0 <= i < num_tables`.
//
// Parameters:
//   input_path: Path to the input XSpace/trace file (e.g. `.xplane.pb`).
//   tables: Array of `num_tables` descriptors, or `NULL` when
//     `num_tables == 0`.
//   num_tables: Number of entries in `tables`.
//   hlo_ops_writer: Optional writer handle to append HLO ops into.
//   batch_size: Per-call Parquet batch size for `tables` (`0` for unspecified).
//   compression_type: Per-call codec name for `tables`, or `NULL` / `""`.
//   compression_level: Per-call compression level for `tables` (`-1` default).
//   max_record_count: Per-call max records per table (`0` for unlimited).
//   out_error_message: Optional pointer receiving a heap-allocated error string
//     on failure (free with `XProfEventsDbFreeString`), or `NULL` on success.
//
// Returns:
//   `true` on success, or `false` on failure.
EXPORT_C bool XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
    const char* input_path, XProfEventsDbTableExport* tables,
    uint32_t num_tables, XProfEventsDbHloOpsWriter* hlo_ops_writer,
    uint32_t batch_size, const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message);

// Converts an XSpace trace file to an Events DB Parquet file.
//
// Parameters:
//   input_path: Path to the input XSpace/trace file (e.g. `.xplane.pb`).
//   output_path: Destination path for the generated `.parquet` file.
//   batch_size: Number of records per Parquet batch (`0` for unspecified).
//   compression_type: Codec name (`"SNAPPY"` or `"ZSTD"`), or `NULL` for
//     unspecified.
//   compression_level: Compression level (`-1` for unspecified).
//   max_record_count: Max records to write (`0` for unlimited).
//   out_error_message: Optional pointer to a `char*`. If not `NULL`, receives a
//     heap-allocated error string on failure that must be freed by the caller
//     using `XProfEventsDbFreeString`. On success, `*out_error_message` is set
//     to `NULL`. If memory allocation fails on error, `*out_error_message` is
//     set to `NULL`.
//
// Returns:
//   `true` on success, or `false` on failure.
EXPORT_C bool XProfEventsDbXSpaceToParquet(
    const char* input_path, const char* output_path, uint32_t batch_size,
    const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message);

#ifdef __cplusplus
}
#endif

#endif  // XPROF_CONVERT_EVENTS_DB_PYTHON_PYWRAP_EVENTS_DB_C_API_H_
