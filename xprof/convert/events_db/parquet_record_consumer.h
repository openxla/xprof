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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARQUET_RECORD_CONSUMER_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARQUET_RECORD_CONSUMER_H_

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "arrow/util/type_fwd.h"  // from @arrow
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"

namespace xprof::events_db {

// Returns a single-threaded executor
// (`CreateXprofThreadPoolExecutor("parquet_writer", 1)`) for asynchronous
// background batch writing.
std::unique_ptr<tensorflow::profiler::Executor>
DefaultParquetWriterExecutorFactory();

// Configuration options for exporting events DB records to Apache Parquet.
struct ParquetExportOptions {
  // If set, at most this many records will be written before early stopping.
  std::optional<uint64_t> max_record_count = std::nullopt;

  // Number of records buffered before flushing a batch to disk. If unset
  // (`std::nullopt`), a default value is used and could change in the future.
  // Do not rely on the default value used in the implementation.
  std::optional<uint32_t> batch_size = std::nullopt;

  // Compression codec applied to Parquet data pages (e.g.
  // `arrow::Compression::UNCOMPRESSED`, `arrow::Compression::SNAPPY`,
  // `arrow::Compression::ZSTD`). If unset (`std::nullopt`), no compression
  // codec is explicitly configured on the underlying writer.
  std::optional<arrow::Compression::type> compression_type = std::nullopt;

  // Compressor-specific compression level (e.g. 1-22 for ZSTD, 1-9 for GZIP).
  // If unset (`std::nullopt`), no compression level is explicitly configured
  // on the underlying writer, leaving it to the compressor's default behavior.
  std::optional<int> compression_level = std::nullopt;

  // Per-column dictionary page size limit in bytes before falling back to
  // PLAIN encoding. Must be in `[1, 1 GiB]` if set. When unset, uses Parquet's
  // default (1 MiB). Because Parquet checks the limit after each write chunk,
  // an emitted dictionary page can exceed this limit by up to one chunk (or
  // one oversized single record).
  std::optional<uint64_t> dictionary_page_size_limit = std::nullopt;

  // When `true`, disables column and page min-max statistics, page indexes,
  // and size statistics across all columns. When `false` (default), keeps
  // Parquet's default settings.
  bool disable_statistics = false;

  // Maximum rows per Parquet row group. Setting this or `max_batch_bytes`
  // enables streaming mode (buffered row groups spanning multiple batches,
  // rotating when this row count, the internal buffered-memory threshold, or a
  // 32-bit slice/row-group encoding guard is reached). When both are unset,
  // default mode writes each batch as its own unbuffered row group via the
  // lock-free ingestion path. Must be in `[1, INT32_MAX]` if set; defaults to
  // Parquet's `DEFAULT_MAX_ROW_GROUP_LENGTH` (1,048,576) in streaming mode when
  // only `max_batch_bytes` is set.
  std::optional<uint32_t> max_row_group_rows = std::nullopt;

  // Approximate cap (in bytes) on variable-length payload (strings and vector
  // elements, including 4-byte Parquet byte-array length prefixes) buffered in
  // an active batch. Setting this or `max_row_group_rows` enables streaming
  // mode (post-seal byte-budgeted ingestion, buffered row groups, slice and
  // row-group encoding guards, and per-batch buffer release). A batch is sealed
  // after adding the record that reaches or exceeds the limit, so it may exceed
  // `max_batch_bytes` by at most one record. Must be positive if set; defaults
  // to 64 MiB in streaming mode when only `max_row_group_rows` is set.
  std::optional<uint64_t> max_batch_bytes = std::nullopt;
};

// Returns `ParquetExportOptions` tuned for HLO op metadata tables (wide text
// columns with repeated values), starting from `base` and preserving
// caller-supplied `max_record_count`, `compression_type`, `compression_level`,
// and explicit values of `max_batch_bytes`, `dictionary_page_size_limit`, and
// `max_row_group_rows`.
//
// `batch_size` and `max_row_group_rows` mapping:
// - Neither set: `batch_size = 1024`, `max_row_group_rows = 262144`.
// - `batch_size > 0` only: `max_row_group_rows = batch_size`,
//   `batch_size = min(batch_size, 1024)`.
// - `batch_size == 0` only: left as `0` so `ParquetRecordConsumer::Build`
//   rejects it.
// - `max_row_group_rows > 0` only: `batch_size = min(max_row_group_rows, 1024)`
//   (if `0`, left unset so `Build` rejects `max_row_group_rows`).
// - Both set: both preserved unchanged.
//
// Defaults unset `max_batch_bytes` and `dictionary_page_size_limit` to 64 MiB
// each, and sets `disable_statistics = true` unconditionally (clear it on the
// returned struct if statistics are needed).
ParquetExportOptions HloOpMetaParquetExportOptions(
    ParquetExportOptions base = {});

class ParquetRecordConsumer;

namespace internal {

// Internal byte and element limits used by `ParquetRecordConsumer` to keep
// Arrow and Parquet 32-bit counters in range. The first five array/row fields
// apply in buffered/streaming mode only (default mode uses the compiled
// defaults). Exposed so tests can exercise overflow guards with small inputs
// without pulling Arrow headers into this public header.
struct ParquetWriteLimits {
  uint64_t max_single_string_bytes =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 1024;
  uint64_t max_binary_bytes =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 1;
  uint64_t max_list_elements =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 1;
  uint64_t max_single_row_list_encoded_limit =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 1024;
  uint64_t max_single_row_numeric_list_bytes = 1ULL << 30;
  uint64_t max_row_group_buffered_bytes = 256ULL << 20;
  uint64_t max_arrow_slice_encoded_bytes = 128ULL << 20;
  uint64_t max_dictionary_page_size_limit = 1ULL << 30;
  uint64_t dict_slack_bytes = 1024;
  uint64_t max_dict_encoded_bytes =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t default_streaming_max_batch_bytes = 64ULL << 20;
};

// Same as `ParquetRecordConsumer::Build(columns, ...)`, using caller-supplied
// internal `limits`.
absl::StatusOr<ParquetRecordConsumer> BuildParquetRecordConsumerWithLimits(
    absl::Span<const ColumnSpec> columns, absl::string_view file_path,
    tensorflow::profiler::ExecutorFactoryRef executor_factory,
    ParquetExportOptions options, const ParquetWriteLimits& limits);

}  // namespace internal

// Thread-safe consumer that streams and writes `Record` instances to an Apache
// Parquet file in batches.
class ParquetRecordConsumer {
 public:
  // Creates a `ParquetRecordConsumer` exporting the standard trace-event schema
  // with a custom executor factory.
  //
  // Note: The consumer enqueues at most one background task at a time (to flush
  // completed batches sequentially). Supplying an `executor_factory` that
  // creates a multi-threaded executor does not increase parallelism and wastes
  // resources; a single-threaded executor is strongly recommended (such as
  // `DefaultParquetWriterExecutorFactory`).
  static absl::StatusOr<ParquetRecordConsumer> Build(
      Schema& schema, absl::string_view file_path,
      tensorflow::profiler::ExecutorFactoryRef executor_factory,
      ParquetExportOptions options = {});

  // Creates a `ParquetRecordConsumer` exporting the standard trace-event schema
  // using the default single-threaded executor factory
  // (`DefaultParquetWriterExecutorFactory`).
  static absl::StatusOr<ParquetRecordConsumer> Build(
      Schema& schema, absl::string_view file_path,
      ParquetExportOptions options = {}) {
    return Build(schema, file_path, DefaultParquetWriterExecutorFactory,
                 std::move(options));
  }

  // Creates a `ParquetRecordConsumer` exporting the specified `columns` in
  // caller-provided order with a custom executor factory.
  //
  // Returns `InvalidArgumentError` before opening `file_path` if `columns` is
  // empty, or if any entry has an invalid `FieldIndex`, an unrecognized
  // `FieldType`, an empty or duplicate name, or a duplicate `FieldIndex`.
  static absl::StatusOr<ParquetRecordConsumer> Build(
      absl::Span<const ColumnSpec> columns, absl::string_view file_path,
      tensorflow::profiler::ExecutorFactoryRef executor_factory,
      ParquetExportOptions options = {});

  // Creates a `ParquetRecordConsumer` exporting the specified `columns` using
  // the default single-threaded executor factory
  // (`DefaultParquetWriterExecutorFactory`).
  static absl::StatusOr<ParquetRecordConsumer> Build(
      absl::Span<const ColumnSpec> columns, absl::string_view file_path,
      ParquetExportOptions options = {}) {
    return Build(columns, file_path, DefaultParquetWriterExecutorFactory,
                 std::move(options));
  }

  ~ParquetRecordConsumer();

  ParquetRecordConsumer(const ParquetRecordConsumer&) = delete;
  ParquetRecordConsumer(ParquetRecordConsumer&&);

  ParquetRecordConsumer& operator=(const ParquetRecordConsumer&) = delete;
  ParquetRecordConsumer& operator=(ParquetRecordConsumer&&);

  // Appends a record to the in-memory batch. Flushes to Parquet when
  // `batch_size` (or `max_batch_bytes` in streaming mode) is reached. Returns
  // `StepControl::kStop` if `max_record_count` is specified and reached. In
  // default mode, if a batch's total (non-deduplicated) encoded bytes for any
  // string or list column exceed about 2 GiB (including 4-byte string length
  // prefixes), writing fails asynchronously with `ResourceExhaustedError`
  // (surfaced by a later `Consume` or `Finalize`); use a smaller `batch_size`
  // or enable streaming mode. In streaming mode, returns
  // `ResourceExhaustedError` directly if a single record exceeds the per-record
  // string or list limits, without incrementing `record_count` or poisoning the
  // consumer. If `max_record_count` is not specified, returns failure if called
  // more than 2^64 times.
  absl::StatusOr<StepControl> Consume(Record& record);

  // Flushes any remaining buffered records and closes the Parquet file.
  // Returns `result.status()` if non-OK, or any write or close error
  // (including `ResourceExhaustedError` for oversized batches).
  absl::Status Finalize(const absl::StatusOr<ParseStatus>& result);

  // Returns the number of records accepted by `Consume` so far. Once `Finalize`
  // succeeds, this equals the number of rows written (on write or finalization
  // error, it may include records that were not written).
  uint64_t record_count() const;

 private:
  friend absl::StatusOr<ParquetRecordConsumer>
  internal::BuildParquetRecordConsumerWithLimits(
      absl::Span<const ColumnSpec> columns, absl::string_view file_path,
      tensorflow::profiler::ExecutorFactoryRef executor_factory,
      ParquetExportOptions options, const internal::ParquetWriteLimits& limits);

  struct Impl;

  explicit ParquetRecordConsumer(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace xprof::events_db

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PARQUET_RECORD_CONSUMER_H_
