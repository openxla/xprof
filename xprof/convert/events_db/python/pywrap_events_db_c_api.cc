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

#include "xprof/convert/events_db/python/pywrap_events_db_c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "arrow/result.h"  // from @arrow
#include "arrow/util/compression.h"  // from @arrow
#include "arrow/util/type_fwd.h"  // from @arrow
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/hlo_op_meta_parser.h"
#include "xprof/convert/events_db/parquet_record_consumer.h"
#include "xprof/convert/events_db/perf_counter_parser.h"
#include "xprof/convert/events_db/python/gpu_cost_analysis_factory.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/events_db/xspace_parser.h"
#include "xprof/convert/file_utils.h"

struct XProfEventsDbHloOpsWriter {
  std::string output_path;
  bool skip_if_empty = false;
  xprof::events_db::ParquetExportOptions options;
  xprof::events_db::Schema schema;
  std::vector<xprof::events_db::ColumnSpec> columns;
  absl::flat_hash_set<uint64_t> seen_program_ids;
  // Declared after `schema` and `columns` so it is destroyed first.
  std::optional<xprof::events_db::ParquetRecordConsumer> consumer;
  // True once `output_path` was created or opened by this writer (and not yet
  // deleted during `Finalize`).
  bool file_opened = false;
  // True once `max_record_count` is reached so later calls skip HLO parsing.
  bool cap_reached = false;
  // True if any append call returned `ParseStatus::kStoppedEarly`.
  bool stopped_early = false;
  enum class State {
    kOpen,
    kPoisoned,
    kFinalizeFailed,
    kFinalized,
  };
  State state = State::kOpen;
};

namespace {

constexpr char kEventsTableName[] = "events";
constexpr char kHloOpsTableName[] = "hlo_ops";
constexpr char kPerfCountersTableName[] = "perf_counters";

enum class TableKind {
  kEvents,
  kHloOps,
  kPerfCounters,
};

struct TableRequest {
  TableKind kind;
  std::string_view output_path;
  bool skip_if_empty;
  size_t input_index;
};

absl::StatusOr<TableKind> ParseTableName(absl::string_view table_name) {
  if (table_name == kEventsTableName) return TableKind::kEvents;
  if (table_name == kPerfCountersTableName) return TableKind::kPerfCounters;
  if (table_name == kHloOpsTableName) return TableKind::kHloOps;
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown table_name: '", table_name, "'."));
}

// Tables that mutate `XSpace` in place (such as `events`, which runs event
// grouping) must execute after read-only tables.
bool MutatesXSpace(TableKind kind) {
  switch (kind) {
    case TableKind::kPerfCounters:
    case TableKind::kHloOps:
      return false;
    case TableKind::kEvents:
      return true;
  }
  return true;
}

// Returns a heap-allocated copy of the status message, or nullptr if ok.
// We avoid `strdup` here because it is a POSIX-specific function rather than
// standard C++, which causes MSVC deprecation warnings (C4996) on Windows and
// false-positive unused-include diagnostics with clangd's include-cleaner.
char* StatusToCError(const absl::Status& status) {
  if (status.ok()) return nullptr;
  const std::string message = status.ToString();
  char* const result = static_cast<char*>(malloc(message.size() + 1));
  if (result) memcpy(result, message.data(), message.size() + 1);
  return result;
}

absl::StatusOr<std::optional<arrow::Compression::type>> GetCompressionType(
    std::string_view compression_type_str) {
  if (compression_type_str.empty()) return std::nullopt;
  arrow::Result<arrow::Compression::type> codec =
      arrow::util::Codec::GetCompressionType(
          absl::AsciiStrToLower(compression_type_str));
  if (codec.ok()) return *codec;
  return absl::InvalidArgumentError(
      absl::StrCat("Invalid compression type: '", compression_type_str, "'"));
}

absl::StatusOr<xprof::events_db::ParquetExportOptions>
BuildParquetExportOptions(uint32_t batch_size, const char* compression_type,
                          int compression_level, uint64_t max_record_count) {
  xprof::events_db::ParquetExportOptions options;
  if (batch_size > 0) options.batch_size = batch_size;
  if (max_record_count > 0) options.max_record_count = max_record_count;
  if (compression_level >= 0) options.compression_level = compression_level;
  if (compression_type && compression_type[0] != '\0') {
    TF_ASSIGN_OR_RETURN(options.compression_type,
                        GetCompressionType(compression_type));
  }
  if (options.compression_level.has_value() &&
      !options.compression_type.has_value()) {
    return absl::InvalidArgumentError(
        "compression_level requires compression_type to be set.");
  }
  return options;
}

absl::StatusOr<uint64_t> ExportEventsTable(
    tensorflow::profiler::XSpace& xspace, std::string_view output_path,
    const xprof::events_db::ParquetExportOptions& options, bool skip_if_empty) {
  uint64_t record_count = 0;
  {
    xprof::events_db::Schema schema;
    TF_ASSIGN_OR_RETURN(
        xprof::events_db::ParquetRecordConsumer consumer,
        xprof::events_db::ParquetRecordConsumer::Build(
            schema, absl::string_view(output_path.data(), output_path.size()),
            options));
    TF_RETURN_IF_ERROR(
        xprof::events_db::ParseXSpace(xspace, schema, consumer).status());
    record_count = consumer.record_count();
  }
  if (skip_if_empty && record_count == 0) {
    TF_RETURN_IF_ERROR(
        tsl::Env::Default()->DeleteFile(std::string(output_path)));
  }
  return record_count;
}

absl::StatusOr<uint64_t> ExportPerfCountersTable(
    const tensorflow::profiler::XSpace& xspace, std::string_view output_path,
    const xprof::events_db::ParquetExportOptions& options, bool skip_if_empty) {
  if (skip_if_empty && !xprof::events_db::HasPerfCounterEvents(xspace)) {
    return 0;
  }
  uint64_t record_count = 0;
  {
    xprof::events_db::Schema schema;
    const std::vector<xprof::events_db::ColumnSpec> columns =
        xprof::events_db::PerfCounterColumns(schema);
    TF_ASSIGN_OR_RETURN(
        xprof::events_db::ParquetRecordConsumer consumer,
        xprof::events_db::ParquetRecordConsumer::Build(
            columns, absl::string_view(output_path.data(), output_path.size()),
            options));
    TF_RETURN_IF_ERROR(
        xprof::events_db::ParsePerfCounters(xspace, schema, consumer).status());
    record_count = consumer.record_count();
  }
  if (skip_if_empty && record_count == 0) {
    TF_RETURN_IF_ERROR(
        tsl::Env::Default()->DeleteFile(std::string(output_path)));
  }
  return record_count;
}

absl::StatusOr<uint64_t> ExportHloOpsTable(
    const tensorflow::profiler::XSpace& xspace, std::string_view output_path,
    const xprof::events_db::ParquetExportOptions& options, bool skip_if_empty) {
  if (skip_if_empty && !xprof::events_db::HasHloOpMetas(xspace)) {
    return 0;
  }
  const xprof::events_db::ParquetExportOptions hlo_options =
      xprof::events_db::HloOpMetaParquetExportOptions(options);
  uint64_t record_count = 0;
  {
    xprof::events_db::Schema schema;
    const std::vector<xprof::events_db::ColumnSpec> columns =
        xprof::events_db::HloOpMetaColumns(schema);
    TF_ASSIGN_OR_RETURN(
        xprof::events_db::ParquetRecordConsumer consumer,
        xprof::events_db::ParquetRecordConsumer::Build(
            columns, absl::string_view(output_path.data(), output_path.size()),
            hlo_options));
    xprof::events_db::HloOpMetaParseOptions parse_options;
    parse_options.cost_analysis_factory =
        xprof::events_db::CreateGpuHloCostAnalysisFactory(xspace);
    TF_RETURN_IF_ERROR(xprof::events_db::ParseHloOpMetas(
                           xspace, schema, consumer, parse_options)
                           .status());
    record_count = consumer.record_count();
  }
  if (skip_if_empty && record_count == 0) {
    TF_RETURN_IF_ERROR(
        tsl::Env::Default()->DeleteFile(std::string(output_path)));
  }
  return record_count;
}

// Validates options and allocates a lazy writer without opening `output_path`.
absl::StatusOr<std::unique_ptr<XProfEventsDbHloOpsWriter>>
CreateHloOpsWriterImpl(const char* output_path, bool skip_if_empty,
                       uint32_t batch_size, const char* compression_type,
                       int compression_level, uint64_t max_record_count) {
  if (!output_path || output_path[0] == '\0') {
    return absl::InvalidArgumentError("output_path must not be null or empty.");
  }
  if (batch_size >
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return absl::InvalidArgumentError(
        "batch_size must be in [0, int32_t::max].");
  }
  TF_ASSIGN_OR_RETURN(
      xprof::events_db::ParquetExportOptions options,
      BuildParquetExportOptions(batch_size, compression_type, compression_level,
                                max_record_count));
  options = xprof::events_db::HloOpMetaParquetExportOptions(std::move(options));

  auto writer = std::make_unique<XProfEventsDbHloOpsWriter>();
  writer->output_path = output_path;
  writer->skip_if_empty = skip_if_empty;
  writer->options = std::move(options);
  writer->columns = xprof::events_db::HloOpMetaColumns(writer->schema);
  return writer;
}

// Lazily opens the Parquet consumer on first write or eager empty finalize.
absl::Status OpenWriterConsumerIfNeeded(XProfEventsDbHloOpsWriter& writer) {
  if (writer.consumer.has_value()) return absl::OkStatus();
  const bool existed_before =
      tsl::Env::Default()->FileExists(writer.output_path).ok();
  absl::StatusOr<xprof::events_db::ParquetRecordConsumer> consumer =
      xprof::events_db::ParquetRecordConsumer::Build(
          writer.columns,
          absl::string_view(writer.output_path.data(),
                            writer.output_path.size()),
          writer.options);
  if (!consumer.ok()) {
    // `ParquetRecordConsumer::Build` creates `output_path` before opening the
    // Parquet writer. Mark `file_opened` only when a previously absent file was
    // created, so we never delete an unrelated pre-existing entry on failure.
    if (!existed_before &&
        tsl::Env::Default()->FileExists(writer.output_path).ok()) {
      writer.file_opened = true;
    }
    return consumer.status();
  }
  writer.consumer.emplace(std::move(*consumer));
  writer.file_opened = true;
  return absl::OkStatus();
}

// Streams unseen HLO ops from `xspace` into `writer` unless capped.
absl::Status AppendHloOpsToWriter(XProfEventsDbHloOpsWriter& writer,
                                  const tensorflow::profiler::XSpace& xspace) {
  if (writer.cap_reached) return absl::OkStatus();
  if (!xprof::events_db::HasHloOpMetas(xspace, &writer.seen_program_ids)) {
    return absl::OkStatus();
  }
  TF_RETURN_IF_ERROR(OpenWriterConsumerIfNeeded(writer));
  xprof::events_db::HloOpMetaParseOptions parse_options;
  parse_options.seen_program_ids = &writer.seen_program_ids;
  parse_options.cost_analysis_factory =
      xprof::events_db::CreateGpuHloCostAnalysisFactory(xspace);
  TF_ASSIGN_OR_RETURN(const xprof::events_db::ParseStatus parse_status,
                      xprof::events_db::ParseHloOpMetas(
                          xspace, writer.schema,
                          xprof::events_db::RecordConsumerRef(*writer.consumer)
                              .WithoutFinalize(),
                          parse_options));
  if (parse_status == xprof::events_db::ParseStatus::kStoppedEarly) {
    writer.stopped_early = true;
    writer.cap_reached = true;
  } else if (writer.options.max_record_count.has_value() &&
             writer.consumer->record_count() >=
                 *writer.options.max_record_count) {
    writer.cap_reached = true;
  }
  return absl::OkStatus();
}

absl::Status ValidateWriterOpen(const XProfEventsDbHloOpsWriter& writer) {
  switch (writer.state) {
    case XProfEventsDbHloOpsWriter::State::kOpen:
      return absl::OkStatus();
    case XProfEventsDbHloOpsWriter::State::kFinalizeFailed:
    case XProfEventsDbHloOpsWriter::State::kFinalized:
      return absl::FailedPreconditionError(
          "HLO ops writer has already been finalized.");
    case XProfEventsDbHloOpsWriter::State::kPoisoned:
      return absl::FailedPreconditionError(
          "HLO ops writer is poisoned due to a previous error.");
  }
  return absl::InternalError("Unknown HLO ops writer state.");
}

// Flushes, closes, and finalizes `writer`, omitting empty output if requested.
absl::Status FinalizeHloOpsWriterImpl(XProfEventsDbHloOpsWriter* writer,
                                      uint64_t* out_record_count) {
  if (out_record_count != nullptr) *out_record_count = 0;
  if (writer == nullptr) {
    return absl::InvalidArgumentError("writer must not be null.");
  }
  TF_RETURN_IF_ERROR(ValidateWriterOpen(*writer));

  // Mark as failed up front; promoted to `kFinalized` once all steps succeed.
  writer->state = XProfEventsDbHloOpsWriter::State::kFinalizeFailed;
  const uint64_t initial_count =
      writer->consumer.has_value() ? writer->consumer->record_count() : 0;
  if (initial_count == 0 && !writer->skip_if_empty) {
    const absl::Status open_status = OpenWriterConsumerIfNeeded(*writer);
    if (!open_status.ok()) {
      writer->consumer.reset();
      return open_status;
    }
  }

  uint64_t record_count = 0;
  if (writer->consumer.has_value()) {
    const xprof::events_db::ParseStatus final_parse_status =
        writer->stopped_early ? xprof::events_db::ParseStatus::kStoppedEarly
                              : xprof::events_db::ParseStatus::kComplete;
    const absl::Status finalize_status =
        writer->consumer->Finalize(final_parse_status);
    record_count = writer->consumer->record_count();
    writer->consumer.reset();
    if (!finalize_status.ok()) {
      return finalize_status;
    }
  }

  if (record_count == 0 && writer->skip_if_empty && writer->file_opened) {
    const absl::Status delete_status =
        tsl::Env::Default()->DeleteFile(writer->output_path);
    if (!delete_status.ok()) {
      return delete_status;
    }
    writer->file_opened = false;
  }

  writer->state = XProfEventsDbHloOpsWriter::State::kFinalized;
  if (out_record_count != nullptr) *out_record_count = record_count;
  return absl::OkStatus();
}

absl::Status XProfEventsDbXSpaceToParquetTablesImpl(
    const char* input_path, XProfEventsDbTableExport* tables,
    uint32_t num_tables, XProfEventsDbHloOpsWriter* hlo_ops_writer,
    uint32_t batch_size, const char* compression_type, int compression_level,
    uint64_t max_record_count) {
  if (tables != nullptr) {
    for (uint32_t i = 0; i < num_tables; ++i) {
      tables[i].record_count = 0;
    }
  }

  if (hlo_ops_writer != nullptr) {
    TF_RETURN_IF_ERROR(ValidateWriterOpen(*hlo_ops_writer));
  }

  if (!input_path || input_path[0] == '\0') {
    return absl::InvalidArgumentError("input_path must not be null or empty.");
  }
  if ((num_tables > 0) != (tables != nullptr)) {
    if (tables == nullptr) {
      return absl::InvalidArgumentError(
          "tables must not be null when num_tables is greater than 0.");
    }
    return absl::InvalidArgumentError(
        "tables must be null when num_tables is 0; num_tables must be at least "
        "1 when tables is non-null.");
  }
  if (num_tables == 0 && hlo_ops_writer == nullptr) {
    return absl::InvalidArgumentError(
        "tables must not be null and num_tables must be at least 1 when "
        "hlo_ops_writer is null.");
  }

  std::vector<TableRequest> requests;
  requests.reserve(num_tables);
  absl::flat_hash_set<TableKind> seen_tables;
  absl::flat_hash_set<std::string_view> seen_output_paths;

  for (uint32_t i = 0; i < num_tables; ++i) {
    const XProfEventsDbTableExport& entry = tables[i];
    if (!entry.table_name || entry.table_name[0] == '\0') {
      return absl::InvalidArgumentError(
          "table_name must not be null or empty.");
    }
    if (!entry.output_path || entry.output_path[0] == '\0') {
      return absl::InvalidArgumentError(
          "output_path must not be null or empty.");
    }
    TF_ASSIGN_OR_RETURN(const TableKind kind, ParseTableName(entry.table_name));
    if (hlo_ops_writer != nullptr && kind == TableKind::kHloOps) {
      return absl::InvalidArgumentError(
          "Cannot include 'hlo_ops' in tables when hlo_ops_writer is "
          "provided.");
    }
    const std::string_view output_path(entry.output_path);
    if (hlo_ops_writer != nullptr &&
        output_path == hlo_ops_writer->output_path) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate output_path colliding with hlo_ops_writer: '",
                       output_path, "'."));
    }
    if (!seen_output_paths.insert(output_path).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate output_path: '", output_path, "'."));
    }
    if (!seen_tables.insert(kind).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate table_name: '", entry.table_name, "'."));
    }
    requests.push_back(TableRequest{kind, output_path, entry.skip_if_empty,
                                    static_cast<size_t>(i)});
  }

  xprof::events_db::ParquetExportOptions options;
  if (num_tables > 0) {
    TF_ASSIGN_OR_RETURN(options, BuildParquetExportOptions(
                                     batch_size, compression_type,
                                     compression_level, max_record_count));
  }

  const bool should_append_hlo =
      hlo_ops_writer != nullptr && !hlo_ops_writer->cap_reached;
  if (num_tables == 0 && !should_append_hlo) {
    return absl::OkStatus();
  }

  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(input_path, &xspace));

  if (should_append_hlo) {
    TF_RETURN_IF_ERROR(AppendHloOpsToWriter(*hlo_ops_writer, xspace));
  }

  std::stable_partition(
      requests.begin(), requests.end(),
      [](const TableRequest& req) { return !MutatesXSpace(req.kind); });

  for (const TableRequest& req : requests) {
    uint64_t record_count = 0;
    switch (req.kind) {
      case TableKind::kEvents: {
        TF_ASSIGN_OR_RETURN(
            record_count,
            ExportEventsTable(xspace, req.output_path, options,
                              req.skip_if_empty));
        break;
      }
      case TableKind::kPerfCounters: {
        TF_ASSIGN_OR_RETURN(
            record_count,
            ExportPerfCountersTable(xspace, req.output_path, options,
                                    req.skip_if_empty));
        break;
      }
      case TableKind::kHloOps: {
        TF_ASSIGN_OR_RETURN(record_count,
                            ExportHloOpsTable(xspace, req.output_path, options,
                                              req.skip_if_empty));
        break;
      }
    }
    tables[req.input_index].record_count = record_count;
  }

  return absl::OkStatus();
}

}  // namespace

extern "C" {

EXPORT_C void XProfEventsDbFreeString(char* str) { free(str); }

EXPORT_C XProfEventsDbHloOpsWriter* XProfEventsDbCreateHloOpsWriter(
    const char* output_path, bool skip_if_empty, uint32_t batch_size,
    const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message) {
  if (out_error_message) *out_error_message = nullptr;
  absl::StatusOr<std::unique_ptr<XProfEventsDbHloOpsWriter>> writer =
      CreateHloOpsWriterImpl(output_path, skip_if_empty, batch_size,
                             compression_type, compression_level,
                             max_record_count);
  if (!writer.ok()) {
    if (out_error_message) *out_error_message = StatusToCError(writer.status());
    return nullptr;
  }
  return writer->release();
}

EXPORT_C bool XProfEventsDbFinalizeHloOpsWriter(
    XProfEventsDbHloOpsWriter* writer, uint64_t* out_record_count,
    char** out_error_message) {
  if (out_error_message) *out_error_message = nullptr;
  const absl::Status status =
      FinalizeHloOpsWriterImpl(writer, out_record_count);
  if (out_error_message) *out_error_message = StatusToCError(status);
  return status.ok();
}

EXPORT_C void XProfEventsDbDestroyHloOpsWriter(
    XProfEventsDbHloOpsWriter* writer) {
  if (writer == nullptr) return;
  writer->consumer.reset();
  if (writer->file_opened &&
      writer->state != XProfEventsDbHloOpsWriter::State::kFinalized) {
    const absl::Status status =
        tsl::Env::Default()->DeleteFile(writer->output_path);
    if (!status.ok() && !absl::IsNotFound(status)) {
      LOG(WARNING) << "Failed to delete unfinalized HLO ops Parquet file '"
                   << writer->output_path << "': " << status;
    }
  }
  delete writer;
}

EXPORT_C bool XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
    const char* input_path, XProfEventsDbTableExport* tables,
    uint32_t num_tables, XProfEventsDbHloOpsWriter* hlo_ops_writer,
    uint32_t batch_size, const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message) {
  if (out_error_message) *out_error_message = nullptr;
  const absl::Status status = XProfEventsDbXSpaceToParquetTablesImpl(
      input_path, tables, num_tables, hlo_ops_writer, batch_size,
      compression_type, compression_level, max_record_count);
  if (!status.ok() && hlo_ops_writer != nullptr &&
      hlo_ops_writer->state == XProfEventsDbHloOpsWriter::State::kOpen) {
    hlo_ops_writer->state = XProfEventsDbHloOpsWriter::State::kPoisoned;
    hlo_ops_writer->consumer.reset();
  }
  if (out_error_message) *out_error_message = StatusToCError(status);
  return status.ok();
}

EXPORT_C bool XProfEventsDbXSpaceToParquetTables(
    const char* input_path, XProfEventsDbTableExport* tables,
    uint32_t num_tables, uint32_t batch_size, const char* compression_type,
    int compression_level, uint64_t max_record_count,
    char** out_error_message) {
  return XProfEventsDbXSpaceToParquetTablesWithHloOpsWriter(
      input_path, tables, num_tables, /*hlo_ops_writer=*/nullptr, batch_size,
      compression_type, compression_level, max_record_count, out_error_message);
}

EXPORT_C bool XProfEventsDbXSpaceToParquet(
    const char* input_path, const char* output_path, uint32_t batch_size,
    const char* compression_type, int compression_level,
    uint64_t max_record_count, char** out_error_message) {
  XProfEventsDbTableExport table{/*table_name=*/kEventsTableName,
                                 /*output_path=*/output_path,
                                 /*skip_if_empty=*/false,
                                 /*record_count=*/0};
  return XProfEventsDbXSpaceToParquetTables(
      input_path, &table, /*num_tables=*/1, batch_size, compression_type,
      compression_level, max_record_count, out_error_message);
}

}  // extern "C"
