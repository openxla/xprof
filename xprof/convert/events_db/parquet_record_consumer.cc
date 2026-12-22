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

#include "xprof/convert/events_db/parquet_record_consumer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/io/api.h"  // from @arrow  // IWYU pragma: keep
#include "parquet/arrow/writer.h"  // from @arrow
#include "parquet/properties.h"  // from @arrow
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xprof/convert/events_db/arrow_utils.h"
#include "xprof/convert/events_db/event_utils.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/events_db/tsl_arrow_output_stream.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"

namespace xprof::events_db {
namespace {

template <typename T>
struct PositionedColumn {
  using ValueType = T;
  internal::Column<T> column;
  size_t output_pos;
};

template <typename T>
struct TypeTag {
  using type = T;
};

template <typename Variant>
struct ColumnBucketsFor;

template <typename... Ts>
struct ColumnBucketsFor<std::variant<std::monostate, Ts...>> {
  using type = std::tuple<std::vector<PositionedColumn<Ts>>...>;
};

using ColumnBuckets = ColumnBucketsFor<FieldValue>::type;

template <typename Fn, size_t... Is>
bool DispatchFieldTypeImpl(FieldType type, Fn&& fn,
                           std::index_sequence<Is...>) {
  const size_t target = static_cast<size_t>(type);
  auto try_index = [&](auto index_constant) -> bool {
    constexpr size_t kIdx = decltype(index_constant)::value + 1;
    if (target != kIdx) return false;
    fn(TypeTag<std::variant_alternative_t<kIdx, FieldValue>>{});
    return true;
  };
  return (try_index(std::integral_constant<size_t, Is>{}) || ...);
}

template <typename Fn>
bool DispatchFieldType(FieldType type, Fn&& fn) {
  return DispatchFieldTypeImpl(
      type, std::forward<Fn>(fn),
      std::make_index_sequence<std::variant_size_v<FieldValue> - 1>{});
}

static_assert(parquet::DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT > 0);

absl::Status ValidateLimits(const internal::ParquetWriteLimits& limits) {
  if (limits.max_dict_encoded_bytes >
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return absl::InvalidArgumentError(
        "max_dict_encoded_bytes must not exceed int32_t::max.");
  }
  if (limits.dict_slack_bytes >= limits.max_dict_encoded_bytes ||
      limits.max_dictionary_page_size_limit >=
          limits.max_dict_encoded_bytes - limits.dict_slack_bytes) {
    return absl::InvalidArgumentError(
        "max_dictionary_page_size_limit + dict_slack_bytes must be less than "
        "max_dict_encoded_bytes.");
  }
  if (limits.max_row_group_buffered_bytes == 0 ||
      limits.max_row_group_buffered_bytes >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        "max_row_group_buffered_bytes must be in [1, int64_t::max].");
  }
  return absl::OkStatus();
}

uint64_t EffectiveDictionaryPageSizeLimit(const ParquetExportOptions& options) {
  return options.dictionary_page_size_limit.value_or(
      static_cast<uint64_t>(parquet::DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT));
}

absl::Status ValidateOptions(const ParquetExportOptions& options,
                             const internal::ParquetWriteLimits& limits) {
  TF_RETURN_IF_ERROR(ValidateLimits(limits));
  if (options.batch_size.has_value() && *options.batch_size == 0) {
    return absl::InvalidArgumentError("batch_size must be positive.");
  }
  if (options.compression_level.has_value() &&
      !options.compression_type.has_value()) {
    return absl::InvalidArgumentError(
        "compression_level requires compression_type to be set.");
  }
  if (options.dictionary_page_size_limit.has_value() &&
      *options.dictionary_page_size_limit == 0) {
    return absl::InvalidArgumentError(
        "dictionary_page_size_limit must be positive.");
  }
  const uint64_t effective_dict_limit =
      EffectiveDictionaryPageSizeLimit(options);
  if (effective_dict_limit > limits.max_dictionary_page_size_limit) {
    return absl::InvalidArgumentError(absl::StrCat(
        "dictionary_page_size_limit (", effective_dict_limit,
        ") exceeds maximum (", limits.max_dictionary_page_size_limit, ")."));
  }
  if (options.max_row_group_rows.has_value() &&
      (*options.max_row_group_rows == 0 ||
       *options.max_row_group_rows >
           static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))) {
    return absl::InvalidArgumentError(
        "max_row_group_rows must be in [1, int32_t::max].");
  }
  return absl::OkStatus();
}

uint64_t EncodedStringArrayBytes(const arrow::StringArray& array) {
  return static_cast<uint64_t>(array.total_values_length()) +
         static_cast<uint64_t>(array.length()) * sizeof(uint32_t);
}

// Returns the maximum total (non-deduplicated) Parquet-encoded byte count
// across variable-length and fixed-width list columns in `arrays`.
uint64_t MaxEncodedColumnBytes(
    absl::Span<const std::shared_ptr<arrow::Array>> arrays) {
  uint64_t max_bytes = 0;
  for (const std::shared_ptr<arrow::Array>& array : arrays) {
    const arrow::Array* values = array.get();
    if (array->type_id() == arrow::Type::LIST) {
      values = static_cast<const arrow::ListArray&>(*array).values().get();
    }
    uint64_t encoded_bytes = 0;
    if (values->type_id() == arrow::Type::STRING) {
      encoded_bytes = EncodedStringArrayBytes(
          static_cast<const arrow::StringArray&>(*values));
    } else if (array->type_id() == arrow::Type::LIST) {
      if (const int32_t width = values->type()->byte_width(); width > 0) {
        encoded_bytes = static_cast<uint64_t>(values->length()) *
                        static_cast<uint64_t>(width);
      }
    }
    max_bytes = std::max(max_bytes, encoded_bytes);
  }
  return max_bytes;
}

// Rejects batches whose encoded variable-length or list column bytes exceed
// `max_encoded_bytes`, keeping Parquet's 32-bit dictionary encoder counter in
// range when writing a single batch per row group.
absl::Status ValidateDefaultBatchForDictEncoder(
    absl::Span<const std::shared_ptr<arrow::Array>> arrays,
    uint64_t max_encoded_bytes) {
  const uint64_t encoded_bytes = MaxEncodedColumnBytes(arrays);
  if (encoded_bytes > max_encoded_bytes) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Batch column encoded size (", encoded_bytes,
                     " bytes) exceeds Parquet dictionary encoder limit (",
                     max_encoded_bytes, " bytes); use a smaller batch_size."));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<arrow::DataType>> ArrowTypeForFieldType(
    FieldType type) {
  std::shared_ptr<arrow::DataType> arrow_type;
  if (DispatchFieldType(type, [&](auto tag) {
        arrow_type = internal::GetArrowType<typename decltype(tag)::type>();
      })) {
    return arrow_type;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unrecognized FieldType: ", static_cast<int>(type)));
}

absl::StatusOr<std::shared_ptr<arrow::Schema>> ValidateAndCreateArrowSchema(
    absl::Span<const ColumnSpec> columns) {
  if (columns.empty()) {
    return absl::InvalidArgumentError("columns must not be empty.");
  }
  absl::flat_hash_set<absl::string_view> seen_names;
  seen_names.reserve(columns.size());
  absl::flat_hash_set<FieldIndex> seen_fields;
  seen_fields.reserve(columns.size());
  arrow::FieldVector fields;
  fields.reserve(columns.size());

  for (size_t i = 0; i < columns.size(); ++i) {
    const ColumnSpec& col = columns[i];
    if (!col.field.is_valid()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column at index ", i, " has an invalid FieldIndex."));
    }
    if (col.name.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Column at index ", i, " has an empty name."));
    }
    TF_ASSIGN_OR_RETURN(std::shared_ptr<arrow::DataType> arrow_type,
                        ArrowTypeForFieldType(col.type));
    if (!seen_names.insert(col.name).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate column name: '", col.name, "'."));
    }
    if (!seen_fields.insert(col.field).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate FieldIndex for column: '", col.name, "'."));
    }
    fields.push_back(
        arrow::field(col.name, std::move(arrow_type), /*nullable=*/true));
  }
  return arrow::schema(std::move(fields));
}

template <typename T>
void AppendBucketColumn(ColumnBuckets& buckets, FieldIndex field,
                        absl::string_view name, uint32_t batch_size,
                        size_t output_pos) {
  std::get<std::vector<PositionedColumn<T>>>(buckets).push_back(
      PositionedColumn<T>{
          internal::Column<T>(TypedFieldIndex<T>(field), name, batch_size),
          output_pos});
}

ColumnBuckets CreateColumnBuckets(absl::Span<const ColumnSpec> columns,
                                  uint32_t batch_size) {
  std::array<size_t, std::variant_size_v<FieldValue>> counts{};
  for (const ColumnSpec& col : columns) {
    ++counts[static_cast<size_t>(col.type)];
  }
  ColumnBuckets buckets;
  auto reserve_bucket = [&](auto& vec) {
    using ValueT = typename std::decay_t<decltype(vec)>::value_type::ValueType;
    vec.reserve(counts[static_cast<size_t>(FieldTypeOf<ValueT>())]);
  };
  std::apply([&](auto&... bucket) { (reserve_bucket(bucket), ...); }, buckets);

  for (size_t pos = 0; pos < columns.size(); ++pos) {
    const ColumnSpec& col = columns[pos];
    DispatchFieldType(col.type, [&](auto tag) {
      AppendBucketColumn<typename decltype(tag)::type>(
          buckets, col.field, col.name, batch_size, pos);
    });
  }
  return buckets;
}

struct Batch {
  Batch(absl::Span<const ColumnSpec> columns, uint32_t batch_size)
      : buckets(CreateColumnBuckets(columns, batch_size)),
        num_columns(columns.size()) {}

  void Fill(Record& record, uint32_t index) {
    auto fill_bucket = [&](auto& cols) {
      for (auto& entry : cols) {
        entry.column.Set(record, index);
      }
    };
    std::apply([&](auto&... bucket) { (fill_bucket(bucket), ...); }, buckets);
  }

  absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> ToArrowArrays(
      uint32_t count) const {
    return ToArrowArrays(0, count);
  }

  absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> ToArrowArrays(
      uint32_t offset, uint32_t count) const {
    std::vector<std::shared_ptr<arrow::Array>> arrays(num_columns);
    absl::Status status = absl::OkStatus();
    auto convert_bucket = [&](const auto& cols) {
      for (const auto& entry : cols) {
        if (!status.ok()) return;
        absl::StatusOr<std::shared_ptr<arrow::Array>> array =
            entry.column.ToArrowArraySlice(offset, count);
        if (array.ok()) {
          arrays[entry.output_pos] = std::move(*array);
        } else {
          status = array.status();
          return;
        }
      }
    };
    std::apply([&](const auto&... bucket) { (convert_bucket(bucket), ...); },
               buckets);
    TF_RETURN_IF_ERROR(status);
    return arrays;
  }

  ColumnBuckets buckets;
  size_t num_columns;
  std::atomic<uint32_t> ready_count{0};
};

}  // namespace

std::unique_ptr<tensorflow::profiler::Executor>
DefaultParquetWriterExecutorFactory() {
  return tensorflow::profiler::CreateXprofThreadPoolExecutor("parquet_writer",
                                                             1);
}

struct ParquetRecordConsumer::Impl {
  Impl(absl::Span<const ColumnSpec> columns, absl::string_view file_path,
       std::unique_ptr<tensorflow::profiler::Executor> executor,
       ParquetExportOptions options, uint64_t max_default_dict_bytes,
       uint64_t max_row_group_buffered_bytes,
       std::shared_ptr<arrow::Schema> arrow_schema,
       std::shared_ptr<internal::TslArrowOutputStream> outfile,
       std::unique_ptr<arrow::ProxyMemoryPool> writer_pool,
       std::unique_ptr<parquet::arrow::FileWriter> file_writer)
      : file_path(file_path),
        options(std::move(options)),
        batch_size(this->options.batch_size.value_or(1 << 16)),
        use_buffered_row_groups(this->options.max_row_group_rows.has_value()),
        effective_max_rg_rows(this->options.max_row_group_rows.value_or(0)),
        max_default_dict_bytes(max_default_dict_bytes),
        max_row_group_buffered_bytes(max_row_group_buffered_bytes),
        executor(std::move(executor)),
        arrow_schema(std::move(arrow_schema)),
        outfile(std::move(outfile)),
        writer_pool(std::move(writer_pool)),
        file_writer(std::move(file_writer)),
        batches{Batch(columns, batch_size), Batch(columns, batch_size)} {}

  ~Impl() { executor->JoinAll(); }

  absl::StatusOr<StepControl> Consume(Record& record) {
    // If enough records have been consumed, stop the consumer.
    uint64_t seq = record_count.load(std::memory_order_relaxed);
    while (seq != options.max_record_count.value_or(
                      std::numeric_limits<uint64_t>::max()) &&
           !record_count.compare_exchange_weak(seq, seq + 1,
                                               std::memory_order_release,
                                               std::memory_order_relaxed))
      continue;
    if (options.max_record_count.has_value() &&
        seq == *options.max_record_count) {
      return StepControl::kStop;
    }
    if (seq == std::numeric_limits<uint64_t>::max()) {
      return absl::InternalError(
          "At most uint64_t::max records can be exported to Parquet.");
    }

    // Determine the next batch and index within the batch for the record.
    //
    // `epoch` is incremented in `WriteBatch` using `memory_order_release`.
    // It is loaded here using `memory_order_acquire` to guarantee that we
    // see the updated value.
    const uint64_t curr_epoch = epoch.load(std::memory_order_acquire);
    const uint64_t next_epoch = seq / batch_size;
    const uint32_t next_index = seq % batch_size;
    Batch& batch = batches[next_epoch % 2];

    // We must wait if we are switching epochs and the previous records in the
    // new epoch have not been written yet.
    if (next_epoch >= 2 && curr_epoch <= next_epoch - 2) {
      absl::MutexLock lock(epoch_mu_);
      while (epoch.load(std::memory_order_acquire) <= next_epoch - 2) {
        epoch_cv_.Wait(&epoch_mu_);
      }
    }

    const bool failed_before = failed.load(std::memory_order_acquire);
    if (!failed_before) batch.Fill(record, next_index);
    if (batch.ready_count.fetch_add(1, std::memory_order_release) + 1 ==
        batch_size) {
      WaitIfEpochIsTooFarBehind(next_epoch);
      executor->Execute([this, &batch] { WriteBatch(batch); });
    }

    if (failed_before) {
      // After `failed` is set to true, `write_status` is never assigned a
      // value. `failed.store` is called with `memory_order_release`, so any
      // previous writes are guaranteed to be visible to this thread.
      return write_status;
    }
    return StepControl::kContinue;
  }

  absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
    // No other threads are running `Consume` at this point.
    const uint64_t seq = record_count.load(std::memory_order_relaxed);
    if (result.ok() && seq % batch_size != 0) {
      const uint64_t epoch_num = seq / batch_size;
      Batch& batch = batches[epoch_num % 2];
      WaitIfEpochIsTooFarBehind(epoch_num);
      executor->Execute([this, &batch] { WriteBatch(batch); });
    }
    executor->JoinAll();
    TF_RETURN_IF_ERROR(result.status());
    // All calls to `WriteBatch` have completed. `write_status` is not being
    // written to by any other threads.
    write_status.Update(internal::ToAbslStatus(file_writer->Close()));
    write_status.Update(internal::ToAbslStatus(outfile->Close()));
    return write_status;
  }

  void WaitIfEpochIsTooFarBehind(uint64_t epoch_num) {
    // `executor` does not guarantee to process in order. Therefore, we must
    // wait for the previous batch to be written before we can write the
    // current batch.
    //
    // We must not block executor thread on this condition. Because if there
    // is only one executor thread, this will cause a deadlock.
    //
    // `epoch` is incremented using `memory_order_release` and we read it here
    // using `memory_order_acquire`. This guarantees that we see updates to
    // `write_status`. Therefore, the next executor thread will see the updated
    // `write_status` as well.
    if (epoch.load(std::memory_order_acquire) >= epoch_num) return;
    absl::MutexLock lock(epoch_mu_);
    while (epoch.load(std::memory_order_acquire) < epoch_num) {
      epoch_cv_.Wait(&epoch_mu_);
    }
  }

  void WriteBatchBuffered(Batch& batch, uint32_t ready_count) {
    if (failed.load(std::memory_order_relaxed)) return;
    // After any failure, never call `file_writer` again except `Close()` in
    // `Finalize`, because `WriteRecordBatch` calls `num_rows()` outside Arrow's
    // exception wrapper and throws on mismatched column row counts.
    auto record_failure = [&](absl::Status status) {
      write_status = std::move(status);
      failed.store(true, std::memory_order_release);
    };
    auto open_new_row_group = [&]() -> bool {
      if (absl::Status status =
              internal::ToAbslStatus(file_writer->NewBufferedRowGroup());
          !status.ok()) {
        record_failure(std::move(status));
        return false;
      }
      has_open_buffered_rg = true;
      pending_new_row_group = false;
      rg_rows = 0;
      rg_encoded_bytes = 0;
      rg_baseline_bytes = writer_pool->bytes_allocated();
      return true;
    };
    uint32_t start = 0;
    while (start < ready_count) {
      if (!has_open_buffered_rg || (pending_new_row_group && rg_rows > 0)) {
        if (!open_new_row_group()) break;
      }
      const uint32_t slice_rows =
          std::min(ready_count - start, effective_max_rg_rows - rg_rows);
      absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> arrays =
          batch.ToArrowArrays(start, slice_rows);
      if (!arrays.ok()) {
        record_failure(arrays.status());
        break;
      }
      if (absl::Status status = ValidateDefaultBatchForDictEncoder(
              *arrays, max_default_dict_bytes);
          !status.ok()) {
        record_failure(std::move(status));
        break;
      }
      const uint64_t slice_encoded_bytes = MaxEncodedColumnBytes(*arrays);
      // Conservatively rotate before writing when cumulative encoded bytes
      // would exceed `max_default_dict_bytes`, keeping dictionary-encoded byte
      // counts within Parquet's 32-bit `int32_t` limit across slices.
      if (rg_rows > 0 &&
          slice_encoded_bytes > max_default_dict_bytes - rg_encoded_bytes) {
        if (!open_new_row_group()) break;
      }
      const std::shared_ptr<arrow::RecordBatch> record_batch =
          arrow::RecordBatch::Make(arrow_schema, slice_rows,
                                   std::move(*arrays));
      if (absl::Status status = internal::ToAbslStatus(
              file_writer->WriteRecordBatch(*record_batch));
          !status.ok()) {
        record_failure(std::move(status));
        break;
      }
      rg_rows += slice_rows;
      rg_encoded_bytes += slice_encoded_bytes;
      const int64_t rg_delta = std::max<int64_t>(
          0, writer_pool->bytes_allocated() - rg_baseline_bytes);
      if (rg_rows >= effective_max_rg_rows ||
          static_cast<uint64_t>(rg_delta) >= max_row_group_buffered_bytes) {
        // Defer `NewBufferedRowGroup()` until the next slice so closing after
        // the last batch never emits a trailing zero-row group.
        pending_new_row_group = true;
      }
      start += slice_rows;
    }
  }

  void WriteBatch(Batch& batch) {
    // At most one thread is executing this code at a time.
    //
    // `ready_count` is increased using `memory_order_release` and we read it
    // here using `memory_order_acquire`. This guarantees that we will see any
    // previous writes to the batch columns.
    const uint32_t ready_count =
        batch.ready_count.load(std::memory_order_acquire);
    if (use_buffered_row_groups) {
      WriteBatchBuffered(batch, ready_count);
    } else if (!failed.load(std::memory_order_relaxed)) {
      absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> arrays =
          batch.ToArrowArrays(ready_count);
      if (arrays.ok()) {
        write_status =
            ValidateDefaultBatchForDictEncoder(*arrays, max_default_dict_bytes);
        if (write_status.ok()) {
          const std::shared_ptr<arrow::Table> table =
              arrow::Table::Make(arrow_schema, std::move(*arrays), ready_count);
          write_status = internal::ToAbslStatus(
              file_writer->WriteTable(*table, ready_count));
        }
        if (!write_status.ok()) failed.store(true, std::memory_order_release);
      } else {
        write_status = arrays.status();
        failed.store(true, std::memory_order_release);
      }
    }
    batch.ready_count.store(0, std::memory_order_relaxed);
    {
      absl::MutexLock lock(epoch_mu_);
      epoch.fetch_add(1, std::memory_order_release);
    }
    epoch_cv_.SignalAll();
  }

  const std::string file_path;
  const ParquetExportOptions options;
  const uint32_t batch_size;
  const bool use_buffered_row_groups;
  const uint32_t effective_max_rg_rows;
  const uint64_t max_default_dict_bytes;
  const uint64_t max_row_group_buffered_bytes;
  const std::unique_ptr<tensorflow::profiler::Executor> executor;
  const std::shared_ptr<arrow::Schema> arrow_schema;
  const std::shared_ptr<internal::TslArrowOutputStream> outfile;
  // Declared before `file_writer` so `file_writer` releases all row-group
  // allocations before `writer_pool` is destroyed.
  const std::unique_ptr<arrow::ProxyMemoryPool> writer_pool;
  const std::unique_ptr<parquet::arrow::FileWriter> file_writer;

  // Writer-thread-only buffered row-group state.
  bool has_open_buffered_rg = false;
  bool pending_new_row_group = false;
  uint32_t rg_rows = 0;
  uint64_t rg_encoded_bytes = 0;
  int64_t rg_baseline_bytes = 0;

  std::array<Batch, 2> batches;
  std::atomic<uint64_t> record_count{0};
  // `epoch_mu_` and `epoch_cv_` are used because third-party/open-source builds
  // are currently constrained to C++17. In C++20, `std::atomic<uint64_t>::wait`
  // and `notify_all` offer a cleaner and more efficient solution backed
  // directly by OS futexes without the overhead of an auxiliary mutex and
  // condition variable.
  absl::Mutex epoch_mu_;
  absl::CondVar epoch_cv_;
  std::atomic<uint64_t> epoch{0};
  std::atomic<bool> failed{false};
  absl::Status write_status = absl::OkStatus();
};

absl::StatusOr<ParquetRecordConsumer> ParquetRecordConsumer::Build(
    Schema& schema, absl::string_view file_path,
    tensorflow::profiler::ExecutorFactoryRef executor_factory,
    ParquetExportOptions options) {
  TF_RETURN_IF_ERROR(ValidateOptions(options, internal::ParquetWriteLimits{}));
  const internal::FieldIndices indices(schema);
  return Build(internal::TraceEventColumns(indices), file_path,
               executor_factory, std::move(options));
}

absl::StatusOr<ParquetRecordConsumer> ParquetRecordConsumer::Build(
    absl::Span<const ColumnSpec> columns, absl::string_view file_path,
    tensorflow::profiler::ExecutorFactoryRef executor_factory,
    ParquetExportOptions options) {
  return internal::BuildParquetRecordConsumerWithLimits(
      columns, file_path, executor_factory, std::move(options),
      internal::ParquetWriteLimits{});
}

namespace internal {

absl::StatusOr<ParquetRecordConsumer> BuildParquetRecordConsumerWithLimits(
    absl::Span<const ColumnSpec> columns, absl::string_view file_path,
    tensorflow::profiler::ExecutorFactoryRef executor_factory,
    ParquetExportOptions options, const ParquetWriteLimits& limits) {
  TF_RETURN_IF_ERROR(ValidateOptions(options, limits));
  TF_ASSIGN_OR_RETURN(std::shared_ptr<arrow::Schema> arrow_schema,
                      ValidateAndCreateArrowSchema(columns));
  std::unique_ptr<tensorflow::profiler::Executor> executor = executor_factory();
  if (executor == nullptr) {
    return absl::InvalidArgumentError("executor_factory returned nullptr.");
  }
  TF_ASSIGN_OR_RETURN(std::shared_ptr<TslArrowOutputStream> outfile,
                      TslArrowOutputStream::Open(file_path));
  // Declare `writer_pool` before `builder`, `writer_properties`, and
  // `file_writer` so any early return destroys the writer before its pool.
  // Attach `writer_pool` only to `builder` (not `FileWriter::Open`) so
  // persistent Arrow write-context scratch buffers do not skew row-group size.
  std::unique_ptr<arrow::ProxyMemoryPool> writer_pool;
  parquet::WriterProperties::Builder builder;
  if (options.compression_type.has_value()) {
    builder.compression(*options.compression_type);
    if (options.compression_level.has_value())
      builder.compression_level(*options.compression_level);
  }
  if (options.dictionary_page_size_limit.has_value()) {
    builder.dictionary_pagesize_limit(
        static_cast<int64_t>(*options.dictionary_page_size_limit));
  }
  if (options.disable_statistics) {
    // Disabling page indexes alone causes Parquet to write page statistics
    // back into each data page header, so all three must be disabled together.
    builder.disable_statistics();
    builder.disable_write_page_index();
    builder.set_size_statistics_level(parquet::SizeStatisticsLevel::None);
  }
  if (options.max_row_group_rows.has_value()) {
    writer_pool =
        std::make_unique<arrow::ProxyMemoryPool>(arrow::default_memory_pool());
    builder.memory_pool(writer_pool.get());
    builder.max_row_group_length(
        static_cast<int64_t>(*options.max_row_group_rows));
  }
  std::shared_ptr<parquet::WriterProperties> writer_properties =
      builder.build();
  TF_ASSIGN_OR_RETURN(std::unique_ptr<parquet::arrow::FileWriter> file_writer,
                      ToAbslStatusOr(parquet::arrow::FileWriter::Open(
                          *arrow_schema, arrow::default_memory_pool(), outfile,
                          std::move(writer_properties))));
  const uint64_t max_default_dict_bytes =
      limits.max_dict_encoded_bytes - limits.dict_slack_bytes;
  return ParquetRecordConsumer(std::make_unique<ParquetRecordConsumer::Impl>(
      columns, file_path, std::move(executor), std::move(options),
      max_default_dict_bytes, limits.max_row_group_buffered_bytes,
      std::move(arrow_schema), std::move(outfile), std::move(writer_pool),
      std::move(file_writer)));
}

}  // namespace internal

ParquetRecordConsumer::ParquetRecordConsumer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ParquetRecordConsumer::ParquetRecordConsumer(ParquetRecordConsumer&&) = default;

ParquetRecordConsumer& ParquetRecordConsumer::operator=(
    ParquetRecordConsumer&&) = default;

ParquetRecordConsumer::~ParquetRecordConsumer() = default;

absl::StatusOr<StepControl> ParquetRecordConsumer::Consume(Record& record) {
  return impl_->Consume(record);
}

absl::Status ParquetRecordConsumer::Finalize(
    const absl::StatusOr<ParseStatus>& result) {
  return impl_->Finalize(result);
}

uint64_t ParquetRecordConsumer::record_count() const {
  return impl_ != nullptr ? impl_->record_count.load(std::memory_order_acquire)
                          : 0;
}

}  // namespace xprof::events_db
