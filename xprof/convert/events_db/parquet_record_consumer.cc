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

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/array/builder_base.h"  // from @arrow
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
static_assert(parquet::DEFAULT_MAX_ROW_GROUP_LENGTH > 0);
static_assert(parquet::DEFAULT_MAX_ROW_GROUP_LENGTH <=
              std::numeric_limits<int32_t>::max());
constexpr internal::ParquetWriteLimits kDefaultWriteLimits{};
static_assert(kDefaultWriteLimits.max_single_string_bytes ==
              internal::kMaxSingleStringBytes);
static_assert(kDefaultWriteLimits.max_binary_bytes ==
              static_cast<uint64_t>(arrow::kBinaryMemoryLimit));
static_assert(kDefaultWriteLimits.max_list_elements ==
              static_cast<uint64_t>(arrow::kListMaximumElements));
static_assert(kDefaultWriteLimits.max_single_row_list_encoded_limit ==
              internal::kMaxSingleRowListEncodedLimit);
static_assert(kDefaultWriteLimits.max_single_row_numeric_list_bytes ==
              internal::kMaxSingleRowNumericListBytes);

internal::ArrowArrayLimits ToArrowArrayLimits(
    const internal::ParquetWriteLimits& limits) {
  internal::ArrowArrayLimits array_limits;
  array_limits.max_single_string_bytes = limits.max_single_string_bytes;
  array_limits.max_binary_bytes = limits.max_binary_bytes;
  array_limits.max_list_elements = limits.max_list_elements;
  array_limits.max_single_row_list_encoded_limit =
      limits.max_single_row_list_encoded_limit;
  array_limits.max_single_row_numeric_list_bytes =
      limits.max_single_row_numeric_list_bytes;
  return array_limits;
}

template <typename T>
constexpr bool kIsNumericVector = false;

template <typename U>
constexpr bool kIsNumericVector<std::vector<U>> =
    std::is_arithmetic_v<U> && !std::is_same_v<U, bool>;

uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  return b > kMax - a ? kMax : a + b;
}

bool IsStreamingOptions(const ParquetExportOptions& options) {
  return options.max_batch_bytes.has_value() ||
         options.max_row_group_rows.has_value();
}

absl::Status ValidateLimits(const internal::ParquetWriteLimits& limits) {
  if (limits.max_single_string_bytes > internal::kMaxSingleStringBytes ||
      limits.max_binary_bytes >
          static_cast<uint64_t>(arrow::kBinaryMemoryLimit) ||
      limits.max_list_elements == 0 ||
      limits.max_list_elements >
          static_cast<uint64_t>(arrow::kListMaximumElements) ||
      limits.max_single_row_list_encoded_limit >
          internal::kMaxSingleRowListEncodedLimit ||
      limits.max_single_row_numeric_list_bytes >
          internal::kMaxSingleRowNumericListBytes) {
    return absl::InvalidArgumentError(
        "ParquetWriteLimits array/row bounds are out of supported range.");
  }
  if (limits.max_dict_encoded_bytes >
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return absl::InvalidArgumentError(
        "max_dict_encoded_bytes must not exceed int32_t::max.");
  }
  if (limits.max_arrow_slice_encoded_bytes == 0 ||
      limits.max_arrow_slice_encoded_bytes >
          std::numeric_limits<uint64_t>::max() / 2) {
    return absl::InvalidArgumentError(
        "max_arrow_slice_encoded_bytes must be positive and not overflow.");
  }
  const uint64_t two_slices = 2 * limits.max_arrow_slice_encoded_bytes;
  if (limits.dict_slack_bytes >= limits.max_dict_encoded_bytes ||
      two_slices >= limits.max_dict_encoded_bytes - limits.dict_slack_bytes ||
      limits.max_dictionary_page_size_limit >= limits.max_dict_encoded_bytes -
                                                   limits.dict_slack_bytes -
                                                   two_slices) {
    return absl::InvalidArgumentError(
        "max_dictionary_page_size_limit + 2 * max_arrow_slice_encoded_bytes + "
        "dict_slack_bytes must be less than max_dict_encoded_bytes.");
  }
  if (limits.max_row_group_buffered_bytes == 0 ||
      limits.max_row_group_buffered_bytes >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        "max_row_group_buffered_bytes must be in [1, int64_t::max].");
  }
  if (limits.default_streaming_max_batch_bytes == 0) {
    return absl::InvalidArgumentError(
        "default_streaming_max_batch_bytes must be positive.");
  }
  return absl::OkStatus();
}

uint64_t EffectiveDictionaryPageSizeLimit(const ParquetExportOptions& options) {
  return options.dictionary_page_size_limit.value_or(
      static_cast<uint64_t>(parquet::DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT));
}

uint32_t EffectiveMaxRowGroupRows(const ParquetExportOptions& options) {
  return options.max_row_group_rows.value_or(
      static_cast<uint32_t>(parquet::DEFAULT_MAX_ROW_GROUP_LENGTH));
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
  if (options.max_batch_bytes.has_value() && *options.max_batch_bytes == 0) {
    return absl::InvalidArgumentError("max_batch_bytes must be positive.");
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
    return absl::ResourceExhaustedError(absl::StrCat(
        "Batch column encoded size (", encoded_bytes,
        " bytes) exceeds Parquet dictionary encoder limit (", max_encoded_bytes,
        " bytes); use a smaller batch_size or configure max_batch_bytes or "
        "max_row_group_rows for streaming export."));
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

struct SliceScratch {
  void Reset(size_t num_str, size_t num_vstr, size_t num_vnum) {
    str_encoded.assign(num_str, 0);
    str_raw.assign(num_str, 0);
    vstr_encoded.assign(num_vstr, 0);
    vstr_raw.assign(num_vstr, 0);
    vnum_encoded.assign(num_vnum, 0);
    list_levels.assign(num_vstr + num_vnum, 0);
    row_str_encoded.resize(num_str);
    row_str_raw.resize(num_str);
    row_vstr_encoded.resize(num_vstr);
    row_vstr_raw.resize(num_vstr);
    row_vnum_encoded.resize(num_vnum);
    row_list_levels.resize(num_vstr + num_vnum);
  }

  // Returns whether adding the currently measured `row_*` entry keeps every
  // column within `limits` and `limits.max_arrow_slice_encoded_bytes`.
  // Precondition: running encoded-byte totals are at most
  // `limits.max_arrow_slice_encoded_bytes`, and running raw-byte and level
  // totals are at most `limits.max_binary_bytes` and
  // `limits.max_list_elements`. `ComputeSlice` preserves this by breaking
  // immediately after an oversized first row so `max_slice - total` cannot
  // underflow.
  bool RowFits(const internal::ParquetWriteLimits& limits) const {
    const uint64_t max_slice = limits.max_arrow_slice_encoded_bytes;
    for (size_t c = 0; c < str_encoded.size(); ++c) {
      if (row_str_encoded[c] > max_slice - str_encoded[c] ||
          row_str_raw[c] > limits.max_binary_bytes - str_raw[c]) {
        return false;
      }
    }
    for (size_t c = 0; c < vstr_encoded.size(); ++c) {
      if (row_vstr_encoded[c] > max_slice - vstr_encoded[c] ||
          row_vstr_raw[c] > limits.max_binary_bytes - vstr_raw[c]) {
        return false;
      }
    }
    for (size_t c = 0; c < vnum_encoded.size(); ++c) {
      if (row_vnum_encoded[c] > max_slice - vnum_encoded[c]) {
        return false;
      }
    }
    for (size_t c = 0; c < list_levels.size(); ++c) {
      if (row_list_levels[c] > limits.max_list_elements - list_levels[c]) {
        return false;
      }
    }
    return true;
  }

  // Adds the currently measured `row_*` entry into the running slice totals
  // and returns the maximum cumulative encoded byte count across all columns.
  uint64_t AccumulateRow() {
    uint64_t max_encoded = 0;
    for (size_t c = 0; c < str_encoded.size(); ++c) {
      str_raw[c] += row_str_raw[c];
      str_encoded[c] += row_str_encoded[c];
      max_encoded = std::max(max_encoded, str_encoded[c]);
    }
    for (size_t c = 0; c < vstr_encoded.size(); ++c) {
      vstr_raw[c] += row_vstr_raw[c];
      vstr_encoded[c] += row_vstr_encoded[c];
      max_encoded = std::max(max_encoded, vstr_encoded[c]);
    }
    for (size_t c = 0; c < vnum_encoded.size(); ++c) {
      vnum_encoded[c] += row_vnum_encoded[c];
      max_encoded = std::max(max_encoded, vnum_encoded[c]);
    }
    for (size_t c = 0; c < list_levels.size(); ++c) {
      list_levels[c] += row_list_levels[c];
    }
    return max_encoded;
  }

  std::vector<uint64_t> str_encoded;
  std::vector<uint64_t> str_raw;
  std::vector<uint64_t> vstr_encoded;
  std::vector<uint64_t> vstr_raw;
  std::vector<uint64_t> vnum_encoded;
  std::vector<uint64_t> list_levels;
  std::vector<uint64_t> row_str_encoded;
  std::vector<uint64_t> row_str_raw;
  std::vector<uint64_t> row_vstr_encoded;
  std::vector<uint64_t> row_vstr_raw;
  std::vector<uint64_t> row_vnum_encoded;
  std::vector<uint64_t> row_list_levels;
};

struct ComputedSlice {
  uint32_t end = 0;
  uint64_t max_col_encoded_bytes = 0;
};

struct VariableFieldIndices {
  std::vector<TypedFieldIndex<std::string>> str_fields;
  std::vector<TypedFieldIndex<std::vector<std::string>>> vstr_fields;
  std::tuple<std::vector<TypedFieldIndex<std::vector<int32_t>>>,
             std::vector<TypedFieldIndex<std::vector<uint32_t>>>,
             std::vector<TypedFieldIndex<std::vector<int64_t>>>,
             std::vector<TypedFieldIndex<std::vector<uint64_t>>>,
             std::vector<TypedFieldIndex<std::vector<double>>>>
      vnum_fields;
};

VariableFieldIndices CollectVariableFieldIndices(const ColumnBuckets& buckets) {
  VariableFieldIndices out;
  for (const auto& entry :
       std::get<std::vector<PositionedColumn<std::string>>>(buckets)) {
    out.str_fields.push_back(entry.column.field_index());
  }
  for (const auto& entry :
       std::get<std::vector<PositionedColumn<std::vector<std::string>>>>(
           buckets)) {
    out.vstr_fields.push_back(entry.column.field_index());
  }
  std::apply(
      [&](const auto&... bucket) {
        auto collect = [&](const auto& cols) {
          using ValueT =
              typename std::decay_t<decltype(cols)>::value_type::ValueType;
          if constexpr (kIsNumericVector<ValueT>) {
            auto& dst =
                std::get<std::vector<TypedFieldIndex<ValueT>>>(out.vnum_fields);
            for (const auto& entry : cols) {
              dst.push_back(entry.column.field_index());
            }
          }
        };
        (collect(bucket), ...);
      },
      buckets);
  return out;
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
    return ToArrowArrays(0, count, internal::ArrowArrayLimits{});
  }

  absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> ToArrowArrays(
      uint32_t offset, uint32_t count,
      const internal::ArrowArrayLimits& limits) const {
    std::vector<std::shared_ptr<arrow::Array>> arrays(num_columns);
    absl::Status status = absl::OkStatus();
    auto convert_bucket = [&](const auto& cols) {
      for (const auto& entry : cols) {
        if (!status.ok()) return;
        absl::StatusOr<std::shared_ptr<arrow::Array>> array =
            entry.column.ToArrowArraySlice(
                offset, count, arrow::default_memory_pool(), limits);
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

  void ReleaseBuffers(uint32_t offset, uint32_t count) {
    auto release_bucket = [&](auto& cols) {
      for (auto& entry : cols) {
        entry.column.ReleaseBuffers(offset, count);
      }
    };
    std::apply([&](auto&... bucket) { (release_bucket(bucket), ...); },
               buckets);
  }

  bool OwnsNoHeapBuffer(uint32_t index) const {
    bool all_clear = true;
    auto check_bucket = [&](const auto& cols) {
      for (const auto& entry : cols) {
        if (!all_clear) return;
        all_clear = entry.column.OwnsNoHeapBuffer(index);
      }
    };
    std::apply([&](const auto&... bucket) { (check_bucket(bucket), ...); },
               buckets);
    return all_clear;
  }

  ColumnBuckets buckets;
  size_t num_columns;
  std::atomic<uint32_t> ready_count{0};
};

struct PendingFlush {
  uint64_t epoch_num;
  Batch* batch;
  uint32_t count;
};

}  // namespace

std::unique_ptr<tensorflow::profiler::Executor>
DefaultParquetWriterExecutorFactory() {
  return tensorflow::profiler::CreateXprofThreadPoolExecutor("parquet_writer",
                                                             1);
}

ParquetExportOptions HloOpMetaParquetExportOptions(ParquetExportOptions base) {
  constexpr uint32_t kDefaultHloOpsBatchSize = 1024;
  constexpr uint32_t kDefaultHloOpsRowGroupRows = 262144;
  constexpr uint64_t kDefaultHloOpsDictionaryPageSizeLimit = 64ULL << 20;

  if (!base.batch_size.has_value() && !base.max_row_group_rows.has_value()) {
    base.batch_size = kDefaultHloOpsBatchSize;
    base.max_row_group_rows = kDefaultHloOpsRowGroupRows;
  } else if (base.batch_size.has_value() &&
             !base.max_row_group_rows.has_value()) {
    if (*base.batch_size > 0) {
      base.max_row_group_rows = *base.batch_size;
      base.batch_size = std::min(*base.batch_size, kDefaultHloOpsBatchSize);
    }
  } else if (!base.batch_size.has_value() &&
             base.max_row_group_rows.has_value() &&
             *base.max_row_group_rows > 0) {
    base.batch_size =
        std::min(*base.max_row_group_rows, kDefaultHloOpsBatchSize);
  }
  if (!base.max_batch_bytes.has_value()) {
    base.max_batch_bytes =
        kDefaultWriteLimits.default_streaming_max_batch_bytes;
  }
  if (!base.dictionary_page_size_limit.has_value()) {
    base.dictionary_page_size_limit = kDefaultHloOpsDictionaryPageSizeLimit;
  }
  base.disable_statistics = true;
  return base;
}

struct ParquetRecordConsumer::Impl {
  Impl(absl::Span<const ColumnSpec> columns, absl::string_view file_path,
       std::unique_ptr<tensorflow::profiler::Executor> executor,
       ParquetExportOptions options, internal::ParquetWriteLimits limits,
       uint64_t effective_dict_limit,
       std::shared_ptr<arrow::Schema> arrow_schema,
       std::shared_ptr<internal::TslArrowOutputStream> outfile,
       std::unique_ptr<arrow::ProxyMemoryPool> writer_pool,
       std::unique_ptr<parquet::arrow::FileWriter> file_writer)
      : file_path(file_path),
        options(std::move(options)),
        limits(limits),
        array_limits(ToArrowArrayLimits(limits)),
        batch_size(this->options.batch_size.value_or(1 << 16)),
        is_streaming(IsStreamingOptions(this->options)),
        effective_max_rg_rows(
            is_streaming ? EffectiveMaxRowGroupRows(this->options) : 0),
        effective_max_batch_bytes(
            is_streaming ? this->options.max_batch_bytes.value_or(
                               limits.default_streaming_max_batch_bytes)
                         : 0),
        max_default_dict_bytes(limits.max_dict_encoded_bytes -
                               limits.dict_slack_bytes),
        // See the open-row-group entry invariant on `max_append_to_open_rg`.
        max_append_to_open_rg(
            limits.max_dict_encoded_bytes - effective_dict_limit -
            limits.max_arrow_slice_encoded_bytes - limits.dict_slack_bytes),
        executor(std::move(executor)),
        arrow_schema(std::move(arrow_schema)),
        outfile(std::move(outfile)),
        writer_pool(std::move(writer_pool)),
        file_writer(std::move(file_writer)),
        batches{Batch(columns, batch_size), Batch(columns, batch_size)} {
    if (is_streaming) {
      const ColumnBuckets& b = batches[0].buckets;
      variable_fields = CollectVariableFieldIndices(b);
      num_str_cols =
          std::get<std::vector<PositionedColumn<std::string>>>(b).size();
      num_vstr_cols =
          std::get<std::vector<PositionedColumn<std::vector<std::string>>>>(b)
              .size();
      std::apply(
          [&](const auto&... bucket) {
            auto add = [&](const auto& cols) {
              using ValueT =
                  typename std::decay_t<decltype(cols)>::value_type::ValueType;
              if constexpr (kIsNumericVector<ValueT>) {
                num_vnum_cols += cols.size();
              }
            };
            (add(bucket), ...);
          },
          b);
      rg_vstr_raw_bytes.assign(num_vstr_cols, 0);
      rg_list_levels.assign(num_vstr_cols + num_vnum_cols, 0);
    }
  }

  ~Impl() { executor->JoinAll(); }

  absl::StatusOr<uint64_t> ComputeAndValidateRecordBytes(
      const Record& record) const {
    uint64_t total = 0;
    for (const TypedFieldIndex<std::string>& field :
         variable_fields.str_fields) {
      if (const std::string* s = record.TryGet(field); s != nullptr) {
        const uint64_t len = s->size();
        TF_RETURN_IF_ERROR(
            internal::ValidateSingleStringSize(len, array_limits));
        total = SaturatingAdd(total, len + sizeof(uint32_t));
      }
    }
    for (const TypedFieldIndex<std::vector<std::string>>& field :
         variable_fields.vstr_fields) {
      if (const std::vector<std::string>* values = record.TryGet(field);
          values != nullptr) {
        TF_ASSIGN_OR_RETURN(
            const uint64_t encoded,
            internal::ValidateStringListSize(*values, array_limits));
        total = SaturatingAdd(total, encoded);
      }
    }
    absl::Status status = absl::OkStatus();
    std::apply(
        [&](const auto&... field_vecs) {
          auto scan = [&](const auto& field_vec) {
            for (const auto& field : field_vec) {
              if (!status.ok()) return;
              if (const auto* values = record.TryGet(field);
                  values != nullptr) {
                using ElemT =
                    typename std::decay_t<decltype(*values)>::value_type;
                const uint64_t n = values->size();
                if (n > limits.max_list_elements) {
                  status = absl::ResourceExhaustedError(absl::StrCat(
                      "Numeric list element count (", n, ") exceeds limit (",
                      limits.max_list_elements, ")."));
                  return;
                }
                status =
                    internal::ValidateNumericListSize<ElemT>(n, array_limits);
                if (!status.ok()) return;
                total = SaturatingAdd(total, n * sizeof(ElemT));
              }
            }
          };
          (scan(field_vecs), ...);
        },
        variable_fields.vnum_fields);
    TF_RETURN_IF_ERROR(status);
    return total;
  }

  PendingFlush SealActiveBatchLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(epoch_mu_) {
    PendingFlush flush{active_epoch_, &batches[active_epoch_ % 2],
                       active_count_};
    ++active_epoch_;
    active_count_ = 0;
    active_bytes_ = 0;
    return flush;
  }

  void SubmitBatch(const PendingFlush& flush) {
    flush.batch->ready_count.store(flush.count, std::memory_order_release);
    WaitIfEpochIsTooFarBehind(flush.epoch_num);
    Batch* batch = flush.batch;
    executor->Execute([this, batch] { WriteBatch(*batch); });
  }

  absl::StatusOr<StepControl> ConsumeByteBudgeted(Record& record) {
    if (options.max_record_count.has_value() &&
        record_count.load(std::memory_order_acquire) >=
            *options.max_record_count) {
      return StepControl::kStop;
    }
    TF_ASSIGN_OR_RETURN(const uint64_t record_bytes,
                        ComputeAndValidateRecordBytes(record));
    std::optional<PendingFlush> to_submit;
    bool failed_before = false;
    {
      absl::MutexLock lock(epoch_mu_);
      while (active_epoch_ >= 2 &&
             epoch.load(std::memory_order_acquire) <= active_epoch_ - 2) {
        epoch_cv_.Wait(&epoch_mu_);
      }
      const uint64_t seq = record_count.load(std::memory_order_relaxed);
      if (options.max_record_count.has_value() &&
          seq >= *options.max_record_count) {
        return StepControl::kStop;
      }
      if (seq == std::numeric_limits<uint64_t>::max()) {
        return absl::InternalError(
            "At most uint64_t::max records can be exported to Parquet.");
      }
      Batch& active_batch = batches[active_epoch_ % 2];
      failed_before = failed.load(std::memory_order_acquire);
      if (!failed_before) {
        DCHECK(active_batch.OwnsNoHeapBuffer(active_count_));
        active_batch.Fill(record, active_count_);
      }
      ++active_count_;
      active_bytes_ = SaturatingAdd(active_bytes_, record_bytes);
      record_count.store(seq + 1, std::memory_order_release);
      if (active_count_ == batch_size ||
          active_bytes_ >= effective_max_batch_bytes) {
        to_submit = SealActiveBatchLocked();
      }
    }
    if (to_submit.has_value()) {
      SubmitBatch(*to_submit);
    }
    if (failed_before) {
      return write_status;
    }
    return StepControl::kContinue;
  }

  absl::StatusOr<StepControl> Consume(Record& record) {
    if (is_streaming) return ConsumeByteBudgeted(record);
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
    if (result.ok()) {
      if (is_streaming) {
        std::optional<PendingFlush> pending;
        {
          absl::MutexLock lock(epoch_mu_);
          if (active_count_ > 0) {
            pending = SealActiveBatchLocked();
          }
        }
        if (pending.has_value()) {
          SubmitBatch(*pending);
        }
      } else if (const uint64_t seq =
                     record_count.load(std::memory_order_relaxed);
                 seq % batch_size != 0) {
        const uint64_t epoch_num = seq / batch_size;
        Batch& batch = batches[epoch_num % 2];
        WaitIfEpochIsTooFarBehind(epoch_num);
        executor->Execute([this, &batch] { WriteBatch(batch); });
      }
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

  // Validates `batch` row `row` against per-row limits and populates
  // `slice_scratch.row_*` with its per-column raw byte, encoded byte, and list
  // level counts.
  absl::Status MeasureRow(const Batch& batch, uint32_t row) {
    const auto& str_cols =
        std::get<std::vector<PositionedColumn<std::string>>>(batch.buckets);
    for (size_t c = 0; c < num_str_cols; ++c) {
      const auto& col = str_cols[c].column;
      if (col.IsValid(row)) {
        const uint64_t len = col.ValueAt(row).size();
        TF_RETURN_IF_ERROR(
            internal::ValidateSingleStringSize(len, array_limits));
        slice_scratch.row_str_raw[c] = len;
        slice_scratch.row_str_encoded[c] = len + sizeof(uint32_t);
      } else {
        slice_scratch.row_str_raw[c] = 0;
        slice_scratch.row_str_encoded[c] = 0;
      }
    }
    const auto& vstr_cols =
        std::get<std::vector<PositionedColumn<std::vector<std::string>>>>(
            batch.buckets);
    for (size_t c = 0; c < num_vstr_cols; ++c) {
      const auto& col = vstr_cols[c].column;
      if (col.IsValid(row)) {
        const std::vector<std::string>& values = col.ValueAt(row);
        TF_ASSIGN_OR_RETURN(
            const uint64_t encoded,
            internal::ValidateStringListSize(values, array_limits));
        slice_scratch.row_vstr_encoded[c] = encoded;
        slice_scratch.row_vstr_raw[c] =
            encoded - static_cast<uint64_t>(values.size()) * sizeof(uint32_t);
        slice_scratch.row_list_levels[c] = std::max<uint64_t>(1, values.size());
      } else {
        slice_scratch.row_vstr_encoded[c] = 0;
        slice_scratch.row_vstr_raw[c] = 0;
        slice_scratch.row_list_levels[c] = 1;
      }
    }
    absl::Status vnum_status = absl::OkStatus();
    size_t vnum_idx = 0;
    std::apply(
        [&](const auto&... bucket) {
          auto scan = [&](const auto& cols) {
            using ValueT =
                typename std::decay_t<decltype(cols)>::value_type::ValueType;
            if constexpr (kIsNumericVector<ValueT>) {
              using ElemT = typename ValueT::value_type;
              for (const auto& entry : cols) {
                if (!vnum_status.ok()) return;
                const size_t list_idx = num_vstr_cols + vnum_idx;
                if (entry.column.IsValid(row)) {
                  const uint64_t n = entry.column.ValueAt(row).size();
                  if (n > limits.max_list_elements) {
                    vnum_status = absl::ResourceExhaustedError(absl::StrCat(
                        "Numeric list element count (", n, ") exceeds limit (",
                        limits.max_list_elements, ")."));
                    return;
                  }
                  vnum_status =
                      internal::ValidateNumericListSize<ElemT>(n, array_limits);
                  if (!vnum_status.ok()) return;
                  slice_scratch.row_vnum_encoded[vnum_idx] = n * sizeof(ElemT);
                  slice_scratch.row_list_levels[list_idx] =
                      std::max<uint64_t>(1, n);
                } else {
                  slice_scratch.row_vnum_encoded[vnum_idx] = 0;
                  slice_scratch.row_list_levels[list_idx] = 1;
                }
                ++vnum_idx;
              }
            }
          };
          (scan(bucket), ...);
        },
        batch.buckets);
    return vnum_status;
  }

  // Chooses the largest non-empty slice `[start, end)` within `[start,
  // limit_end)` that stays within `limits.max_arrow_slice_encoded_bytes`,
  // `limits.max_binary_bytes`, and `limits.max_list_elements`, returning an
  // error if any inspected row violates per-row limits. A single row exceeding
  // `limits.max_arrow_slice_encoded_bytes` is returned alone as `[start,
  // start + 1)` so the caller can rotate before and after it.
  //
  // On OK return, `slice_scratch` holds the winning slice's per-column totals
  // (`vstr_raw`, `list_levels`, etc.) for the caller's row-group accounting.
  absl::StatusOr<ComputedSlice> ComputeSlice(const Batch& batch, uint32_t start,
                                             uint32_t limit_end) {
    slice_scratch.Reset(num_str_cols, num_vstr_cols, num_vnum_cols);
    ComputedSlice result;
    for (uint32_t row = start; row < limit_end; ++row) {
      TF_RETURN_IF_ERROR(MeasureRow(batch, row));
      if (row > start && !slice_scratch.RowFits(limits)) break;
      result.max_col_encoded_bytes = slice_scratch.AccumulateRow();
      result.end = row + 1;
      // Keep an oversized single row (> max_arrow_slice_encoded_bytes) isolated
      // in its own slice so the caller can rotate before and after it (and so
      // `RowFits` can subtract running totals safely).
      if (row == start &&
          result.max_col_encoded_bytes > limits.max_arrow_slice_encoded_bytes) {
        break;
      }
    }
    return result;
  }

  void WriteBatchStreaming(Batch& batch, uint32_t ready_count) {
    if (failed.load(std::memory_order_relaxed)) return;
    // After any failure, never call `file_writer` again except `Close()` in
    // `Finalize`, because `WriteRecordBatch` calls `num_rows()` outside Arrow's
    // exception wrapper and throws on mismatched column row counts.
    auto record_failure = [&](absl::Status status) {
      write_status = std::move(status);
      failed.store(true, std::memory_order_release);
    };
    uint32_t start = 0;
    while (start < ready_count) {
      if (!has_open_buffered_rg || (pending_new_row_group && rg_rows > 0)) {
        if (absl::Status status =
                internal::ToAbslStatus(file_writer->NewBufferedRowGroup());
            !status.ok()) {
          record_failure(std::move(status));
          break;
        }
        has_open_buffered_rg = true;
        pending_new_row_group = false;
        rg_rows = 0;
        std::fill(rg_vstr_raw_bytes.begin(), rg_vstr_raw_bytes.end(), 0);
        std::fill(rg_list_levels.begin(), rg_list_levels.end(), 0);
        rg_baseline_bytes = writer_pool->bytes_allocated();
      }
      const uint32_t max_rows =
          std::min(ready_count - start, effective_max_rg_rows - rg_rows);
      absl::StatusOr<ComputedSlice> slice =
          ComputeSlice(batch, start, start + max_rows);
      if (!slice.ok()) {
        record_failure(slice.status());
        break;
      }
      if (rg_rows > 0) {
        bool must_rotate = slice->max_col_encoded_bytes > max_append_to_open_rg;
        for (size_t c = 0; !must_rotate && c < num_vstr_cols; ++c) {
          if (slice_scratch.vstr_raw[c] >
              limits.max_binary_bytes - rg_vstr_raw_bytes[c]) {
            must_rotate = true;
          }
        }
        for (size_t c = 0; !must_rotate && c < num_vstr_cols + num_vnum_cols;
             ++c) {
          if (slice_scratch.list_levels[c] >
              limits.max_list_elements - rg_list_levels[c]) {
            must_rotate = true;
          }
        }
        if (must_rotate) {
          pending_new_row_group = true;
          continue;
        }
      }
      const uint32_t slice_rows = slice->end - start;
      absl::StatusOr<std::vector<std::shared_ptr<arrow::Array>>> arrays =
          batch.ToArrowArrays(start, slice_rows, array_limits);
      if (!arrays.ok()) {
        record_failure(arrays.status());
        break;
      }
      // Free raw string/vector heap buffers before compression; scalar columns
      // are no-ops so zero-copy Arrow arrays stay valid.
      batch.ReleaseBuffers(start, slice_rows);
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
      for (size_t c = 0; c < num_vstr_cols; ++c) {
        rg_vstr_raw_bytes[c] += slice_scratch.vstr_raw[c];
      }
      for (size_t c = 0; c < num_vstr_cols + num_vnum_cols; ++c) {
        rg_list_levels[c] += slice_scratch.list_levels[c];
      }
      const int64_t rg_delta = std::max<int64_t>(
          0, writer_pool->bytes_allocated() - rg_baseline_bytes);
      // Post-write rotation when `max_col_encoded_bytes >
      // max_arrow_slice_encoded_bytes` is mandatory: an oversized isolated
      // single-row slice can leave the dictionary above
      // `effective_dict_limit + max_arrow_slice_encoded_bytes`, so the next
      // slice must start a fresh row group to restore the
      // `max_append_to_open_rg` entry invariant.
      if (rg_rows >= effective_max_rg_rows ||
          static_cast<uint64_t>(rg_delta) >=
              limits.max_row_group_buffered_bytes ||
          slice->max_col_encoded_bytes > limits.max_arrow_slice_encoded_bytes) {
        // Defer `NewBufferedRowGroup()` until the next slice so closing after
        // the last batch never emits a trailing zero-row group.
        pending_new_row_group = true;
      }
      start = slice->end;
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
    if (is_streaming) {
      WriteBatchStreaming(batch, ready_count);
      // Release unconditionally (including on failure) so reused slots always
      // satisfy `OwnsNoHeapBuffer` before `Fill` under `epoch_mu_`.
      batch.ReleaseBuffers(0, ready_count);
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
  const internal::ParquetWriteLimits limits;
  const internal::ArrowArrayLimits array_limits;
  const uint32_t batch_size;
  const bool is_streaming;
  const uint32_t effective_max_rg_rows;
  const uint64_t effective_max_batch_bytes;
  const uint64_t max_default_dict_bytes;
  // Maximum encoded bytes for a slice appended to a non-empty buffered row
  // group (`max_dict_encoded_bytes - effective_dict_limit -
  // max_arrow_slice_encoded_bytes - dict_slack_bytes`). When Parquet writes
  // repeated columns with pages changing on record boundaries, the trailing
  // record of a slice is written without re-checking the dictionary page size
  // limit, so an open row group enters each slice with a dictionary of less
  // than `effective_dict_limit + max_arrow_slice_encoded_bytes`. (For regular
  // slices bounded by `max_arrow_slice_encoded_bytes`, `ValidateLimits`
  // enforces `effective_dict_limit + 2 * max_arrow_slice_encoded_bytes +
  // dict_slack_bytes < max_dict_encoded_bytes`.) An isolated single-row slice
  // above `max_arrow_slice_encoded_bytes` may append only up to this bound, and
  // forces post-write rotation to restore the entry invariant.
  const uint64_t max_append_to_open_rg;
  const std::unique_ptr<tensorflow::profiler::Executor> executor;
  const std::shared_ptr<arrow::Schema> arrow_schema;
  const std::shared_ptr<internal::TslArrowOutputStream> outfile;
  // Declared before `file_writer` so `file_writer` releases all row-group
  // allocations before `writer_pool` is destroyed.
  const std::unique_ptr<arrow::ProxyMemoryPool> writer_pool;
  const std::unique_ptr<parquet::arrow::FileWriter> file_writer;

  // Immutable after construction in streaming mode; read concurrently by
  // `ConsumeByteBudgeted`.
  VariableFieldIndices variable_fields;

  // Writer-thread-only streaming row-group state.
  size_t num_str_cols = 0;
  size_t num_vstr_cols = 0;
  size_t num_vnum_cols = 0;
  bool has_open_buffered_rg = false;
  bool pending_new_row_group = false;
  uint32_t rg_rows = 0;
  int64_t rg_baseline_bytes = 0;
  std::vector<uint64_t> rg_vstr_raw_bytes;
  std::vector<uint64_t> rg_list_levels;
  SliceScratch slice_scratch;

  std::array<Batch, 2> batches;
  std::atomic<uint64_t> record_count{0};
  // `epoch_mu_` and `epoch_cv_` are used because third-party/open-source builds
  // are currently constrained to C++17. In C++20, `std::atomic<uint64_t>::wait`
  // and `notify_all` offer a cleaner and more efficient solution backed
  // directly by OS futexes without the overhead of an auxiliary mutex and
  // condition variable.
  absl::Mutex epoch_mu_;
  absl::CondVar epoch_cv_;
  uint64_t active_epoch_ ABSL_GUARDED_BY(epoch_mu_) = 0;
  uint32_t active_count_ ABSL_GUARDED_BY(epoch_mu_) = 0;
  uint64_t active_bytes_ ABSL_GUARDED_BY(epoch_mu_) = 0;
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
  if (IsStreamingOptions(options)) {
    const uint32_t effective_max_rg_rows = EffectiveMaxRowGroupRows(options);
    writer_pool =
        std::make_unique<arrow::ProxyMemoryPool>(arrow::default_memory_pool());
    builder.memory_pool(writer_pool.get());
    builder.max_row_group_length(static_cast<int64_t>(effective_max_rg_rows));
  }
  std::shared_ptr<parquet::WriterProperties> writer_properties =
      builder.build();
  TF_ASSIGN_OR_RETURN(std::unique_ptr<parquet::arrow::FileWriter> file_writer,
                      ToAbslStatusOr(parquet::arrow::FileWriter::Open(
                          *arrow_schema, arrow::default_memory_pool(), outfile,
                          std::move(writer_properties))));
  const uint64_t effective_dict_limit =
      EffectiveDictionaryPageSizeLimit(options);
  return ParquetRecordConsumer(std::make_unique<ParquetRecordConsumer::Impl>(
      columns, file_path, std::move(executor), std::move(options), limits,
      effective_dict_limit, std::move(arrow_schema), std::move(outfile),
      std::move(writer_pool), std::move(file_writer)));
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
