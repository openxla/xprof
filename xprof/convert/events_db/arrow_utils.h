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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_ARROW_UTILS_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_ARROW_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "absl/log/check.h"
#include "absl/meta/type_traits.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "arrow/api.h"  // from @arrow
#include "arrow/array/util.h"  // from @arrow
#include "arrow/type_traits.h"  // from @arrow
#include "arrow/util/bit_util.h"  // from @arrow
#include "xla/tsl/platform/errors.h"
#include "xprof/convert/events_db/schema.h"

namespace xprof::events_db::internal {

// Converts an `arrow::Status` to an `absl::Status`.
absl::Status ToAbslStatus(const arrow::Status& status);

// Converts an `absl::Status` to an `arrow::Status`.
arrow::Status ToArrowStatus(const absl::Status& status);

// Returns the number of bytes required to hold `num_bits` bits. Avoids overflow
// on large bit counts by avoiding `(num_bits + 7) / 8`.
constexpr uint64_t BytesForBits(uint64_t num_bits) {
  return (num_bits >> 3) + ((num_bits & 7u) != 0);
}

static_assert(arrow::kBinaryMemoryLimit > 0);
static_assert(arrow::kListMaximumElements > 0);

inline constexpr uint64_t kMaxInt32 =
    static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

// Leaves headroom below `int32_t::max()` for the 4-byte Parquet byte-array
// length prefix and single-row RLE level header.
inline constexpr uint64_t kMaxSingleStringBytes = kMaxInt32 - 1024;
inline constexpr uint64_t kMaxSingleRowListEncodedLimit = kMaxInt32 - 1024;
// Caps a single numeric or boolean list row at 1 GiB (at most 2^28 4-byte
// elements, 2^27 8-byte elements, or 2^30 booleans). Because Parquet does not
// split a repeated record across data pages when pages change on record
// boundaries, this keeps the dictionary-index RLE buffer, definition and
// repetition levels, and dictionary-encoded bytes below `int32_t::max()` with
// headroom for a prior chunk or dictionary page.
inline constexpr uint64_t kMaxSingleRowNumericListBytes = 1ULL << 30;

// Per-array and per-row size limits enforced by `Column::ToArrowArray` and
// `ValidateStringListSize`. Defaults match Arrow/Parquet 32-bit limits, except
// `max_single_row_numeric_list_bytes`, which defaults to 1 GiB for Parquet RLE
// and dictionary encoding headroom; tests may override fields with smaller
// values.
struct ArrowArrayLimits {
  uint64_t max_single_string_bytes = kMaxSingleStringBytes;
  uint64_t max_binary_bytes = static_cast<uint64_t>(arrow::kBinaryMemoryLimit);
  uint64_t max_list_elements =
      static_cast<uint64_t>(arrow::kListMaximumElements);
  uint64_t max_single_row_list_encoded_limit = kMaxSingleRowListEncodedLimit;
  uint64_t max_single_row_numeric_list_bytes = kMaxSingleRowNumericListBytes;
};

// Validates that a string of length `len` fits within `limits` (and
// `kMaxInt32`) given `prior_raw_bytes` already accumulated in the array.
inline absl::Status ValidateSingleStringSize(uint64_t len,
                                             const ArrowArrayLimits& limits,
                                             uint64_t prior_raw_bytes = 0) {
  if (len > limits.max_single_string_bytes || len > kMaxInt32) {
    return absl::ResourceExhaustedError(
        absl::StrCat("String length (", len, ") exceeds single-string limit (",
                     limits.max_single_string_bytes, ")."));
  }
  if (prior_raw_bytes > limits.max_binary_bytes ||
      len > limits.max_binary_bytes - prior_raw_bytes) {
    return absl::ResourceExhaustedError(
        absl::StrCat("String byte size exceeds binary limit (",
                     limits.max_binary_bytes, ")."));
  }
  return absl::OkStatus();
}

// Validates that a single row's numeric or boolean list of `count` elements
// fits within `limits.max_single_row_numeric_list_bytes`.
template <typename ElemT>
inline absl::Status ValidateNumericListSize(uint64_t count,
                                            const ArrowArrayLimits& limits) {
  static_assert(std::is_arithmetic_v<ElemT>);
  if constexpr (std::is_same_v<ElemT, bool>) {
    if (count > limits.max_single_row_numeric_list_bytes) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Boolean list element count (", count, ") exceeds single-row limit (",
          limits.max_single_row_numeric_list_bytes, ")."));
    }
  } else {
    if (count > limits.max_single_row_numeric_list_bytes / sizeof(ElemT)) {
      return absl::ResourceExhaustedError(
          absl::StrCat("Numeric list byte size exceeds single-row limit (",
                       limits.max_single_row_numeric_list_bytes, ")."));
    }
  }
  return absl::OkStatus();
}

// Single-pass helper shared by `ValidateStringListSize` and
// `Column::ToArrowArraySlice`. Accumulates raw string bytes into
// `*total_raw_bytes`, invokes `on_elem(elem, len)` for each validated element,
// and returns the row's Parquet-encoded payload size (`sum(elem.size() + 4)`).
template <typename Fn>
inline absl::StatusOr<uint64_t> ValidateStringListImpl(
    const std::vector<std::string>& values, const ArrowArrayLimits& limits,
    uint64_t* total_raw_bytes, Fn&& on_elem) {
  const uint64_t count = values.size();
  if (count > limits.max_list_elements) {
    return absl::ResourceExhaustedError(
        absl::StrCat("String list element count (", count, ") exceeds limit (",
                     limits.max_list_elements, ")."));
  }
  if (count > limits.max_single_row_list_encoded_limit) {
    return absl::ResourceExhaustedError(
        absl::StrCat("String list element count (", count,
                     ") exceeds single-row encoded limit (",
                     limits.max_single_row_list_encoded_limit, ")."));
  }
  // Reserve `count` bytes to conservatively cover worst-case definition and
  // repetition RLE level overhead (<= 1 byte/element) for a single-row page.
  const uint64_t encoded_budget =
      limits.max_single_row_list_encoded_limit - count;
  uint64_t encoded_sum = 0;
  for (const std::string& elem : values) {
    const uint64_t len = elem.size();
    TF_RETURN_IF_ERROR(ValidateSingleStringSize(len, limits, *total_raw_bytes));
    const uint64_t remaining_encoded = encoded_budget - encoded_sum;
    if (remaining_encoded < sizeof(uint32_t) ||
        len > remaining_encoded - sizeof(uint32_t)) {
      return absl::ResourceExhaustedError(
          absl::StrCat("String list encoded size exceeds single-row limit (",
                       limits.max_single_row_list_encoded_limit, ")."));
    }
    *total_raw_bytes += len;
    encoded_sum += len + sizeof(uint32_t);
    TF_RETURN_IF_ERROR(on_elem(elem, len));
  }
  return encoded_sum;
}

// Validates that a single row's string list fits within `limits` and returns
// its Parquet-encoded byte-array payload size (`sum(elem.size() + 4)`).
inline absl::StatusOr<uint64_t> ValidateStringListSize(
    const std::vector<std::string>& values, const ArrowArrayLimits& limits) {
  uint64_t raw_sum = 0;
  return ValidateStringListImpl(
      values, limits, &raw_sum,
      [](const std::string&, uint64_t) { return absl::OkStatus(); });
}

// Atomic bitwise operations on raw memory buffers.
//
// We use these compiler intrinsics because xprof open-source builds are
// restricted to C++17.
//
// In C++20, these operations can be written directly using `std::atomic_ref`:
//   ```cpp
//   std::atomic_ref<uint8_t>(*byte).fetch_or(mask,std::memory_order_relaxed);
//   std::atomic_ref<uint8_t>(*byte).fetch_and(~mask,std::memory_order_relaxed);
//   ```
#if defined(__GNUC__) || defined(__clang__)
inline void AtomicBitOr(uint8_t* byte, uint8_t mask) {
  __atomic_fetch_or(byte, mask, __ATOMIC_RELAXED);
}

inline void AtomicBitAnd(uint8_t* byte, uint8_t mask) {
  __atomic_fetch_and(byte, mask, __ATOMIC_RELAXED);
}
#elif defined(_MSC_VER)
#pragma intrinsic(_InterlockedOr8, _InterlockedAnd8)
inline void AtomicBitOr(uint8_t* byte, uint8_t mask) {
  _InterlockedOr8(reinterpret_cast<char volatile*>(byte),
                  static_cast<char>(mask));
}

inline void AtomicBitAnd(uint8_t* byte, uint8_t mask) {
  _InterlockedAnd8(reinterpret_cast<char volatile*>(byte),
                   static_cast<char>(mask));
}
#else
#error "Unsupported compiler: missing atomic bit operations for C++17."
#endif

// Converts an `arrow::Result<T>` to an `absl::StatusOr<T>`.
template <typename T>
absl::StatusOr<T> ToAbslStatusOr(arrow::Result<T> result) {
  if (result.ok()) return std::move(result).ValueUnsafe();
  return ToAbslStatus(result.status());
}

// Converts an `absl::StatusOr<T>` to an `arrow::Result<T>`.
template <typename T>
arrow::Result<T> ToArrowResult(absl::StatusOr<T> status) {
  if (status.ok()) return std::move(*status);
  return ToArrowStatus(status.status());
}

// Type trait to identify `std::vector` types.
template <typename>
struct is_std_vector : std::false_type {};

template <typename... Args>
struct is_std_vector<std::vector<Args...>> : std::true_type {};

template <typename T>
constexpr bool is_std_vector_v = is_std_vector<T>::value;

template <typename>
constexpr bool always_false_v = false;

// Returns the corresponding Arrow DataType for a C++ type T supported by
// Events DB.
template <typename T>
std::shared_ptr<arrow::DataType> GetArrowType() {
  using CleanT = absl::remove_cvref_t<T>;
  if constexpr (is_std_vector_v<CleanT>) {
    static_assert(
        !is_std_vector_v<absl::remove_cvref_t<typename CleanT::value_type>>,
        "Nested vectors are not supported.");
  }
  if constexpr (std::is_same_v<CleanT, std::monostate>)
    return arrow::null();
  else if constexpr (std::is_same_v<CleanT, bool>)
    return arrow::boolean();
  else if constexpr (std::is_same_v<CleanT, int32_t>)
    return arrow::int32();
  else if constexpr (std::is_same_v<CleanT, uint32_t>)
    return arrow::uint32();
  else if constexpr (std::is_same_v<CleanT, int64_t>)
    return arrow::int64();
  else if constexpr (std::is_same_v<CleanT, uint64_t>)
    return arrow::uint64();
  else if constexpr (std::is_same_v<CleanT, double>)
    return arrow::float64();
  else if constexpr (std::is_same_v<CleanT, std::string>)
    return arrow::utf8();
  else if constexpr (is_std_vector_v<CleanT>)
    return arrow::list(GetArrowType<typename CleanT::value_type>());
  else
    static_assert(always_false_v<T>,
                  "Unsupported type for Arrow Parquet export.");
}

// Represents an in-memory column buffer for type `T` across a batch of records.
//
// Thread-safety:
// - `SetValue` and `SetNull` are safe to call concurrently from multiple
//   threads as long as each thread operates on a distinct row index (disjoint
//   indices). Concurrent writes to the same row index require external
//   synchronization.
// - `ToArrowArray` is NOT thread-safe with respect to concurrent `SetValue` or
//   `SetNull` calls; it must only be called after all writes to the column have
//   completed.
// - `IsValid`, `ValueAt`, `ReleaseBuffers`, and `OwnsNoHeapBuffer` require no
//   concurrent writes to the accessed rows (and, for `IsValid`, to the same
//   null-bitmap byte).
template <typename T>
class Column {
 public:
  static constexpr bool kIsBool = std::is_same_v<T, bool>;
  static_assert(!std::is_same_v<T, std::monostate>,
                "std::monostate is not supported.");

  Column(TypedFieldIndex<T> idx, absl::string_view name, uint64_t size)
      : field_index_(idx),
        name_(name),
        size_(size),
        values_(std::is_same_v<T, bool> ? BytesForBits(size) : size),
        null_bitmap_(BytesForBits(size)) {}

  Column(const Column&) = delete;
  Column& operator=(const Column&) = delete;
  Column(Column&&) = default;
  Column& operator=(Column&&) = default;

  // Returns the typed field index associated with this column.
  TypedFieldIndex<T> field_index() const { return field_index_; }

  // Returns the name of the column.
  absl::string_view name() const { return name_; }

  // Creates the Arrow Field schema descriptor for this column.
  std::shared_ptr<arrow::Field> ToArrowField() const {
    return arrow::field(name_, GetArrowType<T>(), /*nullable=*/true);
  }

  // Sets the value at `index` and marks the row as valid (non-null).
  // Thread-safe when called concurrently across distinct row indices.
  void SetValue(uint64_t index, T value) {
    DCHECK_LT(index, size_);
    const uint64_t byte_idx = index / 8;
    const uint8_t mask = static_cast<uint8_t>(1u << (index % 8));
    // In C++20, this can be written directly with `std::atomic_ref`:
    //   std::atomic_ref<uint8_t>(null_bitmap_[byte_idx])
    //       .fetch_or(mask, std::memory_order_relaxed);
    AtomicBitOr(&null_bitmap_[byte_idx], mask);
    if constexpr (!kIsBool) {
      values_[index] = std::move(value);
    } else if (value) {
      // In C++20:
      //   std::atomic_ref<uint8_t>(values_[byte_idx])
      //       .fetch_or(mask, std::memory_order_relaxed);
      AtomicBitOr(&values_[byte_idx], mask);
    } else {
      // In C++20:
      //   std::atomic_ref<uint8_t>(values_[byte_idx])
      //       .fetch_and(~mask, std::memory_order_relaxed);
      AtomicBitAnd(&values_[byte_idx], static_cast<uint8_t>(~mask));
    }
  }

  // Marks the row at `index` as null. Thread-safe.
  void SetNull(uint64_t index) {
    DCHECK_LT(index, size_);
    const uint64_t byte_idx = index / 8;
    const uint8_t mask = static_cast<uint8_t>(1u << (index % 8));
    // In C++20, this can be written directly with `std::atomic_ref`:
    //   std::atomic_ref<uint8_t>(null_bitmap_[byte_idx])
    //       .fetch_and(~mask, std::memory_order_relaxed);
    AtomicBitAnd(&null_bitmap_[byte_idx], static_cast<uint8_t>(~mask));
  }

  // Sets the value at `index` based on the value in the given `record`.
  //
  // If the field is not set in the `record` or holds a different type than `T`,
  // the column value is marked as null. Thread-safe when called concurrently
  // across distinct row indices.
  void Set(Record& record, uint32_t index) {
    if (T* value = record.TryGet(field_index_); value != nullptr) {
      SetValue(index, std::move(*value));
    } else {
      SetNull(index);
    }
  }

  // Returns whether the row at `index` is valid (non-null). Not thread-safe
  // with concurrent writes to the same byte of the null bitmap.
  bool IsValid(uint64_t index) const {
    DCHECK_LT(index, size_);
    return arrow::bit_util::GetBit(null_bitmap_.data(), index);
  }

  // Returns the stored value at `index` for non-boolean columns.
  template <typename U = T, std::enable_if_t<!std::is_same_v<U, bool>, int> = 0>
  const T& ValueAt(uint64_t index) const {
    DCHECK_LT(index, size_);
    return values_[index];
  }

  // Releases heap-allocated buffers for `[offset, offset + count)` regardless
  // of null-bitmap state (including non-null values later overwritten by
  // `SetNull`). Small-string-optimized strings are left in place; `bool` and
  // arithmetic columns are no-ops so zero-copy Arrow buffers remain valid.
  //
  // Does not modify the null bitmap (`ToArrowArraySlice` wraps it zero-copy for
  // `bool` and arithmetic columns). Post-condition: rows in
  // `[offset, offset + count)` must not be read or converted again until they
  // are re-populated via `SetValue` or `SetNull`.
  void ReleaseBuffers(uint64_t offset, uint64_t count) {
    DCHECK_LE(offset, size_);
    DCHECK_LE(count, size_ - offset);
    if constexpr (std::is_same_v<T, std::string>) {
      const size_t empty_cap = std::string().capacity();
      for (uint64_t i = offset; i < offset + count; ++i) {
        if (values_[i].capacity() > empty_cap) {
          std::string().swap(values_[i]);
        }
      }
    } else if constexpr (is_std_vector_v<T>) {
      for (uint64_t i = offset; i < offset + count; ++i) {
        if (values_[i].capacity() > 0) {
          T().swap(values_[i]);
        }
      }
    }
  }

  // Returns true if the slot at `index` holds no heap-allocated buffer (so
  // overwriting it performs no deallocation). Non-empty small-string-optimized
  // strings return true.
  bool OwnsNoHeapBuffer(uint64_t index) const {
    DCHECK_LT(index, size_);
    if constexpr (std::is_same_v<T, std::string>) {
      return values_[index].capacity() <= std::string().capacity();
    } else if constexpr (is_std_vector_v<T>) {
      return values_[index].capacity() == 0;
    } else {
      return true;
    }
  }

  // Converts the populated column data into an Arrow Array of length `count`.
  //
  // The returned `arrow::Array` may wrap the internal memory buffers of this
  // `Column` object without copying. Therefore, this `Column` instance must
  // outlive the returned `arrow::Array`.
  //
  // Not thread-safe with respect to concurrent `SetValue` or `SetNull` calls.
  // All writes for the batch must be finished before invoking this method.
  absl::StatusOr<std::shared_ptr<arrow::Array>> ToArrowArray(
      uint64_t count,
      arrow::MemoryPool* pool = arrow::default_memory_pool()) const {
    return ToArrowArraySlice(0, count, pool, ArrowArrayLimits{});
  }

  // Converts the populated slice `[offset, offset + count)` into an Arrow
  // Array, enforcing `limits` in a single pass with checked `Append` calls.
  absl::StatusOr<std::shared_ptr<arrow::Array>> ToArrowArraySlice(
      uint64_t offset, uint64_t count,
      arrow::MemoryPool* pool = arrow::default_memory_pool(),
      const ArrowArrayLimits& limits = {}) const {
    constexpr uint64_t kMaxInt64 =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    if (offset > size_ || count > size_ - offset ||
        offset + count > kMaxInt64 / sizeof(T)) {
      return absl::InvalidArgumentError(
          "Requested slice exceeds column capacity.");
    }
    const uint64_t end = offset + count;
    if constexpr (std::is_same_v<T, bool>) {
      std::shared_ptr<arrow::Buffer> null_buffer =
          arrow::Buffer::Wrap(null_bitmap_.data(), BytesForBits(end));
      std::shared_ptr<arrow::Buffer> values_buffer =
          arrow::Buffer::Wrap(values_.data(), BytesForBits(end));
      std::shared_ptr<arrow::Array> array =
          arrow::MakeArray(arrow::ArrayData::Make(
              arrow::boolean(), static_cast<int64_t>(end),
              {std::move(null_buffer), std::move(values_buffer)}));
      if (offset > 0) {
        array = array->Slice(static_cast<int64_t>(offset),
                             static_cast<int64_t>(count));
      }
      return array;
    } else if constexpr (std::is_arithmetic_v<T>) {
      std::shared_ptr<arrow::Buffer> null_buffer =
          arrow::Buffer::Wrap(null_bitmap_.data(), BytesForBits(end));
      std::shared_ptr<arrow::Buffer> values_buffer = arrow::Buffer::Wrap(
          reinterpret_cast<const uint8_t*>(values_.data()), end * sizeof(T));
      std::shared_ptr<arrow::Array> array =
          arrow::MakeArray(arrow::ArrayData::Make(
              GetArrowType<T>(), static_cast<int64_t>(end),
              {std::move(null_buffer), std::move(values_buffer)}));
      if (offset > 0) {
        array = array->Slice(static_cast<int64_t>(offset),
                             static_cast<int64_t>(count));
      }
      return array;
    } else if constexpr (std::is_same_v<T, std::string>) {
      arrow::StringBuilder builder(pool);
      TF_RETURN_IF_ERROR(
          ToAbslStatus(builder.Reserve(static_cast<int64_t>(count))));
      const uint8_t* null_data = null_bitmap_.data();
      uint64_t total_bytes = 0;
      for (uint64_t i = offset; i < end; ++i) {
        if (arrow::bit_util::GetBit(null_data, i)) {
          const uint64_t len = values_[i].size();
          TF_RETURN_IF_ERROR(
              ValidateSingleStringSize(len, limits, total_bytes));
          total_bytes += len;
          // Use checked `Append` (which skips `memcpy` when `length == 0`) to
          // avoid UBSAN `memcpy(nullptr, p, 0)` on empty strings.
          TF_RETURN_IF_ERROR(ToAbslStatus(
              builder.Append(values_[i].data(), static_cast<int32_t>(len))));
        } else {
          TF_RETURN_IF_ERROR(ToAbslStatus(builder.AppendNull()));
        }
      }
      std::shared_ptr<arrow::Array> array;
      TF_RETURN_IF_ERROR(ToAbslStatus(builder.Finish(&array)));
      return array;
    } else if constexpr (is_std_vector_v<T>) {
      using ValueType = typename T::value_type;
      std::unique_ptr<arrow::ArrayBuilder> raw_builder;
      TF_RETURN_IF_ERROR(ToAbslStatus(
          arrow::MakeBuilder(pool, GetArrowType<T>(), &raw_builder)));
      arrow::ListBuilder* list_builder =
          static_cast<arrow::ListBuilder*>(raw_builder.get());
      TF_RETURN_IF_ERROR(
          ToAbslStatus(list_builder->Reserve(static_cast<int64_t>(count))));

      auto append_items = [&](auto* val_builder) -> absl::Status {
        const uint8_t* null_data = null_bitmap_.data();
        uint64_t total_elements = 0;
        uint64_t total_string_bytes = 0;
        for (uint64_t i = offset; i < end; ++i) {
          if (arrow::bit_util::GetBit(null_data, i)) {
            const T& items = values_[i];
            const uint64_t item_count = items.size();
            if (item_count > limits.max_list_elements - total_elements) {
              return absl::ResourceExhaustedError(
                  absl::StrCat("List column element count exceeds limit (",
                               limits.max_list_elements, ")."));
            }
            if constexpr (std::is_arithmetic_v<ValueType>) {
              TF_RETURN_IF_ERROR(
                  ValidateNumericListSize<ValueType>(item_count, limits));
            }
            total_elements += item_count;
            if constexpr (std::is_same_v<ValueType, std::string>) {
              TF_RETURN_IF_ERROR(ToAbslStatus(list_builder->Append()));
              TF_RETURN_IF_ERROR(
                  ValidateStringListImpl(
                      items, limits, &total_string_bytes,
                      [&](const std::string& item, uint64_t len) {
                        return ToAbslStatus(val_builder->Append(
                            item.data(), static_cast<int32_t>(len)));
                      })
                      .status());
            } else {
              TF_RETURN_IF_ERROR(ToAbslStatus(list_builder->Append()));
              for (const ValueType item : items) {
                TF_RETURN_IF_ERROR(ToAbslStatus(val_builder->Append(item)));
              }
            }
          } else {
            TF_RETURN_IF_ERROR(ToAbslStatus(list_builder->AppendNull()));
          }
        }
        return absl::OkStatus();
      };

      if constexpr (std::is_same_v<ValueType, bool>) {
        TF_RETURN_IF_ERROR(append_items(static_cast<arrow::BooleanBuilder*>(
            list_builder->value_builder())));
      } else if constexpr (std::is_arithmetic_v<ValueType>) {
        using ArrowType = typename arrow::CTypeTraits<ValueType>::ArrowType;
        TF_RETURN_IF_ERROR(
            append_items(static_cast<arrow::NumericBuilder<ArrowType>*>(
                list_builder->value_builder())));
      } else if constexpr (std::is_same_v<ValueType, std::string>) {
        TF_RETURN_IF_ERROR(append_items(
            static_cast<arrow::StringBuilder*>(list_builder->value_builder())));
      } else {
        static_assert(
            always_false_v<ValueType>,
            "Unsupported nested vector element type for Arrow export.");
      }

      std::shared_ptr<arrow::Array> array;
      TF_RETURN_IF_ERROR(ToAbslStatus(list_builder->Finish(&array)));
      return array;
    } else {
      static_assert(always_false_v<T>, "Unsupported type for Parquet export.");
    }
  }

 private:
  TypedFieldIndex<T> field_index_;
  std::string name_;
  uint64_t size_;
  std::vector<std::conditional_t<kIsBool, uint8_t, T>> values_;
  std::vector<uint8_t> null_bitmap_;
};

// Explicit deduction guide for Class Template Argument Deduction (CTAD):
template <typename T>
Column(TypedFieldIndex<T>, absl::string_view, uint64_t) -> Column<T>;

}  // namespace xprof::events_db::internal

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_ARROW_UTILS_H_
