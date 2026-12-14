#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_TRACE_READER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_TRACE_READER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/strings/string_view.h"

namespace traceviewer {

// Bit flags encoded in the upper bits of `TraceEventSeries::durations` entries
// to mark cross-chunk split-span begin/end continuations.
namespace duration_phase {

inline constexpr uint64_t kDurationPhaseBeginBit = 1ULL << 61;
inline constexpr uint64_t kDurationPhaseEndBit = 1ULL << 62;
inline constexpr uint64_t kDurationPhaseMask =
    kDurationPhaseBeginBit | kDurationPhaseEndBit;
// Both bits: cancels a previously streamed open span (same track, start and
// name) that never closed, so it is removed.
inline constexpr uint64_t kDurationPhaseCancel = kDurationPhaseMask;
inline constexpr uint64_t kDurationValueMask = kDurationPhaseBeginBit - 1;

// Strips split-span phase flags from a raw `TraceEventSeries::durations` value,
// retaining only the 0..60-bit duration payload.
inline constexpr uint64_t StripPhaseBits(uint64_t raw_dur_ps) {
  return raw_dur_ps & kDurationValueMask;
}

// Returns true if a raw `TraceEventSeries::durations` value is a cancellation
// (`kDurationPhaseCancel`), which also has the begin and end bits set.
inline constexpr bool IsCancel(uint64_t raw_dur_ps) {
  return (raw_dur_ps & kDurationPhaseMask) == kDurationPhaseCancel;
}

// Returns true if a raw `TraceEventSeries::durations` value is the begin piece
// of a split span (begin bit only, so not a cancellation).
inline constexpr bool IsBegin(uint64_t raw_dur_ps) {
  return (raw_dur_ps & kDurationPhaseMask) == kDurationPhaseBeginBit;
}

// Returns true if a raw `TraceEventSeries::durations` value is the end piece
// of a split span (end bit only, so not a cancellation).
inline constexpr bool IsEnd(uint64_t raw_dur_ps) {
  return (raw_dur_ps & kDurationPhaseMask) == kDurationPhaseEndBit;
}

// Returns true if a raw `TraceEventSeries::durations` value is a begin preview
// or cancellation (both set `kDurationPhaseBeginBit`, unlike complete or end
// pieces).
inline constexpr bool IsBeginOrCancel(uint64_t raw_dur_ps) {
  return (raw_dur_ps & kDurationPhaseBeginBit) != 0;
}

}  // namespace duration_phase

// Applies a signed picosecond delta to an unsigned timestamp without signed
// overflow, clamping negative underflow to 0.
inline uint64_t ApplySignedDeltaPs(uint64_t base_ps, int64_t delta_ps) {
  // NOMUTANTS(ROR): For delta_ps == 0, both branches return base_ps.
  const bool is_negative = delta_ps < 0;
  if (is_negative) {
    const uint64_t abs_delta = static_cast<uint64_t>(-(delta_ps + 1)) + 1;
    // NOMUTANTS(ROR): When base_ps == abs_delta, both branches return 0.
    const bool has_remainder = base_ps >= abs_delta;
    return has_remainder ? (base_ps - abs_delta) : 0;
  }
  return base_ps + static_cast<uint64_t>(delta_ps);
}

// Reads a little-endian uint32_t from 4 bytes at `bytes`.
inline uint32_t ReadUint32LE(const uint8_t* absl_nonnull bytes) {
  return static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);
}

// Controls whether TryParseWireSeriesView computes `last_ts_ps` eagerly or
// uses an 8-byte SWAR scan to defer summation to EnsureSeriesLastTsPs.
enum class WireSeriesScanMode : uint8_t {
  kComputeLastTsPs,
  kDeferLastTsPs,
};

namespace wire_internal {

bool ReadVarint64Slow(const uint8_t*& ptr, const uint8_t* end, uint64_t& out);
bool ReadVarint32Slow(const uint8_t*& ptr, const uint8_t* end, uint32_t& out);

}  // namespace wire_internal

// Lightweight zero-copy protobuf wire cursor for scanning length-delimited and
// packed varint fields without materializing full protobuf message graphs.
// The backing byte buffer must outlive the cursor.
struct WireByteCursor {
  const uint8_t* ptr = nullptr;
  const uint8_t* end = nullptr;

  explicit WireByteCursor(absl::string_view bytes ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : ptr(reinterpret_cast<const uint8_t*>(bytes.data())),
        end(ptr + bytes.size()) {}

  bool empty() const { return ptr >= end; }

  bool ReadFixed64(uint64_t& out) {
    if (end - ptr < 8) return false;
    std::memcpy(&out, ptr, sizeof(uint64_t));
    ptr += 8;
    return true;
  }

  bool ReadFixed32(uint32_t& out) {
    if (end - ptr < 4) return false;
    std::memcpy(&out, ptr, sizeof(uint32_t));
    ptr += 4;
    return true;
  }

  bool ReadVarint64(uint64_t& out) {
    if (ABSL_PREDICT_FALSE(ptr >= end)) return false;
    const uint8_t first = *ptr;
    if (ABSL_PREDICT_TRUE(first < 0x80)) {
      ++ptr;
      out = first;
      return true;
    }
    return wire_internal::ReadVarint64Slow(ptr, end, out);
  }

  bool ReadVarint32(uint32_t& out) {
    if (ABSL_PREDICT_FALSE(ptr >= end)) return false;
    const uint8_t first = *ptr;
    if (ABSL_PREDICT_TRUE(first < 0x80)) {
      ++ptr;
      out = first;
      return true;
    }
    return wire_internal::ReadVarint32Slow(ptr, end, out);
  }

  // Decodes a protobuf `int32` varint, including 10-byte sign-extended
  // negative values.
  bool ReadVarintInt32(int32_t& out) {
    uint64_t val = 0;
    if (!ReadVarint64(val)) return false;
    out = static_cast<int32_t>(val);
    return true;
  }

  bool ReadLengthDelimited(absl::string_view& out) {
    uint32_t len = 0;
    if (!ReadVarint32(len) || static_cast<size_t>(end - ptr) < len) {
      return false;
    }
    out = absl::string_view(reinterpret_cast<const char*>(ptr), len);
    ptr += len;
    return true;
  }

  bool SkipWireValue(int wire_type);

  // Advances to the next field-5 (event_metadata) length-delimited submessage.
  bool ReadNextEventMetadataPayload(absl::string_view& out);
};

// Counts the number of varints in a packed varint byte slice and validates
// varint framing.
bool CountPackedVarints(absl::string_view bytes, size_t& count_out);

// Zero-copy wire-level view of a serialized xprof::TraceEventSeries message.
// All `absl::string_view` fields point into the caller's serialized wire buffer
// and must not outlive it.
struct WireSeriesView {
  uint32_t process_id = 0;
  uint32_t thread_id = 0;
  uint32_t series_name_ref = 0;
  uint32_t event_stats_ref = 0;
  bool has_event_stats_ref = false;
  size_t deltas_count = 0;
  size_t event_metadata_count = 0;
  size_t event_metadata_indices_count = 0;
  size_t group_id_run_values_count = 0;
  size_t group_id_run_lengths_count = 0;
  absl::string_view deltas_bytes;
  absl::string_view durations_bytes;
  absl::string_view name_refs_bytes;
  absl::string_view event_metadata_indices_bytes;
  absl::string_view group_id_run_values_bytes;
  absl::string_view group_id_run_lengths_bytes;
  absl::string_view series_wire;
  bool can_stream_directly = true;
  uint64_t min_ts_ps = 0;
  bool has_min_ts_ps = false;
  uint64_t max_end_ps = 0;
  mutable uint64_t last_ts_ps = 0;
  mutable bool has_last_ts_ps = true;
  bool is_monotonic_non_negative = true;
};

// Splits a serialized xprof::TraceDataResponse wire buffer into zero-copy
// wire slices for `complete_events` (field 1), optional zero-copy wire slices
// for `async_events` (field 3) when `async_event_slices_out` is non-null, and
// a serialized wire buffer containing all remaining top-level fields. Returns
// false if the top-level wire framing is invalid.
bool SplitSerializedTraceDataResponse(
    absl::string_view serialized_proto,
    std::vector<absl::string_view>& complete_event_slices_out,
    std::string& non_complete_wire_out,
    std::vector<absl::string_view>* absl_nullable async_event_slices_out =
        nullptr);

// Owns a split protobuf wire slice, storing small slices in an uninitialized
// exact-size buffer and moving incrementally grown large (> 1 MiB) slices
// directly from `std::string` without a second allocation or `memcpy`.
struct OwnedWireSliceBuffer {
  struct RawByteBuffer {
    std::unique_ptr<char[]> data;
    size_t size = 0;

    absl::string_view view() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
      return absl::string_view(data.get(), size);
    }
  };

  std::variant<RawByteBuffer, std::string> storage;

  absl::string_view view() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    if (const RawByteBuffer* raw = std::get_if<RawByteBuffer>(&storage);
        raw != nullptr) {
      return raw->view();
    }
    return std::get<std::string>(storage);
  }

  void Reset() {
    if (std::string* str = std::get_if<std::string>(&storage); str != nullptr) {
      std::string().swap(*str);
    }
    storage.emplace<RawByteBuffer>();
  }
};

// Incremental streaming protobuf wire splitter that extracts Field 1
// (`complete_events`) and Field 3 (`async_events`) payloads into individual
// `OwnedWireSliceBuffer` instances while appending remaining wire records
// (fields 2, 4..8) into `non_complete_wire`. Enforces explicit caps on total
// decompressed bytes and wire slice counts, and grows slices > 1 MiB
// incrementally rather than allocating from untrusted length varints.
class IncrementalWireSplitter {
 public:
  static constexpr size_t kMaxTotalDecompressedBytes = size_t{2} << 30;
  static constexpr size_t kMaxWireSlices = size_t{1} << 20;

  IncrementalWireSplitter(
      std::string& non_complete_wire ABSL_ATTRIBUTE_LIFETIME_BOUND,
      std::vector<OwnedWireSliceBuffer>& field1_buffers
          ABSL_ATTRIBUTE_LIFETIME_BOUND,
      std::vector<OwnedWireSliceBuffer>& field3_buffers
          ABSL_ATTRIBUTE_LIFETIME_BOUND,
      size_t max_total_decompressed_bytes = kMaxTotalDecompressedBytes,
      size_t max_slice_count = kMaxWireSlices);

  bool OnChunk(absl::string_view chunk);
  bool Finish() const { return state_ == State::kReadTag && varint_len_ == 0; }
  size_t total_received_bytes() const { return total_received_bytes_; }

 private:
  enum class State : uint8_t {
    kReadTag,
    kReadSlicedFieldLength,
    kReadSlicedFieldPayload,
    kReadNonField1Varint,
    kReadNonField1Fixed,
    kReadNonField1Length,
    kReadNonField1Payload,
  };

  enum class VarintStatus : uint8_t {
    kIncomplete,
    kComplete,
    kOverflow,
  };

  static constexpr size_t kMaxEagerSliceAllocBytes = size_t{1} << 20;

  size_t RemainingBudget(const uint8_t* ptr, const uint8_t* end) const {
    return (max_total_decompressed_bytes_ - total_received_bytes_) +
           static_cast<size_t>(end - ptr);
  }
  VarintStatus ConsumeVarintByte(uint8_t byte, uint64_t& value_out);
  void FlushVarintToNonComplete();

  std::string& non_complete_wire_;
  std::vector<OwnedWireSliceBuffer>& field1_buffers_;
  std::vector<OwnedWireSliceBuffer>& field3_buffers_;
  std::vector<OwnedWireSliceBuffer>* absl_nullable active_slice_buffers_ =
      nullptr;

  State state_ = State::kReadTag;
  bool using_large_slice_staging_ = false;
  size_t max_total_decompressed_bytes_ = kMaxTotalDecompressedBytes;
  size_t max_slice_count_ = kMaxWireSlices;
  size_t total_received_bytes_ = 0;
  std::string large_slice_staging_;

  std::array<uint8_t, 10> varint_buf_{};
  int varint_len_ = 0;

  size_t fixed_bytes_remaining_ = 0;

  size_t sliced_payload_len_ = 0;
  size_t sliced_payload_pos_ = 0;

  size_t non_field1_payload_len_ = 0;
  size_t non_field1_payload_pos_ = 0;
};

// Validates a serialized xprof::TraceEventSeries wire slice and populates
// `out` with zero-copy byte spans and element counts.
// If `max_end_ps_out` is non-null, updates `*max_end_ps_out` with the maximum
// event end timestamp in picoseconds (with split-span duration phase bits
// stripped). When `scan_mode` is `kDeferLastTsPs` and `max_end_ps_out` is
// null, uses an 8-byte SWAR scan to count deltas and verify monotonicity while
// deferring `last_ts_ps` summation to `EnsureSeriesLastTsPs`.
bool TryParseWireSeriesView(
    absl::string_view series_wire, WireSeriesView& out,
    uint64_t* absl_nullable max_end_ps_out = nullptr,
    WireSeriesScanMode scan_mode = WireSeriesScanMode::kComputeLastTsPs);

// Computes and caches `view.last_ts_ps` on demand if `has_last_ts_ps` is false.
uint64_t EnsureSeriesLastTsPs(const WireSeriesView& view);

// Lightweight zero-allocation struct representing decoded fields 1..8 of
// xprof::TraceEventMetadata.
struct WireEventMetadata {
  uint64_t flow_id = 0;
  uint32_t flow_category = 0;
  int64_t group_id = -1;
  uint32_t serial = 0;
  double counter_value_double = 0.0;
  uint64_t counter_value_uint64 = 0;
  uint32_t hlo_op_ref = 0;
  uint32_t hlo_module_ref = 0;
  bool has_flow_id = false;
  bool has_counter_double = false;
  bool has_counter_uint64 = false;
  bool has_hlo_op_ref = false;
  bool has_hlo_module_ref = false;
};

// Decodes a serialized TraceEventMetadata submessage from `slice` without
// allocating intermediate protobuf message objects.
bool ParseWireEventMetadataSlice(absl::string_view slice,
                                 WireEventMetadata& out);

// Lightweight streaming event cursor for iterating through a WireSeriesView
// with zero heap allocations. The backing wire bytes (and external `view`, if
// constructed from one) must outlive the cursor. If `!view.can_stream_directly`
// (for example, unpacked or split-packed repeated fields), `valid()` is false
// and callers must fall back to full protobuf parsing.
class WireSeriesCursor {
 public:
  WireSeriesCursor() = default;
  explicit WireSeriesCursor(
      const WireSeriesView& view ABSL_ATTRIBUTE_LIFETIME_BOUND);
  explicit WireSeriesCursor(
      absl::string_view series_wire ABSL_ATTRIBUTE_LIFETIME_BOUND);

  WireSeriesCursor(const WireSeriesCursor&) = delete;
  WireSeriesCursor& operator=(const WireSeriesCursor&) = delete;

  bool valid() const { return view_ != nullptr; }
  const WireSeriesView& view() const { return *view_; }
  size_t total_events() const {
    return view_ != nullptr ? view_->deltas_count : 0;
  }
  size_t current_index() const { return event_idx_; }
  size_t remaining_events() const {
    return (view_ != nullptr &&
            // NOMUTANTS(ROR): At `event_idx_ == deltas_count`,
            // `deltas_count - event_idx_ == 0`.
            event_idx_ < view_->deltas_count)
               ? (view_->deltas_count - event_idx_)
               : 0;
  }
  bool has_next() const {
    return view_ != nullptr && event_idx_ < view_->deltas_count;
  }

  // Reads the next event fields. Returns false if end of events or corrupt.
  // When both `meta_out` and `has_meta_out` are non-null, `*meta_out` is only
  // initialized and populated when `*has_meta_out` is set to true; otherwise
  // `*meta_out` is left untouched to avoid dead zero-fills on sparse tracks.
  bool ReadNext(uint64_t& delta_ps, uint64_t& dur_ps, uint32_t& name_ref,
                int64_t& group_id,
                WireEventMetadata* absl_nullable meta_out = nullptr,
                bool* absl_nullable has_meta_out = nullptr);

  // Simplified overload for tracks where only timing and name_ref are needed.
  bool ReadNext(uint64_t& delta_ps, uint64_t& dur_ps, uint32_t& name_ref) {
    int64_t ignored_group_id = -1;
    return ReadNext(delta_ps, dur_ps, name_ref, ignored_group_id, nullptr,
                    nullptr);
  }

 private:
  void Init(const WireSeriesView& view);
  bool ReadNextRleRun();
  bool AdvanceSparseMetadataIndex();
  bool ReadNextMetadataPayload(WireEventMetadata* absl_nullable meta_out);

  WireSeriesView owned_view_;
  const WireSeriesView* absl_nullable view_ = nullptr;
  WireByteCursor deltas_cur_{""};
  WireByteCursor durations_cur_{""};
  WireByteCursor name_refs_cur_{""};
  WireByteCursor meta_indices_cur_{""};
  WireByteCursor rle_values_cur_{""};
  WireByteCursor rle_lengths_cur_{""};
  WireByteCursor meta_msg_cur_{""};

  size_t event_idx_ = 0;
  bool has_sparse_metadata_ = false;
  size_t sparse_meta_cursor_ = 0;
  size_t sparse_meta_count_ = 0;
  int32_t current_sparse_meta_idx_ = 0;

  bool has_rle_group_ids_ = false;
  size_t rle_idx_ = 0;
  uint64_t rle_val_raw_ = 0;
  uint32_t rle_remaining_ = 0;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_TRACE_READER_H_
