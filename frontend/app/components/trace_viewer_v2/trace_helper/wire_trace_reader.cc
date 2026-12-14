#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/memory/memory.h"
#include "absl/numeric/bits.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

constexpr uint64_t kMaxExactTimestampPs = uint64_t{1} << 53;

bool ReadVarint32Field(WireByteCursor& cursor, int wire_type, uint32_t& out) {
  return wire_type == 0 && cursor.ReadVarint32(out);
}

bool ReadVarint64Field(WireByteCursor& cursor, int wire_type, uint64_t& out) {
  return wire_type == 0 && cursor.ReadVarint64(out);
}

bool ReadNonNegativeInt32Field(WireByteCursor& cursor, int wire_type,
                               uint32_t& out) {
  int32_t raw = 0;
  if (wire_type != 0 || !cursor.ReadVarintInt32(raw)) return false;
  // NOMUTANTS(ROR): raw == 0 yields 0u on both branches.
  out = raw < 0 ? 0u : static_cast<uint32_t>(raw);
  return true;
}

bool MergeWireSeriesMetadataSlice(absl::string_view slice,
                                  WireSeriesView& out) {
  WireByteCursor cursor(slice);
  while (!cursor.empty()) {
    uint32_t tag = 0;
    if (!cursor.ReadVarint32(tag)) return false;
    const int field_num = static_cast<int>(tag >> 3);
    const int wire_type = static_cast<int>(tag & 7);
    if (field_num == 0) return false;
    switch (field_num) {
      case 1:
        if (!ReadVarint32Field(cursor, wire_type, out.process_id)) return false;
        break;
      case 2:
        if (!ReadVarint32Field(cursor, wire_type, out.thread_id)) return false;
        break;
      case 3:
        if (!ReadVarint32Field(cursor, wire_type, out.series_name_ref)) {
          return false;
        }
        break;
      case 4:
        if (!ReadVarint32Field(cursor, wire_type, out.event_stats_ref)) {
          return false;
        }
        out.has_event_stats_ref = true;
        break;
      default:
        if (!cursor.SkipWireValue(wire_type)) return false;
        break;
    }
  }
  return true;
}

bool AssignPackedField(int field_num, absl::string_view payload,
                       uint32_t& seen_packed_mask, bool& can_stream_directly,
                       absl::string_view& dest,
                       size_t* absl_nullable count_dest) {
  const uint32_t bit = 1u << field_num;
  if ((seen_packed_mask & bit) != 0) {
    can_stream_directly = false;
    return true;
  }
  seen_packed_mask |= bit;
  dest = payload;
  if (count_dest != nullptr) {
    return CountPackedVarints(payload, *count_dest);
  }
  return payload.empty() || (static_cast<uint8_t>(payload.back()) & 0x80) == 0;
}

bool ParseFallbackProtoSeries(absl::string_view series_wire,
                              WireSeriesView& out,
                              uint64_t* absl_nullable max_end_ps_out) {
  google::protobuf::Arena arena;
  xprof::TraceEventSeries* fallback =
      google::protobuf::Arena::Create<xprof::TraceEventSeries>(&arena);
  if (!fallback->ParseFromString(series_wire)) return false;
  out.deltas_count = static_cast<size_t>(fallback->deltas_size());

  uint64_t current_ts_ps = 0;
  uint64_t local_min_ts_ps = std::numeric_limits<uint64_t>::max();
  uint64_t local_max_end_ps = 0;
  bool is_monotonic = true;
  const int num_deltas = fallback->deltas_size();
  for (int i = 0; i < num_deltas; ++i) {
    const int64_t signed_delta_ps = static_cast<int64_t>(fallback->deltas(i));
    current_ts_ps = ApplySignedDeltaPs(current_ts_ps, signed_delta_ps);
    if (signed_delta_ps < 0 || current_ts_ps >= kMaxExactTimestampPs) {
      is_monotonic = false;
    }
    const uint64_t raw_dur_ps =
        i < fallback->durations_size() ? fallback->durations(i) : 0ULL;
    if (!duration_phase::IsBeginOrCancel(raw_dur_ps)) {
      local_min_ts_ps = std::min(local_min_ts_ps, current_ts_ps);
      const uint64_t dur_ps = duration_phase::StripPhaseBits(raw_dur_ps);
      local_max_end_ps = std::max(local_max_end_ps, current_ts_ps + dur_ps);
    }
  }
  out.has_min_ts_ps = (local_min_ts_ps != std::numeric_limits<uint64_t>::max());
  out.min_ts_ps = out.has_min_ts_ps ? local_min_ts_ps : 0;
  out.last_ts_ps = current_ts_ps;
  out.max_end_ps = local_max_end_ps;
  out.is_monotonic_non_negative = is_monotonic;
  if (max_end_ps_out != nullptr) {
    *max_end_ps_out = std::max(*max_end_ps_out, local_max_end_ps);
  }
  return true;
}

bool ScanScalarDeltaRange(const uint8_t* start, const uint8_t* limit,
                          const uint8_t* buf_end, size_t& count,
                          uint64_t& max_ts_bound, const uint8_t*& next_ptr) {
  WireByteCursor cursor(
      absl::string_view(reinterpret_cast<const char*>(start),
                        static_cast<size_t>(buf_end - start)));
  while (cursor.ptr < limit) {
    uint64_t delta = 0;
    if (!cursor.ReadVarint64(delta)) return false;
    if (static_cast<int64_t>(delta) < 0 ||
        delta >= kMaxExactTimestampPs - max_ts_bound) {
      return false;
    }
    max_ts_bound += delta;
    ++count;
  }
  next_ptr = cursor.ptr;
  return true;
}

bool TryScanMonotonicDeltasSwar(WireSeriesView& out) {
  // If the first event is a `Begin` or `Cancel` split piece, fall back to the
  // scalar scan so `min_ts_ps` skips non-closing split pieces. When the first
  // event is non-Begin/non-Cancel and deltas are monotonic non-negative,
  // `first_delta` is guaranteed to be the true minimum timestamp.
  if (!out.durations_bytes.empty()) {
    WireByteCursor first_dur_cur(out.durations_bytes);
    uint64_t first_dur = 0;
    if (!first_dur_cur.ReadVarint64(first_dur) ||
        duration_phase::IsBeginOrCancel(first_dur)) {
      return false;
    }
  }
  WireByteCursor first_cur(out.deltas_bytes);
  uint64_t first_delta = 0;
  if (!first_cur.ReadVarint64(first_delta)) return false;
  if (ABSL_PREDICT_FALSE(static_cast<int64_t>(first_delta) < 0 ||
                         first_delta >= kMaxExactTimestampPs)) {
    return false;
  }

  const uint8_t* ptr = first_cur.ptr;
  const uint8_t* const end = first_cur.end;
  size_t count = 1;
  int prev_tail_cont = 0;
  uint64_t max_ts_bound = first_delta;

  for (;;) {
    // NOMUTANTS(ROR): Exact 8-byte tail produces the identical result via
    // ScanScalarDeltaRange below.
    if (end - ptr < 8) break;
    uint64_t word = 0;
    std::memcpy(&word, ptr, sizeof(uint64_t));
    const uint64_t cont = word & 0x8080808080808080ULL;
    const uint64_t term_mask = ~word & 0x8080808080808080ULL;
    const uint64_t cont2 = cont & (cont >> 8);
    // NOMUTANTS(AOR): Non-zero test `(cont2 & (cont2 >> 16)) != 0` is
    // shift-direction invariant across all 64-bit bitmasks.
    const uint64_t cont4 = cont2 & (cont2 >> 16);
    const int lead_cont =
        term_mask != 0 ? (absl::countr_zero(term_mask) >> 3) : 8;
    if (ABSL_PREDICT_FALSE(cont4 != 0 || prev_tail_cont + lead_cont >= 4)) {
      if (!ScanScalarDeltaRange(ptr - prev_tail_cont, ptr + 8, end, count,
                                max_ts_bound, ptr)) {
        return false;
      }
      prev_tail_cont = 0;
      continue;
    }

    count += static_cast<size_t>(absl::popcount(term_mask));
    const uint64_t cont3 = cont2 & (cont >> 16);
    const bool has_4byte = (cont3 != 0) || (prev_tail_cont + lead_cont == 3);
    // Worst-case per-word sum when `prev_tail_cont == 3` and `lead_cont == 0`
    // terminates two 4-byte varints and one 3-byte varint: 2^29 + 2^21 - 3.
    const uint64_t word_bound =
        has_4byte ? ((uint64_t{1} << 29) + (uint64_t{1} << 21))
                  : (uint64_t{1} << 23);
    if (ABSL_PREDICT_FALSE(word_bound >= kMaxExactTimestampPs - max_ts_bound)) {
      return false;
    }
    max_ts_bound += word_bound;
    prev_tail_cont = absl::countl_zero(term_mask) >> 3;
    ptr += 8;
  }

  // `AssignPackedField` ensures `deltas_bytes.back()` has MSB == 0, so
  // `ptr == end` implies `prev_tail_cont == 0` and 0 iterations below.
  if (!ScanScalarDeltaRange(ptr - prev_tail_cont, end, end, count, max_ts_bound,
                            ptr)) {
    return false;
  }

  out.deltas_count = count;
  out.min_ts_ps = first_delta;
  out.has_min_ts_ps = true;
  out.last_ts_ps = (count == 1) ? first_delta : 0;
  out.has_last_ts_ps = (count == 1);
  return true;
}

}  // namespace

namespace wire_internal {

bool ReadVarint64Slow(const uint8_t*& ptr, const uint8_t* end, uint64_t& out) {
  uint64_t result = 0;
  int shift = 0;
  while (ptr < end) {
    const uint8_t byte = *ptr++;
    if (shift == 63) {
      if (byte > 1) return false;
      out = result | (static_cast<uint64_t>(byte) << 63);
      return true;
    }
    result |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
    if ((byte & 0x80) == 0) {
      out = result;
      return true;
    }
    shift += 7;
  }
  return false;
}

bool ReadVarint32Slow(const uint8_t*& ptr, const uint8_t* end, uint32_t& out) {
  uint64_t val = 0;
  if (!ReadVarint64Slow(ptr, end, val) ||
      val > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  out = static_cast<uint32_t>(val);
  return true;
}

}  // namespace wire_internal

bool WireByteCursor::SkipWireValue(int wire_type) {
  switch (wire_type) {
    case 0: {
      uint64_t ignored = 0;
      return ReadVarint64(ignored);
    }
    case 1:
      if (end - ptr < 8) return false;
      ptr += 8;
      return true;
    case 2: {
      absl::string_view ignored;
      return ReadLengthDelimited(ignored);
    }
    case 5:
      if (end - ptr < 4) return false;
      ptr += 4;
      return true;
    default:
      return false;
  }
}

bool WireByteCursor::ReadNextEventMetadataPayload(absl::string_view& out) {
  while (!empty()) {
    uint32_t tag = 0;
    if (!ReadVarint32(tag)) return false;
    const int field_num = static_cast<int>(tag >> 3);
    const int wire_type = static_cast<int>(tag & 7);
    if (field_num == 5 && wire_type == 2) return ReadLengthDelimited(out);
    if (!SkipWireValue(wire_type)) return false;
  }
  return false;
}

bool CountPackedVarints(absl::string_view bytes, size_t& count_out) {
  count_out = 0;
  if (bytes.empty()) return true;
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(bytes.data());
  const uint8_t* const end = ptr + bytes.size();
  if ((*(end - 1) & 0x80) != 0) return false;
  size_t count = 0;
  int cont_bytes = 0;
  for (; ptr < end; ++ptr) {
    if ((*ptr & 0x80) == 0) {
      if (cont_bytes == 9 && *ptr > 1) return false;
      ++count;
      cont_bytes = 0;
    } else if (++cont_bytes >= 10) {
      return false;
    }
  }
  count_out = count;
  return true;
}

bool SplitSerializedTraceDataResponse(
    absl::string_view serialized_proto,
    std::vector<absl::string_view>& complete_event_slices_out,
    std::string& non_complete_wire_out,
    std::vector<absl::string_view>* absl_nullable async_event_slices_out) {
  complete_event_slices_out.clear();
  if (async_event_slices_out != nullptr) async_event_slices_out->clear();
  non_complete_wire_out.clear();
  WireByteCursor cursor(serialized_proto);
  while (!cursor.empty()) {
    const uint8_t* const record_start = cursor.ptr;
    uint32_t tag = 0;
    if (!cursor.ReadVarint32(tag)) return false;
    const int field_num = static_cast<int>(tag >> 3);
    const int wire_type = static_cast<int>(tag & 7);
    if (field_num == 0) return false;
    if (field_num == 1 && wire_type == 2) {
      absl::string_view payload;
      if (!cursor.ReadLengthDelimited(payload)) return false;
      complete_event_slices_out.push_back(payload);
    } else if (async_event_slices_out != nullptr && field_num == 3 &&
               wire_type == 2) {
      absl::string_view payload;
      if (!cursor.ReadLengthDelimited(payload)) return false;
      async_event_slices_out->push_back(payload);
    } else {
      if (!cursor.SkipWireValue(wire_type)) return false;
      non_complete_wire_out.append(
          reinterpret_cast<const char*>(record_start),
          static_cast<size_t>(cursor.ptr - record_start));
    }
  }
  return true;
}

IncrementalWireSplitter::IncrementalWireSplitter(
    std::string& non_complete_wire,
    std::vector<OwnedWireSliceBuffer>& field1_buffers,
    std::vector<OwnedWireSliceBuffer>& field3_buffers,
    size_t max_total_decompressed_bytes, size_t max_slice_count)
    : non_complete_wire_(non_complete_wire),
      field1_buffers_(field1_buffers),
      field3_buffers_(field3_buffers),
      max_total_decompressed_bytes_(max_total_decompressed_bytes),
      max_slice_count_(max_slice_count) {}

IncrementalWireSplitter::VarintStatus
IncrementalWireSplitter::ConsumeVarintByte(uint8_t byte, uint64_t& value_out) {
  if (varint_len_ == 9 && byte > 1) {
    return VarintStatus::kOverflow;
  }
  varint_buf_[varint_len_++] = byte;
  if ((byte & 0x80) != 0) {
    return VarintStatus::kIncomplete;
  }
  uint64_t val = 0;
  int shift = 0;
  for (int i = 0; i < varint_len_; ++i) {
    val |= static_cast<uint64_t>(varint_buf_[i] & 0x7F) << shift;
    shift += 7;
  }
  value_out = val;
  return VarintStatus::kComplete;
}

void IncrementalWireSplitter::FlushVarintToNonComplete() {
  non_complete_wire_.append(reinterpret_cast<const char*>(varint_buf_.data()),
                            varint_len_);
  varint_len_ = 0;
}

bool IncrementalWireSplitter::OnChunk(absl::string_view chunk) {
  if (chunk.size() > max_total_decompressed_bytes_ - total_received_bytes_) {
    return false;
  }
  total_received_bytes_ += chunk.size();
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(chunk.data());
  const uint8_t* const end = ptr + chunk.size();

  while (ptr < end) {
    switch (state_) {
      case State::kReadTag: {
        uint64_t val = 0;
        const VarintStatus status = ConsumeVarintByte(*ptr++, val);
        if (status == VarintStatus::kOverflow) {
          return false;
        }
        if (status == VarintStatus::kIncomplete) {
          break;
        }
        if (val > std::numeric_limits<uint32_t>::max()) {
          return false;
        }
        const uint32_t tag = static_cast<uint32_t>(val);
        const uint32_t field_num = tag >> 3;
        const uint32_t wire_type = tag & 7;
        if (field_num == 0 || wire_type == 3 || wire_type == 4 ||
            wire_type >= 6) {
          return false;
        }

        if (field_num == 1 || field_num == 3) {
          if (wire_type != 2) {
            return false;
          }
          active_slice_buffers_ =
              (field_num == 1) ? &field1_buffers_ : &field3_buffers_;
          varint_len_ = 0;
          state_ = State::kReadSlicedFieldLength;
        } else {
          FlushVarintToNonComplete();
          if (wire_type == 0) {
            state_ = State::kReadNonField1Varint;
          } else if (wire_type == 1) {
            fixed_bytes_remaining_ = 8;
            state_ = State::kReadNonField1Fixed;
          } else if (wire_type == 2) {
            state_ = State::kReadNonField1Length;
          } else {
            // wire_type == 5 (3, 4, 6, 7 rejected above).
            fixed_bytes_remaining_ = 4;
            state_ = State::kReadNonField1Fixed;
          }
        }
        break;
      }

      case State::kReadSlicedFieldLength: {
        uint64_t val = 0;
        const VarintStatus status = ConsumeVarintByte(*ptr++, val);
        if (status == VarintStatus::kOverflow) {
          return false;
        }
        if (status == VarintStatus::kIncomplete) {
          break;
        }
        if (val > static_cast<uint64_t>(RemainingBudget(ptr, end))) {
          return false;
        }
        if (field1_buffers_.size() + field3_buffers_.size() >=
            max_slice_count_) {
          return false;
        }
        const size_t len = static_cast<size_t>(val);
        varint_len_ = 0;
        sliced_payload_len_ = len;
        sliced_payload_pos_ = 0;
        if (len == 0) {
          active_slice_buffers_->emplace_back();
          state_ = State::kReadTag;
        } else if (len <= kMaxEagerSliceAllocBytes) {
          using_large_slice_staging_ = false;
          active_slice_buffers_->emplace_back();
          OwnedWireSliceBuffer::RawByteBuffer& buf =
              std::get<OwnedWireSliceBuffer::RawByteBuffer>(
                  active_slice_buffers_->back().storage);
          buf.size = len;
          buf.data = absl::make_unique_for_overwrite<char[]>(len);
          state_ = State::kReadSlicedFieldPayload;
        } else {
          // Avoid eagerly allocating up to 2 GiB from an untrusted length
          // varint before payload bytes arrive; grow staging incrementally
          // as decompressed bytes stream in.
          using_large_slice_staging_ = true;
          large_slice_staging_.clear();
          state_ = State::kReadSlicedFieldPayload;
        }
        break;
      }

      case State::kReadSlicedFieldPayload: {
        const size_t available = static_cast<size_t>(end - ptr);
        const size_t needed = sliced_payload_len_ - sliced_payload_pos_;
        const size_t to_copy = std::min(available, needed);
        if (using_large_slice_staging_) {
          large_slice_staging_.append(reinterpret_cast<const char*>(ptr),
                                      to_copy);
        } else {
          OwnedWireSliceBuffer::RawByteBuffer& buf =
              std::get<OwnedWireSliceBuffer::RawByteBuffer>(
                  active_slice_buffers_->back().storage);
          std::memcpy(buf.data.get() + sliced_payload_pos_, ptr, to_copy);
        }
        ptr += to_copy;
        sliced_payload_pos_ += to_copy;
        if (sliced_payload_pos_ == sliced_payload_len_) {
          if (using_large_slice_staging_) {
            OwnedWireSliceBuffer slice_buf;
            slice_buf.storage.emplace<std::string>(
                std::move(large_slice_staging_));
            active_slice_buffers_->push_back(std::move(slice_buf));
            large_slice_staging_.clear();
            using_large_slice_staging_ = false;
          }
          state_ = State::kReadTag;
        }
        break;
      }

      case State::kReadNonField1Varint: {
        uint64_t unused_val = 0;
        const VarintStatus status = ConsumeVarintByte(*ptr++, unused_val);
        if (status == VarintStatus::kOverflow) {
          return false;
        }
        if (status == VarintStatus::kComplete) {
          FlushVarintToNonComplete();
          state_ = State::kReadTag;
        }
        break;
      }

      case State::kReadNonField1Fixed: {
        const size_t available = static_cast<size_t>(end - ptr);
        const size_t to_copy = std::min(available, fixed_bytes_remaining_);
        non_complete_wire_.append(reinterpret_cast<const char*>(ptr), to_copy);
        ptr += to_copy;
        fixed_bytes_remaining_ -= to_copy;
        if (fixed_bytes_remaining_ == 0) {
          state_ = State::kReadTag;
        }
        break;
      }

      case State::kReadNonField1Length: {
        uint64_t val = 0;
        const VarintStatus status = ConsumeVarintByte(*ptr++, val);
        if (status == VarintStatus::kOverflow) {
          return false;
        }
        if (status == VarintStatus::kIncomplete) {
          break;
        }
        if (val > static_cast<uint64_t>(RemainingBudget(ptr, end))) {
          return false;
        }
        FlushVarintToNonComplete();
        non_field1_payload_len_ = static_cast<size_t>(val);
        non_field1_payload_pos_ = 0;
        state_ = (non_field1_payload_len_ == 0) ? State::kReadTag
                                                : State::kReadNonField1Payload;
        break;
      }

      default: {  // State::kReadNonField1Payload
        const size_t available = static_cast<size_t>(end - ptr);
        const size_t needed = non_field1_payload_len_ - non_field1_payload_pos_;
        const size_t to_copy = std::min(available, needed);
        non_complete_wire_.append(reinterpret_cast<const char*>(ptr), to_copy);
        ptr += to_copy;
        non_field1_payload_pos_ += to_copy;
        if (non_field1_payload_pos_ == non_field1_payload_len_) {
          state_ = State::kReadTag;
        }
        break;
      }
    }
  }
  return true;
}

bool ParseWireEventMetadataSlice(absl::string_view slice,
                                 WireEventMetadata& out) {
  out = WireEventMetadata{};
  WireByteCursor cursor(slice);
  while (!cursor.empty()) {
    uint32_t tag = 0;
    if (!cursor.ReadVarint32(tag)) return false;
    const int field_num = static_cast<int>(tag >> 3);
    const int wire_type = static_cast<int>(tag & 7);
    if (field_num == 0) return false;

    switch (field_num) {
      case 1:
        if (!ReadVarint64Field(cursor, wire_type, out.flow_id)) return false;
        out.has_flow_id = true;
        break;
      case 2:
        if (!ReadVarint32Field(cursor, wire_type, out.flow_category)) {
          return false;
        }
        break;
      case 3: {
        uint64_t raw_group_id = 0;
        if (!ReadVarint64Field(cursor, wire_type, raw_group_id)) return false;
        if (raw_group_id != 0) {
          out.group_id = static_cast<int64_t>(raw_group_id);
        }
        break;
      }
      case 4:
        if (!ReadVarint32Field(cursor, wire_type, out.serial)) return false;
        break;
      case 5: {
        uint64_t bits = 0;
        if (wire_type != 1 || !cursor.ReadFixed64(bits)) return false;
        std::memcpy(&out.counter_value_double, &bits, sizeof(double));
        out.counter_value_uint64 = 0;
        out.has_counter_double = true;
        out.has_counter_uint64 = false;
        break;
      }
      case 6:
        if (!ReadVarint64Field(cursor, wire_type, out.counter_value_uint64)) {
          return false;
        }
        out.counter_value_double = 0.0;
        out.has_counter_uint64 = true;
        out.has_counter_double = false;
        break;
      case 7:
        if (!ReadNonNegativeInt32Field(cursor, wire_type, out.hlo_op_ref)) {
          return false;
        }
        out.has_hlo_op_ref = true;
        break;
      case 8:
        if (!ReadNonNegativeInt32Field(cursor, wire_type, out.hlo_module_ref)) {
          return false;
        }
        out.has_hlo_module_ref = true;
        break;
      default:
        if (!cursor.SkipWireValue(wire_type)) return false;
        break;
    }
  }
  return true;
}

bool TryParseWireSeriesView(absl::string_view series_wire, WireSeriesView& out,
                            uint64_t* absl_nullable max_end_ps_out,
                            WireSeriesScanMode scan_mode) {
  out = WireSeriesView{};
  out.series_wire = series_wire;

  WireByteCursor cursor(series_wire);
  uint32_t seen_packed_mask = 0;

  while (!cursor.empty()) {
    uint32_t tag = 0;
    if (!cursor.ReadVarint32(tag)) return false;
    const int field_num = static_cast<int>(tag >> 3);
    const int wire_type = static_cast<int>(tag & 7);

    if (wire_type != 2) {
      out.can_stream_directly = false;
      if (!cursor.SkipWireValue(wire_type)) return false;
      continue;
    }

    absl::string_view payload;
    if (!cursor.ReadLengthDelimited(payload)) return false;
    const auto assign = [&](absl::string_view& dst,
                            size_t* absl_nullable count_dst = nullptr) {
      return AssignPackedField(field_num, payload, seen_packed_mask,
                               out.can_stream_directly, dst, count_dst);
    };

    switch (field_num) {
      case 1:
        if (!MergeWireSeriesMetadataSlice(payload, out)) return false;
        break;
      case 2:
        if (!assign(out.deltas_bytes)) return false;
        break;
      case 3:
        if (!assign(out.durations_bytes)) return false;
        break;
      case 4:
        if (!assign(out.name_refs_bytes)) return false;
        break;
      case 5: {
        if (max_end_ps_out != nullptr) {
          WireEventMetadata meta;
          if (!ParseWireEventMetadataSlice(payload, meta)) return false;
        }
        ++out.event_metadata_count;
        break;
      }
      case 6:
        if (!assign(out.event_metadata_indices_bytes,
                    &out.event_metadata_indices_count)) {
          return false;
        }
        break;
      case 7:
        if (!assign(out.group_id_run_values_bytes,
                    &out.group_id_run_values_count)) {
          return false;
        }
        break;
      case 8:
        if (!assign(out.group_id_run_lengths_bytes,
                    &out.group_id_run_lengths_count)) {
          return false;
        }
        break;
      default:
        out.can_stream_directly = false;
        break;
    }
  }

  if (!out.can_stream_directly) {
    return ParseFallbackProtoSeries(series_wire, out, max_end_ps_out);
  }

  if (max_end_ps_out == nullptr &&
      scan_mode == WireSeriesScanMode::kDeferLastTsPs &&
      !out.deltas_bytes.empty() && TryScanMonotonicDeltasSwar(out)) {
    return true;
  }

  WireByteCursor deltas_cur(out.deltas_bytes);
  WireByteCursor durations_cur(out.durations_bytes);
  uint64_t current_ts_ps = 0;
  uint64_t local_min_ts_ps = std::numeric_limits<uint64_t>::max();
  uint64_t local_max_end_ps = 0;
  bool is_monotonic = true;

  while (!deltas_cur.empty()) {
    uint64_t delta_ps = 0;
    if (!deltas_cur.ReadVarint64(delta_ps)) return false;
    const int64_t signed_delta_ps = static_cast<int64_t>(delta_ps);
    current_ts_ps = ApplySignedDeltaPs(current_ts_ps, signed_delta_ps);
    if (signed_delta_ps < 0 || current_ts_ps >= kMaxExactTimestampPs) {
      is_monotonic = false;
    }
    ++out.deltas_count;

    uint64_t raw_dur_ps = 0;
    if (!durations_cur.empty() && !durations_cur.ReadVarint64(raw_dur_ps)) {
      return false;
    }
    if (!duration_phase::IsBeginOrCancel(raw_dur_ps)) {
      local_min_ts_ps = std::min(local_min_ts_ps, current_ts_ps);
      if (max_end_ps_out != nullptr) {
        const uint64_t end_ps =
            current_ts_ps + duration_phase::StripPhaseBits(raw_dur_ps);
        local_max_end_ps = std::max(local_max_end_ps, end_ps);
      }
    }
  }

  if (max_end_ps_out != nullptr) {
    out.max_end_ps = local_max_end_ps;
    *max_end_ps_out = std::max(*max_end_ps_out, local_max_end_ps);
  }

  out.has_min_ts_ps = (local_min_ts_ps != std::numeric_limits<uint64_t>::max());
  out.min_ts_ps = out.has_min_ts_ps ? local_min_ts_ps : 0;
  out.last_ts_ps = current_ts_ps;
  out.is_monotonic_non_negative = is_monotonic;
  return true;
}

uint64_t EnsureSeriesLastTsPs(const WireSeriesView& view) {
  if (view.has_last_ts_ps) return view.last_ts_ps;
  WireByteCursor deltas_cur(view.deltas_bytes);
  uint64_t current_ts_ps = 0;
  while (!deltas_cur.empty()) {
    uint64_t delta_ps = 0;
    if (!deltas_cur.ReadVarint64(delta_ps)) break;
    current_ts_ps =
        ApplySignedDeltaPs(current_ts_ps, static_cast<int64_t>(delta_ps));
  }
  view.last_ts_ps = current_ts_ps;
  view.has_last_ts_ps = true;
  return current_ts_ps;
}

WireSeriesCursor::WireSeriesCursor(const WireSeriesView& view) { Init(view); }

WireSeriesCursor::WireSeriesCursor(absl::string_view series_wire) {
  if (TryParseWireSeriesView(series_wire, owned_view_)) Init(owned_view_);
}

void WireSeriesCursor::Init(const WireSeriesView& view) {
  if (!view.can_stream_directly) return;
  view_ = &view;
  deltas_cur_ = WireByteCursor(view.deltas_bytes);
  durations_cur_ = WireByteCursor(view.durations_bytes);
  name_refs_cur_ = WireByteCursor(view.name_refs_bytes);
  meta_indices_cur_ = WireByteCursor(view.event_metadata_indices_bytes);
  rle_values_cur_ = WireByteCursor(view.group_id_run_values_bytes);
  rle_lengths_cur_ = WireByteCursor(view.group_id_run_lengths_bytes);
  meta_msg_cur_ = WireByteCursor(view.series_wire);
  has_sparse_metadata_ = (view.event_metadata_indices_count > 0);
  sparse_meta_count_ =
      std::min(view.event_metadata_indices_count, view.event_metadata_count);
  has_rle_group_ids_ =
      (view.group_id_run_values_count > 0 &&
       view.group_id_run_values_count == view.group_id_run_lengths_count);
  if (has_sparse_metadata_ && sparse_meta_count_ > 0 &&
      !meta_indices_cur_.ReadVarintInt32(current_sparse_meta_idx_)) {
    view_ = nullptr;
    return;
  }
  if (has_rle_group_ids_) ReadNextRleRun();
}

bool WireSeriesCursor::ReadNextRleRun() {
  int32_t raw_len = 0;
  if (!rle_values_cur_.ReadVarint64(rle_val_raw_) ||
      !rle_lengths_cur_.ReadVarintInt32(raw_len)) {
    view_ = nullptr;
    return false;
  }
  // NOMUTANTS(ROR): raw_len == 0 yields 0u on both branches.
  rle_remaining_ = raw_len < 0 ? 0u : static_cast<uint32_t>(raw_len);
  return true;
}

bool WireSeriesCursor::AdvanceSparseMetadataIndex() {
  ++sparse_meta_cursor_;
  if (sparse_meta_cursor_ < sparse_meta_count_ &&
      !meta_indices_cur_.ReadVarintInt32(current_sparse_meta_idx_)) {
    view_ = nullptr;
    return false;
  }
  return true;
}

bool WireSeriesCursor::ReadNextMetadataPayload(
    WireEventMetadata* absl_nullable meta_out) {
  absl::string_view meta_payload;
  if (!meta_msg_cur_.ReadNextEventMetadataPayload(meta_payload) ||
      (meta_out != nullptr &&
       !ParseWireEventMetadataSlice(meta_payload, *meta_out))) {
    view_ = nullptr;
    return false;
  }
  return true;
}

bool WireSeriesCursor::ReadNext(uint64_t& delta_ps, uint64_t& dur_ps,
                                uint32_t& name_ref, int64_t& group_id,
                                WireEventMetadata* absl_nullable meta_out,
                                bool* absl_nullable has_meta_out) {
  if (!has_next()) return false;

  if (!deltas_cur_.ReadVarint64(delta_ps)) {
    view_ = nullptr;
    return false;
  }

  dur_ps = 0;
  if (!durations_cur_.empty() && !durations_cur_.ReadVarint64(dur_ps)) {
    view_ = nullptr;
    return false;
  }

  name_ref = view_->series_name_ref;
  if (!name_refs_cur_.empty() && !name_refs_cur_.ReadVarint32(name_ref)) {
    view_ = nullptr;
    return false;
  }

  group_id = -1;
  if (has_rle_group_ids_) {
    while (rle_remaining_ == 0 &&
           rle_idx_ + 1 < view_->group_id_run_lengths_count) {
      ++rle_idx_;
      if (!ReadNextRleRun()) return false;
    }
    if (rle_remaining_ > 0) {
      const int64_t rle_group_id = static_cast<int64_t>(rle_val_raw_);
      if (rle_group_id >= 0) group_id = rle_group_id;
      --rle_remaining_;
    }
  }

  bool has_meta = false;
  if (has_sparse_metadata_) {
    const int64_t target_idx = static_cast<int64_t>(event_idx_);
    while (sparse_meta_cursor_ < sparse_meta_count_ &&
           static_cast<int64_t>(current_sparse_meta_idx_) < target_idx) {
      if (!ReadNextMetadataPayload(/*meta_out=*/nullptr) ||
          !AdvanceSparseMetadataIndex()) {
        return false;
      }
    }
    if (sparse_meta_cursor_ < sparse_meta_count_ &&
        static_cast<int64_t>(current_sparse_meta_idx_) == target_idx) {
      if (!ReadNextMetadataPayload(meta_out) || !AdvanceSparseMetadataIndex()) {
        return false;
      }
      has_meta = true;
    }
  } else if (event_idx_ < view_->event_metadata_count) {
    if (!ReadNextMetadataPayload(meta_out)) return false;
    has_meta = true;
  }

  if (has_meta_out != nullptr) {
    *has_meta_out = has_meta;
  } else if (!has_meta && meta_out != nullptr) {
    *meta_out = WireEventMetadata{};
  }

  ++event_idx_;
  return true;
}

}  // namespace traceviewer
