#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::IsFalse;
using ::testing::IsTrue;

std::string EncodeVarint(uint64_t val) {
  std::string out;
  while (val >= 0x80) {
    out.push_back(static_cast<char>((val & 0x7F) | 0x80));
    val >>= 7;
  }
  out.push_back(static_cast<char>(val));
  return out;
}

std::string EncodeSignedVarint(int64_t val) {
  return EncodeVarint(static_cast<uint64_t>(val));
}

std::string EncodeTag(int field_num, int wire_type) {
  return EncodeVarint(static_cast<uint64_t>((field_num << 3) | wire_type));
}

std::string EncodeVarintField(int field_num, uint64_t val) {
  return EncodeTag(field_num, 0) + EncodeVarint(val);
}

std::string EncodeLdField(int field_num, absl::string_view payload) {
  std::string out = EncodeTag(field_num, 2) + EncodeVarint(payload.size());
  out.append(payload.data(), payload.size());
  return out;
}

std::string EncodeFixed64Field(int field_num, uint64_t bits) {
  std::string out = EncodeTag(field_num, 1);
  out.append(reinterpret_cast<const char*>(&bits), sizeof(uint64_t));
  return out;
}

std::string EncodeDoubleField(int field_num, double val) {
  uint64_t bits = 0;
  std::memcpy(&bits, &val, sizeof(double));
  return EncodeFixed64Field(field_num, bits);
}

std::string EncodeFixed32Field(int field_num, uint32_t bits) {
  std::string out = EncodeTag(field_num, 5);
  out.append(reinterpret_cast<const char*>(&bits), sizeof(uint32_t));
  return out;
}

struct DecodedWireEvent {
  uint64_t delta_ps = 0;
  uint64_t dur_ps = 0;
  uint32_t name_ref = 0;
  int64_t group_id = -1;
  WireEventMetadata meta;
  bool has_meta = false;
};

std::vector<DecodedWireEvent> ReadAllEvents(WireSeriesCursor& cursor) {
  std::vector<DecodedWireEvent> out;
  DecodedWireEvent ev;
  while (cursor.ReadNext(ev.delta_ps, ev.dur_ps, ev.name_ref, ev.group_id,
                         &ev.meta, &ev.has_meta)) {
    out.push_back(ev);
    ev = DecodedWireEvent{};
  }
  return out;
}

TEST(WireTraceReaderTest, ParseWireEventMetadataFieldsOneofNegativeAndSkip) {
  xprof::TraceEventMetadata proto;
  proto.set_flow_id(123456789ULL);
  proto.set_flow_category(42);
  proto.set_group_id(99);
  proto.set_serial(777);
  proto.set_counter_value_double(3.14159);
  proto.set_hlo_op_ref(55);
  proto.set_hlo_module_ref(66);

  WireEventMetadata out;
  ASSERT_TRUE(ParseWireEventMetadataSlice(proto.SerializeAsString(), out));
  EXPECT_THAT(
      out,
      AllOf(Field(&WireEventMetadata::has_flow_id, IsTrue()),
            Field(&WireEventMetadata::flow_id, Eq(123456789ULL)),
            Field(&WireEventMetadata::flow_category, Eq(42u)),
            Field(&WireEventMetadata::group_id, Eq(99)),
            Field(&WireEventMetadata::serial, Eq(777u)),
            Field(&WireEventMetadata::has_counter_double, IsTrue()),
            Field(&WireEventMetadata::has_counter_uint64, IsFalse()),
            Field(&WireEventMetadata::counter_value_double, DoubleEq(3.14159)),
            Field(&WireEventMetadata::has_hlo_op_ref, IsTrue()),
            Field(&WireEventMetadata::hlo_op_ref, Eq(55u)),
            Field(&WireEventMetadata::has_hlo_module_ref, IsTrue()),
            Field(&WireEventMetadata::hlo_module_ref, Eq(66u))));

  // Real protobuf negative int32 refs (10-byte sign-extended varints) clamp to
  // 0.
  xprof::TraceEventMetadata neg_proto;
  neg_proto.set_hlo_op_ref(-1);
  neg_proto.set_hlo_module_ref(-5);
  ASSERT_TRUE(ParseWireEventMetadataSlice(neg_proto.SerializeAsString(), out));
  EXPECT_TRUE(out.has_hlo_op_ref);
  EXPECT_EQ(out.hlo_op_ref, 0u);
  EXPECT_TRUE(out.has_hlo_module_ref);
  EXPECT_EQ(out.hlo_module_ref, 0u);

  // Oneof counter_value_uint64 / double last-wins in both orders.
  ASSERT_TRUE(ParseWireEventMetadataSlice(
      EncodeDoubleField(5, 1.0) + EncodeVarintField(6, 42), out));
  EXPECT_FALSE(out.has_counter_double);
  EXPECT_TRUE(out.has_counter_uint64);
  EXPECT_EQ(out.counter_value_uint64, 42ULL);
  EXPECT_THAT(out.counter_value_double, DoubleEq(0.0));

  ASSERT_TRUE(ParseWireEventMetadataSlice(
      EncodeVarintField(6, 42) + EncodeDoubleField(5, 2.5), out));
  EXPECT_TRUE(out.has_counter_double);
  EXPECT_FALSE(out.has_counter_uint64);
  EXPECT_THAT(out.counter_value_double, DoubleEq(2.5));
  EXPECT_EQ(out.counter_value_uint64, 0ULL);

  // Explicit group_id=0 leaves -1; non-zero sets group_id.
  ASSERT_TRUE(ParseWireEventMetadataSlice(EncodeVarintField(3, 0), out));
  EXPECT_EQ(out.group_id, -1);
  EXPECT_FALSE(out.has_flow_id);
  ASSERT_TRUE(ParseWireEventMetadataSlice(EncodeVarintField(3, 5), out));
  EXPECT_EQ(out.group_id, 5);

  // Unknown fields across all 4 skippable wire types + exact buffer-end skips.
  const std::string with_unknowns =
      EncodeVarintField(1, 10) + EncodeVarintField(99, 42) +
      EncodeFixed64Field(100, 0x0101010101010101ULL) +
      EncodeLdField(101, "foo") + EncodeFixed32Field(102, 0x02020202u) +
      EncodeVarintField(4, 999);
  ASSERT_TRUE(ParseWireEventMetadataSlice(with_unknowns, out));
  EXPECT_EQ(out.flow_id, 10ULL);
  EXPECT_EQ(out.serial, 999u);
  EXPECT_TRUE(ParseWireEventMetadataSlice(
      EncodeFixed64Field(100, 0x0101010101010101ULL), out));
  EXPECT_TRUE(
      ParseWireEventMetadataSlice(EncodeFixed32Field(102, 0x02020202u), out));
}

TEST(WireTraceReaderTest, ParseWireEventAndSeriesMetadataMergeAndCorruption) {
  WireEventMetadata ev_out;
  for (const std::string& wire : {
           std::string("\x80", 1),
           std::string("\x00", 1),
           std::string("\x00\x00", 2),
           EncodeTag(9, 3) + "\x01",
           EncodeTag(9, 4),
           EncodeTag(9, 6),
           EncodeTag(9, 7),
           EncodeTag(99, 0) + "\x80",
           EncodeTag(100, 1) + std::string(7, '\x01'),
           EncodeTag(100, 1) + EncodeVarintField(4, 9),
           EncodeTag(101, 2) + "\x80",
           EncodeTag(101, 2) + "\x0a\x01\x02",
           EncodeTag(102, 5) + std::string(3, '\x02'),
           EncodeTag(102, 5) + EncodeVarintField(4, 9),
       }) {
    EXPECT_FALSE(ParseWireEventMetadataSlice(wire, ev_out));
  }
  for (int field = 1; field <= 8; ++field) {
    const int wrong_wt = (field == 5) ? 0 : 1;
    EXPECT_FALSE(ParseWireEventMetadataSlice(
        EncodeTag(field, wrong_wt) + std::string(8, '\x00'), ev_out));
    const std::string trunc =
        (field == 5) ? std::string(7, '\x01') : std::string("\x80", 1);
    EXPECT_FALSE(ParseWireEventMetadataSlice(
        EncodeTag(field, field == 5 ? 1 : 0) + trunc, ev_out));
  }

  // Duplicate field-1 metadata submessages merge field-by-field on fast path.
  const std::string packed_merged_meta =
      EncodeLdField(1, EncodeVarintField(4, 77) + EncodeVarintField(2, 200) +
                           EncodeVarintField(99, 1)) +
      EncodeLdField(1, EncodeVarintField(1, 100) + EncodeVarintField(3, 300)) +
      EncodeLdField(2, EncodeVarint(50));
  WireSeriesView sm_view;
  ASSERT_TRUE(TryParseWireSeriesView(packed_merged_meta, sm_view));
  EXPECT_TRUE(sm_view.can_stream_directly);
  EXPECT_THAT(sm_view,
              AllOf(Field(&WireSeriesView::process_id, Eq(100u)),
                    Field(&WireSeriesView::thread_id, Eq(200u)),
                    Field(&WireSeriesView::series_name_ref, Eq(300u)),
                    Field(&WireSeriesView::has_event_stats_ref, IsTrue()),
                    Field(&WireSeriesView::event_stats_ref, Eq(77u)),
                    Field(&WireSeriesView::deltas_count, Eq(1u))));

  for (const std::string& wire : {
           std::string("\x80", 1),
           std::string("\x00", 1),
           std::string("\x00\x00", 2),
           EncodeTag(99, 0) + "\x80",
       }) {
    EXPECT_FALSE(TryParseWireSeriesView(EncodeLdField(1, wire), sm_view));
  }
  for (int field = 1; field <= 4; ++field) {
    EXPECT_FALSE(TryParseWireSeriesView(
        EncodeLdField(1, EncodeTag(field, 2) + "\x00"), sm_view));
    EXPECT_FALSE(TryParseWireSeriesView(
        EncodeLdField(1, EncodeTag(field, 0) + "\x80"), sm_view));
  }
}

TEST(WireTraceReaderTest, WireByteCursorVarintsFixedAndMetadataSkip) {
  uint64_t f64 = 0;
  const std::string s_f64_short(7, '\x01');
  const std::string s_f64_exact(8, '\x01');
  EXPECT_FALSE(WireByteCursor(s_f64_short).ReadFixed64(f64));
  EXPECT_TRUE(WireByteCursor(s_f64_exact).ReadFixed64(f64));
  EXPECT_EQ(f64, 0x0101010101010101ULL);

  uint32_t f32 = 0;
  const std::string s_f32_short(3, '\x02');
  const std::string s_f32_exact(4, '\x02');
  EXPECT_FALSE(WireByteCursor(s_f32_short).ReadFixed32(f32));
  WireByteCursor c_f32(s_f32_exact);
  ASSERT_TRUE(c_f32.ReadFixed32(f32));
  EXPECT_EQ(f32, 0x02020202u);
  EXPECT_TRUE(c_f32.empty());

  const std::string max_u64 =
      EncodeVarint(std::numeric_limits<uint64_t>::max());
  const std::string over_u64 = std::string(9, '\xff') + '\x02';
  const std::string nine_unterm(9, '\x80');
  uint64_t v64 = 0;
  WireByteCursor c_max(max_u64);
  ASSERT_TRUE(c_max.ReadVarint64(v64));
  EXPECT_EQ(v64, std::numeric_limits<uint64_t>::max());
  EXPECT_TRUE(c_max.empty());
  EXPECT_FALSE(WireByteCursor(over_u64).ReadVarint64(v64));
  EXPECT_FALSE(WireByteCursor("").ReadVarint64(v64));
  EXPECT_FALSE(WireByteCursor(nine_unterm).ReadVarint64(v64));

  size_t cnt = 99;
  const std::string cont_prefix("\x80", 1);
  EXPECT_TRUE(
      CountPackedVarints(absl::string_view(cont_prefix).substr(1), cnt));
  EXPECT_EQ(cnt, 0u);
  EXPECT_TRUE(CountPackedVarints(max_u64, cnt));
  EXPECT_EQ(cnt, 1u);
  EXPECT_FALSE(CountPackedVarints(over_u64, cnt));
  EXPECT_FALSE(CountPackedVarints(std::string(10, '\x80') + '\x00', cnt));
  EXPECT_FALSE(CountPackedVarints(cont_prefix, cnt));

  for (const uint32_t expected :
       {0u, 1u, 127u, 128u, 16383u, 16384u, 2097151u, 2097152u, 268435455u,
        268435456u, 2147483647u, 2147483648u, 4294967295u}) {
    const std::string exact = EncodeVarint(expected);
    WireByteCursor tail_cur(exact);
    uint32_t got = 0xDEADBEEFu;
    ASSERT_TRUE(tail_cur.ReadVarint32(got));
    EXPECT_EQ(got, expected);
    EXPECT_TRUE(tail_cur.empty());

    const std::string padded = exact + std::string(8, '\0');
    WireByteCursor fast_cur(padded);
    ASSERT_TRUE(fast_cur.ReadVarint32(got));
    EXPECT_EQ(got, expected);
    EXPECT_EQ(static_cast<size_t>(fast_cur.end - fast_cur.ptr), 8u);
  }
  uint32_t got32 = 99u;
  const std::string overlong_zero("\x80\x80\x80\x80\x80\x00", 6);
  EXPECT_TRUE(WireByteCursor(overlong_zero).ReadVarint32(got32));
  EXPECT_EQ(got32, 0u);
  for (const std::string& bad :
       {EncodeVarint(uint64_t{1} << 32), EncodeSignedVarint(-1),
        std::string(""), std::string("\x80", 1), std::string("\x80\x80", 2),
        std::string("\x80\x80\x80", 3), std::string("\x80\x80\x80\x80", 4),
        std::string("\x80\x80\x80\x80\x80", 5)}) {
    EXPECT_FALSE(WireByteCursor(bad).ReadVarint32(got32));
  }

  int32_t got_i32 = 0;
  for (const int32_t expected : {0, 1, -1, std::numeric_limits<int32_t>::min(),
                                 std::numeric_limits<int32_t>::max()}) {
    const std::string wire = EncodeSignedVarint(expected);
    WireByteCursor cur(wire);
    ASSERT_TRUE(cur.ReadVarintInt32(got_i32));
    EXPECT_EQ(got_i32, expected);
    EXPECT_TRUE(cur.empty());
  }
  EXPECT_FALSE(WireByteCursor(over_u64).ReadVarintInt32(got_i32));

  absl::string_view payload;
  const std::string skip_then_meta = EncodeVarintField(2, 1) +
                                     EncodeVarintField(5, 1) +
                                     EncodeLdField(5, "ok");
  WireByteCursor c_meta(skip_then_meta);
  ASSERT_TRUE(c_meta.ReadNextEventMetadataPayload(payload));
  EXPECT_EQ(payload, "ok");
  EXPECT_FALSE(c_meta.ReadNextEventMetadataPayload(payload));
  for (const std::string& bad : {EncodeVarintField(5, 1), cont_prefix,
                                 EncodeTag(2, 5) + EncodeLdField(5, "x")}) {
    EXPECT_FALSE(WireByteCursor(bad).ReadNextEventMetadataPayload(payload));
  }
}

TEST(WireTraceReaderTest, SplitSerializedTraceDataResponseValidAndMalformed) {
  const std::string resp_wire =
      EncodeLdField(1, "comp0") + EncodeLdField(3, "async0") +
      EncodeLdField(4, "other") + EncodeLdField(1, "comp1") +
      EncodeLdField(3, "async1");
  std::vector<absl::string_view> comp;
  std::vector<absl::string_view> async_slices;
  std::string non_comp;
  ASSERT_TRUE(SplitSerializedTraceDataResponse(resp_wire, comp, non_comp,
                                               &async_slices));
  EXPECT_THAT(comp, ElementsAre("comp0", "comp1"));
  EXPECT_THAT(async_slices, ElementsAre("async0", "async1"));
  EXPECT_EQ(non_comp, EncodeLdField(4, "other"));

  ASSERT_TRUE(
      SplitSerializedTraceDataResponse(resp_wire, comp, non_comp, nullptr));
  EXPECT_THAT(comp, ElementsAre("comp0", "comp1"));
  EXPECT_EQ(non_comp, EncodeLdField(3, "async0") + EncodeLdField(4, "other") +
                          EncodeLdField(3, "async1"));

  const std::string wrong_wt =
      EncodeVarintField(1, 7) + EncodeVarintField(3, 9);
  ASSERT_TRUE(SplitSerializedTraceDataResponse(wrong_wt, comp, non_comp,
                                               &async_slices));
  EXPECT_TRUE(comp.empty());
  EXPECT_TRUE(async_slices.empty());
  EXPECT_EQ(non_comp, wrong_wt);

  for (const std::string& bad :
       {std::string("\x80", 1), std::string("\x00", 1),
        std::string("\x00\x00", 2), EncodeTag(1, 2) + "\x05\x01",
        EncodeTag(3, 2) + "\x05\x01", EncodeTag(4, 7)}) {
    EXPECT_FALSE(
        SplitSerializedTraceDataResponse(bad, comp, non_comp, &async_slices));
  }
}

TEST(WireTraceReaderTest,
     WireSeriesCursorDecodesSparseNegativeInt32AndRejectsNonStreamable) {
  constexpr uint32_t kHighUint32GroupId = 0x80000001u;
  constexpr int64_t kLarge64BitGroupId = (int64_t{1} << 40) + 7;

  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(2);
  series.mutable_metadata()->set_name_ref(10);
  for (int i = 0; i < 3; ++i) {
    series.add_deltas(1000ULL * (i + 1));
    series.add_durations(500ULL + i * 250ULL);
    series.add_name_refs(11u + i);
  }
  // Real protobuf negative sparse index (-1) and RLE run length (-1).
  series.add_event_metadata_indices(-1);
  series.add_event_metadata()->set_serial(999);
  series.add_event_metadata_indices(1);
  xprof::TraceEventMetadata* m1 = series.add_event_metadata();
  m1->set_flow_id(888);
  m1->set_serial(1234);
  m1->set_group_id(kHighUint32GroupId);
  m1->set_hlo_op_ref(-1);

  for (const std::pair<int64_t, int32_t> rle :
       {std::pair<int64_t, int32_t>{77, -1},
        {kLarge64BitGroupId, 1},
        {-1, 2}}) {
    series.add_group_id_run_values(rle.first);
    series.add_group_id_run_lengths(rle.second);
  }

  const std::string wire = series.SerializeAsString();
  WireSeriesCursor cursor(wire);
  ASSERT_TRUE(cursor.valid());
  EXPECT_EQ(cursor.total_events(), 3u);
  EXPECT_EQ(cursor.remaining_events(), 3u);

  uint64_t d = 0;
  uint64_t dur = 0;
  uint32_t name = 0;
  int64_t gid = -1;
  bool has_meta = true;
  WireEventMetadata meta;
  meta.flow_id = 0xDEADBEEFULL;
  meta.serial = 9999u;
  meta.has_flow_id = true;

  ASSERT_TRUE(cursor.ReadNext(d, dur, name, gid, &meta, &has_meta));
  EXPECT_EQ(d, 1000u);
  EXPECT_EQ(dur, 500u);
  EXPECT_EQ(name, 11u);
  EXPECT_EQ(gid, kLarge64BitGroupId);
  EXPECT_FALSE(has_meta);
  EXPECT_EQ(meta.flow_id, 0xDEADBEEFULL);
  EXPECT_EQ(cursor.current_index(), 1u);
  EXPECT_EQ(cursor.remaining_events(), 2u);

  ASSERT_TRUE(cursor.ReadNext(d, dur, name, gid, &meta, &has_meta));
  EXPECT_EQ(d, 2000u);
  EXPECT_EQ(gid, -1);
  EXPECT_TRUE(has_meta);
  EXPECT_EQ(meta.flow_id, 888ULL);
  EXPECT_EQ(meta.serial, 1234u);
  EXPECT_EQ(meta.group_id, static_cast<int64_t>(kHighUint32GroupId));
  EXPECT_EQ(meta.hlo_op_ref, 0u);

  ASSERT_TRUE(cursor.ReadNext(d, dur, name, gid, &meta, nullptr));
  EXPECT_EQ(d, 3000u);
  EXPECT_EQ(meta.serial, 0u);
  EXPECT_FALSE(meta.has_flow_id);
  EXPECT_FALSE(cursor.has_next());
  EXPECT_EQ(cursor.remaining_events(), 0u);
  EXPECT_FALSE(cursor.ReadNext(d, dur, name));

  WireSeriesCursor simple_cur(wire);
  EXPECT_TRUE(simple_cur.ReadNext(d, dur, name));
  EXPECT_EQ(d, 1000u);

  // Invalid, unpacked, and split-packed series all yield valid() == false.
  for (const std::string& non_stream :
       {std::string("\x80", 1), EncodeVarintField(2, 100),
        EncodeLdField(2, "\x01") + EncodeLdField(2, "\x02")}) {
    WireSeriesCursor cur(non_stream);
    EXPECT_FALSE(cur.valid());
    EXPECT_FALSE(cur.has_next());
    EXPECT_EQ(cur.total_events(), 0u);
    EXPECT_EQ(cur.remaining_events(), 0u);
  }
}

TEST(WireTraceReaderTest, WireSeriesCursorDenseSparseEdgeCasesAndCorruption) {
  // Dense metadata, negative RLE length skip, fallback dur=0/series_name_ref.
  {
    xprof::TraceEventSeries s;
    s.mutable_metadata()->set_name_ref(42);
    for (uint64_t delta : {10ULL, 20ULL, 30ULL}) s.add_deltas(delta);
    for (const std::pair<int64_t, int32_t> rle :
         {std::pair<int64_t, int32_t>{0, 1}, {99, -2}, {7, 1}}) {
      s.add_group_id_run_values(rle.first);
      s.add_group_id_run_lengths(rle.second);
    }
    s.add_event_metadata()->set_serial(55);
    const std::string wire = s.SerializeAsString();
    WireSeriesCursor cur(wire);
    const std::vector<DecodedWireEvent> evs = ReadAllEvents(cur);
    ASSERT_EQ(evs.size(), 3u);
    EXPECT_EQ(evs[0].dur_ps, 0u);
    EXPECT_EQ(evs[0].name_ref, 42u);
    EXPECT_EQ(evs[0].group_id, 0);
    EXPECT_EQ(evs[0].meta.serial, 55u);
    EXPECT_EQ(evs[1].group_id, 7);
    EXPECT_FALSE(evs[1].has_meta);
    EXPECT_EQ(evs[2].group_id, -1);

    // Also exercise `has_meta_out == nullptr` when `has_meta == true` and
    // verify `dur_ps` is cleared to 0 when durations are absent.
    WireSeriesCursor cur_null_flag(wire);
    uint64_t d0 = 0;
    uint64_t dur0 = 999;
    uint32_t name0 = 0;
    int64_t gid0 = -1;
    WireEventMetadata m0;
    ASSERT_TRUE(cur_null_flag.ReadNext(d0, dur0, name0, gid0, &m0, nullptr));
    EXPECT_EQ(dur0, 0u);
    EXPECT_EQ(m0.serial, 55u);
  }

  // Duplicate sparse index 0 skip, mismatched RLE, 0 metadata msgs.
  {
    xprof::TraceEventSeries s;
    s.add_deltas(100);
    s.add_deltas(100);
    for (const std::pair<int, uint32_t> sm :
         {std::pair{0, 1u}, {0, 2u}, {1, 3u}}) {
      s.add_event_metadata_indices(sm.first);
      s.add_event_metadata()->set_serial(sm.second);
    }
    const std::string wire = s.SerializeAsString();
    WireSeriesCursor cur(wire);
    const std::vector<DecodedWireEvent> evs = ReadAllEvents(cur);
    ASSERT_EQ(evs.size(), 2u);
    EXPECT_EQ(evs[0].meta.serial, 1u);
    EXPECT_EQ(evs[1].meta.serial, 3u);

    const std::string mismatched_rle = EncodeLdField(2, "\x0a") +
                                       EncodeLdField(7, "\x05\x06") +
                                       EncodeLdField(8, "\x01");
    WireSeriesCursor cur_mm(mismatched_rle);
    const std::vector<DecodedWireEvent> mm = ReadAllEvents(cur_mm);
    ASSERT_EQ(mm.size(), 1u);
    EXPECT_EQ(mm[0].group_id, -1);

    WireSeriesView empty_sparse{.deltas_count = 1,
                                .event_metadata_indices_count = 1,
                                .deltas_bytes = "\x0a\x0b"};
    WireSeriesCursor cur_es(empty_sparse);
    const std::vector<DecodedWireEvent> es = ReadAllEvents(cur_es);
    ASSERT_EQ(es.size(), 1u);
    EXPECT_FALSE(es[0].has_meta);
  }

  for (const WireSeriesView& bad_init : {
           WireSeriesView{.deltas_count = 1,
                          .event_metadata_count = 1,
                          .event_metadata_indices_count = 1,
                          .event_metadata_indices_bytes = "\x80"},
           WireSeriesView{.deltas_count = 1,
                          .group_id_run_values_count = 1,
                          .group_id_run_lengths_count = 1,
                          .group_id_run_values_bytes = "\x80",
                          .group_id_run_lengths_bytes = "\x01"},
           WireSeriesView{.deltas_count = 1,
                          .group_id_run_values_count = 1,
                          .group_id_run_lengths_count = 1,
                          .group_id_run_values_bytes = "\x01",
                          .group_id_run_lengths_bytes = "\x80"},
       }) {
    EXPECT_FALSE(WireSeriesCursor(bad_init).valid());
  }

  // Mid-read corruption across every sub-cursor.
  const std::string one_meta = EncodeLdField(5, EncodeVarintField(4, 1));
  const std::string two_meta = one_meta + one_meta;
  const std::string bad_meta = EncodeLdField(5, "\x80");
  const absl::string_view z1("\x00", 1);
  const absl::string_view z2("\x00\x00", 2);
  const absl::string_view z_bad("\x00\x80", 2);
  const absl::string_view z2_bad("\x00\x00\x80", 3);
  const std::vector<std::pair<WireSeriesView, int>> corrupt_views = {
      {{.deltas_count = 2, .deltas_bytes = "\x80"}, 0},
      {{.deltas_count = 2,
        .deltas_bytes = "\x01\x01",
        .durations_bytes = "\x80"},
       0},
      {{.deltas_count = 2,
        .deltas_bytes = "\x01\x01",
        .name_refs_bytes = "\x80"},
       0},
      {{.deltas_count = 2,
        .group_id_run_values_count = 2,
        .group_id_run_lengths_count = 2,
        .deltas_bytes = "\x01\x01",
        .group_id_run_values_bytes = "\x01\x80",
        .group_id_run_lengths_bytes = "\x01\x01"},
       1},
      {{.deltas_count = 2,
        .group_id_run_values_count = 2,
        .group_id_run_lengths_count = 2,
        .deltas_bytes = "\x01\x01",
        .group_id_run_values_bytes = "\x01\x02",
        .group_id_run_lengths_bytes = "\x01\x80"},
       1},
      {{.deltas_count = 2,
        .event_metadata_count = 2,
        .event_metadata_indices_count = 2,
        .deltas_bytes = "\x01\x01",
        .event_metadata_indices_bytes = z2,
        .series_wire = one_meta},
       1},
      {{.deltas_count = 2,
        .event_metadata_count = 3,
        .event_metadata_indices_count = 3,
        .deltas_bytes = "\x01\x01",
        .event_metadata_indices_bytes = z2_bad,
        .series_wire = two_meta},
       1},
      {{.deltas_count = 2,
        .event_metadata_count = 1,
        .event_metadata_indices_count = 1,
        .deltas_bytes = "\x01\x01",
        .event_metadata_indices_bytes = z1,
        .series_wire = ""},
       0},
      {{.deltas_count = 2,
        .event_metadata_count = 1,
        .event_metadata_indices_count = 1,
        .deltas_bytes = "\x01\x01",
        .event_metadata_indices_bytes = z1,
        .series_wire = bad_meta},
       0},
      {{.deltas_count = 2,
        .event_metadata_count = 2,
        .event_metadata_indices_count = 2,
        .deltas_bytes = "\x01\x01",
        .event_metadata_indices_bytes = z_bad,
        .series_wire = one_meta},
       0},
      {{.deltas_count = 2,
        .event_metadata_count = 1,
        .deltas_bytes = "\x01\x01",
        .series_wire = ""},
       0},
      {{.deltas_count = 2,
        .event_metadata_count = 1,
        .deltas_bytes = "\x01\x01",
        .series_wire = bad_meta},
       0},
  };
  for (size_t idx = 0; idx < corrupt_views.size(); ++idx) {
    WireSeriesCursor cur(corrupt_views[idx].first);
    ASSERT_TRUE(cur.valid()) << "case=" << idx;
    EXPECT_EQ(ReadAllEvents(cur).size(),
              static_cast<size_t>(corrupt_views[idx].second))
        << "case=" << idx;
    EXPECT_FALSE(cur.has_next()) << "case=" << idx;
  }
}

TEST(WireTraceReaderTest, DurationPhaseHelpersAreExact) {
  constexpr uint64_t kBegin = 500ULL | duration_phase::kDurationPhaseBeginBit;
  constexpr uint64_t kEnd = 500ULL | duration_phase::kDurationPhaseEndBit;
  constexpr uint64_t kCancel = 500ULL | duration_phase::kDurationPhaseCancel;
  constexpr uint64_t kComplete = 500ULL;

  EXPECT_TRUE(duration_phase::IsBegin(kBegin));
  EXPECT_FALSE(duration_phase::IsEnd(kBegin));
  EXPECT_FALSE(duration_phase::IsCancel(kBegin));

  EXPECT_FALSE(duration_phase::IsBegin(kEnd));
  EXPECT_TRUE(duration_phase::IsEnd(kEnd));
  EXPECT_FALSE(duration_phase::IsCancel(kEnd));

  // A cancellation has both phase bits, but is neither a begin nor an end.
  EXPECT_FALSE(duration_phase::IsBegin(kCancel));
  EXPECT_FALSE(duration_phase::IsEnd(kCancel));
  EXPECT_TRUE(duration_phase::IsCancel(kCancel));
  EXPECT_EQ(duration_phase::StripPhaseBits(kCancel), 500ULL);

  EXPECT_FALSE(duration_phase::IsBegin(kComplete));
  EXPECT_FALSE(duration_phase::IsEnd(kComplete));
  EXPECT_FALSE(duration_phase::IsCancel(kComplete));
}

TEST(WireTraceReaderTest, TryParseWireSeriesViewPhaseBitsFallbackAndErrors) {
  constexpr uint64_t kExactLimit = uint64_t{1} << 53;

  // Pin wire-format duration phase bit positions directly.
  EXPECT_EQ(duration_phase::kDurationPhaseBeginBit, 1ULL << 61);
  EXPECT_EQ(duration_phase::kDurationPhaseEndBit, 1ULL << 62);
  EXPECT_EQ(duration_phase::kDurationPhaseMask, (1ULL << 61) | (1ULL << 62));
  EXPECT_EQ(duration_phase::kDurationValueMask, (1ULL << 61) - 1);
  EXPECT_EQ(duration_phase::StripPhaseBits(500ULL | (1ULL << 61)), 500ULL);
  EXPECT_EQ(duration_phase::StripPhaseBits(800ULL | (1ULL << 62)), 800ULL);
  EXPECT_EQ(duration_phase::StripPhaseBits(800ULL | (1ULL << 63)), 800ULL);

  // Duration phase bits are stripped on both packed and unpacked fallback
  // paths.
  xprof::TraceEventSeries packed_split;
  packed_split.add_deltas(1000ULL);
  packed_split.add_durations(500ULL | duration_phase::kDurationPhaseBeginBit);
  packed_split.add_deltas(200ULL);
  packed_split.add_durations(800ULL | duration_phase::kDurationPhaseEndBit);
  WireSeriesView view;
  uint64_t max_end = 0;
  ASSERT_TRUE(
      TryParseWireSeriesView(packed_split.SerializeAsString(), view, &max_end));
  EXPECT_TRUE(view.can_stream_directly);
  EXPECT_EQ(view.max_end_ps, 2000ULL);
  EXPECT_EQ(max_end, 2000ULL);

  const std::string unpacked_split =
      EncodeVarintField(2, 1000ULL) +
      EncodeVarintField(3, 500ULL | duration_phase::kDurationPhaseBeginBit) +
      EncodeVarintField(2, 200ULL) +
      EncodeVarintField(3, 800ULL | duration_phase::kDurationPhaseEndBit);
  max_end = 0;
  ASSERT_TRUE(TryParseWireSeriesView(unpacked_split, view, &max_end));
  EXPECT_FALSE(view.can_stream_directly);
  EXPECT_EQ(view.max_end_ps, 2000ULL);
  EXPECT_EQ(max_end, 2000ULL);

  // Unpacked fallback: merged field-1, negative delta, monotonic, >= limit,
  // empty.
  const std::string unpacked =
      EncodeLdField(1, EncodeVarintField(1, 3) + EncodeVarintField(2, 4) +
                           EncodeVarintField(3, 5)) +
      EncodeLdField(1, EncodeVarintField(4, 6)) + EncodeVarintField(2, 100) +
      EncodeTag(2, 0) + EncodeSignedVarint(-50) + EncodeVarintField(3, 50) +
      EncodeLdField(99, "unk");
  max_end = 0;
  ASSERT_TRUE(TryParseWireSeriesView(unpacked, view, &max_end));
  EXPECT_FALSE(view.can_stream_directly);
  EXPECT_FALSE(view.is_monotonic_non_negative);
  EXPECT_THAT(view, AllOf(Field(&WireSeriesView::process_id, Eq(3u)),
                          Field(&WireSeriesView::thread_id, Eq(4u)),
                          Field(&WireSeriesView::series_name_ref, Eq(5u)),
                          Field(&WireSeriesView::has_event_stats_ref, IsTrue()),
                          Field(&WireSeriesView::event_stats_ref, Eq(6u)),
                          Field(&WireSeriesView::min_ts_ps, Eq(50u))));
  EXPECT_EQ(max_end, 150u);

  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeVarintField(2, 100) + EncodeVarintField(2, 0), view));
  EXPECT_TRUE(view.is_monotonic_non_negative);
  EXPECT_EQ(view.min_ts_ps, 100u);

  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeVarintField(2, kExactLimit) + EncodeVarintField(3, 10), view));
  EXPECT_FALSE(view.is_monotonic_non_negative);
  EXPECT_EQ(view.last_ts_ps, kExactLimit);

  ASSERT_TRUE(TryParseWireSeriesView(EncodeLdField(99, "x"), view));
  EXPECT_EQ(view.deltas_count, 0u);
  EXPECT_EQ(view.min_ts_ps, 0u);
  EXPECT_FALSE(TryParseWireSeriesView(
      EncodeLdField(2, "\x01") + EncodeLdField(2, std::string("\x80", 1)),
      view));

  for (int field : {2, 3, 4, 6, 7, 8}) {
    EXPECT_TRUE(TryParseWireSeriesView(
        EncodeLdField(field, "\x01") + EncodeLdField(field, "\x01"), view));
    EXPECT_FALSE(view.can_stream_directly);
  }
  for (int field : {1, 2, 3, 4, 6, 7, 8}) {
    EXPECT_FALSE(TryParseWireSeriesView(EncodeLdField(field, "\x80"), view));
  }

  const std::string bad10 = std::string(9, '\xff') + '\x02';
  for (const std::string& bad :
       {std::string("\x80", 1), std::string("\x00", 1),
        std::string("\x00\x00", 2), std::string("\x02\x00", 2),
        EncodeTag(99, 7), EncodeTag(2, 2) + "\x05\x01", EncodeLdField(2, bad10),
        EncodeLdField(5, "\x80"),
        EncodeLdField(2, "\x01") + EncodeLdField(3, bad10)}) {
    EXPECT_FALSE(TryParseWireSeriesView(bad, view, &max_end));
  }

  max_end = 0;
  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeLdField(2, "\x64\x32") + EncodeLdField(3, "\x14") +
          EncodeLdField(5, EncodeVarintField(4, 77)),
      view, &max_end));
  EXPECT_EQ(view.deltas_count, 2u);
  EXPECT_EQ(view.event_metadata_count, 1u);
  EXPECT_EQ(view.min_ts_ps, 100u);
  EXPECT_EQ(max_end, 150u);

  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeLdField(2, EncodeVarint(100) + EncodeSignedVarint(-50)), view));
  EXPECT_FALSE(view.is_monotonic_non_negative);
  EXPECT_EQ(view.min_ts_ps, 50u);

  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeLdField(2, "") + EncodeLdField(3, "") + EncodeLdField(4, ""),
      view));
  EXPECT_TRUE(view.can_stream_directly);
  EXPECT_EQ(view.deltas_count, 0u);
  ASSERT_TRUE(TryParseWireSeriesView("", view, nullptr,
                                     WireSeriesScanMode::kDeferLastTsPs));
  EXPECT_EQ(view.min_ts_ps, 0u);
  ASSERT_TRUE(TryParseWireSeriesView(
      EncodeLdField(2, EncodeVarint(10) + EncodeVarint(0)), view));
  EXPECT_TRUE(view.is_monotonic_non_negative);
}

TEST(WireTraceReaderTest, SwarScanTableBoundariesAndApplySignedDelta) {
  constexpr uint64_t kLim = uint64_t{1} << 53;
  const std::string bad10 = std::string(9, '\xff') + '\x02';
  const std::string max_i64 = EncodeVarint(std::numeric_limits<int64_t>::max());
  const std::string d3 = EncodeVarint((uint64_t{1} << 21) - 1);
  const std::string fw = d3 + d3 + "\x01\x01";
  const std::string z1(1, '\x01');
  const std::string s5(5, '\x01');
  const std::string s6(6, '\x01');
  const std::string s8(8, '\x01');

  struct SwarCase {
    absl::string_view name;
    std::string deltas;
    bool ok;
    bool mono;
    bool has_last;
    std::optional<size_t> count = std::nullopt;
    std::optional<uint64_t> last = std::nullopt;
  };
  const std::vector<SwarCase> cases = {
      {"single", EncodeVarint(42), true, true, true, 1u, 42ULL},
      {"neg_first", EncodeSignedVarint(-10), true, false, true, 1u, 0ULL},
      {"high_first", EncodeVarint(kLim), true, false, true, 1u, kLim},
      {"straddle4", EncodeVarint(10) + s6 + EncodeVarint(1ULL << 22) + s6, true,
       true, false, 14u, 22ULL + (1ULL << 22)},
      {"straddle5", EncodeVarint(10) + s6 + EncodeVarint(1ULL << 29) + s5, true,
       true, false, 13u, 21ULL + (1ULL << 29)},
      {"neg_mid",
       EncodeVarint(50) + std::string(3, '\x0a') + EncodeSignedVarint(-60) +
           EncodeVarint(15),
       true, false, true, 6u, 35ULL},
      {"sat_word", EncodeVarint(100) + s5 + max_i64 + max_i64, true, false,
       true},
      {"tail_neg_exact", EncodeVarint(100) + s5 + EncodeSignedVarint(-5), true,
       false, true},
      {"tail_neg_word",
       EncodeVarint(100) + s8 + EncodeVarint(1) + EncodeSignedVarint(-5), true,
       false, true},
      {"bad_first", bad10, false, false, false},
      {"bad_slow", EncodeVarint(1) + bad10 + s8, false, false, false},
      {"fast_stay", EncodeVarint(kLim - 10) + s8, true, true, true},
      {"fast_cross", EncodeVarint(kLim - 5) + s8, true, false, true},
      {"tail_cross", EncodeVarint(kLim - 5) + EncodeVarint(10), true, false,
       true},
      {"exact_m1", EncodeVarint(kLim - 2) + EncodeVarint(1), true, true, false},
      {"exact_wb", EncodeVarint(kLim - (1ULL << 23)) + s8, true, true, true},
      {"exact_wb4",
       EncodeVarint(kLim - ((1ULL << 29) + (1ULL << 21))) +
           EncodeVarint((1ULL << 28) - 1) + std::string(4, '\x01'),
       true, true, true},
      {"exact_wb4_m1",
       EncodeVarint(kLim - ((1ULL << 29) + (1ULL << 21) + 1ULL)) +
           EncodeVarint((1ULL << 28) - 1) + std::string(4, '\x01'),
       true, true, false},
      {"tail_exact", EncodeVarint(100) + EncodeVarint(kLim - 100), true, false,
       true},
      {"zero_deltas",
       EncodeVarint(0) + EncodeVarint(0) + EncodeVarint(1ULL << 29) +
           EncodeVarint(0) + std::string(8, '\0'),
       true, true, false, std::nullopt, 1ULL << 29},
      {"intra4",
       EncodeVarint(kLim - (1ULL << 25)) + z1 + EncodeVarint(1ULL << 22) +
           std::string(3, '\x01'),
       true, true, true},
      {"straddle4_12",
       EncodeVarint(kLim - (1ULL << 25)) + std::string(7, '\x01') +
           EncodeVarint(1ULL << 22) + s5,
       true, true, true},
      {"gap_1101",
       EncodeVarint(kLim - (1ULL << 25)) +
           std::string("\x81\x81\x01\x81\x01\x01\x01\x01", 8),
       true, true, false},
      {"gap_1011",
       EncodeVarint(kLim - (1ULL << 25)) +
           std::string("\x81\x01\x81\x81\x01\x01\x01\x01", 8),
       true, true, false},
      {"intra4_ov",
       EncodeVarint(kLim - (1ULL << 24)) + EncodeVarint(1ULL << 25) +
           std::string(4, '\x01'),
       true, false, true},
      {"straddle4_ov",
       EncodeVarint(kLim - (1ULL << 24)) + s6 + EncodeVarint(1ULL << 25) + s6,
       true, false, true},
      {"multi_ov", EncodeVarint(kLim - (1ULL << 23) - 1000ULL) + fw + fw + fw,
       true, false, true},
      {"intra5_ov",
       EncodeVarint(kLim - (1ULL << 30)) + EncodeVarint(1ULL << 34) +
           std::string(3, '\x01'),
       true, false, true},
      {"straddle5_ov",
       EncodeVarint(kLim - (1ULL << 30)) + s6 + EncodeVarint(1ULL << 34) + s5,
       true, false, true},
      {"slow_fast_ov",
       EncodeVarint(kLim - (1ULL << 30) - (1ULL << 22)) +
           EncodeVarint(1ULL << 30) + std::string(3, '\x01') + fw + fw,
       true, false, true},
      {"slow_reset",
       EncodeVarint(10) + s6 + EncodeVarint(1ULL << 29) + s5 +
           EncodeVarint(1ULL << 15) + s5,
       true, true, false, 19u},
      {"all_cont", EncodeVarint(10) + EncodeVarint(1ULL << 56), true, false,
       true},
  };
  for (const SwarCase& tc : cases) {
    const std::string wire = EncodeLdField(2, tc.deltas);
    WireSeriesView view;
    ASSERT_EQ(TryParseWireSeriesView(wire, view, nullptr,
                                     WireSeriesScanMode::kDeferLastTsPs),
              tc.ok)
        << tc.name;
    if (!tc.ok) continue;
    EXPECT_EQ(view.is_monotonic_non_negative, tc.mono) << tc.name;
    EXPECT_EQ(view.has_last_ts_ps, tc.has_last) << tc.name;
    if (tc.count.has_value()) {
      EXPECT_EQ(view.deltas_count, *tc.count) << tc.name;
    }
    if (tc.last.has_value()) {
      EXPECT_EQ(EnsureSeriesLastTsPs(view), *tc.last) << tc.name;
      EXPECT_TRUE(view.has_last_ts_ps) << tc.name;
    }
  }

  // Multi-length 1..6 byte SWAR scan + 7/8/9/15/16/17-byte straddling lengths.
  xprof::TraceEventSeries s;
  const uint64_t samples[] = {100ULL,
                              0ULL,
                              127ULL,
                              128ULL,
                              16383ULL,
                              16384ULL,
                              2097151ULL,
                              2097152ULL,
                              (1ULL << 28) + 7ULL,
                              (1ULL << 34) + 9ULL};
  uint64_t expected_sum = 0;
  for (int i = 0; i < 80; ++i) {
    s.add_deltas(samples[i % 10]);
    expected_sum += samples[i % 10];
  }
  const std::string mono_wire = s.SerializeAsString();
  WireSeriesView view;
  ASSERT_TRUE(TryParseWireSeriesView(mono_wire, view, nullptr,
                                     WireSeriesScanMode::kDeferLastTsPs));
  EXPECT_EQ(view.deltas_count, 80u);
  EXPECT_EQ(view.min_ts_ps, 100ULL);
  EXPECT_FALSE(view.has_last_ts_ps);
  EXPECT_EQ(EnsureSeriesLastTsPs(view), expected_sum);
  EXPECT_EQ(EnsureSeriesLastTsPs(view), expected_sum);

  for (size_t target_bytes : {7u, 8u, 9u, 15u, 16u, 17u}) {
    std::string deltas = EncodeVarint(10);
    while (deltas.size() + 2 < target_bytes) {
      deltas += (deltas.size() == 8 ? EncodeVarint(300) : EncodeVarint(5));
    }
    while (deltas.size() < target_bytes) deltas += EncodeVarint(1);
    const std::string field_wire = EncodeLdField(2, deltas);
    ASSERT_TRUE(TryParseWireSeriesView(field_wire, view, nullptr,
                                       WireSeriesScanMode::kDeferLastTsPs));
    EXPECT_TRUE(view.is_monotonic_non_negative);
    EXPECT_GT(EnsureSeriesLastTsPs(view), 10u);
  }

  WireSeriesView cached{.last_ts_ps = 42ULL, .has_last_ts_ps = true};
  EXPECT_EQ(EnsureSeriesLastTsPs(cached), 42ULL);
  const std::string broken_bytes("\x05\x80", 2);
  WireSeriesView broken{.deltas_bytes = broken_bytes, .has_last_ts_ps = false};
  EXPECT_EQ(EnsureSeriesLastTsPs(broken), 5u);

  EXPECT_EQ(ApplySignedDeltaPs(100ULL, 50LL), 150ULL);
  EXPECT_EQ(ApplySignedDeltaPs(100ULL, -40LL), 60ULL);
  EXPECT_EQ(ApplySignedDeltaPs(100ULL, -200LL), 0ULL);
  EXPECT_EQ(ApplySignedDeltaPs(0ULL, std::numeric_limits<int64_t>::min()),
            0ULL);
  EXPECT_EQ(ApplySignedDeltaPs((1ULL << 63) + 5ULL,
                               std::numeric_limits<int64_t>::min()),
            5ULL);
  const uint8_t bytes[4] = {0x78, 0x56, 0x34, 0x12};
  EXPECT_EQ(ReadUint32LE(bytes), 0x12345678u);
}

}  // namespace
}  // namespace traceviewer
