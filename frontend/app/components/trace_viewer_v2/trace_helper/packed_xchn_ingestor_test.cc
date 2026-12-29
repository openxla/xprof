#include "frontend/app/components/trace_viewer_v2/trace_helper/packed_xchn_ingestor.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_pb_event_parser.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_event_unpack.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::Matcher;
using ::testing::Pair;
using ::testing::SizeIs;

constexpr uint64_t kBeginBit = 1ULL << 61;
constexpr uint64_t kEndBit = 1ULL << 62;

// Matches an event of the counter `name` whose only sample is `value` at
// `timestamp_us`.
Matcher<const CounterEvent&> IsSingleSampleOfCounter(const std::string& name,
                                                     Microseconds timestamp_us,
                                                     double value) {
  return AllOf(
      Field("name", &CounterEvent::name, name),
      Field("timestamps", &CounterEvent::timestamps, ElementsAre(timestamp_us)),
      Field("values", &CounterEvent::values, ElementsAre(value)));
}

absl::StatusOr<std::string> CompressTraceDataResponse(
    const xprof::TraceDataResponse& response) {
  std::string serialized;
  if (!response.SerializeToString(&serialized)) {
    return absl::InternalError("Failed to serialize TraceDataResponse.");
  }
  return tensorflow::profiler::ZstdCompression::Compress(serialized);
}

void AppendVarint(std::string& out, uint64_t v) {
  while (v >= 0x80) {
    out.push_back(static_cast<char>((v & 0x7F) | 0x80));
    v >>= 7;
  }
  out.push_back(static_cast<char>(v));
}

void AppendLengthDelimitedField(std::string& out, int field_number,
                                absl::string_view payload) {
  AppendVarint(out, (static_cast<uint64_t>(field_number) << 3) | 2ULL);
  AppendVarint(out, payload.size());
  out.append(payload.data(), payload.size());
}

void AppendRawFramedBlob(absl::string_view blob, std::string& out) {
  const uint32_t len = static_cast<uint32_t>(blob.size());
  const char len_bytes[4] = {
      static_cast<char>(len & 0xff),
      static_cast<char>((len >> 8) & 0xff),
      static_cast<char>((len >> 16) & 0xff),
      static_cast<char>((len >> 24) & 0xff),
  };
  out.append(len_bytes, 4);
  out.append(blob.data(), blob.size());
}

absl::Status AppendCompressedXChunkFrame(const xprof::TraceDataResponse& frame,
                                         std::string& out) {
  absl::StatusOr<std::string> compressed = CompressTraceDataResponse(frame);
  if (!compressed.ok()) {
    return compressed.status();
  }
  AppendRawFramedBlob(*compressed, out);
  return absl::OkStatus();
}

xprof::TraceDataResponse MakeBasicXchnFrame(int num_events,
                                            absl::string_view op_name,
                                            uint64_t end_ps = 1'000'000'000ULL,
                                            uint32_t pid = 1,
                                            uint32_t tid = 10) {
  xprof::TraceDataResponse frame;
  frame.set_full_timespan_start_ps(0ULL);
  frame.set_full_timespan_end_ps(end_ps);
  frame.add_interned_strings("");
  frame.add_interned_strings(std::string(op_name));
  xprof::Process* proc = frame.mutable_metadata()->add_processes();
  proc->set_id(pid);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(tid);
  th->set_name("XLA Ops");
  if (num_events > 0) {
    xprof::TraceEventSeries* s = frame.add_complete_events();
    s->mutable_metadata()->set_process_id(pid);
    s->mutable_metadata()->set_thread_id(tid);
    for (int i = 0; i < num_events; ++i) {
      s->add_deltas(1'000'000ULL);
      s->add_durations(500'000ULL);
      s->add_name_refs(1);
    }
  }
  return frame;
}

bool RunIncrementalXchn(absl::string_view payload, DataProvider& dp,
                        Timeline& tl, size_t step_budget = 100) {
  BeginIncrementalTraceEvents(std::nullopt, dp, tl);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(payload.data()), payload.size());
  while (StepIncrementalTraceEvents(step_budget, dp, tl)) {
  }
  return FinishIncrementalTraceEvents(dp, tl);
}

PackedXchnIngestor::FinishResult RunPackedXchnDirect(
    absl::string_view payload, DataProvider& dp, Timeline& tl,
    size_t step_budget = 64, bool record_summaries = false,
    std::vector<std::pair<std::string, bool>>* details_out = nullptr) {
  dp.BeginIncrementalLoad(tl);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, record_summaries,
                 /*visible_range_from_url=*/std::nullopt,
                 /*initial_full_timespan=*/std::nullopt,
                 /*initial_mpmd_pipeline_view=*/false);
  size_t next_frame_idx = 0;
  ingestor.AppendPayload(payload, next_frame_idx);
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [&](const xprof::TraceDataResponse& hdr) {
    if (details_out == nullptr) return;
    for (const xprof::DetailItem& d : hdr.details()) {
      details_out->emplace_back(d.name(), d.value());
    }
  };
  while (ingestor.Step(step_budget, absl::Milliseconds(8),
                       /*enforce_time_budget=*/false, clock_fn, on_details, dp,
                       tl)) {
  }
  PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, dp, tl);
  dp.FinishIncrementalLoad();
  return res;
}

// Clears persistent static incremental parser cache state on scope exit so
// tests do not leak cached state to subsequent test cases.
class IncrementalCacheCleanup {
 public:
  IncrementalCacheCleanup() = default;
  IncrementalCacheCleanup(const IncrementalCacheCleanup&) = delete;
  IncrementalCacheCleanup& operator=(const IncrementalCacheCleanup&) = delete;
  ~IncrementalCacheCleanup() { Clear(); }

  void Clear() {
    if (cleared_) {
      return;
    }
    cleared_ = true;
    SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
    SetIncrementalStepClockForTest(nullptr);
    ColorPalette reset_palette = ColorPalette::Default();
    DataProvider reset_dp;
    Timeline reset_tl(reset_palette);
    BeginIncrementalTraceEvents(std::nullopt, reset_dp, reset_tl);
    CancelIncrementalTraceEvents(reset_dp, reset_tl);
  }

 private:
  bool cleared_ = false;
};

TEST(PackedXchnIngestorTest,
     PackedXchnParityAcrossMultiFrameSplitSpansAsyncMeta) {
  IncrementalCacheCleanup cleanup_guard;
  constexpr uint64_t kOverflowDurPs = 5'000'000'000ULL;

  // Frame 0: cumulative string table, full_timespan, metadata, complete events
  // with RLE group_id / serial / flow / HLO refs, split Begin span + nested
  // child, pre-paired async span, cross-chunk async Begin, and counter series.
  xprof::TraceDataResponse frame0;
  frame0.set_full_timespan_start_ps(0ULL);
  frame0.set_full_timespan_end_ps(10'000'000'000ULL);
  for (absl::string_view s :
       {"", "split_loop", "child_f0", "hlo_op_a", "hlo_mod_a", "async_cross",
        "async_paired", "mem_bw", "GB/s", "mod_main"}) {
    frame0.add_interned_strings(std::string(s));
  }
  xprof::Process* proc = frame0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host:0 /device:TPU:0");
  proc->set_sort_index(1);
  xprof::Thread* th_mod = proc->add_threads();
  th_mod->set_id(5);
  th_mod->set_name("XLA Modules");
  th_mod->set_sort_index(1);
  xprof::Thread* th_ops = proc->add_threads();
  th_ops->set_id(10);
  th_ops->set_name("XLA Ops");
  th_ops->set_sort_index(2);

  xprof::TraceEventSeries* mod_s = frame0.add_complete_events();
  mod_s->mutable_metadata()->set_process_id(1);
  mod_s->mutable_metadata()->set_thread_id(5);
  mod_s->add_deltas(500'000'000ULL);
  mod_s->add_durations(7'000'000'000ULL);
  mod_s->add_name_refs(9);

  xprof::TraceEventSeries* s0 = frame0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000'000ULL);
  s0->add_durations(1'000'000'000ULL | kBeginBit);
  s0->add_name_refs(1);
  s0->add_deltas(100'000'000ULL);
  s0->add_durations(250'000'000ULL);
  s0->add_name_refs(2);
  s0->add_group_id_run_values(42);
  s0->add_group_id_run_lengths(2);
  s0->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* m1 = s0->add_event_metadata();
  m1->set_serial(77);
  m1->set_flow_id(5050);
  m1->set_hlo_op_ref(3);
  m1->set_hlo_module_ref(4);

  xprof::TraceEventSeries* a0 = frame0.add_async_events();
  a0->mutable_metadata()->set_process_id(1);
  a0->mutable_metadata()->set_name_ref(5);
  a0->add_deltas(1'500'000'000ULL);
  a0->add_durations(0ULL);
  xprof::TraceEventMetadata* am0 = a0->add_event_metadata();
  am0->set_flow_id(9001);
  am0->set_serial(88);

  xprof::TraceEventSeries* a0_paired = frame0.add_async_events();
  a0_paired->mutable_metadata()->set_process_id(1);
  a0_paired->mutable_metadata()->set_name_ref(6);
  a0_paired->add_deltas(2'000'000'000ULL);
  a0_paired->add_durations(400'000'000ULL);
  a0_paired->add_event_metadata()->set_serial(89);

  xprof::TraceEventSeries* c0 = frame0.add_counter_events();
  c0->mutable_metadata()->set_process_id(1);
  c0->mutable_metadata()->set_name_ref(7);
  c0->mutable_metadata()->set_event_stats_ref(8);
  c0->add_deltas(1'000'000'000ULL);
  c0->add_event_metadata()->set_counter_value_double(12.5);
  c0->add_deltas(1'000'000'000ULL);
  c0->add_event_metadata()->set_counter_value_uint64(25ULL);

  // Frame 1: cumulative string append ("child_f1" -> index 10).
  xprof::TraceDataResponse frame1;
  frame1.add_interned_strings("child_f1");
  xprof::TraceEventSeries* s1 = frame1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000'000ULL);
  s1->add_durations(2'500'000'000ULL | kBeginBit);
  s1->add_name_refs(1);
  s1->add_deltas(1'500'000'000ULL);
  s1->add_durations(300'000'000ULL);
  s1->add_name_refs(10);
  s1->add_event_metadata_indices(1);
  s1->add_event_metadata()->set_flow_id(5050);

  // Frame 2: standalone per-frame string table (index 0 == ""), split End
  // promoting duration across 32-bit inline sentinel, closing cross-chunk async
  // End, and post-close complete event.
  xprof::TraceDataResponse frame2;
  for (absl::string_view s : {"", "late_done", "split_loop", "async_cross"}) {
    frame2.add_interned_strings(std::string(s));
  }
  xprof::TraceEventSeries* s2 = frame2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(1'000'000'000ULL);
  s2->add_durations(kOverflowDurPs | kEndBit);
  s2->add_name_refs(2);
  s2->add_deltas(6'000'000'000ULL);
  s2->add_durations(200'000'000ULL);
  s2->add_name_refs(1);

  xprof::TraceEventSeries* a2 = frame2.add_async_events();
  a2->mutable_metadata()->set_process_id(1);
  a2->mutable_metadata()->set_name_ref(3);
  a2->add_deltas(4'500'000'000ULL);
  a2->add_durations(0ULL);
  a2->add_event_metadata()->set_flow_id(9001);

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame0, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame1, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame2, xchn_payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline unpacked_tl(palette);
  unpacked_tl.set_incremental_fetch_enabled(false);
  unpacked_tl.set_max_uncompacted_overview_entries_for_test(200000);
  DataProvider unpacked_dp;
  EXPECT_TRUE(RunIncrementalXchn(xchn_payload, unpacked_dp, unpacked_tl));

  Timeline packed_tl(palette);
  packed_tl.set_incremental_fetch_enabled(true);
  DataProvider packed_dp;
  EXPECT_TRUE(RunIncrementalXchn(xchn_payload, packed_dp, packed_tl));

  EXPECT_TRUE(packed_tl.full_trace_loaded());
  EXPECT_FALSE(packed_tl.is_compacted());
  EXPECT_EQ(packed_tl.data_time_range(), unpacked_tl.data_time_range());
  EXPECT_EQ(packed_tl.visible_range(), unpacked_tl.visible_range());

  const FlameChartTimelineData& packed = packed_tl.timeline_data();
  const FlameChartTimelineData& unpacked = unpacked_tl.timeline_data();
  ASSERT_EQ(packed.total_events(), unpacked.total_events());
  ASSERT_EQ(packed.groups.size(), unpacked.groups.size());
  for (size_t g = 0; g < unpacked.groups.size(); ++g) {
    EXPECT_EQ(packed.groups[g].name, unpacked.groups[g].name);
    EXPECT_EQ(packed.groups[g].type, unpacked.groups[g].type);
    EXPECT_EQ(packed.groups[g].pid, unpacked.groups[g].pid);
    EXPECT_EQ(packed.groups[g].tid, unpacked.groups[g].tid);
    EXPECT_EQ(packed.groups[g].level_count, unpacked.groups[g].level_count);
  }
  EXPECT_TRUE(packed.HasContiguousLevelOrder());
  struct CanonicalEvent {
    uint32_t level = 0;
    double start_us = 0.0;
    double total_us = 0.0;
    double self_us = 0.0;
    std::string name;
    std::optional<int64_t> group_id;
    std::optional<uint32_t> uid;
    std::string hlo_op;
    std::string hlo_module;
  };
  auto extract_canonical = [](const FlameChartTimelineData& td) {
    std::vector<CanonicalEvent> events;
    events.reserve(td.total_events());
    for (size_t i = 0; i < td.total_events(); ++i) {
      const absl::flat_hash_map<std::string, std::string> args =
          td.GetEntryArgs(i);
      const auto it_op = args.find("hlo_op");
      const auto it_mod = args.find("hlo_module");
      events.push_back(CanonicalEvent{
          .level = td.EntryLevel(i),
          .start_us = td.EntryStartUs(i),
          .total_us = td.EntryTotalUs(i),
          .self_us = td.GetEntrySelfTime(i),
          .name = std::string(td.GetEntryName(i)),
          .group_id = td.sparse_entry_group_ids.Find(i),
          .uid = td.non_zero_uids_by_event_index.Find(i),
          .hlo_op = it_op != args.end() ? it_op->second : "",
          .hlo_module = it_mod != args.end() ? it_mod->second : "",
      });
    }
    absl::c_sort(events, [](const CanonicalEvent& a, const CanonicalEvent& b) {
      return std::tie(a.level, a.start_us, a.total_us, a.name) <
             std::tie(b.level, b.start_us, b.total_us, b.name);
    });
    return events;
  };
  const std::vector<CanonicalEvent> packed_events = extract_canonical(packed);
  const std::vector<CanonicalEvent> unpacked_events =
      extract_canonical(unpacked);
  ASSERT_EQ(packed_events.size(), unpacked_events.size());
  bool found_child_f0 = false;
  bool found_async_cross = false;
  for (size_t i = 0; i < unpacked_events.size(); ++i) {
    EXPECT_EQ(packed_events[i].name, unpacked_events[i].name) << "idx=" << i;
    EXPECT_EQ(packed_events[i].level, unpacked_events[i].level) << "idx=" << i;
    EXPECT_DOUBLE_EQ(packed_events[i].start_us, unpacked_events[i].start_us)
        << "idx=" << i;
    EXPECT_DOUBLE_EQ(packed_events[i].total_us, unpacked_events[i].total_us)
        << "idx=" << i;
    EXPECT_DOUBLE_EQ(packed_events[i].self_us, unpacked_events[i].self_us)
        << "idx=" << i;
    EXPECT_EQ(packed_events[i].group_id, unpacked_events[i].group_id)
        << "idx=" << i;
    EXPECT_EQ(packed_events[i].uid, unpacked_events[i].uid) << "idx=" << i;
    EXPECT_EQ(packed_events[i].hlo_op, unpacked_events[i].hlo_op)
        << "idx=" << i;
    EXPECT_EQ(packed_events[i].hlo_module, unpacked_events[i].hlo_module)
        << "idx=" << i;
    if (packed_events[i].name == "child_f0") {
      found_child_f0 = true;
      EXPECT_EQ(packed_events[i].group_id, std::optional<int64_t>(42));
      EXPECT_EQ(packed_events[i].uid, std::optional<uint32_t>(77u));
      EXPECT_EQ(packed_events[i].hlo_op, "hlo_op_a");
      EXPECT_EQ(packed_events[i].hlo_module, "hlo_mod_a");
    } else if (packed_events[i].name == "async_cross") {
      found_async_cross = true;
      EXPECT_THAT(packed_events[i].start_us, DoubleEq(1500.0));
      EXPECT_THAT(packed_events[i].total_us, DoubleEq(3000.0));
      EXPECT_EQ(packed_events[i].uid, std::optional<uint32_t>(88u));
    }
  }
  EXPECT_TRUE(found_child_f0);
  EXPECT_TRUE(found_async_cross);

  const auto it_packed_flow = packed.flow_line_ranges_by_flow_id.find(5050);
  const auto it_unpacked_flow = unpacked.flow_lines_by_flow_id.find("5050");
  ASSERT_NE(it_packed_flow, packed.flow_line_ranges_by_flow_id.end());
  ASSERT_NE(it_unpacked_flow, unpacked.flow_lines_by_flow_id.end());
  ASSERT_EQ(it_packed_flow->second.end - it_packed_flow->second.begin,
            it_unpacked_flow->second.size());
  for (size_t k = 0; k < it_unpacked_flow->second.size(); ++k) {
    const FlowLine& pf = packed.flow_lines[it_packed_flow->second.begin + k];
    const FlowLine& uf = it_unpacked_flow->second[k];
    EXPECT_DOUBLE_EQ(pf.source_ts, uf.source_ts);
    EXPECT_DOUBLE_EQ(pf.target_ts, uf.target_ts);
    EXPECT_EQ(pf.source_level, uf.source_level);
    EXPECT_EQ(pf.target_level, uf.target_level);
  }
  ASSERT_EQ(packed.counter_data_by_group_index.size(),
            unpacked.counter_data_by_group_index.size());
  for (const auto& [g_idx, exp_ctr] : unpacked.counter_data_by_group_index) {
    const auto it = packed.counter_data_by_group_index.find(g_idx);
    ASSERT_NE(it, packed.counter_data_by_group_index.end());
    EXPECT_EQ(it->second.timestamps, exp_ctr.timestamps);
    EXPECT_EQ(it->second.values, exp_ctr.values);
    EXPECT_EQ(it->second.event_stats, exp_ctr.event_stats);
  }
}

TEST(PackedXchnIngestorTest,
     PackedXchnStreamingStepChunksLargeSeriesAndLocksFullTimespanViewport) {
  IncrementalCacheCleanup cleanup_guard;
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  SetIncrementalStepTimeBudgetForTest(absl::Milliseconds(8));
  SetIncrementalStepClockForTest([&fake_now]() {
    const absl::Time current = fake_now;
    fake_now += absl::Milliseconds(10);
    return current;
  });

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  DataProvider data_provider;

  xprof::TraceDataResponse frame1 = MakeBasicXchnFrame(
      /*num_events=*/0, "stream_op", /*end_ps=*/500'000'000'000ULL, /*pid=*/1,
      /*tid=*/1);
  frame1.add_interned_strings("cross_slice_parent");
  xprof::TraceEventSeries* series = frame1.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  constexpr int kEvents = 70000;
  constexpr int kParentIdx = 32760;
  constexpr uint64_t kStepPs = 700'000ULL;
  constexpr uint64_t kParentEndPs = (32776ULL + 1) * kStepPs;
  for (int i = 0; i < kEvents; ++i) {
    series->add_deltas(kStepPs);
    if (i == kParentIdx) {
      series->add_durations((32776 - kParentIdx) * kStepPs);
      series->add_name_refs(2);
    } else {
      series->add_durations(500'000ULL);
      series->add_name_refs(1);
    }
  }

  xprof::TraceDataResponse frame2;
  frame2.add_interned_strings("late_op");
  xprof::TraceEventSeries* s2 = frame2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(1);
  s2->add_deltas(400'000'000'000ULL);
  s2->add_durations(1'000'000'000ULL);
  s2->add_name_refs(3);

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame1, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame2, xchn_payload).ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());

  int frame1_steps = 0;
  bool observed_mid_stream_flush = false;
  while (StepIncrementalTraceEvents(65536, data_provider, timeline)) {
    if (!observed_mid_stream_flush) {
      ++frame1_steps;
      if (HasFlushedIncrementalTraceEvents()) {
        observed_mid_stream_flush = true;
        EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));
      }
    }
    ASSERT_LT(frame1_steps, 40);
  }
  EXPECT_GT(frame1_steps, 1);
  EXPECT_TRUE(observed_mid_stream_flush);
  EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));

  EXPECT_TRUE(FinishIncrementalTraceEvents(data_provider, timeline));
  EXPECT_TRUE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_compacted());
  EXPECT_FALSE(HasCachedTraceEventsIncremental());
  EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 500000.0));

  const FlameChartTimelineData& data = timeline.timeline_data();
  ASSERT_EQ(data.total_events(), static_cast<size_t>(kEvents + 1));
  const double parent_end_us = kParentEndPs / 1000000.0;
  bool found_late_op = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    if (name == "late_op") {
      found_late_op = true;
      continue;
    }
    if (name == "cross_slice_parent") continue;
    if (data.EntryStartUs(i) < parent_end_us) {
      EXPECT_LE(data.EntryStartUs(i) + data.EntryTotalUs(i), parent_end_us);
    }
  }
  EXPECT_TRUE(found_late_op);
}

TEST(PackedXchnIngestorTest,
     PackedXchnStopAtFirstFlushAndCancelReleasesStateCleanly) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;

  xprof::TraceDataResponse f0 =
      MakeBasicXchnFrame(1, "f0_op", /*end_ps=*/50'000'000'000ULL, 1, 1);
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("f1_op");
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(1);
  s1->add_deltas(10'000'000ULL);
  s1->add_durations(1'000'000ULL);
  s1->add_name_refs(2);

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, xchn_payload).ok());

  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  EXPECT_TRUE(StepIncrementalTraceEvents(100, data_provider, timeline));
  EXPECT_TRUE(HasFlushedIncrementalTraceEvents());
  EXPECT_EQ(timeline.visible_range(), TimeRange(0.0, 50000.0));
  ASSERT_EQ(timeline.timeline_data().total_events(), 1u);
  EXPECT_EQ(timeline.timeline_data().GetEntryName(0), "f0_op");

  CancelIncrementalTraceEvents(data_provider, timeline);
  EXPECT_FALSE(HasFlushedIncrementalTraceEvents());
  EXPECT_EQ(GetZstdDecompressorCapacityForTest(), 0u);
  EXPECT_FALSE(timeline.is_incremental_loading());

  Timeline fresh_tl(palette);
  DataProvider fresh_dp;
  EXPECT_TRUE(RunIncrementalXchn(xchn_payload, fresh_dp, fresh_tl));
  ASSERT_EQ(fresh_tl.timeline_data().total_events(), 2u);
  EXPECT_EQ(fresh_tl.timeline_data().GetEntryName(0), "f0_op");
  EXPECT_EQ(fresh_tl.timeline_data().GetEntryName(1), "f1_op");
}

TEST(PackedXchnIngestorTest,
     PackedXchnCapGuardCompactsWhenExceedingByteOrEntryBudget) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();
  constexpr int kRawEventCount = 4096;
  const xprof::TraceDataResponse frame =
      MakeBasicXchnFrame(kRawEventCount, "cap_op", 10'000'000'000ULL, 1, 1);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  // 1. Byte cap triggers compaction.
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_bytes_for_test(1);
  DataProvider data_provider;
  EXPECT_FALSE(RunIncrementalXchn(*compressed, data_provider, timeline, 4096));
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.window_at_full_resolution());
  EXPECT_LT(timeline.timeline_data().total_events(),
            static_cast<size_t>(kRawEventCount));

  // 2. Entry count cap via direct ingestor triggers compaction.
  Timeline entry_tl(palette);
  entry_tl.set_incremental_fetch_enabled(true);
  entry_tl.set_max_uncompacted_overview_entries_for_test(10);
  DataProvider entry_dp;
  const PackedXchnIngestor::FinishResult res = RunPackedXchnDirect(
      *compressed, entry_dp, entry_tl, /*step_budget=*/4096);
  EXPECT_FALSE(res.full_trace_loaded);
  EXPECT_TRUE(entry_tl.is_compacted());
}

TEST(PackedXchnIngestorTest,
     PackedXchnHandlesEmptyMetadataCountersAsyncCorruptAndSupersedingBegin) {
  IncrementalCacheCleanup cleanup_guard;
  ColorPalette palette = ColorPalette::Default();

  const xprof::TraceDataResponse empty_frame;
  xprof::TraceDataResponse metadata_only_frame;
  metadata_only_frame.add_interned_strings("");
  metadata_only_frame.add_interned_strings("mem_bw");
  metadata_only_frame.add_interned_strings("async_req");
  metadata_only_frame.set_full_timespan_start_ps(0ULL);
  metadata_only_frame.set_full_timespan_end_ps(20'000'000'000ULL);
  xprof::Process* proc =
      metadata_only_frame.mutable_metadata()->add_processes();
  proc->set_id(7);
  proc->set_name("device:TPU:0");

  xprof::TraceDataResponse counters_only_frame;
  xprof::TraceEventSeries* cnt = counters_only_frame.add_counter_events();
  cnt->mutable_metadata()->set_process_id(7);
  cnt->mutable_metadata()->set_name_ref(1);
  cnt->add_deltas(1'000'000ULL);
  cnt->add_deltas(2'000'000ULL);
  cnt->add_event_metadata()->set_counter_value_double(42.5);
  cnt->add_event_metadata()->set_counter_value_double(84.0);

  xprof::TraceDataResponse async_only_frame;
  xprof::TraceEventSeries* async_s = async_only_frame.add_async_events();
  async_s->mutable_metadata()->set_process_id(7);
  async_s->mutable_metadata()->set_name_ref(2);
  async_s->add_deltas(5'000'000ULL);
  async_s->add_deltas(3'000'000ULL);
  async_s->add_durations(0ULL);
  async_s->add_durations(0ULL);
  async_s->add_event_metadata()->set_flow_id(99);
  async_s->add_event_metadata()->set_flow_id(99);

  const absl::StatusOr<std::string> bad_proto_compressed =
      tensorflow::profiler::ZstdCompression::Compress("\xff\xff\xff\xff\xff");
  ASSERT_TRUE(bad_proto_compressed.ok());

  std::string xchn_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(empty_frame, xchn_payload).ok());
  ASSERT_TRUE(
      AppendCompressedXChunkFrame(metadata_only_frame, xchn_payload).ok());
  AppendRawFramedBlob("not-a-valid-zstd-frame-payload", xchn_payload);
  AppendRawFramedBlob(*bad_proto_compressed, xchn_payload);
  ASSERT_TRUE(
      AppendCompressedXChunkFrame(counters_only_frame, xchn_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(async_only_frame, xchn_payload).ok());

  Timeline timeline(palette);
  DataProvider data_provider;
  BeginIncrementalTraceEvents(std::nullopt, data_provider, timeline);
  AppendCompressedTraceEventsIncremental(
      reinterpret_cast<uintptr_t>(xchn_payload.data()), xchn_payload.size());
  EXPECT_TRUE(StepIncrementalTraceEvents(1, data_provider, timeline));

  // Supersede mid-stream on fresh provider/timeline: must reset cleanly.
  Timeline fresh_tl(palette);
  DataProvider fresh_dp;
  EXPECT_TRUE(RunIncrementalXchn(xchn_payload, fresh_dp, fresh_tl, 1024));
  EXPECT_TRUE(fresh_tl.full_trace_loaded());
  EXPECT_EQ(fresh_tl.timeline_data().total_events(), 1u);
  EXPECT_EQ(fresh_tl.timeline_data().GetEntryName(0), "async_req");
  EXPECT_THAT(fresh_tl.timeline_data().EntryStartUs(0), DoubleEq(5.0));
  EXPECT_THAT(fresh_tl.timeline_data().EntryTotalUs(0), DoubleEq(3.0));
  EXPECT_FALSE(fresh_tl.timeline_data().counter_data_by_group_index.empty());
}

TEST(PackedXchnIngestorTest,
     DirectLifecycleReusesFallbackArenaAcrossCompleteAndAsyncSlices) {
  xprof::TraceDataResponse header =
      MakeBasicXchnFrame(0, "fallback_op_a", 10'000'000'000ULL);
  header.add_interned_strings("fallback_op_b");
  header.add_interned_strings("fallback_async");
  xprof::DetailItem* detail = header.add_details();
  detail->set_name("mpmd_pipeline_view");
  detail->set_value(true);

  xprof::TraceEventSeries complete_part1;
  complete_part1.mutable_metadata()->set_process_id(1);
  complete_part1.mutable_metadata()->set_thread_id(10);
  complete_part1.add_deltas(1'000'000ULL);
  complete_part1.add_durations(500'000ULL);
  complete_part1.add_name_refs(1);
  xprof::TraceEventSeries complete_part2;
  complete_part2.add_deltas(2'000'000ULL);
  complete_part2.add_durations(750'000ULL);
  complete_part2.add_name_refs(2);

  xprof::TraceEventSeries async_part1;
  async_part1.mutable_metadata()->set_process_id(1);
  async_part1.mutable_metadata()->set_name_ref(3);
  async_part1.add_deltas(4'000'000ULL);
  async_part1.add_durations(0ULL);
  async_part1.add_event_metadata()->set_flow_id(777);
  xprof::TraceEventSeries async_part2;
  async_part2.add_deltas(2'000'000ULL);
  async_part2.add_durations(0ULL);
  async_part2.add_event_metadata()->set_flow_id(777);

  std::string raw_response;
  ASSERT_TRUE(header.SerializeToString(&raw_response));
  AppendLengthDelimitedField(
      raw_response, 1,
      complete_part1.SerializeAsString() + complete_part2.SerializeAsString());
  AppendLengthDelimitedField(
      raw_response, 3,
      async_part1.SerializeAsString() + async_part2.SerializeAsString());

  const absl::StatusOr<std::string> compressed =
      tensorflow::profiler::ZstdCompression::Compress(raw_response);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  data_provider.BeginIncrementalLoad(timeline);

  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/true,
                 /*visible_range_from_url=*/std::nullopt,
                 /*initial_full_timespan=*/std::nullopt,
                 /*initial_mpmd_pipeline_view=*/false);
  EXPECT_TRUE(ingestor.active());
  EXPECT_FALSE(ingestor.has_fallback_arena_for_test());

  size_t next_frame_idx = 0;
  ingestor.AppendPayload(*compressed, next_frame_idx);
  EXPECT_EQ(next_frame_idx, 1u);

  int details_calls = 0;
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [&](const xprof::TraceDataResponse& hdr) {
    if (hdr.details_size() > 0) ++details_calls;
  };
  EXPECT_TRUE(ingestor.Step(2, absl::Milliseconds(8), false, clock_fn,
                            on_details, data_provider, timeline));
  EXPECT_TRUE(ingestor.has_fallback_arena_for_test());
  EXPECT_EQ(details_calls, 1);

  while (ingestor.Step(16, absl::Milliseconds(8), false, clock_fn, on_details,
                       data_provider, timeline)) {
  }
  EXPECT_TRUE(ingestor.has_fallback_arena_for_test());

  const PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, data_provider, timeline);
  data_provider.FinishIncrementalLoad();
  EXPECT_FALSE(ingestor.active());
  EXPECT_FALSE(ingestor.has_fallback_arena_for_test());
  EXPECT_TRUE(res.full_trace_loaded);
  EXPECT_TRUE(res.mpmd_pipeline_view);
  EXPECT_EQ(res.frame_summaries.size(), 1u);
  EXPECT_EQ(timeline.timeline_data().total_events(), 3u);
}

TEST(PackedXchnIngestorTest,
     ReleaseZstdBufferDuringActiveFrameAndMaxEventsBudget) {
  const xprof::TraceDataResponse frame =
      MakeBasicXchnFrame(500, "active_op", 1'000'000'000ULL);
  const absl::StatusOr<std::string> compressed =
      CompressTraceDataResponse(frame);
  ASSERT_TRUE(compressed.ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  data_provider.BeginIncrementalLoad(timeline);

  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
  size_t next_frame_idx = 0;
  ingestor.AppendPayload(*compressed, next_frame_idx);

  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};
  // Step(0, ...) is a no-op returning true while work remains.
  EXPECT_TRUE(ingestor.Step(0, absl::Milliseconds(8), false, clock_fn,
                            on_details, data_provider, timeline));
  EXPECT_EQ(ingestor.total_staged_events(), 0u);

  // Step 100 events, release Zstd buffer while frame_active_ is true (safe
  // because extracted slices own their buffers independently), then drain the
  // remaining 400 events.
  ASSERT_TRUE(ingestor.Step(100, absl::Milliseconds(8), false, clock_fn,
                            on_details, data_provider, timeline));
  EXPECT_EQ(ingestor.total_staged_events(), 100u);
  EXPECT_GT(ingestor.zstd_capacity(), 0u);
  ingestor.ReleaseZstdBuffer();
  EXPECT_EQ(ingestor.zstd_capacity(), 0u);

  while (ingestor.Step(100, absl::Milliseconds(8), false, clock_fn, on_details,
                       data_provider, timeline)) {
  }
  ingestor.Finish(clock_fn, on_details, data_provider, timeline);
  data_provider.FinishIncrementalLoad();
  EXPECT_EQ(timeline.timeline_data().total_events(), 500u);
  EXPECT_EQ(ingestor.zstd_capacity(), 0u);
}

TEST(PackedXchnIngestorTest,
     AsyncTrackPreservesTidMergesMetadataBidirectionallyAndClampsNegDelta) {
  xprof::TraceDataResponse frame = MakeBasicXchnFrame(0, "comp_dst");
  for (absl::string_view s :
       {"async_tid", "Tpu Launch", "async_neg", "comp_ref", "kGeneric",
        "op_from_end", "mod_from_end", "op_from_begin", "mod_from_begin",
        "async_keep_begin", "async_oob_end", "async_dup_frame", "async_noflow",
        "Gpu Launch"}) {
    frame.add_interned_strings(std::string(s));
  }
  // Indices: 1=comp_dst, 2=async_tid, 3=Tpu Launch, 4=async_neg, 5=comp_ref,
  // 6=kGeneric, 7=op_from_end, 8=mod_from_end, 9=op_from_begin,
  // 10=mod_from_begin, 11=async_keep_begin, 12=async_oob_end,
  // 13=async_dup_frame, 14=async_noflow, 15=Gpu Launch.

  xprof::TraceEventSeries* comp = frame.add_complete_events();
  comp->mutable_metadata()->set_process_id(1);
  comp->mutable_metadata()->set_thread_id(10);
  comp->add_deltas(2'000'000ULL);
  comp->add_durations(500'000ULL);
  comp->add_name_refs(1);
  comp->add_event_metadata()->set_flow_id(555);
  comp->add_deltas(1'000'000ULL);
  comp->add_durations(500'000ULL);
  comp->add_name_refs(5);
  xprof::TraceEventMetadata* ref_m0 = comp->add_event_metadata();
  ref_m0->set_flow_id(556);
  ref_m0->set_flow_category(3);
  comp->add_deltas(1'000'000ULL);
  comp->add_durations(500'000ULL);
  comp->add_name_refs(5);
  xprof::TraceEventMetadata* ref_m1 = comp->add_event_metadata();
  ref_m1->set_flow_id(556);
  ref_m1->set_flow_category(3);
  comp->add_deltas(1'000'000ULL);
  comp->add_durations(500'000ULL);
  comp->add_name_refs(1);
  comp->add_event_metadata()->set_flow_id(557);

  // Async 0: Begin has generic flow_category + unset uid/group/hlo; End fills
  // all of them.
  xprof::TraceEventSeries* a0 = frame.add_async_events();
  a0->mutable_metadata()->set_process_id(1);
  a0->mutable_metadata()->set_thread_id(42);
  a0->mutable_metadata()->set_name_ref(2);
  a0->add_deltas(500'000ULL);
  a0->add_durations(0ULL);
  xprof::TraceEventMetadata* a0_b = a0->add_event_metadata();
  a0_b->set_flow_id(555);
  a0_b->set_flow_category(6);
  a0->add_deltas(500'000ULL);
  a0->add_durations(0ULL);
  xprof::TraceEventMetadata* a0_e = a0->add_event_metadata();
  a0_e->set_flow_id(555);
  a0_e->set_flow_category(3);
  a0_e->set_serial(404);
  a0_e->set_group_id(77);
  a0_e->set_hlo_op_ref(7);
  a0_e->set_hlo_module_ref(8);

  // Async 1: Begin already populated -> End must NOT overwrite any field!
  xprof::TraceEventSeries* a_keep = frame.add_async_events();
  a_keep->mutable_metadata()->set_process_id(1);
  a_keep->mutable_metadata()->set_thread_id(42);
  a_keep->mutable_metadata()->set_name_ref(11);
  a_keep->add_deltas(600'000ULL);
  a_keep->add_durations(0ULL);
  xprof::TraceEventMetadata* ak_b = a_keep->add_event_metadata();
  ak_b->set_flow_id(557);
  ak_b->set_flow_category(3);
  ak_b->set_serial(909);
  ak_b->set_group_id(88);
  ak_b->set_hlo_op_ref(9);
  ak_b->set_hlo_module_ref(10);
  a_keep->add_deltas(300'000ULL);
  a_keep->add_durations(0ULL);
  xprof::TraceEventMetadata* ak_e = a_keep->add_event_metadata();
  ak_e->set_flow_id(557);
  ak_e->set_flow_category(15);
  ak_e->set_serial(111);
  ak_e->set_group_id(11);
  ak_e->set_hlo_op_ref(7);
  ak_e->set_hlo_module_ref(8);

  // Async 2: Out-of-order End (ev.ts_ps < begin_ev.ts_ps) swaps timestamps,
  // plus flow_id==0 Begin/End pair where Begin has flow_category == -1 and End
  // populates flow_category ("Tpu Launch").
  xprof::TraceEventSeries* a_ooo = frame.add_async_events();
  a_ooo->mutable_metadata()->set_process_id(1);
  a_ooo->mutable_metadata()->set_name_ref(12);
  a_ooo->add_deltas(2'000'000ULL);
  a_ooo->add_durations(0ULL);
  a_ooo->add_event_metadata()->set_flow_id(558);
  a_ooo->add_deltas(static_cast<uint64_t>(int64_t{-500'000}));
  a_ooo->add_durations(0ULL);
  a_ooo->add_event_metadata()->set_flow_id(558);

  xprof::TraceEventSeries* a_noflow = frame.add_async_events();
  a_noflow->mutable_metadata()->set_process_id(1);
  a_noflow->mutable_metadata()->set_name_ref(14);
  a_noflow->add_deltas(2'200'000ULL);
  a_noflow->add_durations(0ULL);
  a_noflow->add_event_metadata();
  a_noflow->add_deltas(100'000ULL);
  a_noflow->add_durations(0ULL);
  a_noflow->add_event_metadata()->set_flow_category(3);

  // Same-series zero-duration Begin/End pair (`ev.ts_ps == begin_ev.ts_ps` with
  // `inserted_this_call.contains(key) == true`) and `flow_id == 0` pair where
  // both Begin and End omit `flow_category` (`ev.flow_category < 0`).
  xprof::TraceEventSeries* a_zero_dur = frame.add_async_events();
  a_zero_dur->mutable_metadata()->set_process_id(1);
  a_zero_dur->mutable_metadata()->set_name_ref(14);
  a_zero_dur->add_deltas(2'500'000ULL);
  a_zero_dur->add_durations(0ULL);
  a_zero_dur->add_event_metadata();
  a_zero_dur->add_deltas(0ULL);
  a_zero_dur->add_durations(0ULL);
  a_zero_dur->add_event_metadata();

  // Generic-to-Generic async pair (`begin == kGeneric && ev == kGeneric`).
  xprof::TraceEventSeries* a_gen = frame.add_async_events();
  a_gen->mutable_metadata()->set_process_id(1);
  a_gen->mutable_metadata()->set_name_ref(14);
  a_gen->add_deltas(2'600'000ULL);
  a_gen->add_durations(0ULL);
  xprof::TraceEventMetadata* ag_b = a_gen->add_event_metadata();
  ag_b->set_flow_id(560);
  ag_b->set_flow_category(6);
  a_gen->add_deltas(100'000ULL);
  a_gen->add_durations(0ULL);
  xprof::TraceEventMetadata* ag_e = a_gen->add_event_metadata();
  ag_e->set_flow_id(560);
  ag_e->set_flow_category(6);

  // Async 3: Negative delta clamps to 0 ps.
  xprof::TraceEventSeries* a1 = frame.add_async_events();
  a1->mutable_metadata()->set_process_id(1);
  a1->mutable_metadata()->set_thread_id(43);
  a1->mutable_metadata()->set_name_ref(4);
  a1->add_deltas(1'000'000ULL);
  a1->add_durations(100'000ULL);
  a1->add_deltas(static_cast<uint64_t>(int64_t{-5'000'000}));
  a1->add_durations(200'000ULL);

  // Async 4: Cross-frame Begin; frame 2 sends duplicate same-ts Begin (ignored)
  // then valid End.
  xprof::TraceEventSeries* a_dup0 = frame.add_async_events();
  a_dup0->mutable_metadata()->set_process_id(1);
  a_dup0->mutable_metadata()->set_name_ref(13);
  a_dup0->add_deltas(3'000'000ULL);
  a_dup0->add_durations(0ULL);
  a_dup0->add_event_metadata()->set_flow_id(559);

  xprof::TraceDataResponse frame2;
  xprof::TraceEventSeries* a_dup1 = frame2.add_async_events();
  a_dup1->mutable_metadata()->set_process_id(1);
  a_dup1->mutable_metadata()->set_name_ref(13);
  a_dup1->add_deltas(3'000'000ULL);
  a_dup1->add_durations(0ULL);
  a_dup1->add_event_metadata()->set_flow_id(559);
  a_dup1->add_deltas(400'000ULL);
  a_dup1->add_durations(0ULL);
  a_dup1->add_event_metadata()->set_flow_id(559);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame2, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  RunPackedXchnDirect(payload, data_provider, timeline);

  const FlameChartTimelineData& data = timeline.timeline_data();
  bool found_async_tid_group = false;
  for (const Group& group : data.groups) {
    if (group.name == "async_tid") {
      found_async_tid_group = true;
      EXPECT_EQ(group.tid, 42u);
    }
  }
  EXPECT_TRUE(found_async_tid_group);

  const auto it_555 = data.flow_line_ranges_by_flow_id.find(555);
  const auto it_556 = data.flow_line_ranges_by_flow_id.find(556);
  const auto it_557 = data.flow_line_ranges_by_flow_id.find(557);
  ASSERT_NE(it_555, data.flow_line_ranges_by_flow_id.end());
  ASSERT_NE(it_556, data.flow_line_ranges_by_flow_id.end());
  ASSERT_NE(it_557, data.flow_line_ranges_by_flow_id.end());
  EXPECT_EQ(data.flow_lines[it_555->second.begin].category,
            data.flow_lines[it_556->second.begin].category);
  // Flow 557 began with `Tpu Launch` and ended with `Gpu Launch`: must preserve
  // `Tpu Launch` rather than overwriting with End's category.
  EXPECT_EQ(data.flow_lines[it_557->second.begin].category,
            data.flow_lines[it_556->second.begin].category);

  bool found_merged = false;
  bool found_kept = false;
  bool found_ooo = false;
  bool found_dup = false;
  bool found_clamped = false;
  bool found_zero_dur = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    if (name == "async_tid") {
      found_merged = true;
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i),
                std::optional<uint32_t>(404u));
      EXPECT_EQ(data.sparse_entry_group_ids.Find(i),
                std::optional<int64_t>(77));
      const absl::flat_hash_map<std::string, std::string> args =
          data.GetEntryArgs(i);
      EXPECT_EQ(args.at("hlo_op"), "op_from_end");
      EXPECT_EQ(args.at("hlo_module"), "mod_from_end");
    } else if (name == "async_keep_begin") {
      found_kept = true;
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i),
                std::optional<uint32_t>(909u));
      EXPECT_EQ(data.sparse_entry_group_ids.Find(i),
                std::optional<int64_t>(88));
      const absl::flat_hash_map<std::string, std::string> args =
          data.GetEntryArgs(i);
      EXPECT_EQ(args.at("hlo_op"), "op_from_begin");
      EXPECT_EQ(args.at("hlo_module"), "mod_from_begin");
    } else if (name == "async_oob_end") {
      found_ooo = true;
      EXPECT_THAT(data.EntryStartUs(i), DoubleEq(1.5));
      EXPECT_THAT(data.EntryTotalUs(i), DoubleEq(0.5));
    } else if (name == "async_dup_frame") {
      found_dup = true;
      EXPECT_THAT(data.EntryStartUs(i), DoubleEq(3.0));
      EXPECT_THAT(data.EntryTotalUs(i), DoubleEq(0.4));
    } else if (name == "async_neg" && data.EntryStartPs(i) == 0ULL) {
      found_clamped = true;
    } else if (name == "async_noflow" && data.EntryStartPs(i) == 2'500'000ULL &&
               data.EntryTotalUs(i) == 0.0) {
      found_zero_dur = true;
    }
  }
  EXPECT_TRUE(found_merged);
  EXPECT_TRUE(found_kept);
  EXPECT_TRUE(found_ooo);
  EXPECT_TRUE(found_dup);
  EXPECT_TRUE(found_clamped);
  EXPECT_TRUE(found_zero_dur);
}

TEST(PackedXchnIngestorTest, MetadataStringRemapFramingBudgetAndResetEdges) {
  // Frame 0: non-empty interned_strings(0) forces standalone remap immediately
  // + inverted timespan + initial details + process/thread metadata.
  xprof::TraceDataResponse f0;
  f0.set_full_timespan_start_ps(5'000'000'000ULL);
  f0.set_full_timespan_end_ps(1'000'000'000ULL);
  f0.add_interned_strings("f0_op");
  xprof::DetailItem* d0 = f0.add_details();
  d0->set_name("flag_a");
  d0->set_value(false);
  xprof::DetailItem* d1 = f0.add_details();
  d1->set_name("mpmd_pipeline_view");
  d1->set_value(false);
  xprof::Process* p0 = f0.mutable_metadata()->add_processes();
  p0->set_id(1);
  p0->set_name("TPU:0");
  p0->set_sort_index(1);
  xprof::Thread* t0 = p0->add_threads();
  t0->set_id(10);
  t0->set_name("Ops");
  t0->set_sort_index(1);
  xprof::TraceEventSeries* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000ULL);
  s0->add_durations(200'000ULL);
  s0->add_name_refs(0);
  // OOB string ref in remapped mode -> resolves to "".
  s0->add_deltas(500'000ULL);
  s0->add_durations(100'000ULL);
  s0->add_name_refs(99);

  // Frame 1: prefix-append while string_to_id_ is already populated + update
  // existing detail + repeat existing process/thread with empty names + valid
  // timespan.
  xprof::TraceDataResponse f1;
  f1.set_full_timespan_start_ps(0ULL);
  f1.set_full_timespan_end_ps(10'000'000'000ULL);
  f1.add_interned_strings("f1_appended");
  xprof::DetailItem* d2 = f1.add_details();
  d2->set_name("flag_a");
  d2->set_value(true);
  xprof::DetailItem* d3 = f1.add_details();
  d3->set_name("mpmd_pipeline_view");
  d3->set_value(true);
  xprof::Process* p1 = f1.mutable_metadata()->add_processes();
  p1->set_id(1);
  xprof::Thread* t1 = p1->add_threads();
  t1->set_id(10);
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(2'000'000ULL);
  s1->add_durations(200'000ULL);
  s1->add_name_refs(2);
  // OOB string ref in identity mode.
  s1->add_deltas(500'000ULL);
  s1->add_durations(100'000ULL);
  s1->add_name_refs(99);

  // Frame 2: standalone table deduplicating "f1_appended" + adding "f2_new".
  xprof::TraceDataResponse f2;
  f2.add_interned_strings("");
  f2.add_interned_strings("f1_appended");
  f2.add_interned_strings("f2_new");
  xprof::TraceEventSeries* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(3'000'000ULL);
  s2->add_durations(200'000ULL);
  s2->add_name_refs(1);
  s2->add_deltas(500'000ULL);
  s2->add_durations(100'000ULL);
  s2->add_name_refs(2);

  // Frame 3 & Frame 4: 5-frame stream exercises frames_flushed_ == 3 while
  // pending_compressed_frames_ is still non-empty, OOB async name_ref in both
  // identity & remapped modes, start-only timespan, and counter step yield.
  xprof::TraceDataResponse f3;
  f3.set_full_timespan_start_ps(0ULL);
  f3.add_interned_strings("f3_async");
  xprof::TraceEventSeries* a3 = f3.add_async_events();
  a3->mutable_metadata()->set_process_id(1);
  a3->mutable_metadata()->set_name_ref(4);
  a3->add_deltas(4'000'000ULL);
  a3->add_durations(200'000ULL);
  xprof::TraceEventSeries* a3_oob = f3.add_async_events();
  a3_oob->mutable_metadata()->set_process_id(1);
  a3_oob->mutable_metadata()->set_name_ref(99);
  a3_oob->add_deltas(4'100'000ULL);
  a3_oob->add_durations(100'000ULL);

  xprof::TraceDataResponse f4;
  f4.add_interned_strings("");
  f4.add_interned_strings("f4_ctr");
  xprof::TraceEventSeries* a4_oob = f4.add_async_events();
  a4_oob->mutable_metadata()->set_process_id(1);
  a4_oob->mutable_metadata()->set_name_ref(99);
  a4_oob->add_deltas(4'200'000ULL);
  a4_oob->add_durations(100'000ULL);
  for (int c = 0; c < 2; ++c) {
    xprof::TraceEventSeries* cs = f4.add_counter_events();
    cs->mutable_metadata()->set_process_id(1);
    cs->mutable_metadata()->set_name_ref(1);
    cs->add_deltas(1'000'000ULL);
    cs->add_event_metadata()->set_counter_value_double(1.0 + c);
  }

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f2, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f3, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f4, payload).ok());
  // Zero-length sentinel terminates AppendPayload loop cleanly.
  std::string zero_sentinel = payload;
  zero_sentinel.append("\x00\x00\x00\x00", 4);
  // Truncated frame_len > remaining bytes also terminates cleanly.
  std::string trunc_payload(tensorflow::profiler::kXChunkMagic);
  trunc_payload.append(
      "\xFF\x00\x00\x00"
      "abc",
      7);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(false);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(true, true, std::nullopt, std::nullopt, false);
  size_t next_idx = 0;
  ingestor.AppendPayload("", next_idx);
  EXPECT_EQ(next_idx, 0u);
  // Header-only `"XCHN"` payload (0-iteration loop).
  ingestor.AppendPayload(tensorflow::profiler::kXChunkMagic, next_idx);
  EXPECT_EQ(next_idx, 0u);
  ingestor.AppendPayload(trunc_payload, next_idx);
  EXPECT_EQ(next_idx, 0u);
  ingestor.AppendPayload(zero_sentinel, next_idx);
  EXPECT_EQ(next_idx, 5u);

  // Enforce zero time budget so Step yields immediately after activating Frame
  // 0, then step 1 event at a time to exercise counter-loop yield and
  // frames_flushed_ == 3 with pending frames remaining.
  absl::Time now = absl::UnixEpoch();
  const auto clock_fn = [&now]() {
    now += absl::Milliseconds(1);
    return now;
  };
  std::vector<std::pair<std::string, bool>> seen_details;
  const auto on_details = [&](const xprof::TraceDataResponse& hdr) {
    for (const xprof::DetailItem& d : hdr.details()) {
      seen_details.emplace_back(d.name(), d.value());
    }
  };
  EXPECT_TRUE(ingestor.Step(100, absl::ZeroDuration(), true, clock_fn,
                            on_details, dp, timeline));
  while (ingestor.Step(1, absl::Milliseconds(8), false, clock_fn, on_details,
                       dp, timeline)) {
  }
  const PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_TRUE(res.mpmd_pipeline_view);
  ASSERT_TRUE(res.full_timespan.has_value());
  EXPECT_THAT(res.full_timespan->first, DoubleEq(0.0));
  EXPECT_THAT(res.full_timespan->second, DoubleEq(10.0));
  EXPECT_THAT(
      seen_details,
      ElementsAre(Pair("flag_a", false), Pair("mpmd_pipeline_view", false),
                  Pair("flag_a", true), Pair("mpmd_pipeline_view", true)));
  const FlameChartTimelineData& td = timeline.timeline_data();
  EXPECT_EQ(td.total_events(), 9u);
  EXPECT_EQ(td.GetEntryName(0), "f0_op");

  // Direct Finish() on a 2-frame stream exercises Finish's multi-iteration
  // while(Step(...)) drain loop.
  {
    std::string two_frames(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(f0, two_frames).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f1, two_frames).ok());
    Timeline df_tl(palette);
    DataProvider df_dp;
    df_dp.BeginIncrementalLoad(df_tl);
    PackedXchnIngestor df_ing;
    df_ing.Begin(true, false, std::nullopt, std::nullopt, false);
    size_t df_idx = 0;
    df_ing.AppendPayload(two_frames, df_idx);
    const PackedXchnIngestor::FinishResult df_res =
        df_ing.Finish(clock_fn, on_details, df_dp, df_tl);
    df_dp.FinishIncrementalLoad();
    EXPECT_TRUE(df_res.full_trace_loaded);
    EXPECT_EQ(df_tl.timeline_data().total_events(), 4u);
  }

  // Empty Finish (min_observed_start_ps_ == max) + Reset() with non-empty
  // async_tracks_.
  Timeline empty_tl(palette);
  DataProvider empty_dp;
  const PackedXchnIngestor::FinishResult empty_res =
      RunPackedXchnDirect("", empty_dp, empty_tl);
  EXPECT_TRUE(empty_res.full_trace_loaded);
  EXPECT_EQ(empty_tl.timeline_data().total_events(), 0u);

  ingestor.Begin(true, false, std::nullopt, std::nullopt, false);
  size_t reset_idx = 0;
  ingestor.AppendPayload(payload, reset_idx);
  while (ingestor.Step(100, absl::Milliseconds(8), false, clock_fn, on_details,
                       empty_dp, empty_tl)) {
  }
  ingestor.Reset();
  EXPECT_FALSE(ingestor.active());
}

TEST(PackedXchnIngestorTest, OversizedFramesFallbackPhasesAndCorruptSlices) {
  constexpr size_t kOver8MiB = (8u << 20) + 65536u;
  const std::string big_zeros(kOver8MiB, '\0');

  // (a) Corrupt Zstd frame whose header declares > 8 MiB decompressed size.
  ASSERT_OK_AND_ASSIGN(
      std::string corrupt_big_zstd,
      tensorflow::profiler::ZstdCompression::Compress(big_zeros));
  corrupt_big_zstd[corrupt_big_zstd.size() - 2] ^= 0xFF;

  // (b) > 8 MiB payload with trailing incomplete varint failing
  // `IncrementalWireSplitter::Finish()`.
  std::string bad_split_raw;
  AppendLengthDelimitedField(bad_split_raw, 99, big_zeros);
  bad_split_raw.push_back(static_cast<char>(0x80));
  ASSERT_OK_AND_ASSIGN(
      const std::string bad_split_zstd,
      tensorflow::profiler::ZstdCompression::Compress(bad_split_raw));

  // (c) > 8 MiB payload passing Split but failing frame_header ParseFromString.
  std::string bad_hdr_raw;
  AppendLengthDelimitedField(bad_hdr_raw, 99, big_zeros);
  AppendLengthDelimitedField(bad_hdr_raw, 4, std::string("\x80", 1));
  ASSERT_OK_AND_ASSIGN(
      const std::string bad_hdr_zstd,
      tensorflow::profiler::ZstdCompression::Compress(bad_hdr_raw));

  // (c2) Small (<= 8 MiB) payload passing Split but failing ParseFromString.
  std::string small_bad_hdr_raw;
  AppendLengthDelimitedField(small_bad_hdr_raw, 4, std::string("\x80", 1));
  ASSERT_OK_AND_ASSIGN(
      const std::string small_bad_hdr_zstd,
      tensorflow::profiler::ZstdCompression::Compress(small_bad_hdr_raw));

  // (d) > 8 MiB header metadata + small complete & async slices -> streamed
  // through the 8 MiB window and Zstd buffer released immediately.
  xprof::TraceDataResponse big_meta_frame = MakeBasicXchnFrame(1, "big_meta");
  big_meta_frame.add_interned_strings("big_async");
  xprof::TraceEventSeries* ba = big_meta_frame.add_async_events();
  ba->mutable_metadata()->set_process_id(1);
  ba->mutable_metadata()->set_name_ref(2);
  ba->add_deltas(2'000'000ULL);
  ba->add_durations(300'000ULL);
  std::string big_meta_raw;
  ASSERT_TRUE(big_meta_frame.SerializeToString(&big_meta_raw));
  AppendLengthDelimitedField(big_meta_raw, 99, big_zeros);
  ASSERT_OK_AND_ASSIGN(
      const std::string big_meta_zstd,
      tensorflow::profiler::ZstdCompression::Compress(big_meta_raw));

  // (e) > 8 MiB complete slice -> streamed into `large_slice_staging_` and
  // Zstd buffer released immediately after activation.
  std::string big_slice_series;
  AppendLengthDelimitedField(big_slice_series, 99, big_zeros);
  std::string big_slice_raw;
  AppendLengthDelimitedField(big_slice_raw, 1, big_slice_series);
  ASSERT_OK_AND_ASSIGN(
      const std::string big_slice_zstd,
      tensorflow::profiler::ZstdCompression::Compress(big_slice_raw));

  // (f) Fallback complete series (kBeginBit + kEndBit + short durations/names),
  // second fallback reusing fallback_arena_, unparseable/empty/truncated
  // complete & async slices, and fallback async slice with short fields.
  const std::string force_fb("\x98\x06\x01", 3);
  const std::string corrupt_meta("\x2a\x01\x80", 3);
  xprof::TraceDataResponse fb_hdr;
  fb_hdr.add_interned_strings("");
  fb_hdr.add_interned_strings("fb_split");
  fb_hdr.add_interned_strings("fb_async");
  xprof::TraceEventSeries fb_comp1;
  fb_comp1.mutable_metadata()->set_process_id(1);
  fb_comp1.mutable_metadata()->set_thread_id(10);
  fb_comp1.mutable_metadata()->set_name_ref(1);
  fb_comp1.add_deltas(1'000'000ULL);
  fb_comp1.add_durations(100'000ULL | kBeginBit);
  fb_comp1.add_name_refs(1);
  fb_comp1.add_deltas(0ULL);
  fb_comp1.add_durations(500'000ULL | kEndBit);
  xprof::TraceEventSeries fb_comp2;
  fb_comp2.mutable_metadata()->set_process_id(1);
  fb_comp2.mutable_metadata()->set_thread_id(10);
  fb_comp2.mutable_metadata()->set_name_ref(1);
  fb_comp2.add_deltas(3'000'000ULL);  // Missing durations & name_refs.

  xprof::TraceEventSeries trunc_comp;
  trunc_comp.mutable_metadata()->set_process_id(1);
  trunc_comp.mutable_metadata()->set_thread_id(10);
  trunc_comp.add_deltas(4'000'000ULL);
  trunc_comp.add_durations(100'000ULL);
  trunc_comp.add_name_refs(1);

  xprof::TraceEventSeries trunc_async;
  trunc_async.mutable_metadata()->set_process_id(1);
  trunc_async.mutable_metadata()->set_name_ref(2);
  trunc_async.add_deltas(5'000'000ULL);
  trunc_async.add_durations(100'000ULL);

  xprof::TraceEventSeries fb_async;
  fb_async.mutable_metadata()->set_process_id(1);
  fb_async.mutable_metadata()->set_name_ref(2);
  fb_async.add_deltas(6'000'000ULL);
  fb_async.add_durations(200'000ULL);
  fb_async.add_name_refs(2);
  fb_async.add_deltas(500'000ULL);  // Short durations & name_refs.

  xprof::TraceEventSeries empty_series;
  empty_series.mutable_metadata()->set_process_id(1);
  empty_series.mutable_metadata()->set_thread_id(10);

  std::string fb_raw;
  ASSERT_TRUE(fb_hdr.SerializeToString(&fb_raw));
  AppendLengthDelimitedField(fb_raw, 1, "\x80");  // Unparseable complete.
  AppendLengthDelimitedField(fb_raw, 1, empty_series.SerializeAsString());
  AppendLengthDelimitedField(fb_raw, 1,
                             fb_comp1.SerializeAsString() + force_fb);
  AppendLengthDelimitedField(fb_raw, 1,
                             fb_comp2.SerializeAsString() + force_fb);
  AppendLengthDelimitedField(fb_raw, 1,
                             trunc_comp.SerializeAsString() + corrupt_meta);
  AppendLengthDelimitedField(fb_raw, 3, "\x80");  // Unparseable async.
  AppendLengthDelimitedField(fb_raw, 3, empty_series.SerializeAsString());
  AppendLengthDelimitedField(fb_raw, 3,
                             trunc_async.SerializeAsString() + corrupt_meta);
  AppendLengthDelimitedField(fb_raw, 3,
                             fb_async.SerializeAsString() + force_fb);
  ASSERT_OK_AND_ASSIGN(const std::string fb_zstd,
                       tensorflow::profiler::ZstdCompression::Compress(fb_raw));

  std::string payload(tensorflow::profiler::kXChunkMagic);
  AppendRawFramedBlob(corrupt_big_zstd, payload);
  AppendRawFramedBlob(bad_split_zstd, payload);
  AppendRawFramedBlob(bad_hdr_zstd, payload);
  AppendRawFramedBlob(small_bad_hdr_zstd, payload);
  AppendRawFramedBlob(big_meta_zstd, payload);
  AppendRawFramedBlob(big_slice_zstd, payload);
  AppendRawFramedBlob(fb_zstd, payload);
  // Trailing invalid frame exercises `ActivateNextCompressedFrame` exhausting
  // `pending_compressed_frames_` after `FrameActivationResult::kInvalid`.
  AppendRawFramedBlob(small_bad_hdr_zstd, payload);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res =
      RunPackedXchnDirect(payload, dp, timeline, /*step_budget=*/128,
                          /*record_summaries=*/true);
  EXPECT_TRUE(res.full_trace_loaded);
  EXPECT_GE(timeline.timeline_data().total_events(), 4u);

  // Fresh ingestor with ONLY a fallback async slice allocates fallback_arena_
  // inside ProcessAsyncSlice (without a preceding complete fallback).
  std::string async_only_raw;
  ASSERT_TRUE(fb_hdr.SerializeToString(&async_only_raw));
  AppendLengthDelimitedField(async_only_raw, 3,
                             fb_async.SerializeAsString() + force_fb);
  ASSERT_OK_AND_ASSIGN(
      const std::string async_only_zstd,
      tensorflow::profiler::ZstdCompression::Compress(async_only_raw));
  Timeline ao_tl(palette);
  DataProvider ao_dp;
  const PackedXchnIngestor::FinishResult ao_res =
      RunPackedXchnDirect(async_only_zstd, ao_dp, ao_tl);
  EXPECT_TRUE(ao_res.full_trace_loaded);
  // Paired-async-only frame without full_timespan_start_ps=0 so paired
  // `begin_ev.ts_ps` lowers `min_observed_start_ps_`.
  {
    xprof::TraceDataResponse paired_only;
    paired_only.add_interned_strings("");
    paired_only.add_interned_strings("paired_min");
    xprof::TraceEventSeries* a = paired_only.add_async_events();
    a->mutable_metadata()->set_process_id(1);
    a->mutable_metadata()->set_name_ref(1);
    a->add_deltas(5'000'000ULL);
    a->add_durations(0ULL);
    a->add_event_metadata()->set_flow_id(901);
    a->add_deltas(1'000'000ULL);
    a->add_durations(0ULL);
    a->add_event_metadata()->set_flow_id(901);
    std::string p_payload(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(paired_only, p_payload).ok());
    Timeline p_tl(palette);
    DataProvider p_dp;
    const PackedXchnIngestor::FinishResult p_res =
        RunPackedXchnDirect(p_payload, p_dp, p_tl);
    EXPECT_TRUE(p_res.full_trace_loaded);
    EXPECT_EQ(p_tl.timeline_data().total_events(), 1u);
  }
}

TEST(PackedXchnIngestorTest, CancelRemovesOpenSpanOnWireAndFallbackPaths) {
  // Frame 0: `cancelled` opens at 1000 us and encloses `child` [1100, 1200] us.
  // Frame 1: `cancelled` is cancelled, then `after` runs [2000, 2100] us.
  xprof::TraceDataResponse hdr;
  hdr.add_interned_strings("");
  hdr.add_interned_strings("cancelled");
  hdr.add_interned_strings("child");
  hdr.add_interned_strings("after");
  xprof::Process* proc = hdr.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  xprof::TraceEventSeries s0;
  s0.mutable_metadata()->set_process_id(1);
  s0.mutable_metadata()->set_thread_id(10);
  s0.add_deltas(1'000'000'000ULL);
  s0.add_durations(500'000'000ULL | kBeginBit);
  s0.add_name_refs(1);
  s0.add_deltas(100'000'000ULL);
  s0.add_durations(100'000'000ULL);
  s0.add_name_refs(2);
  xprof::TraceEventSeries s1;
  s1.mutable_metadata()->set_process_id(1);
  s1.mutable_metadata()->set_thread_id(10);
  s1.add_deltas(1'000'000'000ULL);
  s1.add_durations(600'000'000ULL | kBeginBit | kEndBit);
  s1.add_name_refs(1);
  s1.add_deltas(1'000'000'000ULL);
  s1.add_durations(100'000'000ULL);
  s1.add_name_refs(3);

  std::string wire_payload(tensorflow::profiler::kXChunkMagic);
  // Trailing bytes the wire reader rejects force the proto fallback.
  const std::string force_fb("\x98\x06\x01", 3);
  std::string fb_payload(tensorflow::profiler::kXChunkMagic);
  for (const xprof::TraceEventSeries* series : {&s0, &s1}) {
    xprof::TraceDataResponse wire_frame = hdr;
    *wire_frame.add_complete_events() = *series;
    ASSERT_TRUE(AppendCompressedXChunkFrame(wire_frame, wire_payload).ok());

    std::string fb_raw;
    ASSERT_TRUE(hdr.SerializeToString(&fb_raw));
    AppendLengthDelimitedField(fb_raw, 1,
                               series->SerializeAsString() + force_fb);
    ASSERT_OK_AND_ASSIGN(
        const std::string fb_zstd,
        tensorflow::profiler::ZstdCompression::Compress(fb_raw));
    AppendRawFramedBlob(fb_zstd, fb_payload);
  }

  for (const std::string& payload : {wire_payload, fb_payload}) {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    const PackedXchnIngestor::FinishResult res =
        RunPackedXchnDirect(payload, dp, timeline, /*step_budget=*/128,
                            /*record_summaries=*/true);
    const FlameChartTimelineData& data = timeline.timeline_data();
    ASSERT_EQ(data.total_events(), 2u);
    EXPECT_EQ(data.GetEntryName(0), "child");
    EXPECT_EQ(data.GetEntryName(1), "after");
    EXPECT_EQ(data.GetEntryLevelSafe(0), 0);
    EXPECT_EQ(data.GetEntryLevelSafe(1), 0);
    // The track shrinks back to one level, though Frame 0 was published with
    // two.
    EXPECT_EQ(timeline.observed_track_levels().GetForThreadTrack(
                  "TPU:0", "XLA Ops", /*pid=*/1, /*tid=*/10),
              1);
    // The cancel bounds its frame, unlike the begin piece it removes.
    ASSERT_THAT(res.frame_summaries, SizeIs(2));
    EXPECT_EQ(res.frame_summaries[0].min_start_ps, 1'100'000'000ULL);
    EXPECT_EQ(res.frame_summaries[0].max_end_ps, 1'200'000'000ULL);
    EXPECT_EQ(res.frame_summaries[1].min_start_ps, 1'000'000'000ULL);
    EXPECT_EQ(res.frame_summaries[1].max_end_ps, 2'100'000'000ULL);
  }
}

// Builds a wire XCHN payload and a payload whose series carry an unknown
// trailing field, which the wire reader rejects so the proto fallback runs.
void AppendWireAndFallbackFrames(const xprof::TraceDataResponse& hdr,
                                 int series_field_number,
                                 const xprof::TraceEventSeries& series,
                                 std::string& wire_payload,
                                 std::string& fb_payload) {
  xprof::TraceDataResponse wire_frame = hdr;
  if (series_field_number == 1) {
    *wire_frame.add_complete_events() = series;
  } else {
    *wire_frame.add_async_events() = series;
  }
  ASSERT_TRUE(AppendCompressedXChunkFrame(wire_frame, wire_payload).ok());

  const std::string force_fb("\x98\x06\x01", 3);
  std::string fb_raw;
  ASSERT_TRUE(hdr.SerializeToString(&fb_raw));
  AppendLengthDelimitedField(fb_raw, series_field_number,
                             series.SerializeAsString() + force_fb);
  ASSERT_OK_AND_ASSIGN(const std::string fb_zstd,
                       tensorflow::profiler::ZstdCompression::Compress(fb_raw));
  AppendRawFramedBlob(fb_zstd, fb_payload);
}

TEST(PackedXchnIngestorTest, CompleteEventMasksBit63OnWireAndFallbackPaths) {
  constexpr uint64_t kBit63 = 1ULL << 63;
  // `bit63_op` runs [1000, 1500] us with only bit 63 set above the payload;
  // `next_op` runs [2000, 2100] us on the same track.
  xprof::TraceDataResponse hdr;
  hdr.add_interned_strings("");
  hdr.add_interned_strings("bit63_op");
  hdr.add_interned_strings("next_op");
  xprof::Process* proc = hdr.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_thread_id(10);
  series.add_deltas(1'000'000'000ULL);
  series.add_durations(500'000'000ULL | kBit63);
  series.add_name_refs(1);
  series.add_deltas(1'000'000'000ULL);
  series.add_durations(100'000'000ULL);
  series.add_name_refs(2);

  std::string wire_payload(tensorflow::profiler::kXChunkMagic);
  std::string fb_payload(tensorflow::profiler::kXChunkMagic);
  AppendWireAndFallbackFrames(hdr, /*series_field_number=*/1, series,
                              wire_payload, fb_payload);

  for (const std::string& payload : {wire_payload, fb_payload}) {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    const PackedXchnIngestor::FinishResult res =
        RunPackedXchnDirect(payload, dp, timeline, /*step_budget=*/128,
                            /*record_summaries=*/true);
    const FlameChartTimelineData& data = timeline.timeline_data();
    ASSERT_EQ(data.total_events(), 2u);
    EXPECT_EQ(data.GetEntryName(0), "bit63_op");
    EXPECT_THAT(data.EntryStartUs(0), DoubleEq(1000.0));
    EXPECT_THAT(data.EntryTotalUs(0), DoubleEq(500.0));
    EXPECT_EQ(data.GetEntryName(1), "next_op");
    // An unmasked 2^63 ps span would enclose `next_op` and push it to level 1.
    EXPECT_EQ(data.GetEntryLevelSafe(0), 0);
    EXPECT_EQ(data.GetEntryLevelSafe(1), 0);
    ASSERT_THAT(res.frame_summaries, SizeIs(1));
    EXPECT_EQ(res.frame_summaries[0].min_start_ps, 1'000'000'000ULL);
    EXPECT_EQ(res.frame_summaries[0].max_end_ps, 2'100'000'000ULL);
  }
}

TEST(PackedXchnIngestorTest, AsyncEndpointsStripUpperBitsOnWireAndFallback) {
  constexpr uint64_t kBit63 = 1ULL << 63;
  // Zero-duration Begin/End endpoints at 5 us and 8 us carry upper bits only,
  // so they must pair into one [5, 8] us span.
  xprof::TraceDataResponse hdr;
  hdr.add_interned_strings("");
  hdr.add_interned_strings("async_req");
  hdr.set_full_timespan_start_ps(0ULL);
  hdr.set_full_timespan_end_ps(20'000'000ULL);
  xprof::Process* proc = hdr.mutable_metadata()->add_processes();
  proc->set_id(7);
  proc->set_name("device:TPU:0");
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(7);
  series.mutable_metadata()->set_name_ref(1);
  series.add_deltas(5'000'000ULL);
  series.add_deltas(3'000'000ULL);
  series.add_durations(kBit63);
  series.add_durations(kBeginBit | kEndBit);
  series.add_event_metadata()->set_flow_id(99);
  series.add_event_metadata()->set_flow_id(99);

  std::string wire_payload(tensorflow::profiler::kXChunkMagic);
  std::string fb_payload(tensorflow::profiler::kXChunkMagic);
  AppendWireAndFallbackFrames(hdr, /*series_field_number=*/3, series,
                              wire_payload, fb_payload);

  for (const std::string& payload : {wire_payload, fb_payload}) {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    RunPackedXchnDirect(payload, dp, timeline, /*step_budget=*/128);
    const FlameChartTimelineData& data = timeline.timeline_data();
    ASSERT_EQ(data.total_events(), 1u);
    EXPECT_EQ(data.GetEntryName(0), "async_req");
    EXPECT_THAT(data.EntryStartUs(0), DoubleEq(5.0));
    EXPECT_THAT(data.EntryTotalUs(0), DoubleEq(3.0));
  }
}

TEST(PackedXchnIngestorTest, CancelInNonInitialLoadKeepsObservedLevels) {
  // An initial load observes two levels: `parent` encloses `child`.
  xprof::TraceDataResponse deep;
  deep.add_interned_strings("");
  deep.add_interned_strings("parent");
  deep.add_interned_strings("child");
  xprof::Process* proc = deep.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  xprof::TraceEventSeries* deep_series = deep.add_complete_events();
  deep_series->mutable_metadata()->set_process_id(1);
  deep_series->mutable_metadata()->set_thread_id(10);
  deep_series->add_deltas(1'000'000'000ULL);
  deep_series->add_durations(500'000'000ULL);
  deep_series->add_name_refs(1);
  deep_series->add_deltas(100'000'000ULL);
  deep_series->add_durations(100'000'000ULL);
  deep_series->add_name_refs(2);
  std::string deep_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(deep, deep_payload).ok());

  // A later, non-initial load streams `cancelled` with `child` in it, then
  // cancels it in the next frame. It publishes no progressive snapshot.
  xprof::TraceDataResponse refetch0 = deep;
  refetch0.clear_complete_events();
  refetch0.set_interned_strings(1, "cancelled");
  xprof::TraceDataResponse refetch1 = refetch0;
  xprof::TraceEventSeries* s0 = refetch0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000'000ULL);
  s0->add_durations(500'000'000ULL | kBeginBit);
  s0->add_name_refs(1);
  s0->add_deltas(100'000'000ULL);
  s0->add_durations(100'000'000ULL);
  s0->add_name_refs(2);
  xprof::TraceEventSeries* s1 = refetch1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000'000ULL);
  s1->add_durations(600'000'000ULL | kBeginBit | kEndBit);
  s1->add_name_refs(1);
  std::string refetch_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(refetch0, refetch_payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(refetch1, refetch_payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  RunPackedXchnDirect(deep_payload, dp, timeline);
  ASSERT_EQ(timeline.observed_track_levels().GetForThreadTrack(
                "TPU:0", "XLA Ops", /*pid=*/1, /*tid=*/10),
            2);

  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/false,
                 /*recording_frame_summaries=*/false,
                 /*visible_range_from_url=*/std::nullopt,
                 /*initial_full_timespan=*/std::nullopt,
                 /*initial_mpmd_pipeline_view=*/false);
  size_t next_idx = 0;
  ingestor.AppendPayload(refetch_payload, next_idx);
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};
  ingestor.Finish(clock_fn, on_details, dp, timeline);
  ASSERT_EQ(ingestor.frames_flushed(), 0u);

  const FlameChartTimelineData& data = timeline.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryName(0), "child");
  // The track keeps the levels observed before, as it drew no removed span.
  EXPECT_EQ(timeline.observed_track_levels().GetForThreadTrack(
                "TPU:0", "XLA Ops", /*pid=*/1, /*tid=*/10),
            2);

  // Also test `is_initial_load_ == true` with `frames_flushed_ == 0`
  // (no progressive snapshot flushed before Finish): observed levels must
  // likewise remain 2, verifying `frames_flushed_ > 0` independently.
  PackedXchnIngestor initial_no_flush;
  initial_no_flush.Begin(/*is_initial_load=*/true,
                         /*recording_frame_summaries=*/false,
                         /*visible_range_from_url=*/std::nullopt,
                         /*initial_full_timespan=*/std::nullopt,
                         /*initial_mpmd_pipeline_view=*/false);
  size_t next_idx2 = 0;
  initial_no_flush.AppendPayload(refetch_payload, next_idx2);
  initial_no_flush.Finish(clock_fn, on_details, dp, timeline);
  ASSERT_EQ(initial_no_flush.frames_flushed(), 0u);
  EXPECT_EQ(timeline.observed_track_levels().GetForThreadTrack(
                "TPU:0", "XLA Ops", /*pid=*/1, /*tid=*/10),
            2);

  // And test `is_initial_load_ == false` with Step() called between frames:
  // non-initial loads never flush progressive snapshots (`frames_flushed_ ==
  // 0`) and keep observed levels at 2.
  PackedXchnIngestor refetch_stepped;
  refetch_stepped.Begin(/*is_initial_load=*/false,
                        /*recording_frame_summaries=*/false,
                        /*visible_range_from_url=*/std::nullopt,
                        /*initial_full_timespan=*/std::nullopt,
                        /*initial_mpmd_pipeline_view=*/false);
  size_t next_idx3 = 0;
  refetch_stepped.AppendPayload(refetch_payload, next_idx3);
  while (refetch_stepped.Step(100, absl::Milliseconds(100), false, clock_fn,
                              on_details, dp, timeline)) {
  }
  refetch_stepped.Finish(clock_fn, on_details, dp, timeline);
  ASSERT_EQ(refetch_stepped.frames_flushed(), 0u);
  EXPECT_EQ(timeline.observed_track_levels().GetForThreadTrack(
                "TPU:0", "XLA Ops", /*pid=*/1, /*tid=*/10),
            2);
}

TEST(PackedXchnIngestorTest,
     CancelledEarlySpanDoesNotPoisonTimeOriginOverflow) {
  constexpr uint64_t kSurvivingStartPs = (uint64_t{1} << 48) + 1'000'000ULL;
  // Frame 0: open span at ts = 0 that will be cancelled.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("early_cancelled");
  f0.add_interned_strings("late_surviving");
  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  xprof::TraceEventSeries* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(0ULL);
  s0->add_durations(1000ULL | kBeginBit);
  s0->add_name_refs(1);

  // Frame 1: cancels early span at ts = 0 and emits surviving event past 2^48.
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("");
  f1.add_interned_strings("early_cancelled");
  f1.add_interned_strings("late_surviving");
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(0ULL);
  s1->add_durations(2000ULL | kBeginBit | kEndBit);
  s1->add_name_refs(1);
  s1->add_deltas(kSurvivingStartPs);
  s1->add_durations(500'000ULL);
  s1->add_name_refs(2);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  RunPackedXchnDirect(payload, dp, timeline);

  const FlameChartTimelineData& data = timeline.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryName(0), "late_surviving");
  EXPECT_EQ(data.time_origin_ps, kSurvivingStartPs);
  EXPECT_TRUE(data.packed_start_ps_.overflow().empty());
}

TEST(PackedXchnIngestorTest, RemovingEverySpanShownResetsTimeRanges) {
  // Frame 0 holds only the begin piece of `cancelled`, which Frame 1 cancels.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("cancelled");
  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");
  xprof::Thread* thread = proc->add_threads();
  thread->set_id(10);
  thread->set_name("XLA Ops");
  xprof::TraceEventSeries* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000'000ULL);
  s0->add_durations(500'000'000ULL | kBeginBit);
  s0->add_name_refs(1);
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("");
  f1.add_interned_strings("cancelled");
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000'000ULL);
  s1->add_durations(600'000'000ULL | kBeginBit | kEndBit);
  s1->add_name_refs(1);
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
  size_t next_idx = 0;
  ingestor.AppendPayload(payload, next_idx);
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};
  // Frame 0 is published on its own, with the range of the begin piece.
  EXPECT_TRUE(ingestor.Step(
      /*max_events_per_step=*/10'000, absl::Milliseconds(100),
      /*enforce_time_budget=*/false, clock_fn, on_details, dp, timeline));
  ASSERT_EQ(ingestor.frames_flushed(), 1u);
  ASSERT_NE(timeline.fetched_data_time_range(), TimeRange::Zero());

  ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_EQ(timeline.timeline_data().total_events(), 0u);
  EXPECT_EQ(timeline.fetched_data_time_range(), TimeRange::Zero());
  EXPECT_EQ(timeline.data_time_range(), TimeRange::Zero());
  EXPECT_EQ(timeline.visible_range(), TimeRange::Zero());
}

TEST(PackedXchnIngestorTest, WireEventUnpackDirectCoverage) {
  const std::vector<std::string> pool = {"",       "op_a",    "Tpu Launch",
                                         "hlo_op", "hlo_mod", "unit"};
  const std::vector<uint32_t> remap = {0u, 2u, 99u};
  const StringRemapContext id_ctx{.pool = pool, .frame_remap = {}};
  const StringRemapContext rm_ctx{.pool = pool, .frame_remap = remap};

  EXPECT_EQ(id_ctx.Remap(1), 1u);
  EXPECT_EQ(id_ctx.Remap(99), 0u);
  EXPECT_EQ(id_ctx.Lookup(1), "op_a");
  EXPECT_EQ(id_ctx.Lookup(99), "");
  EXPECT_EQ(rm_ctx.Remap(1), 2u);
  EXPECT_EQ(rm_ctx.Remap(99), 0u);
  EXPECT_EQ(rm_ctx.Lookup(2), "");  // Remapped index 99 >= pool.size().

  FlowCategoryCache cache;
  constexpr int8_t kGeneric =
      static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
  EXPECT_EQ(ResolveFlowCategory(0, id_ctx, cache), kGeneric);
  EXPECT_EQ(ResolveFlowCategory(2, rm_ctx, cache), kGeneric);
  const int8_t tpu_cat = ResolveFlowCategory(2, id_ctx, cache);
  EXPECT_NE(tpu_cat, kGeneric);
  EXPECT_EQ(ResolveFlowCategory(2, id_ctx, cache), tpu_cat);  // Cache hit.

  // WireEventMetadata: closes group_id fallback (ev_group_id < 0 &&
  // wire_meta.group_id >= 0) plus zero flow_id / zero HLO ref branches.
  WireEventMetadata wm;
  wm.has_flow_id = true;
  wm.flow_id = 0;
  wm.group_id = 77;
  wm.serial = 12;
  wm.has_hlo_op_ref = true;
  wm.hlo_op_ref = 0;
  wm.has_hlo_module_ref = true;
  wm.hlo_module_ref = 0;
  const TrackEvent ev_w0 = BuildTrackEventFromWireMetadata(
      100, 50, 1, /*ev_group_id=*/-1, wm, /*has_meta=*/true, id_ctx, cache);
  EXPECT_EQ(ev_w0.flow_id, 0u);
  EXPECT_EQ(ev_w0.group_id, 77);
  EXPECT_EQ(ev_w0.uid, 12u);
  EXPECT_EQ(ev_w0.hlo_op_ref, 0u);
  EXPECT_EQ(ev_w0.hlo_module_ref, 0u);

  wm.flow_id = 99;
  wm.hlo_op_ref = 3;
  wm.hlo_module_ref = 4;
  const TrackEvent ev_w1 = BuildTrackEventFromWireMetadata(
      200, 50, 1, /*ev_group_id=*/5, wm, /*has_meta=*/true, id_ctx, cache);
  EXPECT_EQ(ev_w1.group_id, 5);
  EXPECT_EQ(ev_w1.flow_category, kGeneric);
  EXPECT_EQ(ev_w1.hlo_op_ref, 3u);
  EXPECT_EQ(ev_w1.hlo_module_ref, 4u);

  // BuildTrackEventFromProtoMetadata: zero HLO refs, flow_id without category.
  xprof::TraceEventMetadata pm;
  pm.set_flow_id(88);
  pm.set_group_id(33);
  pm.set_hlo_op_ref(0);
  pm.set_hlo_module_ref(0);
  const TrackEvent ev_p = BuildTrackEventFromProtoMetadata(
      300, 40, 1, /*rle_group_id=*/-1, &pm, id_ctx, cache);
  EXPECT_EQ(ev_p.flow_category, kGeneric);
  EXPECT_EQ(ev_p.group_id, 33);
  EXPECT_EQ(ev_p.hlo_op_ref, 0u);
  EXPECT_EQ(ev_p.hlo_module_ref, 0u);

  // BuildTrackEventFromProtoMetadata with flow_id == 0 and flow_category == 0
  // leaves flow_category unset (-1) while copying serial.
  xprof::TraceEventMetadata pm_no_flow;
  pm_no_flow.set_serial(55);
  const TrackEvent ev_p_no_flow = BuildTrackEventFromProtoMetadata(
      350, 20, 1, /*rle_group_id=*/-1, &pm_no_flow, id_ctx, cache);
  EXPECT_EQ(ev_p_no_flow.flow_id, 0u);
  EXPECT_EQ(ev_p_no_flow.flow_category, -1);
  EXPECT_EQ(ev_p_no_flow.group_id, -1);
  EXPECT_EQ(ev_p_no_flow.uid, 55u);

  // ExtractProtoCounterValue: uint64, empty.
  constexpr uint64_t kLargeUint = 1ULL << 50;
  xprof::TraceEventMetadata pm_u64;
  pm_u64.set_counter_value_uint64(kLargeUint);
  EXPECT_THAT(ExtractProtoCounterValue(pm_u64),
              DoubleEq(static_cast<double>(kLargeUint)));
  EXPECT_THAT(ExtractProtoCounterValue(xprof::TraceEventMetadata{}),
              DoubleEq(0.0));

  // AppendProtoCounterSeries with missing event_metadata entries and empty
  // counter series.
  xprof::TraceEventSeries ctr_s;
  ctr_s.mutable_metadata()->set_process_id(1);
  ctr_s.mutable_metadata()->set_name_ref(1);
  ctr_s.add_deltas(1'000'000ULL);
  ctr_s.add_deltas(1'000'000ULL);
  ctr_s.add_event_metadata()->set_counter_value_double(7.5);
  uint64_t min_start = std::numeric_limits<uint64_t>::max();
  std::vector<CounterEvent> counters;
  const std::optional<std::pair<uint64_t, uint64_t>> bounds =
      AppendProtoCounterSeries(ctr_s, id_ctx, min_start, counters);
  ASSERT_TRUE(bounds.has_value());
  EXPECT_EQ(*bounds, std::make_pair(1'000'000ULL, 2'000'000ULL));
  EXPECT_EQ(min_start, 1'000'000ULL);
  ASSERT_EQ(counters.size(), 1u);
  EXPECT_THAT(counters[0].values, ElementsAre(DoubleEq(7.5), DoubleEq(0.0)));

  xprof::TraceEventSeries empty_ctr;
  empty_ctr.mutable_metadata()->set_process_id(1);
  empty_ctr.mutable_metadata()->set_name_ref(1);
  EXPECT_EQ(AppendProtoCounterSeries(empty_ctr, id_ctx, min_start, counters),
            std::nullopt);
  EXPECT_EQ(counters.size(), 2u);
}

TEST(PackedXchnIngestorTest, LargeFirstFrameStillFlushesProgressively) {
  xprof::TraceDataResponse f0 = MakeBasicXchnFrame(64, "f0_op");
  xprof::TraceDataResponse f1 = MakeBasicXchnFrame(16, "f1_op");
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
  size_t next_idx = 0;
  ingestor.AppendPayload(payload, next_idx);

  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};
  // Step budget covers both frames, yet Step must pause at Frame 0's boundary
  // and publish Frame 0 immediately before activating Frame 1.
  EXPECT_TRUE(ingestor.Step(
      /*max_events_per_step=*/10'000, absl::Milliseconds(100),
      /*enforce_time_budget=*/false, clock_fn, on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);
  EXPECT_EQ(timeline.timeline_data().total_events(), 64u);

  const PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_TRUE(res.full_trace_loaded);
  EXPECT_EQ(timeline.timeline_data().total_events(), 80u);
}

TEST(PackedXchnIngestorTest,
     InvertedTimespanAfterValidFramePreservesHeaderAndRange) {
  xprof::TraceDataResponse f0 = MakeBasicXchnFrame(1, "f0", 10'000'000'000ULL);
  xprof::TraceDataResponse f1 = MakeBasicXchnFrame(1, "f1", 1'000'000'000ULL);
  f1.set_full_timespan_start_ps(5'000'000'000ULL);
  f1.set_full_timespan_end_ps(1'000'000'000ULL);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res =
      RunPackedXchnDirect(payload, dp, timeline);
  ASSERT_TRUE(res.full_timespan.has_value());
  EXPECT_THAT(res.full_timespan->first, DoubleEq(0.0));
  EXPECT_THAT(res.full_timespan->second, DoubleEq(10.0));
  EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 10000.0));
}

TEST(PackedXchnIngestorTest,
     ProgressiveSnapshotsStreamExpandedVisibleProcessesOnSteadyInterval) {
  auto make_multi_proc_frame = [](int frame_num, bool include_pid2,
                                  bool include_pid1, bool include_header,
                                  bool include_pid3_no_meta = false) {
    xprof::TraceDataResponse frame;
    frame.add_interned_strings("");
    frame.add_interned_strings("op");
    frame.add_interned_strings("async_op");
    frame.add_interned_strings("ctr");
    if (include_header) {
      frame.set_full_timespan_start_ps(0ULL);
      frame.set_full_timespan_end_ps(100'000'000'000ULL);
      // PID 2 has sort_index 0 (sorts first -> expanded by default); PID 1 has
      // sort_index 1 (collapsed by default); PID 4 has no sort_index and no
      // threads.
      xprof::Process* p1 = frame.mutable_metadata()->add_processes();
      p1->set_id(1);
      p1->set_name("TPU:1");
      p1->set_sort_index(1);
      xprof::Thread* t1 = p1->add_threads();
      t1->set_id(10);
      t1->set_name("Ops");

      xprof::Process* p2 = frame.mutable_metadata()->add_processes();
      p2->set_id(2);
      p2->set_name("TPU:0");
      p2->set_sort_index(0);
      xprof::Thread* t2 = p2->add_threads();
      t2->set_id(20);
      t2->set_name("Ops");

      xprof::Process* p4 = frame.mutable_metadata()->add_processes();
      p4->set_id(4);
      p4->set_name("EmptyProc");
    }
    const uint64_t base_ps =
        static_cast<uint64_t>(frame_num + 1) * 1'000'000'000ULL;
    if (include_pid2) {
      xprof::TraceEventSeries* s = frame.add_complete_events();
      s->mutable_metadata()->set_process_id(2);
      s->mutable_metadata()->set_thread_id(20);
      s->add_deltas(base_ps);
      s->add_durations(100'000ULL);
      s->add_name_refs(1);
      xprof::TraceEventSeries* a = frame.add_async_events();
      a->mutable_metadata()->set_process_id(2);
      a->mutable_metadata()->set_name_ref(2);
      a->add_deltas(base_ps + 200'000ULL);
      a->add_durations(50'000ULL);
      xprof::TraceEventSeries* c = frame.add_counter_events();
      c->mutable_metadata()->set_process_id(2);
      c->mutable_metadata()->set_name_ref(3);
      c->add_deltas(base_ps);
      c->add_event_metadata()->set_counter_value_double(1.0 + frame_num);
    }
    if (include_pid1) {
      xprof::TraceEventSeries* s = frame.add_complete_events();
      s->mutable_metadata()->set_process_id(1);
      s->mutable_metadata()->set_thread_id(10);
      s->add_deltas(base_ps);
      s->add_durations(100'000ULL);
      s->add_name_refs(1);
      xprof::TraceEventSeries* a = frame.add_async_events();
      a->mutable_metadata()->set_process_id(1);
      a->mutable_metadata()->set_name_ref(2);
      a->add_deltas(base_ps + 200'000ULL);
      a->add_durations(50'000ULL);
      xprof::TraceEventSeries* c = frame.add_counter_events();
      c->mutable_metadata()->set_process_id(1);
      c->mutable_metadata()->set_name_ref(3);
      c->add_deltas(base_ps);
      c->add_event_metadata()->set_counter_value_double(2.0 + frame_num);
    }
    if (include_pid3_no_meta) {
      // Unregistered PID exercises `process_idx_by_pid_` miss in
      // `MakeProcessSortKey`.
      xprof::TraceEventSeries* s = frame.add_complete_events();
      s->mutable_metadata()->set_process_id(3);
      s->mutable_metadata()->set_thread_id(30);
      s->add_deltas(base_ps);
      s->add_durations(100'000ULL);
      s->add_name_refs(1);
    }
    return frame;
  };

  // Build 8 frames:
  // F0: PID 2 + PID 1 + PID 3 (unregistered) + headers -> Flush 0 (PID 2 only).
  // F1: PID 2 (elapsed < 250ms -> no flush).
  // F2: PID 1 only (+250ms elapsed, collapsed only -> skipped flush).
  // F3..F5: PID 2 (+250ms each -> flushes 1, 2, 3 -> continues past 3!).
  // F6: PID 2 while animation is active -> PublishPackedProgressiveSnapshot
  //     returns false, does not increment frames_flushed_.
  // F7: PID 1 only after ExpandAllGroupsForTest() + backward clock jump ->
  //     flushes PID 1 immediately!
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_multi_proc_frame(0, true, true, true, true), payload)
                  .ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_multi_proc_frame(1, true, false, false), payload)
                  .ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_multi_proc_frame(2, false, true, false), payload)
                  .ok());
  for (int i = 3; i <= 6; ++i) {
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    make_multi_proc_frame(i, true, false, false), payload)
                    .ok());
  }
  ASSERT_TRUE(AppendCompressedXChunkFrame(
                  make_multi_proc_frame(7, false, true, false), payload)
                  .ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt,
                 /*initial_mpmd_pipeline_view=*/false);
  size_t next_idx = 0;
  ingestor.AppendPayload(payload, next_idx);

  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  const auto clock_fn = [&fake_now]() { return fake_now; };
  const auto on_details = [](const xprof::TraceDataResponse&) {};

  // Frame 0 flushes PID 2 only (2 flame events: 1 complete + 1 async), omitting
  // collapsed PID 1 and unregistered PID 3.
  EXPECT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);
  EXPECT_EQ(timeline.timeline_data().total_events(), 2u);

  // Advance only 100 ms (< 250 ms): Step drains Frame 1 AND advances into Frame
  // 2 without pausing or flushing when budget allows; step with small budget
  // after Frame 1 to verify `< 250 ms` does not flush.
  fake_now += absl::Milliseconds(100);
  EXPECT_TRUE(ingestor.Step(3, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);

  // Advance +250 ms and process Frame 2 (collapsed PID 1 only): expanded PID 2
  // was updated in Frame 1, so let's flush Frame 1's PID 2 updates first, then
  // verify a subsequent collapsed-only frame skips redundant flush.
  fake_now += absl::Milliseconds(250);
  EXPECT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 2u);
  EXPECT_EQ(timeline.timeline_data().total_events(), 4u);

  // Add a collapsed-only frame directly and step with +300 ms: no expanded
  // changes -> PublishProgressiveSnapshot returns false, frames_flushed_ stays
  // at 2.
  {
    std::string collapsed_only(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(
        AppendCompressedXChunkFrame(
            make_multi_proc_frame(8, false, true, false), collapsed_only)
            .ok());
    // Step through Frames 3..5 first so we also prove flushes continue past 3!
    for (int f = 3; f <= 5; ++f) {
      fake_now += absl::Milliseconds(300);
      EXPECT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                                on_details, dp, timeline));
    }
    EXPECT_EQ(ingestor.frames_flushed(), 5u);

    // Frame 6 while viewport animation is active ->
    // PublishPackedProgressiveSnapshot defers and returns false.
    fake_now += absl::Milliseconds(300);
    timeline.SetVisibleRange(TimeRange(100.0, 200.0), /*animate=*/true);
    EXPECT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                              on_details, dp, timeline));
    EXPECT_EQ(ingestor.frames_flushed(), 5u);
    // Settle animation so subsequent snapshots succeed.
    timeline.SetVisibleRange(TimeRange(100.0, 200.0), /*animate=*/false);

    // Flush Frame 6's pending PID 2 update on Frame 7 boundary, then append
    // collapsed-only Frame 8 to verify skipped redundant snapshot.
    ingestor.AppendPayload(collapsed_only, next_idx);
    fake_now += absl::Milliseconds(300);
    EXPECT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                              on_details, dp, timeline));
    EXPECT_EQ(ingestor.frames_flushed(), 6u);

    // Frame 8 has only collapsed PID 1 events: skipped!
    fake_now += absl::Milliseconds(300);
    EXPECT_FALSE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                               on_details, dp, timeline));
    EXPECT_EQ(ingestor.frames_flushed(), 6u);

    // Now expand all groups mid-stream + backward clock jump + append Frame 9
    // (PID 1 only): expanded_changed triggers immediate snapshot including
    // PID 1's events!
    timeline.ExpandAllGroupsForTest();
    std::string f9(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    make_multi_proc_frame(9, false, true, false), f9)
                    .ok());
    ingestor.AppendPayload(f9, next_idx);
    fake_now -= absl::Milliseconds(500);
    EXPECT_FALSE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                               on_details, dp, timeline));
    EXPECT_EQ(ingestor.frames_flushed(), 7u);
    EXPECT_GT(timeline.timeline_data().total_events(), 12u);
  }

  const PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_TRUE(res.full_trace_loaded);

  // Verify `expand_all_processes_by_default(true)` and counter-only fallback
  // (`ComputeActiveTracksForFetch` empty when only counter groups exist) plus
  // MPMD default sort key.
  {
    Timeline exp_tl(palette);
    DataProvider exp_dp;
    exp_dp.set_expand_all_processes_by_default(true);
    exp_dp.BeginIncrementalLoad(exp_tl);
    PackedXchnIngestor exp_ing;
    exp_ing.Begin(true, false, std::nullopt, std::nullopt,
                  /*initial_mpmd_pipeline_view=*/true);
    std::string f0_only(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    make_multi_proc_frame(0, true, true, true, true), f0_only)
                    .ok());
    size_t idx = 0;
    exp_ing.AppendPayload(f0_only, idx);
    EXPECT_FALSE(exp_ing.Step(1000, absl::Milliseconds(100), false, clock_fn,
                              on_details, exp_dp, exp_tl));
    EXPECT_EQ(exp_ing.frames_flushed(), 1u);
    // All 3 PIDs (PID 1: 2 ev, PID 2: 2 ev, PID 3: 1 ev) flushed on Frame 0!
    EXPECT_EQ(exp_tl.timeline_data().total_events(), 5u);
    exp_ing.Finish(clock_fn, on_details, exp_dp, exp_tl);
    exp_dp.FinishIncrementalLoad();
  }
  {
    // Counter-only 2-process stream: first commit both processes via Finish()
    // so `ctr_tl` holds expanded CtrProc1 and collapsed CtrProc2 with zero
    // flame tracks (`ComputeActiveTracksForFetch` empty); then run an initial
    // progressive load on `ctr_tl` to cover both `group.expanded == true` and
    // `group.expanded == false` in the counter-only fallback loop.
    auto make_counter_only_frame = [](uint64_t ts_ps, bool add_headers) {
      xprof::TraceDataResponse f;
      f.add_interned_strings("");
      f.add_interned_strings("ctr_a");
      if (add_headers) {
        xprof::Process* p1 = f.mutable_metadata()->add_processes();
        p1->set_id(1);
        p1->set_name("CtrProc1");
        xprof::Process* p2 = f.mutable_metadata()->add_processes();
        p2->set_id(2);
        p2->set_name("CtrProc2");
      }
      for (uint32_t pid : {1u, 2u}) {
        xprof::TraceEventSeries* c = f.add_counter_events();
        c->mutable_metadata()->set_process_id(pid);
        c->mutable_metadata()->set_name_ref(1);
        c->add_deltas(ts_ps);
        c->add_event_metadata()->set_counter_value_double(1.0);
      }
      return f;
    };
    std::string ctr_payload(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    make_counter_only_frame(1'000'000ULL, true), ctr_payload)
                    .ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(
                    make_counter_only_frame(2'000'000ULL, false), ctr_payload)
                    .ok());
    Timeline ctr_tl(palette);
    DataProvider ctr_dp;
    absl::Time t = absl::UnixEpoch();
    const auto ctr_clock = [&t]() { return t; };
    // First load populates counter-only expanded CtrProc1 + collapsed CtrProc2.
    {
      ctr_dp.BeginIncrementalLoad(ctr_tl);
      PackedXchnIngestor seed_ing;
      seed_ing.Begin(true, false, std::nullopt, std::nullopt,
                     /*initial_mpmd_pipeline_view=*/true);
      size_t idx = 0;
      seed_ing.AppendPayload(ctr_payload, idx);
      seed_ing.Finish(ctr_clock, on_details, ctr_dp, ctr_tl);
      ctr_dp.FinishIncrementalLoad();
    }
    // Second load sees non-empty counter-only groups (one expanded, one
    // collapsed) with empty `ComputeActiveTracksForFetch`.
    ctr_dp.BeginIncrementalLoad(ctr_tl);
    PackedXchnIngestor ctr_ing;
    ctr_ing.Begin(true, false, std::nullopt, std::nullopt,
                  /*initial_mpmd_pipeline_view=*/true);
    size_t idx = 0;
    ctr_ing.AppendPayload(ctr_payload, idx);
    EXPECT_TRUE(ctr_ing.Step(1000, absl::Milliseconds(100), false, ctr_clock,
                             on_details, ctr_dp, ctr_tl));
    EXPECT_EQ(ctr_ing.frames_flushed(), 1u);
    t += absl::Milliseconds(300);
    EXPECT_FALSE(ctr_ing.Step(1000, absl::Milliseconds(100), false, ctr_clock,
                              on_details, ctr_dp, ctr_tl));
    EXPECT_EQ(ctr_ing.frames_flushed(), 2u);
    ctr_ing.Finish(ctr_clock, on_details, ctr_dp, ctr_tl);
    ctr_dp.FinishIncrementalLoad();
  }
}

TEST(PackedXchnIngestorTest,
     FrameSummariesRecordBoundsWithoutAlwaysProcessForSplitAsyncCounters) {
  // Frame 0: header-only -> always_process == true, has_non_split_bounds ==
  // false.
  xprof::TraceDataResponse f0 = MakeBasicXchnFrame(0, "hdr_only");

  // Frame 1: complete event [1000, 1100] us + opening split B [1000, 1200] us
  // + unclosed split B [1050, 1150] us + cross-frame async Begin at 1020 us.
  xprof::TraceDataResponse f1;
  f1.add_interned_strings("");
  f1.add_interned_strings("op_f1");
  f1.add_interned_strings("split_closed");
  f1.add_interned_strings("split_unclosed");
  f1.add_interned_strings("async_xframe");
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000'000ULL);
  s1->add_durations(100'000'000ULL);
  s1->add_name_refs(1);
  s1->add_deltas(0ULL);
  s1->add_durations(200'000'000ULL | kBeginBit);
  s1->add_name_refs(2);
  s1->add_deltas(50'000'000ULL);
  s1->add_durations(100'000'000ULL | kBeginBit);
  s1->add_name_refs(3);
  xprof::TraceEventSeries* a1 = f1.add_async_events();
  a1->mutable_metadata()->set_process_id(1);
  a1->mutable_metadata()->set_name_ref(4);
  a1->add_deltas(1'020'000'000ULL);
  a1->add_durations(0ULL);
  a1->add_event_metadata()->set_flow_id(777);

  // Frame 2: intermediate split B [1000, 1500] us + complete event [1400, 1450]
  // us + unclosed split B continuation [1050, 1420] us. Bounds must NOT widen
  // to 1000 us on Frame 2 for the closed split span!
  xprof::TraceDataResponse f2;
  f2.add_interned_strings("");
  f2.add_interned_strings("op_f2");
  f2.add_interned_strings("split_closed");
  f2.add_interned_strings("split_unclosed");
  xprof::TraceEventSeries* s2 = f2.add_complete_events();
  s2->mutable_metadata()->set_process_id(1);
  s2->mutable_metadata()->set_thread_id(10);
  s2->add_deltas(1'000'000'000ULL);
  s2->add_durations(500'000'000ULL | kBeginBit);
  s2->add_name_refs(2);
  s2->add_deltas(50'000'000ULL);
  s2->add_durations(370'000'000ULL | kBeginBit);
  s2->add_name_refs(3);
  s2->add_deltas(350'000'000ULL);
  s2->add_durations(50'000'000ULL);
  s2->add_name_refs(1);

  // Frame 3: closing split E [1000, 2000] us + orphan closing split E [1100,
  // 1300] us (no prior Begin) + matching async End at 1800 us.
  xprof::TraceDataResponse f3;
  f3.add_interned_strings("");
  f3.add_interned_strings("split_closed");
  f3.add_interned_strings("async_xframe");
  f3.add_interned_strings("split_orphan_end");
  xprof::TraceEventSeries* s3 = f3.add_complete_events();
  s3->mutable_metadata()->set_process_id(1);
  s3->mutable_metadata()->set_thread_id(10);
  s3->add_deltas(1'000'000'000ULL);
  s3->add_durations(1'000'000'000ULL | kEndBit);
  s3->add_name_refs(1);
  s3->add_deltas(100'000'000ULL);
  s3->add_durations(200'000'000ULL | kEndBit);
  s3->add_name_refs(3);
  xprof::TraceEventSeries* a3 = f3.add_async_events();
  a3->mutable_metadata()->set_process_id(1);
  a3->mutable_metadata()->set_name_ref(2);
  a3->add_deltas(1'800'000'000ULL);
  a3->add_durations(0ULL);
  a3->add_event_metadata()->set_flow_id(777);

  // Frame 4: counter series ([3000, 3500] us) + empty counter series.
  xprof::TraceDataResponse f4;
  f4.add_interned_strings("");
  f4.add_interned_strings("ctr_f4");
  xprof::TraceEventSeries* c4 = f4.add_counter_events();
  c4->mutable_metadata()->set_process_id(1);
  c4->mutable_metadata()->set_name_ref(1);
  c4->add_deltas(3'000'000'000ULL);
  c4->add_event_metadata()->set_counter_value_double(1.0);
  c4->add_deltas(500'000'000ULL);
  c4->add_event_metadata()->set_counter_value_double(2.0);
  xprof::TraceEventSeries* c4_empty = f4.add_counter_events();
  c4_empty->mutable_metadata()->set_process_id(1);
  c4_empty->mutable_metadata()->set_name_ref(1);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f2, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f3, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f4, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res =
      RunPackedXchnDirect(payload, dp, timeline, /*step_budget=*/128,
                          /*record_summaries=*/true);
  ASSERT_EQ(res.frame_summaries.size(), 5u);

  // Frame 0: header-only -> always_process == true.
  EXPECT_TRUE(res.frame_summaries[0].always_process);
  EXPECT_FALSE(res.frame_summaries[0].has_non_split_bounds);

  // Frame 1: not always_process; bounds widened to [1000, 1800] us by the
  // cross-frame async event that began in Frame 1 and closed in Frame 3.
  EXPECT_FALSE(res.frame_summaries[1].always_process);
  EXPECT_TRUE(res.frame_summaries[1].has_non_split_bounds);
  EXPECT_EQ(res.frame_summaries[1].min_start_ps, 1'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[1].max_end_ps, 1'800'000'000ULL);

  // Frame 2: not always_process; neither the closed intermediate split B nor
  // the unclosed split B (dropped at Finish()) widened it, so it is bounded by
  // its complete event alone, [1400, 1450] us.
  EXPECT_FALSE(res.frame_summaries[2].always_process);
  EXPECT_TRUE(res.frame_summaries[2].has_non_split_bounds);
  EXPECT_EQ(res.frame_summaries[2].min_start_ps, 1'400'000'000ULL);
  EXPECT_EQ(res.frame_summaries[2].max_end_ps, 1'450'000'000ULL);

  // Frame 3: not always_process; closing split E widened bounds to [1000, 2000]
  // us.
  EXPECT_FALSE(res.frame_summaries[3].always_process);
  EXPECT_TRUE(res.frame_summaries[3].has_non_split_bounds);
  EXPECT_EQ(res.frame_summaries[3].min_start_ps, 1'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[3].max_end_ps, 2'000'000'000ULL);

  // Frame 4: counter-only -> not always_process; bounds are [3000, 3500] us.
  EXPECT_FALSE(res.frame_summaries[4].always_process);
  EXPECT_TRUE(res.frame_summaries[4].has_non_split_bounds);
  EXPECT_EQ(res.frame_summaries[4].min_start_ps, 3'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[4].max_end_ps, 3'500'000'000ULL);

  // Also run the same multi-frame payload with `record_summaries = false` to
  // cover the early return in `RecordFrameBounds` and `!is_initial_load_` in
  // `Step`.
  {
    Timeline nr_tl(palette);
    DataProvider nr_dp;
    nr_dp.BeginIncrementalLoad(nr_tl);
    PackedXchnIngestor nr_ing;
    nr_ing.Begin(/*is_initial_load=*/false, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
    size_t idx = 0;
    nr_ing.AppendPayload(payload, idx);
    const auto clock_fn = []() { return absl::UnixEpoch(); };
    const auto on_details = [](const xprof::TraceDataResponse&) {};
    while (nr_ing.Step(1000, absl::Milliseconds(100), false, clock_fn,
                       on_details, nr_dp, nr_tl)) {
    }
    const PackedXchnIngestor::FinishResult nr_res =
        nr_ing.Finish(clock_fn, on_details, nr_dp, nr_tl);
    nr_dp.FinishIncrementalLoad();
    EXPECT_TRUE(nr_res.frame_summaries.empty());
  }
}

TEST(PackedXchnIngestorTest,
     FullFidelityModeOverBudgetDisablesFullFidelityAndCompacts) {
  xprof::TraceDataResponse f0 = MakeBasicXchnFrame(20, "ff_op");
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_full_fidelity_mode(true);
  timeline.set_incremental_fetch_enabled(false);
  timeline.set_max_uncompacted_overview_entries_for_test(5);
  DataProvider dp;

  const PackedXchnIngestor::FinishResult res =
      RunPackedXchnDirect(payload, dp, timeline);
  EXPECT_FALSE(timeline.full_fidelity_mode());
  EXPECT_TRUE(timeline.incremental_fetch_enabled());
  EXPECT_FALSE(res.full_trace_loaded);
}

TEST(PackedXchnIngestorTest,
     UnfilteredRefetchPreservesInitialTimespanAndMpmdWithoutFrameHeaders) {
  // Event-only frame omitting full_timespan and details.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("refetch_op");
  xprof::Process* proc = f0.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");
  xprof::TraceEventSeries* s = f0.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(10);
  s->add_deltas(1'000'000ULL);
  s->add_durations(500'000ULL);
  s->add_name_refs(1);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};

  // Valid initial timespan + initial MPMD flag preserved on Finish().
  {
    Timeline timeline(palette);
    DataProvider dp;
    dp.BeginIncrementalLoad(timeline);
    PackedXchnIngestor ingestor;
    ingestor.Begin(/*is_initial_load=*/false,
                   /*recording_frame_summaries=*/false,
                   /*visible_range_from_url=*/std::nullopt,
                   /*initial_full_timespan=*/std::make_pair(0.0, 25.0),
                   /*initial_mpmd_pipeline_view=*/true);
    size_t idx = 0;
    ingestor.AppendPayload(payload, idx);
    const PackedXchnIngestor::FinishResult res =
        ingestor.Finish(clock_fn, on_details, dp, timeline);
    dp.FinishIncrementalLoad();
    EXPECT_TRUE(res.mpmd_pipeline_view);
    EXPECT_TRUE(timeline.mpmd_pipeline_view_enabled());
    EXPECT_EQ(timeline.data_time_range(), TimeRange(0.0, 25000.0));
  }

  // Negative and inverted initial_full_timespan values are ignored when seeding
  // accumulated_header_.
  for (const std::pair<Milliseconds, Milliseconds> bad_span :
       {std::make_pair(-1.0, 5.0), std::make_pair(10.0, 2.0)}) {
    Timeline timeline(palette);
    DataProvider dp;
    dp.BeginIncrementalLoad(timeline);
    PackedXchnIngestor ingestor;
    ingestor.Begin(/*is_initial_load=*/false,
                   /*recording_frame_summaries=*/false,
                   /*visible_range_from_url=*/std::nullopt,
                   /*initial_full_timespan=*/bad_span,
                   /*initial_mpmd_pipeline_view=*/false);
    size_t idx = 0;
    ingestor.AppendPayload(payload, idx);
    ingestor.Finish(clock_fn, on_details, dp, timeline);
    dp.FinishIncrementalLoad();
    EXPECT_EQ(timeline.data_time_range(), TimeRange(1.0, 1.5));
  }
}

TEST(PackedXchnIngestorTest, MergesHtvHintsAcrossFrames) {
  xprof::TraceDataResponse f0 = MakeBasicXchnFrame(1, "op");
  xprof::Process* proc = f0.mutable_metadata()->mutable_processes(0);
  proc->mutable_htv_hints()->set_role("Trainer");
  proc->mutable_htv_hints()->set_pinned(true);
  xprof::Thread* deferred = proc->add_threads();
  deferred->set_id(11);
  deferred->set_name("+3 tracks");
  deferred->mutable_htv_hints()->set_events_deferred(true);
  // A later frame repeats the process and threads without hints.
  xprof::TraceDataResponse f1 = MakeBasicXchnFrame(1, "op");
  f1.mutable_metadata()->mutable_processes(0)->add_threads()->set_id(11);
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  RunPackedXchnDirect(payload, dp, timeline);

  const std::vector<Group>& groups = timeline.timeline_data().groups;
  const auto process = absl::c_find_if(groups, [](const Group& g) {
    return g.nesting_level == kProcessNestingLevel;
  });
  ASSERT_NE(process, groups.end());
  EXPECT_EQ(process->role, "Trainer");
  EXPECT_TRUE(process->htv_pinned);
  const auto placeholder = absl::c_find_if(groups, [](const Group& g) {
    return g.nesting_level == kThreadNestingLevel && g.tid == 11;
  });
  ASSERT_NE(placeholder, groups.end());
  EXPECT_TRUE(placeholder->events_deferred);
  EXPECT_FALSE(placeholder->htv_pinned);
}

TEST(PackedXchnIngestorTest, HtvReloadReplacesPlaceholderWithLoadedTracks) {
  IncrementalCacheCleanup cleanup;
  constexpr uint32_t kPlaceholderTid = 0x7fff'fff0;
  // T0: a Trainer process with one track and a deferred placeholder row.
  xprof::TraceDataResponse t0 = MakeBasicXchnFrame(1, "step", 1'000'000'000ULL,
                                                   /*pid=*/5, /*tid=*/10);
  xprof::Process* t0_proc = t0.mutable_metadata()->mutable_processes(0);
  t0_proc->mutable_htv_hints()->set_role("Trainer");
  xprof::Thread* placeholder = t0_proc->add_threads();
  placeholder->set_id(kPlaceholderTid);
  placeholder->set_name("+6 tracks");
  placeholder->mutable_htv_hints()->set_events_deferred(true);
  // The reload: the same process with its loaded track and no placeholder.
  xprof::TraceDataResponse loaded =
      MakeBasicXchnFrame(3, "step", 1'000'000'000ULL, /*pid=*/5, /*tid=*/10);
  xprof::Process* loaded_proc = loaded.mutable_metadata()->mutable_processes(0);
  loaded_proc->mutable_htv_hints()->set_role("Trainer");
  xprof::Thread* op_thread = loaded_proc->add_threads();
  op_thread->set_id(11);
  op_thread->set_name("Thread 11");
  xprof::TraceEventSeries* series = loaded.add_complete_events();
  series->mutable_metadata()->set_process_id(5);
  series->mutable_metadata()->set_thread_id(11);
  series->add_deltas(1'000'000ULL);
  series->add_durations(500'000ULL);
  series->add_name_refs(1);
  std::string t0_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(t0, t0_payload).ok());
  std::string loaded_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(loaded, loaded_payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_track_management_enabled(true);
  DataProvider dp;
  RunIncrementalXchn(t0_payload, dp, timeline);
  const auto find_thread = [&](ThreadId tid) {
    return absl::c_find_if(timeline.timeline_data().groups,
                           [tid](const Group& g) {
                             return g.nesting_level == kThreadNestingLevel &&
                                    g.pid == 5 && g.tid == tid;
                           });
  };
  ASSERT_NE(find_thread(kPlaceholderTid),
            timeline.timeline_data().groups.end());
  EXPECT_TRUE(find_thread(kPlaceholderTid)->events_deferred);

  // Reloads like the host does for click-to-load.
  ResetIncrementalTraceEvents(dp);
  dp.Reset();
  timeline.ResetForNewDataset();
  RunIncrementalXchn(loaded_payload, dp, timeline);

  const std::vector<Group>& groups = timeline.timeline_data().groups;
  EXPECT_EQ(find_thread(kPlaceholderTid), groups.end());
  ASSERT_NE(find_thread(11), groups.end());
  EXPECT_FALSE(find_thread(11)->events_deferred);
  EXPECT_FALSE(find_thread(11)->is_empty);
  EXPECT_EQ(timeline.timeline_data().total_events(), 4u);
  const auto process = absl::c_find_if(groups, [](const Group& g) {
    return g.nesting_level == kProcessNestingLevel && g.pid == 5;
  });
  ASSERT_NE(process, groups.end());
  EXPECT_EQ(process->role, "Trainer");
}

TEST(PackedXchnIngestorTest, InitialViewportFitsWholeTraceWhenEnabled) {
  // A 10 s trace with events at its start and near its end.
  xprof::TraceDataResponse frame =
      MakeBasicXchnFrame(1, "op", /*end_ps=*/10'000'000'000'000ULL);
  xprof::TraceEventSeries* series = frame.mutable_complete_events(0);
  series->add_deltas(9'000'000'000'000ULL);
  series->add_durations(500'000ULL);
  series->add_name_refs(1);
  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame, payload).ok());

  for (const bool fit : {false, true}) {
    IncrementalCacheCleanup cleanup;
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    dp.set_fit_initial_viewport_to_trace(fit);
    RunIncrementalXchn(payload, dp, timeline);

    const TimeRange& data_range = timeline.data_time_range();
    EXPECT_DOUBLE_EQ(data_range.end(), 10'000'000.0);
    // Without fitting, the first load opens on its first 3 s.
    EXPECT_EQ(
        timeline.visible_range(),
        fit ? data_range
            : TimeRange(data_range.start(), data_range.start() + 3'000'000.0))
        << "fit=" << fit;
  }
}

TEST(PackedXchnIngestorTest, EmptyAsyncSliceDoesNotRegisterAsyncPid) {
  xprof::TraceDataResponse frame = MakeBasicXchnFrame(1, "sync_op");
  // Empty async series on PID 1 must not mark PID 1 as an async process.
  xprof::TraceEventSeries* empty_async = frame.add_async_events();
  empty_async->mutable_metadata()->set_process_id(1);
  empty_async->mutable_metadata()->set_name_ref(1);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(frame, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res =
      RunPackedXchnDirect(payload, dp, timeline);
  EXPECT_TRUE(res.full_trace_loaded);
  ASSERT_EQ(timeline.timeline_data().total_events(), 1u);
  for (const Group& g : timeline.timeline_data().groups) {
    EXPECT_FALSE(g.is_async);
  }
}

TEST(PackedXchnIngestorTest, BuildTrackEventFromProtoMetadataFullFields) {
  const std::vector<std::string> pool = {"", "op_a", "Tpu Launch", "hlo_op",
                                         "hlo_mod"};
  const StringRemapContext id_ctx{.pool = pool, .frame_remap = {}};
  FlowCategoryCache cache;

  xprof::TraceEventMetadata pm;
  pm.set_flow_id(88);
  pm.set_flow_category(2);
  pm.set_group_id(33);
  pm.set_serial(77);
  pm.set_hlo_op_ref(3);
  pm.set_hlo_module_ref(4);

  const TrackEvent ev = BuildTrackEventFromProtoMetadata(
      /*cur_ts_ps=*/500, /*dur_ps=*/60, /*raw_name_ref=*/1,
      /*rle_group_id=*/42, &pm, id_ctx, cache);
  EXPECT_EQ(ev.ts_ps, 500u);
  EXPECT_EQ(ev.dur_ps, 60u);
  EXPECT_EQ(ev.name_index, 1u);
  EXPECT_EQ(ev.group_id, 42);
  EXPECT_EQ(ev.flow_id, 88u);
  EXPECT_EQ(ev.flow_category,
            static_cast<int8_t>(tsl::profiler::ContextType::kTpuLaunch));
  EXPECT_EQ(ev.uid, 77u);
  EXPECT_EQ(ev.hlo_op_ref, 3u);
  EXPECT_EQ(ev.hlo_module_ref, 4u);
}

TEST(PackedXchnIngestorTest,
     AppendProtoCounterSeriesNegativeDeltasStableSortAndBounds) {
  const std::vector<std::string> pool = {"", "HBM"};
  const StringRemapContext id_ctx{.pool = pool, .frame_remap = {}};

  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(1);
  series.mutable_metadata()->set_name_ref(1);
  // Deltas produce unsorted timestamps: 3.0 us, 1.0 us, 1.0 us, 0.5 us.
  series.add_deltas(3'000'000ULL);
  series.add_event_metadata()->set_counter_value_double(30.0);
  series.add_deltas(static_cast<uint64_t>(int64_t{-2'000'000}));
  series.add_event_metadata()->set_counter_value_double(10.0);
  series.add_deltas(0ULL);
  series.add_event_metadata()->set_counter_value_double(11.0);
  series.add_deltas(static_cast<uint64_t>(int64_t{-500'000}));
  series.add_event_metadata()->set_counter_value_double(5.0);

  uint64_t min_start = std::numeric_limits<uint64_t>::max();
  std::vector<CounterEvent> counters;
  const std::optional<std::pair<uint64_t, uint64_t>> bounds =
      AppendProtoCounterSeries(series, id_ctx, min_start, counters);
  ASSERT_TRUE(bounds.has_value());
  EXPECT_EQ(*bounds, std::make_pair(500'000ULL, 3'000'000ULL));
  EXPECT_EQ(min_start, 500'000ULL);
  ASSERT_EQ(counters.size(), 1u);
  EXPECT_THAT(
      counters[0].timestamps,
      ElementsAre(DoubleEq(0.5), DoubleEq(1.0), DoubleEq(1.0), DoubleEq(3.0)));
  EXPECT_THAT(counters[0].values, ElementsAre(DoubleEq(5.0), DoubleEq(10.0),
                                              DoubleEq(11.0), DoubleEq(30.0)));
}

TEST(
    PackedXchnIngestorTest,
    CrossFrameCounterSegmentsWidenBothEndpointFrameBoundsWithoutAlwaysProcess) {
  // Frame 0: counter "HBM" at 1000 ms + complete event [1000, 1020] ms.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("op_f0");
  f0.add_interned_strings("op_f1");
  f0.add_interned_strings("HBM");
  f0.add_interned_strings("MXU");
  xprof::Process* p0 = f0.mutable_metadata()->add_processes();
  p0->set_id(1);
  p0->set_name("TPU:0");
  xprof::Thread* t0 = p0->add_threads();
  t0->set_id(10);
  t0->set_name("Ops");
  xprof::TraceEventSeries* s0 = f0.add_complete_events();
  s0->mutable_metadata()->set_process_id(1);
  s0->mutable_metadata()->set_thread_id(10);
  s0->add_deltas(1'000'000'000'000ULL);
  s0->add_durations(20'000'000'000ULL);
  s0->add_name_refs(1);
  xprof::TraceEventSeries* c0 = f0.add_counter_events();
  c0->mutable_metadata()->set_process_id(1);
  c0->mutable_metadata()->set_name_ref(3);
  c0->add_deltas(1'000'000'000'000ULL);
  c0->add_event_metadata()->set_counter_value_double(10.0);

  // Frame 1: complete event [1200, 1220] ms, no counter events.
  xprof::TraceDataResponse f1;
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'200'000'000'000ULL);
  s1->add_durations(20'000'000'000ULL);
  s1->add_name_refs(2);

  // Frame 2: counter "HBM" continues at 1400 ms and 1500 ms.
  xprof::TraceDataResponse f2;
  xprof::TraceEventSeries* c2 = f2.add_counter_events();
  c2->mutable_metadata()->set_process_id(1);
  c2->mutable_metadata()->set_name_ref(3);
  c2->add_deltas(1'400'000'000'000ULL);
  c2->add_event_metadata()->set_counter_value_double(20.0);
  c2->add_deltas(100'000'000'000ULL);
  c2->add_event_metadata()->set_counter_value_double(30.0);

  // Frame 3: unrelated counter "MXU" at 2000 ms.
  xprof::TraceDataResponse f3;
  xprof::TraceEventSeries* c3 = f3.add_counter_events();
  c3->mutable_metadata()->set_process_id(1);
  c3->mutable_metadata()->set_name_ref(4);
  c3->add_deltas(2'000'000'000'000ULL);
  c3->add_event_metadata()->set_counter_value_double(50.0);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f2, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f3, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res = RunPackedXchnDirect(
      payload, dp, timeline, /*step_budget=*/64, /*record_summaries=*/true);
  ASSERT_EQ(res.frame_summaries.size(), 4u);
  for (const XchnFrameSummary& summary : res.frame_summaries) {
    EXPECT_FALSE(summary.always_process);
    EXPECT_TRUE(summary.has_non_split_bounds);
  }
  // Frame 0 widens to Frame 2's first "HBM" sample (1400 ms), not 1500 ms.
  EXPECT_EQ(res.frame_summaries[0].min_start_ps, 1'000'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[0].max_end_ps, 1'400'000'000'000ULL);
  // Frame 1 only covers its own complete event.
  EXPECT_EQ(res.frame_summaries[1].min_start_ps, 1'200'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[1].max_end_ps, 1'220'000'000'000ULL);
  // Frame 2 widens back to Frame 0's previous "HBM" sample (1000 ms).
  EXPECT_EQ(res.frame_summaries[2].min_start_ps, 1'000'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[2].max_end_ps, 1'500'000'000'000ULL);
  // Frame 3's distinct "MXU" counter remains tightly bounded at 2000 ms.
  EXPECT_EQ(res.frame_summaries[3].min_start_ps, 2'000'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[3].max_end_ps, 2'000'000'000'000ULL);

  // The last sample of each counter is reported, for the time ranges after it,
  // which need not overlap the frame of the sample.
  EXPECT_THAT(res.last_counter_samples,
              ElementsAre(IsSingleSampleOfCounter("HBM", 1'500'000.0, 30.0),
                          IsSingleSampleOfCounter("MXU", 2'000'000.0, 50.0)));
}

TEST(PackedXchnIngestorTest, CounterSeriesOutOfOrderReportLatestSampleAsLast) {
  // Frame 0: counter "HBM" at 2500 ms.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("HBM");
  xprof::Process* process = f0.mutable_metadata()->add_processes();
  process->set_id(1);
  process->set_name("TPU:0");
  xprof::TraceEventSeries* c0 = f0.add_counter_events();
  c0->mutable_metadata()->set_process_id(1);
  c0->mutable_metadata()->set_name_ref(1);
  c0->add_deltas(2'500'000'000'000ULL);
  c0->add_event_metadata()->set_counter_value_double(25.0);

  // Frame 1: an earlier sample of "HBM", at 1000 ms.
  xprof::TraceDataResponse f1;
  xprof::TraceEventSeries* c1 = f1.add_counter_events();
  c1->mutable_metadata()->set_process_id(1);
  c1->mutable_metadata()->set_name_ref(1);
  c1->add_deltas(1'000'000'000'000ULL);
  c1->add_event_metadata()->set_counter_value_double(10.0);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  const PackedXchnIngestor::FinishResult res = RunPackedXchnDirect(
      payload, dp, timeline, /*step_budget=*/64, /*record_summaries=*/true);
  ASSERT_EQ(res.frame_summaries.size(), 2u);

  // Frame 0 has the last sample of the counter, although its series comes
  // first.
  EXPECT_THAT(res.last_counter_samples,
              ElementsAre(IsSingleSampleOfCounter("HBM", 2'500'000.0, 25.0)));
  // The sample of Frame 1 is held until that of Frame 0.
  EXPECT_EQ(res.frame_summaries[1].min_start_ps, 1'000'000'000'000ULL);
  EXPECT_EQ(res.frame_summaries[1].max_end_ps, 2'500'000'000'000ULL);
}

TEST(PackedXchnIngestorTest,
     MpmdSortIndexMergePreservesRankedStagesAndUpgradesBetterCoverage) {
  constexpr uint32_t kUnrankedBase = 1u << 30;
  auto add_proc = [](xprof::TraceDataResponse& frame, ProcessId pid,
                     absl::string_view name,
                     std::optional<uint32_t> sort_index) {
    xprof::Process* p = frame.mutable_metadata()->add_processes();
    p->set_id(pid);
    if (!name.empty()) {
      p->set_name(std::string(name));
    }
    if (sort_index.has_value()) {
      p->set_sort_index(*sort_index);
    }
    xprof::Thread* th = p->add_threads();
    th->set_id(10);
    th->set_name("Ops");
  };
  auto add_ev = [](xprof::TraceDataResponse& frame, ProcessId pid,
                   uint64_t ts_ps) {
    xprof::TraceEventSeries* s = frame.add_complete_events();
    s->mutable_metadata()->set_process_id(pid);
    s->mutable_metadata()->set_thread_id(10);
    s->add_deltas(ts_ps);
    s->add_durations(100'000ULL);
    s->add_name_refs(1);
  };

  // Part 1: MPMD enabled.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("op");
  xprof::DetailItem* d = f0.add_details();
  d->set_name("mpmd_pipeline_view");
  d->set_value(true);
  add_proc(f0, 1, "P1", 0u);
  add_proc(f0, 2, "P2", kUnrankedBase + 2);
  add_proc(f0, 3, "P3", std::nullopt);
  add_ev(f0, 1, 1'000'000ULL);
  add_ev(f0, 2, 1'000'000ULL);
  add_ev(f0, 3, 1'000'000ULL);

  // Frame 1 (`incoming_ranks = 0 <= existing_ranks = 1`, so
  // `overwrite_mpmd_ranks = false`): unranked fallback for P1 must NOT clobber
  // rank 0; ranked P2 (1) upgrades unranked placeholder; ranked P3 (2) sets
  // previously unset P3; unranked P4 is adopted since P4 was unset.
  xprof::TraceDataResponse f1;
  add_proc(f1, 1, "", kUnrankedBase + 1);
  add_proc(f1, 2, "", 1u);
  add_proc(f1, 3, "", 2u);
  add_proc(f1, 4, "P4", kUnrankedBase + 4);
  add_ev(f1, 1, 2'000'000ULL);
  add_ev(f1, 4, 2'000'000ULL);

  // Frame 2: incoming contiguous ranks = 1 (only {0}) <= existing 3 ({0,1,2}),
  // so existing ranked P1 (0) and P2 (1) must be preserved.
  xprof::TraceDataResponse f2;
  add_proc(f2, 1, "", 2u);
  add_proc(f2, 2, "", 0u);
  add_ev(f2, 2, 3'000'000ULL);

  auto extract_process_pids = [](const FlameChartTimelineData& data) {
    std::vector<ProcessId> pids;
    for (const Group& g : data.groups) {
      if (g.nesting_level == 1) {
        pids.push_back(g.pid);
      }
    }
    return pids;
  };

  {
    std::string payload(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f2, payload).ok());

    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    RunPackedXchnDirect(payload, dp, timeline);
    // Expected order: P1 (0), P2 (1), P3 (2), P4 (unranked kBase+4).
    EXPECT_THAT(extract_process_pids(timeline.timeline_data()),
                ElementsAre(1u, 2u, 3u, 4u));
  }

  // Frame 3: strictly better contiguous coverage (4 ranks: P4=0, P3=1, P1=2,
  // P2=3) overwrites earlier 3-rank assignment.
  xprof::TraceDataResponse f3;
  add_proc(f3, 4, "", 0u);
  add_proc(f3, 3, "", 1u);
  add_proc(f3, 1, "", 2u);
  add_proc(f3, 2, "", 3u);
  add_ev(f3, 3, 4'000'000ULL);
  {
    std::string payload(tensorflow::profiler::kXChunkMagic);
    ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f2, payload).ok());
    ASSERT_TRUE(AppendCompressedXChunkFrame(f3, payload).ok());

    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    DataProvider dp;
    RunPackedXchnDirect(payload, dp, timeline);
    EXPECT_THAT(extract_process_pids(timeline.timeline_data()),
                ElementsAre(4u, 3u, 1u, 2u));
  }
}

TEST(PackedXchnIngestorTest,
     RejectsCraftedZstdHeaderAndEnforcesDecompressAndSliceCaps) {
  // Crafted Zstd frame header declaring a 4 GiB uncompressed content size
  // (single-segment flag + 8-byte FCS = 4 GiB) followed by truncated block
  // bytes. Single-shot `Decompress()` would attempt a 4 GiB allocation;
  // streaming decompression rejects it within the fixed 8 MiB window.
  const std::string crafted_4gib_zstd(
      "\x28\xb5\x2f\xfd\xe0"
      "\x00\x00\x00\x00\x01\x00\x00\x00"
      "\x01\x00",
      15);

  // Valid frame with 3 wire slices (2 complete + 1 async) and ~4 KiB payload.
  xprof::TraceDataResponse three_slice_frame =
      MakeBasicXchnFrame(2, "over_slice_cap");
  three_slice_frame.add_interned_strings(std::string(4096, 'p'));
  xprof::TraceEventSeries* extra_comp = three_slice_frame.add_complete_events();
  extra_comp->mutable_metadata()->set_process_id(1);
  extra_comp->mutable_metadata()->set_thread_id(11);
  extra_comp->add_deltas(2'000'000ULL);
  extra_comp->add_durations(100'000ULL);
  extra_comp->add_name_refs(1);
  xprof::TraceEventSeries* extra_async = three_slice_frame.add_async_events();
  extra_async->mutable_metadata()->set_process_id(1);
  extra_async->mutable_metadata()->set_name_ref(1);
  extra_async->add_deltas(3'000'000ULL);
  extra_async->add_durations(100'000ULL);
  ASSERT_OK_AND_ASSIGN(const std::string three_slice_zstd,
                       CompressTraceDataResponse(three_slice_frame));

  // Small valid frame (1 slice, < 512 bytes uncompressed).
  const xprof::TraceDataResponse small_valid =
      MakeBasicXchnFrame(1, "small_ok");
  ASSERT_OK_AND_ASSIGN(const std::string small_valid_zstd,
                       CompressTraceDataResponse(small_valid));

  ColorPalette palette = ColorPalette::Default();
  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};

  // 1. Crafted 4 GiB Zstd header is skipped cleanly without OOM and does not
  // block subsequent valid frames.
  {
    std::string payload(tensorflow::profiler::kXChunkMagic);
    AppendRawFramedBlob(crafted_4gib_zstd, payload);
    AppendRawFramedBlob(small_valid_zstd, payload);

    Timeline timeline(palette);
    DataProvider dp;
    dp.BeginIncrementalLoad(timeline);
    PackedXchnIngestor ingestor;
    ingestor.Begin(/*is_initial_load=*/true,
                   /*recording_frame_summaries=*/false, std::nullopt,
                   std::nullopt, false);
    size_t idx = 0;
    ingestor.AppendPayload(payload, idx);
    while (ingestor.Step(100, absl::Milliseconds(100), false, clock_fn,
                         on_details, dp, timeline)) {
    }
    const PackedXchnIngestor::FinishResult res =
        ingestor.Finish(clock_fn, on_details, dp, timeline);
    dp.FinishIncrementalLoad();
    EXPECT_TRUE(res.full_trace_loaded);
    ASSERT_EQ(timeline.timeline_data().total_events(), 1u);
    EXPECT_EQ(timeline.timeline_data().GetEntryName(0), "small_ok");
    EXPECT_EQ(ingestor.zstd_capacity(), 0u);
  }

  // 2. Decompressed byte cap rejects over-budget frames while accepting frames
  // within the cap.
  {
    std::string payload(tensorflow::profiler::kXChunkMagic);
    AppendRawFramedBlob(three_slice_zstd, payload);
    AppendRawFramedBlob(small_valid_zstd, payload);

    Timeline timeline(palette);
    DataProvider dp;
    dp.BeginIncrementalLoad(timeline);
    PackedXchnIngestor ingestor;
    ingestor.SetDecodeLimitsForTest(/*max_decompressed_frame_bytes=*/1024,
                                    /*max_wire_slices=*/100);
    ingestor.Begin(/*is_initial_load=*/true,
                   /*recording_frame_summaries=*/false, std::nullopt,
                   std::nullopt, false);
    size_t idx = 0;
    ingestor.AppendPayload(payload, idx);
    while (ingestor.Step(100, absl::Milliseconds(100), false, clock_fn,
                         on_details, dp, timeline)) {
    }
    ingestor.Finish(clock_fn, on_details, dp, timeline);
    dp.FinishIncrementalLoad();
    ASSERT_EQ(timeline.timeline_data().total_events(), 1u);
    EXPECT_EQ(timeline.timeline_data().GetEntryName(0), "small_ok");
  }

  // 3. Wire-slice count cap rejects frames exceeding `max_wire_slices` while
  // accepting frames within the cap.
  {
    std::string payload(tensorflow::profiler::kXChunkMagic);
    AppendRawFramedBlob(three_slice_zstd, payload);
    AppendRawFramedBlob(small_valid_zstd, payload);

    Timeline timeline(palette);
    DataProvider dp;
    dp.BeginIncrementalLoad(timeline);
    PackedXchnIngestor ingestor;
    ingestor.SetDecodeLimitsForTest(
        IncrementalWireSplitter::kMaxTotalDecompressedBytes,
        /*max_wire_slices=*/2);
    ingestor.Begin(/*is_initial_load=*/true,
                   /*recording_frame_summaries=*/false, std::nullopt,
                   std::nullopt, false);
    size_t idx = 0;
    ingestor.AppendPayload(payload, idx);
    while (ingestor.Step(100, absl::Milliseconds(100), false, clock_fn,
                         on_details, dp, timeline)) {
    }
    ingestor.Finish(clock_fn, on_details, dp, timeline);
    dp.FinishIncrementalLoad();
    ASSERT_EQ(timeline.timeline_data().total_events(), 1u);
    EXPECT_EQ(timeline.timeline_data().GetEntryName(0), "small_ok");
  }
}

TEST(PackedXchnIngestorTest,
     CollapsedFramesAdvanceFlushClockWhileAnimationDeferralRetriesPromptly) {
  auto make_frame = [](uint64_t frame_idx, bool include_headers,
                       bool add_expanded_pid1, bool add_collapsed_pid2) {
    xprof::TraceDataResponse frame;
    if (include_headers) {
      frame.set_full_timespan_start_ps(0ULL);
      frame.set_full_timespan_end_ps(100'000'000'000ULL);
      frame.add_interned_strings("");
      frame.add_interned_strings("exp_op");
      frame.add_interned_strings("col_op");
      xprof::Process* p1 = frame.mutable_metadata()->add_processes();
      p1->set_id(1);
      p1->set_name("ExpandedProc");
      p1->set_sort_index(0);
      xprof::Thread* t1 = p1->add_threads();
      t1->set_id(10);
      t1->set_name("T1");
      xprof::Process* p2 = frame.mutable_metadata()->add_processes();
      p2->set_id(2);
      p2->set_name("CollapsedProc");
      p2->set_sort_index(1);
      xprof::Thread* t2 = p2->add_threads();
      t2->set_id(20);
      t2->set_name("T2");
    }
    const uint64_t base_ts = (frame_idx + 1) * 10'000'000ULL;
    if (add_expanded_pid1) {
      xprof::TraceEventSeries* s1 = frame.add_complete_events();
      s1->mutable_metadata()->set_process_id(1);
      s1->mutable_metadata()->set_thread_id(10);
      s1->add_deltas(base_ts);
      s1->add_durations(1'000'000ULL);
      s1->add_name_refs(1);
    }
    if (add_collapsed_pid2) {
      xprof::TraceEventSeries* s2 = frame.add_complete_events();
      s2->mutable_metadata()->set_process_id(2);
      s2->mutable_metadata()->set_thread_id(20);
      s2->add_deltas(base_ts);
      s2->add_durations(1'000'000ULL);
      s2->add_name_refs(2);
    }
    return frame;
  };

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(
      AppendCompressedXChunkFrame(make_frame(0, true, true, true), payload)
          .ok());
  // Four consecutive collapsed-only frames (Frames 1..4).
  for (uint64_t f = 1; f <= 4; ++f) {
    ASSERT_TRUE(
        AppendCompressedXChunkFrame(make_frame(f, false, false, true), payload)
            .ok());
  }

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
  size_t idx = 0;
  ingestor.AppendPayload(payload, idx);

  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(10);
  const auto clock_fn = [&fake_now]() { return fake_now; };
  const auto on_details = [](const xprof::TraceDataResponse&) {};

  // Frame 0 flushes expanded PID 1 immediately.
  ASSERT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);

  // Advance past the 250 ms interval: Step pauses at Frame 1 boundary, sees
  // `kNothingDirty`, and advances `last_progressive_flush_time_` without
  // incrementing `frames_flushed_`.
  fake_now += absl::Milliseconds(300);
  ASSERT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);

  // Only 10 ms later (< 250 ms): all 3 remaining collapsed frames (Frames 2..4)
  // drain in a single `Step()` call instead of breaking at every frame
  // boundary.
  fake_now += absl::Milliseconds(10);
  EXPECT_FALSE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                             on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);

  // Now enqueue two frames touching expanded PID 1 while viewport animation is
  // active: Frame 5 hits `kDeferred` (leaving `last_progressive_flush_time_`
  // unadvanced), so once animation settles without advancing the clock, Frame 6
  // flushes immediately.
  std::string exp_payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(
      AppendCompressedXChunkFrame(make_frame(5, false, true, false),
                                  exp_payload)
          .ok());
  ASSERT_TRUE(
      AppendCompressedXChunkFrame(make_frame(6, false, true, false),
                                  exp_payload)
          .ok());
  ingestor.AppendPayload(exp_payload, idx);

  fake_now += absl::Milliseconds(300);
  timeline.SetVisibleRange(TimeRange(10.0, 20.0), /*animate=*/true);
  ASSERT_TRUE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 1u);

  // Settle animation without advancing `fake_now`: flush must happen now.
  timeline.SetVisibleRange(TimeRange(10.0, 20.0), /*animate=*/false);
  EXPECT_FALSE(ingestor.Step(1000, absl::Milliseconds(100), false, clock_fn,
                             on_details, dp, timeline));
  EXPECT_EQ(ingestor.frames_flushed(), 2u);
  EXPECT_EQ(timeline.timeline_data().total_events(), 3u);

  ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_EQ(timeline.timeline_data().total_events(), 8u);
}

TEST(PackedXchnIngestorTest,
     ThreadlessProcessEmptyCounterFirstFramePublishesCleanly) {
  // Frame 0 has a threadless process metadata entry and an empty counter
  // series: `events_processed` increments to 1, entering
  // `PublishProgressiveSnapshot` -> `CollectExpandedVisiblePids` with empty
  // `groups` and zero threads on PID 1.
  xprof::TraceDataResponse f0;
  f0.add_interned_strings("");
  f0.add_interned_strings("empty_ctr");
  f0.add_interned_strings("real_op");
  xprof::Process* p0 = f0.mutable_metadata()->add_processes();
  p0->set_id(1);
  p0->set_name("ThreadlessProc");
  xprof::TraceEventSeries* c0 = f0.add_counter_events();
  c0->mutable_metadata()->set_process_id(1);
  c0->mutable_metadata()->set_name_ref(1);

  // Frame 1 adds a real thread and event on PID 1.
  xprof::TraceDataResponse f1;
  xprof::Process* p1 = f1.mutable_metadata()->add_processes();
  p1->set_id(1);
  xprof::Thread* t1 = p1->add_threads();
  t1->set_id(10);
  t1->set_name("Ops");
  xprof::TraceEventSeries* s1 = f1.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(10);
  s1->add_deltas(1'000'000ULL);
  s1->add_durations(200'000ULL);
  s1->add_name_refs(2);

  std::string payload(tensorflow::profiler::kXChunkMagic);
  ASSERT_TRUE(AppendCompressedXChunkFrame(f0, payload).ok());
  ASSERT_TRUE(AppendCompressedXChunkFrame(f1, payload).ok());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider dp;
  dp.BeginIncrementalLoad(timeline);
  PackedXchnIngestor ingestor;
  ingestor.Begin(/*is_initial_load=*/true, /*recording_frame_summaries=*/false,
                 std::nullopt, std::nullopt, false);
  size_t idx = 0;
  ingestor.AppendPayload(payload, idx);

  const auto clock_fn = []() { return absl::UnixEpoch(); };
  const auto on_details = [](const xprof::TraceDataResponse&) {};

  // Frame 0 flushes the threadless process cleanly; Frame 1 then publishes the
  // real event.
  ASSERT_TRUE(ingestor.Step(100, absl::Milliseconds(100), false, clock_fn,
                            on_details, dp, timeline));
  EXPECT_FALSE(ingestor.Step(100, absl::Milliseconds(100), false, clock_fn,
                             on_details, dp, timeline));
  const PackedXchnIngestor::FinishResult res =
      ingestor.Finish(clock_fn, on_details, dp, timeline);
  dp.FinishIncrementalLoad();
  EXPECT_TRUE(res.full_trace_loaded);
  EXPECT_EQ(timeline.timeline_data().total_events(), 1u);
}

}  // namespace
}  // namespace traceviewer
