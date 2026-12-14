#include "frontend/app/components/trace_viewer_v2/timeline/track_packer.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/btree_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_event_unpack.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using Ctx = tsl::profiler::ContextType;

struct SeriesEv {
  uint64_t delta_ps = 0;
  uint64_t dur_ps = 0;
  uint32_t name_ref = 0;
};

xprof::TraceEventSeries MakeSeries(uint32_t pid, uint32_t tid,
                                   absl::Span<const SeriesEv> events,
                                   uint32_t default_name_ref = 0) {
  xprof::TraceEventSeries series;
  series.mutable_metadata()->set_process_id(pid);
  series.mutable_metadata()->set_thread_id(tid);
  if (default_name_ref != 0) {
    series.mutable_metadata()->set_name_ref(default_name_ref);
  }
  for (const SeriesEv& ev : events) {
    series.add_deltas(ev.delta_ps);
    series.add_durations(ev.dur_ps);
    if (ev.name_ref != 0) series.add_name_refs(ev.name_ref);
  }
  return series;
}

struct TrackPackerTestHarness {
  std::vector<std::string> pool;
  FlameChartTimelineData data;
  TimeBounds bounds;
  TraceInformation<ProtoEventRef> trace_info;
  absl::btree_map<int, int> flow_counts;
  std::vector<uint32_t> op_map;
  std::vector<uint32_t> mod_map;
  int max_level = 0;

  explicit TrackPackerTestHarness(std::vector<std::string> strings,
                                  uint64_t time_origin_ps = 0ULL)
      : pool(std::move(strings)),
        op_map(pool.size(), std::numeric_limits<uint32_t>::max()),
        mod_map(pool.size(), std::numeric_limits<uint32_t>::max()) {
    data.time_origin_ps = time_origin_ps;
    data.interned_string_pool = pool;
  }

  absl::string_view GetStr(uint32_t ref) const {
    return ref < pool.size() ? absl::string_view(pool[ref]) : "";
  }

  Group* AddGroup(absl::string_view name, int start_level, ProcessId pid = 1,
                  ThreadId tid = 1) {
    data.groups.push_back({.type = Group::Type::kFlame,
                           .name = std::string(name),
                           .start_level = start_level,
                           .nesting_level = kThreadNestingLevel,
                           .expanded = true,
                           .pid = pid,
                           .tid = tid});
    return &data.groups.back();
  }

  TrackCommitContext Ctx(absl::string_view thread_name, int start_level = 0,
                         Group* group = nullptr,
                         RowPagePool* page_pool = nullptr,
                         absl::Span<const ModuleInterval> mod_iv = {}) {
    return TrackCommitContext{
        .thread_name = thread_name,
        .module_intervals = mod_iv,
        .start_level = start_level,
        .max_level = &max_level,
        .data = &data,
        .bounds = &bounds,
        .trace_info = &trace_info,
        .name_ref_to_op_index = &op_map,
        .name_ref_to_module_index = &mod_map,
        .flow_category_counts = &flow_counts,
        .group = group,
        .page_pool = page_pool,
    };
  }

  void Pack(absl::Span<TrackEvent> events, absl::string_view thread_name,
            int start_level = 0, absl::Span<const ModuleInterval> mod_iv = {}) {
    PackProtoEvents(events, TrackKind::kSync,
                    Ctx(thread_name, start_level, nullptr, nullptr, mod_iv),
                    [this](uint32_t ref) { return GetStr(ref); });
  }

  void UnpackProto(ProcessId pid, ThreadId tid, absl::string_view thread_name,
                   absl::Span<const xprof::TraceEventSeries* const> list,
                   int start_level = 0, uint64_t* max_end_ps_out = nullptr) {
    UnpackAndPackProtoTrack(
        pid, tid, list, static_cast<uint32_t>(pool.size()),
        Ctx(thread_name, start_level),
        [this](uint32_t ref) { return GetStr(ref); }, max_end_ps_out);
  }

  void UnpackWire(
      ProcessId pid, ThreadId tid, absl::string_view thread_name,
      absl::Span<const WireSeriesView* const> views, Group* group = nullptr,
      RowPagePool* page_pool = nullptr, uint64_t* max_end_ps_out = nullptr,
      absl::FunctionRef<void(size_t)> on_consumed = [](size_t) {}) {
    UnpackAndPackProtoSeriesWire(
        pid, tid, views, static_cast<uint32_t>(pool.size()),
        Ctx(thread_name, 0, group, page_pool),
        [this](uint32_t ref) { return GetStr(ref); }, max_end_ps_out,
        on_consumed);
  }
};

void ExpectTimelineParity(const FlameChartTimelineData& a,
                          const FlameChartTimelineData& b) {
  EXPECT_EQ(a.time_origin_ps, b.time_origin_ps);
  EXPECT_EQ(a.compact_name_u16_, b.compact_name_u16_);
  EXPECT_EQ(a.compact_name_u32_, b.compact_name_u32_);
  EXPECT_EQ(a.flow_ids_by_event_index, b.flow_ids_by_event_index);
  EXPECT_EQ(a.total_events(), b.total_events());
  if (a.total_events() != b.total_events()) return;
  for (size_t i = 0; i < b.total_events(); ++i) {
    EXPECT_EQ(a.EntryStartPs(i), b.EntryStartPs(i));
    EXPECT_EQ(a.EntryTotalPs(i), b.EntryTotalPs(i));
    EXPECT_EQ(a.EntryLevel(i), b.EntryLevel(i));
    EXPECT_THAT(a.GetEntrySelfTime(i), DoubleEq(b.GetEntrySelfTime(i)));
    EXPECT_EQ(a.GetEntryHloOpIndex(i), b.GetEntryHloOpIndex(i));
    EXPECT_EQ(a.GetEntryHloModuleIndex(i), b.GetEntryHloModuleIndex(i));
    EXPECT_EQ(a.sparse_entry_group_ids.Find(i),
              b.sparse_entry_group_ids.Find(i));
    EXPECT_EQ(a.non_zero_uids_by_event_index.Find(i),
              b.non_zero_uids_by_event_index.Find(i));
  }
}

void RunWireProtoParity(
    const std::vector<std::string>& pool, ProcessId pid, ThreadId tid,
    absl::string_view thread_name,
    absl::Span<const xprof::TraceEventSeries* const> series_list,
    TrackPackerTestHarness& h_wire, uint32_t interned_count,
    uint64_t* wire_max_out = nullptr) {
  std::vector<std::string> serialized(series_list.size());
  std::vector<WireSeriesView> views(series_list.size());
  std::vector<const WireSeriesView*> view_ptrs(series_list.size());
  uint64_t parse_max = 0;
  for (size_t i = 0; i < series_list.size(); ++i) {
    serialized[i] = series_list[i]->SerializeAsString();
    EXPECT_TRUE(TryParseWireSeriesView(serialized[i], views[i], &parse_max));
    view_ptrs[i] = &views[i];
  }
  TrackPackerTestHarness h_proto(pool);
  uint64_t proto_max = 0;
  uint64_t wire_max = 0;
  UnpackAndPackProtoTrack(
      pid, tid, series_list, interned_count, h_proto.Ctx(thread_name),
      [&h_proto](uint32_t r) { return h_proto.GetStr(r); }, &proto_max);
  UnpackAndPackProtoSeriesWire(
      pid, tid, view_ptrs, interned_count, h_wire.Ctx(thread_name),
      [&h_wire](uint32_t r) { return h_wire.GetStr(r); }, &wire_max);
  EXPECT_EQ(wire_max, proto_max);
  EXPECT_EQ(parse_max, proto_max);
  ExpectTimelineParity(h_wire.data, h_proto.data);
  if (wire_max_out != nullptr) *wire_max_out = wire_max;
}

TEST(TrackPackerTest, PackProtoEventsModulesLevelsSelfTimeAndGroupRuns) {
  TrackPackerTestHarness mod_h(
      {"", "op_before", "op_boundary_zero", "op_boundary_pos", "op_at_end"});
  const std::vector<ModuleInterval> modules = BuildDisjointModuleSegments({
      {.start = 50.0, .end = 250.0, .module_index = 1},
      {.start = 100.0, .end = 500.0, .module_index = 2},
  });
  std::vector<TrackEvent> mod_events = {
      {.ts_ps = 249000000ULL, .dur_ps = 1000000ULL, .name_index = 1},
      {.ts_ps = 250000000ULL, .dur_ps = 0ULL, .name_index = 2},
      {.ts_ps = 250000000ULL, .dur_ps = 10000000ULL, .name_index = 3},
      {.ts_ps = 500000000ULL, .dur_ps = 5000000ULL, .name_index = 4},
  };
  mod_h.Pack(absl::MakeSpan(mod_events), kXlaOps, 0, modules);
  EXPECT_THAT(
      mod_h.data.hlo_track_rules,
      ElementsAre(AllOf(
          Field(&FlameChartTimelineData::HloTrackRule::begin_entry, Eq(0u)),
          Field(&FlameChartTimelineData::HloTrackRule::end_entry, Eq(4u)),
          Field(&FlameChartTimelineData::HloTrackRule::is_xla_ops, Eq(true)),
          Field(&FlameChartTimelineData::HloTrackRule::use_module_intervals,
                Eq(true)))));
  EXPECT_THAT(std::vector<uint32_t>({mod_h.data.GetEntryHloModuleIndex(0),
                                     mod_h.data.GetEntryHloModuleIndex(1),
                                     mod_h.data.GetEntryHloModuleIndex(2),
                                     mod_h.data.GetEntryHloModuleIndex(3)}),
              ElementsAre(1u, 2u, 0u, 2u));
  EXPECT_THAT(std::vector<absl::string_view>(
                  {mod_h.data.GetEntryHloOp(0), mod_h.data.GetEntryHloOp(1),
                   mod_h.data.GetEntryHloOp(2), mod_h.data.GetEntryHloOp(3)}),
              ElementsAre("op_before", "op_boundary_pos", "op_at_end",
                          "op_boundary_zero"));

  TrackPackerTestHarness nest_h(
      {"", "parent", "nested_child", "partial_overlap", "child_of_overlap"});
  nest_h.max_level = 3;
  std::vector<TrackEvent> nest_events = {
      {.ts_ps = 100000000ULL, .dur_ps = 200000000ULL, .name_index = 1},
      {.ts_ps = 120000000ULL, .dur_ps = 50000000ULL, .name_index = 2},
      {.ts_ps = 200000000ULL, .dur_ps = 150000000ULL, .name_index = 3},
      {.ts_ps = 300000000ULL, .dur_ps = 10000000ULL, .name_index = 4},
  };
  nest_h.Pack(absl::MakeSpan(nest_events), "Stream #0", /*start_level=*/3);
  EXPECT_EQ(nest_h.max_level, 5);
  EXPECT_THAT(std::vector<uint32_t>(
                  {nest_h.data.EntryLevel(0), nest_h.data.EntryLevel(1),
                   nest_h.data.EntryLevel(2), nest_h.data.EntryLevel(3)}),
              ElementsAre(3u, 4u, 4u, 5u));
  EXPECT_EQ(nest_h.data.sparse_self_times.size(), 2u);
  EXPECT_THAT(
      std::vector<Microseconds>(
          {nest_h.data.GetEntrySelfTime(0), nest_h.data.GetEntrySelfTime(1),
           nest_h.data.GetEntrySelfTime(2), nest_h.data.GetEntrySelfTime(3)}),
      ElementsAre(DoubleEq(150.0), DoubleEq(50.0), DoubleEq(140.0),
                  DoubleEq(10.0)));
  EXPECT_THAT(nest_h.bounds.min, DoubleEq(100.0));
  EXPECT_THAT(nest_h.bounds.max, DoubleEq(350.0));

  TrackPackerTestHarness grp_h({"", "ev"});
  std::vector<TrackEvent> t0 = {
      {.ts_ps = 10000000ULL,
       .dur_ps = 5000000ULL,
       .group_id = 11,
       .name_index = 1},
      {.ts_ps = 12000000ULL, .dur_ps = 0ULL, .group_id = 11, .name_index = 1},
  };
  std::vector<TrackEvent> t1 = {
      {.ts_ps = 20000000ULL,
       .dur_ps = 5000000ULL,
       .group_id = 11,
       .name_index = 1},
  };
  grp_h.Pack(absl::MakeSpan(t0), "T0", 0);
  grp_h.Pack(absl::MakeSpan(t1), "T1", 2);
  EXPECT_EQ(grp_h.data.sparse_self_times.size(), 0u);
  EXPECT_THAT(
      grp_h.data.sparse_entry_group_ids.runs(),
      ElementsAre(GroupIdRuns::Run{.begin = 0, .end = 3, .group_id = 11}));
}

TEST(TrackPackerTest, LevelCapsOutOfRangeStartAndOriginRebase) {
  constexpr int kMaxU16 = std::numeric_limits<uint16_t>::max();
  constexpr int kLastValid = kMaxU16 - 1;

  TrackPackerTestHarness cap_h({"", "ev"});
  cap_h.max_level = kLastValid;
  std::vector<TrackEvent> events = {
      {.ts_ps = 10000000ULL,
       .dur_ps = 20000000ULL,
       .group_id = 5,
       .name_index = 1},
      {.ts_ps = 15000000ULL,
       .dur_ps = 5000000ULL,
       .group_id = 99,
       .name_index = 1},
      {.ts_ps = 40000000ULL,
       .dur_ps = 10000000ULL,
       .group_id = 5,
       .name_index = 1},
  };
  cap_h.Pack(absl::MakeSpan(events), "T0", kLastValid);
  ASSERT_EQ(cap_h.data.total_events(), 2u);
  EXPECT_EQ(cap_h.data.dropped_level_cap_events, 1u);
  EXPECT_EQ(cap_h.data.level_stats.size(), static_cast<size_t>(kLastValid) + 1);
  EXPECT_EQ(cap_h.data.level_offsets.size(),
            static_cast<size_t>(kLastValid) + 2);
  EXPECT_THAT(
      cap_h.data.sparse_entry_group_ids.runs(),
      ElementsAre(GroupIdRuns::Run{.begin = 0, .end = 2, .group_id = 5}));

  TrackPackerTestHarness rebase_h({"", "ev"}, /*time_origin_ps=*/500ULL);
  std::vector<TrackEvent> one = {{.ts_ps = 100ULL,
                                  .dur_ps = 50ULL,
                                  .name_index = 1,
                                  .hlo_op_ref = 99,
                                  .hlo_module_ref = 99}};
  rebase_h.Pack({}, "Empty", 0);
  rebase_h.Pack(absl::MakeSpan(one), "Neg", -1);
  rebase_h.Pack(absl::MakeSpan(one), "Hi", kMaxU16);
  EXPECT_EQ(rebase_h.data.dropped_level_cap_events, 2u);
  EXPECT_EQ(rebase_h.data.total_events(), 0u);

  rebase_h.data.packed_start_ps_.PushBack(0);
  rebase_h.data.packed_total_ps_.PushBack(10);
  rebase_h.data.compact_name_u32_.push_back(1);
  rebase_h.data.level_offsets = {0, 1};
  rebase_h.Pack(absl::MakeSpan(one), "Rebase", 1);
  EXPECT_EQ(rebase_h.data.time_origin_ps, 100ULL);
  EXPECT_EQ(rebase_h.data.EntryStartPs(0), 500ULL);
  EXPECT_EQ(rebase_h.data.EntryStartPs(1), 100ULL);
}

TEST(TrackPackerTest, MultiSeriesMergeSparseMetadataRleAnd64BitGroupIds) {
  constexpr uint32_t kHighU32Group = 0x80000001u;
  constexpr int64_t kLarge64Group = (int64_t{1} << 40) + 7;

  TrackPackerTestHarness h(
      {"", "late_ev", "early_ev", "tpu_launch", "fusion.1", "module_main(1)"});
  h.trace_info.name_interner.SetInitialPool(h.pool);

  xprof::TraceEventSeries series_a = MakeSeries(
      7, 2, {{200000000ULL, 30000000ULL, 0}}, /*default_name_ref=*/1);
  xprof::TraceEventMetadata* meta_a = series_a.add_event_metadata();
  meta_a->set_serial(42);
  meta_a->set_flow_id(99);
  meta_a->set_flow_category(3);
  meta_a->set_group_id(kHighU32Group);
  meta_a->set_hlo_op_ref(4);
  meta_a->set_hlo_module_ref(5);

  xprof::TraceEventSeries series_b = MakeSeries(
      7, 2, {{100000000ULL, 50000000ULL, 2}, {0ULL, 10000000ULL, 99}});
  series_b.add_group_id_run_values(kLarge64Group);
  series_b.add_group_id_run_lengths(1);
  series_b.add_event_metadata_indices(1);
  xprof::TraceEventMetadata* meta_b = series_b.add_event_metadata();
  meta_b->set_hlo_op_ref(99);
  meta_b->set_hlo_module_ref(99);
  meta_b->set_flow_id(100);

  h.UnpackProto(7, 2, "Thread_2", {&series_a, &series_b});
  ASSERT_EQ(h.data.total_events(), 3u);
  EXPECT_EQ(h.data.EntryNameId(0), 2u);
  EXPECT_EQ(h.data.EntryNameId(1), 1u);
  EXPECT_EQ(h.data.EntryNameId(2), 0u);
  EXPECT_EQ(h.data.sparse_entry_group_ids.Find(0), kLarge64Group);
  EXPECT_EQ(h.data.sparse_entry_group_ids.Find(1),
            static_cast<int64_t>(kHighU32Group));
  EXPECT_EQ(h.data.non_zero_uids_by_event_index.Find(1), 42u);
  EXPECT_EQ(h.trace_info.op_interner.pool()[h.data.GetEntryHloOpIndex(1)],
            "fusion.1");
  EXPECT_EQ(
      h.trace_info.module_interner.pool()[h.data.GetEntryHloModuleIndex(1)],
      "module_main(1)");
  EXPECT_THAT(h.data.flow_ids_by_event_index,
              UnorderedElementsAre(Pair(1, 99ULL), Pair(2, 100ULL)));
  EXPECT_THAT(h.flow_counts,
              ElementsAre(Pair(static_cast<int>(Ctx::kGeneric), 1),
                          Pair(static_cast<int>(Ctx::kTpuLaunch), 1)));
  EXPECT_THAT(
      h.trace_info.flow_events_by_id.FindEndpoints(99ULL),
      ElementsAre(AllOf(Field(&FlowEndpoint::pid, Eq(7u)),
                        Field(&FlowEndpoint::tid, Eq(2u)),
                        Field(&FlowEndpoint::ts, DoubleEq(200.0)),
                        Field(&FlowEndpoint::category, Eq(Ctx::kTpuLaunch)))));

  int mod_calls = 0;
  xprof::TraceEventSeries series_c = MakeSeries(1, 1,
                                                {{10000000ULL, 5000000ULL, 1},
                                                 {10000000ULL, 5000000ULL, 2},
                                                 {10000000ULL, 5000000ULL, 2}});
  for (int idx : {1, 2}) {
    series_c.add_event_metadata_indices(idx);
    xprof::TraceEventMetadata* meta = series_c.add_event_metadata();
    meta->set_hlo_op_ref(4);
    meta->set_hlo_module_ref(5);
  }
  TrackPackerTestHarness cache_h(h.pool);
  UnpackAndPackProtoTrack(
      1, 1, {&series_c}, static_cast<uint32_t>(cache_h.pool.size()),
      cache_h.Ctx("T1"), [&](uint32_t ref) -> absl::string_view {
        if (ref == 5) ++mod_calls;
        return cache_h.GetStr(ref);
      });
  EXPECT_EQ(mod_calls, 1);
  EXPECT_EQ(cache_h.data.GetEntryHloModuleIndex(1),
            cache_h.data.GetEntryHloModuleIndex(2));
}

TEST(TrackPackerTest, MultiSegmentWireAndProtoParityTiesAndRebase) {
  const std::vector<std::string> pool = {"",          "outer_step", "inner_a",
                                         "tie_short", "tie_long",   "tail"};

  // 1. Single-series tie-breaking parity.
  xprof::TraceEventSeries single = MakeSeries(1, 5,
                                              {{100000000ULL, 400000000ULL, 1},
                                               {50000000ULL, 50000000ULL, 2},
                                               {100000000ULL, 10000000ULL, 3},
                                               {0ULL, 80000000ULL, 4},
                                               {150000000ULL, 20000000ULL, 5}});
  TrackPackerTestHarness h_single(pool);
  uint64_t single_max = 0;
  {
    SCOPED_TRACE("single-series monotonic parity");
    RunWireProtoParity(pool, 1, 5, kXlaOps, {&single}, h_single, pool.size(),
                       &single_max);
  }
  EXPECT_EQ(single_max, 500000000ULL);

  // 2. Multi-segment monotonic streaming with empty segments & callbacks.
  xprof::TraceEventSeries seg0 = MakeSeries(
      1, 5, {{100000000ULL, 300000000ULL, 1}, {20000000ULL, 30000000ULL, 2}});
  xprof::TraceEventSeries seg_empty = MakeSeries(1, 5, {});
  xprof::TraceEventSeries seg1 = MakeSeries(1, 5,
                                            {{200000000ULL, 50000000ULL, 3},
                                             {0ULL, 40000000ULL, 4},
                                             {300000000ULL, 20000000ULL, 5}});
  const std::string w0 = seg0.SerializeAsString();
  const std::string we = seg_empty.SerializeAsString();
  const std::string w1 = seg1.SerializeAsString();
  WireSeriesView v0, ve, v1;
  ASSERT_TRUE(TryParseWireSeriesView(w0, v0, nullptr,
                                     WireSeriesScanMode::kDeferLastTsPs));
  ASSERT_TRUE(TryParseWireSeriesView(we, ve));
  ASSERT_TRUE(TryParseWireSeriesView(w1, v1));
  RowPagePool page_pool;
  TrackPackerTestHarness seg_h(pool);
  Group* group = seg_h.AddGroup("T5", 0, 1, 5);
  std::vector<size_t> consumed;
  seg_h.UnpackWire(1, 5, "T5", {&v0, &ve, &v1, &ve}, group, &page_pool, nullptr,
                   [&](size_t idx) { consumed.push_back(idx); });
  EXPECT_THAT(consumed, ElementsAre(0u, 1u, 2u, 3u));
  ASSERT_EQ(seg_h.data.total_events(), 5u);
  EXPECT_FALSE(group->wide_name_ids);
  EXPECT_THAT(seg_h.data.GetEntrySelfTime(0), DoubleEq(220.0));

  // 3. Cross-series non-monotonic (negative delta & unsorted tie) parity.
  xprof::TraceEventSeries s0 = MakeSeries(
      1, 1, {{100000000ULL, 200000000ULL, 1}, {100000000ULL, 20000000ULL, 2}});
  xprof::TraceEventSeries s1 = MakeSeries(
      1, 1,
      {{static_cast<uint64_t>(int64_t{-150000000LL}), 10000000ULL, 3},
       {120000000ULL, 30000000ULL, 4},
       {0ULL, 60000000ULL, 5}});
  TrackPackerTestHarness h_nm(pool);
  {
    SCOPED_TRACE("cross-series non-monotonic parity");
    RunWireProtoParity(pool, 1, 1, "T1", {&s0, &seg_empty, &s1}, h_nm,
                       pool.size());
  }

  // 4. Rebase when subsequent track dips below data.time_origin_ps.
  TrackPackerTestHarness reb_h(pool, /*time_origin_ps=*/100000000ULL);
  xprof::TraceEventSeries r0 =
      MakeSeries(1, 10, {{100000000ULL, 10000000ULL, 1}});
  xprof::TraceEventSeries r1 =
      MakeSeries(1, 20,
                 {{120000000ULL, 10000000ULL, 2},
                  {static_cast<uint64_t>(-70000000LL), 10000000ULL, 3}});
  reb_h.UnpackProto(1, 10, "T0", {&r0}, 0);
  reb_h.UnpackProto(1, 20, "T1", {&r1}, 1);
  EXPECT_EQ(reb_h.data.time_origin_ps, 50000000ULL);
  EXPECT_EQ(reb_h.data.EntryStartPs(0), 100000000ULL);
  EXPECT_EQ(reb_h.data.EntryStartPs(1), 50000000ULL);
  EXPECT_EQ(reb_h.data.EntryStartPs(2), 120000000ULL);
}

TEST(TrackPackerTest, SplitSpanDurationPhaseBitsStitchedEndToEnd) {
  const std::vector<std::string> pool = {"", "outer_split", "child_op",
                                         "after_op"};
  xprof::TraceEventSeries seg0 = MakeSeries(
      1, 3,
      {{100000000ULL, 50000000ULL | duration_phase::kDurationPhaseBeginBit, 1},
       {10000000ULL, 20000000ULL, 2}});
  xprof::TraceEventSeries seg1 = MakeSeries(
      1, 3,
      {{100000000ULL, 300000000ULL | duration_phase::kDurationPhaseEndBit, 1},
       {350000000ULL, 50000000ULL, 3}});
  TrackPackerTestHarness h_wire(pool);
  uint64_t wire_max = 0;
  {
    SCOPED_TRACE("split-span duration phase stitching parity");
    RunWireProtoParity(pool, 1, 3, "T3", {&seg0, &seg1}, h_wire, pool.size(),
                       &wire_max);
  }
  EXPECT_EQ(wire_max, 500000000ULL);
  ASSERT_EQ(h_wire.data.total_events(), 3u);
  EXPECT_EQ(h_wire.max_level, 1);
  EXPECT_EQ(h_wire.data.EntryStartPs(0), 100000000ULL);
  EXPECT_EQ(h_wire.data.EntryTotalPs(0), 300000000ULL);
  EXPECT_THAT(h_wire.data.GetEntrySelfTime(0), DoubleEq(280.0));
  EXPECT_EQ(h_wire.data.EntryStartPs(1), 450000000ULL);
  EXPECT_EQ(h_wire.data.EntryStartPs(2), 110000000ULL);
  EXPECT_THAT(h_wire.bounds.max, DoubleEq(500.0));
}

TEST(TrackPackerTest, CancelledSplitSpanRemovedEndToEnd) {
  const std::vector<std::string> pool = {"", "cancelled", "child_op",
                                         "after_op", "outer"};
  // `outer` [50, 500] us encloses `cancelled` [100, ...] (cancelled with
  // 800 us raw duration -> end 900 us > 500 us) and `child_op` [110, 130] us.
  // A fresh re-emitted `cancelled` [100, 140] us follows the cancel in seg1:
  // if `kDurationCancel` were misrouted as `kDurationBegin`, it would extend
  // the first span to 800 us and merge with the following `End`, failing both
  // duration/self-time and bounds checks.
  xprof::TraceEventSeries seg0 = MakeSeries(
      1, 3,
      {{50000000ULL, 450000000ULL, 4},
       {50000000ULL, 50000000ULL | duration_phase::kDurationPhaseBeginBit, 1},
       {10000000ULL, 20000000ULL, 2}});
  xprof::TraceEventSeries seg1 = MakeSeries(
      1, 3,
      {{100000000ULL, 800000000ULL | duration_phase::kDurationPhaseCancel, 1},
       {0ULL, 10000000ULL | duration_phase::kDurationPhaseBeginBit, 1},
       {0ULL, 40000000ULL | duration_phase::kDurationPhaseEndBit, 1},
       {350000000ULL, 50000000ULL, 3}});
  TrackPackerTestHarness h_wire(pool);
  uint64_t wire_max = 0;
  {
    SCOPED_TRACE("cancelled split span parity");
    RunWireProtoParity(pool, 1, 3, "T3", {&seg0, &seg1}, h_wire, pool.size(),
                       &wire_max);
  }
  // `wire_max` and `bounds.max` ignore the 800 us cancelled tombstone.
  EXPECT_LE(wire_max, 500000000ULL);
  EXPECT_THAT(h_wire.bounds.max, DoubleEq(500.0));
  ASSERT_EQ(h_wire.data.total_events(), 4u);
  // Level 0: `outer` [50, 500] us; Level 1: fresh `cancelled` [100, 140] us +
  // `after_op` [450, 500] us; Level 2: `child_op` [110, 130] us.
  EXPECT_EQ(h_wire.max_level, 2);
  EXPECT_EQ(h_wire.data.EntryStartPs(0), 50000000ULL);
  EXPECT_EQ(h_wire.data.EntryTotalPs(0), 450000000ULL);
  // `outer` self-time = 450 - 40 (fresh span) - 50 (after_op) = 360 us.
  EXPECT_THAT(h_wire.data.GetEntrySelfTime(0), DoubleEq(360.0));
  EXPECT_EQ(h_wire.data.EntryStartPs(1), 100000000ULL);
  EXPECT_EQ(h_wire.data.EntryTotalPs(1), 40000000ULL);
  EXPECT_THAT(h_wire.data.GetEntrySelfTime(1), DoubleEq(20.0));
  EXPECT_EQ(h_wire.data.EntryStartPs(2), 450000000ULL);
  EXPECT_EQ(h_wire.data.EntryStartPs(3), 110000000ULL);
}

TEST(TrackPackerTest, DecodeDurationPhaseDistinguishesCancel) {
  struct Case {
    uint64_t raw_dur_ps;
    StreamedEventPhase phase;
  };
  for (const Case& c : {
           Case{5, StreamedEventPhase::kComplete},
           Case{5 | duration_phase::kDurationPhaseBeginBit,
                StreamedEventPhase::kDurationBegin},
           Case{5 | duration_phase::kDurationPhaseEndBit,
                StreamedEventPhase::kDurationEnd},
           Case{5 | duration_phase::kDurationPhaseCancel,
                StreamedEventPhase::kDurationCancel},
       }) {
    SCOPED_TRACE(c.raw_dur_ps);
    const DecodedDurationPhase decoded = DecodeDurationPhase(c.raw_dur_ps);
    EXPECT_EQ(decoded.phase, c.phase);
    EXPECT_EQ(decoded.dur_ps, 5u);
  }
}

TEST(TrackPackerTest, WireMetadataCacheTruncatedCursorAndFallbackEdges) {
  const std::vector<std::string> pool = {"", "op", "mod", "tpu_launch"};

  TrackPackerTestHarness empty_h(pool);
  empty_h.UnpackWire(1, 1, "T", {});
  WireSeriesView empty_view;
  empty_h.UnpackWire(1, 1, "T", {&empty_view});
  EXPECT_EQ(empty_h.data.total_events(), 0u);

  // Wire metadata cache hit, flow_id==0, flow_category==0, and OOB refs.
  xprof::TraceEventSeries series = MakeSeries(1, 1,
                                              {{1000ULL, 5000ULL, 1},
                                               {100ULL, 500ULL, 99},
                                               {6000ULL, 100ULL, 1},
                                               {1000ULL, 100ULL, 1}});
  for (int i = 0; i < 4; ++i) {
    xprof::TraceEventMetadata* meta = series.add_event_metadata();
    meta->set_flow_id(i == 2 ? 0 : (10 + i));
    meta->set_flow_category(i == 3 ? 0 : 3);
    meta->set_hlo_op_ref(i == 1 ? 99 : 1);
    meta->set_hlo_module_ref(i == 1 ? 99 : 2);
    meta->set_group_id(5);
    meta->set_serial(100 + i);
  }
  TrackPackerTestHarness h_wire(pool);
  {
    SCOPED_TRACE("wire metadata cache and OOB refs parity");
    RunWireProtoParity(pool, 1, 1, "T", {&series}, h_wire, pool.size());
  }
  EXPECT_EQ(h_wire.flow_counts[static_cast<int>(Ctx::kTpuLaunch)], 2);
  EXPECT_EQ(h_wire.flow_counts[static_cast<int>(Ctx::kGeneric)], 1);

  // Truncated wire cursor mid-read stops cleanly after decoded events.
  WireSeriesView bad_view{.deltas_count = 2,
                          .deltas_bytes = "\x01\x80",
                          .can_stream_directly = true};
  TrackPackerTestHarness trunc_h(pool);
  trunc_h.UnpackWire(1, 1, "T", {&bad_view});
  EXPECT_EQ(trunc_h.data.total_events(), 1u);

  // Wire fallback (!can_stream_directly) including an unparseable segment.
  std::string unpacked_wire;
  unpacked_wire.push_back(static_cast<char>((2 << 3) | 0));
  unpacked_wire.push_back(static_cast<char>(100));
  WireSeriesView fb_valid;
  ASSERT_TRUE(TryParseWireSeriesView(unpacked_wire, fb_valid));
  ASSERT_FALSE(fb_valid.can_stream_directly);
  WireSeriesView fb_corrupt{
      .deltas_count = 1, .series_wire = "\x80", .can_stream_directly = false};
  TrackPackerTestHarness fb_h(pool);
  std::vector<size_t> fb_consumed;
  fb_h.UnpackWire(1, 1, "T", {&fb_valid, &fb_corrupt}, nullptr, nullptr,
                  nullptr, [&](size_t idx) { fb_consumed.push_back(idx); });
  EXPECT_THAT(fb_consumed, ElementsAre(0u, 1u));
  EXPECT_EQ(fb_h.data.total_events(), 1u);
}

TEST(TrackPackerTest, WireAndProtoMetadataPrecedenceNegativeAndExactOobRefs) {
  const std::vector<std::string> pool = {"", "op_a", "op_b", "oob_sentinel"};
  constexpr uint32_t kInternedCount = 3;
  xprof::TraceEventSeries series =
      MakeSeries(1, 2,
                 {{1000ULL, 500ULL, 1},
                  {2000ULL, 500ULL, 2},
                  {3000ULL, 500ULL, kInternedCount}});
  series.add_group_id_run_values(77);
  series.add_group_id_run_lengths(-1);
  series.add_group_id_run_values(0);
  series.add_group_id_run_lengths(1);

  series.add_event_metadata_indices(-1);
  series.add_event_metadata()->set_serial(999);
  series.add_event_metadata_indices(0);
  xprof::TraceEventMetadata* meta0 = series.add_event_metadata();
  meta0->set_group_id(99);
  meta0->set_serial(11);
  series.add_event_metadata_indices(1);
  xprof::TraceEventMetadata* meta1 = series.add_event_metadata();
  meta1->set_serial(22);
  meta1->set_hlo_op_ref(-1);
  meta1->set_hlo_module_ref(-2);
  series.add_event_metadata_indices(2);
  xprof::TraceEventMetadata* meta2 = series.add_event_metadata();
  meta2->set_hlo_op_ref(static_cast<int32_t>(kInternedCount));
  meta2->set_hlo_module_ref(static_cast<int32_t>(kInternedCount));

  TrackPackerTestHarness h_wire(pool);
  {
    SCOPED_TRACE("metadata precedence and negative/OOB refs parity");
    RunWireProtoParity(pool, 1, 2, "T", {&series}, h_wire, kInternedCount);
  }
  ASSERT_EQ(h_wire.data.total_events(), 3u);
  EXPECT_EQ(h_wire.data.sparse_entry_group_ids.Find(0), 0);
  EXPECT_FALSE(h_wire.data.sparse_entry_group_ids.Find(1).has_value());
  EXPECT_EQ(h_wire.data.non_zero_uids_by_event_index.Find(0), 11u);
  EXPECT_EQ(h_wire.data.non_zero_uids_by_event_index.Find(1), 22u);
  EXPECT_EQ(h_wire.data.EntryNameId(2), 0u);
  EXPECT_EQ(h_wire.data.GetEntryHloOpIndex(1), 0u);
  EXPECT_EQ(h_wire.data.GetEntryHloModuleIndex(1), 0u);
  EXPECT_EQ(h_wire.data.GetEntryHloOpIndex(2), 0u);
  EXPECT_EQ(h_wire.data.GetEntryHloModuleIndex(2), 0u);
  EXPECT_TRUE(h_wire.data.flow_ids_by_event_index.empty());

  // Negative HLO refs remain 0u even when interned_strings_count is UINT32_MAX.
  TrackPackerTestHarness h_max(pool);
  UnpackAndPackProtoTrack(1, 2, {&series}, std::numeric_limits<uint32_t>::max(),
                          h_max.Ctx("Max"),
                          [&](uint32_t ref) { return h_max.GetStr(ref); });
  ASSERT_EQ(h_max.data.total_events(), 3u);
  EXPECT_EQ(h_max.data.GetEntryHloOpIndex(1), 0u);
  EXPECT_EQ(h_max.data.GetEntryHloModuleIndex(1), 0u);
}

}  // namespace
}  // namespace traceviewer
