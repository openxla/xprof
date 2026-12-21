#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/btree_map.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::SizeIs;
using Ctx = tsl::profiler::ContextType;

void PushEv(StagedPackedTrack& t, StreamedEventPhase ph, uint64_t ts,
            uint64_t dur, uint32_t name = 1, uint64_t origin = 0,
            RowPagePool* pool = nullptr) {
  t.PushStreamedEvent({.ts_ps = ts, .dur_ps = dur, .name_index = name}, ph,
                      origin, pool);
}
void PushComplete(StagedPackedTrack& t, uint64_t ts, uint64_t dur,
                  uint32_t name = 1, uint64_t origin = 0,
                  RowPagePool* pool = nullptr) {
  PushEv(t, StreamedEventPhase::kComplete, ts, dur, name, origin, pool);
}
void PushBegin(StagedPackedTrack& t, uint64_t ts, uint64_t dur,
               uint32_t name = 1, uint64_t origin = 0,
               RowPagePool* pool = nullptr) {
  PushEv(t, StreamedEventPhase::kDurationBegin, ts, dur, name, origin, pool);
}
void PushEnd(StagedPackedTrack& t, uint64_t ts, uint64_t dur, uint32_t name = 1,
             uint64_t origin = 0, RowPagePool* pool = nullptr) {
  PushEv(t, StreamedEventPhase::kDurationEnd, ts, dur, name, origin, pool);
}
void PushCancel(StagedPackedTrack& t, uint64_t ts, uint64_t dur,
                uint32_t name = 1, uint64_t origin = 0,
                RowPagePool* pool = nullptr) {
  PushEv(t, StreamedEventPhase::kDurationCancel, ts, dur, name, origin, pool);
}
void PushOrdered(StagedPackedTrack& t, uint64_t ts, uint64_t dur,
                 uint32_t name = 1, uint64_t origin = 0,
                 RowPagePool* pool = nullptr) {
  t.PushOrderedEvent({.ts_ps = ts, .dur_ps = dur, .name_index = name}, origin,
                     pool);
}
void AppendFlow(FlatFlowEndpointMap& map, uint64_t flow_id, Microseconds ts,
                uint32_t event_index = 0, ProcessId pid = 1, ThreadId tid = 1,
                Ctx category = Ctx::kGeneric) {
  map.Append(flow_id, {.pid = pid,
                       .tid = tid,
                       .ts = ts,
                       .event_index = event_index,
                       .category = category});
}

struct CommitOpts {
  int start_level = 0;
  Group* group = nullptr;
  RowPagePool* page_pool = nullptr;
  absl::btree_map<int, int>* counts = nullptr;
  absl::Span<const ModuleInterval> mod_iv = {};
  absl::Span<const ModuleInterval> op_iv = {};
  uint32_t default_mod = 0;
};

struct StagedTrackTestHarness {
  std::vector<std::string> pool;
  FlameChartTimelineData data;
  TimeBounds bounds;
  TraceInformation<ProtoEventRef> trace_info;
  absl::btree_map<int, int> flow_counts;
  std::vector<uint32_t> op_map;
  std::vector<uint32_t> mod_map;
  int max_level = 0;

  explicit StagedTrackTestHarness(std::vector<std::string> strings = {"", "op"},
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

  Group* AddGroup(absl::string_view name, int start_level = 0,
                  ProcessId pid = 1, ThreadId tid = 1) {
    data.groups.push_back({.type = Group::Type::kFlame,
                           .name = std::string(name),
                           .start_level = start_level,
                           .nesting_level = kThreadNestingLevel,
                           .expanded = true,
                           .pid = pid,
                           .tid = tid});
    return &data.groups.back();
  }

  TrackCommitContext MakeCtx(absl::string_view name, const CommitOpts& o = {}) {
    return TrackCommitContext{
        .thread_name = name,
        .module_intervals = o.mod_iv,
        .op_intervals = o.op_iv,
        .default_module_index = o.default_mod,
        .start_level = o.start_level,
        .max_level = &max_level,
        .data = &data,
        .bounds = &bounds,
        .trace_info = &trace_info,
        .name_ref_to_op_index = &op_map,
        .name_ref_to_module_index = &mod_map,
        .flow_category_counts = o.counts,
        .group = o.group,
        .page_pool = o.page_pool,
    };
  }

  void Splice(StagedPackedTrack& t, absl::string_view name,
              const CommitOpts& o = {}) {
    t.SpliceIntoTimelineData(MakeCtx(name, o),
                             [this](uint32_t r) { return GetStr(r); });
  }
  void Snapshot(StagedPackedTrack& t, absl::string_view name,
                const CommitOpts& o = {}) {
    t.SnapshotIntoTimelineData(MakeCtx(name, o),
                               [this](uint32_t r) { return GetStr(r); });
  }
  void SpliceGrouped(StagedPackedTrack& t, absl::string_view name,
                     RowPagePool* pool = nullptr) {
    Splice(t, name,
           {.group = AddGroup(name, 0, t.pid(), t.tid()), .page_pool = pool});
  }
};

void SpliceSingle(StagedTrackTestHarness& h, absl::string_view name,
                  int start_level, uint64_t ts_ps,
                  absl::Span<const ModuleInterval> mod_iv = {},
                  absl::Span<const ModuleInterval> op_iv = {},
                  uint32_t default_mod = 0) {
  StagedPackedTrack track(1, 1);
  PushComplete(track, ts_ps, 100ULL);
  h.Splice(track, name,
           {.start_level = start_level,
            .mod_iv = mod_iv,
            .op_iv = op_iv,
            .default_mod = default_mod});
}

std::vector<absl::string_view> EntryNames(const FlameChartTimelineData& data,
                                          const Group& grp, size_t begin,
                                          size_t count) {
  std::vector<absl::string_view> out;
  for (size_t i = 0; i < count; ++i) {
    out.push_back(data.GetEntryName(grp, begin + i));
  }
  return out;
}

TEST(StagedPackedTrackTest, BuildDisjointModuleSegmentsAndHloRuleCoalescing) {
  EXPECT_THAT(BuildDisjointModuleSegments({}), IsEmpty());
  const std::vector<ModuleInterval> segs = BuildDisjointModuleSegments({
      {.start = 10.0, .end = 10.0, .module_index = 9},
      {.start = 100.0, .end = 100.0, .module_index = 9},
      {.start = 200.0, .end = 150.0, .module_index = 8},
      {.start = 100.0, .end = 500.0, .module_index = 2},
      {.start = 50.0, .end = 250.0, .module_index = 1},
      {.start = 200.0, .end = 250.0, .module_index = 7},
      {.start = 200.0, .end = 300.0, .module_index = 3},
      {.start = 500.0, .end = 700.0, .module_index = 4},
  });
  EXPECT_THAT(segs,
              ElementsAre(AllOf(Field(&ModuleInterval::start, DoubleEq(50.0)),
                                Field(&ModuleInterval::end, DoubleEq(250.0)),
                                Field(&ModuleInterval::module_index, Eq(1u))),
                          AllOf(Field(&ModuleInterval::start, DoubleEq(250.0)),
                                Field(&ModuleInterval::end, DoubleEq(500.0)),
                                Field(&ModuleInterval::module_index, Eq(2u))),
                          AllOf(Field(&ModuleInterval::start, DoubleEq(500.0)),
                                Field(&ModuleInterval::end, DoubleEq(700.0)),
                                Field(&ModuleInterval::module_index, Eq(4u)))));

  const std::vector<ModuleInterval> seg_diff = {
      {.start = 50.0, .end = 250.0, .module_index = 9},
      {.start = 250.0, .end = 500.0, .module_index = 2},
      {.start = 500.0, .end = 700.0, .module_index = 4},
  };
  const std::vector<ModuleInterval> op_iv = {
      {.start = 0.0, .end = 10.0, .module_index = 1}};

  StagedTrackTestHarness h;
  SpliceSingle(h, "Other", 0, 100, segs);
  EXPECT_THAT(h.data.hlo_track_rules, IsEmpty());
  SpliceSingle(h, kDataMotionLayersUtilization, 1, 200, segs);
  SpliceSingle(h, kComputeUtilization, 2, 300, segs);
  ASSERT_THAT(h.data.hlo_track_rules, SizeIs(1));
  EXPECT_EQ(h.data.hlo_track_rules[0].begin_entry, 1u);
  EXPECT_EQ(h.data.hlo_track_rules[0].end_entry, 3u);
  EXPECT_THAT(h.data.hlo_module_intervals, SizeIs(1));

  SpliceSingle(h, kDataMotionLayersUtilization, 3, 400, segs, {}, 1);
  SpliceSingle(h, kDataMotionLayersUtilization, 4, 500, seg_diff, {}, 1);
  SpliceSingle(h, kXlaOps, 5, 600, seg_diff, {}, 1);
  SpliceSingle(h, kXlaOps, 6, 700, {}, {}, 1);
  SpliceSingle(h, "Source code", 7, 800, seg_diff, op_iv, 1);
  SpliceSingle(h, "Source code", 8, 900, seg_diff, {}, 1);
  SpliceSingle(h, "PlainGap", 9, 950);
  SpliceSingle(h, "Source code", 10, 960, {}, op_iv, 0);
  SpliceSingle(h, "PlainDefault", 11, 970, {}, {}, 2);
  EXPECT_THAT(h.data.hlo_track_rules, SizeIs(9));
  EXPECT_THAT(h.data.hlo_module_intervals, SizeIs(2));
  EXPECT_THAT(h.data.hlo_op_intervals, SizeIs(1));
}

TEST(StagedPackedTrackTest, RowMinTreePlacementRebuildAndLevelStats) {
  // 18 overlapping spans activate the min-segment tree (>8) and double 16->32.
  StagedPackedTrack deep(1, 1);
  for (uint64_t i = 0; i < 18; ++i) PushComplete(deep, 100 + i, 1000 + i * 49);
  for (const std::pair<uint64_t, uint64_t> ev : {std::pair{1100ULL, 900ULL},
                                                 {1150ULL, 900ULL},
                                                 {1200ULL, 850ULL},
                                                 {1250ULL, 800ULL},
                                                 {1260ULL, 700ULL},
                                                 {1400ULL, 650ULL},
                                                 {1400ULL, 500ULL},
                                                 {1400ULL, 550ULL},
                                                 {1450ULL, 550ULL},
                                                 {1550ULL, 500ULL},
                                                 {1550ULL, 400ULL},
                                                 {1600ULL, 400ULL}}) {
    PushComplete(deep, ev.first, ev.second);
  }
  StagedTrackTestHarness deep_h;
  deep_h.SpliceGrouped(deep, "Deep");
  EXPECT_EQ(deep_h.max_level, 18);
  ASSERT_EQ(deep_h.data.total_events(), 30u);
  EXPECT_THAT(deep_h.data.level_offsets,
              ElementsAre(0u, 2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u, 18u, 20u, 22u,
                          23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u));
  EXPECT_TRUE(deep_h.data.level_stats[0].non_overlapping);

  // Linear reuse, min-tree right<left rebuild, odd-row propagation, all-busy.
  StagedPackedTrack lin(1, 50);
  for (const std::pair<uint64_t, uint64_t> ev :
       {std::pair{0ULL, 100ULL}, {100ULL, 100ULL}, {150ULL, 100ULL}}) {
    PushComplete(lin, ev.first, ev.second);
  }
  StagedTrackTestHarness lin_h;
  lin_h.SpliceGrouped(lin, "Lin");
  EXPECT_THAT(lin_h.data.level_offsets, ElementsAre(0u, 2u, 3u));

  StagedPackedTrack reb(1, 51);
  for (uint64_t i = 0; i < 10; ++i) PushComplete(reb, 100 + i, 1850 - i * 51);
  PushComplete(reb, 1550, 7450);
  PushComplete(reb, 1550, 7450);
  for (uint64_t j = 0; j < 6; ++j) PushComplete(reb, 1551 + j, 7459 + j * 9);
  for (uint64_t j = 0; j < 3; ++j) PushComplete(reb, 1557 + j, 943 - j * 101);
  for (uint64_t k = 0; k < 8; ++k) PushComplete(reb, 2000, 7600 + k * 10);
  PushComplete(reb, 2300, 7500);
  StagedTrackTestHarness reb_h;
  reb_h.SpliceGrouped(reb, "Reb");
  EXPECT_EQ(reb_h.max_level, 18);
  EXPECT_EQ(reb_h.data.level_offsets[9] - reb_h.data.level_offsets[8], 2u);
  EXPECT_EQ(reb_h.data.level_offsets[19] - reb_h.data.level_offsets[18], 2u);

  StagedPackedTrack odd(1, 52);
  for (uint64_t i = 0; i < 9; ++i) {
    PushComplete(odd, 100 + i, ((i == 7) ? 1500 : 2000) - (100 + i));
  }
  PushComplete(odd, 1500, 600);
  StagedTrackTestHarness om_h;
  om_h.SpliceGrouped(odd, "Odd");
  EXPECT_EQ(om_h.max_level, 8);
  EXPECT_EQ(om_h.data.level_offsets[8] - om_h.data.level_offsets[7], 2u);

  StagedPackedTrack busy(1, 53);
  for (uint64_t i = 0; i < 10; ++i) PushComplete(busy, 100 + i, 2000 - i * 10);
  PushComplete(busy, 150, 1945);
  PushComplete(busy, 160, 1936);
  StagedTrackTestHarness busy_h;
  busy_h.SpliceGrouped(busy, "Busy");
  EXPECT_EQ(busy_h.max_level, 11);

  // Splicing onto the same level merges level_stats & non_overlapping.
  StagedTrackTestHarness ov_h;
  SpliceSingle(ov_h, "T1", 0, 100);
  EXPECT_TRUE(ov_h.data.level_stats[0].non_overlapping);
  {
    StagedPackedTrack t(1, 2);
    PushComplete(t, 200, 150);
    ov_h.Splice(t, "T2");
    EXPECT_TRUE(ov_h.data.level_stats[0].non_overlapping);
  }
  for (const std::pair<uint64_t, uint64_t> ev :
       {std::pair{50ULL, 200ULL}, {900ULL, 100ULL}}) {
    StagedPackedTrack t(1, 2);
    PushComplete(t, ev.first, ev.second);
    ov_h.Splice(t, "T");
  }
  EXPECT_FALSE(ov_h.data.level_stats[0].non_overlapping);
  EXPECT_EQ(ov_h.data.level_stats[0].count, 4u);
  EXPECT_EQ(ov_h.data.level_stats[0].min_start_ps, 50ULL);
  EXPECT_EQ(ov_h.data.level_stats[0].max_end_ps, 1000ULL);
  EXPECT_EQ(ov_h.data.level_stats[0].max_dur_ps, 200ULL);
}

TEST(StagedPackedTrackTest, RowPagePoolBinsCapsAndRowBufferOperations) {
  RowPagePool pool;
  for (uint32_t cap : {64u, 256u, 1024u, 4096u, 16384u}) {
    const size_t bytes =
        static_cast<size_t>(cap) * RowBuffer::Page::kBytesPerEvent;
    pool.Release(pool.Acquire(cap), cap);
    EXPECT_EQ(pool.PooledBytes(), bytes);
    std::unique_ptr<uint8_t[]> reused = pool.Acquire(cap);
    EXPECT_EQ(pool.PooledBytes(), 0u);
    pool.Release(std::move(reused), cap);
    EXPECT_EQ(pool.PooledBytes(), bytes);
    pool.Clear();
  }
  pool.Release(pool.Acquire(128), 128);
  pool.Release(nullptr, 64);
  EXPECT_EQ(pool.PooledBytes(), 0u);
  pool.Release(pool.Acquire(64), 0);
  EXPECT_EQ(pool.PooledBytes(), 0u);

  std::vector<std::unique_ptr<uint8_t[]>> slabs;
  for (int i = 0; i < 21; ++i) slabs.push_back(pool.Acquire(16384));
  for (std::unique_ptr<uint8_t[]>& s : slabs) pool.Release(std::move(s), 16384);
  constexpr size_t k20Large = 20u * 16384u * RowBuffer::Page::kBytesPerEvent;
  EXPECT_EQ(pool.PooledBytes(), k20Large);
  std::vector<std::unique_ptr<uint8_t[]>> slabs4k;
  for (int i = 0; i < 6; ++i) slabs4k.push_back(pool.Acquire(4096));
  for (std::unique_ptr<uint8_t[]>& s : slabs4k) {
    pool.Release(std::move(s), 4096);
  }
  EXPECT_EQ(pool.PooledBytes(),
            k20Large + 5u * 4096u * RowBuffer::Page::kBytesPerEvent);
  EXPECT_LE(pool.PooledBytes(), RowPagePool::kMaxPooledBytes);

  EXPECT_EQ(pool.NextTrackEpoch(), 1u);
  EXPECT_EQ(pool.NextTrackEpoch(), 2u);
  pool.EnsureNameEpochCapacity(16);
  pool.EnsureNameEpochCapacity(8);
  EXPECT_GE(pool.seen_epoch().size(), 16u);
  pool.Clear();
  EXPECT_EQ(pool.PooledBytes(), 0u);
  EXPECT_EQ(pool.NameEpochCapacity(), 0u);
  EXPECT_THAT(pool.global_to_local(), IsEmpty());
  EXPECT_EQ(pool.current_epoch(), 0u);
  EXPECT_NE(pool.Acquire(16384), nullptr);

  RowBuffer row;
  row.CompactTailPage(&pool);
  row.PushEvent(5000, 10, 1, 0, NameWidth::kNarrow16, 5000, &pool);
  row.PushEvent(5000, 15, 1, 0, NameWidth::kNarrow16, 5000, &pool);
  EXPECT_THAT(row.pages, SizeIs(1));
  row.PushEvent(1000, 20, 0, 0, NameWidth::kNarrow16, 5000, &pool);
  row.PushEvent(1000 + PackedUint48Column::kEscapeSentinel,
                EscapeCodedPsColumn::kEscapeSentinel, 0, 0,
                NameWidth::kNarrow16, 5000, &pool);
  EXPECT_THAT(row.pages, SizeIs(2));
  EXPECT_THAT(row.start_overflow, SizeIs(1));
  EXPECT_THAT(row.dur_overflow, SizeIs(1));
  row.PromoteToWide({7u});
  row.PromoteToWide({7u});
  row.CompactTailPage(&pool);
  EXPECT_EQ(pool.PooledBytes(), 256u * RowBuffer::Page::kBytesPerEvent);
  EXPECT_EQ(row.pages.back().capacity, 2u);
  row.CompactTailPage(&pool);
  EXPECT_EQ(row.pages[0].wide_names[0], 0u);
  EXPECT_EQ(row.pages[1].wide_names[0], 7u);
  row.ReleasePages(&pool);
  EXPECT_EQ(pool.PooledBytes(), (256u + 64u) * RowBuffer::Page::kBytesPerEvent);
  EXPECT_THAT(row.pages, IsEmpty());
  EXPECT_THAT(row.start_overflow, IsEmpty());
  EXPECT_THAT(row.dur_overflow, IsEmpty());
  EXPECT_EQ(row.total_count, 0u);
  EXPECT_EQ(row.next_page_capacity, 64u);
  EXPECT_EQ(row.min_start_ps, std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(row.max_end_ps, 0u);
  EXPECT_EQ(row.max_dur_ps, 0u);

  pool.Clear();
  RowBuffer full_row;
  for (uint64_t i = 0; i < 64; ++i) {
    full_row.PushEvent(i * 10, 5, 0, 0, NameWidth::kNarrow16, 0, &pool);
  }
  full_row.CompactTailPage(&pool);
  EXPECT_EQ(pool.PooledBytes(), 0u);
  full_row.PromoteToWide({7u});
  EXPECT_EQ(full_row.pages[0].wide_names[63], 7u);
  full_row.ReleasePages(&pool);
  EXPECT_EQ(pool.PooledBytes(), 64u * RowBuffer::Page::kBytesPerEvent);

  RowBuffer wide_row;
  wide_row.PushEvent(100, 50, 0, 77u, NameWidth::kWide32, 0);
  ASSERT_THAT(wide_row.pages, SizeIs(1));
  EXPECT_EQ(wide_row.pages[0].wide_names[0], 77u);
  wide_row.ReleasePages();
}

TEST(StagedPackedTrackTest, CachedThreadTrackAndEndpointAccessors) {
  TraceEvent raw;
  raw.pid = 7;
  raw.tid = 8;
  raw.ts = 12.5;
  raw.category = Ctx::kTpuLaunch;
  EXPECT_EQ(GetEndpointPid(&raw), 7u);
  EXPECT_EQ(GetEndpointTid(&raw), 8u);
  EXPECT_THAT(GetEndpointTs(&raw), DoubleEq(12.5));
  EXPECT_EQ(GetEndpointCategory(&raw), Ctx::kTpuLaunch);

  const FlowEndpoint ep{.pid = 3,
                        .tid = 4,
                        .ts = 5.5,
                        .event_index = 2,
                        .category = Ctx::kGeneric};
  EXPECT_EQ(GetEndpointPid(ep), 3u);
  EXPECT_EQ(GetEndpointTid(ep), 4u);
  EXPECT_THAT(GetEndpointTs(ep), DoubleEq(5.5));
  EXPECT_EQ(GetEndpointCategory(ep), Ctx::kGeneric);

  CachedThreadTrack cached;
  EXPECT_TRUE(cached.empty());
  cached.tid = 42;
  EXPECT_EQ(cached.tid_at(0), 42u);
  cached.entries.packed_start_ps_.PushBack(10);
  EXPECT_FALSE(cached.empty());
  EXPECT_EQ(cached.size(), 1u);
  cached.entry_tids = {99u};
  EXPECT_EQ(cached.tid_at(0), 99u);
}

TEST(StagedPackedTrackTest, FlatFlowEndpointMapSingleMultiPageAndBinarySearch) {
  FlatFlowEndpointMap map;
  EXPECT_EQ(map.CountMultiEndpointGroups().segments, 0u);
  EXPECT_EQ(map.CountMultiEndpointGroups().multi_endpoint_groups, 0u);
  EXPECT_THAT(map.FindEndpoints(1), IsEmpty());

  std::vector<uint64_t> visited_ids;
  size_t visited_total = 0;
  bool filter_multi = false;
  const auto visit_group = [&](uint64_t fid,
                               const FlatFlowEndpointMap::GroupView& view) {
    EXPECT_FALSE(view.empty());
    EXPECT_GT(view.size(), 0u);
    EXPECT_GE(view[0].pid, 1u);
    ++visited_total;
    if (!filter_multi) {
      visited_ids.push_back(fid);
      return;
    }
    if (view.size() < 2) return;
    visited_ids.push_back(fid);
    if (fid == 100) {
      EXPECT_EQ(view.size(), 3u);
      if (view.size() == 3u) {
        EXPECT_THAT(view[0].ts, DoubleEq(15.0));
        EXPECT_THAT(view[1].ts, DoubleEq(25.0));
        EXPECT_THAT(view[2].ts, DoubleEq(30.0));
      }
    } else if (fid == 77 || fid == 88) {
      EXPECT_EQ(view.size(), 2u);
      if (view.size() == 2u) {
        EXPECT_THAT(view[0].ts, DoubleEq(fid == 77 ? 5.0 : 7.0));
        EXPECT_THAT(view[1].ts, DoubleEq(fid == 77 ? 6.0 : 8.0));
      }
    }
  };
  map.ForEachGroup(visit_group);
  EXPECT_EQ(visited_total, 0u);

  AppendFlow(map, 10, 5.0, 0, 2, 1);
  AppendFlow(map, 10, 5.0, 0, 1, 2);
  AppendFlow(map, 10, 6.0, 0, 1, 1);
  AppendFlow(map, 10, 5.0, 2, 1, 1);
  AppendFlow(map, 10, 5.0, 1, 1, 1, Ctx::kTpuLaunch);
  AppendFlow(map, 10, 5.0, 1, 1, 1, Ctx::kGpuLaunch);
  AppendFlow(map, 20, 1.0, 0);
  AppendFlow(map, 30, 2.0, 0);
  AppendFlow(map, 30, 3.0, 1);
  map.SortForFinalize();
  const FlatFlowEndpointMap::GroupCounts sc = map.CountMultiEndpointGroups();
  EXPECT_EQ(sc.multi_endpoint_groups, 2u);
  EXPECT_EQ(sc.segments, 6u);
  map.ForEachGroup(visit_group);
  EXPECT_THAT(visited_ids, ElementsAre(10u, 20u, 30u));

  const std::vector<FlowEndpoint> f10 = map.FindEndpoints(10);
  ASSERT_THAT(f10, SizeIs(6));
  EXPECT_EQ(f10[0].category, Ctx::kTpuLaunch);
  EXPECT_EQ(f10[1].category, Ctx::kGpuLaunch);
  EXPECT_EQ(f10[2].event_index, 2u);
  EXPECT_EQ(f10[3].tid, 2u);
  EXPECT_EQ(f10[4].pid, 2u);
  EXPECT_THAT(f10[5].ts, DoubleEq(6.0));
  EXPECT_THAT(map.FindEndpoints(20), SizeIs(1));
  EXPECT_THAT(map.FindEndpoints(0), IsEmpty());
  EXPECT_THAT(map.FindEndpoints(15), IsEmpty());
  EXPECT_THAT(map.FindEndpoints(999), IsEmpty());

  // Append and clear() reset sorted state.
  AppendFlow(map, 10, 1.0, 0);
  ASSERT_THAT(map.FindEndpoints(10), SizeIs(7));
  EXPECT_THAT(map.FindEndpoints(10).back().ts, DoubleEq(1.0));
  map.SortForFinalize();
  map.clear();
  EXPECT_TRUE(map.empty());
  AppendFlow(map, 1, 20.0, 0);
  AppendFlow(map, 1, 10.0, 1);
  EXPECT_THAT(map.FindEndpoints(1),
              ElementsAre(Field(&FlowEndpoint::ts, DoubleEq(20.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(10.0))));
  map.clear();

  // 3-page map (>32,768 records) with cross-page runs for flows 77 & 88.
  constexpr size_t kPageSize = 1u << 14;
  AppendFlow(map, 100, 30.0, 3);
  AppendFlow(map, 50, 10.0, 1);
  AppendFlow(map, 50, 20.0, 2);
  for (size_t i = 3; i < kPageSize - 1; ++i) AppendFlow(map, 10000 + i, 1.0);
  AppendFlow(map, 77, 5.0, 0);
  AppendFlow(map, 77, 6.0, 1);
  AppendFlow(map, 100, 15.0, 1);
  AppendFlow(map, 50, 10.0, 0);
  for (size_t i = 3; i < kPageSize - 1; ++i) AppendFlow(map, 50000 + i, 1.0);
  AppendFlow(map, 88, 7.0, 0);
  AppendFlow(map, 88, 8.0, 1);
  AppendFlow(map, 100, 25.0, 2);
  AppendFlow(map, 5, 2.0, 1);
  AppendFlow(map, 5, 1.0, 0);
  AppendFlow(map, 1, 1.0, 0);
  ASSERT_EQ(map.records().num_pages(), 3u);

  const FlatFlowEndpointMap::GroupCounts uc = map.CountMultiEndpointGroups();
  EXPECT_EQ(uc.multi_endpoint_groups, 4u);
  EXPECT_EQ(uc.segments, 4u);
  visited_total = 0;
  visited_ids.clear();
  filter_multi = true;
  map.ForEachGroup(visit_group);
  EXPECT_GT(visited_total, 0u);
  EXPECT_THAT(visited_ids, ElementsAre(50u, 77u, 88u, 5u));
  EXPECT_THAT(map.FindEndpoints(100),
              ElementsAre(Field(&FlowEndpoint::ts, DoubleEq(30.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(15.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(25.0))));

  map.SortForFinalize();
  const FlatFlowEndpointMap::GroupCounts mc = map.CountMultiEndpointGroups();
  EXPECT_EQ(mc.multi_endpoint_groups, 5u);
  EXPECT_EQ(mc.segments, 7u);
  visited_ids.clear();
  map.ForEachGroup(visit_group);
  EXPECT_THAT(visited_ids, ElementsAre(5u, 50u, 77u, 88u, 100u));
  EXPECT_THAT(map.FindEndpoints(100),
              ElementsAre(Field(&FlowEndpoint::ts, DoubleEq(15.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(25.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(30.0))));
  EXPECT_THAT(map.FindEndpoints(999999), IsEmpty());

  map.release();
  EXPECT_TRUE(map.empty());
  AppendFlow(map, 1, 20.0, 0);
  AppendFlow(map, 1, 10.0, 1);
  EXPECT_THAT(map.FindEndpoints(1),
              ElementsAre(Field(&FlowEndpoint::ts, DoubleEq(20.0)),
                          Field(&FlowEndpoint::ts, DoubleEq(10.0))));
  map.release();
}

TEST(StagedPackedTrackTest, TableInternerInitPoolReallocAndMove) {
  static_assert(!std::is_copy_constructible_v<TableInterner>);
  static_assert(std::is_move_constructible_v<TableInterner>);

  TableInterner interner;
  interner.SetInitialPool({});
  EXPECT_THAT(interner.pool(), ElementsAre(""));
  interner.SetInitialPool({"", "init_a"});
  EXPECT_EQ(interner.Intern(""), 0u);
  EXPECT_EQ(interner.Intern("init_a"), 1u);
  interner.SetInitialPool({"", "fresh_x", "fresh_y"});
  EXPECT_EQ(interner.Intern("fresh_y"), 2u);
  EXPECT_EQ(interner.Intern("init_a"), 3u);

  TableInterner realloc_int;
  std::vector<uint32_t> indices;
  for (int i = 0; i < 128; ++i) {
    indices.push_back(realloc_int.Intern(absl::StrCat("u_", i)));
  }
  ASSERT_EQ(realloc_int.pool().size(), 129u);
  std::vector<std::vector<std::string>> churn(
      16, std::vector<std::string>(128, "xxxxxxxxxxxx"));
  EXPECT_EQ(churn.size(), 16u);
  for (int i = 0; i < 128; ++i) {
    EXPECT_EQ(realloc_int.Intern(absl::StrCat("u_", i)), indices[i]);
  }
  EXPECT_EQ(realloc_int.pool().size(), 129u);

  TableInterner moved(std::move(interner));
  EXPECT_EQ(moved.Intern("fresh_y"), 2u);
  const uint32_t gamma = moved.Intern("gamma");
  EXPECT_EQ(moved.Intern("gamma"), gamma);
  const std::vector<std::string> taken = moved.TakePool();
  EXPECT_EQ(taken.size(), 5u);
  EXPECT_THAT(moved.pool(), ElementsAre(""));
  EXPECT_EQ(moved.Intern(""), 0u);
  EXPECT_EQ(moved.Intern("gamma"), 1u);
  EXPECT_EQ(moved.Intern(""), 0u);
}

TEST(StagedPackedTrackTest, SplitSpanOverflowPinningSelfTimeAndClamp) {
  RowPagePool page_pool;
  constexpr uint64_t kOrigin = 1000000ULL;
  constexpr uint64_t kPromotedDur = 5000000000ULL;
  constexpr uint64_t kInitOvDur = 4500000000ULL;
  constexpr uint64_t kFinalOvDur = 6500000000ULL;

  StagedPackedTrack track(1, 7);
  PushBegin(track, 1000000000ULL, 500000000ULL, 1, kOrigin, &page_pool);
  PushBegin(track, 1000000000ULL, 500000000ULL, 1, kOrigin, &page_pool);
  PushBegin(track, 1000000000ULL, 1500000000ULL, 1, kOrigin, &page_pool);
  PushEnd(track, 1000000000ULL, kPromotedDur, 1, kOrigin, &page_pool);
  PushBegin(track, 7000000000ULL, kInitOvDur, 2, kOrigin, &page_pool);
  PushEnd(track, 7000000000ULL, kFinalOvDur, 2, kOrigin, &page_pool);
  PushComplete(track, 14000000000ULL, 250000000ULL, 3, kOrigin, &page_pool);
  track.Seal(kOrigin, &page_pool);
  EXPECT_EQ(page_pool.PooledBytes(), 64u * RowBuffer::Page::kBytesPerEvent);
  track.Seal(kOrigin, &page_pool);

  StagedTrackTestHarness h({"", "promote", "overflow", "after"}, kOrigin);
  h.SpliceGrouped(track, "T7", &page_pool);
  ASSERT_EQ(h.data.total_events(), 3u);
  EXPECT_EQ(h.data.EntryTotalPs(0), kPromotedDur);
  EXPECT_EQ(h.data.EntryTotalPs(1), kFinalOvDur);
  EXPECT_EQ(h.data.EntryTotalPs(2), 250000000ULL);
  EXPECT_EQ(h.data.level_stats[0].max_dur_ps, kFinalOvDur);
  EXPECT_EQ(h.data.level_stats[0].max_end_ps, 14250000000ULL);

  // Shorter close keeps extended duration; exact kEscapeSentinel boundary.
  StagedPackedTrack ext(1, 8);
  PushBegin(ext, 100, 10, 1);
  EXPECT_EQ(ext.min_start_ps(), 100ULL);
  PushBegin(ext, 100, 40, 1);
  EXPECT_EQ(ext.max_end_ps(), 140ULL);
  PushEnd(ext, 100, 30, 1);
  PushBegin(ext, 200, 10, 2);
  PushEnd(ext, 200, EscapeCodedPsColumn::kEscapeSentinel, 2);
  StagedTrackTestHarness ext_h({"", "ext", "esc"});
  ext_h.SpliceGrouped(ext, "T8");
  EXPECT_EQ(ext_h.data.EntryTotalPs(0), 40ULL);
  EXPECT_EQ(ext_h.data.EntryTotalPs(1), EscapeCodedPsColumn::kEscapeSentinel);
  EXPECT_EQ(ext_h.data.level_stats[0].max_end_ps,
            200ULL + EscapeCodedPsColumn::kEscapeSentinel);

  // Open-span row pinning in both linear (<=8) and min-tree (>8).
  for (int base_rows : {6, 9}) {
    StagedPackedTrack pin(1, base_rows);
    for (int i = 0; i < base_rows; ++i) PushComplete(pin, 100, 1000, 1);
    PushBegin(pin, 100, 100, 2);
    PushComplete(pin, 250, 50, 1);
    PushEnd(pin, 100, 300, 2);
    PushComplete(pin, 300, 110, 1);
    PushComplete(pin, 400, 50, 1);
    StagedTrackTestHarness ph({"", "op", "open"});
    ph.SpliceGrouped(pin, "Pin");
    ASSERT_EQ(ph.max_level, base_rows + 1);
    const size_t open_idx = ph.data.level_offsets[base_rows];
    EXPECT_THAT(ph.data.GetEntrySelfTime(open_idx), DoubleEq(250e-6));
    EXPECT_EQ(ph.data.level_offsets[base_rows + 1] - open_idx, 2u);
    EXPECT_EQ(ph.data.EntryStartPs(open_idx + 1), 400ULL);
    EXPECT_EQ(ph.data.level_offsets[base_rows + 2] -
                  ph.data.level_offsets[base_rows + 1],
              2u);
  }

  // Nested split spans + unclosed Begin snapshot self-times at base > 0.
  StagedPackedTrack nested(1, 10);
  PushBegin(nested, 1000000000ULL, 500000000ULL, 1);
  PushBegin(nested, 1100000000ULL, 300000000ULL, 2);
  PushComplete(nested, 1150000000ULL, 100000000ULL, 3);
  PushEnd(nested, 1100000000ULL, 700000000ULL, 2);
  PushComplete(nested, 1600000000ULL, 150000000ULL, 4);
  PushEnd(nested, 1000000000ULL, 1500000000ULL, 1);
  PushComplete(nested, 2600000000ULL, 200000000ULL, 5);
  StagedTrackTestHarness nh({"", "o", "i", "l1", "l2", "p"});
  nh.SpliceGrouped(nested, "T10");
  ASSERT_EQ(nh.data.total_events(), 5u);
  EXPECT_THAT(nh.data.GetEntrySelfTime(0), DoubleEq(800.0));
  EXPECT_THAT(nh.data.GetEntrySelfTime(2), DoubleEq(450.0));

  StagedPackedTrack unclosed(1, 11);
  PushComplete(unclosed, 0, 50000000ULL, 1);
  PushComplete(unclosed, 10000000ULL, 20000000ULL, 2);
  PushBegin(unclosed, 100000000ULL, 300000000ULL, 1);
  PushComplete(unclosed, 110000000ULL, 100000000ULL, 2);
  PushBegin(unclosed, 220000000ULL, 30000000ULL, 2);
  StagedTrackTestHarness upos({"", "unclosed", "child"});
  SpliceSingle(upos, "P0", 0, 10);
  SpliceSingle(upos, "P1", 1, 20);
  upos.Snapshot(unclosed, "T11",
                {.start_level = 2, .group = upos.AddGroup("T11", 2)});
  EXPECT_EQ(upos.data.sparse_self_times.size(), 2u);
  EXPECT_THAT(upos.data.GetEntrySelfTime(2), DoubleEq(30.0));
  EXPECT_THAT(upos.data.GetEntrySelfTime(3), DoubleEq(170.0));
  EXPECT_THAT(upos.data.GetEntrySelfTime(6), DoubleEq(30.0));
  PushEnd(unclosed, 220000000ULL, 250000000ULL, 2);
  StagedTrackTestHarness uzero({"", "unclosed", "child"});
  uzero.Snapshot(unclosed, "T11", {.group = uzero.AddGroup("T11", 0)});
  EXPECT_THAT(uzero.data.GetEntrySelfTime(1), DoubleEq(0.0));
  unclosed.Seal(0ULL);
  // The span still open at Seal() is dropped.
  EXPECT_EQ(unclosed.total_events(), 4u);
  EXPECT_EQ(unclosed.removed_spans(), 1u);

  // Name mismatch, 0-delta child close, UINT64_MAX pop + std::max row clamp.
  StagedPackedTrack mm(1, 2);
  PushBegin(mm, 100, 500, 1);
  PushBegin(mm, 200, 100, 2);
  PushEnd(mm, 100, 50, 3);
  PushEnd(mm, 100, 60, 2);
  PushEnd(mm, 200, 100, 2);
  mm.Seal(0ULL);
  // The span opened at 100 never closes, so Seal() drops it.
  EXPECT_EQ(mm.total_events(), 3u);

  StagedPackedTrack max_t(1, 3);
  PushComplete(max_t, 100, 1000, 1);
  PushBegin(max_t, 150, 50, 2);
  PushComplete(max_t, std::numeric_limits<uint64_t>::max(), 0, 3);
  TrackEvent extend_row1[] = {{.ts_ps = 200, .dur_ps = 200, .name_index = 1}};
  max_t.PackEvents(extend_row1, EventOrder::kPreSorted, 0ULL);
  PushEnd(max_t, 150, 80, 2);
  PushComplete(max_t, 250, 200, 1);
  max_t.Seal(0ULL);
  StagedTrackTestHarness max_h({"", "op", "span", "cap"});
  max_h.SpliceGrouped(max_t, "MaxClamp");
  ASSERT_EQ(max_h.data.total_events(), 5u);
  ASSERT_EQ(max_h.max_level, 2);
  EXPECT_EQ(max_h.data.level_offsets[3] - max_h.data.level_offsets[2], 1u);
  EXPECT_EQ(max_h.data.EntryStartPs(max_h.data.level_offsets[2]), 250ULL);
}

TEST(StagedPackedTrackTest, CancelledAndUnclosedSplitSpansAreRemoved) {
  // A cancel matching no open span is ignored.
  StagedPackedTrack lone(1, 1);
  PushCancel(lone, 100, 50, 1);
  EXPECT_EQ(lone.total_events(), 0u);
  lone.Seal(0ULL);
  EXPECT_EQ(lone.total_events(), 0u);
  EXPECT_EQ(lone.removed_spans(), 0u);

  // A cancelled span is hidden right away and removed on Seal(): its parent
  // gets its self time back, and the event it enclosed moves up.
  StagedPackedTrack nested(1, 2);
  PushComplete(nested, 0, 1000, 1);
  PushBegin(nested, 100, 200, 2);
  PushComplete(nested, 150, 100, 3);
  PushBegin(nested, 100, 250, 2);
  PushCancel(nested, 100, 250, 2);
  // A piece after the cancel no longer matches the removed span.
  PushCancel(nested, 100, 250, 2);
  PushComplete(nested, 400, 100, 4);
  EXPECT_EQ(nested.removed_spans(), 1u);
  StagedTrackTestHarness snap({"", "parent", "cancelled", "child", "after"});
  snap.Snapshot(nested, "N", {.group = snap.AddGroup("N")});
  // A snapshot skips the cancelled span directly without repacking later rows,
  // while Seal() lifts `child` up to row 1.
  ASSERT_EQ(snap.data.total_events(), 3u);
  ASSERT_EQ(snap.max_level, 2);
  EXPECT_EQ(snap.data.GetEntryName(0), "parent");
  EXPECT_THAT(snap.data.GetEntrySelfTime(0), DoubleEq(800e-6));
  EXPECT_EQ(snap.data.GetEntryName(1), "after");
  EXPECT_EQ(snap.data.GetEntryName(2), "child");

  nested.Seal(0ULL);
  EXPECT_EQ(nested.total_events(), 3u);
  StagedTrackTestHarness spl({"", "parent", "cancelled", "child", "after"});
  spl.SpliceGrouped(nested, "N");
  ASSERT_EQ(spl.data.total_events(), 3u);
  ASSERT_EQ(spl.max_level, 1);
  EXPECT_EQ(spl.data.GetEntryName(0), "parent");
  EXPECT_THAT(spl.data.GetEntrySelfTime(0), DoubleEq(800e-6));
  EXPECT_EQ(spl.data.GetEntryName(1), "child");
  EXPECT_EQ(spl.data.GetEntryName(2), "after");

  // Cancelling a span with an overflowing duration keeps later overflowing
  // durations in the same row aligned.
  constexpr uint64_t kOvDur = 5000000000ULL;
  constexpr uint64_t kNextOvDur = 6000000000ULL;
  StagedPackedTrack ov(1, 3);
  PushBegin(ov, 1000, kOvDur, 1);
  PushCancel(ov, 1000, kOvDur, 1);
  PushComplete(ov, 2000, kNextOvDur, 2);
  StagedTrackTestHarness ov_snap({"", "cancelled", "next"});
  ov_snap.Snapshot(ov, "O", {.group = ov_snap.AddGroup("O")});
  ASSERT_EQ(ov_snap.data.total_events(), 1u);
  EXPECT_EQ(ov_snap.data.EntryStartPs(0), 2000u);
  EXPECT_EQ(ov_snap.data.EntryTotalPs(0), kNextOvDur);
  StagedTrackTestHarness ov_spl({"", "cancelled", "next"});
  ov_spl.SpliceGrouped(ov, "O");
  ASSERT_EQ(ov_spl.data.total_events(), 1u);
  EXPECT_EQ(ov_spl.data.EntryStartPs(0), 2000u);
  EXPECT_EQ(ov_spl.data.EntryTotalPs(0), kNextOvDur);

  // Split spans spilled out of order are removed too, whether cancelled or
  // still open at Seal(), while a closed one is kept.
  StagedPackedTrack spilled(1, 4);
  PushComplete(spilled, 500, 100, 1);
  PushBegin(spilled, 100, 50, 2);
  PushBegin(spilled, 200, 50, 3);
  PushBegin(spilled, 300, 50, 4);
  EXPECT_EQ(spilled.total_events(), 4u);
  PushCancel(spilled, 100, 50, 2);
  PushEnd(spilled, 300, 80, 4);
  // Removed spans count until Seal(), which never shrinks while streaming.
  EXPECT_EQ(spilled.total_events(), 4u);
  spilled.Seal(0ULL);
  EXPECT_EQ(spilled.removed_spans(), 2u);
  StagedTrackTestHarness sp({"", "kept", "cancelled", "unclosed", "closed"});
  sp.SpliceGrouped(spilled, "S");
  ASSERT_EQ(sp.data.total_events(), 2u);
  EXPECT_EQ(sp.data.GetEntryName(0), "closed");
  EXPECT_EQ(sp.data.EntryTotalPs(0), 80u);
  EXPECT_EQ(sp.data.GetEntryName(1), "kept");

  // A begin piece spilled after a closed event with the same start and name is
  // tracked on its own: cancelling it leaves the closed event untouched.
  StagedPackedTrack same_key(1, 6);
  PushComplete(same_key, 1000, 50, 1);
  PushComplete(same_key, 100, 30, 2);
  PushBegin(same_key, 100, 40, 2);
  PushCancel(same_key, 100, 40, 2);
  same_key.Seal(0ULL);
  EXPECT_EQ(same_key.removed_spans(), 1u);
  StagedTrackTestHarness sk({"", "late", "closed"});
  sk.SpliceGrouped(same_key, "K");
  ASSERT_EQ(sk.data.total_events(), 2u);
  EXPECT_EQ(sk.data.GetEntryName(0), "closed");
  EXPECT_EQ(sk.data.EntryTotalPs(0), 30u);

  // A span still open at Seal() is dropped and its children move up.
  StagedPackedTrack open(1, 5);
  PushBegin(open, 0, 100, 1);
  PushComplete(open, 10, 20, 2);
  PushBegin(open, 40, 30, 3);
  StagedTrackTestHarness open_h({"", "open", "child", "nested_open"});
  open_h.SpliceGrouped(open, "U");
  ASSERT_EQ(open_h.data.total_events(), 1u);
  EXPECT_EQ(open_h.max_level, 0);
  EXPECT_EQ(open_h.data.GetEntryName(0), "child");
}

std::vector<absl::string_view> AllEntryNames(
    const FlameChartTimelineData& data) {
  std::vector<absl::string_view> out;
  for (size_t i = 0; i < data.total_events(); ++i) {
    out.push_back(data.GetEntryName(i));
  }
  return out;
}

TEST(StagedPackedTrackTest, SnapshotLeavesOutRemovedSpans) {
  // A cancelled span packed in order leaves no entry, row, uid or flow behind,
  // and shifts uids, flows and group ids of later events on the same row.
  StagedPackedTrack in_order(1, 1);
  PushComplete(in_order, 0, 1000, 1);
  in_order.PushStreamedEvent({.ts_ps = 100,
                              .dur_ps = 50,
                              .flow_id = 7,
                              .name_index = 2,
                              .uid = 9,
                              .flow_category = 0},
                             StreamedEventPhase::kDurationBegin, 0);
  PushCancel(in_order, 100, 50, 2);
  StagedTrackTestHarness in_h({"", "parent", "cancelled", "after"});
  in_h.Snapshot(in_order, "I", {.group = in_h.AddGroup("I")});
  EXPECT_THAT(AllEntryNames(in_h.data), ElementsAre("parent"));
  EXPECT_EQ(in_h.max_level, 0);
  EXPECT_THAT(in_h.data.level_stats, SizeIs(1));
  EXPECT_TRUE(in_h.data.non_zero_uids_by_event_index.empty());
  EXPECT_TRUE(in_h.trace_info.flow_events_by_id.empty());

  in_order.PushStreamedEvent({.ts_ps = 200,
                              .dur_ps = 60,
                              .flow_id = 8,
                              .group_id = 3,
                              .name_index = 3,
                              .uid = 11,
                              .flow_category = 0},
                             StreamedEventPhase::kComplete, 0);
  StagedTrackTestHarness shifted_h({"", "parent", "cancelled", "after"});
  shifted_h.Snapshot(in_order, "I", {.group = shifted_h.AddGroup("I")});
  EXPECT_THAT(AllEntryNames(shifted_h.data), ElementsAre("parent", "after"));
  EXPECT_EQ(shifted_h.max_level, 1);
  EXPECT_EQ(shifted_h.data.sparse_entry_group_ids.Find(1), 3);
  EXPECT_EQ(shifted_h.data.non_zero_uids_by_event_index.Find(1), 11u);
  EXPECT_EQ(shifted_h.data.flow_ids_by_event_index.at(1), 8u);
  EXPECT_THAT(shifted_h.trace_info.flow_events_by_id.FindEndpoints(7),
              IsEmpty());
  ASSERT_THAT(shifted_h.trace_info.flow_events_by_id.FindEndpoints(8),
              SizeIs(1));
  EXPECT_EQ(
      shifted_h.trace_info.flow_events_by_id.FindEndpoints(8)[0].event_index,
      1u);

  // A track whose only span was cancelled emits nothing on snapshot.
  StagedPackedTrack all_cancelled(1, 3);
  PushBegin(all_cancelled, 100, 50, 2);
  PushCancel(all_cancelled, 100, 50, 2);
  StagedTrackTestHarness empty_h({"", "parent", "cancelled"});
  empty_h.Snapshot(all_cancelled, "E", {.group = empty_h.AddGroup("E")});
  EXPECT_EQ(empty_h.data.total_events(), 0u);
  EXPECT_EQ(empty_h.bounds.min, std::numeric_limits<double>::max());

  // A cancelled span spilled out of order is left out too.
  StagedPackedTrack spilled(1, 2);
  PushComplete(spilled, 200, 10, 1);
  PushBegin(spilled, 100, 50, 2);
  PushCancel(spilled, 100, 50, 2);
  StagedTrackTestHarness sp_h({"", "kept", "cancelled"});
  sp_h.Snapshot(spilled, "S", {.group = sp_h.AddGroup("S")});
  EXPECT_THAT(AllEntryNames(sp_h.data), ElementsAre("kept"));
  EXPECT_EQ(sp_h.data.EntryStartPs(0), 200u);
  EXPECT_THAT(sp_h.bounds.min, DoubleEq(200e-6));

  // The snapshot does not change the track.
  EXPECT_EQ(spilled.total_events(), 2u);
  EXPECT_EQ(spilled.removed_spans(), 1u);
  StagedTrackTestHarness spl_h({"", "kept", "cancelled"});
  spl_h.SpliceGrouped(spilled, "S");
  EXPECT_THAT(AllEntryNames(spl_h.data), ElementsAre("kept"));
}

TEST(StagedPackedTrackTest, RemovedSpanChildrenMoveUpToEnclosingSpan) {
  StagedPackedTrack track(1, 1);
  PushComplete(track, 0, 1000, 1);
  PushComplete(track, 10, 40, 2);
  PushBegin(track, 100, 50, 3);
  PushBegin(track, 120, 30, 4);
  const std::vector<std::string> names = {"", "outer", "closed", "removed",
                                          "inner"};
  PushCancel(track, 100, 50, 3);
  StagedTrackTestHarness first(names);
  first.Snapshot(track, "T", {.group = first.AddGroup("T")});
  ASSERT_EQ(first.data.GetEntryName(0), "outer");
  // 1000 - 40 (closed) - 30 (inner, which moves up).
  EXPECT_THAT(first.data.GetEntrySelfTime(0), DoubleEq(930e-6));

  PushCancel(track, 120, 30, 4);
  StagedTrackTestHarness second(names);
  second.Snapshot(track, "T", {.group = second.AddGroup("T")});
  ASSERT_EQ(second.data.GetEntryName(0), "outer");
  EXPECT_THAT(second.data.GetEntrySelfTime(0), DoubleEq(960e-6));
}

TEST(StagedPackedTrackTest, SealRepackMergesRowsAndSpilledEvents) {
  // A single row with a cancelled span.
  StagedPackedTrack single(1, 1);
  PushBegin(single, 100, 50, 1);
  PushCancel(single, 100, 50, 1);
  PushComplete(single, 200, 10, 2);
  PushComplete(single, 300, 10, 3);
  single.Seal(0ULL);
  StagedTrackTestHarness single_h({"", "cancelled", "a", "b"});
  single_h.SpliceGrouped(single, "S");
  EXPECT_THAT(AllEntryNames(single_h.data), ElementsAre("a", "b"));
  EXPECT_EQ(single_h.max_level, 0);

  // Several rows with a cancelled span and spilled events, one of them tied
  // with a packed event, which stays first.
  StagedPackedTrack multi(1, 2);
  PushComplete(multi, 0, 1000, 1);
  PushComplete(multi, 100, 500, 2);
  PushBegin(multi, 100, 300, 3);
  PushComplete(multi, 150, 100, 4);
  PushCancel(multi, 100, 300, 3);
  PushComplete(multi, 700, 100, 5);
  PushComplete(multi, 50, 10, 6);
  PushComplete(multi, 150, 100, 7);
  EXPECT_EQ(multi.spilled_events_for_testing(), 2u);
  multi.Seal(0ULL);
  StagedTrackTestHarness multi_h(
      {"", "root", "parent", "cancelled", "child", "late", "early", "tie"});
  multi_h.SpliceGrouped(multi, "M");
  EXPECT_EQ(multi_h.max_level, 3);
  EXPECT_THAT(multi_h.data.level_offsets, ElementsAre(0u, 1u, 4u, 5u, 6u));
  EXPECT_THAT(AllEntryNames(multi_h.data),
              ElementsAre("root", "early", "parent", "late", "child", "tie"));
}

TEST(StagedPackedTrackTest, CancelKeepsTieBuffer) {
  StagedPackedTrack track(1, 1);
  PushOrdered(track, 100, 50, 1);
  PushCancel(track, 100, 0, 2);
  PushOrdered(track, 100, 80, 3);
  PushOrdered(track, 200, 10, 4);
  // The tied event still sorts in order instead of spilling the rest.
  EXPECT_EQ(track.spilled_events_for_testing(), 0u);
  StagedTrackTestHarness h({"", "inner", "cancel", "outer", "next"});
  h.SpliceGrouped(track, "T");
  EXPECT_EQ(h.max_level, 1);
  EXPECT_THAT(AllEntryNames(h.data), ElementsAre("outer", "next", "inner"));
  EXPECT_EQ(h.data.EntryTotalPs(0), 80u);
  EXPECT_EQ(h.data.EntryStartPs(2), 100u);
}

TEST(StagedPackedTrackTest, UnmatchedEndSkipsCancelledSpilledSpan) {
  StagedPackedTrack track(1, 1);
  PushComplete(track, 500, 100, 1);
  PushBegin(track, 100, 40, 2);
  PushCancel(track, 100, 40, 2);
  // An end piece whose begin piece was deduped away is laid out on its own.
  PushEnd(track, 100, 50, 2);
  track.Seal(0ULL);
  StagedTrackTestHarness h({"", "kept", "span"});
  h.SpliceGrouped(track, "T");
  EXPECT_THAT(AllEntryNames(h.data), ElementsAre("span", "kept"));
  EXPECT_EQ(h.data.EntryStartPs(0), 100u);
  EXPECT_EQ(h.data.EntryTotalPs(0), 50u);
}

TEST(StagedPackedTrackTest,
     SnapshotNonDestructiveOriginRebaseOverflowAndUnorderedFallback) {
  constexpr uint64_t kNearEscape = PackedUint48Column::kEscapeSentinel - 200ULL;
  constexpr uint64_t kStartOv = PackedUint48Column::kEscapeSentinel + 500ULL;
  constexpr uint64_t kDurOv = 5000000000ULL;

  // Non-destructive Snapshot preserves tie_buffer_ without touching page_pool.
  RowPagePool snap_pool;
  StagedPackedTrack tie_track(1, 1);
  PushOrdered(tie_track, 100, 10, 1, 0, &snap_pool);
  StagedTrackTestHarness snap_tie({"", "short", "long"});
  snap_tie.Snapshot(tie_track, "T",
                    {.group = snap_tie.AddGroup("T"), .page_pool = &snap_pool});
  ASSERT_EQ(snap_tie.data.total_events(), 1u);
  EXPECT_EQ(snap_pool.current_epoch(), 0u);
  EXPECT_EQ(snap_pool.PooledBytes(), 0u);
  PushOrdered(tie_track, 100, 50, 2, 0, &snap_pool);
  PushOrdered(tie_track, 200, 10, 1, 0, &snap_pool);
  StagedTrackTestHarness spl_tie({"", "short", "long"});
  spl_tie.SpliceGrouped(tie_track, "T", &snap_pool);
  ASSERT_EQ(spl_tie.data.total_events(), 3u);
  EXPECT_EQ(spl_tie.max_level, 1);
  EXPECT_EQ(spl_tie.data.EntryTotalPs(0), 50ULL);
  EXPECT_EQ(spl_tie.data.EntryStartPs(1), 200ULL);
  EXPECT_EQ(spl_tie.data.EntryTotalPs(2), 10ULL);
  EXPECT_THAT(spl_tie.data.GetEntrySelfTime(0), DoubleEq(40e-6));

  StagedPackedTrack track(3, 30);
  track.PushStreamedEvent({.ts_ps = 1000,
                           .dur_ps = kDurOv,
                           .flow_id = 42,
                           .group_id = 7,
                           .name_index = 1,
                           .uid = 10,
                           .hlo_op_ref = 2,
                           .hlo_module_ref = 3,
                           .flow_category = 0},
                          StreamedEventPhase::kComplete, 1000);
  track.PushStreamedEvent({.ts_ps = 1000 + kNearEscape,
                           .dur_ps = 100,
                           .flow_id = 43,
                           .group_id = 8,
                           .name_index = 2,
                           .uid = 20,
                           .hlo_op_ref = 2,
                           .hlo_module_ref = 99,
                           .flow_category = -1},
                          StreamedEventPhase::kComplete, 1000);
  track.PushStreamedEvent({.ts_ps = 1000 + kStartOv,
                           .dur_ps = 50,
                           .name_index = 3,
                           .hlo_op_ref = 4,
                           .hlo_module_ref = 3},
                          StreamedEventPhase::kComplete, 1000);

  const auto seed_one = [](FlameChartTimelineData& d) {
    d.packed_start_ps_.PushBack(0);
    d.packed_total_ps_.PushBack(10);
    d.compact_name_u32_.push_back(1);
    d.level_offsets = {0, 1, 1};
  };
  StagedTrackTestHarness snap_hi({"", "op1", "op2", "op3"}, 2000);
  seed_one(snap_hi.data);
  snap_hi.Snapshot(track, "T30",
                   {.start_level = 1, .counts = &snap_hi.flow_counts});
  EXPECT_EQ(snap_hi.data.time_origin_ps, 1000ULL);
  ASSERT_EQ(snap_hi.data.total_events(), 4u);
  EXPECT_EQ(snap_hi.data.EntryStartPs(2), 1000ULL + kNearEscape);
  EXPECT_EQ(snap_hi.data.EntryStartPs(3), 1000ULL + kStartOv);
  EXPECT_EQ(snap_hi.data.EntryTotalPs(1), kDurOv);

  StagedTrackTestHarness snap_zero({"", "op1", "op2", "op3"}, 0);
  snap_zero.Snapshot(track, "T30",
                     {.group = snap_zero.AddGroup("T30", 0, 3, 30)});
  EXPECT_EQ(snap_zero.data.EntryStartPs(1), 1000ULL + kNearEscape);
  EXPECT_EQ(snap_zero.data.EntryStartPs(2), 1000ULL + kStartOv);

  // Empty-data origin lowering + multi-run ExtractRowsToTrackEvents round-trip.
  StagedTrackTestHarness low_h({"", "op"}, 2000);
  StagedPackedTrack low_t(1, 1);
  PushComplete(low_t, 500, 100, 1, 500);
  low_h.Splice(low_t, "L");
  EXPECT_EQ(low_h.data.time_origin_ps, 500ULL);
  EXPECT_EQ(low_h.data.EntryStartPs(0), 500ULL);

  StagedPackedTrack rt(1, 4);
  PushComplete(rt, 80, 10, 1);
  rt.PushStreamedEvent({.ts_ps = 100,
                        .dur_ps = 10,
                        .flow_id = 54,
                        .group_id = 0,
                        .name_index = 1,
                        .uid = 11,
                        .hlo_op_ref = 1,
                        .hlo_module_ref = 2,
                        .flow_category = 0},
                       StreamedEventPhase::kComplete, 0);
  rt.PushStreamedEvent({.ts_ps = 200,
                        .dur_ps = 10,
                        .flow_id = 55,
                        .group_id = 9,
                        .name_index = 2,
                        .uid = 77,
                        .hlo_op_ref = 2,
                        .hlo_module_ref = 1,
                        .flow_category = 1},
                       StreamedEventPhase::kComplete, 0);
  PushComplete(rt, 300, 10, 1);
  PushComplete(rt, 50, 10, 1);
  StagedTrackTestHarness rh({"", "op_a", "mod_a"});
  rh.SpliceGrouped(rt, "RT");
  ASSERT_EQ(rh.data.total_events(), 5u);
  EXPECT_EQ(rh.data.sparse_entry_group_ids.Find(1), std::nullopt);
  EXPECT_EQ(rh.data.sparse_entry_group_ids.Find(2), 0);
  EXPECT_EQ(rh.data.sparse_entry_group_ids.Find(3), 9);
  EXPECT_EQ(rh.data.sparse_entry_group_ids.Find(4), std::nullopt);
  EXPECT_EQ(rh.trace_info.op_interner.pool()[rh.data.GetEntryHloOpIndex(2)],
            "op_a");
  EXPECT_EQ(rh.trace_info.op_interner.pool()[rh.data.GetEntryHloOpIndex(3)],
            "mod_a");
  EXPECT_EQ(rh.data.GetEntryHloOpIndex(4), 0u);
  EXPECT_EQ(
      rh.trace_info.module_interner.pool()[rh.data.GetEntryHloModuleIndex(2)],
      "mod_a");
  EXPECT_EQ(
      rh.trace_info.module_interner.pool()[rh.data.GetEntryHloModuleIndex(3)],
      "op_a");
  EXPECT_EQ(rh.data.non_zero_uids_by_event_index.Find(2), 11u);
  EXPECT_EQ(rh.data.non_zero_uids_by_event_index.Find(3), 77u);
  EXPECT_EQ(rh.data.flow_ids_by_event_index.at(2), 54ULL);
  EXPECT_EQ(rh.data.flow_ids_by_event_index.at(3), 55ULL);

  // Out-of-order spill + unordered Snapshot must not leak slabs into page_pool.
  PushBegin(track, 500, 100, 1, 500);
  EXPECT_EQ(track.min_start_ps(), 500ULL);
  PushEnd(track, 500, 250, 1, 500);
  PushBegin(track, 400, 50, 2, 400);
  // Keep the spilled split span shown on Seal() by closing it.
  PushEnd(track, 400, 50, 2, 400);
  RowPagePool unord_pool;
  StagedTrackTestHarness snap_u({"", "op1", "op2", "op3"});
  snap_u.Snapshot(
      track, "T30",
      {.group = snap_u.AddGroup("T30", 0, 3, 30), .page_pool = &unord_pool});
  EXPECT_EQ(snap_u.data.total_events(), 5u);
  EXPECT_EQ(unord_pool.PooledBytes(), 0u);

  StagedTrackTestHarness spl_h({"", "op1", "op2", "op3"}, 2000);
  seed_one(spl_h.data);
  spl_h.Splice(track, "T30", {.start_level = 1, .counts = &spl_h.flow_counts});
  ASSERT_EQ(spl_h.data.total_events(), 6u);
  EXPECT_EQ(spl_h.data.EntryStartPs(1), 400ULL);
  EXPECT_EQ(spl_h.data.EntryStartPs(2), 500ULL);
  EXPECT_EQ(spl_h.data.EntryTotalPs(2), 250ULL);
  EXPECT_EQ(spl_h.data.EntryStartPs(4), 1000ULL + kNearEscape);
  EXPECT_EQ(spl_h.data.EntryStartPs(5), 1000ULL + kStartOv);
  EXPECT_EQ(spl_h.data.GetEntryHloOpIndex(5), 0u);
  EXPECT_THAT(spl_h.flow_counts, ElementsAre(Pair(0, 1)));
  EXPECT_THAT(spl_h.trace_info.flow_events_by_id.FindEndpoints(42), SizeIs(1));
}

TEST(StagedPackedTrackTest, EmitRowBufferMultiChunkDeltaAndPageOverflows) {
  constexpr uint64_t kPageOrigin = 1000ULL;
  constexpr uint64_t kDataOrigin = 200ULL;
  constexpr uint64_t kHighBitsRel = (3ULL << 32) + 7ULL;
  constexpr uint64_t kExactEsc =
      PackedUint48Column::kEscapeSentinel - (kPageOrigin - kDataOrigin);
  constexpr uint64_t kOvRel1 = PackedUint48Column::kEscapeSentinel + 500ULL;
  constexpr uint64_t kOvRel2 = PackedUint48Column::kEscapeSentinel + 20000ULL;
  constexpr size_t kP3 = 64 + 256 + 1024;
  constexpr size_t kTotal = kP3 + 1050;

  RowPagePool pool;
  StagedPackedTrack track(1, 1);
  for (size_t i = 0; i < kTotal; ++i) {
    uint64_t ts = kPageOrigin + static_cast<uint64_t>(i) * 10ULL;
    if (i >= kP3 + 1 && i < kP3 + 1020) {
      ts = kPageOrigin + kHighBitsRel + (i - kP3) * 10;
    } else if (i == kP3 + 1020) {
      ts = kPageOrigin + kExactEsc;
    } else if (i >= kP3 + 1021 && i < kP3 + 1024) {
      ts = kPageOrigin + kOvRel1 + (i - kP3 - 1021) * 100;
    } else if (i >= kP3 + 1024) {
      ts = kPageOrigin + kOvRel2 + (i - kP3 - 1024) * 100;
    }
    PushComplete(track, ts, 5, (i % 2 == 0) ? 1u : 2u, kPageOrigin, &pool);
  }
  track.Seal(kPageOrigin, &pool);
  pool.Clear();
  StagedTrackTestHarness h({"", "even_op", "odd_op"}, kDataOrigin);
  h.Splice(track, "Chunked", {.page_pool = &pool});
  ASSERT_EQ(h.data.total_events(), kTotal);
  EXPECT_EQ(h.data.EntryStartPs(kP3), kPageOrigin + kP3 * 10ULL);
  EXPECT_EQ(h.data.EntryStartPs(kP3 + 1), kPageOrigin + kHighBitsRel + 10ULL);
  EXPECT_EQ(h.data.EntryStartPs(kP3 + 1020), kPageOrigin + kExactEsc);
  EXPECT_EQ(h.data.EntryStartPs(kP3 + 1021), kPageOrigin + kOvRel1);
  EXPECT_EQ(h.data.EntryStartPs(kP3 + 1024), kPageOrigin + kOvRel2);
  EXPECT_EQ(h.data.EntryStartPs(kP3 + 1030), kPageOrigin + kOvRel2 + 600ULL);
  EXPECT_EQ(h.data.GetEntryName(kP3 + 1030), "even_op");
  EXPECT_EQ(h.data.GetEntryName(kP3 + 1031), "odd_op");
  EXPECT_EQ(pool.PooledBytes(),
            (64u + 256u + 1024u) * RowBuffer::Page::kBytesPerEvent);

  // Exact page 0 / page 1 overflow boundary (indices 0, 63, 64, 66).
  constexpr uint64_t kStep = 6000000000ULL;
  constexpr uint64_t kDurOv = 5000000000ULL;
  StagedPackedTrack ov_t(1, 2);
  for (uint64_t i = 0; i < 70; ++i) {
    PushComplete(ov_t, (i >= 63) ? (kOvRel1 + i * kStep) : (i * kStep),
                 (i == 0 || i == 64 || i == 66) ? (kDurOv + i) : 10ULL);
  }
  StagedTrackTestHarness ov_h;
  ov_h.SpliceGrouped(ov_t, "Ov");
  ASSERT_EQ(ov_h.data.total_events(), 70u);
  EXPECT_EQ(ov_h.data.EntryTotalPs(0), kDurOv);
  EXPECT_EQ(ov_h.data.EntryStartPs(63), kOvRel1 + 63ULL * kStep);
  EXPECT_EQ(ov_h.data.EntryStartPs(64), kOvRel1 + 64ULL * kStep);
  EXPECT_EQ(ov_h.data.EntryTotalPs(64), kDurOv + 64ULL);
  EXPECT_EQ(ov_h.data.EntryTotalPs(66), kDurOv + 66ULL);
}

TEST(StagedPackedTrackTest, ResolveLocalNameIdUint32MaxMixedPoolAndWideSwitch) {
  constexpr uint32_t kMaxId = std::numeric_limits<uint32_t>::max();
  constexpr uint32_t kCap = 1u << 20;

  // 1. UINT32_MAX & cap boundary avoid epoch table OOM/wrap and cache
  // collision.
  RowPagePool pool;
  StagedPackedTrack t_max(1, 1);
  PushComplete(t_max, 10, 5, kMaxId, 0, &pool);
  PushComplete(t_max, 20, 5, kCap, 0, &pool);
  EXPECT_EQ(pool.seen_epoch().size(), 0u);
  PushComplete(t_max, 30, 5, 1, 0, &pool);
  EXPECT_LT(pool.seen_epoch().size(), 1024u);
  PushComplete(t_max, 40, 5, kMaxId, 0, &pool);
  PushComplete(t_max, 50, 5, 1, 0, nullptr);
  StagedTrackTestHarness mh({"", "a"});
  Group* mg = mh.AddGroup("Max");
  mh.Snapshot(t_max, "Max", {.group = mg});
  EXPECT_THAT(mg->local_name_ids, ElementsAre(kMaxId, kCap, 1u));
  mh.Splice(t_max, "Max", {.group = mg, .page_pool = &pool});
  EXPECT_THAT(mg->local_name_ids, ElementsAre(kMaxId, kCap, 1u));

  StagedPackedTrack t_zero(1, 2);
  PushComplete(t_zero, 10, 5, 0);
  StagedTrackTestHarness zh({"", "a"});
  Group* zg = zh.AddGroup("Z");
  zh.Splice(t_zero, "Z", {.group = zg});
  EXPECT_THAT(zg->local_name_ids, ElementsAre(0u));

  // 2. Alternating &pool -> nullptr (new name) -> &pool (bypassing 1-entry
  // cache) + Seal(null), plus unsealed Release(&pool) and distinct pools.
  RowPagePool mix_pool;
  StagedPackedTrack mix(1, 3);
  PushComplete(mix, 10, 5, 1, 0, &mix_pool);
  PushComplete(mix, 15, 5, 3, 0, &mix_pool);
  EXPECT_EQ(mix_pool.current_epoch(), 1u);
  PushComplete(mix, 20, 5, 2, 0, nullptr);
  PushComplete(mix, 25, 5, 1, 0, &mix_pool);
  PushComplete(mix, 30, 5, 2, 0, &mix_pool);
  PushOrdered(mix, 40, 5, 1, 0, &mix_pool);  // Sits in tie_buffer_.
  mix.Seal(0, /*page_pool=*/nullptr);
  StagedTrackTestHarness mix_h({"", "a", "b", "c"});
  Group* mix_g = mix_h.AddGroup("Mix");
  mix_h.Splice(mix, "Mix", {.group = mix_g});
  EXPECT_THAT(mix_g->local_name_ids, ElementsAre(1u, 3u, 2u));
  EXPECT_THAT(EntryNames(mix_h.data, *mix_g, 0, 6),
              ElementsAre("a", "c", "b", "a", "b", "a"));

  StagedPackedTrack unsealed_rel(1, 5);
  PushComplete(unsealed_rel, 10, 5, 1, 0, &mix_pool);
  PushComplete(unsealed_rel, 20, 5, 2, 0, &mix_pool);
  unsealed_rel.Release(&mix_pool);
  PushComplete(unsealed_rel, 30, 5, 2, 0, &mix_pool);
  StagedTrackTestHarness ur_h({"", "a", "b"});
  Group* ur_g = ur_h.AddGroup("UR");
  ur_h.Splice(unsealed_rel, "UR", {.group = ur_g, .page_pool = &mix_pool});
  EXPECT_THAT(ur_g->local_name_ids, ElementsAre(2u));
  EXPECT_THAT(EntryNames(ur_h.data, *ur_g, 0, 1), ElementsAre("b"));

  RowPagePool pa, pb;
  pb.NextTrackEpoch();  // Match pa's epoch 1 so only pool pointer differs.
  StagedPackedTrack dp(1, 4);
  PushComplete(dp, 10, 5, 1, 0, &pa);
  PushComplete(dp, 20, 5, 2, 0, &pa);
  PushComplete(dp, 30, 5, 1, 0, &pb);
  StagedTrackTestHarness dph({"", "a", "b"});
  Group* dpg = dph.AddGroup("DP");
  dph.Splice(dp, "DP", {.group = dpg, .page_pool = &pb});
  EXPECT_THAT(dpg->local_name_ids, ElementsAre(1u, 2u));

  // 3. Interleaved tracks sharing one RowPagePool + non-zero group name_offset.
  RowPagePool shared;
  StagedPackedTrack t1(1, 1), t2(1, 2);
  PushComplete(t1, 10, 5, 1, 0, &shared);
  PushComplete(t1, 20, 5, 2, 0, &shared);
  PushComplete(t2, 10, 5, 2, 0, &shared);
  PushComplete(t2, 20, 5, 1, 0, &shared);
  for (const std::pair<uint64_t, uint32_t> ev : {std::pair{30ULL, 2u},
                                                 {40ULL, 1u},
                                                 {50ULL, 3u},
                                                 {60ULL, 2u},
                                                 {70ULL, 3u}}) {
    PushComplete(t1, ev.first, 5, ev.second, 0, &shared);
  }
  StagedTrackTestHarness ih({"", "a", "b", "c"});
  SpliceSingle(ih, "P", 0, 1);
  Group* sg = ih.AddGroup("S", 1, 1, 1);
  sg->wide_name_ids = true;
  sg->local_name_ids = {99u};
  ih.Snapshot(t1, "S", {.start_level = 1, .group = sg, .page_pool = &shared});
  EXPECT_FALSE(sg->wide_name_ids);
  EXPECT_EQ(sg->name_offset, 0u);
  EXPECT_THAT(sg->local_name_ids, ElementsAre(1u, 2u, 3u));
  EXPECT_THAT(EntryNames(ih.data, *sg, 1, 7),
              ElementsAre("a", "b", "b", "a", "c", "b", "c"));
  Group* g1 = ih.AddGroup("T1", 2, 1, 1);
  g1->wide_name_ids = true;
  ih.Splice(t1, "T1", {.start_level = 2, .group = g1, .page_pool = &shared});
  EXPECT_FALSE(g1->wide_name_ids);
  EXPECT_EQ(g1->name_offset, 7u);
  EXPECT_THAT(g1->local_name_ids, ElementsAre(1u, 2u, 3u));

  // 4. Exact 65,534 -> 65,535 wide switch with & without RowPagePool.
  StagedPackedTrack wide(1, 2);
  for (uint32_t i = 0; i < 65535; ++i) PushOrdered(wide, i * 10ULL, 5, i);
  PushOrdered(wide, 655350ULL, 5, 0);
  EXPECT_FALSE(wide.use_wide());
  PushOrdered(wide, 655360ULL, 5, 65535);
  PushOrdered(wide, 655370ULL, 5, 1);
  EXPECT_TRUE(wide.use_wide());
  PushOrdered(wide, 1ULL, 2, 2);
  wide.Seal(0);
  TableInterner wi;
  EXPECT_FALSE(
      ExtractModuleIntervalsFromStagedTrack(
          wide,
          [](uint32_t r) -> absl::string_view { return r == 0 ? "" : "w"; }, wi)
          .empty());
  StagedTrackTestHarness sh({"", "a", "b"});
  SpliceSingle(sh, "P0", 0, 10);
  SpliceSingle(sh, "P1", 1, 20);
  Group* wg = sh.AddGroup("W", 2);
  wg->local_name_ids = {1u, 2u};
  sh.Snapshot(wide, "W", {.start_level = 2, .group = wg});
  EXPECT_TRUE(wg->wide_name_ids);
  EXPECT_EQ(wg->name_offset, 2u);
  EXPECT_THAT(wg->local_name_ids, IsEmpty());
  StagedTrackTestHarness sph({"", "a", "b"});
  Group* wsg = sph.AddGroup("W");
  sph.Splice(wide, "W", {.group = wsg});
  EXPECT_TRUE(wsg->wide_name_ids);
  EXPECT_EQ(sph.data.total_events(), 65539u);

  RowPagePool wpool;
  StagedPackedTrack wp(1, 3);
  for (uint32_t i = 0; i <= 65535; ++i) {
    PushComplete(wp, 20 + i * 2ULL, 1, i, 0, &wpool);
  }
  EXPECT_TRUE(wp.use_wide());
}

TEST(StagedPackedTrackTest, AsyncFlowsTieBufferReleaseAndReuse) {
  StagedPackedTrack async_t(4, 5, TrackKind::kAsync, /*name_ref=*/1);
  EXPECT_EQ(async_t.pid(), 4u);
  EXPECT_EQ(async_t.tid(), 5u);
  EXPECT_EQ(async_t.name_ref(), 1u);
  EXPECT_TRUE(async_t.is_async_track());
  async_t.PackEvents({}, EventOrder::kUnsorted, 0);
  async_t.PushOrderedEvent({.ts_ps = 100,
                            .dur_ps = 10,
                            .flow_id = 7,
                            .name_index = 1,
                            .flow_category = 0},
                           0);
  async_t.PushStreamedEvent({.ts_ps = 200,
                             .dur_ps = 10,
                             .flow_id = 8,
                             .name_index = 1,
                             .flow_category = 0},
                            StreamedEventPhase::kComplete, 0);
  async_t.PushStreamedEvent({.ts_ps = 300,
                             .dur_ps = 10,
                             .flow_id = 9,
                             .name_index = 1,
                             .flow_category = 0},
                            StreamedEventPhase::kDurationBegin, 0);
  PushOrdered(async_t, 400, 10);
  std::vector<TrackEvent> batch = {
      {.ts_ps = 500,
       .dur_ps = 5,
       .flow_id = 10,
       .name_index = 1,
       .flow_category = 0},
      {.ts_ps = 500, .dur_ps = 20, .name_index = 1}};
  async_t.PackEvents(absl::MakeSpan(batch), EventOrder::kUnsorted, 0);
  EXPECT_EQ(async_t.min_start_ps(), 100u);
  EXPECT_EQ(async_t.max_end_ps(), 520u);

  StagedTrackTestHarness a_ord({"", "async_op"});
  a_ord.Snapshot(
      async_t, "A",
      {.group = a_ord.AddGroup("A", 0, 4, 5), .counts = &a_ord.flow_counts});
  EXPECT_EQ(a_ord.flow_counts[0], 4);
  PushComplete(async_t, 50, 5);
  StagedTrackTestHarness a_snap({"", "async_op"});
  a_snap.Snapshot(
      async_t, "A",
      {.group = a_snap.AddGroup("A", 0, 4, 5), .counts = &a_snap.flow_counts});
  EXPECT_EQ(a_snap.flow_counts[0], 4);
  StagedTrackTestHarness a_spl({"", "async_op"});
  a_spl.Splice(
      async_t, "A",
      {.group = a_spl.AddGroup("A", 0, 4, 5), .counts = &a_spl.flow_counts});
  EXPECT_EQ(a_spl.flow_counts[0], 4);
  EXPECT_TRUE(a_spl.data.flow_ids_by_event_index.empty());
  for (uint64_t fid : {7ULL, 8ULL, 9ULL}) {
    ASSERT_THAT(a_spl.trace_info.flow_events_by_id.FindEndpoints(fid),
                SizeIs(1));
    EXPECT_EQ(
        a_spl.trace_info.flow_events_by_id.FindEndpoints(fid)[0].event_index,
        fid - 7ULL);
  }
  StagedPackedTrack no_flow(2, 0, TrackKind::kAsync);
  no_flow.PushOrderedEvent(
      {.ts_ps = 1000, .dur_ps = 100, .flow_id = 99, .name_index = 1}, 0);
  a_spl.Splice(no_flow, "NF", {.start_level = 4});
  EXPECT_THAT(a_spl.trace_info.flow_events_by_id.FindEndpoints(99), IsEmpty());

  // Tie sorting, empty PackEvents preserving tie_buffer_, OOO PushOrderedEvent.
  StagedPackedTrack tie_t(1, 42);
  for (const std::pair<uint64_t, uint64_t> ev : {std::pair{100ULL, 10ULL},
                                                 {100ULL, 50ULL},
                                                 {200ULL, 80ULL},
                                                 {200ULL, 10ULL}}) {
    PushOrdered(tie_t, ev.first, ev.second);
  }
  tie_t.Seal(0);
  StagedTrackTestHarness th;
  th.SpliceGrouped(tie_t, "T42");
  ASSERT_EQ(th.data.total_events(), 4u);
  EXPECT_EQ(th.data.EntryTotalPs(0), 50u);
  EXPECT_EQ(th.data.EntryTotalPs(1), 80u);

  RowPagePool pool;
  StagedPackedTrack t2(1, 2);
  PushOrdered(t2, 100, 10, 1, 0, &pool);
  t2.PackEvents({}, EventOrder::kUnsorted, 0, &pool);
  EXPECT_EQ(pool.current_epoch(), 0u);
  PushOrdered(t2, 100, 50, 2, 0, &pool);
  PushComplete(t2, 110, 10, 1, 0, &pool);
  EXPECT_GT(pool.current_epoch(), 0u);
  PushOrdered(t2, 200, 20, 1, 0, &pool);
  PushOrdered(t2, 50, 10, 1, 0, &pool);
  PushOrdered(t2, 150, 10, 2, 0, &pool);
  EXPECT_EQ(t2.total_events(), 6u);
  StagedTrackTestHarness h2({"", "a", "b"});
  h2.SpliceGrouped(t2, "T2", &pool);
  ASSERT_EQ(h2.data.total_events(), 6u);
  EXPECT_EQ(h2.data.EntryStartPs(0), 50ULL);
  EXPECT_EQ(h2.data.EntryTotalPs(1), 50ULL);
  EXPECT_EQ(h2.data.EntryStartPs(2), 150ULL);
  EXPECT_EQ(h2.data.EntryStartPs(3), 200ULL);

  // Ordered PushOrderedEvent flushes into rows_ (not unordered_events_);
  // PushStreamedEvent after PushOrderedEvent flushes tie_buffer_ before Seal().
  RowPagePool ord_pool;
  StagedPackedTrack ord_t(1, 30);
  PushOrdered(ord_t, 100, 100, 1, 0, &ord_pool);
  PushOrdered(ord_t, 200, 10, 1, 0, &ord_pool);
  EXPECT_GT(ord_pool.current_epoch(), 0u);
  StagedPackedTrack stream_after_tie(1, 31);
  PushOrdered(stream_after_tie, 100, 100, 1);
  PushComplete(stream_after_tie, 150, 50, 2);
  StagedTrackTestHarness sat_h({"", "p", "c"});
  sat_h.SpliceGrouped(stream_after_tie, "SAT");
  EXPECT_THAT(sat_h.data.level_offsets, ElementsAre(0u, 1u, 2u));
  EXPECT_THAT(sat_h.data.GetEntrySelfTime(0), DoubleEq(50e-6));

  StagedPackedTrack ooo(1, 3);
  PushComplete(ooo, 200, 20, 1);
  PushOrdered(ooo, 100, 20, 2);
  StagedTrackTestHarness oh({"", "late", "early"});
  oh.SpliceGrouped(ooo, "O");
  EXPECT_EQ(oh.data.EntryStartPs(0), 100ULL);
  EXPECT_EQ(oh.data.EntryStartPs(1), 200ULL);

  // Equal-timestamp tie in PushOrderedEvent whose duration exceeds an already
  // packed PushStreamedEvent must spill to unordered_events_ so Seal() resorts.
  StagedPackedTrack tie_ooo(1, 32);
  PushComplete(tie_ooo, 100, 20, 1);
  PushOrdered(tie_ooo, 100, 10, 2);
  PushOrdered(tie_ooo, 100, 50, 3);
  StagedTrackTestHarness toh({"", "mid", "short", "long"});
  toh.SpliceGrouped(tie_ooo, "TO");
  ASSERT_EQ(toh.data.total_events(), 3u);
  EXPECT_THAT(toh.data.level_offsets, ElementsAre(0u, 1u, 2u, 3u));
  EXPECT_EQ(toh.data.EntryTotalPs(0), 50ULL);
  EXPECT_EQ(toh.data.EntryTotalPs(1), 20ULL);
  EXPECT_EQ(toh.data.EntryTotalPs(2), 10ULL);
  EXPECT_THAT(toh.data.GetEntrySelfTime(0), DoubleEq(30e-6));
  EXPECT_THAT(toh.data.GetEntrySelfTime(1), DoubleEq(10e-6));
  EXPECT_THAT(toh.data.GetEntrySelfTime(2), DoubleEq(10e-6));

  StagedPackedTrack pk(1, 4);
  PushOrdered(pk, 100, 100, 1);
  std::vector<TrackEvent> b = {{.ts_ps = 150, .dur_ps = 50, .name_index = 2},
                               {.ts_ps = 200, .dur_ps = 0, .name_index = 1}};
  pk.PackEvents(absl::MakeSpan(b), EventOrder::kPreSorted, 0);
  StagedTrackTestHarness bh({"", "p", "c"});
  bh.SpliceGrouped(pk, "B");
  EXPECT_THAT(bh.data.level_offsets, ElementsAre(0u, 2u, 3u));
  EXPECT_EQ(bh.data.EntryStartPs(0), 100ULL);
  EXPECT_THAT(bh.data.GetEntrySelfTime(0), DoubleEq(50e-6));

  RowPagePool eq_pool;
  StagedPackedTrack ord(1, 5);
  PushBegin(ord, 100, 100, 1, 0, &eq_pool);
  PushBegin(ord, 100, 100, 2, 0, &eq_pool);
  PushBegin(ord, 100, 20, 3, 0, &eq_pool);
  ASSERT_GE(eq_pool.seen_epoch().size(), 4u);
  EXPECT_EQ(eq_pool.seen_epoch()[2], 1u);
  EXPECT_EQ(eq_pool.seen_epoch()[3], 1u);
  PushComplete(ord, 110, 5, 1, 0, &eq_pool);
  StagedTrackTestHarness ord_h({"", "p", "c", "d"});
  ord_h.Snapshot(ord, "Ord", {.group = ord_h.AddGroup("Ord")});
  EXPECT_EQ(ord_h.max_level, 3);
  PushComplete(ord, 40, 200, 1);
  EXPECT_EQ(ord.min_start_ps(), 40ULL);
  EXPECT_EQ(ord.max_end_ps(), 240ULL);
  PushEnd(ord, 40, 300, 1);
  EXPECT_EQ(ord.max_end_ps(), 340ULL);

  // Release(&pool) + reuse resets all staged state including use_wide_.
  StagedPackedTrack ooo2(1, 5);
  PushComplete(ooo2, 100, 10, 1, 0, &pool);
  PushComplete(ooo2, 200, 10, 2, 0, &pool);
  PushComplete(ooo2, 50, 10, 3, 0, &pool);
  ooo2.Seal(0, &pool);
  EXPECT_GT(pool.PooledBytes(), 0u);
  StagedTrackTestHarness oh2({"", "first", "second", "third"});
  Group* og = oh2.AddGroup("OOO", 0, 1, 5);
  oh2.Splice(ooo2, "OOO", {.group = og, .page_pool = &pool});
  EXPECT_THAT(og->local_name_ids, ElementsAre(3u, 1u, 2u));

  pool.Clear();
  StagedPackedTrack reuse(2, 6, TrackKind::kAsync);
  reuse.PushStreamedEvent({.ts_ps = 500,
                           .dur_ps = 10,
                           .flow_id = 77,
                           .name_index = 1,
                           .flow_category = 0},
                          StreamedEventPhase::kDurationBegin, 0, &pool);
  PushComplete(reuse, 100, 10, 2, 0, &pool);
  StagedPackedTrack tie_rel(2, 7);
  PushOrdered(tie_rel, 700, 10, 1, 0, &pool);
  tie_rel.Release(&pool);
  EXPECT_EQ(tie_rel.total_events(), 0u);

  reuse.Release(&pool);
  EXPECT_GT(pool.PooledBytes(), 0u);
  EXPECT_EQ(reuse.total_events(), 0u);
  EXPECT_EQ(reuse.min_start_ps(), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(reuse.max_end_ps(), 0u);
  PushEnd(reuse, 500, 900, 1, 0, &pool);
  reuse.Seal(0, &pool);
  reuse.Release(&pool);
  reuse.PushOrderedEvent({.ts_ps = 50,
                          .dur_ps = 20,
                          .flow_id = 88,
                          .name_index = 2,
                          .flow_category = 0},
                         0, &pool);
  StagedTrackTestHarness rh({"", "first", "second"});
  Group* rg = rh.AddGroup("R", 0, 2, 6);
  rh.Splice(reuse, "R", {.group = rg, .page_pool = &pool});
  EXPECT_THAT(rg->local_name_ids, ElementsAre(2u));
  EXPECT_THAT(rh.trace_info.flow_events_by_id.FindEndpoints(77), IsEmpty());
  ASSERT_THAT(rh.trace_info.flow_events_by_id.FindEndpoints(88), SizeIs(1));
  EXPECT_EQ(rh.trace_info.flow_events_by_id.FindEndpoints(88)[0].event_index,
            0u);

  StagedPackedTrack wr(1, 7);
  for (uint32_t i = 0; i <= 65535; ++i) PushOrdered(wr, i * 10ULL, 5, i);
  wr.Seal(0);
  ASSERT_TRUE(wr.use_wide());
  wr.Release();
  EXPECT_FALSE(wr.use_wide());
  PushBegin(wr, 5, 10, 1);
  PushComplete(wr, 20, 5, 2);
  StagedTrackTestHarness wr_h({"", "first", "second"});
  wr_h.Snapshot(wr, "WR", {.group = wr_h.AddGroup("WR")});
  EXPECT_EQ(wr_h.max_level, 1);
}

TEST(StagedPackedTrackTest, LevelCapsDropAccountingAndEmptyTrack) {
  constexpr int kCap = std::numeric_limits<uint16_t>::max();
  StagedPackedTrack empty_t(1, 1);
  StagedTrackTestHarness eh;
  eh.Snapshot(empty_t, "E");
  eh.Splice(empty_t, "E");
  EXPECT_EQ(eh.data.total_events(), 0u);

  StagedPackedTrack sib_cap(1, 3);
  for (uint64_t i = 0; i < 65536; ++i) PushComplete(sib_cap, i + 1, 100000);
  PushBegin(sib_cap, 65537, 100000);
  EXPECT_EQ(sib_cap.total_events(), 65535u);
  PushComplete(sib_cap, 0, 100000);
  StagedTrackTestHarness snap_h;
  snap_h.Snapshot(sib_cap, "Cap");
  EXPECT_EQ(snap_h.data.total_events(), 65535u);
  EXPECT_EQ(snap_h.data.dropped_level_cap_events, 3u);
  sib_cap.Release();
  PushOrdered(sib_cap, 50, 10);
  StagedTrackTestHarness reused_h;
  reused_h.SpliceGrouped(sib_cap, "Reused");
  EXPECT_EQ(reused_h.data.total_events(), 1u);
  EXPECT_EQ(reused_h.data.dropped_level_cap_events, 0u);

  StagedPackedTrack spl_cap(1, 4);
  for (uint64_t i = 0; i < 65536; ++i) PushComplete(spl_cap, i + 1, 100000);
  StagedTrackTestHarness spl_h;
  spl_h.Splice(spl_cap, "Cap");
  EXPECT_EQ(spl_h.data.dropped_level_cap_events, 1u);

  StagedPackedTrack deep(1, 1);
  for (int i = 0; i < 3; ++i) PushComplete(deep, 10 + i * 5, 100 - i * 30);
  deep.Seal(0);
  StagedTrackTestHarness cap_snap;
  for (int sl : {-1, kCap, kCap - 1}) {
    cap_snap.Snapshot(deep, "D", {.start_level = sl});
  }
  EXPECT_EQ(cap_snap.data.dropped_level_cap_events, 8u);

  RowPagePool cap_pool;
  StagedPackedTrack d2(1, 1);
  PushComplete(d2, 10, 100, 1, 0, &cap_pool);
  PushComplete(d2, 20, 50, 1, 0, &cap_pool);
  StagedTrackTestHarness cap_spl1;
  cap_spl1.Splice(d2, "D", {.start_level = kCap, .page_pool = &cap_pool});
  EXPECT_EQ(cap_spl1.data.dropped_level_cap_events, 2u);
  EXPECT_THAT(cap_spl1.data.level_offsets, IsEmpty());
  EXPECT_GT(cap_pool.PooledBytes(), 0u);
  EXPECT_EQ(d2.total_events(), 0u);

  StagedTrackTestHarness cap_spl2;
  cap_spl2.Splice(deep, "D", {.start_level = kCap - 1});
  EXPECT_EQ(cap_spl2.data.dropped_level_cap_events, 2u);
  EXPECT_EQ(cap_spl2.data.total_events(), 1u);
}

TEST(StagedPackedTrackTest,
     ExtractModuleIntervalsIncludesTieBufferUnorderedAndOverflows) {
  constexpr uint64_t kStartOv = PackedUint48Column::kEscapeSentinel + 1000ULL;
  constexpr uint64_t kDurOv = 5000000000ULL;
  const std::vector<std::string> names = {"", "m1", "m2", "m3"};
  const auto get_s = [&names](uint32_t r) -> absl::string_view {
    return r < names.size() ? absl::string_view(names[r]) : "";
  };

  TableInterner ti;
  EXPECT_THAT(
      ExtractModuleIntervalsFromStagedTrack(StagedPackedTrack(1, 1), get_s, ti),
      IsEmpty());
  StagedPackedTrack tie_only(1, 1);
  PushOrdered(tie_only, 10000000ULL, 5000000ULL, 1);
  EXPECT_EQ(tie_only.min_start_ps(), 10000000ULL);
  EXPECT_EQ(tie_only.max_end_ps(), 15000000ULL);
  EXPECT_THAT(ExtractModuleIntervalsFromStagedTrack(tie_only, get_s, ti),
              ElementsAre(AllOf(Field(&ModuleInterval::start, DoubleEq(10.0)),
                                Field(&ModuleInterval::end, DoubleEq(15.0)))));

  StagedPackedTrack track(1, 1);
  std::vector<TrackEvent> events = {
      {.ts_ps = 0, .dur_ps = kDurOv, .name_index = 1},
      {.ts_ps = 0, .dur_ps = kDurOv, .name_index = 2},
      {.ts_ps = 0, .dur_ps = 1000000ULL, .name_index = 3},
      {.ts_ps = kStartOv, .dur_ps = kDurOv + 1000000000ULL, .name_index = 1},
      {.ts_ps = kStartOv + 7000000000ULL,
       .dur_ps = 1000000ULL,
       .name_index = 2},
  };
  track.PackEvents(absl::MakeSpan(events), EventOrder::kPreSorted, 0);
  PushComplete(track, 6000000000ULL, 2000000000ULL, 3);
  TableInterner interner;
  const std::vector<ModuleInterval> iv =
      ExtractModuleIntervalsFromStagedTrack(track, get_s, interner);
  ASSERT_THAT(iv, SizeIs(4));
  EXPECT_THAT(iv[0].start, DoubleEq(0.0));
  EXPECT_THAT(iv[0].end, DoubleEq(5000.0));
  EXPECT_EQ(interner.pool()[iv[0].module_index], "m1");
  EXPECT_THAT(iv[1].start, DoubleEq(6000.0));
  EXPECT_THAT(iv[1].end, DoubleEq(8000.0));
  EXPECT_EQ(interner.pool()[iv[1].module_index], "m3");
  EXPECT_THAT(iv[2].start, DoubleEq(kStartOv / 1e6));
  EXPECT_THAT(iv[2].end, DoubleEq((kStartOv + kDurOv + 1000000000ULL) / 1e6));
  EXPECT_EQ(interner.pool()[iv[2].module_index], "m1");
  EXPECT_THAT(iv[3].start, DoubleEq((kStartOv + 7000000000ULL) / 1e6));
  EXPECT_EQ(interner.pool()[iv[3].module_index], "m2");

  // 0-duration cancelled tombstones must be skipped before interning names.
  StagedPackedTrack cancel_mod(1, 1);
  cancel_mod.PushStreamedEvent(
      {.ts_ps = 1000000ULL, .dur_ps = 5000000ULL, .name_index = 1},
      StreamedEventPhase::kDurationBegin, 0);
  cancel_mod.PushStreamedEvent(
      {.ts_ps = 1000000ULL, .dur_ps = 5000000ULL, .name_index = 1},
      StreamedEventPhase::kDurationCancel, 0);
  cancel_mod.PushStreamedEvent(
      {.ts_ps = 2000000ULL, .dur_ps = 3000000ULL, .name_index = 2},
      StreamedEventPhase::kComplete, 0);
  TableInterner cancel_interner;
  const std::vector<ModuleInterval> cancel_iv =
      ExtractModuleIntervalsFromStagedTrack(cancel_mod, get_s, cancel_interner);
  ASSERT_THAT(cancel_iv, SizeIs(1));
  EXPECT_EQ(cancel_interner.pool()[cancel_iv[0].module_index], "m2");
  EXPECT_THAT(cancel_interner.pool(),
              ::testing::Not(::testing::Contains("m1")));
}

TEST(StagedPackedTrackTest,
     ClosingAncestorRetiresNestedZeroDurationOpenSpanForSelfTime) {
  StagedPackedTrack track(1, 1);
  // Open parent G [0, 100] and nested 0-duration child A [10, 10], plus a real
  // nested child C [20, 40] under A.
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 0, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 20, .dur_ps = 20, .name_index = 4},
                          StreamedEventPhase::kComplete, 0);
  // Close parent G [0, 100] while A remains open; A's accumulated child
  // duration (20 from C) must transfer to G on retirement.
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);
  // Push unrelated later span S [200, 300]; must pop G cleanly instead of
  // accumulating into A.child_dur_sum_ps or leaking a level.
  track.PushStreamedEvent({.ts_ps = 200, .dur_ps = 100, .name_index = 3},
                          StreamedEventPhase::kComplete, 0);

  StagedTrackTestHarness pre_cancel_snap;
  pre_cancel_snap.Snapshot(track, "T");
  EXPECT_THAT(pre_cancel_snap.data.GetEntrySelfTime(0), DoubleEq(80.0 / 1e6));

  // Cancel A [10, 10]; must neither drop C's 20 nor transfer S's 100 into G.
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 0, .name_index = 2},
                          StreamedEventPhase::kDurationCancel, 0);

  StagedTrackTestHarness snap_h;
  snap_h.Snapshot(track, "T");
  ASSERT_EQ(snap_h.data.total_events(), 3u);
  EXPECT_EQ(snap_h.max_level, 1);
  EXPECT_EQ(snap_h.data.EntryStartPs(0), 0ULL);
  EXPECT_EQ(snap_h.data.EntryTotalPs(0), 100ULL);
  EXPECT_THAT(snap_h.data.GetEntrySelfTime(0), DoubleEq(80.0 / 1e6));
  EXPECT_EQ(snap_h.data.EntryStartPs(1), 200ULL);
  EXPECT_EQ(snap_h.data.EntryTotalPs(1), 100ULL);
  EXPECT_EQ(snap_h.data.EntryStartPs(2), 20ULL);
  EXPECT_EQ(snap_h.data.EntryTotalPs(2), 20ULL);
}

TEST(StagedPackedTrackTest,
     RetiredZeroDurationOpenSpanClosesLateWithoutOverlapOrStaleSelfTime) {
  StagedPackedTrack track(1, 1);
  // Open parent G [0, 100] and nested 0-duration child A [10, 10], plus C
  // [20, 40] under A.
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 0, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 20, .dur_ps = 20, .name_index = 4},
                          StreamedEventPhase::kComplete, 0);
  // Close G [0, 100] (retiring A and releasing row 1).
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);
  // S [50, 80] reuses row 1 after A retired.
  track.PushStreamedEvent({.ts_ps = 50, .dur_ps = 30, .name_index = 3},
                          StreamedEventPhase::kComplete, 0);
  // A later closes at [10, 70] (overlapping S [50, 80] on row 1 if mutated in
  // place!). Must remove the retired slot and repack cleanly on Seal().
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 60, .name_index = 2},
                          StreamedEventPhase::kDurationEnd, 0);

  StagedTrackTestHarness splice_h;
  splice_h.Splice(track, "T");
  ASSERT_EQ(splice_h.data.total_events(), 4u);
  // Verify zero same-row overlaps across all emitted spans.
  for (size_t i = 0; i < splice_h.data.total_events(); ++i) {
    for (size_t j = i + 1; j < splice_h.data.total_events(); ++j) {
      if (splice_h.data.EntryLevel(i) != splice_h.data.EntryLevel(j)) continue;
      const uint64_t a_s = splice_h.data.EntryStartPs(i);
      const uint64_t a_e = a_s + splice_h.data.EntryTotalPs(i);
      const uint64_t b_s = splice_h.data.EntryStartPs(j);
      const uint64_t b_e = b_s + splice_h.data.EntryTotalPs(j);
      EXPECT_FALSE(a_s < b_e && b_s < a_e);
    }
  }
  // Level 0: G [0, 100] (self = 100 - 60 (A) - 30 (S) = 10).
  // Level 1: A [10, 70] (self = 60 - 20 (C) = 40).
  // Level 2: C [20, 40] (self = 20) and S [50, 80] (self = 30).
  EXPECT_EQ(splice_h.data.EntryStartPs(0), 0ULL);
  EXPECT_THAT(splice_h.data.GetEntrySelfTime(0), DoubleEq(10.0 / 1e6));
  EXPECT_EQ(splice_h.data.EntryStartPs(1), 10ULL);
  EXPECT_EQ(splice_h.data.EntryTotalPs(1), 60ULL);
  EXPECT_THAT(splice_h.data.GetEntrySelfTime(1), DoubleEq(40.0 / 1e6));
}

TEST(StagedPackedTrackTest,
     UnpinnedNonZeroOpenSpanExtendsAfterPopWithoutOverlapOrStaleSelfTime) {
  StagedPackedTrack track(1, 1);
  // Open parent G [0, 100], non-zero child A [10, 30], and grandchild C [15,
  // 25] under A.
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 20, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 15, .dur_ps = 10, .name_index = 4},
                          StreamedEventPhase::kComplete, 0);
  // Close G [0, 100] (unpinning A to end_ps=30).
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);
  // S [50, 80] pops A from parent_stack_ and reuses row 1.
  track.PushStreamedEvent({.ts_ps = 50, .dur_ps = 30, .name_index = 3},
                          StreamedEventPhase::kComplete, 0);
  // A later closes at [10, 70] (overlapping S on row 1 if mutated in place).
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 60, .name_index = 2},
                          StreamedEventPhase::kDurationEnd, 0);

  auto verify = [](const FlameChartTimelineData& data) {
    ASSERT_EQ(data.total_events(), 4u);
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.EntryLevel(i) != data.EntryLevel(j)) continue;
        const uint64_t a_s = data.EntryStartPs(i);
        const uint64_t a_e = a_s + data.EntryTotalPs(i);
        const uint64_t b_s = data.EntryStartPs(j);
        const uint64_t b_e = b_s + data.EntryTotalPs(j);
        EXPECT_FALSE(a_s < b_e && b_s < a_e);
      }
    }
    EXPECT_EQ(data.EntryStartPs(0), 0ULL);
    EXPECT_THAT(data.GetEntrySelfTime(0), DoubleEq(10.0 / 1e6));
    EXPECT_EQ(data.EntryStartPs(1), 10ULL);
    EXPECT_EQ(data.EntryTotalPs(1), 60ULL);
    EXPECT_THAT(data.GetEntrySelfTime(1), DoubleEq(50.0 / 1e6));
  };

  StagedTrackTestHarness snap_h;
  snap_h.Snapshot(track, "T");
  verify(snap_h.data);

  StagedTrackTestHarness splice_h;
  splice_h.Splice(track, "T");
  verify(splice_h.data);
}

TEST(StagedPackedTrackTest,
     UnpinnedNonZeroOpenSpanBeginExtensionUpdatesRowEndAndParentBound) {
  StagedPackedTrack track(1, 1);
  // Open parent G [0, 100] and non-zero child A [10, 30].
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 20, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  // Close G [0, 100] (unpinning A to end_ps=30 while A stays on parent_stack_).
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);
  // Extend A via kDurationBegin to [10, 70] before S [50, 80] arrives.
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 60, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  // S [50, 80] must see A's extended row_end_times_ps_ (70) and not reuse
  // row 1 or overlap A even before Seal().
  track.PushStreamedEvent({.ts_ps = 50, .dur_ps = 30, .name_index = 3},
                          StreamedEventPhase::kComplete, 0);

  auto verify_no_overlap_and_self = [](const FlameChartTimelineData& data) {
    ASSERT_EQ(data.total_events(), 3u);
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.EntryLevel(i) != data.EntryLevel(j)) continue;
        const uint64_t a_s = data.EntryStartPs(i);
        const uint64_t a_e = a_s + data.EntryTotalPs(i);
        const uint64_t b_s = data.EntryStartPs(j);
        const uint64_t b_e = b_s + data.EntryTotalPs(j);
        EXPECT_FALSE(a_s < b_e && b_s < a_e);
      }
    }
    EXPECT_EQ(data.EntryStartPs(0), 0ULL);
    EXPECT_THAT(data.GetEntrySelfTime(0), DoubleEq(10.0 / 1e6));
    EXPECT_EQ(data.EntryStartPs(1), 10ULL);
    EXPECT_EQ(data.EntryTotalPs(1), 60ULL);
    EXPECT_THAT(data.GetEntrySelfTime(1), DoubleEq(60.0 / 1e6));
    EXPECT_EQ(data.EntryStartPs(2), 50ULL);
    EXPECT_EQ(data.EntryTotalPs(2), 30ULL);
  };

  StagedTrackTestHarness snap_h;
  snap_h.Snapshot(track, "T");
  verify_no_overlap_and_self(snap_h.data);

  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 60, .name_index = 2},
                          StreamedEventPhase::kDurationEnd, 0);
  StagedTrackTestHarness splice_h;
  splice_h.Splice(track, "T");
  verify_no_overlap_and_self(splice_h.data);
}

TEST(StagedPackedTrackTest,
     UnpinningExtendedChildUpdatesRowEndTimePreventingLaterOverlap) {
  StagedPackedTrack track(1, 1);
  // A [0, 50] row 0; B [10, 30] row 1 (initial row_end_times_ps_[1] = 30).
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 50, .name_index = 1},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 20, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  // Extend pinned B to [10, 80] (current_end_ps = 80).
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 70, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  // Close A [0, 100] -> unpins B and must advance row_end_times_ps_[1] to 80.
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);
  // C [40, 90] pops B and nests under A; must not reuse row 1 overlapping B.
  track.PushStreamedEvent({.ts_ps = 40, .dur_ps = 50, .name_index = 3},
                          StreamedEventPhase::kComplete, 0);
  // Close B with delta_dur_ps == 0 (no repack triggered on Seal()).
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 70, .name_index = 2},
                          StreamedEventPhase::kDurationEnd, 0);

  auto verify = [](const FlameChartTimelineData& data) {
    ASSERT_EQ(data.total_events(), 3u);
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.EntryLevel(i) != data.EntryLevel(j)) continue;
        const uint64_t a_s = data.EntryStartPs(i);
        const uint64_t a_e = a_s + data.EntryTotalPs(i);
        const uint64_t b_s = data.EntryStartPs(j);
        const uint64_t b_e = b_s + data.EntryTotalPs(j);
        EXPECT_FALSE(a_s < b_e && b_s < a_e);
      }
    }
  };

  StagedTrackTestHarness snap_h;
  snap_h.Snapshot(track, "T");
  verify(snap_h.data);

  StagedTrackTestHarness splice_h;
  splice_h.Splice(track, "T");
  verify(splice_h.data);
}

TEST(StagedPackedTrackTest,
     ExtractRowsSkipsEmptyRowEndsAfterFullRowCancellation) {
  StagedPackedTrack track(1, 1);
  // Row 0: complete parent [0, 100]; Row 1: cancelled open span [10, 20].
  track.PushStreamedEvent({.ts_ps = 0, .dur_ps = 100, .name_index = 1},
                          StreamedEventPhase::kComplete, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 10, .name_index = 2},
                          StreamedEventPhase::kDurationBegin, 0);
  track.PushStreamedEvent({.ts_ps = 10, .dur_ps = 10, .name_index = 2},
                          StreamedEventPhase::kDurationCancel, 0);

  std::vector<TrackEvent> extracted;
  std::vector<size_t> row_ends;
  track.ExtractRowsToTrackEventsForTest(extracted, &row_ends);
  EXPECT_THAT(extracted, SizeIs(1));
  // Fully cancelled row 1 must not emit a duplicate empty row_end entry.
  EXPECT_THAT(row_ends, ElementsAre(1u));

  StagedTrackTestHarness splice_h;
  splice_h.Splice(track, "T");
  ASSERT_EQ(splice_h.data.total_events(), 1u);
  EXPECT_EQ(splice_h.max_level, 0);
}

TEST(StagedPackedTrackTest,
     SpilledStandaloneEndDoesNotOverwriteColocatedComplete) {
  StagedPackedTrack track(1, 1);
  // Anchor at ts=200 so subsequent ts=100 events spill to unordered_events_.
  track.PushStreamedEvent({.ts_ps = 200, .dur_ps = 10, .name_index = 2},
                          StreamedEventPhase::kComplete, 0);
  track.PushStreamedEvent({.ts_ps = 100, .dur_ps = 30, .name_index = 1},
                          StreamedEventPhase::kComplete, 0);
  // Standalone kDurationEnd at same (ts=100, name=1) must not overwrite the
  // spilled kComplete(100, 30) event.
  track.PushStreamedEvent({.ts_ps = 100, .dur_ps = 50, .name_index = 1},
                          StreamedEventPhase::kDurationEnd, 0);

  StagedTrackTestHarness h;
  h.Splice(track, "T");
  ASSERT_EQ(h.data.total_events(), 3u);
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (size_t i = 0; i < h.data.total_events(); ++i) {
    spans.emplace_back(h.data.EntryStartPs(i), h.data.EntryTotalPs(i));
  }
  EXPECT_THAT(spans, ::testing::UnorderedElementsAre(
                         Pair(100ULL, 30ULL), Pair(100ULL, 50ULL),
                         Pair(200ULL, 10ULL)));
}

TEST(StagedPackedTrackTest,
     ClosingOpenSpanWhoseNestedChildEscapesTriggersSealRepack) {
  // 1. `layer_0` closes at [1000, 4500] while already-nested `leaf` is
  //    [4500, 5000]; Seal() must repack so `leaf` shares row 1 with `layer_0`
  //    and self times match single-pass (`train` 500, `layer_0` 3500, `leaf`
  //    500).
  {
    StagedPackedTrack track(1, 1);
    PushBegin(track, 1000, 4000, 1);  // train [1000, 5000]
    PushBegin(track, 1000, 3000, 2);  // layer_0 [1000, 4000]
    PushBegin(track, 4500, 500, 3);   // leaf [4500, 5000]
    PushEnd(track, 4500, 500, 3);     // leaf [4500, 5000]
    PushEnd(track, 1000, 4500, 1);    // train [1000, 5500]
    PushEnd(track, 1000, 3500, 2);    // layer_0 [1000, 4500]

    StagedTrackTestHarness h({"", "train", "layer_0", "leaf"});
    h.SpliceGrouped(track, "T");
    ASSERT_EQ(h.data.total_events(), 3u);
    // Row 0: train; Row 1: layer_0, leaf.
    EXPECT_THAT(h.data.level_offsets, ElementsAre(0u, 1u, 3u));
    EXPECT_EQ(h.data.EntryTotalPs(0), 4500ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(0),
                ::testing::DoubleNear(500e-6, 1e-9));
    EXPECT_EQ(h.data.EntryTotalPs(1), 3500ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(1),
                ::testing::DoubleNear(3500e-6, 1e-9));
    EXPECT_EQ(h.data.EntryStartPs(2), 4500ULL);
    EXPECT_EQ(h.data.EntryTotalPs(2), 500ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(2),
                ::testing::DoubleNear(500e-6, 1e-9));
  }

  // 2. Equal-start `jit` closes at [0, 1000] with `duration_grew == false`
  //    after nested `shard` grew to [0, 1500]; Seal() must repack so `shard`
  //    moves above `jit` (`top` 500, `shard` 500, `jit` 1000).
  {
    StagedPackedTrack track(1, 1);
    PushBegin(track, 0, 1500, 1);  // top [0, 1500]
    PushBegin(track, 0, 1000, 2);  // jit [0, 1000]
    PushBegin(track, 0, 1000, 3);  // shard [0, 1000]
    PushEnd(track, 0, 1500, 3);    // shard [0, 1500]
    PushEnd(track, 0, 2000, 1);    // top [0, 2000]
    PushEnd(track, 0, 1000, 2);    // jit [0, 1000] (duration_grew == false)

    StagedTrackTestHarness h({"", "top", "jit", "shard"});
    h.SpliceGrouped(track, "T");
    ASSERT_EQ(h.data.total_events(), 3u);
    EXPECT_THAT(h.data.level_offsets, ElementsAre(0u, 1u, 2u, 3u));
    EXPECT_EQ(h.data.EntryTotalPs(0), 2000ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(0),
                ::testing::DoubleNear(500e-6, 1e-9));
    EXPECT_EQ(h.data.EntryTotalPs(1), 1500ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(1),
                ::testing::DoubleNear(500e-6, 1e-9));
    EXPECT_EQ(h.data.EntryTotalPs(2), 1000ULL);
    EXPECT_THAT(h.data.GetEntrySelfTime(2),
                ::testing::DoubleNear(1000e-6, 1e-9));
  }

  // 3. Pinned open child `leaf` nested under an already-unpinned parent `mid`
  //    [0, 5000] extends past `mid`'s end to [2000, 6000]; `exceeds_closed_
  //    parent` triggers Seal() repacking even when `mid` later closes without
  //    growing (`top` 500, `mid` 5000, `leaf` 4000, `after` 500).
  {
    StagedPackedTrack track(1, 1);
    PushBegin(track, 0, 10000, 1);      // top [0, 10000]
    PushBegin(track, 0, 5000, 2);       // mid [0, 5000]
    PushEnd(track, 0, 10000, 1);        // top closes -> unpins mid [0, 5000]
    PushBegin(track, 2000, 1000, 3);    // leaf [2000, 3000] (pinned under mid)
    PushEnd(track, 2000, 4000, 3);      // leaf [2000, 6000] > mid end 5000
    PushComplete(track, 7000, 500, 4);  // after [7000, 7500]
    PushEnd(track, 0, 5000, 2);         // mid closes without growing

    StagedTrackTestHarness h({"", "top", "mid", "leaf", "after"});
    h.SpliceGrouped(track, "T");
    ASSERT_EQ(h.data.total_events(), 4u);
    // Single-pass: Row 0: top [0, 10000]; Row 1: mid [0, 5000], after
    // [7000, 7500]; Row 2: leaf [2000, 6000] (child of top, not mid).
    const auto find_idx = [&](absl::string_view name) -> size_t {
      for (size_t i = 0; i < h.data.total_events(); ++i) {
        if (h.data.GetEntryName(i) == name) return i;
      }
      return h.data.total_events();
    };
    const size_t top_i = find_idx("top");
    const size_t mid_i = find_idx("mid");
    const size_t leaf_i = find_idx("leaf");
    const size_t after_i = find_idx("after");
    ASSERT_LT(top_i, h.data.total_events());
    ASSERT_LT(mid_i, h.data.total_events());
    ASSERT_LT(leaf_i, h.data.total_events());
    ASSERT_LT(after_i, h.data.total_events());
    EXPECT_THAT(h.data.GetEntrySelfTime(top_i),
                ::testing::DoubleNear(500e-6, 1e-9));
    EXPECT_THAT(h.data.GetEntrySelfTime(mid_i),
                ::testing::DoubleNear(5000e-6, 1e-9));
    EXPECT_THAT(h.data.GetEntrySelfTime(leaf_i),
                ::testing::DoubleNear(4000e-6, 1e-9));
    EXPECT_THAT(h.data.GetEntrySelfTime(after_i),
                ::testing::DoubleNear(500e-6, 1e-9));
  }
}

#ifndef NDEBUG
TEST(StagedPackedTrackDeathTest, AppendingAfterSealWithoutReleaseFailsDcheck) {
  StagedPackedTrack sealed(1, 1);
  PushComplete(sealed, 10, 5);
  sealed.Seal(0);
  EXPECT_DEATH(PushOrdered(sealed, 20, 5), "!sealed_");
  EXPECT_DEATH(PushComplete(sealed, 20, 5), "!sealed_");
  std::vector<TrackEvent> evs = {{.ts_ps = 20, .dur_ps = 5, .name_index = 1}};
  EXPECT_DEATH(
      sealed.PackEvents(absl::MakeSpan(evs), EventOrder::kPreSorted, 0),
      "!sealed_");
}
#endif  // NDEBUG

}  // namespace
}  // namespace traceviewer
