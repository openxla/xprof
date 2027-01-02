#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

using ::testing::AllOf;
using ::testing::AnyWith;
using ::testing::Contains;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::Pair;
using ::testing::SizeIs;

constexpr uint32_t kMpmdUnrankedSortIndexBase = 1u << 30;

TraceEvent CreateMetadataEvent(absl::string_view event_name, ProcessId pid,
                               ThreadId tid,
                               absl::string_view thread_or_process_name) {
  return {.ph = Phase::kMetadata,
          .pid = pid,
          .tid = tid,
          .name = std::string(event_name),
          .ts = 0.0,
          .dur = 0.0,
          .id = "",
          .args = {{std::string(kName), std::string(thread_or_process_name)}}};
}

TraceEvent CreateSortIndexMetadataEvent(absl::string_view event_name,
                                        ProcessId pid, ThreadId tid,
                                        absl::string_view sort_index_value) {
  return {.ph = Phase::kMetadata,
          .pid = pid,
          .tid = tid,
          .name = std::string(event_name),
          .ts = 0.0,
          .dur = 0.0,
          .id = "",
          .args = {{/*key=*/std::string(kSortIndex),
                    /*value=*/std::string(sort_index_value)}}};
}

TraceEvent CreateProcessEvent(ProcessId pid, absl::string_view name) {
  return CreateMetadataEvent(kProcessName, pid, 0, name);
}

TraceEvent CreateThreadEvent(ProcessId pid, ThreadId tid,
                             absl::string_view name) {
  return CreateMetadataEvent(kThreadName, pid, tid, name);
}

TraceEvent CreateCompleteEvent(ProcessId pid, ThreadId tid,
                               absl::string_view name, Microseconds ts = 1000.0,
                               Microseconds dur = 100.0, EventId event_id = 0) {
  return {.ph = Phase::kComplete,
          .event_id = event_id,
          .pid = pid,
          .tid = tid,
          .name = std::string(name),
          .ts = ts,
          .dur = dur};
}

std::vector<std::string> GetGroupNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.groups.size());
  for (const Group& group : data.groups) {
    names.push_back(group.name);
  }
  return names;
}

std::vector<std::string> GetEntryNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.total_events());
  for (size_t i = 0; i < data.total_events(); ++i) {
    names.emplace_back(data.GetEntryName(i));
  }
  return names;
}

std::vector<ProcessId> GetProcessPids(const FlameChartTimelineData& data) {
  std::vector<ProcessId> pids;
  for (const Group& group : data.groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      pids.push_back(group.pid);
    }
  }
  return pids;
}

void AddInternedStrings(xprof::TraceDataResponse& resp,
                        absl::Span<const absl::string_view> strings) {
  for (absl::string_view s : strings) {
    resp.add_interned_strings(std::string(s));
  }
}

xprof::Process* AddProtoProcess(
    xprof::TraceDataResponse& resp, ProcessId pid, absl::string_view name,
    absl::Span<const std::pair<ThreadId, absl::string_view>> threads = {},
    std::optional<uint32_t> sort_index = std::nullopt) {
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(pid);
  if (!name.empty()) {
    proc->set_name(std::string(name));
  }
  if (sort_index.has_value()) {
    proc->set_sort_index(*sort_index);
  }
  for (const auto& [tid, tname] : threads) {
    xprof::Thread* thr = proc->add_threads();
    thr->set_id(tid);
    if (!tname.empty()) {
      thr->set_name(std::string(tname));
    }
  }
  return proc;
}

std::string CompressWire(absl::string_view wire) {
  absl::StatusOr<std::string> res =
      tensorflow::profiler::ZstdCompression::Compress(wire);
  EXPECT_TRUE(res.ok());
  return res.ok() ? *std::move(res) : std::string();
}

void AppendWireVarint(std::string& out, uint64_t value) {
  while (value >= 0x80) {
    out.push_back(static_cast<char>((value & 0x7F) | 0x80));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
}

void AppendWireLdField(std::string& out, uint32_t field_num,
                       absl::string_view payload) {
  AppendWireVarint(out, (static_cast<uint64_t>(field_num) << 3) | 2ULL);
  AppendWireVarint(out, payload.size());
  out.append(payload.data(), payload.size());
}

std::string WireLdField(uint32_t field_num, absl::string_view payload) {
  std::string out;
  AppendWireLdField(out, field_num, payload);
  return out;
}

xprof::TraceEventSeries* PopulateProtoSeries(
    xprof::TraceEventSeries* series, ProcessId pid, ThreadId tid,
    uint32_t name_ref, absl::Span<const int64_t> deltas,
    absl::Span<const uint64_t> durations) {
  series->mutable_metadata()->set_process_id(pid);
  if (tid != 0) {
    series->mutable_metadata()->set_thread_id(tid);
  }
  if (name_ref != 0) {
    series->mutable_metadata()->set_name_ref(name_ref);
  }
  for (const int64_t delta : deltas) {
    series->add_deltas(delta);
  }
  for (const uint64_t dur : durations) {
    series->add_durations(dur);
  }
  return series;
}

xprof::TraceEventSeries* AddProtoCompleteSeries(
    xprof::TraceDataResponse& resp, ProcessId pid, ThreadId tid,
    uint32_t name_ref, absl::Span<const int64_t> deltas = {},
    absl::Span<const uint64_t> durations = {}) {
  return PopulateProtoSeries(resp.add_complete_events(), pid, tid, name_ref,
                             deltas, durations);
}

xprof::TraceEventSeries* AddProtoAsyncSeries(
    xprof::TraceDataResponse& resp, ProcessId pid, ThreadId tid,
    uint32_t name_ref, absl::Span<const int64_t> deltas = {},
    absl::Span<const uint64_t> durations = {}) {
  return PopulateProtoSeries(resp.add_async_events(), pid, tid, name_ref,
                             deltas, durations);
}

xprof::TraceEventSeries* AddProtoCounterSeries(
    xprof::TraceDataResponse& resp, ProcessId pid, uint32_t name_ref,
    absl::Span<const std::pair<int64_t, double>> delta_values = {}) {
  xprof::TraceEventSeries* series = resp.add_counter_events();
  series->mutable_metadata()->set_process_id(pid);
  series->mutable_metadata()->set_name_ref(name_ref);
  for (const auto& [delta, val] : delta_values) {
    series->add_deltas(delta);
    series->add_event_metadata()->set_counter_value_double(val);
  }
  return series;
}

std::unique_ptr<StagedPackedTrack> MakeStagedTrack(
    ProcessId pid, ThreadId tid, TrackKind kind,
    absl::Span<const TrackEvent> events, uint64_t origin_ps = 0,
    uint32_t name_ref = 0, bool seal = true) {
  auto track = std::make_unique<StagedPackedTrack>(pid, tid, kind, name_ref);
  for (const TrackEvent& ev : events) {
    track->PushStreamedEvent(ev, StreamedEventPhase::kComplete, origin_ps);
  }
  if (seal) {
    track->Seal(origin_ps);
  }
  return track;
}

std::unique_ptr<StagedPackedTrack> MakeSingleOpStagedTrack(
    ProcessId pid, ThreadId tid, TrackKind kind, uint64_t ts_ps,
    uint64_t dur_ps, uint32_t name_index = 1, uint64_t origin_ps = 0,
    uint32_t name_ref = 0, bool seal = true) {
  return MakeStagedTrack(
      pid, tid, kind,
      {TrackEvent{.ts_ps = ts_ps, .dur_ps = dur_ps, .name_index = name_index}},
      origin_ps, name_ref, seal);
}

class DataProviderPackedTest : public testing::Test {
 protected:
  DataProviderPackedTest()
      : palette_(ColorPalette::Default()), timeline_(palette_) {}

  ColorPalette palette_;
  Timeline timeline_;
  DataProvider data_provider_;
};

void AssertTimelineDataInvariants(const FlameChartTimelineData& data) {
  const size_t n = data.total_events();
  // I1: Parallel SoA entry arrays have equal size and valid table indices.
  if (data.HasContiguousLevelOrder()) {
    EXPECT_TRUE(data.entry_levels.empty());
    EXPECT_TRUE(data.level_event_indices.empty());
    EXPECT_TRUE(data.entry_start_times.empty());
    EXPECT_TRUE(data.entry_total_times.empty());
    EXPECT_TRUE(data.entry_name_indices.empty());
  } else {
    ASSERT_EQ(data.entry_start_times.size(), n);
    ASSERT_EQ(data.entry_total_times.size(), n);
    ASSERT_TRUE(data.entry_self_times.empty() ||
                data.entry_self_times.size() == n);
    ASSERT_TRUE(data.entry_levels.empty() || data.entry_levels.size() == n);
    ASSERT_EQ(data.entry_name_indices.size(), n);
    ASSERT_TRUE(data.entry_hlo_op_indices.empty() ||
                data.entry_hlo_op_indices.size() == n);
    ASSERT_TRUE(data.entry_hlo_module_indices.empty() ||
                data.entry_hlo_module_indices.size() == n);
  }
  for (size_t i = 0; i < n; ++i) {
    EXPECT_LT(data.EntryNameId(i), data.interned_string_pool.size());
    if (i < data.entry_hlo_op_indices.size()) {
      EXPECT_LT(data.entry_hlo_op_indices[i], data.hlo_op_table.size());
    } else if (const std::optional<uint32_t> explicit_op =
                   data.sparse_entry_hlo_op_indices.Find(i);
               explicit_op.has_value()) {
      EXPECT_LT(*explicit_op, data.hlo_op_table.size());
    }
    EXPECT_LT(data.GetEntryHloModuleIndex(i), data.hlo_module_table.size());
    // I4: 0 <= self_time <= total_time.
    EXPECT_GE(data.GetEntrySelfTime(i), -1e-6);
    EXPECT_LE(data.GetEntrySelfTime(i), data.EntryTotalUs(i) + 1e-6);
  }

  // I2 & I3: CSR level_offsets and level_event_indices invariants.
  if (!data.level_offsets.empty()) {
    EXPECT_EQ(data.level_offsets.front(), 0u);
    EXPECT_EQ(data.level_offsets.back(), n);
    ASSERT_TRUE(data.level_event_indices.empty() ||
                data.level_event_indices.size() == n);
    std::vector<bool> seen(n, false);
    for (size_t l = 0; l + 1 < data.level_offsets.size(); ++l) {
      ASSERT_LE(data.level_offsets[l], data.level_offsets[l + 1]);
      Microseconds prev_end = -std::numeric_limits<Microseconds>::infinity();
      for (size_t pos = data.level_offsets[l]; pos < data.level_offsets[l + 1];
           ++pos) {
        const size_t idx = data.level_event_indices.empty()
                               ? pos
                               : data.level_event_indices[pos];
        ASSERT_LT(idx, n);
        EXPECT_FALSE(seen[idx]);
        seen[idx] = true;
        EXPECT_EQ(data.EntryLevel(idx), l);
        EXPECT_GE(data.EntryStartUs(idx) + 1e-6, prev_end);
        prev_end = data.EntryStartUs(idx) + data.EntryTotalUs(idx);
      }
    }
  }

  // I6: Group hierarchy and counter invariants.
  for (size_t g = 0; g < data.groups.size(); ++g) {
    EXPECT_GE(data.groups[g].start_level, 0);
    EXPECT_GE(data.groups[g].level_count, 0);
    if (data.groups[g].parent_index != -1) {
      EXPECT_LT(static_cast<size_t>(data.groups[g].parent_index),
                data.groups.size());
    }
    if (data.groups[g].type == Group::Type::kCounter) {
      const auto it = data.counter_data_by_group_index.find(g);
      ASSERT_NE(it, data.counter_data_by_group_index.end());
      EXPECT_EQ(it->second.timestamps.size(), it->second.values.size());
      EXPECT_TRUE(absl::c_is_sorted(it->second.timestamps));
    }
  }

  // I7: GroupIdRuns half-open, sorted, disjoint, canonically coalesced runs.
  const absl::Span<const GroupIdRuns::Run> runs =
      data.sparse_entry_group_ids.runs();
  for (size_t k = 0; k < runs.size(); ++k) {
    EXPECT_LT(runs[k].begin, runs[k].end);
    EXPECT_LE(static_cast<size_t>(runs[k].end), n);
    if (k > 0) {
      EXPECT_LE(runs[k - 1].end, runs[k].begin);
      if (runs[k - 1].end == runs[k].begin) {
        EXPECT_NE(runs[k - 1].group_id, runs[k].group_id);
      }
    }
  }
}

void ExpectPackedTimelineParity(const FlameChartTimelineData& actual,
                                const FlameChartTimelineData& expected) {
  AssertTimelineDataInvariants(actual);
  ASSERT_EQ(actual.total_events(), expected.total_events());
  EXPECT_EQ(actual.groups.size(), expected.groups.size());
  for (size_t i = 0; i < expected.total_events(); ++i) {
    EXPECT_EQ(actual.EntryStartPs(i), expected.EntryStartPs(i)) << "i=" << i;
    EXPECT_EQ(actual.EntryTotalPs(i), expected.EntryTotalPs(i)) << "i=" << i;
    EXPECT_EQ(actual.EntryLevel(i), expected.EntryLevel(i)) << "i=" << i;
    EXPECT_EQ(actual.GetEntryName(i), expected.GetEntryName(i)) << "i=" << i;
    EXPECT_EQ(actual.GetEntryHloOp(i), expected.GetEntryHloOp(i)) << "i=" << i;
    EXPECT_EQ(actual.GetEntryHloModule(i), expected.GetEntryHloModule(i))
        << "i=" << i;
  }
}

TEST_F(DataProviderPackedTest,
       UnclosedZeroFlowIdAsyncEventsDoNotCollideAcrossSeries) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("AsyncOpA");
  response.add_interned_strings("AsyncOpB");

  xprof::TraceEventSeries* series_a = response.add_async_events();
  series_a->mutable_metadata()->set_process_id(1);
  series_a->mutable_metadata()->set_name_ref(1);
  series_a->add_deltas(100ULL * 1000000ULL);
  series_a->add_durations(0);

  xprof::TraceEventSeries* series_b = response.add_async_events();
  series_b->mutable_metadata()->set_process_id(1);
  series_b->mutable_metadata()->set_name_ref(2);
  series_b->add_deltas(200ULL * 1000000ULL);
  series_b->add_durations(0);

  data_provider_.ProcessTraceEvents(response, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  EXPECT_THAT(GetGroupNames(data),
              ElementsAre("Process_1", "AsyncOpA", "AsyncOpB"));
  ASSERT_EQ(data.total_events(), 2u);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 100.0);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(1), 200.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 100.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 0.0);
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoHandlesPartialOverlapSelfTimeAndNestedModules) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");             // 0
  response.add_interned_strings("OuterMod");     // 1
  response.add_interned_strings("InnerMod");     // 2
  response.add_interned_strings("ParentOp");     // 3
  response.add_interned_strings("PartialOp");    // 4
  response.add_interned_strings("PostInnerOp");  // 5
  response.add_interned_strings("DmlEvent");     // 6

  xprof::Process* proc = response.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host0 /device:TPU:0");

  xprof::Thread* mod_thread = proc->add_threads();
  mod_thread->set_id(10);
  mod_thread->set_name(std::string(kXlaModules));

  xprof::Thread* ops_thread = proc->add_threads();
  ops_thread->set_id(11);
  ops_thread->set_name(std::string(kXlaOps));

  xprof::Thread* dml_thread = proc->add_threads();
  dml_thread->set_id(12);
  dml_thread->set_name(std::string(kComputeUtilization));

  // Add a metadata-only process with no threads/events/counters (must be
  // skipped, not emitted as an empty group).
  xprof::Process* empty_proc = response.mutable_metadata()->add_processes();
  empty_proc->set_id(99);
  empty_proc->set_name("Async XLA Ops");

  // XLA Modules series: OuterMod [100us, 500us], InnerMod [200us, 300us].
  xprof::TraceEventSeries* mod_series = response.add_complete_events();
  mod_series->mutable_metadata()->set_process_id(1);
  mod_series->mutable_metadata()->set_thread_id(10);
  mod_series->add_deltas(100ULL * 1000000ULL);
  mod_series->add_durations(400ULL * 1000000ULL);
  mod_series->add_name_refs(1);
  mod_series->add_deltas(100ULL * 1000000ULL);
  mod_series->add_durations(100ULL * 1000000ULL);
  mod_series->add_name_refs(2);

  // XLA Ops series:
  // 0: ParentOp [100us, 250us] (dur 150us).
  // 1: PartialOp [200us, 320us] (dur 120us, partially overlaps ParentOp -> must
  //    NOT subtract from ParentOp self_time and must NOT push onto
  //    parent_stack).
  // 2: PostInnerOp [350us, 400us] (dur 50us, after InnerMod [200,300] ends ->
  //    must resolve module to OuterMod [100,500]).
  xprof::TraceEventSeries* ops_series = response.add_complete_events();
  ops_series->mutable_metadata()->set_process_id(1);
  ops_series->mutable_metadata()->set_thread_id(11);
  ops_series->add_deltas(100ULL * 1000000ULL);
  ops_series->add_durations(150ULL * 1000000ULL);
  ops_series->add_name_refs(3);
  ops_series->add_deltas(100ULL * 1000000ULL);
  ops_series->add_durations(120ULL * 1000000ULL);
  ops_series->add_name_refs(4);
  ops_series->add_deltas(150ULL * 1000000ULL);
  ops_series->add_durations(50ULL * 1000000ULL);
  ops_series->add_name_refs(5);

  // Compute Utilization (data motion layer) event at 360us: resolves module to
  // OuterMod, but hlo_op must remain "" (index 0).
  xprof::TraceEventSeries* dml_series = response.add_complete_events();
  dml_series->mutable_metadata()->set_process_id(1);
  dml_series->mutable_metadata()->set_thread_id(12);
  dml_series->add_deltas(360ULL * 1000000ULL);
  dml_series->add_durations(20ULL * 1000000ULL);
  dml_series->add_name_refs(6);

  data_provider_.ProcessTraceEvents(response, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);

  // Verify empty_proc (PID 99, "Async XLA Ops") was skipped and excluded from
  // GetProcessMappings().
  const absl::flat_hash_map<ProcessId, std::string> mappings =
      data_provider_.GetProcessMappings();
  EXPECT_EQ(mappings.find(99), mappings.end());
  ASSERT_NE(mappings.find(1), mappings.end());
  EXPECT_EQ(mappings.at(1), "host0");

  // Locate ParentOp, PartialOp, PostInnerOp, and DmlEvent in timeline data.
  int parent_idx = -1;
  int post_inner_idx = -1;
  int dml_idx = -1;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const std::string& name = data.interned_string_pool[data.EntryNameId(i)];
    if (name == "ParentOp") parent_idx = static_cast<int>(i);
    if (name == "PostInnerOp") post_inner_idx = static_cast<int>(i);
    if (name == "DmlEvent") dml_idx = static_cast<int>(i);
  }
  ASSERT_GE(parent_idx, 0);
  ASSERT_GE(post_inner_idx, 0);
  ASSERT_GE(dml_idx, 0);

  // ParentOp self_time must remain 150.0 (PartialOp [200, 320] is not a strict
  // child).
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(parent_idx), 150.0);

  // PostInnerOp at 350us must resolve HLO module to "OuterMod" and HLO op to
  // "PostInnerOp".
  EXPECT_EQ(data.GetEntryHloModule(post_inner_idx), "OuterMod");
  EXPECT_EQ(data.GetEntryHloOp(post_inner_idx), "PostInnerOp");

  // DmlEvent at 360us must resolve HLO module to "OuterMod", while HLO op index
  // is 0 ("").
  EXPECT_EQ(data.GetEntryHloModule(dml_idx), "OuterMod");
  EXPECT_EQ(data.GetEntryHloOpIndex(dml_idx), 0u);
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoAsyncTrackSharesTidWithSyncThread) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");            // 0
  response.add_interned_strings("Host");        // 1
  response.add_interned_strings("SyncThread");  // 2
  response.add_interned_strings("AsyncTrack");  // 3
  response.add_interned_strings("SyncOp");      // 4

  xprof::Process* proc = response.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Host");

  xprof::Thread* thr = proc->add_threads();
  thr->set_id(55);
  thr->set_name("SyncThread");

  // Sync complete event series on {pid = 1, tid = 55}.
  xprof::TraceEventSeries* sync_series = response.add_complete_events();
  sync_series->mutable_metadata()->set_process_id(1);
  sync_series->mutable_metadata()->set_thread_id(55);
  sync_series->add_deltas(100ULL * 1000000ULL);
  sync_series->add_durations(50ULL * 1000000ULL);
  sync_series->add_name_refs(4);

  // Async track event series sharing {pid = 1, tid = 55}.
  xprof::TraceEventSeries* async_series = response.add_async_events();
  async_series->mutable_metadata()->set_process_id(1);
  async_series->mutable_metadata()->set_thread_id(55);
  async_series->add_deltas(200ULL * 1000000ULL);
  async_series->add_durations(50ULL * 1000000ULL);
  async_series->add_name_refs(3);
  xprof::TraceEventMetadata* meta = async_series->add_event_metadata();
  meta->set_serial(55);
  meta->set_group_id(7);

  data_provider_.ProcessTraceEvents(response, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Host");
  EXPECT_EQ(data.groups[1].name, "SyncThread");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[2].name, "AsyncTrack");
  EXPECT_EQ(data.groups[2].start_level, 1);

  ASSERT_TRUE(data.entry_levels.empty() || data.entry_levels.size() == 2u);
  EXPECT_EQ(data.EntryLevel(0), 0);
  EXPECT_EQ(data.EntryLevel(1), 1);

  // Second response with sync events on {1, 55} exercises sync-loop expansion.
  xprof::TraceDataResponse response2;
  response2.add_interned_strings("");
  response2.add_interned_strings("SyncOp2");
  xprof::TraceEventSeries* sync_series2 = response2.add_complete_events();
  sync_series2->mutable_metadata()->set_process_id(1);
  sync_series2->mutable_metadata()->set_thread_id(55);
  sync_series2->add_deltas(300ULL * 1000000ULL);
  sync_series2->add_durations(50ULL * 1000000ULL);
  sync_series2->add_name_refs(1);

  data_provider_.ProcessTraceEvents(response2, timeline_);
  AssertTimelineDataInvariants(timeline_.timeline_data());
}

TEST_F(DataProviderPackedTest, ProcessTraceEventsProtoIgnoresOverflowLevel) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");       // 0
  response.add_interned_strings("Proc1");  // 1
  response.add_interned_strings("Proc2");  // 2
  response.add_interned_strings("Op");     // 3

  xprof::Process* proc1 = response.mutable_metadata()->add_processes();
  proc1->set_id(1);
  proc1->set_name("Proc1");
  for (int i = 1; i <= 65534; ++i) {
    xprof::Thread* thr = proc1->add_threads();
    thr->set_id(i);
    thr->set_name("T");
  }

  xprof::Process* proc2 = response.mutable_metadata()->add_processes();
  proc2->set_id(2);
  proc2->set_name("Proc2");
  xprof::Thread* thr2 = proc2->add_threads();
  thr2->set_id(201);
  thr2->set_name("T201");

  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(2);
  series->mutable_metadata()->set_thread_id(201);
  // Event 0 (valid at level 65534):
  series->add_deltas(100ULL * 1000000ULL);
  series->add_durations(100ULL * 1000000ULL);
  series->add_name_refs(3);
  // Event 1 (overflow at level 65535, exercises first branch of LOG_FIRST_N):
  series->add_deltas(0ULL);
  series->add_durations(100ULL * 1000000ULL);
  series->add_name_refs(3);
  // Event 2 (overflow at level 65536, exercises second branch of LOG_FIRST_N):
  series->add_deltas(0ULL);
  series->add_durations(100ULL * 1000000ULL);
  series->add_name_refs(3);

  data_provider_.ProcessTraceEvents(response, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.level_offsets.size(), 65536u);
  EXPECT_EQ(data.EntryLevel(0), 65534);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 100.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 100.0);
  EXPECT_TRUE(data.entry_levels.empty());
}

TEST_F(DataProviderPackedTest, ProcessTraceEventsProtoCopiesHtvHintsToGroups) {
  xprof::TraceDataResponse response;
  response.add_interned_strings("");
  response.add_interned_strings("Step");

  // Process 1: a "Trainer" process with three thread shapes:
  //   - tid=10 ("Steps"): regular loaded thread (no hints)
  //   - tid=11 ("+3 tracks"): deferred placeholder row (click to load)
  //   - tid=12 ("main"): pinned thread whose events are also deferred
  xprof::Process* proc = response.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host0 /device:TPU:0");
  proc->mutable_htv_hints()->set_role("Trainer");
  xprof::Thread* steps = proc->add_threads();
  steps->set_id(10);
  steps->set_name("Steps");
  xprof::Thread* placeholder = proc->add_threads();
  placeholder->set_id(11);
  placeholder->set_name("+3 tracks");
  placeholder->mutable_htv_hints()->set_events_deferred(true);
  xprof::Thread* pinned = proc->add_threads();
  pinned->set_id(12);
  pinned->set_name("main");
  pinned->mutable_htv_hints()->set_pinned(true);
  pinned->mutable_htv_hints()->set_events_deferred(true);

  // Process 2: an overview process pinned by the backend (no role header).
  xprof::Process* overview = response.mutable_metadata()->add_processes();
  overview->set_id(2);
  overview->set_name("host0 /device:CUSTOM:Macro Stages");
  overview->mutable_htv_hints()->set_pinned(true);
  overview->add_threads()->set_id(20);

  // Emit one event on each loaded thread so both processes are materialized.
  for (const auto [pid, tid] : {std::pair(1, 10), std::pair(2, 20)}) {
    xprof::TraceEventSeries* series = response.add_complete_events();
    series->mutable_metadata()->set_process_id(pid);
    series->mutable_metadata()->set_thread_id(tid);
    series->add_deltas(1'000'000ULL);
    series->add_durations(500'000ULL);
    series->add_name_refs(1);
  }

  data_provider_.ProcessTraceEvents(response, timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const auto find_group = [&](int nesting_level, ProcessId pid, ThreadId tid) {
    const auto it = absl::c_find_if(groups, [&](const Group& g) {
      return g.nesting_level == nesting_level && g.pid == pid &&
             (nesting_level == kProcessNestingLevel || g.tid == tid);
    });
    return it == groups.end() ? nullptr : &*it;
  };

  // Process-level hints: role vs. backend auto-pin.
  const Group* trainer = find_group(kProcessNestingLevel, 1, 0);
  ASSERT_NE(trainer, nullptr);
  EXPECT_EQ(trainer->role, "Trainer");
  EXPECT_FALSE(trainer->htv_pinned);

  const Group* macro_stages = find_group(kProcessNestingLevel, 2, 0);
  ASSERT_NE(macro_stages, nullptr);
  EXPECT_EQ(macro_stages->role, "");
  EXPECT_TRUE(macro_stages->htv_pinned);

  // Thread-level hints: loaded vs. deferred placeholder vs. pinned + deferred.
  const Group* steps_group = find_group(kThreadNestingLevel, 1, 10);
  ASSERT_NE(steps_group, nullptr);
  EXPECT_FALSE(steps_group->htv_pinned);
  EXPECT_FALSE(steps_group->events_deferred);

  const Group* placeholder_group = find_group(kThreadNestingLevel, 1, 11);
  ASSERT_NE(placeholder_group, nullptr);
  EXPECT_FALSE(placeholder_group->htv_pinned);
  EXPECT_TRUE(placeholder_group->events_deferred);

  const Group* pinned_group = find_group(kThreadNestingLevel, 1, 12);
  ASSERT_NE(pinned_group, nullptr);
  EXPECT_TRUE(pinned_group->htv_pinned);
  EXPECT_TRUE(pinned_group->events_deferred);

  // Resetting the provider clears cached hints so later traces do not inherit
  // stale roles.
  data_provider_.Reset();
  response.mutable_metadata()->mutable_processes(0)->clear_htv_hints();
  data_provider_.ProcessTraceEvents(response, timeline_);
  const Group* reset_trainer = find_group(kProcessNestingLevel, 1, 0);
  ASSERT_NE(reset_trainer, nullptr);
  EXPECT_EQ(reset_trainer->role, "");
}

TEST_F(DataProviderPackedTest, BuildDisjointModuleSegmentsNestedAndBoundary) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(
      resp, {"", "early(1)", "outer(2)", "inner(3)", "before_boundary_op",
             "boundary_op_0dur", "boundary_op_posdur", "after_inner_op"});
  AddProtoProcess(resp, 1, "TPU:0", {{1, kXlaModules}, {2, kXlaOps}});

  // early(1): [50, 250), outer(2): [100, 500), inner(3): [200, 300) (nested in
  // outer(2)). BuildDisjointModuleSegments produces half-open segments
  // [50, 250) -> early(1) and [250, 500) -> outer(2), pruning inner(3) so
  // binary search by .end remains monotonic.
  xprof::TraceEventSeries* ms = resp.add_complete_events();
  ms->mutable_metadata()->set_process_id(1);
  ms->mutable_metadata()->set_thread_id(1);
  ms->add_deltas(50ULL * 1000000ULL);
  ms->add_durations(200ULL * 1000000ULL);
  ms->add_name_refs(1);
  ms->add_deltas(50ULL * 1000000ULL);
  ms->add_durations(400ULL * 1000000ULL);
  ms->add_name_refs(2);
  ms->add_deltas(100ULL * 1000000ULL);
  ms->add_durations(100ULL * 1000000ULL);
  ms->add_name_refs(3);

  xprof::TraceEventSeries* os = resp.add_complete_events();
  os->mutable_metadata()->set_process_id(1);
  os->mutable_metadata()->set_thread_id(2);
  // ts = 249us (inside early(1) [50, 250)):
  os->add_deltas(249ULL * 1000000ULL);
  os->add_durations(1ULL * 1000000ULL);
  os->add_name_refs(4);
  // ts = 250us, 0-dur (at half-open boundary 250 -> attaches to outer(2)):
  os->add_deltas(1ULL * 1000000ULL);
  os->add_durations(0);
  os->add_name_refs(5);
  // ts = 250us, pos-dur (at half-open boundary 250 -> attaches to outer(2)):
  os->add_deltas(0ULL);
  os->add_durations(10ULL * 1000000ULL);
  os->add_name_refs(6);
  // ts = 350us (after inner(3) -> attaches to outer(2)):
  os->add_deltas(100ULL * 1000000ULL);
  os->add_durations(10ULL * 1000000ULL);
  os->add_name_refs(7);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& d = timeline_.timeline_data();
  AssertTimelineDataInvariants(d);
  ASSERT_EQ(d.total_events(), 7u);
  EXPECT_EQ(d.GetEntryHloModule(3), "early(1)");
  EXPECT_EQ(d.GetEntryHloModule(4), "outer(2)");
  EXPECT_EQ(d.GetEntryHloModule(5), "outer(2)");
  EXPECT_EQ(d.GetEntryHloModule(6), "outer(2)");
}

// Returns saved expansion states of the processes "TPU:0" and "TPU:1" that are
// the opposite of their default states when "TPU:0" is the first process.
ExpandedStateMap CreateSavedExpandedStatesOfTwoProcesses() {
  return {
      {{{kProcessNestingLevel, "TPU:0", ""}, /*is_async=*/false}, false},
      {{{kProcessNestingLevel, "TPU:1", ""}, /*is_async=*/false}, true},
  };
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoAppliesSavedExpandedStates) {
  xprof::TraceDataResponse response;
  AddInternedStrings(response, {"", "op"});
  AddProtoProcess(response, 1, "TPU:0", {{1, kXlaOps}});
  AddProtoProcess(response, 2, "TPU:1", {{1, kXlaOps}});
  AddProtoCompleteSeries(response, 1, 1, 1, {100'000'000}, {50'000'000});
  AddProtoCompleteSeries(response, 2, 1, 1, {100'000'000}, {50'000'000});
  timeline_.set_saved_expanded_states(
      CreateSavedExpandedStatesOfTwoProcesses());

  data_provider_.ProcessTraceEvents(response, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(GetGroupNames(data),
              ElementsAre("TPU:0", "XLA Ops", "TPU:1", "XLA Ops"));
  EXPECT_FALSE(data.groups[0].expanded);
  EXPECT_TRUE(data.groups[2].expanded);
}

TEST_F(DataProviderPackedTest,
       ProcessPrepackedStreamedTraceEventsAppliesSavedExpandedStates) {
  xprof::TraceDataResponse header;
  AddProtoProcess(header, 1, "TPU:0", {{1, kXlaOps}});
  AddProtoProcess(header, 2, "TPU:1", {{1, kXlaOps}});
  const std::unique_ptr<StagedPackedTrack> first_ops = MakeSingleOpStagedTrack(
      1, 1, TrackKind::kSync, 100'000'000ULL, 50'000'000ULL);
  const std::unique_ptr<StagedPackedTrack> second_ops = MakeSingleOpStagedTrack(
      2, 1, TrackKind::kSync, 100'000'000ULL, 50'000'000ULL);
  const std::vector<StagedPackedTrack*> staged_complete = {first_ops.get(),
                                                           second_ops.get()};
  timeline_.set_saved_expanded_states(
      CreateSavedExpandedStatesOfTwoProcesses());

  data_provider_.ProcessPrepackedStreamedTraceEvents(
      header, {"", "op"}, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, /*prepacked_counters=*/{},
      /*release_header_metadata=*/[] {}, /*release_input_buffers=*/[] {},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(GetGroupNames(data),
              ElementsAre("TPU:0", "XLA Ops", "TPU:1", "XLA Ops"));
  EXPECT_FALSE(data.groups[0].expanded);
  EXPECT_TRUE(data.groups[2].expanded);
}

TEST_F(DataProviderPackedTest,
       PrepackedFinalCommitAppliesExpandedStateSavedDuringProgressiveLoad) {
  xprof::TraceDataResponse header;
  AddProtoProcess(header, 1, "TPU:0", {{1, kXlaOps}});
  AddProtoProcess(header, 2, "TPU:1", {{1, kXlaOps}});
  const std::unique_ptr<StagedPackedTrack> first_ops = MakeSingleOpStagedTrack(
      1, 1, TrackKind::kSync, 100'000'000ULL, 50'000'000ULL);
  const std::unique_ptr<StagedPackedTrack> second_ops = MakeSingleOpStagedTrack(
      2, 1, TrackKind::kSync, 100'000'000ULL, 50'000'000ULL);
  const std::vector<StagedPackedTrack*> staged_complete = {first_ops.get(),
                                                           second_ops.get()};
  std::vector<std::string> interned_strings = {"", "op"};
  std::vector<CounterEvent> counters;
  // Both processes fit in the viewport when they are expanded.
  timeline_.set_tracks_window_height_for_test(140.0f);

  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, counters, /*full_timespan=*/std::nullopt,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  // The progressive snapshot keeps only the first process expanded.
  ASSERT_THAT(GetGroupNames(timeline_.timeline_data()),
              ElementsAre("TPU:0", "XLA Ops", "TPU:1", "XLA Ops"));
  ASSERT_FALSE(timeline_.timeline_data().groups[2].expanded);
  // The user expands "TPU:1" and collapses it again: it is in the same state
  // as in the snapshot, but this state is saved now.
  timeline_.set_saved_expanded_states(
      {{{{kProcessNestingLevel, "TPU:1", ""}, /*is_async=*/false}, false}});
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.ProcessPrepackedStreamedTraceEvents(
      header, std::move(interned_strings), staged_complete,
      /*staged_async_tracks=*/{}, /*async_pids=*/{}, std::move(counters),
      /*release_header_metadata=*/[] {}, /*release_input_buffers=*/[] {},
      timeline_, /*visible_range_from_url=*/std::nullopt);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(GetGroupNames(data),
              ElementsAre("TPU:0", "XLA Ops", "TPU:1", "XLA Ops"));
  EXPECT_TRUE(data.groups[0].expanded);
  // By default the final commit would expand "TPU:1" to fill the viewport.
  EXPECT_FALSE(data.groups[2].expanded);
}

TEST_F(DataProviderPackedTest, FusedSelfTimePartialOverlap) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "parent", "nested_child", "partial_overlap"});
  AddProtoProcess(resp, 1, "", {{1, "T1"}});

  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  s->add_deltas(100ULL * 1000000ULL);
  s->add_durations(200ULL * 1000000ULL);
  s->add_name_refs(1);
  s->add_deltas(20ULL * 1000000ULL);
  s->add_durations(50ULL * 1000000ULL);
  s->add_name_refs(2);
  s->add_deltas(80ULL * 1000000ULL);
  s->add_durations(150ULL * 1000000ULL);
  s->add_name_refs(3);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& d = timeline_.timeline_data();
  AssertTimelineDataInvariants(d);
  ASSERT_EQ(d.total_events(), 3u);
  EXPECT_NEAR(d.GetEntrySelfTime(0), 150.0, 1e-6);
  EXPECT_NEAR(d.GetEntrySelfTime(1), 50.0, 1e-6);
  EXPECT_NEAR(d.GetEntrySelfTime(2), 150.0, 1e-6);
}

TEST_F(DataProviderPackedTest, AsyncTrackPairingAndOrder) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("AsyncTrackA");
  resp.add_interned_strings("AsyncTrackB");
  xprof::TraceEventSeries* sa = resp.add_async_events();
  sa->mutable_metadata()->set_process_id(1);
  sa->mutable_metadata()->set_name_ref(1);
  sa->add_deltas(100ULL * 1000000ULL);
  sa->add_durations(0);
  sa->add_event_metadata()->set_flow_id(1);
  sa->add_deltas(40ULL * 1000000ULL);
  sa->add_durations(0);
  sa->add_event_metadata()->set_flow_id(1);

  xprof::TraceEventSeries* sb = resp.add_async_events();
  sb->mutable_metadata()->set_process_id(1);
  sb->mutable_metadata()->set_name_ref(2);
  sb->add_deltas(110ULL * 1000000ULL);
  sb->add_durations(30ULL * 1000000ULL);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  EXPECT_THAT(GetGroupNames(data),
              ElementsAre("Process_1", "AsyncTrackA", "AsyncTrackB"));
  ASSERT_EQ(data.total_events(), 2u);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 100.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 40.0);
  EXPECT_EQ(data.EntryLevel(0), 0);
  EXPECT_DOUBLE_EQ(data.EntryStartUs(1), 110.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 30.0);
  EXPECT_EQ(data.EntryLevel(1), 1);
}

TEST_F(DataProviderPackedTest, CounterTrackMinMaxAndDelta) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "MemBw"});
  xprof::TraceEventSeries* cs = resp.add_counter_events();
  cs->mutable_metadata()->set_process_id(1);
  cs->mutable_metadata()->set_name_ref(1);
  cs->add_deltas(100ULL * 1000000ULL);
  cs->add_event_metadata()->set_counter_value_double(5.5);
  cs->add_deltas(50ULL * 1000000ULL);
  cs->add_event_metadata()->set_counter_value_uint64(42);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  AssertTimelineDataInvariants(timeline_.timeline_data());
  const CounterData& cnt =
      timeline_.timeline_data().counter_data_by_group_index.at(1);
  EXPECT_DOUBLE_EQ(cnt.min_value, 5.5);
  EXPECT_DOUBLE_EQ(cnt.max_value, 42.0);
  EXPECT_THAT(cnt.timestamps, ElementsAre(DoubleEq(100.0), DoubleEq(150.0)));
  EXPECT_THAT(cnt.values, ElementsAre(DoubleEq(5.5), DoubleEq(42.0)));
}

TEST_F(DataProviderPackedTest, FlowEndpointByValueAndLevelClamp) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("src");
  resp.add_interned_strings("dst");
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  s->add_deltas(100ULL * 1000000ULL);
  s->add_durations(20ULL * 1000000ULL);
  s->add_name_refs(1);
  s->add_event_metadata()->set_flow_id(99);
  s->add_deltas(5ULL * 1000000ULL);
  s->add_durations(10ULL * 1000000ULL);
  s->add_name_refs(2);
  s->add_event_metadata()->set_flow_id(99);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  AssertTimelineDataInvariants(timeline_.timeline_data());
  ASSERT_EQ(timeline_.timeline_data().flow_lines.size(), 1u);
  EXPECT_EQ(timeline_.timeline_data().flow_lines[0].source_level, 0);
  EXPECT_EQ(timeline_.timeline_data().flow_lines[0].target_level, 1);
}

TEST_F(DataProviderPackedTest,
       AsyncProcessSameTidDoesNotOverwriteSyncThreadFlowLevelInterleaved) {
  const std::vector<TraceEvent> flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Async Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 55, "SyncThread55"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 55, "1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 56, "SyncThread56"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 56, "2"),
      // Sync event on tid 55 (level 0):
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "SyncOp55",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = false},
      // Interleaved sync event on tid 56 (level 1) spanning across both flow
      // timestamps [50.0, 350.0]:
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 56,
       .name = "InterleavedOp56",
       .ts = 50.0,
       .dur = 300.0,
       .is_async = false},
      // Async event on tid 55 (level 2) to trigger PopulateAsyncProcessTrack:
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "AsyncOp55",
       .ts = 200.0,
       .dur = 50.0,
       .is_async = true},
  };

  const std::vector<TraceEvent> flow_events = {
      {.ph = Phase::kFlowStart,
       .pid = 1,
       .tid = 55,
       .name = "Flow_1",
       .ts = 120.0,
       .id = "f1",
       .category = tsl::profiler::ContextType::kGeneric},
      {.ph = Phase::kFlowEnd,
       .pid = 1,
       .tid = 55,
       .name = "Flow_1",
       .ts = 220.0,
       .id = "f1",
       .category = tsl::profiler::ContextType::kGeneric},
  };

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Async Process");
  EXPECT_EQ(data.groups[1].name, "SyncThread55");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[2].name, "SyncThread56");
  EXPECT_EQ(data.groups[2].start_level, 1);
  EXPECT_EQ(data.groups[3].name, "AsyncOp55");
  EXPECT_EQ(data.groups[3].start_level, 2);

  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_ts, 120.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 220.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 2);
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoAsyncSameTidDoesNotOverwriteSyncThreadFlowLevel) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");                 // 0
  resp.add_interned_strings("Async Process");    // 1
  resp.add_interned_strings("SyncOp55");         // 2
  resp.add_interned_strings("InterleavedOp56");  // 3
  resp.add_interned_strings("AsyncOp55");        // 4

  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Async Process");
  xprof::Thread* thr55 = proc->add_threads();
  thr55->set_id(55);
  thr55->set_name("SyncThread55");
  thr55->set_sort_index(1);
  xprof::Thread* thr56 = proc->add_threads();
  thr56->set_id(56);
  thr56->set_name("SyncThread56");
  thr56->set_sort_index(2);

  // Sync event on tid 55 (level 0) with flow_id 99:
  xprof::TraceEventSeries* s55 = resp.add_complete_events();
  s55->mutable_metadata()->set_process_id(1);
  s55->mutable_metadata()->set_thread_id(55);
  s55->add_deltas(100ULL * 1000000ULL);
  s55->add_durations(50ULL * 1000000ULL);
  s55->add_name_refs(2);
  xprof::TraceEventMetadata* m55 = s55->add_event_metadata();
  m55->set_flow_id(99);
  m55->set_flow_category(
      static_cast<uint32_t>(tsl::profiler::ContextType::kGeneric));

  // Interleaved sync event on tid 56 (level 1) spanning [50.0, 350.0]:
  xprof::TraceEventSeries* s56 = resp.add_complete_events();
  s56->mutable_metadata()->set_process_id(1);
  s56->mutable_metadata()->set_thread_id(56);
  s56->add_deltas(50ULL * 1000000ULL);
  s56->add_durations(300ULL * 1000000ULL);
  s56->add_name_refs(3);

  // Second sync event on tid 55 (level 0) at 220us receiving flow_id 99, while
  // an async track also shares tid 55 at level 2:
  s55->add_deltas(120ULL * 1000000ULL);
  s55->add_durations(50ULL * 1000000ULL);
  s55->add_name_refs(2);
  xprof::TraceEventMetadata* m55_dst = s55->add_event_metadata();
  m55_dst->set_flow_id(99);
  m55_dst->set_flow_category(
      static_cast<uint32_t>(tsl::profiler::ContextType::kGeneric));

  // Async event sharing tid 55 (level 2) at 500us:
  xprof::TraceEventSeries* async_s = resp.add_async_events();
  async_s->mutable_metadata()->set_process_id(1);
  async_s->mutable_metadata()->set_thread_id(55);
  async_s->mutable_metadata()->set_name_ref(4);
  async_s->add_deltas(500ULL * 1000000ULL);
  async_s->add_durations(50ULL * 1000000ULL);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[1].name, "SyncThread55");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[2].name, "SyncThread56");
  EXPECT_EQ(data.groups[2].start_level, 1);
  EXPECT_EQ(data.groups[3].name, "AsyncOp55");
  EXPECT_EQ(data.groups[3].start_level, 2);

  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 0);
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoMpmdPreservesSortIndexAcrossIncrementalReloads) {
  auto build_mpmd_response =
      [](std::initializer_list<std::tuple<uint32_t, const char*, int64_t>>
             devices,
         uint64_t ts_us) {
        xprof::TraceDataResponse resp;
        resp.add_interned_strings("");
        resp.add_interned_strings("op");
        xprof::DetailItem* detail = resp.add_details();
        detail->set_name("mpmd_pipeline_view");
        detail->set_value(true);
        for (const auto& [pid, name, sort_idx] : devices) {
          xprof::Process* p = resp.mutable_metadata()->add_processes();
          p->set_id(pid);
          p->set_name(name);
          p->set_sort_index(sort_idx);
          xprof::Thread* t = p->add_threads();
          t->set_id(1);
          t->set_name(std::string(kXlaModules));
          xprof::TraceEventSeries* s = resp.add_complete_events();
          s->mutable_metadata()->set_process_id(pid);
          s->mutable_metadata()->set_thread_id(1);
          s->add_deltas(ts_us * 1000000ULL);
          s->add_durations(5ULL * 1000000ULL);
          s->add_name_refs(1);
        }
        return resp;
      };

  const xprof::TraceDataResponse initial_resp = build_mpmd_response(
      {{10, "Process 10", 0}, {20, "Process 20", 1}, {1, "Process 1", 2}},
      /*ts_us=*/10);
  data_provider_.ProcessTraceEvents(initial_resp, timeline_);
  ASSERT_THAT(GetProcessPids(timeline_.timeline_data()),
              ElementsAre(10, 20, 1));

  // Reload with Narrower/altered sort indices (e.g. Device 1 gets sort_index 0,
  // Device 10 gets sort_index 25). The original full-range sort indices must be
  // preserved.
  const xprof::TraceDataResponse reload_resp = build_mpmd_response(
      {{10, "Process 10", 25}, {20, "Process 20", 1}, {1, "Process 1", 0}},
      /*ts_us=*/20);
  data_provider_.ProcessTraceEvents(reload_resp, timeline_);
  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()),
              ElementsAre(10, 20, 1));
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoMpmdIdleTpuHiddenAndRankedStageKeptOnZoom) {
  auto add_process_and_threads =
      [](xprof::TraceDataResponse& resp, uint32_t pid, const char* name,
         int64_t sort_idx, bool add_xla_ops = false) {
        xprof::Process* p = resp.mutable_metadata()->add_processes();
        p->set_id(pid);
        p->set_name(name);
        p->set_sort_index(sort_idx);
        xprof::Thread* t1 = p->add_threads();
        t1->set_id(1);
        t1->set_name(std::string(kXlaModules));
        if (add_xla_ops) {
          xprof::Thread* t2 = p->add_threads();
          t2->set_id(2);
          t2->set_name(std::string(kXlaOps));
        }
      };
  auto add_complete_op = [](xprof::TraceDataResponse& resp, uint32_t pid,
                            uint32_t tid) {
    xprof::TraceEventSeries* s = resp.add_complete_events();
    s->mutable_metadata()->set_process_id(pid);
    s->mutable_metadata()->set_thread_id(tid);
    s->add_deltas(10ULL * 1000000ULL);
    s->add_durations(5ULL * 1000000ULL);
    s->add_name_refs(1);
  };

  // Load 1: Full load (K = 2).
  xprof::TraceDataResponse full_resp;
  full_resp.add_interned_strings("");
  full_resp.add_interned_strings("op");
  xprof::DetailItem* d1 = full_resp.add_details();
  d1->set_name("mpmd_pipeline_view");
  d1->set_value(true);
  add_process_and_threads(full_resp, 0, "Stage 0", 0);
  add_complete_op(full_resp, 0, 1);
  add_process_and_threads(full_resp, 1, "Stage 1", 1);
  add_complete_op(full_resp, 1, 1);
  add_process_and_threads(full_resp, 2, "Unranked Active TPU",
                          kMpmdUnrankedSortIndexBase + 2, /*add_xla_ops=*/true);
  add_complete_op(full_resp, 2, 2);
  add_process_and_threads(full_resp, 3, "Idle TPU",
                          kMpmdUnrankedSortIndexBase + 3);

  data_provider_.ProcessTraceEvents(full_resp, timeline_);
  EXPECT_THAT(GetGroupNames(timeline_.timeline_data()),
              ElementsAre("Stage 0", "XLA Modules", "Stage 1", "XLA Modules",
                          "Unranked Active TPU", "XLA Ops"));
  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()), ElementsAre(0, 1, 2));

  // Load 2: Zoomed-in load (K' = 1 < K = 2). Stage 1 has 0 events and incoming
  // index >= Base, but retains its ranked stage track. Unranked devices 2 and 3
  // have 0 events in the zoomed slice and are hidden.
  xprof::TraceDataResponse zoomed_resp;
  zoomed_resp.add_interned_strings("");
  zoomed_resp.add_interned_strings("op");
  xprof::DetailItem* d2 = zoomed_resp.add_details();
  d2->set_name("mpmd_pipeline_view");
  d2->set_value(true);
  add_process_and_threads(zoomed_resp, 0, "Stage 0", 0);
  add_complete_op(zoomed_resp, 0, 1);
  add_process_and_threads(zoomed_resp, 1, "Stage 1",
                          kMpmdUnrankedSortIndexBase + 1);
  add_process_and_threads(zoomed_resp, 2, "Unranked Active TPU",
                          kMpmdUnrankedSortIndexBase + 2, /*add_xla_ops=*/true);
  add_process_and_threads(zoomed_resp, 3, "Idle TPU",
                          kMpmdUnrankedSortIndexBase + 3);

  data_provider_.ProcessTraceEvents(zoomed_resp, timeline_);
  EXPECT_THAT(GetGroupNames(timeline_.timeline_data()),
              ElementsAre("Stage 0", "XLA Modules", "Stage 1", "XLA Modules"));
}

TEST_F(DataProviderPackedTest, FinalizeTimelineUpdateParityAcrossOverloads) {
  // 1. Empty response with full_timespan sets data_time_range on both
  // overloads.
  ParsedTraceEvents empty_parsed;
  empty_parsed.full_timespan = std::make_pair(1.0, 5.0);  // [1000us, 5000us]
  Timeline tl_parsed(palette_);
  DataProvider dp_parsed;
  dp_parsed.ProcessTraceEvents(empty_parsed, tl_parsed);

  xprof::TraceDataResponse empty_proto;
  empty_proto.set_full_timespan_start_ps(1ULL * 1000000000ULL);
  empty_proto.set_full_timespan_end_ps(5ULL * 1000000000ULL);
  Timeline tl_proto(palette_);
  DataProvider dp_proto;
  dp_proto.ProcessTraceEvents(empty_proto, tl_proto);

  EXPECT_DOUBLE_EQ(tl_parsed.data_time_range().start(),
                   tl_proto.data_time_range().start());
  EXPECT_DOUBLE_EQ(tl_parsed.data_time_range().end(),
                   tl_proto.data_time_range().end());
  EXPECT_DOUBLE_EQ(tl_proto.data_time_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(tl_proto.data_time_range().end(), 5000.0);

  // 2. Non-empty response with visible_range_from_url and full_timespan sets
  // fetched_data_time_range, visible_range, and data_time_range identically.
  ParsedTraceEvents non_empty_parsed;
  non_empty_parsed.flame_events = {
      CreateProcessEvent(1, "P1"),
      CreateThreadEvent(1, 1, "T1"),
      CreateCompleteEvent(1, 1, "Op", 100.0, 50.0),
  };
  non_empty_parsed.visible_range_from_url =
      std::make_pair(0.11, 0.14);  // [110us, 140us]
  non_empty_parsed.full_timespan = std::make_pair(0.05, 0.50);
  dp_parsed.ProcessTraceEvents(non_empty_parsed, tl_parsed);

  xprof::TraceDataResponse non_empty_proto;
  non_empty_proto.add_interned_strings("");
  non_empty_proto.add_interned_strings("Op");
  non_empty_proto.set_full_timespan_start_ps(50ULL * 1000000ULL);
  non_empty_proto.set_full_timespan_end_ps(500ULL * 1000000ULL);
  xprof::Process* p = non_empty_proto.mutable_metadata()->add_processes();
  p->set_id(1);
  p->set_name("P1");
  xprof::Thread* t = p->add_threads();
  t->set_id(1);
  t->set_name("T1");
  xprof::TraceEventSeries* s = non_empty_proto.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  s->add_deltas(100ULL * 1000000ULL);
  s->add_durations(50ULL * 1000000ULL);
  s->add_name_refs(1);
  dp_proto.ProcessTraceEvents(non_empty_proto, tl_proto,
                              std::make_pair(0.11, 0.14));

  EXPECT_DOUBLE_EQ(tl_parsed.fetched_data_time_range().start(),
                   tl_proto.fetched_data_time_range().start());
  EXPECT_DOUBLE_EQ(tl_parsed.fetched_data_time_range().end(),
                   tl_proto.fetched_data_time_range().end());
  EXPECT_DOUBLE_EQ(tl_parsed.visible_range().start(),
                   tl_proto.visible_range().start());
  EXPECT_DOUBLE_EQ(tl_parsed.visible_range().end(),
                   tl_proto.visible_range().end());
  EXPECT_DOUBLE_EQ(tl_parsed.data_time_range().start(),
                   tl_proto.data_time_range().start());
  EXPECT_DOUBLE_EQ(tl_parsed.data_time_range().end(),
                   tl_proto.data_time_range().end());
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoPopulatesDenseGroupIdsOnCompleteAndAsyncEvents) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "SyncOp", "AsyncOp"});
  AddProtoProcess(resp, 1, "Host", {{1, "T1"}});

  // Complete event with dense group_id = 42 and serial = 1001.
  xprof::TraceEventSeries* cs = resp.add_complete_events();
  cs->mutable_metadata()->set_process_id(1);
  cs->mutable_metadata()->set_thread_id(1);
  cs->add_deltas(100ULL * 1000000ULL);
  cs->add_durations(50ULL * 1000000ULL);
  cs->add_name_refs(1);
  xprof::TraceEventMetadata* cm = cs->add_event_metadata();
  cm->set_group_id(42);
  cm->set_serial(1001);

  // Paired async event where group_id = 99 is supplied on the end event.
  xprof::TraceEventSeries* as = resp.add_async_events();
  as->mutable_metadata()->set_process_id(1);
  as->mutable_metadata()->set_name_ref(2);
  as->add_deltas(200ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* am_begin = as->add_event_metadata();
  am_begin->set_flow_id(7);
  am_begin->set_serial(2002);
  as->add_deltas(40ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* am_end = as->add_event_metadata();
  am_end->set_flow_id(7);
  am_end->set_group_id(99);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 2u);

  const absl::flat_hash_map<std::string, std::string> sync_args =
      data.GetEntryArgs(0);
  ASSERT_NE(sync_args.find("group_id"), sync_args.end());
  EXPECT_EQ(sync_args.at("group_id"), "42");
  ASSERT_NE(sync_args.find("uid"), sync_args.end());
  EXPECT_EQ(sync_args.at("uid"), "1001");

  const absl::flat_hash_map<std::string, std::string> async_args =
      data.GetEntryArgs(1);
  ASSERT_NE(async_args.find("group_id"), async_args.end());
  EXPECT_EQ(async_args.at("group_id"), "99");
  ASSERT_NE(async_args.find("uid"), async_args.end());
  EXPECT_EQ(async_args.at("uid"), "2002");
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoDecodesSparseMetadataAndRleGroupIds) {
  xprof::TraceDataResponse response;
  AddInternedStrings(response, {"", "Group1Op", "Group2FlowOp", "AsyncTrack",
                                "fusion_op.1", "main_mod(1)"});
  AddProtoProcess(response, 1, "host0 /device:TPU:0", {{10, "Stream #0"}});

  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(10);
  // Event 0: Group 1, at 100us, no sparse metadata
  series->add_deltas(100ULL * 1000000ULL);
  series->add_durations(20ULL * 1000000ULL);
  series->add_name_refs(1);
  // Event 1: Group 2, at 200us, sparse metadata (serial=42, flow=7, HLO refs)
  series->add_deltas(100ULL * 1000000ULL);
  series->add_durations(30ULL * 1000000ULL);
  series->add_name_refs(2);
  series->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* meta = series->add_event_metadata();
  meta->set_serial(42);
  meta->set_flow_id(7);
  meta->set_hlo_op_ref(4);
  meta->set_hlo_module_ref(5);

  series->add_group_id_run_values(1);
  series->add_group_id_run_lengths(1);
  series->add_group_id_run_values(2);
  series->add_group_id_run_lengths(1);

  // Async Begin/End pair with RLE group_id = 3 and HLO refs on End (L5-6).
  xprof::TraceEventSeries* async_series = response.add_async_events();
  async_series->mutable_metadata()->set_process_id(1);
  async_series->mutable_metadata()->set_name_ref(3);
  async_series->add_deltas(300ULL * 1000000ULL);
  async_series->add_durations(0);
  async_series->add_event_metadata_indices(0);
  async_series->add_event_metadata()->set_flow_id(99);
  async_series->add_deltas(50ULL * 1000000ULL);
  async_series->add_durations(0);
  async_series->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* async_end = async_series->add_event_metadata();
  async_end->set_flow_id(99);
  async_end->set_serial(88);
  async_end->set_hlo_op_ref(4);
  async_end->set_hlo_module_ref(5);
  async_series->add_group_id_run_values(3);
  async_series->add_group_id_run_lengths(2);

  data_provider_.ProcessTraceEvents(response, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 3u);

  const absl::flat_hash_map<std::string, std::string> ev0_args =
      data.GetEntryArgs(0);
  EXPECT_EQ(ev0_args.at("group_id"), "1");
  EXPECT_EQ(ev0_args.find("uid"), ev0_args.end());
  EXPECT_EQ(data.serial_present_runs.runs().size(), 1u);
  EXPECT_TRUE(data.HasSerial(0));
  EXPECT_TRUE(data.HasSerial(1));
  EXPECT_TRUE(data.HasSerial(2));

  EventData selected_ev0;
  timeline_.set_event_callback([&](absl::string_view, const EventData& detail) {
    selected_ev0 = detail;
  });
  timeline_.RevealEvent(0);
  ASSERT_TRUE(selected_ev0.contains(kEventSelectedUid));
  EXPECT_EQ(std::any_cast<std::string>(selected_ev0.at(kEventSelectedUid)),
            "0");

  const absl::flat_hash_map<std::string, std::string> ev1_args =
      data.GetEntryArgs(1);
  EXPECT_EQ(ev1_args.at("group_id"), "2");
  EXPECT_EQ(ev1_args.at("uid"), "42");
  EXPECT_EQ(ev1_args.at("hlo_op"), "fusion_op.1");
  EXPECT_EQ(ev1_args.at("hlo_module"), "main_mod(1)");
  EXPECT_EQ(data.flow_ids_by_event_index.at(1), 7ULL);

  const absl::flat_hash_map<std::string, std::string> async_args =
      data.GetEntryArgs(2);
  EXPECT_EQ(async_args.at("group_id"), "3");
  EXPECT_EQ(async_args.at("uid"), "88");
  EXPECT_EQ(async_args.at("hlo_op"), "fusion_op.1");
  EXPECT_EQ(async_args.at("hlo_module"), "main_mod(1)");
}

TEST_F(DataProviderPackedTest, SelectionPreservesZeroAndCollidingSerials) {
  xprof::TraceDataResponse response;
  AddInternedStrings(response, {"", "unique", "parent", "child"});
  AddProtoProcess(response, 1, "device", {{1, "TraceMe"}});
  // The first event at each timestamp has serial zero, so only the child
  // needs an entry in the sparse metadata on the wire.
  xprof::TraceEventSeries* series = AddProtoCompleteSeries(
      response, 1, 1, /*name_ref=*/0, {1'100'000'000, 400'000'000, 0},
      {200'000'000, 200'000'000, 100'000'000});
  series->add_name_refs(1);
  series->add_name_refs(2);
  series->add_name_refs(3);
  series->add_event_metadata_indices(2);
  series->add_event_metadata()->set_serial(1);
  ASSERT_TRUE(data_provider_.ProcessCompressedTraceEvents(
      CompressWire(response.SerializeAsString()), timeline_));
  std::vector<EventData> selections;
  timeline_.set_event_callback(
      [&](absl::string_view type, const EventData& detail) {
        if (type == kEventSelected) selections.push_back(detail);
      });

  timeline_.RevealEvent(0);
  timeline_.RevealEvent(1);
  timeline_.RevealEvent(2);

  const auto has_selection = [](const char* name, const char* uid) {
    return AllOf(Contains(Pair("name", AnyWith<std::string>(name))),
                 Contains(Pair("uid", AnyWith<std::string>(uid))));
  };
  EXPECT_THAT(selections, ElementsAre(has_selection("unique", "0"),
                                      has_selection("parent", "0"),
                                      has_selection("child", "1")));
}

TEST_F(DataProviderPackedTest, SelectionKeepsInlineArgsWithoutInventingUid) {
  TraceEvent event = CreateCompleteEvent(1, 1, "trace_value");
  event.args["value_0"] = "42";
  ParsedTraceEvents trace;
  trace.flame_events = {CreateProcessEvent(1, "device"),
                        CreateThreadEvent(1, 1, "TraceMe"), event};
  data_provider_.ProcessTraceEvents(trace, timeline_);
  EventData selected;
  timeline_.set_event_callback(
      [&](absl::string_view type, const EventData& detail) {
        if (type == kEventSelected) selected = detail;
      });

  timeline_.RevealEvent(0);

  EXPECT_FALSE(selected.contains(kEventSelectedUid));
  const auto has_value = Contains(Pair("value_0", AnyWith<std::string>("42")));
  EXPECT_THAT(selected, Contains(Pair("args", AnyWith<EventData>(has_value))));
}

TEST_F(DataProviderPackedTest, SparseAndDenseMetadataParity) {
  xprof::TraceDataResponse sparse_resp;
  sparse_resp.add_interned_strings("");
  sparse_resp.add_interned_strings("op0");
  sparse_resp.add_interned_strings("op1");
  sparse_resp.add_interned_strings("fusion_op");
  sparse_resp.add_interned_strings("module_a(1)");
  xprof::TraceEventSeries* s1 = sparse_resp.add_complete_events();
  s1->mutable_metadata()->set_process_id(1);
  s1->mutable_metadata()->set_thread_id(1);
  s1->add_deltas(100ULL * 1000000ULL);
  s1->add_durations(10ULL * 1000000ULL);
  s1->add_name_refs(1);
  s1->add_deltas(20ULL * 1000000ULL);
  s1->add_durations(10ULL * 1000000ULL);
  s1->add_name_refs(2);
  s1->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* sm = s1->add_event_metadata();
  sm->set_serial(77);
  sm->set_hlo_op_ref(3);
  sm->set_hlo_module_ref(4);
  s1->add_group_id_run_values(-1);
  s1->add_group_id_run_lengths(1);
  s1->add_group_id_run_values(5);
  s1->add_group_id_run_lengths(1);

  xprof::TraceDataResponse dense_resp = sparse_resp;
  xprof::TraceEventSeries* d1 = dense_resp.mutable_complete_events(0);
  d1->clear_event_metadata_indices();
  d1->clear_event_metadata();
  d1->clear_group_id_run_values();
  d1->clear_group_id_run_lengths();
  d1->add_event_metadata();
  xprof::TraceEventMetadata* dm = d1->add_event_metadata();
  dm->set_serial(77);
  dm->set_group_id(5);
  dm->set_hlo_op_ref(3);
  dm->set_hlo_module_ref(4);

  Timeline tl_sparse(palette_), tl_dense(palette_);
  DataProvider dp_sparse, dp_dense;
  dp_sparse.ProcessTraceEvents(sparse_resp, tl_sparse);
  dp_dense.ProcessTraceEvents(dense_resp, tl_dense);
  AssertTimelineDataInvariants(tl_dense.timeline_data());
  ExpectPackedTimelineParity(tl_sparse.timeline_data(),
                             tl_dense.timeline_data());
  ASSERT_EQ(tl_sparse.timeline_data().total_events(), 2u);
  EXPECT_EQ(tl_sparse.timeline_data().non_zero_uids_by_event_index,
            tl_dense.timeline_data().non_zero_uids_by_event_index);
  EXPECT_EQ(tl_sparse.timeline_data().sparse_entry_group_ids,
            tl_dense.timeline_data().sparse_entry_group_ids);
  EXPECT_EQ(tl_sparse.timeline_data().non_zero_uids_by_event_index.Find(1u),
            77u);
  ASSERT_EQ(tl_sparse.timeline_data().sparse_entry_group_ids.runs().size(), 1u);
  EXPECT_EQ(tl_sparse.timeline_data().sparse_entry_group_ids.runs()[0].group_id,
            5);
  EXPECT_EQ(tl_sparse.timeline_data().GetEntryHloOp(1), "fusion_op");
  EXPECT_EQ(tl_sparse.timeline_data().GetEntryHloModule(1), "module_a(1)");
}

TEST_F(DataProviderPackedTest, XChunkShapeDenseMetadataNoRleNoIndices) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");            // 0
  resp.add_interned_strings("Kernel0");     // 1
  resp.add_interned_strings("Kernel1");     // 2
  resp.add_interned_strings("custom_op");   // 3
  resp.add_interned_strings("custom_mod");  // 4

  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  // Event 0: empty dense metadata
  s->add_deltas(50ULL * 1000000ULL);
  s->add_durations(10ULL * 1000000ULL);
  s->add_name_refs(1);
  s->add_event_metadata();
  // Event 1: positional dense metadata (no event_metadata_indices, no RLE)
  s->add_deltas(20ULL * 1000000ULL);
  s->add_durations(10ULL * 1000000ULL);
  s->add_name_refs(2);
  xprof::TraceEventMetadata* m1 = s->add_event_metadata();
  m1->set_serial(333);
  m1->set_flow_id(19);
  m1->set_group_id(14);
  m1->set_hlo_op_ref(3);
  m1->set_hlo_module_ref(4);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 2u);
  const absl::flat_hash_map<std::string, std::string> args0 =
      data.GetEntryArgs(0);
  EXPECT_FALSE(args0.contains("group_id"));
  const absl::flat_hash_map<std::string, std::string> args1 =
      data.GetEntryArgs(1);
  EXPECT_EQ(args1.at("uid"), "333");
  EXPECT_EQ(args1.at("group_id"), "14");
  EXPECT_EQ(args1.at("hlo_op"), "custom_op");
  EXPECT_EQ(args1.at("hlo_module"), "custom_mod");
  EXPECT_EQ(data.flow_ids_by_event_index.at(1), 19ULL);
}

TEST_F(DataProviderPackedTest,
       ProtoAsyncEventsCharacterizeMergedPairsAndUnclosedEvents) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");            // 0
  resp.add_interned_strings("AsyncTrack");  // 1
  resp.set_full_timespan_start_ps(0);
  resp.set_full_timespan_end_ps(500ULL * 1000000ULL);

  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Host");

  xprof::TraceEventSeries* as = resp.add_async_events();
  as->mutable_metadata()->set_process_id(1);
  as->mutable_metadata()->set_name_ref(1);

  // Pair 0 (flow_id = 10): begin has group_id = 11, end has group_id = 22 ->
  // begin's group_id (11) is retained.
  as->add_deltas(100ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m0_begin = as->add_event_metadata();
  m0_begin->set_flow_id(10);
  m0_begin->set_group_id(11);
  as->add_deltas(20ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m0_end = as->add_event_metadata();
  m0_end->set_flow_id(10);
  m0_end->set_group_id(22);

  // Pair 1 (flow_id = 20): begin is ungrouped, end has group_id = 33 ->
  // end's group_id (33) is merged onto the entry.
  as->add_deltas(80ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m1_begin = as->add_event_metadata();
  m1_begin->set_flow_id(20);
  as->add_deltas(20ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m1_end = as->add_event_metadata();
  m1_end->set_flow_id(20);
  m1_end->set_group_id(33);

  // Pair 2 (flow_id = 30): neither begin nor end has a group_id -> ungrouped.
  as->add_deltas(80ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m2_begin = as->add_event_metadata();
  m2_begin->set_flow_id(30);
  as->add_deltas(20ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m2_end = as->add_event_metadata();
  m2_end->set_flow_id(30);

  // Event 3 (flow_id = 40): unclosed async begin with group_id = 55 ->
  // completed to trace end with group_id (55) preserved.
  as->add_deltas(80ULL * 1000000ULL);
  as->add_durations(0);
  xprof::TraceEventMetadata* m3_unclosed = as->add_event_metadata();
  m3_unclosed->set_flow_id(40);
  m3_unclosed->set_group_id(55);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 4u);

  const absl::flat_hash_map<std::string, std::string> args0 =
      data.GetEntryArgs(0);
  ASSERT_TRUE(args0.contains("group_id"));
  EXPECT_EQ(args0.at("group_id"), "11");

  const absl::flat_hash_map<std::string, std::string> args1 =
      data.GetEntryArgs(1);
  ASSERT_TRUE(args1.contains("group_id"));
  EXPECT_EQ(args1.at("group_id"), "33");

  const absl::flat_hash_map<std::string, std::string> args2 =
      data.GetEntryArgs(2);
  EXPECT_FALSE(args2.contains("group_id"));

  const absl::flat_hash_map<std::string, std::string> args3 =
      data.GetEntryArgs(3);
  ASSERT_TRUE(args3.contains("group_id"));
  EXPECT_EQ(args3.at("group_id"), "55");
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(3), 100.0);
}

TEST_F(DataProviderPackedTest,
       ProtoGroupIdZeroIsPresentFromRleAndAbsentFromDenseMetadata) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "RleOp", "DenseOp"});
  AddProtoProcess(resp, 1, "Host", {{1, "T1"}, {2, "T2"}});

  // Series 0 (T1): RLE group_id_run_values = [0, -1] -> event 0 has group_id 0,
  // event 1 is ungrouped.
  xprof::TraceEventSeries* rle_series = resp.add_complete_events();
  rle_series->mutable_metadata()->set_process_id(1);
  rle_series->mutable_metadata()->set_thread_id(1);
  rle_series->add_deltas(10ULL * 1000000ULL);
  rle_series->add_durations(5ULL * 1000000ULL);
  rle_series->add_name_refs(1);
  rle_series->add_deltas(10ULL * 1000000ULL);
  rle_series->add_durations(5ULL * 1000000ULL);
  rle_series->add_name_refs(1);
  rle_series->add_group_id_run_values(0);
  rle_series->add_group_id_run_lengths(1);
  rle_series->add_group_id_run_values(-1);
  rle_series->add_group_id_run_lengths(1);

  // Series 1 (T2): positional dense metadata with group_id = 0 (proto3 default
  // scalar, no RLE) -> treated as ungrouped (absent).
  xprof::TraceEventSeries* dense_series = resp.add_complete_events();
  dense_series->mutable_metadata()->set_process_id(1);
  dense_series->mutable_metadata()->set_thread_id(2);
  dense_series->add_deltas(30ULL * 1000000ULL);
  dense_series->add_durations(5ULL * 1000000ULL);
  dense_series->add_name_refs(2);
  xprof::TraceEventMetadata* dm = dense_series->add_event_metadata();
  dm->set_group_id(0);
  dm->set_serial(999);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 3u);

  const absl::flat_hash_map<std::string, std::string> args_rle_zero =
      data.GetEntryArgs(0);
  ASSERT_TRUE(args_rle_zero.contains("group_id"));
  EXPECT_EQ(args_rle_zero.at("group_id"), "0");

  const absl::flat_hash_map<std::string, std::string> args_rle_neg_one =
      data.GetEntryArgs(1);
  EXPECT_FALSE(args_rle_neg_one.contains("group_id"));

  const absl::flat_hash_map<std::string, std::string> args_dense_zero =
      data.GetEntryArgs(2);
  EXPECT_FALSE(args_dense_zero.contains("group_id"));
  EXPECT_EQ(args_dense_zero.at("uid"), "999");
}

TEST_F(DataProviderPackedTest,
       ProcessSerializedTraceEventsHandlesWireStreamingFlowsAndUnclosedAsync) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp,
                     {"", "Step_0", "Step_1", "OpSrc", "OpDst", "AsyncCh"});
  AddProtoProcess(resp, 1, "Host /device:TPU:0", {{1, "Steps"}, {2, kXlaOps}});

  // Single-level Steps track (exercises T7 single-level CSR iota fast path).
  xprof::TraceEventSeries* steps = resp.add_complete_events();
  steps->mutable_metadata()->set_process_id(1);
  steps->mutable_metadata()->set_thread_id(1);
  steps->add_deltas(100ULL * 1000000ULL);
  steps->add_durations(200ULL * 1000000ULL);
  steps->add_name_refs(1);
  steps->add_deltas(200ULL * 1000000ULL);
  steps->add_durations(200ULL * 1000000ULL);
  steps->add_name_refs(2);

  // XLA Ops with flow_id = 77 and end at 900us (exercises T6 fused max_end_ps
  // when full_timespan_end_ps is unset and N19 flow_line_ranges_by_flow_id).
  xprof::TraceEventSeries* ops = resp.add_complete_events();
  ops->mutable_metadata()->set_process_id(1);
  ops->mutable_metadata()->set_thread_id(2);
  ops->add_deltas(150ULL * 1000000ULL);
  ops->add_durations(50ULL * 1000000ULL);
  ops->add_name_refs(3);
  ops->add_event_metadata_indices(0);
  xprof::TraceEventMetadata* m_src = ops->add_event_metadata();
  m_src->set_flow_id(77);
  ops->add_deltas(650ULL * 1000000ULL);
  ops->add_durations(100ULL * 1000000ULL);  // Ends at 900us.
  ops->add_name_refs(4);
  ops->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* m_dst = ops->add_event_metadata();
  m_dst->set_flow_id(77);

  // Unclosed async event starting at 400us -> must extend to max_end_ps
  // (900us -> duration 500us).
  xprof::TraceEventSeries* async_s = resp.add_async_events();
  async_s->mutable_metadata()->set_process_id(1);
  async_s->mutable_metadata()->set_name_ref(5);
  async_s->add_deltas(400ULL * 1000000ULL);
  async_s->add_durations(0);
  async_s->add_event_metadata()->set_flow_id(500);

  std::string serialized;
  ASSERT_TRUE(resp.SerializeToString(&serialized));
  ASSERT_TRUE(
      data_provider_.ProcessSerializedTraceEvents(serialized, timeline_));

  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.total_events(), 5u);
  // Protobuf path uses sparse columns and flow_line_ranges_by_flow_id.
  EXPECT_TRUE(data.entry_self_times.empty());
  EXPECT_TRUE(data.entry_hlo_op_indices.empty());
  EXPECT_TRUE(data.entry_hlo_module_indices.empty());
  EXPECT_TRUE(data.flow_lines_by_flow_id.empty());
  ASSERT_TRUE(data.flow_line_ranges_by_flow_id.contains(77ULL));
  EXPECT_EQ(data.flow_line_ranges_by_flow_id.at(77ULL).begin, 0u);
  EXPECT_EQ(data.flow_line_ranges_by_flow_id.at(77ULL).end, 1u);

  // Unclosed async event at index 4 must have duration 900 - 400 = 500us.
  EXPECT_DOUBLE_EQ(data.EntryStartUs(4), 400.0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(4), 500.0);
}

TEST_F(DataProviderPackedTest,
       ProcessSerializedTraceEventsUnclosedAsyncUsesProvisionalEndOrReruns) {
  auto build_response = [](bool set_full_timespan_end) {
    xprof::TraceDataResponse resp;
    resp.add_interned_strings("");
    resp.add_interned_strings("CompleteOp");
    resp.add_interned_strings("AsyncOp");
    if (set_full_timespan_end) {
      resp.set_full_timespan_start_ps(0);
      resp.set_full_timespan_end_ps(1200ULL * 1000000ULL);
    }

    xprof::Process* p = resp.mutable_metadata()->add_processes();
    p->set_id(1);
    p->set_name("Async Device 0");
    xprof::Thread* t = p->add_threads();
    t->set_id(1);
    t->set_name("Stream 0");

    xprof::TraceEventSeries* complete = resp.add_complete_events();
    complete->mutable_metadata()->set_process_id(1);
    complete->mutable_metadata()->set_thread_id(1);
    complete->add_deltas(200ULL * 1000000ULL);
    complete->add_durations(600ULL * 1000000ULL);  // Ends at 800us.
    complete->add_name_refs(1);

    xprof::TraceEventSeries* async_s = resp.add_async_events();
    async_s->mutable_metadata()->set_process_id(1);
    async_s->mutable_metadata()->set_name_ref(2);
    async_s->add_deltas(300ULL * 1000000ULL);
    async_s->add_durations(0);
    async_s->add_event_metadata()->set_flow_id(999);
    return resp;
  };

  // Case 1: full_timespan_end_ps (1200us) >= max_complete_end_ps (800us), so
  // provisional_end_us (1200us) is used in a single pass without rerun.
  {
    xprof::TraceDataResponse resp = build_response(true);
    std::string serialized;
    ASSERT_TRUE(resp.SerializeToString(&serialized));
    ASSERT_TRUE(data_provider_.ProcessSerializedTraceEvents(
        std::move(serialized), timeline_));
    const FlameChartTimelineData& data = timeline_.timeline_data();
    ASSERT_EQ(data.total_events(), 2u);
    EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 900.0);
  }

  // Case 2: full_timespan_end_ps is unset, so max_complete_end_ps (800us) >
  // provisional_end_us (300us) triggers exact trace_end_us = 800us (dur 500us).
  {
    DataProvider fresh_provider;
    Timeline fresh_timeline(palette_);
    xprof::TraceDataResponse resp = build_response(false);
    std::string serialized;
    ASSERT_TRUE(resp.SerializeToString(&serialized));
    ASSERT_TRUE(fresh_provider.ProcessSerializedTraceEvents(
        std::move(serialized), fresh_timeline));
    const FlameChartTimelineData& data = fresh_timeline.timeline_data();
    ASSERT_EQ(data.total_events(), 2u);
    EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 500.0);
  }
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoDecodesCounterEventStatsRef) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "Bandwidth Utilization", "hbm_bw_utilization"});
  AddProtoProcess(resp, 1, "Device 0");

  xprof::TraceEventSeries* counter = resp.add_counter_events();
  counter->mutable_metadata()->set_process_id(1);
  counter->mutable_metadata()->set_name_ref(1);
  counter->mutable_metadata()->set_event_stats_ref(2);
  counter->add_deltas(100ULL * 1000000ULL);
  counter->add_event_metadata()->set_counter_value_double(0.75);

  data_provider_.ProcessTraceEvents(resp, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  AssertTimelineDataInvariants(data);
  ASSERT_EQ(data.groups.size(), 2u);
  EXPECT_EQ(data.groups[1].type, Group::Type::kCounter);
  const auto it = data.counter_data_by_group_index.find(1);
  ASSERT_NE(it, data.counter_data_by_group_index.end());
  EXPECT_EQ(it->second.event_stats, "hbm_bw_utilization");
}

TEST_F(DataProviderPackedTest,
       FullRangeLoadWithoutPendingRefetchClearsStaleSavedFullOverview) {
  // 1.ParsedTraceEvents path: seed saved_full_overview_ via an initial overview
  // load followed by a zoomed refetch, then run a full-range load without
  // PrepareForFilteredRefetch() while zoomed in.
  {
    const std::vector<TraceEvent> overview_events = {
        CreateProcessEvent(1, "Device 0"),
        CreateThreadEvent(1, 1, "T1"),
        CreateCompleteEvent(1, 1, "OpOverview", 0.0, 10000.0),
    };
    data_provider_.ProcessTraceEvents(
        ParsedTraceEvents{.flame_events = overview_events}, timeline_);

    timeline_.SetVisibleRange({100.0, 200.0});
    timeline_.InitializeLastFetchRequestRange({100.0, 200.0});
    timeline_.PrepareForFilteredRefetch();
    const std::vector<TraceEvent> zoomed_events = {
        CreateCompleteEvent(1, 1, "OpZoomed", 100.0, 50.0),
    };
    data_provider_.ProcessTraceEvents(
        ParsedTraceEvents{
            .flame_events = zoomed_events,
            .full_timespan = std::make_pair(0.0, 10.0),
            .visible_range_from_url = std::make_pair(0.1, 0.2),
        },
        timeline_);
    ASSERT_TRUE(timeline_.HasSavedFullOverview());

    // Full-range reload without PrepareForFilteredRefetch() or URL range must
    // drop the stale saved full overview.
    data_provider_.ProcessTraceEvents(
        ParsedTraceEvents{.flame_events = overview_events}, timeline_);
    EXPECT_FALSE(timeline_.HasSavedFullOverview());
  }

  // 2. ProcessSerializedTraceEvents path: same scenario over wire bytes.
  {
    DataProvider fresh_provider;
    Timeline fresh_timeline(palette_);

    auto make_proto = []() {
      xprof::TraceDataResponse resp;
      resp.add_interned_strings("");
      resp.add_interned_strings("OpProto");
      resp.set_full_timespan_start_ps(0);
      resp.set_full_timespan_end_ps(10000ULL * 1000000ULL);
      xprof::Process* proc = resp.mutable_metadata()->add_processes();
      proc->set_id(1);
      proc->set_name("Device 0");
      xprof::Thread* thr = proc->add_threads();
      thr->set_id(1);
      thr->set_name("T1");
      xprof::TraceEventSeries* series = resp.add_complete_events();
      series->mutable_metadata()->set_process_id(1);
      series->mutable_metadata()->set_thread_id(1);
      series->add_deltas(100ULL * 1000000ULL);
      series->add_durations(50ULL * 1000000ULL);
      series->add_name_refs(1);
      std::string bytes;
      resp.SerializeToString(&bytes);
      return bytes;
    };

    ASSERT_TRUE(fresh_provider.ProcessSerializedTraceEvents(make_proto(),
                                                            fresh_timeline));
    fresh_timeline.SetVisibleRange({100.0, 200.0});
    fresh_timeline.InitializeLastFetchRequestRange({100.0, 200.0});
    fresh_timeline.PrepareForFilteredRefetch();
    ASSERT_TRUE(fresh_provider.ProcessSerializedTraceEvents(
        make_proto(), fresh_timeline, std::make_pair(0.1, 0.2)));
    ASSERT_TRUE(fresh_timeline.HasSavedFullOverview());

    ASSERT_TRUE(fresh_provider.ProcessSerializedTraceEvents(make_proto(),
                                                            fresh_timeline));
    EXPECT_FALSE(fresh_timeline.HasSavedFullOverview());
  }
}

TEST_F(DataProviderPackedTest,
       SourceCodeTrackResolvesCoveringXlaOpsAndModulesAcrossProtoAndWire) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(
      resp, {"", "jit_train(1)", "fusion.10", "all-reduce.11", "model.py:42",
             "optimizer.py:88", "outside_op_frame:12", "explicit_override"});
  xprof::Process* proc =
      AddProtoProcess(resp, 1, "/device:TPU:0",
                      {{1, "XLA Modules"}, {2, "XLA Ops"}, {3, "Source code"}});
  for (int i = 0; i < 3; ++i) {
    proc->mutable_threads(i)->set_sort_index(i);
  }

  // XLA Modules: [100us, 500us) -> "jit_train(1)"
  xprof::TraceEventSeries* mod_series = resp.add_complete_events();
  mod_series->mutable_metadata()->set_process_id(1);
  mod_series->mutable_metadata()->set_thread_id(1);
  mod_series->add_deltas(100ULL * 1000000ULL);
  mod_series->add_durations(400ULL * 1000000ULL);
  mod_series->add_name_refs(1);

  // XLA Ops: [120us, 220us) -> "fusion.10", [300us, 420us) -> "all-reduce.11"
  xprof::TraceEventSeries* ops_series = resp.add_complete_events();
  ops_series->mutable_metadata()->set_process_id(1);
  ops_series->mutable_metadata()->set_thread_id(2);
  ops_series->add_deltas(120ULL * 1000000ULL);
  ops_series->add_durations(100ULL * 1000000ULL);
  ops_series->add_name_refs(2);
  ops_series->add_deltas(180ULL * 1000000ULL);
  ops_series->add_durations(120ULL * 1000000ULL);
  ops_series->add_name_refs(3);

  // Source code:
  //   0: [130us, 180us) "model.py:42" -> covered by "fusion.10"
  //   1: [250us, 270us) "outside_op_frame:12" -> in gap, hlo_op == ""
  //   2: [310us, 350us) "optimizer.py:88" -> covered by "all-reduce.11"
  //   3: [360us, 380us) "optimizer.py:88" with explicit hlo_op_ref=7 ->
  //      explicit override wins over interval lookup.
  xprof::TraceEventSeries* src_series = resp.add_complete_events();
  src_series->mutable_metadata()->set_process_id(1);
  src_series->mutable_metadata()->set_thread_id(3);
  src_series->add_deltas(130ULL * 1000000ULL);
  src_series->add_durations(50ULL * 1000000ULL);
  src_series->add_name_refs(4);
  src_series->add_deltas(120ULL * 1000000ULL);
  src_series->add_durations(20ULL * 1000000ULL);
  src_series->add_name_refs(6);
  src_series->add_deltas(60ULL * 1000000ULL);
  src_series->add_durations(40ULL * 1000000ULL);
  src_series->add_name_refs(5);
  src_series->add_deltas(50ULL * 1000000ULL);
  src_series->add_durations(20ULL * 1000000ULL);
  src_series->add_name_refs(5);
  src_series->add_event_metadata_indices(3);
  src_series->add_event_metadata()->set_hlo_op_ref(7);

  auto verify_source_entries = [](const Timeline& tl) {
    const FlameChartTimelineData& d = tl.timeline_data();
    // Entries: 0 = jit_train(1), 1 = fusion.10, 2 = all-reduce.11,
    // 3..6 = Source code events.
    ASSERT_EQ(d.total_events(), 7u);
    EXPECT_EQ(d.GetEntryHloOp(3), "fusion.10");
    EXPECT_EQ(d.GetEntryHloModule(3), "jit_train(1)");
    EXPECT_EQ(d.GetEntryArgs(3).at(std::string(kHloOp)), "fusion.10");
    EXPECT_EQ(d.GetEntryArgs(3).at(std::string(kHloModule)), "jit_train(1)");

    EXPECT_EQ(d.GetEntryHloOp(4), "");
    EXPECT_FALSE(d.GetEntryArgs(4).contains(std::string(kHloOp)));
    EXPECT_EQ(d.GetEntryHloModule(4), "jit_train(1)");

    EXPECT_EQ(d.GetEntryHloOp(5), "all-reduce.11");
    EXPECT_EQ(d.GetEntryArgs(5).at(std::string(kHloOp)), "all-reduce.11");

    EXPECT_EQ(d.GetEntryHloOp(6), "explicit_override");
    EXPECT_EQ(d.GetEntryArgs(6).at(std::string(kHloOp)), "explicit_override");
  };

  {
    DataProvider proto_provider;
    Timeline proto_timeline(palette_);
    proto_provider.ProcessTraceEvents(resp, proto_timeline);
    verify_source_entries(proto_timeline);
  }
  {
    DataProvider wire_provider;
    Timeline wire_timeline(palette_);
    std::string serialized;
    ASSERT_TRUE(resp.SerializeToString(&serialized));
    ASSERT_TRUE(wire_provider.ProcessSerializedTraceEvents(
        std::move(serialized), wire_timeline));
    verify_source_entries(wire_timeline);
  }
}

TEST_F(DataProviderPackedTest,
       ProcessSerializedTraceEventsSupportsScheduleSyncAndMinimapLookups) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "top_region", "loop.body", "matmul_a", "vadd"});
  xprof::Process* proc = AddProtoProcess(
      resp, 1, "Chip 0", {{1, "Regions"}, {2, "MXU"}, {3, "VPU"}});
  for (int i = 0; i < 3; ++i) {
    proc->mutable_threads(i)->set_sort_index(i);
  }

  xprof::TraceEventSeries* reg_series = resp.add_complete_events();
  reg_series->mutable_metadata()->set_process_id(1);
  reg_series->mutable_metadata()->set_thread_id(1);
  reg_series->add_deltas(0);
  reg_series->add_durations(100ULL * 1000000ULL);
  reg_series->add_name_refs(1);
  reg_series->add_deltas(10ULL * 1000000ULL);
  reg_series->add_durations(40ULL * 1000000ULL);
  reg_series->add_name_refs(2);

  xprof::TraceEventSeries* mxu_series = resp.add_complete_events();
  mxu_series->mutable_metadata()->set_process_id(1);
  mxu_series->mutable_metadata()->set_thread_id(2);
  mxu_series->add_deltas(10ULL * 1000000ULL);
  mxu_series->add_durations(1ULL * 1000000ULL);
  mxu_series->add_name_refs(3);

  xprof::TraceEventSeries* vpu_series = resp.add_complete_events();
  vpu_series->mutable_metadata()->set_process_id(1);
  vpu_series->mutable_metadata()->set_thread_id(3);
  vpu_series->add_deltas(10ULL * 1000000ULL);
  vpu_series->add_durations(1ULL * 1000000ULL);
  vpu_series->add_name_refs(4);

  timeline_.set_event_tooltip_enabled(false);
  timeline_.set_minimap_enabled(true);
  std::vector<EventData> minimap_updates;
  EventData selected_detail;
  timeline_.set_event_callback(
      [&](absl::string_view type, const EventData& detail) {
        if (type == kMinimapUpdated && detail.contains("regions")) {
          minimap_updates.push_back(detail);
        } else if (type == kEventSelected) {
          selected_detail = detail;
        }
      });

  std::string serialized;
  ASSERT_TRUE(resp.SerializeToString(&serialized));
  ASSERT_TRUE(
      data_provider_.ProcessSerializedTraceEvents(serialized, timeline_));

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_TRUE(data.entry_names.empty());
  ASSERT_EQ(data.total_events(), 4u);

  ASSERT_FALSE(minimap_updates.empty());
  const EventData& summary = minimap_updates.back();
  ASSERT_TRUE(summary.contains("regions"));
  const auto& minimap_regions =
      std::any_cast<const std::vector<EventData>&>(summary.at("regions"));
  ASSERT_FALSE(minimap_regions.empty());
  EXPECT_EQ(std::any_cast<std::string>(minimap_regions[0].at("name")),
            "top_region");

  timeline_.RevealEvent(0);
  ASSERT_TRUE(selected_detail.contains("childRegions"));
  const auto& child_regions = std::any_cast<const std::vector<EventData>&>(
      selected_detail.at("childRegions"));
  ASSERT_EQ(child_regions.size(), 1u);
  EXPECT_EQ(std::any_cast<std::string>(child_regions[0].at("name")),
            "loop.body");

  timeline_.RevealEvent(2);
  ASSERT_TRUE(selected_detail.contains("bundleEvents"));
  const auto& bundle_events = std::any_cast<const std::vector<EventData>&>(
      selected_detail.at("bundleEvents"));
  ASSERT_EQ(bundle_events.size(), 2u);
  EXPECT_EQ(std::any_cast<std::string>(bundle_events[0].at("name")),
            "matmul_a");
  EXPECT_EQ(std::any_cast<std::string>(bundle_events[1].at("name")), "vadd");
}

TEST_F(DataProviderPackedTest,
       ProcessCompressedTraceEventsParityWithFieldOrderings) {
  xprof::TraceDataResponse resp;
  resp.set_full_timespan_start_ps(1000000000ULL);  // 1 ms
  resp.set_full_timespan_end_ps(5000000000ULL);    // 5 ms

  xprof::DetailItem* detail1 = resp.add_details();
  detail1->set_name("mpmd_pipeline_view");
  detail1->set_value(true);
  xprof::DetailItem* detail2 = resp.add_details();
  detail2->set_name("source_code");
  detail2->set_value(false);

  AddInternedStrings(resp, {"", "Kernel_A", "Kernel_B"});
  AddProtoProcess(resp, 1, "Device 0", {{1, "Stream 0"}});

  xprof::TraceEventSeries* series = resp.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);
  series->mutable_metadata()->set_name_ref(1);
  series->add_deltas(1000000000ULL);    // 1 ms
  series->add_durations(500000000ULL);  // 0.5 ms
  series->add_name_refs(1);
  series->add_deltas(600000000ULL);     // +0.6 ms -> 1.6 ms
  series->add_durations(300000000ULL);  // 0.3 ms
  series->add_name_refs(2);

  // Expected golden baseline by directly calling ProcessTraceEvents.
  Timeline direct_timeline(palette_);
  DataProvider direct_provider;
  direct_provider.ProcessTraceEvents(resp, direct_timeline);
  const FlameChartTimelineData& direct_data = direct_timeline.timeline_data();
  ASSERT_EQ(direct_data.total_events(), 2u);

  // 1. Header-first wire encoding: header fields (4..8, 2, 3) before field 1.
  xprof::TraceDataResponse header_only = resp;
  header_only.clear_complete_events();
  std::string header_wire;
  ASSERT_TRUE(header_only.SerializeToString(&header_wire));

  std::string complete_wire;
  for (const xprof::TraceEventSeries& s : resp.complete_events()) {
    std::string s_bytes;
    ASSERT_TRUE(s.SerializeToString(&s_bytes));
    AppendWireLdField(complete_wire, 1, s_bytes);
  }
  const std::string compressed_header_first =
      CompressWire(header_wire + complete_wire);
  const std::string compressed_legacy =
      CompressWire(complete_wire + header_wire);

  // Test header-first ingestion.
  {
    Timeline hf_timeline(palette_);
    DataProvider hf_provider;
    std::vector<std::pair<std::string, bool>> details;
    ASSERT_TRUE(hf_provider.ProcessCompressedTraceEvents(
        compressed_header_first, hf_timeline, std::nullopt, &details));

    EXPECT_THAT(details, ElementsAre(Pair("mpmd_pipeline_view", true),
                                     Pair("source_code", false)));
    ExpectPackedTimelineParity(hf_timeline.timeline_data(), direct_data);
  }

  // Test legacy offline ordering ingestion.
  {
    Timeline leg_timeline(palette_);
    DataProvider leg_provider;
    std::vector<std::pair<std::string, bool>> details;
    ASSERT_TRUE(leg_provider.ProcessCompressedTraceEvents(
        compressed_legacy, leg_timeline, std::nullopt, &details));

    EXPECT_EQ(details.size(), 2u);
    ExpectPackedTimelineParity(leg_timeline.timeline_data(), direct_data);
  }
}

TEST_F(DataProviderPackedTest, ProcessCompressedTraceEventsErrorHandling) {
  Timeline tl(palette_);
  DataProvider dp;

  // Invalid zstd stream, invalid protobuf wire, and truncated 1 GiB field-1
  // slice (must return false cleanly without eagerly allocating 1 GiB).
  EXPECT_FALSE(dp.ProcessCompressedTraceEvents("not valid zstd data", tl));
  EXPECT_FALSE(dp.ProcessCompressedTraceEvents(
      CompressWire("corrupt wire content \xff\xff\xff"), tl));
  EXPECT_FALSE(dp.ProcessCompressedTraceEvents(
      CompressWire(absl::string_view("\x0a\x80\x80\x80\x80\x04", 6)), tl));
}

TEST_F(DataProviderPackedTest,
       ProcessCompressedTraceEventsMultiChunkHeaderFirstCrossing8MiBBoundary) {
  xprof::TraceDataResponse resp;
  resp.set_full_timespan_start_ps(1000000000ULL);
  resp.set_full_timespan_end_ps(10000000000ULL);

  xprof::DetailItem* detail = resp.add_details();
  detail->set_name("multi_chunk_test");
  detail->set_value(true);

  resp.add_interned_strings("");
  resp.add_interned_strings("kernel_0");
  resp.add_interned_strings("kernel_1");
  // 9 MiB string to cross the 8 MiB streaming decompressor buffer boundary
  resp.add_interned_strings(std::string(9 * 1024 * 1024, 'x'));

  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Device 0");
  xprof::Thread* thr = proc->add_threads();
  thr->set_id(1);
  thr->set_name("Stream 0");

  // Chunk 0: 2 events
  xprof::TraceEventSeries* chunk0 = resp.add_complete_events();
  chunk0->mutable_metadata()->set_process_id(1);
  chunk0->mutable_metadata()->set_thread_id(1);
  chunk0->mutable_metadata()->set_name_ref(1);
  chunk0->add_deltas(1000000000ULL);
  chunk0->add_durations(500000000ULL);
  chunk0->add_name_refs(1);
  chunk0->add_deltas(1000000000ULL);
  chunk0->add_durations(500000000ULL);
  chunk0->add_name_refs(2);

  // Chunk 1: 2 events
  xprof::TraceEventSeries* chunk1 = resp.add_complete_events();
  chunk1->mutable_metadata()->set_process_id(1);
  chunk1->mutable_metadata()->set_thread_id(1);
  chunk1->mutable_metadata()->set_name_ref(2);
  chunk1->add_deltas(3000000000ULL);
  chunk1->add_durations(400000000ULL);
  chunk1->add_name_refs(1);
  chunk1->add_deltas(1000000000ULL);
  chunk1->add_durations(200000000ULL);
  chunk1->add_name_refs(2);

  // Golden direct execution
  Timeline direct_tl(palette_);
  DataProvider direct_dp;
  direct_dp.ProcessTraceEvents(resp, direct_tl);
  const FlameChartTimelineData& direct_data = direct_tl.timeline_data();
  ASSERT_EQ(direct_data.total_events(), 4u);

  // Encode header-first: non-complete fields first, then field 1 chunks
  xprof::TraceDataResponse header_only = resp;
  header_only.clear_complete_events();
  std::string wire;
  ASSERT_TRUE(header_only.SerializeToString(&wire));

  for (const xprof::TraceEventSeries& s : resp.complete_events()) {
    std::string s_bytes;
    ASSERT_TRUE(s.SerializeToString(&s_bytes));
    wire.push_back('\x0A');
    size_t s_len = s_bytes.size();
    while (s_len >= 0x80) {
      wire.push_back(static_cast<char>((s_len & 0x7F) | 0x80));
      s_len >>= 7;
    }
    wire.push_back(static_cast<char>(s_len));
    wire.append(s_bytes);
  }

  absl::StatusOr<std::string> compressed =
      tensorflow::profiler::ZstdCompression::Compress(wire);
  ASSERT_TRUE(compressed.ok());

  Timeline comp_tl(palette_);
  DataProvider comp_dp;
  std::vector<std::pair<std::string, bool>> details;
  ASSERT_TRUE(comp_dp.ProcessCompressedTraceEvents(*compressed, comp_tl,
                                                   std::nullopt, &details));

  EXPECT_EQ(details.size(), 1u);
  EXPECT_EQ(details[0].first, "multi_chunk_test");
  EXPECT_TRUE(details[0].second);

  ExpectPackedTimelineParity(comp_tl.timeline_data(), direct_data);
}

TEST_F(DataProviderPackedTest, ProcessCompressedTraceEventsEmptyPayload) {
  Timeline tl(palette_);
  DataProvider dp;

  absl::StatusOr<std::string> compressed_empty =
      tensorflow::profiler::ZstdCompression::Compress("");
  ASSERT_TRUE(compressed_empty.ok());
  EXPECT_TRUE(dp.ProcessCompressedTraceEvents(*compressed_empty, tl));
  EXPECT_EQ(tl.timeline_data().total_events(), 0u);
  EXPECT_TRUE(tl.timeline_data().groups.empty());
}

TEST_F(DataProviderPackedTest, ProcessCompressedTraceEventsTruncatedField1) {
  Timeline tl(palette_);
  DataProvider dp;

  // Tag 0x0A (field 1, wire_type 2), length 100, but only 10 bytes provided.
  std::string truncated_wire;
  truncated_wire.push_back('\x0A');
  truncated_wire.push_back(100);      // length = 100
  truncated_wire.append(10, '\x00');  // only 10 payload bytes

  EXPECT_FALSE(
      dp.ProcessCompressedTraceEvents(CompressWire(truncated_wire), tl));
  EXPECT_EQ(tl.timeline_data().total_events(), 0u);
  EXPECT_TRUE(tl.timeline_data().groups.empty());
}

TEST_F(DataProviderPackedTest, WireSplitterStreamedTecAndAsyncEdgeCases) {
  auto compress = [](absl::string_view wire) {
    absl::StatusOr<std::string> res =
        tensorflow::profiler::ZstdCompression::Compress(wire);
    EXPECT_TRUE(res.ok());
    return *res;
  };

  // 1. ProcessSerializedTraceEvents error paths, release_source_buffer
  // contract, and details_out.
  {
    Timeline tl(palette_);
    DataProvider dp;
    int release_calls = 0;
    auto release_cb = [&]() { ++release_calls; };
    EXPECT_FALSE(dp.ProcessSerializedTraceEvents("\x80", tl, std::nullopt,
                                                 nullptr, release_cb));
    // Valid split (field 2 = metadata, wire_type 2) with malformed nested wire.
    EXPECT_FALSE(dp.ProcessSerializedTraceEvents(
        "\x12\x01\x80", tl, std::nullopt, nullptr, release_cb));
    // Valid outer wire, malformed field 1 slice ->
    // ProcessProtoTraceEventsInternal fails.
    EXPECT_FALSE(dp.ProcessSerializedTraceEvents(
        "\x0A\x01\x80", tl, std::nullopt, nullptr, release_cb));
    EXPECT_EQ(release_calls, 0);

    xprof::TraceDataResponse resp;
    xprof::DetailItem* d = resp.add_details();
    d->set_name("k");
    d->set_value(true);
    std::string wire;
    ASSERT_TRUE(resp.SerializeToString(&wire));
    std::vector<std::pair<std::string, bool>> details;
    EXPECT_TRUE(dp.ProcessSerializedTraceEvents(wire, tl, std::nullopt,
                                                &details, release_cb));
    EXPECT_EQ(release_calls, 1);
    ASSERT_EQ(details.size(), 1u);
    EXPECT_EQ(details[0].first, "k");
  }

  // 2. ProcessCompressedTraceEvents error paths + fixed64/fixed32/empty field1.
  {
    Timeline tl(palette_);
    DataProvider dp;
    EXPECT_FALSE(dp.ProcessCompressedTraceEvents("", tl));
    // Fixed64 (field 50, wt 1), Fixed32 (field 51, wt 5), empty field 1.
    std::string valid_wire;
    valid_wire.append("\x91\x03", 2);
    valid_wire.append(8, '\x00');
    valid_wire.append("\x9D\x03", 2);
    valid_wire.append(4, '\x00');
    valid_wire.append("\x0A\x00", 2);
    EXPECT_TRUE(dp.ProcessCompressedTraceEvents(compress(valid_wire), tl));

    // Malformed splitter inputs:
    const std::vector<std::string> bad_wires = {
        std::string(10, '\x80') + '\x02',        // tag > 10 bytes
        std::string("\x80\x80\x80\x80\x10", 5),  // tag > uint32_max
        std::string("\x08\x01", 2),              // field 1 wt 0
        std::string("\x0A", 1) + std::string(10, '\x80') +
            '\x02',                                  // f1 len >10
        std::string("\x0A\x80\x80\x80\x80\x10", 6),  // f1 len > 2GiB
        std::string("\x10", 1) + std::string(10, '\x80') +
            '\x02',  // nf1 varint
        std::string("\x12", 1) + std::string(10, '\x80') +
            '\x02',                                  // nf1 len>10
        std::string("\x12\x80\x80\x80\x80\x10", 6),  // nf1 len > 2GiB
        std::string("\x12\x01\x80", 3),              // invalid non_complete
        std::string("\x0A\x01\x80", 3),              // invalid field1 slice
    };
    for (const std::string& bw : bad_wires) {
      EXPECT_FALSE(dp.ProcessCompressedTraceEvents(compress(bw), tl));
    }
  }

  // 3. ProcessStreamedTraceEvents + TEC tracks (1 and 2) + counters + async
  // multi-run RLE, sparse duplicate skip, flow_category on End, unclosed async
  // sorting, and negative deltas in XLA Modules / XLA Ops.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "op", "mod(1)", "kGeneric", "AsyncTrk"});
    AddProtoProcess(resp, 1, "Device 0",
                    {{1, kXlaModules}, {2, kXlaOps}, {3, "TEC 0"}});
    AddProtoProcess(resp, 2, "Device 1", {{1, "TEC 0"}, {2, "TEC 1"}});

    // XLA Modules & XLA Ops with negative delta (exercises interval extractor).
    xprof::TraceEventSeries* s_mod = resp.add_complete_events();
    s_mod->mutable_metadata()->set_process_id(1);
    s_mod->mutable_metadata()->set_thread_id(1);
    s_mod->add_deltas(2000000ULL);
    s_mod->add_durations(1000000ULL);
    s_mod->add_name_refs(2);
    s_mod->add_deltas(static_cast<uint64_t>(int64_t{-500000}));
    s_mod->add_durations(500000ULL);
    s_mod->add_name_refs(2);

    xprof::TraceEventSeries* s_ops = resp.add_complete_events();
    s_ops->mutable_metadata()->set_process_id(1);
    s_ops->mutable_metadata()->set_thread_id(2);
    s_ops->add_deltas(2000000ULL);
    s_ops->add_durations(500000ULL);
    s_ops->add_name_refs(1);
    s_ops->add_deltas(static_cast<uint64_t>(int64_t{-500000}));
    s_ops->add_durations(500000ULL);
    s_ops->add_name_refs(1);

    for (auto [pid, tid] :
         std::vector<std::pair<int, int>>{{1, 3}, {2, 1}, {2, 2}}) {
      xprof::TraceEventSeries* s = resp.add_complete_events();
      s->mutable_metadata()->set_process_id(pid);
      s->mutable_metadata()->set_thread_id(tid);
      s->add_deltas(1000000ULL);
      s->add_durations(500000ULL);
      s->add_name_refs(1);
    }

    // Two counters on pid 1 (one empty, one populated) to hit counter sort.
    xprof::TraceEventSeries* c1 = resp.add_counter_events();
    c1->mutable_metadata()->set_process_id(1);
    c1->mutable_metadata()->set_name_ref(1);
    xprof::TraceEventSeries* c2 = resp.add_counter_events();
    c2->mutable_metadata()->set_process_id(1);
    c2->mutable_metadata()->set_name_ref(2);
    c2->add_deltas(1000000ULL);
    c2->add_event_metadata()->set_counter_value_double(1.0);

    // Async events: multi-run RLE, sparse duplicate index, End flow_category,
    // plus 2 unclosed Begins to hit unclosed_async_events sorting.
    xprof::TraceEventSeries* as = resp.add_async_events();
    as->mutable_metadata()->set_process_id(1);
    as->mutable_metadata()->set_name_ref(4);
    as->add_group_id_run_values(1);
    as->add_group_id_run_lengths(1);
    as->add_group_id_run_values(2);
    as->add_group_id_run_lengths(3);
    // Event 0: Begin flow 10
    as->add_deltas(1000000ULL);
    as->add_durations(0ULL);
    as->add_event_metadata_indices(0);
    as->add_event_metadata()->set_flow_id(10);
    // Duplicate sparse index 0 (skipped on event 1)
    as->add_event_metadata_indices(0);
    as->add_event_metadata()->set_flow_id(999);
    // Event 1: End flow 10 with flow_category
    as->add_deltas(500000ULL);
    as->add_durations(0ULL);
    as->add_event_metadata_indices(1);
    xprof::TraceEventMetadata* end_m = as->add_event_metadata();
    end_m->set_flow_id(10);
    end_m->set_flow_category(3);
    // Event 2 & 3: two unclosed Begins (flow 20 and flow 21)
    as->add_deltas(500000ULL);
    as->add_durations(0ULL);
    as->add_event_metadata_indices(2);
    as->add_event_metadata()->set_flow_id(20);
    as->add_deltas(500000ULL);
    as->add_durations(0ULL);
    as->add_event_metadata_indices(3);
    as->add_event_metadata()->set_flow_id(21);

    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    EXPECT_GT(tl.timeline_data().total_events(), 5u);

    // Also exercise ProcessStreamedTraceEvents directly.
    std::string slice;
    ASSERT_TRUE(resp.complete_events(0).SerializeToString(&slice));
    xprof::TraceDataResponse header = resp;
    header.clear_complete_events();
    Timeline streamed_tl(palette_);
    DataProvider streamed_dp;
    const std::vector<absl::string_view> slices = {slice};
    EXPECT_TRUE(streamed_dp.ProcessStreamedTraceEvents(
        header, slices, []() {}, streamed_tl));
    EXPECT_GT(streamed_tl.timeline_data().total_events(), 0u);
  }
}
TEST_F(DataProviderPackedTest,
       DataProviderProcessTraceEventsLosslessOnePicosecondPrecision) {
  xprof::TraceDataResponse response;
  AddInternedStrings(
      response, {"", "SubMicroOp", "MicroMinusOneOp", "LongDurationEscapeOp",
                 "LargeTimestampEscapeOp"});
  AddProtoProcess(response, 1, "Device 0", {{1, "Stream 1"}});

  xprof::TraceEventSeries* series = response.add_complete_events();
  series->mutable_metadata()->set_process_id(1);
  series->mutable_metadata()->set_thread_id(1);

  // Event 0: ts = 1,000,000,000 ps (1 ms), dur = 29 ps
  series->add_deltas(1000000000ULL);
  series->add_durations(29ULL);
  series->add_name_refs(1);

  // Event 1: ts = 2,000,000,000 ps (2 ms), dur = 999,999 ps
  series->add_deltas(1000000000ULL);
  series->add_durations(999999ULL);
  series->add_name_refs(2);

  // Event 2: ts = 3,000,000,000 ps (3 ms), dur = 5,000,000,000 ps (5 ms >= 4.29
  // ms u32 escape)
  series->add_deltas(1000000000ULL);
  series->add_durations(5000000000ULL);
  series->add_name_refs(3);

  // Event 3: ts = 300,000,000,000,000 ps (300 s > 281.47 s u48 escape), dur =
  // 1,000,000 ps (1 us)
  series->add_deltas(299997000000000ULL);
  series->add_durations(1000000ULL);
  series->add_name_refs(4);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(response, tl, std::nullopt);

  const FlameChartTimelineData& data = tl.timeline_data();
  EXPECT_TRUE(data.HasContiguousLevelOrder());
  EXPECT_EQ(data.entry_start_times.capacity(), 0u);
  EXPECT_EQ(data.entry_total_times.capacity(), 0u);
  EXPECT_EQ(data.entry_levels.capacity(), 0u);
  ASSERT_EQ(data.total_events(), 4u);

  // 100% 1 ps lossless precision checks:
  EXPECT_EQ(data.EntryStartPs(0), 1000000000ULL);
  EXPECT_EQ(data.EntryTotalPs(0), 29ULL);

  EXPECT_EQ(data.EntryStartPs(1), 2000000000ULL);
  EXPECT_EQ(data.EntryTotalPs(1), 999999ULL);

  EXPECT_EQ(data.EntryStartPs(2), 3000000000ULL);
  EXPECT_EQ(data.EntryTotalPs(2), 5000000000ULL);

  EXPECT_EQ(data.EntryStartPs(3), 300000000000000ULL);
  EXPECT_EQ(data.EntryTotalPs(3), 1000000ULL);
}

TEST_F(DataProviderPackedTest,
       AsyncTrackEventFlowDoesNotProduceDuplicateFlowEndpoint) {
  xprof::TraceDataResponse response;
  response.set_full_timespan_start_ps(0ULL);
  response.set_full_timespan_end_ps(1000000000ULL);  // 1 ms

  response.add_interned_strings("");
  response.add_interned_strings("SyncOp");
  response.add_interned_strings("AsyncOp");

  xprof::Process* proc = response.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("Process 1");

  xprof::Thread* thr = proc->add_threads();
  thr->set_id(11);
  thr->set_name("Thread 11");

  // Sync complete event: pid=1, tid=11, ts=100 us, flow_id=42, flow_category=0
  xprof::TraceEventSeries* series_sync = response.add_complete_events();
  series_sync->mutable_metadata()->set_process_id(1);
  series_sync->mutable_metadata()->set_thread_id(11);
  series_sync->mutable_metadata()->set_name_ref(1);
  series_sync->add_deltas(100000000ULL);    // 100 us
  series_sync->add_durations(50000000ULL);  // 50 us
  series_sync->add_name_refs(1);
  xprof::TraceEventMetadata* meta_sync = series_sync->add_event_metadata();
  meta_sync->set_flow_id(42ULL);
  meta_sync->set_flow_category(0);

  // Async event: pid=1, tid=55, ts=200 us, flow_id=42, flow_category=0
  xprof::TraceEventSeries* series_async = response.add_async_events();
  series_async->mutable_metadata()->set_process_id(1);
  series_async->mutable_metadata()->set_thread_id(55);
  series_async->mutable_metadata()->set_name_ref(2);
  series_async->add_deltas(200000000ULL);    // 200 us
  series_async->add_durations(50000000ULL);  // 50 us
  series_async->add_name_refs(2);
  xprof::TraceEventMetadata* meta_async = series_async->add_event_metadata();
  meta_async->set_flow_id(42ULL);
  meta_async->set_flow_category(0);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(response, tl, std::nullopt);

  const FlameChartTimelineData& data = tl.timeline_data();
  // Expect exactly 1 flow line connecting sync event and async event.
  ASSERT_EQ(data.flow_lines.size(), 1u);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
  EXPECT_DOUBLE_EQ(data.flow_lines[0].source_ts, 100.0);
  EXPECT_DOUBLE_EQ(data.flow_lines[0].target_ts, 200.0);
}

TEST_F(DataProviderPackedTest,
       PackedStartPsRebaseMaintainsZeroPsErrorWhenTrackDipsBelowTimeOrigin) {
  xprof::TraceDataResponse response;
  // Omit full_timespan_start_ps so time_origin_ps is derived dynamically.
  AddInternedStrings(response, {"", "Track0_Op", "Track1_OpA", "Track1_OpB"});
  AddProtoProcess(response, 1, "Process 1", {{10, "Track 0"}, {20, "Track 1"}});

  // Track 0 starts at 100 us (100,000,000 ps)
  xprof::TraceEventSeries* series0 = response.add_complete_events();
  series0->mutable_metadata()->set_process_id(1);
  series0->mutable_metadata()->set_thread_id(10);
  series0->mutable_metadata()->set_name_ref(1);
  series0->add_deltas(100000000ULL);
  series0->add_durations(10000000ULL);
  series0->add_name_refs(1);

  // Track 1 starts at 120 us (120,000,000 ps), then has signed delta -70 us
  // reaching 50 us (50,000,000 ps)
  xprof::TraceEventSeries* series1 = response.add_complete_events();
  series1->mutable_metadata()->set_process_id(1);
  series1->mutable_metadata()->set_thread_id(20);
  series1->mutable_metadata()->set_name_ref(2);
  series1->add_deltas(120000000ULL);
  series1->add_durations(10000000ULL);
  series1->add_name_refs(2);
  series1->add_deltas(static_cast<uint64_t>(-70000000LL));
  series1->add_durations(10000000ULL);
  series1->add_name_refs(3);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(response, tl, std::nullopt);

  const FlameChartTimelineData& data = tl.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);

  // Assert EntryStartPs is 100% exact (0 ps error) for all events.
  EXPECT_EQ(data.time_origin_ps, 50000000ULL);
  bool found_100us = false;
  bool found_120us = false;
  bool found_50us = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.EntryStartPs(i) == 100000000ULL) found_100us = true;
    if (data.EntryStartPs(i) == 120000000ULL) found_120us = true;
    if (data.EntryStartPs(i) == 50000000ULL) found_50us = true;
  }
  EXPECT_TRUE(found_100us);
  EXPECT_TRUE(found_120us);
  EXPECT_TRUE(found_50us);
}

TEST_F(DataProviderPackedTest,
       FlatFlowEndpointMapMultiPageSortAndWinnerTreePreservesExactOrder) {
  FlatFlowEndpointMap map;
  struct RefItem {
    uint64_t flow_id = 0;
    ProcessId pid = 0;
    ThreadId tid = 0;
    Microseconds ts = 0.0;
    uint32_t event_index = 0;
    uint32_t seq = 0;
  };
  // Span >= 3 pages (3 * 16,384 = 49,152 > 40,000 -> use 40,000 across 3 pages)
  constexpr size_t kTotalRecords = 40000;
  std::vector<RefItem> ref;
  ref.reserve(kTotalRecords);
  for (size_t i = 0; i < kTotalRecords; ++i) {
    const uint64_t flow_id = static_cast<uint64_t>((i * 7919u) % 2048u) + 1ULL;
    const ProcessId pid = static_cast<ProcessId>((i % 3u) + 1u);
    const ThreadId tid = (uint64_t{1} << 35) + static_cast<ThreadId>(i % 5u);
    const Microseconds ts =
        static_cast<double>((kTotalRecords - i) % 512u) * 0.125;
    const uint32_t ev_idx = static_cast<uint32_t>(i % 17u);
    map.Append(flow_id, FlowEndpoint{
                            .pid = pid,
                            .tid = tid,
                            .ts = ts,
                            .event_index = ev_idx,
                            .category = tsl::profiler::ContextType::kGpuLaunch,
                        });
    ref.push_back(RefItem{
        .flow_id = flow_id,
        .pid = pid,
        .tid = tid,
        .ts = ts,
        .event_index = ev_idx,
        .seq = static_cast<uint32_t>(i),
    });
  }
  ASSERT_GE(map.records().num_pages(), 3u);
  map.SortForFinalize();

  absl::c_sort(ref, [](const RefItem& a, const RefItem& b) {
    return std::tie(a.flow_id, a.ts, a.pid, a.tid, a.event_index, a.seq) <
           std::tie(b.flow_id, b.ts, b.pid, b.tid, b.event_index, b.seq);
  });

  size_t cursor = 0;
  map.ForEachGroup([&](uint64_t flow_id, const auto& group) {
    ASSERT_LT(cursor, ref.size());
    EXPECT_EQ(flow_id, ref[cursor].flow_id);
    for (size_t k = 0; k < group.size(); ++k) {
      ASSERT_LT(cursor, ref.size());
      const FlowEndpoint ep = group[k];
      EXPECT_EQ(ref[cursor].flow_id, flow_id);
      EXPECT_EQ(ep.pid, ref[cursor].pid);
      EXPECT_EQ(ep.tid, ref[cursor].tid);
      EXPECT_DOUBLE_EQ(ep.ts, ref[cursor].ts);
      EXPECT_EQ(ep.event_index, ref[cursor].event_index);
      ++cursor;
    }
  });
  EXPECT_EQ(cursor, ref.size());

  const std::vector<FlowEndpoint> endpoints_42 = map.FindEndpoints(42ULL);
  ASSERT_GE(endpoints_42.size(), 2u);
  for (size_t k = 1; k < endpoints_42.size(); ++k) {
    EXPECT_LE(endpoints_42[k - 1].ts, endpoints_42[k].ts);
  }
}

TEST_F(DataProviderPackedTest,
       ProtoFlowLinesResolveDeepestOverlappingLevelAndUlpBoundary) {
  xprof::TraceDataResponse response;
  AddInternedStrings(response, {"", "RootOp", "MidOp", "LeafOp",
                                "TargetSingleRow", "gpu_launch"});
  AddProtoProcess(response, 1, "Device 0",
                  {{10, "MultiRowThread"}, {20, "SingleRowThread"}});

  // MultiRowThread has 3 nested overlapping slices starting around 100.000001
  // us (100,000,001 ps): flow 77 is attached on RootOp (level 0), while MidOp
  // (level 1) and LeafOp (level 2) cover the exact timestamp 100,000,001 ps.
  xprof::TraceEventSeries* src = response.add_complete_events();
  src->mutable_metadata()->set_process_id(1);
  src->mutable_metadata()->set_thread_id(10);
  src->add_deltas(100000001ULL);
  src->add_durations(50000000ULL);
  src->add_name_refs(1);
  src->add_event_metadata_indices(0);
  xprof::TraceEventMetadata* src_meta = src->add_event_metadata();
  src_meta->set_flow_id(77ULL);
  src_meta->set_flow_category(5);

  src->add_deltas(0ULL);
  src->add_durations(30000000ULL);
  src->add_name_refs(2);

  src->add_deltas(0ULL);
  src->add_durations(10000000ULL);
  src->add_name_refs(3);
  // Second non-covering leaf starting 1 ps AFTER 100,000,001 ps + 10,000,001 ps
  src->add_deltas(10000001ULL);
  src->add_durations(5000000ULL);
  src->add_name_refs(3);

  xprof::TraceEventSeries* dst = response.add_complete_events();
  dst->mutable_metadata()->set_process_id(1);
  dst->mutable_metadata()->set_thread_id(20);
  dst->add_deltas(200000003ULL);
  dst->add_durations(5000000ULL);
  dst->add_name_refs(4);
  dst->add_event_metadata_indices(0);
  xprof::TraceEventMetadata* dst_meta = dst->add_event_metadata();
  dst_meta->set_flow_id(77ULL);
  dst_meta->set_flow_category(5);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(response, tl, std::nullopt);

  const FlameChartTimelineData& data = tl.timeline_data();
  ASSERT_EQ(data.flow_lines.size(), 1u);
  const Group* src_grp = nullptr;
  const Group* dst_grp = nullptr;
  for (const Group& grp : data.groups) {
    if (grp.tid == 10) src_grp = &grp;
    if (grp.tid == 20) dst_grp = &grp;
  }
  ASSERT_NE(src_grp, nullptr);
  ASSERT_NE(dst_grp, nullptr);
  // Deepest covering slice at 100.000001 us is LeafOp at start_level + 2.
  EXPECT_EQ(data.flow_lines[0].source_level, src_grp->start_level + 2);
  EXPECT_EQ(data.flow_lines[0].target_level, dst_grp->start_level);
}

TEST_F(DataProviderPackedTest, PublishPackedSnapshotLocksTimespanDefersZoom) {
  data_provider_.BeginIncrementalLoad(timeline_);

  xprof::TraceDataResponse header;
  header.set_full_timespan_start_ps(0ULL);
  header.set_full_timespan_end_ps(500'000'000'000ULL);  // 500 ms.
  xprof::Process* proc = header.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(10);
  th->set_name("XLA Ops");

  std::vector<std::string> interned_strings = {"", "while_loop", "child_1",
                                               "child_2"};
  StagedPackedTrack track(/*pid=*/1, /*tid=*/10);
  track.PushStreamedEvent(
      TrackEvent{
          .ts_ps = 1'000'000'000ULL, .dur_ps = 500'000'000ULL, .name_index = 1},
      StreamedEventPhase::kDurationBegin, /*current_origin_ps=*/0ULL);
  track.PushStreamedEvent(
      TrackEvent{
          .ts_ps = 1'100'000'000ULL, .dur_ps = 200'000'000ULL, .name_index = 2},
      StreamedEventPhase::kComplete, /*current_origin_ps=*/0ULL);
  std::vector<StagedPackedTrack*> staged_complete = {&track};

  CounterEvent ctr;
  ctr.pid = 1;
  ctr.name = "HBM";
  ctr.timestamps = {1000.0, 1200.0};
  ctr.values = {10.0, 20.0};
  ctr.min_value = 10.0;
  ctr.max_value = 20.0;
  std::vector<CounterEvent> staged_counters = {ctr};

  // Frame 0 flush locks visible_range to full_timespan [0, 500,000] us and does
  // not mutate `track` or `staged_counters`.
  const std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan =
      std::make_pair(0.0, 500.0);
  EXPECT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, staged_counters, full_timespan,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 500000.0));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 2u);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("while_loop", "child_1"));
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().GetEntrySelfTime(0), 300.0);
  EXPECT_EQ(track.total_events(), 2u);
  EXPECT_EQ(staged_counters[0].timestamps.size(), 2u);

  // Start an animated zoom: mid-stream snapshot must be deferred (returns
  // false) without overwriting current timeline data.
  timeline_.SetVisibleRange({1000.0, 5000.0}, /*animate=*/true);
  ASSERT_NE(timeline_.visible_range(), timeline_.visible_range_target());

  track.PushStreamedEvent(TrackEvent{.ts_ps = 1'000'000'000ULL,
                                     .dur_ps = 1'500'000'000ULL,
                                     .name_index = 1},
                          StreamedEventPhase::kDurationEnd,
                          /*current_origin_ps=*/0ULL);
  track.PushStreamedEvent(
      TrackEvent{
          .ts_ps = 1'600'000'000ULL, .dur_ps = 300'000'000ULL, .name_index = 3},
      StreamedEventPhase::kComplete, /*current_origin_ps=*/0ULL);

  EXPECT_FALSE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, staged_counters, full_timespan,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 2u);
  EXPECT_TRUE(data_provider_.HasPendingRefetchUpdate());

  // Settle the zoom animation: subsequent progressive snapshot succeeds and
  // preserves the user's zoomed viewport.
  timeline_.SetVisibleRange({1000.0, 5000.0}, /*animate=*/false);
  ASSERT_EQ(timeline_.visible_range(), timeline_.visible_range_target());
  EXPECT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, staged_counters, full_timespan,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 3u);
  EXPECT_EQ(timeline_.visible_range(), TimeRange(1000.0, 5000.0));
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().EntryTotalUs(0), 1500.0);
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().GetEntrySelfTime(0), 1000.0);
  EXPECT_EQ(track.total_events(), 3u);

  // Final destructive commit consumes `track` cleanly and keeps the user zoom.
  track.Seal(/*current_origin_ps=*/0ULL);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.ProcessPrepackedStreamedTraceEvents(
      header, std::move(interned_strings), staged_complete,
      /*staged_async_tracks=*/{}, /*async_pids=*/{}, std::move(staged_counters),
      /*release_header_metadata=*/[] {}, /*release_input_buffers=*/[] {},
      timeline_, /*visible_range_from_url=*/std::nullopt);
  data_provider_.FinishIncrementalLoad();
  ASSERT_EQ(timeline_.timeline_data().total_events(), 3u);
  EXPECT_EQ(track.total_events(), 0u);
  EXPECT_EQ(timeline_.visible_range(), TimeRange(1000.0, 5000.0));
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().GetEntrySelfTime(0), 1000.0);
}

TEST_F(DataProviderPackedTest,
       PublishPackedProgressiveSnapshotLargeFlushCooldownAndBackwardClockStep) {
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(100);
  data_provider_.SetNowFnForTest([&fake_now]() { return fake_now; });
  data_provider_.BeginIncrementalLoad(timeline_);

  xprof::TraceDataResponse header;
  xprof::Process* proc = header.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");
  xprof::Thread* th = proc->add_threads();
  th->set_id(1);
  th->set_name("XLA Ops");

  const std::vector<std::string> interned_strings = {"", "op"};
  StagedPackedTrack track(/*pid=*/1, /*tid=*/1);
  for (uint64_t i = 0; i < 250005; ++i) {
    track.PushStreamedEvent(
        TrackEvent{.ts_ps = i * 2000ULL, .dur_ps = 1000ULL, .name_index = 1},
        StreamedEventPhase::kComplete, /*current_origin_ps=*/0ULL);
  }
  std::vector<StagedPackedTrack*> staged_complete = {&track};

  // First flush > 250,000 events activates the 500 ms cooldown.
  ASSERT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, {}, {}, {}, std::nullopt,
      std::nullopt, timeline_));

  // 250 ms later (< 500 ms): suppressed.
  fake_now += absl::Milliseconds(250);
  track.PushStreamedEvent(
      TrackEvent{
          .ts_ps = 250005ULL * 2000ULL, .dur_ps = 1000ULL, .name_index = 1},
      StreamedEventPhase::kComplete,
      /*current_origin_ps=*/0ULL);
  EXPECT_FALSE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, {}, {}, {}, std::nullopt,
      std::nullopt, timeline_));

  // 300 ms later (total 550 ms >= 500 ms): flushes cleanly.
  fake_now += absl::Milliseconds(300);
  EXPECT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, {}, {}, {}, std::nullopt,
      std::nullopt, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 250006u);

  // Backward wall-clock jump must NOT stall subsequent flushes.
  fake_now -= absl::Seconds(10);
  track.PushStreamedEvent(
      TrackEvent{
          .ts_ps = 250006ULL * 2000ULL, .dur_ps = 1000ULL, .name_index = 1},
      StreamedEventPhase::kComplete,
      /*current_origin_ps=*/0ULL);
  EXPECT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, {}, {}, {}, std::nullopt,
      std::nullopt, timeline_));
  EXPECT_EQ(timeline_.timeline_data().total_events(), 250007u);
  data_provider_.FinishIncrementalLoad();
}

// Helper for building a packed contiguous FlameChartTimelineData level with
// exact `level_offsets`, `level_stats`, and matching `Group` metadata.
void AppendPackedLevelForFlowTest(
    FlameChartTimelineData& data, ProcessId pid, ThreadId tid,
    absl::string_view group_name,
    absl::Span<const std::pair<uint64_t, uint64_t>> start_dur_ps_pairs) {
  if (data.level_offsets.empty()) {
    data.level_offsets.push_back(0);
  }
  const int level = static_cast<int>(data.level_offsets.size()) - 1;
  uint64_t min_start_ps = std::numeric_limits<uint64_t>::max();
  uint64_t max_end_ps = 0;
  for (const auto& [start_ps, dur_ps] : start_dur_ps_pairs) {
    data.packed_start_ps_.PushBack(start_ps - data.time_origin_ps);
    data.packed_total_ps_.PushBack(dur_ps);
    data.compact_name_u16_.push_back(0);
    min_start_ps = std::min(min_start_ps, start_ps);
    max_end_ps = std::max(max_end_ps, start_ps + dur_ps);
  }
  data.level_offsets.push_back(data.packed_start_ps_.size());
  FlameChartTimelineData::LevelStats stats;
  if (!start_dur_ps_pairs.empty()) {
    stats.min_start_ps = min_start_ps;
    stats.max_end_ps = max_end_ps;
    stats.count = start_dur_ps_pairs.size();
  }
  data.level_stats.push_back(stats);
  if (!group_name.empty()) {
    Group grp;
    grp.name = std::string(group_name);
    grp.start_level = level;
    grp.level_count = 1;
    grp.pid = pid;
    grp.tid = tid;
    grp.local_name_ids = {1};
    data.groups.push_back(std::move(grp));
  }
}

TEST_F(DataProviderPackedTest,
       ProtoFlowSweepNested4LevelsAndAbuttingZeroDurParity) {
  FlameChartTimelineData data;
  data.time_origin_ps = 100'000'000ULL;  // 100 us.
  data.interned_string_pool = {"", "op"};

  // Thread (pid=1, tid=10) spans levels [0, 4):
  // L0: [100, 300] us
  // L1: [110, 290] us
  // L2: [120, 200] us, [200, 200] us (abutting zero-dur!), [200, 250] us
  // L3: [130, 150] us, [200, 200] us (zero-dur at exact same ts=200 us!)
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{100'000'000ULL, 200'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{110'000'000ULL, 180'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{120'000'000ULL, 80'000'000ULL},
                                {200'000'000ULL, 0ULL},
                                {200'000'000ULL, 50'000'000ULL}});
  AppendPackedLevelForFlowTest(
      data, 1, 10, "",
      {{130'000'000ULL, 20'000'000ULL}, {200'000'000ULL, 0ULL}});
  Group grp;
  grp.name = "NestedThread";
  grp.start_level = 0;
  grp.level_count = 4;
  grp.pid = 1;
  grp.tid = 10;
  grp.local_name_ids = {1};
  data.groups.push_back(std::move(grp));
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {{{1, 10}, {.start_level = 0, .end_level = 4}}};
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels;

  // Probe timestamps across all 4 levels, including identical repeated ts=200.
  const std::vector<Microseconds> probe_ts = {
      105.0, 115.0, 125.0, 140.0, 160.0, 200.0, 200.0, 220.0, 270.0, 350.0};
  TraceInformation<ProtoEventRef> trace_info;
  for (size_t i = 0; i + 1 < probe_ts.size(); ++i) {
    trace_info.flow_events_by_id.Append(
        i + 1, FlowEndpoint{.pid = 1,
                            .tid = 10,
                            .ts = probe_ts[i],
                            .event_index = 0,
                            .category = tsl::profiler::ContextType::kGeneric});
    trace_info.flow_events_by_id.Append(
        i + 1, FlowEndpoint{.pid = 1,
                            .tid = 10,
                            .ts = probe_ts[i + 1],
                            .event_index = 0,
                            .category = tsl::profiler::ContextType::kGeneric});
  }
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  ASSERT_EQ(data.flow_lines.size(), probe_ts.size() - 1);
  for (size_t i = 0; i + 1 < probe_ts.size(); ++i) {
    const int expected_src = internal::GetProtoEventFlameChartLevelForTesting(
        FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i]},
        {.start_level = 0, .end_level = 4}, async_levels, data);
    const int expected_dst = internal::GetProtoEventFlameChartLevelForTesting(
        FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i + 1]},
        {.start_level = 0, .end_level = 4}, async_levels, data);
    EXPECT_EQ(data.flow_lines[i].source_level, expected_src) << "hop " << i;
    EXPECT_EQ(data.flow_lines[i].target_level, expected_dst) << "hop " << i;
  }
  // Specifically verify exact nesting depths at key timestamps.
  EXPECT_EQ(data.flow_lines[0].source_level, 0);  // 105 us -> L0
  EXPECT_EQ(data.flow_lines[1].source_level, 1);  // 115 us -> L1
  EXPECT_EQ(data.flow_lines[2].source_level, 2);  // 125 us -> L2
  EXPECT_EQ(data.flow_lines[3].source_level, 3);  // 140 us -> L3
  EXPECT_EQ(data.flow_lines[5].source_level, 3);  // 200 us -> L3 zero-dur
  EXPECT_EQ(data.flow_lines[6].source_level, 3);  // repeated 200 us -> L3
  EXPECT_EQ(data.flow_lines[7].source_level, 2);  // 220 us -> L2
  EXPECT_EQ(data.flow_lines[8].source_level, 1);  // 270 us -> L1
  EXPECT_EQ(data.flow_lines[8].target_level, 0);  // 350 us -> fallback L0
}

TEST_F(DataProviderPackedTest, ProtoFlowSweepFiveHopChainWithMissingMiddleTid) {
  FlameChartTimelineData data;
  data.time_origin_ps = 0ULL;
  data.interned_string_pool = {"", "op"};

  // Thread (1, 10): levels [0, 2) with nested child at L1 [10, 50] us.
  AppendPackedLevelForFlowTest(data, 1, 10, "", {{0ULL, 100'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{10'000'000ULL, 40'000'000ULL}});
  // Thread (1, 20): levels [2, 4) with nested child at L3 [20, 60] us.
  AppendPackedLevelForFlowTest(data, 1, 20, "", {{0ULL, 100'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 20, "",
                               {{20'000'000ULL, 40'000'000ULL}});
  // Thread (1, 40): levels [4, 6) with nested child at L5 [70, 90] us.
  AppendPackedLevelForFlowTest(data, 1, 40, "", {{0ULL, 100'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 40, "",
                               {{70'000'000ULL, 20'000'000ULL}});
  auto add_group = [&](ThreadId tid, int start_lvl) {
    Group g;
    g.name = absl::StrCat("T", tid);
    g.start_level = start_lvl;
    g.level_count = 2;
    g.pid = 1;
    g.tid = tid;
    g.local_name_ids = {1};
    data.groups.push_back(std::move(g));
  };
  add_group(10, 0);
  add_group(20, 2);
  add_group(40, 4);
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {
          {{1, 10}, {.start_level = 0, .end_level = 2}},
          {{1, 20}, {.start_level = 2, .end_level = 4}},
          {{1, 40}, {.start_level = 4, .end_level = 6}},
  };
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels;

  // 5-endpoint flow chain: tid 10 -> tid 20 -> MISSING tid 30 -> tid 40 -> tid
  // 10. Hops (20->30) and (30->40) are skipped; `kWriteNextSource` MUST NOT
  // attach from hop (10->20) onto hop (40->10)!
  TraceInformation<ProtoEventRef> trace_info;
  trace_info.flow_events_by_id.Append(
      99, FlowEndpoint{.pid = 1, .tid = 10, .ts = 15.0});
  trace_info.flow_events_by_id.Append(
      99, FlowEndpoint{.pid = 1, .tid = 20, .ts = 25.0});
  trace_info.flow_events_by_id.Append(
      99, FlowEndpoint{.pid = 1, .tid = 30, .ts = 40.0});
  trace_info.flow_events_by_id.Append(
      99, FlowEndpoint{.pid = 1, .tid = 40, .ts = 75.0});
  trace_info.flow_events_by_id.Append(
      99, FlowEndpoint{.pid = 1, .tid = 10, .ts = 85.0});
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  ASSERT_EQ(data.flow_lines.size(), 2u);
  // Hop 0: tid 10 @ 15 us (L1) -> tid 20 @ 25 us (L3).
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 3);
  // Hop 1: tid 40 @ 75 us (L5) -> tid 10 @ 85 us (L0).
  // If kWriteNextSource leaked across missing tid 30, source_level would be 3!
  EXPECT_EQ(data.flow_lines[1].source_level, 5);
  EXPECT_EQ(data.flow_lines[1].target_level, 0);
}

TEST_F(DataProviderPackedTest, ProtoFlowSweepMultiProcessPerPidAsyncFallback) {
  FlameChartTimelineData data;
  data.time_origin_ps = 10'000'000ULL;  // 10 us.
  data.interned_string_pool = {"", "op"};

  // PID 1 sync thread (tid=10) at L0: covers [10, 20] us only.
  AppendPackedLevelForFlowTest(data, 1, 10, "SyncP1",
                               {{10'000'000ULL, 10'000'000ULL}});
  // PID 1 async track (tid=10) at L1: covers [50, 80] us.
  AppendPackedLevelForFlowTest(data, 1, 10, "AsyncP1",
                               {{50'000'000ULL, 30'000'000ULL}});
  // PID 2 sync thread (tid=10) at L2..L3 (no async tracks on PID 2):
  // L2: [10, 100] us, L3: [50, 70] us.
  AppendPackedLevelForFlowTest(data, 2, 10, "",
                               {{10'000'000ULL, 90'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 2, 10, "",
                               {{50'000'000ULL, 20'000'000ULL}});
  Group g_p2;
  g_p2.name = "SyncP2";
  g_p2.start_level = 2;
  g_p2.level_count = 2;
  g_p2.pid = 2;
  g_p2.tid = 10;
  g_p2.local_name_ids = {1};
  data.groups.push_back(std::move(g_p2));
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {
          {{1, 10}, {.start_level = 0, .end_level = 1}},
          {{2, 10}, {.start_level = 2, .end_level = 4}},
  };
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels = {
          {1, {{"AsyncP1", {.start_level = 1, .end_level = 2}}}},
  };

  TraceInformation<ProtoEventRef> trace_info;
  // Flow 1: PID 1 sync @ 15 us (hits L0) -> PID 1 @ 60 us (misses L0, falls
  // back to AsyncP1 at L1!).
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = 15.0});
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = 60.0});
  // Flow 2: PID 2 sync @ 60 us (hits L3 via fast sweep even though PID 1 has
  // async tracks!) -> PID 1 @ 90 us (misses L0 and AsyncP1 -> fallback L0).
  trace_info.flow_events_by_id.Append(
      2, FlowEndpoint{.pid = 2, .tid = 10, .ts = 60.0});
  trace_info.flow_events_by_id.Append(
      2, FlowEndpoint{.pid = 1, .tid = 10, .ts = 90.0});
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  ASSERT_EQ(data.flow_lines.size(), 2u);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
  EXPECT_EQ(data.flow_lines[1].source_level, 3);
  EXPECT_EQ(data.flow_lines[1].target_level, 0);
}

TEST_F(DataProviderPackedTest, ProtoFlowSweepOutOfRangeTsAndLevelStatsPruning) {
  FlameChartTimelineData data;
  data.time_origin_ps = 50'000'000ULL;  // 50 us.
  data.interned_string_pool = {"", "op"};

  // Thread (1, 10) spans levels [0, 4):
  // L0: [50, 200] us
  // L1: empty level!
  // L2: [100, 120] us (triggers whole-level & suffix level_stats pruning)
  // L3: [105, 115] us
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{50'000'000ULL, 150'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "", {});
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{100'000'000ULL, 20'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{105'000'000ULL, 10'000'000ULL}});
  Group g;
  g.name = "PrunedThread";
  g.start_level = 0;
  g.level_count = 4;
  g.pid = 1;
  g.tid = 10;
  g.local_name_ids = {1};
  data.groups.push_back(std::move(g));
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {{{1, 10}, {.start_level = 0, .end_level = 4}}};
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels;

  // Test negative ts, max_ps < time_origin_ps (10 us < 50 us), mid-range
  // before L2 (70 us), inside L3 (110 us), past L2 max_end_ps (150 us), and
  // > 4.5e9 us (out-of-range fallback).
  const std::vector<Microseconds> probe_ts = {-5.0,  10.0,  70.0,
                                              110.0, 150.0, 5.0e9};
  TraceInformation<ProtoEventRef> trace_info;
  for (size_t i = 0; i + 1 < probe_ts.size(); ++i) {
    trace_info.flow_events_by_id.Append(
        i + 1, FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i]});
    trace_info.flow_events_by_id.Append(
        i + 1, FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i + 1]});
  }
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  ASSERT_EQ(data.flow_lines.size(), probe_ts.size() - 1);
  for (size_t i = 0; i + 1 < probe_ts.size(); ++i) {
    const int expected_src = internal::GetProtoEventFlameChartLevelForTesting(
        FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i]},
        {.start_level = 0, .end_level = 4}, async_levels, data);
    const int expected_dst = internal::GetProtoEventFlameChartLevelForTesting(
        FlowEndpoint{.pid = 1, .tid = 10, .ts = probe_ts[i + 1]},
        {.start_level = 0, .end_level = 4}, async_levels, data);
    EXPECT_EQ(data.flow_lines[i].source_level, expected_src) << "hop " << i;
    EXPECT_EQ(data.flow_lines[i].target_level, expected_dst) << "hop " << i;
  }
}

TEST_F(DataProviderPackedTest,
       ProtoFlowSweepTenThousandEndpointDenseStressParity) {
  FlameChartTimelineData data;
  data.time_origin_ps = 1'000'000ULL;
  data.interned_string_pool = {"", "op"};

  // Build 2 threads, each with 5 nested packed levels (200 events on L0,
  // nested children on L1..L4 with varying gaps).
  constexpr int kLevelsPerThread = 5;
  constexpr int kRootBlocks = 200;
  for (int t = 0; t < 2; ++t) {
    const ThreadId tid = 100 + t;
    const int base_lvl = t * kLevelsPerThread;
    for (int depth = 0; depth < kLevelsPerThread; ++depth) {
      std::vector<std::pair<uint64_t, uint64_t>> spans;
      spans.reserve(kRootBlocks);
      for (int b = 0; b < kRootBlocks; ++b) {
        if (depth >= 3 && (b % 3 == 0)) continue;  // Sparse deeper levels.
        const uint64_t block_start_ps =
            data.time_origin_ps + static_cast<uint64_t>(b) * 100'000'000ULL;
        const uint64_t start_ps =
            block_start_ps + static_cast<uint64_t>(depth) * 10'000'000ULL;
        const uint64_t dur_ps =
            static_cast<uint64_t>(80 - depth * 15) * 1'000'000ULL;
        spans.emplace_back(start_ps, dur_ps);
      }
      AppendPackedLevelForFlowTest(data, 1, tid, "", spans);
    }
    Group grp;
    grp.name = absl::StrCat("DenseT", t);
    grp.start_level = base_lvl;
    grp.level_count = kLevelsPerThread;
    grp.pid = 1;
    grp.tid = tid;
    grp.local_name_ids = {1};
    data.groups.push_back(std::move(grp));
  }
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {
          {{1, 100}, {.start_level = 0, .end_level = 5}},
          {{1, 101}, {.start_level = 5, .end_level = 10}},
  };
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels;

  // Generate 10,000 endpoints across 2,500 4-endpoint chains in pseudo-random
  // flow_id and timestamp order.
  constexpr size_t kNumFlows = 2500;
  constexpr size_t kEndpointsPerFlow = 4;
  TraceInformation<ProtoEventRef> trace_info;
  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_rng = [&rng]() -> uint64_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };

  for (size_t f = 0; f < kNumFlows; ++f) {
    const uint64_t flow_id = ((f * 7919u) % kNumFlows) + 1ULL;
    for (size_t e = 0; e < kEndpointsPerFlow; ++e) {
      const ThreadId tid = 100 + static_cast<ThreadId>(next_rng() % 2);
      const uint64_t block = next_rng() % kRootBlocks;
      const uint64_t offset_ps = next_rng() % 95'000'000ULL;
      const uint64_t ts_ps =
          data.time_origin_ps + block * 100'000'000ULL + offset_ps;
      trace_info.flow_events_by_id.Append(
          flow_id,
          FlowEndpoint{.pid = 1,
                       .tid = tid,
                       .ts = static_cast<double>(ts_ps) / 1e6,
                       .event_index = 0,
                       .category = tsl::profiler::ContextType::kGpuLaunch});
    }
  }
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  ASSERT_EQ(data.flow_lines.size(), kNumFlows * (kEndpointsPerFlow - 1));

  // Verify 100% bit-exact parity of every single flow line against the scalar
  // reference oracle (`GetEventFlameChartLevel`).
  size_t line_idx = 0;
  trace_info.flow_events_by_id.ForEachGroup([&](uint64_t /*flow_id*/,
                                                const auto& group) {
    for (size_t i = 0; i + 1 < group.size(); ++i) {
      const FlowEndpoint u = group[i];
      const FlowEndpoint v = group[i + 1];
      const int expected_src = internal::GetProtoEventFlameChartLevelForTesting(
          u, thread_levels.at({u.pid, u.tid}), async_levels, data);
      const int expected_dst = internal::GetProtoEventFlameChartLevelForTesting(
          v, thread_levels.at({v.pid, v.tid}), async_levels, data);
      ASSERT_EQ(data.flow_lines[line_idx].source_level, expected_src)
          << "line " << line_idx;
      ASSERT_EQ(data.flow_lines[line_idx].target_level, expected_dst)
          << "line " << line_idx;
      ++line_idx;
    }
  });
  EXPECT_EQ(line_idx, data.flow_lines.size());
}

TEST_F(DataProviderPackedTest,
       ProcessPrepackedStreamedTraceEventsCapturesStartPsBeforeHeaderRelease) {
  for (const bool with_end_ps : {false, true}) {
    constexpr uint64_t kExactStartPs = 100'000'000'000'001ULL;
    auto header = std::make_unique<xprof::TraceDataResponse>();
    header->set_full_timespan_start_ps(kExactStartPs);
    if (with_end_ps) {
      header->set_full_timespan_end_ps(kExactStartPs + 10'000'000'000ULL);
    }
    AddProtoProcess(*header, 1, "device:TPU:0", {{1, "Stream 0"}});

    std::vector<std::string> interned_strings = {"", "op"};
    std::unique_ptr<StagedPackedTrack> track = MakeStagedTrack(
        /*pid=*/1, /*tid=*/1, TrackKind::kSync,
        {TrackEvent{.ts_ps = kExactStartPs + 5'000'000ULL,
                    .dur_ps = 1'000'000ULL,
                    .name_index = 1}},
        kExactStartPs);

    std::vector<StagedPackedTrack*> staged_complete = {track.get()};
    std::vector<CounterEvent> counters;
    Timeline tl(palette_);
    DataProvider dp;
    bool released = false;
    dp.ProcessPrepackedStreamedTraceEvents(
        *header, std::move(interned_strings), staged_complete, {}, {},
        std::move(counters),
        [&header, &released]() {
          released = true;
          header.reset();
        },
        [] {}, tl, std::nullopt);
    EXPECT_TRUE(released);
    ASSERT_EQ(tl.timeline_data().total_events(), 1u);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, kExactStartPs)
        << "with_end_ps=" << with_end_ps;
  }
}

TEST_F(DataProviderPackedTest, ProtoFlowSweepHighTimestampUlpBoundaryParity) {
  FlameChartTimelineData data;
  data.time_origin_ps = 90'000'000'000'000ULL;  // 90 s.
  data.interned_string_pool = {"", "op"};

  // Level 0: wider root span [90 s, 130 s].
  // Level 1: span [100 s, 110 s + 32 ps] where EntryStartUs + EntryTotalUs
  // exceeds max_end_ps / 1e6 by 1 ULP (> 1e-9 fixed epsilon at 110 s).
  constexpr uint64_t kL1StartPs = 100'000'000'000'000ULL;
  constexpr uint64_t kL1DurPs = 10'000'000'000'032ULL;
  AppendPackedLevelForFlowTest(
      data, 1, 10, "", {{90'000'000'000'000ULL, 40'000'000'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "", {{kL1StartPs, kL1DurPs}});
  Group g;
  g.name = "HighTsThread";
  g.start_level = 0;
  g.level_count = 2;
  g.pid = 1;
  g.tid = 10;
  g.local_name_ids = {1};
  data.groups.push_back(std::move(g));
  data.RebuildLevelToGroupIndex();

  const Microseconds boundary_ts = data.EntryStartUs(1) + data.EntryTotalUs(1);
  ASSERT_GT(boundary_ts,
            static_cast<double>(data.level_stats[1].max_end_ps) / 1e6 + 1e-9);

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {{{1, 10}, {.start_level = 0, .end_level = 2}}};
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels;

  TraceInformation<ProtoEventRef> trace_info;
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = boundary_ts});
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = boundary_ts});
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  const int expected = internal::GetProtoEventFlameChartLevelForTesting(
      FlowEndpoint{.pid = 1, .tid = 10, .ts = boundary_ts},
      {.start_level = 0, .end_level = 2}, async_levels, data);
  EXPECT_EQ(expected, 1);
  ASSERT_EQ(data.flow_lines.size(), 1u);
  EXPECT_EQ(data.flow_lines[0].source_level, expected);
  EXPECT_EQ(data.flow_lines[0].target_level, expected);
}

TEST_F(DataProviderPackedTest,
       ExtractProtoAsyncAndCounterEventsClampNegativeDeltaUnderflow) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("async_op");
  resp.add_interned_strings("mem_counter");
  xprof::Process* proc = resp.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("device:TPU:0");

  xprof::TraceEventSeries* async_s = resp.add_async_events();
  async_s->mutable_metadata()->set_process_id(1);
  async_s->mutable_metadata()->set_thread_id(7);
  async_s->mutable_metadata()->set_name_ref(1);
  async_s->add_deltas(100'000LL);
  async_s->add_durations(50'000ULL);
  // Negative delta exceeding current_ts_ps must clamp to 0 rather than wrap.
  async_s->add_deltas(-500'000LL);
  async_s->add_durations(25'000ULL);

  xprof::TraceEventSeries* cnt_s = resp.add_counter_events();
  cnt_s->mutable_metadata()->set_process_id(1);
  cnt_s->mutable_metadata()->set_name_ref(2);
  cnt_s->add_deltas(100'000LL);
  cnt_s->add_event_metadata()->set_counter_value_double(1.0);
  cnt_s->add_deltas(-500'000LL);
  cnt_s->add_event_metadata()->set_counter_value_double(2.0);

  // Verify direct proto ingestion path.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    const FlameChartTimelineData& d = tl.timeline_data();
    AssertTimelineDataInvariants(d);
    ASSERT_EQ(d.total_events(), 2u);
    EXPECT_EQ(d.EntryStartPs(0), 0ULL);
    EXPECT_EQ(d.EntryStartPs(1), 100'000ULL);
    ASSERT_EQ(d.counter_data_by_group_index.size(), 1u);
    const CounterData& cd = d.counter_data_by_group_index.begin()->second;
    EXPECT_THAT(cd.timestamps, ElementsAre(0.0, 0.1));
    EXPECT_THAT(cd.values, ElementsAre(2.0, 1.0));
  }

  // Verify serialized zero-copy wire ingestion path.
  {
    const std::string wire = resp.SerializeAsString();
    Timeline tl(palette_);
    DataProvider dp;
    ASSERT_TRUE(dp.ProcessSerializedTraceEvents(wire, tl));
    const FlameChartTimelineData& d = tl.timeline_data();
    AssertTimelineDataInvariants(d);
    ASSERT_EQ(d.total_events(), 2u);
    EXPECT_EQ(d.EntryStartPs(0), 0ULL);
    EXPECT_EQ(d.EntryStartPs(1), 100'000ULL);
    ASSERT_EQ(d.counter_data_by_group_index.size(), 1u);
    const CounterData& cd = d.counter_data_by_group_index.begin()->second;
    EXPECT_THAT(cd.timestamps, ElementsAre(0.0, 0.1));
    EXPECT_THAT(cd.values, ElementsAre(2.0, 1.0));
  }
}

TEST_F(DataProviderPackedTest,
       ProcessCompressedTraceEventsHandlesLargeField1SliceOver1MiB) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "large_op"});
  AddProtoProcess(resp, 1, "device:TPU:0", {{1, "Stream 0"}});

  // Create >1 MiB single field-1 TraceEventSeries to exercise incremental
  // large_slice_staging_ in IncrementalWireSplitter.
  xprof::TraceEventSeries* s = resp.add_complete_events();
  s->mutable_metadata()->set_process_id(1);
  s->mutable_metadata()->set_thread_id(1);
  s->mutable_metadata()->set_name_ref(1);
  constexpr int kNumEvents = 160000;
  for (int i = 0; i < kNumEvents; ++i) {
    s->add_deltas(1'000'000ULL);
    s->add_durations(500'000ULL);
    s->add_name_refs(1);
  }
  const std::string wire = resp.SerializeAsString();
  ASSERT_GT(wire.size(), size_t{1} << 20);

  Timeline tl(palette_);
  DataProvider dp;
  ASSERT_TRUE(dp.ProcessCompressedTraceEvents(CompressWire(wire), tl));
  EXPECT_EQ(tl.timeline_data().total_events(), static_cast<size_t>(kNumEvents));
}

TEST_F(DataProviderPackedTest, ProtoFlowSweepUlpGallopAndFallbackEdges) {
  // 1. Exact IEEE-754 ULP decrement in MaxStartPsAtOrBelowUs (--max_ps) +
  // ts == 0.0 + galloping binary search (step 1->2->4->8, hi clamp, lo<hi
  // bisection) + missing/mismatched level_stats + async fallback.
  FlameChartTimelineData data;
  constexpr uint64_t kOriginPs = 100'000'000'000'000ULL;
  data.time_origin_ps = kOriginPs;
  data.interned_string_pool = {"", "op"};

  // Level 0..1: ULP boundary thread (pid=1, tid=10).
  // ts_ulp = 0x1.7d784000003abp+26 (~100000000.00001399 us):
  // static_cast<uint64_t>(ts_ulp * 1e6) == 100000000000014ULL, whose double
  // / 1e6 > ts_ulp, so MaxStartPsAtOrBelowUs MUST decrement to ...013ULL.
  const double ts_ulp = 0x1.7d784000003abp+26;
  ASSERT_EQ(static_cast<uint64_t>(ts_ulp * 1e6), 100'000'000'000'014ULL);
  ASSERT_GT(static_cast<double>(100'000'000'000'014ULL) / 1e6, ts_ulp);
  AppendPackedLevelForFlowTest(data, 1, 10, "", {{kOriginPs + 13ULL, 50ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "", {{kOriginPs + 14ULL, 50ULL}});
  Group g_ulp;
  g_ulp.name = "UlpThread";
  g_ulp.start_level = 0;
  g_ulp.level_count = 2;
  g_ulp.pid = 1;
  g_ulp.tid = 10;
  g_ulp.local_name_ids = {1};
  data.groups.push_back(std::move(g_ulp));

  // Level 2..3: Galloping thread (pid=1, tid=20) with 16 events on level 3.
  AppendPackedLevelForFlowTest(data, 1, 20, "", {{kOriginPs, 200'000'000ULL}});
  std::vector<std::pair<uint64_t, uint64_t>> gallop_spans;
  for (uint64_t k = 0; k < 16; ++k) {
    gallop_spans.push_back(
        {kOriginPs + 10'000'000ULL + k * 10'000'000ULL, 5'000'000ULL});
  }
  AppendPackedLevelForFlowTest(data, 1, 20, "", gallop_spans);
  // Corrupt level_stats[3].count to exercise stats-mismatch fallback too.
  data.level_stats[3].count = 0;
  Group g_gal;
  g_gal.name = "GallopThread";
  g_gal.start_level = 2;
  g_gal.level_count = 2;
  g_gal.pid = 1;
  g_gal.tid = 20;
  g_gal.local_name_ids = {1};
  data.groups.push_back(std::move(g_gal));

  // Level 4..5: Async tracks for pid=1 (tid=99 mismatch, tid=20 match).
  AppendPackedLevelForFlowTest(data, 1, 99, "AsyncWrongTid",
                               {{kOriginPs, 300'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 20, "AsyncMatchTid",
                               {{kOriginPs + 1'000'000ULL, 4'000'000ULL},
                                {kOriginPs + 180'000'000ULL, 10'000'000ULL}});
  // Level 6: Thread with mismatched group tid (all_levels_match_tid=false).
  AppendPackedLevelForFlowTest(data, 1, 999, "MismatchedGroup",
                               {{kOriginPs, 10'000'000ULL}});
  data.RebuildLevelToGroupIndex();

  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {
          {{1, 10}, {.start_level = 0, .end_level = 2}},
          {{1, 20}, {.start_level = 2, .end_level = 4}},
          {{1, 30}, {.start_level = 6, .end_level = 7}},
  };
  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels = {
          {1,
           {{"AsyncWrongTid", {.start_level = 4, .end_level = 5}},
            {"AsyncMatchTid", {.start_level = 5, .end_level = 6}}}},
  };

  TraceInformation<ProtoEventRef> trace_info;
  // Flow 1: ULP boundary must resolve to level 0 (NOT level 1!).
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = ts_ulp});
  trace_info.flow_events_by_id.Append(
      1, FlowEndpoint{.pid = 1, .tid = 10, .ts = ts_ulp});
  // Flow 2: Galloping sweep across 16 events (before first, inside 0, exact
  // start of 6 so bisection hits mid == max_rel_ps, jump to 14 hitting hi clamp
  // at end_off, exact end 15, after 15 -> async match, and far past -> async
  // miss) + ts=0.0 (< time_origin_ps with has_pid_async=true!).
  const double base_us = static_cast<double>(kOriginPs) / 1e6;
  const std::vector<double> gallop_ts = {
      0.0,              // max_ps == 0 < time_origin_ps with has_pid_async=true
      base_us + 2.0,    // < first L3 event (cursor == start_off), covered by L2
      base_us + 12.0,   // L3 event 0
      base_us + 70.0,   // L3 event 6 exact start (step 1->2->4, bisect mid==eq)
      base_us + 152.0,  // L3 event 14 (step 1->2->4->8, hi=end_off clamp)
      base_us + 165.0,  // L3 event 15 exact end
      base_us + 185.0,  // L2 + L5
      base_us + 250.0,  // uncovered by L2/L3/L5 -> stays at start_level=2
  };
  for (double ts : gallop_ts) {
    trace_info.flow_events_by_id.Append(
        2, FlowEndpoint{.pid = 1, .tid = 20, .ts = ts});
  }
  // Flow 3: Fallback paths (negative ts, direct-resolved middle hop at tid=30
  // exercising prev_v_resolved_level reuse, and huge ts).
  trace_info.flow_events_by_id.Append(
      3, FlowEndpoint{.pid = 1, .tid = 30, .ts = -1.0});
  trace_info.flow_events_by_id.Append(
      3, FlowEndpoint{.pid = 1, .tid = 30, .ts = base_us + 1.0});
  trace_info.flow_events_by_id.Append(
      3, FlowEndpoint{.pid = 1, .tid = 30, .ts = 5.0e9});
  // Flow 4: Unknown tid -> empty flow range (range_end == range_begin).
  trace_info.flow_events_by_id.Append(
      4, FlowEndpoint{.pid = 1, .tid = 777, .ts = base_us});
  trace_info.flow_events_by_id.Append(
      4, FlowEndpoint{.pid = 1, .tid = 777, .ts = base_us + 1.0});
  trace_info.flow_events_by_id.SortForFinalize();

  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(
      trace_info, thread_levels, async_levels, {}, data, bounds, palette_);

  // Verify ULP line resolved to level 0, NOT 1.
  const FlameChartTimelineData::FlowLineRange r1 =
      data.flow_line_ranges_by_flow_id.at(1);
  ASSERT_EQ(r1.end - r1.begin, 1u);
  EXPECT_EQ(data.flow_lines[r1.begin].source_level, 0);
  EXPECT_EQ(data.flow_lines[r1.begin].target_level, 0);

  // Verify bit-exact parity of every emitted line against scalar oracle.
  const FlameChartTimelineData::FlowLineRange r2 =
      data.flow_line_ranges_by_flow_id.at(2);
  ASSERT_EQ(r2.end - r2.begin, gallop_ts.size() - 1);
  EXPECT_EQ(data.flow_lines[r2.begin + 1].target_level, 3);
  EXPECT_EQ(data.flow_lines[r2.begin + 2].target_level, 3);
  EXPECT_EQ(data.flow_lines[r2.begin + 3].target_level, 3);
  EXPECT_EQ(data.flow_lines[r2.begin + 4].target_level, 3);
  EXPECT_FALSE(data.flow_line_ranges_by_flow_id.contains(4));

  // Verify async fallback directly on GetProtoEventFlameChartLevelForTesting
  // (covers tid mismatch + match + miss).
  EXPECT_EQ(internal::GetProtoEventFlameChartLevelForTesting(
                FlowEndpoint{.pid = 1, .tid = 20, .ts = base_us + 185.0},
                {.start_level = 6, .end_level = 7}, async_levels, data),
            5);
  EXPECT_EQ(internal::GetProtoEventFlameChartLevelForTesting(
                FlowEndpoint{.pid = 1, .tid = 20, .ts = base_us + 290.0},
                {.start_level = 6, .end_level = 7}, async_levels, data),
            6);
  // Also cover ResolveThreadFlowBucket async fallback when sync start_level
  // misses (sync range has no event at base_us + 185.0).
  FlameChartTimelineData async_only_data = data;
  async_only_data.flow_lines.clear();
  async_only_data.flow_line_ranges_by_flow_id.clear();
  async_only_data.level_stats.clear();  // Covers missing level_stats branch.
  TraceInformation<ProtoEventRef> async_ti;
  async_ti.flow_events_by_id.Append(
      10, FlowEndpoint{.pid = 1, .tid = 20, .ts = base_us + 250.0});
  async_ti.flow_events_by_id.Append(
      10, FlowEndpoint{.pid = 1, .tid = 20, .ts = base_us + 185.0});
  async_ti.flow_events_by_id.SortForFinalize();
  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      narrow_sync = {{{1, 20}, {.start_level = 3, .end_level = 4}}};
  internal::GenerateProtoFlowLinesForTesting(async_ti, narrow_sync,
                                             async_levels, {}, async_only_data,
                                             bounds, palette_);
  ASSERT_EQ(async_only_data.flow_lines.size(), 1u);
  EXPECT_EQ(async_only_data.flow_lines[0].source_level, 5);
  EXPECT_EQ(async_only_data.flow_lines[0].target_level, 3);
}

TEST_F(DataProviderPackedTest, WireSplitterAsyncAndIntervalFallbackEdges) {
  // 1. IncrementalWireSplitter error branches + field-3 async slices + fixed
  // fields via ProcessCompressedTraceEvents.
  {
    Timeline tl(palette_);
    DataProvider dp;
    const std::vector<std::string> bad_wires = {
        std::string("\x00", 1),           // field_num == 0
        std::string("\x13", 1),           // wire_type 3
        std::string("\x14", 1),           // wire_type 4
        std::string("\x16", 1),           // wire_type 6
        std::string("\x17", 1),           // wire_type 7
        std::string("\x18\x01", 2),       // field 3 wt 0
        std::string("\x80", 1),           // mid-varint EOF
        std::string(9, '\x80') + '\x02',  // tag 10th byte > 1
        std::string("\x0A", 1) + std::string(9, '\x80') + '\x02',  // f1 len
        std::string("\x10", 1) + std::string(9, '\x80') + '\x02',  // nf1 var
        std::string("\x12", 1) + std::string(9, '\x80') + '\x02',  // nf1 len
        std::string("\x1A\x01\x80", 3),  // bad field-3 slice
    };
    for (const std::string& bw : bad_wires) {
      EXPECT_FALSE(dp.ProcessCompressedTraceEvents(CompressWire(bw), tl));
    }

    // Valid compressed response with field-3 async slice + fixed fields.
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "async_f3", "gpu_launch"});
    AddProtoProcess(resp, 1, "Device 0");
    xprof::TraceEventSeries* as =
        AddProtoAsyncSeries(resp, 1, 0, 1, {100'000'000LL}, {50'000'000ULL});
    as->add_name_refs(1);
    xprof::TraceEventMetadata* am = as->add_event_metadata();
    am->set_group_id(7);
    am->set_flow_id(3);
    am->set_flow_category(2);
    ASSERT_TRUE(dp.ProcessCompressedTraceEvents(
        CompressWire(resp.SerializeAsString()), tl));
    ASSERT_EQ(tl.timeline_data().total_events(), 1u);
    EXPECT_EQ(tl.timeline_data().GetEntryArgs(0).at("group_id"), "7");
  }

  // 2. ExtractProtoAsyncEvents (proto + wire) edge cases: OOB refs, short
  // durations/name_refs, end ts <= begin ts, begin flow_category < 0 paired
  // with end flow_category >= 0, unclosed per-event name_refs, plus wire
  // fallback (!can_stream_directly valid & invalid), invalid cursor, and
  // truncated mid-read.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "AsyncA", "AsyncB", "gpu_launch", "mod(1)"});
    AddProtoProcess(resp, 1, "Device 0", {{1, kXlaModules}, {2, "T2"}});

    // XLA Modules with short name_refs & durations (AppendSeriesModuleIntervals
    // fallback branches).
    xprof::TraceEventSeries* ms = AddProtoCompleteSeries(
        resp, 1, 1, 4, {100'000'000LL, 100'000'000LL}, {200'000'000ULL});
    ms->add_name_refs(4);

    // Zero-delta complete series + short-duration complete series.
    AddProtoCompleteSeries(resp, 1, 2, 0);
    AddProtoCompleteSeries(resp, 1, 2, 0, {150'000'000LL});

    // Async series with per-event name_refs:
    // - ev 0 & 1: flow_id=0 pair where begin has flow_category=-1 and end has
    //   flow_category_ref=3 + ts <= begin.ts (negative delta), OOB refs.
    // - ev 2: unclosed per-event name_ref=2; ev 3 falls back to metadata ref.
    xprof::TraceEventSeries* as = AddProtoAsyncSeries(
        resp, 1, 0, 1,
        {200'000'000LL, -10'000'000LL, 20'000'000LL, 10'000'000LL}, {0ULL});
    as->add_name_refs(1);
    as->add_name_refs(1);
    as->add_name_refs(2);
    xprof::TraceEventMetadata* m0 = as->add_event_metadata();
    m0->set_hlo_op_ref(99);
    m0->set_hlo_module_ref(99);
    as->add_event_metadata()->set_flow_category(3);

    // Counter events: 2 counters with same name (1 empty, 1 populated) +
    // missing metadata + empty metadata (neither double nor uint64) + second
    // counter name on same PID.
    AddProtoCounterSeries(resp, 1, 1);
    xprof::TraceEventSeries* c_pop = AddProtoCounterSeries(resp, 1, 1);
    c_pop->add_deltas(0LL);           // ts_us == 0.0
    c_pop->add_event_metadata();      // Neither double nor uint64.
    c_pop->add_deltas(50'000'000LL);  // No event_metadata at i=1.
    AddProtoCounterSeries(resp, 1, 2, {{10'000'000LL, 3.0}});

    Timeline tl_proto(palette_);
    DataProvider dp_proto;
    dp_proto.ProcessTraceEvents(resp, tl_proto);
    EXPECT_GT(tl_proto.timeline_data().total_events(), 2u);

    // Wire path: exercises wire async unclosed per-event name_refs +
    // BuildProcessTrackIntervals fallback (!can_stream_directly valid &
    // malformed) + ExtractProtoAsyncEvents wire fallback/errors.
    std::string wire = resp.SerializeAsString();
    // Append an XLA Modules wire series with unknown field 99
    // (!can_stream_directly, valid proto).
    std::string mod_wire = ms->SerializeAsString();
    AppendWireVarint(mod_wire, (99ULL << 3) | 0ULL);
    AppendWireVarint(mod_wire, 1ULL);
    AppendWireLdField(wire, 1, mod_wire);
    // Append an async wire series with unknown field 99 (!can_stream_directly,
    // valid proto).
    std::string async_wire = as->SerializeAsString();
    AppendWireVarint(async_wire, (99ULL << 3) | 0ULL);
    AppendWireVarint(async_wire, 1ULL);
    AppendWireLdField(wire, 3, async_wire);

    // Append streamable wire async series WITH and WITHOUT per-event name_refs
    // containing unclosed Begins (flow_id=0) to hit both wire unclosed drains.
    xprof::TraceEventSeries streamable_unclosed_as;
    PopulateProtoSeries(&streamable_unclosed_as, 1, 0, 1, {50'000'000LL},
                        {0ULL});
    streamable_unclosed_as.add_name_refs(2);
    AppendWireLdField(wire, 3, streamable_unclosed_as.SerializeAsString());
    xprof::TraceEventSeries streamable_unclosed_series_name;
    PopulateProtoSeries(&streamable_unclosed_series_name, 1, 0, 2,
                        {60'000'000LL}, {0ULL});
    AppendWireLdField(wire, 3,
                      streamable_unclosed_series_name.SerializeAsString());

    Timeline tl_wire(palette_);
    DataProvider dp_wire;
    ASSERT_TRUE(dp_wire.ProcessSerializedTraceEvents(wire, tl_wire));
    EXPECT_GT(tl_wire.timeline_data().total_events(), 2u);

    // Wire async error cases: (a) !can_stream_directly + corrupt field 5
    // (TryParseWireSeriesView fails), (b) can_stream_directly + overlong
    // 11-byte varint in field 6 event_metadata_indices (!cursor.valid()),
    // (c) can_stream_directly + corrupt field 5 (ReadNext fails).
    xprof::TraceDataResponse base_hdr;
    AddInternedStrings(base_hdr, {"", "A"});
    const std::string hdr_wire = base_hdr.SerializeAsString();

    std::string bad_async_fallback = async_wire;
    AppendWireLdField(bad_async_fallback, 5, "\x80");
    EXPECT_FALSE(dp_wire.ProcessSerializedTraceEvents(
        absl::StrCat(hdr_wire, WireLdField(3, bad_async_fallback)), tl_wire));

    xprof::TraceEventSeries minimal_as;
    PopulateProtoSeries(&minimal_as, 1, 0, 1, {1000LL}, {});
    minimal_as.add_event_metadata();
    std::string bad_cursor_as = minimal_as.SerializeAsString();
    // 11-byte overlong varint: CountPackedVarints accepts it, while
    // WireSeriesCursor::Init ReadVarintInt32 rejects it (!cursor.valid()).
    AppendWireLdField(
        bad_cursor_as, 6,
        absl::string_view("\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x01", 11));
    EXPECT_FALSE(dp_wire.ProcessSerializedTraceEvents(
        absl::StrCat(hdr_wire, WireLdField(3, bad_cursor_as)), tl_wire));

    xprof::TraceEventSeries minimal_as2;
    PopulateProtoSeries(&minimal_as2, 1, 0, 1, {1000LL}, {});
    std::string bad_read_as = minimal_as2.SerializeAsString();
    AppendWireLdField(bad_read_as, 5, "\x80");
    EXPECT_FALSE(dp_wire.ProcessSerializedTraceEvents(
        absl::StrCat(hdr_wire, WireLdField(3, bad_read_as)), tl_wire));
  }
}

TEST_F(DataProviderPackedTest,
       PrepackedStreamedCompleteAsyncCounterHloAndSnapshotEdges) {
  // 1. PackProcessCompleteTracks edges: unranked MPMD, default collapsed track,
  // expand_all_processes_by_default, inverted full_timespan, empty thread name,
  // unclosed async at ts=0, and >65,536 events shrinking track_buffer.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.set_expand_all_processes_by_default(true);
    dp.SetDefaultCollapsedTrackNames({"Collapsed"});

    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "op", "AsyncZero"});
    resp.set_full_timespan_start_ps(500'000'000ULL);
    resp.set_full_timespan_end_ps(100'000'000ULL);  // Inverted -> nullopt.
    xprof::DetailItem* d = resp.add_details();
    d->set_name("mpmd_pipeline_view");
    d->set_value(true);
    AddProtoProcess(resp, 1, "Ranked",
                    {{1, kXlaModules}, {2, "Collapsed"}, {3, ""}},
                    /*sort_index=*/0);
    AddProtoProcess(resp, 2, "Unranked", {{1, kXlaModules}},
                    /*sort_index=*/kMpmdUnrankedSortIndexBase);

    AddProtoCompleteSeries(resp, 1, 2, 1, {1000LL, 1000LL}, {500ULL, 500ULL});
    AddProtoAsyncSeries(resp, 1, 0, 2, {0LL}, {0ULL});

    dp.ProcessTraceEvents(resp, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 3u);
    EXPECT_THAT(GetGroupNames(tl.timeline_data()), Contains("Collapsed"));
  }

  // 2. Empty prepacked input (snapshot_only=true returns false; final splice
  // with incremental_state_!=nullptr and ==nullptr).
  {
    Timeline tl(palette_);
    DataProvider dp;
    xprof::TraceDataResponse empty_hdr;
    // Null incremental_state_ -> auto BeginIncrementalLoad + url range + empty
    // snapshot returns false.
    EXPECT_FALSE(dp.PublishPackedProgressiveSnapshot(
        empty_hdr, {}, {}, {}, {}, {}, std::nullopt, std::make_pair(0.0, 1.0),
        tl));
    // Empty final splice with active incremental_state_.
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_hdr, {}, {}, {}, {}, {}, [] {}, [] {}, tl, std::nullopt);
    dp.FinishIncrementalLoad();
    // Empty final splice without incremental_state_.
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_hdr, {}, {}, {}, {}, {}, [] {}, [] {}, tl, std::nullopt);
    EXPECT_EQ(tl.timeline_data().total_events(), 0u);
  }

  // 3. Full prepacked matrix: staged complete (XLA Modules, XLA Ops, Source
  // code, MPMD ranked & unranked, null & empty tracks), staged async + header
  // async_events with flows + Source code in all 3 sources, header + streamed
  // counters (incl. negative ts_us), unused HLO interval pruning, expanded
  // state change, visible_range_from_url, and refetch with known tracks.
  {
    Timeline tl(palette_);
    DataProvider dp;
    xprof::TraceDataResponse hdr;
    xprof::DetailItem* d = hdr.add_details();
    d->set_name("mpmd_pipeline_view");
    d->set_value(true);
    AddProtoProcess(hdr, 1, "TPU:0",
                    {{1, kXlaModules},
                     {2, kXlaOps},
                     {3, "Source code"},
                     {4, "EmptyThread"}},
                    /*sort_index=*/0);
    AddProtoProcess(hdr, 2, "TPU:1", {{1, kXlaModules}, {2, kXlaOps}},
                    /*sort_index=*/1);
    AddProtoProcess(hdr, 3, "Unranked", {{1, kXlaModules}},
                    /*sort_index=*/kMpmdUnrankedSortIndexBase);
    AddProtoProcess(hdr, 4, "CounterOnly", {}, /*sort_index=*/2);
    AddProtoProcess(hdr, 5, "NoTracks", {}, /*sort_index=*/3);
    AddProtoProcess(hdr, 6, "FallbackSrc", {{1, kXlaOps}}, /*sort_index=*/4);

    // Header proto counter on pid=4 + header fallback async with flow on pid=6.
    AddProtoCounterSeries(hdr, 4, 5, {{100'000'000LL, 7.5}});
    xprof::TraceEventSeries* ha =
        AddProtoAsyncSeries(hdr, 6, 0, 4, {110'000'000LL}, {20'000'000ULL});
    xprof::TraceEventMetadata* ham = ha->add_event_metadata();
    ham->set_flow_id(77);
    ham->set_flow_category(6);

    std::vector<std::string> pool = {"",           "mod_a(1)",    "op_a",
                                     "src.py:1",   "Source code", "HdrCtr",
                                     "gpu_launch", "AsyncStaged"};
    auto t_mod = MakeSingleOpStagedTrack(1, 1, TrackKind::kSync, 100'000'000ULL,
                                         100'000'000ULL, 1, 0ULL, 0, false);
    auto t_ops = MakeSingleOpStagedTrack(1, 2, TrackKind::kSync, 110'000'000ULL,
                                         50'000'000ULL, 2, 0ULL, 0, false);
    auto t_src = MakeSingleOpStagedTrack(1, 3, TrackKind::kSync, 120'000'000ULL,
                                         20'000'000ULL, 3, 0ULL, 0, false);
    // PID 2 has staged XLA Modules, XLA Ops, and staged async "Source code".
    auto t_p2_mod =
        MakeSingleOpStagedTrack(2, 1, TrackKind::kSync, 100'000'000ULL,
                                50'000'000ULL, 1, 0ULL, 0, false);
    auto t_p2_ops =
        MakeSingleOpStagedTrack(2, 2, TrackKind::kSync, 100'000'000ULL,
                                50'000'000ULL, 2, 0ULL, 0, false);
    auto t_empty = MakeStagedTrack(1, 4, TrackKind::kSync, {}, 0ULL, 0,
                                   /*seal=*/false);
    auto t_async_src = MakeSingleOpStagedTrack(
        2, 50, TrackKind::kAsync, 115'000'000ULL, 10'000'000ULL, 4, 0ULL,
        /*name_ref=*/4, /*seal=*/false);
    auto t_async_empty =
        MakeStagedTrack(1, 51, TrackKind::kAsync, {}, 0ULL, 7, /*seal=*/false);

    CounterEvent neg_ctr;
    neg_ctr.pid = 4;
    neg_ctr.name = "StreamCtr";
    neg_ctr.timestamps = {-5.0, 10.0};
    neg_ctr.values = {1.0, 2.0};
    neg_ctr.min_value = 1.0;
    neg_ctr.max_value = 2.0;

    std::vector<StagedPackedTrack*> staged_complete = {
        nullptr,     t_empty.get(),  t_mod.get(),   t_ops.get(),
        t_src.get(), t_p2_mod.get(), t_p2_ops.get()};
    std::vector<StagedPackedTrack*> staged_async = {
        nullptr, t_async_empty.get(), t_async_src.get()};
    const std::vector<ProcessId> async_pids = {2, 6};
    std::vector<CounterEvent> staged_counters = {neg_ctr};

    ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
        hdr, pool, staged_complete, staged_async, async_pids, staged_counters,
        std::make_pair(0.0, 1.0), std::nullopt, tl));
    // Mutate expanded state between snapshot and final splice to verify
    // user-toggled expansion persistence.
    ASSERT_FALSE(tl.timeline_data().groups.empty());
    const bool prev_exp = tl.timeline_data().groups[0].expanded;
    {
      FlameChartTimelineData mutated = tl.timeline_data();
      mutated.groups[0].expanded = !prev_exp;
      tl.SetTimelineData(std::move(mutated));
    }
    ASSERT_NE(tl.timeline_data().groups[0].expanded, prev_exp);

    for (StagedPackedTrack* t :
         {t_mod.get(), t_ops.get(), t_src.get(), t_p2_mod.get(), t_p2_ops.get(),
          t_async_src.get()}) {
      t->Seal(0ULL);
    }
    dp.ProcessPrepackedStreamedTraceEvents(
        hdr, std::move(pool), staged_complete, staged_async, async_pids,
        std::move(staged_counters), [] {}, [] {}, tl,
        std::make_pair(0.05, 0.2));
    dp.FinishIncrementalLoad();
    const FlameChartTimelineData& d1 = tl.timeline_data();
    EXPECT_EQ(d1.total_events(), 7u);
    EXPECT_EQ(d1.GetEntryHloOp(2), "op_a");
    EXPECT_EQ(d1.GetEntryHloModule(2), "mod_a(1)");

    // Refetch + non-MPMD prepacked commit covering known_async_tracks "Source
    // code", unused hlo_op_intervals pop, empty/unnamed/TEC staged tracks, and
    // full_timespan / zero-event origin fallbacks.
    xprof::TraceDataResponse refetch_hdr;
    AddProtoProcess(refetch_hdr, 2, "TPU:1",
                    {{2, kXlaOps}, {4, "EmptyThread"}, {5, "TEC 0"}});
    auto t_p2_ops_unused = MakeSingleOpStagedTrack(
        2, 2, TrackKind::kSync, 100'000'000ULL, 50'000'000ULL);
    auto t_unnamed = MakeSingleOpStagedTrack(2, 99, TrackKind::kSync,
                                             110'000'000ULL, 10'000'000ULL);
    auto t_tec = MakeSingleOpStagedTrack(2, 5, TrackKind::kSync, 120'000'000ULL,
                                         10'000'000ULL);
    std::vector<StagedPackedTrack*> refetch_complete = {
        t_p2_ops_unused.get(), t_unnamed.get(), t_tec.get()};
    dp.PublishPackedProgressiveSnapshot(refetch_hdr, {"", "op_x"}, {}, {}, {},
                                        {}, std::make_pair(1.5, 2.5),
                                        std::nullopt, tl);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 1'500'000'000ULL);
    dp.ProcessPrepackedStreamedTraceEvents(
        refetch_hdr, {"", "op_x"}, refetch_complete, {}, {}, {}, [] {}, [] {},
        tl, std::nullopt);
    dp.ProcessPrepackedStreamedTraceEvents(
        refetch_hdr, {""}, {}, {}, {}, {}, [] {}, [] {}, tl, std::nullopt);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 0ULL);
    dp.FinishIncrementalLoad();
  }

  // 4. SparseUidColumn::operator== edges.
  {
    SparseUidColumn u1;
    u1.Append(0, 10);
    SparseUidColumn u2;
    u2.Append(0, 20);
    SparseUidColumn u3;
    u3.Append(1, 10);
    EXPECT_NE(u1, u2);
    EXPECT_NE(u1, u3);
    EXPECT_EQ(u1, u1);
  }
}

TEST_F(DataProviderPackedTest,
       ProcessProtoTraceEventsResetsIncrementalAndCompactionState) {
  // Run an initial incremental load followed by a deferred refetch so
  // `last_load_was_refetch_` and `HasPendingRefetchUpdate()` are true.
  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents initial;
  initial.flame_events.push_back(CreateCompleteEvent(1, 1, "a", 10.0, 5.0));
  data_provider_.AppendTraceEventsIncremental(std::move(initial), timeline_);
  data_provider_.FinishIncrementalLoad();

  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents refetch;
  refetch.flame_events.push_back(CreateCompleteEvent(1, 1, "b", 20.0, 5.0));
  data_provider_.AppendTraceEventsIncremental(
      std::move(refetch), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);
  ASSERT_TRUE(data_provider_.last_load_was_refetch());
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());

  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "proto_op"});
  AddProtoProcess(resp, 1, "P1", {{1, "T1"}});
  AddProtoCompleteSeries(resp, 1, 1, 1, {1'000'000LL}, {500'000ULL});

  data_provider_.ProcessTraceEvents(resp, timeline_);

  EXPECT_FALSE(data_provider_.was_compacted());
  EXPECT_FALSE(data_provider_.last_load_was_refetch());
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  EXPECT_EQ(timeline_.timeline_data().total_events(), 1u);
}

TEST_F(DataProviderPackedTest,
       ExtractProtoAsyncEventsFlushesTrailingFallbackNameFlow0Unclosed) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "FallbackAsync", "NamedAsync"});
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(10'000'000ULL);
  AddProtoProcess(resp, 1, "P1", {});

  // Series 1 has per-event name_refs shorter than deltas: event 0 uses "Named"
  // (ref 2) and stays unclosed; event 1 falls back to metadata name_ref (ref 1)
  // with flow_id == 0 and remains unclosed at series end.
  xprof::TraceEventSeries* s1 =
      AddProtoAsyncSeries(resp, 1, 10, 1, {1'000'000LL, 1'000'000LL});
  s1->add_name_refs(2);

  // Series 2 starts another flow_id == 0 event with name_ref 1 at ts = 5 us.
  // Series 1's trailing fallback event must have been flushed as unclosed
  // rather than pairing across series with series 2's event.
  AddProtoAsyncSeries(resp, 1, 10, 1, {5'000'000LL});

  std::string serialized;
  ASSERT_TRUE(resp.SerializeToString(&serialized));

  for (bool use_wire : {false, true}) {
    Timeline tl(palette_);
    DataProvider dp;
    if (use_wire) {
      ASSERT_TRUE(
          dp.ProcessSerializedTraceEvents(absl::string_view(serialized), tl));
    } else {
      dp.ProcessTraceEvents(resp, tl);
    }
    const FlameChartTimelineData& data = tl.timeline_data();
    std::vector<std::pair<uint64_t, uint64_t>> fallback_spans;
    for (size_t i = 0; i < data.total_events(); ++i) {
      if (data.GetEntryName(i) == "FallbackAsync") {
        fallback_spans.emplace_back(data.EntryStartPs(i), data.EntryTotalPs(i));
      }
    }
    ASSERT_THAT(fallback_spans, ElementsAre(Pair(2'000'000ULL, 8'000'000ULL),
                                            Pair(5'000'000ULL, 5'000'000ULL)))
        << "use_wire=" << use_wire;
  }
}

TEST_F(DataProviderPackedTest,
       FinalizeUnclosedAsyncAndDoublePsBoundsPast2To53And2To63) {
  // 1. Exact uint64_t picosecond precision above 2^53 ps (no double rounding).
  {
    constexpr uint64_t kBasePs = (uint64_t{1} << 53) + 100ULL;
    constexpr uint64_t kEndPs = (uint64_t{1} << 53) + 123ULL;
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "HighPrecAsync"});
    resp.set_full_timespan_start_ps(kBasePs);
    resp.set_full_timespan_end_ps(kEndPs);
    AddProtoProcess(resp, 1, "P1", {});
    AddProtoAsyncSeries(resp, 1, 1, 1, {static_cast<int64_t>(kBasePs)});

    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    ASSERT_EQ(tl.timeline_data().total_events(), 1u);
    EXPECT_EQ(tl.timeline_data().EntryStartPs(0), kBasePs);
    EXPECT_EQ(tl.timeline_data().EntryTotalPs(0), 23ULL);
  }

  // 2. Timestamps above 2^63 ps (would overflow signed std::llround) +
  // uint64_t end saturation on paired async event.
  {
    constexpr uint64_t kHalfHighPs = uint64_t{1} << 62;
    constexpr uint64_t kHighBasePs = (uint64_t{1} << 63) + 1'000'000ULL;
    constexpr uint64_t kHighEndPs = (uint64_t{1} << 63) + 5'000'000ULL;
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "HighU64Async"});
    resp.set_full_timespan_start_ps(kHalfHighPs);
    resp.set_full_timespan_end_ps(kHighEndPs);
    AddProtoProcess(resp, 1, "P1", {});
    // Two positive sint64 deltas advance current_ts_ps past 2^63 ps.
    AddProtoAsyncSeries(resp, 1, 1, 1,
                        {static_cast<int64_t>(kHalfHighPs),
                         static_cast<int64_t>(kHalfHighPs + 1'000'000ULL)},
                        {1000ULL, 0ULL});

    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    ASSERT_EQ(tl.timeline_data().total_events(), 2u);
    EXPECT_EQ(tl.timeline_data().EntryStartPs(1), kHighBasePs);
    EXPECT_EQ(tl.timeline_data().EntryTotalPs(1), 4'000'000ULL);

    // Paired async event whose ts_ps + dur_ps overflows uint64_t clamps cleanly
    // to uint64_t::max().
    xprof::TraceDataResponse sat_resp;
    AddInternedStrings(sat_resp, {"", "SatAsync"});
    AddProtoProcess(sat_resp, 1, "P1", {});
    AddProtoAsyncSeries(sat_resp, 1, 1, 1,
                        {std::numeric_limits<int64_t>::max(),
                         std::numeric_limits<int64_t>::max()},
                        {10ULL, 100ULL});
    Timeline sat_tl(palette_);
    DataProvider sat_dp;
    sat_dp.ProcessTraceEvents(sat_resp, sat_tl);
    EXPECT_EQ(sat_tl.timeline_data().total_events(), 2u);
  }

  // 3. DoublePsToUint64 boundaries via prepacked full_timespan and counters:
  // > 2^63 ps (no signed overflow), >= 2^64 ps (clamps to UINT64_MAX),
  // negative / NaN (clamps to 0).
  {
    xprof::TraceDataResponse hdr;
    AddProtoProcess(hdr, 1, "P1", {});
    std::vector<CounterEvent> counters = {CounterEvent{
        .pid = 1,
        .name = "C1",
        .timestamps = {1e13},  // 1e19 ps (> 2^63, < 2^64).
        .values = {1.0},
    }};
    Timeline tl(palette_);
    DataProvider dp;
    dp.PublishPackedProgressiveSnapshot(
        hdr, {""}, {}, {}, {}, counters,
        std::make_pair(1e10, 1e10 + 1.0),  // 1e19 ps.
        std::nullopt, tl);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 10'000'000'000'000'000'000ULL);

    struct OriginClampCase {
      std::pair<Milliseconds, Milliseconds> full_timespan;
      uint64_t expected_origin_ps;
    };
    const std::vector<OriginClampCase> clamp_cases = {
        {{1e12, 1e12 + 1.0}, std::numeric_limits<uint64_t>::max()},
        {{std::numeric_limits<double>::quiet_NaN(), 10.0}, 0ULL},
    };
    for (const OriginClampCase& c : clamp_cases) {
      Timeline clamp_tl(palette_);
      DataProvider clamp_dp;
      ParsedTraceEvents parsed;
      parsed.full_timespan = c.full_timespan;
      parsed.flame_events.push_back(CreateCompleteEvent(1, 1, "x", 1.0, 1.0));
      clamp_dp.ProcessTraceEvents(parsed, clamp_tl);
      EXPECT_EQ(clamp_tl.timeline_data().time_origin_ps, c.expected_origin_ps);
    }
  }
}

TEST_F(DataProviderPackedTest,
       PrepackedCollidingAsyncNamesAndDuplicateCompleteTid) {
  xprof::TraceDataResponse hdr;
  AddProtoProcess(hdr, 1, "P1", {{10, "T10"}});
  // Two distinct name_refs (1 and 2) resolving to the same async track name.
  std::vector<std::string> pool = {"",     "SharedAsync", "SharedAsync", "ev_a",
                                   "ev_b", "ev_c1",       "ev_c2"};

  auto async1 = MakeSingleOpStagedTrack(1, 100, TrackKind::kAsync, 1'000'000ULL,
                                        500'000ULL, 3, 0ULL, /*name_ref=*/1,
                                        /*seal=*/false);
  auto async2 = MakeSingleOpStagedTrack(1, 101, TrackKind::kAsync, 2'000'000ULL,
                                        500'000ULL, 4, 0ULL, /*name_ref=*/2,
                                        /*seal=*/false);

  // Two complete tracks sharing (pid=1, tid=10): last wins.
  auto comp1 = MakeSingleOpStagedTrack(1, 10, TrackKind::kSync, 1'000'000ULL,
                                       100'000ULL, 5, 0ULL, 0, /*seal=*/false);
  auto comp2 = MakeSingleOpStagedTrack(1, 10, TrackKind::kSync, 3'000'000ULL,
                                       200'000ULL, 6, 0ULL, 0, /*seal=*/false);

  std::vector<StagedPackedTrack*> staged_complete = {comp1.get(), comp2.get()};
  std::vector<StagedPackedTrack*> staged_async = {async1.get(), async2.get()};

  // Snapshot preserves caller-owned pages on superseded comp1 and emits both
  // colliding async tracks with intact names.
  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      hdr, pool, staged_complete, staged_async, /*async_pids=*/{1},
      /*staged_counters=*/{}, /*full_timespan=*/std::nullopt,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  EXPECT_EQ(comp1->total_events(), 1u);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("ev_c2", "ev_a", "ev_b"));

  // Final splice releases superseded comp1 as well as comp2, async1, async2.
  for (StagedPackedTrack* t :
       {comp1.get(), comp2.get(), async1.get(), async2.get()}) {
    t->Seal(0ULL);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.ProcessPrepackedStreamedTraceEvents(
      hdr, std::move(pool), staged_complete, staged_async, /*async_pids=*/{1},
      /*prepacked_counters=*/{}, [] {}, [] {}, timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_EQ(comp1->total_events(), 0u);
  EXPECT_EQ(comp2->total_events(), 0u);
  EXPECT_EQ(async1->total_events(), 0u);
  EXPECT_EQ(async2->total_events(), 0u);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("ev_c2", "ev_a", "ev_b"));
}

TEST_F(DataProviderPackedTest,
       FlowLineResolutionSkipsMismatchedTidsAndHandlesOutOfBoundsLevels) {
  FlameChartTimelineData data;
  data.time_origin_ps = 0;
  data.interned_string_pool = {"", "op"};
  // Level 0 (tid 10): [10, 20] us; Level 1 (tid 20): [40, 50] us;
  // Level 2 (async tid 20): [50, 60] us; Level 3 (async tid 10): [50, 60] us.
  AppendPackedLevelForFlowTest(data, 1, 10, "",
                               {{10'000'000ULL, 10'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 20, "",
                               {{40'000'000ULL, 10'000'000ULL}});
  AppendPackedLevelForFlowTest(
      data, 1, 20, "A_wrong_tid",
      {{50'000'000ULL, 10'000'000ULL}, {70'000'000ULL, 10'000'000ULL}});
  AppendPackedLevelForFlowTest(data, 1, 10, "A_right_tid",
                               {{50'000'000ULL, 10'000'000ULL}});
  // Level 4 has no Group in `data.groups` -> FindGroupForLevel(4) == nullptr.
  AppendPackedLevelForFlowTest(data, 1, 10, "A_no_group",
                               {{50'000'000ULL, 10'000'000ULL}});
  data.groups.push_back({.name = "SyncT10",
                         .start_level = 0,
                         .level_count = 1,
                         .pid = 1,
                         .tid = 10});
  data.groups.push_back({.name = "SyncT20",
                         .start_level = 1,
                         .level_count = 1,
                         .pid = 1,
                         .tid = 20});
  data.groups.push_back({.name = "AsyncT20",
                         .start_level = 2,
                         .level_count = 1,
                         .pid = 1,
                         .tid = 20});
  data.groups.push_back({.name = "AsyncT10",
                         .start_level = 3,
                         .level_count = 1,
                         .pid = 1,
                         .tid = 10});
  data.RebuildLevelToGroupIndex();

  const absl::flat_hash_map<
      ProcessId,
      absl::flat_hash_map<std::string, internal::FlowLevelRangeForTesting>>
      async_levels = {{1,
                       {{"A_wrong_tid", {.start_level = 2, .end_level = 3}},
                        {"A_no_group", {.start_level = 4, .end_level = 5}},
                        {"A_right_tid", {.start_level = 3, .end_level = 4}}}}};
  const absl::btree_map<std::pair<ProcessId, ThreadId>,
                        internal::FlowLevelRangeForTesting>
      thread_levels = {
          {{1, 10}, {.start_level = 0, .end_level = 1}},   // matches L0 only
          {{1, 20}, {.start_level = 0, .end_level = 2}},   // L0 mismatches tid
          {{1, 30}, {.start_level = -1, .end_level = 0}},  // start_level < 0
          {{1, 40}, {.start_level = 5, .end_level = 99}},  // end_level > max
  };
  TraceInformation<ProtoEventRef> ti;
  // Query at ts = 55 us on tid 10: skips L0 via lvl_max_end_us_tol < 55,
  // falls into async_track_levels, skips L2 (tid 20 != 10), resolves L4
  // ("A_no_group" is visited first in btree_map/flat_hash_map or L3/L4).
  ti.flow_events_by_id.Append(1, FlowEndpoint{.pid = 1, .tid = 10, .ts = 55.0});
  ti.flow_events_by_id.Append(1, FlowEndpoint{.pid = 1, .tid = 20, .ts = 45.0});
  // Out-of-range timestamps (< 0 and > 4.5e9) + bad start/end levels.
  ti.flow_events_by_id.Append(2, FlowEndpoint{.pid = 1, .tid = 10, .ts = -5.0});
  ti.flow_events_by_id.Append(2, FlowEndpoint{.pid = 1, .tid = 10, .ts = 5e9});
  ti.flow_events_by_id.Append(3, FlowEndpoint{.pid = 1, .tid = 30, .ts = 15.0});
  ti.flow_events_by_id.Append(3, FlowEndpoint{.pid = 1, .tid = 40, .ts = 15.0});
  // Query at ts = 75 us on tid 10 overlaps only A_wrong_tid (tid 20) so it
  // must remain on sync start_level (0) regardless of async map order.
  ti.flow_events_by_id.Append(4, FlowEndpoint{.pid = 1, .tid = 20, .ts = 45.0});
  ti.flow_events_by_id.Append(4, FlowEndpoint{.pid = 1, .tid = 10, .ts = 75.0});
  ti.flow_events_by_id.SortForFinalize();
  TimeBounds bounds;
  internal::GenerateProtoFlowLinesForTesting(ti, thread_levels, async_levels,
                                             {}, data, bounds, palette_);
  ASSERT_EQ(data.flow_lines.size(), 4u);
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 4);
  EXPECT_EQ(data.flow_lines[1].source_level, 0);
  EXPECT_EQ(data.flow_lines[1].target_level, 0);
  EXPECT_EQ(data.flow_lines[2].source_level, -1);
  EXPECT_EQ(data.flow_lines[2].target_level, 5);
  EXPECT_EQ(data.flow_lines[3].source_level, 1);
  EXPECT_EQ(data.flow_lines[3].target_level, 0);

  // level_offsets[end_level] > packed_size.
  FlameChartTimelineData nc_data;
  nc_data.interned_string_pool = {"", "op"};
  AppendPackedLevelForFlowTest(nc_data, 1, 10, "",
                               {{10'000'000ULL, 5'000'000ULL}});
  nc_data.level_offsets = {0, 5};  // > packed_size (1)
  TimeBounds nc_bounds;
  TraceInformation<ProtoEventRef> nc_ti;
  nc_ti.flow_events_by_id.Append(1,
                                 FlowEndpoint{.pid = 1, .tid = 10, .ts = 12.0});
  nc_ti.flow_events_by_id.Append(1,
                                 FlowEndpoint{.pid = 1, .tid = 10, .ts = 14.0});
  nc_ti.flow_events_by_id.SortForFinalize();
  internal::GenerateProtoFlowLinesForTesting(
      nc_ti, {{{1, 10}, {.start_level = 0, .end_level = 1}}}, {}, {}, nc_data,
      nc_bounds, palette_);
  ASSERT_EQ(nc_data.flow_lines.size(), 1u);
  EXPECT_EQ(nc_data.flow_lines[0].source_level, 0);
  EXPECT_EQ(nc_data.flow_lines[0].target_level, 0);

  FlameChartTimelineData non_contig;
  non_contig.entry_levels = {1, 0};  // out of order -> !contiguous
  non_contig.level_offsets = {0, 1, 2};
  TimeBounds nc2_bounds;
  internal::GenerateProtoFlowLinesForTesting(
      nc_ti, {{{1, 10}, {.start_level = 0, .end_level = 1}}}, {}, {},
      non_contig, nc2_bounds, palette_);
  ASSERT_EQ(non_contig.flow_lines.size(), 1u);
  EXPECT_EQ(non_contig.flow_lines[0].source_level, 0);
  EXPECT_EQ(non_contig.flow_lines[0].target_level, 0);
}

TEST_F(DataProviderPackedTest,
       IncrementalWireSplitterHandlesMaxVarintFixed64AndBudgetCaps) {
  // Unknown field 100, wire_type 0 (varint) with 10-byte max uint64 value
  // (9 bytes of 0xFF followed by 0x01) + unknown fixed64 field 102.
  std::string wire;
  wire.push_back(static_cast<char>(0xA0));
  wire.push_back(static_cast<char>(0x06));  // tag (100<<3)|0 = 800
  for (int i = 0; i < 9; ++i) wire.push_back(static_cast<char>(0xFF));
  wire.push_back(static_cast<char>(0x01));
  wire.push_back(static_cast<char>(0xB1));
  wire.push_back(static_cast<char>(0x06));  // tag (102<<3)|1 = 817 (fixed64)
  wire.append(8, '\x01');
  const std::string comp = CompressWire(wire);
  EXPECT_FALSE(internal::SplitCompressedWireWithLimitForTesting(comp, 8));
  // chunk_size=4 splits the 8-byte fixed64 across multiple chunks.
  EXPECT_TRUE(internal::SplitCompressedWireWithLimitForTesting(comp, 1024, 4));
  // Truncated wire stream passes DecompressStream but fails
  // splitter.Finish().
  const std::string comp_trunc =
      CompressWire(absl::string_view(wire).substr(0, wire.size() - 3));
  EXPECT_FALSE(
      internal::SplitCompressedWireWithLimitForTesting(comp_trunc, 1024, 4));
}

TEST_F(DataProviderPackedTest, ProtoAsyncMergeAndSingleToMultiTecTransition) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(
      resp, {"", "AsyncA", "hlo_op_1", "hlo_mod_1", "kGeneric", "SyncOp"});
  resp.set_full_timespan_start_ps(0ULL);
  resp.set_full_timespan_end_ps(10'000'000ULL);
  constexpr ThreadId kTestSyntheticOpenSpanTidBit = 0x8000000000000000ULL;
  AddProtoProcess(resp, 1, "P1", {{1, "TEC 0"}, {2, "Source code"}});
  // Async series with OOB name_ref and begin/end pairs where begin already
  // has flow_cat/hlo_op/hlo_mod AND where begin lacks them and end has them.
  xprof::TraceEventSeries* as =
      AddProtoAsyncSeries(resp, 1, 10, 1,
                          {1'000'000LL, 1'000'000LL, 500'000LL, 500'000LL,
                           500'000LL, 500'000LL, 500'000LL},
                          {100'000ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL});
  as->add_name_refs(99);  // OOB name_ref -> name_index = 0
  for (int i = 0; i < 6; ++i) as->add_name_refs(1);
  as->add_group_id_run_values(77);
  as->add_group_id_run_lengths(7);
  auto add_meta = [&](int idx, uint64_t fid, uint32_t cat, uint32_t op,
                      uint32_t mod, int64_t gid) {
    as->add_event_metadata_indices(idx);
    xprof::TraceEventMetadata* m = as->add_event_metadata();
    m->set_flow_id(fid);
    if (cat != 0) m->set_flow_category(cat);
    if (op != 0) m->set_hlo_op_ref(op);
    if (mod != 0) m->set_hlo_module_ref(mod);
    if (gid != 0) m->set_group_id(gid);
  };
  add_meta(1, 50, 4, 2, 3, 88);  // RLE group_id >= 0 takes precedence over 88
  add_meta(2, 50, 4, 2, 3, 0);
  add_meta(3, 51, 0, 0, 0, 0);
  add_meta(4, 51, 4, 2, 3, 0);

  // Process 0 with single TEC track at (pid=0, tid=0) so load 2 triggers
  // FindSingleTecTransitionExpanded's name-resolver callback.
  AddProtoProcess(resp, 0, "P0", {{0, "TEC 0"}});
  AddProtoCompleteSeries(resp, 0, 0, 5, {1'000'000LL}, {100'000ULL});

  // Single TEC 0 complete track (1 event + overlapping 2-level event).
  AddProtoCompleteSeries(resp, 1, 1, 5, {1'000'000LL, 100'000LL},
                         {1'000'000ULL, 200'000ULL});

  // Counter C1 + C2 on PID 1.
  AddProtoCounterSeries(resp, 1, 1, {{1'000'000LL, 1.0}});
  AddProtoCounterSeries(resp, 1, 5, {{1'000'000LL, 2.0}});

  std::string ser;
  ASSERT_TRUE(resp.SerializeToString(&ser));
  Timeline tl(palette_);
  DataProvider dp;
  // Seed a synthetic open-span tid (>= kSyntheticOpenSpanTidBit) into
  // thread_names_ and known_threads_ so CollectSortedProcessTids filters it.
  ParsedTraceEvents seed_synth;
  seed_synth.flame_events.push_back(
      CreateThreadEvent(1, kTestSyntheticOpenSpanTidBit | 7, "SynthThread"));
  seed_synth.flame_events.push_back(
      CreateCompleteEvent(1, kTestSyntheticOpenSpanTidBit | 7, "s", 1.0, 1.0));
  dp.ProcessTraceEvents(seed_synth, tl);

  dp.SetDefaultCollapsedTrackNames({"AsyncA", "TEC 0"});
  ASSERT_TRUE(dp.ProcessSerializedTraceEvents(absl::string_view(ser), tl));

  // Re-ingest with 2 TEC tracks (triggers 1->2 single TEC transition callback
  // GetResolvedThreadName), only C1 counter (C2 missing from current batch),
  // empty AsyncA (known_async_tracks only), and stash_full_overview_on_next.
  xprof::TraceDataResponse resp2;
  AddInternedStrings(resp2, {"", "AsyncA", "SyncOp"});
  AddProtoProcess(resp2, 0, "P0", {{0, "TEC 0"}, {1, "TEC 1"}});
  AddProtoProcess(
      resp2, 1, "P1",
      {{1, "TEC 0"}, {3, "TEC 1"}, {2, "Source code"}, {4, kXlaOps}});
  AddProtoCompleteSeries(resp2, 1, 1, 2, {1'000'000LL}, {500'000ULL});
  AddProtoCompleteSeries(resp2, 1, 3, 2, {1'000'000LL}, {500'000ULL});
  AddProtoCounterSeries(resp2, 1, 1, {{2'000'000LL, 3.0}});
  // PID 2 with async events only (no threads/counters) for
  // CheckProcessTrackPresence has_async_events -> then known_async_tracks
  // only.
  AddProtoAsyncSeries(resp2, 2, 1, 1, {1'000'000LL}, {100'000ULL});

  tl.set_stash_full_overview_on_next_update(true);
  dp.ProcessTraceEvents(resp2, tl);

  // Explicitly expand "TEC Tracks" group and re-ingest to preserve user
  // expansion state and exercise PID 2 known-async-only presence.
  {
    FlameChartTimelineData mutated = tl.timeline_data();
    for (Group& g : mutated.groups) {
      if (g.name == kTecTracksGroupName) g.expanded = true;
    }
    tl.SetTimelineData(std::move(mutated));
  }
  resp2.clear_async_events();
  dp.ProcessTraceEvents(resp2, tl);
  bool found_expanded_tec = false;
  for (const Group& g : tl.timeline_data().groups) {
    if (g.name == kTecTracksGroupName && g.expanded) {
      found_expanded_tec = true;
    }
  }
  EXPECT_TRUE(found_expanded_tec);
}

TEST_F(DataProviderPackedTest,
       DefaultCollapsedTrackStaysExpandedUpToMaxExpandedLevels) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "op"});
  AddProtoProcess(resp, 1, "P1", {{1, "Two Levels"}, {2, "Three Levels"}});
  AddProtoCompleteSeries(resp, 1, 1, 1, {1'000'000LL, 100'000LL},
                         {1'000'000ULL, 200'000ULL});
  AddProtoCompleteSeries(resp, 1, 2, 1, {1'000'000LL, 100'000LL, 50'000LL},
                         {1'000'000ULL, 200'000ULL, 100'000ULL});

  Timeline tl(palette_);
  DataProvider dp;
  dp.SetDefaultCollapsedTrackNames({"Two Levels", "Three Levels"});
  dp.SetDefaultCollapsedTrackMaxExpandedLevels(2);
  dp.ProcessTraceEvents(resp, tl);

  EXPECT_THAT(tl.timeline_data().groups,
              Contains(AllOf(Field(&Group::name, "Two Levels"),
                             Field(&Group::level_count, 2),
                             Field(&Group::expanded, true))));
  EXPECT_THAT(tl.timeline_data().groups,
              Contains(AllOf(Field(&Group::name, "Three Levels"),
                             Field(&Group::level_count, 3),
                             Field(&Group::expanded, false))));
}

TEST_F(DataProviderPackedTest,
       MpmdUnrankedProcessDroppedAndEmptyTracePreservesKnownShells) {
  DataProvider dp;
  Timeline tl(palette_);
  xprof::TraceDataResponse empty_resp;
  dp.ProcessTraceEvents(empty_resp, tl, std::make_pair(1.0, 2.0));
  EXPECT_EQ(tl.visible_range(), TimeRange::Zero());

  xprof::TraceDataResponse mpmd1;
  AddInternedStrings(mpmd1, {"", "op"});
  xprof::DetailItem* d = mpmd1.add_details();
  d->set_name("mpmd_pipeline_view");
  d->set_value(true);
  AddProtoProcess(mpmd1, 1, "TPU:0", {{10, kXlaModules}, {11, "Worker"}},
                  /*sort_index=*/1);
  // Unranked process (no sort_index) while p1 has sort_index.
  AddProtoProcess(mpmd1, 2, "Host", {{20, "EmptyHostThread"}});
  AddProtoCompleteSeries(mpmd1, 1, 11, 1, {1'000'000LL}, {500'000ULL});
  dp.ProcessTraceEvents(mpmd1, tl);
  EXPECT_THAT(GetGroupNames(tl.timeline_data()),
              ElementsAre("TPU:0", "Worker", "XLA Modules"));

  // Second MPMD load: rename tid 10 so thread_name != kXlaModules while
  // xla_modules_tids_[1] == 10, and t_work (tid 11) is empty but
  // observed_track_levels > 0.
  xprof::TraceDataResponse mpmd2;
  AddInternedStrings(mpmd2, {""});
  xprof::DetailItem* d2 = mpmd2.add_details();
  d2->set_name("mpmd_pipeline_view");
  d2->set_value(true);
  AddProtoProcess(mpmd2, 1, "TPU:0", {{10, "RenamedXlaMod"}},
                  /*sort_index=*/1);
  dp.ProcessTraceEvents(mpmd2, tl);
  EXPECT_THAT(GetGroupNames(tl.timeline_data()),
              ElementsAre("TPU:0", "RenamedXlaMod", "Worker"));
  EXPECT_EQ(tl.timeline_data().groups[0].pid, 1u);

  // Empty proto load after a prior non-empty load takes the !HasKnownTracks()
  // false branch and preserves known track shells rather than clearing.
  dp.ProcessTraceEvents(empty_resp, tl);
  EXPECT_THAT(GetGroupNames(tl.timeline_data()),
              ElementsAre("Host", "EmptyHostThread", "TPU:0", "RenamedXlaMod",
                          "Worker"));
}

TEST_F(DataProviderPackedTest,
       PrepackedEmptyMetadataStagedAsyncFallbackAndCounterEdgeCases) {
  // Empty prepacked without incremental_state_: full_timespan only and
  // visible_range + full_timespan.
  {
    DataProvider dp;
    Timeline tl(palette_);
    xprof::TraceDataResponse empty_hdr;
    empty_hdr.set_full_timespan_start_ps(1'000'000ULL);
    empty_hdr.set_full_timespan_end_ps(5'000'000ULL);
    for (const std::optional<std::pair<Milliseconds, Milliseconds>>& url :
         {std::optional<std::pair<Milliseconds, Milliseconds>>(std::nullopt),
          std::optional<std::pair<Milliseconds, Milliseconds>>(
              std::make_pair(1.0, 3.0))}) {
      dp.ProcessPrepackedStreamedTraceEvents(
          empty_hdr, {}, {}, {}, {}, {}, [] {}, [] {}, tl, url);
      EXPECT_EQ(tl.data_time_range(), TimeRange(1.0, 5.0));
    }
  }
  // Empty prepacked WITH incremental_state_: neither span/url,
  // visible_range only, and full_timespan + visible_range.
  {
    DataProvider dp;
    Timeline tl(palette_);
    struct EmptyPrepackedCase {
      bool has_span;
      std::optional<std::pair<Milliseconds, Milliseconds>> url_range;
      TimeRange expected_data_range;
    };
    const std::vector<EmptyPrepackedCase> cases = {
        {false, std::nullopt, TimeRange::Zero()},
        {false, std::make_pair(1.0, 3.0), TimeRange::Zero()},
        {true, std::make_pair(1.0, 3.0), TimeRange(1.0, 5.0)},
    };
    for (const EmptyPrepackedCase& c : cases) {
      dp.BeginIncrementalLoad(tl);
      xprof::TraceDataResponse hdr;
      if (c.has_span) {
        hdr.set_full_timespan_start_ps(1'000'000ULL);
        hdr.set_full_timespan_end_ps(5'000'000ULL);
      }
      dp.MarkFinishingIncrementalLoad();
      dp.ProcessPrepackedStreamedTraceEvents(
          hdr, {}, {}, {}, {}, {}, [] {}, [] {}, tl, c.url_range);
      dp.FinishIncrementalLoad();
      if (c.has_span) {
        EXPECT_EQ(tl.data_time_range(), c.expected_data_range);
      } else if (!c.url_range.has_value()) {
        EXPECT_EQ(tl.visible_range(), TimeRange::Zero());
      }
    }
  }
  // Empty metadata with: staged complete only, staged async only, fallback
  // async only (with flow_id != 0 and "Source code"), counters only, and
  // known-tracks only.
  {
    DataProvider dp;
    Timeline tl(palette_);
    xprof::TraceDataResponse empty_meta;
    auto t_c = MakeSingleOpStagedTrack(1, 1, TrackKind::kSync, 1'000'000ULL,
                                       100'000ULL, /*name_index=*/99);
    // Pass same pointer twice to exercise duplicate-identical-track branch.
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_meta, {""}, {t_c.get(), t_c.get()}, {}, {}, {}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 1u);

    // Known tracks only with empty metadata.
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_meta, {""}, {}, {}, {}, {}, [] {}, [] {}, tl);
    EXPECT_FALSE(tl.timeline_data().groups.empty());
  }
  {
    DataProvider dp;
    Timeline tl(palette_);
    xprof::TraceDataResponse empty_meta;
    auto t_a = MakeSingleOpStagedTrack(1, 1, TrackKind::kAsync, 1'000'000ULL,
                                       100'000ULL, 1, 0ULL, /*name_ref=*/99);
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_meta, {"", "a"}, {}, {t_a.get()}, {1}, {}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 1u);
    // Second load with a different staged async track on PID 1 so the
    // previously known "" async name misses `staged_async_by_pid_name`.
    auto t_a2 = MakeSingleOpStagedTrack(1, 1, TrackKind::kAsync, 2'000'000ULL,
                                        100'000ULL, 1, 0ULL, /*name_ref=*/1);
    dp.ProcessPrepackedStreamedTraceEvents(
        empty_meta, {"", "a"}, {}, {t_a2.get()}, {1}, {}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 1u);
  }
  {
    DataProvider dp;
    Timeline tl(palette_);
    xprof::TraceDataResponse fb_hdr;
    // Fallback async "Source code" with flow_id != 0 and flow_id == 0.
    xprof::TraceEventSeries* as = AddProtoAsyncSeries(
        fb_hdr, 1, 10, 1, {1'000'000LL, 600'000LL}, {500'000ULL, 500'000ULL});
    as->add_event_metadata_indices(0);
    as->add_event_metadata()->set_flow_id(777);
    // Empty metadata + fallback async only.
    dp.ProcessPrepackedStreamedTraceEvents(
        fb_hdr, {"", "Source code"}, {}, {}, {1}, {}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 2u);
    // Second load with another fallback async track on PID 1 so "Source code"
    // is in known_async_tracks but missing from async_events_by_pid_name.
    xprof::TraceDataResponse fb_hdr2;
    AddProtoAsyncSeries(fb_hdr2, 1, 10, 1, {1'000'000LL}, {100'000ULL});
    dp.ProcessPrepackedStreamedTraceEvents(
        fb_hdr2, {"", "OtherAsync"}, {}, {}, {1}, {}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().total_events(), 1u);
  }
  {
    // Counters-only with empty metadata, negative full_timespan, initial
    // incremental load with 2 TEC tracks, new group key in timeline_data,
    // stash_full_overview, and empty module/op intervals & missing XLA Ops.
    DataProvider dp;
    Timeline tl(palette_);
    xprof::TraceDataResponse empty_meta;
    std::vector<CounterEvent> cnt = {CounterEvent{
        .pid = 1, .name = "C", .timestamps = {10.0}, .values = {1.0}}};
    dp.BeginIncrementalLoad(tl);
    ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
        empty_meta, {""}, {}, {}, {}, cnt, std::make_pair(-5.0, 10.0),
        std::nullopt, tl));

    xprof::TraceDataResponse hdr;
    // PID 1: empty-named XLA Modules + empty-named XLA Ops + Source code + 2
    // TEC.
    AddProtoProcess(hdr, 1, "P1",
                    {{1, kXlaModules},
                     {2, kXlaOps},
                     {3, "Source code"},
                     {4, "TEC 0"},
                     {5, "TEC 1"}});
    // PID 2: Source code with no XLA Ops tid.
    AddProtoProcess(hdr, 2, "P2", {{1, "Source code"}});
    // PID 3: Source code + XLA Ops tid declared in metadata but not staged.
    AddProtoProcess(hdr, 3, "P3", {{1, "Source code"}, {2, kXlaOps}});
    // Zero-duration events on XLA Modules and XLA Ops make
    // ExtractModuleIntervalsFromStagedTrack return empty.
    auto t_mod_empty = MakeSingleOpStagedTrack(
        1, 1, TrackKind::kSync, 1'000'000ULL, 0ULL, 1, 0ULL, 0, false);
    auto t_ops_empty = MakeSingleOpStagedTrack(
        1, 2, TrackKind::kSync, 1'000'000ULL, 0ULL, 1, 0ULL, 0, false);
    auto t_tec0 = MakeSingleOpStagedTrack(1, 4, TrackKind::kSync, 1'000'000ULL,
                                          100'000ULL, 1, 0ULL, 0, false);
    auto t_tec1 = MakeSingleOpStagedTrack(1, 5, TrackKind::kSync, 1'000'000ULL,
                                          100'000ULL, 1, 0ULL, 0, false);
    // Staged tracks on PID 2 & PID 3 so pid_staged_ptr != nullptr.
    auto t_p2_src = MakeSingleOpStagedTrack(
        2, 1, TrackKind::kSync, 1'000'000ULL, 100'000ULL, 1, 0ULL, 0, false);
    auto t_p3_src = MakeSingleOpStagedTrack(
        3, 1, TrackKind::kSync, 1'000'000ULL, 100'000ULL, 1, 0ULL, 0, false);
    std::vector<StagedPackedTrack*> sc = {t_mod_empty.get(), t_ops_empty.get(),
                                          t_tec0.get(),      t_tec1.get(),
                                          t_p2_src.get(),    t_p3_src.get()};
    // Inject a synthetic group absent from last_emitted_expanded_states.
    {
      FlameChartTimelineData mutated = tl.timeline_data();
      mutated.groups.push_back(
          {.type = Group::Type::kFlame, .name = "NewGroup", .expanded = true});
      tl.SetTimelineData(std::move(mutated));
    }
    ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
        hdr, {"", "op"}, sc, {}, {}, {}, std::nullopt, std::nullopt, tl));
    for (StagedPackedTrack* t : sc) t->Seal(0ULL);
    tl.set_stash_full_overview_on_next_update(true);
    dp.MarkFinishingIncrementalLoad();
    dp.ProcessPrepackedStreamedTraceEvents(
        hdr, {"", "op"}, sc, {}, {}, {}, [] {}, [] {}, tl);
    dp.FinishIncrementalLoad();
    EXPECT_EQ(tl.timeline_data().total_events(), 6u);
  }
}

TEST_F(DataProviderPackedTest,
       PrepackedFallbackAsyncFlowsAvoidZeroDuplicatesAndCoexist) {
  DataProvider dp;
  Timeline tl(palette_);

  xprof::TraceDataResponse hdr;
  AddProtoProcess(hdr, 1, "Device 0", {{10, "SyncThread"}});
  // Fallback async track shares `(pid=1, name="SharedAsync")` with a staged
  // async track AND carries a flow endpoint (`flow_id=42`) paired with the sync
  // track. Neither bogus `(0, 0)` duplicate endpoints nor dropped fallback
  // events may occur.
  xprof::TraceEventSeries* fallback_async =
      AddProtoAsyncSeries(hdr, 1, 20, 2, {50'000'000LL}, {10'000'000ULL});
  xprof::TraceEventMetadata* async_meta = fallback_async->add_event_metadata();
  async_meta->set_flow_id(42);
  async_meta->set_flow_category(3);

  std::unique_ptr<StagedPackedTrack> staged_sync =
      MakeStagedTrack(1, 10, TrackKind::kSync,
                      {TrackEvent{.ts_ps = 10'000'000ULL,
                                  .dur_ps = 20'000'000ULL,
                                  .flow_id = 42,
                                  .name_index = 1,
                                  .flow_category = static_cast<int8_t>(
                                      tsl::profiler::ContextType::kGeneric)}});
  std::unique_ptr<StagedPackedTrack> staged_async = MakeSingleOpStagedTrack(
      1, 15, TrackKind::kAsync, 100'000'000ULL, 5'000'000ULL,
      /*name_index=*/2, /*origin_ps=*/0ULL, /*name_ref=*/2);

  dp.ProcessPrepackedStreamedTraceEvents(
      hdr, {"", "sync_op", "SharedAsync", "kGeneric"}, {staged_sync.get()},
      {staged_async.get()}, {1}, {}, [] {}, [] {}, tl);

  const FlameChartTimelineData& data = tl.timeline_data();
  // 1 sync + 1 staged async + 1 fallback async = 3 events total (none dropped).
  EXPECT_EQ(data.total_events(), 3u);
  EXPECT_THAT(dp.GetFlowCategories(),
              Contains(static_cast<int>(tsl::profiler::ContextType::kGeneric)));

  int sync_level = -1;
  int fallback_async_level = -1;
  int shared_async_group_count = 0;
  for (const Group& group : data.groups) {
    if (group.name == "SyncThread") {
      sync_level = group.start_level;
    } else if (group.name == "SharedAsync") {
      ++shared_async_group_count;
      if (group.tid == 20) {
        fallback_async_level = group.start_level;
      }
    }
  }
  EXPECT_EQ(shared_async_group_count, 2);
  ASSERT_GE(sync_level, 0);
  ASSERT_GE(fallback_async_level, 0);

  // Exactly 1 flow line from SyncThread -> fallback SharedAsync (not dropped by
  // a spurious `(0, 0)` endpoint).
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_level, sync_level);
  EXPECT_EQ(data.flow_lines[0].target_level, fallback_async_level);
}

TEST_F(DataProviderPackedTest,
       CompleteSeriesStripsDurationPhaseBitsForIntervalsAndUnclosedAsync) {
  // 1. Proto path: phase bits in XLA Modules durations and max_complete_end_ps
  // must be stripped rather than inflating intervals or unclosed async events
  // to >= 2^61 ps.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "mod_a", "op_in", "op_out", "UnclosedAsync"});
    AddProtoProcess(resp, 1, "TPU:0", {{1, kXlaModules}, {2, kXlaOps}});
    // A closing piece, since a span that never closes is dropped.
    AddProtoCompleteSeries(
        resp, 1, 1, 1, {10'000'000LL},
        {duration_phase::kDurationPhaseEndBit | 5'000'000ULL});
    xprof::TraceEventSeries* xla_ops = AddProtoCompleteSeries(
        resp, 1, 2, 2, {12'000'000LL, 18'000'000LL},
        {2'000'000ULL, duration_phase::kDurationPhaseEndBit | 4'000'000ULL});
    xla_ops->add_name_refs(2);
    xla_ops->add_name_refs(3);
    // Unclosed async event at 20 us (dur=0) should close at max complete end
    // (30 + 4 = 34 us), NOT >= 2^61 ps.
    AddProtoAsyncSeries(resp, 1, 3, 4, {20'000'000LL}, {0ULL});

    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    const FlameChartTimelineData& data = tl.timeline_data();
    ASSERT_EQ(data.total_events(), 4u);

    bool checked_in = false;
    bool checked_out = false;
    bool checked_async = false;
    for (size_t i = 0; i < data.total_events(); ++i) {
      const absl::string_view name = data.GetEntryName(i);
      if (name == "op_in") {
        EXPECT_EQ(data.GetEntryHloModule(i), "mod_a");
        checked_in = true;
      } else if (name == "op_out") {
        EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
        checked_out = true;
      } else if (name == "UnclosedAsync") {
        EXPECT_THAT(data.EntryTotalUs(i), DoubleEq(14.0));
        checked_async = true;
      }
    }
    EXPECT_TRUE(checked_in);
    EXPECT_TRUE(checked_out);
    EXPECT_TRUE(checked_async);
  }

  // 2. Proto and wire (WireSeriesCursor-backed) paths: XLA Modules and XLA Ops
  // interval extraction strips duration phase bits, and only a split span that
  // closes attributes its module: open and cancelled pieces do not.
  struct ModuleCase {
    absl::string_view label;
    std::vector<int64_t> deltas;
    std::vector<uint64_t> durations;
    bool attributed;
  };
  const std::vector<ModuleCase> module_cases = {
      {"unclosed",
       {10'000'000LL},
       {duration_phase::kDurationPhaseBeginBit | 5'000'000ULL},
       false},
      {"closed",
       {10'000'000LL, 0},
       {duration_phase::kDurationPhaseBeginBit | 5'000'000ULL,
        duration_phase::kDurationPhaseEndBit | 5'000'000ULL},
       true},
      {"cancelled",
       {10'000'000LL, 0},
       {duration_phase::kDurationPhaseBeginBit | 5'000'000ULL,
        duration_phase::kDurationPhaseCancel | 5'000'000ULL},
       false},
  };
  for (const ModuleCase& module_case : module_cases) {
    for (const bool wire : {false, true}) {
      SCOPED_TRACE(absl::StrCat(module_case.label, wire ? " wire" : " proto"));
      xprof::TraceDataResponse resp;
      AddInternedStrings(resp, {"", "mod_w", "hlo_op_w", "src_in", "src_out"});
      AddProtoProcess(resp, 1, "TPU:0",
                      {{1, kXlaModules}, {2, kXlaOps}, {3, "Source code"}});
      AddProtoCompleteSeries(resp, 1, 1, 1, module_case.deltas,
                             module_case.durations);
      AddProtoCompleteSeries(
          resp, 1, 2, 2, {10'000'000LL},
          {duration_phase::kDurationPhaseEndBit | 5'000'000ULL});
      xprof::TraceEventSeries* src =
          AddProtoCompleteSeries(resp, 1, 3, 3, {12'000'000LL, 18'000'000LL},
                                 {2'000'000ULL, 2'000'000ULL});
      src->add_name_refs(3);
      src->add_name_refs(4);

      Timeline tl(palette_);
      DataProvider dp;
      if (wire) {
        ASSERT_TRUE(
            dp.ProcessSerializedTraceEvents(resp.SerializeAsString(), tl));
      } else {
        dp.ProcessTraceEvents(resp, tl);
      }
      const FlameChartTimelineData& data = tl.timeline_data();

      bool checked_in = false;
      bool checked_out = false;
      for (size_t i = 0; i < data.total_events(); ++i) {
        const absl::string_view name = data.GetEntryName(i);
        if (name == "src_in") {
          EXPECT_EQ(data.GetEntryHloModule(i),
                    module_case.attributed ? "mod_w" : kHloModuleDefault);
          // The op comes from the closed XLA Ops span either way.
          EXPECT_EQ(data.GetEntryHloOp(i), "hlo_op_w");
          checked_in = true;
        } else if (name == "src_out") {
          EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
          EXPECT_EQ(data.GetEntryHloOp(i), "");
          checked_out = true;
        }
      }
      EXPECT_TRUE(checked_in);
      EXPECT_TRUE(checked_out);
    }
  }

  // 3. Saturating addition in IndexProtoCompleteSeries prevents uint64_t wrap
  // when computing max_complete_end_ps for unclosed async events.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "huge_op", "UnclosedAtMax"});
    AddProtoProcess(resp, 1, "TPU:0", {{1, "Compute"}});
    constexpr uint64_t kNearMaxTsPs =
        std::numeric_limits<uint64_t>::max() - 10'000'000ULL;
    // Two positive signed int64 deltas summing near UINT64_MAX:
    constexpr int64_t kHalfMax =
        static_cast<int64_t>(std::numeric_limits<int64_t>::max());
    const int64_t second_delta = static_cast<int64_t>(kNearMaxTsPs - kHalfMax);
    AddProtoCompleteSeries(resp, 1, 1, 1, {kHalfMax, second_delta},
                           {1'000'000ULL, 50'000'000ULL});
    AddProtoAsyncSeries(resp, 1, 2, 2, {kHalfMax}, {0ULL});

    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(resp, tl);
    const FlameChartTimelineData& data = tl.timeline_data();
    bool checked = false;
    for (size_t i = 0; i < data.total_events(); ++i) {
      if (data.GetEntryName(i) == "UnclosedAtMax") {
        // Saturated end == UINT64_MAX -> duration > 0 (did not wrap below ts).
        EXPECT_GT(data.EntryTotalUs(i), 0.0);
        checked = true;
      }
    }
    EXPECT_TRUE(checked);
  }
}

TEST_F(DataProviderPackedTest,
       AsyncTrackLevelsPreserveSyncFlowRoutingAndAsyncOnlyTid) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(
      resp, {"", "sync_op", "SharedTidAsync", "AsyncOnlyTrack", "kGeneric"});
  AddProtoProcess(resp, 1, "Device 0", {{0, "SyncTid0"}});

  // Sync thread `(pid=1, tid=0)` covers [10, 30] us with flow 100 at 10 us
  // and flow 200 at 15 us.
  xprof::TraceEventSeries* sync =
      AddProtoCompleteSeries(resp, 1, 0, 1, {10'000'000LL, 5'000'000LL},
                             {20'000'000ULL, 5'000'000ULL});
  xprof::TraceEventMetadata* s0 = sync->add_event_metadata();
  s0->set_flow_id(100);
  s0->set_flow_category(4);
  xprof::TraceEventMetadata* s1 = sync->add_event_metadata();
  s1->set_flow_id(200);
  s1->set_flow_category(4);

  // Async track sharing `(pid=1, tid=0)` overlaps [10, 50] us and emits flow
  // 100 at 40 us (outside sync span, inside async span).
  xprof::TraceEventSeries* shared_async =
      AddProtoAsyncSeries(resp, 1, 0, 2, {10'000'000LL, 30'000'000LL},
                          {20'000'000ULL, 10'000'000ULL});
  shared_async->add_event_metadata_indices(1);
  xprof::TraceEventMetadata* a0 = shared_async->add_event_metadata();
  a0->set_flow_id(100);
  a0->set_flow_category(4);

  // Async-only track on `(pid=1, tid=99)` with NO sync thread for tid=99
  // receives flow 200 at 60 us.
  xprof::TraceEventSeries* async_only =
      AddProtoAsyncSeries(resp, 1, 99, 3, {60'000'000LL}, {10'000'000ULL});
  xprof::TraceEventMetadata* a1 = async_only->add_event_metadata();
  a1->set_flow_id(200);
  a1->set_flow_category(4);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(resp, tl);
  const FlameChartTimelineData& data = tl.timeline_data();

  int sync_start = -1;
  int sync_end = -1;
  int shared_async_level = -1;
  int async_only_level = -1;
  for (const Group& group : data.groups) {
    if (group.name == "SyncTid0") {
      sync_start = group.start_level;
      sync_end = group.start_level + group.level_count;
    } else if (group.name == "SharedTidAsync") {
      shared_async_level = group.start_level;
    } else if (group.name == "AsyncOnlyTrack") {
      async_only_level = group.start_level;
    }
  }
  ASSERT_GE(sync_start, 0);
  ASSERT_GE(shared_async_level, 0);
  ASSERT_GE(async_only_level, 0);

  // Flow 100: source at 10 us must stay on SyncTid0 (NOT misrouted onto
  // overlapping SharedTidAsync), target at 40 us resolves via async fallback.
  ASSERT_TRUE(data.flow_line_ranges_by_flow_id.contains(100));
  const FlameChartTimelineData::FlowLineRange r100 =
      data.flow_line_ranges_by_flow_id.at(100);
  ASSERT_EQ(r100.end - r100.begin, 1u);
  EXPECT_GE(data.flow_lines[r100.begin].source_level, sync_start);
  EXPECT_LT(data.flow_lines[r100.begin].source_level, sync_end);
  EXPECT_EQ(data.flow_lines[r100.begin].target_level, shared_async_level);

  // Flow 200: sync tid=0 -> async-only tid=99 resolves cleanly.
  ASSERT_TRUE(data.flow_line_ranges_by_flow_id.contains(200));
  const FlameChartTimelineData::FlowLineRange r200 =
      data.flow_line_ranges_by_flow_id.at(200);
  ASSERT_EQ(r200.end - r200.begin, 1u);
  EXPECT_GE(data.flow_lines[r200.begin].source_level, sync_start);
  EXPECT_LT(data.flow_lines[r200.begin].source_level, sync_end);
  EXPECT_EQ(data.flow_lines[r200.begin].target_level, async_only_level);
}

TEST_F(DataProviderPackedTest, OutOfOrderZeroDurationAsyncPairNormalizesSpan) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "ReversedAsync"});
  AddProtoProcess(resp, 1, "Device 0");

  // Emit end timestamp (50 us) before begin timestamp (20 us), both with
  // dur_ps == 0 and matching flow_id == 7.
  xprof::TraceEventSeries* async_series = AddProtoAsyncSeries(
      resp, 1, 10, 1, {50'000'000LL, -30'000'000LL}, {0ULL, 0ULL});
  async_series->add_event_metadata()->set_flow_id(7);
  async_series->add_event_metadata()->set_flow_id(7);

  Timeline tl(palette_);
  DataProvider dp;
  dp.ProcessTraceEvents(resp, tl);
  const FlameChartTimelineData& data = tl.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_THAT(data.EntryStartUs(0), DoubleEq(20.0));
  EXPECT_THAT(data.EntryTotalUs(0), DoubleEq(30.0));
}

TEST_F(DataProviderPackedTest,
       PackedIngestionPathsIgnoreStaleFilteredRefetchAfterOverviewRestore) {
  auto setup_stale_refetch_state = [&](DataProvider& dp, Timeline& tl) {
    tl.set_event_callback([](absl::string_view, const EventData&) {});
    tl.set_incremental_fetch_enabled(true);
    xprof::TraceDataResponse overview;
    overview.set_full_timespan_start_ps(0ULL);
    overview.set_full_timespan_end_ps(100'000'000'000ULL);
    AddInternedStrings(overview, {"", "overview_op"});
    AddProtoProcess(overview, 1, "HostA TPU:0", {{1, "Thread 1"}});
    AddProtoCompleteSeries(overview, 1, 1, 1, {1'000'000'000LL},
                           {100'000'000ULL});
    dp.ProcessTraceEvents(overview, tl);
    tl.InitializeLastFetchRequestRange(tl.data_time_range());
    tl.MarkCurrentDataAsFullOverview();
    tl.set_is_incremental_loading(false);
    ASSERT_EQ(tl.timeline_data().total_events(), 1u);
    ASSERT_TRUE(tl.is_showing_full_overview());

    // Zoom in to start an in-flight refetch, then zoom back out to restore the
    // overview and latch ShouldIgnoreStaleFilteredRefetch().
    tl.SetVisibleRange({1000.0, 2000.0}, /*animate=*/false);
    tl.MaybeRequestData();
    tl.SetVisibleRange({0.0, 100000.0}, /*animate=*/false);
    tl.MaybeRequestData();
    ASSERT_TRUE(tl.ShouldIgnoreStaleFilteredRefetch());
    tl.set_is_incremental_loading(true);
  };

  // 1. ProcessProtoTraceEventsInternal (via ProcessTraceEvents).
  {
    DataProvider dp;
    Timeline tl(palette_);
    setup_stale_refetch_state(dp, tl);

    xprof::TraceDataResponse stale_resp;
    stale_resp.set_full_timespan_start_ps(0ULL);
    stale_resp.set_full_timespan_end_ps(100'000'000'000ULL);
    AddInternedStrings(stale_resp, {"", "stale_op"});
    AddProtoProcess(stale_resp, 2, "StaleHost TPU:1", {{1, "StaleThread"}});
    AddProtoCompleteSeries(stale_resp, 2, 1, 1, {1'500'000'000LL},
                           {50'000'000ULL});
    dp.ProcessTraceEvents(stale_resp, tl, std::make_pair(1.0, 2.0));

    EXPECT_FALSE(tl.is_incremental_loading());
    EXPECT_TRUE(tl.is_showing_full_overview());
    EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
    EXPECT_FALSE(dp.GetProcessMappings().contains(2));
  }

  // 2. ProcessPrepackedTraceEventsInternal (via
  // ProcessPrepackedStreamedTraceEvents).
  {
    DataProvider dp;
    Timeline tl(palette_);
    setup_stale_refetch_state(dp, tl);

    xprof::TraceDataResponse stale_hdr;
    stale_hdr.set_full_timespan_start_ps(0ULL);
    stale_hdr.set_full_timespan_end_ps(100'000'000'000ULL);
    AddProtoProcess(stale_hdr, 2, "StaleHost TPU:1", {{1, "StaleThread"}});
    std::unique_ptr<StagedPackedTrack> staged_sync = MakeSingleOpStagedTrack(
        2, 1, TrackKind::kSync, 1'500'000'000ULL, 50'000'000ULL, 1);
    std::unique_ptr<StagedPackedTrack> staged_async = MakeSingleOpStagedTrack(
        2, 2, TrackKind::kAsync, 1'500'000'000ULL, 50'000'000ULL, 1, 0ULL, 1);
    bool header_released = false;
    bool input_released = false;
    dp.ProcessPrepackedStreamedTraceEvents(
        stale_hdr, {"", "stale_op"}, {staged_sync.get(), nullptr},
        {staged_async.get(), nullptr}, {2}, {},
        [&]() { header_released = true; }, [&]() { input_released = true; }, tl,
        std::make_pair(1.0, 2.0));

    EXPECT_TRUE(header_released);
    EXPECT_TRUE(input_released);
    EXPECT_EQ(staged_sync->total_events(), 0u);
    EXPECT_EQ(staged_async->total_events(), 0u);
    EXPECT_FALSE(tl.is_incremental_loading());
    EXPECT_TRUE(tl.is_showing_full_overview());
    EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
    EXPECT_FALSE(dp.GetProcessMappings().contains(2));
  }

  // 3. PublishPackedProgressiveSnapshot ignores stale filtered refetch without
  // mutating caller-owned tracks, recreating incremental state, or clearing
  // ShouldIgnoreStaleFilteredRefetch().
  {
    DataProvider dp;
    Timeline tl(palette_);
    setup_stale_refetch_state(dp, tl);

    xprof::TraceDataResponse stale_hdr;
    stale_hdr.set_full_timespan_start_ps(0ULL);
    stale_hdr.set_full_timespan_end_ps(100'000'000'000ULL);
    AddProtoProcess(stale_hdr, 2, "StaleHost TPU:1", {{1, "StaleThread"}});
    std::unique_ptr<StagedPackedTrack> staged_sync = MakeSingleOpStagedTrack(
        2, 1, TrackKind::kSync, 1'500'000'000ULL, 50'000'000ULL, 1);

    EXPECT_FALSE(dp.PublishPackedProgressiveSnapshot(
        stale_hdr, {"", "stale_op"}, {staged_sync.get()}, {}, {}, {},
        std::make_pair(0.0, 100.0), std::make_pair(1.0, 2.0), tl));
    EXPECT_FALSE(tl.is_incremental_loading());
    EXPECT_TRUE(tl.is_showing_full_overview());
    EXPECT_TRUE(tl.ShouldIgnoreStaleFilteredRefetch());
    EXPECT_EQ(staged_sync->total_events(), 1u);
    EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
    EXPECT_FALSE(dp.GetProcessMappings().contains(2));
  }

  // 4. ProcessSerializedTraceEvents ignores stale filtered refetch upfront
  // without parsing or populating details_out.
  {
    DataProvider dp;
    Timeline tl(palette_);
    setup_stale_refetch_state(dp, tl);

    xprof::TraceDataResponse stale_resp;
    stale_resp.set_full_timespan_start_ps(0ULL);
    stale_resp.set_full_timespan_end_ps(100'000'000'000ULL);
    xprof::DetailItem* detail = stale_resp.add_details();
    detail->set_name("stale_detail");
    detail->set_value(true);
    AddInternedStrings(stale_resp, {"", "stale_op"});
    AddProtoProcess(stale_resp, 2, "StaleHost TPU:1", {{1, "StaleThread"}});
    AddProtoCompleteSeries(stale_resp, 2, 1, 1, {1'500'000'000LL},
                           {50'000'000ULL});
    const std::string wire = stale_resp.SerializeAsString();

    bool released = false;
    std::vector<std::pair<std::string, bool>> details;
    EXPECT_TRUE(
        dp.ProcessSerializedTraceEvents(wire, tl, std::make_pair(1.0, 2.0),
                                        &details, [&]() { released = true; }));
    EXPECT_TRUE(released);
    EXPECT_TRUE(details.empty());
    EXPECT_FALSE(tl.is_incremental_loading());
    EXPECT_TRUE(tl.is_showing_full_overview());
    EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
    EXPECT_FALSE(dp.GetProcessMappings().contains(2));
  }

  // 5. ProcessCompressedTraceEvents ignores stale filtered refetch upfront
  // without decompressing or populating details_out.
  {
    DataProvider dp;
    Timeline tl(palette_);
    setup_stale_refetch_state(dp, tl);

    xprof::TraceDataResponse stale_resp;
    xprof::DetailItem* detail = stale_resp.add_details();
    detail->set_name("stale_detail");
    detail->set_value(true);
    AddInternedStrings(stale_resp, {"", "stale_op"});
    AddProtoProcess(stale_resp, 2, "StaleHost TPU:1", {{1, "StaleThread"}});
    AddProtoCompleteSeries(stale_resp, 2, 1, 1, {1'500'000'000LL},
                           {50'000'000ULL});
    const std::string compressed = CompressWire(stale_resp.SerializeAsString());

    bool consumed = false;
    std::vector<std::pair<std::string, bool>> details;
    EXPECT_TRUE(dp.ProcessCompressedTraceEvents(
        compressed, tl, std::make_pair(1.0, 2.0), &details,
        [&]() { consumed = true; }));
    EXPECT_TRUE(consumed);
    EXPECT_TRUE(details.empty());
    EXPECT_FALSE(tl.is_incremental_loading());
    EXPECT_TRUE(tl.is_showing_full_overview());
    EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
    EXPECT_FALSE(dp.GetProcessMappings().contains(2));
  }
}

TEST_F(DataProviderPackedTest,
       StandalonePrepackedLoadResetsCompactionRefetchAndInitialViewportFlags) {
  DataProvider dp;
  Timeline tl(palette_);
  int fetch_requests = 0;
  tl.set_event_callback([&](absl::string_view event_type, const EventData&) {
    if (event_type == kFetchData) {
      ++fetch_requests;
    }
  });
  tl.set_incremental_fetch_enabled(true);

  // Establish an initial 100 ms trace, zoom in (> kRefetchZoomRatio), and run
  // a compacted incremental refetch so `was_compacted()`,
  // `last_load_was_refetch()`, and `initial_auto_visible_range_` are all set.
  xprof::TraceDataResponse initial;
  initial.set_full_timespan_start_ps(0ULL);
  initial.set_full_timespan_end_ps(100'000'000'000ULL);
  AddInternedStrings(initial, {"", "op"});
  AddProtoProcess(initial, 1, "Device 0", {{1, "Thread 1"}});
  AddProtoCompleteSeries(initial, 1, 1, 1, {0LL, 100'000'000'000LL},
                         {1'000'000ULL, 1'000'000ULL});
  dp.ProcessTraceEvents(initial, tl);
  tl.InitializeLastFetchRequestRange(tl.data_time_range());
  tl.set_is_incremental_loading(false);
  tl.SetVisibleRange(TimeRange{1000.0, 2000.0}, /*animate=*/false);

  dp.BeginIncrementalLoad(tl);
  ParsedTraceEvents compacted_batch;
  constexpr int kCompactingEvents = 262200;
  compacted_batch.flame_events.reserve(kCompactingEvents);
  for (int i = 0; i < kCompactingEvents; ++i) {
    TraceEvent ev;
    ev.ph = Phase::kComplete;
    ev.pid = 1;
    ev.tid = 1;
    ev.id = static_cast<EventId>(i + 1);
    ev.name = "op";
    ev.ts = static_cast<Microseconds>(i) * 0.1;
    ev.dur = 0.05;
    compacted_batch.flame_events.push_back(std::move(ev));
  }
  dp.AppendTraceEventsIncremental(std::move(compacted_batch), tl,
                                  TimelineFlushMode::kDeferFlush);
  dp.FinishIncrementalLoad();
  ASSERT_TRUE(dp.was_compacted());
  ASSERT_TRUE(dp.last_load_was_refetch());

  tl.set_initial_auto_visible_range(tl.visible_range());
  tl.MaybeRequestData();
  ASSERT_EQ(fetch_requests, 0);

  xprof::TraceDataResponse standalone_hdr;
  standalone_hdr.set_full_timespan_start_ps(0ULL);
  standalone_hdr.set_full_timespan_end_ps(100'000'000'000ULL);
  AddProtoProcess(standalone_hdr, 1, "Device 0", {{1, "Thread 1"}});
  std::unique_ptr<StagedPackedTrack> staged = MakeStagedTrack(
      1, 1, TrackKind::kSync,
      {TrackEvent{.ts_ps = 0ULL, .dur_ps = 1'000'000ULL, .name_index = 1},
       TrackEvent{.ts_ps = 100'000'000'000ULL,
                  .dur_ps = 1'000'000ULL,
                  .name_index = 1}});
  dp.ProcessPrepackedStreamedTraceEvents(
      standalone_hdr, {"", "op"}, {staged.get()}, {}, {}, {}, [] {}, [] {}, tl);

  EXPECT_FALSE(dp.was_compacted());
  EXPECT_FALSE(dp.last_load_was_refetch());
  // Because standalone ProcessPrepackedStreamedTraceEvents cleared
  // initial_auto_visible_range_, MaybeRequestData() is no longer suppressed.
  tl.MaybeRequestData();
  EXPECT_EQ(fetch_requests, 1);
}

TEST_F(DataProviderPackedTest,
       WireSplitterEnforcesRemainingBudgetOnVarintsAndSliceCountCap) {
  // 1. Field-1 length varint exceeding configured remaining budget (while far
  // below 1 MiB / 2 GiB) is rejected before allocation.
  {
    std::string wire;
    AppendWireVarint(wire, (1ULL << 3) | 2ULL);  // Field 1, length-delimited.
    AppendWireVarint(wire, 500ULL);              // Claims 500 bytes.
    wire.append(16, '\x00');                     // Truncated payload.
    EXPECT_FALSE(internal::SplitCompressedWireWithLimitForTesting(
        CompressWire(wire), /*max_decompressed_bytes=*/64));
  }

  // 2. Non-field-1 length varint exceeding configured remaining budget is
  // rejected immediately.
  {
    std::string wire;
    AppendWireVarint(wire, (2ULL << 3) | 2ULL);  // Field 2, length-delimited.
    AppendWireVarint(wire, 500ULL);              // Claims 500 bytes.
    wire.append(16, '\x00');
    EXPECT_FALSE(internal::SplitCompressedWireWithLimitForTesting(
        CompressWire(wire), /*max_decompressed_bytes=*/64));
  }

  // 3. Slice-count cap blocks zip-bomb amplification from repeated tiny
  // field-1 / field-3 records inside the decompressed byte budget.
  {
    std::string three_empty_slices;
    three_empty_slices.append("\x0A\x00", 2);
    three_empty_slices.append("\x0A\x00", 2);
    three_empty_slices.append("\x1A\x00", 2);
    const std::string comp = CompressWire(three_empty_slices);
    EXPECT_TRUE(internal::SplitCompressedWireWithLimitForTesting(
        comp, /*max_decompressed_bytes=*/1024, /*chunk_size=*/0,
        /*max_slice_count=*/3));
    EXPECT_FALSE(internal::SplitCompressedWireWithLimitForTesting(
        comp, /*max_decompressed_bytes=*/1024, /*chunk_size=*/0,
        /*max_slice_count=*/2));
  }
}

TEST_F(DataProviderPackedTest,
       PrepackedFinalizationPreservesSavedOverviewFromProgressiveSnapshot) {
  DataProvider dp;
  Timeline tl(palette_);
  tl.set_event_callback([](absl::string_view, const EventData&) {});
  tl.set_incremental_fetch_enabled(true);

  xprof::TraceDataResponse overview;
  overview.set_full_timespan_start_ps(0ULL);
  overview.set_full_timespan_end_ps(100'000'000'000ULL);
  AddInternedStrings(overview, {"", "overview_op"});
  AddProtoProcess(overview, 1, "HostA TPU:0", {{1, "Thread 1"}});
  AddProtoCompleteSeries(overview, 1, 1, 1, {1'000'000'000LL},
                         {100'000'000ULL});
  dp.ProcessTraceEvents(overview, tl);
  tl.InitializeLastFetchRequestRange(tl.data_time_range());
  tl.MarkCurrentDataAsFullOverview();
  tl.set_is_incremental_loading(false);
  ASSERT_TRUE(tl.is_showing_full_overview());

  // Zoom in to trigger a filtered refetch, then publish a progressive snapshot
  // with `visible_range_from_url` so the overview is stashed.
  tl.SetVisibleRange({1000.0, 2000.0}, /*animate=*/false);
  tl.MaybeRequestData();

  xprof::TraceDataResponse refetched_hdr;
  refetched_hdr.set_full_timespan_start_ps(0ULL);
  refetched_hdr.set_full_timespan_end_ps(100'000'000'000ULL);
  AddProtoProcess(refetched_hdr, 1, "HostA TPU:0", {{1, "Thread 1"}});
  std::unique_ptr<StagedPackedTrack> staged = MakeSingleOpStagedTrack(
      1, 1, TrackKind::kSync, 1'500'000'000ULL, 50'000'000ULL, 1);

  ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
      refetched_hdr, {"", "zoomed_op"}, {staged.get()}, {}, {}, {},
      std::make_pair(0.0, 100.0), std::make_pair(1.0, 2.0), tl));
  ASSERT_TRUE(tl.HasSavedFullOverview());

  // Finalizing with defaulted `visible_range_from_url = std::nullopt` must
  // honor `incremental_state_->visible_range_from_url` and retain the stashed
  // overview.
  dp.ProcessPrepackedStreamedTraceEvents(
      refetched_hdr, {"", "zoomed_op"}, {staged.get()}, {}, {}, {}, [] {},
      [] {}, tl);
  EXPECT_TRUE(tl.HasSavedFullOverview());
  EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("zoomed_op"));

  // Zooming back out restores the saved overview, and a late finalization with
  // defaulted `visible_range_from_url = std::nullopt` while
  // `incremental_state_->visible_range_from_url` is set must be ignored.
  tl.SetVisibleRange({0.0, 100000.0}, /*animate=*/false);
  tl.MaybeRequestData();
  ASSERT_TRUE(tl.ShouldIgnoreStaleFilteredRefetch());
  tl.set_is_incremental_loading(true);
  std::unique_ptr<StagedPackedTrack> late_staged = MakeSingleOpStagedTrack(
      1, 1, TrackKind::kSync, 1'600'000'000ULL, 50'000'000ULL, 1);
  dp.ProcessPrepackedStreamedTraceEvents(
      refetched_hdr, {"", "late_op"}, {late_staged.get()}, {}, {}, {}, [] {},
      [] {}, tl);
  EXPECT_FALSE(tl.is_incremental_loading());
  EXPECT_TRUE(tl.is_showing_full_overview());
  EXPECT_EQ(late_staged->total_events(), 0u);
  EXPECT_THAT(GetEntryNames(tl.timeline_data()), ElementsAre("overview_op"));
}

TEST_F(DataProviderPackedTest,
       EmptySingleOwnedCounterPreservesCounterDataDefaultBounds) {
  DataProvider dp;
  Timeline tl(palette_);
  xprof::TraceDataResponse hdr;
  AddProtoProcess(hdr, 1, "Device 0");

  CounterEvent empty_counter;
  empty_counter.pid = 1;
  empty_counter.name = "EmptyMetric";
  empty_counter.unit = CounterUnit::kBytes;
  empty_counter.min_value = std::numeric_limits<double>::infinity();
  empty_counter.max_value = -std::numeric_limits<double>::infinity();

  dp.ProcessPrepackedStreamedTraceEvents(
      hdr, {""}, {}, {}, {}, {std::move(empty_counter)}, [] {}, [] {}, tl);

  const FlameChartTimelineData& data = tl.timeline_data();
  ASSERT_EQ(data.counter_data_by_group_index.size(), 1u);
  const CounterData& cd = data.counter_data_by_group_index.begin()->second;
  EXPECT_TRUE(cd.timestamps.empty());
  EXPECT_EQ(cd.unit, CounterUnit::kBytes);
  EXPECT_EQ(cd.min_value, std::numeric_limits<double>::max());
  EXPECT_EQ(cd.max_value, std::numeric_limits<double>::lowest());
}

TEST_F(DataProviderPackedTest,
       ExtractProtoCounterEventsNegativeDeltaSortsAndTracksPeakMaxEndPs) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "async_op", "hbm"});
  AddProtoProcess(resp, 1, "Device 0");

  xprof::TraceEventSeries* cnt = resp.add_counter_events();
  cnt->mutable_metadata()->set_process_id(1);
  cnt->mutable_metadata()->set_name_ref(2);
  // 500 us (10.0), then -300 us -> 200 us (20.0).
  cnt->add_deltas(500'000'000LL);
  cnt->add_event_metadata()->set_counter_value_double(10.0);
  cnt->add_deltas(-300'000'000LL);
  cnt->add_event_metadata()->set_counter_value_double(20.0);

  // Unclosed async event at 300 us must extend to peak counter end 500 us
  // (duration 200 us).
  xprof::TraceEventSeries* async_s = resp.add_async_events();
  async_s->mutable_metadata()->set_process_id(1);
  async_s->mutable_metadata()->set_name_ref(1);
  async_s->add_deltas(300'000'000LL);
  async_s->add_durations(0ULL);
  async_s->add_event_metadata()->set_flow_id(42);

  Timeline tl(palette_);
  DataProvider dp;
  ASSERT_TRUE(dp.ProcessSerializedTraceEvents(resp.SerializeAsString(), tl));

  const FlameChartTimelineData& d = tl.timeline_data();
  AssertTimelineDataInvariants(d);
  EXPECT_EQ(d.time_origin_ps, 200'000'000ULL);
  EXPECT_EQ(tl.data_time_range(), TimeRange(200.0, 500.0));
  ASSERT_EQ(d.total_events(), 1u);
  EXPECT_EQ(d.EntryStartPs(0), 300'000'000ULL);
  EXPECT_EQ(d.EntryTotalPs(0), 200'000'000ULL);
  ASSERT_EQ(d.counter_data_by_group_index.size(), 1u);
  const CounterData& cd = d.counter_data_by_group_index.begin()->second;
  EXPECT_THAT(cd.timestamps, ElementsAre(200.0, 500.0));
  EXPECT_THAT(cd.values, ElementsAre(20.0, 10.0));
}

TEST_F(DataProviderPackedTest,
       PrepackedUnsortedCounterUpdatesMinObservedStartPs) {
  xprof::TraceDataResponse hdr;
  AddProtoProcess(hdr, 1, "Device 0");
  const CounterEvent unsorted_counter{
      .pid = 1,
      .name = "HBM",
      .timestamps = {500.0, 200.0},
      .values = {10.0, 20.0},
      .min_value = 10.0,
      .max_value = 20.0,
  };

  // Progressive snapshot path.
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.BeginIncrementalLoad(tl);
    ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
        hdr, {""}, {}, {}, {}, {unsorted_counter}, std::nullopt, std::nullopt,
        tl));
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 200'000'000ULL);
  }

  // Final prepacked splice path.
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.ProcessPrepackedStreamedTraceEvents(
        hdr, {""}, {}, {}, {}, {unsorted_counter}, [] {}, [] {}, tl);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 200'000'000ULL);
  }
}

TEST_F(DataProviderPackedTest,
       AsyncEventsPairAcrossDuplicateInternedStringRefsAndZeroVsOob) {
  xprof::TraceDataResponse resp;
  // Indices 1 and 2 are distinct refs resolving to the same string; 0 and 99
  // (OOB) both resolve to "".
  AddInternedStrings(resp, {"", "dup_async", "dup_async"});
  AddProtoProcess(resp, 1, "Device 0");

  xprof::TraceEventSeries* as = resp.add_async_events();
  as->mutable_metadata()->set_process_id(1);
  // Pair 1 (flow_id != 0): begin ref=1 at 100us, end ref=2 at 150us.
  as->add_deltas(100'000'000LL);
  as->add_durations(0ULL);
  as->add_name_refs(1);
  as->add_event_metadata()->set_flow_id(10);

  as->add_deltas(50'000'000LL);
  as->add_durations(0ULL);
  as->add_name_refs(2);
  as->add_event_metadata()->set_flow_id(10);

  // Pair 2 (flow_id == 0): begin ref=0 at 200us, end OOB ref=99 at 250us.
  as->add_deltas(50'000'000LL);
  as->add_durations(0ULL);
  as->add_name_refs(0);
  as->add_event_metadata()->set_flow_id(0);

  as->add_deltas(50'000'000LL);
  as->add_durations(0ULL);
  as->add_name_refs(99);
  as->add_event_metadata()->set_flow_id(0);

  Timeline tl_proto(palette_), tl_wire(palette_);
  DataProvider dp_proto, dp_wire;
  dp_proto.ProcessTraceEvents(resp, tl_proto);
  ASSERT_TRUE(
      dp_wire.ProcessSerializedTraceEvents(resp.SerializeAsString(), tl_wire));

  ExpectPackedTimelineParity(tl_wire.timeline_data(), tl_proto.timeline_data());
  ASSERT_EQ(tl_wire.timeline_data().total_events(), 2u);
  EXPECT_EQ(tl_wire.timeline_data().EntryTotalPs(0), 50'000'000ULL);
  EXPECT_EQ(tl_wire.timeline_data().EntryTotalPs(1), 50'000'000ULL);
}

TEST_F(DataProviderPackedTest,
       PrepackedUpdateTimelineDataFreesBeforeBuildAndSyncsMetadata) {
  DataProvider dp;
  Timeline tl(palette_);
  tl.set_minimap_enabled(true);
  bool saw_updated_metadata_in_listener = false;
  tl.set_event_callback([&](absl::string_view event_type, const EventData&) {
    if (event_type == kMinimapUpdated && dp.GetProcessMappings().contains(1)) {
      saw_updated_metadata_in_listener = true;
    }
  });

  xprof::TraceDataResponse hdr1;
  AddProtoProcess(hdr1, 1, "Device 0", {{1, "TEC 0"}});
  auto t1 = MakeSingleOpStagedTrack(1, 1, TrackKind::kSync, 1'000'000ULL,
                                    100'000ULL, 1, 0ULL, 0, false);
  dp.BeginIncrementalLoad(tl);
  ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(hdr1, {"", "op"}, {t1.get()},
                                                  {}, {}, {}, std::nullopt,
                                                  std::nullopt, tl));
  EXPECT_TRUE(saw_updated_metadata_in_listener);
  ASSERT_FALSE(tl.timeline_data().groups.empty());

  t1->Seal(0ULL);
  bool old_groups_cleared_before_release_callback = false;
  dp.ProcessPrepackedStreamedTraceEvents(
      hdr1, {"", "op"}, {t1.get()}, {}, {}, {}, [] {},
      [&]() {
        old_groups_cleared_before_release_callback =
            tl.timeline_data().groups.empty();
      },
      tl);
  EXPECT_TRUE(old_groups_cleared_before_release_callback);
  EXPECT_EQ(tl.timeline_data().total_events(), 1u);
}

TEST_F(
    DataProviderPackedTest,
    ProcessPrepackedStreamedTraceEventsAutoMarksFinishingForViewportRescale) {
  DataProvider dp;
  Timeline tl(palette_);

  xprof::TraceDataResponse hdr;
  AddProtoProcess(hdr, 1, "Device 0", {{1, "Stream 0"}});

  auto t_snap = MakeSingleOpStagedTrack(
      1, 1, TrackKind::kSync, 0ULL, 1'500'000'000'000ULL, 1, 0ULL, 0, false);
  dp.BeginIncrementalLoad(tl);
  ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
      hdr, {"", "op"}, {t_snap.get()}, {}, {}, {}, std::nullopt, std::nullopt,
      tl));
  EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 1'500'000.0));

  // +10% final duration growth (between 2% finish tolerance and 15% mid-stream
  // threshold) without calling MarkFinishingIncrementalLoad().
  auto t_final = MakeSingleOpStagedTrack(1, 1, TrackKind::kSync, 0ULL,
                                         1'650'000'000'000ULL, 1);
  dp.ProcessPrepackedStreamedTraceEvents(
      hdr, {"", "op"}, {t_final.get()}, {}, {}, {}, [] {}, [] {}, tl);
  EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 1'650'000.0));
  EXPECT_FALSE(dp.HasPendingRefetchUpdate());
}

TEST_F(DataProviderPackedTest,
       EmptyFinalPrepackedResetsDeferredPendingUpdateState) {
  DataProvider dp;
  Timeline tl(palette_);

  // Metadata-only first snapshot: HasKnownTracks() stays false while
  // emitted_timeline_data becomes true.
  xprof::TraceDataResponse meta_only_hdr;
  AddProtoProcess(meta_only_hdr, 1, "Device 0");
  dp.BeginIncrementalLoad(tl);
  ASSERT_TRUE(dp.PublishPackedProgressiveSnapshot(
      meta_only_hdr, {""}, {}, {}, {}, {}, std::nullopt, std::nullopt, tl));

  // Trigger animation deferral so the second snapshot sets
  // has_unflushed_updates = true.
  tl.SetVisibleRange({100.0, 200.0}, /*animate=*/true);
  EXPECT_FALSE(dp.PublishPackedProgressiveSnapshot(
      meta_only_hdr, {""}, {}, {}, {}, {}, std::nullopt, std::nullopt, tl));
  EXPECT_TRUE(dp.HasPendingRefetchUpdate());

  // Empty final prepacked load resets deferred state.
  xprof::TraceDataResponse empty_hdr;
  dp.ProcessPrepackedStreamedTraceEvents(
      empty_hdr, {""}, {}, {}, {}, {}, [] {}, [] {}, tl);
  EXPECT_FALSE(dp.HasPendingRefetchUpdate());
}

TEST_F(DataProviderPackedTest,
       ProcessCompressedTraceEventsNonStaleUrlAndConsumedOnParseError) {
  // 1. Non-stale URL visible_range_from_url path.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "op"});
    AddProtoProcess(resp, 1, "Device 0", {{1, "Stream 0"}});
    AddProtoCompleteSeries(resp, 1, 1, 1, {1'000'000'000LL}, {500'000'000ULL});
    const std::string comp = CompressWire(resp.SerializeAsString());

    DataProvider dp;
    Timeline tl(palette_);
    bool consumed = false;
    EXPECT_TRUE(
        dp.ProcessCompressedTraceEvents(comp, tl, std::make_pair(0.5, 2.0),
                                        nullptr, [&]() { consumed = true; }));
    EXPECT_TRUE(consumed);
    EXPECT_EQ(tl.timeline_data().total_events(), 1u);
    EXPECT_EQ(tl.visible_range(), TimeRange(1000.0, 1500.0));
  }

  // 2. Valid Zstd + valid outer framing + malformed nested proto / field-1
  // slice invokes on_compressed_consumed before returning false.
  {
    DataProvider dp;
    Timeline tl(palette_);
    int consumed_calls = 0;
    EXPECT_FALSE(dp.ProcessCompressedTraceEvents(
        CompressWire(absl::string_view("\x12\x01\x80", 3)), tl, std::nullopt,
        nullptr, [&]() { ++consumed_calls; }));
    EXPECT_EQ(consumed_calls, 1);

    EXPECT_FALSE(dp.ProcessCompressedTraceEvents(
        CompressWire(absl::string_view("\x0A\x01\x80", 3)), tl, std::nullopt,
        nullptr, [&]() { ++consumed_calls; }));
    EXPECT_EQ(consumed_calls, 2);

    // Invalid Zstd fails before invoking on_compressed_consumed.
    EXPECT_FALSE(dp.ProcessCompressedTraceEvents("not valid zstd", tl,
                                                 std::nullopt, nullptr,
                                                 [&]() { ++consumed_calls; }));
    EXPECT_EQ(consumed_calls, 2);
  }
}

TEST_F(DataProviderPackedTest,
       ProtoAsyncEventAccumulatorStripsDurationPhaseBits) {
  // 1. Direct ProcessTraceEvents path.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "dma"});
    xprof::TraceEventSeries* async_s = resp.add_async_events();
    async_s->mutable_metadata()->set_process_id(2);
    async_s->mutable_metadata()->set_name_ref(1);
    async_s->add_deltas(1'000'000ULL);  // 1 us
    async_s->add_durations(1ULL << 63);
    async_s->add_event_metadata()->set_flow_id(9);
    async_s->add_deltas(4'000'000ULL);  // 5 us
    async_s->add_durations(1ULL << 61);
    async_s->add_event_metadata()->set_flow_id(9);

    DataProvider dp;
    Timeline tl(palette_);
    dp.ProcessTraceEvents(resp, tl);
    const FlameChartTimelineData& data = tl.timeline_data();
    AssertTimelineDataInvariants(data);
    ASSERT_EQ(data.total_events(), 1u);
    EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 1.0);
    EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 4.0);
    EXPECT_EQ(tl.data_time_range(), TimeRange(1.0, 5.0));
  }

  // 2. Compressed wire streaming path.
  {
    xprof::TraceDataResponse resp;
    AddInternedStrings(resp, {"", "dma_wire"});
    xprof::TraceEventSeries* async_s = resp.add_async_events();
    async_s->mutable_metadata()->set_process_id(2);
    async_s->mutable_metadata()->set_name_ref(1);
    async_s->add_deltas(2'000'000ULL);  // 2 us
    async_s->add_durations(1ULL << 63);
    async_s->add_event_metadata()->set_flow_id(11);
    async_s->add_deltas(6'000'000ULL);  // 8 us
    async_s->add_durations(1ULL << 62);
    async_s->add_event_metadata()->set_flow_id(11);

    DataProvider dp;
    Timeline tl(palette_);
    ASSERT_TRUE(dp.ProcessCompressedTraceEvents(
        CompressWire(resp.SerializeAsString()), tl));
    const FlameChartTimelineData& data = tl.timeline_data();
    AssertTimelineDataInvariants(data);
    ASSERT_EQ(data.total_events(), 1u);
    EXPECT_DOUBLE_EQ(data.EntryStartUs(0), 2.0);
    EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 6.0);
    EXPECT_EQ(tl.data_time_range(), TimeRange(2.0, 8.0));
  }
}

TEST_F(DataProviderPackedTest,
       UnclosedAsyncEndAndMinOriginIgnoreCancelledCompleteSpans) {
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "UnclosedAsync", "cancelled_op", "real_op"});
  AddProtoProcess(resp, 1, "P1", {{10, "T10"}});

  // Unclosed async span starting at 10 us.
  AddProtoAsyncSeries(resp, 1, 10, 1, {10'000'000LL});

  // Complete series with:
  //  - cancelled span starting earlier (1 us) and extending much later (90 us)
  //  - surviving real complete span [10, 20] us.
  xprof::TraceEventSeries* complete = resp.add_complete_events();
  complete->mutable_metadata()->set_process_id(1);
  complete->mutable_metadata()->set_thread_id(10);
  complete->add_deltas(1'000'000LL);
  complete->add_durations(50'000'000ULL |
                          duration_phase::kDurationPhaseBeginBit);
  complete->add_name_refs(2);
  complete->add_deltas(0LL);
  complete->add_durations(89'000'000ULL | duration_phase::kDurationPhaseCancel);
  complete->add_name_refs(2);
  complete->add_deltas(9'000'000LL);  // ts = 10 us
  complete->add_durations(10'000'000ULL);
  complete->add_name_refs(3);

  std::string serialized;
  ASSERT_TRUE(resp.SerializeToString(&serialized));

  for (bool use_wire : {false, true}) {
    SCOPED_TRACE(use_wire ? "wire" : "proto");
    Timeline tl(palette_);
    DataProvider dp;
    if (use_wire) {
      ASSERT_TRUE(
          dp.ProcessSerializedTraceEvents(absl::string_view(serialized), tl));
    } else {
      dp.ProcessTraceEvents(resp, tl);
    }
    const FlameChartTimelineData& data = tl.timeline_data();
    // Both time_origin_ps and unclosed async end ignore the cancelled span.
    EXPECT_EQ(data.time_origin_ps, 10'000'000ULL);
    bool found_async = false;
    for (size_t i = 0; i < data.total_events(); ++i) {
      if (data.GetEntryName(i) == "UnclosedAsync") {
        found_async = true;
        EXPECT_EQ(data.EntryStartPs(i), 10'000'000ULL);
        EXPECT_EQ(data.EntryTotalPs(i), 10'000'000ULL);
      }
    }
    EXPECT_TRUE(found_async);
  }
}

TEST_F(DataProviderPackedTest,
       ProcessTraceEventsProtoExpandsProcessesToFillViewport) {
  // Each process has 1 single-level thread (59 px); 2 fit in 140 px, 3 do not.
  xprof::TraceDataResponse resp;
  AddInternedStrings(resp, {"", "ev"});
  for (int p = 1; p <= 3; ++p) {
    xprof::Process* proc = resp.mutable_metadata()->add_processes();
    proc->set_id(p);
    proc->set_name(absl::StrCat("Process ", p));
    proc->set_sort_index(p);
    xprof::Thread* th = proc->add_threads();
    th->set_id(1);
    th->set_name("T1");
    xprof::TraceEventSeries* s = resp.add_complete_events();
    s->mutable_metadata()->set_process_id(p);
    s->mutable_metadata()->set_thread_id(1);
    s->add_deltas(1'000'000ULL);
    s->add_durations(500'000ULL);
    s->add_name_refs(1);
  }
  timeline_.set_tracks_window_height_for_test(140.0f);

  data_provider_.ProcessTraceEvents(resp, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_EQ(groups.size(), 6u);
  EXPECT_TRUE(groups[0].expanded);
  EXPECT_TRUE(groups[2].expanded);
  EXPECT_FALSE(groups[4].expanded);
}

TEST_F(DataProviderPackedTest,
       PrepackedProgressiveSnapshotDefersViewportExpansionUntilFinalCommit) {
  xprof::TraceDataResponse header;
  for (int p = 1; p <= 3; ++p) {
    xprof::Process* proc = header.mutable_metadata()->add_processes();
    proc->set_id(p);
    proc->set_name(absl::StrCat("Process ", p));
    proc->set_sort_index(p);
    xprof::Thread* th = proc->add_threads();
    th->set_id(1);
    th->set_name("T1");
  }
  std::vector<std::string> interned_strings = {"", "ev"};
  std::vector<std::unique_ptr<StagedPackedTrack>> owned_tracks;
  std::vector<StagedPackedTrack*> staged_complete;
  for (int p = 1; p <= 3; ++p) {
    owned_tracks.push_back(MakeStagedTrack(
        /*pid=*/p, /*tid=*/1, TrackKind::kSync,
        {TrackEvent{
            .ts_ps = 1'000'000ULL, .dur_ps = 500'000ULL, .name_index = 1}},
        /*origin_ps=*/0ULL));
    staged_complete.push_back(owned_tracks.back().get());
  }
  std::vector<CounterEvent> counters;
  timeline_.set_tracks_window_height_for_test(140.0f);

  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(data_provider_.PublishPackedProgressiveSnapshot(
      header, interned_strings, staged_complete, /*staged_async_tracks=*/{},
      /*async_pids=*/{}, counters, /*full_timespan=*/std::nullopt,
      /*visible_range_from_url=*/std::nullopt, timeline_));
  // Intermediate progressive snapshot keeps only the first process expanded.
  ASSERT_EQ(timeline_.timeline_data().groups.size(), 6u);
  EXPECT_TRUE(timeline_.timeline_data().groups[0].expanded);
  EXPECT_FALSE(timeline_.timeline_data().groups[2].expanded);
  EXPECT_FALSE(timeline_.timeline_data().groups[4].expanded);

  // Final commit expands processes to fill the 140 px viewport (P1 and P2).
  for (StagedPackedTrack* track : staged_complete) {
    track->Seal(/*current_origin_ps=*/0ULL);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.ProcessPrepackedStreamedTraceEvents(
      header, std::move(interned_strings), staged_complete,
      /*staged_async_tracks=*/{}, /*async_pids=*/{}, std::move(counters),
      /*release_header_metadata=*/[] {}, /*release_input_buffers=*/[] {},
      timeline_, /*visible_range_from_url=*/std::nullopt);
  data_provider_.FinishIncrementalLoad();
  ASSERT_EQ(timeline_.timeline_data().groups.size(), 6u);
  EXPECT_TRUE(timeline_.timeline_data().groups[0].expanded);
  EXPECT_TRUE(timeline_.timeline_data().groups[2].expanded);
  EXPECT_FALSE(timeline_.timeline_data().groups[4].expanded);
}

}  // namespace
}  // namespace traceviewer
