#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "imgui.h"
#include "third_party/tcmalloc/malloc_extension.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

namespace {

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::DoubleNear;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Field;
using ::testing::Ge;
using ::testing::Gt;
using ::testing::IsEmpty;
using ::testing::Lt;
using ::testing::Ne;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Pointwise;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

// Base offset for process sort indices of devices not ranked into an MPMD
// stage. Offsets unranked devices past stage ranks with headroom for PID
// tie-breaking.
constexpr uint32_t kMpmdUnrankedSortIndexBase = 1u << 30;

// Creates a metadata trace event with the specified event name and thread or
// process name argument.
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

// Creates a metadata trace event (e.g. process_sort_index or thread_sort_index)
// where args contains the key "sort_index" (kSortIndex) mapped to the given
// sort_index_value string (e.g. "10", "0", "-5.0").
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

// Creates a process metadata event setting the process name.
TraceEvent CreateProcessEvent(ProcessId pid, absl::string_view name) {
  return CreateMetadataEvent(kProcessName, pid, 0, name);
}

// Creates a thread metadata event setting the thread name.
TraceEvent CreateThreadEvent(ProcessId pid, ThreadId tid,
                             absl::string_view name) {
  return CreateMetadataEvent(kThreadName, pid, tid, name);
}

// Creates a process sort index metadata event.
TraceEvent CreateProcessSortIndexEvent(ProcessId pid, absl::string_view idx) {
  return CreateSortIndexMetadataEvent(kProcessSortIndex, pid, 0, idx);
}

// Creates a complete trace event with timing information.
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

// Creates a flow trace event for tracking causality between events.
TraceEvent CreateFlowEvent(Phase ph, EventId event_id, ProcessId pid,
                           ThreadId tid, absl::string_view name,
                           Microseconds ts, absl::string_view id = "1") {
  return {.ph = ph,
          .event_id = event_id,
          .pid = pid,
          .tid = tid,
          .name = std::string(name),
          .ts = ts,
          .id = std::string(id),
          .flow_id = ParseFlowIdString(id),
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = !id.empty()};
}

// Creates a counter event with timestamped values and calculated min/max
// bounds.
CounterEvent CreateCounterEvent(ProcessId pid, absl::string_view name,
                                const std::vector<double>& timestamps,
                                const std::vector<double>& values) {
  CounterEvent event;
  event.pid = pid;
  event.name = std::string(name);
  event.timestamps = timestamps;
  event.values = values;
  for (double val : values) {
    event.min_value = std::min(event.min_value, val);
    event.max_value = std::max(event.max_value, val);
  }
  return event;
}

// Returns the list of group names from timeline data.
std::vector<std::string> GetGroupNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.groups.size());
  for (const Group& group : data.groups) {
    names.push_back(group.name);
  }
  return names;
}

// Returns the list of resolved event names from timeline data.
std::vector<std::string> GetEntryNames(const FlameChartTimelineData& data) {
  std::vector<std::string> names;
  names.reserve(data.total_events());
  for (size_t i = 0; i < data.total_events(); ++i) {
    names.emplace_back(data.GetEntryName(i));
  }
  return names;
}

// Returns the list of top-level process IDs from timeline data.
std::vector<ProcessId> GetProcessPids(const FlameChartTimelineData& data) {
  std::vector<ProcessId> pids;
  for (const Group& group : data.groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      pids.push_back(group.pid);
    }
  }
  return pids;
}

// Matches a FlameChartGroup with the specified name and expanded state.
MATCHER_P2(GroupIs, name, expanded, "") {
  return arg.name == name && arg.expanded == expanded;
}

// Matches a FlowLine with the specified source and target timestamps.
MATCHER_P2(FlowLineIs, source_ts, target_ts, "") {
  return arg.source_ts == source_ts && arg.target_ts == target_ts;
}

class DataProviderTest : public ::testing::Test {
 protected:
  DataProviderTest() : palette_(ColorPalette::Default()), timeline_(palette_) {}

  // Resets timeline data and processes the given trace events.
  const FlameChartTimelineData& Process(
      const std::vector<TraceEvent>& flame_events, bool mpmd = false,
      const std::vector<TraceEvent>& flow_events = {}) {
    timeline_.SetTimelineData({});
    data_provider_.ProcessTraceEvents(
        ParsedTraceEvents{.flame_events = flame_events,
                          .flow_events = flow_events,
                          .mpmd_pipeline_view = mpmd},
        timeline_);
    return timeline_.timeline_data();
  }

  ColorPalette palette_;
  Timeline timeline_;
  DataProvider data_provider_;
};

TEST(DataProviderNoFixtureTest, SyncProcessWithNamedThreadsWithoutEvents) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  DataProvider data_provider;
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 10, 0, "Process_10"),
      // Thread 1: has name and event
      CreateMetadataEvent(std::string(kThreadName), 10, 1,
                          "Thread with events"),
      {.ph = Phase::kComplete,
       .pid = 10,
       .tid = 1,
       .name = "Event 1",
       .ts = 1000.0,
       .dur = 100.0},
      // Thread 2: has name, no event
      CreateMetadataEvent(std::string(kThreadName), 10, 2,
                          "Thread without events"),
      // Thread 3: no name, has event
      {.ph = Phase::kComplete,
       .pid = 10,
       .tid = 3,
       .name = "Event 3",
       .ts = 1100.0,
       .dur = 100.0},
  };

  data_provider.ProcessTraceEvents({events, {}}, timeline);

  const FlameChartTimelineData& data = timeline.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));

  EXPECT_EQ(data.groups[0].name, "Process_10");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread with events");
  EXPECT_EQ(data.groups[1].nesting_level, 2);
  EXPECT_EQ(data.groups[2].name, "Thread without events");
  EXPECT_EQ(data.groups[2].nesting_level, 2);
  EXPECT_EQ(data.groups[3].name, "Thread_3");
  EXPECT_EQ(data.groups[3].nesting_level, 2);

  EXPECT_THAT(GetEntryNames(data), ElementsAre("Event 1", "Event 3"));
}

TEST_F(DataProviderTest, ProcessEmptyTraceData) {
  const std::vector<TraceEvent> events;

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  EXPECT_THAT(timeline_.timeline_data().groups, IsEmpty());
  EXPECT_THAT(timeline_.timeline_data().entry_start_times, IsEmpty());
}

TEST_F(DataProviderTest, ResetBetweenDatasetsFitsNewDatasetToWidth) {
  // Dataset A on a fresh instance opens fit to width.
  Process({CreateCompleteEvent(1, 1, "A", 1000.0, 100.0)});
  ASSERT_EQ(timeline_.visible_range(), TimeRange(1000.0, 1100.0));
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(2));  // pid 1, tid 1.
  timeline_.set_is_incremental_loading(false);

  // The user zooms in.
  timeline_.SetVisibleRange({1000.0, 1010.0});

  // Same sequence as Application::ResetDataset().
  data_provider_.Reset();
  timeline_.ResetForNewDataset();

  // Dataset B opens fit to width and does not inherit dataset A's tracks.
  Process({CreateCompleteEvent(2, 7, "B", 0.0, 100000.0)});
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 100000.0));
  EXPECT_THAT(timeline_.timeline_data().groups, SizeIs(2));  // pid 2, tid 7.
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), ElementsAre("B"));
}

TEST_F(DataProviderTest, ProcessMetadataEvents) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread_A"),
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1")};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  // Metadata for named threads creates entries in timeline_data even without
  // events.
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(2));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Thread_A");
}

TEST_F(DataProviderTest, GetProcessMappingsSplitsSpaceTokens) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0,
                          "hostNameA /device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "hostNameB")};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const absl::flat_hash_map<ProcessId, std::string> map =
      data_provider_.GetProcessMappings();
  EXPECT_EQ(map.size(), 2);
  EXPECT_EQ(map.at(1), "hostNameA");
  EXPECT_EQ(map.at(2), "hostNameB");
}

TEST_F(DataProviderTest, GetProcessNamesReturnsFullNamesAndResets) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0,
                          "hostNameA /device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "hostNameB")};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const absl::flat_hash_map<ProcessId, std::string> names =
      data_provider_.GetProcessNames();
  EXPECT_EQ(names.size(), 2);
  EXPECT_EQ(names.at(1), "hostNameA /device:TPU:0");
  EXPECT_EQ(names.at(2), "hostNameB");

  data_provider_.Reset();
  EXPECT_TRUE(data_provider_.GetProcessNames().empty());
}

TEST_F(DataProviderTest,
       GetProcessNamesTrimsAndExcludesEmptyAndSyntheticNames) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0,
                          "hostNameA /device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "hostNameB"),
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "Host CPUs"),
      CreateMetadataEvent(std::string(kProcessName), 4, 0,
                          std::string(kAsyncXlaOps)),
      CreateMetadataEvent(std::string(kProcessName), 5, 0, "Async Workers"),
      CreateMetadataEvent(std::string(kProcessName), 6, 0, "  async workers  "),
      CreateMetadataEvent(std::string(kProcessName), 7, 0,
                          std::string(kDataMotionLayersUtilization)),
      CreateMetadataEvent(std::string(kProcessName), 8, 0, "/device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 9, 0, "/host:CPU"),
      CreateMetadataEvent(std::string(kProcessName), 10, 0, "/device:GPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 11, 0, " /device:TPU:1 "),
      CreateMetadataEvent(std::string(kProcessName), 12, 0, ""),
      CreateMetadataEvent(std::string(kProcessName), 13, 0, "   \t  "),
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  EXPECT_THAT(
      data_provider_.GetProcessNames(),
      UnorderedElementsAre(Pair(1, "hostNameA /device:TPU:0"),
                           Pair(2, "hostNameB"), Pair(3, "Host CPUs"),
                           Pair(8, "/device:TPU:0"), Pair(9, "/host:CPU"),
                           Pair(10, "/device:GPU:0"),
                           Pair(11, "/device:TPU:1")));
}

TEST_F(DataProviderTest,
       GetProcessMappingsExcludesSyntheticDeviceOnlyAndLeadingSpaceNames) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0,
                          "hostNameA /device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "hostNameB"),
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "Host CPUs"),
      CreateMetadataEvent(std::string(kProcessName), 4, 0,
                          std::string(kAsyncXlaOps)),
      CreateMetadataEvent(std::string(kProcessName), 5, 0, "Async Workers"),
      CreateMetadataEvent(std::string(kProcessName), 6, 0,
                          std::string(kDataMotionLayersUtilization)),
      CreateMetadataEvent(std::string(kProcessName), 7, 0, "/device:TPU:0"),
      CreateMetadataEvent(std::string(kProcessName), 8, 0, " /device:TPU:1"),
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  EXPECT_THAT(data_provider_.GetProcessMappings(),
              UnorderedElementsAre(Pair(1, "hostNameA"), Pair(2, "hostNameB"),
                                   Pair(3, "Host")));
}

TEST_F(DataProviderTest, ProcessMetadataEventsWithEmptyName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, ""),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, ""),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 5000.0,
       .dur = 1000.0,
       .id = "",
       .args = {}},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_101");
  EXPECT_EQ(data.groups[1].nesting_level, 2);
}

TEST_F(DataProviderTest, ProcessMetadataEventsWithNoNameArg) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 0,
       .name = std::string(kProcessName),
       .ts = 0.0,
       .dur = 0.0,
       .id = "",
       .args = {}},
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 101,
       .name = std::string(kThreadName),
       .ts = 0.0,
       .dur = 0.0,
       .id = "",
       .args = {}},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 5000.0,
       .dur = 1000.0,
       .id = "",
       .args = {}},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_101");
  EXPECT_EQ(data.groups[1].nesting_level, 2);
}

TEST_F(DataProviderTest, ThreadSorting) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "C"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "B"),
      // Thread 200 has sort_index 10
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 200,
       .name = std::string(kThreadSortIndex),
       .args = {{std::string(kSortIndex), "10"}}},
      CreateMetadataEvent(std::string(kThreadName), 1, 300, "A"),
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 300,
       .name = std::string(kThreadSortIndex),
       .args = {{std::string(kSortIndex), "5"}}},
      // Complete events to ensure tracks are generated
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E2", .ts = 2.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 300, .name = "E3", .ts = 3.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  // Unindexed thread "C" defaults to sort_index 0, preceding index 5 ("A")
  // and 10 ("B").
  EXPECT_EQ(data.groups[1].name, "C");
  EXPECT_EQ(data.groups[2].name, "A");
  EXPECT_EQ(data.groups[3].name, "B");
}

TEST_F(DataProviderTest, ProcessSorting) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(
          std::string(kProcessName), 2003, 0,
          "server.9894.0000-yumciex-dwe13.0.0_2328527 /device:TPU:0"),
      CreateMetadataEvent(std::string(kThreadName), 2003, 1, "Thread_TPU0"),
      CreateMetadataEvent(
          std::string(kProcessName), 2001, 0,
          "server.9894.0000-yumciex-dwe13.0.0_2328527 /device:TPU:2"),
      CreateMetadataEvent(std::string(kThreadName), 2001, 1, "Thread_TPU2"),
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  // TPU:0 (pid 2003) should sort before TPU:2 (pid 2001) alphabetically when
  // sort indices are equal.
  EXPECT_EQ(data.groups[0].name,
            "server.9894.0000-yumciex-dwe13.0.0_2328527 /device:TPU:0");
  EXPECT_EQ(data.groups[2].name,
            "server.9894.0000-yumciex-dwe13.0.0_2328527 /device:TPU:2");
}

// --- Thread Sorting Tests (CompareThreadsForSort) ---

TEST_F(DataProviderTest,
       ThreadSortingDifferentSortIndicesAscendingAndDescending) {
  // Thread 100 has sort_index 5, Thread 200 has sort_index 10.
  // Thread 100 should come before Thread 200 regardless of thread name.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Zebra"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 100, "5"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "Apple"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 200, "10"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Zebra");
  EXPECT_EQ(data.groups[2].name, "Apple");
}

TEST_F(DataProviderTest, ThreadSortingEqualSortIndicesFallbackToName) {
  // Both threads have sort_index = 5. Fallback to alphabetical thread name.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Zebra"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 100, "5"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "Apple"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 200, "5"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Apple");
  EXPECT_EQ(data.groups[2].name, "Zebra");
}

TEST_F(DataProviderTest, ThreadSortingOneThreadHasSortIndexPrecedesOneWithout) {
  // Thread 100 has sort_index 10 and name "Zebra".
  // Thread 200 has no sort_index and name "Apple".
  // Unindexed thread defaults to sort_index = 0, so "Apple" (0) precedes
  // "Zebra" (10).
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Zebra"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 100, "10"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "Apple"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Apple");
  EXPECT_EQ(data.groups[2].name, "Zebra");

  // Inverted: Thread 100 has no sort index ("Apple"), Thread 200 has sort index
  // ("Zebra")
  Timeline timeline2(palette_);
  DataProvider data_provider2;
  const std::vector<TraceEvent> events2 = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Apple"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "Zebra"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 200, "10"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E2", .ts = 2.0},
  };

  data_provider2.ProcessTraceEvents({events2, {}}, timeline2);

  const FlameChartTimelineData& data2 = timeline2.timeline_data();
  ASSERT_THAT(data2.groups, SizeIs(3));
  EXPECT_EQ(data2.groups[0].name, "Process_1");
  EXPECT_EQ(data2.groups[1].name, "Apple");
  EXPECT_EQ(data2.groups[2].name, "Zebra");
}

TEST_F(DataProviderTest, ThreadSortingNeitherThreadHasSortIndexFallbackToName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Zebra"),
      CreateMetadataEvent(std::string(kThreadName), 1, 200, "Apple"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 200, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Apple");
  EXPECT_EQ(data.groups[2].name, "Zebra");
}

TEST_F(DataProviderTest, ThreadSortingEqualNamesFallbackToTidTieBreaker) {
  // Both threads have the same name "Worker", neither has sort index.
  // Fallback to tid comparison: tid 50 < tid 100.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 100, "Worker"),
      CreateMetadataEvent(std::string(kThreadName), 1, 50, "Worker"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 100, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 50, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Worker");
  EXPECT_EQ(data.groups[2].name, "Worker");
  EXPECT_EQ(data.groups[1].tid, 50);
  EXPECT_EQ(data.groups[2].tid, 100);
}

TEST_F(DataProviderTest, ThreadSorting_NaturalNumericalTidWhenUnnamed) {
  // Unnamed threads fall back to numerical tid order: tid 2 < tid 10.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      // Thread 2 has complete event (no name metadata)
      {.ph = Phase::kComplete, .pid = 1, .tid = 2, .name = "E1", .ts = 1.0},
      // Thread 10 has complete event (no name metadata)
      {.ph = Phase::kComplete, .pid = 1, .tid = 10, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Thread_2");
  EXPECT_EQ(data.groups[2].name, "Thread_10");
}

TEST_F(DataProviderTest, ThreadSorting_NamedThreadsPrioritizedOverUnnamed) {
  // Named threads are prioritized before unnamed threads when neither has a
  // sort index.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      // Thread 1 is unnamed (fallback name "Thread_1")
      {.ph = Phase::kComplete, .pid = 1, .tid = 1, .name = "E1", .ts = 1.0},
      // Thread 2 is named "Worker" ('W' > 'T' in ASCII, but named takes
      // precedence)
      CreateMetadataEvent(std::string(kThreadName), 1, 2, "Worker"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 2, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(3));
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Worker");
  EXPECT_EQ(data.groups[2].name, "Thread_1");
}

TEST_F(DataProviderTest, ProcessSorting_NaturalNumericalPidWhenUnnamed) {
  // Unnamed processes fall back to numerical pid order: pid 2 < pid 10.
  const std::vector<TraceEvent> events = {
      // Process 10 has complete event (no name metadata)
      {.ph = Phase::kComplete, .pid = 10, .tid = 1, .name = "E1", .ts = 1.0},
      // Process 2 has complete event (no name metadata)
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Process_2");
  EXPECT_EQ(data.groups[2].name, "Process_10");
}

TEST_F(DataProviderTest, ThreadSortingInAsyncProcessTrack) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Async Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "AsyncThread"),
      CreateMetadataEvent(std::string(kThreadName), 1, 20, "Thread20"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 20, "2"),
      CreateMetadataEvent(std::string(kThreadName), 1, 30, "Thread30"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 30, "5"),
      // Async event (is_async = true) on tid 10 to trigger
      // PopulateAsyncProcessTrack
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "AsyncOp",
       .ts = 1.0,
       .dur = 10.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 20,
       .name = "SyncOp1",
       .ts = 2.0,
       .dur = 5.0,
       .is_async = false},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 30,
       .name = "SyncOp2",
       .ts = 3.0,
       .dur = 5.0,
       .is_async = false},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Async Process");
  // Standard sync threads precede named async tracks:
  EXPECT_EQ(data.groups[1].name, "Thread20");
  EXPECT_EQ(data.groups[2].name, "Thread30");
  EXPECT_EQ(data.groups[3].name, "AsyncOp");
}

TEST_F(DataProviderTest,
       AsyncProcessSameTidDoesNotOverwriteSyncThreadFlowLevel) {
  const std::vector<TraceEvent> flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Async Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 55, "SyncThread55"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 55, "1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 56, "SyncThread56"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 56, "2"),
      // Flow source on SyncThread55 (level 0)
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "FlowSrc",
       .ts = 100.0,
       .dur = 50.0},
      // Flow target on SyncThread56 (level 1)
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 56,
       .name = "FlowDst",
       .ts = 300.0,
       .dur = 50.0},
      // Async event reusing tid 55 and name "AsyncTrack" overlapping FlowSrc
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "AsyncTrack",
       .ts = 100.0,
       .dur = 50.0,
       .id = "AsyncTrack",
       .is_async = true},
  };

  const std::vector<TraceEvent> flow_events = {
      CreateFlowEvent(Phase::kFlowStart, 1, 1, 55, "flow_s", 120.0, "999"),
      CreateFlowEvent(Phase::kFlowEnd, 2, 1, 56, "flow_f", 320.0, "999"),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // Expect groups: Process (level 0), SyncThread55 (level 0), SyncThread56
  // (level 1), AsyncTrack (level 2)
  ASSERT_GE(data.groups.size(), 4u);
  EXPECT_EQ(data.groups[1].name, "SyncThread55");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[2].name, "SyncThread56");
  EXPECT_EQ(data.groups[2].start_level, 1);
  EXPECT_EQ(data.groups[3].name, "AsyncTrack");
  EXPECT_EQ(data.groups[3].start_level, 2);

  // Verify flow line connecting FlowSrc to FlowDst has source_level == 0 and
  // target_level == 1
  ASSERT_EQ(data.flow_lines.size(), 1u);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

// --- Process Sorting Tests (GetSortedProcessIds) ---

TEST_F(DataProviderTest, ProcessSortingBothHaveEqualSortIndexFallsBackToName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Zebra Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0, "5"),
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 1, .name = "E1", .ts = 1.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Apple Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 2, 0, "5"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread2"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Apple Process");
  EXPECT_EQ(data.groups[2].name, "Zebra Process");
}

TEST_F(DataProviderTest, ProcessSortingOneHasSortIndexPrecedesOneWithout) {
  // Process 1 has sort_index 10 and name "Zebra Process".
  // Process 2 has no sort_index and name "Apple Process".
  // Unindexed process defaults to sort_index = 0, so Process 2 precedes
  // Process 1.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Zebra Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0, "10"),
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 1, .name = "E1", .ts = 1.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Apple Process"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread2"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Apple Process");
  EXPECT_EQ(data.groups[2].name, "Zebra Process");

  // Inverted: Process 1 has no sort index, Process 2 has sort index 10
  Timeline timeline2(palette_);
  DataProvider data_provider2;
  const std::vector<TraceEvent> events2 = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Apple Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 1, .name = "E1", .ts = 1.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Zebra Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 2, 0, "10"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread2"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider2.ProcessTraceEvents({events2, {}}, timeline2);

  const FlameChartTimelineData& data2 = timeline2.timeline_data();
  ASSERT_THAT(data2.groups, SizeIs(4));
  EXPECT_EQ(data2.groups[0].name, "Apple Process");
  EXPECT_EQ(data2.groups[2].name, "Zebra Process");
}

TEST_F(DataProviderTest,
       ProcessSortingNeitherProcessHasSortIndexFallbackToName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Zebra Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 1, .name = "E1", .ts = 1.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Apple Process"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread2"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Apple Process");
  EXPECT_EQ(data.groups[2].name, "Zebra Process");
}

TEST_F(DataProviderTest,
       ProcessSortingNeitherProcessHasSortIndexSameNameFallbackToPid) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 50, 0, "Node"),
      CreateMetadataEvent(std::string(kThreadName), 50, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 50, .tid = 1, .name = "E1", .ts = 1.0},

      CreateMetadataEvent(std::string(kProcessName), 20, 0, "Node"),
      CreateMetadataEvent(std::string(kThreadName), 20, 1, "Thread2"),
      {.ph = Phase::kComplete, .pid = 20, .tid = 1, .name = "E2", .ts = 2.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Node");
  EXPECT_EQ(data.groups[2].name, "Node");
  EXPECT_EQ(data.groups[0].pid, 20);
  EXPECT_EQ(data.groups[2].pid, 50);
}

TEST_F(DataProviderTest, MpmdSuppressEmptyTracks) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "MPMD_Process"),
      CreateThreadEvent(10, 1, "Active_Thread"),
      CreateCompleteEvent(10, 1, "_layer_0.Event 1"),
      CreateThreadEvent(10, 2, "Empty_Thread"),
  };

  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/true)),
              ElementsAre("MPMD_Process", "Active_Thread"));
  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/false)),
              ElementsAre("MPMD_Process", "Active_Thread", "Empty_Thread"));
}

TEST_F(DataProviderTest, MpmdSuppressEmptyProcessTracks) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "Active_Process"),
      CreateThreadEvent(10, 1, "Active_Thread"),
      CreateCompleteEvent(10, 1, "_layer_0.Event 1"),
      CreateProcessEvent(20, "Empty_Process"),
      CreateThreadEvent(20, 1, "Steps"),
      CreateThreadEvent(20, 2, "Empty_Thread"),
  };

  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/true)),
              ElementsAre("Active_Process", "Active_Thread"));
  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/false)),
              ElementsAre("Active_Process", "Active_Thread", "Empty_Process",
                          "Empty_Thread", "Steps"));
}

TEST_F(DataProviderTest, MpmdPreserveCollectiveAndNonLayerEvents) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "TPU_Process"),
      CreateThreadEvent(10, 1, "Active_Thread"),
      CreateThreadEvent(10, 2, "AllReduce"),
      CreateThreadEvent(10, 3, "AllGather"),
      CreateCompleteEvent(10, 1, "_layer_0.inc_prefill_step_2k", 1000.0, 100.0),
      CreateCompleteEvent(10, 2, "AllReduce.Sync", 1000.0, 50.0),
      CreateCompleteEvent(10, 3, "AllGather.Sync", 1000.0, 50.0),
  };

  EXPECT_THAT(
      GetGroupNames(Process(events, /*mpmd=*/true)),
      ElementsAre("TPU_Process", "Active_Thread", "AllGather", "AllReduce"));
  EXPECT_THAT(
      GetGroupNames(Process(events, /*mpmd=*/false)),
      ElementsAre("TPU_Process", "Active_Thread", "AllGather", "AllReduce"));
}

TEST_F(DataProviderTest, MpmdPreservePrimaryTrackWhenEmptyDuringZoomPan) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "TPU_Process"),
      CreateThreadEvent(10, 1, "XLA Modules"),
      CreateThreadEvent(10, 2, "Secondary_Thread"),
  };

  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/true)),
              ElementsAre("TPU_Process", "XLA Modules"));
}

TEST_F(DataProviderTest, MpmdPreservesSortIndexAcrossIncrementalReloads) {
  // Device 10 has sort_index 0, Device 20 has sort_index 1, Device 1 (low PID)
  // has sort_index 2.
  const std::vector<TraceEvent> initial_events = {
      CreateProcessEvent(10, "Process 10"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 10, 0, "0"),
      CreateThreadEvent(10, 1, "XLA Modules"),
      CreateCompleteEvent(10, 1, "event1", 10.0, 5.0),

      CreateProcessEvent(20, "Process 20"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 20, 0, "1"),
      CreateThreadEvent(20, 1, "XLA Modules"),
      CreateCompleteEvent(20, 1, "event2", 10.0, 5.0),

      CreateProcessEvent(1, "Process 1"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0, "2"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "event3", 10.0, 5.0),
  };

  ParsedTraceEvents initial_parsed;
  initial_parsed.flame_events = initial_events;
  initial_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(initial_parsed, timeline_);

  const FlameChartTimelineData& initial_data = timeline_.timeline_data();
  ASSERT_THAT(GetProcessPids(initial_data), ElementsAre(10, 20, 1));

  // Reload with different sort indices (e.g. Device 1 gets sort_index 0 < pid,
  // Device 10 gets sort_index 25). The original sort indices must be preserved.
  const std::vector<TraceEvent> reload_events = {
      CreateProcessEvent(10, "Process 10"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 10, 0, "25"),
      CreateThreadEvent(10, 1, "XLA Modules"),
      CreateCompleteEvent(10, 1, "event1_reloaded", 20.0, 5.0),

      CreateProcessEvent(20, "Process 20"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 20, 0, "1"),
      CreateThreadEvent(20, 1, "XLA Modules"),
      CreateCompleteEvent(20, 1, "event2_reloaded", 20.0, 5.0),

      CreateProcessEvent(1, "Process 1"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0, "0"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "event3_reloaded", 20.0, 5.0),
  };

  ParsedTraceEvents reload_parsed;
  reload_parsed.flame_events = reload_events;
  reload_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(reload_parsed, timeline_);

  const FlameChartTimelineData& reloaded_data = timeline_.timeline_data();
  EXPECT_THAT(GetProcessPids(reloaded_data), ElementsAre(10, 20, 1));
}

TEST_F(DataProviderTest, MpmdWindowedFirstLoadDoesNotFreezeSubsetOrder) {
  // First load is a zoomed-in window containing only a subset of devices (2 and
  // 3) which receive incoming sort indices 0 and 1.
  const std::vector<TraceEvent> windowed_events = {
      CreateProcessEvent(2, "Device 2"),
      CreateProcessSortIndexEvent(2, "0"),
      CreateThreadEvent(2, 1, "XLA Modules"),
      CreateCompleteEvent(2, 1, "event2", 10.0, 5.0),

      CreateProcessEvent(3, "Device 3"),
      CreateProcessSortIndexEvent(3, "1"),
      CreateThreadEvent(3, 1, "XLA Modules"),
      CreateCompleteEvent(3, 1, "event3", 10.0, 5.0),
  };

  ParsedTraceEvents windowed_parsed;
  windowed_parsed.flame_events = windowed_events;
  windowed_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(windowed_parsed, timeline_);

  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()), ElementsAre(2, 3));

  // Second load is full-range containing all devices (0, 1, 2, 3) with full
  // ranks.
  const std::vector<TraceEvent> full_events = {
      CreateProcessEvent(0, "Device 0"),
      CreateProcessSortIndexEvent(0, "0"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "event0", 10.0, 5.0),

      CreateProcessEvent(1, "Device 1"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "event1", 10.0, 5.0),

      CreateProcessEvent(2, "Device 2"),
      CreateProcessSortIndexEvent(2, "2"),
      CreateThreadEvent(2, 1, "XLA Modules"),
      CreateCompleteEvent(2, 1, "event2", 10.0, 5.0),

      CreateProcessEvent(3, "Device 3"),
      CreateProcessSortIndexEvent(3, "3"),
      CreateThreadEvent(3, 1, "XLA Modules"),
      CreateCompleteEvent(3, 1, "event3", 10.0, 5.0),
  };

  ParsedTraceEvents full_parsed;
  full_parsed.flame_events = full_events;
  full_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(full_parsed, timeline_);

  // The full range load must supersede the initial subset order.
  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()),
              ElementsAre(0, 1, 2, 3));

  // Third load zooms back into devices 2 and 3 with subset indices 0 and 1.
  // The established full-range process group order [Device 0..3] must be
  // preserved.
  data_provider_.ProcessTraceEvents(windowed_parsed, timeline_);
  std::vector<std::string> process_names;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      process_names.push_back(group.name);
    }
  }
  EXPECT_THAT(process_names,
              ElementsAre("Device 0", "Device 1", "Device 2", "Device 3"));

  // A subsequent load with events across all devices where incoming metadata
  // only indexes subset devices 2 and 3 must preserve the established
  // full-range order.
  const std::vector<TraceEvent> all_devices_subset_indexed = {
      CreateProcessEvent(0, "Device 0"),
      CreateCompleteEvent(0, 1, "event0_new", 20.0, 5.0),

      CreateProcessEvent(1, "Device 1"),
      CreateCompleteEvent(1, 1, "event1_new", 20.0, 5.0),

      CreateProcessEvent(2, "Device 2"),
      CreateProcessSortIndexEvent(2, "0"),
      CreateCompleteEvent(2, 1, "event2_new", 20.0, 5.0),

      CreateProcessEvent(3, "Device 3"),
      CreateProcessSortIndexEvent(3, "1"),
      CreateCompleteEvent(3, 1, "event3_new", 20.0, 5.0),
  };
  ParsedTraceEvents subset_parsed;
  subset_parsed.flame_events = all_devices_subset_indexed;
  subset_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(subset_parsed, timeline_);
  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()),
              ElementsAre(0, 1, 2, 3));
}

TEST_F(DataProviderTest,
       MpmdIdleTpuHiddenAndRankedStageRetainedAcrossZoomAndOverwrite) {
  // Load 1: Full load (K = 2).
  // Device 0: Stage 0 (sort_index = 0) with XLA Modules event.
  // Device 1: Stage 1 (sort_index = 1) with XLA Modules event.
  // Device 2: Active unranked TPU (sort_index = Base + 2) with XLA Ops event.
  // Device 3: Genuinely idle TPU core (sort_index = Base + 3) with 0 events.
  const std::vector<TraceEvent> full_events = {
      CreateProcessEvent(0, "Stage 0"),
      CreateProcessSortIndexEvent(0, "0"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "stage0_op", 10.0, 5.0),

      CreateProcessEvent(1, "Stage 1"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "stage1_op", 10.0, 5.0),

      CreateProcessEvent(2, "Unranked Active TPU"),
      CreateProcessSortIndexEvent(2,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 2)),
      CreateThreadEvent(2, 1, "XLA Modules"),
      CreateThreadEvent(2, 2, "XLA Ops"),
      CreateCompleteEvent(2, 2, "compute_op", 10.0, 5.0),

      CreateProcessEvent(3, "Idle TPU"),
      CreateProcessSortIndexEvent(3,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 3)),
      CreateThreadEvent(3, 1, "XLA Modules"),
  };

  ParsedTraceEvents full_parsed;
  full_parsed.flame_events = full_events;
  full_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(full_parsed, timeline_);

  // Idle TPU (device 3) has 0 child tracks and is popped (hidden).
  // Device 2 (unranked active) is displayed with XLA Ops, omitting empty XLA
  // Modules. Ranked stages 0 and 1 are displayed with XLA Modules.
  std::vector<std::string> group_names;
  for (const Group& group : timeline_.timeline_data().groups) {
    group_names.push_back(group.name);
  }
  EXPECT_THAT(group_names,
              ElementsAre("Stage 0", "XLA Modules", "Stage 1", "XLA Modules",
                          "Unranked Active TPU", "XLA Ops"));
  EXPECT_THAT(GetProcessPids(timeline_.timeline_data()), ElementsAre(0, 1, 2));

  // Load 2: Zoomed-in load (K' = 1 < K = 2).
  // Only Stage 0 has active events; Stage 1 has 0 events and incoming index
  // >= Base. MergeProcessSortIndices preserves Stage 1's rank (1 < Base),
  // and PopulateSyncProcessTrack keeps Stage 1's empty XLA Modules track.
  const std::vector<TraceEvent> zoomed_events = {
      CreateProcessEvent(0, "Stage 0"),
      CreateProcessSortIndexEvent(0, "0"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "stage0_op", 10.0, 5.0),

      CreateProcessEvent(1, "Stage 1"),
      CreateProcessSortIndexEvent(1,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
      CreateThreadEvent(1, 1, "XLA Modules"),

      CreateProcessEvent(2, "Unranked Active TPU"),
      CreateProcessSortIndexEvent(2,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 2)),
      CreateThreadEvent(2, 1, "XLA Modules"),
      CreateThreadEvent(2, 2, "XLA Ops"),

      CreateProcessEvent(3, "Idle TPU"),
      CreateProcessSortIndexEvent(3,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 3)),
      CreateThreadEvent(3, 1, "XLA Modules"),
  };

  ParsedTraceEvents zoomed_parsed;
  zoomed_parsed.flame_events = zoomed_events;
  zoomed_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(zoomed_parsed, timeline_);

  std::vector<std::string> zoomed_group_names;
  for (const Group& group : timeline_.timeline_data().groups) {
    zoomed_group_names.push_back(group.name);
  }
  // Stage 1 is retained despite 0 events in the zoomed slice.
  // Device 2 and Device 3 are unranked with 0 events and are hidden.
  EXPECT_THAT(zoomed_group_names,
              ElementsAre("Stage 0", "XLA Modules", "Stage 1", "XLA Modules"));

  // Load 3: Expanding to wider coverage (K'' = 3 > K = 2).
  // Incoming has 3 stages (0, 1, 4), where device 0 is reassigned to sort
  // index 1 (< Base), exercising the `should_overwrite == true` branch for an
  // existing ranked device.
  const std::vector<TraceEvent> wider_events = {
      CreateProcessEvent(0, "Stage 1"),
      CreateProcessSortIndexEvent(0, "1"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "stage1_op", 10.0, 5.0),

      CreateProcessEvent(1, "Stage 0"),
      CreateProcessSortIndexEvent(1, "0"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "stage0_op", 10.0, 5.0),

      CreateProcessEvent(4, "Stage 2"),
      CreateProcessSortIndexEvent(4, "2"),
      CreateThreadEvent(4, 1, "XLA Modules"),
      CreateCompleteEvent(4, 1, "stage2_op", 10.0, 5.0),

      CreateProcessEvent(2, "Unranked Active TPU"),
      CreateProcessSortIndexEvent(2,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 2)),
      CreateThreadEvent(2, 2, "XLA Ops"),
      CreateCompleteEvent(2, 2, "compute_op", 10.0, 5.0),
  };

  ParsedTraceEvents wider_parsed;
  wider_parsed.flame_events = wider_events;
  wider_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(wider_parsed, timeline_);

  std::vector<std::string> wider_pids;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      wider_pids.push_back(group.name);
    }
  }
  EXPECT_THAT(wider_pids, ElementsAre("Stage 0", "Stage 1", "Stage 2",
                                      "Unranked Active TPU"));

  // Also test case where !inserted && !should_overwrite && it->second < Base:
  // Sub-window load with K = 1 incoming stages where existing has K = 3 stages.
  // Existing device 0 (rank 1) receives sort index 0 from sub-window with K
  // = 1. Since should_overwrite is false and it->second (1) < Base, it->second
  // remains 1.
  const std::vector<TraceEvent> narrow_events = {
      CreateProcessEvent(0, "Stage 0"),
      CreateProcessSortIndexEvent(0, "0"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "stage0_op", 10.0, 5.0),
  };
  ParsedTraceEvents narrow_parsed;
  narrow_parsed.flame_events = narrow_events;
  narrow_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(narrow_parsed, timeline_);
}

TEST_F(
    DataProviderTest,
    MpmdSubWindowPanUpgradesPreviouslyUnrankedStageAndMissingIndexSortsLast) {
  // Load 1: Sub-window 1 (K = 1).
  // Device 0 is Stage 0. Device 1 has 0 events and receives Base + 1.
  // Device 5 has events but no sort index metadata (missing index).
  const std::vector<TraceEvent> subwindow1_events = {
      CreateProcessEvent(0, "Device 0"),
      CreateProcessSortIndexEvent(0, "0"),
      CreateThreadEvent(0, 1, "XLA Modules"),
      CreateCompleteEvent(0, 1, "stage0_op", 10.0, 5.0),

      CreateProcessEvent(1, "Device 1"),
      CreateProcessSortIndexEvent(1,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
      CreateThreadEvent(1, 1, "XLA Modules"),

      CreateProcessEvent(5, "Device 5 (No Index)"),
      CreateThreadEvent(5, 1, "Worker Thread"),
      CreateCompleteEvent(5, 1, "worker_op", 10.0, 5.0),
  };

  ParsedTraceEvents subwindow1_parsed;
  subwindow1_parsed.flame_events = subwindow1_events;
  subwindow1_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(subwindow1_parsed, timeline_);

  // Device 0 (rank 0), Device 1 (rank Base + 1), Device 5 (missing index ->
  // UINT32_MAX). Device 1 is unranked with 0 events, so it is hidden. Device 5
  // sorts after ranked stages and Base + id unranked devices.
  std::vector<std::string> load1_processes;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      load1_processes.push_back(group.name);
    }
  }
  EXPECT_THAT(load1_processes, ElementsAre("Device 0", "Device 5 (No Index)"));

  // Load 2: Pan to Sub-window 2 (K' = 1).
  // Device 1 now executes Stage 0 (sort_index = 0 < Base).
  // Even though incoming_ranks (1) == existing_ranks (1), Device 1 had
  // sort_index >= Base in existing map, so it is upgraded to 0.
  // Device 0 receives Base + 0, which does not clobber its existing rank 0.
  const std::vector<TraceEvent> subwindow2_events = {
      CreateProcessEvent(0, "Device 0"),
      CreateProcessSortIndexEvent(0,
                                  absl::StrCat(kMpmdUnrankedSortIndexBase + 0)),
      CreateThreadEvent(0, 1, "XLA Modules"),

      CreateProcessEvent(1, "Device 1"),
      CreateProcessSortIndexEvent(1, "0"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateCompleteEvent(1, 1, "stage1_op", 20.0, 5.0),
  };

  ParsedTraceEvents subwindow2_parsed;
  subwindow2_parsed.flame_events = subwindow2_events;
  subwindow2_parsed.mpmd_pipeline_view = true;
  data_provider_.ProcessTraceEvents(subwindow2_parsed, timeline_);

  std::vector<std::string> load2_processes;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      load2_processes.push_back(group.name);
    }
  }
  // Both Device 0 and Device 1 are retained because both are ranked stages (<
  // Base), while Device 5 has 0 events in this window so its group is omitted.
  EXPECT_THAT(load2_processes, ElementsAre("Device 0", "Device 1"));

  // Also verify that when is_mpmd is false, a process with missing sort index
  // falls back to std::nullopt and is sorted alphabetically.
  DataProvider fresh_provider;
  Timeline fresh_timeline(palette_);
  const std::vector<TraceEvent> non_mpmd_events = {
      CreateProcessEvent(9, "Beta"),
      CreateThreadEvent(9, 1, "T1"),
      CreateCompleteEvent(9, 1, "e1", 1.0, 1.0),

      CreateProcessEvent(8, "Alpha"),
      CreateThreadEvent(8, 1, "T1"),
      CreateCompleteEvent(8, 1, "e2", 1.0, 1.0),
  };
  ParsedTraceEvents non_mpmd_parsed;
  non_mpmd_parsed.flame_events = non_mpmd_events;
  non_mpmd_parsed.mpmd_pipeline_view = false;
  fresh_provider.ProcessTraceEvents(non_mpmd_parsed, fresh_timeline);

  std::vector<std::string> non_mpmd_pids;
  for (const Group& group : fresh_timeline.timeline_data().groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      non_mpmd_pids.push_back(group.name);
    }
  }
  EXPECT_THAT(non_mpmd_pids, ElementsAre("Alpha", "Beta"));
}

TEST_F(DataProviderTest, MpmdThreadSortingPermutation) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "TPU_Process"),
      CreateThreadEvent(10, 1, "Async_Framework"),
      CreateThreadEvent(10, 2, "XLA Modules"),
  };

  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/true)),
              ElementsAre("TPU_Process", "XLA Modules"));
  EXPECT_THAT(GetGroupNames(Process(events, /*mpmd=*/false)),
              ElementsAre("TPU_Process", "Async_Framework", "XLA Modules"));
}

TEST_F(DataProviderTest, MpmdFirstProcessSuppressedExpansion) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(10, "Empty_Process"),
      CreateProcessSortIndexEvent(10, "1"),
      CreateThreadEvent(10, 1, "Steps"),
      CreateThreadEvent(10, 2, "Async_Framework"),

      CreateProcessEvent(20, "Active_Process"),
      CreateProcessSortIndexEvent(20, "2"),
      CreateThreadEvent(20, 1, "Active_Thread"),
      CreateCompleteEvent(20, 1, "Event_1"),

      CreateProcessEvent(30, "Active_Process_2"),
      CreateProcessSortIndexEvent(30, "3"),
      CreateThreadEvent(30, 1, "Active_Thread_2"),
      CreateCompleteEvent(30, 1, "Event_2"),
  };

  EXPECT_THAT(Process(events, /*mpmd=*/true).groups,
              ElementsAre(GroupIs("Active_Process", true),
                          GroupIs("Active_Thread", true),
                          GroupIs("Active_Process_2", false),
                          GroupIs("Active_Thread_2", true)));
  EXPECT_THAT(
      Process(events, /*mpmd=*/false).groups,
      ElementsAre(
          GroupIs("Empty_Process", true), GroupIs("Async_Framework", true),
          GroupIs("Steps", true), GroupIs("Active_Process", false),
          GroupIs("Active_Thread", true), GroupIs("Active_Process_2", false),
          GroupIs("Active_Thread_2", true)));
}

TEST_F(DataProviderTest, ProcessTraceEventsEmptyEventsSetsMpmdFlag) {
  Process({}, /*mpmd=*/true);
  EXPECT_TRUE(timeline_.mpmd_pipeline_view_enabled());

  Process({}, /*mpmd=*/false);
  EXPECT_FALSE(timeline_.mpmd_pipeline_view_enabled());
}

TEST_F(DataProviderTest, MpmdSuppressFlowLinesForSuppressedTracks) {
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(10, "Host_Process"),
      CreateThreadEvent(10, 1, "Host_Thread"),
      CreateProcessEvent(20, "TPU_Process"),
      CreateThreadEvent(20, 1, "XLA Modules"),
      CreateCompleteEvent(20, 1, "Module_A", /*ts=*/100.0, /*dur=*/50.0,
                          /*event_id=*/1),
  };
  const std::vector<TraceEvent> flow_events = {
      CreateFlowEvent(Phase::kFlowStart, 101, 10, 1, "flow1", 100.0),
      CreateFlowEvent(Phase::kFlowEnd, 102, 20, 1, "flow1", 120.0),
  };

  const FlameChartTimelineData& mpmd_data =
      Process(flame_events, /*mpmd=*/true, flow_events);
  EXPECT_THAT(GetGroupNames(mpmd_data),
              ElementsAre("TPU_Process", "XLA Modules"));
  EXPECT_THAT(mpmd_data.flow_lines, IsEmpty());

  const FlameChartTimelineData& std_data =
      Process(flame_events, /*mpmd=*/false, flow_events);
  EXPECT_THAT(
      GetGroupNames(std_data),
      ElementsAre("Host_Process", "Host_Thread", "TPU_Process", "XLA Modules"));
  EXPECT_THAT(std_data.flow_lines, ElementsAre(FlowLineIs(100.0, 120.0)));
}

// --- Metadata Handling Tests ---

TEST_F(DataProviderTest, MetadataSortIndexFloatingPointString) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Proc1"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0,
                                   "10.0"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "Thread10"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 10,
                                   "20.0"),
      CreateMetadataEvent(std::string(kThreadName), 1, 20, "Thread20"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 20, "8.9"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 10, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 20, .name = "E2", .ts = 2.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Proc2"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 2, 0, "5.5"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E3", .ts = 3.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(5));
  // Proc2 (sort index 5.5 -> 5) precedes Proc1 (sort index 10.0 -> 10)
  EXPECT_EQ(data.groups[0].name, "Proc2");
  EXPECT_EQ(data.groups[2].name, "Proc1");
  // Inside Proc1: Thread20 (sort index 8.9 -> 8) precedes Thread10 (sort
  // index 20.0 -> 20)
  EXPECT_EQ(data.groups[3].name, "Thread20");
  EXPECT_EQ(data.groups[4].name, "Thread10");
}

TEST_F(DataProviderTest, MetadataSortIndexInvalidStringIgnored) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Zebra Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0,
                                   "not_a_number"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "Zebra Thread"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 10,
                                   "invalid_val"),
      CreateMetadataEvent(std::string(kThreadName), 1, 20, "Apple Thread"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 1, 20, "xyz"),
      {.ph = Phase::kComplete, .pid = 1, .tid = 10, .name = "E1", .ts = 1.0},
      {.ph = Phase::kComplete, .pid = 1, .tid = 20, .name = "E2", .ts = 2.0},

      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Apple Process"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 2, 0, "abc"),
      CreateMetadataEvent(std::string(kThreadName), 2, 1, "Thread1"),
      {.ph = Phase::kComplete, .pid = 2, .tid = 1, .name = "E3", .ts = 3.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(5));
  // Invalid sort indices ignored -> Process fallback to alphabetical: Apple
  // Process before Zebra Process
  EXPECT_EQ(data.groups[0].name, "Apple Process");
  EXPECT_EQ(data.groups[2].name, "Zebra Process");
  // Inside Zebra Process -> Thread fallback to alphabetical: Apple Thread
  // before Zebra Thread
  EXPECT_EQ(data.groups[3].name, "Apple Thread");
  EXPECT_EQ(data.groups[4].name, "Zebra Thread");
}

TEST_F(DataProviderTest, ProcessCompleteEvents) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event 1",
                                           .ts = 1000.0,
                                           .dur = 200.0,
                                           .id = "",
                                           .args = {}},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 102,
                                           .name = "Event 2",
                                           .ts = 1100.0,
                                           .dur = 300.0,
                                           .id = "",
                                           .args = {}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(3));

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].start_level, 0);
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_101");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[1].nesting_level, 2);
  EXPECT_EQ(data.groups[2].name, "Thread_102");
  EXPECT_EQ(data.groups[2].start_level, 1);
  EXPECT_EQ(data.groups[2].nesting_level, 2);

  EXPECT_THAT(data.entry_start_times, ElementsAre(1000.0, 1100.0));
  EXPECT_THAT(data.entry_total_times, ElementsAre(200.0, 300.0));
  EXPECT_THAT(data.entry_self_times, ElementsAre(200.0, 300.0));
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1));
  EXPECT_THAT(GetEntryNames(data), ElementsAre("Event 1", "Event 2"));

  ASSERT_THAT(data.level_offsets, ElementsAre(0, 1, 2));
  EXPECT_THAT(data.level_event_indices, ElementsAre(0, 1));

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 1400.0);
}

TEST_F(DataProviderTest, ProcessNestedCompleteEvents) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event A",
                                           .ts = 100.0,
                                           .dur = 100.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event B",
                                           .ts = 110.0,
                                           .dur = 50.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event C",
                                           .ts = 120.0,
                                           .dur = 20.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].start_level, 0);
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_101");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[1].nesting_level, 2);

  EXPECT_THAT(data.entry_start_times, ElementsAre(100.0, 110.0, 120.0));
  EXPECT_THAT(data.entry_total_times, ElementsAre(100.0, 50.0, 20.0));
  EXPECT_THAT(data.entry_self_times, ElementsAre(50.0, 30.0, 20.0));
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1, 2));
  EXPECT_THAT(GetEntryNames(data),
              ElementsAre("Event A", "Event B", "Event C"));

  ASSERT_THAT(data.level_offsets, ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(data.level_event_indices, ElementsAre(0, 1, 2));

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 100.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 200.0);
}

TEST_F(DataProviderTest, ProcessOverlappingNonNestedEvents) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event A",
                                           .ts = 100.0,
                                           .dur = 50.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event B",
                                           .ts = 120.0,
                                           .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));
  EXPECT_EQ(data.groups[1].name, "Thread_101");

  EXPECT_THAT(data.entry_start_times, ElementsAre(100.0, 120.0));
  EXPECT_THAT(data.entry_total_times, ElementsAre(50.0, 50.0));
  EXPECT_THAT(data.entry_self_times, ElementsAre(50.0, 50.0));
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1));
}

TEST_F(DataProviderTest, ProcessNonOverlappingCompleteEventsSameThread) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event A",
                                           .ts = 100.0,
                                           .dur = 50.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event B",
                                           .ts = 160.0,
                                           .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));  // Process and Thread

  EXPECT_EQ(data.groups[1].name, "Thread_101");
  EXPECT_EQ(data.groups[1].start_level, 0);

  EXPECT_THAT(data.entry_start_times, ElementsAre(100.0, 160.0));
  EXPECT_THAT(data.entry_total_times, ElementsAre(50.0, 50.0));
  // Both should be on level 0 (row reuse)
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 0));
  EXPECT_THAT(GetEntryNames(data), ElementsAre("Event A", "Event B"));
}

TEST_F(DataProviderTest, PopulateThreadTrackWithPackedLayoutSorting) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "AsyncEvent",
                                           .ts = 150.0,
                                           .dur = 50.0,
                                           .is_async = true},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "AsyncEvent",
                                           .ts = 100.0,
                                           .dur = 50.0,
                                           .is_async = true}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Verify they are sorted by timestamp and packed onto the same row.
  EXPECT_THAT(data.entry_start_times, ElementsAre(100.0, 150.0));
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 0));
}

TEST_F(DataProviderTest, TimeRangeCoversDuration) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event 1",
                                           .ts = 100.0,
                                           .dur = 100.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Event 2",
                                           .ts = 150.0,
                                           .dur = 10.0}};
  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 100.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 200.0);
}

TEST_F(DataProviderTest, ProcessMixedEvents) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Main_Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Worker Thread"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 5000.0,
       .dur = 1000.0,
       .id = "",
       .args = {}},
      // No metadata for tid 102, uses default "Thread_102".
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 5500.0,
       .dur = 1500.0,
       .id = "",
       .args = {}},
      // No metadata for pid 2, uses default "Process_2".
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task C",
       .ts = 6000.0,
       .dur = 500.0,
       .id = "",
       .args = {}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(5));

  EXPECT_EQ(data.groups[0].name, "Main_Process");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Worker Thread");
  EXPECT_EQ(data.groups[1].nesting_level, 2);
  EXPECT_EQ(data.groups[2].name, "Thread_102");
  EXPECT_EQ(data.groups[2].nesting_level, 2);
  EXPECT_EQ(data.groups[3].name, "Process_2");
  EXPECT_EQ(data.groups[3].nesting_level, 1);
  EXPECT_EQ(data.groups[4].name, "Thread_201");
  EXPECT_EQ(data.groups[4].nesting_level, 2);

  EXPECT_THAT(data.entry_start_times, ElementsAre(5000.0, 5500.0, 6000.0));
  EXPECT_THAT(data.entry_total_times, ElementsAre(1000.0, 1500.0, 500.0));
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1, 2));
  EXPECT_THAT(GetEntryNames(data), ElementsAre("Task A", "Task B", "Task C"));

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 5000.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 7000.0);
}

TEST_F(DataProviderTest, ProcessMultipleProcesses) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread_A1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Event A1",
       .ts = 1000.0,
       .dur = 100.0,
       .id = "",
       .args = {}},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_B"),
      CreateMetadataEvent(std::string(kThreadName), 2, 201, "Thread_B1"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Event B1",
       .ts = 1200.0,
       .dur = 100.0,
       .id = "",
       .args = {}},
      CreateMetadataEvent(std::string(kThreadName), 1, 102, "Thread_A2"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "Event A2",
       .ts = 1100.0,
       .dur = 100.0,
       .id = "",
       .args = {}},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(5));

  // Process A
  EXPECT_EQ(data.groups[0].name, "Process_A");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_A1");
  EXPECT_EQ(data.groups[1].nesting_level, 2);
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[2].name, "Thread_A2");
  EXPECT_EQ(data.groups[2].nesting_level, 2);
  EXPECT_EQ(data.groups[2].start_level, 1);

  // Process B
  EXPECT_EQ(data.groups[3].name, "Process_B");
  EXPECT_EQ(data.groups[3].nesting_level, 1);
  EXPECT_EQ(data.groups[4].name, "Thread_B1");
  EXPECT_EQ(data.groups[4].nesting_level, 2);
  EXPECT_EQ(data.groups[4].start_level, 2);

  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1, 2));
  EXPECT_THAT(data.entry_start_times, ElementsAre(1000.0, 1100.0, 1200.0));
}

TEST_F(DataProviderTest, ProcessSingleCounterEvent) {
  const std::vector<CounterEvent> events = {
      CreateCounterEvent(1, "Counter A", {10.0, 20.0, 30.0}, {1.0, 5.0, 2.0})};

  data_provider_.ProcessTraceEvents({{}, events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(2));  // Process group + Counter group

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[0].level_count, 1);
  EXPECT_TRUE(data.groups[0].has_children);
  EXPECT_THAT(data.groups[0].child_indices, ElementsAre(1));

  EXPECT_EQ(data.groups[1].name, "Counter A");
  EXPECT_EQ(data.groups[1].type, Group::Type::kCounter);
  EXPECT_EQ(data.groups[1].nesting_level, 2);
  EXPECT_TRUE(data.groups[1].expanded);
  EXPECT_EQ(data.groups[1].parent_index, 0);

  ASSERT_TRUE(data.counter_data_by_group_index.count(1));

  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_THAT(counter_data.timestamps, ElementsAre(10.0, 20.0, 30.0));
  EXPECT_THAT(counter_data.values, ElementsAre(1.0, 5.0, 2.0));
  EXPECT_DOUBLE_EQ(counter_data.min_value, 1.0);
  EXPECT_DOUBLE_EQ(counter_data.max_value, 5.0);

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 30.0);
}

TEST_F(DataProviderTest, ProcessCounterEventWithNegativeValues) {
  const std::vector<CounterEvent> events = {CreateCounterEvent(
      1, "Counter A", {10.0, 20.0, 30.0}, {-1.0, -5.0, -2.0})};

  data_provider_.ProcessTraceEvents({{}, events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_TRUE(data.counter_data_by_group_index.count(1));
  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_DOUBLE_EQ(counter_data.min_value, -5.0);
  EXPECT_DOUBLE_EQ(counter_data.max_value, -1.0);
}

TEST_F(DataProviderTest, ProcessCounterEventWithSingleValue) {
  const std::vector<CounterEvent> events = {
      CreateCounterEvent(1, "Counter A", {10.0}, {42.0})};

  data_provider_.ProcessTraceEvents({{}, events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_TRUE(data.counter_data_by_group_index.count(1));
  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_DOUBLE_EQ(counter_data.min_value, 42.0);
  EXPECT_DOUBLE_EQ(counter_data.max_value, 42.0);
}

TEST_F(DataProviderTest, ProcessCounterEventPropagatesUnit) {
  CounterEvent event = CreateCounterEvent(1, "Counter A", {10.0}, {0.75});
  event.unit = CounterUnit::kFraction;

  data_provider_.ProcessTraceEvents({{}, {event}}, timeline_);

  EXPECT_THAT(
      timeline_.timeline_data().counter_data_by_group_index,
      Contains(Pair(1, Field(&CounterData::unit, CounterUnit::kFraction))));
}

TEST_F(DataProviderTest, ProcessCounterEventWithEmptyValues) {
  const std::vector<CounterEvent> events = {
      CreateCounterEvent(1, "Counter A", {}, {})};

  data_provider_.ProcessTraceEvents({{}, events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.counter_data_by_group_index.size(), 1);
  ASSERT_TRUE(data.counter_data_by_group_index.count(1));
  const CounterData& counter_data = data.counter_data_by_group_index.at(1);
  EXPECT_TRUE(counter_data.timestamps.empty());
  EXPECT_TRUE(counter_data.values.empty());
}

TEST_F(DataProviderTest, ProcessMultipleCounterEventsSorted) {
  CounterEvent event1 =
      CreateCounterEvent(1, "Counter A", {100.0, 110.0}, {10.0, 11.0});

  CounterEvent event2 =
      CreateCounterEvent(1, "Counter A", {50.0, 60.0}, {5.0, 6.0});

  data_provider_.ProcessTraceEvents({{{.ph = Phase::kComplete,
                                       .pid = 1,
                                       .tid = 1,
                                       .name = "Complete Event",
                                       .ts = 0.0,
                                       .dur = 10.0}},
                                     {event1, event2}},
                                    timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_TRUE(data.counter_data_by_group_index.count(1));

  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_THAT(counter_data.timestamps, ElementsAre(50.0, 60.0, 100.0, 110.0));
  EXPECT_THAT(counter_data.values, ElementsAre(5.0, 6.0, 10.0, 11.0));
}

TEST_F(DataProviderTest, ProcessCounterEventAndCompleteEvent) {
  CounterEvent counter_event =
      CreateCounterEvent(1, "Counter A", {10.0, 20.0, 30.0}, {1.0, 5.0, 2.0});

  data_provider_.ProcessTraceEvents({{{.ph = Phase::kComplete,
                                       .pid = 1,
                                       .tid = 1,
                                       .name = "Complete Event",
                                       .ts = 0.0,
                                       .dur = 10.0}},
                                     {counter_event}},
                                    timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups,
              SizeIs(3));  // Process group + Thread group + Counter group

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].nesting_level, 1);

  EXPECT_EQ(data.groups[1].name, "Counter A");
  EXPECT_EQ(data.groups[1].type, Group::Type::kCounter);
  EXPECT_EQ(data.groups[1].nesting_level, 2);

  EXPECT_EQ(data.groups[2].name, "Thread_1");
  EXPECT_EQ(data.groups[2].nesting_level, 2);

  ASSERT_TRUE(data.counter_data_by_group_index.count(1));

  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_THAT(counter_data.timestamps, ElementsAre(10.0, 20.0, 30.0));
  EXPECT_THAT(counter_data.values, ElementsAre(1.0, 5.0, 2.0));
  EXPECT_DOUBLE_EQ(counter_data.min_value, 1.0);
  EXPECT_DOUBLE_EQ(counter_data.max_value, 5.0);

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 0.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 30.0);
}

TEST_F(DataProviderTest, ProcessCounterEventAndCompleteEventInDifferentPid) {
  CounterEvent counter_event =
      CreateCounterEvent(1, "Counter A", {10.0, 20.0, 30.0}, {1.0, 5.0, 2.0});

  data_provider_.ProcessTraceEvents({{{.ph = Phase::kComplete,
                                       .pid = 2,
                                       .tid = 1,
                                       .name = "Complete Event",
                                       .ts = 0.0,
                                       .dur = 10.0}},
                                     {counter_event}},
                                    timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups,
              SizeIs(4));  // Process 1, Counter A, Process 2, Thread 1

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[0].nesting_level, 1);

  EXPECT_EQ(data.groups[1].name, "Counter A");
  EXPECT_EQ(data.groups[1].type, Group::Type::kCounter);
  EXPECT_EQ(data.groups[1].nesting_level, 2);

  EXPECT_EQ(data.groups[2].name, "Process_2");
  EXPECT_EQ(data.groups[2].nesting_level, 1);

  EXPECT_EQ(data.groups[3].name, "Thread_1");
  EXPECT_EQ(data.groups[3].nesting_level, 2);

  ASSERT_TRUE(data.counter_data_by_group_index.count(1));
}

TEST_F(DataProviderTest, CounterTrackIncrementsLevel) {
  // Process 1: Thread 1 (1 level), Counter A
  // Process 2: Thread 2
  TraceEvent t1_event{.ph = Phase::kComplete,
                      .pid = 1,
                      .tid = 1,
                      .name = "Thread1Event",
                      .ts = 0.0,
                      .dur = 10.0};

  CounterEvent counter_event = CreateCounterEvent(1, "CounterA", {0.0}, {0.0});

  TraceEvent t2_event{.ph = Phase::kComplete,
                      .pid = 2,
                      .tid = 2,
                      .name = "Thread2Event",
                      .ts = 0.0,
                      .dur = 10.0};

  data_provider_.ProcessTraceEvents({{t1_event, t2_event}, {counter_event}},
                                    timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Expected Groups:
  // 0: Process 1
  // 1: Thread 1 (pid 1, tid 1). start_level = 0.
  // 2: CounterA (pid 1). start_level = 1.
  // 3: Process 2
  // 4: Thread 2 (pid 2, tid 2). start_level = 2 (IF incremented) OR 1 (IF
  // NOT).

  ASSERT_THAT(data.groups, SizeIs(5));

  EXPECT_EQ(data.groups[0].level_count, 2);
  EXPECT_TRUE(data.groups[0].has_children);
  EXPECT_THAT(data.groups[0].child_indices, ElementsAre(1, 2));

  EXPECT_EQ(data.groups[1].name, "CounterA");
  EXPECT_EQ(data.groups[1].start_level, 0);
  EXPECT_EQ(data.groups[1].parent_index, 0);

  EXPECT_EQ(data.groups[2].name, "Thread_1");
  EXPECT_EQ(data.groups[2].start_level, 1);
  EXPECT_EQ(data.groups[2].parent_index, 0);

  EXPECT_EQ(data.groups[3].level_count, 1);
  EXPECT_TRUE(data.groups[3].has_children);
  EXPECT_THAT(data.groups[3].child_indices, ElementsAre(4));

  EXPECT_EQ(data.groups[4].name, "Thread_2");
  EXPECT_EQ(data.groups[4].start_level, 2);
  EXPECT_EQ(data.groups[4].parent_index, 3);
}

TEST_F(DataProviderTest, ProcessCounterEventReservesCapacityCorrectly) {
  // Use a number that is likely to cause capacity mismatch if not reserved.
  // 100 elements.
  // Without reserve: 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128. Capacity = 128.
  // With reserve(100): Capacity = 100 (typically).
  const int kNumEntries = 100;
  std::vector<double> timestamps;
  std::vector<double> values;
  timestamps.reserve(kNumEntries);
  values.reserve(kNumEntries);
  for (int i = 0; i < kNumEntries; ++i) {
    timestamps.push_back(static_cast<double>(i));
    values.push_back(static_cast<double>(i));
  }
  CounterEvent counter_event = CreateCounterEvent(
      1, "Counter A", std::move(timestamps), std::move(values));

  const std::vector<CounterEvent> events = {counter_event};

  data_provider_.ProcessTraceEvents({{}, events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Group 0 is process, Group 1 is counter.
  ASSERT_TRUE(data.counter_data_by_group_index.count(1));

  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_THAT(counter_data.timestamps, SizeIs(kNumEntries));

  // Verify that reserve was called with the correct size. With size-returning
  // new, capacity may round up to the TCMalloc size class.
  EXPECT_GE(counter_data.timestamps.capacity(), kNumEntries);
  EXPECT_LE(counter_data.timestamps.capacity(),
            tcmalloc::MallocExtension::GetEstimatedAllocatedSize(
                kNumEntries * sizeof(double)) /
                sizeof(double));
  EXPECT_GE(counter_data.values.capacity(), kNumEntries);
  EXPECT_LE(counter_data.values.capacity(),
            tcmalloc::MallocExtension::GetEstimatedAllocatedSize(
                kNumEntries * sizeof(double)) /
                sizeof(double));
}

TEST_F(DataProviderTest, ProcessesSortedBySortIndex) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "2"}}},
      // Add a complete event for Process 1
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Event 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_2"),
      {.ph = Phase::kMetadata,
       .pid = 2,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "1"}}},
      // Add a complete event for Process 2
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Event 2",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "Process_3"),
      // Process 3 has no sort index, defaults to pid (3)
      // Add a complete event for Process 3
      {.ph = Phase::kComplete,
       .pid = 3,
       .tid = 301,
       .name = "Event 3",
       .ts = 0.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 3 processes, each having 1 thread track -> 6 groups total.
  ASSERT_THAT(data.groups, SizeIs(6));

  // Expected order: Process 3 (unindexed default 0), Process 2 (index 1),
  // Process 1 (index 2)
  // Groups for Process 3 are at indices 0 (process) and 1 (thread)
  // Groups for Process 2 are at indices 2 (process) and 3 (thread)
  // Groups for Process 1 are at indices 4 (process) and 5 (thread)
  EXPECT_EQ(data.groups[0].name, "Process_3");
  EXPECT_EQ(data.groups[2].name, "Process_2");
  EXPECT_EQ(data.groups[4].name, "Process_1");
}

TEST_F(DataProviderTest, ProcessesSortedBySortIndexStable) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "1"}}},
      // Add a complete event for Process 1
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Event 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_2"),
      {.ph = Phase::kMetadata,
       .pid = 2,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "1"}}},
      // Add a complete event for Process 2
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Event 2",
       .ts = 0.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 2 processes, each having 1 thread track -> 4 groups total.
  ASSERT_THAT(data.groups, SizeIs(4));

  // Stable sort: Process 1 (pid 1) comes before Process 2 (pid 2) as they have
  // same sort index.
  // Groups for Process 1 are at indices 0 (process) and 1 (thread)
  // Groups for Process 2 are at indices 2 (process) and 3 (thread)
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[2].name, "Process_2");
}

TEST_F(DataProviderTest, ProcessesSortedByAsyncPriority) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Host Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          std::string(kAsyncXlaOps)),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Async 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "Device DMA"),
      {.ph = Phase::kComplete,
       .pid = 3,
       .tid = 301,
       .name = "DMA 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 4, 0, "Device Process"),
      {.ph = Phase::kMetadata,
       .pid = 4,
       .tid = 0,
       .name = std::string(kProcessSortIndex),
       .ts = 0.0,
       .dur = 0.0,
       .args = {{std::string(kSortIndex), "0"}}},
      {.ph = Phase::kComplete,
       .pid = 4,
       .tid = 401,
       .name = "Task 2",
       .ts = 0.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 4 processes -> 8 groups (process + thread each)
  ASSERT_THAT(data.groups, SizeIs(8));

  // Expected order:
  // 1. Async XLA Ops (priority 2)
  // 2. Device DMA (priority 1)
  // 3. Device Process (priority 0, but sort_index 0)
  // 4. Host Process (priority 0, fallback pid 1)

  EXPECT_EQ(data.groups[0].name, kAsyncXlaOps);
  EXPECT_EQ(data.groups[2].name, "Device DMA");
  EXPECT_EQ(data.groups[4].name, "Device Process");
  EXPECT_EQ(data.groups[6].name, "Host Process");
}

TEST_F(DataProviderTest, ProcessesSortedByAsyncThreadPriority) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Host Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Async Host"),
      CreateMetadataEvent(std::string(kThreadName), 2, 201,
                          std::string(kAsyncXlaOps)),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Async 1",
       .ts = 0.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 2 processes -> 4 groups
  ASSERT_THAT(data.groups, SizeIs(4));

  // Expected order:
  // 1. Async Host (priority 2 because of thread name)
  // 2. Host Process (priority 0)
  EXPECT_EQ(data.groups[0].name, "Async Host");
  EXPECT_EQ(data.groups[2].name, "Host Process");
}

TEST_F(DataProviderTest, AsyncProcessesGroupedByName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Generic Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 0,
       .name = "async-copy-1",
       .ts = 10.0,
       .dur = 10.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 0,
       .name = "async-copy-2",
       .ts = 20.0,
       .dur = 10.0,
       .is_async = true},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 1 process + 2 named tracks = 3 groups
  ASSERT_THAT(data.groups, SizeIs(3));

  EXPECT_EQ(data.groups[0].name, "Generic Process");
  EXPECT_EQ(data.groups[1].name, "async-copy-1");
  EXPECT_EQ(data.groups[2].name, "async-copy-2");
}

TEST_F(DataProviderTest, AsyncProcessesMixedGrouping) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Mixed Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "async-op",
       .ts = 10.0,
       .dur = 10.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "sync-op",
       .ts = 30.0,
       .dur = 10.0,
       .is_async = false},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // 1 process header + 1 thread track + 1 async track = 3 groups
  ASSERT_THAT(data.groups, SizeIs(3));

  EXPECT_EQ(data.groups[0].name, "Mixed Process");
  EXPECT_EQ(data.groups[1].name, "Thread_55");
  EXPECT_EQ(data.groups[2].name, "async-op");
}

TEST_F(DataProviderTest, AsyncProcessesConcurrentPacking) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Packed Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "async-op",
       .ts = 10.0,
       .dur = 20.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 55,
       .name = "async-op",
       .ts = 15.0,
       .dur = 10.0,
       .is_async = true},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(2));

  EXPECT_EQ(data.groups[0].name, "Packed Process");
  EXPECT_EQ(data.groups[1].name, "async-op");

  ASSERT_THAT(data.entry_start_times, SizeIs(2));

  int start_level = data.groups[1].start_level;
  EXPECT_EQ(data.entry_levels[0], start_level);
  EXPECT_EQ(data.entry_levels[1], start_level + 1);
}

TEST_F(DataProviderTest, ProcessesSortedWithMalformedAndMissingSortIndex) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      // Process 1 has malformed sort index, fallback to pid 1.
      {.ph = Phase::kMetadata,
       .pid = 1,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "invalid"}}},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Event 1",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_2"),
      // Process 2 has sort index 0.
      {.ph = Phase::kMetadata,
       .pid = 2,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {{"sort_index", "0"}}},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Event 2",
       .ts = 0.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "Process_3"),
      // Process 3 has process_sort_index event but missing sort_index arg,
      // fallback to pid 3.
      {.ph = Phase::kMetadata,
       .pid = 3,
       .tid = 0,
       .name = "process_sort_index",
       .ts = 0.0,
       .dur = 0.0,
       .args = {}},
      {.ph = Phase::kComplete,
       .pid = 3,
       .tid = 301,
       .name = "Event 3",
       .ts = 0.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(6));

  // Missing and malformed sort indices default to 0.
  // All three have sort_index = 0; sort alphabetically: Process_1, Process_2,
  // Process_3.
  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[2].name, "Process_2");
  EXPECT_EQ(data.groups[4].name, "Process_3");
}

TEST_F(DataProviderTest, MpmdPipelineViewEnabledPropagated) {
  ParsedTraceEvents events;
  events.mpmd_pipeline_view = true;
  // Add a dummy event to prevent early return
  events.flame_events.push_back({.ph = Phase::kComplete,
                                 .pid = 1,
                                 .tid = 1,
                                 .name = "Event",
                                 .ts = 0.0,
                                 .dur = 10.0});

  data_provider_.ProcessTraceEvents(events, timeline_);

  EXPECT_TRUE(timeline_.mpmd_pipeline_view_enabled());

  events.mpmd_pipeline_view = false;
  // Clear timeline data to process again (or just process again as it
  // overwrites)
  data_provider_.ProcessTraceEvents(events, timeline_);
  EXPECT_FALSE(timeline_.mpmd_pipeline_view_enabled());
}

TEST_F(DataProviderTest, TimeAxisUnitPropagated) {
  ParsedTraceEvents events;
  events.time_axis_unit = TimeAxisUnit::kUnitless;
  // Add a dummy event to prevent early return.
  events.flame_events.push_back({.ph = Phase::kComplete,
                                 .pid = 1,
                                 .tid = 1,
                                 .name = "Event",
                                 .ts = 0.0,
                                 .dur = 1.0});

  data_provider_.ProcessTraceEvents(events, timeline_);
  EXPECT_EQ(timeline_.time_axis_unit(), TimeAxisUnit::kUnitless);

  // Loading a regular (time-based) trace afterwards resets the unit.
  events.time_axis_unit = TimeAxisUnit::kTime;
  data_provider_.ProcessTraceEvents(events, timeline_);
  EXPECT_EQ(timeline_.time_axis_unit(), TimeAxisUnit::kTime);
}

TEST_F(DataProviderTest, ProcessTraceEventsWithFullTimespan) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // full_timespan is in milliseconds. 0.1ms = 100us.
  parsed_events.full_timespan = std::make_pair(0.0, 0.1);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  // visible_range and fetched_data_time_range should be set to the event's
  // timespan (10.0 to 20.0).
  // Add this sanity check to make sure nothing is broken.
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 20.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().end(), 20.0);

  EXPECT_DOUBLE_EQ(timeline_.data_time_range().start(), 0.0);
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().end(), 100.0);
}

TEST_F(DataProviderTest, ProcessTraceEventsWithoutFullTimespan) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // full_timespan is not set

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  // visible_range and fetched_data_time_range should be set to the event's
  // timespan (10.0 to 20.0).
  // Add this sanity check to make sure the code before data_time_range
  // calculation is correct.
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 20.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().end(), 20.0);

  // data_time_range should fallback to fetched_data_time_range (10.0 to 20.0)
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.data_time_range().end(), 20.0);
}

TEST_F(DataProviderTest, ProcessTraceEventsWithVisibleRangeFromUrl) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // Initial visible range in milliseconds. 0.015ms = 15us. 0.018ms = 18us.
  parsed_events.visible_range_from_url = std::make_pair(0.015, 0.018);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 15.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 18.0);

  // fetched_data_time_range should still be the event's timespan (10.0 to 20.0)
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().start(), 10.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().end(), 20.0);
}

TEST_F(DataProviderTest,
       ProcessTraceEventsDoesNotOverwriteVisibleRangeFromUrl) {
  // Set a non-zero visible range in advance, simulating a user-modified
  // viewport.
  timeline_.SetVisibleRange({5.0, 8.0});

  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  parsed_events.visible_range_from_url =
      std::make_pair(0.015, 0.018);  // 15us, 18us

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  // visible_range should stay as what was preset, NOT overwritten by URL.
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 5.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 8.0);
}

TEST_F(
    DataProviderTest,
    ProcessTraceEventsWithVisibleRangeFromUrlLargeRangeClampedToFullTimespan) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // full_timespan in milliseconds (0.005 ms to 0.050 ms -> 5.0 us to 50.0 us).
  parsed_events.full_timespan = std::make_pair(0.005, 0.050);
  // Extremely large URL range: ±1e79 ms.
  parsed_events.visible_range_from_url = std::make_pair(-1e79, 1e79);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  EXPECT_EQ(timeline_.visible_range(), timeline_.data_time_range());
  EXPECT_EQ(timeline_.visible_range_target(), timeline_.data_time_range());
  EXPECT_EQ(timeline_.visible_range(), TimeRange(5.0, 50.0));
}

TEST_F(DataProviderTest,
       ProcessTraceEventsWithVisibleRangeFromUrlInsideBoundsKeptVerbatim) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // Initial visible range in milliseconds inside [10.0 us, 20.0 us].
  // 0.012 ms = 12.0 us, 0.018 ms = 18.0 us.
  parsed_events.visible_range_from_url = std::make_pair(0.012, 0.018);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  EXPECT_EQ(timeline_.visible_range(), TimeRange(12.0, 18.0));
  EXPECT_EQ(timeline_.visible_range_target(), TimeRange(12.0, 18.0));
}

TEST_F(DataProviderTest,
       ProcessTraceEventsWithVisibleRangeFromUrlInvertedOrderNormalized) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // URL range provided with inverted order (start > end).
  // 0.018 ms = 18.0 us, 0.012 ms = 12.0 us.
  parsed_events.visible_range_from_url = std::make_pair(0.018, 0.012);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  EXPECT_EQ(timeline_.visible_range(), TimeRange(12.0, 18.0));
  EXPECT_EQ(timeline_.visible_range_target(), TimeRange(12.0, 18.0));
}

TEST_F(DataProviderTest,
       ProcessTraceEventsWithVisibleRangeFromUrlClampedToFetchedBounds) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 1,
                                           .name = "Event 1",
                                           .ts = 10.0,
                                           .dur = 10.0}};
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  // full_timespan is std::nullopt.
  // URL range exceeds fetched bounds [10.0 us, 20.0 us]: e.g., ±1e79 ms.
  parsed_events.visible_range_from_url = std::make_pair(-1e79, 1e79);

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  EXPECT_EQ(timeline_.visible_range(), timeline_.fetched_data_time_range());
  EXPECT_EQ(timeline_.visible_range_target(),
            timeline_.fetched_data_time_range());
  EXPECT_EQ(timeline_.visible_range(), TimeRange(10.0, 20.0));
}

TEST_F(DataProviderTest,
       ProcessMultipleCounterEventsReservesCapacityCorrectly) {
  // Use sizes that trigger reallocation if not reserved upfront.
  // 64 is a common power of 2. Adding 1 more should trigger growth if capacity
  // is exactly 64.
  const int kNumEntries1 = 64;
  const int kNumEntries2 = 1;
  const int kTotalEntries = kNumEntries1 + kNumEntries2;

  std::vector<double> timestamps1(kNumEntries1, 0.0);
  std::vector<double> values1(kNumEntries1, 0.0);
  CounterEvent event1 = CreateCounterEvent(
      1, "Counter A", std::move(timestamps1), std::move(values1));

  std::vector<double> timestamps2(kNumEntries2, 0.0);
  std::vector<double> values2(kNumEntries2, 0.0);
  CounterEvent event2 = CreateCounterEvent(
      1, "Counter A", std::move(timestamps2), std::move(values2));

  // The events will be sorted by first timestamp. Since all are 0.0,
  // relative order is preserved or arbitrary. Both have same name/pid so
  // they end up in same track.

  data_provider_.ProcessTraceEvents({{}, {event1, event2}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_TRUE(data.counter_data_by_group_index.count(1));
  const CounterData& counter_data = data.counter_data_by_group_index.at(1);

  EXPECT_THAT(counter_data.timestamps, SizeIs(kTotalEntries));

  // If reserve(65) is called, capacity should be at least 65, bounded by
  // the TCMalloc size class.
  EXPECT_GE(counter_data.timestamps.capacity(), kTotalEntries);
  EXPECT_LE(counter_data.timestamps.capacity(),
            tcmalloc::MallocExtension::GetEstimatedAllocatedSize(
                kTotalEntries * sizeof(double)) /
                sizeof(double));
  EXPECT_GE(counter_data.values.capacity(), kTotalEntries);
  EXPECT_LE(counter_data.values.capacity(),
            tcmalloc::MallocExtension::GetEstimatedAllocatedSize(
                kTotalEntries * sizeof(double)) /
                sizeof(double));
}

TEST_F(DataProviderTest, ProcessFlowEvents) {
  const std::vector<TraceEvent> all_events = {
      // Process 1, Thread 101
      {.ph = Phase::kComplete,
       .event_id = 10,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kFlowStart,
       .event_id = 1,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 120.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Process 1, Thread 102
      {.ph = Phase::kComplete,
       .event_id = 11,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 200.0,
       .dur = 50.0},
      {.ph = Phase::kFlowStart,
       .event_id = 2,
       .pid = 1,
       .tid = 102,
       .name = "flow1",
       .ts = 210.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .event_id = 3,
       .pid = 1,
       .tid = 102,
       .name = "flow1",
       .ts = 230.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Process 2, Thread 201
      {.ph = Phase::kComplete,
       .event_id = 12,
       .pid = 2,
       .tid = 201,
       .name = "Task C",
       .ts = 300.0,
       .dur = 100.0},
      {.ph = Phase::kFlowStart,
       .event_id = 4,
       .pid = 2,
       .tid = 201,
       .name = "flow2",
       .ts = 310.0,
       .id = "2",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .event_id = 5,
       .pid = 2,
       .tid = 201,
       .name = "flow2",
       .ts = 380.0,
       .id = "2",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flame_events;
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (event.ph == Phase::kComplete) {
      flame_events.push_back(event);
    }
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);

  FlameChartTimelineData* mutable_data =
      const_cast<FlameChartTimelineData*>(&timeline_.timeline_data());
  absl::c_sort(mutable_data->flow_lines,
               [](const FlowLine& a, const FlowLine& b) {
                 if (a.source_ts != b.source_ts) {
                   return a.source_ts < b.source_ts;
                 }
                 return a.target_ts < b.target_ts;
               });

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Check categories - list should be sorted.
  EXPECT_THAT(data_provider_.GetFlowCategories(),
              UnorderedElementsAre(
                  static_cast<int>(tsl::profiler::ContextType::kGeneric),
                  static_cast<int>(tsl::profiler::ContextType::kGpuLaunch)));

  // Check flow lines
  // Flow 1: 101 -> 102 (120->210), 102 -> 102 (210->230)
  // Flow 2: 201 -> 201 (310->380)
  ASSERT_THAT(data.flow_lines, SizeIs(3));

  // pid 1 tid 101 is level 0
  // pid 1 tid 102 is level 1
  // pid 2 tid 201 is level 2
  ImU32 flow1_color = kCyan80;
  ImU32 flow2_color = kRed80;
  // Flow 1, part 1
  EXPECT_EQ(data.flow_lines[0].source_ts, 120.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 210.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
  EXPECT_EQ(data.flow_lines[0].category,
            tsl::profiler::ContextType::kGpuLaunch);
  EXPECT_EQ(data.flow_lines[0].color, flow1_color);

  // Flow 1, part 2
  EXPECT_EQ(data.flow_lines[1].source_ts, 210.0);
  EXPECT_EQ(data.flow_lines[1].target_ts, 230.0);
  EXPECT_EQ(data.flow_lines[1].source_level, 1);
  EXPECT_EQ(data.flow_lines[1].target_level, 1);
  EXPECT_EQ(data.flow_lines[1].category,
            tsl::profiler::ContextType::kGpuLaunch);
  EXPECT_EQ(data.flow_lines[1].color, flow1_color);

  // Flow 2
  EXPECT_EQ(data.flow_lines[2].source_ts, 310.0);
  EXPECT_EQ(data.flow_lines[2].target_ts, 380.0);
  EXPECT_EQ(data.flow_lines[2].source_level, 2);
  EXPECT_EQ(data.flow_lines[2].target_level, 2);
  EXPECT_EQ(data.flow_lines[2].category, tsl::profiler::ContextType::kGeneric);
  EXPECT_EQ(data.flow_lines[2].color, flow2_color);

  // Check flow_lines_by_flow_id
  ASSERT_TRUE(data.flow_lines_by_flow_id.contains("1"));
  EXPECT_THAT(data.flow_lines_by_flow_id.at("1"), SizeIs(2));
  ASSERT_TRUE(data.flow_lines_by_flow_id.contains("2"));
  EXPECT_THAT(data.flow_lines_by_flow_id.at("2"), SizeIs(1));

  // Check flow_ids_by_event_id for flow events
  EXPECT_THAT(data.flow_ids_by_event_id.at(1), ElementsAre("1"));
  EXPECT_THAT(data.flow_ids_by_event_id.at(2), ElementsAre("1"));
  EXPECT_THAT(data.flow_ids_by_event_id.at(3), ElementsAre("1"));
  EXPECT_THAT(data.flow_ids_by_event_id.at(4), ElementsAre("2"));
  EXPECT_THAT(data.flow_ids_by_event_id.at(5), ElementsAre("2"));
}

TEST_F(DataProviderTest, FlowEventsAffectTimeRange) {
  const std::vector<TraceEvent> all_events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kFlowStart,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 50.0,
       .id = "1",
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 200.0,
       .id = "1",
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flame_events;
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (event.ph == Phase::kComplete) {
      flame_events.push_back(event);
    }
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), 50.0);
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), 200.0);
}

TEST_F(DataProviderTest, FlowEventFindLevelDefaultsToThreadStartLevel) {
  const std::vector<TraceEvent> all_events = {
      // Process 1, Thread 101
      {.ph = Phase::kComplete,
       .event_id = 10,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kFlowStart,
       .event_id = 1,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 120.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Process 1, Thread 102
      {.ph = Phase::kComplete,
       .event_id = 11,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 200.0,
       .dur = 50.0},
      // Flow end ts=180 doesn't fall in Task B
      {.ph = Phase::kFlowEnd,
       .event_id = 2,
       .pid = 1,
       .tid = 102,
       .name = "flow1",
       .ts = 180.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flame_events;
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (event.ph == Phase::kComplete) {
      flame_events.push_back(event);
    }
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  // p1/t101 is level 0, p1/t102 is level 1.
  // Flow start is at 120, falls in Task A, so source_level should be 0.
  // Flow end is at 180, doesn't fall in Task B (200-250), so target_level
  // should be thread 102's start_level, which is 1.
  EXPECT_EQ(data.flow_lines[0].source_ts, 120.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 180.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

TEST_F(DataProviderTest, FlowEventFindLevelDeepestLevel) {
  const std::vector<TraceEvent> all_events = {
      // Process 1, Thread 101
      // Task A contains Task B
      {.ph = Phase::kComplete,
       .event_id = 100,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .event_id = 101,
       .pid = 1,
       .tid = 101,
       .name = "Task B",
       .ts = 120.0,
       .dur = 50.0},
      // Flow starts in Task B
      {.ph = Phase::kFlowStart,
       .event_id = 200,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 130.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Flow ends in Task B
      {.ph = Phase::kFlowEnd,
       .event_id = 201,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 140.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flame_events;
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (event.ph == Phase::kComplete) {
      flame_events.push_back(event);
    }
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  // p1/t101 has 2 levels. Task A is level 0, Task B is level 1.
  // Flow starts at 130, falls in Task B, deepest level is 1.
  // Flow ends at 140, falls in Task B, deepest level is 1.
  EXPECT_EQ(data.flow_lines[0].source_ts, 130.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 140.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

TEST_F(DataProviderTest, FlowEventFindLevelMultipleEventsOnLevel) {
  const std::vector<TraceEvent> all_events = {
      // Process 1, Thread 101
      {.ph = Phase::kComplete,
       .event_id = 100,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .event_id = 101,
       .pid = 1,
       .tid = 101,
       .name = "Task B",
       .ts = 120.0,
       .dur = 10.0},
      {.ph = Phase::kComplete,
       .event_id = 102,
       .pid = 1,
       .tid = 101,
       .name = "Task C",
       .ts = 140.0,
       .dur = 10.0},
      // Flow starts in Task C
      {.ph = Phase::kFlowStart,
       .event_id = 200,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 145.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Flow ends in Task C
      {.ph = Phase::kFlowEnd,
       .event_id = 201,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 146.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flame_events;
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (event.ph == Phase::kComplete) {
      flame_events.push_back(event);
    }
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({flame_events, {}, flow_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  // p1/t101: Task A lvl 0, Task B lvl 1, Task C lvl 1.
  // Flow starts at 145, falls in Task C, deepest level is 1.
  EXPECT_EQ(data.flow_lines[0].source_ts, 145.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 146.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

TEST_F(DataProviderTest, CompleteEventWithIdIsHandledAsFlowEvent) {
  const std::vector<TraceEvent> flame_events = {
      // Process 1, Thread 101
      {.ph = Phase::kComplete,
       .event_id = 10,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      // Process 1, Thread 102
      {.ph = Phase::kComplete,
       .event_id = 11,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 200.0,
       .dur = 50.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
  };

  data_provider_.ProcessTraceEvents({flame_events, {}, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_ts, 100.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 200.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
  EXPECT_EQ(data.flow_lines[0].category,
            tsl::profiler::ContextType::kGpuLaunch);
  EXPECT_EQ(data.flow_lines[0].color, kCyan80);
  EXPECT_THAT(data_provider_.GetFlowCategories(),
              UnorderedElementsAre(
                  static_cast<int>(tsl::profiler::ContextType::kGpuLaunch)));
}

TEST_F(DataProviderTest, FlowEventWithSameIdAndEventId) {
  const std::vector<TraceEvent> all_events = {
      {.ph = Phase::kFlowStart,
       .event_id = 10,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 100.0,
       .id = "1",
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .event_id = 10,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 200.0,
       .id = "1",
       .has_flow_id = true},
  };
  std::vector<TraceEvent> flow_events;
  for (const TraceEvent& event : all_events) {
    if (!event.id.empty()) {
      flow_events.push_back(event);
    }
  }

  data_provider_.ProcessTraceEvents({{}, {}, flow_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(data.flow_ids_by_event_id.at(10), ElementsAre("1"));
}

TEST_F(DataProviderTest, ProcessTraceEventsPreservesVisibleRange) {
  // Initial load
  const std::vector<TraceEvent> events1 = {{.ph = Phase::kComplete,
                                            .pid = 1,
                                            .tid = 1,
                                            .name = "Event 1",
                                            .ts = 1000.0,
                                            .dur = 100.0}};
  data_provider_.ProcessTraceEvents({events1, {}}, timeline_);

  // Set visible range to something specific (simulating zoom).
  timeline_.SetVisibleRange({1020.0, 1050.0});
  TimeRange visible_before = timeline_.visible_range();

  // Incremental load (new events, but within or related to current view)
  const std::vector<TraceEvent> events2 = {{.ph = Phase::kComplete,
                                            .pid = 1,
                                            .tid = 1,
                                            .name = "Event 1",
                                            .ts = 1000.0,
                                            .dur = 100.0},
                                           {.ph = Phase::kComplete,
                                            .pid = 1,
                                            .tid = 1,
                                            .name = "Event 2",
                                            .ts = 1200.0,
                                            .dur = 100.0}};

  data_provider_.ProcessTraceEvents({events2, {}}, timeline_);

  // Verify visible range is preserved.
  EXPECT_DOUBLE_EQ(timeline_.visible_range().start(), visible_before.start());
  EXPECT_DOUBLE_EQ(timeline_.visible_range().end(), visible_before.end());

  // Verify fetched data range is updated.
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().start(), 1000.0);
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().end(), 1300.0);
}

TEST_F(DataProviderTest, FlowLineColoringWithTop5Categories) {
  std::vector<TraceEvent> flow_events;
  int flow_id_counter = 0;
  auto add_cat_flows = [&](tsl::profiler::ContextType cat, int count) {
    for (int i = 0; i < count; ++i) {
      std::string flow_id = absl::StrCat("f", ++flow_id_counter);
      flow_events.push_back({.ph = Phase::kFlowStart,
                             .pid = 1,
                             .tid = 1,
                             .ts = 1.0,
                             .id = flow_id,
                             .category = cat,
                             .has_flow_id = true});
      flow_events.push_back({.ph = Phase::kFlowEnd,
                             .pid = 1,
                             .tid = 1,
                             .ts = 2.0,
                             .id = flow_id,
                             .category = cat,
                             .has_flow_id = true});
    }
  };

  add_cat_flows(tsl::profiler::ContextType::kGeneric, 110);
  add_cat_flows(tsl::profiler::ContextType::kGpuLaunch, 100);
  add_cat_flows(tsl::profiler::ContextType::kTfExecutor, 90);
  add_cat_flows(tsl::profiler::ContextType::kPjRt, 80);
  add_cat_flows(tsl::profiler::ContextType::kTfrtTpuRuntime, 70);
  add_cat_flows(tsl::profiler::ContextType::kTpuEmbeddingEngine, 60);
  add_cat_flows(tsl::profiler::ContextType::kSharedBatchScheduler, 50);
  add_cat_flows(tsl::profiler::ContextType::kLegacy, 40);

  data_provider_.ProcessTraceEvents({{}, {}, flow_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  auto get_color = [&](tsl::profiler::ContextType cat) {
    for (const FlowLine& line : data.flow_lines) {
      if (line.category == cat) return line.color;
    }
    return static_cast<ImU32>(0);
  };

  EXPECT_EQ(get_color(tsl::profiler::ContextType::kGeneric), kRed80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kGpuLaunch), kCyan80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kTfExecutor), kOrange80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kPjRt), kPurple80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kTfrtTpuRuntime), kRed80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kTpuEmbeddingEngine),
            kYellow80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kSharedBatchScheduler),
            kPurple80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kLegacy), kPurple80);
}

TEST_F(DataProviderTest, FlowLineColoringWithTieBreaker) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread A"),
  };

  // Add 50 flow events for kTfExecutor and 50 for kGpuLaunch
  for (int i = 0; i < 50; ++i) {
    std::string id_executor = absl::StrCat("executor_", i);
    std::string id_gpu = absl::StrCat("gpu_", i);

    parsed_events.flow_events.push_back(
        {.ph = Phase::kFlowStart,
         .pid = 1,
         .tid = 101,
         .id = id_executor,
         .category = tsl::profiler::ContextType::kTfExecutor,
         .has_flow_id = true});
    parsed_events.flow_events.push_back(
        {.ph = Phase::kFlowEnd,
         .pid = 1,
         .tid = 101,
         .id = id_executor,
         .category = tsl::profiler::ContextType::kTfExecutor,
         .has_flow_id = true});

    parsed_events.flow_events.push_back(
        {.ph = Phase::kFlowStart,
         .pid = 1,
         .tid = 101,
         .id = id_gpu,
         .category = tsl::profiler::ContextType::kGpuLaunch,
         .has_flow_id = true});
    parsed_events.flow_events.push_back(
        {.ph = Phase::kFlowEnd,
         .pid = 1,
         .tid = 101,
         .id = id_gpu,
         .category = tsl::profiler::ContextType::kGpuLaunch,
         .has_flow_id = true});
  }

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  auto get_color = [&](tsl::profiler::ContextType cat) -> ImU32 {
    for (const FlowLine& line : data.flow_lines) {
      if (line.category == cat) return line.color;
    }
    return 0;
  };

  // Since kTfExecutor (2) < kGpuLaunch (9), kTfExecutor should come first and
  // get kCyan80!
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kTfExecutor), kCyan80);
  EXPECT_EQ(get_color(tsl::profiler::ContextType::kGpuLaunch), kOrange80);
}

TEST_F(DataProviderTest, MultipleProcessTraceEventsClearsTop5FlowCategories) {
  auto create_flow_events =
      [](tsl::profiler::ContextType cat) -> std::vector<TraceEvent> {
    return {{.ph = Phase::kFlowStart,
             .pid = 1,
             .tid = 1,
             .ts = 1.0,
             .id = "1",
             .category = cat,
             .has_flow_id = true},
            {.ph = Phase::kFlowEnd,
             .pid = 1,
             .tid = 1,
             .ts = 2.0,
             .id = "1",
             .category = cat,
             .has_flow_id = true}};
  };

  data_provider_.ProcessTraceEvents(
      {{}, {}, create_flow_events(tsl::profiler::ContextType::kGpuLaunch)},
      timeline_);
  {
    const FlameChartTimelineData& data = timeline_.timeline_data();
    ASSERT_THAT(data.flow_lines, SizeIs(1));
    EXPECT_EQ(data.flow_lines[0].category,
              tsl::profiler::ContextType::kGpuLaunch);
    EXPECT_EQ(data.flow_lines[0].color, kCyan80);
  }

  data_provider_.ProcessTraceEvents(
      {{}, {}, create_flow_events(tsl::profiler::ContextType::kTfExecutor)},
      timeline_);
  {
    const FlameChartTimelineData& data = timeline_.timeline_data();
    ASSERT_THAT(data.flow_lines, SizeIs(1));
    EXPECT_EQ(data.flow_lines[0].category,
              tsl::profiler::ContextType::kTfExecutor);
    EXPECT_EQ(data.flow_lines[0].color, kCyan80);
  }
}

TEST_F(DataProviderTest, MultipleProcessTraceEventsClearsFlowCategories) {
  const std::vector<TraceEvent> flow_events1 = {
      {.ph = Phase::kFlowStart,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 120.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 130.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGpuLaunch,
       .has_flow_id = true}};
  data_provider_.ProcessTraceEvents({{}, {}, flow_events1}, timeline_);
  EXPECT_THAT(data_provider_.GetFlowCategories(),
              UnorderedElementsAre(
                  static_cast<int>(tsl::profiler::ContextType::kGpuLaunch)));

  const std::vector<TraceEvent> flow_events2 = {
      {.ph = Phase::kFlowStart,
       .pid = 1,
       .tid = 101,
       .name = "flow2",
       .ts = 140.0,
       .id = "2",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true},
      {.ph = Phase::kFlowEnd,
       .pid = 1,
       .tid = 101,
       .name = "flow2",
       .ts = 150.0,
       .id = "2",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true}};
  data_provider_.ProcessTraceEvents({{}, {}, flow_events2}, timeline_);
  EXPECT_THAT(data_provider_.GetFlowCategories(),
              UnorderedElementsAre(
                  static_cast<int>(tsl::profiler::ContextType::kGeneric)));
}

TEST_F(DataProviderTest, FlowLinesNestedEventLevelTest) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread_101"),
      // Level 0 event
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 10.0,
       .dur = 100.0},
      // Level 1 nested event starting exactly at 20.0 (tests binary search
      // boundary)
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A1",
       .ts = 20.0,
       .dur = 30.0}};

  const std::vector<TraceEvent> flow_events = {
      // Flow start at exactly 20.0 (inside A1)
      {.ph = Phase::kFlowStart,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 20.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true},
      // Flow end at 50.0 (inside A)
      {.ph = Phase::kFlowEnd,
       .pid = 1,
       .tid = 101,
       .name = "flow1",
       .ts = 50.0,
       .id = "1",
       .category = tsl::profiler::ContextType::kGeneric,
       .has_flow_id = true}};

  data_provider_.ProcessTraceEvents({events, {}, flow_events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));

  // The base thread level is 1 (group 0 is Process, group 1 is Thread)
  // Level 0 events have source_level = 0, Level 1 events have source_level
  // = 1. Flow start at 20.0 inside A1 -> 1 Flow end at 50.0 also inside A1
  // (boundary) -> 1
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

TEST_F(DataProviderTest, ProcessTraceEventsPreservesExpandedState) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      // Thread 101 has multiple levels (Task A1 is nested inside Task A).
      // This makes Thread 101 collapsible.
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A1",
       .ts = 110.0,
       .dur = 50.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_2"),
      // Thread 201 has only a single level, making it non-collapsible.
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task B",
       .ts = 200.0,
       .dur = 50.0}};

  // Initial load
  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  // By default, first process is expanded, others collapsed.
  // Group 0: Process 1, Group 1: Thread 101, Group 2: Process 2, Group 3:
  // Thread 201
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(4));
  EXPECT_TRUE(timeline_.timeline_data().groups[0].expanded);   // Process 1
  EXPECT_TRUE(timeline_.timeline_data().groups[1].expanded);   // Thread 101
  EXPECT_FALSE(timeline_.timeline_data().groups[2].expanded);  // Process 2
  EXPECT_TRUE(timeline_.timeline_data().groups[3].expanded);   // Thread 201

  // Manually collapse Process 1 and Thread 101.
  // Manually expand Process 2 and collapse Thread 201 (which shouldn't stick).
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    data.groups[0].expanded = false;  // Process 1 -> false
    data.groups[1].expanded = false;  // Thread 101 (collapsible) -> false
    data.groups[2].expanded = true;   // Process 2 -> true
    data.groups[3].expanded = false;  // Thread 201 (non-collapsible) -> false
    timeline_.SetTimelineData(std::move(data));
  }

  // Simulate incremental loading (new events)
  const std::vector<TraceEvent> new_events = {{.ph = Phase::kComplete,
                                               .pid = 1,
                                               .tid = 101,
                                               .name = "Task C",
                                               .ts = 300.0,
                                               .dur = 50.0},
                                              {.ph = Phase::kComplete,
                                               .pid = 2,
                                               .tid = 201,
                                               .name = "Task D",
                                               .ts = 400.0,
                                               .dur = 50.0}};

  std::vector<TraceEvent> all_events = events;
  all_events.insert(all_events.end(), new_events.begin(), new_events.end());

  data_provider_.ProcessTraceEvents({all_events, {}}, timeline_);

  // Verify that expansion states are preserved for collapsible tracks,
  // but unconditionally forced to true for non-collapsible tracks.
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(4));
  EXPECT_FALSE(timeline_.timeline_data()
                   .groups[0]
                   .expanded);  // Process 1 (PRESERVED false)
  EXPECT_FALSE(timeline_.timeline_data()
                   .groups[1]
                   .expanded);  // Thread 101 (PRESERVED false, multi-level)
  EXPECT_TRUE(timeline_.timeline_data()
                  .groups[2]
                  .expanded);  // Process 2 (PRESERVED true)
  EXPECT_FALSE(timeline_.timeline_data()
                   .groups[3]
                   .expanded);  // Thread 201 (PRESERVED false, single-level)
}

TEST_F(DataProviderTest, ProcessTraceEventsForcesExpansionForOneLineThreads) {
  // Initial load
  timeline_.SetTimelineData({});
  const std::vector<TraceEvent> events = {
      // Process 1: Thread 101 (one line)
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Event 1",
       .ts = Microseconds(0),
       .dur = Microseconds(10)},
  };
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;
  DataProvider provider;
  provider.ProcessTraceEvents(parsed_events, timeline_);

  // Thread 101 should be expanded by default (one line)
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(2));
  EXPECT_TRUE(timeline_.timeline_data().groups[1].expanded);

  // Manually collapse Thread 101
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    data.groups[1].expanded = false;
    timeline_.SetTimelineData(std::move(data));
  }

  // Reload same data (simulate update)
  provider.ProcessTraceEvents(parsed_events, timeline_);

  // One-line threads should be expanded by default on initial load, and
  // if collapsed by user, that collapse preference should be preserved
  // upon reload.
  EXPECT_FALSE(timeline_.timeline_data().groups[1].expanded);
}

TEST_F(DataProviderTest,
       ProcessTraceEventsPreservesExpandedStateForCounterTrack) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0}};

  const std::vector<CounterEvent> counter_events = {
      {.pid = 1,
       .name = "Test Counter",
       .timestamps = {100.0, 150.0},
       .values = {10.0, 20.0}}};

  // Initial load
  data_provider_.ProcessTraceEvents({events, counter_events}, timeline_);

  // Timeline groups will have:
  // 0: Process 1
  // 1: Test Counter
  // 2: Thread 101
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(3));
  EXPECT_TRUE(timeline_.timeline_data().groups[0].expanded);  // Process 1
  EXPECT_TRUE(timeline_.timeline_data().groups[1].expanded);  // Counter
  EXPECT_TRUE(timeline_.timeline_data().groups[2].expanded);  // Thread 101

  {
    FlameChartTimelineData data = timeline_.timeline_data();
    data.groups[0].expanded = false;  // Manually collapse Process 1
    data.groups[1].expanded = false;  // Manually collapse counter track
    data.groups[2].expanded = false;  // Manually collapse single-line thread
    timeline_.SetTimelineData(std::move(data));
  }

  // Simulate incremental loading (new events)
  const std::vector<TraceEvent> new_events = {{.ph = Phase::kComplete,
                                               .pid = 1,
                                               .tid = 101,
                                               .name = "Task C",
                                               .ts = 300.0,
                                               .dur = 50.0}};

  std::vector<TraceEvent> all_events = events;
  all_events.insert(all_events.end(), new_events.begin(), new_events.end());

  data_provider_.ProcessTraceEvents({all_events, counter_events}, timeline_);

  // Verify that expansion states are preserved for processes, but
  // single-line threads and counters are unconditionally forced to true,
  // making them effectively uncollapsible.
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(3));
  EXPECT_FALSE(timeline_.timeline_data()
                   .groups[0]
                   .expanded);  // Process 1 (PRESERVED false)
  EXPECT_TRUE(timeline_.timeline_data()
                  .groups[1]
                  .expanded);  // Test Counter (FORCED TRUE)
  EXPECT_FALSE(timeline_.timeline_data()
                   .groups[2]
                   .expanded);  // Thread 101 (PRESERVED false)
}

TEST_F(DataProviderTest, ProcessesSortedByThreadDmaPriority) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Normal Process"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Normal Thread"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task 1",
       .ts = 100.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Another Process"),
      CreateMetadataEvent(std::string(kThreadName), 2, 201,
                          "Thread containing DMA"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task 2",
       .ts = 110.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));

  EXPECT_EQ(data.groups[0].name, "Another Process");
  EXPECT_EQ(data.groups[2].name, "Normal Process");
}

TEST_F(DataProviderTest, ProcessesSortedByAsyncEventPriority) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Normal Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task 1",
       .ts = 100.0,
       .dur = 10.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          "Async Process Event"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task 2",
       .ts = 110.0,
       .dur = 10.0,
       .id = "",
       .args = {},
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 202,  // Different tid, but same name and process
       .name = "Task 2",
       .ts = 130.0,
       .dur = 10.0,
       .id = "",
       .args = {},
       .is_async = true},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(4));

  EXPECT_EQ(data.groups[0].name, "Async Process Event");
  EXPECT_EQ(data.groups[2].name, "Normal Process");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataWithDataMotionLayersUtilizationKillsMutant) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kThreadName), 1, 101,
                          std::string(kDataMotionLayersUtilization)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{"Name", "HloOpValue"}}},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task B",
       .ts = 200.0,
       .dur = 50.0,
       .args = {{"Name", "OverrideOp"}, {std::string(kHloOp), "StaleRawOp"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 2u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloOp)), "HloOpValue");
  EXPECT_EQ(data.GetEntryArgs(1).at(std::string(kHloOp)), "OverrideOp");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataNormalThreadWithOnlyHloModuleDoesNotAddHloOp) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Normal Thread"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Normal Task",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloModule), "ModuleValue"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);

  // Normal thread should NOT enter HLO processing block and should NOT create
  // kHloOp if it wasn't there.
  EXPECT_EQ(data.GetEntryArgs(0).count(std::string(kHloOp)), 0);
}

TEST_F(DataProviderTest, AppendEventToTimelineDataDecoratesHloModule) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"},
                {std::string(kHloModule), "ModuleValue"},
                {std::string(kHloModuleId), "123"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);

  // Should be decorated as "ModuleValue(123)"
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloModule)),
            "ModuleValue(123)");
}

TEST_F(DataProviderTest, PopulateSyncProcessTrackDoesNotUseAsyncLayout) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task B",
       .ts = 120.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // In Sync mode, it should group by TID. We expect:
  // - 1 Process Track
  // - 1 Thread Track
  // Total 2 groups.
  // If the mutant makes it Async, it will split by name into "Task A" and "Task
  // B" tracks (Total 3 groups).
  ASSERT_THAT(data.groups, SizeIs(2));
}

TEST_F(DataProviderTest,
       PopulateProcessTrackWithDataMotionLayersUtilizationNameIsAsync) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          std::string(kDataMotionLayersUtilization)),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = false},
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Normal Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = false},
  };

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Process 2 (Data Motion Layers Utilization) has priority 1.
  // Process 1 (Normal Process) has priority 0.
  // So Process 2 should be first!
  ASSERT_THAT(data.groups, Not(IsEmpty()));
  EXPECT_EQ(data.groups[0].name, std::string(kDataMotionLayersUtilization));
}

TEST_F(DataProviderTest, PopulateProcessTrackWithDmaThreadNameIsAsync) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kThreadName), 2, 101, "Device DMA"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = false},
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Normal Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "Task B",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = false},
  };

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // DMA thread does not artificially prioritize process sorting over named
  // processes.
  // "Normal Process" (named) precedes "Process_2" (unnamed).
  ASSERT_THAT(data.groups, Not(IsEmpty()));
  EXPECT_EQ(data.groups[0].name, "Normal Process");
  EXPECT_EQ(data.groups[2].name, "Process_2");
}

TEST_F(DataProviderTest,
       PopulateProcessTrackWithAsyncProcessNameButSyncEventsIsTreatedAsAsync) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Normal Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task B",
       .ts = 100.0,
       .dur = 50.0},
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          std::string(kDataMotionLayersUtilization)),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 102,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0},
  };

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Process 2 (DataMotionLayersUtilization) has higher priority because of its
  // name. Process 1 (Normal Process) has priority 0. So Process 2 should be
  // first!
  ASSERT_THAT(data.groups, Not(IsEmpty()));
  EXPECT_EQ(data.groups[0].name, std::string(kDataMotionLayersUtilization));
}

TEST_F(DataProviderTest,
       PopulateProcessTrackWithDataMotionLayersUtilizationPackedEfficiently) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0,
                          std::string(kDataMotionLayersUtilization)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 10.0,  // Non-overlapping!
       .id = "",
       .args = {},
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 120.0,
       .dur = 10.0,
       .id = "",
       .args = {},
       .is_async = true},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // In Async mode with non-overlapping events, it should PACK them into ONE
  // track. We expect:
  // - 1 Process Track
  // - 1 packed track for both "Task A" and "Task B" (since they don't overlap).
  // Total 2 groups.
  // If the mutant makes it create a new row unconditionally, it will split into
  // "Task A" and "Task B" tracks (Total 3 groups).
  ASSERT_THAT(data.groups, SizeIs(2));
}

TEST_F(DataProviderTest, PopulateProcessTrackWithAsyncThreadName) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kThreadName), 1, 101, std::string(kDma)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "SyncTask",
       .ts = 100.0,
       .dur = 50.0}};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Verify that the thread is present and named correctly.
  ASSERT_THAT(data.groups, SizeIs(2));
  EXPECT_EQ(data.groups[1].name, std::string(kDma));
}

TEST_F(DataProviderTest, PopulateThreadTrackWithPackedLayoutNonNestedOverlap) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "AsyncOp",
                                           .ts = 50.0,
                                           .dur = 100.0,
                                           .is_async = true},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 102,
                                           .name = "AsyncOp",
                                           .ts = 100.0,
                                           .dur = 100.0,
                                           .is_async = true}};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // We expect Process Track and Synthetic Async Track.
  ASSERT_THAT(data.groups, SizeIs(2));
  // We expect BOTH events to be rendered in Packed Layout.
  EXPECT_EQ(data.total_events(), 2u);
}

TEST_F(DataProviderTest, PopulateProcessTrackWithAsyncProcessNamePriorityFlip) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "NormalProcess"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          std::string(kDataMotionLayersUtilization)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "TaskA",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "TaskB",
       .ts = 100.0,
       .dur = 50.0}};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Async process named kDataMotionLayersUtilization should be prioritized
  // over normal process, even with a higher PID.
  // Track order: Process 2 (Async) -> Thread 201 -> Process 1 (Normal) ->
  // Thread 101.
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, std::string(kDataMotionLayersUtilization));
  EXPECT_EQ(data.groups[2].name, "NormalProcess");
}

TEST_F(DataProviderTest, PopulateProcessTrackWithAsyncThreadNamePriorityFlip) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "NormalProcess"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0,
                          "AsyncThreadProcess"),
      CreateMetadataEvent(std::string(kThreadName), 2, 201, std::string(kDma)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "TaskA",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "TaskB",
       .ts = 100.0,
       .dur = 50.0}};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = events;

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Process 2 (with kDma thread) should be prioritized over normal process 1,
  // even with a higher PID.
  // Track order: Process 2 Group -> Thread 201 Group -> Process 1 Group ->
  // Thread 101 Group.
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "AsyncThreadProcess");
  EXPECT_EQ(data.groups[2].name, "NormalProcess");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataWithProgramIdDecoratesHloModule) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"},
                {std::string(kHloModule), "ModuleValue"},
                {std::string(kProgramId), "456"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloModule)),
            "ModuleValue(456)");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataWithKernelDetailsDecoratesHloModule) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"},
                {std::string(kHloModule), "ModuleValue"},
                {std::string(kKernelDetails), "some module:foo_789 inside"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloModule)),
            "ModuleValue(789)");
}

TEST_F(
    DataProviderTest,
    AppendEventToTimelineDataWithKernelDetailsNoMatchDoesNotDecorateHloModule) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"},
                {std::string(kHloModule), "ModuleValue"},
                {std::string(kKernelDetails), "no match"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloModule)), "ModuleValue");
}

TEST_F(DataProviderTest, AppendEventToTimelineDataViaXlaModulesThread) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101,
                          std::string(kXlaOps)),
      CreateMetadataEvent(std::string(kThreadName), 1, 102,
                          std::string(kXlaModules)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "ModuleValue(789)",
       .ts = 50.0,
       .dur = 200.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"}}}  // No kHloModule!
  };

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // We expect 2 entries in entry_names:
  // 1. Task A (which gets decorated from XLA Modules)
  // 2. The module event in XLA Modules thread itself (which does not get
  // decorated, so gets default)
  ASSERT_EQ(data.total_events(), 2u);

  // Find which one is for Task A (it has hlo_op).
  int task_a_index = -1;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryArgs(i).count(std::string(kHloOp)) > 0) {
      task_a_index = i;
      break;
    }
  }
  ASSERT_NE(task_a_index, -1);
  EXPECT_EQ(data.GetEntryArgs(task_a_index).at(std::string(kHloModule)),
            "ModuleValue(789)");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataViaXlaModulesThreadModuleEventEndsBefore) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101,
                          std::string(kXlaOps)),
      CreateMetadataEvent(std::string(kThreadName), 1, 102,
                          std::string(kXlaModules)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "ModuleValue(789)",
       .ts = 50.0,
       .dur = 30.0},  // Ends at 80.0
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"}}}  // No kHloModule!
  };

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // We expect 2 entries in entry_names:
  // 1. Task A (should NOT be decorated)
  // 2. The module event in XLA Modules thread itself
  ASSERT_EQ(data.total_events(), 2u);

  // Find which one is for Task A (it has hlo_op).
  int task_a_index = -1;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryArgs(i).count(std::string(kHloOp)) > 0) {
      task_a_index = i;
      break;
    }
  }
  ASSERT_NE(task_a_index, -1);
  // Should be default because it ended before Task A started.
  EXPECT_EQ(data.GetEntryArgs(task_a_index).at(std::string(kHloModule)),
            "default");
}

TEST_F(DataProviderTest, UnnamedProcessWithEvents) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 4,
                                           .tid = 401,
                                           .name = "Task A",
                                           .ts = 100.0,
                                           .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(2));  // Process group and thread group

  EXPECT_EQ(data.groups[0].name, "Process_4");  // Default name!
  EXPECT_EQ(data.groups[0].nesting_level, 1);
  EXPECT_EQ(data.groups[1].name, "Thread_401");  // Default name!
  EXPECT_EQ(data.groups[1].nesting_level, 2);
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataWithXlaOpsThreadDefaultHloOp) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101,
                          std::string(kXlaOps)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "OpName",
       .ts = 100.0,
       .dur = 50.0}};

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloOp)), "OpName");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataWithHloModuleOnlyNoDecoration) {
  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task A",
       .ts = 100.0,
       .dur = 50.0,
       .args = {{std::string(kHloOp), "OpValue"},
                {std::string(kHloModule), "ModuleValue"}}}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryArgs(0).at(std::string(kHloModule)), "ModuleValue");
}

TEST_F(DataProviderTest, IgnoredPhaseEvent) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kAsyncBegin,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "Task A",
                                           .ts = 100.0,
                                           .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(data.entry_start_times, IsEmpty());
}

TEST_F(DataProviderTest, EventSortingWithTieBreaker) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "ShortEvent",
                                           .ts = 100.0,
                                           .dur = 10.0},
                                          {.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "LongEvent",
                                           .ts = 100.0,
                                           .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 2u);
  EXPECT_EQ(data.GetEntryName(0), "LongEvent");
  EXPECT_EQ(data.GetEntryName(1), "ShortEvent");
}

TEST_F(DataProviderTest, CounterSortingWithEmptyTimestamps) {
  CounterEvent empty_event;
  empty_event.name = "CounterA";
  empty_event.pid = 1;

  CounterEvent normal_event;
  normal_event.name = "CounterA";
  normal_event.pid = 1;
  normal_event.timestamps = {100.0};
  normal_event.values = {10.0};

  ParsedTraceEvents parsed_events;
  parsed_events.counter_events = {empty_event, normal_event};

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, Not(IsEmpty()));
}

TEST_F(DataProviderTest, HloModuleDecorationChecksProcessId) {
  TraceEvent t1 = {.ph = Phase::kMetadata,
                   .pid = 1,
                   .tid = 101,
                   .name = std::string(kThreadName),
                   .args = {{"name", "XLA Modules"}}};
  TraceEvent t2 = {.ph = Phase::kMetadata,
                   .pid = 2,
                   .tid = 101,
                   .name = std::string(kThreadName),
                   .args = {{"name", "Ordinary Thread"}}};
  TraceEvent t3 = {.ph = Phase::kMetadata,
                   .pid = 2,
                   .tid = 202,
                   .name = std::string(kThreadName),
                   .args = {{"name", "Ordinary Thread 2"}}};

  TraceEvent p1 = {.ph = Phase::kMetadata,
                   .pid = 1,
                   .name = std::string(kProcessName),
                   .args = {{"name", "Process 1"}}};
  TraceEvent p2 = {.ph = Phase::kMetadata,
                   .pid = 2,
                   .name = std::string(kProcessName),
                   .args = {{"name", "Process 2"}}};

  TraceEvent m1 = {.ph = Phase::kComplete,
                   .pid = 1,
                   .tid = 101,
                   .name = "module: module1",
                   .ts = 100.0,
                   .dur = 50.0};
  TraceEvent e1 = {.ph = Phase::kComplete,
                   .pid = 2,
                   .tid = 101,
                   .name = "OrdinaryEvent",
                   .ts = 100.0,
                   .dur = 50.0};
  TraceEvent e2 = {.ph = Phase::kComplete,
                   .pid = 2,
                   .tid = 202,
                   .name = "EventE",
                   .ts = 120.0,
                   .dur = 10.0};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {t1, t2, t3, p1, p2, m1, e1, e2};

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  bool found = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (absl::StrContains(data.GetEntryName(i), "EventE")) {
      found = true;
      EXPECT_EQ(data.GetEntryName(i), "EventE");
    }
  }
  EXPECT_TRUE(found);
}

TEST_F(DataProviderTest, HloModuleDecorationChecksDuration) {
  TraceEvent t1 = {.ph = Phase::kMetadata,
                   .pid = 1,
                   .tid = 101,
                   .name = std::string(kThreadName),
                   .args = {{"name", "XLA Modules"}}};
  TraceEvent t2 = {.ph = Phase::kMetadata,
                   .pid = 1,
                   .tid = 102,
                   .name = std::string(kThreadName),
                   .args = {{"name", "Ordinary Thread"}}};

  TraceEvent p1 = {.ph = Phase::kMetadata,
                   .pid = 1,
                   .name = std::string(kProcessName),
                   .args = {{"name", "Process 1"}}};

  TraceEvent m1 = {.ph = Phase::kComplete,
                   .pid = 1,
                   .tid = 101,
                   .name = "module: module1",
                   .ts = 100.0,
                   .dur = 50.0};
  TraceEvent e2 = {.ph = Phase::kComplete,
                   .pid = 1,
                   .tid = 102,
                   .name = "EventE",
                   .ts = 200.0,
                   .dur = 10.0};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {t1, t2, p1, m1, e2};

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  bool found = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (absl::StrContains(data.GetEntryName(i), "EventE")) {
      found = true;
      EXPECT_EQ(data.GetEntryName(i), "EventE");
    }
  }
  EXPECT_TRUE(found);
}

TEST_F(DataProviderTest, AsyncProcessNamedAsyncXlaOpsIsTreatedAsAsync) {
  TraceEvent p1 =
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Async XLA Ops");

  TraceEvent e1 = {.ph = Phase::kComplete,
                   .pid = 1,
                   .tid = 101,
                   .name = "AsyncOp",
                   .ts = 100.0,
                   .dur = 50.0,
                   .is_async = true};

  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {p1, e1};

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(Ge(2)));
  EXPECT_EQ(data.groups[1].name, "AsyncOp");
}

TEST_F(DataProviderTest, ProcessLargeIds) {
  // IDs that would collide if truncated to 32-bit.
  const ProcessId pid = 1;
  const ThreadId tid1 = 0x100000001ULL;
  const ThreadId tid2 = 0x200000001ULL;

  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = pid,
                                           .tid = tid1,
                                           .name = "Event 1",
                                           .ts = 1000.0,
                                           .dur = 100.0},
                                          {.ph = Phase::kComplete,
                                           .pid = pid,
                                           .tid = tid2,
                                           .name = "Event 2",
                                           .ts = 1100.0,
                                           .dur = 100.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // 1 process group + 2 thread groups = 3 groups total.
  // If IDs were truncated, they would be merged into 1 thread group.
  ASSERT_THAT(data.groups, SizeIs(3));

  EXPECT_EQ(data.groups[0].name, "Process_1");
  EXPECT_EQ(data.groups[1].name, "Thread_4294967297");
  EXPECT_EQ(data.groups[2].name, "Thread_8589934593");

  EXPECT_EQ(data.groups[1].tid, tid1);
  EXPECT_EQ(data.groups[2].tid, tid2);
}

TEST_F(DataProviderTest, VerifyEventsByLevelSorting) {
  // We want to construct a tree structure that results in out-of-order sibling
  // processing.
  // A (ts=100, dur=100) -> E (ts=250, dur=50) [roots, level 0]
  // B (ts=110, dur=10) and C (ts=130, dur=50) are children of A.
  // F (ts=260, dur=10) is child of E.
  // D (ts=140, dur=10) is child of C.
  // Due to DFS tree traversal in AppendNodesAtLevel:
  // - A is processed (Timeline Index 0)
  // - E is processed (Timeline Index 1)
  // - E's children (F) are processed (Timeline Index 2)
  // - A's children (B, C) are processed (Timeline Indices 3, 4)
  // - C's children (D) are processed (Timeline Index 5)
  // Initially, level 1 has {F (2), B (3), C (4)}, which is NOT sorted by start
  // time.
  // The sorting step should sort level 1 to {B (3), C (4), F (2)}.

  const std::vector<TraceEvent> events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "A",
       .ts = 100.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "B",
       .ts = 110.0,
       .dur = 10.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "C",
       .ts = 130.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "D",
       .ts = 140.0,
       .dur = 10.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "E",
       .ts = 250.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "F",
       .ts = 260.0,
       .dur = 10.0},
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Verify the levels of each entry.
  // A (0), B (1), C (1), D (2), E (0), F (1).
  // Entries are appended chronologically: A, B, C, D, E, F.
  //   Index 0: A -> ts=100, level=0
  //   Index 1: B -> ts=110, level=1
  //   Index 2: C -> ts=130, level=1
  //   Index 3: D -> ts=140, level=2
  //   Index 4: E -> ts=250, level=0
  //   Index 5: F -> ts=260, level=1
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1, 1, 2, 0, 1));

  ASSERT_THAT(data.level_offsets, ElementsAre(0, 2, 5, 6));
  EXPECT_THAT(data.level_event_indices, ElementsAre(0, 4, 1, 2, 5, 3));
}

TEST_F(DataProviderTest, PopulateSyncThreadTrackWithOverlapPreserved) {
  // Sync events (is_async = false) that overlap but are not nested.
  // Event A: [100, 200], Event B: [150, 250]
  // Both should be preserved and placed on different levels.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread_101"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "EventA",
       .ts = 100.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "EventB",
       .ts = 150.0,
       .dur = 100.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("EventA", "EventB"));

  // They should be on different levels because they overlap.
  // And they should be sorted by start time.
  // EventA (100) -> level 0
  // EventB (150) -> level 1
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1));
}

TEST_F(DataProviderTest, PopulateSyncThreadTrackWithNestedSameStartTieBreaker) {
  // Nested events that start at the same time.
  // Event A: [100, 200] (parent)
  // Event B: [100, 150] (child)
  // Event A to be at level 0, and Event B at level 1.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread_101"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "EventB",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "EventA",
       .ts = 100.0,
       .dur = 100.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();

  EXPECT_THAT(GetEntryNames(data), ElementsAre("EventA", "EventB"));

  // EventA should be level 0, EventB level 1.
  EXPECT_THAT(data.entry_levels, ElementsAre(0, 1));
}

TEST_F(DataProviderTest, ProcessNamesClearedBetweenRuns) {
  const std::vector<TraceEvent> first_trace = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "FirstProcess"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task1",
       .ts = 100.0,
       .dur = 50.0}};

  data_provider_.ProcessTraceEvents({first_trace, {}}, timeline_);
  const absl::flat_hash_map<ProcessId, std::string> first_mappings =
      data_provider_.GetProcessMappings();
  const auto it1 = first_mappings.find(1);
  ASSERT_NE(it1, first_mappings.end());
  EXPECT_EQ(it1->second, "FirstProcess");

  const std::vector<TraceEvent> second_trace = {
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "SecondProcess"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task2",
       .ts = 100.0,
       .dur = 50.0}};

  data_provider_.Reset();
  data_provider_.ProcessTraceEvents({second_trace, {}}, timeline_);
  const absl::flat_hash_map<ProcessId, std::string> second_mappings =
      data_provider_.GetProcessMappings();
  EXPECT_EQ(second_mappings.find(1), second_mappings.end());
  const auto it2 = second_mappings.find(2);
  ASSERT_NE(it2, second_mappings.end());
  EXPECT_EQ(it2->second, "SecondProcess");
}

TEST_F(DataProviderTest, InvalidSortIndexBoundsIgnored) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "ProcessA"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 1, 0,
                                   "-100.0"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "ProcessB"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 2, 0,
                                   "1e25"),
      CreateMetadataEvent(std::string(kProcessName), 3, 0, "ProcessC"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 3, 0, "NaN"),
      CreateMetadataEvent(std::string(kProcessName), 4, 0, "ProcessD"),
      CreateSortIndexMetadataEvent(std::string(kProcessSortIndex), 4, 0,
                                   "10.0"),
      CreateMetadataEvent(std::string(kThreadName), 4, 401, "ThreadA"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 4, 401,
                                   "-5.0"),
      CreateMetadataEvent(std::string(kThreadName), 4, 402, "ThreadB"),
      CreateSortIndexMetadataEvent(std::string(kThreadSortIndex), 4, 402,
                                   "1.0"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "Task1",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "Task2",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 3,
       .tid = 301,
       .name = "Task3",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 4,
       .tid = 401,
       .name = "Task4A",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 4,
       .tid = 402,
       .name = "Task4B",
       .ts = 100.0,
       .dur = 50.0}};

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  // ProcessA has valid negative sort_index -100.0, sorting first.
  // ProcessB ("1e25") and ProcessC ("NaN") have out-of-bounds / invalid
  // indices, defaulting to 0.
  // ProcessD has sort_index 10.0, sorting after 0.
  // Within ProcessD: ThreadA has valid negative sort_index -5.0, sorting
  // before ThreadB (1.0).
  ASSERT_THAT(data.groups, SizeIs(Ge(8)));
  EXPECT_EQ(data.groups[0].name, "ProcessA");
  EXPECT_EQ(data.groups[2].name, "ProcessB");
  EXPECT_EQ(data.groups[4].name, "ProcessC");
  EXPECT_EQ(data.groups[6].name, "ProcessD");
  EXPECT_EQ(data.groups[7].name, "ThreadA");
  EXPECT_EQ(data.groups[8].name, "ThreadB");
}

TEST_F(DataProviderTest, ExpandedState_PreservedAcrossParentIndexVariations) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 101, "Worker"),
      CreateCompleteEvent(1, 101, "task", 100.0, 50.0),
  };

  struct TestCase {
    absl::string_view description;
    std::vector<Group> initial_groups;
  };

  const std::vector<TestCase> test_cases = {
      {
          .description = "Parent differs from preceding process",
          .initial_groups =
              {
                  Group{
                      .name = "Process 1",
                      .nesting_level = kProcessNestingLevel,
                      .expanded = true,
                      .parent_index = -1,
                  },
                  Group{
                      .name = "Process 2",
                      .nesting_level = kProcessNestingLevel,
                      .expanded = true,
                      .parent_index = -1,
                  },
                  Group{
                      .name = "Worker",
                      .nesting_level = kThreadNestingLevel,
                      .expanded = false,
                      .parent_index = 0,
                  },
              },
      },
      {
          .description = "Parent index unset (-1)",
          .initial_groups =
              {
                  Group{
                      .name = "Process 1",
                      .nesting_level = kProcessNestingLevel,
                      .expanded = true,
                      .parent_index = -1,
                  },
                  Group{
                      .name = "Worker",
                      .nesting_level = kThreadNestingLevel,
                      .expanded = false,
                      .parent_index = -1,
                  },
              },
      },
      {
          .description = "Parent index at exact out-of-bounds boundary (size)",
          .initial_groups =
              {
                  Group{
                      .name = "Process 1",
                      .nesting_level = kProcessNestingLevel,
                      .expanded = true,
                      .parent_index = -1,
                  },
                  Group{
                      .name = "Worker",
                      .nesting_level = kThreadNestingLevel,
                      .expanded = false,
                      .parent_index = 2,
                  },
              },
      },
      {
          .description = "Parent index far out-of-bounds",
          .initial_groups =
              {
                  Group{
                      .name = "Process 1",
                      .nesting_level = kProcessNestingLevel,
                      .expanded = true,
                      .parent_index = -1,
                  },
                  Group{
                      .name = "Worker",
                      .nesting_level = kThreadNestingLevel,
                      .expanded = false,
                      .parent_index = 999,
                  },
              },
      },
  };

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.description);
    timeline_.SetTimelineData(
        FlameChartTimelineData{.groups = test_case.initial_groups});
    data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                      timeline_);
    ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(2));
    EXPECT_FALSE(timeline_.timeline_data().groups[1].expanded);
  }
}

TEST_F(DataProviderTest, ProcessMetadata_RetainedAcrossEmptyChunks) {
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "HostProcess device"),
      CreateThreadEvent(1, 1, "Worker"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);
  ASSERT_EQ(data_provider_.GetProcessMappings()[1], "HostProcess");

  // Ingest Slice 2 with 0 metadata events.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);
  EXPECT_EQ(data_provider_.GetProcessMappings()[1], "HostProcess");
}

TEST_F(DataProviderTest,
       MonotonicLevelCount_RetainedAcrossDenseToSparseSlices) {
  // 6 overlapping events requiring 6 levels.
  const std::vector<TraceEvent> dense_events = {
      CreateProcessEvent(1, "Process"),
      CreateThreadEvent(1, 1, "Worker"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 100.0),
      CreateCompleteEvent(1, 1, "task2", 105.0, 90.0),
      CreateCompleteEvent(1, 1, "task3", 110.0, 80.0),
      CreateCompleteEvent(1, 1, "task4", 115.0, 70.0),
      CreateCompleteEvent(1, 1, "task5", 120.0, 60.0),
      CreateCompleteEvent(1, 1, "task6", 125.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = dense_events}, timeline_);

  int worker_index = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "Worker") {
      worker_index = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(worker_index, -1);
  ASSERT_EQ(timeline_.timeline_data().groups[worker_index].level_count, 6);

  // Ingest Slice 2 for same thread with 1 event.
  const std::vector<TraceEvent> sparse_events = {
      CreateCompleteEvent(1, 1, "sparse_task", 300.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = sparse_events}, timeline_);

  int reloaded_worker_index = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "Worker") {
      reloaded_worker_index = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(reloaded_worker_index, -1);
  EXPECT_EQ(timeline_.timeline_data().groups[reloaded_worker_index].level_count,
            6);
}

TEST_F(DataProviderTest, EmptyTrackPlaceholders_RetainedWhenEventsZero) {
  // Ingest Slice 1 with events in Thread A and Thread B.
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process"),
      CreateThreadEvent(1, 1, "Thread A"),
      CreateThreadEvent(1, 2, "Thread B"),
      CreateCompleteEvent(1, 1, "taskA1", 100.0, 50.0),
      CreateCompleteEvent(1, 2, "taskB1", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  bool found_thread_b_slice1 = false;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "Thread B") {
      found_thread_b_slice1 = true;
      break;
    }
  }
  ASSERT_TRUE(found_thread_b_slice1);

  // Ingest Slice 2 where Thread B has 0 events.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "taskA2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  bool found_thread_b_slice2 = false;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "Thread B") {
      found_thread_b_slice2 = true;
      EXPECT_EQ(group.type, Group::Type::kFlame);
      EXPECT_GE(group.level_count, 1);
      break;
    }
  }
  EXPECT_TRUE(found_thread_b_slice2);
}

TEST_F(DataProviderTest,
       EmptyTrackPlaceholders_RetainMaxObservedLevelsAndZeroEvents) {
  // Slice 1: Thread A (1 event) and Thread B (5 overlapping events = 5 levels).
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process"),
      CreateThreadEvent(1, 1, "Thread A"),
      CreateThreadEvent(1, 2, "Thread B"),
      CreateCompleteEvent(1, 1, "taskA1", 100.0, 50.0),
      CreateCompleteEvent(1, 2, "taskB1", 100.0, 50.0),
      CreateCompleteEvent(1, 2, "taskB2", 105.0, 40.0),
      CreateCompleteEvent(1, 2, "taskB3", 110.0, 30.0),
      CreateCompleteEvent(1, 2, "taskB4", 115.0, 20.0),
      CreateCompleteEvent(1, 2, "taskB5", 120.0, 10.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  int thread_b_idx = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "Thread B") {
      thread_b_idx = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(thread_b_idx, -1);
  ASSERT_EQ(timeline_.timeline_data().groups[thread_b_idx].level_count, 5);

  // Slice 2: Thread B has 0 events, Thread A has 1 event.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "taskA2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  int thread_b_reloaded_idx = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "Thread B") {
      thread_b_reloaded_idx = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(thread_b_reloaded_idx, -1);
  const Group& thread_b_group =
      timeline_.timeline_data().groups[thread_b_reloaded_idx];
  EXPECT_EQ(thread_b_group.level_count, 5);
  // Verify that for all levels of Thread B in Slice 2, events_by_level is
  // empty.
  const int start_level = thread_b_group.start_level;
  for (int lvl = start_level; lvl < start_level + thread_b_group.level_count;
       ++lvl) {
    EXPECT_TRUE(timeline_.timeline_data().level_events(lvl).empty());
  }
}

TEST_F(DataProviderTest,
       EmptyTrackPlaceholders_CounterTrackRetainedWhenEventsZero) {
  // Slice 1: Process 1 has Counter "MemoryUsage" and Thread 1.
  const std::vector<TraceEvent> slice1_flame = {
      CreateProcessEvent(1, "Process"),
      CreateThreadEvent(1, 1, "Worker"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
  };
  const std::vector<CounterEvent> slice1_counters = {
      CreateCounterEvent(1, "MemoryUsage", {100.0, 150.0}, {10.0, 20.0}),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_flame,
                        .counter_events = slice1_counters},
      timeline_);

  bool found_counter_slice1 = false;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "MemoryUsage") {
      found_counter_slice1 = true;
      EXPECT_EQ(group.type, Group::Type::kCounter);
      EXPECT_EQ(group.level_count, 1);
      break;
    }
  }
  ASSERT_TRUE(found_counter_slice1);

  // Slice 2: 0 counter events.
  const std::vector<TraceEvent> slice2_flame = {
      CreateCompleteEvent(1, 1, "task2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_flame}, timeline_);

  bool found_counter_slice2 = false;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "MemoryUsage") {
      found_counter_slice2 = true;
      EXPECT_EQ(group.type, Group::Type::kCounter);
      EXPECT_EQ(group.level_count, 1);
      break;
    }
  }
  EXPECT_TRUE(found_counter_slice2);
}

TEST_F(DataProviderTest,
       EmptyTrackPlaceholders_AsyncTrackRetainedWhenEventsZero) {
  // Slice 1: Async process with 3 overlapping events on "FetchData".
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Async Process"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "FetchData",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "FetchData",
       .ts = 105.0,
       .dur = 40.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "FetchData",
       .ts = 110.0,
       .dur = 30.0,
       .is_async = true},
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  int async_idx_slice1 = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "FetchData") {
      async_idx_slice1 = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(async_idx_slice1, -1);
  ASSERT_EQ(timeline_.timeline_data().groups[async_idx_slice1].level_count, 3);

  // Slice 2: Async track has 0 events, only a sync thread has events.
  const std::vector<TraceEvent> slice2_events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 20,
       .name = "SyncTask",
       .ts = 200.0,
       .dur = 50.0,
       .is_async = false},
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  int async_idx_slice2 = -1;
  for (size_t i = 0; i < timeline_.timeline_data().groups.size(); ++i) {
    if (timeline_.timeline_data().groups[i].name == "FetchData") {
      async_idx_slice2 = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(async_idx_slice2, -1);
  EXPECT_EQ(timeline_.timeline_data().groups[async_idx_slice2].level_count, 3);
}

TEST_F(DataProviderTest, ProcessPriority_InvariantAcrossEmptySlices) {
  // Process 1: regular sync process.
  // Process 2: contains an "Async XLA Ops" thread (priority 2).
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 1, "Thread1"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
      CreateProcessEvent(2, "Process 2"),
      CreateThreadEvent(2, 2, "Async XLA Ops"),
      CreateCompleteEvent(2, 2, "async_task", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Process 1 ("Process 1") precedes Process 2 ("Process 2") alphabetically.
  // Async XLA Ops thread does not artificially prioritize Process 2.
  const std::vector<std::string> group_names_slice1 =
      GetGroupNames(timeline_.timeline_data());
  const auto it_p2_s1 = std::find(group_names_slice1.begin(),
                                  group_names_slice1.end(), "Process 2");
  const auto it_p1_s1 = std::find(group_names_slice1.begin(),
                                  group_names_slice1.end(), "Process 1");
  ASSERT_NE(it_p2_s1, group_names_slice1.end());
  ASSERT_NE(it_p1_s1, group_names_slice1.end());
  ASSERT_LT(it_p1_s1, it_p2_s1);

  // Slice 2: Process 2 has 0 events, Process 1 has 1 event.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task1_new", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  // Process 1 must STILL be sorted before Process 2 (order invariant).
  const std::vector<std::string> group_names_slice2 =
      GetGroupNames(timeline_.timeline_data());
  const auto it_p2_s2 = std::find(group_names_slice2.begin(),
                                  group_names_slice2.end(), "Process 2");
  const auto it_p1_s2 = std::find(group_names_slice2.begin(),
                                  group_names_slice2.end(), "Process 1");
  ASSERT_NE(it_p2_s2, group_names_slice2.end());
  ASSERT_NE(it_p1_s2, group_names_slice2.end());
  EXPECT_LT(it_p1_s2, it_p2_s2);
}

TEST_F(DataProviderTest,
       EmptyTrackPlaceholders_AllTracksRetainedInFullyEmptySlice) {
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 1, "Worker 1"),
      CreateThreadEvent(1, 2, "Worker 2"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
      CreateCompleteEvent(1, 2, "task2", 100.0, 50.0),
  };
  const std::vector<CounterEvent> slice1_counters = {
      CreateCounterEvent(1, "Counter1", {100.0, 150.0}, {1.0, 2.0}),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events,
                        .counter_events = slice1_counters},
      timeline_);
  const size_t initial_group_count = timeline_.timeline_data().groups.size();
  ASSERT_GT(initial_group_count, 0);

  // Ingest Slice 2 with completely empty parsed events (0 events everywhere).
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_EQ(timeline_.timeline_data().groups.size(), initial_group_count);
}

TEST_F(DataProviderTest, Reset_ClearsAllSessionRegistries) {
  const std::vector<TraceEvent> trace1_events = {
      CreateProcessEvent(1, "Trace1 Process"),
      CreateThreadEvent(1, 10, "Trace1 Thread"),
      CreateCompleteEvent(1, 10, "task", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = trace1_events}, timeline_);
  EXPECT_EQ(data_provider_.GetProcessMappings()[1], "Trace1");

  data_provider_.Reset();
  EXPECT_TRUE(data_provider_.GetProcessMappings().empty());

  const std::vector<TraceEvent> trace2_events = {
      CreateProcessEvent(2, "Trace2 Process"),
      CreateThreadEvent(2, 20, "Trace2 Thread"),
      CreateCompleteEvent(2, 20, "task2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = trace2_events}, timeline_);

  const absl::flat_hash_map<ProcessId, std::string> mappings =
      data_provider_.GetProcessMappings();
  EXPECT_FALSE(mappings.contains(1));
  EXPECT_TRUE(mappings.contains(2));

  const std::vector<std::string> names =
      GetGroupNames(timeline_.timeline_data());
  EXPECT_EQ(std::find(names.begin(), names.end(), "Trace1 Process"),
            names.end());
  EXPECT_EQ(std::find(names.begin(), names.end(), "Trace1 Thread"),
            names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "Trace2 Process"),
            names.end());
}

TEST_F(DataProviderTest, EmptyProcessOnlyMetadataNoTracksIgnored) {
  // A process with only process name metadata and no tracks/events should be
  // ignored (early return).
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Empty Process"),
  };
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);
  EXPECT_TRUE(timeline_.timeline_data().groups.empty());
}

TEST_F(DataProviderTest,
       EmptySliceWithOnlyKnownAsyncTracksRetainsTrackPlaceholders) {
  // Slice 1: Process has only async flame events (no sync threads, no
  // counters).
  const std::vector<TraceEvent> slice1_events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "AsyncOp",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = true},
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  const size_t group_count_slice1 = timeline_.timeline_data().groups.size();
  ASSERT_GT(group_count_slice1, 0);

  // Slice 2: Empty slice.
  // In PopulateProcessTrack, has_events=false, has_named_threads=false,
  // has_known_threads=false, but has_known_async=true.
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_EQ(timeline_.timeline_data().groups.size(), group_count_slice1);
}

TEST_F(DataProviderTest,
       EmptySliceWithOnlyKnownCountersRetainsTrackPlaceholders) {
  // Slice 1: Process has only counter events (no threads, no async tracks).
  const std::vector<CounterEvent> slice1_counters = {
      CreateCounterEvent(1, "Counter1", {100.0, 150.0}, {1.0, 2.0}),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.counter_events = slice1_counters}, timeline_);

  const size_t group_count_slice1 = timeline_.timeline_data().groups.size();
  ASSERT_GT(group_count_slice1, 0);

  // Slice 2: Empty slice.
  // In PopulateProcessTrack, has_events=false, has_named_threads=false,
  // has_known_threads=false, has_known_async=false, but
  // has_known_counters=true.
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_EQ(timeline_.timeline_data().groups.size(), group_count_slice1);
}

TEST_F(DataProviderTest, EmptySliceWithUnnamedThreadRetainsTrackPlaceholders) {
  // Slice 1: Process has an unnamed thread with complete events (no thread
  // metadata event).
  const std::vector<TraceEvent> slice1_events = {
      CreateCompleteEvent(1, 42, "unnamed_task", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  const size_t group_count_slice1 = timeline_.timeline_data().groups.size();
  ASSERT_GT(group_count_slice1, 0);

  // Slice 2: Empty slice.
  // In PopulateProcessTrack, has_events=false, has_named_threads=false,
  // but has_known_threads=true (unnamed thread registered in known_threads).
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_EQ(timeline_.timeline_data().groups.size(), group_count_slice1);
}

TEST_F(DataProviderTest,
       AsyncProcessWithSyncEventsPopulatesEventsOnThreadTrack) {
  // Process has both async operations and synchronous thread events.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Async Process"),
      CreateThreadEvent(1, 10, "Worker Thread"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 20,
       .name = "AsyncOp",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = true},
      CreateCompleteEvent(1, 10, "SyncOp", 120.0, 30.0),
  };
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), Contains(Eq("SyncOp")));
}

TEST_F(DataProviderTest, ThreadTrack_LevelCountMatchesOverlappingEventLevels) {
  // 3 overlapping events requiring 3 levels.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Process"),
      CreateThreadEvent(1, 1, "Worker"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 100.0),
      CreateCompleteEvent(1, 1, "task2", 105.0, 50.0),
      CreateCompleteEvent(1, 1, "task3", 110.0, 20.0),
  };
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  int worker_index = -1;
  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].name == "Worker") {
      worker_index = static_cast<int>(i);
      break;
    }
  }
  ASSERT_NE(worker_index, -1);
  EXPECT_EQ(groups[worker_index].level_count, 3);
}

TEST_F(DataProviderTest,
       MultipleAsyncTracks_EachReceivesUniqueSyntheticTidForFlowLines) {
  // Track 1: async flame event with synthetic tid base 0x8000000000000000ULL.
  // Track 2: async flame event with synthetic tid 0x8000000000000001ULL.
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(1, "Async Process"),
      {.ph = Phase::kComplete,
       .event_id = 101,
       .pid = 1,
       .tid = 0x8000000000000000ULL,
       .name = "AsyncTrack1",
       .ts = 100.0,
       .dur = 50.0,
       .is_async = true},
      {.ph = Phase::kComplete,
       .event_id = 102,
       .pid = 1,
       .tid = 0x8000000000000001ULL,
       .name = "AsyncTrack2",
       .ts = 200.0,
       .dur = 50.0,
       .is_async = true},
  };
  const std::vector<TraceEvent> flow_events = {
      CreateFlowEvent(Phase::kFlowStart, 101, 1, 0x8000000000000000ULL, "flow1",
                      100.0),
      CreateFlowEvent(Phase::kFlowEnd, 102, 1, 0x8000000000000001ULL, "flow1",
                      200.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
}

TEST_F(DataProviderTest, ProcessSortIndex_PersistsAcrossSlices) {
  // Slice 1: Process 1 (sort index 200) and Process 2 (sort index 100).
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateProcessSortIndexEvent(1, "200"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
      CreateProcessEvent(2, "Process 2"),
      CreateProcessSortIndexEvent(2, "100"),
      CreateCompleteEvent(2, 1, "task2", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Slice 2: Process 1 and Process 2 receive events with no metadata.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task1_slice2", 200.0, 50.0),
      CreateCompleteEvent(2, 1, "task2_slice2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  const std::vector<std::string> group_names =
      GetGroupNames(timeline_.timeline_data());
  const auto it_p2 =
      std::find(group_names.begin(), group_names.end(), "Process 2");
  const auto it_p1 =
      std::find(group_names.begin(), group_names.end(), "Process 1");
  ASSERT_NE(it_p2, group_names.end());
  ASSERT_NE(it_p1, group_names.end());
  EXPECT_LT(it_p2, it_p1);
}

TEST_F(DataProviderTest, ThreadSortIndex_PersistsAcrossSlices) {
  // Slice 1: Thread 1 (sort index 200) and Thread 2 (sort index 100).
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "200"),
      CreateThreadEvent(1, 1, "Thread 1"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "100"),
      CreateThreadEvent(1, 2, "Thread 2"),
      CreateCompleteEvent(1, 2, "task2", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Slice 2: Thread 1 and Thread 2 receive events with no metadata.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task1_slice2", 200.0, 50.0),
      CreateCompleteEvent(1, 2, "task2_slice2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  const std::vector<std::string> group_names =
      GetGroupNames(timeline_.timeline_data());
  const auto it_t2 =
      std::find(group_names.begin(), group_names.end(), "Thread 2");
  const auto it_t1 =
      std::find(group_names.begin(), group_names.end(), "Thread 1");
  ASSERT_NE(it_t2, group_names.end());
  ASSERT_NE(it_t1, group_names.end());
  EXPECT_LT(it_t2, it_t1);
}

TEST_F(DataProviderTest,
       XlaModulesThreadId_PersistsAcrossSlicesForHloOpDecoration) {
  // Slice 1: Register thread named "XLA Modules" on PID 1, TID 42 and "XLA Ops"
  // on TID 1.
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Compute Process"),
      CreateThreadEvent(1, 42, std::string(kXlaModules)),
      CreateCompleteEvent(1, 42, "init_module", 50.0, 10.0),
      CreateThreadEvent(1, 1, std::string(kXlaOps)),
      CreateCompleteEvent(1, 1, "init_op", 50.0, 10.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Slice 2: Module event on TID 42, and HLO op event on worker TID 1 with no
  // thread metadata in this slice.
  const TraceEvent hlo_op = CreateCompleteEvent(1, 1, "custom_op", 110.0, 20.0);
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 42, "module_persisted", 100.0, 50.0),
      hlo_op,
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool found_decorated_op = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryName(i) == "custom_op") {
      const auto args = data.GetEntryArgs(i);
      const auto it = args.find(std::string(kHloModule));
      if (it != args.end() && it->second == "module_persisted") {
        found_decorated_op = true;
      }
    }
  }
  EXPECT_TRUE(found_decorated_op);
}

TEST_F(DataProviderTest, ProcessNames_PersistsAcrossSlices) {
  // Slice 1: Metadata specifies custom process name.
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "PersistentComputeHost"),
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Slice 2: Event on PID 1 without process metadata.
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  const absl::flat_hash_map<ProcessId, std::string> mappings =
      data_provider_.GetProcessMappings();
  const auto it = mappings.find(1);
  ASSERT_NE(it, mappings.end());
  EXPECT_EQ(it->second, "PersistentComputeHost");
  EXPECT_THAT(GetGroupNames(timeline_.timeline_data()),
              Contains(Eq("PersistentComputeHost")));
}

TEST_F(DataProviderTest, AsyncProcessPriority_PersistsAcrossSlices) {
  // Slice 1: PID 2 has an async event (priority 1), PID 1 has a regular sync
  // event (priority 0).
  TraceEvent async_event = CreateCompleteEvent(2, 1, "AsyncOp", 100.0, 50.0);
  async_event.is_async = true;
  const std::vector<TraceEvent> slice1_events = {
      async_event,
      CreateCompleteEvent(1, 1, "task1", 100.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  // Slice 2: Both PID 1 and PID 2 receive regular sync events (is_async=false).
  const std::vector<TraceEvent> slice2_events = {
      CreateCompleteEvent(1, 1, "task1_new", 200.0, 50.0),
      CreateCompleteEvent(2, 1, "task2_new", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  const std::vector<std::string> group_names =
      GetGroupNames(timeline_.timeline_data());
  const auto it_p2 =
      std::find(group_names.begin(), group_names.end(), "Process_2");
  const auto it_p1 =
      std::find(group_names.begin(), group_names.end(), "Process_1");
  ASSERT_NE(it_p2, group_names.end());
  ASSERT_NE(it_p1, group_names.end());
  EXPECT_LT(it_p1, it_p2);
}

TEST_F(DataProviderTest, AsyncTracks_PersistsAcrossSlices) {
  // Slice 1: PID 1 has an async event creating an async track.
  TraceEvent async_event = CreateCompleteEvent(1, 1, "AsyncOp", 100.0, 50.0);
  async_event.is_async = true;
  const std::vector<TraceEvent> slice1_events = {
      CreateProcessEvent(1, "Process 1"),
      async_event,
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice1_events}, timeline_);

  EXPECT_THAT(GetGroupNames(timeline_.timeline_data()),
              Contains(Eq("AsyncOp")));

  // Slice 2: PID 2 receives an event, while PID 1 receives no events or
  // metadata.
  const std::vector<TraceEvent> slice2_events = {
      CreateProcessEvent(2, "Process 2"),
      CreateCompleteEvent(2, 1, "task2", 200.0, 50.0),
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = slice2_events}, timeline_);

  // PID 1 and its async track "AsyncOp" must persist across slices.
  const std::vector<std::string> group_names =
      GetGroupNames(timeline_.timeline_data());
  EXPECT_THAT(group_names, Contains(Eq("Process 1")));
  EXPECT_THAT(group_names, Contains(Eq("AsyncOp")));
}

TEST_F(DataProviderTest, ChildThreadTracksInitializedAsExpandedInDataProvider) {
  // Create events with two processes: Process 1 (first) and Process 2 (second),
  // each with multiple levels of events (nested complete events) so the thread
  // is collapsible.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Process 1"),
      CreateCompleteEvent(1, 10, "ParentOp1", 100.0, 100.0),
      CreateCompleteEvent(1, 10, "ChildOp1", 110.0, 50.0),

      CreateProcessEvent(2, "Process 2"),
      CreateCompleteEvent(2, 20, "ParentOp2", 200.0, 100.0),
      CreateCompleteEvent(2, 20, "ChildOp2", 210.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));

  // Top-level Process 1 is expanded by default (first process).
  EXPECT_EQ(groups[0].name, "Process 1");
  EXPECT_EQ(groups[0].nesting_level, kProcessNestingLevel);
  EXPECT_TRUE(groups[0].expanded);

  // Thread under Process 1 is expanded by default.
  EXPECT_EQ(groups[1].nesting_level, kThreadNestingLevel);
  EXPECT_TRUE(groups[1].expanded);

  // Top-level Process 2 is collapsed on initial load to keep layout clean.
  EXPECT_EQ(groups[2].name, "Process 2");
  EXPECT_EQ(groups[2].nesting_level, kProcessNestingLevel);
  EXPECT_FALSE(groups[2].expanded);

  // Child thread under Process 2 is initialized as expanded, so all events and
  // flame graph levels are immediately visible when Process 2 is expanded.
  EXPECT_EQ(groups[3].nesting_level, kThreadNestingLevel);
  EXPECT_TRUE(groups[3].expanded);
}

TEST_F(DataProviderTest, IncrementalStreamingPreservingUserManualCollapse) {
  const std::vector<TraceEvent> initial_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateCompleteEvent(1, 10, "ParentOp1", 100.0, 100.0),
      CreateCompleteEvent(1, 10, "ChildOp1", 110.0, 50.0),

      CreateProcessEvent(2, "Process 2"),
      CreateCompleteEvent(2, 20, "ParentOp2", 200.0, 100.0),
      CreateCompleteEvent(2, 20, "ChildOp2", 210.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = initial_events}, timeline_);

  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(4));
  EXPECT_TRUE(timeline_.timeline_data().groups[1].expanded);
  EXPECT_TRUE(timeline_.timeline_data().groups[3].expanded);

  // User manually collapses both child threads.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    data.groups[1].expanded = false;
    data.groups[3].expanded = false;
    timeline_.SetTimelineData(std::move(data));
  }

  // Next chunk of events arrives incrementally.
  const std::vector<TraceEvent> next_events = {
      CreateCompleteEvent(1, 10, "NewOp1", 300.0, 50.0),
      CreateCompleteEvent(2, 20, "NewOp2", 300.0, 50.0),
  };
  std::vector<TraceEvent> all_events = initial_events;
  all_events.insert(all_events.end(), next_events.begin(), next_events.end());

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = all_events}, timeline_);

  // User manual collapse must be preserved across incremental streaming.
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(4));
  EXPECT_FALSE(timeline_.timeline_data().groups[1].expanded);
  EXPECT_FALSE(timeline_.timeline_data().groups[3].expanded);
}

// Returns events of two processes, each with a named thread that has two
// levels of events, so that the thread can be collapsed.
std::vector<TraceEvent> CreateTwoProcessesWithCollapsibleThreads() {
  return {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 10, "Thread 1"),
      CreateCompleteEvent(1, 10, "ParentOp1", 100.0, 100.0),
      CreateCompleteEvent(1, 10, "ChildOp1", 110.0, 50.0),
      CreateProcessEvent(2, "Process 2"),
      CreateThreadEvent(2, 20, "Thread 2"),
      CreateCompleteEvent(2, 20, "ParentOp2", 200.0, 100.0),
      CreateCompleteEvent(2, 20, "ChildOp2", 210.0, 50.0),
  };
}

// Returns saved expansion states that are the opposite of the default states
// of the tracks of `CreateTwoProcessesWithCollapsibleThreads()`, except for
// "Thread 1".
ExpandedStateMap CreateSavedExpandedStatesOfTwoProcesses() {
  return {
      {{{kProcessNestingLevel, "Process 1", ""}, /*is_async=*/false}, false},
      {{{kProcessNestingLevel, "Process 2", ""}, /*is_async=*/false}, true},
      {{MakeThreadGroupKey("Process 2", "Thread 2"), /*is_async=*/false},
       false},
  };
}

TEST_F(DataProviderTest, ProcessTraceEventsAppliesSavedExpandedStates) {
  timeline_.set_saved_expanded_states(
      CreateSavedExpandedStatesOfTwoProcesses());

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events =
                            CreateTwoProcessesWithCollapsibleThreads()},
      timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  EXPECT_FALSE(groups[0].expanded);  // Process 1
  EXPECT_TRUE(groups[1].expanded);   // Thread 1, which has no saved state
  EXPECT_TRUE(groups[2].expanded);   // Process 2
  EXPECT_FALSE(groups[3].expanded);  // Thread 2
}

TEST_F(DataProviderTest, IncrementalLoadAppliesSavedExpandedStates) {
  timeline_.set_saved_expanded_states(
      CreateSavedExpandedStatesOfTwoProcesses());
  ParsedTraceEvents batch;
  batch.flame_events = CreateTwoProcessesWithCollapsibleThreads();

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  EXPECT_FALSE(groups[0].expanded);  // Process 1
  EXPECT_TRUE(groups[1].expanded);   // Thread 1, which has no saved state
  EXPECT_TRUE(groups[2].expanded);   // Process 2
  EXPECT_FALSE(groups[3].expanded);  // Thread 2
}

TEST_F(DataProviderTest,
       IncrementalLoadAppliesSavedExpandedStatesAfterAnEmptyBatch) {
  timeline_.set_saved_expanded_states(
      CreateSavedExpandedStatesOfTwoProcesses());
  ParsedTraceEvents batch;
  batch.flame_events = CreateTwoProcessesWithCollapsibleThreads();

  data_provider_.BeginIncrementalLoad(timeline_);
  // A first batch without events or tracks resets the load for an empty trace.
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents{}, timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  EXPECT_FALSE(groups[0].expanded);  // Process 1
  EXPECT_TRUE(groups[2].expanded);   // Process 2
  EXPECT_FALSE(groups[3].expanded);  // Thread 2
}

TEST_F(DataProviderTest,
       IncrementalLoadAppliesExpandedStateSavedDuringTheLoad) {
  ParsedTraceEvents first_batch;
  first_batch.flame_events = {
      CreateProcessEvent(2, "Process 2"),
      CreateCompleteEvent(2, 20, "Op2", 200.0, 100.0),
  };
  ParsedTraceEvents second_batch;
  second_batch.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateCompleteEvent(1, 10, "Op1", 100.0, 100.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(first_batch), timeline_));
  // "Process 2" is the first process for now, so it is expanded by default.
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(2));
  ASSERT_TRUE(timeline_.timeline_data().groups[0].expanded);
  // The user collapses "Process 2" and expands it again: it is in the same
  // state as before, but this state is saved now.
  timeline_.set_saved_expanded_states(
      {{{{kProcessNestingLevel, "Process 2", ""}, /*is_async=*/false}, true}});
  data_provider_.AppendTraceEventsIncremental(std::move(second_batch),
                                              timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  EXPECT_EQ(groups[2].name, "Process 2");
  // By default "Process 2" would be collapsed: it is not the first process
  // anymore.
  EXPECT_TRUE(groups[2].expanded);
}

TEST_F(DataProviderTest,
       IncrementalLoadKeepsCurrentStateOverStateSavedBeforeTheLoad) {
  const std::vector<TraceEvent> events =
      CreateTwoProcessesWithCollapsibleThreads();
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);
  ASSERT_THAT(timeline_.timeline_data().groups, SizeIs(4));
  ASSERT_TRUE(timeline_.timeline_data().groups[3].expanded);  // Thread 2
  // The state that is saved for "Thread 2" differs from its current state.
  timeline_.set_saved_expanded_states(
      {{{MakeThreadGroupKey("Process 2", "Thread 2"), /*is_async=*/false},
        false}});
  ParsedTraceEvents batch;
  batch.flame_events = events;

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  // The state was saved before the load began, so the current state wins.
  EXPECT_TRUE(groups[3].expanded);  // Thread 2
}

TEST_F(DataProviderTest,
       ChildCounterTrackUnderNonFirstProcessIsDefaultExpanded) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Process 1"),
      CreateCompleteEvent(1, 10, "Op1", 100.0, 50.0),
      CreateProcessEvent(2, "Process 2"),
  };
  const std::vector<CounterEvent> counter_events = {
      CreateCounterEvent(2, "Counter 2", {10.0, 20.0}, {1.0, 2.0}),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events,
                        .counter_events = counter_events},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));
  // Process 1 (group 0, expanded)
  EXPECT_EQ(groups[0].name, "Process 1");
  EXPECT_TRUE(groups[0].expanded);
  // Thread 10 (group 1, expanded)
  EXPECT_TRUE(groups[1].expanded);
  // Process 2 (group 2, collapsed by default)
  EXPECT_EQ(groups[2].name, "Process 2");
  EXPECT_FALSE(groups[2].expanded);
  // Counter 2 under Process 2 (group 3, default_expanded=true)
  EXPECT_EQ(groups[3].name, "Counter 2");
  EXPECT_EQ(groups[3].type, Group::Type::kCounter);
  EXPECT_TRUE(groups[3].expanded);
}

TEST_F(DataProviderTest,
       MpmdTraceKeepsEmptyTrackWhenTidMatchesXlaModulesTidAndNameDiffers) {
  // In an MPMD pipeline view, an empty thread track whose name is not
  // "XLA Modules" is retained if its TID matches xla_modules_tids[pid],
  // while non-matching empty tracks are filtered out.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "MPMD Process"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateThreadEvent(1, 10, "XLA Modules"),
      CreateThreadEvent(1, 10, "Kernel Execution"),
      CreateThreadEvent(1, 20, "Idle Secondary"),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events, .mpmd_pipeline_view = true},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(2));
  EXPECT_EQ(groups[0].name, "MPMD Process");
  // Thread 10 ("Kernel Execution") kept because its TID was recorded in
  // xla_modules_tids[1].
  EXPECT_EQ(groups[1].name, "Kernel Execution");
  EXPECT_EQ(groups[1].parent_index, 0);
}

TEST_F(DataProviderTest, AsyncEventsConnectedByFlowLines) {
  // Process 1 has an async event "MemcpyH2D" and sync event "Op1" on thread 10.
  // Flow starts at "MemcpyH2D" (is_async = true, tid = 0) and ends at "Op1"
  // (tid = 10).
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 10, "XLA Ops"),
      CreateCompleteEvent(1, 10, "Op1", 200.0, 50.0),
      TraceEvent{
          .ph = Phase::kComplete,
          .event_id = 1,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 100.0,
          .dur = 50.0,
          .is_async = true,
      },
  };

  const std::vector<TraceEvent> flow_events = {
      TraceEvent{
          .ph = Phase::kFlowStart,
          .event_id = 10,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 100.0,
          .id = "flow_1",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = true,
      },
      TraceEvent{
          .ph = Phase::kFlowEnd,
          .event_id = 11,
          .pid = 1,
          .tid = 10,
          .name = "Op1",
          .ts = 200.0,
          .id = "flow_1",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = false,
      },
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_ts, 100.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 200.0);
  // Async track "MemcpyH2D" is placed at level 1 (under Process, after
  // XLA Ops), XLA Ops at level 0.
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 0);

  // Crucially, verify no empty "Thread 0" or "Thread_0" was created by the
  // async flow event.
  const auto& groups = data.groups;
  ASSERT_THAT(groups, SizeIs(3));
  EXPECT_EQ(groups[0].name, "/device:TPU:0");
  EXPECT_EQ(groups[1].name, "XLA Ops");
  EXPECT_EQ(groups[2].name, "MemcpyH2D");
}

TEST_F(DataProviderTest, AsyncFlowResolvesNestedLevelAcrossDistinctTids) {
  // Process 1 has a 2-level async track "MemcpyH2D":
  // - Parent slice: ts = 100.0, dur = 100.0, tid = 0 (level 1)
  // - Nested child slice: ts = 120.0, dur = 40.0, tid = 0 (level 2)
  // Flow starts at child slice ts = 125.0, but flow event has mismatched
  // tid = 99 and is_async = true.
  // Flow ends at sync event on thread 10 (level 0).
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 10, "XLA Ops"),
      CreateCompleteEvent(1, 10, "Op1", 300.0, 50.0),
      TraceEvent{
          .ph = Phase::kComplete,
          .event_id = 1,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 100.0,
          .dur = 100.0,
          .is_async = true,
      },
      TraceEvent{
          .ph = Phase::kComplete,
          .event_id = 2,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 120.0,
          .dur = 40.0,
          .is_async = true,
      },
  };

  const std::vector<TraceEvent> flow_events = {
      TraceEvent{
          .ph = Phase::kFlowStart,
          .event_id = 10,
          .pid = 1,
          .tid = 99,  // Mismatched TID
          .name = "MemcpyH2D",
          .ts = 125.0,
          .id = "flow_nested",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = true,
      },
      TraceEvent{
          .ph = Phase::kFlowEnd,
          .event_id = 11,
          .pid = 1,
          .tid = 10,
          .name = "Op1",
          .ts = 300.0,
          .id = "flow_nested",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = false,
      },
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_ts, 125.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 300.0);
  // Source level must resolve to child slice level (level 2), not parent (1)
  // or thread top fallback.
  EXPECT_EQ(data.flow_lines[0].source_level, 2);
  EXPECT_EQ(data.flow_lines[0].target_level, 0);
}

TEST_F(DataProviderTest, UnmatchedAsyncFlowDoesNotAttachToSyncThreadZero) {
  // Process 1 has synchronous Thread_0 (pid = 1, tid = 0).
  // Flow start event is async with tid = 0, but name "MissingTrack" does not
  // exist.
  // It must NOT fall back to Thread_0; flow_lines must be empty.
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 0, "Thread_0"),
      CreateCompleteEvent(1, 0, "SyncOp", 100.0, 50.0),
      CreateThreadEvent(1, 10, "XLA Ops"),
      CreateCompleteEvent(1, 10, "Op1", 200.0, 50.0),
  };

  const std::vector<TraceEvent> flow_events = {
      TraceEvent{
          .ph = Phase::kFlowStart,
          .event_id = 10,
          .pid = 1,
          .tid = 0,
          .name = "MissingTrack",
          .ts = 100.0,
          .id = "flow_missing",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = true,
      },
      TraceEvent{
          .ph = Phase::kFlowEnd,
          .event_id = 11,
          .pid = 1,
          .tid = 10,
          .name = "Op1",
          .ts = 200.0,
          .id = "flow_missing",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = false,
      },
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(data.flow_lines, IsEmpty());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_AsyncEventsConnectedByFlowLines) {
  const std::vector<TraceEvent> flame_events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 10, "XLA Ops"),
      CreateCompleteEvent(1, 10, "Op1", 200.0, 50.0),
      TraceEvent{
          .ph = Phase::kComplete,
          .event_id = 1,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 100.0,
          .dur = 50.0,
          .is_async = true,
      },
  };

  const std::vector<TraceEvent> flow_events = {
      TraceEvent{
          .ph = Phase::kFlowStart,
          .event_id = 10,
          .pid = 1,
          .tid = 0,
          .name = "MemcpyH2D",
          .ts = 100.0,
          .id = "flow_1",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = true,
      },
      TraceEvent{
          .ph = Phase::kFlowEnd,
          .event_id = 11,
          .pid = 1,
          .tid = 10,
          .name = "Op1",
          .ts = 200.0,
          .id = "flow_1",
          .category = tsl::profiler::ContextType::kGeneric,
          .has_flow_id = true,
          .is_async = false,
      },
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = flame_events,
                        .flow_events = flow_events},
      timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  EXPECT_EQ(data.flow_lines[0].source_ts, 100.0);
  EXPECT_EQ(data.flow_lines[0].target_ts, 200.0);
  EXPECT_EQ(data.flow_lines[0].source_level, 1);
  EXPECT_EQ(data.flow_lines[0].target_level, 0);

  const auto& groups = data.groups;
  ASSERT_THAT(groups, SizeIs(3));
  EXPECT_EQ(groups[0].name, "/device:TPU:0");
  EXPECT_EQ(groups[1].name, "XLA Ops");
  EXPECT_EQ(groups[2].name, "MemcpyH2D");
}

TEST_F(DataProviderTest, PopulateProcessTrackUnifiesSyncAndAsyncTracks) {
  // A TPU device process has both sync thread (XLA Ops) and async track
  // (MemcpyH2D).
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 10, "XLA Ops"),
      CreateCompleteEvent(1, 10, "Op1", 100.0, 50.0),
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 1,
                 .tid = 0,
                 .name = "MemcpyH2D",
                 .ts = 110.0,
                 .dur = 40.0,
                 .is_async = true},
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));

  // Process group
  EXPECT_EQ(groups[0].name, "/device:TPU:0");
  EXPECT_EQ(groups[0].nesting_level, kProcessNestingLevel);
  EXPECT_TRUE(groups[0].expanded);

  // Both sync thread and async track exist as children
  EXPECT_EQ(groups[1].name, "XLA Ops");
  EXPECT_EQ(groups[1].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[1].parent_index, 0);

  EXPECT_EQ(groups[2].name, "MemcpyH2D");
  EXPECT_EQ(groups[2].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[2].parent_index, 0);
}

TEST_F(DataProviderTest, MultipleProcessesDefaultExpandedFirstOnly) {
  // Process tracks adhere strictly to standard default_expanded (the first
  // process is expanded, subsequent processes like TPU / GPU are collapsed by
  // default to avoid viewport clutter).
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Host Process"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateCompleteEvent(1, 10, "HostOp", 100.0, 50.0),
      CreateProcessEvent(2, "/device:TPU:0"),
      CreateProcessSortIndexEvent(2, "2"),
      CreateCompleteEvent(2, 20, "TpuOp", 100.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));

  // Process 1 (Host Process, first group -> expanded)
  EXPECT_EQ(groups[0].name, "Host Process");
  EXPECT_TRUE(groups[0].expanded);

  // Process 2 (/device:TPU:0, subsequent process -> collapsed by default)
  EXPECT_EQ(groups[2].name, "/device:TPU:0");
  EXPECT_FALSE(groups[2].expanded);
}

TEST_F(DataProviderTest, PureSyncProcessTrackPopulation) {
  // A host process with multiple synchronous threads and thread names.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "host1 CPU"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateThreadEvent(1, 10, "Main Thread"),
      CreateThreadEvent(1, 20, "Worker Thread"),
      CreateCompleteEvent(1, 10, "Compute1", 100.0, 50.0),
      CreateCompleteEvent(1, 20, "Compute2", 120.0, 60.0),
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));

  // Process group (Host Process, index 0, first process so default expanded)
  EXPECT_EQ(groups[0].name, "host1 CPU");
  EXPECT_EQ(groups[0].nesting_level, kProcessNestingLevel);
  EXPECT_EQ(groups[0].parent_index, -1);
  EXPECT_TRUE(groups[0].has_children);
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));

  // Sync threads are preserved in order, have thread nesting level and
  // parent_index 0
  EXPECT_EQ(groups[1].name, "Main Thread");
  EXPECT_EQ(groups[1].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[1].parent_index, 0);

  EXPECT_EQ(groups[2].name, "Worker Thread");
  EXPECT_EQ(groups[2].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[2].parent_index, 0);
}

TEST_F(DataProviderTest, PureAsyncProcessTrackPopulation) {
  // An async transfer process with multiple named async tracks.
  // Note: async events often share tid 0 or have arbitrary raw tids, but are
  // grouped by name into synthetic tracks (>= 0x8000000000000000ULL).
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(2, "Async Streams"),
      CreateProcessSortIndexEvent(2, "1"),
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 2,
                 .tid = 5,
                 .name = "MemcpyH2D",
                 .ts = 100.0,
                 .dur = 50.0,
                 .is_async = true},
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 2,
                 .tid = 5,
                 .name = "MemcpyD2H",
                 .ts = 200.0,
                 .dur = 40.0,
                 .is_async = true},
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 2,
                 .tid = 0,
                 .name = "AllReduce_DMA",
                 .ts = 300.0,
                 .dur = 30.0,
                 .is_async = true},
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(4));

  EXPECT_EQ(groups[0].name, "Async Streams");
  EXPECT_EQ(groups[0].parent_index, -1);
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2, 3));

  // Named async tracks are grouped alphabetically by track name.
  EXPECT_EQ(groups[1].name, "AllReduce_DMA");
  EXPECT_EQ(groups[1].parent_index, 0);

  EXPECT_EQ(groups[2].name, "MemcpyD2H");
  EXPECT_EQ(groups[2].parent_index, 0);

  EXPECT_EQ(groups[3].name, "MemcpyH2D");
  EXPECT_EQ(groups[3].parent_index, 0);

  // Verify no raw sync thread (e.g. "Thread 5" or "Thread 0") was created.
  for (size_t i = 1; i < groups.size(); ++i) {
    EXPECT_NE(groups[i].name, "Thread 5");
    EXPECT_NE(groups[i].name, "Thread 0");
  }
}

TEST_F(DataProviderTest, MixedSyncAndAsyncOnTpuDevice) {
  // A TPU device row with both synchronous compute threads and async DMA/ICI
  // tracks.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "host1 /device:TPU:0"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      CreateThreadEvent(1, 2, "XLA Modules"),
      CreateCompleteEvent(1, 1, "op_matmul", 100.0, 50.0),
      CreateCompleteEvent(1, 2, "module_0", 100.0, 500.0),
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 1,
                 .tid = 0,
                 .name = "MemcpyH2D",
                 .ts = 50.0,
                 .dur = 30.0,
                 .is_async = true},
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 1,
                 .tid = 0,
                 .name = "ICI Transfer",
                 .ts = 150.0,
                 .dur = 80.0,
                 .is_async = true},
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(5));

  // TPU device process is default-expanded and tracks hostname subtitle.
  EXPECT_EQ(groups[0].name, "host1 /device:TPU:0");
  EXPECT_EQ(groups[0].subtitle, "host1");
  EXPECT_TRUE(groups[0].expanded);
  EXPECT_TRUE(groups[0].has_children);
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2, 3, 4));
  EXPECT_GE(groups[0].level_count, 4);

  // Sync threads appear first, sorted by CompareThreadsForSort ("XLA Modules"
  // before "XLA Ops").
  EXPECT_EQ(groups[1].name, "XLA Modules");
  EXPECT_EQ(groups[1].parent_index, 0);
  EXPECT_TRUE(groups[1].expanded);

  EXPECT_EQ(groups[2].name, "XLA Ops");
  EXPECT_EQ(groups[2].parent_index, 0);
  EXPECT_TRUE(groups[2].expanded);

  // Named async tracks appear next in alphabetical order.
  EXPECT_EQ(groups[3].name, "ICI Transfer");
  EXPECT_EQ(groups[3].parent_index, 0);
  EXPECT_TRUE(groups[3].expanded);

  EXPECT_EQ(groups[4].name, "MemcpyH2D");
  EXPECT_EQ(groups[4].parent_index, 0);
  EXPECT_TRUE(groups[4].expanded);
}

TEST_F(DataProviderTest, MixedSyncAndAsyncOnHostProcessDefaultCollapsed) {
  // A non-device (host) process that is not the first process.
  // Both processes have async events, so priorities tie and sort_index
  // determines order. Device process (PID 1) sorts first and is expanded. Host
  // process (PID 2) sorts second and defaults to collapsed even with mixed
  // tracks.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateProcessSortIndexEvent(1, "1"),
      CreateCompleteEvent(1, 10, "TpuOp", 10.0, 20.0),
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 1,
                 .tid = 0,
                 .name = "MemcpyH2D",
                 .ts = 10.0,
                 .dur = 20.0,
                 .is_async = true},

      CreateProcessEvent(2, "Host Process"),
      CreateProcessSortIndexEvent(2, "2"),
      CreateThreadEvent(2, 10, "Engine Thread"),
      CreateCompleteEvent(2, 10, "EngineOp", 100.0, 50.0),
      TraceEvent{.ph = Phase::kComplete,
                 .pid = 2,
                 .tid = 0,
                 .name = "Background Upload",
                 .ts = 120.0,
                 .dur = 40.0,
                 .is_async = true},
  };

  data_provider_.ProcessTraceEvents(ParsedTraceEvents{.flame_events = events},
                                    timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(6));

  // Process 1 (/device:TPU:0, first process -> expanded)
  EXPECT_EQ(groups[0].name, "/device:TPU:0");
  EXPECT_TRUE(groups[0].expanded);
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));

  // Process 2 is Host Process, not a device track and not first -> collapsed by
  // default!
  EXPECT_EQ(groups[3].name, "Host Process");
  EXPECT_FALSE(groups[3].expanded);
  EXPECT_TRUE(groups[3].has_children);
  EXPECT_THAT(groups[3].child_indices, ElementsAre(4, 5));

  // Both sync and async tracks are present under Process 2.
  EXPECT_EQ(groups[4].name, "Engine Thread");
  EXPECT_EQ(groups[4].parent_index, 3);

  EXPECT_EQ(groups[5].name, "Background Upload");
  EXPECT_EQ(groups[5].parent_index, 3);
}

TEST_F(DataProviderTest, EmptyAndEdgeCaseTracks) {
  // Process with a 0-event known sync thread and a counter track.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Edge Case Process"),
      CreateThreadEvent(1, 10, "Idle Worker Thread"),  // 0 flame events
  };
  const std::vector<CounterEvent> counters = {
      CreateCounterEvent(1, "Memory Usage", {100.0, 200.0}, {1.0, 2.0}),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events, .counter_events = counters},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));

  EXPECT_EQ(groups[0].name, "Edge Case Process");
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));

  // Counter track appears before thread tracks
  EXPECT_EQ(groups[1].name, "Memory Usage");
  EXPECT_EQ(groups[1].parent_index, 0);

  // 0-event thread still appears because of metadata thread_name
  EXPECT_EQ(groups[2].name, "Idle Worker Thread");
  EXPECT_EQ(groups[2].parent_index, 0);
}

TEST_F(DataProviderTest, MpmdTraceFiltersEmptyNonPrimaryTracks) {
  // In an MPMD trace, empty non-primary tracks are filtered out while primary
  // tracks are kept.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "MPMD Process"),
      CreateThreadEvent(1, 10, "Idle NonPrimary"),  // 0 events -> filtered out
      CreateThreadEvent(
          1, 20, "XLA Modules"),  // 0 events -> kept because primary MPMD track
      CreateThreadEvent(1, 30, "Active Thread"),
      CreateCompleteEvent(1, 30, "ActiveOp", 100.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events, .mpmd_pipeline_view = true},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));

  EXPECT_EQ(groups[0].name, "MPMD Process");
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));

  // "Active Thread" kept because it has events
  EXPECT_EQ(groups[1].name, "Active Thread");
  EXPECT_EQ(groups[1].parent_index, 0);

  // "XLA Modules" kept despite 0 events
  EXPECT_EQ(groups[2].name, "XLA Modules");
  EXPECT_EQ(groups[2].parent_index, 0);
}

TEST_F(
    DataProviderTest,
    MpmdTrace_KeepsEmptyTrack_WhenThreadNameIsXlaModules_WithoutXlaModulesTids) {  // NOLINT(whitespace/line_length)
  // In an MPMD trace with an empty track whose thread name is "XLA Modules",
  // but xla_modules_tids does NOT contain this tid (no complete event was
  // parsed on it). Thread 10 is named "XLA Modules", but thread 20 is also
  // named "XLA Modules", causing xla_modules_tids[1] to store 20 instead of 10.
  // With '||', thread 10 is kept because thread_name == kXlaModules.
  // If mutated to '&&', thread 10 is dropped because it_xla_tid->second == tid
  // is false.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "MPMD Process"),
      CreateThreadEvent(1, 10, "XLA Modules"),
      CreateThreadEvent(1, 20, "XLA Modules"),
      CreateCompleteEvent(1, 20, "ActiveModuleOp", 100.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events, .mpmd_pipeline_view = true},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));

  EXPECT_EQ(groups[0].name, "MPMD Process");
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));

  // Thread 10 ("XLA Modules") kept despite being empty and tid !=
  // it_xla_tid->second.
  EXPECT_EQ(groups[1].name, "XLA Modules");
  EXPECT_EQ(groups[1].parent_index, 0);

  // Thread 20 ("XLA Modules") kept because it has active events.
  EXPECT_EQ(groups[2].name, "XLA Modules");
  EXPECT_EQ(groups[2].parent_index, 0);
}

TEST_F(
    DataProviderTest,
    MpmdTrace_KeepsEmptyTrack_WhenTidInXlaModulesTids_EvenIfThreadNameIsNotXlaModules) {  // NOLINT(whitespace/line_length)
  // In an MPMD trace with an empty track whose tid is in xla_modules_tids,
  // but its thread name is NOT "XLA Modules" (e.g. "Custom Engine").
  // Thread 10 is initially registered as "XLA Modules" (setting
  // xla_modules_tids[1] = 10), and subsequently named "Custom Engine". With
  // '||', thread 10 is kept because it_xla_tid->second == tid. If mutated to
  // '&&', thread 10 is dropped because thread_name == kXlaModules is false.
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "MPMD Process"),
      CreateThreadEvent(1, 10, "XLA Modules"),
      CreateThreadEvent(1, 10, "Custom Engine"),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events, .mpmd_pipeline_view = true},
      timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(2));

  EXPECT_EQ(groups[0].name, "MPMD Process");
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1));

  // Thread 10 ("Custom Engine") kept because tid is in xla_modules_tids.
  EXPECT_EQ(groups[1].name, "Custom Engine");
  EXPECT_EQ(groups[1].parent_index, 0);
}

TEST_F(DataProviderTest, V1Parity_ProcessSortIndexNumericOrdering) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Pos10"),
      CreateProcessSortIndexEvent(1, "10"),
      CreateCompleteEvent(1, 1, "Task"),

      CreateProcessEvent(2, "DefaultZero_B"),
      CreateCompleteEvent(2, 1, "Task"),

      CreateProcessEvent(4, "ExplicitZero_A"),
      CreateProcessSortIndexEvent(4, "0"),
      CreateCompleteEvent(4, 1, "Task"),

      CreateProcessEvent(5, "Pos1"),
      CreateProcessSortIndexEvent(5, "1"),
      CreateCompleteEvent(5, 1, "Task"),

      CreateProcessEvent(6, "Pos701"),
      CreateProcessSortIndexEvent(6, "701"),
      CreateCompleteEvent(6, 1, "Task"),
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Expected process order:
  // 0: "DefaultZero_B", "ExplicitZero_A" (alphabetical tie-breaker: 'D' < 'E')
  // 1: "Pos1"
  // 10: "Pos10"
  // 701: "Pos701"
  std::vector<std::string> process_names;
  for (const auto& group : data.groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      process_names.push_back(group.name);
    }
  }
  EXPECT_THAT(process_names, ElementsAre("DefaultZero_B", "ExplicitZero_A",
                                         "Pos1", "Pos10", "Pos701"));
}

TEST_F(DataProviderTest, V1Parity_AsyncEventsDoNotScrambleProcessOrder) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 1, "Compute"),
      CreateCompleteEvent(1, 1, "Step"),

      CreateProcessEvent(2, "host:0 /device:TPU:1"),
      CreateThreadEvent(2, 1, "Device DMA"),
      {
          .ph = Phase::kComplete,
          .pid = 2,
          .tid = 1,
          .name = "dma_op",
          .ts = 10.0,
          .dur = 10.0,
          .is_async = true,
      },

      CreateProcessEvent(3, "host:0 /device:TPU:2"),
      CreateThreadEvent(3, 1, "Compute"),
      CreateCompleteEvent(3, 1, "Step"),

      CreateProcessEvent(4, "host:0 /device:TPU:3"),
      CreateThreadEvent(4, 1, "Async XLA Ops"),
      {
          .ph = Phase::kComplete,
          .pid = 4,
          .tid = 1,
          .name = "async_op",
          .ts = 10.0,
          .dur = 10.0,
          .is_async = true,
      },
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  std::vector<std::string> process_names;
  for (const auto& group : data.groups) {
    if (group.nesting_level == kProcessNestingLevel) {
      process_names.push_back(group.name);
    }
  }
  EXPECT_THAT(process_names,
              ElementsAre("host:0 /device:TPU:0", "host:0 /device:TPU:1",
                          "host:0 /device:TPU:2", "host:0 /device:TPU:3"));
}

TEST_F(DataProviderTest, V1Parity_ChildTracks_CountersBeforeThreads) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "TPU Core 0"),
      CreateThreadEvent(1, 10, "Compute Thread"),
      CreateCompleteEvent(1, 10, "MatMul"),
  };
  const std::vector<CounterEvent> counter_events = {
      CreateCounterEvent(1, "HBM Bandwidth", {0.0, 10.0}, {100.0, 200.0}),
      CreateCounterEvent(1, "Duty Cycle", {0.0, 10.0}, {50.0, 60.0}),
  };

  data_provider_.ProcessTraceEvents({events, counter_events}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Child tracks under "TPU Core 0":
  // Counters first (Duty Cycle, HBM Bandwidth alphabetically), then
  // threads (Compute Thread)
  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "TPU Core 0");
  EXPECT_EQ(data.groups[1].name, "Duty Cycle");
  EXPECT_EQ(data.groups[1].type, Group::Type::kCounter);
  EXPECT_EQ(data.groups[2].name, "HBM Bandwidth");
  EXPECT_EQ(data.groups[2].type, Group::Type::kCounter);
  EXPECT_EQ(data.groups[3].name, "Compute Thread");
  EXPECT_EQ(data.groups[3].type, Group::Type::kFlame);
}

TEST_F(DataProviderTest,
       V1Parity_TPUChildTracks_StandardThreadsBeforeAsyncTracks) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      // Standard sync threads: Steps, XLA Modules, XLA Ops
      CreateThreadEvent(1, 1, "Steps"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateCompleteEvent(1, 1, "0"),

      CreateThreadEvent(1, 2, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      CreateCompleteEvent(1, 2, "module_0"),

      CreateThreadEvent(1, 3, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      CreateCompleteEvent(1, 3, "op_0"),

      // Async events creating named async tracks: "Memcpy", "ICI"
      {
          .ph = Phase::kComplete,
          .pid = 1,
          .tid = 10,
          .name = "Memcpy",
          .ts = 10.0,
          .dur = 20.0,
          .is_async = true,
      },
      {
          .ph = Phase::kComplete,
          .pid = 1,
          .tid = 11,
          .name = "ICI",
          .ts = 15.0,
          .dur = 20.0,
          .is_async = true,
      },
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  // Child track order:
  // Standard sync threads: Steps (1), XLA Modules (2), XLA Ops (3)
  // Named async tracks: ICI, Memcpy (sorted by name)
  ASSERT_THAT(data.groups, SizeIs(6));
  EXPECT_EQ(data.groups[0].name, "host:0 /device:TPU:0");
  EXPECT_EQ(data.groups[1].name, "Steps");
  EXPECT_EQ(data.groups[2].name, "XLA Modules");
  EXPECT_EQ(data.groups[3].name, "XLA Ops");
  EXPECT_EQ(data.groups[4].name, "ICI");
  EXPECT_EQ(data.groups[5].name, "Memcpy");
}

TEST_F(DataProviderTest, V1Parity_HostThreadsAlphabeticalWhenUnindexed) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Host Process"),
      CreateThreadEvent(1, 100, "Zebra Worker"),
      CreateCompleteEvent(1, 100, "Task"),

      CreateThreadEvent(1, 20, "Alpha Worker"),
      CreateCompleteEvent(1, 20, "Task"),

      CreateThreadEvent(1, 5, "Beta Worker"),
      CreateCompleteEvent(1, 5, "Task"),
  };

  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();

  ASSERT_THAT(data.groups, SizeIs(4));
  EXPECT_EQ(data.groups[0].name, "Host Process");
  EXPECT_EQ(data.groups[1].name, "Alpha Worker");
  EXPECT_EQ(data.groups[2].name, "Beta Worker");
  EXPECT_EQ(data.groups[3].name, "Zebra Worker");
}

TEST_F(DataProviderTest, SyncProcessWithAsyncEventsRetainsOriginalTids) {
  const std::vector<TraceEvent> events = {{.ph = Phase::kComplete,
                                           .pid = 1,
                                           .tid = 101,
                                           .name = "AsyncOp",
                                           .ts = 100.0,
                                           .dur = 50.0,
                                           .is_async = true}};
  data_provider_.ProcessTraceEvents({events, {}}, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(2));
  EXPECT_EQ(data.groups[1].tid, 101);
  EXPECT_LT(data.groups[1].tid, 0x8000000000000000ULL);
}

TEST_F(DataProviderTest, ProcessTraceEventIgnoresOverflowLevel) {
  std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process_1"),
      CreateMetadataEvent(std::string(kProcessName), 2, 0, "Process_2"),
      CreateMetadataEvent(std::string(kThreadName), 2, 201, "Thread_201"),
      CreateMetadataEvent(std::string(kThreadName), 2, 202, "Thread_202"),
      CreateMetadataEvent(std::string(kThreadName), 2, 203, "Thread_203"),
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 201,
       .name = "MaxValidEvent",
       .ts = 1000.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 202,
       .name = "OverflowEvent65535",
       .ts = 1000.0,
       .dur = 100.0},
      {.ph = Phase::kComplete,
       .pid = 2,
       .tid = 203,
       .name = "OverflowEvent65536",
       .ts = 1000.0,
       .dur = 100.0}};

  std::vector<CounterEvent> counters;
  counters.reserve(65534);
  for (int i = 0; i < 65534; ++i) {
    CounterEvent counter;
    counter.pid = 1;
    counter.name = absl::StrCat("Counter_", i);
    counters.push_back(std::move(counter));
  }

  data_provider_.ProcessTraceEvents({events, counters}, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(data.entry_levels, ElementsAre(65534));
}

TEST_F(DataProviderTest, CounterTrackPreservesPid) {
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 42, 0, "Process_42"),
  };
  const std::vector<CounterEvent> counter_events = {
      {.pid = 42,
       .name = "CounterTrack",
       .timestamps = {100.0},
       .values = {10.0}},
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events,
                        .counter_events = counter_events},
      timeline_);
  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const auto it = absl::c_find_if(
      groups, [](const Group& g) { return g.type == Group::Type::kCounter; });
  ASSERT_NE(it, groups.end());
  EXPECT_EQ(it->pid, 42);
}

TEST_F(DataProviderTest, CsrLevelSortingWithEqualTimestampsAndEmptyLevels) {
  // Pass NegDurB before ZeroDurA to verify that PackTraceEvents and CSR layout
  // order by start time ascending and duration descending when timestamps are
  // equal.
  const std::vector<TraceEvent> events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "P1"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "T10"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "NegDurB",
       .ts = 100.0,
       .dur = -1.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "ZeroDurA",
       .ts = 100.0,
       .dur = 0.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "LateEvent",
       .ts = 200.0,
       .dur = 10.0},
  };
  const std::vector<CounterEvent> counter_events = {
      {.pid = 1,
       .name = "CounterTrack",
       .timestamps = {100.0},
       .values = {10.0}},
  };
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = events,
                        .counter_events = counter_events},
      timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  const absl::Span<const int> lvl0 = data.level_events(0);
  EXPECT_TRUE(lvl0.empty());

  const absl::Span<const int> lvl1 = data.level_events(1);
  ASSERT_EQ(lvl1.size(), 3);
  EXPECT_EQ(data.GetEntryName(lvl1[0]), "ZeroDurA");
  EXPECT_EQ(data.GetEntryName(lvl1[1]), "NegDurB");
  EXPECT_EQ(data.GetEntryName(lvl1[2]), "LateEvent");
  EXPECT_EQ(data.entry_total_times[lvl1[0]], 0.0);
  EXPECT_EQ(data.entry_total_times[lvl1[1]], -1.0);
  EXPECT_EQ(data.entry_total_times[lvl1[2]], 10.0);
}

TEST_F(DataProviderTest, NegativeLevelDroppedSafelyWithoutOverflow) {
  FlameChartTimelineData data;
  TraceEvent event{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 1,
      .name = "NegativeLevelEvent",
      .ts = 100.0,
      .dur = 50.0,
  };
  internal::AppendTraceEventForTesting(&event, -1, data);
  EXPECT_TRUE(data.entry_levels.empty());
  EXPECT_TRUE(data.entry_start_times.empty());
  EXPECT_TRUE(data.interned_string_pool.empty());

  internal::AppendTraceEventForTesting(&event, 0, data);
  ASSERT_EQ(data.entry_levels.size(), 1);
  EXPECT_EQ(data.entry_levels[0], 0);
  EXPECT_EQ(data.GetEntryName(0), "NegativeLevelEvent");
}

TEST_F(DataProviderTest,
       CachedThreadTrackMatchesUncachedAcrossTraceInformations) {
  const TraceEvent e0{
      .ph = Phase::kComplete,
      .event_id = 1001,
      .pid = 1,
      .tid = 10,
      .name = "parent_op",
      .ts = 100.0,
      .dur = 100.0,
      .flow_id = 9001,
      .args = {{std::string(kHloOp), "fusion_parent"},
               {std::string(kHloModule), "mod_a"},
               {std::string(kHloModuleId), "1"},
               {"custom_key", "custom_val"}},
      .serial = 101,
      .group_id = 5,
      .has_flow_id = true,
      .has_serial = true,
      .has_group_id = true,
  };
  const TraceEvent e1{
      .ph = Phase::kComplete,
      .event_id = 1002,
      .pid = 1,
      .tid = 10,
      .name = "child_op_1",
      .ts = 110.0,
      .dur = 30.0,
      .args = {{std::string(kHloOp), "fusion_child"},
               {std::string(kHloModule), "mod_b"}},
      .group_id = 5,
      .has_group_id = true,
  };
  const TraceEvent e2{
      .ph = Phase::kComplete,
      .event_id = 1003,
      .pid = 1,
      .tid = 10,
      .name = "child_op_2",
      .ts = 150.0,
      .dur = 20.0,
      .serial = 202,
      .group_id = 6,
      .has_serial = true,
      .has_group_id = true,
  };
  const TraceEvent e3{
      .ph = Phase::kComplete,
      .event_id = 1004,
      .pid = 1,
      .tid = 10,
      .name = "parent_op",
      .ts = 220.0,
      .dur = 40.0,
      .flow_id = 9002,
      .has_flow_id = true,
  };
  const std::vector<const TraceEvent*> events = {&e0, &e1, &e2, &e3};

  FlameChartTimelineData uncached;
  internal::AppendThreadTrackForTesting(events, kXlaOps, /*start_level=*/0,
                                        internal::TrackCacheMode::kDirect,
                                        /*preseed=*/{}, uncached);

  FlameChartTimelineData cached;
  internal::AppendThreadTrackForTesting(
      events, kXlaOps, /*start_level=*/0, internal::TrackCacheMode::kUseCache,
      /*preseed=*/{"pre_x", "pre_y", "pre_z"}, cached);

  ASSERT_THAT(
      cached,
      AllOf(Field(&FlameChartTimelineData::entry_start_times, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_total_times, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_self_times, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_levels, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_name_indices, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_hlo_op_indices, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_hlo_module_indices, SizeIs(4)),
            Field(&FlameChartTimelineData::entry_names, IsEmpty()),
            Field(&FlameChartTimelineData::entry_event_ids, SizeIs(4))));

  ASSERT_GE(cached.interned_string_pool.size(), 4u);
  EXPECT_EQ(cached.interned_string_pool[1], "pre_x");
  EXPECT_EQ(cached.interned_string_pool[2], "pre_y");
  EXPECT_EQ(cached.interned_string_pool[3], "pre_z");

  EXPECT_THAT(cached.entry_start_times,
              ElementsAreArray(uncached.entry_start_times));
  EXPECT_THAT(cached.entry_total_times,
              ElementsAreArray(uncached.entry_total_times));
  EXPECT_THAT(cached.entry_self_times, ElementsAre(50.0, 30.0, 20.0, 40.0));
  EXPECT_THAT(cached.entry_levels, ElementsAre(0, 1, 1, 0));
  EXPECT_THAT(cached.entry_event_ids,
              ElementsAreArray(uncached.entry_event_ids));
  EXPECT_THAT(GetEntryNames(cached), ElementsAreArray(GetEntryNames(uncached)));

  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NE(cached.entry_name_indices[i], uncached.entry_name_indices[i]);
    EXPECT_NE(cached.entry_hlo_op_indices[i], uncached.entry_hlo_op_indices[i]);
    EXPECT_NE(cached.entry_hlo_module_indices[i],
              uncached.entry_hlo_module_indices[i]);
    EXPECT_EQ(cached.interned_string_pool[cached.entry_name_indices[i]],
              uncached.interned_string_pool[uncached.entry_name_indices[i]]);
    EXPECT_EQ(cached.GetEntryHloOp(i), uncached.GetEntryHloOp(i));
    EXPECT_EQ(cached.GetEntryHloModule(i), uncached.GetEntryHloModule(i));
    EXPECT_EQ(cached.GetEntryArgs(i), uncached.GetEntryArgs(i));
    EXPECT_DOUBLE_EQ(cached.GetEntrySelfTime(i), uncached.GetEntrySelfTime(i));
  }

  EXPECT_EQ(cached.non_zero_uids_by_event_index,
            uncached.non_zero_uids_by_event_index);
  EXPECT_EQ(cached.flow_ids_by_event_index, uncached.flow_ids_by_event_index);
  EXPECT_EQ(cached.sparse_entry_group_ids, uncached.sparse_entry_group_ids);
  EXPECT_EQ(cached.sparse_entry_args, uncached.sparse_entry_args);
}

TEST_F(DataProviderTest, CachedThreadTrackOffsetsLevelsAndSparseIndices) {
  FlameChartTimelineData data;
  const TraceEvent prefix_event{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 1,
      .name = "prefix_op",
      .ts = 10.0,
      .dur = 5.0,
  };
  internal::AppendTraceEventForTesting(&prefix_event, /*level=*/0, data);
  ASSERT_EQ(data.entry_start_times.size(), 1u);

  const TraceEvent parent_event{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 2,
      .name = "cached_parent",
      .ts = 100.0,
      .dur = 100.0,
      .flow_id = 555,
      .args = {{"k", "v"}},
      .serial = 77,
      .group_id = 11,
      .has_flow_id = true,
      .has_serial = true,
      .has_group_id = true,
  };
  const TraceEvent child_event{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 2,
      .name = "cached_child",
      .ts = 120.0,
      .dur = 30.0,
      .group_id = 11,
      .has_group_id = true,
  };
  internal::AppendThreadTrackForTesting(
      {&parent_event, &child_event}, "Stream 0", /*start_level=*/5,
      internal::TrackCacheMode::kUseCache, /*preseed=*/{"seed"}, data);

  EXPECT_THAT(data.entry_levels, ElementsAre(0, 5, 6));
  EXPECT_EQ(data.non_zero_uids_by_event_index.Find(1), 77u);
  EXPECT_THAT(data.flow_ids_by_event_index, Contains(Pair(1, 555u)));
  EXPECT_EQ(data.sparse_entry_group_ids.Find(0), std::nullopt);
  EXPECT_EQ(data.sparse_entry_group_ids.Find(1), 11);
  EXPECT_EQ(data.sparse_entry_group_ids.Find(2), 11);
  ASSERT_TRUE(data.sparse_entry_args.contains(1));
  EXPECT_EQ(data.sparse_entry_args.at(1).at("k"), "v");
}

TEST_F(DataProviderTest, CachedThreadTrackDroppedBeyondLevelCap) {
  FlameChartTimelineData data;
  const TraceEvent e1{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 2,
      .name = "dropped_1",
      .ts = 100.0,
      .dur = 50.0,
  };
  const TraceEvent e2{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 2,
      .name = "dropped_2",
      .ts = 110.0,
      .dur = 20.0,
  };
  internal::AppendThreadTrackForTesting({&e1, &e2}, "Stream 0",
                                        /*start_level=*/65535,
                                        internal::TrackCacheMode::kUseCache,
                                        /*preseed=*/{}, data);
  EXPECT_THAT(data.entry_start_times, IsEmpty());
  EXPECT_THAT(data.entry_levels, IsEmpty());
  EXPECT_THAT(data.entry_name_indices, IsEmpty());
  EXPECT_THAT(data.entry_hlo_op_indices, IsEmpty());
  EXPECT_THAT(data.entry_hlo_module_indices, IsEmpty());
  EXPECT_EQ(data.dropped_level_cap_events, 2u);
}

TEST_F(DataProviderTest, TableInternerTakePoolResetsViaTwoPassAppend) {
  const TraceEvent e1{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 10,
      .name = "op_one",
      .ts = 100.0,
      .dur = 20.0,
      .args = {{std::string(kHloOp), "fusion_one"},
               {std::string(kHloModule), "mod_one"},
               {std::string(kHloModuleId), "1"}},
  };
  const TraceEvent e2{
      .ph = Phase::kComplete,
      .pid = 1,
      .tid = 10,
      .name = "op_two",
      .ts = 150.0,
      .dur = 20.0,
      .args = {{std::string(kHloOp), "fusion_two"},
               {std::string(kHloModule), "mod_two"},
               {std::string(kHloModuleId), "2"}},
  };

  FlameChartTimelineData uncached;
  internal::AppendThreadTrackForTesting({&e1, &e2}, kXlaOps, /*start_level=*/0,
                                        internal::TrackCacheMode::kDirect,
                                        /*preseed=*/{}, uncached);
  EXPECT_THAT(uncached.interned_string_pool,
              ElementsAre("", "op_one", "op_two"));
  EXPECT_THAT(uncached.entry_name_indices, ElementsAre(1u, 2u));
  EXPECT_THAT(uncached.hlo_op_table,
              ElementsAre("", "fusion_one", "fusion_two"));
  EXPECT_THAT(uncached.entry_hlo_op_indices, ElementsAre(1u, 2u));
  EXPECT_THAT(uncached.hlo_module_table,
              ElementsAre("", "mod_one(1)", "mod_two(2)"));
  EXPECT_THAT(uncached.entry_hlo_module_indices, ElementsAre(1u, 2u));

  FlameChartTimelineData cached;
  internal::AppendThreadTrackForTesting({&e1, &e2}, kXlaOps, /*start_level=*/0,
                                        internal::TrackCacheMode::kUseCache,
                                        /*preseed=*/{}, cached);
  EXPECT_THAT(cached.interned_string_pool, ElementsAre("", "op_one", "op_two"));
  EXPECT_THAT(cached.entry_name_indices, ElementsAre(1u, 2u));
  EXPECT_THAT(cached.hlo_op_table, ElementsAre("", "fusion_one", "fusion_two"));
  EXPECT_THAT(cached.entry_hlo_op_indices, ElementsAre(1u, 2u));
  EXPECT_THAT(cached.hlo_module_table,
              ElementsAre("", "mod_one(1)", "mod_two(2)"));
  EXPECT_THAT(cached.entry_hlo_module_indices, ElementsAre(1u, 2u));

  // Verify uncached preseed offsets and "Source code" HLO op derivation from
  // overlapping "XLA Ops" spans.
  FlameChartTimelineData uncached_seeded;
  internal::AppendThreadTrackForTesting({&e1}, kXlaOps, /*start_level=*/0,
                                        internal::TrackCacheMode::kDirect,
                                        /*preseed=*/{"pre_u"}, uncached_seeded);
  EXPECT_THAT(uncached_seeded.entry_name_indices, ElementsAre(2u));

  ParsedTraceEvents src_trace;
  src_trace.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 10, std::string(kXlaOps)),
      CreateThreadEvent(1, 11, "Source code"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "xla_op_span",
       .ts = 100.0,
       .dur = 50.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 11,
       .name = "file.py:42",
       .ts = 110.0,
       .dur = 10.0},
  };
  data_provider_.ProcessTraceEvents(src_trace, timeline_);
  EXPECT_EQ(timeline_.timeline_data().GetEntryHloOp(1), "xla_op_span");
}

TEST_F(DataProviderTest,
       AppendEventToTimelineDataColumnarFastPathReconstructsArgs) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101,
                          std::string(kXlaOps)),
      CreateMetadataEvent(std::string(kThreadName), 1, 102,
                          std::string(kXlaModules)),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 102,
       .name = "jit_train(42)",
       .ts = 50.0,
       .dur = 200.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "fusion.1",
       .ts = 100.0,
       .dur = 50.0,
       .serial = 98765,
       .group_id = 7,
       .has_serial = true,
       .has_group_id = true},
  };

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(data.sparse_entry_args, IsEmpty());
  ASSERT_EQ(data.total_events(), 2u);

  int op_idx = data.GetEntryName(0) == "fusion.1" ? 0 : 1;
  EXPECT_TRUE(data.HasEntryArgs(op_idx));
  const auto args = data.GetEntryArgs(op_idx);
  EXPECT_EQ(args.at("uid"), "98765");
  EXPECT_EQ(args.at("group_id"), "7");
  EXPECT_EQ(args.at(std::string(kHloOp)), "fusion.1");
  EXPECT_EQ(args.at(std::string(kHloModule)), "jit_train(42)");
}
TEST_F(DataProviderTest, SelectedEventSurvivesProcessTraceEventsUpdate) {
  ParsedTraceEvents initial_events;
  initial_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread 1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "op_alpha",
       .ts = 10.0,
       .dur = 20.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "op_beta",
       .ts = 50.0,
       .dur = 40.0},
  };
  data_provider_.ProcessTraceEvents(initial_events, timeline_);

  ASSERT_EQ(timeline_.timeline_data().total_events(), 2u);
  const int initial_beta_idx =
      timeline_.timeline_data().GetEntryName(0) == "op_beta" ? 0 : 1;
  ASSERT_EQ(timeline_.timeline_data().GetEntryName(initial_beta_idx),
            "op_beta");
  timeline_.RevealEvent(initial_beta_idx);
  ASSERT_EQ(timeline_.selected_event_index(), initial_beta_idx);

  ParsedTraceEvents updated_events;
  updated_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "Thread 1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "op_zero",
       .ts = 1.0,
       .dur = 5.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "op_alpha",
       .ts = 10.0,
       .dur = 20.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "op_beta",
       .ts = 50.0,
       .dur = 40.0},
  };
  data_provider_.ProcessTraceEvents(updated_events, timeline_);

  const int new_selected_idx = timeline_.selected_event_index();
  ASSERT_GE(new_selected_idx, 0);
  ASSERT_LT(new_selected_idx,
            static_cast<int>(timeline_.timeline_data().total_events()));
  EXPECT_EQ(timeline_.timeline_data().GetEntryName(new_selected_idx),
            "op_beta");
}

TraceEvent MakeSpan(Phase ph, EventId event_id, ProcessId pid, ThreadId tid,
                    absl::string_view name, Microseconds ts, Microseconds dur) {
  return {.ph = ph,
          .event_id = event_id,
          .pid = pid,
          .tid = tid,
          .name = std::string(name),
          .ts = ts,
          .dur = dur};
}

void ExpectTimelineDataMatches(const FlameChartTimelineData& actual,
                               const FlameChartTimelineData& expected,
                               Microseconds self_time_tolerance = 0.0) {
  ASSERT_EQ(actual.groups.size(), expected.groups.size());
  for (size_t i = 0; i < actual.groups.size(); ++i) {
    EXPECT_EQ(actual.groups[i].name, expected.groups[i].name);
    EXPECT_EQ(actual.groups[i].expanded, expected.groups[i].expanded);
    EXPECT_EQ(actual.groups[i].start_level, expected.groups[i].start_level);
    EXPECT_EQ(actual.groups[i].level_count, expected.groups[i].level_count);
  }
  EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
  EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
  EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
  if (self_time_tolerance > 0.0) {
    EXPECT_THAT(
        actual.entry_self_times,
        Pointwise(DoubleNear(self_time_tolerance), expected.entry_self_times));
  } else {
    EXPECT_EQ(actual.entry_self_times, expected.entry_self_times);
  }
  EXPECT_EQ(actual.entry_levels, expected.entry_levels);
  EXPECT_EQ(actual.entry_event_ids, expected.entry_event_ids);
  EXPECT_EQ(actual.level_offsets, expected.level_offsets);
  EXPECT_EQ(actual.level_event_indices, expected.level_event_indices);
  for (size_t i = 0; i < actual.total_events(); ++i) {
    EXPECT_EQ(actual.GetEntryArgs(i), expected.GetEntryArgs(i))
        << "Mismatch in entry args at index " << i << " ("
        << actual.GetEntryName(i) << ")";
  }
}

TEST_F(DataProviderTest, IncrementalLoadKeepsDerivedLineTracks) {
  constexpr ThreadId kDerivedThreadId = 0xDEADBEF2;
  ParsedTraceEvents batch;
  batch.flame_events = {
      CreateProcessEvent(1, "Device Process"),
      CreateThreadEvent(1, kDerivedThreadId, "Framework Ops"),
      MakeSpan(Phase::kComplete, 1, 1, kDerivedThreadId,
               "jvp(ragged_all_to_all_sc)", 100.0, 50.0),
  };
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.groups, SizeIs(2));
  EXPECT_EQ(data.groups[1].name, "Framework Ops");
  EXPECT_EQ(data.groups[1].tid, kDerivedThreadId);
  EXPECT_FALSE(data.groups[1].is_empty);
}

TEST_F(DataProviderTest, AppendTraceEventsIncrementalMatchesSinglePass) {
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 0, 1, 1, "jit_train(1)", 10.0, 90.0),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 0, 1, 2, "fusion.1", 20.0, 30.0),
  };

  ParsedTraceEvents batch2;
  batch2.flame_events = {
      CreateProcessEvent(2, "host:0 /device:TPU:1"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 2, 0, "2"),
      CreateThreadEvent(2, 1, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 2, 1, "1"),
      MakeSpan(Phase::kComplete, 0, 2, 1, "all-reduce.1", 5.0, 120.0),
  };

  ParsedTraceEvents combined;
  combined.flame_events.insert(combined.flame_events.end(),
                               batch1.flame_events.begin(),
                               batch1.flame_events.end());
  combined.flame_events.insert(combined.flame_events.end(),
                               batch2.flame_events.begin(),
                               batch2.flame_events.end());

  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(combined, single_timeline);

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  EXPECT_THAT(timeline_.timeline_data().groups, SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
  EXPECT_EQ(timeline_.visible_range(), single_timeline.visible_range());
}

TEST_F(DataProviderTest, OverlappingBatchPreservesFormattedHloModuleArg) {
  TraceEvent parent = MakeSpan(Phase::kComplete, 0, /*pid=*/1, /*tid=*/2,
                               "fusion.1", /*ts=*/10.0, /*dur=*/90.0);
  parent.args = {{"hlo_module", "jit_train"}, {"program_id", "42"}};

  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      parent,
  };

  ParsedTraceEvents batch2;
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 1, /*pid=*/1, /*tid=*/2, "add.1",
               /*ts=*/20.0, /*dur=*/30.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryArgs(0).at("hlo_module"),
            "jit_train(42)");

  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  ASSERT_EQ(timeline_.timeline_data().total_events(), 2u);
  EXPECT_EQ(timeline_.timeline_data().GetEntryArgs(0).at("hlo_module"),
            "jit_train(42)");
}

TEST_F(DataProviderTest,
       SourceCodeTrackRefreshesHloOpAndModuleAcrossIncrementalBatches) {
  TraceEvent explicit_source_span =
      MakeSpan(Phase::kComplete, /*event_id=*/101, /*pid=*/1, /*tid=*/3,
               "custom_kernel.py:12", /*ts=*/35.0, /*dur=*/5.0);
  explicit_source_span.args = {{"hlo_module", "explicit_mod"},
                               {"hlo_op", "explicit_op"}};

  // Batch 1 caches `Source code` entries before `XLA Modules` or `XLA Ops`
  // metadata and spans arrive.
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 3, "Source code"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      MakeSpan(Phase::kComplete, /*event_id=*/100, /*pid=*/1, /*tid=*/3,
               "train_step.py:42", /*ts=*/25.0, /*dur=*/10.0),
      explicit_source_span,
  };

  // Batch 2 delivers `XLA Modules` and `XLA Ops` for the already-cached
  // `Source code` timestamp window.
  ParsedTraceEvents batch2;
  batch2.flame_events = {
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, /*event_id=*/200, /*pid=*/1, /*tid=*/1,
               "jit_train(1)", /*ts=*/10.0, /*dur=*/190.0),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, /*event_id=*/300, /*pid=*/1, /*tid=*/2,
               "fusion.1", /*ts=*/20.0, /*dur=*/30.0),
  };

  // Batch 3 appends both a new `XLA Ops` span and a new `Source code` span in
  // one incremental call, exercising Pass 1b ordering (`XLA Ops` updated before
  // `Source code`).
  ParsedTraceEvents batch3;
  batch3.flame_events = {
      MakeSpan(Phase::kComplete, /*event_id=*/102, /*pid=*/1, /*tid=*/3,
               "train_step.py:88", /*ts=*/125.0, /*dur=*/10.0),
      MakeSpan(Phase::kComplete, /*event_id=*/301, /*pid=*/1, /*tid=*/2,
               "fusion.2", /*ts=*/120.0, /*dur=*/40.0),
  };

  ParsedTraceEvents combined;
  for (const ParsedTraceEvents* b : {&batch1, &batch2, &batch3}) {
    combined.flame_events.insert(combined.flame_events.end(),
                                 b->flame_events.begin(),
                                 b->flame_events.end());
  }

  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(combined, single_timeline);

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);

  const FlameChartTimelineData& mid_data = timeline_.timeline_data();
  int batch1_inferred_idx = -1;
  int batch1_explicit_idx = -1;
  for (size_t i = 0; i < timeline_.GetEntryCount(); ++i) {
    const absl::string_view name = timeline_.GetEventName(static_cast<int>(i));
    if (name == "train_step.py:42") {
      batch1_inferred_idx = static_cast<int>(i);
    } else if (name == "custom_kernel.py:12") {
      batch1_explicit_idx = static_cast<int>(i);
    }
  }
  ASSERT_GE(batch1_inferred_idx, 0);
  ASSERT_GE(batch1_explicit_idx, 0);
  const absl::string_view refreshed_mod =
      mid_data.GetEntryHloModule(static_cast<size_t>(batch1_inferred_idx));
  const absl::string_view refreshed_op =
      mid_data.GetEntryHloOp(static_cast<size_t>(batch1_inferred_idx));
  EXPECT_EQ(refreshed_mod, "jit_train(1)");
  EXPECT_EQ(refreshed_op, "fusion.1");

  const absl::string_view explicit_mod =
      mid_data.GetEntryHloModule(static_cast<size_t>(batch1_explicit_idx));
  const absl::string_view explicit_op =
      mid_data.GetEntryHloOp(static_cast<size_t>(batch1_explicit_idx));
  EXPECT_EQ(explicit_mod, "explicit_mod");
  EXPECT_EQ(explicit_op, "explicit_op");

  data_provider_.AppendTraceEventsIncremental(std::move(batch3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& final_data = timeline_.timeline_data();
  int batch3_source_idx = -1;
  for (size_t i = 0; i < timeline_.GetEntryCount(); ++i) {
    if (timeline_.GetEventName(static_cast<int>(i)) == "train_step.py:88") {
      batch3_source_idx = static_cast<int>(i);
      break;
    }
  }
  ASSERT_GE(batch3_source_idx, 0);
  const absl::string_view pass1b_mod =
      final_data.GetEntryHloModule(static_cast<size_t>(batch3_source_idx));
  const absl::string_view pass1b_op =
      final_data.GetEntryHloOp(static_cast<size_t>(batch3_source_idx));
  EXPECT_EQ(pass1b_mod, "jit_train(1)");
  EXPECT_EQ(pass1b_op, "fusion.2");
  ExpectTimelineDataMatches(final_data, single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ExtendsOpenSpansAcrossChunks) {
  // Single-pass reference:
  // - XLA Modules: jit_train(1) from ts=10.0, dur=290.0 (ends at 300.0)
  // - XLA Ops:
  //   - Level 0: while.747 from ts=10.0, dur=290.0 (ends at 300.0), id=9003
  //   - Level 1: region.15431 from ts=10.0, dur=290.0 (ends at 300.0), id=8003
  //   - Level 2: fusion.1 [20, 50], fusion.2 [120, 160], fusion.3 [220, 270]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 7003, 1, 1, "jit_train(1)", 10.0, 290.0),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 8003, 1, 2, "region.15431", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1: spans [10.0, 100.0] (open at 100.0 -> kDurationBegin with dur=90)
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 1, "jit_train(1)", 10.0, 90.0),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.15431", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
  };

  // Chunk 2: spans [10.0, 200.0] (still open at 200.0 -> kDurationBegin with
  // dur=190)
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 7002, 1, 1, "jit_train(1)", 10.0, 190.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "region.15431", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };

  // Chunk 3: closes at 300.0 -> kDurationEnd with dur=290
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7003, 1, 1, "jit_train(1)", 10.0, 290.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kDurationEnd, 8003, 1, 2, "region.15431", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  // After chunk 1: 4 entries total (jit_train(1), while.747, region.15431,
  // fusion.1).
  EXPECT_EQ(timeline_.timeline_data().total_events(), 4u);

  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  // After chunk 2: open spans extended in-place, only fusion.2 added -> 5
  // entries.
  EXPECT_EQ(timeline_.timeline_data().total_events(), 5u);

  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelRemovesAbandonedOpenSpan) {
  // Single-pass reference, without region.15431, which never closes:
  // - Level 0: while.747 [10, 300]
  // - Level 1: fusion.1 [20, 50], fusion.2 [120, 160], fusion.3 [220, 270]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.15431", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
  };
  // region.15431 loses its end marker and is cancelled.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8002, 1, 2, "region.15431", 10.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  // region.15431 is gone; fusion.2 is added.
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  // Like `FinishIncrementalTraceEvents()`.
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_DropsOpenSpansStillOpenAtStreamEnd) {
  // Single-pass reference, without while.747, which never closes.
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  // The preview of while.747 extends the time range.
  EXPECT_DOUBLE_EQ(timeline_.fetched_data_time_range().end(), 200.0);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
  // Without while.747, the time range ends with fusion.2.
  EXPECT_EQ(timeline_.fetched_data_time_range(), TimeRange(20.0, 160.0));
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelRemovesNestedAbandonedOpenSpans) {
  // Single-pass reference, without region.15431 and its child inner.1, which
  // never close:
  // - Level 0: while.747 [10, 300]
  // - Level 1: fusion.1 [20, 50], fusion.2 [120, 160], fusion.3 [220, 270]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // fusion.1 starts nested three levels deep, under while.747, region.15431
  // and inner.1.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.15431", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 15.0, 85.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
  };
  // region.15431 and inner.1 are both cancelled.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8002, 1, 2, "region.15431", 10.0, 100.0),
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 15.0, 95.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  // A cancel of a span that was never streamed is ignored.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 6001, 1, 2, "unknown.1", 5.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(4));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  // region.15431 and inner.1 are gone; fusion.2 is added.
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelZeroDurationOpenSpanLiftsChildren) {
  // Single-pass reference, without region.15431, which never closes:
  // - Level 0: while.747 [10, 300]
  // - Level 1: fusion.1 [20, 50], fusion.2 [120, 160], fusion.3 [220, 270]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // region.15431 opens exactly at the chunk boundary (100), so its preview has
  // zero duration and reserves its row: fusion.2 nests under it.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.15431", 100.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  // region.15431 never closes and is cancelled: fusion.2 moves up to level 1.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8002, 1, 2, "region.15431", 100.0,
               150.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelSpanInZeroDurationOpenSpan) {
  // Single-pass reference, without region.15431 and inner.1, which never
  // close:
  // - Level 0: while.747 [10, 300]
  // - Level 1: fusion.1 [20, 50], fusion.2 [130, 160], fusion.3 [220, 270]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 130.0, 30.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // region.15431 opens exactly at the chunk boundary (100), so its preview has
  // zero duration and reserves its row.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.15431", 100.0, 0.0),
  };
  // inner.1 opens in region.15431, after its zero-duration preview ends.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 120.0, 80.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 130.0, 30.0),
  };
  // Both never close and are cancelled: fusion.2 moves up to level 1, and
  // while.747 gets back the self time of both.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8002, 1, 2, "region.15431", 100.0,
               150.0),
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 120.0, 100.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 103, 1, 2, "fusion.3", 220.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelReturnsSelfTimeToClosedParent) {
  // Single-pass reference, without inner.1, which never closes:
  // - Level 0: while.747 [10, 300]
  // - Level 1: fusion.1 [20, 80], fusion.2 [120, 160]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 60.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // inner.1 is open in fusion.1, which is closed, under while.747, which is
  // open.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 60.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 30.0, 20.0),
  };
  // inner.1 is cancelled: its self time returns to fusion.1, not while.747.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 30.0, 20.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelRetiredZeroDurationOpenSpan) {
  // Single-pass reference, without inner.1, which never closes:
  // - Level 0: while.747 [10, 300]
  // - Level 1: region.1 [50, 110], fusion.2 [120, 160]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "region.1", 50.0, 60.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // inner.1 opens in region.1 exactly at the chunk boundary (100), so its
  // preview has zero duration.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.1", 50.0, 50.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  // region.1 closes, which retires inner.1 from reserving its row.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "region.1", 50.0, 60.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  // inner.1 is cancelled in a later slice.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 100.0, 10.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(4));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelChildOfRetiredZeroDurationOpenSpan) {
  // Single-pass reference, without inner.1 and its child leaf.1, which never
  // close:
  // - Level 0: while.747 [10, 300]
  // - Level 1: region.1 [50, 250]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 8003, 1, 2, "region.1", 50.0, 200.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // inner.1 opens in region.1 exactly at the chunk boundary (100), so its
  // preview has zero duration.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "region.1", 50.0, 50.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  // leaf.1 opens in inner.1, which takes its duration from its self time.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "region.1", 50.0, 150.0),
      MakeSpan(Phase::kDurationBegin, 6001, 1, 2, "leaf.1", 150.0, 50.0),
  };
  // region.1 closes, which retires inner.1.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 290.0),
      MakeSpan(Phase::kDurationEnd, 8003, 1, 2, "region.1", 50.0, 200.0),
  };
  // Both are cancelled: leaf.1 returns its self time to inner.1, not to
  // region.1, which never lent it.
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 100.0, 150.0),
      MakeSpan(Phase::kDurationCancel, 6002, 1, 2, "leaf.1", 150.0, 100.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(4));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

constexpr absl::string_view kDefaultTpuDeviceName = "/device:TPU:0";

// Appends `count` sequential complete spans to `events` starting at `start_ts`.
void AppendSpanSeries(std::vector<TraceEvent>& events, EventId base_id,
                      ProcessId pid, ThreadId tid, absl::string_view name,
                      int count, Microseconds start_ts = 0.0,
                      Microseconds step_ts = 2.0, Microseconds dur = 1.0) {
  events.reserve(events.size() + static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    events.push_back(
        MakeSpan(Phase::kComplete, base_id + static_cast<EventId>(i), pid, tid,
                 name, start_ts + static_cast<Microseconds>(i) * step_ts, dur));
  }
}

// Creates a trace batch initialized with a single process and thread track.
ParsedTraceEvents CreateSingleTrackBatch(ProcessId pid, ThreadId tid,
                                         absl::string_view thread_name,
                                         size_t reserved_events = 0) {
  ParsedTraceEvents batch;
  batch.flame_events.reserve(reserved_events + 2);
  batch.flame_events.push_back(CreateProcessEvent(pid, kDefaultTpuDeviceName));
  batch.flame_events.push_back(CreateThreadEvent(pid, tid, thread_name));
  return batch;
}

// Filler count above the per-track compaction threshold (262,144) to trigger
// compaction; callers assert `data_provider_.was_compacted()`.
constexpr int kCompactionFillerCount = 263000;

// Creates a single-track batch on `host:0 /device:TPU:0` /
// `Framework Name Scope` (pid 1, tid 2) populated with `leading_events`,
// `kCompactionFillerCount` 1-us filler spans starting at `filler_start_ts`,
// and `trailing_events`.
ParsedTraceEvents CreateCompactingTrackBatch(
    Microseconds filler_start_ts,
    std::initializer_list<TraceEvent> trailing_events = {},
    std::initializer_list<TraceEvent> leading_events = {}) {
  ParsedTraceEvents batch;
  batch.flame_events.reserve(2 + leading_events.size() +
                             kCompactionFillerCount + trailing_events.size());
  batch.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 2, "Framework Name Scope"));
  batch.flame_events.insert(batch.flame_events.end(), leading_events.begin(),
                            leading_events.end());
  AppendSpanSeries(batch.flame_events, /*base_id=*/10, /*pid=*/1, /*tid=*/2,
                   "filler", kCompactionFillerCount, filler_start_ts);
  batch.flame_events.insert(batch.flame_events.end(), trailing_events.begin(),
                            trailing_events.end());
  return batch;
}

// Runs a single-batch incremental load on `provider` and returns timeline data.
const FlameChartTimelineData& IngestSingleIncrementalBatch(
    DataProvider& provider, Timeline& timeline, ParsedTraceEvents batch) {
  provider.BeginIncrementalLoad(timeline);
  provider.AppendTraceEventsIncremental(std::move(batch), timeline);
  provider.FinishIncrementalLoad();
  return timeline.timeline_data();
}

// Returns the index of the first entry named `name` in `data`, if present.
std::optional<size_t> FindEntryIndexByName(const FlameChartTimelineData& data,
                                           absl::string_view name) {
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryName(i) == name) {
      return i;
    }
  }
  return std::nullopt;
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelReturnsSelfTimeToLaterClosedParent) {
  // open.1 [10, 200] gets no continuation, so its row is free from 200 on,
  // where fusion.1 [200, 300] takes it. inner.1 [200, 250], which never
  // closes, is nested in fusion.1, which open.1 only touches.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "open.1", 10.0, 190.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 200.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 200.0, 50.0),
  };
  // inner.1 is cancelled: its self time returns to fusion.1, not open.1.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 200.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  {
    const FlameChartTimelineData& data = timeline_.timeline_data();
    const std::optional<size_t> open_idx = FindEntryIndexByName(data, "open.1");
    const std::optional<size_t> fusion_idx =
        FindEntryIndexByName(data, "fusion.1");
    const std::optional<size_t> inner_idx =
        FindEntryIndexByName(data, "inner.1");
    ASSERT_TRUE(open_idx.has_value());
    ASSERT_TRUE(fusion_idx.has_value());
    ASSERT_TRUE(inner_idx.has_value());
    ASSERT_EQ(data.entry_levels[*fusion_idx], data.entry_levels[*open_idx]);
    ASSERT_EQ(data.entry_levels[*inner_idx], data.entry_levels[*open_idx] + 1);
    EXPECT_DOUBLE_EQ(data.entry_self_times[*fusion_idx], 50.0);
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("open.1", "fusion.1"));
  const std::optional<size_t> open_idx = FindEntryIndexByName(data, "open.1");
  const std::optional<size_t> fusion_idx =
      FindEntryIndexByName(data, "fusion.1");
  ASSERT_TRUE(open_idx.has_value());
  ASSERT_TRUE(fusion_idx.has_value());
  EXPECT_DOUBLE_EQ(data.entry_self_times[*open_idx], 190.0);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*fusion_idx], 100.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_LateEndOfRetiredSpanWithReusedRow) {
  // Single-pass reference:
  // - Level 0: while.747 [10, 200]
  // - Level 1: region.1 [50, 150]
  // - Level 2: inner.1 [100, 150]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 100.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "inner.1", 100.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // inner.1 opens in while.747 exactly at the chunk boundary (100), so its
  // preview has zero duration. region.1, which encloses it, is not previewed.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  // while.747 closes, which retires inner.1, and region.1 takes its row.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 100.0),
  };
  // inner.1 closes in a later slice, below region.1.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "inner.1", 100.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), SizeIs(3));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_LateEndOfRetiredSpanDoesNotOverlapChild) {
  // outer [0, 300] stays open across chunks so `cached.open_spans` remains
  // non-empty after retired inner.1 is removed. child [100, 120] is packed
  // beneath inner.1 [100, 0] before while.747 closes and retires inner.1, and
  // region.1 [50, 110] then reuses inner.1's row. Removing inner.1 must not
  // lift child onto region.1's row, and a later span after [115, 130] must not
  // overlap child either.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 10001, 1, 2, "outer", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  // child [100, 120] arrives while inner.1 still reserves its row.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10002, 1, 2, "outer", 0.0, 120.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 110.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "child", 100.0, 20.0),
  };
  // while.747 closes, retiring inner.1, and region.1 [50, 110] takes its row.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10003, 1, 2, "outer", 0.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 60.0),
  };
  // inner.1 closes late while outer stays open, alongside after [115, 130].
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10004, 1, 2, "outer", 0.0, 250.0),
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "inner.1", 100.0, 50.0),
      MakeSpan(Phase::kComplete, 5001, 1, 2, "after", 115.0, 15.0),
  };
  ParsedTraceEvents chunk5;
  chunk5.flame_events = {
      MakeSpan(Phase::kDurationEnd, 10005, 1, 2, "outer", 0.0, 300.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);

  auto expect_no_same_row_overlaps = [](const FlameChartTimelineData& data) {
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.entry_levels[i] != data.entry_levels[j]) continue;
        const Microseconds a_start = data.entry_start_times[i];
        const Microseconds a_end = a_start + data.entry_total_times[i];
        const Microseconds b_start = data.entry_start_times[j];
        const Microseconds b_end = b_start + data.entry_total_times[j];
        EXPECT_FALSE(a_start < b_end && b_start < a_end)
            << "Overlapping entries on level " << data.entry_levels[i] << ": "
            << data.GetEntryName(i) << " [" << a_start << ", " << a_end
            << "] and " << data.GetEntryName(j) << " [" << b_start << ", "
            << b_end << "]";
      }
    }
  };
  expect_no_same_row_overlaps(timeline_.timeline_data());

  data_provider_.AppendTraceEventsIncremental(std::move(chunk5), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(
      GetEntryNames(data),
      UnorderedElementsAre("outer", "while.747", "region.1", "child", "inner.1",
                           "after"));
  expect_no_same_row_overlaps(data);
  const std::optional<size_t> region_idx =
      FindEntryIndexByName(data, "region.1");
  const std::optional<size_t> child_idx = FindEntryIndexByName(data, "child");
  const std::optional<size_t> after_idx = FindEntryIndexByName(data, "after");
  ASSERT_TRUE(region_idx.has_value());
  ASSERT_TRUE(child_idx.has_value());
  ASSERT_TRUE(after_idx.has_value());
  EXPECT_NE(data.entry_levels[*child_idx], data.entry_levels[*region_idx]);
  EXPECT_NE(data.entry_levels[*child_idx], data.entry_levels[*after_idx]);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelRetiredSpanDoesNotOverlapChild) {
  // Same retired-row-reuse setup as above, but inner.1 is cancelled instead of
  // closing late while outer stays open and after [115, 130] arrives.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 10001, 1, 2, "outer", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10002, 1, 2, "outer", 0.0, 120.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 110.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "child", 100.0, 20.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10003, 1, 2, "outer", 0.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 60.0),
  };
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10004, 1, 2, "outer", 0.0, 250.0),
      MakeSpan(Phase::kDurationCancel, 7002, 1, 2, "inner.1", 100.0, 50.0),
      MakeSpan(Phase::kComplete, 5001, 1, 2, "after", 115.0, 15.0),
  };
  ParsedTraceEvents chunk5;
  chunk5.flame_events = {
      MakeSpan(Phase::kDurationEnd, 10005, 1, 2, "outer", 0.0, 300.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk5), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(
      GetEntryNames(data),
      UnorderedElementsAre("outer", "while.747", "region.1", "child", "after"));
  const std::optional<size_t> region_idx =
      FindEntryIndexByName(data, "region.1");
  const std::optional<size_t> child_idx = FindEntryIndexByName(data, "child");
  const std::optional<size_t> after_idx = FindEntryIndexByName(data, "after");
  ASSERT_TRUE(region_idx.has_value());
  ASSERT_TRUE(child_idx.has_value());
  ASSERT_TRUE(after_idx.has_value());
  EXPECT_NE(data.entry_levels[*child_idx], data.entry_levels[*region_idx]);
  EXPECT_NE(data.entry_levels[*child_idx], data.entry_levels[*after_idx]);
}

TEST_F(
    DataProviderTest,
    AppendTraceEventsIncremental_DropUnclosedOuterAndRetiredInnerLiftsOuter) {
  // Single-pass reference without unclosed outer and inner.1:
  // - Level 0: while.747 [10, 200]
  // - Level 1: region.1 [50, 110]
  // - Level 2: child [100, 120]
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 60.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "child", 100.0, 20.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 10001, 1, 2, "outer", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "inner.1", 100.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10002, 1, 2, "outer", 0.0, 120.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "while.747", 10.0, 110.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "child", 100.0, 20.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10003, 1, 2, "outer", 0.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "while.747", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "region.1", 50.0, 60.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  // Both outer and retired inner.1 remain unclosed at finish. Removing them
  // together must still lift while.747, region.1, and child for outer without
  // lifting child onto region.1's row for inner.1.
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& actual = timeline_.timeline_data();
  const FlameChartTimelineData& expected = single_timeline.timeline_data();
  EXPECT_THAT(GetEntryNames(actual),
              UnorderedElementsAre("while.747", "region.1", "child"));
  for (const absl::string_view name : {"while.747", "region.1", "child"}) {
    const std::optional<size_t> actual_idx = FindEntryIndexByName(actual, name);
    const std::optional<size_t> expected_idx =
        FindEntryIndexByName(expected, name);
    ASSERT_TRUE(actual_idx.has_value()) << name;
    ASSERT_TRUE(expected_idx.has_value()) << name;
    EXPECT_EQ(actual.entry_levels[*actual_idx],
              expected.entry_levels[*expected_idx])
        << name;
    EXPECT_DOUBLE_EQ(actual.entry_start_times[*actual_idx],
                     expected.entry_start_times[*expected_idx])
        << name;
    EXPECT_DOUBLE_EQ(actual.entry_total_times[*actual_idx],
                     expected.entry_total_times[*expected_idx])
        << name;
    EXPECT_DOUBLE_EQ(actual.entry_self_times[*actual_idx],
                     expected.entry_self_times[*expected_idx])
        << name;
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RetiredReusedRowZeroDurTrailingActiveOut) {
  // Active `outer` keeps `cached.open_spans` non-empty while retired `C [50,
  // 50]` on row 2 is reused by `S [60, 90]` followed by 0-duration `I [200,
  // 200]` (rightmost on row 2). Late `C [50, 80]` must repack cleanly without
  // overlapping `S` or leaving `entry_start_times` unsorted.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 10001, 1, 2, "outer", 0.0, 50.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 10.0, 40.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "C", 50.0, 0.0),
  };
  // `while.747` closes at 220 (retiring `C`), `S [60, 90]` reuses row 2, and
  // `I [200, 200]` becomes the rightmost 0-duration entry on row 2.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10002, 1, 2, "outer", 0.0, 250.0),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "while.747", 10.0, 210.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "S", 60.0, 30.0),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "I", 200.0, 0.0),
  };
  // Late `C [50, 80]` arrives while `outer` stays open.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 10003, 1, 2, "outer", 0.0, 280.0),
      MakeSpan(Phase::kDurationBegin, 7002, 1, 2, "C", 50.0, 30.0),
  };
  // `C` continues as an active (non-retired) open span and closes at [50, 100].
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationEnd, 10004, 1, 2, "outer", 0.0, 300.0),
      MakeSpan(Phase::kDurationEnd, 7003, 1, 2, "C", 50.0, 50.0),
  };

  auto check_sorted_and_no_overlaps = [](const FlameChartTimelineData& data) {
    EXPECT_TRUE(absl::c_is_sorted(data.entry_start_times));
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.entry_levels[i] != data.entry_levels[j]) continue;
        const Microseconds a_start = data.entry_start_times[i];
        const Microseconds a_end = a_start + data.entry_total_times[i];
        const Microseconds b_start = data.entry_start_times[j];
        const Microseconds b_end = b_start + data.entry_total_times[j];
        EXPECT_FALSE(a_start < b_end && b_start < a_end)
            << "Overlapping entries on level " << data.entry_levels[i] << ": "
            << data.GetEntryName(i) << " [" << a_start << ", " << a_end
            << "] and " << data.GetEntryName(j) << " [" << b_start << ", "
            << b_end << "]";
      }
    }
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  check_sorted_and_no_overlaps(timeline_.timeline_data());

  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data),
              UnorderedElementsAre("outer", "while.747", "C", "S", "I"));
  check_sorted_and_no_overlaps(data);
  const std::optional<size_t> c_idx = FindEntryIndexByName(data, "C");
  const std::optional<size_t> s_idx = FindEntryIndexByName(data, "S");
  ASSERT_TRUE(c_idx.has_value());
  ASSERT_TRUE(s_idx.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*c_idx], 50.0);
  EXPECT_NE(data.entry_levels[*c_idx], data.entry_levels[*s_idx]);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RetiresNonZeroOpenChildWhenAncestorCloses) {
  // Single-pass reference:
  // - Level 0: G [0, 100] (self = 10)
  // - Level 1: A [10, 70] (self = 60)
  // - Level 2: S [50, 80] (self = 30)
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "A", 10.0, 60.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "S", 50.0, 30.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 opens G [0, 100] and non-zero child A [10, 30].
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "A", 10.0, 20.0),
  };
  // Chunk 2 closes G (retiring non-zero A so S [50, 80] reuses level 1).
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "S", 50.0, 30.0),
  };
  // Chunk 3 closes A at [10, 70]; must repack cleanly without overlapping S.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "A", 10.0, 60.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    const std::optional<size_t> a_idx = FindEntryIndexByName(mid, "A");
    const std::optional<size_t> s_idx = FindEntryIndexByName(mid, "S");
    ASSERT_TRUE(a_idx.has_value());
    ASSERT_TRUE(s_idx.has_value());
    EXPECT_EQ(mid.entry_levels[*a_idx], mid.entry_levels[*s_idx]);
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(absl::c_is_sorted(data.entry_start_times));
  for (size_t i = 0; i < data.total_events(); ++i) {
    for (size_t j = i + 1; j < data.total_events(); ++j) {
      if (data.entry_levels[i] != data.entry_levels[j]) continue;
      const Microseconds a_s = data.entry_start_times[i];
      const Microseconds a_e = a_s + data.entry_total_times[i];
      const Microseconds b_s = data.entry_start_times[j];
      const Microseconds b_e = b_s + data.entry_total_times[j];
      EXPECT_FALSE(a_s < b_e && b_s < a_e);
    }
  }
  ExpectTimelineDataMatches(data, single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RepacksWhenGrowingOpenSpanCrossesSameRow) {
  // Single-pass reference:
  // - Level 0: train [1.0, 5.8] (dur 4.8, self 0.5)
  // - Level 1: layer_0 [1.0, 4.8] (dur 3.8, self 3.8)
  // - Level 2: leaf [4.5, 5.0] (dur 0.5, self 0.5)
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "train", 1.0, 4.8),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "layer_0", 1.0, 3.8),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "leaf", 4.5, 0.5),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 previews `layer_0` capped at [1.0, 4.0], so `leaf` [4.5, 5.0] is
  // initially placed on the same row as `layer_0`.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "train", 1.0, 4.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "layer_0", 1.0, 3.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "leaf", 4.5, 0.5),
  };
  // Chunk 2 closes all three with `layer_0` extended to [1.0, 4.8], crossing
  // `leaf`'s start time; repacking must separate `layer_0` and `leaf`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "leaf", 4.5, 0.5),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "train", 1.0, 4.8),
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "layer_0", 1.0, 3.8),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(absl::c_is_sorted(data.entry_start_times));
  for (size_t i = 0; i < data.total_events(); ++i) {
    for (size_t j = i + 1; j < data.total_events(); ++j) {
      if (data.entry_levels[i] != data.entry_levels[j]) continue;
      const Microseconds a_s = data.entry_start_times[i];
      const Microseconds a_e = a_s + data.entry_total_times[i];
      const Microseconds b_s = data.entry_start_times[j];
      const Microseconds b_e = b_s + data.entry_total_times[j];
      EXPECT_FALSE(a_s < b_e && b_s < a_e);
    }
  }
  ExpectTimelineDataMatches(data, single_timeline.timeline_data(),
                            /*self_time_tolerance=*/1e-6);
}

TEST_F(
    DataProviderTest,
    AppendTraceEventsIncremental_RepacksSelfTimeWhenOpenParentGrowsOverChild) {
  // Single-pass reference:
  // - Level 0: top [1.0, 12.078] (dur 11.078, self 1.0)
  // - Level 1: jit(block) [1.0, 11.078] (dur 10.078, self 9.0)
  // - Level 2: shard_map [10.0, 11.078] (dur 1.078, self 1.078)
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "top", 1.0, 11.078),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "jit(block)", 1.0, 10.078),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "shard_map", 10.0, 1.078),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 previews `jit(block)` capped at [1.0, 10.75] while `shard_map`
  // previews at [10.0, 11.0], so `shard_map`'s preview initially deducts from
  // `top` instead of `jit(block)`.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "top", 1.0, 10.75),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "jit(block)", 1.0, 9.75),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "shard_map", 10.0, 1.0),
  };
  // Chunk 2 closes all three with `jit(block)` now enclosing `shard_map`;
  // repacking must restore exact self times for `top` (1.0) and `jit(block)`
  // (9.0).
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "top", 1.0, 11.078),
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "jit(block)", 1.0, 10.078),
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "shard_map", 10.0, 1.078),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> top_idx = FindEntryIndexByName(data, "top");
  const std::optional<size_t> jit_idx =
      FindEntryIndexByName(data, "jit(block)");
  const std::optional<size_t> sm_idx = FindEntryIndexByName(data, "shard_map");
  ASSERT_TRUE(top_idx.has_value());
  ASSERT_TRUE(jit_idx.has_value());
  ASSERT_TRUE(sm_idx.has_value());
  EXPECT_NEAR(data.entry_self_times[*top_idx], 1.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*jit_idx], 9.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*sm_idx], 1.078, 1e-6);
  ExpectTimelineDataMatches(data, single_timeline.timeline_data(),
                            /*self_time_tolerance=*/1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RepacksWhenOpenSpanOvertakesOrEscapes) {
  // 1. Growing open span `b` overtakes an earlier closed same-start entry `c`.
  {
    ParsedTraceEvents single_pass;
    single_pass.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kComplete, 9002, 1, 2, "a", 1.0, 4.6),
        MakeSpan(Phase::kComplete, 8002, 1, 2, "b", 1.0, 3.6),
        MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.0, 3.5),
        MakeSpan(Phase::kComplete, 6002, 1, 2, "e", 4.9, 0.1),
    };
    Timeline single_timeline(palette_);
    DataProvider single_provider;
    single_provider.ProcessTraceEvents(single_pass, single_timeline);

    ParsedTraceEvents chunk1;
    chunk1.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "a", 1.0, 4.0),
        MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.0, 3.5),
        MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "b", 1.0, 3.0),
        MakeSpan(Phase::kDurationBegin, 6001, 1, 2, "e", 4.9, 0.1),
    };
    ParsedTraceEvents chunk2;
    chunk2.flame_events = {
        MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "a", 1.0, 4.6),
        MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "b", 1.0, 3.6),
        MakeSpan(Phase::kDurationEnd, 6002, 1, 2, "e", 4.9, 0.1),
    };
    Timeline inc_timeline(palette_);
    DataProvider inc_provider;
    inc_provider.BeginIncrementalLoad(inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk1), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk2), inc_timeline);
    inc_provider.MarkFinishingIncrementalLoad();
    inc_provider.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                              inc_timeline);
    inc_provider.FinishIncrementalLoad();
    ExpectTimelineDataMatches(inc_timeline.timeline_data(),
                              single_timeline.timeline_data(),
                              /*self_time_tolerance=*/1e-6);
  }

  // 2. Equal-start open child `shard` overtakes non-growing open `jit`.
  {
    ParsedTraceEvents single_pass;
    single_pass.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kComplete, 9002, 1, 2, "top", 0.0, 2.0),
        MakeSpan(Phase::kComplete, 7002, 1, 2, "shard", 0.0, 1.5),
        MakeSpan(Phase::kComplete, 8002, 1, 2, "jit", 0.0, 1.0),
    };
    Timeline single_timeline(palette_);
    DataProvider single_provider;
    single_provider.ProcessTraceEvents(single_pass, single_timeline);

    ParsedTraceEvents chunk1;
    chunk1.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "top", 0.0, 1.5),
        MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "jit", 0.0, 1.0),
        MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "shard", 0.0, 1.0),
    };
    ParsedTraceEvents chunk2;
    chunk2.flame_events = {
        MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "shard", 0.0, 1.5),
        MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "top", 0.0, 2.0),
        MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "jit", 0.0, 1.0),
    };
    Timeline inc_timeline(palette_);
    DataProvider inc_provider;
    inc_provider.BeginIncrementalLoad(inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk1), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk2), inc_timeline);
    inc_provider.MarkFinishingIncrementalLoad();
    inc_provider.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                              inc_timeline);
    inc_provider.FinishIncrementalLoad();
    ExpectTimelineDataMatches(inc_timeline.timeline_data(),
                              single_timeline.timeline_data(),
                              /*self_time_tolerance=*/1e-6);
  }

  // 3. Staggered-start growing child `shard` escapes growing enclosing `jit`.
  {
    ParsedTraceEvents single_pass;
    single_pass.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kComplete, 9002, 1, 2, "top", 0.0, 10.5),
        MakeSpan(Phase::kComplete, 8002, 1, 2, "jit", 0.0, 9.5),
        MakeSpan(Phase::kComplete, 7002, 1, 2, "shard", 4.0, 6.0),
    };
    Timeline single_timeline(palette_);
    DataProvider single_provider;
    single_provider.ProcessTraceEvents(single_pass, single_timeline);

    ParsedTraceEvents chunk1;
    chunk1.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "top", 0.0, 10.0),
        MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "jit", 0.0, 9.0),
        MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "shard", 4.0, 5.0),
    };
    ParsedTraceEvents chunk2;
    chunk2.flame_events = {
        MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "top", 0.0, 10.5),
        MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "jit", 0.0, 9.5),
        MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "shard", 4.0, 6.0),
    };
    Timeline inc_timeline(palette_);
    DataProvider inc_provider;
    inc_provider.BeginIncrementalLoad(inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk1), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk2), inc_timeline);
    inc_provider.MarkFinishingIncrementalLoad();
    inc_provider.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                              inc_timeline);
    inc_provider.FinishIncrementalLoad();
    ExpectTimelineDataMatches(inc_timeline.timeline_data(),
                              single_timeline.timeline_data(),
                              /*self_time_tolerance=*/1e-6);
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RewindsEqualStartZeroDurBeforeGrowingOpen) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 8002, 1, 2, "b", 1.0, 2.0),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "a", 1.0, 0.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.2, 0.6),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "a", 1.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "b", 1.0, 0.5),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.2, 0.6),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "a", 1.0, 0.0),
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "b", 1.0, 2.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  // Mid-stream flushing in chunk2 temporarily observed 3 levels while `a` was
  // an open zero-duration proxy; `Timeline` keeps `observed_track_levels`
  // monotonic across incremental flushes, while all repacked entries, levels,
  // and self times match the 2-level single-pass layout (`b` on 0; `a`, `c` on
  // 1).
  const FlameChartTimelineData& actual = timeline_.timeline_data();
  const FlameChartTimelineData& expected = single_timeline.timeline_data();
  EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
  EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
  EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
  EXPECT_THAT(actual.entry_self_times,
              Pointwise(DoubleNear(1e-6), expected.entry_self_times));
  EXPECT_EQ(actual.entry_levels, expected.entry_levels);
  EXPECT_EQ(actual.entry_event_ids, expected.entry_event_ids);
  EXPECT_EQ(actual.level_event_indices, expected.level_event_indices);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_OvertakesMultipleSameStartZeroDurEntries) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "os", 1.0, 2.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "z1", 1.0, 0.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "z2", 1.0, 0.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Two closed zero-duration entries precede `os` at the same timestamp.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "z1", 1.0, 0.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "z2", 1.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "os", 1.0, 0.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "os", 1.0, 2.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& actual = timeline_.timeline_data();
  const FlameChartTimelineData& expected = single_timeline.timeline_data();
  EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
  EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
  EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
  EXPECT_THAT(actual.entry_self_times,
              Pointwise(DoubleNear(1e-6), expected.entry_self_times));
  EXPECT_EQ(actual.entry_levels, expected.entry_levels);
  EXPECT_EQ(actual.entry_event_ids, expected.entry_event_ids);
  EXPECT_EQ(actual.level_event_indices, expected.level_event_indices);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ZeroDurOpenSpanResolvingShortOfLater) {
  // 1. Zero-duration open span `a` grows/closes at [1.0, 1.5], enclosing `c`
  // [1.1, 1.3] but stopping short of `b` [2.0, 3.0] which was previously
  // nested under `a`'s unbounded proxy reservation.
  {
    ParsedTraceEvents single_pass;
    single_pass.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kComplete, 9002, 1, 2, "a", 1.0, 0.5),
        MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.1, 0.2),
        MakeSpan(Phase::kComplete, 7002, 1, 2, "b", 2.0, 1.0),
    };
    Timeline single_timeline(palette_);
    DataProvider single_provider;
    single_provider.ProcessTraceEvents(single_pass, single_timeline);

    ParsedTraceEvents chunk1;
    chunk1.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "a", 1.0, 0.0),
    };
    ParsedTraceEvents chunk2;
    chunk2.flame_events = {
        MakeSpan(Phase::kComplete, 7001, 1, 2, "c", 1.1, 0.2),
        MakeSpan(Phase::kComplete, 7002, 1, 2, "b", 2.0, 1.0),
    };
    ParsedTraceEvents chunk3;
    chunk3.flame_events = {
        MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "a", 1.0, 0.5),
    };

    Timeline inc_timeline(palette_);
    DataProvider inc_provider;
    inc_provider.BeginIncrementalLoad(inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk1), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk2), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk3), inc_timeline);
    inc_provider.MarkFinishingIncrementalLoad();
    inc_provider.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                              inc_timeline);
    inc_provider.FinishIncrementalLoad();

    ExpectTimelineDataMatches(inc_timeline.timeline_data(),
                              single_timeline.timeline_data(),
                              /*self_time_tolerance=*/1e-6);
  }

  // 2. Zero-duration open span `a` closes at dur=0.0 while `b` [2.0, 3.0] was
  // nested under its proxy; `b` lifts back to level 0.
  {
    ParsedTraceEvents single_pass;
    single_pass.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kComplete, 9002, 1, 2, "a", 1.0, 0.0),
        MakeSpan(Phase::kComplete, 7002, 1, 2, "b", 2.0, 1.0),
    };
    Timeline single_timeline(palette_);
    DataProvider single_provider;
    single_provider.ProcessTraceEvents(single_pass, single_timeline);

    ParsedTraceEvents chunk1;
    chunk1.flame_events = {
        CreateProcessEvent(1, "host:0 /device:TPU:0"),
        CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
        CreateThreadEvent(1, 2, "Framework Name Scope"),
        CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
        MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "a", 1.0, 0.0),
    };
    ParsedTraceEvents chunk2;
    chunk2.flame_events = {
        MakeSpan(Phase::kComplete, 7002, 1, 2, "b", 2.0, 1.0),
    };
    ParsedTraceEvents chunk3;
    chunk3.flame_events = {
        MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "a", 1.0, 0.0),
    };

    Timeline inc_timeline(palette_);
    DataProvider inc_provider;
    inc_provider.BeginIncrementalLoad(inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk1), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk2), inc_timeline);
    inc_provider.AppendTraceEventsIncremental(std::move(chunk3), inc_timeline);
    inc_provider.MarkFinishingIncrementalLoad();
    inc_provider.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                              inc_timeline);
    inc_provider.FinishIncrementalLoad();

    const FlameChartTimelineData& actual = inc_timeline.timeline_data();
    const FlameChartTimelineData& expected = single_timeline.timeline_data();
    EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
    EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
    EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
    EXPECT_THAT(actual.entry_self_times,
                Pointwise(DoubleNear(1e-6), expected.entry_self_times));
    EXPECT_EQ(actual.entry_levels, expected.entry_levels);
    EXPECT_EQ(actual.entry_event_ids, expected.entry_event_ids);
    EXPECT_EQ(actual.level_event_indices, expected.level_event_indices);
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RetiresOpenChildMovedUnderClosedParent) {
  // Chunk 1: `top` [1, 10], `layer_0` [1, 4], zero-dur `leaf` [4.5, 4.5]
  // initially placed on the same level as `layer_0`.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "top", 1.0, 9.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "layer_0", 1.0, 3.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "leaf", 4.5, 0.0),
  };
  // Chunk 2 closes `layer_0` at [1, 5] (repacking `leaf` beneath it onto lvl 2)
  // and adds `layer_1` [5, 7] and `next` [5, 6] on lvl 2. `leaf` must be
  // retired after repacking so Chunk 3's `leaf` close does not overlap `next`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "layer_0", 1.0, 4.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "layer_1", 5.0, 2.0),
      MakeSpan(Phase::kComplete, 6002, 1, 2, "next", 5.0, 1.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "leaf", 4.5, 1.0),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "top", 1.0, 9.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(absl::c_is_sorted(data.entry_start_times));
  for (size_t i = 0; i < data.total_events(); ++i) {
    for (size_t j = i + 1; j < data.total_events(); ++j) {
      if (data.entry_levels[i] != data.entry_levels[j]) continue;
      const Microseconds a_s = data.entry_start_times[i];
      const Microseconds a_e = a_s + data.entry_total_times[i];
      const Microseconds b_s = data.entry_start_times[j];
      const Microseconds b_e = b_s + data.entry_total_times[j];
      EXPECT_FALSE(a_s < b_e && b_s < a_e);
    }
  }
  const std::optional<size_t> leaf_idx = FindEntryIndexByName(data, "leaf");
  const std::optional<size_t> next_idx = FindEntryIndexByName(data, "next");
  ASSERT_TRUE(leaf_idx.has_value());
  ASSERT_TRUE(next_idx.has_value());
  EXPECT_NE(data.entry_levels[*leaf_idx], data.entry_levels[*next_idx]);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactedRepackReattributesSelfTime) {
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1: pack >262k filler events to trigger compaction (`was_compacted`),
  // followed by a tail group where `top` [600001, 600011.75] encloses both
  // `jit` [600001, 600010.75] and `shard` [600010, 600011] (so `shard`'s 1.0 us
  // initially deducts from `top`, not `jit`).
  ParsedTraceEvents chunk1 = CreateCompactingTrackBatch(
      /*filler_start_ts=*/1.0,
      {
          MakeSpan(Phase::kDurationBegin, 900001, 1, 2, "top", 600001.0, 10.75),
          MakeSpan(Phase::kDurationBegin, 900002, 1, 2, "jit", 600001.0, 9.75),
          MakeSpan(Phase::kDurationBegin, 900003, 1, 2, "shard", 600010.0, 1.0),
      });
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Chunk 2 closes all three with `jit` now enclosing `shard`; repacking on the
  // compacted track must re-attribute `shard`'s duration from `top` to `jit`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900004, 1, 2, "top", 600001.0, 11.078),
      MakeSpan(Phase::kDurationEnd, 900005, 1, 2, "jit", 600001.0, 10.078),
      MakeSpan(Phase::kDurationEnd, 900006, 1, 2, "shard", 600010.0, 1.078),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> top_idx = FindEntryIndexByName(data, "top");
  const std::optional<size_t> jit_idx = FindEntryIndexByName(data, "jit");
  const std::optional<size_t> shard_idx = FindEntryIndexByName(data, "shard");
  ASSERT_TRUE(top_idx.has_value());
  ASSERT_TRUE(jit_idx.has_value());
  ASSERT_TRUE(shard_idx.has_value());
  EXPECT_NEAR(data.entry_self_times[*top_idx], 1.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*jit_idx], 9.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*shard_idx], 1.078, 1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactedZeroDurCappedByClosedAncestor) {
  constexpr Microseconds kT = 600000.0;
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1 triggers compaction and ends with closed `p` [T, T+10], open
  // zero-duration `z` [T+2, T+2] (effective_end capped at T+10), `r` [T+3,
  // T+4], `s` [T+5, T+6], and `d` [T+8, T+12] (not nested under `z`).
  ParsedTraceEvents chunk1 = CreateCompactingTrackBatch(
      /*filler_start_ts=*/1.0,
      {
          MakeSpan(Phase::kComplete, 900001, 1, 2, "p", kT, 10.0),
          MakeSpan(Phase::kDurationBegin, 900002, 1, 2, "z", kT + 2.0, 0.0),
          MakeSpan(Phase::kDurationBegin, 900003, 1, 2, "r", kT + 3.0, 1.0),
          MakeSpan(Phase::kComplete, 900004, 1, 2, "s", kT + 5.0, 1.0),
          MakeSpan(Phase::kComplete, 900005, 1, 2, "d", kT + 8.0, 4.0),
      });
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Chunk 2 extends `r` across `s`, triggering a compacted suffix repack from
  // `p`. `d` must not be misattributed as a child of `z`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900006, 1, 2, "r", kT + 3.0, 4.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);

  // Chunk 3 closes `z` at [T+2, T+7] (dur 5.0, enclosing `r` dur 4.0 -> self
  // time 1.0).
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900007, 1, 2, "z", kT + 2.0, 5.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> z_idx = FindEntryIndexByName(data, "z");
  const std::optional<size_t> r_idx = FindEntryIndexByName(data, "r");
  ASSERT_TRUE(z_idx.has_value());
  ASSERT_TRUE(r_idx.has_value());
  EXPECT_NEAR(data.entry_self_times[*z_idx], 1.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*r_idx], 3.0, 1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactedStalePrefixMaxEndTimes) {
  constexpr Microseconds kT = 600000.0;
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1 compacts the track with tail `p` [T, T+10] and `c` [T+2, T+4].
  ParsedTraceEvents chunk1 = CreateCompactingTrackBatch(
      /*filler_start_ts=*/1.0,
      {
          MakeSpan(Phase::kDurationBegin, 900001, 1, 2, "p", kT, 10.0),
          MakeSpan(Phase::kComplete, 900002, 1, 2, "c", kT + 2.0, 2.0),
      });
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Chunk 2 closes `p` in place to [T, T+20] and appends `r` [T+15, T+16] and
  // `s` [T+17, T+18], leaving earlier `prefix_max_end_times` entries stale.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900003, 1, 2, "p", kT, 20.0),
      MakeSpan(Phase::kDurationBegin, 900004, 1, 2, "r", kT + 15.0, 1.0),
      MakeSpan(Phase::kComplete, 900005, 1, 2, "s", kT + 17.0, 1.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);

  // Chunk 3 extends `r` across `s` to [T+15, T+19]. Refreshing
  // `prefix_max_end_times` before computing `pre_split_idx` ensures `p` is
  // included in compacted self-time re-attribution (`p` self 14, `r` self 3).
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900006, 1, 2, "r", kT + 15.0, 4.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> p_idx = FindEntryIndexByName(data, "p");
  const std::optional<size_t> r_idx = FindEntryIndexByName(data, "r");
  ASSERT_TRUE(p_idx.has_value());
  ASSERT_TRUE(r_idx.has_value());
  EXPECT_NEAR(data.entry_self_times[*p_idx], 14.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*r_idx], 3.0, 1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_StillOpenChildOvertakingClosingAncestor) {
  constexpr Microseconds kT = 600000.0;
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1 compacts the track and ends with `top` [T, T+500], `jit` [T,
  // T+100], `shard` [T, T+100].
  ParsedTraceEvents chunk1 = CreateCompactingTrackBatch(
      /*filler_start_ts=*/1.0,
      {
          MakeSpan(Phase::kDurationBegin, 900001, 1, 2, "top", kT, 500.0),
          MakeSpan(Phase::kDurationBegin, 900002, 1, 2, "jit", kT, 100.0),
          MakeSpan(Phase::kDurationBegin, 900003, 1, 2, "shard", kT, 100.0),
      });
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Chunk 2 closes `jit` at [T, T+100] while `shard` stays open and grows to
  // [T, T+150], overtaking `jit`. `shard` must not stay retired under `jit`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900004, 1, 2, "jit", kT, 100.0),
      MakeSpan(Phase::kDurationBegin, 900005, 1, 2, "shard", kT, 150.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);

  // Chunk 3 closes `shard` at [T, T+150], appends a sibling `after` [T+200,
  // T+210], and closes `top` at [T, T+500]. `shard` must lift to level 1 (no
  // empty row gap above it), `jit` to level 2, `after` to level 1 beside
  // `shard`, and `top`'s self time must be 340.0.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900006, 1, 2, "shard", kT, 150.0),
      MakeSpan(Phase::kComplete, 900008, 1, 2, "after", kT + 200.0, 10.0),
      MakeSpan(Phase::kDurationEnd, 900007, 1, 2, "top", kT, 500.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> top_idx = FindEntryIndexByName(data, "top");
  const std::optional<size_t> jit_idx = FindEntryIndexByName(data, "jit");
  const std::optional<size_t> shard_idx = FindEntryIndexByName(data, "shard");
  const std::optional<size_t> after_idx = FindEntryIndexByName(data, "after");
  ASSERT_TRUE(top_idx.has_value());
  ASSERT_TRUE(jit_idx.has_value());
  ASSERT_TRUE(shard_idx.has_value());
  ASSERT_TRUE(after_idx.has_value());
  EXPECT_EQ(data.entry_levels[*top_idx], 0u);
  EXPECT_EQ(data.entry_levels[*shard_idx], 1u);
  EXPECT_EQ(data.entry_levels[*jit_idx], 2u);
  EXPECT_EQ(data.entry_levels[*after_idx], 1u);
  EXPECT_NEAR(data.entry_self_times[*top_idx], 340.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*shard_idx], 50.0, 1e-6);
  EXPECT_NEAR(data.entry_self_times[*jit_idx], 100.0, 1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RepacksWhenOpenSpanEscapesClosedAncestor) {
  // Single-pass reference:
  // - Level 0: top [0, 10] (self 1.0)
  // - Level 1: mid [0, 5] (self 5.0)
  // - Level 2: leaf [2, 6] (self 4.0, child of top, not mid)
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "top", 0.0, 10.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "mid", 0.0, 5.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "leaf", 2.0, 4.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1: open `top` [0, 10], already-closed `mid` [0, 5], and open `leaf`
  // [2, 3] nested under `mid` (deducting 1.0 from `mid`).
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "top", 0.0, 10.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "mid", 0.0, 5.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "leaf", 2.0, 1.0),
  };
  // Chunk 2 extends `leaf` to [2, 6] past closed `mid` with no later entries;
  // repacking must restore `mid` self time to 5.0 and `top` self time to 1.0.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "leaf", 2.0, 4.0),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "top", 0.0, 10.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data(),
                            /*self_time_tolerance=*/1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ZeroDurCloseAtLaterZeroDurStartLifts) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "a", 1.0, 1.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "b", 2.0, 0.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 opens zero-duration `a` at 1.0; Chunk 2 packs closed zero-duration
  // `b` at 2.0 underneath `a`'s unbounded proxy; Chunk 3 closes `a` at [1.0,
  // 2.0] ending exactly at `b`'s start. `b` must lift back to level 0.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "a", 1.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 7001, 1, 2, "b", 2.0, 0.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "a", 1.0, 1.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& actual = timeline_.timeline_data();
  const FlameChartTimelineData& expected = single_timeline.timeline_data();
  EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
  EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
  EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
  EXPECT_THAT(actual.entry_self_times,
              Pointwise(DoubleNear(1e-6), expected.entry_self_times));
  EXPECT_EQ(actual.entry_levels, expected.entry_levels);
  EXPECT_EQ(actual.entry_event_ids, expected.entry_event_ids);
  EXPECT_EQ(actual.level_event_indices, expected.level_event_indices);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactedRepackPreservesRetiredUnapplied) {
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1: `p` [1, 600001] (open) encloses zero-duration `z` [1, 1] (open)
  // and 263,000 1-us fillers inside `z`. Compaction drops/coalesces fillers
  // while keeping their total duration (263,000 us) in
  // `z.unapplied_children_dur`.
  ParsedTraceEvents chunk1 = CreateCompactingTrackBatch(
      /*filler_start_ts=*/2.0,
      /*trailing_events=*/{},
      /*leading_events=*/
      {
          MakeSpan(Phase::kDurationBegin, 900001, 1, 2, "p", 1.0, 600000.0),
          MakeSpan(Phase::kDurationBegin, 900002, 1, 2, "z", 1.0, 0.0),
      });
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_,
                                              TimelineFlushMode::kDeferFlush);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Chunk 2 closes `p` (retiring `z` with `unapplied_children_dur == 263000`)
  // and appends `r` [599990, 599991] and `s` [599992, 599993].
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900003, 1, 2, "p", 1.0, 600000.0),
      MakeSpan(Phase::kDurationBegin, 900004, 1, 2, "r", 599990.0, 1.0),
      MakeSpan(Phase::kComplete, 900005, 1, 2, "s", 599992.0, 1.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_,
                                              TimelineFlushMode::kDeferFlush);

  // Chunk 3 extends `r` across `s`, triggering a compacted suffix repack from
  // `p` that must preserve already-retired `z`'s `unapplied_children_dur` and
  // keep `z`'s surviving/coalesced fillers attributed to `z` rather than `p`.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900006, 1, 2, "r", 599990.0, 4.0),
  };
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(chunk3),
                                                          timeline_));

  const FlameChartTimelineData& before_drop = timeline_.timeline_data();
  const std::optional<size_t> p_before = FindEntryIndexByName(before_drop, "p");
  const std::optional<size_t> z_before = FindEntryIndexByName(before_drop, "z");
  const std::optional<size_t> r_before = FindEntryIndexByName(before_drop, "r");
  ASSERT_TRUE(p_before.has_value());
  ASSERT_TRUE(z_before.has_value());
  ASSERT_TRUE(r_before.has_value());
  EXPECT_EQ(before_drop.entry_levels[*p_before], 0u);
  EXPECT_EQ(before_drop.entry_levels[*z_before], 1u);
  EXPECT_EQ(before_drop.entry_levels[*r_before], 1u);
  EXPECT_NEAR(before_drop.entry_self_times[*p_before], 599996.0, 1e-6);

  // Finishing drops retired `z` and transfers `z.unapplied_children_dur`
  // (263,000 us) back onto `p` without double-deducting surviving fillers
  // (`600000 - 4 - 263000 = 336996`).
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& after_drop = timeline_.timeline_data();
  const std::optional<size_t> p_after = FindEntryIndexByName(after_drop, "p");
  ASSERT_TRUE(p_after.has_value());
  EXPECT_NEAR(after_drop.entry_self_times[*p_after], 336996.0, 1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ZeroDurCloseLiftsClosedBehindOpenSpan) {
  // Chunk 1 opens zero-duration `os` at 1.0; Chunk 2 packs closed `x` [2, 2]
  // on level 1; Chunk 3 opens `y` [2, 2] on level 1 behind `x`; Chunk 4 closes
  // `os` at [1, 2] while `y` stays open, then Chunk 5 closes `y` at [2, 2].
  // `x` must lift back to level 0 rather than staying stranded on level 1.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "os", 1.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 7001, 1, 2, "x", 2.0, 0.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "y", 2.0, 0.0),
  };
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "os", 1.0, 1.0),
  };
  ParsedTraceEvents chunk5;
  chunk5.flame_events = {
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "y", 2.0, 0.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk5), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& actual = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(actual), UnorderedElementsAre("os", "x", "y"));
  EXPECT_THAT(actual.entry_levels, ElementsAre(0u, 0u, 0u));
  const std::optional<size_t> os_idx = FindEntryIndexByName(actual, "os");
  const std::optional<size_t> x_idx = FindEntryIndexByName(actual, "x");
  const std::optional<size_t> y_idx = FindEntryIndexByName(actual, "y");
  ASSERT_TRUE(os_idx.has_value());
  ASSERT_TRUE(x_idx.has_value());
  ASSERT_TRUE(y_idx.has_value());
  EXPECT_DOUBLE_EQ(actual.entry_start_times[*os_idx], 1.0);
  EXPECT_DOUBLE_EQ(actual.entry_total_times[*os_idx], 1.0);
  EXPECT_DOUBLE_EQ(actual.entry_self_times[*os_idx], 1.0);
  EXPECT_DOUBLE_EQ(actual.entry_start_times[*x_idx], 2.0);
  EXPECT_DOUBLE_EQ(actual.entry_total_times[*x_idx], 0.0);
  EXPECT_DOUBLE_EQ(actual.entry_start_times[*y_idx], 2.0);
  EXPECT_DOUBLE_EQ(actual.entry_total_times[*y_idx], 0.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_NonGrowingCloseLiftsClosedZeroDurChild) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9002, 1, 2, "parent", 1.0, 1.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "boundary_zero", 2.0, 0.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "later", 3.0, 1.0),
      MakeSpan(Phase::kComplete, 7003, 1, 2, "later_child", 3.2, 0.4),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1: positive-duration open `parent` [1, 2] with closed zero-duration
  // `boundary_zero` [2, 2] nested beneath it at its split boundary, plus a
  // later span + child reusing row 1 (`later_child` becomes row 1's rightmost).
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "parent", 1.0, 1.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "boundary_zero", 2.0, 0.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "later", 3.0, 1.0),
      MakeSpan(Phase::kComplete, 7003, 1, 2, "later_child", 3.2, 0.4),
  };
  // Chunk 2 closes `parent` at [1, 2] without growing (`!grew`); repacking must
  // lift `boundary_zero` to level 0 matching single-pass layout.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "parent", 1.0, 1.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data(),
                            /*self_time_tolerance=*/1e-6);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_RetiresUpdatedZeroDurChildOnAncestorClose) {
  // Chunk 1 opens G [0, 100] and 0-duration child A [10, 10].
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "A", 10.0, 0.0),
  };
  // Chunk 2 closes G and also sends a 0-duration kDurationBegin update for A;
  // A must still retire rather than reserving its row across future chunks.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "A", 10.0, 0.0),
  };
  // Chunk 3 adds S [110, 140]; must land on level 0 alongside G, not under A.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kComplete, 7001, 1, 2, "S", 110.0, 30.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    const std::optional<size_t> g_idx = FindEntryIndexByName(mid, "G");
    const std::optional<size_t> s_idx = FindEntryIndexByName(mid, "S");
    ASSERT_TRUE(g_idx.has_value());
    ASSERT_TRUE(s_idx.has_value());
    EXPECT_EQ(mid.entry_levels[*s_idx], mid.entry_levels[*g_idx]);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("G", "S"));
  const std::optional<size_t> g_idx = FindEntryIndexByName(data, "G");
  const std::optional<size_t> s_idx = FindEntryIndexByName(data, "S");
  ASSERT_TRUE(g_idx.has_value());
  ASSERT_TRUE(s_idx.has_value());
  EXPECT_EQ(data.entry_levels[*s_idx], data.entry_levels[*g_idx]);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*g_idx], 100.0);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*s_idx], 30.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_EqualTsLongerLateEndOfRetiredSpanRepacks) {
  // Single-pass reference:
  // - Level 0: A [0, 100] (self = 50)
  // - Level 1: B [10, 60] (self = 20)
  // - Level 2: C [20, 50] (self = 20)
  // - Level 3: D [20, 30] (self = 10)
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9003, 1, 2, "A", 0.0, 100.0),
      MakeSpan(Phase::kComplete, 8003, 1, 2, "B", 10.0, 50.0),
      MakeSpan(Phase::kComplete, 7002, 1, 2, "C", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "D", 20.0, 10.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "A", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "B", 10.0, 50.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "C", 20.0, 0.0),
  };
  // D [20, 30] nests under zero-duration C (leaving C.unapplied == 10).
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "A", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "B", 10.0, 50.0),
      MakeSpan(Phase::kComplete, 6001, 1, 2, "D", 20.0, 10.0),
  };
  // B closes, retiring C while A stays open and D [20, 30] is at track back.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 8003, 1, 2, "B", 10.0, 50.0),
  };
  // C [20, 50] closes at same ts=20 with longer dur=30 > D.dur=10 while A is
  // still open; must repack suffix so C precedes D and self-times stay exact.
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "C", 20.0, 30.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 2, "A", 0.0, 100.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ZeroDurOpenRepackRewindsOverlappingPrefix) {
  // P [0, 30] (closed) encloses zero-duration open O [10, 10]; C [50, 60]
  // follows. Out-of-order D [40, 45] forces a suffix repack that pulls in O;
  // rewinding split_idx must also include enclosing P so O cannot drop onto
  // level 0 overlapping P or swallow D/C.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9001, 1, 2, "P", 0.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "O", 10.0, 0.0),
      MakeSpan(Phase::kComplete, 7001, 1, 2, "C", 50.0, 10.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 6001, 1, 2, "D", 40.0, 5.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 8002, 1, 2, "O", 10.0, 15.0),
  };

  auto check_no_overlaps = [](const FlameChartTimelineData& data) {
    for (size_t i = 0; i < data.total_events(); ++i) {
      for (size_t j = i + 1; j < data.total_events(); ++j) {
        if (data.entry_levels[i] != data.entry_levels[j]) continue;
        const Microseconds a_s = data.entry_start_times[i];
        const Microseconds a_e = a_s + data.entry_total_times[i];
        const Microseconds b_s = data.entry_start_times[j];
        const Microseconds b_e = b_s + data.entry_total_times[j];
        EXPECT_FALSE(a_s < b_e && b_s < a_e);
      }
    }
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    check_no_overlaps(mid);
    const std::optional<size_t> p_idx = FindEntryIndexByName(mid, "P");
    const std::optional<size_t> o_idx = FindEntryIndexByName(mid, "O");
    const std::optional<size_t> d_idx = FindEntryIndexByName(mid, "D");
    const std::optional<size_t> c_idx = FindEntryIndexByName(mid, "C");
    ASSERT_TRUE(p_idx.has_value());
    ASSERT_TRUE(o_idx.has_value());
    ASSERT_TRUE(d_idx.has_value());
    ASSERT_TRUE(c_idx.has_value());
    EXPECT_GT(mid.entry_levels[*o_idx], mid.entry_levels[*p_idx]);
    EXPECT_EQ(mid.entry_levels[*d_idx], mid.entry_levels[*p_idx]);
    EXPECT_EQ(mid.entry_levels[*c_idx], mid.entry_levels[*p_idx]);
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  check_no_overlaps(data);
  const std::optional<size_t> p_idx = FindEntryIndexByName(data, "P");
  const std::optional<size_t> o_idx = FindEntryIndexByName(data, "O");
  ASSERT_TRUE(p_idx.has_value());
  ASSERT_TRUE(o_idx.has_value());
  EXPECT_GT(data.entry_levels[*o_idx], data.entry_levels[*p_idx]);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*p_idx], 15.0);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*o_idx], 15.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_BoundaryNewEventPullsOpenSpanIntoRepack) {
  // Active open `O [0, 10]` followed by `C [20, 30]`. Out-of-order zero-dur
  // `B [10, 10]` falls in the gap touching `O`'s end; `suffix_start` must
  // include `new_events.front()->ts` (10) so `O` is pulled into the repack and
  // `B` nests beneath `O` instead of overlapping `O` once `O` extends past 10.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "O", 0.0, 10.0),
      MakeSpan(Phase::kComplete, 8001, 1, 2, "C", 20.0, 10.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 7001, 1, 2, "B", 10.0, 0.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "O", 0.0, 15.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> o_idx = FindEntryIndexByName(data, "O");
  const std::optional<size_t> b_idx = FindEntryIndexByName(data, "B");
  const std::optional<size_t> c_idx = FindEntryIndexByName(data, "C");
  ASSERT_TRUE(o_idx.has_value());
  ASSERT_TRUE(b_idx.has_value());
  ASSERT_TRUE(c_idx.has_value());
  EXPECT_GT(data.entry_levels[*b_idx], data.entry_levels[*o_idx]);
  EXPECT_EQ(data.entry_levels[*c_idx], data.entry_levels[*o_idx]);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactionPinsPositiveDurRetiredOpenSpan) {
  constexpr int kFillerCount = 263000;
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1: `G [0, 600000]` and positive-duration open child `R [10, 20]`.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 900001, 1, 1, "G", 0.0, 600000.0),
      MakeSpan(Phase::kDurationBegin, 900002, 1, 1, "R", 10.0, 10.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);

  // Chunk 2: close `G` (retiring positive-duration `R`) and pack >262k
  // contiguous closed siblings on level 1 to trigger compaction and burst
  // coalescing on level 1.
  ParsedTraceEvents chunk2;
  chunk2.flame_events.reserve(kFillerCount + 2);
  chunk2.flame_events.push_back(
      MakeSpan(Phase::kDurationEnd, 900003, 1, 1, "G", 0.0, 600000.0));
  for (int i = 0; i < kFillerCount; ++i) {
    chunk2.flame_events.push_back(MakeSpan(Phase::kComplete,
                                           static_cast<EventId>(10 + i), 1, 1,
                                           "burst", 22.0 + i * 2.0, 1.0));
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  const size_t count_before_cancel = timeline_.timeline_data().total_events();
  const std::optional<size_t> g_before =
      FindEntryIndexByName(timeline_.timeline_data(), "G");
  ASSERT_TRUE(g_before.has_value());
  const Microseconds g_self_before =
      timeline_.timeline_data().entry_self_times[*g_before];

  // Cancelling `R` must remove only `R` (not a coalesced `burst` envelope) and
  // return only `R`'s 10 us self time to `G`.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 900004, 1, 1, "R", 10.0, 10.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_EQ(data.total_events(), count_before_cancel - 1);
  EXPECT_FALSE(FindEntryIndexByName(data, "R").has_value());
  const std::optional<size_t> g_after = FindEntryIndexByName(data, "G");
  ASSERT_TRUE(g_after.has_value());
  EXPECT_DOUBLE_EQ(data.entry_self_times[*g_after], g_self_before + 10.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_SameKeyEndThenLongerBeginKeepsBothSpans) {
  // Chunk 1 opens zero-duration `op` at ts=10.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "op", 10.0, 0.0),
  };
  // Chunk 2 closes Span 1 (`End(10, 0)`) and immediately starts Span 2
  // (`Begin(10, 80)`) at the same `(ts, name)` without any cancel in chunk 2.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "op", 10.0, 0.0),
      MakeSpan(Phase::kDurationBegin, 9003, 1, 2, "op", 10.0, 80.0),
  };
  // Chunk 3 cancels Span 2 (`Cancel(10, 80)`); Span 1 (already closed at dur=0)
  // must survive intact while only Span 2 is removed.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 9004, 1, 2, "op", 10.0, 80.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    ASSERT_EQ(mid.total_events(), 2u);
    EXPECT_TRUE(absl::c_is_sorted(mid.entry_start_times));
    EXPECT_DOUBLE_EQ(mid.entry_total_times[0], 80.0);
    EXPECT_DOUBLE_EQ(mid.entry_total_times[1], 0.0);
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 1u);
  EXPECT_EQ(data.GetEntryName(0), "op");
  EXPECT_DOUBLE_EQ(data.entry_start_times[0], 10.0);
  EXPECT_DOUBLE_EQ(data.entry_total_times[0], 0.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_SameKeyBeginNestsShorterCoStartingChild) {
  // Chunk 1 opens zero-duration `op` at ts=10.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "op", 10.0, 0.0),
  };
  // Chunk 2 closes it (`End(10, 0)`) and starts another `op` at the same
  // timestamp (`Begin(10, 50)`) enclosing `child [10, 40]`, which arrives
  // between them.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "op", 10.0, 0.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "child", 10.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 9003, 1, 2, "op", 10.0, 50.0),
  };
  // Chunk 3 cancels the second `op`, which must remove only it.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 9004, 1, 2, "op", 10.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    ASSERT_EQ(mid.total_events(), 3u);
    std::optional<size_t> long_op;
    for (size_t i = 0; i < mid.total_events(); ++i) {
      if (mid.GetEntryName(i) == "op" && mid.entry_total_times[i] == 50.0) {
        long_op = i;
      }
    }
    const std::optional<size_t> child = FindEntryIndexByName(mid, "child");
    ASSERT_TRUE(long_op.has_value());
    ASSERT_TRUE(child.has_value());
    EXPECT_LT(mid.entry_levels[*long_op], mid.entry_levels[*child]);
    EXPECT_DOUBLE_EQ(mid.entry_self_times[*long_op], 20.0);
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("op", "child"));
  const std::optional<size_t> op = FindEntryIndexByName(data, "op");
  ASSERT_TRUE(op.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*op], 0.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_SameKeyPiecesRepackWithRetiredOpenSpan) {
  // Chunk 1 opens `G [0, 100]`, and nested `R [10, 15]` and zero-duration `op`
  // at ts=10.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "G", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "R", 10.0, 5.0),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 2, "op", 10.0, 0.0),
  };
  // Chunk 2 closes `G`, retiring `R` and `op`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "G", 0.0, 100.0),
  };
  // Chunk 3 closes the retired `op` (`End(10, 0)`) and starts another `op` at
  // the same timestamp (`Begin(10, 50)`) enclosing `child [10, 40]`, which
  // arrives between them. They are repacked with the retired `R`, which must
  // stay tracked.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7002, 1, 2, "op", 10.0, 0.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "child", 10.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 7003, 1, 2, "op", 10.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  {
    const FlameChartTimelineData& mid = timeline_.timeline_data();
    EXPECT_TRUE(absl::c_is_sorted(mid.entry_start_times));
    std::optional<size_t> long_op;
    for (size_t i = 0; i < mid.total_events(); ++i) {
      if (mid.GetEntryName(i) == "op" && mid.entry_total_times[i] == 50.0) {
        long_op = i;
      }
    }
    const std::optional<size_t> child = FindEntryIndexByName(mid, "child");
    ASSERT_TRUE(long_op.has_value());
    ASSERT_TRUE(child.has_value());
    EXPECT_LT(mid.entry_levels[*long_op], mid.entry_levels[*child]);
  }
  // The stream ends without closing `R` or the second `op`, which are dropped.
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("G", "op", "child"));
  const std::optional<size_t> op = FindEntryIndexByName(data, "op");
  ASSERT_TRUE(op.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*op], 0.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_GrownZeroDurOpenSpanNestsInLongerSibling) {
  // Chunk 1 opens zero-duration `Q` at ts=10.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "Q", 10.0, 0.0),
  };
  // Chunk 2 grows `Q` to `[10, 30]` and adds `N [10, 60]`, which encloses it.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 2, "Q", 10.0, 20.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "N", 10.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 2u);
  EXPECT_TRUE(absl::c_is_sorted(data.entry_start_times));
  const std::optional<size_t> q = FindEntryIndexByName(data, "Q");
  const std::optional<size_t> n = FindEntryIndexByName(data, "N");
  ASSERT_TRUE(q.has_value());
  ASSERT_TRUE(n.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*q], 20.0);
  EXPECT_LT(data.entry_levels[*n], data.entry_levels[*q]);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*n], 30.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelBoundaryGrownPreservesParentSelf) {
  // `O1 [0, 200]` has child `K [10, 110]` (`O1.self == 100`). Boundary
  // `O2 [200, 200]` grows to `[200, 250]` while `O1` stays at `[0, 200]`, so
  // `O2`'s growth is not deducted from `O1`. Cancelling `O2` must not treat
  // adjacent `O1` (end == 200 == O2.start) as `O2`'s enclosing parent.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "O1", 0.0, 200.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "K", 10.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "O2", 200.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "O2", 200.0, 50.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8003, 1, 2, "O2", 200.0, 50.0),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "O1", 0.0, 200.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("O1", "K"));
  const std::optional<size_t> o1_idx = FindEntryIndexByName(data, "O1");
  ASSERT_TRUE(o1_idx.has_value());
  EXPECT_DOUBLE_EQ(data.entry_self_times[*o1_idx], 100.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelOnlyTrackDoesNotPolluteKnownTracks) {
  ParsedTraceEvents chunk;
  TraceEvent sync_cancel =
      MakeSpan(Phase::kDurationCancel, 101, 1, 2, "ghost_sync", 10.0, 50.0);
  TraceEvent async_cancel =
      MakeSpan(Phase::kDurationCancel, 102, 1, 3, "ghost_async", 20.0, 50.0);
  async_cancel.is_async = true;
  chunk.flame_events = {std::move(sync_cancel), std::move(async_cancel)};

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_FALSE(data_provider_.HasKnownTracks());
  EXPECT_EQ(timeline_.timeline_data().total_events(), 0u);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CancelConsumesLifoKeepsReemittedSpan) {
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "outer", 0.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "dup", 10.0, 40.0),
      // Slightly offset within split-piece tolerance so both open spans exist
      // simultaneously in `cached.open_spans` and both match a cancel at 10.0.
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "dup", 10.0 + 5e-8, 20.0),
  };
  // First cancel consumes only the innermost `dup` (LIFO), leaving the outer
  // `dup` intact. Second batch cancels the remaining `dup` and immediately
  // re-emits a new `dup` that closes at [10, 90].
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8003, 1, 2, "dup", 10.0, 25.0),
  };
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationCancel, 8004, 1, 2, "dup", 10.0, 45.0),
      MakeSpan(Phase::kDurationBegin, 8005, 1, 2, "dup", 10.0, 30.0),
      MakeSpan(Phase::kDurationEnd, 8006, 1, 2, "dup", 10.0, 80.0),
      MakeSpan(Phase::kDurationEnd, 9002, 1, 2, "outer", 0.0, 200.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  // Outer `outer` + the outer `dup` (dur 40.0) remain after LIFO cancel.
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              UnorderedElementsAre("outer", "dup"));
  const std::optional<size_t> mid_dup_idx =
      FindEntryIndexByName(timeline_.timeline_data(), "dup");
  ASSERT_TRUE(mid_dup_idx.has_value());
  EXPECT_DOUBLE_EQ(timeline_.timeline_data().entry_total_times[*mid_dup_idx],
                   40.0);

  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_THAT(GetEntryNames(data), UnorderedElementsAre("outer", "dup"));
  const std::optional<size_t> dup_idx = FindEntryIndexByName(data, "dup");
  ASSERT_TRUE(dup_idx.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*dup_idx], 80.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_FinishingDropsUnclosedBeforeCompaction) {
  // Total closed spans = 590,000 (under global cap 600,000) with tid 1 having
  // 200,000 closed spans (under per-track cap 262,144). Adding 65,000 unclosed
  // spans on tid 1 in the finishing batch pushes BOTH tid 1 (265,000) and
  // global total (655,000) over budget, but `DropOpenSpans()` must run before
  // per-track and global compaction so zero closed spans are evicted.
  constexpr int kClosedTid1 = 200000;
  constexpr int kClosedTid2 = 200000;
  constexpr int kClosedTid3 = 190000;
  constexpr int kUnclosedTid1 = 65000;
  constexpr size_t kTotalClosed = kClosedTid1 + kClosedTid2 + kClosedTid3;

  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  ParsedTraceEvents chunk1;
  chunk1.flame_events.reserve(kTotalClosed + 10);
  chunk1.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  chunk1.flame_events.push_back(CreateThreadEvent(1, 1, "track_1"));
  chunk1.flame_events.push_back(CreateThreadEvent(1, 2, "track_2"));
  chunk1.flame_events.push_back(CreateThreadEvent(1, 3, "track_3"));
  for (int i = 0; i < kClosedTid1; ++i) {
    chunk1.flame_events.push_back(MakeSpan(Phase::kComplete,
                                           static_cast<EventId>(10 + i), 1, 1,
                                           "closed", i * 2.0, 1.0));
  }
  for (int i = 0; i < kClosedTid2; ++i) {
    chunk1.flame_events.push_back(MakeSpan(Phase::kComplete,
                                           static_cast<EventId>(1000000 + i), 1,
                                           2, "closed", i * 2.0, 1.0));
  }
  for (int i = 0; i < kClosedTid3; ++i) {
    chunk1.flame_events.push_back(MakeSpan(Phase::kComplete,
                                           static_cast<EventId>(2000000 + i), 1,
                                           3, "closed", i * 2.0, 1.0));
  }
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_FALSE(data_provider_.was_compacted());

  ParsedTraceEvents finishing_chunk;
  finishing_chunk.flame_events.reserve(kUnclosedTid1);
  for (int i = 0; i < kUnclosedTid1; ++i) {
    finishing_chunk.flame_events.push_back(
        MakeSpan(Phase::kDurationBegin, static_cast<EventId>(3000000 + i), 1, 1,
                 "abandoned", (kClosedTid1 + i) * 2.0, 1.0));
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(finishing_chunk),
                                              timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_FALSE(data_provider_.was_compacted());
  EXPECT_EQ(timeline_.timeline_data().total_events(), kTotalClosed);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_CompactedRepackTracksZeroDurOpenChildDur) {
  constexpr int kFillerCount = 263000;
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  ParsedTraceEvents chunk1;
  chunk1.flame_events.reserve(kFillerCount + 10);
  chunk1.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  chunk1.flame_events.push_back(CreateThreadEvent(1, 1, "XLA Ops"));
  for (int i = 0; i < kFillerCount; ++i) {
    chunk1.flame_events.push_back(MakeSpan(Phase::kComplete,
                                           static_cast<EventId>(10 + i), 1, 1,
                                           "filler", i * 2.0, 1.0));
  }
  chunk1.flame_events.push_back(
      MakeSpan(Phase::kDurationBegin, 900001, 1, 1, "O", 600000.0, 0.0));
  chunk1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 900002, 1, 1, "tail", 600100.0, 10.0));
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Out-of-order child `C [600020, 600050]` triggers suffix repack on the
  // compacted track with restored zero-duration open span `O`.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kComplete, 900003, 1, 1, "C", 600020.0, 30.0),
  };
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);

  // Closing `O [600000, 600200]` must deduct both `C` (30) and `tail` (10).
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 900004, 1, 1, "O", 600000.0, 200.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> o_idx = FindEntryIndexByName(data, "O");
  ASSERT_TRUE(o_idx.has_value());
  EXPECT_DOUBLE_EQ(data.entry_total_times[*o_idx], 200.0);
  EXPECT_DOUBLE_EQ(data.entry_self_times[*o_idx], 160.0);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_FinishingFlushClearsRemovedOpenSpans) {
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 2, "while.747", 60.0, 40.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  // while.747 never closes, so the finishing flush drops it.
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                                          timeline_));
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("fusion.1"));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_EmptyTraceClearsRemovedOpenSpans) {
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.ResetObservedLayoutForRemovedSpans(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  EXPECT_FALSE(data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(),
                                                           timeline_));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

TEST_F(
    DataProviderTest,
    AppendTraceEventsIncremental_ZeroDurationBoundaryBeginPacksBelowAncestors) {
  // Mirrors chunk split boundaries where still-open ancestors are flushed at
  // `split_ts` together with a newly opened nested child
  // (`Phase::kDurationBegin`, `ts == split_ts`, `dur == 0.0`).
  // - Track 0: while.2682 [100, 400]
  // - Track 1: conditional.1368 [150, 260], conditional.1369 [270, 390]
  // - Track 2: call-done.23 [200, 240] (opened at chunk 1 boundary t=200),
  //            call-done.30 [300, 350] (opened at chunk 2 boundary t=300, stays
  //            zero-duration across an intermediate chunk 3 before closing in
  //            chunk 4).
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1004, 1, 2, "while.2682", 100.0, 300.0),
      MakeSpan(Phase::kComplete, 2002, 1, 2, "conditional.1368", 150.0, 110.0),
      MakeSpan(Phase::kComplete, 3002, 1, 2, "call-done.23", 200.0, 40.0),
      MakeSpan(Phase::kComplete, 4004, 1, 2, "conditional.1369", 270.0, 120.0),
      MakeSpan(Phase::kComplete, 5004, 1, 2, "call-done.30", 300.0, 50.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 ends at split_ts = 200.0; call-done.23 opens at t=200.0 with dur=0.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 1001, 1, 2, "while.2682", 100.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 2001, 1, 2, "conditional.1368", 150.0,
               50.0),
      MakeSpan(Phase::kDurationBegin, 3001, 1, 2, "call-done.23", 200.0, 0.0),
  };

  // Chunk 2 closes conditional.1368 and call-done.23, and opens
  // conditional.1369 + zero-duration boundary call-done.30 at split_ts = 300.0.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 1002, 1, 2, "while.2682", 100.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 2002, 1, 2, "conditional.1368", 150.0,
               110.0),
      MakeSpan(Phase::kDurationEnd, 3002, 1, 2, "call-done.23", 200.0, 40.0),
      MakeSpan(Phase::kDurationBegin, 4002, 1, 2, "conditional.1369", 270.0,
               30.0),
      MakeSpan(Phase::kDurationBegin, 5002, 1, 2, "call-done.30", 300.0, 0.0),
  };

  // Chunk 3 has no update for call-done.30 yet (keeps its track reserved).
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationBegin, 1003, 1, 2, "while.2682", 100.0, 230.0),
      MakeSpan(Phase::kDurationBegin, 4003, 1, 2, "conditional.1369", 270.0,
               60.0),
  };

  // Chunk 4 closes while.2682, conditional.1369, and call-done.30.
  ParsedTraceEvents chunk4;
  chunk4.flame_events = {
      MakeSpan(Phase::kDurationEnd, 1004, 1, 2, "while.2682", 100.0, 300.0),
      MakeSpan(Phase::kDurationEnd, 4004, 1, 2, "conditional.1369", 270.0,
               120.0),
      MakeSpan(Phase::kDurationEnd, 5004, 1, 2, "call-done.30", 300.0, 50.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk4), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ZeroDurOpenProxyReservesTrack) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 103, 1, 2, "parent", 100.0, 200.0),
      MakeSpan(Phase::kComplete, 203, 1, 2, "child_open", 200.0, 60.0),
      MakeSpan(Phase::kComplete, 300, 1, 2, "boundary_nested", 200.0, 5.0),
      MakeSpan(Phase::kComplete, 301, 1, 2, "nested_leaf", 210.0, 10.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1: parent [100, 200] (open) + zero-duration child_open at split_ts =
  // 200 (open, track 1).
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 101, 1, 2, "parent", 100.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 201, 1, 2, "child_open", 200.0, 0.0),
  };

  // Chunk 2: parent extends to 250, child_open has no update yet, and two
  // nested children ([200, 205] at child_open's start and [210, 220] after it)
  // arrive. Track 1 must remain reserved for child_open, and both children must
  // pack on track 2 and deduct self time from child_open rather than parent.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 102, 1, 2, "parent", 100.0, 150.0),
      MakeSpan(Phase::kComplete, 300, 1, 2, "boundary_nested", 200.0, 5.0),
      MakeSpan(Phase::kComplete, 301, 1, 2, "nested_leaf", 210.0, 10.0),
  };

  // Chunk 3: parent closes [100, 300] and child_open closes [200, 260].
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 103, 1, 2, "parent", 100.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 203, 1, 2, "child_open", 200.0, 60.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 4u);
  EXPECT_EQ(data.GetEntryName(0), "parent");
  EXPECT_EQ(data.EntryLevel(0), 0);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(0), 200.0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(0), 140.0);
  EXPECT_EQ(data.GetEntryName(1), "child_open");
  EXPECT_EQ(data.EntryLevel(1), 1);
  EXPECT_DOUBLE_EQ(data.EntryTotalUs(1), 60.0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(1), 45.0);
  EXPECT_EQ(data.GetEntryName(2), "boundary_nested");
  EXPECT_EQ(data.EntryLevel(2), 2);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(2), 5.0);
  EXPECT_EQ(data.GetEntryName(3), "nested_leaf");
  EXPECT_EQ(data.EntryLevel(3), 2);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(3), 10.0);

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_SameTsNestedZeroDurOpenProxiesKeepOrder) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 103, 1, 2, "parent", 200.0, 100.0),
      MakeSpan(Phase::kComplete, 203, 1, 2, "child_open", 200.0, 60.0),
      MakeSpan(Phase::kComplete, 301, 1, 2, "nested_leaf", 210.0, 15.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1: both parent (track 0) and child_open (track 1) open at the same
  // chunk-split boundary timestamp t = 200 with dur = 0.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 101, 1, 2, "parent", 200.0, 0.0),
      MakeSpan(Phase::kDurationBegin, 201, 1, 2, "child_open", 200.0, 0.0),
  };

  // Chunk 2: parent receives a continuation update (dur = 50) while child_open
  // stays at dur = 0. Proxy sorting must still keep parent before child_open so
  // nested_leaf deducts self time from child_open rather than parent.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 102, 1, 2, "parent", 200.0, 50.0),
      MakeSpan(Phase::kComplete, 301, 1, 2, "nested_leaf", 210.0, 15.0),
  };

  // Chunk 3: parent closes [200, 300] and child_open closes [200, 260].
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 103, 1, 2, "parent", 200.0, 100.0),
      MakeSpan(Phase::kDurationEnd, 203, 1, 2, "child_open", 200.0, 60.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);
  EXPECT_EQ(data.GetEntryName(0), "parent");
  EXPECT_EQ(data.EntryLevel(0), 0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(0), 40.0);
  EXPECT_EQ(data.GetEntryName(1), "child_open");
  EXPECT_EQ(data.EntryLevel(1), 1);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(1), 45.0);
  EXPECT_EQ(data.GetEntryName(2), "nested_leaf");
  EXPECT_EQ(data.EntryLevel(2), 2);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(2), 15.0);

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(
    DataProviderTest,
    AppendTraceEventsIncremental_ZeroDurCompleteBeforeZeroDurBeginAtSplitTs) {
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 102, 1, 2, "parent", 100.0, 200.0),
      MakeSpan(Phase::kComplete, 202, 1, 2, "child_open", 200.0, 60.0),
      MakeSpan(Phase::kComplete, 300, 1, 2, "instant_at_split", 200.0, 0.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Chunk 1 delivers a zero-duration kComplete ahead of a co-timestamped
  // zero-duration kDurationBegin at split_ts = 200. Phase ranking must order
  // kDurationBegin first so the two spans do not overlap on track 1.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 101, 1, 2, "parent", 100.0, 100.0),
      MakeSpan(Phase::kComplete, 300, 1, 2, "instant_at_split", 200.0, 0.0),
      MakeSpan(Phase::kDurationBegin, 201, 1, 2, "child_open", 200.0, 0.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 102, 1, 2, "parent", 100.0, 200.0),
      MakeSpan(Phase::kDurationEnd, 202, 1, 2, "child_open", 200.0, 60.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(
    DataProviderTest,
    AppendTraceEventsIncremental_OrphanedZeroDurOpenChildRetiredOnParentClose) {
  // Chunk 1: parent [100, 200] (open) + nested zero-duration child_open at 200.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kDurationBegin, 101, 1, 2, "parent", 100.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 201, 1, 2, "child_open", 200.0, 0.0),
  };

  // Chunk 2: parent closes [100, 400] without closing child_open (e.g.
  // truncated capture), a sibling [250, 350] runs inside [200, 400], and a
  // later root [500, 600] arrives. Also open a zero-duration ancestor + child
  // pair at 800 to cover the zero-duration closing ancestor case.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationEnd, 102, 1, 2, "parent", 100.0, 300.0),
      MakeSpan(Phase::kComplete, 251, 1, 2, "sibling_in_parent", 250.0, 100.0),
      MakeSpan(Phase::kComplete, 301, 1, 2, "later_root_chunk2", 500.0, 100.0),
      MakeSpan(Phase::kDurationBegin, 401, 1, 2, "zero_parent", 800.0, 0.0),
      MakeSpan(Phase::kDurationBegin, 402, 1, 2, "zero_child_open", 800.0, 0.0),
  };

  // Chunk 3: zero_parent closes with dur=0 (retiring zero_child_open), and a
  // later root [900, 1000] arrives in the same slice.
  ParsedTraceEvents chunk3;
  chunk3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 403, 1, 2, "zero_parent", 800.0, 0.0),
      MakeSpan(Phase::kComplete, 302, 1, 2, "later_root_chunk3", 900.0, 100.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk3), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 7u);
  absl::flat_hash_map<std::string, size_t> index_by_name;
  for (size_t i = 0; i < data.total_events(); ++i) {
    index_by_name.emplace(std::string(data.GetEntryName(i)), i);
  }
  ASSERT_TRUE(index_by_name.contains("parent"));
  EXPECT_EQ(data.EntryLevel(index_by_name["parent"]), 0);
  EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(index_by_name["parent"]), 200.0);
  ASSERT_TRUE(index_by_name.contains("child_open"));
  EXPECT_EQ(data.EntryLevel(index_by_name["child_open"]), 1);
  ASSERT_TRUE(index_by_name.contains("sibling_in_parent"));
  EXPECT_EQ(data.EntryLevel(index_by_name["sibling_in_parent"]), 1);
  ASSERT_TRUE(index_by_name.contains("later_root_chunk2"));
  EXPECT_EQ(data.EntryLevel(index_by_name["later_root_chunk2"]), 0);
  ASSERT_TRUE(index_by_name.contains("zero_parent"));
  EXPECT_EQ(data.EntryLevel(index_by_name["zero_parent"]), 0);
  ASSERT_TRUE(index_by_name.contains("zero_child_open"));
  EXPECT_EQ(data.EntryLevel(index_by_name["zero_child_open"]), 1);
  ASSERT_TRUE(index_by_name.contains("later_root_chunk3"));
  EXPECT_EQ(data.EntryLevel(index_by_name["later_root_chunk3"]), 0);
}

TEST_F(
    DataProviderTest,
    UniformTrackBudgetPreservesHighEventCountTracksWithoutDevicePidHeuristics) {
  ParsedTraceEvents batch =
      CreateSingleTrackBatch(/*pid=*/1, /*tid=*/1, "XLA Ops", 70005);
  batch.flame_events.push_back(CreateProcessEvent(701, "/host:CPU"));
  batch.flame_events.push_back(CreateThreadEvent(701, 1, "thread_0"));
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 1, 1, 1, "tpu_op", 10.0, 5.0));
  AppendSpanSeries(batch.flame_events, /*base_id=*/10, /*pid=*/701, /*tid=*/1,
                   "host_op", 70000);

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_,
                                              TimelineFlushMode::kAutoFlush);
  EXPECT_FALSE(data_provider_.was_compacted());
  EXPECT_EQ(timeline_.timeline_data().total_events(), 70001u);
  data_provider_.FinishIncrementalLoad();
}

TEST_F(DataProviderTest,
       IncrementalLoadStitchesFrameworkNameScopeAndOpsAcrossBatches) {
  // Single-pass baseline on "/device:TPU:0" with "XLA Modules", multi-level
  // "Framework Name Scope" (including 1 ns tie-break shrink and +1 ps
  // duplicate-name nested scope disambiguation), "Framework Ops", and "XLA
  // Ops".
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 7003, 1, 1, "jit_train_step(1)", 10.0, 290.0),

      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 8003, 1, 2, "jit(train_step)", 10.0, 290.0),
      MakeSpan(Phase::kComplete, 8013, 1, 2, "call_exported", 10.0, 289.999),
      MakeSpan(Phase::kComplete, 8023, 1, 2, "jit(train_step)", 10.000001,
               289.998999),
      MakeSpan(Phase::kComplete, 8033, 1, 2, "while", 20.0, 240.0),
      MakeSpan(Phase::kComplete, 8041, 1, 2, "layer_0", 20.0, 70.0),
      MakeSpan(Phase::kComplete, 8043, 1, 2, "layer_1", 110.0, 150.0),

      CreateThreadEvent(1, 3, "Framework Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      MakeSpan(Phase::kComplete, 8101, 1, 3, "MatMul", 20.0, 70.0),
      MakeSpan(Phase::kComplete, 8103, 1, 3, "While", 110.0, 150.0),
      MakeSpan(Phase::kComplete, 8104, 1, 3, "AddV2", 265.0, 20.0),

      CreateThreadEvent(1, 4, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 4, "4"),
      MakeSpan(Phase::kComplete, 9003, 1, 4, "while.10", 20.0, 240.0),
      MakeSpan(Phase::kComplete, 9101, 1, 4, "fusion.1", 20.0, 70.0),
      MakeSpan(Phase::kComplete, 9102, 1, 4, "fusion.2", 110.0, 70.0),
      MakeSpan(Phase::kComplete, 9103, 1, 4, "fusion.3", 190.0, 70.0),
  };

  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  // Batch 1 ([10.0, 100.0]): outer scopes and while.10 emit kDurationBegin
  // preview rects aligned with DerivedLineCoalescer::EmitLevels; layer_0,
  // MatMul, and fusion.1 complete in Batch 1.
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kDurationBegin, 7001, 1, 1, "jit_train_step(1)", 10.0,
               90.0),

      CreateThreadEvent(1, 2, "Framework Name Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kDurationBegin, 8001, 1, 2, "jit(train_step)", 10.0,
               90.0),
      MakeSpan(Phase::kDurationBegin, 8011, 1, 2, "call_exported", 10.0,
               89.999),
      MakeSpan(Phase::kDurationBegin, 8021, 1, 2, "jit(train_step)", 10.000001,
               89.998999),
      MakeSpan(Phase::kDurationBegin, 8031, 1, 2, "while", 20.0, 79.999),
      MakeSpan(Phase::kComplete, 8041, 1, 2, "layer_0", 20.0, 70.0),

      CreateThreadEvent(1, 3, "Framework Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      MakeSpan(Phase::kComplete, 8101, 1, 3, "MatMul", 20.0, 70.0),

      CreateThreadEvent(1, 4, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 4, "4"),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 4, "while.10", 20.0, 80.0),
      MakeSpan(Phase::kComplete, 9101, 1, 4, "fusion.1", 20.0, 70.0),
  };

  // Batch 2 ([100.0, 200.0]): extends outer scope and while.10 rects; opens
  // layer_1 and While as kDurationBegin previews up to the Pass 2 watermark;
  // completes fusion.2.
  ParsedTraceEvents batch2;
  batch2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 7002, 1, 1, "jit_train_step(1)", 10.0,
               190.0),
      MakeSpan(Phase::kDurationBegin, 8002, 1, 2, "jit(train_step)", 10.0,
               190.0),
      MakeSpan(Phase::kDurationBegin, 8012, 1, 2, "call_exported", 10.0,
               189.999),
      MakeSpan(Phase::kDurationBegin, 8022, 1, 2, "jit(train_step)", 10.000001,
               189.998999),
      MakeSpan(Phase::kDurationBegin, 8032, 1, 2, "while", 20.0, 179.999),
      MakeSpan(Phase::kDurationBegin, 8042, 1, 2, "layer_1", 110.0, 89.999),
      MakeSpan(Phase::kDurationBegin, 8102, 1, 3, "While", 110.0, 90.0),
      MakeSpan(Phase::kDurationBegin, 9002, 1, 4, "while.10", 20.0, 180.0),
      MakeSpan(Phase::kComplete, 9102, 1, 4, "fusion.2", 110.0, 70.0),
  };

  // Batch 3 ([200.0, 300.0]): closes all open rects via kDurationEnd and adds
  // AddV2 + fusion.3.
  ParsedTraceEvents batch3;
  batch3.flame_events = {
      MakeSpan(Phase::kDurationEnd, 7003, 1, 1, "jit_train_step(1)", 10.0,
               290.0),
      MakeSpan(Phase::kDurationEnd, 8003, 1, 2, "jit(train_step)", 10.0, 290.0),
      MakeSpan(Phase::kDurationEnd, 8013, 1, 2, "call_exported", 10.0, 289.999),
      MakeSpan(Phase::kDurationEnd, 8023, 1, 2, "jit(train_step)", 10.000001,
               289.998999),
      MakeSpan(Phase::kDurationEnd, 8033, 1, 2, "while", 20.0, 240.0),
      MakeSpan(Phase::kDurationEnd, 8043, 1, 2, "layer_1", 110.0, 150.0),
      MakeSpan(Phase::kDurationEnd, 8103, 1, 3, "While", 110.0, 150.0),
      MakeSpan(Phase::kComplete, 8104, 1, 3, "AddV2", 265.0, 20.0),
      MakeSpan(Phase::kDurationEnd, 9003, 1, 4, "while.10", 20.0, 240.0),
      MakeSpan(Phase::kComplete, 9103, 1, 4, "fusion.3", 190.0, 70.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  EXPECT_EQ(timeline_.timeline_data().total_events(), 9u);

  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  // Existing 6 open rects stretch in place; only layer_1, While, and fusion.2
  // are newly added -> 12 entries.
  EXPECT_EQ(timeline_.timeline_data().total_events(), 12u);

  data_provider_.AppendTraceEventsIncremental(std::move(batch3), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data(),
                            /*self_time_tolerance=*/1e-9);
}

TEST_F(DataProviderTest,
       PerTrackCompactionPreservesOpenSpansRecentTailAndSparseArgs) {
  constexpr int kNumLeafEvents = 265000;
  constexpr absl::string_view kOpenRootName = "open_root";
  constexpr absl::string_view kTailLeafName = "tail_leaf";
  ParsedTraceEvents batch = CreateSingleTrackBatch(
      /*pid=*/1, /*tid=*/1, "XLA Ops", kNumLeafEvents + 3);

  TraceEvent open_root = MakeSpan(Phase::kDurationBegin, 999999, /*pid=*/1,
                                  /*tid=*/1, kOpenRootName, /*ts=*/0.0,
                                  /*dur=*/600000.0);
  open_root.has_group_id = true;
  open_root.group_id = 42;
  open_root.args = {{"custom_key", "open_val"}};
  batch.flame_events.push_back(std::move(open_root));

  AppendSpanSeries(batch.flame_events, /*base_id=*/10, /*pid=*/1, /*tid=*/1,
                   "leaf_op", kNumLeafEvents - 1, /*start_ts=*/1.0);
  TraceEvent tail_leaf = MakeSpan(
      Phase::kComplete, static_cast<EventId>(10 + kNumLeafEvents - 1),
      /*pid=*/1, /*tid=*/1, kTailLeafName,
      static_cast<Microseconds>(1.0 + (kNumLeafEvents - 1) * 2.0), 1.0);
  tail_leaf.has_group_id = true;
  tail_leaf.group_id = 77;
  tail_leaf.args = {{"tail_key", "tail_val"}};
  batch.flame_events.push_back(std::move(tail_leaf));

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_FALSE(data_provider_.last_load_was_refetch());
  EXPECT_THAT(data.total_events(),
              AllOf(Gt(100000u), Lt(static_cast<size_t>(kNumLeafEvents + 1))));

  const std::optional<size_t> open_idx =
      FindEntryIndexByName(data, kOpenRootName);
  ASSERT_THAT(open_idx, Ne(std::nullopt));
  const absl::flat_hash_map<std::string, std::string> open_args =
      data.GetEntryArgs(*open_idx);
  EXPECT_THAT(open_args, AllOf(Contains(Pair("custom_key", "open_val")),
                               Contains(Pair("group_id", "42"))));

  const std::optional<size_t> tail_idx =
      FindEntryIndexByName(data, kTailLeafName);
  ASSERT_THAT(tail_idx, Ne(std::nullopt));
  const absl::flat_hash_map<std::string, std::string> tail_args =
      data.GetEntryArgs(*tail_idx);
  EXPECT_THAT(tail_args, AllOf(Contains(Pair("tail_key", "tail_val")),
                               Contains(Pair("group_id", "77"))));
}

TEST_F(DataProviderTest,
       GlobalCompactionCompactsLargeTracksAndPreservesSmallTracks) {
  constexpr int kLargeTrackEvents = 210000;
  constexpr int kSmallTrackEvents = 500;
  ParsedTraceEvents batch;
  batch.flame_events.reserve(3 * kLargeTrackEvents + kSmallTrackEvents + 10);
  batch.flame_events.push_back(CreateProcessEvent(1, kDefaultTpuDeviceName));
  for (ThreadId tid = 1; tid <= 3; ++tid) {
    batch.flame_events.push_back(
        CreateThreadEvent(1, tid, absl::StrCat("large_track_", tid)));
    AppendSpanSeries(batch.flame_events, static_cast<EventId>(tid) * 1000000,
                     /*pid=*/1, tid, "large_track_op", kLargeTrackEvents);
  }
  batch.flame_events.push_back(CreateThreadEvent(1, 4, "small_track"));
  AppendSpanSeries(batch.flame_events, /*base_id=*/4000000, /*pid=*/1,
                   /*tid=*/4, "small_track_op", kSmallTrackEvents);

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_THAT(data.total_events(), AllOf(Gt(300000u), Lt(600000u)));
  EXPECT_EQ(absl::c_count(GetEntryNames(data), "small_track_op"),
            kSmallTrackEvents);
}

TEST_F(DataProviderTest,
       GlobalCompactionScalesFloorsForManyTracksAndMultiRowTracks) {
  constexpr int kManyTracks = 800;
  constexpr int kSpansPerTrack = 900;
  ParsedTraceEvents many_tracks_batch;
  many_tracks_batch.flame_events.reserve(kManyTracks * (kSpansPerTrack + 1) +
                                         2);
  many_tracks_batch.flame_events.push_back(
      CreateProcessEvent(1, kDefaultTpuDeviceName));
  for (int t = 1; t <= kManyTracks; ++t) {
    const ThreadId tid = static_cast<ThreadId>(t);
    many_tracks_batch.flame_events.push_back(
        CreateThreadEvent(1, tid, absl::StrCat("track_", t)));
    AppendSpanSeries(many_tracks_batch.flame_events,
                     static_cast<EventId>(t * 10000), /*pid=*/1, tid, "op",
                     kSpansPerTrack);
  }
  const FlameChartTimelineData& many_tracks_data = IngestSingleIncrementalBatch(
      data_provider_, timeline_, std::move(many_tracks_batch));
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LT(many_tracks_data.total_events(), 400000u);

  data_provider_.Reset();
  timeline_.ResetForNewDataset();

  constexpr int kMultiRowTracks = 64;
  constexpr int kNumRows = 8;
  constexpr int kSpansPerRow = 2000;
  ParsedTraceEvents multi_row_batch;
  multi_row_batch.flame_events.reserve(
      kMultiRowTracks * (kNumRows * kSpansPerRow + 1) + 2);
  multi_row_batch.flame_events.push_back(
      CreateProcessEvent(1, kDefaultTpuDeviceName));
  for (int t = 1; t <= kMultiRowTracks; ++t) {
    const ThreadId tid = static_cast<ThreadId>(t);
    multi_row_batch.flame_events.push_back(
        CreateThreadEvent(1, tid, absl::StrCat("track_", t)));
    for (int i = 0; i < kSpansPerRow; ++i) {
      const Microseconds base_ts = static_cast<Microseconds>(i * 20);
      for (int r = 0; r < kNumRows; ++r) {
        multi_row_batch.flame_events.push_back(MakeSpan(
            Phase::kComplete,
            static_cast<EventId>((t * kSpansPerRow + i) * kNumRows + r + 1),
            /*pid=*/1, tid, "nested_op", base_ts,
            static_cast<Microseconds>(10 - r)));
      }
    }
  }
  const FlameChartTimelineData& multi_row_data = IngestSingleIncrementalBatch(
      data_provider_, timeline_, std::move(multi_row_batch));
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LT(multi_row_data.total_events(), 400000u);
}

TEST_F(DataProviderTest,
       CompactionExemptsXlaModulesTrackForSubsequentHloModuleLookup) {
  constexpr int kNumModules = 1500;
  constexpr int kFillerTrackEvents = 210000;
  ParsedTraceEvents batch1;
  batch1.flame_events.reserve(kNumModules + 3 * kFillerTrackEvents + 10);
  batch1.flame_events.push_back(CreateProcessEvent(1, kDefaultTpuDeviceName));
  batch1.flame_events.push_back(CreateThreadEvent(1, 1, "XLA Modules"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 2, "XLA Ops"));
  for (int m = 0; m < kNumModules; ++m) {
    batch1.flame_events.push_back(
        MakeSpan(Phase::kComplete, static_cast<EventId>(100 + m), /*pid=*/1,
                 /*tid=*/1, absl::StrCat("jit_step_", m, "(", m, ")"),
                 static_cast<Microseconds>(m * 100), 50.0));
  }
  for (ThreadId tid = 3; tid <= 5; ++tid) {
    batch1.flame_events.push_back(
        CreateThreadEvent(1, tid, absl::StrCat("filler_", tid)));
    AppendSpanSeries(batch1.flame_events, static_cast<EventId>(tid) * 1000000,
                     /*pid=*/1, tid, "filler_op", kFillerTrackEvents);
  }

  ParsedTraceEvents batch2;
  AppendSpanSeries(batch2.flame_events, /*base_id=*/9000000, /*pid=*/1,
                   /*tid=*/2, "fusion_op", kNumModules, /*start_ts=*/10.0,
                   /*step_ts=*/100.0, /*dur=*/5.0);

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  EXPECT_TRUE(data_provider_.was_compacted());
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  size_t fusion_count = 0;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryName(i) == "fusion_op") {
      ++fusion_count;
      EXPECT_NE(data.GetEntryArgs(i).at("hlo_module"), "default");
    }
  }
  EXPECT_EQ(fusion_count, static_cast<size_t>(kNumModules));
}

TEST_F(DataProviderTest,
       HeadBucketingHandlesPreTailIdleGapAndSubMicrosecondBursts) {
  ParsedTraceEvents gap_batch =
      CreateSingleTrackBatch(/*pid=*/1, /*tid=*/1, "XLA Ops", 265050);
  AppendSpanSeries(gap_batch.flame_events, /*base_id=*/10, /*pid=*/1, /*tid=*/1,
                   "step1_op", 263000, /*start_ts=*/0.0,
                   /*step_ts=*/10000.0 / 263000.0, /*dur=*/0.01);
  AppendSpanSeries(gap_batch.flame_events, /*base_id=*/300000, /*pid=*/1,
                   /*tid=*/1, "step2_tail_op", 2048, /*start_ts=*/990000.0,
                   /*step_ts=*/2.0, /*dur=*/1.0);
  const FlameChartTimelineData& gap_data = IngestSingleIncrementalBatch(
      data_provider_, timeline_, std::move(gap_batch));
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_GT(gap_data.total_events(), 100000u);

  data_provider_.Reset();
  timeline_.ResetForNewDataset();

  ParsedTraceEvents burst_batch =
      CreateSingleTrackBatch(/*pid=*/1, /*tid=*/1, "LLO Ops", 265005);
  AppendSpanSeries(burst_batch.flame_events, /*base_id=*/10, /*pid=*/1,
                   /*tid=*/1, "llo_op", 265000, /*start_ts=*/0.0,
                   /*step_ts=*/0.05 / 265000.0, /*dur=*/1e-7);
  const FlameChartTimelineData& burst_data = IngestSingleIncrementalBatch(
      data_provider_, timeline_, std::move(burst_batch));
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_GT(burst_data.total_events(), 100000u);
}

TEST_F(DataProviderTest,
       OverlapRestoreAfterCompactionPreservesParentSelfTimeAndChildRow) {
  constexpr int kNumChildren = 300000;
  constexpr absl::string_view kParentSpanName = "parent_span";
  constexpr absl::string_view kGrandchildSpanName = "grandchild_span";
  ParsedTraceEvents batch1 = CreateSingleTrackBatch(
      /*pid=*/1, /*tid=*/1, "host_thread", kNumChildren + 5);
  batch1.flame_events.push_back(MakeSpan(Phase::kComplete, 1, /*pid=*/1,
                                         /*tid=*/1, kParentSpanName, /*ts=*/0.0,
                                         /*dur=*/1000000.0));
  batch1.flame_events.push_back(MakeSpan(Phase::kComplete, 2, /*pid=*/1,
                                         /*tid=*/1, kGrandchildSpanName,
                                         /*ts=*/0.2, /*dur=*/0.5));
  AppendSpanSeries(batch1.flame_events, /*base_id=*/10, /*pid=*/1, /*tid=*/1,
                   "child_span", kNumChildren);

  ParsedTraceEvents batch2;
  batch2.flame_events.push_back(MakeSpan(Phase::kComplete, 999999, /*pid=*/1,
                                         /*tid=*/1, "late_child",
                                         /*ts=*/950000.0, /*dur=*/1.0));

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  EXPECT_TRUE(data_provider_.was_compacted());
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const std::optional<size_t> parent_idx =
      FindEntryIndexByName(data, kParentSpanName);
  ASSERT_THAT(parent_idx, Ne(std::nullopt));
  EXPECT_NEAR(data.entry_self_times[*parent_idx], 699999.0, 1e-3);

  const std::optional<size_t> grandchild_idx =
      FindEntryIndexByName(data, kGrandchildSpanName);
  if (grandchild_idx.has_value()) {
    EXPECT_EQ(
        data.entry_levels[*grandchild_idx] - data.entry_levels[*parent_idx], 2);
  }
}

TEST_F(DataProviderTest,
       DisabledIncrementalFetchSkipsCompactionAndRefetchTracksLastLoadFlag) {
  timeline_.set_incremental_fetch_enabled(false);
  constexpr int kNumEvents = 265001;
  ParsedTraceEvents batch =
      CreateSingleTrackBatch(/*pid=*/1, /*tid=*/1, "XLA Ops", kNumEvents);
  for (int i = 0; i < kNumEvents; ++i) {
    batch.flame_events.push_back(
        MakeSpan(Phase::kComplete, static_cast<EventId>(10 + i), /*pid=*/1,
                 /*tid=*/1, absl::StrCat("op_", i),
                 static_cast<Microseconds>(i * 2), 1.0));
  }

  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_FALSE(data_provider_.last_load_was_refetch());
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_FALSE(data_provider_.was_compacted());
  EXPECT_EQ(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kNumEvents));

  // Re-enable incremental fetch and perform a zoomed refetch with distinct
  // span names to verify `last_load_was_refetch()` and dictionary compaction.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.SetVisibleRange({0.0, 1000.0});
  constexpr int kRefetchEvents = 300000;
  ParsedTraceEvents refetch_batch;
  refetch_batch.flame_events.reserve(kRefetchEvents);
  for (int i = 0; i < kRefetchEvents; ++i) {
    refetch_batch.flame_events.push_back(
        MakeSpan(Phase::kComplete, static_cast<EventId>(1000000 + i), /*pid=*/1,
                 /*tid=*/1, absl::StrCat("refetch_op_", i),
                 static_cast<Microseconds>(i * 2), 1.0));
  }
  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_TRUE(data_provider_.last_load_was_refetch());
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(refetch_batch),
                                              timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_TRUE(data_provider_.last_load_was_refetch());
  EXPECT_THAT(timeline_.timeline_data().total_events(),
              AllOf(Gt(100000u), Lt(static_cast<size_t>(kRefetchEvents))));
}

TEST_F(DataProviderTest,
       IncrementalCompactionPreservesSelectedSearchAndPendingNavigationEvents) {
  constexpr absl::string_view kSelectedName = "selected_short";
  constexpr absl::string_view kSearchMatchName = "search_match_short";
  constexpr absl::string_view kPendingNavName = "pending_nav_short";
  constexpr absl::string_view kUnpinnedName = "unpinned_short";
  constexpr EventId kPendingNavEventId = 103;

  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "/device:TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      MakeSpan(Phase::kComplete, 100, 1, 1, kSelectedName, 0.0, 0.1),
      MakeSpan(Phase::kComplete, 101, 1, 1, "bucket_winner", 0.2, 0.5),
      MakeSpan(Phase::kComplete, 102, 1, 1, kSearchMatchName, 0.8, 0.1),
      MakeSpan(Phase::kComplete, kPendingNavEventId, 1, 1, kPendingNavName, 1.0,
               0.1),
      MakeSpan(Phase::kComplete, 104, 1, 1, kUnpinnedName, 1.2, 0.1),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_,
                                              TimelineFlushMode::kAutoFlush);
  ASSERT_EQ(timeline_.timeline_data().total_events(), 5u);

  timeline_.RevealEvent(0);
  timeline_.SetSearchQuery(kSearchMatchName);
  timeline_.set_pending_navigation_event_id_for_test(kPendingNavEventId);

  constexpr int kFillerCount = 265000;
  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(kFillerCount);
  for (int i = 0; i < kFillerCount; ++i) {
    batch2.flame_events.push_back(
        MakeSpan(Phase::kComplete, static_cast<EventId>(1000 + i), 1, 1,
                 "filler_op", 10.0 + static_cast<Microseconds>(i) * 2.0, 1.0));
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              AllOf(Contains(kSelectedName), Contains(kSearchMatchName),
                    Contains(kPendingNavName), Not(Contains(kUnpinnedName))));
}

// Creates a synchronous trace event carrying a numeric flow ID.
TraceEvent MakeNumericFlowEvent(Phase ph, EventId event_id, ProcessId pid,
                                ThreadId tid, absl::string_view name,
                                Microseconds ts, Microseconds dur,
                                uint64_t flow_id,
                                tsl::profiler::ContextType category) {
  return {.ph = ph,
          .event_id = event_id,
          .pid = pid,
          .tid = tid,
          .name = std::string(name),
          .ts = ts,
          .dur = dur,
          .flow_id = flow_id,
          .category = category,
          .has_flow_id = true};
}

// Creates an asynchronous complete trace event carrying a numeric flow ID.
TraceEvent MakeAsyncFlowEvent(EventId event_id, ProcessId pid, ThreadId tid,
                              absl::string_view name, Microseconds ts,
                              Microseconds dur, uint64_t flow_id,
                              tsl::profiler::ContextType category) {
  TraceEvent event = MakeNumericFlowEvent(Phase::kComplete, event_id, pid, tid,
                                          name, ts, dur, flow_id, category);
  event.is_async = true;
  return event;
}

// Creates a synchronous trace event carrying a symbolic string flow ID.
TraceEvent MakeSymbolicFlowEvent(Phase ph, EventId event_id, ProcessId pid,
                                 ThreadId tid, absl::string_view name,
                                 Microseconds ts, Microseconds dur,
                                 absl::string_view id,
                                 tsl::profiler::ContextType category) {
  return {.ph = ph,
          .event_id = event_id,
          .pid = pid,
          .tid = tid,
          .name = std::string(name),
          .ts = ts,
          .dur = dur,
          .id = std::string(id),
          .category = category,
          .has_flow_id = true};
}

TEST_F(DataProviderTest,
       CompleteEventsInFlameEventsWithNumericOrSymbolicFlowIdProduceFlowLines) {
  const std::vector<TraceEvent> flame_events = {
      MakeNumericFlowEvent(Phase::kComplete, 10, 1, 101, "Task A1", 100.0, 20.0,
                           42, tsl::profiler::ContextType::kGpuLaunch),
      MakeNumericFlowEvent(Phase::kComplete, 11, 1, 102, "Task A2", 150.0, 20.0,
                           42, tsl::profiler::ContextType::kGpuLaunch),
      MakeSymbolicFlowEvent(Phase::kComplete, 12, 1, 101, "Task B1", 200.0,
                            20.0, "legacy_id",
                            tsl::profiler::ContextType::kTfExecutor),
      MakeSymbolicFlowEvent(Phase::kComplete, 13, 1, 102, "Task B2", 250.0,
                            20.0, "legacy_id",
                            tsl::profiler::ContextType::kTfExecutor),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events}, timeline_);
  EXPECT_THAT(timeline_.timeline_data().flow_lines,
              ElementsAre(FlowLineIs(100.0, 150.0), FlowLineIs(200.0, 250.0)));

  // Negative test: events with flow_id or id but has_flow_id == false
  // do not produce flow lines.
  DataProvider unflagged_provider;
  Timeline unflagged_timeline(palette_);
  TraceEvent unflagged_a =
      MakeNumericFlowEvent(Phase::kComplete, 20, 1, 101, "Unflagged A", 100.0,
                           20.0, 42, tsl::profiler::ContextType::kGpuLaunch);
  unflagged_a.has_flow_id = false;
  TraceEvent unflagged_b =
      MakeNumericFlowEvent(Phase::kComplete, 21, 1, 102, "Unflagged B", 150.0,
                           20.0, 42, tsl::profiler::ContextType::kGpuLaunch);
  unflagged_b.has_flow_id = false;
  unflagged_provider.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = {unflagged_a, unflagged_b}},
      unflagged_timeline);
  EXPECT_THAT(unflagged_timeline.timeline_data().flow_lines, IsEmpty());
}

TEST_F(DataProviderTest, StandaloneFlowStartEndInFlameEventsProduceFlowLines) {
  const std::vector<TraceEvent> flame_events = {
      MakeSpan(Phase::kComplete, 10, 1, 101, "Task A", 100.0, 50.0),
      MakeSpan(Phase::kComplete, 11, 1, 102, "Task B", 200.0, 50.0),
      MakeNumericFlowEvent(Phase::kFlowStart, 0, 1, 101, "flow_num", 110.0, 0.0,
                           99, tsl::profiler::ContextType::kGpuLaunch),
      MakeNumericFlowEvent(Phase::kFlowEnd, 0, 1, 102, "flow_num", 210.0, 0.0,
                           99, tsl::profiler::ContextType::kGpuLaunch),
      MakeSymbolicFlowEvent(Phase::kFlowStart, 0, 1, 101, "flow_str", 120.0,
                            0.0, "symbolic_flow",
                            tsl::profiler::ContextType::kTfExecutor),
      MakeSymbolicFlowEvent(Phase::kFlowEnd, 0, 1, 102, "flow_str", 220.0, 0.0,
                            "symbolic_flow",
                            tsl::profiler::ContextType::kTfExecutor),
  };

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = flame_events}, timeline_);
  EXPECT_THAT(timeline_.timeline_data().flow_lines,
              ElementsAre(FlowLineIs(110.0, 210.0), FlowLineIs(120.0, 220.0)));
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalPreserves64BitAndInlineFlows) {
  constexpr uint64_t kInlineFlowId = (uint64_t{1} << 40) + 7;
  constexpr uint64_t kSeparateFlowId = (uint64_t{1} << 40) + 99;
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "Process A"),
      CreateThreadEvent(1, 101, "Thread 1"),
      CreateThreadEvent(1, 102, "Thread 2"),
      MakeNumericFlowEvent(Phase::kComplete, 0, 1, 101, "SourceOp", 100.0, 20.0,
                           kInlineFlowId,
                           tsl::profiler::ContextType::kGpuLaunch),
  };
  chunk1.flow_events = {
      MakeNumericFlowEvent(Phase::kFlowStart, 0, 1, 101, "SourceOp", 100.0,
                           20.0, kSeparateFlowId,
                           tsl::profiler::ContextType::kTfExecutor),
  };

  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeNumericFlowEvent(Phase::kComplete, 0, 1, 102, "TargetOp", 150.0, 20.0,
                           kInlineFlowId,
                           tsl::profiler::ContextType::kGpuLaunch),
  };
  chunk2.flow_events = {
      MakeNumericFlowEvent(Phase::kFlowEnd, 0, 1, 102, "TargetOp", 150.0, 20.0,
                           kSeparateFlowId,
                           tsl::profiler::ContextType::kTfExecutor),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_THAT(timeline_.timeline_data().flow_lines,
              ElementsAre(FlowLineIs(100.0, 150.0), FlowLineIs(100.0, 150.0)));
}

TEST_F(DataProviderTest,
       EqualTimestampCrossContainerFlowPreservesStartToEndDirection) {
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 101, "Thread 1"),
      CreateThreadEvent(1, 102, "Thread 2"),
      // Target complete event on Thread 102 at ts = 100.0.
      MakeNumericFlowEvent(Phase::kComplete, 11, 1, 102, "TargetOp", 100.0,
                           50.0, 777, tsl::profiler::ContextType::kGpuLaunch),
  };
  // Source flow start on Thread 101 at exact same ts = 100.0.
  parsed.flow_events = {
      MakeNumericFlowEvent(Phase::kFlowStart, 10, 1, 101, "SourceOp", 100.0,
                           0.0, 777, tsl::profiler::ContextType::kTpuLaunch),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, ElementsAre(FlowLineIs(100.0, 100.0)));
  EXPECT_EQ(data.flow_lines[0].source_level, 0);
  EXPECT_EQ(data.flow_lines[0].target_level, 1);
  EXPECT_EQ(data.flow_lines[0].category,
            tsl::profiler::ContextType::kTpuLaunch);
}

TEST_F(DataProviderTest, FlowEventsResolveEffectiveEventIdWhenZero) {
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 101, "Thread 1"),
      CreateThreadEvent(1, 102, "Thread 2"),
      MakeNumericFlowEvent(Phase::kComplete, 0, 1, 101, "OpA", 100.0, 20.0, 555,
                           tsl::profiler::ContextType::kGpuLaunch),
      MakeNumericFlowEvent(Phase::kComplete, 0, 1, 102, "OpB", 200.0, 20.0, 555,
                           tsl::profiler::ContextType::kGpuLaunch),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, SizeIs(1));
  const EventId expected_id_a = GenerateEventId("OpA", 100.0, 20.0);
  const EventId expected_id_b = GenerateEventId("OpB", 200.0, 20.0);
  EXPECT_THAT(data.flow_ids_by_event_id,
              AllOf(Contains(Pair(expected_id_a, ElementsAre("555"))),
                    Contains(Pair(expected_id_b, ElementsAre("555")))));
}

TEST_F(DataProviderTest, AsyncFlowArrowsResolveExactNamedAsyncTrackLevels) {
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 0, "SyncThreadZero"),
      MakeSpan(Phase::kComplete, 1, 1, 0, "SyncSlice", 50.0, 300.0),
      MakeAsyncFlowEvent(2, 1, 0, "ICI", 100.0, 50.0, 888,
                         tsl::profiler::ContextType::kTpuLaunch),
      MakeAsyncFlowEvent(3, 1, 0, "Memcpy", 200.0, 50.0, 888,
                         tsl::profiler::ContextType::kTpuLaunch),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, ElementsAre(FlowLineIs(100.0, 200.0)));
  EXPECT_NE(data.flow_lines[0].source_level, data.flow_lines[0].target_level);
  const Group* const src_grp =
      data.FindGroupForLevel(data.flow_lines[0].source_level);
  const Group* const tgt_grp =
      data.FindGroupForLevel(data.flow_lines[0].target_level);
  ASSERT_NE(src_grp, nullptr);
  ASSERT_NE(tgt_grp, nullptr);
  EXPECT_EQ(src_grp->name, "ICI");
  EXPECT_EQ(tgt_grp->name, "Memcpy");
}

TEST_F(DataProviderTest, MixedFlowIdRepresentationsConnectAcrossProcesses) {
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateProcessEvent(2, "Process 2"),
      CreateProcessEvent(3, "Process 3"),
      CreateThreadEvent(1, 101, "Thread 1"),
      CreateThreadEvent(2, 102, "Thread 2"),
      CreateThreadEvent(3, 103, "Thread 3"),
      MakeSymbolicFlowEvent(Phase::kComplete, 1, 1, 101, "HexEndpoint", 100.0,
                            20.0, "0x10",
                            tsl::profiler::ContextType::kTpuLaunch),
      MakeSymbolicFlowEvent(Phase::kComplete, 2, 2, 102,
                            "DecimalStringEndpoint", 200.0, 20.0, "16",
                            tsl::profiler::ContextType::kTpuLaunch),
      MakeNumericFlowEvent(Phase::kComplete, 3, 3, 103, "NumericEndpoint",
                           300.0, 20.0, 16,
                           tsl::profiler::ContextType::kTpuLaunch),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  EXPECT_THAT(timeline_.timeline_data().flow_lines,
              ElementsAre(FlowLineIs(100.0, 200.0), FlowLineIs(200.0, 300.0)));
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalAsyncFlowArrowsResolveExactTrackLevels) {
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 0, "SyncThreadZero"),
      MakeSpan(Phase::kComplete, 1, 1, 0, "SyncSlice", 50.0, 300.0),
      MakeAsyncFlowEvent(2, 1, 0, "ICI", 100.0, 50.0, 888,
                         tsl::profiler::ContextType::kTpuLaunch),
  };

  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeAsyncFlowEvent(3, 1, 0, "Memcpy", 200.0, 50.0, 888,
                         tsl::profiler::ContextType::kTpuLaunch),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_THAT(data.flow_lines, ElementsAre(FlowLineIs(100.0, 200.0)));
  EXPECT_NE(data.flow_lines[0].source_level, data.flow_lines[0].target_level);
  const Group* const src_grp =
      data.FindGroupForLevel(data.flow_lines[0].source_level);
  const Group* const tgt_grp =
      data.FindGroupForLevel(data.flow_lines[0].target_level);
  ASSERT_NE(src_grp, nullptr);
  ASSERT_NE(tgt_grp, nullptr);
  EXPECT_EQ(src_grp->name, "ICI");
  EXPECT_EQ(tgt_grp->name, "Memcpy");
}

TEST_F(DataProviderTest,
       PicosecondAdjacentEventsWithDoubleRoundingPackIntoSingleLevel) {
  constexpr uint64_t kStart0Ps = 14043458000ULL;
  constexpr uint64_t kDur0Ps = 22113441836ULL;
  constexpr uint64_t kStart1Ps = kStart0Ps + kDur0Ps;
  constexpr uint64_t kDur1Ps = 721597984164ULL;

  const TraceEvent ev0 = {.ph = Phase::kComplete,
                          .pid = 1,
                          .tid = 10,
                          .name = "InitialPad",
                          .ts = kStart0Ps / 1e6,
                          .dur = kDur0Ps / 1e6};
  const TraceEvent ev1 = {.ph = Phase::kComplete,
                          .pid = 1,
                          .tid = 10,
                          .name = "SteadyState",
                          .ts = kStart1Ps / 1e6,
                          .dur = kDur1Ps / 1e6};
  ASSERT_GT(ev0.ts + ev0.dur, ev1.ts);

  const FlameChartTimelineData& data = Process({
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Device"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "Power Throttle"),
      ev0,
      ev1,
  });

  ASSERT_EQ(data.groups.size(), 2);
  EXPECT_EQ(data.groups[1].name, "Power Throttle");
  EXPECT_EQ(data.groups[1].level_count, 1);
  ASSERT_EQ(data.entry_levels.size(), 2);
  EXPECT_EQ(data.entry_levels[0], data.entry_levels[1]);
  EXPECT_DOUBLE_EQ(data.entry_self_times[0], ev0.dur);
  EXPECT_DOUBLE_EQ(data.entry_self_times[1], ev1.dur);
}

TEST_F(DataProviderTest, OnePicosecondOverlapStillSplitsAcrossTwoLevels) {
  constexpr uint64_t kStart0Ps = 14043458000ULL;
  constexpr uint64_t kDur0Ps = 22113441837ULL;
  constexpr uint64_t kStart1Ps = 36156899836ULL;
  constexpr uint64_t kDur1Ps = 1000000ULL;
  static_assert(kStart0Ps + kDur0Ps == kStart1Ps + 1);

  const FlameChartTimelineData& data = Process({
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Device"),
      CreateMetadataEvent(std::string(kThreadName), 1, 10, "Track"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "A",
       .ts = kStart0Ps / 1e6,
       .dur = kDur0Ps / 1e6},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "B",
       .ts = kStart1Ps / 1e6,
       .dur = kDur1Ps / 1e6},
  });

  ASSERT_EQ(data.groups.size(), 2);
  EXPECT_EQ(data.groups[1].level_count, 2);
}

TEST_F(DataProviderTest, GroupsMultipleTecTracksUnderCollapsedParent) {
  ParsedTraceEvents events;
  events.flame_events = {
      CreateProcessEvent(1, "TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 10, 1, 1, "op_a", 10.0, 20.0),
      CreateThreadEvent(1, 2, "TECTONIC"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 11, 1, 2, "non_tec_op", 10.0, 20.0),
      CreateThreadEvent(1, 3, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      MakeSpan(Phase::kComplete, 12, 1, 3, "tec0_op", 10.0, 20.0),
      CreateThreadEvent(1, 4, "  tec TraceMe 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 4, "4"),
      MakeSpan(Phase::kComplete, 13, 1, 4, "tec1_outer", 10.0, 50.0),
      MakeSpan(Phase::kComplete, 14, 1, 4, "tec1_inner", 15.0, 20.0),
  };

  data_provider_.ProcessTraceEvents(events, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(6));

  EXPECT_EQ(groups[0].name, "TPU:0");
  EXPECT_EQ(groups[0].nesting_level, kProcessNestingLevel);
  EXPECT_TRUE(groups[0].has_children);
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2, 3));

  EXPECT_EQ(groups[1].name, "XLA Ops");
  EXPECT_EQ(groups[1].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[1].parent_index, 0);
  EXPECT_EQ(groups[1].start_level, 0);
  EXPECT_EQ(groups[1].level_count, 1);

  EXPECT_EQ(groups[2].name, "TECTONIC");
  EXPECT_EQ(groups[2].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[2].parent_index, 0);
  EXPECT_EQ(groups[2].start_level, 1);
  EXPECT_EQ(groups[2].level_count, 1);

  EXPECT_EQ(groups[3].name, kTecTracksGroupName);
  EXPECT_EQ(groups[3].nesting_level, kThreadNestingLevel);
  EXPECT_FALSE(groups[3].expanded);
  EXPECT_TRUE(groups[3].has_children);
  EXPECT_EQ(groups[3].parent_index, 0);
  EXPECT_EQ(groups[3].start_level, 2);
  EXPECT_EQ(groups[3].level_count, 3);
  EXPECT_EQ(groups[3].pid, 1u);
  EXPECT_THAT(groups[3].child_indices, ElementsAre(4, 5));

  EXPECT_EQ(groups[4].name, "TEC 0");
  EXPECT_EQ(groups[4].nesting_level, kSubTrackNestingLevel);
  EXPECT_TRUE(groups[4].expanded);
  EXPECT_FALSE(groups[4].has_children);
  EXPECT_EQ(groups[4].parent_index, 3);
  EXPECT_EQ(groups[4].start_level, 2);
  EXPECT_EQ(groups[4].level_count, 1);
  EXPECT_EQ(groups[4].pid, 1u);
  EXPECT_EQ(groups[4].tid, 3);

  EXPECT_EQ(groups[5].name, "  tec TraceMe 1");
  EXPECT_EQ(groups[5].nesting_level, kSubTrackNestingLevel);
  EXPECT_TRUE(groups[5].expanded);
  EXPECT_FALSE(groups[5].has_children);
  EXPECT_EQ(groups[5].parent_index, 3);
  EXPECT_EQ(groups[5].start_level, 3);
  EXPECT_EQ(groups[5].level_count, 2);
  EXPECT_EQ(groups[5].pid, 1u);
  EXPECT_EQ(groups[5].tid, 4);
}

TEST_F(DataProviderTest, SingleTecTrackNotGroupedUnderParent) {
  ParsedTraceEvents events;
  events.flame_events = {
      CreateProcessEvent(1, "TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 10, 1, 1, "op_a", 10.0, 20.0),
      CreateThreadEvent(1, 2, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 11, 1, 2, "tec0_op", 10.0, 20.0),
  };

  data_provider_.ProcessTraceEvents(events, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(3));
  EXPECT_EQ(groups[0].name, "TPU:0");
  EXPECT_THAT(groups[0].child_indices, ElementsAre(1, 2));
  EXPECT_EQ(groups[1].name, "XLA Ops");
  EXPECT_EQ(groups[2].name, "TEC 0");
  EXPECT_EQ(groups[2].nesting_level, kThreadNestingLevel);
  EXPECT_EQ(groups[2].parent_index, 0);
  EXPECT_TRUE(groups[2].expanded);
}

TEST_F(DataProviderTest,
       PreservesTecGroupAndSubTrackStatePerProcessAcrossRefetches) {
  ParsedTraceEvents initial_events;
  initial_events.flame_events = {
      CreateProcessEvent(1, "TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 10, 1, 1, "p1_tec0_outer", 10.0, 50.0),
      MakeSpan(Phase::kComplete, 11, 1, 1, "p1_tec0_inner", 15.0, 20.0),
      CreateThreadEvent(1, 2, "TEC 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 12, 1, 2, "p1_tec1_single", 10.0, 20.0),

      CreateProcessEvent(2, "TPU:1"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 2, 0, "2"),
      CreateThreadEvent(2, 1, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 2, 1, "1"),
      MakeSpan(Phase::kComplete, 20, 2, 1, "p2_tec0_single", 10.0, 20.0),
      CreateThreadEvent(2, 2, "TEC 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 2, 2, "2"),
      MakeSpan(Phase::kComplete, 21, 2, 2, "p2_tec1_outer", 10.0, 50.0),
      MakeSpan(Phase::kComplete, 22, 2, 2, "p2_tec1_inner", 15.0, 20.0),
  };

  data_provider_.ProcessTraceEvents(initial_events, timeline_);

  {
    const auto& groups = timeline_.timeline_data().groups;
    ASSERT_THAT(groups, SizeIs(8));
    // Process 1: TPU:0 (0), TEC Tracks (1), TEC 0 (2), TEC 1 (3)
    EXPECT_EQ(groups[1].name, kTecTracksGroupName);
    EXPECT_FALSE(groups[1].expanded);
    EXPECT_EQ(groups[2].name, "TEC 0");
    EXPECT_TRUE(groups[2].expanded);
    EXPECT_EQ(groups[2].level_count, 2);
    EXPECT_EQ(groups[3].name, "TEC 1");
    EXPECT_TRUE(groups[3].expanded);
    EXPECT_EQ(groups[3].level_count, 1);

    // Process 2: TPU:1 (4), TEC Tracks (5), TEC 0 (6), TEC 1 (7)
    EXPECT_EQ(groups[5].name, kTecTracksGroupName);
    EXPECT_FALSE(groups[5].expanded);
    EXPECT_EQ(groups[6].name, "TEC 0");
    EXPECT_TRUE(groups[6].expanded);
    EXPECT_EQ(groups[6].level_count, 1);
    EXPECT_EQ(groups[7].name, "TEC 1");
    EXPECT_TRUE(groups[7].expanded);
    EXPECT_EQ(groups[7].level_count, 2);
  }

  // Toggle expanded states differently in Process 1 vs Process 2:
  // Expand Process 1's "TEC Tracks" and collapse Process 1's "TEC 0", while
  // keeping Process 2's "TEC Tracks" collapsed and Process 2's "TEC 0"
  // expanded.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    data.groups[1].expanded = true;
    data.groups[2].expanded = false;
    data.groups[5].expanded = false;
    data.groups[6].expanded = true;
    timeline_.SetTimelineData(std::move(data));
  }

  // Refetch where Process 1's "TEC 0" now only has a single event.
  ParsedTraceEvents refetch_events;
  refetch_events.flame_events = {
      CreateProcessEvent(1, "TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      MakeSpan(Phase::kComplete, 10, 1, 1, "p1_tec0_single", 10.0, 20.0),
      CreateThreadEvent(1, 2, "TEC 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 12, 1, 2, "p1_tec1_single", 10.0, 20.0),

      CreateProcessEvent(2, "TPU:1"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 2, 0, "2"),
      CreateThreadEvent(2, 1, "TEC 0"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 2, 1, "1"),
      MakeSpan(Phase::kComplete, 20, 2, 1, "p2_tec0_single", 10.0, 20.0),
      CreateThreadEvent(2, 2, "TEC 1"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 2, 2, "2"),
      MakeSpan(Phase::kComplete, 21, 2, 2, "p2_tec1_single", 10.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(refetch_events, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_THAT(groups, SizeIs(8));
  // Process 1 retained its expanded states and max_observed_levels (2 for TEC
  // 0).
  EXPECT_TRUE(groups[1].expanded);
  EXPECT_FALSE(groups[2].expanded);
  EXPECT_EQ(groups[2].level_count, 2);
  // Process 2 retained its independent expanded states and max_observed_levels
  // (1 for TEC 0, 2 for TEC 1).
  EXPECT_FALSE(groups[5].expanded);
  EXPECT_TRUE(groups[6].expanded);
  EXPECT_EQ(groups[6].level_count, 1);
  EXPECT_EQ(groups[7].level_count, 2);
}

TEST_F(DataProviderTest,
       EmptyTracksTrackEmptinessAndExcludedFromRestoredExpandedStates) {
  const std::vector<TraceEvent> events = {
      CreateProcessEvent(1, "Process_1"),
      CreateThreadEvent(1, 101, "Active Thread"),
      MakeSpan(Phase::kComplete, 1, 1, 101, "Task A", 100.0, 50.0),
      CreateThreadEvent(1, 102, "Empty Thread"),
  };

  const std::vector<CounterEvent> counter_events = {
      {.pid = 1,
       .name = "Active Counter",
       .timestamps = {100.0, 150.0},
       .values = {10.0, 20.0}},
      {.pid = 1, .name = "Empty Counter", .timestamps = {}, .values = {}},
  };

  data_provider_.ProcessTraceEvents({events, counter_events}, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  const Group* active_thread = nullptr;
  const Group* empty_thread = nullptr;
  const Group* active_counter = nullptr;
  const Group* empty_counter = nullptr;

  for (const Group& group : groups) {
    if (group.name == "Active Thread") active_thread = &group;
    if (group.name == "Empty Thread") empty_thread = &group;
    if (group.name == "Active Counter") active_counter = &group;
    if (group.name == "Empty Counter") empty_counter = &group;
  }

  ASSERT_NE(active_thread, nullptr);
  ASSERT_NE(empty_thread, nullptr);
  ASSERT_NE(active_counter, nullptr);
  ASSERT_NE(empty_counter, nullptr);

  EXPECT_FALSE(active_thread->is_empty);
  EXPECT_TRUE(empty_thread->is_empty);
  EXPECT_FALSE(active_counter->is_empty);
  EXPECT_TRUE(empty_counter->is_empty);

  // Collapse all groups to test restoration behavior.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }

  const ExpandedStateMap restored_collapsed =
      GetRestoredExpandedStates(timeline_.timeline_data().groups);

  const ExpandedStateKey active_thread_key{
      {.nesting_level = kThreadNestingLevel,
       .name = "Active Thread",
       .parent_name = "Process_1"},
      /*is_async=*/false};
  const ExpandedStateKey empty_thread_key{{.nesting_level = kThreadNestingLevel,
                                           .name = "Empty Thread",
                                           .parent_name = "Process_1"},
                                          /*is_async=*/false};
  const ExpandedStateKey active_counter_key{
      {.nesting_level = kCounterNestingLevel,
       .name = "Active Counter",
       .parent_name = "Process_1"},
      /*is_async=*/false};
  const ExpandedStateKey empty_counter_key{
      {.nesting_level = kCounterNestingLevel,
       .name = "Empty Counter",
       .parent_name = "Process_1"},
      /*is_async=*/false};

  // Active (non-empty) flame tracks retain their manually collapsed state.
  // Counter tracks are non-expandable and excluded from restored expanded
  // states so they cannot collide with same-named flame tracks.
  EXPECT_TRUE(restored_collapsed.contains(active_thread_key));
  EXPECT_FALSE(restored_collapsed.at(active_thread_key));
  EXPECT_FALSE(restored_collapsed.contains(active_counter_key));

  // Empty collapsed flame tracks are excluded from restored states so future
  // events can expand them naturally.
  EXPECT_FALSE(restored_collapsed.contains(empty_thread_key));
  EXPECT_FALSE(restored_collapsed.contains(empty_counter_key));

  // If an empty leaf flame track is explicitly expanded, it is preserved;
  // counters remain excluded.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      group.expanded = true;
    }
    timeline_.SetTimelineData(std::move(data));
  }

  const ExpandedStateMap restored_expanded =
      GetRestoredExpandedStates(timeline_.timeline_data().groups);
  EXPECT_TRUE(restored_expanded.contains(empty_thread_key));
  EXPECT_TRUE(restored_expanded.at(empty_thread_key));
  EXPECT_FALSE(restored_expanded.contains(empty_counter_key));
}

ParsedTraceEvents CreateKernelViewerLikeEvents() {
  ParsedTraceEvents parsed;
  parsed.time_axis_unit = TimeAxisUnit::kUnitless;
  parsed.flame_events = {
      CreateProcessEvent(1, "routing_gmm_fused.1"),
      CreateProcessSortIndexEvent(1, "0"),
      CreateThreadEvent(1, 1, "Named Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateCompleteEvent(1, 1, "moe_layer", 0.0, 100.0, /*event_id=*/1),
      CreateCompleteEvent(1, 1, "expert_gmm", 10.0, 80.0, /*event_id=*/2),
      CreateThreadEvent(1, 2, "Pallas Primitives"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      CreateCompleteEvent(1, 2, "dma_start", 0.0, 100.0, /*event_id=*/3),
      CreateCompleteEvent(1, 2, "select_n", 0.0, 90.0, /*event_id=*/4),
      CreateCompleteEvent(1, 2, "dot_general", 10.0, 70.0, /*event_id=*/5),
      CreateThreadEvent(1, 3, "Regions"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      CreateCompleteEvent(1, 3, "pred.check_branch", 0.0, 100.0,
                          /*event_id=*/6),
      CreateCompleteEvent(1, 3, "loop.body", 10.0, 80.0, /*event_id=*/7),
      CreateThreadEvent(1, 4, "MXU"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 4, "4"),
      CreateCompleteEvent(1, 4, "vmatmul", 10.0, 60.0, /*event_id=*/8),
      CreateCompleteEvent(1, 4, "vmatmul.push", 15.0, 20.0, /*event_id=*/9),
      CreateProcessEvent(2, "Memory"),
      CreateProcessSortIndexEvent(2, "1"),
      CreateProcessEvent(3, "Utilization"),
      CreateProcessSortIndexEvent(3, "2"),
  };
  parsed.counter_events = {
      CreateCounterEvent(2, "VMEM Scoped", {0.0, 50.0, 100.0},
                         {1024.0, 4096.0, 0.0}),
      CreateCounterEvent(3, "MXU utilization", {0.0, 50.0, 100.0},
                         {0.5, 1.0, 0.0}),
  };
  return parsed;
}

const Group* FindGroupByName(const std::vector<Group>& groups,
                             absl::string_view name,
                             std::optional<bool> is_async = std::nullopt,
                             std::optional<Group::Type> type = std::nullopt) {
  for (const Group& group : groups) {
    if (group.name == name &&
        (!is_async.has_value() || group.is_async == *is_async) &&
        (!type.has_value() || group.type == *type)) {
      return &group;
    }
  }
  return nullptr;
}

TEST_F(DataProviderTest, DefaultTrackExpansionLeavesTraceViewerUnchanged) {
  EXPECT_FALSE(data_provider_.expand_all_processes_by_default());
  EXPECT_THAT(data_provider_.default_collapsed_track_names(), IsEmpty());

  data_provider_.ProcessTraceEvents(CreateKernelViewerLikeEvents(), timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* kernel_process = FindGroupByName(groups, "routing_gmm_fused.1");
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  const Group* pallas_primitives = FindGroupByName(groups, "Pallas Primitives");
  const Group* regions = FindGroupByName(groups, "Regions");
  const Group* memory_process = FindGroupByName(groups, "Memory");
  const Group* utilization_process = FindGroupByName(groups, "Utilization");
  ASSERT_NE(kernel_process, nullptr);
  ASSERT_NE(named_scope, nullptr);
  ASSERT_NE(pallas_primitives, nullptr);
  ASSERT_NE(regions, nullptr);
  ASSERT_NE(memory_process, nullptr);
  ASSERT_NE(utilization_process, nullptr);

  EXPECT_TRUE(kernel_process->expanded);
  EXPECT_TRUE(named_scope->expanded);
  EXPECT_TRUE(pallas_primitives->expanded);
  EXPECT_TRUE(regions->expanded);
  EXPECT_FALSE(memory_process->expanded);
  EXPECT_FALSE(utilization_process->expanded);
}

TEST_F(DataProviderTest,
       KernelViewerTrackExpansionCollapsesMultiLevelScopesAndExpandsSections) {
  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.SetDefaultCollapsedTrackNames(
      {"Named Scope", "Pallas Primitives"});

  data_provider_.ProcessTraceEvents(CreateKernelViewerLikeEvents(), timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  std::vector<std::string> group_names;
  group_names.reserve(groups.size());
  for (const Group& group : groups) {
    group_names.push_back(group.name);
  }
  EXPECT_THAT(group_names,
              ElementsAre("routing_gmm_fused.1", "Named Scope",
                          "Pallas Primitives", "Regions", "MXU", "Memory",
                          "VMEM Scoped", "Utilization", "MXU utilization"));

  const Group* kernel_process = FindGroupByName(groups, "routing_gmm_fused.1");
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  const Group* pallas_primitives = FindGroupByName(groups, "Pallas Primitives");
  const Group* regions = FindGroupByName(groups, "Regions");
  const Group* mxu = FindGroupByName(groups, "MXU");
  const Group* memory_process = FindGroupByName(groups, "Memory");
  const Group* vmem_scoped = FindGroupByName(groups, "VMEM Scoped");
  const Group* utilization_process = FindGroupByName(groups, "Utilization");
  const Group* mxu_util = FindGroupByName(groups, "MXU utilization");
  ASSERT_NE(kernel_process, nullptr);
  ASSERT_NE(named_scope, nullptr);
  ASSERT_NE(pallas_primitives, nullptr);
  ASSERT_NE(regions, nullptr);
  ASSERT_NE(mxu, nullptr);
  ASSERT_NE(memory_process, nullptr);
  ASSERT_NE(vmem_scoped, nullptr);
  ASSERT_NE(utilization_process, nullptr);
  ASSERT_NE(mxu_util, nullptr);

  EXPECT_TRUE(kernel_process->expanded);
  EXPECT_EQ(named_scope->level_count, 2);
  EXPECT_FALSE(named_scope->expanded);
  EXPECT_EQ(pallas_primitives->level_count, 3);
  EXPECT_FALSE(pallas_primitives->expanded);
  EXPECT_EQ(regions->level_count, 2);
  EXPECT_TRUE(regions->expanded);
  EXPECT_EQ(mxu->level_count, 2);
  EXPECT_TRUE(mxu->expanded);
  EXPECT_TRUE(memory_process->expanded);
  EXPECT_TRUE(vmem_scoped->expanded);
  EXPECT_TRUE(utilization_process->expanded);
  EXPECT_TRUE(mxu_util->expanded);
}

TEST_F(DataProviderTest,
       DefaultCollapsedSingleLevelTrackStaysVisibleAndEmptyTracksAreOmitted) {
  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.SetDefaultCollapsedTrackNames(
      {"Named Scope", "Pallas Primitives"});

  ParsedTraceEvents parsed;
  parsed.time_axis_unit = TimeAxisUnit::kUnitless;
  parsed.flame_events = {
      CreateProcessEvent(1, "single_level_scope_kernel"),
      CreateProcessSortIndexEvent(1, "0"),
      CreateThreadEvent(1, 1, "Named Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateCompleteEvent(1, 1, "qk_phase", 0.0, 40.0, /*event_id=*/1),
      CreateCompleteEvent(1, 1, "pv_phase", 50.0, 40.0, /*event_id=*/2),
      CreateThreadEvent(1, 3, "Regions"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      CreateCompleteEvent(1, 3, "loop.body", 0.0, 90.0, /*event_id=*/3),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  ASSERT_NE(named_scope, nullptr);
  // A 1-level track already occupies a single xline and is non-expandable in
  // Timeline, so it upgrades to `expanded = true` to render its spans visibly.
  EXPECT_EQ(named_scope->level_count, 1);
  EXPECT_TRUE(named_scope->expanded);
  EXPECT_EQ(FindGroupByName(groups, "Pallas Primitives"), nullptr);
  EXPECT_EQ(FindGroupByName(groups, "Memory"), nullptr);
  EXPECT_EQ(FindGroupByName(groups, "Utilization"), nullptr);
}

TEST_F(DataProviderTest,
       DefaultExpansionPreservesManualTogglesAndSurvivesDatasetReset) {
  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.SetDefaultCollapsedTrackNames(
      {"Named Scope", "Pallas Primitives"});

  data_provider_.ProcessTraceEvents(CreateKernelViewerLikeEvents(), timeline_);

  // Simulate the user manually expanding "Pallas Primitives" and collapsing
  // "Memory".
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "Pallas Primitives") group.expanded = true;
      if (group.name == "Memory") group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }

  // Reloading without Reset() preserves the user's manual toggles.
  data_provider_.ProcessTraceEvents(CreateKernelViewerLikeEvents(), timeline_);
  {
    const std::vector<Group>& groups = timeline_.timeline_data().groups;
    const Group* pallas = FindGroupByName(groups, "Pallas Primitives");
    const Group* memory = FindGroupByName(groups, "Memory");
    ASSERT_NE(pallas, nullptr);
    ASSERT_NE(memory, nullptr);
    EXPECT_TRUE(pallas->expanded);
    EXPECT_FALSE(memory->expanded);
  }

  // Switching to a new kernel calls Reset() + ResetForNewDataset(), keeping
  // host-configured default expansion settings for the next kernel load
  // (including via the incremental loader).
  data_provider_.Reset();
  timeline_.ResetForNewDataset();
  EXPECT_TRUE(data_provider_.expand_all_processes_by_default());
  EXPECT_THAT(data_provider_.default_collapsed_track_names(),
              UnorderedElementsAre("Named Scope", "Pallas Primitives"));

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(CreateKernelViewerLikeEvents(),
                                              timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental({}, timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  const Group* pallas = FindGroupByName(groups, "Pallas Primitives");
  const Group* memory = FindGroupByName(groups, "Memory");
  const Group* utilization = FindGroupByName(groups, "Utilization");
  ASSERT_NE(named_scope, nullptr);
  ASSERT_NE(pallas, nullptr);
  ASSERT_NE(memory, nullptr);
  ASSERT_NE(utilization, nullptr);
  EXPECT_FALSE(named_scope->expanded);
  EXPECT_FALSE(pallas->expanded);
  EXPECT_TRUE(memory->expanded);
  EXPECT_TRUE(utilization->expanded);
}

TEST_F(DataProviderTest,
       MultiChunkIncrementalLoadAutoCollapsesScopesOnceMultiLevelSpansArrive) {
  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.SetDefaultCollapsedTrackNames(
      {"Named Scope", "Pallas Primitives"});

  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1: metadata arrives first with 0 events on "Named Scope" and 1 level
  // on "Pallas Primitives", so both temporarily upgrade to `expanded = true`.
  ParsedTraceEvents chunk1;
  chunk1.time_axis_unit = TimeAxisUnit::kUnitless;
  chunk1.flame_events = {
      CreateProcessEvent(1, "streamed_kernel.1"),
      CreateProcessSortIndexEvent(1, "0"),
      CreateThreadEvent(1, 1, "Named Scope"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateThreadEvent(1, 2, "Pallas Primitives"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      CreateCompleteEvent(1, 2, "dma_start", 0.0, 100.0, /*event_id=*/1),
      CreateThreadEvent(1, 3, "Regions"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 3, "3"),
      CreateCompleteEvent(1, 3, "loop.body", 0.0, 100.0, /*event_id=*/2),
  };
  data_provider_.AppendTraceEventsIncremental(chunk1, timeline_);
  {
    const std::vector<Group>& groups = timeline_.timeline_data().groups;
    const Group* named_scope = FindGroupByName(groups, "Named Scope");
    const Group* pallas = FindGroupByName(groups, "Pallas Primitives");
    ASSERT_NE(named_scope, nullptr);
    ASSERT_NE(pallas, nullptr);
    EXPECT_TRUE(named_scope->expanded);
    EXPECT_TRUE(pallas->expanded);
  }

  // Chunk 2: nested/overlapping scope spans and counter sections arrive; the
  // earlier 1-level auto-upgrade must not stick as a manual user toggle.
  ParsedTraceEvents chunk2;
  chunk2.time_axis_unit = TimeAxisUnit::kUnitless;
  chunk2.flame_events = {
      CreateCompleteEvent(1, 1, "moe_layer", 0.0, 100.0, /*event_id=*/3),
      CreateCompleteEvent(1, 1, "expert_gmm", 10.0, 80.0, /*event_id=*/4),
      CreateCompleteEvent(1, 2, "dot_general", 10.0, 70.0, /*event_id=*/5),
      CreateProcessEvent(2, "Memory"),
      CreateProcessSortIndexEvent(2, "1"),
      CreateProcessEvent(3, "Utilization"),
      CreateProcessSortIndexEvent(3, "2"),
  };
  chunk2.counter_events = {
      CreateCounterEvent(2, "VMEM Scoped", {0.0, 50.0, 100.0},
                         {1024.0, 4096.0, 0.0}),
      CreateCounterEvent(3, "MXU utilization", {0.0, 50.0, 100.0},
                         {0.5, 1.0, 0.0}),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(chunk2, timeline_);
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  const Group* pallas = FindGroupByName(groups, "Pallas Primitives");
  const Group* regions = FindGroupByName(groups, "Regions");
  const Group* memory = FindGroupByName(groups, "Memory");
  const Group* utilization = FindGroupByName(groups, "Utilization");
  ASSERT_NE(named_scope, nullptr);
  ASSERT_NE(pallas, nullptr);
  ASSERT_NE(regions, nullptr);
  ASSERT_NE(memory, nullptr);
  ASSERT_NE(utilization, nullptr);
  EXPECT_EQ(named_scope->level_count, 2);
  EXPECT_FALSE(named_scope->expanded);
  EXPECT_EQ(pallas->level_count, 2);
  EXPECT_FALSE(pallas->expanded);
  EXPECT_TRUE(regions->expanded);
  EXPECT_TRUE(memory->expanded);
  EXPECT_TRUE(utilization->expanded);
}

TEST_F(DataProviderTest,
       DefaultCollapsedTrackStaysExpandedUpToMaxExpandedLevels) {
  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.SetDefaultCollapsedTrackNames(
      {"Named Scope", "Pallas Primitives"});
  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(2);

  data_provider_.ProcessTraceEvents(CreateKernelViewerLikeEvents(), timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* named_scope = FindGroupByName(groups, "Named Scope");
  const Group* pallas_primitives = FindGroupByName(groups, "Pallas Primitives");
  ASSERT_NE(named_scope, nullptr);
  ASSERT_NE(pallas_primitives, nullptr);
  EXPECT_EQ(named_scope->level_count, 2);
  EXPECT_TRUE(named_scope->expanded);
  EXPECT_EQ(pallas_primitives->level_count, 3);
  EXPECT_FALSE(pallas_primitives->expanded);
}

TEST_F(DataProviderTest, DefaultCollapsedTrackMaxExpandedLevelsIsAtLeastOne) {
  EXPECT_EQ(data_provider_.default_collapsed_track_max_expanded_levels(), 1);

  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(10);
  EXPECT_EQ(data_provider_.default_collapsed_track_max_expanded_levels(), 10);

  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(0);
  EXPECT_EQ(data_provider_.default_collapsed_track_max_expanded_levels(), 1);
}

TEST_F(DataProviderTest,
       IncrementalLoadCollapsesTrackOnceItExceedsMaxExpandedLevels) {
  data_provider_.SetDefaultCollapsedTrackNames({"Named Scope"});
  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(2);
  data_provider_.BeginIncrementalLoad(timeline_);

  // Chunk 1: "Named Scope" spans 2 levels, so it starts expanded.
  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "streamed_kernel.1"),
      CreateThreadEvent(1, 1, "Named Scope"),
      CreateCompleteEvent(1, 1, "moe_layer", 0.0, 100.0, /*event_id=*/1),
      CreateCompleteEvent(1, 1, "expert_gmm", 10.0, 80.0, /*event_id=*/2),
  };
  data_provider_.AppendTraceEventsIncremental(chunk1, timeline_);
  {
    const Group* named_scope =
        FindGroupByName(timeline_.timeline_data().groups, "Named Scope");
    ASSERT_NE(named_scope, nullptr);
    EXPECT_EQ(named_scope->level_count, 2);
    EXPECT_TRUE(named_scope->expanded);
  }

  // Chunk 2: a third nested level arrives; the earlier default expansion must
  // not stick as a manual user toggle.
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      CreateCompleteEvent(1, 1, "dot_general", 20.0, 60.0, /*event_id=*/3),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(chunk2, timeline_);
  data_provider_.FinishIncrementalLoad();

  const Group* named_scope =
      FindGroupByName(timeline_.timeline_data().groups, "Named Scope");
  ASSERT_NE(named_scope, nullptr);
  EXPECT_EQ(named_scope->level_count, 3);
  EXPECT_FALSE(named_scope->expanded);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_ReservesOpenAndClosedRowsAcrossSlices) {
  // Verifies that across streamed batches, both active open spans (including
  // ones with no continuation in an intermediate batch) and overlapping closed
  // spans keep their rows reserved, and parent self-times deduct newly grown
  // child durations without same-row overlaps.
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1000, 1, 2, "closed_outer", 10.0, 95.0),
      MakeSpan(Phase::kDurationBegin, 1001, 1, 2, "open_iter0", 10.0, 80.0),
      MakeSpan(Phase::kDurationBegin, 1002, 1, 2, "open_iter1", 20.0, 70.0),
      MakeSpan(Phase::kComplete, 2001, 1, 2, "closed_container", 25.0, 55.0),
      MakeSpan(Phase::kComplete, 3001, 1, 2, "leaf_0", 30.0, 5.0),
  };

  ParsedTraceEvents batch2;
  batch2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 1003, 1, 2, "open_iter0", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 4001, 1, 2, "crossing_span", 10.0, 100.0),
      MakeSpan(Phase::kComplete, 3002, 1, 2, "leaf_1", 40.0, 10.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 7u);

  for (size_t i = 0; i < data.total_events(); ++i) {
    for (size_t j = i + 1; j < data.total_events(); ++j) {
      if (data.entry_levels[i] != data.entry_levels[j]) continue;
      const Microseconds start_i = data.entry_start_times[i];
      const Microseconds end_i = start_i + data.entry_total_times[i];
      const Microseconds start_j = data.entry_start_times[j];
      const Microseconds end_j = start_j + data.entry_total_times[j];
      EXPECT_TRUE(end_i <= start_j || end_j <= start_i)
          << "Overlap on level " << data.entry_levels[i] << " between '"
          << data.GetEntryName(i) << "' [" << start_i << ", " << end_i
          << "] and '" << data.GetEntryName(j) << "' [" << start_j << ", "
          << end_j << "]";
    }
  }

  const std::optional<size_t> open0_idx_opt =
      FindEntryIndexByName(data, "open_iter0");
  ASSERT_TRUE(open0_idx_opt.has_value());
  const size_t open0_idx = *open0_idx_opt;
  EXPECT_DOUBLE_EQ(data.entry_total_times[open0_idx], 90.0);

  const std::optional<size_t> outer_idx_opt =
      FindEntryIndexByName(data, "closed_outer");
  ASSERT_TRUE(outer_idx_opt.has_value());
  const size_t outer_idx = *outer_idx_opt;
  EXPECT_DOUBLE_EQ(data.entry_self_times[outer_idx], 5.0);

  const std::optional<size_t> closed_idx_opt =
      FindEntryIndexByName(data, "closed_container");
  ASSERT_TRUE(closed_idx_opt.has_value());
  const size_t closed_idx = *closed_idx_opt;
  EXPECT_DOUBLE_EQ(data.entry_self_times[closed_idx], 40.0);
}

TEST_F(DataProviderTest,
       CrossingSpanRemainsOnParentStackSoNestedChildrenDoNotCollide) {
  // Verifies that partially crossing non-LIFO spans keep the longer span on the
  // parent stack so nested children pack onto deeper rows below both spans.
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1, 1, 2, "span_a", 10.0, 70.0),
      MakeSpan(Phase::kComplete, 2, 1, 2, "span_b", 11.0, 79.0),
      MakeSpan(Phase::kComplete, 3, 1, 2, "child_c", 20.0, 50.0),
  };

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);
  EXPECT_EQ(data.entry_levels[0], 0);
  EXPECT_EQ(data.entry_levels[1], 1);
  EXPECT_EQ(data.entry_levels[2], 2);
  EXPECT_DOUBLE_EQ(data.entry_self_times[1], 29.0);
}

TEST_F(DataProviderTest,
       DeviceTracksPreserveDensityAcrossRepeatedHostTrackDrainSteps) {
  constexpr Microseconds kFullEnd = 30000000.0;
  constexpr int kXlaModulesEvents = 20000;
  constexpr int kNumDeviceTracks = 4;
  constexpr int kLevelsPerDeviceTrack = 4;
  constexpr int kStepsPerDeviceTrack = 30000;
  constexpr int kExemptPidTracks = 2;
  constexpr int kEventsPerExemptPidTrack = 5000;

  data_provider_.BeginIncrementalLoad(timeline_);

  // Stream an exempt "XLA Modules" track (20,000 spans), four 4-level device
  // tracks on pid 1 (480,000 events across 16 levels), and a small third
  // process on pid 3 (10,000 events <= per_pid_cap, exempt at the process
  // tier).
  ParsedTraceEvents device_chunk;
  device_chunk.flame_events.reserve(
      3 + kXlaModulesEvents + kNumDeviceTracks +
      kNumDeviceTracks * kStepsPerDeviceTrack * kLevelsPerDeviceTrack +
      kExemptPidTracks * (1 + kEventsPerExemptPidTrack));
  device_chunk.flame_events.push_back(
      CreateProcessEvent(1, "host:0 /device:TPU:0"));
  EventId next_id = 1;
  device_chunk.flame_events.push_back(
      CreateThreadEvent(1, 9, std::string(kXlaModules)));
  for (int k = 0; k < kXlaModulesEvents; ++k) {
    device_chunk.flame_events.push_back(MakeSpan(
        Phase::kComplete, next_id++, 1, 9, "xla_mod", k * 1000.0, 900.0));
  }
  for (int d = 0; d < kNumDeviceTracks; ++d) {
    const ThreadId tid = 10 + d;
    device_chunk.flame_events.push_back(
        CreateThreadEvent(1, tid, absl::StrCat("XLA Ops ", d)));
    for (int k = 0; k < kStepsPerDeviceTrack; ++k) {
      const Microseconds base_ts = k * 1000.0;
      device_chunk.flame_events.push_back(MakeSpan(
          Phase::kComplete, next_id++, 1, tid, "lvl0", base_ts, 800.0));
      device_chunk.flame_events.push_back(MakeSpan(
          Phase::kComplete, next_id++, 1, tid, "lvl1", base_ts + 10.0, 780.0));
      device_chunk.flame_events.push_back(MakeSpan(
          Phase::kComplete, next_id++, 1, tid, "lvl2", base_ts + 20.0, 760.0));
      device_chunk.flame_events.push_back(MakeSpan(
          Phase::kComplete, next_id++, 1, tid, "lvl3", base_ts + 30.0, 740.0));
    }
  }
  device_chunk.flame_events.push_back(
      CreateProcessEvent(3, "host:0 /device:CPU:0"));
  for (int t = 0; t < kExemptPidTracks; ++t) {
    const ThreadId tid = 50 + t;
    device_chunk.flame_events.push_back(
        CreateThreadEvent(3, tid, absl::StrCat("exempt_pid_track_", t)));
    for (int i = 0; i < kEventsPerExemptPidTrack; ++i) {
      device_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++,
                                                   3, tid, "exempt_pid_ev",
                                                   i * 1000.0, 10.0));
    }
  }
  data_provider_.AppendTraceEventsIncremental(
      std::move(device_chunk), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);

  // Drain 15 incremental host batches onto a single `/host:CPU` process (pid 2)
  // that accumulates 2,100 total levels (600 small 1-level tracks + 30 dense
  // 50-level tracks), verifying that a single high-level-count process cannot
  // starve pid 1's device rows while small tracks and small processes stay
  // uncompacted.
  constexpr int kHostDrainSteps = 15;
  constexpr int kSmallHostTracksPerStep = 40;
  constexpr int kEventsPerSmallHostTrack = 50;
  constexpr int kDenseHostTracksPerStep = 2;
  constexpr int kDenseHostLevels = 50;
  constexpr int kDenseHostBatches = 2600;
  for (int step = 0; step < kHostDrainSteps; ++step) {
    ParsedTraceEvents host_chunk;
    if (step == 0) {
      host_chunk.flame_events.push_back(
          CreateProcessEvent(2, "host:0 /host:CPU"));
    }
    for (int h = 0; h < kSmallHostTracksPerStep; ++h) {
      const ThreadId tid = 1000 + step * 100 + h;
      host_chunk.flame_events.push_back(
          CreateThreadEvent(2, tid, absl::StrCat("small_host_", step, "_", h)));
      for (int i = 0; i < kEventsPerSmallHostTrack; ++i) {
        host_chunk.flame_events.push_back(MakeSpan(
            Phase::kComplete, next_id++, 2, tid, "small_ev", i * 1000.0, 10.0));
      }
    }
    for (int d = 0; d < kDenseHostTracksPerStep; ++d) {
      const ThreadId tid = 10000 + step * 10 + d;
      host_chunk.flame_events.push_back(
          CreateThreadEvent(2, tid, absl::StrCat("dense_host_", step, "_", d)));
      for (int b = 0; b < kDenseHostBatches; ++b) {
        const Microseconds base_ts = b * 400.0;
        for (int l = 0; l < kDenseHostLevels; ++l) {
          host_chunk.flame_events.push_back(
              MakeSpan(Phase::kComplete, next_id++, 2, tid, "dense_ev",
                       base_ts + l * 2.0, 300.0 - l * 4.0));
        }
      }
    }
    const bool is_final = (step + 1 == kHostDrainSteps);
    if (is_final) {
      data_provider_.MarkFinishingIncrementalLoad();
    }
    data_provider_.AppendTraceEventsIncremental(
        std::move(host_chunk), timeline_,
        is_final ? DataProvider::TimelineFlushMode::kAutoFlush
                 : DataProvider::TimelineFlushMode::kDeferFlush);
  }
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const Group* xla_modules_group = FindGroupByName(data.groups, kXlaModules);
  ASSERT_NE(xla_modules_group, nullptr);
  ASSERT_EQ(xla_modules_group->level_count, 1);

  absl::flat_hash_map<int, int> level_to_device_row;
  for (int d = 0; d < kNumDeviceTracks; ++d) {
    const Group* grp =
        FindGroupByName(data.groups, absl::StrCat("XLA Ops ", d));
    ASSERT_NE(grp, nullptr);
    ASSERT_EQ(grp->level_count, kLevelsPerDeviceTrack);
    for (int l = 0; l < kLevelsPerDeviceTrack; ++l) {
      level_to_device_row[grp->start_level + l] = d * kLevelsPerDeviceTrack + l;
    }
  }

  constexpr int kTotalDeviceRows = kNumDeviceTracks * kLevelsPerDeviceTrack;
  std::vector<size_t> device_row_counts(kTotalDeviceRows, 0);
  std::vector<std::array<size_t, 10>> device_row_deciles(kTotalDeviceRows);
  for (auto& deciles : device_row_deciles) deciles.fill(0);
  size_t xla_modules_events = 0;
  size_t exempt_pid_events = 0;
  size_t small_host_events = 0;

  for (size_t i = 0; i < data.total_events(); ++i) {
    const int lvl = data.EntryLevel(i);
    if (lvl == xla_modules_group->start_level) {
      ++xla_modules_events;
    } else if (const auto it = level_to_device_row.find(lvl);
               it != level_to_device_row.end()) {
      const int row = it->second;
      ++device_row_counts[row];
      const int decile = std::clamp(
          static_cast<int>((data.EntryStartUs(i) / kFullEnd) * 10.0), 0, 9);
      ++device_row_deciles[row][decile];
    } else if (timeline_.GetEventName(static_cast<int>(i)) == "exempt_pid_ev") {
      ++exempt_pid_events;
    } else if (timeline_.GetEventName(static_cast<int>(i)) == "small_ev") {
      ++small_host_events;
    }
  }

  EXPECT_EQ(xla_modules_events, static_cast<size_t>(kXlaModulesEvents));
  for (int row = 0; row < kTotalDeviceRows; ++row) {
    EXPECT_GE(device_row_counts[row], 1000u)
        << "Device row " << row << " decayed below MIP pyramid density";
    for (int decile = 0; decile < 10; ++decile) {
      EXPECT_GT(device_row_deciles[row][decile], 0u)
          << "Device row " << row << " has empty decile " << decile;
    }
  }
  EXPECT_EQ(exempt_pid_events,
            static_cast<size_t>(kExemptPidTracks * kEventsPerExemptPidTrack));
  EXPECT_EQ(small_host_events,
            static_cast<size_t>(kHostDrainSteps * kSmallHostTracksPerStep *
                                kEventsPerSmallHostTrack));
}

TEST_F(DataProviderTest, CompactionCoalescesLeafBurstsWithoutBridgingIdleGaps) {
  constexpr int kEventsPerBurst = 200000;
  constexpr Microseconds kBurst1Start = 0.0;
  constexpr Microseconds kBurst1Mid = 200000.0;
  constexpr Microseconds kBurst1End = 400000.0;
  constexpr Microseconds kBurst2Start = 1000000.0;
  constexpr Microseconds kBurst2Stride = 2.1;
  constexpr Microseconds kBurst2End =
      kBurst2Start + kEventsPerBurst * kBurst2Stride;
  constexpr EventId kPeakEventIdBase = 5000000;

  ParsedTraceEvents chunk;
  chunk.flame_events.reserve(5 + 2 * kEventsPerBurst);
  chunk.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  chunk.flame_events.push_back(CreateThreadEvent(1, 2, "TEC 0"));
  // Two adjacent ancestor spans on level 0 over Burst 1 and one over Burst 2.
  chunk.flame_events.push_back(MakeSpan(Phase::kComplete, 1, 1, 2, "parent_a",
                                        kBurst1Start, kBurst1Mid));
  chunk.flame_events.push_back(MakeSpan(Phase::kComplete, 2, 1, 2, "parent_b",
                                        kBurst1Mid, kBurst1End - kBurst1Mid));
  chunk.flame_events.push_back(MakeSpan(Phase::kComplete, 3, 1, 2, "parent_c",
                                        kBurst2Start,
                                        kBurst2End - kBurst2Start));
  for (int i = 0; i < kEventsPerBurst; ++i) {
    const bool is_peak = (i % 4 == 2);
    const bool has_peak_metadata = (i % 64 != 2);
    TraceEvent ev =
        MakeSpan(Phase::kComplete,
                 is_peak ? (kPeakEventIdBase + static_cast<EventId>(i))
                         : static_cast<EventId>(10 + i),
                 1, 2, is_peak ? "peak_leaf" : "base_leaf",
                 kBurst1Start + i * 2.0, is_peak ? 1.5 : 1.0);
    if ((is_peak && has_peak_metadata) || i % 32 == 0) {
      ev.group_id = is_peak ? 42 : 7;
      ev.has_group_id = true;
      ev.args = {{"role", is_peak ? "peak" : "base"}};
    }
    chunk.flame_events.push_back(std::move(ev));
  }
  // Contiguous non-dyadic decimal timestamps and durations where IEEE-754
  // `ts + dur` rounds 1 ULP past the next span's `ts`.
  for (int i = 0; i < kEventsPerBurst; ++i) {
    chunk.flame_events.push_back(MakeSpan(
        Phase::kComplete, 1000000 + static_cast<EventId>(i), 1, 2,
        "non_dyadic_leaf", kBurst2Start + i * kBurst2Stride, kBurst2Stride));
  }

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_GT(data.total_events(), 100000u);
  ASSERT_LE(data.total_events(), 131072u);

  Microseconds burst1_covered = 0.0;
  Microseconds burst2_covered = 0.0;
  Microseconds prev_lvl1_end = std::numeric_limits<Microseconds>::lowest();
  size_t level0_parents = 0;
  size_t relocated_peak_spans = 0;
  size_t cleared_relocated_peak_spans = 0;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const Microseconds start = data.EntryStartUs(i);
    const Microseconds dur = data.EntryTotalUs(i);
    const Microseconds end = start + dur;
    if (data.EntryLevel(i) == 0) {
      ++level0_parents;
      continue;
    }
    ASSERT_EQ(data.EntryLevel(i), 1);
    EXPECT_DOUBLE_EQ(data.GetEntrySelfTime(i), dur);
    // Compacted envelopes clamp `burst_end` to the next sub-bucket's start
    // time (and `bounds.max_ts`), while raw uncompacted tail events (`dur ==
    // kBurst2Stride`) preserve their input timestamps within picosecond
    // rounding tolerance (`1e-6` us).
    if (dur > kBurst2Stride) {
      EXPECT_GE(start, prev_lvl1_end);
    } else {
      EXPECT_GE(start + 1e-6, prev_lvl1_end);
    }
    prev_lvl1_end = end;
    EXPECT_TRUE(end <= kBurst1End || start >= kBurst2Start)
        << "Span [" << start << ", " << end
        << "] bridged the idle gap [400000, 1000000]";
    if (end <= kBurst1End) {
      // Must not coalesce across the boundary between `parent_a` and `parent_b`
      // on level 0 at `kBurst1Mid = 200000.0`.
      EXPECT_TRUE(end <= kBurst1Mid || start >= kBurst1Mid)
          << "Span [" << start << ", " << end
          << "] crossed ancestor boundary at " << kBurst1Mid;
      burst1_covered += dur;
      if (timeline_.GetEventName(static_cast<int>(i)) == "peak_leaf") {
        ASSERT_GE(data.entry_event_ids[i], kPeakEventIdBase);
        const EventId orig_peak_i = data.entry_event_ids[i] - kPeakEventIdBase;
        const int first_idx = static_cast<int>(start / 2.0 + 0.5);
        if (orig_peak_i % 64 == 2) {
          EXPECT_EQ(data.sparse_entry_group_ids.Find(i), std::nullopt);
          EXPECT_FALSE(data.sparse_entry_args.contains(i));
          if (first_idx % 32 == 0) {
            ++cleared_relocated_peak_spans;
          }
        } else {
          EXPECT_EQ(data.sparse_entry_group_ids.Find(i), 42);
          ASSERT_TRUE(data.sparse_entry_args.contains(i));
          EXPECT_EQ(data.sparse_entry_args.at(i).at("role"), "peak");
        }
        if (first_idx % 4 != 2) {
          ++relocated_peak_spans;
        }
      }
    } else if (start >= kBurst2Start) {
      burst2_covered += dur;
    }
  }

  EXPECT_EQ(level0_parents, 3u);
  EXPECT_GT(relocated_peak_spans, 10000u);
  EXPECT_GT(cleared_relocated_peak_spans, 0u);
  // Coalesced envelopes cover >= 80% of Burst 1 and >= 99% of contiguous
  // non-dyadic Burst 2.
  EXPECT_GE(burst1_covered, 0.8 * (kBurst1End - kBurst1Start));
  EXPECT_GE(burst2_covered, 0.99 * (kBurst2End - kBurst2Start));
}

struct KeptSpan {
  Microseconds start;
  Microseconds total_time;
  Microseconds self_time;
  int level;
};

absl::flat_hash_map<std::string, KeptSpan> CollectNonFillerKeptSpans(
    const Timeline& timeline) {
  const FlameChartTimelineData& data = timeline.timeline_data();
  absl::flat_hash_map<std::string, KeptSpan> kept_by_name;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = timeline.GetEventName(static_cast<int>(i));
    if (absl::StartsWith(name, "sparse_") || absl::StartsWith(name, "dense_") ||
        absl::StartsWith(name, "tail_")) {
      continue;
    }
    kept_by_name.emplace(name, KeptSpan{
                                   .start = data.EntryStartUs(i),
                                   .total_time = data.EntryTotalUs(i),
                                   .self_time = data.GetEntrySelfTime(i),
                                   .level = data.EntryLevel(i),
                               });
  }
  return kept_by_name;
}

TEST_F(DataProviderTest,
       CompactionStopsCoalescingAtZeroDurAndIntraSubBucketGaps) {
  // Construct a multi-level track (> 262,144 total events) where level 0
  // undergoes compaction with `bucket_width` ~ 1000 us and `sub_bucket_count`
  // == 1 (`max_coalesce_gap` ~ 500 us) in five isolated multi-event buckets:
  //   - 125,000 single-event buckets spaced 1000 us apart keep `extra_budget`
  //     small (~4,000), while 140,000 dense events at the end of the compacted
  //     head absorb `total_excess` (~140,000) so sparse multi-event buckets
  //     receive a single sub-bucket (`sub_end - sub_start >= 3`).
  //   - 2,048 tail events preserve the uncompacted recent tail after the head.
  constexpr int kSparseOnePerBucketEvents = 125000;
  constexpr int kDenseExcessEvents = 140000;
  constexpr int kTailEvents = 2048;

  ParsedTraceEvents chunk;
  chunk.flame_events.reserve(30 + kSparseOnePerBucketEvents +
                             kDenseExcessEvents + kTailEvents);
  chunk.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  chunk.flame_events.push_back(CreateThreadEvent(1, 2, "TEC 0"));

  EventId next_id = 1;
  auto add_span = [&](absl::string_view name, Microseconds ts,
                      Microseconds dur) {
    chunk.flame_events.push_back(
        MakeSpan(Phase::kComplete, next_id++, 1, 2, name, ts, dur));
  };

  // Bucket 0 ([0, ~1000)): Non-leaf parent span is `best_idx` inside a
  // multi-event sub-bucket alongside contiguous leaf neighbors. Coalesces
  // `[0.0, 70.0]` and deducts `b0_child` (`15.0`) so `self_time == 55.0`.
  add_span("b0_prev_leaf", 0.0, 10.0);
  add_span("b0_best_parent", 10.0, 50.0);
  add_span("b0_child", 20.0, 15.0);
  add_span("b0_next_leaf", 60.0, 10.0);

  // Bucket 1 ([10000, ~11000)): Leaf span is `best_idx` next to a contiguous
  // leaf and two shorter non-leaf parent spans within `max_coalesce_gap`.
  // Coalesces `[10200.0, 10310.0]` (`total_time == 110.0`) and accumulates
  // both merged parents' child times (`10.0 + 10.0`) so `self_time == 90.0`.
  add_span("b1_prev_parent", 10200.0, 20.0);
  add_span("b1_prev_child", 10205.0, 10.0);
  add_span("b1_near_leaf", 10222.0, 8.0);
  add_span("b1_best_leaf", 10235.0, 50.0);
  add_span("b1_next_parent", 10290.0, 20.0);
  add_span("b1_next_child", 10295.0, 10.0);

  // Bucket 2 ([20000, ~21000)): Leaf span is `best_idx` next to a contiguous
  // leaf and bounded on both sides by zero-duration spans (`dur == 0.0`)
  // within `max_coalesce_gap`. Coalescing must absorb `b2_near_leaf` and stop
  // before both zero-duration spans.
  add_span("b2_zero_before", 20200.0, 0.0);
  add_span("b2_near_leaf", 20205.0, 10.0);
  add_span("b2_best_leaf", 20220.0, 50.0);
  add_span("b2_zero_after", 20280.0, 0.0);

  // Bucket 3 ([30000, ~31000)): Intra-sub-bucket backward gap (720 us >
  // `max_coalesce_gap` ~ 500 us) must stop backward coalescing after merging
  // `b3_near_prev_leaf`.
  add_span("b3_far_prev_leaf", 30050.0, 10.0);
  add_span("b3_near_prev_leaf", 30780.0, 15.0);
  add_span("b3_best_leaf", 30800.0, 50.0);

  // Bucket 4 ([40000, ~41000)): Intra-sub-bucket forward gap (730 us >
  // `max_coalesce_gap` ~ 500 us) must stop forward coalescing after merging
  // `b4_near_next_leaf`.
  add_span("b4_best_leaf", 40050.0, 50.0);
  add_span("b4_near_next_leaf", 40105.0, 15.0);
  add_span("b4_far_next_leaf", 40850.0, 10.0);

  // Bucket 5 ([50000, ~51000)): An open span (`kDurationBegin`) that later
  // closes (`kDurationEnd` with `dur = 5000.0`) past `b5_next_bucket_l0`
  // (`51200.0`, placed on level 0 before the continuation arrived) must not
  // have its own `[50100.0, 55100.0]` extent truncated to `51200.0` by
  // `level_vec[sub_end]`.
  add_span("b5_prev_leaf", 50080.0, 10.0);
  chunk.flame_events.push_back(MakeSpan(Phase::kDurationBegin, next_id++, 1, 2,
                                        "b5_long_open", 50100.0, 10.0));

  // Bucket 6 ([60000, ~61000)): `b6_best_leaf` (`dur = 800.0`, ending at
  // `60850.0`) wins `best_pos` and forward-merges a shorter `kDurationBegin`
  // span (`b6_shorter_open`, closed with `dur = 700.0` to `61560.0`) that
  // repacks `b6_next_bucket_l0` (`[61200.0, 61210.0]`) onto level 1 alongside
  // `b6_open_child` (`[61300.0, 61500.0]`), preserving `[60050.0, 61560.0]`,
  // accurate `self_time` (`1300.0` after deducting both children), and
  // `b6_open_child`.
  add_span("b6_best_leaf", 60050.0, 800.0);
  chunk.flame_events.push_back(MakeSpan(Phase::kDurationBegin, next_id++, 1, 2,
                                        "b6_shorter_open", 60860.0, 10.0));

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(
      std::move(chunk), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);

  ParsedTraceEvents mid_chunk;
  mid_chunk.flame_events.push_back(MakeSpan(
      Phase::kComplete, next_id++, 1, 2, "b5_next_bucket_l0", 51200.0, 10.0));
  mid_chunk.flame_events.push_back(MakeSpan(
      Phase::kComplete, next_id++, 1, 2, "b6_next_bucket_l0", 61200.0, 10.0));
  data_provider_.AppendTraceEventsIncremental(
      std::move(mid_chunk), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);

  ParsedTraceEvents final_chunk;
  final_chunk.flame_events.reserve(4 + kSparseOnePerBucketEvents +
                                   kDenseExcessEvents + kTailEvents);
  final_chunk.flame_events.push_back(MakeSpan(
      Phase::kDurationEnd, next_id++, 1, 2, "b5_long_open", 50100.0, 5000.0));
  final_chunk.flame_events.push_back(MakeSpan(
      Phase::kDurationEnd, next_id++, 1, 2, "b6_shorter_open", 60860.0, 700.0));
  final_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++, 1, 2,
                                              "b6_open_child", 61300.0, 200.0));
  for (int i = 0; i < kSparseOnePerBucketEvents; ++i) {
    final_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++, 1,
                                                2, "sparse_filler",
                                                100000.0 + i * 1000.0, 1.0));
  }
  for (int i = 0; i < kDenseExcessEvents; ++i) {
    final_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++, 1,
                                                2, "dense_filler",
                                                129000000.0 + i * 0.1, 0.05));
  }
  for (int i = 0; i < kTailEvents; ++i) {
    final_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++, 1,
                                                2, "tail_filler",
                                                130000000.0 + i * 1.0, 0.5));
  }

  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(final_chunk),
                                              timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_GT(data.total_events(), 100000u);
  // Level 1 has 4 spans (`<= min_level_threshold`), so total kept is bounded by
  // `kDefaultTargetTrackEvents + 4`.
  ASSERT_LE(data.total_events(), 131076u);

  const absl::flat_hash_map<std::string, KeptSpan> kept_by_name =
      CollectNonFillerKeptSpans(timeline_);

  // Bucket 0: Non-leaf `best_idx` coalesces adjacent positive-duration spans
  // `[0.0, 70.0]` and deducts `b0_child` (`15.0`) from `self_time`.
  ASSERT_TRUE(kept_by_name.contains("b0_best_parent"));
  EXPECT_EQ(kept_by_name.at("b0_best_parent").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b0_best_parent").start, 0.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b0_best_parent").total_time, 70.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b0_best_parent").self_time, 55.0);
  EXPECT_TRUE(kept_by_name.contains("b0_child"));
  EXPECT_FALSE(kept_by_name.contains("b0_prev_leaf"));
  EXPECT_FALSE(kept_by_name.contains("b0_next_leaf"));

  // Bucket 1: Leaf `best_idx` coalesces adjacent leaf and non-leaf spans
  // `[10200.0, 10310.0]` and deducts both merged parents' children (`20.0`).
  ASSERT_TRUE(kept_by_name.contains("b1_best_leaf"));
  EXPECT_EQ(kept_by_name.at("b1_best_leaf").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b1_best_leaf").start, 10200.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b1_best_leaf").total_time, 110.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b1_best_leaf").self_time, 90.0);
  EXPECT_TRUE(kept_by_name.contains("b1_prev_child"));
  EXPECT_TRUE(kept_by_name.contains("b1_next_child"));
  EXPECT_FALSE(kept_by_name.contains("b1_prev_parent"));
  EXPECT_FALSE(kept_by_name.contains("b1_near_leaf"));
  EXPECT_FALSE(kept_by_name.contains("b1_next_parent"));

  // Bucket 2: Leaf `best_idx` coalesces `[20205, 20270]` and stops at
  // zero-duration (`dur == 0.0`) spans on both sides.
  ASSERT_TRUE(kept_by_name.contains("b2_best_leaf"));
  EXPECT_EQ(kept_by_name.at("b2_best_leaf").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b2_best_leaf").start, 20205.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b2_best_leaf").total_time, 65.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b2_best_leaf").self_time, 65.0);
  EXPECT_FALSE(kept_by_name.contains("b2_zero_before"));
  EXPECT_FALSE(kept_by_name.contains("b2_zero_after"));

  // Bucket 3: Stops at the 720 us backward intra-sub-bucket gap after merging
  // `[30780, 30850]`.
  ASSERT_TRUE(kept_by_name.contains("b3_best_leaf"));
  EXPECT_EQ(kept_by_name.at("b3_best_leaf").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b3_best_leaf").start, 30780.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b3_best_leaf").total_time, 70.0);
  EXPECT_FALSE(kept_by_name.contains("b3_far_prev_leaf"));

  // Bucket 4: Stops at the 730 us forward intra-sub-bucket gap after merging
  // `[40050, 40120]`.
  ASSERT_TRUE(kept_by_name.contains("b4_best_leaf"));
  EXPECT_EQ(kept_by_name.at("b4_best_leaf").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b4_best_leaf").start, 40050.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b4_best_leaf").total_time, 70.0);
  EXPECT_FALSE(kept_by_name.contains("b4_far_next_leaf"));

  // Bucket 5: Closed long open span coalesces `b5_prev_leaf` into
  // `[50080.0, 55100.0]` (`total_time == 5020.0`) without truncating its own
  // `55100.0` end time to `b5_next_bucket_l0` (`51200.0`).
  ASSERT_TRUE(kept_by_name.contains("b5_long_open"));
  EXPECT_EQ(kept_by_name.at("b5_long_open").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b5_long_open").start, 50080.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b5_long_open").total_time, 5020.0);
  EXPECT_FALSE(kept_by_name.contains("b5_prev_leaf"));

  // Bucket 6: `b6_best_leaf` (`[60050.0, 60850.0]`) forward-merges shorter
  // closed open span `b6_shorter_open` (`[60860.0, 61560.0]`) into
  // `[60050.0, 61560.0]` (`total_time == 1510.0`, `self_time == 1300.0` after
  // deducting repacked `b6_next_bucket_l0` `10.0` and `b6_open_child` `200.0`)
  // without orphaning `b6_open_child` (`[61300.0, 61500.0]`).
  ASSERT_TRUE(kept_by_name.contains("b6_best_leaf"));
  EXPECT_EQ(kept_by_name.at("b6_best_leaf").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b6_best_leaf").start, 60050.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b6_best_leaf").total_time, 1510.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b6_best_leaf").self_time, 1300.0);
  EXPECT_FALSE(kept_by_name.contains("b6_shorter_open"));
  ASSERT_TRUE(kept_by_name.contains("b6_open_child"));
  EXPECT_EQ(kept_by_name.at("b6_open_child").level, 1);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b6_open_child").start, 61300.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("b6_open_child").total_time, 200.0);
}

TEST_F(DataProviderTest,
       CompactionClampsChildLeafCoalescingToKeptAncestorBounds) {
  // Construct a 2-level track (> 262,144 total events) where BOTH level 0 and
  // level 1 exceed `min_level_threshold` (`per_level_cap` ~ 64,512) and undergo
  // compaction with `bucket_width` ~ 2,015 us and `sub_bucket_count` == 1
  // (`max_coalesce_gap` ~ 1,007 us) across isolated early buckets.
  constexpr int kSparsePairs = 62000;
  constexpr int kDensePairs = 75000;
  constexpr int kTailEvents = 2048;

  constexpr Microseconds kUlpParentStart = 0.0;
  constexpr Microseconds kUlpParentDur = 0.3;
  constexpr Microseconds kUlpBestStart = 0.1;
  constexpr Microseconds kUlpBestDur = 0.2;
  // Verify IEEE-754 non-dyadic `best_start + best_dur` rounds 1 ULP past
  // `p_start + p_dur` (`0.1 + 0.2 > 0.3`).
  ASSERT_GT(kUlpBestStart + kUlpBestDur, kUlpParentStart + kUlpParentDur);

  ParsedTraceEvents chunk;
  chunk.flame_events.reserve(32);
  chunk.flame_events.push_back(CreateProcessEvent(1, "host:0 /device:TPU:0"));
  chunk.flame_events.push_back(CreateThreadEvent(1, 2, "TEC 0"));

  EventId next_id = 1;
  auto add_to = [&](ParsedTraceEvents& dst, absl::string_view name,
                    Microseconds ts, Microseconds dur) {
    dst.flame_events.push_back(
        MakeSpan(Phase::kComplete, next_id++, 1, 2, name, ts, dur));
  };

  // Bucket A (`[0.0, 0.55]`): `ulp_best_child` (`[0.1, 0.3]`) rounds 1 ULP past
  // `ulp_kept_parent` (`[0.0, 0.3]`). `ComputeCoalesceBounds` must still
  // recognize `ulp_kept_parent` as an enclosing ancestor, coalescing
  // `ulp_start_child` (`[0.0, 0.1]`), clamping to `[0.0, 0.3]`, and rejecting
  // `ulp_outside_child`.
  add_to(chunk, "ulp_kept_parent", kUlpParentStart, kUlpParentDur);
  add_to(chunk, "ulp_start_child", 0.0, 0.1);
  add_to(chunk, "ulp_best_child", kUlpBestStart, kUlpBestDur);
  add_to(chunk, "ulp_guard_zero_after", 0.35, 0.0);
  add_to(chunk, "ulp_dropped_next_parent", 0.4, 0.15);
  add_to(chunk, "ulp_outside_child", 0.42, 0.1);

  // Bucket B (`[20099.0, 20105.9]`): `dropped_prev_parent` and
  // `dropped_next_parent` are dropped on level 0, and their children
  // `before_child` (`0.75`) and `outside_child` (`0.75`) outlast every
  // individual child (`<= 0.70`) of `kept_parent` (`[20100.0, 20105.0]`).
  // Orphan filtering must drop `before_child` and `outside_child` before
  // `SelectAndCoalesceLevelSpans` so `best_child` (`0.70`) wins `best_pos` and
  // coalesces `[20100.0, 20105.0]`.
  add_to(chunk, "dropped_prev_parent", 20099.0, 0.8);
  add_to(chunk, "before_child", 20099.05, 0.75);
  add_to(chunk, "guard_zero_before", 20099.9, 0.0);
  add_to(chunk, "kept_parent", 20100.0, 5.0);
  add_to(chunk, "start_child", 20100.0, 0.60);
  add_to(chunk, "best_child", 20100.6, 0.70);
  add_to(chunk, "mid_child_1", 20101.3, 0.65);
  add_to(chunk, "mid_child_2", 20101.95, 0.65);
  add_to(chunk, "mid_child_3", 20102.6, 0.60);
  add_to(chunk, "mid_child_4", 20103.2, 0.60);
  add_to(chunk, "mid_child_5", 20103.8, 0.60);
  add_to(chunk, "end_child", 20104.4, 0.60);
  add_to(chunk, "guard_zero_after", 20105.05, 0.0);
  add_to(chunk, "dropped_next_parent", 20105.1, 0.8);
  add_to(chunk, "outside_child", 20105.12, 0.75);

  // Bucket C (`[50100.0, 55108.0]`): `c_long_open` (`kDurationBegin` at
  // `50100.0`) later closes at `55100.0` past `c_inner_l0` (`[54900.0,
  // 54920.0]`, initially placed on level 0 before continuation arrived).
  // Suffix repacking moves `c_inner_l0` onto level 1 under `c_long_open` (no
  // level-0 overlap), where it wins level-1 compaction and coalesces
  // `c_open_best_child` and `c_open_end_child` up to `c_long_open`'s
  // `max_ts = 55100.0` while excluding non-nested `c_staggered_l1`.
  chunk.flame_events.push_back(MakeSpan(Phase::kDurationBegin, next_id++, 1, 2,
                                        "c_long_open", 50100.0, 10.0));

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(
      std::move(chunk), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);

  ParsedTraceEvents mid_chunk;
  add_to(mid_chunk, "c_inner_l0", 54900.0, 20.0);
  add_to(mid_chunk, "c_inner_child", 54902.0, 6.0);
  data_provider_.AppendTraceEventsIncremental(
      std::move(mid_chunk), timeline_,
      DataProvider::TimelineFlushMode::kDeferFlush);

  ParsedTraceEvents final_chunk;
  final_chunk.flame_events.reserve(16 + 2 * kSparsePairs + 2 * kDensePairs +
                                   kTailEvents);
  final_chunk.flame_events.push_back(MakeSpan(
      Phase::kDurationEnd, next_id++, 1, 2, "c_long_open", 50100.0, 5000.0));
  add_to(final_chunk, "c_open_best_child", 55080.0, 15.0);
  add_to(final_chunk, "c_open_end_child", 55095.5, 4.5);
  add_to(final_chunk, "c_guard_zero_after_open", 55100.5, 0.0);
  add_to(final_chunk, "c_staggered_l0", 55101.0, 4.0);
  add_to(final_chunk, "c_staggered_l1", 55102.0, 6.0);

  // Bucket D (`[75000.0, 75018.0]`): `d_staggered_l1` (`[75001.0, 75006.0]`)
  // crosses past `d_dropped_l0` (`[75000.0, 75003.0]`) and was never enclosed
  // by any level-0 span, so orphan filtering must preserve `d_staggered_l1`.
  add_to(final_chunk, "d_dropped_l0", 75000.0, 3.0);
  add_to(final_chunk, "d_staggered_l1", 75001.0, 5.0);
  add_to(final_chunk, "d_guard_zero", 75007.0, 0.0);
  add_to(final_chunk, "d_kept_l0", 75008.0, 10.0);

  for (int i = 0; i < kSparsePairs; ++i) {
    const Microseconds ts = 100000.0 + i * 2050.0;
    add_to(final_chunk, "sparse_parent", ts, 2.0);
    add_to(final_chunk, "sparse_child", ts + 0.5, 1.0);
  }
  for (int i = 0; i < kDensePairs; ++i) {
    const Microseconds ts = 128000000.0 + i * 0.2;
    add_to(final_chunk, "dense_parent", ts, 0.1);
    add_to(final_chunk, "dense_child", ts + 0.02, 0.05);
  }
  for (int i = 0; i < kTailEvents; ++i) {
    add_to(final_chunk, "tail_filler", 130000000.0 + i * 1.0, 0.5);
  }

  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(final_chunk),
                                              timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_GT(data.total_events(), 100000u);
  ASSERT_LE(data.total_events(), 131072u);

  const absl::flat_hash_map<std::string, KeptSpan> kept_by_name =
      CollectNonFillerKeptSpans(timeline_);

  // Bucket A assertions:
  ASSERT_TRUE(kept_by_name.contains("ulp_kept_parent"));
  EXPECT_EQ(kept_by_name.at("ulp_kept_parent").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("ulp_kept_parent").start, 0.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("ulp_kept_parent").total_time, 0.3);
  EXPECT_FALSE(kept_by_name.contains("ulp_dropped_next_parent"));

  ASSERT_TRUE(kept_by_name.contains("ulp_best_child"));
  EXPECT_EQ(kept_by_name.at("ulp_best_child").level, 1);
  EXPECT_DOUBLE_EQ(kept_by_name.at("ulp_best_child").start, 0.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("ulp_best_child").total_time, 0.3);
  EXPECT_DOUBLE_EQ(kept_by_name.at("ulp_best_child").self_time, 0.3);
  EXPECT_FALSE(kept_by_name.contains("ulp_start_child"));
  EXPECT_FALSE(kept_by_name.contains("ulp_outside_child"));

  // Bucket B assertions:
  ASSERT_TRUE(kept_by_name.contains("kept_parent"));
  EXPECT_EQ(kept_by_name.at("kept_parent").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("kept_parent").start, 20100.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("kept_parent").total_time, 5.0);
  EXPECT_FALSE(kept_by_name.contains("dropped_prev_parent"));
  EXPECT_FALSE(kept_by_name.contains("dropped_next_parent"));

  ASSERT_TRUE(kept_by_name.contains("best_child"));
  EXPECT_EQ(kept_by_name.at("best_child").level, 1);
  EXPECT_DOUBLE_EQ(kept_by_name.at("best_child").start, 20100.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("best_child").total_time, 5.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("best_child").self_time, 5.0);
  EXPECT_FALSE(kept_by_name.contains("before_child"));
  EXPECT_FALSE(kept_by_name.contains("outside_child"));

  // Bucket C assertions:
  ASSERT_TRUE(kept_by_name.contains("c_long_open"));
  EXPECT_EQ(kept_by_name.at("c_long_open").level, 0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("c_long_open").start, 50100.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("c_long_open").total_time, 5000.0);
  ASSERT_TRUE(kept_by_name.contains("c_inner_l0"));
  EXPECT_EQ(kept_by_name.at("c_inner_l0").level, 1);
  EXPECT_DOUBLE_EQ(kept_by_name.at("c_inner_l0").start, 54900.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("c_inner_l0").total_time, 200.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("c_inner_l0").self_time, 194.0);
  ASSERT_TRUE(kept_by_name.contains("c_staggered_l0"));
  EXPECT_EQ(kept_by_name.at("c_staggered_l0").level, 0);
  EXPECT_FALSE(kept_by_name.contains("c_open_best_child"));
  EXPECT_FALSE(kept_by_name.contains("c_open_end_child"));
  EXPECT_FALSE(kept_by_name.contains("c_staggered_l1"));

  // Bucket D assertions:
  ASSERT_TRUE(kept_by_name.contains("d_kept_l0"));
  EXPECT_EQ(kept_by_name.at("d_kept_l0").level, 0);
  EXPECT_FALSE(kept_by_name.contains("d_dropped_l0"));
  ASSERT_TRUE(kept_by_name.contains("d_staggered_l1"));
  EXPECT_EQ(kept_by_name.at("d_staggered_l1").level, 1);
  EXPECT_DOUBLE_EQ(kept_by_name.at("d_staggered_l1").start, 75001.0);
  EXPECT_DOUBLE_EQ(kept_by_name.at("d_staggered_l1").total_time, 5.0);
}

// Returns the fraction of `range_us` covered by the union of entries on
// relative level `rel_level` of `group`.
double LevelOccupancy(const FlameChartTimelineData& data, const Group& group,
                      int rel_level, Microseconds range_us) {
  std::vector<std::pair<Microseconds, Microseconds>> spans;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.EntryLevel(i) != group.start_level + rel_level) continue;
    const Microseconds start = data.EntryStartUs(i);
    spans.emplace_back(start, start + data.EntryTotalUs(i));
  }
  absl::c_sort(spans);
  Microseconds covered = 0.0;
  Microseconds covered_end = std::numeric_limits<Microseconds>::lowest();
  for (const auto& [start, end] : spans) {
    const Microseconds clipped_start = std::max(start, covered_end);
    if (end > clipped_start) covered += end - clipped_start;
    covered_end = std::max(covered_end, end);
  }
  return covered / range_us;
}

TEST_F(DataProviderTest,
       FinalFlushPreservesNonLeafDeviceLevelOccupancyAfterHostDrainCompaction) {
  constexpr int kSteps = 20000;
  constexpr int kIdleBeginStep = 8000;
  constexpr int kIdleEndStep = 9000;
  constexpr Microseconds kStepUs = 1000.0;
  constexpr Microseconds kTraceEndUs = kSteps * kStepUs;
  constexpr Microseconds kIdleBeginUs = kIdleBeginStep * kStepUs;
  constexpr Microseconds kIdleEndUs = kIdleEndStep * kStepUs;
  constexpr int kHostBatches = 3;
  constexpr int kHostTracksPerBatch = 50;
  constexpr int kEventsPerHostTrack = 4000;
  constexpr Microseconds kContainmentToleranceUs = 1e-6;
  const std::vector<std::string> kDeviceTracks = {"XLA TraceMe", "TEC 0"};

  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(timeline_.incremental_fetch_enabled());

  // Two nested device tracks: per step, one 800 us parent with three 200 us
  // leaf children, except for an idle window with no device activity.
  ParsedTraceEvents device_chunk;
  device_chunk.flame_events.push_back(
      CreateProcessEvent(1, "host:0 /device:TPU:0"));
  EventId next_id = 1;
  for (size_t t = 0; t < kDeviceTracks.size(); ++t) {
    const ThreadId tid = 10 + static_cast<ThreadId>(t);
    device_chunk.flame_events.push_back(
        CreateThreadEvent(1, tid, kDeviceTracks[t]));
    for (int k = 0; k < kSteps; ++k) {
      if (k >= kIdleBeginStep && k < kIdleEndStep) continue;
      const Microseconds ts = k * kStepUs;
      device_chunk.flame_events.push_back(
          MakeSpan(Phase::kComplete, next_id++, 1, tid, "parent", ts, 800.0));
      for (const Microseconds offset : {50.0, 300.0, 550.0}) {
        device_chunk.flame_events.push_back(MakeSpan(
            Phase::kComplete, next_id++, 1, tid, "leaf", ts + offset, 200.0));
      }
    }
  }
  data_provider_.AppendTraceEventsIncremental(
      std::move(device_chunk), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush);

  constexpr int kDeviceSteps = kSteps - (kIdleEndStep - kIdleBeginStep);
  absl::flat_hash_map<std::string, std::array<double, 2>> mid_occupancy;
  {
    const FlameChartTimelineData& data = timeline_.timeline_data();
    for (const std::string& track : kDeviceTracks) {
      const Group* group = FindGroupByName(data.groups, track);
      ASSERT_NE(group, nullptr) << track;
      ASSERT_EQ(group->level_count, 2) << track;
      for (int l = 0; l < 2; ++l) {
        mid_occupancy[track][l] = LevelOccupancy(data, *group, l, kTraceEndUs);
      }
      EXPECT_NEAR(mid_occupancy[track][0], 0.8 * kDeviceSteps / kSteps, 1e-6)
          << track;
    }
    EXPECT_EQ(data.total_events(), kDeviceTracks.size() * kDeviceSteps * 4);
  }

  // Deferred host processes drain at the end of the stream (150 processes ->
  // `per_pid_cap` ~ 2,317), forcing aggressive compaction on pid 1's nested
  // device tracks.
  for (int batch = 0; batch < kHostBatches; ++batch) {
    ParsedTraceEvents host_chunk;
    for (int h = 0; h < kHostTracksPerBatch; ++h) {
      const ProcessId host_pid = 100 + batch * kHostTracksPerBatch + h;
      const ThreadId tid = 1000 + batch * kHostTracksPerBatch + h;
      host_chunk.flame_events.push_back(CreateProcessEvent(
          host_pid, absl::StrCat("host:", host_pid, " CPU")));
      host_chunk.flame_events.push_back(
          CreateThreadEvent(host_pid, tid, absl::StrCat("host_", tid)));
      for (int i = 0; i < kEventsPerHostTrack; ++i) {
        host_chunk.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++,
                                                   host_pid, tid, "host_ev",
                                                   i * 5000.0, 10.0));
      }
    }
    const bool is_final = (batch + 1 == kHostBatches);
    if (is_final) data_provider_.MarkFinishingIncrementalLoad();
    data_provider_.AppendTraceEventsIncremental(
        std::move(host_chunk), timeline_,
        is_final ? DataProvider::TimelineFlushMode::kAutoFlush
                 : DataProvider::TimelineFlushMode::kDeferFlush);
  }
  data_provider_.FinishIncrementalLoad();

  EXPECT_TRUE(data_provider_.was_compacted());
  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_LT(data.total_events(), 600000u);
  for (const std::string& track : kDeviceTracks) {
    const Group* group = FindGroupByName(data.groups, track);
    ASSERT_NE(group, nullptr) << track;
    ASSERT_EQ(group->level_count, 2) << track;
    for (int l = 0; l < 2; ++l) {
      EXPECT_GE(LevelOccupancy(data, *group, l, kTraceEndUs),
                0.9 * mid_occupancy[track][l])
          << track << " level " << l;
    }

    std::vector<std::pair<Microseconds, Microseconds>> level0_spans;
    size_t level0_count = 0;
    bool has_level0_parent = false;
    for (size_t i = 0; i < data.total_events(); ++i) {
      const int rel_level =
          static_cast<int>(data.EntryLevel(i)) - group->start_level;
      if (rel_level < 0 || rel_level >= group->level_count) continue;
      const Microseconds start = data.EntryStartUs(i);
      const Microseconds total = data.EntryTotalUs(i);
      const Microseconds end = start + total;
      EXPECT_TRUE(end <= kIdleBeginUs || start >= kIdleEndUs)
          << track << " span [" << start << ", " << end
          << "] bridged the idle window";
      if (rel_level == 0) {
        ++level0_count;
        level0_spans.emplace_back(start, end);
        has_level0_parent |= data.GetEntrySelfTime(i) < total;
      }
    }
    EXPECT_LT(level0_count, static_cast<size_t>(kDeviceSteps)) << track;
    EXPECT_TRUE(has_level0_parent) << track;

    absl::c_sort(level0_spans);
    for (size_t i = 0; i < data.total_events(); ++i) {
      if (data.EntryLevel(i) != group->start_level + 1) continue;
      const Microseconds start = data.EntryStartUs(i);
      const Microseconds end = start + data.EntryTotalUs(i);
      auto it = absl::c_upper_bound(
          level0_spans,
          std::make_pair(start + kContainmentToleranceUs,
                         std::numeric_limits<Microseconds>::max()));
      ASSERT_NE(it, level0_spans.begin()) << track;
      EXPECT_GE(std::prev(it)->second + kContainmentToleranceUs, end)
          << track << " level-1 span [" << start << ", " << end
          << "] is outside every kept level-0 span";
    }
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalLocksInitialViewportToFullTimespan) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Batch 1 covers only [100 us, 500 us], while full_timespan spans [0, 30 ms]
  // ([0, 30000 us]). Frame 0 should immediately anchor visible_range to
  // [0, 30000 us] instead of [100, 500] so subsequent flushes do not jump.
  ParsedTraceEvents batch1;
  batch1.full_timespan = std::make_pair(0.0, 30.0);
  batch1.flame_events = {
      CreateProcessEvent(1, "device:TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1, 1, 1, "op_early", 100.0, 400.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 30000.0));
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(0.0, 30000.0));

  // Batch 2 widens observed events to [100 us, 12000 us] (>15% wider than
  // batch 1), yet visible_range stays anchored at [0, 30000 us] with zero jump.
  ParsedTraceEvents batch2;
  batch2.full_timespan = std::make_pair(0.0, 30.0);
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 2, 1, 1, "op_mid", 5000.0, 7000.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch2),
                                                          timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 30000.0));

  // If the user manually zooms mid-stream, later flushes preserve their zoom
  // even when full_timespan widens beyond the initial anchored range.
  timeline_.SetVisibleRange({2000.0, 6000.0}, /*animate=*/false);
  ParsedTraceEvents batch3;
  batch3.full_timespan = std::make_pair(0.0, 40.0);
  batch3.flame_events = {
      MakeSpan(Phase::kComplete, 3, 1, 1, "op_late", 20000.0, 9000.0),
  };
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch3),
                                                          timeline_));
  data_provider_.FinishIncrementalLoad();
  EXPECT_EQ(timeline_.visible_range(), TimeRange(2000.0, 6000.0));
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(0.0, 40000.0));
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalAlignsDataTimeRangeAndAppliesHysteresis) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Batch 1 has observed bounds slightly wider than full_timespan; both
  // visible_range and data_time_range must cover the wider anchored range.
  ParsedTraceEvents batch1;
  batch1.full_timespan = std::make_pair(0.0, 2000.0);  // 2,000,000 us
  batch1.flame_events = {
      CreateProcessEvent(1, "device:TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1, 1, 1, "op_wide", 100.0, 2100000.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 2100100.0));
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(0.0, 2100100.0));

  // Progressive full_timespan growth under 15% does not rescale rects mid-load.
  ParsedTraceEvents batch2;
  batch2.full_timespan = std::make_pair(0.0, 2250.0);  // +7%
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 2150000.0, 50000.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch2),
                                                          timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 2100100.0));
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(0.0, 2250000.0));

  // Growth over 15% re-anchors visible_range cleanly when user has not zoomed.
  ParsedTraceEvents batch3;
  batch3.full_timespan = std::make_pair(0.0, 2600.0);  // >15% wider
  batch3.flame_events = {
      MakeSpan(Phase::kComplete, 3, 1, 1, "op_3", 2500000.0, 50000.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch3),
                                                          timeline_));
  EXPECT_EQ(timeline_.visible_range(), TimeRange(0.0, 2600000.0));
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(0.0, 2600000.0));
  data_provider_.FinishIncrementalLoad();
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalCapsInitialViewportToThreeSeconds) {
  // Long trace (> 3 s): reserve the full session span in data_time_range on
  // Frame 0 while capping the initial auto-anchored viewport to [start, +3 s]
  // so remaining events stream off-screen without view jumping.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);

    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 13108.5);  // 13.11 s hint
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_early", 29400.0, 65000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(0.0, 13108500.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 3000000.0));

    // Events streaming past 3 s keep processing behind the scenes with zero
    // viewport jump.
    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 13108.5);
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_late", 9500000.0, 500000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(0.0, 13108500.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 3000000.0));

    // Final exact bounds narrow from 13.11 s to [29.4 ms, 11.94 s]; start
    // shifts by <2% of 3 s, so data_time_range updates with zero viewport jump.
    ParsedTraceEvents b3;
    b3.full_timespan = std::make_pair(29.4, 11936.3);
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b3), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(29400.0, 11936300.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 3000000.0));
    dp.FinishIncrementalLoad();
  }

  // Fallback without upfront full_timespan also caps at 3 s once observed
  // bounds exceed 3 s.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);

    ParsedTraceEvents b1;
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 100000.0, 5000000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(100000.0, 5100000.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(100000.0, 3100000.0));
    dp.FinishIncrementalLoad();
  }

  // Explicit URL view_start/view_end (> 3 s) bypasses the 3 s auto-cap.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);

    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 20000.0);
    b1.visible_range_from_url = std::make_pair(5000.0, 11000.0);
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 10000.0, 50000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(0.0, 20000000.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(5000000.0, 11000000.0));
    dp.FinishIncrementalLoad();
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalSkipsSmallFinalRescaleWithinTolerance) {
  // Case 1: Final exact span differs by <2% from the Frame 0 hint -> update
  // data_time_range but skip rescaling visible_range to avoid end-of-stream
  // jitter.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 2000.0);  // 2 s hint (<= 3 s)
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 10000.0, 65000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));

    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(10.0, 1990.0);  // ~1% narrower
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_EQ(tl.data_time_range(), TimeRange(10000.0, 1990000.0));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));
    dp.FinishIncrementalLoad();
  }

  // Case 2: Mid-stream delta (7%, suppressed by 15% hysteresis) is >=2%, so
  // finishing flags a pending update and snaps visible_range cleanly.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 2000.0);
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 0.0, 500000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));

    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 2140.0);  // +7%
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 2000000.0, 140000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));
    EXPECT_FALSE(dp.HasPendingRefetchUpdate());

    dp.MarkFinishingIncrementalLoad();
    EXPECT_TRUE(dp.HasPendingRefetchUpdate());
    ParsedTraceEvents finish_empty;
    finish_empty.full_timespan = std::make_pair(0.0, 2140.0);
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(finish_empty), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(0.0, 2140000.0));
    EXPECT_EQ(tl.data_time_range(), TimeRange(0.0, 2140000.0));
    dp.FinishIncrementalLoad();
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalReappliesUrlVisibleRangeAsBoundsExpand) {
  // Partial Frame 0 bounds initially clamp a zoomed-in URL range; later frames
  // expanding full_timespan restore the exact deeplink unless the user moves
  // the viewport manually.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 541.7);
    b1.visible_range_from_url = std::make_pair(17560.0, 17620.0);
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 1000.0, 50000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    EXPECT_DOUBLE_EQ(tl.visible_range().start(), 481700.0);
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 541700.0);

    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 31737.0);
    b2.visible_range_from_url = std::make_pair(17560.0, 17620.0);
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 17570000.0, 10000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(17560000.0, 17620000.0));
    dp.FinishIncrementalLoad();
  }

  // Manual user zoom/pan mid-stream prevents overwriting the viewport.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 541.7);
    b1.visible_range_from_url = std::make_pair(17560.0, 17620.0);
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 1000.0, 50000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    tl.SetVisibleRange({100000.0, 200000.0}, /*animate=*/false);

    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 31737.0);
    b2.visible_range_from_url = std::make_pair(17560.0, 17620.0);
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 17570000.0, 10000.0),
    };
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(100000.0, 200000.0));
    dp.FinishIncrementalLoad();
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalPreservesInFlightAnimatedZoomOnFinish) {
  // Case 1: with valid full_timespan.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 2000.0);
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 100.0, 500.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));

    // Start animated zoom before any Animation::UpdateAll tick: visible_range()
    // still equals last_auto_visible_range while visible_range_target() moved.
    tl.SetVisibleRange({400000.0, 600000.0}, /*animate=*/true);
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));
    ASSERT_EQ(tl.visible_range_target(), TimeRange(400000.0, 600000.0));

    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 4000.0);
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 3000000.0, 500.0),
    };
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    dp.FinishIncrementalLoad();
    EXPECT_EQ(tl.visible_range_target(), TimeRange(400000.0, 600000.0));
  }

  // Case 2: without full_timespan (fallback observed-bounds branch).
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 0.0, 2000000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));

    tl.SetVisibleRange({400000.0, 600000.0}, /*animate=*/true);
    ASSERT_EQ(tl.visible_range(), TimeRange(0.0, 2000000.0));
    ASSERT_EQ(tl.visible_range_target(), TimeRange(400000.0, 600000.0));

    ParsedTraceEvents b2;
    b2.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 3000000.0, 1000000.0),
    };
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    dp.FinishIncrementalLoad();
    EXPECT_EQ(tl.visible_range_target(), TimeRange(400000.0, 600000.0));
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalHandlesUrlRefetchDegenerateAndMetadataOnly) {
  // 1. Metadata-only flushes never oscillate visible_range away from Zero().
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    for (int i = 0; i < 2; ++i) {
      ParsedTraceEvents meta;
      meta.full_timespan = std::make_pair(0.0, 30.0);
      meta.flame_events = {CreateProcessEvent(1, "device:TPU:0")};
      dp.AppendTraceEventsIncremental(std::move(meta), tl);
      EXPECT_EQ(tl.visible_range(), TimeRange::Zero());
    }
    dp.FinishIncrementalLoad();
  }

  // 2. visible_range_from_url is preserved instead of expanding to
  // full_timespan.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents batch;
    batch.full_timespan = std::make_pair(0.0, 50.0);
    batch.visible_range_from_url = std::make_pair(5.0, 10.0);
    batch.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 6000.0, 1000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(batch), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(5000.0, 10000.0));
    dp.FinishIncrementalLoad();
  }

  // 3. Refetch preserves existing zoomed viewport even with full_timespan set.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents init;
    init.full_timespan = std::make_pair(0.0, 50.0);
    init.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 1000.0, 1000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(init), tl));
    dp.FinishIncrementalLoad();

    tl.SetVisibleRange({10000.0, 15000.0}, /*animate=*/false);
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents refetch;
    refetch.full_timespan = std::make_pair(0.0, 50.0);
    refetch.flame_events = {
        MakeSpan(Phase::kComplete, 2, 1, 1, "op_refetch", 11000.0, 500.0),
    };
    dp.MarkFinishingIncrementalLoad();
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(refetch), tl));
    dp.FinishIncrementalLoad();
    EXPECT_EQ(tl.visible_range(), TimeRange(10000.0, 15000.0));
  }

  // 4. Degenerate full_timespan (second <= first) falls back to observed
  // bounds.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents batch;
    batch.full_timespan = std::make_pair(10.0, 10.0);
    batch.flame_events = {
        CreateProcessEvent(1, "device:TPU:0"),
        CreateThreadEvent(1, 1, "XLA Ops"),
        MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 1000.0, 2000.0),
    };
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(batch), tl));
    EXPECT_EQ(tl.visible_range(), TimeRange(1000.0, 3000.0));
    dp.FinishIncrementalLoad();
  }
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalDefersMidStreamFlushDuringZoomAnimation) {
  data_provider_.BeginIncrementalLoad(timeline_);

  ParsedTraceEvents batch1;
  batch1.full_timespan = std::make_pair(0.0, 10.0);
  batch1.flame_events = {
      CreateProcessEvent(1, "device:TPU:0"),
      CreateThreadEvent(1, 1, "XLA Ops"),
      MakeSpan(Phase::kComplete, 1, 1, 1, "op_1", 100.0, 200.0),
  };
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));
  ASSERT_EQ(timeline_.timeline_data().total_events(), 1u);

  // Start an animated zoom so visible_range() != visible_range_target().
  timeline_.SetVisibleRange({1000.0, 3000.0}, /*animate=*/true);
  ASSERT_NE(timeline_.visible_range(), timeline_.visible_range_target());

  ParsedTraceEvents batch2;
  batch2.full_timespan = std::make_pair(0.0, 10.0);
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 2, 1, 1, "op_2", 1500.0, 300.0),
  };
  EXPECT_FALSE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));

  // Mid-animation flush is deferred so zoom animation stays smooth.
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), ElementsAre("op_1"));
  EXPECT_TRUE(data_provider_.HasPendingRefetchUpdate());

  // Once the zoom animation settles, a normal non-finishing auto-flush emits
  // buffered rects before FinishIncrementalLoad().
  timeline_.SetVisibleRange({1000.0, 3000.0}, /*animate=*/false);
  ASSERT_EQ(timeline_.visible_range(), timeline_.visible_range_target());
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{}, timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("op_1", "op_2"));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalFlushCooldownAndBackwardClockStep) {
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(100);
  data_provider_.SetNowFnForTest([&fake_now]() { return fake_now; });
  timeline_.set_incremental_fetch_enabled(false);
  data_provider_.BeginIncrementalLoad(timeline_);

  // First flush ingests > 250,000 events (activating the 500 ms cooldown).
  ParsedTraceEvents batch1;
  batch1.flame_events.reserve(250010);
  batch1.flame_events.push_back(CreateProcessEvent(1, "device:TPU:0"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 1, "XLA Ops"));
  for (int i = 0; i < 250002; ++i) {
    batch1.flame_events.push_back(
        MakeSpan(Phase::kComplete, i + 1, 1, 1, "op_init", i * 2.0, 1.0));
  }
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));

  // Add a new process + > 200,000 events within 250 ms (< 500 ms): suppressed.
  fake_now += absl::Milliseconds(250);
  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(200010);
  batch2.flame_events.push_back(CreateProcessEvent(2, "device:TPU:1"));
  batch2.flame_events.push_back(CreateThreadEvent(2, 1, "XLA Ops"));
  for (int i = 0; i < 200002; ++i) {
    batch2.flame_events.push_back(
        MakeSpan(Phase::kComplete, 300000 + i, 2, 1, "op_p2", i * 2.0, 1.0));
  }
  EXPECT_FALSE(data_provider_.AppendTraceEventsIncremental(std::move(batch2),
                                                           timeline_));
  EXPECT_TRUE(data_provider_.HasPendingRefetchUpdate());

  // Advance past 500 ms from the initial flush: now flushes cleanly.
  fake_now += absl::Milliseconds(300);
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{}, timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());

  // A backward wall-clock jump must NOT stall subsequent flushes once the
  // event delta threshold is satisfied.
  fake_now -= absl::Seconds(10);
  ParsedTraceEvents batch3;
  batch3.flame_events.reserve(200010);
  batch3.flame_events.push_back(CreateProcessEvent(3, "device:TPU:2"));
  batch3.flame_events.push_back(CreateThreadEvent(3, 1, "XLA Ops"));
  for (int i = 0; i < 200002; ++i) {
    batch3.flame_events.push_back(
        MakeSpan(Phase::kComplete, 600000 + i, 3, 1, "op_p3", i * 2.0, 1.0));
  }
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch3),
                                                          timeline_));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

std::vector<TraceEvent> MakeDeepThreadSliceEvents(
    ProcessId pid = 1, ThreadId tid = 1,
    absl::string_view process_name = "Process 1",
    absl::string_view thread_name = "Thread 1") {
  return {
      CreateProcessEvent(pid, std::string(process_name)),
      CreateThreadEvent(pid, tid, std::string(thread_name)),
      CreateCompleteEvent(pid, tid, "Event 1", /*ts=*/100.0, /*dur=*/100.0),
      CreateCompleteEvent(pid, tid, "Event 2", /*ts=*/110.0, /*dur=*/80.0),
      CreateCompleteEvent(pid, tid, "Event 3", /*ts=*/120.0, /*dur=*/60.0),
  };
}

std::vector<TraceEvent> MakeShallowThreadSliceEvents(
    ProcessId pid = 1, ThreadId tid = 1,
    absl::string_view process_name = "Process 1",
    absl::string_view thread_name = "Thread 1", Microseconds ts = 500.0) {
  return {
      CreateProcessEvent(pid, std::string(process_name)),
      CreateThreadEvent(pid, tid, std::string(thread_name)),
      CreateCompleteEvent(pid, tid, "Event 4", ts, /*dur=*/50.0),
  };
}

TraceEvent CreateAsyncCompleteEvent(ProcessId pid, ThreadId tid,
                                    absl::string_view name, Microseconds ts,
                                    Microseconds dur) {
  TraceEvent event = CreateCompleteEvent(pid, tid, name, ts, dur);
  event.is_async = true;
  return event;
}

FlameChartTimelineData MakeSeededSingleTrackData(absl::string_view process_name,
                                                 absl::string_view thread_name,
                                                 int level_count,
                                                 ProcessId pid = 1,
                                                 ThreadId tid = 10) {
  FlameChartTimelineData data;
  data.groups = {
      {.type = Group::Type::kFlame,
       .name = std::string(process_name),
       .start_level = 0,
       .nesting_level = kProcessNestingLevel,
       .expanded = true,
       .parent_index = -1,
       .level_count = level_count,
       .has_children = true,
       .pid = pid},
      {.type = Group::Type::kFlame,
       .name = std::string(thread_name),
       .start_level = 0,
       .nesting_level = kThreadNestingLevel,
       .expanded = true,
       .parent_index = 0,
       .level_count = level_count,
       .pid = pid,
       .tid = tid},
  };
  data.level_offsets.assign(level_count + 1, 0);
  return data;
}

TEST_F(DataProviderTest, ProcessTrackMonotonicLevelCountRetainedAcrossSlices) {
  // Slice 1: Process 1 has 3 overlapping events on Thread 1 (3 levels).
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);

  const std::vector<Group>& groups1 = timeline_.timeline_data().groups;
  ASSERT_GE(groups1.size(), 2u);
  EXPECT_EQ(groups1[0].name, "Process 1");
  EXPECT_EQ(groups1[0].level_count, 3);
  EXPECT_EQ(groups1[1].name, "Thread 1");
  EXPECT_EQ(groups1[1].level_count, 3);

  // Slice 2: Process 1 has only 1 non-overlapping event (1 level).
  data_provider_.ProcessTraceEvents({MakeShallowThreadSliceEvents(), {}},
                                    timeline_);

  const std::vector<Group>& groups2 = timeline_.timeline_data().groups;
  ASSERT_GE(groups2.size(), 2u);
  EXPECT_EQ(groups2[0].name, "Process 1");
  EXPECT_EQ(groups2[0].level_count, 3);
  EXPECT_EQ(groups2[1].name, "Thread 1");
  EXPECT_EQ(groups2[1].level_count, 3);
}

TEST_F(DataProviderTest, DataProviderResetAndEmptyLoadClearsObservedLevels) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 3);

  data_provider_.Reset();
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_TRUE(timeline_.observed_track_levels().empty());

  data_provider_.ProcessTraceEvents({MakeShallowThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       ClearObservedTrackLevelsResetsMonotonicHeightOnNextLoad) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 3);

  timeline_.ClearObservedTrackLevels();
  data_provider_.ProcessTraceEvents({MakeShallowThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_DroppedOpenModuleRefreshesXlaOpsModules) {
  // Single-pass reference, without jit_train(1), which never closes, so the
  // ops in it are in no HLO module.
  ParsedTraceEvents single_pass;
  single_pass.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9000, 1, 1, "jit_init(0)", 0.0, 5.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };
  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(single_pass, single_timeline);

  ParsedTraceEvents chunk1;
  chunk1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateSortIndexMetadataEvent(kProcessSortIndex, 1, 0, "1"),
      CreateThreadEvent(1, 1, "XLA Modules"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 1, "1"),
      CreateThreadEvent(1, 2, "XLA Ops"),
      CreateSortIndexMetadataEvent(kThreadSortIndex, 1, 2, "2"),
      MakeSpan(Phase::kComplete, 9000, 1, 1, "jit_init(0)", 0.0, 5.0),
      MakeSpan(Phase::kDurationBegin, 9001, 1, 1, "jit_train(1)", 10.0, 90.0),
      MakeSpan(Phase::kComplete, 101, 1, 2, "fusion.1", 20.0, 30.0),
  };
  ParsedTraceEvents chunk2;
  chunk2.flame_events = {
      MakeSpan(Phase::kDurationBegin, 9002, 1, 1, "jit_train(1)", 10.0, 190.0),
      MakeSpan(Phase::kComplete, 102, 1, 2, "fusion.2", 120.0, 40.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(chunk2), timeline_);
  // While jit_train(1) is open, the ops are in it.
  const std::optional<size_t> fusion_idx =
      FindEntryIndexByName(timeline_.timeline_data(), "fusion.1");
  ASSERT_TRUE(fusion_idx.has_value());
  EXPECT_THAT(timeline_.timeline_data().GetEntryArgs(*fusion_idx),
              Contains(Pair(std::string(kHloModule), "jit_train(1)")));
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncremental_DropDuringRefetchKeepsObservedLevels) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  ASSERT_EQ(timeline_.timeline_data().groups[1].level_count, 3);

  // A refetch of a window with a single level, and an open span that never
  // closes and is dropped.
  ParsedTraceEvents refetch;
  refetch.flame_events = MakeShallowThreadSliceEvents();
  refetch.flame_events.push_back(
      MakeSpan(Phase::kDurationBegin, 9001, 1, 1, "open", 600.0, 10.0));
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(refetch), timeline_);
  ASSERT_TRUE(data_provider_.last_load_was_refetch());
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.AppendTraceEventsIncremental(ParsedTraceEvents(), timeline_);
  data_provider_.FinishIncrementalLoad();

  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), ElementsAre("Event 4"));
  // The track keeps its observed height.
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 3);
}

TEST_F(DataProviderTest,
       TimelineResetForNewDatasetResetsMonotonicHeightOnNextLoad) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 3);

  timeline_.ResetForNewDataset();
  data_provider_.ProcessTraceEvents({MakeShallowThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       EmptyTraceOnFreshDataProviderClearsStaleTimelineObservedLevels) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_FALSE(timeline_.observed_track_levels().empty());

  DataProvider fresh_provider;
  fresh_provider.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_TRUE(timeline_.observed_track_levels().empty());

  fresh_provider.ProcessTraceEvents({MakeShallowThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       EmptyIncrementalBatchAfterResetClearsTimelineObservedLevels) {
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = MakeDeepThreadSliceEvents()},
      timeline_);
  data_provider_.FinishIncrementalLoad();
  ASSERT_FALSE(timeline_.observed_track_levels().empty());

  data_provider_.Reset();
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental({}, timeline_);
  data_provider_.FinishIncrementalLoad();
  EXPECT_TRUE(timeline_.observed_track_levels().empty());

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = MakeShallowThreadSliceEvents()},
      timeline_);
  data_provider_.FinishIncrementalLoad();
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       EmptyIncrementalBatchOnFreshDataProviderClearsStaleObservedLevels) {
  data_provider_.ProcessTraceEvents({MakeDeepThreadSliceEvents(), {}},
                                    timeline_);
  ASSERT_FALSE(timeline_.observed_track_levels().empty());

  DataProvider fresh_provider;
  fresh_provider.BeginIncrementalLoad(timeline_);
  fresh_provider.AppendTraceEventsIncremental({}, timeline_);
  fresh_provider.FinishIncrementalLoad();
  EXPECT_TRUE(timeline_.observed_track_levels().empty());

  fresh_provider.BeginIncrementalLoad(timeline_);
  fresh_provider.MarkFinishingIncrementalLoad();
  fresh_provider.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = MakeShallowThreadSliceEvents()},
      timeline_);
  fresh_provider.FinishIncrementalLoad();
  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
}

TEST_F(DataProviderTest,
       StreamingIncrementalRefetchRetainsMonotonicLevelCountsAndResets) {
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = MakeDeepThreadSliceEvents()},
      timeline_));
  data_provider_.FinishIncrementalLoad();

  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 3);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 3);

  timeline_.SetVisibleRange({450.0, 550.0});
  ParsedTraceEvents slice2{.flame_events = MakeShallowThreadSliceEvents()};
  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_TRUE(data_provider_.last_load_was_refetch());
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(slice2, timeline_));
  data_provider_.FinishIncrementalLoad();

  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 3);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 3);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), ElementsAre("Event 4"));

  data_provider_.Reset();
  timeline_.ResetForNewDataset();
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(slice2),
                                                          timeline_));
  data_provider_.FinishIncrementalLoad();

  ASSERT_GE(timeline_.timeline_data().groups.size(), 2u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].level_count, 1);
  EXPECT_EQ(timeline_.timeline_data().groups[1].level_count, 1);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()), ElementsAre("Event 4"));
}

TEST_F(DataProviderTest,
       MultiProcessSucceedingProcessStartLevelStationaryAcrossSlices) {
  // Slice 1: Process 1 has 3 overlapping events (3 levels), Process 2 has 1.
  std::vector<TraceEvent> slice1_events = MakeDeepThreadSliceEvents();
  slice1_events.push_back(CreateProcessEvent(2, "Process 2"));
  slice1_events.push_back(CreateThreadEvent(2, 1, "Thread 1"));
  slice1_events.push_back(
      CreateCompleteEvent(2, 1, "P2_E1", /*ts=*/100.0, /*dur=*/50.0));
  data_provider_.ProcessTraceEvents({slice1_events, {}}, timeline_);

  const Group* p2_s1 =
      FindGroupByName(timeline_.timeline_data().groups, "Process 2");
  ASSERT_NE(p2_s1, nullptr);
  EXPECT_EQ(p2_s1->start_level, 3);

  // Slice 2: Process 1 has only 1 event now (shallower region).
  std::vector<TraceEvent> slice2_events = MakeShallowThreadSliceEvents();
  slice2_events.push_back(CreateProcessEvent(2, "Process 2"));
  slice2_events.push_back(CreateThreadEvent(2, 1, "Thread 1"));
  slice2_events.push_back(
      CreateCompleteEvent(2, 1, "P2_E2", /*ts=*/500.0, /*dur=*/50.0));
  data_provider_.ProcessTraceEvents({slice2_events, {}}, timeline_);

  const Group* p2_s2 =
      FindGroupByName(timeline_.timeline_data().groups, "Process 2");
  ASSERT_NE(p2_s2, nullptr);
  // Process 2's start level must stay stationary at 3 rather than shifting
  // to 1.
  EXPECT_EQ(p2_s2->start_level, 3);
}

TEST_F(DataProviderTest,
       MpmdEmptyThreadRetainedAcrossSlicesWhenPreviouslyObserved) {
  // Slice 1: Non-primary MPMD thread ("Worker Thread" on Process 1) has
  // 2 overlapping events (2 levels).
  ParsedTraceEvents slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "Worker Thread"),
              CreateCompleteEvent(1, 10, "Op 1", /*ts=*/100.0, /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "Op 1b", /*ts=*/110.0, /*dur=*/80.0),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "Process 2 Thread"),
              CreateCompleteEvent(2, 20, "Op 2", /*ts=*/100.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(slice1, timeline_);

  const Group* worker_s1 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker_s1, nullptr);
  EXPECT_EQ(worker_s1->level_count, 2);

  // Slice 2: "Worker Thread" on Process 1 has NO events in this slice, while
  // Process 2 still has events.
  ParsedTraceEvents slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "Worker Thread"),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "Process 2 Thread"),
              CreateCompleteEvent(2, 20, "Op 3", /*ts=*/500.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(slice2, timeline_);

  const Group* worker_s2 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  // The non-primary thread group must be retained because it was previously
  // observed.
  ASSERT_NE(worker_s2, nullptr);
  EXPECT_EQ(worker_s2->level_count, 2);

  // Slice 3: Panning across an idle MPMD window (even with incremental loading
  // settled) where an unranked process has 0 events pops all groups (producing
  // groups.empty()), which must NOT clear observed levels on the next active
  // slice.
  timeline_.set_is_incremental_loading(false);
  ParsedTraceEvents idle_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(
                  1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
              CreateThreadEvent(1, 10, "Worker Thread"),
              CreateProcessEvent(2, "Process 2"),
              CreateProcessSortIndexEvent(
                  2, absl::StrCat(kMpmdUnrankedSortIndexBase + 2)),
              CreateThreadEvent(2, 20, "Process 2 Thread"),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(idle_slice, timeline_);
  EXPECT_TRUE(timeline_.timeline_data().groups.empty());
  EXPECT_FALSE(timeline_.observed_track_levels().empty());

  // Slice 4: Returning to an active slice with 1 event on "Worker Thread"
  // preserves the observed level_count of 2 from Slice 1.
  ParsedTraceEvents active_slice{
      .flame_events = MakeShallowThreadSliceEvents(
          /*pid=*/1, /*tid=*/10, "Process 1", "Worker Thread", /*ts=*/900.0),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(active_slice, timeline_);
  const Group* worker_s4 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker_s4, nullptr);
  EXPECT_EQ(worker_s4->level_count, 2);
}

TEST_F(DataProviderTest, TimelineResetAfterIdleMpmdSliceClearsObservedLevels) {
  ParsedTraceEvents deep_slice{
      .flame_events = MakeDeepThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                "Process 1", "Worker Thread"),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(deep_slice, timeline_);

  timeline_.set_is_incremental_loading(false);
  ParsedTraceEvents idle_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(
                  1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
              CreateThreadEvent(1, 10, "Worker Thread"),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(idle_slice, timeline_);
  ASSERT_TRUE(timeline_.timeline_data().groups.empty());
  EXPECT_FALSE(timeline_.observed_track_levels().empty());

  timeline_.ResetForNewDataset();
  ParsedTraceEvents shallow_slice{
      .flame_events = MakeShallowThreadSliceEvents(
          /*pid=*/1, /*tid=*/10, "Process 1", "Worker Thread", /*ts=*/900.0),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(shallow_slice, timeline_);
  const Group* worker =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker, nullptr);
  EXPECT_EQ(worker->level_count, 1);
}

TEST_F(DataProviderTest,
       MpmdSingleToMultiTecTransitionPreservesObservedLevels) {
  // Slice 1: Only TEC 0 has events (2 overlapping events -> level_count = 2);
  // TEC 1 is empty and omitted, so TEC 0 is emitted at kThreadNestingLevel.
  ParsedTraceEvents tec_slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "TecOp1", /*ts=*/100.0, /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "TecOp2", /*ts=*/110.0, /*dur=*/80.0),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp1", /*ts=*/100.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(tec_slice1, timeline_);

  // Slice 2: TEC 0 has 0 events and TEC 1 has 1 event, transitioning both
  // under "TEC Tracks" at kSubTrackNestingLevel while expanding "TEC Tracks"
  // and preserving TEC 0's observed level_count of 2.
  ParsedTraceEvents tec_slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 11, "TecOp4", /*ts=*/300.0, /*dur=*/50.0),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp2", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(tec_slice2, timeline_);

  const Group* tec_tracks_s2 =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks_s2, nullptr);
  EXPECT_TRUE(tec_tracks_s2->expanded);

  // Slice 3: Both TEC 0 and TEC 1 have 0 events in this slice and are retained.
  ParsedTraceEvents tec_slice3{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp3", /*ts=*/500.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(tec_slice3, timeline_);

  const std::vector<Group>& tec_groups3 = timeline_.timeline_data().groups;
  const Group* tec0_s3 = FindGroupByName(tec_groups3, "TEC 0");
  const Group* tec1_s3 = FindGroupByName(tec_groups3, "TEC 1");
  ASSERT_NE(tec0_s3, nullptr);
  ASSERT_NE(tec1_s3, nullptr);
  EXPECT_EQ(tec0_s3->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(tec0_s3->level_count, 2);
  EXPECT_EQ(tec1_s3->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(tec1_s3->level_count, 1);
}

TEST_F(DataProviderTest,
       MpmdInitiallyMultiTecProcessRemainsCollapsedAfterIdleSlice) {
  ParsedTraceEvents multi_tec_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "TecOpA", /*ts=*/300.0, /*dur=*/50.0),
              CreateCompleteEvent(1, 11, "TecOpB", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(multi_tec_slice, timeline_);
  const Group* multi_init =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(multi_init, nullptr);
  EXPECT_FALSE(multi_init->expanded);

  ParsedTraceEvents idle_mpmd_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(
                  1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(idle_mpmd_slice, timeline_);
  ASSERT_TRUE(timeline_.timeline_data().groups.empty());

  data_provider_.ProcessTraceEvents(multi_tec_slice, timeline_);
  const Group* multi_reappear =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(multi_reappear, nullptr);
  EXPECT_FALSE(multi_reappear->expanded);
}

TEST_F(DataProviderTest, MultiTecToSingleTecTransitionPreservesObservedLevels) {
  ParsedTraceEvents multi_tec_slice{
      .flame_events = MakeDeepThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                "Process 1", "TEC 0"),
  };
  multi_tec_slice.flame_events.push_back(CreateThreadEvent(1, 11, "TEC 1"));
  multi_tec_slice.flame_events.push_back(
      CreateCompleteEvent(1, 11, "TecOp4", /*ts=*/100.0, /*dur=*/50.0));
  data_provider_.ProcessTraceEvents(multi_tec_slice, timeline_);

  // A subsequent slice carrying only TEC 0 emits it at kThreadNestingLevel
  // while preserving the 3 levels previously observed under "TEC Tracks".
  DataProvider single_tec_provider;
  ParsedTraceEvents single_tec_slice{
      .flame_events = MakeShallowThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                   "Process 1", "TEC 0"),
  };
  single_tec_provider.ProcessTraceEvents(single_tec_slice, timeline_);

  const Group* tec0 =
      FindGroupByName(timeline_.timeline_data().groups, "TEC 0");
  ASSERT_NE(tec0, nullptr);
  EXPECT_EQ(tec0->nesting_level, kThreadNestingLevel);
  EXPECT_EQ(tec0->level_count, 3);
  EXPECT_FALSE(tec0->is_empty);
}

TEST_F(DataProviderTest,
       CollapsedSingleTecToMultiTecTransitionKeepsTecTracksCollapsed) {
  ParsedTraceEvents single_tec_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "TecOp1", /*ts=*/100.0, /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "TecOp2", /*ts=*/110.0, /*dur=*/80.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(single_tec_slice, timeline_);

  // Simulate the user collapsing the single TEC 0 track.
  FlameChartTimelineData collapsed_data = timeline_.timeline_data();
  const auto it_single_tec0 = absl::c_find_if(
      collapsed_data.groups, [](const Group& g) { return g.name == "TEC 0"; });
  ASSERT_NE(it_single_tec0, collapsed_data.groups.end());
  it_single_tec0->expanded = false;
  timeline_.SetTimelineData(std::move(collapsed_data));

  // Transition to multi-TEC: "TEC Tracks" must stay collapsed because the user
  // collapsed single TEC 0, while TEC 0 preserves its observed height of 2.
  ParsedTraceEvents multi_tec_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "TecOp3", /*ts=*/300.0, /*dur=*/50.0),
              CreateCompleteEvent(1, 11, "TecOp4", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(multi_tec_slice, timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  const Group* tec_tracks = FindGroupByName(groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_FALSE(tec_tracks->expanded);
  const Group* tec0 = FindGroupByName(groups, "TEC 0");
  ASSERT_NE(tec0, nullptr);
  EXPECT_EQ(tec0->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(tec0->level_count, 2);
}

TEST_F(DataProviderTest,
       FreshDataProviderUsesTimelineObservedLevelsForMpmdAndTecTracks) {
  ParsedTraceEvents initial_slice{
      .flame_events = MakeDeepThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                "Process 1", "TEC 0"),
      .mpmd_pipeline_view = true,
  };
  initial_slice.flame_events.push_back(
      CreateThreadEvent(1, 5, "Worker Thread"));
  initial_slice.flame_events.push_back(
      CreateCompleteEvent(1, 5, "WorkerOp", /*ts=*/100.0, /*dur=*/50.0));
  initial_slice.flame_events.push_back(CreateProcessEvent(2, "Process 2"));
  initial_slice.flame_events.push_back(CreateThreadEvent(2, 20, "XLA Modules"));
  initial_slice.flame_events.push_back(
      CreateCompleteEvent(2, 20, "ModOp1", /*ts=*/100.0, /*dur=*/50.0));
  data_provider_.ProcessTraceEvents(initial_slice, timeline_);

  DataProvider fresh_provider;
  ParsedTraceEvents next_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 5, "Worker Thread"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "TecOp4", /*ts=*/300.0, /*dur=*/50.0),
              CreateCompleteEvent(1, 11, "TecOp5", /*ts=*/300.0, /*dur=*/50.0),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp2", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  fresh_provider.ProcessTraceEvents(next_slice, timeline_);

  const std::vector<Group>& groups = timeline_.timeline_data().groups;
  ASSERT_NE(FindGroupByName(groups, "Worker Thread"), nullptr);
  const Group* tec_tracks = FindGroupByName(groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_TRUE(tec_tracks->expanded);
  const Group* tec0 = FindGroupByName(groups, "TEC 0");
  ASSERT_NE(tec0, nullptr);
  EXPECT_EQ(tec0->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(tec0->level_count, 3);
}

TEST_F(DataProviderTest,
       DefaultCollapsedTrackPaddedByObservedLevelsRemainsCollapsed) {
  data_provider_.SetDefaultCollapsedTrackNames({"Worker Thread"});

  // Slice 1: "Worker Thread" spans 3 levels and starts collapsed by default.
  ParsedTraceEvents deep_slice{
      .flame_events = MakeDeepThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                "Process 1", "Worker Thread"),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(deep_slice, timeline_);
  const Group* worker1 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker1, nullptr);
  EXPECT_EQ(worker1->level_count, 3);
  EXPECT_FALSE(worker1->expanded);

  // Slice 2: Idle MPMD slice drops all groups so "Worker Thread" is absent
  // from restored expanded_states on the next slice.
  timeline_.set_is_incremental_loading(false);
  ParsedTraceEvents idle_slice{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(
                  1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
              CreateThreadEvent(1, 10, "Worker Thread"),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(idle_slice, timeline_);
  ASSERT_TRUE(timeline_.timeline_data().groups.empty());
  EXPECT_FALSE(timeline_.observed_track_levels().empty());

  // Slice 3: Reloading with 1 event pads level_count to 3; because level_count
  // > 1, "Worker Thread" must honor default_collapsed_tracks_.
  ParsedTraceEvents single_event_slice{
      .flame_events = MakeShallowThreadSliceEvents(
          /*pid=*/1, /*tid=*/10, "Process 1", "Worker Thread"),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(single_event_slice, timeline_);
  const Group* worker3 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker3, nullptr);
  EXPECT_EQ(worker3->level_count, 3);
  EXPECT_FALSE(worker3->expanded);
}

TEST_F(DataProviderTest,
       DefaultCollapsedTrackObservedAboveMaxExpandedLevelsRemainsCollapsed) {
  data_provider_.SetDefaultCollapsedTrackNames({"Worker Thread"});
  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(2);

  // Slice 1: "Worker Thread" spans 3 levels and starts collapsed by default.
  ParsedTraceEvents deep_slice{
      .flame_events = MakeDeepThreadSliceEvents(/*pid=*/1, /*tid=*/10,
                                                "Process 1", "Worker Thread"),
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(deep_slice, timeline_);
  const Group* worker1 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker1, nullptr);
  EXPECT_EQ(worker1->level_count, 3);
  EXPECT_FALSE(worker1->expanded);

  // Slice 2: Idle MPMD slice drops all groups so "Worker Thread" is absent
  // from restored expanded_states on the next slice.
  timeline_.set_is_incremental_loading(false);
  ParsedTraceEvents idle_slice{
      .flame_events = {
          CreateProcessEvent(1, "Process 1"),
          CreateProcessSortIndexEvent(
              1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
          CreateThreadEvent(1, 10, "Worker Thread"),
      },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(idle_slice, timeline_);
  ASSERT_TRUE(timeline_.timeline_data().groups.empty());

  // Slice 3: Reloading with 2 levels, which alone would start expanded, pads
  // level_count to the 3 observed levels, so "Worker Thread" stays collapsed.
  ParsedTraceEvents two_level_slice{
      .flame_events = {
          CreateProcessEvent(1, "Process 1"),
          CreateThreadEvent(1, 10, "Worker Thread"),
          CreateCompleteEvent(1, 10, "Event 4", /*ts=*/500.0,
                              /*dur=*/50.0),
          CreateCompleteEvent(1, 10, "Event 5", /*ts=*/510.0,
                              /*dur=*/30.0),
      },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(two_level_slice, timeline_);
  const Group* worker3 =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker3, nullptr);
  EXPECT_EQ(worker3->level_count, 3);
  EXPECT_FALSE(worker3->expanded);
}

TEST_F(DataProviderTest, DatasetResetClearsObservedLevelsOnDirectNonEmptyLoad) {
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events = MakeDeepThreadSliceEvents(
              /*pid=*/1, /*tid=*/10, "Process 1", "Worker Thread")},
      timeline_);
  const Group* initial_worker =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(initial_worker, nullptr);
  ASSERT_EQ(initial_worker->level_count, 3);

  // Resetting the provider and timeline dataset must clear Timeline's observed
  // high-water marks for subsequent non-empty loads without requiring an
  // intermediate empty trace.
  data_provider_.Reset();
  timeline_.ResetForNewDataset();

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events = MakeShallowThreadSliceEvents(
              /*pid=*/1, /*tid=*/10, "Process 1", "Worker Thread")},
      timeline_);
  const Group* worker =
      FindGroupByName(timeline_.timeline_data().groups, "Worker Thread");
  ASSERT_NE(worker, nullptr);
  EXPECT_EQ(worker->level_count, 1);
}

TEST_F(DataProviderTest, MpmdUnnamedThreadRetainedAcrossSlicesViaFallbackName) {
  // Slice 1: Process 1 has an unnamed thread (tid = 42, no thread_name
  // metadata) with 2 overlapping events, resolving to "Thread_42".
  ParsedTraceEvents slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateCompleteEvent(1, 42, "UnnamedOp1", /*ts=*/100.0,
                                  /*dur=*/100.0),
              CreateCompleteEvent(1, 42, "UnnamedOp2", /*ts=*/110.0,
                                  /*dur=*/80.0),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp1", /*ts=*/100.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(slice1, timeline_);
  const Group* unnamed1 =
      FindGroupByName(timeline_.timeline_data().groups, "Thread_42");
  ASSERT_NE(unnamed1, nullptr);
  ASSERT_EQ(unnamed1->level_count, 2);

  // Slice 2: tid = 42 has 0 events and still no thread_name metadata. It must
  // be retained in MPMD view via its fallback "Thread_42" name with its
  // observed height preserved.
  ParsedTraceEvents slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp2", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(slice2, timeline_);
  const Group* unnamed2 =
      FindGroupByName(timeline_.timeline_data().groups, "Thread_42");
  ASSERT_NE(unnamed2, nullptr);
  EXPECT_EQ(unnamed2->level_count, 2);
  EXPECT_FALSE(unnamed2->is_empty);
}

TEST_F(DataProviderTest,
       LargeObservedLevelsExpandWithinCapWithoutDroppingEvents) {
  // Seed Timeline with an extreme high-water mark near kMaxTimelineLevels for
  // Process 1 / Thread 1 so DataProvider emits uninflated current levels and
  // Timeline::ApplyMonotonicGroupHeights() caps expansion without pushing
  // Process 2 past uint16_t level range.
  constexpr int kSeededObservedLevels = kMaxTimelineLevels - 4;
  timeline_.SetTimelineData(MakeSeededSingleTrackData("Process 1", "Thread 1",
                                                      kSeededObservedLevels));

  constexpr int kProcess2Depth = 10;
  ParsedTraceEvents trace{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(1, "1"),
              CreateThreadEvent(1, 10, "Thread 1"),
              CreateCompleteEvent(1, 10, "P1Op", /*ts=*/100.0, /*dur=*/100.0),
              CreateProcessEvent(2, "Process 2"),
              CreateProcessSortIndexEvent(2, "2"),
              CreateThreadEvent(2, 20, "Thread 2"),
          },
  };
  for (int i = 0; i < kProcess2Depth; ++i) {
    trace.flame_events.push_back(
        CreateCompleteEvent(2, 20, absl::StrCat("P2Op", i), /*ts=*/100.0 + i,
                            /*dur=*/100.0 - 2.0 * i));
  }

  auto verify_bounded_layout = [&](const FlameChartTimelineData& data) {
    ASSERT_EQ(data.entry_start_times.size(),
              static_cast<size_t>(1 + kProcess2Depth));
    EXPECT_EQ(data.total_levels(), kMaxTimelineLevels);
    const Group* thread1 = FindGroupByName(data.groups, "Thread 1");
    const Group* thread2 = FindGroupByName(data.groups, "Thread 2");
    ASSERT_NE(thread1, nullptr);
    ASSERT_NE(thread2, nullptr);
    EXPECT_EQ(thread1->start_level, 0);
    EXPECT_EQ(thread1->level_count, kMaxTimelineLevels - kProcess2Depth);
    EXPECT_EQ(thread2->start_level, kMaxTimelineLevels - kProcess2Depth);
    EXPECT_EQ(thread2->level_count, kProcess2Depth);
    EXPECT_EQ(data.level_events(0).size(), 1u);
    for (int i = 0; i < kProcess2Depth; ++i) {
      const int level = kMaxTimelineLevels - kProcess2Depth + i;
      EXPECT_EQ(data.level_events(level).size(), 1u);
    }
  };

  // Verify the direct (uncached) ProcessTraceEvents path.
  data_provider_.ProcessTraceEvents(trace, timeline_);
  {
    SCOPED_TRACE("direct ProcessTraceEvents");
    ASSERT_NO_FATAL_FAILURE(verify_bounded_layout(timeline_.timeline_data()));
  }

  // Verify the incremental (cached track) path on a fresh Timeline so it does
  // not vacuously re-verify ProcessTraceEvents' output.
  Timeline incremental_timeline(palette_);
  DataProvider incremental_provider;
  incremental_timeline.SetTimelineData(MakeSeededSingleTrackData(
      "Process 1", "Thread 1", kSeededObservedLevels));
  incremental_provider.BeginIncrementalLoad(incremental_timeline);
  incremental_provider.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(incremental_provider.AppendTraceEventsIncremental(
      trace, incremental_timeline, TimelineFlushMode::kAutoFlush));
  incremental_provider.FinishIncrementalLoad();
  {
    SCOPED_TRACE("incremental AppendTraceEventsIncremental");
    ASSERT_NO_FATAL_FAILURE(
        verify_bounded_layout(incremental_timeline.timeline_data()));
  }
}

TEST_F(DataProviderTest,
       DuplicateNamedThreadsExpandWithinCapWithoutDroppingEvents) {
  // Two distinct threads sharing the same display name ("Process 1"/"Worker")
  // can each independently reach 40,000 levels (fitting individually under
  // kMaxTimelineLevels = 65,535), while summing to 80,000 together. Because
  // DataProvider emits uninflated current levels and delegates monotonic
  // expansion solely to Timeline::ApplyMonotonicGroupHeights(), cumulative
  // expansion is bounded to kMaxTimelineLevels without dropping succeeding
  // tracks' events.
  constexpr int kSeededObservedLevels = 40000;
  constexpr int kProcess2Depth = 5;
  auto seed_both_workers = [&](Timeline& target_timeline) {
    target_timeline.SetTimelineData(MakeSeededSingleTrackData(
        "Process 1", "Worker", kSeededObservedLevels, /*pid=*/1, /*tid=*/10));
    target_timeline.SetTimelineData(MakeSeededSingleTrackData(
        "Process 1", "Worker", kSeededObservedLevels, /*pid=*/1, /*tid=*/11));
  };
  seed_both_workers(timeline_);

  ParsedTraceEvents trace{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateProcessSortIndexEvent(1, "1"),
              CreateThreadEvent(1, 10, "Worker"),
              CreateThreadEvent(1, 11, "Worker"),
              CreateCompleteEvent(1, 10, "W1Op", /*ts=*/100.0, /*dur=*/100.0),
              CreateCompleteEvent(1, 11, "W2Op", /*ts=*/100.0, /*dur=*/100.0),
              CreateProcessEvent(2, "Process 2"),
              CreateProcessSortIndexEvent(2, "2"),
              CreateThreadEvent(2, 20, "Thread 2"),
          },
  };
  for (int i = 0; i < kProcess2Depth; ++i) {
    trace.flame_events.push_back(
        CreateCompleteEvent(2, 20, absl::StrCat("P2Op", i), /*ts=*/100.0 + i,
                            /*dur=*/100.0 - 2.0 * i));
  }

  auto verify_bounded_layout = [&](const FlameChartTimelineData& data) {
    ASSERT_EQ(data.entry_start_times.size(),
              static_cast<size_t>(2 + kProcess2Depth));
    EXPECT_EQ(data.total_levels(), kMaxTimelineLevels);
    std::vector<const Group*> workers;
    for (const Group& group : data.groups) {
      if (group.name == "Worker") {
        workers.push_back(&group);
      }
    }
    ASSERT_EQ(workers.size(), 2u);
    const Group* thread2 = FindGroupByName(data.groups, "Thread 2");
    ASSERT_NE(thread2, nullptr);
    EXPECT_EQ(workers[0]->start_level, 0);
    EXPECT_EQ(workers[0]->level_count, kSeededObservedLevels);
    EXPECT_EQ(workers[1]->start_level, kSeededObservedLevels);
    EXPECT_EQ(workers[1]->level_count,
              kMaxTimelineLevels - kSeededObservedLevels - kProcess2Depth);
    EXPECT_EQ(thread2->start_level, kMaxTimelineLevels - kProcess2Depth);
    EXPECT_EQ(thread2->level_count, kProcess2Depth);
    EXPECT_EQ(data.level_events(0).size(), 1u);
    EXPECT_EQ(data.level_events(kSeededObservedLevels).size(), 1u);
    for (int i = 0; i < kProcess2Depth; ++i) {
      EXPECT_EQ(
          data.level_events(kMaxTimelineLevels - kProcess2Depth + i).size(),
          1u);
    }
  };

  data_provider_.ProcessTraceEvents(trace, timeline_);
  {
    SCOPED_TRACE("direct ProcessTraceEvents");
    ASSERT_NO_FATAL_FAILURE(verify_bounded_layout(timeline_.timeline_data()));
  }

  Timeline incremental_timeline(palette_);
  DataProvider incremental_provider;
  seed_both_workers(incremental_timeline);
  incremental_provider.BeginIncrementalLoad(incremental_timeline);
  incremental_provider.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(incremental_provider.AppendTraceEventsIncremental(
      trace, incremental_timeline, TimelineFlushMode::kAutoFlush));
  incremental_provider.FinishIncrementalLoad();
  {
    SCOPED_TRACE("incremental AppendTraceEventsIncremental");
    ASSERT_NO_FATAL_FAILURE(
        verify_bounded_layout(incremental_timeline.timeline_data()));
  }
}

TEST_F(DataProviderTest, NamedAsyncTecTrackIsolatedFromSyncMultiTecTracks) {
  // Slice 1: Process 1 has only a named async track literally named "TEC 0"
  // with 3 overlapping events (3 levels).
  ParsedTraceEvents slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/100.0,
                                       /*dur=*/100.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/110.0,
                                       /*dur=*/80.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/120.0,
                                       /*dur=*/60.0),
          },
  };
  data_provider_.ProcessTraceEvents(slice1, timeline_);

  const Group* async_tec0_s1 = FindGroupByName(timeline_.timeline_data().groups,
                                               "TEC 0", /*is_async=*/true);
  ASSERT_NE(async_tec0_s1, nullptr);
  EXPECT_EQ(async_tec0_s1->nesting_level, kThreadNestingLevel);
  EXPECT_EQ(async_tec0_s1->level_count, 3);
  EXPECT_EQ(
      timeline_.observed_track_levels().GetForAsyncTrack("Process 1", "TEC 0"),
      3);
  EXPECT_EQ(timeline_.observed_track_levels().GetForThreadTrack(
                "Process 1", "TEC 0", /*pid=*/1, /*tid=*/10),
            0);
  const std::vector<ThreadId> tec_tids = {10, 11};
  EXPECT_EQ(timeline_.observed_track_levels().FindSingleTecTransitionExpanded(
                "Process 1", /*pid=*/1, tec_tids, ExpandedStateMap{},
                [](ThreadId tid) { return tid == 10 ? "TEC 0" : "TEC 1"; }),
            std::nullopt);

  // Slice 2: Process 1 introduces two sync TEC tracks ("TEC 0" and "TEC 1",
  // 1 level each) alongside the shallow named async "TEC 0" (1 event).
  // - "TEC Tracks" must stay collapsed (not spuriously auto-expanded by the
  //   named async "TEC 0" track's expanded state).
  // - Sync "TEC 0" sub-track must stay at 1 level (not cross-inflated to 3 by
  //   the named async "TEC 0" track).
  // - Named async "TEC 0" must preserve its own 3-level high-water mark.
  ParsedTraceEvents slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "SyncTec0", /*ts=*/300.0,
                                  /*dur=*/50.0),
              CreateCompleteEvent(1, 11, "SyncTec1", /*ts=*/300.0,
                                  /*dur=*/50.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/300.0,
                                       /*dur=*/50.0),
          },
  };
  data_provider_.ProcessTraceEvents(slice2, timeline_);

  const std::vector<Group>& groups2 = timeline_.timeline_data().groups;
  const Group* tec_tracks_s2 = FindGroupByName(groups2, kTecTracksGroupName);
  ASSERT_NE(tec_tracks_s2, nullptr);
  EXPECT_FALSE(tec_tracks_s2->expanded);
  const Group* sync_tec0_s2 =
      FindGroupByName(groups2, "TEC 0", /*is_async=*/false);
  const Group* async_tec0_s2 =
      FindGroupByName(groups2, "TEC 0", /*is_async=*/true);
  ASSERT_NE(sync_tec0_s2, nullptr);
  ASSERT_NE(async_tec0_s2, nullptr);
  EXPECT_EQ(sync_tec0_s2->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(sync_tec0_s2->level_count, 1);
  EXPECT_EQ(async_tec0_s2->nesting_level, kThreadNestingLevel);
  EXPECT_EQ(async_tec0_s2->level_count, 3);

  // Slice 3: Sync "TEC 0" grows to 4 overlapping events (4 levels) while named
  // async "TEC 0" stays at 1 event. Sync growth must not cross-inflate async.
  ParsedTraceEvents slice3{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "Sync0_A", /*ts=*/500.0,
                                  /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "Sync0_B", /*ts=*/510.0, /*dur=*/80.0),
              CreateCompleteEvent(1, 10, "Sync0_C", /*ts=*/520.0, /*dur=*/60.0),
              CreateCompleteEvent(1, 10, "Sync0_D", /*ts=*/530.0, /*dur=*/40.0),
              CreateCompleteEvent(1, 11, "Sync1_A", /*ts=*/500.0, /*dur=*/50.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/500.0,
                                       /*dur=*/50.0),
          },
  };
  data_provider_.ProcessTraceEvents(slice3, timeline_);

  const std::vector<Group>& groups3 = timeline_.timeline_data().groups;
  const Group* sync_tec0_s3 =
      FindGroupByName(groups3, "TEC 0", /*is_async=*/false);
  const Group* async_tec0_s3 =
      FindGroupByName(groups3, "TEC 0", /*is_async=*/true);
  ASSERT_NE(sync_tec0_s3, nullptr);
  ASSERT_NE(async_tec0_s3, nullptr);
  EXPECT_EQ(sync_tec0_s3->nesting_level, kSubTrackNestingLevel);
  EXPECT_EQ(sync_tec0_s3->level_count, 4);
  EXPECT_EQ(async_tec0_s3->nesting_level, kThreadNestingLevel);
  EXPECT_EQ(async_tec0_s3->level_count, 3);
}

TEST_F(DataProviderTest,
       ExpandedNamedAsyncTecDoesNotAutoExpandTecTracksOverCollapsedSyncTec) {
  // Slice 1: Process 1 has a single sync "TEC 0" (2 overlapping events so it is
  // collapsible) alongside a named async "TEC 0". Collapse sync "TEC 0" while
  // keeping named async "TEC 0" expanded.
  ParsedTraceEvents slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateCompleteEvent(1, 10, "SyncOp1", /*ts=*/100.0,
                                  /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "SyncOp2", /*ts=*/110.0, /*dur=*/80.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/100.0,
                                       /*dur=*/50.0),
          },
  };
  data_provider_.ProcessTraceEvents(slice1, timeline_);
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "TEC 0") {
        group.expanded = group.is_async;
      }
    }
    timeline_.SetTimelineData(std::move(data));
  }
  const Group* sync_tec0_s1 = FindGroupByName(timeline_.timeline_data().groups,
                                              "TEC 0", /*is_async=*/false);
  const Group* async_tec0_s1 = FindGroupByName(timeline_.timeline_data().groups,
                                               "TEC 0", /*is_async=*/true);
  ASSERT_NE(sync_tec0_s1, nullptr);
  ASSERT_NE(async_tec0_s1, nullptr);
  ASSERT_FALSE(sync_tec0_s1->expanded);
  ASSERT_TRUE(async_tec0_s1->expanded);

  // Slice 2: Process 1 transitions to multi-TEC by adding sync "TEC 1".
  // Expanded named async "TEC 0" must not overwrite collapsed sync "TEC 0" or
  // spuriously auto-expand "TEC Tracks".
  ParsedTraceEvents slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
              CreateThreadEvent(1, 11, "TEC 1"),
              CreateCompleteEvent(1, 10, "SyncOp1", /*ts=*/200.0,
                                  /*dur=*/100.0),
              CreateCompleteEvent(1, 10, "SyncOp2", /*ts=*/210.0, /*dur=*/80.0),
              CreateCompleteEvent(1, 11, "Sync1Op", /*ts=*/200.0, /*dur=*/50.0),
              CreateAsyncCompleteEvent(1, 99, "TEC 0", /*ts=*/200.0,
                                       /*dur=*/50.0),
          },
  };
  data_provider_.ProcessTraceEvents(slice2, timeline_);

  const std::vector<Group>& groups2 = timeline_.timeline_data().groups;
  const Group* tec_tracks_s2 = FindGroupByName(groups2, kTecTracksGroupName);
  const Group* sync_tec0_s2 =
      FindGroupByName(groups2, "TEC 0", /*is_async=*/false);
  const Group* async_tec0_s2 =
      FindGroupByName(groups2, "TEC 0", /*is_async=*/true);
  ASSERT_NE(tec_tracks_s2, nullptr);
  ASSERT_NE(sync_tec0_s2, nullptr);
  ASSERT_NE(async_tec0_s2, nullptr);
  EXPECT_FALSE(tec_tracks_s2->expanded);
  EXPECT_FALSE(sync_tec0_s2->expanded);
  EXPECT_TRUE(async_tec0_s2->expanded);
}

TEST_F(DataProviderTest,
       EmptyLoadPreservesUserStateAndClearsIncrementalExpandedState) {
  // Populate timeline with user state (bookmark, search, selected time range)
  // and a collapsed thread, and settle incremental loading to false.
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = MakeDeepThreadSliceEvents()},
      timeline_);
  timeline_.set_bookmarks_enabled(true);
  timeline_.AddBookmark(150.0);
  timeline_.AddSelectedTimeRange({110.0, 140.0});
  timeline_.SetSearchQuery("Event");
  timeline_.set_is_incremental_loading(false);
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_EQ(timeline_.bookmarks().size(), 1u);
  ASSERT_EQ(timeline_.selected_time_ranges().size(), 1u);
  ASSERT_GT(timeline_.get_search_results_count(), 0);
  ASSERT_FALSE(timeline_.observed_track_levels().empty());

  // 1. Direct ProcessTraceEvents({}, timeline_) on a reset provider must clear
  // observed levels and saved overview while preserving bookmarks, search
  // results, selected time ranges, and is_incremental_loading() == false.
  data_provider_.Reset();
  data_provider_.ProcessTraceEvents(ParsedTraceEvents{}, timeline_);
  EXPECT_TRUE(timeline_.observed_track_levels().empty());
  EXPECT_FALSE(timeline_.is_showing_full_overview());
  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_THAT(timeline_.bookmarks(), ElementsAre(150.0));
  EXPECT_THAT(timeline_.selected_time_ranges(),
              ElementsAre(TimeRange(110.0, 140.0)));
  EXPECT_GT(timeline_.get_search_results_count(), 0);

  // 2. Empty initial chunk in AppendTraceEventsIncremental must preserve user
  // state and clear pre-reset IncrementalState (`base_expanded_states`,
  // `last_emitted_expanded_states`, `initial_data_time_range`) so a subsequent
  // non-empty chunk does not resurrect prior collapsed state.
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{.flame_events = MakeDeepThreadSliceEvents()},
      timeline_);
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "Thread 1") group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }
  timeline_.set_is_incremental_loading(false);

  data_provider_.Reset();
  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_FALSE(data_provider_.AppendTraceEventsIncremental({}, timeline_));
  EXPECT_TRUE(timeline_.observed_track_levels().empty());
  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_THAT(timeline_.bookmarks(), ElementsAre(150.0));
  EXPECT_GT(timeline_.get_search_results_count(), 0);

  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{.flame_events = MakeShallowThreadSliceEvents()},
      timeline_));
  data_provider_.FinishIncrementalLoad();

  const Group* thread1 =
      FindGroupByName(timeline_.timeline_data().groups, "Thread 1");
  ASSERT_NE(thread1, nullptr);
  EXPECT_TRUE(thread1->expanded);
  EXPECT_EQ(thread1->level_count, 1);
  EXPECT_EQ(timeline_.data_time_range(), TimeRange(500.0, 550.0));
}

TEST_F(DataProviderTest,
       SameNamedCounterAndSyncFlameTrackDoNotCollideInExpandedStates) {
  data_provider_.SetDefaultCollapsedTrackNames({"Shared"});
  auto make_slice = [&](Microseconds ts) {
    return ParsedTraceEvents{
        .flame_events =
            {
                CreateProcessEvent(1, "Process 1"),
                CreateThreadEvent(1, 10, "Shared"),
                CreateCompleteEvent(1, 10, "Op1", ts, /*dur=*/100.0),
                CreateCompleteEvent(1, 10, "Op2", ts + 10.0, /*dur=*/80.0),
            },
        .counter_events =
            {
                {.pid = 1,
                 .name = "Shared",
                 .timestamps = {ts, ts + 50.0},
                 .values = {1.0, 2.0}},
            },
    };
  };

  // Slice 1: default-collapsed sync flame "Shared" starts collapsed while
  // same-named counter "Shared" is expanded.
  data_provider_.ProcessTraceEvents(make_slice(100.0), timeline_);
  const Group* flame1 =
      FindGroupByName(timeline_.timeline_data().groups, "Shared",
                      /*is_async=*/false, Group::Type::kFlame);
  const Group* counter1 =
      FindGroupByName(timeline_.timeline_data().groups, "Shared",
                      /*is_async=*/false, Group::Type::kCounter);
  ASSERT_NE(flame1, nullptr);
  ASSERT_NE(counter1, nullptr);
  EXPECT_FALSE(flame1->expanded);
  EXPECT_TRUE(counter1->expanded);

  // Slice 2: reloading must NOT let counter "Shared" (`expanded = true`)
  // override collapsed sync flame "Shared".
  data_provider_.ProcessTraceEvents(make_slice(300.0), timeline_);
  const Group* flame2 =
      FindGroupByName(timeline_.timeline_data().groups, "Shared",
                      /*is_async=*/false, Group::Type::kFlame);
  const Group* counter2 =
      FindGroupByName(timeline_.timeline_data().groups, "Shared",
                      /*is_async=*/false, Group::Type::kCounter);
  ASSERT_NE(flame2, nullptr);
  ASSERT_NE(counter2, nullptr);
  EXPECT_FALSE(flame2->expanded);
  EXPECT_TRUE(counter2->expanded);
}

TEST_F(DataProviderTest,
       CollapsedTecStateBridgesRoundTripSingleMultiAndHonorsDefaultCollapsed) {
  auto make_single_tec0 = [&](Microseconds ts) {
    return ParsedTraceEvents{
        .flame_events =
            {
                CreateProcessEvent(1, "Process 1"),
                CreateThreadEvent(1, 10, "TEC 0"),
                CreateCompleteEvent(1, 10, "A", ts, /*dur=*/100.0),
                CreateCompleteEvent(1, 10, "B", ts + 10.0, /*dur=*/80.0),
            },
        .mpmd_pipeline_view = true,
    };
  };
  auto make_multi_tec = [&](Microseconds ts) {
    return ParsedTraceEvents{
        .flame_events =
            {
                CreateProcessEvent(1, "Process 1"),
                CreateThreadEvent(1, 10, "TEC 0"),
                CreateThreadEvent(1, 11, "TEC 1"),
                CreateCompleteEvent(1, 10, "A", ts, /*dur=*/100.0),
                CreateCompleteEvent(1, 10, "B", ts + 10.0, /*dur=*/80.0),
                CreateCompleteEvent(1, 11, "C", ts, /*dur=*/50.0),
            },
        .mpmd_pipeline_view = true,
    };
  };

  // 1. Round-trip single -> multi -> single with collapsed TEC 0.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(make_single_tec0(100.0), tl);
    {
      FlameChartTimelineData data = tl.timeline_data();
      for (Group& g : data.groups) {
        if (g.name == "TEC 0") g.expanded = false;
      }
      tl.SetTimelineData(std::move(data));
    }

    dp.ProcessTraceEvents(make_multi_tec(300.0), tl);
    const Group* tec_tracks =
        FindGroupByName(tl.timeline_data().groups, kTecTracksGroupName);
    const Group* tec0_sub = FindGroupByName(tl.timeline_data().groups, "TEC 0");
    ASSERT_NE(tec_tracks, nullptr);
    ASSERT_NE(tec0_sub, nullptr);
    EXPECT_FALSE(tec_tracks->expanded);
    EXPECT_EQ(tec0_sub->nesting_level, kSubTrackNestingLevel);
    EXPECT_FALSE(tec0_sub->expanded);

    // Return to single TEC 0 (via a fresh provider simulating filtered slice).
    DataProvider single_dp;
    single_dp.ProcessTraceEvents(make_single_tec0(500.0), tl);
    const Group* tec0_single =
        FindGroupByName(tl.timeline_data().groups, "TEC 0");
    ASSERT_NE(tec0_single, nullptr);
    EXPECT_EQ(tec0_single->nesting_level, kThreadNestingLevel);
    EXPECT_FALSE(tec0_single->expanded);
  }

  // 2. Round-trip multi -> single -> multi with collapsed TEC 0 sub-track.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.ProcessTraceEvents(make_multi_tec(100.0), tl);
    {
      FlameChartTimelineData data = tl.timeline_data();
      for (Group& g : data.groups) {
        if (g.name == kTecTracksGroupName) g.expanded = true;
        if (g.name == "TEC 0") g.expanded = false;
      }
      tl.SetTimelineData(std::move(data));
    }

    DataProvider single_dp;
    single_dp.ProcessTraceEvents(make_single_tec0(300.0), tl);
    const Group* tec0_single =
        FindGroupByName(tl.timeline_data().groups, "TEC 0");
    ASSERT_NE(tec0_single, nullptr);
    EXPECT_EQ(tec0_single->nesting_level, kThreadNestingLevel);
    EXPECT_FALSE(tec0_single->expanded);

    dp.ProcessTraceEvents(make_multi_tec(500.0), tl);
    const Group* tec_tracks =
        FindGroupByName(tl.timeline_data().groups, kTecTracksGroupName);
    const Group* tec0_sub = FindGroupByName(tl.timeline_data().groups, "TEC 0");
    ASSERT_NE(tec_tracks, nullptr);
    ASSERT_NE(tec0_sub, nullptr);
    EXPECT_FALSE(tec_tracks->expanded);
    EXPECT_FALSE(tec0_sub->expanded);
  }

  // 3. default_collapsed_track_names_ applies to multi-level TEC sub-tracks.
  {
    Timeline tl(palette_);
    DataProvider dp;
    dp.SetDefaultCollapsedTrackNames({"TEC 0"});
    dp.ProcessTraceEvents(make_multi_tec(100.0), tl);
    const Group* tec0_sub = FindGroupByName(tl.timeline_data().groups, "TEC 0");
    ASSERT_NE(tec0_sub, nullptr);
    EXPECT_EQ(tec0_sub->nesting_level, kSubTrackNestingLevel);
    EXPECT_FALSE(tec0_sub->expanded);
  }
}

TEST_F(DataProviderTest,
       TecTracksDoesNotAutoExpandWhenSecondStandaloneTecIsCollapsed) {
  // Single TEC 0 (expanded) -> Single TEC 1 (collapsed) -> Multi TEC must NOT
  // auto-expand "TEC Tracks" due to stale TEC 0.
  DataProvider slice1_provider;
  slice1_provider.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateCompleteEvent(1, 10, "A", 100.0, 100.0),
                  CreateCompleteEvent(1, 10, "B", 110.0, 80.0),
              },
      },
      timeline_);

  DataProvider slice2_provider;
  slice2_provider.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 11, "TEC 1"),
                  CreateCompleteEvent(1, 11, "C", 200.0, 100.0),
                  CreateCompleteEvent(1, 11, "D", 210.0, 80.0),
              },
      },
      timeline_);
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "TEC 1") group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }

  DataProvider slice3_provider;
  slice3_provider.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateThreadEvent(1, 11, "TEC 1"),
                  CreateCompleteEvent(1, 10, "E", 300.0, 50.0),
                  CreateCompleteEvent(1, 11, "F", 300.0, 50.0),
              },
      },
      timeline_);
  const Group* tec_tracks =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_FALSE(tec_tracks->expanded);
}

TEST_F(DataProviderTest,
       TecTracksDoesNotAutoExpandAfterCollapsedSingleTecAndIdleMpmdSlice) {
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateCompleteEvent(1, 10, "A", 100.0, 100.0),
                  CreateCompleteEvent(1, 10, "B", 110.0, 80.0),
              },
          .mpmd_pipeline_view = true,
      },
      timeline_);
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "TEC 0") group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }
  timeline_.set_is_incremental_loading(false);
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateProcessSortIndexEvent(
                      1, absl::StrCat(kMpmdUnrankedSortIndexBase + 1)),
                  CreateThreadEvent(1, 10, "TEC 0"),
              },
          .mpmd_pipeline_view = true,
      },
      timeline_);
  ASSERT_TRUE(timeline_.timeline_data().groups.empty());

  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateThreadEvent(1, 11, "TEC 1"),
                  CreateCompleteEvent(1, 10, "C", 300.0, 50.0),
                  CreateCompleteEvent(1, 11, "D", 300.0, 50.0),
              },
          .mpmd_pipeline_view = true,
      },
      timeline_);
  const Group* tec_tracks =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_FALSE(tec_tracks->expanded);
}

TEST_F(DataProviderTest,
       TecTracksDoesNotAutoExpandMidInitialIncrementalStream) {
  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateCompleteEvent(1, 10, "A", 100.0, 50.0),
              },
      },
      timeline_));
  ASSERT_NE(FindGroupByName(timeline_.timeline_data().groups, "TEC 0"),
            nullptr);

  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateThreadEvent(1, 11, "TEC 1"),
                  CreateCompleteEvent(1, 11, "B", 200.0, 50.0),
              },
      },
      timeline_));
  data_provider_.FinishIncrementalLoad();

  const Group* tec_tracks =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_FALSE(tec_tracks->expanded);
}

TEST_F(DataProviderTest,
       TecTracksDoesNotAutoExpandAfterCollapsingEmptyStandaloneTecTrack) {
  // Slice 1 & 2: Process 1 has an empty expanded standalone TEC 0, so
  // `SyncSingleTecExpandedStates` records an expanded standalone TEC entry
  // while the track remains `is_empty = true`.
  ParsedTraceEvents empty_tec0{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 10, "TEC 0"),
          },
  };
  data_provider_.ProcessTraceEvents(empty_tec0, timeline_);
  data_provider_.ProcessTraceEvents(empty_tec0, timeline_);
  const Group* tec0_before_collapse =
      FindGroupByName(timeline_.timeline_data().groups, "TEC 0");
  ASSERT_NE(tec0_before_collapse, nullptr);
  ASSERT_TRUE(tec0_before_collapse->is_empty);
  ASSERT_TRUE(tec0_before_collapse->expanded);

  // User collapses the empty standalone TEC 0 row before a multi-TEC reload.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "TEC 0") {
        group.expanded = false;
      }
    }
    timeline_.SetTimelineData(std::move(data));
  }
  const Group* tec0_collapsed =
      FindGroupByName(timeline_.timeline_data().groups, "TEC 0");
  ASSERT_NE(tec0_collapsed, nullptr);
  ASSERT_TRUE(tec0_collapsed->is_empty);
  ASSERT_FALSE(tec0_collapsed->expanded);

  // Slice 3: Process 1 transitions to multi-TEC. `SyncSingleTecExpandedStates`
  // must erase the stale expanded standalone record for the empty collapsed
  // TEC 0 row so `"TEC Tracks"` stays collapsed.
  data_provider_.ProcessTraceEvents(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "TEC 0"),
                  CreateThreadEvent(1, 11, "TEC 1"),
                  CreateCompleteEvent(1, 10, "C", 300.0, 50.0),
                  CreateCompleteEvent(1, 11, "D", 300.0, 50.0),
              },
      },
      timeline_);
  const Group* tec_tracks =
      FindGroupByName(timeline_.timeline_data().groups, kTecTracksGroupName);
  ASSERT_NE(tec_tracks, nullptr);
  EXPECT_FALSE(tec_tracks->expanded);
}

TEST_F(DataProviderTest,
       DuplicateNamedMpmdThreadsPruneUnobservedSiblingAndIsolateHeight) {
  // Slice 1: Process 1 has two distinct threads named "ThreadPool":
  // - tid=101 has 10 overlapping events (10 levels),
  // - tid=102 has 0 events (metadata-only never-active sibling in MPMD mode).
  ParsedTraceEvents slice1{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 101, "ThreadPool"),
              CreateThreadEvent(1, 102, "ThreadPool"),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp1", /*ts=*/100.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  for (int i = 0; i < 10; ++i) {
    slice1.flame_events.push_back(CreateCompleteEvent(
        1, 101, absl::StrCat("DeepOp", i), 100.0 + i, 100.0 - 2.0 * i));
  }
  data_provider_.ProcessTraceEvents(slice1, timeline_);

  std::vector<const Group*> pool_groups_s1;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "ThreadPool") pool_groups_s1.push_back(&group);
  }
  ASSERT_EQ(pool_groups_s1.size(), 1u);
  EXPECT_EQ(pool_groups_s1[0]->tid, 101u);
  EXPECT_EQ(pool_groups_s1[0]->level_count, 10);

  // Slice 2: Both tid=101 and tid=102 have 0 events. Only previously active
  // tid=101 must be retained (at height 10); never-active tid=102 must still
  // be pruned instead of inheriting tid=101's observed levels by name.
  ParsedTraceEvents slice2{
      .flame_events =
          {
              CreateProcessEvent(1, "Process 1"),
              CreateThreadEvent(1, 101, "ThreadPool"),
              CreateThreadEvent(1, 102, "ThreadPool"),
              CreateProcessEvent(2, "Process 2"),
              CreateThreadEvent(2, 20, "XLA Modules"),
              CreateCompleteEvent(2, 20, "ModOp2", /*ts=*/300.0, /*dur=*/50.0),
          },
      .mpmd_pipeline_view = true,
  };
  data_provider_.ProcessTraceEvents(slice2, timeline_);

  std::vector<const Group*> pool_groups_s2;
  for (const Group& group : timeline_.timeline_data().groups) {
    if (group.name == "ThreadPool") pool_groups_s2.push_back(&group);
  }
  ASSERT_EQ(pool_groups_s2.size(), 1u);
  EXPECT_EQ(pool_groups_s2[0]->tid, 101u);
  EXPECT_EQ(pool_groups_s2[0]->level_count, 10);
}

TEST_F(DataProviderTest,
       DirectReloadIsolatesSameNamedSyncAndAsyncExpandedStates) {
  auto make_shared_slice = [&](Microseconds ts) {
    return ParsedTraceEvents{
        .flame_events =
            {
                CreateProcessEvent(1, "Process 1"),
                CreateThreadEvent(1, 10, "Shared"),
                CreateCompleteEvent(1, 10, "Sync1", ts, 100.0),
                CreateCompleteEvent(1, 10, "Sync2", ts + 10.0, 80.0),
                CreateAsyncCompleteEvent(1, 99, "Shared", ts, 100.0),
                CreateAsyncCompleteEvent(1, 99, "Shared", ts + 10.0, 80.0),
            },
    };
  };
  data_provider_.ProcessTraceEvents(make_shared_slice(100.0), timeline_);
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "Shared") group.expanded = group.is_async;
    }
    timeline_.SetTimelineData(std::move(data));
  }
  data_provider_.ProcessTraceEvents(make_shared_slice(300.0), timeline_);
  const Group* sync_group = FindGroupByName(timeline_.timeline_data().groups,
                                            "Shared", /*is_async=*/false);
  const Group* async_group = FindGroupByName(timeline_.timeline_data().groups,
                                             "Shared", /*is_async=*/true);
  ASSERT_NE(sync_group, nullptr);
  ASSERT_NE(async_group, nullptr);
  EXPECT_FALSE(sync_group->expanded);
  EXPECT_TRUE(async_group->expanded);
}

TEST_F(DataProviderTest,
       MultiFlushStreamingAndRefetchIsolateSyncAsyncAndBridgeTecCollapses) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Flush 1 (not finishing).
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateProcessEvent(1, "Process 1"),
                  CreateThreadEvent(1, 10, "Shared"),
                  CreateCompleteEvent(1, 10, "S1", 100.0, 100.0),
                  CreateCompleteEvent(1, 10, "S2", 110.0, 80.0),
                  CreateAsyncCompleteEvent(1, 99, "Shared", 100.0, 100.0),
                  CreateAsyncCompleteEvent(1, 99, "Shared", 110.0, 80.0),
                  CreateThreadEvent(1, 20, "TEC 0"),
                  CreateCompleteEvent(1, 20, "T1", 100.0, 100.0),
                  CreateCompleteEvent(1, 20, "T2", 110.0, 80.0),
              },
      },
      timeline_));

  // User collapses sync "Shared" and single "TEC 0", keeping async "Shared"
  // expanded between Flush 1 and Flush 2.
  {
    FlameChartTimelineData data = timeline_.timeline_data();
    for (Group& group : data.groups) {
      if (group.name == "Shared" && !group.is_async) group.expanded = false;
      if (group.name == "TEC 0") group.expanded = false;
    }
    timeline_.SetTimelineData(std::move(data));
  }

  // Flush 2 (finishing initial stream, introducing TEC 1 -> multi-TEC).
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateThreadEvent(1, 21, "TEC 1"),
                  CreateCompleteEvent(1, 21, "T3", 200.0, 50.0),
              },
      },
      timeline_));
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& after_init = timeline_.timeline_data().groups;
  const Group* sync_shared =
      FindGroupByName(after_init, "Shared", /*is_async=*/false);
  const Group* async_shared =
      FindGroupByName(after_init, "Shared", /*is_async=*/true);
  const Group* tec_tracks = FindGroupByName(after_init, kTecTracksGroupName);
  const Group* tec0_sub =
      FindGroupByName(after_init, "TEC 0", /*is_async=*/false);
  ASSERT_NE(sync_shared, nullptr);
  ASSERT_NE(async_shared, nullptr);
  ASSERT_NE(tec_tracks, nullptr);
  ASSERT_NE(tec0_sub, nullptr);
  EXPECT_FALSE(sync_shared->expanded);
  EXPECT_TRUE(async_shared->expanded);
  EXPECT_FALSE(tec_tracks->expanded);
  EXPECT_EQ(tec0_sub->nesting_level, kSubTrackNestingLevel);
  EXPECT_FALSE(tec0_sub->expanded);

  // Refetch slice preserves all states.
  timeline_.SetVisibleRange({150.0, 250.0});
  data_provider_.BeginIncrementalLoad(timeline_);
  EXPECT_TRUE(data_provider_.last_load_was_refetch());
  data_provider_.MarkFinishingIncrementalLoad();
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{
          .flame_events =
              {
                  CreateCompleteEvent(1, 10, "S3", 160.0, 20.0),
                  CreateAsyncCompleteEvent(1, 99, "Shared", 160.0, 20.0),
                  CreateCompleteEvent(1, 20, "T4", 160.0, 20.0),
                  CreateCompleteEvent(1, 21, "T5", 160.0, 20.0),
              },
      },
      timeline_));
  data_provider_.FinishIncrementalLoad();

  const std::vector<Group>& after_refetch = timeline_.timeline_data().groups;
  const Group* refetch_sync_shared =
      FindGroupByName(after_refetch, "Shared", /*is_async=*/false);
  const Group* refetch_async_shared =
      FindGroupByName(after_refetch, "Shared", /*is_async=*/true);
  const Group* refetch_tec_tracks =
      FindGroupByName(after_refetch, kTecTracksGroupName);
  const Group* refetch_tec0 =
      FindGroupByName(after_refetch, "TEC 0", /*is_async=*/false);
  ASSERT_NE(refetch_sync_shared, nullptr);
  ASSERT_NE(refetch_async_shared, nullptr);
  ASSERT_NE(refetch_tec_tracks, nullptr);
  ASSERT_NE(refetch_tec0, nullptr);
  EXPECT_FALSE(refetch_sync_shared->expanded);
  EXPECT_TRUE(refetch_async_shared->expanded);
  EXPECT_FALSE(refetch_tec_tracks->expanded);
  EXPECT_FALSE(refetch_tec0->expanded);
}

TEST_F(DataProviderTest,
       ProcessTraceEventsIgnoresStaleFilteredRefetchWithoutClearingState) {
  ParsedTraceEvents overview_events;
  overview_events.full_timespan = {0.0, 100.0};
  overview_events.flame_events = {
      CreateProcessEvent(1, "Process 1"),
      CreateThreadEvent(1, 10, "Thread 10"),
      CreateCompleteEvent(1, 10, "overview_op", 1000.0, 100.0),
  };
  data_provider_.ProcessTraceEvents(overview_events, timeline_);
  timeline_.InitializeLastFetchRequestRange(timeline_.data_time_range());
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.set_is_incremental_loading(false);

  // Zoom in to start an in-flight refetch, then zoom back out to restore the
  // overview and latch the stale-refetch guard.
  timeline_.SetVisibleRange({1000.0, 2000.0});
  timeline_.MaybeRequestData();
  timeline_.SetVisibleRange({0.0, 100000.0});
  timeline_.MaybeRequestData();
  ASSERT_TRUE(timeline_.ShouldIgnoreStaleFilteredRefetch());

  // Establish active DataProvider incremental state before a stale filtered
  // ProcessTraceEvents() arrives.
  data_provider_.BeginIncrementalLoad(timeline_);
  ASSERT_TRUE(data_provider_.last_load_was_refetch());
  ASSERT_TRUE(data_provider_.HasPendingRefetchUpdate());

  ParsedTraceEvents stale_filtered;
  stale_filtered.visible_range_from_url = {1.0, 2.0};
  stale_filtered.full_timespan = {0.0, 100.0};
  stale_filtered.flame_events = {
      CreateCompleteEvent(1, 10, "stale_op", 1500.0, 50.0),
  };
  timeline_.set_is_incremental_loading(true);
  data_provider_.ProcessTraceEvents(stale_filtered, timeline_);

  EXPECT_FALSE(timeline_.is_incremental_loading());
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("overview_op"));
  EXPECT_TRUE(data_provider_.last_load_was_refetch());
  EXPECT_TRUE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

TEST_F(DataProviderTest,
       LegacyEventsCharacterizeUngroupedZeroAndNegativeGroupIds) {
  ParsedTraceEvents parsed_events;
  parsed_events.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "T1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "ungrouped_op",
       .ts = 10.0,
       .dur = 5.0,
       .group_id = 0,
       .has_group_id = false},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "zero_group_op",
       .ts = 20.0,
       .dur = 5.0,
       .group_id = 0,
       .has_group_id = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "negative_group_op",
       .ts = 30.0,
       .dur = 5.0,
       .group_id = -42,
       .has_group_id = true},
  };

  data_provider_.ProcessTraceEvents(parsed_events, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.entry_start_times.size(), 3u);

  const absl::flat_hash_map<std::string, std::string> args0 =
      data.GetEntryArgs(0);
  EXPECT_FALSE(args0.contains("group_id"));

  // Exercise incremental cached-track truncation and reconstruction of grouped
  // events via RestoreAndTruncateCachedTrackFrom.
  Timeline inc_timeline(palette_);
  DataProvider inc_provider;
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"),
      CreateMetadataEvent(std::string(kThreadName), 1, 101, "T1"),
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "later_grouped",
       .ts = 50.0,
       .dur = 10.0,
       .group_id = 77,
       .has_group_id = true},
  };
  ParsedTraceEvents batch2;
  batch2.flame_events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 101,
       .name = "earlier_grouped",
       .ts = 20.0,
       .dur = 10.0,
       .group_id = 11,
       .has_group_id = true},
  };
  inc_provider.BeginIncrementalLoad(inc_timeline);
  inc_provider.AppendTraceEventsIncremental(std::move(batch1), inc_timeline);
  inc_provider.AppendTraceEventsIncremental(std::move(batch2), inc_timeline);
  inc_provider.FinishIncrementalLoad();
  EXPECT_EQ(inc_timeline.timeline_data().sparse_entry_group_ids.Find(0), 11);
  EXPECT_EQ(inc_timeline.timeline_data().sparse_entry_group_ids.Find(1), 77);

  const absl::flat_hash_map<std::string, std::string> args1 =
      data.GetEntryArgs(1);
  ASSERT_TRUE(args1.contains("group_id"));
  EXPECT_EQ(args1.at("group_id"), "0");

  const absl::flat_hash_map<std::string, std::string> args2 =
      data.GetEntryArgs(2);
  ASSERT_TRUE(args2.contains("group_id"));
  EXPECT_EQ(args2.at("group_id"), "-42");
}

TEST_F(DataProviderTest,
       CompactionRemapsDeferredGroupIdRelocationsAcrossHighRunCount) {
  constexpr int kNumEvents = 300000;
  constexpr int kTrailingUngroupedCount = 24000;
  constexpr int kGroupedLimit = kNumEvents - kTrailingUngroupedCount;
  constexpr EventId kEventIdBase = 100;

  auto expected_group_id = [](int orig_idx) -> std::optional<int64_t> {
    if (orig_idx >= kGroupedLimit) {
      return std::nullopt;
    }
    const int group = orig_idx / 4;
    const int offset = orig_idx % 4;
    if (group % 4 == 0) {
      return offset == 2 ? std::optional<int64_t>(1000 + group) : std::nullopt;
    }
    if (group % 4 == 1) {
      if (offset == 0) return 900000 + group;
      if (offset == 2) return 2000 + group;
      return std::nullopt;
    }
    if (group % 4 == 2) {
      return offset == 0 ? std::optional<int64_t>(900000 + group)
                         : std::nullopt;
    }
    // group % 4 == 3: constant run across the burst to exercise coalescing.
    return 3000;
  };

  ParsedTraceEvents chunk;
  chunk.flame_events.reserve(kNumEvents + 2);
  chunk.flame_events.push_back(
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process A"));
  chunk.flame_events.push_back(
      CreateMetadataEvent(std::string(kThreadName), 1, 2, "T1"));
  for (int i = 0; i < kNumEvents; ++i) {
    const bool is_peak = (i % 4 == 2);
    TraceEvent ev =
        MakeSpan(Phase::kComplete, kEventIdBase + static_cast<EventId>(i), 1, 2,
                 is_peak ? "peak_op" : "base_op", i * 2.0, is_peak ? 1.5 : 1.0);
    if (const std::optional<int64_t> gid = expected_group_id(i);
        gid.has_value()) {
      ev.group_id = *gid;
      ev.has_group_id = true;
    }
    chunk.flame_events.push_back(std::move(ev));
  }

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(chunk), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_LT(data.total_events(), static_cast<size_t>(kNumEvents));
  ASSERT_LE(data.total_events(), 131072u);

  size_t relocated_before_first_run = 0;
  size_t relocated_into_gap = 0;
  size_t relocated_overwrote_distinct = 0;
  size_t relocated_cleared_stale = 0;
  size_t relocated_same_group_id = 0;
  size_t relocated_after_last_run = 0;

  for (size_t i = 0; i < data.total_events(); ++i) {
    ASSERT_GE(data.entry_event_ids[i], kEventIdBase);
    const int best_orig_idx =
        static_cast<int>(data.entry_event_ids[i] - kEventIdBase);
    const int kept_orig_idx =
        static_cast<int>(data.EntryStartUs(i) / 2.0 + 0.5);
    const std::optional<int64_t> expected_gid =
        expected_group_id(best_orig_idx);
    ASSERT_EQ(data.sparse_entry_group_ids.Find(i), expected_gid)
        << "Mismatch at compacted entry " << i
        << " (kept_orig=" << kept_orig_idx << ", best_orig=" << best_orig_idx
        << ")";

    if (kept_orig_idx != best_orig_idx) {
      const std::optional<int64_t> stale_gid = expected_group_id(kept_orig_idx);
      if (kept_orig_idx < 2 && expected_gid.has_value()) {
        ++relocated_before_first_run;
      } else if (kept_orig_idx >= kGroupedLimit) {
        ++relocated_after_last_run;
      } else if (!stale_gid.has_value() && expected_gid.has_value()) {
        ++relocated_into_gap;
      } else if (stale_gid.has_value() && !expected_gid.has_value()) {
        ++relocated_cleared_stale;
      } else if (stale_gid.has_value() && expected_gid.has_value()) {
        if (*stale_gid == *expected_gid) {
          ++relocated_same_group_id;
        } else {
          ++relocated_overwrote_distinct;
        }
      }
    }
  }

  EXPECT_GT(relocated_before_first_run, 0u);
  EXPECT_GT(relocated_into_gap, 1000u);
  EXPECT_GT(relocated_overwrote_distinct, 1000u);
  EXPECT_GT(relocated_cleared_stale, 1000u);
  EXPECT_GT(relocated_same_group_id, 1000u);
  EXPECT_GT(relocated_after_last_run, 100u);

  // Verify GroupIdRuns maintains canonical sorted, disjoint, coalesced runs.
  EXPECT_FALSE(data.sparse_entry_group_ids.empty());
  std::optional<GroupIdRuns::Run> prev_run;
  for (const GroupIdRuns::Run& run : data.sparse_entry_group_ids.runs()) {
    EXPECT_LT(run.begin, run.end);
    EXPECT_LE(run.end, data.total_events());
    if (prev_run.has_value()) {
      EXPECT_LE(prev_run->end, run.begin);
      if (prev_run->end == run.begin) {
        EXPECT_NE(prev_run->group_id, run.group_id);
      }
    }
    prev_run = run;
  }
}

TEST_F(DataProviderTest,
       OverlappingIncrementalBatchTruncatesAndReconstructsSparseColumns) {
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 1, std::string(kXlaModules)),
      CreateThreadEvent(1, 2, std::string(kXlaOps)),
      {.ph = Phase::kComplete,
       .event_id = 1,
       .pid = 1,
       .tid = 2,
       .name = "prefix_op",
       .ts = 10.0,
       .dur = 10.0,
       .flow_id = 111,
       .serial = 42,
       .group_id = 5,
       .has_flow_id = true,
       .has_serial = true,
       .has_group_id = true},
      {.ph = Phase::kComplete,
       .event_id = 2,
       .pid = 1,
       .tid = 2,
       .name = "suffix_op",
       .ts = 50.0,
       .dur = 50.0,
       .flow_id = 222,
       .serial = 99,
       .group_id = 8,
       .has_flow_id = true,
       .has_serial = true,
       .has_group_id = true},
  };

  // batch2 inserts an event at ts=30 (keeping prefix_op [10,20] intact with
  // split_idx=1 while truncating & repacking suffix_op [50,100]) and adds an
  // XLA Module span covering [0, 120] to exercise RefreshCachedTrackHloModules.
  ParsedTraceEvents batch2;
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 3, 1, 1, "jit_step(7)", 0.0, 120.0),
      {.ph = Phase::kComplete,
       .event_id = 4,
       .pid = 1,
       .tid = 2,
       .name = "middle_op",
       .ts = 30.0,
       .dur = 10.0,
       .serial = 0,
       .group_id = 0,
       .has_serial = true,
       .has_group_id = true},
  };

  ParsedTraceEvents combined;
  combined.flame_events.insert(combined.flame_events.end(),
                               batch1.flame_events.begin(),
                               batch1.flame_events.end());
  combined.flame_events.insert(combined.flame_events.end(),
                               batch2.flame_events.begin(),
                               batch2.flame_events.end());

  Timeline single_timeline(palette_);
  DataProvider single_provider;
  single_provider.ProcessTraceEvents(combined, single_timeline);

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  ExpectTimelineDataMatches(timeline_.timeline_data(),
                            single_timeline.timeline_data());
  EXPECT_EQ(timeline_.timeline_data().non_zero_uids_by_event_index,
            single_timeline.timeline_data().non_zero_uids_by_event_index);
  EXPECT_EQ(timeline_.timeline_data().flow_ids_by_event_index,
            single_timeline.timeline_data().flow_ids_by_event_index);
  EXPECT_EQ(timeline_.timeline_data().sparse_entry_group_ids,
            single_timeline.timeline_data().sparse_entry_group_ids);
}

TEST_F(DataProviderTest,
       ComputeUtilizationSourceCodeAndDeferredHloModuleBranches) {
  ParsedTraceEvents batch1;
  batch1.flame_events = {
      CreateProcessEvent(1, "host:0 /device:TPU:0"),
      CreateThreadEvent(1, 1, std::string(kXlaModules)),
      CreateThreadEvent(1, 2, std::string(kXlaOps)),
      CreateThreadEvent(1, 3, std::string(kComputeUtilization)),
      CreateThreadEvent(1, 4, "Source code"),
      // XLA Op with explicit hlo_module arg (must NOT be overwritten by
      // deferred XLA Modules in batch2).
      {.ph = Phase::kComplete,
       .event_id = 1,
       .pid = 1,
       .tid = 2,
       .name = "op_explicit_mod",
       .ts = 10.0,
       .dur = 10.0,
       .args = {{"hlo_module", "explicit_mod"}}},
      // Compute Utilization without Name arg (leaves hlo_op empty).
      {.ph = Phase::kComplete,
       .event_id = 2,
       .pid = 1,
       .tid = 3,
       .name = "util_no_name",
       .ts = 10.0,
       .dur = 10.0},
      // Source code with explicit hlo_op arg (preserves explicit hlo_op).
      {.ph = Phase::kComplete,
       .event_id = 3,
       .pid = 1,
       .tid = 4,
       .name = "src_line",
       .ts = 10.0,
       .dur = 10.0,
       .args = {{"hlo_op", "explicit_src_op"}}},
  };
  ParsedTraceEvents batch2;
  batch2.flame_events = {
      MakeSpan(Phase::kComplete, 4, 1, 1, "late_module(9)", 0.0, 100.0),
  };

  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool found_explicit_mod = false;
  bool found_util = false;
  bool found_src = false;
  for (size_t i = 0; i < data.entry_name_indices.size(); ++i) {
    const absl::string_view name = timeline_.GetEventName(static_cast<int>(i));
    if (name == "op_explicit_mod") {
      found_explicit_mod = true;
      EXPECT_EQ(data.GetEntryHloModule(i), "explicit_mod");
    } else if (name == "util_no_name") {
      found_util = true;
      EXPECT_EQ(data.GetEntryHloOp(i), "");
    } else if (name == "src_line") {
      found_src = true;
      EXPECT_EQ(data.GetEntryHloOp(i), "explicit_src_op");
    }
  }
  EXPECT_TRUE(found_explicit_mod);
  EXPECT_TRUE(found_util);
  EXPECT_TRUE(found_src);
}

TEST_F(DataProviderTest,
       RemapGroupIdRunsAfterCompactionMatchesReferenceOracle) {
  auto build_old_to_new = [](absl::Span<const uint8_t> keep, size_t& new_n) {
    std::vector<int32_t> old_to_new(keep.size());
    size_t out_idx = 0;
    for (size_t i = 0; i < keep.size(); ++i) {
      if (keep[i] != 0) {
        old_to_new[i] = static_cast<int32_t>(out_idx++);
      } else {
        old_to_new[i] = ~static_cast<int32_t>(out_idx);
      }
    }
    new_n = out_idx;
    return old_to_new;
  };
  auto reference_remap =
      [](const GroupIdRuns& existing, absl::Span<const int32_t> old_to_new,
         absl::Span<const internal::GroupIdRelocationForTesting> relocations) {
        absl::flat_hash_map<size_t, size_t> reloc_map;
        for (const internal::GroupIdRelocationForTesting& r : relocations) {
          reloc_map.try_emplace(r.kept_idx, r.source_idx);
        }
        GroupIdRuns expected;
        for (size_t old_i = 0; old_i < old_to_new.size(); ++old_i) {
          if (old_to_new[old_i] < 0) continue;
          const auto it = reloc_map.find(old_i);
          const size_t src = (it != reloc_map.end()) ? it->second : old_i;
          if (const std::optional<int64_t> gid = existing.Find(src);
              gid.has_value()) {
            expected.Append(static_cast<size_t>(old_to_new[old_i]), *gid);
          }
        }
        return expected;
      };

  // 1. Empty runs stay empty even with relocations.
  {
    GroupIdRuns empty_runs;
    const std::vector<uint8_t> keep = {1, 0, 1, 1};
    size_t new_n = 0;
    const std::vector<int32_t> old_to_new = build_old_to_new(keep, new_n);
    const std::vector<internal::GroupIdRelocationForTesting> relocs = {
        {.kept_idx = 0, .source_idx = 1},
        {.kept_idx = 2, .source_idx = 3},
    };
    const GroupIdRuns actual =
        internal::RemapGroupIdRunsAfterCompactionForTesting(
            empty_runs, old_to_new, new_n, relocs);
    EXPECT_TRUE(actual.empty());
  }

  // 2. Contiguous runs with drops, same-run relocations, cross-run relocations,
  // gap-to-run, run-to-gap, dropped relocations, coalescing, and run >= n.
  {
    GroupIdRuns runs;
    runs.AppendRange(2, 8, 10);
    runs.AppendRange(10, 16, 20);
    runs.AppendRange(18, 22, 10);
    runs.AppendRange(24, 30, 99);  // Beyond n = 22.
    const std::vector<uint8_t> keep = {
        1, 0,              // gap [0, 2)
        1, 0, 1, 1, 0, 1,  // run [2, 8)
        0, 1,              // gap [8, 10)
        1, 0, 1, 0, 1, 1,  // run [10, 16)
        0, 0,              // gap [16, 18) -> completely dropped!
        1, 1, 0, 1,        // run [18, 22)
    };
    size_t new_n = 0;
    const std::vector<int32_t> old_to_new = build_old_to_new(keep, new_n);
    const std::vector<internal::GroupIdRelocationForTesting> relocs = {
        {.kept_idx = 0, .source_idx = 4},    // before first run <- run 0
        {.kept_idx = 2, .source_idx = 6},    // same-run fast path
        {.kept_idx = 4, .source_idx = 1},    // run 0 <- gap (clears group_id)
        {.kept_idx = 5, .source_idx = 12},   // cross-run (10 -> 20)
        {.kept_idx = 6, .source_idx = 12},   // dropped kept_idx (ignored)
        {.kept_idx = 9, .source_idx = 19},   // gap <- run 2 (group_id 10)
        {.kept_idx = 10, .source_idx = 14},  // same-run fast path in run 1
        {.kept_idx = 15, .source_idx = 18},  // cross-run coalescing with run 2
        {.kept_idx = 18, .source_idx = 20},  // same-run fast path in run 2
    };
    const GroupIdRuns actual =
        internal::RemapGroupIdRunsAfterCompactionForTesting(runs, old_to_new,
                                                            new_n, relocs);
    const GroupIdRuns expected = reference_remap(runs, old_to_new, relocs);
    EXPECT_EQ(actual, expected);
  }

  // 3. Alternating high-run-count track (R = 1,250 runs across 5,000 entries)
  // exercising same-run fast paths, cross-run relocations, gaps, & coalescing.
  {
    constexpr size_t kNumRuns = 1250;
    constexpr size_t kNumEntries = kNumRuns * 4;
    GroupIdRuns runs;
    for (size_t r = 0; r < kNumRuns; ++r) {
      if (r % 5 == 0) {
        // Leave [4*r, 4*r + 2) as a gap and [4*r + 2, 4*r + 4) as a run.
        runs.AppendRange(4 * r + 2, 4 * r + 4, static_cast<int64_t>(r));
      } else if (r % 5 == 4) {
        // Constant group_id = 777 across consecutive blocks to test coalescing.
        runs.AppendRange(4 * r, 4 * r + 4, 777);
      } else {
        runs.AppendRange(4 * r, 4 * r + 3, static_cast<int64_t>(r));
      }
    }
    std::vector<uint8_t> keep(kNumEntries, 0);
    std::vector<internal::GroupIdRelocationForTesting> relocs;
    for (size_t i = 0; i < kNumEntries; ++i) {
      if (i % 4 == 0 || i % 7 == 0) {
        keep[i] = 1;
      }
      if (i % 4 == 0 && i + 2 < kNumEntries) {
        relocs.push_back({.kept_idx = static_cast<uint32_t>(i),
                          .source_idx = static_cast<uint32_t>(i + (i % 3))});
      }
    }
    size_t new_n = 0;
    const std::vector<int32_t> old_to_new = build_old_to_new(keep, new_n);
    const GroupIdRuns actual =
        internal::RemapGroupIdRunsAfterCompactionForTesting(runs, old_to_new,
                                                            new_n, relocs);
    const GroupIdRuns expected = reference_remap(runs, old_to_new, relocs);
    ASSERT_GT(runs.runs().size(), 1000u);
    EXPECT_EQ(actual, expected);
  }
}

TEST_F(DataProviderTest,
       RestoreCachedTrackPreservesGroupIdsAndUidsAcrossHighRunCount) {
  constexpr int kInitialEvents = 2400;
  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process 1"));
  batch1.flame_events.push_back(
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread 1"));
  for (int i = 0; i < kInitialEvents; ++i) {
    TraceEvent ev = MakeSpan(Phase::kComplete, static_cast<EventId>(i + 1), 1,
                             1, absl::StrCat("op_", i % 8), i * 10.0, 5.0);
    // Create 1,000+ distinct group_id runs with periodic gaps.
    const int block = i / 2;
    if (block % 6 != 0) {
      ev.group_id = 100 + block;
      ev.has_group_id = true;
    }
    if (i % 3 == 0) {
      ev.serial = static_cast<uint64_t>(5000 + i);
      ev.has_serial = true;
    }
    batch1.flame_events.push_back(std::move(ev));
  }

  // Out-of-order second batch starts at ts = 6000.0 (entry 600), forcing
  // RestoreAndTruncateCachedTrackFrom over 1,800 suffix entries spanning >900
  // distinct group_id runs and 600 sparse UIDs.
  ParsedTraceEvents batch2;
  TraceEvent inserted =
      MakeSpan(Phase::kComplete, static_cast<EventId>(kInitialEvents + 10), 1,
               1, "out_of_order_op", 6002.0, 2.0);
  inserted.group_id = 99999;
  inserted.has_group_id = true;
  inserted.serial = 424242;
  inserted.has_serial = true;
  batch2.flame_events.push_back(inserted);

  // Build single-batch reference oracle.
  ParsedTraceEvents combined = batch1;
  combined.flame_events.push_back(inserted);
  Timeline ref_timeline(palette_);
  DataProvider ref_provider;
  ref_provider.ProcessTraceEvents(combined, ref_timeline);

  // Run incremental load triggering suffix restore and repack.
  data_provider_.BeginIncrementalLoad(timeline_);
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& actual = timeline_.timeline_data();
  const FlameChartTimelineData& expected = ref_timeline.timeline_data();
  ASSERT_EQ(actual.total_events(), expected.total_events());
  ASSERT_GT(actual.sparse_entry_group_ids.runs().size(), 900u);
  EXPECT_EQ(actual.sparse_entry_group_ids, expected.sparse_entry_group_ids);
  EXPECT_EQ(actual.non_zero_uids_by_event_index,
            expected.non_zero_uids_by_event_index);
  EXPECT_EQ(GetEntryNames(actual), GetEntryNames(expected));
  EXPECT_EQ(actual.entry_start_times, expected.entry_start_times);
  EXPECT_EQ(actual.entry_total_times, expected.entry_total_times);
}

TEST_F(DataProviderTest,
       LegacyTraceEventIngestionLeavesEntryNamesEmptyAndResolvesInternedNames) {
  ParsedTraceEvents parsed;
  parsed.flame_events.push_back(
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "Process 1"));
  parsed.flame_events.push_back(
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "Thread 1"));
  parsed.flame_events.push_back(
      MakeSpan(Phase::kComplete, 1, 1, 1, "alpha_long_op_name", 10.0, 5.0));
  parsed.flame_events.push_back(
      MakeSpan(Phase::kComplete, 2, 1, 1, "beta_long_op_name", 20.0, 5.0));

  // Direct legacy ProcessTraceEvents path.
  data_provider_.ProcessTraceEvents(parsed, timeline_);
  EXPECT_TRUE(timeline_.timeline_data().entry_names.empty());
  EXPECT_EQ(timeline_.timeline_data().entry_names.capacity(), 0u);
  EXPECT_THAT(GetEntryNames(timeline_.timeline_data()),
              ElementsAre("alpha_long_op_name", "beta_long_op_name"));
  EXPECT_EQ(timeline_.GetEventName(0), "alpha_long_op_name");
  EXPECT_EQ(timeline_.GetEventName(1), "beta_long_op_name");

  // Incremental cached thread track path.
  Timeline inc_timeline(palette_);
  DataProvider inc_provider;
  inc_provider.BeginIncrementalLoad(inc_timeline);
  inc_provider.AppendTraceEventsIncremental(parsed, inc_timeline);
  inc_provider.FinishIncrementalLoad();
  EXPECT_TRUE(inc_timeline.timeline_data().entry_names.empty());
  EXPECT_EQ(inc_timeline.timeline_data().entry_names.capacity(), 0u);
  EXPECT_THAT(GetEntryNames(inc_timeline.timeline_data()),
              ElementsAre("alpha_long_op_name", "beta_long_op_name"));
  EXPECT_EQ(inc_timeline.GetEventName(0), "alpha_long_op_name");
  EXPECT_EQ(inc_timeline.GetEventName(1), "beta_long_op_name");
}

TEST_F(DataProviderTest, EmptyPaletteCompactionFlagsAndProcessMappingsEdges) {
  // 1. Empty ColorPalette hits the GetFlowColorForCategory fallback.
  ColorPalette::Preset empty_flow_preset = ColorPalette::Preset::Default();
  empty_flow_preset.flow_colors.clear();
  ColorPalette empty_palette(empty_flow_preset);
  Timeline empty_tl(empty_palette);
  DataProvider dp;
  ParsedTraceEvents parsed;
  parsed.flame_events.push_back(CreateProcessEvent(1, "host0 /device"));
  parsed.flame_events.push_back(CreateProcessEvent(2, kAsyncXlaOps));
  parsed.flame_events.push_back(
      CreateProcessEvent(3, kDataMotionLayersUtilization));
  parsed.flame_events.push_back(CreateProcessEvent(4, "Async Workers"));
  parsed.flame_events.push_back(CreateProcessEvent(5, "/device:TPU:0"));
  parsed.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
  TraceEvent f1 = MakeSpan(Phase::kComplete, 1, 1, 1, "op1", 10.0, 5.0);
  f1.flow_id = 42;
  f1.has_flow_id = true;
  f1.category = tsl::profiler::ContextType::kGpuLaunch;
  TraceEvent f2 = MakeSpan(Phase::kComplete, 2, 1, 1, "op2", 20.0, 5.0);
  f2.flow_id = 42;
  f2.has_flow_id = true;
  f2.category = tsl::profiler::ContextType::kGpuLaunch;
  // Unsorted input exercises SortEvents reorder branch.
  parsed.flame_events.push_back(f2);
  parsed.flame_events.push_back(f1);
  dp.ProcessTraceEvents(parsed, empty_tl);
  ASSERT_EQ(empty_tl.timeline_data().flow_lines.size(), 1u);
  EXPECT_EQ(empty_tl.timeline_data().flow_lines[0].color, kPurple80);
  EXPECT_THAT(dp.GetProcessMappings(), UnorderedElementsAre(Pair(1, "host0")));
  // Unsorted input directly to PopulateThreadTrackEvents exercises its sort.
  FlameChartTimelineData unsorted_data;
  internal::AppendThreadTrackForTesting({&f2, &f1}, "T1", /*start_level=*/0,
                                        internal::TrackCacheMode::kDirect, {},
                                        unsorted_data);
  ASSERT_EQ(unsorted_data.total_events(), 2u);
  EXPECT_DOUBLE_EQ(unsorted_data.EntryStartUs(0), 10.0);

  // 2. SetCompactionFlagsForLoad matrix.
  for (const bool is_initial : {false, true}) {
    for (const bool inc : {false, true}) {
      for (const bool ff : {false, true}) {
        for (const bool has_url : {false, true}) {
          Timeline tl(palette_);
          tl.set_incremental_fetch_enabled(inc);
          tl.set_full_fidelity_mode(ff);
          SetCompactionFlagsForLoad(
              {.is_initial_load = is_initial, .has_url_range = has_url}, tl);
          const bool expect_overview = is_initial && !has_url && inc && !ff;
          EXPECT_EQ(tl.is_compacted(), expect_overview);
          EXPECT_EQ(tl.window_at_full_resolution(), !expect_overview);
          EXPECT_EQ(tl.full_trace_loaded(), (!inc || ff) && !has_url);
        }
      }
    }
  }
}

TEST_F(DataProviderTest,
       CompactionRemapsSparseUidsDropsSparseMapAndCompactsAsyncTracks) {
  // Per-track sync compaction with sparse UIDs + relocations + dropped
  // sparse_entry_args (surviving == 0) + out-of-order suffix reconstruction,
  // plus per-track async compaction and global sync+async compaction.
  Timeline tl(palette_);
  tl.set_incremental_fetch_enabled(true);
  DataProvider dp;
  dp.BeginIncrementalLoad(tl);

  constexpr int kPerTrack = 263000;
  ParsedTraceEvents batch1;
  batch1.flame_events.reserve(kPerTrack + 4);
  batch1.flame_events.push_back(
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "P1"));
  batch1.flame_events.push_back(
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "T1"));
  for (int i = 0; i < kPerTrack; ++i) {
    // Vary duration within each sub-bucket so CoalesceBurstInSubBucket keeps
    // a later entry and emits GroupIdRelocation entries targeting both UID and
    // non-UID indices.
    const double dur = (i % 16 == 3) ? 0.9 : 0.01;
    TraceEvent ev = MakeSpan(Phase::kComplete, static_cast<EventId>(i + 1), 1,
                             1, absl::StrCat("op_", i % 4), i * 1.0, dur);
    // Stop assigning UIDs after i=100000 to exercise trailing relocations.
    if (i < 100000 && i % 2 == 0) {
      ev.serial = static_cast<uint64_t>(10000 + i);
      ev.has_serial = true;
    }
    // Event i=4 (dur=0.01 right after i=3 dur=0.9 in the same sub-bucket) is
    // dropped during compaction, exercising surviving==0 sparse map swap.
    if (i == 4) {
      ev.args["only_dropped"] = "val";
    }
    batch1.flame_events.push_back(std::move(ev));
  }
  dp.AppendTraceEventsIncremental(std::move(batch1), tl,
                                  TimelineFlushMode::kDeferFlush);
  EXPECT_TRUE(dp.was_compacted());

  // Out-of-order batch triggers ReconstructCachedTraceEvent advancing
  // uid_cursor past earlier UIDs.
  ParsedTraceEvents batch_ooo;
  TraceEvent ooo = MakeSpan(Phase::kComplete, 999999, 1, 1, "ooo", 5000.5, 0.2);
  ooo.serial = 777777;
  ooo.has_serial = true;
  batch_ooo.flame_events.push_back(std::move(ooo));
  dp.AppendTraceEventsIncremental(std::move(batch_ooo), tl,
                                  TimelineFlushMode::kDeferFlush);

  // Per-track async compaction (> 262,144 async events).
  ParsedTraceEvents batch_async;
  batch_async.flame_events.reserve(kPerTrack);
  for (int i = 0; i < kPerTrack; ++i) {
    TraceEvent ev = MakeSpan(Phase::kComplete, static_cast<EventId>(i + 1), 1,
                             2, "AsyncBig", i * 1.0, 0.4);
    ev.is_async = true;
    batch_async.flame_events.push_back(std::move(ev));
  }
  dp.AppendTraceEventsIncremental(std::move(batch_async), tl,
                                  TimelineFlushMode::kDeferFlush);

  // Trigger global water-filling compaction across BOTH sync & async tracks
  // (> 600,000 total cached events across 2 sync + 2 async tracks).
  ParsedTraceEvents batch_global;
  batch_global.flame_events.reserve(440000);
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < 220000; ++i) {
      TraceEvent ev =
          MakeSpan(Phase::kComplete, static_cast<EventId>(i + 1), 2 + t, 1,
                   t == 0 ? "SyncG" : "AsyncG", i * 1.0, 0.4);
      ev.is_async = (t == 1);
      batch_global.flame_events.push_back(std::move(ev));
    }
  }
  dp.MarkFinishingIncrementalLoad();
  dp.AppendTraceEventsIncremental(std::move(batch_global), tl);
  dp.FinishIncrementalLoad();
  EXPECT_TRUE(dp.was_compacted());
  const FlameChartTimelineData& final_data = tl.timeline_data();
  EXPECT_TRUE(final_data.sparse_entry_args.empty());
  EXPECT_FALSE(final_data.non_zero_uids_by_event_index.empty());
  EXPECT_LT(final_data.total_events(), 700000u);
  size_t async_big_count = 0;
  for (size_t i = 0; i < final_data.total_events(); ++i) {
    if (final_data.GetEntryName(i) == "AsyncBig") {
      ++async_big_count;
    } else if (final_data.GetEntryName(i) == "ooo") {
      EXPECT_EQ(final_data.non_zero_uids_by_event_index.Find(i), 777777u);
    }
  }
  EXPECT_GT(async_big_count, 0u);
  EXPECT_LT(async_big_count, static_cast<size_t>(kPerTrack));
  for (const uint32_t uid : final_data.non_zero_uids_by_event_index.uids()) {
    EXPECT_TRUE(uid == 777777u ||
                (uid >= 10000u && uid < 110000u && uid % 2 == 0));
  }
}

TEST_F(DataProviderTest,
       IncrementalFlowPhasesCapTimeRangeAndExpandedStateEdges) {
  Timeline tl(palette_);
  DataProvider dp;
  dp.BeginIncrementalLoad(tl);

  // 1. All flow-eligible flame phases + unknown phase + flow_events without
  // flow_id + SortFlowEvents (pid, tid) tie-break + 16,385 flows hitting cap.
  ParsedTraceEvents b1;
  b1.full_timespan = std::make_pair(0.0, 2000.0);  // 2,000,000 us >= 1e6.
  b1.flame_events.push_back(
      CreateMetadataEvent(std::string(kProcessName), 1, 0, "P1"));
  b1.flame_events.push_back(
      CreateMetadataEvent(std::string(kThreadName), 1, 1, "T1"));
  const std::vector<Phase> phases = {
      Phase::kDurationBegin, Phase::kDurationEnd,
      Phase::kInstant,       Phase::kInstantDeprecated,
      Phase::kFlowStart,     Phase::kFlowEnd,
      Phase::kUnknown};
  for (size_t i = 0; i < phases.size(); ++i) {
    TraceEvent ev = MakeSpan(phases[i], i + 1, 1, 1, "ph_op", 100.0 + i, 5.0);
    ev.flow_id = 500;
    ev.has_flow_id = true;
    b1.flame_events.push_back(std::move(ev));
  }
  // Same ts & phase, different (pid, tid) -> SortFlowEvents tie-break.
  for (ProcessId pid : {2, 1}) {
    TraceEvent fe = MakeSpan(Phase::kFlowStart, 0, pid, 1, "", 50.0, 0.0);
    fe.flow_id = 700;
    fe.has_flow_id = true;
    b1.flow_events.push_back(std::move(fe));
  }
  // Flow event without flow_id -> early return in ingest_single_flow.
  b1.flow_events.push_back(MakeSpan(Phase::kFlowStart, 0, 1, 1, "", 60.0, 0.0));
  // Exceed kMaxIncrementalFlowEvents (16384) to hit cap branch.
  b1.flow_events.reserve(16400);
  for (uint64_t f = 1000; f < 1000 + 16390; ++f) {
    TraceEvent fe = MakeSpan(Phase::kFlowStart, 0, 1, 1, "", 10.0, 0.0);
    fe.flow_id = f;
    fe.has_flow_id = true;
    b1.flow_events.push_back(std::move(fe));
  }
  dp.AppendTraceEventsIncremental(std::move(b1), tl);
  ASSERT_FALSE(tl.timeline_data().groups.empty());

  // 2. Toggle expanded state before next flush -> FlushTimeline records change.
  const bool prev_exp = tl.timeline_data().groups[0].expanded;
  {
    FlameChartTimelineData mutated = tl.timeline_data();
    mutated.groups[0].expanded = !prev_exp;
    tl.SetTimelineData(std::move(mutated));
  }
  ASSERT_NE(tl.timeline_data().groups[0].expanded, prev_exp);

  // 3. UpdateTimeRanges with old_dur >= 1e6: first <= 1.15x (no rescale),
  // then > 1.15x (rescales).
  ParsedTraceEvents b2;
  b2.full_timespan = std::make_pair(0.0, 2100.0);  // 1.05x <= 1.15x.
  b2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 9001, 1, 1, "op_small_ext", 2050000.0, 10.0));
  dp.AppendTraceEventsIncremental(std::move(b2), tl);
  EXPECT_DOUBLE_EQ(tl.visible_range().end(), 2000000.0);

  ParsedTraceEvents b3;
  b3.full_timespan = std::make_pair(0.0, 3000.0);  // 1.5x > 1.15x.
  b3.flame_events.push_back(
      MakeSpan(Phase::kComplete, 9002, 1, 1, "op_big_ext", 2900000.0, 10.0));
  dp.MarkFinishingIncrementalLoad();
  dp.AppendTraceEventsIncremental(std::move(b3), tl);
  dp.FinishIncrementalLoad();
  EXPECT_DOUBLE_EQ(tl.visible_range().end(), 3000000.0);
  EXPECT_EQ(tl.timeline_data().groups[0].expanded, !prev_exp);
}

TEST_F(DataProviderTest,
       IncrementalAsyncSourceCodeRefreshesHloModuleAndOpFromLaterBatches) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Batch 1: Async "Source code" on PID 1 and an unrelated async track on PID 2
  // plus a sync track on PID 2 arrive before XLA Modules and XLA Ops on PID 1.
  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch1.flame_events.push_back(CreateProcessEvent(2, "TPU:1"));
  batch1.flame_events.push_back(CreateThreadEvent(2, 20, "OtherSync"));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 20, "other_op", 120.0, 30.0));
  for (const ProcessId pid : {ProcessId{1}, ProcessId{2}}) {
    TraceEvent async_src =
        MakeSpan(Phase::kComplete, 0, pid, 0, "Source code", 120.0, 30.0);
    async_src.is_async = true;
    batch1.flame_events.push_back(std::move(async_src));
  }
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);

  // Batch 2: XLA Modules and XLA Ops arrive on PID 1 only.
  ParsedTraceEvents batch2;
  batch2.flame_events.push_back(CreateThreadEvent(1, 10, kXlaModules));
  batch2.flame_events.push_back(CreateThreadEvent(1, 11, kXlaOps));
  batch2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 10, "mod_async(7)", 100.0, 100.0));
  batch2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 11, "op_async_fusion", 110.0, 60.0));
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool found_pid1_async = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    if (data.GetEntryName(i) == "Source code" &&
        data.GetEntryHloModule(i) == "mod_async(7)") {
      found_pid1_async = true;
      const absl::flat_hash_map<std::string, std::string> args =
          data.GetEntryArgs(i);
      EXPECT_EQ(args.at(std::string(kHloModule)), "mod_async(7)");
      EXPECT_EQ(args.at(std::string(kHloOp)), "op_async_fusion");
    }
  }
  EXPECT_TRUE(found_pid1_async);
}

TEST_F(DataProviderTest, IncrementalAndNonIncrementalBranchCoverageEdges) {
  // 1. RemapGroupIdRunsAfterCompactionForTesting: OOB kept_idx >= n and
  // duplicate kept_idx < seg_begin inside a run.
  {
    GroupIdRuns runs;
    runs.AppendRange(0, 4, 10);
    const std::vector<int32_t> old_to_new = {0, 1, 2, 3};
    const std::vector<internal::GroupIdRelocationForTesting> relocs = {
        {.kept_idx = 1, .source_idx = 99},  // cross-run -> advances seg_begin=2
        {.kept_idx = 1, .source_idx = 2},   // kept_idx (1) < seg_begin (2)
        {.kept_idx = 99, .source_idx = 0},  // kept_idx >= n
    };
    const GroupIdRuns remapped =
        internal::RemapGroupIdRunsAfterCompactionForTesting(runs, old_to_new, 4,
                                                            relocs);
    EXPECT_EQ(remapped.Find(0), 10);
    EXPECT_EQ(remapped.Find(1), std::nullopt);
    EXPECT_EQ(remapped.Find(2), 10);
    EXPECT_EQ(remapped.Find(3), 10);
  }

  // 2. RemapSparseUidColumnAfterCompaction: compact a track whose events all
  // carry non-zero serials and verify unmerged spans retain their UIDs while
  // coalesced burst envelopes drop both HasSerial and UIDs.
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents batch;
    constexpr int kCount = 270000;
    batch.flame_events.reserve(kCount + 2);
    batch.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
    batch.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
    for (int i = 0; i < kCount; ++i) {
      TraceEvent ev =
          MakeSpan(Phase::kComplete, i + 1, 1, 1, "uid_op",
                   static_cast<double>(i) * 2.0, (i % 10 == 5) ? 1.5 : 0.5);
      ev.has_serial = true;
      ev.serial = static_cast<uint32_t>(i + 100);
      batch.flame_events.push_back(std::move(ev));
    }
    dp.MarkFinishingIncrementalLoad();
    dp.AppendTraceEventsIncremental(std::move(batch), tl);
    dp.FinishIncrementalLoad();
    EXPECT_TRUE(dp.was_compacted());
    const FlameChartTimelineData& compacted_data = tl.timeline_data();
    EXPECT_FALSE(compacted_data.non_zero_uids_by_event_index.empty());
    EXPECT_LT(compacted_data.non_zero_uids_by_event_index.size(),
              compacted_data.total_events());
    size_t coalesced_count = 0;
    size_t unmerged_count = 0;
    for (size_t i = 0; i < compacted_data.total_events(); ++i) {
      if (compacted_data.EntryTotalUs(i) > 1.5) {
        ++coalesced_count;
        EXPECT_FALSE(compacted_data.HasSerial(i));
        EXPECT_EQ(compacted_data.non_zero_uids_by_event_index.Find(i),
                  std::nullopt);
      } else {
        ++unmerged_count;
        const uint32_t expected_uid =
            static_cast<uint32_t>(compacted_data.entry_event_ids[i] - 1 + 100);
        EXPECT_TRUE(compacted_data.HasSerial(i));
        EXPECT_EQ(compacted_data.non_zero_uids_by_event_index.Find(i),
                  expected_uid);
      }
    }
    EXPECT_GT(coalesced_count, 0u);
    EXPECT_GT(unmerged_count, 0u);
  }

  // 3. IngestFlowAndCounterEvents: async flow, synthetic open-span tid flow,
  // and duplicate existing flow_id after kMaxIncrementalFlowEvents (16384).
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b;
    b.flow_events.reserve(16395);
    b.flame_events.push_back(CreateProcessEvent(1, "P1"));
    b.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
    b.flame_events.push_back(
        MakeSpan(Phase::kComplete, 1, 1, 1, "op", 10.0, 5.0));
    TraceEvent async_flow =
        MakeSpan(Phase::kFlowStart, 0, 1, 1, "A", 10.0, 0.0);
    async_flow.is_async = true;
    async_flow.flow_id = 1;
    async_flow.has_flow_id = true;
    b.flow_events.push_back(std::move(async_flow));
    constexpr ThreadId kTestSyntheticOpenSpanTidBit = 0x8000000000000000ULL;
    TraceEvent synth_flow =
        MakeSpan(Phase::kFlowStart, 0, 1, kTestSyntheticOpenSpanTidBit | 1, "",
                 11.0, 0.0);
    synth_flow.flow_id = 2;
    synth_flow.has_flow_id = true;
    b.flow_events.push_back(std::move(synth_flow));
    for (uint64_t f = 100; f < 100 + 16386; ++f) {
      TraceEvent fe = MakeSpan(Phase::kFlowStart, 0, 1, 1, "", 12.0, 0.0);
      fe.flow_id = f;
      fe.has_flow_id = true;
      b.flow_events.push_back(std::move(fe));
    }
    // Existing flow_id (100) added after cap is reached -> still ingested.
    TraceEvent dup_existing = MakeSpan(Phase::kFlowEnd, 0, 1, 1, "", 15.0, 0.0);
    dup_existing.flow_id = 100;
    dup_existing.has_flow_id = true;
    b.flow_events.push_back(std::move(dup_existing));
    dp.MarkFinishingIncrementalLoad();
    dp.AppendTraceEventsIncremental(std::move(b), tl);
    dp.FinishIncrementalLoad();
    EXPECT_FALSE(tl.timeline_data().flow_lines.empty());
  }

  // 4. UpdateTimeRanges (old_dur < 1e6 with full_timespan; old_dur >= 1e6
  // without full_timespan: <= 1.15x, > 1.15x, and is_finishing) + FlushTimeline
  // new group key in timeline_data().groups.
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.full_timespan = std::make_pair(0.0, 500.0);  // 500,000 us < 1e6.
    b1.flame_events.push_back(CreateProcessEvent(1, "P1"));
    b1.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
    b1.flame_events.push_back(
        MakeSpan(Phase::kComplete, 1, 1, 1, "a", 10.0, 10.0));
    dp.AppendTraceEventsIncremental(std::move(b1), tl);
    // Inject a synthetic group key absent from last_emitted_expanded_states,
    // then materialize that process in batch 2 to confirm expanded state is
    // retained across the flush.
    {
      FlameChartTimelineData mutated = tl.timeline_data();
      mutated.groups.push_back({.type = Group::Type::kFlame,
                                .name = "InjectedGroup",
                                .expanded = true});
      tl.SetTimelineData(std::move(mutated));
    }
    ParsedTraceEvents b2;
    b2.full_timespan = std::make_pair(0.0, 600.0);  // old_dur < 1e6 rescales.
    b2.flame_events.push_back(CreateProcessEvent(2, "InjectedGroup"));
    b2.flame_events.push_back(CreateThreadEvent(2, 1, "T2"));
    b2.flame_events.push_back(
        MakeSpan(Phase::kComplete, 2, 1, 1, "b", 550000.0, 10.0));
    b2.flame_events.push_back(
        MakeSpan(Phase::kComplete, 3, 2, 1, "c", 560000.0, 10.0));
    dp.AppendTraceEventsIncremental(std::move(b2), tl);
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 600000.0);
    bool found_injected_group = false;
    for (const Group& group : tl.timeline_data().groups) {
      if (group.name == "InjectedGroup") {
        found_injected_group = true;
        EXPECT_TRUE(group.expanded);
      }
    }
    EXPECT_TRUE(found_injected_group);
    dp.FinishIncrementalLoad();
  }
  {
    DataProvider dp;
    Timeline tl(palette_);
    dp.BeginIncrementalLoad(tl);
    ParsedTraceEvents b1;
    b1.flame_events.push_back(CreateProcessEvent(1, "P1"));
    b1.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
    b1.flame_events.push_back(
        MakeSpan(Phase::kComplete, 1, 1, 1, "a", 0.0, 2000000.0));
    dp.AppendTraceEventsIncremental(std::move(b1), tl);
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 2000000.0);

    ParsedTraceEvents b2;
    b2.flame_events.push_back(
        MakeSpan(Phase::kComplete, 2, 1, 1, "b", 2050000.0, 10.0));  // <=1.15x
    dp.AppendTraceEventsIncremental(std::move(b2), tl);
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 2000000.0);

    ParsedTraceEvents b3;
    b3.flame_events.push_back(
        MakeSpan(Phase::kComplete, 3, 1, 1, "c", 2500000.0, 10.0));  // >1.15x
    dp.AppendTraceEventsIncremental(std::move(b3), tl);
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 2500010.0);

    ParsedTraceEvents b4;
    b4.flame_events.push_back(
        MakeSpan(Phase::kComplete, 4, 1, 1, "d", 2600000.0,
                 10.0));  // finishing (>=2% tolerance, <=1.15x, <=3 s cap)
    dp.MarkFinishingIncrementalLoad();
    dp.AppendTraceEventsIncremental(std::move(b4), tl);
    dp.FinishIncrementalLoad();
    EXPECT_DOUBLE_EQ(tl.visible_range().end(), 2600010.0);
  }

  // 5. Empty ProcessTraceEvents (clearing stale data_time_range_, ignoring
  // visible_range_from_url, and applying full_timespan), Phase::kFlowStart
  // without flow_id in flame_events, and GetProcessMappings filtering "/" and
  // empty process names.
  {
    DataProvider dp;
    Timeline tl(palette_);
    tl.set_data_time_range({100.0, 500.0});
    ParsedTraceEvents empty_plain;
    dp.ProcessTraceEvents(empty_plain, tl);
    EXPECT_EQ(tl.visible_range(), TimeRange::Zero());
    EXPECT_EQ(tl.data_time_range(), TimeRange::Zero());

    ParsedTraceEvents empty_url;
    empty_url.visible_range_from_url = std::make_pair(1.0, 2.0);
    dp.ProcessTraceEvents(empty_url, tl);
    EXPECT_EQ(tl.visible_range(), TimeRange::Zero());
    EXPECT_EQ(tl.data_time_range(), TimeRange::Zero());

    ParsedTraceEvents empty_timespan;
    empty_timespan.full_timespan = std::make_pair(1.0, 5.0);
    dp.ProcessTraceEvents(empty_timespan, tl);
    EXPECT_EQ(tl.visible_range(), TimeRange::Zero());
    EXPECT_EQ(tl.data_time_range(), (TimeRange{1000.0, 5000.0}));

    ParsedTraceEvents misc;
    misc.flame_events.push_back(CreateProcessEvent(1, "/device:TPU:0"));
    misc.flame_events.push_back(CreateProcessEvent(2, " leading_space"));
    misc.flame_events.push_back(CreateProcessEvent(3, "host0 /device:TPU:0"));
    misc.flame_events.push_back(
        MakeSpan(Phase::kFlowStart, 0, 3, 1, "", 10.0, 0.0));  // no flow_id
    misc.flame_events.push_back(
        MakeSpan(Phase::kComplete, 1, 3, 1, "op", 10.0, 5.0));
    dp.ProcessTraceEvents(misc, tl);
    const absl::flat_hash_map<ProcessId, std::string> mappings =
        dp.GetProcessMappings();
    EXPECT_EQ(mappings.size(), 1u);
    EXPECT_EQ(mappings.at(3), "host0");
  }

  // 6. EnforceGlobalCachedEventBudget (exempt_events > kMaxGlobalCachedEvents
  // with compactable_events == 0, then with compactable async track only so
  // compactable_target == 0 and CompactTrackMap(sync) == false) +
  // ShouldFlushTimeline (> 250k flushed + >= 200k new with new process).
  {
    DataProvider dp;
    Timeline tl(palette_);
    absl::Time now = absl::UnixEpoch() + absl::Seconds(10);
    dp.SetNowFnForTest([&]() { return now; });
    dp.BeginIncrementalLoad(tl);

    ParsedTraceEvents b1;
    constexpr int kExemptCount = 360000;
    b1.flame_events.reserve(kExemptCount + 2);
    b1.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
    b1.flame_events.push_back(
        CreateThreadEvent(1, 1, std::string(kXlaModules)));
    AppendSpanSeries(b1.flame_events, 1, 1, 1, "mod", kExemptCount);
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b1), tl));

    // Small batch after >250k flushed events (past cooldown) is throttled by
    // (total_ingested - last_flushed) < min_events_between_flushes.
    now += absl::Seconds(1);
    ParsedTraceEvents b_small;
    b_small.flame_events.push_back(
        MakeSpan(Phase::kComplete, 999999, 1, 1, "mod_small", 1.0, 1.0));
    EXPECT_FALSE(dp.AppendTraceEventsIncremental(std::move(b_small), tl));

    // Advance clock past 250ms cooldown and add a new process with > 200k
    // exempt events -> hits ShouldFlushTimeline with new_events >= 200k AND
    // EnforceGlobalCachedEventBudget with exempt > 600k & compactable == 0.
    now += absl::Seconds(1);
    ParsedTraceEvents b2;
    constexpr int kMoreExempt = 250000;
    b2.flame_events.reserve(kMoreExempt + 2);
    b2.flame_events.push_back(CreateProcessEvent(2, "TPU:1"));
    b2.flame_events.push_back(
        CreateThreadEvent(2, 1, std::string(kXlaModules)));
    AppendSpanSeries(b2.flame_events, 1000000, 2, 1, "mod2", kMoreExempt);
    ASSERT_TRUE(dp.AppendTraceEventsIncremental(std::move(b2), tl));
    EXPECT_FALSE(dp.was_compacted());

    // Now add an async track on PID 1 so compactable_events > 0 while
    // exempt_events > kTargetGlobalCachedEvents (compactable_target == 0) and
    // CompactTrackMap(cached_sync_tracks) returns false while async compacts.
    now += absl::Seconds(1);
    ParsedTraceEvents b3;
    constexpr int kAsyncCount = 2000;
    b3.flame_events.reserve(kAsyncCount);
    for (int i = 0; i < kAsyncCount; ++i) {
      TraceEvent ev = MakeSpan(Phase::kComplete, 2000000 + i, 1, 0, "AsyncOp",
                               static_cast<double>(i) * 2.0, 1.0);
      ev.is_async = true;
      b3.flame_events.push_back(std::move(ev));
    }
    dp.MarkFinishingIncrementalLoad();
    dp.AppendTraceEventsIncremental(std::move(b3), tl);
    dp.FinishIncrementalLoad();
    EXPECT_TRUE(dp.was_compacted());
  }
}

TEST_F(DataProviderTest,
       IncrementalThreadRoleRenameKeepsXlaModulesAndOpsMutuallyExclusive) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Batch 1 exercises three cases:
  // - PID 1: Same-batch rename of (1, 10) from "XLA Modules" to "XLA Ops" with
  //   complete events on (1, 10) must not clear `events` in Pass 1 before
  //   Pass 1b reads `events.front()->ts`, and must clear the stale module role.
  // - PID 2: Distinct TIDs (2, 10)="XLA Ops", (2, 11)="XLA Modules",
  //   (2, 12)="Source code" must preserve each other's roles.
  // - PID 3: Opposite order (3, 10)="XLA Modules" then (3, 11)="XLA Ops" must
  //   also preserve (3, 10)'s module role.
  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 10, kXlaModules));
  batch1.flame_events.push_back(CreateThreadEvent(1, 10, kXlaOps));
  batch1.flame_events.push_back(CreateThreadEvent(1, 12, "Source code"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 13, "Worker"));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 10, "op_renamed", 100.0, 80.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 12, "src_from_ops", 110.0, 40.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 13, "worker_op", 110.0, 40.0));

  batch1.flame_events.push_back(CreateProcessEvent(2, "TPU:1"));
  batch1.flame_events.push_back(CreateThreadEvent(2, 10, kXlaOps));
  batch1.flame_events.push_back(CreateThreadEvent(2, 11, kXlaModules));
  batch1.flame_events.push_back(CreateThreadEvent(2, 12, "Source code"));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 11, "mod_p2(1)", 100.0, 100.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 10, "op_p2", 110.0, 70.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 12, "src_p2_b1", 120.0, 30.0));

  batch1.flame_events.push_back(CreateProcessEvent(3, "TPU:2"));
  batch1.flame_events.push_back(CreateThreadEvent(3, 10, kXlaModules));
  batch1.flame_events.push_back(CreateThreadEvent(3, 11, kXlaOps));
  batch1.flame_events.push_back(CreateThreadEvent(3, 12, "Source code"));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 3, 10, "mod_p3(3)", 100.0, 100.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 3, 11, "op_p3", 110.0, 70.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 3, 12, "src_p3", 120.0, 30.0));

  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));

  // Verify PID 2 preserved both roles before Batch 2 renames (2, 10).
  {
    const FlameChartTimelineData& data = timeline_.timeline_data();
    bool found_src_p2_b1 = false;
    for (size_t i = 0; i < data.total_events(); ++i) {
      if (data.GetEntryName(i) == "src_p2_b1") {
        found_src_p2_b1 = true;
        EXPECT_EQ(data.GetEntryHloModule(i), "mod_p2(1)");
        const absl::flat_hash_map<std::string, std::string> args =
            data.GetEntryArgs(i);
        EXPECT_EQ(args.at(std::string(kHloOp)), "op_p2");
      }
    }
    EXPECT_TRUE(found_src_p2_b1);
  }

  // Batch 2: Cross-batch rename of (2, 10) from "XLA Ops" to "XLA Modules"
  // with complete events on (2, 10) must clear the stale XLA Ops role so Pass
  // 1b skips (2, 10) after Pass 1 clears its batch events.
  ParsedTraceEvents batch2;
  batch2.flame_events.push_back(CreateThreadEvent(2, 10, kXlaModules));
  batch2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 10, "mod_renamed(2)", 300.0, 100.0));
  batch2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 2, 12, "src_p2_b2", 310.0, 40.0));
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool found_src_from_ops = false;
  bool found_worker_op = false;
  bool found_src_p2_b1 = false;
  bool found_src_p2_b2 = false;
  bool found_src_p3 = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    const absl::flat_hash_map<std::string, std::string> args =
        data.GetEntryArgs(i);
    if (name == "src_from_ops") {
      found_src_from_ops = true;
      EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
      EXPECT_EQ(args.at(std::string(kHloOp)), "op_renamed");
    } else if (name == "worker_op") {
      found_worker_op = true;
      EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
    } else if (name == "src_p2_b1") {
      found_src_p2_b1 = true;
      // Thread (2, 10) switched from XLA Ops to XLA Modules, so its Batch-1
      // span `op_p2` now resolves as `src_p2_b1`'s HLO module while stale
      // `hlo_op` is cleared.
      EXPECT_EQ(data.GetEntryHloModule(i), "op_p2");
      EXPECT_FALSE(args.contains(std::string(kHloOp)));
    } else if (name == "src_p2_b2") {
      found_src_p2_b2 = true;
      EXPECT_EQ(data.GetEntryHloModule(i), "mod_renamed(2)");
      EXPECT_FALSE(args.contains(std::string(kHloOp)));
    } else if (name == "src_p3") {
      found_src_p3 = true;
      EXPECT_EQ(data.GetEntryHloModule(i), "mod_p3(3)");
      EXPECT_EQ(args.at(std::string(kHloOp)), "op_p3");
    }
  }
  EXPECT_TRUE(found_src_from_ops);
  EXPECT_TRUE(found_worker_op);
  EXPECT_TRUE(found_src_p2_b1);
  EXPECT_TRUE(found_src_p2_b2);
  EXPECT_TRUE(found_src_p3);
}

TEST_F(DataProviderTest, FlowFallbackToAsyncTrackAndTimeOriginClamp) {
  ParsedTraceEvents parsed;
  parsed.flame_events = {
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "SyncOp",
       .ts = 10.0,
       .dur = 10.0},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 99,
       .name = "AsyncOtherTid",
       .ts = 100.0,
       .dur = 50.0,
       .id = "AsyncOtherTid",
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "AsyncMatchingTid",
       .ts = 100.0,
       .dur = 50.0,
       .id = "AsyncMatchingTid",
       .is_async = true},
      {.ph = Phase::kComplete,
       .pid = 1,
       .tid = 10,
       .name = "AsyncUnrelated",
       .ts = 10.0,
       .dur = 10.0,
       .id = "AsyncUnrelated",
       .is_async = true},
  };
  TraceEvent async_flow_start = CreateFlowEvent(
      Phase::kFlowStart, 3, 1, 10, "AsyncUnrelated", 120.0, "99");
  async_flow_start.is_async = true;
  TraceEvent async_flow_end =
      CreateFlowEvent(Phase::kFlowEnd, 4, 1, 10, "AsyncUnrelated", 140.0, "99");
  async_flow_end.is_async = true;
  parsed.flow_events = {
      CreateFlowEvent(Phase::kFlowStart, 1, 1, 10, "flow_start", 120.0, "42"),
      CreateFlowEvent(Phase::kFlowEnd, 2, 1, 10, "flow_end", 500.0, "42"),
      async_flow_start,
      async_flow_end,
  };
  // 1e12 ms * 1e9 ps/ms = 1e21 ps >= 2^64, exercising DoublePsToUint64 clamp.
  parsed.full_timespan = std::make_pair(1e12, 2e12);

  data_provider_.ProcessTraceEvents(parsed, timeline_);

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_EQ(data.time_origin_ps, std::numeric_limits<uint64_t>::max());

  int sync_level = -1;
  int async_matching_level = -1;
  int async_unrelated_level = -1;
  for (const Group& group : data.groups) {
    if (group.type == Group::Type::kFlame && group.tid == 10 &&
        group.name == "AsyncMatchingTid") {
      async_matching_level = group.start_level;
    } else if (group.type == Group::Type::kFlame && group.tid == 10 &&
               group.name == "AsyncUnrelated") {
      async_unrelated_level = group.start_level;
    } else if (group.type == Group::Type::kFlame && group.tid == 10 &&
               group.name != "AsyncOtherTid") {
      sync_level = group.start_level;
    }
  }
  ASSERT_GE(sync_level, 0);
  ASSERT_GE(async_matching_level, 0);
  ASSERT_GE(async_unrelated_level, 0);
  ASSERT_NE(async_unrelated_level, async_matching_level);
  ASSERT_EQ(data.flow_lines.size(), 2u);
  ASSERT_TRUE(data.flow_lines_by_flow_id.contains("42"));
  EXPECT_EQ(data.flow_lines_by_flow_id.at("42")[0].source_level,
            async_matching_level);
  EXPECT_EQ(data.flow_lines_by_flow_id.at("42")[0].target_level, sync_level);
  // Uncovered async flow endpoints must stay on their own track rather than
  // falling back to a sibling async track sharing `(pid, tid)`.
  ASSERT_TRUE(data.flow_lines_by_flow_id.contains("99"));
  EXPECT_EQ(data.flow_lines_by_flow_id.at("99")[0].source_level,
            async_unrelated_level);
  EXPECT_EQ(data.flow_lines_by_flow_id.at("99")[0].target_level,
            async_unrelated_level);

  // Negative and non-finite `full_timespan->first` clamp to 0 ps.
  for (const double bad_start_ms :
       {-5.0, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()}) {
    ParsedTraceEvents clamped;
    clamped.flame_events = {
        {.ph = Phase::kComplete,
         .pid = 1,
         .tid = 10,
         .name = "Op",
         .ts = 10.0,
         .dur = 5.0},
    };
    clamped.full_timespan = std::make_pair(bad_start_ms, 100.0);
    DataProvider dp;
    Timeline tl(palette_);
    dp.ProcessTraceEvents(clamped, tl);
    EXPECT_EQ(tl.timeline_data().time_origin_ps, 0u);
  }
}

TEST_F(DataProviderTest,
       IncrementalThreadRoleRenameFromModulesToOpsRefreshesCachedModules) {
  data_provider_.BeginIncrementalLoad(timeline_);

  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 10, kXlaModules));
  batch1.flame_events.push_back(CreateThreadEvent(1, 12, "Source code"));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 10, "mod_initial(1)", 100.0, 200.0));
  batch1.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 12, "src_b1", 120.0, 30.0));
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));

  // Batch 2 renames (1, 10) from XLA Modules to XLA Ops, erasing PID 1 from
  // `xla_modules_tids`. Cached `src_b1` must clear its stale module and pick up
  // `mod_initial(1)` as its HLO op.
  ParsedTraceEvents batch2;
  batch2.flame_events.push_back(CreateThreadEvent(1, 10, kXlaOps));
  batch2.flame_events.push_back(
      MakeSpan(Phase::kComplete, 0, 1, 12, "src_b2", 160.0, 20.0));
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool found_b1 = false;
  bool found_b2 = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    const absl::flat_hash_map<std::string, std::string> args =
        data.GetEntryArgs(i);
    if (name == "src_b1") {
      found_b1 = true;
      EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
      EXPECT_EQ(args.at(std::string(kHloOp)), "mod_initial(1)");
    } else if (name == "src_b2") {
      found_b2 = true;
      EXPECT_EQ(data.GetEntryHloModule(i), kHloModuleDefault);
      EXPECT_EQ(args.at(std::string(kHloOp)), "mod_initial(1)");
    }
  }
  EXPECT_TRUE(found_b1);
  EXPECT_TRUE(found_b2);
}

TEST_F(DataProviderTest,
       EmptyRawHloOpDoesNotShadowDeferredRefreshOrLeaveEmptySparseArgs) {
  data_provider_.BeginIncrementalLoad(timeline_);

  // Batch 1: "Source code" spans carry explicit empty `"hlo_op": ""` before
  // `XLA Ops` arrives, plus an `XLA Ops`-like event on another PID later.
  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 12, "Source code"));
  TraceEvent src_sole =
      MakeSpan(Phase::kComplete, 1, 1, 12, "src_sole_empty_op", 110.0, 20.0);
  src_sole.args[std::string(kHloOp)] = "";
  TraceEvent src_with_extra =
      MakeSpan(Phase::kComplete, 2, 1, 12, "src_with_extra", 135.0, 15.0);
  src_with_extra.args[std::string(kHloOp)] = "";
  src_with_extra.args["extra"] = "kept";
  batch1.flame_events.push_back(std::move(src_sole));
  batch1.flame_events.push_back(std::move(src_with_extra));
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));
  // Sole empty `hlo_op` must not leave an empty map in `sparse_entry_args`.
  for (const auto& [idx, arg_map] :
       timeline_.timeline_data().sparse_entry_args) {
    EXPECT_FALSE(arg_map.empty());
  }

  // Batch 2: `XLA Ops` arrives covering both Source code spans, plus an XLA Ops
  // span carrying sole `{"hlo_op": ""}` whose resolved op comes from `name`.
  ParsedTraceEvents batch2;
  batch2.flame_events.push_back(CreateThreadEvent(1, 11, kXlaOps));
  TraceEvent xla_op =
      MakeSpan(Phase::kComplete, 3, 1, 11, "resolved_fusion", 100.0, 100.0);
  xla_op.args[std::string(kHloOp)] = "";
  batch2.flame_events.push_back(std::move(xla_op));
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch2), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  for (const auto& [idx, arg_map] : data.sparse_entry_args) {
    EXPECT_FALSE(arg_map.empty());
  }
  bool found_sole = false;
  bool found_extra = false;
  bool found_xla_op = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    const absl::flat_hash_map<std::string, std::string> args =
        data.GetEntryArgs(i);
    if (name == "src_sole_empty_op") {
      found_sole = true;
      EXPECT_EQ(args.at(std::string(kHloOp)), "resolved_fusion");
    } else if (name == "src_with_extra") {
      found_extra = true;
      EXPECT_EQ(args.at(std::string(kHloOp)), "resolved_fusion");
      EXPECT_EQ(args.at("extra"), "kept");
    } else if (name == "resolved_fusion") {
      found_xla_op = true;
      EXPECT_EQ(args.at(std::string(kHloOp)), "resolved_fusion");
    }
  }
  EXPECT_TRUE(found_sole);
  EXPECT_TRUE(found_extra);
  EXPECT_TRUE(found_xla_op);
}

TEST_F(DataProviderTest,
       CompactionPrunesEvictedStringsFromHloOpAndModuleTables) {
  Timeline tl(palette_);
  tl.set_incremental_fetch_enabled(true);
  DataProvider dp;
  dp.BeginIncrementalLoad(tl);

  constexpr int kCount = 263000;
  ParsedTraceEvents batch;
  batch.flame_events.reserve(kCount + 2);
  batch.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 1, kXlaOps));
  for (int i = 0; i < kCount; ++i) {
    // Sub-bucket representatives (i % 16 == 3, dur = 0.9) survive compaction
    // while short siblings (dur = 0.01) are evicted. Give evicted events unique
    // op/module names that must not remain in `hlo_op_table` or
    // `hlo_module_table`.
    const bool keep_long = (i % 16 == 3);
    TraceEvent ev =
        MakeSpan(Phase::kComplete, i + 1, 1, 1,
                 keep_long ? "kept_op" : absl::StrCat("evicted_op_", i % 500),
                 static_cast<double>(i), keep_long ? 0.9 : 0.01);
    ev.args[std::string(kHloModule)] =
        keep_long ? "kept_mod" : absl::StrCat("evicted_mod_", i % 500);
    batch.flame_events.push_back(std::move(ev));
  }
  dp.MarkFinishingIncrementalLoad();
  dp.AppendTraceEventsIncremental(std::move(batch), tl);
  dp.FinishIncrementalLoad();

  ASSERT_TRUE(dp.was_compacted());
  const FlameChartTimelineData& data = tl.timeline_data();
  // Every non-empty string in `hlo_op_table` and `hlo_module_table` must be
  // referenced by at least one surviving entry.
  std::vector<bool> op_used(data.hlo_op_table.size(), false);
  std::vector<bool> mod_used(data.hlo_module_table.size(), false);
  for (size_t i = 0; i < data.total_events(); ++i) {
    ASSERT_LT(data.entry_hlo_op_indices[i], data.hlo_op_table.size());
    ASSERT_LT(data.entry_hlo_module_indices[i], data.hlo_module_table.size());
    op_used[data.entry_hlo_op_indices[i]] = true;
    mod_used[data.entry_hlo_module_indices[i]] = true;
  }
  for (size_t idx = 1; idx < data.hlo_op_table.size(); ++idx) {
    EXPECT_TRUE(op_used[idx])
        << "Unreferenced hlo_op_table entry: " << data.hlo_op_table[idx];
  }
  for (size_t idx = 1; idx < data.hlo_module_table.size(); ++idx) {
    EXPECT_TRUE(mod_used[idx])
        << "Unreferenced hlo_module_table entry: "
        << data.hlo_module_table[idx];
  }
}

TEST_F(DataProviderTest,
       Wide64BitSerialPreservedWithoutTruncationAndHasFlowIdRespected) {
  constexpr uint64_t kMultipleOf2Pow32 = uint64_t{1} << 32;
  constexpr uint64_t kWideSerial = (uint64_t{1} << 32) + 42;

  ParsedTraceEvents parsed;
  parsed.flame_events.push_back(CreateProcessEvent(1, "P1"));
  parsed.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
  TraceEvent ev_mult = MakeSpan(Phase::kComplete, 1, 1, 1, "mult", 10.0, 5.0);
  ev_mult.has_serial = true;
  ev_mult.serial = kMultipleOf2Pow32;
  TraceEvent ev_wide = MakeSpan(Phase::kComplete, 2, 1, 1, "wide", 20.0, 5.0);
  ev_wide.has_serial = true;
  ev_wide.serial = kWideSerial;
  ev_wide.args["extra"] = "v";
  TraceEvent ev_no_flow_flag =
      MakeSpan(Phase::kComplete, 3, 1, 1, "no_flow_flag", 30.0, 5.0);
  ev_no_flow_flag.flow_id = 777;
  ev_no_flow_flag.has_flow_id = false;
  parsed.flame_events.push_back(std::move(ev_mult));
  parsed.flame_events.push_back(std::move(ev_wide));
  parsed.flame_events.push_back(std::move(ev_no_flow_flag));

  data_provider_.ProcessTraceEvents(parsed, timeline_);
  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 3u);
  EXPECT_EQ(data.GetEntryArgs(0).at("uid"), absl::StrCat(kMultipleOf2Pow32));
  EXPECT_EQ(data.GetEntryArgs(1).at("uid"), absl::StrCat(kWideSerial));
  EXPECT_EQ(data.GetEntryArgs(1).at("extra"), "v");
  EXPECT_TRUE(data.flow_ids_by_event_index.empty());
}

TEST_F(DataProviderTest,
       SerialPresentRunsPreservedAcrossIncrementalMergeAndTruncation) {
  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents batch1;
  batch1.flame_events.push_back(CreateProcessEvent(1, "P1"));
  batch1.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
  TraceEvent ev0 = MakeSpan(Phase::kComplete, 1, 1, 1, "op0", 10.0, 5.0);
  ev0.has_serial = true;
  ev0.serial = 0;
  TraceEvent ev_no_serial =
      MakeSpan(Phase::kComplete, 2, 1, 1, "burst", 20.0, 5.0);
  ev_no_serial.has_serial = false;
  TraceEvent ev_tail =
      MakeSpan(Phase::kComplete, 3, 1, 1, "op_tail", 30.0, 5.0);
  ev_tail.has_serial = true;
  ev_tail.serial = 0;
  batch1.flame_events.push_back(std::move(ev0));
  batch1.flame_events.push_back(std::move(ev_no_serial));
  batch1.flame_events.push_back(std::move(ev_tail));
  data_provider_.AppendTraceEventsIncremental(std::move(batch1), timeline_);

  // Batch 2 arrives out-of-order at ts=25.0 with has_serial=false, forcing
  // cached-track suffix truncation (clearing the stale serial run at index 2)
  // and reconstruction of `op_tail` at index 3.
  ParsedTraceEvents batch2;
  TraceEvent ev_mid = MakeSpan(Phase::kComplete, 4, 1, 1, "op_mid", 25.0, 3.0);
  ev_mid.has_serial = false;
  batch2.flame_events.push_back(std::move(ev_mid));
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch2),
                                                          timeline_));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 4u);
  EXPECT_EQ(data.GetEntryName(0), "op0");
  EXPECT_TRUE(data.HasSerial(0));
  EXPECT_EQ(data.GetEntryName(1), "burst");
  EXPECT_FALSE(data.HasSerial(1));
  EXPECT_EQ(data.GetEntryName(2), "op_mid");
  EXPECT_FALSE(data.HasSerial(2));
  EXPECT_EQ(data.GetEntryName(3), "op_tail");
  EXPECT_TRUE(data.HasSerial(3));
  EXPECT_TRUE(data.non_zero_uids_by_event_index.empty());
}

TEST_F(DataProviderTest,
       SerialPresentRunsRemappedAndClearedForCoalescedBurstsOnCompaction) {
  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents batch;
  constexpr int kBurstCount = 270000;
  constexpr uint64_t kWideSerial =
      (uint64_t{1} << 33) + 42;  // Stored in sparse_entry_args["uid"].
  batch.flame_events.reserve(kBurstCount + 5);
  batch.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
  // Isolated events separated by wide gaps survive compaction unmerged.
  TraceEvent isolated_zero =
      MakeSpan(Phase::kComplete, 1, 1, 1, "isolated_zero", 0.0, 10.0);
  isolated_zero.has_serial = true;
  isolated_zero.serial = 0;
  batch.flame_events.push_back(std::move(isolated_zero));

  TraceEvent isolated_wide =
      MakeSpan(Phase::kComplete, 2, 1, 1, "isolated_wide", 50000.0, 10.0);
  isolated_wide.has_serial = true;
  isolated_wide.serial = kWideSerial;
  batch.flame_events.push_back(std::move(isolated_wide));

  // Tightly packed 0.5 us spans across zero, non-zero 32-bit, and wide 64-bit
  // serials coalesce into expanded burst envelopes and must omit all UIDs.
  for (int i = 0; i < kBurstCount; ++i) {
    std::string name;
    uint64_t serial = 0;
    if (i < 90000) {
      name = "burst_zero";
      serial = 0;
    } else if (i < 180000) {
      name = "burst_u32";
      serial = static_cast<uint64_t>(i + 1);
    } else if (i < 200000) {
      name = "burst_wide_extra";
      serial = kWideSerial + static_cast<uint64_t>(i);
    } else {
      name = "burst_wide";
      serial = kWideSerial + static_cast<uint64_t>(i);
    }
    TraceEvent ev = MakeSpan(Phase::kComplete, i + 3, 1, 1, name,
                             100000.0 + static_cast<double>(i) * 0.6, 0.5);
    ev.has_serial = true;
    ev.serial = serial;
    if (name == "burst_wide_extra") {
      ev.args["extra"] = "v";
    }
    batch.flame_events.push_back(std::move(ev));
  }
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_,
                                              TimelineFlushMode::kDeferFlush);
  ASSERT_TRUE(data_provider_.was_compacted());

  // Out-of-order batch forces ReconstructCachedTraceEvent over the compacted
  // bursts; coalesced non-zero/wide bursts must not regain HasSerial.
  ParsedTraceEvents batch_ooo;
  TraceEvent ooo =
      MakeSpan(Phase::kComplete, 999999, 1, 1, "ooo_op", 154000.0, 0.2);
  ooo.has_serial = true;
  ooo.serial = 555;
  batch_ooo.flame_events.push_back(std::move(ooo));
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch_ooo), timeline_);
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  bool saw_isolated_zero = false;
  bool saw_isolated_wide = false;
  bool saw_burst_zero = false;
  bool saw_burst_u32 = false;
  bool saw_burst_wide_extra = false;
  bool saw_burst_wide = false;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    if (name == "isolated_zero") {
      saw_isolated_zero = true;
      EXPECT_DOUBLE_EQ(data.EntryTotalUs(i), 10.0);
      EXPECT_TRUE(data.HasSerial(i));
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i), std::nullopt);
    } else if (name == "isolated_wide") {
      saw_isolated_wide = true;
      EXPECT_DOUBLE_EQ(data.EntryTotalUs(i), 10.0);
      EXPECT_TRUE(data.HasSerial(i));
      EXPECT_EQ(data.GetEntryArgs(i).at("uid"), absl::StrCat(kWideSerial));
    } else if (data.EntryTotalUs(i) > 0.6) {
      if (name == "burst_zero") {
        saw_burst_zero = true;
      } else if (name == "burst_u32") {
        saw_burst_u32 = true;
      } else if (name == "burst_wide_extra") {
        saw_burst_wide_extra = true;
        EXPECT_FALSE(data.HasSerial(i));
        EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i), std::nullopt);
        const auto args = data.GetEntryArgs(i);
        EXPECT_FALSE(args.contains("uid"));
        EXPECT_EQ(args.at("extra"), "v");
        continue;
      } else if (name == "burst_wide") {
        saw_burst_wide = true;
      } else {
        continue;
      }
      EXPECT_FALSE(data.HasSerial(i));
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i), std::nullopt);
      EXPECT_EQ(data.sparse_entry_args.find(i), data.sparse_entry_args.end());
      EXPECT_FALSE(data.GetEntryArgs(i).contains("uid"));
    }
  }
  EXPECT_TRUE(saw_isolated_zero);
  EXPECT_TRUE(saw_isolated_wide);
  EXPECT_TRUE(saw_burst_zero);
  EXPECT_TRUE(saw_burst_u32);
  EXPECT_TRUE(saw_burst_wide_extra);
  EXPECT_TRUE(saw_burst_wide);
}

TEST_F(
    DataProviderTest,
    UnmergedNonDyadicSpanInMultiEventSubBucketRetainsSerialAndUidOnCompaction) {
  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents batch;
  constexpr int kPairCount = 60;
  constexpr int kBackgroundCount = 264000;
  constexpr uint64_t kWideSerial = (uint64_t{1} << 33) + 77;
  batch.flame_events.reserve(kPairCount * 2 + kBackgroundCount + 2);
  batch.flame_events.push_back(CreateProcessEvent(1, "TPU:0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));

  // Each pair places a non-dyadic 0.3 us span at `100000.0 + k * 20.0` (where
  // `(best_start + 0.3) - best_start != 0.3` in IEEE-754 double) alongside a
  // shorter 0.1 us neighbor 3.0 us later: within one ~4.87 us bucket so pairs
  // share a multi-event sub-bucket, yet separated by 2.7 us > max_coalesce_gap
  // (~2.43 us) so no merge occurs.
  for (int k = 0; k < kPairCount; ++k) {
    const double base_ts = 100000.0 + static_cast<double>(k) * 20.0;
    std::string name;
    std::string neighbor_name;
    uint64_t serial = 0;
    if (k % 3 == 0) {
      name = "non_dyadic_zero";
      neighbor_name = "neighbor_zero";
      serial = 0;
    } else if (k % 3 == 1) {
      name = "non_dyadic_u32";
      neighbor_name = "neighbor_u32";
      serial = static_cast<uint64_t>(100 + k);
    } else {
      name = "non_dyadic_wide";
      neighbor_name = "neighbor_wide";
      serial = kWideSerial + static_cast<uint64_t>(k);
    }
    TraceEvent rep =
        MakeSpan(Phase::kComplete, k * 2 + 1, 1, 1, name, base_ts, 0.3);
    rep.has_serial = true;
    rep.serial = serial;
    batch.flame_events.push_back(std::move(rep));

    TraceEvent neighbor = MakeSpan(Phase::kComplete, k * 2 + 2, 1, 1,
                                   neighbor_name, base_ts + 3.0, 0.1);
    neighbor.has_serial = true;
    neighbor.serial = static_cast<uint64_t>(500 + k);
    batch.flame_events.push_back(std::move(neighbor));
  }
  for (int i = 0; i < kBackgroundCount; ++i) {
    TraceEvent bg = MakeSpan(Phase::kComplete, 1000 + i, 1, 1, "bg_op",
                             200000.0 + static_cast<double>(i) * 2.0, 0.2);
    bg.has_serial = true;
    bg.serial = 0;
    batch.flame_events.push_back(std::move(bg));
  }
  data_provider_.MarkFinishingIncrementalLoad();
  data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_);
  data_provider_.FinishIncrementalLoad();

  ASSERT_TRUE(data_provider_.was_compacted());
  const FlameChartTimelineData& data = timeline_.timeline_data();
  int kept_zero = 0;
  int kept_u32 = 0;
  int kept_wide = 0;
  int kept_neighbors_zero = 0;
  int kept_neighbors_u32 = 0;
  int kept_neighbors_wide = 0;
  for (size_t i = 0; i < data.total_events(); ++i) {
    const absl::string_view name = data.GetEntryName(i);
    if (name == "non_dyadic_zero") {
      ++kept_zero;
      EXPECT_EQ(data.EntryTotalUs(i), 0.3);
      EXPECT_TRUE(data.HasSerial(i));
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i), std::nullopt);
    } else if (name == "non_dyadic_u32") {
      ++kept_u32;
      const uint32_t k =
          static_cast<uint32_t>((data.entry_event_ids[i] - 1) / 2);
      EXPECT_EQ(data.EntryTotalUs(i), 0.3);
      EXPECT_TRUE(data.HasSerial(i));
      EXPECT_EQ(data.non_zero_uids_by_event_index.Find(i), 100u + k);
    } else if (name == "non_dyadic_wide") {
      ++kept_wide;
      const uint64_t k = (data.entry_event_ids[i] - 1) / 2;
      EXPECT_EQ(data.EntryTotalUs(i), 0.3);
      EXPECT_TRUE(data.HasSerial(i));
      EXPECT_EQ(data.GetEntryArgs(i).at("uid"), absl::StrCat(kWideSerial + k));
    } else if (name == "neighbor_zero") {
      ++kept_neighbors_zero;
    } else if (name == "neighbor_u32") {
      ++kept_neighbors_u32;
    } else if (name == "neighbor_wide") {
      ++kept_neighbors_wide;
    }
  }
  EXPECT_EQ(kept_zero, kPairCount / 3);
  EXPECT_EQ(kept_u32, kPairCount / 3);
  EXPECT_EQ(kept_wide, kPairCount / 3);
  // Dropped 0.1 us neighbors prove each serial category's 0.3 us pair partners
  // went through CoalesceBurstInSubBucket with sub_end - sub_start >= 2.
  EXPECT_LT(kept_neighbors_zero, kPairCount / 3);
  EXPECT_LT(kept_neighbors_u32, kPairCount / 3);
  EXPECT_LT(kept_neighbors_wide, kPairCount / 3);
}

TEST_F(DataProviderTest,
       IncrementalFlushAppliesPrepareTimelineDataForCommit) {
  data_provider_.BeginIncrementalLoad(timeline_);
  ParsedTraceEvents batch;
  batch.flame_events.push_back(CreateProcessEvent(1, "P1"));
  batch.flame_events.push_back(CreateThreadEvent(1, 1, "T1"));
  batch.flame_events.push_back(CreateThreadEvent(1, 2, "T2"));
  // Emit 5 distinct names across two threads so `interned_string_pool` (size 6)
  // and `entry_start_times` (size 5) would have slack capacity without
  // `ShrinkToFit()`.
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 1, 1, 1, "op1", 10.0, 5.0));
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 2, 1, 1, "op2", 20.0, 5.0));
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 3, 1, 1, "op3", 30.0, 5.0));
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 4, 1, 2, "op4", 40.0, 5.0));
  batch.flame_events.push_back(
      MakeSpan(Phase::kComplete, 5, 1, 2, "op5", 50.0, 5.0));
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(
      data_provider_.AppendTraceEventsIncremental(std::move(batch), timeline_));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  ASSERT_EQ(data.total_events(), 5u);
  ASSERT_EQ(data.interned_string_pool.size(), 6u);
  EXPECT_EQ(data.interned_string_pool.capacity(),
            data.interned_string_pool.size());
  EXPECT_EQ(data.entry_start_times.capacity(), data.entry_start_times.size());
}

TEST_F(DataProviderTest,
       AppendTraceEventsIncrementalDefersFlushOnGlobalCompactionStep) {
  absl::Time fake_now = absl::UnixEpoch() + absl::Seconds(100);
  data_provider_.SetNowFnForTest([&fake_now]() { return fake_now; });
  timeline_.set_incremental_fetch_enabled(true);
  data_provider_.BeginIncrementalLoad(timeline_);

  // First flush seeds > 250,000 events across 5 processes (below the 600,000
  // global compaction threshold and per-track compaction threshold).
  ParsedTraceEvents batch1;
  batch1.flame_events.reserve(260020);
  for (int p = 1; p <= 5; ++p) {
    batch1.flame_events.push_back(
        CreateProcessEvent(p, absl::StrCat("device:TPU:", p)));
    batch1.flame_events.push_back(CreateThreadEvent(p, 1, "XLA Ops"));
    for (int i = 0; i < 52000; ++i) {
      batch1.flame_events.push_back(MakeSpan(Phase::kComplete, p * 100000 + i,
                                             p, 1, "op_init", i * 2.0, 1.0));
    }
  }
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(std::move(batch1),
                                                          timeline_));
  ASSERT_FALSE(data_provider_.was_compacted());

  // Advance well past the 500 ms flush cooldown and ingest 360,000 more events
  // across 6 new processes so global compaction triggers (> 600,000 events).
  // Even though cooldown and process-delta criteria are met, the flush must be
  // deferred so compaction and full-canvas rebuild do not stack in one step.
  fake_now += absl::Seconds(2);
  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(360020);
  for (int p = 6; p <= 11; ++p) {
    batch2.flame_events.push_back(
        CreateProcessEvent(p, absl::StrCat("device:TPU:", p)));
    batch2.flame_events.push_back(CreateThreadEvent(p, 1, "XLA Ops"));
    for (int i = 0; i < 60000; ++i) {
      batch2.flame_events.push_back(MakeSpan(Phase::kComplete, p * 100000 + i,
                                             p, 1, "op_more", i * 2.0, 1.0));
    }
  }
  EXPECT_FALSE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_TRUE(data_provider_.HasPendingRefetchUpdate());
  EXPECT_TRUE(data_provider_.WouldFlushTimelineNow(timeline_));

  // The subsequent non-compacting step flushes the compacted timeline cleanly.
  EXPECT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{}, timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  EXPECT_FALSE(data_provider_.HasPendingRefetchUpdate());
  data_provider_.FinishIncrementalLoad();
}

void AppendNestedStacks(std::vector<TraceEvent>& events, EventId& next_id,
                        ProcessId pid, ThreadId tid, absl::string_view name,
                        int num_stacks, int depth, Microseconds start_ts = 0.0,
                        bool is_async = false) {
  constexpr Microseconds kStackStepUs = 200.0;
  constexpr Microseconds kRootDurUs = 100.0;
  for (int s = 0; s < num_stacks; ++s) {
    const Microseconds base_ts =
        start_ts + static_cast<Microseconds>(s) * kStackStepUs;
    for (int lvl = 0; lvl < depth; ++lvl) {
      TraceEvent ev =
          MakeSpan(Phase::kComplete, next_id++, pid, tid, name,
                   base_ts + static_cast<Microseconds>(lvl) * 0.5,
                   kRootDurUs - static_cast<Microseconds>(lvl) * 2.0);
      ev.is_async = is_async;
      events.push_back(std::move(ev));
    }
  }
}

size_t CountGroupEntries(const FlameChartTimelineData& data,
                         const Group& group) {
  size_t count = 0;
  const int end_level = group.start_level + group.level_count;
  for (const int lvl : data.entry_levels) {
    if (lvl >= group.start_level && lvl < end_level) {
      ++count;
    }
  }
  return count;
}

// Each track stays below the 262,144 per-track compaction cap so only the
// two-tier global water-filling pass (600,000 -> 350,000) fires when
// `heavy == true` (256K + 240K + 160K = 656K rects).
constexpr int kCompactionDeepDepth = 32;
constexpr int kCompactionDeepStacks = 8000;
constexpr int kCompactionSiblingDepth = 4;
constexpr int kCompactionSiblingStacks = 60000;
constexpr int kCompactionOtherDepth = 2;
constexpr int kCompactionOtherStacks = 80000;

ParsedTraceEvents BuildThreeTrackCompactionBatch(
    EventId& next_id, absl::string_view deep_track_name,
    absl::string_view deep_span_name, bool include_metadata, bool heavy,
    Microseconds start_ts = 0.0, bool deep_is_async = false) {
  const int deep_stacks = heavy ? kCompactionDeepStacks : 1;
  const int sibling_stacks = heavy ? kCompactionSiblingStacks : 1;
  const int other_stacks = heavy ? kCompactionOtherStacks : 1;
  ParsedTraceEvents batch;
  batch.flame_events.reserve(kCompactionDeepDepth * deep_stacks +
                             kCompactionSiblingDepth * sibling_stacks +
                             kCompactionOtherDepth * other_stacks + 8);
  if (include_metadata) {
    batch.flame_events.push_back(CreateProcessEvent(1, "/device:TPU:0"));
    if (!deep_is_async) {
      batch.flame_events.push_back(CreateThreadEvent(1, 1, deep_track_name));
    }
    batch.flame_events.push_back(CreateThreadEvent(1, 2, "XLA Ops"));
    batch.flame_events.push_back(CreateThreadEvent(1, 3, "XLA TraceMe"));
  }
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/1,
                     deep_is_async ? deep_track_name : deep_span_name,
                     deep_stacks, kCompactionDeepDepth, start_ts,
                     deep_is_async);
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/2,
                     "xla_op", sibling_stacks, kCompactionSiblingDepth,
                     start_ts);
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/3,
                     "traceme_op", other_stacks, kCompactionOtherDepth,
                     start_ts);
  return batch;
}

bool SetTimelineGroupExpanded(Timeline& timeline, absl::string_view name,
                              bool expanded,
                              std::optional<bool> is_async = std::nullopt) {
  FlameChartTimelineData data = timeline.timeline_data();
  bool found = false;
  for (Group& group : data.groups) {
    if (group.name == name &&
        (!is_async.has_value() || group.is_async == *is_async)) {
      group.expanded = expanded;
      found = true;
      break;
    }
  }
  if (found) {
    timeline.SetTimelineData(std::move(data));
  }
  return found;
}

TEST_F(DataProviderTest,
       GlobalCompactionWeightsDefaultCollapsedMultiLevelTrackAsSingleLevel) {
  data_provider_.SetDefaultCollapsedTrackNames({"Framework Name Scope"});
  EventId next_id = 1;
  const FlameChartTimelineData& data = IngestSingleIncrementalBatch(
      data_provider_, timeline_,
      BuildThreeTrackCompactionBatch(next_id, "Framework Name Scope",
                                     "fw_scope", /*include_metadata=*/true,
                                     /*heavy=*/true));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* fw_ns = FindGroupByName(data.groups, "Framework Name Scope");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(fw_ns, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  // Preserves all 32 levels (max_relative_level == 31) so the expand chevron
  // and +32 badge continue working natively.
  EXPECT_FALSE(fw_ns->expanded);
  EXPECT_EQ(fw_ns->level_count, kCompactionDeepDepth);
  EXPECT_TRUE(xla_ops->expanded);
  EXPECT_EQ(xla_ops->level_count, kCompactionSiblingDepth);

  // Effective levels: 1 (collapsed FW_NS) + 4 (XLA Ops) + 2 (XLA TraceMe) = 7.
  // per_level_cap = 350,000 / 7 = 50,000 -> FW_NS ~50K, XLA Ops ~200K.
  const size_t fw_ns_count = CountGroupEntries(data, *fw_ns);
  const size_t xla_ops_count = CountGroupEntries(data, *xla_ops);
  EXPECT_LE(fw_ns_count, 50000u);
  EXPECT_GT(xla_ops_count, 150000u);
  EXPECT_GT(xla_ops_count, fw_ns_count * 3);
}

TEST_F(
    DataProviderTest,
    GlobalCompactionRestoresWeightWhenDefaultCollapsedTrackExpandedMidStream) {
  data_provider_.SetDefaultCollapsedTrackNames({"Framework Name Scope"});
  data_provider_.BeginIncrementalLoad(timeline_);

  EventId next_id = 1;
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Framework Name Scope",
                                     "fw_scope", /*include_metadata=*/true,
                                     /*heavy=*/false),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));

  const Group* initial_fw_ns =
      FindGroupByName(timeline_.timeline_data().groups, "Framework Name Scope");
  ASSERT_NE(initial_fw_ns, nullptr);
  ASSERT_FALSE(initial_fw_ns->expanded);
  ASSERT_EQ(initial_fw_ns->level_count, kCompactionDeepDepth);
  ASSERT_TRUE(SetTimelineGroupExpanded(timeline_, "Framework Name Scope",
                                       /*expanded=*/true));

  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Framework Name Scope",
                                     "fw_scope", /*include_metadata=*/false,
                                     /*heavy=*/true, /*start_ts=*/1000.0),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* fw_ns = FindGroupByName(data.groups, "Framework Name Scope");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(fw_ns, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_TRUE(fw_ns->expanded);
  EXPECT_EQ(fw_ns->level_count, kCompactionDeepDepth);

  // With manual expand restored (32 + 4 + 2 = 38 levels), FW_NS stays
  // uncompacted (256,032 <= 294,720) while XLA Ops compacts to ~62,644.
  EXPECT_EQ(
      CountGroupEntries(data, *fw_ns),
      static_cast<size_t>((kCompactionDeepStacks + 1) * kCompactionDeepDepth));
  EXPECT_LT(CountGroupEntries(data, *xla_ops), 70000u);
}

TEST_F(DataProviderTest,
       GlobalCompactionDropsWeightWhenNormalMultiLevelTrackManuallyCollapsed) {
  data_provider_.BeginIncrementalLoad(timeline_);

  EventId next_id = 1;
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Deep Track", "deep_op",
                                     /*include_metadata=*/true,
                                     /*heavy=*/false),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));

  const Group* initial_deep =
      FindGroupByName(timeline_.timeline_data().groups, "Deep Track");
  ASSERT_NE(initial_deep, nullptr);
  ASSERT_TRUE(initial_deep->expanded);
  ASSERT_EQ(initial_deep->level_count, kCompactionDeepDepth);
  ASSERT_TRUE(
      SetTimelineGroupExpanded(timeline_, "Deep Track", /*expanded=*/false));

  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Deep Track", "deep_op",
                                     /*include_metadata=*/false,
                                     /*heavy=*/true, /*start_ts=*/1000.0),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* deep = FindGroupByName(data.groups, "Deep Track");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(deep, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_FALSE(deep->expanded);
  EXPECT_EQ(deep->level_count, kCompactionDeepDepth);

  const size_t deep_count = CountGroupEntries(data, *deep);
  const size_t xla_ops_count = CountGroupEntries(data, *xla_ops);
  EXPECT_LE(deep_count, 50000u);
  EXPECT_GT(xla_ops_count, 150000u);
  EXPECT_GT(xla_ops_count, deep_count * 3);
}

TEST_F(DataProviderTest,
       GlobalCompactionDeferredSyncHonorsToggleBackBeforeFlush) {
  data_provider_.SetDefaultCollapsedTrackNames({"Framework Name Scope"});
  data_provider_.BeginIncrementalLoad(timeline_);

  EventId next_id = 1;
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Framework Name Scope",
                                     "fw_scope", /*include_metadata=*/true,
                                     /*heavy=*/false),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));

  // Expand before a deferred batch that triggers global compaction.
  ASSERT_TRUE(SetTimelineGroupExpanded(timeline_, "Framework Name Scope",
                                       /*expanded=*/true));
  ASSERT_FALSE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "Framework Name Scope",
                                     "fw_scope", /*include_metadata=*/false,
                                     /*heavy=*/true, /*start_ts=*/1000.0),
      timeline_, DataProvider::TimelineFlushMode::kDeferFlush));
  EXPECT_TRUE(data_provider_.was_compacted());

  // Collapse back before the flush happens; the final flush must observe the
  // reverted collapsed state rather than staying stuck at expanded, while
  // retaining the expanded-weight compaction result from the deferred batch.
  ASSERT_TRUE(SetTimelineGroupExpanded(timeline_, "Framework Name Scope",
                                       /*expanded=*/false));
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      ParsedTraceEvents{}, timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  const Group* fw_ns = FindGroupByName(data.groups, "Framework Name Scope");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(fw_ns, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_FALSE(fw_ns->expanded);
  EXPECT_EQ(
      CountGroupEntries(data, *fw_ns),
      static_cast<size_t>((kCompactionDeepStacks + 1) * kCompactionDeepDepth));
  EXPECT_LT(CountGroupEntries(data, *xla_ops), 70000u);
}

TEST_F(DataProviderTest,
       GlobalCompactionWeightsDefaultCollapsedAsyncTrackAsSingleLevel) {
  data_provider_.SetDefaultCollapsedTrackNames({"Async Scope"});
  EventId next_id = 1;
  const FlameChartTimelineData& data = IngestSingleIncrementalBatch(
      data_provider_, timeline_,
      BuildThreeTrackCompactionBatch(
          next_id, "Async Scope", "Async Scope", /*include_metadata=*/true,
          /*heavy=*/true, /*start_ts=*/0.0, /*deep_is_async=*/true));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* async_scope =
      FindGroupByName(data.groups, "Async Scope", /*is_async=*/true);
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(async_scope, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_FALSE(async_scope->expanded);
  EXPECT_EQ(async_scope->level_count, kCompactionDeepDepth);
  EXPECT_LE(CountGroupEntries(data, *async_scope), 50000u);
  EXPECT_GT(CountGroupEntries(data, *xla_ops), 150000u);
}

TEST_F(DataProviderTest,
       GlobalCompactionWeightsTecSubTracksUnderCollapsedContainerAsOne) {
  constexpr int kTecDepth = 16;
  constexpr int kTecStacks = 8000;  // 128,000 rects per TEC track

  ParsedTraceEvents batch;
  batch.flame_events.reserve(
      2 * kTecDepth * kTecStacks +
      kCompactionSiblingDepth * kCompactionSiblingStacks +
      kCompactionOtherDepth * kCompactionOtherStacks + 8);
  batch.flame_events.push_back(CreateProcessEvent(1, "/device:TPU:0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 1, "TEC 0"));
  batch.flame_events.push_back(CreateThreadEvent(1, 2, "TEC 1"));
  batch.flame_events.push_back(CreateThreadEvent(1, 3, "XLA Ops"));
  batch.flame_events.push_back(CreateThreadEvent(1, 4, "XLA TraceMe"));
  EventId next_id = 1;
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/1,
                     "tec0_op", kTecStacks, kTecDepth);
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/2,
                     "tec1_op", kTecStacks, kTecDepth);
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/3,
                     "xla_op", kCompactionSiblingStacks,
                     kCompactionSiblingDepth);
  AppendNestedStacks(batch.flame_events, next_id, /*pid=*/1, /*tid=*/4,
                     "traceme_op", kCompactionOtherStacks,
                     kCompactionOtherDepth);

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* tec_container =
      FindGroupByName(data.groups, kTecTracksGroupName);
  const Group* tec0 = FindGroupByName(data.groups, "TEC 0");
  const Group* tec1 = FindGroupByName(data.groups, "TEC 1");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(tec_container, nullptr);
  ASSERT_NE(tec0, nullptr);
  ASSERT_NE(tec1, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  // On initial incremental load, "TEC Tracks" defaults collapsed while child
  // TEC sub-tracks keep their default expanded flag and full level depth.
  EXPECT_FALSE(tec_container->expanded);
  EXPECT_EQ(tec0->level_count, kTecDepth);
  EXPECT_EQ(tec1->level_count, kTecDepth);

  // Effective levels: 1 (TEC 0) + 1 (TEC 1) + 4 (XLA Ops) + 2 (XLA TraceMe) = 8
  // -> per_level_cap = 43,750, XLA Ops ~175K (vs ~62K without container check).
  EXPECT_LE(CountGroupEntries(data, *tec0), 45000u);
  EXPECT_LE(CountGroupEntries(data, *tec1), 45000u);
  EXPECT_GT(CountGroupEntries(data, *xla_ops), 140000u);
}

TEST_F(DataProviderTest,
       GlobalCompactionBridgesSingleTecCollapsedStateWhenContainerExpanded) {
  data_provider_.BeginIncrementalLoad(timeline_);
  EventId next_id = 1;

  // Frame 0: standalone single sync TEC track at kThreadNestingLevel.
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "TEC 0", "tec0_op",
                                     /*include_metadata=*/true,
                                     /*heavy=*/false),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));
  const Group* standalone_tec0 =
      FindGroupByName(timeline_.timeline_data().groups, "TEC 0");
  ASSERT_NE(standalone_tec0, nullptr);
  ASSERT_EQ(standalone_tec0->nesting_level, kThreadNestingLevel);
  ASSERT_TRUE(standalone_tec0->expanded);

  // Manually collapse standalone "TEC 0" so only MakeThreadGroupKey is saved.
  ASSERT_TRUE(SetTimelineGroupExpanded(timeline_, "TEC 0", /*expanded=*/false));

  // Frame 1: introduce "TEC 1" so "TEC 0" moves under "TEC Tracks".
  ParsedTraceEvents add_tec1;
  add_tec1.flame_events.push_back(CreateThreadEvent(1, 4, "TEC 1"));
  add_tec1.flame_events.push_back(MakeSpan(
      Phase::kComplete, next_id++, /*pid=*/1, /*tid=*/4, "tec1_op", 0.0, 10.0));
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(add_tec1), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));

  // Expand the "TEC Tracks" container without touching "TEC 0" so compaction
  // must bridge the saved single-TEC collapsed key to kSubTrackNestingLevel.
  ASSERT_TRUE(SetTimelineGroupExpanded(timeline_, kTecTracksGroupName,
                                       /*expanded=*/true));

  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      BuildThreeTrackCompactionBatch(next_id, "TEC 0", "tec0_op",
                                     /*include_metadata=*/false,
                                     /*heavy=*/true, /*start_ts=*/1000.0),
      timeline_, DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* tec_container =
      FindGroupByName(data.groups, kTecTracksGroupName);
  const Group* tec0 = FindGroupByName(data.groups, "TEC 0");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(tec_container, nullptr);
  ASSERT_NE(tec0, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_TRUE(tec_container->expanded);
  EXPECT_EQ(tec0->nesting_level, kSubTrackNestingLevel);
  EXPECT_FALSE(tec0->expanded);
  EXPECT_EQ(tec0->level_count, kCompactionDeepDepth);
  EXPECT_LE(CountGroupEntries(data, *tec0), 50000u);
  EXPECT_GT(CountGroupEntries(data, *xla_ops), 150000u);
}

TEST_F(DataProviderTest, GlobalCompactionMpmdPrunesEmptySiblingTecMetadata) {
  EventId next_id = 1;
  ParsedTraceEvents batch = BuildThreeTrackCompactionBatch(
      next_id, "TEC 0", "tec0_op", /*include_metadata=*/true, /*heavy=*/true);
  batch.mpmd_pipeline_view = true;
  // Metadata-only sibling TEC thread with no events; MPMD view prunes it so
  // "TEC 0" renders standalone and expanded without a "TEC Tracks" container.
  batch.flame_events.push_back(CreateThreadEvent(1, 4, "TEC 1"));

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);
  EXPECT_EQ(FindGroupByName(data.groups, kTecTracksGroupName), nullptr);
  EXPECT_EQ(FindGroupByName(data.groups, "TEC 1"), nullptr);

  const Group* tec0 = FindGroupByName(data.groups, "TEC 0");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  ASSERT_NE(tec0, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  EXPECT_EQ(tec0->nesting_level, kThreadNestingLevel);
  EXPECT_TRUE(tec0->expanded);
  EXPECT_EQ(tec0->level_count, kCompactionDeepDepth);

  // Standalone expanded "TEC 0" retains its full 32-level weight (32 + 4 + 2 =
  // 38 levels) instead of collapsing to weight 1 under a pruned sibling.
  EXPECT_EQ(CountGroupEntries(data, *tec0),
            static_cast<size_t>(kCompactionDeepStacks * kCompactionDeepDepth));
  EXPECT_LT(CountGroupEntries(data, *xla_ops), 70000u);
}

TEST_F(DataProviderTest,
       GlobalCompactionRefetchSyncsEmptyStandaloneTecStateBeforeWeighting) {
  auto build_empty_tec0_overview = [](EventId& next_id) {
    ParsedTraceEvents overview;
    overview.flame_events = {
        CreateProcessEvent(1, "/device:TPU:0"),
        CreateThreadEvent(1, 1, "TEC 0"),
        CreateThreadEvent(1, 2, "XLA Ops"),
        MakeSpan(Phase::kComplete, next_id++, /*pid=*/1, /*tid=*/2, "xla_op",
                 0.0, 10.0),
    };
    return overview;
  };
  auto build_heavy_multi_tec_refetch = [](EventId& next_id) {
    ParsedTraceEvents batch = BuildThreeTrackCompactionBatch(
        next_id, "TEC 0", "tec0_op", /*include_metadata=*/true, /*heavy=*/true);
    batch.flame_events.push_back(CreateThreadEvent(1, 4, "TEC 1"));
    batch.flame_events.push_back(MakeSpan(Phase::kComplete, next_id++,
                                          /*pid=*/1, /*tid=*/4, "tec1_op", 0.0,
                                          10.0));
    return batch;
  };

  auto run_refetch_batch =
      [](DataProvider& provider, Timeline& timeline,
         ParsedTraceEvents batch) -> const FlameChartTimelineData& {
    provider.BeginIncrementalLoad(timeline);
    provider.MarkFinishingIncrementalLoad();
    provider.AppendTraceEventsIncremental(std::move(batch), timeline);
    provider.FinishIncrementalLoad();
    return timeline.timeline_data();
  };

  // Direction A: Overview has an empty expanded standalone "TEC 0" (so
  // ApplyMonotonicLeafGroupHeight skipped recording it). Refetch compaction
  // must sync single-TEC state so "TEC 0" gets full 32-level weight matching
  // the expanded "TEC Tracks" container emitted on flush.
  {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    DataProvider provider;
    EventId next_id = 1;
    IngestSingleIncrementalBatch(provider, timeline,
                                 build_empty_tec0_overview(next_id));
    const Group* initial_tec0 =
        FindGroupByName(timeline.timeline_data().groups, "TEC 0");
    ASSERT_NE(initial_tec0, nullptr);
    ASSERT_TRUE(initial_tec0->is_empty);
    ASSERT_TRUE(initial_tec0->expanded);

    const FlameChartTimelineData& data = run_refetch_batch(
        provider, timeline, build_heavy_multi_tec_refetch(next_id));
    ASSERT_TRUE(provider.last_load_was_refetch());
    ASSERT_TRUE(provider.was_compacted());
    const Group* tec_container =
        FindGroupByName(data.groups, kTecTracksGroupName);
    const Group* tec0 = FindGroupByName(data.groups, "TEC 0");
    const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
    ASSERT_NE(tec_container, nullptr);
    ASSERT_NE(tec0, nullptr);
    ASSERT_NE(xla_ops, nullptr);
    EXPECT_TRUE(tec_container->expanded);
    EXPECT_EQ(
        CountGroupEntries(data, *tec0),
        static_cast<size_t>(kCompactionDeepStacks * kCompactionDeepDepth));
    EXPECT_LT(CountGroupEntries(data, *xla_ops), 70000u);
  }

  // Direction B: After an empty standalone "TEC 0" is recorded as expanded and
  // then collapsed in place, refetch compaction must clear the stale record so
  // "TEC 0" compacts at weight 1 matching the collapsed "TEC Tracks" container.
  {
    ColorPalette palette = ColorPalette::Default();
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    DataProvider provider;
    EventId next_id = 1;
    provider.ProcessTraceEvents(build_empty_tec0_overview(next_id), timeline);
    provider.ProcessTraceEvents(build_empty_tec0_overview(next_id), timeline);
    ASSERT_TRUE(
        SetTimelineGroupExpanded(timeline, "TEC 0", /*expanded=*/false));
    const Group* collapsed_tec0 =
        FindGroupByName(timeline.timeline_data().groups, "TEC 0");
    ASSERT_NE(collapsed_tec0, nullptr);
    ASSERT_TRUE(collapsed_tec0->is_empty);
    ASSERT_FALSE(collapsed_tec0->expanded);

    const FlameChartTimelineData& data = run_refetch_batch(
        provider, timeline, build_heavy_multi_tec_refetch(next_id));
    ASSERT_TRUE(provider.last_load_was_refetch());
    ASSERT_TRUE(provider.was_compacted());
    const Group* tec_container =
        FindGroupByName(data.groups, kTecTracksGroupName);
    const Group* tec0 = FindGroupByName(data.groups, "TEC 0");
    const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
    ASSERT_NE(tec_container, nullptr);
    ASSERT_NE(tec0, nullptr);
    ASSERT_NE(xla_ops, nullptr);
    EXPECT_FALSE(tec_container->expanded);
    EXPECT_LE(CountGroupEntries(data, *tec0), 50000u);
    EXPECT_GT(CountGroupEntries(data, *xla_ops), 150000u);
  }
}

TEST_F(DataProviderTest,
       GlobalCompactionWeightsFirstSortedPidWhenHostArrivesFirst) {
  constexpr int kNumCollapsedPids = 40;
  constexpr int kEventsPerCollapsedPid = 15000;  // 600,000 rects total
  constexpr ProcessId kFirstHostPid = 10;
  constexpr ProcessId kTpuPid = 99;
  constexpr int kXlaOpsDepth = 4;
  constexpr int kXlaOpsStacks = 25000;  // 100,000 rects
  constexpr int kFwNsDepth = 32;
  constexpr int kFwNsStacks = 2000;  // 64,000 rects

  data_provider_.SetDefaultCollapsedTrackNames({"Framework Name Scope"});
  data_provider_.BeginIncrementalLoad(timeline_);

  EventId next_id = 1;
  // Batch 1 arrives from a higher-sort-index Host PID first and flushes, so
  // Host is temporarily the sole (expanded) process on Frame 0.
  ParsedTraceEvents host_first_batch;
  host_first_batch.flame_events.push_back(
      CreateProcessEvent(kFirstHostPid, "host:0 /host:CPU:0"));
  host_first_batch.flame_events.push_back(
      CreateSortIndexMetadataEvent(kProcessSortIndex, kFirstHostPid, 0, "10"));
  host_first_batch.flame_events.push_back(
      CreateThreadEvent(kFirstHostPid, 1, "host_thread_0"));
  AppendSpanSeries(host_first_batch.flame_events, next_id, kFirstHostPid,
                   /*tid=*/1, "host_op", 10);
  next_id += 10;
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(host_first_batch), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  const Group* frame0_host =
      FindGroupByName(timeline_.timeline_data().groups, "host:0 /host:CPU:0");
  ASSERT_NE(frame0_host, nullptr);
  ASSERT_TRUE(frame0_host->expanded);

  // Batch 2 adds 40 dense Host PIDs (sort indices 10..49) and a lower-sort-
  // index device PID (sort index 1) arriving later on the wire.
  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(kNumCollapsedPids * (kEventsPerCollapsedPid + 4) +
                              kXlaOpsDepth * kXlaOpsStacks +
                              kFwNsDepth * kFwNsStacks + 16);
  for (int i = 0; i < kNumCollapsedPids; ++i) {
    const ProcessId pid = kFirstHostPid + i;
    if (i > 0) {
      batch2.flame_events.push_back(
          CreateProcessEvent(pid, absl::StrCat("host:0 /host:CPU:", i)));
      batch2.flame_events.push_back(CreateSortIndexMetadataEvent(
          kProcessSortIndex, pid, 0, absl::StrCat(10 + i)));
      batch2.flame_events.push_back(
          CreateThreadEvent(pid, 1, absl::StrCat("host_thread_", i)));
    }
    AppendSpanSeries(batch2.flame_events, next_id, pid, /*tid=*/1, "host_op",
                     kEventsPerCollapsedPid, /*start_ts=*/100.0);
    next_id += kEventsPerCollapsedPid;
  }
  batch2.flame_events.push_back(CreateProcessEvent(kTpuPid, "/device:TPU:0"));
  batch2.flame_events.push_back(
      CreateSortIndexMetadataEvent(kProcessSortIndex, kTpuPid, 0, "1"));
  batch2.flame_events.push_back(CreateThreadEvent(kTpuPid, 1, "XLA Ops"));
  batch2.flame_events.push_back(
      CreateThreadEvent(kTpuPid, 2, "Framework Name Scope"));
  AppendNestedStacks(batch2.flame_events, next_id, kTpuPid, /*tid=*/1, "xla_op",
                     kXlaOpsStacks, kXlaOpsDepth);
  AppendNestedStacks(batch2.flame_events, next_id, kTpuPid, /*tid=*/2,
                     "fw_scope", kFwNsStacks, kFwNsDepth);

  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* tpu_proc = FindGroupByName(data.groups, "/device:TPU:0");
  const Group* first_host_proc =
      FindGroupByName(data.groups, "host:0 /host:CPU:0");
  const Group* xla_ops = FindGroupByName(data.groups, "XLA Ops");
  const Group* fw_ns = FindGroupByName(data.groups, "Framework Name Scope");
  ASSERT_NE(tpu_proc, nullptr);
  ASSERT_NE(first_host_proc, nullptr);
  ASSERT_NE(xla_ops, nullptr);
  ASSERT_NE(fw_ns, nullptr);
  EXPECT_TRUE(tpu_proc->expanded);
  EXPECT_FALSE(first_host_proc->expanded);
  EXPECT_FALSE(fw_ns->expanded);
  EXPECT_EQ(fw_ns->level_count, kFwNsDepth);

  // Total weight = 12 (expanded TPU:0) + 40 (collapsed hosts) = 52 ->
  // unit_cap = 350,000 / 52 = 6,730, TPU:0 cap = 80,760, XLA Ops ~64,608.
  const size_t tpu_count = CountGroupEntries(data, *tpu_proc);
  const size_t first_host_count = CountGroupEntries(data, *first_host_proc);
  const size_t xla_ops_count = CountGroupEntries(data, *xla_ops);
  EXPECT_GE(xla_ops_count, 50000u);
  EXPECT_LE(first_host_count, 7000u);
  EXPECT_GT(tpu_count, first_host_count * 8);
}

void AppendSingleThreadProcess(std::vector<TraceEvent>& events,
                               EventId& next_id, ProcessId pid,
                               absl::string_view name, uint32_t sort_index,
                               int num_events, Microseconds start_ts = 0.0,
                               bool include_metadata = true) {
  if (include_metadata) {
    events.push_back(CreateProcessEvent(pid, name));
    events.push_back(CreateSortIndexMetadataEvent(kProcessSortIndex, pid, 0,
                                                  absl::StrCat(sort_index)));
    events.push_back(CreateThreadEvent(pid, 1, absl::StrCat("thread_", pid)));
  }
  AppendSpanSeries(events, next_id, pid, /*tid=*/1, "op", num_events, start_ts);
  next_id += num_events;
}

TEST_F(DataProviderTest,
       GlobalCompactionGivesUserExpandedSecondPidExpandedWeight) {
  constexpr int kNumPids = 10;
  constexpr int kExpandedPidEvents = 140000;
  constexpr int kCollapsedPidEvents = 50000;

  data_provider_.BeginIncrementalLoad(timeline_);

  EventId next_id = 1;
  ParsedTraceEvents batch1;
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch1.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, /*num_events=*/1);
  }
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch1), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));

  // Simulate the user manually expanding Process 2 mid-stream.
  const Group* initial_proc2 =
      FindGroupByName(timeline_.timeline_data().groups, "Process 2");
  ASSERT_NE(initial_proc2, nullptr);
  ASSERT_FALSE(initial_proc2->expanded);
  ASSERT_TRUE(
      SetTimelineGroupExpanded(timeline_, "Process 2", /*expanded=*/true));

  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(2 * kExpandedPidEvents +
                              (kNumPids - 2) * kCollapsedPidEvents);
  for (int p = 1; p <= kNumPids; ++p) {
    const int count = (p <= 2) ? kExpandedPidEvents : kCollapsedPidEvents;
    AppendSingleThreadProcess(batch2.flame_events, next_id, p, "", p, count,
                              /*start_ts=*/10.0, /*include_metadata=*/false);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc2 = FindGroupByName(data.groups, "Process 2");
  const Group* proc3 = FindGroupByName(data.groups, "Process 3");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc2, nullptr);
  ASSERT_NE(proc3, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_TRUE(proc2->expanded);
  EXPECT_FALSE(proc3->expanded);

  // Total weight = 12 + 12 + 8 = 32 -> unit_cap = 10,937, expanded cap =
  // 131,244 for both Process 1 (default) and Process 2 (user-expanded).
  const size_t proc1_count = CountGroupEntries(data, *proc1);
  const size_t proc2_count = CountGroupEntries(data, *proc2);
  const size_t proc3_count = CountGroupEntries(data, *proc3);
  EXPECT_GT(proc1_count, 100000u);
  EXPECT_EQ(proc2_count, proc1_count);
  EXPECT_LE(proc3_count, 11500u);
  EXPECT_GT(proc2_count, proc3_count * 8);
}

TEST_F(DataProviderTest,
       GlobalCompactionExpandAllProcessesByDefaultUsesEqualWeighting) {
  constexpr int kNumPids = 10;
  constexpr int kEventsPerPid = 70000;  // 700,000 rects total

  data_provider_.set_expand_all_processes_by_default(true);

  ParsedTraceEvents batch;
  batch.flame_events.reserve(kNumPids * (kEventsPerPid + 3));
  EventId next_id = 1;
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, kEventsPerPid);
  }

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  ASSERT_NE(proc1, nullptr);
  EXPECT_TRUE(proc1->expanded);
  const size_t proc1_count = CountGroupEntries(data, *proc1);
  EXPECT_EQ(proc1_count, 35000u);
  for (int p = 2; p <= kNumPids; ++p) {
    const Group* proc =
        FindGroupByName(data.groups, absl::StrCat("Process ", p));
    ASSERT_NE(proc, nullptr);
    EXPECT_TRUE(proc->expanded);
    EXPECT_EQ(CountGroupEntries(data, *proc), proc1_count);
  }
}

TEST_F(DataProviderTest, GlobalCompactionSkipsMetadataOnlyFirstSortedPid) {
  constexpr int kNumVisiblePids = 10;
  constexpr int kExpandedPidEvents = 210000;
  constexpr int kCollapsedPidEvents = 50000;

  ParsedTraceEvents batch;
  batch.flame_events.reserve(kExpandedPidEvents +
                             (kNumVisiblePids - 1) * kCollapsedPidEvents + 36);
  // Process 0 sorts first but carries only process metadata and no tracks.
  batch.flame_events.push_back(CreateProcessEvent(0, "Metadata Only"));
  batch.flame_events.push_back(
      CreateSortIndexMetadataEvent(kProcessSortIndex, 0, 0, "0"));
  EventId next_id = 1;
  for (int p = 1; p <= kNumVisiblePids; ++p) {
    const int count = (p == 1) ? kExpandedPidEvents : kCollapsedPidEvents;
    AppendSingleThreadProcess(batch.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, count);
  }

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);
  EXPECT_EQ(FindGroupByName(data.groups, "Metadata Only"), nullptr);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc2 = FindGroupByName(data.groups, "Process 2");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc2, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_FALSE(proc2->expanded);

  // Weight = 12 + 9 = 21 -> unit_cap = 16,666, Process 1 cap = 199,992.
  const size_t proc1_count = CountGroupEntries(data, *proc1);
  const size_t proc2_count = CountGroupEntries(data, *proc2);
  EXPECT_GT(proc1_count, 150000u);
  EXPECT_LE(proc2_count, 17000u);
  EXPECT_GT(proc1_count, proc2_count * 8);
}

TEST_F(DataProviderTest, GlobalCompactionSkipsEmptyMpmdFirstSortedPid) {
  constexpr int kNumVisiblePids = 10;
  constexpr int kExpandedPidEvents = 210000;
  constexpr int kCollapsedPidEvents = 50000;

  ParsedTraceEvents batch;
  batch.mpmd_pipeline_view = true;
  batch.flame_events.reserve(kExpandedPidEvents +
                             (kNumVisiblePids - 1) * kCollapsedPidEvents + 36);
  // Ranked MPMD process with only an empty non-primary thread is popped during
  // timeline population, so Process 1 becomes default-expanded.
  batch.flame_events.push_back(CreateProcessEvent(0, "Empty Ranked MPMD"));
  batch.flame_events.push_back(
      CreateSortIndexMetadataEvent(kProcessSortIndex, 0, 0, "0"));
  batch.flame_events.push_back(CreateThreadEvent(0, 1, "Empty Non-Primary"));
  EventId next_id = 1;
  for (int p = 1; p <= kNumVisiblePids; ++p) {
    const int count = (p == 1) ? kExpandedPidEvents : kCollapsedPidEvents;
    AppendSingleThreadProcess(batch.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, count);
  }

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);
  EXPECT_EQ(FindGroupByName(data.groups, "Empty Ranked MPMD"), nullptr);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc2 = FindGroupByName(data.groups, "Process 2");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc2, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_FALSE(proc2->expanded);

  const size_t proc1_count = CountGroupEntries(data, *proc1);
  const size_t proc2_count = CountGroupEntries(data, *proc2);
  EXPECT_GT(proc1_count, 150000u);
  EXPECT_LE(proc2_count, 17000u);
  EXPECT_GT(proc1_count, proc2_count * 8);
}

TEST_F(DataProviderTest, GlobalCompactionSkipsEmptyUnrankedMpmdFirstSortedPid) {
  constexpr uint32_t kUnrankedBase = 1u << 30;
  constexpr int kNumVisiblePids = 10;
  constexpr int kExpandedPidEvents = 210000;
  constexpr int kCollapsedPidEvents = 50000;

  ParsedTraceEvents batch;
  batch.mpmd_pipeline_view = true;
  batch.flame_events.reserve(kExpandedPidEvents +
                             (kNumVisiblePids - 1) * kCollapsedPidEvents + 36);
  // Even an empty primary "XLA Modules" thread is pruned on an unranked MPMD
  // process, so Process 1 becomes default-expanded.
  batch.flame_events.push_back(CreateProcessEvent(0, "Empty Unranked MPMD"));
  batch.flame_events.push_back(CreateSortIndexMetadataEvent(
      kProcessSortIndex, 0, 0, absl::StrCat(kUnrankedBase)));
  batch.flame_events.push_back(CreateThreadEvent(0, 1, "XLA Modules"));
  EventId next_id = 1;
  for (int p = 1; p <= kNumVisiblePids; ++p) {
    const int count = (p == 1) ? kExpandedPidEvents : kCollapsedPidEvents;
    AppendSingleThreadProcess(batch.flame_events, next_id, p,
                              absl::StrCat("Process ", p), kUnrankedBase + p,
                              count);
  }

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);
  EXPECT_EQ(FindGroupByName(data.groups, "Empty Unranked MPMD"), nullptr);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc2 = FindGroupByName(data.groups, "Process 2");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc2, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_FALSE(proc2->expanded);

  const size_t proc1_count = CountGroupEntries(data, *proc1);
  const size_t proc2_count = CountGroupEntries(data, *proc2);
  EXPECT_GT(proc1_count, 150000u);
  EXPECT_LE(proc2_count, 17000u);
  EXPECT_GT(proc1_count, proc2_count * 8);
}

TEST_F(DataProviderTest,
       GlobalCompactionUsesUniformWeightWhenAllProcessesCollapsed) {
  constexpr int kNumPids = 10;
  constexpr int kEventsPerPid = 70000;

  data_provider_.BeginIncrementalLoad(timeline_);
  EventId next_id = 1;
  ParsedTraceEvents batch1;
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch1.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, /*num_events=*/1);
  }
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch1), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  ASSERT_TRUE(
      SetTimelineGroupExpanded(timeline_, "Process 1", /*expanded=*/false));

  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(kNumPids * kEventsPerPid);
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch2.flame_events, next_id, p, "", p,
                              kEventsPerPid, /*start_ts=*/10.0,
                              /*include_metadata=*/false);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  ASSERT_NE(proc1, nullptr);
  EXPECT_FALSE(proc1->expanded);
  const size_t proc1_count = CountGroupEntries(data, *proc1);
  EXPECT_GE(proc1_count, 30000u);
  EXPECT_LE(proc1_count, 35000u);
  for (int p = 2; p <= kNumPids; ++p) {
    const Group* proc =
        FindGroupByName(data.groups, absl::StrCat("Process ", p));
    ASSERT_NE(proc, nullptr);
    EXPECT_FALSE(proc->expanded);
    EXPECT_EQ(CountGroupEntries(data, *proc), proc1_count);
  }
}

TEST_F(DataProviderTest,
       GlobalCompactionExpandAllProcessesAppliesWeightOnManualCollapse) {
  constexpr int kNumPids = 10;
  constexpr int kEventsPerPid = 70000;

  data_provider_.set_expand_all_processes_by_default(true);
  data_provider_.BeginIncrementalLoad(timeline_);
  EventId next_id = 1;
  ParsedTraceEvents batch1;
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch1.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, /*num_events=*/1);
  }
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch1), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  ASSERT_TRUE(
      SetTimelineGroupExpanded(timeline_, "Process 10", /*expanded=*/false));

  ParsedTraceEvents batch2;
  batch2.flame_events.reserve(kNumPids * kEventsPerPid);
  for (int p = 1; p <= kNumPids; ++p) {
    AppendSingleThreadProcess(batch2.flame_events, next_id, p, "", p,
                              kEventsPerPid, /*start_ts=*/10.0,
                              /*include_metadata=*/false);
  }
  data_provider_.MarkFinishingIncrementalLoad();
  ASSERT_TRUE(data_provider_.AppendTraceEventsIncremental(
      std::move(batch2), timeline_,
      DataProvider::TimelineFlushMode::kAutoFlush));
  data_provider_.FinishIncrementalLoad();

  const FlameChartTimelineData& data = timeline_.timeline_data();
  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc10 = FindGroupByName(data.groups, "Process 10");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc10, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_FALSE(proc10->expanded);

  // Weight = 9 * 12 + 1 = 109 -> unit_cap = 3,211, expanded cap = 38,532.
  const size_t proc1_count = CountGroupEntries(data, *proc1);
  const size_t proc10_count = CountGroupEntries(data, *proc10);
  EXPECT_GE(proc1_count, 30000u);
  EXPECT_LE(proc1_count, 39000u);
  EXPECT_LE(proc10_count, 3500u);
  EXPECT_GT(proc1_count, proc10_count * 8);
  for (int p = 2; p < kNumPids; ++p) {
    const Group* proc =
        FindGroupByName(data.groups, absl::StrCat("Process ", p));
    ASSERT_NE(proc, nullptr);
    EXPECT_TRUE(proc->expanded);
    EXPECT_EQ(CountGroupEntries(data, *proc), proc1_count);
  }
}

TEST_F(DataProviderTest, GlobalCompactionRedistributesSmallExpandedPidSurplus) {
  constexpr int kNumPids = 10;
  constexpr int kSmallExpandedEvents = 5000;
  constexpr int kCollapsedPidEvents = 70000;

  ParsedTraceEvents batch;
  batch.flame_events.reserve(kSmallExpandedEvents +
                             (kNumPids - 1) * kCollapsedPidEvents + 32);
  EventId next_id = 1;
  for (int p = 1; p <= kNumPids; ++p) {
    const int count = (p == 1) ? kSmallExpandedEvents : kCollapsedPidEvents;
    AppendSingleThreadProcess(batch.flame_events, next_id, p,
                              absl::StrCat("Process ", p), p, count);
  }

  const FlameChartTimelineData& data =
      IngestSingleIncrementalBatch(data_provider_, timeline_, std::move(batch));

  EXPECT_TRUE(data_provider_.was_compacted());
  EXPECT_LE(data.entry_start_times.size(), 350000u);

  const Group* proc1 = FindGroupByName(data.groups, "Process 1");
  const Group* proc2 = FindGroupByName(data.groups, "Process 2");
  ASSERT_NE(proc1, nullptr);
  ASSERT_NE(proc2, nullptr);
  EXPECT_TRUE(proc1->expanded);
  EXPECT_FALSE(proc2->expanded);

  // Process 1 stays uncompacted at 5,000 rects; remaining 345,000 splits evenly
  // across the 9 collapsed processes (38,333 each vs 16,666 without surplus).
  EXPECT_EQ(CountGroupEntries(data, *proc1),
            static_cast<size_t>(kSmallExpandedEvents));
  const size_t proc2_count = CountGroupEntries(data, *proc2);
  EXPECT_GE(proc2_count, 33000u);
  EXPECT_LE(proc2_count, 38500u);
  for (int p = 3; p <= kNumPids; ++p) {
    const Group* proc =
        FindGroupByName(data.groups, absl::StrCat("Process ", p));
    ASSERT_NE(proc, nullptr);
    EXPECT_FALSE(proc->expanded);
    EXPECT_EQ(CountGroupEntries(data, *proc), proc2_count);
  }
}

TEST_F(DataProviderTest, ProcessTraceEventsExpandsProcessesToFillViewport) {
  // Each process has 1 single-level thread: 36 + 4 + 19 = 59 px.
  // Two processes: 59 + 7 + 59 = 125 px <= 140 px; three: 191 px > 140 px.
  ParsedTraceEvents parsed;
  for (int p = 1; p <= 3; ++p) {
    parsed.flame_events.push_back(
        {.ph = Phase::kMetadata,
         .pid = static_cast<ProcessId>(p),
         .name = "process_name",
         .args = {{"name", absl::StrCat("Process ", p)}}});
    parsed.flame_events.push_back({.ph = Phase::kComplete,
                                   .pid = static_cast<ProcessId>(p),
                                   .tid = 1,
                                   .name = "ev",
                                   .ts = 10.0,
                                   .dur = 5.0});
  }
  timeline_.set_tracks_window_height_for_test(140.0f);

  data_provider_.ProcessTraceEvents(parsed, timeline_);

  const auto& groups = timeline_.timeline_data().groups;
  ASSERT_EQ(groups.size(), 6u);
  EXPECT_TRUE(groups[0].expanded);
  EXPECT_TRUE(groups[2].expanded);
  EXPECT_FALSE(groups[4].expanded);

  // A subsequent reload (e.g., zoom refetch) does not auto-expand collapsed
  // processes even if the viewport grows.
  timeline_.set_tracks_window_height_for_test(500.0f);
  data_provider_.ProcessTraceEvents(parsed, timeline_);
  EXPECT_FALSE(timeline_.timeline_data().groups[4].expanded);
}
}  // namespace
}  // namespace traceviewer
