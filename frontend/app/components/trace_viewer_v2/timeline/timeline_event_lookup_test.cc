// Tests for the event lookup in timeline_event_lookup.cc.

#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

struct TestEvent {
  std::string name;
  Microseconds start_us = 0.0;
  Microseconds duration_us = 0.0;
  uint16_t level = 0;
};

// Returns an expanded track of one level.
Group MakeTrack(std::string name, int level, ProcessId pid) {
  return {.name = std::move(name),
          .start_level = level,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
          .level_count = 1,
          .pid = pid};
}

// Builds data with three tracks of one level each: "XLA Ops" of process 1 on
// level 0, "XLA Ops" of process 2 on level 1 and "Steps" of process 2 on level
// 2. `events` must be sorted by level, then by start time.
FlameChartTimelineData MakeData(const std::vector<TestEvent>& events) {
  FlameChartTimelineData data;
  data.groups = {MakeTrack("XLA Ops", /*level=*/0, /*pid=*/1),
                 MakeTrack("XLA Ops", /*level=*/1, /*pid=*/2),
                 MakeTrack("Steps", /*level=*/2, /*pid=*/2)};
  data.level_offsets.assign(/*total_levels=*/3 + 1, 0);
  for (const TestEvent& event : events) {
    data.level_event_indices.push_back(
        static_cast<int>(data.entry_names.size()));
    data.entry_names.push_back(event.name);
    data.entry_start_times.push_back(event.start_us);
    data.entry_total_times.push_back(event.duration_us);
    data.entry_levels.push_back(event.level);
    for (size_t level = event.level + 1; level < data.level_offsets.size();
         ++level) {
      ++data.level_offsets[level];
    }
  }
  return data;
}

TEST(FindEventByIdentityTest, FindsEventWithNameStartAndDuration) {
  const FlameChartTimelineData data =
      MakeData({{"fusion.1", 10.0, 2.0}, {"fusion.2", 20.0, 2.0}});

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.2", .start_us = 20.0, .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kFound);
  EXPECT_EQ(result.event_index, 1);
}

TEST(FindEventByIdentityTest, DoesNotFindEventWithOtherNameStartOrDuration) {
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0}});

  const EventLookupResult other_name = FindEventByIdentity(
      data, {.name = "fusion.2", .start_us = 10.0, .duration_us = 2.0});
  const EventLookupResult other_start = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 11.0, .duration_us = 2.0});
  const EventLookupResult other_duration = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 3.0});

  EXPECT_EQ(other_name.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(other_name.event_index, -1);
  EXPECT_EQ(other_start.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(other_duration.status, EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, DoesNotFindEventThatIsOnlyCloseByDefault) {
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0}});
  const EventIdentity half_a_nanosecond_later = {
      .name = "fusion.1", .start_us = 10.0005, .duration_us = 2.0};

  const EventLookupResult by_default =
      FindEventByIdentity(data, half_a_nanosecond_later);
  const EventLookupResult within_a_nanosecond =
      FindEventByIdentity(data, half_a_nanosecond_later, /*tolerance_us=*/1e-3);

  EXPECT_EQ(by_default.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(within_a_nanosecond.status, EventLookupStatus::kFound);
  EXPECT_EQ(within_a_nanosecond.event_index, 0);
}

TEST(FindEventByIdentityTest, FindsExactMatchAmongEventsWithinTolerance) {
  // Two runs of the same op that are closer than the tolerance.
  const FlameChartTimelineData data =
      MakeData({{"fusion.1", 10.0, 0.2}, {"fusion.1", 10.5, 0.2}});

  const EventLookupResult first = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 0.2},
      /*tolerance_us=*/1.0);
  const EventLookupResult second = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.5, .duration_us = 0.2},
      /*tolerance_us=*/1.0);

  EXPECT_EQ(first.status, EventLookupStatus::kFound);
  EXPECT_EQ(first.event_index, 0);
  EXPECT_EQ(second.status, EventLookupStatus::kFound);
  EXPECT_EQ(second.event_index, 1);
}

TEST(FindEventByIdentityTest, IsAmbiguousBetweenEventsWithinTolerance) {
  const FlameChartTimelineData data =
      MakeData({{"fusion.1", 10.0, 0.2}, {"fusion.1", 10.5, 0.2}});

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.25, .duration_us = 0.2},
      /*tolerance_us=*/1.0);

  EXPECT_EQ(result.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(result.event_index, -1);
}

TEST(FindEventByIdentityTest, IsAmbiguousBetweenSameEventsOnTwoTracks) {
  const FlameChartTimelineData data = MakeData(
      {{"fusion.1", 10.0, 2.0, /*level=*/0}, {"fusion.1", 10.0, 2.0, 1}});

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(result.event_index, -1);
}

TEST(FindEventByIdentityTest, FindsEventOfProcessAndTrack) {
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0, 0},
                                                {"fusion.1", 10.0, 2.0, 1},
                                                {"fusion.1", 10.0, 2.0, 2}});

  const EventLookupResult in_process_1 = FindEventByIdentity(
      data,
      {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0, .pid = 1});
  const EventLookupResult on_steps_track =
      FindEventByIdentity(data, {.name = "fusion.1",
                                 .start_us = 10.0,
                                 .duration_us = 2.0,
                                 .track_name = "Steps"});
  const EventLookupResult on_xla_ops_track_of_process_2 =
      FindEventByIdentity(data, {.name = "fusion.1",
                                 .start_us = 10.0,
                                 .duration_us = 2.0,
                                 .pid = 2,
                                 .track_name = "XLA Ops"});

  EXPECT_EQ(in_process_1.status, EventLookupStatus::kFound);
  EXPECT_EQ(in_process_1.event_index, 0);
  EXPECT_EQ(on_steps_track.status, EventLookupStatus::kFound);
  EXPECT_EQ(on_steps_track.event_index, 2);
  EXPECT_EQ(on_xla_ops_track_of_process_2.status, EventLookupStatus::kFound);
  EXPECT_EQ(on_xla_ops_track_of_process_2.event_index, 1);
}

TEST(FindEventByIdentityTest, DoesNotFindEventOfOtherProcessOrTrack) {
  // The only event with this name and time is on "XLA Ops" of process 1.
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0, 0}});

  const EventLookupResult in_process_2 = FindEventByIdentity(
      data,
      {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0, .pid = 2});
  const EventLookupResult on_steps_track =
      FindEventByIdentity(data, {.name = "fusion.1",
                                 .start_us = 10.0,
                                 .duration_us = 2.0,
                                 .track_name = "Steps"});

  EXPECT_EQ(in_process_2.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(on_steps_track.status, EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, FindsEventByNamesThatAnnotationsCut) {
  const std::string long_name(kMaxStoredNameBytes + 100, 'x');
  // The 2-byte character at the limit is dropped as a whole.
  const std::string accented_name =
      std::string(kMaxStoredNameBytes - 1, 'y') + "\u00e9 tail";
  const std::string long_track(kMaxStoredNameBytes + 1, 't');
  FlameChartTimelineData data =
      MakeData({{long_name, 10.0, 2.0}, {accented_name, 20.0, 2.0}});
  data.groups[0].name = long_track;

  EXPECT_EQ(FindEventByIdentity(
                data, {.name = long_name.substr(0, kMaxStoredNameBytes),
                       .start_us = 10.0,
                       .duration_us = 2.0})
                .event_index,
            0);
  EXPECT_EQ(FindEventByIdentity(
                data, {.name = accented_name.substr(0, kMaxStoredNameBytes - 1),
                       .start_us = 20.0,
                       .duration_us = 2.0,
                       .track_name = long_track.substr(0, kMaxStoredNameBytes)})
                .event_index,
            1);
}

TEST(FindEventByIdentityTest, DoesNotFindEventByShorterStartOfItsName) {
  const std::string long_name(kMaxStoredNameBytes + 100, 'x');
  const FlameChartTimelineData data =
      MakeData({{"fusion.12", 10.0, 2.0}, {long_name, 20.0, 2.0}});

  EXPECT_EQ(
      FindEventByIdentity(
          data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0})
          .status,
      EventLookupStatus::kNotFound);
  EXPECT_EQ(FindEventByIdentity(
                data, {.name = long_name.substr(0, kMaxStoredNameBytes - 1),
                       .start_us = 20.0,
                       .duration_us = 2.0})
                .status,
            EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, FindsEventAtLargeTimestamp) {
  // The default tolerance is smaller than the spacing of doubles here.
  constexpr Microseconds kStartUs = 1e12;
  const FlameChartTimelineData data = MakeData(
      {{"fusion.1", kStartUs - 1.0, 0.5}, {"fusion.1", kStartUs, 0.5}});

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = kStartUs, .duration_us = 0.5});

  EXPECT_EQ(result.status, EventLookupStatus::kFound);
  EXPECT_EQ(result.event_index, 1);
}

TEST(FindEventByIdentityTest, MatchesMarkerAndInstantDurationsByKind) {
  constexpr Microseconds kNoDuration =
      std::numeric_limits<Microseconds>::quiet_NaN();
  const FlameChartTimelineData data = MakeData({{"marker", 10.0, kNoDuration},
                                                {"instant", 20.0, -1.0},
                                                {"op", 30.0, 2.0}});

  const EventLookupResult marker = FindEventByIdentity(
      data, {.name = "marker", .start_us = 10.0, .duration_us = kNoDuration});
  const EventLookupResult instant = FindEventByIdentity(
      data, {.name = "instant", .start_us = 20.0, .duration_us = 0.0});
  const EventLookupResult op_as_marker = FindEventByIdentity(
      data, {.name = "op", .start_us = 30.0, .duration_us = kNoDuration});
  const EventLookupResult op_as_instant = FindEventByIdentity(
      data, {.name = "op", .start_us = 30.0, .duration_us = 0.0});

  EXPECT_EQ(marker.status, EventLookupStatus::kFound);
  EXPECT_EQ(marker.event_index, 0);
  EXPECT_EQ(instant.status, EventLookupStatus::kFound);
  EXPECT_EQ(instant.event_index, 1);
  EXPECT_EQ(op_as_marker.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(op_as_instant.status, EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, DoesNotFindEventWithoutDuration) {
  FlameChartTimelineData data =
      MakeData({{"fusion.1", 10.0, 2.0}, {"fusion.2", 20.0, 0.0}});
  // Leaves the second event without a duration. Querying with duration 0.0
  // matches `EntryTotalUs`'s out-of-range fallback so this fails without the
  // `TimedEventCount()` guards in `FindEventByIdentity` and
  // `MatchesEventIdentity`.
  data.entry_total_times.pop_back();

  const EventIdentity instant_id = {
      .name = "fusion.2", .start_us = 20.0, .duration_us = 0.0};
  EXPECT_EQ(FindEventByIdentity(data, instant_id).status,
            EventLookupStatus::kNotFound);
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/1, instant_id));
}

TEST(FindEventByIdentityTest, DoesNotSearchForStartThatIsNotFinite) {
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0}});

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1",
             .start_us = std::numeric_limits<Microseconds>::quiet_NaN(),
             .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, DoesNotSearchLevelsThatAreNotSorted) {
  FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0}});
  data.all_levels_start_sorted = false;

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kNotFound);
}

TEST(FindEventByIdentityTest, IsAmbiguousNextToBurstOfEventsAtTheSameTime) {
  // More instant events at the time of the op than are compared one by one.
  std::vector<TestEvent> events(65, TestEvent{"tick", 10.0, 0.0, /*level=*/0});
  events.push_back({"fusion.1", 10.0, 2.0, /*level=*/1});
  const FlameChartTimelineData data = MakeData(events);

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(result.event_index, -1);
  EXPECT_EQ(result.first_match_index, 65);
  EXPECT_TRUE(result.exact_candidates_truncated);
}

TEST(FindEventByIdentityTest,
     FindsUniqueExactMatchInDenseNonOverlappingToleranceWindow) {
  // 80 non-overlapping 0.01us events inside a 1.0us tolerance window around
  // start_us = 10.40, with only one event matching start_us = 10.40 exactly.
  std::vector<TestEvent> events;
  events.reserve(80);
  for (int i = 0; i < 80; ++i) {
    events.push_back(TestEvent{
        i == 40 ? "target.op" : "other.op",
        10.0 + i * 0.01,
        0.005,
        /*level=*/0,
    });
  }
  const FlameChartTimelineData data = MakeData(events);

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "target.op", .start_us = 10.40, .duration_us = 0.005},
      /*tolerance_us=*/1.0);
  EXPECT_EQ(result.status, EventLookupStatus::kFound);
  EXPECT_EQ(result.event_index, 40);
  EXPECT_EQ(result.first_match_index, 40);
}

TEST(FindEventByIdentityTest,
     PopulatesFirstMatchIndexForMatchingBurstAtSameTimestamp) {
  std::vector<TestEvent> events(65, TestEvent{"tick", 10.0, 0.0, /*level=*/0});
  const FlameChartTimelineData data = MakeData(events);

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "tick", .start_us = 10.0, .duration_us = 0.0});
  EXPECT_EQ(result.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(result.event_index, -1);
  EXPECT_EQ(result.first_match_index, 0);
}

TEST(FindEventByIdentityTest,
     TruncatesDenseNearWindowAndZeroToleranceBurstsAtCap) {
  // 80 non-overlapping 0.01us events across [10.00, 10.79] inside a 1.0us
  // tolerance window: index 0 is "early.op" (outside the right-clamped 64-event
  // window [16, 80)), and index 20 is "near.op" (inside the clamped window).
  std::vector<TestEvent> dense;
  dense.reserve(80);
  for (int i = 0; i < 80; ++i) {
    const std::string name =
        i == 0 ? "early.op" : (i == 20 ? "near.op" : "other.op");
    dense.push_back(TestEvent{name, 10.0 + i * 0.01, 0.005, /*level=*/0});
  }
  const FlameChartTimelineData dense_data = MakeData(dense);

  // Querying near the right end (10.795, no exact match) clamps the 64-event
  // slice to [16, 80), finding "near.op" (index 20) as `first_match_index`
  // while still returning kAmbiguous because `exceeded_near_limit` is true.
  const EventLookupResult near_in_window = FindEventByIdentity(
      dense_data, {.name = "near.op", .start_us = 10.795, .duration_us = 0.005},
      /*tolerance_us=*/1.0);
  EXPECT_EQ(near_in_window.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(near_in_window.event_index, -1);
  EXPECT_EQ(near_in_window.first_match_index, 20);
  EXPECT_FALSE(near_in_window.exact_candidates_truncated);
  EXPECT_TRUE(near_in_window.near_candidates_truncated);

  // "early.op" at index 0 lies outside [16, 80), so first_match_index is -1.
  const EventLookupResult near_outside_window = FindEventByIdentity(
      dense_data,
      {.name = "early.op", .start_us = 10.795, .duration_us = 0.005},
      /*tolerance_us=*/1.0);
  EXPECT_EQ(near_outside_window.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(near_outside_window.event_index, -1);
  EXPECT_EQ(near_outside_window.first_match_index, -1);

  // Zero-tolerance burst truncation: 64 non-matching events followed by a match
  // at index 64 caps inspection at 64 candidates (`first_match_index == -1`).
  std::vector<TestEvent> zero_tol_burst(
      64, TestEvent{"tick", 10.0, 0.0, /*level=*/0});
  zero_tol_burst.push_back(TestEvent{"late.op", 10.0, 0.0, /*level=*/0});
  const FlameChartTimelineData burst_data = MakeData(zero_tol_burst);

  const EventLookupResult zero_tol_truncated = FindEventByIdentity(
      burst_data, {.name = "late.op", .start_us = 10.0, .duration_us = 0.0},
      /*tolerance_us=*/0.0);
  EXPECT_EQ(zero_tol_truncated.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(zero_tol_truncated.event_index, -1);
  EXPECT_EQ(zero_tol_truncated.first_match_index, -1);
  EXPECT_TRUE(zero_tol_truncated.exact_candidates_truncated);
}

TEST(FindEventByIdentityTest, PreservesFirstMatchIndexAcrossOutcomes) {
  // Near match at index 0, followed by two exact matches at indices 1 and 2.
  const FlameChartTimelineData data = MakeData({
      {"fusion.1", 10.0 + 0.5 * kEventIdentityToleranceUs, 2.0, /*level=*/0},
      {"fusion.1", 10.0, 2.0, /*level=*/1},
      {"fusion.1", 10.0, 2.0, /*level=*/2},
  });

  const EventLookupResult ambiguous_exact = FindEventByIdentity(
      data, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0});
  EXPECT_EQ(ambiguous_exact.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(ambiguous_exact.event_index, -1);
  // Exact match (index 1) takes precedence over earlier near match (index 0).
  EXPECT_EQ(ambiguous_exact.first_match_index, 1);

  const FlameChartTimelineData near_only = MakeData({
      {"fusion.1", 10.0 + 0.25 * kEventIdentityToleranceUs, 2.0, /*level=*/0},
      {"fusion.1", 10.0 + 0.5 * kEventIdentityToleranceUs, 2.0, /*level=*/1},
  });
  const EventLookupResult ambiguous_near = FindEventByIdentity(
      near_only, {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0});
  EXPECT_EQ(ambiguous_near.status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(ambiguous_near.event_index, -1);
  EXPECT_EQ(ambiguous_near.first_match_index, 0);
  EXPECT_FALSE(ambiguous_near.exact_candidates_truncated);
  EXPECT_FALSE(ambiguous_near.near_candidates_truncated);

  const EventLookupResult missing = FindEventByIdentity(
      data, {.name = "missing", .start_us = 10.0, .duration_us = 2.0});
  EXPECT_EQ(missing.status, EventLookupStatus::kNotFound);
  EXPECT_EQ(missing.event_index, -1);
  EXPECT_EQ(missing.first_match_index, -1);
}

TEST(FindEventByIdentityTest, HandlesZeroAndInvalidToleranceConsistently) {
  const FlameChartTimelineData data = MakeData({
      {"fusion.1", 10.0, 2.0, /*level=*/0},
      {"fusion.2", 10.0 + 1e-9, 2.0, /*level=*/0},
  });
  const EventIdentity exact_id = {
      .name = "fusion.1", .start_us = 10.0, .duration_us = 2.0};
  const EventIdentity near_id = {
      .name = "fusion.2", .start_us = 10.0, .duration_us = 2.0};

  // Zero tolerance finds exact matches and excludes near matches.
  const EventLookupResult zero_exact =
      FindEventByIdentity(data, exact_id, /*tolerance_us=*/0.0);
  EXPECT_EQ(zero_exact.status, EventLookupStatus::kFound);
  EXPECT_EQ(zero_exact.event_index, 0);
  EXPECT_EQ(zero_exact.first_match_index, 0);
  EXPECT_TRUE(MatchesEventIdentity(data, /*event_index=*/0, exact_id,
                                   /*tolerance_us=*/0.0));

  const EventLookupResult zero_near =
      FindEventByIdentity(data, near_id, /*tolerance_us=*/0.0);
  EXPECT_EQ(zero_near.status, EventLookupStatus::kNotFound);
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/1, near_id,
                                    /*tolerance_us=*/0.0));

  // Negative and non-finite tolerances are rejected by both functions.
  for (const Microseconds bad_tol :
       {-1.0, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()}) {
    EXPECT_EQ(FindEventByIdentity(data, exact_id, bad_tol).status,
              EventLookupStatus::kNotFound);
    EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/0, exact_id,
                                      bad_tol));
  }
  const EventIdentity inf_start = {
      .name = "fusion.1",
      .start_us = std::numeric_limits<double>::infinity(),
      .duration_us = 2.0};
  EXPECT_EQ(FindEventByIdentity(data, inf_start).status,
            EventLookupStatus::kNotFound);
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/0, inf_start));
}

TEST(FindEventByIdentityTest, FindsEventOnLevelsStoredInEventOrder) {
  FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0, 0},
                                          {"fusion.2", 20.0, 2.0, 0},
                                          {"fusion.3", 5.0, 2.0, 1}});
  // Without this list, the events of a level are those between its offsets.
  data.level_event_indices.clear();

  const EventLookupResult result = FindEventByIdentity(
      data, {.name = "fusion.3", .start_us = 5.0, .duration_us = 2.0});

  EXPECT_EQ(result.status, EventLookupStatus::kFound);
  EXPECT_EQ(result.event_index, 2);
}

TEST(MatchesEventIdentityTest, MatchesOnlyEventWithIdentity) {
  const FlameChartTimelineData data =
      MakeData({{"fusion.1", 10.0, 2.0}, {"fusion.2", 20.0, 2.0}});
  const EventIdentity identity = {
      .name = "fusion.2", .start_us = 20.0, .duration_us = 2.0};

  EXPECT_TRUE(MatchesEventIdentity(data, /*event_index=*/1, identity));
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/0, identity));
}

TEST(MatchesEventIdentityTest, DoesNotMatchIndexOutOfRange) {
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0}});
  const EventIdentity identity = {
      .name = "fusion.1", .start_us = 10.0, .duration_us = 2.0};

  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/-1, identity));
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/1, identity));
}

TEST(MatchesEventIdentityTest, DoesNotMatchEventOfOtherProcessOrTrack) {
  // The event is on "XLA Ops" of process 1.
  const FlameChartTimelineData data = MakeData({{"fusion.1", 10.0, 2.0, 0}});

  EXPECT_TRUE(MatchesEventIdentity(data, /*event_index=*/0,
                                   {.name = "fusion.1",
                                    .start_us = 10.0,
                                    .duration_us = 2.0,
                                    .pid = 1,
                                    .track_name = "XLA Ops"}));
  EXPECT_FALSE(MatchesEventIdentity(
      data, /*event_index=*/0,
      {.name = "fusion.1", .start_us = 10.0, .duration_us = 2.0, .pid = 2}));
  EXPECT_FALSE(MatchesEventIdentity(data, /*event_index=*/0,
                                    {.name = "fusion.1",
                                     .start_us = 10.0,
                                     .duration_us = 2.0,
                                     .track_name = "Steps"}));
}

class RevealEventTest : public ::testing::Test {
 protected:
  // Loads `events`, see MakeData(), and shows the time range [0, 100].
  void LoadEvents(const std::vector<TestEvent>& events) {
    timeline_.SetTimelineData(MakeData(events));
    timeline_.set_data_time_range({0.0, 100.0});
    timeline_.SetVisibleRange({0.0, 100.0});
  }

  ColorPalette palette_ = ColorPalette::Default();
  Timeline timeline_{palette_};
};

TEST_F(RevealEventTest, SelectsEventWithIdentity) {
  LoadEvents({{"fusion.1", 10.0, 2.0}, {"fusion.2", 20.0, 2.0}});
  const EventIdentity identity = {
      .name = "fusion.2", .start_us = 20.0, .duration_us = 2.0};

  const EventLookupStatus status = timeline_.RevealEventByIdentity(identity);

  EXPECT_EQ(status, EventLookupStatus::kFound);
  EXPECT_EQ(timeline_.selected_event_index(), 1);
}

TEST_F(RevealEventTest, KeepsSelectionWithoutWarningIfNoEventHasIdentity) {
  LoadEvents({{"fusion.1", 10.0, 2.0}});
  timeline_.set_selected_event_index_for_test(0);
  const EventIdentity identity = {
      .name = "fusion.2", .start_us = 20.0, .duration_us = 2.0};

  const EventLookupStatus status = timeline_.RevealEventByIdentity(identity);

  EXPECT_EQ(status, EventLookupStatus::kNotFound);
  EXPECT_EQ(timeline_.selected_event_index(), 0);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, SelectsNoneOfSeveralEventsWithIdentity) {
  LoadEvents(
      {{"fusion.1", 10.0, 2.0, /*level=*/0}, {"fusion.1", 10.0, 2.0, 1}});
  const EventIdentity identity = {
      .name = "fusion.1", .start_us = 10.0, .duration_us = 2.0};

  const EventLookupStatus status = timeline_.RevealEventByIdentity(identity);

  EXPECT_EQ(status, EventLookupStatus::kAmbiguous);
  EXPECT_EQ(timeline_.selected_event_index(), -1);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, SelectsEventOfProcessAmongEventsWithIdentity) {
  LoadEvents(
      {{"fusion.1", 10.0, 2.0, /*level=*/0}, {"fusion.1", 10.0, 2.0, 1}});
  const EventIdentity identity = {
      .name = "fusion.1", .start_us = 10.0, .duration_us = 2.0, .pid = 2};

  const EventLookupStatus status = timeline_.RevealEventByIdentity(identity);

  EXPECT_EQ(status, EventLookupStatus::kFound);
  EXPECT_EQ(timeline_.selected_event_index(), 1);
}

TEST_F(RevealEventTest, WithStaleIndexSelectsExactMatchOfTwoCloseEvents) {
  // Two runs of the same op that are closer than a microsecond.
  LoadEvents({{"fusion.1", 10.0, 0.2}, {"fusion.1", 10.5, 0.2}});

  timeline_.RevealEvent(/*index=*/-1, "fusion.1", /*start_us=*/10.5,
                        /*duration_us=*/0.2);

  EXPECT_EQ(timeline_.selected_event_index(), 1);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, WithStaleIndexSelectsFirstMatchOnLegacyTie) {
  LoadEvents(
      {{"fusion.1", 10.0, 2.0, /*level=*/0}, {"fusion.1", 10.0, 2.0, 1}});

  timeline_.RevealEvent(/*index=*/-1, "fusion.1", /*start_us=*/10.0,
                        /*duration_us=*/2.0);

  EXPECT_EQ(timeline_.selected_event_index(), 0);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, WithIndexSelectsThatOneOfSeveralEventsWithIdentity) {
  LoadEvents(
      {{"fusion.1", 10.0, 2.0, /*level=*/0}, {"fusion.1", 10.0, 2.0, 1}});

  timeline_.RevealEvent(/*index=*/1, "fusion.1", /*start_us=*/10.0,
                        /*duration_us=*/2.0);

  EXPECT_EQ(timeline_.selected_event_index(), 1);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, WithStaleIndexFindsEventAlongsideDenseBurstLevel) {
  // 70 short events within 1 us on level 0 (exceeding kMaxCandidatesPerLevel),
  // plus the unique target event on level 1 and another target on level 0 that
  // starts before the burst.
  std::vector<TestEvent> events;
  events.reserve(72);
  events.push_back({"same_level_op", 10.0, 0.01, /*level=*/0});
  for (int i = 1; i <= 70; ++i) {
    events.push_back({"tick", 10.0 + i * 0.01, 0.005, /*level=*/0});
  }
  events.push_back({"other_level_op", 10.2, 2.0, /*level=*/1});
  LoadEvents(events);

  timeline_.RevealEvent(/*index=*/-1, "other_level_op", /*start_us=*/10.2,
                        /*duration_us=*/2.0);
  EXPECT_EQ(timeline_.selected_event_index(), 71);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");

  // No event starts at 10.7505, and the 64 events closest to it leave out the
  // target at 10.0, so only the wide-window fallback finds this near match.
  timeline_.RevealEvent(/*index=*/-1, "same_level_op", /*start_us=*/10.7505,
                        /*duration_us=*/0.01);
  EXPECT_EQ(timeline_.selected_event_index(), 0);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest,
       WithStaleIndexFallbackFindsExactMatchAfterDenseEarlierEvents) {
  // 5000 earlier events within 1 us (exceeding the fallback cap) and 65 "tick"
  // events at 10.5 (exceeding kMaxCandidatesPerLevel) precede the exact match.
  std::vector<TestEvent> events;
  events.reserve(5066);
  for (int i = 0; i < 5000; ++i) {
    events.push_back({"earlier", 9.6 + i * 0.0001, 0.0, /*level=*/0});
  }
  for (int i = 0; i < 65; ++i) {
    events.push_back({"tick", 10.5, 0.0, /*level=*/0});
  }
  events.push_back({"target.op", 10.5, 0.2, /*level=*/0});
  LoadEvents(events);

  timeline_.RevealEvent(/*index=*/-1, "target.op", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 5065);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, WithStaleIndexFallbackCentersNearMatchesOnStart) {
  // 5000 earlier events within 1 us would use up the fallback cap if it were
  // aligned with the start of the window. The near match follows 100 later
  // events, so it is not among the 64 closest events either.
  std::vector<TestEvent> events;
  events.reserve(5101);
  for (int i = 0; i < 5000; ++i) {
    events.push_back({"earlier", 9.6 + i * 0.0001, 0.0, /*level=*/0});
  }
  for (int i = 0; i < 100; ++i) {
    events.push_back({"tick", 10.6 + i * 0.001, 0.0, /*level=*/0});
  }
  events.push_back({"target.op", 10.8, 0.2, /*level=*/0});
  LoadEvents(events);

  timeline_.RevealEvent(/*index=*/-1, "target.op", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 5100);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest,
       WithStaleIndexFallbackFindsTruncatedExactMatchOverEarlierNearMatch) {
  // Index 0 is a near match at 10.0; indices 1..65 are 65 "tick" events at
  // 10.5 (exceeding kMaxCandidatesPerLevel); index 66 is the exact match at
  // 10.5 (outside the first 64 inspected candidates at 10.5).
  std::vector<TestEvent> events;
  events.reserve(67);
  events.push_back({"target.op", 10.0, 0.2, /*level=*/0});
  for (int i = 0; i < 65; ++i) {
    events.push_back({"tick", 10.5, 0.0, /*level=*/0});
  }
  events.push_back({"target.op", 10.5, 0.2, /*level=*/0});
  LoadEvents(events);

  timeline_.RevealEvent(/*index=*/-1, "target.op", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 66);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest,
       WithStaleIndexFallbackPrefersTruncatedExactMatchOverOtherLevelNearMatch) {
  // Level 0 has 65 "tick" events at 10.5 before the exact match at index 65
  // (truncated by kMaxCandidatesPerLevel). Level 1 has a near match within
  // kEventIdentityToleranceUs so FindEventByIdentity returns kAmbiguous with
  // first_match_index pointing to the near match on level 1.
  std::vector<TestEvent> events;
  events.reserve(67);
  for (int i = 0; i < 65; ++i) {
    events.push_back({"tick", 10.5, 0.0, /*level=*/0});
  }
  events.push_back({"target.op", 10.5, 0.2, /*level=*/0});
  events.push_back({"target.op", 10.5 + 5e-7, 0.2, /*level=*/1});
  LoadEvents(events);

  timeline_.RevealEvent(/*index=*/-1, "target.op", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 65);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest, WithStaleIndexFallbackHandlesUnsortedAndUnindexedData) {
  // Unsorted levels: near match before exact match still prefers exact match.
  FlameChartTimelineData unsorted =
      MakeData({{"fusion.1", 10.0, 0.2}, {"fusion.1", 10.5, 0.2}});
  unsorted.all_levels_start_sorted = false;
  timeline_.SetTimelineData(std::move(unsorted));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});

  timeline_.RevealEvent(/*index=*/-1, "fusion.1", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 1);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");

  // An event without a valid start time is not a near match.
  FlameChartTimelineData invalid_start =
      MakeData({{"fusion.1", std::numeric_limits<double>::quiet_NaN(), 0.2},
                {"fusion.1", 10.0, 0.2}});
  invalid_start.all_levels_start_sorted = false;
  timeline_.SetTimelineData(std::move(invalid_start));

  timeline_.RevealEvent(/*index=*/-1, "fusion.1", /*start_us=*/10.5,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 1);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");

  // Grouped data without CSR level_offsets / level_event_indices still falls
  // back cleanly instead of showing "Event not found".
  FlameChartTimelineData unindexed = MakeData({{"fusion.2", 20.0, 2.0}});
  unindexed.level_offsets.clear();
  unindexed.level_event_indices.clear();
  timeline_.SetTimelineData(std::move(unindexed));

  timeline_.RevealEvent(/*index=*/-1, "fusion.2", /*start_us=*/20.0,
                        /*duration_us=*/2.0);
  EXPECT_EQ(timeline_.selected_event_index(), 0);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

TEST_F(RevealEventTest,
       WithStaleIndexFallbackSkipsOutOfRangeIndexAtNegativeTimestamp) {
  // 65 events at -5.0 us trigger exact-candidate truncation; a corrupt negative
  // index before the target must be skipped instead of terminating the level
  // scan via EntryStartUs(-1) == 0.0 >= -5.0 + 1.0.
  std::vector<TestEvent> events;
  events.reserve(67);
  for (int i = 0; i < 65; ++i) {
    events.push_back({"tick", -5.0, 0.0, /*level=*/0});
  }
  events.push_back({"bad_slot", -5.0, 0.0, /*level=*/0});
  events.push_back({"target.op", -5.0, 0.2, /*level=*/0});
  FlameChartTimelineData data = MakeData(events);
  data.level_event_indices[65] = -1;
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({-10.0, 10.0});
  timeline_.SetVisibleRange({-10.0, 10.0});

  timeline_.RevealEvent(/*index=*/-1, "target.op", /*start_us=*/-5.0,
                        /*duration_us=*/0.2);
  EXPECT_EQ(timeline_.selected_event_index(), 66);
  EXPECT_EQ(timeline_.get_bounds_notification_message_for_test(), "");
}

}  // namespace
}  // namespace traceviewer
