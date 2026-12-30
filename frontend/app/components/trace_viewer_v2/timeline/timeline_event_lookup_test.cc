// Tests for the event lookup in timeline_event_lookup.cc.

#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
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

// Builds data with three tracks of one level each: "XLA Ops" of process 1 on
// level 0, "XLA Ops" of process 2 on level 1 and "Steps" of process 2 on level
// 2. `events` must be sorted by level, then by start time.
FlameChartTimelineData MakeData(const std::vector<TestEvent>& events) {
  FlameChartTimelineData data;
  data.groups = {
      {.name = "XLA Ops", .start_level = 0, .level_count = 1, .pid = 1},
      {.name = "XLA Ops", .start_level = 1, .level_count = 1, .pid = 2},
      {.name = "Steps", .start_level = 2, .level_count = 1, .pid = 2}};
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

}  // namespace
}  // namespace traceviewer
