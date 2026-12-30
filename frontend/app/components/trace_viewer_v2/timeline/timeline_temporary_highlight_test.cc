// Tests for the temporary highlight in timeline_temporary_highlight.cc.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_test_fixture.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace testing {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

using Kind = TemporaryHighlightTarget::Kind;

TemporaryHighlightTarget EventTarget(std::string name, Microseconds start_us,
                                     Microseconds duration_us) {
  return {.kind = Kind::kEvent,
          .start_us = start_us,
          .duration_us = duration_us,
          .name = std::move(name)};
}

TemporaryHighlightTarget TimeRangeTarget(Microseconds start_us,
                                         Microseconds duration_us) {
  return {.kind = Kind::kTimeRange,
          .start_us = start_us,
          .duration_us = duration_us};
}

// Loads these events and shows the time range [0, 100]:
//
//   "XLA Ops" of process 1, level 0:  fusion.1 [10, 15]  fusion.2 [30, 35]
//                                     fusion.3 [60, 65]
//   "XLA Ops" of process 2, level 1:  fusion.2 [30, 35]  fusion.4 [60, 65]
//
// `fusion.2` runs at the same time in both processes, so only its process
// tells its two events apart.
class TemporaryHighlightTest : public RealTimelineImGuiFixture {
 protected:
  static constexpr int kFusion1 = 0;
  static constexpr int kFusion3 = 2;
  static constexpr int kFusion2OfProcess2 = 3;

  void SetUp() override {
    RealTimelineImGuiFixture::SetUp();
    timeline_.SetTimelineData(MakeData());
    timeline_.set_data_time_range({0.0, 100.0});
    timeline_.SetVisibleRange({0.0, 100.0});
  }

  FlameChartTimelineData MakeData() {
    return CreateTimelineData(
        {{"fusion.1", 10.0, 5.0, /*level=*/0},
         {"fusion.2", 30.0, 5.0, 0},
         {"fusion.3", 60.0, 5.0, 0},
         {"fusion.2", 30.0, 5.0, 1},
         {"fusion.4", 60.0, 5.0, 1}},
        {MakeThreadGroup("XLA Ops", /*parent_index=*/-1, /*start_level=*/0,
                         /*level_count=*/1, /*expanded=*/true, /*pid=*/1),
         MakeThreadGroup("XLA Ops", /*parent_index=*/-1, /*start_level=*/1,
                         /*level_count=*/1, /*expanded=*/true, /*pid=*/2)});
  }
};

TEST_F(TemporaryHighlightTest, FindsEventOfEachEventTarget) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0),
                                   TimeRangeTarget(20.0, 30.0),
                                   EventTarget("fusion.3", 60.0, 5.0)});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion1, -1, kFusion3));
}

TEST_F(TemporaryHighlightTest, FindsNoEventForCounterSample) {
  // Load a zero-duration event with the exact name, start, and duration of the
  // counter sample so this genuinely exercises the `kind != kEvent` guard.
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.1", 10.0, 0.0, 0}}));
  timeline_.SetTemporaryHighlight(
      {{.kind = Kind::kCounter, .start_us = 10.0, .name = "fusion.1"}});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, FindsNoEventIfNoLoadedEventMatches) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.9", 10.0, 5.0)});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, FindsNoEventIfSeveralLoadedEventsMatch) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.2", 30.0, 5.0)});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, FindsEventOfProcessAndTrack) {
  TemporaryHighlightTarget target = EventTarget("fusion.2", 30.0, 5.0);
  target.pid = 2;
  target.track_name = "XLA Ops";

  timeline_.SetTemporaryHighlight({target});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion2OfProcess2));

  // A non-matching track_name on the same process must not match, verifying
  // `track_name` forwarding in `IdentityOf`.
  TemporaryHighlightTarget wrong_track = target;
  wrong_track.track_name = "Steps";
  timeline_.SetTemporaryHighlight({wrong_track});
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, ReplacesPreviousTargets) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  timeline_.SetTemporaryHighlight({EventTarget("fusion.3", 60.0, 5.0)});

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion3));
}

TEST_F(TemporaryHighlightTest, KeepsAtMostMaxTargets) {
  timeline_.SetTemporaryHighlight(std::vector<TemporaryHighlightTarget>(
      Timeline::kMaxTemporaryHighlightTargets + 4, TimeRangeTarget(20.0, 1.0)));

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              SizeIs(Timeline::kMaxTemporaryHighlightTargets));
}

TEST_F(TemporaryHighlightTest, IsEmptyAfterClear) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  timeline_.ClearTemporaryHighlight();

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

TEST_F(TemporaryHighlightTest, IsClearedForNewDataset) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  timeline_.ResetForNewDataset();

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

TEST_F(TemporaryHighlightTest, ChangesNeitherSelectionNorViewNorEmitsEvents) {
  timeline_.set_selected_event_index_for_test(kFusion3);
  timeline_.SetVisibleRange({50.0, 100.0});
  int emitted_events = 0;
  timeline_.set_event_callback(
      [&](absl::string_view type, const EventData& detail) {
        ++emitted_events;
      });

  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  timeline_.ClearTemporaryHighlight();

  EXPECT_EQ(timeline_.selected_event_index(), kFusion3);
  EXPECT_EQ(timeline_.visible_range(), TimeRange(50.0, 100.0));
  EXPECT_EQ(emitted_events, 0);
}

TEST_F(TemporaryHighlightTest, RequestsRedrawWhenItChanges) {
  int redraws = 0;
  timeline_.set_redraw_callback([&]() { ++redraws; });

  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  EXPECT_EQ(redraws, 1);
  timeline_.ClearTemporaryHighlight();
  EXPECT_EQ(redraws, 2);
  // Nothing is left to clear.
  timeline_.ClearTemporaryHighlight();
  EXPECT_EQ(redraws, 2);
}

TEST_F(TemporaryHighlightTest, FindsEventAgainAfterDataIsReplaced) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.3", 60.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion3));

  // Only `fusion.3` is loaded again, so its index is now 0, where `fusion.1`
  // was.
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.3", 60.0, 5.0, 0}}));

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(0));
}

TEST_F(TemporaryHighlightTest, FindsNoEventIfItsEventIsNotLoadedAgain) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion1));

  // The event at the index of `fusion.1` is now another one.
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.3", 60.0, 5.0, 0}}));

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, FindsNoEventIfSecondMatchIsLoaded) {
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.2", 30.0, 5.0, 0}}));
  timeline_.SetTemporaryHighlight({EventTarget("fusion.2", 30.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(0));

  // Loads `fusion.2` of both processes.
  timeline_.SetTimelineData(MakeData());

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));
}

TEST_F(TemporaryHighlightTest, FindsEventOnceItIsLoaded) {
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.3", 60.0, 5.0, 0}}));
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));

  timeline_.SetTimelineData(MakeData());

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion1));
}

TEST_F(TemporaryHighlightTest,
       ResolvesMissedHighlightWhenUpdateTimelineDataCommitsAfterRelease) {
  // Release old entries (like DataProvider does before building a new slice)
  // and hover while empty so the highlight caches a miss at the released epoch.
  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));

  // UpdateTimelineData commits the new data; the epoch bump ensures the cached
  // miss re-resolves to the newly loaded event.
  timeline_.UpdateTimelineData([&]() { return MakeData(); });

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion1));
}

TEST_F(TemporaryHighlightTest, FindsEventAgainAfterCompaction) {
  // A level of short events, most of which the compaction drops, followed by
  // the longer event to highlight.
  constexpr int kShortEventCount = 299;
  constexpr Microseconds kLongEventStartUs = 10.0 * kShortEventCount;
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "short_op", "long_op"};
  data.groups = {MakeThreadGroup("XLA Ops", /*parent_index=*/-1)};
  for (int i = 0; i < kShortEventCount; ++i) {
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(10.0 * i);
    data.entry_total_times.push_back(1.0);
    data.entry_name_indices.push_back(1);
  }
  data.entry_levels.push_back(0);
  data.entry_start_times.push_back(kLongEventStartUs);
  data.entry_total_times.push_back(9.0);
  data.entry_name_indices.push_back(2);
  data.level_offsets = {0, data.entry_levels.size()};
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0});
  timeline_.SetTimelineData(std::move(data));
  timeline_.SetTemporaryHighlight(
      {EventTarget("long_op", kLongEventStartUs, 9.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kShortEventCount));

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_is_compacted(true);
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.set_max_uncompacted_overview_bytes_for_test(0);
  timeline_.MarkCurrentDataAsFullOverview();

  ASSERT_LT(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kShortEventCount));
  const std::vector<int> indices =
      timeline_.temporary_highlight_event_indices_for_test();
  ASSERT_THAT(indices, SizeIs(1));
  ASSERT_GE(indices[0], 0);
  EXPECT_EQ(timeline_.GetEventName(indices[0]), "long_op");
}

TEST_F(TemporaryHighlightTest, FindsEventInRestoredOverview) {
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.1", 10.0, 5.0, 0}}));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.set_stash_full_overview_on_next_update(true);
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.3", 60.0, 5.0, 0}}));
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(-1));

  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());

  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(0));
}

}  // namespace
}  // namespace testing
}  // namespace traceviewer
