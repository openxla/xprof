// Tests for the temporary highlight in timeline_temporary_highlight.cc.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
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
  static constexpr int kFusion2OfProcess1 = 1;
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

class TemporaryHighlightDrawTest : public TemporaryHighlightTest {
 protected:
  // Draws a frame and keeps what it drew over the tracks.
  void DrawFrame() {
    // The first frame only lays out the window.
    SimulateFrame();
    ImGui::NewFrame();
    timeline_.Draw();
    overlay_vertices_.clear();
    if (const ImDrawList* const draw_list = GetSelectionOverlayDrawList()) {
      overlay_vertices_.assign(draw_list->VtxBuffer.begin(),
                               draw_list->VtxBuffer.end());
    } else {
      ADD_FAILURE() << "The timeline has no overlay to draw the highlight on.";
    }
    ImGui::EndFrame();
  }

  // Returns the bounding box of what the last frame drew in `color` over the
  // tracks, if anything.
  std::optional<ImRect> BoundsOf(ImU32 color) const {
    std::optional<ImRect> bounds;
    for (const ImDrawVert& vertex : overlay_vertices_) {
      if (vertex.col != color) continue;
      if (bounds.has_value()) {
        bounds->Add(vertex.pos);
      } else {
        bounds = ImRect(vertex.pos, vertex.pos);
      }
    }
    return bounds;
  }

  bool DrewColumn() const {
    return BoundsOf(kTemporaryHighlightColumnColor).has_value();
  }
  bool DrewRing() const {
    return BoundsOf(kTemporaryHighlightColor).has_value();
  }

  std::vector<ImDrawVert> overlay_vertices_;
};

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyRingForVisibleEvent) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  DrawFrame();

  EXPECT_FALSE(DrewColumn());
  EXPECT_TRUE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsNothingWithoutHighlight) {
  DrawFrame();

  EXPECT_FALSE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsFallbackColumnForHiddenEventTrack) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  DrawFrame();
  ASSERT_TRUE(DrewRing());
  ASSERT_FALSE(DrewColumn());

  // When the event's group is not drawn (collapsed/hidden), fall back to the
  // vertical column indicator so the user still sees its time span.
  timeline_.set_group_visible_for_test(0, false);
  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest,
       DrawsFallbackColumnForVerticallyScrolledOffScreenEvent) {
  // Put enough tracks above the target event so scrolling down moves it above
  // the vertical viewport. Store event names in an owning vector so
  // `EventDef::name` (`absl::string_view`) stays valid through
  // `CreateTimelineData`.
  std::vector<std::string> names;
  names.reserve(60);
  std::vector<EventDef> events;
  events.reserve(60);
  std::vector<Group> groups;
  groups.reserve(60);
  for (int i = 0; i < 60; ++i) {
    names.push_back("op_" + std::to_string(i));
    groups.push_back(MakeThreadGroup(
        "Track " + std::to_string(i), /*parent_index=*/-1, /*start_level=*/i,
        /*level_count=*/1, /*expanded=*/true, /*pid=*/1));
    events.push_back({names.back(), 10.0, 5.0, /*level=*/i, /*pid=*/1});
  }
  timeline_.SetTimelineData(CreateTimelineData(events, groups));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("op_0", 10.0, 5.0)});

  // Confirm `op_0` resolves and renders as a ring while in view.
  DrawFrame();
  ASSERT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(0));
  ASSERT_TRUE(DrewRing());
  ASSERT_FALSE(DrewColumn());

  // Scroll well past the first track so `op_0`'s ring lies above the ruler.
  timeline_.set_scroll_offset_for_test(500.0f);
  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

FlameChartTimelineData MakeScrollableProcessesWithThreads(int process_count) {
  FlameChartTimelineData data;
  data.level_offsets = {0};
  for (int i = 0; i < process_count; ++i) {
    Group proc = MakeProcessGroup(absl::StrCat("Process ", i), /*start_level=*/i,
                                  /*level_count=*/1, /*expanded=*/true,
                                  /*pid=*/static_cast<ProcessId>(i + 1));
    proc.has_children = true;
    const int proc_idx = static_cast<int>(data.groups.size());
    data.groups.push_back(proc);
    data.groups.push_back(MakeThreadGroup(
        absl::StrCat("Thread ", i), /*parent_index=*/proc_idx,
        /*start_level=*/i, /*level_count=*/1, /*expanded=*/true,
        /*pid=*/static_cast<ProcessId>(i + 1),
        /*tid=*/static_cast<ThreadId>(100 + i)));
    data.entry_levels.push_back(static_cast<uint16_t>(i));
    data.entry_start_times.push_back(10.0);
    data.entry_total_times.push_back(5.0);
    data.entry_self_times.push_back(5.0);
    data.entry_names.push_back(absl::StrCat("op_", i));
    data.entry_event_ids.push_back(static_cast<EventId>(i + 1));
    data.level_event_indices.push_back(i);
    data.level_offsets.push_back(static_cast<size_t>(i + 1));
  }
  return data;
}

TEST_F(TemporaryHighlightDrawTest, DrawsRingOnStickyPinnedTrackWhenScrolled) {
  ImGui::GetIO().DisplaySize = ImVec2(1000.0f, 500.0f);
  timeline_.set_track_management_enabled(true);
  timeline_.pinned_track_names_.insert("Process 0");
  timeline_.SetTimelineData(MakeScrollableProcessesWithThreads(25));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("op_0", 10.0, 5.0)});

  DrawFrame();
  ASSERT_TRUE(DrewRing());
  ASSERT_FALSE(DrewColumn());

  // Scroll well past the Pinned header so Process 0 becomes sticky.
  const Pixel header_pinned_offset =
      timeline_.GetGroupTop(&timeline_.header_pinned_for_test());
  timeline_.set_scroll_offset_for_test(header_pinned_offset + 250.0f);
  DrawFrame();

  ASSERT_GT(timeline_.get_sticky_offset_for_test(), 0.0f);
  EXPECT_TRUE(DrewRing());
  EXPECT_FALSE(DrewColumn());
  const std::optional<ImRect> ring = BoundsOf(kTemporaryHighlightColor);
  ASSERT_TRUE(ring.has_value());
  EXPECT_GE(ring->Min.y, kRulerHeight);
  EXPECT_LT(ring->Max.y, 200.0f);
}

TEST_F(TemporaryHighlightDrawTest,
       DrawsFallbackColumnForUnpinnedEventOccludedByStickyBand) {
  ImGui::GetIO().DisplaySize = ImVec2(1000.0f, 500.0f);
  timeline_.set_track_management_enabled(true);
  timeline_.pinned_track_names_.insert("Process 0");
  timeline_.SetTimelineData(MakeScrollableProcessesWithThreads(25));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("op_1", 10.0, 5.0)});

  DrawFrame();
  ASSERT_TRUE(DrewRing());
  ASSERT_FALSE(DrewColumn());

  // Scroll so Process 1's thread (`level = 1`) sits midway inside the sticky
  // Pinned band: still below the ruler (so only sticky-band occlusion hides it)
  // and completely above `StickyBandBottom()`.
  const Pixel header_pinned_offset =
      timeline_.GetGroupTop(&timeline_.header_pinned_for_test());
  const Pixel pinned_height =
      timeline_.get_header_all_offset_for_test() - header_pinned_offset;
  ASSERT_GT(pinned_height, kEventHeight * 2.0f);
  ASSERT_GT(timeline_.GetVisibleLevelOffsets().size(), 1u);
  const Pixel level_1_offset = timeline_.GetVisibleLevelOffsets()[1];
  const Pixel target_scroll = level_1_offset - pinned_height * 0.5f;
  ASSERT_GT(target_scroll, header_pinned_offset);
  timeline_.set_scroll_offset_for_test(target_scroll);
  DrawFrame();

  ASSERT_GT(timeline_.get_sticky_offset_for_test(), 0.0f);
  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsRingWhileRowOfEventSlidesOut) {
  timeline_.SetTimelineData(CreateTimelineData(
      {{"fusion.1", 10.0, 5.0, /*level=*/0}},
      {MakeProcessGroup("Process 1"),
       MakeThreadGroup("XLA Ops", /*parent_index=*/0, /*start_level=*/0,
                       /*level_count=*/1)}));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  timeline_.set_animations_enabled(true);
  ImGui::GetIO().DeltaTime = 0.001f;
  DrawFrame();
  ASSERT_TRUE(DrewRing());

  // Collapse the process of the event by clicking its name.
  ImGui::GetIO().MousePos = ImVec2(150.0f, 34.0f);
  SimulateFrame();
  ImGui::GetIO().AddMouseButtonEvent(0, true);
  SimulateFrame();
  ImGui::GetIO().AddMouseButtonEvent(0, false);
  SimulateFrame();
  ASSERT_TRUE(timeline_.is_layout_transition_active());
  DrawFrame();
  ASSERT_TRUE(timeline_.is_layout_transition_active());

  EXPECT_TRUE(DrewRing());
  EXPECT_FALSE(DrewColumn());

  // Once the row is gone, only the column tells the time of the event.
  timeline_.set_animations_enabled(false);
  DrawFrame();
  EXPECT_FALSE(DrewRing());
  EXPECT_TRUE(DrewColumn());
}

TEST_F(TemporaryHighlightDrawTest, DrawsRingAtTimeAndOnRowOfEvent) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  DrawFrame();
  const std::optional<ImRect> fusion_1 = BoundsOf(kTemporaryHighlightColor);

  // Later, and on the level below.
  timeline_.SetTemporaryHighlight({EventTarget("fusion.4", 60.0, 5.0)});
  DrawFrame();
  const std::optional<ImRect> fusion_4 = BoundsOf(kTemporaryHighlightColor);

  ASSERT_TRUE(fusion_1.has_value());
  ASSERT_TRUE(fusion_4.has_value());
  EXPECT_GT(fusion_4->Min.x, fusion_1->Max.x);
  EXPECT_GT(fusion_4->Min.y, fusion_1->Min.y);
  EXPECT_NEAR(fusion_4->GetWidth(), fusion_1->GetWidth(), 0.01f);
  EXPECT_NEAR(fusion_4->GetHeight(), fusion_1->GetHeight(), 0.01f);
}

TEST_F(TemporaryHighlightDrawTest, DrawsRingOfEachEventTarget) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  DrawFrame();
  const std::optional<ImRect> one_ring = BoundsOf(kTemporaryHighlightColor);

  timeline_.SetTemporaryHighlight(
      {EventTarget("fusion.1", 10.0, 5.0), EventTarget("fusion.3", 60.0, 5.0)});
  DrawFrame();
  const std::optional<ImRect> both_rings = BoundsOf(kTemporaryHighlightColor);

  ASSERT_TRUE(one_ring.has_value());
  ASSERT_TRUE(both_rings.has_value());
  // From the start of the first event to the end of the second one, which is
  // eleven times as long as either of them.
  EXPECT_NEAR(both_rings->Min.x, one_ring->Min.x, 0.01f);
  EXPECT_GT(both_rings->GetWidth(), 5.0f * one_ring->GetWidth());
}

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyColumnForTimeRange) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 30.0)});

  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsWiderColumnForLongerTimeRange) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 10.0)});
  DrawFrame();
  const std::optional<ImRect> shorter =
      BoundsOf(kTemporaryHighlightColumnColor);

  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 30.0)});
  DrawFrame();
  const std::optional<ImRect> longer = BoundsOf(kTemporaryHighlightColumnColor);

  ASSERT_TRUE(shorter.has_value());
  ASSERT_TRUE(longer.has_value());
  EXPECT_NEAR(longer->Min.x, shorter->Min.x, 0.01f);
  EXPECT_NEAR(longer->GetWidth(), 3.0f * shorter->GetWidth(), 0.01f);
}

TEST_F(TemporaryHighlightDrawTest, DrawsVisibleColumnForTimestamp) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 0.0)});

  DrawFrame();

  const std::optional<ImRect> column = BoundsOf(kTemporaryHighlightColumnColor);
  ASSERT_TRUE(column.has_value());
  EXPECT_NEAR(column->GetWidth(), 2.0f, 0.01f);
}

TEST_F(TemporaryHighlightDrawTest, DrawsColumnAtStartOfUnboundedTimeRange) {
  timeline_.SetTemporaryHighlight(
      {TimeRangeTarget(20.0, std::numeric_limits<Microseconds>::infinity())});

  DrawFrame();

  const std::optional<ImRect> column = BoundsOf(kTemporaryHighlightColumnColor);
  ASSERT_TRUE(column.has_value());
  EXPECT_NEAR(column->GetWidth(), 2.0f, 0.01f);
}

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyColumnForCounterSample) {
  timeline_.SetTemporaryHighlight(
      {{.kind = Kind::kCounter, .start_us = 20.0, .name = "Memory"}});

  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyColumnIfNoLoadedEventMatches) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.9", 10.0, 5.0)});

  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyColumnIfSeveralLoadedEventsMatch) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.2", 30.0, 5.0)});

  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsOnlyColumnIfEventIsNotLoadedAgain) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});
  DrawFrame();
  ASSERT_TRUE(DrewRing());

  // The event at the index of `fusion.1` is now another one.
  timeline_.SetTimelineData(CreateTimelineData({{"fusion.3", 60.0, 5.0, 0}}));
  DrawFrame();

  EXPECT_TRUE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsNothingForTargetOutOfView) {
  timeline_.SetVisibleRange({50.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  DrawFrame();

  EXPECT_FALSE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, DrawsNothingAfterClear) {
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  timeline_.ClearTemporaryHighlight();
  DrawFrame();

  EXPECT_FALSE(DrewColumn());
  EXPECT_FALSE(DrewRing());
}

TEST_F(TemporaryHighlightDrawTest, KeepsSelectionAndViewWhenDrawn) {
  timeline_.set_selected_event_index_for_test(kFusion3);
  timeline_.SetVisibleRange({50.0, 100.0});
  timeline_.SetTemporaryHighlight({EventTarget("fusion.1", 10.0, 5.0)});

  DrawFrame();

  EXPECT_EQ(timeline_.selected_event_index(), kFusion3);
  EXPECT_EQ(timeline_.visible_range(), TimeRange(50.0, 100.0));
}

// Selects `fusion.3`, whose operand `fusion.1` runs before it and whose
// consumer `fusion.4` does not run on its track.
class TemporaryHighlightOfHloNeighborTest : public TemporaryHighlightTest {
 protected:
  void SetUp() override {
    TemporaryHighlightTest::SetUp();
    timeline_.set_selected_event_index_for_test(kFusion3);
    timeline_.SetSelectedEventDependencies(/*operand_names=*/{"fusion.1"},
                                           /*consumer_names=*/{"fusion.4"});
  }
};

TEST_F(TemporaryHighlightOfHloNeighborTest, FindsEventThatClickSelects) {
  const bool highlighted = timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.1", Timeline::HloNeighborKind::kOperand);
  const std::vector<int> highlighted_events =
      timeline_.temporary_highlight_event_indices_for_test();
  timeline_.SelectAdjacentEvent("fusion.1", /*is_operand=*/true);

  EXPECT_TRUE(highlighted);
  EXPECT_THAT(highlighted_events, ElementsAre(kFusion1));
  EXPECT_EQ(timeline_.selected_event_index(), kFusion1);
}

TEST_F(TemporaryHighlightOfHloNeighborTest, FindsResolvedConsumerEvent) {
  timeline_.set_selected_event_index_for_test(kFusion2OfProcess1);
  timeline_.SetSelectedEventDependencies(/*operand_names=*/{"fusion.1"},
                                         /*consumer_names=*/{"fusion.3"});

  EXPECT_TRUE(timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.3", Timeline::HloNeighborKind::kConsumer));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion3));
}

TEST_F(TemporaryHighlightOfHloNeighborTest, DoesNotSelectEvent) {
  timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.1", Timeline::HloNeighborKind::kOperand);

  EXPECT_EQ(timeline_.selected_event_index(), kFusion3);
}

TEST_F(TemporaryHighlightOfHloNeighborTest, AcceptsNameWithPercent) {
  EXPECT_TRUE(timeline_.SetTemporaryHighlightAdjacentEvent(
      "%fusion.1", Timeline::HloNeighborKind::kOperand));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion1));
}

TEST_F(TemporaryHighlightOfHloNeighborTest, ClearsIfNameDidNotResolve) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 1.0)});

  // `fusion.4` is a consumer, but it has no event on the track of `fusion.3`.
  EXPECT_FALSE(timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.4", Timeline::HloNeighborKind::kConsumer));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

TEST_F(TemporaryHighlightOfHloNeighborTest, ClearsIfNameIsOfOtherSide) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 1.0)});

  // `fusion.1` is an operand, not a consumer.
  EXPECT_FALSE(timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.1", Timeline::HloNeighborKind::kConsumer));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

TEST_F(TemporaryHighlightOfHloNeighborTest, ClearsIfOtherEventIsSelectedNow) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 1.0)});
  // The dependencies are still those of `fusion.3`.
  timeline_.set_selected_event_index_for_test(kFusion2OfProcess1);

  EXPECT_FALSE(timeline_.SetTemporaryHighlightAdjacentEvent(
      "fusion.1", Timeline::HloNeighborKind::kOperand));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

TEST_F(TemporaryHighlightTest, FindsSelectedEvent) {
  timeline_.set_selected_event_index_for_test(kFusion2OfProcess2);
  // Seed a prior target and observe redraws to verify SetTemporaryHighlightEvent
  // replaces existing targets and requests a redraw on success.
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 1.0)});
  int redraws = 0;
  timeline_.set_redraw_callback([&]() { ++redraws; });

  // Its name and time alone would not tell which `fusion.2` it is.
  EXPECT_TRUE(timeline_.SetTemporaryHighlightSelectedEvent());
  EXPECT_EQ(redraws, 1);
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion2OfProcess2));

  // Reloading advances data_epoch_ so lookup must re-resolve using the stored
  // `pid` (disambiguating process 2 from process 1).
  timeline_.SetTimelineData(MakeData());
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(kFusion2OfProcess2));

  // Reloading with two differently named tracks under pid = 2 both containing
  // `fusion.2` at [30, 35] exercises the stored `track_name` ("XLA Ops").
  timeline_.SetTimelineData(CreateTimelineData(
      {{"fusion.2", 30.0, 5.0, /*level=*/0},
       {"fusion.2", 30.0, 5.0, /*level=*/1}},
      {MakeThreadGroup("Other Track", /*parent_index=*/-1, /*start_level=*/0,
                       /*level_count=*/1, /*expanded=*/true, /*pid=*/2),
       MakeThreadGroup("XLA Ops", /*parent_index=*/-1, /*start_level=*/1,
                       /*level_count=*/1, /*expanded=*/true, /*pid=*/2)}));
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              ElementsAre(1));
}

TEST_F(TemporaryHighlightTest, ClearsIfNoEventIsSelected) {
  timeline_.SetTemporaryHighlight({TimeRangeTarget(20.0, 1.0)});

  EXPECT_FALSE(timeline_.SetTemporaryHighlightSelectedEvent());
  EXPECT_THAT(timeline_.temporary_highlight_event_indices_for_test(),
              IsEmpty());
}

}  // namespace
}  // namespace testing
}  // namespace traceviewer
