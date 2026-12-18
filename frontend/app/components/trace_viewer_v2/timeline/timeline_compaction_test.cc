#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/animation.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace testing {
namespace {

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::Matcher;
using ::testing::Property;
using ::testing::Test;

template <typename T>
size_t VectorBytes(const std::vector<T>& vec) {
  return vec.capacity() * sizeof(T);
}

template <typename Map>
size_t FlatMapBytes(const Map& map) {
  return map.capacity() * (sizeof(typename Map::value_type) + 1);
}

size_t HeapStrBytes(const std::string& str) {
  return str.capacity() > std::string().capacity() ? str.capacity() : 0u;
}

Group MakeProcessGroup(absl::string_view name, int start_level = 0,
                       int level_count = 1, bool expanded = true,
                       ProcessId pid = 0) {
  return {.type = Group::Type::kFlame,
          .name = std::string(name),
          .start_level = start_level,
          .nesting_level = kProcessNestingLevel,
          .expanded = expanded,
          .level_count = level_count,
          .pid = pid};
}

Group MakeThreadGroup(absl::string_view name, int parent_index,
                      int start_level = 0, int level_count = 1,
                      bool expanded = true, ProcessId pid = 0,
                      ThreadId tid = 0) {
  return {.type = Group::Type::kFlame,
          .name = std::string(name),
          .start_level = start_level,
          .nesting_level = kThreadNestingLevel,
          .expanded = expanded,
          .parent_index = parent_index,
          .level_count = level_count,
          .pid = pid,
          .tid = tid};
}

struct SingleLevelUnpackedOptions {
  int count = 0;
  absl::string_view op_name = "op";
  Microseconds start_offset = 0.0;
  Microseconds step = 10.0;
  Microseconds duration = 2.0;
  bool include_self_times_and_ids = false;
  bool contiguous = false;
};

FlameChartTimelineData MakeSingleLevelUnpackedData(
    const SingleLevelUnpackedOptions& options) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", std::string(options.op_name)};
  data.groups = {MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10)};
  data.entry_levels.assign(options.count, 0);
  data.entry_start_times.reserve(options.count);
  data.entry_total_times.assign(options.count, options.duration);
  data.entry_name_indices.assign(options.count, 1u);
  if (options.include_self_times_and_ids) {
    data.entry_self_times.assign(options.count, options.duration);
    data.entry_event_ids.reserve(options.count);
  }
  if (!options.contiguous) {
    data.level_event_indices.reserve(options.count);
  }
  for (int i = 0; i < options.count; ++i) {
    data.entry_start_times.push_back(options.start_offset +
                                     static_cast<double>(i) * options.step);
    if (options.include_self_times_and_ids) {
      data.entry_event_ids.push_back(i + 1);
    }
    if (!options.contiguous) {
      data.level_event_indices.push_back(i);
    }
  }
  data.level_offsets = {0, static_cast<size_t>(options.count)};
  return data;
}

FlameChartTimelineData MakeTwoEventUidData(
    absl::string_view group_name = "XLA Ops") {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "EventA", "EventB"};
  data.entry_levels = {0, 0};
  data.entry_start_times = {100.0, 200.0};
  data.entry_total_times = {50.0, 40.0};
  data.entry_name_indices = {1, 2};
  data.non_zero_uids_by_event_index.Append(0, 101);
  data.non_zero_uids_by_event_index.Append(1, 202);
  data.level_offsets = {0, 2};
  data.level_event_indices = {0, 1};
  data.groups = {
      MakeThreadGroup(group_name, -1, 0, 1, /*expanded=*/true, 1, 10)};
  return data;
}

FlameChartTimelineData MakeTimelineData(std::vector<Group> groups,
                                        int num_levels = 1) {
  FlameChartTimelineData data;
  data.groups = std::move(groups);
  data.level_offsets.assign(static_cast<size_t>(num_levels) + 1, 0);
  return data;
}

FlameChartTimelineData MakeDenseOverviewData(int num_events) {
  FlameChartTimelineData data;
  data.groups.push_back({.name = "Group 1",
                         .start_level = 0,
                         .nesting_level = kThreadNestingLevel,
                         .expanded = true,
                         .level_count = 1,
                         .pid = 1,
                         .tid = 1});
  data.level_offsets = {0, static_cast<size_t>(num_events)};
  data.level_event_indices.reserve(num_events);
  for (int i = 0; i < num_events; ++i) {
    data.level_event_indices.push_back(i);
    data.entry_names.push_back(absl::StrCat("ev_", i));
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(static_cast<double>(i));
    const double dur = (i == 49 || i == 100 || i == 199) ? 0.9 : 0.1;
    data.entry_total_times.push_back(dur);
    data.entry_self_times.push_back(dur);
    data.entry_event_ids.push_back(i + 1);
  }
  return data;
}

struct TestPackedEvent {
  int level = 0;
  uint64_t start_ps = 0;
  uint64_t total_ps = 0;
  uint32_t name_id = 1;
};

FlameChartTimelineData MakePackedContiguousTimelineData(
    std::vector<std::string> string_pool, std::vector<Group> groups,
    int num_levels, absl::Span<const TestPackedEvent> events) {
  FlameChartTimelineData data;
  data.interned_string_pool = std::move(string_pool);
  data.groups = std::move(groups);
  data.level_offsets.assign(static_cast<size_t>(num_levels) + 1, 0);
  std::vector<std::vector<TestPackedEvent>> by_level(
      static_cast<size_t>(num_levels));
  for (const TestPackedEvent& ev : events) {
    if (ev.level >= 0 && ev.level < num_levels) {
      by_level[ev.level].push_back(ev);
    }
  }
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    data.level_offsets[lvl] = data.packed_start_ps_.size();
    for (const TestPackedEvent& ev : by_level[lvl]) {
      data.packed_start_ps_.PushBack(ev.start_ps);
      data.packed_total_ps_.PushBack(ev.total_ps);
      data.entry_name_indices.push_back(ev.name_id);
    }
  }
  data.level_offsets[num_levels] = data.packed_start_ps_.size();
  return data;
}

ImGuiWindow* FindTracksWindow() {
  for (ImGuiWindow* const window : ImGui::GetCurrentContext()->Windows) {
    if (absl::StrContains(window->Name, "Tracks")) {
      return window;
    }
  }
  return nullptr;
}

void StepImGuiFrames(Timeline& timeline, int count) {
  for (int i = 0; i < count; ++i) {
    ImGui::NewFrame();
    timeline.Draw();
    Animation::UpdateAll(ImGui::GetIO().DeltaTime);
    ImGui::Render();
  }
}

TraceEvent MakeCompleteTraceEvent(EventId event_id, ProcessId pid, ThreadId tid,
                                  absl::string_view name, Microseconds ts,
                                  Microseconds dur) {
  return TraceEvent{.ph = Phase::kComplete,
                    .event_id = event_id,
                    .pid = pid,
                    .tid = tid,
                    .name = std::string(name),
                    .ts = ts,
                    .dur = dur};
}

std::string FindNameForColor(absl::string_view prefix,
                             absl::Span<const ImU32> colors, ImU32 target) {
  for (int i = 0; i < 256; ++i) {
    const std::string candidate = absl::StrCat(prefix, i);
    if (GetColorForId(candidate, colors) == target) {
      return candidate;
    }
  }
  return "";
}

std::string FindNameWithDifferentColor(absl::string_view prefix,
                                       absl::Span<const ImU32> colors,
                                       ImU32 excluded) {
  for (int i = 0; i < 64; ++i) {
    const std::string candidate = absl::StrCat(prefix, i);
    if (GetColorForId(candidate, colors) != excluded) {
      return candidate;
    }
  }
  return "";
}

struct DependencyEventRecorder {
  int emit_count = 0;
  int last_index = -2;
  std::vector<std::string> last_operands;
  std::vector<std::string> last_consumers;

  void AttachTo(Timeline& timeline) {
    timeline.set_event_callback(
        [this](absl::string_view type, const EventData& detail) {
          if (type == kSelectedEventDependencies) {
            ++emit_count;
            last_index = std::any_cast<int>(detail.at(kEventSelectedIndex));
            last_operands = std::any_cast<std::vector<std::string>>(
                detail.at(kSelectedEventDependenciesOperands));
            last_consumers = std::any_cast<std::vector<std::string>>(
                detail.at(kSelectedEventDependenciesConsumers));
          }
        });
  }
};

void AppendPackedTimestamps(FlameChartTimelineData& data, size_t count,
                            uint64_t start_offset_ps, uint64_t step_ps,
                            uint64_t duration_ps) {
  for (size_t i = 0; i < count; ++i) {
    data.packed_start_ps_.PushBack(start_offset_ps +
                                   static_cast<uint64_t>(i) * step_ps);
    data.packed_total_ps_.PushBack(duration_ps);
  }
}

enum class UnpackedLevelLayout { kContiguous, kNonContiguous };

void AppendUnpackedLevel(
    FlameChartTimelineData& data, int level, size_t count,
    UnpackedLevelLayout layout = UnpackedLevelLayout::kContiguous) {
  for (size_t i = 0; i < count; ++i) {
    const int idx = static_cast<int>(data.entry_start_times.size());
    data.entry_levels.push_back(level);
    data.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    data.entry_total_times.push_back(2.0);
    data.entry_name_indices.push_back(1u);
    if (layout == UnpackedLevelLayout::kNonContiguous) {
      data.level_event_indices.push_back(idx);
    }
  }
  data.level_offsets.push_back(layout == UnpackedLevelLayout::kNonContiguous
                                   ? data.level_event_indices.size()
                                   : data.entry_start_times.size());
}

void ConfigureCompactionBudget(Timeline& timeline, size_t max_entries = 16,
                               size_t max_bytes = 0) {
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_is_compacted(true);
  timeline.set_max_uncompacted_overview_entries_for_test(max_entries);
  timeline.set_max_uncompacted_overview_bytes_for_test(max_bytes);
}

class TestTimeline : public Timeline {
 public:
  using Timeline::CompactTimelineDataToMipOverview;
  using Timeline::GetGroupTop;
  using Timeline::Timeline;
};

class TimelineCompactionImGuiFixture : public Test {
 protected:
  TimelineCompactionImGuiFixture() : timeline_(color_palette_) {}

  void SetUp() override {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1920, 1080);
    io.DeltaTime = 0.1f;
    io.Fonts->Build();
    FlameChartTimelineData data;
    data.groups.push_back({.name = "group",
                           .start_level = 0,
                           .nesting_level = kThreadNestingLevel,
                           .expanded = true});
    timeline_.SetTimelineData(std::move(data));
  }

  void TearDown() override { ImGui::DestroyContext(); }

  void RenderFrame() { StepImGuiFrames(timeline_, 1); }

  ColorPalette color_palette_ = ColorPalette::Default();
  TestTimeline timeline_;
};

TEST(TimelineCompactionTest, EntryBitsetSelectionIteratesAndReleasesCleanly) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  FlameChartTimelineData data;
  data.entry_names = {"op_a", "op_b", "op_c", "op_d"};
  data.entry_start_times = {10.0, 25.0, 50.0, 100.0};
  data.entry_total_times = {5.0, 15.0, 20.0, 30.0};
  data.entry_self_times = {5.0, 10.0, 20.0, 25.0};
  data.entry_levels = {0, 0, 0, 0};
  timeline.SetTimelineData(data);

  EntryBitset& selected = timeline.selected_event_indices_for_test();
  selected.ResizeZeroed(4);
  selected.insert(1);
  selected.insert(3);
  selected.insert(1);  // Idempotent duplicate insert.
  EXPECT_EQ(selected.size(), 2u);
  EXPECT_TRUE(selected.contains(1));
  EXPECT_FALSE(selected.contains(2));
  EXPECT_TRUE(selected.contains(3));

  std::vector<int> visited;
  selected.ForEachSetBit([&visited](int idx) { visited.push_back(idx); });
  EXPECT_THAT(visited, ElementsAre(1, 3));

  timeline.ReleaseTimelineEntriesPreservingState();
  EXPECT_TRUE(timeline.selected_event_indices_for_test().empty());
}

TEST_F(TimelineCompactionImGuiFixture,
       ReleaseTimelineEntriesPreservingStateRetainsSelectionOnReload) {
  FlameChartTimelineData initial;
  initial.interned_string_pool = {"", "Step_0", "TargetKernel"};
  initial.entry_levels = {0, 0};
  initial.entry_start_times = {100.0, 200.0};
  initial.entry_total_times = {50.0, 40.0};
  initial.entry_name_indices = {1, 2};
  initial.non_zero_uids_by_event_index.Append(1, 777);
  initial.level_offsets = {0, 2};
  initial.level_event_indices = {0, 1};
  initial.groups = {MakeThreadGroup("XLA Ops", -1, 0, 1, true, 1, 10)};

  timeline_.SetTimelineData(std::move(initial));
  timeline_.set_selected_event_index_for_test(1);

  timeline_.ReleaseTimelineEntriesPreservingState();
  // Repeated release before SetTimelineData is idempotent and preserves the
  // already-captured selection state.
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_TRUE(timeline_.timeline_data().entry_start_times.empty());
  EXPECT_TRUE(timeline_.timeline_data().level_event_indices.empty());
  EXPECT_FALSE(timeline_.timeline_data().groups.empty());

  // Now set reloaded data where "TargetKernel" (uid 777) moved to index 0.
  FlameChartTimelineData reloaded;
  reloaded.interned_string_pool = {"", "TargetKernel"};
  reloaded.entry_levels = {0};
  reloaded.entry_start_times = {200.0};
  reloaded.entry_total_times = {40.0};
  reloaded.entry_name_indices = {1};
  reloaded.non_zero_uids_by_event_index.Append(0, 777);
  reloaded.level_offsets = {0, 1};
  reloaded.level_event_indices = {0};
  reloaded.groups = {MakeThreadGroup("XLA Ops", -1, 0, 1, true, 1, 10)};

  timeline_.SetTimelineData(std::move(reloaded));
  EXPECT_EQ(timeline_.selected_event_index(), 0);
}

TEST_F(TimelineCompactionImGuiFixture,
       DirectSetTimelineDataDoesNotLeakStaleSavedSelection) {
  timeline_.SetTimelineData(MakeTwoEventUidData());
  timeline_.set_selected_event_index_for_test(0);

  // Direct SetTimelineData (without an external release call) preserves EventA
  // and must not leave EventA cached in saved_selection_state_.
  timeline_.SetTimelineData(MakeTwoEventUidData());
  EXPECT_EQ(timeline_.selected_event_index(), 0);

  // Deselecting and reloading must stay deselected (not resurrect EventA).
  timeline_.set_selected_event_index_for_test(-1);
  timeline_.SetTimelineData(MakeTwoEventUidData());
  EXPECT_EQ(timeline_.selected_event_index(), -1);

  // Re-select EventA, reload once, then switch to EventB and reload again:
  // EventB must stay selected (not revert to stale EventA).
  timeline_.set_selected_event_index_for_test(0);
  timeline_.SetTimelineData(MakeTwoEventUidData());
  EXPECT_EQ(timeline_.selected_event_index(), 0);

  timeline_.set_selected_event_index_for_test(1);
  timeline_.SetTimelineData(MakeTwoEventUidData());
  EXPECT_EQ(timeline_.selected_event_index(), 1);
}

TEST_F(TimelineCompactionImGuiFixture,
       RestoreSavedFullOverviewClearsStaleSavedSelection) {
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.SetTimelineData(MakeTwoEventUidData());
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(MakeTwoEventUidData());
  ASSERT_TRUE(timeline_.HasSavedFullOverview());

  // Capture EventA into saved_selection_state_ via release, then cancel back
  // to the saved overview.
  timeline_.set_selected_event_index_for_test(0);
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.selected_event_index(), -1);

  // A subsequent reload must stay deselected (not resurrect EventA).
  timeline_.SetTimelineData(MakeTwoEventUidData());
  EXPECT_EQ(timeline_.selected_event_index(), -1);
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactionOnColumnarDataPreservesRunTablesUidsHloRulesAndColors) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "short_op", "dominant_op"};
  data.hlo_module_table = {"", "module_main(1)"};
  data.hlo_op_table = {"", "fusion.dominant"};
  constexpr int kNumEvents = 300;
  data.level_offsets = {0, kNumEvents};
  for (int i = 0; i < kNumEvents; ++i) {
    const bool is_dom = (i == 5);
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(i * 10.0);
    data.entry_total_times.push_back(is_dom ? 9.0 : 1.0);
    data.entry_name_indices.push_back(is_dom ? 2 : 1);
    data.level_event_indices.push_back(i);
    data.sparse_entry_group_ids.Append(i, is_dom ? 77 : 11);
    data.sparse_entry_hlo_op_indices.Append(i, 1);
    if (is_dom) {
      data.non_zero_uids_by_event_index.Append(i, 9999);
      data.sparse_self_times.AppendPs(i, 4'500'000ULL);
    }
  }
  data.hlo_module_intervals.push_back(
      {{.start = 0.0, .end = 100.0, .module_index = 1}});
  data.hlo_op_intervals.push_back(
      {{.start = 0.0, .end = 100.0, .module_index = 1}});
  data.hlo_track_rules.push_back({
      .begin_entry = 0,
      .end_entry = static_cast<size_t>(kNumEvents),
      .default_module_index = 1,
      .is_xla_ops = true,
      .use_module_intervals = false,
  });
  data.groups = {MakeThreadGroup("XLA Ops", -1, 0, 1, true, 1, 10)};

  timeline_.set_max_uncompacted_overview_entries_for_test(64);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(std::move(data));
  EXPECT_GT(timeline_.EstimateRetainedEntryBytes(), 0u);

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  ASSERT_LT(compacted.entry_start_times.size(),
            static_cast<size_t>(kNumEvents));
  ASSERT_EQ(compacted.entry_name_indices.size(),
            compacted.entry_start_times.size());
  ASSERT_EQ(compacted.hlo_track_rules.size(), 1u);
  EXPECT_EQ(compacted.hlo_track_rules[0].begin_entry, 0u);
  EXPECT_EQ(compacted.hlo_track_rules[0].end_entry,
            compacted.entry_start_times.size());

  int remapped_dom = -1;
  for (size_t i = 0; i < compacted.entry_name_indices.size(); ++i) {
    if (compacted.entry_name_indices[i] == 2) {
      remapped_dom = static_cast<int>(i);
      break;
    }
  }
  ASSERT_GE(remapped_dom, 0);
  EXPECT_EQ(timeline_.GetEventName(remapped_dom), "dominant_op");
  EXPECT_EQ(compacted.non_zero_uids_by_event_index.Find(remapped_dom), 9999u);
  EXPECT_EQ(compacted.sparse_entry_group_ids.Find(remapped_dom), 77);
  EXPECT_EQ(compacted.GetEntryHloOp(remapped_dom), "fusion.dominant");
  EXPECT_EQ(compacted.GetEntryHloModule(remapped_dom), "module_main(1)");
  EXPECT_DOUBLE_EQ(compacted.GetEntrySelfTime(remapped_dom), 4.5);
  EXPECT_NE(timeline_.get_event_color_for_test(remapped_dom),
            timeline_.get_event_color_for_test(0));
}

TEST_F(TimelineCompactionImGuiFixture,
       ScrollRestorationPreservesAnchorWhenPrecedingTrackDespawnsOnStashPath) {
  FlameChartTimelineData initial_data = MakeTimelineData(
      {MakeProcessGroup("Process A"),
       MakeThreadGroup("Thread A.1", /*parent_index=*/0),
       MakeThreadGroup("Thread A.2", /*parent_index=*/0, /*start_level=*/1,
                       /*level_count=*/2),
       MakeThreadGroup("Padding", /*parent_index=*/0, /*start_level=*/3,
                       /*level_count=*/50)},
      /*num_levels=*/53);
  initial_data.interned_string_pool = {"", "OverviewEvent"};
  initial_data.entry_levels = {0};
  initial_data.entry_start_times = {10.0};
  initial_data.entry_total_times = {5.0};
  initial_data.entry_name_indices = {1};
  initial_data.level_event_indices = {0};
  initial_data.level_offsets[0] = 0;
  for (size_t i = 1; i < initial_data.level_offsets.size(); ++i) {
    initial_data.level_offsets[i] = 1;
  }

  ImGui::GetIO().DisplaySize = ImVec2(800.0f, 200.0f);
  timeline_.SetTimelineData(std::move(initial_data));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.set_is_incremental_loading(true);
  StepImGuiFrames(timeline_, 2);

  ImGuiWindow* const tracks_window = FindTracksWindow();
  ASSERT_NE(tracks_window, nullptr);

  const Pixel anchor_top =
      timeline_.GetGroupTop(&timeline_.timeline_data().groups[2]);
  timeline_.set_last_scroll_y_for_test(anchor_top);
  tracks_window->Scroll.y = anchor_top;
  StepImGuiFrames(timeline_, 2);

  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_TRUE(timeline_.HasSavedFullOverview());

  FlameChartTimelineData update_data = MakeTimelineData(
      {MakeProcessGroup("Process A"),
       MakeThreadGroup("Thread A.2", /*parent_index=*/0, /*start_level=*/0,
                       /*level_count=*/2),
       MakeThreadGroup("Padding", /*parent_index=*/0, /*start_level=*/2,
                       /*level_count=*/50)},
      /*num_levels=*/52);
  timeline_.SetTimelineData(std::move(update_data));
  StepImGuiFrames(timeline_, 3);

  const Pixel new_anchor_top =
      timeline_.GetGroupTop(&timeline_.timeline_data().groups[1]);
  EXPECT_LT(new_anchor_top, anchor_top);
  EXPECT_FLOAT_EQ(timeline_.last_scroll_y_for_test(), new_anchor_top);
  EXPECT_FLOAT_EQ(tracks_window->Scroll.y, new_anchor_top);
}

TEST(TimelineCompactionTest,
     StashFullOverviewRequiresExplicitRefetchAndIncrementalFetchEnabled) {
  auto make_overview_data = []() {
    return MakeSingleLevelUnpackedData(
        {.count = 1, .op_name = "op_0", .start_offset = 10.0, .duration = 5.0});
  };

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);

  // 1. Reload without PrepareForFilteredRefetch() must NOT stash.
  timeline.SetTimelineData(make_overview_data());
  timeline.MarkCurrentDataAsFullOverview();
  timeline.UpdateTimelineData([&]() { return make_overview_data(); });
  EXPECT_FALSE(timeline.HasSavedFullOverview());

  // 2. With incremental fetch disabled, PrepareForFilteredRefetch() +
  // ReleaseTimelineEntriesPreservingState() must NOT stash.
  timeline.SetTimelineData(make_overview_data());
  timeline.MarkCurrentDataAsFullOverview();
  timeline.set_incremental_fetch_enabled(false);
  timeline.PrepareForFilteredRefetch();
  timeline.ReleaseTimelineEntriesPreservingState();
  EXPECT_FALSE(timeline.HasSavedFullOverview());
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactionRespectsMemoryByteBudgetAndDefaultEntryBudget) {
  auto make_dense_data = [](int count) {
    FlameChartTimelineData data = MakeSingleLevelUnpackedData(
        {.count = count, .op_name = "short_op", .duration = 1.0});
    data.interned_string_pool.push_back("dominant_op");
    data.entry_total_times[7] = 9.0;
    data.entry_name_indices[7] = 2u;
    return data;
  };

  EXPECT_EQ(timeline_.max_uncompacted_overview_entries(),
            Timeline::kDefaultMaxUncompactedOverviewEntries);
  EXPECT_EQ(timeline_.max_uncompacted_overview_bytes(),
            Timeline::kDefaultMaxUncompactedOverviewBytes);

  // Under the default entry / 1.5 GiB memory budget, an 80-event overview
  // stays uncompacted at full resolution and keeps MIP pyramids lazy.
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(make_dense_data(80));
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);

  // Under the default budget, a 300-event overview stays uncompacted at full
  // resolution.
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(make_dense_data(300));
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  EXPECT_EQ(timeline_.timeline_data().entry_start_times.size(), 300u);
  const size_t base_bytes = timeline_.EstimateRetainedEntryBytes();
  EXPECT_GT(base_bytes, 300u * sizeof(double));

  // Non-columnar structures (sparse_entry_args, RLE runs, sparse_self_times,
  // HLO tables, UIDs, and flows) must be counted in EstimateRetainedEntryBytes
  // and trigger compaction when they push retained bytes over the byte budget.
  FlameChartTimelineData rich_data = make_dense_data(300);
  rich_data.hlo_module_table = {"", std::string(512, 'm')};
  rich_data.hlo_op_table = {"", std::string(512, 'o')};
  rich_data.sparse_entry_group_ids.Append(0, 42);
  rich_data.sparse_entry_hlo_module_indices.Append(0, 1);
  rich_data.sparse_entry_hlo_op_indices.Append(0, 1);
  rich_data.serial_present_runs.Append(0, 1);
  rich_data.sparse_self_times.AppendPs(0, 500'000ULL);
  rich_data.non_zero_uids_by_event_index.Append(0, 99);
  rich_data.flow_ids_by_event_index[0] = 7;
  for (size_t i = 0; i < 64; ++i) {
    rich_data.sparse_entry_args[i]["long_arg_key"] = std::string(256, 'x');
  }
  timeline_.set_max_uncompacted_overview_bytes_for_test(base_bytes + 4096);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(std::move(rich_data));
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_LT(timeline_.timeline_data().entry_start_times.size(), 300u);
}

TEST_F(TimelineCompactionImGuiFixture,
       StashFullOverviewCapsUncompactedOverviewsAtMaxStashEntries) {
  auto make_packed_data = [](int count) {
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "DenseOp"};
    data.packed_start_ps_.Reserve(count);
    data.packed_total_ps_.Reserve(count);
    data.compact_name_u16_.reserve(count);
    AppendPackedTimestamps(data, static_cast<size_t>(count),
                           /*start_offset_ps=*/0ULL,
                           /*step_ps=*/10'000'000ULL,
                           /*duration_ps=*/2'000'000ULL);
    for (int i = 0; i < count; ++i) {
      data.compact_name_u16_.push_back(0);
    }
    data.level_offsets = {0, static_cast<size_t>(count)};
    Group group = MakeThreadGroup("T0", -1, 0, 1, true, 1, 10);
    group.local_name_ids = {1};
    data.groups = {std::move(group)};
    return data;
  };
  // A packed uncompacted overview exceeding kMaxUncompactedOverviewStashEntries
  // (200,000) stays uncompacted under the 85M packed budget, and must NOT be
  // duplicated into saved_full_overview_ on a filtered refetch.
  const int over_stash_cap =
      static_cast<int>(Timeline::kMaxUncompactedOverviewStashEntries) + 1;
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(make_packed_data(over_stash_cap));
  ASSERT_FALSE(timeline_.is_compacted());
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.set_is_compacted(false);
  timeline_.UpdateTimelineData([&]() {
    return MakeSingleLevelUnpackedData({.count = 16, .op_name = "DenseOp"});
  });
  EXPECT_FALSE(timeline_.HasSavedFullOverview());

  // By contrast, a legacy unpacked overview exceeding
  // kMaxUncompactedOverviewStashEntries (200,000) compacts to MIP overview
  // rather than retaining all raw unpacked entries.
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData(
      {.count = over_stash_cap, .op_name = "DenseOp"}));
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_LT(timeline_.GetEntryCount(), static_cast<size_t>(over_stash_cap));
}

TEST_F(TimelineCompactionImGuiFixture,
       StashFullOverviewCompactsPreCompactedOverviewsAboveMaxStashEntries) {
  auto make_pre_compacted_overview = [](int count) {
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "DenseOp", "EarlyAnchorOp"};
    data.ReservePacked(static_cast<size_t>(count));
    data.entry_name_indices.assign(count, 1);
    data.entry_name_indices[0] = 2;
    AppendPackedTimestamps(data, static_cast<size_t>(count),
                           /*start_offset_ps=*/0ULL,
                           /*step_ps=*/10'000'000ULL,
                           /*duration_ps=*/2'000'000ULL);
    data.level_offsets = {0, static_cast<size_t>(count)};
    data.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)};
    return data;
  };

  const int over_stash_cap =
      static_cast<int>(Timeline::kMaxUncompactedOverviewStashEntries) + 5000;
  timeline_.SetTimelineData(make_pre_compacted_overview(over_stash_cap));
  timeline_.set_full_trace_loaded(false);
  timeline_.set_is_compacted(true);
  timeline_.set_window_at_full_resolution(false);
  timeline_.MarkCurrentDataAsFullOverview();
  // Packed overviews stay uncompacted across MarkCurrentDataAsFullOverview()
  // so the stash-compaction branch runs during the filtered refetch below.
  ASSERT_EQ(timeline_.GetEntryCount(), static_cast<size_t>(over_stash_cap));
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));

  // Simulate zoom-in clearing is_compacted_ before UpdateTimelineData runs.
  timeline_.PrepareForFilteredRefetch();
  timeline_.set_is_compacted(false);
  timeline_.set_window_at_full_resolution(true);
  timeline_.UpdateTimelineData(
      [&]() { return make_pre_compacted_overview(16); });
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  ASSERT_TRUE(timeline_.HasSavedFullOverview());

  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.is_showing_full_overview());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_LT(timeline_.GetEntryCount(), static_cast<size_t>(over_stash_cap));
  EXPECT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  timeline_.SetSearchQuery("EarlyAnchorOp");
  EXPECT_EQ(timeline_.get_search_results_count(), 1);
}

TEST_F(TimelineCompactionImGuiFixture,
       ReleaseTimelineEntriesPreservingStateStashCompactionPreservesFlags) {
  constexpr size_t kCustomBudget = 500'000;
  const int over_stash_cap =
      static_cast<int>(Timeline::kMaxUncompactedOverviewStashEntries) + 1000;
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "DenseOp"};
  data.ReservePacked(static_cast<size_t>(over_stash_cap));
  data.entry_name_indices.assign(over_stash_cap, 1);
  AppendPackedTimestamps(data, static_cast<size_t>(over_stash_cap),
                         /*start_offset_ps=*/0ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/2'000'000ULL);
  data.level_offsets = {0, static_cast<size_t>(over_stash_cap)};
  data.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)};

  timeline_.set_max_uncompacted_overview_entries_for_test(kCustomBudget);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_full_trace_loaded(true);
  timeline_.set_is_compacted(true);
  timeline_.set_window_at_full_resolution(true);
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_EQ(timeline_.GetEntryCount(), static_cast<size_t>(over_stash_cap));
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_TRUE(timeline_.full_trace_loaded());
  ASSERT_TRUE(timeline_.window_at_full_resolution());

  // Switch live flags to represent an incoming full-resolution zoom window,
  // then release entries so the stash path compacts the saved overview without
  // mutating the live Timeline flags or entry budget.
  timeline_.PrepareForFilteredRefetch();
  timeline_.set_is_compacted(false);
  timeline_.set_window_at_full_resolution(true);
  timeline_.ReleaseTimelineEntriesPreservingState();

  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.full_trace_loaded());
  EXPECT_TRUE(timeline_.window_at_full_resolution());
  EXPECT_EQ(timeline_.max_uncompacted_overview_entries(), kCustomBudget);
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);

  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_LT(timeline_.GetEntryCount(), static_cast<size_t>(over_stash_cap));
  EXPECT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);
  EXPECT_LT(timeline_.gpu_flame_instances_count_for_test(),
            static_cast<size_t>(over_stash_cap));
}

TEST_F(TimelineCompactionImGuiFixture,
       RestoreSavedFullOverviewRestoresGroupAccentColorsAndUpdatesOnThemeSwap) {
  FlameChartTimelineData overview;
  overview.interned_string_pool = {"", "AlphaKernel", "BetaKernel"};
  Group proc = MakeProcessGroup("Device 0", 0, 2, /*expanded=*/false, 1);
  Group t0 = MakeThreadGroup("Stream 0", 0, 0, 1, /*expanded=*/false, 1, 10);
  Group t1 = MakeThreadGroup("Stream 1", 0, 1, 1, /*expanded=*/false, 1, 11);
  proc.child_indices = {1, 2};
  proc.has_children = true;
  overview.groups = {proc, t0, t1};
  overview.entry_levels = {0, 1};
  overview.entry_start_times = {10.0, 20.0};
  overview.entry_total_times = {5.0, 5.0};
  overview.entry_name_indices = {1, 2};
  overview.level_offsets = {0, 1, 2};
  overview.level_event_indices = {0, 1};

  timeline_.SetTimelineData(overview);
  timeline_.MarkCurrentDataAsFullOverview();
  const ImU32 initial_t0_accent = timeline_.get_group_accent_color_for_test(1);
  const ImU32 initial_t1_accent = timeline_.get_group_accent_color_for_test(2);

  // Zoom into a sparse window where Stream 1 has 0 events (only 1 group).
  FlameChartTimelineData window_data;
  window_data.interned_string_pool = {"", "AlphaKernel"};
  window_data.groups = {MakeThreadGroup("Stream 0", -1, 0, 1, true, 1, 10)};
  window_data.entry_levels = {0};
  window_data.entry_start_times = {10.0};
  window_data.entry_total_times = {5.0};
  window_data.entry_name_indices = {1};
  window_data.level_offsets = {0, 1};
  window_data.level_event_indices = {0};

  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(window_data);
  ASSERT_TRUE(timeline_.HasSavedFullOverview());

  // 1. Same palette version: restoring overview restores all group accents.
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(1), initial_t0_accent);
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(2), initial_t1_accent);

  // 2. Palette changed while zoomed in: restoring overview recomputes accents
  // for the new palette immediately.
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(window_data);
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_TRUE(color_palette_.SetTraceColors({IM_COL32(250, 10, 20, 255)}).ok());
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(1),
            IM_COL32(250, 10, 20, 255));
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(2),
            IM_COL32(250, 10, 20, 255));
}

TEST_F(TimelineCompactionImGuiFixture,
       PaletteChangePreservesCompactedMipPyramidGeometryAndRecolorsTiles) {
  // 80 events compact down to < 64 MIP representatives on level 0.
  timeline_.set_max_uncompacted_overview_entries_for_test(40);
  timeline_.set_is_compacted(true);
  timeline_.set_data_time_range({0.0, 800.0});
  timeline_.SetVisibleRange({0.0, 800.0}, /*animate=*/false);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData(
      {.count = 80, .op_name = "CompactOp", .duration = 5.0}));

  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_LT(timeline_.timeline_data().entry_start_times.size(), 64u);
  const size_t initial_tile_count =
      timeline_.level_mip_pyramids_for_test()[0]
          .levels[Timeline::LevelMipPyramid::kNumMipLevels - 1]
          .tiles.size();
  ASSERT_GT(initial_tile_count, 0u);

  const ImU32 custom_red = IM_COL32(222, 33, 44, 255);
  ASSERT_TRUE(color_palette_.SetTraceColors({custom_red}).ok());
  RenderFrame();

  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  const Timeline::LevelMipPyramid& pyr =
      timeline_.level_mip_pyramids_for_test()[0];
  EXPECT_TRUE(pyr.has_pyramid);
  const std::vector<Timeline::LevelMipTile>& coarse_tiles =
      pyr.levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles;
  ASSERT_EQ(coarse_tiles.size(), initial_tile_count);
  EXPECT_THAT(coarse_tiles,
              Each(Field(&Timeline::LevelMipTile::blended_color, custom_red)));
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactTimelineDataToMipOverviewSkipsParentProcessGroups) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "narrow_event", "wide_event"};

  Group parent = MakeProcessGroup("ParentProcess", /*start_level=*/0,
                                  /*level_count=*/2, /*expanded=*/true,
                                  /*pid=*/1);
  parent.child_indices = {1, 2};
  parent.has_children = true;

  Group g_narrow = MakeThreadGroup("NarrowTrack", /*parent_index=*/0,
                                   /*start_level=*/0, /*level_count=*/1,
                                   /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  g_narrow.wide_name_ids = false;
  g_narrow.local_name_ids = {0, 1};
  g_narrow.name_offset = 0;

  Group g_wide = MakeThreadGroup("WideTrack", /*parent_index=*/0,
                                 /*start_level=*/1, /*level_count=*/1,
                                 /*expanded=*/true, /*pid=*/1, /*tid=*/11);
  g_wide.wide_name_ids = true;
  g_wide.name_offset = 0;

  constexpr size_t kEventsPerLevel = 120;
  data.groups = {parent, g_narrow, g_wide};
  data.level_offsets = {0, kEventsPerLevel, 2 * kEventsPerLevel};
  data.time_origin_ps = 0;

  constexpr uint64_t kStartOffsetPs = 1'000'000ULL;
  constexpr uint64_t kStepPs = 10'000'000ULL;
  for (int lvl = 0; lvl < 2; ++lvl) {
    for (size_t i = 0; i < kEventsPerLevel; ++i) {
      data.packed_start_ps_.PushBack(kStartOffsetPs +
                                     static_cast<uint64_t>(i) * kStepPs);
      data.packed_total_ps_.PushBack(
          static_cast<uint64_t>(1 + ((i + static_cast<size_t>(lvl)) % 7)) *
          1'000'000ULL);
    }
  }
  for (size_t i = 0; i < kEventsPerLevel; ++i) {
    data.compact_name_u16_.push_back(1);
    data.compact_name_u32_.push_back(2);
  }

  const size_t old_n = data.total_events();
  ASSERT_EQ(old_n, 2 * kEventsPerLevel);
  EXPECT_TRUE(data.HasContiguousLevelOrder());

  ConfigureCompactionBudget(timeline_);
  timeline_.set_data_time_range({0.0, 2000.0});
  timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& compacted_data = timeline_.timeline_data();
  ASSERT_LT(compacted_data.total_events(), old_n);
  ASSERT_GT(compacted_data.total_events(), 0u);
  EXPECT_EQ(compacted_data.packed_start_ps_.size(), timeline_.GetEntryCount());
  EXPECT_EQ(compacted_data.packed_total_ps_.size(), timeline_.GetEntryCount());
  EXPECT_EQ(compacted_data.compact_name_u16_.size() +
                compacted_data.compact_name_u32_.size(),
            compacted_data.total_events());
  const size_t narrow_count = compacted_data.LevelEventCount(0);
  const size_t wide_count = compacted_data.LevelEventCount(1);
  ASSERT_GT(narrow_count, 0u);
  ASSERT_GT(wide_count, 0u);
  EXPECT_EQ(compacted_data.compact_name_u16_.size(), narrow_count);
  EXPECT_EQ(compacted_data.compact_name_u32_.size(), wide_count);
  for (size_t i = 0; i < narrow_count; ++i) {
    EXPECT_EQ(timeline_.GetEventName(static_cast<int>(i)), "narrow_event")
        << "at narrow index " << i;
    const uint64_t start_ps = compacted_data.EntryStartPs(i);
    ASSERT_GE(start_ps, kStartOffsetPs);
    const uint64_t orig_i = (start_ps - kStartOffsetPs) / kStepPs;
    EXPECT_DOUBLE_EQ(compacted_data.EntryTotalUs(i),
                     static_cast<double>(1 + (orig_i % 7)))
        << "at narrow index " << i;
  }
  for (size_t i = narrow_count; i < narrow_count + wide_count; ++i) {
    EXPECT_EQ(timeline_.GetEventName(static_cast<int>(i)), "wide_event")
        << "at wide index " << i;
    const uint64_t start_ps = compacted_data.EntryStartPs(i);
    ASSERT_GE(start_ps, kStartOffsetPs);
    const uint64_t orig_i = (start_ps - kStartOffsetPs) / kStepPs;
    EXPECT_DOUBLE_EQ(compacted_data.EntryTotalUs(i),
                     static_cast<double>(1 + ((orig_i + 1) % 7)))
        << "at wide index " << i;
  }
}

TEST(TimelineCompactionTest,
     CompactTimelineDataShrinksSparseMapCapacityAndReleasesEmpty) {
  constexpr int kNumEvents = 10000;
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_max_uncompacted_overview_entries_for_test(64);
  timeline.set_is_compacted(false);

  FlameChartTimelineData data = MakeDenseOverviewData(kNumEvents);
  for (int i = 0; i < kNumEvents; ++i) {
    data.flow_ids_by_event_index[i] = static_cast<uint64_t>(i + 1);
    data.sparse_entry_args[static_cast<size_t>(i)] = {{"k", "v"}};
  }
  const size_t pre_flow_cap = data.flow_ids_by_event_index.capacity();
  const size_t pre_args_cap = data.sparse_entry_args.capacity();
  ASSERT_GE(pre_flow_cap, static_cast<size_t>(kNumEvents));
  ASSERT_GE(pre_args_cap, static_cast<size_t>(kNumEvents));

  timeline.SetTimelineData(std::move(data));
  timeline.set_is_compacted(true);
  timeline.MarkCurrentDataAsFullOverview();

  const FlameChartTimelineData& compacted = timeline.timeline_data();
  ASSERT_LT(compacted.entry_start_times.size(), 2500u);
  EXPECT_LT(compacted.flow_ids_by_event_index.capacity(), pre_flow_cap / 2);
  EXPECT_LT(compacted.sparse_entry_args.capacity(), pre_args_cap / 2);

  Timeline empty_survivor_tl(palette);
  empty_survivor_tl.set_max_uncompacted_overview_entries_for_test(64);
  empty_survivor_tl.set_is_compacted(false);
  FlameChartTimelineData drop_data = MakeDenseOverviewData(kNumEvents);
  drop_data.sparse_entry_args.reserve(4000);
  // Indices 1, 2, and 3 fall inside bin 0 where index 0 is dominant across all
  // three MIP levels, so zero sparse_entry_args entries survive compaction.
  for (size_t idx : {1u, 2u, 3u}) {
    drop_data.sparse_entry_args[idx] = {{"tag", "drop"}};
  }
  ASSERT_GT(drop_data.sparse_entry_args.capacity(), 2000u);
  empty_survivor_tl.SetTimelineData(std::move(drop_data));
  empty_survivor_tl.set_is_compacted(true);
  empty_survivor_tl.MarkCurrentDataAsFullOverview();
  EXPECT_TRUE(empty_survivor_tl.timeline_data().sparse_entry_args.empty());
  EXPECT_EQ(empty_survivor_tl.timeline_data().sparse_entry_args.capacity(), 0u);
}

TEST_F(TimelineCompactionImGuiFixture,
       RestoreSavedFullOverviewReconcilesStaleZoomedSearchIndices) {
  auto make_overview = []() {
    FlameChartTimelineData d =
        MakeSingleLevelUnpackedData({.count = 20,
                                     .op_name = "noise_op",
                                     .step = 100.0,
                                     .duration = 50.0,
                                     .contiguous = true});
    d.interned_string_pool.push_back("target_kernel");
    d.entry_name_indices[15] = 2u;
    return d;
  };
  auto make_zoomed = []() {
    return MakeSingleLevelUnpackedData({.count = 1,
                                        .op_name = "target_kernel",
                                        .start_offset = 1500.0,
                                        .duration = 50.0,
                                        .contiguous = true});
  };

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_data_time_range({0.0, 2000.0});
  timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
  timeline_.SetTimelineData(make_overview());
  timeline_.MarkCurrentDataAsFullOverview();

  timeline_.SetSearchQuery("target_kernel");
  ASSERT_EQ(timeline_.get_search_results_count(), 1);
  ASSERT_TRUE(timeline_.get_matching_event_indices_for_test().contains(15));
  ASSERT_FALSE(timeline_.get_matching_event_indices_for_test().contains(0));

  // Zoom into a window where the matching event sits at index 0.
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(make_zoomed());
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 0);
  ASSERT_TRUE(timeline_.get_matching_event_indices_for_test().contains(0));

  // Restoring the overview must reconcile loaded_index back to 15 (not 0).
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(15));
  EXPECT_FALSE(timeline_.get_matching_event_indices_for_test().contains(0));
  ASSERT_EQ(timeline_.get_search_results_for_test().size(), 1u);
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 15);
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactTimelineDataToMipOverviewRemapsDependenciesAndBoundsChecks) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "selected_op", "consumer_op",
                               "dropped_consumer_op", "filler_op"};
  data.groups = {
      MakeThreadGroup("XLA Ops", -1, 0, 2, /*expanded=*/true, 1, 10)};
  constexpr size_t kLevel1Count = 300;
  data.level_offsets = {0, 1, 1 + kLevel1Count};
  data.entry_levels.push_back(0);
  data.entry_start_times.push_back(10.0);
  data.entry_total_times.push_back(5.0);
  data.entry_name_indices.push_back(1u);
  for (size_t i = 0; i < kLevel1Count; ++i) {
    data.entry_levels.push_back(1);
    data.entry_start_times.push_back(20.0 + static_cast<double>(i) * 10.0);
    const bool is_consumer = (i == kLevel1Count - 1);
    // Place a short non-dominant consumer right after index 0 (which is kept as
    // the level's first event and bin-0 dominant event) so compaction drops it.
    const bool is_dropped_consumer = (i == 1);
    data.entry_total_times.push_back(is_consumer ? 9.0 : (i == 0 ? 8.0 : 1.0));
    data.entry_name_indices.push_back(
        is_consumer ? 2u : (is_dropped_consumer ? 3u : 4u));
  }

  DependencyEventRecorder recorder;
  recorder.AttachTo(timeline_);

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_is_compacted(true);
  timeline_.set_max_uncompacted_overview_entries_for_test(400);
  timeline_.set_data_time_range({0.0, 4000.0});
  timeline_.SetVisibleRange({0.0, 4000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));

  timeline_.set_hlo_dependency_arrows_enabled(true);
  timeline_.set_selected_event_index_for_test(0);
  timeline_.SetSelectedEventDependencies(
      /*operand_names=*/{},
      /*consumer_names=*/{"consumer_op", "dropped_consumer_op"});
  ASSERT_EQ(timeline_.consumer_event_indices().size(), 2u);
  const int old_consumer = timeline_.consumer_event_indices()[0];
  ASSERT_EQ(old_consumer, static_cast<int>(kLevel1Count));
  const int emits_before_compact = recorder.emit_count;

  // Trigger compaction directly via MarkCurrentDataAsFullOverview().
  ConfigureCompactionBudget(timeline_);
  timeline_.MarkCurrentDataAsFullOverview();

  const size_t compacted_n = timeline_.timeline_data().total_events();
  ASSERT_LT(compacted_n, 1 + kLevel1Count);
  ASSERT_EQ(timeline_.consumer_event_indices().size(), 1u);
  const int remapped_consumer = timeline_.consumer_event_indices()[0];
  EXPECT_GE(remapped_consumer, 0);
  EXPECT_LT(static_cast<size_t>(remapped_consumer), compacted_n);
  EXPECT_LT(remapped_consumer, old_consumer);
  EXPECT_EQ(timeline_.GetEventName(remapped_consumer), "consumer_op");
  EXPECT_EQ(recorder.emit_count, emits_before_compact + 1);
  EXPECT_EQ(recorder.last_index, 0);
  EXPECT_THAT(recorder.last_consumers, ElementsAre("consumer_op"));

  // Rendering dependency arrows after compaction must stay in bounds cleanly.
  RenderFrame();
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactTimelineDataToMipOverviewPreservesNamesWhenLevelCountIsZero) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "leaf_zero_count_op"};

  Group leaf = MakeThreadGroup("LeafZeroCount", /*parent_index=*/-1,
                               /*start_level=*/0, /*level_count=*/0,
                               /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  leaf.wide_name_ids = false;
  leaf.local_name_ids = {0, 1};
  leaf.name_offset = 0;

  constexpr size_t kEvents = 300;
  data.groups = {leaf};
  data.level_offsets = {0, kEvents};
  AppendPackedTimestamps(data, kEvents, /*start_offset_ps=*/1'000'000ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/5'000'000ULL);
  for (size_t i = 0; i < kEvents; ++i) {
    data.compact_name_u16_.push_back(1);
  }

  ConfigureCompactionBudget(timeline_);
  timeline_.set_data_time_range({0.0, 4000.0});
  timeline_.SetVisibleRange({0.0, 4000.0}, /*animate=*/false);
  // SetTimelineData() normalizes level_count from 0 to 1 before compaction.
  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  EXPECT_EQ(compacted.groups[0].level_count, 1);
  ASSERT_LT(compacted.total_events(), kEvents);
  ASSERT_GT(compacted.total_events(), 0u);
  for (size_t i = 0; i < compacted.total_events(); ++i) {
    EXPECT_EQ(timeline_.GetEventName(static_cast<int>(i)), "leaf_zero_count_op")
        << "at index " << i;
  }
}

TEST(TimelineCompactionTest,
     IndicesOnlyColumnsCompactionAndRestoreSearchRecompute) {
  ColorPalette palette = ColorPalette::Default();
  Timeline compact_timeline(palette);
  compact_timeline.set_max_uncompacted_overview_entries_for_test(64);
  FlameChartTimelineData dense_col = MakeSingleLevelUnpackedData(
      {.count = 200, .op_name = "short_op", .duration = 1.0});
  dense_col.interned_string_pool.push_back("dom_op");
  dense_col.entry_total_times[5] = 9.0;
  dense_col.entry_name_indices[5] = 2u;
  dense_col.non_zero_uids_by_event_index.Append(5, 777);
  dense_col.sparse_entry_args[5] = {{"k", "v"}};
  compact_timeline.set_is_compacted(true);
  compact_timeline.SetTimelineData(std::move(dense_col));
  compact_timeline.MarkCurrentDataAsFullOverview();
  EXPECT_LT(compact_timeline.timeline_data().entry_start_times.size(), 200u);
  compact_timeline.SetSearchQuery("dom_op");
  compact_timeline.PrepareForFilteredRefetch();
  compact_timeline.SetTimelineData(FlameChartTimelineData{
      .groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)}});
  ASSERT_TRUE(compact_timeline.RestoreSavedFullOverview());
  EXPECT_EQ(compact_timeline.get_search_results_count(), 1);
}

TEST(TimelineCompactionTest, RestoreSavedFullOverviewRecomputesEmptySearch) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  auto make_simple = [](absl::string_view name) {
    return MakeSingleLevelUnpackedData({.count = 1,
                                        .op_name = name,
                                        .duration = 10.0,
                                        .include_self_times_and_ids = true});
  };
  timeline.SetTimelineData(make_simple("target_op"));
  timeline.MarkCurrentDataAsFullOverview();
  timeline.set_stash_full_overview_on_next_update(true);
  timeline.UpdateTimelineData([&]() { return make_simple("other_op"); });
  timeline.SetSearchQuery("target_op");
  EXPECT_EQ(timeline.get_search_results_count(), 0);
  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_EQ(timeline.get_search_results_count(), 1);
}

TEST(TimelineCompactionTest,
     ByteBudgetStashCompactionRebuildsStalePaletteColors) {
  constexpr ImU32 kColorA = IM_COL32(200, 20, 20, 255);
  constexpr ImU32 kColorB = IM_COL32(20, 20, 200, 255);
  const std::vector<ImU32> new_palette = {kColorA, kColorB};
  const std::string dom_name = FindNameForColor("dom_", new_palette, kColorA);
  const std::string sub_name = FindNameForColor("sub_", new_palette, kColorB);
  ASSERT_FALSE(dom_name.empty());
  ASSERT_FALSE(sub_name.empty());

  auto make_level_data = [&](int count) {
    FlameChartTimelineData data =
        MakeSingleLevelUnpackedData({.count = count,
                                     .op_name = dom_name,
                                     .start_offset = 10.0,
                                     .step = 1.0,
                                     .duration = 0.6,
                                     .include_self_times_and_ids = true});
    data.interned_string_pool.push_back(sub_name);
    for (int i = 1; i < count; i += 2) {
      data.entry_name_indices[i] = 2u;
      data.entry_total_times[i] = 0.4;
      data.entry_self_times[i] = 0.4;
    }
    return data;
  };

  ColorPalette palette = ColorPalette::Default();
  Timeline stash_tl(palette);
  stash_tl.set_is_compacted(false);
  stash_tl.SetTimelineData(make_level_data(/*count=*/300));
  stash_tl.set_max_uncompacted_overview_entries_for_test(10000);
  stash_tl.set_max_uncompacted_overview_bytes_for_test(1);
  stash_tl.set_is_compacted(true);
  stash_tl.set_stash_full_overview_on_next_update(true);
  ASSERT_TRUE(palette.SetTraceColors(new_palette).ok());
  stash_tl.UpdateTimelineData([&]() { return make_level_data(/*count=*/10); });
  ASSERT_TRUE(stash_tl.RestoreSavedFullOverview());
  EXPECT_LT(stash_tl.timeline_data().entry_start_times.size(), 300u);
  EXPECT_EQ(stash_tl.get_event_color_for_test(0), kColorA);
  EXPECT_EQ(stash_tl.get_group_accent_color_for_test(0), kColorA);
  EXPECT_GT(stash_tl.gpu_flame_instances_count_for_test(), 0u);
  ASSERT_EQ(stash_tl.level_mip_pyramids_for_test().size(), 1u);
  size_t blended_multi_event_tiles = 0;
  for (const Timeline::LevelMipLevel& mip :
       stash_tl.level_mip_pyramids_for_test()[0].levels) {
    for (const Timeline::LevelMipTile& tile : mip.tiles) {
      if (tile.count >= 2) {
        // Pre-stash recoloring must run before non-dominant raw events are
        // discarded so each multi-event tile blends both new palette colors
        // rather than collapsing to the single dominant event color on restore.
        EXPECT_NE(tile.blended_color, kColorA);
        EXPECT_NE(tile.blended_color, kColorB);
        ++blended_multi_event_tiles;
      }
    }
  }
  EXPECT_GT(blended_multi_event_tiles, 0u);
}

TEST_F(TimelineCompactionImGuiFixture,
       BuildFallbackMapPicksLowestIndexAcrossDuplicateBucketsAfterRelease) {
  auto make_multi_track_data = [](bool swapped_indices) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", "DupKernel", "OtherKernel", "UnmatchedOp"};
    if (!swapped_indices) {
      d.entry_levels = {0, 1, 2, 1};
      d.entry_start_times = {10.0, 100.0, 300.0, 500.0};
      d.entry_total_times = {5.0, 20.0, 45.0, 15.0};
      d.entry_name_indices = {3, 1, 1, 2};
      d.level_offsets = {0, 1, 3, 4};
      d.level_event_indices = {0, 1, 3, 2};
    } else {
      d.entry_levels = {0, 2, 1, 1, 2};
      d.entry_start_times = {10.0, 100.0, 500.0, 300.0, 300.0};
      d.entry_total_times = {5.0, 20.0, 15.0, 45.0, 45.0};
      d.entry_name_indices = {3, 1, 2, 1, 1};
      d.level_offsets = {0, 1, 3, 5};
      d.level_event_indices = {0, 2, 3, 1, 4};
    }
    d.groups = {
        MakeThreadGroup("T_Unmatched", -1, 0, 1, true, 1, 10),
        MakeThreadGroup("T_Target", -1, 1, 2, true, 2, 20),
    };
    return d;
  };

  timeline_.SetTimelineData(make_multi_track_data(/*swapped_indices=*/false));
  timeline_.set_selected_event_index_for_test(2);  // DupKernel [300, 45].

  timeline_.SetSearchQuery("BackendSeededQuery");
  ParsedTraceEvents backend_results;
  backend_results.flame_events = {
      MakeCompleteTraceEvent(90001, 2, 20, "DupKernel", 300.0, 45.0),
      MakeCompleteTraceEvent(90002, 2, 20, "OtherKernel", 500.0, 15.0),
  };
  timeline_.SetSearchResults(backend_results);
  ASSERT_EQ(timeline_.get_search_results_count(), 2);

  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTimelineData(make_multi_track_data(/*swapped_indices=*/true));

  EXPECT_EQ(timeline_.selected_event_index(), 3);
  const std::vector<Timeline::SearchResult>& remapped =
      timeline_.get_search_results_for_test();
  ASSERT_EQ(remapped.size(), 2u);
  EXPECT_EQ(remapped[0].loaded_index, 2);
  EXPECT_EQ(remapped[1].loaded_index, 3);
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(3));
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(2));
}

TEST_F(TimelineCompactionImGuiFixture,
       EstimateRetainedEntryBytesSsoStringsAndNonStashReleaseClearsGpu) {
  // 1. EstimateRetainedEntryBytes does not double-count SSO strings and counts
  // strings right above the std::string SSO threshold as heap allocations, as
  // well as legacy flow/counter/level_to_group_index containers.
  const size_t sso_cap = std::string().capacity();
  FlameChartTimelineData sso_only;
  sso_only.entry_names.push_back(std::string(sso_cap, 's'));
  EXPECT_EQ(sso_only.ApproximateAllocatedBytes(),
            sso_only.entry_names.capacity() * sizeof(std::string));

  FlameChartTimelineData map_only;
  map_only.flow_ids_by_event_index[0] = 42ULL;
  EXPECT_EQ(map_only.ApproximateAllocatedBytes(),
            map_only.flow_ids_by_event_index.capacity() *
                (sizeof(std::pair<const int, uint64_t>) + 1));

  // Pin every packed, sparse, group-local, and auxiliary byte term accounted
  // for by ApproximateAllocatedBytes().
  struct ByteTermCase {
    absl::string_view label;
    size_t (*add_term)(FlameChartTimelineData&, const std::string&);
  };
  static constexpr ByteTermCase kByteTerms[] = {
      {"packed_start_ps",
       [](FlameChartTimelineData& d, const std::string&) {
         d.packed_start_ps_.PushBack(1'000'000ULL);
         return d.packed_start_ps_.AllocatedBytes();
       }},
      {"packed_total_ps",
       [](FlameChartTimelineData& d, const std::string&) {
         d.packed_total_ps_.PushBack(500'000ULL);
         return d.packed_total_ps_.AllocatedBytes();
       }},
      {"compact_name_u16",
       [](FlameChartTimelineData& d, const std::string&) {
         d.compact_name_u16_.push_back(1u);
         return d.compact_name_u16_.AllocatedBytes();
       }},
      {"compact_name_u32",
       [](FlameChartTimelineData& d, const std::string&) {
         d.compact_name_u32_.push_back(1u);
         return d.compact_name_u32_.AllocatedBytes();
       }},
      {"sparse_entry_group_ids",
       [](FlameChartTimelineData& d, const std::string&) {
         d.sparse_entry_group_ids.Append(0u, 7);
         return d.sparse_entry_group_ids.AllocatedBytes();
       }},
      {"sparse_entry_hlo_module_indices",
       [](FlameChartTimelineData& d, const std::string&) {
         d.sparse_entry_hlo_module_indices.Append(0u, 1u);
         return d.sparse_entry_hlo_module_indices.AllocatedBytes();
       }},
      {"sparse_entry_hlo_op_indices",
       [](FlameChartTimelineData& d, const std::string&) {
         d.sparse_entry_hlo_op_indices.Append(0u, 2u);
         return d.sparse_entry_hlo_op_indices.AllocatedBytes();
       }},
      {"serial_present_runs",
       [](FlameChartTimelineData& d, const std::string&) {
         d.serial_present_runs.Append(0u, 1u);
         return d.serial_present_runs.AllocatedBytes();
       }},
      {"sparse_self_times",
       [](FlameChartTimelineData& d, const std::string&) {
         d.sparse_self_times.AppendPs(0u, 250'000ULL);
         return d.sparse_self_times.AllocatedBytes();
       }},
      {"non_zero_uids_by_event_index",
       [](FlameChartTimelineData& d, const std::string&) {
         d.non_zero_uids_by_event_index.Append(0u, 9u);
         return d.non_zero_uids_by_event_index.AllocatedBytes();
       }},
      {"group_local_name_ids",
       [](FlameChartTimelineData& d, const std::string&) {
         Group group;
         group.local_name_ids.push_back(3u);
         d.groups.push_back(std::move(group));
         return VectorBytes(d.groups[0].local_name_ids);
       }},
      {"level_event_indices",
       [](FlameChartTimelineData& d, const std::string&) {
         d.level_event_indices.push_back(0);
         return VectorBytes(d.level_event_indices);
       }},
      {"level_offsets",
       [](FlameChartTimelineData& d, const std::string&) {
         d.level_offsets.push_back(0u);
         return VectorBytes(d.level_offsets);
       }},
      {"level_to_group_index",
       [](FlameChartTimelineData& d, const std::string&) {
         d.level_to_group_index.push_back(0);
         return VectorBytes(d.level_to_group_index);
       }},
      {"level_stats",
       [](FlameChartTimelineData& d, const std::string&) {
         d.level_stats.push_back(FlameChartTimelineData::LevelStats{});
         return VectorBytes(d.level_stats);
       }},
      {"interned_string_pool",
       [](FlameChartTimelineData& d, const std::string& heap_str) {
         d.interned_string_pool.push_back(heap_str);
         return VectorBytes(d.interned_string_pool) +
                HeapStrBytes(d.interned_string_pool[0]);
       }},
      {"hlo_module_table",
       [](FlameChartTimelineData& d, const std::string& heap_str) {
         d.hlo_module_table.push_back(heap_str);
         return VectorBytes(d.hlo_module_table) +
                HeapStrBytes(d.hlo_module_table[0]);
       }},
      {"hlo_op_table",
       [](FlameChartTimelineData& d, const std::string& heap_str) {
         d.hlo_op_table.push_back(heap_str);
         return VectorBytes(d.hlo_op_table) + HeapStrBytes(d.hlo_op_table[0]);
       }},
      {"flow_line_ranges_by_flow_id",
       [](FlameChartTimelineData& d, const std::string&) {
         d.flow_line_ranges_by_flow_id[1ULL] =
             FlameChartTimelineData::FlowLineRange{};
         return FlatMapBytes(d.flow_line_ranges_by_flow_id);
       }},
      {"flow_lines",
       [](FlameChartTimelineData& d, const std::string&) {
         d.flow_lines.push_back(FlowLine{});
         return VectorBytes(d.flow_lines);
       }},
      {"hlo_track_rules",
       [](FlameChartTimelineData& d, const std::string&) {
         d.hlo_track_rules.push_back(FlameChartTimelineData::HloTrackRule{});
         return VectorBytes(d.hlo_track_rules);
       }},
      {"hlo_module_intervals",
       [](FlameChartTimelineData& d, const std::string&) {
         d.hlo_module_intervals.push_back({ModuleInterval{}});
         return VectorBytes(d.hlo_module_intervals) +
                VectorBytes(d.hlo_module_intervals[0]);
       }},
      {"hlo_op_intervals",
       [](FlameChartTimelineData& d, const std::string&) {
         d.hlo_op_intervals.push_back({ModuleInterval{}});
         return VectorBytes(d.hlo_op_intervals) +
                VectorBytes(d.hlo_op_intervals[0]);
       }},
      {"sparse_entry_args",
       [](FlameChartTimelineData& d, const std::string& heap_str) {
         d.sparse_entry_args[0u][heap_str] = heap_str;
         const auto it = d.sparse_entry_args.at(0u).begin();
         return FlatMapBytes(d.sparse_entry_args) +
                FlatMapBytes(d.sparse_entry_args.at(0u)) +
                HeapStrBytes(it->first) + HeapStrBytes(it->second);
       }},
  };
  const std::string heap_str(sso_cap + 16, 'h');
  FlameChartTimelineData accounted;
  size_t expected_bytes = 0;
  for (const ByteTermCase& tc : kByteTerms) {
    SCOPED_TRACE(tc.label);
    const size_t delta = tc.add_term(accounted, heap_str);
    EXPECT_GT(delta, 0u);
    expected_bytes += delta;
    EXPECT_EQ(accounted.ApproximateAllocatedBytes(), expected_bytes);
  }

  auto make_single_named_data = [](std::string name) {
    FlameChartTimelineData data;
    data.entry_names = {std::move(name)};
    data.entry_levels = {0};
    data.entry_start_times = {0.0};
    data.entry_total_times = {1.0};
    data.groups = {MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10)};
    return data;
  };

  timeline_.SetTimelineData(make_single_named_data(std::string(sso_cap, 's')));
  const size_t sso_bytes = timeline_.EstimateRetainedEntryBytes();

  timeline_.SetTimelineData(
      make_single_named_data(std::string(sso_cap + 1, 'h')));
  const size_t just_over_sso_bytes = timeline_.EstimateRetainedEntryBytes();
  EXPECT_GT(just_over_sso_bytes, sso_bytes);

  FlameChartTimelineData enriched_data =
      make_single_named_data(std::string(128, 'x'));
  enriched_data.flow_ids_by_event_id[1] = {std::string(64, 'f')};
  enriched_data.flow_lines_by_flow_id[std::string(64, 'f')].push_back(
      FlowLine{});
  CounterData counter;
  counter.timestamps.assign(32, 1.0);
  counter.values.assign(32, 2.0);
  enriched_data.counter_data_by_group_index[0] = std::move(counter);
  timeline_.SetTimelineData(std::move(enriched_data));
  const size_t enriched_bytes = timeline_.EstimateRetainedEntryBytes();
  EXPECT_GT(enriched_bytes, sso_bytes + 512u);

  // 2. Non-stash ReleaseTimelineEntriesPreservingState releases
  // gpu_flame_instances_.
  constexpr int kDenseEvents = 300;
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData(
      {.count = kDenseEvents, .duration = 5.0, .contiguous = true}));
  EXPECT_EQ(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kDenseEvents));
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);

  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_FALSE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);
}

TEST_F(TimelineCompactionImGuiFixture,
       RestoreSavedFullOverviewBinarySearchDirectIdAndUnsortedSearchRebind) {
  Group proc = MakeProcessGroup("P0", /*start_level=*/0, /*level_count=*/2,
                                /*expanded=*/true, /*pid=*/1);
  proc.child_indices = {1};
  proc.has_children = true;
  Group thr = MakeThreadGroup("T0", /*parent_index=*/0, /*start_level=*/0,
                              /*level_count=*/2, /*expanded=*/true,
                              /*pid=*/1, /*tid=*/10);
  std::vector<TestPackedEvent> evs;
  evs.reserve(300);
  for (int i = 0; i < 300; ++i) {
    evs.push_back({.level = 1,
                   .start_ps = static_cast<uint64_t>(i * 10) * 1'000'000ULL,
                   .total_ps = 5'000'000ULL,
                   .name_id = (i == 50) ? 2u : 1u});
  }
  FlameChartTimelineData overview = MakePackedContiguousTimelineData(
      {"", "filler_op", "target_op"}, {proc, thr}, /*num_levels=*/2, evs);
  ASSERT_TRUE(overview.HasContiguousLevelOrder());
  ASSERT_TRUE(overview.all_levels_start_sorted);

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 1000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(overview));
  timeline_.MarkCurrentDataAsFullOverview();

  // 1. RestoreSavedFullOverview with binary-search fallback map.
  timeline_.SetSearchQuery("target_op");
  ParsedTraceEvents backend_results;
  backend_results.flame_events = {
      MakeCompleteTraceEvent(0, 1, 10, "target_op", 500.0, 5.0),
      MakeCompleteTraceEvent(0, 1, 10, "nonexistent_name", 501.0, 5.0),
      MakeCompleteTraceEvent(0, 999, 999, "target_op", 502.0, 5.0),
      MakeCompleteTraceEvent(0, 1, 10, "target_op", 500.0, 99.0),
      MakeCompleteTraceEvent(0, 1, 10, "target_op", 2999.0, 5.0),
  };
  timeline_.SetSearchResults(backend_results);
  timeline_.PrepareForFilteredRefetch();
  FlameChartTimelineData zoomed = MakePackedContiguousTimelineData(
      {"", "target_op"}, {proc, thr}, /*num_levels=*/2,
      {{.level = 0,
        .start_ps = 500'000'000ULL,
        .total_ps = 5'000'000ULL,
        .name_id = 1}});
  timeline_.SetTimelineData(std::move(zoomed));
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  // UpdateTimelineData reconciles search indices with
  // update_result_levels=false so existing overview result levels are preserved
  // during zoomed loads.
  EXPECT_THAT(timeline_.get_search_results_for_test(),
              Contains(AllOf(Field(&Timeline::SearchResult::pid, 1),
                             Field(&Timeline::SearchResult::tid, 10),
                             Field(&Timeline::SearchResult::name, "target_op"),
                             Field(&Timeline::SearchResult::start_time, 500.0),
                             Field(&Timeline::SearchResult::duration, 5.0),
                             Field(&Timeline::SearchResult::loaded_index, 0),
                             Field(&Timeline::SearchResult::level, 1))));
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(50));
  EXPECT_EQ(timeline_.get_matching_event_indices_for_test().size(), 1u);

  // 2. RestoreSavedFullOverview with entry_event_ids populated (direct ID).
  FlameChartTimelineData with_ids = MakePackedContiguousTimelineData(
      {"", "id_op"}, {proc, thr}, /*num_levels=*/2,
      {{.level = 1,
        .start_ps = 100'000'000ULL,
        .total_ps = 10'000'000ULL,
        .name_id = 1}});
  with_ids.entry_event_ids = {7777ULL};
  timeline_.SetTimelineData(std::move(with_ids));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.SetSearchQuery("id_op");
  ParsedTraceEvents id_results;
  id_results.flame_events = {
      MakeCompleteTraceEvent(7777ULL, 1, 10, "id_op", 100.0, 10.0),
  };
  timeline_.SetSearchResults(id_results);
  timeline_.PrepareForFilteredRefetch();
  FlameChartTimelineData empty_zoom;
  empty_zoom.groups = {proc, thr};
  empty_zoom.level_offsets = {0, 0, 0};
  timeline_.SetTimelineData(std::move(empty_zoom));
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(0));

  // 3. Fallback map with all_levels_start_sorted=false exercises the general
  // global_wanted_bits scan path.
  FlameChartTimelineData unsorted = MakePackedContiguousTimelineData(
      {"", "wanted_op", "noise_op"}, {proc, thr}, /*num_levels=*/2,
      {{.level = 1,
        .start_ps = 200'000'000ULL,
        .total_ps = 10'000'000ULL,
        .name_id = 1},
       {.level = 1,
        .start_ps = 100'000'000ULL,
        .total_ps = 10'000'000ULL,
        .name_id = 2}});
  unsorted.all_levels_start_sorted = false;
  timeline_.SetTimelineData(std::move(unsorted));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(FlameChartTimelineData{});
  timeline_.SetSearchQuery("wanted_op");
  ParsedTraceEvents unsorted_results;
  unsorted_results.flame_events = {
      MakeCompleteTraceEvent(0, 1, 10, "wanted_op", 200.0, 10.0),
  };
  timeline_.SetSearchResults(unsorted_results);
  ASSERT_EQ(timeline_.get_search_results_for_test().size(), 1u);
  ASSERT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, -1);
  ASSERT_EQ(timeline_.get_search_results_for_test()[0].level, -1);
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(0));
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 0);
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].level, 1);
}

TEST_F(TimelineCompactionImGuiFixture, UngroupedCompactNameU32Compaction) {
  FlameChartTimelineData ungrouped_big;
  ungrouped_big.interned_string_pool = {"", "u32_op"};
  constexpr size_t kUngroupedN = 300;
  ungrouped_big.level_offsets = {0, kUngroupedN};
  AppendPackedTimestamps(ungrouped_big, kUngroupedN,
                         /*start_offset_ps=*/1'000'000ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/4'000'000ULL);
  for (size_t i = 0; i < kUngroupedN; ++i) {
    ungrouped_big.compact_name_u32_.push_back(1u);
  }
  ConfigureCompactionBudget(timeline_);
  timeline_.set_data_time_range({0.0, 4000.0});
  timeline_.SetVisibleRange({0.0, 4000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(ungrouped_big));
  EXPECT_LT(timeline_.timeline_data().total_events(), kUngroupedN);
  EXPECT_EQ(timeline_.timeline_data().compact_name_u32_.size(),
            timeline_.timeline_data().total_events());
}

TEST_F(TimelineCompactionImGuiFixture,
       EffectiveMaxUncompactedOverviewEntriesAndBudgetGating) {
  timeline_.set_full_trace_loaded(true);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 200}));
  EXPECT_EQ(timeline_.EffectiveMaxUncompactedOverviewEntries(),
            Timeline::kMaxUncompactedOverviewStashEntries);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.full_trace_loaded());

  // Lowering the retained byte budget triggers overview compaction via the
  // production `MarkCurrentDataAsFullOverview(kCompactIfOverBudget)` path.
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_LT(timeline_.GetEntryCount(), 200u);
  timeline_.set_max_uncompacted_overview_bytes_for_test(
      Timeline::kDefaultMaxUncompactedOverviewBytes);

  FlameChartTimelineData packed = MakePackedContiguousTimelineData(
      {"", "op"}, {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)},
      /*num_levels=*/1,
      {{.level = 0,
        .start_ps = 1'000'000ULL,
        .total_ps = 2'000'000ULL,
        .name_id = 1}});
  timeline_.set_is_compacted(false);
  timeline_.set_full_trace_loaded(true);
  timeline_.SetTimelineData(std::move(packed));
  EXPECT_EQ(timeline_.EffectiveMaxUncompactedOverviewEntries(),
            Timeline::kDefaultMaxUncompactedOverviewEntries);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.full_trace_loaded());
}

TEST_F(TimelineCompactionImGuiFixture,
       NonContiguousCompactionPreservesCsrSentinelForOrphanEntry) {
  constexpr int kLevel0Events = 300;
  constexpr int kLevel1Events = 4;
  constexpr int kTotalEntries = kLevel0Events + kLevel1Events + 1;
  constexpr int kOrphanIndex = kLevel0Events + kLevel1Events;

  FlameChartTimelineData data;
  data.interned_string_pool = {"", "dense_op", "tail_op", "orphan_op"};
  data.groups = {MakeThreadGroup("T0", -1, 0, 2, true, 1, 10)};
  data.entry_levels.resize(kTotalEntries, 0);
  data.entry_start_times.resize(kTotalEntries, 0.0);
  data.entry_total_times.resize(kTotalEntries, 0.5);
  data.entry_name_indices.resize(kTotalEntries, 1);
  data.level_event_indices.reserve(kLevel0Events + kLevel1Events);

  for (int i = 0; i < kLevel0Events; ++i) {
    data.entry_levels[i] = 0;
    data.entry_start_times[i] = static_cast<double>(i);
    data.level_event_indices.push_back(i);
  }
  for (int i = 0; i < kLevel1Events; ++i) {
    const int idx = kLevel0Events + i;
    data.entry_levels[idx] = 1;
    data.entry_start_times[idx] = 1000.0 + static_cast<double>(i) * 10.0;
    data.entry_name_indices[idx] = 2;
    data.level_event_indices.push_back(idx);
  }
  // Orphan entry is present in entry columns but absent from
  // level_event_indices; selecting it keeps it in `kept_bits`.
  data.entry_levels[kOrphanIndex] = 1;
  data.entry_start_times[kOrphanIndex] = 5000.0;
  data.entry_name_indices[kOrphanIndex] = 3;
  data.level_offsets = {0, static_cast<size_t>(kLevel0Events),
                        static_cast<size_t>(kLevel0Events + kLevel1Events)};

  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_selected_event_index_for_test(kOrphanIndex);
  timeline_.set_is_compacted(true);
  timeline_.MarkCurrentDataAsFullOverview();

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  EXPECT_FALSE(compacted.HasContiguousLevelOrder());
  EXPECT_EQ(compacted.level_offsets.back(),
            compacted.level_event_indices.size());
  EXPECT_EQ(compacted.total_events(), compacted.level_event_indices.size() + 1);
  EXPECT_EQ(compacted.level_events(1).size(),
            static_cast<size_t>(kLevel1Events));
  EXPECT_GE(timeline_.selected_event_index(), 0);
  EXPECT_EQ(timeline_.GetEventName(timeline_.selected_event_index()),
            "orphan_op");
}

TEST_F(TimelineCompactionImGuiFixture,
       UncompactedOverviewExceedingByteBudgetIsNotStashed) {
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 20}));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();

  EXPECT_FALSE(timeline_.HasSavedFullOverview());
}

TEST(TimelineCompactionTest,
     UpdateTimelineDataClearsFlattenedGroupsBeforeBuilderCallback) {
  class FlattenedGroupsSpyTimeline : public Timeline {
   public:
    explicit FlattenedGroupsSpyTimeline(ColorPalette& palette)
        : Timeline(palette) {}
    size_t flattened_groups_size() const { return flattened_groups_.size(); }
  };

  ColorPalette palette = ColorPalette::Default();
  FlattenedGroupsSpyTimeline timeline(palette);
  timeline.SetTimelineData(
      MakeTimelineData({MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)}, 1));
  ASSERT_GT(timeline.flattened_groups_size(), 0u);

  size_t flattened_size_during_builder = 999u;
  timeline.UpdateTimelineData([&]() {
    flattened_size_during_builder = timeline.flattened_groups_size();
    return MakeTimelineData({MakeThreadGroup("T1", -1, 0, 1, true, 2, 20)}, 1);
  });

  EXPECT_EQ(flattened_size_during_builder, 0u);
  EXPECT_GT(timeline.flattened_groups_size(), 0u);
}

TEST_F(TimelineCompactionImGuiFixture,
       UnselectedReloadDoesNotFabricateSavedSelectionState) {
  FlameChartTimelineData initial =
      MakeTimelineData({MakeThreadGroup("T0", -1, 0, 1, true, 0, 0)}, 1);
  timeline_.SetTimelineData(std::move(initial));
  ASSERT_EQ(timeline_.selected_event_index(), -1);

  timeline_.UpdateTimelineData([]() {
    FlameChartTimelineData d;
    d.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 0, 0)};
    d.entry_names = {""};
    d.entry_levels = {0};
    d.entry_start_times = {0.0};
    d.entry_total_times = {0.0};
    d.entry_event_ids = {0};
    d.level_event_indices = {0};
    d.level_offsets = {0, 1};
    return d;
  });

  EXPECT_EQ(timeline_.selected_event_index(), -1);
}

TEST_F(TimelineCompactionImGuiFixture,
       StashPreservesOverviewWhenOnlyMipPyramidIsCompacted) {
  timeline_.set_max_uncompacted_overview_entries_for_test(64);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(MakeDenseOverviewData(400));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));

  // Clear live compaction flags without updating overview_is_compacted_ while
  // keeping the entry count above the stash entry limit so only the MIP
  // pyramid's `raw_events_compacted` flag marks the overview as compacted.
  timeline_.set_max_uncompacted_overview_entries_for_test(4);
  ASSERT_GT(timeline_.GetEntryCount(), 4u);
  timeline_.set_is_compacted(false);
  timeline_.set_stash_full_overview_on_next_update(true);
  timeline_.ReleaseTimelineEntriesPreservingState();

  EXPECT_TRUE(timeline_.HasSavedFullOverview());
}

TEST_F(TimelineCompactionImGuiFixture,
       StashDoesNotCompactOverviewWithinEntryAndByteLimits) {
  timeline_.set_max_uncompacted_overview_entries_for_test(1000);
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(MakeDenseOverviewData(300));
  timeline_.set_is_compacted(true);
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_EQ(timeline_.GetEntryCount(), 300u);
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));

  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.GetEntryCount(), 300u);
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));
}

TEST_F(TimelineCompactionImGuiFixture,
       PreCompactedOverviewUncompactableAboveStashLimitsIsNotStashed) {
  // 20 events on a single level (< kMinEventsForMipPyramid = 64), so MIP
  // compaction drops 0 entries even when forced for stashing.
  struct LimitCase {
    absl::string_view label;
    size_t max_entries;
    size_t max_bytes;
  };
  const std::vector<LimitCase> cases = {
      {"byte_budget_exceeded", Timeline::kDefaultMaxUncompactedOverviewEntries,
       1},
      {"entry_budget_exceeded", 10,
       Timeline::kDefaultMaxUncompactedOverviewBytes},
  };
  for (const LimitCase& tc : cases) {
    SCOPED_TRACE(tc.label);
    timeline_.set_max_uncompacted_overview_entries_for_test(tc.max_entries);
    timeline_.set_max_uncompacted_overview_bytes_for_test(tc.max_bytes);
    timeline_.set_is_compacted(false);
    timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 20}));
    timeline_.set_full_trace_loaded(false);
    timeline_.set_is_compacted(true);
    timeline_.set_window_at_full_resolution(false);
    timeline_.MarkCurrentDataAsFullOverview();
    // Upstream compaction flags must survive a no-op budget compaction.
    EXPECT_TRUE(timeline_.is_compacted());
    EXPECT_FALSE(timeline_.window_at_full_resolution());

    timeline_.PrepareForFilteredRefetch();
    timeline_.ReleaseTimelineEntriesPreservingState();
    EXPECT_FALSE(timeline_.HasSavedFullOverview());
    EXPECT_EQ(timeline_.timeline_data().total_events(), 0u);
    EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);
  }
}

TEST_F(TimelineCompactionImGuiFixture,
       PaletteSwapRecolorsActiveUncompactedAndBorrowedOverviewLevelsPerLevel) {
  // Choose 4 distinct colors for the post-swap palette so we can verify:
  // - Track 0 (active, uncompacted) keeps an area-weighted blend of kRed and
  //   kBlue (distinct from both pure colors), and
  // - Track 1 (unloaded, borrowed) gets kGreen from saved_full_overview_
  //   (distinct from kDefault0 = palette.GetTraceColor(0)).
  constexpr ImU32 kDefault0 = IM_COL32(10, 20, 30, 255);
  constexpr ImU32 kRed = IM_COL32(220, 20, 20, 255);
  constexpr ImU32 kBlue = IM_COL32(20, 20, 220, 255);
  constexpr ImU32 kGreen = IM_COL32(20, 200, 40, 255);
  const std::vector<ImU32> swapped_colors = {kDefault0, kRed, kBlue, kGreen};

  const std::string name_red =
      FindNameForColor("palette_op_", swapped_colors, kRed);
  const std::string name_blue =
      FindNameForColor("palette_op_", swapped_colors, kBlue);
  const std::string name_green =
      FindNameForColor("palette_op_", swapped_colors, kGreen);
  ASSERT_FALSE(name_red.empty());
  ASSERT_FALSE(name_blue.empty());
  ASSERT_FALSE(name_green.empty());

  auto make_groups = []() {
    Group proc = MakeProcessGroup("P0", 0, 2, /*expanded=*/true, /*pid=*/1);
    proc.child_indices = {1, 2};
    proc.has_children = true;
    Group t0 =
        MakeThreadGroup("ActiveTrack", 0, 0, 1, /*expanded=*/true, 1, 10);
    Group t1 =
        MakeThreadGroup("UnloadedTrack", 0, 1, 1, /*expanded=*/true, 1, 11);
    return std::vector<Group>{proc, t0, t1};
  };

  constexpr int kEventsPerTrack = 300;
  auto make_data = [&](bool include_track1) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", name_red, name_blue, name_green};
    d.groups = make_groups();
    // Level 0 (Track 0): alternating red (dur 6) and blue (dur 4) events so
    // each coarse MIP tile blends both colors rather than matching either one.
    for (int i = 0; i < kEventsPerTrack; ++i) {
      const int idx = static_cast<int>(d.entry_start_times.size());
      d.entry_levels.push_back(0);
      d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
      d.entry_total_times.push_back((i % 2 == 0) ? 6.0 : 4.0);
      d.entry_name_indices.push_back((i % 2 == 0) ? 1u : 2u);
      d.level_event_indices.push_back(idx);
    }
    const size_t level0_end = d.level_event_indices.size();
    if (include_track1) {
      for (int i = 0; i < kEventsPerTrack; ++i) {
        const int idx = static_cast<int>(d.entry_start_times.size());
        d.entry_levels.push_back(1);
        d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
        d.entry_total_times.push_back(5.0);
        d.entry_name_indices.push_back(3u);
        d.level_event_indices.push_back(idx);
      }
    }
    d.level_offsets = {0, level0_end, d.level_event_indices.size()};
    return d;
  };

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0}, /*animate=*/false);
  timeline_.SetTimelineData(make_data(/*include_track1=*/true));
  timeline_.MarkCurrentDataAsFullOverview();

  // Filtered refetch with track filtering keeping only Track 0 active on a
  // zoomed-in viewport so `Draw()` does not auto-restore the full overview.
  timeline_.SetVisibleRange({500.0, 700.0}, /*animate=*/false);
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetLoadedActiveTracks({{1, 10}});
  timeline_.SetTimelineData(make_data(/*include_track1=*/false));
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(1));

  // Swap palette and draw a frame to trigger per-level recoloring.
  ASSERT_TRUE(color_palette_.SetTraceColors(swapped_colors).ok());
  RenderFrame();

  // 1. Track 0 (uncompacted) keeps area-weighted blended colors, not single
  // dominant event colors.
  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2u);
  EXPECT_FALSE(pyramids[0].raw_events_compacted);
  bool saw_multi_event_blended_tile = false;
  for (const Timeline::LevelMipTile& tile :
       pyramids[0].levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles) {
    if (tile.count >= 2) {
      saw_multi_event_blended_tile = true;
      EXPECT_NE(tile.blended_color, kRed);
      EXPECT_NE(tile.blended_color, kBlue);
    }
  }
  EXPECT_TRUE(saw_multi_event_blended_tile);

  // 2. Track 1 (borrowed) gets Track 1's recolored tiles and accent (kGreen),
  // not default_trace_color (kDefault0).
  EXPECT_TRUE(pyramids[1].raw_events_compacted);
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(2), kGreen);
  const std::vector<Timeline::LevelMipTile>& borrowed_coarse_tiles =
      pyramids[1].levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles;
  ASSERT_FALSE(borrowed_coarse_tiles.empty());
  EXPECT_THAT(
      borrowed_coarse_tiles,
      Each(AllOf(Field(&Timeline::LevelMipTile::dominant_event_index, Eq(-1)),
                 Field(&Timeline::LevelMipTile::blended_color, Eq(kGreen)))));

  // 3. Restoring saved_full_overview_ uploads fresh GPU instances and preserves
  // the new palette colors.
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(2), kGreen);
}

TEST_F(TimelineCompactionImGuiFixture,
       ApproximateAllocatedBytesMatchesTimelineEstimateMinusEntryColors) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", std::string(128, 'a'),
                               std::string(128, 'b')};
  data.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)};
  data.entry_levels = {0, 0};
  data.entry_start_times = {10.0, 20.0};
  data.entry_total_times = {5.0, 5.0};
  data.entry_name_indices = {1, 2};
  data.level_event_indices = {0, 1};
  data.level_offsets = {0, 2};
  data.sparse_entry_args[0]["key"] = std::string(128, 'v');
  data.serial_present_runs.Append(0, 1);

  timeline_.SetTimelineData(std::move(data));
  const size_t data_bytes =
      timeline_.timeline_data().ApproximateAllocatedBytes();
  const size_t total_bytes = timeline_.EstimateRetainedEntryBytes();
  EXPECT_GT(data_bytes, 384u);
  EXPECT_GT(total_bytes, data_bytes);
  EXPECT_EQ((total_bytes - data_bytes) % sizeof(ImU32), 0u);

  FlameChartTimelineData copy = timeline_.timeline_data();
  copy.ReleaseEntryMemory();
  EXPECT_EQ(copy.ApproximateAllocatedBytes(), 0u);
}

TEST_F(TimelineCompactionImGuiFixture,
       StandaloneReleaseClearsDanglingIndicesAndDeselectionDropsSaved) {
  timeline_.SetTimelineData(MakeTwoEventUidData("T0"));
  timeline_.set_selected_event_index_for_test(0);
  timeline_.SetSearchQuery("EventA");
  ASSERT_EQ(timeline_.get_search_results_count(), 1);
  ASSERT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 0);

  // Standalone release must clear dangling indices pointing into freed data.
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_EQ(timeline_.selected_event_index(), -1);
  ASSERT_EQ(timeline_.get_search_results_count(), 1);
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, -1);

  // Deselecting between standalone release and the next reload must clear
  // saved_selection_state_ so the old event is not resurrected.
  timeline_.set_selected_event_index_for_test(-1);
  timeline_.SetTimelineData(MakeTwoEventUidData("T0"));
  EXPECT_EQ(timeline_.selected_event_index(), -1);
}

TEST_F(TimelineCompactionImGuiFixture,
       LiveOverviewNoopCompactionOverBudgetPreservesUpstreamCompactionFlags) {
  // 20 events on a single level (< kMinEventsForMipPyramid = 64) exceed the
  // entry/byte budgets but cannot drop any entries during MIP compaction.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_max_uncompacted_overview_entries_for_test(10);
  timeline_.set_is_compacted(true);
  timeline_.set_window_at_full_resolution(false);
  timeline_.SetTimelineData(
      MakeSingleLevelUnpackedData({.count = 20, .op_name = "small_op"}));

  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
  EXPECT_EQ(timeline_.GetEntryCount(), 20u);

  // Also verify with incremental fetch disabled: SetTimelineData must not clear
  // upstream compaction flags.
  timeline_.set_incremental_fetch_enabled(false);
  timeline_.set_max_uncompacted_overview_entries_for_test(1000);
  timeline_.set_is_compacted(true);
  timeline_.set_window_at_full_resolution(false);
  timeline_.SetTimelineData(
      MakeSingleLevelUnpackedData({.count = 20, .op_name = "small_op"}));
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.window_at_full_resolution());
}

TEST_F(TimelineCompactionImGuiFixture,
       StandaloneReleasePreservesAndClearsSelectedEventDependencies) {
  auto make_ops_data = [](bool include_selected) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", "operand_op", "selected_op", "consumer_op"};
    d.groups = {MakeThreadGroup("XLA Ops", -1, 0, 1, true, 1, 10)};
    auto add = [&](double start, uint32_t name_id) {
      const int idx = static_cast<int>(d.entry_start_times.size());
      d.entry_levels.push_back(0);
      d.entry_start_times.push_back(start);
      d.entry_total_times.push_back(5.0);
      d.entry_name_indices.push_back(name_id);
      d.level_event_indices.push_back(idx);
    };
    add(10.0, 1u);
    if (include_selected) {
      add(30.0, 2u);
    }
    add(50.0, 3u);
    d.level_offsets = {0, d.level_event_indices.size()};
    return d;
  };

  timeline_.set_hlo_dependency_arrows_enabled(true);
  DependencyEventRecorder recorder;
  recorder.AttachTo(timeline_);

  timeline_.SetTimelineData(make_ops_data(/*include_selected=*/true));
  timeline_.set_selected_event_index_for_test(1);
  timeline_.SetSelectedEventDependencies({"operand_op"}, {"consumer_op"});
  ASSERT_THAT(timeline_.producer_event_indices(), ElementsAre(0));
  ASSERT_THAT(timeline_.consumer_event_indices(), ElementsAre(2));
  const int initial_emits = recorder.emit_count;

  // 1. Standalone release followed by reload where selected_op survives:
  // dependencies must be re-resolved and emitted.
  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTimelineData(make_ops_data(/*include_selected=*/true));
  EXPECT_EQ(timeline_.selected_event_index(), 1);
  EXPECT_THAT(timeline_.producer_event_indices(), ElementsAre(0));
  EXPECT_THAT(timeline_.consumer_event_indices(), ElementsAre(2));
  EXPECT_GT(recorder.emit_count, initial_emits);
  EXPECT_EQ(recorder.last_index, 1);
  EXPECT_THAT(recorder.last_operands, ElementsAre("operand_op"));
  EXPECT_THAT(recorder.last_consumers, ElementsAre("consumer_op"));

  // 2. Standalone release followed by reload where selected_op is absent:
  // stale dependency arrows must be cleared and emitted.
  const int emits_before_missing = recorder.emit_count;
  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTimelineData(make_ops_data(/*include_selected=*/false));
  EXPECT_EQ(timeline_.selected_event_index(), -1);
  EXPECT_TRUE(timeline_.producer_event_indices().empty());
  EXPECT_TRUE(timeline_.consumer_event_indices().empty());
  EXPECT_GT(recorder.emit_count, emits_before_missing);
  EXPECT_EQ(recorder.last_index, -1);
  EXPECT_TRUE(recorder.last_operands.empty());
  EXPECT_TRUE(recorder.last_consumers.empty());

  // 3. Standalone release followed by RestoreSavedFullOverview: stale UI
  // dependencies must also be cleared and emitted.
  timeline_.SetTimelineData(make_ops_data(/*include_selected=*/true));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(make_ops_data(/*include_selected=*/true));
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  timeline_.set_selected_event_index_for_test(1);
  timeline_.SetSelectedEventDependencies({"operand_op"}, {"consumer_op"});
  const int emits_before_restore = recorder.emit_count;
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_GT(recorder.emit_count, emits_before_restore);
  EXPECT_EQ(recorder.last_index, -1);
  EXPECT_TRUE(recorder.last_operands.empty());
  EXPECT_TRUE(recorder.last_consumers.empty());
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactionDoesNotTruncate64BitSparseArgsKeyAndShrinksCompactNames) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "narrow_op"};
  Group grp = MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10);
  grp.wide_name_ids = false;
  grp.local_name_ids = {0, 1};
  grp.name_offset = 0;
  constexpr size_t kEvents = 300;
  data.groups = {grp};
  data.level_offsets = {0, kEvents};
  AppendPackedTimestamps(data, kEvents, /*start_offset_ps=*/0ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/5'000'000ULL);
  for (size_t i = 0; i < kEvents; ++i) {
    data.compact_name_u16_.push_back(1);
  }
  data.sparse_entry_args[0] = {{"real", "entry0"}};
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    const size_t huge_key = size_t{1} << 32;
    data.sparse_entry_args[huge_key] = {{"bogus", "aliased"}};
  }

  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  ASSERT_LT(compacted.total_events(), kEvents);
  // Compact name tail page is shrunk to exact size after compaction.
  EXPECT_EQ(compacted.compact_name_u16_.capacity(),
            compacted.compact_name_u16_.size());
  // Entry 0 keeps its real sparse args and is not overwritten by 2^32 key.
  ASSERT_TRUE(compacted.sparse_entry_args.contains(0));
  EXPECT_EQ(compacted.sparse_entry_args.at(0).at("real"), "entry0");
  EXPECT_FALSE(compacted.sparse_entry_args.at(0).contains("bogus"));
}

TEST_F(TimelineCompactionImGuiFixture,
       ReconcileSearchResultWithZeroEventIdSkipsZeroEntryEventId) {
  auto make_zero_id_data = []() {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", "noise_op", "target_op"};
    d.groups = {MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10)};
    d.entry_levels = {0, 0};
    d.entry_start_times = {10.0, 50.0};
    d.entry_total_times = {5.0, 8.0};
    d.entry_name_indices = {1u, 2u};
    d.entry_event_ids = {0ULL, 0ULL};
    d.level_event_indices = {0, 1};
    d.level_offsets = {0, 2};
    return d;
  };

  timeline_.SetTimelineData(make_zero_id_data());
  timeline_.SetSearchQuery("target_op");
  ParsedTraceEvents backend_results;
  backend_results.flame_events = {
      MakeCompleteTraceEvent(0ULL, 1, 10, "target_op", 50.0, 8.0),
  };
  timeline_.SetSearchResults(backend_results);

  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTimelineData(make_zero_id_data());

  ASSERT_EQ(timeline_.get_search_results_for_test().size(), 1u);
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 1);
  EXPECT_TRUE(timeline_.get_matching_event_indices_for_test().contains(1));
  EXPECT_FALSE(timeline_.get_matching_event_indices_for_test().contains(0));
}

TEST_F(TimelineCompactionImGuiFixture,
       StandaloneStashReleaseFreesDuplicateGroupLocalNameIds) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "local_op"};
  Group grp = MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10);
  grp.wide_name_ids = false;
  grp.local_name_ids = {0, 1};
  grp.name_offset = 0;
  data.groups = {grp};
  data.level_offsets = {0, 2};
  data.packed_start_ps_.PushBack(10'000'000ULL);
  data.packed_start_ps_.PushBack(30'000'000ULL);
  data.packed_total_ps_.PushBack(5'000'000ULL);
  data.packed_total_ps_.PushBack(5'000'000ULL);
  data.compact_name_u16_.push_back(1);
  data.compact_name_u16_.push_back(1);

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();

  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_EQ(timeline_.timeline_data().groups.size(), 1u);
  EXPECT_EQ(timeline_.timeline_data().groups[0].local_name_ids.capacity(), 0u);

  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.GetEventName(0), "local_op");
  EXPECT_EQ(timeline_.GetEventName(1), "local_op");
}

TEST_F(TimelineCompactionImGuiFixture,
       LiveCompactionDependenciesEmitOnShiftDropOrClearAndSkipWhenUnchanged) {
  auto make_two_level_data = [](bool selected_on_level1) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", "selected_op", "dropped_producer_op",
                              "kept_producer_op", "filler_op"};
    d.groups = {MakeThreadGroup("XLA Ops", -1, 0, 2, /*expanded=*/true, 1, 10)};
    constexpr size_t kDenseCount = 300;
    if (selected_on_level1) {
      d.level_offsets = {0, kDenseCount, kDenseCount + 1};
      for (size_t i = 0; i < kDenseCount; ++i) {
        d.entry_levels.push_back(0);
        d.entry_start_times.push_back(10.0 + static_cast<double>(i) * 10.0);
        d.entry_total_times.push_back(i == 0 ? 8.0 : 1.0);
        d.entry_name_indices.push_back(i == 0 ? 3u : 4u);
      }
      d.entry_levels.push_back(1);
      d.entry_start_times.push_back(5000.0);
      d.entry_total_times.push_back(5.0);
      d.entry_name_indices.push_back(1u);
    } else {
      d.level_offsets = {0, 1, 1 + kDenseCount};
      d.entry_levels.push_back(0);
      d.entry_start_times.push_back(5000.0);
      d.entry_total_times.push_back(5.0);
      d.entry_name_indices.push_back(1u);
      for (size_t i = 0; i < kDenseCount; ++i) {
        d.entry_levels.push_back(1);
        d.entry_start_times.push_back(10.0 + static_cast<double>(i) * 10.0);
        d.entry_total_times.push_back(i == 0 ? 8.0 : 1.0);
        d.entry_name_indices.push_back(i == 0 ? 3u : (i == 1 ? 2u : 4u));
      }
    }
    return d;
  };

  DependencyEventRecorder recorder;
  recorder.AttachTo(timeline_);
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_hlo_dependency_arrows_enabled(true);

  struct DepCompactionCase {
    absl::string_view label;
    bool selected_on_level1;
    int initial_selected;
    std::vector<std::string> operands;
    std::optional<int> move_selected_before_compact;
    bool expect_emit;
    int expected_index;  // -2 means "matches timeline_.selected_event_index() <
                         // 300".
    std::vector<std::string> expected_operands;
  };
  const std::vector<DepCompactionCase> cases = {
      {"selected_index_shifts",
       true,
       300,
       {"kept_producer_op"},
       std::nullopt,
       true,
       -2,
       {"kept_producer_op"}},
      {"dropped_producer",
       false,
       0,
       {"kept_producer_op", "dropped_producer_op"},
       std::nullopt,
       true,
       0,
       {"kept_producer_op"}},
      {"unchanged_skips_emit",
       false,
       0,
       {"kept_producer_op"},
       std::nullopt,
       false,
       0,
       {}},
      {"selection_moved_clears",
       false,
       0,
       {"kept_producer_op"},
       1,
       true,
       -1,
       {}},
      {"deselected_clears", false, 0, {"kept_producer_op"}, -1, true, -1, {}},
  };

  for (const DepCompactionCase& tc : cases) {
    SCOPED_TRACE(tc.label);
    ConfigureCompactionBudget(timeline_, /*max_entries=*/400,
                              Timeline::kDefaultMaxUncompactedOverviewBytes);
    timeline_.SetTimelineData(make_two_level_data(tc.selected_on_level1));
    timeline_.set_selected_event_index_for_test(tc.initial_selected);
    timeline_.SetSelectedEventDependencies(tc.operands, {});
    if (tc.move_selected_before_compact.has_value()) {
      timeline_.set_selected_event_index_for_test(
          *tc.move_selected_before_compact);
    }
    const int emits_before = recorder.emit_count;
    ConfigureCompactionBudget(timeline_);
    timeline_.MarkCurrentDataAsFullOverview();
    EXPECT_EQ(recorder.emit_count, emits_before + (tc.expect_emit ? 1 : 0));
    if (tc.expect_emit) {
      if (tc.expected_index == -2) {
        EXPECT_LT(recorder.last_index, 300);
        EXPECT_EQ(recorder.last_index, timeline_.selected_event_index());
      } else {
        EXPECT_EQ(recorder.last_index, tc.expected_index);
      }
      EXPECT_EQ(recorder.last_operands, tc.expected_operands);
      EXPECT_TRUE(recorder.last_consumers.empty());
    }
  }
}

TEST_F(TimelineCompactionImGuiFixture,
       StashGuardsAndDirectRestoreClearsActiveDependencies) {
  // 1. Empty timeline does not stash an overview.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.SetTimelineData(FlameChartTimelineData{});
  timeline_.set_stash_full_overview_on_next_update(true);
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_FALSE(timeline_.HasSavedFullOverview());

  // 2. MarkCurrentDataAsFullOverview does not compact when incremental fetch is
  // disabled, even when over budget.
  timeline_.set_incremental_fetch_enabled(false);
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 80}));
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_EQ(timeline_.GetEntryCount(), 80u);

  // 3. Secondary stash attempt while a saved overview already exists preserves
  // the original overview rather than overwriting it.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_max_uncompacted_overview_bytes_for_test(
      Timeline::kDefaultMaxUncompactedOverviewBytes);
  timeline_.SetTimelineData(
      MakeSingleLevelUnpackedData({.count = 4, .op_name = "orig_op"}));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetTimelineData(
      MakeSingleLevelUnpackedData({.count = 2, .op_name = "zoom_op"}));
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  timeline_.set_stash_full_overview_on_next_update(true);
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.HasSavedFullOverview());

  // 4. Direct RestoreSavedFullOverview() while active dependencies exist clears
  // and emits kSelectedEventDependencies without requiring standalone release.
  timeline_.SetTimelineData(MakeTwoEventUidData("XLA Ops"));
  DependencyEventRecorder recorder;
  recorder.AttachTo(timeline_);
  timeline_.set_hlo_dependency_arrows_enabled(true);
  timeline_.set_selected_event_index_for_test(0);
  timeline_.SetSelectedEventDependencies({}, {"EventB"});
  const int emits_before_restore = recorder.emit_count;
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(recorder.emit_count, emits_before_restore + 1);
  EXPECT_EQ(recorder.last_index, -1);
  EXPECT_EQ(timeline_.GetEntryCount(), 4u);
  EXPECT_EQ(timeline_.GetEventName(0), "orig_op");
}

TEST_F(TimelineCompactionImGuiFixture, ReconcileSearchAndSelectionEdgeCases) {
  auto make_id_data = [](ProcessId pid, ThreadId tid, absl::string_view gname,
                         bool include_group) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", "id_op", "fallback_op"};
    if (include_group) {
      d.groups = {
          MakeThreadGroup(gname, -1, 0, 1, /*expanded=*/true, pid, tid)};
    }
    d.entry_levels = {0, 0};
    d.entry_start_times = {10.0, 40.0};
    d.entry_total_times = {5.0, 6.0};
    d.entry_name_indices = {1u, 2u};
    d.entry_event_ids = {500ULL, 0ULL};
    d.level_event_indices = {0, 1};
    d.level_offsets = {0, 2};
    return d;
  };

  // 1. Mixed search results: one matched by event_id + one matched by fallback
  // ensures fallback map construction skips already-matched event_ids.
  timeline_.SetTimelineData(make_id_data(1, 10, "T0", /*include_group=*/true));
  timeline_.SetSearchQuery("op");
  ParsedTraceEvents mixed_results;
  mixed_results.flame_events = {
      MakeCompleteTraceEvent(500ULL, 1, 10, "id_op", 10.0, 5.0),
      MakeCompleteTraceEvent(0ULL, 1, 10, "fallback_op", 40.0, 6.0),
  };
  timeline_.SetSearchResults(mixed_results);
  timeline_.ReleaseTimelineEntriesPreservingState();
  timeline_.SetTimelineData(make_id_data(1, 10, "T0", /*include_group=*/true));
  ASSERT_EQ(timeline_.get_search_results_for_test().size(), 2u);
  EXPECT_EQ(timeline_.get_search_results_for_test()[0].loaded_index, 0);
  EXPECT_EQ(timeline_.get_search_results_for_test()[1].loaded_index, 1);

  // 2. Selection reload matching across pid/tid/group-name/ungrouped edges.
  timeline_.SetSearchQuery("");
  struct SelectionReloadCase {
    absl::string_view label;
    ProcessId initial_pid;
    ThreadId initial_tid;
    absl::string_view initial_group;
    bool initial_has_group;
    ProcessId next_pid;
    ThreadId next_tid;
    absl::string_view next_group;
    bool next_has_group;
    int expected_selected;
  };
  const std::vector<SelectionReloadCase> cases = {
      {"mismatched_pid", 1, 10, "T0", true, 2, 10, "T0", true, -1},
      {"mismatched_tid", 1, 10, "T0", true, 1, 20, "T0", true, -1},
      {"empty_group_skips_name_check", 1, 10, "", true, 1, 10, "Any", true, 0},
      {"ungrouped_retains_id_match", 0, 0, "", false, 0, 0, "", false, 0},
  };
  for (const SelectionReloadCase& tc : cases) {
    SCOPED_TRACE(tc.label);
    timeline_.SetTimelineData(make_id_data(tc.initial_pid, tc.initial_tid,
                                           tc.initial_group,
                                           tc.initial_has_group));
    timeline_.set_selected_event_index_for_test(0);
    timeline_.ReleaseTimelineEntriesPreservingState();
    timeline_.SetTimelineData(make_id_data(tc.next_pid, tc.next_tid,
                                           tc.next_group, tc.next_has_group));
    EXPECT_EQ(timeline_.selected_event_index(), tc.expected_selected);
  }
}

TEST_F(TimelineCompactionImGuiFixture,
       LookupEventColorAndMipPyramidDegenerateBounds) {
  // 1. Legacy entry_names lookup handles negative and out-of-range indices.
  FlameChartTimelineData legacy;
  legacy.entry_names = {"alpha_op"};
  legacy.entry_levels = {0};
  legacy.entry_start_times = {0.0};
  legacy.entry_total_times = {5.0};
  legacy.level_offsets = {0, 1};
  legacy.level_event_indices = {0};
  legacy.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)};
  timeline_.SetTimelineData(std::move(legacy));
  const ImU32 empty_color = GetColorForId("", color_palette_.GetTraceColors());
  EXPECT_EQ(timeline_.get_event_color_for_test(-1), empty_color);
  EXPECT_EQ(timeline_.get_event_color_for_test(999), empty_color);

  // Palette change before RebuildEntryColors must bypass stale cached colors.
  constexpr ImU32 kImmediateSwapColor = IM_COL32(12, 34, 56, 255);
  ASSERT_TRUE(color_palette_.SetTraceColors({kImmediateSwapColor}).ok());
  EXPECT_EQ(timeline_.get_event_color_for_test(0), kImmediateSwapColor);
  ASSERT_TRUE(
      color_palette_.SetTraceColors(ColorPalette::Default().GetTraceColors())
          .ok());

  // 1a. Negative event_index returns empty-string color even when
  // interned_string_pool[0] is non-empty and maps to a different color.
  const std::string distinct_pool0 = FindNameWithDifferentColor(
      "pool0_", color_palette_.GetTraceColors(), empty_color);
  ASSERT_FALSE(distinct_pool0.empty());
  ASSERT_NE(GetColorForId(distinct_pool0, color_palette_.GetTraceColors()),
            empty_color);
  FlameChartTimelineData interned = MakeSingleLevelUnpackedData({.count = 1});
  interned.interned_string_pool[0] = distinct_pool0;
  timeline_.SetTimelineData(std::move(interned));
  EXPECT_EQ(timeline_.get_event_color_for_test(-1), empty_color);

  // 1b. Exact kMinEventsForMipPyramid (64) boundary builds a pyramid on
  // compacted data, while 63 does not.
  timeline_.set_incremental_fetch_enabled(false);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 63}));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 64}));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  timeline_.set_is_compacted(false);

  // 2. Level with >= 64 invalid (-1) event indices skips MIP pyramid creation.
  FlameChartTimelineData invalid_indices;
  invalid_indices.interned_string_pool = {"", "op"};
  invalid_indices.groups = {MakeThreadGroup("T0", -1, 0, 1, true, 1, 10)};
  invalid_indices.entry_levels = {0};
  invalid_indices.entry_start_times = {1.0};
  invalid_indices.entry_total_times = {1.0};
  invalid_indices.entry_name_indices = {1u};
  invalid_indices.level_event_indices.assign(70, -1);
  invalid_indices.level_offsets = {0, 70};
  timeline_.SetTimelineData(std::move(invalid_indices));
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);

  // 3. Level with subnormal positive span underflowing bin_width to 0 skips
  // MIP pyramid creation cleanly (`!any_active`).
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData(
      {.count = 70,
       .op_name = "tiny_op",
       .step = 0.0,
       .duration = std::numeric_limits<double>::denorm_min()}));
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);

  // 4. Ungrouped compacted timeline (`grp == nullptr`) recolors cleanly on
  // palette change.
  FlameChartTimelineData ungrouped =
      MakeSingleLevelUnpackedData({.count = 120,
                                   .op_name = "ungrouped_op",
                                   .duration = 5.0,
                                   .contiguous = true});
  ungrouped.groups.clear();
  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(ungrouped));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  constexpr ImU32 kCustomColor = IM_COL32(55, 166, 211, 255);
  ASSERT_TRUE(color_palette_.SetTraceColors({kCustomColor}).ok());
  RenderFrame();
  const std::vector<Timeline::LevelMipTile>& tiles =
      timeline_.level_mip_pyramids_for_test()[0]
          .levels[Timeline::LevelMipPyramid::kNumMipLevels - 1]
          .tiles;
  ASSERT_FALSE(tiles.empty());
  EXPECT_THAT(tiles, Each(Field(&Timeline::LevelMipTile::blended_color,
                                Eq(kCustomColor))));
}

TEST_F(TimelineCompactionImGuiFixture, BorrowOverviewMipPyramidsEdgeCases) {
  auto make_counter_group = [](absl::string_view name, int start_level) {
    return Group{.type = Group::Type::kCounter,
                 .name = std::string(name),
                 .start_level = start_level,
                 .nesting_level = kThreadNestingLevel,
                 .expanded = true,
                 .level_count = 1,
                 .pid = 1,
                 .tid = 99};
  };

  auto add_events = [](FlameChartTimelineData& d, int level, int count) {
    for (int i = 0; i < count; ++i) {
      const int idx = static_cast<int>(d.entry_start_times.size());
      d.entry_levels.push_back(level);
      d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
      d.entry_total_times.push_back(5.0);
      d.entry_name_indices.push_back(1u);
      d.level_event_indices.push_back(idx);
    }
  };

  // Overview groups:
  // 0: Counter at thread nesting level (non-flame).
  // 1: Leaf flame with pid=0, tid=0 (level 1, 100 events).
  // 2: Leaf flame with pid=0, tid=11 (level 2, 100 events) -> active on
  // refetch. 3: Leaf flame with pid=1, tid=12 (level 3, 100 events) -> keeps 1
  // event. 4: Leaf flame with pid=1, tid=13 (level 4, 0 events) -> saved accent
  // == 0.
  FlameChartTimelineData overview;
  overview.interned_string_pool = {"", "borrow_op"};
  overview.groups = {
      make_counter_group("C0", 0),
      MakeThreadGroup("ZeroPidTid", -1, 1, 1, true, 0, 0),
      MakeThreadGroup("ZeroPidNonZeroTid", -1, 2, 1, true, 0, 11),
      MakeThreadGroup("PartiallyLoaded", -1, 3, 1, true, 1, 12),
      MakeThreadGroup("EmptySaved", -1, 4, 1, true, 1, 13),
  };
  overview.level_offsets.push_back(0);
  overview.level_offsets.push_back(0);  // Level 0 (counter).
  add_events(overview, 1, 100);
  overview.level_offsets.push_back(overview.level_event_indices.size());
  add_events(overview, 2, 100);
  overview.level_offsets.push_back(overview.level_event_indices.size());
  add_events(overview, 3, 100);
  overview.level_offsets.push_back(overview.level_event_indices.size());
  overview.level_offsets.push_back(overview.level_event_indices.size());

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_data_time_range({0.0, 2000.0});
  timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(overview));
  timeline_.MarkCurrentDataAsFullOverview();

  // Filtered refetch adds an extra track ("NewTrack") absent from the saved
  // overview, leaves ZeroPidTid unloaded (borrows pyramid), marks
  // ZeroPidNonZeroTid active (skips borrow), keeps 1 event with a distinct
  // color on PartiallyLoaded (non-zero accent + LevelEventCount > 0), and keeps
  // EmptySaved empty.
  constexpr ImU32 kColorA = IM_COL32(200, 30, 30, 255);
  constexpr ImU32 kColorB = IM_COL32(30, 30, 200, 255);
  const std::vector<ImU32> two_colors = {kColorA, kColorB};
  ASSERT_TRUE(color_palette_.SetTraceColors(two_colors).ok());
  const ImU32 overview_color = GetColorForId("borrow_op", two_colors);
  const std::string other_color_op =
      FindNameWithDifferentColor("alt_op_", two_colors, overview_color);
  ASSERT_FALSE(other_color_op.empty());
  const ImU32 refetch_color = GetColorForId(other_color_op, two_colors);

  FlameChartTimelineData refetch;
  refetch.interned_string_pool = {"", other_color_op};
  refetch.groups = {
      make_counter_group("C0", 0),
      MakeThreadGroup("ZeroPidTid", -1, 1, 1, true, 0, 0),
      MakeThreadGroup("ZeroPidNonZeroTid", -1, 2, 1, true, 0, 11),
      MakeThreadGroup("PartiallyLoaded", -1, 3, 1, true, 1, 12),
      MakeThreadGroup("EmptySaved", -1, 4, 1, true, 1, 13),
      MakeThreadGroup("NewTrack", -1, 5, 1, true, 1, 14),
  };
  refetch.level_offsets = {0, 0, 0, 0};
  add_events(refetch, 3, 1);
  refetch.level_offsets.push_back(refetch.level_event_indices.size());
  refetch.level_offsets.push_back(refetch.level_event_indices.size());
  refetch.level_offsets.push_back(refetch.level_event_indices.size());

  timeline_.SetVisibleRange({100.0, 200.0}, /*animate=*/false);
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetLoadedActiveTracks({{0, 11}});
  timeline_.SetTimelineData(std::move(refetch));

  EXPECT_TRUE(timeline_.is_level_raw_events_compacted_for_test(1));
  EXPECT_FALSE(timeline_.is_level_raw_events_compacted_for_test(2));
  EXPECT_FALSE(timeline_.is_level_raw_events_compacted_for_test(3));
  EXPECT_FALSE(timeline_.is_level_raw_events_compacted_for_test(4));
  EXPECT_FALSE(timeline_.is_level_raw_events_compacted_for_test(5));
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(1), overview_color);
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(3), refetch_color);
  EXPECT_EQ(timeline_.get_group_accent_color_for_test(4),
            timeline_.get_group_accent_color_for_test(5));
  EXPECT_NE(timeline_.get_group_accent_color_for_test(4), overview_color);
}

TEST_F(TimelineCompactionImGuiFixture, CompactNamesAndSignedSparseKeysEdges) {
  // 1. Ungrouped compact_name_u32_ shorter than total_events + negative signed
  // key in flow_ids_by_event_index.
  FlameChartTimelineData ungrouped;
  ungrouped.interned_string_pool = {"", "u32_op"};
  constexpr size_t kEvents = 200;
  ungrouped.level_offsets = {0, kEvents};
  AppendPackedTimestamps(ungrouped, kEvents, /*start_offset_ps=*/1'000'000ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/5'000'000ULL);
  // Intentionally shorter than kEvents to exercise the bounds check.
  for (size_t i = 0; i < 4; ++i) {
    ungrouped.compact_name_u32_.push_back(1u);
  }
  ungrouped.flow_ids_by_event_index[-1] = 999ULL;
  ungrouped.flow_ids_by_event_index[0] = 1001ULL;

  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(ungrouped));
  ASSERT_LT(timeline_.timeline_data().total_events(), kEvents);
  EXPECT_FALSE(timeline_.timeline_data().flow_ids_by_event_index.contains(-1));
  EXPECT_TRUE(timeline_.timeline_data().flow_ids_by_event_index.contains(0));

  // 2. Grouped compact_name_u16_ with counter group, non-empty child_indices
  // without has_children, negative/out-of-range start_level, oversized
  // level_count (end_level >= level_offsets.size()), and truncated src array.
  FlameChartTimelineData grouped;
  grouped.interned_string_pool = {"", "narrow_op"};
  Group counter_grp{.type = Group::Type::kCounter,
                    .name = "Counter",
                    .start_level = 0,
                    .nesting_level = kThreadNestingLevel,
                    .expanded = true,
                    .level_count = 1};
  Group child_list_grp = MakeThreadGroup("HasChildList", -1, 0, 1, true, 1, 10);
  child_list_grp.child_indices = {0};
  child_list_grp.has_children = false;
  Group oob_start_grp =
      MakeThreadGroup("OobStart", -1, kMaxTimelineLevels + 2, 1, true, 1, 12);
  Group oversized_end_grp = MakeThreadGroup(
      "OversizedEnd", -1, 0, kMaxTimelineLevels + 2, true, 1, 13);
  oversized_end_grp.wide_name_ids = false;
  oversized_end_grp.local_name_ids = {0, 1};
  oversized_end_grp.name_offset = 0;

  grouped.groups = {counter_grp, child_list_grp, oob_start_grp,
                    oversized_end_grp};
  grouped.level_offsets = {0, kEvents};
  AppendPackedTimestamps(grouped, kEvents, /*start_offset_ps=*/1'000'000ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/5'000'000ULL);
  // Intentionally shorter than kEvents to cover `pos < src.size()` false arm.
  for (size_t i = 0; i < 4; ++i) {
    grouped.compact_name_u16_.push_back(1);
  }
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(std::move(grouped));
  EXPECT_LT(timeline_.timeline_data().total_events(), kEvents);
  EXPECT_LE(timeline_.timeline_data().compact_name_u16_.size(), 4u);
}

TEST_F(TimelineCompactionImGuiFixture,
       RecolorCompactedLevelMipPyramidRespectsDominantZeroAndGroupAccent) {
  constexpr ImU32 kDefault0 = IM_COL32(10, 20, 30, 255);
  constexpr ImU32 kRed = IM_COL32(220, 20, 20, 255);
  constexpr ImU32 kBlue = IM_COL32(20, 20, 220, 255);
  constexpr ImU32 kGreen = IM_COL32(20, 200, 40, 255);
  const std::vector<ImU32> palette_colors = {kDefault0, kRed, kBlue, kGreen};
  const std::string red_op =
      FindNameForColor("recolor_op_", palette_colors, kRed);
  const std::string blue_op =
      FindNameForColor("recolor_op_", palette_colors, kBlue);
  const std::string green_op =
      FindNameForColor("recolor_op_", palette_colors, kGreen);
  ASSERT_FALSE(red_op.empty());
  ASSERT_FALSE(blue_op.empty());
  ASSERT_FALSE(green_op.empty());

  // 1. Tile 0 with dominant_event_index == 0 gets event 0's color (kRed), not
  // the group's fallback accent color (kBlue).
  FlameChartTimelineData dom0_data = MakeSingleLevelUnpackedData(
      {.count = 120, .op_name = blue_op, .duration = 1.0, .contiguous = true});
  dom0_data.interned_string_pool.push_back(red_op);
  dom0_data.entry_total_times[0] = 9.0;
  dom0_data.entry_name_indices[0] = 2u;
  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(dom0_data));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_TRUE(color_palette_.SetTraceColors(palette_colors).ok());
  RenderFrame();
  const std::vector<Timeline::LevelMipTile>& coarse =
      timeline_.level_mip_pyramids_for_test()[0]
          .levels[Timeline::LevelMipPyramid::kNumMipLevels - 1]
          .tiles;
  ASSERT_FALSE(coarse.empty());
  EXPECT_EQ(coarse[0].dominant_event_index, 0);
  EXPECT_EQ(coarse[0].blended_color, kRed);

  // 2. Compacted level with dominant_event_index == -1 and non-zero group
  // accent (from a sibling level in the same 2-level track) uses the group's
  // accent color (kGreen), not default_trace_color (kDefault0) or 0.
  auto make_two_lvl_track = [&](bool include_lvl1_events) {
    FlameChartTimelineData d;
    d.interned_string_pool = {"", green_op};
    d.groups = {MakeThreadGroup("MultiLvl", -1, 0, 2, true, 1, 20)};
    d.entry_levels.push_back(0);
    d.entry_start_times.push_back(10.0);
    d.entry_total_times.push_back(5.0);
    d.entry_name_indices.push_back(1u);
    d.level_event_indices.push_back(0);
    const size_t lvl0_end = d.level_event_indices.size();
    if (include_lvl1_events) {
      for (int i = 0; i < 120; ++i) {
        const int idx = static_cast<int>(d.entry_start_times.size());
        d.entry_levels.push_back(1);
        d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
        d.entry_total_times.push_back(5.0);
        d.entry_name_indices.push_back(1u);
        d.level_event_indices.push_back(idx);
      }
    }
    d.level_offsets = {0, lvl0_end, d.level_event_indices.size()};
    return d;
  };
  timeline_.set_max_uncompacted_overview_entries_for_test(10000);
  timeline_.set_max_uncompacted_overview_bytes_for_test(
      Timeline::kDefaultMaxUncompactedOverviewBytes);
  timeline_.set_is_compacted(false);
  timeline_.set_data_time_range({0.0, 2000.0});
  timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
  timeline_.SetTimelineData(make_two_lvl_track(/*include_lvl1_events=*/true));
  timeline_.MarkCurrentDataAsFullOverview();

  timeline_.SetVisibleRange({100.0, 200.0}, /*animate=*/false);
  timeline_.PrepareForFilteredRefetch();
  timeline_.SetLoadedActiveTracks({{99, 99}});
  timeline_.SetTimelineData(make_two_lvl_track(/*include_lvl1_events=*/false));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(1));
  // Clear active track filter so BorrowOverviewMipPyramids() returns early on
  // palette change and RecolorCompactedLevelMipPyramid() owns level 1's colors.
  timeline_.ClearLoadedActiveTracks();
  ASSERT_TRUE(color_palette_.SetTraceColors(palette_colors).ok());
  RenderFrame();
  const std::vector<Timeline::LevelMipTile>& lvl1_tiles =
      timeline_.level_mip_pyramids_for_test()[1]
          .levels[Timeline::LevelMipPyramid::kNumMipLevels - 1]
          .tiles;
  ASSERT_FALSE(lvl1_tiles.empty());
  EXPECT_THAT(
      lvl1_tiles,
      Each(AllOf(Field(&Timeline::LevelMipTile::dominant_event_index, Eq(-1)),
                 Field(&Timeline::LevelMipTile::blended_color, Eq(kGreen)))));
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactionBoundariesExactBudgetMultipleOf64LastAnchorAndEmptyRule) {
  // 1. Exact retained-byte budget boundary: retained == max does NOT compact;
  // retained > max (max = retained - 1) DOES compact.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_is_compacted(false);
  timeline_.set_full_trace_loaded(true);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 200}));
  const size_t exact_bytes = timeline_.EstimateRetainedEntryBytes();
  ASSERT_GT(exact_bytes, 1u);
  timeline_.set_max_uncompacted_overview_bytes_for_test(exact_bytes);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_TRUE(timeline_.full_trace_loaded());
  EXPECT_EQ(timeline_.GetEntryCount(), 200u);

  timeline_.set_max_uncompacted_overview_bytes_for_test(exact_bytes - 1);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_TRUE(timeline_.is_compacted());
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_LT(timeline_.GetEntryCount(), 200u);

  // 2. Uncompactable over-budget overview (< 64 events): clears
  // full_trace_loaded_ without setting is_compacted_ (`kept.size() == old_n`).
  timeline_.set_is_compacted(false);
  timeline_.set_full_trace_loaded(true);
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.SetTimelineData(MakeSingleLevelUnpackedData({.count = 20}));
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_FALSE(timeline_.full_trace_loaded());
  EXPECT_FALSE(timeline_.is_compacted());
  EXPECT_EQ(timeline_.GetEntryCount(), 20u);

  // 3. Contiguous compaction with old_n == 256 (exact multiple of 64),
  // non-dominant last anchor event, GroupIdRuns ending at 256, and an
  // HloTrackRule whose entries are all dropped.
  constexpr size_t kExact64Multiple = 256;
  FlameChartTimelineData data =
      MakeSingleLevelUnpackedData({.count = static_cast<int>(kExact64Multiple),
                                   .op_name = "filler_op",
                                   .duration = 0.1,
                                   .contiguous = true});
  data.interned_string_pool.push_back("dominant_penultimate");
  data.interned_string_pool.push_back("last_anchor_op");
  data.entry_total_times[0] = 9.0;
  data.entry_total_times[kExact64Multiple - 2] = 9.0;
  data.entry_name_indices[kExact64Multiple - 2] = 2u;
  data.entry_name_indices[kExact64Multiple - 1] = 3u;
  data.sparse_entry_group_ids.AppendRange(0, kExact64Multiple, 77);
  data.hlo_track_rules.push_back({.begin_entry = 1, .end_entry = 2});

  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  ASSERT_LT(compacted.total_events(), kExact64Multiple);
  ASSERT_GT(compacted.total_events(), 0u);
  EXPECT_EQ(
      timeline_.GetEventName(static_cast<int>(compacted.total_events() - 1)),
      "last_anchor_op");
  EXPECT_TRUE(compacted.entry_levels.empty());
  EXPECT_EQ(compacted.entry_levels.capacity(), 0u);
  EXPECT_TRUE(compacted.hlo_track_rules.empty());
  EXPECT_EQ(compacted.sparse_entry_group_ids.Find(compacted.total_events() - 1),
            std::optional<int64_t>(77));
}

TEST_F(TimelineCompactionImGuiFixture,
       MipPyramidTileMergesOverlappingNestedAndDisjointOccupiedDuration) {
  // 130-event level (> coarsest kMipBinCounts[2] == 128) where bin 0 merges
  // [0, 10), overlapping [6, 14), nested [7, 9), and disjoint [15, 18), while
  // the remaining 126 events start at >= 200.0 so they fall in later bins.
  // Union occupied duration is (14 - 0) + (18 - 15) = 17.0.
  FlameChartTimelineData data = MakeSingleLevelUnpackedData(
      {.count = 130, .op_name = "mip_op", .step = 50.0, .duration = 1.0});
  data.entry_start_times[0] = 0.0;
  data.entry_total_times[0] = 10.0;
  data.entry_start_times[1] = 6.0;
  data.entry_total_times[1] = 8.0;
  data.entry_start_times[2] = 7.0;
  data.entry_total_times[2] = 2.0;
  data.entry_start_times[3] = 15.0;
  data.entry_total_times[3] = 3.0;

  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);

  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  const Timeline::LevelMipPyramid& pyramid =
      timeline_.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyramid.has_pyramid);
  const std::vector<Timeline::LevelMipTile>& tiles =
      pyramid.levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles;
  ASSERT_FALSE(tiles.empty());
  EXPECT_EQ(tiles[0].count, 4);
  EXPECT_DOUBLE_EQ(tiles[0].min_start, 0.0);
  EXPECT_DOUBLE_EQ(tiles[0].max_end, 18.0);
  EXPECT_DOUBLE_EQ(tiles[0].total_occupied_dur, 17.0);
}

TEST_F(TimelineCompactionImGuiFixture,
       CompactGroupCompactNamesBoundsSharedU16AndU32ArraysAndPackedTotals) {
  constexpr size_t kEventsPerLevel = 120;
  constexpr uint64_t kStartOffsetPs = 1'000'000ULL;
  constexpr uint64_t kStepPs = 10'000'000ULL;

  FlameChartTimelineData data;
  data.interned_string_pool = {"", "u16_first", "u16_second", "u32_first",
                               "u32_second"};

  Group g_u16_first = MakeThreadGroup("U16First", /*parent_index=*/-1,
                                      /*start_level=*/0, /*level_count=*/1,
                                      /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  g_u16_first.wide_name_ids = false;
  g_u16_first.local_name_ids = {0, 1};
  g_u16_first.name_offset = 0;

  Group g_u16_second = MakeThreadGroup("U16Second", /*parent_index=*/-1,
                                       /*start_level=*/1, /*level_count=*/1,
                                       /*expanded=*/true, /*pid=*/1,
                                       /*tid=*/11);
  g_u16_second.wide_name_ids = false;
  g_u16_second.local_name_ids = {0, 2};
  g_u16_second.name_offset = kEventsPerLevel;

  Group g_u32_first = MakeThreadGroup("U32First", /*parent_index=*/-1,
                                      /*start_level=*/2, /*level_count=*/1,
                                      /*expanded=*/true, /*pid=*/1, /*tid=*/12);
  g_u32_first.wide_name_ids = true;
  g_u32_first.name_offset = 0;

  Group g_u32_second = MakeThreadGroup("U32Second", /*parent_index=*/-1,
                                       /*start_level=*/3, /*level_count=*/1,
                                       /*expanded=*/true, /*pid=*/1,
                                       /*tid=*/13);
  g_u32_second.wide_name_ids = true;
  g_u32_second.name_offset = kEventsPerLevel;

  data.groups = {g_u16_first, g_u16_second, g_u32_first, g_u32_second};
  data.level_offsets = {0, kEventsPerLevel, 2 * kEventsPerLevel,
                        3 * kEventsPerLevel, 4 * kEventsPerLevel};
  data.time_origin_ps = 0;

  for (int lvl = 0; lvl < 4; ++lvl) {
    for (size_t i = 0; i < kEventsPerLevel; ++i) {
      data.packed_start_ps_.PushBack(kStartOffsetPs +
                                     static_cast<uint64_t>(i) * kStepPs);
      data.packed_total_ps_.PushBack(
          static_cast<uint64_t>(1 + ((i + static_cast<size_t>(lvl)) % 7)) *
          1'000'000ULL);
    }
  }
  for (size_t i = 0; i < 2 * kEventsPerLevel; ++i) {
    data.compact_name_u16_.push_back(1);
  }
  for (size_t i = 0; i < kEventsPerLevel; ++i) {
    data.compact_name_u32_.push_back(3u);
  }
  for (size_t i = 0; i < kEventsPerLevel; ++i) {
    data.compact_name_u32_.push_back(4u);
  }

  ConfigureCompactionBudget(timeline_);
  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& compacted = timeline_.timeline_data();
  ASSERT_LT(compacted.total_events(), 4 * kEventsPerLevel);
  ASSERT_GT(compacted.total_events(), 0u);
  EXPECT_EQ(compacted.packed_start_ps_.size(), timeline_.GetEntryCount());
  EXPECT_EQ(compacted.packed_total_ps_.size(), timeline_.GetEntryCount());
  EXPECT_EQ(
      compacted.compact_name_u16_.size() + compacted.compact_name_u32_.size(),
      timeline_.GetEntryCount());

  const size_t c0 = compacted.LevelEventCount(0);
  const size_t c1 = compacted.LevelEventCount(1);
  const size_t c2 = compacted.LevelEventCount(2);
  const size_t c3 = compacted.LevelEventCount(3);
  ASSERT_GT(c0, 0u);
  ASSERT_GT(c1, 0u);
  ASSERT_GT(c2, 0u);
  ASSERT_GT(c3, 0u);

  EXPECT_EQ(compacted.compact_name_u16_.size(), c0 + c1);
  EXPECT_EQ(compacted.compact_name_u32_.size(), c2 + c3);
  ASSERT_EQ(compacted.groups.size(), 4u);
  EXPECT_EQ(compacted.groups[0].name_offset, 0u);
  EXPECT_EQ(compacted.groups[1].name_offset, c0);
  EXPECT_EQ(compacted.groups[2].name_offset, 0u);
  EXPECT_EQ(compacted.groups[3].name_offset, c2);

  static constexpr absl::string_view kExpectedNames[4] = {
      "u16_first", "u16_second", "u32_first", "u32_second"};
  for (int lvl = 0; lvl < 4; ++lvl) {
    const size_t begin = compacted.level_offsets[lvl];
    const size_t end = compacted.level_offsets[lvl + 1];
    for (size_t idx = begin; idx < end; ++idx) {
      EXPECT_EQ(timeline_.GetEventName(static_cast<int>(idx)),
                kExpectedNames[lvl])
          << "at level " << lvl << " idx " << idx;
      const uint64_t start_ps = compacted.EntryStartPs(idx);
      ASSERT_GE(start_ps, kStartOffsetPs);
      const uint64_t orig_i = (start_ps - kStartOffsetPs) / kStepPs;
      EXPECT_DOUBLE_EQ(
          compacted.EntryTotalUs(idx),
          static_cast<double>(1 + ((orig_i + static_cast<uint64_t>(lvl)) % 7)))
          << "at level " << lvl << " idx " << idx;
    }
  }
}

constexpr int kFullFidelityDenseEvents = 300;

struct OverviewFlags {
  bool is_compacted = false;
  bool full_trace_loaded = false;
  bool window_at_full_resolution = false;
};

constexpr OverviewFlags kPartialOverview = {};
constexpr OverviewFlags kCompactedOverview = {.is_compacted = true};
constexpr OverviewFlags kFullResOverview = {
    .full_trace_loaded = true,
    .window_at_full_resolution = true,
};

void SetOverviewFlags(Timeline& timeline, const OverviewFlags& flags) {
  timeline.set_is_compacted(flags.is_compacted);
  timeline.set_full_trace_loaded(flags.full_trace_loaded);
  timeline.set_window_at_full_resolution(flags.window_at_full_resolution);
}

Matcher<const Timeline&> HasOverviewFlags(const OverviewFlags& flags) {
  return AllOf(
      Property("is_compacted", &Timeline::is_compacted, flags.is_compacted),
      Property("full_trace_loaded", &Timeline::full_trace_loaded,
               flags.full_trace_loaded),
      Property("window_at_full_resolution",
               &Timeline::window_at_full_resolution,
               flags.window_at_full_resolution));
}

FlameChartTimelineData MakeContiguousUnpackedData(
    int count = kFullFidelityDenseEvents) {
  return MakeSingleLevelUnpackedData(
      {.count = count, .duration = 5.0, .contiguous = true});
}

FlameChartTimelineData MakeSingleLevelPackedData(int count) {
  const size_t event_count = static_cast<size_t>(count);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "DenseOp"};
  data.ReservePacked(event_count);
  AppendPackedTimestamps(data, event_count, /*start_offset_ps=*/0ULL,
                         /*step_ps=*/10'000'000ULL,
                         /*duration_ps=*/5'000'000ULL);
  data.compact_name_u16_.resize(event_count);
  data.level_offsets = {0, event_count};
  Group group = MakeThreadGroup("T0", -1, 0, 1, /*expanded=*/true, 1, 10);
  group.local_name_ids = {1};
  data.groups = {std::move(group)};
  return data;
}

TEST_F(TimelineCompactionImGuiFixture,
       FullFidelityModeBudgetBoundariesAndFormatCaps) {
  static_assert(Timeline::kMaxFullFidelityEvents == 85'000'000);
  static_assert(Timeline::kDefaultMaxUncompactedOverviewEntries ==
                Timeline::kMaxFullFidelityEvents);
  EXPECT_TRUE(Timeline::CanUseFullFidelityForEventCount(0));
  EXPECT_TRUE(Timeline::CanUseFullFidelityForEventCount(
      Timeline::kMaxFullFidelityEvents));
  EXPECT_FALSE(Timeline::CanUseFullFidelityForEventCount(
      Timeline::kMaxFullFidelityEvents + 1));
  EXPECT_FALSE(timeline_.full_fidelity_mode());
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());

  timeline_.set_full_fidelity_mode(true);
  EXPECT_TRUE(timeline_.full_fidelity_mode());
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());

  timeline_.SetTimelineData(MakeSingleLevelPackedData(1));
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());

  // Unpacked legacy SoA stores are capped at
  // kMaxUncompactedOverviewStashEntries, while packed stores use the higher
  // kMaxFullFidelityEvents budget.
  const int unpacked_cap =
      static_cast<int>(Timeline::kMaxUncompactedOverviewStashEntries);
  const int over_unpacked_cap = unpacked_cap + 1;
  timeline_.SetTimelineData(MakeSingleLevelPackedData(over_unpacked_cap));
  EXPECT_TRUE(timeline_.full_fidelity_mode());
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());

  timeline_.SetTimelineData(MakeContiguousUnpackedData(unpacked_cap));
  EXPECT_TRUE(timeline_.full_fidelity_mode());
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());

  timeline_.set_incremental_fetch_enabled(false);
  timeline_.SetTimelineData(MakeContiguousUnpackedData(over_unpacked_cap));
  EXPECT_FALSE(timeline_.full_fidelity_mode());
  EXPECT_TRUE(timeline_.incremental_fetch_enabled());
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
  EXPECT_LT(timeline_.timeline_data().total_events(),
            static_cast<size_t>(over_unpacked_cap));

  // Unpacked stores also honor a lowered unified entry-count cap.
  timeline_.ResetForNewDataset();
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.set_full_fidelity_mode(true);
  timeline_.SetTimelineData(MakeContiguousUnpackedData(16));
  EXPECT_TRUE(timeline_.full_fidelity_mode());
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());
  const size_t exact_bytes = timeline_.EstimateRetainedEntryBytes();
  ASSERT_GT(exact_bytes, 1u);
  timeline_.set_max_uncompacted_overview_bytes_for_test(exact_bytes);
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.set_max_uncompacted_overview_bytes_for_test(exact_bytes - 1);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.set_max_uncompacted_overview_bytes_for_test(
      Timeline::kDefaultMaxUncompactedOverviewBytes);
  timeline_.SetTimelineData(MakeContiguousUnpackedData(17));
  EXPECT_FALSE(timeline_.full_fidelity_mode());
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
}

TEST_F(TimelineCompactionImGuiFixture,
       FullFidelityModeBudgetSkipsCompactionAndOversizedStash) {
  constexpr OverviewFlags kWindowFullRes = {.window_at_full_resolution = true};
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_full_fidelity_mode(true);
  SetOverviewFlags(timeline_, kCompactedOverview);
  timeline_.SetTimelineData(MakeContiguousUnpackedData());

  // Tentative is_compacted hint clears on in-budget live load without
  // prematurely setting full_trace_loaded until MarkCurrentDataAsFullOverview.
  EXPECT_EQ(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));
  EXPECT_THAT(timeline_, HasOverviewFlags(kWindowFullRes));
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);

  // Direct compaction call clears tentative is_compacted without setting
  // full_trace_loaded.
  SetOverviewFlags(timeline_, kCompactedOverview);
  timeline_.CompactTimelineDataToMipOverview();
  EXPECT_THAT(timeline_, HasOverviewFlags(kWindowFullRes));
  EXPECT_EQ(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));

  // Uncompacted overview promotes full_trace_loaded and window_at_full_res.
  SetOverviewFlags(timeline_, kPartialOverview);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kFullResOverview));
  EXPECT_EQ(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));

  // Upstream-compacted overview (is_compacted == true without MIP-compacted
  // levels) must report out of full-fidelity budget and not be promoted.
  SetOverviewFlags(timeline_, kCompactedOverview);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));

  // Uncompacted packed store above the 200k stash cap stays uncompacted and
  // skips oversized stashing while releasing GPU instances.
  const int over_stash_cap =
      static_cast<int>(Timeline::kMaxUncompactedOverviewStashEntries) + 1;
  SetOverviewFlags(timeline_, kPartialOverview);
  timeline_.SetTimelineData(MakeSingleLevelPackedData(over_stash_cap));
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kFullResOverview));
  EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_FALSE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);

  // Upstream-compacted packed store above the 200k stash cap can still be
  // MIP-compacted and stashed even when full_fidelity_mode is enabled.
  SetOverviewFlags(timeline_, kPartialOverview);
  timeline_.SetTimelineData(MakeSingleLevelPackedData(over_stash_cap));
  SetOverviewFlags(timeline_, kCompactedOverview);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_TRUE(timeline_.HasSavedFullOverview());

  // Already MIP-compacted overview reports out of full-fidelity budget and
  // remains stashable when full_fidelity_mode is toggled on afterward.
  timeline_.ResetForNewDataset();
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_full_fidelity_mode(false);
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  SetOverviewFlags(timeline_, kCompactedOverview);
  timeline_.SetTimelineData(MakeContiguousUnpackedData());
  ASSERT_LT(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));
  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.set_max_uncompacted_overview_entries_for_test(
      Timeline::kDefaultMaxUncompactedOverviewEntries);
  timeline_.set_full_fidelity_mode(true);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_TRUE(timeline_.HasSavedFullOverview());
}

TEST_F(TimelineCompactionImGuiFixture,
       FullFidelityModeGuardsPartialLoadsDisabledFetchAndCompactedLevels) {
  timeline_.set_full_fidelity_mode(true);

  // Partial URL range / mid-stream incremental flush (is_compacted == false)
  // must not be promoted to full_trace_loaded.
  timeline_.set_incremental_fetch_enabled(true);
  SetOverviewFlags(timeline_, kPartialOverview);
  timeline_.SetTimelineData(MakeContiguousUnpackedData());
  EXPECT_THAT(timeline_, HasOverviewFlags(kPartialOverview));

  // Disabled incremental fetch leaves compaction and overview flags untouched.
  timeline_.set_incremental_fetch_enabled(false);
  SetOverviewFlags(timeline_, kCompactedOverview);
  timeline_.CompactTimelineDataToMipOverview();
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));

  timeline_.set_full_fidelity_mode(false);
  SetOverviewFlags(timeline_, kFullResOverview);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kFullResOverview));

  // Auto-downgrade followed by caller resetting full-res flags (for example,
  // when upstream did not compact) must still enforce compacted overview flags.
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.set_incremental_fetch_enabled(false);
  timeline_.set_full_fidelity_mode(true);
  SetOverviewFlags(timeline_, kFullResOverview);
  timeline_.SetTimelineData(MakeContiguousUnpackedData());
  ASSERT_FALSE(timeline_.full_fidelity_mode());
  ASSERT_LT(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));
  SetOverviewFlags(timeline_, kFullResOverview);
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));

  // Re-enabling full_fidelity_mode on already-compacted MIP levels must keep
  // HasFullFidelityStoreWithinBudget false and preserve compacted flags.
  timeline_.set_max_uncompacted_overview_entries_for_test(
      Timeline::kDefaultMaxUncompactedOverviewEntries);
  timeline_.set_full_fidelity_mode(true);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.CompactTimelineDataToMipOverview();
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));

  SetOverviewFlags(timeline_, kFullResOverview);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
}

TEST_F(TimelineCompactionImGuiFixture,
       FullFidelityModeOverBudgetDowngradeAndResetContract) {
  struct DowngradeCase {
    absl::string_view name;
    size_t budget = 2;
    size_t byte_budget = Timeline::kDefaultMaxUncompactedOverviewBytes;
    int event_count = 3;
    bool initial_full_fidelity = true;
    bool set_nonzero_visible_range = false;
    bool start_refetch = false;
    bool expect_full_fidelity = false;
    bool expect_incremental_fetch = true;
    OverviewFlags expect_flags = kCompactedOverview;
    bool expect_within_budget = false;
    bool expect_compacted_events = false;
  };
  static constexpr DowngradeCase kCases[] = {
      {.name = "disabled_leaves_flags_untouched",
       .initial_full_fidelity = false,
       .expect_incremental_fetch = false,
       .expect_flags = kFullResOverview},
      {.name = "exact_budget_keeps_full_fidelity",
       .event_count = 2,
       .expect_full_fidelity = true,
       .expect_incremental_fetch = false,
       .expect_flags = kFullResOverview,
       .expect_within_budget = true},
      {.name = "over_budget_short_level_downgrades_all_flags"},
      {.name = "over_budget_nonzero_visible_range_compacts",
       .budget = 16,
       .event_count = kFullFidelityDenseEvents,
       .set_nonzero_visible_range = true,
       .expect_compacted_events = true},
      {.name = "over_budget_during_refetch_preserves_window_flags",
       .start_refetch = true,
       .expect_flags = kFullResOverview},
      {.name = "over_byte_budget_compacts",
       .budget = 1000,
       .byte_budget = 1,
       .event_count = kFullFidelityDenseEvents,
       .expect_compacted_events = true},
      {.name = "over_byte_budget_during_refetch_preserves_window_flags",
       .budget = 1000,
       .byte_budget = 1,
       .start_refetch = true,
       .expect_flags = kFullResOverview},
  };

  for (const DowngradeCase& test_case : kCases) {
    SCOPED_TRACE(test_case.name);
    timeline_.ResetForNewDataset();
    if (test_case.start_refetch) {
      timeline_.set_full_fidelity_mode(false);
      timeline_.set_incremental_fetch_enabled(true);
      timeline_.set_data_time_range({0.0, 10'000'000.0});
      timeline_.set_fetched_data_time_range({0.0, 2'000'000.0});
      timeline_.set_is_incremental_loading(false);
      SetOverviewFlags(timeline_, kPartialOverview);
      timeline_.SetVisibleRange({9'000'000.0, 10'000'000.0});
      timeline_.MaybeRequestData();
      ASSERT_TRUE(timeline_.is_incremental_loading());
    } else if (test_case.set_nonzero_visible_range) {
      timeline_.SetVisibleRange({0.0, 500.0});
    }
    timeline_.set_max_uncompacted_overview_entries_for_test(test_case.budget);
    timeline_.set_max_uncompacted_overview_bytes_for_test(
        test_case.byte_budget);
    timeline_.set_incremental_fetch_enabled(false);
    timeline_.set_full_fidelity_mode(test_case.initial_full_fidelity);
    SetOverviewFlags(timeline_, kFullResOverview);
    timeline_.SetTimelineData(MakeSingleLevelPackedData(test_case.event_count));

    EXPECT_EQ(timeline_.full_fidelity_mode(), test_case.expect_full_fidelity);
    EXPECT_EQ(timeline_.HasFullFidelityStoreWithinBudget(),
              test_case.expect_within_budget);
    EXPECT_EQ(timeline_.incremental_fetch_enabled(),
              test_case.expect_incremental_fetch);
    EXPECT_THAT(timeline_, HasOverviewFlags(test_case.expect_flags));
    if (test_case.expect_compacted_events) {
      EXPECT_LT(timeline_.timeline_data().total_events(),
                static_cast<size_t>(test_case.event_count));
    }
  }

  // Re-enabling full_fidelity_mode on an already-loaded over-budget store still
  // reports out of budget, and ResetForNewDataset preserves the current value.
  timeline_.set_full_fidelity_mode(true);
  EXPECT_FALSE(timeline_.HasFullFidelityStoreWithinBudget());
  timeline_.ResetForNewDataset();
  EXPECT_TRUE(timeline_.full_fidelity_mode());
  timeline_.set_full_fidelity_mode(false);
  timeline_.ResetForNewDataset();
  EXPECT_FALSE(timeline_.full_fidelity_mode());
}

TEST_F(TimelineCompactionImGuiFixture,
       FullFidelityModeRestoreSavedFullOverviewMatchesAcrossPaths) {
  auto load_and_prepare = [&](bool is_compacted, bool stash_overview) {
    timeline_.ResetForNewDataset();
    timeline_.set_incremental_fetch_enabled(true);
    timeline_.set_full_fidelity_mode(false);
    timeline_.SetTimelineData(MakeSingleLevelPackedData(2));
    SetOverviewFlags(timeline_, {.is_compacted = is_compacted});
    timeline_.MarkCurrentDataAsFullOverview();
    timeline_.PrepareForFilteredRefetch();
    if (stash_overview) {
      timeline_.SetTimelineData(FlameChartTimelineData{});
    }
  };

  // Both stashed restore and in-place refetch cancel promote uncompacted
  // overviews when full_fidelity_mode is enabled before restore, and leave
  // flags unpromoted when disabled.
  for (const bool stash_overview : {false, true}) {
    SCOPED_TRACE(stash_overview ? "stashed" : "in_place");
    load_and_prepare(/*is_compacted=*/false, stash_overview);
    ASSERT_EQ(timeline_.HasSavedFullOverview(), stash_overview);
    ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
    EXPECT_THAT(timeline_, HasOverviewFlags(kPartialOverview));

    load_and_prepare(/*is_compacted=*/false, stash_overview);
    ASSERT_EQ(timeline_.HasSavedFullOverview(), stash_overview);
    timeline_.set_full_fidelity_mode(true);
    ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
    EXPECT_TRUE(timeline_.HasFullFidelityStoreWithinBudget());
    EXPECT_THAT(timeline_, HasOverviewFlags(kFullResOverview));

    // Subsequent in-place restore with full_fidelity_mode disabled retains the
    // promoted overview_*_ flags.
    timeline_.set_full_fidelity_mode(false);
    ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
    EXPECT_THAT(timeline_, HasOverviewFlags(kFullResOverview));

    // Compacted overview must not be promoted on restore.
    load_and_prepare(/*is_compacted=*/true, stash_overview);
    ASSERT_EQ(timeline_.HasSavedFullOverview(), stash_overview);
    timeline_.set_full_fidelity_mode(true);
    ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
    EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
  }

  // Marking a MIP-compacted overview enforces compacted flags so subsequent
  // in-place cancel restores kCompactedOverview instead of promoting.
  timeline_.ResetForNewDataset();
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_full_fidelity_mode(false);
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(MakeContiguousUnpackedData());
  ASSERT_LT(timeline_.timeline_data().total_events(),
            static_cast<size_t>(kFullFidelityDenseEvents));
  SetOverviewFlags(timeline_, kPartialOverview);
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
  timeline_.PrepareForFilteredRefetch();
  timeline_.set_full_fidelity_mode(true);
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_THAT(timeline_, HasOverviewFlags(kCompactedOverview));
}

TEST(TimelineCompactionTest,
     OverviewCompactionProtectsVisibleExpandedTracksAndCompactsCollapsed) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  Group p0 = MakeProcessGroup("Device 0", /*start_level=*/0, /*level_count=*/5,
                              /*expanded=*/true, /*pid=*/1);
  p0.has_children = true;
  p0.child_indices = {1, 2, 3};
  Group xla_ops = MakeThreadGroup("XLA Ops", /*parent_index=*/0,
                                  /*start_level=*/0, /*level_count=*/2,
                                  /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  // Single-level leaf track under an expanded process is not collapsible even
  // when `expanded` is false.
  Group single_level = MakeThreadGroup("Framework Ops", /*parent_index=*/0,
                                       /*start_level=*/2, /*level_count=*/1,
                                       /*expanded=*/false, /*pid=*/1,
                                       /*tid=*/11);
  Group collapsed_multi =
      MakeThreadGroup("Framework Name Scope", /*parent_index=*/0,
                      /*start_level=*/3, /*level_count=*/2,
                      /*expanded=*/false, /*pid=*/1, /*tid=*/12);
  Group p1 = MakeProcessGroup("Device 1", /*start_level=*/5, /*level_count=*/1,
                              /*expanded=*/false, /*pid=*/2);
  p1.has_children = true;
  p1.child_indices = {5};
  Group hidden_track = MakeThreadGroup("XLA Ops", /*parent_index=*/4,
                                       /*start_level=*/5, /*level_count=*/1,
                                       /*expanded=*/true, /*pid=*/2,
                                       /*tid=*/20);
  data.groups = {p0, xla_ops, single_level, collapsed_multi, p1, hidden_track};
  data.level_offsets.push_back(0);
  AppendUnpackedLevel(data, /*level=*/0, 300);
  AppendUnpackedLevel(data, /*level=*/1, 300);
  AppendUnpackedLevel(data, /*level=*/2, 200);
  AppendUnpackedLevel(data, /*level=*/3, 400);
  AppendUnpackedLevel(data, /*level=*/4, 400);
  AppendUnpackedLevel(data, /*level=*/5, 500);
  ASSERT_EQ(data.total_events(), 2100u);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  // Allowance is entry_budget / 2 = 1000, covering levels 0..2 (800 rects).
  timeline.set_max_uncompacted_overview_entries_for_test(2000);
  timeline.set_is_compacted(false);
  timeline.set_full_trace_loaded(true);
  timeline.SetTimelineData(std::move(data));

  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);

  const auto& pyramids = timeline.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 6u);
  for (int lvl = 0; lvl < 6; ++lvl) {
    EXPECT_TRUE(pyramids[lvl].has_pyramid);
    EXPECT_TRUE(pyramids[lvl].levels[0].tiles.empty());
  }
  // Visible expanded levels (and single-level leaf track) stay uncompacted.
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(2));
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(0), 300u);
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(1), 300u);
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(2), 200u);

  // Collapsed multi-level track and track under collapsed process still compact
  // to MIP tiles even though they lack the finest 2048-bin tier.
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(4));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(5));
  EXPECT_LT(timeline.timeline_data().LevelEventCount(3), 400u);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(4), 400u);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(5), 500u);
}

TEST(TimelineCompactionTest,
     OverviewCompactionExpandAllPrioritizesMissingFinestMipTierWithinCap) {
  // 1. Default unpacked budget (200K) with "Expand all" exceeding the 100K
  // protected cap: sparse (<2048-rect) expanded levels must take priority over
  // earlier dense (>2048-rect) expanded levels that have a 2048-bin MIP tier.
  constexpr size_t kDenseFirstCount = 40'000;
  constexpr size_t kDenseSecondCount = 70'000;
  constexpr int kSparseLevels = 110;
  constexpr size_t kSparseLevelCount = 1'000;
  constexpr int kTotalLevels = 2 + kSparseLevels;
  constexpr size_t kTotalEvents =
      kDenseFirstCount + kDenseSecondCount + kSparseLevels * kSparseLevelCount;
  static_assert(kTotalEvents > Timeline::kMaxUncompactedOverviewStashEntries);

  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  data.entry_levels.reserve(kTotalEvents);
  data.entry_start_times.reserve(kTotalEvents);
  data.entry_total_times.reserve(kTotalEvents);
  data.entry_name_indices.reserve(kTotalEvents);
  data.level_offsets.reserve(kTotalLevels + 1);
  data.level_offsets.push_back(0);

  Group proc = MakeProcessGroup("All Expanded", /*start_level=*/0,
                                /*level_count=*/kTotalLevels,
                                /*expanded=*/true, /*pid=*/1);
  proc.has_children = true;
  data.groups.reserve(kTotalLevels + 1);
  data.groups.push_back(proc);
  for (int lvl = 0; lvl < kTotalLevels; ++lvl) {
    data.groups[0].child_indices.push_back(lvl + 1);
    data.groups.push_back(
        MakeThreadGroup(absl::StrCat("Track_", lvl), /*parent_index=*/0,
                        /*start_level=*/lvl, /*level_count=*/1,
                        /*expanded=*/true, /*pid=*/1, /*tid=*/lvl + 1));
  }
  AppendUnpackedLevel(data, 0, kDenseFirstCount);
  AppendUnpackedLevel(data, 1, kDenseSecondCount);
  for (int i = 0; i < kSparseLevels; ++i) {
    AppendUnpackedLevel(data, 2 + i, kSparseLevelCount);
  }

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_is_compacted(false);
  timeline.set_full_trace_loaded(true);
  timeline.SetTimelineData(std::move(data));

  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);

  const auto& pyramids = timeline.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), static_cast<size_t>(kTotalLevels));
  EXPECT_FALSE(pyramids[0].levels[0].tiles.empty());
  EXPECT_FALSE(pyramids[1].levels[0].tiles.empty());
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_LT(timeline.timeline_data().LevelEventCount(0), kDenseFirstCount);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(1), kDenseSecondCount);

  size_t protected_raw_entries = 0;
  for (int i = 0; i < kSparseLevels; ++i) {
    const int lvl = 2 + i;
    EXPECT_TRUE(pyramids[lvl].levels[0].tiles.empty());
    if (i < 100) {
      EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(lvl));
      EXPECT_EQ(timeline.timeline_data().LevelEventCount(lvl),
                kSparseLevelCount);
      protected_raw_entries += timeline.timeline_data().LevelEventCount(lvl);
    } else {
      EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(lvl));
      EXPECT_LT(timeline.timeline_data().LevelEventCount(lvl),
                kSparseLevelCount);
    }
  }
  EXPECT_EQ(protected_raw_entries, Timeline::kMaxProtectedExpandedRawEntries);
  EXPECT_LT(timeline.GetEntryCount(), kTotalEvents);

  // 2. Remaining allowance after protecting sparse expanded levels is granted
  // to dense expanded levels that fit, skipping larger ones that do not.
  FlameChartTimelineData mixed;
  mixed.interned_string_pool = {"", "op"};
  mixed.level_offsets.push_back(0);
  Group mixed_proc = MakeProcessGroup("Mixed", /*start_level=*/0,
                                      /*level_count=*/5, /*expanded=*/true,
                                      /*pid=*/1);
  mixed_proc.has_children = true;
  mixed_proc.child_indices = {1, 2, 3, 4};
  mixed.groups = {
      mixed_proc,
      MakeThreadGroup("DenseFits", 0, 0, 1, /*expanded=*/true, 1, 1),
      MakeThreadGroup("DenseTooBig", 0, 1, 1, /*expanded=*/true, 1, 2),
      MakeThreadGroup("SparseExpanded", 0, 2, 1, /*expanded=*/true, 1, 3),
      MakeThreadGroup("CollapsedFiller", 0, 3, 2, /*expanded=*/false, 1, 4),
  };
  AppendUnpackedLevel(mixed, 0, 3000);
  AppendUnpackedLevel(mixed, 1, 4000);
  AppendUnpackedLevel(mixed, 2, 500);
  AppendUnpackedLevel(mixed, 3, 5000);
  AppendUnpackedLevel(mixed, 4, 0);

  Timeline mixed_timeline(palette);
  mixed_timeline.set_incremental_fetch_enabled(true);
  // Allowance is 12000 / 2 = 6000: SparseExpanded (500) + DenseFits (3000) fit,
  // leaving 2500 < DenseTooBig (4000).
  mixed_timeline.set_max_uncompacted_overview_entries_for_test(12'000);
  mixed_timeline.set_is_compacted(false);
  mixed_timeline.SetTimelineData(std::move(mixed));
  mixed_timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);

  EXPECT_FALSE(mixed_timeline.is_level_raw_events_compacted_for_test(2));
  EXPECT_FALSE(mixed_timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_TRUE(mixed_timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_TRUE(mixed_timeline.is_level_raw_events_compacted_for_test(3));
}

TEST(TimelineCompactionTest,
     OverviewCompactionPreservesFlagsStashAndZoomReplayWhenExpandedProtected) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  Group p0 = MakeProcessGroup("Device 0", /*start_level=*/0, /*level_count=*/3,
                              /*expanded=*/true, /*pid=*/1);
  p0.has_children = true;
  p0.child_indices = {1, 2};
  Group xla_ops = MakeThreadGroup("XLA Ops", /*parent_index=*/0,
                                  /*start_level=*/0, /*level_count=*/1,
                                  /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  Group fw_ns = MakeThreadGroup("Framework Name Scope", /*parent_index=*/0,
                                /*start_level=*/1, /*level_count=*/2,
                                /*expanded=*/false, /*pid=*/1, /*tid=*/11);
  Group p1 = MakeProcessGroup("Device 1", /*start_level=*/3, /*level_count=*/1,
                              /*expanded=*/false, /*pid=*/2);
  p1.has_children = true;
  p1.child_indices = {4};
  Group p1_ops = MakeThreadGroup("XLA Ops", /*parent_index=*/3,
                                 /*start_level=*/3, /*level_count=*/1,
                                 /*expanded=*/true, /*pid=*/2, /*tid=*/20);
  data.groups = {p0, xla_ops, fw_ns, p1, p1_ops};
  data.level_offsets.push_back(0);
  AppendUnpackedLevel(data, /*level=*/0, 300,
                      UnpackedLevelLayout::kNonContiguous);
  AppendUnpackedLevel(data, /*level=*/1, 400,
                      UnpackedLevelLayout::kNonContiguous);
  AppendUnpackedLevel(data, /*level=*/2, 400,
                      UnpackedLevelLayout::kNonContiguous);
  AppendUnpackedLevel(data, /*level=*/3, 400,
                      UnpackedLevelLayout::kNonContiguous);
  ASSERT_FALSE(data.HasContiguousLevelOrder());

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(1000);
  timeline.set_full_trace_loaded(true);
  timeline.set_is_compacted(false);
  timeline.set_window_at_full_resolution(true);
  timeline.set_data_time_range({0.0, 4000.0});
  timeline.set_fetched_data_time_range({0.0, 4000.0});
  timeline.SetVisibleRange({0.0, 4000.0}, /*animate=*/false);
  timeline.SetTimelineData(std::move(data));

  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);

  EXPECT_THAT(timeline, HasOverviewFlags(kCompactedOverview));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(0), 300u);
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(2));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));

  // Zoom-in refetch must still trigger cleanly.
  bool fetch_requested = false;
  timeline.set_event_callback([&](absl::string_view type, const EventData&) {
    if (type == kFetchData) {
      fetch_requested = true;
    }
  });
  timeline.set_is_incremental_loading(false);
  timeline.SetVisibleRange({0.0, 500.0}, /*animate=*/false);
  timeline.MaybeRequestData();
  EXPECT_TRUE(fetch_requested);

  // Stash succeeds even when the stash entry limit sits below the retained
  // entry count because collapsed levels keep HasRawEventsCompactedLevels()
  // true.
  timeline.set_max_uncompacted_overview_entries_for_test(10);
  ASSERT_GT(timeline.GetEntryCount(), 10u);
  timeline.PrepareForFilteredRefetch();
  timeline.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline.HasSavedFullOverview());

  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_THAT(timeline, HasOverviewFlags(kCompactedOverview));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(0), 300u);
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(1));
}

TEST(TimelineCompactionTest,
     OverviewCompactionDisablesProtectionOnByteBudgetAndTinyEntryBudget) {
  auto make_data = [](size_t expanded_count, size_t collapsed_count) {
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "op"};
    Group proc = MakeProcessGroup("Device 0", /*start_level=*/0,
                                  /*level_count=*/3, /*expanded=*/true,
                                  /*pid=*/1);
    proc.has_children = true;
    proc.child_indices = {1, 2};
    data.groups = {
        proc,
        MakeThreadGroup("XLA Ops", /*parent_index=*/0, /*start_level=*/0,
                        /*level_count=*/1, /*expanded=*/true, /*pid=*/1,
                        /*tid=*/10),
        MakeThreadGroup("Framework Name Scope", /*parent_index=*/0,
                        /*start_level=*/1, /*level_count=*/2,
                        /*expanded=*/false, /*pid=*/1, /*tid=*/11),
    };
    data.level_offsets.push_back(0);
    AppendUnpackedLevel(data, 0, expanded_count);
    AppendUnpackedLevel(data, 1, collapsed_count);
    AppendUnpackedLevel(data, 2, 0);
    return data;
  };

  ColorPalette palette = ColorPalette::Default();
  auto run_case = [&](size_t entry_budget, std::optional<size_t> max_bytes,
                      bool byte_offset_minus_one, bool expect_lvl0_compacted) {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_is_compacted(false);
    timeline.set_full_trace_loaded(true);
    timeline.SetTimelineData(make_data(/*expanded_count=*/300,
                                       /*collapsed_count=*/700));
    const size_t retained = timeline.EstimateRetainedEntryBytes();
    ASSERT_GT(retained, 1u);
    timeline.set_max_uncompacted_overview_entries_for_test(entry_budget);
    if (max_bytes.has_value()) {
      timeline.set_max_uncompacted_overview_bytes_for_test(*max_bytes);
    } else {
      timeline.set_max_uncompacted_overview_bytes_for_test(
          byte_offset_minus_one ? retained - 1 : retained);
    }
    timeline.MarkCurrentDataAsFullOverview(
        Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
    EXPECT_TRUE(timeline.is_compacted());
    EXPECT_FALSE(timeline.full_trace_loaded());
    EXPECT_EQ(timeline.is_level_raw_events_compacted_for_test(0),
              expect_lvl0_compacted);
    if (expect_lvl0_compacted) {
      EXPECT_LT(timeline.timeline_data().LevelEventCount(0), 300u);
    } else {
      EXPECT_EQ(timeline.timeline_data().LevelEventCount(0), 300u);
    }
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(1));
  };

  // 1. Byte-budget-only overflow (old_n <= entry_budget): no raw protection.
  {
    SCOPED_TRACE("byte_budget_only");
    ASSERT_NO_FATAL_FAILURE(run_case(/*entry_budget=*/2000, std::nullopt,
                                     /*byte_offset_minus_one=*/true,
                                     /*expect_lvl0_compacted=*/true));
  }
  // 2. Dual-budget overflow (old_n > entry_budget && bytes > limit): must NOT
  //    bypass the byte budget even though entry_budget / 2 = 400 >= 300.
  {
    SCOPED_TRACE("dual_budget_overflow");
    ASSERT_NO_FATAL_FAILURE(run_case(/*entry_budget=*/800, std::nullopt,
                                     /*byte_offset_minus_one=*/true,
                                     /*expect_lvl0_compacted=*/true));
  }
  // 3. Exact byte-budget boundary with entry overflow still protects level 0.
  {
    SCOPED_TRACE("entry_overflow_at_exact_byte_budget");
    ASSERT_NO_FATAL_FAILURE(run_case(/*entry_budget=*/800, std::nullopt,
                                     /*byte_offset_minus_one=*/false,
                                     /*expect_lvl0_compacted=*/false));
  }
  // 4. Zero byte budget with entry overflow disables protection.
  {
    SCOPED_TRACE("zero_byte_budget");
    ASSERT_NO_FATAL_FAILURE(run_case(/*entry_budget=*/800, /*max_bytes=*/0u,
                                     /*byte_offset_minus_one=*/false,
                                     /*expect_lvl0_compacted=*/true));
  }
  // 5. Tiny entry budgets (0 and 1) disable protection without underflow.
  {
    SCOPED_TRACE("entry_budget_one");
    ASSERT_NO_FATAL_FAILURE(run_case(
        /*entry_budget=*/1, Timeline::kDefaultMaxUncompactedOverviewBytes,
        /*byte_offset_minus_one=*/false,
        /*expect_lvl0_compacted=*/true));
  }
  {
    SCOPED_TRACE("entry_budget_zero");
    ASSERT_NO_FATAL_FAILURE(run_case(
        /*entry_budget=*/0, Timeline::kDefaultMaxUncompactedOverviewBytes,
        /*byte_offset_minus_one=*/false,
        /*expect_lvl0_compacted=*/true));
  }
}

TEST(
    TimelineCompactionTest,
    OverviewCompactionShortUncompactableLevelsDoNotConsumeProtectionAllowance) {
  // 4 short uncompactable visible expanded levels (30 rects each = 120,
  // !has_pyramid), 1 visible expanded compactable level (80 rects,
  // has_pyramid), and 1 collapsed compactable level (300 rects, has_pyramid).
  // With entry budget 300 (allowance = 150), short + sparse (200) > allowance,
  // yet sparse (80) <= allowance must stay uncompacted because !has_pyramid
  // levels are preserved unconditionally without consuming allowance.
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  Group proc = MakeProcessGroup("Device 0", /*start_level=*/0,
                                /*level_count=*/7, /*expanded=*/true,
                                /*pid=*/1);
  proc.has_children = true;
  proc.child_indices = {1, 2, 3, 4, 5, 6};
  data.groups.push_back(proc);
  for (int lvl = 0; lvl < 5; ++lvl) {
    data.groups.push_back(
        MakeThreadGroup(absl::StrCat("Track_", lvl), /*parent_index=*/0,
                        /*start_level=*/lvl, /*level_count=*/1,
                        /*expanded=*/true, /*pid=*/1, /*tid=*/lvl + 1));
  }
  data.groups.push_back(MakeThreadGroup("Collapsed", /*parent_index=*/0,
                                        /*start_level=*/5, /*level_count=*/2,
                                        /*expanded=*/false, /*pid=*/1,
                                        /*tid=*/6));
  data.level_offsets.push_back(0);
  for (int lvl = 0; lvl < 4; ++lvl) {
    AppendUnpackedLevel(data, lvl, 30u);
  }
  AppendUnpackedLevel(data, 4, 80u);
  AppendUnpackedLevel(data, 5, 300u);
  AppendUnpackedLevel(data, 6, 0u);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(300);
  timeline.set_is_compacted(false);
  timeline.set_full_trace_loaded(true);
  timeline.SetTimelineData(std::move(data));

  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_FALSE(timeline.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_TRUE(timeline.level_mip_pyramids_for_test()[4].has_pyramid);
  ASSERT_TRUE(timeline.level_mip_pyramids_for_test()[5].has_pyramid);
  EXPECT_TRUE(timeline.is_compacted());
  EXPECT_FALSE(timeline.full_trace_loaded());
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(4));
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(4), 80u);
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(5));
}

TEST(TimelineCompactionTest,
     OverviewCompactionRetriesWithoutProtectionWhenShortLevelsPreventDrop) {
  auto make_short_plus_one_pyramid_data = []() {
    // 4 short uncompactable levels (30 rects each = 120, !has_pyramid) plus 1
    // visible expanded compactable level (80 rects, has_pyramid) = 200 total.
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "op"};
    Group proc = MakeProcessGroup("Device 0", /*start_level=*/0,
                                  /*level_count=*/5, /*expanded=*/true,
                                  /*pid=*/1);
    proc.has_children = true;
    proc.child_indices = {1, 2, 3, 4, 5};
    data.groups.push_back(proc);
    for (int lvl = 0; lvl < 5; ++lvl) {
      data.groups.push_back(
          MakeThreadGroup(absl::StrCat("Track_", lvl), /*parent_index=*/0,
                          /*start_level=*/lvl, /*level_count=*/1,
                          /*expanded=*/true, /*pid=*/1, /*tid=*/lvl + 1));
    }
    data.level_offsets.push_back(0);
    for (int lvl = 0; lvl < 5; ++lvl) {
      AppendUnpackedLevel(data, lvl, lvl < 4 ? 30u : 80u);
    }
    return data;
  };

  ColorPalette palette = ColorPalette::Default();
  // 1. MarkCurrentDataAsFullOverview retries with allowance 0 when protecting
  //    the lone 80-rect pyramid level (80 <= 180 / 2) would drop zero rects.
  Timeline live_tl(palette);
  live_tl.set_incremental_fetch_enabled(true);
  live_tl.set_max_uncompacted_overview_entries_for_test(180);
  live_tl.set_is_compacted(false);
  live_tl.set_full_trace_loaded(true);
  live_tl.SetTimelineData(make_short_plus_one_pyramid_data());

  live_tl.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_FALSE(live_tl.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_TRUE(live_tl.level_mip_pyramids_for_test()[4].has_pyramid);
  EXPECT_TRUE(live_tl.is_compacted());
  EXPECT_FALSE(live_tl.full_trace_loaded());
  EXPECT_TRUE(live_tl.is_level_raw_events_compacted_for_test(4));
  EXPECT_LT(live_tl.timeline_data().LevelEventCount(4), 80u);
  EXPECT_LT(live_tl.GetEntryCount(), 200u);

  // 2. Stash compaction path (kStashSnapshot) also compacts level 4 instead of
  //    dropping saved_full_overview_ when !has_pyramid levels push over limit.
  Timeline stash_tl(palette);
  stash_tl.set_incremental_fetch_enabled(true);
  stash_tl.set_is_compacted(false);
  stash_tl.SetTimelineData(make_short_plus_one_pyramid_data());
  stash_tl.set_max_uncompacted_overview_entries_for_test(180);
  stash_tl.set_is_compacted(true);
  stash_tl.set_stash_full_overview_on_next_update(true);
  stash_tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(stash_tl.HasSavedFullOverview());
  ASSERT_TRUE(stash_tl.RestoreSavedFullOverview());
  EXPECT_TRUE(stash_tl.is_level_raw_events_compacted_for_test(4));
  EXPECT_LT(stash_tl.GetEntryCount(), 200u);
}

TEST(TimelineCompactionTest,
     OverviewCompactionPrioritizesThreeMipTiersAcrossExpandedLevels) {
  auto make_tiered_data = [](size_t collapsed_filler) {
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "op"};
    Group proc = MakeProcessGroup("Device 0", /*start_level=*/0,
                                  /*level_count=*/6, /*expanded=*/true,
                                  /*pid=*/1);
    proc.has_children = true;
    proc.child_indices = {1, 2, 3, 4, 5};
    // Intentionally place denser tiers above sparser tiers to verify bucket
    // ordering beats top-to-bottom track order.
    data.groups = {
        proc,
        MakeThreadGroup("FullPyramid_2500", 0, 0, 1, /*expanded=*/true, 1, 1),
        MakeThreadGroup("MidTier_600", 0, 1, 1, /*expanded=*/true, 1, 2),
        MakeThreadGroup("CoarseOnly_400", 0, 2, 1, /*expanded=*/true, 1, 3),
        MakeThreadGroup("MidTier_800", 0, 3, 1, /*expanded=*/true, 1, 4),
        MakeThreadGroup("CollapsedFiller", 0, 4, 2, /*expanded=*/false, 1, 5),
    };
    data.level_offsets.push_back(0);
    AppendUnpackedLevel(data, 0, 2500);
    AppendUnpackedLevel(data, 1, 600);
    AppendUnpackedLevel(data, 2, 400);
    AppendUnpackedLevel(data, 3, 800);
    AppendUnpackedLevel(data, 4, collapsed_filler);
    AppendUnpackedLevel(data, 5, 0);
    return data;
  };

  ColorPalette palette = ColorPalette::Default();
  // 1. Allowance = 600 (1200 / 2): CoarseOnly_400 (<= 512, levels[1] empty)
  //    wins over earlier MidTier_600 (513..2048, has 512-bin tier).
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(1200);
    timeline.set_is_compacted(false);
    timeline.SetTimelineData(make_tiered_data(/*collapsed_filler=*/1000));
    for (int lvl = 0; lvl < 4; ++lvl) {
      timeline.ensure_level_mip_pyramid_for_test(lvl);
    }
    const auto& pre_pyramids = timeline.level_mip_pyramids_for_test();
    ASSERT_FALSE(pre_pyramids[0].levels[0].tiles.empty());
    ASSERT_TRUE(pre_pyramids[1].levels[0].tiles.empty());
    ASSERT_FALSE(pre_pyramids[1].levels[1].tiles.empty());
    ASSERT_TRUE(pre_pyramids[2].levels[1].tiles.empty());
    ASSERT_TRUE(pre_pyramids[3].levels[0].tiles.empty());
    ASSERT_FALSE(pre_pyramids[3].levels[1].tiles.empty());

    timeline.MarkCurrentDataAsFullOverview(
        Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(2));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(1));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(0));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(4));
  }
  // 2. Allowance = 1200 (2400 / 2): CoarseOnly_400 + MidTier_600 fit (1000),
  //    leaving 200 < MidTier_800 and FullPyramid_2500.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(2400);
    timeline.set_is_compacted(false);
    timeline.SetTimelineData(make_tiered_data(/*collapsed_filler=*/1000));
    timeline.MarkCurrentDataAsFullOverview(
        Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(2));
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(1));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(0));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(4));
  }
  // 3. Allowance = 4500 (9000 / 2): all 3 tiers fit (4300 <= 4500) while the
  //    collapsed filler still compacts.
  {
    Timeline timeline(palette);
    timeline.set_incremental_fetch_enabled(true);
    timeline.set_max_uncompacted_overview_entries_for_test(9000);
    timeline.set_is_compacted(false);
    timeline.SetTimelineData(make_tiered_data(/*collapsed_filler=*/5000));
    timeline.MarkCurrentDataAsFullOverview(
        Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(2));
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(1));
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(3));
    EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
    EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(4));
  }
}

TEST(TimelineCompactionTest,
     OverviewCompactionCompactsVisibleCollapsedMultiLevelTrackWithinAllowance) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  Group p0 = MakeProcessGroup("Device 0", /*start_level=*/0, /*level_count=*/4,
                              /*expanded=*/true, /*pid=*/1);
  p0.has_children = true;
  p0.child_indices = {1, 2};
  Group xla_ops = MakeThreadGroup("XLA Ops", /*parent_index=*/0,
                                  /*start_level=*/0, /*level_count=*/2,
                                  /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  Group collapsed_multi =
      MakeThreadGroup("Framework Name Scope", /*parent_index=*/0,
                      /*start_level=*/2, /*level_count=*/2,
                      /*expanded=*/false, /*pid=*/1, /*tid=*/11);
  Group p1 = MakeProcessGroup("Device 1", /*start_level=*/4, /*level_count=*/2,
                              /*expanded=*/false, /*pid=*/2);
  p1.has_children = true;
  p1.child_indices = {4, 5};
  Group hidden_small = MakeThreadGroup("Hidden Small", /*parent_index=*/3,
                                       /*start_level=*/4, /*level_count=*/1,
                                       /*expanded=*/true, /*pid=*/2,
                                       /*tid=*/20);
  Group hidden_filler = MakeThreadGroup("Hidden Filler", /*parent_index=*/3,
                                        /*start_level=*/5, /*level_count=*/1,
                                        /*expanded=*/true, /*pid=*/2,
                                        /*tid=*/21);
  data.groups = {p0, xla_ops, collapsed_multi, p1, hidden_small, hidden_filler};
  data.level_offsets.push_back(0);
  // Allowance is 2400 / 2 = 1200. After protecting levels 0..1 (400 rects),
  // 800 rects remain — enough for levels 2..4 (600 rects total) to fit if the
  // collapsed-track or visibility guards were bypassed.
  AppendUnpackedLevel(data, /*level=*/0, 200);
  AppendUnpackedLevel(data, /*level=*/1, 200);
  AppendUnpackedLevel(data, /*level=*/2, 200);
  AppendUnpackedLevel(data, /*level=*/3, 200);
  AppendUnpackedLevel(data, /*level=*/4, 200);
  AppendUnpackedLevel(data, /*level=*/5, 1500);
  ASSERT_EQ(data.total_events(), 2500u);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(2400);
  timeline.set_is_compacted(false);
  timeline.set_full_trace_loaded(true);
  timeline.SetTimelineData(std::move(data));

  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);

  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(0), 200u);
  EXPECT_EQ(timeline.timeline_data().LevelEventCount(1), 200u);

  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(2));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(4));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(5));
  EXPECT_LT(timeline.timeline_data().LevelEventCount(2), 200u);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(3), 200u);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(4), 200u);
  EXPECT_LT(timeline.timeline_data().LevelEventCount(5), 1500u);
}

TEST(TimelineCompactionTest,
     OverviewCompactionKeepsFullFidelityDowngradedWhenExpandedProtected) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  Group p0 = MakeProcessGroup("Device 0", /*start_level=*/0, /*level_count=*/4,
                              /*expanded=*/true, /*pid=*/1);
  p0.has_children = true;
  p0.child_indices = {1, 2};
  Group xla_ops = MakeThreadGroup("XLA Ops", /*parent_index=*/0,
                                  /*start_level=*/0, /*level_count=*/2,
                                  /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  Group collapsed_multi =
      MakeThreadGroup("Framework Name Scope", /*parent_index=*/0,
                      /*start_level=*/2, /*level_count=*/2,
                      /*expanded=*/false, /*pid=*/1, /*tid=*/11);
  data.groups = {p0, xla_ops, collapsed_multi};
  data.level_offsets.push_back(0);
  AppendUnpackedLevel(data, /*level=*/0, 200);
  AppendUnpackedLevel(data, /*level=*/1, 200);
  AppendUnpackedLevel(data, /*level=*/2, 1100);
  AppendUnpackedLevel(data, /*level=*/3, 1000);
  ASSERT_EQ(data.total_events(), 2500u);

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_full_fidelity_mode(true);
  timeline.set_max_uncompacted_overview_entries_for_test(2400);
  timeline.UpdateTimelineData([&]() { return std::move(data); });

  EXPECT_FALSE(timeline.full_fidelity_mode());
  EXPECT_FALSE(timeline.HasFullFidelityStoreWithinBudget());
  EXPECT_THAT(timeline, HasOverviewFlags(kCompactedOverview));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_FALSE(timeline.is_level_raw_events_compacted_for_test(1));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(2));
  EXPECT_TRUE(timeline.is_level_raw_events_compacted_for_test(3));
  ASSERT_LE(timeline.GetEntryCount(), 2400u);

  // Even if flags are reset after post-compaction count drops below budget,
  // compacted collapsed levels prevent full-fidelity promotion across mark and
  // restore.
  timeline.set_full_fidelity_mode(true);
  timeline.set_is_compacted(false);
  EXPECT_FALSE(timeline.HasFullFidelityStoreWithinBudget());
  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  EXPECT_THAT(timeline, HasOverviewFlags(kCompactedOverview));
  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_THAT(timeline, HasOverviewFlags(kCompactedOverview));
}

TEST(TimelineCompactionTest,
     CompactionReleasesRawPrefixMaxEndsCapacityWhenKeptEventsBecomeMonotonic) {
  FlameChartTimelineData data = MakeSingleLevelUnpackedData(
      {.count = 300, .start_offset = 0.0, .step = 10.0, .duration = 5.0});
  // Event 0 ([0, 15]) encloses event 1 ([10, 12], end 12 < 15) inside bin 0,
  // making the pre-compaction level non-monotonic; after compaction drops
  // buried non-dominant event 1, the surviving kept events are monotonic and
  // must release prefix-max capacity.
  data.entry_total_times[0] = 15.0;
  data.entry_start_times[1] = 10.0;
  data.entry_total_times[1] = 2.0;

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(0);
  timeline.set_max_uncompacted_overview_bytes_for_test(0);
  timeline.set_is_compacted(false);
  timeline.SetTimelineData(std::move(data));
  ASSERT_EQ(
      timeline.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.size(),
      300u);
  ASSERT_GE(
      timeline.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.capacity(),
      300u);

  timeline.set_is_compacted(true);
  timeline.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_TRUE(timeline.is_level_raw_events_compacted_for_test(0));
  EXPECT_TRUE(
      timeline.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());
  EXPECT_EQ(
      timeline.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.capacity(),
      0u);
}
}  // namespace
}  // namespace testing
}  // namespace traceviewer
