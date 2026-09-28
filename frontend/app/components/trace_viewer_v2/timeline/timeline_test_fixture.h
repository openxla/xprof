#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_TEST_FIXTURE_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_TEST_FIXTURE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/animation.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace testing {

// Helpers for concise timeline test data construction.
inline Group MakeProcessGroup(absl::string_view name, int start_level = 0,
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

inline Group MakeThreadGroup(absl::string_view name, int parent_index,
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

struct PackedProcessSpec {
  int num_levels = 1;
  int events_per_level = 0;
  uint64_t time_origin_ps = 0;
  uint64_t start_step_ps = 10'000'000ULL;
  uint64_t dur_ps = 5'000'000ULL;
  int override_dur_index = -1;
  uint64_t override_dur_ps = 0;
  bool expanded = true;
  bool all_levels_start_sorted = true;
  bool populate_level_stats = false;
  bool non_overlapping = false;
  std::vector<std::string> string_pool = {"", "op"};
  std::string process_name = "Process 1";
  std::string thread_prefix = "Thread ";
};

inline FlameChartTimelineData MakePackedProcessTimeline(
    const PackedProcessSpec& spec) {
  FlameChartTimelineData data;
  data.time_origin_ps = spec.time_origin_ps;
  data.all_levels_start_sorted = spec.all_levels_start_sorted;
  data.interned_string_pool = spec.string_pool;
  const size_t total =
      static_cast<size_t>(spec.num_levels) * spec.events_per_level;
  data.ReservePacked(total);
  Group proc = MakeProcessGroup(spec.process_name, 0, spec.num_levels,
                                spec.expanded, /*pid=*/1);
  proc.has_children = true;
  proc.child_indices.reserve(spec.num_levels);
  for (int lvl = 0; lvl < spec.num_levels; ++lvl) {
    proc.child_indices.push_back(lvl + 1);
  }
  data.groups.push_back(std::move(proc));
  data.level_offsets.push_back(0);
  if (spec.populate_level_stats) {
    data.level_stats.resize(spec.num_levels);
  }
  const uint32_t num_names =
      spec.string_pool.size() > 1
          ? static_cast<uint32_t>(spec.string_pool.size() - 1)
          : 1u;
  std::vector<uint32_t> local_ids(num_names);
  for (uint32_t n = 0; n < num_names; ++n) {
    local_ids[n] = spec.string_pool.size() > 1 ? (n + 1u) : 0u;
  }
  for (int lvl = 0; lvl < spec.num_levels; ++lvl) {
    Group thread = MakeThreadGroup(absl::StrCat(spec.thread_prefix, lvl), 0,
                                   lvl, 1, spec.expanded, /*pid=*/1,
                                   static_cast<ThreadId>(lvl + 1));
    thread.local_name_ids = local_ids;
    thread.name_offset = static_cast<size_t>(lvl) * spec.events_per_level;
    data.groups.push_back(std::move(thread));
    uint64_t level_max_end_ps = spec.time_origin_ps;
    uint64_t level_max_dur_ps = 0;
    for (int i = 0; i < spec.events_per_level; ++i) {
      const uint64_t start_offset_ps =
          static_cast<uint64_t>(i) * spec.start_step_ps;
      const uint64_t dur =
          (i == spec.override_dur_index) ? spec.override_dur_ps : spec.dur_ps;
      data.packed_start_ps_.PushBack(start_offset_ps);
      data.packed_total_ps_.PushBack(dur);
      data.compact_name_u16_.push_back(
          static_cast<uint16_t>(static_cast<uint32_t>(i) % num_names));
      level_max_end_ps = std::max(level_max_end_ps,
                                  spec.time_origin_ps + start_offset_ps + dur);
      level_max_dur_ps = std::max(level_max_dur_ps, dur);
    }
    if (spec.populate_level_stats && spec.events_per_level > 0) {
      data.level_stats[lvl] = FlameChartTimelineData::LevelStats{
          .min_start_ps = spec.time_origin_ps,
          .max_end_ps = level_max_end_ps,
          .max_dur_ps = level_max_dur_ps,
          .count = static_cast<uint32_t>(spec.events_per_level),
          .non_overlapping = spec.non_overlapping,
      };
    }
    data.level_offsets.push_back(data.total_events());
  }
  return data;
}

inline const std::vector<Timeline::GpuFlameBatch>& DrawFrameAndGetBatches(
    Timeline& timeline) {
  ImGui::NewFrame();
  timeline.Draw();
  ImGui::Render();
  return timeline.emitted_gpu_flame_batches_for_test();
}

// Mock class for Timeline to mock virtual methods.
class MockTimeline : public Timeline {
 public:
  MockTimeline() : Timeline(color_palette_) { SetupDefaultMockBehavior(); }
  explicit MockTimeline(ColorPalette& palette) : Timeline(palette) {
    SetupDefaultMockBehavior();
  }

  MOCK_METHOD(ImVec2, GetTextSize, (absl::string_view text), (const, override));
  MOCK_METHOD(void, Pan, (Pixel pixel_amount, bool warn_at_boundary),
              (override));
  MOCK_METHOD(void, Zoom, (float zoom_factor, double pivot), (override));
  MOCK_METHOD(void, Scroll, (Pixel pixel_amount), (override));
  MOCK_METHOD(void, DrawGroup,
              (int group_index, double px_per_time_unit_val, Pixel scroll_y,
               Pixel window_height),
              (override));
  MOCK_METHOD(void, DrawEventsForLevel,
              (int group_index, absl::Span<const int> event_indices,
               double px_per_time_unit, int level_in_group, const ImVec2& pos,
               const ImVec2& max, Pixel event_height, Pixel padding_bottom),
              (override));

  // Helpers to call base class protected methods from tests/lambdas.
  using Timeline::CompactTimelineDataToMipOverview;
  void DrawGroupBase(int group_index, double px_per_time_unit_val,
                     Pixel scroll_y, Pixel window_height) {
    Timeline::DrawGroup(group_index, px_per_time_unit_val, scroll_y,
                        window_height);
  }
  void DrawEventsForLevelBase(int group_index,
                              absl::Span<const int> event_indices,
                              double px_per_time_unit, int level_in_group,
                              const ImVec2& pos, const ImVec2& max,
                              Pixel event_height, Pixel padding_bottom) {
    Timeline::DrawEventsForLevel(group_index, event_indices, px_per_time_unit,
                                 level_in_group, pos, max, event_height,
                                 padding_bottom);
  }

  int CallFindFirstVisibleAncestorIndex(int start_idx) const {
    return FindFirstVisibleAncestorIndex(start_idx);
  }
  const std::vector<bool>& CallGroupVisible() const { return group_visible(); }
  const std::vector<const Group*>& GetFlattenedGroups() const {
    return flattened_groups_;
  }

  void CallDrawEvent(int group_index, int event_index, const EventRect& rect,
                     ImDrawList* absl_nonnull draw_list) {
    DrawEvent(group_index, event_index, rect, draw_list);
  }

  bool CallDrawPinButton(int group_index, Pixel height, bool is_pinned,
                         Pixel hit_offset_x = 0.0f,
                         std::optional<Pixel> hit_width = std::nullopt) {
    return DrawPinButton(group_index, height, is_pinned, hit_offset_x,
                         hit_width);
  }

  bool CallDrawHideButton(int group_index, Pixel height, bool is_track_hidden,
                          Pixel hit_offset_x = 0.0f,
                          std::optional<Pixel> hit_width = std::nullopt) {
    return DrawHideButton(group_index, height, is_track_hidden, hit_offset_x,
                          hit_width);
  }

  bool CallDrawTrackManagementButtons(int group_index, const Group& group,
                                      const ImVec2& tracks_start_pos,
                                      Pixel centereable_height) {
    return DrawTrackManagementButtons(group_index, group, tracks_start_pos,
                                      centereable_height);
  }

  const absl::flat_hash_set<std::string>& GetPinnedTrackNames() const {
    return pinned_track_names_;
  }

  const absl::flat_hash_set<std::string>& GetHiddenTrackNames() const {
    return hidden_track_names_;
  }

  void SetPinnedTrackNames(const absl::flat_hash_set<std::string>& names) {
    pinned_track_names_ = names;
  }

  void SetHiddenTrackNames(const absl::flat_hash_set<std::string>& names) {
    hidden_track_names_ = names;
  }

 private:
  void SetupDefaultMockBehavior() {
    ON_CALL(*this, DrawGroup)
        .WillByDefault([this](int group_index, double px_per_time_unit_val,
                              Pixel scroll_y, Pixel window_height) {
          this->DrawGroupBase(group_index, px_per_time_unit_val, scroll_y,
                              window_height);
        });
    ON_CALL(*this, DrawEventsForLevel)
        .WillByDefault([this](int group_index,
                              absl::Span<const int> event_indices,
                              double px_per_time_unit, int level_in_group,
                              const ImVec2& pos, const ImVec2& max,
                              Pixel event_height, Pixel padding_bottom) {
          this->DrawEventsForLevelBase(group_index, event_indices,
                                       px_per_time_unit, level_in_group, pos,
                                       max, event_height, padding_bottom);
        });
  }

  ColorPalette color_palette_ = ColorPalette::Default();
};

// Test fixture for tests that require an ImGui context.
template <typename TimelineT>
class TimelineImGuiTestFixture : public ::testing::Test {
 protected:
  TimelineImGuiTestFixture() : timeline_(color_palette_) {}

  void SetUp() override {
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    // Set dummy display size and delta time, required for ImGui to function.
    io.DisplaySize = ImVec2(1920, 1080);
    io.DeltaTime = 0.1f;
    // The font atlas must be built before ImGui::NewFrame() is called.
    io.Fonts->Build();
    FlameChartTimelineData data;
    data.groups.push_back({.name = "group",
                           .start_level = 0,
                           .nesting_level = kThreadNestingLevel,
                           .expanded = true});
    timeline_.SetTimelineData(std::move(data));
  }

  void TearDown() override { ImGui::DestroyContext(); }

  void SimulateFrame() {
    ImGui::NewFrame();
    // Draw() calls HandleKeyboard() internally, which may update animation
    // targets (e.g., via Pan/Zoom).
    timeline_.Draw();
    // Update all animations by delta time. This must be called *after* Draw()
    // to ensure animations progress towards targets set in HandleKeyboard().
    Animation::UpdateAll(ImGui::GetIO().DeltaTime);
    ImGui::EndFrame();
  }

  void SimulateFrame(Pixel scroll_y, Pixel window_height) {
    ImGui::NewFrame();
    ImGui::SetScrollY(scroll_y);
    ImGui::SetWindowSize(ImVec2(1000.0f, window_height));
    timeline_.Draw();
    Animation::UpdateAll(ImGui::GetIO().DeltaTime);
    ImGui::EndFrame();
  }

  void SimulateKeyHeldForDuration(ImGuiKey key, float duration) {
    ImGuiIO& io = ImGui::GetIO();
    io.DeltaTime = duration;
    io.AddKeyEvent(key, true);
    // Set DownDuration to 0.0f. ImGui::NewFrame() in SimulateFrame() increments
    // DownDuration by io.DeltaTime before Draw()/HandleKeyboard() is called.
    // Setting it to 0 ensures HandleKeyboard sees io.DeltaTime as DownDuration.
    ImGui::GetKeyData(key)->DownDuration = 0.0f;
  }

  // Returns the X coordinate where the timeline track area starts (i.e., the
  // right edge of the label column).
  float GetTimelineStartX() const { return timeline_.GetLabelWidth(); }

  // Returns the draw list of the "SelectionOverlay" child window, in which
  // time range curtains are drawn, or nullptr if the window does not exist.
  ImDrawList* absl_nullable GetSelectionOverlayDrawList() {
    ImGuiWindow* timeline_window = ImGui::FindWindowByName("Timeline viewer");
    if (timeline_window == nullptr) return nullptr;
    for (ImGuiWindow* child : timeline_window->DC.ChildWindows) {
      if (absl::StrContains(child->Name, "SelectionOverlay")) {
        return child->DrawList;
      }
    }
    return nullptr;
  }

  // Whether `draw_list` contains a vertex in the selection color (ignoring
  // alpha), i.e. whether a time range curtain was drawn into it.
  bool HasSelectionColoredVertex(const ImDrawList& draw_list) const {
    const ImU32 selection_rgb =
        color_palette_.GetColor(ColorPalette::Key::kSelection)
            .value_or(kSelectedTimeRangeColor) &
        0x00FFFFFF;
    return absl::c_any_of(draw_list.VtxBuffer,
                          [selection_rgb](const ImDrawVert& vtx) {
                            return (vtx.col & 0x00FFFFFF) == selection_rgb;
                          });
  }

  void SimulateLabelColumnResizeDragStart() {
    // Produce one frame to init window.
    SimulateFrame();

    ImGuiWindow* window = ImGui::FindWindowByName("Timeline viewer");
    float win_x = window ? window->Pos.x : 0.0f;
    float win_y = window ? window->DC.CursorStartPos.y : 0.0f;

    // The resize handle is positioned at `label_width_ - 4.0f` with width 8.0f.
    // The timeline area starts at `label_width_`.
    // By clicking at `label_width_ - 2.0f`, we hit the resize handle but avoid
    // `GetTimelineArea()` which would trigger `HandleMouseDown`, ensuring only
    // resize happens.
    float resize_handle_x = win_x + GetTimelineStartX() - 2.0f;
    float resize_handle_y = win_y + 34.0f;

    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(resize_handle_x, resize_handle_y);
    SimulateFrame();
    io.AddMouseButtonEvent(0, true);
    SimulateFrame();
  }

  struct EventDef {
    absl::string_view name;
    double start_time;
    double total_time;
    int level;
    ProcessId pid = 1;
    ThreadId tid = 1;
    EventId event_id = 100;
  };

  FlameChartTimelineData CreateTimelineData(
      absl::Span<const EventDef> events, absl::Span<const Group> groups = {}) {
    FlameChartTimelineData data;
    if (!groups.empty()) {
      data.groups.assign(groups.begin(), groups.end());
    } else {
      absl::btree_map<int, std::pair<ProcessId, ThreadId>> level_to_pid_tid;
      for (const EventDef& ev : events) {
        if (ev.level >= 0) {
          level_to_pid_tid.try_emplace(ev.level, ev.pid, ev.tid);
        }
      }
      if (level_to_pid_tid.empty()) {
        data.groups.push_back({.type = Group::Type::kFlame,
                               .name = "Group 1",
                               .start_level = 0,
                               .pid = (!events.empty() ? events[0].pid : 0),
                               .tid = (!events.empty() ? events[0].tid : 0)});
      } else {
        int g_idx = 0;
        for (const auto& [lvl, pid_tid] : level_to_pid_tid) {
          data.groups.push_back({.type = Group::Type::kFlame,
                                 .name = absl::StrCat("Group ", ++g_idx),
                                 .start_level = lvl,
                                 .pid = pid_tid.first,
                                 .tid = pid_tid.second});
        }
      }
    }
    int max_level = -1;
    for (const EventDef& ev : events) {
      data.entry_names.push_back(std::string(ev.name));
      data.entry_start_times.push_back(ev.start_time);
      data.entry_total_times.push_back(ev.total_time);
      data.entry_levels.push_back(ev.level);
      data.entry_event_ids.push_back(ev.event_id);
      if (ev.level > max_level) {
        max_level = ev.level;
      }
      if (!data.groups.empty()) {
        const std::vector<Group>::iterator it = absl::c_upper_bound(
            data.groups, ev.level,
            [](int lvl, const Group& g) { return lvl < g.start_level; });
        if (it != data.groups.begin()) {
          Group& grp = *std::prev(it);
          if (grp.pid == 0) grp.pid = ev.pid;
          if (grp.tid == 0) grp.tid = ev.tid;
        } else if (ev.level < 0) {
          if (data.groups[0].pid == 0) data.groups[0].pid = ev.pid;
          if (data.groups[0].tid == 0) data.groups[0].tid = ev.tid;
        }
      }
    }
    if (max_level >= 0) {
      std::vector<std::vector<int>> events_by_lvl(max_level + 1);
      for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].level >= 0) {
          events_by_lvl[events[i].level].push_back(static_cast<int>(i));
        }
      }
      data.level_offsets.clear();
      data.level_event_indices.clear();
      data.level_offsets.push_back(0);
      for (const std::vector<int>& lvl_events : events_by_lvl) {
        data.level_event_indices.insert(data.level_event_indices.end(),
                                        lvl_events.begin(), lvl_events.end());
        data.level_offsets.push_back(data.level_event_indices.size());
      }
    }
    return data;
  }

  ParsedTraceEvents CreateSearchResults(absl::Span<const EventDef> events) {
    ParsedTraceEvents search_results;
    search_results.flame_events.reserve(events.size());
    for (const EventDef& ev : events) {
      search_results.flame_events.push_back(TraceEvent{
          .ph = Phase::kComplete,
          .event_id = ev.event_id,
          .pid = ev.pid,
          .tid = ev.tid,
          .name = std::string(ev.name),
          .ts = ev.start_time,
          .dur = ev.total_time,
      });
    }
    return search_results;
  }

  void SetupDeferredFetchExperiment(bool& request_triggered) {
    timeline_.set_data_time_range({0.0, 10000000.0});
    timeline_.set_fetched_data_time_range({0.0, 2000000.0});
    timeline_.set_is_incremental_loading(false);
    timeline_.set_event_callback(
        [&](absl::string_view type, const EventData& detail) {
          if (type == kFetchData) {
            request_triggered = true;
          }
        });
    timeline_.SetVisibleRange({0.0, 1000000.0});
    request_triggered = false;
  }

  ColorPalette color_palette_ = ColorPalette::Default();
  TimelineT timeline_;
};

using MockTimelineImGuiFixture = TimelineImGuiTestFixture<MockTimeline>;

// Subclass exposing protected Timeline members for white-box unit tests.
class TestTimeline : public Timeline {
 public:
  using Timeline::CompactTimelineDataToMipOverview;
  using Timeline::flattened_groups_;
  using Timeline::GetGroupBottom;
  using Timeline::GetGroupTop;
  using Timeline::hidden_track_names_;
  using Timeline::pinned_track_names_;

  using Timeline::group_visible;
  using Timeline::Pan;
  using Timeline::Scroll;
  using Timeline::Timeline;
  using Timeline::Zoom;
};

using RealTimelineImGuiFixture = TimelineImGuiTestFixture<TestTimeline>;

}  // namespace testing
}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_TEST_FIXTURE_H_
