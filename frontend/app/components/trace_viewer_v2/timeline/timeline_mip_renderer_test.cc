#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_internal.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_test_fixture.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace testing {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Le;
using ::testing::Pair;

struct QuadXRange {
  float min_x;
  float max_x;
};

// Runs a single Timeline::Draw() frame and closes the ImGui frame on scope
// exit.
class ScopedTimelineFrame {
 public:
  explicit ScopedTimelineFrame(Timeline& timeline) {
    ImGui::NewFrame();
    timeline.Draw();
  }
  ScopedTimelineFrame(const ScopedTimelineFrame&) = delete;
  ScopedTimelineFrame& operator=(const ScopedTimelineFrame&) = delete;
  ~ScopedTimelineFrame() { ImGui::EndFrame(); }
};

// Opens an ImGui test window for one frame and closes it cleanly on scope exit.
class ScopedTestWindow {
 public:
  explicit ScopedTestWindow(const char* name, ImVec2 pos = ImVec2(0.0f, 0.0f),
                            ImVec2 size = ImVec2(800.0f, 600.0f)) {
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::Begin(name);
    draw_list_ = ImGui::GetWindowDrawList();
  }
  ScopedTestWindow(const ScopedTestWindow&) = delete;
  ScopedTestWindow& operator=(const ScopedTestWindow&) = delete;
  ~ScopedTestWindow() {
    ImGui::End();
    ImGui::EndFrame();
  }

  ImDrawList* draw_list() const { return draw_list_; }

 private:
  ImDrawList* draw_list_ = nullptr;
};

class HeadlessTextTimeline : public Timeline {
 public:
  explicit HeadlessTextTimeline(ColorPalette& palette) : Timeline(palette) {}
  int text_size_calls() const { return text_size_calls_; }

 protected:
  ImVec2 GetTextSize(absl::string_view text) const override {
    ++text_size_calls_;
    float width = 0.0f;
    for (char ch : text) {
      if (ch == '\n') continue;
      width += (ch == '.') ? 2.0f : 7.0f;
    }
    return ImVec2(width, 14.0f);
  }

 private:
  mutable int text_size_calls_ = 0;
};

class ScopedNullContext {
 public:
  ScopedNullContext() : saved_(ImGui::GetCurrentContext()) {
    ImGui::SetCurrentContext(nullptr);
  }
  ScopedNullContext(const ScopedNullContext&) = delete;
  ScopedNullContext& operator=(const ScopedNullContext&) = delete;
  ~ScopedNullContext() { ImGui::SetCurrentContext(saved_); }

 private:
  ImGuiContext* saved_ = nullptr;
};

ImGuiWindow* FindWindowContaining(absl::string_view name_substr) {
  ImVector<ImGuiWindow*>& windows = ImGui::GetCurrentContext()->Windows;
  ImGuiWindow** const it =
      absl::c_find_if(windows, [name_substr](const ImGuiWindow* window) {
        return absl::StrContains(window->Name, name_substr);
      });
  return (it != windows.end()) ? *it : nullptr;
}

QuadXRange GetQuadXRange(const ImDrawList& draw_list, int base_vtx) {
  float min_x = draw_list.VtxBuffer[base_vtx].pos.x;
  float max_x = min_x;
  for (int k = 1; k < 4; ++k) {
    const float vx = draw_list.VtxBuffer[base_vtx + k].pos.x;
    min_x = std::min(min_x, vx);
    max_x = std::max(max_x, vx);
  }
  return {.min_x = min_x, .max_x = max_x};
}

FlameChartTimelineData MakeCounterTimelineData(absl::string_view name,
                                               CounterData counter_data) {
  FlameChartTimelineData data;
  data.groups.push_back({.type = Group::Type::kCounter,
                         .name = std::string(name),
                         .start_level = 0,
                         .nesting_level = 0,
                         .expanded = true});
  data.counter_data_by_group_index[0] = std::move(counter_data);
  return data;
}

FlameChartTimelineData MakeSingleThreadData(absl::string_view process_name,
                                            absl::string_view thread_name,
                                            int level_count = 1,
                                            bool thread_expanded = true,
                                            ThreadId tid = 10) {
  FlameChartTimelineData data;
  Group proc = MakeProcessGroup(process_name, /*start_level=*/0, level_count,
                                /*expanded=*/true, /*pid=*/1);
  proc.child_indices = {1};
  proc.has_children = true;
  Group thread =
      MakeThreadGroup(thread_name, /*parent_index=*/0, /*start_level=*/0,
                      level_count, thread_expanded, /*pid=*/1, tid);
  data.groups = {std::move(proc), std::move(thread)};
  return data;
}

struct SingleLevelSpec {
  absl::string_view thread_name = "TestThread";
  int level_count = 1;
  bool thread_expanded = true;
  bool sorted = false;
  bool populate_stats = false;
  bool non_overlapping = false;
  std::vector<std::string> interned_pool;
  std::vector<std::string> entry_names;
  std::vector<uint32_t> name_indices;
  std::vector<double> starts;
  std::vector<double> durs;
  std::vector<int> level_event_indices;
};

FlameChartTimelineData MakeSingleLevelData(const SingleLevelSpec& spec) {
  FlameChartTimelineData data = MakeSingleThreadData(
      "Proc", spec.thread_name, spec.level_count, spec.thread_expanded);
  data.all_levels_start_sorted = spec.sorted;
  data.interned_string_pool = spec.interned_pool;
  data.entry_names = spec.entry_names;
  data.entry_name_indices = spec.name_indices;
  data.entry_start_times = spec.starts;
  data.entry_total_times = spec.durs;
  data.entry_levels.assign(spec.starts.size(), 0);
  data.level_event_indices = spec.level_event_indices;
  const size_t level0_count = spec.level_event_indices.empty()
                                  ? spec.starts.size()
                                  : spec.level_event_indices.size();
  data.level_offsets.assign(spec.level_count + 1, level0_count);
  data.level_offsets[0] = 0;
  if (spec.populate_stats && !spec.starts.empty()) {
    double min_s = spec.starts[0];
    double max_e = spec.starts[0];
    for (size_t i = 0; i < spec.starts.size(); ++i) {
      const double dur =
          (i < spec.durs.size() && spec.durs[i] > 0.0) ? spec.durs[i] : 0.0;
      min_s = std::min(min_s, spec.starts[i]);
      max_e = std::max(max_e, spec.starts[i] + dur);
    }
    data.level_stats = {FlameChartTimelineData::LevelStats{
        .min_start_ps = static_cast<uint64_t>(std::max(0.0, min_s) * 1e6),
        .max_end_ps = static_cast<uint64_t>(std::max(0.0, max_e) * 1e6),
        .count = static_cast<uint32_t>(level0_count),
        .non_overlapping = spec.non_overlapping,
    }};
  }
  return data;
}

void AppendUniformEvents(FlameChartTimelineData& data, int level, int count,
                         double start_us, double step_us, double dur_us,
                         absl::string_view name = "op") {
  const bool use_interned = !data.interned_string_pool.empty();
  for (int i = 0; i < count; ++i) {
    if (use_interned) {
      data.entry_name_indices.push_back(1u);
    } else {
      data.entry_names.emplace_back(name);
    }
    data.entry_levels.push_back(level);
    data.entry_start_times.push_back(start_us +
                                     static_cast<double>(i) * step_us);
    data.entry_total_times.push_back(dur_us);
  }
}

void LoadTimelineForGpuDraw(Timeline& timeline, FlameChartTimelineData data,
                            TimeRange data_range, TimeRange visible_range) {
  timeline.set_force_gpu_flame_batch_mode_for_test(true);
  timeline.set_data_time_range(data_range);
  timeline.SetVisibleRange(visible_range, /*animate=*/false);
  timeline.SetTimelineData(std::move(data));
}

const std::vector<Timeline::GpuFlameBatch>& LoadAndDrawGpu(
    Timeline& timeline, FlameChartTimelineData data, TimeRange data_range,
    TimeRange visible_range) {
  LoadTimelineForGpuDraw(timeline, std::move(data), data_range, visible_range);
  return DrawFrameAndGetBatches(timeline);
}

const std::vector<Timeline::GpuFlameBatch>& LoadAndDrawGpu(
    Timeline& timeline, FlameChartTimelineData data, TimeRange range) {
  return LoadAndDrawGpu(timeline, std::move(data), range, range);
}

void ForceCompactOverview(TestTimeline& timeline) {
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_is_compacted(true);
  timeline.set_max_uncompacted_overview_entries_for_test(0);
  timeline.set_max_uncompacted_overview_bytes_for_test(0);
  timeline.CompactTimelineDataToMipOverview();
}

struct InstanceSpan {
  double start = 0.0;
  double end = 0.0;
};

InstanceSpan DynamicInstanceSpan(const Timeline& timeline, size_t index) {
  const std::array<float, 4> t =
      timeline.dynamic_raw_flame_instance_times_for_test(index);
  return {
      .start = static_cast<double>(t[0]) + static_cast<double>(t[1]),
      .end = static_cast<double>(t[2]) + static_cast<double>(t[3]),
  };
}

std::vector<Group> MakeSingleThreadProcessGroups(
    absl::string_view thread_name, int level_count, bool wide_name_ids = false,
    std::vector<uint32_t> local_name_ids = {}, size_t name_offset = 0) {
  Group proc = MakeProcessGroup("Device 0", 0, level_count, /*expanded=*/true,
                                /*pid=*/1);
  Group thread = MakeThreadGroup(thread_name, /*parent_index=*/0,
                                 /*start_level=*/0, level_count,
                                 /*expanded=*/true, /*pid=*/1, /*tid=*/10);
  thread.wide_name_ids = wide_name_ids;
  thread.local_name_ids = std::move(local_name_ids);
  thread.name_offset = name_offset;
  proc.child_indices = {1};
  proc.has_children = true;
  return {std::move(proc), std::move(thread)};
}

struct ThreadGroupSpec {
  absl::string_view name;
  int start_level = 0;
  int level_count = 1;
  bool expanded = true;
  ThreadId tid = 1;
  std::vector<uint32_t> local_name_ids = {};
  size_t name_offset = 0;
};

std::vector<Group> MakeProcessWithThreads(
    absl::string_view proc_name, int total_levels,
    absl::Span<const ThreadGroupSpec> threads, ProcessId pid = 1) {
  Group proc =
      MakeProcessGroup(proc_name, 0, total_levels, /*expanded=*/true, pid);
  proc.has_children = true;
  proc.child_indices.reserve(threads.size());
  std::vector<Group> groups;
  groups.reserve(threads.size() + 1);
  groups.push_back(std::move(proc));
  for (size_t i = 0; i < threads.size(); ++i) {
    const ThreadGroupSpec& spec = threads[i];
    groups[0].child_indices.push_back(static_cast<int>(i + 1));
    Group thread =
        MakeThreadGroup(spec.name, /*parent_index=*/0, spec.start_level,
                        spec.level_count, spec.expanded, pid, spec.tid);
    thread.local_name_ids = spec.local_name_ids;
    thread.name_offset = spec.name_offset;
    groups.push_back(std::move(thread));
  }
  return groups;
}

int ColorChannel(ImU32 color, int shift) {
  return static_cast<int>((color >> shift) & 0xFFU);
}

size_t FindTraceColorSlot(const ColorPalette& palette, absl::string_view name) {
  const absl::Span<const ImU32> colors = palette.GetTraceColors();
  const ImU32 target = GetColorForId(name, colors);
  const absl::Span<const ImU32>::const_iterator it =
      absl::c_find(colors, target);
  return it != colors.end() ? static_cast<size_t>(it - colors.begin()) : 0u;
}

void AppendUniformPackedEvents(
    FlameChartTimelineData& data, int count, uint64_t start_ps,
    uint64_t step_ps, uint64_t dur_ps,
    std::optional<uint16_t> compact_u16_lid = std::nullopt) {
  for (int i = 0; i < count; ++i) {
    data.packed_start_ps_.PushBack(start_ps +
                                   static_cast<uint64_t>(i) * step_ps);
    data.packed_total_ps_.PushBack(dur_ps);
    if (compact_u16_lid.has_value()) {
      data.compact_name_u16_.push_back(*compact_u16_lid);
    }
  }
}

int PushPackedEvent(FlameChartTimelineData& data, uint64_t start_ps,
                    uint64_t dur_ps,
                    std::optional<uint16_t> u16_lid = std::nullopt) {
  const int idx = static_cast<int>(data.total_events());
  data.packed_start_ps_.PushBack(start_ps);
  data.packed_total_ps_.PushBack(dur_ps);
  if (u16_lid.has_value()) {
    data.compact_name_u16_.push_back(*u16_lid);
  }
  return idx;
}

void AppendUnpackedEvents(FlameChartTimelineData& data, int count, double start,
                          double step, double dur) {
  for (int i = 0; i < count; ++i) {
    data.entry_start_times.push_back(start + static_cast<double>(i) * step);
    data.entry_total_times.push_back(dur);
  }
}

void FinalizeSingleLevelUnpacked(FlameChartTimelineData& data,
                                 absl::string_view op_name,
                                 absl::string_view thread_name,
                                 bool all_sorted = true) {
  const size_t n = data.entry_start_times.size();
  data.all_levels_start_sorted = all_sorted;
  data.interned_string_pool = {"", std::string(op_name)};
  data.entry_levels.assign(n, 0);
  data.entry_name_indices.assign(n, 1u);
  if (data.level_offsets.empty()) {
    data.level_offsets = {0, data.level_event_indices.empty()
                                 ? n
                                 : data.level_event_indices.size()};
  }
  data.groups = MakeSingleThreadProcessGroups(thread_name, 1);
}

FlameChartTimelineData MakeUnpackedLevelData(int count, double step_us = 10.0,
                                             double duration_us = 1.0,
                                             bool populate_csr = false,
                                             absl::string_view name = "op") {
  FlameChartTimelineData d;
  d.entry_names.assign(count, std::string(name));
  d.entry_levels.assign(count, 0);
  d.entry_start_times.reserve(count);
  d.entry_total_times.assign(count, duration_us);
  if (populate_csr) {
    d.level_event_indices.reserve(count);
  }
  for (int i = 0; i < count; ++i) {
    d.entry_start_times.push_back(static_cast<double>(i) * step_us);
    if (populate_csr) {
      d.level_event_indices.push_back(i);
    }
  }
  d.level_offsets = {0, static_cast<size_t>(count)};
  return d;
}

void ConfigureCompactionBudget(Timeline& tl, size_t max_entries,
                               size_t max_bytes, bool full_fidelity = false) {
  tl.set_incremental_fetch_enabled(true);
  tl.set_full_fidelity_mode(full_fidelity);
  tl.set_max_uncompacted_overview_entries_for_test(max_entries);
  tl.set_max_uncompacted_overview_bytes_for_test(max_bytes);
}

template <typename Fn>
void WithHostWindow(const char* name, Fn&& fn) {
  ImGui::NewFrame();
  ImGui::Begin(name);
  fn(ImGui::GetWindowDrawList());
  ImGui::End();
  ImGui::EndFrame();
}

void DrawLevelBase(MockTimeline& tl, int group_index,
                   absl::Span<const int> event_indices, double px_per_time_unit,
                   int level_in_group, float max_x) {
  tl.DrawEventsForLevelBase(group_index, event_indices, px_per_time_unit,
                            level_in_group, ImVec2(0, 100), ImVec2(max_x, 120),
                            16.0f, 2.0f);
}

int DrawFrameTotalVtxCount(Timeline& tl) {
  DrawFrameAndGetBatches(tl);
  const ImDrawData* draw_data = ImGui::GetDrawData();
  return draw_data != nullptr ? draw_data->TotalVtxCount : 0;
}

// Appends a collapsed process group and a single child thread group.
void AppendCollapsedProcess(FlameChartTimelineData& data,
                            absl::string_view process_name,
                            absl::string_view thread_name, int start_level,
                            int level_count, ProcessId pid,
                            size_t name_offset = 0) {
  const int proc_idx = static_cast<int>(data.groups.size());
  Group process = MakeProcessGroup(process_name, start_level, level_count,
                                   /*expanded=*/false, pid);
  process.has_children = true;
  process.child_indices = {proc_idx + 1};
  Group thread =
      MakeThreadGroup(thread_name, proc_idx, start_level, level_count,
                      /*expanded=*/false, pid, static_cast<ThreadId>(pid * 10));
  thread.local_name_ids = {1u};
  thread.name_offset = name_offset;
  data.groups.push_back(std::move(process));
  data.groups.push_back(std::move(thread));
}

void PushPackedNamedEvent(FlameChartTimelineData& data, uint64_t rel_ps,
                          uint64_t dur_ps) {
  PushPackedEvent(data, rel_ps, dur_ps, /*u16_lid=*/0u);
}

void AttachCollapsedProcessGroups(FlameChartTimelineData& data,
                                  absl::string_view process_name,
                                  int num_levels,
                                  absl::string_view thread_prefix = "Stream ") {
  Group process = MakeProcessGroup(process_name, /*start_level=*/0, num_levels,
                                   /*expanded=*/false, /*pid=*/1);
  process.has_children = true;
  data.groups.clear();
  data.groups.reserve(num_levels + 1);
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    process.child_indices.push_back(lvl + 1);
  }
  data.groups.push_back(std::move(process));
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    data.groups.push_back(MakeThreadGroup(
        absl::StrCat(thread_prefix, lvl), /*parent_index=*/0, lvl,
        /*level_count=*/1, /*expanded=*/false, /*pid=*/1,
        static_cast<ThreadId>(10 + lvl)));
  }
}

double SumOccupiedBinsUs(absl::Span<const float> bins) {
  double total_us = 0.0;
  for (float value : bins) total_us += static_cast<double>(value);
  return total_us;
}

double ProcessPyramidOccupiedUs(const Timeline& timeline, size_t index = 0) {
  return SumOccupiedBinsUs(timeline.process_utilization_pyramids_for_test()
                               .at(index)
                               .levels[0]
                               .occupied_us_bins);
}

enum class CompactionMode { kForceCompact, kAllowUncompacted };

void ConfigureCompactionPolicy(Timeline& timeline, CompactionMode mode) {
  const bool force_compact = (mode == CompactionMode::kForceCompact);
  timeline.set_full_fidelity_mode(false);
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_max_uncompacted_overview_entries_for_test(force_compact ? 0
                                                                       : 10000);
  timeline.set_max_uncompacted_overview_bytes_for_test(
      force_compact ? 0 : 100 * 1024 * 1024);
  timeline.set_is_compacted(force_compact);
}

void LoadTimelineWithRange(Timeline& timeline, FlameChartTimelineData data,
                           TimeRange range) {
  timeline.set_data_time_range(range);
  timeline.SetVisibleRange(range, /*animate=*/false);
  timeline.SetTimelineData(std::move(data));
}

// Computes per-level overlap bins directly from raw entries as a brute-force
// reference oracle for process utilization pyramids.
std::vector<float> ComputeReferenceProcessUtilizationBins(
    const FlameChartTimelineData& data, int num_levels, Microseconds min_ts,
    Microseconds span, int num_bins) {
  const double bin_width = span / static_cast<double>(num_bins);
  const double inv_bin_width = 1.0 / bin_width;
  const int max_bin = num_bins - 1;
  std::vector<float> expected_bins(num_bins, 0.0f);
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    const LevelEventsView events = data.LevelEvents(lvl);
    for (size_t k = 0; k < events.size(); ++k) {
      const int idx = events[k];
      const Microseconds start = data.entry_start_times[idx];
      const Microseconds end = start + data.entry_total_times[idx];
      const int first_bin = std::clamp(
          static_cast<int>(std::floor((start - min_ts) * inv_bin_width)), 0,
          max_bin);
      const int last_bin = std::clamp(
          static_cast<int>(std::ceil((end - min_ts) * inv_bin_width - 1e-9)),
          first_bin, max_bin);
      for (int bin = first_bin; bin <= last_bin; ++bin) {
        const Microseconds bin_start = min_ts + bin * bin_width;
        const Microseconds overlap =
            std::min(end, bin_start + bin_width) - std::max(start, bin_start);
        if (overlap > 0.0) expected_bins[bin] += static_cast<float>(overlap);
      }
    }
  }
  return expected_bins;
}

enum class OracleDataKind { kDyadic, kNonDyadic };

// Builds a two-level process timeline for oracle parity checks: level 0 has
// 250 events (reuses LevelMipPyramid bounds, including an interior long event
// at index 10) and level 1 has 100 events (falls back to raw scanning).
FlameChartTimelineData MakeTwoLevelOracleData(OracleDataKind kind) {
  const bool dyadic = (kind == OracleDataKind::kDyadic);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "ProcOp"};
  data.level_offsets = {0, 250, 350};
  auto push = [&](uint16_t level, Microseconds start, Microseconds dur) {
    const int idx = static_cast<int>(data.entry_start_times.size());
    data.entry_levels.push_back(level);
    data.entry_start_times.push_back(start);
    data.entry_total_times.push_back(dur);
    data.entry_name_indices.push_back(1);
    data.level_event_indices.push_back(idx);
  };
  for (int i = 0; i < 250; ++i) {
    const Microseconds start = dyadic ? (50.0 + i * 17.25) : (50.1 + i * 17.3);
    const Microseconds dur =
        (i == 10)
            ? (dyadic ? 5000.0 : 5000.7)
            : ((i % 11 == 0)
                   ? (dyadic ? 45.5 : 45.7)
                   : (dyadic ? (0.5 + (i % 7) * 1.25) : (0.3 + (i % 7) * 1.1)));
    push(0, start, dur);
  }
  for (int i = 0; i < 100; ++i) {
    const Microseconds start = dyadic ? (80.0 + i * 31.0) : (80.2 + i * 31.3);
    const Microseconds dur =
        (i % 5 == 0) ? (dyadic ? 62.0 : 62.4) : (dyadic ? 3.75 : 3.7);
    push(1, start, dur);
  }
  AttachCollapsedProcessGroups(data, "Device 0", /*num_levels=*/2);
  return data;
}

struct EventRun {
  int count = 0;
  Microseconds start_us = 0.0;
  Microseconds step_us = 0.0;
  Microseconds duration_us = 0.0;
};

FlameChartTimelineData MakeSingleLevelRunsData(
    absl::string_view process_name, absl::Span<const EventRun> runs) {
  FlameChartTimelineData data;
  AttachCollapsedProcessGroups(data, process_name, /*num_levels=*/1,
                               /*thread_prefix=*/"T");
  size_t total = 0;
  for (const EventRun& run : runs) total += static_cast<size_t>(run.count);
  data.entry_names.assign(total, "op");
  data.entry_levels.assign(total, 0);
  data.entry_start_times.reserve(total);
  data.entry_total_times.reserve(total);
  for (const EventRun& run : runs) {
    for (int i = 0; i < run.count; ++i) {
      data.entry_start_times.push_back(run.start_us +
                                       static_cast<double>(i) * run.step_us);
      data.entry_total_times.push_back(run.duration_us);
    }
  }
  data.level_offsets = {0, total};
  return data;
}

// Populates CSR indices with out-of-range sentinels at bisection midpoints
// (5000, 10001, 15002 for N=20000) while keeping valid front/back endpoints so
// LevelMipPyramid builds and both PartitionPoint passes exercise out-of-range
// guards without truncating valid events.
void AttachCorruptCsrMidpointSentinels(FlameChartTimelineData& data,
                                       size_t num_events) {
  data.level_event_indices.reserve(num_events + 3);
  for (size_t i = 0; i < num_events; ++i) {
    const size_t pos = data.level_event_indices.size();
    if (pos == 5000 || pos == 15002) {
      data.level_event_indices.push_back(-1);
    } else if (pos == 10001) {
      data.level_event_indices.push_back(static_cast<int>(num_events));
    }
    data.level_event_indices.push_back(static_cast<int>(i));
  }
  data.level_offsets = {0, data.level_event_indices.size()};
}

enum class SiblingStorageKind { kPacked, kUnpacked };

// Builds two sibling single-level collapsed processes (P0 on [0, 1), P1 on
// [1, 2)), each with 300 events at [i * 10, i * 10 + 5] us.
FlameChartTimelineData MakeTwoSiblingProcessesData(SiblingStorageKind storage) {
  const bool packed = (storage == SiblingStorageKind::kPacked);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "op"};
  AppendCollapsedProcess(data, "P0", "T0", /*start_level=*/0, /*level_count=*/1,
                         /*pid=*/1, /*name_offset=*/0);
  AppendCollapsedProcess(data, "P1", "T1", /*start_level=*/1, /*level_count=*/1,
                         /*pid=*/2, /*name_offset=*/packed ? 300 : 0);
  if (packed) {
    data.ReservePacked(600);
    for (int lvl = 0; lvl < 2; ++lvl) {
      for (int i = 0; i < 300; ++i) {
        PushPackedNamedEvent(data, static_cast<uint64_t>(i) * 10'000'000ULL,
                             5'000'000ULL);
      }
    }
  } else {
    for (int lvl = 0; lvl < 2; ++lvl) {
      for (int i = 0; i < 300; ++i) {
        data.entry_levels.push_back(static_cast<uint16_t>(lvl));
        data.entry_start_times.push_back(static_cast<double>(i) * 10.0);
        data.entry_total_times.push_back(5.0);
        data.entry_name_indices.push_back(1);
      }
    }
  }
  data.level_offsets = {0, 300, 600};
  return data;
}

constexpr size_t kMaxZoomMipCacheBytes = 8u * 1024u * 1024u;

void AppendLegacyUniformEvents(FlameChartTimelineData& data, int count,
                               absl::string_view name, double first_start_us,
                               double step_us, double dur_us,
                               bool populate_csr = false) {
  for (int i = 0; i < count; ++i) {
    const int idx = static_cast<int>(data.entry_start_times.size());
    data.entry_names.emplace_back(name);
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(first_start_us +
                                     static_cast<double>(i) * step_us);
    data.entry_total_times.push_back(dur_us);
    if (populate_csr) {
      data.level_event_indices.push_back(idx);
    }
  }
}

FlameChartTimelineData MakeSingleThreadZoomTimeline(
    absl::string_view thread_name, std::vector<std::string> string_pool = {},
    bool all_levels_start_sorted = true) {
  FlameChartTimelineData data;
  data.all_levels_start_sorted = all_levels_start_sorted;
  data.interned_string_pool = std::move(string_pool);
  Group proc = MakeProcessGroup("Process 1", 0, 1, /*expanded=*/true, 1);
  proc.has_children = true;
  proc.child_indices = {1};
  Group thread = MakeThreadGroup(thread_name, 0, 0, 1, /*expanded=*/true, 1, 1);
  if (data.interned_string_pool.size() > 1) {
    thread.local_name_ids.reserve(data.interned_string_pool.size() - 1);
    for (uint32_t i = 1; i < data.interned_string_pool.size(); ++i) {
      thread.local_name_ids.push_back(i);
    }
    thread.name_offset = 0;
  }
  data.groups = {std::move(proc), std::move(thread)};
  return data;
}

FlameChartTimelineData MakeStandardZoomTimeline(
    int events_per_level = 12000, uint64_t start_step_ps = 5'000'000ULL,
    uint64_t dur_ps = 2'000'000ULL, absl::string_view op_name = "zoom_op",
    int num_levels = 1) {
  return MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = num_levels,
      .events_per_level = events_per_level,
      .start_step_ps = start_step_ps,
      .dur_ps = dur_ps,
      .string_pool = {"", std::string(op_name)},
  });
}

FlameChartTimelineData MakeGapPackedTimeline(absl::string_view thread_name,
                                             absl::string_view op_name) {
  FlameChartTimelineData data =
      MakeSingleThreadZoomTimeline(thread_name, {"", std::string(op_name)});
  constexpr int kHalf = 6000;
  data.ReservePacked(kHalf * 2);
  // First half in [0, 6000 us], empty gap in (6000, 54000 us), second half in
  // [54000, 60000 us].
  AppendUniformPackedEvents(data, kHalf, 0ULL, 1'000'000ULL, 500'000ULL, 0u);
  AppendUniformPackedEvents(data, kHalf, 54'000'000'000ULL, 1'000'000ULL,
                            500'000ULL, 0u);
  data.level_offsets = {0, data.total_events()};
  return data;
}

TEST_F(MockTimelineImGuiFixture,
       BuildLevelMipPyramidsTileForTileParityWithDirectMultiPassScan) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "KernelA", "KernelB", "KernelC", "KernelD"};
  // Level 0: 2500 events (activates mip 0=2048, mip 1=512, mip 2=128).
  // Level 1: 600 events (activates mip 1=512, mip 2=128; mip 0 inactive).
  // Level 2: 200 events (activates mip 2=128; mip 0 and mip 1 inactive).
  // Level 3: 100 events (all mip levels inactive when uncompacted).
  constexpr std::array<int, 4> kCountsPerLevel = {2500, 600, 200, 100};
  data.level_offsets = {0, 0, 0, 0, 0};
  for (int lvl = 0; lvl < 4; ++lvl) {
    Microseconds ts = 100.0;
    for (int i = 0; i < kCountsPerLevel[lvl]; ++i) {
      const Microseconds dur = 1.0 + static_cast<Microseconds>((i * 7) % 19);
      const int idx = static_cast<int>(data.entry_start_times.size());
      data.entry_levels.push_back(static_cast<uint16_t>(lvl));
      data.entry_start_times.push_back(ts);
      data.entry_total_times.push_back(dur);
      data.entry_name_indices.push_back(1 + (static_cast<uint32_t>(i) % 4));
      data.level_event_indices.push_back(idx);
      ts += dur + static_cast<Microseconds>(i % 5);
    }
    data.level_offsets[lvl + 1] = data.level_event_indices.size();
  }
  data.groups = {MakeThreadGroup("MipTrack", -1, 0, 4, true, 1, 1)};

  timeline_.SetTimelineData(std::move(data));

  const FlameChartTimelineData& td = timeline_.timeline_data();
  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 4u);

  constexpr std::array<int, Timeline::LevelMipPyramid::kNumMipLevels>
      kMipBinCounts = {2048, 512, 128};

  // Reference multi-pass per-mip-level event scan oracle.
  for (int lvl = 0; lvl < 4; ++lvl) {
    const absl::Span<const int> indices = td.level_events(lvl);
    const int first_idx = indices.front();
    const int last_idx = indices.back();
    const Microseconds level_min_ts = td.entry_start_times[first_idx];
    const Microseconds level_max_ts = std::max(
        td.entry_start_times[first_idx] + td.entry_total_times[first_idx],
        td.entry_start_times[last_idx] + td.entry_total_times[last_idx]);
    const Microseconds span = level_max_ts - level_min_ts;

    for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
      int num_bins = kMipBinCounts[m];
      if (timeline_.is_compacted() &&
          m == Timeline::LevelMipPyramid::kNumMipLevels - 1 &&
          static_cast<size_t>(num_bins) >= indices.size()) {
        num_bins = std::max<int>(32, static_cast<int>(indices.size() / 2));
      }
      const Timeline::LevelMipLevel& actual_mip = pyramids[lvl].levels[m];
      if (static_cast<size_t>(num_bins) >= indices.size()) {
        EXPECT_TRUE(actual_mip.tiles.empty());
        continue;
      }
      const Microseconds bin_width = span / static_cast<double>(num_bins);
      const double inv_bin_width = 1.0 / bin_width;
      EXPECT_DOUBLE_EQ(actual_mip.bin_width_us, bin_width);

      std::vector<Timeline::LevelMipTile> expected_tiles;
      int current_bin = -1;
      Microseconds dom_dur = -1.0;
      double weight_sum = 0.0;
      double r_sum = 0.0;
      double g_sum = 0.0;
      double b_sum = 0.0;

      auto finalize_expected = [&]() {
        if (expected_tiles.empty()) return;
        Timeline::LevelMipTile& tile = expected_tiles.back();
        if (weight_sum > 0.0) {
          const uint32_t r =
              static_cast<uint32_t>(std::clamp(r_sum / weight_sum, 0.0, 255.0));
          const uint32_t g =
              static_cast<uint32_t>(std::clamp(g_sum / weight_sum, 0.0, 255.0));
          const uint32_t b =
              static_cast<uint32_t>(std::clamp(b_sum / weight_sum, 0.0, 255.0));
          tile.blended_color = IM_COL32(r, g, b, 255);
        }
      };

      for (int idx : indices) {
        const Microseconds s = td.entry_start_times[idx];
        const Microseconds d = td.entry_total_times[idx];
        const Microseconds e = s + d;
        const ImU32 c = timeline_.get_event_color_for_test(idx);
        const double w = std::max(d, 1e-3);
        const double cr =
            static_cast<double>((c >> IM_COL32_R_SHIFT) & 0xFF) * w;
        const double cg =
            static_cast<double>((c >> IM_COL32_G_SHIFT) & 0xFF) * w;
        const double cb =
            static_cast<double>((c >> IM_COL32_B_SHIFT) & 0xFF) * w;
        const int bin =
            std::clamp(static_cast<int>((s - level_min_ts) * inv_bin_width), 0,
                       num_bins - 1);
        if (bin != current_bin) {
          finalize_expected();
          current_bin = bin;
          dom_dur = d;
          weight_sum = w;
          r_sum = cr;
          g_sum = cg;
          b_sum = cb;
          expected_tiles.push_back({
              .min_start = s,
              .max_end = e,
              .dominant_event_index = idx,
              .count = 1,
              .blended_color = c,
          });
        } else {
          Timeline::LevelMipTile& tile = expected_tiles.back();
          tile.max_end = std::max(tile.max_end, e);
          ++tile.count;
          weight_sum += w;
          r_sum += cr;
          g_sum += cg;
          b_sum += cb;
          if (d > dom_dur) {
            dom_dur = d;
            tile.dominant_event_index = idx;
          }
        }
      }
      finalize_expected();

      ASSERT_EQ(actual_mip.tiles.size(), expected_tiles.size())
          << "lvl=" << lvl << " m=" << m;
      for (size_t t = 0; t < expected_tiles.size(); ++t) {
        EXPECT_DOUBLE_EQ(actual_mip.tiles[t].min_start,
                         expected_tiles[t].min_start)
            << "lvl=" << lvl << " m=" << m << " tile=" << t;
        EXPECT_DOUBLE_EQ(actual_mip.tiles[t].max_end, expected_tiles[t].max_end)
            << "lvl=" << lvl << " m=" << m << " tile=" << t;
        EXPECT_EQ(actual_mip.tiles[t].dominant_event_index,
                  expected_tiles[t].dominant_event_index)
            << "lvl=" << lvl << " m=" << m << " tile=" << t;
        EXPECT_EQ(actual_mip.tiles[t].count, expected_tiles[t].count)
            << "lvl=" << lvl << " m=" << m << " tile=" << t;
        EXPECT_EQ(actual_mip.tiles[t].blended_color,
                  expected_tiles[t].blended_color)
            << "lvl=" << lvl << " m=" << m << " tile=" << t;
      }
    }
  }
}

TEST_F(
    MockTimelineImGuiFixture,
    BuildLevelMipPyramidsPackedFastPathTileParityIncludingOverlappingEvents) {
  constexpr int kNumEvents = 2500;
  FlameChartTimelineData packed_data;
  FlameChartTimelineData unpacked_data;
  packed_data.interned_string_pool = {"", "KernelA", "KernelB", "KernelC"};
  unpacked_data.interned_string_pool = packed_data.interned_string_pool;
  packed_data.time_origin_ps = 100000000ULL;  // 100.0 us.
  packed_data.level_offsets = {0, static_cast<size_t>(kNumEvents)};
  unpacked_data.level_offsets = {0, static_cast<size_t>(kNumEvents)};

  uint64_t rel_ps = 0;
  uint64_t max_end_abs_ps = packed_data.time_origin_ps;
  for (int i = 0; i < kNumEvents; ++i) {
    // Every 64th event has a long duration spanning multiple subsequent
    // mutually disjoint shorter events across bin0 boundaries inside the same
    // m=1 (512-bin) and m=2 (128-bin) tiles.
    const uint64_t dur_ps =
        (i % 64 == 0)
            ? 120000000ULL
            : (1000000ULL + static_cast<uint64_t>((i * 7) % 9) * 1000000ULL);
    const uint64_t abs_s_ps = packed_data.time_origin_ps + rel_ps;
    max_end_abs_ps = std::max(max_end_abs_ps, abs_s_ps + dur_ps);
    const uint16_t local_name_id =
        static_cast<uint16_t>(1 + (static_cast<uint32_t>(i) % 3));

    packed_data.packed_start_ps_.PushBack(rel_ps);
    packed_data.packed_total_ps_.PushBack(dur_ps);
    packed_data.compact_name_u16_.push_back(local_name_id);

    unpacked_data.entry_levels.push_back(0);
    unpacked_data.entry_start_times.push_back(static_cast<double>(abs_s_ps) *
                                              1e-6);
    unpacked_data.entry_total_times.push_back(static_cast<double>(dur_ps) *
                                              1e-6);
    unpacked_data.entry_name_indices.push_back(local_name_id);
    unpacked_data.level_event_indices.push_back(i);

    rel_ps += 12000000ULL;  // 12.0 us step so non-64th events are disjoint.
  }
  packed_data.level_stats = {{
      .min_start_ps = packed_data.time_origin_ps,
      .max_end_ps = max_end_abs_ps,
  }};
  Group grp = MakeThreadGroup("MipPackedTrack", -1, 0, 1, true, 1, 1);
  grp.local_name_ids = {0, 1, 2, 3};
  grp.name_offset = 0;
  grp.wide_name_ids = false;
  packed_data.groups = {grp};
  unpacked_data.groups = {grp};

  timeline_.SetTimelineData(std::move(packed_data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid packed_pyramid =
      timeline_.level_mip_pyramids_for_test()[0];

  timeline_.SetTimelineData(std::move(unpacked_data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid unpacked_pyramid =
      timeline_.level_mip_pyramids_for_test()[0];

  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    const Timeline::LevelMipLevel& actual = packed_pyramid.levels[m];
    const Timeline::LevelMipLevel& expected = unpacked_pyramid.levels[m];
    ASSERT_FALSE(actual.tiles.empty()) << "m=" << m;
    ASSERT_EQ(actual.tiles.size(), expected.tiles.size()) << "m=" << m;
    for (size_t t = 0; t < expected.tiles.size(); ++t) {
      EXPECT_NEAR(actual.tiles[t].min_start, expected.tiles[t].min_start, 1e-9)
          << "m=" << m << " tile=" << t;
      EXPECT_NEAR(actual.tiles[t].max_end, expected.tiles[t].max_end, 1e-9)
          << "m=" << m << " tile=" << t;
      EXPECT_NEAR(actual.tiles[t].total_occupied_dur,
                  expected.tiles[t].total_occupied_dur, 1e-4f)
          << "m=" << m << " tile=" << t;
      EXPECT_EQ(actual.tiles[t].dominant_event_index,
                expected.tiles[t].dominant_event_index)
          << "m=" << m << " tile=" << t;
      EXPECT_EQ(actual.tiles[t].count, expected.tiles[t].count)
          << "m=" << m << " tile=" << t;
      EXPECT_EQ(actual.tiles[t].blended_color, expected.tiles[t].blended_color)
          << "m=" << m << " tile=" << t;
    }
  }
}

TEST_F(MockTimelineImGuiFixture,
       ProcessUtilizationPyramidBuildsLazilyOnceAcrossProcessLevels) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "ProcOp"};
  data.level_offsets = {0, 300, 600};
  for (int lvl = 0; lvl < 2; ++lvl) {
    for (int i = 0; i < 300; ++i) {
      const int idx = static_cast<int>(data.entry_start_times.size());
      data.entry_levels.push_back(static_cast<uint16_t>(lvl));
      data.entry_start_times.push_back(i * 10.0 + lvl * 5.0);
      data.entry_total_times.push_back(5.0);
      data.entry_name_indices.push_back(1);
      data.level_event_indices.push_back(idx);
    }
  }
  AttachCollapsedProcessGroups(data, "Device 0", /*num_levels=*/2);

  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0}, /*animate=*/false);

  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2u);
  EXPECT_TRUE(pyramids[0].has_pyramid);
  EXPECT_TRUE(pyramids[1].has_pyramid);
  // Process utilization pyramids must be deferred until first draw/query.
  EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());

  std::vector<Pixel> bins;
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  EXPECT_THAT(timeline_.process_utilization_pyramid_level_ranges_for_test(),
              ElementsAre(Pair(0, 2)));
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  const Timeline::ProcessUtilizationPyramid& built_pyr =
      timeline_.process_utilization_pyramids_for_test()[0];
  EXPECT_EQ(built_pyr.group_index, 0);
  EXPECT_NEAR(SumOccupiedBinsUs(built_pyr.levels[0].occupied_us_bins), 3000.0,
              1e-2);
  EXPECT_GT(SumOccupiedBinsUs(bins), 0.0);

  SimulateFrame();
  ImGui::Render();
  EXPECT_NE(ImGui::GetDrawData(), nullptr);
}

TEST_F(MockTimelineImGuiFixture,
       ProcessUtilizationPyramid4To1DownsamplingMatchesBruteForceOracle) {
  constexpr std::array<int, 3> kBinCounts = {2048, 512, 128};

  // 1 & 2. Dyadic and non-dyadic timestamps/durations (including multi-bin
  // spanning events and an interior long event): dyadic m = 0 is bit-identical
  // to the brute-force overlap computation, non-dyadic m = 0 matches within
  // <= 2 float ULPs, and m = 1, 2 match within <= 8 float ULPs.
  for (const OracleDataKind kind :
       {OracleDataKind::kDyadic, OracleDataKind::kNonDyadic}) {
    const bool dyadic = (kind == OracleDataKind::kDyadic);
    const absl::string_view label = dyadic ? "dyadic" : "non-dyadic";
    timeline_.SetTimelineData(MakeTwoLevelOracleData(kind));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    timeline_.ensure_level_mip_pyramid_for_test(1);
    timeline_.ensure_process_utilization_pyramids_for_test();

    const std::vector<Timeline::ProcessUtilizationPyramid>& pyramids =
        timeline_.process_utilization_pyramids_for_test();
    ASSERT_EQ(pyramids.size(), 1u) << label;
    const Timeline::ProcessUtilizationPyramid& actual = pyramids[0];
    const FlameChartTimelineData& timeline_data = timeline_.timeline_data();
    Microseconds min_ts = std::numeric_limits<Microseconds>::max();
    Microseconds max_ts = std::numeric_limits<Microseconds>::lowest();
    for (size_t i = 0; i < timeline_data.entry_start_times.size(); ++i) {
      min_ts = std::min(min_ts, timeline_data.entry_start_times[i]);
      max_ts = std::max(max_ts, timeline_data.entry_start_times[i] +
                                    timeline_data.entry_total_times[i]);
    }
    const Microseconds span = max_ts - min_ts;

    for (int m = 0; m < 3; ++m) {
      const int num_bins = kBinCounts[m];
      const double bin_width = span / static_cast<double>(num_bins);
      const std::vector<float> expected_bins =
          ComputeReferenceProcessUtilizationBins(
              timeline_data, /*num_levels=*/2, min_ts, span, num_bins);
      ASSERT_EQ(actual.levels[m].occupied_us_bins.size(),
                static_cast<size_t>(num_bins))
          << label;
      EXPECT_DOUBLE_EQ(actual.levels[m].min_ts, min_ts) << label;
      EXPECT_DOUBLE_EQ(actual.levels[m].bin_width_us, bin_width) << label;
      const float ulp_mult = (m == 0) ? 2.0f : 8.0f;
      for (int b = 0; b < num_bins; ++b) {
        if (dyadic && m == 0) {
          EXPECT_EQ(actual.levels[m].occupied_us_bins[b], expected_bins[b])
              << label << " m=" << m << " b=" << b;
        } else {
          const float tol = ulp_mult * std::numeric_limits<float>::epsilon() *
                            std::max(1.0f, expected_bins[b]);
          EXPECT_NEAR(actual.levels[m].occupied_us_bins[b], expected_bins[b],
                      tol)
              << label << " m=" << m << " b=" << b;
        }
      }
    }
  }

  // 3. When every event fits inside its finest m=0 bin and durations are exact
  // dyadic floats, m=0-then-4:1 downsampling is bit-identical to the old
  // per-level overlap computation across all 3 levels (m = 0, 1, 2).
  timeline_.SetTimelineData(MakeSingleLevelRunsData(
      "Device 0", {{.count = 255, .step_us = 8.0, .duration_us = 0.5},
                   {.count = 1, .start_us = 2047.5, .duration_us = 0.5}}));
  timeline_.ensure_process_utilization_pyramids_for_test();
  const std::vector<Timeline::ProcessUtilizationPyramid>& exact_pyramids =
      timeline_.process_utilization_pyramids_for_test();
  ASSERT_EQ(exact_pyramids.size(), 1u);
  const FlameChartTimelineData& exact_data_view = timeline_.timeline_data();
  constexpr Microseconds kExactMinTs = 0.0;
  constexpr Microseconds kExactSpan = 256.0 * 8.0;
  for (int m = 0; m < 3; ++m) {
    const int num_bins = kBinCounts[m];
    const std::vector<float> expected_bins =
        ComputeReferenceProcessUtilizationBins(exact_data_view,
                                               /*num_levels=*/1, kExactMinTs,
                                               kExactSpan, num_bins);
    for (int b = 0; b < num_bins; ++b) {
      EXPECT_EQ(exact_pyramids[0].levels[m].occupied_us_bins[b],
                expected_bins[b])
          << "exact m=" << m << " b=" << b;
    }
  }
}

TEST_F(RealTimelineImGuiFixture,
       SubpixelEventsSeparatedByIdleGapDoNotGallopOrBridge) {
  // Verify idle-gap separation across indexed coalescing, contiguous galloping,
  // and zoomed-in non-subpixel views (~16.5 px/us): each pair must emit 2
  // separate dynamic instances and never bridge across the gap.
  struct Case {
    absl::string_view label;
    SingleLevelSpec spec;
    TimeRange range;
  };
  const std::vector<Case> cases = {
      {.label = "indexed_idle_gap",
       .spec = {.thread_name = "TestThread",
                .interned_pool = {"", "SubpixelOp"},
                .name_indices = {1u, 1u},
                .starts = {100.0, 1100.0},
                .durs = {0.05, 0.05},
                .level_event_indices = {0, 1}},
       .range = {0.0, 1920.0}},
      {.label = "contiguous_gallop_gap",
       .spec = {.thread_name = "GallopGapThread",
                .sorted = true,
                .populate_stats = true,
                .non_overlapping = true,
                .interned_pool = {"", "SubpixelOp"},
                .name_indices = {1u, 1u},
                .starts = {100.0, 1100.0},
                .durs = {0.05, 0.05}},
       .range = {0.0, 1920.0}},
      {.label = "zoomed_non_subpixel",
       .spec = {.thread_name = "ZoomedThread",
                .sorted = true,
                .interned_pool = {"", "WideAtZoom"},
                .name_indices = {1u, 1u},
                .starts = {10.0, 11.5},
                .durs = {1.0, 1.0}},
       .range = {0.0, 100.0}},
  };

  for (const Case& c : cases) {
    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_, MakeSingleLevelData(c.spec), c.range);
    ASSERT_EQ(batches.size(), 1u) << c.label;
    EXPECT_TRUE(batches[0].is_dynamic) << c.label;
    EXPECT_EQ(batches[0].instance_count, 2u) << c.label;
  }
}

TEST_F(RealTimelineImGuiFixture, StaticGpuUploadContainsZeroRawEventInstances) {
  constexpr int kTotalEvents = 1000;
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 2,
      .events_per_level = 500,
      .start_step_ps = 10'000'000ULL,
      .dur_ps = 5'000'000ULL,
      .string_pool = {"", "OpA", "OpB"},
      .process_name = "Process 0",
  });
  ASSERT_EQ(data.total_events(), static_cast<size_t>(kTotalEvents));

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));

  for (int lvl = 0; lvl < timeline_.timeline_data().total_levels(); ++lvl) {
    timeline_.ensure_level_mip_pyramid_for_test(lvl);
  }

  // Static GPU uploads strictly contain multi-resolution MIP tiles only; raw
  // event instances are never uploaded statically.
  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2u);
  size_t expected_mip_tiles = 0;
  for (const Timeline::LevelMipPyramid& pyr : pyramids) {
    for (const Timeline::LevelMipLevel& mip : pyr.levels) {
      if (!mip.tiles.empty()) {
        EXPECT_NE(mip.gpu_instance_offset, UINT32_MAX);
        expected_mip_tiles += mip.tiles.size();
      }
    }
  }
  const size_t static_instances =
      timeline_.gpu_flame_instances_count_for_test();
  EXPECT_EQ(static_instances, expected_mip_tiles);
  EXPECT_GT(static_instances, 0u);
  EXPECT_LT(static_instances, static_cast<size_t>(kTotalEvents));

  EXPECT_LE(static_instances * kGpuFlameInstanceBytes, 48 * 1024 * 1024);
}

TEST_F(RealTimelineImGuiFixture,
       RebuildingLevelMipPyramidResetsGpuInstanceOffset) {
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 3000,
      .start_step_ps = 10'000'000ULL,
      .dur_ps = 5'000'000ULL,
      .string_pool = {"", "OpA", "OpB"},
      .process_name = "Process 0",
  });

  LoadTimelineForGpuDraw(timeline_, std::move(data), {0.0, 30000.0},
                         {0.0, 30000.0});
  timeline_.ensure_level_mip_pyramid_for_test(0);

  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 1u);
  EXPECT_NE(pyramids[0].levels[0].gpu_instance_offset, UINT32_MAX);

  // Compaction resets gpu_instance_offset to UINT32_MAX on compacted levels.
  ForceCompactOverview(timeline_);
  EXPECT_EQ(pyramids[0].levels[0].gpu_instance_offset, UINT32_MAX);

  // Next Draw() must flush `gpu_mip_upload_dirty_` and emit a static MIP batch.
  const std::vector<Timeline::GpuFlameBatch>& batches =
      DrawFrameAndGetBatches(timeline_);
  EXPECT_NE(pyramids[0].levels[0].gpu_instance_offset, UINT32_MAX);
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_FALSE(batches[0].is_dynamic);
}

TEST_F(RealTimelineImGuiFixture,
       GetTextForDisplayStackBufferedUtf8AndEllipsis) {
  char buf[64];
  ImGui::NewFrame();

  // 1. Fitting text is returned zero-copy without touching buf.
  constexpr absl::string_view kShortName = "Conv2D";
  std::fill_n(buf, sizeof(buf), '\xAA');
  const absl::string_view fit =
      timeline_.GetTextForDisplay(kShortName, 500.0f, buf, sizeof(buf));
  EXPECT_EQ(fit, kShortName);
  EXPECT_EQ(fit.data(), kShortName.data());
  EXPECT_EQ(buf[0], '\xAA');

  // 2. Long text exceeding available_width is truncated with ellipsis.
  constexpr absl::string_view kLongName =
      "Very_Long_Operation_Name_That_Exceeds_Available_Width";
  std::fill_n(buf, sizeof(buf), '\xAA');
  const absl::string_view truncated =
      timeline_.GetTextForDisplay(kLongName, 60.0f, buf, sizeof(buf));
  EXPECT_THAT(truncated, EndsWith("..."));
  EXPECT_LT(truncated.size(), kLongName.size());
  EXPECT_EQ(buf[truncated.size()], '\0');

  // 3. UTF-8 multi-byte truncation preserves codepoint boundaries.
  constexpr absl::string_view kUtf8Input = "Op_αβγδε_kernel";
  const absl::string_view utf8_truncated =
      timeline_.GetTextForDisplay(kUtf8Input, 65.0f, buf, sizeof(buf));
  ASSERT_THAT(utf8_truncated, EndsWith("..."));
  const size_t prefix_len = utf8_truncated.size() - 3;
  ASSERT_LT(prefix_len, kUtf8Input.size());
  EXPECT_EQ(utf8_truncated.substr(0, prefix_len),
            kUtf8Input.substr(0, prefix_len));
  EXPECT_NE(static_cast<unsigned char>(kUtf8Input[prefix_len]) & 0xC0, 0x80);

  // 4. Empty input and non-positive/NaN/too-narrow widths return "" without
  // writing into buf.
  struct EmptyCase {
    absl::string_view input;
    float width;
  };
  static constexpr EmptyCase kEmptyCases[] = {
      {"", 50.0f},
      {kLongName, 2.0f},
      {kShortName, 0.0f},
      {"\r", 0.0f},
      {kShortName, -5.0f},
      {kShortName, std::numeric_limits<float>::quiet_NaN()},
  };
  for (const EmptyCase& tc : kEmptyCases) {
    SCOPED_TRACE(absl::StrCat("input='", tc.input, "' width=", tc.width));
    std::fill_n(buf, sizeof(buf), '\xAA');
    EXPECT_THAT(
        timeline_.GetTextForDisplay(tc.input, tc.width, buf, sizeof(buf)),
        IsEmpty());
    EXPECT_EQ(buf[0], '\xAA');
  }

  // 5. Small buffer size boundaries: null-terminated, bounded by buf_size, and
  // zero-copy when event_name.size() == buf_size.
  char small_buf[8];
  std::fill_n(small_buf, sizeof(small_buf), '\xAA');
  const absl::string_view small_result = timeline_.GetTextForDisplay(
      kLongName, 60.0f, small_buf, sizeof(small_buf));
  EXPECT_LE(small_result.size(), sizeof(small_buf) - 1);
  EXPECT_THAT(small_result, EndsWith("..."));
  EXPECT_EQ(small_buf[small_result.size()], '\0');

  char five_ascii_buf[5];
  std::fill_n(five_ascii_buf, sizeof(five_ascii_buf), '\xAA');
  EXPECT_EQ(timeline_.GetTextForDisplay(kShortName, 35.0f, five_ascii_buf,
                                        sizeof(five_ascii_buf)),
            "C...");
  EXPECT_EQ(five_ascii_buf[4], '\0');

  char exact_fit_buf[6];
  const absl::string_view exact_fit = timeline_.GetTextForDisplay(
      kShortName, 500.0f, exact_fit_buf, sizeof(exact_fit_buf));
  EXPECT_EQ(exact_fit, kShortName);
  EXPECT_EQ(exact_fit.data(), kShortName.data());

  // 6. Multi-byte UTF-8 small buffer boundary: 8-byte buffer leaves 4 prefix
  // bytes (two 2-byte Greek letters -> "αβ...").
  char utf8_small_buf[8];
  EXPECT_EQ(timeline_.GetTextForDisplay("αβγδεζηθικ", 50.0f, utf8_small_buf,
                                        sizeof(utf8_small_buf)),
            "αβ...");

  // 7. CRLF/newline and exact boundary cases agree with ImGui::CalcTextSize.
  const float ellipsis_w = ImGui::CalcTextSize("...").x;
  const float multi_line_w = ImGui::CalcTextSize("ab\r\ncd").x;
  struct ExactCase {
    absl::string_view input;
    float width;
    absl::string_view expected;
  };
  const ExactCase exact_cases[] = {
      {"ab\r\ncd", multi_line_w, "ab\r\ncd"},
      {"ab\r\ncd", multi_line_w - 1.0f, ""},
      {"abcd\nef", ImGui::CalcTextSize("abcd\nef").x, "abcd\nef"},
      {"abcd\ne\nfghijkl", ImGui::CalcTextSize("abcd").x + ellipsis_w - 4.0f,
       "abc..."},
      {"ABCDEF", ImGui::CalcTextSize("AB").x + ellipsis_w, "AB..."},
      {"\nLongEventName", ellipsis_w, ""},
      {"ABCDE", ImGui::CalcTextSize("ABCDE").x - 0.5f, "A..."},
  };
  for (const ExactCase& tc : exact_cases) {
    SCOPED_TRACE(absl::StrCat("input='", tc.input, "' width=", tc.width));
    EXPECT_EQ(timeline_.GetTextForDisplay(tc.input, tc.width, buf, sizeof(buf)),
              tc.expected);
  }

  // Unbaked glyph advance (< 0.0f inside IndexAdvanceX) falls back cleanly to
  // ImFontBaked::GetCharAdvance instead of producing a negative ellipsis width.
  const std::string expected_long_truncated(
      timeline_.GetTextForDisplay(kLongName, 60.0f, buf, sizeof(buf)));
  ImFontBaked* const baked =
      ImGui::GetFont()->GetFontBaked(ImGui::GetFontSize());
  ASSERT_NE(baked, nullptr);
  ASSERT_GT(baked->IndexAdvanceX.Size, static_cast<int>('.'));
  const float saved_dot_advance =
      baked->IndexAdvanceX.Data[static_cast<unsigned char>('.')];
  baked->IndexAdvanceX.Data[static_cast<unsigned char>('.')] = -1.0f;
  char unbaked_buf[64];
  EXPECT_EQ(timeline_.GetTextForDisplay(kLongName, 60.0f, unbaked_buf,
                                        sizeof(unbaked_buf)),
            expected_long_truncated);
  baked->IndexAdvanceX.Data[static_cast<unsigned char>('.')] =
      saved_dot_advance;

  ImGui::EndFrame();

  // Verify baked lookup remains valid immediately after ImGui::EndFrame()
  // (headless baked == nullptr fallback is covered in
  // GetTextForDisplayHandlesOversizedNameAndSmallBuffer).
  EXPECT_EQ(timeline_.GetTextForDisplay(kShortName, 500.0f, buf, sizeof(buf)),
            kShortName);
}

TEST_F(RealTimelineImGuiFixture,
       DrawCounterTrackBinarySearchAndEnvelopeDecimation) {
  // 1. Binary search includes both left- and right-straddling segments.
  CounterData counter_data;
  for (int i = 0; i < 1000; ++i) {
    counter_data.timestamps.push_back(static_cast<double>(i * 10));
    counter_data.values.push_back(static_cast<double>(i % 50));
  }
  counter_data.min_value = 0.0;
  counter_data.max_value = 50.0;
  timeline_.SetTimelineData(
      MakeCounterTimelineData("Dense Counter", std::move(counter_data)));
  timeline_.SetVisibleRange({4005.0, 4995.0});
  {
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const counter_window =
        FindWindowContaining("TimelineChild_Dense Counter_0");
    ASSERT_NE(counter_window, nullptr);
    const ImDrawList& draw_list = *counter_window->DrawList;
    ASSERT_GE(draw_list.VtxBuffer.Size, 400);
    EXPECT_EQ(draw_list.VtxBuffer.Size % 4, 0);
    EXPECT_NE(draw_list.VtxBuffer[0].col, 0u);
    float min_bar_x = std::numeric_limits<float>::max();
    bool has_right_edge_straddling_bar = false;
    const float track_left = counter_window->Pos.x;
    const float track_right = track_left + counter_window->Size.x;
    for (int i = 0; i + 3 < draw_list.VtxBuffer.Size; i += 4) {
      const auto [q_min_x, q_max_x] = GetQuadXRange(draw_list, i);
      min_bar_x = std::min(min_bar_x, q_min_x);
      if (q_min_x < track_right && q_max_x > track_right) {
        has_right_edge_straddling_bar = true;
      }
    }
    EXPECT_LE(min_bar_x, track_left + 0.5f);
    EXPECT_TRUE(has_right_edge_straddling_bar);
  }

  // 2. Dense sub-pixel samples coalesce while preserving a narrow spike.
  CounterData subpixel_data;
  constexpr double kBaselineVal = 10.0;
  constexpr double kSpikeVal = 90.0;
  for (int i = 0; i < 2000; ++i) {
    subpixel_data.timestamps.push_back(100.0 + i * 0.15);
    subpixel_data.values.push_back((i == 1000 || i == 1001) ? kSpikeVal
                                                            : kBaselineVal);
  }
  subpixel_data.min_value = 0.0;
  subpixel_data.max_value = 100.0;
  timeline_.SetTimelineData(
      MakeCounterTimelineData("Subpixel Counter", std::move(subpixel_data)));
  timeline_.SetVisibleRange({0.0, 1000.0});
  {
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const subpixel_window =
        FindWindowContaining("TimelineChild_Subpixel Counter_0");
    ASSERT_NE(subpixel_window, nullptr);
    const ImDrawList& draw_list = *subpixel_window->DrawList;
    const size_t num_rects = draw_list.VtxBuffer.size() / 4;
    EXPECT_GT(num_rects, 50u);
    EXPECT_LT(num_rects, 800u);

    float min_top_y = std::numeric_limits<float>::max();
    float max_top_y = -std::numeric_limits<float>::max();
    for (size_t r = 0; r < num_rects; ++r) {
      const float top_y = draw_list.VtxBuffer[r * 4].pos.y;
      min_top_y = std::min(min_top_y, top_y);
      max_top_y = std::max(max_top_y, top_y);
    }
    EXPECT_LT(min_top_y, max_top_y);

    int baseline_rects = 0;
    int spike_rects = 0;
    const float mid_y = (min_top_y + max_top_y) * 0.5f;
    for (size_t r = 0; r < num_rects; ++r) {
      if (draw_list.VtxBuffer[r * 4].pos.y > mid_y) {
        ++baseline_rects;
      } else {
        ++spike_rects;
      }
    }
    EXPECT_GT(baseline_rects, 50);
    EXPECT_LE(spike_rects, 5);
  }

  // 3. Isolated sub-pixel segment flushes with at least 1.0px width.
  CounterData isolated_subpixel;
  isolated_subpixel.timestamps = {100.0, 100.1, 200.0};
  isolated_subpixel.values = {80.0, 20.0, 20.0};
  isolated_subpixel.min_value = 0.0;
  isolated_subpixel.max_value = 100.0;
  timeline_.SetTimelineData(MakeCounterTimelineData(
      "Isolated Subpixel Counter", std::move(isolated_subpixel)));
  timeline_.SetVisibleRange({0.0, 1000.0});
  {
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const isolated_win =
        FindWindowContaining("TimelineChild_Isolated Subpixel Counter_0");
    ASSERT_NE(isolated_win, nullptr);
    ASSERT_GE(isolated_win->DrawList->VtxBuffer.Size, 4);
    const auto [iso_min_x, iso_max_x] =
        GetQuadXRange(*isolated_win->DrawList, 0);
    EXPECT_GE(iso_max_x - iso_min_x, 1.0f - 1e-3f);
  }
}

TEST_F(RealTimelineImGuiFixture,
       LazyCoarseStaticMipsSkipOffscreenLevelsAboveThreshold) {
  EXPECT_EQ(Timeline::LevelMipPyramid::kNumMipLevels, 3);
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 360.0f);

  constexpr int kNumLevels = 24;
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = kNumLevels,
      .events_per_level = 1000,
      .start_step_ps = 10'000'000ULL,
      .dur_ps = 8'000'000ULL,
      .string_pool = {"", "kernel_op"},
  });

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({0.0, 10000.0});
  timeline_.SetVisibleRange({0.0, 10000.0});
  timeline_.SetTimelineData(std::move(data));

  const std::vector<Timeline::LevelMipPyramid>& pyramids_after_load =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids_after_load.size(), static_cast<size_t>(kNumLevels));
  for (int lvl = 0; lvl < kNumLevels; ++lvl) {
    EXPECT_FALSE(pyramids_after_load[lvl].has_pyramid) << "level " << lvl;
  }

  const std::vector<Timeline::GpuFlameBatch>& batches =
      DrawFrameAndGetBatches(timeline_);

  const std::vector<Timeline::LevelMipPyramid>& pyramids_after_draw =
      timeline_.level_mip_pyramids_for_test();
  EXPECT_TRUE(pyramids_after_draw[0].has_pyramid);
  EXPECT_FALSE(pyramids_after_draw[kNumLevels - 1].has_pyramid);
  EXPECT_FALSE(batches.empty());
}

TEST(TimelineTest,
     ProcessUtilizationPyramidsUseLevelStatsWithoutBuildingOffscreenMips) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);

  constexpr int kNumLevels = 20;
  constexpr int kEventsPerLevel = 1000;
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = kNumLevels,
      .events_per_level = kEventsPerLevel,
      .start_step_ps = 10'000'000ULL,
      .dur_ps = 5'000'000ULL,
      .populate_level_stats = true,
  });

  LoadTimelineWithRange(timeline, std::move(data), {0.0, 10000.0});
  timeline.ensure_process_utilization_pyramids_for_test();

  ASSERT_EQ(timeline.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline),
              static_cast<double>(kNumLevels * kEventsPerLevel) * 5.0, 10.0);

  for (int lvl = 0; lvl < kNumLevels; ++lvl) {
    EXPECT_FALSE(timeline.level_mip_pyramids_for_test()[lvl].has_pyramid)
        << "level " << lvl;
  }
}

TEST_F(RealTimelineImGuiFixture, ZoomMipCacheCapsMemoryAtEightMiBWithEviction) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 1600.0f);

  // 20 tracks * 131,072 events across [0, 327680.0] us (2.5 us stride, 2.0 us
  // dur). At a 5% window [0, 16384.0] us on ~1650 px (~9.9 us/px), coarse 2048
  // bins (160 us/bin) are too wide while 32,768-bin zoom MIPs (10 us/bin <=
  // 12.4 us) match, allocating 1 MiB per track; 20 tracks would be 20 MiB
  // uncapped, so LRU eviction must cap ZoomMipCache at <= 8 MiB.
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 20,
      .events_per_level = 131072,
      .start_step_ps = 2'500'000ULL,
      .dur_ps = 2'000'000ULL,
      .string_pool = {"", "dense_op"},
      .thread_prefix = "Track ",
  });

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
      timeline_, std::move(data), {0.0, 327680.0}, {0.0, 16384.0});

  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), kMaxZoomMipCacheBytes);
  ASSERT_FALSE(batches.empty());
  EXPECT_THAT(
      batches,
      Each(AllOf(Field(&Timeline::GpuFlameBatch::is_dynamic, true),
                 Field(&Timeline::GpuFlameBatch::instance_count, Le(2000u)))));
}

TEST_F(RealTimelineImGuiFixture,
       RestoreSavedFullOverviewReuploadsFromPyramidsWhenHostInstancesCleared) {
  auto make_data = [](int num_events, double span_us) {
    FlameChartTimelineData data =
        MakeSingleThreadData("Process 1", "Thread 1", /*level_count=*/1,
                             /*thread_expanded=*/true, /*tid=*/1);
    const double step = span_us / static_cast<double>(num_events);
    AppendUniformEvents(data, /*level=*/0, num_events, /*start_us=*/0.0, step,
                        step * 0.8);
    data.level_offsets = {0, static_cast<size_t>(num_events)};
    return data;
  };

  timeline_.set_incremental_fetch_enabled(true);
  LoadTimelineForGpuDraw(timeline_, make_data(8000, 20000.0), {0.0, 20000.0},
                         {0.0, 20000.0});
  timeline_.MarkCurrentDataAsFullOverview();
  const size_t overview_gpu_count =
      timeline_.gpu_flame_instances_count_for_test();
  ASSERT_GT(overview_gpu_count, 0u);

  // Simulate WASM where host gpu_flame_instances_ is swap-cleared after upload.
  timeline_.clear_host_gpu_flame_instances_for_test();
  ASSERT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);

  timeline_.PrepareForFilteredRefetch();
  timeline_.SetVisibleRange({0.0, 1000.0});
  timeline_.SetTimelineData(make_data(100, 1000.0));

  timeline_.SetVisibleRange({0.0, 20000.0});
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), overview_gpu_count);

  const std::vector<Timeline::GpuFlameBatch>& batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_FALSE(batches[0].is_dynamic);
  EXPECT_GT(batches[0].instance_count, 0u);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuSubpixelGallopingPreservesSelectedEvent) {
  // 100 events (< kMinVisibleEventsForMipDraw = 128 so dynamic raw GPU path
  // runs), tightly packed every 0.02 us across [0, 2.0] us while viewing
  // [0, 1000.0] us (~0.6 us/px, subpixel_limit ~0.3 us = 15 events). Event 6
  // lies strictly inside galloping step 4 (k = 3 -> 7).
  constexpr int kNumEvents = 100;
  FlameChartTimelineData data =
      MakeSingleThreadData("Process 1", "Thread 1", /*level_count=*/1,
                           /*thread_expanded=*/true, /*tid=*/1);
  data.all_levels_start_sorted = true;
  AppendUniformEvents(data, /*level=*/0, kNumEvents, /*start_us=*/0.0,
                      /*step_us=*/0.02, /*dur_us=*/0.01, "tiny_op");
  data.level_offsets = {0, kNumEvents};
  data.level_stats = {{.min_start_ps = 0ULL,
                       .max_end_ps = 2'000'000ULL,
                       .count = kNumEvents,
                       .non_overlapping = true}};

  LoadAndDrawGpu(timeline_, std::move(data), {0.0, 1000.0});
  const int unselected_vtx = ImGui::GetDrawData()->TotalVtxCount;

  timeline_.RevealEvent(6);
  timeline_.SetVisibleRange({0.0, 1000.0});
  ASSERT_EQ(timeline_.selected_event_index(), 6);

  DrawFrameAndGetBatches(timeline_);
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, unselected_vtx);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipChunkCachePansFiftyTracksWithoutThrashingAndCapsAtEightMiB) {
  ImGui::GetIO().DisplaySize = ImVec2(1000.0f, 1600.0f);

  // 50 visible tracks * 32,768 events across [0, 327680.0] us (10 us stride).
  // Under unchunked full-level zoom MIPs, 50 tracks > 8 MiB caused 100% cyclic
  // Belady eviction on every pan frame. With 1024-bin spatial chunks, all 5
  // pan frames across [0.15, 0.31] fit inside <= 8 MiB with 0 warm misses, and
  // sweeping across the entire trace (> 12 MiB total chunks) enforces the <= 8
  // MiB LRU cap.
  constexpr int kNumTracks = 50;
  FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = kNumTracks,
      .events_per_level = 32768,
      .start_step_ps = 10'000'000ULL,
      .dur_ps = 8'000'000ULL,
      .string_pool = {"", "dense_op"},
      .thread_prefix = "Track ",
  });

  constexpr double kSpanUs = 327680.0;
  constexpr double kZoomSpanUs = kSpanUs * 0.08;
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({0.0, kSpanUs});
  timeline_.SetTimelineData(std::move(data));

  auto pan_five_frames = [&]() {
    for (int f = 0; f < 5; ++f) {
      const double win_start = (0.15 + 0.02 * static_cast<double>(f)) * kSpanUs;
      timeline_.SetVisibleRange({win_start, win_start + kZoomSpanUs});
      DrawFrameAndGetBatches(timeline_);
    }
  };
  pan_five_frames();

  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), kMaxZoomMipCacheBytes);
  EXPECT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(),
            static_cast<size_t>(kNumTracks));
  const size_t misses_after_cold_pan =
      timeline_.zoom_mip_cache_misses_for_test();
  const size_t hits_before_warm_pan = timeline_.zoom_mip_cache_hits_for_test();

  // Re-panning the exact same 5 frames across 50 tracks must achieve 100% cache
  // hits (0 new misses).
  pan_five_frames();
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), misses_after_cold_pan);
  EXPECT_GT(timeline_.zoom_mip_cache_hits_for_test(), hits_before_warm_pan);

  // Sweeping across all disjoint 8% windows (> 12 MiB of total chunk volume)
  // must stay strictly bounded by kMaxZoomMipCacheBytes.
  for (int w = 0; w < 12; ++w) {
    const double win_start = (0.08 * static_cast<double>(w)) * kSpanUs;
    timeline_.SetVisibleRange({win_start, win_start + kZoomSpanUs});
    DrawFrameAndGetBatches(timeline_);
    EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), kMaxZoomMipCacheBytes)
        << "at sweep window " << w;
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipChunkCachePreservesLongParentEventStraddlingAcrossManyChunks) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  FlameChartTimelineData data = MakeSingleThreadZoomTimeline(
      "Thread 1", {"", "root_span", "tail_micro_op"});

  // Event 0 starts in chunk 0 at 10 us and spans all the way to 295,000 us
  // (chunk 28 of 32), followed by 16,000 fine 2-us events in [295001, 327001]
  // us so visible_tiles * 2 < visible_count triggers chunked ZoomMipCache MIP
  // rendering at [290000, 306384] us without scanning empty chunks 1..27.
  data.ReservePacked(16001);
  PushPackedEvent(data, 10ULL * 1'000'000ULL, 294'990ULL * 1'000'000ULL, 0u);
  AppendUniformPackedEvents(data, 16000, 295'001ULL * 1'000'000ULL,
                            2'000'000ULL, 1'500'000ULL, 1u);
  data.level_offsets = {0, data.total_events()};

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
      timeline_, std::move(data), {0.0, 327680.0}, {290000.0, 306384.0});

  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches[0].is_dynamic);
  ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1u);
  // Prove TryDrawZoomMipChunksForLevel rendered ~1,142 MIP tiles rather than
  // falling back to the 5,693 visible raw events.
  EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1500u);
  // First dynamic GPU instance must be the straddling parent from chunk 0
  // starting at ~10 us and ending at ~295,000 us.
  const InstanceSpan first_inst = DynamicInstanceSpan(timeline_, 0);
  EXPECT_NEAR(first_inst.start, 10.0, 1e-2);
  EXPECT_NEAR(first_inst.end, 295000.0, 1.0);
  // Only chunk 0 + visible chunks [28..29] should have been built (<= 4 misses,
  // skipping empty intermediate chunks 1..27).
  EXPECT_LE(timeline_.zoom_mip_cache_misses_for_test(), 4u);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipCachePathologicalSpanningSlicesDoNotThrashOrUseAfterFree) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  for (const bool start_sorted : {false, true}) {
    SCOPED_TRACE(absl::StrCat("start_sorted=", start_sorted));
    FlameChartTimelineData data = MakeSingleThreadZoomTimeline(
        "Spanning Thread", {"", "spanning_op"}, start_sorted);

    // Populate 262,144 overlapping slices spanning to 262,144 us so zooming
    // into the final [260144, 262144] us window selects zoom_tier = 0 (262,144
    // bins = 256 chunks) while every preceding chunk overlaps the viewport.
    constexpr int kNumEvents = 262144;
    data.ReservePacked(kNumEvents);
    for (int i = 0; i < kNumEvents; ++i) {
      PushPackedEvent(data, static_cast<uint64_t>(i) * 1'000'000ULL,
                      static_cast<uint64_t>(kNumEvents - i) * 1'000'000ULL, 0u);
    }
    data.level_offsets = {0, data.total_events()};

    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(data), {0.0, 262144.0}, {260144.0, 262144.0});

    // Per-level chunk cap skips building >16 ZoomMipCache chunks and falls
    // back cleanly to dynamic GPU raw-event emission.
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipCachePinnedEntriesPreventSelfEvictionUnderTightBudget) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  FlameChartTimelineData data =
      MakeSingleThreadZoomTimeline("Pinned Thread", {"", "pinned_op"});

  // Populate 12,000 events over [0, 60000] us where every chunk 0..3 starts a
  // long slice overlapping [30000, 45000] us, so chunk_indices = {0..5} (6 <=
  // kMaxZoomMipChunksPerLevelDraw = 16) enters TryDrawZoomMipChunksForLevel.
  constexpr int kNumEvents = 12000;
  data.ReservePacked(kNumEvents);
  for (int i = 0; i < kNumEvents; ++i) {
    const uint64_t dur_ps =
        (i % 1500 == 0) ? (static_cast<uint64_t>(60000 - i * 5) * 1'000'000ULL)
                        : 2'000'000ULL;
    PushPackedEvent(data, static_cast<uint64_t>(i) * 5'000'000ULL, dur_ps, 0u);
  }
  data.level_offsets = {0, data.total_events()};

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  // 110 KiB fits 3 full 1024-tile non-monotonic chunks (~32 KiB each without
  // dead gpu_instances/text_candidate_indices), forcing chunk 3 to hit the
  // pinned_front_count guard inside GetOrBuildZoomMipChunk without UAF.
  timeline_.set_max_zoom_mip_cache_bytes_for_test(110u * 1024u);
  const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
      timeline_, std::move(data), {0.0, 60000.0}, {30000.0, 45000.0});

  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 4u);
  EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), 110u * 1024u);
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches[0].is_dynamic);
  EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
}

TEST_F(RealTimelineImGuiFixture,
       LazyMipOverviewAboveThresholdBorrowsStaticGpuMipsForSkippedTracks) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Build a 17,332-event overview (> kEagerMipEventThreshold = 16,384) under
  // default production thresholds (50M max_uncompacted_overview_entries_):
  // - Process 1 (TPU:0, expanded): 1,000 events on level 0.
  // - Process 2 (SparseCore:0, collapsed): 16,332 events on level 1.
  constexpr int kTpuEvents = 1000;
  constexpr int kSparseCoreEvents = 16332;
  FlameChartTimelineData overview;
  overview.interned_string_pool = {"", "tc_op", "sc_op"};
  overview.all_levels_start_sorted = true;
  Group proc1 = MakeProcessGroup("host:0 /device:TPU:0", 0, 1,
                                 /*expanded=*/true, 1);
  Group th1 = MakeThreadGroup("XLA Ops", 0, 0, 1, /*expanded=*/true, 1, 10);
  th1.local_name_ids = {1u};
  th1.name_offset = 0;
  proc1.child_indices = {1};
  proc1.has_children = true;

  Group proc2 = MakeProcessGroup("host:0 /device:TPU:0 SparseCore:0", 1, 3,
                                 /*expanded=*/false, 2);
  Group th2 =
      MakeThreadGroup("SparseCore Ops", 2, 1, 3, /*expanded=*/false, 2, 20);
  th2.local_name_ids = {2u};
  th2.name_offset = kTpuEvents;
  proc2.child_indices = {3};
  proc2.has_children = true;
  overview.groups = {proc1, th1, proc2, th2};

  overview.ReservePacked(kTpuEvents + kSparseCoreEvents);
  AppendUniformPackedEvents(overview, kTpuEvents, /*start_ps=*/0ULL,
                            /*step_ps=*/160'000'000ULL,
                            /*dur_ps=*/80'000'000ULL, /*compact_u16_lid=*/0u);
  AppendUniformPackedEvents(overview, kSparseCoreEvents, /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/8'000'000ULL, /*compact_u16_lid=*/0u);
  overview.level_offsets = {
      0, static_cast<size_t>(kTpuEvents),
      static_cast<size_t>(kTpuEvents + kSparseCoreEvents)};

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({0.0, 163320.0});
  timeline_.SetVisibleRange({0.0, 163320.0});
  timeline_.SetTimelineData(std::move(overview));
  timeline_.MarkCurrentDataAsFullOverview();

  // Initial load > 16,384 events stays lazy; drawing the overview builds MIPs
  // only for expanded TPU:0 (level 0), leaving collapsed SparseCore:0 (level 1)
  // unbuilt until stashed.
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[1].has_pyramid);
  ImGui::NewFrame();
  timeline_.Draw();
  ImGui::Render();
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[1].has_pyramid);

  // Zoom into [0, 8000] us where ComputeActiveTracksForFetch includes only
  // expanded TPU:0 and skips collapsed SparseCore:0.
  const absl::flat_hash_set<std::pair<ProcessId, ThreadId>> active_tracks =
      timeline_.ComputeActiveTracksForFetch(/*include_vertical_margin=*/true);
  EXPECT_TRUE(active_tracks.contains({1, 10}));
  EXPECT_FALSE(active_tracks.contains({2, 20}));
  timeline_.SetLoadedActiveTracks(active_tracks);
  timeline_.PrepareForFilteredRefetch();

  FlameChartTimelineData zoomed;
  zoomed.interned_string_pool = {"", "tc_op"};
  zoomed.all_levels_start_sorted = true;
  th1.name_offset = 0;
  th2.name_offset = 50;
  zoomed.groups = {proc1, th1, proc2, th2};
  zoomed.ReservePacked(50);
  AppendUniformPackedEvents(zoomed, 50, /*start_ps=*/0ULL,
                            /*step_ps=*/160'000'000ULL,
                            /*dur_ps=*/80'000'000ULL, /*compact_u16_lid=*/0u);
  zoomed.level_offsets = {0, 50, 50};

  timeline_.SetVisibleRange({0.0, 8000.0});
  timeline_.SetTimelineData(std::move(zoomed));

  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 4u);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[1].has_pyramid);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[1].raw_events_compacted);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[2].has_pyramid);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[3].has_pyramid);
  EXPECT_GE(timeline_.gpu_flame_instances_count_for_test(), 640u);

  // Also verify BuildLevelMipPyramids skips a new track absent from
  // saved_full_overview_, skips saved levels beyond saved_pyramids.size(), and
  // palette refresh recolors borrowed compacted tiles (dom_idx == -1).
  ASSERT_TRUE(color_palette_.SetTraceColor(0, kOrange80).ok());
  DrawFrameAndGetBatches(timeline_);
  timeline_.PrepareForFilteredRefetch();
  FlameChartTimelineData zoomed_extra;
  zoomed_extra.interned_string_pool = {"", "tc_op"};
  zoomed_extra.all_levels_start_sorted = true;
  Group th3 =
      MakeThreadGroup("Unseen Track", 2, 2, 1, /*expanded=*/false, 2, 99);
  th3.local_name_ids = {1u};
  th3.name_offset = 50;
  Group th2_wider = th2;
  th2_wider.level_count = 3;
  proc2.child_indices = {3, 4};
  zoomed_extra.groups = {proc1, th1, proc2, th2_wider, th3};
  zoomed_extra.ReservePacked(50);
  AppendUniformPackedEvents(zoomed_extra, 50, /*start_ps=*/0ULL,
                            /*step_ps=*/160'000'000ULL,
                            /*dur_ps=*/80'000'000ULL, /*compact_u16_lid=*/0u);
  zoomed_extra.level_offsets = {0, 50, 50, 50, 50};
  timeline_.SetTimelineData(std::move(zoomed_extra));
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 4u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[3].has_pyramid);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipCacheDynamicGpuRendersModerateDensityLevelWithoutTwoXThreshold) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Populate 12,000 events spaced every 5 us over [0, 60000] us so that at
  // [0, 15000] us (25% zoom), visible_count = 3,000 and ZoomMipCache selects
  // the 8,192-bin tier (~2,048 visible tiles, satisfying visible_tiles <
  // visible_count while 2 * visible_tiles >= visible_count).
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const std::vector<Timeline::GpuFlameBatch>& batches =
      LoadAndDrawGpu(timeline_,
                     MakeStandardZoomTimeline(12000, 5'000'000ULL, 2'000'000ULL,
                                              "moderate_op"),
                     {0.0, 60000.0}, {0.0, 15000.0});

  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches[0].is_dynamic);
  const size_t emitted_instances =
      timeline_.dynamic_raw_flame_instances_count_for_test();
  EXPECT_GT(emitted_instances, 1800u);
  EXPECT_LT(emitted_instances, 2300u);
}

TEST_F(
    RealTimelineImGuiFixture,
    NonOverlappingDenseBinRunPreservesExactDurationAndOddIndexDominantEvent) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  FlameChartTimelineData data;
  data.interned_string_pool = {"", "tiny_op", "dominant_kernel"};
  data.all_levels_start_sorted = true;
  data.groups = MakeSingleThreadProcessGroups(
      "Thread 1", /*level_count=*/2, /*wide_name_ids=*/false,
      /*local_name_ids=*/{1u, 2u}, /*name_offset=*/0);

  // Level 0 (201 events: 128 < 201 <= 2048, so states[0] and states[1] are
  // inactive while states[2] is active):
  // - 200 non-overlapping events in bin 0 ([0, 1000) us), with event 2 having
  //   500 us duration and the other 199 events having 1 us duration (total =
  //   699 us).
  // - Event 200 at [2047990, 2048000) us (10 us) in the final bin.
  constexpr int kBin0Events = 200;
  constexpr int kTailEvents = 2000;
  data.ReservePacked((kBin0Events + 1) + (kBin0Events + kTailEvents));
  auto append_bin0_events = [&]() {
    uint64_t cur_start_ps = 0;
    for (int i = 0; i < kBin0Events; ++i) {
      const uint64_t dur_ps = (i == 2) ? 500000000ULL : 1000000ULL;
      data.packed_start_ps_.PushBack(cur_start_ps);
      data.packed_total_ps_.PushBack(dur_ps);
      data.compact_name_u16_.push_back(i == 2 ? 1u : 0u);
      cur_start_ps += dur_ps;
    }
  };
  append_bin0_events();
  data.packed_start_ps_.PushBack(2047990ULL * 1000000ULL);
  data.packed_total_ps_.PushBack(10ULL * 1000000ULL);
  data.compact_name_u16_.push_back(0u);
  const size_t level0_end = data.total_events();

  // Level 1 (2,200 events > 2048, so all MIP levels 0, 1, 2 are active):
  // - 200 non-overlapping events in bin 0 ([0, 1000) us), with event
  //   (level0_end + 2) having 500 us duration (total = 699 us).
  // - 2,000 non-overlapping 1-us events starting at 2,046,000 us.
  append_bin0_events();
  AppendUniformPackedEvents(data, kTailEvents,
                            /*start_ps=*/2046000ULL * 1000000ULL,
                            /*step_ps=*/1000000ULL, /*dur_ps=*/1000000ULL,
                            /*compact_u16_lid=*/0u);
  const size_t level1_end = data.total_events();

  data.level_offsets = {0, level0_end, level1_end};
  data.level_stats.push_back(FlameChartTimelineData::LevelStats{
      .min_start_ps = 0ULL,
      .max_end_ps = 2048000ULL * 1000000ULL,
      .max_dur_ps = 500000000ULL,
      .count = static_cast<uint32_t>(level0_end),
      .non_overlapping = true,
  });
  data.level_stats.push_back(FlameChartTimelineData::LevelStats{
      .min_start_ps = 0ULL,
      .max_end_ps = 2048000ULL * 1000000ULL,
      .max_dur_ps = 500000000ULL,
      .count = static_cast<uint32_t>(level1_end - level0_end),
      .non_overlapping = true,
  });

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({0.0, 2048000.0});
  timeline_.SetVisibleRange({0.0, 2048000.0});
  timeline_.SetTimelineData(std::move(data));

  ImGui::NewFrame();
  timeline_.Draw();
  ImGui::Render();

  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 2u);

  // Verify Level 0 (201 events -> MIP level 2 active with 2 distinct tiles).
  const Timeline::LevelMipPyramid& pyr0 =
      timeline_.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr0.has_pyramid);
  EXPECT_NEAR(pyr0.level_max_duration, 500.0, 1e-3);
  ASSERT_EQ(pyr0.levels[2].tiles.size(), 2u);
  EXPECT_EQ(pyr0.levels[2].tiles[0].dominant_event_index, 2);
  EXPECT_EQ(pyr0.levels[2].tiles[0].count, static_cast<uint32_t>(kBin0Events));
  EXPECT_NEAR(pyr0.levels[2].tiles[0].total_occupied_dur, 699.0f, 1e-2f);
  EXPECT_EQ(pyr0.levels[2].tiles[1].count, 1u);
  EXPECT_NEAR(pyr0.levels[2].tiles[1].total_occupied_dur, 10.0f, 1e-2f);

  // Verify Level 1 (2,200 events -> MIP level 0 active with exact dominant
  // event and exact occupied duration).
  const Timeline::LevelMipPyramid& pyr1 =
      timeline_.level_mip_pyramids_for_test()[1];
  ASSERT_TRUE(pyr1.has_pyramid);
  EXPECT_NEAR(pyr1.level_max_duration, 500.0, 1e-3);
  ASSERT_GE(pyr1.levels[0].tiles.size(), 2u);
  const Timeline::LevelMipTile& lvl1_tile0 = pyr1.levels[0].tiles[0];
  EXPECT_EQ(lvl1_tile0.dominant_event_index, static_cast<int>(level0_end + 2));
  EXPECT_EQ(lvl1_tile0.count, static_cast<uint32_t>(kBin0Events));
  EXPECT_NEAR(lvl1_tile0.total_occupied_dur, 699.0f, 1e-2f);

  timeline_.ensure_process_utilization_pyramids_for_test();
  const std::vector<Timeline::ProcessUtilizationPyramid>& proc_pyramids =
      timeline_.process_utilization_pyramids_for_test();
  ASSERT_EQ(proc_pyramids.size(), 1u);
  EXPECT_NEAR(SumOccupiedBinsUs(proc_pyramids[0].levels[0].occupied_us_bins),
              709.0 + 2699.0, 1e-1);
}

TEST_F(RealTimelineImGuiFixture,
       WideNameTrackMipTilesMatchGetEventColorParity) {
  // Construct a packed level-major track whose unique name count exceeds
  // uint16_t (>65,535), matching Group::SwitchToWide() where local_name_ids is
  // cleared and compact_name_u32_ holds global interned string pool IDs
  // directly. Verify exact MIP tile color parity against GetEventColor on both
  // non-overlapping (AccumulateNonOverlappingPageBinRun, including run_len >
  // 64) and overlapping (ResolvePageEventColor) levels.
  constexpr uint32_t kNumUniqueNames = 65600;
  constexpr size_t kEventsPerLevel = 4096;
  constexpr size_t kTotalEvents = kEventsPerLevel * 2;

  FlameChartTimelineData data;
  data.time_origin_ps = 1'000'000ULL;  // 1.0 us.
  data.all_levels_start_sorted = true;
  data.interned_string_pool.reserve(kNumUniqueNames);
  data.interned_string_pool.push_back("");
  for (uint32_t i = 1; i < kNumUniqueNames; ++i) {
    data.interned_string_pool.push_back(absl::StrCat("wide_kernel_op_", i));
  }

  // Pick a wide global ID (> 65,535) whose palette color differs from pool[0].
  constexpr uint32_t kBaseWideId = 65540;
  const ColorPalette default_palette = ColorPalette::Default();
  const absl::Span<const ImU32> trace_colors = default_palette.GetTraceColors();
  const ImU32 color0 =
      GetColorForId(data.interned_string_pool[0], trace_colors);
  uint32_t wide_id_a = kBaseWideId;
  while (wide_id_a < kNumUniqueNames &&
         GetColorForId(data.interned_string_pool[wide_id_a], trace_colors) ==
             color0) {
    ++wide_id_a;
  }
  ASSERT_LT(wide_id_a, kNumUniqueNames);
  uint32_t wide_id_b = wide_id_a + 1;
  while (
      wide_id_b < kNumUniqueNames &&
      (GetColorForId(data.interned_string_pool[wide_id_b], trace_colors) ==
           color0 ||
       GetColorForId(data.interned_string_pool[wide_id_b], trace_colors) ==
           GetColorForId(data.interned_string_pool[wide_id_a], trace_colors))) {
    ++wide_id_b;
  }
  ASSERT_LT(wide_id_b, kNumUniqueNames);

  data.groups = MakeSingleThreadProcessGroups(
      "WideNameThread", /*level_count=*/2, /*wide_name_ids=*/true,
      /*local_name_ids=*/{}, /*name_offset=*/0);
  data.level_offsets = {0, kEventsPerLevel, kTotalEvents};
  data.ReservePacked(kTotalEvents);
  data.compact_name_u32_.reserve(kTotalEvents);

  // Level 0: strictly non-overlapping packed events; first half uses wide_id_a
  // and second half uses wide_id_b so every coarse bin is color-uniform and
  // exercises the run_len > 64 stride path in
  // AccumulateNonOverlappingPageBinRun (WASM SIMD128 execution is verified in
  // timeline_mip_simd_wasm_test.cc). Use exact integer microsecond durations
  // (powers of 2) so weighted RGB averages have zero IEEE-754 truncation error.
  for (size_t i = 0; i < kEventsPerLevel; ++i) {
    data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 16'000'000ULL);
    data.packed_total_ps_.PushBack(8'000'000ULL);
    const uint32_t gid = (i < kEventsPerLevel / 2) ? wide_id_a : wide_id_b;
    data.compact_name_u32_.push_back(gid);
  }
  // Level 1: overlapping packed events exercising ResolvePageEventColor on
  // name_u32_ptr without AccumulateNonOverlappingPageBinRun.
  for (size_t i = 0; i < kEventsPerLevel; ++i) {
    data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 16'000'000ULL);
    data.packed_total_ps_.PushBack(24'000'000ULL);
    const uint32_t gid = (i < kEventsPerLevel / 2) ? wide_id_b : wide_id_a;
    data.compact_name_u32_.push_back(gid);
  }
  data.level_stats = {
      FlameChartTimelineData::LevelStats{
          .min_start_ps = data.time_origin_ps,
          .max_end_ps = data.time_origin_ps +
                        (kEventsPerLevel - 1) * 16'000'000ULL + 8'000'000ULL,
          .count = static_cast<uint32_t>(kEventsPerLevel),
          .non_overlapping = true},
      FlameChartTimelineData::LevelStats{
          .min_start_ps = data.time_origin_ps,
          .max_end_ps = data.time_origin_ps +
                        (kEventsPerLevel - 1) * 16'000'000ULL + 24'000'000ULL,
          .count = static_cast<uint32_t>(kEventsPerLevel),
          .non_overlapping = false},
  };

  constexpr double kEndUs = 1.0 + static_cast<double>(kEventsPerLevel) * 16.0;
  timeline_.set_data_time_range({1.0, kEndUs});
  timeline_.SetVisibleRange({1.0, kEndUs}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  timeline_.ensure_level_mip_pyramid_for_test(1);

  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2u);
  for (int lvl = 0; lvl < 2; ++lvl) {
    ASSERT_TRUE(pyramids[lvl].has_pyramid) << "level " << lvl;
    for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
      const std::vector<Timeline::LevelMipTile>& tiles =
          pyramids[lvl].levels[m].tiles;
      ASSERT_FALSE(tiles.empty()) << "level " << lvl << " mip " << m;
      // Check tiles strictly inside the first quarter and last quarter (uniform
      // wide_id_a / wide_id_b regions) for exact bit-for-bit color parity.
      for (const size_t ti : {size_t{0}, tiles.size() / 4, tiles.size() - 1}) {
        const Timeline::LevelMipTile& tile = tiles[ti];
        ASSERT_GE(tile.dominant_event_index, 0);
        const ImU32 expected =
            timeline_.get_event_color_for_test(tile.dominant_event_index);
        EXPECT_NE(expected, color0);
        EXPECT_EQ(tile.blended_color, expected)
            << "level=" << lvl << " mip=" << m << " tile=" << ti;
      }
    }
  }

  // Also exercise ZoomMip chunk building on the wide-name track and verify
  // emitted GPU flame instances carry the exact wide-name colors.
  const FlameChartTimelineData& loaded_data = timeline_.timeline_data();
  const ImU32 expected_wide_a =
      GetColorForId(loaded_data.interned_string_pool[wide_id_a], trace_colors);
  const ImU32 expected_wide_b =
      GetColorForId(loaded_data.interned_string_pool[wide_id_b], trace_colors);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetVisibleRange({1.0, kEndUs * 0.25}, /*animate=*/false);
  const std::vector<Timeline::GpuFlameBatch>& wide_batches_q1 =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(wide_batches_q1.size(), 2u);
  EXPECT_TRUE(wide_batches_q1[0].is_dynamic);
  EXPECT_TRUE(wide_batches_q1[1].is_dynamic);
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  // Level 1 is drawn second so dynamic_raw_scratch_ holds Level 1's first
  // quarter (uniform wide_id_b).
  EXPECT_EQ(timeline_.dynamic_raw_flame_instance_color_for_test(0),
            expected_wide_b);
  EXPECT_NE(timeline_.dynamic_raw_flame_instance_color_for_test(0), color0);

  // Also verify Level 1's last quarter emits uniform wide_id_a instances.
  timeline_.SetVisibleRange({kEndUs * 0.75, kEndUs}, /*animate=*/false);
  const std::vector<Timeline::GpuFlameBatch>& wide_batches_q4 =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(wide_batches_q4.size(), 2u);
  ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  EXPECT_EQ(timeline_.dynamic_raw_flame_instance_color_for_test(0),
            expected_wide_a);
  EXPECT_NE(timeline_.dynamic_raw_flame_instance_color_for_test(0), color0);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuEventsDoNotSkipWideEventOnOverlappingLevel) {
  // Overlapping level: k=0 and k=1 subpixel, k=2 wide event, k=3 subpixel in
  // the same pixel column. Galloping (step 1->2: 0->1->3) must be disabled so
  // k=2 is never leaped over.
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "OverlapThread",
                     .sorted = true,
                     .populate_stats = true,
                     .non_overlapping = false,
                     .interned_pool = {"Sub", "Wide"},
                     .name_indices = {0, 0, 1, 0},
                     .starts = {100.0, 100.001, 100.002, 100.003},
                     .durs = {0.0005, 0.0005, 50.0, 0.0005},
                 }),
                 {0.0, 1000.0});

  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 3u);
  const InstanceSpan coalesced = DynamicInstanceSpan(timeline_, 0);
  EXPECT_NEAR(coalesced.start, 100.0, 1e-4);
  EXPECT_NEAR(coalesced.end, 100.0015, 1e-4);
  bool found_wide = false;
  for (size_t i = 0; i < timeline_.dynamic_raw_flame_instances_count_for_test();
       ++i) {
    const InstanceSpan span = DynamicInstanceSpan(timeline_, i);
    if (span.end - span.start >= 49.0) {
      found_wide = true;
      break;
    }
  }
  EXPECT_TRUE(found_wide);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuEventsDoNotSkipSelectedEventOnNonContiguousLevel) {
  // Non-contiguous level where event indices in events_by_level are not
  // monotonic: selected event (index 0) sits between subpixel neighbors
  // (indices 2 and 3). Galloping must not skip index 0.
  LoadTimelineForGpuDraw(timeline_,
                         MakeSingleLevelData({
                             .thread_name = "NonContigThread",
                             .sorted = true,
                             .populate_stats = true,
                             .non_overlapping = true,
                             .interned_pool = {"Sel", "Sub"},
                             .name_indices = {0, 1, 1, 1},
                             .starts = {100.002, 100.0, 100.001, 100.003},
                             .durs = {0.0005, 0.0005, 0.0005, 0.0005},
                             .level_event_indices = {1, 2, 0, 3},
                         }),
                         {0.0, 1000.0}, {0.0, 1000.0});
  timeline_.set_selected_event_index_for_test(0);

  DrawFrameAndGetBatches(timeline_);
  EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), Contains(0));
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuEventsDoNotSwallowInstantEventIntoSubpixelCoalesce) {
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "InstantThread",
                     .sorted = true,
                     .populate_stats = true,
                     .non_overlapping = true,
                     .interned_pool = {"Sub", "Instant"},
                     .name_indices = {0, 1, 0},
                     .starts = {100.0, 100.002, 100.004},
                     .durs = {0.0005, 0.0, 0.0005},
                 }),
                 {0.0, 1000.0});
  EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), Contains(1));
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuGallopingPreservesInstantAndNanEventsInsideStride) {
  // Four contiguous non-overlapping events in one subpixel column: k=0,1,3 are
  // subpixel, while k=2 is an instant (dur=0) or NaN-duration event sitting
  // inside stride-2 (k=1 -> k+2=3). Galloping must be disabled on levels with
  // non-positive/NaN durations so k=2 is never skipped.
  const std::array<double, 2> kTestDurations = {
      0.0, std::numeric_limits<double>::quiet_NaN()};
  for (const double target_dur : kTestDurations) {
    LoadAndDrawGpu(timeline_,
                   MakeSingleLevelData({
                       .thread_name = "StrideInstantThread",
                       .sorted = true,
                       .populate_stats = true,
                       .non_overlapping = true,
                       .interned_pool = {"Sub", "Instant"},
                       .name_indices = {0, 0, 1, 0},
                       .starts = {100.000, 100.001, 100.002, 100.003},
                       .durs = {0.0005, 0.0005, target_dur, 0.0005},
                   }),
                   {0.0, 1000.0});
    EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), Contains(2))
        << "target_dur=" << target_dur;
    EXPECT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u)
        << "target_dur=" << target_dur;
  }
}

TEST_F(RealTimelineImGuiFixture,
       DrawEventNameHonorsAllowVtxOffsetPast16BitLimit) {
  ImGui::NewFrame();
  ImGui::SetNextWindowPos(ImVec2(0, 0));
  ImGui::SetNextWindowSize(ImVec2(800, 600));
  ImGui::Begin("VtxOffsetTestWindow");
  ImDrawList* draw_list = ImGui::GetWindowDrawList();
  ASSERT_NE(draw_list, nullptr);

  const EventRect rect{
      .left = 20.0f, .top = 120.0f, .right = 320.0f, .bottom = 140.0f};
  const ImDrawListFlags saved_flags = draw_list->Flags;

  // Without ImDrawListFlags_AllowVtxOffset, text hitting the exact 65536
  // vertex boundary (65520 + 4 chars * 4 vertices == 65536) is skipped, while
  // text staying strictly below the boundary (65520 + 3 * 4 == 65532) renders.
  draw_list->Flags &= ~ImDrawListFlags_AllowVtxOffset;
  draw_list->CmdBuffer.resize(0);
  draw_list->VtxBuffer.resize(0);
  draw_list->IdxBuffer.resize(0);
  draw_list->_VtxCurrentIdx = 0;
  draw_list->_VtxWritePtr = nullptr;
  draw_list->_IdxWritePtr = nullptr;
  draw_list->AddDrawCmd();
  while (draw_list->_VtxCurrentIdx < 65520u) {
    draw_list->AddRectFilled(ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                             IM_COL32(10, 20, 30, 255));
  }
  ASSERT_EQ(draw_list->_VtxCurrentIdx, 65520u);
  const int vtx_before_blocked = draw_list->VtxBuffer.Size;
  timeline_.draw_event_name_for_test("ABCD", rect, draw_list,
                                     IM_COL32(255, 255, 255, 255));
  EXPECT_EQ(draw_list->VtxBuffer.Size, vtx_before_blocked);

  timeline_.draw_event_name_for_test("ABC", rect, draw_list,
                                     IM_COL32(255, 255, 255, 255));
  EXPECT_EQ(draw_list->VtxBuffer.Size, vtx_before_blocked + 12);
  EXPECT_EQ(draw_list->_VtxCurrentIdx, 65532u);

  // With ImDrawListFlags_AllowVtxOffset enabled (matching WebGPU backend),
  // DrawEventName renders text and lets ImDrawList split the command cleanly.
  draw_list->Flags |= ImDrawListFlags_AllowVtxOffset;
  const int cmd_before_allowed = draw_list->CmdBuffer.Size;
  const int vtx_before_allowed = draw_list->VtxBuffer.Size;
  timeline_.draw_event_name_for_test("KernelLabelText", rect, draw_list,
                                     IM_COL32(255, 255, 255, 255));
  EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before_allowed);
  EXPECT_GT(draw_list->CmdBuffer.Size, cmd_before_allowed);
  EXPECT_LT(draw_list->_VtxCurrentIdx, 65520u);

  ImGui::End();
  ImGui::Render();
  draw_list->Flags = saved_flags;
}

TEST_F(RealTimelineImGuiFixture,
       MipPyramidPackedRunLenBetween65And127DoesNotDoubleCountDominantRgb) {
  // Put 80 non-overlapping events in bin 0 (65 <= 80 <= 127 => stride == 1):
  // 1 dominant event of duration 100 us (color A) + 79 events of 1 us (color B)
  // followed by sparse events across the remaining span so total events > 256
  // (activating the 256-bin MIP level) and bin 0 contains exactly those 80.
  constexpr size_t kBin0Count = 80;
  constexpr size_t kTailCount = 300;
  constexpr size_t kTotalEvents = kBin0Count + kTailCount;

  FlameChartTimelineData data;
  data.time_origin_ps = 1'000'000ULL;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"DomEventA", "MinorEventB"};
  const absl::Span<const ImU32> trace_colors = color_palette_.GetTraceColors();
  // Ensure two distinct colors with large RGB separation.
  std::string name_b = "MinorEventB";
  const ImU32 color_a = GetColorForId("DomEventA", trace_colors);
  int suffix = 0;
  while (GetColorForId(name_b, trace_colors) == color_a) {
    name_b = absl::StrCat("MinorEventB_", ++suffix);
  }
  data.interned_string_pool[1] = name_b;
  const ImU32 color_b = GetColorForId(name_b, trace_colors);
  ASSERT_NE(color_a, color_b);

  data.groups = MakeSingleThreadProcessGroups(
      "RunLen80Thread", /*level_count=*/1, /*wide_name_ids=*/false,
      /*local_name_ids=*/{0, 1}, /*name_offset=*/0);
  data.level_offsets = {0, kTotalEvents};
  data.ReservePacked(kTotalEvents);
  data.compact_name_u16_.reserve(kTotalEvents);

  // Total span will be [1.0 us, 1'024'001.0 us] => 256-bin width is 4000 us.
  // Place all 80 bin-0 events within [0, 300 us] so every one falls strictly
  // inside bin 0 (and well before safe_bin_end_rel_ps).
  // Event 0: dominant 100 us, color A.
  data.packed_start_ps_.PushBack(0ULL);
  data.packed_total_ps_.PushBack(100'000'000ULL);
  data.compact_name_u16_.push_back(0);
  // Events 1..79: 79 minor events of 1 us each, color B.
  AppendUniformPackedEvents(data, static_cast<int>(kBin0Count - 1),
                            /*start_ps=*/101'000'000ULL,
                            /*step_ps=*/2'000'000ULL, /*dur_ps=*/1'000'000ULL,
                            /*compact_u16_lid=*/1u);
  // Tail events spread across bins 1..255 up to 1'024'000 us.
  AppendUniformPackedEvents(data, static_cast<int>(kTailCount),
                            /*start_ps=*/8'000'000'000ULL,
                            /*step_ps=*/3'380'000'000ULL,
                            /*dur_ps=*/1'000'000ULL, /*compact_u16_lid=*/1u);
  data.level_stats = {FlameChartTimelineData::LevelStats{
      .min_start_ps = data.time_origin_ps,
      .max_end_ps = data.time_origin_ps + 8'000'000'000ULL +
                    (kTailCount - 1) * 3'380'000'000ULL + 1'000'000ULL,
      .count = static_cast<uint32_t>(kTotalEvents),
      .non_overlapping = true}};

  timeline_.set_data_time_range({1.0, 1'030'000.0});
  timeline_.SetVisibleRange({1.0, 1'030'000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);

  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 1u);
  ASSERT_TRUE(pyramids[0].has_pyramid);
  const std::vector<Timeline::LevelMipTile>& coarse_tiles =
      pyramids[0].levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles;
  ASSERT_FALSE(coarse_tiles.empty());
  const Timeline::LevelMipTile& bin0_tile = coarse_tiles[0];
  ASSERT_EQ(bin0_tile.count, kBin0Count);
  EXPECT_NEAR(bin0_tile.total_occupied_dur, 179.0f, 1e-2f);

  // Expected weighted RGB: weight 100.0 of color_a + weight 79.0 of color_b.
  constexpr double kWeightA = 100.0;
  constexpr double kWeightB = 79.0;
  for (const int shift :
       {IM_COL32_R_SHIFT, IM_COL32_G_SHIFT, IM_COL32_B_SHIFT}) {
    const int expected_channel =
        static_cast<int>((kWeightA * ColorChannel(color_a, shift) +
                          kWeightB * ColorChannel(color_b, shift)) /
                         (kWeightA + kWeightB));
    EXPECT_NEAR(ColorChannel(bin0_tile.blended_color, shift), expected_channel,
                1)
        << "shift=" << shift;
  }
}

TEST_F(RealTimelineImGuiFixture,
       ClampBinIndexAndMipBuilderHandleExtremeTimestampsAndNanSpan) {
  struct ClampCase {
    double raw_bin;
    int num_bins;
    int expected;
  };
  constexpr std::array<ClampCase, 11> kCases = {{
      {std::numeric_limits<double>::quiet_NaN(), 256, 0},
      {-std::numeric_limits<double>::infinity(), 256, 0},
      {std::numeric_limits<double>::infinity(), 256, 255},
      {1e20, 256, 255},
      {-1e20, 256, 0},
      {42.9, 256, 42},
      {0.0, 4, 0},
      {2.9, 4, 2},
      {3.0, 4, 3},
      {1.5, 1, 0},
      {1.5, 0, 0},
  }};
  for (const ClampCase& tc : kCases) {
    EXPECT_EQ(internal::ClampBinIndex(tc.raw_bin, tc.num_bins), tc.expected)
        << "raw_bin=" << tc.raw_bin << " num_bins=" << tc.num_bins;
  }

  // Unsorted level whose endpoints span [0.0, 1.0] while an interior event has
  // timestamp 1e15 us (would overflow 32-bit int before std::clamp).
  constexpr size_t kEvents = 300;
  FlameChartTimelineData data;
  data.all_levels_start_sorted = false;
  data.groups = MakeSingleThreadProcessGroups("ExtremeTsThread",
                                              /*level_count=*/1);
  data.interned_string_pool = {"Op"};
  for (size_t i = 0; i < kEvents; ++i) {
    double s = (i == 100) ? 1e15 : static_cast<double>(i) / kEvents;
    data.entry_start_times.push_back(s);
    data.entry_total_times.push_back(0.001);
    data.entry_levels.push_back(0);
    data.entry_name_indices.push_back(0);
  }
  data.level_offsets = {0, kEvents};

  timeline_.set_data_time_range({0.0, 2.0});
  timeline_.SetVisibleRange({0.0, 2.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_EQ(timeline_.level_mip_pyramids_for_test()[0].SelectMipLevel(0.0), -1);

  // NaN span must cleanly abort MIP building without trapping or building NaN.
  FlameChartTimelineData nan_data;
  nan_data.groups = MakeSingleThreadProcessGroups("ExtremeTsThread",
                                                  /*level_count=*/1);
  nan_data.interned_string_pool = {"NanOp"};
  for (size_t i = 0; i < kEvents; ++i) {
    nan_data.entry_start_times.push_back(
        (i == 0) ? std::numeric_limits<double>::quiet_NaN()
                 : static_cast<double>(i));
    nan_data.entry_total_times.push_back(1.0);
    nan_data.entry_levels.push_back(0);
    nan_data.entry_name_indices.push_back(0);
  }
  nan_data.level_offsets = {0, kEvents};
  timeline_.SetTimelineData(std::move(nan_data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
}

TEST_F(RealTimelineImGuiFixture,
       ResolvePageEventColorFallsBackWhenLocalColorLutEntryIsZero) {
  // Overlapping packed level goes through ResolvePageEventColor on
  // compact_name_u16_. Put an out-of-range gid in local_name_ids so
  // EnsureMipLocalColorLut writes 0 into local_color_lut[0]; MIP tiles must
  // fall back to GetEventColor instead of emitting transparent black (0).
  constexpr size_t kEvents = 300;
  FlameChartTimelineData data;
  data.time_origin_ps = 1'000'000ULL;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"KnownOp"};
  // gid 999 >= interned_string_pool.size() (1) => local_color_lut[0] == 0.
  data.groups = MakeSingleThreadProcessGroups(
      "OobGidThread", /*level_count=*/1, /*wide_name_ids=*/false,
      /*local_name_ids=*/{999}, /*name_offset=*/0);
  data.level_offsets = {0, kEvents};
  data.ReservePacked(kEvents);
  data.compact_name_u16_.reserve(kEvents);
  AppendUniformPackedEvents(data, static_cast<int>(kEvents), /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/20'000'000ULL, /*compact_u16_lid=*/0u);
  data.level_stats = {FlameChartTimelineData::LevelStats{
      .min_start_ps = data.time_origin_ps,
      .max_end_ps =
          data.time_origin_ps + (kEvents - 1) * 10'000'000ULL + 20'000'000ULL,
      .count = static_cast<uint32_t>(kEvents),
      .non_overlapping = false}};

  timeline_.set_data_time_range({1.0, 4000.0});
  timeline_.SetVisibleRange({1.0, 4000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);

  const std::vector<Timeline::LevelMipPyramid>& pyramids =
      timeline_.level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 1u);
  ASSERT_TRUE(pyramids[0].has_pyramid);
  const std::vector<Timeline::LevelMipTile>& tiles =
      pyramids[0].levels[Timeline::LevelMipPyramid::kNumMipLevels - 1].tiles;
  ASSERT_FALSE(tiles.empty());
  const ImU32 expected =
      timeline_.get_event_color_for_test(tiles[0].dominant_event_index);
  EXPECT_NE(expected, 0u);
  EXPECT_EQ(tiles[0].blended_color, expected);

  // Also test wide-name (compact_name_u32_) OOB gid fallback in both
  // overlapping (ResolvePageEventColor) and non-overlapping stride==1
  // (AccumulateNonOverlappingPageBinRun) levels, plus narrow stride==1.
  for (const bool wide : {false, true}) {
    FlameChartTimelineData run_data;
    run_data.time_origin_ps = 1'000'000ULL;
    run_data.all_levels_start_sorted = true;
    run_data.interned_string_pool = {"KnownOp", "AltOp"};
    run_data.groups = MakeSingleThreadProcessGroups(
        "Stride1Thread", /*level_count=*/2, /*wide_name_ids=*/wide,
        wide ? std::vector<uint32_t>{} : std::vector<uint32_t>{999u, 0u, 1u},
        /*name_offset=*/0);
    // Level 0: non-overlapping with small bin-0 run (10 events <= 64 =>
    // stride==1) with ascending durations & mixed/OOB names + tail for 2500
    // events.
    // Level 1: overlapping with OOB wide/narrow gid.
    constexpr size_t kN0 = 2500;
    constexpr size_t kN1 = 300;
    run_data.ReservePacked(kN0 + kN1);
    uint64_t cur_ps = 0;
    for (size_t i = 0; i < kN0; ++i) {
      const uint64_t dur = (i < 10) ? ((i + 1) * 1'000'000ULL) : 10'000'000ULL;
      run_data.packed_start_ps_.PushBack(cur_ps);
      run_data.packed_total_ps_.PushBack(dur);
      if (wide) {
        run_data.compact_name_u32_.push_back(
            (i % 3 == 0) ? 999u : static_cast<uint32_t>(i % 2));
      } else {
        run_data.compact_name_u16_.push_back(static_cast<uint16_t>(i % 3));
      }
      cur_ps += (i < 10) ? (dur + 1'000'000ULL) : 20'000'000ULL;
    }
    for (size_t i = 0; i < kN1; ++i) {
      run_data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                         10'000'000ULL);
      run_data.packed_total_ps_.PushBack(25'000'000ULL);
      if (wide) {
        run_data.compact_name_u32_.push_back(999u);
      } else {
        run_data.compact_name_u16_.push_back(0u);
      }
    }
    run_data.level_offsets = {0, kN0, kN0 + kN1};
    run_data.level_stats = {
        {.min_start_ps = run_data.time_origin_ps,
         .max_end_ps = run_data.time_origin_ps + cur_ps,
         .count = static_cast<uint32_t>(kN0),
         .non_overlapping = true},
        {.min_start_ps = run_data.time_origin_ps,
         .max_end_ps =
             run_data.time_origin_ps + kN1 * 10'000'000ULL + 25'000'000ULL,
         .count = static_cast<uint32_t>(kN1),
         .non_overlapping = false},
    };
    timeline_.SetTimelineData(std::move(run_data));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    timeline_.ensure_level_mip_pyramid_for_test(1);
    ASSERT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
    ASSERT_TRUE(timeline_.level_mip_pyramids_for_test()[1].has_pyramid);
    EXPECT_NE(timeline_.level_mip_pyramids_for_test()[0]
                  .levels[0]
                  .tiles[0]
                  .blended_color,
              0u);
    EXPECT_NE(timeline_.level_mip_pyramids_for_test()[1]
                  .levels[2]
                  .tiles[0]
                  .blended_color,
              0u);
  }
}

TEST_F(RealTimelineImGuiFixture,
       GetTextForDisplayHandlesOversizedNameAndSmallBuffer) {
  constexpr absl::string_view kLongName = "LongFittingOperationName";
  ImGui::NewFrame();
  char tiny_buf[6];
  char micro_buf[4];
  // Oversized fitting name returns a zero-copy view; invalid/too-small buffers
  // return empty; >512-byte names truncate cleanly into a caller buffer.
  EXPECT_EQ(timeline_.GetTextForDisplay(kLongName, 5000.0f, tiny_buf,
                                        sizeof(tiny_buf)),
            kLongName);
  EXPECT_THAT(timeline_.GetTextForDisplay(kLongName, 500.0f, nullptr, 10),
              IsEmpty());
  EXPECT_THAT(timeline_.GetTextForDisplay(kLongName, 500.0f, tiny_buf, 0),
              IsEmpty());
  EXPECT_THAT(timeline_.GetTextForDisplay(kLongName, 30.0f, micro_buf, 3),
              IsEmpty());
  EXPECT_THAT(timeline_.GetTextForDisplay(kLongName, 30.0f, micro_buf, 4),
              IsEmpty());
  std::vector<char> large_buf(604);
  const std::string long_x(600, 'X');
  EXPECT_THAT(timeline_.GetTextForDisplay(long_x, 50.0f, large_buf.data(),
                                          large_buf.size()),
              EndsWith("..."));
  ImGui::EndFrame();

  // Headless (no ImGui context) fallback path including truncation, UTF-8
  // codepoint backup, and buf <= 5 boundaries.
  HeadlessTextTimeline headless_tl(color_palette_);
  char headless_buf[32];
  {
    ScopedNullContext null_ctx;

    const int calls_before_nan = headless_tl.text_size_calls();
    EXPECT_THAT(headless_tl.GetTextForDisplay(
                    "Hi", std::numeric_limits<float>::quiet_NaN(), headless_buf,
                    sizeof(headless_buf)),
                IsEmpty());
    EXPECT_EQ(headless_tl.text_size_calls(), calls_before_nan);

    struct HeadlessCase {
      absl::string_view input;
      float width;
      size_t buf_size;
      absl::string_view expected;
    };
    static constexpr HeadlessCase kHeadlessCases[] = {
        {"Hi", 14.0f, 32, "Hi"},           {kLongName, 5000.0f, 6, kLongName},
        {"\nLongEvent", 6.0f, 32, ""},     {kLongName, 4.0f, 32, ""},
        {"ABCD", 27.0f, 32, "ABC..."},     {kLongName, 70.0f, 3, ""},
        {kLongName, 70.0f, 4, ""},         {"Conv2D", 30.0f, 5, "C..."},
        {"αβγδεζηθικ", 27.0f, 32, "α..."}, {"αβγδεζηθικ", 70.0f, 5, ""},
    };
    for (const HeadlessCase& tc : kHeadlessCases) {
      SCOPED_TRACE(absl::StrCat("input='", tc.input, "' width=", tc.width,
                                " buf=", tc.buf_size));
      std::vector<char> case_buf(tc.buf_size, '\xAA');
      const absl::string_view result = headless_tl.GetTextForDisplay(
          tc.input, tc.width, case_buf.data(), case_buf.size());
      EXPECT_EQ(result, tc.expected);
      if (result.data() == case_buf.data()) {
        EXPECT_LT(result.size(), case_buf.size());
        if (result.size() < case_buf.size()) {
          EXPECT_EQ(case_buf[result.size()], '\0');
        }
      }
    }
    EXPECT_THAT(
        headless_tl.GetTextForDisplay(kLongName, 70.0f, headless_buf, 32),
        EndsWith("..."));
    // Oversized name (>512 bytes) in a sufficiently sized caller buffer
    // preserves room for both the fitting prefix and the trailing ellipsis.
    std::vector<char> large_headless_buf(524);
    const std::string long_a(520, 'A');
    EXPECT_EQ(headless_tl.GetTextForDisplay(long_a, 519 * 7.0f + 6.0f,
                                            large_headless_buf.data(),
                                            large_headless_buf.size()),
              absl::StrCat(std::string(519, 'A'), "..."));
  }

  // Active ImGui context with null Font or non-positive FontSize falls back
  // to GetTextSize without calling ImFont::GetFontBaked.
  ImGuiContext* const ctx = ImGui::GetCurrentContext();
  ASSERT_NE(ctx, nullptr);
  ImFont* const saved_font = ctx->Font;
  const float saved_font_size = ctx->FontSize;
  ctx->Font = nullptr;
  EXPECT_EQ(headless_tl.GetTextForDisplay("Hi", 200.0f, headless_buf, 32),
            "Hi");
  ctx->Font = saved_font;
  ctx->FontSize = 0.0f;
  const int calls_before_zero_font = headless_tl.text_size_calls();
  EXPECT_EQ(headless_tl.GetTextForDisplay("Hi", 200.0f, headless_buf, 32),
            "Hi");
  EXPECT_GT(headless_tl.text_size_calls(), calls_before_zero_font);
  ctx->FontSize = saved_font_size;
}

TEST_F(RealTimelineImGuiFixture, DrawEventNameSkipsNaNAndRendersAtMinWidth) {
  ScopedTestWindow win("NaNWidthTestWindow");
  ImDrawList* const draw_list = win.draw_list();
  ASSERT_NE(draw_list, nullptr);
  const int vtx_before = draw_list->VtxBuffer.Size;
  const EventRect nan_rect{.left = 20.0f,
                           .top = 120.0f,
                           .right = std::numeric_limits<float>::quiet_NaN(),
                           .bottom = 140.0f};
  timeline_.draw_event_name_for_test("KernelLabel", nan_rect, draw_list,
                                     IM_COL32(255, 255, 255, 255));
  EXPECT_EQ(draw_list->VtxBuffer.Size, vtx_before);

  // Exact available_width == kMinTextWidth must draw when a glyph fits.
  ImGui::PushFont(nullptr, 6.0f);
  const EventRect min_width_rect{.left = 20.0f,
                                 .top = 120.0f,
                                 .right = 20.0f + kMinTextWidth,
                                 .bottom = 140.0f};
  timeline_.draw_event_name_for_test("A", min_width_rect, draw_list,
                                     IM_COL32(255, 255, 255, 255));
  EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before);
  ImGui::PopFont();
}

TEST_F(MockTimelineImGuiFixture, DrawEventNameSkipsEmptyDisplayWithoutMeasure) {
  ScopedTestWindow win("EmptyTextNoMeasureWindow");
  ASSERT_NE(win.draw_list(), nullptr);
  EXPECT_CALL(timeline_, GetTextSize(_)).Times(0);
  const EventRect rect{
      .left = 20.0f, .top = 120.0f, .right = 200.0f, .bottom = 140.0f};
  timeline_.draw_event_name_for_test("", rect, win.draw_list(),
                                     IM_COL32(255, 255, 255, 255));
}

TEST_F(RealTimelineImGuiFixture,
       GetTextForDisplayAndDrawEventNameUtf8InfAndNonNulSlices) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  // 3-byte UTF-8 ("日" = E6 97 A5, "本" = E6 9C AC, "語" = E8 AA 9E).
  constexpr absl::string_view kUtf8ThreeByte =
      "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE6\x97\xA5\xE6\x9C\xAC"
      "\xE8\xAA\x9E\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E";
  // 4-byte UTF-8 (emoji U+1F600..U+1F603 repeated).
  constexpr absl::string_view kUtf8FourByte =
      "\xF0\x9F\x98\x80\xF0\x9F\x98\x81\xF0\x9F\x98\x82\xF0\x9F\x98\x83"
      "\xF0\x9F\x98\x80\xF0\x9F\x98\x81\xF0\x9F\x98\x82\xF0\x9F\x98\x83";

  {
    const ImVec2 saved_display_size = ImGui::GetIO().DisplaySize;
    ImGui::GetIO().DisplaySize = ImVec2(8000.0f, 600.0f);
    ScopedTestWindow win("Utf8InfNonNulWindow", ImVec2(0.0f, 0.0f),
                         ImVec2(8000.0f, 400.0f));
    char buf[64];

    // 3-byte UTF-8 small-buffer and width boundaries: buf_size=8 allows 4
    // prefix bytes (one 3-byte codepoint), while buf_size=6 allows 2 (none).
    const float ellipsis_w = ImGui::CalcTextSize("...").x;
    const float three_byte_width =
        ImGui::CalcTextSize("\xE6\x97\xA5\xE6\x9C\xAC").x + ellipsis_w + 1.0f;
    char utf8_3_buf[8];
    const absl::string_view trunc_3 = timeline_.GetTextForDisplay(
        kUtf8ThreeByte, three_byte_width, utf8_3_buf, sizeof(utf8_3_buf));
    EXPECT_EQ(trunc_3, "\xE6\x97\xA5...");
    EXPECT_EQ(utf8_3_buf[trunc_3.size()], '\0');
    const absl::string_view trunc_3_wide = timeline_.GetTextForDisplay(
        kUtf8ThreeByte, three_byte_width, buf, sizeof(buf));
    EXPECT_EQ(trunc_3_wide, "\xE6\x97\xA5\xE6\x9C\xAC...");
    char tiny_3_buf[6];
    EXPECT_THAT(timeline_.GetTextForDisplay(kUtf8ThreeByte, three_byte_width,
                                            tiny_3_buf, sizeof(tiny_3_buf)),
                IsEmpty());

    // 4-byte UTF-8 small-buffer and width boundaries: buf_size=9 allows 5
    // prefix bytes (one 4-byte codepoint), while buf_size=7 allows 3 (none).
    const float four_byte_width =
        ImGui::CalcTextSize("\xF0\x9F\x98\x80\xF0\x9F\x98\x81").x + ellipsis_w +
        1.0f;
    char utf8_4_buf[9];
    const absl::string_view trunc_4 = timeline_.GetTextForDisplay(
        kUtf8FourByte, four_byte_width, utf8_4_buf, sizeof(utf8_4_buf));
    EXPECT_EQ(trunc_4, "\xF0\x9F\x98\x80...");
    EXPECT_EQ(utf8_4_buf[trunc_4.size()], '\0');
    const absl::string_view trunc_4_wide = timeline_.GetTextForDisplay(
        kUtf8FourByte, four_byte_width, buf, sizeof(buf));
    EXPECT_EQ(trunc_4_wide, "\xF0\x9F\x98\x80\xF0\x9F\x98\x81...");
    char tiny_4_buf[7];
    EXPECT_THAT(timeline_.GetTextForDisplay(kUtf8FourByte, four_byte_width,
                                            tiny_4_buf, sizeof(tiny_4_buf)),
                IsEmpty());

    // Malformed and truncated UTF-8 sequences terminate without looping or
    // overflowing buf.
    static constexpr absl::string_view kMalformedInputs[] = {
        "\x80\xBF",     "\xE2\x82",    "\xF0\x9F\x98",
        "\xFF\xFE\xFD", "ABC\xE2\x82", "ABCD\xF0\x9F\x98",
    };
    for (absl::string_view malformed : kMalformedInputs) {
      for (float width : {15.0f, 500.0f}) {
        std::fill_n(buf, sizeof(buf), '\xAA');
        const absl::string_view out =
            timeline_.GetTextForDisplay(malformed, width, buf, sizeof(buf));
        EXPECT_LT(out.size(), sizeof(buf));
        if (out.data() == buf) {
          EXPECT_EQ(buf[out.size()], '\0');
        }
      }
    }

    // +inf available width returns the full input zero-copy without writing to
    // buf regardless of buf_size.
    constexpr absl::string_view kInfName = "InfiniteWidthKernel";
    const absl::string_view inf_view =
        timeline_.GetTextForDisplay(kInfName, kInf, buf, sizeof(buf));
    EXPECT_EQ(inf_view, kInfName);
    EXPECT_EQ(inf_view.data(), kInfName.data());
    char small_inf_buf[6];
    const absl::string_view zero_copy_inf = timeline_.GetTextForDisplay(
        kInfName, kInf, small_inf_buf, sizeof(small_inf_buf));
    EXPECT_EQ(zero_copy_inf, kInfName);
    EXPECT_EQ(zero_copy_inf.data(), kInfName.data());

    // Non-NUL-terminated string_view slice exceeding the 512-byte stack buffer
    // takes the zero-copy path into DrawEventName and renders only the slice
    // without reading trailing bytes.
    constexpr size_t kSliceLen = 520;
    std::string backing(kSliceLen, 'A');
    backing.append("TRAILING_GARBAGE");
    const absl::string_view non_nul_slice(backing.data(), kSliceLen);
    const absl::string_view slice_view =
        timeline_.GetTextForDisplay(non_nul_slice, kInf, buf, sizeof(buf));
    EXPECT_EQ(slice_view.data(), non_nul_slice.data());
    EXPECT_EQ(slice_view.size(), kSliceLen);

    ImDrawList* const draw_list = win.draw_list();
    ASSERT_NE(draw_list, nullptr);
    const int vtx_before = draw_list->VtxBuffer.Size;
    const EventRect wide_rect{
        .left = 10.0f, .top = 120.0f, .right = 5000.0f, .bottom = 140.0f};
    timeline_.draw_event_name_for_test(non_nul_slice, wide_rect, draw_list,
                                       IM_COL32(255, 255, 255, 255));
    EXPECT_EQ(draw_list->VtxBuffer.Size - vtx_before,
              static_cast<int>(kSliceLen * 4));
    ImGui::GetIO().DisplaySize = saved_display_size;
  }

  // Headless fallback path: verify 3-byte/4-byte UTF-8 continuation backup,
  // malformed UTF-8 handling, and +inf available width.
  HeadlessTextTimeline headless_tl(color_palette_);
  ScopedNullContext null_ctx;
  char headless_buf[64];

  // 4 bytes fit width (4*7 + 6 = 34), backing up over continuation byte to 3.
  EXPECT_EQ(headless_tl.GetTextForDisplay(kUtf8ThreeByte, 34.0f, headless_buf,
                                          sizeof(headless_buf)),
            "\xE6\x97\xA5...");
  // 6 bytes fit width (6*7 + 6 = 48), backing up over continuation bytes to 4.
  EXPECT_EQ(headless_tl.GetTextForDisplay(kUtf8FourByte, 48.0f, headless_buf,
                                          sizeof(headless_buf)),
            "\xF0\x9F\x98\x80...");
  // Malformed sequences terminate safely on headless binary-search path.
  EXPECT_THAT(headless_tl.GetTextForDisplay("\x80\x80\x80\x80", 20.0f,
                                            headless_buf, sizeof(headless_buf)),
              IsEmpty());
  EXPECT_EQ(headless_tl.GetTextForDisplay("A\xE2\x82\x80", 20.0f, headless_buf,
                                          sizeof(headless_buf)),
            "A...");
  // +inf available width returns full string on headless path.
  EXPECT_EQ(headless_tl.GetTextForDisplay(kUtf8ThreeByte, kInf, headless_buf,
                                          sizeof(headless_buf)),
            kUtf8ThreeByte);
}

TEST_F(RealTimelineImGuiFixture,
       DrawCounterTrackHandlesOffScreenBoundariesDuplicatesAndNonFinite) {
  // 1. All-off-screen strictly before visible_range (start_idx == end_idx).
  {
    CounterData left_offscreen;
    left_offscreen.timestamps = {10.0, 20.0, 30.0};
    left_offscreen.values = {10.0, 50.0, 20.0};
    left_offscreen.min_value = 0.0;
    left_offscreen.max_value = 100.0;
    timeline_.SetTimelineData(
        MakeCounterTimelineData("OffscreenLeft", std::move(left_offscreen)));
    timeline_.SetVisibleRange({100.0, 200.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining("TimelineChild_OffscreenLeft_0");
    ASSERT_NE(win, nullptr);
    ASSERT_EQ(win->DrawList->VtxBuffer.Size, 4);
    const auto [min_x, max_x] = GetQuadXRange(*win->DrawList, 0);
    EXPECT_LT(max_x, win->Pos.x);
    EXPECT_LT(min_x, win->Pos.x);
  }

  // 2. All-off-screen strictly after visible_range (loop breaks on clip_right).
  {
    CounterData right_offscreen;
    right_offscreen.timestamps = {500.0, 600.0, 700.0};
    right_offscreen.values = {10.0, 50.0, 20.0};
    right_offscreen.min_value = 0.0;
    right_offscreen.max_value = 100.0;
    timeline_.SetTimelineData(
        MakeCounterTimelineData("OffscreenRight", std::move(right_offscreen)));
    timeline_.SetVisibleRange({0.0, 100.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining("TimelineChild_OffscreenRight_0");
    ASSERT_NE(win, nullptr);
    ASSERT_EQ(win->DrawList->VtxBuffer.Size, 4);
    const auto [min_x, max_x] = GetQuadXRange(*win->DrawList, 0);
    const float track_right = win->Pos.x + win->Size.x;
    EXPECT_GT(min_x, track_right);
    EXPECT_GT(max_x, track_right);
  }

  // 3. Exact timestamp boundary hits (vis_start == t[1], vis_end == t[3]).
  {
    CounterData exact_bounds;
    exact_bounds.timestamps = {0.0, 100.0, 200.0, 300.0, 400.0};
    exact_bounds.values = {10.0, 30.0, 70.0, 90.0, 20.0};
    exact_bounds.min_value = 0.0;
    exact_bounds.max_value = 100.0;
    timeline_.SetTimelineData(
        MakeCounterTimelineData("ExactBounds", std::move(exact_bounds)));
    timeline_.SetVisibleRange({100.0, 300.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining("TimelineChild_ExactBounds_0");
    ASSERT_NE(win, nullptr);
    const ImDrawList& draw_list = *win->DrawList;
    ASSERT_GE(draw_list.VtxBuffer.Size, 12);
    float min_bar_x = std::numeric_limits<float>::max();
    float max_bar_x = -std::numeric_limits<float>::max();
    for (int i = 0; i + 3 < draw_list.VtxBuffer.Size; i += 4) {
      const auto [q_min_x, q_max_x] = GetQuadXRange(draw_list, i);
      min_bar_x = std::min(min_bar_x, q_min_x);
      max_bar_x = std::max(max_bar_x, q_max_x);
    }
    EXPECT_LE(min_bar_x, win->Pos.x + 0.5f);
    EXPECT_GE(max_bar_x, win->Pos.x + win->Size.x - 0.5f);
  }

  // 4. Duplicate timestamps coalesce zero-width runs while preserving spikes.
  {
    CounterData dup_ts;
    dup_ts.timestamps = {10.0, 50.0, 50.0, 50.0, 90.0};
    dup_ts.values = {10.0, 20.0, 95.0, 15.0, 30.0};
    dup_ts.min_value = 0.0;
    dup_ts.max_value = 100.0;
    timeline_.SetTimelineData(
        MakeCounterTimelineData("DuplicateTimestamps", std::move(dup_ts)));
    timeline_.SetVisibleRange({0.0, 100.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining("TimelineChild_DuplicateTimestamps_0");
    ASSERT_NE(win, nullptr);
    const ImDrawList& draw_list = *win->DrawList;
    ASSERT_GE(draw_list.VtxBuffer.Size, 12);
    float min_top_y = std::numeric_limits<float>::max();
    float max_top_y = -std::numeric_limits<float>::max();
    for (int i = 0; i + 3 < draw_list.VtxBuffer.Size; i += 4) {
      EXPECT_TRUE(std::isfinite(draw_list.VtxBuffer[i].pos.x));
      EXPECT_TRUE(std::isfinite(draw_list.VtxBuffer[i].pos.y));
      min_top_y = std::min(min_top_y, draw_list.VtxBuffer[i].pos.y);
      max_top_y = std::max(max_top_y, draw_list.VtxBuffer[i].pos.y);
    }
    // The 95.0 spike must sit well above the 10.0 baseline.
    EXPECT_LT(min_top_y, max_top_y - 20.0f);
  }

  // 5. NaN and +/-Inf counter values clamp cleanly to finite baseline bars.
  {
    CounterData non_finite;
    non_finite.timestamps = {10.0, 30.0, 50.0, 70.0, 90.0, 110.0};
    non_finite.values = {
        10.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        90.0,
        std::numeric_limits<double>::quiet_NaN(),
    };
    non_finite.min_value = 0.0;
    non_finite.max_value = 100.0;
    timeline_.SetTimelineData(
        MakeCounterTimelineData("NonFiniteCounter", std::move(non_finite)));
    timeline_.SetVisibleRange({0.0, 120.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining("TimelineChild_NonFiniteCounter_0");
    ASSERT_NE(win, nullptr);
    const ImDrawList& draw_list = *win->DrawList;
    ASSERT_GE(draw_list.VtxBuffer.Size, 20);
    float min_top_y = std::numeric_limits<float>::max();
    float max_top_y = -std::numeric_limits<float>::max();
    for (int i = 0; i < draw_list.VtxBuffer.Size; ++i) {
      EXPECT_TRUE(std::isfinite(draw_list.VtxBuffer[i].pos.x));
      EXPECT_TRUE(std::isfinite(draw_list.VtxBuffer[i].pos.y));
      if (i % 4 == 0) {
        min_top_y = std::min(min_top_y, draw_list.VtxBuffer[i].pos.y);
        max_top_y = std::max(max_top_y, draw_list.VtxBuffer[i].pos.y);
      }
    }
    EXPECT_LT(min_top_y, max_top_y - 20.0f);
  }
}

TEST_F(MockTimelineImGuiFixture,
       DrawEventsForLevelDeduplicatesInstantEventsAndPreservesHighlights) {
  // With pos.x = -5.0f, visible_range = {0.0, 100.0}, px_per_time_unit = 1.0,
  // TimeToScreenX(t) == t - 5.0f. Events are sorted chronologically:
  //   0..1: negative & zero screen X (-0.5 -> col -1, +0.5 -> col 0)
  //   2..3: both unselected in pixel column 10 (x = 10.0, 10.4)
  //   4..5: event 4 selected (or search-matched), event 5 unselected in col 30
  //   6..7: event 6 unselected, event 7 selected (or search-matched) in col 50
  //   8..9: sub-pixel non-instant span pair at x = 65.0, 65.1
  FlameChartTimelineData data = CreateTimelineData(
      {
          {"inst_neg1", 4.5, 0.0, 0, 1, 1, 101},
          {"inst_zero", 5.5, 0.0, 0, 1, 1, 102},
          {"inst_a", 15.0, 0.0, 0, 1, 1, 103},
          {"inst_b", 15.4, 0.0, 0, 1, 1, 104},
          {"inst_sel", 35.0, 0.0, 0, 1, 1, 105},
          {"inst_after_sel", 35.4, 0.0, 0, 1, 1, 106},
          {"inst_before_sel", 55.0, 0.0, 0, 1, 1, 107},
          {"inst_sel_second", 55.4, 0.0, 0, 1, 1, 108},
          {"span_first", 70.0, 0.2, 0, 1, 1, 109},
          {"span_sel_subpx", 70.1, 0.2, 0, 1, 1, 110},
      },
      {MakeThreadGroup("Thread", /*parent_index=*/-1, /*start_level=*/0,
                       /*level_count=*/1, /*expanded=*/true, /*pid=*/1,
                       /*tid=*/1)});
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0});

  const absl::Span<const int> lvl_events =
      timeline_.timeline_data().level_events(0);
  const ImVec2 pos(-5.0f, 50.0f);
  const ImVec2 max(200.0f, 100.0f);

  auto render_level_vertices = [&](const char* win_name, bool disable_aa,
                                   ImVec2 mouse_pos, bool mouse_released) {
    ScopedTestWindow win(win_name, ImVec2(-20.0f, 0.0f),
                         ImVec2(400.0f, 200.0f));
    ImGui::GetIO().MousePos = mouse_pos;
    ImGui::GetIO().MouseReleased[0] = mouse_released;
    ImDrawList* const draw_list = win.draw_list();
    const ImDrawListFlags saved_flags = draw_list->Flags;
    if (disable_aa) {
      draw_list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
    }
    draw_list->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(0, lvl_events, /*px_per_time_unit=*/1.0,
                                     /*level_in_group=*/0, pos, max,
                                     /*event_height=*/16.0f,
                                     /*padding_bottom=*/1.0f);
    std::vector<ImDrawVert> verts(draw_list->VtxBuffer.begin(),
                                  draw_list->VtxBuffer.end());
    draw_list->Flags = saved_flags;
    return verts;
  };
  auto count_tips_at_x = [](const std::vector<ImDrawVert>& verts, float x) {
    return absl::c_count_if(verts, [x](const ImDrawVert& vtx) {
      return vtx.pos.y == 50.0f && vtx.pos.x == x;
    });
  };

  // 1. Selected event 4 blocks unselected event 5 in col 30, and negative/zero
  // columns (-1, 0) both render without sentinel collision.
  timeline_.set_selected_event_index_for_test(4);
  const std::vector<ImDrawVert> sel_verts = render_level_vertices(
      "InstantDedupWindow", /*disable_aa=*/true, ImVec2(30.0f, 54.0f),
      /*mouse_released=*/true);
  EXPECT_EQ(count_tips_at_x(sel_verts, 10.0f), 1);
  EXPECT_EQ(count_tips_at_x(sel_verts, 10.4f), 0);
  EXPECT_EQ(count_tips_at_x(sel_verts, 30.4f), 0);
  EXPECT_GT(count_tips_at_x(sel_verts, -0.5f), 0);
  EXPECT_GT(count_tips_at_x(sel_verts, 0.5f), 0);
  EXPECT_EQ(timeline_.selected_event_index(), 4);

  // 2. Selected instant event 7 still renders after unselected event 6.
  timeline_.set_selected_event_index_for_test(7);
  const std::vector<ImDrawVert> sel_second_verts =
      render_level_vertices("InstantSelectedSecondWindow", /*disable_aa=*/true,
                            ImVec2(-100.0f, -100.0f), /*mouse_released=*/false);
  EXPECT_GT(count_tips_at_x(sel_second_verts, 50.4f), 0);

  // 3. Selected sub-pixel non-instant event 9 is not culled after event 8.
  timeline_.set_selected_event_index_for_test(9);
  const std::vector<ImDrawVert> subpx_verts =
      render_level_vertices("SelectedSubpixelSpanWindow", /*disable_aa=*/false,
                            ImVec2(-100.0f, -100.0f), /*mouse_released=*/false);
  EXPECT_TRUE(absl::c_any_of(subpx_verts, [](const ImDrawVert& vtx) {
    return vtx.col == kSelectedBorderColor && vtx.pos.x >= 64.0f;
  }));

  // 4. Search-matched instant events prevent overpaint in col 30 and still
  // render after unselected events in col 50.
  timeline_.set_selected_event_index_for_test(-1);
  timeline_.SetSearchQuery("inst_sel");
  timeline_.SetSearchResults(CreateSearchResults({
      {"inst_sel", 35.0, 0.0, 0, 1, 1, 105},
      {"inst_sel_second", 55.4, 0.0, 0, 1, 1, 108},
  }));
  const std::vector<ImDrawVert> search_verts = render_level_vertices(
      "InstantSearchDedupWindow", /*disable_aa=*/true, ImVec2(30.0f, 54.0f),
      /*mouse_released=*/true);
  EXPECT_EQ(count_tips_at_x(search_verts, 30.4f), 0);
  EXPECT_GT(count_tips_at_x(search_verts, 50.4f), 0);
  EXPECT_EQ(timeline_.selected_event_index(), 4);
}

TEST_F(RealTimelineImGuiFixture,
       DrawGroupPreviewDrawsAllLevelsForSyncAsyncAndParentTracks) {
  auto make_preview_data = [](absl::string_view name, int event_level,
                              bool is_async, bool has_children) {
    FlameChartTimelineData data;
    data.groups.push_back({.type = Group::Type::kFlame,
                           .name = std::string(name),
                           .start_level = 0,
                           .nesting_level = kThreadNestingLevel,
                           .expanded = false,
                           .level_count = 12,
                           .has_children = has_children,
                           .is_async = is_async});
    data.level_offsets.assign(13, 0);
    for (int lvl = event_level + 1; lvl <= 12; ++lvl) {
      data.level_offsets[lvl] = 1;
    }
    data.level_event_indices = {0};
    data.entry_names = {"deep_event"};
    data.entry_levels = {static_cast<uint16_t>(event_level)};
    data.entry_start_times = {10.0};
    data.entry_total_times = {40.0};
    return data;
  };

  auto preview_vtx_count = [&](FlameChartTimelineData data,
                               absl::string_view group_name) {
    timeline_.SetTimelineData(std::move(data));
    timeline_.SetVisibleRange({0.0, 100.0});
    ScopedTimelineFrame frame(timeline_);
    ImGuiWindow* const win =
        FindWindowContaining(absl::StrCat("TimelineChildPreview_", group_name));
    return (win != nullptr) ? win->DrawList->VtxBuffer.Size : -1;
  };

  EXPECT_GT(preview_vtx_count(make_preview_data("SyncLvl7", 7,
                                                /*is_async=*/false,
                                                /*has_children=*/false),
                              "SyncLvl7"),
            0);
  EXPECT_GT(preview_vtx_count(make_preview_data("SyncLvl8", 8,
                                                /*is_async=*/false,
                                                /*has_children=*/false),
                              "SyncLvl8"),
            0);
  EXPECT_GT(preview_vtx_count(make_preview_data("SyncLvl10", 10,
                                                /*is_async=*/false,
                                                /*has_children=*/false),
                              "SyncLvl10"),
            0);
  EXPECT_GT(preview_vtx_count(make_preview_data("AsyncLvl10", 10,
                                                /*is_async=*/true,
                                                /*has_children=*/false),
                              "AsyncLvl10"),
            0);
  EXPECT_GT(preview_vtx_count(make_preview_data("ParentLvl10", 10,
                                                /*is_async=*/false,
                                                /*has_children=*/true),
                              "ParentLvl10"),
            0);
}

TEST_F(MockTimelineImGuiFixture,
       DrawEventsForLevelSkipsMipPyramidForEmptyOrFilteredSpans) {
  FlameChartTimelineData data;
  data.groups.push_back(MakeThreadGroup("MipThread", /*parent_index=*/-1,
                                        /*start_level=*/0, /*level_count=*/1));
  constexpr int kNumEvents = 300;
  data.level_offsets = {0, kNumEvents};
  for (int i = 0; i < kNumEvents; ++i) {
    data.level_event_indices.push_back(i);
    data.entry_names.push_back(absl::StrCat("ev_", i));
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(static_cast<double>(i * 10));
    data.entry_total_times.push_back(5.0);
    data.entry_self_times.push_back(5.0);
    data.entry_event_ids.push_back(i + 1);
  }
  timeline_.set_max_uncompacted_overview_entries_for_test(64);
  timeline_.set_is_compacted(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0});

  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  const absl::Span<const int> full_events =
      timeline_.timeline_data().level_events(0);
  ASSERT_GE(full_events.size(), 2u);

  const ImVec2 pos(100.0f, 50.0f);
  const ImVec2 max(150.0f, 500.0f);

  {
    ScopedTestWindow win("MipSpanIdentityWindow", ImVec2(0.0f, 0.0f),
                         ImVec2(1000.0f, 500.0f));
    ImDrawList* const draw_list = win.draw_list();
    auto draw_vtx_count = [&](int group_idx, absl::Span<const int> span) {
      draw_list->VtxBuffer.resize(0);
      timeline_.DrawEventsForLevelBase(group_idx, span, 0.05, 0, pos, max,
                                       16.0f, 1.0f);
      return draw_list->VtxBuffer.Size;
    };

    // Empty, subset, front/back-mismatched, and out-of-range spans skip MIP.
    EXPECT_EQ(draw_vtx_count(0, {}), 0);
    EXPECT_EQ(draw_vtx_count(0, std::vector<int>{full_events.front()}), 4);
    EXPECT_EQ(draw_vtx_count(
                  0, std::vector<int>(full_events.size(), full_events.back())),
              4);
    EXPECT_EQ(draw_vtx_count(
                  0, std::vector<int>(full_events.size(), full_events.front())),
              4);
    EXPECT_EQ(draw_vtx_count(-1, std::vector<int>{99999}), 0);

    // Full level span draws MIP tiles, including via GetEntryLevelSafe fallback
    // when group_index is -1.
    EXPECT_GT(draw_vtx_count(0, full_events), 4);
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    const size_t gpu_batches_before =
        timeline_.emitted_gpu_flame_batches_for_test().size();
    timeline_.DrawEventsForLevelBase(-1, full_events, 0.05, 0, pos, max, 16.0f,
                                     1.0f);
    EXPECT_GT(timeline_.emitted_gpu_flame_batches_for_test().size(),
              gpu_batches_before);
    timeline_.set_force_gpu_flame_batch_mode_for_test(false);
  }

  // Empty non-contiguous level 0 with a non-null zero-length span matches via
  // event_indices.empty() without calling front() on an empty span.
  FlameChartTimelineData empty_lvl0_data;
  empty_lvl0_data.groups.push_back(
      MakeThreadGroup("EmptyLvl0Thread", /*parent_index=*/-1, /*start_level=*/0,
                      /*level_count=*/2));
  empty_lvl0_data.level_offsets = {0, 0, 1};
  empty_lvl0_data.level_event_indices = {0};
  empty_lvl0_data.entry_names = {"lvl1_ev"};
  empty_lvl0_data.entry_levels = {1};
  empty_lvl0_data.entry_start_times = {10.0};
  empty_lvl0_data.entry_total_times = {5.0};
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(std::move(empty_lvl0_data));
  ASSERT_FALSE(timeline_.timeline_data().HasContiguousLevelOrder());
  ASSERT_TRUE(timeline_.timeline_data().level_events(0).empty());
  {
    const int dummy_backing = 0;
    const absl::Span<const int> non_null_empty_span(&dummy_backing, 0);
    ScopedTestWindow win("EmptyLvl0NonNullSpanWindow", ImVec2(0.0f, 0.0f),
                         ImVec2(1000.0f, 500.0f));
    win.draw_list()->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(0, non_null_empty_span, 1.0, 0, pos, max,
                                     16.0f, 1.0f);
    EXPECT_EQ(win.draw_list()->VtxBuffer.Size, 0);
  }

  // Contiguous-order timeline with invalid group_index (-1) and empty span
  // leaves is_contiguous false and draws nothing.
  FlameChartTimelineData contiguous_data;
  contiguous_data.groups.push_back(MakeThreadGroup(
      "ContiguousThread", /*parent_index=*/-1, /*start_level=*/0,
      /*level_count=*/1));
  contiguous_data.level_offsets = {0, 2};
  contiguous_data.entry_names = {"e0", "e1"};
  contiguous_data.entry_levels = {0, 0};
  contiguous_data.entry_start_times = {0.0, 10.0};
  contiguous_data.entry_total_times = {5.0, 5.0};
  timeline_.set_is_incremental_loading(false);
  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(std::move(contiguous_data));
  ASSERT_TRUE(timeline_.timeline_data().HasContiguousLevelOrder());
  {
    ScopedTestWindow win("ContiguousInvalidGroupWindow", ImVec2(0.0f, 0.0f),
                         ImVec2(1000.0f, 500.0f));
    win.draw_list()->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(-1, /*event_indices=*/{}, 1.0, 0, pos, max,
                                     16.0f, 1.0f);
    EXPECT_EQ(win.draw_list()->VtxBuffer.Size, 0);

    // Valid group with empty span draws all contiguous events; a non-empty
    // filtered span must draw only the requested subset.
    win.draw_list()->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(0, /*event_indices=*/{}, 1.0, 0, pos, max,
                                     16.0f, 1.0f);
    EXPECT_EQ(win.draw_list()->VtxBuffer.Size, 8);

    win.draw_list()->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(0, std::vector<int>{0}, 1.0, 0, pos, max,
                                     16.0f, 1.0f);
    EXPECT_EQ(win.draw_list()->VtxBuffer.Size, 4);
  }
}

TEST_F(MockTimelineImGuiFixture,
       DrawEventsForLevelSkipsMipWhenInteriorSpanElementsDiffer) {
  constexpr int kNumLevel0Events = 300;
  constexpr int kInteriorEventIdx = kNumLevel0Events;

  FlameChartTimelineData data;
  data.groups.push_back(MakeThreadGroup("MipLevel0Thread", /*parent_index=*/-1,
                                        /*start_level=*/0, /*level_count=*/1));
  data.groups.push_back(MakeThreadGroup("OtherLevel1Thread",
                                        /*parent_index=*/-1, /*start_level=*/1,
                                        /*level_count=*/1));
  data.level_offsets = {0, kNumLevel0Events, kNumLevel0Events + 1};
  for (int i = 0; i < kNumLevel0Events; ++i) {
    data.level_event_indices.push_back(i);
    data.entry_names.push_back(absl::StrCat("ev_", i));
    data.entry_levels.push_back(0);
    data.entry_start_times.push_back(static_cast<double>(i * 10));
    data.entry_total_times.push_back(5.0);
    data.entry_self_times.push_back(5.0);
    data.entry_event_ids.push_back(i + 1);
  }
  // Distinct wide event on level 1 at t=1500.0 (matching index 150's start time
  // so substituting it preserves start-time ordering).
  data.level_event_indices.push_back(kInteriorEventIdx);
  data.entry_names.push_back("interior_replacement");
  data.entry_levels.push_back(1);
  data.entry_start_times.push_back(1500.0);
  data.entry_total_times.push_back(600.0);
  data.entry_self_times.push_back(600.0);
  data.entry_event_ids.push_back(kInteriorEventIdx + 1);

  timeline_.set_is_compacted(false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0});

  const absl::Span<const int> full_events =
      timeline_.timeline_data().level_events(0);
  ASSERT_EQ(full_events.size(), static_cast<size_t>(kNumLevel0Events));

  const std::vector<int> exact_copy(full_events.begin(), full_events.end());
  std::vector<int> modified_span(full_events.begin(), full_events.end());
  modified_span[150] = kInteriorEventIdx;
  ASSERT_EQ(modified_span.size(), full_events.size());
  ASSERT_EQ(modified_span.front(), full_events.front());
  ASSERT_EQ(modified_span.back(), full_events.back());
  ASSERT_NE(modified_span.data(), full_events.data());

  timeline_.set_selected_event_index_for_test(kInteriorEventIdx);
  const ImVec2 pos(100.0f, 50.0f);
  const ImVec2 max(150.0f, 500.0f);
  auto has_selected_border = [](const ImDrawList& draw_list) {
    return absl::c_any_of(draw_list.VtxBuffer, [](const ImDrawVert& vtx) {
      return vtx.col == kSelectedBorderColor;
    });
  };

  ScopedTestWindow win("MipInteriorDiffWindow", ImVec2(0.0f, 0.0f),
                       ImVec2(1000.0f, 500.0f));
  ImDrawList* const draw_list = win.draw_list();

  // Aliasing full_events span reuses the static MIP pyramid (emitting a
  // non-dynamic GPU flame batch) and does not draw level 1's selected event.
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const size_t gpu_batches_before_alias =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, full_events, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  ASSERT_GT(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_alias);
  EXPECT_FALSE(
      timeline_.emitted_gpu_flame_batches_for_test().back().is_dynamic);
  EXPECT_FALSE(has_selected_border(*draw_list));

  // Non-aliasing exact copy skips the static MIP pyramid (O(1) pointer+size
  // check) and falls through to the dynamic GPU path.
  const size_t gpu_batches_before_exact =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, exact_copy, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  ASSERT_GT(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_exact);
  EXPECT_TRUE(timeline_.emitted_gpu_flame_batches_for_test().back().is_dynamic);
  EXPECT_FALSE(has_selected_border(*draw_list));

  // Non-aliasing span sharing (size, front, back) with a differing interior
  // element must NOT reuse the static MIP pyramid; it falls through to the
  // dynamic GPU path and renders the interior event.
  const size_t gpu_batches_before_modified =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, modified_span, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  ASSERT_GT(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_modified);
  EXPECT_TRUE(timeline_.emitted_gpu_flame_batches_for_test().back().is_dynamic);
  EXPECT_TRUE(has_selected_border(*draw_list));
  timeline_.set_force_gpu_flame_batch_mode_for_test(false);

  // CPU path also skips MIP tiles for modified_span and renders the interior
  // event while aliasing full_events reuses MIP tiles.
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, full_events, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  EXPECT_FALSE(has_selected_border(*draw_list));

  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, modified_span, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  EXPECT_TRUE(has_selected_border(*draw_list));
}

TEST_F(RealTimelineImGuiFixture,
       DrawEventTextOnlyUsesPrecomputedPaletteContrastColor) {
  constexpr ImU32 kExpectedTextColor = IM_COL32(12, 34, 56, 255);
  EXPECT_TRUE(
      color_palette_.SetColor(ColorPalette::Key::kOnSurface, kExpectedTextColor)
          .ok());
  EXPECT_TRUE(color_palette_
                  .SetColor(ColorPalette::Key::kInverseOnSurface,
                            IM_COL32(250, 250, 250, 255))
                  .ok());
  EXPECT_TRUE(
      color_palette_.SetTraceColor(0, IM_COL32(255, 255, 255, 255)).ok());

  FlameChartTimelineData data = CreateTimelineData(
      {{"WideLabelEvent", 10.0, 200.0, 0, 1, 1, 101}},
      {MakeThreadGroup("GpuTextThread", /*parent_index=*/-1, /*start_level=*/0,
                       /*level_count=*/1, /*expanded=*/true, /*pid=*/1,
                       /*tid=*/1)});
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 300.0});
  timeline_.SetVisibleRange({0.0, 300.0});

  ScopedTimelineFrame frame(timeline_);
  ImGuiWindow* const win =
      FindWindowContaining("TimelineChild_GpuTextThread_0");
  ASSERT_NE(win, nullptr);
  ASSERT_GT(win->DrawList->VtxBuffer.Size, 0);
  EXPECT_TRUE(absl::c_any_of(
      win->DrawList->VtxBuffer,
      [](const ImDrawVert& vtx) { return vtx.col == kExpectedTextColor; }));
}

TEST_F(RealTimelineImGuiFixture,
       DrawContinuesPastBelowViewportParentDuringAccordionTransition) {
  ImGui::GetIO().DisplaySize = ImVec2(1920, 1080);
  ImGui::GetIO().DeltaTime = 0.05f;
  timeline_.set_animations_enabled(true);

  FlameChartTimelineData data;
  int next_level = 0;
  for (int i = 0; i < 8; ++i) {
    data.groups.push_back(MakeProcessGroup(absl::StrCat("TopProc", i),
                                           next_level, /*level_count=*/1,
                                           /*expanded=*/true, i + 1));
    ++next_level;
  }
  const int target_proc_idx = static_cast<int>(data.groups.size());
  data.groups.push_back(MakeProcessGroup("TargetProc", next_level,
                                         /*level_count=*/1,
                                         /*expanded=*/false, 100));
  data.groups.push_back(MakeThreadGroup("TallChild", target_proc_idx,
                                        next_level, /*level_count=*/12,
                                        /*expanded=*/true, 100, 1));
  next_level += 12;
  data.level_offsets.assign(next_level + 1, 0);
  for (int lvl = next_level - 11; lvl <= next_level; ++lvl) {
    data.level_offsets[lvl] = 1;
  }
  data.level_event_indices = {0};
  data.entry_names = {"ev"};
  data.entry_levels = {static_cast<uint16_t>(next_level - 12)};
  data.entry_start_times = {10.0};
  data.entry_total_times = {50.0};

  timeline_.SetTimelineData(std::move(data));
  timeline_.SetVisibleRange({0.0, 100.0});
  SimulateFrame();

  // Click TargetProc's label chevron area to start an animated expand
  // transition.
  ImGuiWindow* const tracks_win = FindWindowContaining("Tracks");
  ASSERT_NE(tracks_win, nullptr);
  const Group& proc_grp = timeline_.timeline_data().groups[target_proc_idx];
  const ImVec2 click_pos(
      tracks_win->Pos.x + 20.0f,
      tracks_win->Pos.y + timeline_.GetGroupTop(&proc_grp) + 10.0f);
  ImGui::GetIO().AddMousePosEvent(click_pos.x, click_pos.y);
  ImGui::GetIO().AddMouseButtonEvent(0, true);
  SimulateFrame();
  ImGui::GetIO().AddMouseButtonEvent(0, false);
  SimulateFrame();
  ASSERT_TRUE(timeline_.is_layout_transition_active());

  // Shrink viewport height so TargetProc sits strictly below scroll_y +
  // window_height while TallChild's tucked top sits above it; Draw() must
  // continue past TargetProc to draw TallChild.
  const Pixel proc_top = timeline_.GetGroupTop(&proc_grp);
  const Pixel tracks_y_overhead = tracks_win->Pos.y + 40.0f;
  ImGui::GetIO().DisplaySize =
      ImVec2(1920, tracks_y_overhead + proc_top - 45.0f);
  ScopedTimelineFrame frame(timeline_);
  ImGuiWindow* const updated_tracks_win = FindWindowContaining("Tracks");
  ASSERT_NE(updated_tracks_win, nullptr);
  EXPECT_GT(timeline_.GetGroupTop(&proc_grp),
            updated_tracks_win->Scroll.y + updated_tracks_win->Size.y);
  ImGuiWindow* const child_win =
      FindWindowContaining("TimelineChild_TallChild");
  ASSERT_NE(child_win, nullptr);
  EXPECT_EQ(child_win->LastFrameActive, ImGui::GetFrameCount());
}

TEST_F(RealTimelineImGuiFixture,
       CollapsedDrawFlameGroupPreviewDynamicGpuSubpixelAndCoarseFallback) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Part A: Collapsed multi-level thread (`level_count == 2` so `expandable` is
  // true) with 17,000 events builds MIP pyramids and draws MIP preview batches.
  FlameChartTimelineData coarse_data =
      MakeSingleThreadData("Proc", "CoarseThread", /*level_count=*/2,
                           /*thread_expanded=*/false);
  coarse_data.all_levels_start_sorted = true;
  coarse_data.interned_string_pool = {"", "coarse_op"};
  coarse_data.groups[1].local_name_ids = {1u};
  coarse_data.groups[1].name_offset = 0;
  constexpr int kCoarseEvents = 17000;
  coarse_data.ReservePacked(kCoarseEvents + 1);
  for (int i = 0; i < kCoarseEvents; ++i) {
    coarse_data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                          10'000'000ULL);
    coarse_data.packed_total_ps_.PushBack(8'000'000ULL);
    coarse_data.compact_name_u16_.push_back(0u);
  }
  coarse_data.packed_start_ps_.PushBack(0ULL);
  coarse_data.packed_total_ps_.PushBack(8'000'000ULL);
  coarse_data.compact_name_u16_.push_back(0u);
  coarse_data.level_offsets = {0, kCoarseEvents, kCoarseEvents + 1};
  const std::vector<Timeline::GpuFlameBatch>& coarse_batches =
      LoadAndDrawGpu(timeline_, std::move(coarse_data), {0.0, 170000.0});
  ASSERT_EQ(coarse_batches.size(), 2u);
  EXPECT_FALSE(coarse_batches[0].is_dynamic);
  EXPECT_FLOAT_EQ(coarse_batches[0].alpha_multiplier, kGroupPreviewOpacity);

  // Part B: Collapsed multi-level thread (< 64 events, no MIP) in dynamic GPU
  // mode: exercises zero-dur skip, subpixel merge within a single column
  // (including events whose merged span exceeds subpixel_limit without
  // emitting overlapping translucent instances), disjoint subpixel new
  // pending, flush before wide event, trailing pending flush, and direct
  // `entry_names` color lookup.
  // Visible range [0, 10000] on ~1650 px -> px_per_us ~0.165,
  // subpixel_limit ~3.03 us.
  const std::vector<Timeline::GpuFlameBatch>& dyn_batches = LoadAndDrawGpu(
      timeline_,
      MakeSingleLevelData({
          .thread_name = "CollapsedThread",
          .level_count = 2,
          .thread_expanded = false,
          .entry_names = std::vector<std::string>(9, "preview_op"),
          .starts = {100.0, 200.0, 201.5, 202.5, 300.0, 300.6, 400.0, 500.0,
                     600.0},
          .durs = {0.0, 1.0, 2.0, 2.0, 0.5, 0.4, 0.5, 20.0, 0.5},
      }),
      {0.0, 10000.0});
  ASSERT_EQ(dyn_batches.size(), 1u);
  EXPECT_TRUE(dyn_batches[0].is_dynamic);
  EXPECT_EQ(dyn_batches[0].instance_count, 5u);
  struct ExpectedSpan {
    size_t idx;
    double start;
    double end;
  };
  static constexpr std::array<ExpectedSpan, 5> kExpectedSpans = {{
      {.idx = 0, .start = 200.0, .end = 204.5},
      {.idx = 1, .start = 300.0, .end = 301.0},
      {.idx = 2, .start = 400.0, .end = 400.5},
      {.idx = 3, .start = 500.0, .end = 520.0},
      {.idx = 4, .start = 600.0, .end = 600.5},
  }};
  for (const ExpectedSpan& exp : kExpectedSpans) {
    const InstanceSpan got = DynamicInstanceSpan(timeline_, exp.idx);
    EXPECT_NEAR(got.start, exp.start, 1e-3);
    EXPECT_NEAR(got.end, exp.end, 1e-3);
  }

  // Part C: EventColorLookup fallback when `group == nullptr` or
  // `name_idx >= colors_size` after `Draw()` refreshes the palette version.
  // Setting level_count=1 + has_children=true makes level 1 have
  // FindGroupForLevel(1) == nullptr while DrawGroupPreview covers [0, 2).
  FlameChartTimelineData orphan_data =
      MakeSingleThreadData("Proc", "SpanThread", /*level_count=*/2,
                           /*thread_expanded=*/false);
  orphan_data.interned_string_pool = {"", "OrphanOp"};
  orphan_data.groups[1].level_count = 1;
  orphan_data.groups[1].has_children = true;
  orphan_data.entry_start_times = {10.0, 20.0};
  orphan_data.entry_total_times = {5.0, 5.0};
  orphan_data.entry_levels = {0, 1};
  orphan_data.entry_name_indices = {99u, 1u};  // 99 >= colors_size -> fallback.
  orphan_data.level_offsets = {0, 1, 2};
  LoadTimelineForGpuDraw(timeline_, std::move(orphan_data), {0.0, 100.0},
                         {0.0, 100.0});
  ASSERT_TRUE(color_palette_.SetTraceColor(0, kRed80).ok());
  EXPECT_EQ(DrawFrameAndGetBatches(timeline_).size(), 2u);
}

TEST_F(RealTimelineImGuiFixture,
       CollapsedDrawFlameGroupPreviewCullsOffscreenAndSkipsInstantOnlyLevels) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Part A: Non-monotonic level where event 0 encloses [0, 100000] so
  // FindFirstVisibleEventIndex rewinds `first` to 0. Off-screen event 1
  // ([1000, 1001]) and boundary event 3 ([90000, 91000] at visible_end) must
  // be culled from the dynamic GPU preview batch.
  LoadTimelineForGpuDraw(
      timeline_,
      MakeSingleLevelData({
          .thread_name = "NonMonotonicThread",
          .level_count = 2,
          .thread_expanded = false,
          .entry_names = {"enclosing", "offscreen", "visible", "at_end"},
          .starts = {0.0, 1000.0, 55000.0, 90000.0},
          .durs = {100000.0, 1.0, 1000.0, 1000.0},
      }),
      {0.0, 100000.0}, {50000.0, 90000.0});

  const std::vector<Timeline::GpuFlameBatch>& cull_batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(cull_batches.size(), 1u);
  EXPECT_TRUE(cull_batches[0].is_dynamic);
  EXPECT_EQ(cull_batches[0].instance_count, 2u);
  const InstanceSpan inst0 = DynamicInstanceSpan(timeline_, 0);
  EXPECT_NEAR(inst0.start, 0.0, 1e-3);
  EXPECT_NEAR(inst0.end, 100000.0, 1e-3);
  const InstanceSpan inst1 = DynamicInstanceSpan(timeline_, 1);
  EXPECT_NEAR(inst1.start, 55000.0, 1e-3);
  EXPECT_NEAR(inst1.end, 56000.0, 1e-3);

  // Part B: Instant-only visible level in collapsed preview must emit zero GPU
  // batches and must not fall through to CPU AddRectFilled rendering.
  EXPECT_TRUE(LoadAndDrawGpu(timeline_,
                             MakeSingleLevelData({
                                 .thread_name = "InstantOnlyThread",
                                 .level_count = 2,
                                 .thread_expanded = false,
                             }),
                             {0.0, 1000.0})
                  .empty());
  const int empty_vtx_count = ImGui::GetDrawData()->TotalVtxCount;

  EXPECT_TRUE(
      LoadAndDrawGpu(
          timeline_,
          MakeSingleLevelData({
              .thread_name = "InstantOnlyThread",
              .level_count = 2,
              .thread_expanded = false,
              .entry_names = {"inst0", "inst1", "nan_ev"},
              .starts = {100.0, 200.0, 300.0},
              .durs = {0.0, 1e-07, std::numeric_limits<double>::quiet_NaN()},
          }),
          {0.0, 1000.0})
          .empty());
  EXPECT_EQ(ImGui::GetDrawData()->TotalVtxCount, empty_vtx_count);
}

TEST_F(RealTimelineImGuiFixture,
       StaticGpuCapEnforcesLimitAndFallsBackToCpuMipAndPreview) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  // Cap static MIP upload below the 300-event pyramid's tile count so
  // ComputeMaxCoarseMipInstances() caps at 10 and UploadGpuFlameInstances()
  // skips overflowing MIP tiers (leaving gpu_instance_offset == UINT32_MAX)
  // while level 1 (< 64 events, !has_pyramid) leaves all offsets unset.
  timeline_.set_max_static_gpu_flame_instances_for_test(10);

  auto make_two_level_data = [](bool thread_expanded) {
    FlameChartTimelineData data = MakeSingleThreadData(
        "Proc", "CappedThread", /*level_count=*/2, thread_expanded);
    data.interned_string_pool = {"", "op"};
    constexpr int kLvl0Events = 300;
    constexpr int kLvl1Events = 10;
    AppendUniformEvents(data, /*level=*/0, kLvl0Events, 0.0, 10.0, 8.0);
    AppendUniformEvents(data, /*level=*/1, kLvl1Events, 0.0, 100.0, 50.0);
    data.level_offsets = {0, kLvl0Events, kLvl0Events + kLvl1Events};
    return data;
  };

  // Expanded and collapsed views both fall back to CPU MIP drawing when the
  // selected MIP tier exceeds the static cap (zero static batches emitted).
  for (const bool expanded : {true, false}) {
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, make_two_level_data(expanded), {0.0, 100000.0});
    if (expanded) {
      EXPECT_EQ(timeline_.compute_max_coarse_mip_instances_for_test(), 10u);
      EXPECT_LE(timeline_.gpu_flame_instances_count_for_test(), 10u);
      const std::vector<Timeline::LevelMipPyramid>& pyramids =
          timeline_.level_mip_pyramids_for_test();
      ASSERT_EQ(pyramids.size(), 2u);
      EXPECT_EQ(pyramids[0].levels[0].gpu_instance_offset, UINT32_MAX);
      EXPECT_EQ(pyramids[1].levels[0].gpu_instance_offset, UINT32_MAX);
    }
    for (const Timeline::GpuFlameBatch& batch : batches) {
      EXPECT_TRUE(batch.is_dynamic);
    }
  }

  // Exact boundary check: setting cap equal to the exact tile count uploads
  // all MIP tiers cleanly, while cap = total_tiles - 1 skips the final tier.
  timeline_.set_max_static_gpu_flame_instances_for_test(
      kMaxStaticGpuFlameInstances);
  timeline_.SetTimelineData(make_two_level_data(/*thread_expanded=*/true));
  const size_t full_tile_count = timeline_.gpu_flame_instances_count_for_test();
  ASSERT_GT(full_tile_count, 10u);
  EXPECT_EQ(timeline_.compute_max_coarse_mip_instances_for_test(),
            static_cast<uint32_t>(full_tile_count));
  timeline_.set_max_static_gpu_flame_instances_for_test(full_tile_count);
  timeline_.SetTimelineData(make_two_level_data(/*thread_expanded=*/true));
  EXPECT_EQ(timeline_.compute_max_coarse_mip_instances_for_test(),
            static_cast<uint32_t>(full_tile_count));
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), full_tile_count);
  timeline_.set_max_static_gpu_flame_instances_for_test(full_tile_count - 1);
  timeline_.SetTimelineData(make_two_level_data(/*thread_expanded=*/true));
  EXPECT_EQ(timeline_.compute_max_coarse_mip_instances_for_test(),
            static_cast<uint32_t>(full_tile_count - 1));
  EXPECT_LT(timeline_.gpu_flame_instances_count_for_test(), full_tile_count);

  // Verify MakePackedProcessTimeline records overridden duration maxima.
  const FlameChartTimelineData overridden_stats =
      MakePackedProcessTimeline(PackedProcessSpec{
          .num_levels = 1,
          .events_per_level = 3,
          .start_step_ps = 10'000'000ULL,
          .dur_ps = 5'000'000ULL,
          .override_dur_index = 1,
          .override_dur_ps = 50'000'000ULL,
          .populate_level_stats = true,
      });
  ASSERT_EQ(overridden_stats.level_stats.size(), 1u);
  EXPECT_EQ(overridden_stats.level_stats[0].max_dur_ps, 50'000'000ULL);
  EXPECT_EQ(overridden_stats.level_stats[0].max_end_ps, 60'000'000ULL);

  // Compacted overview panned completely outside its data range hits
  // `use_mip == true` with `visible_tiles == 0` in DrawEventsForLevel.
  timeline_.set_max_static_gpu_flame_instances_for_test(2400000);
  timeline_.SetTimelineData(make_two_level_data(/*thread_expanded=*/true));
  ForceCompactOverview(timeline_);
  timeline_.SetVisibleRange({50000.0, 60000.0}, /*animate=*/false);
  EXPECT_TRUE(DrawFrameAndGetBatches(timeline_).empty());
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuRingExhaustionFallsBackToCpuInLevelAndPreview) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  auto make_five_events = [](bool thread_expanded) {
    FlameChartTimelineData data = MakeSingleThreadData(
        "Proc", "RingFullThread", /*level_count=*/2, thread_expanded);
    AppendUniformEvents(data, /*level=*/0, /*count=*/5, 100.0, 100.0, 50.0,
                        "ev");
    data.level_offsets = {0, 5, 5};
    return data;
  };

  // Exact boundary: ring cap == 5 succeeds and emits 1 dynamic batch of 5;
  // cap == 4 forces AppendDynamicGpuFlameInstances to return UINT32_MAX, so
  // TryDrawDynamicGpuEventsForLevel returns false and CPU fallback renders
  // vertices with 0 GPU batches.
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(5);
  const std::vector<Timeline::GpuFlameBatch>& exact_batches = LoadAndDrawGpu(
      timeline_, make_five_events(/*thread_expanded=*/true), {0.0, 1000.0});
  ASSERT_EQ(exact_batches.size(), 1u);
  EXPECT_TRUE(exact_batches[0].is_dynamic);
  EXPECT_EQ(exact_batches[0].instance_count, 5u);
  const int gpu_mode_vtx_count = ImGui::GetDrawData()->TotalVtxCount;

  timeline_.set_max_dynamic_gpu_flame_instances_for_test(4);
  EXPECT_TRUE(LoadAndDrawGpu(timeline_,
                             make_five_events(/*thread_expanded=*/true),
                             {0.0, 1000.0})
                  .empty());
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, gpu_mode_vtx_count);

  // Collapsed preview: ring cap of 4 causes preview GPU append to fail and
  // fall back to CPU preview rendering with 0 GPU batches.
  EXPECT_TRUE(LoadAndDrawGpu(timeline_,
                             make_five_events(/*thread_expanded=*/false),
                             {0.0, 1000.0})
                  .empty());
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);

  // Two expanded levels with ring cap == 10 verify offset advances across
  // batches in the same frame (first_instance == 0 then first_instance == 5).
  FlameChartTimelineData two_lvl =
      MakeSingleThreadData("Proc", "TwoLvlThread", /*level_count=*/2,
                           /*thread_expanded=*/true);
  AppendUniformEvents(two_lvl, /*level=*/0, /*count=*/5, 100.0, 100.0, 50.0,
                      "ev");
  AppendUniformEvents(two_lvl, /*level=*/1, /*count=*/5, 100.0, 100.0, 50.0,
                      "ev");
  two_lvl.level_offsets = {0, 5, 10};
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(10);
  const std::vector<Timeline::GpuFlameBatch>& two_batches =
      LoadAndDrawGpu(timeline_, std::move(two_lvl), {0.0, 1000.0});
  ASSERT_EQ(two_batches.size(), 2u);
  EXPECT_EQ(two_batches[0].first_instance, 0u);
  EXPECT_EQ(two_batches[1].first_instance, 5u);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuEventsHoverTextClippingAndInstantDedup) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  int last_hovered_event_idx = -1;
  timeline_.set_event_callback(
      [&last_hovered_event_idx](absl::string_view type,
                                const EventData& payload) {
        if (type == kEventHovered) {
          const auto it = payload.find(kEventSelectedIndex);
          if (it != payload.end()) {
            last_hovered_event_idx = std::any_cast<int>(it->second);
          }
        }
      });

  LoadTimelineForGpuDraw(
      timeline_,
      MakeSingleLevelData({
          .thread_name = "HoverThread",
          .entry_names = {"i0", "i1", "isel", "OccludedLabel", "WideB",
                          "ClippedLabel", "WideD", "Past", "Edge",
                          "HoverTarget", "TinyHover"},
          .starts = {
              100.0,    // 0: instant at col X.
              100.001,  // 1: instant at same col X (deduped).
              150.0,    // 2: selected instant (bypasses dedup).
              200.0,    // 3: wide A (occluded by 4).
              200.0,    // 4: wide B (wider than 3, same left as 5).
              200.0,    // 5: wide C (clipped by 6 below kMinTextWidth).
              201.0,    // 6: wide D (starts ~1.6px right of 5).
              1200.0,   // 7: out-of-order past visible_end.
              -100.0,   // 8: ends at visible_start (right <= left).
              500.0,    // 9: standalone wide event for hover.
              800.0,    // 10: subpixel event for min-width hover hit-box.
          },
          .durs = {0.0, 0.0, 0.0, 60.0, 120.0, 40.0, 49.0, 10.0, 100.0, 100.0,
                   0.01},
      }),
      {0.0, 1000.0}, {0.0, 1000.0});
  timeline_.set_selected_event_index_for_test(2);

  // Frame 1: Mouse above row (y = 0).
  ImGui::GetIO().MousePos = ImVec2(0.0f, 0.0f);
  const std::vector<Timeline::GpuFlameBatch>& batches_above =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(batches_above.size(), 1u);
  EXPECT_TRUE(batches_above[0].is_dynamic);
  // Event 7 (past visible_end) is culled; 7 non-instant events remain.
  EXPECT_EQ(batches_above[0].instance_count, 7u);
  const Pixel y_mid =
      (batches_above[0].y_top + batches_above[0].y_bottom) * 0.5f;
  const Pixel x_ev9 =
      batches_above[0].screen_x_offset + 550.0f * batches_above[0].px_per_us;
  const Pixel x_ev10_min_width = batches_above[0].screen_x_offset +
                                 800.0f * batches_above[0].px_per_us + 1.5f;
  const int vtx_not_hovered = ImGui::GetDrawData()->TotalVtxCount;

  // Frame 2: Mouse below row (y > y_bottom).
  ImGui::GetIO().MousePos = ImVec2(x_ev9, batches_above[0].y_bottom + 50.0f);
  DrawFrameAndGetBatches(timeline_);
  EXPECT_EQ(ImGui::GetDrawData()->TotalVtxCount, vtx_not_hovered);

  // Frame 3: Mouse on row y, x left of event 9 (exercises mouse_x < left and
  // mouse_x > right on earlier/later events without hovering event 9).
  ImGui::GetIO().MousePos =
      ImVec2(batches_above[0].screen_x_offset + 5.0f, y_mid);
  DrawFrameAndGetBatches(timeline_);
  const int vtx_row_unhovered = ImGui::GetDrawData()->TotalVtxCount;
  EXPECT_EQ(last_hovered_event_idx, -1);

  // Frame 4: Mouse directly over event 9 ("HoverTarget"). DrawEvent renders the
  // hovered rect + border + single label (skipping the duplicate text-scratch
  // draw, which would add 44 extra glyph vertices for 11 chars).
  ImGui::GetIO().MousePos = ImVec2(x_ev9, y_mid);
  DrawFrameAndGetBatches(timeline_);
  const int vtx_hovered = ImGui::GetDrawData()->TotalVtxCount;
  EXPECT_EQ(last_hovered_event_idx, 9);
  EXPECT_GT(vtx_hovered, vtx_row_unhovered);
  EXPECT_LT(vtx_hovered - vtx_row_unhovered, 90);

  // Frame 5: Mouse at `left + 1.5f` on subpixel event 10 (~0.016px raw width)
  // verifies UpdateHoveredTile expands hit-testing to kEventMinimumDrawWidth.
  ImGui::GetIO().MousePos = ImVec2(x_ev10_min_width, y_mid);
  DrawFrameAndGetBatches(timeline_);
  EXPECT_EQ(last_hovered_event_idx, 10);
  timeline_.set_event_callback(nullptr);

  // Verify instant dedup, text occlusion, text clipping, and empty entry_names
  // direct-color fallback with controlled A/B comparisons.
  ImGui::GetIO().MousePos = ImVec2(0.0f, 0.0f);
  auto draw_pair_vtx = [&](std::vector<std::string> names,
                           std::vector<double> starts,
                           std::vector<double> durs) {
    LoadTimelineForGpuDraw(timeline_,
                           MakeSingleLevelData({
                               .thread_name = "PairThread",
                               .entry_names = std::move(names),
                               .starts = std::move(starts),
                               .durs = std::move(durs),
                           }),
                           {0.0, 1000.0}, {0.0, 1000.0});
    timeline_.set_selected_event_index_for_test(-1);
    DrawFrameAndGetBatches(timeline_);
    return ImGui::GetDrawData()->TotalVtxCount;
  };
  // Same-pixel instants emit fewer vertices than distinct-pixel instants.
  EXPECT_LT(draw_pair_vtx({"a", "b"}, {100.0, 100.001}, {0.0, 0.0}),
            draw_pair_vtx({"a", "b"}, {100.0, 200.0}, {0.0, 0.0}));
  // Occluded and narrow-clipped labels emit the same vertices as empty labels.
  struct SuppressedLabelCase {
    std::vector<std::string> named;
    std::vector<std::string> blank;
    std::vector<double> starts;
    std::vector<double> durs;
  };
  const std::vector<SuppressedLabelCase> label_cases = {
      {{"OccludedLabel", "B"}, {"", "B"}, {200.0, 200.0}, {60.0, 120.0}},
      {{"ClippedLabel", "D"}, {"", "D"}, {200.0, 201.0}, {40.0, 49.0}},
  };
  for (const SuppressedLabelCase& lc : label_cases) {
    EXPECT_EQ(draw_pair_vtx(lc.named, lc.starts, lc.durs),
              draw_pair_vtx(lc.blank, lc.starts, lc.durs));
  }
  // Empty entry_names exercises direct-color fallback (`event_idx >= colors`).
  draw_pair_vtx({}, {100.0}, {50.0});

  // High-timestamp float-float split preserves sub-microsecond precision in lo.
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "HiLoThread",
                     .entry_names = {"precise"},
                     .starts = {100000000.125},
                     .durs = {0.25},
                 }),
                 {100000000.0, 100000001.0});
  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 1u);
  const std::array<float, 4> hi_lo_t =
      timeline_.dynamic_raw_flame_instance_times_for_test(0);
  EXPECT_NE(hi_lo_t[1], 0.0f);
  const InstanceSpan hi_lo_span = DynamicInstanceSpan(timeline_, 0);
  EXPECT_DOUBLE_EQ(hi_lo_span.start, 100000000.125);
  EXPECT_DOUBLE_EQ(hi_lo_span.end, 100000000.375);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuGallopWideStopNonMonotonicGuardAndInvalidIndices) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Part A: Galloping on instant-free non-overlapping level stops when a wide
  // event (`probe_dur >= subpixel_limit`) starts inside `col_limit` at step 1.
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "GallopWide",
                     .sorted = true,
                     .populate_stats = true,
                     .non_overlapping = true,
                     .interned_pool = {"", "Sub", "Wide"},
                     .name_indices = {1u, 2u},
                     .starts = {100.000, 100.001},
                     .durs = {0.0005, 50.0},
                 }),
                 {0.0, 1000.0});
  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u);
  const InstanceSpan wide = DynamicInstanceSpan(timeline_, 1);
  EXPECT_NEAR(wide.end - wide.start, 50.0, 1e-2);

  // Part B: Stale `non_overlapping = true` with non-monotonic end times
  // populates `raw_prefix_max_ends` and disables galloping.
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "NonMono",
                     .sorted = true,
                     .populate_stats = true,
                     .non_overlapping = true,
                     .interned_pool = {"", "op"},
                     .name_indices = {1u, 1u, 1u},
                     .starts = {100.0, 101.0, 101.001},
                     .durs = {200.0, 0.0005, 0.0005},
                 }),
                 {0.0, 1000.0});
  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u);
  const InstanceSpan non_mono_coalesced = DynamicInstanceSpan(timeline_, 1);
  EXPECT_NEAR(non_mono_coalesced.start, 101.0, 1e-4);
  EXPECT_NEAR(non_mono_coalesced.end, 101.0015, 1e-4);

  // Part C: Invalid indices (`-1` and `>= total_events`) in indexed levels are
  // skipped cleanly in both expanded dynamic GPU and collapsed preview paths.
  for (const bool expanded : {true, false}) {
    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_,
                       MakeSingleLevelData({
                           .thread_name = "InvalidIdx",
                           .level_count = 2,
                           .thread_expanded = expanded,
                           .entry_names = {"a", "b", "c"},
                           .starts = {100.0, 100.001, 100.002},
                           .durs = {0.0005, 0.0005, 0.0005},
                           .level_event_indices = {-1, 999, 0, -1, 1, 999, 2},
                       }),
                       {0.0, 1000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_GE(batches[0].instance_count, 1u);
  }

  // Part D: Compaction dropping orphan entries without compacting any MIP
  // level leaves `gpu_mip_upload_dirty_` untouched.
  LoadAndDrawGpu(timeline_,
                 MakeSingleLevelData({
                     .thread_name = "OrphanCompact",
                     .entry_names = {"e0", "e1", "e2", "e3", "orphan"},
                     .starts = {10.0, 20.0, 30.0, 40.0, 50.0},
                     .durs = {5.0, 5.0, 5.0, 5.0, 5.0},
                     .level_event_indices = {0, 1, 2, 3},
                 }),
                 {0.0, 100.0});
  ASSERT_FALSE(timeline_.gpu_mip_upload_dirty_for_test());
  ForceCompactOverview(timeline_);
  EXPECT_EQ(timeline_.timeline_data().total_events(), 4u);
  EXPECT_FALSE(timeline_.gpu_mip_upload_dirty_for_test());
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuAndPreviewUnsortedSubpixelEventsDoNotBridgeOrDrop) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  // Visible range [0, 1000] on ~1650 px -> subpixel_limit ~0.30 us, so 0.1 us
  // events enter subpixel coalescing on unsorted levels.
  for (const bool expanded : {true, false}) {
    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_,
                       MakeSingleLevelData({
                           .thread_name = "UnsortedSubpixel",
                           .level_count = 2,
                           .thread_expanded = expanded,
                           .sorted = false,
                           .entry_names = {"late", "early", "offscreen"},
                           .starts = {500.0, 200.0, -5000.0},
                           .durs = {0.1, 0.1, 0.1},
                       }),
                       {0.0, 1000.0});
    ASSERT_EQ(batches.size(), 1u) << "expanded=" << expanded;
    EXPECT_TRUE(batches[0].is_dynamic) << "expanded=" << expanded;
    ASSERT_EQ(batches[0].instance_count, 2u) << "expanded=" << expanded;
    const InstanceSpan first = DynamicInstanceSpan(timeline_, 0);
    const InstanceSpan second = DynamicInstanceSpan(timeline_, 1);
    EXPECT_NEAR(first.start, 500.0, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(first.end, 500.1, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(second.start, 200.0, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(second.end, 200.1, 1e-3) << "expanded=" << expanded;
  }
}

TEST_F(RealTimelineImGuiFixture, DynamicGpuAndPreviewRejectNanStartTimestamps) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  // Place a visible subpixel event first so FindFirstVisibleEventIndex starts
  // at index 0 and both NaN-start events reach the visibility and coalescing
  // guards directly.
  for (const bool expanded : {true, false}) {
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_,
        MakeSingleLevelData({
            .thread_name = "NanStartThread",
            .level_count = 2,
            .thread_expanded = expanded,
            .sorted = false,
            .entry_names = {"subpx", "nan_inst", "nan_wide", "valid_ev"},
            .starts = {100.0, kNan, kNan, 200.0},
            .durs = {0.1, 0.0, 10.0, 50.0},
        }),
        {0.0, 1000.0});
    ASSERT_EQ(batches.size(), 1u) << "expanded=" << expanded;
    EXPECT_TRUE(batches[0].is_dynamic) << "expanded=" << expanded;
    ASSERT_EQ(batches[0].instance_count, 2u) << "expanded=" << expanded;
    const InstanceSpan first = DynamicInstanceSpan(timeline_, 0);
    const InstanceSpan second = DynamicInstanceSpan(timeline_, 1);
    EXPECT_NEAR(first.start, 100.0, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(first.end, 100.1, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(second.start, 200.0, 1e-3) << "expanded=" << expanded;
    EXPECT_NEAR(second.end, 250.0, 1e-3) << "expanded=" << expanded;
    if (expanded) {
      EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), IsEmpty());
    }
  }
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuInstantDedupHandlesNegativeLeftAndZeroBoundary) {
  FlameChartTimelineData data = MakeSingleLevelData({
      .thread_name = "NegLeftInstants",
      .entry_names = {"neg_sentinel", "neg_zero", "pos_zero", "pos_zero_dup"},
      .starts = {0.0, 1.0, 2.0, 2.2},
      .durs = {0.0, 0.0, 0.0, 0.0},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0}, /*animate=*/false);

  // Use pos.x = -1.5f and px_per_time_unit = 1.0 so:
  //   event 0 (start=0.0) -> left = -1.5f (in (-2, -1], floor = -2)
  //   event 1 (start=1.0) -> left = -0.5f (in (-1, 0),  floor = -1)
  //   event 2 (start=2.0) -> left = +0.5f (in [0, 1),   floor = 0)
  //   event 3 (start=2.2) -> left = +0.7f (same floor = 0 as event 2)
  const ImVec2 pos(-1.5f, 50.0f);
  const ImVec2 max(200.0f, 500.0f);
  ScopedTestWindow win("NegLeftInstantWindow", ImVec2(-10.0f, 0.0f),
                       ImVec2(400.0f, 400.0f));
  ImDrawList* const draw_list = win.draw_list();

  auto draw_subset_vtx_count = [&](absl::Span<const int> indices) {
    draw_list->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(/*group_index=*/1, indices,
                                     /*px_per_time_unit=*/1.0,
                                     /*level_in_group=*/0, pos, max, 16.0f,
                                     1.0f);
    return draw_list->VtxBuffer.Size;
  };

  // Event 0 at left=-1.5f must not collide with sentinel -1.
  const int single_vtx = draw_subset_vtx_count(std::vector<int>{0});
  EXPECT_GT(single_vtx, 0);

  // Events 1 (left=-0.5f) and 2 (left=+0.5f) fall in distinct floored pixel
  // columns (-1 vs 0) and must both render rather than merging into column 0.
  const int pair_vtx = draw_subset_vtx_count(std::vector<int>{1, 2});
  EXPECT_EQ(pair_vtx, single_vtx * 2);

  // Event 3 (left=+0.7f) shares floored column 0 with event 2 and is deduped.
  const int dedup_vtx = draw_subset_vtx_count(std::vector<int>{1, 2, 3});
  EXPECT_EQ(dedup_vtx, pair_vtx);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuDrawsSelectedAndInstantEventsOverBackgroundLabels) {
  constexpr ImU32 kExpectedBgTextColor = IM_COL32(12, 34, 56, 255);
  constexpr ImU32 kEventFill = IM_COL32(250, 245, 240, 255);
  EXPECT_TRUE(color_palette_
                  .SetColor(ColorPalette::Key::kOnSurface, kExpectedBgTextColor)
                  .ok());
  EXPECT_TRUE(color_palette_
                  .SetColor(ColorPalette::Key::kInverseOnSurface,
                            IM_COL32(250, 250, 250, 255))
                  .ok());
  EXPECT_TRUE(color_palette_.SetTraceColors({kEventFill}).ok());

  // Event 0 is a wide background event whose rect is rendered in the GPU batch
  // and whose label is drawn from `dynamic_text_scratch_`. Events 1 (selected)
  // and 2 (instant) have empty names so only event 0 emits
  // `kExpectedBgTextColor` glyph vertices, while events 1 and 2 emit fill and
  // selection-border vertices from `dynamic_instant_scratch_`.
  FlameChartTimelineData data = CreateTimelineData(
      {
          {"BackgroundWideLabel", 0.0, 500.0, 0, 1, 1, 101},
          {"", 100.0, 200.0, 0, 1, 1, 102},
          {"", 50.0, 0.0, 0, 1, 1, 103},
      },
      {MakeThreadGroup("ZOrderThread", /*parent_index=*/-1, /*start_level=*/0,
                       /*level_count=*/1, /*expanded=*/true, /*pid=*/1,
                       /*tid=*/1)});
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 600.0});
  timeline_.SetVisibleRange({0.0, 600.0}, /*animate=*/false);
  timeline_.set_selected_event_index_for_test(1);

  ScopedTimelineFrame frame(timeline_);
  ImGuiWindow* const win = FindWindowContaining("TimelineChild_ZOrderThread_0");
  ASSERT_NE(win, nullptr);
  const ImDrawList& draw_list = *win->DrawList;
  int max_bg_label_idx = -1;
  int min_selected_border_idx = draw_list.VtxBuffer.Size;
  int min_overlay_fill_idx = draw_list.VtxBuffer.Size;
  for (int i = 0; i < draw_list.VtxBuffer.Size; ++i) {
    const ImU32 col = draw_list.VtxBuffer[i].col;
    if (col == kExpectedBgTextColor) {
      max_bg_label_idx = std::max(max_bg_label_idx, i);
    } else if (col == kSelectedBorderColor) {
      min_selected_border_idx = std::min(min_selected_border_idx, i);
    } else if (col == kEventFill) {
      min_overlay_fill_idx = std::min(min_overlay_fill_idx, i);
    }
  }
  EXPECT_GE(max_bg_label_idx, 0);
  EXPECT_LT(min_selected_border_idx, draw_list.VtxBuffer.Size);
  EXPECT_LT(min_overlay_fill_idx, draw_list.VtxBuffer.Size);
  EXPECT_LT(max_bg_label_idx, min_overlay_fill_idx);
  EXPECT_LT(max_bg_label_idx, min_selected_border_idx);
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuAppendGuardsUnderflowWhenCapLoweredBelowOffset) {
  FlameChartTimelineData data = MakeSingleLevelData({
      .thread_name = "UnderflowThread",
      .entry_names = {"e0", "e1", "e2", "e3", "e4"},
      .starts = {10.0, 30.0, 50.0, 70.0, 90.0},
      .durs = {10.0, 10.0, 10.0, 10.0, 10.0},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(10);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 200.0});
  timeline_.SetVisibleRange({0.0, 200.0}, /*animate=*/false);

  const ImVec2 pos(100.0f, 50.0f);
  const ImVec2 max(500.0f, 500.0f);
  ScopedTestWindow win("DynamicUnderflowWindow", ImVec2(0.0f, 0.0f),
                       ImVec2(800.0f, 500.0f));
  ImDrawList* const draw_list = win.draw_list();

  // First draw advances dynamic_flame_test_offset_ to 5.
  const size_t batches_before_first =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(/*group_index=*/1, /*event_indices=*/{},
                                   /*px_per_time_unit=*/2.0,
                                   /*level_in_group=*/0, pos, max, 16.0f, 1.0f);
  ASSERT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(),
            batches_before_first + 1);
  const Timeline::GpuFlameBatch& first_batch =
      timeline_.emitted_gpu_flame_batches_for_test().back();
  EXPECT_EQ(first_batch.first_instance, 0u);
  EXPECT_EQ(first_batch.instance_count, 5u);

  // Lowering the cap below the current offset (3 < 5) must return UINT32_MAX
  // without unsigned underflow and fall back to CPU drawing.
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(3);
  const size_t batches_before_second =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(/*group_index=*/1, /*event_indices=*/{},
                                   /*px_per_time_unit=*/2.0,
                                   /*level_in_group=*/0, pos, max, 16.0f, 1.0f);
  EXPECT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(),
            batches_before_second);
  EXPECT_GT(draw_list->VtxBuffer.Size, 0);
}

TEST_F(RealTimelineImGuiFixture,
       DynamicGpuMultiFrameOffsetResetAndDatasetResetScratchCleanup) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(5);
  LoadTimelineForGpuDraw(
      timeline_,
      MakeSingleLevelData({
          .thread_name = "ResetThread",
          .entry_names = {"wide0", "wide1", "wide2", "wide3", "wide4", "inst"},
          .starts = {10.0, 100.0, 200.0, 300.0, 400.0, 500.0},
          .durs = {50.0, 50.0, 50.0, 50.0, 50.0, 0.0},
      }),
      {0.0, 600.0}, {0.0, 600.0});

  // Two consecutive frames at exact cap == 5 must both start at offset 0.
  for (int frame_idx = 0; frame_idx < 2; ++frame_idx) {
    const std::vector<Timeline::GpuFlameBatch>& batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(batches.size(), 1u) << "frame=" << frame_idx;
    EXPECT_TRUE(batches[0].is_dynamic) << "frame=" << frame_idx;
    EXPECT_EQ(batches[0].first_instance, 0u) << "frame=" << frame_idx;
    EXPECT_EQ(batches[0].instance_count, 5u) << "frame=" << frame_idx;
  }

  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 5u);
  ASSERT_FALSE(timeline_.dynamic_instant_scratch_for_test().empty());
  ASSERT_GT(timeline_.dynamic_scratch_total_capacity_for_test(), 0u);

  timeline_.ResetForNewDataset();
  EXPECT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), IsEmpty());
  EXPECT_EQ(timeline_.dynamic_scratch_total_capacity_for_test(), 0u);
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuGallopingBinarySearchResolvesOvershootBracket) {
  // 400 contiguous non-overlapping subpixel events within one 0.5px column
  // (0.5 / 0.001 = 500 us), plus a distant event at t=1e8 us so the finest MIP
  // tier bin width (~48,828 us) exceeds kMaxMipBinWidthPx * us_per_px (4000 us)
  // and DrawEventsForLevelBase takes TryDrawDynamicGpuEventsForLevel with
  // can_gallop == true. Exponential doubling stops at k=255 (next probe 511
  // overshoots), so binary search must resolve the exact upper bound.
  constexpr int kNumEvents = 400;
  auto make_non_overlapping_run = [&](bool wide_at_300) {
    FlameChartTimelineData data = MakeSingleThreadData(
        "Proc", "GallopThread", /*level_count=*/1, /*thread_expanded=*/true);
    data.interned_string_pool = {"", "Op"};
    data.level_offsets = {0, kNumEvents + 1};
    data.all_levels_start_sorted = true;
    data.entry_start_times.reserve(kNumEvents + 1);
    data.entry_total_times.reserve(kNumEvents + 1);
    data.entry_name_indices.reserve(kNumEvents + 1);
    data.entry_levels.assign(kNumEvents + 1, 0);
    double cur_start = 0.0;
    for (int i = 0; i < kNumEvents; ++i) {
      const double dur = (wide_at_300 && i == 300) ? 600.0 : 0.5;
      data.entry_start_times.push_back(cur_start);
      data.entry_total_times.push_back(dur);
      data.entry_name_indices.push_back(1);
      cur_start += (wide_at_300 && i == 300) ? 601.0 : 1.0;
    }
    data.entry_start_times.push_back(100'000'000.0);
    data.entry_total_times.push_back(0.5);
    data.entry_name_indices.push_back(1);
    data.level_stats.push_back(
        {.max_end_ps = 100'000'000'500'000ULL,
         .max_dur_ps = wide_at_300 ? 600'000'000ULL : 500'000ULL,
         .non_overlapping = true});
    return data;
  };

  const ImVec2 pos(100.0f, 50.0f);
  const ImVec2 max(1000.0f, 500.0f);
  // Disable zoom-MIP caching so DrawEventsForLevelBase exercises the dynamic
  // GPU raw-event galloping path directly.
  timeline_.set_max_zoom_mip_cache_bytes_for_test(0);
  // 1. Full 400-event run coalesces into a single [0.0, 399.5] us instance.
  {
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    timeline_.SetTimelineData(make_non_overlapping_run(/*wide_at_300=*/false));
    timeline_.set_data_time_range({0.0, 100'000'001.0});
    timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
    ScopedTestWindow win("GallopFullRunWindow");
    timeline_.DrawEventsForLevelBase(/*group_index=*/1, /*event_indices=*/{},
                                     /*px_per_time_unit=*/0.001,
                                     /*level_in_group=*/0, pos, max, 16.0f,
                                     1.0f);
    ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 1u);
    const InstanceSpan span = DynamicInstanceSpan(timeline_, 0);
    EXPECT_NEAR(span.start, 0.0, 1e-3);
    EXPECT_NEAR(span.end, 399.5, 1e-3);
  }

  // 2. Selected event at index 300 inside the (255, 511) overshoot bracket
  // splits the run into [0.0, 299.5] and [301.0, 399.5], routing 300 to the
  // overlay scratch list.
  {
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    timeline_.SetTimelineData(make_non_overlapping_run(/*wide_at_300=*/false));
    timeline_.set_data_time_range({0.0, 100'000'001.0});
    timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
    timeline_.set_selected_event_index_for_test(300);
    ScopedTestWindow win("GallopSelectedWindow");
    timeline_.DrawEventsForLevelBase(/*group_index=*/1, /*event_indices=*/{},
                                     /*px_per_time_unit=*/0.001,
                                     /*level_in_group=*/0, pos, max, 16.0f,
                                     1.0f);
    ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).start, 0.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).end, 299.5, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).start, 301.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).end, 399.5, 1e-3);
    EXPECT_THAT(timeline_.dynamic_instant_scratch_for_test(), ElementsAre(300));
    timeline_.set_selected_event_index_for_test(-1);
  }

  // 3. Wide event (dur >= subpixel_limit) at index 300 inside the (255, 511)
  // overshoot bracket splits the run into [0.0, 299.5], the wide event at 300,
  // and the trailing subpixel run.
  {
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    timeline_.SetTimelineData(make_non_overlapping_run(/*wide_at_300=*/true));
    timeline_.set_data_time_range({0.0, 100'000'001.0});
    timeline_.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
    ScopedTestWindow win("GallopWideSplitWindow");
    timeline_.DrawEventsForLevelBase(/*group_index=*/1, /*event_indices=*/{},
                                     /*px_per_time_unit=*/0.001,
                                     /*level_in_group=*/0, pos, max, 16.0f,
                                     1.0f);
    ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 3u);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).start, 0.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).end, 299.5, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).start, 300.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).end, 900.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 2).start, 901.0, 1e-3);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 2).end, 999.5, 1e-3);
  }
}

TEST_F(MockTimelineImGuiFixture,
       DirectDrawEventsForLevelAfterPaletteMutationUsesFreshColors) {
  constexpr ImU32 kUpdatedColor = IM_COL32(17, 34, 51, 255);
  FlameChartTimelineData data = MakeSingleLevelData({
      .thread_name = "DirectPaletteThread",
      .entry_names = {"OpFresh"},
      .starts = {10.0},
      .durs = {40.0},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0}, /*animate=*/false);

  // Mutate the trace palette without invoking Draw() first; direct calls to
  // DrawEventsForLevelBase must fall back to fresh palette lookup without
  // tripping a version DCHECK.
  ASSERT_TRUE(color_palette_.SetTraceColors({kUpdatedColor}).ok());
  ScopedTestWindow win("DirectPaletteMutationWindow");
  timeline_.DrawEventsForLevelBase(
      /*group_index=*/1, timeline_.timeline_data().level_events(0),
      /*px_per_time_unit=*/2.0, /*level_in_group=*/0, ImVec2(100.0f, 50.0f),
      ImVec2(500.0f, 500.0f), 16.0f, 1.0f);
  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 1u);
  EXPECT_EQ(timeline_.dynamic_raw_flame_instance_color_for_test(0),
            kUpdatedColor);
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuSelectedInstantSuppressesSameColumnUnselectedInstant) {
  // Col A (px_col 130 at pos.x=100, px_per_time_unit=1.0): event 0 is selected
  // instant at 30.1, event 1 is unselected instant at 30.8 (same floored col).
  // Col B (px_col 150): event 2 is unselected instant at 50.1, event 3 is
  // selected instant at 50.8 (selected must still render after unselected).
  FlameChartTimelineData data = MakeSingleLevelData({
      .thread_name = "SelectedInstantColThread",
      .entry_names = {"SelA", "UnselA", "UnselB", "SelB"},
      .starts = {30.1, 30.8, 50.1, 50.8},
      .durs = {0.0, 0.0, 0.0, 0.0},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 200.0});
  timeline_.SetVisibleRange({0.0, 200.0}, /*animate=*/false);

  auto render_and_click = [&](const char* win_name, ImVec2 mouse_pos) {
    ScopedTestWindow win(win_name, ImVec2(0.0f, 0.0f), ImVec2(800.0f, 400.0f));
    ImGui::GetIO().MousePos = mouse_pos;
    ImGui::GetIO().MouseReleased[0] = true;
    ImDrawList* const draw_list = win.draw_list();
    const ImDrawListFlags saved_flags = draw_list->Flags;
    draw_list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
    draw_list->VtxBuffer.resize(0);
    timeline_.DrawEventsForLevelBase(
        /*group_index=*/1, timeline_.timeline_data().level_events(0),
        /*px_per_time_unit=*/1.0, /*level_in_group=*/0, ImVec2(100.0f, 50.0f),
        ImVec2(500.0f, 500.0f), 16.0f, 1.0f);
    std::vector<ImDrawVert> verts(draw_list->VtxBuffer.begin(),
                                  draw_list->VtxBuffer.end());
    draw_list->Flags = saved_flags;
    ImGui::GetIO().MouseReleased[0] = false;
    return verts;
  };
  auto count_tips_at_x = [](const std::vector<ImDrawVert>& verts, float x) {
    return absl::c_count_if(verts, [x](const ImDrawVert& vtx) {
      return vtx.pos.y == 50.0f && std::abs(vtx.pos.x - x) < 1e-3f;
    });
  };

  // Clicking col A must keep selection on selected event 0 and suppress
  // unselected event 1 at x=130.8.
  timeline_.set_selected_event_index_for_test(0);
  const std::vector<ImDrawVert> col_a_verts =
      render_and_click("SelectedInstantColAWindow", ImVec2(130.0f, 58.0f));
  EXPECT_GT(count_tips_at_x(col_a_verts, 130.1f), 0);
  EXPECT_EQ(count_tips_at_x(col_a_verts, 130.8f), 0);
  EXPECT_EQ(timeline_.selected_event_index(), 0);

  // Selected event 3 in col B must still render at x=150.8 after unselected
  // event 2 and retain click selection in col B.
  timeline_.set_selected_event_index_for_test(3);
  const std::vector<ImDrawVert> col_b_verts =
      render_and_click("SelectedInstantColBWindow", ImVec2(150.8f, 58.0f));
  EXPECT_GT(count_tips_at_x(col_b_verts, 150.8f), 0);
  EXPECT_EQ(timeline_.selected_event_index(), 3);
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuHoveredBackgroundPreservesInstantAndSelectedZOrderAndClick) {
  // Event 0: wide background [0, 500].
  // Event 1: instant at 50 (after event 0 -> must win click over event 0).
  // Event 2: wide span [100, 300] (selected in cases B/C).
  // Event 3: narrow unselected span [150, 200] (after event 2 -> must win click
  //          over selected event 2 in case C, matching CPU order).
  FlameChartTimelineData data = MakeSingleLevelData({
      .thread_name = "HoverOverlayOrderThread",
      .entry_names = {"BgWide", "InstantOnBg", "SelMid", "NarrowOnSel"},
      .starts = {0.0, 50.0, 100.0, 150.0},
      .durs = {500.0, 0.0, 200.0, 50.0},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 600.0});
  timeline_.SetVisibleRange({0.0, 600.0}, /*animate=*/false);

  auto click_at = [&](const char* win_name, ImVec2 mouse_pos) {
    ScopedTestWindow win(win_name, ImVec2(0.0f, 0.0f), ImVec2(900.0f, 400.0f));
    ImGui::GetIO().MousePos = mouse_pos;
    ImGui::GetIO().MouseReleased[0] = true;
    timeline_.DrawEventsForLevelBase(
        /*group_index=*/1, timeline_.timeline_data().level_events(0),
        /*px_per_time_unit=*/1.0, /*level_in_group=*/0, ImVec2(100.0f, 50.0f),
        ImVec2(600.0f, 500.0f), 16.0f, 1.0f);
    ImGui::GetIO().MouseReleased[0] = false;
  };

  // Case A: clicking instant event 1 at x=150 (pos.x=100 + 50*1.0) over wide
  // background event 0 must select event 1, not background event 0.
  timeline_.set_selected_event_index_for_test(2);
  click_at("ClickInstantOverBgWindow", ImVec2(150.0f, 58.0f));
  EXPECT_EQ(timeline_.selected_event_index(), 1);

  // Case B: clicking selected event 2 at x=220 (outside narrow event 3) over
  // wide background event 0 must keep event 2 selected, not switch to event 0.
  timeline_.set_selected_event_index_for_test(2);
  click_at("ClickSelectedOverBgWindow", ImVec2(220.0f, 58.0f));
  EXPECT_EQ(timeline_.selected_event_index(), 2);

  // Case C: clicking narrow unselected event 3 at x=275 (inside [150, 200]
  // after selected event 2) must select event 3, matching CPU draw order.
  timeline_.set_selected_event_index_for_test(2);
  click_at("ClickNarrowOverSelectedWindow", ImVec2(275.0f, 58.0f));
  EXPECT_EQ(timeline_.selected_event_index(), 3);
}

TEST_F(RealTimelineImGuiFixture,
       CollapsedPreviewDynamicGpuGallopsContiguousSubpixelRun) {
  ImGui::GetIO().DisplaySize = ImVec2(1000.0f, 800.0f);
  // Build a collapsed multi-level thread (`level_count == 2` so `expandable` is
  // true) whose level 0 is contiguous, sorted, non-overlapping, and
  // instant-free:
  // - 400 subpixel events in [0, 0.04) us (step 0.0001 us, dur 0.00005 us),
  //   well inside one 0.5px column (~0.06 us at ~8 px/us)
  // - 1 wide event at [1.0, 51.0] us
  // - 1 trailing event starting exactly at visible_end (100.0 us) that must
  //   be excluded by the strict `s < visible_end` preview bound
  // - 1 distant sentinel at 1e8 us so the finest MIP bin width (~48,828 us)
  //   exceeds kMaxPreviewMipBinWidthPx * us_per_px, forcing `selected_mip < 0`
  //   into TryDrawDynamicGpuPreviewForLevel() with `can_gallop == true`.
  FlameChartTimelineData data =
      MakeSingleThreadData("Proc", "CollapsedGallopThread", /*level_count=*/2,
                           /*thread_expanded=*/false);
  data.interned_string_pool = {"", "tiny", "wide", "at_end"};
  constexpr int kTinyCount = 400;
  const size_t lvl0_count = static_cast<size_t>(kTinyCount + 3);
  data.level_offsets = {0, lvl0_count, lvl0_count};
  data.all_levels_start_sorted = true;
  data.entry_levels.assign(lvl0_count, 0);
  for (int i = 0; i < kTinyCount; ++i) {
    data.entry_start_times.push_back(i * 0.0001);
    data.entry_total_times.push_back(0.00005);
    data.entry_name_indices.push_back(1);
  }
  data.entry_start_times.push_back(1.0);
  data.entry_total_times.push_back(50.0);
  data.entry_name_indices.push_back(2);

  data.entry_start_times.push_back(100.0);
  data.entry_total_times.push_back(10.0);
  data.entry_name_indices.push_back(3);

  data.entry_start_times.push_back(100'000'000.0);
  data.entry_total_times.push_back(10.0);
  data.entry_name_indices.push_back(3);

  data.level_stats = {
      {.max_end_ps = 100'000'010'000'000ULL,
       .max_dur_ps = 50'000'000ULL,
       .non_overlapping = true},
      {.non_overlapping = true},
  };

  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.set_data_time_range({0.0, 100'000'010.0});
  timeline_.SetVisibleRange({0.0, 100.0}, /*animate=*/false);

  ScopedTimelineFrame frame(timeline_);
  // All 400 tiny events coalesce via galloping into 1 instance [0, 0.03995],
  // followed by the 1 wide event [1.0, 51.0]; the trailing event at 100.0 is
  // excluded.
  ASSERT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u);
  EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).start, 0.0, 1e-4);
  EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).end, 0.03995, 1e-4);
  EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).start, 1.0, 1e-3);
  EXPECT_NEAR(DynamicInstanceSpan(timeline_, 1).end, 51.0, 1e-3);
}

TEST_F(MockTimelineImGuiFixture,
       DynamicGpuScratchReserveGuardsNonFiniteNegativeAndHugeWidths) {
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(MakeSingleLevelData({
      .thread_name = "WidthGuardThread",
      .entry_names = {"enclosing", "a", "b", "c"},
      .starts = {-150.0, 10.0, 30.0, 50.0},
      .durs = {200.0, 5.0, 5.0, 5.0},
  }));
  timeline_.set_data_time_range({-150.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0}, /*animate=*/false);

  const std::vector<int> lvl_events = {0, 1, 2, 3};
  struct WidthCase {
    Pixel width;
    size_t expected_instances;
  };
  const std::array<WidthCase, 5> kEdgeCases = {{
      {.width = -100.0f, .expected_instances = 1u},
      {.width = 0.0f, .expected_instances = 1u},
      {.width = std::numeric_limits<Pixel>::quiet_NaN(),
       .expected_instances = 0u},
      {.width = std::numeric_limits<Pixel>::infinity(),
       .expected_instances = 4u},
      {.width = 1e20f, .expected_instances = 4u},
  }};
  for (const WidthCase& test_case : kEdgeCases) {
    ScopedTestWindow win("WidthGuardWindow", ImVec2(0.0f, 0.0f),
                         ImVec2(400.0f, 200.0f));
    timeline_.DrawEventsForLevelBase(
        0, lvl_events, /*px_per_time_unit=*/1.0, 0, ImVec2(0.0f, 0.0f),
        ImVec2(test_case.width, 20.0f), 16.0f, 2.0f);
    EXPECT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(),
              test_case.expected_instances);
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipFastPathHoverOverlayNonMonotonicAndGuardEdges) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Part A: Multi-page (>1024) strictly non-overlapping packed level with 1,500
  // events inside bin 0 (spanning page boundary idx=1024) + >UINT32_MAX dom dur
  // + >48-bit start overflow + bin-boundary safety-margin event: exercises
  // BuildMipPyramidPackedFastPath & BuildZoomMipChunkPackedFastPath page-start
  // fast runs, AccumulateNonOverlappingPageBinRun >UINT32_MAX, and start_ov
  // lower_bound.
  {
    // Put 65,500 events on level 0 so level 1 begins at index 65,500 and its
    // 200 head events in bin 0 cross PagedPodArray::kPageSize (65,536) mid-bin,
    // exercising page-start fast runs in both BuildMipPyramidPackedFastPath and
    // BuildZoomMipChunkPackedFastPath in <2 ms!
    constexpr size_t kPadEvents = 65500;
    constexpr size_t kHeadEvents = 200;
    constexpr size_t kTailEvents = 4800;
    constexpr size_t kLvl1Events = kHeadEvents + kTailEvents;
    constexpr uint64_t kLargeRelPs = (1ULL << 49);
    FlameChartTimelineData dense;
    dense.time_origin_ps = 1'000'000ULL;
    dense.all_levels_start_sorted = true;
    dense.interned_string_pool = {"", "DenseA", "DenseB"};
    Group p = MakeProcessGroup("DenseProc", 0, 2, /*expanded=*/true, 1);
    p.has_children = true;
    p.child_indices = {1, 2};
    Group t0 = MakeThreadGroup("PadThread", 0, 0, 1, /*expanded=*/true, 1, 10);
    t0.local_name_ids = {1u};
    t0.name_offset = 0;
    Group t1 =
        MakeThreadGroup("DenseThread", 0, 1, 1, /*expanded=*/true, 1, 11);
    t1.local_name_ids = {1u, 2u};
    t1.name_offset = kPadEvents;
    dense.groups = {p, t0, t1};
    dense.ReservePacked(kPadEvents + kLvl1Events);
    AppendUniformPackedEvents(dense, static_cast<int>(kPadEvents), 0ULL,
                              1'000'000ULL, 500'000ULL, 0u);
    // Level 1 Event 0: > UINT32_MAX duration (5,000 us) in bin 0; events
    // 1..199 stay inside bin 0 across index 65,536!
    PushPackedEvent(dense, 0ULL, 5'000'000'000ULL, 0u);
    for (size_t i = 1; i < kHeadEvents; ++i) {
      PushPackedEvent(dense, 5'001'000'000ULL + i * 2'000'000ULL, 1'000'000ULL,
                      static_cast<uint16_t>(i & 1u));
    }
    // Tail events include one right inside bin-0's 16-ps safety margin and a
    // final >48-bit start overflow event.
    const uint64_t bin0_edge_ps =
        static_cast<uint64_t>(
            (static_cast<double>(kLargeRelPs + 1'000'000ULL) / 2048.0)) -
        4ULL;
    PushPackedEvent(dense, bin0_edge_ps, 1'000'000ULL, 0u);
    const uint64_t tail_step =
        (kLargeRelPs - bin0_edge_ps - 10'000'000ULL) / kTailEvents;
    AppendUniformPackedEvents(dense, static_cast<int>(kTailEvents - 2),
                              bin0_edge_ps + 10'000'000ULL + tail_step,
                              tail_step, 1'000'000ULL, 1u);
    PushPackedEvent(dense, kLargeRelPs, 1'000'000ULL, 0u);
    dense.level_offsets = {0, kPadEvents, dense.total_events()};
    dense.level_stats = {
        {.min_start_ps = dense.time_origin_ps,
         .max_end_ps = dense.time_origin_ps + kPadEvents * 1'000'000ULL,
         .count = static_cast<uint32_t>(kPadEvents),
         .non_overlapping = true},
        {.min_start_ps = dense.time_origin_ps,
         .max_end_ps = dense.time_origin_ps + kLargeRelPs + 1'000'000ULL,
         .count = static_cast<uint32_t>(kLvl1Events),
         .non_overlapping = true},
    };
    const double span_us =
        static_cast<double>(dense.time_origin_ps + kLargeRelPs) * 1e-6 + 2.0;
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    // Zoom into ~25% of trace -> selects 8192-bin zoom tier on level 1 with
    // bin0 ~68.7ms so all 200 head events cross page boundary 65,536!
    const std::vector<Timeline::GpuFlameBatch>& dense_batches = LoadAndDrawGpu(
        timeline_, std::move(dense), {1.0, span_us}, {1.0, span_us * 0.25});
    ASSERT_GE(dense_batches.size(), 1u);

    // Zoom in so visible_events_count > kMaxRawEventsForLevelUtilization in
    // AccumulateLevelUtilizationForTest (hitting SelectLevelUtilizationMip
    // fallback to MIP tier 0).
    timeline_.SetVisibleRange({1.0, 65000.0}, /*animate=*/false);
    const std::vector<Pixel> dense_util =
        timeline_.AccumulateLevelUtilizationForTest(
            0, /*px_per_time_unit_val=*/1.0, 200);
    EXPECT_EQ(dense_util.size(), 200u);
  }

  // Part B: Non-monotonic raw level with monotonic zoom-MIP chunks (event 0 has
  // dur 7.5us > 5us step -> raw_prefix_max_ends non-empty, while staying within
  // zoom tile 0 so all_monotonic == true!) + hover over selected event + text
  // skip. Non-zero origin (> total span) exercises `(s - level_min_ts)`.
  constexpr uint64_t kPartBOriginPs = 100'000'000'000ULL;
  constexpr double kPartBOriginUs = 100000.0;
  FlameChartTimelineData packed = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 12000,
      .time_origin_ps = kPartBOriginPs,
      .start_step_ps = 5'000'000ULL,
      .dur_ps = 2'000'000ULL,
      .override_dur_index = 0,
      .override_dur_ps = 7'100'000ULL,
      .string_pool = {"", "OpA", "OpB"},
  });
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({kPartBOriginUs, kPartBOriginUs + 60000.0});
  timeline_.SetVisibleRange({kPartBOriginUs, kPartBOriginUs + 15000.0},
                            /*animate=*/false);
  timeline_.SetTimelineData(std::move(packed));
  timeline_.set_selected_event_index_for_test(0);
  DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(), 1u);
  EXPECT_FLOAT_EQ(
      timeline_.emitted_gpu_flame_batches_for_test()[0].padding_right_px, 0.0f);
  const size_t part_b_count =
      timeline_.dynamic_raw_flame_instances_count_for_test();
  EXPECT_GT(part_b_count, 1800u);
  EXPECT_LT(part_b_count, 2300u);
  EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).start, kPartBOriginUs, 20.0);
  EXPECT_GT(DynamicInstanceSpan(timeline_, part_b_count - 1).end,
            kPartBOriginUs + 14500.0);
  // Populated chunk tiles exceed overhead-only ZoomMipEntry bytes (4 KiB).
  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 4096u);
  const float row0_mid_y =
      (timeline_.emitted_gpu_flame_batches_for_test()[0].y_top +
       timeline_.emitted_gpu_flame_batches_for_test()[0].y_bottom) *
      0.5f;
  ImGui::GetIO().AddMousePosEvent(timeline_.GetLabelWidth() + 1.0f, row0_mid_y);
  const std::vector<Timeline::GpuFlameBatch>& hovered_zoom_batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(hovered_zoom_batches.size(), 1u);
  EXPECT_TRUE(hovered_zoom_batches[0].is_dynamic);

  // Coarse MIP hover over selected event.
  timeline_.SetVisibleRange({kPartBOriginUs, kPartBOriginUs + 60000.0},
                            /*animate=*/false);
  ImGui::GetIO().AddMousePosEvent(timeline_.GetLabelWidth() + 1.0f, row0_mid_y);
  DrawFrameAndGetBatches(timeline_);
  EXPECT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(), 1u);
  EXPECT_FALSE(timeline_.emitted_gpu_flame_batches_for_test()[0].is_dynamic);

  // Gap chunk (empty entry->tiles in TryDrawZoomMipChunksForLevel) +
  // vis_chunk_count > 16 fallback.
  {
    const std::vector<Timeline::GpuFlameBatch>& gap_batches =
        LoadAndDrawGpu(timeline_, MakeGapPackedTimeline("GapThread", "GapOp"),
                       {0.0, 60000.0}, {0.0, 15000.0});
    ASSERT_EQ(gap_batches.size(), 1u);
    EXPECT_TRUE(gap_batches[0].is_dynamic);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
    EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1200u);
    // Very wide screen / narrow bin tier forcing > 16 chunks visible.
    const size_t misses_before_wide =
        timeline_.zoom_mip_cache_misses_for_test();
    ImGui::GetIO().DisplaySize = ImVec2(24000.0f, 800.0f);
    timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& wide_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(wide_batches.size(), 1u);
    EXPECT_TRUE(wide_batches[0].is_dynamic);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), misses_before_wide);
    ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  }

  // Small level (< kMinVisibleEventsForMipDraw) for dynamic GPU hover +
  // duplicate-pixel-column instants.
  FlameChartTimelineData dyn = MakeSingleThreadZoomTimeline("DynThread");
  dyn.entry_names = {"Inst0", "Inst1", "WideEvent", "WideEvent2"};
  dyn.entry_start_times = {10.0, 10.0001, 20.0, 40.0};
  dyn.entry_total_times = {0.0, 0.0, 30.0, 15.0};
  dyn.entry_levels = {0, 0, 0, 0};
  dyn.level_offsets = {0, 4};
  timeline_.set_data_time_range({0.0, 100.0});
  timeline_.SetVisibleRange({0.0, 100.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(dyn));
  timeline_.set_selected_event_index_for_test(-1);
  // Place mouse directly over WideEvent (t in [20, 50] => ~20%-50% across).
  ImGui::GetIO().AddMousePosEvent(timeline_.GetLabelWidth() + 500.0f, 68.0f);
  const std::vector<Timeline::GpuFlameBatch>& dyn_batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(dyn_batches.size(), 1u);
  EXPECT_EQ(dyn_batches[0].instance_count, 2u);
  EXPECT_EQ(timeline_.dynamic_instant_scratch_for_test().size(), 2u);

  // Part C: Non-monotonic sorted zoom-MIP chunk (!all_monotonic with GPU mode)
  // -> enters TryDrawMipTilesForLevel stream_to_dynamic_gpu=true AND CPU
  // fallback; also covers contiguous non-packed zoom MIP, CSR zoom MIP (with
  // OOB index), unsorted-level zoom-MIP bypass, and tiny zoom-MIP cache budget
  // returning nullptr.
  FlameChartTimelineData non_mono = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 12000,
      .start_step_ps = 5'000'000ULL,
      .dur_ps = 2'000'000ULL,
      .override_dur_index = 10,
      .override_dur_ps = 20'000'000'000ULL,
      .all_levels_start_sorted = true,
      .string_pool = {"", "NonMonoOp"},
  });
  const std::vector<Timeline::GpuFlameBatch>& nm_gpu = LoadAndDrawGpu(
      timeline_, std::move(non_mono), {0.0, 60000.0}, {10000.0, 25000.0});
  EXPECT_EQ(nm_gpu.size(), 1u);
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  timeline_.set_force_gpu_flame_batch_mode_for_test(false);
  const std::vector<Timeline::GpuFlameBatch>& nm_cpu =
      DrawFrameAndGetBatches(timeline_);
  EXPECT_TRUE(nm_cpu.empty());
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);
  // Tiny zoom cache budget (< 1 chunk) forces GetOrBuildZoomMipChunk nullptr.
  timeline_.set_max_zoom_mip_cache_bytes_for_test(16);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const std::vector<Timeline::GpuFlameBatch>& tiny_batches =
      DrawFrameAndGetBatches(timeline_);
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  ASSERT_EQ(tiny_batches.size(), 1u);
  EXPECT_TRUE(tiny_batches[0].is_dynamic);
  EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2500u);
  timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);

  // Contiguous non-packed & CSR zoom-MIP on sorted levels, and zoom-MIP bypass
  // (0 chunk builds/misses across draws and pans) on unsorted levels.
  struct ZoomFallbackCase {
    bool contiguous;
    bool sorted;
  };
  for (const ZoomFallbackCase tc :
       {ZoomFallbackCase{.contiguous = true, .sorted = true},
        ZoomFallbackCase{.contiguous = false, .sorted = false},
        ZoomFallbackCase{.contiguous = false, .sorted = true},
        ZoomFallbackCase{.contiguous = true, .sorted = false}}) {
    SCOPED_TRACE(
        absl::StrCat("contiguous=", tc.contiguous, ", sorted=", tc.sorted));
    FlameChartTimelineData zdata =
        MakeSingleThreadZoomTimeline("ZoomThread", {}, tc.sorted);
    constexpr int kN = 12000;
    zdata.entry_names.assign(kN, "zop");
    zdata.entry_levels.assign(kN, 0);
    zdata.entry_start_times.reserve(kN);
    zdata.entry_total_times.reserve(kN);
    for (int i = 0; i < kN; ++i) {
      int idx = i;
      if (!tc.sorted && i == 100) idx = kN - 1;
      if (!tc.sorted && i == kN - 1) idx = 100;
      zdata.entry_start_times.push_back(static_cast<double>(idx) * 5.0);
      zdata.entry_total_times.push_back(2.0 + (i % 5));
      if (!tc.contiguous) {
        if (i == kN / 2) {
          zdata.level_event_indices.push_back(999999);  // OOB CSR mid guard.
        }
        zdata.level_event_indices.push_back(i);
      }
    }
    zdata.level_offsets = {0, tc.contiguous ? static_cast<size_t>(kN)
                                            : zdata.level_event_indices.size()};
    const std::vector<Timeline::GpuFlameBatch>& zbatches = LoadAndDrawGpu(
        timeline_, std::move(zdata), {0.0, 60000.0}, {15000.0, 30000.0});
    ASSERT_EQ(zbatches.size(), 1u);
    EXPECT_TRUE(zbatches[0].is_dynamic);
    if (tc.sorted) {
      EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
      EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1800u);
      EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2300u);
    } else {
      EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
      EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
      EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2500u);
      timeline_.SetVisibleRange({20000.0, 35000.0}, /*animate=*/false);
      ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
      EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    }
  }
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationPyramidLazyCacheOverflowAndAreaChart) {
  // Part A: Empty timeline -> BuildProcessUtilizationPyramids early return.
  timeline_.SetTimelineData(FlameChartTimelineData{});
  timeline_.ensure_process_utilization_pyramids_for_test();
  EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());

  // Part B: Two sibling processes, packed >48-bit start & >32-bit duration
  // overflow entries, non-overlapping run crossing b0_end, empty level, and
  // overlapping level with 0-dur event.
  FlameChartTimelineData data;
  data.time_origin_ps = 1'000'000ULL;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "OvOp"};
  AppendCollapsedProcess(data, "Proc0", "T0", /*start_level=*/0,
                         /*level_count=*/3, /*pid=*/1);
  AppendCollapsedProcess(data, "Proc1", "T1", /*start_level=*/3,
                         /*level_count=*/1, /*pid=*/2);

  // Level 0: non-overlapping with >48-bit start overflow, >32-bit dur overflow,
  // and a dense bin run whose last event crosses b0_end. With kLargeRelPs at
  // 2^49 ps (~562,949,953 us), bw0 is ~274,877.9 us, so loop index i = 33
  // ([274000, 275000] us rel) straddles b0_end (~274,878.9 us) and exercises
  // the !last_fits_in_bin split tail.
  constexpr uint64_t kLargeRelPs = (1ULL << 49);
  constexpr uint64_t kLargeDurPs = 5'000'000'000ULL;  // > UINT32_MAX (~4.29B).
  for (int i = 0; i < 5; ++i) {
    PushPackedEvent(data, static_cast<uint64_t>(i) * 100'000'000ULL,
                    50'000'000ULL);
  }
  PushPackedEvent(data, 900'000'000ULL, 200'000'000ULL);
  // Overflow dur (> UINT32_MAX) and overflow start (> 48-bit).
  PushPackedEvent(data, 2'000'000'000ULL, kLargeDurPs);
  for (int i = 0; i < 252; ++i) {
    PushPackedEvent(
        data, 10'000'000'000ULL + static_cast<uint64_t>(i) * 8'000'000'000ULL,
        1'000'000'000ULL);
  }
  PushPackedEvent(data, kLargeRelPs, 1'000'000ULL);
  const size_t lvl0_end = data.total_events();
  // Level 1: empty level.
  // Level 2: overlapping with 0-dur event + normal events.
  for (int i = 0; i < 10; ++i) {
    PushPackedEvent(data, static_cast<uint64_t>(i) * 10'000'000ULL,
                    i == 0 ? 0ULL : 15'000'000ULL);
  }
  const size_t lvl2_end = data.total_events();
  // Level 3 (Proc1): 2 events (< 256) so negative-cache hit is triggered.
  PushPackedEvent(data, 0ULL, 1'000'000ULL);
  PushPackedEvent(data, 2'000'000ULL, 1'000'000ULL);
  const size_t lvl3_end = data.total_events();
  data.level_offsets = {0, lvl0_end, lvl0_end, lvl2_end, lvl3_end};
  data.level_stats = {
      {.min_start_ps = data.time_origin_ps,
       .max_end_ps = data.time_origin_ps + kLargeRelPs + 1'000'000ULL,
       .count = static_cast<uint32_t>(lvl0_end),
       .non_overlapping = true},
      {.min_start_ps = 0, .max_end_ps = 0, .count = 0, .non_overlapping = true},
      {.min_start_ps = data.time_origin_ps,
       .max_end_ps = data.time_origin_ps + 105'000'000ULL,
       .count = 10u,
       .non_overlapping = false},
      {.min_start_ps = data.time_origin_ps,
       .max_end_ps = data.time_origin_ps + 3'000'000ULL,
       .count = 2u,
       .non_overlapping = true},
  };
  const double max_us =
      static_cast<double>(data.time_origin_ps + kLargeRelPs) * 1e-6 + 10.0;
  LoadTimelineWithRange(timeline_, std::move(data), {1.0, max_us});

  // Lazy EnsureProcessUtilizationPyramidForRange: unbuilt -> build -> cache
  // hit; small Proc1 [3,4) -> negative cache hit in
  // `process_utilization_index_by_range_`; empty range [2,2) -> miss.
  // Total Proc0 occupancy: 5*50 + 200 + 5000 + 252*1000 + 1 + 9*15 = 257586 us.
  constexpr double kExpectedProc0OccupiedUs = 257586.0;
  std::vector<Pixel> bins;
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      0, 3, 100.0 / max_us, 100, bins));
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  const Timeline::ProcessUtilizationPyramid& proc0_pyr =
      timeline_.process_utilization_pyramids_for_test()[0];
  const std::vector<float>& proc0_bins0 = proc0_pyr.levels[0].occupied_us_bins;
  // Empty level 1 level_stats (min_start_ps=0) must not pull min_ts below 1.0.
  EXPECT_DOUBLE_EQ(proc0_pyr.levels[0].min_ts, 1.0);
  EXPECT_NEAR(SumOccupiedBinsUs(proc0_bins0), kExpectedProc0OccupiedUs, 1.0);
  // 48-bit start overflow event (kLargeRelPs, dur=1us) must land in final bin.
  EXPECT_FLOAT_EQ(proc0_bins0[2047], 1.0f);
  EXPECT_GT(proc0_bins0[1], 100.0f);
  EXPECT_GT(SumOccupiedBinsUs(bins), 0.0);
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      0, 3, 100.0 / max_us, 100, bins));
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      3, 4, 100.0 / max_us, 100, bins));
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      3, 4, 100.0 / max_us, 100, bins));
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      2, 2, 100.0 / max_us, 100, bins));
  // Trigger BuildProcessUtilizationPyramids across 2 sibling processes (when
  // !process_utilization_all_built_), then query an unbuilt subrange [0, 1)
  // (which has >=256 events) while all_built==true -> must return false without
  // building.
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), kExpectedProc0OccupiedUs,
              1.0);
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      0, 1, 100.0 / max_us, 100, bins));
  EXPECT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  // DrawUtilizationAreaChartForTest exercises process pyramid + coalesced bars.
  ImGui::NewFrame();
  timeline_.Draw();
  ImDrawList draw_list(ImGui::GetDrawListSharedData());
  draw_list._ResetForNewFrame();
  draw_list.PushClipRectFullScreen();
  timeline_.DrawUtilizationAreaChartForTest(
      0, 0, 3, 100.0 / max_us, ImVec2(0.0f, 0.0f), 20.0f, &draw_list);
  EXPECT_GT(draw_list.VtxBuffer.Size, 0);
  // Also trigger fallback path in DrawUtilizationAreaChart (Proc1 has < 256).
  timeline_.DrawUtilizationAreaChartForTest(
      2, 3, 4, 100.0 / max_us, ImVec2(0.0f, 0.0f), 20.0f, &draw_list);
  ImGui::Render();

  // Part C: Contiguous non-packed & CSR process (3,000 events > 2,048 so
  // levels[0].tiles is non-empty -> exercises AccumulateLevelUtilization on
  // both contiguous and CSR levels).
  for (const bool contiguous : {true, false}) {
    constexpr int kNumEvents = 3000;
    FlameChartTimelineData unpacked_data = MakeSingleLevelRunsData(
        "P", {{.count = kNumEvents, .step_us = 10.0, .duration_us = 5.0}});
    if (!contiguous) {
      unpacked_data.level_event_indices.reserve(kNumEvents + 1);
      for (int i = 0; i < kNumEvents; ++i) {
        if (i == kNumEvents / 2) {
          unpacked_data.level_event_indices.push_back(999999);
        }
        unpacked_data.level_event_indices.push_back(i);
      }
      unpacked_data.level_offsets = {0,
                                     unpacked_data.level_event_indices.size()};
    }
    LoadTimelineWithRange(timeline_, std::move(unpacked_data), {0.0, 30000.0});
    // Force building process pyramid without prebuilt level MIPs or
    // level_stats.
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    // Zoom in past finest MIP (2048 bins -> bw=14.6us; px_per_us=1.0 -> max=2)
    // so AccumulateLevelUtilization runs on both contiguous & CSR levels.
    timeline_.SetVisibleRange({100.0, 300.0}, /*animate=*/false);
    const std::vector<Pixel> zoomed_bins =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    EXPECT_EQ(zoomed_bins.size(), 200u);
    EXPECT_GT(zoomed_bins[0], 0.0f);
  }

  // Non-finite span (-1e308 to +1e308 -> +inf) returns nullopt.
  {
    FlameChartTimelineData inf_span =
        MakeSingleLevelRunsData("IP", {{.count = 300, .duration_us = 1.0}});
    inf_span.entry_start_times[0] = -1e308;
    inf_span.entry_start_times[299] = 1e308;
    timeline_.SetTimelineData(std::move(inf_span));
    timeline_.ensure_process_utilization_pyramids_for_test();
    EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());
  }

  // Zero-span process returns nullopt in
  // BuildProcessUtilizationPyramidForRange.
  timeline_.SetTimelineData(
      MakeSingleLevelRunsData("ZP", {{.count = 300, .start_us = 10.0}}));
  timeline_.ensure_process_utilization_pyramids_for_test();
  EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());
}

TEST_F(RealTimelineImGuiFixture,
       CompactionEdgesPaletteRefreshAndStandaloneEpochGuards) {
  // Part A: CompactTimelineDataToMipOverview early return when within budget
  // (with full_fidelity_mode disabled so budget check runs).
  FlameChartTimelineData small_data = MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 200});
  ConfigureCompactionBudget(timeline_, /*max_entries=*/10000,
                            /*max_bytes=*/100u * 1024u * 1024u);
  timeline_.SetTimelineData(std::move(small_data));
  timeline_.set_is_compacted(true);
  timeline_.CompactTimelineDataToMipOverview();
  EXPECT_FALSE(timeline_.is_compacted());

  // Part B: CompactEntryColumnsInPlace with groups.empty() & compact_name_u32_,
  // plus sparse_entry_args dropped entirely (surviving == 0), group with OOB
  // start_level, and end_level >= level_offsets.size().
  {
    FlameChartTimelineData no_grp;
    no_grp.interned_string_pool = {"", "WideOp"};
    no_grp.ReservePacked(300);
    for (int i = 0; i < 300; ++i) {
      no_grp.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                       10'000'000ULL);
      no_grp.packed_total_ps_.PushBack(i == 1 ? 1'000'000ULL : 5'000'000ULL);
      no_grp.compact_name_u32_.push_back(1u);
    }
    no_grp.sparse_entry_args[1] = {{"dropped_key", "val"}};
    no_grp.level_offsets = {0, 300};
    ConfigureCompactionBudget(timeline_, /*max_entries=*/0, /*max_bytes=*/0);
    timeline_.set_is_compacted(true);
    timeline_.SetTimelineData(std::move(no_grp));
    EXPECT_TRUE(timeline_.is_compacted());
    EXPECT_LT(timeline_.timeline_data().compact_name_u32_.size(), 300u);
    EXPECT_TRUE(timeline_.timeline_data().sparse_entry_args.empty());
  }
  {
    FlameChartTimelineData edge_grps = MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 2, .events_per_level = 300});
    // Thread 1: end_level exceeds level_offsets.size().
    edge_grps.groups[2].level_count = 99;
    // Extra thread with OOB start_level.
    edge_grps.groups.push_back(
        MakeThreadGroup("OobThread", 0, 50, 1, /*expanded=*/true, 1, 99));
    timeline_.set_is_compacted(true);
    timeline_.SetTimelineData(std::move(edge_grps));
    EXPECT_TRUE(timeline_.is_compacted());
    const FlameChartTimelineData& compacted = timeline_.timeline_data();
    ASSERT_GT(compacted.LevelEventCount(0), 0u);
    ASSERT_GT(compacted.LevelEventCount(1), 0u);
    EXPECT_EQ(compacted.GetEntryName(compacted.groups[1],
                                     compacted.LevelEventRange(0).first),
              "op");
    EXPECT_EQ(compacted.GetEntryName(compacted.groups[2],
                                     compacted.LevelEventRange(1).first),
              "op");
    // Compacted level zoomed past finest MIP exercises
    // AccumulateLevelUtilization compacted branch: event 1 ([10, 15] us) was
    // evicted by compaction, so pixel 12 is non-zero only via the compacted MIP
    // fallback.
    ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
    timeline_.SetVisibleRange({0.0, 200.0}, /*animate=*/false);
    const std::vector<Pixel> compacted_bins =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    ASSERT_EQ(compacted_bins.size(), 200u);
    EXPECT_GT(compacted_bins[12], 0.0f);
    EXPECT_GT(SumOccupiedBinsUs(compacted_bins), 60.0);
  }

  // Part C: PopulateLevelRawPrefixMaxEnds & BuildLevelMipPyramidForLevel edge
  // cases: contiguous non-monotonic level_offsets exceeding total_events and
  // CSR non-finite NaN start (both > 128 events with positive span so deleting
  // either guard flips has_pyramid to true).
  {
    FlameChartTimelineData oob_off = MakeUnpackedLevelData(200);
    oob_off.entry_total_times[5] = 7.0;
    oob_off.level_offsets = {0, 220, 200};
    timeline_.set_is_compacted(false);
    timeline_.SetTimelineData(std::move(oob_off));
    ASSERT_GE(timeline_.level_mip_pyramids_for_test().size(), 1u);
    EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
    EXPECT_DOUBLE_EQ(
        timeline_.level_mip_pyramids_for_test()[0].level_max_duration, 7.0);

    FlameChartTimelineData csr_nan = MakeUnpackedLevelData(
        200, /*step_us=*/10.0, /*duration_us=*/1.0, /*populate_csr=*/true);
    csr_nan.entry_start_times[5] = std::numeric_limits<double>::quiet_NaN();
    timeline_.SetTimelineData(std::move(csr_nan));
    ASSERT_GE(timeline_.level_mip_pyramids_for_test().size(), 1u);
    EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  }

  // Part D: gpu_mip_upload_dirty_ re-upload in both
  // ensure_level_mip_pyramid_for_test and Draw() after direct compaction.
  {
    auto configure_compacted_dirty_timeline = [&](TestTimeline& tl) {
      ConfigureCompactionBudget(tl, /*max_entries=*/0, /*max_bytes=*/0);
      tl.set_force_gpu_flame_batch_mode_for_test(true);
      tl.SetTimelineData(MakePackedProcessTimeline(
          PackedProcessSpec{.num_levels = 1, .events_per_level = 300}));
      tl.set_is_compacted(true);
      tl.CompactTimelineDataToMipOverview();
    };

    TestTimeline dirty_a(color_palette_);
    configure_compacted_dirty_timeline(dirty_a);
    dirty_a.ensure_level_mip_pyramid_for_test(0);
    EXPECT_GT(dirty_a.gpu_flame_instances_count_for_test(), 0u);

    TestTimeline dirty_b(color_palette_);
    configure_compacted_dirty_timeline(dirty_b);
    DrawFrameAndGetBatches(dirty_b);
    EXPECT_GT(dirty_b.gpu_flame_instances_count_for_test(), 0u);
  }

  // Part E: RefreshMipAndEntryColorsOnPaletteChange on lazy uncompacted level
  // (> threshold) and ReleaseTimelineEntriesPreservingState after palette bump
  // recolors both already-built and newly materialized levels and releases LUT.
  {
    const size_t op_color_slot = FindTraceColorSlot(color_palette_, "op");
    TestTimeline lazy_tl(color_palette_);
    FlameChartTimelineData lazy_data = MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 2, .events_per_level = 9000});
    ConfigureCompactionBudget(lazy_tl, /*max_entries=*/50000000,
                              /*max_bytes=*/512u * 1024u * 1024u,
                              /*full_fidelity=*/true);
    lazy_tl.set_is_compacted(false);
    lazy_tl.set_force_gpu_flame_batch_mode_for_test(true);
    lazy_tl.SetTimelineData(std::move(lazy_data));
    lazy_tl.MarkCurrentDataAsFullOverview();
    lazy_tl.ensure_level_mip_pyramid_for_test(0);
    EXPECT_GT(lazy_tl.mip_local_color_lut_capacity_for_test(), 0u);
    EXPECT_TRUE(lazy_tl.has_mip_local_color_lut_group_for_test());
    ASSERT_TRUE(color_palette_.SetTraceColor(op_color_slot, kGreen80).ok());
    DrawFrameAndGetBatches(lazy_tl);
    ASSERT_TRUE(lazy_tl.level_mip_pyramids_for_test()[0].has_pyramid);
    ASSERT_FALSE(
        lazy_tl.level_mip_pyramids_for_test()[0].levels[0].tiles.empty());
    EXPECT_EQ(lazy_tl.level_mip_pyramids_for_test()[0]
                  .levels[0]
                  .tiles[0]
                  .blended_color,
              kGreen80);

    ASSERT_TRUE(color_palette_.SetTraceColor(op_color_slot, kBlue80).ok());
    lazy_tl.PrepareForFilteredRefetch();
    lazy_tl.ReleaseTimelineEntriesPreservingState();
    EXPECT_TRUE(lazy_tl.HasSavedFullOverview());
    EXPECT_EQ(lazy_tl.mip_local_color_lut_capacity_for_test(), 0u);
    EXPECT_FALSE(lazy_tl.has_mip_local_color_lut_group_for_test());

    ASSERT_TRUE(lazy_tl.RestoreSavedFullOverview());
    ASSERT_EQ(lazy_tl.level_mip_pyramids_for_test().size(), 2u);
    for (int lvl = 0; lvl < 2; ++lvl) {
      const Timeline::LevelMipPyramid& pyr =
          lazy_tl.level_mip_pyramids_for_test()[lvl];
      ASSERT_TRUE(pyr.has_pyramid) << "lvl=" << lvl;
      ASSERT_FALSE(pyr.levels[0].tiles.empty()) << "lvl=" << lvl;
      EXPECT_EQ(pyr.levels[0].tiles[0].blended_color, kBlue80) << "lvl=" << lvl;
    }
    lazy_tl.ensure_level_mip_pyramid_for_test(-1);
    lazy_tl.ensure_level_mip_pyramid_for_test(999);
  }
}

TEST_F(RealTimelineImGuiFixture,
       PaletteChangeBeforeWithinLimitStashRecolorsBorrowedAndCompactedTiles) {
  const size_t op_color_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_color_slot, kGreen80).ok());

  ConfigureCompactionBudget(timeline_, /*max_entries=*/100,
                            /*max_bytes=*/1024u * 1024u);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 2, .events_per_level = 300}));
  timeline_.set_is_compacted(true);
  timeline_.CompactTimelineDataToMipOverview();
  ASSERT_TRUE(timeline_.level_mip_pyramids_for_test()[0].raw_events_compacted);
  timeline_.set_data_time_range({0.0, 3000.0});
  timeline_.SetVisibleRange({0.0, 3000.0}, /*animate=*/false);
  DrawFrameAndGetBatches(timeline_);
  ASSERT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);
  timeline_.MarkCurrentDataAsFullOverview();

  // Raise stash limit so the already-compacted overview fits within stash
  // limits, then mutate the palette without drawing before stashing.
  timeline_.set_max_uncompacted_overview_entries_for_test(100000);
  timeline_.set_max_uncompacted_overview_bytes_for_test(64u * 1024u * 1024u);
  EXPECT_EQ(timeline_.saved_full_overview_trace_colors_version_for_test(),
            std::nullopt);
  ASSERT_TRUE(color_palette_.SetTraceColor(op_color_slot, kBlue80).ok());
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.saved_full_overview_trace_colors_version_for_test(),
            color_palette_.GetTraceVersion());

  // Load a filtered slice whose thread matches the stashed overview so
  // BorrowOverviewMipPyramids() copies the stashed compacted tiles.
  timeline_.SetLoadedActiveTracks({{1, 2}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = MakeProcessWithThreads(
      "Process 1", /*total_levels=*/2,
      std::array<ThreadGroupSpec, 2>{{
          {.name = "Thread 0", .start_level = 0, .tid = 1},
          {.name = "Thread 1", .start_level = 1, .tid = 2},
      }});
  filtered.level_offsets = {0, 0, 0};
  timeline_.SetTimelineData(std::move(filtered));

  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 2u);
  ASSERT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_FALSE(
      timeline_.level_mip_pyramids_for_test()[0].levels[2].tiles.empty());
  EXPECT_EQ(timeline_.level_mip_pyramids_for_test()[0]
                .levels[2]
                .tiles[0]
                .blended_color,
            kBlue80);
  // Restoring must re-upload static GPU instances because pre-stash palette
  // refresh cleared `gpu_flame_instances_` and set
  // `stashed_gpu_instances_dirty`.
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);
}

TEST_F(RealTimelineImGuiFixture,
       TryDrawMipTilesForLevelPassesGroupToDrawEventTextOnly) {
  auto render_and_count_text_vtx = [&](bool empty_local_name) -> int {
    TestTimeline tl(color_palette_);
    FlameChartTimelineData data;
    data.interned_string_pool = {"", "WideStaticMipOp"};
    // Non-contiguous CSR layout with empty entry_levels: EntryNameId(size_t)
    // returns 0 ("") when group is nullptr, while EntryNameId(*group, size_t)
    // resolves "WideStaticMipOp".
    constexpr int kEvents = 5000;
    data.ReservePacked(kEvents);
    data.level_event_indices.reserve(kEvents);
    for (int i = 0; i < kEvents; ++i) {
      const uint64_t dur_ps =
          (i == 0) ? 1'000'000'000ULL : 1'000'000ULL;  // Event 0 = 1000 us.
      const uint64_t start_ps =
          (i == 0)
              ? 0ULL
              : (1'000'000'000ULL + static_cast<uint64_t>(i) * 2'000'000ULL);
      data.packed_start_ps_.PushBack(start_ps);
      data.packed_total_ps_.PushBack(dur_ps);
      data.compact_name_u16_.push_back(0u);
      data.level_event_indices.push_back(i);
    }
    data.level_offsets = {0, kEvents};
    data.groups = MakeSingleThreadProcessGroups(
        "StaticGpuTextThread", /*level_count=*/1, /*wide_name_ids=*/false,
        /*local_name_ids=*/{empty_local_name ? 0u : 1u});

    tl.set_force_gpu_flame_batch_mode_for_test(true);
    tl.SetTimelineData(std::move(data));
    tl.set_data_time_range({0.0, 11200.0});
    tl.SetVisibleRange({0.0, 11200.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& batches =
        DrawFrameAndGetBatches(tl);
    EXPECT_FALSE(batches.empty());
    if (!batches.empty()) {
      EXPECT_FALSE(batches[0].is_dynamic);
    }
    const ImDrawData* draw_data = ImGui::GetDrawData();
    return draw_data != nullptr ? draw_data->TotalVtxCount : 0;
  };

  const int vtx_empty_name = render_and_count_text_vtx(true);
  const int vtx_named = render_and_count_text_vtx(false);
  EXPECT_GT(vtx_named, vtx_empty_name);
}

TEST_F(RealTimelineImGuiFixture,
       StashCompactionSkipsEagerGpuUploadAndBuildsMediumLevelsOnce) {
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "op"};
  constexpr int kLevel0Events = 17000;
  constexpr int kLevel1Events = 90;  // In [64, 128] coarse-downscale band.
  data.ReservePacked(kLevel0Events + kLevel1Events);
  data.groups = MakeProcessWithThreads("Device 0", /*total_levels=*/2,
                                       std::array<ThreadGroupSpec, 2>{{
                                           {.name = "Thread 0",
                                            .start_level = 0,
                                            .tid = 1,
                                            .local_name_ids = {1u},
                                            .name_offset = 0},
                                           {.name = "Thread 1",
                                            .start_level = 1,
                                            .tid = 2,
                                            .local_name_ids = {1u},
                                            .name_offset = kLevel0Events},
                                       }});
  data.level_offsets = {0, kLevel0Events, kLevel0Events + kLevel1Events};
  AppendUniformPackedEvents(data, kLevel0Events, /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/2'000'000ULL, /*compact_u16_lid=*/0u);
  AppendUniformPackedEvents(data, kLevel1Events, /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/2'000'000ULL, /*compact_u16_lid=*/0u);

  ConfigureCompactionBudget(timeline_, /*max_entries=*/100000,
                            /*max_bytes=*/64u * 1024u * 1024u);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.SetTimelineData(std::move(data));
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);

  // Trigger kStashSnapshot compaction with both levels unbuilt (byte budget
  // forces compacting all eligible levels including the 90-event level).
  timeline_.set_max_uncompacted_overview_entries_for_test(1000);
  timeline_.set_max_uncompacted_overview_bytes_for_test(1);
  timeline_.set_is_compacted(true);
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  EXPECT_EQ(timeline_.gpu_flame_instances_count_for_test(), 0u);
  EXPECT_EQ(timeline_.mip_local_color_lut_capacity_for_test(), 0u);
  EXPECT_FALSE(timeline_.has_mip_local_color_lut_group_for_test());

  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 2u);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[0].raw_events_compacted);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[1].has_pyramid);
  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[1].raw_events_compacted);
  EXPECT_NEAR(timeline_.level_mip_pyramids_for_test()[1].levels[2].bin_width_us,
              892.0 / 45.0, 1e-6);
  EXPECT_GT(timeline_.gpu_flame_instances_count_for_test(), 0u);
}

TEST_F(MockTimelineImGuiFixture,
       PackedFastPathMatchesFallbackOnBuriedAndPostGapEventsInNextBin0) {
  // Span = 20480 us -> bin0 width = 10 us, bin1 width = 40 us.
  // bin0=0: [0, 16] (dur=16); bin0=1: [10, 14] (buried) + [18, 22] (post-gap).
  // Exact union duration in bin1=0 ([0, 40)) is |[0, 16] U [18, 22]| = 20.0 us.
  constexpr int kTailEvents = 2046;
  constexpr int kTotalEvents = 3 + kTailEvents;
  FlameChartTimelineData packed;
  FlameChartTimelineData unpacked;
  packed.interned_string_pool = {"", "OpA"};
  unpacked.interned_string_pool = packed.interned_string_pool;
  packed.ReservePacked(kTotalEvents);
  packed.level_offsets = {0, kTotalEvents};
  unpacked.level_offsets = {0, kTotalEvents};

  auto push_event = [&](uint64_t start_us, uint64_t dur_us, int idx) {
    packed.packed_start_ps_.PushBack(start_us * 1'000'000ULL);
    packed.packed_total_ps_.PushBack(dur_us * 1'000'000ULL);
    packed.compact_name_u16_.push_back(0u);
    unpacked.entry_levels.push_back(0);
    unpacked.entry_start_times.push_back(static_cast<double>(start_us));
    unpacked.entry_total_times.push_back(static_cast<double>(dur_us));
    unpacked.entry_name_indices.push_back(1u);
    unpacked.level_event_indices.push_back(idx);
  };

  push_event(0, 16, 0);
  push_event(10, 4, 1);
  push_event(18, 4, 2);
  push_event(40, 1, 3);
  push_event(45, 1, 4);
  for (int i = 1; i < 2045; ++i) {
    const uint64_t start_us = 40ULL + static_cast<uint64_t>(i) * 10ULL;
    const uint64_t dur_us = (i == 2044) ? 0ULL : 1ULL;
    push_event(start_us, dur_us, 4 + i);
  }
  packed.groups = MakeSingleThreadProcessGroups(
      "OverlapBinThread", /*level_count=*/1, /*wide_name_ids=*/false,
      /*local_name_ids=*/{1u});
  unpacked.groups = packed.groups;

  timeline_.SetTimelineData(std::move(packed));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid packed_pyr =
      timeline_.level_mip_pyramids_for_test()[0];

  timeline_.SetTimelineData(std::move(unpacked));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid unpacked_pyr =
      timeline_.level_mip_pyramids_for_test()[0];

  ASSERT_TRUE(packed_pyr.has_pyramid);
  ASSERT_GE(packed_pyr.levels[0].tiles.size(), 2u);
  EXPECT_EQ(packed_pyr.levels[0].tiles[0].count, 1u);
  EXPECT_EQ(packed_pyr.levels[0].tiles[1].count, 2u);
  ASSERT_FALSE(packed_pyr.levels[1].tiles.empty());
  EXPECT_EQ(packed_pyr.levels[1].tiles[0].count, 3u);
  EXPECT_NEAR(packed_pyr.levels[1].tiles[0].total_occupied_dur, 20.0f, 1e-4f);
  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    const Timeline::LevelMipLevel& actual = packed_pyr.levels[m];
    const Timeline::LevelMipLevel& expected = unpacked_pyr.levels[m];
    ASSERT_EQ(actual.tiles.size(), expected.tiles.size()) << "m=" << m;
    for (size_t t = 0; t < expected.tiles.size(); ++t) {
      EXPECT_NEAR(actual.tiles[t].total_occupied_dur,
                  expected.tiles[t].total_occupied_dur, 1e-4f)
          << "m=" << m << " tile=" << t;
    }
  }
}

TEST_F(MockTimelineImGuiFixture,
       AccumulateNonOverlappingHandlesMaxUint16LidFallback) {
  constexpr int kNumEvents = 2500;
  // lid == 65535 on both stride == 1 and stride > 1 (run_len >= 128) runs must
  // resolve via fallback_color_fn rather than matching prev_lid or indexing
  // local_color_lut out of bounds, while valid lid == 0 resolves via LUT.
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "KnownOp"};
  data.ReservePacked(kNumEvents);
  for (int i = 0; i < kNumEvents; ++i) {
    uint64_t start_ps = 0;
    uint16_t lid = 0u;
    if (i < 200) {
      // Cluster 200 events into bin0=0 (stride > 1) with OOB lid == 65535.
      start_ps = static_cast<uint64_t>(i) * 1000ULL;
      lid = std::numeric_limits<uint16_t>::max();
    } else if (i < 400) {
      // Cluster 200 events into bin0=20 (stride > 1) with valid lid == 0.
      start_ps = 2'000'000'000ULL + static_cast<uint64_t>(i - 200) * 1000ULL;
      lid = 0u;
    } else {
      // Spread remaining events across the rest of [0, 200000us] (stride == 1).
      start_ps =
          4'000'000'000ULL + static_cast<uint64_t>(i - 400) * 90'000'000ULL;
      lid = std::numeric_limits<uint16_t>::max();
    }
    data.packed_start_ps_.PushBack(start_ps);
    data.packed_total_ps_.PushBack(500ULL);
    data.compact_name_u16_.push_back(lid);
  }
  const uint64_t last_end_ps =
      4'000'000'000ULL +
      static_cast<uint64_t>(kNumEvents - 401) * 90'000'000ULL + 500ULL;
  data.level_offsets = {0, kNumEvents};
  data.level_stats = {{
      .min_start_ps = 0,
      .max_end_ps = last_end_ps,
      .max_dur_ps = 500ULL,
      .count = kNumEvents,
      .non_overlapping = true,
  }};
  data.groups = MakeSingleThreadProcessGroups("MaxLidThread", /*level_count=*/1,
                                              /*wide_name_ids=*/false,
                                              /*local_name_ids=*/{1u});
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid& pyr =
      timeline_.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr.has_pyramid);
  ASSERT_GE(pyr.levels[0].tiles.size(), 3u);
  const ImU32 expected_fallback =
      GetColorForId("", color_palette_.GetTraceColors());
  const ImU32 expected_known =
      GetColorForId("KnownOp", color_palette_.GetTraceColors());
  EXPECT_NE(expected_fallback, IM_COL32(0, 0, 0, 255));
  EXPECT_EQ(pyr.levels[0].tiles[0].count, 200u);
  EXPECT_EQ(pyr.levels[0].tiles[0].blended_color, expected_fallback);
  EXPECT_EQ(pyr.levels[0].tiles[1].count, 200u);
  EXPECT_NE(pyr.levels[0].tiles[1].blended_color, expected_fallback);
  for (const int shift :
       {IM_COL32_R_SHIFT, IM_COL32_G_SHIFT, IM_COL32_B_SHIFT}) {
    EXPECT_NEAR(ColorChannel(pyr.levels[0].tiles[1].blended_color, shift),
                ColorChannel(expected_known, shift), 1)
        << "shift=" << shift;
  }
  EXPECT_EQ(pyr.levels[0].tiles[2].blended_color, expected_fallback);
}

TEST_F(RealTimelineImGuiFixture, TimelineEmptyUploadAndOobLevelDrawGuards) {
  // Fresh Timeline before SetTimelineData and after SetTimelineData({}) exits
  // UploadGpuFlameInstances() cleanly on max_cap == 0.
  TestTimeline fresh_tl(color_palette_);
  fresh_tl.set_force_gpu_flame_batch_mode_for_test(true);
  DrawFrameAndGetBatches(fresh_tl);
  EXPECT_EQ(fresh_tl.gpu_flame_instances_count_for_test(), 0u);
  fresh_tl.SetTimelineData({});
  DrawFrameAndGetBatches(fresh_tl);
  EXPECT_EQ(fresh_tl.gpu_flame_instances_count_for_test(), 0u);

  // DrawEventsForLevel with negative and out-of-range global levels skips MIP
  // building/drawing cleanly.
  MockTimeline mock_tl(color_palette_);
  FlameChartTimelineData data = MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 200});
  mock_tl.SetTimelineData(std::move(data));
  mock_tl.set_data_time_range({0.0, 2000.0});
  mock_tl.SetVisibleRange({0.0, 2000.0}, /*animate=*/false);
  WithHostWindow("OobDrawHost", [&](ImDrawList* draw_list) {
    const int sample_idx = 0;
    const int vtx_before_neg = draw_list->VtxBuffer.Size;
    DrawLevelBase(mock_tl, /*group_index=*/1, /*event_indices=*/{},
                  /*px_per_time_unit=*/0.5, /*level_in_group=*/-1,
                  /*max_x=*/1000.0f);
    EXPECT_EQ(draw_list->VtxBuffer.Size, vtx_before_neg);

    const int vtx_before_oob = draw_list->VtxBuffer.Size;
    DrawLevelBase(mock_tl, /*group_index=*/1,
                  absl::MakeConstSpan(&sample_idx, 1),
                  /*px_per_time_unit=*/0.5, /*level_in_group=*/5,
                  /*max_x=*/1000.0f);
    // Out-of-range positive level skips MIP lookup and falls back to raw draw.
    EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before_oob);
    EXPECT_EQ(mock_tl.level_mip_pyramids_for_test().size(), 1u);

    // Out-of-range positive global_level (>= level_mip_pyramids_.size()) via
    // entry_levels fallback skips EnsureLevelMipPyramid and draws raw event.
    MockTimeline oob_lvl_tl(color_palette_);
    FlameChartTimelineData oob_lvl_data = MakeUnpackedLevelData(
        /*count=*/1, /*step_us=*/10.0, /*duration_us=*/10.0,
        /*populate_csr=*/false, /*name=*/"OobLevelOp");
    oob_lvl_data.entry_levels = {5};
    oob_lvl_tl.SetTimelineData(std::move(oob_lvl_data));
    oob_lvl_tl.set_data_time_range({0.0, 100.0});
    oob_lvl_tl.SetVisibleRange({0.0, 100.0}, /*animate=*/false);
    const int vtx_before_raw = draw_list->VtxBuffer.Size;
    DrawLevelBase(oob_lvl_tl, /*group_index=*/-1,
                  absl::MakeConstSpan(&sample_idx, 1),
                  /*px_per_time_unit=*/1.0, /*level_in_group=*/0,
                  /*max_x=*/100.0f);
    EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before_raw);
    EXPECT_EQ(oob_lvl_tl.level_mip_pyramids_for_test().size(), 1u);
    EXPECT_FALSE(oob_lvl_tl.level_mip_pyramids_for_test()[0].has_pyramid);
  });
}

TEST(MipOverflowCursorHelpersTest,
     AdvanceLaggingCursorsAndGuardMissingOverflowEntries) {
  constexpr uint64_t kEscStart = PackedUint48Column::kEscapeSentinel;
  constexpr uint32_t kEscDur = EscapeCodedPsColumn::kEscapeSentinel;
  constexpr std::array<PackedUint48Column::OverflowEntry, 2> kStartOv = {{
      {.index = 2, .rel_ps = (1ULL << 48) + 100ULL},
      {.index = 7, .rel_ps = (1ULL << 48) + 700ULL},
  }};
  constexpr std::array<EscapeCodedPsColumn::OverflowEntry, 2> kDurOv = {{
      {.index = 3, .duration_ps = 5'000'000'000ULL},
      {.index = 8, .duration_ps = 9'000'000'000ULL},
  }};
  const PackedUint48Column::OverflowEntry* const start_end =
      kStartOv.data() + kStartOv.size();
  const EscapeCodedPsColumn::OverflowEntry* const dur_end =
      kDurOv.data() + kDurOv.size();

  // NextOverflowFreePageEnd advances lagging cursors without uint32 underflow.
  const PackedUint48Column::OverflowEntry* it_s = kStartOv.data();
  const EscapeCodedPsColumn::OverflowEntry* it_d = kDurOv.data();
  EXPECT_EQ(
      internal::NextOverflowFreePageEnd(5, 0, 16, kStartOv, kDurOv, it_s, it_d),
      2u);
  ASSERT_NE(it_s, start_end);
  EXPECT_EQ(it_s->index, 7u);
  ASSERT_NE(it_d, dur_end);
  EXPECT_EQ(it_d->index, 8u);
  EXPECT_EQ(internal::NextOverflowFreePageEnd(10, 0, 16, kStartOv, kDurOv, it_s,
                                              it_d),
            6u);
  EXPECT_EQ(it_s, start_end);
  EXPECT_EQ(it_d, dur_end);

  // ReadEventRelPs / ReadEventDurPs: inline hit, missing entry before next,
  // lagging sequential advance, and missing entry at end().
  constexpr std::array<uint32_t, 2> kLo = {1234u, 0xFFFFFFFFU};
  constexpr std::array<uint16_t, 2> kHi = {0u, 0xFFFFU};
  it_s = kStartOv.data();
  EXPECT_EQ(
      internal::ReadEventRelPs(kLo.data(), kHi.data(), 0, 0, kStartOv, it_s),
      1234ULL);
  EXPECT_EQ(
      internal::ReadEventRelPs(kLo.data(), kHi.data(), 1, 5, kStartOv, it_s),
      kEscStart);
  ASSERT_NE(it_s, start_end);
  EXPECT_EQ(it_s->index, 7u);
  it_s = kStartOv.data();
  EXPECT_EQ(
      internal::ReadEventRelPs(kLo.data(), kHi.data(), 1, 7, kStartOv, it_s),
      (1ULL << 48) + 700ULL);
  EXPECT_EQ(it_s, start_end);
  EXPECT_EQ(
      internal::ReadEventRelPs(kLo.data(), kHi.data(), 1, 9, kStartOv, it_s),
      kEscStart);

  constexpr std::array<uint32_t, 2> kDur = {4200u, kEscDur};
  it_d = kDurOv.data();
  EXPECT_EQ(internal::ReadEventDurPs(kDur.data(), 0, 0, kDurOv, it_d), 4200ULL);
  EXPECT_EQ(internal::ReadEventDurPs(kDur.data(), 1, 5, kDurOv, it_d),
            static_cast<uint64_t>(kEscDur));
  ASSERT_NE(it_d, dur_end);
  EXPECT_EQ(it_d->index, 8u);
  it_d = kDurOv.data();
  EXPECT_EQ(internal::ReadEventDurPs(kDur.data(), 1, 8, kDurOv, it_d),
            9'000'000'000ULL);
  EXPECT_EQ(it_d, dur_end);
  EXPECT_EQ(internal::ReadEventDurPs(kDur.data(), 1, 9, kDurOv, it_d),
            static_cast<uint64_t>(kEscDur));
}

TEST(CanUseCompactGroupNamesTest, ValidatesColorsAndStartLevelBounds) {
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "Op"};
  data.level_offsets = {0, 10};
  Group grp = MakeThreadGroup("Leaf", /*parent_index=*/-1, /*start_level=*/0,
                              /*level_count=*/1, /*expanded=*/true, 1, 1);
  grp.local_name_ids = {1u};
  constexpr std::array<ImU32, 2> kColors = {kRed80, kGreen80};

  EXPECT_TRUE(internal::CanUseCompactGroupNames(
      data, &grp, /*trace_colors_match=*/true, kColors));
  EXPECT_FALSE(internal::CanUseCompactGroupNames(
      data, &grp, /*trace_colors_match=*/true, {}));
  grp.start_level = -1;
  EXPECT_FALSE(internal::CanUseCompactGroupNames(
      data, &grp, /*trace_colors_match=*/true, kColors));
  grp.start_level = 2;
  EXPECT_FALSE(internal::CanUseCompactGroupNames(
      data, &grp, /*trace_colors_match=*/true, kColors));
}

TEST_F(RealTimelineImGuiFixture,
       EnsureMipLocalColorLutValidatesInputsAndCacheKey) {
  const size_t slot_a = FindTraceColorSlot(color_palette_, "OpA");
  const size_t slot_b = FindTraceColorSlot(color_palette_, "OpB");
  ASSERT_NE(slot_a, slot_b);
  ASSERT_TRUE(color_palette_.SetTraceColor(slot_a, kGreen80).ok());
  ASSERT_TRUE(color_palette_.SetTraceColor(slot_b, kRed80).ok());

  TestTimeline tl(color_palette_);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "OpA", "OpB"};
  tl.SetTimelineData(std::move(data));

  Group empty_grp = MakeThreadGroup("Empty", -1, 0, 1, true, 1, 1);
  Group grp = MakeThreadGroup("Leaf", -1, 0, 1, true, 1, 1);
  grp.local_name_ids = {1u};

  EXPECT_TRUE(
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/false,
                                             /*wide_names=*/false, &grp)
          .empty());
  EXPECT_TRUE(
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/true, &grp)
          .empty());
  EXPECT_TRUE(
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, nullptr)
          .empty());
  EXPECT_TRUE(
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &empty_grp)
          .empty());
  EXPECT_FALSE(tl.has_mip_local_color_lut_group_for_test());

  const absl::Span<const ImU32> first =
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &grp);
  ASSERT_EQ(first.size(), 1u);
  EXPECT_EQ(first[0], kGreen80);

  // Cache hit when group pointer, palette version, and size all match.
  const absl::Span<const ImU32> hit =
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &grp);
  ASSERT_EQ(hit.size(), 1u);
  EXPECT_EQ(hit[0], kGreen80);

  // Changing palette version invalidates the cache even with identical pointer
  // and local_name_ids size.
  grp.local_name_ids[0] = 2u;
  const size_t unrelated_slot = (slot_a != 0 && slot_b != 0)   ? 0u
                                : (slot_a != 1 && slot_b != 1) ? 1u
                                                               : 2u;
  ASSERT_TRUE(color_palette_.SetTraceColor(unrelated_slot, kBlue80).ok());
  const absl::Span<const ImU32> after_palette_bump =
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &grp);
  ASSERT_EQ(after_palette_bump.size(), 1u);
  EXPECT_EQ(after_palette_bump[0], kRed80);

  // Changing local_name_ids.size() invalidates the cache even with identical
  // pointer and palette version.
  grp.local_name_ids.push_back(1u);
  const absl::Span<const ImU32> after_resize =
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &grp);
  ASSERT_EQ(after_resize.size(), 2u);
  EXPECT_EQ(after_resize[0], kRed80);
  EXPECT_EQ(after_resize[1], kGreen80);

  // Calling with an empty local_name_ids group returns empty without
  // overwriting or evicting the cached LUT entry.
  EXPECT_TRUE(
      tl.ensure_mip_local_color_lut_for_test(/*can_use_group_names=*/true,
                                             /*wide_names=*/false, &empty_grp)
          .empty());
  EXPECT_TRUE(tl.has_mip_local_color_lut_group_for_test());
  ASSERT_GT(tl.mip_local_color_lut_capacity_for_test(), 0u);

  // ResetForNewDataset releases cached LUT capacity and clears the group key.
  tl.ResetForNewDataset();
  EXPECT_EQ(tl.mip_local_color_lut_capacity_for_test(), 0u);
  EXPECT_FALSE(tl.has_mip_local_color_lut_group_for_test());
}

TEST_F(MockTimelineImGuiFixture,
       PackedFastPathHandlesOverflowEntriesAndMultiLevelLutReuse) {
  constexpr int kPerLvl = 2100;
  constexpr uint64_t kOvDurPs = 5'000'000'000ULL;
  constexpr uint64_t kOvStartBasePs = (1ULL << 48) + 1'000'000ULL;
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "OvOp", "InlineOp"};
  data.ReservePacked(kPerLvl * 2);
  data.level_offsets = {0, kPerLvl, kPerLvl * 2};
  data.level_stats.resize(2);
  uint64_t expected_lvl1_max_end_ps = 0;
  for (int lvl = 0; lvl < 2; ++lvl) {
    uint64_t cur_ps = 0;
    for (int i = 0; i < kPerLvl; ++i) {
      uint64_t dur_ps = 1'000'000ULL;
      if (i == 0 || i == 1) {
        dur_ps = kOvDurPs;
      } else if (lvl == 1 && i == kPerLvl - 3) {
        cur_ps = kOvStartBasePs;
      } else if (lvl == 1 && i == kPerLvl - 2) {
        cur_ps = kOvStartBasePs + 10'000'000ULL;
      }
      data.packed_start_ps_.PushBack(cur_ps);
      data.packed_total_ps_.PushBack(dur_ps);
      data.compact_name_u16_.push_back(static_cast<uint16_t>(i & 1));
      cur_ps += dur_ps + 1'000'000ULL;
    }
    if (lvl == 1) {
      expected_lvl1_max_end_ps = cur_ps - 1'000'000ULL;
    }
    data.level_stats[lvl] = FlameChartTimelineData::LevelStats{
        .min_start_ps = 0,
        .max_end_ps = cur_ps,
        .max_dur_ps = kOvDurPs,
        .count = kPerLvl,
        .non_overlapping = true,
    };
  }
  data.groups = MakeSingleThreadProcessGroups(
      "MultiLvlOvThread", /*level_count=*/2, /*wide_name_ids=*/false,
      /*local_name_ids=*/{1u, 2u});
  timeline_.SetTimelineData(std::move(data));
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test().size(), 2u);
  const Timeline::LevelMipPyramid& pyr0 =
      timeline_.level_mip_pyramids_for_test()[0];
  const Timeline::LevelMipPyramid& pyr1 =
      timeline_.level_mip_pyramids_for_test()[1];
  ASSERT_TRUE(pyr0.has_pyramid);
  ASSERT_TRUE(pyr1.has_pyramid);
  EXPECT_NEAR(pyr0.level_max_duration, 5000.0, 1e-3);
  EXPECT_NEAR(pyr1.level_max_duration, 5000.0, 1e-3);
  EXPECT_NEAR(pyr1.levels[0].tiles.back().max_end,
              static_cast<double>(expected_lvl1_max_end_ps) * 1e-6, 1.0);
  EXPECT_EQ(pyr0.levels[0].tiles[0].dominant_event_index, 0);
  EXPECT_EQ(pyr1.levels[0].tiles[0].dominant_event_index, kPerLvl);
  EXPECT_NE(pyr0.levels[0].tiles[0].blended_color, 0u);
  EXPECT_NE(pyr1.levels[0].tiles[0].blended_color, 0u);
  EXPECT_NE(pyr1.levels[0].tiles.back().blended_color, 0u);
}

TEST_F(MockTimelineImGuiFixture,
       PackedFastPathCrossPageNonOverlappingAndGallopBoundary) {
  // Cross-page non-overlapping batch (> 65536 events) with wide names and a
  // stride > 1 run where non-dominant events have dur=0.
  {
    constexpr int kEvents = 66000;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", "WideA", "WideB"};
    data.ReservePacked(kEvents);
    data.level_offsets = {0, kEvents};
    for (int i = 0; i < kEvents; ++i) {
      uint64_t rel_ps = 0;
      uint64_t dur_ps = 0;
      if (i < 65600) {
        rel_ps = static_cast<uint64_t>(i) * 1000ULL;
        dur_ps = (i == 65540) ? 500ULL : 0ULL;
      } else {
        const int tail = i - 65600;
        rel_ps = 100'000'000ULL + static_cast<uint64_t>(tail) * 512'000'000ULL;
        dur_ps = 1'000'000ULL;
      }
      data.packed_start_ps_.PushBack(rel_ps);
      data.packed_total_ps_.PushBack(dur_ps);
      data.compact_name_u32_.push_back(1u + static_cast<uint32_t>(i & 1));
    }
    data.level_stats = {{
        .min_start_ps = 0,
        .max_end_ps = 206'000'000'000ULL,
        .max_dur_ps = 1'000'000ULL,
        .count = kEvents,
        .non_overlapping = true,
    }};
    data.groups = MakeSingleThreadProcessGroups(
        "CrossPageWideThread", /*level_count=*/1, /*wide_name_ids=*/true);
    timeline_.SetTimelineData(std::move(data));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    EXPECT_EQ(pyr.levels[0].tiles[0].count, 65600u);
    EXPECT_NEAR(pyr.levels[0].tiles[0].total_occupied_dur, 0.0005f, 1e-6f);
    EXPECT_EQ(pyr.levels[0].tiles[0].dominant_event_index, 65540);
  }

  // Fallback color lookup inside stride > 1 non-overlapping run with empty
  // groups plus galloping overshoot near page end.
  {
    constexpr int kEvents = 2050;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", "NoGroupOp"};
    data.ReservePacked(kEvents);
    data.level_offsets = {0, kEvents};
    for (int i = 0; i < kEvents; ++i) {
      const uint64_t rel_ps = (i < kEvents - 1)
                                  ? static_cast<uint64_t>(i) * 1000ULL
                                  : 20'480'000'000ULL;
      data.packed_start_ps_.PushBack(rel_ps);
      data.packed_total_ps_.PushBack(500ULL);
      data.compact_name_u32_.push_back(1u);
    }
    data.level_stats = {{
        .min_start_ps = 0,
        .max_end_ps = 20'480'000'500ULL,
        .max_dur_ps = 500ULL,
        .count = kEvents,
        .non_overlapping = true,
    }};
    timeline_.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    EXPECT_EQ(pyr.levels[0].tiles[0].count, 2049u);
    EXPECT_NEAR(pyr.levels[0].tiles[0].total_occupied_dur, 2049.0f * 0.0005f,
                1e-4f);
    EXPECT_EQ(pyr.levels[0].tiles[0].blended_color,
              GetColorForId("NoGroupOp", color_palette_.GetTraceColors()));
  }
}

TEST_F(MockTimelineImGuiFixture,
       PackedFastPathHandlesTinySpanAndUnsortedSameBinEvents) {
  // ComputeSafeBinEndRelPs <= origin_ps and stale level_stats.non_overlapping
  // on non-monotonic ends.
  {
    constexpr int kEvents = 2100;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = false;
    data.time_origin_ps = 1'000'000'000'000ULL;
    data.interned_string_pool = {"", "TinySpanOp"};
    data.ReservePacked(kEvents);
    data.level_offsets = {0, kEvents};
    for (int i = 0; i < kEvents; ++i) {
      uint64_t rel_ps = static_cast<uint64_t>(i % 10);
      uint64_t dur_ps = (i == 0) ? 10ULL : 1ULL;
      if (i == 0) rel_ps = 5;
      if (i == 1) rel_ps = 2;
      if (i == 2) rel_ps = 3;
      if (i == kEvents - 1) rel_ps = 10;
      data.packed_start_ps_.PushBack(rel_ps);
      data.packed_total_ps_.PushBack(dur_ps);
      data.compact_name_u16_.push_back(0u);
    }
    data.level_stats = {{
        .min_start_ps = data.time_origin_ps,
        .max_end_ps = data.time_origin_ps + 20,
        .max_dur_ps = 10,
        .count = kEvents,
        .non_overlapping = true,
    }};
    data.groups = MakeSingleThreadProcessGroups(
        "TinySpanThread", /*level_count=*/1, /*wide_name_ids=*/false,
        /*local_name_ids=*/{1u});
    timeline_.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    EXPECT_FALSE(pyr.raw_prefix_max_ends.empty());
    uint32_t total_tile_events = 0;
    for (const Timeline::LevelMipTile& tile : pyr.levels[0].tiles) {
      total_tile_events += tile.count;
    }
    EXPECT_EQ(total_tile_events, static_cast<uint32_t>(kEvents));
  }

  // Unsorted out-of-order events ([5, 7] followed by [2, 3]) landing in the
  // SAME bin0=0 (`bin0 == batch_bin0 && rel_ps < batch_prev_rel_ps`) flush and
  // re-merge cleanly, matching BuildMipPyramidFallback's streaming sweep
  // (retaining the initial event's min_start=5.0, max_end=7.0, and
  // total_occupied_dur=2.0 because [2, 3] ends before prev_end=7.0).
  {
    constexpr int kEvents = 2050;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = false;
    data.interned_string_pool = {"", "UnsortedSameBinOp"};
    data.ReservePacked(kEvents);
    data.level_offsets = {0, kEvents};
    PushPackedEvent(data, 5'000'000ULL, 2'000'000ULL, 0u);
    PushPackedEvent(data, 2'000'000ULL, 1'000'000ULL, 0u);
    AppendUniformPackedEvents(data, kEvents - 2, /*start_ps=*/20'000'000ULL,
                              /*step_ps=*/10'000'000ULL,
                              /*dur_ps=*/1'000'000ULL, /*compact_u16_lid=*/0u);
    data.groups =
        MakeSingleThreadProcessGroups("UnsortedBinThread", 1, false, {1u});
    timeline_.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    ASSERT_FALSE(pyr.levels[0].tiles.empty());
    const Timeline::LevelMipTile& bin0_tile = pyr.levels[0].tiles[0];
    EXPECT_EQ(bin0_tile.count, 2u);
    EXPECT_DOUBLE_EQ(bin0_tile.min_start, 5.0);
    EXPECT_DOUBLE_EQ(bin0_tile.max_end, 7.0);
    EXPECT_NEAR(bin0_tile.total_occupied_dur, 2.0f, 1e-4f);
    EXPECT_EQ(bin0_tile.dominant_event_index, 0);
  }
}

TEST_F(MockTimelineImGuiFixture,
       PackedFastPathCompactNameAndColumnFallbacksPreserveColors) {
  struct FallbackCase {
    const char* label;
    size_t check_level;
    const char* expected_name;
    void (*mutate)(FlameChartTimelineData&);
  };
  constexpr std::array<FallbackCase, 9> kFallbackCases = {{
      {"empty_interned_pool", 0, "RawName",
       [](FlameChartTimelineData& d) {
         d.interned_string_pool.clear();
         d.entry_names.assign(2100, "RawName");
         d.groups =
             MakeSingleThreadProcessGroups("RawNameThread", 1, false, {1u});
       }},
      {"counter_group", 0, "",
       [](FlameChartTimelineData& d) {
         d.groups = {{.type = Group::Type::kCounter,
                      .name = "Counter0",
                      .start_level = 0,
                      .level_count = 1}};
       }},
      {"parent_has_children", 0, "",
       [](FlameChartTimelineData& d) {
         Group proc =
             MakeProcessGroup("ParentOnly", 0, 1, /*expanded=*/true, 1);
         proc.has_children = true;
         d.groups = {std::move(proc)};
       }},
      {"non_empty_child_indices", 0, "",
       [](FlameChartTimelineData& d) {
         Group g = MakeThreadGroup("HasChildIdx", -1, 0, 1, true, 1, 1);
         g.has_children = false;
         g.child_indices = {99};
         g.local_name_ids = {1u};
         d.groups = {std::move(g)};
       }},
      {"empty_local_name_ids", 0, "",
       [](FlameChartTimelineData& d) {
         d.groups =
             MakeSingleThreadProcessGroups("EmptyLocalIds", 1, false, {});
       }},
      {"truncated_u16", 0, "",
       [](FlameChartTimelineData& d) {
         d.groups = MakeSingleThreadProcessGroups("TruncU16", 1, false, {1u});
       }},
      {"truncated_u32", 0, "",
       [](FlameChartTimelineData& d) {
         d.groups = MakeSingleThreadProcessGroups("TruncU32", 1, true, {});
       }},
      {"non_monotonic_group_offset", 1, "",
       [](FlameChartTimelineData& d) {
         d.level_offsets = {5, 0, 2100};
         for (int i = 0; i < 2100; ++i) d.compact_name_u16_.push_back(0u);
         d.groups =
             MakeSingleThreadProcessGroups("NonMonoOffset", 2, false, {1u});
       }},
      {"half_packed_missing_total", 0, "",
       [](FlameChartTimelineData& d) {
         d.packed_total_ps_.release();
         d.entry_total_times.assign(2100, 5.0);
         d.groups = MakeSingleThreadProcessGroups("HalfPacked", 1, false, {1u});
       }},
  }};
  for (const FallbackCase& tc : kFallbackCases) {
    FlameChartTimelineData d;
    d.all_levels_start_sorted = true;
    d.interned_string_pool = {"", "Op"};
    d.ReservePacked(2100);
    AppendUniformPackedEvents(d, 2100, /*start_ps=*/0ULL,
                              /*step_ps=*/10'000'000ULL,
                              /*dur_ps=*/5'000'000ULL);
    d.level_offsets = {0, 2100};
    tc.mutate(d);
    timeline_.SetTimelineData(std::move(d));
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[tc.check_level];
    ASSERT_TRUE(pyr.has_pyramid) << tc.label;
    EXPECT_DOUBLE_EQ(pyr.level_max_duration, 5.0) << tc.label;
    ASSERT_FALSE(pyr.levels[0].tiles.empty()) << tc.label;
    EXPECT_EQ(pyr.levels[0].tiles[0].blended_color,
              GetColorForId(tc.expected_name, color_palette_.GetTraceColors()))
        << tc.label;
  }

  // Stale cached_trace_colors_version_ on a lazy > kEagerMipEventThreshold
  // trace disables compact entry_colors_ lookup and resolves live palette
  // colors via GetEventColor instead.
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kRed80).ok());
  FlameChartTimelineData d = MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 17000});
  timeline_.SetTimelineData(std::move(d));
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());
  timeline_.ensure_level_mip_pyramid_for_test(0);
  const Timeline::LevelMipPyramid& lazy_pyr =
      timeline_.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(lazy_pyr.has_pyramid);
  ASSERT_FALSE(lazy_pyr.levels[0].tiles.empty());
  EXPECT_EQ(lazy_pyr.levels[0].tiles[0].blended_color, kGreen80);
}

TEST_F(RealTimelineImGuiFixture,
       BuildMipPyramidRejectsInvalidInputsAndSkipsInvalidCsrIndices) {
  // Non-contiguous non-monotonic level containing negative & OOB CSR indices
  // skips invalid indices while retaining valid events and prefix max ends.
  {
    FlameChartTimelineData d = MakeUnpackedLevelData(
        /*count=*/200, /*step_us=*/10.0, /*duration_us=*/5.0);
    d.entry_total_times[0] = 50.0;  // Non-monotonic end.
    d.level_event_indices.push_back(0);
    d.level_event_indices.push_back(-1);
    d.level_event_indices.push_back(99999);
    for (int i = 1; i < 200; ++i) d.level_event_indices.push_back(i);
    d.level_offsets = {0, d.level_event_indices.size()};
    timeline_.SetTimelineData(std::move(d));
    const Timeline::LevelMipPyramid& pyr =
        timeline_.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    EXPECT_EQ(pyr.visible_event_count, 200u);
    EXPECT_DOUBLE_EQ(pyr.level_max_duration, 50.0);
    EXPECT_FALSE(pyr.raw_prefix_max_ends.empty());
  }

  // CSR front OOB, CSR back negative, contiguous first_idx >= total_events,
  // DBL_MAX start, infinite span, and denorm_min span (bin_width <= 0.0).
  struct InvalidPyramidCase {
    const char* label;
    bool csr;
    size_t check_level;
    void (*mutate)(FlameChartTimelineData&);
  };
  constexpr std::array<InvalidPyramidCase, 6> kInvalidCases = {{
      {"csr_front_oob", true, 0,
       [](FlameChartTimelineData& d) {
         d.level_event_indices.front() = 99999;
       }},
      {"csr_back_negative", true, 0,
       [](FlameChartTimelineData& d) { d.level_event_indices.back() = -1; }},
      {"contig_first_oob", false, 1,
       [](FlameChartTimelineData& d) { d.level_offsets = {0, 210, 220, 200}; }},
      {"dbl_max_start", false, 0,
       [](FlameChartTimelineData& d) {
         d.entry_start_times.assign(200, std::numeric_limits<double>::max());
         d.entry_total_times.assign(200, 0.0);
       }},
      {"infinite_span", false, 0,
       [](FlameChartTimelineData& d) {
         d.entry_start_times.assign(200, 1e308);
         d.entry_start_times[0] = -1e308;
         d.entry_total_times.assign(200, 0.0);
       }},
      {"denorm_min_span", false, 0,
       [](FlameChartTimelineData& d) {
         d.entry_start_times.assign(200,
                                    std::numeric_limits<double>::denorm_min());
         d.entry_start_times[0] = 0.0;
         d.entry_total_times.assign(200, 0.0);
       }},
  }};
  for (const InvalidPyramidCase& tc : kInvalidCases) {
    FlameChartTimelineData d = MakeUnpackedLevelData(
        /*count=*/200, /*step_us=*/10.0, /*duration_us=*/1.0, tc.csr);
    tc.mutate(d);
    timeline_.SetTimelineData(std::move(d));
    EXPECT_FALSE(
        timeline_.level_mip_pyramids_for_test()[tc.check_level].has_pyramid)
        << tc.label;
  }
}

TEST_F(RealTimelineImGuiFixture,
       PaletteChangeRecolorsStashedAndCompactedPyramids) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");

  // Post-stash palette change exercises RecolorSavedFullOverviewPyramids on
  // compacted, uncompacted-with-pyramid, and uncompacted-without-pyramid
  // levels.
  {
    ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

    TestTimeline tl(color_palette_);
    FlameChartTimelineData d;
    d.all_levels_start_sorted = true;
    d.interned_string_pool = {"", "op"};
    d.ReservePacked(510);
    const std::vector<Group> groups =
        MakeProcessWithThreads("Device 0", /*total_levels=*/3,
                               std::array<ThreadGroupSpec, 3>{{
                                   {.name = "CollapsedBig",
                                    .start_level = 0,
                                    .expanded = false,
                                    .tid = 1,
                                    .local_name_ids = {1u},
                                    .name_offset = 0},
                                   {.name = "ShortTrack",
                                    .start_level = 1,
                                    .expanded = true,
                                    .tid = 2,
                                    .local_name_ids = {1u},
                                    .name_offset = 300},
                                   {.name = "ProtectedBig",
                                    .start_level = 2,
                                    .expanded = true,
                                    .tid = 3,
                                    .local_name_ids = {1u},
                                    .name_offset = 310},
                               }});
    d.groups = groups;
    d.level_offsets = {0, 300, 310, 510};
    for (const int cnt : {300, 10, 200}) {
      AppendUniformPackedEvents(d, cnt, /*start_ps=*/0ULL,
                                /*step_ps=*/10'000'000ULL,
                                /*dur_ps=*/5'000'000ULL,
                                /*compact_u16_lid=*/0u);
    }
    ConfigureCompactionBudget(tl, /*max_entries=*/450,
                              /*max_bytes=*/64u * 1024u * 1024u);
    tl.set_is_compacted(true);
    tl.SetTimelineData(std::move(d));
    ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
    ASSERT_FALSE(tl.level_mip_pyramids_for_test()[1].has_pyramid);
    ASSERT_TRUE(tl.level_mip_pyramids_for_test()[2].has_pyramid);
    ASSERT_FALSE(tl.level_mip_pyramids_for_test()[2].raw_events_compacted);
    tl.MarkCurrentDataAsFullOverview();
    tl.set_max_uncompacted_overview_entries_for_test(10000);
    tl.PrepareForFilteredRefetch();
    tl.ReleaseTimelineEntriesPreservingState();
    ASSERT_TRUE(tl.HasSavedFullOverview());

    ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kBlue80).ok());
    tl.SetLoadedActiveTracks({{1, 2}});
    FlameChartTimelineData filtered;
    filtered.interned_string_pool = {"", "op"};
    filtered.groups = groups;
    filtered.level_offsets = {0, 0, 0, 0};
    tl.SetTimelineData(std::move(filtered));
    ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
    EXPECT_EQ(
        tl.level_mip_pyramids_for_test()[0].levels[2].tiles[0].blended_color,
        kBlue80);
    ASSERT_TRUE(tl.level_mip_pyramids_for_test()[2].has_pyramid);
    EXPECT_TRUE(tl.level_mip_pyramids_for_test()[2].levels[1].tiles.empty());
    EXPECT_EQ(
        tl.level_mip_pyramids_for_test()[2].levels[2].tiles[0].blended_color,
        kBlue80);
  }

  // Palette change on a > kEagerMipEventThreshold trace with is_compacted_ =
  // true eagerly rebuilds and recolors level 0 tiles.
  {
    ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kRed80).ok());
    TestTimeline tl(color_palette_);
    tl.set_incremental_fetch_enabled(false);
    tl.set_is_compacted(true);
    tl.SetTimelineData(MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 1, .events_per_level = 17000}));
    ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
    ASSERT_EQ(
        tl.level_mip_pyramids_for_test()[0].levels[0].tiles[0].blended_color,
        kRed80);
    ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());
    DrawFrameAndGetBatches(tl);
    EXPECT_EQ(
        tl.level_mip_pyramids_for_test()[0].levels[0].tiles[0].blended_color,
        kGreen80);
  }
}

TEST_F(RealTimelineImGuiFixture,
       RecolorSavedFullOverviewHandlesCsrWithInvalidIndices) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

  TestTimeline tl(color_palette_);
  FlameChartTimelineData d;
  d.interned_string_pool = {"", "op"};
  constexpr int kValid0 = 120;
  constexpr int kInvalid0 = 30;
  constexpr int kValid1 = 500;
  constexpr int kInvalid1 = 20;
  constexpr int kTotalValid = kValid0 + kValid1;
  d.entry_start_times.reserve(kTotalValid);
  d.entry_total_times.assign(kTotalValid, 5.0);
  d.entry_name_indices.assign(kTotalValid, 1u);
  d.entry_levels.reserve(kTotalValid);
  for (int i = 0; i < kValid0; ++i) {
    d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    d.entry_levels.push_back(0);
  }
  for (int i = 0; i < kValid1; ++i) {
    d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    d.entry_levels.push_back(1);
  }
  // Level 0 CSR: 0, 30x(-1), 1..119 (150 entries > 128, 120 valid <= 128).
  d.level_event_indices.push_back(0);
  d.level_event_indices.insert(d.level_event_indices.end(), kInvalid0, -1);
  for (int i = 1; i < kValid0; ++i) {
    d.level_event_indices.push_back(i);
  }
  const size_t lvl1_start = d.level_event_indices.size();
  // Level 1 CSR: 120, 20x(-1), 121..619 (520 entries > 512, 500 valid <= 512).
  d.level_event_indices.push_back(kValid0);
  d.level_event_indices.insert(d.level_event_indices.end(), kInvalid1, -1);
  for (int i = 1; i < kValid1; ++i) {
    d.level_event_indices.push_back(kValid0 + i);
  }
  d.level_offsets = {0, lvl1_start, d.level_event_indices.size()};
  const std::vector<Group> groups = MakeProcessWithThreads(
      "Device 0", /*total_levels=*/2,
      std::array<ThreadGroupSpec, 2>{{
          {.name = "Csr120Valid", .start_level = 0, .expanded = true, .tid = 1},
          {.name = "Csr500Valid", .start_level = 1, .expanded = true, .tid = 2},
      }});
  d.groups = groups;

  ConfigureCompactionBudget(tl, /*max_entries=*/10000,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.set_is_compacted(false);
  tl.SetTimelineData(std::move(d));
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_EQ(tl.level_mip_pyramids_for_test()[0].visible_event_count, 120u);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[1].has_pyramid);
  ASSERT_EQ(tl.level_mip_pyramids_for_test()[1].visible_event_count, 500u);
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[1].levels[1].tiles.empty());
  tl.MarkCurrentDataAsFullOverview();
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(tl.HasSavedFullOverview());

  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kBlue80).ok());
  tl.SetLoadedActiveTracks({{1, 99}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = groups;
  filtered.level_offsets = {0, 0, 0};
  tl.SetTimelineData(std::move(filtered));

  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  const Timeline::LevelMipPyramid& pyr0 = tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr0.has_pyramid);
  EXPECT_EQ(pyr0.visible_event_count, 120u);
  ASSERT_FALSE(pyr0.levels[2].tiles.empty());
  EXPECT_EQ(pyr0.levels[2].tiles[0].blended_color, kBlue80);

  const Timeline::LevelMipPyramid& pyr1 = tl.level_mip_pyramids_for_test()[1];
  ASSERT_TRUE(pyr1.has_pyramid);
  EXPECT_EQ(pyr1.visible_event_count, 500u);
  ASSERT_FALSE(pyr1.levels[1].tiles.empty());
  EXPECT_EQ(pyr1.levels[1].tiles[0].blended_color, kBlue80);
  ASSERT_FALSE(pyr1.levels[2].tiles.empty());
  EXPECT_EQ(pyr1.levels[2].tiles[0].blended_color, kBlue80);
}

TEST_F(RealTimelineImGuiFixture,
       RecolorSavedFullOverviewPreservesCoarseDownscaleWhenUncompacted) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

  TestTimeline tl(color_palette_);
  FlameChartTimelineData d = MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 80});
  const std::vector<Group> groups = d.groups;
  ConfigureCompactionBudget(tl, /*max_entries=*/70,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.set_is_compacted(false);
  tl.SetTimelineData(std::move(d));
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  // Marking all 80 events as search matches forces `kMarkFullOverview` to
  // build the 64..128-event level with `force_coarse_downscale = true` while
  // dropping zero entries (`is_compacted_` remains false).
  tl.SetSearchQuery("op");
  ASSERT_EQ(tl.get_search_results_count(), 80);
  tl.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_FALSE(tl.is_compacted());
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  ASSERT_EQ(tl.level_mip_pyramids_for_test()[0].visible_event_count, 80u);
  tl.set_max_uncompacted_overview_entries_for_test(1000);
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(tl.HasSavedFullOverview());

  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kBlue80).ok());
  tl.SetLoadedActiveTracks({{1, 99}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = groups;
  filtered.level_offsets = {0, 0};
  tl.SetTimelineData(std::move(filtered));

  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr.has_pyramid);
  EXPECT_EQ(pyr.visible_event_count, 80u);
  EXPECT_TRUE(pyr.levels[1].tiles.empty());
  ASSERT_FALSE(pyr.levels[2].tiles.empty());
  EXPECT_EQ(pyr.levels[2].tiles[0].blended_color, kBlue80);
}

TEST_F(RealTimelineImGuiFixture,
       RecolorSavedFullOverviewSafelyResetsShrunkProtectedCsrLevel) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

  TestTimeline tl(color_palette_);
  FlameChartTimelineData d;
  d.interned_string_pool = {"", "op"};
  constexpr int kLvl0Valid = 300;
  constexpr int kLvl1Valid = 2;
  constexpr int kTotalValid = kLvl0Valid + kLvl1Valid;
  d.entry_start_times.reserve(kTotalValid);
  d.entry_total_times.reserve(kTotalValid);
  d.entry_name_indices.assign(kTotalValid, 1u);
  d.entry_levels.reserve(kTotalValid);
  for (int i = 0; i < kLvl0Valid; ++i) {
    d.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    d.entry_total_times.push_back(5.0);
    d.entry_levels.push_back(0);
  }
  d.entry_start_times.push_back(0.0);
  d.entry_total_times.push_back(7.0);
  d.entry_levels.push_back(1);
  d.entry_start_times.push_back(1000.0);
  d.entry_total_times.push_back(3.0);
  d.entry_levels.push_back(1);

  for (int i = 0; i < kLvl0Valid; ++i) {
    d.level_event_indices.push_back(i);
  }
  const size_t lvl1_start = d.level_event_indices.size();
  d.level_event_indices.push_back(kLvl0Valid);
  d.level_event_indices.insert(d.level_event_indices.end(), 148, -1);
  d.level_event_indices.push_back(kLvl0Valid + 1);
  d.level_offsets = {0, lvl1_start, d.level_event_indices.size()};
  const std::vector<Group> groups =
      MakeProcessWithThreads("Device 0", /*total_levels=*/2,
                             std::array<ThreadGroupSpec, 2>{{
                                 {.name = "CollapsedCompacted",
                                  .start_level = 0,
                                  .expanded = false,
                                  .tid = 1},
                                 {.name = "ProtectedShrunkCsr",
                                  .start_level = 1,
                                  .expanded = true,
                                  .tid = 2},
                             }});
  d.groups = groups;

  ConfigureCompactionBudget(tl, /*max_entries=*/301,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.set_is_compacted(true);
  tl.SetTimelineData(std::move(d));
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[1].raw_events_compacted);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[1].has_pyramid);
  ASSERT_DOUBLE_EQ(tl.level_mip_pyramids_for_test()[1].level_max_duration, 7.0);
  tl.MarkCurrentDataAsFullOverview();
  tl.set_max_uncompacted_overview_entries_for_test(10000);
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(tl.HasSavedFullOverview());

  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kBlue80).ok());
  tl.SetLoadedActiveTracks({{1, 99}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = groups;
  filtered.level_offsets = {0, 0, 0};
  tl.SetTimelineData(std::move(filtered));

  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  const Timeline::LevelMipPyramid& pyr0 = tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr0.has_pyramid);
  ASSERT_FALSE(pyr0.levels[2].tiles.empty());
  EXPECT_EQ(pyr0.levels[2].tiles[0].blended_color, kBlue80);

  const Timeline::LevelMipPyramid& pyr1 = tl.level_mip_pyramids_for_test()[1];
  EXPECT_FALSE(pyr1.has_pyramid);
  EXPECT_DOUBLE_EQ(pyr1.level_max_duration, 7.0);
}

TEST_F(RealTimelineImGuiFixture, CompactionProtectedAllowanceAndAuxEdgeCases) {
  // 1) Protected allowance > 0 with groups.empty() exercises
  // IsVisibleExpandedFlameLevel lvl >= level_to_group_index.size().
  {
    TestTimeline tl(color_palette_);
    ConfigureCompactionBudget(tl, /*max_entries=*/200,
                              /*max_bytes=*/64u * 1024u * 1024u);
    tl.set_is_compacted(true);
    tl.SetTimelineData(MakeUnpackedLevelData(
        /*count=*/300, /*step_us=*/10.0, /*duration_us=*/2.0));
    EXPECT_TRUE(tl.is_compacted());
    EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  }

  // 2) OOB selected_event_index_ matching dependencies.event_index clears stale
  // dependencies during compaction, and CSR uncompacted short level skips
  // negative/OOB indices cleanly.
  {
    TestTimeline tl(color_palette_);
    FlameChartTimelineData d = MakeUnpackedLevelData(
        /*count=*/310, /*step_us=*/10.0, /*duration_us=*/2.0);
    for (int i = 300; i < 310; ++i) d.entry_levels[i] = 1;
    for (int i = 0; i < 300; ++i) d.level_event_indices.push_back(i);
    d.level_event_indices.push_back(-1);
    d.level_event_indices.push_back(99999);
    for (int i = 300; i < 310; ++i) d.level_event_indices.push_back(i);
    d.level_offsets = {0, 300, d.level_event_indices.size()};
    ConfigureCompactionBudget(tl, /*max_entries=*/0, /*max_bytes=*/0);
    tl.set_is_compacted(false);
    tl.SetTimelineData(std::move(d));
    tl.set_hlo_dependency_arrows_enabled(true);
    int emitted_dep_selected_index = 99999;
    tl.set_event_callback([&](absl::string_view type, const EventData& detail) {
      if (type == kSelectedEventDependencies) {
        const EventData::const_iterator it = detail.find(kEventSelectedIndex);
        if (it != detail.end()) {
          if (const int* idx = std::any_cast<int>(&it->second);
              idx != nullptr) {
            emitted_dep_selected_index = *idx;
          }
        }
      }
    });
    tl.set_selected_event_index_for_test(99999);
    tl.SetSelectedEventDependencies({"op"}, {});
    ASSERT_EQ(emitted_dep_selected_index, 99999);

    tl.set_is_compacted(true);
    tl.CompactTimelineDataToMipOverview();
    EXPECT_TRUE(tl.is_compacted());
    EXPECT_EQ(tl.selected_event_index(), -1);
    EXPECT_EQ(emitted_dep_selected_index, -1);
  }
}

TEST_F(RealTimelineImGuiFixture,
       DrawMipTilesStaticGpuHoverAndSelectionOverlays) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  class DirectLevelTimeline : public TestTimeline {
   public:
    using TestTimeline::TestTimeline;
    using Timeline::DrawEventsForLevel;
  };
  DirectLevelTimeline tl(color_palette_);
  constexpr int kEvents = 5000;
  FlameChartTimelineData d;
  d.all_levels_start_sorted = true;
  d.interned_string_pool = {"", "WideDomOp", "TinyOp"};
  d.ReservePacked(kEvents);
  PushPackedEvent(d, 0ULL, 1'000'000'000ULL, 0u);
  PushPackedEvent(d, 1'250'000'000ULL, 20'000'000ULL, 1u);
  PushPackedEvent(d, 1'254'000'000ULL, 20'000'000ULL, 1u);
  AppendUniformPackedEvents(d, kEvents - 4, 1'500'000'000ULL, 1'700'000ULL,
                            1'000'000ULL, 1u);
  PushPackedEvent(d, 9'999'000'000ULL, 1'000'000ULL, 1u);
  d.level_offsets = {0, kEvents};
  d.groups =
      MakeSingleThreadProcessGroups("GpuHoverThread", 1, false, {1u, 2u});
  tl.set_force_gpu_flame_batch_mode_for_test(true);
  tl.SetTimelineData(std::move(d));
  tl.set_data_time_range({0.0, 10000.0});
  tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);

  ImGui::GetIO().AddMousePosEvent(400.0f, 0.0f);
  const int vtx_unhovered = DrawFrameTotalVtxCount(tl);
  ASSERT_FALSE(tl.emitted_gpu_flame_batches_for_test().empty());
  const Timeline::GpuFlameBatch base_batch =
      tl.emitted_gpu_flame_batches_for_test()[0];
  EXPECT_FALSE(base_batch.is_dynamic);
  ASSERT_GT(base_batch.px_per_us, 0.0f);

  // Zoom where occupied_dur >= kMinTextWidth (24 us * 0.22 = 5.28 px) while
  // dom_dur < kMinTextWidth (20 us * 0.22 = 4.4 px): static GPU batching stays
  // active, the short-dominant-event tile emits zero label-text vertices, and
  // the wide-dominant-event tile (`WideDomOp`) emits label-text vertices.
  tl.SetVisibleRange(
      {0.0, 10000.0 * (static_cast<double>(base_batch.px_per_us) / 0.22)},
      /*animate=*/false);
  ASSERT_FALSE(DrawFrameAndGetBatches(tl).empty());
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test()[0].is_dynamic);
  ImGui::NewFrame();
  ImGui::SetNextWindowPos(ImVec2(0, 0));
  ImGui::SetNextWindowSize(ImVec2(2400, 600));
  ImGui::Begin("DomTextGuardHost");
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  tl.SetVisibleRange({1100.0, 9999.0}, /*animate=*/false);
  const int vtx_before_short_dom = draw_list->VtxBuffer.Size;
  tl.DrawEventsForLevel(/*group_index=*/1, /*event_indices=*/{},
                        /*px_per_time_unit=*/0.22, /*level_in_group=*/0,
                        ImVec2(0, 200), ImVec2(1958.0f, 220), 16.0f, 2.0f);
  EXPECT_EQ(draw_list->VtxBuffer.Size - vtx_before_short_dom, 0);
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test().back().is_dynamic);

  tl.SetVisibleRange({0.0, 9999.0}, /*animate=*/false);
  const int vtx_before_wide_dom = draw_list->VtxBuffer.Size;
  tl.DrawEventsForLevel(/*group_index=*/1, /*event_indices=*/{},
                        /*px_per_time_unit=*/0.22, /*level_in_group=*/0,
                        ImVec2(0, 200), ImVec2(2200.0f, 220), 16.0f, 2.0f);
  EXPECT_GT(draw_list->VtxBuffer.Size - vtx_before_wide_dom, 0);
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test().back().is_dynamic);
  ImGui::End();
  ImGui::EndFrame();

  tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
  const float row_y = (base_batch.y_top + base_batch.y_bottom) * 0.5f;
  const float row_x = base_batch.screen_x_offset + 20.0f;

  // Hovering Event 0 draws hover overlay; selecting it while hovered renders
  // the selected overlay without losing static batching.
  ImGui::GetIO().AddMousePosEvent(row_x, row_y);
  EXPECT_GT(DrawFrameTotalVtxCount(tl), vtx_unhovered);
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test()[0].is_dynamic);
  tl.set_selected_event_index_for_test(0);
  EXPECT_GT(DrawFrameTotalVtxCount(tl), vtx_unhovered);
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test()[0].is_dynamic);

  // Off-screen left/right and OOB selections emit zero extra vertices.
  ImGui::GetIO().AddMousePosEvent(row_x, row_y + 200.0f);
  struct OffscreenCase {
    const char* label;
    Microseconds start;
    Microseconds end;
    int selected_idx;
  };
  constexpr std::array<OffscreenCase, 3> kOffscreenCases = {{
      {"offscreen_left", 2000.0, 11200.0, 0},
      {"offscreen_right", 0.0, 9000.0, kEvents - 1},
      {"oob_selected", 0.0, 11200.0, 99999},
  }};
  for (const OffscreenCase& tc : kOffscreenCases) {
    tl.SetVisibleRange({tc.start, tc.end}, /*animate=*/false);
    tl.set_selected_event_index_for_test(-1);
    const int vtx_none = DrawFrameTotalVtxCount(tl);
    tl.set_selected_event_index_for_test(tc.selected_idx);
    EXPECT_EQ(DrawFrameTotalVtxCount(tl), vtx_none) << tc.label;
    ASSERT_FALSE(tl.emitted_gpu_flame_batches_for_test().empty()) << tc.label;
    EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test()[0].is_dynamic)
        << tc.label;
  }
}

TEST_F(RealTimelineImGuiFixture,
       DrawMipTilesStaticGpuShortRowAndBorrowedTileHover) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  // Short-event static GPU row (can_draw_text == false) still draws hover
  // highlight overlay when hovered.
  TestTimeline tl(color_palette_);
  tl.set_force_gpu_flame_batch_mode_for_test(true);
  tl.SetTimelineData(MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 5000,
      .start_step_ps = 2'000'000ULL,
      .dur_ps = 500'000ULL,
  }));
  tl.set_data_time_range({0.0, 10000.0});
  tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
  ImGui::GetIO().AddMousePosEvent(400.0f, 0.0f);
  const int vtx_unhovered = DrawFrameTotalVtxCount(tl);
  ASSERT_FALSE(tl.emitted_gpu_flame_batches_for_test().empty());
  const Timeline::GpuFlameBatch batch =
      tl.emitted_gpu_flame_batches_for_test()[0];
  const float row_y = (batch.y_top + batch.y_bottom) * 0.5f;
  const float row_x = batch.screen_x_offset + 20.0f;
  ImGui::GetIO().AddMousePosEvent(row_x, row_y);
  EXPECT_GT(DrawFrameTotalVtxCount(tl), vtx_unhovered);
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test()[0].is_dynamic);

  // Borrowed compacted tiles (dom_idx == -1) emit static GPU batches and skip
  // event hover detection when the cursor is over the row.
  bool borrowed_event_hovered = false;
  tl.set_event_callback([&](absl::string_view type, const EventData& detail) {
    if (type == kEventHovered) {
      const EventData::const_iterator it = detail.find(kEventSelectedIndex);
      if (it != detail.end()) {
        if (const int* idx = std::any_cast<int>(&it->second);
            idx != nullptr && *idx >= 0) {
          borrowed_event_hovered = true;
        }
      }
    }
  });
  ConfigureCompactionBudget(tl, /*max_entries=*/100000,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.MarkCurrentDataAsFullOverview();
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  tl.SetLoadedActiveTracks({{99, 99}});
  FlameChartTimelineData borrowed_view;
  borrowed_view.interned_string_pool = {"", "op"};
  borrowed_view.groups = MakeProcessWithThreads(
      "Process 1", /*total_levels=*/1,
      std::array<ThreadGroupSpec, 1>{{{.name = "Thread 0", .tid = 1}}});
  borrowed_view.level_offsets = {0, 0};
  tl.SetTimelineData(std::move(borrowed_view));
  tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
  ImGui::GetIO().AddMousePosEvent(row_x, row_y);
  const std::vector<Timeline::GpuFlameBatch>& borrowed_batches =
      DrawFrameAndGetBatches(tl);
  ASSERT_FALSE(borrowed_batches.empty());
  EXPECT_FALSE(borrowed_batches[0].is_dynamic);
  EXPECT_GT(borrowed_batches[0].instance_count, 0u);
  EXPECT_FALSE(borrowed_event_hovered);
}

TEST_F(RealTimelineImGuiFixture,
       DrawMipTilesCpuCullingAndCountOverlappingEvents) {
  MockTimeline cpu_mip_tl(color_palette_);
  cpu_mip_tl.set_force_gpu_flame_batch_mode_for_test(false);
  constexpr int kEvents = 5000;
  FlameChartTimelineData cd;
  cd.entry_start_times.reserve(kEvents);
  cd.entry_total_times.reserve(kEvents);
  // Event 0: enclosing [0, 8000] (non-monotonic, leaves [8000, 10000] uncovered
  // by last_mip_right so dense CPU MIP tiles render and accept hover).
  AppendUnpackedEvents(cd, 1, 0.0, 0.0, 8000.0);
  AppendUnpackedEvents(cd, 20, 100.0, 100.0, 10.0);
  AppendUnpackedEvents(cd, 2000, 2500.0, 1.0, 0.2);
  AppendUnpackedEvents(cd, 1, 5000.0, 0.0, 1.0);  // Isolated count==1.
  AppendUnpackedEvents(cd, 2, 6250.0, 0.2, 0.1);  // Dense count==2.
  AppendUnpackedEvents(cd, kEvents - 2025, 6500.0, 1.15, 0.2);
  AppendUnpackedEvents(cd, 1, 9999.0, 0.0, 1.0);
  cd.level_event_indices.reserve(kEvents + 3);
  for (int i = 0; i < kEvents - 5; ++i) cd.level_event_indices.push_back(i);
  // Place invalid indices and early-ending event 1 near the end so the
  // backward scan in CountOverlappingEventsUpTo encounters them before limit.
  cd.level_event_indices.insert(cd.level_event_indices.end(), {-1, 99999, 1});
  for (int i = kEvents - 5; i < kEvents; ++i) {
    cd.level_event_indices.push_back(i);
  }
  FinalizeSingleLevelUnpacked(cd, "CpuMipOp", "CpuMipExactThread");
  cpu_mip_tl.SetTimelineData(std::move(cd));
  cpu_mip_tl.set_data_time_range({0.0, 10000.0});
  ASSERT_FALSE(
      cpu_mip_tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());
  const absl::Span<const int> lvl0_events =
      cpu_mip_tl.timeline_data().level_events(0);
  ASSERT_FALSE(lvl0_events.empty());

  WithHostWindow("CpuMipExactHost", [&](ImDrawList* draw_list) {
    struct CpuSlice {
      const char* label;
      Microseconds start;
      Microseconds end;
      float max_x;
    };
    constexpr std::array<CpuSlice, 3> kSlices = {{
        {"right_half_culled", 5000.0, 10000.0, 312.5f},
        {"clip_single_event", 0.0, 5000.0, 312.5f},
        {"clip_dense_tile", 0.0, 6250.0, 390.625f},
    }};
    ImGui::GetIO().AddMousePosEvent(800.0f, 0.0f);
    for (const CpuSlice& slice : kSlices) {
      cpu_mip_tl.SetVisibleRange({slice.start, slice.end}, /*animate=*/false);
      const int vtx_before = draw_list->VtxBuffer.Size;
      DrawLevelBase(cpu_mip_tl, /*group_index=*/1, lvl0_events,
                    /*px_per_time_unit=*/0.0625, /*level_in_group=*/0,
                    slice.max_x);
      const int vtx_delta = draw_list->VtxBuffer.Size - vtx_before;
      EXPECT_GT(vtx_delta, 0) << slice.label;
      EXPECT_LT(vtx_delta, 4000) << slice.label;
    }
  });

  // Full [0, 10000] slice: compare mouse above row vs mouse right of tiles vs
  // hovering over dense tiles in [8000, 10000] (screen X ~ 550 px, Y = 108 px).
  auto draw_full_slice_vtx_delta = [&](float mouse_x, float mouse_y) -> int {
    ImGui::GetIO().AddMousePosEvent(mouse_x, mouse_y);
    int vtx_delta = 0;
    WithHostWindow("CpuMipHoverHost", [&](ImDrawList* draw_list) {
      cpu_mip_tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
      const int vtx_before = draw_list->VtxBuffer.Size;
      DrawLevelBase(cpu_mip_tl, /*group_index=*/1, lvl0_events,
                    /*px_per_time_unit=*/0.0625, /*level_in_group=*/0,
                    /*max_x=*/625.0f);
      vtx_delta = draw_list->VtxBuffer.Size - vtx_before;
    });
    return vtx_delta;
  };
  const int delta_unhovered = draw_full_slice_vtx_delta(550.0f, 0.0f);
  EXPECT_GT(delta_unhovered, 0);
  EXPECT_EQ(draw_full_slice_vtx_delta(700.0f, 108.0f), delta_unhovered);
  EXPECT_GT(draw_full_slice_vtx_delta(550.0f, 108.0f), delta_unhovered);
}

TEST_F(RealTimelineImGuiFixture,
       DrawMipTilesFallsBackToRawWhenSparseNonMonotonicOverlap) {
  TestTimeline tl(color_palette_);
  FlameChartTimelineData sd;
  sd.entry_start_times.reserve(5000);
  sd.entry_total_times.reserve(5000);
  AppendUnpackedEvents(sd, 1, 0.0, 0.0, 11000.0);
  AppendUnpackedEvents(sd, 4979, 10.15, 0.15, 0.05);
  AppendUnpackedEvents(sd, 20, 2000.0, 400.0, 10.0);
  FinalizeSingleLevelUnpacked(sd, "SparseOverlapOp", "SparseOverlapThread",
                              /*all_sorted=*/false);
  tl.set_force_gpu_flame_batch_mode_for_test(true);
  tl.SetTimelineData(std::move(sd));
  tl.set_data_time_range({0.0, 11000.0});
  tl.SetVisibleRange({1000.0, 11000.0}, /*animate=*/false);
  const std::vector<Timeline::GpuFlameBatch>& batches =
      DrawFrameAndGetBatches(tl);
  ASSERT_EQ(batches.size(), 1u);
  EXPECT_TRUE(batches[0].is_dynamic);
  EXPECT_EQ(batches[0].instance_count, 21u);
}

TEST_F(RealTimelineImGuiFixture,
       DrawMipTilesFallsBackToCpuWhenStaticGpuOffsetInvalid) {
  MockTimeline tl(color_palette_);
  tl.set_force_gpu_flame_batch_mode_for_test(true);
  tl.SetTimelineData(MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 5000}));
  tl.set_data_time_range({0.0, 50000.0});
  tl.SetVisibleRange({0.0, 50000.0}, /*animate=*/false);
  ConfigureCompactionBudget(tl, /*max_entries=*/0, /*max_bytes=*/0);
  tl.set_is_compacted(true);
  // Compacting invalidates mip.gpu_instance_offset = UINT32_MAX without
  // re-uploading; DrawEventsForLevelBase must emit 0 GPU batches and fall back
  // to CPU vertex rendering.
  tl.CompactTimelineDataToMipOverview();
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  WithHostWindow("GpuFallbackHost", [&](ImDrawList* draw_list) {
    const size_t batches_before =
        tl.emitted_gpu_flame_batches_for_test().size();
    const int vtx_before = draw_list->VtxBuffer.Size;
    DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                  /*px_per_time_unit=*/0.02, /*level_in_group=*/0,
                  /*max_x=*/1000.0f);
    EXPECT_EQ(tl.emitted_gpu_flame_batches_for_test().size(), batches_before);
    EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before);
  });
}

TEST_F(RealTimelineImGuiFixture, MipBuiltStateRestoreAndResetSemantics) {
  TestTimeline tl(color_palette_);
  FlameChartTimelineData d;
  d.all_levels_start_sorted = true;
  d.interned_string_pool = {"", "op"};
  d.ReservePacked(500);
  d.groups = MakeProcessWithThreads("Device 0", /*total_levels=*/2,
                                    std::array<ThreadGroupSpec, 2>{{
                                        {.name = "UncompactedT",
                                         .start_level = 0,
                                         .expanded = true,
                                         .tid = 1,
                                         .local_name_ids = {1u},
                                         .name_offset = 0},
                                        {.name = "CompactedT",
                                         .start_level = 1,
                                         .expanded = false,
                                         .tid = 2,
                                         .local_name_ids = {1u},
                                         .name_offset = 200},
                                    }});
  d.level_offsets = {0, 200, 500};
  for (const int cnt : {200, 300}) {
    AppendUniformPackedEvents(d, cnt, /*start_ps=*/0ULL,
                              /*step_ps=*/10'000'000ULL,
                              /*dur_ps=*/2'000'000ULL,
                              /*compact_u16_lid=*/0u);
  }
  // entry_budget=420 -> allowance=210 protects expanded t0 (200), compacts
  // collapsed t1 (300).
  ConfigureCompactionBudget(tl, /*max_entries=*/420,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.set_is_compacted(true);
  tl.SetTimelineData(std::move(d));
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[1].raw_events_compacted);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].is_built);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[1].is_built);
  tl.MarkCurrentDataAsFullOverview();
  tl.set_max_uncompacted_overview_entries_for_test(10000);
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(tl.HasSavedFullOverview());
  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].is_built);
  EXPECT_FALSE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[1].is_built);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[1].raw_events_compacted);

  // ResetForNewDataset clears pyramids and subsequent SetTimelineData rebuilds.
  tl.ResetForNewDataset();
  EXPECT_TRUE(tl.level_mip_pyramids_for_test().empty());
  tl.set_incremental_fetch_enabled(false);
  tl.SetTimelineData(MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 200}));
  ASSERT_EQ(tl.level_mip_pyramids_for_test().size(), 1u);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].is_built);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
}

TEST_F(RealTimelineImGuiFixture,
       LazyMipUtilizationAndMaxCoarseInstancesEstimation) {
  TestTimeline tl(color_palette_);
  FlameChartTimelineData d;
  d.all_levels_start_sorted = true;
  d.interned_string_pool = {"", "op"};
  constexpr int kShort = 10;
  constexpr int kLarge = 17000;
  d.ReservePacked(kShort + kLarge);
  d.level_offsets = {0, kShort, kShort + kLarge};
  AppendUniformPackedEvents(d, kShort, /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/1'000'000ULL);
  AppendUniformPackedEvents(d, kLarge, /*start_ps=*/0ULL,
                            /*step_ps=*/10'000'000ULL,
                            /*dur_ps=*/1'000'000ULL);
  tl.set_force_gpu_flame_batch_mode_for_test(true);
  tl.SetTimelineData(std::move(d));
  // Neither level is built yet: level 0 (<64) contributes 0, level 1 (17000)
  // contributes 2048 + 512 + 128 = 2688.
  EXPECT_EQ(tl.compute_max_coarse_mip_instances_for_test(), 2688u);
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[1].has_pyramid);
  tl.set_data_time_range({0.0, 170000.0});
  tl.SetVisibleRange({0.0, 170000.0}, /*animate=*/false);
  const std::vector<Pixel> utilization =
      tl.AccumulateLevelUtilizationForTest(/*level=*/1, 0.001, 64);
  ASSERT_EQ(utilization.size(), 64u);
  EXPECT_GT(*absl::c_max_element(utilization), 0.0f);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[1].has_pyramid);

  // Calling ensure_level_mip_pyramid_for_test on dirty + clean GPU state.
  tl.ensure_level_mip_pyramid_for_test(0);
  const size_t uploaded_count = tl.gpu_flame_instances_count_for_test();
  EXPECT_GT(uploaded_count, 0u);
  tl.ensure_level_mip_pyramid_for_test(0);
  EXPECT_EQ(tl.gpu_flame_instances_count_for_test(), uploaded_count);

  // Sparse 200-event built uncompacted level: actual tiles < 128 so
  // ComputeMaxCoarseMipInstances uses built tile count, not upper bound 128.
  TestTimeline sparse_tl(color_palette_);
  FlameChartTimelineData sd =
      MakeUnpackedLevelData(200, /*step_us=*/0.0, /*duration_us=*/1.0);
  sd.all_levels_start_sorted = true;
  sd.entry_start_times.back() = 1000.0;
  sparse_tl.SetTimelineData(std::move(sd));
  ASSERT_TRUE(sparse_tl.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_EQ(sparse_tl.compute_max_coarse_mip_instances_for_test(), 2u);
}

TEST_F(RealTimelineImGuiFixture,
       MipBuilderEqualEndMonotonicShortLevelAndStartOverflowBounds) {
  TestTimeline tl(color_palette_);
  FlameChartTimelineData eq_end =
      MakeUnpackedLevelData(200, /*step_us=*/10.0, /*duration_us=*/2.0);
  eq_end.entry_total_times[0] = 10.0;
  eq_end.entry_start_times[1] = 5.0;
  eq_end.entry_total_times[1] = 5.0;  // Equal end == 10.0.
  tl.SetTimelineData(std::move(eq_end));
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());

  // Non-monotonic raw inside bin 0, but monotonic tiles with equal max_end.
  FlameChartTimelineData eq_tile =
      MakeUnpackedLevelData(200, /*step_us=*/10.0, /*duration_us=*/5.0);
  for (int i = 3; i < 200; ++i) {
    eq_tile.entry_start_times[i] = 100.0 + static_cast<double>(i) * 10.0;
  }
  eq_tile.entry_start_times[0] = 0.0;
  eq_tile.entry_total_times[0] = 100.0;
  eq_tile.entry_start_times[1] = 1.0;
  eq_tile.entry_total_times[1] = 5.0;  // Non-monotonic inside bin 0.
  eq_tile.entry_start_times[2] = 60.0;
  eq_tile.entry_total_times[2] = 40.0;  // Bin 1 ends at 100.0 (equal).
  tl.SetTimelineData(std::move(eq_tile));
  ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());
  EXPECT_TRUE(
      tl.level_mip_pyramids_for_test()[0].levels[2].prefix_max_ends.empty());

  // Non-monotonic level containing a +inf start must skip the non-finite start
  // in Pass 2 so raw_prefix_max_ends is not poisoned with +inf.
  FlameChartTimelineData inf_start =
      MakeUnpackedLevelData(4, /*step_us=*/10.0, /*duration_us=*/5.0);
  inf_start.entry_start_times = {0.0, 10.0,
                                 std::numeric_limits<double>::infinity(), 30.0};
  inf_start.entry_total_times = {100.0, 10.0, 5.0, 10.0};
  tl.SetTimelineData(std::move(inf_start));
  const std::vector<Microseconds>& inf_prefix =
      tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends;
  ASSERT_EQ(inf_prefix.size(), 4u);
  EXPECT_DOUBLE_EQ(inf_prefix[0], 100.0);
  EXPECT_DOUBLE_EQ(inf_prefix[1], 100.0);
  EXPECT_DOUBLE_EQ(inf_prefix[2], 100.0);
  EXPECT_DOUBLE_EQ(inf_prefix[3], 100.0);

  // Short contiguous level: last_idx has maximum duration.
  FlameChartTimelineData short_lvl =
      MakeUnpackedLevelData(10, /*step_us=*/5.0, /*duration_us=*/1.0);
  short_lvl.entry_total_times[9] = 42.0;
  tl.SetTimelineData(std::move(short_lvl));
  EXPECT_DOUBLE_EQ(tl.level_mip_pyramids_for_test()[0].level_max_duration,
                   42.0);

  // Packed level with level_stats.non_overlapping == false and monotonic
  // overlapping events ([0, 100] and [10, 110] -> union 110, not 200).
  constexpr int kOvEvents = 2500;
  FlameChartTimelineData mono_ov;
  mono_ov.all_levels_start_sorted = true;
  mono_ov.interned_string_pool = {"", "op"};
  mono_ov.ReservePacked(kOvEvents);
  mono_ov.packed_start_ps_.PushBack(0ULL);
  mono_ov.packed_total_ps_.PushBack(100'000'000ULL);
  mono_ov.packed_start_ps_.PushBack(10'000'000ULL);
  mono_ov.packed_total_ps_.PushBack(100'000'000ULL);
  AppendUniformPackedEvents(mono_ov, kOvEvents - 2,
                            /*start_ps=*/280'000'000ULL,
                            /*step_ps=*/40'000'000ULL,
                            /*dur_ps=*/1'000'000ULL);
  mono_ov.level_offsets = {0, kOvEvents};
  mono_ov.level_stats = {{.non_overlapping = false}};
  tl.SetTimelineData(std::move(mono_ov));
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());
  EXPECT_NEAR(
      tl.level_mip_pyramids_for_test()[0].levels[0].tiles[0].total_occupied_dur,
      110.0f, 1e-3f);

  // Start overflow inside a non-overlapping last-bin run stops
  // NextOverflowFreePageEnd before the escape sentinel.
  constexpr int kStartOvEvents = 2050;
  constexpr uint64_t kU48 = 1ULL << 48;
  FlameChartTimelineData start_ov;
  start_ov.all_levels_start_sorted = true;
  start_ov.interned_string_pool = {"", "op"};
  start_ov.ReservePacked(kStartOvEvents);
  AppendUniformPackedEvents(start_ov, 200, /*start_ps=*/0ULL,
                            /*step_ps=*/1000ULL, /*dur_ps=*/500ULL);
  AppendUniformPackedEvents(start_ov, 50, /*start_ps=*/kU48 - 10'000'000ULL,
                            /*step_ps=*/1000ULL, /*dur_ps=*/500ULL);
  AppendUniformPackedEvents(start_ov, kStartOvEvents - 250,
                            /*start_ps=*/kU48 + 50'000'000'000ULL,
                            /*step_ps=*/1000ULL, /*dur_ps=*/500ULL);
  const uint64_t expected_end_ps =
      kU48 + 50'000'000'000ULL +
      static_cast<uint64_t>(kStartOvEvents - 251) * 1000ULL + 500ULL;
  start_ov.level_offsets = {0, kStartOvEvents};
  start_ov.level_stats = {{
      .min_start_ps = 0,
      .max_end_ps = expected_end_ps,
      .max_dur_ps = 500ULL,
      .count = kStartOvEvents,
      .non_overlapping = true,
  }};
  tl.SetTimelineData(std::move(start_ov));
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  EXPECT_NEAR(
      tl.level_mip_pyramids_for_test()[0].levels[0].tiles.back().max_end,
      static_cast<double>(expected_end_ps) * 1e-6, 1.0);
}

TEST_F(RealTimelineImGuiFixture,
       MipDrawRangeBoundariesOffscreenSelectionAndExactOverlapLimit) {
  // Exact FindVisibleTileRange boundaries (tile.max_end == visible_start,
  // tile.min_start == visible_end) and off-screen selected overlay culling.
  {
    MockTimeline tl(color_palette_);
    tl.set_force_gpu_flame_batch_mode_for_test(true);
    FlameChartTimelineData d;
    d.all_levels_start_sorted = true;
    d.interned_string_pool = {"", "BoundOp"};
    constexpr int kEvents = 5000;
    d.ReservePacked(kEvents);
    d.packed_start_ps_.PushBack(0ULL);
    d.packed_total_ps_.PushBack(10'000'000ULL);
    d.packed_start_ps_.PushBack(1'999'000'000ULL);
    d.packed_total_ps_.PushBack(500'000ULL);
    AppendUniformPackedEvents(d, kEvents - 3, /*start_ps=*/2'000'000'000ULL,
                              /*step_ps=*/1'500'000ULL, /*dur_ps=*/500'000ULL);
    d.packed_start_ps_.PushBack(9'999'000'000ULL);
    d.packed_total_ps_.PushBack(1'000'000ULL);
    d.level_offsets = {0, kEvents};
    d.groups = MakeSingleThreadProcessGroups("BoundaryGpuThread", 1);
    tl.SetTimelineData(std::move(d));
    tl.set_data_time_range({0.0, 10000.0});
    tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
    DrawFrameAndGetBatches(tl);
    const Timeline::LevelMipLevel& mip1 =
        tl.level_mip_pyramids_for_test()[0].levels[1];
    ASSERT_GT(mip1.tiles.size(), 50u);
    ASSERT_NE(mip1.gpu_instance_offset, UINT32_MAX);
    const Microseconds t0_end = mip1.tiles[0].max_end;
    const Microseconds tk_start = mip1.tiles[50].min_start;

    WithHostWindow("BoundaryGpuHost", [&](ImDrawList* draw_list) {
      tl.SetVisibleRange({t0_end, tk_start}, /*animate=*/false);
      const size_t before_batches =
          tl.emitted_gpu_flame_batches_for_test().size();
      DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                    /*px_per_time_unit=*/0.0625, /*level_in_group=*/0,
                    static_cast<float>((tk_start - t0_end) * 0.0625));
      ASSERT_GT(tl.emitted_gpu_flame_batches_for_test().size(), before_batches);
      const Timeline::GpuFlameBatch& b =
          tl.emitted_gpu_flame_batches_for_test().back();
      EXPECT_FALSE(b.is_dynamic);
      EXPECT_EQ(b.first_instance, mip1.gpu_instance_offset);
      EXPECT_EQ(b.instance_count, 51u);

      tl.SetVisibleRange({2000.0, 10000.0}, /*animate=*/false);
      tl.set_selected_event_index_for_test(-1);
      const int vtx_before_unselected = draw_list->VtxBuffer.Size;
      DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                    /*px_per_time_unit=*/0.2, /*level_in_group=*/0,
                    /*max_x=*/1600.0f);
      const int delta_unselected =
          draw_list->VtxBuffer.Size - vtx_before_unselected;

      tl.set_selected_event_index_for_test(1);
      const int vtx_before_selected = draw_list->VtxBuffer.Size;
      DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                    /*px_per_time_unit=*/0.2, /*level_in_group=*/0,
                    /*max_x=*/1600.0f);
      EXPECT_EQ(draw_list->VtxBuffer.Size - vtx_before_selected,
                delta_unselected);
    });
  }

  // Exact boundary in CountOverlappingEventsUpTo (end == visible_start):
  // 129 overlapping events stays in static MIP mode, whereas excluding
  // end == 5000.0 would drop to 128 and fall back.
  {
    MockTimeline tl(color_palette_);
    tl.set_force_gpu_flame_batch_mode_for_test(true);
    FlameChartTimelineData d;
    d.entry_start_times.reserve(229);
    d.entry_total_times.reserve(229);
    AppendUnpackedEvents(d, 1, 0.0, 0.0, 10000.0);
    AppendUnpackedEvents(d, 100, 30.0, 30.0, 1.0);
    AppendUnpackedEvents(d, 1, 4990.0, 0.0, 10.0);
    AppendUnpackedEvents(d, 126, 5001.0, 0.03, 0.01);
    AppendUnpackedEvents(d, 1, 9999.0, 0.0, 1.0);
    FinalizeSingleLevelUnpacked(d, "ExactOverlapOp", "ExactOverlapThread");
    tl.SetTimelineData(std::move(d));
    tl.set_data_time_range({0.0, 10000.0});
    tl.SetVisibleRange({0.0, 10000.0}, /*animate=*/false);
    DrawFrameAndGetBatches(tl);

    WithHostWindow("ExactOverlapHost", [&](ImDrawList*) {
      tl.SetVisibleRange({5000.0, 10000.0}, /*animate=*/false);
      const size_t before_batches =
          tl.emitted_gpu_flame_batches_for_test().size();
      DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                    /*px_per_time_unit=*/0.015625, /*level_in_group=*/0,
                    /*max_x=*/78.125f);
      ASSERT_GT(tl.emitted_gpu_flame_batches_for_test().size(), before_batches);
      EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test().back().is_dynamic);
    });
  }
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationPyramidSkipsNanDurationsWithoutUb) {
  TestTimeline tl(color_palette_);
  FlameChartTimelineData d = MakeUnpackedLevelData(
      /*count=*/300, /*step_us=*/10.0, /*duration_us=*/5.0,
      /*populate_csr=*/false, /*name=*/"UtilOp");
  d.all_levels_start_sorted = true;
  // Cover NaN start at index 0 (first event), NaN duration, NaN start mid-level
  // with finite positive duration, and +inf duration without UB/WASM traps.
  d.entry_start_times[0] = std::numeric_limits<double>::quiet_NaN();
  d.entry_total_times[1] = std::numeric_limits<double>::quiet_NaN();
  d.entry_start_times[2] = std::numeric_limits<double>::quiet_NaN();
  d.entry_total_times[3] = std::numeric_limits<double>::infinity();
  d.groups = MakeSingleThreadProcessGroups("UtilProcThread", 1);
  tl.SetTimelineData(std::move(d));
  tl.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  const Timeline::ProcessUtilizationMip& coarse =
      tl.process_utilization_pyramids_for_test()[0].levels[2];
  EXPECT_TRUE(std::isfinite(coarse.min_ts));
  EXPECT_TRUE(std::isfinite(coarse.bin_width_us));
  EXPECT_GT(coarse.bin_width_us, 0.0);
  const std::vector<float>& bins = coarse.occupied_us_bins;
  ASSERT_FALSE(bins.empty());
  float max_occ = 0.0f;
  for (const float occ : bins) {
    ASSERT_TRUE(std::isfinite(occ));
    max_occ = std::max(max_occ, occ);
  }
  EXPECT_GT(max_occ, 0.0f);

  // All-non-finite process events skip pyramid creation cleanly.
  FlameChartTimelineData all_non_finite = MakeUnpackedLevelData(
      /*count=*/300, /*step_us=*/10.0, /*duration_us=*/5.0,
      /*populate_csr=*/false, /*name=*/"InfUtilOp");
  absl::c_fill(all_non_finite.entry_start_times,
               std::numeric_limits<double>::quiet_NaN());
  absl::c_fill(all_non_finite.entry_total_times,
               std::numeric_limits<double>::infinity());
  all_non_finite.groups = MakeSingleThreadProcessGroups("InfProcThread", 1);
  tl.SetTimelineData(std::move(all_non_finite));
  tl.ensure_process_utilization_pyramids_for_test();
  EXPECT_THAT(tl.process_utilization_pyramids_for_test(), IsEmpty());
}

TEST_F(RealTimelineImGuiFixture,
       RecolorSavedFullOverviewPreservesHasInstantEventsForGalloping) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

  MockTimeline tl(color_palette_);
  tl.set_force_gpu_flame_batch_mode_for_test(true);

  constexpr int kEvents = 200;
  FlameChartTimelineData d;
  d.all_levels_start_sorted = true;
  d.interned_string_pool = {"", "op"};
  d.ReservePacked(kEvents);
  // Events 0..4 form a subpixel run at px_per_time_unit = 1.0 (subpixel_limit =
  // 0.5 us) with an instant event at index 2. If has_instant_events were lost
  // during overview recolor, galloping would jump from k=1 (step=2) to k=3 and
  // silently drop instant event 2.
  PushPackedEvent(d, 0ULL, 10'000ULL, 0u);
  PushPackedEvent(d, 20'000ULL, 10'000ULL, 0u);
  PushPackedEvent(d, 40'000ULL, 0ULL, 0u);  // Instant event in subpixel run.
  PushPackedEvent(d, 60'000ULL, 10'000ULL, 0u);
  PushPackedEvent(d, 80'000ULL, 10'000ULL, 0u);
  AppendUniformPackedEvents(d, kEvents - 5, /*start_ps=*/5'000'000ULL,
                            /*step_ps=*/5'000'000ULL, /*dur_ps=*/1'000'000ULL,
                            0u);
  const uint64_t max_end_ps =
      5'000'000ULL + static_cast<uint64_t>(kEvents - 6) * 5'000'000ULL +
      1'000'000ULL;
  d.level_offsets = {0, kEvents};
  d.level_stats = {{
      .min_start_ps = 0ULL,
      .max_end_ps = max_end_ps,
      .max_dur_ps = 1'000'000ULL,
      .count = kEvents,
      .non_overlapping = true,
  }};
  const std::vector<Group> groups = MakeSingleThreadProcessGroups(
      "InstantGallopThread", /*level_count=*/1, /*wide_name_ids=*/false,
      /*local_name_ids=*/{1u});
  d.groups = groups;

  tl.set_incremental_fetch_enabled(true);
  tl.set_data_time_range({0.0, 1000.0});
  tl.SetVisibleRange({0.0, 1000.0}, /*animate=*/false);
  tl.SetTimelineData(std::move(d));
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_instant_events);
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_prefix_max_ends.empty());

  // Stash uncompacted overview, change palette to trigger
  // RecolorSavedFullOverviewPyramids, and restore.
  tl.MarkCurrentDataAsFullOverview();
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(tl.HasSavedFullOverview());

  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kBlue80).ok());
  tl.SetLoadedActiveTracks({{1, 99}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = groups;
  filtered.level_offsets = {0, 0};
  tl.SetTimelineData(std::move(filtered));

  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  EXPECT_TRUE(tl.level_mip_pyramids_for_test()[0].has_instant_events);

  // Zoom so SelectMipLevel returns -1 (bin_width_us ~ 7.7 > 1.25 / 1.0) and
  // TryDrawDynamicGpuEventsForLevel executes on the restored level.
  tl.SetVisibleRange({0.0, 200.0}, /*animate=*/false);
  WithHostWindow("RestoredInstantGallopHost", [&](ImDrawList*) {
    DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                  /*px_per_time_unit=*/1.0, /*level_in_group=*/0,
                  /*max_x=*/200.0f);
  });
  EXPECT_THAT(tl.dynamic_instant_scratch_for_test(), ElementsAre(2));
}

TEST_F(RealTimelineImGuiFixture,
       ResolvePageEventColorHandlesMaxUint32WideIdAndUncachedOobFallbacks) {
  constexpr ImU32 kRed = IM_COL32(220, 20, 20, 255);
  constexpr ImU32 kGreen = IM_COL32(20, 200, 40, 255);
  constexpr ImU32 kBlue = IM_COL32(20, 40, 220, 255);
  constexpr ImU32 kYellow = IM_COL32(220, 200, 20, 255);
  const std::vector<ImU32> palette_colors = {kRed, kGreen, kBlue, kYellow};
  ASSERT_TRUE(color_palette_.SetTraceColors(palette_colors).ok());

  auto find_name_for_color = [&](ImU32 target) -> std::string {
    for (int idx = 0; idx < 256; ++idx) {
      std::string candidate = absl::StrCat("wide_fb_", idx);
      if (GetColorForId(candidate, palette_colors) == target) {
        return candidate;
      }
    }
    return "";
  };
  const std::string red_name = find_name_for_color(kRed);
  const std::string green_name = find_name_for_color(kGreen);
  const std::string blue_name = find_name_for_color(kBlue);
  const std::string yellow_name = find_name_for_color(kYellow);
  ASSERT_FALSE(red_name.empty());
  ASSERT_FALSE(green_name.empty());
  ASSERT_FALSE(blue_name.empty());
  ASSERT_FALSE(yellow_name.empty());

  constexpr int kNumEvents = 2500;
  constexpr uint32_t kOobWideId = 999999u;
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", yellow_name};
  data.ReservePacked(kNumEvents);
  // Provide per-event fallback names for the first 3 OOB wide-name events so
  // fallback_color_fn returns distinct RGB colors for events 0, 1, and 2.
  data.entry_names = {red_name, green_name, blue_name};
  // Place each of the first 4 events into its own bin0 (span = 204800 us ->
  // bin0_width = 100 us). Use non_overlapping = false so every event exercises
  // ResolvePageEventColor directly.
  for (int i = 0; i < kNumEvents; ++i) {
    uint64_t start_ps = 0;
    uint32_t wide_id = 1u;
    if (i == 0) {
      start_ps = 10'000'000ULL;  // bin 0: collides with UINT32_MAX sentinel.
      wide_id = std::numeric_limits<uint32_t>::max();
    } else if (i == 1) {
      start_ps = 110'000'000ULL;  // bin 1: first OOB wide ID.
      wide_id = kOobWideId;
    } else if (i == 2) {
      start_ps = 210'000'000ULL;  // bin 2: consecutive identical OOB wide ID.
      wide_id = kOobWideId;
    } else if (i == 3) {
      start_ps = 310'000'000ULL;  // bin 3: valid wide ID in entry_colors_.
      wide_id = 1u;
    } else {
      start_ps = 410'000'000ULL + static_cast<uint64_t>(i - 4) * 80'000'000ULL;
      wide_id = 1u;
    }
    data.packed_start_ps_.PushBack(start_ps);
    data.packed_total_ps_.PushBack(5'000'000ULL);
    data.compact_name_u32_.push_back(wide_id);
  }
  data.level_offsets = {0, kNumEvents};
  data.level_stats = {{.non_overlapping = false}};
  data.groups = MakeSingleThreadProcessGroups("WideSentinelThread",
                                              /*level_count=*/1,
                                              /*wide_name_ids=*/true);

  TestTimeline tl(color_palette_);
  tl.SetTimelineData(std::move(data));
  const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr.has_pyramid);
  ASSERT_GE(pyr.levels[0].tiles.size(), 4u);
  EXPECT_EQ(pyr.levels[0].tiles[0].blended_color, kRed);
  EXPECT_EQ(pyr.levels[0].tiles[1].blended_color, kGreen);
  EXPECT_EQ(pyr.levels[0].tiles[2].blended_color, kBlue);
  EXPECT_EQ(pyr.levels[0].tiles[3].blended_color, kYellow);
}

TEST_F(RealTimelineImGuiFixture,
       LazyUnrenderedNonMonotonicLevelWorksInSelectionAndVisibilitySearch) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 300.0f);

  constexpr int kNumThreads = 30;
  constexpr int kLvl0Events = 16400;
  constexpr int kOffscreenLvl = kNumThreads - 1;
  constexpr int kOffscreenEvents = 100;

  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "filler_op", "enclosing_op"};
  std::vector<std::string> thread_names;
  thread_names.reserve(kNumThreads);
  std::vector<ThreadGroupSpec> thread_specs;
  thread_specs.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    thread_names.push_back(absl::StrCat("LazyThread", t));
    thread_specs.push_back({.name = thread_names.back(),
                            .start_level = t,
                            .level_count = 1,
                            .expanded = true,
                            .tid = static_cast<ThreadId>(t + 1)});
  }
  data.groups = MakeProcessWithThreads("LazyProc", /*total_levels=*/kNumThreads,
                                       thread_specs, /*pid=*/1);
  data.level_offsets.push_back(0);
  data.level_stats.resize(kNumThreads);

  // Level 0: 16,400 monotonic non-overlapping events push total_events above
  // kEagerMipEventThreshold (16,384), keeping all levels lazy on ingest.
  for (int i = 0; i < kLvl0Events; ++i) {
    data.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    data.entry_total_times.push_back(5.0);
    data.entry_name_indices.push_back(1u);
  }
  data.level_offsets.push_back(data.entry_start_times.size());
  data.level_stats[0] = {
      .count = kLvl0Events,
      .non_overlapping = true,
  };

  for (int t = 1; t < kOffscreenLvl; ++t) {
    data.entry_start_times.push_back(10.0);
    data.entry_total_times.push_back(5.0);
    data.entry_name_indices.push_back(1u);
    data.level_offsets.push_back(data.entry_start_times.size());
    data.level_stats[t] = {.count = 1, .non_overlapping = true};
  }

  // Offscreen level 29: non-monotonic ends (long enclosing event 0 [0, 5000]
  // followed by 99 short events [10*i, 10*i + 5]).
  const int enclosing_idx = static_cast<int>(data.entry_start_times.size());
  data.entry_start_times.push_back(0.0);
  data.entry_total_times.push_back(5000.0);
  data.entry_name_indices.push_back(2u);
  for (int i = 1; i < kOffscreenEvents; ++i) {
    data.entry_start_times.push_back(static_cast<double>(i) * 10.0);
    data.entry_total_times.push_back(5.0);
    data.entry_name_indices.push_back(1u);
  }
  data.level_offsets.push_back(data.entry_start_times.size());
  data.level_stats[kOffscreenLvl] = {
      .count = kOffscreenEvents,
      .non_overlapping = false,
  };

  timeline_.set_data_time_range({0.0, 5000.0});
  timeline_.SetVisibleRange({0.0, 5000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  ASSERT_FALSE(timeline_.level_mip_pyramids_for_test()[kOffscreenLvl].is_built);
  ASSERT_TRUE(timeline_.level_mip_pyramids_for_test()[kOffscreenLvl]
                  .raw_prefix_max_ends.empty());

  // Before any draw, const visibility lookup (used by FindNearestEventEdge) on
  // an unbuilt non-monotonic level must safely start at 0 so the enclosing
  // event is never skipped, whereas provably monotonic level 0 still binary-
  // searches cleanly.
  EXPECT_EQ(
      timeline_.FindFirstVisibleEventIndexForTest(
          kOffscreenLvl, timeline_.timeline_data().LevelEvents(kOffscreenLvl),
          /*min_end_time=*/500.0, /*include_equal=*/true),
      0u);
  EXPECT_GT(timeline_.FindFirstVisibleEventIndexForTest(
                /*global_level=*/0, timeline_.timeline_data().LevelEvents(0),
                /*min_end_time=*/500.0, /*include_equal=*/true),
            0u);

  // Render a short viewport so offscreen level 29 stays unrendered and unbuilt.
  SimulateFrame();
  ASSERT_FALSE(timeline_.level_mip_pyramids_for_test()[kOffscreenLvl].is_built);

  // Box-select across [1500, 2500] us and vertically down past offscreen level
  // 29; FindSelectedEvents must ensure level 29's pyramid and select the long
  // enclosing event.
  timeline_.set_mouse_mode(MouseMode::kSelect);
  ImGuiIO& io = ImGui::GetIO();
  const float start_x = GetTimelineStartX() + 500.0f;
  const float end_x = GetTimelineStartX() + 800.0f;
  io.MousePos = ImVec2(start_x, 80.0f);
  io.AddMouseButtonEvent(0, true);
  SimulateFrame();
  SimulateFrame();
  io.MousePos = ImVec2(end_x, 2000.0f);
  SimulateFrame();
  io.AddMouseButtonEvent(0, false);
  SimulateFrame();

  EXPECT_TRUE(timeline_.level_mip_pyramids_for_test()[kOffscreenLvl].is_built);
  EXPECT_FALSE(timeline_.level_mip_pyramids_for_test()[kOffscreenLvl]
                   .raw_prefix_max_ends.empty());
  EXPECT_TRUE(
      timeline_.selected_event_indices_for_test().ContainsIndex(enclosing_idx));
}

TEST_F(RealTimelineImGuiFixture,
       TryDrawMipTilesForLevelDrawsUnsortedDominantLabelDespiteLowOccupiedDur) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  MockTimeline tl(color_palette_);
  tl.set_force_gpu_flame_batch_mode_for_test(true);

  // Span [0, 25600] us -> 128 coarsest bins have bin_width = 200 us.
  // On an unsorted level, bin 0 ([0, 200)) receives [100, 101] (dur=1)
  // followed by [0, 101] (dur=101): total_occupied_dur stays 1.0 while the
  // dominant event is [0, 101]. Compacting the overview lets zoomed-in static
  // GPU MIP rendering draw at px_per_time_unit = 1.0, where:
  //   total_occupied_dur * px = 1.0 px < kMinTextWidth (5.0 px)
  //   dom_dur * px = 101.0 px >> kMinTextWidth -> label MUST still be drawn.
  constexpr int kEvents = 300;
  FlameChartTimelineData d;
  d.all_levels_start_sorted = false;
  d.interned_string_pool = {"", "tiny_op", "UnsortedWideDomOp"};
  d.entry_start_times.reserve(kEvents);
  d.entry_total_times.reserve(kEvents);
  d.entry_name_indices.reserve(kEvents);
  d.entry_start_times.push_back(100.0);
  d.entry_total_times.push_back(1.0);
  d.entry_name_indices.push_back(1u);
  d.entry_start_times.push_back(0.0);
  d.entry_total_times.push_back(101.0);
  d.entry_name_indices.push_back(2u);
  for (int i = 2; i < kEvents; ++i) {
    const double s =
        200.0 + static_cast<double>(i - 2) * (25399.0 / (kEvents - 3));
    d.entry_start_times.push_back(s);
    d.entry_total_times.push_back(1.0);
    d.entry_name_indices.push_back(1u);
  }
  d.level_offsets = {0, kEvents};
  d.groups = MakeSingleThreadProcessGroups("UnsortedDomTextThread", 1);

  ConfigureCompactionBudget(tl, /*max_entries=*/100, /*max_bytes=*/1);
  tl.set_is_compacted(true);
  tl.SetTimelineData(std::move(d));
  tl.set_data_time_range({0.0, 25600.0});
  tl.SetVisibleRange({0.0, 25600.0}, /*animate=*/false);
  DrawFrameAndGetBatches(tl);

  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].raw_events_compacted);
  const Timeline::LevelMipLevel& coarse =
      tl.level_mip_pyramids_for_test()[0].levels[2];
  ASSERT_FALSE(coarse.tiles.empty());
  const int dom_idx = coarse.tiles[0].dominant_event_index;
  ASSERT_GE(dom_idx, 0);
  ASSERT_DOUBLE_EQ(tl.timeline_data().EntryTotalUs(dom_idx), 101.0);
  ASSERT_NEAR(coarse.tiles[0].total_occupied_dur, 1.0f, 1e-2f);
  ASSERT_LT(static_cast<double>(coarse.tiles[0].total_occupied_dur),
            kMinTextWidth);
  ASSERT_NE(coarse.gpu_instance_offset, UINT32_MAX);

  ScopedTestWindow win("UnsortedDomTextHost", ImVec2(0.0f, 0.0f),
                       ImVec2(800.0f, 600.0f));
  ImDrawList* const draw_list = win.draw_list();
  tl.SetVisibleRange({0.0, 400.0}, /*animate=*/false);
  const int vtx_before = draw_list->VtxBuffer.Size;
  DrawLevelBase(tl, /*group_index=*/1, /*event_indices=*/{},
                /*px_per_time_unit=*/1.0, /*level_in_group=*/0,
                /*max_x=*/400.0f);
  ASSERT_FALSE(tl.emitted_gpu_flame_batches_for_test().empty());
  EXPECT_FALSE(tl.emitted_gpu_flame_batches_for_test().back().is_dynamic);
  EXPECT_GT(draw_list->VtxBuffer.Size, vtx_before);
}

TEST_F(RealTimelineImGuiFixture,
       AccumulateNonOverlappingPageBinRunUncachedNarrowOobAndZeroLutFallbacks) {
  constexpr ImU32 kRed = IM_COL32(220, 20, 20, 255);
  constexpr ImU32 kGreen = IM_COL32(20, 200, 40, 255);
  constexpr ImU32 kBlue = IM_COL32(20, 40, 220, 255);
  constexpr ImU32 kYellow = IM_COL32(220, 200, 20, 255);
  const std::vector<ImU32> palette_colors = {kRed, kGreen, kBlue, kYellow};
  ASSERT_TRUE(color_palette_.SetTraceColors(palette_colors).ok());

  auto find_name_for_color = [&](ImU32 target) -> std::string {
    for (int idx = 0; idx < 256; ++idx) {
      std::string candidate = absl::StrCat("narrow_fb_", idx);
      if (GetColorForId(candidate, palette_colors) == target) {
        return candidate;
      }
    }
    return "";
  };
  const std::string red_name = find_name_for_color(kRed);
  const std::string green_name = find_name_for_color(kGreen);
  const std::string blue_name = find_name_for_color(kBlue);
  ASSERT_FALSE(red_name.empty());
  ASSERT_FALSE(green_name.empty());
  ASSERT_FALSE(blue_name.empty());

  const ImU32 empty_color = GetColorForId("", palette_colors);
  const ImU32 valid_color = (empty_color == kRed) ? kGreen : kRed;
  const std::string& valid_name = (valid_color == kRed) ? red_name : green_name;

  constexpr int kNumEvents = 2500;
  constexpr uint16_t kValidLid = 0u;
  constexpr uint16_t kZeroLutLid = 1u;
  constexpr uint16_t kOobLid = 5u;
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", valid_name};
  data.ReservePacked(kNumEvents);
  // Distinct per-event fallback names for events 1, 2 (consecutive zero-LUT
  // lid) so fallback_color_fn returns kGreen then kBlue.
  data.entry_names = {"", green_name, blue_name};
  // Span = 204800 us -> bin0 width = 100 us.
  // Bin 0 ([0, 100)): event 0 opens bin0 via AddEvent (valid_color), then
  // events 1 and 2 run inside AccumulateNonOverlappingPageBinRun with the same
  // zero-LUT lid; prev_lid must not cache event 1's fallback color for event 2.
  PushPackedEvent(data, 0ULL, 10'000'000ULL, kValidLid);
  PushPackedEvent(data, 20'000'000ULL, 10'000'000ULL, kZeroLutLid);
  PushPackedEvent(data, 40'000'000ULL, 10'000'000ULL, kZeroLutLid);
  // Bin 1 ([100, 200)): event 3 opens bin1 (valid_color), then events 4 and 5
  // exercise consecutive OOB lid >= lut_size fallbacks (resolving to
  // empty_color != valid_color).
  PushPackedEvent(data, 100'000'000ULL, 10'000'000ULL, kValidLid);
  PushPackedEvent(data, 120'000'000ULL, 10'000'000ULL, kOobLid);
  PushPackedEvent(data, 140'000'000ULL, 10'000'000ULL, kOobLid);
  // Bin 2 ([200, 300)): three valid narrow events sharing kValidLid (RLE hit).
  PushPackedEvent(data, 200'000'000ULL, 10'000'000ULL, kValidLid);
  PushPackedEvent(data, 220'000'000ULL, 10'000'000ULL, kValidLid);
  PushPackedEvent(data, 240'000'000ULL, 10'000'000ULL, kValidLid);
  const int remaining = kNumEvents - 9;
  for (int i = 0; i < remaining - 1; ++i) {
    PushPackedEvent(data,
                    300'000'000ULL + static_cast<uint64_t>(i) * 80'000'000ULL,
                    10'000'000ULL, kValidLid);
  }
  // Final event ends exactly at 204800 us.
  PushPackedEvent(data, 204'790'000'000ULL, 10'000'000ULL, kValidLid);
  data.level_offsets = {0, kNumEvents};
  data.level_stats = {{
      .min_start_ps = 0ULL,
      .max_end_ps = 204'800'000'000ULL,
      .max_dur_ps = 10'000'000ULL,
      .count = kNumEvents,
      .non_overlapping = true,
  }};
  data.groups = MakeSingleThreadProcessGroups(
      "NarrowFallbackThread", /*level_count=*/1, /*wide_name_ids=*/false,
      /*local_name_ids=*/{1u, 99999u});

  TestTimeline tl(color_palette_);
  tl.SetTimelineData(std::move(data));
  const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(pyr.has_pyramid);
  ASSERT_GE(pyr.levels[0].tiles.size(), 3u);

  auto avg3 = [](ImU32 c0, ImU32 c1, ImU32 c2, int shift) -> int {
    return (ColorChannel(c0, shift) + ColorChannel(c1, shift) +
            ColorChannel(c2, shift)) /
           3;
  };
  // Bin 0: equal-weight blend of (valid_color, kGreen, kBlue). Buggy caching of
  // prev_lid would blend (valid_color, kGreen, kGreen) instead.
  const ImU32 bin0_color = pyr.levels[0].tiles[0].blended_color;
  for (const int shift :
       {IM_COL32_R_SHIFT, IM_COL32_G_SHIFT, IM_COL32_B_SHIFT}) {
    EXPECT_NEAR(ColorChannel(bin0_color, shift),
                avg3(valid_color, kGreen, kBlue, shift), 2)
        << "shift=" << shift;
  }

  // Bin 1: equal-weight blend of (valid_color, empty_color, empty_color).
  const ImU32 bin1_color = pyr.levels[0].tiles[1].blended_color;
  for (const int shift :
       {IM_COL32_R_SHIFT, IM_COL32_G_SHIFT, IM_COL32_B_SHIFT}) {
    EXPECT_NEAR(ColorChannel(bin1_color, shift),
                avg3(valid_color, empty_color, empty_color, shift), 2)
        << "shift=" << shift;
  }

  // Bin 2: valid RLE hits still produce exact valid_color.
  EXPECT_EQ(pyr.levels[0].tiles[2].blended_color, valid_color);
}

TEST_F(RealTimelineImGuiFixture,
       ComputeSafeBinEndRelPsHandlesOverflowTimestampsAndLargeOriginUlpMargin) {
  // Part A: packed non-overlapping level whose level_max_ts * 1e6 exceeds 2^64
  // must fall back cleanly to ClampBinIndex without float-to-uint64 UB/trap.
  {
    constexpr int kNumEvents = 2500;
    constexpr uint64_t kLargeOriginPs = 18'440'000'000'000'000'000ULL;
    constexpr uint64_t kStepPs = 2'696'000'000'000ULL;  // ~6.74e15 ps span.
    constexpr uint64_t kOverflowDurPs = 100'000'000'000'000'000ULL;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", "OverflowOp"};
    data.ReservePacked(kNumEvents);
    data.time_origin_ps = kLargeOriginPs;
    for (int i = 0; i < kNumEvents - 1; ++i) {
      data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * kStepPs);
      data.packed_total_ps_.PushBack(500'000ULL);
      data.compact_name_u16_.push_back(0u);
    }
    data.packed_start_ps_.PushBack(static_cast<uint64_t>(kNumEvents - 1) *
                                   kStepPs);
    data.packed_total_ps_.PushBack(kOverflowDurPs);
    data.compact_name_u16_.push_back(0u);
    data.level_offsets = {0, kNumEvents};
    data.level_stats = {{.non_overlapping = true}};
    data.groups = MakeSingleThreadProcessGroups("OverflowTsThread", 1,
                                                /*wide_name_ids=*/false,
                                                /*local_name_ids=*/{1u});
    TestTimeline tl(color_palette_);
    tl.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    ASSERT_FALSE(pyr.levels[0].tiles.empty());
    const double expected_end_us =
        static_cast<double>(kLargeOriginPs +
                            static_cast<uint64_t>(kNumEvents - 1) * kStepPs) /
            1e6 +
        static_cast<double>(kOverflowDurPs) / 1e6;
    uint32_t total_count = 0;
    for (const Timeline::LevelMipTile& tile : pyr.levels[0].tiles) {
      EXPECT_TRUE(std::isfinite(tile.min_start));
      EXPECT_TRUE(std::isfinite(tile.max_end));
      EXPECT_GE(tile.max_end, tile.min_start);
      total_count += tile.count;
    }
    EXPECT_EQ(total_count, static_cast<uint32_t>(kNumEvents));
    EXPECT_DOUBLE_EQ(pyr.levels[0].tiles.back().max_end, expected_end_us);
    EXPECT_DOUBLE_EQ(pyr.level_max_ts, expected_end_us);
    EXPECT_TRUE(pyr.levels[0].prefix_max_ends.empty());
  }

  // Part A2: overflowing event starting its own new bin must preserve exact
  // double `max_end >= min_start` without wrapping modulo 2^64.
  {
    constexpr int kNumEvents = 2500;
    constexpr uint64_t kLargeOriginPs = 18'440'000'000'000'000'000ULL;
    constexpr uint64_t kLastRelPs = 6'000'000'000'000'000ULL;
    constexpr uint64_t kOverflowDurPs = 100'000'000'000'000'000ULL;
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", "OverflowNewBinOp"};
    data.ReservePacked(kNumEvents);
    data.time_origin_ps = kLargeOriginPs;
    for (int i = 0; i < kNumEvents - 1; ++i) {
      data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 1'000'000ULL);
      data.packed_total_ps_.PushBack(500'000ULL);
      data.compact_name_u16_.push_back(0u);
    }
    data.packed_start_ps_.PushBack(kLastRelPs);
    data.packed_total_ps_.PushBack(kOverflowDurPs);
    data.compact_name_u16_.push_back(0u);
    data.level_offsets = {0, kNumEvents};
    data.level_stats = {{.non_overlapping = true}};
    data.groups = MakeSingleThreadProcessGroups("OverflowNewBinThread", 1,
                                                /*wide_name_ids=*/false,
                                                /*local_name_ids=*/{1u});
    TestTimeline tl(color_palette_);
    tl.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    ASSERT_GE(pyr.levels[0].tiles.size(), 2u);
    const double expected_new_bin_end_us =
        static_cast<double>(kLargeOriginPs + kLastRelPs) / 1e6 +
        static_cast<double>(kOverflowDurPs) / 1e6;
    uint32_t total_count = 0;
    for (const Timeline::LevelMipTile& tile : pyr.levels[0].tiles) {
      EXPECT_TRUE(std::isfinite(tile.min_start));
      EXPECT_TRUE(std::isfinite(tile.max_end));
      EXPECT_GE(tile.max_end, tile.min_start);
      total_count += tile.count;
    }
    EXPECT_EQ(total_count, static_cast<uint32_t>(kNumEvents));
    EXPECT_EQ(pyr.levels[0].tiles.back().count, 1u);
    EXPECT_DOUBLE_EQ(pyr.levels[0].tiles.back().max_end,
                     expected_new_bin_end_us);
    EXPECT_TRUE(pyr.levels[0].prefix_max_ends.empty());
  }

  // Part B: at origin_ps >= 2^58 (~3.3 days uptime, 1 ULP == 64 ps), an event
  // right at bin 1's lower boundary must not be misclassified into bin 0.
  {
    constexpr ImU32 kRed = IM_COL32(220, 20, 20, 255);
    constexpr ImU32 kBlue = IM_COL32(20, 40, 220, 255);
    ASSERT_TRUE(color_palette_.SetTraceColors({kRed, kBlue}).ok());
    auto find_name_for_color = [&](ImU32 target) -> std::string {
      for (int idx = 0; idx < 256; ++idx) {
        std::string candidate = absl::StrCat("ulp_op_", idx);
        if (GetColorForId(candidate, {kRed, kBlue}) == target) {
          return candidate;
        }
      }
      return "";
    };
    const std::string red_name = find_name_for_color(kRed);
    const std::string blue_name = find_name_for_color(kBlue);
    ASSERT_FALSE(red_name.empty());
    ASSERT_FALSE(blue_name.empty());

    constexpr int kNumEvents = 2500;
    constexpr uint64_t kLargeOriginPs = 1ULL << 58;
    // Span = 204800 us -> bin0_width = 100 us.
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", red_name, blue_name};
    data.ReservePacked(kNumEvents);
    data.time_origin_ps = kLargeOriginPs;
    // Two events strictly inside bin 0 ([0, 100) us).
    PushPackedEvent(data, 0ULL, 1'000'000ULL, 0u);
    PushPackedEvent(data, 10'000'000ULL, 1'000'000ULL, 0u);
    // Event right at bin 1 boundary (+100 us + 1 ULP) with distinct blue color.
    PushPackedEvent(data, 100'000'064ULL, 1'000'000ULL, 1u);
    for (int i = 3; i < kNumEvents - 1; ++i) {
      PushPackedEvent(
          data, 200'000'000ULL + static_cast<uint64_t>(i - 3) * 80'000'000ULL,
          1'000'000ULL, 0u);
    }
    PushPackedEvent(data, 204'799'000'000ULL, 1'000'000ULL, 0u);
    data.level_offsets = {0, kNumEvents};
    data.level_stats = {{
        .min_start_ps = kLargeOriginPs,
        .max_end_ps = kLargeOriginPs + 204'800'000'000ULL,
        .max_dur_ps = 1'000'000ULL,
        .count = kNumEvents,
        .non_overlapping = true,
    }};
    data.groups = MakeSingleThreadProcessGroups("LargeOriginUlpThread", 1,
                                                /*wide_name_ids=*/false,
                                                /*local_name_ids=*/{1u, 2u});
    TestTimeline tl(color_palette_);
    tl.SetTimelineData(std::move(data));
    const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
    ASSERT_TRUE(pyr.has_pyramid);
    ASSERT_GE(pyr.levels[0].tiles.size(), 2u);
    EXPECT_EQ(pyr.levels[0].tiles[0].count, 2u);
    EXPECT_EQ(pyr.levels[0].tiles[0].blended_color, kRed);
    EXPECT_EQ(pyr.levels[0].tiles[1].count, 1u);
    EXPECT_EQ(pyr.levels[0].tiles[1].blended_color, kBlue);
  }
}

TEST_F(RealTimelineImGuiFixture,
       RecolorMipAndEntryColorsOnPaletteChangePreservesCoarseDownscale) {
  const size_t op_slot = FindTraceColorSlot(color_palette_, "op");
  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kGreen80).ok());

  TestTimeline tl(color_palette_);
  FlameChartTimelineData d = MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 1, .events_per_level = 80});
  const std::vector<Group> groups = d.groups;
  ConfigureCompactionBudget(tl, /*max_entries=*/70,
                            /*max_bytes=*/64u * 1024u * 1024u);
  tl.set_is_compacted(false);
  tl.SetTimelineData(std::move(d));
  tl.SetSearchQuery("op");
  tl.MarkCurrentDataAsFullOverview(
      Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  ASSERT_FALSE(tl.is_compacted());
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);

  tl.set_max_uncompacted_overview_entries_for_test(1000);
  tl.PrepareForFilteredRefetch();
  tl.ReleaseTimelineEntriesPreservingState();
  tl.SetLoadedActiveTracks({{1, 99}});
  FlameChartTimelineData filtered;
  filtered.interned_string_pool = {"", "op"};
  filtered.groups = groups;
  filtered.level_offsets = {0, 0};
  tl.SetTimelineData(std::move(filtered));
  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  ASSERT_FALSE(tl.is_compacted());
  ASSERT_TRUE(tl.level_mip_pyramids_for_test()[0].has_pyramid);

  ASSERT_TRUE(color_palette_.SetTraceColor(op_slot, kRed80).ok());
  {
    ScopedTimelineFrame frame(tl);
  }

  const Timeline::LevelMipPyramid& pyr = tl.level_mip_pyramids_for_test()[0];
  EXPECT_TRUE(pyr.has_pyramid);
  EXPECT_EQ(pyr.visible_event_count, 80u);
  EXPECT_TRUE(pyr.levels[1].tiles.empty());
  ASSERT_FALSE(pyr.levels[2].tiles.empty());
  EXPECT_EQ(pyr.levels[2].tiles[0].blended_color, kRed80);
}

TEST(FindVisibleTileRangeTest, RespectsIncludeStartEqualAndPrefixMaxEnds) {
  Timeline::LevelMipLevel monotonic_mip;
  monotonic_mip.tiles = {
      {.min_start = 0.0, .max_end = 10.0},
      {.min_start = 10.0, .max_end = 20.0},
      {.min_start = 20.0, .max_end = 30.0},
      {.min_start = 30.0, .max_end = 40.0},
  };

  // Both overloads default to inclusive start boundary.
  const internal::TileSliceRange span_default =
      internal::FindVisibleTileRange(monotonic_mip.tiles, 10.0, 20.0);
  const internal::TileSliceRange mip_default =
      internal::FindVisibleTileRange(monotonic_mip, 10.0, 20.0);
  EXPECT_EQ(span_default.first, 0u);
  EXPECT_EQ(span_default.last, 3u);
  EXPECT_EQ(mip_default.first, 0u);
  EXPECT_EQ(mip_default.last, 3u);

  const internal::TileSliceRange inclusive =
      internal::FindVisibleTileRange(monotonic_mip.tiles, 10.0, 20.0, {},
                                     internal::TileStartBoundary::kInclusive);
  EXPECT_EQ(inclusive.first, 0u);
  EXPECT_EQ(inclusive.last, 3u);

  const internal::TileSliceRange exclusive =
      internal::FindVisibleTileRange(monotonic_mip, 10.0, 20.0,
                                     internal::TileStartBoundary::kExclusive);
  EXPECT_EQ(exclusive.first, 1u);
  EXPECT_EQ(exclusive.last, 3u);

  Timeline::LevelMipLevel non_monotonic_mip;
  non_monotonic_mip.tiles = {
      {.min_start = 0.0, .max_end = 50.0},
      {.min_start = 5.0, .max_end = 10.0},
      {.min_start = 12.0, .max_end = 25.0},
      {.min_start = 30.0, .max_end = 35.0},
  };
  non_monotonic_mip.prefix_max_ends = {50.0, 50.0, 50.0, 50.0};

  const internal::TileSliceRange nm_inclusive =
      internal::FindVisibleTileRange(non_monotonic_mip, 15.0, 25.0,
                                     internal::TileStartBoundary::kInclusive);
  EXPECT_EQ(nm_inclusive.first, 0u);
  EXPECT_EQ(nm_inclusive.last, 3u);

  const internal::TileSliceRange nm_exclusive =
      internal::FindVisibleTileRange(non_monotonic_mip, 50.0, 60.0,
                                     internal::TileStartBoundary::kExclusive);
  EXPECT_EQ(nm_exclusive.first, 4u);
  EXPECT_EQ(nm_exclusive.last, 4u);
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationPyramidHandlesCompactedFlagAndOverviewRestore) {
  // 1. Server-downsampled trace sets is_compacted=true without locally
  // compacting raw events: lazy pyramid construction must still succeed.
  timeline_.set_full_fidelity_mode(false);
  timeline_.set_incremental_fetch_enabled(false);
  timeline_.set_is_compacted(true);
  LoadTimelineWithRange(timeline_,
                        MakePackedProcessTimeline(PackedProcessSpec{
                            .num_levels = 1, .events_per_level = 300}),
                        {0.0, 3000.0});
  ASSERT_TRUE(timeline_.is_compacted());
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());
  std::vector<Pixel> bins;
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/1, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), 1500.0, 1e-2);
  EXPECT_GT(SumOccupiedBinsUs(bins), 0.0);

  // 2. Local compaction builds pre-compaction pyramids and marks levels
  // raw_events_compacted. Stashing and restoring SavedFullOverview must retain
  // process_utilization_all_built so post-restore rebuild calls do not clobber
  // pre-compaction pyramids with compacted raw data.
  ConfigureCompactionPolicy(timeline_, CompactionMode::kForceCompact);
  timeline_.SetTimelineData(MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 2, .events_per_level = 300}));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  const double pre_compaction_sum = ProcessPyramidOccupiedUs(timeline_);
  EXPECT_NEAR(pre_compaction_sum, 3000.0, 1e-2);

  timeline_.MarkCurrentDataAsFullOverview();
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  ASSERT_TRUE(timeline_.HasSavedFullOverview());
  // Load a zoomed slice (resets process_utilization_pyramids_,
  // process_utilization_index_by_range_, and process_utilization_all_built_),
  // then restore the compacted overview. Both TryAccumulate and
  // ensure_process_utilization_pyramids_for_test must preserve the exact
  // pre-compaction pyramid.
  ConfigureCompactionPolicy(timeline_, CompactionMode::kAllowUncompacted);
  timeline_.SetTimelineData(MakePackedProcessTimeline(
      PackedProcessSpec{.num_levels = 2, .events_per_level = 10}));
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), pre_compaction_sum, 1e-2);

  // 2b. RestoreSavedFullOverview clears zoomed-slice negative cache entries so
  // an overview process that had <256 events in the zoomed slice can still be
  // built lazily after zoom-out.
  {
    TestTimeline restore_timeline(color_palette_);
    ConfigureCompactionPolicy(restore_timeline,
                              CompactionMode::kAllowUncompacted);
    restore_timeline.set_full_fidelity_mode(true);
    LoadTimelineWithRange(
        restore_timeline,
        MakeTwoSiblingProcessesData(SiblingStorageKind::kUnpacked),
        {0.0, 3000.0});
    restore_timeline.MarkCurrentDataAsFullOverview();
    // Build only P1 [1, 2) before stashing ->
    // process_utilization_all_built_=false.
    EXPECT_TRUE(restore_timeline.TryAccumulateProcessUtilizationForTest(
        1, 2, 0.1, 300, bins));
    restore_timeline.PrepareForFilteredRefetch();
    restore_timeline.ReleaseTimelineEntriesPreservingState();
    ASSERT_TRUE(restore_timeline.HasSavedFullOverview());
    // Zoomed slice has only 2 events in P0 [0, 1) -> negative-caches (0, 1).
    restore_timeline.SetTimelineData(
        MakeSingleLevelRunsData("P0", {{.count = 2, .duration_us = 1.0}}));
    EXPECT_FALSE(restore_timeline.TryAccumulateProcessUtilizationForTest(
        0, 1, 0.1, 300, bins));
    // Restoring overview must clear negative cache so P0 [0, 1) builds.
    ASSERT_TRUE(restore_timeline.RestoreSavedFullOverview());
    EXPECT_TRUE(restore_timeline.TryAccumulateProcessUtilizationForTest(
        0, 1, 0.1, 300, bins));
  }

  // 3. When a zoomed slice borrows a raw_events_compacted MIP pyramid on an
  // empty level, EnsureProcessUtilizationPyramidForRange rejects ranges
  // overlapping that compacted level without blocking uncompacted siblings.
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  FlameChartTimelineData zoomed = MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 2,
      .events_per_level = 300,
      .time_origin_ps = 10'000'000ULL,
  });
  // Empty level 0 borrows the overview pyramid (raw_events_compacted = true,
  // level_min_ts = 0.0); level 1 retains 600 uncompacted events starting at
  // 10.0 us (`level_offsets.back() == 600`).
  zoomed.level_offsets = {0, 0, 600};
  zoomed.groups[2].name_offset = 0;
  ConfigureCompactionPolicy(timeline_, CompactionMode::kAllowUncompacted);
  timeline_.SetLoadedActiveTracks({{1, 2}});
  timeline_.SetTimelineData(std::move(zoomed));
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  ASSERT_FALSE(timeline_.is_level_raw_events_compacted_for_test(1));
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  // Verify the compacted-overlapping range was negative-cached on the first
  // call: clearing raw_events_compacted must not trigger a rebuild on retry.
  timeline_.mutable_level_mip_pyramids_for_test()[0].raw_events_compacted =
      false;
  EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/0, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  timeline_.mutable_level_mip_pyramids_for_test()[0].raw_events_compacted =
      true;
  EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(
      /*start_level=*/1, /*end_level=*/2, /*px_per_time_unit_val=*/0.1,
      /*num_bins=*/300, bins));
  // Calling BuildProcessUtilizationPyramids across the range with a borrowed
  // compacted level exercises skipping raw_events_compacted in
  // CollectProcessRangeBounds: min_ts must stay 10.0 (not 0.0 from borrowed
  // level 0).
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_DOUBLE_EQ(
      timeline_.process_utilization_pyramids_for_test()[0].levels[0].min_ts,
      10.0);

  // 4. Reloading new data after negative-caching (0, 1) on a small timeline
  // must clear `process_utilization_attempted_ranges_` so
  // EnsureProcessUtilizationPyramidForRange builds on the new data.
  {
    TestTimeline reload_timeline(color_palette_);
    LoadTimelineWithRange(
        reload_timeline,
        MakeSingleLevelRunsData("SmallP", {{.count = 10, .duration_us = 1.0}}),
        {0.0, 3000.0});
    EXPECT_FALSE(reload_timeline.TryAccumulateProcessUtilizationForTest(
        0, 1, 0.1, 300, bins));
    reload_timeline.SetTimelineData(MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 1, .events_per_level = 300}));
    EXPECT_TRUE(reload_timeline.TryAccumulateProcessUtilizationForTest(
        0, 1, 0.1, 300, bins));
  }
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationPyramidSubnormalSpansAndClampedMalformedDurations) {
  // 1. Subnormal reciprocal overflow (span = 1e-307 -> bw0 > 0, inv_bw0 = +inf)
  // and bin-width underflow (span = denorm_min -> bw0 == 0) must reject cleanly
  // without NaN cast UB or WASM traps.
  for (const double tiny_span :
       {1e-307, std::numeric_limits<double>::denorm_min()}) {
    LoadTimelineWithRange(
        timeline_,
        MakeSingleLevelRunsData(
            "TinyP", {{.count = 259}, {.count = 1, .duration_us = tiny_span}}),
        {0.0, 1.0});
    std::vector<Pixel> bins;
    EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(
        /*start_level=*/0, /*end_level=*/1, /*px_per_time_unit_val=*/1.0,
        /*num_bins=*/100, bins))
        << "tiny_span=" << tiny_span;
    EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty())
        << "tiny_span=" << tiny_span;
  }

  // 2. Malformed +inf and negative durations must clamp consistently whether
  // process bounds are collected via raw record_event (levels < 129 events so
  // LevelMipPyramid is inactive) or via LevelMipPyramid (single 300-event
  // level).
  auto make_malformed_data = [](int num_levels, int per_level) {
    FlameChartTimelineData data;
    AttachCollapsedProcessGroups(data, "MalformedP", num_levels,
                                 /*thread_prefix=*/"T");
    data.level_offsets = {0};
    for (int lvl = 0; lvl < num_levels; ++lvl) {
      for (int i = 0; i < per_level; ++i) {
        data.entry_names.push_back("op");
        data.entry_levels.push_back(static_cast<uint16_t>(lvl));
        const int global_i = lvl * per_level + i;
        data.entry_start_times.push_back(static_cast<double>(global_i) * 10.0);
        if (global_i == 5) {
          data.entry_total_times.push_back(
              std::numeric_limits<double>::infinity());
        } else if (global_i == num_levels * per_level - 1) {
          data.entry_total_times.push_back(-50.0);
        } else {
          data.entry_total_times.push_back(5.0);
        }
      }
      data.level_offsets.push_back(data.entry_start_times.size());
    }
    return data;
  };

  // 3 levels x 100 events (< 129 per level): LevelMipPyramid stays inactive so
  // CollectProcessRangeBounds executes raw record_event directly.
  TestTimeline without_level_mip(color_palette_);
  without_level_mip.SetTimelineData(make_malformed_data(3, 100));
  ASSERT_FALSE(without_level_mip.level_mip_pyramids_for_test()[0].has_pyramid);
  without_level_mip.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(without_level_mip.process_utilization_pyramids_for_test().size(),
            1u);

  TestTimeline with_level_mip(color_palette_);
  with_level_mip.SetTimelineData(make_malformed_data(1, 300));
  with_level_mip.ensure_level_mip_pyramid_for_test(0);
  ASSERT_TRUE(with_level_mip.level_mip_pyramids_for_test()[0].has_pyramid);
  with_level_mip.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(with_level_mip.process_utilization_pyramids_for_test().size(), 1u);

  const Timeline::ProcessUtilizationMip& raw_scan_mip =
      without_level_mip.process_utilization_pyramids_for_test()[0].levels[0];
  const Timeline::ProcessUtilizationMip& level_mip_backed =
      with_level_mip.process_utilization_pyramids_for_test()[0].levels[0];
  EXPECT_DOUBLE_EQ(raw_scan_mip.min_ts, 0.0);
  EXPECT_DOUBLE_EQ(raw_scan_mip.min_ts, level_mip_backed.min_ts);
  EXPECT_DOUBLE_EQ(raw_scan_mip.bin_width_us, 2990.0 / 2048.0);
  EXPECT_DOUBLE_EQ(raw_scan_mip.bin_width_us, level_mip_backed.bin_width_us);
  EXPECT_NEAR(SumOccupiedBinsUs(raw_scan_mip.occupied_us_bins), 298.0 * 5.0,
              1e-2);
  EXPECT_NEAR(SumOccupiedBinsUs(level_mip_backed.occupied_us_bins), 298.0 * 5.0,
              1e-2);
}

TEST_F(RealTimelineImGuiFixture,
       AccumulateLevelUtilizationDenseFallbackHandlesCorruptCsrAndOverlaps) {
  // 1. Dense uncompacted contiguous, positive corrupt-CSR, and negative
  // corrupt-CSR levels (> 8 * 2048 events, 10% duty cycle: [base+i*10, +1]).
  // When visible_events_count > 8 * 2048, selected_mip=0 spreads uniform ~0.1
  // density across idle pixel 5 (whereas raw accumulation yields bins[5]==0.0
  // and bins[0]==1.0). The negative-timestamp case ensures out-of-range CSR
  // sentinels in the upper-bound PartitionPoint return true rather than falling
  // through to EntryStartUs(invalid) == 0.0 > visible_end == -1.0.
  struct DenseFallbackCase {
    absl::string_view label;
    bool contiguous;
    Microseconds start_base;
    Microseconds range_end;
    bool check_narrow_and_mid;
  };
  constexpr std::array<DenseFallbackCase, 3> kDenseCases = {{
      {"contiguous", true, 0.0, 200000.0, true},
      {"corrupt_csr", false, 0.0, 200000.0, true},
      {"neg_corrupt_csr", false, -200010.0, -1.0, false},
  }};
  constexpr int kDenseEventCount = 20000;
  for (const DenseFallbackCase& test_case : kDenseCases) {
    FlameChartTimelineData data = MakeSingleLevelRunsData(
        test_case.label, {{.count = kDenseEventCount,
                           .start_us = test_case.start_base,
                           .step_us = 10.0,
                           .duration_us = 1.0}});
    if (!test_case.contiguous) {
      AttachCorruptCsrMidpointSentinels(data, kDenseEventCount);
    }
    LoadTimelineWithRange(timeline_, std::move(data),
                          {test_case.start_base, test_case.range_end});

    // Full range: 20,000 visible events > 8 * 2048 -> selected_mip = 0.
    const std::vector<Pixel> dense_bins =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    ASSERT_EQ(dense_bins.size(), 200u) << test_case.label;
    EXPECT_GT(dense_bins[5], 0.0f) << test_case.label;
    EXPECT_LT(dense_bins[0], 0.5f) << test_case.label;

    if (test_case.check_narrow_and_mid) {
      // Narrow range: 20 visible events <= 8 * 2048 -> raw scan.
      timeline_.SetVisibleRange({0.0, 200.0}, /*animate=*/false);
      const std::vector<Pixel> narrow_bins =
          timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
      ASSERT_EQ(narrow_bins.size(), 200u) << test_case.label;
      EXPECT_FLOAT_EQ(narrow_bins[0], 1.0f) << test_case.label;
      EXPECT_FLOAT_EQ(narrow_bins[5], 0.0f) << test_case.label;

      // Mid-range query on corrupt CSR exercises lower-bound PartitionPoint
      // out-of-range guards.
      if (!test_case.contiguous) {
        timeline_.SetVisibleRange({100000.0, 100200.0}, /*animate=*/false);
        const std::vector<Pixel> mid_bins =
            timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
        ASSERT_EQ(mid_bins.size(), 200u);
        EXPECT_FLOAT_EQ(mid_bins[0], 1.0f);
      }
    }
  }

  // 2. Exact threshold boundary (8 * 2048 = 16384 vs 16385 visible events)
  // pins `>`, threshold `8`, `end <= visible_start`, `!(visible_end < start)`,
  // and `start + ClampNonNegativeDuration(dur)`.
  {
    timeline_.set_data_time_range({0.0, 163850.0});
    timeline_.SetTimelineData(MakeSingleLevelRunsData(
        "ThreshP", {{.count = 16385, .step_us = 10.0, .duration_us = 1.0}}));
    // Event 16384 starts at exactly visible_end (163840.0): count = 16385 >
    // 16384 -> MIP level-0 fallback triggers.
    timeline_.SetVisibleRange({0.0, 163840.0}, /*animate=*/false);
    EXPECT_GT(timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200)[5],
              0.0f);
    // Event 0 ends at 1.0 > visible_start=0.5: count = 16385 > 16384 -> MIP.
    timeline_.SetVisibleRange({0.5, 163840.0}, /*animate=*/false);
    EXPECT_GT(timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200)[5],
              0.0f);
    // Event 0 ends at exactly visible_start (1.0): count = 16384 == 8*2048 ->
    // stays on raw scan (pixel 5 inside idle gap [1, 10) is 0.0).
    timeline_.SetVisibleRange({1.0, 163840.0}, /*animate=*/false);
    const std::vector<Pixel> at_exact =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    EXPECT_FLOAT_EQ(at_exact[5], 0.0f);
    EXPECT_FLOAT_EQ(at_exact[9], 1.0f);
  }

  // 3. Overlapping spans with non-monotonic end times: raw_prefix_max_ends
  // prevents undercounting the 10,001 long spans [0, 60000] when querying
  // [50000, 56000]. MIP level-0 caps per-tile density <= 1.0 (bins[0] <= 5.0),
  // whereas an O(N) raw fallback would accumulate >= 10001.0 in bins[0].
  timeline_.set_data_time_range({0.0, 60000.0});
  timeline_.SetVisibleRange({50000.0, 56000.0}, /*animate=*/false);
  timeline_.SetTimelineData(MakeSingleLevelRunsData(
      "OverlapP",
      {{.count = 10001, .start_us = 0.0, .duration_us = 60000.0},
       {.count = 10001,
        .start_us = 10000.0,
        .step_us = 1.0,
        .duration_us = 1.0},
       {.count = 2, .start_us = 55000.0, .step_us = 1.0, .duration_us = 1.0}}));
  const std::vector<Pixel> overlap_bins =
      timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
  ASSERT_EQ(overlap_bins.size(), 200u);
  EXPECT_GT(overlap_bins[0], 0.0f);
  EXPECT_LE(overlap_bins[0], 5.0f);

  // 4. Overlapping boundary pinning absl::c_upper_bound (strictly >
  // visible_start vs lower_bound >= visible_start): event 0 ends at exactly
  // visible_start (50000.0) followed by 16,384 shorter events (populating
  // raw_prefix_max_ends with 50000.0 across indices 0..16384) and 16 events at
  // [55000, 56000]. upper_bound skips the first 16,385 events (count=16 <=
  // 16384 -> raw scan -> bin 500 >= 15.0f), whereas lower_bound would count all
  // 16,401 events (> 16384) and trigger MIP fallback (capping bin 500 <= 2.0f).
  timeline_.set_data_time_range({0.0, 56000.0});
  timeline_.SetTimelineData(MakeSingleLevelRunsData(
      "UbP", {{.count = 1, .start_us = 0.0, .duration_us = 50000.0},
              {.count = 16384, .start_us = 0.0, .duration_us = 100.0},
              {.count = 16, .start_us = 55000.0, .duration_us = 1000.0}}));
  // bw0 = 56000 / 2048 = 27.34 us; px_per_us = 0.1 -> max_bw = 20.0 < 27.34 so
  // SelectMipLevel returns -1 and AccumulateLevelUtilization checks raw budget.
  timeline_.SetVisibleRange({50000.0, 56000.0}, /*animate=*/false);
  const std::vector<Pixel> upper_bound_bins =
      timeline_.AccumulateLevelUtilizationForTest(0, 0.1, 600);
  ASSERT_EQ(upper_bound_bins.size(), 600u);
  // t=55000 maps to x = (55000 - 50000) * 0.1 = 500.
  EXPECT_GE(upper_bound_bins[500], 15.0f);

  // 5. Dense unsorted level (`!all_levels_start_sorted`): 8,000 overlapping
  // events in [0, 10] followed by 9,000 late events at [100000, 100005] and 6
  // trailing [0, 10] events. Without the `all_levels_start_sorted` guard,
  // `PartitionPoint` under-counts to 8,000 (<= 16,384) and stays on raw scan
  // (accumulating 8,000.0 in bin 0); with the guard, MIP level-0 fallback
  // triggers and caps bin 0 density <= 5.0.
  {
    FlameChartTimelineData unsorted = MakeSingleLevelRunsData(
        "UnsortedDenseP",
        {{.count = 8000, .start_us = 0.0, .duration_us = 10.0},
         {.count = 9000, .start_us = 100000.0, .duration_us = 5.0},
         {.count = 6, .start_us = 0.0, .duration_us = 10.0}});
    unsorted.all_levels_start_sorted = false;
    timeline_.set_data_time_range({0.0, 200000.0});
    timeline_.SetTimelineData(std::move(unsorted));
    timeline_.SetVisibleRange({0.0, 1000.0}, /*animate=*/false);
    const std::vector<Pixel> unsorted_bins =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    ASSERT_EQ(unsorted_bins.size(), 200u);
    EXPECT_GT(unsorted_bins[0], 0.0f);
    EXPECT_LE(unsorted_bins[0], 5.0f);
  }
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationCompactedMipAndGroupCacheEdges) {
  // 1. Compacted level fallback selects the exact finest available MIP level:
  // place event 0 at [0, 5] and event 1 at [35, 40] (separate bins in the
  // finest active MIP, merged in the next coarser MIP), with remaining events
  // starting at 50 us. Pixel 20 (t=20 us) is 0.0 ONLY when the finest active
  // MIP (m=0 for 2500 events, m=1 for 600 events) is chosen instead of coarser.
  for (const int events_per_level : {2500, 600}) {
    FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
        .num_levels = 1, .events_per_level = 0, .expanded = false});
    data.ReservePacked(static_cast<size_t>(events_per_level));
    PushPackedNamedEvent(data, 0ULL, 5'000'000ULL);
    PushPackedNamedEvent(data, 35'000'000ULL, 5'000'000ULL);
    for (int i = 2; i < events_per_level; ++i) {
      PushPackedNamedEvent(
          data, 50'000'000ULL + static_cast<uint64_t>(i - 2) * 10'000'000ULL,
          5'000'000ULL);
    }
    data.level_offsets = {0, static_cast<size_t>(events_per_level)};
    ConfigureCompactionPolicy(timeline_, CompactionMode::kForceCompact);
    timeline_.SetTimelineData(std::move(data));
    ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
    timeline_.SetVisibleRange({0.0, 200.0}, /*animate=*/false);
    const std::vector<Pixel> bins =
        timeline_.AccumulateLevelUtilizationForTest(0, 1.0, 200);
    ASSERT_EQ(bins.size(), 200u);
    EXPECT_GT(bins[2], 0.0f) << "n=" << events_per_level;
    EXPECT_FLOAT_EQ(bins[20], 0.0f) << "n=" << events_per_level;
  }

  // 2. CompactTimelineDataToMipOverviewInternal with 2 sibling processes when
  // !process_utilization_all_built_ (only P0 lazily built -> compaction must
  // still build both P0 & P1) and when process_utilization_all_built_ (both
  // already built).
  for (const bool prebuild_all : {false, true}) {
    TestTimeline timeline(color_palette_);
    ConfigureCompactionPolicy(timeline, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(
        timeline, MakeTwoSiblingProcessesData(SiblingStorageKind::kPacked),
        {0.0, 3000.0});
    std::vector<Pixel> bins;
    if (prebuild_all) {
      timeline.ensure_process_utilization_pyramids_for_test();
    } else {
      EXPECT_TRUE(timeline.TryAccumulateProcessUtilizationForTest(0, 1, 0.1,
                                                                  300, bins));
    }
    ConfigureCompactionPolicy(timeline, CompactionMode::kForceCompact);
    timeline.CompactTimelineDataToMipOverview();
    ASSERT_EQ(timeline.process_utilization_pyramids_for_test().size(), 2u);
    EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline, /*index=*/1), 1500.0, 1e-2);
  }

  // 3. Non-empty levels with zero total events hits early return in
  // BuildProcessUtilizationPyramids; 255 events (< kMinEvents=256) returns
  // nullopt (pinning the exact 256 threshold).
  {
    FlameChartTimelineData zero_events;
    zero_events.level_offsets = {0, 0};
    timeline_.set_is_compacted(false);
    timeline_.SetTimelineData(std::move(zero_events));
    timeline_.ensure_process_utilization_pyramids_for_test();
    EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());

    timeline_.SetTimelineData(MakeSingleLevelRunsData(
        "BelowMinP", {{.count = 255, .step_us = 10.0, .duration_us = 5.0}}));
    timeline_.ensure_process_utilization_pyramids_for_test();
    EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());
  }

  // 4. Cache lookup with matching start_level & differing end_level,
  // non-flame kProcessNestingLevel group skipped (even with matching range),
  // GetProcessEndLevel mismatch, SelectMipLevel returning -1 when zoomed past
  // finest bin, and SelectMipLevel selecting coarsest m=2 when zoomed out.
  {
    FlameChartTimelineData data = MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 2, .events_per_level = 300});
    Group counter_proc = MakeProcessGroup("CounterProc", 0, 0, false, 99);
    counter_proc.type = Group::Type::kCounter;
    data.groups.insert(data.groups.begin(), counter_proc);
    ConfigureCompactionPolicy(timeline_, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(timeline_, std::move(data), {0.0, 3000.0});
    std::vector<Pixel> bins;
    EXPECT_TRUE(
        timeline_.TryAccumulateProcessUtilizationForTest(0, 2, 0.1, 300, bins));
    // Zoomed past finest bin (~1.46 us) -> SelectMipLevel returns -1.
    EXPECT_FALSE(timeline_.TryAccumulateProcessUtilizationForTest(0, 2, 100.0,
                                                                  300, bins));
    // Same start_level=0, different end_level=1 -> misses cache and group scan.
    EXPECT_TRUE(
        timeline_.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 2u);
    EXPECT_EQ(timeline_.process_utilization_pyramids_for_test()[0].group_index,
              1);
    EXPECT_EQ(timeline_.process_utilization_pyramids_for_test()[1].group_index,
              -1);

    // Non-flame process group whose GetProcessEndLevel matches [0, 1) must
    // still be skipped (group_index remains -1).
    FlameChartTimelineData counter_only = MakePackedProcessTimeline(
        PackedProcessSpec{.num_levels = 1, .events_per_level = 300});
    counter_only.groups[0].type = Group::Type::kCounter;
    timeline_.SetTimelineData(std::move(counter_only));
    EXPECT_TRUE(
        timeline_.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    EXPECT_EQ(timeline_.process_utilization_pyramids_for_test()[0].group_index,
              -1);

    // SelectMipLevel chooses coarsest m=2 (bw2=20us) over m=1 (bw1=5us): 255
    // events inside [0, 4] us and 1 event at [2559, 2560] us leave [10, 15] us
    // empty in m=1 (bin 2) but covered by bin 0 of m=2 ([0, 20) us).
    LoadTimelineWithRange(
        timeline_,
        MakeSingleLevelRunsData(
            "CoarseP", {{.count = 255, .step_us = 0.01, .duration_us = 1.0},
                        {.count = 1, .start_us = 2559.0, .duration_us = 1.0}}),
        {0.0, 2560.0});
    // bw2 = 2560/128 = 20us; px_per_us = 0.125 -> max_bw = 2.5/0.125 = 20us ->
    // selects m=2, making pixel 1 ([8, 16) us) positive only on m=2.
    EXPECT_TRUE(timeline_.TryAccumulateProcessUtilizationForTest(0, 1, 0.125,
                                                                 320, bins));
    ASSERT_GE(bins.size(), 2u);
    EXPECT_GT(bins[1], 0.0f);
  }
}

TEST_F(RealTimelineImGuiFixture, ProcessUtilizationCsrAndPackedFastPathEdges) {
  // 1. CSR fallback in both CollectProcessRangeBounds and
  // BuildProcessUtilizationPyramidForRange (3 levels * 100 events < 129 so
  // level MIPs stay inactive) with < 0 and >= total_events CSR indices, unique
  // min_ts on idx==0 (pins idx < 0 vs idx <= 0), NaN start time, and stale
  // level_stats count mismatch.
  {
    FlameChartTimelineData csr;
    AttachCollapsedProcessGroups(csr, "CsrP", /*num_levels=*/3,
                                 /*thread_prefix=*/"T");
    csr.level_offsets = {0};
    for (int lvl = 0; lvl < 3; ++lvl) {
      for (int i = 0; i < 100; ++i) {
        const int idx = static_cast<int>(csr.entry_start_times.size());
        csr.entry_names.push_back("op");
        csr.entry_levels.push_back(static_cast<uint16_t>(lvl));
        const double start =
            (lvl == 0 && i == 0)
                ? 50.0
                : ((lvl == 0 && i == 10)
                       ? std::numeric_limits<double>::quiet_NaN()
                       : 100.0 + static_cast<double>(i) * 10.0);
        csr.entry_start_times.push_back(start);
        csr.entry_total_times.push_back(5.0);
        if (lvl == 0 && i == 2) csr.level_event_indices.push_back(-1);
        if (lvl == 0 && i == 4) csr.level_event_indices.push_back(300);
        csr.level_event_indices.push_back(idx);
      }
      csr.level_offsets.push_back(csr.level_event_indices.size());
    }
    // Stale level_stats count mismatch on level 0 forces fallback past stats.
    csr.level_stats = {{.min_start_ps = 0, .max_end_ps = 1000, .count = 1}};
    timeline_.SetTimelineData(std::move(csr));
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    const Timeline::ProcessUtilizationMip& csr_mip0 =
        timeline_.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(csr_mip0.min_ts, 50.0);
    EXPECT_NEAR(SumOccupiedBinsUs(csr_mip0.occupied_us_bins), 299.0 * 5.0,
                1e-2);
  }

  // 2. Non-finite -inf start time with valid level_stats pins !isfinite(s) in
  // accumulate_span (without it, e = -inf <= b0_end would falsely add 5.0 us).
  {
    FlameChartTimelineData neg_inf_start = MakeSingleLevelRunsData(
        "NegInfS", {{.count = 260, .step_us = 10.0, .duration_us = 5.0}});
    neg_inf_start.entry_start_times[10] =
        -std::numeric_limits<double>::infinity();
    neg_inf_start.level_stats = {
        {.min_start_ps = 0, .max_end_ps = 2'600'000'000ULL, .count = 260u}};
    timeline_.SetTimelineData(std::move(neg_inf_start));
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), 259.0 * 5.0, 1e-2);
  }

  // 3. Contiguous partially packed (packed_start_ps_ present, packed_total_ps_
  // empty -> legacy entry_total_times fallback).
  {
    FlameChartTimelineData half_packed;
    AttachCollapsedProcessGroups(half_packed, "HalfP", /*num_levels=*/1,
                                 /*thread_prefix=*/"T");
    half_packed.packed_start_ps_.Reserve(260);
    for (int i = 0; i < 260; ++i) {
      half_packed.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                            10'000'000ULL);
      half_packed.entry_total_times.push_back(4.0);
      half_packed.entry_names.push_back("op");
      half_packed.entry_levels.push_back(0);
    }
    half_packed.level_offsets = {0, 260};
    timeline_.SetTimelineData(std::move(half_packed));
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), 260.0 * 4.0, 1e-2);
  }

  // 4. Packed fast-path edge branches:
  // - level 0 (sorted, non-overlapping): single-event run straddling b0_end at
  //   j=0 (guards run_end <= j + 1 underflow), 2-event run spilling into an
  //   empty bin 3 (guards last_fits_in_bin), unsorted pair triggering
  //   span_cap_ps underflow guard, zero-duration isolated event, and 2-event
  //   run in bin 2047 (max_b0) with rounding s+d > b0_end.
  // - level 1 (overlapping): max_b0 rounding event via accumulate_span.
  {
    constexpr uint64_t kOriginPs = 1'000'000ULL;
    constexpr uint64_t kBigSpanPs = 3'000'000'000'014ULL;
    constexpr uint64_t kEndDurPs = 333'333ULL;
    constexpr uint64_t kBigEndRelPs = kBigSpanPs - kEndDurPs;
    FlameChartTimelineData packed;
    AttachCollapsedProcessGroups(packed, "PackedEdgeP", /*num_levels=*/2,
                                 /*thread_prefix=*/"T");
    packed.time_origin_ps = kOriginPs;
    packed.all_levels_start_sorted = true;
    packed.interned_string_pool = {"", "op"};
    // Event j=0 alone in bin 0 straddling b0_end (~1464.8 us) into bin 1.
    PushPackedNamedEvent(packed, 1'000'000'000ULL, 1'000'000'000ULL);
    // 2-event run in bin 2 ([2929.7, 4394.5) us), 2nd event spills into bin 3.
    PushPackedNamedEvent(packed, 3'000'000'000ULL, 100'000'000ULL);
    PushPackedNamedEvent(packed, 4'000'000'000ULL, 1'000'000'000ULL);
    // Unsorted pair in bin 6 ([8789, 10253) us): triggers span_cap_ps guard.
    PushPackedNamedEvent(packed, 9'050'000'000ULL, 10'000'000ULL);
    PushPackedNamedEvent(packed, 9'010'000'000ULL, 1'000'000ULL);
    // Single-event isolated bin with dur_raw == 0.
    PushPackedNamedEvent(packed, 20'000'000'000ULL, 0ULL);
    // 255 filler events across interior bins.
    for (int i = 0; i < 255; ++i) {
      PushPackedNamedEvent(
          packed,
          100'000'000'000ULL + static_cast<uint64_t>(i) * 10'000'000'000ULL,
          1'000'000'000ULL);
    }
    // Two events in bin 2047 (max_b0), second ending slightly past b0_end.
    PushPackedNamedEvent(packed, kBigEndRelPs - 500'000ULL, 100'000ULL);
    PushPackedNamedEvent(packed, kBigEndRelPs, kEndDurPs);
    const size_t lvl0_end = packed.total_events();
    // Level 1: overlapping max_b0 rounding event via accumulate_span.
    PushPackedNamedEvent(packed, kBigEndRelPs, kEndDurPs);
    const size_t lvl1_end = packed.total_events();
    packed.level_offsets = {0, lvl0_end, lvl1_end};
    packed.level_stats = {
        {.min_start_ps = kOriginPs,
         .max_end_ps = kOriginPs + kBigSpanPs,
         .count = static_cast<uint32_t>(lvl0_end),
         .non_overlapping = true},
        {.min_start_ps = kOriginPs,
         .max_end_ps = kOriginPs + kBigSpanPs,
         .count = 1u,
         .non_overlapping = false},
    };
    timeline_.SetTimelineData(std::move(packed));
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    const std::vector<float>& edge_bins =
        timeline_.process_utilization_pyramids_for_test()[0]
            .levels[0]
            .occupied_us_bins;
    // Bin 3 is otherwise empty and receives spillover only from bin 2's tail.
    EXPECT_GT(edge_bins[3], 500.0f);
    const double expected_us = 1000.0 + 100.0 + 1000.0 + 10.0 + 1.0 + 255000.0 +
                               0.1 +
                               2.0 * (static_cast<double>(kEndDurPs) * 1e-6);
    EXPECT_NEAR(SumOccupiedBinsUs(edge_bins), expected_us, 1.0);
  }

  // 5. Packed overflow start with zero duration and unsorted non-overlapping
  // fallback (all_levels_start_sorted=false with non_overlapping=true).
  for (const bool sorted : {true, false}) {
    FlameChartTimelineData data = MakePackedProcessTimeline(PackedProcessSpec{
        .num_levels = 1,
        .events_per_level = 259,
        .time_origin_ps = 1'000'000ULL,
        .start_step_ps = 10'000'000ULL,
        .dur_ps = 2'000'000ULL,
        .expanded = false,
        .all_levels_start_sorted = sorted,
        .populate_level_stats = true,
        .non_overlapping = true,
    });
    constexpr uint64_t kOvStartPs = (1ULL << 49);
    PushPackedNamedEvent(data, kOvStartPs, 0ULL);
    data.level_offsets[1] = 260;
    data.level_stats[0].max_end_ps = data.time_origin_ps + kOvStartPs;
    data.level_stats[0].count = 260u;
    timeline_.SetTimelineData(std::move(data));
    timeline_.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
    EXPECT_NEAR(ProcessPyramidOccupiedUs(timeline_), 259.0 * 2.0, 0.05)
        << "sorted=" << sorted;
  }
}

TEST_F(RealTimelineImGuiFixture, CollectProcessRangeBoundsHonorsMipGuards) {
  constexpr Microseconds kSentinelMinTs = 50.0;
  constexpr Microseconds kSentinelMaxTs = 4050.0;
  constexpr Microseconds kRawMinTs = 100.0;
  constexpr Microseconds kRawSpanUs = 2995.0;
  constexpr double kBins0 = 2048.0;

  const auto reload_with_sentinel_mip = [&]() -> Timeline::LevelMipPyramid& {
    LoadTimelineWithRange(
        timeline_,
        MakeSingleLevelRunsData("MipGuardP", {{.count = 300,
                                               .start_us = 100.0,
                                               .step_us = 10.0,
                                               .duration_us = 5.0}}),
        {100.0, 3100.0});
    timeline_.ensure_level_mip_pyramid_for_test(0);
    Timeline::LevelMipPyramid& lpyr =
        timeline_.mutable_level_mip_pyramids_for_test().at(0);
    lpyr.level_min_ts = kSentinelMinTs;
    lpyr.level_max_ts = kSentinelMaxTs;
    return lpyr;
  };

  // 1. Valid built LevelMipPyramid with positive count uses fast path bounds
  // directly.
  ASSERT_TRUE(reload_with_sentinel_mip().is_built);
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  {
    const Timeline::ProcessUtilizationMip& mip0 =
        timeline_.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(mip0.min_ts, kSentinelMinTs);
    EXPECT_NEAR(mip0.bin_width_us, (kSentinelMaxTs - kSentinelMinTs) / kBins0,
                1e-9);
  }

  // 2. Unbuilt LevelMipPyramid (`is_built == false`) skips LevelMipPyramid and
  // falls back to raw event bounds.
  reload_with_sentinel_mip().is_built = false;
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  {
    const Timeline::ProcessUtilizationMip& mip0 =
        timeline_.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(mip0.min_ts, kRawMinTs);
    EXPECT_NEAR(mip0.bin_width_us, kRawSpanUs / kBins0, 1e-9);
  }

  // 3. Zero visible_event_count rejects LevelMipPyramid (falls back to 300 raw
  // events), whereas visible_event_count == 1 accepts it (<256 -> no pyramid).
  reload_with_sentinel_mip().visible_event_count = 0;
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  {
    const Timeline::ProcessUtilizationMip& mip0 =
        timeline_.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(mip0.min_ts, kRawMinTs);
    EXPECT_NEAR(mip0.bin_width_us, kRawSpanUs / kBins0, 1e-9);
  }
  reload_with_sentinel_mip().visible_event_count = 1;
  timeline_.ensure_process_utilization_pyramids_for_test();
  EXPECT_TRUE(timeline_.process_utilization_pyramids_for_test().empty());

  // 4. Truncated level_mip_pyramids_ safely skips the pyramid lookup and falls
  // back to raw event bounds without out-of-bounds indexing.
  reload_with_sentinel_mip();
  timeline_.mutable_level_mip_pyramids_for_test().clear();
  timeline_.ensure_process_utilization_pyramids_for_test();
  ASSERT_EQ(timeline_.process_utilization_pyramids_for_test().size(), 1u);
  {
    const Timeline::ProcessUtilizationMip& mip0 =
        timeline_.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(mip0.min_ts, kRawMinTs);
    EXPECT_NEAR(mip0.bin_width_us, kRawSpanUs / kBins0, 1e-9);
  }
}

TEST_F(RealTimelineImGuiFixture,
       AccumulateLevelUtilizationSkewedTwoTileLevelStaysOnRawScan) {
  // A skewed level with 2,500 events occupying only 2 MIP level-0 tiles must
  // stay on exact raw scan when zoomed into a small 17-event cluster (17 >
  // 8 * 2 tiles, but 17 <= 8 * 2048 fixed raw-scan budget).
  LoadTimelineWithRange(
      timeline_,
      MakeSingleLevelRunsData(
          "SkewedTwoTileP",
          {{.count = 2483, .start_us = 0.0, .duration_us = 100.0},
           {.count = 17, .start_us = 55000.0, .duration_us = 1000.0}}),
      {0.0, 56000.0});
  timeline_.ensure_level_mip_pyramid_for_test(0);
  ASSERT_EQ(timeline_.level_mip_pyramids_for_test()[0].levels[0].tiles.size(),
            2u);

  // bw0 = 56000 / 2048 = 27.34 us; px_per_us = 0.1 -> max_bw = 20.0 < 27.34
  // so SelectMipLevel returns -1 and visible-event counting runs.
  timeline_.SetVisibleRange({50000.0, 56000.0}, /*animate=*/false);
  const std::vector<Pixel> bins =
      timeline_.AccumulateLevelUtilizationForTest(0, 0.1, 600);
  ASSERT_EQ(bins.size(), 600u);
  // Exact raw scan accumulates all 17 overlapping events at x = 500 (t=55000);
  // MIP level-0 fallback would cap per-tile density <= 1.0 (bins[500] <= 2.0).
  EXPECT_GE(bins[500], 16.0f);
}

TEST_F(RealTimelineImGuiFixture,
       LazyProcessUtilizationPyramidRemapsOnOverviewRestoreAndAllowsSibling) {
  TestTimeline tl(color_palette_);
  ConfigureCompactionPolicy(tl, CompactionMode::kAllowUncompacted);
  tl.set_data_time_range({0.0, 3000.0});
  tl.set_fetched_data_time_range({0.0, 3000.0});
  tl.SetVisibleRange({0.0, 3000.0}, /*animate=*/false);

  // Overview contains:
  // - Process 0 (group 0, level 0, 300 events)
  // - Empty Process 1 (group 2, 0 child tracks, shares start_level=1 with P2)
  // - Process 2 (group 3, level 1, 300 events, dur=5.0 -> 1500 us)
  // - Process 3 (group 5, level 2, 300 events, dur=4.0 -> 1200 us)
  FlameChartTimelineData overview_data;
  overview_data.interned_string_pool = {"", "op"};
  overview_data.groups = {
      MakeProcessGroup("Process 0", /*start_level=*/0, /*level_count=*/1,
                       /*expanded=*/true, /*pid=*/1),
      MakeThreadGroup("Thread 0", /*parent_index=*/0, /*start_level=*/0,
                      /*level_count=*/1, /*expanded=*/true, /*pid=*/1,
                      /*tid=*/1),
      MakeProcessGroup("Empty Process 1", /*start_level=*/1, /*level_count=*/0,
                       /*expanded=*/true, /*pid=*/2),
      MakeProcessGroup("Process 2", /*start_level=*/1, /*level_count=*/1,
                       /*expanded=*/true, /*pid=*/3),
      MakeThreadGroup("Thread 2", /*parent_index=*/3, /*start_level=*/1,
                      /*level_count=*/1, /*expanded=*/true, /*pid=*/3,
                      /*tid=*/2),
      MakeProcessGroup("Process 3", /*start_level=*/2, /*level_count=*/1,
                       /*expanded=*/true, /*pid=*/4),
      MakeThreadGroup("Thread 3", /*parent_index=*/5, /*start_level=*/2,
                      /*level_count=*/1, /*expanded=*/true, /*pid=*/4,
                      /*tid=*/3),
  };
  constexpr int kEventsPerLevel = 300;
  constexpr std::array<double, 3> kDurations = {3.0, 5.0, 4.0};
  for (int lvl = 0; lvl < 3; ++lvl) {
    for (int i = 0; i < kEventsPerLevel; ++i) {
      overview_data.entry_levels.push_back(static_cast<uint16_t>(lvl));
      overview_data.entry_start_times.push_back(static_cast<double>(i) * 10.0);
      overview_data.entry_total_times.push_back(kDurations[lvl]);
      overview_data.entry_name_indices.push_back(1u);
    }
  }
  overview_data.level_offsets = {0, 300, 600, 900};

  tl.SetTimelineData(std::move(overview_data));
  ASSERT_TRUE(tl.process_utilization_pyramids_for_test().empty());

  // Lazily build only Process 2 [1, 2) before stashing (all_built remains
  // false).
  std::vector<Pixel> bins;
  ASSERT_TRUE(tl.TryAccumulateProcessUtilizationForTest(1, 2, 0.1, 300, bins));
  ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_EQ(tl.process_utilization_pyramids_for_test()[0].group_index, 3);
  EXPECT_FALSE(tl.process_utilization_all_built_for_test());
  const double p2_occ = ProcessPyramidOccupiedUs(tl, /*index=*/0);
  EXPECT_NEAR(p2_occ, 1500.0, 1e-2);

  // Stash overview and load a zoomed slice where Process 0 grows to 4 levels.
  tl.MarkCurrentDataAsFullOverview();
  tl.PrepareForFilteredRefetch();
  FlameChartTimelineData zoomed_data;
  zoomed_data.groups = {
      MakeProcessGroup("Process 0", /*start_level=*/0, /*level_count=*/4,
                       /*expanded=*/true, /*pid=*/1),
      MakeThreadGroup("Thread 0", /*parent_index=*/0, /*start_level=*/0,
                      /*level_count=*/4, /*expanded=*/true, /*pid=*/1,
                      /*tid=*/1),
  };
  zoomed_data.level_offsets.assign(5, 0);
  tl.SetTimelineData(std::move(zoomed_data));
  ASSERT_TRUE(tl.HasSavedFullOverview());

  // Restore overview: Process 2 must stay bound to group 3 and shift to [4, 5)
  // rather than misbinding to Empty Process 1 as [4, 4), while all_built
  // remains false.
  ASSERT_TRUE(tl.RestoreSavedFullOverview());
  EXPECT_EQ(tl.timeline_data().groups[3].start_level, 4);
  EXPECT_EQ(tl.timeline_data().groups[5].start_level, 5);
  EXPECT_FALSE(tl.process_utilization_all_built_for_test());
  EXPECT_THAT(tl.process_utilization_pyramid_level_ranges_for_test(),
              ElementsAre(Pair(4, 5)));
  ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_EQ(tl.process_utilization_pyramids_for_test()[0].group_index, 3);

  // Post-restore query on shifted Process 2 [4, 5) must hit the existing cached
  // pyramid without rebuilding or duplicating it.
  EXPECT_TRUE(tl.TryAccumulateProcessUtilizationForTest(4, 5, 0.1, 300, bins));
  ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  EXPECT_NEAR(ProcessPyramidOccupiedUs(tl, /*index=*/0), p2_occ, 1e-2);

  // Unbuilt sibling Process 3 must still build lazily at its shifted range
  // [5, 6).
  EXPECT_TRUE(tl.TryAccumulateProcessUtilizationForTest(5, 6, 0.1, 300, bins));
  ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 2u);
  EXPECT_EQ(tl.process_utilization_pyramids_for_test()[1].group_index, 5);
  EXPECT_THAT(tl.process_utilization_pyramid_level_ranges_for_test(),
              ElementsAre(Pair(4, 5), Pair(5, 6)));
  EXPECT_NEAR(ProcessPyramidOccupiedUs(tl, /*index=*/1), 1200.0, 1e-2);
}

TEST_F(RealTimelineImGuiFixture,
       ProcessUtilizationCacheCleanupOnEntryReleaseAndReset) {
  const size_t empty_map_capacity =
      absl::flat_hash_map<std::pair<int, int>, int>().capacity();
  std::vector<Pixel> bins;

  // 1. Standalone ReleaseTimelineEntriesPreservingState() without stashing must
  // release both process_utilization_pyramids_ and the range index and reset
  // process_utilization_all_built_.
  {
    TestTimeline tl(color_palette_);
    ConfigureCompactionPolicy(tl, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(
        tl, MakeTwoSiblingProcessesData(SiblingStorageKind::kUnpacked),
        {0.0, 3000.0});
    ASSERT_TRUE(
        tl.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    // Populate a negative-cached range entry so the hash map allocates heap
    // storage beyond any inline SOO capacity.
    EXPECT_FALSE(
        tl.TryAccumulateProcessUtilizationForTest(9, 10, 0.1, 300, bins));
    ASSERT_GT(tl.process_utilization_pyramids_for_test().capacity(), 0u);
    ASSERT_EQ(tl.process_utilization_index_size_for_test(), 2u);
    ASSERT_GT(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);

    tl.ReleaseTimelineEntriesPreservingState();
    EXPECT_TRUE(tl.process_utilization_pyramids_for_test().empty());
    EXPECT_EQ(tl.process_utilization_pyramids_for_test().capacity(), 0u);
    EXPECT_EQ(tl.process_utilization_index_size_for_test(), 0u);
    EXPECT_EQ(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());
  }

  // 2. Stashing ReleaseTimelineEntriesPreservingState() must reset live flags
  // and release live range index entries while RestoreSavedFullOverview()
  // rebuilds the range index for restored pyramids without duplicating them.
  {
    TestTimeline tl(color_palette_);
    ConfigureCompactionPolicy(tl, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(
        tl, MakeTwoSiblingProcessesData(SiblingStorageKind::kUnpacked),
        {0.0, 3000.0});
    ASSERT_TRUE(
        tl.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    EXPECT_FALSE(
        tl.TryAccumulateProcessUtilizationForTest(9, 10, 0.1, 300, bins));
    ASSERT_GT(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);
    tl.MarkCurrentDataAsFullOverview();
    tl.PrepareForFilteredRefetch();
    tl.ReleaseTimelineEntriesPreservingState();
    ASSERT_TRUE(tl.HasSavedFullOverview());
    EXPECT_TRUE(tl.process_utilization_pyramids_for_test().empty());
    EXPECT_EQ(tl.process_utilization_index_size_for_test(), 0u);
    EXPECT_EQ(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());

    ASSERT_TRUE(tl.RestoreSavedFullOverview());
    EXPECT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
    EXPECT_EQ(tl.process_utilization_index_size_for_test(), 1u);
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());
    EXPECT_TRUE(
        tl.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    EXPECT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  }

  // 3. Loading a new uncompacted trace after a compacted trace must reset
  // process_utilization_all_built_ in BuildLevelMipPyramids() so stashing and
  // restoring still permits lazy process utilization construction.
  {
    TestTimeline tl(color_palette_);
    ConfigureCompactionPolicy(tl, CompactionMode::kForceCompact);
    LoadTimelineWithRange(
        tl, MakeTwoSiblingProcessesData(SiblingStorageKind::kPacked),
        {0.0, 3000.0});
    ASSERT_TRUE(tl.process_utilization_all_built_for_test());

    ConfigureCompactionPolicy(tl, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(
        tl, MakeTwoSiblingProcessesData(SiblingStorageKind::kUnpacked),
        {0.0, 3000.0});
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());
    EXPECT_EQ(tl.process_utilization_index_size_for_test(), 0u);

    tl.MarkCurrentDataAsFullOverview();
    tl.PrepareForFilteredRefetch();
    tl.ReleaseTimelineEntriesPreservingState();
    ASSERT_TRUE(tl.HasSavedFullOverview());
    ASSERT_TRUE(tl.RestoreSavedFullOverview());
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());
    EXPECT_TRUE(
        tl.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    EXPECT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
  }

  // 4. ResetForNewDataset() must release backing memory for both
  // process_utilization_pyramids_ and the range index and reset flags.
  {
    TestTimeline tl(color_palette_);
    ConfigureCompactionPolicy(tl, CompactionMode::kAllowUncompacted);
    LoadTimelineWithRange(
        tl, MakeTwoSiblingProcessesData(SiblingStorageKind::kUnpacked),
        {0.0, 3000.0});
    ASSERT_TRUE(
        tl.TryAccumulateProcessUtilizationForTest(0, 1, 0.1, 300, bins));
    EXPECT_FALSE(
        tl.TryAccumulateProcessUtilizationForTest(9, 10, 0.1, 300, bins));
    ASSERT_GT(tl.process_utilization_pyramids_for_test().capacity(), 0u);
    ASSERT_EQ(tl.process_utilization_index_size_for_test(), 2u);
    ASSERT_GT(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);

    tl.ResetForNewDataset();
    EXPECT_TRUE(tl.process_utilization_pyramids_for_test().empty());
    EXPECT_EQ(tl.process_utilization_pyramids_for_test().capacity(), 0u);
    EXPECT_EQ(tl.process_utilization_index_size_for_test(), 0u);
    EXPECT_EQ(tl.process_utilization_index_capacity_for_test(),
              empty_map_capacity);
    EXPECT_FALSE(tl.process_utilization_all_built_for_test());
  }
}

TEST_F(RealTimelineImGuiFixture,
       CollectProcessRangeBoundsIgnoresNonFiniteStartsUniformly) {
  // 1. Without level_stats and with <129 events per level (no LevelMipPyramid),
  // CollectProcessRangeBounds scans raw events via record_event. -inf, +inf,
  // and NaN starts must all be ignored uniformly without poisoning bounds.
  {
    FlameChartTimelineData data;
    AttachCollapsedProcessGroups(data, "NonFiniteStartP", /*num_levels=*/3,
                                 /*thread_prefix=*/"T");
    data.level_offsets = {0};
    for (int lvl = 0; lvl < 3; ++lvl) {
      for (int i = 0; i < 100; ++i) {
        const int global_i = lvl * 100 + i;
        data.entry_names.push_back("op");
        data.entry_levels.push_back(static_cast<uint16_t>(lvl));
        double start = 100.0 + static_cast<double>(global_i) * 10.0;
        if (lvl == 0 && i == 5) {
          start = -std::numeric_limits<double>::infinity();
        } else if (lvl == 1 && i == 5) {
          start = std::numeric_limits<double>::infinity();
        } else if (lvl == 2 && i == 5) {
          start = std::numeric_limits<double>::quiet_NaN();
        }
        data.entry_start_times.push_back(start);
        data.entry_total_times.push_back(5.0);
      }
      data.level_offsets.push_back(data.entry_start_times.size());
    }
    TestTimeline tl(color_palette_);
    tl.SetTimelineData(std::move(data));
    ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
    tl.ensure_process_utilization_pyramids_for_test();
    ASSERT_EQ(tl.process_utilization_pyramids_for_test().size(), 1u);
    const Timeline::ProcessUtilizationMip& mip0 =
        tl.process_utilization_pyramids_for_test()[0].levels[0];
    EXPECT_DOUBLE_EQ(mip0.min_ts, 100.0);
    EXPECT_DOUBLE_EQ(mip0.bin_width_us, 2995.0 / 2048.0);
    EXPECT_NEAR(SumOccupiedBinsUs(mip0.occupied_us_bins), 297.0 * 5.0, 1e-2);
  }

  // 2. Non-finite starts must not count toward
  // kMinEventsForProcessUtilizationPyramid (256): 255 finite events + 5
  // non-finite starts (260 raw) must produce no pyramid.
  {
    FlameChartTimelineData data;
    AttachCollapsedProcessGroups(data, "NonFiniteCountP", /*num_levels=*/3,
                                 /*thread_prefix=*/"T");
    data.level_offsets = {0};
    constexpr std::array<int, 3> kCounts = {90, 90, 80};
    int global_i = 0;
    for (int lvl = 0; lvl < 3; ++lvl) {
      for (int i = 0; i < kCounts[lvl]; ++i, ++global_i) {
        data.entry_names.push_back("op");
        data.entry_levels.push_back(static_cast<uint16_t>(lvl));
        double start = 100.0 + static_cast<double>(global_i) * 10.0;
        if (global_i == 0 || global_i == 1) {
          start = -std::numeric_limits<double>::infinity();
        } else if (global_i == 2 || global_i == 3) {
          start = std::numeric_limits<double>::infinity();
        } else if (global_i == 4) {
          start = std::numeric_limits<double>::quiet_NaN();
        }
        data.entry_start_times.push_back(start);
        data.entry_total_times.push_back(5.0);
      }
      data.level_offsets.push_back(data.entry_start_times.size());
    }
    TestTimeline tl(color_palette_);
    tl.SetTimelineData(std::move(data));
    ASSERT_FALSE(tl.level_mip_pyramids_for_test()[0].has_pyramid);
    tl.ensure_process_utilization_pyramids_for_test();
    EXPECT_TRUE(tl.process_utilization_pyramids_for_test().empty());
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipAndCoarseMipEmptyVisibleTilesFallbackToRawEvents) {
  // Construct an unsorted level over [0, 6,000,001] us where the single bin
  // straddling `visible_end_time` starts with an event strictly past
  // `visible_end_time`, followed by 201 visible events earlier in the same bin.
  // Zoom-MIP bypasses unsorted levels (`!all_levels_start_sorted`) with zero
  // chunk builds and falls through to raw event rendering; coarse-MIP keeps the
  // initial `min_start`, yields zero visible tiles while 201 raw events are
  // visible, and must return false to draw raw events rather than leaving the
  // row blank.
  constexpr double kSpanUs = 6'000'001.0;
  auto make_boundary_unsorted_data = [&](double bin_width_us,
                                         double exact_vis_end_us) {
    FlameChartTimelineData data = MakeSingleThreadZoomTimeline(
        "UnsortedBoundaryThread", {}, /*all_levels_start_sorted=*/false);
    constexpr int kNumEvents = 12000;
    const double bin_idx = std::floor(exact_vis_end_us / bin_width_us);
    const double bin_start_us = bin_idx * bin_width_us;
    const double bin_end_us = (bin_idx + 1.0) * bin_width_us;
    const double past_end_us =
        std::min(bin_end_us - 1.0, exact_vis_end_us + 50.0);
    // Event 0 establishes level_min_ts = 0.0; events 1..11796 lie before
    // visible_start_time (1,500,000 us) so visible_count exceeds
    // kMinVisibleEventsForMipDraw and coarse MIP keeps monotonic min_start up
    // to the boundary bin.
    AppendLegacyUniformEvents(data, 1, "uop", 0.0, 0.0, 1.0);
    AppendLegacyUniformEvents(data, kNumEvents - 204, "uop", 1.0, 80.0, 10.0);
    // Boundary bin opens with min_start > visible_end_time, followed by 201
    // visible events earlier in the same bin, then final event at 6,000,000 us.
    AppendLegacyUniformEvents(data, 1, "uop", past_end_us, 0.0, 1.0);
    AppendLegacyUniformEvents(data, 201, "uop", bin_start_us + 10.0, 1.0, 1.0);
    AppendLegacyUniformEvents(data, 1, "uop", 6'000'000.0, 0.0, 1.0);
    data.level_offsets = {0, static_cast<size_t>(kNumEvents)};
    return data;
  };

  struct ProbeResult {
    bool single_batch = false;
    double exact_end = 0.0;
  };
  auto probe_exact_visible_end = [&](double vis_start,
                                     double vis_end) -> ProbeResult {
    FlameChartTimelineData probe =
        MakeSingleThreadZoomTimeline("ProbeThread", {});
    probe.entry_names = {"p0", "p1"};
    probe.entry_levels = {0, 0};
    probe.entry_start_times = {vis_start + 100.0, vis_end - 100.0};
    probe.entry_total_times = {50.0, 50.0};
    probe.level_offsets = {0, 2};
    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    const std::vector<Timeline::GpuFlameBatch>& probe_batches = LoadAndDrawGpu(
        timeline_, std::move(probe), {0.0, kSpanUs}, {vis_start, vis_end});
    if (probe_batches.size() != 1u) {
      return {.single_batch = false, .exact_end = vis_end};
    }
    return {
        .single_batch = true,
        .exact_end = probe_batches[0].visible_start_us +
                     static_cast<double>(probe_batches[0].timeline_width) /
                         static_cast<double>(probe_batches[0].px_per_us),
    };
  };

  struct EmptyTileCase {
    absl::string_view name;
    float display_width;
    int bin_count;
    double bin_offset_us;
    bool verify_zoom_and_cpu;
  };
  constexpr std::array<EmptyTileCase, 2> kCases = {{
      // Zoom-MIP fallback (DisplaySize 1920 -> 8,192-bin zoom tier).
      {"ZoomMip", 1920.0f, 8192, 450.0, true},
      // Coarse-MIP (DisplaySize 500 -> 2,048-bin coarse MIP level 0).
      {"CoarseMip", 500.0f, 2048, 1500.0, false},
  }};
  for (const EmptyTileCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    ImGui::GetIO().DisplaySize = ImVec2(tc.display_width, 800.0f);
    const double bin_width = kSpanUs / static_cast<double>(tc.bin_count);
    const ProbeResult init_probe =
        probe_exact_visible_end(1'500'000.0, 3'000'000.0);
    ASSERT_TRUE(init_probe.single_batch);
    const double target_end =
        std::floor(3'000'000.0 / bin_width) * bin_width + tc.bin_offset_us;
    const double vis_end = target_end - (init_probe.exact_end - 3'000'000.0);
    const ProbeResult exact_probe =
        probe_exact_visible_end(1'500'000.0, vis_end);
    ASSERT_TRUE(exact_probe.single_batch);

    timeline_.set_force_gpu_flame_batch_mode_for_test(true);
    const std::vector<Timeline::GpuFlameBatch>& gpu_batches = LoadAndDrawGpu(
        timeline_,
        make_boundary_unsorted_data(bin_width, exact_probe.exact_end),
        {0.0, kSpanUs}, {1'500'000.0, vis_end});
    if (tc.verify_zoom_and_cpu) {
      EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
      EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
    }
    ASSERT_EQ(gpu_batches.size(), 1u);
    EXPECT_TRUE(gpu_batches[0].is_dynamic);
    ASSERT_GE(timeline_.dynamic_raw_flame_instances_count_for_test(), 1u);
    EXPECT_LT(DynamicInstanceSpan(timeline_, 0).start, exact_probe.exact_end);

    if (tc.verify_zoom_and_cpu) {
      timeline_.set_force_gpu_flame_batch_mode_for_test(false);
      timeline_.SetVisibleRange({2'000'000.0, 2'500'000.0}, /*animate=*/false);
      DrawFrameAndGetBatches(timeline_);
      const int empty_gap_vtx = ImGui::GetDrawData()->TotalVtxCount;
      timeline_.SetVisibleRange({1'500'000.0, vis_end}, /*animate=*/false);
      DrawFrameAndGetBatches(timeline_);
      EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, empty_gap_vtx);
      EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    }
  }
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipMultiSliceDynamicGpuOverflowDoesNotLeakSlotsOrRetryGpu) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // 24,000 non-overlapping events over [0, 60000] us -> viewing [0, 15000] us
  // yields 2 zoom-MIP chunks (~2,048 visible tiles vs 6,000 visible events,
  // satisfying the 2x CPU tile-reduction threshold). Capping the dynamic GPU
  // buffer at 1,200 slots (< 2,048, > 1,024) must fail atomically with zero
  // leaked slots and disable stream_to_dynamic_gpu on fallback so CPU MIP
  // renders cleanly without issuing a doomed GPU retry.
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(1200u);
  const std::vector<Timeline::GpuFlameBatch>& batches =
      LoadAndDrawGpu(timeline_,
                     MakeStandardZoomTimeline(24000, 2'500'000ULL, 1'500'000ULL,
                                              "overflow_op"),
                     {0.0, 60000.0}, {0.0, 15000.0});
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  EXPECT_EQ(timeline_.dynamic_flame_test_offset_for_test(), 0u);
  EXPECT_TRUE(batches.empty());
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);

  // Also verify moderate density (12,000 events: ~2,048 tiles vs ~3,000 events,
  // failing the 2x CPU threshold when stream_to_dynamic_gpu is disabled after
  // GPU append failure) rejects MIP and falls through to raw event rendering
  // (>2,800 raw instances attempted rather than 2,048 MIP tiles), which also
  // respects the shared 1,200-slot dynamic GPU cap and falls back cleanly to
  // CPU raw drawing without leaking slots.
  timeline_.SetTimelineData(MakeStandardZoomTimeline(
      12000, 5'000'000ULL, 2'000'000ULL, "moderate_overflow_op"));
  const std::vector<Timeline::GpuFlameBatch>& mod_batches =
      DrawFrameAndGetBatches(timeline_);
  EXPECT_TRUE(mod_batches.empty());
  EXPECT_EQ(timeline_.dynamic_flame_test_offset_for_test(), 0u);
  EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2800u);
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipNonMonotonicDynamicGpuOverflowReGatesToRaw) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

  // Non-monotonic lookback chunk (tile 0 spans [0, 30000] us followed by short
  // events) bypasses TryDrawMonotonicZoomMipChunksGpu and enters
  // TryDrawMipTilesForLevel with stream_to_dynamic_gpu=true. Viewing
  // [15000, 29000] us yields ~1,900 visible tiles vs ~2,800 visible events
  // (passes 1x dynamic threshold, fails 2x CPU threshold). Capping the dynamic
  // GPU buffer at 1,200 slots must re-gate at 2x on overflow and fall through
  // to raw rendering (>2,500 attempted raw instances) instead of drawing lossy
  // CPU MIP tiles.
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_max_dynamic_gpu_flame_instances_for_test(1200u);
  FlameChartTimelineData non_mono_lookback =
      MakePackedProcessTimeline(PackedProcessSpec{
          .num_levels = 1,
          .events_per_level = 12000,
          .start_step_ps = 5'000'000ULL,
          .dur_ps = 2'000'000ULL,
          .override_dur_index = 0,
          .override_dur_ps = 30'000'000'000ULL,
          .string_pool = {"", "nm_overflow_op"},
      });
  const std::vector<Timeline::GpuFlameBatch>& batches =
      LoadAndDrawGpu(timeline_, std::move(non_mono_lookback), {0.0, 60000.0},
                     {15000.0, 29000.0});
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  EXPECT_TRUE(batches.empty());
  EXPECT_EQ(timeline_.dynamic_flame_test_offset_for_test(), 0u);
  EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2500u);
  EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);
}

TEST_F(RealTimelineImGuiFixture,
       ClearZoomMipCacheInvalidatesOnPaletteResetRestoreAndCompaction) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  auto make_recolor_data = []() {
    return MakeStandardZoomTimeline(12000, 5'000'000ULL, 2'500'000ULL,
                                    "recolor_op");
  };

  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  timeline_.set_data_time_range({0.0, 60000.0});
  timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  timeline_.SetTimelineData(make_recolor_data());
  timeline_.MarkCurrentDataAsFullOverview();

  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  ASSERT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  const uint32_t initial_color =
      timeline_.dynamic_raw_flame_instance_color_for_test(0);

  // 1. Palette change must invalidate cached zoom-MIP entries and recolor
  // rebuilt GPU instances.
  const ImU32 replacement_color = (initial_color == kRed80) ? kGreen80 : kRed80;
  for (size_t i = 0; i < color_palette_.GetTraceColors().size(); ++i) {
    ASSERT_TRUE(color_palette_.SetTraceColor(i, replacement_color).ok());
  }
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
  EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  EXPECT_EQ(timeline_.dynamic_raw_flame_instance_color_for_test(0),
            replacement_color);

  // 2. PrepareForFilteredRefetch + ReleaseTimelineEntriesPreservingState clears
  // the zoom-MIP cache.
  timeline_.PrepareForFilteredRefetch();
  timeline_.ReleaseTimelineEntriesPreservingState();
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);

  // 3. RestoreSavedFullOverview must clear zoom-MIP entries built on a zoomed
  // dataset.
  timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  timeline_.SetTimelineData(make_recolor_data());
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  ASSERT_TRUE(timeline_.RestoreSavedFullOverview());
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);

  // 4. ResetForNewDataset clears zoom-MIP entries and hit/miss counters.
  timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  ASSERT_GT(timeline_.zoom_mip_cache_hits_for_test(), 0u);
  timeline_.ResetForNewDataset();
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);

  // 5. Direct SetTimelineData clears zoom-MIP entries, and compaction clears
  // them as well.
  ASSERT_EQ(LoadAndDrawGpu(timeline_, make_recolor_data(), {0.0, 60000.0},
                           {0.0, 15000.0})
                .size(),
            1u);
  ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  timeline_.SetTimelineData(make_recolor_data());
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  timeline_.set_is_compacted(true);
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.MarkCurrentDataAsFullOverview();
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipChunkValidationGuardsRejectInvalidInputs) {
  // Level 0: 12,000 events (valid pyramid, eligible for zoom-MIP).
  // Level 1: 10 events (< kMinEventsForMipPyramid = 64 -> !has_pyramid).
  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "guard_op"};
  Group proc = MakeProcessGroup("Proc", 0, 2, /*expanded=*/true, 1);
  proc.has_children = true;
  proc.child_indices = {1, 2};
  Group t0 = MakeThreadGroup("ValidLvl", 0, 0, 1, /*expanded=*/true, 1, 10);
  t0.local_name_ids = {1u};
  t0.name_offset = 0;
  Group t1 = MakeThreadGroup("SmallLvl", 0, 1, 1, /*expanded=*/true, 1, 11);
  t1.local_name_ids = {1u};
  t1.name_offset = 12000;
  data.groups = {std::move(proc), std::move(t0), std::move(t1)};
  data.ReservePacked(12010);
  AppendUniformPackedEvents(data, 12000, 0ULL, 5'000'000ULL, 2'000'000ULL, 0u);
  AppendUniformPackedEvents(data, 10, 0ULL, 5'000'000ULL, 2'000'000ULL, 0u);
  data.level_offsets = {0, 12000, 12010};

  timeline_.set_data_time_range({0.0, 60000.0});
  timeline_.SetVisibleRange({0.0, 60000.0}, /*animate=*/false);
  timeline_.SetTimelineData(std::move(data));
  timeline_.ensure_level_mip_pyramid_for_test(0);
  timeline_.ensure_level_mip_pyramid_for_test(1);

  struct InvalidChunkCase {
    absl::string_view name;
    int lvl;
    int zoom_tier;
    int chunk_idx;
  };
  constexpr std::array<InvalidChunkCase, 7> kInvalidCases = {{
      {"NegativeLevel", -1, 6, 0},
      {"LevelOutOfRange", 2, 6, 0},
      {"NegativeZoomTier", 0, -1, 0},
      {"ZoomTierOutOfRange", 0, 7, 0},
      {"LevelWithoutPyramid", 1, 6, 0},
      {"NegativeChunkIdx", 0, 6, -1},
      {"ChunkIdxOutOfRange", 0, 6, 4},
  }};
  for (const InvalidChunkCase& tc : kInvalidCases) {
    SCOPED_TRACE(tc.name);
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(tc.lvl, tc.zoom_tier,
                                                         tc.chunk_idx));
  }
  // Valid request succeeds and populates the zoom-MIP cache.
  EXPECT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 6, 0));
  EXPECT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);

  // Compacted level must be rejected by raw_events_compacted guard.
  timeline_.set_incremental_fetch_enabled(true);
  timeline_.set_is_compacted(true);
  timeline_.set_max_uncompacted_overview_entries_for_test(16);
  timeline_.MarkCurrentDataAsFullOverview();
  ASSERT_TRUE(timeline_.is_level_raw_events_compacted_for_test(0));
  EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 6, 0));
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipSelectionDeepZoomInstantEventsAndLookbackEdges) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // Part A: Deep zoom where even the finest zoom tier (262,144 bins -> 0.229 us
  // bin width over 60,000 us) exceeds max_bin_w -> zoom_tier == -1 falls back
  // to raw dynamic GPU events with zero zoom-MIP cache misses.
  {
    FlameChartTimelineData deep =
        MakeSingleThreadZoomTimeline("DeepZoomThread", {"", "deep_op"});
    deep.ReservePacked(12000);
    AppendUniformPackedEvents(deep, 200, 1'000'000'000ULL, 2'000ULL, 1'000ULL,
                              0u);
    AppendUniformPackedEvents(deep, 11800, 2'000'000'000ULL, 5'000'000ULL,
                              1'000'000ULL, 0u);
    deep.level_offsets = {0, deep.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(deep), {0.0, 61000.0}, {1000.0, 1000.5});
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
  }

  // Part B: Instant events (dur == 0 -> level_max_duration == 0.0) with
  // c_vis_first > 0 skips straddling-parent lookback cleanly.
  {
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_,
        MakeStandardZoomTimeline(12000, 5'000'000ULL, 0ULL, "instant_op"),
        {0.0, 60000.0}, {15000.0, 30000.0});
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
  }

  // Part C: Sorted CSR lookback with OOB (-1 and 999999) entries at loop head,
  // lookahead slot, and PartitionPoint midpoints, plus duplicate chunk dedup,
  // final-element lookback exit (next_k == last_idx), and negative OOB in
  // FindFirstEventIndexAtOrAfterBin / BuildZoomMipChunkFallback.
  {
    FlameChartTimelineData csr =
        MakeSingleThreadZoomTimeline("CsrLookbackThread", {},
                                     /*all_levels_start_sorted=*/true);
    constexpr int kChunk0Count = 10;
    constexpr int kChunk1Count = 1;
    constexpr int kChunk2Count = 178;
    constexpr int kTailCount = 11800;
    // Chunk 0 ([0, 18]), lone chunk-1 straddling event at 8,000 us, chunk 2
    // ([16000, 16354]), lone chunk-3 event at 24,000 us, and tail > 46,000 us.
    AppendLegacyUniformEvents(csr, kChunk0Count, "csr_op", 0.0, 2.0, 35000.0);
    AppendLegacyUniformEvents(csr, kChunk1Count, "csr_op", 8000.0, 0.0,
                              25000.0);
    AppendLegacyUniformEvents(csr, kChunk2Count, "csr_op", 16000.0, 2.0,
                              20000.0);
    AppendLegacyUniformEvents(csr, 1, "csr_op", 24000.0, 0.0, 12000.0);
    AppendLegacyUniformEvents(csr, kTailCount, "csr_op", 46000.0, 1.2, 1.0);

    // Build sorted CSR with valid first/last slots so BuildLevelMipPyramid
    // constructs the pyramid, and injected OOB (-1 / 999999) slots after
    // index 0:
    //   [0]=0, [1]=-1, [2]=999999, [3]=1, [4]=999999,
    //   [5..12]=2..9, [13]=10 (lone chunk 1), [14..194]=11..188 with -1 at
    //   lookahead-OOB PartitionPoint midpoint (99) and chunk-0 midpoint (101),
    //   and 999999 at chunk-2 midpoint (106), [195]=189 (chunk 3 at
    //   last_idx - 1), then tail.
    std::vector<int>& idx = csr.level_event_indices;
    idx = {0, -1, 999999, 1, 999999};
    constexpr size_t kMid0 = 99;
    constexpr size_t kMid1 = 101;
    constexpr size_t kMid2 = 106;
    int next_ev = 2;
    while (next_ev < kChunk0Count + kChunk1Count + kChunk2Count) {
      if (idx.size() == kMid0 || idx.size() == kMid1) {
        idx.push_back(-1);
      } else if (idx.size() == kMid2) {
        idx.push_back(999999);
      } else {
        idx.push_back(next_ev++);
      }
    }
    idx.push_back(kChunk0Count + kChunk1Count + kChunk2Count);
    for (int i = 0; i < kTailCount; ++i) {
      idx.push_back(kChunk0Count + kChunk1Count + kChunk2Count + 1 + i);
    }
    csr.level_offsets = {0, idx.size()};

    const std::vector<Timeline::GpuFlameBatch>& lookback_batches =
        LoadAndDrawGpu(timeline_, std::move(csr), {0.0, 61000.0},
                       {31000.0, 45000.0});
    ASSERT_EQ(lookback_batches.size(), 1u);
    EXPECT_TRUE(lookback_batches[0].is_dynamic);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    bool found_chunk1_tile = false;
    const size_t lookback_insts =
        timeline_.dynamic_raw_flame_instances_count_for_test();
    for (size_t i = 0; i < lookback_insts; ++i) {
      const double start_us = DynamicInstanceSpan(timeline_, i).start;
      if (start_us >= 7990.0 && start_us <= 8010.0) {
        found_chunk1_tile = true;
        break;
      }
    }
    EXPECT_TRUE(found_chunk1_tile);
  }

  // Part D: Monotonic zoom-MIP fast path early returns:
  //   1) non_monotonic_raw with actual_visible_events <= 128 AND a non-empty
  //      chunk whose tiles all clip out (tl == tf).
  {
    FlameChartTimelineData sparse =
        MakeSingleThreadZoomTimeline("SparseClipThread", {"", "sp_op"});
    constexpr int kN = 12000;
    sparse.ReservePacked(kN);
    // Events 0..1 straddle [0, 25000] inside bin 0 so chunk 0 produces 1
    // visible tile while actual_visible_events == 2 (<= 128, > 1 tile),
    // exercising actual_visible_events <= kMinVisibleEventsForMipDraw directly.
    PushPackedEvent(sparse, 0ULL, 25'000'000'000ULL, 0u);
    PushPackedEvent(sparse, 500ULL, 25'000'000'000ULL, 0u);
    // Events 2..200 stay in bin 0 ([0.002, 0.200] us) so chunk 0 stays
    // monotonic while visible_count > 128; events 201..400 sit in chunk 2
    // ([15000, 16000] us) and clip out (tl == tf); remaining events > 26000 us.
    AppendUniformPackedEvents(sparse, 199, 2'000ULL, 1'000ULL, 500ULL, 0u);
    AppendUniformPackedEvents(sparse, 200, 15'000'000'000ULL, 4'000'000ULL,
                              1'000'000ULL, 0u);
    AppendUniformPackedEvents(sparse, kN - 401, 26'000'000'000ULL, 3'000'000ULL,
                              1'000'000ULL, 0u);
    sparse.level_offsets = {0, sparse.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(sparse), {0.0, 61000.0}, {18000.0, 22000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, kEventPaddingRight);
    // Fell back to raw GPU draw emitting both straddling events.
    EXPECT_EQ(timeline_.dynamic_raw_flame_instances_count_for_test(), 2u);
  }

  //   2) Sorted CSR gap containing 200 OOB indices -> visible_count > 128,
  //      all_monotonic == true, total_visible_tiles == 0 -> returns false.
  //      Selecting an unindexed event on level 0 inside the gap distinguishes
  //      returning false (falls through to raw loop, skipping OOB indices) from
  //      returning true (which would run DrawMipSelectedAndHoveredOverlays and
  //      emit vertices for the selected event).
  {
    FlameChartTimelineData oob_gap = MakeSingleThreadZoomTimeline(
        "OobGapThread", {}, /*all_levels_start_sorted=*/true);
    constexpr int kHalf = 6000;
    AppendLegacyUniformEvents(oob_gap, kHalf, "gap_op", 0.0, 1.0, 0.5,
                              /*populate_csr=*/true);
    for (int i = 0; i < 200; ++i) {
      oob_gap.level_event_indices.push_back((i & 1) ? 999999 : -1);
    }
    AppendLegacyUniformEvents(oob_gap, kHalf, "gap_op", 50000.0, 1.0, 0.5,
                              /*populate_csr=*/true);
    oob_gap.level_offsets = {0, oob_gap.level_event_indices.size()};
    const int orphan_sel_idx =
        static_cast<int>(oob_gap.entry_start_times.size());
    AppendLegacyUniformEvents(oob_gap, 1, "orphan_selected_gap_event", 20000.0,
                              0.0, 2000.0, /*populate_csr=*/false);

    timeline_.set_selected_event_index_for_test(-1);
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(oob_gap), {0.0, 60000.0}, {15000.0, 30000.0});
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_TRUE(batches.empty());
    const int vtx_no_sel = ImGui::GetDrawData()->TotalVtxCount;

    timeline_.set_selected_event_index_for_test(orphan_sel_idx);
    EXPECT_TRUE(DrawFrameAndGetBatches(timeline_).empty());
    EXPECT_EQ(ImGui::GetDrawData()->TotalVtxCount, vtx_no_sel);
    timeline_.set_selected_event_index_for_test(-1);
  }
}

TEST_F(RealTimelineImGuiFixture, ZoomMipPackedAndTextRenderingEdgeBranches) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // Part A: Unsorted levels (`all_levels_start_sorted = false`) bypass
  // zoom-MIP chunk building completely (0 chunk builds/misses across direct
  // lookup, repeated frames, and pans) to avoid O(N) full-level scans and
  // unbounded tile growth.
  {
    FlameChartTimelineData unsorted_bounce = MakeSingleThreadZoomTimeline(
        "UnsortedBounceThread", {}, /*all_levels_start_sorted=*/false);
    constexpr size_t kBounce = 12000;
    unsorted_bounce.entry_names.assign(kBounce + 1, "bounce_op");
    unsorted_bounce.entry_levels.assign(kBounce + 1, 0);
    unsorted_bounce.entry_start_times.reserve(kBounce + 1);
    unsorted_bounce.entry_total_times.reserve(kBounce + 1);
    for (size_t i = 0; i < kBounce; ++i) {
      unsorted_bounce.entry_start_times.push_back((i & 1u) ? 20.0 : 0.0);
      unsorted_bounce.entry_total_times.push_back(100.0);
    }
    unsorted_bounce.entry_start_times.push_back(60000.0);
    unsorted_bounce.entry_total_times.push_back(10.0);
    unsorted_bounce.level_offsets = {0, kBounce + 1};
    timeline_.set_data_time_range({0.0, 60020.0});
    timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
    timeline_.SetTimelineData(std::move(unsorted_bounce));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);

    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    timeline_.SetVisibleRange({10.0, 15010.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  }

  // Part B: Packed fast-path edge flags:
  //   1) Empty group `local_name_ids` (`can_use_group_names == false`) on a
  //      sorted packed track falls back to `entry_name_indices` color lookup,
  //      while an unsorted packed track bypasses zoom-MIP with 0 misses and
  //      renders raw events cleanly.
  {
    FlameChartTimelineData sorted_no_lut = MakeSingleThreadZoomTimeline(
        "SortedNoLutThread", {}, /*all_levels_start_sorted=*/true);
    sorted_no_lut.interned_string_pool = {"", "pb_op"};
    // Leave groups[1].local_name_ids empty so can_use_group_names == false.
    constexpr int kN = 12000;
    sorted_no_lut.packed_start_ps_.Reserve(kN);
    sorted_no_lut.packed_total_ps_.Reserve(kN);
    sorted_no_lut.entry_name_indices.assign(kN, 1u);
    for (int i = 0; i < kN; ++i) {
      sorted_no_lut.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                              5'000'000ULL);
      sorted_no_lut.packed_total_ps_.PushBack(2'000'000ULL);
    }
    sorted_no_lut.level_offsets = {0, static_cast<size_t>(kN)};
    const std::vector<Timeline::GpuFlameBatch>& sorted_batches = LoadAndDrawGpu(
        timeline_, std::move(sorted_no_lut), {0.0, 61000.0}, {0.0, 15000.0});
    ASSERT_EQ(sorted_batches.size(), 1u);
    EXPECT_TRUE(sorted_batches[0].is_dynamic);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);

    FlameChartTimelineData packed_unsorted = MakeSingleThreadZoomTimeline(
        "PackedUnsortedThread", {}, /*all_levels_start_sorted=*/false);
    packed_unsorted.interned_string_pool = {"", "pb_op"};
    packed_unsorted.packed_start_ps_.Reserve(kN);
    packed_unsorted.packed_total_ps_.Reserve(kN);
    packed_unsorted.entry_name_indices.assign(kN, 1u);
    for (int i = 0; i < kN; ++i) {
      int slot = i + 5;
      if (i == 0) {
        slot = 2000;
      } else if (i == 1) {
        slot = 1000;
      } else if (i == 2) {
        slot = 0;
      } else if (slot == 1000 || slot == 2000) {
        slot = kN + 5 + (slot == 2000 ? 1 : 0);
      }
      packed_unsorted.packed_start_ps_.PushBack(static_cast<uint64_t>(slot) *
                                                5'000'000ULL);
      packed_unsorted.packed_total_ps_.PushBack(2'000'000ULL);
    }
    packed_unsorted.level_offsets = {0, static_cast<size_t>(kN)};
    const std::vector<Timeline::GpuFlameBatch>& unsorted_batches =
        LoadAndDrawGpu(timeline_, std::move(packed_unsorted), {0.0, 61000.0},
                       {0.0, 15000.0});
    ASSERT_EQ(unsorted_batches.size(), 1u);
    EXPECT_TRUE(unsorted_batches[0].is_dynamic);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    double min_emitted_start = std::numeric_limits<double>::max();
    const size_t pb_count =
        timeline_.dynamic_raw_flame_instances_count_for_test();
    for (size_t i = 0; i < pb_count; ++i) {
      min_emitted_start =
          std::min(min_emitted_start, DynamicInstanceSpan(timeline_, i).start);
    }
    EXPECT_LT(min_emitted_start, 5.0);
  }

  //   2) level_stats.non_overlapping == true with non-empty raw_prefix_max_ends
  //      disables fast_non_overlapping_level in GetOrBuildZoomMipChunk; event 1
  //      (500 us) overlaps event 2 (1 us) inside bin 0 so entering the
  //      non-overlapping bin-run path would truncate tile 0 max_end to ~11 us.
  {
    FlameChartTimelineData overlap_hint =
        MakePackedProcessTimeline(PackedProcessSpec{
            .num_levels = 1,
            .events_per_level = 24000,
            .start_step_ps = 2'000'000ULL,
            .dur_ps = 1'000'000ULL,
            .override_dur_index = 1,
            .override_dur_ps = 500'000'000ULL,
            .populate_level_stats = true,
            .non_overlapping = true,
            .string_pool = {"", "hint_op"},
        });
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(overlap_hint), {0.0, 48000.0}, {0.0, 12000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1000u);
    EXPECT_GT(DynamicInstanceSpan(timeline_, 0).end, 490.0);
  }

  //   3) packed_start_ps_ populated without packed_total_ps_ (uses legacy
  //      entry_total_times -> falls back to contiguous non-packed loop).
  {
    FlameChartTimelineData half_packed = MakeSingleThreadZoomTimeline(
        "HalfPackedThread", {}, /*all_levels_start_sorted=*/true);
    constexpr int kN = 12000;
    half_packed.packed_start_ps_.Reserve(kN);
    half_packed.entry_total_times.assign(kN, 2.0);
    half_packed.entry_names.assign(kN, "hp_op");
    for (int i = 0; i < kN; ++i) {
      half_packed.packed_start_ps_.PushBack(static_cast<uint64_t>(i) *
                                            5'000'000ULL);
    }
    half_packed.level_offsets = {0, static_cast<size_t>(kN)};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(half_packed), {0.0, 60000.0}, {0.0, 15000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1800u);
  }

  //   4) Mixed wide-name (compact_name_u32_) and narrow-name
  //   (compact_name_u16_)
  //      tracks in one trace plus an ungrouped packed level (lvl_group == null)
  //      ensure `wide_names = can_use_group_names && lvl_group->wide_name_ids`
  //      neither misreads compact_name_u32_ for narrow tracks nor dereferences
  //      null groups.
  {
    constexpr size_t kPerLvl = 16384;
    FlameChartTimelineData mixed;
    mixed.all_levels_start_sorted = true;
    mixed.interned_string_pool = {"", "narrow_track_op"};
    const ColorPalette default_palette = ColorPalette::Default();
    const absl::Span<const ImU32> trace_colors =
        default_palette.GetTraceColors();
    const ImU32 expected_narrow =
        GetColorForId(mixed.interned_string_pool[1], trace_colors);
    uint32_t wide_gid = 2;
    while (GetColorForId(absl::StrCat("wide_track_op_", wide_gid),
                         trace_colors) == expected_narrow) {
      mixed.interned_string_pool.push_back(
          absl::StrCat("wide_track_op_", wide_gid));
      ++wide_gid;
    }
    mixed.interned_string_pool.push_back(
        absl::StrCat("wide_track_op_", wide_gid));
    const ImU32 expected_wide =
        GetColorForId(mixed.interned_string_pool[wide_gid], trace_colors);
    ASSERT_NE(expected_narrow, expected_wide);

    Group proc = MakeProcessGroup("MixedProc", 0, 2, /*expanded=*/true, 1);
    proc.has_children = true;
    proc.child_indices = {1, 2};
    Group wide_thread =
        MakeThreadGroup("WideTrack", 0, 0, 1, /*expanded=*/true, 1, 10);
    wide_thread.wide_name_ids = true;
    wide_thread.local_name_ids.clear();
    wide_thread.name_offset = 0;
    Group narrow_thread =
        MakeThreadGroup("NarrowTrack", 0, 1, 1, /*expanded=*/true, 1, 11);
    narrow_thread.wide_name_ids = false;
    narrow_thread.local_name_ids = {1u};
    narrow_thread.name_offset = 0;
    mixed.groups = {proc, wide_thread, narrow_thread};

    mixed.ReservePacked(kPerLvl * 2);
    mixed.compact_name_u32_.reserve(kPerLvl);
    for (size_t i = 0; i < kPerLvl; ++i) {
      mixed.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 4'000'000ULL);
      mixed.packed_total_ps_.PushBack(2'000'000ULL);
      mixed.compact_name_u32_.push_back(wide_gid);
    }
    for (size_t i = 0; i < kPerLvl; ++i) {
      mixed.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 4'000'000ULL);
      mixed.packed_total_ps_.PushBack(2'000'000ULL);
      mixed.compact_name_u16_.push_back(0u);
    }
    mixed.level_offsets = {0, kPerLvl, kPerLvl * 2};

    const double end_us = static_cast<double>(kPerLvl) * 4.0;
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(mixed), {0.0, end_us}, {0.0, end_us * 0.25});
    ASSERT_EQ(batches.size(), 2u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_TRUE(batches[1].is_dynamic);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_LT(batches[1].instance_count, 2500u);
    ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 0u);
    // Level 1 (narrow track) draws second so dynamic_raw_scratch_ holds its
    // zoom-MIP instances.
    EXPECT_EQ(timeline_.dynamic_raw_flame_instance_color_for_test(0),
              expected_narrow);
    EXPECT_NE(timeline_.dynamic_raw_flame_instance_color_for_test(0),
              expected_wide);

    // Ungrouped packed level (FindGroupForLevel returns nullptr): building a
    // zoom-MIP chunk must short-circuit before dereferencing lvl_group.
    FlameChartTimelineData ungrouped;
    ungrouped.all_levels_start_sorted = true;
    ungrouped.interned_string_pool = {"", "ungrouped_op"};
    ungrouped.ReservePacked(kPerLvl);
    ungrouped.entry_name_indices.assign(kPerLvl, 1u);
    AppendUniformPackedEvents(ungrouped, static_cast<int>(kPerLvl), 0ULL,
                              4'000'000ULL, 2'000'000ULL, 0u);
    ungrouped.level_offsets = {0, kPerLvl};
    timeline_.set_data_time_range({0.0, end_us});
    timeline_.SetTimelineData(std::move(ungrouped));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    EXPECT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
  }

  // Part C: Monotonic zoom-MIP text candidate filtering (exact slice boundary
  // candidates at ti == s.tf and ti == s.tl - 1, sub-threshold kMinTextWidth
  // pre-check, selected skip, hovered skip, drawn text, overlays) and mouse
  // positioned below row (mouse_pos.y >= y_bottom + padding_bottom).
  {
    FlameChartTimelineData txt = MakeSingleThreadZoomTimeline(
        "TextCandThread", {"", "zoom_cand_label_check_0123456789"});
    int selected_idx = -1;
    int hovered_idx = -1;
    // Build strictly non-overlapping events across [0, 60000] us so
    // all_monotonic == true while placing 8 text candidates around [10000,
    // 22000] us (chunks 1 and 2 of 8,192-bin tier): left-clipped, exact
    // ti == s.tf, selected, hovered, < kMinTextWidth, exact ti == s.tl - 1,
    // right-clipped, and a single calibration label in [44000, 56000].
    struct SpecialEvent {
      uint64_t start_ps;
      uint64_t dur_ps;
      uint64_t step_ps;
      int* out_idx;
    };
    const std::array<SpecialEvent, 8> specials = {{
        {8'000'000'000ULL, 200'000'000ULL, 205'000'000ULL, nullptr},
        {9'800'000'000ULL, 2'000'000'000ULL, 2'005'000'000ULL, nullptr},
        {12'000'000'000ULL, 2'000'000'000ULL, 2'005'000'000ULL, &selected_idx},
        {14'200'000'000ULL, 2'000'000'000ULL, 2'005'000'000ULL, &hovered_idx},
        {16'500'000'000ULL, 32'000'000ULL, 35'000'000ULL, nullptr},
        {20'200'000'000ULL, 2'000'000'000ULL, 2'005'000'000ULL, nullptr},
        {22'400'000'000ULL, 200'000'000ULL, 205'000'000ULL, nullptr},
        {46'000'000'000ULL, 2'000'000'000ULL, 2'005'000'000ULL, nullptr},
    }};
    txt.ReservePacked(13000);
    size_t next_special = 0;
    for (uint64_t cur_ps = 0; cur_ps < 60'000'000'000ULL;) {
      if (next_special < specials.size() &&
          cur_ps >= specials[next_special].start_ps) {
        const SpecialEvent& sp = specials[next_special++];
        const int idx = PushPackedEvent(txt, cur_ps, sp.dur_ps, 0u);
        if (sp.out_idx != nullptr) {
          *sp.out_idx = idx;
        }
        cur_ps += sp.step_ps;
      } else {
        PushPackedEvent(txt, cur_ps, 2'000'000ULL, 0u);
        cur_ps += 5'000'000ULL;
      }
    }
    ASSERT_GE(selected_idx, 0);
    ASSERT_GE(hovered_idx, 0);
    txt.level_offsets = {0, txt.total_events()};

    timeline_.set_data_time_range({0.0, 60000.0});
    timeline_.SetTimelineData(std::move(txt));
    timeline_.set_selected_event_index_for_test(-1);
    ImGui::GetIO().AddMousePosEvent(0.0f, 700.0f);

    // Baseline window [30000, 42000] has identical width/chrome and 0 wide text
    // candidates; [44000, 56000] has exactly 1 identical label for calibration.
    timeline_.SetVisibleRange({30000.0, 42000.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    const int vtx_no_text = ImGui::GetDrawData()->TotalVtxCount;

    timeline_.SetVisibleRange({44000.0, 56000.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    const int one_label_vtx = ImGui::GetDrawData()->TotalVtxCount - vtx_no_text;
    ASSERT_GT(one_label_vtx, 80);

    // Window [10000, 22000] with no selection/hover must draw all 4 wide text
    // labels (including exact boundary candidates at ti == s.tf and
    // ti == s.tl - 1).
    timeline_.SetVisibleRange({10000.0, 22000.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& plain_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(plain_batches.size(), 1u);
    const int vtx_plain = ImGui::GetDrawData()->TotalVtxCount;
    const int four_labels_delta = vtx_plain - vtx_no_text;
    EXPECT_GT(four_labels_delta, 3 * one_label_vtx + one_label_vtx / 2);
    EXPECT_LT(four_labels_delta, 4 * one_label_vtx + one_label_vtx / 2);

    // Selecting 12000 skips its DrawEventTextOnly pass and draws its overlay
    // via DrawMipSelectedAndHoveredOverlays (adds rect/border only, not a
    // second copy of the label).
    timeline_.set_selected_event_index_for_test(selected_idx);
    const std::vector<Timeline::GpuFlameBatch>& sel_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(sel_batches.size(), 1u);
    const int vtx_sel = ImGui::GetDrawData()->TotalVtxCount;
    EXPECT_GT(vtx_sel, vtx_plain);
    EXPECT_LT(vtx_sel - vtx_plain, one_label_vtx);

    // Hovering 14200 (with no selection) skips its DrawEventTextOnly pass and
    // draws its hover overlay without duplicating its label.
    const Timeline::GpuFlameBatch b = sel_batches[0];
    const float row_mid_y = (b.y_top + b.y_bottom) * 0.5f;
    const float hover_x =
        b.screen_x_offset +
        static_cast<float>((14700.0 - b.visible_start_us) * b.px_per_us);
    timeline_.set_selected_event_index_for_test(-1);
    ImGui::GetIO().AddMousePosEvent(hover_x, row_mid_y);
    const std::vector<Timeline::GpuFlameBatch>& hover_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(hover_batches.size(), 1u);
    EXPECT_TRUE(hover_batches[0].is_dynamic);
    const int vtx_hov = ImGui::GetDrawData()->TotalVtxCount;
    EXPECT_GT(vtx_hov, vtx_plain);
    EXPECT_LT(vtx_hov - vtx_plain, one_label_vtx);

    // Move mouse strictly below the row (mouse_pos.y >= y_bottom + padding).
    timeline_.set_selected_event_index_for_test(selected_idx);
    ImGui::GetIO().AddMousePosEvent(hover_x, b.y_bottom + 40.0f);
    const std::vector<Timeline::GpuFlameBatch>& below_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(below_batches.size(), 1u);
    EXPECT_TRUE(below_batches[0].is_dynamic);
    timeline_.set_selected_event_index_for_test(-1);
  }

  // Part D: Non-monotonic sorted zoom-MIP fallback hitting
  // TryDrawMipTilesForLevel dynamic GPU buffer overflow falls back cleanly to
  // CPU MIP tiles.
  {
    FlameChartTimelineData nm = MakePackedProcessTimeline(PackedProcessSpec{
        .num_levels = 1,
        .events_per_level = 24000,
        .start_step_ps = 2'500'000ULL,
        .dur_ps = 1'500'000ULL,
        .override_dur_index = 10,
        .override_dur_ps = 20'000'000'000ULL,
        .all_levels_start_sorted = true,
        .string_pool = {"", "nm_overflow_op"},
    });
    timeline_.set_max_dynamic_gpu_flame_instances_for_test(100u);
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(nm), {0.0, 60000.0}, {10000.0, 25000.0});
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_EQ(timeline_.dynamic_flame_test_offset_for_test(), 0u);
    EXPECT_TRUE(batches.empty());
    EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, 0);
    timeline_.set_max_dynamic_gpu_flame_instances_for_test(
        std::numeric_limits<size_t>::max());
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipTierBoundariesCacheKeysLruAndEvictionAccounting) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // Part A: Finest zoom tier (zoom_tier == 0, 262,144 bins) must be selectable.
  // With span ~ 499,000 us: tier 1 (131,072 bins) has bw ~ 3.81 us and tier 0
  // (262,144 bins) has bw ~ 1.90 us. Viewing [0, 3500] at 1920 px gives
  // max_bin_w ~ 2.57 us (between 1.90 and 3.81 us), selecting zoom_tier == 0.
  {
    FlameChartTimelineData tier0 =
        MakeSingleThreadZoomTimeline("Tier0Thread", {"", "t0_op"});
    tier0.ReservePacked(12000);
    AppendUniformPackedEvents(tier0, 5000, 0ULL, 700'000ULL, 300'000ULL, 0u);
    AppendUniformPackedEvents(tier0, 7000, 3'500'000'000ULL, 71'000'000ULL,
                              1'000'000ULL, 0u);
    tier0.level_offsets = {0, tier0.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(tier0), {0.0, 502000.0}, {0.0, 3500.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_TRUE(batches[0].is_dynamic);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2500u);
  }

  // Exact IEEE-754 equality `bw == max_bin_w` (1.25 == 1.25) on zoom_tier 0:
  // span = 327,680 us / 262,144 bins = 1.25 us, and viewing [0, exact_width]
  // yields px_per_time_unit == 1.0, us_per_px == 1.0, and max_bin_w == 1.25.
  {
    timeline_.SetVisibleRange({0.0, 1024.0}, /*animate=*/false);
    const double exact_width = timeline_.px_per_time_unit() * 1024.0;
    ASSERT_GT(exact_width, 0.0);
    FlameChartTimelineData eq_bw =
        MakeSingleThreadZoomTimeline("ExactBwThread", {"", "eq_op"});
    eq_bw.ReservePacked(2001);
    AppendUniformPackedEvents(eq_bw, 2000, 0ULL, 500'000ULL, 250'000ULL, 0u);
    PushPackedEvent(eq_bw, 327'679'000'000ULL, 1'000'000ULL, 0u);
    eq_bw.level_offsets = {0, eq_bw.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(eq_bw), {0.0, 327680.0}, {0.0, exact_width});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_DOUBLE_EQ(timeline_.px_per_time_unit(), 1.0);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1200u);
  }

  // Part B: Exact vis_chunk_count == 17 (> 16) cap, exact pre_bin_limit
  // boundary (bin == pre_bin_limit must not duplicate c_vis_first), and tier
  // bit separation in cache keys.
  {
    timeline_.set_data_time_range({0.0, 60000.0});
    timeline_.SetTimelineData(
        MakeStandardZoomTimeline(12000, 5'000'000ULL, 2'000'000ULL, "key_op"));

    // At DisplaySize(16000, 800), [0, 15200] gives max_bin_w ~ 1.20 us,
    // selecting 65,536-bin tier (bw = 0.916 us, chunk_w = 937.5 us) with
    // c_vis_first=0 and c_vis_last=16 -> exact 17 chunks (> 16), skipping MIP.
    ImGui::GetIO().DisplaySize = ImVec2(16000.0f, 800.0f);
    timeline_.SetVisibleRange({0.0, 15200.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);

    // Event at 7,500 us lands in bin 1024 == pre_bin_limit for c_vis_first=1.
    // Cold draw must have zero cache hits (no duplicate c_vis_first).
    timeline_.SetVisibleRange({7500.0, 22500.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& pre_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(pre_batches.size(), 1u);
    EXPECT_FLOAT_EQ(pre_batches[0].padding_right_px, 0.0f);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    ASSERT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);

    // Zooming to tier 4 (16,384 bins) chunk 0 must miss rather than colliding
    // with tier 5 chunk 0.
    timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    const size_t hits_before_zoom = timeline_.zoom_mip_cache_hits_for_test();
    const size_t misses_before_zoom =
        timeline_.zoom_mip_cache_misses_for_test();
    timeline_.SetVisibleRange({0.0, 7000.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& tier4_batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(tier4_batches.size(), 1u);
    EXPECT_FLOAT_EQ(tier4_batches[0].padding_right_px, 0.0f);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), hits_before_zoom);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), misses_before_zoom);

    // Exact 17-chunk sorted lookback boundary (15 lookback chunks 0..14 plus
    // vis_chunk_count == 2 chunks 15..16 at tier 3, span = 32,768 us, bw = 1
    // us, chunk_w = 1,024 us): the 15th lookback chunk hits
    // `chunk_indices.size() + vis_chunk_count == 14 + 2 == 16 >= 16` and must
    // abort with 0 misses rather than admitting 17 chunks under `>`.
    FlameChartTimelineData cap17 =
        MakeSingleThreadZoomTimeline("LookbackCap17Thread", {"", "cap17_op"});
    cap17.ReservePacked(516);
    PushPackedEvent(cap17, 0ULL, 16'000'000'000ULL, 0u);
    for (int c = 1; c < 15; ++c) {
      const uint64_t start_ps =
          (static_cast<uint64_t>(c) * 1024ULL + 512ULL) * 1'000'000ULL;
      PushPackedEvent(cap17, start_ps, 16'000'000'000ULL - start_ps, 0u);
    }
    AppendUniformPackedEvents(cap17, 500, 15'400'000'000ULL, 3'000'000ULL,
                              1'000'000ULL, 0u);
    PushPackedEvent(cap17, 32'767'000'000ULL, 1'000'000ULL, 0u);
    cap17.level_offsets = {0, cap17.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& cap_batches = LoadAndDrawGpu(
        timeline_, std::move(cap17), {0.0, 32768.0}, {15400.0, 17300.0});
    ASSERT_EQ(cap_batches.size(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  }

  // Part C: Distinct levels must not collide in ZoomMipCacheKey.
  {
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_,
        MakeStandardZoomTimeline(12000, 5'000'000ULL, 2'000'000ULL, "lvl_op",
                                 /*num_levels=*/2),
        {0.0, 60000.0}, {0.0, 15000.0});
    ASSERT_EQ(batches.size(), 2u);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    EXPECT_GE(timeline_.zoom_mip_cache_misses_for_test(), 4u);
  }

  // Part D: Negative-origin level (level_min_ts = -100,000 us) on chunk_idx > 0
  // verifies `(s_mid - level_min_ts)` in FindFirstEventIndexAtOrAfterBin.
  {
    FlameChartTimelineData neg = MakeSingleThreadZoomTimeline(
        "NegOriginThread", {}, /*all_levels_start_sorted=*/true);
    AppendLegacyUniformEvents(neg, 12000, "neg_op", -100000.0, 5.0, 2.0);
    neg.level_offsets = {0, 12000};
    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(neg), {-100000.0, -40000.0}, {-85000.0, -70000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    EXPECT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1800u);
    EXPECT_LT(timeline_.dynamic_raw_flame_instances_count_for_test(), 2500u);
    EXPECT_NEAR(DynamicInstanceSpan(timeline_, 0).start, -85000.0, 20.0);
  }

  // Part E: LRU splice promotion on cache hit, victim byte subtraction on
  // eviction, and oversized-entry early return preserving existing entries.
  {
    timeline_.set_data_time_range({0.0, 60000.0});
    timeline_.SetTimelineData(
        MakeStandardZoomTimeline(12000, 5'000'000ULL, 2'000'000ULL, "lru_op"));
    timeline_.ensure_level_mip_pyramid_for_test(0);

    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    const size_t one_chunk_bytes = timeline_.zoom_mip_cache_bytes_for_test();
    ASSERT_GT(one_chunk_bytes, 4096u);
    const size_t two_chunk_budget = one_chunk_bytes * 2u + 512u;
    timeline_.set_max_zoom_mip_cache_bytes_for_test(two_chunk_budget);

    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 1));
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 2u);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    // Touch chunk 0 -> promotes chunk 0 to MRU so chunk 1 becomes LRU victim.
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 1u);
    // Loading chunk 2 evicts chunk 1 (subtracting its bytes) while retaining 0.
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 2));
    EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), two_chunk_budget);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 2u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 3u);
    timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);

    // Oversized dense chunk (> budget) must return false BEFORE evicting an
    // existing small empty-gap chunk.
    timeline_.SetTimelineData(MakeGapPackedTimeline("GapLruThread", "gl_op"));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    timeline_.set_max_zoom_mip_cache_bytes_for_test(2048u);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 2));
    const size_t small_bytes = timeline_.zoom_mip_cache_bytes_for_test();
    ASSERT_GT(small_bytes, 0u);
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), small_bytes);
    timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);
  }

  // Part F: 200 visible events in 200 distinct bins (total_visible_tiles ==
  // actual_visible_events > 128) must reject zoom-MIP and fall back to
  // TryDrawDynamicGpuEventsForLevel (which routes the selected event to
  // dynamic_instant_scratch_ and emits 199 GPU instances instead of 200 tiles).
  {
    FlameChartTimelineData one_per_bin =
        MakeSingleThreadZoomTimeline("OnePerBinThread", {"", "opb_op"});
    constexpr int kPre = 5900;
    one_per_bin.ReservePacked(12000);
    AppendUniformPackedEvents(one_per_bin, kPre, 0ULL, 2'000'000ULL,
                              1'000'000ULL, 0u);
    AppendUniformPackedEvents(one_per_bin, 200, 15'000'000'000ULL,
                              50'000'000ULL, 2'000'000ULL, 0u);
    AppendUniformPackedEvents(one_per_bin, 5900, 30'000'000'000ULL,
                              5'000'000ULL, 1'000'000ULL, 0u);
    one_per_bin.level_offsets = {0, one_per_bin.total_events()};
    timeline_.set_data_time_range({0.0, 60000.0});
    timeline_.SetVisibleRange({15000.0, 26000.0}, /*animate=*/false);
    timeline_.SetTimelineData(std::move(one_per_bin));
    timeline_.set_selected_event_index_for_test(kPre);
    const std::vector<Timeline::GpuFlameBatch>& batches =
        DrawFrameAndGetBatches(timeline_);
    EXPECT_GT(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].instance_count, 199u);
    timeline_.set_selected_event_index_for_test(-1);
  }

  // Part G: Unbuilt pyramid (`!is_built`) rejection in GetOrBuildZoomMipChunk,
  // cache hit/miss tracking, and `BuildLevelMipPyramids()` clearing both cached
  // zoom chunks and `mip_local_color_lut_group_`.
  {
    timeline_.set_data_time_range({0.0, 100000.0});
    // Use > kEagerMipEventThreshold (16,384) events so BuildLevelMipPyramids()
    // stays lazy and does not immediately repopulate `mip_local_color_lut_`.
    timeline_.SetTimelineData(
        MakeStandardZoomTimeline(20000, 5'000'000ULL, 2'000'000ULL, "ep_op"));
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);

    timeline_.ensure_level_mip_pyramid_for_test(0);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    ASSERT_GT(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    EXPECT_TRUE(timeline_.has_mip_local_color_lut_group_for_test());

    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);

    // Clearing `is_built` without rebuilding must reject GetOrBuildZoomMipChunk
    // rather than caching stale pyramid bounds.
    timeline_.mutable_level_mip_pyramids_for_test()[0].is_built = false;
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);

    // Direct BuildLevelMipPyramids() must clear zoom chunks and the local LUT
    // group pointer.
    timeline_.build_level_mip_pyramids_for_test();
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
    EXPECT_FALSE(timeline_.has_mip_local_color_lut_group_for_test());
  }
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipBoundaryUlpOversizedRememberedPinnedPreservationAndLutRetention) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // Part A: IEEE-754 1-ULP chunk-boundary agreement between `EntryStartUs`
  // (`/ 1e6`) and `BuildZoomMipChunkPackedFastPath`. At `span_ps =
  // 58,720,256,000` (58,720.256 us) and `num_bins = 8,192`, an event at
  // `abs_s_ps = 7,340,032,000` satisfies `double(abs_s_ps) * 1e-6 <
  // double(abs_s_ps) / 1e6`, placing it in bin 1024 (chunk 1 `bin_begin`)
  // under `/ 1e6` but bin 1023 (dropped by chunk 1) under `* 1e-6`.
  {
    constexpr uint64_t kSpanPs = 58'720'256'000ULL;
    constexpr uint64_t kBoundaryStartPs = 7'340'032'000ULL;
    constexpr double kBoundaryStartUs =
        static_cast<double>(kBoundaryStartPs) / 1e6;
    constexpr double kSpanUs = static_cast<double>(kSpanPs) / 1e6;

    FlameChartTimelineData ulp =
        MakeSingleThreadZoomTimeline("UlpBoundaryThread", {"", "ulp_op"});
    ulp.ReservePacked(12000);
    // Chunk 0 events strictly before the chunk 1 boundary so chunk 0 is not
    // selected when viewing `[kBoundaryStartUs, kBoundaryStartUs + 15000.0]`.
    AppendUniformPackedEvents(ulp, 1000, 0ULL, 7'000'000ULL, 1'000'000ULL, 0u);
    // Isolated event directly on the chunk 1 `bin_begin` (bin 1024) boundary.
    PushPackedEvent(ulp, kBoundaryStartPs, 1'000'000ULL, 0u);
    // Dense chunk 1..3 events starting strictly after bin 1024 (`+ 20 us`).
    AppendUniformPackedEvents(ulp, 10998, kBoundaryStartPs + 20'000'000ULL,
                              4'600'000ULL, 1'000'000ULL, 0u);
    // Final anchor establishing exact `level_max_ts = kSpanUs`.
    PushPackedEvent(ulp, kSpanPs - 1'000'000ULL, 1'000'000ULL, 0u);
    ulp.level_offsets = {0, ulp.total_events()};

    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_, std::move(ulp), {0.0, kSpanUs},
                       {kBoundaryStartUs, kBoundaryStartUs + 15000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1000u);
    const InstanceSpan first_tile = DynamicInstanceSpan(timeline_, 0);
    EXPECT_NEAR(first_tile.start, kBoundaryStartUs, 0.05);
    EXPECT_NEAR(first_tile.end, kBoundaryStartUs + 1.0, 0.05);
  }

  // Part B: Oversized chunk keys are remembered until `ClearZoomMipCache()`
  // so repeated frames/lookups do not rebuild and discard the same chunk.
  {
    timeline_.SetTimelineData(
        MakeGapPackedTimeline("OversizedMemoThread", "om"));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    timeline_.set_max_zoom_mip_cache_bytes_for_test(2048u);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 2));
    const size_t small_bytes = timeline_.zoom_mip_cache_bytes_for_test();
    ASSERT_GT(small_bytes, 0u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);

    // First attempt builds, rejects, and remembers chunk 0 as oversized.
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), small_bytes);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 2u);

    // Subsequent attempts short-circuit without rebuilding or incrementing
    // misses until `ClearZoomMipCache()` clears the rejection set.
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 2u);
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), small_bytes);

    timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);
    EXPECT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);
  }

  // Part C: Pinned-entry overflow checks fit against `pinned_bytes` BEFORE
  // evicting pre-existing unpinned entries in the LRU.
  {
    FlameChartTimelineData data;
    data.all_levels_start_sorted = true;
    data.interned_string_pool = {"", "pin_op"};
    Group proc = MakeProcessGroup("PinProc", 0, 2, /*expanded=*/true, 1);
    proc.has_children = true;
    proc.child_indices = {1, 2};
    Group t0 = MakeThreadGroup("PinnedLvl0", 0, 0, 1, /*expanded=*/true, 1, 10);
    t0.local_name_ids = {1u};
    t0.name_offset = 0;
    // Keep level 1 collapsed so Draw() only requests level 0 chunks.
    Group t1 = MakeThreadGroup("GapLvl1", 0, 1, 1, /*expanded=*/false, 1, 11);
    t1.local_name_ids = {1u};
    t1.name_offset = 12000;
    data.groups = {std::move(proc), std::move(t0), std::move(t1)};
    data.ReservePacked(24000);
    // Level 0: 12,000 events where chunks 0..3 start long straddling slices
    // (~32.8 KiB non-monotonic chunk each; 3 chunks = ~98.6 KiB, 4 = ~131 KiB).
    for (int i = 0; i < 12000; ++i) {
      const uint64_t dur_ps =
          (i % 1500 == 0)
              ? (static_cast<uint64_t>(60000 - i * 5) * 1'000'000ULL)
              : 2'000'000ULL;
      PushPackedEvent(data, static_cast<uint64_t>(i) * 5'000'000ULL, dur_ps,
                      0u);
    }
    // Level 1: 12,000 events with an empty gap across chunk 2 ([15000, 22500])
    // so chunk (lvl=1, tier=5, chunk=2) has tiny footprint (~96 B).
    AppendUniformPackedEvents(data, 6000, 0ULL, 1'000'000ULL, 500'000ULL, 0u);
    AppendUniformPackedEvents(data, 6000, 48'000'000'000ULL, 2'000'000ULL,
                              500'000ULL, 0u);
    data.level_offsets = {0, 12000, 24000};

    timeline_.set_data_time_range({0.0, 60000.0});
    timeline_.SetVisibleRange({30000.0, 45000.0}, /*animate=*/false);
    timeline_.SetTimelineData(std::move(data));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    timeline_.ensure_level_mip_pyramid_for_test(1);

    // Budget fits 3 pinned level-0 chunks (~98.6 KiB) + unpinned level-1 gap
    // chunk (~96 B), but NOT 4 pinned level-0 chunks (~131.5 KiB).
    timeline_.set_max_zoom_mip_cache_bytes_for_test(110u * 1024u);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(1, 5, 2));
    ASSERT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 1u);

    const std::vector<Timeline::GpuFlameBatch>& batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 5u);
    EXPECT_LE(timeline_.zoom_mip_cache_bytes_for_test(), 110u * 1024u);

    // The pre-existing unpinned level-1 chunk must still be cached (a hit, not
    // evicted before noticing that chunk 3 couldn't fit with pinned chunks).
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(1, 5, 2));
    EXPECT_EQ(timeline_.zoom_mip_cache_hits_for_test(), 1u);
    EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 5u);
    timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);
  }

  // Part D: `ClearZoomMipCache()` (invoked via
  // `set_max_zoom_mip_cache_bytes_for_test`) must NOT implicitly invalidate
  // `mip_local_color_lut_group_`.
  {
    timeline_.set_data_time_range({0.0, 100000.0});
    timeline_.SetTimelineData(
        MakeStandardZoomTimeline(20000, 5'000'000ULL, 2'000'000ULL, "lut_op"));
    timeline_.ensure_level_mip_pyramid_for_test(0);
    ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
    ASSERT_TRUE(timeline_.has_mip_local_color_lut_group_for_test());
    timeline_.set_max_zoom_mip_cache_bytes_for_test(kMaxZoomMipCacheBytes);
    EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
    EXPECT_TRUE(timeline_.has_mip_local_color_lut_group_for_test());
  }
}

TEST_F(
    RealTimelineImGuiFixture,
    ZoomMipSkipsDeadGpuAndTextVectorsForNonMonotonicChunksAndRejectsUnsorted) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // 1. Baseline monotonic sorted chunk caches both `tiles` and `gpu_instances`
  // (+ `text_candidate_indices`).
  timeline_.set_data_time_range({0.0, 60000.0});
  timeline_.SetTimelineData(MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 12000,
      .start_step_ps = 5'000'000ULL,
      .dur_ps = 2'000'000ULL,
      .all_levels_start_sorted = true,
      .string_pool = {"", "mono_fp_op"},
  }));
  ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
  const size_t monotonic_bytes = timeline_.zoom_mip_cache_bytes_for_test();
  ASSERT_GT(monotonic_bytes, 50000u);

  // 2. Sorted non-monotonic chunk (event 0 spans 30,000 us) must skip
  // `gpu_instances` and `text_candidate_indices`, saving >= 20 B/tile (~20 KiB
  // on a 1,024-tile chunk), while still rendering cleanly via fallback.
  timeline_.SetTimelineData(MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 12000,
      .start_step_ps = 5'000'000ULL,
      .dur_ps = 2'000'000ULL,
      .override_dur_index = 0,
      .override_dur_ps = 30'000'000'000ULL,
      .all_levels_start_sorted = true,
      .string_pool = {"", "nonmono_fp_op"},
  }));
  ASSERT_TRUE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
  const size_t non_monotonic_bytes = timeline_.zoom_mip_cache_bytes_for_test();
  EXPECT_GT(non_monotonic_bytes, 0u);
  EXPECT_LT(non_monotonic_bytes + 16384u, monotonic_bytes);
  timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  const std::vector<Timeline::GpuFlameBatch>& non_mono_batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(non_mono_batches.size(), 1u);
  EXPECT_TRUE(non_mono_batches[0].is_dynamic);

  // 3. Unsorted dataset (`all_levels_start_sorted = false`) must skip zoom-MIP
  // chunk building completely (0 misses, 0 cached bytes) and render via dynamic
  // raw GPU events across frames and pans.
  timeline_.SetTimelineData(MakePackedProcessTimeline(PackedProcessSpec{
      .num_levels = 1,
      .events_per_level = 12000,
      .start_step_ps = 5'000'000ULL,
      .dur_ps = 2'000'000ULL,
      .all_levels_start_sorted = false,
      .string_pool = {"", "unsorted_fp_op"},
  }));
  EXPECT_FALSE(timeline_.build_zoom_mip_chunk_for_test(0, 5, 0));
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  timeline_.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  const std::vector<Timeline::GpuFlameBatch>& unsorted_batches =
      DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(unsorted_batches.size(), 1u);
  EXPECT_TRUE(unsorted_batches[0].is_dynamic);
  EXPECT_EQ(timeline_.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
  timeline_.SetVisibleRange({10000.0, 25000.0}, /*animate=*/false);
  ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
  EXPECT_EQ(timeline_.zoom_mip_cache_misses_for_test(), 0u);
}

TEST_F(RealTimelineImGuiFixture,
       ZoomMipExactBinBoundariesColorBlendingMaxEndAndMonotonicity) {
  ImGui::GetIO().DisplaySize = ImVec2(1920.0f, 800.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // Part A: Exact 1.0 us bins (8,192 bins over [0, 8192] us) across packed
  // non-overlapping, contiguous non-packed, and CSR storage modes. Two
  // differently-colored events per bin verify bin_begin inclusion, bin_end
  // exclusion (no duplicate tile at bin 2048), per-bin max_end merge, and
  // blended RGB color on both interior and final tiles of a chunk.
  const size_t palette_sz = color_palette_.GetTraceColors().size();
  for (size_t i = 0; i < palette_sz; ++i) {
    ASSERT_TRUE(
        color_palette_
            .SetTraceColor(i, IM_COL32(static_cast<int>((i * 37) & 255),
                                       static_cast<int>((i * 73) & 255),
                                       static_cast<int>((i * 113) & 255), 255))
            .ok());
  }
  enum class StorageKind { kPackedNonOverlapping, kContiguousLegacy, kCsr };
  for (const StorageKind kind :
       {StorageKind::kPackedNonOverlapping, StorageKind::kContiguousLegacy,
        StorageKind::kCsr}) {
    SCOPED_TRACE(static_cast<int>(kind));
    constexpr int kBins = 8192;
    constexpr int kEvents = kBins * 2;
    FlameChartTimelineData data = MakeSingleThreadZoomTimeline(
        "BinThread",
        kind == StorageKind::kPackedNonOverlapping
            ? std::vector<std::string>{"", "BlendAlpha", "BlendBeta"}
            : std::vector<std::string>{});
    if (kind == StorageKind::kPackedNonOverlapping) {
      data.ReservePacked(kEvents);
      for (int b = 0; b < kBins; ++b) {
        const uint64_t base_ps = static_cast<uint64_t>(b) * 1'000'000ULL;
        PushPackedEvent(data, base_ps + 100'000ULL, 200'000ULL, 0u);
        PushPackedEvent(data, base_ps + 300'000ULL,
                        b == kBins - 1 ? 700'000ULL : 500'000ULL, 1u);
      }
      data.level_stats = {{.min_start_ps = 100'000ULL,
                           .max_end_ps = 8'192'000'000ULL,
                           .count = static_cast<uint32_t>(kEvents),
                           .non_overlapping = true}};
    } else {
      data.entry_names.reserve(kEvents);
      data.entry_levels.assign(kEvents, 0);
      data.entry_start_times.reserve(kEvents);
      data.entry_total_times.reserve(kEvents);
      for (int b = 0; b < kBins; ++b) {
        const double base_us = static_cast<double>(b);
        data.entry_names.push_back("BlendAlpha");
        data.entry_start_times.push_back(base_us + 0.1);
        data.entry_total_times.push_back(0.2);
        data.entry_names.push_back("BlendBeta");
        data.entry_start_times.push_back(base_us + 0.3);
        data.entry_total_times.push_back(b == kBins - 1 ? 0.7 : 0.5);
      }
      if (kind == StorageKind::kCsr) {
        data.level_event_indices.reserve(kEvents);
        for (int i = 0; i < kEvents; ++i) {
          data.level_event_indices.push_back(i);
        }
      }
    }
    data.level_offsets = {0, static_cast<size_t>(kEvents)};

    const std::vector<Timeline::GpuFlameBatch>& batches = LoadAndDrawGpu(
        timeline_, std::move(data), {0.0, 8192.0}, {1024.0, 2600.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    const size_t count = timeline_.dynamic_raw_flame_instances_count_for_test();
    ASSERT_GT(count, 1025u);

    // Tile 0 must be exact bin_begin (1024) with merged max_end 1024.8.
    const InstanceSpan tile0 = DynamicInstanceSpan(timeline_, 0);
    EXPECT_NEAR(tile0.start, 1024.1, 0.05);
    EXPECT_NEAR(tile0.end, 1024.8, 0.05);

    // Both interior tile 0 and chunk-1's final tile (index 1023, bin 2047)
    // must hold blended RGB distinct from the first event's unblended color.
    const ImU32 ev0_color = timeline_.get_event_color_for_test(0);
    const ImU32 ev1_color = timeline_.get_event_color_for_test(1);
    ASSERT_NE(ev0_color, ev1_color);
    EXPECT_NE(timeline_.dynamic_raw_flame_instance_color_for_test(0),
              ev0_color);
    EXPECT_NE(timeline_.dynamic_raw_flame_instance_color_for_test(1023),
              ev0_color);

    // Bin 2048 (chunk 1 bin_end / chunk 2 bin_begin) must appear exactly once.
    int count_at_2048 = 0;
    for (size_t i = 0; i < count; ++i) {
      const double start_us = DynamicInstanceSpan(timeline_, i).start;
      if (start_us >= 2047.9 && start_us <= 2048.5) {
        ++count_at_2048;
      }
    }
    EXPECT_EQ(count_at_2048, 1);
  }

  // Part B: Scalar AddEventToZoomMipAccum must update dominant_event_index when
  // a later event in the same bin has larger duration.
  {
    FlameChartTimelineData dom = MakeSingleThreadZoomTimeline(
        "ScalarDomThread", {}, /*all_levels_start_sorted=*/true);
    AppendLegacyUniformEvents(dom, 1, "s", 0.0, 0.0, 1.0);
    AppendLegacyUniformEvents(
        dom, 1, "dominant_wide_scalar_kernel_label_for_vertex_check", 1.0, 0.0,
        2000.0);
    AppendLegacyUniformEvents(dom, 11998, "s", 2020.0, 5.0, 2.0);
    dom.level_offsets = {0, 12000};
    timeline_.set_data_time_range({0.0, 62100.0});
    timeline_.SetTimelineData(std::move(dom));

    timeline_.SetVisibleRange({30000.0, 42000.0}, /*animate=*/false);
    ASSERT_EQ(DrawFrameAndGetBatches(timeline_).size(), 1u);
    const int vtx_base = ImGui::GetDrawData()->TotalVtxCount;

    timeline_.SetVisibleRange({0.0, 12000.0}, /*animate=*/false);
    const std::vector<Timeline::GpuFlameBatch>& batches =
        DrawFrameAndGetBatches(timeline_);
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    EXPECT_GT(ImGui::GetDrawData()->TotalVtxCount, vtx_base + 50);
  }

  // Part C: Sorted level with non-monotonic lookback chunk (tile 0 spans
  // [0, 30000] followed by short tiles in chunk 0) must set
  // max_end_monotonic=false and all_monotonic=false so tile 0 is not dropped
  // by monotonic binary search when viewing [15000, 29000].
  {
    FlameChartTimelineData non_mono_lookback =
        MakePackedProcessTimeline(PackedProcessSpec{
            .num_levels = 1,
            .events_per_level = 12000,
            .start_step_ps = 5'000'000ULL,
            .dur_ps = 2'000'000ULL,
            .override_dur_index = 0,
            .override_dur_ps = 30'000'000'000ULL,
            .string_pool = {"", "nm_lb_op"},
        });
    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_, std::move(non_mono_lookback), {0.0, 60000.0},
                       {15000.0, 29000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    ASSERT_GT(timeline_.dynamic_raw_flame_instances_count_for_test(), 1800u);
    const InstanceSpan tile0 = DynamicInstanceSpan(timeline_, 0);
    EXPECT_NEAR(tile0.start, 0.0, 1.0);
    EXPECT_NEAR(tile0.end, 30000.0, 1.0);
  }

  // Part D: Sorted non-monotonic chunk containing tiles starting strictly past
  // `visible_end_time` (28,000 us > 25,000 us) must filter them out via
  // `tile.min_start <= visible_end_time` in `CollectZoomVisibleTiles`'s
  // non-monotonic linear scan.
  {
    FlameChartTimelineData non_mono_clip =
        MakeSingleThreadZoomTimeline("NonMonoClipEndThread", {"", "nmc_op"},
                                     /*all_levels_start_sorted=*/true);
    constexpr int kN = 12000;
    non_mono_clip.ReservePacked(kN);
    for (int i = 0; i < kN; ++i) {
      const uint64_t s_ps = static_cast<uint64_t>(i) * 5'000'000ULL;
      // Make chunk 3 ([22500, 30000)) non-monotonic by giving the event at
      // 22,500 us a 10,000 us duration so later tiles in chunk 3 (including
      // those past 25,000 us) go through the linear clip loop.
      const uint64_t dur_ps = (i == 4500) ? 10'000'000'000ULL : 2'000'000ULL;
      PushPackedEvent(non_mono_clip, s_ps, dur_ps, 0u);
    }
    non_mono_clip.level_offsets = {0, non_mono_clip.total_events()};
    const std::vector<Timeline::GpuFlameBatch>& batches =
        LoadAndDrawGpu(timeline_, std::move(non_mono_clip), {0.0, 60000.0},
                       {10000.0, 25000.0});
    ASSERT_EQ(batches.size(), 1u);
    EXPECT_FLOAT_EQ(batches[0].padding_right_px, 0.0f);
    const size_t nmc_count =
        timeline_.dynamic_raw_flame_instances_count_for_test();
    ASSERT_GT(nmc_count, 1800u);
    double max_emitted_start = std::numeric_limits<double>::lowest();
    for (size_t i = 0; i < nmc_count; ++i) {
      max_emitted_start =
          std::max(max_emitted_start, DynamicInstanceSpan(timeline_, i).start);
    }
    EXPECT_LT(max_emitted_start, 26000.0);
  }
}

}  // namespace
}  // namespace testing
}  // namespace traceviewer
