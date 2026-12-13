#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_test_fixture.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace testing {
namespace {

using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::IsEmpty;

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
    Timeline& timeline, FlameChartTimelineData data, TimeRange range) {
  LoadTimelineForGpuDraw(timeline, std::move(data), range, range);
  return DrawFrameAndGetBatches(timeline);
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

}  // namespace
}  // namespace testing
}  // namespace traceviewer
