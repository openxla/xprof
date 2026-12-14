#include <algorithm>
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
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_test_fixture.h"

namespace traceviewer {
namespace testing {
namespace {

using ::testing::_;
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

  // Aliasing full_events span reuses the MIP pyramid (emitting a GPU flame
  // batch) and does not draw level 1's selected event.
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);
  const size_t gpu_batches_before_alias =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, full_events, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  EXPECT_GT(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_alias);
  EXPECT_FALSE(has_selected_border(*draw_list));

  // Non-aliasing exact copy skips the MIP pyramid (O(1) pointer+size check).
  const size_t gpu_batches_before_exact =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, exact_copy, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  EXPECT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_exact);
  EXPECT_FALSE(has_selected_border(*draw_list));

  // Non-aliasing span sharing (size, front, back) with a differing interior
  // element must NOT reuse the MIP pyramid and must render the interior event.
  const size_t gpu_batches_before_modified =
      timeline_.emitted_gpu_flame_batches_for_test().size();
  draw_list->VtxBuffer.resize(0);
  timeline_.DrawEventsForLevelBase(0, modified_span, 0.05, 0, pos, max, 16.0f,
                                   1.0f);
  EXPECT_EQ(timeline_.emitted_gpu_flame_batches_for_test().size(),
            gpu_batches_before_modified);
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

}  // namespace
}  // namespace testing
}  // namespace traceviewer
