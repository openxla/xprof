#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "absl/strings/string_view.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"

namespace traceviewer {

namespace {

size_t CategoryIndex(OpCategory category) {
  const size_t index = static_cast<size_t>(category);
  return index < kNumOpCategories ? index
                                  : static_cast<size_t>(OpCategory::kOther);
}

}  // namespace

bool IsDarkPaletteBackground(ImU32 background_color) {
  const ImU32 opaque = background_color | IM_COL32_A_MASK;
  return CalculateContrastRatio(opaque, IM_COL32_WHITE) >
         CalculateContrastRatio(opaque, IM_COL32_BLACK);
}

const OpCategoryColorTable& GetDefaultOpCategoryColors(ImU32 background_color) {
  return IsDarkPaletteBackground(background_color) ? kDarkOpCategoryColors
                                                   : kLightOpCategoryColors;
}

ImU32 GetOpCategoryBaseColor(OpCategory category,
                             const OpCategoryColorTable& table) {
  return table[CategoryIndex(category)][1];
}

ImU32 GetOpCategoryTonalColor(OpCategory category, absl::string_view op_name,
                              const OpCategoryColorTable& table) {
  return GetColorForId(op_name, table[CategoryIndex(category)]);
}

float GetOpCategoryEdgeDarkenFactorForTable(const OpCategoryColorTable& table) {
  if (table == kDarkOpCategoryColors) {
    return kDarkOpCategoryEdgeDarkenFactor;
  }
  if (table == kLightOpCategoryColors) {
    return kLightOpCategoryEdgeDarkenFactor;
  }
  size_t dark_base_count = 0;
  for (size_t cat = 0; cat < kNumOpCategories; ++cat) {
    if (IsDarkPaletteBackground(table[cat][1])) {
      ++dark_base_count;
    }
  }
  return dark_base_count * 2 >= kNumOpCategories
             ? kDarkOpCategoryEdgeDarkenFactor
             : kLightOpCategoryEdgeDarkenFactor;
}

ImU32 DarkenColorRgb(ImU32 color, float scale) {
  const float clamped_scale = std::clamp(scale, 0.0f, 1.0f);
  const auto scale_channel = [clamped_scale](uint32_t channel) -> uint32_t {
    return static_cast<uint32_t>(
        std::clamp(static_cast<float>(channel) * clamped_scale, 0.0f, 255.0f));
  };
  const uint32_t r = scale_channel((color >> IM_COL32_R_SHIFT) & 0xFFu);
  const uint32_t g = scale_channel((color >> IM_COL32_G_SHIFT) & 0xFFu);
  const uint32_t b = scale_channel((color >> IM_COL32_B_SHIFT) & 0xFFu);
  const uint32_t a = (color >> IM_COL32_A_SHIFT) & 0xFFu;
  return IM_COL32(r, g, b, a);
}

}  // namespace traceviewer
