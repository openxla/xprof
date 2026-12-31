#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"

#include <cstddef>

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

}  // namespace traceviewer
