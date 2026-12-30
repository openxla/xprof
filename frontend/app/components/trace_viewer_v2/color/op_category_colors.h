#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_OP_CATEGORY_COLORS_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_OP_CATEGORY_COLORS_H_

#include <array>
#include <cstddef>
#include <cstdint>

#include "absl/strings/string_view.h"
#include "imgui.h"

namespace traceviewer {

// Semantic categories for coloring ops on `XLA Ops` tracks.
enum class OpCategory : uint8_t {
  kCompute = 0,
  kCollectives = 1,
  kDataMovement = 2,
  kWaiting = 3,
  kOther = 4,
};

inline constexpr size_t kNumOpCategories = 5;
inline constexpr size_t kNumOpCategoryTones = 3;

// RGB darkening multipliers for the 1px internal right-edge hairline drawn on
// wide (`>= 4px`) non-aggregated `XLA Ops` slices.
inline constexpr float kLightOpCategoryEdgeDarkenFactor = 0.82f;
inline constexpr float kDarkOpCategoryEdgeDarkenFactor = 0.72f;

// Three intra-category luminance steps (`{lo, base, hi}`) around the canonical
// base tone, encoded in ImGui `0xAABBGGRR` byte order.
using OpCategoryToneTriplet = std::array<ImU32, kNumOpCategoryTones>;
using OpCategoryColorTable =
    std::array<OpCategoryToneTriplet, kNumOpCategories>;

// Light-theme OKLCH luminance-stratified 4+1 category tonal triplets
// (`{lo, base, hi}`), encoded in ImGui `0xAABBGGRR` byte order.
inline constexpr OpCategoryColorTable kLightOpCategoryColors = {{
    // Compute: #7EAEE3 / #88B8EE / #92C2F9
    {0xFFE3AE7E, 0xFFEEB888, 0xFFF9C292},
    // Collectives: #AF7BE1 / #B985EC / #C38FF7
    {0xFFE17BAF, 0xFFEC85B9, 0xFFF78FC3},
    // Data movement: #8CDBA4 / #96E6AE / #A0F1B8
    {0xFFA4DB8C, 0xFFAEE696, 0xFFB8F1A0},
    // Waiting: #E97968 / #F48372 / #FF8D7C
    {0xFF6879E9, 0xFF7283F4, 0xFF7C8DFF},
    // Other (neutral): #A6ABB0 / #B0B5BA / #BABFC4
    {0xFFB0ABA6, 0xFFBAB5B0, 0xFFC4BFBA},
}};

// Dark-theme OKLCH luminance-stratified 4+1 category tonal triplets
// (`{lo, base, hi}`), encoded in ImGui `0xAABBGGRR` byte order.
inline constexpr OpCategoryColorTable kDarkOpCategoryColors = {{
    // Compute: #144477 / #1D4C80 / #255489
    {0xFF774414, 0xFF804C1D, 0xFF895425},
    // Collectives: #7342A0 / #7B4AA9 / #8352B2
    {0xFFA04273, 0xFFA94A7B, 0xFFB25283},
    // Data movement: #1E6A3E / #287246 / #317A4E
    {0xFF3E6A1E, 0xFF467228, 0xFF4E7A31},
    // Waiting: #811B12 / #8A251B / #932E23
    {0xFF121B81, 0xFF1B258A, 0xFF232E93},
    // Other (neutral): #44484E / #4C5056 / #54585E
    {0xFF4E4844, 0xFF56504C, 0xFF5E5854},
}};

// Returns true when `background_color` contrasts more strongly with white than
// with black.
bool IsDarkPaletteBackground(ImU32 background_color);

// Returns `kDarkOpCategoryColors` for dark backgrounds and
// `kLightOpCategoryColors` for light backgrounds.
const OpCategoryColorTable& GetDefaultOpCategoryColors(ImU32 background_color);

// Returns the canonical middle (`base`) color for `category` in `table`.
// Out-of-range enum values fall back to `OpCategory::kOther`.
ImU32 GetOpCategoryBaseColor(OpCategory category,
                             const OpCategoryColorTable& table);

// Returns a deterministic 3-step intra-category tonal shade for `op_name` in
// `table`, keeping identical op names consistent across steps and refetches.
ImU32 GetOpCategoryTonalColor(OpCategory category, absl::string_view op_name,
                              const OpCategoryColorTable& table);

// Returns the 1px internal right-edge RGB darken multiplier matching the
// luminance polarity of `table` (`kDarkOpCategoryEdgeDarkenFactor` for dark
// fills, `kLightOpCategoryEdgeDarkenFactor` for light fills).
float GetOpCategoryEdgeDarkenFactorForTable(const OpCategoryColorTable& table);

// Scales the RGB channels of `color` by `scale` (clamped to `[0, 255]`) while
// preserving the alpha channel unchanged.
ImU32 DarkenColorRgb(ImU32 color, float scale);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_OP_CATEGORY_COLORS_H_
