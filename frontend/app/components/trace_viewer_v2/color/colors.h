#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_COLORS_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_COLORS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"

namespace traceviewer {

// ImGui uses a 0xAABBGGRR color format. To ensure the color preview in some
// IDEs matches the actual rendered color, the hex values are defined with
// reversed relative to a standard #RRGGBB hex representation.
//
// For example, to get the color #C597FF (RR=C5, GG=97, BB=FF), the
// ImU32 value is defined as 0xFF_FF97C5 (AA=FF, BB=FF, GG=97, RR=C5).

// Static palette:
// go/keep-sorted start
// Blue 60: #3782FA
inline constexpr ImU32 kBlue60 = 0xFFFA8237;
// Blue 70: #7BAAF7
inline constexpr ImU32 kBlue70 = 0xFFF7AA7B;
// Blue 80: #A1C9FF
inline constexpr ImU32 kBlue80 = 0xFFFFC9A1;
// Deep rose for canvas bookmarks and badges (#C2185B, 5.87:1 contrast with white).
inline constexpr ImU32 kBookmarkRoseColor = 0xFF5B18C2;
// Cyan 70: #00BBDF
inline constexpr ImU32 kCyan70 = 0xFFDFBB00;
// Cyan80: #A1E4F2
inline constexpr ImU32 kCyan80 = 0xFFF2E4A1;
// Green 80: #80DA88
inline constexpr ImU32 kGreen80 = 0xFF88DA80;
// Orange for the arrows to the consumers of the selected HLO op: #D9480F
inline constexpr ImU32 kHloConsumerArrowColor = 0xFF0F48D9;
// Teal for the arrows from the operands of the selected HLO op: #0B7285
inline constexpr ImU32 kHloProducerArrowColor = 0xFF85720B;
// Purple for Coordinator role section header accent: #A142F4
inline constexpr ImU32 kHtvCoordinatorRoleColor = 0xFFF442A1;
// Teal for Pathways Client role section header accent: #12A4AF
inline constexpr ImU32 kHtvPathwaysClientRoleColor = 0xFFAFA412;
// Green for Sampler role section header accent: #34A853
inline constexpr ImU32 kHtvSamplerRoleColor = 0xFF53A834;
// Orange 80: #FFB683
inline constexpr ImU32 kOrange80 = 0xFF83B6FF;
// Pink 70: #FF7DD2
inline constexpr ImU32 kPink70 = 0xFFD27FFF;
// Pink 80: #FFAEE4
inline constexpr ImU32 kPink80 = 0xFFE4AEFF;
// Purple 70: #C597FF
inline constexpr ImU32 kPurple70 = 0xFFFF97C5;
// Purple80: #D7AEFB
inline constexpr ImU32 kPurple80 = 0xFFFBAED7;
// Red 70: #FF8983
inline constexpr ImU32 kRed70 = 0xFF8389FF;
// Red80: #F6AEA9
inline constexpr ImU32 kRed80 = 0xFFA9AEF6;
// Yellow80: #FDE293
inline constexpr ImU32 kYellow80 = 0xFF93E2FD;
// Yellow 90: #FFE07C
inline constexpr ImU32 kYellow90 = 0xFF7CE0FF;
// go/keep-sorted end

// Baseline palette:
// go/keep-sorted start
// "inverse on surface" #F2F2F2
inline constexpr ImU32 kInverseOnSurfaceColor = 0xFFF2F2F2;
// "on secondary" #004A77
inline constexpr ImU32 kOnSecondaryFixedVariantColor = 0xFF774A00;
// "on surface" #1F1F1F
inline constexpr ImU32 kOnSurfaceColor = 0xFF1F1F1F;
// "outline" #747775
inline constexpr ImU32 kOutlineColor = 0xFF757774;
// "outline variant" #C4C7C5
inline constexpr ImU32 kOutlineVariantColor = 0xFFC5C7C4;
// Color schemes/Secondary colors/Secondary container (#C2E7FF)
inline constexpr ImU32 kSecondaryContainerColor = 0xFFFFE7C2;
// go/keep-sorted end

constexpr size_t kMaxColors = 24;

// Calculate relative luminance of a color.
float CalculateLuminance(ImU32 color);

// Calculate contrast ratio between two colors.
float CalculateContrastRatio(ImU32 color1, ImU32 color2);

// Get the best text color (dark or light) for a given background color to meet
// contrast requirements.
ImU32 GetTextColorForContrast(ImU32 background_color, ImU32 on_surface_color,
                              ImU32 inverse_on_surface_color);

class ColorPalette {
 public:
  struct Preset {
    ImU32 background;
    ImU32 foreground;
    ImU32 midtone;
    ImU32 flame_header;
    ImU32 collapsed_header;
    ImU32 expanded_header;
    ImU32 subtitle;
    ImU32 ruler_text;
    ImU32 ruler_line;
    ImU32 selection;
    ImU32 on_surface;
    ImU32 inverse_on_surface;
    absl::InlinedVector<ImU32, kMaxColors> trace_colors;
    absl::InlinedVector<ImU32, kMaxColors> flow_colors;
    // The arrows from the operands of the selected HLO op and to its consumers.
    ImU32 hlo_producer_arrow = kHloProducerArrowColor;
    ImU32 hlo_consumer_arrow = kHloConsumerArrowColor;
    // Theme-aware 4+1 semantic op category tonal triplets. When unset,
    // `ColorPalette` selects `kLightOpCategoryColors` or
    // `kDarkOpCategoryColors` based on `background` luminance.
    std::optional<OpCategoryColorTable> op_category_colors;
    static Preset Default() {
      return Preset{
          .background = 0xFFFFFFFF,
          .foreground = 0xFF000000,
          .midtone = kInverseOnSurfaceColor,
          .flame_header = kBlue70,
          .collapsed_header = kInverseOnSurfaceColor,
          .expanded_header = kSecondaryContainerColor,
          .subtitle = kOnSecondaryFixedVariantColor,
          .ruler_text = kOutlineColor,
          .ruler_line = kOutlineVariantColor,
          .selection = 0xFFFFC9A1,
          .on_surface = kOnSurfaceColor,
          .inverse_on_surface = kInverseOnSurfaceColor,
          .trace_colors = {kPurple70, kGreen80, kBlue80, kYellow90,
                           kOrange80, kPink70, kCyan70},
          .flow_colors = {kCyan80, kOrange80, kPurple80, kRed80, kYellow80}};
    }
  };
  enum Key : uint16_t {
    kUnknown = 0,
    kBackground,
    kForeground,
    kMidtone,
    kFlameHeader,
    kCollapsedHeader,
    kExpandedHeader,
    kSubtitle,
    kRulerText,
    kRulerLine,
    kSelection,
    kOnSurface,
    kInverseOnSurface,
    kHloProducerArrow,
    kHloConsumerArrow
  };

  explicit ColorPalette(const Preset& preset_palette);

  static ColorPalette Default() { return ColorPalette(Preset::Default()); }

  ColorPalette& operator=(const Preset& preset);

  absl::Status FromPreset(absl::string_view palette_name);

  absl::StatusOr<ImU32> GetColor(Key key) const;
  absl::StatusOr<ImU32> GetTraceColor(int index) const;
  absl::Span<const ImU32> GetTraceColors() const { return trace_colors_; }
  // Returns a contrasting text color using cached surface colors.
  ImU32 GetTextColorForBackground(ImU32 bg_color) const {
    return GetTextColorForContrast(bg_color, precomputed_on_surface_,
                                   precomputed_inverse_on_surface_);
  }
  absl::StatusOr<ImU32> GetFlowColor(int index) const;
  absl::Span<const ImU32> GetFlowColors() const { return flow_colors_; }
  const OpCategoryColorTable& GetOpCategoryColors() const {
    return op_category_colors_;
  }
  ImU32 GetOpCategoryBaseColor(OpCategory category) const {
    return traceviewer::GetOpCategoryBaseColor(category, op_category_colors_);
  }
  ImU32 GetOpCategoryColor(OpCategory category,
                           absl::string_view op_name) const {
    return GetOpCategoryTonalColor(category, op_name, op_category_colors_);
  }
  bool IsDarkBackground() const { return is_dark_background_; }
  float GetOpCategoryEdgeDarkenFactor() const {
    return op_category_edge_darken_factor_;
  }

  absl::Status SetColor(Key key, ImU32 color);

  absl::Status SetTraceColor(int index, ImU32 color);
  absl::Status SetTraceColors(absl::Span<const ImU32> colors);
  absl::Status PushTraceColor(ImU32 color);
  absl::Status PopTraceColor();

  absl::Status SetFlowColor(int index, ImU32 color);
  absl::Status PushFlowColor(ImU32 color);
  absl::Status PopFlowColor();

  uint64_t GetVersion() const { return version_; }
  uint64_t GetTraceVersion() const { return trace_version_; }
  uint64_t GetFlowVersion() const { return flow_version_; }
  uint64_t GetOpCategoryVersion() const { return op_category_version_; }
  const std::string& GetCurrentPresetName() const {
    return current_preset_name_;
  }
  // Returns true if the trace colors were replaced or edited after the current
  // preset was applied, so they no longer match `GetCurrentPresetName()`.
  bool HasCustomTraceColors() const { return has_custom_trace_colors_; }

 private:
  uint64_t version_ = 0;
  uint64_t trace_version_ = 0;
  uint64_t flow_version_ = 0;
  uint64_t op_category_version_ = 0;
  std::string current_preset_name_ = "Default";
  bool has_custom_trace_colors_ = false;
  absl::flat_hash_map<Key, ImU32> colors_;
  absl::InlinedVector<ImU32, kMaxColors> trace_colors_;
  absl::InlinedVector<ImU32, kMaxColors> flow_colors_;
  ImU32 precomputed_on_surface_ = kOnSurfaceColor;
  ImU32 precomputed_inverse_on_surface_ = kInverseOnSurfaceColor;
  OpCategoryColorTable op_category_colors_ = kLightOpCategoryColors;
  float op_category_edge_darken_factor_ = kLightOpCategoryEdgeDarkenFactor;
  bool has_explicit_op_category_colors_ = false;
  bool is_dark_background_ = false;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_COLOR_COLORS_H_
