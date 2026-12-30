#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/palettes.h"

namespace traceviewer {
namespace {

using ::testing::ElementsAreArray;
using ::testing::status::StatusIs;

TEST(ColorGeneratorTest, ReturnsSameColorForSameId) {
  static constexpr ImU32 kColors[] = {0xFF0000FF, 0xFF00FF00, 0xFFFF0000};
  ImU32 color1 = GetColorForId("test_id", kColors);
  ImU32 color2 = GetColorForId("test_id", kColors);

  EXPECT_EQ(color1, color2);
}

TEST(ColorGeneratorTest, ReturnsDifferentColorForDifferentId) {
  static constexpr ImU32 kColors[] = {0xFF0000FF, 0xFF00FF00, 0xFFFF0000,
                                      0xFF00FFFF, 0xFFFFFF00};
  // These two strings are chosen because they hash to different values mod the
  // number of colors.
  const ImU32 color1 = GetColorForId("a", kColors);
  const ImU32 color2 = GetColorForId("aa", kColors);

  EXPECT_NE(color1, color2);
}

TEST(ColorsTest, CalculateLuminance) {
  // Black
  EXPECT_NEAR(CalculateLuminance(0xFF000000), 0.0f, 0.001f);
  // White
  EXPECT_NEAR(CalculateLuminance(0xFFFFFFFF), 1.0f, 0.001f);
  // Pure Red (0xFF0000FF in ImU32)
  EXPECT_NEAR(CalculateLuminance(0xFF0000FF), 0.2126f, 0.001f);
  // Pure Green (0xFF00FF00 in ImU32)
  EXPECT_NEAR(CalculateLuminance(0xFF00FF00), 0.7152f, 0.001f);
  // Pure Blue (0xFFFF0000 in ImU32)
  EXPECT_NEAR(CalculateLuminance(0xFFFF0000), 0.0722f, 0.001f);
}

TEST(ColorsTest, CalculateContrastRatio) {
  // White vs Black
  EXPECT_NEAR(CalculateContrastRatio(0xFFFFFFFF, 0xFF000000), 21.0f, 0.1f);
  // White vs White
  EXPECT_NEAR(CalculateContrastRatio(0xFFFFFFFF, 0xFFFFFFFF), 1.0f, 0.1f);
}

TEST(ColorsTest, GetTextColorForContrast_LightMode) {
  ImU32 on_surface = 0xFF000000;          // Black
  ImU32 inverse_on_surface = 0xFFFFFFFF;  // White

  // For a light background (white), prefer dark text
  EXPECT_EQ(GetTextColorForContrast(0xFFFFFFFF, on_surface, inverse_on_surface),
            on_surface);
  // For a dark background (black), prefer light text
  EXPECT_EQ(GetTextColorForContrast(0xFF000000, on_surface, inverse_on_surface),
            inverse_on_surface);

  // Edge case: Background just above threshold (contrast >= 4.5)
  // Color #757575 has luminance ~0.176, contrast with black is ~4.52
  ImU32 just_above_threshold = 0xFF757575;
  EXPECT_EQ(GetTextColorForContrast(just_above_threshold, on_surface,
                                    inverse_on_surface),
            on_surface);

  // Edge case: Background just below threshold (contrast < 4.5)
  // Color #747474 has luminance ~0.174, contrast with black is ~4.48
  ImU32 just_below_threshold = 0xFF747474;
  EXPECT_EQ(GetTextColorForContrast(just_below_threshold, on_surface,
                                    inverse_on_surface),
            inverse_on_surface);

  // Both meet 4.5, should prefer on_surface (Black)
  // Color #767676 has luminance ~0.180, contrast with black is ~4.6, with white
  // is ~4.56
  ImU32 both_ok_bg = 0xFF767676;
  EXPECT_EQ(GetTextColorForContrast(both_ok_bg, on_surface, inverse_on_surface),
            on_surface);
}

TEST(ColorsTest, GetTextColorForContrast_DarkMode) {
  ImU32 on_surface = 0xFFFFFFFF;          // White
  ImU32 inverse_on_surface = 0xFF000000;  // Black

  // For a dark background (black), prefer on_surface (White)
  EXPECT_EQ(GetTextColorForContrast(0xFF000000, on_surface, inverse_on_surface),
            on_surface);
  // For a light background (white), prefer inverse_on_surface (Black)
  EXPECT_EQ(GetTextColorForContrast(0xFFFFFFFF, on_surface, inverse_on_surface),
            inverse_on_surface);

  // Dark mode edge case: Background just above threshold (contrast >= 4.5)
  // Color #767676 has luminance ~0.180, contrast with white is ~4.56
  ImU32 dark_just_above = 0xFF767676;
  EXPECT_EQ(
      GetTextColorForContrast(dark_just_above, on_surface, inverse_on_surface),
      on_surface);

  // Dark mode edge case: Background just below threshold (contrast < 4.5)
  // Color #797979 has luminance ~0.190, contrast with white is ~4.37
  ImU32 dark_just_below = 0xFF797979;
  EXPECT_EQ(
      GetTextColorForContrast(dark_just_below, on_surface, inverse_on_surface),
      inverse_on_surface);

  // Both meet 4.5, should prefer on_surface (White)
  ImU32 both_ok_bg = 0xFF767676;
  EXPECT_EQ(GetTextColorForContrast(both_ok_bg, on_surface, inverse_on_surface),
            on_surface);
}

TEST(ColorPaletteTest, SetTraceColors_ValidInput) {
  ColorPalette palette = ColorPalette::Default();
  std::vector<ImU32> new_colors = {0xFF112233, 0xFF445566, 0xFF778899,
                                   0xFFAABBCC};

  EXPECT_OK(palette.SetTraceColors(new_colors));
  EXPECT_EQ(palette.GetTraceColors().size(), 4);
  EXPECT_EQ(palette.GetTraceColors()[0], 0xFF112233);
  EXPECT_EQ(palette.GetTraceColors()[3], 0xFFAABBCC);
}

TEST(ColorPaletteTest, SetTraceColors_EmptyInputFails) {
  ColorPalette palette = ColorPalette::Default();
  std::vector<ImU32> empty_colors;

  EXPECT_THAT(palette.SetTraceColors(empty_colors),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ColorPaletteTest, SetTraceColors_ExceedingMaxColorsFails) {
  ColorPalette palette = ColorPalette::Default();
  std::vector<ImU32> too_many_colors(kMaxColors + 1, 0xFFFFFFFF);

  EXPECT_THAT(palette.SetTraceColors(too_many_colors),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ColorPaletteTest, FromPreset_LoadsDefaultPaletteCatapult) {
  ColorPalette palette = ColorPalette::Default();
  EXPECT_EQ(kDefaultPalette, "Catapult");
  EXPECT_OK(palette.FromPreset(kDefaultPalette));
  EXPECT_EQ(palette.GetCurrentPresetName(), kDefaultPalette);
  EXPECT_EQ(palette.GetTraceColors().size(), 23);
  EXPECT_EQ(palette.GetTraceColors()[0], 0xFFA1A1FF);
}

TEST(ColorPaletteTest, FromPreset_LoadsDefault) {
  ColorPalette palette = ColorPalette::Default();
  EXPECT_OK(palette.FromPreset(kDefaultPalette));
  EXPECT_OK(palette.FromPreset("Default"));
  EXPECT_EQ(palette.GetCurrentPresetName(), "Default");
  EXPECT_EQ(palette.GetTraceColors().size(), 7);
}

TEST(ColorPaletteTest, FromPreset_NotFoundForUnknownPreset) {
  ColorPalette palette = ColorPalette::Default();
  EXPECT_THAT(palette.FromPreset("NonExistentPreset"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ColorPaletteTest, PresetHasNoCustomTraceColors) {
  ColorPalette palette = ColorPalette::Default();

  ASSERT_OK(palette.FromPreset(kDefaultPalette));

  EXPECT_FALSE(palette.HasCustomTraceColors());
}

TEST(ColorPaletteTest, ChangingTraceColorsMarksThemAsCustom) {
  ColorPalette replaced = ColorPalette::Default();
  ColorPalette edited = ColorPalette::Default();
  ColorPalette pushed = ColorPalette::Default();
  ColorPalette popped = ColorPalette::Default();

  ASSERT_OK(replaced.SetTraceColors({0xFF030201}));
  ASSERT_OK(edited.SetTraceColor(0, 0xFF030201));
  ASSERT_OK(pushed.PushTraceColor(0xFF030201));
  ASSERT_OK(popped.PopTraceColor());

  EXPECT_TRUE(replaced.HasCustomTraceColors());
  EXPECT_TRUE(edited.HasCustomTraceColors());
  EXPECT_TRUE(pushed.HasCustomTraceColors());
  EXPECT_TRUE(popped.HasCustomTraceColors());
}

TEST(ColorPaletteTest, ReapplyingPresetRestoresItsTraceColors) {
  ColorPalette palette = ColorPalette::Default();
  ASSERT_OK(palette.FromPreset(kDefaultPalette));
  const std::vector<ImU32> preset_trace_colors(palette.GetTraceColors().begin(),
                                               palette.GetTraceColors().end());
  ASSERT_OK(palette.SetTraceColors({0xFF030201}));

  ASSERT_OK(palette.FromPreset(kDefaultPalette));

  EXPECT_FALSE(palette.HasCustomTraceColors());
  EXPECT_THAT(palette.GetTraceColors(), ElementsAreArray(preset_trace_colors));
}

float ReferenceSrgbToLinear(float c) {
  if (c <= 0.03928f) {
    return c / 12.92f;
  }
  return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float ReferenceLuminance(ImU32 color) {
  const float r = ReferenceSrgbToLinear((color & 0xFF) / 255.0f);
  const float g = ReferenceSrgbToLinear(((color >> 8) & 0xFF) / 255.0f);
  const float b = ReferenceSrgbToLinear(((color >> 16) & 0xFF) / 255.0f);
  return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

TEST(ColorsTest, CalculateLuminanceMatchesIeeePowReference) {
  for (int i = 0; i < 256; ++i) {
    const float ref_linear =
        ReferenceSrgbToLinear(static_cast<float>(i) / 255.0f);
    const ImU32 gray = 0xFF000000 | (i << 16) | (i << 8) | i;
    EXPECT_NEAR(CalculateLuminance(gray), ref_linear, 1e-6f)
        << "Grayscale channel value " << i;

    const ImU32 pure_r = 0xFF000000 | i;
    EXPECT_NEAR(CalculateLuminance(pure_r), 0.2126f * ref_linear, 1e-6f)
        << "Red channel value " << i;

    const ImU32 pure_g = 0xFF000000 | (i << 8);
    EXPECT_NEAR(CalculateLuminance(pure_g), 0.7152f * ref_linear, 1e-6f)
        << "Green channel value " << i;

    const ImU32 pure_b = 0xFF000000 | (i << 16);
    EXPECT_NEAR(CalculateLuminance(pure_b), 0.0722f * ref_linear, 1e-6f)
        << "Blue channel value " << i;
  }
}

TEST(ColorsTest,
     GetTextColorForContrastMatchesReferenceAcrossAllChannelsAndPalette) {
  auto reference_contrast = [](ImU32 c1, ImU32 c2) -> float {
    const float l1 = ReferenceLuminance(c1);
    const float l2 = ReferenceLuminance(c2);
    return (std::max(l1, l2) + 0.05f) / (std::min(l1, l2) + 0.05f);
  };
  auto reference_text_color = [&](ImU32 bg, ImU32 on_surf,
                                  ImU32 inv_on_surf) -> ImU32 {
    return reference_contrast(bg, on_surf) >= 4.5f ? on_surf : inv_on_surf;
  };

  const ImU32 on_surface = 0xFF1F1F1F;
  const ImU32 inv_on_surface = 0xFFF2F2F2;

  // Test across all 256 channel values in grayscale, pure R, pure G, pure B.
  for (int i = 0; i < 256; ++i) {
    const ImU32 gray = 0xFF000000 | (i << 16) | (i << 8) | i;
    EXPECT_EQ(GetTextColorForContrast(gray, on_surface, inv_on_surface),
              reference_text_color(gray, on_surface, inv_on_surface));

    const ImU32 pure_r = 0xFF000000 | i;
    EXPECT_EQ(GetTextColorForContrast(pure_r, on_surface, inv_on_surface),
              reference_text_color(pure_r, on_surface, inv_on_surface));

    const ImU32 pure_g = 0xFF000000 | (i << 8);
    EXPECT_EQ(GetTextColorForContrast(pure_g, on_surface, inv_on_surface),
              reference_text_color(pure_g, on_surface, inv_on_surface));

    const ImU32 pure_b = 0xFF000000 | (i << 16);
    EXPECT_EQ(GetTextColorForContrast(pure_b, on_surface, inv_on_surface),
              reference_text_color(pure_b, on_surface, inv_on_surface));
  }

  // Test across all preset palette entries.
  for (const auto& [name, preset] : kPresetPalettes) {
    for (ImU32 c : preset.trace_colors) {
      EXPECT_EQ(GetTextColorForContrast(c, preset.on_surface,
                                        preset.inverse_on_surface),
                reference_text_color(c, preset.on_surface,
                                     preset.inverse_on_surface))
          << "Palette: " << name;
    }
    for (ImU32 c : preset.flow_colors) {
      EXPECT_EQ(GetTextColorForContrast(c, preset.on_surface,
                                        preset.inverse_on_surface),
                reference_text_color(c, preset.on_surface,
                                     preset.inverse_on_surface))
          << "Palette: " << name;
    }
  }
}

TEST(ColorPaletteTest,
     GetTextColorForBackgroundUpdatesOnSurfaceAndPresetMutations) {
  constexpr ImU32 kWhite = 0xFFFFFFFF;
  constexpr ImU32 kBlack = 0xFF000000;
  // Mid-gray has WCAG contrast >= 4.5 against both white and black, so
  // GetTextColorForContrast must select the primary kOnSurface color.
  constexpr ImU32 kMidGray = 0xFF767676;

  ColorPalette palette = ColorPalette::Default();
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kOnSurfaceColor);
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kInverseOnSurfaceColor);

  // Updating surface colors in light mode must refresh precomputed contrast
  // text colors immediately.
  EXPECT_TRUE(palette.SetColor(ColorPalette::Key::kOnSurface, kBlack).ok());
  EXPECT_TRUE(
      palette.SetColor(ColorPalette::Key::kInverseOnSurface, kWhite).ok());
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kBlack);
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kWhite);
  EXPECT_EQ(palette.GetTextColorForBackground(kMidGray), kBlack);

  // Flipping to dark-mode surface colors must invert contrast selection.
  EXPECT_TRUE(palette.SetColor(ColorPalette::Key::kOnSurface, kWhite).ok());
  EXPECT_TRUE(
      palette.SetColor(ColorPalette::Key::kInverseOnSurface, kBlack).ok());
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kWhite);
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kBlack);
  EXPECT_EQ(palette.GetTextColorForBackground(kMidGray), kWhite);

  // Trace and flow color mutations should succeed without corrupting cached
  // surface text colors.
  EXPECT_TRUE(palette.SetTraceColor(0, kBlack).ok());
  EXPECT_TRUE(palette.PushTraceColor(kWhite).ok());
  EXPECT_TRUE(palette.PopTraceColor().ok());
  EXPECT_TRUE(palette.SetFlowColor(0, kBlack).ok());
  EXPECT_TRUE(palette.PushFlowColor(kWhite).ok());
  EXPECT_TRUE(palette.PopFlowColor().ok());
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kWhite);
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kBlack);

  // Updating a non-surface color must increment version without perturbing
  // cached surface text contrast colors.
  const uint64_t version_before = palette.GetVersion();
  EXPECT_TRUE(
      palette.SetColor(ColorPalette::Key::kBackground, 0xFF123456).ok());
  EXPECT_EQ(palette.GetVersion(), version_before + 1);
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kWhite);
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kBlack);

  // Loading a preset must restore precomputed surface colors to the preset.
  EXPECT_TRUE(palette.FromPreset("Default").ok());
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite), kOnSurfaceColor);
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack), kInverseOnSurfaceColor);
}

TEST(ColorPaletteTest,
     GetTextColorForBackgroundUpdatesOnDraculaAndCustomPresets) {
  constexpr ImU32 kWhite = 0xFFFFFFFF;
  constexpr ImU32 kBlack = 0xFF000000;

  // Loading the dark-mode Dracula preset must update cached surface colors
  // away from the default light-mode surface initializers.
  const ColorPalette::Preset& dracula_preset = kPresetPalettes.at("Dracula");
  ColorPalette palette = ColorPalette::Default();
  EXPECT_TRUE(palette.FromPreset("Dracula").ok());
  EXPECT_NE(dracula_preset.on_surface, kOnSurfaceColor);
  EXPECT_NE(dracula_preset.inverse_on_surface, kInverseOnSurfaceColor);
  EXPECT_EQ(palette.GetTextColorForBackground(kBlack),
            dracula_preset.on_surface);
  EXPECT_EQ(palette.GetTextColorForBackground(kWhite),
            dracula_preset.inverse_on_surface);

  // Constructing ColorPalette from a custom Preset must initialize cached
  // surface colors directly from the preset.
  constexpr ImU32 kCustomLightText = 0xFFEFEFEF;
  constexpr ImU32 kCustomDarkText = 0xFF101010;
  ColorPalette::Preset dark_custom = ColorPalette::Preset::Default();
  dark_custom.on_surface = kCustomLightText;
  dark_custom.inverse_on_surface = kCustomDarkText;
  ColorPalette custom_palette(dark_custom);
  EXPECT_EQ(custom_palette.GetTextColorForBackground(kBlack), kCustomLightText);
  EXPECT_EQ(custom_palette.GetTextColorForBackground(kWhite), kCustomDarkText);

  // Copy assignment between ColorPalettes must propagate cached surface colors.
  ColorPalette copied_palette = ColorPalette::Default();
  copied_palette = custom_palette;
  EXPECT_EQ(copied_palette.GetTextColorForBackground(kBlack), kCustomLightText);
  EXPECT_EQ(copied_palette.GetTextColorForBackground(kWhite), kCustomDarkText);

  // Assigning a new Preset via operator=(const Preset&) must refresh cached
  // surface colors immediately.
  constexpr ImU32 kAltDarkText = 0xFF141414;
  constexpr ImU32 kAltLightText = 0xFFECECEC;
  ColorPalette::Preset light_custom = ColorPalette::Preset::Default();
  light_custom.on_surface = kAltDarkText;
  light_custom.inverse_on_surface = kAltLightText;
  custom_palette = light_custom;
  EXPECT_EQ(custom_palette.GetTextColorForBackground(kWhite), kAltDarkText);
  EXPECT_EQ(custom_palette.GetTextColorForBackground(kBlack), kAltLightText);
}

}  // namespace
}  // namespace traceviewer
