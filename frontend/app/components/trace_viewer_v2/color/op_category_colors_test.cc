#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_cat.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/palettes.h"

namespace traceviewer {
namespace {

using ::testing::Ge;
using ::testing::UnorderedElementsAre;

constexpr float kWcagAaMinContrast = 4.5f;

constexpr ImU32 RgbToImU32(uint8_t r, uint8_t g, uint8_t b) {
  return IM_COL32(r, g, b, 0xFF);
}

TEST(OpCategoryColorsTest, LightBaseHexValuesMatchSpecification) {
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kCompute, kLightOpCategoryColors),
      RgbToImU32(0x88, 0xB8, 0xEE));
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kCollectives, kLightOpCategoryColors),
      RgbToImU32(0xB9, 0x85, 0xEC));
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kDataMovement, kLightOpCategoryColors),
      RgbToImU32(0x96, 0xE6, 0xAE));
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kWaiting, kLightOpCategoryColors),
      RgbToImU32(0xF4, 0x83, 0x72));
  EXPECT_EQ(GetOpCategoryBaseColor(OpCategory::kOther, kLightOpCategoryColors),
            RgbToImU32(0xB0, 0xB5, 0xBA));
}

TEST(OpCategoryColorsTest, DarkBaseHexValuesMatchSpecification) {
  EXPECT_EQ(GetOpCategoryBaseColor(OpCategory::kCompute, kDarkOpCategoryColors),
            RgbToImU32(0x1D, 0x4C, 0x80));
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kCollectives, kDarkOpCategoryColors),
      RgbToImU32(0x7B, 0x4A, 0xA9));
  EXPECT_EQ(
      GetOpCategoryBaseColor(OpCategory::kDataMovement, kDarkOpCategoryColors),
      RgbToImU32(0x28, 0x72, 0x46));
  EXPECT_EQ(GetOpCategoryBaseColor(OpCategory::kWaiting, kDarkOpCategoryColors),
            RgbToImU32(0x8A, 0x25, 0x1B));
  EXPECT_EQ(GetOpCategoryBaseColor(OpCategory::kOther, kDarkOpCategoryColors),
            RgbToImU32(0x4C, 0x50, 0x56));
}

TEST(OpCategoryColorsTest, AllPresetsMeetWcagAaAcrossAllOpCategoryShades) {
  for (const auto& [name, preset] : kPresetPalettes) {
    const ColorPalette palette(preset);
    const OpCategoryColorTable& table = palette.GetOpCategoryColors();
    for (size_t cat = 0; cat < kNumOpCategories; ++cat) {
      for (size_t tone = 0; tone < kNumOpCategoryTones; ++tone) {
        const ImU32 fill = table[cat][tone];
        const ImU32 text_color = palette.GetTextColorForBackground(fill);
        EXPECT_THAT(CalculateContrastRatio(fill, text_color),
                    Ge(kWcagAaMinContrast))
            << "Preset=" << name << ", category=" << cat << ", tone=" << tone;
      }
    }
  }
}

TEST(OpCategoryColorsTest, AllLightShadesMeetWcagAaWithUniformDarkText) {
  const ColorPalette::Preset& default_preset = kPresetPalettes.at("Default");
  const ColorPalette::Preset& catapult_preset = kPresetPalettes.at("Catapult");

  for (size_t cat = 0; cat < kNumOpCategories; ++cat) {
    for (size_t tone = 0; tone < kNumOpCategoryTones; ++tone) {
      const ImU32 fill = kLightOpCategoryColors[cat][tone];
      EXPECT_THAT(CalculateContrastRatio(fill, default_preset.on_surface),
                  Ge(kWcagAaMinContrast))
          << "Default preset, category=" << cat << ", tone=" << tone;
      EXPECT_THAT(CalculateContrastRatio(fill, catapult_preset.on_surface),
                  Ge(kWcagAaMinContrast))
          << "Catapult preset, category=" << cat << ", tone=" << tone;
      EXPECT_EQ(GetTextColorForContrast(fill, default_preset.on_surface,
                                        default_preset.inverse_on_surface),
                default_preset.on_surface);
      EXPECT_EQ(GetTextColorForContrast(fill, catapult_preset.on_surface,
                                        catapult_preset.inverse_on_surface),
                catapult_preset.on_surface);
    }
  }
}

TEST(OpCategoryColorsTest, AllDarkShadesMeetWcagAaWithUniformLightText) {
  const ColorPalette::Preset& dracula_preset = kPresetPalettes.at("Dracula");
  const ColorPalette::Preset& material_preset = kPresetPalettes.at("Material");
  const ColorPalette::Preset& monokai_preset = kPresetPalettes.at("Monokai");

  for (size_t cat = 0; cat < kNumOpCategories; ++cat) {
    for (size_t tone = 0; tone < kNumOpCategoryTones; ++tone) {
      const ImU32 fill = kDarkOpCategoryColors[cat][tone];
      EXPECT_THAT(CalculateContrastRatio(fill, dracula_preset.on_surface),
                  Ge(kWcagAaMinContrast))
          << "Dracula preset, category=" << cat << ", tone=" << tone;
      // Material stores light text in `inverse_on_surface` (#F2F2F2).
      EXPECT_THAT(
          CalculateContrastRatio(fill, material_preset.inverse_on_surface),
          Ge(kWcagAaMinContrast))
          << "Material preset, category=" << cat << ", tone=" << tone;
      EXPECT_THAT(CalculateContrastRatio(fill, monokai_preset.on_surface),
                  Ge(kWcagAaMinContrast))
          << "Monokai preset, category=" << cat << ", tone=" << tone;
      EXPECT_EQ(GetTextColorForContrast(fill, dracula_preset.on_surface,
                                        dracula_preset.inverse_on_surface),
                dracula_preset.on_surface);
      EXPECT_EQ(GetTextColorForContrast(fill, material_preset.on_surface,
                                        material_preset.inverse_on_surface),
                material_preset.inverse_on_surface);
    }
  }
}

TEST(OpCategoryColorsTest, TonalHashIsDeterministicAndUsesAllThreeTones) {
  const ImU32 first = GetOpCategoryTonalColor(OpCategory::kCompute, "fusion.55",
                                              kLightOpCategoryColors);
  const ImU32 second = GetOpCategoryTonalColor(
      OpCategory::kCompute, "fusion.55", kLightOpCategoryColors);
  EXPECT_EQ(first, second);

  absl::flat_hash_set<ImU32> seen;
  for (int i = 0; i < 64; ++i) {
    seen.insert(GetOpCategoryTonalColor(
        OpCategory::kCompute, absl::StrCat("fusion.", i),
        kLightOpCategoryColors));
  }
  const OpCategoryToneTriplet& expected =
      kLightOpCategoryColors[static_cast<size_t>(OpCategory::kCompute)];
  EXPECT_THAT(seen, UnorderedElementsAre(expected[0], expected[1], expected[2]));
}

TEST(OpCategoryColorsTest, OutOfRangeCategoryFallsBackToOther) {
  const auto invalid_category = static_cast<OpCategory>(255);
  EXPECT_EQ(GetOpCategoryBaseColor(invalid_category, kLightOpCategoryColors),
            GetOpCategoryBaseColor(OpCategory::kOther, kLightOpCategoryColors));
  EXPECT_EQ(
      GetOpCategoryTonalColor(invalid_category, "op.1", kDarkOpCategoryColors),
      GetOpCategoryTonalColor(OpCategory::kOther, "op.1",
                              kDarkOpCategoryColors));
}

TEST(OpCategoryColorsTest, PresetAndCustomPalettesSelectMatchingThemeTable) {
  ColorPalette palette = ColorPalette::Default();
  EXPECT_FALSE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kLightOpCategoryColors);

  EXPECT_OK(palette.FromPreset("Catapult"));
  EXPECT_FALSE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kLightOpCategoryColors);

  EXPECT_OK(palette.FromPreset("Dracula"));
  EXPECT_TRUE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kDarkOpCategoryColors);

  EXPECT_OK(palette.FromPreset("Material"));
  EXPECT_TRUE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kDarkOpCategoryColors);

  EXPECT_OK(palette.FromPreset("Solarized Light"));
  EXPECT_FALSE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kDarkOpCategoryColors);

  EXPECT_OK(palette.FromPreset("Solarized Dark"));
  EXPECT_TRUE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kLightOpCategoryColors);

  // Custom preset without explicit `op_category_colors` adapts to background
  // polarity automatically.
  ColorPalette::Preset custom = ColorPalette::Preset::Default();
  custom.background = RgbToImU32(0x18, 0x1A, 0x20);
  ColorPalette custom_palette(custom);
  EXPECT_TRUE(custom_palette.IsDarkBackground());
  EXPECT_EQ(custom_palette.GetOpCategoryColors(), kDarkOpCategoryColors);

  EXPECT_OK(custom_palette.SetColor(ColorPalette::Key::kBackground,
                                    RgbToImU32(0xF8, 0xF9, 0xFA)));
  EXPECT_FALSE(custom_palette.IsDarkBackground());
  EXPECT_EQ(custom_palette.GetOpCategoryColors(), kLightOpCategoryColors);
}

TEST(OpCategoryColorsTest,
     SetBackgroundColorAdaptsPresetUnlessCustomCategoryTableOverrides) {
  ColorPalette palette = ColorPalette::Default();
  const uint64_t initial_trace_version = palette.GetTraceVersion();
  const uint64_t initial_op_category_version = palette.GetOpCategoryVersion();

  ASSERT_OK(palette.SetColor(ColorPalette::Key::kBackground,
                             RgbToImU32(0x18, 0x1A, 0x20)));
  EXPECT_TRUE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kDarkOpCategoryColors);
  EXPECT_EQ(palette.GetTraceVersion(), initial_trace_version);
  EXPECT_GT(palette.GetOpCategoryVersion(), initial_op_category_version);

  const uint64_t dark_op_category_version = palette.GetOpCategoryVersion();
  ASSERT_OK(palette.SetColor(ColorPalette::Key::kBackground,
                             RgbToImU32(0xFF, 0xFF, 0xFF)));
  EXPECT_FALSE(palette.IsDarkBackground());
  EXPECT_EQ(palette.GetOpCategoryColors(), kLightOpCategoryColors);
  EXPECT_EQ(palette.GetTraceVersion(), initial_trace_version);
  EXPECT_GT(palette.GetOpCategoryVersion(), dark_op_category_version);

  // A preset with a genuinely custom category table keeps its explicit table
  // even when background polarity changes.
  ColorPalette::Preset explicit_preset = ColorPalette::Preset::Default();
  OpCategoryColorTable bespoke = kLightOpCategoryColors;
  bespoke[0][1] = RgbToImU32(0x12, 0x34, 0x56);
  explicit_preset.op_category_colors = bespoke;
  ColorPalette explicit_palette(explicit_preset);
  const uint64_t explicit_trace_version = explicit_palette.GetTraceVersion();
  const uint64_t explicit_op_category_version =
      explicit_palette.GetOpCategoryVersion();
  ASSERT_OK(explicit_palette.SetColor(ColorPalette::Key::kBackground,
                                      RgbToImU32(0x18, 0x1A, 0x20)));
  EXPECT_TRUE(explicit_palette.IsDarkBackground());
  EXPECT_EQ(explicit_palette.GetOpCategoryColors(), bespoke);
  EXPECT_EQ(explicit_palette.GetTraceVersion(), explicit_trace_version);
  EXPECT_EQ(explicit_palette.GetOpCategoryVersion(),
            explicit_op_category_version);

  // Explicitly setting `kLightOpCategoryColors` on a light preset still pins
  // it across dark background changes.
  ColorPalette::Preset pinned_light = ColorPalette::Preset::Default();
  pinned_light.op_category_colors = kLightOpCategoryColors;
  ColorPalette pinned_palette(pinned_light);
  const uint64_t pinned_trace_version = pinned_palette.GetTraceVersion();
  const uint64_t pinned_op_category_version =
      pinned_palette.GetOpCategoryVersion();
  ASSERT_OK(pinned_palette.SetColor(ColorPalette::Key::kBackground,
                                    RgbToImU32(0x18, 0x1A, 0x20)));
  EXPECT_TRUE(pinned_palette.IsDarkBackground());
  EXPECT_EQ(pinned_palette.GetOpCategoryColors(), kLightOpCategoryColors);
  EXPECT_EQ(pinned_palette.GetTraceVersion(), pinned_trace_version);
  EXPECT_EQ(pinned_palette.GetOpCategoryVersion(), pinned_op_category_version);
}

TEST(OpCategoryColorsTest, EdgeDarkenFactorMatchesThemeAndPreservesAlpha) {
  ColorPalette palette = ColorPalette::Default();
  EXPECT_FLOAT_EQ(palette.GetOpCategoryEdgeDarkenFactor(),
                  kLightOpCategoryEdgeDarkenFactor);
  EXPECT_OK(palette.FromPreset("Dracula"));
  EXPECT_FLOAT_EQ(palette.GetOpCategoryEdgeDarkenFactor(),
                  kDarkOpCategoryEdgeDarkenFactor);

  // Opposite-polarity presets derive the factor from `op_category_colors_`,
  // not from `is_dark_background_`.
  ASSERT_OK(palette.FromPreset("Solarized Light"));
  EXPECT_FALSE(palette.IsDarkBackground());
  EXPECT_FLOAT_EQ(palette.GetOpCategoryEdgeDarkenFactor(),
                  kDarkOpCategoryEdgeDarkenFactor);

  ASSERT_OK(palette.FromPreset("Solarized Dark"));
  EXPECT_TRUE(palette.IsDarkBackground());
  EXPECT_FLOAT_EQ(palette.GetOpCategoryEdgeDarkenFactor(),
                  kLightOpCategoryEdgeDarkenFactor);

  // Non-pinned presets update the factor when background flips polarity.
  ColorPalette adaptive = ColorPalette::Default();
  ASSERT_OK(adaptive.SetColor(ColorPalette::Key::kBackground,
                              RgbToImU32(0x18, 0x1A, 0x20)));
  EXPECT_FLOAT_EQ(adaptive.GetOpCategoryEdgeDarkenFactor(),
                  kDarkOpCategoryEdgeDarkenFactor);

  // Pinned explicit `op_category_colors` presets keep their factor when
  // `SetColor(Key::kBackground, ...)` flips background polarity.
  ColorPalette::Preset pinned_light = ColorPalette::Preset::Default();
  pinned_light.op_category_colors = kLightOpCategoryColors;
  ColorPalette pinned_light_palette(pinned_light);
  ASSERT_OK(pinned_light_palette.SetColor(ColorPalette::Key::kBackground,
                                          RgbToImU32(0x18, 0x1A, 0x20)));
  EXPECT_TRUE(pinned_light_palette.IsDarkBackground());
  EXPECT_FLOAT_EQ(pinned_light_palette.GetOpCategoryEdgeDarkenFactor(),
                  kLightOpCategoryEdgeDarkenFactor);

  // Custom dark table falls back to majority base-tone polarity.
  ColorPalette::Preset custom_dark = ColorPalette::Preset::Default();
  OpCategoryColorTable bespoke_dark = kDarkOpCategoryColors;
  bespoke_dark[0][1] = RgbToImU32(0x10, 0x20, 0x30);
  custom_dark.op_category_colors = bespoke_dark;
  ColorPalette custom_dark_palette(custom_dark);
  EXPECT_FALSE(custom_dark_palette.IsDarkBackground());
  EXPECT_FLOAT_EQ(custom_dark_palette.GetOpCategoryEdgeDarkenFactor(),
                  kDarkOpCategoryEdgeDarkenFactor);

  const ImU32 input = IM_COL32(100, 200, 50, 128);
  EXPECT_EQ(DarkenColorRgb(input, 0.5f), IM_COL32(50, 100, 25, 128));
  EXPECT_EQ(DarkenColorRgb(input, 0.0f), IM_COL32(0, 0, 0, 128));
  EXPECT_EQ(DarkenColorRgb(input, 1.5f), input);
}

}  // namespace
}  // namespace traceviewer
