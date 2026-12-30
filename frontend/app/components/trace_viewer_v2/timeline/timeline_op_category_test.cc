#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_test_fixture.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

using ::testing::FloatEq;

// Builds a two-track interned timeline with an `XLA Ops` track and a
// non-`XLA Ops` track sharing event names across repeated steps.
FlameChartTimelineData MakeInternedXlaAndHostData() {
  FlameChartTimelineData data;
  data.interned_string_pool = {
      "",
      "fusion.1",
      "dot.12",
      "copy.16",
      "async-done.2",
      "unknown_op",
  };
  data.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
      Group{
          .name = "Framework Ops",
          .start_level = 1,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
  };
  // Level 0 (XLA Ops): events 0..5 (including two repeated `fusion.1` slices).
  // Level 1 (Framework Ops): events 6..7.
  data.level_offsets = {0, 6, 8};
  data.entry_start_times = {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 0.0, 10.0};
  data.entry_total_times = {10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0};
  data.entry_name_indices = {1, 2, 3, 4, 5, 1, 1, 2};
  data.entry_levels = {0, 0, 0, 0, 0, 0, 1, 1};
  return data;
}

TEST(TimelineOpCategoryTest, DisabledByDefaultAndUsesZeroExtraColorTableBytes) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.SetTimelineData(MakeInternedXlaAndHostData());

  EXPECT_FALSE(timeline.op_category_coloring_enabled());
  EXPECT_FALSE(timeline.IsOpCategoryColoringActive());
  EXPECT_EQ(timeline.xla_ops_entry_colors_size_for_test(), 0);

  const Group& xla_group = timeline.timeline_data().groups[0];
  const ImU32 expected_hash =
      GetColorForId("fusion.1", palette.GetTraceColors());
  EXPECT_EQ(timeline.event_color_for_test(&xla_group, 0), expected_hash);
}

TEST(TimelineOpCategoryTest,
     EnabledWithoutMappingSmoothlyFallsBackToNameHashColors) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.SetTimelineData(MakeInternedXlaAndHostData());
  timeline.SetOpCategoryColoringEnabled(true);

  EXPECT_TRUE(timeline.op_category_coloring_enabled());
  EXPECT_FALSE(timeline.IsOpCategoryColoringActive());
  EXPECT_EQ(timeline.xla_ops_entry_colors_size_for_test(), 0);

  const Group& xla_group = timeline.timeline_data().groups[0];
  EXPECT_EQ(timeline.event_color_for_test(&xla_group, 0),
            GetColorForId("fusion.1", palette.GetTraceColors()));
}

TEST(TimelineOpCategoryTest,
     ColorsOnlyXlaOpsTracksWithInternedThreeTonePalette) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.SetTimelineData(MakeInternedXlaAndHostData());
  timeline.SetOpNameCategories({
      {"fusion.1", OpCategory::kCollectives},
      {"dot.12", OpCategory::kCompute},
      {"copy.16", OpCategory::kDataMovement},
      {"async-done.2", OpCategory::kWaiting},
  });
  timeline.SetOpCategoryColoringEnabled(true);

  EXPECT_TRUE(timeline.IsOpCategoryColoringActive());
  // One color slot per interned string (6), not per event (8).
  EXPECT_EQ(timeline.xla_ops_entry_colors_size_for_test(), 6);

  const Group& xla_group = timeline.timeline_data().groups[0];
  const Group& host_group = timeline.timeline_data().groups[1];

  EXPECT_EQ(
      timeline.event_color_for_test(&xla_group, 0),
      palette.GetOpCategoryColor(OpCategory::kCollectives, "fusion.1"));
  EXPECT_EQ(timeline.event_color_for_test(&xla_group, 1),
            palette.GetOpCategoryColor(OpCategory::kCompute, "dot.12"));
  EXPECT_EQ(
      timeline.event_color_for_test(&xla_group, 2),
      palette.GetOpCategoryColor(OpCategory::kDataMovement, "copy.16"));
  EXPECT_EQ(
      timeline.event_color_for_test(&xla_group, 3),
      palette.GetOpCategoryColor(OpCategory::kWaiting, "async-done.2"));
  // Unmapped ops on `XLA Ops` tracks take the neutral `kOther` tonal color.
  EXPECT_EQ(
      timeline.event_color_for_test(&xla_group, 4),
      palette.GetOpCategoryColor(OpCategory::kOther, "unknown_op"));
  // Identical op names across steps share the exact same tonal shade.
  EXPECT_EQ(timeline.event_color_for_test(&xla_group, 0),
            timeline.event_color_for_test(&xla_group, 5));

  // Non-`XLA Ops` tracks keep name-hash colors even for identically named ops.
  EXPECT_EQ(timeline.event_color_for_test(&host_group, 6),
            GetColorForId("fusion.1", palette.GetTraceColors()));
  EXPECT_EQ(timeline.event_color_for_test(&host_group, 7),
            GetColorForId("dot.12", palette.GetTraceColors()));
}

TEST(TimelineOpCategoryTest, LiveUpdatesAcrossPaletteSwitchAndDatasetReset) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.SetTimelineData(MakeInternedXlaAndHostData());
  timeline.SetOpNameCategories({
      {"fusion.1", OpCategory::kCollectives},
      {"dot.12", OpCategory::kCompute},
  });
  timeline.SetOpCategoryColoringEnabled(true);

  const Group& xla_group = timeline.timeline_data().groups[0];
  const ImU32 light_collective = timeline.event_color_for_test(&xla_group, 0);
  EXPECT_EQ(light_collective,
            GetOpCategoryTonalColor(OpCategory::kCollectives, "fusion.1",
                                    kLightOpCategoryColors));

  // Switching to a dark preset updates `XLA Ops` colors to the dark table.
  ASSERT_OK(palette.FromPreset("Dracula"));
  const ImU32 dark_collective = timeline.event_color_for_test(&xla_group, 0);
  EXPECT_EQ(dark_collective,
            GetOpCategoryTonalColor(OpCategory::kCollectives, "fusion.1",
                                    kDarkOpCategoryColors));
  EXPECT_NE(light_collective, dark_collective);

  // Resetting the dataset clears stale op-name mappings while preserving the
  // enabled flag so a new trace falls back cleanly until its mapping loads.
  timeline.ResetForNewDataset();
  EXPECT_TRUE(timeline.op_category_coloring_enabled());
  EXPECT_FALSE(timeline.IsOpCategoryColoringActive());
  EXPECT_EQ(timeline.xla_ops_entry_colors_size_for_test(), 0);
}

TEST(TimelineOpCategoryTest, RecolorsXlaOpsMipPyramidWithoutAffectingHostMip) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "all-reduce.1"};
  data.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
      Group{
          .name = "Framework Ops",
          .start_level = 1,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
  };
  constexpr int kEventsPerLevel = 2500;
  data.level_offsets = {0, kEventsPerLevel, 2 * kEventsPerLevel};
  data.Reserve(2 * kEventsPerLevel);
  for (int lvl = 0; lvl < 2; ++lvl) {
    for (int i = 0; i < kEventsPerLevel; ++i) {
      data.entry_start_times.push_back(static_cast<double>(i * 10));
      data.entry_total_times.push_back(8.0);
      data.entry_name_indices.push_back(1);
      data.entry_levels.push_back(lvl);
    }
  }
  timeline.SetTimelineData(std::move(data));
  timeline.SetOpNameCategories({{"all-reduce.1", OpCategory::kCollectives}});
  timeline.SetOpCategoryColoringEnabled(true);

  const auto& pyramids = timeline.mutable_level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2);
  ASSERT_TRUE(pyramids[0].has_pyramid);
  ASSERT_TRUE(pyramids[1].has_pyramid);
  ASSERT_FALSE(pyramids[0].levels[0].tiles.empty());
  ASSERT_FALSE(pyramids[1].levels[0].tiles.empty());

  const ImU32 expected_xla =
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1");
  const ImU32 expected_host =
      GetColorForId("all-reduce.1", palette.GetTraceColors());
  EXPECT_EQ(pyramids[0].levels[0].tiles[0].blended_color, expected_xla);
  EXPECT_EQ(pyramids[1].levels[0].tiles[0].blended_color, expected_host);

  // Toggling off reverts XLA Ops MIP tiles to name-hash colors; switching to a
  // dark preset and re-enabling updates them to the Dark category palette.
  timeline.SetOpCategoryColoringEnabled(false);
  EXPECT_EQ(pyramids[0].levels[0].tiles[0].blended_color, expected_host);

  ASSERT_OK(palette.FromPreset("Dracula"));
  timeline.SetOpCategoryColoringEnabled(true);
  EXPECT_EQ(
      pyramids[0].levels[0].tiles[0].blended_color,
      GetOpCategoryTonalColor(OpCategory::kCollectives, "all-reduce.1",
                              kDarkOpCategoryColors));
}

TEST(TimelineOpCategoryTest,
     OneArgGetEventColorMatchesTwoArgAndLiveUpdatesWhileEnabled) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  int redraws = 0;
  timeline.set_redraw_callback([&redraws]() { ++redraws; });
  timeline.SetTimelineData(MakeInternedXlaAndHostData());
  redraws = 0;

  // Toggling enabled before categories arrive is a no-op with zero redraws.
  timeline.SetOpCategoryColoringEnabled(true);
  EXPECT_EQ(redraws, 0);
  EXPECT_FALSE(timeline.IsOpCategoryColoringActive());

  // Supplying categories while already enabled applies them live and redraws.
  timeline.SetOpNameCategories({
      {"fusion.1", OpCategory::kCollectives},
      {"dot.12", OpCategory::kCompute},
  });
  EXPECT_EQ(redraws, 1);
  EXPECT_TRUE(timeline.IsOpCategoryColoringActive());

  const Group& xla_group = timeline.timeline_data().groups[0];
  const Group& host_group = timeline.timeline_data().groups[1];
  EXPECT_EQ(timeline.get_event_color_for_test(0),
            timeline.event_color_for_test(&xla_group, 0));
  EXPECT_EQ(timeline.get_event_color_for_test(0),
            palette.GetOpCategoryColor(OpCategory::kCollectives, "fusion.1"));
  EXPECT_EQ(timeline.get_event_color_for_test(6),
            timeline.event_color_for_test(&host_group, 6));
  EXPECT_EQ(timeline.get_event_color_for_test(6),
            GetColorForId("fusion.1", palette.GetTraceColors()));

  // Clearing categories while enabled falls back and releases the color table.
  timeline.SetOpNameCategories({});
  EXPECT_EQ(redraws, 2);
  EXPECT_FALSE(timeline.IsOpCategoryColoringActive());
  EXPECT_EQ(timeline.xla_ops_entry_colors_size_for_test(), 0);
  EXPECT_EQ(timeline.get_event_color_for_test(0),
            GetColorForId("fusion.1", palette.GetTraceColors()));
}

TEST(TimelineOpCategoryTest,
     PackedCompactNameMipFastPathUsesXlaOpsCategoryLut) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "all-reduce.1"};
  data.all_levels_start_sorted = true;
  Group xla_group{
      .name = std::string(kXlaOps),
      .start_level = 0,
      .nesting_level = kThreadNestingLevel,
      .expanded = true,
      .level_count = 1,
      .local_name_ids = {1u},
      .name_offset = 0,
  };
  constexpr int kEventsPerLevel = 2500;
  Group host_group{
      .name = "Framework Ops",
      .start_level = 1,
      .nesting_level = kThreadNestingLevel,
      .expanded = true,
      .level_count = 1,
      .local_name_ids = {1u},
      .name_offset = static_cast<size_t>(kEventsPerLevel),
  };
  data.groups = {xla_group, host_group};
  data.level_offsets = {0, kEventsPerLevel, 2 * kEventsPerLevel};
  data.ReservePacked(2 * kEventsPerLevel);
  for (int lvl = 0; lvl < 2; ++lvl) {
    for (int i = 0; i < kEventsPerLevel; ++i) {
      data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 10'000'000ULL);
      data.packed_total_ps_.PushBack(8'000'000ULL);
      data.compact_name_u16_.push_back(0u);
    }
  }
  timeline.SetTimelineData(std::move(data));
  timeline.SetOpNameCategories({{"all-reduce.1", OpCategory::kCollectives}});
  timeline.SetOpCategoryColoringEnabled(true);

  const auto& pyramids = timeline.mutable_level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 2u);
  ASSERT_TRUE(pyramids[0].has_pyramid);
  ASSERT_TRUE(pyramids[1].has_pyramid);
  ASSERT_FALSE(pyramids[0].levels[0].tiles.empty());
  ASSERT_FALSE(pyramids[1].levels[0].tiles.empty());
  EXPECT_EQ(
      pyramids[0].levels[0].tiles[0].blended_color,
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1"));
  EXPECT_EQ(pyramids[1].levels[0].tiles[0].blended_color,
            GetColorForId("all-reduce.1", palette.GetTraceColors()));
}

TEST(TimelineOpCategoryTest,
     SavedFullOverviewRecolorsBorrowedXlaOpsMipsOnEmptyFilteredRefetch) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_max_uncompacted_overview_entries_for_test(100000);
  timeline.set_max_uncompacted_overview_bytes_for_test(64u * 1024u * 1024u);

  FlameChartTimelineData overview;
  overview.interned_string_pool = {"", "all-reduce.1"};
  overview.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 10,
      },
  };
  constexpr int kEvents = 2500;
  overview.level_offsets = {0, kEvents};
  overview.Reserve(kEvents);
  for (int i = 0; i < kEvents; ++i) {
    overview.entry_start_times.push_back(static_cast<double>(i * 10));
    overview.entry_total_times.push_back(8.0);
    overview.entry_name_indices.push_back(1);
    overview.entry_levels.push_back(0);
  }
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_data_time_range({0.0, 25000.0});
  timeline.SetVisibleRange({0.0, 25000.0}, /*animate=*/false);
  timeline.SetTimelineData(std::move(overview));
  timeline.MarkCurrentDataAsFullOverview();
  timeline.SetLoadedActiveTracks({{2, 20}});
  timeline.PrepareForFilteredRefetch();
  timeline.SetVisibleRange({0.0, 5000.0}, /*animate=*/false);

  // Filtered refetch returns 0 active events while borrowing the overview MIP.
  FlameChartTimelineData empty_refetch;
  empty_refetch.interned_string_pool = {""};
  empty_refetch.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 10,
      },
  };
  empty_refetch.level_offsets = {0, 0};
  timeline.SetTimelineData(std::move(empty_refetch));
  ASSERT_TRUE(timeline.HasSavedFullOverview());
  ASSERT_EQ(timeline.timeline_data().total_events(), 0u);
  ASSERT_EQ(timeline.mutable_level_mip_pyramids_for_test().size(), 1u);
  ASSERT_TRUE(timeline.mutable_level_mip_pyramids_for_test()[0].has_pyramid);

  timeline.SetOpNameCategories({{"all-reduce.1", OpCategory::kCollectives}});
  timeline.SetOpCategoryColoringEnabled(true);

  const auto& pyramids = timeline.mutable_level_mip_pyramids_for_test();
  ASSERT_FALSE(pyramids[0].levels[0].tiles.empty());
  EXPECT_EQ(
      pyramids[0].levels[0].tiles[0].blended_color,
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1"));

  // Restoring the saved full overview keeps the updated category colors.
  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_EQ(
      timeline.mutable_level_mip_pyramids_for_test()[0]
          .levels[0]
          .tiles[0]
          .blended_color,
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1"));
}

TEST(TimelineOpCategoryTest,
     BackgroundPolarityFlipWhileDisabledDoesNotStaleEntryColorsCache) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.SetTimelineData(MakeInternedXlaAndHostData());
  ASSERT_FALSE(timeline.is_entry_colors_cache_stale_for_test());

  const uint64_t trace_version_before = palette.GetTraceVersion();
  const uint64_t op_category_version_before = palette.GetOpCategoryVersion();
  ASSERT_OK(palette.SetColor(ColorPalette::Key::kBackground,
                             IM_COL32(0x18, 0x1A, 0x20, 0xFF)));

  EXPECT_EQ(palette.GetTraceVersion(), trace_version_before);
  EXPECT_GT(palette.GetOpCategoryVersion(), op_category_version_before);
  EXPECT_FALSE(timeline.is_entry_colors_cache_stale_for_test());
}

TEST(TimelineOpCategoryTest,
     XlaOpsOnlyRecolorPreservesHostCompactedBlendedColorsAndZoomMipCache) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  FlameChartTimelineData data;
  data.interned_string_pool = {"", "all-reduce.1"};
  data.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
      Group{
          .name = "Framework Ops",
          .start_level = 1,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
      Group{
          .name = "Host Ops",
          .start_level = 2,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
  };
  constexpr int kEventsPerLevel = 2500;
  data.level_offsets = {0, kEventsPerLevel, 2 * kEventsPerLevel,
                        3 * kEventsPerLevel};
  data.Reserve(3 * kEventsPerLevel);
  for (int lvl = 0; lvl < 3; ++lvl) {
    for (int i = 0; i < kEventsPerLevel; ++i) {
      data.entry_start_times.push_back(static_cast<double>(i * 10));
      data.entry_total_times.push_back(8.0);
      data.entry_name_indices.push_back(1);
      data.entry_levels.push_back(lvl);
    }
  }
  timeline.SetTimelineData(std::move(data));

  auto& pyramids = timeline.mutable_level_mip_pyramids_for_test();
  ASSERT_EQ(pyramids.size(), 3u);
  ASSERT_TRUE(pyramids[0].has_pyramid);
  ASSERT_TRUE(pyramids[1].has_pyramid);
  ASSERT_TRUE(pyramids[2].has_pyramid);

  // Populate zoom-MIP cache entries for XLA Ops (lvl 0) and uncompacted Host
  // Ops (lvl 2).
  ASSERT_TRUE(timeline.build_zoom_mip_chunk_for_test(0, /*zoom_tier=*/0,
                                                     /*chunk_idx=*/0));
  ASSERT_TRUE(timeline.build_zoom_mip_chunk_for_test(2, /*zoom_tier=*/0,
                                                     /*chunk_idx=*/0));
  const size_t bytes_with_both = timeline.zoom_mip_cache_bytes_for_test();
  ASSERT_GT(bytes_with_both, 0u);

  // Simulate a compacted host level with a multi-event blended tile color.
  constexpr ImU32 kSentinelHostBlended = IM_COL32(0x12, 0x34, 0x56, 0xFF);
  pyramids[1].raw_events_compacted = true;
  pyramids[1].levels[0].tiles[0].blended_color = kSentinelHostBlended;
  const ImU32 host_accent_before = timeline.get_group_accent_color_for_test(1);

  timeline.SetOpNameCategories({{"all-reduce.1", OpCategory::kCollectives}});
  timeline.SetOpCategoryColoringEnabled(true);

  const ImU32 expected_xla_light =
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1");
  EXPECT_EQ(pyramids[0].levels[0].tiles[0].blended_color, expected_xla_light);
  EXPECT_EQ(timeline.get_group_accent_color_for_test(0), expected_xla_light);
  // Host compacted blended color, accent, and zoom-MIP chunk stay untouched.
  EXPECT_EQ(pyramids[1].levels[0].tiles[0].blended_color, kSentinelHostBlended);
  EXPECT_EQ(timeline.get_group_accent_color_for_test(1), host_accent_before);
  EXPECT_GT(timeline.zoom_mip_cache_bytes_for_test(), 0u);
  EXPECT_LT(timeline.zoom_mip_cache_bytes_for_test(), bytes_with_both);
  const size_t hits_before = timeline.zoom_mip_cache_hits_for_test();
  ASSERT_TRUE(timeline.build_zoom_mip_chunk_for_test(2, /*zoom_tier=*/0,
                                                     /*chunk_idx=*/0));
  EXPECT_EQ(timeline.zoom_mip_cache_hits_for_test(), hits_before + 1);

  // Flipping background polarity while active marks cache stale and recolors
  // only XLA Ops without touching the host compacted tile.
  ASSERT_OK(palette.SetColor(ColorPalette::Key::kBackground,
                             IM_COL32(0x18, 0x1A, 0x20, 0xFF)));
  EXPECT_TRUE(timeline.is_entry_colors_cache_stale_for_test());
  timeline.refresh_mip_and_entry_colors_on_palette_change_for_test();
  EXPECT_FALSE(timeline.is_entry_colors_cache_stale_for_test());
  EXPECT_EQ(pyramids[0].levels[0].tiles[0].blended_color,
            GetOpCategoryTonalColor(OpCategory::kCollectives, "all-reduce.1",
                                    kDarkOpCategoryColors));
  EXPECT_EQ(pyramids[1].levels[0].tiles[0].blended_color, kSentinelHostBlended);

  // Changing the trace palette falls back to full recoloring for all tracks.
  ASSERT_OK(palette.FromPreset("Dracula"));
  timeline.SetOpCategoryColoringEnabled(false);
  EXPECT_NE(pyramids[1].levels[0].tiles[0].blended_color, kSentinelHostBlended);
}

TEST(TimelineOpCategoryTest,
     SavedFullOverviewXlaOpsRecolorPreservesHostCompactedBlendedAndUpdatesBorrowedAccent) {
  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);
  timeline.set_max_uncompacted_overview_entries_for_test(100000);
  timeline.set_max_uncompacted_overview_bytes_for_test(64u * 1024u * 1024u);

  FlameChartTimelineData overview;
  overview.interned_string_pool = {"", "all-reduce.1"};
  overview.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 10,
      },
      Group{
          .name = "Framework Ops",
          .start_level = 1,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 11,
      },
  };
  constexpr int kEvents = 2500;
  overview.level_offsets = {0, kEvents, 2 * kEvents};
  overview.Reserve(2 * kEvents);
  for (int lvl = 0; lvl < 2; ++lvl) {
    for (int i = 0; i < kEvents; ++i) {
      overview.entry_start_times.push_back(static_cast<double>(i * 10));
      overview.entry_total_times.push_back(8.0);
      overview.entry_name_indices.push_back(1);
      overview.entry_levels.push_back(lvl);
    }
  }
  timeline.set_incremental_fetch_enabled(true);
  timeline.set_data_time_range({0.0, 25000.0});
  timeline.SetVisibleRange({0.0, 25000.0}, /*animate=*/false);
  timeline.SetTimelineData(std::move(overview));

  // Mark host overview level compacted with a custom blended sentinel color.
  constexpr ImU32 kSentinelHostBlended = IM_COL32(0x22, 0x44, 0x66, 0xFF);
  auto& live_pyramids = timeline.mutable_level_mip_pyramids_for_test();
  ASSERT_EQ(live_pyramids.size(), 2u);
  live_pyramids[1].raw_events_compacted = true;
  live_pyramids[1].levels[0].tiles[0].blended_color = kSentinelHostBlended;

  timeline.MarkCurrentDataAsFullOverview();
  timeline.SetLoadedActiveTracks({{2, 20}});
  timeline.PrepareForFilteredRefetch();
  timeline.SetVisibleRange({0.0, 5000.0}, /*animate=*/false);

  FlameChartTimelineData empty_refetch;
  empty_refetch.interned_string_pool = {""};
  empty_refetch.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 10,
      },
      Group{
          .name = "Framework Ops",
          .start_level = 1,
          .nesting_level = kThreadNestingLevel,
          .expanded = false,
          .level_count = 1,
          .pid = 1,
          .tid = 11,
      },
  };
  empty_refetch.level_offsets = {0, 0, 0};
  timeline.SetTimelineData(std::move(empty_refetch));
  ASSERT_TRUE(timeline.HasSavedFullOverview());
  const ImU32 borrowed_host_accent_before =
      timeline.get_group_accent_color_for_test(1);

  timeline.SetOpNameCategories({{"all-reduce.1", OpCategory::kCollectives}});
  timeline.SetOpCategoryColoringEnabled(true);

  const ImU32 expected_xla =
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1");
  // Empty borrowed XLA Ops group refreshes both its accent and borrowed MIP.
  EXPECT_EQ(timeline.get_group_accent_color_for_test(0), expected_xla);
  EXPECT_EQ(timeline.mutable_level_mip_pyramids_for_test()[0]
                .levels[0]
                .tiles[0]
                .blended_color,
            expected_xla);
  // Host borrowed accent and compacted overview tile color stay untouched.
  EXPECT_EQ(timeline.get_group_accent_color_for_test(1),
            borrowed_host_accent_before);
  EXPECT_EQ(timeline.mutable_level_mip_pyramids_for_test()[1]
                .levels[0]
                .tiles[0]
                .blended_color,
            kSentinelHostBlended);

  ASSERT_TRUE(timeline.RestoreSavedFullOverview());
  EXPECT_EQ(timeline.mutable_level_mip_pyramids_for_test()[0]
                .levels[0]
                .tiles[0]
                .blended_color,
            expected_xla);
  EXPECT_EQ(timeline.mutable_level_mip_pyramids_for_test()[1]
                .levels[0]
                .tiles[0]
                .blended_color,
            kSentinelHostBlended);
}

using TimelineOpCategoryMockImGuiTest = testing::MockTimelineImGuiFixture;
using TimelineOpCategoryRealImGuiTest = testing::RealTimelineImGuiFixture;

TEST_F(TimelineOpCategoryMockImGuiTest,
       DrawEventDraws1pxRightEdgeHairlineOnlyWhenWideAndActiveOnXlaOps) {
  ImGuiIO& io = ImGui::GetIO();
  io.DisplaySize = ImVec2(1280.0f, 720.0f);

  timeline_.SetTimelineData(MakeInternedXlaAndHostData());
  timeline_.SetOpNameCategories({{"fusion.1", OpCategory::kCollectives}});

  const EventRect wide_rect{
      .left = 100.0f, .top = 10.0f, .right = 120.0f, .bottom = 28.0f};
  const EventRect narrow_rect{
      .left = 100.0f, .top = 10.0f, .right = 103.5f, .bottom = 28.0f};
  ImDrawList draw_list(ImGui::GetDrawListSharedData());

  auto draw_and_count_verts = [&](int group_idx, int event_idx,
                                  const EventRect& rect) -> int {
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(1280.0f, 720.0f));
    ImGui::Begin("test", /*p_open=*/nullptr, ImGuiWindowFlags_NoDecoration);
    draw_list._ResetForNewFrame();
    draw_list.PushClipRectFullScreen();
    draw_list.PushTexture(ImGui::GetIO().Fonts->TexRef);
    timeline_.CallDrawEvent(group_idx, event_idx, rect, &draw_list);
    ImGui::End();
    ImGui::Render();
    return draw_list.VtxBuffer.Size;
  };

  // Disabled: no right-edge hairline quad (only 1 quad = 4 vertices).
  EXPECT_EQ(draw_and_count_verts(/*group_idx=*/0, /*event_idx=*/0, wide_rect),
            4);

  timeline_.SetOpCategoryColoringEnabled(true);

  // Active on XLA Ops with width >= 4px: non-overlapping fill quad + 1px
  // hairline quad (8 vertices total).
  ASSERT_EQ(draw_and_count_verts(/*group_idx=*/0, /*event_idx=*/0, wide_rect),
            8);
  const ImU32 fill_color = color_palette_.GetOpCategoryColor(
      OpCategory::kCollectives, "fusion.1");
  const ImU32 expected_edge =
      DarkenColorRgb(fill_color, kLightOpCategoryEdgeDarkenFactor);
  EXPECT_FLOAT_EQ(draw_list.VtxBuffer[0].pos.x, wide_rect.left);
  EXPECT_FLOAT_EQ(draw_list.VtxBuffer[1].pos.x, wide_rect.right - 1.0f);
  EXPECT_EQ(draw_list.VtxBuffer[4].col, expected_edge);
  EXPECT_FLOAT_EQ(draw_list.VtxBuffer[4].pos.x, wide_rect.right - 1.0f);
  EXPECT_FLOAT_EQ(draw_list.VtxBuffer[5].pos.x, wide_rect.right);

  // Right-clipped XLA Ops slice: no hairline at viewport boundary (4 verts).
  const EventRect right_clipped_rect{
      .left = 100.0f,
      .top = 10.0f,
      .right = 120.0f,
      .bottom = 28.0f,
      .right_clipped = true,
  };
  EXPECT_EQ(draw_and_count_verts(/*group_idx=*/0, /*event_idx=*/0,
                                 right_clipped_rect),
            4);

  // Hovered XLA Ops slice uses rounded corners: suppress square hairline so
  // sharp corners do not protrude outside `kHoverCornerRounding`.
  io.AddMousePosEvent(110.0f, 18.0f);
  const int hovered_verts =
      draw_and_count_verts(/*group_idx=*/0, /*event_idx=*/0, wide_rect);
  EXPECT_GT(hovered_verts, 8);
  for (int i = 0; i < hovered_verts; ++i) {
    EXPECT_NE(draw_list.VtxBuffer[i].col, expected_edge);
  }
  io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);

  // Active on XLA Ops with width < 4px: no hairline (4 vertices).
  EXPECT_EQ(
      draw_and_count_verts(/*group_idx=*/0, /*event_idx=*/0, narrow_rect), 4);

  // Active on non-XLA Ops track: no hairline even when wide (4 vertices).
  EXPECT_EQ(draw_and_count_verts(/*group_idx=*/1, /*event_idx=*/6, wide_rect),
            4);
}

TEST(TimelineOpCategoryTest, CalculateEventRectFlagsRightClippedSlices) {
  ColorPalette palette = ColorPalette::Default();
  testing::MockTimeline timeline(palette);
  timeline.set_data_time_range({0.0, 100.0});
  timeline.SetVisibleRange({0.0, 100.0}, /*animate=*/false);

  const EventRect unclipped = timeline.CalculateEventRect(
      /*start=*/10.0, /*end=*/50.0, /*screen_x_offset=*/0.0f,
      /*screen_y_offset=*/0.0f, /*px_per_time_unit=*/2.0,
      /*level_in_group=*/0, /*timeline_width=*/200.0f,
      /*event_height=*/18.0f, /*padding_bottom=*/1.0f);
  EXPECT_FALSE(unclipped.right_clipped);

  const EventRect clipped = timeline.CalculateEventRect(
      /*start=*/80.0, /*end=*/120.0, /*screen_x_offset=*/0.0f,
      /*screen_y_offset=*/0.0f, /*px_per_time_unit=*/2.0,
      /*level_in_group=*/0, /*timeline_width=*/200.0f,
      /*event_height=*/18.0f, /*padding_bottom=*/1.0f);
  EXPECT_TRUE(clipped.right_clipped);
  EXPECT_FLOAT_EQ(clipped.right, 200.0f);
}

TEST_F(TimelineOpCategoryRealImGuiTest,
       GpuFlameBatchSetsEdgeDarkenFactorOnlyOnDynamicRawXlaOpsNotMipTiles) {
  ImGui::GetIO().DisplaySize = ImVec2(1280.0f, 720.0f);
  timeline_.set_force_gpu_flame_batch_mode_for_test(true);

  // 1. Dynamic raw events on XLA Ops (level 0) + Framework Ops (level 1).
  FlameChartTimelineData small_data = MakeInternedXlaAndHostData();
  timeline_.set_data_time_range({0.0, 60.0});
  timeline_.SetTimelineData(std::move(small_data));
  timeline_.SetVisibleRange({0.0, 60.0}, /*animate=*/false);
  timeline_.SetOpNameCategories({{"fusion.1", OpCategory::kCollectives}});

  // Disabled -> all batches have edge_darken_factor == 0.
  const std::vector<Timeline::GpuFlameBatch>& disabled_batches =
      testing::DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(disabled_batches.size(), 2u);
  EXPECT_THAT(disabled_batches[0].edge_darken_factor, FloatEq(0.0f));
  EXPECT_THAT(disabled_batches[1].edge_darken_factor, FloatEq(0.0f));

  // Enabled in Light theme -> only XLA Ops dynamic batch gets light factor.
  timeline_.SetOpCategoryColoringEnabled(true);
  const std::vector<Timeline::GpuFlameBatch>& light_batches =
      testing::DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(light_batches.size(), 2u);
  EXPECT_TRUE(light_batches[0].is_dynamic);
  EXPECT_THAT(light_batches[0].edge_darken_factor,
              FloatEq(kLightOpCategoryEdgeDarkenFactor));
  EXPECT_THAT(light_batches[1].edge_darken_factor, FloatEq(0.0f));

  // Switched to Dark theme -> XLA Ops dynamic batch gets dark factor.
  ASSERT_OK(color_palette_.FromPreset("Dracula"));
  const std::vector<Timeline::GpuFlameBatch>& dark_batches =
      testing::DrawFrameAndGetBatches(timeline_);
  ASSERT_EQ(dark_batches.size(), 2u);
  EXPECT_THAT(dark_batches[0].edge_darken_factor,
              FloatEq(kDarkOpCategoryEdgeDarkenFactor));
  EXPECT_THAT(dark_batches[1].edge_darken_factor, FloatEq(0.0f));

  // 2. Aggregated MIP tile batch on XLA Ops must NEVER enable the hairline.
  FlameChartTimelineData mip_data;
  mip_data.interned_string_pool = {"", "fusion.1"};
  mip_data.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
      },
  };
  constexpr int kMipEvents = 5000;
  mip_data.level_offsets = {0, kMipEvents};
  mip_data.Reserve(kMipEvents);
  for (int i = 0; i < kMipEvents; ++i) {
    mip_data.entry_start_times.push_back(static_cast<double>(i * 10));
    mip_data.entry_total_times.push_back(8.0);
    mip_data.entry_name_indices.push_back(1);
    mip_data.entry_levels.push_back(0);
  }
  timeline_.set_data_time_range({0.0, static_cast<double>(kMipEvents * 10)});
  timeline_.SetTimelineData(std::move(mip_data));
  timeline_.SetVisibleRange({0.0, static_cast<double>(kMipEvents * 10)},
                            /*animate=*/false);

  const std::vector<Timeline::GpuFlameBatch>& mip_batches =
      testing::DrawFrameAndGetBatches(timeline_);
  ASSERT_FALSE(mip_batches.empty());
  for (const Timeline::GpuFlameBatch& batch : mip_batches) {
    EXPECT_FALSE(batch.is_dynamic);
    EXPECT_THAT(batch.edge_darken_factor, FloatEq(0.0f));
  }
}
}  // namespace
}  // namespace traceviewer
