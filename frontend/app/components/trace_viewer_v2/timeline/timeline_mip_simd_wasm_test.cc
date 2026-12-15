#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

namespace traceviewer {
namespace {

#ifdef __EMSCRIPTEN__
#ifndef __wasm_simd128__
#error "Expected __wasm_simd128__ to be enabled in WASM SIMD MIP test."
#endif
#endif

// Builds an identical non-overlapping single-level trace in both packed form
// (triggering `BuildMipPyramidPackedFastPath` -> `ScanNonOverlappingDurations`)
// and unpacked form (triggering `BuildMipPyramidFallback`).
//
// Bin 0 and Bin 1 each contain 136 events (event 0 seeds the bin batch, leaving
// a 135-event page run: `run_len >= 128` -> `stride == 2 > 1`, and
// `135 = 16 * 8 + 7` -> 16 SIMD128 8-lane blocks plus a 7-event scalar tail).
// High-bit unsigned durations (`>= 2^31` ps) verify unsigned comparisons,
// cross-block tie-breaking, tail maximum updates, and 64-bit duration sums.
struct PackedAndUnpackedPair {
  FlameChartTimelineData packed;
  FlameChartTimelineData unpacked;
  uint64_t bin0_expected_dur_ps = 0;
  uint64_t bin1_expected_dur_ps = 0;
  int bin0_expected_dom_idx = -1;
  int bin1_expected_dom_idx = -1;
};

PackedAndUnpackedPair BuildSimdParityFixture() {
  constexpr size_t kBin0Events = 136;
  constexpr size_t kBin1Events = 136;
  constexpr size_t kTailBins = 2046;  // Bins 2..2047 (1 event each).
  constexpr size_t kTotalEvents = kBin0Events + kBin1Events + kTailBins;
  constexpr uint64_t kBinWidthPs = 100'000'000'000ULL;  // 100,000 us.
  constexpr uint32_t kBaseDurPs = 100'000'000U;         // 100 us.
  constexpr uint32_t kMidHighBitDurPs = 0x88000000U;    // ~2,281.7 us (> 2^31).
  constexpr uint32_t kTieMaxDurPs = 0x90000000U;        // ~2,415.9 us (> 2^31).
  constexpr uint32_t kTailMaxDurPs = 0xA0000000U;       // ~2,684.4 us (> 2^31).
  constexpr uint64_t kGapPs = 10'000'000ULL;            // 10 us gap.

  PackedAndUnpackedPair pair;
  const std::vector<std::string> pool = {"", "simd_bin0_op", "simd_bin1_op",
                                         "simd_tail_op"};

  auto init_common = [&](FlameChartTimelineData& data, bool is_packed) {
    data.all_levels_start_sorted = true;
    data.interned_string_pool = pool;
    data.time_origin_ps = 0;
    Group proc{
        .type = Group::Type::kFlame,
        .name = "SimdProc",
        .start_level = 0,
        .nesting_level = kProcessNestingLevel,
        .expanded = true,
        .child_indices = {1},
        .level_count = 1,
        .has_children = true,
        .pid = 1,
    };
    Group thread{
        .type = Group::Type::kFlame,
        .name = "SimdThread",
        .start_level = 0,
        .nesting_level = kThreadNestingLevel,
        .expanded = true,
        .parent_index = 0,
        .level_count = 1,
        .pid = 1,
        .tid = 1,
    };
    if (is_packed) {
      thread.local_name_ids = {1u, 2u, 3u};
      thread.name_offset = 0;
    }
    data.groups = {std::move(proc), std::move(thread)};
    data.level_offsets = {0, kTotalEvents};
  };

  init_common(pair.packed, /*is_packed=*/true);
  init_common(pair.unpacked, /*is_packed=*/false);
  pair.packed.ReservePacked(kTotalEvents);
  pair.unpacked.entry_start_times.reserve(kTotalEvents);
  pair.unpacked.entry_total_times.reserve(kTotalEvents);
  pair.unpacked.entry_name_indices.reserve(kTotalEvents);

  uint64_t max_end_ps = 0;
  uint64_t max_dur_ps = 0;
  auto push_event = [&](uint64_t rel_ps, uint32_t dur_ps, uint16_t local_id) {
    pair.packed.packed_start_ps_.PushBack(rel_ps);
    pair.packed.packed_total_ps_.PushBack(dur_ps);
    pair.packed.compact_name_u16_.push_back(local_id);

    pair.unpacked.entry_start_times.push_back(static_cast<double>(rel_ps) *
                                              1e-6);
    pair.unpacked.entry_total_times.push_back(static_cast<double>(dur_ps) *
                                              1e-6);
    pair.unpacked.entry_name_indices.push_back(static_cast<uint32_t>(local_id) +
                                               1u);

    max_end_ps = std::max(max_end_ps, rel_ps + dur_ps);
    max_dur_ps = std::max<uint64_t>(max_dur_ps, dur_ps);
  };

  // Bin 0: `j = 0` seeds the bin batch, `j = 1..135` forms a 135-event run.
  // Place ties of `kTieMaxDurPs` across SIMD block 0 (`j = 4`), SIMD block 2
  // (`j = 20`), and the 7-element scalar tail (`j = 132`), plus a smaller
  // high-bit value in SIMD block 1 (`j = 12`). Earliest index (`4`) must win.
  pair.bin0_expected_dom_idx = 4;
  uint64_t cur_ps = 0;
  for (size_t j = 0; j < kBin0Events; ++j) {
    uint32_t dur_ps = kBaseDurPs;
    if (j == 4 || j == 20 || j == 132) {
      dur_ps = kTieMaxDurPs;
    } else if (j == 12) {
      dur_ps = kMidHighBitDurPs;
    }
    pair.bin0_expected_dur_ps += dur_ps;
    push_event(cur_ps, dur_ps, /*local_id=*/0u);
    cur_ps += static_cast<uint64_t>(dur_ps) + kGapPs;
  }

  // Bin 1: `j = 0` seeds the bin batch, `j = 1..135` forms a 135-event run.
  // SIMD block 0 sets running max to `kMidHighBitDurPs` (`j = 4`), then the
  // 7-element scalar tail strictly beats it with `kTailMaxDurPs` (`j = 134`).
  pair.bin1_expected_dom_idx = static_cast<int>(kBin0Events + 134);
  cur_ps = kBinWidthPs;
  for (size_t j = 0; j < kBin1Events; ++j) {
    uint32_t dur_ps = kBaseDurPs;
    if (j == 4) {
      dur_ps = kMidHighBitDurPs;
    } else if (j == 134) {
      dur_ps = kTailMaxDurPs;
    }
    pair.bin1_expected_dur_ps += dur_ps;
    push_event(cur_ps, dur_ps, /*local_id=*/1u);
    cur_ps += static_cast<uint64_t>(dur_ps) + kGapPs;
  }

  // Bins 2..2047: one non-overlapping event per bin, with the final event
  // ending at `2048 * kBinWidthPs` so bin widths are exactly `kBinWidthPs`.
  for (size_t b = 2; b < 2048; ++b) {
    const uint64_t rel_ps =
        (b == 2047) ? (2048ULL * kBinWidthPs - kBaseDurPs) : (b * kBinWidthPs);
    push_event(rel_ps, kBaseDurPs, /*local_id=*/2u);
  }

  const FlameChartTimelineData::LevelStats stats{
      .min_start_ps = 0,
      .max_end_ps = max_end_ps,
      .max_dur_ps = max_dur_ps,
      .count = static_cast<uint32_t>(kTotalEvents),
      .non_overlapping = true,
  };
  pair.packed.level_stats = {stats};
  pair.unpacked.level_stats = {stats};
  return pair;
}

TEST(TimelineMipSimdWasmTest,
     PackedNonOverlappingSimdMatchesUnpackedScalarFallback) {
  ColorPalette palette = ColorPalette::Default();
  ASSERT_TRUE(palette
                  .SetTraceColors({IM_COL32(220, 40, 40, 255),
                                   IM_COL32(40, 180, 60, 255),
                                   IM_COL32(40, 90, 220, 255)})
                  .ok());

  PackedAndUnpackedPair fixture = BuildSimdParityFixture();
  ASSERT_TRUE(fixture.packed.packed_start_ps_.overflow().empty());
  ASSERT_TRUE(fixture.packed.packed_total_ps_.overflow().empty());
  // Confirm both 135-event runs overflow 32-bit picosecond sums, exercising
  // 64-bit `i64x2` lane accumulation in `ScanNonOverlappingDurations`.
  ASSERT_GT(fixture.bin0_expected_dur_ps,
            static_cast<uint64_t>(UINT32_MAX) * 2ULL);
  ASSERT_GT(fixture.bin1_expected_dur_ps,
            static_cast<uint64_t>(UINT32_MAX) * 2ULL);

  Timeline packed_tl(palette);
  packed_tl.SetTimelineData(std::move(fixture.packed));

  Timeline unpacked_tl(palette);
  unpacked_tl.SetTimelineData(std::move(fixture.unpacked));

  ASSERT_EQ(packed_tl.level_mip_pyramids_for_test().size(), 1u);
  ASSERT_EQ(unpacked_tl.level_mip_pyramids_for_test().size(), 1u);
  const Timeline::LevelMipPyramid& packed_pyr =
      packed_tl.level_mip_pyramids_for_test()[0];
  const Timeline::LevelMipPyramid& unpacked_pyr =
      unpacked_tl.level_mip_pyramids_for_test()[0];
  ASSERT_TRUE(packed_pyr.has_pyramid);
  ASSERT_TRUE(unpacked_pyr.has_pyramid);

  // Explicit assertions on the two 136-event finest-tier bins exercising
  // cross-block tie-breaks and scalar-tail max updates.
  ASSERT_GE(packed_pyr.levels[0].tiles.size(), 2u);
  const Timeline::LevelMipTile& bin0 = packed_pyr.levels[0].tiles[0];
  EXPECT_EQ(bin0.count, 136u);
  EXPECT_EQ(bin0.dominant_event_index, fixture.bin0_expected_dom_idx);
  EXPECT_FLOAT_EQ(
      bin0.total_occupied_dur,
      static_cast<float>(static_cast<double>(fixture.bin0_expected_dur_ps) *
                         1e-6));

  const Timeline::LevelMipTile& bin1 = packed_pyr.levels[0].tiles[1];
  EXPECT_EQ(bin1.count, 136u);
  EXPECT_EQ(bin1.dominant_event_index, fixture.bin1_expected_dom_idx);
  EXPECT_FLOAT_EQ(
      bin1.total_occupied_dur,
      static_cast<float>(static_cast<double>(fixture.bin1_expected_dur_ps) *
                         1e-6));

  // Full tile-by-tile parity across all 3 MIP tiers against unpacked fallback.
  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    const std::vector<Timeline::LevelMipTile>& p_tiles =
        packed_pyr.levels[m].tiles;
    const std::vector<Timeline::LevelMipTile>& u_tiles =
        unpacked_pyr.levels[m].tiles;
    ASSERT_EQ(p_tiles.size(), u_tiles.size()) << "tier " << m;
    for (size_t i = 0; i < p_tiles.size(); ++i) {
      EXPECT_EQ(p_tiles[i].dominant_event_index,
                u_tiles[i].dominant_event_index)
          << "tier " << m << " tile " << i;
      EXPECT_EQ(p_tiles[i].count, u_tiles[i].count)
          << "tier " << m << " tile " << i;
      EXPECT_EQ((p_tiles[i].blended_color >> IM_COL32_A_SHIFT) & 0xFFu,
                (u_tiles[i].blended_color >> IM_COL32_A_SHIFT) & 0xFFu)
          << "tier " << m << " tile " << i;
      for (const int shift :
           {IM_COL32_R_SHIFT, IM_COL32_G_SHIFT, IM_COL32_B_SHIFT}) {
        EXPECT_NEAR(
            static_cast<int>((p_tiles[i].blended_color >> shift) & 0xFFu),
            static_cast<int>((u_tiles[i].blended_color >> shift) & 0xFFu), 1)
            << "tier " << m << " tile " << i << " shift " << shift;
      }
      EXPECT_DOUBLE_EQ(p_tiles[i].min_start, u_tiles[i].min_start)
          << "tier " << m << " tile " << i;
      EXPECT_DOUBLE_EQ(p_tiles[i].max_end, u_tiles[i].max_end)
          << "tier " << m << " tile " << i;
      EXPECT_FLOAT_EQ(p_tiles[i].total_occupied_dur,
                      u_tiles[i].total_occupied_dur)
          << "tier " << m << " tile " << i;
    }
  }
}

TEST(TimelineMipSimdWasmTest,
     ProcessUtilizationPackedSimdMatchesUnpackedFallback) {
  ColorPalette palette = ColorPalette::Default();
  PackedAndUnpackedPair fixture = BuildSimdParityFixture();

  Timeline packed_tl(palette);
  packed_tl.SetTimelineData(std::move(fixture.packed));
  packed_tl.ensure_process_utilization_pyramids_for_test();

  Timeline unpacked_tl(palette);
  unpacked_tl.SetTimelineData(std::move(fixture.unpacked));
  unpacked_tl.ensure_process_utilization_pyramids_for_test();

  ASSERT_EQ(packed_tl.process_utilization_pyramids_for_test().size(), 1u);
  ASSERT_EQ(unpacked_tl.process_utilization_pyramids_for_test().size(), 1u);
  const Timeline::ProcessUtilizationPyramid& packed_pyr =
      packed_tl.process_utilization_pyramids_for_test()[0];
  const Timeline::ProcessUtilizationPyramid& unpacked_pyr =
      unpacked_tl.process_utilization_pyramids_for_test()[0];

  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    const std::vector<float>& p_bins = packed_pyr.levels[m].occupied_us_bins;
    const std::vector<float>& u_bins = unpacked_pyr.levels[m].occupied_us_bins;
    ASSERT_EQ(p_bins.size(), u_bins.size()) << "tier " << m;
    for (size_t b = 0; b < p_bins.size(); ++b) {
      EXPECT_FLOAT_EQ(p_bins[b], u_bins[b]) << "tier " << m << " bin " << b;
    }
  }
  EXPECT_FLOAT_EQ(
      packed_pyr.levels[0].occupied_us_bins[0],
      static_cast<float>(static_cast<double>(fixture.bin0_expected_dur_ps) *
                         1e-6));
  EXPECT_FLOAT_EQ(
      packed_pyr.levels[0].occupied_us_bins[1],
      static_cast<float>(static_cast<double>(fixture.bin1_expected_dur_ps) *
                         1e-6));
}

}  // namespace
}  // namespace traceviewer
