#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_internal.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

#ifdef __EMSCRIPTEN__
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#endif

namespace traceviewer {
namespace {

// Computes a safe reserve capacity hint for `dynamic_raw_scratch_` without
// risking UB or WASM `i32.trunc_f32_u` traps on non-finite, negative, or
// oversized pixel widths.
size_t ComputeDynamicRawScratchReserveCap(size_t visible_count,
                                          Pixel width_px) {
  if (!std::isfinite(width_px) || width_px <= 0.0f) {
    return std::min<size_t>(visible_count, 32u);
  }
  const double est =
      std::min<double>(static_cast<double>(width_px) * 2.0 + 32.0,
                       static_cast<double>(kMaxDynamicGpuFlameInstances));
  return std::min<size_t>(visible_count, static_cast<size_t>(est));
}

struct LevelTimeBounds {
  Microseconds min_start_ts = std::numeric_limits<Microseconds>::max();
  Microseconds max_end_ts = std::numeric_limits<Microseconds>::lowest();
  bool has_instant_events = false;
};

// Computes true start/end bounds for `level` and populates `prefix_max_out`
// only when end times are non-monotonic so binary search never skips enclosing
// rects (clearing and shrinking `prefix_max_out` on monotonic tracks).
LevelTimeBounds PopulateLevelRawPrefixMaxEnds(
    const FlameChartTimelineData& data, int level,
    std::vector<Microseconds>& prefix_max_out) {
  prefix_max_out.clear();
  LevelTimeBounds bounds;
  const size_t total_events = data.total_events();
  const LevelEventsView events = data.LevelEvents(level);

  bool non_monotonic = false;
  for (size_t i = 0; i < events.size(); ++i) {
    const int idx = events[i];
    if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
      continue;
    }
    const Microseconds raw_dur = data.EntryTotalUs(idx);
    if (!(raw_dur > 1e-06)) {
      bounds.has_instant_events = true;
    }
    const Microseconds s = data.EntryStartUs(idx);
    const Microseconds e = s + ClampNonNegativeDuration(raw_dur);
    if (s < bounds.min_start_ts) bounds.min_start_ts = s;
    if (!(e >= bounds.max_end_ts)) {
      non_monotonic = true;
    } else {
      bounds.max_end_ts = e;
    }
  }
  if (!non_monotonic) {
    // NOMUTANTS(SBR): Capacity release hint on already-cleared vector.
    prefix_max_out.shrink_to_fit();
    return bounds;
  }
  prefix_max_out.resize(events.size());
  Microseconds running_max = std::numeric_limits<Microseconds>::lowest();
  for (size_t i = 0; i < events.size(); ++i) {
    const int idx = events[i];
    if (idx >= 0 && static_cast<size_t>(idx) < total_events) {
      running_max = std::max(
          running_max, data.EntryStartUs(idx) +
                           ClampNonNegativeDuration(data.EntryTotalUs(idx)));
    }
    prefix_max_out[i] = running_max;
  }
  return bounds;
}

void BuildSingleLevelMipPyramid(const FlameChartTimelineData& data, int lvl,
                                const internal::EventColorLookup& color_lookup,
                                size_t min_events_for_mip_pyramid,
                                absl::Span<const int> mip_bin_counts,
                                Timeline::LevelMipPyramid& pyramid) {
  pyramid = Timeline::LevelMipPyramid{};
  const LevelEventsView events = data.LevelEvents(lvl);
  if (events.empty()) {
    return;
  }
  const size_t total_events = data.total_events();
  const LevelTimeBounds bounds =
      PopulateLevelRawPrefixMaxEnds(data, lvl, pyramid.raw_prefix_max_ends);
  pyramid.has_instant_events = bounds.has_instant_events;
  const Microseconds level_min_ts = bounds.min_start_ts;
  if (events.size() < min_events_for_mip_pyramid ||
      level_min_ts == std::numeric_limits<Microseconds>::max()) {
    return;
  }
  const Microseconds span = bounds.max_end_ts - level_min_ts;

  struct MipBuilderState {
    bool active = false;
    int num_bins = 0;
    double inv_bin_width = 0.0;
    int current_bin = -1;
    Microseconds dom_dur = -1.0;
    double weight_sum = 0.0;
    double r_sum = 0.0;
    double g_sum = 0.0;
    double b_sum = 0.0;
  };

  std::array<MipBuilderState, Timeline::LevelMipPyramid::kNumMipLevels> states;
  bool any_active = false;
  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    int num_bins = mip_bin_counts[m];
    if (m == Timeline::LevelMipPyramid::kNumMipLevels - 1 &&
        static_cast<size_t>(num_bins) >= events.size()) {
      num_bins = std::max<int>(32, static_cast<int>(events.size() / 2));
    }
    if (static_cast<size_t>(num_bins) >= events.size()) {
      continue;
    }
    const Microseconds bin_width = span / static_cast<double>(num_bins);
    if (bin_width <= 0.0) continue;
    states[m].active = true;
    states[m].num_bins = num_bins;
    states[m].inv_bin_width = 1.0 / bin_width;
    pyramid.levels[m].bin_width_us = bin_width;
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    pyramid.levels[m].tiles.reserve(num_bins);
    any_active = true;
  }
  if (!any_active) {
    return;
  }
  pyramid.has_pyramid = true;

  const Group* const grp = data.FindGroupForLevel(lvl);

  auto finalize_tile = [&](int m) {
    Timeline::LevelMipLevel& mip = pyramid.levels[m];
    if (mip.tiles.empty()) return;
    Timeline::LevelMipTile& tile = mip.tiles.back();
    const MipBuilderState& st = states[m];
    // Every event adds weight >= 1e-3, so `st.weight_sum` is strictly positive
    // whenever `mip.tiles` is non-empty.
    const uint32_t r =
        static_cast<uint32_t>(std::clamp(st.r_sum / st.weight_sum, 0.0, 255.0));
    const uint32_t g =
        static_cast<uint32_t>(std::clamp(st.g_sum / st.weight_sum, 0.0, 255.0));
    const uint32_t b =
        static_cast<uint32_t>(std::clamp(st.b_sum / st.weight_sum, 0.0, 255.0));
    tile.blended_color = IM_COL32(r, g, b, 255);
  };

  for (size_t k = 0; k < events.size(); ++k) {
    const int idx = events[k];
    if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
      continue;
    }
    const Microseconds s = data.EntryStartUs(idx);
    const Microseconds d = ClampNonNegativeDuration(data.EntryTotalUs(idx));
    const Microseconds e = s + d;
    const ImU32 c = color_lookup(grp, idx);
    const double w = std::max(d, 1e-3);
    const double cr = static_cast<double>((c >> IM_COL32_R_SHIFT) & 0xFF) * w;
    const double cg = static_cast<double>((c >> IM_COL32_G_SHIFT) & 0xFF) * w;
    const double cb = static_cast<double>((c >> IM_COL32_B_SHIFT) & 0xFF) * w;
    const Microseconds rel_s = s - level_min_ts;

    for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
      MipBuilderState& st = states[m];
      if (!st.active) continue;
      Timeline::LevelMipLevel& mip = pyramid.levels[m];
      const int bin = std::clamp(static_cast<int>(rel_s * st.inv_bin_width), 0,
                                 st.num_bins - 1);
      if (bin != st.current_bin) {
        finalize_tile(m);
        st.current_bin = bin;
        st.dom_dur = d;
        st.weight_sum = w;
        st.r_sum = cr;
        st.g_sum = cg;
        st.b_sum = cb;
        mip.tiles.push_back(Timeline::LevelMipTile{
            .min_start = s,
            .max_end = e,
            .total_occupied_dur = d,
            .dominant_event_index = idx,
            .count = 1,
            .blended_color = c,
        });
      } else {
        Timeline::LevelMipTile& tile = mip.tiles.back();
        const Microseconds prev_end = tile.max_end;
        tile.max_end = std::max(tile.max_end, e);
        if (e > prev_end) {
          tile.total_occupied_dur += (e - std::max(s, prev_end));
        }
        ++tile.count;
        st.weight_sum += w;
        st.r_sum += cr;
        st.g_sum += cg;
        st.b_sum += cb;
        if (d > st.dom_dur) {
          st.dom_dur = d;
          tile.dominant_event_index = idx;
        }
      }
    }
  }
  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    if (!states[m].active) continue;
    finalize_tile(m);
    Timeline::LevelMipLevel& mip = pyramid.levels[m];
    // NOMUTANTS(SBR): Vector capacity release hint only; tiles unchanged.
    mip.tiles.shrink_to_fit();
    if (pyramid.raw_prefix_max_ends.empty()) continue;
    // Populate sparse prefix_max_ends only when tile max_end values are
    // non-monotonic (when an enclosing rect in an earlier tile extends past
    // later tiles).
    bool mip_non_monotonic = false;
    Microseconds running_max = std::numeric_limits<Microseconds>::lowest();
    for (const Timeline::LevelMipTile& tile : mip.tiles) {
      if (!(tile.max_end >= running_max)) {
        mip_non_monotonic = true;
        break;
      }
      running_max = tile.max_end;
    }
    if (mip_non_monotonic) {
      mip.prefix_max_ends.resize(mip.tiles.size());
      running_max = std::numeric_limits<Microseconds>::lowest();
      for (size_t i = 0; i < mip.tiles.size(); ++i) {
        running_max = std::max(running_max, mip.tiles[i].max_end);
        mip.prefix_max_ends[i] = running_max;
      }
    }
  }
}

void RecolorCompactedLevelMipPyramid(
    const FlameChartTimelineData& data, int lvl,
    const std::vector<ImU32>& group_accent_colors,
    const internal::EventColorLookup& color_lookup, ImU32 default_trace_color,
    Timeline::LevelMipPyramid& pyr) {
  const Group* const grp = data.FindGroupForLevel(lvl);
  ImU32 fallback_color = default_trace_color;
  if (grp != nullptr) {
    const size_t group_idx = static_cast<size_t>(grp - data.groups.data());
    // Callers build `group_accent_colors` with size `data.groups.size()`.
    if (group_accent_colors[group_idx] != 0) {
      fallback_color = group_accent_colors[group_idx];
    }
  }
  for (Timeline::LevelMipLevel& mip : pyr.levels) {
    for (Timeline::LevelMipTile& tile : mip.tiles) {
      tile.blended_color = (tile.dominant_event_index >= 0)
                               ? color_lookup(grp, tile.dominant_event_index)
                               : fallback_color;
    }
  }
}

void RecolorMipPyramidsForData(
    const FlameChartTimelineData& data,
    const std::vector<ImU32>& group_accent_colors,
    const internal::EventColorLookup& color_lookup,
    size_t min_events_for_mip_pyramid, absl::Span<const int> mip_bin_counts,
    std::vector<Timeline::LevelMipPyramid>& pyramids) {
  const int num_levels = data.total_levels();
  pyramids.resize(static_cast<size_t>(num_levels));
  const ImU32 default_trace_color = color_lookup.trace_colors.empty()
                                        ? kBlue80
                                        : color_lookup.trace_colors.front();
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    Timeline::LevelMipPyramid& pyr = pyramids[lvl];
    if (!pyr.raw_events_compacted) {
      BuildSingleLevelMipPyramid(data, lvl, color_lookup,
                                 min_events_for_mip_pyramid, mip_bin_counts,
                                 pyr);
    } else {
      RecolorCompactedLevelMipPyramid(data, lvl, group_accent_colors,
                                      color_lookup, default_trace_color, pyr);
    }
  }
}

struct CompactionKeptEntries {
  EntryBitset kept_bits;
  std::vector<uint8_t> level_compacted;
};

// Short-lived O(1) index remapper backed by `kept_bits` and a 512-bit
// superblock `CompactionRankDirectory` (`606 KB` at `77.6M` events instead of
// allocating a `4 B/event` `old_to_new` vector of `310.5 MB`). `kept_bits`
// must outlive this remapper.
struct CompactionIndexRemapper {
  const EntryBitset* absl_nonnull kept_bits;
  absl::Span<const uint64_t> words;
  std::vector<uint32_t> rank_dir;
  size_t old_n = 0;
  size_t new_n = 0;

  static CompactionIndexRemapper Build(
      const EntryBitset* absl_nonnull kept_bits, size_t old_n) {
    const absl::Span<const uint64_t> words = kept_bits->words();
    return CompactionIndexRemapper{
        .kept_bits = kept_bits,
        .words = words,
        .rank_dir = CompactionRankDirectory::Build(
            words, words.size(),
            CompactionRankDirectory::TotalSentinel::kInclude),
        .old_n = old_n,
        .new_n = kept_bits->size(),
    };
  }

  size_t KeptBefore(size_t idx) const {
    return CompactionRankDirectory::RankOf(words, rank_dir, idx);
  }

  int MapOldIndexToNew(size_t old_idx) const {
    if (!kept_bits->ContainsIndex(old_idx)) {
      return -1;
    }
    return static_cast<int>(KeptBefore(old_idx));
  }

  int MapOldToNew(int old_idx) const {
    if (old_idx < 0) {
      return -1;
    }
    return MapOldIndexToNew(static_cast<size_t>(old_idx));
  }
};

bool IsVisibleExpandedFlameLevel(const FlameChartTimelineData& data,
                                 const std::vector<bool>& group_visible,
                                 int lvl) {
  if (static_cast<size_t>(lvl) >= data.level_to_group_index.size()) {
    return false;
  }
  const int32_t group_idx = data.level_to_group_index[lvl];
  // `RebuildLevelToGroupIndex()` writes either `-1` or a valid index into
  // `data.groups`, and `UpdateLevelPositions()` sizes `group_visible` to match.
  if (group_idx < 0) {
    return false;
  }
  DCHECK_LT(static_cast<size_t>(group_idx), data.groups.size());
  DCHECK_LT(static_cast<size_t>(group_idx), group_visible.size());
  if (!group_visible[static_cast<size_t>(group_idx)]) {
    return false;
  }
  const Group& group = data.groups[static_cast<size_t>(group_idx)];
  if (group.type != Group::Type::kFlame || group.has_children) {
    return false;
  }
  const bool is_expandable = internal::IsGroupExpandable(
      group, Timeline::GetNextGroupStartLevel(data, group_idx));
  return group.expanded || !is_expandable;
}

CompactionKeptEntries CollectCompactionKeptEntries(
    const FlameChartTimelineData& data,
    absl::Span<const Timeline::LevelMipPyramid> level_mip_pyramids,
    const std::vector<bool>& group_visible, size_t protected_raw_allowance,
    int selected_event_index, const EntryBitset& matching_event_indices,
    size_t old_n, bool had_contiguous) {
  CompactionKeptEntries result;
  result.kept_bits.ResizeZeroed(old_n);
  auto keep_if_valid = [&](int idx) {
    if (idx >= 0 && static_cast<size_t>(idx) < old_n) {
      result.kept_bits.InsertReserved(static_cast<size_t>(idx));
    }
  };
  keep_if_valid(selected_event_index);
  matching_event_indices.ForEachSetBit(keep_if_valid);

  const int total_lvls = data.total_levels();
  // Protect raw rects strictly on visible expanded leaf flame tracks up to
  // `protected_raw_allowance`. Collapsed multi-level tracks and collapsed
  // processes always compact to MIP tiles so retained entries stay bounded and
  // overview stashing keeps observing compacted levels. Prioritize expanded
  // levels across three tiers so sparse tracks avoid snapping onto coarse
  // summary tiles when many tracks are expanded:
  //   0: coarsest tier only (`levels[1]` empty, <= 512 rects),
  //   1: missing finest tier (`levels[0]` empty, 513..2048 rects),
  //   2: full MIP pyramid (`> 2048` rects).
  static_assert(Timeline::LevelMipPyramid::kNumMipLevels >= 2);
  auto protection_bucket = [](const Timeline::LevelMipPyramid& pyramid) {
    if (pyramid.levels[1].tiles.empty()) {
      return 0;
    }
    if (pyramid.levels[0].tiles.empty()) {
      return 1;
    }
    return 2;
  };
  std::vector<uint8_t> level_protected;
  if (protected_raw_allowance > 0 && total_lvls > 0) {
    level_protected.assign(total_lvls, 0);
    size_t remaining_allowance = protected_raw_allowance;
    for (int bucket = 0; bucket < 3 && remaining_allowance > 0; ++bucket) {
      for (int lvl = 0; lvl < total_lvls && remaining_allowance > 0; ++lvl) {
        if (!level_mip_pyramids[lvl].has_pyramid) {
          continue;
        }
        if (protection_bucket(level_mip_pyramids[lvl]) != bucket) {
          continue;
        }
        if (!IsVisibleExpandedFlameLevel(data, group_visible, lvl)) {
          continue;
        }
        const size_t count = data.LevelEventCount(lvl);
        if (count <= remaining_allowance) {
          level_protected[lvl] = 1;
          remaining_allowance -= count;
        }
      }
    }
  }

  result.level_compacted.assign(total_lvls, 0);
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    // `BuildSingleLevelMipPyramid()` only sets `has_pyramid` when the level has
    // at least `min_events_for_mip_pyramid` events.
    if (!level_mip_pyramids[lvl].has_pyramid ||
        (!level_protected.empty() && level_protected[lvl])) {
      if (had_contiguous) {
        const size_t start = data.level_offsets[lvl];
        const size_t end = std::min(data.level_offsets[lvl + 1], old_n);
        result.kept_bits.InsertRange(start, end);
      } else {
        for (const int idx : data.level_events(lvl)) {
          keep_if_valid(idx);
        }
      }
      continue;
    }
    result.level_compacted[lvl] = 1;
    for (const Timeline::LevelMipLevel& mip : level_mip_pyramids[lvl].levels) {
      for (const Timeline::LevelMipTile& tile : mip.tiles) {
        keep_if_valid(tile.dominant_event_index);
      }
    }
    if (had_contiguous) {
      const size_t start = data.level_offsets[lvl];
      const size_t end = std::min(data.level_offsets[lvl + 1], old_n);
      result.kept_bits.InsertReserved(start);
      result.kept_bits.InsertReserved(end - 1);
    } else {
      // `has_pyramid` with uncompacted raw events guarantees non-empty indices.
      const absl::Span<const int> indices = data.level_events(lvl);
      keep_if_valid(indices.front());
      keep_if_valid(indices.back());
    }
  }
  return result;
}

void CompactDenseAndPackedColumns(FlameChartTimelineData& data,
                                  std::vector<ImU32>& entry_colors,
                                  const EntryBitset& kept_bits, size_t old_n,
                                  size_t new_n) {
  auto compact_vec = [&](auto& vec) {
    if (vec.size() != old_n) {
      return;
    }
    using T = typename std::decay_t<decltype(vec)>::value_type;
    std::vector<T> out;
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    out.reserve(new_n);
    kept_bits.ForEachSetBit([&](int idx) {
      out.push_back(std::move(vec[static_cast<size_t>(idx)]));
    });
    vec.swap(out);
  };
  auto compact_packed_col = [&](auto& col) {
    if (col.size() != old_n) {
      return;
    }
    std::decay_t<decltype(col)> remapped;
    // NOMUTANTS(SBR): Packed column capacity preallocation hint only.
    remapped.Reserve(new_n);
    kept_bits.ForEachSetBit(
        [&](int idx) { remapped.PushBack(col.Get(static_cast<size_t>(idx))); });
    // NOMUTANTS(SBR): Packed column capacity release hint only.
    remapped.shrink_to_fit();
    col = std::move(remapped);
  };

  data.ForEachEntryColumn(compact_vec);
  compact_packed_col(data.packed_start_ps_);
  compact_packed_col(data.packed_total_ps_);
  if (data.interned_string_pool.empty()) {
    compact_vec(entry_colors);
  }
}

template <typename RunsType, typename ValueAccessor>
void RemapCompactedRuns(RunsType& runs, const CompactionIndexRemapper& remapper,
                        ValueAccessor value_of) {
  if (runs.empty()) {
    return;
  }
  RunsType remapped;
  for (const typename RunsType::Run& run : runs.runs()) {
    remapped.AppendRange(remapper.KeptBefore(run.begin),
                         remapper.KeptBefore(run.end), value_of(run));
  }
  runs = std::move(remapped);
}

void CompactSparseMetadataAndRuns(FlameChartTimelineData& data,
                                  const CompactionIndexRemapper& remapper) {
  // Count exact surviving entries before reserving remapped SwissTables so
  // post-compaction maps release excess capacity instead of pinning it.
  data.ForEachSparseEntryMap([&](auto& sparse_map) {
    if (sparse_map.empty()) {
      return;
    }
    using Map = std::decay_t<decltype(sparse_map)>;
    using Key = typename Map::key_type;
    auto map_key = [&](Key old_idx) -> int {
      if constexpr (std::is_signed_v<Key>) {
        if (old_idx < 0) return -1;
      }
      return remapper.MapOldIndexToNew(static_cast<size_t>(old_idx));
    };
    size_t surviving = 0;
    for (const auto& [old_idx, value] : sparse_map) {
      if (map_key(old_idx) >= 0) {
        ++surviving;
      }
    }
    if (surviving == 0) {
      internal::ReleaseContainer(sparse_map);
      return;
    }
    Map remapped;
    // NOMUTANTS(SBR): SwissTable capacity preallocation hint only.
    remapped.reserve(surviving);
    for (auto& [old_idx, value] : sparse_map) {
      const int mapped = map_key(old_idx);
      if (mapped >= 0) {
        remapped.try_emplace(static_cast<Key>(mapped), std::move(value));
      }
    }
    sparse_map = std::move(remapped);
  });

  data.non_zero_uids_by_event_index.RemapCompacted(
      *remapper.kept_bits, remapper.rank_dir, remapper.old_n);

  RemapCompactedRuns(data.sparse_entry_group_ids, remapper,
                     [](const GroupIdRuns::Run& run) { return run.group_id; });
  RemapCompactedRuns(data.sparse_entry_hlo_module_indices, remapper,
                     [](const IndexRuns::Run& run) { return run.value; });
  RemapCompactedRuns(data.sparse_entry_hlo_op_indices, remapper,
                     [](const IndexRuns::Run& run) { return run.value; });

  if (!data.sparse_self_times.empty()) {
    SparseSelfTimes remapped;
    size_t new_idx = 0;
    remapper.kept_bits->ForEachSetBit([&](int idx) {
      if (const std::optional<uint64_t> self_ps =
              data.sparse_self_times.FindPs(static_cast<size_t>(idx));
          self_ps.has_value()) {
        remapped.AppendPs(new_idx, *self_ps);
      }
      ++new_idx;
    });
    remapped.Seal(remapper.new_n);
    data.sparse_self_times = std::move(remapped);
  }

  if (!data.hlo_track_rules.empty()) {
    std::vector<FlameChartTimelineData::HloTrackRule> remapped_rules;
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    remapped_rules.reserve(data.hlo_track_rules.size());
    for (FlameChartTimelineData::HloTrackRule rule : data.hlo_track_rules) {
      rule.begin_entry = remapper.KeptBefore(rule.begin_entry);
      rule.end_entry = remapper.KeptBefore(rule.end_entry);
      if (rule.begin_entry < rule.end_entry) {
        remapped_rules.push_back(rule);
      }
    }
    data.hlo_track_rules.swap(remapped_rules);
  }
}

template <typename NameIdType>
size_t AppendCompactedGroupNames(const PagedPodArray<NameIdType>& src,
                                 PagedPodArray<NameIdType>& dst,
                                 const EntryBitset& kept_bits,
                                 size_t old_group_start, size_t clamped_end,
                                 size_t old_name_offset) {
  const size_t new_offset = dst.size();
  kept_bits.ForEachSetBitInRange(old_group_start, clamped_end, [&](size_t idx) {
    const size_t pos = old_name_offset + (idx - old_group_start);
    if (pos < src.size()) {
      dst.push_back(src[pos]);
    }
  });
  return new_offset;
}

void CompactGroupCompactNames(FlameChartTimelineData& data,
                              const EntryBitset& kept_bits, size_t old_n,
                              size_t new_n) {
  if (data.compact_name_u16_.empty() && data.compact_name_u32_.empty()) {
    return;
  }
  PagedPodArray<uint16_t> new_compact_name_u16;
  PagedPodArray<uint32_t> new_compact_name_u32;
  if (data.groups.empty()) {
    // NOMUTANTS(SBR): Paged array capacity preallocation hint only.
    new_compact_name_u32.reserve(new_n);
    kept_bits.ForEachSetBit([&](int idx) {
      const size_t i = static_cast<size_t>(idx);
      if (i < data.compact_name_u32_.size()) {
        new_compact_name_u32.push_back(data.compact_name_u32_[i]);
      }
    });
  } else {
    for (Group& grp : data.groups) {
      if (grp.type != Group::Type::kFlame || grp.has_children ||
          !grp.child_indices.empty()) {
        continue;
      }
      if (static_cast<size_t>(grp.start_level) >= data.level_offsets.size()) {
        continue;
      }
      const size_t old_group_start =
          data.level_offsets[static_cast<size_t>(grp.start_level)];
      // `NormalizeGroupHierarchyMetadata()` backfills `level_count >= 1` on
      // every loaded timeline.
      const size_t end_level = static_cast<size_t>(grp.start_level) +
                               static_cast<size_t>(grp.level_count);
      const size_t old_group_end = (end_level < data.level_offsets.size())
                                       ? data.level_offsets[end_level]
                                       : old_n;
      const size_t clamped_end = std::min(old_group_end, old_n);
      if (grp.wide_name_ids) {
        grp.name_offset = AppendCompactedGroupNames(
            data.compact_name_u32_, new_compact_name_u32, kept_bits,
            old_group_start, clamped_end, grp.name_offset);
      } else {
        grp.name_offset = AppendCompactedGroupNames(
            data.compact_name_u16_, new_compact_name_u16, kept_bits,
            old_group_start, clamped_end, grp.name_offset);
      }
    }
  }
  new_compact_name_u16.shrink_to_fit();
  // NOMUTANTS(SBR): Paged array capacity release hint only.
  new_compact_name_u32.shrink_to_fit();
  data.compact_name_u16_ = std::move(new_compact_name_u16);
  data.compact_name_u32_ = std::move(new_compact_name_u32);
}

void RebuildCompactedLevelOffsets(FlameChartTimelineData& data,
                                  const CompactionIndexRemapper& remapper,
                                  bool had_contiguous) {
  const int total_lvls = data.total_levels();
  std::vector<size_t> new_level_offsets(total_lvls + 1, 0);
  std::vector<int> new_level_event_indices;
  if (!had_contiguous) {
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    new_level_event_indices.reserve(remapper.new_n);
  }
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    if (had_contiguous) {
      new_level_offsets[lvl] = remapper.KeptBefore(data.level_offsets[lvl]);
    } else {
      new_level_offsets[lvl] = new_level_event_indices.size();
      for (int idx : data.level_events(lvl)) {
        const int mapped = remapper.MapOldToNew(idx);
        if (mapped >= 0) {
          new_level_event_indices.push_back(mapped);
        }
      }
    }
  }
  new_level_offsets[total_lvls] =
      had_contiguous ? remapper.new_n : new_level_event_indices.size();
  data.level_offsets.swap(new_level_offsets);
  internal::ReleaseContainer(data.level_stats);
  if (!had_contiguous) {
    data.level_event_indices.swap(new_level_event_indices);
  } else {
    internal::ReleaseContainer(data.level_event_indices);
    internal::ReleaseContainer(data.entry_levels);
  }
}

void RemapMipPyramidsAfterCompaction(
    const FlameChartTimelineData& data, const CompactionIndexRemapper& remapper,
    absl::Span<const uint8_t> level_compacted,
    std::vector<Timeline::LevelMipPyramid>& level_mip_pyramids) {
  const int total_lvls = data.total_levels();
  DCHECK_EQ(level_mip_pyramids.size(), static_cast<size_t>(total_lvls));
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    Timeline::LevelMipPyramid& pyramid = level_mip_pyramids[lvl];
    if (level_compacted[lvl]) {
      pyramid.raw_events_compacted = true;
      for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
        pyramid.levels[m].gpu_instance_offset = UINT32_MAX;
      }
    }
    if (!pyramid.raw_prefix_max_ends.empty()) {
      PopulateLevelRawPrefixMaxEnds(data, lvl, pyramid.raw_prefix_max_ends);
    }
    for (Timeline::LevelMipLevel& mip : pyramid.levels) {
      for (Timeline::LevelMipTile& tile : mip.tiles) {
        tile.dominant_event_index =
            remapper.MapOldToNew(tile.dominant_event_index);
      }
    }
  }
}

void RemapEventIndexList(const CompactionIndexRemapper& remapper,
                         std::vector<int>& indices) {
  std::vector<int> remapped;
  // NOMUTANTS(SBR): Vector capacity preallocation hint only.
  remapped.reserve(indices.size());
  for (const int idx : indices) {
    const int mapped = remapper.MapOldToNew(idx);
    if (mapped >= 0) {
      remapped.push_back(mapped);
    }
  }
  indices.swap(remapped);
}

void RemapEntryBitset(const CompactionIndexRemapper& remapper,
                      EntryBitset& bitset) {
  if (bitset.empty()) {
    return;
  }
  EntryBitset remapped;
  // NOMUTANTS(SBR): Bitset capacity preallocation hint only.
  remapped.reserve(remapper.new_n);
  bitset.ForEachSetBit([&](int idx) {
    const int mapped = remapper.MapOldToNew(idx);
    if (mapped >= 0) {
      remapped.insert(mapped);
    }
  });
  bitset = std::move(remapped);
}

}  // namespace

void Timeline::RecolorSavedFullOverviewPyramids() {
  RecolorMipPyramidsForData(
      saved_full_overview_->data, saved_full_overview_->group_accent_colors,
      internal::EventColorLookup(
          saved_full_overview_->data, saved_full_overview_->entry_colors,
          saved_full_overview_->cached_trace_colors_version, palette_),
      kMinEventsForMipPyramid, kMipBinCounts,
      saved_full_overview_->level_mip_pyramids);
}

void Timeline::RecolorMipAndEntryColorsOnPaletteChange() {
  RebuildEntryColors();
  RecolorSavedFullOverviewIfNeeded();
  RecolorMipPyramidsForData(
      timeline_data_, group_accent_colors_,
      internal::EventColorLookup(timeline_data_, entry_colors_,
                                 cached_trace_colors_version_, palette_),
      kMinEventsForMipPyramid, kMipBinCounts, level_mip_pyramids_);
  BorrowOverviewMipPyramids();
}

void Timeline::RefreshMipAndEntryColorsOnPaletteChange() {
  RecolorMipAndEntryColorsOnPaletteChange();
  UploadGpuFlameInstances();
}

void Timeline::BuildLevelMipPyramids() {
  const int num_levels = timeline_data_.total_levels();
  level_mip_pyramids_.clear();
  level_mip_pyramids_.resize(num_levels);
  process_utilization_pyramids_.clear();
  if (num_levels == 0) {
    return;
  }

  if (timeline_data_.total_events() > 0) {
    const internal::EventColorLookup color_lookup(
        timeline_data_, entry_colors_, cached_trace_colors_version_, palette_);
    for (int lvl = 0; lvl < num_levels; ++lvl) {
      BuildSingleLevelMipPyramid(timeline_data_, lvl, color_lookup,
                                 kMinEventsForMipPyramid, kMipBinCounts,
                                 level_mip_pyramids_[lvl]);
    }
  }

  BorrowOverviewMipPyramids();
  BuildProcessUtilizationPyramids();
}

size_t Timeline::gpu_flame_instances_count_for_test() const {
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_GetStaticFlameInstanceCount();
#else
  return gpu_flame_instances_.size();
#endif
}

void Timeline::clear_host_gpu_flame_instances_for_test() {
  std::vector<CachedGpuFlameInstance>().swap(gpu_flame_instances_);
#ifdef __EMSCRIPTEN__
  ImGui_ImplWGPU_AllocateStaticFlameBuffer(0);
  gpu_static_buffer_synced_ = false;
#endif
  uploaded_gpu_flame_instances_count_ = 0;
}

Timeline::StaticGpuUploadBounds Timeline::GetStaticGpuUploadBounds() const {
  return {
      // WebGPU default maxBufferSize is 256 MiB. Bounded static instances < 48
      // MiB.
      .max_static = std::min(kMaxStaticGpuFlameInstances,
                             max_static_gpu_flame_instances_for_test_),
      .num_levels = std::min<size_t>(std::max(0, timeline_data_.total_levels()),
                                     level_mip_pyramids_.size()),
  };
}

uint32_t Timeline::ComputeMaxCoarseMipInstances() const {
  const StaticGpuUploadBounds bounds = GetStaticGpuUploadBounds();
  size_t total = 0;
  for (size_t lvl = 0; lvl < bounds.num_levels; ++lvl) {
    for (const LevelMipLevel& mip : level_mip_pyramids_[lvl].levels) {
      total += mip.tiles.size();
    }
    if (total >= bounds.max_static) {
      return static_cast<uint32_t>(bounds.max_static);
    }
  }
  return static_cast<uint32_t>(total);
}

void Timeline::AppendMipTileInstances(
    absl::Span<const LevelMipTile> tiles,
    std::vector<CachedGpuFlameInstance>& dest) {
  for (const LevelMipTile& tile : tiles) {
    dest.push_back(
        MakeGpuFlameInstance(tile.min_start, tile.max_end, tile.blended_color));
  }
}

void Timeline::UploadGpuFlameInstances() {
#ifdef __EMSCRIPTEN__
  static_assert(sizeof(CachedGpuFlameInstance) ==
                sizeof(ImGui_ImplWGPU_FlameInstance));
  static_assert(offsetof(CachedGpuFlameInstance, start_hi) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, start_hi));
  static_assert(offsetof(CachedGpuFlameInstance, start_lo) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, start_lo));
  static_assert(offsetof(CachedGpuFlameInstance, end_hi) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, end_hi));
  static_assert(offsetof(CachedGpuFlameInstance, end_lo) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, end_lo));
  static_assert(offsetof(CachedGpuFlameInstance, color) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, color));
  std::vector<CachedGpuFlameInstance>().swap(gpu_flame_instances_);
#else
  gpu_flame_instances_.clear();
#endif
  uploaded_gpu_flame_instances_count_ = 0;
  gpu_mip_upload_dirty_ = false;

  for (LevelMipPyramid& pyr : level_mip_pyramids_) {
    for (LevelMipLevel& mip : pyr.levels) {
      mip.gpu_instance_offset = UINT32_MAX;
    }
  }

  const uint32_t max_cap = ComputeMaxCoarseMipInstances();
  if (max_cap == 0) {
#ifdef __EMSCRIPTEN__
    gpu_static_buffer_synced_ = ImGui_ImplWGPU_AllocateStaticFlameBuffer(0);
#endif
    return;
  }

  const StaticGpuUploadBounds bounds = GetStaticGpuUploadBounds();

#ifdef __EMSCRIPTEN__
  gpu_static_buffer_synced_ = ImGui_ImplWGPU_AllocateStaticFlameBuffer(max_cap);
  if (!gpu_static_buffer_synced_) {
    return;
  }
  constexpr size_t kStaticGpuUploadChunkInstances = 65536;
  struct PendingTierOffset {
    LevelMipLevel* mip = nullptr;
    uint32_t relative_offset = 0;
  };
  std::vector<PendingTierOffset> pending_tiers;
  std::vector<CachedGpuFlameInstance> upload_scratch;
  upload_scratch.reserve(
      std::min<size_t>(max_cap, kStaticGpuUploadChunkInstances));

  bool upload_failed = false;
  auto flush_chunk = [&]() {
    if (upload_scratch.empty()) {
      pending_tiers.clear();
      return;
    }
    const uint32_t base_offset = ImGui_ImplWGPU_AppendStaticFlameInstances(
        reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
            upload_scratch.data()),
        static_cast<uint32_t>(upload_scratch.size()));
    if (base_offset != UINT32_MAX) {
      for (const PendingTierOffset& entry : pending_tiers) {
        entry.mip->gpu_instance_offset = base_offset + entry.relative_offset;
      }
      uploaded_gpu_flame_instances_count_ += upload_scratch.size();
    } else {
      upload_failed = true;
    }
    upload_scratch.clear();
    pending_tiers.clear();
  };
#else
  // NOMUTANTS(SBR): Preallocation hint to avoid O(L * N) reallocations.
  gpu_flame_instances_.reserve(max_cap);
  bool upload_failed = false;
#endif

  size_t staged_total = 0;
  for (size_t lvl = 0; lvl < bounds.num_levels && !upload_failed; ++lvl) {
    LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    if (!pyr.has_pyramid) {
      continue;
    }
    for (LevelMipLevel& mip : pyr.levels) {
      if (mip.tiles.empty() || staged_total >= bounds.max_static ||
          mip.tiles.size() > bounds.max_static - staged_total) {
        continue;
      }
#ifdef __EMSCRIPTEN__
      if (!upload_scratch.empty() && upload_scratch.size() + mip.tiles.size() >
                                         kStaticGpuUploadChunkInstances) {
        flush_chunk();
        if (upload_failed) {
          break;
        }
      }
      pending_tiers.push_back(
          {.mip = &mip,
           .relative_offset = static_cast<uint32_t>(upload_scratch.size())});
      AppendMipTileInstances(mip.tiles, upload_scratch);
#else
      mip.gpu_instance_offset = static_cast<uint32_t>(staged_total);
      AppendMipTileInstances(mip.tiles, gpu_flame_instances_);
#endif
      staged_total += mip.tiles.size();
    }
  }
#ifdef __EMSCRIPTEN__
  if (!upload_failed) {
    flush_chunk();
  }
#else
  uploaded_gpu_flame_instances_count_ = gpu_flame_instances_.size();
#endif
}

bool Timeline::IsGpuFlameBatchingAvailable() const {
  if (force_gpu_flame_batch_mode_for_test_) {
    return true;
  }
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_IsFlameBatchingAvailable();
#else
  return false;
#endif
}

void Timeline::AddGpuFlameBatch(ImDrawList* absl_nullable draw_list,
                                const GpuFlameBatch& batch) {
  if (!draw_list || batch.instance_count == 0) {
    return;
  }
  emitted_gpu_flame_batches_.push_back(batch);
#ifdef __EMSCRIPTEN__
  ImGui_ImplWGPU_AddFlameBatch(draw_list,
                               ImGui_ImplWGPU_FlameBatchParams{
                                   .first_instance = batch.first_instance,
                                   .instance_count = batch.instance_count,
                                   .visible_start_us = batch.visible_start_us,
                                   .px_per_us = batch.px_per_us,
                                   .screen_x_offset = batch.screen_x_offset,
                                   .timeline_width = batch.timeline_width,
                                   .y_top = batch.y_top,
                                   .y_bottom = batch.y_bottom,
                                   .min_width_px = batch.min_width_px,
                                   .padding_right_px = batch.padding_right_px,
                                   .alpha_multiplier = batch.alpha_multiplier,
                                   .is_dynamic = batch.is_dynamic,
                               });
#endif
}

void Timeline::CompactTimelineDataToMipOverview(
    std::optional<size_t> precomputed_retained_bytes) {
  CompactTimelineDataToMipOverviewInternal(
      EffectiveMaxUncompactedOverviewEntries(),
      OverviewCompactionMode::kLiveOverview, precomputed_retained_bytes);
}

bool Timeline::CompactTimelineDataToMipOverviewInternal(
    size_t entry_budget, OverviewCompactionMode mode,
    std::optional<size_t> precomputed_retained_bytes) {
  // Only compact downsampled overviews (`is_compacted_` or forced overview/
  // stash compaction) when incremental refetching is enabled. Full-resolution
  // loads retain all raw events in memory so zoom-in does not lose
  // non-dominant events.
  if (!incremental_fetch_enabled_ ||
      (mode == OverviewCompactionMode::kLiveOverview && !is_compacted_)) {
    return false;
  }
  if (HasRawEventsCompactedLevels()) {
    return false;
  }
  const size_t old_n = timeline_data_.total_events();
  // Retain all raw events when both entry count and estimated retained entry
  // bytes fit within the uncompacted memory budget. Non-live callers
  // (`kMarkFullOverview`, `kStashSnapshot`) already verified `budget.exceeds`,
  // so only `kLiveOverview` reaches the early return below.
  const OverviewBudgetCheck budget =
      CheckUncompactedOverviewBudget(entry_budget, precomputed_retained_bytes);
  if (!budget.exceeds) {
    is_compacted_ = false;
    window_at_full_resolution_ = true;
    return false;
  }

  // When compaction is triggered by the retained-byte budget (including when
  // both entry and byte budgets are exceeded), compact all eligible levels to
  // reclaim memory. Otherwise reserve up to half of `entry_budget` (capped at
  // `kMaxProtectedExpandedRawEntries`) for raw rects on visible expanded tracks
  // so sparse visible tracks avoid snapping to coarse MIP tiles when collapsed
  // tracks push the overview over budget.
  size_t protected_raw_allowance = 0;
  if (old_n > entry_budget && max_uncompacted_overview_bytes_ > 0 &&
      entry_budget >= 2) {
    const size_t retained_bytes = budget.retained_bytes.has_value()
                                      ? *budget.retained_bytes
                                      : EstimateRetainedEntryBytes();
    if (retained_bytes <= max_uncompacted_overview_bytes_) {
      protected_raw_allowance =
          std::min(kMaxProtectedExpandedRawEntries, entry_budget / 2);
    }
  }

  const bool had_contiguous = timeline_data_.HasContiguousLevelOrder();
  CompactionKeptEntries kept = CollectCompactionKeptEntries(
      timeline_data_, level_mip_pyramids_, group_visible_,
      protected_raw_allowance, selected_event_index_, matching_event_indices_,
      old_n, had_contiguous);
  if (kept.kept_bits.size() >= old_n && protected_raw_allowance > 0) {
    // Protecting visible expanded levels dropped zero entries (for example,
    // when short uncompactable levels push `old_n` over budget). Retry without
    // protection so the overview still compacts and overview stashing observes
    // compacted levels.
    kept = CollectCompactionKeptEntries(
        timeline_data_, level_mip_pyramids_, group_visible_,
        /*protected_raw_allowance=*/0, selected_event_index_,
        matching_event_indices_, old_n, had_contiguous);
  }
  if (kept.kept_bits.size() >= old_n) {
    return false;
  }

  const CompactionIndexRemapper remapper =
      CompactionIndexRemapper::Build(&kept.kept_bits, old_n);
  CompactDenseAndPackedColumns(timeline_data_, entry_colors_, kept.kept_bits,
                               old_n, remapper.new_n);
  CompactSparseMetadataAndRuns(timeline_data_, remapper);
  CompactGroupCompactNames(timeline_data_, kept.kept_bits, old_n,
                           remapper.new_n);
  RebuildCompactedLevelOffsets(timeline_data_, remapper, had_contiguous);
  RemapMipPyramidsAfterCompaction(timeline_data_, remapper,
                                  kept.level_compacted, level_mip_pyramids_);
  if (absl::c_any_of(kept.level_compacted, [](uint8_t c) { return c != 0; })) {
    gpu_mip_upload_dirty_ = true;
  }

  // Remap selection directly without clearing `saved_selection_state_`, which
  // `ReleaseTimelineEntriesPreservingStateInternal()` populates before invoking
  // stash compaction (`kStashSnapshot`).
  const int old_selected = selected_event_index_;
  selected_event_index_ = remapper.MapOldToNew(selected_event_index_);
  event_index_to_scroll_to_ = remapper.MapOldToNew(event_index_to_scroll_to_);
  bool dependencies_changed = false;
  if (dependencies_.event_index >= 0) {
    if (selected_event_index_ >= 0 &&
        dependencies_.event_index == old_selected) {
      const bool event_index_changed =
          dependencies_.event_index != selected_event_index_;
      const size_t prev_producers = dependencies_.producer_indices.size();
      const size_t prev_consumers = dependencies_.consumer_indices.size();
      dependencies_.event_index = selected_event_index_;
      RemapEventIndexList(remapper, dependencies_.producer_indices);
      RemapEventIndexList(remapper, dependencies_.consumer_indices);
      dependencies_changed =
          event_index_changed ||
          dependencies_.producer_indices.size() != prev_producers ||
          dependencies_.consumer_indices.size() != prev_consumers;
    } else {
      dependencies_ = {};
      dependencies_changed = true;
    }
  }
  RemapEntryBitset(remapper, selected_event_indices_);
  RemapEntryBitset(remapper, matching_event_indices_);

  for (SearchResult& result : search_results_) {
    result.loaded_index = remapper.MapOldToNew(result.loaded_index);
  }
  timeline_data_.RebuildLevelToGroupIndex();
  if (mode != OverviewCompactionMode::kStashSnapshot) {
    is_compacted_ = true;
    full_trace_loaded_ = false;
    window_at_full_resolution_ = false;
    if (dependencies_changed) {
      EmitSelectedEventDependencies();
    }
  }
  return true;
}

void Timeline::BuildProcessUtilizationPyramids() {
  process_utilization_pyramids_.clear();
  if (timeline_data_.total_events() == 0) {
    return;
  }

  for (size_t group_index = 0; group_index < timeline_data_.groups.size();
       ++group_index) {
    const Group& group = timeline_data_.groups[group_index];
    if (group.nesting_level != kProcessNestingLevel ||
        group.type != Group::Type::kFlame) {
      continue;
    }

    const int process_end_level =
        internal::GetProcessEndLevel(timeline_data_, group_index);

    std::optional<ProcessUtilizationPyramid> process_pyramid =
        BuildProcessUtilizationPyramidForRange(group.start_level,
                                               process_end_level);
    if (process_pyramid.has_value()) {
      process_pyramid->group_index = static_cast<int>(group_index);
      process_utilization_pyramids_.push_back(*std::move(process_pyramid));
    }
  }
}

std::optional<Timeline::ProcessUtilizationPyramid>
Timeline::BuildProcessUtilizationPyramidForRange(int proc_start,
                                                 int proc_end) const {
  if (proc_end <= proc_start) return std::nullopt;

  const size_t total_events = timeline_data_.total_events();
  Microseconds proc_min_ts = std::numeric_limits<Microseconds>::max();
  Microseconds proc_max_ts = std::numeric_limits<Microseconds>::lowest();
  size_t proc_event_count = 0;

  for (int lvl = proc_start; lvl < proc_end; ++lvl) {
    const LevelEventsView events = timeline_data_.LevelEvents(lvl);
    if (events.empty()) continue;
    proc_event_count += events.size();
    const int first_idx = events[0];
    if (first_idx >= 0 && static_cast<size_t>(first_idx) < total_events) {
      proc_min_ts =
          std::min(proc_min_ts, timeline_data_.EntryStartUs(first_idx));
    }
    for (size_t k = 0; k < events.size(); ++k) {
      const int idx = events[k];
      if (idx >= 0 && static_cast<size_t>(idx) < total_events) {
        proc_max_ts =
            std::max(proc_max_ts, timeline_data_.EntryStartUs(idx) +
                                      timeline_data_.EntryTotalUs(idx));
      }
    }
  }

  if (proc_event_count < kMinEventsForProcessUtilizationPyramid ||
      proc_max_ts <= proc_min_ts) {
    return std::nullopt;
  }

  ProcessUtilizationPyramid proc_pyr;
  proc_pyr.start_level = proc_start;
  proc_pyr.end_level = proc_end;
  const Microseconds proc_span = proc_max_ts - proc_min_ts;

  for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
    PopulateProcessUtilizationMipLevel(proc_start, proc_end, proc_min_ts,
                                       proc_span, kMipBinCounts[m],
                                       proc_pyr.levels[m]);
  }
  return proc_pyr;
}

void Timeline::PopulateProcessUtilizationMipLevel(
    int proc_start, int proc_end, Microseconds proc_min_ts,
    Microseconds proc_span, int num_bins, ProcessUtilizationMip& pmip) const {
  if (num_bins <= 0) return;
  const Microseconds bin_w = proc_span / static_cast<double>(num_bins);
  if (bin_w <= 0.0) return;
  const double inv_bin_w = 1.0 / bin_w;

  pmip.min_ts = proc_min_ts;
  pmip.bin_width_us = bin_w;
  pmip.occupied_us_bins.assign(num_bins, 0.0f);

  const size_t total_events = timeline_data_.total_events();
  const double max_bin_idx = static_cast<double>(num_bins - 1);

  for (int lvl = proc_start; lvl < proc_end; ++lvl) {
    const LevelEventsView events = timeline_data_.LevelEvents(lvl);
    for (size_t k = 0; k < events.size(); ++k) {
      const int idx = events[k];
      if (idx < 0 || static_cast<size_t>(idx) >= total_events) continue;
      const Microseconds s = timeline_data_.EntryStartUs(idx);
      const Microseconds d = timeline_data_.EntryTotalUs(idx);
      if (d <= 0.0) continue;
      const Microseconds e = s + d;
      const int b0 = static_cast<int>(std::clamp(
          std::floor((s - proc_min_ts) * inv_bin_w), 0.0, max_bin_idx));
      const int b1 = static_cast<int>(std::clamp(
          std::ceil((e - proc_min_ts) * inv_bin_w - 1e-9), 0.0, max_bin_idx));
      if (b0 == b1) {
        pmip.occupied_us_bins[b0] += static_cast<float>(d);
        continue;
      }
      for (int b = b0; b <= b1; ++b) {
        const Microseconds bs = proc_min_ts + b * bin_w;
        const Microseconds ov = std::min(e, bs + bin_w) - std::max(s, bs);
        if (ov > 0.0) {
          pmip.occupied_us_bins[b] += static_cast<float>(ov);
        }
      }
    }
  }
}

bool Timeline::UpdateHoveredTile(int dom_idx, Microseconds min_start,
                                 Microseconds max_end, const ImVec2& pos,
                                 Pixel timeline_width, double px_per_time_unit,
                                 Pixel mouse_x,
                                 HoveredTileState& hovered) const {
  Pixel left = TimeToScreenX(min_start, pos.x, px_per_time_unit);
  Pixel right = TimeToScreenX(max_end, pos.x, px_per_time_unit);
  if (right < left) std::swap(left, right);
  right = std::max(right, left + kEventMinimumDrawWidth);
  left = std::max(left, pos.x);
  right = std::min(right, pos.x + timeline_width);
  if (right > left && mouse_x >= left && mouse_x <= right) {
    hovered.dom_idx = dom_idx;
    hovered.left = left;
    hovered.right = right;
    return true;
  }
  return false;
}

bool Timeline::CanGallopLevel(int global_level, LevelEventsView events) const {
  if (!events.is_contiguous() || !timeline_data_.all_levels_start_sorted ||
      global_level < 0 ||
      static_cast<size_t>(global_level) >= timeline_data_.level_stats.size() ||
      static_cast<size_t>(global_level) >= level_mip_pyramids_.size() ||
      !timeline_data_.level_stats[global_level].non_overlapping) {
    return false;
  }
  const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
  return pyramid.raw_prefix_max_ends.empty() && !pyramid.has_instant_events;
}

size_t Timeline::GallopSubpixelRunEnd(size_t base, size_t start_k, size_t upper,
                                      Microseconds col_limit,
                                      Microseconds subpixel_limit) const {
  size_t k = start_k;
  size_t step = 1;
  while (step < upper - k) {
    const size_t probe_idx = base + k + step;
    if (!(timeline_data_.EntryStartUs(probe_idx) < col_limit) ||
        !(timeline_data_.EntryTotalUs(probe_idx) < subpixel_limit)) {
      break;
    }
    k += step;
    // NOMUTANTS(AOR): Exponential galloping stride on instant-free monotonic
    // non-overlapping levels; binary search finishes the overshoot bracket.
    step <<= 1;
  }
  size_t lo = k;
  size_t hi = k + std::min(step, upper - k);
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    const size_t probe_idx = base + mid;
    if (timeline_data_.EntryStartUs(probe_idx) < col_limit &&
        timeline_data_.EntryTotalUs(probe_idx) < subpixel_limit) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

uint32_t Timeline::AppendDynamicGpuFlameInstances(
    absl::Span<const CachedGpuFlameInstance> instances) {
  DCHECK(!instances.empty());
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_AppendDynamicFlameInstances(
      reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(instances.data()),
      instances.size());
#else
  if (dynamic_flame_test_offset_ >= max_dynamic_gpu_flame_instances_for_test_ ||
      instances.size() > max_dynamic_gpu_flame_instances_for_test_ -
                             dynamic_flame_test_offset_) {
    return UINT32_MAX;
  }
  const uint32_t first_inst = dynamic_flame_test_offset_;
  dynamic_flame_test_offset_ += static_cast<uint32_t>(instances.size());
  return first_inst;
#endif
}

Timeline::DynamicGpuHoveredEvent Timeline::CollectDynamicGpuLevelInstances(
    const DynamicGpuLevelDrawRequest& request, Pixel y_top, Pixel y_bottom) {
  const size_t visible_count = request.events.size();
  dynamic_raw_scratch_.clear();
  // NOMUTANTS(SBR): Capacity hint only; emitted instances are unchanged.
  dynamic_raw_scratch_.reserve(
      ComputeDynamicRawScratchReserveCap(visible_count, request.max.x));
  dynamic_instant_scratch_.clear();
  dynamic_text_scratch_.clear();

  const double subpixel_limit = 0.5 / request.px_per_time_unit;
  const size_t total_events = timeline_data_.total_events();
  const internal::EventColorLookup color_lookup(
      timeline_data_, entry_colors_, cached_trace_colors_version_, palette_);
  const bool is_contiguous = request.events.is_contiguous();
  const size_t base = is_contiguous ? request.events.start_index() : 0;
  const bool can_gallop = CanGallopLevel(request.global_level, request.events);

  const ImVec2 mouse_pos = ImGui::GetMousePos();
  const bool row_hovered_y = mouse_pos.y >= y_top && mouse_pos.y <= y_bottom;
  HoveredTileState hovered;
  size_t hovered_overlay_insert_index = 0;

  for (size_t k = 0; k < visible_count; ++k) {
    const int event_index = request.events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const Microseconds end = start + dur;
    if (!(end >= request.visible_start_time &&
          start <= request.visible_end_time)) {
      continue;
    }
    const bool is_instant = dur <= 1e-06;
    if (is_instant || event_index == selected_event_index_) {
      dynamic_instant_scratch_.push_back(event_index);
      continue;
    }

    if (row_hovered_y &&
        UpdateHoveredTile(event_index, start, end, request.pos, request.max.x,
                          request.px_per_time_unit, mouse_pos.x, hovered)) {
      hovered_overlay_insert_index = dynamic_instant_scratch_.size();
    }

    if (dur * request.px_per_time_unit >= kMinTextWidth) {
      dynamic_text_scratch_.push_back(event_index);
    }

    if (dur < subpixel_limit) {
      const double pending_start = start;
      double pending_end = end;
      const uint32_t pending_color = color_lookup(request.group, event_index);
      const Microseconds col_limit = pending_start + subpixel_limit;

      if (can_gallop) {
        size_t upper = visible_count;
        if (selected_event_index_ >= 0 &&
            static_cast<size_t>(selected_event_index_) > base + k) {
          upper = std::min(upper,
                           static_cast<size_t>(selected_event_index_) - base);
        }
        k = GallopSubpixelRunEnd(base, k, upper, col_limit, subpixel_limit);
        const size_t last_idx = base + k;
        pending_end =
            std::max(pending_end, timeline_data_.EntryStartUs(last_idx) +
                                      timeline_data_.EntryTotalUs(last_idx));
      } else {
        while (k + 1 < visible_count) {
          const int probe_idx = request.events[k + 1];
          if (probe_idx < 0 || static_cast<size_t>(probe_idx) >= total_events ||
              probe_idx == selected_event_index_) {
            break;
          }
          const Microseconds probe_start =
              timeline_data_.EntryStartUs(probe_idx);
          if (!(probe_start >= pending_start && probe_start < col_limit)) {
            break;
          }
          const Microseconds probe_dur = timeline_data_.EntryTotalUs(probe_idx);
          if (!(probe_dur > 1e-06 && probe_dur < subpixel_limit)) {
            break;
          }
          pending_end = std::max(pending_end, probe_start + probe_dur);
          ++k;
        }
      }
      dynamic_raw_scratch_.push_back(
          MakeGpuFlameInstance(pending_start, pending_end, pending_color));
    } else {
      dynamic_raw_scratch_.push_back(MakeGpuFlameInstance(
          start, end, color_lookup(request.group, event_index)));
    }
  }
  return {.event_index = hovered.dom_idx,
          .overlay_insert_index = hovered_overlay_insert_index};
}

void Timeline::DrawDynamicGpuBackgroundLabels(
    const DynamicGpuLevelDrawRequest& request, int hovered_idx) {
  const auto make_event_rect = [this, &request](Microseconds start,
                                                Microseconds end) {
    return CalculateEventRect(start, end, request.pos.x, request.pos.y,
                              request.px_per_time_unit, request.level_in_group,
                              request.max.x, request.event_height,
                              request.padding_bottom);
  };
  for (size_t t = 0; t < dynamic_text_scratch_.size(); ++t) {
    const int event_index = dynamic_text_scratch_[t];
    if (hovered_idx == event_index) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds end = start + timeline_data_.EntryTotalUs(event_index);
    EventRect rect = make_event_rect(start, end);
    if (t + 1 < dynamic_text_scratch_.size()) {
      const int next_idx = dynamic_text_scratch_[t + 1];
      const Microseconds next_start = timeline_data_.EntryStartUs(next_idx);
      const Microseconds next_end =
          next_start + timeline_data_.EntryTotalUs(next_idx);
      const EventRect next_rect = make_event_rect(next_start, next_end);
      if (next_rect.left <= rect.left && next_rect.right >= rect.right) {
        continue;
      }
      if (next_rect.left > rect.left && next_rect.left < rect.right) {
        rect.right = next_rect.left;
      }
    }
    if (rect.right - rect.left >= kMinTextWidth) {
      DrawEventTextOnly(event_index, rect, request.draw_list, request.group);
    }
  }
}

void Timeline::DrawDynamicGpuEventOverlays(
    const DynamicGpuLevelDrawRequest& request,
    const DynamicGpuHoveredEvent& hovered) {
  const auto make_event_rect = [this, &request](Microseconds start,
                                                Microseconds end) {
    return CalculateEventRect(start, end, request.pos.x, request.pos.y,
                              request.px_per_time_unit, request.level_in_group,
                              request.max.x, request.event_height,
                              request.padding_bottom);
  };
  auto draw_hovered_event = [&]() {
    const Microseconds s = timeline_data_.EntryStartUs(hovered.event_index);
    const Microseconds e =
        s + ClampNonNegativeDuration(
                timeline_data_.EntryTotalUs(hovered.event_index));
    DrawEvent(request.group_index, hovered.event_index, make_event_rect(s, e),
              request.draw_list);
  };

  bool hovered_drawn = false;
  const int initial_selected_event_index = selected_event_index_;
  Pixel last_instant_px_col = -std::numeric_limits<Pixel>::infinity();
  for (size_t i = 0; i < dynamic_instant_scratch_.size(); ++i) {
    if (hovered.event_index >= 0 && !hovered_drawn &&
        i == hovered.overlay_insert_index) {
      draw_hovered_event();
      hovered_drawn = true;
    }
    const int event_index = dynamic_instant_scratch_[i];
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const Microseconds end = start + dur;
    const bool is_instant = dur <= 1e-06;
    if (is_instant) {
      const Pixel px_col = std::floor(
          TimeToScreenX(start, request.pos.x, request.px_per_time_unit));
      if (event_index != initial_selected_event_index &&
          event_index != selected_event_index_ &&
          px_col == last_instant_px_col) {
        continue;
      }
      last_instant_px_col = px_col;
    }
    DrawEvent(request.group_index, event_index, make_event_rect(start, end),
              request.draw_list);
  }

  if (hovered.event_index >= 0 && !hovered_drawn) {
    draw_hovered_event();
  }
}

bool Timeline::TryDrawDynamicGpuEventsForLevel(
    const DynamicGpuLevelDrawRequest& request) {
  if (request.events.empty() || request.px_per_time_unit <= 0.0 ||
      !IsGpuFlameBatchingAvailable()) {
    return false;
  }

  const Pixel y_top =
      request.pos.y +
      request.level_in_group * (request.event_height + request.padding_bottom);
  const Pixel y_bottom = y_top + request.event_height;
  const DynamicGpuHoveredEvent hovered =
      CollectDynamicGpuLevelInstances(request, y_top, y_bottom);

  if (!dynamic_raw_scratch_.empty()) {
    const uint32_t first_inst =
        AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
    if (first_inst == UINT32_MAX) {
      return false;
    }
    AddGpuFlameBatch(
        request.draw_list,
        GpuFlameBatch{
            .first_instance = first_inst,
            .instance_count =
                static_cast<uint32_t>(dynamic_raw_scratch_.size()),
            .visible_start_us = request.visible_start_time,
            .px_per_us = static_cast<float>(request.px_per_time_unit),
            .screen_x_offset = request.pos.x,
            .timeline_width = request.max.x,
            .y_top = y_top,
            .y_bottom = y_bottom,
            .min_width_px = kEventMinimumDrawWidth,
            .padding_right_px = kEventPaddingRight,
            .alpha_multiplier = 1.0f,
            .is_dynamic = true,
        });
  }

  DrawDynamicGpuBackgroundLabels(request, hovered.event_index);
  DrawDynamicGpuEventOverlays(request, hovered);
  return true;
}

bool Timeline::TryDrawDynamicGpuPreviewForLevel(
    int global_level, LevelEventsView visible_events,
    const Group* absl_nullable group, Microseconds visible_start,
    Microseconds visible_end, double px_per_time_unit, const ImVec2& pos,
    Pixel group_height, ImDrawList* absl_nullable draw_list,
    const internal::EventColorLookup& color_lookup) {
  if (px_per_time_unit <= 0.0 || visible_events.empty() ||
      !IsGpuFlameBatchingAvailable()) {
    return false;
  }
  dynamic_raw_scratch_.clear();
  // NOMUTANTS(SBR): Capacity hint only; emitted preview instances are
  // unchanged.
  dynamic_raw_scratch_.reserve(ComputeDynamicRawScratchReserveCap(
      visible_events.size(), current_timeline_width_));

  const size_t total_events = timeline_data_.total_events();
  const double subpixel_limit = 0.5 / px_per_time_unit;
  const bool can_gallop = CanGallopLevel(global_level, visible_events);
  const size_t base = can_gallop ? visible_events.start_index() : 0;
  double pending_start = -1.0;
  double pending_end = -1.0;
  uint32_t pending_color = 0;
  bool has_pending = false;

  auto append_inst = [&](double s_val, double e_val, uint32_t c) {
    dynamic_raw_scratch_.push_back(MakeGpuFlameInstance(s_val, e_val, c));
  };

  for (size_t k = 0; k < visible_events.size(); ++k) {
    const int event_index = visible_events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      continue;
    }
    const double s = timeline_data_.EntryStartUs(event_index);
    const double dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const double e = s + dur;
    if (!(e > visible_start && s < visible_end && dur > 1e-06)) {
      continue;
    }
    if (dur < subpixel_limit) {
      if (can_gallop) {
        const size_t run_end_k = GallopSubpixelRunEnd(
            base, k, visible_events.size(),
            std::min(s + subpixel_limit, visible_end), subpixel_limit);
        const size_t last_idx = base + run_end_k;
        const double run_end =
            std::max(e, timeline_data_.EntryStartUs(last_idx) +
                            timeline_data_.EntryTotalUs(last_idx));
        append_inst(s, run_end, color_lookup(group, event_index));
        k = run_end_k;
        continue;
      }
      if (has_pending && s >= pending_start &&
          s < pending_start + subpixel_limit) {
        pending_end = std::max(pending_end, e);
        continue;
      }
      if (has_pending) {
        append_inst(pending_start, pending_end, pending_color);
      }
      pending_start = s;
      pending_end = e;
      pending_color = color_lookup(group, event_index);
      has_pending = true;
      continue;
    }
    if (has_pending) {
      append_inst(pending_start, pending_end, pending_color);
      has_pending = false;
    }
    append_inst(s, e, color_lookup(group, event_index));
  }
  if (has_pending) {
    append_inst(pending_start, pending_end, pending_color);
  }

  if (dynamic_raw_scratch_.empty()) {
    return true;
  }
  const uint32_t first_inst =
      AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
  if (first_inst == UINT32_MAX) {
    return false;
  }
  AddGpuFlameBatch(
      draw_list,
      GpuFlameBatch{
          .first_instance = first_inst,
          .instance_count = static_cast<uint32_t>(dynamic_raw_scratch_.size()),
          .visible_start_us = visible_start,
          .px_per_us = static_cast<float>(px_per_time_unit),
          .screen_x_offset = pos.x,
          .timeline_width = current_timeline_width_,
          .y_top = pos.y,
          .y_bottom = pos.y + group_height,
          .min_width_px = kEventMinimumDrawWidth,
          .padding_right_px = 0.0f,
          .alpha_multiplier = kGroupPreviewOpacity,
          .is_dynamic = true,
      });
  return true;
}

}  // namespace traceviewer
