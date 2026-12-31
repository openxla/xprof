#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer::internal {

// Releases `container`'s backing allocation by swapping with an empty instance.
template <typename Container>
void ReleaseContainer(Container& container) {
  Container().swap(container);
}

// Returns true if `group` is an `XLA Ops` track.
inline bool IsXlaOpsGroup(const Group* absl_nullable group) {
  return group != nullptr && group->name == kXlaOps;
}

// Resolves a 3-tone semantic op-category color for `name`, falling back to
// `OpCategory::kOther` when `name` is absent from `op_name_to_category`.
inline ImU32 ResolveOpCategoryColor(
    absl::string_view name,
    const absl::flat_hash_map<std::string, OpCategory>& op_name_to_category,
    const ColorPalette& palette) {
  const auto it = op_name_to_category.find(name);
  const OpCategory category =
      it != op_name_to_category.end() ? it->second : OpCategory::kOther;
  return palette.GetOpCategoryColor(category, name);
}

// Optional op-category color cache and lookup table for `XLA Ops` tracks.
// Referenced containers must outlive any `EventColorLookup` built from this.
struct OpCategoryColorContext {
  const std::vector<ImU32>* absl_nullable xla_ops_entry_colors = nullptr;
  const absl::flat_hash_map<std::string, OpCategory>* absl_nullable
      op_name_to_category = nullptr;
  bool active = false;
  bool version_matches = true;
};

// Short-lived helper that resolves event colors from the version-checked cache
// with fallback to name hashing (or semantic op-category lookup on `XLA Ops`
// tracks when active). Referenced `data`, `entry_colors`, `op_category`, and
// `palette` storage must outlive this helper.
struct EventColorLookup {
  const FlameChartTimelineData& data;
  const ColorPalette& palette;
  const ImU32* absl_nullable colors_data = nullptr;
  size_t colors_size = 0;
  const ImU32* absl_nullable xla_ops_colors_data = nullptr;
  size_t xla_ops_colors_size = 0;
  const absl::flat_hash_map<std::string, OpCategory>* absl_nullable
      op_name_to_category = nullptr;
  absl::Span<const ImU32> trace_colors;
  bool use_cached_interned_colors = false;
  bool use_cached_direct_colors = false;
  bool op_category_active = false;
  bool op_category_colors_match = true;

  EventColorLookup(
      const FlameChartTimelineData& data ABSL_ATTRIBUTE_LIFETIME_BOUND,
      const std::vector<ImU32>& entry_colors ABSL_ATTRIBUTE_LIFETIME_BOUND,
      uint64_t cached_trace_colors_version,
      const ColorPalette& palette ABSL_ATTRIBUTE_LIFETIME_BOUND,
      OpCategoryColorContext op_category = {})
      : data(data),
        palette(palette),
        colors_data(entry_colors.data()),
        colors_size(entry_colors.size()),
        xla_ops_colors_data(op_category.xla_ops_entry_colors != nullptr
                                ? op_category.xla_ops_entry_colors->data()
                                : nullptr),
        xla_ops_colors_size(op_category.xla_ops_entry_colors != nullptr
                                ? op_category.xla_ops_entry_colors->size()
                                : 0),
        op_name_to_category(op_category.op_name_to_category),
        trace_colors(palette.GetTraceColors()),
        use_cached_interned_colors(cached_trace_colors_version ==
                                       palette.GetTraceVersion() &&
                                   !data.interned_string_pool.empty()),
        use_cached_direct_colors(cached_trace_colors_version ==
                                     palette.GetTraceVersion() &&
                                 data.interned_string_pool.empty()),
        op_category_active(op_category.active &&
                           op_category.op_name_to_category != nullptr),
        op_category_colors_match(op_category.version_matches) {}

  ImU32 operator()(const Group* absl_nullable group, int event_index) const {
    if (ABSL_PREDICT_FALSE(event_index < 0)) {
      return (op_category_active && IsXlaOpsGroup(group))
                 ? palette.GetOpCategoryColor(OpCategory::kOther, "")
                 : GetColorForId("", trace_colors);
    }
    const size_t idx = static_cast<size_t>(event_index);
    if (op_category_active && group == nullptr) {
      group = data.FindGroupForLevel(data.GetEntryLevelSafe(idx));
    }
    const bool use_op_category =
        op_category_active && IsXlaOpsGroup(group);
    if (use_op_category) {
      if (ABSL_PREDICT_TRUE(use_cached_interned_colors &&
                            op_category_colors_match)) {
        const uint32_t name_idx = data.EntryNameId(*group, idx);
        if (ABSL_PREDICT_TRUE(name_idx < xla_ops_colors_size)) {
          return xla_ops_colors_data[name_idx];
        }
      } else if (use_cached_direct_colors && op_category_colors_match &&
                 idx < xla_ops_colors_size) {
        return xla_ops_colors_data[idx];
      }
      const absl::string_view name = data.GetEntryName(*group, idx);
      return ResolveOpCategoryColor(name, *op_name_to_category, palette);
    }
    if (ABSL_PREDICT_TRUE(use_cached_interned_colors)) {
      const uint32_t name_idx = (group != nullptr)
                                    ? data.EntryNameId(*group, idx)
                                    : data.EntryNameId(idx);
      if (ABSL_PREDICT_TRUE(name_idx < colors_size)) {
        return colors_data[name_idx];
      }
    } else if (use_cached_direct_colors && idx < colors_size) {
      return colors_data[idx];
    }
    const absl::string_view name = (group != nullptr)
                                       ? data.GetEntryName(*group, idx)
                                       : data.GetEntryName(idx);
    return GetColorForId(name, trace_colors);
  }
};

// Returns true if `group` can be expanded and collapsed (i.e. it is a flame
// group with child tracks or spanning more than one level), given
// `next_group_start_level`.
inline bool IsGroupExpandable(const Group& group, int next_group_start_level) {
  return group.type == Group::Type::kFlame &&
         (group.has_children || next_group_start_level - group.start_level > 1);
}

// Returns the exclusive end level of the process group at `process_index`,
// clamped to `data.total_levels()`.
inline int GetProcessEndLevel(const FlameChartTimelineData& data,
                              size_t process_index) {
  const int num_levels = data.total_levels();
  const int process_nesting_level = data.groups[process_index].nesting_level;
  for (size_t next_index = process_index + 1; next_index < data.groups.size();
       ++next_index) {
    if (data.groups[next_index].nesting_level <= process_nesting_level) {
      return std::min(data.groups[next_index].start_level, num_levels);
    }
  }
  return num_levels;
}

// Clamps a floating-point bin coordinate into `[0, num_bins - 1]` before
// converting to `int`, preventing signed overflow UB and WASM
// `i32.trunc_f64_s` traps on NaN or out-of-range timestamps.
inline int ClampBinIndex(double raw_bin, int num_bins) {
  if (num_bins <= 1 || std::isnan(raw_bin) || raw_bin <= 0.0) {
    return 0;
  }
  const double max_bin = static_cast<double>(num_bins - 1);
  if (raw_bin >= max_bin) {
    return num_bins - 1;
  }
  return static_cast<int>(raw_bin);
}

inline uint64_t ReadInlineRelPs(const uint32_t* lo_ptr, const uint16_t* hi_ptr,
                                size_t k) {
  return (static_cast<uint64_t>(hi_ptr[k]) << 32) | lo_ptr[k];
}

inline size_t NextOverflowFreePageEnd(
    size_t idx, size_t from_j, uint32_t page_end_idx,
    absl::Span<const PackedUint48Column::OverflowEntry> start_ov,
    absl::Span<const EscapeCodedPsColumn::OverflowEntry> dur_ov,
    const PackedUint48Column::OverflowEntry*& it_s,
    const EscapeCodedPsColumn::OverflowEntry*& it_d) {
  const uint32_t min_idx = static_cast<uint32_t>(idx + from_j);
  while (it_s != start_ov.end() && it_s->index < min_idx) ++it_s;
  while (it_d != dur_ov.end() && it_d->index < min_idx) ++it_d;
  uint32_t next_ov = page_end_idx;
  if (it_s != start_ov.end() && it_s->index < next_ov) next_ov = it_s->index;
  if (it_d != dur_ov.end() && it_d->index < next_ov) next_ov = it_d->index;
  return static_cast<size_t>(next_ov - idx);
}

inline uint64_t ReadEventRelPs(
    const uint32_t* lo_ptr, const uint16_t* hi_ptr, size_t j, uint32_t cur_idx,
    absl::Span<const PackedUint48Column::OverflowEntry> start_ov,
    const PackedUint48Column::OverflowEntry*& it_s) {
  uint64_t rel_ps = ReadInlineRelPs(lo_ptr, hi_ptr, j);
  if (ABSL_PREDICT_FALSE(rel_ps == PackedUint48Column::kEscapeSentinel)) {
    while (it_s != start_ov.end() && it_s->index < cur_idx) ++it_s;
    if (it_s != start_ov.end() && it_s->index == cur_idx) {
      rel_ps = it_s->rel_ps;
      ++it_s;
    }
  }
  return rel_ps;
}

inline uint64_t ReadEventDurPs(
    const uint32_t* dur_ptr, size_t j, uint32_t cur_idx,
    absl::Span<const EscapeCodedPsColumn::OverflowEntry> dur_ov,
    const EscapeCodedPsColumn::OverflowEntry*& it_d) {
  const uint32_t dur_raw = dur_ptr[j];
  uint64_t dur_ps = dur_raw;
  if (ABSL_PREDICT_FALSE(dur_raw == EscapeCodedPsColumn::kEscapeSentinel)) {
    while (it_d != dur_ov.end() && it_d->index < cur_idx) ++it_d;
    if (it_d != dur_ov.end() && it_d->index == cur_idx) {
      dur_ps = it_d->duration_ps;
      ++it_d;
    }
  }
  return dur_ps;
}

inline bool CanUseCompactGroupNames(const FlameChartTimelineData& data,
                                    const Group* lvl_group,
                                    bool trace_colors_match,
                                    absl::Span<const ImU32> entry_colors) {
  return trace_colors_match && data.entry_name_indices.empty() &&
         !data.interned_string_pool.empty() && !entry_colors.empty() &&
         lvl_group != nullptr && lvl_group->type == Group::Type::kFlame &&
         !lvl_group->has_children && lvl_group->child_indices.empty() &&
         (!lvl_group->local_name_ids.empty() || lvl_group->wide_name_ids) &&
         lvl_group->start_level >= 0 &&
         static_cast<size_t>(lvl_group->start_level) <
             data.level_offsets.size();
}

// Half-open tile index slice `[first, last)` within a MIP tile span.
struct TileSliceRange {
  size_t first = 0;
  size_t last = 0;
};

// Controls whether tiles with `max_end == visible_start_time` are included or
// skipped by `FindVisibleTileRange`.
enum class TileStartBoundary {
  kInclusive,
  kExclusive,
};

// Returns the half-open slice `[first, last)` of tiles potentially overlapping
// `[visible_start_time, visible_end_time]` using `prefix_max_ends` when
// non-monotonic. `start_boundary` controls whether tiles with
// `max_end == visible_start_time` are included (`kInclusive`, default) or
// skipped (`kExclusive`).
inline TileSliceRange FindVisibleTileRange(
    absl::Span<const Timeline::LevelMipTile> tiles,
    Microseconds visible_start_time, Microseconds visible_end_time,
    absl::Span<const Microseconds> prefix_max_ends = {},
    TileStartBoundary start_boundary = TileStartBoundary::kInclusive) {
  const bool include_start_equal =
      (start_boundary == TileStartBoundary::kInclusive);
  size_t first = 0;
  if (!prefix_max_ends.empty() && prefix_max_ends.size() == tiles.size()) {
    const absl::Span<const Microseconds>::const_iterator tf_it =
        include_start_equal
            ? std::lower_bound(prefix_max_ends.begin(), prefix_max_ends.end(),
                               visible_start_time)
            : std::upper_bound(prefix_max_ends.begin(), prefix_max_ends.end(),
                               visible_start_time);
    first = static_cast<size_t>(tf_it - prefix_max_ends.begin());
  } else {
    const absl::Span<const Timeline::LevelMipTile>::const_iterator tf_it =
        std::lower_bound(
            tiles.begin(), tiles.end(), visible_start_time,
            [include_start_equal](const Timeline::LevelMipTile& tile,
                                  Microseconds time) {
              return include_start_equal ? (tile.max_end < time)
                                         : (tile.max_end <= time);
            });
    first = static_cast<size_t>(tf_it - tiles.begin());
  }
  const absl::Span<const Timeline::LevelMipTile> tail = tiles.subspan(first);
  const absl::Span<const Timeline::LevelMipTile>::const_iterator tl_it =
      std::upper_bound(
          tail.begin(), tail.end(), visible_end_time,
          [](Microseconds time, const Timeline::LevelMipTile& tile) {
            return time < tile.min_start;
          });
  return TileSliceRange{
      .first = first,
      .last = first + static_cast<size_t>(tl_it - tail.begin()),
  };
}

// Overload for `LevelMipLevel`, sharing the `kInclusive` default.
inline TileSliceRange FindVisibleTileRange(
    const Timeline::LevelMipLevel& mip, Microseconds visible_start_time,
    Microseconds visible_end_time,
    TileStartBoundary start_boundary = TileStartBoundary::kInclusive) {
  return FindVisibleTileRange(mip.tiles, visible_start_time, visible_end_time,
                              mip.prefix_max_ends, start_boundary);
}

}  // namespace traceviewer::internal

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_
