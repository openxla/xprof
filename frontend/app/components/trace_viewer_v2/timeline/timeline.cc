#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/counter_colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/fonts/fonts.h"
#include "frontend/app/components/trace_viewer_v2/helper/clipboard.h"
#include "frontend/app/components/trace_viewer_v2/helper/counter_formatter.h"
#include "frontend/app/components/trace_viewer_v2/helper/time_formatter.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/draw_helpers.h"
#include "frontend/app/components/trace_viewer_v2/timeline/motion.h"
#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_hlo_dependencies.h"
#include "frontend/app/components/trace_viewer_v2/timeline/track_order.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

#ifdef __EMSCRIPTEN__
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#endif

namespace traceviewer {
namespace {

template <typename Container>
void ReleaseContainer(Container& container) {
  Container().swap(container);
}

void StripLeadingPercent(std::string& name) {
  if (absl::StartsWith(name, "%")) {
    name.erase(0, 1);
  }
}

struct LevelTimeBounds {
  Microseconds min_start_ts = std::numeric_limits<Microseconds>::max();
  Microseconds max_end_ts = std::numeric_limits<Microseconds>::lowest();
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
    const Microseconds s = data.EntryStartUs(idx);
    const Microseconds e = s + ClampNonNegativeDuration(data.EntryTotalUs(idx));
    if (s < bounds.min_start_ts) bounds.min_start_ts = s;
    if (!(e >= bounds.max_end_ts)) {
      non_monotonic = true;
    } else {
      bounds.max_end_ts = e;
    }
  }
  if (!non_monotonic) {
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

std::vector<Timeline::LevelMipTile>::const_iterator
FindFirstVisibleTileIterator(const Timeline::LevelMipLevel& mip,
                             Microseconds min_end_time, bool include_equal) {
  if (!mip.prefix_max_ends.empty() &&
      mip.prefix_max_ends.size() == mip.tiles.size()) {
    const auto it =
        include_equal
            ? std::lower_bound(mip.prefix_max_ends.begin(),
                               mip.prefix_max_ends.end(), min_end_time)
            : std::upper_bound(mip.prefix_max_ends.begin(),
                               mip.prefix_max_ends.end(), min_end_time);
    return mip.tiles.begin() +
           static_cast<ptrdiff_t>(it - mip.prefix_max_ends.begin());
  }
  return std::lower_bound(
      mip.tiles.begin(), mip.tiles.end(), min_end_time,
      [include_equal](const Timeline::LevelMipTile& tile, Microseconds time) {
        return include_equal ? (tile.max_end < time) : (tile.max_end <= time);
      });
}

using FallbackKey = std::tuple<ProcessId, ThreadId, absl::string_view>;

struct FallbackCandidate {
  Microseconds start_us = 0.0;
  Microseconds dur_us = 0.0;
  int index = -1;
};

struct FallbackMap {
  bool use_level_binary_search = false;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                      absl::InlinedVector<int, 4>>
      pid_tid_levels;
  absl::flat_hash_map<absl::string_view, absl::InlinedVector<uint32_t, 1>>
      wanted_name_ids;
  absl::flat_hash_map<FallbackKey, std::vector<FallbackCandidate>> buckets;
};

// Orders timestamps with a strict weak ordering that places NaN last so
// std::sort stays well-defined when trace data contains NaN start times.
bool LessTimestampNaNLast(Microseconds a, Microseconds b) {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan != b_nan) {
    return b_nan;
  }
  if (a_nan) {
    return false;
  }
  return a < b;
}

EventId GetEventIdFromData(const FlameChartTimelineData& timeline_data,
                           int event_index) {
  if (event_index >= 0 &&
      static_cast<size_t>(event_index) < timeline_data.entry_event_ids.size()) {
    return timeline_data.entry_event_ids[event_index];
  }
  if (event_index >= 0 &&
      static_cast<size_t>(event_index) < timeline_data.total_events()) {
    const size_t idx = static_cast<size_t>(event_index);
    const Microseconds start = timeline_data.EntryStartUs(idx);
    const Microseconds dur = timeline_data.EntryTotalUs(idx);
    if (!std::isfinite(start) || !std::isfinite(dur)) {
      return 0;
    }
    return GenerateEventId(timeline_data.GetEntryName(idx), start, dur);
  }
  return 0;
}

// Invokes `fn` for each FlowLine associated with `event_index`, supporting
// packed numeric flow ranges, numeric-to-string fallback, and legacy
// `flow_ids_by_event_id`.
void ForEachFlowLineForEvent(const FlameChartTimelineData& data,
                             int event_index,
                             absl::FunctionRef<void(const FlowLine&)> fn) {
  if (event_index < 0) return;
  const absl::flat_hash_map<int, uint64_t>::const_iterator it_idx =
      data.flow_ids_by_event_index.find(event_index);
  if (it_idx != data.flow_ids_by_event_index.end()) {
    if (const auto it_range =
            data.flow_line_ranges_by_flow_id.find(it_idx->second);
        it_range != data.flow_line_ranges_by_flow_id.end()) {
      const size_t end = std::min(static_cast<size_t>(it_range->second.end),
                                  data.flow_lines.size());
      for (size_t i = it_range->second.begin; i < end; ++i) {
        fn(data.flow_lines[i]);
      }
      return;
    }
  }
  if (!data.flow_ids_by_event_id.empty()) {
    const size_t u_idx = static_cast<size_t>(event_index);
    if (u_idx < data.total_events() || u_idx < data.entry_event_ids.size()) {
      const EventId event_id = GetEventIdFromData(data, event_index);
      const auto it_ids = data.flow_ids_by_event_id.find(event_id);
      if (it_ids != data.flow_ids_by_event_id.end()) {
        for (const std::string& flow_id : it_ids->second) {
          const auto lines_it = data.flow_lines_by_flow_id.find(flow_id);
          if (lines_it == data.flow_lines_by_flow_id.end()) continue;
          for (const FlowLine& flow : lines_it->second) {
            fn(flow);
          }
        }
        return;
      }
    }
  }
  if (it_idx != data.flow_ids_by_event_index.end() &&
      !data.flow_lines_by_flow_id.empty()) {
    const absl::AlphaNum flow_id_num(it_idx->second);
    if (const auto lines_it =
            data.flow_lines_by_flow_id.find(flow_id_num.Piece());
        lines_it != data.flow_lines_by_flow_id.end()) {
      for (const FlowLine& flow : lines_it->second) {
        fn(flow);
      }
    }
  }
}

absl::flat_hash_set<absl::string_view> CollectUniqueWantedNames(
    const absl::flat_hash_set<FallbackKey>& wanted_keys) {
  absl::flat_hash_set<absl::string_view> unique_wanted_names;
  unique_wanted_names.reserve(wanted_keys.size());
  for (const auto& [key_pid, key_tid, key_name] : wanted_keys) {
    unique_wanted_names.insert(key_name);
  }
  return unique_wanted_names;
}

FallbackMap BuildLevelBinarySearchFallbackMap(
    const FlameChartTimelineData& timeline_data,
    const absl::flat_hash_set<FallbackKey>& wanted_keys) {
  FallbackMap fallback_map;
  fallback_map.use_level_binary_search = true;
  const absl::flat_hash_set<absl::string_view> unique_wanted_names =
      CollectUniqueWantedNames(wanted_keys);
  absl::flat_hash_set<std::pair<ProcessId, ThreadId>> wanted_pid_tids;
  wanted_pid_tids.reserve(wanted_keys.size());
  for (const auto& [key_pid, key_tid, key_name] : wanted_keys) {
    wanted_pid_tids.insert({key_pid, key_tid});
  }
  fallback_map.wanted_name_ids.reserve(unique_wanted_names.size());
  const size_t pool_size = timeline_data.interned_string_pool.size();
  for (size_t id = 0; id < pool_size; ++id) {
    const absl::string_view pool_str = timeline_data.interned_string_pool[id];
    if (unique_wanted_names.contains(pool_str)) {
      fallback_map.wanted_name_ids[pool_str].push_back(
          static_cast<uint32_t>(id));
    }
  }
  fallback_map.pid_tid_levels.reserve(wanted_pid_tids.size());
  const int num_levels = timeline_data.total_levels();
  for (int level = 0; level < num_levels; ++level) {
    const Group* const grp = timeline_data.FindGroupForLevel(level);
    const ProcessId pid = grp != nullptr ? grp->pid : 0;
    const ThreadId tid = grp != nullptr ? grp->tid : 0;
    if (wanted_pid_tids.contains({pid, tid})) {
      fallback_map.pid_tid_levels[{pid, tid}].push_back(level);
    }
  }
  return fallback_map;
}

EntryBitset BuildWantedNameBitset(
    const FlameChartTimelineData& timeline_data,
    const absl::flat_hash_set<FallbackKey>& wanted_keys) {
  const absl::flat_hash_set<absl::string_view> unique_wanted_names =
      CollectUniqueWantedNames(wanted_keys);
  const size_t pool_size = timeline_data.interned_string_pool.size();
  EntryBitset global_wanted_bits;
  global_wanted_bits.ResizeZeroed(pool_size);
  for (size_t id = 0; id < pool_size; ++id) {
    if (unique_wanted_names.contains(timeline_data.interned_string_pool[id])) {
      global_wanted_bits.InsertReserved(id);
    }
  }
  return global_wanted_bits;
}

void PushFallbackCandidate(FallbackMap& fallback_map,
                           const FlameChartTimelineData& timeline_data,
                           const FallbackKey& key, size_t idx) {
  const Microseconds start_us = timeline_data.EntryStartUs(idx);
  const Microseconds dur_us = timeline_data.EntryTotalUs(idx);
  if (!std::isfinite(start_us) || !std::isfinite(dur_us)) {
    return;
  }
  fallback_map.buckets[key].push_back(FallbackCandidate{
      .start_us = start_us,
      .dur_us = dur_us,
      .index = static_cast<int>(idx),
  });
}

void SortFallbackBuckets(FallbackMap& map) {
  for (auto& [key, bucket] : map.buckets) {
    absl::c_sort(bucket,
                 [](const FallbackCandidate& a, const FallbackCandidate& b) {
                   return std::tie(a.start_us, a.index) <
                          std::tie(b.start_us, b.index);
                 });
  }
}

void BuildLevelOrderedFallbackBuckets(
    const FlameChartTimelineData& timeline_data,
    const absl::flat_hash_set<FallbackKey>& wanted_keys,
    bool use_name_id_bitset, const EntryBitset& global_wanted_bits,
    FallbackMap& fallback_map) {
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                      absl::flat_hash_set<absl::string_view>>
      wanted_names;
  wanted_names.reserve(wanted_keys.size());
  for (const auto& [key_pid, key_tid, key_name] : wanted_keys) {
    wanted_names[{key_pid, key_tid}].insert(key_name);
  }
  const size_t total_events = timeline_data.total_events();
  const int num_levels = timeline_data.total_levels();
  for (int level = 0; level < num_levels; ++level) {
    const Group* const grp = timeline_data.FindGroupForLevel(level);
    const ProcessId pid = grp != nullptr ? grp->pid : 0;
    const ThreadId tid = grp != nullptr ? grp->tid : 0;
    const auto names_it = wanted_names.find({pid, tid});
    if (names_it == wanted_names.end()) {
      continue;
    }
    const absl::flat_hash_set<absl::string_view>& allowed_names =
        names_it->second;
    const LevelEventsView events = timeline_data.LevelEvents(level);
    for (size_t k = 0; k < events.size(); ++k) {
      const int i = events[k];
      if (i < 0 || static_cast<size_t>(i) >= total_events) continue;
      const size_t idx = static_cast<size_t>(i);
      absl::string_view name;
      if (use_name_id_bitset) {
        const uint32_t glob_id = (grp != nullptr)
                                     ? timeline_data.EntryNameId(*grp, idx)
                                     : timeline_data.EntryNameId(idx);
        if (!global_wanted_bits.ContainsIndex(glob_id)) {
          continue;
        }
        name = timeline_data.interned_string_pool[glob_id];
      } else {
        name = (grp != nullptr) ? timeline_data.GetEntryName(*grp, idx)
                                : timeline_data.GetEntryName(idx);
      }
      if (allowed_names.contains(name)) {
        PushFallbackCandidate(fallback_map, timeline_data,
                              FallbackKey(pid, tid, name), idx);
      }
    }
  }
}

FallbackMap BuildFallbackMap(
    const FlameChartTimelineData& timeline_data,
    const absl::flat_hash_set<FallbackKey>& wanted_keys) {
  FallbackMap fallback_map;
  if (wanted_keys.empty()) {
    return fallback_map;
  }
  const int num_loaded = static_cast<int>(timeline_data.total_events());
  const int num_levels = timeline_data.total_levels();
  const bool use_name_id_bitset = !timeline_data.interned_string_pool.empty() &&
                                  timeline_data.entry_names.empty();

  if (use_name_id_bitset && num_levels > 0 &&
      timeline_data.HasPackedColumns() &&
      timeline_data.HasContiguousLevelOrder() &&
      timeline_data.all_levels_start_sorted) {
    return BuildLevelBinarySearchFallbackMap(timeline_data, wanted_keys);
  }

  fallback_map.buckets.reserve(wanted_keys.size());
  const EntryBitset global_wanted_bits =
      use_name_id_bitset ? BuildWantedNameBitset(timeline_data, wanted_keys)
                         : EntryBitset();

  if (num_levels > 0 &&
      (timeline_data.HasContiguousLevelOrder() ||
       static_cast<int>(timeline_data.level_event_indices.size()) ==
           num_loaded)) {
    BuildLevelOrderedFallbackBuckets(timeline_data, wanted_keys,
                                     use_name_id_bitset, global_wanted_bits,
                                     fallback_map);
    SortFallbackBuckets(fallback_map);
    return fallback_map;
  }

  for (int i = 0; i < num_loaded; ++i) {
    const size_t idx = static_cast<size_t>(i);
    if (use_name_id_bitset &&
        !global_wanted_bits.ContainsIndex(timeline_data.EntryNameId(idx))) {
      continue;
    }
    ProcessId loaded_pid = 0;
    ThreadId loaded_tid = 0;
    const Group* const grp =
        timeline_data.FindGroupForLevel(timeline_data.GetEntryLevelSafe(idx));
    if (grp != nullptr) {
      loaded_pid = grp->pid;
      loaded_tid = grp->tid;
    }
    const absl::string_view loaded_name =
        (grp != nullptr) ? timeline_data.GetEntryName(*grp, idx)
                         : timeline_data.GetEntryName(idx);
    const FallbackKey key(loaded_pid, loaded_tid, loaded_name);
    if (wanted_keys.contains(key)) {
      PushFallbackCandidate(fallback_map, timeline_data, key, idx);
    }
  }
  SortFallbackBuckets(fallback_map);
  return fallback_map;
}

int FindFallbackMatchedIndex(const FallbackMap& fallback_map,
                             const FlameChartTimelineData& timeline_data,
                             ProcessId pid, ThreadId tid,
                             absl::string_view name, Microseconds start_time,
                             Microseconds duration,
                             absl::string_view target_group_name = "") {
  if (!std::isfinite(start_time) || !std::isfinite(duration)) {
    return -1;
  }
  if (fallback_map.use_level_binary_search) {
    const auto name_it = fallback_map.wanted_name_ids.find(name);
    if (name_it == fallback_map.wanted_name_ids.end()) {
      return -1;
    }
    const auto lvl_it = fallback_map.pid_tid_levels.find({pid, tid});
    if (lvl_it == fallback_map.pid_tid_levels.end()) {
      return -1;
    }
    const Microseconds min_start = start_time - 1.0;
    const Microseconds max_start = start_time + 1.0;
    for (const int level : lvl_it->second) {
      if (level < 0 || static_cast<size_t>(level + 1) >=
                           timeline_data.level_offsets.size()) {
        continue;
      }
      const Group* grp = timeline_data.FindGroupForLevel(level);
      if (!target_group_name.empty() &&
          (grp == nullptr || grp->name != target_group_name)) {
        continue;
      }
      const LevelEventsView events = timeline_data.LevelEvents(level);
      const size_t first = events.PartitionPoint([&](int idx) {
        return timeline_data.EntryStartUs(idx) < min_start;
      });
      for (size_t k = first; k < events.size(); ++k) {
        const size_t idx = static_cast<size_t>(events[k]);
        const Microseconds s = timeline_data.EntryStartUs(idx);
        if (s > max_start) {
          break;
        }
        if (!(std::abs(s - start_time) < 1.0 &&
              std::abs(timeline_data.EntryTotalUs(idx) - duration) < 1.0)) {
          continue;
        }
        const uint32_t glob_id = (grp != nullptr)
                                     ? timeline_data.EntryNameId(*grp, idx)
                                     : timeline_data.EntryNameId(idx);
        if (absl::c_linear_search(name_it->second, glob_id)) {
          return static_cast<int>(idx);
        }
      }
    }
    return -1;
  }

  const auto bucket_it = fallback_map.buckets.find(FallbackKey(pid, tid, name));
  if (bucket_it == fallback_map.buckets.end()) {
    return -1;
  }
  const std::vector<FallbackCandidate>& bucket = bucket_it->second;
  const Microseconds min_start = start_time - 1.0;
  const Microseconds max_start = start_time + 1.0;
  std::vector<FallbackCandidate>::const_iterator it = absl::c_lower_bound(
      bucket, min_start, [](const FallbackCandidate& c, Microseconds bound) {
        return c.start_us < bound;
      });
  int best_index = -1;
  for (; it != bucket.end() && it->start_us <= max_start; ++it) {
    if (!(std::abs(it->start_us - start_time) < 1.0 &&
          std::abs(it->dur_us - duration) < 1.0)) {
      continue;
    }
    if (!target_group_name.empty()) {
      const Group* grp = timeline_data.FindGroupForLevel(
          timeline_data.GetEntryLevelSafe(static_cast<size_t>(it->index)));
      if (grp == nullptr || grp->name != target_group_name) {
        continue;
      }
    }
    if (best_index == -1 || it->index < best_index) {
      best_index = it->index;
    }
  }
  return best_index;
}

void ApplySnappingToEdge(Microseconds time, Microseconds threshold,
                         const std::vector<Microseconds>& candidates,
                         Microseconds& best_diff, Microseconds& snapped_edge,
                         bool& snapped) {
  auto it =
      std::lower_bound(candidates.begin(), candidates.end(), time - threshold);
  for (; it != candidates.end() && *it <= time + threshold; ++it) {
    Microseconds diff = std::abs(time - *it);
    if (diff < best_diff) {
      best_diff = diff;
      snapped_edge = *it;
      snapped = true;
    }
  }
}
// Calculates a speed multiplier for continuous actions like panning and
// zooming. Applies hold-duration acceleration only when `acceleration_enabled`
// is true, and scales by `shift_factor` whenever the Shift modifier is held.
float GetSpeedMultiplier(const ImGuiIO& io, ImGuiKey key, float shift_factor,
                         bool acceleration_enabled) {
  float multiplier = 1.0f;

  if (acceleration_enabled) {
    const float down_duration = ImGui::GetKeyData(key)->DownDuration;
    if (down_duration >= kAccelerateThreshold) {
      const float accelerated_time = down_duration - kAccelerateThreshold;
      multiplier +=
          std::min(accelerated_time * kAccelerateRate, kMaxAccelerateFactor);
    }
  }

  if (io.KeyShift) {
    multiplier *= shift_factor;
  }

  return multiplier;
}

// Extracts process sort indices from metadata events in search results.
absl::flat_hash_map<ProcessId, uint32_t> GetProcessSortIndices(
    const ParsedTraceEvents& search_results) {
  absl::flat_hash_map<ProcessId, uint32_t> process_sort_indices;
  for (const TraceEvent& event : search_results.flame_events) {
    if (event.ph == Phase::kMetadata && event.name == kProcessSortIndex) {
      if (const auto it = event.args.find(kSortIndex); it != event.args.end()) {
        double sort_index_double;
        if (absl::SimpleAtod(it->second, &sort_index_double)) {
          process_sort_indices[event.pid] =
              static_cast<uint32_t>(sort_index_double);
        }
      }
    }
  }
  return process_sort_indices;
}

// Returns `color` with its alpha channel multiplied by `opacity` in [0, 1].
ImU32 WithOpacity(ImU32 color, float opacity) {
  const float alpha = static_cast<float>((color >> IM_COL32_A_SHIFT) & 0xFF);
  const ImU32 new_alpha =
      static_cast<ImU32>(std::clamp(alpha * opacity, 0.0f, 255.0f) + 0.5f);
  return (color & ~IM_COL32_A_MASK) | (new_alpha << IM_COL32_A_SHIFT);
}

// Linearly interpolates between two colors, channel by channel (including
// alpha). `t` = 0 returns `from` and `t` = 1 returns `to`.
ImU32 MixColors(ImU32 from, ImU32 to, float t) {
  auto channel = [&](int shift) {
    const float a = static_cast<float>((from >> shift) & 0xFF);
    const float b = static_cast<float>((to >> shift) & 0xFF);
    return static_cast<ImU32>(std::clamp(a + (b - a) * t, 0.0f, 255.0f) + 0.5f)
           << shift;
  };
  return channel(IM_COL32_R_SHIFT) | channel(IM_COL32_G_SHIFT) |
         channel(IM_COL32_B_SHIFT) | channel(IM_COL32_A_SHIFT);
}

// Returns the top of a color-coded counter bar whose value is at `y`: on a
// whole pixel, so the outline is equally thick on every bar, and at least 1px
// above the baseline `y_base`, so a bar at the minimum value stays visible.
Pixel SnapCounterBarTop(Pixel y, Pixel y_base) {
  return std::min(std::round(y), y_base - 1.0f);
}

// Draws the sample-and-hold bars of a counter track, from left to right, down
// to the baseline `y_base`. Without `colors`, the bars are solid
// `kCounterTrackColor`. With `colors`, they form a color-coded area chart: each
// bar is filled with a vertical gradient anchored to the track (so the bars
// form one continuous area) and outlined along its top, and the outline steps
// vertically between adjacent bars.
class CounterBarPainter {
 public:
  CounterBarPainter(ImDrawList* absl_nonnull draw_list,
                    const CounterTrackColors* absl_nullable colors,
                    Pixel y_base, Pixel height)
      : draw_list_(draw_list),
        colors_(colors),
        y_base_(y_base),
        height_(height) {}

  // Draws the bar [x1, x2) from `y` down to the baseline.
  void DrawBar(Pixel x1, Pixel x2, Pixel y) {
    if (colors_ == nullptr) {
      draw_list_->AddRectFilled(ImVec2(x1, y), ImVec2(x2, y_base_),
                                kCounterTrackColor);
      return;
    }
    y = SnapCounterBarTop(y, y_base_);
    const ImU32 top_color =
        MixColors(colors_->fill_bottom, colors_->fill_top,
                  std::clamp((y_base_ - y) / height_, 0.0f, 1.0f));
    draw_list_->AddRectFilledMultiColor(
        ImVec2(x1, y), ImVec2(x2, y_base_), top_color, top_color,
        colors_->fill_bottom, colors_->fill_bottom);
    draw_list_->AddRectFilled(
        ImVec2(x1, y),
        ImVec2(x2, std::min(y + kCounterStrokeThickness, y_base_)),
        colors_->stroke);
    if (x1 <= outline_right_ + 1.0f && y != outline_top_) {
      DrawOutlineStep(x1, y);
    }
    outline_right_ = x2;
    outline_top_ = y;
  }

 private:
  // Joins the outline of the previous bar to that of a bar starting at `x`
  // with its top at `y`.
  void DrawOutlineStep(Pixel x, Pixel y) {
    const Pixel half_thickness = kCounterStrokeThickness * 0.5f;
    draw_list_->AddRectFilled(
        ImVec2(x - half_thickness, std::min(y, outline_top_)),
        ImVec2(x + half_thickness,
               std::min(std::max(y, outline_top_) + kCounterStrokeThickness,
                        y_base_)),
        colors_->stroke);
  }

  ImDrawList* absl_nonnull draw_list_;
  const CounterTrackColors* absl_nullable colors_;
  Pixel y_base_;
  Pixel height_;
  // The right edge and the top of the last bar drawn with an outline.
  Pixel outline_right_ = -std::numeric_limits<Pixel>::infinity();
  Pixel outline_top_ = 0.0f;
};

// Draws a vertical "drop shadow": a gradient from `opacity` black at `top` to
// transparent at `top + height`, spanning [left, right). This mimics a CSS
// `box-shadow` cast downwards by an element whose bottom edge is at `top`.
void DrawDropShadow(ImDrawList* draw_list, Pixel left, Pixel right, Pixel top,
                    Pixel height, float opacity) {
  const ImU32 top_color = WithOpacity(kBlackColor, opacity);
  const ImU32 bottom_color = WithOpacity(kBlackColor, 0.0f);
  draw_list->AddRectFilledMultiColor(ImVec2(left, top),
                                     ImVec2(right, top + height), top_color,
                                     top_color, bottom_color, bottom_color);
}

// Draws a rounded "pill" highlight inset inside the row [min, max], the hover
// style of modern sidebars.
void DrawRowPill(ImDrawList* draw_list, const ImVec2& min, const ImVec2& max,
                 ImU32 color) {
  // Edges sit on pixel centers, so the anti-aliased fringe ImGui adds around
  // rounded shapes (+/- 0.5px) falls on pixel boundaries and never straddles a
  // pixel center. This keeps the rasterized edge identical across machines.
  const ImVec2 pill_min(std::floor(min.x + kTrackRowPillInsetX) + 0.5f,
                        std::floor(min.y + kTrackRowPillInsetY) + 0.5f);
  const ImVec2 pill_max(std::ceil(max.x - kTrackRowPillInsetX) - 0.5f,
                        std::ceil(max.y - kTrackRowPillInsetY) - 0.5f);
  if (pill_max.x <= pill_min.x || pill_max.y <= pill_min.y) return;
  draw_list->AddRectFilled(pill_min, pill_max, color, kTrackRowPillRounding);
}

// Draws `text` in upper case with extra letter spacing (CSS `letter-spacing`),
// the style used for small section labels. Returns the drawn width. Draws one
// glyph at a time to avoid allocating an upper-cased copy every frame.
Pixel DrawSpacedUppercaseText(ImDrawList* draw_list, ImFont* font,
                              absl::string_view text, const ImVec2& pos,
                              ImU32 color) {
  ImGui::PushFont(font);
  Pixel x = pos.x;
  for (size_t i = 0; i < text.size(); ++i) {
    const char glyph[2] = {absl::ascii_toupper(text[i]), '\0'};
    draw_list->AddText(ImVec2(x, pos.y), color, glyph, glyph + 1);
    x += ImGui::CalcTextSize(glyph, glyph + 1).x;
    if (i + 1 < text.size()) x += kSectionLabelLetterSpacing;
  }
  ImGui::PopFont();
  return x - pos.x;
}

// Shows `text` in a tooltip styled like a modern floating card: rounded
// corners, comfortable padding and a hairline border.
void ShowCardTooltip(absl::string_view text) {
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, kCardTooltipRounding);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, kCardTooltipPadding);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
  ImGui::SetTooltip("%.*s", static_cast<int>(text.size()), text.data());
  ImGui::PopStyleVar(3);
}

// Draws a stroked chevron centered at `center`, rotated by `openness` in
// [0, 1]: 0 points right (collapsed), 1 points down (expanded), and values in
// between rotate smoothly. `size` is the length of the chevron's open side.
void DrawChevron(ImDrawList* draw_list, const ImVec2& center, Pixel size,
                 float openness, ImU32 color) {
  const Pixel half = size * 0.5f;
  const Pixel depth = size * 0.25f;
  // The down-pointing chevron, rotated by -90 degrees when fully collapsed.
  const float angle = -(1.0f - std::clamp(openness, 0.0f, 1.0f)) * IM_PI * 0.5f;
  const float cos_a = std::cos(angle);
  const float sin_a = std::sin(angle);
  const ImVec2 down[3] = {ImVec2(-half, -depth), ImVec2(0.0f, depth),
                          ImVec2(half, -depth)};
  ImVec2 points[3];
  for (int i = 0; i < 3; ++i) {
    points[i] = ImVec2(center.x + down[i].x * cos_a - down[i].y * sin_a,
                       center.y + down[i].x * sin_a + down[i].y * cos_a);
  }
  draw_list->AddPolyline(points, 3, color, ImDrawFlags_None,
                         kTrackChevronThickness);
}

// Draws the expand/collapse chevron of a label row. Collapsed rows draw it at
// full strength inside a small rounded "button" so their state stands out at a
// glance; expanded rows draw a quieter chevron. `openness` (see DrawChevron)
// cross-fades between the two looks while the chevron rotates, and
// `hover_emphasis` in [0, 1] brightens it.
void DrawExpandChevron(ImDrawList* draw_list, const ImVec2& center,
                       float openness, float hover_emphasis,
                       ImU32 foreground_color) {
  const float collapsedness = 1.0f - std::clamp(openness, 0.0f, 1.0f);
  if (collapsedness > 0.0f) {
    // Edges on pixel centers keep the anti-aliased fringe deterministic.
    const Pixel half = kTrackChevronButtonSize * 0.5f;
    const float button_opacity = kTrackCollapsedChevronButtonOpacity +
                                 (kTrackCollapsedChevronButtonHoverOpacity -
                                  kTrackCollapsedChevronButtonOpacity) *
                                     hover_emphasis;
    draw_list->AddRectFilled(
        ImVec2(std::floor(center.x - half) + 0.5f,
               std::floor(center.y - half) + 0.5f),
        ImVec2(std::floor(center.x + half) + 0.5f,
               std::floor(center.y + half) + 0.5f),
        WithOpacity(foreground_color, button_opacity * collapsedness),
        kTrackChevronButtonRounding);
  }
  const float emphasis = std::max(collapsedness, hover_emphasis);
  DrawChevron(draw_list, center, kTrackChevronSize, openness,
              WithOpacity(foreground_color,
                          kTrackMutedTextOpacity +
                              (1.0f - kTrackMutedTextOpacity) * emphasis));
}

// Returns true if the flame group at `group_index` can be expanded and
// collapsed (i.e. it has child tracks or spans more than one level), using a
// precomputed `next_group_start_level`.
bool IsGroupExpandable(int group_index, const FlameChartTimelineData& data,
                       int next_group_start_level) {
  if (group_index < 0 || group_index >= static_cast<int>(data.groups.size())) {
    return false;
  }
  const Group& group = data.groups[group_index];
  return group.type == Group::Type::kFlame &&
         (group.has_children || next_group_start_level - group.start_level > 1);
}

// Returns true if the flame group at `group_index` can be expanded and
// collapsed (i.e. it has child tracks or spans more than one level).
bool IsGroupExpandable(int group_index, const FlameChartTimelineData& data) {
  return IsGroupExpandable(group_index, data,
                           Timeline::GetNextGroupStartLevel(data, group_index));
}

// Draws a "stack of cards" hint below a collapsed row, between `left` and
// `right`: two short hairlines in the track's accent color, each narrower and
// fainter than the one above, suggesting content folded underneath.
void DrawCollapsedStackHint(ImDrawList* draw_list, Pixel left, Pixel right,
                            Pixel row_bottom, ImU32 accent_color) {
  for (int layer = 0; layer < 2; ++layer) {
    const Pixel inset = kTrackCollapsedStackInset * (layer + 1);
    // Lines sit on pixel centers so each layer stays a crisp 1px line.
    const Pixel y =
        std::floor(row_bottom) + 1.5f + kTrackCollapsedStackSpacing * layer;
    if (right - inset <= left + inset) return;
    draw_list->AddLine(
        ImVec2(left + inset, y), ImVec2(right - inset, y),
        WithOpacity(accent_color, layer == 0
                                      ? kTrackCollapsedStackOpacity
                                      : kTrackCollapsedStackOpacity * 0.5f),
        1.0f);
  }
}

// Returns the line height of `font` without pushing it. The fonts are never
// scaled, so their line height is their size. Falls back to the current font
// if `font` is not loaded.
Pixel FontLineHeight(const ImFont* font) {
  return font != nullptr ? font->LegacySize : ImGui::GetFontSize();
}

// Returns the width of the count chip drawn by `DrawCountChip` for `text`.
Pixel CountChipWidth(absl::string_view text) {
  ImGui::PushFont(traceviewer::fonts::label_small);
  const Pixel width =
      ImGui::CalcTextSize(text.data(), text.data() + text.size()).x +
      2.0f * kTrackCountChipPaddingX;
  ImGui::PopFont();
  return width;
}

// Draws a rounded "pill" containing `text`, right-aligned to `right_x` and
// vertically centered on `center_y`. Returns the pill's left edge.
Pixel DrawCountChip(ImDrawList* draw_list, absl::string_view text,
                    Pixel right_x, Pixel center_y, ImU32 background_color,
                    ImU32 text_color) {
  ImGui::PushFont(traceviewer::fonts::label_small);
  const ImVec2 text_size =
      ImGui::CalcTextSize(text.data(), text.data() + text.size());
  const Pixel width = text_size.x + 2.0f * kTrackCountChipPaddingX;
  const ImVec2 chip_min(right_x - width,
                        center_y - kTrackCountChipHeight * 0.5f);
  const ImVec2 chip_max(right_x, center_y + kTrackCountChipHeight * 0.5f);
  draw_list->AddRectFilled(chip_min, chip_max, background_color,
                           kTrackCountChipHeight * 0.5f);
  draw_list->AddText(ImVec2(chip_min.x + kTrackCountChipPaddingX,
                            std::round(center_y - text_size.y * 0.5f)),
                     text_color, text.data(), text.data() + text.size());
  ImGui::PopFont();
  return chip_min.x;
}

// Draws `text` with the given font and color in the box starting at `pos`,
// truncating it with an ellipsis if it would extend past `max_x`. Returns true
// if the text was truncated.
bool DrawTextWithEllipsis(ImFont* font, absl::string_view text, ImU32 color,
                          const ImVec2& pos, Pixel max_x) {
  ImGui::PushFont(font);
  const char* text_end = text.data() + text.size();
  const ImVec2 text_size = ImGui::CalcTextSize(text.data(), text_end);
  const bool truncated = pos.x + text_size.x > max_x;
  ImGui::PushStyleColor(ImGuiCol_Text, color);
  ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), pos,
                            ImVec2(max_x, pos.y + text_size.y), max_x,
                            text.data(), text_end, &text_size);
  ImGui::PopStyleColor();
  ImGui::PopFont();
  return truncated;
}

// Returns the width reserved on the right side of a label row for
// `button_count` icon buttons (the pin and hide buttons and the drag handle).
Pixel CalculateTrailingButtonsWidth(int button_count) {
  return Timeline::CalculateTrackManagementButtonWidth(button_count);
}

// Returns the fields of `groups` that the order of tracks depends on.
std::vector<TrackNode> MakeTrackNodes(absl::Span<const Group> groups) {
  std::vector<TrackNode> nodes;
  nodes.reserve(groups.size());
  for (const Group& group : groups) {
    nodes.push_back({.nesting_level = group.nesting_level, .name = group.name});
  }
  return nodes;
}

// Draws the state layer of an icon button centered at `center`: a filled
// circle while the button is `pressed`, or one that grows out from the icon as
// the hover `emphasis` in [0, 1] fades in, like a Material state layer.
void DrawIconButtonStateLayer(ImDrawList* draw_list, const ImVec2& center,
                              Pixel radius, bool pressed, float emphasis,
                              ImU32 foreground_color) {
  if (pressed) {
    draw_list->AddCircleFilled(
        center, radius,
        WithOpacity(foreground_color, kIconButtonPressedOpacity),
        /*num_segments=*/24);
  } else if (emphasis > 0.0f) {
    const float scale = kMotionIconRippleStartScale +
                        (1.0f - kMotionIconRippleStartScale) * emphasis;
    draw_list->AddCircleFilled(
        center, radius * scale,
        WithOpacity(foreground_color, kIconButtonHoverOpacity * emphasis),
        /*num_segments=*/24);
  }
}

// The result of `TrackIconButton`.
struct IconButtonState {
  bool clicked = false;
  bool hovered = false;
  // The animated hover emphasis in [0, 1].
  float emphasis = 0.0f;
  ImVec2 center;
};

// Submits a square icon button at the cursor, vertically centered in a row of
// `row_height`, and draws its background: a circular "state layer" while
// hovered (stronger while pressed, as on Material icon buttons) or a faint
// persistent circle while `active` (e.g. the track is pinned). The caller draws
// the icon at the returned center. `tooltip` is shown, card-styled, after the
// standard hover delay.
IconButtonState TrackIconButton(
    const char* id, Pixel row_height, bool active, absl::string_view tooltip,
    ImU32 foreground_color, absl::FunctionRef<float(ImGuiID, bool)> hover_fade,
    Pixel hit_offset_x = 0.0f, std::optional<Pixel> hit_width = std::nullopt,
    bool allow_input = true) {
  IconButtonState state;
  const ImVec2 cursor = ImGui::GetCursorScreenPos();
  const Pixel button_height = std::min(row_height, kTrackIconButtonSize);
  const Pixel top = std::floor(cursor.y + (row_height - button_height) * 0.5f);
  const ImVec2 min(std::floor(cursor.x), top);
  state.center = ImVec2(min.x + kTrackIconButtonSize * 0.5f,
                        std::floor(cursor.y + row_height * 0.5f));
  const ImGuiID item_id = ImGui::GetID(id);
  bool pressed = false;
  if (allow_input) {
    ImGui::SetCursorScreenPos(ImVec2(min.x + hit_offset_x, min.y));
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    const ImVec2 button_size(hit_width.value_or(kTrackIconButtonSize),
                             button_height);
    state.clicked = ImGui::InvisibleButton(id, button_size,
                                           ImGuiButtonFlags_PressedOnClick);
    ImGui::PopItemFlag();
    state.hovered = ImGui::IsItemHovered();
    pressed = ImGui::IsItemActive();
  }
  state.emphasis = hover_fade(item_id, state.hovered);

  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  const Pixel radius = button_height * 0.5f;
  if (active) {
    draw_list->AddCircleFilled(
        state.center, radius,
        WithOpacity(foreground_color, kIconButtonActiveOpacity),
        /*num_segments=*/24);
  }
  DrawIconButtonStateLayer(draw_list, state.center, radius, pressed,
                           state.emphasis, foreground_color);
  if (state.hovered) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
      ShowCardTooltip(tooltip);
    }
  }
  return state;
}

// Returns the color of a track icon button's glyph: full strength while hovered
// or active, muted otherwise.
ImU32 TrackIconColor(const IconButtonState& state, bool active,
                     ImU32 foreground_color) {
  const float emphasis = active ? 1.0f : state.emphasis;
  return WithOpacity(
      foreground_color,
      kTrackMutedTextOpacity + (1.0f - kTrackMutedTextOpacity) * emphasis);
}

// Checks if a group is one of the virtual headers (Hidden or All).
bool IsVirtualHeader(const Group* group) {
  return group->nesting_level == kHeaderNestingLevel &&
         (group->name == kHiddenHeaderName || group->name == kAllHeaderName ||
          group->name == kPinnedHeaderName);
}

// Returns true if the event at `index` (with already-fetched `name`) matches
// `query` by event name or any effective display argument (case-insensitive),
// ignoring synthetic default HLO module entries.
bool MatchesSearchQuery(const FlameChartTimelineData& data, int index,
                        absl::string_view query, absl::string_view name) {
  if (index < 0 || static_cast<size_t>(index) >= data.total_events()) {
    return false;
  }
  if (absl::StrContainsIgnoreCase(name, query)) {
    return true;
  }
  bool matched = false;
  data.ForEachEntryArg(
      static_cast<size_t>(index),
      [&](absl::string_view key, absl::string_view value) {
        if (key == kHloModule && value == kHloModuleDefault) {
          return true;
        }
        if (absl::StrContainsIgnoreCase(key, query) ||
            absl::StrContainsIgnoreCase(value, query)) {
          matched = true;
          return false;
        }
        return true;
      });
  return matched;
}

bool IsSearchableFlameEvent(const TraceEvent& event) {
  return event.ph == Phase::kComplete || event.ph == Phase::kInstant ||
         event.ph == Phase::kInstantDeprecated;
}

// Escapes a string for safe inclusion inside a JSON string literal.
std::string JsonEscapeString(absl::string_view input) {
  std::string escaped;
  escaped.reserve(input.size());
  for (const unsigned char c : input) {
    switch (c) {
      case '"':
        escaped.append("\\\"");
        break;
      case '\\':
        escaped.append("\\\\");
        break;
      case '\b':
        escaped.append("\\b");
        break;
      case '\f':
        escaped.append("\\f");
        break;
      case '\n':
        escaped.append("\\n");
        break;
      case '\r':
        escaped.append("\\r");
        break;
      case '\t':
        escaped.append("\\t");
        break;
      default:
        if (c < 0x20) {
          absl::StrAppendFormat(&escaped, "\\u%04x", c);
        } else {
          escaped.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return escaped;
}

// RAII helper to temporarily apply fonts::body_large if loaded.
class ScopedBodyLargeFont {
 public:
  ScopedBodyLargeFont() : pushed_(fonts::body_large != nullptr) {
    if (pushed_) {
      ImGui::PushFont(fonts::body_large);
    }
  }
  ~ScopedBodyLargeFont() {
    if (pushed_) {
      ImGui::PopFont();
    }
  }

 private:
  const bool pushed_;
};

// Returns the screen Y coordinate of `value` in a counter track spanning
// [y_top, y_top + height] with precomputed `y_ratio`. Values keep a minimum
// height of 1px so that min_value is still visible.
Pixel ComputeCounterValueY(double value, double min_value, Pixel y_top,
                           Pixel height, float y_ratio) {
  const Pixel y_base = y_top + height;
  const Pixel y_min_height = y_base - 1.0f;
  // Non-finite samples or tracks with non-positive range (e.g. constant tracks
  // where min_value == max_value) are drawn at the baseline (1px minimum
  // height) to avoid divide-by-zero producing NaN or Inf.
  if (!std::isfinite(value) || y_ratio <= 0.0f || !std::isfinite(y_ratio)) {
    return y_min_height;
  }
  const Pixel y = static_cast<Pixel>(y_base - (value - min_value) * y_ratio);
  return std::clamp(y, y_top, std::max(y_top, y_min_height));
}

int GetProcessEndLevel(const FlameChartTimelineData& data,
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

// Returns true if `group` is a named leaf non-process flame track (including
// currently empty tracks whose previous height is preserved) whose height
// participates in monotonic high-water-mark tracking.
bool IsObservedLeafFlameGroup(const Group& group) {
  return !group.name.empty() && group.type == Group::Type::kFlame &&
         group.nesting_level != kProcessNestingLevel && !group.has_children;
}

// Canonical sync key paired with whether the source group was a TEC sub-track
// nested under `kTecTracksGroupName`.
struct CanonicalSyncKey {
  GroupKey key;
  bool is_tec_subtrack = false;
};

// If `group` is a sub-track nested under `kTecTracksGroupName`, returns the
// canonical top-level thread `GroupKey` in the owning process.
std::optional<GroupKey> TecSubTrackAsThreadKey(absl::Span<const Group> groups,
                                               const Group& group) {
  if (group.nesting_level != kSubTrackNestingLevel || group.parent_index < 0 ||
      group.parent_index >= static_cast<int>(groups.size()) ||
      groups[group.parent_index].name != kTecTracksGroupName) {
    return std::nullopt;
  }
  const int grandparent_index = groups[group.parent_index].parent_index;
  const absl::string_view process_name =
      (grandparent_index >= 0 &&
       grandparent_index < static_cast<int>(groups.size()))
          ? absl::string_view(groups[grandparent_index].name)
          : absl::string_view();
  return MakeThreadGroupKey(process_name, group.name);
}

// Maps sync TEC tracks (whether direct under a process or nested under
// `kTecTracksGroupName`) onto a single canonical `MakeThreadGroupKey` for
// `ObservedTrackLevels::sync_levels_`.
CanonicalSyncKey ResolveCanonicalSyncObservedKey(absl::Span<const Group> groups,
                                                 size_t group_index) {
  const Group& group = groups[group_index];
  if (!group.is_async && IsTecTrack(group.name)) {
    if (std::optional<GroupKey> thread_key =
            TecSubTrackAsThreadKey(groups, group);
        thread_key.has_value()) {
      return {std::move(*thread_key), /*is_tec_subtrack=*/true};
    }
  }
  return {GetScopedGroupKey(groups, group_index), /*is_tec_subtrack=*/false};
}

// Returns the alternate TEC layout key for a sync leaf TEC flame track:
// `kThreadNestingLevel` <-> `kSubTrackNestingLevel` under `kTecTracksGroupName`
// in the same process, or `std::nullopt` for async tracks, non-TEC tracks, or
// other shapes.
std::optional<GroupKey> MakeAlternateTecGroupKey(absl::Span<const Group> groups,
                                                 size_t group_index,
                                                 const GroupKey& group_key) {
  if (group_index >= groups.size()) {
    return std::nullopt;
  }
  const Group& group = groups[group_index];
  if (!IsObservedLeafFlameGroup(group) || group.is_async ||
      !IsTecTrack(group.name)) {
    return std::nullopt;
  }
  if (group.nesting_level == kThreadNestingLevel) {
    return MakeTecSubTrackKey(group_key.parent_name, group.name);
  }
  return TecSubTrackAsThreadKey(groups, group);
}

struct MonotonicShiftState {
  int old_total_levels = 0;
  int running_shift = 0;
  std::vector<int> level_shift;

  // Expands the current leaf group's level count toward `target_levels` (capped
  // at `kMaxTimelineLevels`) and records the cumulative shift step starting at
  // `original_end_level`. Returns the applied level delta.
  int RecordExpansion(int original_end_level, int current_levels,
                      int target_levels) {
    if (target_levels <= current_levels ||
        old_total_levels >= kMaxTimelineLevels ||
        running_shift >= kMaxTimelineLevels - old_total_levels) {
      return 0;
    }
    const int max_extra_shift =
        (kMaxTimelineLevels - old_total_levels) - running_shift;
    const int64_t requested_delta =
        static_cast<int64_t>(target_levels) - current_levels;
    const int delta =
        static_cast<int>(std::min<int64_t>(requested_delta, max_extra_shift));
    if (delta <= 0) {
      return 0;
    }
    running_shift += delta;
    if (original_end_level >= 0 && original_end_level < old_total_levels) {
      if (level_shift.empty()) {
        level_shift.assign(old_total_levels, 0);
      }
      level_shift[original_end_level] =
          std::max(level_shift[original_end_level], running_shift);
    }
    return delta;
  }

  // Converts sparse per-boundary shift points into a prefix-max table over
  // `[0, old_total_levels)` for O(1) level remapping.
  void Finalize() {
    if (level_shift.empty()) {
      return;
    }
    for (int level = 1; level < old_total_levels; ++level) {
      level_shift[level] = std::max(level_shift[level], level_shift[level - 1]);
    }
  }
};

// Monotonically expands a single leaf flame group at `group_index` in `data` to
// at least its previously observed height (capped at `kMaxTimelineLevels`),
// clears `is_empty` when previously observed, records any shift step at
// `original_end_level`, and updates `observed_levels`.
void ApplyMonotonicLeafGroupHeight(FlameChartTimelineData& data,
                                   size_t group_index, int original_end_level,
                                   MonotonicShiftState& state,
                                   ObservedTrackLevels& observed_levels) {
  Group& group = data.groups[group_index];
  if (!IsObservedLeafFlameGroup(group)) {
    return;
  }

  const int previous_observed_levels =
      observed_levels.GetForGroup(data.groups, group_index);
  if (previous_observed_levels > 0) {
    if (previous_observed_levels > group.level_count) {
      group.level_count += state.RecordExpansion(
          original_end_level, group.level_count, previous_observed_levels);
    }
    group.is_empty = false;
  }

  if (group.is_empty) {
    return;
  }
  observed_levels.RecordGroupLevels(
      data.groups, group_index,
      std::max(previous_observed_levels, group.level_count));
}

// Remaps `entry_levels`, `flow_lines`, and CSR `level_offsets` after leaf
// groups are shifted vertically by `level_shift`.
// Precondition: if `level_shift` is non-empty, its size is `old_total_levels`
// and it is monotonically non-decreasing so `level + level_shift[level]` is
// strictly increasing.
void RemapTimelineLevelsAfterShift(FlameChartTimelineData& data,
                                   int old_total_levels,
                                   absl::Span<const int> level_shift,
                                   int running_shift) {
  const int new_total_levels =
      (running_shift > 0) ? (old_total_levels + running_shift)
                          : std::min(old_total_levels, kMaxTimelineLevels);
  if (running_shift > 0 && !level_shift.empty()) {
    for (uint16_t& level : data.entry_levels) {
      if (level < old_total_levels) {
        level = static_cast<uint16_t>(level + level_shift[level]);
      }
    }
    auto shift_flow = [&](FlowLine& flow) {
      if (flow.source_level >= 0 && flow.source_level < old_total_levels) {
        flow.source_level += level_shift[flow.source_level];
      }
      if (flow.target_level >= 0 && flow.target_level < old_total_levels) {
        flow.target_level += level_shift[flow.target_level];
      }
    };
    for (FlowLine& flow : data.flow_lines) shift_flow(flow);
    for (auto& [_, flows] : data.flow_lines_by_flow_id) {
      for (FlowLine& flow : flows) shift_flow(flow);
    }
    const int old_offset_levels = data.total_levels();
    std::vector<size_t> new_offsets(new_total_levels + 1, 0);
    for (int level = 0; level < old_offset_levels; ++level) {
      const int new_level = level + level_shift[level];
      if (new_level >= 0 && new_level < new_total_levels) {
        new_offsets[new_level + 1] +=
            data.level_offsets[level + 1] - data.level_offsets[level];
      }
    }
    for (int level = 1; level <= new_total_levels; ++level) {
      new_offsets[level] += new_offsets[level - 1];
    }
    data.level_offsets = std::move(new_offsets);
    if (!data.level_stats.empty()) {
      std::vector<FlameChartTimelineData::LevelStats> new_stats(
          new_total_levels);
      const int old_stats_levels =
          std::min<int>(old_total_levels, data.level_stats.size());
      for (int level = 0; level < old_stats_levels; ++level) {
        const int new_level = level + level_shift[level];
        if (new_level >= 0 && new_level < new_total_levels) {
          new_stats[new_level] = data.level_stats[level];
        }
      }
      data.level_stats = std::move(new_stats);
    }
  } else if (new_total_levels > data.total_levels()) {
    const size_t last_offset =
        data.level_offsets.empty() ? 0 : data.level_offsets.back();
    data.level_offsets.resize(new_total_levels + 1, last_offset);
    if (!data.level_stats.empty() &&
        new_total_levels > static_cast<int>(data.level_stats.size())) {
      data.level_stats.resize(new_total_levels);
    }
  }
}

// Chesterton's Fence: `DataProvider` always populates `level_count` and
// `has_children` in production, so removing this would break hand-constructed
// fixtures that specify only `start_level` and `parent_index` and rely on
// `Timeline` inferring hierarchy metadata before monotonic height and overview
// calculations.
void NormalizeGroupHierarchyMetadata(FlameChartTimelineData& data) {
  // Backfill `level_count` for manually constructed fixtures that only set
  // `start_level`.
  for (size_t i = 0; i < data.groups.size(); ++i) {
    if (data.groups[i].level_count <= 0) {
      int next_level = (i + 1 < data.groups.size())
                           ? data.groups[i + 1].start_level
                           : data.total_levels();
      data.groups[i].level_count =
          std::max(1, next_level - data.groups[i].start_level);
    }
  }
  // Infer `has_children` for manually constructed fixtures that link
  // `parent_index` without explicitly setting `has_children`, while skipping
  // self/forward parent indices and parents whose own levels lie strictly
  // before their children.
  for (size_t i = 0; i < data.groups.size(); ++i) {
    const Group& group = data.groups[i];
    if (group.parent_index >= 0 && group.parent_index < static_cast<int>(i)) {
      Group& parent = data.groups[group.parent_index];
      if (group.start_level < parent.start_level + parent.level_count) {
        parent.has_children = true;
      }
    }
  }
}

}  // namespace

GroupKey GetScopedGroupKey(absl::Span<const Group> groups, size_t group_index,
                           absl::string_view fallback_process_name) {
  if (group_index >= groups.size()) {
    return {};
  }
  const Group& group = groups[group_index];
  if (group.nesting_level == kProcessNestingLevel) {
    return {group.nesting_level, group.name, ""};
  }

  if (group.parent_index >= 0 &&
      group.parent_index < static_cast<int>(groups.size())) {
    const Group& parent_group = groups[group.parent_index];
    if (group.nesting_level >= kSubTrackNestingLevel) {
      std::string process_name;
      if (parent_group.parent_index >= 0 &&
          parent_group.parent_index < static_cast<int>(groups.size())) {
        process_name = groups[parent_group.parent_index].name;
      } else if (!fallback_process_name.empty()) {
        process_name = std::string(fallback_process_name);
      }
      std::string scoped_parent =
          MakeScopedParentName(process_name, parent_group.name);
      return {group.nesting_level, group.name, std::move(scoped_parent)};
    }
    return {group.nesting_level, group.name, parent_group.name};
  }

  // Fallback when parent_index is not set or out of bounds:
  if (!fallback_process_name.empty()) {
    return {group.nesting_level, group.name,
            std::string(fallback_process_name)};
  }
  return {group.nesting_level, group.name, ""};
}

ExpandedStateMap GetRestoredExpandedStates(absl::Span<const Group> groups) {
  ExpandedStateMap expanded_states;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].type != Group::Type::kFlame) {
      continue;
    }
    if (groups[i].is_empty && !groups[i].has_children && !groups[i].expanded) {
      continue;
    }
    expanded_states[{GetScopedGroupKey(groups, i), groups[i].is_async}] =
        groups[i].expanded;
  }
  return expanded_states;
}

std::optional<bool> FindExpandedState(
    const ExpandedStateMap& expanded_states, const ExpandedStateKey& key,
    const std::optional<GroupKey>& alternate_sync_key) {
  if (const auto it_state = expanded_states.find(key);
      it_state != expanded_states.end()) {
    return it_state->second;
  }
  if (!key.is_async && alternate_sync_key.has_value()) {
    if (const auto it_alt =
            expanded_states.find({*alternate_sync_key, /*is_async=*/false});
        it_alt != expanded_states.end()) {
      return it_alt->second;
    }
  }
  if (!key.group.parent_name.empty() &&
      key.group.nesting_level < kSubTrackNestingLevel) {
    if (const auto it_parentless = expanded_states.find(
            {{key.group.nesting_level, key.group.name, ""}, key.is_async});
        it_parentless != expanded_states.end()) {
      return it_parentless->second;
    }
  }
  return std::nullopt;
}

bool IsTecTrack(absl::string_view name) {
  name = absl::StripAsciiWhitespace(name);
  if (absl::EqualsIgnoreCase(name, kTecTracksGroupName)) {
    return false;
  }
  constexpr absl::string_view kTecPrefix = "TEC";
  if (!absl::StartsWithIgnoreCase(name, kTecPrefix)) {
    return false;
  }
  if (name.size() == kTecPrefix.size()) {
    return true;
  }
  const unsigned char next =
      static_cast<unsigned char>(name[kTecPrefix.size()]);
  return !absl::ascii_isalnum(next) && next != '_';
}

int ObservedTrackLevels::GetForThreadTrack(absl::string_view process_name,
                                           absl::string_view thread_name,
                                           ProcessId pid, ThreadId tid) const {
  if (sync_levels_.empty()) {
    return 0;
  }
  const auto it = sync_levels_.find(
      {MakeThreadGroupKey(process_name, thread_name), pid, tid});
  return it != sync_levels_.end() ? it->second : 0;
}

int ObservedTrackLevels::GetForAsyncTrack(absl::string_view process_name,
                                          absl::string_view track_name) const {
  if (async_levels_.empty()) {
    return 0;
  }
  const auto it =
      async_levels_.find(MakeThreadGroupKey(process_name, track_name));
  return it != async_levels_.end() ? it->second : 0;
}

std::optional<bool> ObservedTrackLevels::FindSingleTecTransitionExpanded(
    absl::string_view process_name, ProcessId pid,
    absl::Span<const ThreadId> tec_tids,
    const ExpandedStateMap& expanded_states,
    absl::FunctionRef<std::string(ThreadId)> resolve_thread_name) const {
  if (last_single_tec_by_process_.empty()) {
    return std::nullopt;
  }
  const auto it = last_single_tec_by_process_.find(process_name);
  if (it == last_single_tec_by_process_.end()) {
    return std::nullopt;
  }
  const SingleTecState& last_single = it->second;
  const bool matches_last_single = absl::c_any_of(tec_tids, [&](ThreadId tid) {
    if (last_single.pid != 0 || last_single.tid != 0) {
      return pid == last_single.pid && tid == last_single.tid;
    }
    return resolve_thread_name(tid) == last_single.thread_name;
  });
  if (!matches_last_single) {
    return std::nullopt;
  }
  const GroupKey single_tec_key =
      MakeThreadGroupKey(process_name, last_single.thread_name);
  if (const auto expanded_it =
          expanded_states.find({single_tec_key, /*is_async=*/false});
      expanded_it != expanded_states.end()) {
    return expanded_it->second;
  }
  return last_single.expanded;
}

void ObservedTrackLevels::UpdateSingleTecState(
    const Group& group, absl::string_view canonical_parent_name,
    bool is_tec_subtrack) {
  if (group.nesting_level == kThreadNestingLevel) {
    last_single_tec_by_process_[canonical_parent_name] =
        SingleTecState{group.name, group.pid, group.tid, group.expanded};
  } else if (is_tec_subtrack) {
    last_single_tec_by_process_.erase(canonical_parent_name);
  }
}

void ObservedTrackLevels::SyncSingleTecExpandedStates(
    absl::Span<const Group> groups) {
  for (size_t i = 0; i < groups.size(); ++i) {
    const Group& group = groups[i];
    if (!IsObservedLeafFlameGroup(group) || group.is_async ||
        !IsTecTrack(group.name)) {
      continue;
    }
    const CanonicalSyncKey canonical =
        ResolveCanonicalSyncObservedKey(groups, i);
    if (group.is_empty && !group.expanded) {
      // Clear any stale standalone single-TEC record when an empty TEC track
      // is collapsed so a subsequent multi-TEC reload does not spuriously
      // auto-expand `"TEC Tracks"`.
      if (group.nesting_level == kThreadNestingLevel ||
          canonical.is_tec_subtrack) {
        last_single_tec_by_process_.erase(canonical.key.parent_name);
      }
      continue;
    }
    UpdateSingleTecState(group, canonical.key.parent_name,
                         canonical.is_tec_subtrack);
  }
}

int ObservedTrackLevels::GetForGroup(absl::Span<const Group> groups,
                                     size_t group_index) const {
  if (group_index >= groups.size()) {
    return 0;
  }
  const Group& group = groups[group_index];
  if (!IsObservedLeafFlameGroup(group)) {
    return 0;
  }
  if (group.is_async) {
    if (async_levels_.empty()) {
      return 0;
    }
    const auto it = async_levels_.find(GetScopedGroupKey(groups, group_index));
    return it != async_levels_.end() ? it->second : 0;
  }
  if (sync_levels_.empty()) {
    return 0;
  }
  const CanonicalSyncKey canonical =
      ResolveCanonicalSyncObservedKey(groups, group_index);
  const auto it = sync_levels_.find({canonical.key, group.pid, group.tid});
  return it != sync_levels_.end() ? it->second : 0;
}

void ObservedTrackLevels::RecordGroupLevels(absl::Span<const Group> groups,
                                            size_t group_index,
                                            int level_count) {
  if (group_index >= groups.size() || level_count <= 0) {
    return;
  }
  const Group& group = groups[group_index];
  if (!IsObservedLeafFlameGroup(group)) {
    return;
  }
  if (group.is_async) {
    int& stored = async_levels_[GetScopedGroupKey(groups, group_index)];
    stored = std::max(stored, level_count);
    return;
  }
  const CanonicalSyncKey canonical =
      ResolveCanonicalSyncObservedKey(groups, group_index);
  int& stored = sync_levels_[{canonical.key, group.pid, group.tid}];
  stored = std::max(stored, level_count);
  if (IsTecTrack(group.name)) {
    UpdateSingleTecState(group, canonical.key.parent_name,
                         canonical.is_tec_subtrack);
  }
}

void FlameChartTimelineData::ShrinkToFit() {
  ForEachEntryColumn([](auto& col) { col.shrink_to_fit(); });
  level_event_indices.shrink_to_fit();
  level_offsets.shrink_to_fit();
  flow_lines.shrink_to_fit();
  interned_string_pool.shrink_to_fit();
  hlo_module_table.shrink_to_fit();
  hlo_op_table.shrink_to_fit();
  hlo_track_rules.shrink_to_fit();
  non_zero_uids_by_event_index.shrink_to_fit();
  sparse_entry_group_ids.shrink_to_fit();
  sparse_entry_hlo_module_indices.shrink_to_fit();
  sparse_entry_hlo_op_indices.shrink_to_fit();
  sparse_self_times.Seal(total_events());
  packed_start_ps_.shrink_to_fit();
  packed_total_ps_.shrink_to_fit();
  compact_name_u16_.shrink_to_fit();
  compact_name_u32_.shrink_to_fit();
  level_to_group_index.shrink_to_fit();
  level_stats.shrink_to_fit();
  for (Group& grp : groups) {
    grp.local_name_ids.shrink_to_fit();
  }
}

const FlameChartTimelineData::HloTrackRule*
FlameChartTimelineData::FindHloTrackRule(size_t index) const {
  if (hlo_track_rules.empty()) return nullptr;
  const std::vector<HloTrackRule>::const_iterator it = absl::c_upper_bound(
      hlo_track_rules, index, [](size_t target, const HloTrackRule& r) {
        return target < r.end_entry;
      });
  if (it != hlo_track_rules.end() && index >= it->begin_entry) {
    return &(*it);
  }
  return nullptr;
}

namespace {

std::optional<uint32_t> FindModuleIntervalIndex(
    absl::Span<const ModuleInterval> intervals, Microseconds ts) {
  const absl::Span<const ModuleInterval>::const_iterator it =
      absl::c_lower_bound(
          intervals, ts, [](const ModuleInterval& m, Microseconds target_ts) {
            return m.end <= target_ts;
          });
  if (it != intervals.end() && ts >= it->start && ts < it->end) {
    return it->module_index;
  }
  return std::nullopt;
}

enum class HloOpFallback { kTableOnly, kAllowStringPool };

struct ResolvedHloOp {
  uint32_t index = 0;
  bool from_string_pool = false;
};

ResolvedHloOp ResolveEntryHloOp(const FlameChartTimelineData& data,
                                size_t index, HloOpFallback fallback) {
  if (index < data.entry_hlo_op_indices.size()) {
    return {.index = data.entry_hlo_op_indices[index],
            .from_string_pool = false};
  }
  if (const std::optional<uint32_t> explicit_op =
          data.sparse_entry_hlo_op_indices.Find(index);
      explicit_op.has_value()) {
    return {.index = *explicit_op, .from_string_pool = false};
  }
  const FlameChartTimelineData::HloTrackRule* const rule =
      data.FindHloTrackRule(index);
  if (rule == nullptr) {
    return {};
  }
  if (rule->use_op_intervals &&
      rule->op_intervals_index < data.hlo_op_intervals.size() &&
      (index < data.entry_start_times.size() ||
       index < data.packed_start_ps_.size())) {
    if (const std::optional<uint32_t> interval_idx = FindModuleIntervalIndex(
            data.hlo_op_intervals[rule->op_intervals_index],
            data.EntryStartUs(index));
        interval_idx.has_value() && *interval_idx != 0) {
      return {.index = *interval_idx, .from_string_pool = false};
    }
  }
  if (fallback == HloOpFallback::kAllowStringPool && rule->is_xla_ops &&
      (index < data.entry_name_indices.size() ||
       index < data.packed_start_ps_.size())) {
    return {.index = data.EntryNameId(index), .from_string_pool = true};
  }
  return {};
}

}  // namespace

uint32_t FlameChartTimelineData::GetEntryHloOpTableIndex(size_t index) const {
  return ResolveEntryHloOp(*this, index, HloOpFallback::kTableOnly).index;
}

uint32_t FlameChartTimelineData::GetEntryHloOpIndex(size_t index) const {
  const ResolvedHloOp resolved =
      ResolveEntryHloOp(*this, index, HloOpFallback::kAllowStringPool);
  if (resolved.from_string_pool) {
    DCHECK(interned_string_pool.empty() || interned_string_pool[0].empty());
  }
  return resolved.index;
}

bool FlameChartTimelineData::HasEntryHloOp(size_t index) const {
  return !GetEntryHloOp(index).empty();
}

uint32_t FlameChartTimelineData::GetEntryHloModuleIndex(size_t index) const {
  if (index < entry_hlo_module_indices.size()) {
    return entry_hlo_module_indices[index];
  }
  if (const std::optional<uint32_t> explicit_mod =
          sparse_entry_hlo_module_indices.Find(index);
      explicit_mod.has_value()) {
    return *explicit_mod;
  }
  if (const HloTrackRule* rule = FindHloTrackRule(index); rule != nullptr) {
    uint32_t mod_idx = rule->default_module_index;
    if (rule->use_module_intervals &&
        rule->module_intervals_index < hlo_module_intervals.size() &&
        (index < entry_start_times.size() || index < packed_start_ps_.size())) {
      if (const std::optional<uint32_t> interval_idx = FindModuleIntervalIndex(
              hlo_module_intervals[rule->module_intervals_index],
              EntryStartUs(index));
          interval_idx.has_value()) {
        mod_idx = *interval_idx;
      }
    }
    return mod_idx;
  }
  return 0;
}

absl::string_view FlameChartTimelineData::GetEntryHloOp(size_t index) const {
  const ResolvedHloOp resolved =
      ResolveEntryHloOp(*this, index, HloOpFallback::kAllowStringPool);
  if (resolved.from_string_pool) {
    return resolved.index < interned_string_pool.size()
               ? absl::string_view(interned_string_pool[resolved.index])
               : "";
  }
  return resolved.index < hlo_op_table.size()
             ? absl::string_view(hlo_op_table[resolved.index])
             : "";
}

absl::string_view FlameChartTimelineData::GetEntryHloModule(
    size_t index) const {
  const uint32_t mod_idx = GetEntryHloModuleIndex(index);
  if (mod_idx < hlo_module_table.size() && !hlo_module_table[mod_idx].empty()) {
    return hlo_module_table[mod_idx];
  }
  return kHloModuleDefault;
}

void FlameChartTimelineData::RebuildLevelToGroupIndex() {
  if (groups.empty()) {
    level_to_group_index.clear();
    return;
  }
  int max_level = total_levels();
  for (const Group& grp : groups) {
    if (grp.level_count > 0) {
      max_level = std::max(max_level, grp.start_level + grp.level_count);
    } else {
      max_level = std::max(max_level, grp.start_level + 1);
    }
  }
  level_to_group_index.assign(max_level, -1);
  for (size_t i = 0; i < groups.size(); ++i) {
    const Group& grp = groups[i];
    const int next_start =
        (i + 1 < groups.size()) ? groups[i + 1].start_level : max_level;
    const int begin = std::max(0, grp.start_level);
    int end = std::min(max_level, next_start);
    if (grp.level_count > 0 && grp.start_level < max_level - grp.level_count) {
      end = std::min(end, grp.start_level + grp.level_count);
    }
    for (int lvl = begin; lvl < end; ++lvl) {
      level_to_group_index[lvl] = static_cast<int32_t>(i);
    }
  }
}

int FlameChartTimelineData::FindEventIndexAt(int level, Microseconds ts,
                                             EndBound end_bound) const {
  const LevelEventsView events = LevelEvents(level);
  const size_t num_events = total_events();
  const size_t pos = events.PartitionPoint([this, num_events, ts](int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= num_events) return true;
    return EntryStartUs(idx) <= ts;
  });
  if (pos == 0) return -1;
  const int idx = events[pos - 1];
  if (idx < 0 || static_cast<size_t>(idx) >= num_events) return -1;
  const Microseconds start = EntryStartUs(idx);
  const Microseconds end = start + EntryTotalUs(idx);
  if (start > ts) return -1;
  const bool within_end =
      (end_bound == EndBound::kInclusive) ? (end >= ts) : (end > ts);
  return within_end ? idx : -1;
}

void FlameChartTimelineData::ForEachEntryArg(
    size_t index,
    absl::FunctionRef<bool(absl::string_view key, absl::string_view value)> fn)
    const {
  const auto sparse_it = sparse_entry_args.find(index);
  const bool has_sparse = (sparse_it != sparse_entry_args.end());
  if (!has_sparse && index >= entry_name_indices.size() &&
      index >= entry_names.size() && index >= packed_start_ps_.size()) {
    return;
  }

  const uint32_t hlo_module_idx = GetEntryHloModuleIndex(index);
  const bool has_columnar_hlo_module =
      hlo_module_idx != 0 && hlo_module_idx < hlo_module_table.size() &&
      !hlo_module_table[hlo_module_idx].empty();

  const bool index_fits_u32 = [&]() {
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
      return index <=
             static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    }
    return true;
  }();

  std::optional<uint32_t> cached_uid;
  bool uid_checked = false;
  const auto find_uid = [&]() -> const std::optional<uint32_t>& {
    if (!uid_checked) {
      uid_checked = true;
      if (index_fits_u32) {
        cached_uid = non_zero_uids_by_event_index.Find(
            static_cast<uint32_t>(index));
      }
    }
    return cached_uid;
  };

  std::optional<int64_t> cached_group_id;
  bool group_id_checked = false;
  const auto find_group_id = [&]() -> const std::optional<int64_t>& {
    if (!group_id_checked) {
      group_id_checked = true;
      cached_group_id = sparse_entry_group_ids.Find(index);
    }
    return cached_group_id;
  };

  if (has_sparse) {
    for (const auto& [key, value] : sparse_it->second) {
      if (has_columnar_hlo_module && key == kHloModule) {
        continue;
      }
      if (!fn(key, value)) {
        return;
      }
    }
    if (entry_name_indices.empty() && packed_start_ps_.empty() &&
        entry_hlo_module_indices.empty() && entry_hlo_op_indices.empty() &&
        sparse_entry_hlo_module_indices.empty() &&
        sparse_entry_hlo_op_indices.empty() && hlo_track_rules.empty() &&
        !find_uid().has_value() && !find_group_id().has_value()) {
      return;
    }
  }

  if (!has_sparse || !sparse_it->second.contains("uid")) {
    if (const std::optional<uint32_t> uid = find_uid(); uid.has_value()) {
      if (!fn("uid", absl::AlphaNum(*uid).Piece())) {
        return;
      }
    }
  }
  if (!has_sparse || !sparse_it->second.contains("group_id")) {
    if (const std::optional<int64_t> group_id = find_group_id();
        group_id.has_value()) {
      if (!fn("group_id", absl::AlphaNum(*group_id).Piece())) {
        return;
      }
    }
  }
  if (!has_sparse || !sparse_it->second.contains(kHloOp)) {
    const absl::string_view hlo_op = GetEntryHloOp(index);
    if (!hlo_op.empty() && !fn(kHloOp, hlo_op)) {
      return;
    }
  }
  if (has_columnar_hlo_module) {
    fn(kHloModule, hlo_module_table[hlo_module_idx]);
  } else if ((!has_sparse || !sparse_it->second.contains(kHloModule)) &&
             (index < entry_hlo_module_indices.size() ||
              !sparse_entry_hlo_module_indices.empty() ||
              !hlo_module_table.empty())) {
    fn(kHloModule, kHloModuleDefault);
  }
}

absl::flat_hash_map<std::string, std::string>
FlameChartTimelineData::GetEntryArgs(size_t index) const {
  absl::flat_hash_map<std::string, std::string> args;
  ForEachEntryArg(index, [&](absl::string_view key, absl::string_view value) {
    args.emplace(std::string(key), std::string(value));
    return true;
  });
  return args;
}

Pixel Timeline::CalculateTrackManagementButtonWidth(int button_count) {
  if (button_count <= 0) return 0.0f;
  if (button_count == 1) {
    return kTrackIconButtonSize + kTrackIconButtonMarginRight;
  }
  // When 2 buttons are present (pin and hide), they overlap with
  // `kTrackManagementButtonSpacing` between centers.
  const Pixel management_pair_width =
      kTrackIconButtonSize + kTrackManagementButtonSpacing;
  if (button_count == 2) {
    return management_pair_width + kTrackIconButtonMarginRight;
  }
  // When 3 buttons are present (pin, hide, and reorder drag handle):
  return (button_count - 2) * (kTrackIconButtonSize + kTrackIconButtonGap) +
         management_pair_width + kTrackIconButtonMarginRight;
}

int Timeline::GetNextGroupStartLevel(const FlameChartTimelineData& data,
                                     int group_index) {
  if (group_index >= 0 && group_index < data.groups.size()) {
    const auto& group = data.groups[group_index];
    if (group.has_children) {
      return group.start_level;
    }
    return group.start_level + group.level_count;
  }
  return data.total_levels();
}

// Finds the index of the first visible ancestor (or the group itself if it is
// visible) for a given group index.
//
// During layout pre-computation (`UpdateLevelPositions`), any child group
// nesting under a collapsed (collapsed == !expanded) parent will have its
// visibility flag (`group_visible_[index]`) set to false. All of its
// descendants form a contiguous range of invisible groups because of the
// parent's collapsed state.
//
// If the queried group index points to an invisible group (for instance, when
// locating groups from physical screen coordinates or user interactions), we
// backtrack (decrement index) to find the nearest ancestor group that is
// currently visible.
int Timeline::FindFirstVisibleAncestorIndex(int start_idx) const {
  while (start_idx > 0 && start_idx < group_visible_.size() &&
         !group_visible_[start_idx]) {
    start_idx--;
  }
  return start_idx;
}

int Timeline::GetGroupIndex(const Group* group) const {
  if (group == nullptr || timeline_data_.groups.empty()) return -1;
  const Group* const data = timeline_data_.groups.data();
  const size_t size = timeline_data_.groups.size();
  if (std::less<const Group*>()(group, data) ||
      std::greater_equal<const Group*>()(group, data + size)) {
    return -1;
  }
  return static_cast<int>(group - data);
}

Pixel Timeline::GetGroupTop(const Group* group) const {
  if (group == nullptr) return 0.0f;
  if (group == &header_hidden_) return header_hidden_offset_;
  if (group == &header_all_) return header_all_offset_;
  if (group == &header_pinned_) return header_pinned_offset_;

  const int group_index = GetGroupIndex(group);
  return group_index >= 0 ? group_offsets_[group_index] : 0.0f;
}

Pixel Timeline::GetGroupBottom(const Group* group) const {
  if (group == nullptr) return 0.0f;
  if (group == &header_hidden_) {
    return header_hidden_offset_ + kVirtualHeaderHeight;
  }
  if (group == &header_all_) {
    return header_all_offset_ + kVirtualHeaderHeight;
  }
  if (group == &header_pinned_) {
    return header_pinned_offset_ + kVirtualHeaderHeight;
  }

  const int group_index = GetGroupIndex(group);
  return group_index >= 0
             ? group_offsets_[group_index] + group_heights_[group_index]
             : 0.0f;
}

void Timeline::BuildFlattenedGroups(const FlameChartTimelineData& data) {
  flattened_groups_.clear();
  const int group_count = data.groups.size();

  all_processes_count_ = 0;
  hidden_processes_count_ = 0;
  pinned_processes_count_ = 0;
  header_pinned_index_ = 0;
  header_all_index_ = 0;
  group_is_pinned_.assign(group_count, false);

  if (data.groups.empty()) return;

  // The user-defined track order only permutes sibling subtrees, so the groups
  // stay in DFS pre-order, which the categorization and layout below rely on.
  const std::vector<int> display_order = GetTrackDisplayOrder(data.groups);

  // Fast-path: when track management (hiding/pinning) is disabled, copy the
  // raw groups sequence directly to avoid categorization overhead or inserting
  // virtual headers.
  if (!track_management_enabled_) {
    flattened_groups_.reserve(group_count);
    for (const int i : display_order) {
      flattened_groups_.push_back(&data.groups[i]);
      if (data.groups[i].nesting_level == kProcessNestingLevel) {
        all_processes_count_++;
      }
    }
    return;
  }

  // Since a process and all its nested subtracks form a visual block, we
  // propagate the process's status (hidden/pinned) down to its descendant
  // tracks. Retaining this state across iterations avoids performing
  // redundant string-key lookup queries on `hidden_track_names_` and
  // `pinned_track_names_` for every subtrack.
  std::vector<const Group*> hidden_groups;
  std::vector<const Group*> pinned_groups;
  std::vector<const Group*> all_groups;
  CategorizeGroupsForTrackManagement(data, display_order, hidden_groups,
                                     pinned_groups, all_groups);

  // Reserve capacity on flattened_groups_ to prevent multiple internal
  // reallocations as elements are added (headers + groups).
  flattened_groups_.reserve(3 + hidden_groups.size() + pinned_groups.size() +
                            all_groups.size());

  // 1. Hidden processes / "Hidden" Header
  flattened_groups_.push_back(&header_hidden_);
  // 2. Hidden processes and their children
  flattened_groups_.insert(flattened_groups_.end(), hidden_groups.begin(),
                           hidden_groups.end());

  // 3. Pinned processes / "Pinned" Header
  header_pinned_index_ = flattened_groups_.size();
  flattened_groups_.push_back(&header_pinned_);
  // 4. Pinned processes and their children
  flattened_groups_.insert(flattened_groups_.end(), pinned_groups.begin(),
                           pinned_groups.end());

  // 5. All Processes / "All" Header
  header_all_index_ = flattened_groups_.size();
  flattened_groups_.push_back(&header_all_);
  // 6. All processes and their children
  flattened_groups_.insert(flattened_groups_.end(), all_groups.begin(),
                           all_groups.end());
}

Timeline::HeaderSection Timeline::GetProcessHeaderSection(
    absl::string_view process_name) const {
  if (hidden_track_names_.contains(process_name)) {
    return HeaderSection::kHidden;
  }
  if (pinned_track_names_.contains(process_name)) {
    return HeaderSection::kPinned;
  }
  return HeaderSection::kAll;
}

bool& Timeline::HeaderSectionExpanded(HeaderSection section) {
  switch (section) {
    case HeaderSection::kHidden:
      return header_hidden_expanded_;
    case HeaderSection::kPinned:
      return header_pinned_expanded_;
    case HeaderSection::kAll:
      return header_all_expanded_;
  }
  return header_all_expanded_;
}

void Timeline::CategorizeGroupsForTrackManagement(
    const FlameChartTimelineData& data, absl::Span<const int> display_order,
    std::vector<const Group*>& hidden_groups,
    std::vector<const Group*>& pinned_groups,
    std::vector<const Group*>& all_groups) {
  const int group_count = data.groups.size();
  hidden_groups.reserve(group_count);
  pinned_groups.reserve(group_count);
  all_groups.reserve(group_count);

  HeaderSection current_section = HeaderSection::kAll;

  // Groups are expected in DFS pre-order: each process is immediately followed
  // by its child thread/counter tracks.
  for (const int i : display_order) {
    const Group& group = data.groups[i];
    if (group.nesting_level == kProcessNestingLevel) {
      current_section = GetProcessHeaderSection(group.name);
      switch (current_section) {
        case HeaderSection::kHidden:
          hidden_processes_count_++;
          break;
        case HeaderSection::kPinned:
          pinned_processes_count_++;
          break;
        case HeaderSection::kAll:
          all_processes_count_++;
          break;
      }
    }

    switch (current_section) {
      case HeaderSection::kHidden:
        hidden_groups.push_back(&data.groups[i]);
        break;
      case HeaderSection::kPinned:
        pinned_groups.push_back(&data.groups[i]);
        group_is_pinned_[i] = true;
        break;
      case HeaderSection::kAll:
        all_groups.push_back(&data.groups[i]);
        break;
    }
  }
}

void Timeline::UpdateLevelPositions(const FlameChartTimelineData& data) {
  const int level_count = data.total_levels();
  const int group_count = data.groups.size();

  // The section header offsets currently on screen, so that an animated
  // layout change starts from them.
  const Pixel previous_header_offsets[3] = {
      header_hidden_offset_, header_pinned_offset_, header_all_offset_};

  // Populate flattened_groups_ based on data
  BuildFlattenedGroups(data);
  level_is_pinned_.assign(level_count, false);

  std::vector<Pixel> new_visible_level_offsets(level_count, 0.0f);
  std::vector<Pixel> new_group_offsets(group_count + 1, 0.0f);
  std::vector<Pixel> new_group_heights(group_count, 0.0f);
  std::vector<bool> new_group_visible(group_count, true);
  std::vector<bool> new_group_striped(group_count, false);
  // Whether the next visible child track gets the alternating row stripe.
  bool next_child_striped = false;

  Pixel current_offset =
      ImGui::GetCurrentContext() ? ImGui::GetStyle().CellPadding.y : 0.0f;

  int hidden_nesting_level = std::numeric_limits<int>::max();
  Pixel hidden_group_center_y = 0.0f;
  bool has_visible_group = false;

  // Track collapsed status of headers
  bool section_collapsed = false;
  header_section_states_.fill(HeaderAggregateState{});
  std::optional<HeaderSection> current_section;

  for (const Group* group_ptr : flattened_groups_) {
    if (group_ptr->nesting_level == kHeaderNestingLevel) {
      if (group_ptr->name == kAllHeaderName) {
        current_section = HeaderSection::kAll;
        header_all_offset_ = current_offset;
        section_collapsed = !header_all_expanded_;
        current_offset += kVirtualHeaderHeight;
        continue;
      }
      if (group_ptr->name == kHiddenHeaderName) {
        current_section = HeaderSection::kHidden;
        header_hidden_offset_ = current_offset;
        section_collapsed = !header_hidden_expanded_;
        current_offset += kVirtualHeaderHeight;
        // Reset collapsed ancestor tracker between sections
        hidden_nesting_level = std::numeric_limits<int>::max();
        continue;
      }
      if (group_ptr->name == kPinnedHeaderName) {
        current_section = HeaderSection::kPinned;
        header_pinned_offset_ = current_offset;
        section_collapsed = !header_pinned_expanded_;
        current_offset += kVirtualHeaderHeight;
        // Reset collapsed ancestor tracker between sections
        hidden_nesting_level = std::numeric_limits<int>::max();
        continue;
      }
    }

    // Now we are dealing with a standard group track
    const int group_index = group_ptr - &data.groups[0];
    const Group& group = *group_ptr;
    const bool is_pinned_group = IsGroupPinned(group_index);

    const int next_group_start_level =
        GetNextGroupStartLevel(data, group_index);
    const bool expandable =
        IsGroupExpandable(group_index, data, next_group_start_level);
    if (group.nesting_level == kProcessNestingLevel && expandable &&
        current_section.has_value()) {
      HeaderAggregateState& state =
          header_section_states_[static_cast<size_t>(*current_section)];
      state.any_expandable = true;
      if (!group.expanded) {
        state.all_expanded = false;
      }
    }
    for (int level = group.start_level; level < next_group_start_level;
         ++level) {
      if (level >= 0 && level < level_count) {
        level_is_pinned_[level] = is_pinned_group;
      }
    }

    // If the whole header section is collapsed, this group disappears.
    if (section_collapsed) {
      new_group_offsets[group_index] = current_offset;
      new_group_visible[group_index] = false;
      for (int level = group.start_level; level < next_group_start_level;
           ++level) {
        if (level < level_count) {
          // Point level offset to current header offset
          new_visible_level_offsets[level] = current_offset;
        }
      }
      continue;
    }

    if (group.nesting_level <= hidden_nesting_level) {
      hidden_nesting_level = std::numeric_limits<int>::max();
    }

    if (hidden_nesting_level != std::numeric_limits<int>::max()) {
      new_group_offsets[group_index] = current_offset;
      new_group_visible[group_index] = false;
      for (int level = group.start_level; level < next_group_start_level;
           ++level) {
        if (level < level_count) {
          new_visible_level_offsets[level] = hidden_group_center_y;
        }
      }
      continue;
    }

    if (has_visible_group) {
      current_offset += (group.nesting_level == kProcessNestingLevel)
                            ? kProcessTrackGap
                            : kThreadTrackGap;
    }

    new_group_offsets[group_index] = current_offset;
    has_visible_group = true;

    if (group.nesting_level <= kProcessNestingLevel) {
      next_child_striped = false;
    } else {
      new_group_striped[group_index] = next_child_striped;
      next_child_striped = !next_child_striped;
    }

    const bool is_collapsed = expandable && !group.expanded;

    Pixel group_height = kEventHeight;
    if (group.nesting_level == kProcessNestingLevel) {
      group_height = kProcessTrackHeight;
    } else if (!is_collapsed) {
      if (group.type == Group::Type::kCounter) {
        group_height = kCounterTrackHeight;
      } else if (group.type == Group::Type::kFlame) {
        group_height = std::max(1, next_group_start_level - group.start_level) *
                       (kEventHeight + kEventPaddingBottom);
      }
    }

    if (is_collapsed &&
        hidden_nesting_level == std::numeric_limits<int>::max()) {
      hidden_nesting_level = group.nesting_level;
      hidden_group_center_y = current_offset + group_height * 0.5f;
    }

    const int start_level = group.start_level;

    if (is_collapsed) {
      for (int level = start_level; level < next_group_start_level; ++level) {
        if (level < level_count) {
          new_visible_level_offsets[level] =
              current_offset + group_height * 0.5f;
        }
      }
    } else {
      for (int level = start_level; level < next_group_start_level; ++level) {
        if (level < level_count) {
          new_visible_level_offsets[level] =
              current_offset +
              (level - start_level) * (kEventHeight + kEventPaddingBottom) +
              kEventHeight * 0.5f;
        }
      }
    }

    new_group_heights[group_index] = group_height;
    current_offset += group_height;
  }

  // Set the dummy offset at the very end
  new_group_offsets[group_count] = current_offset;

  ApplyLayout(data, std::move(new_group_offsets), std::move(new_group_heights),
              std::move(new_visible_level_offsets), new_group_visible,
              previous_header_offsets);
  group_visible_ = std::move(new_group_visible);
  group_striped_ = std::move(new_group_striped);
  UpdateReorderableGroups(data);
}

void Timeline::set_animations_enabled(bool enabled) {
  animations_enabled_ = enabled;
  if (!enabled) {
    FinishLayoutTransition();
    animate_next_layout_ = false;
    chevron_openness_.clear();
    active_chevrons_.clear();
    hover_fades_.clear();
  }
}

Pixel Timeline::AnimatedRowHeight(int group_index, Pixel full_height) const {
  if (!layout_transition_.active || group_index < 0 ||
      static_cast<size_t>(group_index) >= group_heights_.size()) {
    return full_height;
  }
  return std::min(full_height, group_heights_[group_index]);
}

bool Timeline::IsGroupDrawn(int group_index) const {
  if (group_index < 0) return false;
  const size_t index = static_cast<size_t>(group_index);
  if (index < group_visible_.size() && group_visible_[index]) return true;
  return layout_transition_.active && index < layout_transition_.drawn.size() &&
         layout_transition_.drawn[index];
}

void Timeline::BeginExpandToggleMotion(int chevron_key, bool was_expanded) {
  if (!animations_enabled_) return;
  animate_next_layout_ = true;
  active_chevrons_.insert(chevron_key);
  // If the chevron is already rotating (a quick double toggle), keep its
  // current angle so it reverses smoothly instead of jumping.
  chevron_openness_.try_emplace(chevron_key, was_expanded ? 1.0f : 0.0f);
}

float Timeline::ChevronOpenness(int chevron_key, bool expanded) {
  const float target = expanded ? 1.0f : 0.0f;
  auto it = chevron_openness_.find(chevron_key);
  if (it == chevron_openness_.end()) return target;
  active_chevrons_.insert(chevron_key);
  it->second = motion::Approach(it->second, target, kMotionChevronRate,
                                ImGui::GetIO().DeltaTime);
  const float openness = it->second;
  if (openness == target) {
    chevron_openness_.erase(it);
  } else {
    motion_in_progress_ = true;
  }
  return openness;
}

float Timeline::HoverFade(ImGuiID id, bool hovered) {
  const float target = hovered ? 1.0f : 0.0f;
  if (!animations_enabled_) return target;
  auto it = hover_fades_.find(id);
  if (it == hover_fades_.end()) {
    if (!hovered) return 0.0f;
    it = hover_fades_.emplace(id, 0.0f).first;
  }
  it->second = motion::Approach(
      it->second, target,
      hovered ? kMotionHoverFadeInRate : kMotionHoverFadeOutRate,
      ImGui::GetIO().DeltaTime);
  const float emphasis = it->second;
  if (emphasis != target) {
    motion_in_progress_ = true;
  } else if (!hovered) {
    hover_fades_.erase(it);
  }
  return emphasis;
}

void Timeline::ApplyLayout(const FlameChartTimelineData& data,
                           std::vector<Pixel> group_offsets,
                           std::vector<Pixel> group_heights,
                           std::vector<Pixel> level_offsets,
                           const std::vector<bool>& group_visible,
                           const Pixel (&from_header_offsets)[3]) {
  // Only expand / collapse toggles animate, and only if the layout's shape is
  // unchanged (a data update in between changes it and snaps instead).
  const bool animate = animate_next_layout_ && animations_enabled_ &&
                       group_offsets_.size() == group_offsets.size() &&
                       group_heights_.size() == group_heights.size() &&
                       visible_level_offsets_.size() == level_offsets.size() &&
                       group_visible_.size() == group_visible.size();
  animate_next_layout_ = false;
  if (!animate) {
    layout_transition_ = LayoutTransition();
    group_offsets_ = std::move(group_offsets);
    group_heights_ = std::move(group_heights);
    visible_level_offsets_ = std::move(level_offsets);
    return;
  }

  LayoutTransition& transition = layout_transition_;
  // Rows visible before or after the change are drawn while it plays, so
  // collapsing rows fold away instead of vanishing. This also covers rows
  // still folding from an interrupted transition.
  std::vector<bool> was_drawn(group_visible.size());
  std::vector<bool> drawn(group_visible);
  for (size_t i = 0; i < drawn.size(); ++i) {
    was_drawn[i] = IsGroupDrawn(static_cast<int>(i));
    drawn[i] = drawn[i] || was_drawn[i];
  }
  // Clip edges of rows that are mid-slide in an interrupted transition, so the
  // new transition continues from them.
  std::vector<bool> previously_clipped = std::move(transition.clipped);
  std::vector<Pixel> previous_clip_tops = std::move(transition.clip_tops);

  // Start from what is on screen right now, which may be mid-transition, so a
  // quick second toggle retargets smoothly.
  Pixel max_travel = 0.0f;
  for (size_t i = 0; i < group_offsets.size(); ++i) {
    max_travel =
        std::max(max_travel, std::abs(group_offsets[i] - group_offsets_[i]));
  }
  for (size_t i = 0; i < group_heights.size(); ++i) {
    max_travel =
        std::max(max_travel, std::abs(group_heights[i] - group_heights_[i]));
  }
  const Pixel old_total = group_offsets_.empty() ? 0.0f : group_offsets_.back();
  const Pixel new_total = group_offsets.empty() ? 0.0f : group_offsets.back();
  transition.expanding = new_total >= old_total;
  transition.duration = std::clamp(
      kMotionLayoutMinSeconds + max_travel * kMotionLayoutSecondsPerPixel,
      kMotionLayoutMinSeconds, kMotionLayoutMaxSeconds);
  if (!transition.expanding) {
    transition.duration *= kMotionLayoutCollapseTimeScale;
  }
  transition.elapsed = 0.0f;
  transition.from_group_offsets = group_offsets_;
  transition.from_group_heights = group_heights_;
  transition.from_level_offsets = visible_level_offsets_;
  transition.to_group_offsets = std::move(group_offsets);
  transition.to_group_heights = std::move(group_heights);
  transition.to_level_offsets = std::move(level_offsets);
  transition.drawn = std::move(drawn);
  transition.clipped = std::move(previously_clipped);
  transition.clip_tops = std::move(previous_clip_tops);
  transition.final_group_offsets = transition.to_group_offsets;
  transition.final_group_heights = transition.to_group_heights;
  SetUpAccordionRuns(data, was_drawn, group_visible_, group_visible);
  // The rows on screen start where SetUpAccordionRuns placed them.
  group_offsets_ = transition.from_group_offsets;
  group_heights_ = transition.from_group_heights;
  transition.to_header_offsets[0] = header_hidden_offset_;
  transition.to_header_offsets[1] = header_pinned_offset_;
  transition.to_header_offsets[2] = header_all_offset_;
  for (int i = 0; i < 3; ++i) {
    transition.from_header_offsets[i] = from_header_offsets[i];
  }
  header_hidden_offset_ = from_header_offsets[0];
  header_pinned_offset_ = from_header_offsets[1];
  header_all_offset_ = from_header_offsets[2];
  transition.active = true;
  motion_in_progress_ = true;
}

void Timeline::SetUpAccordionRuns(const FlameChartTimelineData& data,
                                  const std::vector<bool>& was_drawn,
                                  const std::vector<bool>& was_visible,
                                  const std::vector<bool>& will_be_visible) {
  LayoutTransition& transition = layout_transition_;
  const size_t group_count = transition.to_group_offsets.empty()
                                 ? 0
                                 : transition.to_group_offsets.size() - 1;
  // Clip state carried over from an interrupted transition, if any.
  const std::vector<bool> previously_clipped = transition.clipped;
  const std::vector<Pixel> previous_clip_tops = transition.clip_tops;
  auto was_clipped = [&](size_t i) {
    return i < previously_clipped.size() && previously_clipped[i] &&
           i < previous_clip_tops.size();
  };
  transition.clipped.assign(group_count, false);
  transition.from_clip_tops.assign(group_count, 0.0f);
  transition.to_clip_tops.assign(group_count, 0.0f);
  transition.clip_tops.assign(group_count, 0.0f);
  if (group_count == 0 || was_drawn.size() < group_count ||
      was_visible.size() < group_count ||
      will_be_visible.size() < group_count) {
    return;
  }

  std::vector<Pixel>& from_offsets = transition.from_group_offsets;
  std::vector<Pixel>& to_offsets = transition.to_group_offsets;
  std::vector<Pixel>& from_heights = transition.from_group_heights;
  std::vector<Pixel>& to_heights = transition.to_group_heights;

  enum class RunKind { kNone, kLeaving, kEntering };
  std::vector<int> run;
  RunKind run_kind = RunKind::kNone;

  // Lays out one maximal run of consecutive rows that all leave (or all enter)
  // the screen. Leaving rows keep their height and translate up so that the
  // run's bottom ends exactly where the rows below it end up; entering rows
  // start tucked above their final place the same way. A clip edge that
  // moves with the boundary of the run hides whatever is above it, so rows
  // appear to slide out from (or back under) the row above.
  auto flush_run = [&]() {
    if (run.empty()) return;
    const int first = run.front();
    if (run_kind == RunKind::kLeaving) {
      const Pixel anchor = to_offsets[first];
      Pixel block_end = from_offsets[first];
      for (int i : run) {
        block_end = std::max(block_end, from_offsets[i] + from_heights[i]);
      }
      const Pixel run_top =
          was_clipped(first) ? previous_clip_tops[first] : from_offsets[first];
      for (int i : run) {
        to_offsets[i] = anchor - (block_end - from_offsets[i]);
        to_heights[i] = from_heights[i];
        transition.clipped[i] = true;
        transition.from_clip_tops[i] =
            was_clipped(i) ? previous_clip_tops[i] : run_top;
        transition.to_clip_tops[i] = anchor;
      }
    } else if (run_kind == RunKind::kEntering) {
      const Pixel anchor = from_offsets[first];
      Pixel block_end = to_offsets[first];
      for (int i : run) {
        block_end = std::max(block_end, to_offsets[i] + to_heights[i]);
      }
      for (int i : run) {
        if (!was_drawn[i]) {
          // Truly hidden rows start tucked above the anchor; rows that are
          // still on screen from an interrupted transition continue from
          // where they are.
          from_offsets[i] = anchor - (block_end - to_offsets[i]);
          from_heights[i] = to_heights[i];
        }
        transition.clipped[i] = true;
        transition.from_clip_tops[i] =
            was_clipped(i) ? previous_clip_tops[i] : anchor;
        transition.to_clip_tops[i] = to_offsets[first];
      }
    }
    run.clear();
    run_kind = RunKind::kNone;
  };

  for (const Group* group_ptr : flattened_groups_) {
    if (IsVirtualHeader(group_ptr)) {
      flush_run();
      continue;
    }
    const size_t i = static_cast<size_t>(group_ptr - data.groups.data());
    if (i >= group_count) continue;
    const bool leaving = was_drawn[i] && !will_be_visible[i];
    const bool entering = will_be_visible[i] && !was_visible[i];
    if (!leaving && !entering) {
      // Rows hidden both before and after do not interrupt a run; any other
      // row ends it.
      if (was_drawn[i] || will_be_visible[i]) flush_run();
      continue;
    }
    const RunKind kind = leaving ? RunKind::kLeaving : RunKind::kEntering;
    if (kind != run_kind) flush_run();
    run_kind = kind;
    run.push_back(static_cast<int>(i));
  }
  flush_run();
  transition.clip_tops = transition.from_clip_tops;
}

std::optional<Pixel> Timeline::AccordionClipTop(int group_index) const {
  const LayoutTransition& transition = layout_transition_;
  if (!transition.active || group_index < 0) return std::nullopt;
  const size_t i = static_cast<size_t>(group_index);
  if (i >= transition.clipped.size() || !transition.clipped[i] ||
      i >= transition.clip_tops.size()) {
    return std::nullopt;
  }
  return tracks_start_screen_pos_.y + transition.clip_tops[i];
}

void Timeline::AdvanceLayoutTransition(float delta_time) {
  LayoutTransition& transition = layout_transition_;
  if (!transition.active) return;
  transition.elapsed += std::max(0.0f, delta_time);
  const float progress = transition.duration > 0.0f
                             ? transition.elapsed / transition.duration
                             : 1.0f;
  if (progress >= 1.0f ||
      group_offsets_.size() != transition.to_group_offsets.size()) {
    FinishLayoutTransition();
    return;
  }
  // Expanding uses an emphasized decelerate curve (content rushes in and
  // settles); collapsing uses the standard curve.
  const float eased = transition.expanding
                          ? motion::EmphasizedDecelerate(progress)
                          : motion::Standard(progress);
  auto lerp = [eased](const std::vector<Pixel>& from,
                      const std::vector<Pixel>& to, std::vector<Pixel>& out) {
    for (size_t i = 0; i < out.size() && i < from.size() && i < to.size();
         ++i) {
      out[i] = from[i] + (to[i] - from[i]) * eased;
    }
  };
  lerp(transition.from_group_offsets, transition.to_group_offsets,
       group_offsets_);
  lerp(transition.from_group_heights, transition.to_group_heights,
       group_heights_);
  lerp(transition.from_level_offsets, transition.to_level_offsets,
       visible_level_offsets_);
  lerp(transition.from_clip_tops, transition.to_clip_tops,
       transition.clip_tops);
  Pixel* const header_offsets[3] = {
      &header_hidden_offset_, &header_pinned_offset_, &header_all_offset_};
  for (int i = 0; i < 3; ++i) {
    *header_offsets[i] =
        transition.from_header_offsets[i] +
        (transition.to_header_offsets[i] - transition.from_header_offsets[i]) *
            eased;
  }
  motion_in_progress_ = true;
}

void Timeline::FinishLayoutTransition() {
  LayoutTransition& transition = layout_transition_;
  if (!transition.active) return;
  if (transition.final_group_offsets.size() == group_offsets_.size()) {
    group_offsets_ = std::move(transition.final_group_offsets);
    group_heights_ = std::move(transition.final_group_heights);
    visible_level_offsets_ = std::move(transition.to_level_offsets);
    header_hidden_offset_ = transition.to_header_offsets[0];
    header_pinned_offset_ = transition.to_header_offsets[1];
    header_all_offset_ = transition.to_header_offsets[2];
  }
  // Releases the transient copies.
  transition = LayoutTransition();
}

void Timeline::set_smooth_navigation_enabled(bool enabled) {
  smooth_navigation_enabled_ = enabled;
  if (!enabled && *visible_range_ != visible_range_.target()) {
    visible_range_.snap_to(visible_range_.target());
    SyncMinimapState();
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::SetVisibleRange(const TimeRange& range, bool animate) {
  if (animate && smooth_navigation_enabled_) {
    visible_range_ = range;
  } else {
    visible_range_.snap_to(range);
  }
  SyncMinimapState();
  if (redraw_callback_) redraw_callback_();
}

// As a client-side stopgap, accumulate bounds per
// (pid, counter_name) so counter tracks do not shrink vertically during pan and
// zoom. Note that bounds will still step once when a new extreme scrolls into
// view.
void Timeline::StabilizeCounterTracks(FlameChartTimelineData& data) {
  for (auto& [group_index, counter_data] : data.counter_data_by_group_index) {
    if (group_index < 0 ||
        static_cast<size_t>(group_index) >= data.groups.size()) {
      continue;
    }
    const Group& group = data.groups[group_index];
    CounterTrackMetadata& meta = counter_metadata_[{group.pid, group.name}];
    if (counter_data.unit != CounterUnit::kNone) {
      meta.unit = counter_data.unit;
    } else {
      counter_data.unit = meta.unit;
    }
    if (!counter_data.event_stats.empty()) {
      meta.event_stats = counter_data.event_stats;
    } else {
      counter_data.event_stats = meta.event_stats;
    }
    if (counter_data.min_value <= counter_data.max_value &&
        std::isfinite(counter_data.min_value) &&
        std::isfinite(counter_data.max_value)) {
      meta.min_value = std::min(meta.min_value, counter_data.min_value);
      meta.max_value = std::max(meta.max_value, counter_data.max_value);
    }
    if (meta.unit == CounterUnit::kFraction) {
      // Utilization counters represent a [0, 1] fraction; pinning their axis to
      // the full range keeps the bar scale stable even before a window hits 0%
      // or 100%.
      meta.min_value = std::min(meta.min_value, 0.0);
      meta.max_value = std::max(meta.max_value, 1.0);
    }
    if (meta.min_value <= meta.max_value) {
      counter_data.min_value = meta.min_value;
      counter_data.max_value = meta.max_value;
    }
  }
}

std::vector<int> Timeline::ApplyMonotonicGroupHeights(
    FlameChartTimelineData& data) {
  if (data.groups.empty()) return {};

  int64_t max_original_end_level = data.total_levels();
  for (const Group& group : data.groups) {
    max_original_end_level = std::max<int64_t>(
        max_original_end_level,
        static_cast<int64_t>(group.start_level) + group.level_count);
  }

  MonotonicShiftState shift_state{
      .old_total_levels = static_cast<int>(std::clamp<int64_t>(
          max_original_end_level, 0, std::numeric_limits<int>::max())),
  };
  // Stack of ancestor group indices along the current DFS path. Groups are
  // finalized in post-order once all of their descendants have been visited.
  std::vector<int> open_parents;

  auto propagate_to_parent = [&](size_t group_index) {
    const Group& group = data.groups[group_index];
    if (group.level_count <= 0 || group.parent_index < 0 ||
        group.parent_index >= static_cast<int>(data.groups.size())) {
      return;
    }
    Group& parent = data.groups[group.parent_index];
    if (!parent.has_children) {
      return;
    }
    const int child_end_level = group.start_level + group.level_count;
    parent.level_count =
        std::max(parent.level_count, child_end_level - parent.start_level);
    if (!group.is_empty) {
      parent.is_empty = false;
    }
  };

  auto pop_parent = [&]() {
    const int parent_index = open_parents.back();
    open_parents.pop_back();
    propagate_to_parent(static_cast<size_t>(parent_index));
  };

  for (size_t i = 0; i < data.groups.size(); ++i) {
    while (!open_parents.empty() &&
           data.groups[i].parent_index != open_parents.back()) {
      pop_parent();
    }

    Group& group = data.groups[i];
    const int original_end_level = group.start_level + group.level_count;
    group.start_level += shift_state.running_shift;

    if (group.has_children) {
      open_parents.push_back(static_cast<int>(i));
    } else {
      ApplyMonotonicLeafGroupHeight(data, i, original_end_level, shift_state,
                                    observed_track_levels_);
      propagate_to_parent(i);
    }
  }

  while (!open_parents.empty()) {
    pop_parent();
  }

  shift_state.Finalize();

  RemapTimelineLevelsAfterShift(data, shift_state.old_total_levels,
                                shift_state.level_shift,
                                shift_state.running_shift);
  return shift_state.level_shift;
}

int Timeline::VisibleGroupIndex(const Group* group) const {
  if (IsVirtualHeader(group)) {
    return -1;
  }
  const int group_index = GetGroupIndex(group);
  if (group_index < 0 ||
      group_index >= static_cast<int>(timeline_data_.groups.size())) {
    return -1;
  }
  if (group_index < static_cast<int>(group_visible_.size()) &&
      !group_visible_[group_index]) {
    return -1;
  }
  return group_index;
}

std::optional<Timeline::ScrollAnchor> Timeline::CaptureScrollAnchor() const {
  if (flattened_groups_.empty()) {
    return std::nullopt;
  }

  const Group* first_concrete_track = nullptr;
  for (const Group* group : flattened_groups_) {
    if (VisibleGroupIndex(group) >= 0) {
      first_concrete_track = group;
      break;
    }
  }

  // NOMUTANTS(LCR): If first_concrete_track is null, all flattened groups are
  // virtual headers or invisible so no anchor can be captured, making
  // short-circuiting a semantic no-op.
  if (first_concrete_track == nullptr ||
      last_scroll_y_ < GetGroupTop(first_concrete_track)) {
    return std::nullopt;
  }

  auto it =
      std::lower_bound(flattened_groups_.begin(), flattened_groups_.end(),
                       last_scroll_y_, [this](const Group* group, Pixel y) {
                         return this->GetGroupBottom(group) <= y;
                       });

  // Advance past virtual headers and invisible groups to anchor on a concrete
  // visible track.
  while (it != flattened_groups_.end() && VisibleGroupIndex(*it) < 0) {
    ++it;
  }

  if (it == flattened_groups_.end()) {
    return std::nullopt;
  }

  const Group* const anchor_group = *it;
  const int anchor_index = GetGroupIndex(*it);
  ScrollAnchor anchor;
  anchor.group_key = GetScopedGroupKey(timeline_data_.groups, anchor_index);
  anchor.type = anchor_group->type;
  anchor.pid = anchor_group->pid;
  anchor.tid = anchor_group->tid;
  anchor.is_async = anchor_group->is_async;
  anchor.alternate_group_key = MakeAlternateTecGroupKey(
      timeline_data_.groups, static_cast<size_t>(anchor_index),
      anchor.group_key);
  if (anchor_group->parent_index >= 0 &&
      anchor_group->parent_index <
          static_cast<int>(timeline_data_.groups.size())) {
    anchor.parent_group_key =
        GetScopedGroupKey(timeline_data_.groups, anchor_group->parent_index);
    const int grandparent_index =
        timeline_data_.groups[anchor_group->parent_index].parent_index;
    if (grandparent_index >= 0 &&
        grandparent_index < static_cast<int>(timeline_data_.groups.size())) {
      anchor.grandparent_group_key =
          GetScopedGroupKey(timeline_data_.groups, grandparent_index);
    }
  }
  anchor.local_pixel_offset = last_scroll_y_ - GetGroupTop(anchor_group);
  return anchor;
}

int Timeline::FindVisibleGroupIndex(
    const GroupKey& target_key, Group::Type type, bool is_async,
    std::optional<std::pair<ProcessId, ThreadId>> track_id) const {
  int name_only_fallback = -1;
  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    if (i < group_visible_.size() && !group_visible_[i]) {
      continue;
    }
    const Group& group = timeline_data_.groups[i];
    if (group.is_async != is_async || group.type != type) {
      continue;
    }
    if (group.nesting_level != target_key.nesting_level ||
        group.name != target_key.name ||
        GetScopedGroupKey(timeline_data_.groups, i) != target_key) {
      continue;
    }
    if (!track_id.has_value()) {
      return static_cast<int>(i);
    }
    // Async tracks match by `(pid, name)` because their thread IDs are
    // synthetic or vary across slices; sync tracks match exact `(pid, tid)`.
    if (group.pid == track_id->first &&
        (is_async || group.tid == track_id->second)) {
      return static_cast<int>(i);
    }
    // Fall back to name-only matching for synthetic fixtures where both IDs
    // are unset (`pid == 0 && tid == 0`).
    if (name_only_fallback == -1 && group.pid == 0 && group.tid == 0) {
      name_only_fallback = static_cast<int>(i);
    }
  }
  return name_only_fallback;
}

void Timeline::RestoreScrollAnchor(const std::optional<ScrollAnchor>& anchor) {
  if (timeline_data_.groups.empty()) {
    last_scroll_y_ = 0.0f;
    return;
  }
  if (!anchor.has_value()) {
    last_scroll_y_ = std::max(0.0f, last_scroll_y_);
    return;
  }

  const std::optional<std::pair<ProcessId, ThreadId>> anchor_track_id =
      (anchor->pid != 0 || anchor->tid != 0)
          ? std::make_optional(std::make_pair(anchor->pid, anchor->tid))
          : std::nullopt;

  Pixel local_pixel_offset = anchor->local_pixel_offset;

  // Tier 1: Exact visible GroupKey match (preserving sync/async kind, group
  // type, and `(pid, tid)` when present), or visible alternate single/multi
  // TEC key for sync TEC flame tracks.
  int new_group_index = FindVisibleGroupIndex(
      anchor->group_key, anchor->type, anchor->is_async, anchor_track_id);
  if (new_group_index == -1 && anchor->alternate_group_key.has_value()) {
    new_group_index =
        FindVisibleGroupIndex(*anchor->alternate_group_key, Group::Type::kFlame,
                              /*is_async=*/false, anchor_track_id);
  }

  // Tier 2: Match visible Parent Track, or Grandparent Track if the parent
  // despawned or is hidden (e.g. `"TEC Tracks"` collapsing into single-TEC
  // view). Container tracks are always sync flame groups matched by key only.
  for (const std::optional<GroupKey>* ancestor_key :
       {&anchor->parent_group_key, &anchor->grandparent_group_key}) {
    if (new_group_index != -1) {
      break;
    }
    if (!ancestor_key->has_value()) {
      continue;
    }
    new_group_index = FindVisibleGroupIndex(**ancestor_key, Group::Type::kFlame,
                                            /*is_async=*/false);
    if (new_group_index != -1) {
      local_pixel_offset = 0.0f;
    }
  }

  // Tier 3: Match Nearest Preceding Surviving Track in visual order.
  if (new_group_index == -1) {
    for (auto it = flattened_groups_.rbegin(); it != flattened_groups_.rend();
         ++it) {
      const int group_index = VisibleGroupIndex(*it);
      if (group_index < 0) {
        continue;
      }
      if (GetGroupTop(*it) <= last_scroll_y_) {
        new_group_index = group_index;
        local_pixel_offset = 0.0f;
        break;
      }
    }
  }

  // Tier 4: Apply Compensated Scroll Offset or Clamp to Bounds.
  if (new_group_index != -1) {
    const Pixel track_height = group_heights_[new_group_index];
    local_pixel_offset = std::min(local_pixel_offset,
                                  std::max(0.0f, track_height - kEventHeight));
    last_scroll_y_ =
        std::max(0.0f, GetGroupTop(&timeline_data_.groups[new_group_index]) +
                           local_pixel_offset);
  } else {
    last_scroll_y_ = std::max(0.0f, last_scroll_y_);
  }
}

void Timeline::CaptureSelectionStateIfNeeded() {
  if (saved_selection_state_.has_value()) {
    return;
  }
  if (selected_event_index_ >= 0 && static_cast<size_t>(selected_event_index_) <
                                        timeline_data_.total_events()) {
    SavedSelectionState state;
    state.event_id = GetEventIdFromData(timeline_data_, selected_event_index_);
    const int level = timeline_data_.GetEntryLevelSafe(selected_event_index_);
    if (level >= 0) {
      if (const Group* grp = timeline_data_.FindGroupForLevel(level)) {
        state.pid = grp->pid;
        state.tid = grp->tid;
        state.group_name = grp->name;
      }
    }
    state.name = std::string(GetEventName(selected_event_index_));
    state.start = timeline_data_.EntryStartUs(selected_event_index_);
    state.dur = timeline_data_.EntryTotalUs(selected_event_index_);
    if (dependencies_.event_index == selected_event_index_) {
      state.has_dependencies = true;
      state.operand_names = dependencies_.operand_names;
      state.consumer_names = dependencies_.consumer_names;
    }
    saved_selection_state_ = std::move(state);
  }
}

void Timeline::ReleaseTimelineEntriesPreservingState() {
  ReleaseTimelineEntriesPreservingStateInternal(/*preserve_groups=*/true);
}

void Timeline::ReleaseTimelineEntriesPreservingStateInternal(
    bool preserve_groups) {
  observed_track_levels_.SyncSingleTecExpandedStates(timeline_data_.groups);
  CaptureSelectionStateIfNeeded();
  const size_t entry_count = GetEntryCount();
  const bool should_try_stash = stash_full_overview_on_next_update_ &&
                                incremental_fetch_enabled_ &&
                                !saved_full_overview_.has_value() &&
                                entry_count > 0;
  const bool overview_is_compacted =
      should_try_stash && (is_compacted_ || overview_is_compacted_ ||
                           HasRawEventsCompactedLevels());
  const size_t uncompacted_stash_limit = std::min(
      max_uncompacted_overview_entries_, kMaxUncompactedOverviewStashEntries);
  const OverviewBudgetCheck stash_budget =
      should_try_stash
          ? CheckUncompactedOverviewBudget(uncompacted_stash_limit)
          : OverviewBudgetCheck{};
  const bool exceeds_stash_limits = stash_budget.exceeds;
  bool can_stash_overview =
      should_try_stash && (overview_is_compacted || !exceeds_stash_limits);
  bool stashed_gpu_instances_dirty = false;
  if (can_stash_overview && exceeds_stash_limits) {
    // Recolor before compaction discards non-dominant raw events so MIP tiles
    // preserve multi-event blended colors under the new palette.
    const bool palette_changed =
        cached_trace_colors_version_ != palette_.GetTraceVersion();
    if (palette_changed) {
      RecolorMipAndEntryColorsOnPaletteChange();
    }
    const bool compacted = CompactTimelineDataToMipOverviewInternal(
        uncompacted_stash_limit, OverviewCompactionMode::kStashSnapshot,
        stash_budget.retained_bytes);
    if (!HasRawEventsCompactedLevels()) {
      // Stash compaction dropped no entries and the overview still exceeds the
      // stash limits; release entry memory instead of stashing an oversized
      // copy before the filtered refetch allocates.
      can_stash_overview = false;
    } else if (palette_changed || compacted) {
      // Defer rebuilding and uploading GPU instances until restore so stashing
      // ahead of a filtered refetch neither allocates nor performs a redundant
      // WebGPU upload.
      ReleaseContainer(gpu_flame_instances_);
      stashed_gpu_instances_dirty = true;
    }
  }
  if (can_stash_overview) {
    const bool has_compacted_levels = HasRawEventsCompactedLevels();
    std::vector<Group> original_groups;
    if (preserve_groups) {
      // Standalone callers (e.g., DataProvider releasing old entries prior to
      // UpdateTimelineData()) need the original `timeline_data_.groups` vector
      // buffer kept in place so `flattened_groups_` Group* pointers remain
      // valid until `UpdateTimelineData()` captures the scroll anchor.
      original_groups.swap(timeline_data_.groups);
    }
    saved_full_overview_ = SavedFullOverview{
        .data = std::move(timeline_data_),
        .entry_colors = std::move(entry_colors_),
        .group_accent_colors = std::move(group_accent_colors_),
        .cached_trace_colors_version = cached_trace_colors_version_,
        .level_mip_pyramids = std::move(level_mip_pyramids_),
        .process_utilization_pyramids =
            std::move(process_utilization_pyramids_),
        .gpu_flame_instances = std::move(gpu_flame_instances_),
        .gpu_flame_instances_dirty = stashed_gpu_instances_dirty,
        .fetched_data_time_range =
            overview_fetched_data_time_range_ != TimeRange::Zero()
                ? overview_fetched_data_time_range_
                : fetched_data_time_range_,
        .data_time_range = overview_data_time_range_ != TimeRange::Zero()
                               ? overview_data_time_range_
                               : data_time_range_,
        .full_trace_loaded =
            has_compacted_levels ? false : overview_full_trace_loaded_,
        .is_compacted = overview_is_compacted,
        .window_at_full_resolution =
            has_compacted_levels ? false : overview_window_at_full_resolution_,
    };
    timeline_data_ = FlameChartTimelineData{};
    if (preserve_groups) {
      saved_full_overview_->data.groups = original_groups;
      for (Group& group : original_groups) {
        ReleaseContainer(group.local_name_ids);
      }
      timeline_data_.groups.swap(original_groups);
    }
  } else {
    timeline_data_.ReleaseEntryMemory();
    ReleaseContainer(entry_colors_);
    ReleaseContainer(group_accent_colors_);
    ReleaseContainer(level_mip_pyramids_);
    ReleaseContainer(process_utilization_pyramids_);
    ReleaseContainer(gpu_flame_instances_);
  }
  stash_full_overview_on_next_update_ = false;
  is_full_overview_data_ = false;
  // Clear dangling selection directly without resetting
  // `saved_selection_state_`, which holds the identity captured above for the
  // next `UpdateTimelineData()`.
  selected_event_index_ = -1;
  hovered_event_index_ = -1;
  event_index_to_scroll_to_ = -1;
  dependencies_ = {};
  for (SearchResult& result : search_results_) {
    result.loaded_index = -1;
  }
  matching_event_indices_.release();
  selected_event_indices_.release();
}

int Timeline::ReconcileSearchResultsAndSelection(
    const std::optional<SavedSelectionState>& saved_selection,
    bool update_result_levels) {
  const bool has_selection = saved_selection.has_value();
  const int num_loaded = static_cast<int>(std::min(
      timeline_data_.entry_event_ids.size(), timeline_data_.total_events()));
  absl::flat_hash_map<EventId, int> event_id_to_loaded_index;
  absl::flat_hash_set<EventId> wanted_ids;
  for (const SearchResult& result : search_results_) {
    if (result.event_id != 0) {
      wanted_ids.insert(result.event_id);
    }
  }
  if (has_selection && saved_selection->event_id != 0) {
    wanted_ids.insert(saved_selection->event_id);
  }
  if (!wanted_ids.empty()) {
    event_id_to_loaded_index.reserve(
        std::min(wanted_ids.size(), static_cast<size_t>(num_loaded)));
    for (int i = 0; i < num_loaded; ++i) {
      const EventId event_id = timeline_data_.entry_event_ids[i];
      if (wanted_ids.contains(event_id)) {
        event_id_to_loaded_index.try_emplace(event_id, i);
      }
    }
  }

  std::optional<FallbackMap> lazy_loaded_events;
  auto ensure_fallback_map = [&]() -> const FallbackMap& {
    if (!lazy_loaded_events.has_value()) {
      absl::flat_hash_set<FallbackKey> wanted_keys;
      wanted_keys.reserve(search_results_.size() + (has_selection ? 1 : 0));
      for (const SearchResult& result : search_results_) {
        if (!event_id_to_loaded_index.contains(result.event_id)) {
          wanted_keys.emplace(result.pid, result.tid, result.name);
        }
      }
      if (has_selection) {
        wanted_keys.emplace(saved_selection->pid, saved_selection->tid,
                            saved_selection->name);
      }
      lazy_loaded_events = BuildFallbackMap(timeline_data_, wanted_keys);
    }
    return *lazy_loaded_events;
  };

  matching_event_indices_.clear();
  if (!search_results_.empty()) {
    matching_event_indices_.reserve(GetEntryCount());
  }
  for (SearchResult& result : search_results_) {
    if (const auto it = event_id_to_loaded_index.find(result.event_id);
        it != event_id_to_loaded_index.end()) {
      result.loaded_index = it->second;
    } else {
      result.loaded_index = FindFallbackMatchedIndex(
          ensure_fallback_map(), timeline_data_, result.pid, result.tid,
          result.name, result.start_time, result.duration);
      if (result.loaded_index != -1) {
        result.event_id =
            GetEventIdFromData(timeline_data_, result.loaded_index);
      }
    }
    if (result.loaded_index != -1) {
      if (update_result_levels) {
        result.level = timeline_data_.GetEntryLevelSafe(result.loaded_index);
      }
      matching_event_indices_.insert(result.loaded_index);
    }
  }

  if (!has_selection) {
    return -1;
  }

  int new_selected_index = -1;
  if (saved_selection->event_id != 0) {
    if (const auto it =
            event_id_to_loaded_index.find(saved_selection->event_id);
        it != event_id_to_loaded_index.end()) {
      new_selected_index = it->second;
    }
  }
  if (new_selected_index != -1) {
    if (const Group* grp = timeline_data_.FindGroupForLevel(
            timeline_data_.GetEntryLevelSafe(new_selected_index))) {
      if (grp->pid != saved_selection->pid ||
          grp->tid != saved_selection->tid ||
          (!saved_selection->group_name.empty() &&
           grp->name != saved_selection->group_name)) {
        new_selected_index = -1;
      }
    }
  }
  if (new_selected_index == -1) {
    new_selected_index = FindFallbackMatchedIndex(
        ensure_fallback_map(), timeline_data_, saved_selection->pid,
        saved_selection->tid, saved_selection->name, saved_selection->start,
        saved_selection->dur, saved_selection->group_name);
  }
  return new_selected_index;
}

void Timeline::SetTimelineData(FlameChartTimelineData data) {
  UpdateTimelineData([&]() { return std::move(data); });
}

void Timeline::UpdateTimelineData(
    absl::FunctionRef<FlameChartTimelineData()> builder) {
  // A track drag refers to tracks by their indices in the current data.
  CancelTrackDrag();

  // Finish any active accordion transition before capturing the scroll anchor
  // so group offsets are monotonic, and snap the incoming reload.
  FinishLayoutTransition();
  animate_next_layout_ = false;
  observed_track_levels_.SyncSingleTecExpandedStates(timeline_data_.groups);

  // Capture anchor track and local pixel offset prior to updating layout.
  const std::optional<ScrollAnchor> scroll_anchor =
      is_incremental_loading_ ? CaptureScrollAnchor() : std::nullopt;

  // Capture selection 5-tuple (and any active HLO dependencies) prior to
  // releasing/replacing timeline_data_. Keep `saved_selection_state_`
  // populated across `ReleaseTimelineEntriesPreservingStateInternal()` so its
  // internal `CaptureSelectionStateIfNeeded()` does not re-populate and leak
  // stale selection state after this reload finishes.
  CaptureSelectionStateIfNeeded();

  // Release old entry columns, sparse maps, CSR, flows, entry_colors_, and
  // level_mip_pyramids_ before allocating new layout, colors, and pyramids.
  // The scroll anchor was already captured above, so groups can be moved
  // directly into `saved_full_overview_` without copying.
  ReleaseTimelineEntriesPreservingStateInternal(/*preserve_groups=*/false);
  flattened_groups_.clear();
  ReleaseContainer(timeline_data_.groups);
  last_refetch_cancelled_by_overview_restore_ = false;
  ClearRefetchTrackingState();

  std::optional<SavedSelectionState> saved_selection =
      std::move(saved_selection_state_);
  saved_selection_state_.reset();
  const bool had_selected_event = saved_selection.has_value();
  const bool had_selected_event_dependencies =
      had_selected_event && saved_selection->has_dependencies;
  const absl::string_view selected_name =
      had_selected_event ? absl::string_view(saved_selection->name)
                         : absl::string_view();

  FlameChartTimelineData data = builder();
  // Fallback clear for callers that reset a timeline by passing empty data
  // directly (without invoking `ResetForNewDataset()` or
  // `DataProvider::Reset()`). Skip during incremental loads and MPMD windows
  // where transient empty slices (e.g. idle unranked processes) must retain
  // previously observed track heights.
  if (data.groups.empty() && !is_incremental_loading_ &&
      !mpmd_pipeline_view_enabled_) {
    observed_track_levels_.Clear();
  }
  NormalizeGroupHierarchyMetadata(data);
  StabilizeCounterTracks(data);
  ApplyMonotonicGroupHeights(data);

  // Pre-calculate the level positions to avoid partial state and per-frame
  // layout recalculations before saving the newly arrived timeline_data.
  UpdateLevelPositions(data);
  timeline_data_ = std::move(data);
  counter_track_colors_dirty_ = true;
  timeline_data_.RebuildLevelToGroupIndex();
  RebuildEntryColors();
  std::optional<size_t> precomputed_retained_bytes;
  if (full_fidelity_mode_) {
    const OverviewBudgetCheck budget = CheckUncompactedOverviewBudget(
        EffectiveMaxUncompactedOverviewEntries());
    precomputed_retained_bytes = budget.retained_bytes;
    if (budget.exceeds) {
      full_fidelity_mode_ = false;
      incremental_fetch_enabled_ = true;
      if (!is_refetch_in_flight_) {
        is_compacted_ = true;
        full_trace_loaded_ = false;
        window_at_full_resolution_ = false;
      }
    }
  }
  BuildLevelMipPyramids();

  RestoreScrollAnchor(scroll_anchor);

  // Reconcile loaded_index for all search results (and active selection if
  // search navigation is not overriding it) against the new timeline_data_.
  const bool resolve_selection = !pending_navigation_event_id_.has_value() &&
                                 current_search_result_index_ < 0 &&
                                 had_selected_event;
  const int new_selected_index = ReconcileSearchResultsAndSelection(
      resolve_selection ? saved_selection : std::nullopt,
      /*update_result_levels=*/false);

  if (pending_navigation_event_id_.has_value()) {
    int matched_index = -1;
    if (current_search_result_index_ >= 0 &&
        current_search_result_index_ <
            static_cast<int>(search_results_.size())) {
      matched_index =
          search_results_.at(current_search_result_index_).loaded_index;
    }

    if (matched_index != -1) {
      ZoomEvent(matched_index);
      pending_navigation_event_id_.reset();
    }
  } else if (current_search_result_index_ >= 0 &&
             current_search_result_index_ <
                 static_cast<int>(search_results_.size())) {
    const SearchResult& active =
        search_results_.at(current_search_result_index_);
    SetSelectedEventIndex(active.loaded_index);
  } else if (current_search_result_index_ >= 0) {
    SetSelectedEventIndex(-1);
  } else if (had_selected_event) {
    SetSelectedEventIndex(new_selected_index);
  } else if (current_search_result_index_ < 0) {
    SetSelectedEventIndex(-1);
  }

  CompactTimelineDataToMipOverview(precomputed_retained_bytes);
  UploadGpuFlameInstances();

  // Resolves the dependencies again if the same op is still selected, unless a
  // selection handler already set them for the new selection during
  // `ZoomEvent`. This runs after the compaction above, so the resolved event
  // indices refer to the events that are kept.
  if (had_selected_event_dependencies && dependencies_.event_index == -1 &&
      selected_event_index_ >= 0 &&
      selected_event_index_ < static_cast<int>(GetEntryCount()) &&
      GetEventName(selected_event_index_) == selected_name) {
    SetSelectedEventDependencies(std::move(saved_selection->operand_names),
                                 std::move(saved_selection->consumer_names));
  } else if (had_selected_event_dependencies && selected_event_index_ == -1) {
    EmitSelectedEventDependencies();
  }

  if (is_incremental_loading_) {
    should_restore_scroll_ = true;
  }

  minimap_schedule_dirty_ = true;
  SyncMinimapState();

  if (redraw_callback_) redraw_callback_();
}

namespace {

ImU32 LookupEventColor(const FlameChartTimelineData& data,
                       const std::vector<ImU32>& entry_colors,
                       uint64_t cached_trace_colors_version,
                       const ColorPalette& palette,
                       const Group* absl_nullable group, int event_index) {
  if (event_index < 0) {
    return GetColorForId("", palette.GetTraceColors());
  }
  const size_t idx = static_cast<size_t>(event_index);
  if (cached_trace_colors_version == palette.GetTraceVersion()) {
    if (!data.interned_string_pool.empty()) {
      if (idx < data.total_events()) {
        const uint32_t name_idx = (group != nullptr)
                                      ? data.EntryNameId(*group, idx)
                                      : data.EntryNameId(idx);
        if (name_idx < entry_colors.size()) {
          return entry_colors[name_idx];
        }
      }
    } else if (idx < entry_colors.size()) {
      return entry_colors[idx];
    }
  }
  const absl::string_view name = (group != nullptr)
                                     ? data.GetEntryName(*group, idx)
                                     : data.GetEntryName(idx);
  return GetColorForId(name, palette.GetTraceColors());
}

void BuildGroupAccentColorsForData(
    const FlameChartTimelineData& data, const std::vector<ImU32>& entry_colors,
    uint64_t cached_trace_colors_version, const ColorPalette& palette,
    std::vector<ImU32>& group_accent_colors) {
  // Bounds the work per track on huge traces: the dominant color is a visual
  // hint, so a uniform sample of a track's events is accurate enough.
  constexpr size_t kMaxSampledEventsPerGroup = 8192;

  const size_t group_count = data.groups.size();
  const size_t total_events = data.total_events();
  group_accent_colors.assign(group_count, 0);
  std::pair<ImU32, double> color_weights[kMaxColors];
  size_t color_weights_count = 0;
  auto add_color_weight = [&](ImU32 color, double weight) {
    for (size_t k = 0; k < color_weights_count; ++k) {
      if (color_weights[k].first == color) {
        color_weights[k].second += weight;
        return;
      }
    }
    if (color_weights_count < kMaxColors) {
      color_weights[color_weights_count++] = {color, weight};
    }
  };
  for (size_t group_index = 0; group_index < group_count; ++group_index) {
    const Group& group = data.groups[group_index];
    if (group.type != Group::Type::kFlame ||
        group.nesting_level == kProcessNestingLevel) {
      continue;
    }
    color_weights_count = 0;
    const int start_level = std::max(0, group.start_level);
    const int end_level =
        std::min(Timeline::GetNextGroupStartLevel(data, group_index),
                 data.total_levels());
    size_t group_event_count = 0;
    for (int level = start_level; level < end_level; ++level) {
      group_event_count += data.LevelEventCount(level);
    }
    // A single stride across all levels keeps the sample uniform, so levels
    // keep their relative weights.
    const size_t stride =
        std::max<size_t>(1, group_event_count / kMaxSampledEventsPerGroup);
    for (int level = start_level; level < end_level; ++level) {
      const LevelEventsView events = data.LevelEvents(level);
      for (size_t i = 0; i < events.size(); i += stride) {
        const int event_index = events[i];
        if (event_index < 0 ||
            static_cast<size_t>(event_index) >= total_events) {
          continue;
        }
        const ImU32 color =
            LookupEventColor(data, entry_colors, cached_trace_colors_version,
                             palette, &group, event_index);
        // Weight by duration so the accent matches the color that covers the
        // most area on the canvas.
        const double weight = std::max(data.EntryTotalUs(event_index), 1e-3);
        add_color_weight(color, weight);
      }
    }
    if (color_weights_count > 0) {
      size_t best_idx = 0;
      for (size_t k = 1; k < color_weights_count; ++k) {
        if (color_weights[best_idx].second < color_weights[k].second) {
          best_idx = k;
        }
      }
      group_accent_colors[group_index] = color_weights[best_idx].first;
    }
  }
}

void BuildEntryAndGroupAccentColors(const FlameChartTimelineData& data,
                                    const ColorPalette& palette,
                                    std::vector<ImU32>& entry_colors,
                                    std::vector<ImU32>& group_accent_colors,
                                    uint64_t& cached_trace_colors_version) {
  const absl::Span<const ImU32> trace_colors = palette.GetTraceColors();
  cached_trace_colors_version = palette.GetTraceVersion();
  if (!data.interned_string_pool.empty()) {
    const size_t n = data.interned_string_pool.size();
    entry_colors.resize(n);
    for (size_t i = 0; i < n; ++i) {
      entry_colors[i] =
          GetColorForId(data.interned_string_pool[i], trace_colors);
    }
  } else {
    const size_t n = data.entry_names.size();
    entry_colors.resize(n);
    absl::string_view last_name;
    ImU32 last_color = 0;
    bool has_last = false;
    for (size_t i = 0; i < n; ++i) {
      const std::string& name = data.entry_names[i];
      if (!has_last || name != last_name) {
        last_name = name;
        last_color = GetColorForId(name, trace_colors);
        has_last = true;
      }
      entry_colors[i] = last_color;
    }
  }
  BuildGroupAccentColorsForData(data, entry_colors, cached_trace_colors_version,
                                palette, group_accent_colors);
}

void BuildSingleLevelMipPyramid(const FlameChartTimelineData& data, int lvl,
                                const std::vector<ImU32>& entry_colors,
                                uint64_t cached_trace_colors_version,
                                const ColorPalette& palette,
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
    const ImU32 c = LookupEventColor(
        data, entry_colors, cached_trace_colors_version, palette, grp, idx);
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
    const std::vector<ImU32>& entry_colors,
    const std::vector<ImU32>& group_accent_colors,
    uint64_t cached_trace_colors_version, const ColorPalette& palette,
    ImU32 default_trace_color, Timeline::LevelMipPyramid& pyr) {
  const Group* const grp = data.FindGroupForLevel(lvl);
  ImU32 fallback_color = default_trace_color;
  if (grp != nullptr) {
    const size_t group_idx = static_cast<size_t>(grp - data.groups.data());
    if (group_accent_colors[group_idx] != 0) {
      fallback_color = group_accent_colors[group_idx];
    }
  }
  for (Timeline::LevelMipLevel& mip : pyr.levels) {
    for (Timeline::LevelMipTile& tile : mip.tiles) {
      if (tile.dominant_event_index >= 0) {
        tile.blended_color =
            LookupEventColor(data, entry_colors, cached_trace_colors_version,
                             palette, grp, tile.dominant_event_index);
      } else {
        tile.blended_color = fallback_color;
      }
    }
  }
}

void RecolorMipPyramidsForData(
    const FlameChartTimelineData& data, const std::vector<ImU32>& entry_colors,
    const std::vector<ImU32>& group_accent_colors,
    uint64_t cached_trace_colors_version, const ColorPalette& palette,
    size_t min_events_for_mip_pyramid, absl::Span<const int> mip_bin_counts,
    std::vector<Timeline::LevelMipPyramid>& pyramids) {
  const int num_levels = data.total_levels();
  pyramids.resize(static_cast<size_t>(num_levels));
  const ImU32 default_trace_color = palette.GetTraceColor(0).value_or(kBlue80);
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    Timeline::LevelMipPyramid& pyr = pyramids[lvl];
    if (!pyr.raw_events_compacted) {
      BuildSingleLevelMipPyramid(data, lvl, entry_colors,
                                 cached_trace_colors_version, palette,
                                 min_events_for_mip_pyramid, mip_bin_counts,
                                 pyr);
    } else {
      RecolorCompactedLevelMipPyramid(
          data, lvl, entry_colors, group_accent_colors,
          cached_trace_colors_version, palette, default_trace_color, pyr);
    }
  }
}

}  // namespace

void Timeline::RebuildEntryColors() {
  BuildEntryAndGroupAccentColors(timeline_data_, palette_, entry_colors_,
                                 group_accent_colors_,
                                 cached_trace_colors_version_);
}

void Timeline::RecolorSavedFullOverviewIfNeeded() {
  if (!saved_full_overview_.has_value() ||
      saved_full_overview_->cached_trace_colors_version ==
          palette_.GetTraceVersion()) {
    return;
  }
  BuildEntryAndGroupAccentColors(
      saved_full_overview_->data, palette_, saved_full_overview_->entry_colors,
      saved_full_overview_->group_accent_colors,
      saved_full_overview_->cached_trace_colors_version);
  RecolorMipPyramidsForData(
      saved_full_overview_->data, saved_full_overview_->entry_colors,
      saved_full_overview_->group_accent_colors,
      saved_full_overview_->cached_trace_colors_version, palette_,
      kMinEventsForMipPyramid, kMipBinCounts,
      saved_full_overview_->level_mip_pyramids);
  ReleaseContainer(saved_full_overview_->gpu_flame_instances);
  saved_full_overview_->gpu_flame_instances_dirty = true;
}

void Timeline::BorrowOverviewMipPyramids() {
  if (!saved_full_overview_.has_value() || !has_active_track_filter_) {
    return;
  }
  RecolorSavedFullOverviewIfNeeded();
  const int num_levels = static_cast<int>(level_mip_pyramids_.size());
  const FlameChartTimelineData& saved_data = saved_full_overview_->data;
  const std::vector<LevelMipPyramid>& saved_pyramids =
      saved_full_overview_->level_mip_pyramids;
  const std::vector<ImU32>& saved_accents =
      saved_full_overview_->group_accent_colors;
  auto is_borrowable_leaf_flame_group = [](const Group& group) {
    return (group.nesting_level == kThreadNestingLevel ||
            group.nesting_level == kSubTrackNestingLevel) &&
           group.type == Group::Type::kFlame && !group.has_children;
  };
  using SavedGroupKey = std::tuple<GroupKey, ProcessId, ThreadId>;
  absl::flat_hash_map<SavedGroupKey, size_t> saved_group_by_key;
  saved_group_by_key.reserve(saved_data.groups.size());
  for (size_t i = 0; i < saved_data.groups.size(); ++i) {
    const Group& saved_group = saved_data.groups[i];
    if (!is_borrowable_leaf_flame_group(saved_group)) {
      continue;
    }
    saved_group_by_key[{GetScopedGroupKey(saved_data.groups, i),
                        saved_group.pid, saved_group.tid}] = i;
  }

  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    const Group& group = timeline_data_.groups[i];
    if (!is_borrowable_leaf_flame_group(group)) {
      continue;
    }
    if ((group.pid != 0 || group.tid != 0) &&
        loaded_active_tracks_.contains({group.pid, group.tid})) {
      continue;
    }
    const auto it = saved_group_by_key.find(
        {GetScopedGroupKey(timeline_data_.groups, i), group.pid, group.tid});
    if (it == saved_group_by_key.end()) {
      continue;
    }
    const size_t saved_idx = it->second;
    if (group_accent_colors_[i] == 0 && saved_accents[saved_idx] != 0) {
      group_accent_colors_[i] = saved_accents[saved_idx];
    }
    const Group& saved_group = saved_data.groups[saved_idx];
    const int cur_start = std::max(0, group.start_level);
    const int saved_start = std::max(0, saved_group.start_level);
    const int cur_end =
        std::min(GetNextGroupStartLevel(timeline_data_, static_cast<int>(i)),
                 num_levels);
    const int saved_end = std::min(
        GetNextGroupStartLevel(saved_data, static_cast<int>(saved_idx)),
        static_cast<int>(saved_pyramids.size()));
    const int count = std::min(cur_end - cur_start, saved_end - saved_start);
    for (int r = 0; r < count; ++r) {
      const int cur_lvl = cur_start + r;
      const int saved_lvl = saved_start + r;
      if (timeline_data_.LevelEventCount(cur_lvl) > 0 ||
          !saved_pyramids[saved_lvl].has_pyramid) {
        continue;
      }
      LevelMipPyramid borrowed = saved_pyramids[saved_lvl];
      borrowed.raw_events_compacted = true;
      borrowed.raw_gpu_instance_offset = UINT32_MAX;
      ReleaseContainer(borrowed.raw_prefix_max_ends);
      for (LevelMipLevel& mip : borrowed.levels) {
        mip.gpu_instance_offset = 0;
        for (LevelMipTile& tile : mip.tiles) {
          tile.dominant_event_index = -1;
        }
      }
      level_mip_pyramids_[cur_lvl] = std::move(borrowed);
    }
  }
}

void Timeline::RecolorMipAndEntryColorsOnPaletteChange() {
  RebuildEntryColors();
  RecolorSavedFullOverviewIfNeeded();
  RecolorMipPyramidsForData(timeline_data_, entry_colors_, group_accent_colors_,
                            cached_trace_colors_version_, palette_,
                            kMinEventsForMipPyramid, kMipBinCounts,
                            level_mip_pyramids_);
  BorrowOverviewMipPyramids();
}

void Timeline::RefreshMipAndEntryColorsOnPaletteChange() {
  RecolorMipAndEntryColorsOnPaletteChange();
  UploadGpuFlameInstances();
}

size_t Timeline::FindFirstVisibleEventIndex(int global_level,
                                            LevelEventsView events,
                                            Microseconds min_end_time,
                                            bool include_equal) const {
  if (events.empty()) return 0;
  if (global_level >= 0 &&
      static_cast<size_t>(global_level) < level_mip_pyramids_.size()) {
    const std::vector<Microseconds>& prefix_max =
        level_mip_pyramids_[global_level].raw_prefix_max_ends;
    bool matches_level = false;
    if (events.is_contiguous()) {
      if (timeline_data_.HasContiguousLevelOrder()) {
        const auto [lvl_start, lvl_end] =
            timeline_data_.LevelEventRange(global_level);
        matches_level = (events.start_index() == lvl_start &&
                         lvl_end - lvl_start == events.size());
      }
    } else {
      const absl::Span<const int> level_span =
          timeline_data_.level_events(global_level);
      matches_level = (!timeline_data_.HasContiguousLevelOrder() &&
                       level_span.data() == events.raw_span().data() &&
                       level_span.size() == events.size());
    }
    if (!prefix_max.empty() && prefix_max.size() == events.size() &&
        matches_level) {
      const std::vector<Microseconds>::const_iterator it =
          include_equal
              ? std::lower_bound(prefix_max.begin(), prefix_max.end(),
                                 min_end_time)
              : std::upper_bound(prefix_max.begin(), prefix_max.end(),
                                 min_end_time);
      return static_cast<size_t>(it - prefix_max.begin());
    }
  }
  const size_t total_events = timeline_data_.total_events();
  return events.PartitionPoint([&](int event_index) {
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      return false;
    }
    const Microseconds end =
        timeline_data_.EntryStartUs(event_index) +
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    return include_equal ? (end < min_end_time) : (end <= min_end_time);
  });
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
    for (int lvl = 0; lvl < num_levels; ++lvl) {
      BuildSingleLevelMipPyramid(timeline_data_, lvl, entry_colors_,
                                 cached_trace_colors_version_, palette_,
                                 kMinEventsForMipPyramid, kMipBinCounts,
                                 level_mip_pyramids_[lvl]);
    }
  }

  BorrowOverviewMipPyramids();
  BuildProcessUtilizationPyramids();
}

void Timeline::UploadGpuFlameInstances() {
  gpu_flame_instances_.clear();
  const int num_levels = timeline_data_.total_levels();
  if (num_levels == 0 ||
      level_mip_pyramids_.size() != static_cast<size_t>(num_levels)) {
    return;
  }

  const size_t total_events = timeline_data_.total_events();
  const bool include_raw_events = total_events > 0 && total_events <= 400000;

  size_t total_instances = 0;
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    const auto& pyr = level_mip_pyramids_[lvl];
    for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
      total_instances += pyr.levels[m].tiles.size();
    }
    if (include_raw_events) {
      total_instances += timeline_data_.LevelEventCount(lvl);
    }
  }
  if (total_instances == 0) {
    return;
  }

  gpu_flame_instances_.reserve(total_instances);
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    const Group* grp = timeline_data_.FindGroupForLevel(lvl);
    for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
      LevelMipLevel& mip = pyr.levels[m];
      mip.gpu_instance_offset =
          static_cast<uint32_t>(gpu_flame_instances_.size());
      for (const auto& tile : mip.tiles) {
        const float start_hi = static_cast<float>(tile.min_start);
        const float start_lo =
            static_cast<float>(tile.min_start - static_cast<double>(start_hi));
        const double end = std::max(tile.min_start, tile.max_end);
        const float end_hi = static_cast<float>(end);
        const float end_lo =
            static_cast<float>(end - static_cast<double>(end_hi));
        const uint32_t col =
            (tile.blended_color != 0)
                ? tile.blended_color
                : (tile.dominant_event_index >= 0
                       ? GetEventColor(grp, tile.dominant_event_index)
                       : 0u);
        gpu_flame_instances_.push_back(CachedGpuFlameInstance{
            .start_hi = start_hi,
            .start_lo = start_lo,
            .end_hi = end_hi,
            .end_lo = end_lo,
            .color = col,
        });
      }
    }
    if (include_raw_events) {
      const LevelEventsView events = timeline_data_.LevelEvents(lvl);
      pyr.raw_gpu_instance_offset =
          static_cast<uint32_t>(gpu_flame_instances_.size());
      for (size_t k = 0; k < events.size(); ++k) {
        const int idx = events[k];
        if (idx >= 0 && static_cast<size_t>(idx) < total_events) {
          const double s = timeline_data_.EntryStartUs(idx);
          const float start_hi = static_cast<float>(s);
          const float start_lo =
              static_cast<float>(s - static_cast<double>(start_hi));
          const double raw_dur = timeline_data_.EntryTotalUs(idx);
          const double e = s + std::max(0.0, raw_dur);
          const float end_hi = static_cast<float>(e);
          const float end_lo =
              static_cast<float>(e - static_cast<double>(end_hi));
          const uint32_t col =
              (raw_dur <= 1e-06) ? 0u : GetEventColor(grp, idx);
          gpu_flame_instances_.push_back(CachedGpuFlameInstance{
              .start_hi = start_hi,
              .start_lo = start_lo,
              .end_hi = end_hi,
              .end_lo = end_lo,
              .color = col,
          });
        } else {
          gpu_flame_instances_.push_back(CachedGpuFlameInstance{});
        }
      }
    } else {
      pyr.raw_gpu_instance_offset = UINT32_MAX;
    }
  }

#ifdef __EMSCRIPTEN__
  // The cached instances are uploaded through a reinterpret_cast, so the two
  // structs must have identical layouts. Check field offsets as well as size so
  // that a reordering (for example, swapping end_hi and end_lo) fails to build.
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
  ImGui_ImplWGPU_UploadFlameInstances(
      reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
          gpu_flame_instances_.data()),
      gpu_flame_instances_.size());
#endif
}

bool Timeline::HasGpuFlameInstanceBuffer() const {
  if (gpu_flame_instances_.empty()) {
    return false;
  }
  if (force_gpu_flame_batch_mode_for_test_) {
    return true;
  }
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_HasFlameInstanceBuffer();
#else
  return false;
#endif
}

void Timeline::AddGpuFlameBatch(ImDrawList* draw_list,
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
                               });
#endif
}

namespace {

template <typename T>
uint64_t VectorAllocatedBytes(const std::vector<T>& vec) {
  return static_cast<uint64_t>(vec.capacity()) * sizeof(T);
}

template <typename Map>
uint64_t FlatHashMapAllocatedBytes(const Map& map) {
  return static_cast<uint64_t>(map.capacity()) *
         (sizeof(typename Map::value_type) + 1);
}

uint64_t HeapStringBytes(const std::string& str) {
  const size_t sso_capacity = std::string().capacity();
  return str.capacity() > sso_capacity ? static_cast<uint64_t>(str.capacity())
                                       : 0ULL;
}

uint64_t StringVectorAllocatedBytes(const std::vector<std::string>& vec) {
  uint64_t total = VectorAllocatedBytes(vec);
  for (const std::string& str : vec) {
    total += HeapStringBytes(str);
  }
  return total;
}

template <typename T>
uint64_t NestedVectorAllocatedBytes(const std::vector<std::vector<T>>& outer) {
  uint64_t total = VectorAllocatedBytes(outer);
  for (const std::vector<T>& inner : outer) {
    total += VectorAllocatedBytes(inner);
  }
  return total;
}

}  // namespace

void FlameChartTimelineData::ReleaseEntryMemory() {
  ForEachEntryColumn([](auto& col) { ReleaseContainer(col); });
  ForEachSparseEntryMap([](auto& map) { ReleaseContainer(map); });
  non_zero_uids_by_event_index.release();
  ReleaseCompactColumns();
  sparse_entry_group_ids.release();
  sparse_entry_hlo_module_indices.release();
  sparse_entry_hlo_op_indices.release();
  ReleaseContainer(hlo_module_intervals);
  ReleaseContainer(hlo_op_intervals);
  ReleaseContainer(hlo_track_rules);
  sparse_self_times.release();
  ReleaseContainer(level_event_indices);
  ReleaseContainer(level_offsets);
  ReleaseContainer(level_stats);
  ReleaseContainer(flow_lines);
  ReleaseContainer(flow_ids_by_event_id);
  ReleaseContainer(flow_lines_by_flow_id);
  ReleaseContainer(flow_line_ranges_by_flow_id);
  ReleaseContainer(counter_data_by_group_index);
  ReleaseContainer(interned_string_pool);
  ReleaseContainer(hlo_module_table);
  ReleaseContainer(hlo_op_table);
}

size_t FlameChartTimelineData::ApproximateAllocatedBytes() const {
  uint64_t bytes = 0;
  ForEachEntryColumn(
      [&bytes](const auto& col) { bytes += VectorAllocatedBytes(col); });
  for (const std::string& name : entry_names) {
    bytes += HeapStringBytes(name);
  }
  bytes += VectorAllocatedBytes(level_event_indices);
  bytes += VectorAllocatedBytes(level_offsets);
  bytes += VectorAllocatedBytes(level_to_group_index);
  bytes += VectorAllocatedBytes(level_stats);
  bytes += StringVectorAllocatedBytes(interned_string_pool);
  bytes += StringVectorAllocatedBytes(hlo_module_table);
  bytes += StringVectorAllocatedBytes(hlo_op_table);
  bytes += sparse_entry_group_ids.AllocatedBytes();
  bytes += sparse_entry_hlo_module_indices.AllocatedBytes();
  bytes += sparse_entry_hlo_op_indices.AllocatedBytes();
  bytes += sparse_self_times.AllocatedBytes();
  bytes += packed_start_ps_.AllocatedBytes();
  bytes += packed_total_ps_.AllocatedBytes();
  bytes += compact_name_u16_.AllocatedBytes();
  bytes += compact_name_u32_.AllocatedBytes();
  for (const Group& group : groups) {
    bytes += VectorAllocatedBytes(group.local_name_ids);
  }
  bytes += non_zero_uids_by_event_index.AllocatedBytes();
  bytes += FlatHashMapAllocatedBytes(flow_ids_by_event_index);
  bytes += FlatHashMapAllocatedBytes(flow_line_ranges_by_flow_id);
  bytes += FlatHashMapAllocatedBytes(flow_ids_by_event_id);
  for (const auto& [event_id, flow_ids] : flow_ids_by_event_id) {
    bytes += StringVectorAllocatedBytes(flow_ids);
  }
  bytes += FlatHashMapAllocatedBytes(flow_lines_by_flow_id);
  for (const auto& [flow_id, lines] : flow_lines_by_flow_id) {
    bytes += HeapStringBytes(flow_id) + VectorAllocatedBytes(lines);
  }
  constexpr uint64_t kMapNodeOverheadBytes = 32;
  for (const auto& [group_idx, counter] : counter_data_by_group_index) {
    bytes += sizeof(std::pair<const int, CounterData>) + kMapNodeOverheadBytes +
             VectorAllocatedBytes(counter.timestamps) +
             VectorAllocatedBytes(counter.values) +
             HeapStringBytes(counter.event_stats);
  }
  bytes += FlatHashMapAllocatedBytes(sparse_entry_args);
  for (const auto& [idx, arg_map] : sparse_entry_args) {
    bytes += FlatHashMapAllocatedBytes(arg_map);
    for (const auto& [key, val] : arg_map) {
      bytes += HeapStringBytes(key) + HeapStringBytes(val);
    }
  }
  bytes += VectorAllocatedBytes(flow_lines);
  bytes += VectorAllocatedBytes(hlo_track_rules);
  bytes += NestedVectorAllocatedBytes(hlo_module_intervals);
  bytes += NestedVectorAllocatedBytes(hlo_op_intervals);
  return static_cast<size_t>(
      std::min<uint64_t>(bytes, std::numeric_limits<size_t>::max()));
}

size_t Timeline::EstimateRetainedEntryBytes() const {
  const uint64_t total =
      static_cast<uint64_t>(timeline_data_.ApproximateAllocatedBytes()) +
      VectorAllocatedBytes(entry_colors_);
  return static_cast<size_t>(
      std::min<uint64_t>(total, std::numeric_limits<size_t>::max()));
}

namespace {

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
  if (lvl < 0 || static_cast<size_t>(lvl) >= data.level_to_group_index.size()) {
    return false;
  }
  const int32_t group_idx = data.level_to_group_index[lvl];
  if (group_idx < 0 || static_cast<size_t>(group_idx) >= data.groups.size() ||
      static_cast<size_t>(group_idx) >= group_visible.size() ||
      !group_visible[static_cast<size_t>(group_idx)]) {
    return false;
  }
  const Group& group = data.groups[static_cast<size_t>(group_idx)];
  return group.type == Group::Type::kFlame && !group.has_children &&
         (group.expanded || !IsGroupExpandable(group_idx, data));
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
      const absl::Span<const int> indices = data.level_events(lvl);
      if (!indices.empty()) {
        keep_if_valid(indices.front());
        keep_if_valid(indices.back());
      }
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
    remapped.Reserve(new_n);
    kept_bits.ForEachSetBit(
        [&](int idx) { remapped.PushBack(col.Get(static_cast<size_t>(idx))); });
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
      ReleaseContainer(sparse_map);
      return;
    }
    Map remapped;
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
  ReleaseContainer(data.level_stats);
  if (!had_contiguous) {
    data.level_event_indices.swap(new_level_event_indices);
  } else {
    ReleaseContainer(data.level_event_indices);
    ReleaseContainer(data.entry_levels);
  }
}

void RemapMipPyramidsAfterCompaction(
    const FlameChartTimelineData& data, const CompactionIndexRemapper& remapper,
    absl::Span<const uint8_t> level_compacted,
    std::vector<Timeline::LevelMipPyramid>& level_mip_pyramids) {
  const int total_lvls = data.total_levels();
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    if (level_compacted[lvl]) {
      level_mip_pyramids[lvl].raw_events_compacted = true;
    }
  }
  for (size_t lvl = 0; lvl < level_mip_pyramids.size(); ++lvl) {
    Timeline::LevelMipPyramid& pyramid = level_mip_pyramids[lvl];
    if (lvl < static_cast<size_t>(total_lvls) &&
        !pyramid.raw_prefix_max_ends.empty()) {
      PopulateLevelRawPrefixMaxEnds(data, static_cast<int>(lvl),
                                    pyramid.raw_prefix_max_ends);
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

bool Timeline::HasRawEventsCompactedLevels() const {
  return absl::c_any_of(level_mip_pyramids_,
                        [](const LevelMipPyramid& pyramid) {
                          return pyramid.raw_events_compacted;
                        });
}

Timeline::OverviewBudgetCheck Timeline::CheckUncompactedOverviewBudget(
    size_t entry_budget,
    std::optional<size_t> precomputed_retained_bytes) const {
  if (timeline_data_.total_events() > entry_budget) {
    return {.exceeds = true, .retained_bytes = precomputed_retained_bytes};
  }
  const size_t retained_bytes = precomputed_retained_bytes.has_value()
                                    ? *precomputed_retained_bytes
                                    : EstimateRetainedEntryBytes();
  return {
      .exceeds = retained_bytes > max_uncompacted_overview_bytes_,
      .retained_bytes = retained_bytes,
  };
}

bool Timeline::HasFullFidelityStoreWithinBudget() const {
  if (!full_fidelity_mode_ || is_compacted_ ||
      timeline_data_.total_events() == 0 || HasRawEventsCompactedLevels()) {
    return false;
  }
  return !CheckUncompactedOverviewBudget(
              EffectiveMaxUncompactedOverviewEntries())
              .exceeds;
}

void Timeline::MarkCurrentDataAsFullOverview(
    OverviewBudgetCompaction budget_compaction) {
  is_full_overview_data_ = true;
  stash_full_overview_on_next_update_ = false;
  is_refetch_in_flight_ = false;
  last_refetch_cancelled_by_overview_restore_ = false;
  ClearRefetchTrackingState();
  ClearLoadedActiveTracks();
  saved_full_overview_.reset();
  const bool compact_over_budget =
      (budget_compaction == OverviewBudgetCompaction::kCompactIfOverBudget);
  if (HasRawEventsCompactedLevels()) {
    is_compacted_ = true;
    full_trace_loaded_ = false;
    window_at_full_resolution_ = false;
  } else if (HasFullFidelityStoreWithinBudget()) {
    full_trace_loaded_ = true;
    window_at_full_resolution_ = true;
  } else if (incremental_fetch_enabled_ &&
             (is_compacted_ || compact_over_budget)) {
    const size_t entry_budget = EffectiveMaxUncompactedOverviewEntries();
    const OverviewBudgetCheck budget =
        CheckUncompactedOverviewBudget(entry_budget);
    if (budget.exceeds) {
      // Over-budget overviews never claim `full_trace_loaded_ = true`, keeping
      // local-replay caches and zoom refetches armed even if MIP compaction
      // cannot drop entries on short levels.
      full_trace_loaded_ = false;
      if (CompactTimelineDataToMipOverviewInternal(
              entry_budget, OverviewCompactionMode::kMarkFullOverview,
              budget.retained_bytes)) {
        UploadGpuFlameInstances();
      }
    }
  }
  overview_fetched_data_time_range_ = fetched_data_time_range_;
  overview_data_time_range_ = data_time_range_;
  overview_full_trace_loaded_ = full_trace_loaded_;
  overview_is_compacted_ = is_compacted_;
  overview_window_at_full_resolution_ = window_at_full_resolution_;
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

void Timeline::RemapSavedOverviewPyramids(absl::Span<const int> level_shift) {
  if (!saved_full_overview_.has_value()) return;

  if (!saved_full_overview_->level_mip_pyramids.empty()) {
    const size_t new_num_levels =
        std::max<size_t>(saved_full_overview_->data.total_levels(),
                         saved_full_overview_->level_mip_pyramids.size());
    if (level_shift.empty()) {
      saved_full_overview_->level_mip_pyramids.resize(new_num_levels);
    } else {
      std::vector<LevelMipPyramid> remapped_pyramids(new_num_levels);
      for (size_t level = 0;
           level < saved_full_overview_->level_mip_pyramids.size(); ++level) {
        const int shift = (level < level_shift.size()) ? level_shift[level]
                                                       : level_shift.back();
        const size_t new_level =
            static_cast<size_t>(std::max(0, static_cast<int>(level) + shift));
        if (new_level < remapped_pyramids.size()) {
          remapped_pyramids[new_level] =
              std::move(saved_full_overview_->level_mip_pyramids[level]);
        }
      }
      saved_full_overview_->level_mip_pyramids = std::move(remapped_pyramids);
    }
  }

  const std::vector<Group>& restored_groups = saved_full_overview_->data.groups;
  for (ProcessUtilizationPyramid& pyramid :
       saved_full_overview_->process_utilization_pyramids) {
    if (pyramid.group_index >= 0 &&
        static_cast<size_t>(pyramid.group_index) < restored_groups.size()) {
      const size_t group_index = static_cast<size_t>(pyramid.group_index);
      pyramid.start_level = restored_groups[group_index].start_level;
      pyramid.end_level =
          GetProcessEndLevel(saved_full_overview_->data, group_index);
    }
  }
}

bool Timeline::RestoreSavedFullOverview() {
  const bool had_in_flight_refetch =
      is_refetch_in_flight_ || stash_full_overview_on_next_update_;
  const bool was_loading_non_overview =
      is_incremental_loading_ && !is_full_overview_data_;
  const auto promote_full_fidelity_flags = [&]() {
    if (HasFullFidelityStoreWithinBudget()) {
      full_trace_loaded_ = true;
      window_at_full_resolution_ = true;
      overview_full_trace_loaded_ = true;
      overview_window_at_full_resolution_ = true;
    }
  };
  if (!saved_full_overview_.has_value()) {
    if (is_full_overview_data_) {
      stash_full_overview_on_next_update_ = false;
      full_trace_loaded_ = overview_full_trace_loaded_;
      is_compacted_ = overview_is_compacted_;
      window_at_full_resolution_ = overview_window_at_full_resolution_;
      promote_full_fidelity_flags();
      ClearLoadedActiveTracks();
      InitializeLastFetchRequestRange(data_time_range_);
      set_is_incremental_loading(false);
      if (had_in_flight_refetch) {
        last_refetch_cancelled_by_overview_restore_ = true;
      }
      if (had_in_flight_refetch && event_callback_) {
        event_callback_(kCancelFetchData, EventData{});
      }
      if (redraw_callback_) redraw_callback_();
      return true;
    }
    return false;
  }
  ClearLoadedActiveTracks();

  FinishLayoutTransition();
  animate_next_layout_ = false;
  observed_track_levels_.SyncSingleTecExpandedStates(timeline_data_.groups);
  const std::optional<ScrollAnchor> scroll_anchor = CaptureScrollAnchor();

  const ExpandedStateMap current_expanded =
      GetRestoredExpandedStates(timeline_data_.groups);
  auto& restored_groups = saved_full_overview_->data.groups;
  for (size_t i = 0; i < restored_groups.size(); ++i) {
    if (restored_groups[i].type != Group::Type::kFlame) {
      continue;
    }
    const GroupKey key = GetScopedGroupKey(restored_groups, i);
    const std::optional<GroupKey> alt_key =
        MakeAlternateTecGroupKey(restored_groups, i, key);
    if (const std::optional<bool> expanded = FindExpandedState(
            current_expanded, {key, restored_groups[i].is_async}, alt_key);
        expanded.has_value()) {
      restored_groups[i].expanded = *expanded;
    }
  }

  // `saved_full_overview_->data` already passed
  // `NormalizeGroupHierarchyMetadata()` before being stashed.
  StabilizeCounterTracks(saved_full_overview_->data);
  const std::vector<int> level_shift =
      ApplyMonotonicGroupHeights(saved_full_overview_->data);
  RemapSavedOverviewPyramids(level_shift);

  // A track drag refers to tracks by their indices in the current data.
  CancelTrackDrag();
  UpdateLevelPositions(saved_full_overview_->data);
  timeline_data_.ReleaseEntryMemory();
  timeline_data_ = std::move(saved_full_overview_->data);
  timeline_data_.RebuildLevelToGroupIndex();
  RestoreScrollAnchor(scroll_anchor);
  entry_colors_ = std::move(saved_full_overview_->entry_colors);
  group_accent_colors_ = std::move(saved_full_overview_->group_accent_colors);
  cached_trace_colors_version_ =
      saved_full_overview_->cached_trace_colors_version;
  counter_track_colors_dirty_ = true;
  level_mip_pyramids_ = std::move(saved_full_overview_->level_mip_pyramids);
  process_utilization_pyramids_ =
      std::move(saved_full_overview_->process_utilization_pyramids);
  gpu_flame_instances_ = std::move(saved_full_overview_->gpu_flame_instances);
  const bool saved_gpu_instances_dirty =
      saved_full_overview_->gpu_flame_instances_dirty;
  fetched_data_time_range_ = saved_full_overview_->fetched_data_time_range;
  if (saved_full_overview_->data_time_range != TimeRange::Zero()) {
    data_time_range_ = saved_full_overview_->data_time_range;
  }
  full_trace_loaded_ = saved_full_overview_->full_trace_loaded;
  is_compacted_ = saved_full_overview_->is_compacted;
  window_at_full_resolution_ = saved_full_overview_->window_at_full_resolution;
  promote_full_fidelity_flags();
  overview_fetched_data_time_range_ = fetched_data_time_range_;
  overview_data_time_range_ = data_time_range_;
  overview_full_trace_loaded_ = full_trace_loaded_;
  overview_is_compacted_ = is_compacted_;
  overview_window_at_full_resolution_ = window_at_full_resolution_;
  saved_full_overview_.reset();
  is_full_overview_data_ = true;
  stash_full_overview_on_next_update_ = false;
  set_is_incremental_loading(false);
  if (had_in_flight_refetch || was_loading_non_overview) {
    last_refetch_cancelled_by_overview_restore_ = true;
  }
  should_restore_scroll_ = true;
  const bool had_dependencies =
      dependencies_.event_index >= 0 ||
      (saved_selection_state_.has_value() &&
       saved_selection_state_->has_dependencies);
  dependencies_ = {};
  SetSelectedEventIndex(-1);
  event_index_to_scroll_to_ = -1;
  selected_event_indices_.clear();
  matching_event_indices_.clear();
  if (had_dependencies) {
    EmitSelectedEventDependencies();
  }
  if (!search_query_lower_.empty()) {
    if (search_results_.empty()) {
      RecomputeSearchResults();
    } else {
      ReconcileSearchResultsAndSelection(
          /*saved_selection=*/std::nullopt, /*update_result_levels=*/true);
    }
  }
  if (data_time_range_.duration() > 0) {
    InitializeLastFetchRequestRange(data_time_range_);
  } else {
    ClearRefetchTrackingState();
  }
  if (cached_trace_colors_version_ != palette_.GetTraceVersion()) {
    RefreshMipAndEntryColorsOnPaletteChange();
  } else if (saved_gpu_instances_dirty) {
    UploadGpuFlameInstances();
  } else {
#ifdef __EMSCRIPTEN__
    if (!gpu_flame_instances_.empty()) {
      ImGui_ImplWGPU_UploadFlameInstances(
          reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
              gpu_flame_instances_.data()),
          gpu_flame_instances_.size());
    }
#endif
  }
  if (had_in_flight_refetch && event_callback_) {
    event_callback_(kCancelFetchData, EventData{});
  }
  if (redraw_callback_) redraw_callback_();
  return true;
}

void Timeline::CancelPendingRefetch() {
  RestorePreRefetchState();
  last_failed_fetch_.reset();
  set_is_incremental_loading(false);
}

void Timeline::FailPendingRefetch() {
  const bool had_pending_refetch =
      is_refetch_in_flight_ || pending_refetch_state_.has_value();
  const TimeRange failed_range = last_fetch_request_range_;
  RestorePreRefetchState();
  if (had_pending_refetch) {
    last_failed_fetch_ = FailedFetchKey{
        .range = failed_range,
        .unloaded_visible_tracks = ComputeUnloadedVisibleTracks(),
    };
  }
  set_is_incremental_loading(false);
}

ImU32 Timeline::GetEventColor(const Group* group, int event_index) const {
  return LookupEventColor(timeline_data_, entry_colors_,
                          cached_trace_colors_version_, palette_, group,
                          event_index);
}

ImU32 Timeline::GetEventColor(int event_index) const {
  return GetEventColor(nullptr, event_index);
}

std::vector<std::pair<int, int>>
Timeline::process_utilization_pyramid_level_ranges_for_test() const {
  std::vector<std::pair<int, int>> ranges;
  ranges.reserve(process_utilization_pyramids_.size());
  for (const ProcessUtilizationPyramid& pyramid :
       process_utilization_pyramids_) {
    ranges.emplace_back(pyramid.start_level, pyramid.end_level);
  }
  return ranges;
}

void Timeline::BuildProcessUtilizationPyramids() {
  process_utilization_pyramids_.clear();
  const int num_levels = timeline_data_.total_levels();
  if (num_levels == 0 || timeline_data_.total_events() == 0) {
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
        GetProcessEndLevel(timeline_data_, group_index);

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

void Timeline::ResetForNewDataset() {
  // Keep MaybeRequestData() silent until the next parse clears this flag.
  is_incremental_loading_ = true;
  is_refetch_in_flight_ = false;

  // Selection and hover.
  SetSelectedEventIndex(-1);
  selected_group_index_ = -1;
  selected_counter_index_ = -1;
  selected_event_indices_.clear();
  selected_counter_points_.clear();
  hovered_event_index_ = -1;
  last_reported_hovered_event_index_ = -1;
  event_index_to_scroll_to_ = -1;

  // Search.
  search_query_lower_.clear();
  search_results_.clear();
  matching_event_indices_.clear();
  current_search_result_index_ = -1;
  pending_navigation_event_id_.reset();

  // Time-range selection, bookmarks and in-progress interaction.
  selected_time_ranges_.clear();
  current_selected_time_range_.reset();
  time_range_resizing_state_.reset();
  bookmarks_.clear();
  selection_start_pos_.reset();
  selection_end_pos_.reset();
  is_dragging_ = false;
  is_selecting_ = false;
  hovered_close_button_.reset();
  close_button_click_in_progress_ = false;

  // Timeline player.
  is_playing_ = false;
  current_play_time_ = -1.0;

  // Data and layout caches.
  ClearSavedFullOverview();
  SetTimelineData({});
  should_restore_scroll_ = false;
  last_scroll_y_ = 0.0f;
  sticky_offset_ = 0.0f;
  // Draw() only rebuilds colors when the entry count changes.
  entry_colors_.clear();
  group_accent_colors_.clear();
  counter_track_colors_.clear();
  copied_track_group_index_ = -1;
  layout_transition_ = LayoutTransition();
  animate_next_layout_ = false;
  chevron_openness_.clear();
  active_chevrons_.clear();
  hover_fades_.clear();
  counter_metadata_.clear();
  observed_track_levels_.Clear();

  // A zero visible range makes the next ProcessTraceEvents fit the new
  // dataset to width.
  fetched_data_time_range_ = TimeRange::Zero();
  data_time_range_ = TimeRange::Zero();
  last_fetch_request_range_ = TimeRange::Zero();
  initial_auto_visible_range_.reset();
  SetVisibleRange(TimeRange::Zero());
}

Pixel Timeline::ClampLabelWidth(Pixel width,
                                Pixel content_region_avail_width) const {
  if (content_region_avail_width <= 0.0f) {
    return width;
  }
  const Pixel max_label_width =
      std::max(kMinLabelWidth, content_region_avail_width -
                                   kTimelinePaddingRight - kMinTimelineWidth);
  return std::clamp(width, kMinLabelWidth, max_label_width);
}

void Timeline::Draw() {
  emitted_gpu_flame_batches_.clear();
  const size_t expected_colors_size =
      !timeline_data_.interned_string_pool.empty()
          ? timeline_data_.interned_string_pool.size()
          : timeline_data_.entry_names.size();
  if (cached_trace_colors_version_ != palette_.GetTraceVersion() ||
      entry_colors_.size() != expected_colors_size ||
      group_accent_colors_.size() != timeline_data_.groups.size()) {
    RefreshMipAndEntryColorsOnPaletteChange();
  }
  RebuildCounterTrackColorsIfNeeded();
#ifdef __EMSCRIPTEN__
  if (!gpu_flame_instances_.empty() &&
      !ImGui_ImplWGPU_HasFlameInstanceBuffer()) {
    ImGui_ImplWGPU_UploadFlameInstances(
        reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
            gpu_flame_instances_.data()),
        gpu_flame_instances_.size());
  }
#endif
  hovered_event_index_ = -1;
  hovered_group_index_ = -1;
  hovered_bundle_ = -1;
  hovered_counter_value_ = 0.0;
  event_clicked_this_frame_ = false;
  bool is_resizer_hovered = false;
  bool needs_layout_update = false;
  motion_in_progress_ = false;
  active_chevrons_.clear();
  AdvanceLayoutTransition(ImGui::GetIO().DeltaTime);

  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->Pos);
  ImGui::SetNextWindowSize(viewport->Size);

  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(0.0f, 0.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));

  ImGui::Begin("Timeline viewer", nullptr, kImGuiWindowFlags);

  // Calculate the available width for the timeline before entering the table.
  // This ensures we get the correct width even if the table layout hasn't
  // finished or if GetContentRegionAvail behaves differently inside the table.
  // Reserve space for the vertical scrollbar so that the timeline layout
  // doesn't shift horizontally when the scrollbar appears/disappears due to
  // drawer resizing. We calculate the fixed table width based on the parent
  // window's available width, minus the scrollbar size.
  const Pixel content_region_avail_width =
      ImGui::GetWindowWidth() - ImGui::GetStyle().ScrollbarSize;
  effective_label_width_ =
      ClampLabelWidth(label_width_, content_region_avail_width);

  current_timeline_width_ = content_region_avail_width -
                            effective_label_width_ - kTimelinePaddingRight;

  // Apply ongoing mouse-drag pan before computing `px_per_time_unit_val` and
  // drawing ruler, grid, tracks, and overlays so all layers render at the
  // dragged viewport on the same frame without shear or cursor lag.
  pan_drag_applied_this_frame_ = is_dragging_ && ImGui::IsMouseDown(0) &&
                                 !time_range_resizing_state_.has_value() &&
                                 !is_selecting_ &&
                                 mouse_mode_ != MouseMode::kZoom;
  if (pan_drag_applied_this_frame_) {
    is_mouse_drag_panning_ = true;
    Pan(-ImGui::GetIO().MouseDelta.x, /*warn_at_boundary=*/true);
    is_mouse_drag_panning_ = false;
  }

  const double px_per_time_unit_val = px_per_time_unit(current_timeline_width_);
  const TickInfo tick_info = CalculateTickInfo(px_per_time_unit_val);

  const ImVec2 ruler_start_pos = ImGui::GetCursorPos();
  const ImVec2 ruler_start_screen_pos = ImGui::GetCursorScreenPos();
  ruler_screen_y_ = ruler_start_screen_pos.y;

  HandleOverlayCloseButtonClicks(current_timeline_width_, px_per_time_unit_val,
                                 tick_info.tick_interval);

  // Draw Ruler background anchored to the top (outside the scrollable child
  // window). The background covers the entire row.
  ImGui::GetWindowDrawList()->AddRectFilled(
      ImVec2(ruler_start_screen_pos.x, ruler_start_screen_pos.y),
      ImVec2(ruler_start_screen_pos.x + content_region_avail_width,
             ruler_start_screen_pos.y + kRulerHeight),
      palette_.GetColor(ColorPalette::Key::kMidtone).value_or(kLightGrayColor));

  ImGui::SetCursorPos(ruler_start_pos);
  DrawRulerUI(tick_info, current_timeline_width_);

  // Draw "Process" header text in the top-left empty label area of
  // the ruler row when track management is enabled.
  if (track_management_enabled_) {
    // Draw "Process" header text in the top-left empty label area of
    // the ruler row.
    ImFont* const header_font = traceviewer::fonts::label_medium_strong;
    // Vertically center "Process" within ruler height
    const Pixel vertical_offset =
        (kRulerHeight - FontLineHeight(header_font)) * 0.5f;
    DrawSpacedUppercaseText(
        ImGui::GetWindowDrawList(), header_font, kProcessHeaderLabel,
        ImVec2(ruler_start_screen_pos.x + kTrackLabelPaddingLeft +
                   kTrackChevronSlotWidth * 0.5f,
               ruler_start_screen_pos.y + std::max(0.0f, vertical_offset)),
        WithOpacity(palette_.GetColor(ColorPalette::Key::kForeground)
                        .value_or(kBlackColor),
                    kTrackMutedTextOpacity));
  }

  // Now move the cursor below the Ruler to start the Tracks child
  ImGui::SetCursorPos(
      ImVec2(ruler_start_pos.x, ruler_start_pos.y + kRulerHeight));

  // The tracks are in a child window to allow scrolling independently of the
  // ruler.
  // Keep the NoScrollWithMouse flag to disable the default scroll behavior
  // of ImGui, and use the custom scroll handler defined in `HandleWheel`
  // instead.
  const Pixel total_tracks_height =
      group_offsets_.empty() ? 0.0f : group_offsets_.back();
  if (should_restore_scroll_) {
    // Pass the updated content height and target scroll offset *before*
    // `BeginChild("Tracks")` so ImGui commits the scroll on this frame rather
    // than deferring `SetScrollY()` by a frame or clamping against the previous
    // frame's shorter content height. Passing `-1.0f` for X preserves any
    // horizontal scroll position.
    if (total_tracks_height > 0.0f) {
      ImGui::SetNextWindowContentSize(ImVec2(0.0f, total_tracks_height));
    }
    ImGui::SetNextWindowScroll(ImVec2(-1.0f, last_scroll_y_));
    should_restore_scroll_ = false;
  }

  ImGui::BeginChild("Tracks", ImVec2(0, 0), 0,
                    ImGuiWindowFlags_NoScrollWithMouse);

  // We set cursor to 0,0 locally
  const ImVec2 tracks_start_pos = ImGui::GetCursorPos();
  const ImVec2 tracks_start_screen_pos = ImGui::GetCursorScreenPos();
  tracks_start_screen_pos_ = tracks_start_screen_pos;

  if (show_grid_) {
    DrawVerticalGridLines(tick_info, current_timeline_width_,
                          viewport->Pos.y + viewport->Size.y);
  }

  const Pixel scroll_y = ImGui::GetScrollY();
  // Keep `last_scroll_y_` synchronized with ImGui's active scroll position
  // before `MaybeRequestData()` runs so mid-frame `RestoreSavedFullOverview()`
  // and `ComputeActiveTracksForFetch()` read the current viewport scroll rather
  // than the previous frame's offset (for example after mouse-wheel scrolling,
  // `ProcessPendingScroll()`, or scrollbar drags).
  last_scroll_y_ = scroll_y;
  const Pixel window_height = ImGui::GetWindowHeight();
  last_tracks_window_height_ = window_height;

  // Compute sticky offset for the Pinned section when it fits within the
  // viewport budget and the user has scrolled past its natural top offset.
  sticky_offset_ = ComputeStickyOffset(scroll_y, window_height);

  // Find first visible item or item intersecting scroll_y using binary search.
  // Rows tucked away by an accordion transition break the ordering the search
  // relies on, so transitions (which last a few frames) scan from the start.
  auto it =
      layout_transition_.active
          ? flattened_groups_.begin()
          : std::lower_bound(flattened_groups_.begin(), flattened_groups_.end(),
                             scroll_y, [this](const Group* group, Pixel y) {
                               return this->GetGroupBottom(group) < y;
                             });

  // Draw visible groups.
  for (; it != flattened_groups_.end(); ++it) {
    const Group* group_ptr = *it;
    const bool is_header = IsVirtualHeader(group_ptr);
    int group_index = -1;
    if (!is_header) {
      group_index = GetGroupIndex(group_ptr);
      if (!IsGroupDrawn(group_index)) {
        continue;
      }
    }

    const Pixel group_top = GetGroupTop(group_ptr);
    if (group_top > scroll_y + window_height) {
      continue;
    }
    const Pixel group_bottom = GetGroupBottom(group_ptr);
    if (group_bottom < scroll_y) {
      // Rows above the viewport (only reachable while scanning linearly during
      // a transition; the binary search skips them).
      continue;
    }

    if (is_header) {
      if (DrawHeaderRow(group_ptr, tracks_start_screen_pos, group_top,
                        group_bottom)) {
        needs_layout_update = true;
      }
      continue;
    }

    if (DrawTrackRow(group_index, tracks_start_pos, tracks_start_screen_pos,
                     content_region_avail_width, px_per_time_unit_val, scroll_y,
                     window_height)) {
      needs_layout_update = true;
    }
  }
  absl::erase_if(chevron_openness_, [this](const auto& kv) {
    return !active_chevrons_.contains(kv.first);
  });

  // The drop indicator is drawn over the track rows, so this comes after them.
  if (UpdateTrackDrag(tracks_start_screen_pos, content_region_avail_width)) {
    needs_layout_update = true;
  }

  // Create a dummy at the end to ensure the Tracks child has the right
  // scrolling height. We position the top of a 1px high dummy at
  // `group_offsets_.back() - 1.0f`. This means the bottom of the dummy is
  // exactly at `group_offsets_.back()`, ensuring the content size of the
  // child window matches the total calculated height from group offsets.
  // Using a 1px dummy instead of a 0-height dummy helps avoid potential issues
  // with ImGui's `ItemSpacing` adding extra space around zero-sized items.
  if (total_tracks_height > 0.0f) {
    ImGui::SetCursorPos(
        ImVec2(0, tracks_start_pos.y + total_tracks_height - 1.0f));
    ImGui::Dummy(ImVec2(content_region_avail_width, 1.0f));

    // Handle label resizing manually since we removed the table
    if (!IsOverlayCloseButtonCapturingInput()) {
      ImGui::SetCursorPos(
          ImVec2(tracks_start_pos.x + effective_label_width_ - kSplitterOffset,
                 tracks_start_pos.y));
      ImGui::InvisibleButton("##LabelResizer",
                             ImVec2(kSplitterWidth, group_offsets_.back()));
      if (ImGui::IsItemActive()) {
        if (content_region_avail_width > 0.0f &&
            ImGui::GetIO().MouseDelta.x != 0.0f) {
          label_width_ = ClampLabelWidth(
              effective_label_width_ + ImGui::GetIO().MouseDelta.x,
              content_region_avail_width);
          effective_label_width_ = label_width_;
        }
        is_resizing_label_column_ = true;
      } else {
        is_resizing_label_column_ = false;
      }
      is_resizer_hovered = ImGui::IsItemHovered();
      if (is_resizer_hovered) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        if (!is_resizing_label_column_) {
          ImGui::SetTooltip("%s", kDragToResizeTooltip);
        }
      } else if (is_resizing_label_column_) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
      }
    } else {
      is_resizing_label_column_ = false;
    }
  } else {
    is_resizing_label_column_ = false;
  }

  HandleEventDeselection();

  // Handle continuous keyboard and mouse wheel input for timeline navigation.
  // These functions are called every frame to ensure smooth and responsive
  // interaction.
  // The performance impact is fine because HandleKeyboard/HandleWheel() only
  // performs lightweight checks and calculations.
  bool is_interacting = is_resizing_label_column_ || is_dragging_track();
  if (!is_resizing_label_column_) {
    is_interacting |= HandleKeyboard();
    is_interacting |= HandleWheel();
    // The mouse is busy dragging the track, not panning or selecting.
    if (!is_dragging_track()) is_interacting |= HandleMouse();
  }

  // We call MaybeRequestData() to check if we need to fetch more data.
  // We do this here instead of in SetVisibleRange because we want to debounce
  // the request during continuous interaction (like panning/zooming).
  // Skip fetching while the user is actively interacting or while a zoom/pan
  // animation is still settling, except when the target range already qualifies
  // for an immediate overview restore.
  if (!is_interacting &&
      (IsVisibleRangeSettled() || ShouldRestoreSavedFullOverviewForTarget())) {
    MaybeRequestData();
  }

  // Even though `should_restore_scroll_` was cleared before `BeginChild()`, a
  // mid-frame `MaybeRequestData()` -> `RestoreSavedFullOverview()` or
  // synchronous `UpdateTimelineData()` can re-arm it with a newly compensated
  // `last_scroll_y_` while `ImGui::GetScrollY()` still holds the pre-transition
  // offset. Skip consuming `event_index_to_scroll_to_` (which would otherwise
  // be overwritten by next frame's `SetNextWindowScroll`) and skip overwriting
  // `last_scroll_y_` in that case so the next frame applies the restored scroll
  // position first.
  if (!should_restore_scroll_) {
    ProcessPendingScroll();
    last_scroll_y_ = ImGui::GetScrollY();
  }
  ImGui::EndChild();

  // Draw the selected time range in a separate overlay child window.
  // This ensures it is drawn on top of the "Tracks" child window (because it's
  // declared after) but below tooltips (because it's a child window, not
  // in the foreground draw list).
  ImGui::SetCursorPos(ImVec2(0, 0));
  ImGui::BeginChild("SelectionOverlay", ImVec2(0, 0), 0,
                    ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                        ImGuiWindowFlags_NoSavedSettings |
                        ImGuiWindowFlags_NoInputs |
                        ImGuiWindowFlags_NoBackground);
  // Like a sticky CSS header, the ruler casts a soft shadow over the tracks
  // once they are scrolled underneath it.
  if (last_scroll_y_ > 0.0f) {
    DrawDropShadow(ImGui::GetWindowDrawList(), ruler_start_screen_pos.x,
                   ruler_start_screen_pos.x + content_region_avail_width,
                   ruler_start_screen_pos.y + kRulerHeight,
                   kStickyHeaderShadowHeight, kStickyHeaderShadowOpacity);
  }
  // `DrawFlows` and `DrawSelectedTimeRanges` should be called after all other
  // timeline content (events, ruler, etc.) has been drawn. This ensures that
  // flow lines and selected time ranges are rendered on top of everything
  // else within the current ImGui window, without affecting global foreground
  // elements like tooltips.
  DrawFlows(current_timeline_width_, tracks_start_screen_pos.y);
  DrawDependencyArrows(current_timeline_width_, tracks_start_screen_pos.y);
  DrawSelectedTimeRanges(current_timeline_width_, px_per_time_unit_val);
  DrawBookmarks(current_timeline_width_, px_per_time_unit_val);
  DrawSelectionRectangle();

  // =========================================================================
  // TIMELINE PLAYER SYNCHRONIZATION LOGIC
  // =========================================================================
  DrawTimelinePlayerSync();

  // Render the red vertical playhead (scrubber line) slicing across all tracks.
  // Only rendered if the feature flag is on and playhead is on-screen.
  if (timeline_player_enabled_) {
    if (current_play_time_ >= visible_range().start() &&
        current_play_time_ <= visible_range().end()) {
      const ImRect timeline_area = GetTimelineArea();
      const Pixel screen_x_offset = timeline_area.Min.x;
      const Pixel x = TimeToScreenX(current_play_time_, screen_x_offset,
                                    px_per_time_unit_val);
      ImGui::GetForegroundDrawList()->AddLine(ImVec2(x, timeline_area.Min.y),
                                              ImVec2(x, timeline_area.Max.y),
                                              IM_COL32(255, 0, 0, 255), 2.0f);
    }
  }

  // Draw vertical split line between sidebar and tracks
  // Drawn last inside SelectionOverlay so it sits on top of other elements,
  // and extends upwards to the beginning of the ruler.
  Pixel split_x =
      std::floor(ruler_start_screen_pos.x + effective_label_width_) + 0.5f;
  ImU32 splitter_col = ImGui::GetColorU32(ImGuiCol_TableBorderLight);
  Pixel splitter_thickness = kSplitterDefaultThickness;
  if (is_resizing_label_column_) {
    splitter_col = kSplitterActiveColor;
    splitter_thickness = kSplitterHoverThickness;
  } else if (is_resizer_hovered) {
    splitter_col = kSplitterHoverColor;
    splitter_thickness = kSplitterHoverThickness;
  }

  ImGui::GetWindowDrawList()->AddLine(
      ImVec2(split_x, ruler_start_screen_pos.y),
      ImVec2(split_x, ruler_start_screen_pos.y + ImGui::GetWindowHeight()),
      splitter_col, splitter_thickness);

  ImGui::EndChild();

  DrawToast(absl::StrCat("Copied track name: ", copied_track_name_),
            copy_notification_timer_, 32.0f);

  float bounds_toast_offset = 32.0f;
  if (copy_notification_timer_ > 0.0f) {
    bounds_toast_offset += 48.0f;
  }
  DrawToast(bounds_notification_message_, bounds_notification_timer_,
            bounds_toast_offset);

  if (hovered_event_index_ != -1) {
    hovered_group_index_ = -1;
    hovered_bundle_ = -1;
  }
  if (hovered_event_index_ != last_reported_hovered_event_index_ ||
      hovered_group_index_ != last_reported_hovered_group_index_ ||
      hovered_bundle_ != last_reported_hovered_bundle_) {
    last_reported_hovered_event_index_ = hovered_event_index_;
    last_reported_hovered_group_index_ = hovered_group_index_;
    last_reported_hovered_bundle_ = hovered_bundle_;
    if (event_callback_) {
      ImVec2 mouse_pos = ImGui::GetMousePos();
      EmitEventHovered(hovered_event_index_, mouse_pos.x, mouse_pos.y);
    }
  }

  ImGui::PopStyleVar();  // ItemSpacing
  ImGui::PopStyleVar();  // CellPadding
  ImGui::PopStyleVar();  // WindowPadding
  ImGui::PopStyleVar();  // WindowBorderSize
  ImGui::PopStyleVar();  // WindowRounding
  ImGui::End();          // Timeline viewer

  if (!ImGui::IsMouseDown(0)) {
    close_button_click_in_progress_ = false;
  }

  SyncMinimapState();

  if (needs_layout_update) {
    UpdateLevelPositions(timeline_data_);
    if (redraw_callback_) redraw_callback_();
  } else if (motion_in_progress_ && redraw_callback_) {
    // Keep rendering frames until all motion has settled.
    redraw_callback_();
  }
}

bool Timeline::DrawHeaderRow(const Group* group_ptr,
                             const ImVec2& tracks_start_screen_pos,
                             Pixel group_top, Pixel group_bottom) {
  int header_id = kAllHeaderId;
  bool* expanded = &header_all_expanded_;
  int process_count = all_processes_count_;
  HeaderSection section = HeaderSection::kAll;
  if (group_ptr->name == kHiddenHeaderName) {
    header_id = kHiddenHeaderId;
    expanded = &header_hidden_expanded_;
    process_count = hidden_processes_count_;
    section = HeaderSection::kHidden;
  } else if (group_ptr->name == kPinnedHeaderName) {
    header_id = kPinnedHeaderId;
    expanded = &header_pinned_expanded_;
    process_count = pinned_processes_count_;
    section = HeaderSection::kPinned;
  }
  ImGui::PushID(header_id);

  const ImVec2 row_min(tracks_start_screen_pos.x,
                       tracks_start_screen_pos.y + group_top);
  const ImVec2 row_max(tracks_start_screen_pos.x + effective_label_width_,
                       tracks_start_screen_pos.y + group_bottom);
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  const HeaderAggregateState& state =
      header_section_states_[static_cast<size_t>(section)];

  // The header row is a single hit target that toggles the section. It stops
  // short of the label resizer (and the Collapse/Expand All button when
  // present), which are submitted later and have their own hit targets.
  const Pixel trailing_width =
      state.any_expandable ? CalculateTrailingButtonsWidth(1) : 0.0f;
  const Pixel hit_right = row_max.x - kSplitterOffset - trailing_width;
  bool toggled = false;
  bool hovered = false;
  const bool allow_header_input = !IsOverlayCloseButtonCapturingInput();
  if (allow_header_input && hit_right > row_min.x && row_max.y > row_min.y) {
    ImGui::SetCursorScreenPos(row_min);
    // Rows are pointer targets only; keyboard arrows navigate the timeline.
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    toggled = ImGui::InvisibleButton(
        "##section_header",
        ImVec2(hit_right - row_min.x, row_max.y - row_min.y));
    ImGui::PopItemFlag();
    hovered = ImGui::IsItemHovered();
  }
  if (toggled) {
    BeginExpandToggleMotion(header_id, *expanded);
    *expanded = !*expanded;
    event_clicked_this_frame_ = true;
  }
  // Include the Collapse/Expand All button area so the header row stays
  // highlighted while the pointer moves onto the trailing button.
  const bool tracks_window_hovered =
      ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && !is_dragging_ &&
      !is_resizing_label_column_ && !is_dragging_track() && allow_header_input;
  const bool row_hovered =
      hovered || (trailing_width > 0.0f && tracks_window_hovered &&
                  ImGui::IsMouseHoveringRect(
                      ImVec2(hit_right, row_min.y),
                      ImVec2(row_max.x - kSplitterOffset, row_max.y)));
  const float hover_emphasis =
      HoverFade(ImGui::GetID("##section_hover"), row_hovered);
  if (hovered) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  }
  if (hover_emphasis > 0.0f) {
    DrawRowPill(
        draw_list, row_min, row_max,
        WithOpacity(foreground_color, kTrackHoverOpacity * hover_emphasis));
  }

  // Limit drawing to the label column.
  ImGui::PushClipRect(row_min, row_max, true);

  const Pixel center_y = (row_min.y + row_max.y) * 0.5f;
  const ImU32 muted_color = WithOpacity(
      foreground_color, kTrackMutedTextOpacity + (kTrackSecondaryTextOpacity -
                                                  kTrackMutedTextOpacity) *
                                                     hover_emphasis);
  DrawExpandChevron(
      draw_list,
      ImVec2(row_min.x + kTrackLabelPaddingLeft + kTrackChevronSlotWidth * 0.5f,
             center_y),
      ChevronOpenness(header_id, *expanded), hover_emphasis, foreground_color);

  ImFont* const name_font = traceviewer::fonts::label_medium_strong;
  const ImVec2 name_pos(
      row_min.x + kTrackLabelPaddingLeft + kTrackChevronSlotWidth +
          kTrackLabelGap * 0.5f,
      std::round(center_y - FontLineHeight(name_font) * 0.5f));
  const Pixel name_width = DrawSpacedUppercaseText(
      draw_list, name_font, group_ptr->name, name_pos, muted_color);

  // AlphaNum formats into an inline buffer, avoiding a per-frame allocation.
  const absl::AlphaNum count_text(process_count);
  DrawCountChip(draw_list, count_text.Piece(),
                name_pos.x + name_width + kTrackLabelGap +
                    CountChipWidth(count_text.Piece()),
                center_y, WithOpacity(foreground_color, kTrackCountChipOpacity),
                muted_color);

  bool layout_changed = toggled;
  if (state.any_expandable) {
    ImGui::SetCursorScreenPos(
        ImVec2(row_max.x - kSplitterOffset - trailing_width, row_min.y));
    const IconButtonState btn = TrackIconButton(
        "##collapse_expand_all", row_max.y - row_min.y, /*active=*/false,
        state.all_expanded ? kCollapseAllTrackTooltip : kExpandAllTrackTooltip,
        foreground_color,
        [this](ImGuiID id, bool is_hovered) {
          return HoverFade(id, is_hovered);
        },
        /*hit_offset_x=*/0.0f, /*hit_width=*/std::nullopt, allow_header_input);
    {
      ScopedBodyLargeFont body_large_font;
      DrawCollapseExpandAllIcon(
          draw_list, btn.center.x, btn.center.y,
          TrackIconColor(btn, /*active=*/false, foreground_color),
          state.all_expanded);
    }
    if (btn.clicked) {
      HandleCollapseExpandAllClick(group_ptr, header_id, !state.all_expanded,
                                   *expanded);
      layout_changed = true;
    }
  }

  ImGui::PopClipRect();
  ImGui::PopID();

  return layout_changed;
}

void Timeline::HandleCollapseExpandAllClick(const Group* header_group,
                                            int header_id, bool target_expanded,
                                            bool& section_expanded) {
  const Pixel scroll_y = ImGui::GetScrollY();
  const Pixel viewport_bottom = scroll_y + ImGui::GetWindowHeight();
  auto it = absl::c_find(flattened_groups_, header_group);
  if (it != flattened_groups_.end()) {
    for (++it; it != flattened_groups_.end() && !IsVirtualHeader(*it); ++it) {
      if ((*it)->nesting_level != kProcessNestingLevel) continue;
      const int group_idx = GetGroupIndex(*it);
      if (IsGroupExpandable(group_idx, timeline_data_) &&
          timeline_data_.groups[group_idx].expanded != target_expanded) {
        if (animations_enabled_) {
          animate_next_layout_ = true;
        }
        if (section_expanded && IsGroupDrawn(group_idx) &&
            GetGroupBottom(*it) >= scroll_y &&
            GetGroupTop(*it) <= viewport_bottom) {
          BeginExpandToggleMotion(group_idx,
                                  timeline_data_.groups[group_idx].expanded);
        }
        timeline_data_.groups[group_idx].expanded = target_expanded;
      }
    }
  }
  if (target_expanded && !section_expanded) {
    BeginExpandToggleMotion(header_id, false);
    section_expanded = true;
  }
  event_clicked_this_frame_ = true;
}

void Timeline::CopyTrackName(int group_index) {
  const std::string& name = timeline_data_.groups[group_index].name;
  ImGui::SetClipboardText(name.c_str());
  traceviewer::CopyToClipboard(name);
  copied_track_name_ = name;
  copied_track_group_index_ = group_index;
  copy_notification_timer_ = 2.0f;
}

ImU32 Timeline::GetGroupAccentColor(int group_index) const {
  const Group& group = timeline_data_.groups[group_index];
  if (group.type == Group::Type::kCounter) {
    const CounterTrackColors* colors = GetCounterTrackColors(group_index);
    return colors != nullptr ? colors->stroke : kCounterTrackColor;
  }
  if (group.nesting_level == kProcessNestingLevel) {
    // Matches the color of the process utilization chart.
    return palette_.GetColor(ColorPalette::Key::kFlameHeader).value_or(kBlue70);
  }
  if (static_cast<size_t>(group_index) < group_accent_colors_.size() &&
      group_accent_colors_[group_index] != 0) {
    return group_accent_colors_[group_index];
  }
  return WithOpacity(
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor),
      kTrackNeutralAccentOpacity);
}

const CounterTrackColors* Timeline::GetCounterTrackColors(
    int group_index) const {
  if (group_index < 0 ||
      static_cast<size_t>(group_index) >= counter_track_colors_.size() ||
      !counter_track_colors_[group_index].has_value()) {
    return nullptr;
  }
  return &*counter_track_colors_[group_index];
}

void Timeline::RebuildCounterTrackColorsIfNeeded() {
  const uint64_t palette_version = palette_.GetVersion();
  if (!counter_track_colors_dirty_ &&
      counter_track_colors_palette_version_ == palette_version &&
      counter_track_colors_axis_unit_ == time_axis_unit_) {
    return;
  }
  counter_track_colors_dirty_ = false;
  counter_track_colors_palette_version_ = palette_version;
  counter_track_colors_axis_unit_ = time_axis_unit_;
  counter_track_colors_.clear();
  // Only the static kernel schedule (a unitless axis) color-codes its counter
  // tracks; the Trace Viewer keeps a single counter color.
  if (time_axis_unit_ != TimeAxisUnit::kUnitless) return;

  const ImU32 background =
      palette_.GetColor(ColorPalette::Key::kBackground).value_or(kWhiteColor);
  const absl::Span<const ImU32> trace_colors = palette_.GetTraceColors();
  counter_track_colors_.resize(timeline_data_.groups.size());
  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    const Group& group = timeline_data_.groups[i];
    if (group.type != Group::Type::kCounter) continue;
    // Counters without an identity color still get a stable color of the
    // palette, so every chart is told apart from its neighbors.
    std::optional<ImU32> base = GetKernelCounterTrackBaseColor(group.name);
    if (!base.has_value()) {
      base = trace_colors.empty() ? kCounterTrackColor
                                  : GetColorForId(group.name, trace_colors);
    }
    counter_track_colors_[i] = MakeCounterTrackColors(*base, background);
  }
}

bool Timeline::DrawTrackRow(int group_index, const ImVec2& tracks_start_pos,
                            const ImVec2& tracks_start_screen_pos,
                            Pixel content_region_avail_width,
                            double px_per_time_unit_val, Pixel scroll_y,
                            Pixel window_height) {
  // Rows that are fully folded away during a layout transition have nothing to
  // draw (and a zero-height child window would fill the remaining space).
  if (layout_transition_.active &&
      (static_cast<size_t>(group_index) >= group_heights_.size() ||
       group_heights_[group_index] < 0.5f)) {
    return false;
  }
  bool needs_layout_update = false;
  Group& group = timeline_data_.groups[group_index];
  // Rows sliding in or out during an accordion transition are clipped at a
  // moving edge; rows entirely above it are not drawn.
  const std::optional<Pixel> accordion_clip_top = AccordionClipTop(group_index);
  if (accordion_clip_top.has_value() && tracks_start_screen_pos.y +
                                                group_offsets_[group_index] +
                                                group_heights_[group_index] <=
                                            *accordion_clip_top) {
    return false;
  }
  ImGui::PushID(group_index);
  if (accordion_clip_top.has_value()) {
    ImGui::PushClipRect(
        ImVec2(tracks_start_screen_pos.x, *accordion_clip_top),
        ImVec2(tracks_start_screen_pos.x + content_region_avail_width +
                   ImGui::GetStyle().ScrollbarSize,
               std::numeric_limits<float>::max()),
        /*intersect_with_current_clip_rect=*/true);
  }

  const bool is_process = group.nesting_level == kProcessNestingLevel;
  const int next_group_start_level =
      GetNextGroupStartLevel(timeline_data_, group_index);
  const int own_level_count = next_group_start_level - group.start_level;
  const bool expandable =
      IsGroupExpandable(group_index, timeline_data_, next_group_start_level);
  const bool is_collapsed = expandable && !group.expanded;

  // Row geometry in screen space. The label column spans [row_left,
  // label_right); the timeline canvas spans [label_right, row_right).
  const Pixel row_left = tracks_start_screen_pos.x;
  const Pixel row_right = row_left + content_region_avail_width;
  const Pixel row_top = tracks_start_screen_pos.y + group_offsets_[group_index];
  const Pixel row_height = group_heights_[group_index];
  const Pixel row_bottom = row_top + row_height;
  const Pixel label_right = row_left + effective_label_width_ - kSplitterOffset;
  // The height of the first line of the row, used to vertically align the
  // chevron and the track name. Multi-level flame tracks align their label
  // with their first level.
  const Pixel first_line_height =
      is_process
          ? kProcessTrackHeight
          : (group.type == Group::Type::kFlame ? kEventHeight : row_height);

  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  // How expanded the row looks, animated while its chevron rotates. A toggle
  // made this frame starts animating on the next one.
  const float openness =
      expandable ? ChevronOpenness(group_index, group.expanded) : 1.0f;

  // 1. Row background. Process headers get an elevated surface; child tracks
  // alternate a subtle stripe that spans both the label column and the canvas,
  // so a label is visually connected to its events. Splitting the gap between
  // consecutive child tracks keeps each row centered inside its visual band
  // while consecutive stripes still meet without a seam.
  const Pixel half_gap = kThreadTrackGap * 0.5f;
  const Pixel band_top =
      is_process ? row_top
                 : std::max(tracks_start_screen_pos.y, row_top - half_gap);
  const Pixel band_bottom = is_process ? row_bottom : (row_bottom + half_gap);
  if (is_process) {
    // Cross-fades between the collapsed and expanded surface colors while the
    // header's chevron rotates.
    const ImU32 bg_color =
        MixColors(palette_.GetColor(ColorPalette::Key::kCollapsedHeader)
                      .value_or(kProcessTrackCollapsedColor),
                  palette_.GetColor(ColorPalette::Key::kExpandedHeader)
                      .value_or(kProcessTrackExpandedColor),
                  openness);
    // A subtle top-to-bottom gradient, a 1px inner top highlight and a soft
    // drop shadow give the header an elevated, card-like surface (the
    // ImGui equivalent of CSS `linear-gradient` + `box-shadow`).
    const ImU32 top_color =
        MixColors(bg_color, foreground_color, kTrackHeaderGradientStrength);
    draw_list->AddRectFilledMultiColor(ImVec2(row_left, row_top),
                                       ImVec2(row_right, row_bottom), top_color,
                                       top_color, bg_color, bg_color);
    draw_list->AddLine(
        ImVec2(row_left, row_top + 0.5f), ImVec2(row_right, row_top + 0.5f),
        WithOpacity(foreground_color, kTrackHeaderHighlightOpacity), 1.0f);
    DrawDropShadow(draw_list, row_left, row_right, row_bottom,
                   kTrackHeaderShadowHeight, kTrackHeaderShadowOpacity);
  } else if (static_cast<size_t>(group_index) < group_striped_.size() &&
             group_striped_[group_index]) {
    draw_list->AddRectFilled(
        ImVec2(row_left, band_top), ImVec2(row_right, band_bottom),
        WithOpacity(foreground_color, kTrackZebraStripeOpacity));
  }

  // 2. The whole label row is a single hit target: clicking an expandable
  // track toggles it, clicking any other track copies its name, and
  // right-clicking any track copies its name. The icon buttons at the right
  // (pin / hide and the drag handle) are excluded so they keep their own hit
  // targets.
  const Pixel trailing_buttons_width =
      CalculateTrailingButtonsWidth(TrailingButtonCount(group_index));
  const Pixel hit_right = label_right - trailing_buttons_width;
  bool row_clicked = false;
  bool row_hovered = false;
  bool row_hovered_for_tooltip = false;
  ImGui::SetCursorScreenPos(ImVec2(row_left, row_top));
  bool row_right_clicked = false;
  if (!IsOverlayCloseButtonCapturingInput() && hit_right > row_left &&
      row_height > 0.0f) {
    // Rows are pointer targets only; keyboard arrows navigate the timeline.
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    row_clicked = ImGui::InvisibleButton(
        "##track_label", ImVec2(hit_right - row_left, row_height));
    ImGui::PopItemFlag();
    row_hovered = ImGui::IsItemHovered();
    row_right_clicked = ImGui::IsItemClicked(ImGuiMouseButton_Right);
    row_hovered_for_tooltip =
        ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);
  }
  // Include the icon buttons area so the row stays highlighted while the
  // pointer moves onto the pin / hide buttons or the drag handle. Rows do not
  // react to the pointer while a track is dragged over them.
  const bool tracks_window_hovered =
      ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && !is_dragging_ &&
      !is_resizing_label_column_ && !is_dragging_track() &&
      !IsOverlayCloseButtonCapturingInput();
  const bool label_area_hovered =
      row_hovered ||
      (trailing_buttons_width > 0.0f && tracks_window_hovered &&
       ImGui::IsMouseHoveringRect(ImVec2(hit_right, row_top),
                                  ImVec2(label_right, row_bottom)));
  // Whether the pointer is over this track's events on the canvas. The label
  // resizer's hit area (which straddles the splitter) is excluded.
  const bool canvas_row_hovered =
      !label_area_hovered && tracks_window_hovered &&
      ImGui::IsMouseHoveringRect(ImVec2(label_right + kSplitterWidth, row_top),
                                 ImVec2(row_right, row_bottom));
  // Evaluate full-row hover before pushing the sidebar clip rect (which clips
  // ImGui::IsMouseHoveringRect to the label column), so hovering the canvas row
  // also reserves space for the revealed icon buttons.
  const bool is_drag_source = IsTrackDragSource(group_index);
  const bool trailing_buttons_visible =
      trailing_buttons_width > 0.0f &&
      ((track_management_enabled_ && is_process &&
        (pinned_track_names_.contains(group.name) ||
         hidden_track_names_.contains(group.name))) ||
       is_drag_source || IsTrackRowHovered(group_index));

  if (row_clicked) {
    // Clicking a label must not clear the current event selection.
    event_clicked_this_frame_ = true;
    if (expandable) {
      BeginExpandToggleMotion(group_index, group.expanded);
      group.expanded = !group.expanded;
      needs_layout_update = true;
    } else {
      CopyTrackName(group_index);
    }
  }
  if (row_right_clicked) {
    CopyTrackName(group_index);
  }
  if (row_hovered) {
    ImGui::SetMouseCursor(expandable ? ImGuiMouseCursor_Hand
                                     : ImGuiMouseCursor_TextInput);
  }

  // Hover feedback highlights the entire row (both the track's label pill and
  // its events' row on the canvas) whether the pointer is over the label or
  // over the canvas row.
  const Pixel splitter_x = row_left + effective_label_width_;
  const float label_emphasis =
      HoverFade(ImGui::GetID("##label_hover"), label_area_hovered);
  const float row_emphasis = HoverFade(
      ImGui::GetID("##row_hover"), label_area_hovered || canvas_row_hovered);
  if (row_emphasis > 0.0f) {
    draw_list->AddRectFilled(
        ImVec2(splitter_x, band_top), ImVec2(row_right, band_bottom),
        WithOpacity(foreground_color,
                    kTrackCanvasRowFocusOpacity * row_emphasis));
  }
  // The dragged track stays tinted with the accent color, so it is clear which
  // track moves.
  if (is_drag_source) {
    draw_list->AddRectFilled(ImVec2(splitter_x, band_top),
                             ImVec2(row_right, band_bottom),
                             WithOpacity(kTrackReorderAccentColor,
                                         kTrackReorderSourceCanvasOpacity));
  }

  // Tree guides: one vertical line per ancestor level, centered under the
  // ancestor's chevron. Each row draws its own segment (including the gap
  // above it), so consecutive children form a continuous line.
  const int depth = std::max(0, group.nesting_level - kProcessNestingLevel);
  const ImU32 guide_color =
      WithOpacity(foreground_color, kTrackTreeGuideOpacity);
  ImGui::PushClipRect(ImVec2(row_left, row_top - kThreadTrackGap),
                      ImVec2(splitter_x, row_bottom), true);
  for (int level = 0; level < depth; ++level) {
    const Pixel guide_x = std::floor(row_left + kTrackLabelPaddingLeft +
                                     level * kTrackChevronSlotWidth +
                                     kTrackChevronSlotWidth * 0.5f) +
                          0.5f;
    draw_list->AddLine(ImVec2(guide_x, row_top - kThreadTrackGap),
                       ImVec2(guide_x, row_bottom), guide_color, 1.0f);
  }
  ImGui::PopClipRect();

  // 3. Label column content, clipped so it never bleeds into the canvas.
  ImGui::PushClipRect(ImVec2(row_left, band_top),
                      ImVec2(splitter_x, band_bottom), true);

  // Frame the track's title line (rather than the full multi-level row height)
  // and add 1px symmetric vertical breathing room on child tracks so the pill
  // is centered on `first_line_center_y`.
  const Pixel pill_top = is_process ? row_top : (row_top - 1.0f);
  const Pixel pill_bottom =
      is_process ? row_bottom : (row_top + first_line_height + 1.0f);
  if (row_emphasis > 0.0f) {
    DrawRowPill(
        draw_list, ImVec2(row_left, pill_top), ImVec2(label_right, pill_bottom),
        WithOpacity(foreground_color, kTrackHoverOpacity * row_emphasis));
  }
  if (is_drag_source) {
    DrawRowPill(
        draw_list, ImVec2(row_left, pill_top), ImVec2(label_right, pill_bottom),
        WithOpacity(kTrackReorderAccentColor, kTrackReorderSourceOpacity));
  }
  if (copied_track_group_index_ == group_index) {
    // The copy flash fades out (or, without motion, shows briefly).
    const float flash = animations_enabled_
                            ? std::clamp((copy_notification_timer_ -
                                          (2.0f - kMotionCopyFlashSeconds)) /
                                             kMotionCopyFlashSeconds,
                                         0.0f, 1.0f)
                            : (copy_notification_timer_ > 1.8f ? 1.0f : 0.0f);
    if (flash > 0.0f) {
      DrawRowPill(draw_list, ImVec2(row_left, pill_top),
                  ImVec2(label_right, pill_bottom),
                  WithOpacity(kBlue60, kTrackCopyFlashOpacity * flash));
    }
  }

  // Chevron.
  const Pixel slot_left =
      row_left + kTrackLabelPaddingLeft + depth * kTrackChevronSlotWidth;
  const Pixel first_line_center_y = row_top + first_line_height * 0.5f;
  if (expandable) {
    DrawExpandChevron(
        draw_list,
        ImVec2(slot_left + kTrackChevronSlotWidth * 0.5f, first_line_center_y),
        openness, label_emphasis, foreground_color);
  } else if (const CounterTrackColors* counter_colors =
                 GetCounterTrackColors(group_index);
             counter_colors != nullptr) {
    // A color-coded counter has no chevron, so its slot holds a legend swatch
    // that ties the track name to the color of its chart.
    const Pixel center_x = slot_left + kTrackChevronSlotWidth * 0.5f;
    const Pixel half_size = kCounterLegendSwatchSize * 0.5f;
    draw_list->AddRectFilled(
        ImVec2(center_x - half_size, first_line_center_y - half_size),
        ImVec2(center_x + half_size, first_line_center_y + half_size),
        counter_colors->stroke, kCounterLegendSwatchRounding);
  }

  // Count chip on collapsed tracks: the number of hidden child tracks (or
  // levels, for a multi-level track without child tracks). The space of the
  // icon buttons is only reserved while they are visible (see DrawPinButton,
  // DrawHideButton and DrawTrackReorderHandle), so names use the full width
  // otherwise.
  const Pixel content_left = slot_left + kTrackChevronSlotWidth;
  const Pixel text_left = content_left + kTrackLabelGap;
  Pixel text_right = label_right - kTrackLabelPaddingRight -
                     (trailing_buttons_visible ? trailing_buttons_width : 0.0f);
  // The collapsed cues (count chip, stack hint) fade in as the row collapses
  // and out as it expands.
  const float collapsed_cue_alpha = expandable ? 1.0f - openness : 0.0f;
  const ImU32 accent_color =
      collapsed_cue_alpha > 0.0f ? GetGroupAccentColor(group_index) : 0;
  if (collapsed_cue_alpha > 0.0f) {
    const int hidden_count = group.has_children
                                 ? static_cast<int>(group.child_indices.size())
                                 : own_level_count;
    // "+N" reads as "N more inside". Formatted into a stack buffer to avoid a
    // per-frame allocation.
    char count_buffer[16];
    const int count_length =
        std::snprintf(count_buffer, sizeof(count_buffer), "+%d", hidden_count);
    const absl::string_view count_text(
        count_buffer,
        std::clamp<int>(count_length, 0, sizeof(count_buffer) - 1));
    if (hidden_count > 0 &&
        text_right - CountChipWidth(count_text) >= text_left) {
      // The chip is tinted with the track's accent color so it reads as part
      // of the track rather than generic chrome.
      const Pixel chip_left = DrawCountChip(
          draw_list, count_text, text_right, first_line_center_y,
          WithOpacity(accent_color,
                      kTrackCollapsedChipAccentOpacity * collapsed_cue_alpha),
          WithOpacity(foreground_color,
                      kTrackSecondaryTextOpacity * collapsed_cue_alpha));
      text_right = chip_left - kTrackLabelGap;
    }
  }

  // Track name and optional subtitle.
  absl::string_view display_name = group.name;
  const bool has_subtitle = !group.subtitle.empty();
  if (has_subtitle && display_name.size() > group.subtitle.size()) {
    display_name.remove_prefix(group.subtitle.size() + 1);
    if (!display_name.empty() && display_name.front() == '/') {
      display_name.remove_prefix(1);
    }
  }
  ImFont* const name_font = is_process ? traceviewer::fonts::title_small_strong
                                       : traceviewer::fonts::title_small;
  const ImU32 name_color =
      is_process ? foreground_color
                 : WithOpacity(foreground_color, kTrackSecondaryTextOpacity);
  const Pixel name_height = FontLineHeight(name_font);
  const Pixel subtitle_height =
      has_subtitle ? FontLineHeight(traceviewer::fonts::label_small) : 0.0f;
  const Pixel text_block_height = name_height + subtitle_height;
  // Roboto's cap-height center sits ~1px below `name_height * 0.5f` due to
  // ascender/descender metrics, so nudge single-line titles up by 1px for
  // optical centering inside the row pill.
  const Pixel name_top =
      std::round(row_top + (first_line_height - text_block_height) * 0.5f) -
      (has_subtitle ? 0.0f : 1.0f);
  const bool name_truncated =
      DrawTextWithEllipsis(name_font, display_name, name_color,
                           ImVec2(text_left, name_top), text_right);
  if (has_subtitle) {
    DrawTextWithEllipsis(traceviewer::fonts::label_small, group.subtitle,
                         palette_.GetColor(ColorPalette::Key::kSubtitle)
                             .value_or(kOnSecondaryFixedVariantColor),
                         ImVec2(text_left, name_top + name_height), text_right);
  }
  if (name_truncated && row_hovered_for_tooltip) {
    ShowCardTooltip(group.name);
  }

  ImGui::PopClipRect();

  if (collapsed_cue_alpha > 0.0f) {
    // The hint lives in the gap below the row, so it gets its own clip rect.
    ImGui::PushClipRect(ImVec2(row_left, row_bottom),
                        ImVec2(splitter_x, row_bottom + kThreadTrackGap), true);
    DrawCollapsedStackHint(draw_list, content_left,
                           label_right - kTrackLabelPaddingRight, row_bottom,
                           WithOpacity(accent_color, collapsed_cue_alpha));
    ImGui::PopClipRect();
  }

  if (DrawTrackManagementButtons(group_index, group, tracks_start_pos,
                                 first_line_height)) {
    needs_layout_update = true;
  }
  if (IsGroupReorderable(group_index)) {
    // The drag handle is the rightmost icon button of the label column.
    ImGui::SetCursorPos(
        ImVec2(tracks_start_pos.x + effective_label_width_ - kSplitterOffset -
                   kTrackIconButtonMarginRight - kTrackIconButtonSize,
               tracks_start_pos.y + group_offsets_[group_index]));
    DrawTrackReorderHandle(group_index, first_line_height);
  }

  ImGui::SetCursorPos(ImVec2(tracks_start_pos.x + effective_label_width_,
                             tracks_start_pos.y + group_offsets_[group_index]));

  if (is_collapsed) {
    DrawGroupPreview(group_index, px_per_time_unit_val);
  } else {
    DrawGroup(group_index, px_per_time_unit_val, scroll_y, window_height);
  }

  if (HandleProcessTrackHeaderClick(group_index, group, tracks_start_screen_pos,
                                    content_region_avail_width)) {
    needs_layout_update = true;
  }
  if (accordion_clip_top.has_value()) {
    ImGui::PopClipRect();
  }
  ImGui::PopID();

  return needs_layout_update;
}

bool Timeline::HandleProcessTrackHeaderClick(
    int group_index, Group& group, const ImVec2& tracks_start_screen_pos,
    Pixel content_region_avail_width) {
  if (group.nesting_level != kProcessNestingLevel ||
      !IsGroupExpandable(group_index, timeline_data_)) {
    return false;
  }
  // Releasing the mouse to drop a dragged track or dismiss an overlay close
  // button is not a header click.
  if (is_dragging_track() || IsOverlayCloseButtonCapturingInput()) {
    return false;
  }

  const Pixel timeline_start_x =
      tracks_start_screen_pos.x + effective_label_width_;
  const Pixel timeline_end_x =
      tracks_start_screen_pos.x + content_region_avail_width;
  if (timeline_start_x >= timeline_end_x) {
    return false;
  }

  const ImVec2 header_min(timeline_start_x, tracks_start_screen_pos.y +
                                                group_offsets_[group_index]);
  const ImVec2 header_max(timeline_end_x, tracks_start_screen_pos.y +
                                              group_offsets_[group_index] +
                                              kProcessTrackHeight);

  if (!ImGui::IsMouseHoveringRect(header_min, header_max)) {
    return false;
  }

  // Check for mouse click release. Ignore if Ctrl/Super is held (used for
  // bookmarks).
  if (ImGui::IsMouseReleased(0) && !ImGui::GetIO().KeyCtrl &&
      !ImGui::GetIO().KeySuper) {
    bool is_click = true;
    if (selection_start_pos_) {
      const float dx = ImGui::GetIO().MousePos.x - selection_start_pos_->x;
      const float dy = ImGui::GetIO().MousePos.y - selection_start_pos_->y;
      const float distance_squared = dx * dx + dy * dy;
      if (distance_squared > kClickDistanceThresholdSquared) {
        is_click = false;
      }
    }
    if (is_click) {
      BeginExpandToggleMotion(group_index, group.expanded);
      group.expanded = !group.expanded;
      event_clicked_this_frame_ = true;
      return true;
    }
  }

  return false;
}

EventRect Timeline::CalculateEventRect(
    Microseconds start, Microseconds end, Pixel screen_x_offset,
    Pixel screen_y_offset, double px_per_time_unit, int level_in_group,
    Pixel timeline_width, Pixel event_height, Pixel padding_bottom) const {
  const Pixel left = TimeToScreenX(start, screen_x_offset, px_per_time_unit);
  Pixel right = TimeToScreenX(end, screen_x_offset, px_per_time_unit);

  // Ensure minimum width for visibility.
  right = std::max(right, left + kEventMinimumDrawWidth);
  // Apply right-side event padding to the right boundary.
  right -= kEventPaddingRight;

  const Pixel top =
      screen_y_offset + level_in_group * (event_height + padding_bottom);
  const Pixel bottom = top + event_height;

  const Pixel timeline_right_boundary = screen_x_offset + timeline_width;

  // If the event ends before the visible area starts, return a zero-width
  // rectangle at the left boundary.
  if (right < screen_x_offset) {
    return {screen_x_offset, top, screen_x_offset, bottom};
  }
  // If the event starts after the visible area ends, return a zero-width
  // rectangle at the right boundary.
  if (left > timeline_right_boundary) {
    return {timeline_right_boundary, top, timeline_right_boundary, bottom};
  }

  // Clip the event rectangle to the visible window bounds.
  const Pixel clipped_left = std::max(left, screen_x_offset);
  const Pixel clipped_right = std::min(right, timeline_right_boundary);

  return {clipped_left, top, clipped_right, bottom};
}

ImVec2 Timeline::CalculateEventTextRect(absl::string_view event_name,
                                        const EventRect& event_rect) const {
  const ImVec2 text_size = GetTextSize(event_name);

  // Center the text within the clipped visible portion of the event.
  const Pixel clipped_width = event_rect.right - event_rect.left;
  const Pixel text_x = event_rect.left + (clipped_width - text_size.x) * 0.5f;
  const Pixel event_height = event_rect.bottom - event_rect.top;
  const Pixel text_y = event_rect.top + (event_height - text_size.y) * 0.5f;

  // Ensure the text starts at least at the left boundary of the event rect.
  // ImGui's PushClipRect in DrawEventName will handle the right boundary
  // clipping.
  const Pixel text_x_clipped = std::max(text_x, event_rect.left);

  return ImVec2(text_x_clipped, text_y);
}

std::string Timeline::GetTextForDisplay(absl::string_view event_name,
                                        Pixel available_width) const {
  const Pixel text_width = GetTextSize(event_name).x;

  if (text_width > available_width) {
    // Truncate text with "..." at the end
    const Pixel ellipsis_width = GetTextSize("...").x;
    if (available_width <= ellipsis_width) {
      return "";
    }

    // Binary search for the longest prefix that fits within the available
    // width.
    int low = 0, high = event_name.length(), fit_len = 0;
    while (low <= high) {
      const int mid = low + (high - low) / 2;
      if (GetTextSize(absl::string_view(event_name.data(), mid)).x +
              ellipsis_width <=
          available_width) {
        fit_len = mid;
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }

    if (fit_len == 0) {
      return "";
    }

    return absl::StrCat(event_name.substr(0, fit_len), "...");
  }
  return std::string(event_name);
}

Microseconds Timeline::PixelToTime(Pixel pixel_offset,
                                   double px_per_time_unit) const {
  if (px_per_time_unit <= 0) return visible_range().start();
  return visible_range().start() +
         (static_cast<Microseconds>(pixel_offset) / px_per_time_unit);
}

Pixel Timeline::TimeToPixel(Microseconds time, double px_per_time_unit) const {
  if (px_per_time_unit <= 0) return 0;
  return static_cast<Pixel>((time - visible_range_->start()) *
                            px_per_time_unit);
}

Pixel Timeline::TimeToScreenX(Microseconds time, Pixel screen_x_offset,
                              double px_per_time_unit) const {
  return screen_x_offset + TimeToPixel(time, px_per_time_unit);
}

void Timeline::ConstrainTimeRange(TimeRange& range) const {
  if (range.duration() < kMinDurationMicros) {
    double center = range.center();
    range = {center - kMinDurationMicros / 2.0,
             center + kMinDurationMicros / 2.0};
  }
  if (range.start() < data_time_range_.start()) {
    // When shifting the start to data_time_range_.start(), ensure the
    // new end does not exceed data_time_range_.end().
    range = {data_time_range_.start(),
             std::min(range.end() + data_time_range_.start() - range.start(),
                      data_time_range_.end())};
  } else if (range.end() > data_time_range_.end()) {
    // When shifting the end to data_time_range_.end(), ensure the new
    // start does not go before data_time_range_.start() by taking the
    // maximum.
    range = {std::max(range.start() - range.end() + data_time_range_.end(),
                      data_time_range_.start()),
             data_time_range_.end()};
  }
}

absl::string_view Timeline::GetEventName(const Group* absl_nullable group,
                                         int event_index) const {
  if (event_index < 0) return "";
  const size_t idx = static_cast<size_t>(event_index);
  return (group != nullptr) ? timeline_data_.GetEntryName(*group, idx)
                            : timeline_data_.GetEntryName(idx);
}

absl::string_view Timeline::GetEventName(int event_index) const {
  return GetEventName(nullptr, event_index);
}

EventData Timeline::CreateBaseEventData(int event_index, bool is_hover) const {
  EventData event_data;
  event_data.try_emplace(kEventSelectedIndex, event_index);
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.total_events()) {
    return event_data;
  }
  const size_t idx = static_cast<size_t>(event_index);
  event_data.try_emplace(kEventSelectedName,
                         std::string(GetEventName(event_index)));
  const Microseconds start_ts = timeline_data_.EntryStartUs(idx);
  event_data.try_emplace(kEventSelectedStart, start_ts);
  event_data.try_emplace(kEventSelectedStartFormatted,
                         FormatRulerLabel(start_ts, /*tick_interval=*/0.0));
  const Microseconds total_ts = timeline_data_.EntryTotalUs(idx);
  event_data.try_emplace(kEventSelectedDuration, total_ts);
  event_data.try_emplace(kEventSelectedDurationFormatted,
                         FormatDuration(total_ts, time_axis_unit_));
  const int level = timeline_data_.GetEntryLevelSafe(idx);
  if (level >= 0) {
    ProcessId pid = 0;
    if (const Group* grp = timeline_data_.FindGroupForLevel(level)) {
      pid = grp->pid;
      event_data.try_emplace(kEventSelectedTrackName, grp->name);
    }
    event_data.try_emplace(kEventSelectedPid, static_cast<double>(pid));
  }
  if (timeline_data_.HasEntryArgs(event_index)) {
    const absl::flat_hash_map<std::string, std::string> args =
        timeline_data_.GetEntryArgs(event_index);
    if (const auto it = args.find("uid");
        it != args.end() && it->second != "0") {
      event_data.try_emplace(kEventSelectedUid, it->second);
    }
    if (const auto it = args.find(kHloModule); it != args.end()) {
      event_data.try_emplace(kEventSelectedHloModuleName, it->second);
    }
    if (const auto it = args.find(kHloOp); it != args.end()) {
      event_data.try_emplace(kEventSelectedHloOpName, it->second);
    }
    if (!is_hover) {
      EventData js_args;
      js_args.reserve(args.size());
      for (const auto& [key, value] : args) {
        js_args.try_emplace(key, value);
      }
      event_data.try_emplace(kEventSelectedArgs, std::move(js_args));
    }
  }
  if (!is_hover) {
    auto create_flow_event_detail = [&](int flow_idx) -> EventData {
      EventData detail;
      detail.try_emplace(kEventSelectedIndex, flow_idx);
      if (flow_idx < 0 ||
          static_cast<size_t>(flow_idx) >= timeline_data_.total_events()) {
        return detail;
      }
      const size_t u_idx = static_cast<size_t>(flow_idx);
      detail.try_emplace(kEventSelectedName,
                         std::string(GetEventName(flow_idx)));
      const Microseconds flow_start_ts = timeline_data_.EntryStartUs(u_idx);
      detail.try_emplace(kEventSelectedStart, flow_start_ts);
      detail.try_emplace(
          kEventSelectedStartFormatted,
          FormatRulerLabel(flow_start_ts, /*tick_interval=*/0.0));
      const Microseconds flow_total_ts = timeline_data_.EntryTotalUs(u_idx);
      detail.try_emplace(kEventSelectedDuration, flow_total_ts);
      detail.try_emplace(kEventSelectedDurationFormatted,
                         FormatDuration(flow_total_ts, time_axis_unit_));
      const int flow_level = timeline_data_.GetEntryLevelSafe(u_idx);
      if (flow_level >= 0) {
        ProcessId pid = 0;
        if (const Group* grp = timeline_data_.FindGroupForLevel(flow_level)) {
          pid = grp->pid;
        }
        detail.try_emplace(kEventSelectedPid, static_cast<double>(pid));
      }
      return detail;
    };

    std::vector<EventData> inbound, outbound;
    ForEachFlowLineForEvent(
        timeline_data_, event_index, [&](const FlowLine& flow) {
          const int src = timeline_data_.FindEventIndexAt(flow.source_level,
                                                          flow.source_ts);
          const int tgt = timeline_data_.FindEventIndexAt(flow.target_level,
                                                          flow.target_ts);
          if (src == event_index && tgt >= 0) {
            outbound.push_back(create_flow_event_detail(tgt));
          } else if (tgt == event_index && src >= 0) {
            inbound.push_back(create_flow_event_detail(src));
          }
        });
    if (!inbound.empty()) {
      event_data.try_emplace(kEventSelectedInboundFlows, std::move(inbound));
    }
    if (!outbound.empty()) {
      event_data.try_emplace(kEventSelectedOutboundFlows, std::move(outbound));
    }
  }
  return event_data;
}

void Timeline::EmitEventSelected(int event_index) {
  if (!event_callback_) return;
  EventData event_data = CreateBaseEventData(event_index, /*is_hover=*/false);
  if (!event_tooltip_enabled_) {
    PopulateEventSelectedScheduleDetails(event_index, event_data);
  }
  event_callback_(kEventSelected, event_data);
}

void Timeline::SetSelectedEventDependencies(
    std::vector<std::string> operand_names,
    std::vector<std::string> consumer_names) {
  for (std::string& name : operand_names) StripLeadingPercent(name);
  for (std::string& name : consumer_names) StripLeadingPercent(name);
  dependencies_ = ResolveEventDependencies(
      timeline_data_, selected_event_index_, std::move(operand_names),
      std::move(consumer_names));
  EmitSelectedEventDependencies();
  // The names usually arrive after the frame that selected the event.
  if (hlo_dependency_arrows_enabled_ && redraw_callback_) redraw_callback_();
}

void Timeline::EmitSelectedEventDependencies() {
  if (!event_callback_) return;
  auto resolve_names = [this](absl::Span<const int> indices) {
    std::vector<std::string> names;
    names.reserve(indices.size());
    for (const int idx : indices) {
      names.push_back(std::string(GetEventName(idx)));
    }
    return names;
  };
  EventData event_data;
  event_data.try_emplace(kEventSelectedIndex, dependencies_.event_index);
  event_data.try_emplace(kSelectedEventDependenciesOperands,
                         resolve_names(dependencies_.producer_indices));
  event_data.try_emplace(kSelectedEventDependenciesConsumers,
                         resolve_names(dependencies_.consumer_indices));
  event_callback_(kSelectedEventDependencies, event_data);
}

void Timeline::SelectAdjacentEvent(std::string op_name, bool is_operand) {
  StripLeadingPercent(op_name);
  if (op_name.empty()) return;
  const EventDependencies dependencies =
      is_operand
          ? ResolveEventDependencies(timeline_data_, selected_event_index_,
                                     /*operand_names=*/{std::move(op_name)},
                                     /*consumer_names=*/{})
          : ResolveEventDependencies(timeline_data_, selected_event_index_,
                                     /*operand_names=*/{},
                                     /*consumer_names=*/{std::move(op_name)});
  const std::vector<int>& indices = is_operand ? dependencies.producer_indices
                                               : dependencies.consumer_indices;
  if (indices.empty()) {
    ShowNavigationWarningNotification("Event not found");
    return;
  }
  ZoomEvent(indices.front());
}

void Timeline::EmitEventHovered(int event_index, float mouse_x, float mouse_y) {
  if (!event_callback_) return;
  EventData event_data = CreateBaseEventData(event_index, /*is_hover=*/true);
  event_data.try_emplace("mouse_x", static_cast<double>(mouse_x));
  event_data.try_emplace("mouse_y", static_cast<double>(mouse_y));

  if (!event_tooltip_enabled_) {
    PopulateEventHoveredScheduleDetails(event_index, event_data);
  }
  event_callback_(kEventHovered, event_data);
}

void Timeline::EmitViewportChanged(const TimeRange& range) {
  EventData range_obj;
  range_obj[kViewportChangedMin] = range.start();
  range_obj[kViewportChangedMax] = range.end();
  EventData detail_obj;
  detail_obj[kViewportChangedRange] = range_obj;
  event_callback_(kViewportChanged, detail_obj);
}

void Timeline::EmitMouseModeChanged() {
  if (!event_callback_) return;
  EventData event_data;
  event_data.try_emplace(kMouseModeKey, static_cast<int>(mouse_mode_));
  event_callback_(kMouseModeChanged, event_data);
}

void Timeline::ShowNavigationWarningNotification(absl::string_view message) {
  bounds_notification_message_ = std::string(message);
  bounds_notification_timer_ = 2.0f;
  if (redraw_callback_) redraw_callback_();
}

void Timeline::RevealEvent(int event_index) {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount()) {
    LOG(ERROR) << "Invalid event index: " << event_index;
    return;
  }

  SetSelectedEventIndex(event_index);
  event_index_to_scroll_to_ = event_index;
  ExpandRelatedTracks(event_index);

  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  Microseconds event_duration = timeline_data_.EntryTotalUs(event_index);
  // Marker entries or zero duration events.
  if (std::isnan(event_duration) || event_duration <= 0) {
    event_duration = kMinVisibleEventDuration;
  }
  const Microseconds end = start + event_duration;
  const Microseconds time_left = visible_range().start();
  const Microseconds time_right = visible_range().end();
  const Microseconds current_duration = visible_range().duration();

  Microseconds min_entry_time_window =
      std::min(event_duration, current_duration);

  // Ensure at least 30 pixels are visible.
  double min_visible_width_px = 30.0;
  double px_per_time = px_per_time_unit();
  if (px_per_time > 0) {
    double time_per_px = 1.0 / px_per_time;
    min_entry_time_window =
        std::max(min_entry_time_window, time_per_px * min_visible_width_px);
  }

  if (time_left > end) {
    double delta = time_left - end + min_entry_time_window;
    TimeRange new_range = {time_left - delta, time_right - delta};
    ConstrainTimeRange(new_range);
    SetVisibleRange(new_range, /*animate=*/true);
  } else if (time_right < start) {
    double delta = start - time_right + min_entry_time_window;
    TimeRange new_range = {time_left + delta, time_right + delta};
    ConstrainTimeRange(new_range);
    SetVisibleRange(new_range, /*animate=*/true);
  }

  EmitEventSelected(event_index);
}

void Timeline::RevealEvent(int index, absl::string_view name,
                           Microseconds start_us, Microseconds duration_us) {
  // Tolerance in microseconds to accommodate floating-point conversion jitter
  // across the JavaScript/WASM boundary (e.g. double precision differences).
  constexpr Microseconds kTimestampToleranceUs = 1.0;

  const size_t n = timeline_data_.TimedEventCount();

  auto matches_identity = [&](size_t i) {
    if (std::abs(timeline_data_.EntryStartUs(i) - start_us) >=
        kTimestampToleranceUs) {
      return false;
    }
    const Microseconds entry_dur = timeline_data_.EntryTotalUs(i);
    const bool durations_match =
        (std::isnan(entry_dur) && std::isnan(duration_us)) ||
        (entry_dur <= 0.0 && duration_us <= 0.0) ||
        std::abs(entry_dur - duration_us) < kTimestampToleranceUs;
    return durations_match && GetEventName(static_cast<int>(i)) == name;
  };

  int target_index = -1;
  if (index >= 0 && static_cast<size_t>(index) < n &&
      matches_identity(static_cast<size_t>(index))) {
    target_index = index;
  } else {
    for (size_t i = 0; i < n; ++i) {
      if (matches_identity(i)) {
        target_index = static_cast<int>(i);
        break;
      }
    }
  }

  if (target_index != -1) {
    RevealEvent(target_index);
  } else {
    ShowNavigationWarningNotification("Event not found");
  }
}

void Timeline::ZoomEvent(int event_index) {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount()) {
    LOG(ERROR) << "Invalid event index: " << event_index;
    return;
  }

  SetSelectedEventIndex(event_index);
  event_index_to_scroll_to_ = event_index;
  ExpandRelatedTracks(event_index);

  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  const Microseconds event_duration = timeline_data_.EntryTotalUs(event_index);
  // When navigating to an event, set the visible duration to 2.5 times the
  // event's duration to provide context around the event. Clamp the
  // duration between 10us and 5s to prevent zooming in too far on
  // short events or zooming out too far on long events.
  const Microseconds duration =
      std::max(kEventNavigationMinDurationMicros,
               std::min(event_duration * kEventNavigationZoomFactor,
                        kEventNavigationMaxDurationMicros));
  const Microseconds center = start + event_duration / 2.0;
  TimeRange new_range = {center - duration / 2.0, center + duration / 2.0};
  ConstrainTimeRange(new_range);

  SetVisibleRange(new_range, /*animate=*/true);

  EmitEventSelected(event_index);
}

void Timeline::SelectPreviousEvent() {
  if (timeline_data_.total_levels() == 0 || selected_event_index_ < 0 ||
      static_cast<size_t>(selected_event_index_) >=
          timeline_data_.total_events()) {
    return;
  }

  const int level = timeline_data_.GetEntryLevelSafe(selected_event_index_);
  if (level < 0 || level >= timeline_data_.total_levels()) {
    return;
  }

  if (timeline_data_.HasContiguousLevelOrder()) {
    const size_t lvl_start = timeline_data_.level_offsets[level];
    if (selected_event_index_ > static_cast<int>(lvl_start)) {
      RevealEvent(selected_event_index_ - 1);
    }
    return;
  }

  const absl::Span<const int> events_on_level =
      timeline_data_.level_events(level);
  const absl::Span<const int>::const_iterator it = std::find(
      events_on_level.begin(), events_on_level.end(), selected_event_index_);
  if (it != events_on_level.end() && it != events_on_level.begin()) {
    RevealEvent(*(it - 1));
  }
}

void Timeline::SelectNextEvent() {
  if (timeline_data_.total_levels() == 0 || selected_event_index_ < 0 ||
      static_cast<size_t>(selected_event_index_) >=
          timeline_data_.total_events()) {
    return;
  }

  const int level = timeline_data_.GetEntryLevelSafe(selected_event_index_);
  if (level < 0 || level >= timeline_data_.total_levels()) {
    return;
  }

  if (timeline_data_.HasContiguousLevelOrder()) {
    const size_t lvl_end = timeline_data_.level_offsets[level + 1];
    if (static_cast<size_t>(selected_event_index_ + 1) < lvl_end) {
      RevealEvent(selected_event_index_ + 1);
    }
    return;
  }

  const absl::Span<const int> events_on_level =
      timeline_data_.level_events(level);
  const absl::Span<const int>::const_iterator it = std::find(
      events_on_level.begin(), events_on_level.end(), selected_event_index_);
  if (it != events_on_level.end() && (it + 1) != events_on_level.end()) {
    RevealEvent(*(it + 1));
  }
}

// Computes the bounding time range of the active selection, handling either
// multiple selection (via selected_event_indices_) or single selection
// (via selected_event_index_). Returns std::nullopt if no event is selected.
std::optional<TimeRange> Timeline::GetSelectionTimeRange() const {
  if (!selected_event_indices_.empty()) {
    const size_t num_entries = timeline_data_.TimedEventCount();
    Microseconds min_start = std::numeric_limits<Microseconds>::infinity();
    Microseconds max_end = -std::numeric_limits<Microseconds>::infinity();

    selected_event_indices_.ForEachSetBit([&](int idx) {
      if (static_cast<size_t>(idx) < num_entries) {
        const Microseconds start = timeline_data_.EntryStartUs(idx);
        Microseconds duration = timeline_data_.EntryTotalUs(idx);
        if (std::isnan(duration) || duration <= 0) {
          duration = kMinVisibleEventDuration;
        }
        min_start = std::min(min_start, start);
        max_end = std::max(max_end, start + duration);
      }
    });
    if (min_start <= max_end) {
      return TimeRange(min_start, max_end);
    }
  } else if (selected_event_index_ >= 0 &&
             static_cast<size_t>(selected_event_index_) <
                 timeline_data_.TimedEventCount()) {
    const Microseconds start =
        timeline_data_.EntryStartUs(selected_event_index_);
    Microseconds duration = timeline_data_.EntryTotalUs(selected_event_index_);
    if (std::isnan(duration) || duration <= 0) {
      duration = kMinVisibleEventDuration;
    }
    return TimeRange(start, start + duration);
  }
  return std::nullopt;
}

void Timeline::ExpandRelatedTracks(int event_index) {
  if (event_index < 0) return;
  const int level =
      timeline_data_.GetEntryLevelSafe(static_cast<size_t>(event_index));
  if (level < 0) return;
  int group_index = -1;
  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    int next_group_start_level = GetNextGroupStartLevel(timeline_data_, i);
    if (level >= timeline_data_.groups[i].start_level &&
        level < next_group_start_level) {
      group_index = i;
      break;
    }
  }

  if (group_index != -1) {
    bool changed = false;
    if (!timeline_data_.groups[group_index].expanded) {
      timeline_data_.groups[group_index].expanded = true;
      changed = true;
    }
    int current_nesting = timeline_data_.groups[group_index].nesting_level;
    int root_process_index =
        current_nesting == kProcessNestingLevel ? group_index : -1;
    for (int i = group_index - 1; i >= 0 && current_nesting > 0; --i) {
      if (timeline_data_.groups[i].nesting_level < current_nesting) {
        if (!timeline_data_.groups[i].expanded) {
          timeline_data_.groups[i].expanded = true;
          changed = true;
        }
        current_nesting = timeline_data_.groups[i].nesting_level;
        if (current_nesting == kProcessNestingLevel) {
          root_process_index = i;
        }
      }
    }
    if (track_management_enabled_) {
      const HeaderSection section =
          root_process_index == -1
              ? HeaderSection::kAll
              : GetProcessHeaderSection(
                    timeline_data_.groups[root_process_index].name);
      bool& section_expanded = HeaderSectionExpanded(section);
      if (!section_expanded) {
        section_expanded = true;
        changed = true;
      }
    }
    if (changed) {
      UpdateLevelPositions(timeline_data_);
      if (redraw_callback_) redraw_callback_();
    }
  }
}

void Timeline::HideTrack(absl::string_view name) {
  hidden_track_names_.insert(std::string(name));
  UpdateLevelPositions(timeline_data_);
  if (redraw_callback_) redraw_callback_();
}

void Timeline::CalculateBezierControlPoints(float start_x, float start_y,
                                            float end_x, float end_y,
                                            ImVec2& cp0, ImVec2& cp1) {
  const Pixel dist = std::abs(end_x - start_x) * 0.5f;
  cp0 = ImVec2(start_x + dist, start_y);
  cp1 = ImVec2(end_x - dist, end_y);
}

// Pans the visible time range by pixel_amount.
// `warn_at_boundary` controls whether attempting to pan past the trace boundary
// triggers a navigation warning toast notification. It is set to true for
// deliberate navigation actions (keyboard shortcuts, mouse dragging) and false
// for continuous wheel/trackpad scrolling to avoid false-positive warnings from
// minor horizontal hardware drift.
void Timeline::Pan(Pixel pixel_amount, bool warn_at_boundary) {
  // Ignore zero pixel deltas.
  if (pixel_amount == 0.0f) return;

  const Microseconds target_duration = visible_range_.target().duration();
  // Require a finite positive timeline width and positive target duration to
  // avoid division by zero or invalid offsets.
  // NOMUTANTS(ROR): `current_timeline_width_ <= 0.0f` vs `< 0.0f` prevents
  // float division by zero under UBSan; IEEE-754 builds also catch the
  // resulting +/-Inf via `std::isfinite(time_offset)` below.
  if (!std::isfinite(current_timeline_width_) ||
      current_timeline_width_ <= 0.0f || target_duration <= 0.0) {
    return;
  }

  const double time_offset =
      (static_cast<double>(pixel_amount) * target_duration) /
      static_cast<double>(current_timeline_width_);
  if (!std::isfinite(time_offset)) return;
  TimeRange new_range = visible_range_.target() + time_offset;

  const bool showing_entire_trace =
      visible_range_.target().start() <= data_time_range_.start() &&
      visible_range_.target().end() >= data_time_range_.end();

  if (warn_at_boundary && !showing_entire_trace) {
    if (pixel_amount < 0.0 && new_range.start() < data_time_range_.start()) {
      ShowNavigationWarningNotification(
          "Cannot pan further left: reached the beginning of the trace.");
    } else if (pixel_amount > 0.0 && new_range.end() > data_time_range_.end()) {
      ShowNavigationWarningNotification(
          "Cannot pan further right: reached the end of the trace.");
    }
  }

  ConstrainTimeRange(new_range);

  // Snap mouse drags directly so the timeline tracks the cursor without lag;
  // animate keyboard and wheel pans when smooth navigation is on.
  SetVisibleRange(new_range, /*animate=*/!is_mouse_drag_panning_);
  EmitViewportChanged(new_range);
}

void Timeline::Scroll(Pixel pixel_amount) {
  // If the pixel amount is 0, we don't need to scroll.
  if (pixel_amount == 0.0) return;

  ImGui::SetScrollY(ImGui::GetScrollY() + pixel_amount);
}

void Timeline::Zoom(float zoom_factor) {
  ImGuiContext* context = ImGui::GetCurrentContext();
  // Use the latest mouse position as the zoom pivot if an ImGui window is
  // active and the mouse is within the timeline area.
  // We use IsMouseHoveringRect solely to check if the mouse position is within
  // the timeline bounds, as we don't rely on the window's hover state.
  // The cursor position is mapped into visible_range_.target() rather than the
  // currently animated on-screen range so that repeated zooms during animation
  // do not drift away from the pivot. If the mouse is outside the timeline
  // area (or outside an active window context, such as when triggered via
  // external toolbar actions or unit tests), we fallback to using the target
  // visible range center.
  if (context != nullptr && context->CurrentWindow != nullptr) {
    const ImRect timeline_area = GetTimelineArea();
    if (ImGui::IsMouseHoveringRect(timeline_area.Min, timeline_area.Max)) {
      const TimeRange& target_range = visible_range_.target();
      const Microseconds pivot =
          target_range.start() +
          (static_cast<Microseconds>(ImGui::GetMousePos().x -
                                     timeline_area.Min.x) /
           current_timeline_width_) *
              target_range.duration();

      Zoom(zoom_factor, pivot);
      return;
    }
  }

  Zoom(zoom_factor, visible_range_.target().center());
}

void Timeline::Zoom(float zoom_factor, Microseconds pivot) {
  if (std::isnan(zoom_factor) || zoom_factor < 0.0f || zoom_factor == 1.0f) {
    return;
  }

  // Clamp the zoom factor symmetrically so neither zoom-in underflow nor
  // zoom-out overflow (e.g. std::exp(+inf)) collapses or corrupts the range.
  zoom_factor =
      std::clamp(zoom_factor, kMinZoomFactor, 1.0f / kMinZoomFactor);

  TimeRange new_range = visible_range_.target();
  new_range.Zoom(zoom_factor, pivot);

  if (zoom_factor < 1.0) {
    const Microseconds current_duration = visible_range_.target().duration();
    // Floating-point precision tolerance for duration comparison.
    // In IEEE 754 double precision, 1 ULP at a given timestamp magnitude is
    // approximately `epsilon * end()`. When timestamps are large
    // (e.g., 10^6 us or more), calculating duration (`end - start`) or range
    // scaling can accumulate rounding error of several ULPs. At
    // kMinDurationMicros (1 ps), this rounding error can cause the measured
    // duration to exceed kMinDurationMicros by a fraction of a percent even
    // when zoomed to the limit, which would otherwise allow an extra zoom step
    // and cause pivot drift. Scaling 4.0 * epsilon by
    // visible_range_.target().end() accounts for this precision loss
    // dynamically based on the timestamp magnitude.
    const Microseconds min_duration_tolerance =
        4.0 * std::numeric_limits<double>::epsilon() *
        visible_range_.target().end();
    // If already at or below the minimum zoom duration, do not zoom or pan.
    if (current_duration <= kMinDurationMicros + min_duration_tolerance) {
      ShowNavigationWarningNotification(
          "Cannot zoom in further: minimum zoom duration reached.");
      return;
    }
    if (new_range.duration() < kMinDurationMicros) {
      new_range = visible_range_.target();
      new_range.Zoom(kMinDurationMicros / current_duration, pivot);
      ShowNavigationWarningNotification(
          "Cannot zoom in further: minimum zoom duration reached.");
    }
  } else if (zoom_factor > 1.0) {
    TimeRange constrained_range = new_range;
    ConstrainTimeRange(constrained_range);
    if (constrained_range.duration() < new_range.duration() ||
        (visible_range_.target().start() <= data_time_range_.start() &&
         visible_range_.target().end() >= data_time_range_.end())) {
      ShowNavigationWarningNotification(
          "Cannot zoom out further: showing the entire trace.");
    }
  }

  ConstrainTimeRange(new_range);

  // Update the target of the animated visible range. The timeline will animate
  // towards this new zoom level.
  SetVisibleRange(new_range, /*animate=*/true);
  EmitViewportChanged(new_range);
}

void Timeline::ApplySnapping(TimeRange& range) {
  // Snapping only applies when in measuring mode (kTiming) or when Shift+Drag
  // is used to select a time range.
  if (mouse_mode_ != MouseMode::kTiming && !ImGui::GetIO().KeyShift &&
      !time_range_resizing_state_.has_value()) {
    return;
  }
  const double px_per_time = px_per_time_unit();
  if (px_per_time <= 0) return;

  const Microseconds threshold = 16.0 / px_per_time;
  const Microseconds original_duration = visible_range_.target().duration();
  const bool is_pan = std::abs(range.duration() - original_duration) < 1e-6;

  Microseconds best_diff_start = threshold;
  Microseconds best_diff_end = threshold;
  Microseconds snapped_start_time = range.start();
  Microseconds snapped_end_time = range.end();
  bool snapped_start = false;
  bool snapped_end = false;

  bool is_resizing = time_range_resizing_state_.has_value();
  bool resize_start = is_resizing && time_range_resizing_state_->is_start_edge;
  bool resize_end = is_resizing && !time_range_resizing_state_->is_start_edge;

  // 1. Check selected time ranges (ONLY if we are NOT resizing!)
  if (!is_resizing) {
    for (const auto& sel_range : selected_time_ranges_) {
      if (!is_resizing || resize_start) {
        ApplySnappingToEdge(range.start(), threshold,
                            {sel_range.start(), sel_range.end()},
                            best_diff_start, snapped_start_time, snapped_start);
      }
      if (!is_resizing || resize_end) {
        ApplySnappingToEdge(range.end(), threshold,
                            {sel_range.start(), sel_range.end()}, best_diff_end,
                            snapped_end_time, snapped_end);
      }
    }
  }

  // 2. Check all visible events
  if (!is_resizing || resize_start) {
    FindNearestEventEdge(range.start(), threshold, best_diff_start,
                         snapped_start_time, snapped_start);
  }
  if (!is_resizing || resize_end) {
    FindNearestEventEdge(range.end(), threshold, best_diff_end,
                         snapped_end_time, snapped_end);
  }

  if (is_pan) {
    if (snapped_start) {
      range = {snapped_start_time, snapped_start_time + original_duration};
    } else if (snapped_end) {
      range = {snapped_end_time - original_duration, snapped_end_time};
    }
  } else {
    Microseconds final_start =
        snapped_start ? snapped_start_time : range.start();
    Microseconds final_end = snapped_end ? snapped_end_time : range.end();
    range = TimeRange(std::min(final_start, final_end),
                      std::max(final_start, final_end));
  }
}

void Timeline::FindNearestEventEdge(Microseconds time, Microseconds threshold,
                                    Microseconds& best_diff,
                                    Microseconds& snapped_time,
                                    bool& snapped) const {
  const double px_per_time = px_per_time_unit();
  if (px_per_time <= 0) return;

  Pixel current_scroll_y = ImGui::GetScrollY();
  Pixel window_height = ImGui::GetWindowHeight();
  ImVec2 mouse_pos = ImGui::GetMousePos();

  for (int group_index = 0; group_index < timeline_data_.groups.size();
       ++group_index) {
    if (group_index >= group_visible_.size() || !group_visible_[group_index]) {
      continue;
    }

    // Determine the bottom edge of this group by finding the next visible group
    Pixel group_bottom_offset = group_offsets_.back();
    for (int next_visible_group = group_index + 1;
         next_visible_group < group_visible_.size(); ++next_visible_group) {
      if (group_visible_[next_visible_group]) {
        group_bottom_offset = group_offsets_[next_visible_group];
        break;
      }
    }

    Pixel group_top_y =
        tracks_start_screen_pos_.y + group_offsets_[group_index];
    Pixel group_bottom_y = tracks_start_screen_pos_.y + group_bottom_offset;

    bool is_group_hovered =
        mouse_pos.y >= group_top_y && mouse_pos.y <= group_bottom_y;

    // If we are actively resizing, the mouse might drift vertically out of the
    // original track bounding box, but we STILL ONLY want to snap to the
    // hovered track. If the mouse vertically leaves the track but the user is
    // still dragging horizontally, they don't want snapping to suddenly jump to
    // the adjacent track their mouse fell into. However, since we don't save
    // the original track, finding the vertically hovered one is the best we can
    // do.
    if (!is_group_hovered) {
      continue;
    }

    const Group& group = timeline_data_.groups[group_index];
    int next_group_start_level =
        GetNextGroupStartLevel(timeline_data_, group_index);

    const bool expandable =
        IsGroupExpandable(group_index, timeline_data_, next_group_start_level);
    const bool is_collapsed = expandable && !group.expanded;

    if (is_collapsed) {
      continue;
    }

    const int total_levels = timeline_data_.total_levels();
    for (int level = group.start_level; level < next_group_start_level;
         ++level) {
      if (level >= total_levels || level >= visible_level_offsets_.size()) {
        continue;
      }

      Pixel y_center = visible_level_offsets_[level];
      Pixel y_top = y_center - kEventHeight * 0.5f;
      Pixel y_bottom = y_center + kEventHeight * 0.5f;

      if (y_bottom < current_scroll_y ||
          y_top > current_scroll_y + window_height) {
        continue;
      }

      const LevelEventsView events = timeline_data_.LevelEvents(level);
      if (events.empty()) continue;

      const size_t first = FindFirstVisibleEventIndex(
          level, events, time - threshold, /*include_equal=*/true);
      const size_t total_events = timeline_data_.total_events();

      for (size_t k = first; k < events.size(); ++k) {
        const int event_index = events[k];
        if (event_index < 0 ||
            static_cast<size_t>(event_index) >= total_events) {
          continue;
        }

        const Microseconds start = timeline_data_.EntryStartUs(event_index);
        if (start > time + threshold) {
          break;
        }

        const Microseconds duration =
            ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
        if (start + duration < time - threshold) {
          continue;
        }
        if (duration * px_per_time >= 2.0) {
          ApplySnappingToEdge(time, threshold, {start, start + duration},
                              best_diff, snapped_time, snapped);
        }
      }
    }
  }
}

double Timeline::px_per_time_unit() const {
  return px_per_time_unit(current_timeline_width_);
}

double Timeline::px_per_time_unit(Pixel timeline_width) const {
  const Microseconds view_duration = visible_range_->duration();
  if (view_duration > 0 && timeline_width > 0) {
    return static_cast<double>(timeline_width) / view_duration;
  } else {
    return 0.0;
  }
}

// Calculates the timing and pixel spacing for timeline ticks.
// This function determines a "nice" interval (e.g., 1, 2, 5, 10...) such that
// ticks are neither too crowded nor too sparse on screen.
Timeline::TickInfo Timeline::CalculateTickInfo(
    double px_per_time_unit_val) const {
  const Microseconds view_start = visible_range().start();
  if (!std::isfinite(px_per_time_unit_val) || px_per_time_unit_val <= 0.0) {
    return {/*tick_interval=*/1.0, /*major_tick_dist_px=*/0.0f,
            /*first_tick_time=*/std::isfinite(view_start) ? view_start : 0.0};
  }
  const Microseconds min_time_interval =
      kMinTickDistancePx / px_per_time_unit_val;
  Microseconds tick_interval = CalculateNiceInterval(min_time_interval);
  const bool unitless = time_axis_unit_ == TimeAxisUnit::kUnitless;
  if (unitless) {
    // A unitless axis (e.g. scheduled bundle numbers) is discrete, so major
    // ticks are never placed at fractional positions.
    tick_interval = std::max(tick_interval, 1.0);
  }
  if (ImGui::GetCurrentContext() != nullptr && px_per_time_unit_val > 0.0) {
    const Microseconds sample_time =
        std::floor(view_start / tick_interval) * tick_interval + tick_interval;
    const std::string sample_label =
        FormatRulerLabel(sample_time, tick_interval);
    ImGui::PushFont(fonts::label_small);
    const Pixel min_dist =
        std::max(kMinTickDistancePx,
                 ImGui::CalcTextSize(sample_label.c_str()).x +
                     2.0f * kRulerTextPadding);
    ImGui::PopFont();
    if (min_dist > kMinTickDistancePx) {
      tick_interval = CalculateNiceInterval(min_dist / px_per_time_unit_val);
      if (unitless) {
        tick_interval = std::max(tick_interval, 1.0);
      }
    }
  }
  const Pixel major_tick_dist_px = tick_interval * px_per_time_unit_val;

  const Microseconds first_tick_time =
      std::floor(view_start / tick_interval) * tick_interval;

  return {tick_interval, major_tick_dist_px, first_tick_time};
}

// Renders the ruler UI element at the top of the timeline.
// This is drawn as a table row and includes the background, the main horizontal
// line, major/minor tick marks, and time labels.
void Timeline::DrawRulerUI(const TickInfo& info, Pixel timeline_width) {
  const ImVec2 pos = ImGui::GetCursorScreenPos();
  const ImU32 ruler_text_color =
      palette_.GetColor(ColorPalette::Key::kRulerText)
          .value_or(kRulerTextColor);
  const ImU32 ruler_line_color =
      palette_.GetColor(ColorPalette::Key::kRulerLine)
          .value_or(kRulerLineColor);

  ImGui::SetCursorScreenPos(ImVec2(pos.x + effective_label_width_, pos.y));

  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  const double px_per_time_unit_val = px_per_time_unit(timeline_width);
  if (px_per_time_unit_val > 0) {
    // Draw horizontal line
    const Pixel line_y = pos.y + kRulerHeight;
    draw_list->AddLine(ImVec2(pos.x + effective_label_width_, line_y),
                       ImVec2(pos.x + effective_label_width_ + timeline_width +
                                  kTimelinePaddingRight,
                              line_y),
                       ruler_line_color);

    const Microseconds tick_interval = info.tick_interval;
    const Pixel major_tick_dist_px = info.major_tick_dist_px;
    const Microseconds first_tick_time = info.first_tick_time;

    const Pixel minor_tick_dist_px =
        major_tick_dist_px / static_cast<float>(kMinorTickDivisions);
    // On a unitless (discrete) axis, only draw minor ticks when they fall on
    // whole-number positions.
    const Microseconds minor_tick_interval =
        tick_interval / kMinorTickDivisions;
    const bool draw_minor_ticks =
        time_axis_unit_ != TimeAxisUnit::kUnitless ||
        (minor_tick_interval >= 1.0 &&
         std::floor(minor_tick_interval) == minor_tick_interval);

    const Pixel first_tick_x = TimeToScreenX(
        first_tick_time, pos.x + effective_label_width_, px_per_time_unit_val);

    for (int tick_idx = 0;; ++tick_idx) {
      Microseconds t = first_tick_time + tick_idx * tick_interval;
      if (std::isfinite(tick_interval) && tick_interval > 0.0) {
        t = std::round(t / tick_interval) * tick_interval;
      }
      const Pixel x = first_tick_x + tick_idx * major_tick_dist_px;
      if (x > pos.x + effective_label_width_ + timeline_width +
                  kRulerScreenBuffer) {
        break;
      }

      if (x >= pos.x + effective_label_width_ - kRulerScreenBuffer) {
        // Draw major tick marks on the ruler.
        draw_list->AddLine(ImVec2(x, pos.y), ImVec2(x, line_y),
                           ruler_line_color);

        const std::string time_label_text = FormatRulerLabel(t, tick_interval);
        ImGui::PushFont(fonts::label_small);
        draw_list->AddText(ImVec2(x + kRulerTextPadding, pos.y),
                           ruler_text_color, time_label_text.c_str());
        ImGui::PopFont();
      }

      if (!draw_minor_ticks) continue;

      // Draw minor ticks for the current interval.
      for (int i = 1; i < kMinorTickDivisions; ++i) {
        const Pixel minor_x = x + i * minor_tick_dist_px;
        if (minor_x > pos.x + effective_label_width_ + timeline_width +
                          kRulerScreenBuffer) {
          break;
        }
        if (minor_x >= pos.x + effective_label_width_ - kRulerScreenBuffer) {
          draw_list->AddLine(ImVec2(minor_x, line_y - kRulerMinorTickHeight),
                             ImVec2(minor_x, line_y), ruler_line_color);
        }
      }
    }
  }
}

std::string Timeline::FormatRulerLabel(Microseconds time,
                                       Microseconds tick_interval) const {
  switch (time_axis_unit_) {
    case TimeAxisUnit::kUnitless:
      // Show the absolute position as a plain integer (e.g. a bundle number),
      // without any time unit.
      return absl::StrCat(std::llround(time));
    case TimeAxisUnit::kTime:
      break;
  }
  return FormatRulerTime(time, tick_interval);
}

// Draws vertical grid lines that extend from the ruler down across all tracks.
// These lines are typically drawn behind the tracks in the background layer
// to provide a visual time reference without obscuring track content.
void Timeline::DrawVerticalGridLines(const TickInfo& info, Pixel timeline_width,
                                     Pixel viewport_bottom) {
  const ImVec2 pos = ImGui::GetCursorScreenPos();
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  const double px_per_time_unit_val = px_per_time_unit(timeline_width);
  if (px_per_time_unit_val <= 0) return;

  const Pixel timeline_x_start = pos.x + effective_label_width_;
  const Pixel line_y_top = pos.y;

  const Microseconds tick_interval = info.tick_interval;
  const Pixel major_tick_dist_px = info.major_tick_dist_px;
  const Microseconds first_tick_time = info.first_tick_time;

  Microseconds t = first_tick_time;
  Pixel x = TimeToScreenX(t, timeline_x_start, px_per_time_unit_val);

  for (;; t += tick_interval, x += major_tick_dist_px) {
    if (x > timeline_x_start + timeline_width + kRulerScreenBuffer) {
      break;
    }

    if (x >= timeline_x_start - kRulerScreenBuffer) {
      // Draw vertical line across the tracks.
      draw_list->AddLine(ImVec2(x, line_y_top), ImVec2(x, viewport_bottom),
                         palette_.GetColor(ColorPalette::Key::kMidtone)
                             .value_or(kTraceVerticalLineColor));
    }
  }
}

void Timeline::DrawEventName(absl::string_view event_name,
                             const EventRect& event_rect,
                             ImDrawList* absl_nonnull draw_list,
                             ImU32 text_color) const {
  // Cull text if the event overlaps with the ruler.
  if (event_rect.top < ruler_screen_y_ + kRulerHeight) {
    return;
  }

  const Pixel available_width = event_rect.right - event_rect.left;

  if (available_width >= kMinTextWidth) {
    const std::string text_display =
        GetTextForDisplay(event_name, available_width);

    if (!text_display.empty()) {
      const ImVec2 text_pos = CalculateEventTextRect(text_display, event_rect);

      // Push a clipping rectangle to ensure the text is only drawn within the
      // bounds of the event_rect. This prevents text from overflowing visually.
      draw_list->PushClipRect(ImVec2(event_rect.left, event_rect.top),
                              ImVec2(event_rect.right, event_rect.bottom),
                              /*intersect_with_current_clip_rect=*/true);
      draw_list->AddText(text_pos, text_color, text_display.c_str());
      draw_list->PopClipRect();
    }
  }
}

void Timeline::DrawEventTextOnly(int event_index, const EventRect& rect,
                                 ImDrawList* absl_nonnull draw_list,
                                 const Group* group) const {
  if (rect.right <= rect.left || event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.total_events()) {
    return;
  }
  const ImU32 event_color = GetEventColor(group, event_index);
  const ImU32 on_surface_color =
      palette_.GetColor(ColorPalette::Key::kOnSurface)
          .value_or(kOnSurfaceColor);
  const ImU32 inverse_on_surface_color =
      palette_.GetColor(ColorPalette::Key::kInverseOnSurface)
          .value_or(kInverseOnSurfaceColor);
  const ImU32 text_color = GetTextColorForContrast(
      event_color, on_surface_color, inverse_on_surface_color);
  DrawEventName(GetEventName(group, event_index), rect, draw_list, text_color);
}

void Timeline::DrawEvent(int group_index, int event_index,
                         const EventRect& rect,
                         ImDrawList* absl_nonnull draw_list) {
  // Only draw the rectangle if it has a positive width after clipping.
  // TODO: b/453676716 - Add ImGUI test for this function, including condition
  // rect.right > rect.left.
  if (rect.right > rect.left) {
    const Group* const grp =
        (group_index >= 0 &&
         static_cast<size_t>(group_index) < timeline_data_.groups.size())
            ? &timeline_data_.groups[group_index]
            : nullptr;
    const absl::string_view event_name = GetEventName(grp, event_index);
    const Microseconds event_duration =
        timeline_data_.EntryTotalUs(event_index);

    const bool is_instant = event_duration <= 1e-06;
    bool is_hovered = false;
    // As the shapes for instant events are triangles, we need to check for
    // hover in a different way than regular events.
    if (!IsOverlayCloseButtonCapturingInput()) {
      if (is_instant) {
        // Even if the instant event is triangular, to solve the "fat finger"
        // problem, we still want to check for hover in a rectangle around the
        // triangle.
        is_hovered = ImGui::IsMouseHoveringRect(
            ImVec2(rect.left - kInstantEventChevronHalfWidth, rect.top),
            ImVec2(rect.left + kInstantEventChevronHalfWidth,
                   rect.top + kInstantEventChevronHeight));
      } else {
        is_hovered = ImGui::IsMouseHoveringRect(
            ImVec2(rect.left, rect.top),
            ImVec2(rect.right + kEventPaddingRight,
                   rect.bottom + kEventPaddingBottom));
      }
    }

    const Pixel corner_rounding =
        is_hovered ? kHoverCornerRounding : kCornerRounding;

    ImU32 event_color = GetEventColor(grp, event_index);

    bool matches_search = false;
    if (!search_query_lower_.empty()) {
      matches_search = matching_event_indices_.contains(event_index);
      if (!matches_search) {
        // Gray out non-matching events with muted grayscale and lower opacity
        const uint32_t r = (event_color >> IM_COL32_R_SHIFT) & 0xFF;
        const uint32_t g = (event_color >> IM_COL32_G_SHIFT) & 0xFF;
        const uint32_t b = (event_color >> IM_COL32_B_SHIFT) & 0xFF;
        const uint32_t luminance = (r * 299 + g * 587 + b * 114) / 1000;
        event_color = IM_COL32(luminance, luminance, luminance, 102);
      }
    }

    ImVec2 top, left_bottom, right_bottom;
    if (is_instant) {
      const Pixel centerX = rect.left;
      const Pixel chevron_half_width = is_hovered
                                           ? kInstantEventHoverChevronHalfWidth
                                           : kInstantEventChevronHalfWidth;
      const Pixel chevron_height = is_hovered ? kInstantEventHoverChevronHeight
                                              : kInstantEventChevronHeight;

      top = ImVec2(centerX, rect.top);
      left_bottom =
          ImVec2(centerX - chevron_half_width, rect.top + chevron_height);
      right_bottom =
          ImVec2(centerX + chevron_half_width, rect.top + chevron_height);

      // Add transparency (0.6 opacity) to the event color of instant events
      // to help distinguish overlapping ones. Use full opacity when hovered.
      const ImU32 transparent_color =
          (event_color & ~IM_COL32_A_MASK) |
          (static_cast<ImU32>(0.6f * 255.0f) << IM_COL32_A_SHIFT);
      const ImU32 color =
          (is_hovered || matches_search) ? event_color : transparent_color;

      draw_list->AddTriangleFilled(top, left_bottom, right_bottom, color);
    } else {
      draw_list->AddRectFilled(ImVec2(rect.left, rect.top),
                               ImVec2(rect.right, rect.bottom), event_color,
                               corner_rounding, kImDrawFlags);
    }
    if (is_hovered) {
      hovered_event_index_ = event_index;
      // Draw a semi-transparent overlay when the event is hovered.
      if (is_instant) {
        draw_list->AddTriangleFilled(top, left_bottom, right_bottom,
                                     kHoverMaskColor);
        draw_list->AddTriangle(top, left_bottom, right_bottom, event_color,
                               2.0f);
      } else {
        draw_list->AddRectFilled(
            ImVec2(rect.left, rect.top), ImVec2(rect.right, rect.bottom),
            kHoverMaskColor, corner_rounding, kImDrawFlags);
      }

      if (event_tooltip_enabled_) {
        ImGui::SetTooltip(
            "%.*s (%s)", static_cast<int>(event_name.size()), event_name.data(),
            FormatDuration(event_duration, time_axis_unit_).c_str());
      }

      // ImGui uses 0 to represent the left mouse button, as defined in the
      // ImGuiMouseButton enum. We check if the left mouse button was clicked.
      if (ImGui::IsMouseReleased(0)) {
        bool is_click = true;
        if (selection_start_pos_) {
          const float dx = ImGui::GetIO().MousePos.x - selection_start_pos_->x;
          const float dy = ImGui::GetIO().MousePos.y - selection_start_pos_->y;
          const float distance_squared = dx * dx + dy * dy;
          if (distance_squared > kClickDistanceThresholdSquared) {
            is_click = false;
          }
        }
        if (is_click) {
          event_clicked_this_frame_ = true;

          // If shift is held down, select/deselect the time range of the event.
          if (ImGui::GetIO().KeyShift) {
            const Microseconds start = timeline_data_.EntryStartUs(event_index);
            const Microseconds end = start + event_duration;
            TimeRange selected_time_range(start, end);
            auto it = absl::c_find(selected_time_ranges_, selected_time_range);
            // Click on the event to select, and click on the same event to
            // de-select.
            if (it != selected_time_ranges_.end()) {
              selected_time_ranges_.erase(it);
            } else {
              selected_time_ranges_.push_back(selected_time_range);
            }
          }

          const bool had_multi_selection = !selected_event_indices_.empty() ||
                                           !selected_counter_points_.empty();
          selected_event_indices_.clear();
          selected_counter_points_.clear();

          if (selected_event_index_ != event_index || had_multi_selection) {
            selected_group_index_ = group_index;
            SetSelectedEventIndex(event_index);
            // Deselect any selected counter event.
            selected_counter_index_ = -1;
            selected_counter_bundle_ = -1;

            EmitEventSelected(event_index);
          }
        }  // close if (is_click)
      }  // close if (IsMouseReleased)
    }

    if (selected_event_index_ == event_index) {
      if (is_instant) {
        const Pixel centerX = rect.left;
        const Pixel chevron_half_width =
            is_hovered ? kInstantEventHoverChevronHalfWidth
                       : kInstantEventChevronHalfWidth;
        const Pixel chevron_height = is_hovered
                                         ? kInstantEventHoverChevronHeight
                                         : kInstantEventChevronHeight;

        ImVec2 top(centerX, rect.top);
        ImVec2 left_bottom(centerX - chevron_half_width,
                           rect.top + chevron_height);
        ImVec2 right_bottom(centerX + chevron_half_width,
                            rect.top + chevron_height);

        draw_list->AddTriangle(top, left_bottom, right_bottom,
                               kSelectedBorderColor, kSelectedBorderThickness);
      } else {
        // Draw a border around the selected event.
        draw_list->AddRect(ImVec2(rect.left, rect.top),
                           ImVec2(rect.right, rect.bottom),
                           kSelectedBorderColor, corner_rounding, kImDrawFlags,
                           kSelectedBorderThickness);
      }
    }

    const ImU32 on_surface_color =
        palette_.GetColor(ColorPalette::Key::kOnSurface)
            .value_or(kOnSurfaceColor);
    const ImU32 inverse_on_surface_color =
        palette_.GetColor(ColorPalette::Key::kInverseOnSurface)
            .value_or(kInverseOnSurfaceColor);
    const ImU32 text_color = GetTextColorForContrast(
        event_color, on_surface_color, inverse_on_surface_color);
    DrawEventName(event_name, rect, draw_list, text_color);
  }
}

void Timeline::DrawEventsForLevel(int group_index,
                                  absl::Span<const int> event_indices,
                                  double px_per_time_unit, int level_in_group,
                                  const ImVec2& pos, const ImVec2& max,
                                  Pixel event_height, Pixel padding_bottom) {
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  if (!draw_list) {
    return;
  }

  int candidate_level = -1;
  if (group_index >= 0 &&
      static_cast<size_t>(group_index) < timeline_data_.groups.size()) {
    const int candidate =
        timeline_data_.groups[group_index].start_level + level_in_group;
    if (candidate >= 0 && candidate < timeline_data_.total_levels()) {
      candidate_level = candidate;
    }
  }
  const bool is_contiguous =
      event_indices.empty() && timeline_data_.HasContiguousLevelOrder() &&
      candidate_level >= 0 &&
      candidate_level <
          static_cast<int>(timeline_data_.level_offsets.size()) - 1;
  int global_level = -1;
  if (is_contiguous) {
    global_level = candidate_level;
  } else if (candidate_level >= 0 &&
             ((event_indices.empty() &&
               timeline_data_.level_events(candidate_level).empty()) ||
              (timeline_data_.level_events(candidate_level).data() ==
                   event_indices.data() &&
               timeline_data_.level_events(candidate_level).size() ==
                   event_indices.size()))) {
    global_level = candidate_level;
  }
  if (global_level < 0 && !event_indices.empty()) {
    const int sample_idx = event_indices.front();
    if (sample_idx >= 0) {
      global_level =
          timeline_data_.GetEntryLevelSafe(static_cast<size_t>(sample_idx));
    }
  }
  const Group* const grp =
      (group_index >= 0 &&
       static_cast<size_t>(group_index) < timeline_data_.groups.size())
          ? &timeline_data_.groups[group_index]
          : timeline_data_.FindGroupForLevel(global_level);

  const LevelEventsView events = is_contiguous
                                     ? timeline_data_.LevelEvents(global_level)
                                     : LevelEventsView(event_indices);

  const size_t total_events = timeline_data_.total_events();
  const Microseconds visible_start_time = PixelToTime(0, px_per_time_unit);
  const Microseconds visible_end_time = PixelToTime(max.x, px_per_time_unit);

  const size_t first_idx = FindFirstVisibleEventIndex(
      global_level, events, visible_start_time, /*include_equal=*/true);
  const size_t last_idx =
      first_idx + events.Subrange(first_idx).PartitionPoint([&](int idx) {
        return !(idx >= 0 && static_cast<size_t>(idx) < total_events &&
                 visible_end_time < timeline_data_.EntryStartUs(idx));
      });

  const size_t visible_count = last_idx - first_idx;
  if (search_query_lower_.empty() && px_per_time_unit > 0.0) {
    if (global_level >= 0 &&
        static_cast<size_t>(global_level) < level_mip_pyramids_.size() &&
        level_mip_pyramids_[global_level].has_pyramid &&
        (level_mip_pyramids_[global_level].raw_events_compacted ||
         visible_count > kMinVisibleEventsForMipDraw)) {
      const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
      const Microseconds us_per_px = 1.0 / px_per_time_unit;
      int selected_mip = pyramid.SelectMipLevel(kMaxMipBinWidthPx * us_per_px);
      if (selected_mip < 0 && pyramid.raw_events_compacted) {
        for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
          if (!pyramid.levels[m].tiles.empty()) {
            selected_mip = m;
            break;
          }
        }
      }
      if (selected_mip >= 0) {
        const auto& tiles = pyramid.levels[selected_mip].tiles;
        auto tile_first = FindFirstVisibleTileIterator(
            pyramid.levels[selected_mip], visible_start_time,
            /*include_equal=*/true);
        auto tile_last =
            std::upper_bound(tile_first, tiles.end(), visible_end_time,
                             [](Microseconds time, const LevelMipTile& tile) {
                               return time < tile.min_start;
                             });
        const size_t visible_tiles =
            static_cast<size_t>(std::distance(tile_first, tile_last));
        bool use_mip = pyramid.raw_events_compacted;
        if (!use_mip) {
          size_t actual_visible_tiles = visible_tiles;
          size_t actual_visible_events = visible_count;
          if (!pyramid.raw_prefix_max_ends.empty()) {
            // Rewinding on non-monotonic tracks can include off-screen rects;
            // count actually overlapping tiles and events so sparse views stay
            // in raw draw mode.
            actual_visible_tiles = 0;
            for (auto it = tile_first; it != tile_last; ++it) {
              if (it->max_end >= visible_start_time) {
                ++actual_visible_tiles;
              }
            }
            const size_t needed_events = std::max(kMinVisibleEventsForMipDraw,
                                                  actual_visible_tiles * 2) +
                                         1;
            actual_visible_events = 0;
            for (size_t k = last_idx; k > first_idx;) {
              --k;
              const int idx = events[k];
              if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
                continue;
              }
              const Microseconds end =
                  timeline_data_.EntryStartUs(idx) +
                  ClampNonNegativeDuration(timeline_data_.EntryTotalUs(idx));
              if (end >= visible_start_time &&
                  ++actual_visible_events >= needed_events) {
                break;
              }
            }
          }
          use_mip = actual_visible_events > kMinVisibleEventsForMipDraw &&
                    actual_visible_tiles * 2 < actual_visible_events;
        }
        if (use_mip) {
          const Pixel y_top =
              pos.y + level_in_group * (event_height + padding_bottom);
          const Pixel y_bottom = y_top + event_height;
          const ImVec2 mouse_pos = ImGui::GetMousePos();
          const bool row_hovered_y = !IsOverlayCloseButtonCapturingInput() &&
                                     mouse_pos.y >= y_top &&
                                     mouse_pos.y < y_bottom + padding_bottom;

          if (visible_tiles > 0 && HasGpuFlameInstanceBuffer()) {
            const uint32_t first_inst =
                pyramid.levels[selected_mip].gpu_instance_offset +
                static_cast<uint32_t>(std::distance(tiles.begin(), tile_first));
            AddGpuFlameBatch(
                draw_list,
                GpuFlameBatch{
                    .first_instance = first_inst,
                    .instance_count = static_cast<uint32_t>(visible_tiles),
                    .visible_start_us = visible_start_time,
                    .px_per_us = static_cast<float>(px_per_time_unit),
                    .screen_x_offset = pos.x,
                    .timeline_width = max.x,
                    .y_top = y_top,
                    .y_bottom = y_bottom,
                    .min_width_px = kEventMinimumDrawWidth,
                    .padding_right_px = 0.0f,
                    .alpha_multiplier = 1.0f,
                });
            int hovered_dom_idx = -1;
            Pixel hovered_tile_left = 0.0f;
            Pixel hovered_tile_right = 0.0f;
            for (auto it = tile_first; it != tile_last; ++it) {
              if (it->max_end < visible_start_time) {
                continue;
              }
              const int dom_idx = it->dominant_event_index;
              if (dom_idx < 0 || static_cast<size_t>(dom_idx) >= total_events) {
                continue;
              }
              if (row_hovered_y) {
                Pixel left =
                    TimeToScreenX(it->min_start, pos.x, px_per_time_unit);
                Pixel right =
                    TimeToScreenX(it->max_end, pos.x, px_per_time_unit);
                if (right < left) std::swap(left, right);
                right = std::max(right, left + kEventMinimumDrawWidth);
                left = std::max(left, pos.x);
                right = std::min(right, pos.x + max.x);
                if (right > left && mouse_pos.x >= left &&
                    mouse_pos.x <= right) {
                  hovered_dom_idx = dom_idx;
                  hovered_tile_left = left;
                  hovered_tile_right = right;
                }
              }
              const Microseconds dom_start =
                  timeline_data_.EntryStartUs(dom_idx);
              const Microseconds dom_dur = timeline_data_.EntryTotalUs(dom_idx);
              const Microseconds dom_end = dom_start + dom_dur;
              if (dom_idx != selected_event_index_ &&
                  (dom_end - dom_start) * px_per_time_unit >= kMinTextWidth &&
                  hovered_dom_idx != dom_idx) {
                const EventRect rect = CalculateEventRect(
                    dom_start, dom_end, pos.x, pos.y, px_per_time_unit,
                    level_in_group, max.x, event_height, padding_bottom);
                DrawEventTextOnly(dom_idx, rect, draw_list, grp);
              }
            }
            if (selected_event_index_ >= 0 &&
                static_cast<size_t>(selected_event_index_) < total_events &&
                timeline_data_.GetEntryLevelSafe(selected_event_index_) ==
                    global_level) {
              const Microseconds sel_start =
                  timeline_data_.EntryStartUs(selected_event_index_);
              const Microseconds sel_end =
                  sel_start +
                  timeline_data_.EntryTotalUs(selected_event_index_);
              if (sel_end >= visible_start_time &&
                  sel_start <= visible_end_time) {
                EventRect sel_rect = CalculateEventRect(
                    sel_start, sel_end, pos.x, pos.y, px_per_time_unit,
                    level_in_group, max.x, event_height, padding_bottom);
                if (selected_event_index_ == hovered_dom_idx) {
                  sel_rect.left = std::min(sel_rect.left, hovered_tile_left);
                  sel_rect.right = std::max(sel_rect.right, hovered_tile_right);
                }
                DrawEvent(group_index, selected_event_index_, sel_rect,
                          draw_list);
              }
            }
            if (hovered_dom_idx >= 0 &&
                hovered_dom_idx != selected_event_index_) {
              const Microseconds s =
                  timeline_data_.EntryStartUs(hovered_dom_idx);
              const Microseconds e =
                  s + timeline_data_.EntryTotalUs(hovered_dom_idx);
              EventRect rect = CalculateEventRect(
                  s, e, pos.x, pos.y, px_per_time_unit, level_in_group, max.x,
                  event_height, padding_bottom);
              rect.left = std::min(rect.left, hovered_tile_left);
              rect.right = std::max(rect.right, hovered_tile_right);
              DrawEvent(group_index, hovered_dom_idx, rect, draw_list);
            }
            return;
          }

          Pixel last_mip_right = -std::numeric_limits<Pixel>::infinity();
          int hovered_dom_idx = -1;
          Pixel hovered_tile_left = 0.0f;
          Pixel hovered_tile_right = 0.0f;
          for (auto it = tile_first; it != tile_last; ++it) {
            if (it->max_end < visible_start_time) {
              continue;
            }
            const int dom_idx = it->dominant_event_index;
            if (dom_idx >= 0 && static_cast<size_t>(dom_idx) < total_events) {
              const Microseconds dom_start =
                  timeline_data_.EntryStartUs(dom_idx);
              const Microseconds dom_dur = timeline_data_.EntryTotalUs(dom_idx);
              const Microseconds dom_end = dom_start + dom_dur;

              if (dom_idx != selected_event_index_ &&
                  (it->count == 1 ||
                   (dom_end - dom_start) * px_per_time_unit >= kMinTextWidth)) {
                const EventRect rect = CalculateEventRect(
                    dom_start, dom_end, pos.x, pos.y, px_per_time_unit,
                    level_in_group, max.x, event_height, padding_bottom);
                if (rect.right > rect.left) {
                  last_mip_right = std::max(last_mip_right, rect.right);
                }
                DrawEvent(group_index, dom_idx, rect, draw_list);
                continue;
              }
            } else if (it->blended_color == 0) {
              continue;
            }

            Pixel left = TimeToScreenX(it->min_start, pos.x, px_per_time_unit);
            Pixel right = TimeToScreenX(it->max_end, pos.x, px_per_time_unit);
            if (right < left) std::swap(left, right);
            right = std::max(right, left + kEventMinimumDrawWidth);
            if (left < last_mip_right && right <= last_mip_right + 0.5f) {
              continue;
            }
            left = std::max(left, pos.x);
            right = std::min(right, pos.x + max.x);
            if (right <= left) continue;

            if (dom_idx >= 0 && row_hovered_y && mouse_pos.x >= left &&
                mouse_pos.x <= right) {
              hovered_dom_idx = dom_idx;
              hovered_tile_left = left;
              hovered_tile_right = right;
            }

            last_mip_right = std::max(last_mip_right, right);
            const ImU32 color =
                (it->blended_color != 0)
                    ? it->blended_color
                    : (dom_idx >= 0 ? GetEventColor(grp, dom_idx) : 0u);
            draw_list->AddRectFilled(ImVec2(left, y_top),
                                     ImVec2(right, y_bottom), color,
                                     kCornerRounding, kImDrawFlags);
          }

          if (selected_event_index_ >= 0 &&
              static_cast<size_t>(selected_event_index_) < total_events &&
              timeline_data_.GetEntryLevelSafe(selected_event_index_) ==
                  global_level) {
            const Microseconds sel_start =
                timeline_data_.EntryStartUs(selected_event_index_);
            const Microseconds sel_end =
                sel_start + timeline_data_.EntryTotalUs(selected_event_index_);
            if (sel_end >= visible_start_time &&
                sel_start <= visible_end_time) {
              EventRect sel_rect = CalculateEventRect(
                  sel_start, sel_end, pos.x, pos.y, px_per_time_unit,
                  level_in_group, max.x, event_height, padding_bottom);
              if (selected_event_index_ == hovered_dom_idx) {
                sel_rect.left = std::min(sel_rect.left, hovered_tile_left);
                sel_rect.right = std::max(sel_rect.right, hovered_tile_right);
              }
              DrawEvent(group_index, selected_event_index_, sel_rect,
                        draw_list);
            }
          }

          if (hovered_dom_idx >= 0 &&
              hovered_dom_idx != selected_event_index_) {
            const Microseconds s = timeline_data_.EntryStartUs(hovered_dom_idx);
            const Microseconds e =
                s + timeline_data_.EntryTotalUs(hovered_dom_idx);
            EventRect rect = CalculateEventRect(
                s, e, pos.x, pos.y, px_per_time_unit, level_in_group, max.x,
                event_height, padding_bottom);
            rect.left = std::min(rect.left, hovered_tile_left);
            rect.right = std::max(rect.right, hovered_tile_right);
            DrawEvent(group_index, hovered_dom_idx, rect, draw_list);
          }
          return;
        }
      }
    }
  }

  if (search_query_lower_.empty() && visible_count > 0 &&
      px_per_time_unit > 0.0 && !events.empty() &&
      HasGpuFlameInstanceBuffer()) {
    if (global_level >= 0 &&
        static_cast<size_t>(global_level) < level_mip_pyramids_.size()) {
      const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
      const absl::Span<const int> full_lvl_events =
          timeline_data_.level_events(global_level);
      const bool matches_full_level =
          is_contiguous || (event_indices.data() == full_lvl_events.data() &&
                            event_indices.size() == full_lvl_events.size());
      if (pyramid.raw_gpu_instance_offset != UINT32_MAX && matches_full_level) {
        const Pixel y_top =
            pos.y + level_in_group * (event_height + padding_bottom);
        const Pixel y_bottom = y_top + event_height;
        const uint32_t first_inst =
            pyramid.raw_gpu_instance_offset + static_cast<uint32_t>(first_idx);
        AddGpuFlameBatch(
            draw_list,
            GpuFlameBatch{
                .first_instance = first_inst,
                .instance_count = static_cast<uint32_t>(visible_count),
                .visible_start_us = visible_start_time,
                .px_per_us = static_cast<float>(px_per_time_unit),
                .screen_x_offset = pos.x,
                .timeline_width = max.x,
                .y_top = y_top,
                .y_bottom = y_bottom,
                .min_width_px = kEventMinimumDrawWidth,
                .padding_right_px = kEventPaddingRight,
                .alpha_multiplier = 1.0f,
            });
        const ImVec2 mouse_pos = ImGui::GetMousePos();
        const bool row_hovered_y = !IsOverlayCloseButtonCapturingInput() &&
                                   mouse_pos.y >= y_top &&
                                   mouse_pos.y <= y_bottom;
        int hovered_idx = -1;
        for (size_t k = first_idx; k < last_idx; ++k) {
          const int event_index = events[k];
          if (event_index < 0 ||
              static_cast<size_t>(event_index) >= total_events) {
            continue;
          }
          const Microseconds start = timeline_data_.EntryStartUs(event_index);
          const Microseconds dur = ClampNonNegativeDuration(
              timeline_data_.EntryTotalUs(event_index));
          const Microseconds end = start + dur;
          if (end < visible_start_time) {
            continue;
          }
          const bool is_instant = dur <= 1e-06;
          if (is_instant || event_index == selected_event_index_) {
            const EventRect rect = CalculateEventRect(
                start, end, pos.x, pos.y, px_per_time_unit, level_in_group,
                max.x, event_height, padding_bottom);
            DrawEvent(group_index, event_index, rect, draw_list);
            continue;
          }
          if (row_hovered_y) {
            Pixel left = TimeToScreenX(start, pos.x, px_per_time_unit);
            Pixel right = TimeToScreenX(end, pos.x, px_per_time_unit);
            if (right < left) std::swap(left, right);
            right = std::max(right, left + kEventMinimumDrawWidth);
            if (mouse_pos.x >= left && mouse_pos.x <= right) {
              hovered_idx = event_index;
            }
          }
          if (dur * px_per_time_unit >= kMinTextWidth &&
              hovered_idx != event_index) {
            const EventRect rect = CalculateEventRect(
                start, end, pos.x, pos.y, px_per_time_unit, level_in_group,
                max.x, event_height, padding_bottom);
            DrawEventTextOnly(event_index, rect, draw_list, grp);
          }
        }
        if (hovered_idx >= 0 && hovered_idx != selected_event_index_) {
          const Microseconds s = timeline_data_.EntryStartUs(hovered_idx);
          const Microseconds e =
              s + ClampNonNegativeDuration(
                      timeline_data_.EntryTotalUs(hovered_idx));
          const EventRect rect = CalculateEventRect(
              s, e, pos.x, pos.y, px_per_time_unit, level_in_group, max.x,
              event_height, padding_bottom);
          DrawEvent(group_index, hovered_idx, rect, draw_list);
        }
        return;
      }
    }
  }

  Pixel last_drawn_right = -std::numeric_limits<Pixel>::infinity();
  for (size_t k = first_idx; k < last_idx; ++k) {
    const int event_index = events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      // Should not happen if data is well-formed, but good to be safe.
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const Microseconds end = start + dur;
    if (end < visible_start_time) {
      continue;
    }

    const bool is_instant = dur <= 1e-06;
    const bool is_selected = (selected_event_index_ == event_index);
    const bool matches_search = !search_query_lower_.empty() &&
                                matching_event_indices_.contains(event_index);

    if (!is_instant && !is_selected && !matches_search) {
      const Pixel raw_left = TimeToScreenX(start, pos.x, px_per_time_unit);
      const Pixel raw_right = TimeToScreenX(end, pos.x, px_per_time_unit);
      if (raw_left < last_drawn_right && raw_right <= last_drawn_right + 0.5f) {
        continue;
      }
    }

    const EventRect rect =
        CalculateEventRect(start, end, pos.x, pos.y, px_per_time_unit,
                           level_in_group, max.x, event_height, padding_bottom);

    if (!is_instant && rect.right > rect.left) {
      last_drawn_right = std::max(last_drawn_right, rect.right);
    }

    DrawEvent(group_index, event_index, rect, draw_list);
  }
}

void Timeline::DrawCounterTooltip(int group_index, const CounterData& data,
                                  double px_per_time_unit_val,
                                  const ImVec2& pos, Pixel height,
                                  float y_ratio, ImDrawList* draw_list) {
  const ImVec2 mouse_pos = ImGui::GetMousePos();
  const double mouse_time =
      PixelToTime(mouse_pos.x - pos.x, px_per_time_unit_val);

  // Find the interval [t_i, t_{i+1}) containing mouse_time for sample-and-hold
  // (step) interpolation.
  // We use upper_bound to find the first timestamp strictly greater than
  // mouse_time. This ensures that std::prev(it) always points to t_i (the
  // start of the interval), even if mouse_time exactly equals t_i.
  // Using lower_bound would be incorrect for exact matches, as it would return
  // t_i, causing std::prev(it) to point to t_{i-1}.
  auto it = std::upper_bound(data.timestamps.begin(), data.timestamps.end(),
                             mouse_time);

  // Ensure we are not before the first timestamp.
  if (it != data.timestamps.begin()) {
    size_t index = std::distance(data.timestamps.begin(), std::prev(it));
    double val = data.values[index];

    const Pixel y_base = pos.y + height;
    const CounterTrackColors* const colors = GetCounterTrackColors(group_index);

    if (index + 1 < data.timestamps.size()) {
      const double t1 = data.timestamps[index];
      const double t2 = data.timestamps[index + 1];
      const double v1 = data.values[index];

      // Sample-and-hold interpolation to match the bars drawn in
      // DrawCounterTrack.
      val = v1;

      // Highlight the entire bar under hover.
      const Pixel x1 = TimeToScreenX(t1, pos.x, px_per_time_unit_val);
      const Pixel x2 = TimeToScreenX(t2, pos.x, px_per_time_unit_val);
      const Pixel y =
          ComputeCounterValueY(v1, data.min_value, pos.y, height, y_ratio);
      if (colors != nullptr) {
        // Tint the bar with its own color and frame it with the outline, so
        // the highlight reads on every palette. The top matches the bar drawn
        // by CounterBarPainter.
        const Pixel bar_top = SnapCounterBarTop(y, y_base);
        draw_list->AddRectFilled(
            ImVec2(x1, bar_top), ImVec2(x2, y_base),
            WithOpacity(colors->stroke, kCounterHoverFillOpacity));
        draw_list->AddRect(ImVec2(x1, bar_top), ImVec2(x2, y_base),
                           colors->stroke, 0.0f, 0, kCounterStrokeThickness);
      } else {
        draw_list->AddRect(ImVec2(x1, y), ImVec2(x2, y_base),
                           kCounterHoverColor, 0.0f, 0, kCounterHoverThickness);
      }
    }

    const Pixel x = mouse_pos.x;
    const Pixel y =
        ComputeCounterValueY(val, data.min_value, pos.y, height, y_ratio);

    // Draw circle
    if (colors != nullptr) {
      draw_list->AddCircleFilled(
          ImVec2(x, y), kPointRadius,
          palette_.GetColor(ColorPalette::Key::kBackground)
              .value_or(kWhiteColor));
      draw_list->AddCircle(ImVec2(x, y), kPointRadius, colors->stroke,
                           /*num_segments=*/0,
                           /*thickness=*/kCounterStrokeThickness);
    } else {
      draw_list->AddCircleFilled(ImVec2(x, y), kPointRadius, kWhiteColor);
      draw_list->AddCircle(ImVec2(x, y), kPointRadius, kBlackColor);
    }

    if (event_tooltip_enabled_) {
      // Draw tooltip for current counter point's value and timestamp
      ImGui::SetTooltip(
          "%s",
          FormatCounterTooltip(time_axis_unit_, mouse_time, val, data.unit)
              .c_str());
    } else if (hovered_event_index_ == -1 && mouse_time >= 0.0) {
      hovered_group_index_ = group_index;
      hovered_bundle_ = static_cast<int64_t>(std::floor(mouse_time));
      hovered_counter_value_ = val;
    }

    // ImGui uses 0 to represent the left mouse button, as defined in the
    // ImGuiMouseButton enum. We check if the left mouse button was clicked.
    if (ImGui::IsMouseReleased(0)) {
      bool is_click = true;
      if (selection_start_pos_) {
        const float dx = ImGui::GetIO().MousePos.x - selection_start_pos_->x;
        const float dy = ImGui::GetIO().MousePos.y - selection_start_pos_->y;
        const float distance_squared = dx * dx + dy * dy;
        if (distance_squared > kClickDistanceThresholdSquared) {
          is_click = false;
        }
      }
      if (is_click) {
        event_clicked_this_frame_ = true;
        const int64_t clicked_bundle =
            static_cast<int64_t>(std::floor(std::max(0.0, mouse_time)));
        const bool had_multi_selection = !selected_event_indices_.empty() ||
                                         !selected_counter_points_.empty();
        selected_event_indices_.clear();
        selected_counter_points_.clear();
        if (selected_group_index_ != group_index ||
            selected_counter_index_ != static_cast<int>(index) ||
            (!event_tooltip_enabled_ &&
             selected_counter_bundle_ != clicked_bundle) ||
            had_multi_selection) {
          selected_group_index_ = group_index;
          selected_counter_index_ = index;
          selected_counter_bundle_ = clicked_bundle;
          // Deselect any selected flame event.
          SetSelectedEventIndex(-1);

          // Emit an event to notify the application that a counter event was
          // selected.
          const std::string& name = timeline_data_.groups[group_index].name;
          EventData event_data;
          // We pass -1 for the event index to indicate that no flame event is
          // selected.
          event_data.try_emplace(kEventSelectedIndex, -1);
          event_data.try_emplace(kEventSelectedName, name);
          if (!event_tooltip_enabled_) {
            PopulateCounterSelectedScheduleDetails(
                group_index, index, static_cast<Microseconds>(clicked_bundle),
                event_data);
          }

          event_callback_(kEventSelected, event_data);
        }
      }
    }
  } else if (!event_tooltip_enabled_ && hovered_event_index_ == -1 &&
             mouse_time >= 0.0) {
    hovered_group_index_ = group_index;
    hovered_bundle_ = static_cast<int64_t>(std::floor(mouse_time));
    hovered_counter_value_ = 0.0;
  }
}

void Timeline::DrawCounterTrack(int group_index, const CounterData& data,
                                double px_per_time_unit_val, const ImVec2& pos,
                                Pixel height) {
  // At least two timestamps are required to draw a line segment.
  if (data.timestamps.size() < 2) return;

  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  if (!draw_list) return;
  const double value_range = data.max_value - data.min_value;

  // This should not happen with valid data where max_value >= min_value.
  if (value_range < 0) {
    LOG(ERROR) << "Invalid counter data: max_value " << data.max_value
               << " is less than min_value " << data.min_value;
    return;
  }

  const Pixel y_base = pos.y + height;
  // Theme-adapted colors of a static kernel schedule counter, or nullptr to
  // draw solid bars in the default counter color.
  const CounterTrackColors* const colors = GetCounterTrackColors(group_index);

  // If all counter values are the same, draw a 1px thin rectangle
  // at the base to avoid division by zero.
  if (value_range == 0) {
    const Pixel y = y_base - 1.0f;
    const Pixel x_start =
        TimeToScreenX(data.timestamps.front(), pos.x, px_per_time_unit_val);
    const Pixel x_end =
        TimeToScreenX(data.timestamps.back(), pos.x, px_per_time_unit_val);
    draw_list->AddRectFilled(
        ImVec2(x_start, y), ImVec2(x_end, y_base),
        colors != nullptr ? colors->stroke : kCounterTrackColor);
    return;
  }

  const float y_ratio = height / value_range;

  CounterBarPainter painter(draw_list, colors, y_base, height);

  // Bars outside of the clip rect are not visible, so they are skipped.
  const Pixel clip_left = draw_list->GetClipRectMin().x;
  const Pixel clip_right = draw_list->GetClipRectMax().x;

  Pixel pending_x1 = 0.0f;
  Pixel pending_x2 = 0.0f;
  Pixel pending_min_y = y_base;
  bool has_pending = false;

  for (size_t i = 0; i < data.timestamps.size() - 1; ++i) {
    Pixel x1 = TimeToScreenX(data.timestamps[i], pos.x, px_per_time_unit_val);
    Pixel x2 =
        TimeToScreenX(data.timestamps[i + 1], pos.x, px_per_time_unit_val);
    if (x2 < clip_left) continue;
    if (x1 > clip_right) break;
    const Pixel y = ComputeCounterValueY(data.values[i], data.min_value, pos.y,
                                         height, y_ratio);

    if (x2 - x1 < 0.5f) {
      if (!has_pending) {
        pending_x1 = x1;
        pending_x2 = std::max(x2, x1 + 1.0f);
        pending_min_y = y;
        has_pending = true;
      } else if (x1 <= pending_x2) {
        pending_x2 = std::max(pending_x2, x2);
        pending_min_y = std::min(pending_min_y, y);
      } else {
        painter.DrawBar(pending_x1, pending_x2, pending_min_y);
        pending_x1 = x1;
        pending_x2 = std::max(x2, x1 + 1.0f);
        pending_min_y = y;
      }
      continue;
    }

    if (has_pending) {
      painter.DrawBar(pending_x1, pending_x2, pending_min_y);
      has_pending = false;
    }

    painter.DrawBar(x1, x2, y);
  }
  if (has_pending) {
    painter.DrawBar(pending_x1, pending_x2, pending_min_y);
  }

  // For the last point, draw a 1px wide bar to show its value.
  if (!data.timestamps.empty()) {
    Pixel x =
        TimeToScreenX(data.timestamps.back(), pos.x, px_per_time_unit_val);
    const Pixel y = ComputeCounterValueY(data.values.back(), data.min_value,
                                         pos.y, height, y_ratio);
    painter.DrawBar(x, x + 1.0f, y);
  }

  // Draw selected points from rectangle selection.
  auto it_pair = std::equal_range(
      selected_counter_points_.begin(), selected_counter_points_.end(),
      std::make_pair(group_index, 0),
      [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
        return a.first < b.first;
      });

  for (auto it = it_pair.first; it != it_pair.second; ++it) {
    size_t p_idx = it->second;
    if (p_idx < data.timestamps.size()) {
      if (selected_group_index_ == group_index &&
          selected_counter_index_ == p_idx) {
        continue;  // Handled by single selection below.
      }
      Microseconds ts = data.timestamps[p_idx];
      double val = data.values[p_idx];
      Pixel x = TimeToScreenX(ts, pos.x, px_per_time_unit_val);
      const Pixel y =
          ComputeCounterValueY(val, data.min_value, pos.y, height, y_ratio);

      draw_list->AddCircleFilled(ImVec2(x, y), kSelectedDataPointRadius,
                                 kBlue60);
      draw_list->AddCircle(ImVec2(x, y), kSelectedDataPointRadius, kWhiteColor,
                           /*num_segments=*/0,
                           /*thickness=*/kSelectedBorderThickness);
    }
  }

  if (selected_group_index_ == group_index && selected_counter_index_ != -1 &&
      selected_counter_index_ < data.timestamps.size()) {
    Microseconds ts = data.timestamps[selected_counter_index_];
    if (!event_tooltip_enabled_ && selected_counter_bundle_ >= 0) {
      const Microseconds next_ts =
          (static_cast<size_t>(selected_counter_index_ + 1) <
           data.timestamps.size())
              ? data.timestamps[selected_counter_index_ + 1]
              : GetScheduleEndBundle();
      const Microseconds bundle_ts =
          static_cast<Microseconds>(selected_counter_bundle_);
      if (bundle_ts >= ts && bundle_ts < next_ts) {
        ts = bundle_ts;
      }
    }
    double val = data.values[selected_counter_index_];
    Pixel x = TimeToScreenX(ts, pos.x, px_per_time_unit_val);
    const Pixel y =
        ComputeCounterValueY(val, data.min_value, pos.y, height, y_ratio);

    draw_list->AddCircleFilled(ImVec2(x, y), kPointRadius, kWhiteColor);
    draw_list->AddCircle(ImVec2(x, y), kPointRadius, kSelectedBorderColor,
                         /*num_segments=*/0,
                         /*thickness=*/kSelectedBorderThickness);
  }

  if (!IsOverlayCloseButtonCapturingInput() && ImGui::IsWindowHovered()) {
    DrawCounterTooltip(group_index, data, px_per_time_unit_val, pos, height,
                       y_ratio, draw_list);
  }
}

void Timeline::DrawGroup(int group_index, double px_per_time_unit_val,
                         Pixel scroll_y, Pixel window_height) {
  const Group& group = timeline_data_.groups[group_index];
  const int start_level = group.start_level;
  int end_level = GetNextGroupStartLevel(timeline_data_, group_index);
  if (group.type == Group::Type::kFlame && !group.expanded) {
    end_level = start_level;
  }
  // Ensure end_level is not less than start_level, to avoid negative height.
  end_level = std::max(start_level, end_level);

  // Calculate group height. Ensure a minimum height of one level to prevent
  // ImGui::BeginChild from auto-resizing, even if a group contains no levels.
  // This is important for parent groups (e.g., a process) that might not
  // contain any event levels directly.
  // TODO: b/453676716 - Add tests for group height calculation.
  const Pixel group_height =
      group.type == Group::Type::kCounter
          ? kCounterTrackHeight
          : (group.nesting_level == kProcessNestingLevel
                 ? kProcessTrackHeight
                 : std::max(1, end_level - start_level) *
                       (kEventHeight + kEventPaddingBottom));
  // Groups might have the same name. We add the index of the group to the ID
  // to ensure each ImGui::BeginChild call has a unique ID, otherwise ImGui
  // might ignore later calls with the same name.
  const std::string timeline_child_id =
      absl::StrCat("TimelineChild_", group.name, "_", group_index);

  const ImVec2 pos = ImGui::GetCursorScreenPos();

  // During a layout transition the row may be partially open; the child window
  // then clips the events like a drawer. A zero height would make ImGui fill
  // the remaining space, so fully folded rows are skipped.
  const Pixel drawn_height = AnimatedRowHeight(group_index, group_height);
  if (drawn_height < 1.0f) return;

  if (ImGui::BeginChild(timeline_child_id.c_str(), ImVec2(0, drawn_height), 0,
                        kTrackFlags)) {
    const ImVec2 max = ImGui::GetContentRegionMax();

    if (group.type == Group::Type::kCounter) {
      const auto it =
          timeline_data_.counter_data_by_group_index.find(group_index);
      if (it != timeline_data_.counter_data_by_group_index.end()) {
        DrawCounterTrack(group_index, it->second, px_per_time_unit_val, pos,
                         group_height);
      }
    } else if (group.type == Group::Type::kFlame) {
      const Pixel level_stride = kEventHeight + kEventPaddingBottom;
      const Pixel group_offset = group_offsets_[group_index];

      int first_visible_level = start_level;
      Pixel relative_scroll_y = scroll_y - group_offset;
      if (relative_scroll_y > 0) {
        first_visible_level =
            start_level + std::floor(relative_scroll_y / level_stride);
      }

      int last_visible_level = end_level;
      Pixel relative_scroll_end = scroll_y + window_height - group_offset;
      if (relative_scroll_end > 0) {
        last_visible_level =
            start_level + std::ceil(relative_scroll_end / level_stride);
      }

      first_visible_level = std::max(start_level, first_visible_level);
      last_visible_level = std::min(
          {end_level, last_visible_level, timeline_data_.total_levels()});

      for (int level = first_visible_level; level < last_visible_level;
           ++level) {
        // TODO: b/453676716 - Add boundary test cases for this function.
        absl::Span<const int> indices = timeline_data_.level_events(level);
        DrawEventsForLevel(group_index, indices, px_per_time_unit_val,
                           /*level_in_group=*/level - start_level, pos, max,
                           kEventHeight, kEventPaddingBottom);
      }
    }
  }
  ImGui::EndChild();
}

void Timeline::DrawGroupPreview(int group_index, double px_per_time_unit_val) {
  const Group& group = timeline_data_.groups[group_index];
  const std::string timeline_child_id =
      absl::StrCat("TimelineChildPreview_", group.name, "_", group_index);

  // Process tracks have a fixed height, other tracks use a single event height
  // for the preview.
  const Pixel group_height = group.nesting_level == kProcessNestingLevel
                                 ? kProcessTrackHeight
                                 : kEventHeight;

  // Calculate level Y positions for the preview.
  const ImVec2 pos = ImGui::GetCursorScreenPos();
  const int start_level = group.start_level;
  int end_level = timeline_data_.total_levels();
  // Find the next group that is NOT a child of the current group.
  for (size_t i = group_index + 1; i < timeline_data_.groups.size(); ++i) {
    if (timeline_data_.groups[i].nesting_level <= group.nesting_level) {
      end_level = timeline_data_.groups[i].start_level;
      break;
    }
  }
  end_level = std::max(start_level, end_level);

  const Pixel drawn_height = AnimatedRowHeight(group_index, group_height);
  if (drawn_height < 1.0f) return;

  if (ImGui::BeginChild(timeline_child_id.c_str(), ImVec2(0, drawn_height), 0,
                        kTrackFlags)) {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    if (group.type == Group::Type::kCounter) {
      const auto it =
          timeline_data_.counter_data_by_group_index.find(group_index);
      if (it != timeline_data_.counter_data_by_group_index.end()) {
        DrawCounterTrack(group_index, it->second, px_per_time_unit_val, pos,
                         group_height);
      }
    } else if (group.type == Group::Type::kFlame) {
      if (group.nesting_level != kProcessNestingLevel) {
        DrawFlameGroupPreview(start_level, end_level, px_per_time_unit_val, pos,
                              group_height, draw_list);
      }
    }
  }
  ImGui::EndChild();
}

void Timeline::DrawFlameGroupPreview(int start_level, int end_level,
                                     double px_per_time_unit_val,
                                     const ImVec2& pos, Pixel group_height,
                                     ImDrawList* draw_list) {
  // Aggregated view: Flatten all levels into one track with reduced
  // opacity.
  const Microseconds visible_start = visible_range().start();
  const Microseconds visible_end = visible_range().end();

  const size_t total_events = timeline_data_.total_events();
  for (int level = start_level; level < end_level; ++level) {
    const Group* const grp = timeline_data_.FindGroupForLevel(level);
    if (px_per_time_unit_val > 0.0 && level >= 0 &&
        static_cast<size_t>(level) < level_mip_pyramids_.size()) {
      const LevelMipPyramid& pyramid = level_mip_pyramids_[level];
      const Microseconds us_per_px = 1.0 / px_per_time_unit_val;
      int selected_mip =
          pyramid.SelectMipLevel(kMaxPreviewMipBinWidthPx * us_per_px);
      if (selected_mip < 0 && pyramid.raw_events_compacted) {
        for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
          if (!pyramid.levels[m].tiles.empty()) {
            selected_mip = m;
            break;
          }
        }
      }
      if (selected_mip >= 0) {
        const auto& tiles = pyramid.levels[selected_mip].tiles;
        auto tile_first = FindFirstVisibleTileIterator(
            pyramid.levels[selected_mip], visible_start,
            /*include_equal=*/false);
        if (HasGpuFlameInstanceBuffer()) {
          auto tile_last =
              std::upper_bound(tile_first, tiles.end(), visible_end,
                               [](Microseconds t, const LevelMipTile& tile) {
                                 return t < tile.min_start;
                               });
          const uint32_t count =
              static_cast<uint32_t>(std::distance(tile_first, tile_last));
          if (count > 0) {
            const uint32_t first_inst =
                pyramid.levels[selected_mip].gpu_instance_offset +
                static_cast<uint32_t>(std::distance(tiles.begin(), tile_first));
            AddGpuFlameBatch(
                draw_list,
                GpuFlameBatch{
                    .first_instance = first_inst,
                    .instance_count = count,
                    .visible_start_us = visible_start,
                    .px_per_us = static_cast<float>(px_per_time_unit_val),
                    .screen_x_offset = pos.x,
                    .timeline_width = current_timeline_width_,
                    .y_top = pos.y,
                    .y_bottom = pos.y + group_height,
                    .min_width_px = kEventMinimumDrawWidth,
                    .padding_right_px = 0.0f,
                    .alpha_multiplier = kGroupPreviewOpacity,
                });
            continue;
          }
        }
        Pixel last_drawn_right = -std::numeric_limits<Pixel>::infinity();
        for (auto it = tile_first; it != tiles.end(); ++it) {
          if (it->min_start >= visible_end) break;
          if (it->max_end <= visible_start) continue;
          Pixel x_start =
              TimeToScreenX(it->min_start, pos.x, px_per_time_unit_val);
          Pixel x_end = TimeToScreenX(it->max_end, pos.x, px_per_time_unit_val);
          if (x_end < x_start) std::swap(x_start, x_end);
          if (x_start < last_drawn_right && x_end <= last_drawn_right + 0.5f) {
            continue;
          }
          ImU32 color = (it->blended_color != 0)
                            ? it->blended_color
                            : GetEventColor(grp, it->dominant_event_index);
          color = (color & ~IM_COL32_A_MASK) |
                  (static_cast<ImU32>(kGroupPreviewOpacity * 255.0f)
                   << IM_COL32_A_SHIFT);
          x_end = std::max(x_end, x_start + kEventMinimumDrawWidth);
          last_drawn_right = std::max(last_drawn_right, x_end);
          draw_list->AddRectFilled(ImVec2(x_start, pos.y),
                                   ImVec2(x_end, pos.y + group_height), color);
        }
        continue;
      }
    }

    const LevelEventsView events = timeline_data_.LevelEvents(level);
    const size_t first = FindFirstVisibleEventIndex(
        level, events, visible_start, /*include_equal=*/false);

    if (px_per_time_unit_val > 0.0 && level >= 0 &&
        static_cast<size_t>(level) < level_mip_pyramids_.size() &&
        level_mip_pyramids_[level].raw_gpu_instance_offset != UINT32_MAX &&
        HasGpuFlameInstanceBuffer()) {
      const size_t last =
          first + events.Subrange(first).PartitionPoint([&](int event_idx) {
            return !(event_idx >= 0 &&
                     static_cast<size_t>(event_idx) < total_events &&
                     visible_end < timeline_data_.EntryStartUs(event_idx));
          });
      const uint32_t gpu_count = static_cast<uint32_t>(last - first);
      if (gpu_count > 0) {
        const uint32_t first_inst =
            level_mip_pyramids_[level].raw_gpu_instance_offset +
            static_cast<uint32_t>(first);
        AddGpuFlameBatch(
            draw_list,
            GpuFlameBatch{
                .first_instance = first_inst,
                .instance_count = gpu_count,
                .visible_start_us = visible_start,
                .px_per_us = static_cast<float>(px_per_time_unit_val),
                .screen_x_offset = pos.x,
                .timeline_width = current_timeline_width_,
                .y_top = pos.y,
                .y_bottom = pos.y + group_height,
                .min_width_px = kEventMinimumDrawWidth,
                .padding_right_px = 0.0f,
                .alpha_multiplier = kGroupPreviewOpacity,
            });
        continue;
      }
    }

    Pixel last_drawn_right = -std::numeric_limits<Pixel>::infinity();
    for (size_t k = first; k < events.size(); ++k) {
      const int event_index = events[k];
      if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
        continue;
      }
      const Microseconds start = timeline_data_.EntryStartUs(event_index);
      if (start >= visible_end) break;

      const Microseconds end =
          start +
          ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
      if (end <= visible_start) continue;

      Pixel x_start = TimeToScreenX(start, pos.x, px_per_time_unit_val);
      Pixel x_end = TimeToScreenX(end, pos.x, px_per_time_unit_val);
      if (x_end < x_start) std::swap(x_start, x_end);
      if (x_start < last_drawn_right && x_end <= last_drawn_right + 0.5f) {
        continue;
      }

      // Draw Logic
      ImU32 color = GetEventColor(grp, event_index);
      // Render with reduced opacity to show density.
      color = (color & ~IM_COL32_A_MASK) |
              (static_cast<ImU32>(kGroupPreviewOpacity * 255.0f)
               << IM_COL32_A_SHIFT);

      x_end = std::max(x_end, x_start + kEventMinimumDrawWidth);
      last_drawn_right = std::max(last_drawn_right, x_end);

      draw_list->AddRectFilled(ImVec2(x_start, pos.y),
                               ImVec2(x_end, pos.y + group_height), color);
    }
  }
}

void Timeline::AccumulateClippedRangeOccupancy(Pixel x_start, Pixel x_end,
                                               float density, int num_bins) {
  if (num_bins <= 0 || density <= 0.0f || x_end <= x_start) return;
  const Pixel max_x = static_cast<Pixel>(num_bins);
  if (x_end <= 0.0f || x_start >= max_x) return;

  const Pixel clipped_start = std::max(0.0f, x_start);
  const Pixel clipped_end = std::min(max_x, x_end);
  const int bin_start =
      std::max(0, static_cast<int>(std::floor(clipped_start)));
  const int bin_end = std::min(
      num_bins - 1, static_cast<int>(std::ceil(clipped_end - kEpsilon)));

  for (int i = bin_start; i <= bin_end; ++i) {
    const Pixel overlap = std::min(clipped_end, static_cast<Pixel>(i + 1)) -
                          std::max(clipped_start, static_cast<Pixel>(i));
    if (overlap > 0.0f) {
      utilization_bins_[i] += overlap * density;
    }
  }
}

bool Timeline::TryAccumulateProcessUtilization(int start_level, int end_level,
                                               double px_per_time_unit_val,
                                               int num_bins) {
  if (px_per_time_unit_val <= 0.0) return false;
  const Microseconds us_per_px = 1.0 / px_per_time_unit_val;

  const ProcessUtilizationPyramid* matching_pyr = nullptr;
  for (const auto& proc_pyr : process_utilization_pyramids_) {
    if (proc_pyr.start_level == start_level &&
        proc_pyr.end_level == end_level) {
      matching_pyr = &proc_pyr;
      break;
    }
  }
  if (matching_pyr == nullptr) return false;

  const int selected_mip = matching_pyr->SelectMipLevel(
      kMaxProcessUtilizationMipBinWidthPx * us_per_px);
  if (selected_mip < 0) return false;

  const ProcessUtilizationMip& pmip = matching_pyr->levels[selected_mip];
  const int m_bins = static_cast<int>(pmip.occupied_us_bins.size());
  if (m_bins <= 0 || pmip.bin_width_us <= 0.0) return false;

  const Microseconds visible_start = visible_range().start();
  const Microseconds visible_end = visible_range().end();
  const Microseconds pmip_max_ts = pmip.min_ts + m_bins * pmip.bin_width_us;
  if (visible_end <= pmip.min_ts || visible_start >= pmip_max_ts) {
    return true;
  }

  const double inv_bw = 1.0 / pmip.bin_width_us;
  const double max_bin_idx = static_cast<double>(m_bins - 1);
  const int b_first = static_cast<int>(std::clamp(
      std::floor((visible_start - pmip.min_ts) * inv_bw), 0.0, max_bin_idx));
  const int b_last = static_cast<int>(std::clamp(
      std::ceil((visible_end - pmip.min_ts) * inv_bw), 0.0, max_bin_idx));

  for (int b = b_first; b <= b_last; ++b) {
    const float occ_us = pmip.occupied_us_bins[b];
    if (occ_us <= 0.0f) continue;
    const Microseconds ts_s = pmip.min_ts + b * pmip.bin_width_us;
    const Microseconds ts_e = ts_s + pmip.bin_width_us;
    const Pixel x_start = TimeToPixel(ts_s, px_per_time_unit_val);
    const Pixel x_end = TimeToPixel(ts_e, px_per_time_unit_val);
    const Pixel tile_px = x_end - x_start;
    if (tile_px <= 0.0f) continue;
    const float occ_px = static_cast<float>(occ_us * px_per_time_unit_val);
    AccumulateClippedRangeOccupancy(x_start, x_end, occ_px / tile_px, num_bins);
  }
  return true;
}

void Timeline::AccumulateLevelUtilization(int level,
                                          double px_per_time_unit_val,
                                          int num_bins) {
  const Microseconds visible_start = visible_range().start();
  const Microseconds visible_end = visible_range().end();

  if (px_per_time_unit_val > 0.0 && level >= 0 &&
      static_cast<size_t>(level) < level_mip_pyramids_.size()) {
    const LevelMipPyramid& pyramid = level_mip_pyramids_[level];
    const Microseconds us_per_px = 1.0 / px_per_time_unit_val;
    const int selected_mip =
        pyramid.SelectMipLevel(kMaxPreviewMipBinWidthPx * us_per_px);
    if (selected_mip >= 0) {
      const auto& tiles = pyramid.levels[selected_mip].tiles;
      auto tile_first = FindFirstVisibleTileIterator(
          pyramid.levels[selected_mip], visible_start, /*include_equal=*/false);
      for (auto it = tile_first; it != tiles.end(); ++it) {
        if (it->min_start >= visible_end) break;
        if (it->max_end <= visible_start) continue;
        const Pixel x_start = TimeToPixel(it->min_start, px_per_time_unit_val);
        const Pixel x_end = TimeToPixel(it->max_end, px_per_time_unit_val);
        const Pixel tile_px_span = x_end - x_start;
        if (tile_px_span <= 0.0f) continue;

        const float occupied_px =
            static_cast<float>(it->total_occupied_dur * px_per_time_unit_val);
        const float density = std::min(1.0f, occupied_px / tile_px_span);
        AccumulateClippedRangeOccupancy(x_start, x_end, density, num_bins);
      }
      return;
    }
  }

  const LevelEventsView events = timeline_data_.LevelEvents(level);
  const size_t first = FindFirstVisibleEventIndex(level, events, visible_start,
                                                  /*include_equal=*/false);

  const size_t total_events = timeline_data_.total_events();
  for (size_t k = first; k < events.size(); ++k) {
    const int event_index = events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    if (start >= visible_end) break;
    const Microseconds end =
        start +
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    if (end <= visible_start) continue;

    // Calculate pixel coordinates relative to the start of the visible range.
    const Pixel x_start = TimeToPixel(start, px_per_time_unit_val);
    const Pixel x_end = TimeToPixel(end, px_per_time_unit_val);

    // Clip events that are partially outside the visible range.
    // Offset by 0.5 to center the bins on pixels? No, ImGui uses screen
    // coords.
    AccumulateClippedRangeOccupancy(x_start, x_end, /*density=*/1.0f, num_bins);
  }
}

void Timeline::DrawUtilizationAreaChart(int group_index, int start_level,
                                        int end_level,
                                        double px_per_time_unit_val,
                                        const ImVec2& pos, Pixel group_height,
                                        ImDrawList* draw_list) {
  const Pixel timeline_width = current_timeline_width_;
  if (timeline_width <= 0) return;

  const int num_bins = static_cast<int>(std::ceil(timeline_width));
  if (num_bins <= 0) return;

  if (utilization_bins_.size() < static_cast<size_t>(num_bins)) {
    utilization_bins_.resize(num_bins);
  }
  std::fill(utilization_bins_.begin(), utilization_bins_.begin() + num_bins,
            0.0f);

  if (!TryAccumulateProcessUtilization(start_level, end_level,
                                       px_per_time_unit_val, num_bins)) {
    for (int level = start_level; level < end_level; ++level) {
      AccumulateLevelUtilization(level, px_per_time_unit_val, num_bins);
    }
  }

  Pixel max_util = 0.0f;
  for (int i = 0; i < num_bins; ++i) {
    max_util = std::max(max_util, utilization_bins_[i]);
  }

  // Normalize by at least one full track of activity.
  max_util = std::max(kMinUtilizationNormalization, max_util);

  const ImU32 bar_color =
      palette_.GetColor(ColorPalette::Key::kFlameHeader).value_or(kBlue70);

  // NOMUTANTS(ROR): Small-trace vs coalesced utilization bar rendering
  // threshold (64); visual coverage equivalent.
  if (timeline_data_.total_events() <= 64) {
    for (int i = 0; i < num_bins; ++i) {
      if (utilization_bins_[i] > 0.0f) {
        const Pixel h = (utilization_bins_[i] / max_util) * group_height;
        draw_list->AddRectFilled(ImVec2(pos.x + i, pos.y + group_height - h),
                                 ImVec2(pos.x + i + 1, pos.y + group_height),
                                 bar_color);
      }
    }
  } else {
    // Coalesce adjacent bins with identical quantized heights (0.5px steps)
    // into a single AddRectFilled call.
    int i = 0;
    while (i < num_bins) {
      if (utilization_bins_[i] <= 0.0f) {
        ++i;
        continue;
      }
      const Pixel raw_h = (utilization_bins_[i] / max_util) * group_height;
      const Pixel q_h = std::round(raw_h * 2.0f) * 0.5f;
      if (q_h <= 0.0f) {
        ++i;
        continue;
      }
      int j = i + 1;
      while (j < num_bins && utilization_bins_[j] > 0.0f) {
        const Pixel next_raw_h =
            (utilization_bins_[j] / max_util) * group_height;
        const Pixel next_q_h = std::round(next_raw_h * 2.0f) * 0.5f;
        if (next_q_h != q_h) break;
        ++j;
      }
      draw_list->AddRectFilled(ImVec2(pos.x + i, pos.y + group_height - q_h),
                               ImVec2(pos.x + j, pos.y + group_height),
                               bar_color);
      i = j;
    }
  }

  // Draw tooltips when hovering over the chart.
  if (!IsOverlayCloseButtonCapturingInput() && ImGui::IsWindowHovered()) {
    const ImVec2 mouse_pos = ImGui::GetMousePos();
    if (mouse_pos.x >= pos.x && mouse_pos.x < pos.x + timeline_width &&
        mouse_pos.y >= pos.y && mouse_pos.y < pos.y + group_height) {
      const int bin_idx = static_cast<int>(mouse_pos.x - pos.x);
      if (bin_idx >= 0 && bin_idx < num_bins) {
        float val = utilization_bins_[bin_idx];
        if (event_tooltip_enabled_) {
          ImGui::SetTooltip(
              "Utilization: %.2f\n(Chart height represents event density)",
              val);
        } else if (hovered_event_index_ == -1) {
          const double mouse_time =
              PixelToTime(mouse_pos.x - pos.x, px_per_time_unit_val);
          if (mouse_time >= 0.0) {
            hovered_group_index_ = group_index;
            hovered_bundle_ = static_cast<int64_t>(std::floor(mouse_time));
            hovered_counter_value_ = val;
          }
        }
      }
    }
  }
}

void Timeline::DrawSingleFlow(const FlowLine& flow, Pixel timeline_x_start,
                              Pixel timeline_width, Pixel timeline_y_start,
                              double px_per_time, ImDrawList* draw_list) {
  if (flow.source_level >= visible_level_offsets_.size() ||
      flow.target_level >= visible_level_offsets_.size()) {
    return;
  }

  const Microseconds flow_min_ts = std::min(flow.source_ts, flow.target_ts);
  const Microseconds flow_max_ts = std::max(flow.source_ts, flow.target_ts);
  if (flow_max_ts < visible_range().start() ||
      flow_min_ts > visible_range().end()) {
    return;
  }

  const Pixel start_y =
      timeline_y_start + visible_level_offsets_[flow.source_level];
  const Pixel end_y =
      timeline_y_start + visible_level_offsets_[flow.target_level];

  const Pixel timeline_x_end = timeline_x_start + timeline_width;
  const Pixel start_x =
      TimeToScreenX(flow.source_ts, timeline_x_start, px_per_time);
  const Pixel end_x =
      TimeToScreenX(flow.target_ts, timeline_x_start, px_per_time);

  const bool source_visible =
      start_x >= timeline_x_start && start_x <= timeline_x_end;
  const bool target_visible =
      end_x >= timeline_x_start && end_x <= timeline_x_end;

  const Pixel clamped_start_x =
      std::clamp(start_x, timeline_x_start, timeline_x_end);
  const Pixel clamped_end_x =
      std::clamp(end_x, timeline_x_start, timeline_x_end);

  const ImVec2 p0(clamped_start_x, start_y);
  const ImVec2 p1(clamped_end_x, end_y);

  ImVec2 cp0, cp1;
  Timeline::CalculateBezierControlPoints(clamped_start_x, start_y,
                                         clamped_end_x, end_y, cp0, cp1);

  draw_list->AddBezierCubic(p0, cp0, cp1, p1, flow.color, 1.0f);
  if (source_visible) {
    draw_list->AddCircleFilled(p0, kPointRadius, flow.color);
  }
  if (target_visible) {
    draw_list->AddCircleFilled(p1, kPointRadius, flow.color);
  }
}

void Timeline::SetVisibleFlowCategories(const std::vector<int>& category_ids) {
  visible_flow_categories_.clear();
  visible_flow_categories_.insert(category_ids.begin(), category_ids.end());
  if (redraw_callback_) redraw_callback_();
}

void Timeline::DrawFlows(Pixel timeline_width, Pixel timeline_y_start) {
  if (timeline_data_.flow_lines.empty()) {
    return;
  }
  const size_t total_events = timeline_data_.total_events();
  const bool valid_selected_index =
      selected_event_index_ >= 0 &&
      static_cast<size_t>(selected_event_index_) < total_events;
  const bool has_flow_by_index =
      selected_event_index_ >= 0 &&
      timeline_data_.flow_ids_by_event_index.contains(selected_event_index_);
  const bool has_selected_event =
      (selected_event_index_ >= 0 &&
       selected_event_index_ <
           static_cast<int>(timeline_data_.entry_event_ids.size())) ||
      has_flow_by_index ||
      (valid_selected_index &&
       (timeline_data_.HasPackedColumns() ||
        (!timeline_data_.flow_ids_by_event_id.empty() &&
         timeline_data_.flow_ids_by_event_id.contains(
             GetEventIdFromData(timeline_data_, selected_event_index_)))));

  if (visible_flow_categories_.empty() && !has_selected_event) {
    return;
  }

  const ImVec2 table_rect_min = ImGui::GetItemRectMin();
  const Pixel timeline_x_start = table_rect_min.x + effective_label_width_;

  // Use ForegroundDrawList to draw on top of opaque child windows (groups).
  ImDrawList* const draw_list = ImGui::GetForegroundDrawList();

  // Clip to the current window ("Tracks") to avoid drawing outside the timeline
  // area.
  const ImVec2 window_pos = ImGui::GetWindowPos();
  const ImVec2 clip_min =
      ImVec2(window_pos.x + effective_label_width_, window_pos.y);
  const ImVec2 clip_max = ImVec2(window_pos.x + ImGui::GetWindowWidth(),
                                 window_pos.y + ImGui::GetWindowHeight());
  draw_list->PushClipRect(clip_min, clip_max,
                          /*intersect_with_current_clip_rect=*/true);

  const double px_per_time = px_per_time_unit(timeline_width);
  // If px_per_time is non-positive, it indicates an invalid or zero-width
  // timeline or view duration, so we cannot draw flows.
  if (px_per_time <= 0) {
    draw_list->PopClipRect();
    return;
  }

  if (has_selected_event) {
    ForEachFlowLineForEvent(
        timeline_data_, selected_event_index_, [&](const FlowLine& flow) {
          DrawSingleFlow(flow, timeline_x_start, timeline_width,
                         timeline_y_start, px_per_time, draw_list);
        });
  } else {
    for (const auto& flow : timeline_data_.flow_lines) {
      if (visible_flow_categories_.contains(static_cast<int>(flow.category))) {
        DrawSingleFlow(flow, timeline_x_start, timeline_width, timeline_y_start,
                       px_per_time, draw_list);
      }
    }
  }

  draw_list->PopClipRect();
}

void Timeline::DrawDependencyArrow(int from_event, int to_event, ImU32 color,
                                   int slot, Pixel timeline_x_start,
                                   Pixel timeline_y_start, double px_per_time,
                                   ImDrawList* draw_list) {
  const size_t total_events = timeline_data_.total_events();
  if (from_event < 0 || static_cast<size_t>(from_event) >= total_events ||
      to_event < 0 || static_cast<size_t>(to_event) >= total_events) {
    return;
  }
  const int from_level = timeline_data_.GetEntryLevelSafe(from_event);
  const int to_level = timeline_data_.GetEntryLevelSafe(to_event);
  if (from_level < 0 ||
      static_cast<size_t>(from_level) >= visible_level_offsets_.size() ||
      to_level < 0 ||
      static_cast<size_t>(to_level) >= visible_level_offsets_.size()) {
    return;
  }
  const auto bar_geometry = [&](int event, int level) {
    const Microseconds start_time = timeline_data_.EntryStartUs(event);
    return BarGeometry{
        .left = TimeToScreenX(start_time, timeline_x_start, px_per_time),
        .right = TimeToScreenX(start_time + timeline_data_.EntryTotalUs(event),
                               timeline_x_start, px_per_time),
        .row_y = timeline_y_start + visible_level_offsets_[level]};
  };
  // Operand arrows arrive at the selected event from above the rows, consumer
  // arrows leave it below them.
  const DependencyArrowRoute route = RouteDependencyArrow(
      bar_geometry(from_event, from_level), bar_geometry(to_event, to_level),
      /*above=*/to_event == selected_event_index_, slot);

  const float toward_lane = route.lane_y < route.start.y ? -1.0f : 1.0f;
  const float direction_x = route.end.x >= route.start.x ? 1.0f : -1.0f;
  const Pixel radius = route.corner_radius;
  const Pixel head_length =
      route.with_head ? kHloDependencyArrowHeadLength : 0.0f;
  draw_list->PathLineTo(route.start);
  draw_list->PathLineTo(
      ImVec2(route.start.x, route.lane_y - toward_lane * radius));
  draw_list->PathBezierQuadraticCurveTo(
      ImVec2(route.start.x, route.lane_y),
      ImVec2(route.start.x + direction_x * radius, route.lane_y));
  draw_list->PathLineTo(
      ImVec2(route.end.x - direction_x * radius, route.lane_y));
  draw_list->PathBezierQuadraticCurveTo(
      ImVec2(route.end.x, route.lane_y),
      ImVec2(route.end.x, route.lane_y - toward_lane * radius));
  const Pixel head_base_y = route.end.y + toward_lane * head_length;
  draw_list->PathLineTo(ImVec2(route.end.x, head_base_y));
  draw_list->PathStroke(color, ImDrawFlags_None, kHloDependencyArrowThickness);
  if (route.with_head) {
    draw_list->AddTriangleFilled(
        route.end,
        ImVec2(route.end.x - kHloDependencyArrowHeadHalfWidth, head_base_y),
        ImVec2(route.end.x + kHloDependencyArrowHeadHalfWidth, head_base_y),
        color);
  }
}

void Timeline::DrawDependencyArrows(Pixel timeline_width,
                                    Pixel timeline_y_start) {
  const absl::Span<const int> producers = producer_event_indices();
  const absl::Span<const int> consumers = consumer_event_indices();
  if (producers.empty() && consumers.empty()) return;
  if (selected_event_index_ < 0 ||
      selected_event_index_ >=
          static_cast<int>(timeline_data_.total_events())) {
    return;
  }
  const double px_per_time = px_per_time_unit(timeline_width);
  if (px_per_time <= 0) return;

  const Pixel timeline_x_start =
      ImGui::GetItemRectMin().x + effective_label_width_;
  // Drawn like the flow lines: on the foreground draw list, clipped to the
  // timeline area of the current window.
  ImDrawList* const draw_list = ImGui::GetForegroundDrawList();
  const ImVec2 window_pos = ImGui::GetWindowPos();
  draw_list->PushClipRect(
      ImVec2(window_pos.x + effective_label_width_, window_pos.y),
      ImVec2(window_pos.x + ImGui::GetWindowWidth(),
             window_pos.y + ImGui::GetWindowHeight()),
      /*intersect_with_current_clip_rect=*/true);

  const ImU32 producer_color =
      palette_.GetColor(ColorPalette::Key::kHloProducerArrow)
          .value_or(kHloProducerArrowColor);
  int slot = 0;
  for (const int producer : producers.first(
           std::min(producers.size(), kMaxHloDependencyArrowsPerSide))) {
    DrawDependencyArrow(producer, selected_event_index_, producer_color, slot++,
                        timeline_x_start, timeline_y_start, px_per_time,
                        draw_list);
  }
  const ImU32 consumer_color =
      palette_.GetColor(ColorPalette::Key::kHloConsumerArrow)
          .value_or(kHloConsumerArrowColor);
  slot = 0;
  for (const int consumer : consumers.first(
           std::min(consumers.size(), kMaxHloDependencyArrowsPerSide))) {
    DrawDependencyArrow(selected_event_index_, consumer, consumer_color, slot++,
                        timeline_x_start, timeline_y_start, px_per_time,
                        draw_list);
  }
  draw_list->PopClipRect();
}

void Timeline::DrawSelectedTimeRange(const TimeRange& range,
                                     Pixel timeline_width,
                                     double px_per_time_unit_val,
                                     bool show_delete_button,
                                     std::optional<size_t> range_index) {
  const std::optional<SelectedTimeRangeLayout> layout =
      ComputeSelectedTimeRangeLayout(range, timeline_width,
                                     px_per_time_unit_val);
  if (!layout.has_value()) return;
  const ImU32 color = palette_.GetColor(ColorPalette::Key::kSelection)
                          .value_or(kSelectedTimeRangeColor);
  const Pixel timeline_x_start = layout->timeline_x_start;
  const Pixel time_range_x_start = layout->time_range_x_start;
  const Pixel time_range_x_end = layout->time_range_x_end;
  const Pixel clipped_x_start = layout->clipped_x_start;
  const Pixel clipped_x_end = layout->clipped_x_end;
  const Pixel rect_y_min = layout->rect_y_min;
  const Pixel rect_y_max = layout->rect_y_max;

  // Use the window draw list to render over all other timeline content.
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  draw_list->AddRectFilledMultiColor(
      ImVec2(clipped_x_start, rect_y_min), ImVec2(clipped_x_end, rect_y_max),
      (color & 0x00FFFFFF) | (0x99 << 24), (color & 0x00FFFFFF) | (0x99 << 24),
      (color & 0x00FFFFFF) | (0x1A << 24), (color & 0x00FFFFFF) | (0x1A << 24));

  // Only draw the border if the edge of the time range is visible.
  if (time_range_x_start >= timeline_x_start) {
    bool is_hovering_start = false;
    if (range_index.has_value() && !is_dragging_ &&
        !IsOverlayCloseButtonCapturingInput() &&
        ImGui::IsMouseHoveringRect(
            ImVec2(time_range_x_start - kSelectionEdgeThreshold, rect_y_min),
            ImVec2(time_range_x_start + kSelectionEdgeThreshold, rect_y_max))) {
      is_hovering_start = true;
    }

    ImU32 start_edge_color = color;
    bool is_resizing_start = false;
    if (range_index.has_value()) {
      is_resizing_start =
          time_range_resizing_state_.has_value() &&
          time_range_resizing_state_->range_index == *range_index &&
          time_range_resizing_state_->is_start_edge;
    } else if (is_dragging_ && is_selecting_ &&
               current_selected_time_range_.has_value() &&
               *current_selected_time_range_ == range) {
      is_resizing_start =
          std::abs(ImGui::GetMousePos().x - time_range_x_start) <
          std::abs(ImGui::GetMousePos().x - time_range_x_end);
    }
    if (is_hovering_start || is_resizing_start) {
      start_edge_color = kSelectedTimeRangeResizeColor;
    }
    draw_list->AddLine(ImVec2(time_range_x_start, rect_y_min),
                       ImVec2(time_range_x_start, rect_y_max), start_edge_color,
                       /*thickness=*/kSelectedTimeRangeThickness);

    if (is_hovering_start) {
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
  }
  if (time_range_x_end <= timeline_x_start + timeline_width) {
    bool is_hovering_end = false;
    if (range_index.has_value() && !is_dragging_ &&
        !IsOverlayCloseButtonCapturingInput() &&
        ImGui::IsMouseHoveringRect(
            ImVec2(time_range_x_end - kSelectionEdgeThreshold, rect_y_min),
            ImVec2(time_range_x_end + kSelectionEdgeThreshold, rect_y_max))) {
      is_hovering_end = true;
    }

    ImU32 end_edge_color = color;
    bool is_resizing_end = false;
    if (range_index.has_value()) {
      is_resizing_end =
          time_range_resizing_state_.has_value() &&
          time_range_resizing_state_->range_index == *range_index &&
          !time_range_resizing_state_->is_start_edge;
    } else if (is_dragging_ && is_selecting_ &&
               current_selected_time_range_.has_value() &&
               *current_selected_time_range_ == range) {
      is_resizing_end = std::abs(ImGui::GetMousePos().x - time_range_x_end) <=
                        std::abs(ImGui::GetMousePos().x - time_range_x_start);
    }
    if (is_hovering_end || is_resizing_end) {
      end_edge_color = kSelectedTimeRangeResizeColor;
    }
    draw_list->AddLine(ImVec2(time_range_x_end, rect_y_min),
                       ImVec2(time_range_x_end, rect_y_max), end_edge_color,
                       /*thickness=*/kSelectedTimeRangeThickness);

    if (is_hovering_end) {
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
  }

  const ImU32 kTextColor =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  if (layout->delete_button.text_fits) {
    draw_list->AddText(layout->text_pos, kTextColor, layout->text.c_str());
  }
  if (show_delete_button) {
    const bool hovered =
        range_index.has_value() && hovered_close_button_.has_value() &&
        hovered_close_button_->kind ==
            HoveredOverlayCloseButton::Kind::kSelectedTimeRange &&
        hovered_close_button_->index == *range_index;
    DrawCloseButton(draw_list, layout->delete_button.button_pos, hovered);
  }
}

DeleteButtonLayout Timeline::GetDeleteButtonLayout(
    const ImVec2& text_size, const ImVec2& text_pos,
    const ImRect& visible_range_rect, const ImRect& full_range_rect) const {
  ImVec2 button_pos;
  ImRect hover_rect;
  bool text_fits = false;

  // Check if text fits in the visible range.
  if (visible_range_rect.GetWidth() > text_size.x) {
    text_fits = true;
    // Position the button to the right of the text.
    button_pos = ImVec2(text_pos.x + text_size.x + kCloseButtonPadding,
                        text_pos.y + (text_size.y - kCloseButtonSize) / 2.0f);

    // Expand the hover area to include both the text and the button, with a
    // small margin.
    ImVec2 hover_min(std::min(text_pos.x, button_pos.x),
                     std::min(text_pos.y, button_pos.y));
    ImVec2 hover_max(
        std::max(text_pos.x + text_size.x, button_pos.x + kCloseButtonSize),
        std::max(text_pos.y + text_size.y, button_pos.y + kCloseButtonSize));

    hover_min.x -= kHoverPadding;
    hover_min.y -= kHoverPadding;
    hover_max.x += kHoverPadding;
    hover_max.y += kHoverPadding;
    hover_rect = ImRect(hover_min, hover_max);
  } else {
    // If text doesn't fit, center the button in the visible range.
    const Pixel center_x = visible_range_rect.GetCenter().x;
    button_pos = ImVec2(center_x - kCloseButtonSize / 2.0f,
                        text_pos.y + (text_size.y - kCloseButtonSize) / 2.0f);

    // Set the hover area to the visible selected time range, expanded to
    // include the button.
    hover_rect = visible_range_rect;
    const ImRect button_rect(button_pos,
                             ImVec2(button_pos.x + kCloseButtonSize,
                                    button_pos.y + kCloseButtonSize));
    hover_rect.Add(button_rect);
  }

  return {button_pos, hover_rect, text_fits};
}

std::optional<Timeline::SelectedTimeRangeLayout>
Timeline::ComputeSelectedTimeRangeLayout(const TimeRange& range,
                                         Pixel timeline_width,
                                         double px_per_time_unit_val) const {
  if (px_per_time_unit_val <= 0.0) {
    return std::nullopt;
  }
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const Pixel timeline_x_start = viewport->Pos.x + effective_label_width_;
  const Pixel time_range_x_start =
      TimeToScreenX(range.start(), timeline_x_start, px_per_time_unit_val);
  const Pixel time_range_x_end =
      TimeToScreenX(range.end(), timeline_x_start, px_per_time_unit_val) -
      kEventPaddingRight;
  // Clip the selection rectangle to the visible timeline bounds.
  const Pixel clipped_x_start = std::max(time_range_x_start, timeline_x_start);
  const Pixel clipped_x_end =
      std::min(time_range_x_end, timeline_x_start + timeline_width);
  if (clipped_x_end <= clipped_x_start) {
    return std::nullopt;
  }

  const Pixel rect_y_min = ruler_screen_y_ + kRulerHeight;
  const Pixel rect_y_max = viewport->Pos.y + viewport->Size.y;
  std::string text = FormatDuration(range.duration(), time_axis_unit_);
  const ImVec2 text_size = ImGui::CalcTextSize(text.c_str());
  // Move the text to the top, below the ruler.
  const Pixel text_y = rect_y_min + kSelectedTimeRangeTextTopPadding;
  const Pixel text_x =
      clipped_x_start + (clipped_x_end - clipped_x_start - text_size.x) / 2.0f;
  const ImVec2 text_pos(text_x, text_y);
  const ImRect visible_range_rect(ImVec2(clipped_x_start, rect_y_min),
                                  ImVec2(clipped_x_end, rect_y_max));
  const ImRect full_range_rect(ImVec2(time_range_x_start, rect_y_min),
                               ImVec2(time_range_x_end, rect_y_max));
  const DeleteButtonLayout delete_button = GetDeleteButtonLayout(
      text_size, text_pos, visible_range_rect, full_range_rect);
  return SelectedTimeRangeLayout{
      .timeline_x_start = timeline_x_start,
      .time_range_x_start = time_range_x_start,
      .time_range_x_end = time_range_x_end,
      .clipped_x_start = clipped_x_start,
      .clipped_x_end = clipped_x_end,
      .rect_y_min = rect_y_min,
      .rect_y_max = rect_y_max,
      .text = std::move(text),
      .text_pos = text_pos,
      .delete_button = delete_button,
  };
}

std::optional<Timeline::BookmarkCloseButtonLayout>
Timeline::ComputeBookmarkCloseButtonLayout(Microseconds time,
                                           const ImRect& timeline_area,
                                           double px_per_time_unit_val,
                                           Microseconds tick_interval) const {
  const Pixel x =
      TimeToScreenX(time, timeline_area.Min.x, px_per_time_unit_val);
  if (x < timeline_area.Min.x || x > timeline_area.Max.x) {
    return std::nullopt;
  }
  std::string label =
      time_axis_unit_ == TimeAxisUnit::kUnitless
          ? absl::StrCat("Bundle ",
                         FormatRulerLabel(std::floor(time), tick_interval))
          : FormatRulerLabel(time, tick_interval);
  ImGui::PushFont(fonts::label_small);
  const ImVec2 label_size = ImGui::CalcTextSize(label.c_str());
  ImGui::PopFont();
  const ImVec2 label_pos(x + kBookmarkLabelPadding,
                         timeline_area.Min.y + kBookmarkLabelPadding);
  const ImVec2 button_pos(label_pos.x + label_size.x + kBookmarkLabelPadding,
                          label_pos.y);
  return BookmarkCloseButtonLayout{x, std::move(label), label_pos, button_pos};
}

bool Timeline::CanInteractWithOverlayCloseButton() const {
  return !close_button_click_in_progress_ && !is_dragging_ &&
         !is_resizing_label_column_ && !is_dragging_track() &&
         !ImGui::IsAnyItemActive();
}

void Timeline::HandleOverlayCloseButtonClicks(Pixel timeline_width,
                                              double px_per_time_unit_val,
                                              Microseconds tick_interval) {
  hovered_close_button_.reset();
  if (!CanInteractWithOverlayCloseButton() || px_per_time_unit_val <= 0.0) {
    return;
  }

  const auto is_hovered = [](const ImVec2& button_pos) {
    return ImGui::IsMouseHoveringRect(button_pos,
                                      ImVec2(button_pos.x + kCloseButtonSize,
                                             button_pos.y + kCloseButtonSize));
  };

  if (bookmarks_enabled_) {
    const ImRect timeline_area = GetTimelineArea();
    for (size_t i = bookmarks_.size(); i-- > 0;) {
      const Microseconds time = bookmarks_[i];
      const std::optional<BookmarkCloseButtonLayout> layout =
          ComputeBookmarkCloseButtonLayout(time, timeline_area,
                                           px_per_time_unit_val, tick_interval);
      if (!layout.has_value()) continue;
      if (is_hovered(layout->button_pos)) {
        if (ImGui::IsMouseClicked(0)) {
          RemoveBookmark(time);
          close_button_click_in_progress_ = true;
        } else {
          hovered_close_button_ = {HoveredOverlayCloseButton::Kind::kBookmark,
                                   i};
        }
        return;
      }
    }
  }

  if (!selected_time_ranges_.empty()) {
    for (size_t i = selected_time_ranges_.size(); i-- > 0;) {
      const std::optional<SelectedTimeRangeLayout> layout =
          ComputeSelectedTimeRangeLayout(selected_time_ranges_[i],
                                         timeline_width, px_per_time_unit_val);
      if (!layout.has_value()) continue;
      if (is_hovered(layout->delete_button.button_pos)) {
        if (ImGui::IsMouseClicked(0)) {
          const TimeRange removed = selected_time_ranges_[i];
          selected_time_ranges_.erase(selected_time_ranges_.begin() + i);
          if (current_selected_time_range_ &&
              *current_selected_time_range_ == removed) {
            current_selected_time_range_.reset();
          }
          close_button_click_in_progress_ = true;
          if (redraw_callback_) redraw_callback_();
        } else {
          hovered_close_button_ = {
              HoveredOverlayCloseButton::Kind::kSelectedTimeRange, i};
        }
        return;
      }
    }
  }
}

void Timeline::DrawCloseButton(ImDrawList* draw_list, const ImVec2& button_pos,
                               bool hovered) const {
  const Pixel button_size = kCloseButtonSize;
  const ImVec2 button_min = button_pos;
  const ImVec2 button_max(button_pos.x + button_size,
                          button_pos.y + button_size);

  ImU32 button_color = kCloseButtonColor;

  if (hovered) {
    button_color = kCloseButtonHoverColor;
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  }

  const ImVec2 center(button_min.x + button_size / 2.0f,
                      button_min.y + button_size / 2.0f);
  draw_list->AddCircleFilled(center, button_size / 2.0f, button_color);

  const Pixel x_radius = button_size * 0.25f;
  draw_list->AddLine(ImVec2(center.x - x_radius, center.y - x_radius),
                     ImVec2(center.x + x_radius, center.y + x_radius),
                     kWhiteColor);
  draw_list->AddLine(ImVec2(center.x - x_radius, center.y + x_radius),
                     ImVec2(center.x + x_radius, center.y - x_radius),
                     kWhiteColor);
}

bool Timeline::DrawTrackManagementButtons(int group_index, const Group& group,
                                          const ImVec2& tracks_start_pos,
                                          Pixel centereable_height) {
  if (!track_management_enabled_) return false;
  if (group.nesting_level != kProcessNestingLevel) return false;

  bool needs_layout_update = false;

  // The buttons are right-aligned in the label column with a small margin
  // before the splitter: [pin] spacing [hide] margin | splitter, or
  // [pin] spacing [hide] gap [drag handle] margin | splitter for reorderable
  // processes. The pin and hide buttons share an overlapping hit layout where
  // glyph centers sit `kTrackManagementButtonSpacing` apart.
  const Pixel drag_handle_width =
      IsGroupReorderable(group_index)
          ? kTrackIconButtonSize + kTrackIconButtonGap
          : 0.0f;
  const Pixel row_y = tracks_start_pos.y + group_offsets_[group_index];
  const Pixel hide_x = tracks_start_pos.x + effective_label_width_ -
                       kSplitterOffset - kTrackIconButtonMarginRight -
                       kTrackIconButtonSize - drag_handle_width;
  const Pixel pin_x = hide_x - kTrackManagementButtonSpacing;

  // The overlap between the two 32x32 hit targets resolves deterministically
  // to the nearest glyph center at the midpoint boundary.
  const Pixel overlap = kTrackIconButtonSize - kTrackManagementButtonSpacing;
  const Pixel half_overlap = overlap * 0.5f;
  const Pixel effective_hit_width = kTrackIconButtonSize - half_overlap;

  // Position and draw Pin button
  ImGui::SetCursorPos(ImVec2(pin_x, row_y));
  const bool is_pinned = pinned_track_names_.contains(group.name);
  if (DrawPinButton(group_index, centereable_height, is_pinned,
                    /*hit_offset_x=*/0.0f, effective_hit_width)) {
    needs_layout_update = true;
    minimap_schedule_dirty_ = true;
    ShowNavigationWarningNotification(
        is_pinned
            ? absl::StrCat(kUnpinnedProcessNotificationPrefix, group.name)
            : absl::StrCat(kPinnedProcessNotificationPrefix, group.name));
  }

  // Position and draw Hide button
  ImGui::SetCursorPos(ImVec2(hide_x, row_y));
  const bool is_track_hidden = hidden_track_names_.contains(group.name);
  if (DrawHideButton(group_index, centereable_height, is_track_hidden,
                     /*hit_offset_x=*/half_overlap, effective_hit_width)) {
    needs_layout_update = true;
    minimap_schedule_dirty_ = true;
    // The state was toggled inside DrawHideButton, so we should check the
    // new state or invert the old state. Since is_track_hidden holds the
    // old state:
    // If it WAS hidden (true), it is now UNHIDDEN.
    // If it WAS visible (false), it is now HIDDEN.
    ShowNavigationWarningNotification(
        is_track_hidden
            ? absl::StrCat(kUnhiddenProcessNotificationPrefix, group.name)
            : absl::StrCat(kHiddenProcessNotificationPrefix, group.name));
  }

  return needs_layout_update;
}

bool Timeline::IsTrackRowHovered(int group_index) const {
  // Rows do not react to the pointer while a track is dragged over them or
  // while an overlay close (X) button owns hover/click input.
  if (is_dragging_track() || IsOverlayCloseButtonCapturingInput()) {
    return false;
  }
  const Pixel content_region_avail_width =
      ImGui::GetWindowWidth() - ImGui::GetStyle().ScrollbarSize;
  const Pixel row_top =
      tracks_start_screen_pos_.y + group_offsets_[group_index];
  return ImGui::IsMouseHoveringRect(
      ImVec2(tracks_start_screen_pos_.x, row_top),
      ImVec2(tracks_start_screen_pos_.x + content_region_avail_width,
             row_top + group_heights_[group_index]));
}

bool Timeline::DrawHideButton(int group_index, Pixel height,
                              bool is_track_hidden, Pixel hit_offset_x,
                              std::optional<Pixel> hit_width) {
  if (height <= 0.0f) return false;
  const Group& group = timeline_data_.groups[group_index];
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);

  const IconButtonState state = TrackIconButton(
      "##hide", height, is_track_hidden,
      is_track_hidden ? kUnhideTrackTooltip : kHideTrackTooltip,
      foreground_color,
      [this](ImGuiID id, bool hovered) { return HoverFade(id, hovered); },
      hit_offset_x, hit_width, !IsOverlayCloseButtonCapturingInput());

  bool toggled = false;
  if (state.clicked) {
    auto it = hidden_track_names_.find(group.name);
    if (it != hidden_track_names_.end()) {
      hidden_track_names_.erase(it);
      toggled = true;
    } else {
      if (all_processes_count_ > 1) {
        hidden_track_names_.insert(group.name);
        toggled = true;
      } else {
        ShowNavigationWarningNotification(kCannotHideLastProcessNotification);
      }
    }
  }

  // The button is only revealed on row hover, unless the track is hidden.
  if (state.hovered || is_track_hidden || IsTrackRowHovered(group_index)) {
    ScopedBodyLargeFont font_scope;
    DrawHideIcon(ImGui::GetWindowDrawList(), state.center.x, state.center.y,
                 kTrackIconButtonSize,
                 TrackIconColor(state, is_track_hidden, foreground_color),
                 is_track_hidden);
  }
  return toggled;
}

bool Timeline::DrawPinButton(int group_index, Pixel height, bool is_pinned,
                             Pixel hit_offset_x,
                             std::optional<Pixel> hit_width) {
  if (height <= 0.0f) return false;
  const Group& group = timeline_data_.groups[group_index];
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);

  const IconButtonState state = TrackIconButton(
      "##pin", height, is_pinned,
      is_pinned ? kUnpinTrackTooltip : kPinTrackTooltip, foreground_color,
      [this](ImGuiID id, bool hovered) { return HoverFade(id, hovered); },
      hit_offset_x, hit_width, !IsOverlayCloseButtonCapturingInput());

  bool toggled = false;
  if (state.clicked) {
    if (is_pinned) {
      pinned_track_names_.erase(group.name);
    } else {
      pinned_track_names_.insert(group.name);
    }
    toggled = true;
  }

  // The button is only revealed on row hover, unless the track is pinned.
  if (state.hovered || is_pinned || IsTrackRowHovered(group_index)) {
    ScopedBodyLargeFont font_scope;
    DrawPinIcon(ImGui::GetWindowDrawList(), state.center.x, state.center.y,
                kTrackIconButtonSize,
                TrackIconColor(state, is_pinned, foreground_color), is_pinned);
  }
  return toggled;
}

void Timeline::DrawSelectedTimeRanges(Pixel timeline_width,
                                      double px_per_time_unit_val) {
  // We make a copy of the selected time ranges because DrawSelectedTimeRange
  // might modify `selected_time_ranges_` (e.g. by deleting a range), which
  // would invalidate iterators if we were iterating over the original vector.
  // We want to iterate over the ranges as they were at the start of the frame.
  // Note that `selected_time_ranges_` contains only user-created selections
  // (typically very few), not the trace events, so this copy is negligible in
  // terms of memory and performance.
  std::vector<TimeRange> ranges_to_draw = selected_time_ranges_;
  for (size_t i = 0; i < ranges_to_draw.size(); ++i) {
    DrawSelectedTimeRange(ranges_to_draw[i], timeline_width,
                          px_per_time_unit_val,
                          /*show_delete_button=*/true, /*range_index=*/i);
  }

  if (current_selected_time_range_) {
    DrawSelectedTimeRange(*current_selected_time_range_, timeline_width,
                          px_per_time_unit_val, /*show_delete_button=*/false);
  }

  const size_t total_events = timeline_data_.total_events();
  if (selected_event_time_range_enabled_ && selected_event_index_ >= 0 &&
      static_cast<size_t>(selected_event_index_) < total_events) {
    const size_t idx = static_cast<size_t>(selected_event_index_);
    const Microseconds start = timeline_data_.EntryStartUs(idx);
    const Microseconds duration = timeline_data_.EntryTotalUs(idx);
    if (duration > 0.0) {
      const TimeRange event_range(start, start + duration);
      if (absl::c_find(ranges_to_draw, event_range) == ranges_to_draw.end() &&
          (!current_selected_time_range_.has_value() ||
           *current_selected_time_range_ != event_range)) {
        DrawSelectedTimeRange(event_range, timeline_width, px_per_time_unit_val,
                              /*show_delete_button=*/false);
      }
    }
  }
}

bool Timeline::HandleKeyboard() {
  const ImGuiIO& io = ImGui::GetIO();
  bool is_interacting = false;

  // Pan left ('a', or LeftArrow when no event is selected)
  if (ImGui::IsKeyDown(ImGuiKey_A) ||
      (selected_event_index_ == -1 && ImGui::IsKeyDown(ImGuiKey_LeftArrow))) {
    ImGuiKey key =
        ImGui::IsKeyDown(ImGuiKey_A) ? ImGuiKey_A : ImGuiKey_LeftArrow;
    float multiplier = GetSpeedMultiplier(io, key, kShiftPanAccelerateFactor,
                                          navigation_acceleration_enabled_);
    // Pass warn_at_boundary = true so deliberate keyboard panning past the
    // boundary triggers a boundary warning toast notification.
    Pan(-panning_speed_ * io.DeltaTime * multiplier, /*warn_at_boundary=*/true);
    is_interacting = true;
  }
  // Pan right ('d', 'e', or RightArrow when no event is selected)
  if (ImGui::IsKeyDown(ImGuiKey_D) || ImGui::IsKeyDown(ImGuiKey_E) ||
      (selected_event_index_ == -1 && ImGui::IsKeyDown(ImGuiKey_RightArrow))) {
    ImGuiKey key =
        ImGui::IsKeyDown(ImGuiKey_D)
            ? ImGuiKey_D
            : (ImGui::IsKeyDown(ImGuiKey_E) ? ImGuiKey_E : ImGuiKey_RightArrow);
    float multiplier = GetSpeedMultiplier(io, key, kShiftPanAccelerateFactor,
                                          navigation_acceleration_enabled_);
    // Pass warn_at_boundary = true so deliberate keyboard panning past the
    // boundary triggers a boundary warning toast notification.
    Pan(panning_speed_ * io.DeltaTime * multiplier, /*warn_at_boundary=*/true);
    is_interacting = true;
  }

  // Unlike panning and zooming, vertical scrolling does not affect the visible
  // time range, so it doesn't need to pause data requests by setting
  // is_interacting = true.
  // Scroll up
  if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) {
    Scroll(-kScrollSpeed * io.DeltaTime);
  }
  // Scroll down
  if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) {
    Scroll(kScrollSpeed * io.DeltaTime);
  }

  // Zoom in ('w' or ',')
  if (ImGui::IsKeyDown(ImGuiKey_W) || ImGui::IsKeyDown(ImGuiKey_Comma)) {
    ImGuiKey key = ImGui::IsKeyDown(ImGuiKey_W) ? ImGuiKey_W : ImGuiKey_Comma;
    float multiplier = GetSpeedMultiplier(io, key, kShiftZoomAccelerateFactor,
                                          navigation_acceleration_enabled_);
    Zoom(std::exp(-zoom_speed_ * io.DeltaTime * multiplier));
    is_interacting = true;
  }
  // Zoom out ('s' or 'o')
  if (ImGui::IsKeyDown(ImGuiKey_S) || ImGui::IsKeyDown(ImGuiKey_O)) {
    ImGuiKey key = ImGui::IsKeyDown(ImGuiKey_S) ? ImGuiKey_S : ImGuiKey_O;
    float multiplier = GetSpeedMultiplier(io, key, kShiftZoomAccelerateFactor,
                                          navigation_acceleration_enabled_);
    Zoom(std::exp(zoom_speed_ * io.DeltaTime * multiplier));
    is_interacting = true;
  }

  // Cancel selection or resize
  if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
    if (is_selecting_ || time_range_resizing_state_.has_value()) {
      if (is_selecting_) {
        is_selecting_ = false;
      }
      if (time_range_resizing_state_.has_value()) {
        time_range_resizing_state_.reset();
      }

      // Common cancel actions
      is_dragging_ = false;
      current_selected_time_range_.reset();
    }
  }

  // Toggle grid lines ('g')
  if (ImGui::IsKeyPressed(ImGuiKey_G)) {
    show_grid_ = !show_grid_;
    is_interacting = true;
  }

  // Zoom to selection ('f')
  if (ImGui::IsKeyPressed(ImGuiKey_F)) {
    if (selected_event_index_ != -1) {
      ZoomEvent(selected_event_index_);
      is_interacting = true;
    }
  }

  // Reset viewport zoom ('0')
  if (ImGui::IsKeyPressed(ImGuiKey_0)) {
    SetVisibleRange(data_time_range_, /*animate=*/true);
    is_interacting = true;
  }

  // Mark interest range ('m')
  if (ImGui::IsKeyPressed(ImGuiKey_M)) {
    const std::optional<TimeRange> target_range = GetSelectionTimeRange();
    if (target_range.has_value()) {
      auto it = absl::c_find(selected_time_ranges_, *target_range);
      if (it != selected_time_ranges_.end()) {
        selected_time_ranges_.erase(it);
      } else {
        selected_time_ranges_.push_back(*target_range);
      }
      is_interacting = true;
    } else if (!selected_time_ranges_.empty()) {
      // When no event is selected, pressing 'm' clears all marked interest
      // ranges.
      selected_time_ranges_.clear();
      is_interacting = true;
    }
  }

  // Select previous event ('<-' when event selected, or 'Shift+Tab')
  if ((selected_event_index_ != -1 &&
       ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) ||
      (ImGui::IsKeyPressed(ImGuiKey_Tab) && io.KeyShift)) {
    SelectPreviousEvent();
    is_interacting = true;
  }

  // Select next event ('->' when event selected, or 'Tab')
  if ((selected_event_index_ != -1 &&
       ImGui::IsKeyPressed(ImGuiKey_RightArrow)) ||
      (ImGui::IsKeyPressed(ImGuiKey_Tab) && !io.KeyShift)) {
    SelectNextEvent();
    is_interacting = true;
  }

  // Mouse Mode shortcuts
  if (ImGui::IsKeyPressed(ImGuiKey_1)) {
    mouse_mode_ = MouseMode::kSelect;
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_2)) {
    mouse_mode_ = MouseMode::kPan;
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_3)) {
    mouse_mode_ = MouseMode::kZoom;
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_4)) {
    mouse_mode_ = MouseMode::kTiming;
    EmitMouseModeChanged();
  }

  return is_interacting;
}

bool Timeline::HandleWheel() {
  const ImGuiIO& io = ImGui::GetIO();

  if (io.MouseWheel == 0.0f && io.MouseWheelH == 0.0f) {
    return false;
  }

  if (io.KeyCtrl || io.KeySuper) {
    // If the mouse wheel is being used with the control or command key, zoom
    // in or out. Clamp discrete mouse-wheel notches while preserving small
    // trackpad pinch deltas 1:1.
    const float clamped_wheel_delta =
        std::clamp(io.MouseWheel, -kMaxMouseWheelZoomDelta,
                   kMaxMouseWheelZoomDelta);
    const float zoom_factor =
        std::exp(clamped_wheel_delta * mouse_wheel_zoom_speed_);
    Zoom(zoom_factor);
    return true;
  }

  const Pixel horizontal_pan_delta =
      io.KeyShift ? io.MouseWheel : io.MouseWheelH;
  const Pixel vertical_scroll_delta =
      io.KeyShift ? io.MouseWheelH : io.MouseWheel;

  if (horizontal_pan_delta != 0.0f) {
    // Pass warn_at_boundary = false to suppress warning toast notifications
    // caused by unintentional horizontal drift during trackpad or wheel
    // scrolling.
    Pan(horizontal_pan_delta, /*warn_at_boundary=*/false);
  }
  if (vertical_scroll_delta != 0.0f) Scroll(vertical_scroll_delta);

  return true;
}

// Checks if there is a pending request to vertically scroll to a specific
// event, and sets next window scroll to make it visible if it's out of view.
void Timeline::ProcessPendingScroll() {
  // Check if there is a pending request to scroll to an event.
  if (event_index_to_scroll_to_ < 0 ||
      static_cast<size_t>(event_index_to_scroll_to_) >=
          timeline_data_.total_events()) {
    event_index_to_scroll_to_ = -1;
    return;
  }

  const int level = timeline_data_.GetEntryLevelSafe(event_index_to_scroll_to_);
  if (level < 0 ||
      static_cast<size_t>(level) >= visible_level_offsets_.size()) {
    return;
  }

  Pixel y_center = visible_level_offsets_[level];
  Pixel y_top = y_center - kEventHeight * 0.5f;
  Pixel y_bottom = y_center + kEventHeight * 0.5f;
  Pixel window_height = ImGui::GetWindowHeight();
  Pixel current_scroll_y = ImGui::GetScrollY();

  // Default target scroll position is current scroll position.
  Pixel target_scroll_y = current_scroll_y;

  // Check if the event is already fully visible.
  bool is_fully_visible = (y_top >= current_scroll_y) &&
                          (y_bottom <= current_scroll_y + window_height);

  if (is_fully_visible) {
    // Event is fully visible, no need to scroll.
  } else if (y_top < current_scroll_y) {
    // Case A: Event is above the current viewport, scroll up until top is
    // visible.
    target_scroll_y = y_top;
  } else if (y_bottom > current_scroll_y + window_height) {
    // Case B: Event is below the current viewport, scroll down until bottom
    // is visible.
    target_scroll_y = y_bottom - window_height;
  }

  // Ensure scroll value is not negative.
  target_scroll_y = std::max(0.0f, target_scroll_y);

  // Trigger scroll if target position changed.
  if (target_scroll_y != current_scroll_y) {
    ImGui::SetScrollY(target_scroll_y);
    // Request a redraw to ensure the UI updates immediately after scrolling.
    if (redraw_callback_) redraw_callback_();
  }

  // Reset request flag to prevent repeated scrolling.
  event_index_to_scroll_to_ = -1;
}

void Timeline::HandleEventDeselection() {
  if (IsOverlayCloseButtonCapturingInput()) {
    return;
  }
  const bool has_single_selection =
      (selected_event_index_ != -1 || selected_group_index_ != -1);
  const bool has_rectangle_selection =
      (!selected_event_indices_.empty() || !selected_counter_points_.empty());

  // If an event was selected, and the user clicks on an empty area
  // (i.e., not on any event), deselect the event.
  if ((has_single_selection || has_rectangle_selection) &&
      ImGui::IsMouseReleased(0) &&
      ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) &&
      !event_clicked_this_frame_) {
    bool is_click = true;
    if (selection_start_pos_) {
      const float dx = ImGui::GetIO().MousePos.x - selection_start_pos_->x;
      const float dy = ImGui::GetIO().MousePos.y - selection_start_pos_->y;
      const float distance_squared = dx * dx + dy * dy;
      if (distance_squared > kClickDistanceThresholdSquared) {
        is_click = false;
      }
    }
    if (is_click) {
      if (has_single_selection) {
        SetSelectedEventIndex(-1);
        selected_group_index_ = -1;
        selected_counter_index_ = -1;
        selected_counter_bundle_ = -1;

        EventData event_data;
        event_data.try_emplace(kEventSelectedIndex, -1);
        event_data.try_emplace(kEventSelectedName, std::string());
        event_data.try_emplace(kEventSelectedStart, 0.0);
        event_data.try_emplace(kEventSelectedDuration, 0.0);
        event_data.try_emplace(kEventSelectedStartFormatted, std::string());
        event_data.try_emplace(kEventSelectedDurationFormatted, std::string());

        event_callback_(kEventSelected, event_data);
      }

      if (has_rectangle_selection) {
        selected_event_indices_.clear();
        selected_counter_points_.clear();
        CalculateAndEmitMetrics();
      }

      if (redraw_callback_) redraw_callback_();
    }
  }
}

bool Timeline::HandleMouse() {
  if (IsOverlayCloseButtonCapturingInput()) {
    return false;
  }
  const ImRect timeline_area = GetTimelineArea();
  const bool is_mouse_over_timeline =
      ImGui::IsMouseHoveringRect(timeline_area.Min, timeline_area.Max);

  if (time_range_resizing_state_.has_value()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
  } else if (is_mouse_over_timeline) {
    switch (mouse_mode_) {
      case MouseMode::kSelect:
        ImGui::SetMouseCursor(ImGuiMouseCursor_Arrow);
        break;
      case MouseMode::kTiming:
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        break;
      case MouseMode::kPan:
        if (ImGui::IsMouseDown(0)) {
          ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        } else {
          ImGui::SetMouseCursor(ImGuiMouseCursor_Arrow);
        }
        break;
      case MouseMode::kZoom:
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        break;
      default:
        break;
    }
  }

  if (!is_mouse_over_timeline && !is_dragging_) {
    return false;
  }

  if (is_mouse_over_timeline) {
    HandleMouseDown(timeline_area.Min.x);
  }

  if (is_dragging_) {
    HandleMouseDrag(timeline_area.Min.x);
    HandleMouseRelease();
    return true;
  }

  return false;
}

void Timeline::HandleMouseDown(Pixel timeline_origin_x) {
  // ImGui uses 0 to represent the left mouse button, as defined in the
  // ImGuiMouseButton enum. We check if the left mouse button was clicked.
  if (ImGui::IsMouseClicked(0) && !event_clicked_this_frame_) {
    is_dragging_ = true;
    ImGuiIO& io = ImGui::GetIO();
    selection_start_pos_ = io.MousePos;

    // Check if we are starting a resize operation on an existing range.
    const double px_per_time = px_per_time_unit();
    if (px_per_time > 0) {
      for (size_t i = 0; i < selected_time_ranges_.size(); ++i) {
        const auto& range = selected_time_ranges_[i];
        const Pixel x_start =
            TimeToScreenX(range.start(), timeline_origin_x, px_per_time);
        const Pixel x_end =
            TimeToScreenX(range.end(), timeline_origin_x, px_per_time);

        if (std::abs(io.MousePos.x - x_start) <= kSelectionEdgeThreshold) {
          time_range_resizing_state_ = {i, /*is_start_edge=*/true};
          return;
        } else if (std::abs(io.MousePos.x - x_end) <= kSelectionEdgeThreshold) {
          time_range_resizing_state_ = {i, /*is_start_edge=*/false};
          return;
        }
      }
    }

    if (mouse_mode_ == MouseMode::kSelect && !is_selecting_) {
      is_selecting_ = true;
      selection_end_pos_ = io.MousePos;
      selected_event_indices_.clear();
      selected_counter_points_.clear();
    } else if (mouse_mode_ != MouseMode::kSelect) {
      is_selecting_ = io.KeyShift || mouse_mode_ == MouseMode::kTiming;
      if (is_selecting_) {
        const double px_per_time = px_per_time_unit();
        drag_start_time_ =
            PixelToTime(io.MousePos.x - timeline_origin_x, px_per_time);
        current_selected_time_range_ =
            TimeRange(drag_start_time_, drag_start_time_);
      }
    }
  }
}

void Timeline::HandleMouseDrag(Pixel timeline_origin_x) {
  // ImGui uses 0 to represent the left mouse button, as defined in the
  // ImGuiMouseButton enum. We check if the left mouse button was clicked.
  if (ImGui::IsMouseDown(0)) {
    ImGuiIO& io = ImGui::GetIO();
    if (time_range_resizing_state_.has_value() &&
        time_range_resizing_state_->range_index <
            selected_time_ranges_.size()) {
      const double px_per_time = px_per_time_unit();
      Microseconds current_time =
          PixelToTime(io.MousePos.x - timeline_origin_x, px_per_time);

      auto& range =
          selected_time_ranges_[time_range_resizing_state_->range_index];
      Microseconds start = range.start();
      Microseconds end = range.end();

      if (time_range_resizing_state_->is_start_edge) {
        start = current_time;
      } else {
        end = current_time;
      }

      if (start > end) {
        time_range_resizing_state_->is_start_edge =
            !time_range_resizing_state_->is_start_edge;
        std::swap(start, end);
      } else if (start == end) {
        // If they exactly cross over on this pixel, we nudge one by a
        // microscopic amount so that duration doesn't become zero and vanish
        // from rendering. It also breaks the exact symmetry so it doesn't get
        // stuck rendering 0 width.
        end += current_time * 0.000000001;
        if (start > end) {
          time_range_resizing_state_->is_start_edge =
              !time_range_resizing_state_->is_start_edge;
          std::swap(start, end);
        }
      }
      TimeRange new_range(start, end);
      ApplySnapping(new_range);
      range = new_range;
    } else if (is_selecting_) {
      if (mouse_mode_ == MouseMode::kSelect) {
        selection_end_pos_ = io.MousePos;
      } else {
        const double px_per_time = px_per_time_unit();
        Microseconds current_time =
            PixelToTime(io.MousePos.x - timeline_origin_x, px_per_time);
        current_selected_time_range_ =
            TimeRange(std::min(drag_start_time_, current_time),
                      std::max(drag_start_time_, current_time));
        ApplySnapping(*current_selected_time_range_);
      }
    } else if (mouse_mode_ == MouseMode::kZoom) {
      Zoom(std::exp(io.MouseDelta.y * kMouseDragZoomSpeed));
    } else {
      if (!pan_drag_applied_this_frame_) {
        // Pass warn_at_boundary = true so deliberate mouse dragging past the
        // boundary triggers a boundary warning toast notification.
        is_mouse_drag_panning_ = true;
        Pan(-io.MouseDelta.x, /*warn_at_boundary=*/true);
        is_mouse_drag_panning_ = false;
      }
      Scroll(-io.MouseDelta.y);
    }
  }
}

void Timeline::DrawToast(absl::string_view message, float& timer,
                         float base_y_offset) {
  if (timer <= 0.0f) return;

  timer -= ImGui::GetIO().DeltaTime;
  if (redraw_callback_) redraw_callback_();

  const ImGuiViewport* main_viewport = ImGui::GetMainViewport();
  ImDrawList* draw_list = ImGui::GetForegroundDrawList();

  const ImVec2 text_size =
      ImGui::CalcTextSize(message.data(), message.data() + message.size());
  const ImVec2 padding(16.0f, 8.0f);
  const ImVec2 toast_size(text_size.x + padding.x * 2.0f,
                          text_size.y + padding.y * 2.0f);

  const ImVec2 toast_pos(
      main_viewport->Pos.x + (main_viewport->Size.x - toast_size.x) * 0.5f,
      main_viewport->Pos.y + main_viewport->Size.y - toast_size.y -
          base_y_offset);

  // Fade out at the end.
  const float alpha = std::max(0.0f, std::min(1.0f, timer * 2.0f));
  const ImU32 bg_color =
      IM_COL32(32, 33, 36, (int)(230.0f * alpha));  // Dark grey
  const ImU32 text_color = IM_COL32(255, 255, 255, (int)(255.0f * alpha));

  draw_list->AddRectFilled(
      toast_pos, ImVec2(toast_pos.x + toast_size.x, toast_pos.y + toast_size.y),
      bg_color, kToastCornerRounding);
  draw_list->AddText(ImVec2(toast_pos.x + padding.x, toast_pos.y + padding.y),
                     text_color, message.data(),
                     message.data() + message.size());
}

void Timeline::HandleMouseRelease() {
  if (ImGui::IsMouseReleased(0)) {
    is_dragging_ = false;
    is_selecting_ = false;
    time_range_resizing_state_.reset();

    bool is_click = false;
    // The position is invalid when the button was released outside the canvas:
    // that is a cancelled drag, not a click.
    if (selection_start_pos_ && ImGui::IsMousePosValid()) {
      const float dx = ImGui::GetIO().MousePos.x - selection_start_pos_->x;
      const float dy = ImGui::GetIO().MousePos.y - selection_start_pos_->y;
      const float distance_squared = dx * dx + dy * dy;
      if (distance_squared <= kClickDistanceThresholdSquared) {
        is_click = true;
      }
    }

    // If a bookmark was handled (e.g., added via Ctrl+Click), bypass
    // selection or time range additions. This prevents accidentally adding
    // tiny time ranges if the user slightly moved the mouse (within
    // threshold) during the click.
    if (!HandleBookmarkAddition(is_click)) {
      HandleSelectionOrTimeRangeAddition();
      if (redraw_callback_)
        redraw_callback_();  // Trigger redraw to show points
    }

    selection_start_pos_.reset();
    selection_end_pos_.reset();
    current_selected_time_range_.reset();
  } else if (!ImGui::IsMouseDown(0)) {
    // Only called while is_dragging_, so a button that is up without a release
    // transition means the mouse state was cleared (e.g. on window blur):
    // cancel the in-flight interaction without committing it.
    is_dragging_ = false;
    is_selecting_ = false;
    time_range_resizing_state_.reset();
    selection_start_pos_.reset();
    selection_end_pos_.reset();
    current_selected_time_range_.reset();
    if (redraw_callback_) redraw_callback_();
  }
}

bool Timeline::HandleBookmarkAddition(bool is_click) {
  if (bookmarks_enabled_ && is_click &&
      (ImGui::GetIO().KeyCtrl || ImGui::GetIO().KeySuper)) {
    const ImRect timeline_area = GetTimelineArea();
    if (ImGui::IsMouseHoveringRect(timeline_area.Min, timeline_area.Max)) {
      const Microseconds time = PixelToTime(
          ImGui::GetMousePos().x - timeline_area.Min.x, px_per_time_unit());
      AddBookmark(time);
      return true;
    }
  }
  return false;
}

bool Timeline::HandleSelectionOrTimeRangeAddition() {
  if (mouse_mode_ == MouseMode::kSelect && selection_start_pos_ &&
      selection_end_pos_) {
    const float dx = selection_end_pos_->x - selection_start_pos_->x;
    const float dy = selection_end_pos_->y - selection_start_pos_->y;
    const float distance_squared = dx * dx + dy * dy;
    if (distance_squared > kClickDistanceThresholdSquared) {
      ImRect selection_rect =
          ImRect(std::min(selection_start_pos_->x, selection_end_pos_->x),
                 std::min(selection_start_pos_->y, selection_end_pos_->y),
                 std::max(selection_start_pos_->x, selection_end_pos_->x),
                 std::max(selection_start_pos_->y, selection_end_pos_->y));
      FindSelectedEvents(selection_rect);
      CalculateAndEmitMetrics();
      if (redraw_callback_)
        redraw_callback_();  // Trigger redraw to show points
      return true;
    } else if (!event_clicked_this_frame_) {
      // Simple click in Select mode clears rectangle selection in UI.
      CalculateAndEmitMetrics();
    }
  } else if (current_selected_time_range_ &&
             current_selected_time_range_->duration() > 0) {
    selected_time_ranges_.push_back(*current_selected_time_range_);
    if (!event_tooltip_enabled_ && event_callback_) {
      const Microseconds start_us = current_selected_time_range_->start();
      const Microseconds dur_us = current_selected_time_range_->duration();
      const std::string json = absl::StrFormat(
          R"({"selectionStartUs":%.1f,"selectionExtentUs":%.1f})", start_us,
          dur_us);
      EventData event_data;
      event_data.try_emplace(kEventsSelectedData, json);
      PopulateMultiSelectionScheduleDetails(start_us, dur_us, event_data);
      event_callback_(kEventsSelected, event_data);
    }
    return true;
  }
  return false;
}

ImRect Timeline::GetTimelineArea() const {
  const ImVec2 window_pos = ImGui::GetWindowPos();
  const ImVec2 content_min = ImGui::GetWindowContentRegionMin();
  const Pixel start_x = window_pos.x + content_min.x + effective_label_width_;
  const Pixel start_y = window_pos.y + content_min.y;

  const Pixel end_x = start_x + current_timeline_width_;
  const Pixel end_y = window_pos.y + ImGui::GetWindowHeight();

  return {start_x, start_y, end_x, end_y};
}

TimeRange Timeline::ComputeFetchRange(const TimeRange& visible_range) const {
  TimeRange fetch = visible_range.Scale(kFetchRatio);
  if (fetch.duration() < kMinFetchDurationMicros) {
    const Microseconds center = fetch.center();
    fetch = {center - kMinFetchDurationMicros / 2.0,
             center + kMinFetchDurationMicros / 2.0};
  }
  ConstrainTimeRange(fetch);
  return fetch;
}

void Timeline::InitializeLastFetchRequestRange(const TimeRange& visible_range) {
  last_fetch_request_range_ = ComputeFetchRange(visible_range);
  ClearRefetchTrackingState();
}

void Timeline::ForEachActiveTrackForFetch(
    bool include_vertical_margin,
    absl::FunctionRef<bool(std::pair<ProcessId, ThreadId>)> on_track) const {
  if (timeline_data_.groups.empty()) {
    return;
  }

  const Pixel win_h = std::max(last_tracks_window_height_, 600.0f);
  const Pixel margin = include_vertical_margin ? win_h : 0.0f;
  const Pixel min_y = std::max(0.0f, last_scroll_y_ - margin);
  const Pixel max_y = last_scroll_y_ + win_h + margin;

  bool any_emitted = false;
  auto visit_group_tracks = [&](size_t group_idx) -> bool {
    const Group& g = timeline_data_.groups[group_idx];
    if (!g.has_children) {
      if ((g.nesting_level == kThreadNestingLevel ||
           g.nesting_level == kSubTrackNestingLevel) &&
          g.type == Group::Type::kFlame) {
        any_emitted = true;
        return on_track({g.pid, g.tid});
      }
      return true;
    }
    // When a sub-track container at kThreadNestingLevel (e.g., "TEC Tracks") is
    // collapsed inside an expanded process, its preview row renders across all
    // child sub-track levels while the children themselves are marked
    // group_visible_ == false. Include its leaf flame descendants so the
    // collapsed preview stays populated after zooming in.
    if (g.nesting_level == kThreadNestingLevel && !g.expanded) {
      for (size_t j = group_idx + 1;
           j < timeline_data_.groups.size() &&
           timeline_data_.groups[j].nesting_level > g.nesting_level;
           ++j) {
        const Group& child = timeline_data_.groups[j];
        if (!child.has_children && child.type == Group::Type::kFlame) {
          any_emitted = true;
          if (!on_track({child.pid, child.tid})) {
            return false;
          }
        }
      }
    }
    return true;
  };

  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    if (i < group_visible_.size() && !group_visible_[i]) {
      continue;
    }
    const Group& g = timeline_data_.groups[i];
    const Pixel top = GetGroupTop(&g);
    const Pixel bottom = GetGroupBottom(&g);
    if (bottom < min_y || top > max_y) {
      continue;
    }
    if (!visit_group_tracks(i)) {
      return;
    }
  }

  // Fallback: if no expanded thread tracks were in the vertical window, include
  // all currently expanded visible process tracks so zoomed-in fetches are
  // never empty when at least one visible process is expanded.
  if (!any_emitted) {
    absl::flat_hash_set<ProcessId> any_expanded_pids;
    for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
      if (i < group_visible_.size() && !group_visible_[i]) {
        continue;
      }
      const Group& g = timeline_data_.groups[i];
      if (g.nesting_level == kProcessNestingLevel && g.expanded) {
        any_expanded_pids.insert(g.pid);
      }
    }
    for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
      if (i < group_visible_.size() && !group_visible_[i]) {
        continue;
      }
      const Group& g = timeline_data_.groups[i];
      if (any_expanded_pids.contains(g.pid) && !visit_group_tracks(i)) {
        return;
      }
    }
  }
}

absl::flat_hash_set<std::pair<ProcessId, ThreadId>>
Timeline::ComputeActiveTracksForFetch(bool include_vertical_margin) const {
  absl::flat_hash_set<std::pair<ProcessId, ThreadId>> active;
  ForEachActiveTrackForFetch(include_vertical_margin,
                             [&active](std::pair<ProcessId, ThreadId> track) {
                               active.insert(track);
                               return true;
                             });
  return active;
}

bool Timeline::HasUnloadedVisibleTrackNotIn(
    const absl::flat_hash_set<std::pair<ProcessId, ThreadId>>& ignored) const {
  if (!has_active_track_filter_ || is_full_overview_data_ ||
      timeline_data_.groups.empty()) {
    return false;
  }
  bool found = false;
  ForEachActiveTrackForFetch(
      /*include_vertical_margin=*/false,
      [&](std::pair<ProcessId, ThreadId> track) {
        if (!loaded_active_tracks_.contains(track) &&
            !ignored.contains(track)) {
          found = true;
          return false;
        }
        return true;
      });
  return found;
}

bool Timeline::HasUnloadedVisibleExpandedTracks() const {
  return HasUnloadedVisibleTrackNotIn({});
}

absl::flat_hash_set<std::pair<ProcessId, ThreadId>>
Timeline::ComputeUnloadedVisibleTracks() const {
  absl::flat_hash_set<std::pair<ProcessId, ThreadId>> unloaded;
  if (!has_active_track_filter_ || is_full_overview_data_ ||
      timeline_data_.groups.empty()) {
    return unloaded;
  }
  ForEachActiveTrackForFetch(
      /*include_vertical_margin=*/false,
      [&](std::pair<ProcessId, ThreadId> track) {
        if (!loaded_active_tracks_.contains(track)) {
          unloaded.insert(track);
        }
        return true;
      });
  return unloaded;
}

bool Timeline::IsVisibleRangeSettled() const {
  const TimeRange& current = visible_range();
  const TimeRange& target = visible_range_target();
  const Microseconds tol =
      0.05 * std::max(target.duration(), kMinDurationMicros);
  return std::abs(current.start() - target.start()) <= tol &&
         std::abs(current.end() - target.end()) <= tol;
}

bool Timeline::CanRestoreSavedFullOverview() const {
  return (!is_full_overview_data_ || stash_full_overview_on_next_update_) &&
         (saved_full_overview_.has_value() || is_full_overview_data_) &&
         data_time_range_.duration() > 0;
}

bool Timeline::ShouldRestoreSavedFullOverviewForTarget() const {
  if (!CanRestoreSavedFullOverview()) {
    return false;
  }
  const TimeRange fetch = ComputeFetchRange(visible_range_target());
  return fetch.duration() >= 0.9 * data_time_range_.duration();
}

void Timeline::MaybeRequestData() {
  const TimeRange current_visible = visible_range_target();
  const TimeRange fetch = ComputeFetchRange(current_visible);

  if (CanRestoreSavedFullOverview() &&
      fetch.duration() >= 0.9 * data_time_range_.duration()) {
    RestoreSavedFullOverview();
    return;
  }

  if (last_failed_fetch_.has_value()) {
    if (last_failed_fetch_->range != fetch ||
        HasUnloadedVisibleTrackNotIn(
            last_failed_fetch_->unloaded_visible_tracks)) {
      last_failed_fetch_.reset();
    } else {
      return;
    }
  }

  // Don't interrupt an initial/external load or refetch if the entire trace is
  // already loaded at full resolution in memory. An in-flight viewport refetch
  // may still be superseded below when the target viewport moves outside or
  // zooms past its requested range.
  if ((is_incremental_loading_ && !is_refetch_in_flight_) ||
      (full_trace_loaded_ && !is_compacted_)) {
    return;
  }

  // Hosts whose backend always returns the full dataset opt out entirely.
  if (!incremental_fetch_enabled_) return;

  // Keep the full overview intact while the viewport stays at its auto-capped
  // initial streaming window so long traces do not trigger an unprompted
  // refetch immediately after initial load completes.
  if (initial_auto_visible_range_.has_value()) {
    if (current_visible == *initial_auto_visible_range_) {
      return;
    }
    initial_auto_visible_range_.reset();
  }

  // We have several ranges of interest for incremental loading:
  //
  // |-----------data_time_range_---------|                  Full trace duration
  //     |---------fetch----------|         Amount to fetch on load (viewport*3)
  //         |----preserve----|               Buffer to keep loaded (viewport*2)
  //             |viewport|              aka current_visible: On-screen viewport
  //
  // If 'preserve' isn't contained in 'last_fetch_request_range_', or resolution
  // is too coarse, a new load of 'fetch' range is triggered.
  // - last_fetch_request_range_: The time range covered by data currently
  // loaded.
  TimeRange preserve = current_visible.Scale(kPreserveRatio);
  ConstrainTimeRange(preserve);

  // Refetch data if user zoomed in significantly, making resolution too coarse.
  // We use last_fetch_request_range_ here because it reflects the density of
  // the data we hold (asked for), whereas fetched_data_time_range_ might be
  // smaller/sparse depending on actual event content.
  const bool zoomed_in_too_much =
      (last_fetch_request_range_.duration() / fetch.duration() >
       kRefetchZoomRatio);
  const bool needs_full_resolution_window =
      !is_refetch_in_flight_ && is_compacted_ && !window_at_full_resolution_ &&
      data_time_range_.duration() > 0 &&
      fetch.duration() <= 0.85 * data_time_range_.duration();
  const bool has_unloaded_visible_tracks =
      !is_refetch_in_flight_ && HasUnloadedVisibleExpandedTracks();

  // Utilize the last fetch request range as a guard to prevent redundant
  // fetches only if we don't need higher resolution data.
  //
  // If `last_fetch_request_range_` contains `preserve`, it means we've already
  // successfully requested a superset of the required data.
  // EXCEPT IF `zoomed_in_too_much` is true: in that case, even if we have the
  // range, the data density might be too low, so we MUST refetch to get
  // higher-resolution data.
  if (!zoomed_in_too_much && !needs_full_resolution_window &&
      !has_unloaded_visible_tracks &&
      last_fetch_request_range_.Contains(preserve)) {
    return;
  }

  if (data_time_range_.duration() > 0 &&
      fetch.duration() < 0.9 * data_time_range_.duration()) {
    PrepareForFilteredRefetch();
  } else {
    PrepareForUnfilteredRefetch();
  }

  EventData event_data;
  event_data.try_emplace(kFetchDataStart, MicrosToMillis(fetch.start()));
  event_data.try_emplace(kFetchDataEnd, MicrosToMillis(fetch.end()));

  // Update last_fetch_request_range_ and is_incremental_loading_ BEFORE
  // invoking event_callback_ so synchronous callbacks that call
  // SetTimelineData / set_fetched_data_time_range / set_is_incremental_loading
  // are not overwritten afterward.
  last_fetch_request_range_ = fetch;
  is_incremental_loading_ = true;
  is_refetch_in_flight_ = true;

  event_callback_(kFetchData, event_data);
}

void Timeline::SetSearchQuery(absl::string_view query) {
  const std::string new_query_lower = absl::AsciiStrToLower(query);
  if (search_query_lower_ == new_query_lower) {
    if (redraw_callback_) redraw_callback_();
    return;
  }
  search_query_lower_ = new_query_lower;
  pending_navigation_event_id_.reset();
  search_results_.clear();
  matching_event_indices_.clear();
  current_search_result_index_ = -1;

  if (query.empty()) {
    if (redraw_callback_) redraw_callback_();
    return;
  }

  RecomputeSearchResults();
}

void Timeline::AppendLocalSearchResult(int index, int level, const Group* group,
                                       absl::string_view name) {
  const EventId event_id = GetEventIdFromData(timeline_data_, index);
  const Microseconds start_time = timeline_data_.EntryStartUs(index);
  const Microseconds total_time = timeline_data_.EntryTotalUs(index);
  const ProcessId pid = (group != nullptr) ? group->pid : 0;
  const ThreadId tid = (group != nullptr) ? group->tid : 0;
  search_results_.push_back(SearchResult{.event_id = event_id,
                                         .level = level,
                                         .start_time = start_time,
                                         .duration = total_time,
                                         .pid = pid,
                                         .tid = tid,
                                         .name = std::string(name),
                                         .loaded_index = index});
  matching_event_indices_.insert(index);
}

void Timeline::ScanLocalSearchResults(bool skip_prefix_matches) {
  auto try_append = [&](int idx, int level, const Group* group) {
    if (skip_prefix_matches && matching_event_indices_.contains(idx)) {
      return;
    }
    const absl::string_view name = GetEventName(group, idx);
    if (skip_prefix_matches &&
        absl::StartsWithIgnoreCase(name, search_query_lower_)) {
      return;
    }
    if (!MatchesSearchQuery(timeline_data_, idx, search_query_lower_, name)) {
      return;
    }
    if (level < 0) {
      level = timeline_data_.GetEntryLevelSafe(idx);
      group = timeline_data_.FindGroupForLevel(level);
    }
    AppendLocalSearchResult(idx, level, group, name);
  };

  if (timeline_data_.HasContiguousLevelOrder()) {
    const int num_levels = timeline_data_.total_levels();
    for (int level = 0; level < num_levels; ++level) {
      const Group* const group = timeline_data_.FindGroupForLevel(level);
      const auto [begin, end] = timeline_data_.LevelEventRange(level);
      for (size_t idx = begin; idx < end; ++idx) {
        try_append(static_cast<int>(idx), level, group);
      }
    }
    return;
  }

  const int num_entries = GetEntryCount();
  for (int i = 0; i < num_entries; ++i) {
    try_append(i, /*level=*/-1, /*group=*/nullptr);
  }
}

void Timeline::RecomputeSearchResults() {
  matching_event_indices_.reserve(static_cast<size_t>(GetEntryCount()));
  ScanLocalSearchResults(/*skip_prefix_matches=*/false);

  // Sort results horizontally by track hierarchy and start time.
  absl::c_sort(search_results_,
               [](const SearchResult& a, const SearchResult& b) {
                 if (a.level != b.level) {
                   return a.level < b.level;
                 }
                 if (LessTimestampNaNLast(a.start_time, b.start_time)) {
                   return true;
                 }
                 if (LessTimestampNaNLast(b.start_time, a.start_time)) {
                   return false;
                 }
                 return a.loaded_index < b.loaded_index;
               });

  if (redraw_callback_) redraw_callback_();
}

void Timeline::SetSearchResults(const ParsedTraceEvents& search_results) {
  const bool navigation_active = (current_search_result_index_ >= 0);

  search_results_.clear();
  matching_event_indices_.clear();
  current_search_result_index_ = -1;

  if (search_query_lower_.empty()) {
    if (redraw_callback_) redraw_callback_();
    return;
  }

  absl::flat_hash_set<EventId> wanted_ids;
  absl::flat_hash_set<FallbackKey> wanted_keys;
  if (!search_results.flame_events.empty()) {
    wanted_ids.reserve(search_results.flame_events.size());
    wanted_keys.reserve(search_results.flame_events.size());
    for (const TraceEvent& event : search_results.flame_events) {
      if (IsSearchableFlameEvent(event)) {
        wanted_ids.insert(GetEffectiveEventId(event));
        wanted_keys.insert(std::make_tuple(event.pid, event.tid,
                                           absl::string_view(event.name)));
      }
    }
  }

  absl::flat_hash_map<EventId, int> event_id_to_loaded_index;
  const int num_entries = GetEntryCount();
  matching_event_indices_.reserve(static_cast<size_t>(num_entries));
  if (!wanted_ids.empty() && !timeline_data_.entry_event_ids.empty()) {
    event_id_to_loaded_index.reserve(wanted_ids.size());
    for (size_t i = 0; i < timeline_data_.entry_event_ids.size(); ++i) {
      const EventId ev_id = timeline_data_.entry_event_ids[i];
      if (wanted_ids.contains(ev_id)) {
        event_id_to_loaded_index.try_emplace(ev_id, static_cast<int>(i));
      }
    }
  }

  std::optional<FallbackMap> lazy_loaded_events;

  for (const TraceEvent& event : search_results.flame_events) {
    if (!IsSearchableFlameEvent(event)) {
      continue;
    }
    const EventId computed_event_id = GetEffectiveEventId(event);
    int level = -1;
    EventId event_id = computed_event_id;
    int loaded_index = -1;
    if (const auto it = event_id_to_loaded_index.find(computed_event_id);
        it != event_id_to_loaded_index.end()) {
      loaded_index = it->second;
      level = timeline_data_.GetEntryLevelSafe(loaded_index);
    } else {
      if (!lazy_loaded_events.has_value()) {
        lazy_loaded_events = BuildFallbackMap(timeline_data_, wanted_keys);
      }
      loaded_index = FindFallbackMatchedIndex(
          *lazy_loaded_events, timeline_data_, event.pid, event.tid, event.name,
          event.ts, event.dur);
      if (loaded_index != -1) {
        event_id = GetEventIdFromData(timeline_data_, loaded_index);
        level = timeline_data_.GetEntryLevelSafe(loaded_index);
      }
    }

    search_results_.push_back(SearchResult{.event_id = event_id,
                                           .level = level,
                                           .start_time = event.ts,
                                           .duration = event.dur,
                                           .pid = event.pid,
                                           .tid = event.tid,
                                           .name = event.name,
                                           .loaded_index = loaded_index});
    if (loaded_index != -1) {
      matching_event_indices_.insert(loaded_index);
    }
  }

  // Merge local loaded events that match by substring or event arguments, which
  // backend prefix search does not return.
  ScanLocalSearchResults(/*skip_prefix_matches=*/true);

  if (search_results_.empty()) {
    if (redraw_callback_) redraw_callback_();
    return;
  }

  absl::flat_hash_map<ProcessId, uint32_t> process_sort_indices =
      GetProcessSortIndices(search_results);
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, uint32_t>
      thread_sort_indices;
  for (const TraceEvent& event : search_results.flame_events) {
    if (event.ph == Phase::kMetadata && event.name == kThreadSortIndex) {
      if (const auto it = event.args.find(kSortIndex); it != event.args.end()) {
        double sort_index_double;
        if (absl::SimpleAtod(it->second, &sort_index_double)) {
          thread_sort_indices[{event.pid, event.tid}] =
              static_cast<uint32_t>(sort_index_double);
        }
      }
    }
  }

  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, int> pid_tid_to_min_level;
  for (const auto& grp : timeline_data_.groups) {
    if (grp.nesting_level == kProcessNestingLevel ||
        grp.type == Group::Type::kCounter) {
      continue;
    }
    if (grp.pid != 0 || grp.tid != 0) {
      auto [it, inserted] =
          pid_tid_to_min_level.try_emplace({grp.pid, grp.tid}, grp.start_level);
      if (grp.start_level < it->second) {
        it->second = grp.start_level;
      }
    }
  }
  for (const auto& res : search_results_) {
    if (res.level != -1) {
      auto [it, inserted] =
          pid_tid_to_min_level.try_emplace({res.pid, res.tid}, res.level);
      if (res.level < it->second) {
        it->second = res.level;
      }
    }
  }

  absl::c_sort(
      search_results_, [&](const SearchResult& a, const SearchResult& b) {
        if (a.pid != b.pid) {
          const auto it_a = process_sort_indices.find(a.pid);
          uint32_t sort_index_a = (it_a != process_sort_indices.end())
                                      ? it_a->second
                                      : std::numeric_limits<uint32_t>::max();
          const auto it_b = process_sort_indices.find(b.pid);
          uint32_t sort_index_b = (it_b != process_sort_indices.end())
                                      ? it_b->second
                                      : std::numeric_limits<uint32_t>::max();
          if (sort_index_a != sort_index_b) {
            return sort_index_a < sort_index_b;
          }
          return a.pid < b.pid;
        }

        if (a.tid != b.tid) {
          int min_level_a = -1;
          if (const auto it_min_a = pid_tid_to_min_level.find({a.pid, a.tid});
              it_min_a != pid_tid_to_min_level.end()) {
            min_level_a = it_min_a->second;
          }
          int min_level_b = -1;
          if (const auto it_min_b = pid_tid_to_min_level.find({b.pid, b.tid});
              it_min_b != pid_tid_to_min_level.end()) {
            min_level_b = it_min_b->second;
          }

          if (min_level_a != -1 && min_level_b != -1) {
            if (min_level_a != min_level_b) {
              return min_level_a < min_level_b;
            }
          }

          uint32_t thread_sort_a = std::numeric_limits<uint32_t>::max();
          if (const auto it_thread_a = thread_sort_indices.find({a.pid, a.tid});
              it_thread_a != thread_sort_indices.end()) {
            thread_sort_a = it_thread_a->second;
          }
          uint32_t thread_sort_b = std::numeric_limits<uint32_t>::max();
          if (const auto it_thread_b = thread_sort_indices.find({b.pid, b.tid});
              it_thread_b != thread_sort_indices.end()) {
            thread_sort_b = it_thread_b->second;
          }

          if (thread_sort_a != thread_sort_b) {
            return thread_sort_a < thread_sort_b;
          }
          return a.tid < b.tid;
        }

        int effective_level_a = a.level;
        if (effective_level_a == -1) {
          const auto it_min = pid_tid_to_min_level.find({a.pid, a.tid});
          effective_level_a =
              (it_min != pid_tid_to_min_level.end()) ? it_min->second : 0;
        }
        int effective_level_b = b.level;
        if (effective_level_b == -1) {
          const auto it_min = pid_tid_to_min_level.find({b.pid, b.tid});
          effective_level_b =
              (it_min != pid_tid_to_min_level.end()) ? it_min->second : 0;
        }
        if (effective_level_a != effective_level_b) {
          return effective_level_a < effective_level_b;
        }
        return LessTimestampNaNLast(a.start_time, b.start_time);
      });

  if (navigation_active) {
    current_search_result_index_ = 0;
    NavigateToSearchResult(search_results_[0]);
  }

  if (redraw_callback_) redraw_callback_();
}

void Timeline::NavigateToSearchResult(const SearchResult& result) {
  if (result.loaded_index != -1) {
    ZoomEvent(result.loaded_index);
  } else {
    pending_navigation_event_id_ = result.event_id;
    const Microseconds start = result.start_time;
    const Microseconds event_duration = result.duration;
    const Microseconds duration =
        std::max(kEventNavigationMinDurationMicros,
                 std::min(event_duration * kEventNavigationZoomFactor,
                          kEventNavigationMaxDurationMicros));
    const Microseconds center = start + event_duration / 2.0;
    TimeRange new_range = {center - duration / 2.0, center + duration / 2.0};
    ConstrainTimeRange(new_range);
    SetVisibleRange(new_range, /*animate=*/true);
  }
}

void Timeline::NavigateToNextSearchResult() {
  if (search_results_.empty()) return;
  current_search_result_index_++;
  if (current_search_result_index_ >= search_results_.size()) {
    current_search_result_index_ = 0;
  }
  NavigateToSearchResult(search_results_[current_search_result_index_]);
  if (redraw_callback_) redraw_callback_();
}

void Timeline::NavigateToPrevSearchResult() {
  if (search_results_.empty()) return;
  current_search_result_index_--;
  if (current_search_result_index_ < 0) {
    current_search_result_index_ = search_results_.size() - 1;
  }
  NavigateToSearchResult(search_results_[current_search_result_index_]);
  if (redraw_callback_) redraw_callback_();
}

void Timeline::FindSelectedEvents(const ImRect& selection_rect) {
  const size_t total_events = timeline_data_.total_events();
  selected_event_indices_.clear();
  selected_event_indices_.reserve(total_events);
  selected_counter_points_.clear();
  SetSelectedEventIndex(-1);
  selected_group_index_ = -1;
  selected_counter_index_ = -1;
  selected_counter_bundle_ = -1;

  const ImRect timeline_area = GetTimelineArea();
  const Pixel screen_x_offset = timeline_area.Min.x;
  const double px_per_time = px_per_time_unit();

  for (size_t group_index = 0; group_index < timeline_data_.groups.size();
       ++group_index) {
    const auto& group = timeline_data_.groups[group_index];
    if (!group.expanded) continue;

    if (group.type == Group::Type::kFlame) {
      const int start_level = std::max(0, group.start_level);
      const int end_level =
          std::min(GetNextGroupStartLevel(timeline_data_, group_index),
                   timeline_data_.total_levels());

      for (int level = start_level; level < end_level; ++level) {
        const Pixel y_top = tracks_start_screen_pos_.y +
                            visible_level_offsets_[level] - kEventHeight * 0.5f;
        const Pixel y_bottom = y_top + kEventHeight;

        if (y_bottom < selection_rect.Min.y || y_top > selection_rect.Max.y) {
          continue;
        }

        Microseconds selection_start_time =
            PixelToTime(selection_rect.Min.x - screen_x_offset, px_per_time);
        Microseconds selection_end_time =
            PixelToTime(selection_rect.Max.x - screen_x_offset, px_per_time);

        const LevelEventsView events = timeline_data_.LevelEvents(level);
        if (events.empty()) continue;
        const size_t first = FindFirstVisibleEventIndex(
            level, events, selection_start_time, /*include_equal=*/false);

        for (size_t k = first; k < events.size(); ++k) {
          const int event_index = events[k];
          if (event_index < 0 ||
              static_cast<size_t>(event_index) >= total_events) {
            continue;
          }
          const Microseconds start = timeline_data_.EntryStartUs(event_index);
          if (start > selection_end_time) {
            break;
          }

          const Microseconds end =
              start + ClampNonNegativeDuration(
                          timeline_data_.EntryTotalUs(event_index));
          if (end <= selection_start_time) {
            continue;
          }

          const Pixel left = TimeToScreenX(start, screen_x_offset, px_per_time);
          Pixel right = TimeToScreenX(end, screen_x_offset, px_per_time);
          right = std::max(right, left + kEventMinimumDrawWidth);

          if (right < selection_rect.Min.x || left > selection_rect.Max.x) {
            continue;
          }

          selected_event_indices_.insert(event_index);
        }
      }
    } else if (group.type == Group::Type::kCounter) {
      Pixel y_top = tracks_start_screen_pos_.y + group_offsets_[group_index];
      Pixel group_height = kCounterTrackHeight;
      Pixel y_bottom = y_top + group_height;

      if (y_bottom < selection_rect.Min.y || y_top > selection_rect.Max.y) {
        continue;
      }

      const auto it =
          timeline_data_.counter_data_by_group_index.find(group_index);
      if (it == timeline_data_.counter_data_by_group_index.end()) continue;
      const auto& counter_data = it->second;

      const double value_range =
          counter_data.max_value - counter_data.min_value;
      const float y_ratio = value_range > 0 ? group_height / value_range : 0.0f;

      Microseconds selection_start_time =
          PixelToTime(selection_rect.Min.x - screen_x_offset, px_per_time);
      Microseconds selection_end_time =
          PixelToTime(selection_rect.Max.x - screen_x_offset, px_per_time);

      auto it_start =
          std::lower_bound(counter_data.timestamps.begin(),
                           counter_data.timestamps.end(), selection_start_time);
      auto it_end =
          std::upper_bound(counter_data.timestamps.begin(),
                           counter_data.timestamps.end(), selection_end_time);

      for (auto it = it_start; it != it_end; ++it) {
        size_t i = std::distance(counter_data.timestamps.begin(), it);
        double val = counter_data.values[i];

        Pixel x = TimeToScreenX(*it, screen_x_offset, px_per_time);
        const Pixel y = ComputeCounterValueY(val, counter_data.min_value, y_top,
                                             group_height, y_ratio);

        if (selection_rect.Contains(ImVec2(x, y))) {
          selected_counter_points_.push_back({group_index, i});
        }
      }
      if (!event_tooltip_enabled_ &&
          selection_end_time > selection_start_time &&
          !counter_data.timestamps.empty()) {
        auto it_active = std::upper_bound(counter_data.timestamps.begin(),
                                          counter_data.timestamps.end(),
                                          selection_start_time);
        size_t first_idx =
            (it_active == counter_data.timestamps.begin())
                ? 0
                : static_cast<size_t>(std::distance(
                      counter_data.timestamps.begin(), std::prev(it_active)));
        const Microseconds schedule_end = GetScheduleEndBundle();
        for (size_t i = first_idx; i < counter_data.timestamps.size() &&
                                   i < counter_data.values.size();
             ++i) {
          const Microseconds seg_start = counter_data.timestamps[i];
          if (seg_start > selection_end_time) break;
          const Microseconds seg_end =
              (i + 1 < counter_data.timestamps.size())
                  ? counter_data.timestamps[i + 1]
                  : std::max(seg_start + 1.0, schedule_end);
          if (seg_end <= selection_start_time) continue;
          const std::pair<int, int> pt(static_cast<int>(group_index),
                                       static_cast<int>(i));
          if (!absl::c_linear_search(selected_counter_points_, pt)) {
            selected_counter_points_.push_back(pt);
          }
        }
      }
    }
  }
}

void Timeline::CalculateAndEmitMetrics() {
  if (selected_event_indices_.empty() && selected_counter_points_.empty()) {
    event_callback_(kEventsSelected, EventData());
    return;
  }

  Microseconds selection_start_us = 0;
  Microseconds selection_extent_us = 0;
  if (selection_start_pos_ && selection_end_pos_ &&
      visible_range_->duration() > 0) {
    ImRect timeline_area = GetTimelineArea();
    double px_per_time = current_timeline_width_ / visible_range_->duration();
    Microseconds start_us =
        PixelToTime(std::min(selection_start_pos_->x, selection_end_pos_->x) -
                        timeline_area.Min.x,
                    px_per_time);
    Microseconds end_us =
        PixelToTime(std::max(selection_start_pos_->x, selection_end_pos_->x) -
                        timeline_area.Min.x,
                    px_per_time);
    selection_start_us = start_us;
    selection_extent_us = end_us - start_us;
  }

  std::string json =
      absl::StrFormat(R"({"selectionStartUs":%.1f,"selectionExtentUs":%.1f)",
                      selection_start_us, selection_extent_us);

  if (!selected_event_indices_.empty()) {
    bool include_metrics = true;
    if (include_metrics) {
      struct Metrics {
        int event_index = -1;
        Microseconds start_us = 0;
        Microseconds duration_us = 0;
        int count = 0;
        Microseconds wall_time = 0;
        Microseconds self_time = 0;
      };

      absl::flat_hash_map<absl::string_view, Metrics> aggregated_metrics;

      selected_event_indices_.ForEachSetBit([&](int event_index) {
        const absl::string_view name = GetEventName(event_index);
        const Microseconds wall = timeline_data_.EntryTotalUs(event_index);
        const Microseconds self = timeline_data_.GetEntrySelfTime(event_index);
        Metrics& m = aggregated_metrics[name];
        if (m.count == 0) {
          m.event_index = event_index;
          m.start_us = timeline_data_.EntryStartUs(event_index);
          m.duration_us = wall;
        }
        ++m.count;
        m.wall_time += wall;
        m.self_time += self;
      });

      std::string metrics_json = "[";
      bool first = true;
      for (const auto& [name, metrics] : aggregated_metrics) {
        if (!first) absl::StrAppend(&metrics_json, ",");
        first = false;
        absl::StrAppendFormat(
            &metrics_json,
            R"({"name":"%s","eventIndex":%d,"startUs":%.1f,"durationUs":%.1f,"count":%d,"wallTimeUs":%.1f,"selfTimeUs":%.1f,"avgWallDurationUs":%.1f})",
            JsonEscapeString(name), metrics.event_index, metrics.start_us,
            metrics.duration_us, metrics.count, metrics.wall_time,
            metrics.self_time, metrics.wall_time / metrics.count);
      }
      absl::StrAppend(&metrics_json, "]");

      absl::StrAppend(&json, R"(,"metrics":)", metrics_json);
    }
  }

  if (!selected_counter_points_.empty()) {
    std::string counters_json = "[";
    bool first = true;
    for (const auto& [group_index, point_index] : selected_counter_points_) {
      const auto& group = timeline_data_.groups[group_index];
      const auto it =
          timeline_data_.counter_data_by_group_index.find(group_index);
      if (it == timeline_data_.counter_data_by_group_index.end()) continue;
      const auto& counter_data = it->second;

      Microseconds ts = counter_data.timestamps[point_index];
      double val = counter_data.values[point_index];

      if (!first) absl::StrAppend(&counters_json, ",");
      first = false;
      absl::StrAppendFormat(
          &counters_json,
          R"({"counter":"%s","series":"%s","time":%.1f,"value":%.1f})",
          JsonEscapeString(group.name),
          JsonEscapeString(counter_data.event_stats), ts, val);
    }
    absl::StrAppend(&counters_json, "]");

    absl::StrAppend(&json, R"(,"counters":)", counters_json);
  }

  absl::StrAppend(&json, "}");

  EventData event_data;
  event_data.try_emplace(kEventsSelectedData, json);

  if (!event_tooltip_enabled_) {
    PopulateMultiSelectionScheduleDetails(selection_start_us,
                                          selection_extent_us, event_data);
  }

  event_callback_(kEventsSelected, event_data);
}

void Timeline::DrawSelectionRectangle() {
  if (mouse_mode_ != MouseMode::kSelect || !is_selecting_ ||
      !selection_start_pos_ || !selection_end_pos_) {
    return;
  }

  ImDrawList* draw_list = ImGui::GetForegroundDrawList();
  const ImU32 color = IM_COL32(0, 120, 215, 64);
  const ImU32 border_color = IM_COL32(0, 120, 215, 255);

  ImRect rect =
      ImRect(std::min(selection_start_pos_->x, selection_end_pos_->x),
             std::min(selection_start_pos_->y, selection_end_pos_->y),
             std::max(selection_start_pos_->x, selection_end_pos_->x),
             std::max(selection_start_pos_->y, selection_end_pos_->y));

  draw_list->AddRectFilled(rect.Min, rect.Max, color);
  draw_list->AddRect(rect.Min, rect.Max, border_color, 0.0f, 0, 2.0f);
}

void Timeline::DrawBookmarks(Pixel timeline_width,
                             double px_per_time_unit_val) {
  if (!bookmarks_enabled_ || bookmarks_.empty() || px_per_time_unit_val <= 0)
    return;

  const ImRect timeline_area = GetTimelineArea();
  ImDrawList* draw_list = ImGui::GetForegroundDrawList();
  const Microseconds tick_interval =
      CalculateTickInfo(px_per_time_unit_val).tick_interval;

  for (size_t i = 0; i < bookmarks_.size(); ++i) {
    const std::optional<BookmarkCloseButtonLayout> layout =
        ComputeBookmarkCloseButtonLayout(bookmarks_[i], timeline_area,
                                         px_per_time_unit_val, tick_interval);
    if (!layout.has_value()) continue;

    // Draw vertical line
    draw_list->AddLine(ImVec2(layout->x, timeline_area.Min.y),
                       ImVec2(layout->x, timeline_area.Max.y), kBookmarkColor,
                       kBookmarkThickness);

    // Draw label (timestamp) and close button.
    const bool hovered =
        hovered_close_button_.has_value() &&
        hovered_close_button_->kind ==
            HoveredOverlayCloseButton::Kind::kBookmark &&
        hovered_close_button_->index == i;
    ImGui::PushFont(fonts::label_small);
    draw_list->AddText(layout->label_pos, kBookmarkColor,
                       layout->label.c_str());
    DrawCloseButton(draw_list, layout->button_pos, hovered);
    ImGui::PopFont();
  }
}

void Timeline::AddBookmark(Microseconds time) {
  if (!bookmarks_enabled_) return;
  const double px_per_time = px_per_time_unit();
  const Microseconds threshold = px_per_time > 0 ? 5.0 / px_per_time : 1e-9;

  auto it = absl::c_find_if(bookmarks_, [time, threshold](Microseconds b) {
    return std::abs(b - time) < threshold;
  });

  if (it == bookmarks_.end()) {
    bookmarks_.push_back(time);
    absl::c_sort(bookmarks_);
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::RemoveBookmark(Microseconds time) {
  if (!bookmarks_enabled_) return;
  auto it = absl::c_find(bookmarks_, time);
  if (it != bookmarks_.end()) {
    bookmarks_.erase(it);
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::set_track_reordering_enabled(bool enabled) {
  if (track_reordering_enabled_ == enabled) return;
  track_reordering_enabled_ = enabled;
  // The track order only applies while tracks can be reordered.
  ApplyTrackOrderChange(/*animate=*/false);
}

bool Timeline::RestoreTrackOrder(absl::string_view serialized) {
  if (!track_order_.Deserialize(serialized)) return false;
  ApplyTrackOrderChange(/*animate=*/false);
  return true;
}

void Timeline::ResetTrackOrder() {
  if (track_order_.empty()) return;
  track_order_.Clear();
  ApplyTrackOrderChange(/*animate=*/false);
  NotifyTrackOrderChanged();
}

void Timeline::ApplyTrackOrderChange(bool animate) {
  // A track drag refers to the tracks by their display positions.
  CancelTrackDrag();
  if (timeline_data_.groups.empty()) {
    UpdateReorderableGroups(timeline_data_);
  } else {
    // The tracks slide to their new places.
    animate_next_layout_ = animate && animations_enabled_;
    UpdateLevelPositions(timeline_data_);
  }
  minimap_schedule_dirty_ = true;
  SyncMinimapState();
  if (redraw_callback_) redraw_callback_();
}

void Timeline::NotifyTrackOrderChanged() {
  if (track_order_changed_callback_) {
    track_order_changed_callback_(SerializeTrackOrder());
  }
}

std::vector<int> Timeline::GetTrackDisplayOrder(
    absl::Span<const Group> groups) const {
  if (!track_reordering_enabled_ || track_order_.empty()) {
    std::vector<int> order(groups.size());
    std::iota(order.begin(), order.end(), 0);
    return order;
  }
  return track_order_.DisplayOrder(MakeTrackNodes(groups));
}

std::vector<int> Timeline::GetCanvasGroupOrder() const {
  std::vector<int> order = GetTrackDisplayOrder(timeline_data_.groups);
  if (!track_management_enabled_ ||
      (pinned_track_names_.empty() && hidden_track_names_.empty())) {
    return order;
  }

  // Lists the pinned processes first, then the remaining visible ones, and
  // then the hidden ones, each with its child tracks. This ensures visible
  // lanes and special tracks take priority over hidden ones.
  std::vector<int> hidden_indices;
  std::vector<int> pinned_indices;
  std::vector<int> all_indices;
  bool current_process_hidden = false;
  bool current_process_pinned = false;
  for (const int i : order) {
    const Group& group = timeline_data_.groups[i];
    if (group.nesting_level == kProcessNestingLevel) {
      current_process_hidden = hidden_track_names_.contains(group.name);
      current_process_pinned =
          !current_process_hidden && pinned_track_names_.contains(group.name);
    }
    if (current_process_hidden) {
      hidden_indices.push_back(i);
    } else if (current_process_pinned) {
      pinned_indices.push_back(i);
    } else {
      all_indices.push_back(i);
    }
  }

  order = std::move(pinned_indices);
  order.insert(order.end(), all_indices.begin(), all_indices.end());
  order.insert(order.end(), hidden_indices.begin(), hidden_indices.end());
  return order;
}

void Timeline::UpdateReorderableGroups(const FlameChartTimelineData& data) {
  group_reorderable_.assign(data.groups.size(), false);
  if (!track_reordering_enabled_ || data.groups.size() < 2) return;

  const std::vector<int> parents =
      ComputeTrackParents(MakeTrackNodes(data.groups));
  // A track can be moved if its section (Hidden, Pinned or All; the sections
  // are separated by virtual headers) lists one of its siblings too. Siblings
  // have the same parent and nesting level.
  absl::flat_hash_map<std::pair<int, int>, int> sibling_counts;
  auto update_section = [&](absl::Span<const Group* const> section) {
    sibling_counts.clear();
    for (const Group* group : section) {
      const int index = static_cast<int>(group - data.groups.data());
      ++sibling_counts[{parents[index], group->nesting_level}];
    }
    for (const Group* group : section) {
      const int index = static_cast<int>(group - data.groups.data());
      group_reorderable_[index] =
          sibling_counts[{parents[index], group->nesting_level}] > 1;
    }
  };
  const absl::Span<const Group* const> groups(flattened_groups_);
  size_t section_begin = 0;
  for (size_t i = 0; i <= groups.size(); ++i) {
    if (i == groups.size() || IsVirtualHeader(groups[i])) {
      update_section(groups.subspan(section_begin, i - section_begin));
      section_begin = i + 1;
    }
  }
}

bool Timeline::IsGroupReorderable(int group_index) const {
  return group_index >= 0 &&
         static_cast<size_t>(group_index) < group_reorderable_.size() &&
         group_reorderable_[group_index];
}

int Timeline::TrailingButtonCount(int group_index) const {
  const bool has_management_buttons =
      track_management_enabled_ &&
      timeline_data_.groups[group_index].nesting_level == kProcessNestingLevel;
  return (has_management_buttons ? 2 : 0) +
         (IsGroupReorderable(group_index) ? 1 : 0);
}

void Timeline::DrawTrackReorderHandle(int group_index, Pixel row_height) {
  if (row_height <= 0.0f) return;
  const ImVec2 cursor = ImGui::GetCursorScreenPos();
  const ImVec2 min(std::floor(cursor.x), std::floor(cursor.y));
  ImGui::SetCursorScreenPos(min);
  const bool allow_input = !IsOverlayCloseButtonCapturingInput();
  const ImGuiID handle_id = ImGui::GetID("##reorder_handle");
  bool hovered = false;
  bool pressed = false;
  if (allow_input) {
    // Rows are pointer targets only; keyboard arrows navigate the timeline.
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    ImGui::InvisibleButton("##reorder_handle",
                           ImVec2(kTrackIconButtonSize, row_height));
    ImGui::PopItemFlag();
    hovered = ImGui::IsItemHovered();
    pressed = ImGui::IsItemActive();
    if (pressed || ImGui::IsItemDeactivated()) {
      // Pressing or releasing the handle must not clear the event selection.
      event_clicked_this_frame_ = true;
    }
    if (pressed && !is_dragging_track() &&
        ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      BeginTrackDrag(group_index, handle_id);
    }
  }
  const bool is_drag_source = IsTrackDragSource(group_index);
  const float emphasis = HoverFade(handle_id, hovered || is_drag_source);
  if (hovered && !is_dragging_track()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
      ShowCardTooltip(kDragToReorderTooltip);
    }
  }

  // Like the pin and hide buttons, the handle is only revealed on row hover,
  // and it stays visible on the dragged track.
  if (!is_drag_source && !hovered && !IsTrackRowHovered(group_index)) return;
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  const ImVec2 center(min.x + kTrackIconButtonSize * 0.5f,
                      min.y + row_height * 0.5f);
  const Pixel radius = std::min(kTrackIconButtonSize, row_height) * 0.5f;
  if (is_drag_source) {
    draw_list->AddCircleFilled(
        center, radius,
        WithOpacity(kTrackReorderAccentColor, kIconButtonPressedOpacity),
        /*num_segments=*/24);
  } else {
    DrawIconButtonStateLayer(draw_list, center, radius, pressed, emphasis,
                             foreground_color);
  }
  DrawDragHandleIcon(
      draw_list, center.x, center.y,
      is_drag_source
          ? kTrackReorderAccentColor
          : WithOpacity(foreground_color,
                        kTrackMutedTextOpacity +
                            (1.0f - kTrackMutedTextOpacity) * emphasis));
}

void Timeline::BeginTrackDrag(int group_index, ImGuiID handle_id) {
  if (!IsGroupReorderable(group_index)) return;
  const std::vector<TrackNode> nodes = MakeTrackNodes(timeline_data_.groups);
  const std::vector<int> parents = ComputeTrackParents(nodes);
  const int nesting_level = timeline_data_.groups[group_index].nesting_level;

  TrackDrag drag;
  drag.source = group_index;
  drag.handle_id = handle_id;
  bool found_source = false;
  for (const Group* group : flattened_groups_) {
    if (IsVirtualHeader(group)) {
      // A track is only moved within its section.
      if (found_source) break;
      drag.siblings.clear();
      continue;
    }
    const int index = static_cast<int>(group - timeline_data_.groups.data());
    if (parents[index] != parents[group_index] ||
        group->nesting_level != nesting_level) {
      continue;
    }
    if (index == group_index) {
      found_source = true;
      drag.source_slot = static_cast<int>(drag.siblings.size());
    }
    drag.siblings.push_back(
        {.group_index = index, .subtree_end = TrackSubtreeEnd(nodes, index)});
  }
  if (!found_source || drag.siblings.size() < 2) return;
  track_drag_ = std::move(drag);
}

bool Timeline::UpdateTrackDrag(const ImVec2& tracks_start_screen_pos,
                               Pixel content_region_avail_width) {
  if (!track_drag_.has_value()) return false;
  // Releasing the mouse to drop the track must not clear the event selection.
  event_clicked_this_frame_ = true;
  if (ImGui::IsKeyPressed(ImGuiKey_Escape, /*repeat=*/false)) {
    CancelTrackDrag();
    if (redraw_callback_) redraw_callback_();
    return false;
  }

  if (ImGui::IsMousePosValid()) {
    AutoScrollTrackDrag();
    track_drag_->drop_slot = ComputeTrackDropSlot(ImGui::GetIO().MousePos.y -
                                                  tracks_start_screen_pos.y);
  }
  if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
    // A button that is up without a release transition means the mouse state
    // was cleared (e.g. on window blur): cancel instead of dropping the track.
    if (!ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
      CancelTrackDrag();
      if (redraw_callback_) redraw_callback_();
      return false;
    }
    const bool moved = DropDraggedTrack();
    track_drag_.reset();
    if (redraw_callback_) redraw_callback_();
    return moved;
  }

  // Keep the handle active while its row is scrolled out of view (and not
  // drawn), so that no other item reacts to the pointer during the drag.
  ImGui::KeepAliveID(track_drag_->handle_id);
  ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
  DrawTrackDropIndicator(tracks_start_screen_pos, content_region_avail_width);
  // Names the dragged track next to the pointer, as it may be out of view.
  ShowCardTooltip(
      absl::StrCat(kMovingTrackNotificationPrefix,
                   timeline_data_.groups[track_drag_->source].name));
  return false;
}

void Timeline::AutoScrollTrackDrag() {
  const Pixel top = ImGui::GetWindowPos().y;
  const Pixel bottom = top + ImGui::GetWindowHeight();
  const Pixel pointer_y = ImGui::GetIO().MousePos.y;
  // How deep the pointer is in the top (negative) or bottom (positive)
  // auto-scroll zone, in [-1, 1]. Scrolling gets faster towards the edges.
  float depth = 0.0f;
  if (pointer_y < top + kTrackReorderAutoScrollZone) {
    depth = -std::min(1.0f, (top + kTrackReorderAutoScrollZone - pointer_y) /
                                kTrackReorderAutoScrollZone);
  } else if (pointer_y > bottom - kTrackReorderAutoScrollZone) {
    depth =
        std::min(1.0f, (pointer_y - (bottom - kTrackReorderAutoScrollZone)) /
                           kTrackReorderAutoScrollZone);
  }
  if (depth == 0.0f) return;
  const Pixel scroll_y = ImGui::GetScrollY();
  const Pixel new_scroll_y =
      std::clamp(scroll_y + depth * kTrackReorderAutoScrollMaxSpeed *
                                ImGui::GetIO().DeltaTime,
                 0.0f, ImGui::GetScrollMaxY());
  if (new_scroll_y == scroll_y) return;
  ImGui::SetScrollY(new_scroll_y);
  // Keep rendering frames while scrolling, even if the pointer stays still.
  motion_in_progress_ = true;
}

int Timeline::ComputeTrackDropSlot(Pixel pointer_y) const {
  const TrackDrag& drag = *track_drag_;
  // The pointer is before a sibling if it is above the sibling's middle.
  int slot = 0;
  for (const TrackDrag::Sibling& sibling : drag.siblings) {
    const TrackDrag::Extent extent = GetSiblingExtent(sibling);
    if (pointer_y < (extent.top + extent.bottom) * 0.5f) break;
    ++slot;
  }
  // Dropping the track right before or after itself leaves it where it is.
  if (slot == drag.source_slot || slot == drag.source_slot + 1) return -1;
  return slot;
}

Timeline::TrackDrag::Extent Timeline::GetSiblingExtent(
    const TrackDrag::Sibling& sibling) const {
  const Pixel top = group_offsets_[sibling.group_index];
  Pixel bottom = top + group_heights_[sibling.group_index];
  for (int i = sibling.group_index + 1; i < sibling.subtree_end; ++i) {
    if (IsGroupDrawn(i)) {
      bottom = std::max(bottom, group_offsets_[i] + group_heights_[i]);
    }
  }
  return {.top = top, .bottom = bottom};
}

void Timeline::DrawTrackDropIndicator(const ImVec2& tracks_start_screen_pos,
                                      Pixel content_region_avail_width) {
  const TrackDrag& drag = *track_drag_;
  if (drag.drop_slot < 0) return;
  const Group& source = timeline_data_.groups[drag.source];

  // The line runs through the middle of the gap between the siblings around
  // the drop position.
  const Pixel half_gap =
      (source.nesting_level == kProcessNestingLevel ? kProcessTrackGap
                                                    : kThreadTrackGap) *
      0.5f;
  const int slot_count = static_cast<int>(drag.siblings.size());
  Pixel y = 0.0f;
  if (drag.drop_slot == 0) {
    y = GetSiblingExtent(drag.siblings.front()).top - half_gap;
  } else if (drag.drop_slot == slot_count) {
    y = GetSiblingExtent(drag.siblings.back()).bottom + half_gap;
  } else {
    y = (GetSiblingExtent(drag.siblings[drag.drop_slot - 1]).bottom +
         GetSiblingExtent(drag.siblings[drag.drop_slot]).top) *
        0.5f;
  }
  // Keeps the ring fully visible above the first track.
  y = std::max(y,
               kTrackReorderIndicatorRadius + kTrackReorderIndicatorThickness);
  const Pixel line_y = std::round(tracks_start_screen_pos.y + y);

  // The ring sits under the chevrons of the siblings, which shows the level the
  // track is dropped at, and the line spans the label column and the canvas.
  const int depth = std::max(0, source.nesting_level - kProcessNestingLevel);
  const Pixel ring_x = std::round(
      tracks_start_screen_pos.x + kTrackLabelPaddingLeft +
      depth * kTrackChevronSlotWidth + kTrackChevronSlotWidth * 0.5f);
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  draw_list->AddLine(
      ImVec2(ring_x + kTrackReorderIndicatorRadius, line_y),
      ImVec2(tracks_start_screen_pos.x + content_region_avail_width, line_y),
      kTrackReorderAccentColor, kTrackReorderIndicatorThickness);
  draw_list->AddCircle(ImVec2(ring_x, line_y), kTrackReorderIndicatorRadius,
                       kTrackReorderAccentColor, /*num_segments=*/12,
                       kTrackReorderIndicatorThickness);
}

bool Timeline::DropDraggedTrack() {
  const TrackDrag& drag = *track_drag_;
  if (drag.drop_slot < 0) return false;
  // The track goes before the sibling at the drop slot, or after the last one.
  const bool after_last =
      drag.drop_slot == static_cast<int>(drag.siblings.size());
  const int target =
      drag.siblings[after_last ? drag.drop_slot - 1 : drag.drop_slot]
          .group_index;
  if (!track_order_.Move(MakeTrackNodes(timeline_data_.groups), drag.source,
                         target,
                         after_last ? TrackOrder::DropPosition::kAfter
                                    : TrackOrder::DropPosition::kBefore)) {
    return false;
  }
  // The tracks slide to their new places when the caller updates the layout.
  animate_next_layout_ = animations_enabled_;
  minimap_schedule_dirty_ = true;
  NotifyTrackOrderChanged();
  return true;
}

void Timeline::CancelTrackDrag() {
  if (!track_drag_.has_value()) return;
  // The mouse button may still be down on the handle. Deactivate the handle,
  // so that the drag does not start again until the next press.
  if (ImGui::GetCurrentContext() != nullptr &&
      ImGui::GetActiveID() == track_drag_->handle_id) {
    ImGui::ClearActiveID();
  }
  track_drag_.reset();
}

void Timeline::SnapshotPreRefetchState() {
  if (!pending_refetch_state_.has_value()) {
    pending_refetch_state_ = PendingRefetchState{
        .last_fetch_request_range = last_fetch_request_range_,
        .stash_full_overview_on_next_update =
            stash_full_overview_on_next_update_,
        .full_trace_loaded = full_trace_loaded_,
        .is_compacted = is_compacted_,
        .window_at_full_resolution = window_at_full_resolution_,
        .has_active_track_filter = has_active_track_filter_,
        .loaded_active_tracks = loaded_active_tracks_,
    };
  }
}

void Timeline::RestorePreRefetchState() {
  if (!pending_refetch_state_.has_value()) {
    stash_full_overview_on_next_update_ = false;
    return;
  }
  PendingRefetchState& state = *pending_refetch_state_;
  last_fetch_request_range_ = state.last_fetch_request_range;
  stash_full_overview_on_next_update_ =
      state.stash_full_overview_on_next_update;
  full_trace_loaded_ = state.full_trace_loaded;
  is_compacted_ = state.is_compacted;
  window_at_full_resolution_ = state.window_at_full_resolution;
  has_active_track_filter_ = state.has_active_track_filter;
  loaded_active_tracks_ = std::move(state.loaded_active_tracks);
  pending_refetch_state_.reset();
}

}  // namespace traceviewer
