#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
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
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_role_names.h"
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
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_hlo_dependencies.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_internal.h"
#include "frontend/app/components/trace_viewer_v2/timeline/track_order.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

#ifdef __EMSCRIPTEN__
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#endif

namespace traceviewer {
namespace {

using ::traceviewer::internal::GetProcessEndLevel;
using ::traceviewer::internal::ReleaseContainer;

// How long the visible time range has to stay the same to count as a view
// that the user visited.
constexpr absl::Duration kViewVisitDuration = absl::Milliseconds(500);

// Sub-pixel tolerance used to distinguish ImGui scroll rounding from a real
// user scroll away from a restored history view.
constexpr Pixel kHistoryScrollTolerancePx = 0.5f;

void StripLeadingPercent(std::string& name) {
  if (absl::StartsWith(name, "%")) {
    name.erase(0, 1);
  }
}

constexpr absl::string_view kEllipsis = "...";
constexpr absl::string_view kOverlayPillSeparator = " \xC2\xB7 ";
constexpr size_t kEventTextStackBufferSize = 512;

Pixel OverlayPillChromeWidth(bool has_close_button) {
  return has_close_button
             ? (2.0f * kOverlayPillPaddingX + kCloseButtonPadding +
                kCloseButtonSize)
             : (2.0f * kOverlayPillPaddingX);
}

ImVec2 ComputeOverlayPillSize(const ImVec2& text_size, bool has_close_button) {
  const Pixel pill_w = text_size.x + OverlayPillChromeWidth(has_close_button);
  const Pixel content_h =
      std::max(text_size.y, has_close_button ? kCloseButtonSize : 0.0f);
  const Pixel pill_h = content_h + 2.0f * kOverlayPillPaddingY;
  return ImVec2(pill_w, pill_h);
}

bool IsNonEmptyRect(const ImRect& r) {
  return r.Max.x > r.Min.x && r.Max.y > r.Min.y;
}

ImRect ClampRectToArea(const ImRect& r, const ImRect& area) {
  return ImRect(ImVec2(std::max(r.Min.x, area.Min.x),
                       std::max(r.Min.y, area.Min.y)),
                ImVec2(std::min(r.Max.x, area.Max.x),
                       std::min(r.Max.y, area.Max.y)));
}

ImRect ClampedCloseButtonRect(const ImVec2& button_pos,
                              const ImRect& interactive_area) {
  return ClampRectToArea(
      ImRect(button_pos, ImVec2(button_pos.x + kCloseButtonSize,
                                button_pos.y + kCloseButtonSize)),
      interactive_area);
}
// Space reserved for "..." plus the trailing NUL terminator.
constexpr size_t kEllipsisAndNulSize = kEllipsis.size() + 1;

// Reads a glyph advance from baked->IndexAdvanceX, falling back if unbaked.
inline float GetBakedCharAdvance(ImFontBaked* absl_nonnull baked,
                                 unsigned int codepoint) {
  if (codepoint < static_cast<unsigned int>(baked->IndexAdvanceX.Size)) {
    const float advance = baked->IndexAdvanceX.Data[codepoint];
    if (advance >= 0.0f) return advance;
  }
  return baked->GetCharAdvance(static_cast<ImWchar>(codepoint));
}

// Formats prefix + "..." into buf (NUL-terminated), or returns "" if empty.
inline absl::string_view FormatTruncatedText(absl::string_view prefix,
                                             char* absl_nonnull buf,
                                             size_t buf_size) {
  if (prefix.empty()) return "";
  DCHECK_LE(prefix.size() + kEllipsisAndNulSize, buf_size);
  std::memcpy(buf, prefix.data(), prefix.size());
  std::memcpy(buf + prefix.size(), kEllipsis.data(), kEllipsis.size());
  buf[prefix.size() + kEllipsis.size()] = '\0';
  return absl::string_view(buf, prefix.size() + kEllipsis.size());
}

struct TextFitResult {
  bool fits_entirely = false;
  size_t fit_len = 0;
};

// Headless fallback text-fit measurement using `get_text_size` (binary search
// plus UTF-8 codepoint boundary backup) when no baked ImGui font is active.
TextFitResult FindFittingPrefixWithTextSize(
    absl::string_view event_name, Pixel available_width,
    size_t max_prefix_bytes,
    absl::FunctionRef<ImVec2(absl::string_view)> get_text_size) {
  const Pixel text_width = get_text_size(event_name).x;
  if (text_width <= available_width) {
    return TextFitResult{.fits_entirely = true};
  }
  const Pixel ellipsis_width = get_text_size(kEllipsis).x;
  if (available_width <= ellipsis_width || max_prefix_bytes == 0) {
    return TextFitResult{};
  }
  size_t low = 1;
  size_t high = std::min(event_name.size() - 1, max_prefix_bytes);
  size_t fit_len = 0;
  while (low <= high) {
    const size_t mid = low + (high - low) / 2;
    if (get_text_size(absl::string_view(event_name.data(), mid)).x +
            ellipsis_width <=
        available_width) {
      fit_len = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  while (fit_len > 0 &&
         (static_cast<unsigned char>(event_name[fit_len]) & 0xC0) == 0x80) {
    --fit_len;
  }
  return TextFitResult{.fits_entirely = false, .fit_len = fit_len};
}

// Single-pass UTF-8 glyph-advance measurement against an active baked ImGui
// font. Deliberately bypasses `Timeline::GetTextSize()` during live ImGui
// frames to avoid O(log N) full-string re-measurement per label; keep the `\r`
// skip, max-line-width across `\n`, and `std::ceil` rounding in sync with
// `ImFont::CalcTextSizeA` / `ImGui::CalcTextSize` so truncation and
// `CalculateEventTextRect` centering agree across ImGui upgrades.
TextFitResult FindFittingPrefixWithBakedFont(ImFontBaked& baked,
                                             float font_size,
                                             absl::string_view text,
                                             Pixel available_width,
                                             size_t max_prefix_bytes) {
  DCHECK_GT(baked.Size, 0.0f);
  const float font_scale = font_size / baked.Size;
  const float ellipsis_width =
      std::ceil(GetBakedCharAdvance(&baked, '.') * font_scale * 3.0f);

  const char* const text_begin = text.data();
  const char* const text_end = text_begin + text.size();
  const char* s = text_begin;
  const char* fit_end = text_begin;
  float line_width = 0.0f;
  float max_line_width = 0.0f;
  float ceiled_width = 0.0f;

  while (s < text_end) {
    unsigned int c = static_cast<unsigned char>(*s);
    const char* const next_s =
        (c < 0x80) ? (s + 1) : (s + ImTextCharFromUtf8(&c, s, text_end));
    if (c == '\r') {
      s = next_s;
      continue;
    }
    if (c == '\n') {
      max_line_width = std::max(max_line_width, line_width);
      line_width = 0.0f;
    } else {
      line_width += GetBakedCharAdvance(&baked, c) * font_scale;
    }
    ceiled_width = std::ceil(std::max(max_line_width, line_width));
    if (ceiled_width + ellipsis_width <= available_width &&
        static_cast<size_t>(next_s - text_begin) <= max_prefix_bytes) {
      fit_end = next_s;
    }
    s = next_s;
    if (ceiled_width > available_width) break;
  }

  if (ceiled_width <= available_width) {
    return TextFitResult{.fits_entirely = true};
  }
  if (available_width <= ellipsis_width) {
    return TextFitResult{};
  }
  return TextFitResult{.fits_entirely = false,
                       .fit_len = static_cast<size_t>(fit_end - text_begin)};
}

// Checks whether event_indices aliases the full level span for MIP reuse.
inline bool MatchesLevelEventsForMip(absl::Span<const int> full_level_events,
                                     absl::Span<const int> event_indices) {
  return event_indices.size() == full_level_events.size() &&
         (event_indices.empty() ||
          event_indices.data() == full_level_events.data());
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

// Returns whether `pos` is too far from `press_pos`, where the mouse button
// was pressed, for releasing the button at `pos` to be a click.
bool IsBeyondClickDistance(const ImVec2& pos, const ImVec2& press_pos) {
  const float dx = pos.x - press_pos.x;
  const float dy = pos.y - press_pos.y;
  return dx * dx + dy * dy > kClickDistanceThresholdSquared;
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

// Whether a click on an event toggles it in the multi-selection.
bool IsMultiSelectModifierHeld() {
  const ImGuiIO& io = ImGui::GetIO();
  return (io.KeyCtrl || io.KeySuper) && !io.KeyAlt;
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
  return internal::IsGroupExpandable(data.groups[group_index],
                                     next_group_start_level);
}

// Returns true if the flame group at `group_index` can be expanded and
// collapsed (i.e. it has child tracks or spans more than one level).
bool IsGroupExpandable(int group_index, const FlameChartTimelineData& data) {
  return IsGroupExpandable(group_index, data,
                           Timeline::GetNextGroupStartLevel(data, group_index));
}

// Returns the height of the rows of `group`, which spans `level_count` levels:
// a single row for a process or a collapsed group (`is_collapsed`), the chart
// for a counter, and one row per level for an expanded flame group.
Pixel ComputeGroupHeight(const Group& group, int level_count,
                         bool is_collapsed) {
  if (group.nesting_level == kProcessNestingLevel) {
    return kProcessTrackHeight;
  }
  if (is_collapsed) {
    return kEventHeight;
  }
  if (group.type == Group::Type::kCounter) {
    return kCounterTrackHeight;
  }
  return std::max(1, level_count) * (kEventHeight + kEventPaddingBottom);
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
    ImU32 foreground_color,
    absl::FunctionRef<float(ImGuiID, bool)> hover_fade,
    Pixel hit_offset_x = 0.0f,
    std::optional<Pixel> hit_width = std::nullopt) {
  IconButtonState state;
  const ImVec2 cursor = ImGui::GetCursorScreenPos();
  const Pixel button_height = std::min(row_height, kTrackIconButtonSize);
  const Pixel top = std::floor(cursor.y + (row_height - button_height) * 0.5f);
  const ImVec2 min(std::floor(cursor.x), top);
  state.center = ImVec2(min.x + kTrackIconButtonSize * 0.5f,
                        std::floor(cursor.y + row_height * 0.5f));
  ImGui::SetCursorScreenPos(ImVec2(min.x + hit_offset_x, min.y));
  ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
  const ImVec2 button_size(hit_width.value_or(kTrackIconButtonSize),
                           button_height);
  state.clicked = ImGui::InvisibleButton(
      id, button_size, ImGuiButtonFlags_PressedOnClick);
  ImGui::PopItemFlag();
  state.hovered = ImGui::IsItemHovered();
  const bool pressed = ImGui::IsItemActive();
  state.emphasis = hover_fade(ImGui::GetItemID(), state.hovered);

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

// Checks if a group is one of the virtual headers (Hidden, Pinned, All, or a
// role section).
bool IsVirtualHeader(const Group* group) {
  return group->nesting_level == kHeaderNestingLevel &&
         (group->name == kHiddenHeaderName || group->name == kAllHeaderName ||
          group->name == kPinnedHeaderName || !group->role.empty());
}

// Returns the accent color of the section header of a workload role, or
// `neutral` for roles without one.
ImU32 RoleAccentColor(absl::string_view role, ImU32 neutral) {
  if (role == xprof::htv::kHtvRoleTrainer ||
      role == xprof::htv::kHtvRoleTrainerAndSampler) {
    return kBlue60;
  }
  if (role == xprof::htv::kHtvRoleSampler) return kHtvSamplerRoleColor;
  if (role == xprof::htv::kHtvRoleCoordinator) return kHtvCoordinatorRoleColor;
  if (role == xprof::htv::kHtvRolePathwaysClient) {
    return kHtvPathwaysClientRoleColor;
  }
  return neutral;
}

// Draws the tinted row fill and left accent bar of a role section header.
void DrawRoleHeaderBackground(ImDrawList* draw_list, absl::string_view role,
                              const ImVec2& row_min, const ImVec2& row_max,
                              ImU32 foreground_color) {
  const ImU32 accent = RoleAccentColor(
      role, WithOpacity(foreground_color, kTrackMutedTextOpacity));
  draw_list->AddRectFilled(row_min, row_max,
                           WithOpacity(accent, kRoleHeaderTintOpacity));
  draw_list->AddRectFilled(
      row_min, ImVec2(row_min.x + kRoleHeaderAccentWidth, row_max.y), accent);
}

// Draws the unstyled role header title and its "<N> process(es)" subtitle.
void DrawRoleHeaderLabel(ImDrawList* draw_list, absl::string_view name,
                         int process_count, Pixel label_x, Pixel center_y,
                         Pixel max_x, ImU32 foreground_color,
                         ImU32 muted_color) {
  ImFont* const name_font = traceviewer::fonts::title_small_strong;
  const ImVec2 name_pos(
      label_x, std::round(center_y - FontLineHeight(name_font) * 0.5f));
  ImGui::PushFont(name_font);
  const char* const name_end = name.data() + name.size();
  const ImVec2 name_size = ImGui::CalcTextSize(name.data(), name_end);
  ImGui::PushStyleColor(ImGuiCol_Text, foreground_color);
  ImGui::RenderTextEllipsis(draw_list, name_pos,
                            ImVec2(max_x, name_pos.y + name_size.y), max_x,
                            name.data(), name_end, &name_size);
  ImGui::PopStyleColor();
  ImGui::PopFont();

  // Format into a stack buffer to avoid per-frame heap allocations.
  char subtitle_buf[48];
  absl::SNPrintF(subtitle_buf, sizeof(subtitle_buf), "· %d %s", process_count,
                 process_count == 1 ? "process" : "processes");
  ImFont* const count_font = traceviewer::fonts::label_small;
  DrawTextWithEllipsis(
      count_font, subtitle_buf, muted_color,
      ImVec2(name_pos.x + name_size.x + kTrackLabelGap,
             std::round(center_y - FontLineHeight(count_font) * 0.5f)),
      max_x);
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

namespace {

// Returns the height that `Timeline::UpdateLevelPositions()` lays out for the
// process at `process_index` when it is expanded: its header row and the rows
// of its child groups, which end before `next_process`.
Pixel ComputeExpandedProcessHeight(absl::Span<const Group> groups,
                                   size_t process_index, size_t next_process) {
  Pixel height = kProcessTrackHeight;
  int hidden_nesting_level = std::numeric_limits<int>::max();
  for (size_t i = process_index + 1; i < next_process; ++i) {
    const Group& child = groups[i];
    if (child.nesting_level <= hidden_nesting_level) {
      hidden_nesting_level = std::numeric_limits<int>::max();
    }
    if (hidden_nesting_level != std::numeric_limits<int>::max()) {
      continue;
    }
    // A group with child tracks has no levels of its own.
    const int own_levels = child.has_children ? 0 : child.level_count;
    const bool is_collapsed =
        internal::IsGroupExpandable(child, child.start_level + own_levels) &&
        !child.expanded;
    height +=
        kThreadTrackGap + ComputeGroupHeight(child, own_levels, is_collapsed);
    if (is_collapsed) {
      hidden_nesting_level = child.nesting_level;
    }
  }
  return height;
}

}  // namespace

void ExpandDefaultProcessesToFillViewport(
    absl::Span<Group> groups, const ExpandedStateMap& expanded_states,
    Pixel viewport_height) {
  if (std::isnan(viewport_height) || viewport_height <= 0.0f ||
      groups.empty()) {
    return;
  }
  const Pixel budget =
      std::min(viewport_height, kMaxDefaultExpandViewportHeight);
  Pixel used_height = 0.0f;
  bool has_visible_group = false;

  for (size_t i = 0; i < groups.size();) {
    if (groups[i].nesting_level != kProcessNestingLevel) {
      ++i;
      continue;
    }
    size_t next_process = i + 1;
    while (next_process < groups.size() &&
           groups[next_process].nesting_level > kProcessNestingLevel) {
      ++next_process;
    }

    const Pixel gap = has_visible_group ? kProcessTrackGap : 0.0f;
    has_visible_group = true;
    const bool has_explicit_state =
        FindExpandedState(
            expanded_states,
            {{kProcessNestingLevel, groups[i].name, ""}, /*is_async=*/false})
            .has_value();

    if (has_explicit_state) {
      used_height += gap + (groups[i].expanded ? ComputeExpandedProcessHeight(
                                                     groups, i, next_process)
                                               : kProcessTrackHeight);
    } else if (groups[i].expanded) {
      // Already expanded by default (e.g., the first process): keep it expanded
      // even if it exceeds the viewport, then stop if the budget is reached.
      used_height +=
          gap + ComputeExpandedProcessHeight(groups, i, next_process);
    } else {
      const Pixel expanded_height =
          gap + ComputeExpandedProcessHeight(groups, i, next_process);
      if (used_height + expanded_height > budget) {
        break;
      }
      groups[i].expanded = true;
      used_height += expanded_height;
    }

    if (used_height >= budget) {
      break;
    }
    i = next_process;
  }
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
  serial_present_runs.shrink_to_fit();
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
  if (const int role_index = RoleHeaderIndex(group); role_index >= 0) {
    return role_header_offsets_[role_index];
  }

  const int group_index = GetGroupIndex(group);
  return group_index >= 0 ? group_offsets_[group_index] : 0.0f;
}

Pixel Timeline::GetGroupBottom(const Group* group) const {
  if (group == nullptr) return 0.0f;
  if (group == &header_hidden_) {
    return header_hidden_offset_ + HeaderRowHeight(group);
  }
  if (group == &header_all_) {
    return header_all_offset_ + kVirtualHeaderHeight;
  }
  if (group == &header_pinned_) {
    return header_pinned_offset_ + HeaderRowHeight(group);
  }
  if (const int role_index = RoleHeaderIndex(group); role_index >= 0) {
    return role_header_offsets_[role_index] + kRoleHeaderHeight;
  }

  const int group_index = GetGroupIndex(group);
  return group_index >= 0
             ? group_offsets_[group_index] + group_heights_[group_index]
             : 0.0f;
}

Pixel Timeline::HeaderRowHeight(const Group* header) const {
  if (pending_track_moves_ && pending_track_moves_->new_header == header) {
    return 0.0f;
  }
  const bool is_empty_section =
      (header == &header_hidden_ && hidden_processes_count_ == 0) ||
      (header == &header_pinned_ && pinned_processes_count_ == 0);
  return is_empty_section ? 0.0f : kVirtualHeaderHeight;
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
  role_headers_.clear();
  role_header_offsets_.clear();
  role_header_states_.clear();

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
  if (absl::c_any_of(all_groups,
                     [](const Group* group) { return !group->role.empty(); })) {
    // With roles, one header per role (each followed by its processes)
    // replaces "All".
    AppendRoleSections(all_groups);
    return;
  }
  flattened_groups_.push_back(&header_all_);
  // 6. All processes and their children
  flattened_groups_.insert(flattened_groups_.end(), all_groups.begin(),
                           all_groups.end());
}

void Timeline::AppendRoleSections(absl::Span<const Group* const> all_groups) {
  // Buckets each process and its child tracks by role, keeping the display
  // order within a role.
  std::vector<std::vector<const Group*>> sections;
  absl::flat_hash_map<absl::string_view, size_t> section_by_role;
  size_t section = 0;
  for (const Group* group : all_groups) {
    const bool is_process = group->nesting_level == kProcessNestingLevel;
    if (is_process || sections.empty()) {
      const absl::string_view role =
          group->role.empty() ? xprof::htv::kHtvRoleOther
                              : absl::string_view(group->role);
      const auto [it, inserted] =
          section_by_role.try_emplace(role, sections.size());
      if (inserted) {
        sections.emplace_back();
        role_headers_.push_back({.name = std::string(role),
                                 .nesting_level = kHeaderNestingLevel,
                                 .role = std::string(role)});
      }
      section = it->second;
    }
    sections[section].push_back(group);
  }

  role_header_offsets_.assign(role_headers_.size(), 0.0f);
  role_header_states_.assign(role_headers_.size(), HeaderAggregateState{});
  for (size_t i = 0; i < role_headers_.size(); ++i) {
    flattened_groups_.push_back(&role_headers_[i]);
    flattened_groups_.insert(flattened_groups_.end(), sections[i].begin(),
                             sections[i].end());
  }
}

int Timeline::RoleHeaderIndex(const Group* group) const {
  for (size_t i = 0; i < role_headers_.size(); ++i) {
    if (group == &role_headers_[i]) return static_cast<int>(i);
  }
  return -1;
}

void Timeline::ApplyHtvAutoPins(const FlameChartTimelineData& data) {
  for (const Group& group : data.groups) {
    if (group.nesting_level != kProcessNestingLevel || !group.htv_pinned ||
        user_unpinned_track_names_.contains(group.name)) {
      continue;
    }
    if (pinned_track_names_.insert(group.name).second) {
      header_pinned_expanded_ = true;
    }
  }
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

  bool current_process_hidden = false;
  bool current_process_pinned = false;

  // Groups are expected in DFS pre-order: each process is immediately followed
  // by its child thread/counter tracks.
  for (const int i : display_order) {
    const Group& group = data.groups[i];
    if (group.nesting_level == kProcessNestingLevel) {
      current_process_hidden = hidden_track_names_.contains(group.name);
      current_process_pinned =
          !current_process_hidden && pinned_track_names_.contains(group.name);

      if (current_process_hidden) {
        hidden_processes_count_++;
      } else if (current_process_pinned) {
        pinned_processes_count_++;
      } else {
        all_processes_count_++;
      }
    }

    if (current_process_hidden) {
      hidden_groups.push_back(&data.groups[i]);
    } else if (current_process_pinned) {
      pinned_groups.push_back(&data.groups[i]);
      group_is_pinned_[i] = true;
    } else {
      all_groups.push_back(&data.groups[i]);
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
  bool deferred_process = false;
  header_section_states_.fill(HeaderAggregateState{});
  std::optional<HeaderSection> current_section;
  // The index of the current role section, or -1 outside role sections.
  int current_role = -1;

  for (const Group* group_ptr : flattened_groups_) {
    if (group_ptr->nesting_level == kHeaderNestingLevel) {
      deferred_process = false;
      if (const int role_index = RoleHeaderIndex(group_ptr); role_index >= 0) {
        current_section.reset();
        current_role = role_index;
        role_header_offsets_[role_index] = current_offset;
        // The Pinned section ends at the first role header.
        if (role_index == 0) header_all_offset_ = current_offset;
        const auto it = role_section_expanded_.find(group_ptr->role);
        section_collapsed = it != role_section_expanded_.end() && !it->second;
        current_offset += kRoleHeaderHeight;
        hidden_nesting_level = std::numeric_limits<int>::max();
        continue;
      }
      current_role = -1;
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
        current_offset += HeaderRowHeight(group_ptr);
        // Reset collapsed ancestor tracker between sections
        hidden_nesting_level = std::numeric_limits<int>::max();
        continue;
      }
      if (group_ptr->name == kPinnedHeaderName) {
        current_section = HeaderSection::kPinned;
        header_pinned_offset_ = current_offset;
        section_collapsed = !header_pinned_expanded_;
        current_offset += HeaderRowHeight(group_ptr);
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
    if (group.nesting_level == kProcessNestingLevel &&
        (current_section.has_value() || current_role >= 0)) {
      // Defer the whole subtree, not just the process label.
      deferred_process = pending_track_moves_ &&
                         pending_track_moves_->processes.contains(group.name);
      if (!deferred_process) {
        HeaderAggregateState& state =
            current_role >= 0
                ? role_header_states_[current_role]
                : header_section_states_[static_cast<size_t>(*current_section)];
        ++state.process_count;
        if (expandable) {
          state.any_expandable = true;
          if (!group.expanded) {
            state.all_expanded = false;
          }
        }
      }
    }
    for (int level = group.start_level; level < next_group_start_level;
         ++level) {
      if (level >= 0 && level < level_count) {
        level_is_pinned_[level] = is_pinned_group;
      }
    }

    // If the whole header section is collapsed, this group disappears.
    if (section_collapsed || deferred_process) {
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

    const Pixel group_height = ComputeGroupHeight(
        group, next_group_start_level - group.start_level, is_collapsed);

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
  // unchanged (a data update in between changes it and snaps instead). Role
  // section headers do not animate, so layouts with them snap too.
  const bool animate = animate_next_layout_ && animations_enabled_ &&
                       role_headers_.empty() &&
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
  if (!AreViewRangesClose(range, observed_view_)) {
    FlushObservedViewIfSettled();
  }
  if (animate && smooth_navigation_enabled_) {
    visible_range_ = range;
  } else {
    visible_range_.snap_to(range);
  }
  ReportViewHistoryChanges();
  SyncMinimapState();
  if (redraw_callback_) redraw_callback_();
}

void Timeline::ApplyUserVisibleRange(const TimeRange& range, bool animate,
                                     PendingRevealCancelMode cancel_mode) {
  const bool keep_pending_reveal =
      cancel_mode == PendingRevealCancelMode::kIfTargetLeavesRange &&
      pending_counter_reveal_.has_value() &&
      range.Contains({pending_counter_reveal_->time_us,
                      pending_counter_reveal_->time_us});
  if (!keep_pending_reveal) {
    pending_counter_reveal_.reset();
  }
  SetVisibleRange(range, animate);
  EmitViewportChanged(range);
}

void Timeline::SetUserVisibleRange(TimeRange range) {
  if (data_time_range_.duration() <= 0.0 || !std::isfinite(range.start()) ||
      !std::isfinite(range.end())) {
    return;
  }
  ConstrainTimeRange(range);
  ApplyUserVisibleRange(range, /*animate=*/false);
}

void Timeline::ShowTimeRange(TimeRange range) {
  if (data_time_range_.duration() <= 0.0) return;
  ConstrainTimeRange(range);
  ApplyUserVisibleRange(range, /*animate=*/true);
}

void Timeline::ResetView() {
  if (data_time_range_.duration() <= 0.0) {
    SetVisibleRange(data_time_range_, /*animate=*/true);
    return;
  }
  ApplyUserVisibleRange(data_time_range_, /*animate=*/true);
}

void Timeline::FocusUserTimeRange(const TimeRange& range) {
  // `FocusTimeRange` does not navigate in these cases either.
  if (data_time_range_.duration() <= 0.0 || !std::isfinite(range.start()) ||
      !std::isfinite(range.end())) {
    return;
  }
  pending_counter_reveal_.reset();
  FocusTimeRange(range);
}

bool Timeline::IsValidViewRange(const TimeRange& range) {
  return std::isfinite(range.start()) && std::isfinite(range.end()) &&
         range.duration() > 0.0;
}

bool Timeline::AreViewRangesClose(const TimeRange& a, const TimeRange& b) {
  if (!std::isfinite(a.start()) || !std::isfinite(a.end()) ||
      !std::isfinite(b.start()) || !std::isfinite(b.end())) {
    return false;
  }
  if (a == b) return true;
  const double max_abs = std::max({std::fabs(a.start()), std::fabs(a.end()),
                                   std::fabs(b.start()), std::fabs(b.end())});
  // Measure the local spacing directly: epsilon * max_abs can be almost twice
  // as large. At extreme zoom, even four ULPs can span the entire viewport.
  const double ulp =
      std::nextafter(max_abs, std::numeric_limits<double>::max()) - max_abs;
  constexpr double kMaxDriftFraction = 0.05;
  const double drift = std::max(
      ulp, std::min(4.0 * ulp,
                    kMaxDriftFraction * std::min(a.duration(), b.duration())));
  const double tol = std::max({AnimationConvergenceTolerance(a),
                               AnimationConvergenceTolerance(b), drift});
  return std::fabs(a.start() - b.start()) <= tol &&
         std::fabs(a.end() - b.end()) <= tol;
}

bool Timeline::HasScrolledFromRestoredView() const {
  return std::fabs(last_scroll_y_ - restored_view_scroll_y_) >
         kHistoryScrollTolerancePx;
}

bool Timeline::IsPendingHistoryScrollUnscrolled(const TimeRange& range) const {
  return pending_history_scroll_view_.has_value() &&
         AreViewRangesClose(range, pending_history_scroll_view_->range) &&
         (should_restore_scroll_ || !HasScrolledFromRestoredView());
}

void Timeline::ClearPendingHistoryScrollIfScrolled() {
  if (pending_history_scroll_view_.has_value() && !should_restore_scroll_ &&
      HasScrolledFromRestoredView()) {
    pending_history_scroll_view_.reset();
  }
}

void Timeline::RestoreScrollAnchorForReload(
    const std::optional<ScrollAnchor>& fallback_anchor) {
  if (IsPendingHistoryScrollUnscrolled(visible_range_target())) {
    last_scroll_y_ = pending_history_scroll_view_->scroll_y;
    RestoreScrollAnchor(pending_history_scroll_view_->scroll_anchor);
    should_restore_scroll_ = true;
    restored_view_scroll_y_ = last_scroll_y_;
  } else {
    pending_history_scroll_view_.reset();
    RestoreScrollAnchor(fallback_anchor);
  }
}

void Timeline::FlushObservedViewIfSettled() {
  if (!observed_view_flushed_ && !IsLoadingTrace() &&
      !observed_view_during_drag_ &&
      clock_() - observed_view_since_ >= kViewVisitDuration) {
    if (!IsPendingHistoryScrollUnscrolled(observed_view_)) {
      VisitView(observed_view_, last_scroll_y_);
    }
    observed_view_flushed_ = true;
  }
}

void Timeline::UpdateViewHistory() {
  if (!view_history_enabled_) return;
  const TimeRange& view = visible_range_target();
  if (AreViewRangesClose(view, observed_view_)) {
    observed_view_flushed_ = false;
    if (observed_view_during_drag_ && !is_dragging_) {
      observed_view_during_drag_ = false;
      observed_view_since_ = clock_();
    }
    ClearPendingHistoryScrollIfScrolled();
    return;
  }
  const absl::Time now = clock_();
  FlushObservedViewIfSettled();
  pending_history_scroll_view_.reset();
  observed_view_ = view;
  observed_view_since_ = now;
  observed_view_during_drag_ = is_dragging_;
  observed_view_flushed_ = false;
}

void Timeline::VisitView(const TimeRange& range, Pixel scroll_y) {
  if (!view_history_enabled_) return;
  // An empty or non-finite range shows nothing.
  if (!IsValidViewRange(range)) return;
  VisitedView view{range, scroll_y, CaptureScrollAnchor(scroll_y)};
  const VisitedView* current = view_history_.current();
  if (current != nullptr && AreViewRangesClose(current->range, range)) {
    // Scrolling does not make a new view. The view keeps its last position.
    view_history_.ReplaceCurrent(std::move(view));
  } else {
    view_history_.Visit(std::move(view));
  }
}

void Timeline::ShowVisitedView(VisitedView view) {
  // Showing a visited view again is not a new visit.
  observed_view_ = view.range;
  observed_view_since_ = clock_();
  observed_view_during_drag_ = false;
  observed_view_flushed_ = false;
  pending_navigation_event_id_.reset();
  pending_counter_reveal_.reset();
  event_index_to_scroll_to_ = -1;
  group_index_to_scroll_to_ = -1;
  if (smooth_navigation_enabled_) {
    visible_range_ = view.range;
  } else {
    visible_range_.snap_to(view.range);
  }
  // Finish any active accordion transition before restoring the anchor so
  // group offsets are settled and monotonic.
  FinishLayoutTransition();
  ClearPendingTrackMoves();
  // `RestoreScrollAnchor()` keeps this offset if the view has no anchor or the
  // track of its anchor is gone.
  last_scroll_y_ = view.scroll_y;
  RestoreScrollAnchor(view.scroll_anchor);
  should_restore_scroll_ = true;
  pending_history_scroll_view_ = view;
  restored_view_scroll_y_ = last_scroll_y_;
  SyncMinimapState();
  if (redraw_callback_) redraw_callback_();
  EmitViewportChanged(view.range);
  // Emit `view_history_changed` last so a re-entrant listener cannot see
  // partially restored scroll state or get overwritten after returning.
  ReportViewHistoryChanges();
}

bool Timeline::GoToPreviousView() {
  if (!view_history_enabled_ || IsLoadingTrace() || IsAnyDragActive()) {
    return false;
  }
  UpdateViewHistory();
  if (view_history_.current() == nullptr) return false;
  const bool away_from_current = IsAwayFromCurrentVisitedView();
  if (!away_from_current && !view_history_.CanGoBack()) return false;
  // The view on screen is not in the history yet if the user just got to it.
  // When still on `current`, only update its saved scroll position if the user
  // actually scrolled away from the restored position.
  const bool user_scrolled_current =
      !pending_history_scroll_view_.has_value() ||
      HasScrolledFromRestoredView();
  if (away_from_current || user_scrolled_current) {
    VisitView(visible_range_target(), last_scroll_y_);
  }
  const VisitedView* view = view_history_.GoBack();
  if (view == nullptr) return false;
  ShowVisitedView(*view);
  return true;
}

bool Timeline::GoToNextView() {
  if (!view_history_enabled_ || IsLoadingTrace() || IsAnyDragActive()) {
    return false;
  }
  UpdateViewHistory();
  if (!view_history_.CanGoForward()) return false;
  if (IsAwayFromCurrentVisitedView()) {
    // Do not permanently record a transient view or discard forward history on
    // a no-op GoToNextView().
    return false;
  }
  const bool user_scrolled_current =
      !pending_history_scroll_view_.has_value() ||
      HasScrolledFromRestoredView();
  if (user_scrolled_current) {
    VisitView(visible_range_target(), last_scroll_y_);
  }
  const VisitedView* view = view_history_.GoForward();
  if (view == nullptr) return false;
  ShowVisitedView(*view);
  return true;
}

bool Timeline::IsAwayFromCurrentVisitedView() const {
  const TimeRange& view = visible_range_target();
  const VisitedView* current = view_history_.current();
  return current != nullptr && IsValidViewRange(view) &&
         !AreViewRangesClose(current->range, view);
}

bool Timeline::CanGoToPreviousView() const {
  if (!view_history_enabled_ || IsLoadingTrace()) return false;
  // Going back from a view that is not in the history yet adds it first, and
  // then shows the view that was the current one until then.
  return view_history_.CanGoBack() || IsAwayFromCurrentVisitedView();
}

bool Timeline::CanGoToNextView() const {
  if (!view_history_enabled_ || IsLoadingTrace()) return false;
  // Adding the view on screen to the history drops the views after it.
  return view_history_.CanGoForward() && !IsAwayFromCurrentVisitedView();
}

void Timeline::ReportViewHistoryChanges() {
  const bool can_go_back = CanGoToPreviousView();
  const bool can_go_forward = CanGoToNextView();
  if (!event_callback_ || (can_go_back == reported_can_go_back_ &&
                           can_go_forward == reported_can_go_forward_)) {
    return;
  }
  reported_can_go_back_ = can_go_back;
  reported_can_go_forward_ = can_go_forward;
  EventData event_data;
  event_data.try_emplace(kViewHistoryCanGoBack, can_go_back);
  event_data.try_emplace(kViewHistoryCanGoForward, can_go_forward);
  event_callback_(kViewHistoryChanged, event_data);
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

std::optional<Timeline::ScrollAnchor> Timeline::CaptureScrollAnchor(
    Pixel scroll_y) const {
  if (flattened_groups_.empty()) {
    return std::nullopt;
  }

  // During an accordion transition, `group_offsets_` holds mid-animation
  // non-monotonic coordinates; use the settled final layout instead.
  const bool use_final_layout =
      layout_transition_.active &&
      layout_transition_.final_group_offsets.size() == group_offsets_.size() &&
      layout_transition_.final_group_heights.size() == group_heights_.size();
  auto settled_top = [this, use_final_layout](const Group* group) -> Pixel {
    if (!use_final_layout || group == nullptr) return GetGroupTop(group);
    if (group == &header_hidden_) return layout_transition_.to_header_offsets[0];
    if (group == &header_pinned_) return layout_transition_.to_header_offsets[1];
    if (group == &header_all_) return layout_transition_.to_header_offsets[2];
    const int idx = GetGroupIndex(group);
    return idx >= 0 ? layout_transition_.final_group_offsets[idx] : 0.0f;
  };
  auto settled_bottom = [this, use_final_layout](const Group* group) -> Pixel {
    if (!use_final_layout || group == nullptr) return GetGroupBottom(group);
    if (group == &header_hidden_) {
      return layout_transition_.to_header_offsets[0] + HeaderRowHeight(group);
    }
    if (group == &header_pinned_) {
      return layout_transition_.to_header_offsets[1] + HeaderRowHeight(group);
    }
    if (group == &header_all_) {
      return layout_transition_.to_header_offsets[2] + kVirtualHeaderHeight;
    }
    const int idx = GetGroupIndex(group);
    return idx >= 0 ? layout_transition_.final_group_offsets[idx] +
                          layout_transition_.final_group_heights[idx]
                    : 0.0f;
  };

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
      scroll_y < settled_top(first_concrete_track)) {
    return std::nullopt;
  }

  auto it = std::lower_bound(flattened_groups_.begin(), flattened_groups_.end(),
                             scroll_y, [&settled_bottom](const Group* group,
                                                         Pixel y) {
                               return settled_bottom(group) <= y;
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
  anchor.local_pixel_offset = scroll_y - settled_top(anchor_group);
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
  if (!saved_counter_selection_.has_value() && selected_group_index_ >= 0 &&
      selected_group_index_ < static_cast<int>(timeline_data_.groups.size()) &&
      selected_counter_index_ >= 0) {
    const Group& group = timeline_data_.groups[selected_group_index_];
    if (group.type == Group::Type::kCounter) {
      const auto it =
          timeline_data_.counter_data_by_group_index.find(selected_group_index_);
      if (it != timeline_data_.counter_data_by_group_index.end() &&
          static_cast<size_t>(selected_counter_index_) <
              it->second.timestamps.size()) {
        saved_counter_selection_ = PendingCounterReveal{
            group.name, it->second.timestamps[selected_counter_index_],
            group.pid, group_index_to_scroll_to_ == selected_group_index_};
      }
    }
  }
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
  ++data_epoch_;
  observed_track_levels_.SyncSingleTecExpandedStates(timeline_data_.groups);
  CaptureSelectionStateIfNeeded();
  ClearZoomMipCache();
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
  if (can_stash_overview && exceeds_stash_limits) {
    // Recolor before compaction discards non-dominant raw events so MIP tiles
    // preserve multi-event blended colors under the new palette.
    const bool palette_changed = IsEntryColorsCacheStale();
    if (palette_changed) {
      RecolorMipAndEntryColorsOnPaletteChange();
    }
    CompactTimelineDataToMipOverviewInternal(
        uncompacted_stash_limit, OverviewCompactionMode::kStashSnapshot,
        stash_budget.retained_bytes);
    if (!HasRawEventsCompactedLevels()) {
      // Stash compaction dropped no entries and the overview still exceeds the
      // stash limits; release entry memory instead of stashing an oversized
      // copy before the filtered refetch allocates.
      can_stash_overview = false;
    }
  }
  if (can_stash_overview) {
    if (!exceeds_stash_limits) {
      if (IsEntryColorsCacheStale()) {
        RecolorMipAndEntryColorsOnPaletteChange();
        ReleaseContainer(gpu_flame_instances_);
      }
      MaterializeAllLevelMipPyramidsForOverview();
    }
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
        .xla_ops_entry_colors = std::move(xla_ops_entry_colors_),
        .group_accent_colors = std::move(group_accent_colors_),
        .cached_trace_colors_version = cached_trace_colors_version_,
        .cached_op_category_version = cached_op_category_version_,
        .cached_palette_op_category_version =
            cached_palette_op_category_version_,
        .level_mip_pyramids = std::move(level_mip_pyramids_),
        .process_utilization_pyramids =
            std::move(process_utilization_pyramids_),
        .process_utilization_all_built = process_utilization_all_built_,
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
    ReleaseContainer(xla_ops_entry_colors_);
    ReleaseContainer(group_accent_colors_);
    ReleaseContainer(level_mip_pyramids_);
    ReleaseContainer(process_utilization_pyramids_);
  }
  ReleaseContainer(gpu_flame_instances_);
  ReleaseContainer(mip_local_color_lut_);
  mip_local_color_lut_group_ = nullptr;
  ReleaseContainer(process_utilization_index_by_range_);
  process_utilization_all_built_ = false;
  stash_full_overview_on_next_update_ = false;
  is_full_overview_data_ = false;
  // Clear dangling selection directly without resetting
  // `saved_selection_state_`, which holds the identity captured above for the
  // next `UpdateTimelineData()`.
  selected_event_index_ = -1;
  ClearCounterSelection(/*clear_saved=*/false);
  hovered_event_index_ = -1;
  event_index_to_scroll_to_ = -1;
  group_index_to_scroll_to_ = -1;
  dependencies_ = {};
  for (SearchResult& result : search_results_) {
    result.loaded_index = -1;
  }
  matching_event_indices_.release();
  selected_event_indices_.release();
  // The box-selected counter points are indices into the released samples.
  selected_counter_points_.clear();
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
  // The next click can be on another event with the same index.
  last_event_click_.reset();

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
  pending_track_moves_.reset();
  flattened_groups_.clear();
  ReleaseContainer(timeline_data_.groups);
  last_refetch_cancelled_by_overview_restore_ = false;
  ClearRefetchTrackingState();

  std::optional<SavedSelectionState> saved_selection =
      std::move(saved_selection_state_);
  saved_selection_state_.reset();
  std::optional<PendingCounterReveal> saved_counter =
      std::move(saved_counter_selection_);
  saved_counter_selection_.reset();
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
  if (track_management_enabled_) {
    ApplyHtvAutoPins(data);
  }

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
  if (is_compacted_ && incremental_fetch_enabled_) {
    const OverviewBudgetCheck budget = CheckUncompactedOverviewBudget(
        EffectiveMaxUncompactedOverviewEntries(), precomputed_retained_bytes);
    precomputed_retained_bytes = budget.retained_bytes;
    if (!budget.exceeds) {
      is_compacted_ = false;
      window_at_full_resolution_ = true;
    }
  }
  BuildLevelMipPyramids();

  RestoreScrollAnchorForReload(scroll_anchor);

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

  if (!pending_counter_reveal_.has_value() &&
      !pending_navigation_event_id_.has_value() &&
      selected_event_index_ == -1 && saved_counter.has_value()) {
    RestoreSavedCounterSelection(*saved_counter);
  }
  MaybeResolvePendingCounterReveal();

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

  if (is_incremental_loading_ && group_index_to_scroll_to_ == -1) {
    should_restore_scroll_ = true;
  }

  minimap_schedule_dirty_ = true;
  SyncMinimapState();

  if (redraw_callback_) redraw_callback_();
}

namespace {

size_t ExpectedEntryColorsSize(const FlameChartTimelineData& data) {
  return !data.interned_string_pool.empty() ? data.interned_string_pool.size()
                                            : data.entry_names.size();
}

void BuildGroupAccentColorsForData(
    const FlameChartTimelineData& data, const std::vector<ImU32>& entry_colors,
    uint64_t cached_trace_colors_version, const ColorPalette& palette,
    internal::OpCategoryColorContext op_category, bool xla_ops_only,
    std::vector<ImU32>& group_accent_colors) {
  // Bounds the work per track on huge traces: the dominant color is a visual
  // hint, so a uniform sample of a track's events is accurate enough.
  constexpr size_t kMaxSampledEventsPerGroup = 8192;

  const size_t group_count = data.groups.size();
  const size_t total_events = data.total_events();
  const internal::EventColorLookup color_lookup(
      data, entry_colors, cached_trace_colors_version, palette, op_category);
  if (!xla_ops_only) {
    group_accent_colors.assign(group_count, 0);
  }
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
    if (xla_ops_only) {
      if (!internal::IsXlaOpsGroup(&group)) {
        continue;
      }
      group_accent_colors[group_index] = 0;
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
        const ImU32 color = color_lookup(&group, event_index);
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

void BuildEntryAndGroupAccentColors(
    const FlameChartTimelineData& data, const ColorPalette& palette,
    bool op_category_coloring_active,
    const absl::flat_hash_map<std::string, OpCategory>& op_name_to_category,
    uint64_t op_category_version, bool xla_ops_only,
    std::vector<ImU32>& entry_colors, std::vector<ImU32>& xla_ops_entry_colors,
    std::vector<ImU32>& group_accent_colors,
    uint64_t& cached_trace_colors_version,
    uint64_t& cached_op_category_version,
    uint64_t& cached_palette_op_category_version) {
  const absl::Span<const ImU32> trace_colors = palette.GetTraceColors();
  if (!xla_ops_only) {
    cached_trace_colors_version = palette.GetTraceVersion();
  }
  cached_op_category_version = op_category_version;
  cached_palette_op_category_version = palette.GetOpCategoryVersion();
  if (!data.interned_string_pool.empty()) {
    const size_t n = data.interned_string_pool.size();
    if (!xla_ops_only) {
      entry_colors.resize(n);
    }
    if (op_category_coloring_active) {
      xla_ops_entry_colors.resize(n);
      for (size_t i = 0; i < n; ++i) {
        const std::string& name = data.interned_string_pool[i];
        if (!xla_ops_only) {
          entry_colors[i] = GetColorForId(name, trace_colors);
        }
        xla_ops_entry_colors[i] = internal::ResolveOpCategoryColor(
            name, op_name_to_category, palette);
      }
    } else {
      internal::ReleaseContainer(xla_ops_entry_colors);
      if (!xla_ops_only) {
        for (size_t i = 0; i < n; ++i) {
          entry_colors[i] =
              GetColorForId(data.interned_string_pool[i], trace_colors);
        }
      }
    }
  } else {
    const size_t n = data.entry_names.size();
    if (!xla_ops_only) {
      entry_colors.resize(n);
    }
    if (op_category_coloring_active) {
      xla_ops_entry_colors.resize(n);
    } else {
      internal::ReleaseContainer(xla_ops_entry_colors);
    }
    if (!xla_ops_only || op_category_coloring_active) {
      absl::string_view last_name;
      ImU32 last_color = 0;
      ImU32 last_xla_color = 0;
      bool has_last = false;
      for (size_t i = 0; i < n; ++i) {
        const std::string& name = data.entry_names[i];
        if (!has_last || name != last_name) {
          last_name = name;
          if (!xla_ops_only) {
            last_color = GetColorForId(name, trace_colors);
          }
          if (op_category_coloring_active) {
            last_xla_color = internal::ResolveOpCategoryColor(
                name, op_name_to_category, palette);
          }
          has_last = true;
        }
        if (!xla_ops_only) {
          entry_colors[i] = last_color;
        }
        if (op_category_coloring_active) {
          xla_ops_entry_colors[i] = last_xla_color;
        }
      }
    }
  }
  const internal::OpCategoryColorContext op_category_ctx{
      .xla_ops_entry_colors = &xla_ops_entry_colors,
      .op_name_to_category = &op_name_to_category,
      .active = op_category_coloring_active,
      .version_matches = true,
  };
  BuildGroupAccentColorsForData(data, entry_colors, cached_trace_colors_version,
                                palette, op_category_ctx, xla_ops_only,
                                group_accent_colors);
}

}  // namespace

void Timeline::ApplyOpCategoryColoringChange() {
  ++op_category_version_;
  minimap_schedule_dirty_ = true;
  if (timeline_data_.total_events() > 0 || saved_full_overview_.has_value() ||
      !level_mip_pyramids_.empty()) {
    RefreshMipAndEntryColorsOnPaletteChange();
  } else {
    const bool live_trace_colors_stale =
        IsTraceColorsCacheStale() ||
        entry_colors_.size() != ExpectedEntryColorsSize(timeline_data_) ||
        group_accent_colors_.size() != timeline_data_.groups.size();
    RebuildEntryColors(live_trace_colors_stale
                           ? ColorRecolorScope::kAllTracks
                           : ColorRecolorScope::kXlaOpsOnly);
  }
  if (redraw_callback_) {
    redraw_callback_();
  }
}

internal::EventColorLookup Timeline::MakeEventColorLookup() const {
  const internal::OpCategoryColorContext op_category_ctx{
      .xla_ops_entry_colors = &xla_ops_entry_colors_,
      .op_name_to_category = &op_name_to_category_,
      .active = IsOpCategoryColoringActive(),
      .version_matches = !IsOpCategoryColorsCacheStale(),
  };
  return internal::EventColorLookup(timeline_data_, entry_colors_,
                                    cached_trace_colors_version_, palette_,
                                    op_category_ctx);
}

float Timeline::OpCategoryEdgeDarkenFactorForGroup(
    const Group* absl_nullable group) const {
  if (!IsOpCategoryColoringActive() || !internal::IsXlaOpsGroup(group)) {
    return 0.0f;
  }
  return palette_.GetOpCategoryEdgeDarkenFactor();
}

void Timeline::SetOpCategoryColoringEnabled(bool enabled) {
  if (op_category_coloring_enabled_ == enabled) {
    return;
  }
  op_category_coloring_enabled_ = enabled;
  if (op_name_to_category_.empty()) {
    return;
  }
  ApplyOpCategoryColoringChange();
}

void Timeline::SetOpNameCategories(
    absl::flat_hash_map<std::string, OpCategory> op_name_to_category) {
  if (op_name_to_category_ == op_name_to_category) {
    return;
  }
  op_name_to_category_ = std::move(op_name_to_category);
  if (op_category_coloring_enabled_) {
    ApplyOpCategoryColoringChange();
  }
}

void Timeline::RebuildEntryColors(ColorRecolorScope scope) {
  if (scope == ColorRecolorScope::kAllTracks ||
      internal::IsXlaOpsGroup(mip_local_color_lut_group_)) {
    mip_local_color_lut_group_ = nullptr;
  }
  BuildEntryAndGroupAccentColors(
      timeline_data_, palette_, IsOpCategoryColoringActive(),
      op_name_to_category_, op_category_version_,
      /*xla_ops_only=*/scope == ColorRecolorScope::kXlaOpsOnly, entry_colors_,
      xla_ops_entry_colors_, group_accent_colors_, cached_trace_colors_version_,
      cached_op_category_version_, cached_palette_op_category_version_);
}

std::optional<Timeline::ColorRecolorScope>
Timeline::RecolorSavedFullOverviewIfNeeded() {
  if (!saved_full_overview_.has_value()) {
    return std::nullopt;
  }
  const bool saved_trace_stale =
      saved_full_overview_->cached_trace_colors_version !=
          palette_.GetTraceVersion() ||
      saved_full_overview_->entry_colors.size() !=
          ExpectedEntryColorsSize(saved_full_overview_->data) ||
      saved_full_overview_->group_accent_colors.size() !=
          saved_full_overview_->data.groups.size();
  const bool saved_op_category_stale =
      saved_full_overview_->cached_op_category_version !=
          op_category_version_ ||
      IsOpCategoryPaletteVersionStale(
          saved_full_overview_->cached_palette_op_category_version);
  if (!saved_trace_stale && !saved_op_category_stale) {
    return std::nullopt;
  }
  const ColorRecolorScope scope = saved_trace_stale
                                      ? ColorRecolorScope::kAllTracks
                                      : ColorRecolorScope::kXlaOpsOnly;
  BuildEntryAndGroupAccentColors(
      saved_full_overview_->data, palette_, IsOpCategoryColoringActive(),
      op_name_to_category_, op_category_version_,
      /*xla_ops_only=*/scope == ColorRecolorScope::kXlaOpsOnly,
      saved_full_overview_->entry_colors,
      saved_full_overview_->xla_ops_entry_colors,
      saved_full_overview_->group_accent_colors,
      saved_full_overview_->cached_trace_colors_version,
      saved_full_overview_->cached_op_category_version,
      saved_full_overview_->cached_palette_op_category_version);
  RecolorSavedFullOverviewPyramids(scope);
  return scope;
}

void Timeline::BorrowOverviewMipPyramids(ColorRecolorScope scope) {
  if (!saved_full_overview_.has_value() || !has_active_track_filter_) {
    return;
  }
  if (RecolorSavedFullOverviewIfNeeded() == ColorRecolorScope::kAllTracks) {
    scope = ColorRecolorScope::kAllTracks;
  }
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
    if (scope == ColorRecolorScope::kXlaOpsOnly &&
        !internal::IsXlaOpsGroup(&group)) {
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
      ReleaseContainer(borrowed.raw_prefix_max_ends);
      for (LevelMipLevel& mip : borrowed.levels) {
        mip.gpu_instance_offset = UINT32_MAX;
        for (LevelMipTile& tile : mip.tiles) {
          tile.dominant_event_index = -1;
        }
      }
      level_mip_pyramids_[cur_lvl] = std::move(borrowed);
    }
  }
}

size_t Timeline::FindFirstVisibleEventIndex(int global_level,
                                            LevelEventsView events,
                                            Microseconds min_end_time,
                                            bool include_equal) const {
  if (events.empty()) return 0;
  if (global_level >= 0 &&
      static_cast<size_t>(global_level) < level_mip_pyramids_.size()) {
    const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
    const std::vector<Microseconds>& prefix_max = pyramid.raw_prefix_max_ends;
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
    if (matches_level) {
      if (!prefix_max.empty() && prefix_max.size() == events.size()) {
        const std::vector<Microseconds>::const_iterator it =
            include_equal ? std::lower_bound(prefix_max.begin(),
                                             prefix_max.end(), min_end_time)
                          : std::upper_bound(prefix_max.begin(),
                                             prefix_max.end(), min_end_time);
        return static_cast<size_t>(it - prefix_max.begin());
      }
      const bool provably_monotonic_ends =
          timeline_data_.all_levels_start_sorted &&
          static_cast<size_t>(global_level) <
              timeline_data_.level_stats.size() &&
          timeline_data_.level_stats[global_level].non_overlapping;
      if (!pyramid.IsMaterialized() && !provably_monotonic_ends) {
        return 0;
      }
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
  serial_present_runs.release();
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
  bytes += serial_present_runs.AllocatedBytes();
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
      VectorAllocatedBytes(entry_colors_) +
      VectorAllocatedBytes(xla_ops_entry_colors_);
  return static_cast<size_t>(
      std::min<uint64_t>(total, std::numeric_limits<size_t>::max()));
}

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
        minimap_schedule_dirty_ = true;
      }
    }
  }
  overview_fetched_data_time_range_ = fetched_data_time_range_;
  overview_data_time_range_ = data_time_range_;
  SaveOverviewRequestRange();
  overview_full_trace_loaded_ = full_trace_loaded_;
  overview_is_compacted_ = is_compacted_;
  overview_window_at_full_resolution_ = window_at_full_resolution_;
  if (minimap_schedule_dirty_) {
    SyncMinimapState();
  }
  MaybeResolvePendingCounterReveal();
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
      // Park `pending_counter_reveal_` across restore so
      // `RecordOverviewRequestRange` / `set_is_incremental_loading(false)`
      // do not resolve prematurely and synchronous `kCancelFetchData` cannot
      // clear it via `CancelPendingRefetch()`.
      std::optional<PendingCounterReveal> deferred_counter_reveal =
          std::move(pending_counter_reveal_);
      pending_counter_reveal_.reset();
      RecordOverviewRequestRange();
      set_is_incremental_loading(false);
      if (had_in_flight_refetch) {
        last_refetch_cancelled_by_overview_restore_ = true;
      }
      if (had_in_flight_refetch && event_callback_) {
        event_callback_(kCancelFetchData, EventData{});
      }
      pending_counter_reveal_ = std::move(deferred_counter_reveal);
      MaybeResolvePendingCounterReveal();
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

  // A track of the overview that is not in the current data gets the state
  // that the user chose for it, if any.
  const ExpandedStateMap expanded_states = GetExpandedStatesToRestore();
  auto& restored_groups = saved_full_overview_->data.groups;
  for (size_t i = 0; i < restored_groups.size(); ++i) {
    if (restored_groups[i].type != Group::Type::kFlame) {
      continue;
    }
    const GroupKey key = GetScopedGroupKey(restored_groups, i);
    const std::optional<GroupKey> alt_key =
        MakeAlternateTecGroupKey(restored_groups, i, key);
    if (const std::optional<bool> expanded = FindExpandedState(
            expanded_states, {key, restored_groups[i].is_async}, alt_key);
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
  pending_track_moves_.reset();
  mip_local_color_lut_group_ = nullptr;
  ClearZoomMipCache();
  UpdateLevelPositions(saved_full_overview_->data);
  ++data_epoch_;
  timeline_data_.ReleaseEntryMemory();
  timeline_data_ = std::move(saved_full_overview_->data);
  timeline_data_.RebuildLevelToGroupIndex();
  RestoreScrollAnchorForReload(scroll_anchor);
  entry_colors_ = std::move(saved_full_overview_->entry_colors);
  xla_ops_entry_colors_ = std::move(saved_full_overview_->xla_ops_entry_colors);
  group_accent_colors_ = std::move(saved_full_overview_->group_accent_colors);
  cached_trace_colors_version_ =
      saved_full_overview_->cached_trace_colors_version;
  cached_op_category_version_ =
      saved_full_overview_->cached_op_category_version;
  cached_palette_op_category_version_ =
      saved_full_overview_->cached_palette_op_category_version;
  counter_track_colors_dirty_ = true;
  level_mip_pyramids_ = std::move(saved_full_overview_->level_mip_pyramids);
  process_utilization_pyramids_ =
      std::move(saved_full_overview_->process_utilization_pyramids);
  RebuildProcessUtilizationIndex();
  process_utilization_all_built_ =
      saved_full_overview_->process_utilization_all_built;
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
  // Park `pending_counter_reveal_` across the restore body so intermediate
  // state resets (ClearCounterSelection, group_index_to_scroll_to_ = -1,
  // RecordOverviewRequestRange) finish first and synchronous
  // kCancelFetchData callbacks cannot clear it via CancelPendingRefetch().
  std::optional<PendingCounterReveal> deferred_counter_reveal =
      std::move(pending_counter_reveal_);
  pending_counter_reveal_.reset();
  {
    ScopedMinimapSyncDefer minimap_defer(*this);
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
    ClearCounterSelection();
    event_index_to_scroll_to_ = -1;
    group_index_to_scroll_to_ = -1;
    selected_event_indices_.clear();
    selected_counter_points_.clear();
    matching_event_indices_.clear();
    if (had_dependencies) {
      EmitSelectedEventDependencies();
    }
    if (!search_query_.empty()) {
      if (search_results_.empty()) {
        RecomputeSearchResults();
      } else {
        ReconcileSearchResultsAndSelection(
            /*saved_selection=*/std::nullopt, /*update_result_levels=*/true);
      }
    }
    if (data_time_range_.duration() > 0) {
      RecordOverviewRequestRange();
    } else {
      ClearRefetchTrackingState();
    }
    if (IsEntryColorsCacheStale()) {
      RefreshMipAndEntryColorsOnPaletteChange();
    } else {
      UploadGpuFlameInstances();
    }
    if (had_in_flight_refetch && event_callback_) {
      event_callback_(kCancelFetchData, EventData{});
    }
    minimap_schedule_dirty_ = true;
  }
  pending_counter_reveal_ = std::move(deferred_counter_reveal);
  MaybeResolvePendingCounterReveal();
  if (redraw_callback_) redraw_callback_();
  return true;
}

void Timeline::CancelPendingRefetch() {
  pending_counter_reveal_.reset();
  RestorePreRefetchState();
  last_failed_fetch_.reset();
  set_is_incremental_loading(false);
}

void Timeline::FailPendingRefetch() {
  pending_counter_reveal_.reset();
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
  return MakeEventColorLookup()(group, event_index);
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

void Timeline::ensure_process_utilization_pyramids_for_test() {
  if (!process_utilization_all_built_) {
    BuildProcessUtilizationPyramids();
  }
}

bool Timeline::TryAccumulateProcessUtilizationForTest(
    int start_level, int end_level, double px_per_time_unit_val, int num_bins,
    std::vector<Pixel>& out_bins) {
  utilization_bins_.assign(num_bins, 0.0f);
  const bool ok = TryAccumulateProcessUtilization(
      start_level, end_level, px_per_time_unit_val, num_bins);
  out_bins.assign(utilization_bins_.begin(),
                  utilization_bins_.begin() + num_bins);
  return ok;
}

void Timeline::DrawUtilizationAreaChartForTest(
    int group_index, int start_level, int end_level,
    double px_per_time_unit_val, const ImVec2& pos, Pixel group_height,
    ImDrawList* absl_nonnull draw_list) {
  DrawUtilizationAreaChart(group_index, start_level, end_level,
                           px_per_time_unit_val, pos, group_height, draw_list);
}

void Timeline::ResetForNewDataset(TrackStateReset track_state) {
  // Keep MaybeRequestData() silent until the next parse clears this flag.
  is_incremental_loading_ = true;
  is_refetch_in_flight_ = false;

  // Selection and hover.
  has_reported_single_selection_ = false;
  SetSelectionPanelState(SelectionPanelKind::kNone);
  SetSelectedEventIndex(-1);
  ClearCounterSelection();
  selected_event_indices_.clear();
  selected_counter_points_.clear();
  hovered_event_index_ = -1;
  last_reported_hovered_event_index_ = -1;
  temporary_highlights_.clear();
  event_index_to_scroll_to_ = -1;
  group_index_to_scroll_to_ = -1;

  // Search.
  search_query_.clear();
  ReleaseContainer(search_results_);
  matching_event_indices_.clear();
  current_search_result_index_ = -1;
  pending_navigation_event_id_.reset();
  pending_counter_reveal_.reset();

  // Time-range selection, bookmarks and in-progress interaction.
  selected_time_ranges_.clear();
  selected_time_range_labels_.clear();
  time_range_undo_stack_.clear();
  time_range_redo_stack_.clear();
  current_selected_time_range_.reset();
  time_range_resizing_state_.reset();
  bookmarks_.clear();
  bookmark_labels_.clear();
  occupied_overlay_pill_rects_.clear();
  overlay_pill_hit_targets_.clear();
  pressed_overlay_pill_.reset();
  overlay_pill_pressed_ = false;
  overlay_pill_hovered_this_frame_ = false;
  pointer_over_overlay_pill_ = false;
  CancelLabelResize();
  label_resizer_pressed_ = false;
  pointer_over_label_resizer_ = false;
  selection_start_pos_.reset();
  selection_end_pos_.reset();
  is_dragging_ = false;
  is_selecting_ = false;
  cleared_multi_selection_on_press_ = false;
  last_event_click_.reset();

  // Timeline player.
  is_playing_ = false;
  current_play_time_ = -1.0;

  // Data and layout caches.
  if (track_state == TrackStateReset::kClear) {
    hidden_track_names_.clear();
    pinned_track_names_.clear();
    user_unpinned_track_names_.clear();
    role_section_expanded_.clear();
    header_hidden_expanded_ = false;
    header_all_expanded_ = true;
    header_pinned_expanded_ = true;
  }
  ReleaseContainer(mip_local_color_lut_);
  mip_local_color_lut_group_ = nullptr;
  ClearSavedFullOverview();
  // Zero data ranges and reset minimap tracking before SetTimelineData({}) so
  // the reset does not emit a stale minimap update using the prior dataset's
  // bounds.
  fetched_data_time_range_ = TimeRange::Zero();
  data_time_range_ = TimeRange::Zero();
  last_fetch_request_range_ = TimeRange::Zero();
  last_fetch_request_range_is_from_request_ = false;
  loaded_request_visible_range_.reset();
  initial_auto_visible_range_.reset();
  minimap_dragging_ = false;
  minimap_streaming_active_ = false;
  has_minimap_schedule_ = false;
  minimap_schedule_dirty_ = true;
  last_minimap_data_start_ = -1.0;
  last_minimap_data_end_ = -1.0;
  last_minimap_visible_start_ = -1.0;
  last_minimap_visible_end_ = -1.0;
  last_minimap_label_width_ = -1.0f;
  last_minimap_palette_version_ = std::numeric_limits<uint64_t>::max();
  last_minimap_trace_version_ = std::numeric_limits<uint64_t>::max();
  SetTimelineData({});
  ReleaseContainer(dynamic_raw_scratch_);
  ReleaseContainer(dynamic_instant_scratch_);
  ReleaseContainer(dynamic_text_scratch_);
  ReleaseContainer(mip_outline_scratch_);
  should_restore_scroll_ = false;
  last_scroll_y_ = 0.0f;
  sticky_offset_ = 0.0f;
  // Draw() only rebuilds colors when the entry count changes.
  entry_colors_.clear();
  internal::ReleaseContainer(xla_ops_entry_colors_);
  op_name_to_category_.clear();
  ++op_category_version_;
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

  view_history_.Clear();
  observed_view_ = TimeRange::Zero();
  observed_view_since_ = absl::InfinitePast();
  observed_view_during_drag_ = false;
  observed_view_flushed_ = false;
  pending_history_scroll_view_.reset();
  SetVisibleRange(TimeRange::Zero());
  if ((!event_tooltip_enabled_ || minimap_enabled_) && event_callback_) {
    EventData clear_payload;
    clear_payload.try_emplace("dataStartUs", 0.0);
    clear_payload.try_emplace("dataEndUs", 0.0);
    clear_payload.try_emplace("visibleStartUs", 0.0);
    clear_payload.try_emplace("visibleEndUs", 0.0);
    event_callback_(kMinimapUpdated, clear_payload);
  }
  ReportViewHistoryChanges();
}

void Timeline::Draw() {
  MaybeRevealPendingTrackMoves();
  emitted_gpu_flame_batches_.clear();
  dynamic_flame_test_offset_ = 0;
  const size_t expected_colors_size =
      !timeline_data_.interned_string_pool.empty()
          ? timeline_data_.interned_string_pool.size()
          : timeline_data_.entry_names.size();
  if (IsEntryColorsCacheStale() ||
      entry_colors_.size() != expected_colors_size ||
      (IsOpCategoryColoringActive() &&
       xla_ops_entry_colors_.size() != expected_colors_size) ||
      group_accent_colors_.size() != timeline_data_.groups.size()) {
    RefreshMipAndEntryColorsOnPaletteChange();
  }
  RebuildCounterTrackColorsIfNeeded();
  bool needs_gpu_mip_upload =
      IsGpuFlameBatchingAvailable() && gpu_mip_upload_dirty_;
#ifdef __EMSCRIPTEN__
  needs_gpu_mip_upload =
      needs_gpu_mip_upload || (ImGui_ImplWGPU_IsFlameBatchingAvailable() &&
                               (!gpu_static_buffer_synced_ ||
                                ImGui_ImplWGPU_GetStaticFlameInstanceCount() !=
                                    uploaded_gpu_flame_instances_count_));
#endif
  if (needs_gpu_mip_upload) {
    UploadGpuFlameInstances();
  }
  UpdateViewHistory();
  ReportViewHistoryChanges();
  hovered_event_index_ = -1;
  hovered_group_index_ = -1;
  hovered_bundle_ = -1;
  hovered_counter_value_ = 0.0;
  event_clicked_this_frame_ = false;
  deferred_prompt_hovered_this_frame_ = false;
  overlay_pill_hovered_this_frame_ = false;
  if (is_resizing_label_column_ && !ImGui::IsMouseDown(0)) {
    is_resizing_label_column_ = false;
  }
  if (ImGui::IsMouseClicked(0)) {
    mouse_press_time_ = clock_();
    close_button_pressed_ = false;
    overlay_pill_pressed_ = false;
    label_resizer_pressed_ = false;
    pressed_overlay_pill_.reset();
    // If a blur-and-refocus click arrives before a frame without the button
    // held, cancel the stale interaction before pre-draw panning runs.
    if (is_dragging_) CancelActiveMouseInteraction();
    CancelLabelResize();
  }
  pointer_over_overlay_pill_ = IsPointerOverOverlayPill();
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

  // Apply an ongoing label-column resize before computing
  // `current_timeline_width_` and positioning `LabelResizer` so the ruler,
  // tracks, and splitter hit rect all stay in sync on the same frame.
  if (is_resizing_label_column_) {
    const Pixel max_label_width = std::max(
        10.0f, content_region_avail_width -
                   std::max(kTimelinePaddingRight,
                            kSplitterWidth - kSplitterOffset));
    label_width_ = std::clamp(label_width_ + ImGui::GetIO().MouseDelta.x, 10.0f,
                              max_label_width);
  }

  current_timeline_width_ =
      content_region_avail_width - label_width_ - kTimelinePaddingRight;

  // Apply ongoing mouse-drag pan before computing `px_per_time_unit_val` and
  // drawing ruler, grid, tracks, and overlays so all layers render at the
  // dragged viewport on the same frame without shear or cursor lag.
  if (is_dragging_ && ImGui::IsMouseDown(0) &&
      !time_range_resizing_state_.has_value() && !is_selecting_ &&
      mouse_mode_ != MouseMode::kZoom) {
    // Warn at the boundary only once the drag passes click jitter distance.
    is_mouse_drag_panning_ = true;
    Pan(-ImGui::GetIO().MouseDelta.x,
        /*warn_at_boundary=*/HasMovedBeyondClickDistance());
    is_mouse_drag_panning_ = false;
  }

  const double px_per_time_unit_val = px_per_time_unit(current_timeline_width_);
  const TickInfo tick_info = CalculateTickInfo(px_per_time_unit_val);

  const ImVec2 ruler_start_pos = ImGui::GetCursorPos();
  const ImVec2 ruler_start_screen_pos = ImGui::GetCursorScreenPos();
  ruler_screen_y_ = ruler_start_screen_pos.y;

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
  Pixel total_tracks_height =
      group_offsets_.empty() ? 0.0f : group_offsets_.back();
  if (pending_track_moves_) {
    // Preserve scroll space at the bottom until the pointer leaves the button.
    total_tracks_height =
        std::max(total_tracks_height, pending_track_moves_->content_height);
  }
  const Pixel resizer_height = ImGui::GetWindowHeight();
  const ImRect resizer_screen_rect(
      ImVec2(ruler_start_screen_pos.x + label_width_ - kSplitterOffset,
             ruler_start_screen_pos.y),
      ImVec2(ruler_start_screen_pos.x + label_width_ - kSplitterOffset +
                 kSplitterWidth,
             ruler_start_screen_pos.y + resizer_height));
  pointer_over_label_resizer_ =
      total_tracks_height > 0.0f && resizer_height > 0.0f && !is_dragging_ &&
      !is_dragging_track() && !minimap_dragging_ &&
      !pointer_over_overlay_pill_ &&
      resizer_screen_rect.Contains(ImGui::GetIO().MousePos);
  if (total_tracks_height > 0.0f) {
    // Always supply the authoritative content height before `BeginChild` so
    // ImGui does not inflate `ContentSize.y` from sticky pinned rows drawn at
    // `tracks_start_pos.y + sticky_offset_` when total track height shrinks,
    // and so `SetNextWindowScroll()` does not clamp against a stale height.
    ImGui::SetNextWindowContentSize(ImVec2(0.0f, total_tracks_height));
  }
  const bool restored_scroll_this_frame = should_restore_scroll_;
  if (should_restore_scroll_) {
    // Pass the target scroll offset *before* `BeginChild("Tracks")` so ImGui
    // commits the scroll on this frame rather than deferring `SetScrollY()` by
    // a frame. Passing `-1.0f` for X preserves any horizontal scroll position.
    ImGui::SetNextWindowScroll(ImVec2(-1.0f, last_scroll_y_));
    should_restore_scroll_ = false;
  }

  ImGui::BeginChild("Tracks", ImVec2(0, 0), 0,
                    ImGuiWindowFlags_NoScrollWithMouse);
  if (restored_scroll_this_frame && pending_history_scroll_view_.has_value()) {
    restored_view_scroll_y_ = ImGui::GetScrollY();
  }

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
  if (window_height > 0.0f) {
    measured_tracks_window_height_ = window_height;
  }

  // Compute sticky offset for the Pinned section when it fits within the
  // viewport budget and the user has scrolled past its natural top offset.
  sticky_offset_ = ComputeStickyOffset(scroll_y, window_height);
  // The input and data handlers below can change the layout before the shadow
  // under the band is drawn.
  const Pixel sticky_band_height = StickyBandHeight();

  bool pinned_section_toggled = false;
  if (sticky_offset_ > 0.0f) {
    const StickyTrackRowsResult sticky_result = DrawStickyTrackRows(
        tracks_start_pos, content_region_avail_width, px_per_time_unit_val,
        scroll_y, window_height);
    if (sticky_result.layout_changed) {
      needs_layout_update = true;
    }
    pinned_section_toggled = sticky_result.pinned_section_toggled;
  } else if (DrawTrackRows(0, flattened_groups_.size(), tracks_start_pos,
                           tracks_start_screen_pos, content_region_avail_width,
                           px_per_time_unit_val, scroll_y, window_height)) {
    needs_layout_update = true;
  }
  if (toggled_event_index_ != -1) {
    ToggleEventInMultiSelection(std::exchange(toggled_event_index_, -1));
  }
  HandlePlainEventClick();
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
  }

  if (!pointer_over_label_resizer_) {
    HandleEventDeselection();
  }

  // Handle continuous keyboard and mouse wheel input for timeline navigation.
  // These functions are called every frame to ensure smooth and responsive
  // interaction.
  // The performance impact is fine because HandleKeyboard/HandleWheel() only
  // performs lightweight checks and calculations.
  std::optional<Pixel> pending_press_origin_x;
  bool is_interacting =
      is_resizing_label_column_ ||
      (pointer_over_label_resizer_ && ImGui::IsMouseDown(0)) ||
      is_dragging_track() || minimap_dragging_ ||
      pending_track_moves_.has_value();
  if (!is_resizing_label_column_) {
    is_interacting |= HandleKeyboard();
    is_interacting |= HandleWheel();
    // The mouse is busy dragging the track or hovering the label resizer,
    // not panning, zooming, or selecting on the timeline.
    if (!is_dragging_track() && !pointer_over_label_resizer_) {
      is_interacting |= HandleMouse(pending_press_origin_x);
    }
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
    // Revealing deferred tracks in ProcessPendingScroll() can also set
    // should_restore_scroll_. Keep its new target in last_scroll_y_ instead
    // of overwriting it with ImGui's stale scroll position.
    if (!should_restore_scroll_) {
      last_scroll_y_ = ImGui::GetScrollY();
      ClearPendingHistoryScrollIfScrolled();
    }
  }
  ImGui::EndChild();

  // Handle label resizing manually since we removed the table.
  is_resizer_hovered =
      DrawLabelResizer(ruler_start_pos, resizer_height, total_tracks_height,
                       pending_press_origin_x);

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
  // once they are scrolled underneath it. A sticky Pinned section docks to the
  // ruler, so the shadow moves to its bottom edge.
  if (last_scroll_y_ > 0.0f) {
    DrawDropShadow(ImGui::GetWindowDrawList(), ruler_start_screen_pos.x,
                   ruler_start_screen_pos.x + content_region_avail_width,
                   ruler_start_screen_pos.y + kRulerHeight + sticky_band_height,
                   kStickyHeaderShadowHeight, kStickyHeaderShadowOpacity);
  }
  // `DrawFlows` and `DrawSelectedTimeRanges` should be called after all other
  // timeline content (events, ruler, etc.) has been drawn. This ensures that
  // flow lines and selected time ranges are rendered on top of everything
  // else within the current ImGui window, without affecting global foreground
  // elements like tooltips.
  DrawFlows(current_timeline_width_, tracks_start_screen_pos.y);
  DrawDependencyArrows(current_timeline_width_, tracks_start_screen_pos.y);
  occupied_overlay_pill_rects_.clear();
  overlay_pill_hit_targets_.clear();
  DrawSelectedTimeRanges(current_timeline_width_, px_per_time_unit_val);
  DrawBookmarks(current_timeline_width_, px_per_time_unit_val);
  DrawTemporaryHighlight(current_timeline_width_, tracks_start_screen_pos.y);
  ProcessOverlayPillInteractions();
  // A press on a close button or editable overlay pill does not start a pan,
  // a selection or a resize as well.
  if (pending_press_origin_x.has_value()) {
    if (!close_button_pressed_ && !overlay_pill_pressed_) {
      HandleMouseDown(*pending_press_origin_x);
    }
  }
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
  Pixel split_x = std::floor(ruler_start_screen_pos.x + label_width_) + 0.5f;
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

  if (overlay_pill_hovered_this_frame_) {
    hovered_event_index_ = -1;
    hovered_group_index_ = -1;
    hovered_bundle_ = -1;
  }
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

  SyncMinimapState();

  if (needs_layout_update) {
    pending_history_scroll_view_.reset();
    UpdateLevelPositions(timeline_data_);
    if (pinned_section_toggled) {
      UnstickPinnedSectionIfTooTall();
    }
    if (redraw_callback_) redraw_callback_();
  } else if ((motion_in_progress_ ||
              IsPointerOverOverlayPill() != pointer_over_overlay_pill_) &&
             redraw_callback_) {
    // Keep rendering frames until all motion settles and pill hover state
    // matches the freshly rebuilt overlay hit targets.
    redraw_callback_();
  }
}

void Timeline::CancelLabelResize() {
  if (is_resizing_label_column_ && ImGui::GetCurrentContext() != nullptr) {
    ImGui::ClearActiveID();
    ImGui::SetKeyOwner(ImGuiKey_MouseLeft, ImGuiKeyOwner_NoOwner);
  }
  is_resizing_label_column_ = false;
}

bool Timeline::DrawLabelResizer(const ImVec2& ruler_start_pos,
                                Pixel resizer_height, Pixel total_tracks_height,
                                std::optional<Pixel>& pending_press_origin_x) {
  const bool was_resizing = is_resizing_label_column_;
  is_resizing_label_column_ = false;
  if (total_tracks_height <= 0.0f || resizer_height <= 0.0f) {
    return false;
  }

  // Placed in a transparent sibling child window declared after "Tracks" so it
  // sits above per-track `TimelineChild_*` windows across both the ruler and
  // tracks areas. Rather than toggling `ImGuiWindowFlags_NoInputs` (which
  // introduces a 1-frame hit-test lag in `ImGui::NewFrame()`), gate the
  // invisible button submission on `allow_resizer_input`.
  ImGui::SetCursorPos(ImVec2(
      ruler_start_pos.x + label_width_ - kSplitterOffset, ruler_start_pos.y));
  const ImGuiWindowFlags resizer_flags =
      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
      ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
      ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoSavedSettings |
      ImGuiWindowFlags_NoBackground;
  const bool allow_resizer_input =
      was_resizing || (!is_dragging_ && !is_dragging_track() &&
                       !minimap_dragging_ && !pointer_over_overlay_pill_);
  bool is_resizer_hovered = false;
  if (ImGui::BeginChild("LabelResizer", ImVec2(kSplitterWidth, resizer_height),
                        0, resizer_flags) &&
      allow_resizer_input) {
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
    ImGui::InvisibleButton("##LabelResizer",
                           ImVec2(kSplitterWidth, resizer_height));
    ImGui::PopItemFlag();
    if (ImGui::IsItemActive()) {
      is_resizing_label_column_ = true;
      label_resizer_pressed_ = true;
      pending_press_origin_x.reset();
    }
    is_resizer_hovered = ImGui::IsItemHovered();
    if (is_resizer_hovered || is_resizing_label_column_) {
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
    if (is_resizer_hovered && !is_resizing_label_column_) {
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ShowCardTooltip(kDragToResizeTooltip);
        // Dear ImGui hides a newly opened auto-fit tooltip for one measurement
        // frame; keep pumping frames until it is visible.
        const ImGuiWindow* const tooltip =
            ImGui::GetCurrentContext()->TooltipPreviousWindow;
        if (tooltip == nullptr || tooltip->Hidden) {
          motion_in_progress_ = true;
        }
      } else {
        // Pump frames under the demand-driven scheduler until the hover-tooltip
        // delay elapses.
        motion_in_progress_ = true;
      }
    }
  }
  ImGui::EndChild();
  return is_resizer_hovered;
}

bool Timeline::DrawTrackRows(size_t begin, size_t end,
                             const ImVec2& tracks_start_pos,
                             const ImVec2& tracks_start_screen_pos,
                             Pixel content_region_avail_width,
                             double px_per_time_unit_val, Pixel view_top,
                             Pixel view_height) {
  bool needs_layout_update = false;
  // Find first visible item or item intersecting view_top using binary search.
  // Rows tucked away by an accordion transition break the ordering the search
  // relies on, so transitions (which last a few frames) scan from the start.
  const auto first = flattened_groups_.begin() + begin;
  const auto last = flattened_groups_.begin() + end;
  auto it = layout_transition_.active
                ? first
                : std::lower_bound(first, last, view_top,
                                   [this](const Group* group, Pixel y) {
                                     return this->GetGroupBottom(group) < y;
                                   });

  // Draw visible groups.
  for (; it != last; ++it) {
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
    if (group_top > view_top + view_height) {
      if (!layout_transition_.active) {
        // NOMUTANTS(SBR): Equivalent viewport-culling early exit; group_top is
        // monotonically non-decreasing when !layout_transition_.active.
        break;
      }
      continue;
    }
    const Pixel group_bottom = GetGroupBottom(group_ptr);
    if (group_bottom < view_top) {
      // Rows above the viewport (only reachable while scanning linearly during
      // a transition; the binary search skips them).
      continue;
    }

    if (is_header) {
      // The "Hidden" and "Pinned" headers have no row while their sections
      // have no processes.
      if (group_bottom > group_top &&
          DrawHeaderRow(group_ptr, tracks_start_screen_pos, group_top,
                        group_bottom)) {
        needs_layout_update = true;
      }
      continue;
    }

    if (DrawTrackRow(group_index, tracks_start_pos, tracks_start_screen_pos,
                     content_region_avail_width, px_per_time_unit_val, view_top,
                     view_height)) {
      needs_layout_update = true;
    }
  }
  return needs_layout_update;
}

Timeline::StickyTrackRowsResult Timeline::DrawStickyTrackRows(
    const ImVec2& tracks_start_pos, Pixel content_region_avail_width,
    double px_per_time_unit_val, Pixel scroll_y, Pixel window_height) {
  const Pixel band_height = StickyBandHeight();
  const ImVec2 window_min = ImGui::GetWindowPos();
  const ImVec2 window_max(window_min.x + ImGui::GetWindowWidth(),
                          window_min.y + window_height);
  const Pixel band_bottom = window_min.y + band_height;

  // The tracks underneath are clipped to below the band rather than covered by
  // it: this also keeps them from reacting to the pointer there, and lets the
  // grid lines show between the pinned rows. The Hidden section is above the
  // Pinned section, so it is out of view.
  ImGui::PushClipRect(ImVec2(window_min.x, band_bottom), window_max,
                      /*intersect_with_current_clip_rect=*/true);
  StickyTrackRowsResult result;
  result.layout_changed =
      DrawTrackRows(header_all_index_, flattened_groups_.size(),
                    tracks_start_pos, tracks_start_screen_pos_,
                    content_region_avail_width, px_per_time_unit_val,
                    scroll_y + band_height, window_height - band_height);
  ImGui::PopClipRect();

  // Draw the Pinned section as if the track area started `sticky_offset_`
  // lower. Row helpers read the origin from `tracks_start_screen_pos_`.
  const ImVec2 scrolled_screen_pos = tracks_start_screen_pos_;
  tracks_start_screen_pos_.y += sticky_offset_;
  ImGui::PushClipRect(window_min, ImVec2(window_max.x, band_bottom),
                      /*intersect_with_current_clip_rect=*/true);
  if (DrawTrackRows(
          header_pinned_index_, header_all_index_,
          ImVec2(tracks_start_pos.x, tracks_start_pos.y + sticky_offset_),
          tracks_start_screen_pos_, content_region_avail_width,
          px_per_time_unit_val, scroll_y - sticky_offset_, band_height)) {
    result.layout_changed = true;
    result.pinned_section_toggled = true;
  }
  ImGui::PopClipRect();
  tracks_start_screen_pos_ = scrolled_screen_pos;
  return result;
}

void Timeline::UnstickPinnedSectionIfTooTall() {
  const Pixel settled_height = layout_transition_.active
                                   ? layout_transition_.to_header_offsets[2] -
                                         layout_transition_.to_header_offsets[1]
                                   : PinnedSectionHeight();
  if (settled_height <=
      last_tracks_window_height_ * kMaxStickyPinnedViewportRatio) {
    return;
  }
  // The sticky rows are drawn as if scrolled to the top of the section, so
  // scrolling there leaves them, and the pointer over them, where they are.
  last_scroll_y_ = header_pinned_offset_;
  should_restore_scroll_ = true;
}

bool Timeline::DrawHeaderRow(const Group* group_ptr,
                             const ImVec2& tracks_start_screen_pos,
                             Pixel group_top, Pixel group_bottom) {
  int header_id = kAllHeaderId;
  bool* expanded = &header_all_expanded_;
  HeaderSection section = HeaderSection::kAll;
  if (group_ptr->name == kHiddenHeaderName) {
    header_id = kHiddenHeaderId;
    expanded = &header_hidden_expanded_;
    section = HeaderSection::kHidden;
  } else if (group_ptr->name == kPinnedHeaderName) {
    header_id = kPinnedHeaderId;
    expanded = &header_pinned_expanded_;
    section = HeaderSection::kPinned;
  }
  const int role_index = RoleHeaderIndex(group_ptr);
  if (role_index >= 0) {
    header_id = kRoleHeaderIdBase + role_index;
    expanded = &role_section_expanded_.try_emplace(group_ptr->role, true)
                    .first->second;
  }
  ImGui::PushID(header_id);

  const ImVec2 row_min(tracks_start_screen_pos.x,
                       tracks_start_screen_pos.y + group_top);
  const ImVec2 row_max(tracks_start_screen_pos.x + label_width_,
                       tracks_start_screen_pos.y + group_bottom);
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  const HeaderAggregateState& state =
      role_index >= 0 ? role_header_states_[role_index]
                      : header_section_states_[static_cast<size_t>(section)];
  const int process_count = state.process_count;

  // The header row is a single hit target that toggles the section. It stops
  // short of the label resizer (and the Collapse/Expand All button when
  // present), which are submitted later and have their own hit targets.
  const Pixel trailing_width =
      state.any_expandable ? CalculateTrailingButtonsWidth(1) : 0.0f;
  const Pixel hit_right = row_max.x - kSplitterOffset - trailing_width;
  bool toggled = false;
  bool hovered = false;
  if (hit_right > row_min.x && row_max.y > row_min.y) {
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
      !is_resizing_label_column_ && !is_dragging_track();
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
  if (role_index >= 0) {
    DrawRoleHeaderBackground(draw_list, group_ptr->role, row_min, row_max,
                             foreground_color);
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

  const Pixel label_x = row_min.x + kTrackLabelPaddingLeft +
                        kTrackChevronSlotWidth + kTrackLabelGap * 0.5f;
  if (role_index >= 0) {
    DrawRoleHeaderLabel(draw_list, group_ptr->name, process_count, label_x,
                        center_y, row_max.x - kSplitterOffset - trailing_width,
                        foreground_color, muted_color);
  } else {
    ImFont* const name_font = traceviewer::fonts::label_medium_strong;
    const ImVec2 name_pos(
        label_x, std::round(center_y - FontLineHeight(name_font) * 0.5f));
    const Pixel name_width = DrawSpacedUppercaseText(
        draw_list, name_font, group_ptr->name, name_pos, muted_color);
    // AlphaNum formats into an inline buffer, avoiding a per-frame allocation.
    const absl::AlphaNum count_text(process_count);
    DrawCountChip(draw_list, count_text.Piece(),
                  name_pos.x + name_width + kTrackLabelGap +
                      CountChipWidth(count_text.Piece()),
                  center_y,
                  WithOpacity(foreground_color, kTrackCountChipOpacity),
                  muted_color);
  }

  bool layout_changed = toggled;
  if (state.any_expandable) {
    ImGui::SetCursorScreenPos(
        ImVec2(row_max.x - kSplitterOffset - trailing_width, row_min.y));
    const IconButtonState btn = TrackIconButton(
        "##collapse_expand_all", row_max.y - row_min.y, /*active=*/false,
        state.all_expanded ? kCollapseAllTrackTooltip : kExpandAllTrackTooltip,
        foreground_color, [this](ImGuiID id, bool is_hovered) {
          return HoverFade(id, is_hovered);
        });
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
  // The rows of a sticky Pinned section are drawn as if scrolled to its top.
  const Pixel scroll_y = ImGui::GetScrollY() -
                         (header_id == kPinnedHeaderId ? sticky_offset_ : 0.0f);
  const Pixel viewport_bottom = scroll_y + ImGui::GetWindowHeight();
  std::vector<int> section_processes;
  auto it = absl::c_find(flattened_groups_, header_group);
  if (it != flattened_groups_.end()) {
    for (++it; it != flattened_groups_.end() && !IsVirtualHeader(*it); ++it) {
      if ((*it)->nesting_level != kProcessNestingLevel) continue;
      const int group_idx = GetGroupIndex(*it);
      if (!IsGroupExpandable(group_idx, timeline_data_)) continue;
      // A process that is already in the target state is saved too: it may be
      // in that state only by default.
      section_processes.push_back(group_idx);
      if (timeline_data_.groups[group_idx].expanded != target_expanded) {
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
  SaveExpandedStates(section_processes);
  // Keep the collapsed process list visible in All and role sections, but fold
  // Pinned and Hidden.
  const bool keep_section_open_on_collapse =
      header_id == kAllHeaderId || RoleHeaderIndex(header_group) >= 0;
  if (section_expanded != target_expanded &&
      (target_expanded || !keep_section_open_on_collapse)) {
    BeginExpandToggleMotion(header_id, section_expanded);
    section_expanded = target_expanded;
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
  const Pixel label_right = row_left + label_width_ - kSplitterOffset;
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
  if (hit_right > row_left && row_height > 0.0f) {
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
      !is_resizing_label_column_ && !is_dragging_track();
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
      SaveExpandedStates({group_index});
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
  const Pixel splitter_x = row_left + label_width_;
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
  // Threads that the backend pins carry a "Pinned" badge after their name.
  if (group.htv_pinned && !is_process &&
      text_right - CountChipWidth(kPinnedBadge) >= text_left) {
    text_right =
        DrawCountChip(draw_list, kPinnedBadge, text_right, first_line_center_y,
                      WithOpacity(foreground_color, kTrackCountChipOpacity),
                      name_color) -
        kTrackLabelGap;
  }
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
  if (ShouldShowTrackReorderHandle(group_index)) {
    // The drag handle is the rightmost icon button of the label column.
    ImGui::SetCursorPos(
        ImVec2(tracks_start_pos.x + label_width_ - kSplitterOffset -
                   kTrackIconButtonMarginRight - kTrackIconButtonSize,
               tracks_start_pos.y + group_offsets_[group_index]));
    DrawTrackReorderHandle(group_index, first_line_height);
  }

  ImGui::SetCursorPos(ImVec2(tracks_start_pos.x + label_width_,
                             tracks_start_pos.y + group_offsets_[group_index]));

  if (is_collapsed) {
    DrawGroupPreview(group_index, px_per_time_unit_val);
  } else {
    DrawGroup(group_index, px_per_time_unit_val, scroll_y, window_height);
  }
  if (group.events_deferred) {
    DrawDeferredTrackPrompt(group_index,
                            ImVec2(splitter_x + kSplitterWidth, row_top),
                            ImVec2(row_right, row_bottom), canvas_row_hovered);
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
  // Releasing the mouse to drop a dragged track or over the label splitter is
  // not a header click (completed label resizes are filtered by
  // `IsReleaseAClick()` via `label_resizer_pressed_`).
  if (is_dragging_track() || pointer_over_label_resizer_) {
    return false;
  }

  const Pixel timeline_start_x = tracks_start_screen_pos.x + label_width_;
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

  // Check for mouse click release.
  if (ConsumeTrackClick()) {
    BeginExpandToggleMotion(group_index, group.expanded);
    group.expanded = !group.expanded;
    SaveExpandedStates({group_index});
    return true;
  }

  return false;
}

bool Timeline::ConsumeTrackClick() {
  if (!ImGui::IsMouseReleased(ImGuiMouseButton_Left) || !IsReleaseAClick()) {
    return false;
  }
  if (cleared_multi_selection_on_press_) {
    cleared_multi_selection_on_press_ = false;
    CalculateAndEmitMetrics();
  }
  event_clicked_this_frame_ = true;
  return true;
}

void Timeline::DrawDeferredTrackPrompt(int group_index, const ImVec2& min,
                                       const ImVec2& max, bool hovered) {
  // NOMUTANTS(LCR): Defensive early-out to skip drawing into an empty rect.
  if (max.x <= min.x || max.y <= min.y) return;
  const ImU32 foreground_color =
      palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
  ImFont* const font = traceviewer::fonts::label_small;
  DrawTextWithEllipsis(
      font, kDeferredTrackPrompt,
      WithOpacity(foreground_color, hovered ? kTrackSecondaryTextOpacity
                                            : kTrackMutedTextOpacity),
      ImVec2(min.x + kTrackLabelPaddingLeft,
             std::round(min.y + (std::min(max.y - min.y, kEventHeight) -
                                 FontLineHeight(font)) *
                                    0.5f)),
      max.x);
  // Like process header clicks, this ignores the canvas drag state that the
  // press starts, so it checks the pointer position directly.
  if (is_dragging_track() || is_resizing_label_column_ ||
      !ImGui::IsMouseHoveringRect(min, max)) {
    return;
  }
  deferred_prompt_hovered_this_frame_ = true;
  ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  // Loading the track must not clear the current event selection.
  if (!ImGui::GetIO().KeyCtrl && !ImGui::GetIO().KeySuper &&
      ConsumeTrackClick()) {
    RequestHtvTrackLoad(group_index);
  }
}

void Timeline::RequestHtvTrackLoad(int group_index) {
  if (group_index < 0 ||
      static_cast<size_t>(group_index) >= timeline_data_.groups.size()) {
    return;
  }
  const Group& group = timeline_data_.groups[group_index];
  if (!group.events_deferred || !event_callback_) return;
  const TimeRange& visible = visible_range();
  EventData event_data;
  event_data.try_emplace(kHtvLoadTrackPid, group.pid);
  event_data.try_emplace(kHtvLoadTrackTid, group.tid);
  event_data.try_emplace(kHtvLoadTrackPinned, group.htv_pinned);
  event_data.try_emplace(kFetchDataStart, MicrosToMillis(visible.start()));
  event_data.try_emplace(kFetchDataEnd, MicrosToMillis(visible.end()));
  event_callback_(kHtvLoadTrack, event_data);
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
  const bool right_clipped = right > timeline_right_boundary;

  return {clipped_left, top, clipped_right, bottom, right_clipped};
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
  // The CPU fine clip rect in DrawEventName will handle the right boundary
  // clipping.
  const Pixel text_x_clipped = std::max(text_x, event_rect.left);

  return ImVec2(text_x_clipped, text_y);
}

absl::string_view Timeline::GetTextForDisplay(
    absl::string_view event_name ABSL_ATTRIBUTE_LIFETIME_BOUND,
    Pixel available_width,
    char* absl_nullable buf ABSL_ATTRIBUTE_LIFETIME_BOUND,
    size_t buf_size) const {
  if (buf == nullptr || buf_size == 0) return "";
  if (event_name.empty() || !(available_width > 0.0f)) return "";

  ImFontBaked* baked = nullptr;
  float font_size = 0.0f;
  if (ImGui::GetCurrentContext() != nullptr) {
    ImFont* const font = ImGui::GetFont();
    font_size = ImGui::GetFontSize();
    if (font != nullptr && font_size > 0.0f) {
      baked = font->GetFontBaked(font_size);
    }
  }
  const size_t max_prefix_bytes =
      (buf_size > kEllipsisAndNulSize) ? (buf_size - kEllipsisAndNulSize) : 0;
  // Deliberately bypass `GetTextSize()` when a baked ImGui font is active so
  // hot flame-chart draws measure each label in a single pass; see
  // `FindFittingPrefixWithBakedFont` for the ImGui parity invariants.
  const TextFitResult fit =
      (baked != nullptr)
          ? FindFittingPrefixWithBakedFont(*baked, font_size, event_name,
                                           available_width, max_prefix_bytes)
          : FindFittingPrefixWithTextSize(
                event_name, available_width, max_prefix_bytes,
                [this](absl::string_view s) { return GetTextSize(s); });
  if (fit.fits_entirely) {
    return event_name;
  }
  return FormatTruncatedText(event_name.substr(0, fit.fit_len), buf, buf_size);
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
  if (!is_hover) {
    if (const Microseconds self_ts = timeline_data_.GetEntrySelfTime(idx);
        self_ts >= 0.0 && self_ts < total_ts) {
      event_data.try_emplace(kEventSelectedSelfTime, self_ts);
    }
  }
  const int level = timeline_data_.GetEntryLevelSafe(idx);
  const Group* const grp = timeline_data_.FindGroupForLevel(level);
  if (level >= 0) {
    ProcessId pid = 0;
    if (grp != nullptr) {
      pid = grp->pid;
      event_data.try_emplace(kEventSelectedTrackName, grp->name);
    }
    event_data.try_emplace(kEventSelectedPid, static_cast<double>(pid));
  }
  if (timeline_data_.HasEntryArgs(event_index)) {
    const absl::flat_hash_map<std::string, std::string> args =
        timeline_data_.GetEntryArgs(event_index);
    if (const auto it = args.find("uid");
        it != args.end() && !it->second.empty()) {
      event_data.try_emplace(kEventSelectedUid, it->second);
    } else if (timeline_data_.HasSerial(idx)) {
      event_data.try_emplace(kEventSelectedUid, std::string("0"));
    }
    const auto mod = args.find(kHloModule);
    if (mod != args.end()) {
      event_data.try_emplace(kEventSelectedHloModuleName, mod->second);
    }
    if (!is_hover && grp != nullptr &&
        (mod == args.end() || mod->second.empty() ||
         mod->second == kHloModuleDefault || mod->second == "NO_MODULE")) {
      const int run = timeline_data_.FindContainingModule(*grp, start_ts);
      if (run >= 0) {
        event_data.try_emplace(kEventSelectedContainingModuleName,
                               std::string(GetEventName(run)));
      }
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
  has_reported_single_selection_ = true;
  SetSelectionPanelState(SelectionPanelKind::kNonTimeRange);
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
  RevealEvent(indices.front());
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
  if (!event_callback_) return;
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

  std::optional<TimeRange> target_range;
  if (time_left > end) {
    double delta = time_left - end + min_entry_time_window;
    target_range = TimeRange{time_left - delta, time_right - delta};
  } else if (time_right < start) {
    double delta = start - time_right + min_entry_time_window;
    target_range = TimeRange{time_left + delta, time_right + delta};
  }

  // Capture the pre-jump view scroll anchor before expanding tracks mutates
  // the layout, only when this reveal will actually navigate to a new range.
  if (target_range.has_value() &&
      !AreViewRangesClose(*target_range, observed_view_)) {
    FlushObservedViewIfSettled();
  }
  SelectSingleEventForNavigation(event_index);

  if (target_range.has_value()) {
    SetVisibleRange(*target_range, /*animate=*/true);
  }

  EmitEventSelected(event_index);
}

void Timeline::SelectSingleEventForNavigation(int event_index) {
  pending_counter_reveal_.reset();
  ClearMultiSelection();
  SetSelectedEventIndex(event_index);
  ClearCounterSelection();
  event_index_to_scroll_to_ = event_index;
  ExpandRelatedTracks(event_index);
}

void Timeline::RevealEvent(int index, absl::string_view name,
                           Microseconds start_us, Microseconds duration_us) {
  // Tolerance in microseconds to accommodate floating-point conversion jitter
  // across the JavaScript/WASM boundary (e.g. double precision differences).
  constexpr Microseconds kTimestampToleranceUs = 1.0;
  // Tried first: short events with the same name can be less than
  // `kTimestampToleranceUs` apart, and `index` can be from before a data
  // update.
  constexpr Microseconds kExactTimestampToleranceUs = 0.001;
  // Per-level candidate cap for the second look at levels where the default cap
  // of `FindEventByIdentity` hid a match.
  constexpr size_t kMaxFallbackCandidatesPerLevel = 4096;

  const EventIdentity identity = {
      .name = name, .start_us = start_us, .duration_us = duration_us};
  // The selection metrics report the NaN duration of instant events as 0.
  std::optional<EventIdentity> alternate_identity;
  if (ClampNonNegativeDuration(duration_us) == 0.0) {
    alternate_identity = EventIdentity{
        .name = name,
        .start_us = start_us,
        .duration_us = std::isnan(duration_us)
                           ? 0.0
                           : std::numeric_limits<Microseconds>::quiet_NaN()};
  }

  const auto matches_at = [&](int event_index, Microseconds tolerance_us) {
    return MatchesEventIdentity(timeline_data_, event_index, identity,
                                tolerance_us) ||
           (alternate_identity.has_value() &&
            MatchesEventIdentity(timeline_data_, event_index,
                                 *alternate_identity, tolerance_us));
  };

  const auto find_by_identity = [&](const EventIdentity& candidate,
                                    Microseconds tolerance_us) -> int {
    EventLookupResult result =
        FindEventByIdentity(timeline_data_, candidate, tolerance_us);
    // Look for an exact match first, so that a burst of earlier near events
    // cannot use up the cap before the events at `start_us` are inspected.
    if (result.exact_candidates_truncated &&
        !MatchesEventIdentity(timeline_data_, result.first_match_index,
                              candidate, /*tolerance_us=*/0.0)) {
      const EventLookupResult exact_result =
          FindEventByIdentity(timeline_data_, candidate, /*tolerance_us=*/0.0,
                              kMaxFallbackCandidatesPerLevel);
      if (exact_result.first_match_index != -1) {
        return exact_result.first_match_index;
      }
    }
    if (result.first_match_index == -1 && result.near_candidates_truncated) {
      result = FindEventByIdentity(timeline_data_, candidate, tolerance_us,
                                   kMaxFallbackCandidatesPerLevel);
    }
    // Preserve first-match tie-breaking for legacy 4-arg callers (e.g. flow
    // navigation on integer-us traces that omit pid/track).
    return result.first_match_index;
  };

  const bool can_use_index =
      timeline_data_.all_levels_start_sorted &&
      timeline_data_.total_levels() > 0 &&
      (timeline_data_.HasContiguousLevelOrder() ||
       (timeline_data_.level_event_indices.size() ==
            timeline_data_.total_events() &&
        timeline_data_.level_offsets.back() == timeline_data_.total_events()));

  int target_index = -1;
  if (matches_at(index, kExactTimestampToleranceUs)) {
    target_index = index;
  } else if (can_use_index) {
    // Try tight tolerance across both primary and alternate instant-event
    // identities first so a nearby short slice or stale index cannot shadow an
    // exact match, and busy levels do not overflow the candidate cap.
    target_index = find_by_identity(identity, kExactTimestampToleranceUs);
    if (target_index == -1 && alternate_identity.has_value()) {
      target_index =
          find_by_identity(*alternate_identity, kExactTimestampToleranceUs);
    }
    if (target_index == -1 && matches_at(index, kTimestampToleranceUs)) {
      target_index = index;
    }
    if (target_index == -1) {
      target_index = find_by_identity(identity, kTimestampToleranceUs);
    }
    if (target_index == -1 && alternate_identity.has_value()) {
      target_index =
          find_by_identity(*alternate_identity, kTimestampToleranceUs);
    }
  } else {
    // Fallback for unsorted or unindexed data that FindEventByIdentity skips.
    // Prefers a tight match (and exact within it) over the hinted approximate
    // `index`, and `index` over an arbitrary approximate match.
    int tight_index = -1;
    int approx_index = matches_at(index, kTimestampToleranceUs) ? index : -1;
    const int timed_event_count =
        static_cast<int>(timeline_data_.TimedEventCount());
    for (int i = 0; i < timed_event_count; ++i) {
      if (!matches_at(i, kTimestampToleranceUs)) {
        continue;
      }
      if (matches_at(i, /*tolerance_us=*/0.0)) {
        tight_index = i;
        break;
      }
      if (tight_index == -1 && matches_at(i, kExactTimestampToleranceUs)) {
        tight_index = i;
      }
      if (approx_index == -1) {
        approx_index = i;
      }
    }
    target_index = tight_index != -1 ? tight_index : approx_index;
  }

  if (target_index != -1) {
    RevealEvent(target_index);
  } else {
    ShowNavigationWarningNotification("Event not found");
  }
}

EventLookupStatus Timeline::RevealEventByIdentity(
    const EventIdentity& identity) {
  const EventLookupResult result =
      FindEventByIdentity(timeline_data_, identity);
  if (result.status == EventLookupStatus::kFound) {
    RevealEvent(result.event_index);
  }
  return result.status;
}

TimeRange Timeline::ComputeEventNavigationRange(const TimeRange& span,
                                                bool keep_span_visible) const {
  // Set the visible duration to 2.5 times the span's duration to provide
  // context around the event(s), clamped between 10us and 5s to prevent
  // zooming in too far on short events or out too far on long events.
  Microseconds duration = std::clamp(
      span.duration() * kEventNavigationZoomFactor,
      kEventNavigationMinDurationMicros, kEventNavigationMaxDurationMicros);
  if (keep_span_visible) {
    duration = std::max(span.duration(), duration);
  }
  const Microseconds center = span.center();
  TimeRange new_range = {center - duration / 2.0, center + duration / 2.0};
  ConstrainTimeRange(new_range);
  return new_range;
}

void Timeline::ZoomEvent(int event_index) {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount()) {
    LOG(ERROR) << "Invalid event index: " << event_index;
    return;
  }

  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  // Instant events can have a NaN duration.
  const Microseconds event_duration =
      ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
  const TimeRange new_range = ComputeEventNavigationRange(
      TimeRange(start, start + event_duration), /*keep_span_visible=*/false);

  // Capture the pre-jump view scroll anchor before expanding tracks mutates
  // the layout, only when this zoom will actually navigate to a new range.
  if (!AreViewRangesClose(new_range, observed_view_)) {
    FlushObservedViewIfSettled();
  }
  SelectSingleEventForNavigation(event_index);

  SetVisibleRange(new_range, /*animate=*/true);

  EmitEventSelected(event_index);
}

bool Timeline::ZoomToSelection() {
  if (selected_event_index_ != -1) {
    ZoomEvent(selected_event_index_);
    return true;
  }
  if (selected_event_indices_.empty()) return false;
  // Like `ZoomEvent()`, center on instant events instead of padding them.
  const std::optional<TimeRange> selection =
      GetSelectionTimeRange(/*fallback_duration=*/0.0);
  if (!selection.has_value()) return false;
  pending_counter_reveal_.reset();
  SetVisibleRange(
      ComputeEventNavigationRange(*selection, /*keep_span_visible=*/true),
      /*animate=*/true);
  return true;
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

namespace {

std::optional<TimeRange> ComputeSelectionBoundingRange(
    const FlameChartTimelineData& timeline_data,
    const EntryBitset& selected_event_indices,
    absl::Span<const std::pair<int, int>> selected_counter_points,
    int selected_event_index, Microseconds fallback_duration) {
  const auto resolve_duration = [&](Microseconds raw_duration) -> Microseconds {
    const Microseconds duration = ClampNonNegativeDuration(raw_duration);
    return duration > 0.0 ? duration : fallback_duration;
  };
  if (!selected_event_indices.empty() || !selected_counter_points.empty()) {
    const size_t num_entries = timeline_data.TimedEventCount();
    Microseconds min_start = std::numeric_limits<Microseconds>::infinity();
    Microseconds max_end = -std::numeric_limits<Microseconds>::infinity();

    selected_event_indices.ForEachSetBit([&](int idx) {
      if (static_cast<size_t>(idx) < num_entries) {
        const Microseconds start = timeline_data.EntryStartUs(idx);
        if (!std::isfinite(start)) return;
        const Microseconds duration =
            resolve_duration(timeline_data.EntryTotalUs(idx));
        min_start = std::min(min_start, start);
        max_end = std::max(max_end, start + duration);
      }
    });
    for (const auto& [group_idx, sample_idx] : selected_counter_points) {
      const auto it = timeline_data.counter_data_by_group_index.find(group_idx);
      if (it == timeline_data.counter_data_by_group_index.end()) continue;
      if (sample_idx >= 0 &&
          static_cast<size_t>(sample_idx) < it->second.timestamps.size()) {
        const Microseconds ts = it->second.timestamps[sample_idx];
        if (!std::isfinite(ts)) continue;
        min_start = std::min(min_start, ts);
        max_end = std::max(max_end, ts);
      }
    }
    if (min_start <= max_end) {
      return TimeRange(min_start, max_end);
    }
  } else if (selected_event_index >= 0 &&
             static_cast<size_t>(selected_event_index) <
                 timeline_data.TimedEventCount()) {
    const Microseconds start =
        timeline_data.EntryStartUs(selected_event_index);
    if (!std::isfinite(start)) return std::nullopt;
    const Microseconds duration =
        resolve_duration(timeline_data.EntryTotalUs(selected_event_index));
    return TimeRange(start, start + duration);
  }
  return std::nullopt;
}

}  // namespace

// Computes the bounding time range of the active selection, handling either
// multiple selection (via selected_event_indices_) or single selection
// (via selected_event_index_). Returns std::nullopt if no event is selected.
std::optional<TimeRange> Timeline::GetSelectionTimeRange(
    Microseconds fallback_duration) const {
  return ComputeSelectionBoundingRange(
      timeline_data_, selected_event_indices_, /*selected_counter_points=*/{},
      selected_event_index_, fallback_duration);
}

std::optional<TimeRange> Timeline::GetSelectionMetricsTimeRange() const {
  return ComputeSelectionBoundingRange(timeline_data_, selected_event_indices_,
                                       selected_counter_points_,
                                       selected_event_index_,
                                       /*fallback_duration=*/0.0);
}

void Timeline::ExpandGroupAndAncestors(int group_index) {
  if (group_index < 0 ||
      static_cast<size_t>(group_index) >= timeline_data_.groups.size()) {
    return;
  }
  bool changed = false;
  std::vector<int> groups_to_save;
  if (!timeline_data_.groups[group_index].expanded) {
    timeline_data_.groups[group_index].expanded = true;
    changed = true;
    // A track that cannot be collapsed looks the same in both states, so its
    // new state is not saved: it would replace a state that the user chose.
    if (IsGroupExpandable(group_index, timeline_data_)) {
      groups_to_save.push_back(group_index);
    }
  }
  int current_nesting = timeline_data_.groups[group_index].nesting_level;
  int process_group_index =
      current_nesting == kProcessNestingLevel ? group_index : -1;
  for (int i = group_index - 1; i >= 0 && current_nesting > 0; --i) {
    if (timeline_data_.groups[i].nesting_level < current_nesting) {
      if (!timeline_data_.groups[i].expanded) {
        timeline_data_.groups[i].expanded = true;
        changed = true;
        groups_to_save.push_back(i);
      }
      current_nesting = timeline_data_.groups[i].nesting_level;
      if (process_group_index == -1 &&
          current_nesting == kProcessNestingLevel) {
        process_group_index = i;
      }
    }
  }
  if (track_management_enabled_) {
    bool* header_expanded = &header_all_expanded_;
    if (process_group_index != -1) {
      const Group& process = timeline_data_.groups[process_group_index];
      if (hidden_track_names_.contains(process.name)) {
        header_expanded = &header_hidden_expanded_;
      } else if (pinned_track_names_.contains(process.name)) {
        header_expanded = &header_pinned_expanded_;
      } else if (!role_headers_.empty()) {
        const absl::string_view role = process.role.empty()
                                           ? xprof::htv::kHtvRoleOther
                                           : absl::string_view(process.role);
        header_expanded =
            &role_section_expanded_.try_emplace(std::string(role), true)
                 .first->second;
      }
    } else if (!role_headers_.empty()) {
      header_expanded =
          &role_section_expanded_
               .try_emplace(std::string(xprof::htv::kHtvRoleOther), true)
               .first->second;
    }
    if (!*header_expanded) {
      *header_expanded = true;
      changed = true;
    }
  }
  changed |= DiscardPendingTrackMoves();
  if (changed) {
    pending_history_scroll_view_.reset();
    SaveExpandedStates(groups_to_save);
    UpdateLevelPositions(timeline_data_);
    if (redraw_callback_) redraw_callback_();
  }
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
  ExpandGroupAndAncestors(group_index);
}

void Timeline::EmitCounterSampleSelected(int group_index, size_t sample_index,
                                         const CounterData& data, double val,
                                         std::optional<int64_t> bundle) {
  if (!event_callback_) return;
  const std::string& name = timeline_data_.groups[group_index].name;
  const Microseconds sample_ts = data.timestamps[sample_index];
  EventData event_data;
  event_data.try_emplace(kEventSelectedIndex, -1);
  event_data.try_emplace(kEventSelectedName, name);
  if (!event_tooltip_enabled_) {
    const int64_t resolved_bundle = bundle.value_or(
        static_cast<int64_t>(std::floor(std::max(0.0, sample_ts))));
    PopulateCounterSelectedScheduleDetails(
        group_index, sample_index, static_cast<Microseconds>(resolved_bundle),
        event_data);
  } else {
    event_data.try_emplace(kEventSelectedIsCounter, true);
    event_data.try_emplace(kEventSelectedStart, sample_ts);
    event_data.try_emplace(kEventSelectedStartFormatted,
                           FormatRulerLabel(sample_ts, /*tick_interval=*/0.0));
    event_data.try_emplace(kEventSelectedDuration, 0.0);
    event_data.try_emplace(kEventSelectedDurationFormatted,
                           FormatDuration(0.0, time_axis_unit_));
    event_data.try_emplace(
        kEventSelectedPid,
        static_cast<double>(timeline_data_.groups[group_index].pid));
    event_data.try_emplace(kEventSelectedCounterValue, val);
    event_data.try_emplace(kEventSelectedCounterValueFormatted,
                           FormatCounterValue(val, data.unit));
  }
  has_reported_single_selection_ = true;
  SetSelectionPanelState(SelectionPanelKind::kNonTimeRange);
  event_callback_(kEventSelected, event_data);
}

bool Timeline::RevealCounterSample(absl::string_view name, Microseconds time_us,
                                   std::optional<ProcessId> pid) {
  return RevealCounterSampleInternal(name, time_us, pid, /*allow_defer=*/true);
}

int Timeline::FindCounterGroupIndex(absl::string_view name,
                                    std::optional<ProcessId> pid) const {
  int fallback_empty_group = -1;
  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    const Group& group = timeline_data_.groups[i];
    if (group.type != Group::Type::kCounter || group.name != name) continue;
    if (pid.has_value()) {
      if (group.pid != *pid) continue;
      return static_cast<int>(i);
    }
    const auto it =
        timeline_data_.counter_data_by_group_index.find(static_cast<int>(i));
    if (it != timeline_data_.counter_data_by_group_index.end() &&
        !it->second.timestamps.empty() && !it->second.values.empty()) {
      return static_cast<int>(i);
    }
    if (fallback_empty_group == -1) {
      fallback_empty_group = static_cast<int>(i);
    }
  }
  return fallback_empty_group;
}

namespace {

constexpr Microseconds kCounterTimestampToleranceUs = 1.0;

std::optional<size_t> FindNearestCounterSampleIndex(const CounterData& data,
                                                    Microseconds time_us) {
  if (data.timestamps.empty() || data.values.empty()) return std::nullopt;
  // Use upper_bound so exact matches on duplicate timestamps pick the last
  // sample at `time_us`, matching DrawCounterTooltip's sample-and-hold lookup.
  const auto upper = absl::c_upper_bound(data.timestamps, time_us);
  size_t best_idx = 0;
  if (upper == data.timestamps.end()) {
    best_idx = data.timestamps.size() - 1;
  } else if (upper == data.timestamps.begin()) {
    best_idx = 0;
  } else {
    const auto prev = std::prev(upper);
    best_idx = (std::abs(*upper - time_us) < std::abs(*prev - time_us))
                   ? static_cast<size_t>(upper - data.timestamps.begin())
                   : static_cast<size_t>(prev - data.timestamps.begin());
  }
  if (best_idx >= data.values.size()) return std::nullopt;
  return best_idx;
}

}  // namespace

void Timeline::RestoreSavedCounterSelection(const PendingCounterReveal& saved) {
  const int matched_group = FindCounterGroupIndex(saved.name, saved.pid);
  if (matched_group == -1) return;
  const auto it =
      timeline_data_.counter_data_by_group_index.find(matched_group);
  if (it == timeline_data_.counter_data_by_group_index.end()) return;
  const std::optional<size_t> best_idx =
      FindNearestCounterSampleIndex(it->second, saved.time_us);
  if (!best_idx.has_value()) return;
  const Microseconds sample_ts = it->second.timestamps[*best_idx];
  if (std::abs(sample_ts - saved.time_us) >= kCounterTimestampToleranceUs) {
    return;
  }
  selected_group_index_ = matched_group;
  selected_counter_index_ = static_cast<int>(*best_idx);
  selected_counter_bundle_ =
      static_cast<int64_t>(std::floor(std::max(0.0, sample_ts)));
  if (saved.pending_scroll) {
    group_index_to_scroll_to_ = matched_group;
  }
}

bool Timeline::RevealCounterSampleInternal(absl::string_view name,
                                           Microseconds time_us,
                                           std::optional<ProcessId> pid,
                                           bool allow_defer) {
  if (!std::isfinite(time_us)) return false;

  const int matched_group = FindCounterGroupIndex(name, pid);
  const bool in_data_range =
      data_time_range_.duration() > 0.0 &&
      data_time_range_.Contains(TimeRange{time_us, time_us});
  const bool defer_for_incremental_load =
      is_incremental_loading_ &&
      (!is_refetch_in_flight_ || data_time_range_.duration() <= 0.0 ||
       in_data_range);
  const bool needs_fetch_or_inflight =
      is_refetch_in_flight_ ||
      (last_fetch_request_range_.duration() > 0.0 &&
       !last_fetch_request_range_.Contains(TimeRange{time_us, time_us}));
  if (allow_defer && incremental_fetch_enabled_ && !full_trace_loaded_ &&
      (defer_for_incremental_load ||
       (matched_group != -1 && in_data_range && needs_fetch_or_inflight))) {
    pending_counter_reveal_ = PendingCounterReveal{
        .name = std::string(name),
        .time_us = time_us,
        .pid = pid,
        .needs_focus = !in_data_range ||
                       (is_incremental_loading_ && !is_refetch_in_flight_),
    };
    pending_navigation_event_id_.reset();
    // Only the public RevealCounterSample() passes allow_defer=true; automatic
    // resolution passes allow_defer=false, so clearing this cannot retry-loop.
    last_failed_fetch_.reset();
    if (in_data_range) {
      FocusTimeRange({time_us, time_us});
    }
    if (redraw_callback_) redraw_callback_();
    return true;
  }
  if (data_time_range_.duration() > 0.0 && !in_data_range) return false;
  if (matched_group == -1) return false;

  const auto it =
      timeline_data_.counter_data_by_group_index.find(matched_group);
  if (it == timeline_data_.counter_data_by_group_index.end()) {
    return false;
  }
  const std::optional<size_t> best_idx =
      FindNearestCounterSampleIndex(it->second, time_us);
  if (!best_idx.has_value()) return false;
  const Microseconds sample_ts = it->second.timestamps[*best_idx];

  pending_counter_reveal_.reset();
  pending_navigation_event_id_.reset();
  FlushObservedViewIfSettled();
  const uint64_t generation = ++counter_selection_generation_;
  selected_group_index_ = matched_group;
  selected_counter_index_ = static_cast<int>(*best_idx);
  selected_counter_bundle_ =
      static_cast<int64_t>(std::floor(std::max(0.0, sample_ts)));
  SetSelectedEventIndex(-1);
  selected_event_indices_.clear();
  selected_counter_points_.clear();

  // Expanding and focusing can synchronously change the selection or reload
  // the data. Only continue the original reveal while its sample is selected.
  const auto still_selected = [this, generation] {
    return generation == counter_selection_generation_ &&
           selected_event_index_ == -1 && selected_group_index_ >= 0 &&
           selected_counter_index_ >= 0;
  };
  ExpandGroupAndAncestors(matched_group);
  if (!still_selected()) return true;
  // A deferred reveal moves the viewport but keeps the current selection
  // until its data arrives. Report that selection without moving back.
  if (!pending_counter_reveal_.has_value()) {
    event_index_to_scroll_to_ = -1;
    group_index_to_scroll_to_ = selected_group_index_;
    FocusTimeRange({sample_ts, sample_ts});
  }
  const int group_index = selected_group_index_;
  if (!still_selected() ||
      static_cast<size_t>(group_index) >= timeline_data_.groups.size()) {
    return true;
  }
  const auto current =
      timeline_data_.counter_data_by_group_index.find(group_index);
  const size_t sample_index = static_cast<size_t>(selected_counter_index_);
  if (current == timeline_data_.counter_data_by_group_index.end() ||
      sample_index >= current->second.timestamps.size() ||
      sample_index >= current->second.values.size()) {
    return true;
  }
  EmitCounterSampleSelected(group_index, sample_index, current->second,
                            current->second.values[sample_index]);
  if (redraw_callback_) redraw_callback_();
  return true;
}

void Timeline::MaybeResolvePendingCounterReveal() {
  if (!pending_counter_reveal_.has_value() || is_incremental_loading_) return;
  const Microseconds target_time = pending_counter_reveal_->time_us;
  const TimeRange target{target_time, target_time};
  const bool target_in_loaded_window =
      full_trace_loaded_ || last_fetch_request_range_.duration() <= 0.0 ||
      last_fetch_request_range_.Contains(target);
  if (!target_in_loaded_window) {
    if (!incremental_fetch_enabled_ || data_time_range_.duration() <= 0.0) {
      pending_counter_reveal_.reset();
      return;
    }
    if (!data_time_range_.Contains(target)) {
      // The trace has no sample at the target, see RevealCounterSample().
      pending_counter_reveal_.reset();
      return;
    }
    // The initial load may have started before the trace bounds were known.
    // Its final URL window can also replace an earlier focus.
    // Focus once to request the missing window without undoing later pans.
    if (pending_counter_reveal_->needs_focus) {
      pending_counter_reveal_->needs_focus = false;
      if (!visible_range_target().Contains(target)) {
        FocusTimeRange(target);
      }
    }
    return;
  }
  const PendingCounterReveal pending = std::move(*pending_counter_reveal_);
  pending_counter_reveal_.reset();
  RevealCounterSampleInternal(pending.name, pending.time_us, pending.pid,
                              /*allow_defer=*/false);
}

ExpandedStateMap Timeline::GetExpandedStatesToRestore() const {
  const std::vector<Group>& groups = timeline_data_.groups;
  ExpandedStateMap states = GetRestoredExpandedStates(groups);
  // The key of a sync TEC track depends on whether its process has one TEC
  // track or several. A state saved under its other key would win over its
  // current state once that changes, so it is left out: the lookup then falls
  // back to the current key (see `FindExpandedState()`).
  absl::flat_hash_set<ExpandedStateKey> other_tec_keys;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].is_async || !IsTecTrack(groups[i].name)) continue;
    // An empty collapsed track has no current state (see
    // `GetRestoredExpandedStates()`), so the state saved for it stays.
    if (groups[i].is_empty && !groups[i].expanded) continue;
    if (std::optional<GroupKey> other_key =
            MakeAlternateTecGroupKey(groups, i, GetScopedGroupKey(groups, i));
        other_key.has_value()) {
      other_tec_keys.insert({*std::move(other_key), /*is_async=*/false});
    }
  }
  states.reserve(states.size() + saved_expanded_states_.size());
  for (const auto& [key, expanded] : saved_expanded_states_) {
    if (!other_tec_keys.contains(key)) {
      // `try_emplace()` keeps the states of the tracks in the current data.
      states.try_emplace(key, expanded);
    }
  }
  return states;
}

void Timeline::SaveExpandedStates(absl::Span<const int> group_indices) {
  if (group_indices.empty()) return;
  ExpandedStateMap states;
  for (const int group_index : group_indices) {
    const Group& group = timeline_data_.groups[group_index];
    const ExpandedStateKey key{
        GetScopedGroupKey(timeline_data_.groups, group_index), group.is_async};
    states.insert_or_assign(key, group.expanded);
    // The key of a sync TEC track depends on whether its process has one TEC
    // track or several. Its state is saved under both keys, so that the latest
    // choice of the user applies in both cases.
    if (std::optional<GroupKey> other_key = MakeAlternateTecGroupKey(
            timeline_data_.groups, static_cast<size_t>(group_index), key.group);
        other_key.has_value()) {
      states.insert_or_assign(
          ExpandedStateKey{*std::move(other_key), /*is_async=*/false},
          group.expanded);
    }
  }
  for (const auto& [key, expanded] : states) {
    saved_expanded_states_.insert_or_assign(key, expanded);
  }
  if (expanded_states_changed_callback_) {
    expanded_states_changed_callback_(states);
  }
}

void Timeline::HideTrack(absl::string_view name) {
  pending_history_scroll_view_.reset();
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

namespace {

// Returns the arrowhead triangle with its tip at `tip` that points along
// `(dir_x, dir_y)`, or nullopt if that direction has no usable length.
std::optional<std::array<ImVec2, 3>> MakeFlowArrowHead(const ImVec2& tip,
                                                       double dir_x,
                                                       double dir_y) {
  const double length = std::sqrt(dir_x * dir_x + dir_y * dir_y);
  // Also rejects NaN and infinite lengths.
  if (!(length >= static_cast<double>(kEpsilon)) || !std::isfinite(length)) {
    return std::nullopt;
  }
  const ImVec2 unit(static_cast<float>(dir_x / length),
                    static_cast<float>(dir_y / length));
  const ImVec2 base(tip.x - unit.x * kFlowArrowHeadLength,
                    tip.y - unit.y * kFlowArrowHeadLength);
  const ImVec2 half_width(-unit.y * kFlowArrowHeadHalfWidth,
                          unit.x * kFlowArrowHeadHalfWidth);
  return std::array<ImVec2, 3>{
      tip, ImVec2(base.x + half_width.x, base.y + half_width.y),
      ImVec2(base.x - half_width.x, base.y - half_width.y)};
}

}  // namespace

std::optional<std::array<ImVec2, 3>> Timeline::CalculateFlowArrowHead(
    const ImVec2& p0, const ImVec2& cp0, const ImVec2& cp1, const ImVec2& p1) {
  if (!std::isfinite(p0.x) || !std::isfinite(p0.y) || !std::isfinite(cp0.x) ||
      !std::isfinite(cp0.y) || !std::isfinite(cp1.x) || !std::isfinite(cp1.y) ||
      !std::isfinite(p1.x) || !std::isfinite(p1.y)) {
    return std::nullopt;
  }
  // Evaluate offsets `p1 - B(1 - u)` relative to `p1` in double precision so
  // far off-screen unclamped sources do not overflow or lose precision.
  const double d0x = static_cast<double>(p1.x) - static_cast<double>(p0.x);
  const double d0y = static_cast<double>(p1.y) - static_cast<double>(p0.y);
  const double dc0x = static_cast<double>(p1.x) - static_cast<double>(cp0.x);
  const double dc0y = static_cast<double>(p1.y) - static_cast<double>(cp0.y);
  const double dc1x = static_cast<double>(p1.x) - static_cast<double>(cp1.x);
  const double dc1y = static_cast<double>(p1.y) - static_cast<double>(cp1.y);
  // ImGui draws a horizontal curve as one straight segment from `p0` to `p1`,
  // without the loop that a right-to-left flow makes around its target.
  if (d0y == 0.0 && dc0y == 0.0 && dc1y == 0.0 && d0x != 0.0) {
    return MakeFlowArrowHead(p1, d0x, 0.0);
  }
  const double target_len = static_cast<double>(kFlowArrowHeadLength);
  const double target_len_sq = target_len * target_len;

  auto eval_delta = [&](double u) -> std::pair<double, double> {
    const double om = 1.0 - u;
    const double c0 = u * u * u;
    const double c1 = 3.0 * u * u * om;
    const double c2 = 3.0 * u * om * om;
    return {c0 * d0x + c1 * dc0x + c2 * dc1x, c0 * d0y + c1 * dc0y + c2 * dc1y};
  };
  // Offsets of finite floats cannot overflow a double when squared.
  auto reaches_target_len = [&](double u) {
    const auto [x, y] = eval_delta(u);
    return x * x + y * y >= target_len_sq;
  };

  // Isolate the first interval where `|p1 - B(1 - u)|` reaches `target_len`,
  // checking any horizontal turning points so a short right-to-left loop that
  // stays within `target_len` of `p1` does not flip the arrowhead 180 degrees.
  double lo = 0.0;
  double hi = 1.0;
  const double a = d0x - 3.0 * dc0x + 3.0 * dc1x;
  const double b = 3.0 * dc0x - 6.0 * dc1x;
  const double c = 3.0 * dc1x;
  if (std::abs(3.0 * a) > 1e-12) {
    const double disc = 4.0 * b * b - 12.0 * a * c;
    if (disc >= 0.0) {
      const double sq = std::sqrt(disc);
      double r0 = (-2.0 * b - sq) / (6.0 * a);
      double r1 = (-2.0 * b + sq) / (6.0 * a);
      if (r0 > r1) std::swap(r0, r1);
      for (const double r : {r0, r1}) {
        if (r <= 0.0 || r >= 1.0) continue;
        if (reaches_target_len(r)) {
          hi = r;
          break;
        }
        lo = r;
      }
    }
  }

  // Tight upper bracket near `u = 0` so far off-screen curves converge in O(1).
  if (lo == 0.0) {
    const double dc1_len = std::sqrt(dc1x * dc1x + dc1y * dc1y);
    if (dc1_len > 0.0) {
      const double u_upper =
          std::min(hi, 2.0 * target_len / (3.0 * dc1_len));
      if (reaches_target_len(u_upper)) {
        hi = u_upper;
      }
    }
  }

  double dir_x = d0x;
  double dir_y = d0y;
  if (reaches_target_len(hi)) {
    for (int iter = 0; iter < 20; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (reaches_target_len(mid)) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    const auto [fx, fy] = eval_delta(hi);
    dir_x = fx;
    dir_y = fy;
  }
  return MakeFlowArrowHead(p1, dir_x, dir_y);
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
  ApplyUserVisibleRange(
      new_range, /*animate=*/!is_mouse_drag_panning_,
      is_wheel_panning_ ? PendingRevealCancelMode::kIfTargetLeavesRange
                        : PendingRevealCancelMode::kAlways);
}

void Timeline::Scroll(Pixel pixel_amount) {
  // If the pixel amount is 0, we don't need to scroll.
  if (pixel_amount == 0.0) return;

  pending_history_scroll_view_.reset();
  if (ClearPendingTrackMovesPreservingScroll(ImGui::GetScrollY())) {
    last_scroll_y_ = std::max(0.0f, last_scroll_y_ + pixel_amount);
    if (redraw_callback_) redraw_callback_();
    return;
  }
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
  ApplyUserVisibleRange(new_range, /*animate=*/true);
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

    // Only the pinned rows are under a pointer in the sticky band.
    if (sticky_offset_ > 0.0f &&
        IsGroupPinned(group_index) != (mouse_pos.y < StickyBandBottom())) {
      continue;
    }
    const Pixel sticky_offset = GroupStickyOffset(group_index);
    const Pixel group_bottom_offset =
        GetGroupBottom(&timeline_data_.groups[group_index]);

    Pixel group_top_y = tracks_start_screen_pos_.y +
                        group_offsets_[group_index] + sticky_offset;
    Pixel group_bottom_y =
        tracks_start_screen_pos_.y + group_bottom_offset + sticky_offset;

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
    const Pixel visible_top =
        current_scroll_y +
        (IsGroupPinned(group_index) ? 0.0f : StickyBandHeight());
    for (int level = group.start_level; level < next_group_start_level;
         ++level) {
      if (level >= total_levels || level >= visible_level_offsets_.size()) {
        continue;
      }

      Pixel y_center = visible_level_offsets_[level] + sticky_offset;
      Pixel y_top = y_center - kEventHeight * 0.5f;
      Pixel y_bottom = y_center + kEventHeight * 0.5f;

      if (y_bottom <= visible_top ||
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

  ImGui::SetCursorScreenPos(ImVec2(pos.x + label_width_, pos.y));

  ImDrawList* const draw_list = ImGui::GetWindowDrawList();

  const double px_per_time_unit_val = px_per_time_unit(timeline_width);
  if (px_per_time_unit_val > 0) {
    // Draw horizontal line
    const Pixel line_y = pos.y + kRulerHeight;
    draw_list->AddLine(
        ImVec2(pos.x + label_width_, line_y),
        ImVec2(pos.x + label_width_ + timeline_width + kTimelinePaddingRight,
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
        first_tick_time, pos.x + label_width_, px_per_time_unit_val);

    for (int tick_idx = 0;; ++tick_idx) {
      Microseconds t = first_tick_time + tick_idx * tick_interval;
      if (std::isfinite(tick_interval) && tick_interval > 0.0) {
        t = std::round(t / tick_interval) * tick_interval;
      }
      const Pixel x = first_tick_x + tick_idx * major_tick_dist_px;
      if (x > pos.x + label_width_ + timeline_width + kRulerScreenBuffer) {
        break;
      }

      if (x >= pos.x + label_width_ - kRulerScreenBuffer) {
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
        if (minor_x >
            pos.x + label_width_ + timeline_width + kRulerScreenBuffer) {
          break;
        }
        if (minor_x >= pos.x + label_width_ - kRulerScreenBuffer) {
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

  const Pixel timeline_x_start = pos.x + label_width_;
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
  if (!(available_width >= kMinTextWidth)) {
    return;
  }

  std::array<char, kEventTextStackBufferSize> buf;
  const absl::string_view text_display =
      GetTextForDisplay(event_name, available_width, buf.data(), buf.size());
  if (text_display.empty()) {
    return;
  }

  if constexpr (sizeof(ImDrawIdx) == 2) {
    constexpr size_t kVerticesPerGlyph = 4;
    constexpr size_t kMax16BitVertices = size_t{1} << 16;
    const bool allows_vtx_offset =
        (draw_list->Flags & ImDrawListFlags_AllowVtxOffset) != 0;
    if (!allows_vtx_offset && static_cast<size_t>(draw_list->_VtxCurrentIdx) +
                                      text_display.size() * kVerticesPerGlyph >=
                                  kMax16BitVertices) {
      return;
    }
  }

  const ImVec2 text_pos = CalculateEventTextRect(text_display, event_rect);
  // Pass event_rect as a CPU fine clip rect; ImDrawList::AddText intersects
  // it with the active clip rect without splitting the draw command.
  const ImVec4 cpu_fine_clip_rect(event_rect.left, event_rect.top,
                                  event_rect.right, event_rect.bottom);
  draw_list->AddText(ImGui::GetFont(), ImGui::GetFontSize(), text_pos,
                     text_color, text_display.data(),
                     text_display.data() + text_display.size(),
                     /*wrap_width=*/0.0f, &cpu_fine_clip_rect);
}

void Timeline::DrawEventTextOnly(int event_index, const EventRect& rect,
                                 ImDrawList* absl_nonnull draw_list,
                                 const Group* group) const {
  if (rect.right <= rect.left || event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.total_events()) {
    return;
  }
  const ImU32 event_color = GetEventColor(group, event_index);
  const ImU32 text_color = palette_.GetTextColorForBackground(event_color);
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
    if (!IsTimelineCanvasHoverSuppressed()) {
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
    if (!search_query_.empty()) {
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
      const float edge_darken_factor = OpCategoryEdgeDarkenFactorForGroup(grp);
      const bool draw_op_category_hairline =
          edge_darken_factor > 0.0f && !rect.right_clipped &&
          corner_rounding == 0.0f &&
          rect.right - rect.left >= kOpCategoryEdgeHairlineMinWidth;
      if (draw_op_category_hairline) {
        draw_list->AddRectFilled(ImVec2(rect.left, rect.top),
                                 ImVec2(rect.right - 1.0f, rect.bottom),
                                 event_color, corner_rounding, kImDrawFlags);
        draw_list->AddRectFilled(
            ImVec2(rect.right - 1.0f, rect.top),
            ImVec2(rect.right, rect.bottom),
            DarkenColorRgb(event_color, edge_darken_factor));
      } else {
        draw_list->AddRectFilled(ImVec2(rect.left, rect.top),
                                 ImVec2(rect.right, rect.bottom), event_color,
                                 corner_rounding, kImDrawFlags);
      }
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
        const bool is_click = IsReleaseAClick();
        if (is_click) {
          event_clicked_this_frame_ = true;
          pending_counter_reveal_.reset();

          // If shift is held down, select/deselect the time range of the event.
          if (ImGui::GetIO().KeyShift) {
            const Microseconds start = timeline_data_.EntryStartUs(event_index);
            const Microseconds end = start + event_duration;
            // Click on the event to select, and click on the same event to
            // de-select.
            ToggleSelectedTimeRange(TimeRange(start, end));
          }

          if (IsMultiSelectModifierHeld()) {
            // Toggle after all rows are drawn: an event can be drawn twice, and
            // of overlapping events only the topmost one was clicked.
            toggled_event_index_ = event_index;
          } else {
            const bool had_multi_selection = !selected_event_indices_.empty() ||
                                             !selected_counter_points_.empty();
            selected_event_indices_.clear();
            selected_counter_points_.clear();

            if (selected_event_index_ != event_index || had_multi_selection) {
              ClearCounterSelection();
              selected_group_index_ = group_index;
              SetSelectedEventIndex(event_index);

              EmitEventSelected(event_index);
            }
            if (ImGui::GetIO().KeyMods == ImGuiMod_None) {
              // Also handled after all rows are drawn, so that the topmost one
              // of overlapping events wins.
              plain_clicked_event_index_ = event_index;
            }
          }
        }  // close if (is_click)
      }  // close if (IsMouseReleased)
    }

    if (IsEventOutlined(event_index, is_instant, rect.right - rect.left)) {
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

    const ImU32 text_color = palette_.GetTextColorForBackground(event_color);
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

  int global_level = -1;
  if (group_index >= 0 &&
      static_cast<size_t>(group_index) < timeline_data_.groups.size()) {
    const int candidate =
        timeline_data_.groups[group_index].start_level + level_in_group;
    if (candidate >= 0 && candidate < timeline_data_.total_levels()) {
      global_level = candidate;
    }
  }
  const bool is_contiguous = event_indices.empty() &&
                             timeline_data_.HasContiguousLevelOrder() &&
                             global_level >= 0;
  bool matches_mip_level =
      is_contiguous ||
      (global_level >= 0 &&
       MatchesLevelEventsForMip(timeline_data_.level_events(global_level),
                                event_indices));
  if (!matches_mip_level && !event_indices.empty()) {
    const int sample_idx = event_indices.front();
    if (sample_idx >= 0) {
      const int inferred_level =
          timeline_data_.GetEntryLevelSafe(static_cast<size_t>(sample_idx));
      if (inferred_level >= 0 && inferred_level != global_level) {
        global_level = inferred_level;
        matches_mip_level = MatchesLevelEventsForMip(
            timeline_data_.level_events(global_level), event_indices);
      }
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

  const bool has_level =
      global_level >= 0 &&
      static_cast<size_t>(global_level) < level_mip_pyramids_.size();
  if (has_level) {
    EnsureLevelMipPyramid(global_level);
  }

  const size_t first_idx = FindFirstVisibleEventIndex(
      global_level, events, visible_start_time, /*include_equal=*/true);
  const size_t last_idx =
      first_idx + events.Subrange(first_idx).PartitionPoint([&](int idx) {
        return !(idx >= 0 && static_cast<size_t>(idx) < total_events &&
                 visible_end_time < timeline_data_.EntryStartUs(idx));
      });

  const size_t visible_count = last_idx - first_idx;
  if (search_query_.empty() && px_per_time_unit > 0.0) {
    if (has_level && matches_mip_level &&
        level_mip_pyramids_[global_level].has_pyramid &&
        (level_mip_pyramids_[global_level].raw_events_compacted ||
         visible_count > kMinVisibleEventsForMipDraw)) {
      const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
      const Microseconds us_per_px = 1.0 / px_per_time_unit;
      const Microseconds max_bin_w = kMaxMipBinWidthPx * us_per_px;
      const int selected_mip = pyramid.SelectMipLevel(
          max_bin_w, LevelMipPyramid::CompactedMipFallback::kFinestNonEmpty);
      MipTileDrawRequest mip_request{
          .group_index = group_index,
          .global_level = global_level,
          .group = grp,
          .level_max_duration = pyramid.level_max_duration,
          .has_instant_events = pyramid.has_instant_events,
          .raw_events_compacted = pyramid.raw_events_compacted,
          .first_idx = first_idx,
          .last_idx = last_idx,
          .visible_count = visible_count,
          .px_per_time_unit = px_per_time_unit,
          .level_in_group = level_in_group,
          .pos = pos,
          .max = max,
          .event_height = event_height,
          .padding_bottom = padding_bottom,
          .visible_start_time = visible_start_time,
          .visible_end_time = visible_end_time,
          .draw_list = draw_list,
      };
      if (selected_mip >= 0) {
        mip_request.tiles = pyramid.levels[selected_mip].tiles;
        mip_request.prefix_max_ends =
            pyramid.levels[selected_mip].prefix_max_ends;
        mip_request.static_gpu_offset =
            pyramid.levels[selected_mip].gpu_instance_offset;
        if (TryDrawMipTilesForLevel(mip_request)) {
          return;
        }
      } else if (timeline_data_.all_levels_start_sorted &&
                 pyramid.visible_event_count >= kMinEventsForZoomMip) {
        DCHECK(!pyramid.raw_events_compacted);
        if (TryDrawZoomMipChunksForLevel(ZoomMipChunkDrawRequest{
                .tile_request = mip_request,
                .events = events,
                .max_bin_w = max_bin_w,
            })) {
          return;
        }
      }
    }
  }

  if (search_query_.empty() &&
      TryDrawDynamicGpuEventsForLevel(DynamicGpuLevelDrawRequest{
          .group_index = group_index,
          .global_level = global_level,
          .group = grp,
          .events = events.Subrange(first_idx, visible_count),
          .px_per_time_unit = px_per_time_unit,
          .level_in_group = level_in_group,
          .pos = pos,
          .max = max,
          .event_height = event_height,
          .padding_bottom = padding_bottom,
          .visible_start_time = visible_start_time,
          .visible_end_time = visible_end_time,
          .draw_list = draw_list,
      })) {
    return;
  }

  Pixel last_drawn_right = -std::numeric_limits<Pixel>::infinity();
  Pixel last_instant_px_col = -std::numeric_limits<Pixel>::infinity();
  Pixel last_multi_selected_instant_px_col = last_instant_px_col;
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
    const bool matches_search = !search_query_.empty() &&
                                matching_event_indices_.contains(event_index);

    if (is_instant) {
      const Pixel px_col =
          std::floor(TimeToScreenX(start, pos.x, px_per_time_unit));
      // Besides the selected event and search matches, draw at most one instant
      // event per pixel column, plus one of the multi-selection so that its
      // outline shows.
      const bool is_multi_selected =
          selected_event_indices_.contains(event_index);
      if (event_index != selected_event_index_ && !matches_search &&
          px_col == (is_multi_selected ? last_multi_selected_instant_px_col
                                       : last_instant_px_col)) {
        continue;
      }
      last_instant_px_col = px_col;
      if (is_multi_selected) last_multi_selected_instant_px_col = px_col;
    } else if (!matches_search) {
      const Pixel raw_left = TimeToScreenX(start, pos.x, px_per_time_unit);
      const Pixel raw_right = TimeToScreenX(end, pos.x, px_per_time_unit);
      const Pixel clipped_width =
          std::min(raw_right, pos.x + max.x) - std::max(raw_left, pos.x);
      const bool is_outlined =
          IsEventOutlined(event_index, /*is_instant=*/false, clipped_width);
      if (!is_outlined && raw_left < last_drawn_right &&
          raw_right <= last_drawn_right + 0.5f) {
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

Pixel Timeline::CounterLastBarEndX(Pixel x_last, const ImVec2& pos,
                                   double px_per_time_unit_val) const {
  return std::max(x_last + 1.0f,
                  TimeToScreenX(LoadedDataEnd(), pos.x, px_per_time_unit_val));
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

  // Ensure we are on a bar, as drawn in DrawCounterTrack: not before the first
  // timestamp, nor after the bar of the last sample, which ends at the end of
  // the loaded data. The value of the counter is not known elsewhere.
  bool is_on_bar = it != data.timestamps.begin();
  if (is_on_bar && it == data.timestamps.end()) {
    const Pixel x_last =
        TimeToScreenX(data.timestamps.back(), pos.x, px_per_time_unit_val);
    is_on_bar =
        mouse_pos.x < CounterLastBarEndX(x_last, pos, px_per_time_unit_val);
  }

  if (is_on_bar) {
    size_t index = std::distance(data.timestamps.begin(), std::prev(it));
    // Sample-and-hold interpolation to match the bars drawn in
    // DrawCounterTrack.
    const double val = data.values[index];

    const Pixel y_base = pos.y + height;
    const CounterTrackColors* const colors = GetCounterTrackColors(group_index);

    const Pixel y =
        ComputeCounterValueY(val, data.min_value, pos.y, height, y_ratio);

    // Highlight the entire bar under hover. It ends at the next sample or, for
    // the last sample, at the end of the loaded data.
    const Pixel x1 =
        TimeToScreenX(data.timestamps[index], pos.x, px_per_time_unit_val);
    const Pixel x2 = index + 1 < data.timestamps.size()
                         ? TimeToScreenX(data.timestamps[index + 1], pos.x,
                                         px_per_time_unit_val)
                         : CounterLastBarEndX(x1, pos, px_per_time_unit_val);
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
      draw_list->AddRect(ImVec2(x1, y), ImVec2(x2, y_base), kCounterHoverColor,
                         0.0f, 0, kCounterHoverThickness);
    }

    const Pixel x = mouse_pos.x;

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
      const bool is_click = IsReleaseAClick();
      if (is_click) {
        event_clicked_this_frame_ = true;
        pending_counter_reveal_.reset();
        const int64_t clicked_bundle =
            static_cast<int64_t>(std::floor(std::max(0.0, mouse_time)));
        const bool had_multi_selection = !selected_event_indices_.empty() ||
                                         !selected_counter_points_.empty();
        selected_event_indices_.clear();
        selected_counter_points_.clear();
        if (selected_event_index_ != -1 ||
            selected_group_index_ != group_index ||
            selected_counter_index_ != static_cast<int>(index) ||
            (!event_tooltip_enabled_ &&
             selected_counter_bundle_ != clicked_bundle) ||
            had_multi_selection) {
          ++counter_selection_generation_;
          selected_group_index_ = group_index;
          selected_counter_index_ = index;
          selected_counter_bundle_ = clicked_bundle;
          // Deselect any selected flame event.
          SetSelectedEventIndex(-1);

          // Emit an event to notify the application that a counter event was
          // selected.
          EmitCounterSampleSelected(group_index, index, data, val,
                                    clicked_bundle);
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

void Timeline::DrawCounterBars(const CounterData& data,
                               double px_per_time_unit_val, const ImVec2& pos,
                               Pixel height, float y_ratio,
                               const CounterTrackColors* absl_nullable colors,
                               Pixel x_last, Pixel x_hold_end,
                               ImDrawList* absl_nonnull draw_list) const {
  const Pixel y_base = pos.y + height;
  CounterBarPainter painter(draw_list, colors, y_base, height);

  // Bars outside of the clip rect are not visible, so they are skipped.
  const Pixel clip_left = draw_list->GetClipRectMin().x;
  const Pixel clip_right = draw_list->GetClipRectMax().x;

  const Microseconds vis_start = visible_range().start();
  const Microseconds vis_end = visible_range().end();

  const std::vector<Microseconds>::const_iterator it_start =
      absl::c_lower_bound(data.timestamps, vis_start);
  const size_t start_idx =
      (it_start == data.timestamps.begin())
          ? 0
          : static_cast<size_t>(it_start - data.timestamps.begin() - 1);

  const std::vector<Microseconds>::const_iterator it_end =
      absl::c_upper_bound(data.timestamps, vis_end);
  const size_t end_idx =
      std::min(static_cast<size_t>(it_end - data.timestamps.begin()) + 1,
               data.timestamps.size() - 1);

  constexpr Pixel kCounterMinBarWidthPx = 1.0f;
  Pixel pending_x1 = 0.0f;
  Pixel pending_x2 = 0.0f;
  Pixel pending_min_y = y_base;
  bool has_pending = false;

  for (size_t i = start_idx; i < end_idx; ++i) {
    Pixel x1 = TimeToScreenX(data.timestamps[i], pos.x, px_per_time_unit_val);
    Pixel x2 =
        TimeToScreenX(data.timestamps[i + 1], pos.x, px_per_time_unit_val);
    if (x2 < clip_left) continue;
    if (x1 > clip_right) break;
    const Pixel y = ComputeCounterValueY(data.values[i], data.min_value, pos.y,
                                         height, y_ratio);

    if (x2 - x1 < kCounterMinBarWidthPx) {
      if (has_pending && x1 < pending_x1 + kCounterMinBarWidthPx) {
        pending_x2 = std::max(pending_x2, x2);
        pending_min_y = std::min(pending_min_y, y);
      } else {
        if (has_pending) {
          painter.DrawBar(pending_x1, pending_x2, pending_min_y);
        }
        pending_x1 = x1;
        pending_x2 = x1 + kCounterMinBarWidthPx;
        pending_min_y = y;
        has_pending = true;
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

  // Draw the value of the last sample until the end of the loaded data.
  painter.DrawBar(x_last, x_hold_end,
                  ComputeCounterValueY(data.values.back(), data.min_value,
                                       pos.y, height, y_ratio));
}

void Timeline::DrawCounterTrack(int group_index, const CounterData& data,
                                double px_per_time_unit_val, const ImVec2& pos,
                                Pixel height) {
  if (data.timestamps.empty()) return;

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

  // A counter holds its value until its next sample, so the value of the last
  // sample is drawn until the end of the loaded data. This also draws a track
  // that has a single sample, e.g. when the visible range is within one
  // long-held value.
  const Pixel x_last =
      TimeToScreenX(data.timestamps.back(), pos.x, px_per_time_unit_val);
  const Pixel x_hold_end =
      CounterLastBarEndX(x_last, pos, px_per_time_unit_val);

  // The height of a bar per unit of value. If all counter values are the same,
  // there is no range of values to scale the bars with, and 0 places every
  // value at the base of the track.
  const float y_ratio =
      value_range > 0 ? static_cast<float>(height / value_range) : 0.0f;

  if (value_range == 0) {
    // Draw a 1px thin rectangle at the base instead of bars.
    const Pixel y = y_base - 1.0f;
    const Pixel x_start =
        TimeToScreenX(data.timestamps.front(), pos.x, px_per_time_unit_val);
    draw_list->AddRectFilled(
        ImVec2(x_start, y), ImVec2(x_hold_end, y_base),
        colors != nullptr ? colors->stroke : kCounterTrackColor);
  } else {
    DrawCounterBars(data, px_per_time_unit_val, pos, height, y_ratio, colors,
                    x_last, x_hold_end, draw_list);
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

  if (ImGui::IsWindowHovered() && !IsTimelineCanvasHoverSuppressed()) {
    DrawCounterTooltip(group_index, data, px_per_time_unit_val, pos, height,
                       y_ratio, draw_list);
  }
}

void Timeline::DrawGroup(int group_index, double px_per_time_unit_val,
                         Pixel scroll_y, Pixel window_height) {
  const Group& group = timeline_data_.groups[group_index];
  const int start_level = group.start_level;
  int end_level = GetNextGroupStartLevel(timeline_data_, group_index);
  // A group that cannot be collapsed shows its level even if its state is
  // collapsed, for example a state saved when the track had more levels.
  if (!group.expanded &&
      IsGroupExpandable(group_index, timeline_data_, end_level)) {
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
  const internal::EventColorLookup color_lookup = MakeEventColorLookup();
  for (int level = start_level; level < end_level; ++level) {
    const Group* const grp = timeline_data_.FindGroupForLevel(level);
    if (px_per_time_unit_val > 0.0 && level >= 0 &&
        static_cast<size_t>(level) < level_mip_pyramids_.size()) {
      EnsureLevelMipPyramid(level);
      const LevelMipPyramid& pyramid = level_mip_pyramids_[level];
      const Microseconds us_per_px = 1.0 / px_per_time_unit_val;
      const int selected_mip = pyramid.SelectMipLevel(
          kMaxPreviewMipBinWidthPx * us_per_px,
          LevelMipPyramid::CompactedMipFallback::kFinestNonEmpty);
      if (selected_mip >= 0) {
        const std::vector<LevelMipTile>& tiles =
            pyramid.levels[selected_mip].tiles;
        const internal::TileSliceRange range = internal::FindVisibleTileRange(
            pyramid.levels[selected_mip], visible_start, visible_end,
            internal::TileStartBoundary::kExclusive);
        if (IsGpuFlameBatchingAvailable() &&
            pyramid.levels[selected_mip].gpu_instance_offset != UINT32_MAX) {
          const uint32_t count =
              static_cast<uint32_t>(range.last - range.first);
          if (count > 0) {
            const uint32_t first_inst =
                pyramid.levels[selected_mip].gpu_instance_offset +
                static_cast<uint32_t>(range.first);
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
        for (size_t idx = range.first; idx < range.last; ++idx) {
          const LevelMipTile& tile = tiles[idx];
          if (tile.min_start >= visible_end) break;
          if (tile.max_end <= visible_start) continue;
          Pixel x_start =
              TimeToScreenX(tile.min_start, pos.x, px_per_time_unit_val);
          Pixel x_end =
              TimeToScreenX(tile.max_end, pos.x, px_per_time_unit_val);
          if (x_end < x_start) std::swap(x_start, x_end);
          if (x_start < last_drawn_right && x_end <= last_drawn_right + 0.5f) {
            continue;
          }
          ImU32 color = tile.blended_color;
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

    if (first < events.size() && px_per_time_unit_val > 0.0 &&
        IsGpuFlameBatchingAvailable()) {
      const size_t last =
          first + events.Subrange(first).PartitionPoint([&](int event_idx) {
            return !(event_idx >= 0 &&
                     static_cast<size_t>(event_idx) < total_events &&
                     visible_end < timeline_data_.EntryStartUs(event_idx));
          });
      const size_t raw_visible_count = last - first;
      if (TryDrawDynamicGpuPreviewForLevel(
              level, events.Subrange(first, raw_visible_count), grp,
              visible_start, visible_end, px_per_time_unit_val, pos,
              group_height, draw_list, color_lookup)) {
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
      ImU32 color = color_lookup(grp, event_index);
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
  const ProcessUtilizationPyramid* matching_pyr =
      EnsureProcessUtilizationPyramidForRange(start_level, end_level);
  if (matching_pyr == nullptr) return false;
  const Microseconds us_per_px = 1.0 / px_per_time_unit_val;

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

Timeline::LevelUtilizationMipSelection Timeline::SelectLevelUtilizationMip(
    int level, const LevelMipPyramid& pyramid, LevelEventsView events,
    Microseconds visible_start, Microseconds visible_end,
    Microseconds max_bin_width_us) const {
  LevelUtilizationMipSelection selection;
  selection.selected_mip = pyramid.SelectMipLevel(
      max_bin_width_us, LevelMipPyramid::CompactedMipFallback::kFinestNonEmpty);
  if (selection.selected_mip >= 0 || pyramid.raw_events_compacted) {
    return selection;
  }
  if (pyramid.levels[0].tiles.empty()) {
    return selection;
  }
  const size_t first = FindFirstVisibleEventIndex(level, events, visible_start,
                                                  /*include_equal=*/false);
  selection.first_visible_index = first;
  const size_t total_events = timeline_data_.total_events();
  const size_t visible_events_count =
      timeline_data_.all_levels_start_sorted
          ? events.Subrange(first).PartitionPoint([&](int event_index) {
              if (static_cast<size_t>(event_index) >= total_events) {
                return true;
              }
              return !(visible_end < timeline_data_.EntryStartUs(event_index));
            })
          : (events.size() - first);
  if (visible_events_count > kMaxRawEventsForLevelUtilization) {
    selection.selected_mip = 0;
  }
  return selection;
}

void Timeline::AccumulateLevelUtilization(int level,
                                          double px_per_time_unit_val,
                                          int num_bins) {
  const Microseconds visible_start = visible_range().start();
  const Microseconds visible_end = visible_range().end();
  const LevelEventsView events = timeline_data_.LevelEvents(level);
  std::optional<size_t> cached_first;

  if (px_per_time_unit_val > 0.0 && level >= 0 &&
      static_cast<size_t>(level) < level_mip_pyramids_.size()) {
    EnsureLevelMipPyramid(level);
    const LevelMipPyramid& pyramid = level_mip_pyramids_[level];
    const LevelUtilizationMipSelection selection = SelectLevelUtilizationMip(
        level, pyramid, events, visible_start, visible_end,
        kMaxPreviewMipBinWidthPx / px_per_time_unit_val);
    cached_first = selection.first_visible_index;
    if (selection.selected_mip >= 0) {
      const std::vector<LevelMipTile>& tiles =
          pyramid.levels[selection.selected_mip].tiles;
      const internal::TileSliceRange range = internal::FindVisibleTileRange(
          pyramid.levels[selection.selected_mip], visible_start, visible_end,
          internal::TileStartBoundary::kExclusive);
      for (size_t idx = range.first; idx < range.last; ++idx) {
        const LevelMipTile& tile = tiles[idx];
        if (tile.min_start >= visible_end) break;
        if (tile.max_end <= visible_start) continue;
        const Pixel x_start = TimeToPixel(tile.min_start, px_per_time_unit_val);
        const Pixel x_end = TimeToPixel(tile.max_end, px_per_time_unit_val);
        const Pixel tile_px_span = x_end - x_start;
        if (tile_px_span <= 0.0f) continue;

        const float occupied_px =
            static_cast<float>(tile.total_occupied_dur * px_per_time_unit_val);
        const float density = std::min(1.0f, occupied_px / tile_px_span);
        AccumulateClippedRangeOccupancy(x_start, x_end, density, num_bins);
      }
      return;
    }
  }

  // Use ternary (not `value_or`) so `FindFirstVisibleEventIndex` is not
  // evaluated eagerly when `cached_first` is already populated.
  const size_t first =
      cached_first.has_value()
          ? *cached_first
          : FindFirstVisibleEventIndex(level, events, visible_start,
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
  if (ImGui::IsWindowHovered() && !IsTimelineCanvasHoverSuppressed()) {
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

  Pixel start_y = LevelScreenY(flow.source_level, timeline_y_start);
  Pixel end_y = LevelScreenY(flow.target_level, timeline_y_start);
  // A flow between a pinned row and a row underneath the sticky band ends at
  // the band's edge, so it does not point at another pinned row.
  const bool source_occluded =
      IsLevelUnderStickyBand(flow.source_level, start_y);
  const bool target_occluded = IsLevelUnderStickyBand(flow.target_level, end_y);
  if (source_occluded && IsLevelPinned(flow.target_level)) {
    start_y = StickyBandBottom();
  }
  if (target_occluded && IsLevelPinned(flow.source_level)) {
    end_y = StickyBandBottom();
  }

  const Pixel timeline_x_end = timeline_x_start + timeline_width;
  const Pixel start_x =
      TimeToScreenX(flow.source_ts, timeline_x_start, px_per_time);
  const Pixel end_x =
      TimeToScreenX(flow.target_ts, timeline_x_start, px_per_time);

  const bool source_visible = !source_occluded && start_x >= timeline_x_start &&
                              start_x <= timeline_x_end;
  const bool target_visible =
      !target_occluded && end_x >= timeline_x_start && end_x <= timeline_x_end;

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
  // Only cull the head: the curve can still cross the visible tracks. Allow
  // for every orientation of the triangle and one pixel of antialiasing.
  constexpr Pixel kArrowHeadMargin =
      kFlowArrowHeadLength + kFlowArrowHeadHalfWidth + 1.0f;
  if (target_visible &&
      end_y >= draw_list->GetClipRectMin().y - kArrowHeadMargin &&
      end_y <= draw_list->GetClipRectMax().y + kArrowHeadMargin) {
    // Take the direction from the unclamped source: clamping an off-screen
    // source to the timeline edge can collapse the curve to a vertical line.
    ImVec2 unclamped_cp0, unclamped_cp1;
    CalculateBezierControlPoints(start_x, start_y, end_x, end_y, unclamped_cp0,
                                 unclamped_cp1);
    if (const std::optional<std::array<ImVec2, 3>> head =
            CalculateFlowArrowHead(ImVec2(start_x, start_y), unclamped_cp0,
                                   unclamped_cp1, p1)) {
      const auto& [tip, left, right] = *head;
      draw_list->AddTriangleFilled(tip, left, right, flow.color);
    }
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
  const Pixel timeline_x_start = table_rect_min.x + label_width_;

  // Use ForegroundDrawList to draw on top of opaque child windows (groups).
  ImDrawList* const draw_list = ImGui::GetForegroundDrawList();

  // Clip to the current window ("Tracks") to avoid drawing outside the timeline
  // area.
  const ImVec2 window_pos = ImGui::GetWindowPos();
  const ImVec2 clip_min =
      ImVec2(window_pos.x + label_width_, ruler_screen_y_ + kRulerHeight);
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

  // While the Pinned section is sticky, flows between scrolling rows stay
  // clipped below the sticky band (channel 0), while flows touching pinned rows
  // clip at the ruler bottom (channel 1). Collecting each kind in its own
  // channel keeps the number of draw commands constant if the kinds alternate.
  const bool is_sticky = sticky_offset_ > 0.0f;
  const ImVec2 unpinned_clip_min(clip_min.x,
                                 is_sticky ? StickyBandBottom() : clip_min.y);
  int active_channel = 0;
  if (is_sticky) {
    draw_list->ChannelsSplit(2);
    draw_list->PushClipRect(unpinned_clip_min, clip_max,
                            /*intersect_with_current_clip_rect=*/true);
  }

  auto draw_flow = [&](const FlowLine& flow) {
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
    if (is_sticky) {
      const int target_channel = (IsLevelPinned(flow.source_level) ||
                                  IsLevelPinned(flow.target_level))
                                     ? 1
                                     : 0;
      if (target_channel != active_channel) {
        if (active_channel == 0) {
          draw_list->PopClipRect();
        }
        draw_list->ChannelsSetCurrent(target_channel);
        if (target_channel == 0) {
          draw_list->PushClipRect(unpinned_clip_min, clip_max,
                                  /*intersect_with_current_clip_rect=*/true);
        }
        active_channel = target_channel;
      }
    }
    DrawSingleFlow(flow, timeline_x_start, timeline_width, timeline_y_start,
                   px_per_time, draw_list);
  };

  if (has_selected_event) {
    ForEachFlowLineForEvent(timeline_data_, selected_event_index_, draw_flow);
  } else {
    for (const auto& flow : timeline_data_.flow_lines) {
      if (visible_flow_categories_.contains(static_cast<int>(flow.category))) {
        draw_flow(flow);
      }
    }
  }

  if (is_sticky) {
    if (active_channel == 0) {
      draw_list->PopClipRect();
    }
    draw_list->ChannelsMerge();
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
        .row_y = LevelScreenY(level, timeline_y_start)};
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

  const Pixel timeline_x_start = ImGui::GetItemRectMin().x + label_width_;
  // Drawn onto the SelectionOverlay window draw list so ImGui hover tooltips
  // stay on top, clipped below the sticky ruler and, unless the selected
  // event's track is pinned (the arrows stay on that track), below the sticky
  // Pinned section.
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  const ImVec2 window_pos = ImGui::GetWindowPos();
  const bool is_pinned =
      IsLevelPinned(timeline_data_.GetEntryLevelSafe(selected_event_index_));
  const Pixel clip_top =
      std::max(window_pos.y,
               is_pinned ? ruler_screen_y_ + kRulerHeight : StickyBandBottom());
  draw_list->PushClipRect(ImVec2(window_pos.x + label_width_, clip_top),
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
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const Pixel timeline_x_start = viewport->Pos.x + label_width_;
  const ImU32 color = palette_.GetColor(ColorPalette::Key::kSelection)
                          .value_or(kSelectedTimeRangeColor);

  const Pixel time_range_x_start =
      TimeToScreenX(range.start(), timeline_x_start, px_per_time_unit_val);
  const Pixel time_range_x_end =
      TimeToScreenX(range.end(), timeline_x_start, px_per_time_unit_val) -
      kEventPaddingRight;
  // Clip the selection rectangle to the visible timeline bounds.
  // If the selection starts before the timeline's visible area,
  // clipped_x_start ensures we only start drawing from timeline_x_start.
  const Pixel clipped_x_start = std::max(time_range_x_start, timeline_x_start);
  // If the selection ends after the timeline's visible area, clipped_x_end
  // ensures we stop drawing at the right edge of the timeline.
  const Pixel clipped_x_end =
      std::min(time_range_x_end, timeline_x_start + timeline_width);

  if (clipped_x_end > clipped_x_start) {
    // Use the window draw list to render over all other timeline content.
    ImDrawList* const draw_list = ImGui::GetWindowDrawList();

    const Pixel rect_y_min = ruler_screen_y_ + kRulerHeight;
    const Pixel rect_y_max = viewport->Pos.y + viewport->Size.y;

    draw_list->AddRectFilledMultiColor(ImVec2(clipped_x_start, rect_y_min),
                                       ImVec2(clipped_x_end, rect_y_max),
                                       (color & 0x00FFFFFF) | (0x99 << 24),
                                       (color & 0x00FFFFFF) | (0x99 << 24),
                                       (color & 0x00FFFFFF) | (0x1A << 24),
                                       (color & 0x00FFFFFF) | (0x1A << 24));

    // Only draw the border if the edge of the time range is visible.
    if (time_range_x_start >= timeline_x_start) {
      bool is_hovering_start = false;
      if (range_index.has_value() && !is_dragging_ &&
          !IsTimelineCanvasHoverSuppressed() &&
          std::abs(ImGui::GetMousePos().x - time_range_x_start) <=
              kSelectionEdgeThreshold &&
          ImGui::IsMouseHoveringRect(
              ImVec2(time_range_x_start - kSelectionEdgeThreshold, rect_y_min),
              ImVec2(time_range_x_start + kSelectionEdgeThreshold,
                     rect_y_max))) {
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
                         ImVec2(time_range_x_start, rect_y_max),
                         start_edge_color,
                         /*thickness=*/kSelectedTimeRangeThickness);

      if (is_hovering_start) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
      }
    }
    if (time_range_x_end <= timeline_x_start + timeline_width) {
      bool is_hovering_end = false;
      if (range_index.has_value() && !is_dragging_ &&
          !IsTimelineCanvasHoverSuppressed() &&
          std::abs(ImGui::GetMousePos().x - time_range_x_end) <=
              kSelectionEdgeThreshold &&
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

    const ImRect visible_range_rect(ImVec2(clipped_x_start, rect_y_min),
                                    ImVec2(clipped_x_end, rect_y_max));
    const ImRect full_range_rect(ImVec2(time_range_x_start, rect_y_min),
                                 ImVec2(time_range_x_end, rect_y_max));
    DrawSelectedTimeRangePill(range, visible_range_rect, full_range_rect,
                              show_delete_button, range_index);
  }
}

void Timeline::DrawSelectedTimeRangePill(
    const TimeRange& range, const ImRect& visible_range_rect,
    const ImRect& full_range_rect, bool show_delete_button,
    std::optional<size_t> range_index) {
  absl::string_view display_label;
  if (show_delete_button) {
    const bool resizing =
        time_range_resizing_state_.has_value() && range_index.has_value() &&
        time_range_resizing_state_->range_index == *range_index;
    display_label = GetSelectedTimeRangeDisplayLabel(
        resizing ? time_range_resizing_state_->original_range : range);
  }
  const Pixel width = visible_range_rect.GetWidth();
  const Pixel max_text_width =
      std::max(0.0f, width - OverlayPillChromeWidth(show_delete_button));
  std::string text = FitOverlayPillText(
      display_label, FormatDuration(range.duration(), time_axis_unit_),
      max_text_width);
  const ImVec2 text_size = ImGui::CalcTextSize(text.c_str());
  const ImVec2 size = ComputeOverlayPillSize(text_size, show_delete_button);
  const Pixel base_y = visible_range_rect.Min.y +
                       kSelectedTimeRangeTextTopPadding - kOverlayPillPaddingY;
  const Pixel left = visible_range_rect.Min.x + (width - size.x) * 0.5f;
  if (width >= size.x) {
    const Pixel y = ResolveOverlayPillY(base_y, left, size.x, size.y);
    const OverlayPillLayout layout =
        ComputeOverlayPillLayout(left, y, text_size, show_delete_button);
    const ImU32 text_color =
        palette_.GetColor(ColorPalette::Key::kForeground).value_or(kBlackColor);
    const ImU32 background =
        palette_.GetColor(ColorPalette::Key::kBackground).value_or(kWhiteColor);
    const ImU32 fill = (background & 0x00FFFFFF) | (0xEB << 24);
    const ImU32 border = palette_.GetColor(ColorPalette::Key::kRulerLine)
                             .value_or(kOutlineVariantColor);
    if (show_delete_button) {
      OverlayPillHitTarget target = BuildOverlayPillTarget(
          layout, GetInteractiveOverlayArea(), std::move(text), fill,
          text_color, border, kCloseButtonColor, kCloseButtonHoverColor);
      target.kind = OverlayPillHitTarget::Kind::kTimeRange;
      target.range = range;
      overlay_pill_hit_targets_.push_back(std::move(target));
    } else {
      DrawOverlayPillBox(ImGui::GetWindowDrawList(), layout, text, fill,
                         text_color, border);
    }
  } else if (show_delete_button) {
    const Pixel y = ResolveOverlayPillY(
        base_y, visible_range_rect.GetCenter().x - kCloseButtonSize * 0.5f,
        kCloseButtonSize, size.y);
    const ImVec2 text_pos(left + kOverlayPillPaddingX,
                          y + kOverlayPillPaddingY);
    const DeleteButtonLayout layout = GetDeleteButtonLayout(
        text_size, text_pos, visible_range_rect, full_range_rect);
    OverlayPillHitTarget target;
    target.kind = OverlayPillHitTarget::Kind::kTimeRange;
    target.range = range;
    target.button_pos = layout.button_pos;
    target.close_bg_color = kCloseButtonColor;
    target.close_hover_color = kCloseButtonHoverColor;
    target.close_rect =
        ClampedCloseButtonRect(layout.button_pos, GetInteractiveOverlayArea());
    target.pill_rect = target.close_rect;
    target.has_label_rect = false;
    target.has_pill_box = false;
    overlay_pill_hit_targets_.push_back(std::move(target));
  }
}

DeleteButtonLayout Timeline::GetDeleteButtonLayout(
    const ImVec2& text_size, const ImVec2& text_pos,
    const ImRect& visible_range_rect, const ImRect& full_range_rect) const {
  ImVec2 button_pos;
  ImRect hover_rect;
  bool text_fits = false;

  // Check if the full pill (text + close button + horizontal padding) fits in
  // the visible range.
  const Pixel pill_width =
      ComputeOverlayPillSize(text_size, /*has_close_button=*/true).x;
  if (visible_range_rect.GetWidth() >= pill_width) {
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

void Timeline::DrawCloseButtonVisual(ImDrawList* draw_list,
                                     const ImVec2& button_pos, ImU32 bg_color,
                                     ImU32 hover_color, bool hovered) const {
  const Pixel button_size = kCloseButtonSize;
  const ImU32 button_color = hovered ? hover_color : bg_color;
  const ImVec2 center(button_pos.x + button_size / 2.0f,
                      button_pos.y + button_size / 2.0f);
  draw_list->AddCircleFilled(center, button_size / 2.0f, button_color);

  const Pixel x_radius = button_size * 0.25f;
  draw_list->AddLine(ImVec2(center.x - x_radius, center.y - x_radius),
                     ImVec2(center.x + x_radius, center.y + x_radius),
                     kWhiteColor);
  draw_list->AddLine(ImVec2(center.x - x_radius, center.y + x_radius),
                     ImVec2(center.x + x_radius, center.y - x_radius),
                     kWhiteColor);
}

ImRect Timeline::GetInteractiveOverlayArea() const {
  ImRect area = GetTimelineArea();
  const Pixel splitter_overlap = std::max(0.0f, kSplitterWidth - kSplitterOffset);
  area.Min.x = std::min(area.Max.x, area.Min.x + splitter_overlap);
  return area;
}

Timeline::OverlayPillHitTarget Timeline::BuildOverlayPillTarget(
    const OverlayPillLayout& layout, const ImRect& interactive_area,
    std::string text, ImU32 fill_color, ImU32 text_color,
    std::optional<ImU32> border_color, ImU32 close_bg_color,
    ImU32 close_hover_color) const {
  OverlayPillHitTarget target;
  target.visual_layout = layout;
  target.pill_text = std::move(text);
  target.fill_color = fill_color;
  target.text_color = text_color;
  target.border_color = border_color;
  target.has_pill_box = true;
  target.button_pos = layout.close_button_pos;
  target.close_bg_color = close_bg_color;
  target.close_hover_color = close_hover_color;
  target.pill_rect = ClampRectToArea(layout.pill_rect, interactive_area);
  target.label_rect = ClampRectToArea(
      ImRect(layout.pill_rect.Min,
             ImVec2(layout.close_button_pos.x, layout.pill_rect.Max.y)),
      interactive_area);
  target.close_rect =
      ClampedCloseButtonRect(layout.close_button_pos, interactive_area);
  target.anchor_pos = layout.pill_rect.Min;
  target.has_label_rect = true;
  return target;
}

void Timeline::EmitEditAnnotationLabel(
    const OverlayPillHitTarget& target) const {
  if (!event_callback_) return;
  EventData payload;
  if (target.kind == OverlayPillHitTarget::Kind::kTimeRange) {
    payload.try_emplace(std::string(kEditAnnotationKind),
                        std::string(kEditAnnotationKindTimeRange));
    payload.try_emplace(std::string(kSelectedTimeRangeStart),
                        target.range.start());
    payload.try_emplace(std::string(kSelectedTimeRangeEnd), target.range.end());
    payload.try_emplace(std::string(kEditAnnotationLabelText),
                        std::string(GetSelectedTimeRangeLabel(target.range)));
  } else {
    payload.try_emplace(std::string(kEditAnnotationKind),
                        std::string(kEditAnnotationKindBookmark));
    payload.try_emplace(std::string(kBookmarkTime), target.bookmark_time);
    payload.try_emplace(std::string(kEditAnnotationLabelText),
                        std::string(GetBookmarkLabel(target.bookmark_time)));
  }
  payload.try_emplace(std::string(kEditAnnotationScreenX),
                      static_cast<double>(target.anchor_pos.x));
  payload.try_emplace(std::string(kEditAnnotationScreenY),
                      static_cast<double>(target.anchor_pos.y));
  event_callback_(kEditAnnotationLabel, payload);
}

bool Timeline::IsPointerOverOverlayPill() const {
  return HitTestOverlayPills(/*clip=*/false).any_hovered;
}

Timeline::OverlayPillHoverState Timeline::HitTestOverlayPills(bool clip) const {
  OverlayPillHoverState state;
  if (is_dragging_ || is_resizing_label_column_ || is_dragging_track()) {
    return state;
  }
  // Walk front-to-back (reverse draw order) so only the topmost rendered pill
  // handles hover and clicks; opaque pills occlude anything behind them.
  for (int i = static_cast<int>(overlay_pill_hit_targets_.size()) - 1; i >= 0;
       --i) {
    const OverlayPillHitTarget& target = overlay_pill_hit_targets_[i];
    if (IsNonEmptyRect(target.close_rect) &&
        ImGui::IsMouseHoveringRect(target.close_rect.Min,
                                   target.close_rect.Max, clip)) {
      state.close_idx = i;
      state.any_hovered = true;
      break;
    }
    if (annotation_label_editing_enabled_ && target.has_label_rect &&
        IsNonEmptyRect(target.label_rect) &&
        ImGui::IsMouseHoveringRect(target.label_rect.Min,
                                   target.label_rect.Max, clip)) {
      state.label_idx = i;
      state.pill_idx = i;
      state.any_hovered = true;
      break;
    }
    if (IsNonEmptyRect(target.pill_rect) &&
        ImGui::IsMouseHoveringRect(target.pill_rect.Min,
                                   target.pill_rect.Max, clip)) {
      if (annotation_label_editing_enabled_) {
        state.pill_idx = i;
        state.any_hovered = true;
        break;
      }
      if (target.has_pill_box) {
        // Keep opaque front pills occluding hidden back close buttons while
        // allowing underlying track clicks to pass through.
        break;
      }
    }
  }
  return state;
}

void Timeline::DrawOverlayPills(int hovered_close_idx) const {
  // Draw each pill's box, text, and close button together in forward order
  // clipped to `timeline_area` so front pills cleanly occlude back close
  // buttons.
  const ImRect timeline_area = GetTimelineArea();
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  draw_list->PushClipRect(timeline_area.Min, timeline_area.Max,
                          /*intersect_with_current_clip_rect=*/true);
  for (int i = 0; i < static_cast<int>(overlay_pill_hit_targets_.size()); ++i) {
    const OverlayPillHitTarget& target = overlay_pill_hit_targets_[i];
    if (target.has_pill_box) {
      DrawOverlayPillBox(draw_list, target.visual_layout, target.pill_text,
                         target.fill_color, target.text_color,
                         target.border_color);
    }
    DrawCloseButtonVisual(draw_list, target.button_pos, target.close_bg_color,
                          target.close_hover_color, i == hovered_close_idx);
  }
  draw_list->PopClipRect();
}

void Timeline::DispatchOverlayPillAction(
    const std::optional<OverlayPillHitTarget>& delete_target,
    const std::optional<OverlayPillHitTarget>& edit_target) {
  if (delete_target.has_value()) {
    if (delete_target->kind == OverlayPillHitTarget::Kind::kTimeRange) {
      RemoveSelectedTimeRange(delete_target->range);
      if (current_selected_time_range_ &&
          *current_selected_time_range_ == delete_target->range) {
        current_selected_time_range_.reset();
      }
    } else {
      RemoveBookmark(delete_target->bookmark_time);
    }
  } else if (edit_target.has_value()) {
    EmitEditAnnotationLabel(*edit_target);
  }
}

void Timeline::ProcessOverlayPillInteractions() {
  if (overlay_pill_hit_targets_.empty()) {
    if (!ImGui::IsMouseDown(0)) {
      pressed_overlay_pill_.reset();
    }
    return;
  }

  const OverlayPillHoverState hover = HitTestOverlayPills();
  if (hover.any_hovered) {
    overlay_pill_hovered_this_frame_ = true;
  }
  DrawOverlayPills(hover.close_idx);

  const ImGuiIO& io = ImGui::GetIO();
  const bool unmodified =
      !io.KeyShift && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt;

  std::optional<OverlayPillHitTarget> delete_target;
  std::optional<OverlayPillHitTarget> edit_target;

  if (hover.close_idx != -1) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (ImGui::IsMouseClicked(0)) {
      close_button_pressed_ = true;
      delete_target = overlay_pill_hit_targets_[hover.close_idx];
    }
  } else if (hover.label_idx != -1 && unmodified) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (ImGui::IsMouseClicked(0)) {
      const OverlayPillHitTarget& target =
          overlay_pill_hit_targets_[hover.label_idx];
      overlay_pill_pressed_ = true;
      pressed_overlay_pill_ = PressedOverlayPill{
          .kind = target.kind,
          .range = target.range,
          .bookmark_time = target.bookmark_time,
      };
    }
  } else if (hover.pill_idx != -1) {
    // Consume clicks in pill chrome/padding or modifier-clicks on the pill so
    // they do not leak into underlying track clicks or drags.
    if (ImGui::IsMouseClicked(0)) {
      overlay_pill_pressed_ = true;
    }
  }

  if (ImGui::IsMouseReleased(0) && pressed_overlay_pill_.has_value()) {
    const PressedOverlayPill pressed = *pressed_overlay_pill_;
    pressed_overlay_pill_.reset();
    if (unmodified && !HasMovedBeyondClickDistance() && hover.label_idx != -1) {
      const OverlayPillHitTarget& hovered =
          overlay_pill_hit_targets_[hover.label_idx];
      const bool same_target =
          hovered.kind == pressed.kind &&
          (pressed.kind == OverlayPillHitTarget::Kind::kTimeRange
               ? AreOverlayRangesClose(hovered.range, pressed.range)
               : AreOverlayTimesClose(hovered.bookmark_time,
                                      pressed.bookmark_time));
      if (same_target) {
        edit_target = hovered;
      }
    }
  } else if (!ImGui::IsMouseDown(0) && !ImGui::IsMouseReleased(0)) {
    pressed_overlay_pill_.reset();
  }

  DispatchOverlayPillAction(delete_target, edit_target);
}

void Timeline::MaybeRevealPendingTrackMoves() {
  if (!pending_track_moves_) return;
  const ImGuiIO& io = ImGui::GetIO();
  // Keyboard navigation can change the viewport without moving the pointer.
  // Reveal the batch before checking whether the new view needs more data.
  const bool should_reveal =
      pending_track_moves_->target_range != visible_range_.target() ||
      !pending_track_moves_->button.Contains(io.MousePos) || io.AppFocusLost ||
      io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f ||
      should_restore_scroll_ || !track_management_enabled_ ||
      ImGui::IsKeyPressed(ImGuiKey_Escape);
  if (!should_reveal) return;
  if (should_restore_scroll_) {
    ClearPendingTrackMoves();
  } else {
    ClearPendingTrackMovesPreservingScroll(last_scroll_y_);
  }
}

bool Timeline::DiscardPendingTrackMoves() {
  if (!pending_track_moves_) return false;
  pending_track_moves_.reset();
  should_restore_scroll_ = true;
  return true;
}

bool Timeline::ClearPendingTrackMoves() {
  if (!DiscardPendingTrackMoves()) return false;
  UpdateLevelPositions(timeline_data_);
  return true;
}

bool Timeline::ClearPendingTrackMovesPreservingScroll(Pixel scroll_y) {
  if (!pending_track_moves_) return false;
  // `ClearPendingTrackMoves()` keeps `timeline_data_.groups` intact, so anchor
  // by the first visible concrete group index at `scroll_y` when scrolled past
  // the top track (avoiding ambiguous key matches and preserving the
  // top-of-list view when `scroll_y < top`).
  int anchor_group_index = -1;
  Pixel anchor_local_offset = 0.0f;
  bool saw_first_visible = false;
  for (const Group* group : flattened_groups_) {
    const int idx = VisibleGroupIndex(group);
    if (idx < 0) continue;
    const Pixel top = GetGroupTop(group);
    if (!saw_first_visible) {
      saw_first_visible = true;
      if (scroll_y < top) break;
    }
    if (GetGroupBottom(group) > scroll_y) {
      anchor_group_index = idx;
      anchor_local_offset = scroll_y - top;
      break;
    }
  }
  ClearPendingTrackMoves();
  if (anchor_group_index >= 0 &&
      anchor_group_index < static_cast<int>(group_offsets_.size())) {
    last_scroll_y_ = std::max(
        0.0f, group_offsets_[anchor_group_index] + anchor_local_offset);
  } else {
    last_scroll_y_ = std::max(0.0f, scroll_y);
  }
  return true;
}

void Timeline::DeferTrackPlacement(int group_index,
                                   const Group* absl_nonnull destination) {
  const HeaderSection source =
      IsGroupPinned(group_index) ? HeaderSection::kPinned : HeaderSection::kAll;
  const size_t section_begin = source == HeaderSection::kPinned
                                   ? header_pinned_index_ + 1
                                   : header_all_index_ + 1;
  const size_t section_end = source == HeaderSection::kPinned
                                 ? header_all_index_
                                 : flattened_groups_.size();
  const Group* const clicked = &timeline_data_.groups[group_index];
  // Defer only when a differently named process remains after `group_index` in
  // the source section and no same-named duplicate sits above it (membership is
  // keyed by name, so removing an earlier duplicate shifts rows up).
  bool seen_clicked = false;
  bool duplicate_above = false;
  bool other_below = false;
  for (size_t i = section_begin; i < section_end; ++i) {
    const Group* const candidate = flattened_groups_[i];
    if (candidate->nesting_level != kProcessNestingLevel) continue;
    if (candidate == clicked) {
      seen_clicked = true;
    } else if (!seen_clicked) {
      if (candidate->name == clicked->name) duplicate_above = true;
    } else if (candidate->name != clicked->name) {
      other_below = true;
      break;
    }
  }
  if (!seen_clicked || duplicate_above || !other_below) {
    DiscardPendingTrackMoves();
    return;
  }
  if (!pending_track_moves_) {
    PendingTrackMoves& moves = pending_track_moves_.emplace();
    moves.target_range = visible_range_.target();
    const ImVec2 win_pos = ImGui::GetWindowPos();
    const ImVec2 win_size = ImGui::GetWindowSize();
    moves.button = ClampRectToArea(
        ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()),
        ImRect(win_pos,
               ImVec2(win_pos.x + win_size.x, win_pos.y + win_size.y)));
    moves.content_height = group_offsets_.back();
    if (HeaderRowHeight(destination) == 0.0f) moves.new_header = destination;
  }
  pending_track_moves_->processes.insert(clicked->name);
}

bool Timeline::DrawTrackManagementButtons(int group_index, const Group& group,
                                          const ImVec2& tracks_start_pos,
                                          Pixel centereable_height) {
  if (!HasTrackManagementButtons(group_index)) return false;

  bool needs_layout_update = false;

  // The buttons are right-aligned in the label column with a small margin
  // before the splitter: [pin] spacing [hide] margin | splitter, or
  // [pin] spacing [hide] gap [drag handle] margin | splitter when reordering
  // is on, even for a disabled handle. The pin and hide buttons share an
  // overlapping hit layout with glyph centers `kTrackManagementButtonSpacing`
  // apart.
  const Pixel drag_handle_width =
      ShouldShowTrackReorderHandle(group_index)
          ? kTrackIconButtonSize + kTrackIconButtonGap
          : 0.0f;
  const Pixel row_y = tracks_start_pos.y + group_offsets_[group_index];
  const Pixel hide_x = tracks_start_pos.x + label_width_ - kSplitterOffset -
                       kTrackIconButtonMarginRight - kTrackIconButtonSize -
                       drag_handle_width;
  const Pixel pin_x = hide_x - kTrackManagementButtonSpacing;

  // The overlap between the two 32x32 hit targets resolves deterministically
  // to the nearest glyph center at the midpoint boundary.
  const Pixel overlap = kTrackIconButtonSize - kTrackManagementButtonSpacing;
  const Pixel half_overlap = overlap * 0.5f;
  const Pixel effective_hit_width = kTrackIconButtonSize - half_overlap;

  // Position and draw Pin button
  ImGui::SetCursorPos(ImVec2(pin_x, row_y));
  const bool is_pinned = pinned_track_names_.contains(group.name);
  const bool is_track_hidden = hidden_track_names_.contains(group.name);
  if (DrawPinButton(group_index, centereable_height, is_pinned,
                    /*hit_offset_x=*/0.0f, effective_hit_width)) {
    if (!is_pinned && !is_track_hidden) {
      DeferTrackPlacement(group_index, &header_pinned_);
    }
    needs_layout_update = true;
    minimap_schedule_dirty_ = true;
    ShowNavigationWarningNotification(
        is_pinned
            ? absl::StrCat(kUnpinnedProcessNotificationPrefix, group.name)
            : absl::StrCat(kPinnedProcessNotificationPrefix, group.name));
  }

  // Position and draw Hide button
  ImGui::SetCursorPos(ImVec2(hide_x, row_y));
  if (DrawHideButton(group_index, centereable_height, is_track_hidden,
                     /*hit_offset_x=*/half_overlap, effective_hit_width)) {
    if (!is_track_hidden) DeferTrackPlacement(group_index, &header_hidden_);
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
  // Rows do not react to the pointer while a track is dragged over them.
  if (is_dragging_track()) return false;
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
      hit_offset_x, hit_width);

  bool toggled = false;
  if (state.clicked) {
    auto it = hidden_track_names_.find(group.name);
    if (it != hidden_track_names_.end()) {
      hidden_track_names_.erase(it);
      toggled = true;
    } else {
      if (all_processes_count_ + pinned_processes_count_ > 1) {
        // An empty section has no header row to toggle, so "Hidden" starts
        // collapsed when it gets its first process.
        if (hidden_processes_count_ == 0) header_hidden_expanded_ = false;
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
      hit_offset_x, hit_width);

  bool toggled = false;
  if (state.clicked) {
    if (is_pinned) {
      pinned_track_names_.erase(group.name);
      user_unpinned_track_names_.insert(group.name);
    } else {
      // An empty section has no header row to toggle, so "Pinned" starts
      // expanded when it gets its first process.
      if (pinned_processes_count_ == 0) header_pinned_expanded_ = true;
      pinned_track_names_.insert(group.name);
      user_unpinned_track_names_.erase(group.name);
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

  // Go back or forward between visited views ('Alt+<-' or 'Alt+->'). With Alt,
  // the two arrow keys neither pan nor select another event (see below), and
  // releasing Alt before the arrow keeps the key suppressed until release.
  if (!ImGui::IsKeyDown(ImGuiKey_LeftArrow)) {
    alt_left_arrow_consumed_ = false;
  }
  if (!ImGui::IsKeyDown(ImGuiKey_RightArrow)) {
    alt_right_arrow_consumed_ = false;
  }
  const bool alt_only =
      io.KeyAlt && !io.KeyShift && !io.KeyCtrl && !io.KeySuper;
  if (alt_only && ImGui::IsKeyPressed(ImGuiKey_LeftArrow, /*repeat=*/false)) {
    alt_left_arrow_consumed_ = true;
    if (!IsAnyDragActive() && !GoToPreviousView()) {
      ShowNavigationWarningNotification(kCannotGoBackNotification);
    }
    is_interacting = true;
  }
  if (alt_only && ImGui::IsKeyPressed(ImGuiKey_RightArrow, /*repeat=*/false)) {
    alt_right_arrow_consumed_ = true;
    if (!IsAnyDragActive() && !GoToNextView()) {
      ShowNavigationWarningNotification(kCannotGoForwardNotification);
    }
    is_interacting = true;
  }

  // Pan left ('a', or LeftArrow when no event is selected)
  if (ImGui::IsKeyDown(ImGuiKey_A) ||
      (selected_event_index_ == -1 && !io.KeyAlt && !alt_left_arrow_consumed_ &&
       ImGui::IsKeyDown(ImGuiKey_LeftArrow))) {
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
      (selected_event_index_ == -1 && !io.KeyAlt &&
       !alt_right_arrow_consumed_ && ImGui::IsKeyDown(ImGuiKey_RightArrow))) {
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
      CancelActiveMouseInteraction();
    }
  }

  // Toggle grid lines ('g')
  if (ImGui::IsKeyPressed(ImGuiKey_G)) {
    show_grid_ = !show_grid_;
    is_interacting = true;
  }

  // Zoom to selection ('f')
  if (ImGui::IsKeyPressed(ImGuiKey_F, /*repeat=*/false)) {
    if (ZoomToSelection()) {
      is_interacting = true;
    }
  }

  // Reset viewport zoom ('0')
  if (ImGui::IsKeyPressed(ImGuiKey_0)) {
    ResetView();
    is_interacting = true;
  }

  // Add a bookmark at the pointer's time ('b').
  if (bookmarks_enabled_ && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt &&
      ImGui::IsKeyPressed(ImGuiKey_B, /*repeat=*/false)) {
    const double px_per_time = px_per_time_unit();
    const ImRect timeline_area = GetTimelineArea();
    // Include the top ruler band alongside the tracks area so hovering a ruler
    // tick and pressing 'B' places a bookmark at that timestamp.
    const ImVec2 hover_min(timeline_area.Min.x,
                           std::min(timeline_area.Min.y, ruler_screen_y_));
    if (px_per_time > 0 &&
        ImGui::IsMouseHoveringRect(hover_min, timeline_area.Max,
                                   /*clip=*/false)) {
      const Microseconds time = PixelToTime(
          ImGui::GetMousePos().x - timeline_area.Min.x, px_per_time);
      AddBookmark(time);
      is_interacting = true;
    }
  }

  // Undo / redo edits to selected time ranges ('Ctrl/Cmd+Z',
  // 'Ctrl/Cmd+Shift+Z', or non-macOS 'Ctrl+Y').
  if (canvas_undo_redo_enabled_) {
    const bool has_primary_mod = io.KeyCtrl != io.KeySuper;
    if (has_primary_mod && !io.KeyShift && !io.KeyAlt &&
        ImGui::IsKeyPressed(ImGuiKey_Z, /*repeat=*/false)) {
      if (UndoSelectedTimeRangeEdit()) {
        is_interacting = true;
      }
    } else if (!io.KeyAlt &&
               ((has_primary_mod && io.KeyShift &&
                 ImGui::IsKeyPressed(ImGuiKey_Z, /*repeat=*/false)) ||
                (io.KeyCtrl && !io.KeySuper && !io.KeyShift &&
                 ImGui::IsKeyPressed(ImGuiKey_Y, /*repeat=*/false)))) {
      if (RedoSelectedTimeRangeEdit()) {
        is_interacting = true;
      }
    }
  }

  // Mark interest range ('m')
  if (ImGui::IsKeyPressed(ImGuiKey_M, /*repeat=*/false)) {
    const std::optional<TimeRange> target_range = GetSelectionTimeRange();
    if (target_range.has_value()) {
      ToggleSelectedTimeRange(*target_range);
      is_interacting = true;
    } else if (!selected_time_ranges_.empty()) {
      // When no event is selected, pressing 'm' clears all marked interest
      // ranges.
      ClearSelectedTimeRanges();
      is_interacting = true;
    }
  }

  // Select previous event ('<-' when event selected, or 'Shift+Tab')
  if ((selected_event_index_ != -1 && !io.KeyAlt && !alt_left_arrow_consumed_ &&
       ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) ||
      (ImGui::IsKeyPressed(ImGuiKey_Tab) && io.KeyShift)) {
    SelectPreviousEvent();
    is_interacting = true;
  }

  // Select next event ('->' when event selected, or 'Tab')
  if ((selected_event_index_ != -1 && !io.KeyAlt &&
       !alt_right_arrow_consumed_ &&
       ImGui::IsKeyPressed(ImGuiKey_RightArrow)) ||
      (ImGui::IsKeyPressed(ImGuiKey_Tab) && !io.KeyShift)) {
    SelectNextEvent();
    is_interacting = true;
  }

  // Mouse Mode shortcuts
  if (ImGui::IsKeyPressed(ImGuiKey_1)) {
    set_mouse_mode(MouseMode::kSelect);
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_2)) {
    set_mouse_mode(MouseMode::kPan);
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_3)) {
    set_mouse_mode(MouseMode::kZoom);
    EmitMouseModeChanged();
  }
  if (ImGui::IsKeyPressed(ImGuiKey_4)) {
    set_mouse_mode(MouseMode::kTiming);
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
    is_wheel_panning_ = !io.KeyShift;
    Pan(horizontal_pan_delta, /*warn_at_boundary=*/false);
    is_wheel_panning_ = false;
  }
  if (vertical_scroll_delta != 0.0f) Scroll(vertical_scroll_delta);

  return true;
}

// Checks if there is a pending request to vertically scroll to a specific
// event or group, and sets next window scroll to make it visible if it's out of
// view.
void Timeline::ProcessPendingScroll() {
  const bool revealed_deferred =
      (event_index_to_scroll_to_ >= 0 || group_index_to_scroll_to_ >= 0) &&
      ClearPendingTrackMoves();
  Pixel y_top = 0.0f;
  Pixel y_bottom = 0.0f;
  bool is_pinned = false;
  if (event_index_to_scroll_to_ >= 0 &&
      static_cast<size_t>(event_index_to_scroll_to_) <
          timeline_data_.total_events()) {
    const int level =
        timeline_data_.GetEntryLevelSafe(event_index_to_scroll_to_);
    if (level < 0 ||
        static_cast<size_t>(level) >= visible_level_offsets_.size()) {
      return;
    }
    const Pixel y_center = visible_level_offsets_[level];
    y_top = y_center - kEventHeight * 0.5f;
    y_bottom = y_center + kEventHeight * 0.5f;
    is_pinned = IsLevelPinned(level);
  } else if (group_index_to_scroll_to_ >= 0 &&
             static_cast<size_t>(group_index_to_scroll_to_) <
                 timeline_data_.groups.size()) {
    const size_t group_idx = static_cast<size_t>(group_index_to_scroll_to_);
    if (group_idx >= group_offsets_.size() ||
        group_idx >= group_heights_.size()) {
      return;
    }
    y_top = group_offsets_[group_idx];
    y_bottom = y_top + group_heights_[group_idx];
    is_pinned = IsGroupPinned(group_index_to_scroll_to_);
  } else {
    event_index_to_scroll_to_ = -1;
    group_index_to_scroll_to_ = -1;
    return;
  }

  Pixel window_height = ImGui::GetWindowHeight();
  Pixel current_scroll_y = ImGui::GetScrollY();

  // Default target scroll position is current scroll position.
  Pixel target_scroll_y = current_scroll_y;

  // While the Pinned section can stick to the top of the viewport, its rows
  // never scroll out above it, and the rows after it have to clear it.
  const bool can_stick = CanStickPinnedSection(window_height);
  const bool is_docked =
      is_pinned && can_stick && current_scroll_y > header_pinned_offset_;
  const Pixel top_inset = can_stick && !is_pinned && y_top >= header_all_offset_
                              ? PinnedSectionHeight()
                              : 0.0f;

  // Check if the event is already fully visible.
  bool is_fully_visible =
      is_docked || ((y_top >= current_scroll_y + top_inset) &&
                    (y_bottom <= current_scroll_y + window_height));

  if (is_fully_visible) {
    // Event is fully visible, no need to scroll.
  } else if (y_top < current_scroll_y + top_inset) {
    // Case A: Event is above the current viewport, scroll up until top is
    // visible.
    target_scroll_y = y_top - top_inset;
  } else if (y_bottom > current_scroll_y + window_height) {
    // Case B: Event is below the current viewport, scroll down until bottom
    // is visible.
    target_scroll_y = y_bottom - window_height;
  }

  // Ensure scroll value is not negative.
  target_scroll_y = std::max(0.0f, target_scroll_y);

  // Trigger scroll if target position changed.
  if (target_scroll_y != current_scroll_y) {
    pending_history_scroll_view_.reset();
    if (revealed_deferred) {
      // `ClearPendingTrackMoves()` armed `should_restore_scroll_`, so write
      // `last_scroll_y_` for the next frame's `SetNextWindowScroll()`.
      last_scroll_y_ = target_scroll_y;
    } else {
      ImGui::SetScrollY(target_scroll_y);
    }
    // Request a redraw to ensure the UI updates immediately after scrolling.
    if (redraw_callback_) redraw_callback_();
  } else if (revealed_deferred && redraw_callback_) {
    redraw_callback_();
  }

  // Reset request flag to prevent repeated scrolling.
  event_index_to_scroll_to_ = -1;
  group_index_to_scroll_to_ = -1;
}

void Timeline::EmitEventDeselected() {
  has_reported_single_selection_ = false;
  SetSelectionPanelState(SelectionPanelKind::kNone);
  EventData event_data;
  event_data.try_emplace(kEventSelectedIndex, -1);
  event_data.try_emplace(kEventSelectedName, std::string());
  event_data.try_emplace(kEventSelectedStart, 0.0);
  event_data.try_emplace(kEventSelectedDuration, 0.0);
  event_data.try_emplace(kEventSelectedStartFormatted, std::string());
  event_data.try_emplace(kEventSelectedDurationFormatted, std::string());

  event_callback_(kEventSelected, event_data);
}

void Timeline::ToggleEventInMultiSelection(int event_index) {
  const bool had_single_selection = selected_event_index_ != -1;
  if (had_single_selection) {
    selected_event_indices_.insert(selected_event_index_);
    SetSelectedEventIndex(-1);
  }
  ClearCounterSelection();
  if (selected_event_indices_.contains(event_index)) {
    selected_event_indices_.erase(event_index);
  } else {
    selected_event_indices_.insert(event_index);
  }
  if ((had_single_selection || has_reported_single_selection_) &&
      selected_event_indices_.empty()) {
    EmitEventDeselected();
  }
  CalculateAndEmitMetrics(GetSelectionMetricsTimeRange());
  // The rows were already drawn with the previous outlines.
  if (redraw_callback_) redraw_callback_();
}

void Timeline::HandlePlainEventClick() {
  const int event_index = std::exchange(plain_clicked_event_index_, -1);
  const ImGuiIO& io = ImGui::GetIO();
  if (io.AppFocusLost) last_event_click_.reset();
  if (!ImGui::IsMouseReleased(0)) return;
  // Any other release, such as the end of a drag or of a click with a modifier
  // key, on an empty space or on an overlay button, separates two clicks.
  const std::optional<EventClick> previous_click =
      std::exchange(last_event_click_, std::nullopt);
  if (event_index == -1) return;

  const EventClick click = {.event_index = event_index,
                            .press_time = mouse_press_time_,
                            .press_pos = io.MouseClickedPos[0]};
  if (previous_click.has_value() &&
      previous_click->event_index == event_index &&
      click.press_time - previous_click->press_time <
          absl::Seconds(io.MouseDoubleClickTime)) {
    const float dx = click.press_pos.x - previous_click->press_pos.x;
    const float dy = click.press_pos.y - previous_click->press_pos.y;
    if (dx * dx + dy * dy <
        io.MouseDoubleClickMaxDist * io.MouseDoubleClickMaxDist) {
      SelectSameNamedEventsInView(event_index);
      return;
    }
  }
  last_event_click_ = click;
}

size_t Timeline::FindFirstEventInView(int level, LevelEventsView events) const {
  const Microseconds view_start = visible_range().start();
  // Returns 0 for a level with overlapping events that was not drawn yet,
  // because the index of its event ends is not built. Do not build it here, as
  // it is large. No event that starts earlier than the longest duration before
  // the view reaches into the view.
  const size_t first = FindFirstVisibleEventIndex(level, events, view_start,
                                                  /*include_equal=*/true);
  if (static_cast<size_t>(level) >= timeline_data_.level_stats.size()) {
    return first;
  }
  const FlameChartTimelineData::LevelStats& stats =
      timeline_data_.level_stats[level];
  if (stats.count != events.size()) return first;
  constexpr Microseconds kRoundingSlack = 0.001;
  const Microseconds min_start =
      view_start - static_cast<double>(stats.max_dur_ps) / 1e6 - kRoundingSlack;
  return std::max(first, events.PartitionPoint([&](int index) {
    return timeline_data_.EntryStartUs(index) < min_start;
  }));
}

void Timeline::ResetForMultiSelection() {
  selected_event_indices_.clear();
  selected_event_indices_.reserve(timeline_data_.total_events());
  selected_counter_points_.clear();
  pending_counter_reveal_.reset();
  has_reported_single_selection_ = false;
  SetSelectedEventIndex(-1);
  ClearCounterSelection();
}

void Timeline::ForEachEventOverlapping(
    LevelEventsView events, size_t first, const TimeRange& range,
    bool include_touching_end,
    absl::FunctionRef<void(int, Microseconds, Microseconds)> on_event) const {
  const size_t total_events = timeline_data_.total_events();
  for (size_t k = first; k < events.size(); ++k) {
    const int index = events[k];
    if (index < 0 || static_cast<size_t>(index) >= total_events) continue;
    const Microseconds start = timeline_data_.EntryStartUs(index);
    if (start > range.end()) break;
    const Microseconds end =
        start + ClampNonNegativeDuration(timeline_data_.EntryTotalUs(index));
    if (include_touching_end ? (end < range.start())
                             : (end <= range.start())) {
      continue;
    }
    on_event(index, start, end);
  }
}

void Timeline::SelectSameNamedEventsInView(int event_index) {
  const Group* const group = timeline_data_.FindGroupForLevel(
      timeline_data_.GetEntryLevelSafe(event_index));
  if (group == nullptr) return;
  const absl::string_view name = GetEventName(group, event_index);
  const TimeRange& view = visible_range();

  // Pre-resolve matching interned string IDs before scanning levels so each
  // candidate check on packed traces is an integer comparison instead of a
  // string-pool decode + string comparison.
  const bool use_interned_ids =
      !timeline_data_.interned_string_pool.empty() &&
      timeline_data_.entry_names.empty() && !name.empty();
  absl::InlinedVector<uint32_t, 4> matching_name_ids;
  if (use_interned_ids) {
    const std::vector<std::string>& pool = timeline_data_.interned_string_pool;
    if (!group->local_name_ids.empty() &&
        timeline_data_.entry_name_indices.empty()) {
      for (const uint32_t global_id : group->local_name_ids) {
        if (global_id < pool.size() && pool[global_id] == name) {
          matching_name_ids.push_back(global_id);
        }
      }
    } else {
      for (size_t global_id = 0; global_id < pool.size(); ++global_id) {
        if (pool[global_id] == name) {
          matching_name_ids.push_back(static_cast<uint32_t>(global_id));
        }
      }
    }
  }
  const auto matches_target_name = [&](int index) -> bool {
    if (!use_interned_ids) {
      return GetEventName(group, index) == name;
    }
    const uint32_t id =
        timeline_data_.EntryNameId(*group, static_cast<size_t>(index));
    if (matching_name_ids.size() == 1) {
      return id == matching_name_ids[0];
    }
    return absl::c_linear_search(matching_name_ids, id);
  };

  ResetForMultiSelection();
  // The clicked event is always selected, even if it is only in view because of
  // its minimum drawn width.
  selected_event_indices_.insert(event_index);

  // Note: on `raw_events_compacted` overview levels, `LevelEvents(level)` only
  // holds MIP representatives rather than every raw event.
  const int end_level =
      std::min(GetNextGroupStartLevel(timeline_data_, GetGroupIndex(group)),
               timeline_data_.total_levels());
  for (int level = std::max(0, group->start_level); level < end_level;
       ++level) {
    const LevelEventsView events = timeline_data_.LevelEvents(level);
    if (events.empty()) continue;
    ForEachEventOverlapping(
        events, FindFirstEventInView(level, events), view,
        /*include_touching_end=*/true,
        [&](int index, Microseconds /*start*/, Microseconds /*end*/) {
          if (matches_target_name(index)) {
            selected_event_indices_.insert(index);
          }
        });
  }
  CalculateAndEmitMetrics(GetSelectionMetricsTimeRange());
  // The rows were already drawn with the previous outlines.
  if (redraw_callback_) redraw_callback_();
}

void Timeline::HandleEventDeselection() {
  const bool has_single_selection = has_reported_single_selection_ ||
                                    selected_event_index_ != -1 ||
                                    selected_group_index_ != -1;
  const bool has_rectangle_selection =
      (!selected_event_indices_.empty() || !selected_counter_points_.empty());

  // If an event was selected (or a deferred counter reveal is pending), and the
  // user clicks on an empty area (i.e., not on any event), clear it.
  if ((has_single_selection || has_rectangle_selection ||
       pending_counter_reveal_.has_value()) &&
      ImGui::IsMouseReleased(0) &&
      ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) &&
      !event_clicked_this_frame_) {
    const bool is_click = IsReleaseAClick();
    if (is_click) {
      pending_counter_reveal_.reset();
      if (has_single_selection) {
        has_reported_single_selection_ = false;
        SetSelectedEventIndex(-1);
        ClearCounterSelection();
        EmitEventDeselected();
      }

      if (has_rectangle_selection) {
        selected_event_indices_.clear();
        selected_counter_points_.clear();
        // In select mode, HandleMouseRelease() emits the metrics after a click.
        if (mouse_mode_ != MouseMode::kSelect || !is_selecting_) {
          CalculateAndEmitMetrics();
        } else {
          // Canceling the click before that has to emit them as well.
          cleared_multi_selection_on_press_ = true;
        }
      }

      if (redraw_callback_) redraw_callback_();
    }
  }
}

bool Timeline::HandleMouse(std::optional<Pixel>& pending_press_origin_x) {
  const ImRect timeline_area = GetTimelineArea();
  const bool is_mouse_over_timeline =
      ImGui::IsMouseHoveringRect(timeline_area.Min, timeline_area.Max);

  if (time_range_resizing_state_.has_value()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
  } else if (deferred_prompt_hovered_this_frame_ && !ImGui::IsMouseDown(0)) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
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

  // The press itself is handled later in `Draw()`, once the overlay, which is
  // drawn after the tracks, had the chance to take it.
  if (is_mouse_over_timeline && ImGui::IsMouseClicked(0)) {
    pending_press_origin_x = timeline_area.Min.x;
  }

  if (is_dragging_) {
    HandleMouseDrag(timeline_area.Min.x);
    HandleMouseRelease();
    return true;
  }

  return pending_press_origin_x.has_value();
}

void Timeline::HandleMouseDown(Pixel timeline_origin_x) {
  // ImGui uses 0 to represent the left mouse button, as defined in the
  // ImGuiMouseButton enum. We check if the left mouse button was clicked.
  if (ImGui::IsMouseClicked(0) && !event_clicked_this_frame_) {
    is_dragging_ = true;
    cleared_multi_selection_on_press_ = false;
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
          time_range_resizing_state_ = {i, /*is_start_edge=*/true, range};
          return;
        } else if (std::abs(io.MousePos.x - x_end) <= kSelectionEdgeThreshold) {
          time_range_resizing_state_ = {i, /*is_start_edge=*/false, range};
          return;
        }
      }
    }

    if (mouse_mode_ == MouseMode::kSelect && !is_selecting_) {
      is_selecting_ = true;
      selection_end_pos_ = io.MousePos;
      // A click with Ctrl/Cmd toggles an event in the multi-selection.
      if (!IsMultiSelectModifierHeld()) {
        cleared_multi_selection_on_press_ = !selected_event_indices_.empty() ||
                                            !selected_counter_points_.empty();
        selected_event_indices_.clear();
        selected_counter_points_.clear();
      }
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
      // Within the click distance the press can still become a click on what
      // is under the edge, so the range stays as it is.
      if (!HasMovedBeyondClickDistance()) return;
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
      } else if (HasMovedBeyondClickDistance()) {
        // Only a drag draws a time range: a click whose pointer moved a little
        // must not leave a sliver.
        const double px_per_time = px_per_time_unit();
        Microseconds current_time =
            PixelToTime(io.MousePos.x - timeline_origin_x, px_per_time);
        current_selected_time_range_ =
            TimeRange(std::min(drag_start_time_, current_time),
                      std::max(drag_start_time_, current_time));
        ApplySnapping(*current_selected_time_range_);
      }
    } else if (mouse_mode_ == MouseMode::kZoom) {
      if (HasMovedBeyondClickDistance()) {
        Zoom(std::exp(io.MouseDelta.y * kMouseDragZoomSpeed));
      }
    } else {
      // Draw() already applied the horizontal part of the pan.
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

bool Timeline::HasMovedBeyondClickDistance() const {
  return ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] >
         kClickDistanceThresholdSquared;
}

bool Timeline::IsReleaseAClick() const {
  // Releasing a press that a close button, overlay pill, or label resizer took
  // is not a click on what is under the overlay.
  if (close_button_pressed_ || overlay_pill_pressed_ ||
      label_resizer_pressed_) {
    return false;
  }
  // Neither is the end of a drag, even when the pointer is back near where the
  // drag started.
  if (HasMovedBeyondClickDistance()) return false;
  return !selection_start_pos_.has_value() ||
         !IsBeyondClickDistance(ImGui::GetIO().MousePos, *selection_start_pos_);
}

void Timeline::HandleMouseRelease() {
  if (ImGui::IsMouseReleased(0)) {
    std::optional<std::pair<TimeRange, TimeRange>> resized_range;
    if (HasMovedBeyondClickDistance() &&
        time_range_resizing_state_.has_value() &&
        time_range_resizing_state_->range_index <
            selected_time_ranges_.size()) {
      const size_t idx = time_range_resizing_state_->range_index;
      if (selected_time_ranges_[idx] !=
          time_range_resizing_state_->original_range) {
        std::vector<TimeRange> previous = selected_time_ranges_;
        std::vector<StoredLabeledTimeRange> previous_labels =
            selected_time_range_labels_;
        const TimeRange original_range =
            time_range_resizing_state_->original_range;
        for (StoredLabeledTimeRange& entry : selected_time_range_labels_) {
          if (AreOverlayRangesClose(entry.range, original_range)) {
            entry.range = selected_time_ranges_[idx];
            break;
          }
        }
        previous[idx] = original_range;
        RecordTimeRangeUndoState(std::move(previous),
                                 std::move(previous_labels));
        resized_range =
            std::make_pair(original_range, selected_time_ranges_[idx]);
      }
    }
    is_dragging_ = false;
    is_selecting_ = false;
    // A callback can switch modes synchronously. It must not cancel this
    // completed gesture and emit the same selection a second time.
    const bool cleared_multi_selection =
        std::exchange(cleared_multi_selection_on_press_, false);
    time_range_resizing_state_.reset();
    // Observe the landed view immediately on drag end so its post-release dwell
    // starts even if no follow-up Draw() runs before the next navigation.
    if (observed_view_during_drag_) {
      UpdateViewHistory();
    }
    if (resized_range.has_value()) {
      EmitSelectedTimeRangesChanged(resized_range);
      SyncTimeRangeSelectionPanel(resized_range->second);
    }

    HandleSelectionOrTimeRangeAddition(cleared_multi_selection);
    if (redraw_callback_) redraw_callback_();  // Trigger redraw to show points

    selection_start_pos_.reset();
    selection_end_pos_.reset();
    current_selected_time_range_.reset();
  } else if (!ImGui::IsMouseDown(0)) {
    // Only called while is_dragging_, so a button that is up without a release
    // transition means the mouse state was cleared (e.g. on window blur):
    // cancel the in-flight interaction without committing it.
    CancelActiveMouseInteraction();
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::CancelActiveMouseInteraction() {
  // The release may already have selected an event or counter this frame.
  const bool emit_cleared_selection =
      cleared_multi_selection_on_press_ && !event_clicked_this_frame_;
  CancelTimeRangeResize();
  is_dragging_ = false;
  is_selecting_ = false;
  cleared_multi_selection_on_press_ = false;
  selection_start_pos_.reset();
  selection_end_pos_.reset();
  current_selected_time_range_.reset();
  if (observed_view_during_drag_) {
    UpdateViewHistory();
  }
  if (emit_cleared_selection) {
    CalculateAndEmitMetrics();
  }
}

bool Timeline::CancelTimeRangeResize() {
  if (!time_range_resizing_state_.has_value()) return false;
  bool reverted = false;
  const size_t idx = time_range_resizing_state_->range_index;
  if (idx < selected_time_ranges_.size() &&
      selected_time_ranges_[idx] !=
          time_range_resizing_state_->original_range) {
    selected_time_ranges_[idx] = time_range_resizing_state_->original_range;
    reverted = true;
  }
  time_range_resizing_state_.reset();
  is_dragging_ = false;
  selection_start_pos_.reset();
  return reverted;
}

bool Timeline::HandleSelectionOrTimeRangeAddition(
    bool cleared_multi_selection) {
  if (mouse_mode_ == MouseMode::kSelect && selection_start_pos_ &&
      selection_end_pos_) {
    if (IsBeyondClickDistance(*selection_end_pos_, *selection_start_pos_)) {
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
    } else if (!event_clicked_this_frame_ &&
               (IsReleaseAClick() || cleared_multi_selection)) {
      // Simple click in Select mode (or a drag back within click distance that
      // already cleared a prior multi-selection on press) clears UI metrics.
      // A press with Ctrl/Cmd did not clear the multi-selection yet if it is
      // released outside of the tracks.
      selected_event_indices_.clear();
      selected_counter_points_.clear();
      CalculateAndEmitMetrics();
    }
  } else if (current_selected_time_range_ &&
             current_selected_time_range_->duration() > 0) {
    const TimeRange added_range = *current_selected_time_range_;
    AppendSelectedTimeRange(added_range);
    EmitEventsSelectedForTimeRange(added_range);
    return true;
  }
  return false;
}

void Timeline::RecordTimeRangeUndoState() {
  if (!canvas_undo_redo_enabled_) return;
  RecordTimeRangeUndoState(selected_time_ranges_, selected_time_range_labels_);
}

void Timeline::RecordTimeRangeUndoState(
    std::vector<TimeRange> previous_ranges,
    std::vector<StoredLabeledTimeRange> previous_labels) {
  if (!canvas_undo_redo_enabled_) return;
  if (time_range_undo_stack_.size() == kMaxTimeRangeUndoSteps) {
    time_range_undo_stack_.pop_front();
  }
  time_range_undo_stack_.push_back(
      {std::move(previous_ranges), std::move(previous_labels)});
  time_range_redo_stack_.clear();
}

namespace {

std::optional<std::pair<TimeRange, TimeRange>> FindSingleModifiedTimeRange(
    absl::Span<const TimeRange> previous, absl::Span<const TimeRange> current) {
  if (previous.size() != current.size()) return std::nullopt;
  size_t diff_count = 0;
  size_t diff_idx = 0;
  for (size_t i = 0; i < previous.size(); ++i) {
    if (previous[i] != current[i]) {
      ++diff_count;
      diff_idx = i;
    }
  }
  if (diff_count != 1) return std::nullopt;
  return std::make_pair(previous[diff_idx], current[diff_idx]);
}

std::optional<TimeRange> FindTimeRangePanelTarget(
    absl::Span<const TimeRange> previous, absl::Span<const TimeRange> current,
    const std::optional<std::pair<TimeRange, TimeRange>>& resized_range) {
  if (resized_range.has_value()) {
    return resized_range->second;
  }
  if (current.size() > previous.size()) {
    absl::flat_hash_set<std::pair<Microseconds, Microseconds>> previous_ranges;
    previous_ranges.reserve(previous.size());
    for (const TimeRange& range : previous) {
      previous_ranges.emplace(range.start(), range.end());
    }
    auto it = std::find_if(current.rbegin(), current.rend(),
                           [&](const TimeRange& range) {
                             return !previous_ranges.contains(
                                 std::make_pair(range.start(), range.end()));
                           });
    return it != current.rend() ? *it : current.back();
  }
  return std::nullopt;
}

}  // namespace

bool Timeline::StepTimeRangeHistory(std::deque<TimeRangeUndoState>& from_stack,
                                    std::deque<TimeRangeUndoState>& to_stack) {
  if (from_stack.empty()) return false;
  // `RecordTimeRangeUndoState()` caps `undo` at `kMaxTimeRangeUndoSteps` and
  // clears `redo`, so `undo.size() + redo.size() <= kMaxTimeRangeUndoSteps`
  // holds across every undo/redo swap.
  to_stack.push_back({std::move(selected_time_ranges_),
                      std::move(selected_time_range_labels_)});
  TimeRangeUndoState restored = std::move(from_stack.back());
  from_stack.pop_back();
  selected_time_ranges_ = std::move(restored.ranges);
  const std::vector<TimeRange>& previous = to_stack.back().ranges;
  const auto resized_range =
      FindSingleModifiedTimeRange(previous, selected_time_ranges_);
  const std::optional<TimeRange> panel_target =
      FindTimeRangePanelTarget(previous, selected_time_ranges_, resized_range);
  ReconcileTimeRangeLabels(to_stack.back(), std::move(restored.labels),
                           resized_range);
  // Finish restoring the labels before cancellation can notify listeners.
  if (current_selected_time_range_.has_value() ||
      (is_selecting_ && mouse_mode_ != MouseMode::kSelect)) {
    CancelActiveMouseInteraction();
  }
  EmitSelectedTimeRangesChanged(resized_range);
  SyncTimeRangeSelectionPanel(panel_target);
  if (redraw_callback_) redraw_callback_();
  return true;
}

void Timeline::ReconcileTimeRangeLabels(
    const TimeRangeUndoState& previous,
    std::vector<StoredLabeledTimeRange> restored_labels,
    const std::optional<std::pair<TimeRange, TimeRange>>& resized_range) {
  const auto contains = [](absl::Span<const TimeRange> ranges,
                           const TimeRange& target) {
    return absl::c_any_of(ranges, [&](const TimeRange& range) {
      return AreOverlayRangesClose(range, target);
    });
  };
  const bool resize_source_survives =
      resized_range.has_value() &&
      !AreOverlayRangesClose(resized_range->first, resized_range->second) &&
      contains(selected_time_ranges_, resized_range->first);
  selected_time_range_labels_.clear();
  selected_time_range_labels_.reserve(previous.labels.size() +
                                      restored_labels.size());
  for (const StoredLabeledTimeRange& entry : previous.labels) {
    if (resized_range.has_value() &&
        AreOverlayRangesClose(entry.range, resized_range->first)) {
      if (!resize_source_survives) {
        selected_time_range_labels_.push_back(entry);
        selected_time_range_labels_.back().range = resized_range->second;
      }
    } else if (contains(selected_time_ranges_, entry.range)) {
      selected_time_range_labels_.push_back(entry);
    }
  }
  for (StoredLabeledTimeRange& entry : restored_labels) {
    if (!contains(selected_time_ranges_, entry.range) ||
        FindLabeledTimeRange(entry.range) != nullptr) {
      continue;
    }
    const bool is_colliding_endpoint =
        resize_source_survives && resized_range.has_value() &&
        (AreOverlayRangesClose(resized_range->first, entry.range) ||
         AreOverlayRangesClose(resized_range->second, entry.range));
    const bool existed_before =
        contains(previous.ranges, entry.range) ||
        (resized_range.has_value() &&
         AreOverlayRangesClose(resized_range->second, entry.range));
    if (is_colliding_endpoint || !existed_before) {
      selected_time_range_labels_.push_back(std::move(entry));
    }
  }
}

void Timeline::FocusTimeRange(const TimeRange& range) {
  if (!std::isfinite(range.start()) || !std::isfinite(range.end())) return;
  if (data_time_range_.duration() <= 0.0) return;
  const Microseconds start = std::min(range.start(), range.end());
  const Microseconds end = std::max(range.start(), range.end());
  const Microseconds duration = end - start;
  TimeRange target;
  if (duration > 0.0) {
    const Microseconds pad = duration * 0.15;
    target = TimeRange(start - pad, end + pad);
  } else {
    const Microseconds current_dur = visible_range_.target().duration();
    const Microseconds half = current_dur > 0.0 ? current_dur * 0.5 : 500.0;
    const Microseconds center =
        std::clamp(start, data_time_range_.start(), data_time_range_.end());
    target = TimeRange(center - half, center + half);
  }
  ConstrainTimeRange(target);
  SetVisibleRange(target, /*animate=*/true);
  EmitViewportChanged(target);
}

namespace {

bool MatchesOverlayRange(const TimeRange& a, const TimeRange& b,
                         Microseconds tolerance) {
  return std::abs(a.start() - b.start()) <= tolerance &&
         std::abs(a.end() - b.end()) <= tolerance;
}

bool HasCommittedRangeMatching(
    absl::Span<const TimeRange> ranges, const TimeRange& target,
    Microseconds tolerance,
    std::optional<std::pair<size_t, TimeRange>> active_resize) {
  for (size_t i = 0; i < ranges.size(); ++i) {
    const TimeRange candidate =
        (active_resize.has_value() && active_resize->first == i)
            ? active_resize->second
            : ranges[i];
    if (MatchesOverlayRange(candidate, target, tolerance)) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::string Timeline::NormalizeOverlayLabelPrefix(absl::string_view label) {
  // Collapse whitespace/newlines, trim ends, and stop scanning once one
  // non-whitespace code point appears past `kMaxOverlayCanvasLabelChars`.
  std::string cleaned;
  cleaned.reserve(
      std::min<size_t>(label.size(), kMaxOverlayCanvasLabelChars * 4 + 3));
  bool prev_space = true;
  bool truncated = false;
  size_t code_points = 0;
  size_t i = 0;
  while (i < label.size()) {
    const char ch = label[i];
    if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
      if (!prev_space && code_points < kMaxOverlayCanvasLabelChars) {
        cleaned.push_back(' ');
        ++code_points;
        prev_space = true;
      }
      ++i;
      continue;
    }
    if (code_points >= kMaxOverlayCanvasLabelChars) {
      truncated = true;
      break;
    }
    const size_t start = i;
    ++i;
    while (i < label.size() &&
           (static_cast<unsigned char>(label[i]) & 0xC0) == 0x80) {
      ++i;
    }
    cleaned.append(label.data() + start, i - start);
    ++code_points;
    prev_space = false;
  }
  while (!cleaned.empty() && cleaned.back() == ' ') {
    cleaned.pop_back();
  }
  if (truncated && !cleaned.empty()) {
    cleaned.append(kEllipsis.data(), kEllipsis.size());
  }
  return cleaned;
}

std::string Timeline::FitOverlayPillText(absl::string_view display_label,
                                         absl::string_view time_text,
                                         Pixel max_text_width) const {
  if (display_label.empty() || max_text_width <= 0.0f ||
      GetTextSize(time_text).x > max_text_width) {
    return std::string(time_text);
  }
  std::string candidate;
  candidate.reserve(display_label.size() + kEllipsis.size() +
                    kOverlayPillSeparator.size() + time_text.size());
  candidate.assign(display_label.data(), display_label.size());
  candidate.append(kOverlayPillSeparator.data(), kOverlayPillSeparator.size());
  candidate.append(time_text.data(), time_text.size());
  if (GetTextSize(candidate).x <= max_text_width) {
    return candidate;
  }
  // If even "... · <time>" cannot fit, no truncated prefix can fit either.
  candidate.assign(kEllipsis.data(), kEllipsis.size());
  candidate.append(kOverlayPillSeparator.data(), kOverlayPillSeparator.size());
  candidate.append(time_text.data(), time_text.size());
  if (GetTextSize(candidate).x > max_text_width) {
    return std::string(time_text);
  }
  // Shrink the label prefix by UTF-8 code points until it fits alongside
  // `time_text`, falling back to `time_text` alone before hiding the pill.
  absl::string_view base = display_label;
  if (absl::EndsWith(base, kEllipsis)) {
    base.remove_suffix(kEllipsis.size());
  }
  size_t len = base.size();
  while (len > 0) {
    --len;
    while (len > 0 &&
           (static_cast<unsigned char>(base[len]) & 0xC0) == 0x80) {
      --len;
    }
    absl::string_view prefix = base.substr(0, len);
    while (!prefix.empty() && prefix.back() == ' ') {
      prefix.remove_suffix(1);
    }
    if (prefix.empty()) break;
    candidate.assign(prefix.data(), prefix.size());
    candidate.append(kEllipsis.data(), kEllipsis.size());
    candidate.append(kOverlayPillSeparator.data(),
                     kOverlayPillSeparator.size());
    candidate.append(time_text.data(), time_text.size());
    if (GetTextSize(candidate).x <= max_text_width) {
      return candidate;
    }
  }
  return std::string(time_text);
}

Pixel Timeline::ResolveOverlayPillY(Pixel base_y, Pixel pill_left, Pixel pill_w,
                                    Pixel pill_h) {
  constexpr int kMaxPillRows = 4;
  constexpr Pixel kRowGap = 2.0f;
  Pixel y = base_y;
  for (int row = 0; row < kMaxPillRows - 1; ++row) {
    const bool collides = absl::c_any_of(
        occupied_overlay_pill_rects_, [&](const ImRect& existing) {
          return pill_left < existing.Max.x &&
                 pill_left + pill_w > existing.Min.x &&
                 y < existing.Max.y && y + pill_h > existing.Min.y;
        });
    if (!collides) break;
    y += pill_h + kRowGap;
  }
  occupied_overlay_pill_rects_.emplace_back(
      ImVec2(pill_left, y), ImVec2(pill_left + pill_w, y + pill_h));
  return y;
}

Timeline::OverlayPillLayout Timeline::ComputeOverlayPillLayout(
    Pixel pill_left, Pixel pill_y, const ImVec2& text_size,
    bool has_close_button) const {
  const ImVec2 pill_size = ComputeOverlayPillSize(text_size, has_close_button);
  const Pixel pill_w = pill_size.x;
  const Pixel pill_h = pill_size.y;
  const ImRect pill_rect(ImVec2(pill_left, pill_y),
                         ImVec2(pill_left + pill_w, pill_y + pill_h));
  const ImVec2 text_pos(pill_left + kOverlayPillPaddingX,
                        pill_y + (pill_h - text_size.y) * 0.5f);
  const ImVec2 close_button_pos(
      text_pos.x + text_size.x + kCloseButtonPadding,
      pill_y + (pill_h - kCloseButtonSize) * 0.5f);
  return {pill_rect, text_pos, close_button_pos};
}

void Timeline::DrawOverlayPillBox(ImDrawList* draw_list,
                                  const OverlayPillLayout& layout,
                                  absl::string_view text, ImU32 fill_color,
                                  ImU32 text_color,
                                  std::optional<ImU32> border_color) const {
  draw_list->AddRectFilled(layout.pill_rect.Min, layout.pill_rect.Max,
                           fill_color, kOverlayPillRounding);
  if (border_color.has_value()) {
    draw_list->AddRect(layout.pill_rect.Min, layout.pill_rect.Max,
                       *border_color, kOverlayPillRounding);
  }
  draw_list->AddText(layout.text_pos, text_color, text.data(),
                     text.data() + text.size());
}

bool Timeline::AreOverlayRangesClose(const TimeRange& a, const TimeRange& b) {
  return MatchesOverlayRange(a, b, kOverlayMatchTolerance);
}

bool Timeline::AreOverlayTimesClose(Microseconds a, Microseconds b) {
  return std::abs(a - b) <= kOverlayMatchTolerance;
}

const Timeline::StoredLabeledTimeRange* Timeline::FindLabeledTimeRange(
    const TimeRange& range) const {
  for (const StoredLabeledTimeRange& entry : selected_time_range_labels_) {
    if (AreOverlayRangesClose(entry.range, range)) {
      return &entry;
    }
  }
  return nullptr;
}

const Timeline::StoredLabeledBookmark* Timeline::FindLabeledBookmark(
    Microseconds time) const {
  for (const StoredLabeledBookmark& entry : bookmark_labels_) {
    if (AreOverlayTimesClose(entry.time, time)) {
      return &entry;
    }
  }
  return nullptr;
}

void Timeline::SetSelectedTimeRangeLabels(
    std::vector<LabeledTimeRange> labels) {
  selected_time_range_labels_.clear();
  selected_time_range_labels_.reserve(labels.size());
  for (LabeledTimeRange& entry : labels) {
    if (entry.label.empty() || !std::isfinite(entry.range.start()) ||
        !std::isfinite(entry.range.end())) {
      continue;
    }
    const TimeRange normalized(
        std::min(entry.range.start(), entry.range.end()),
        std::max(entry.range.start(), entry.range.end()));
    if (normalized.duration() <= 0.0) continue;
    std::string display_label = NormalizeOverlayLabelPrefix(entry.label);
    if (display_label.empty()) continue;
    selected_time_range_labels_.push_back(
        {normalized, std::move(entry.label), std::move(display_label)});
  }
  if (redraw_callback_) redraw_callback_();
}

absl::string_view Timeline::GetSelectedTimeRangeLabel(
    const TimeRange& range) const {
  const StoredLabeledTimeRange* entry = FindLabeledTimeRange(range);
  return entry ? absl::string_view(entry->label) : absl::string_view();
}

absl::string_view Timeline::GetSelectedTimeRangeDisplayLabel(
    const TimeRange& range) const {
  const StoredLabeledTimeRange* entry = FindLabeledTimeRange(range);
  return entry ? absl::string_view(entry->display_label) : absl::string_view();
}

void Timeline::SetBookmarkLabels(std::vector<LabeledBookmark> labels) {
  bookmark_labels_.clear();
  bookmark_labels_.reserve(labels.size());
  for (LabeledBookmark& entry : labels) {
    if (entry.label.empty() || !std::isfinite(entry.time)) continue;
    std::string display_label = NormalizeOverlayLabelPrefix(entry.label);
    if (display_label.empty()) continue;
    bookmark_labels_.push_back(
        {entry.time, std::move(entry.label), std::move(display_label)});
  }
  if (redraw_callback_) redraw_callback_();
}

absl::string_view Timeline::GetBookmarkLabel(Microseconds time) const {
  const StoredLabeledBookmark* entry = FindLabeledBookmark(time);
  return entry ? absl::string_view(entry->label) : absl::string_view();
}

absl::string_view Timeline::GetBookmarkDisplayLabel(Microseconds time) const {
  const StoredLabeledBookmark* entry = FindLabeledBookmark(time);
  return entry ? absl::string_view(entry->display_label) : absl::string_view();
}

void Timeline::PruneSelectedTimeRangeLabelsFor(const TimeRange& removed_range) {
  const bool still_present =
      absl::c_any_of(selected_time_ranges_, [&](const TimeRange& r) {
        return AreOverlayRangesClose(r, removed_range);
      });
  if (still_present) return;
  selected_time_range_labels_.erase(
      std::remove_if(selected_time_range_labels_.begin(),
                     selected_time_range_labels_.end(),
                     [&](const StoredLabeledTimeRange& e) {
                       return AreOverlayRangesClose(e.range, removed_range);
                     }),
      selected_time_range_labels_.end());
}

void Timeline::PruneBookmarkLabelsFor(Microseconds removed_time) {
  const bool still_present = absl::c_any_of(bookmarks_, [&](Microseconds b) {
    return AreOverlayTimesClose(b, removed_time);
  });
  if (still_present) return;
  bookmark_labels_.erase(
      std::remove_if(bookmark_labels_.begin(), bookmark_labels_.end(),
                     [&](const StoredLabeledBookmark& e) {
                       return AreOverlayTimesClose(e.time, removed_time);
                     }),
      bookmark_labels_.end());
}

void Timeline::SetSelectedTimeRangesSilent(std::vector<TimeRange> ranges) {
  if (time_range_resizing_state_.has_value() ||
      current_selected_time_range_.has_value() ||
      (is_selecting_ && mouse_mode_ != MouseMode::kSelect)) {
    CancelActiveMouseInteraction();
  }
  std::vector<TimeRange> previous = std::move(selected_time_ranges_);
  selected_time_ranges_.clear();
  selected_time_ranges_.reserve(ranges.size());
  for (const TimeRange& r : ranges) {
    if (!std::isfinite(r.start()) || !std::isfinite(r.end())) continue;
    const TimeRange normalized(std::min(r.start(), r.end()),
                               std::max(r.start(), r.end()));
    if (normalized.duration() > 0.0) {
      selected_time_ranges_.push_back(normalized);
    }
  }
  selected_time_range_labels_.erase(
      std::remove_if(
          selected_time_range_labels_.begin(),
          selected_time_range_labels_.end(),
          [&](const StoredLabeledTimeRange& entry) {
            return !absl::c_any_of(selected_time_ranges_,
                                   [&](const TimeRange& r) {
                                     return AreOverlayRangesClose(r,
                                                                  entry.range);
                                   });
          }),
      selected_time_range_labels_.end());
  time_range_undo_stack_.clear();
  time_range_redo_stack_.clear();
  if (selected_time_ranges_ != previous) {
    const auto resized_range =
        FindSingleModifiedTimeRange(previous, selected_time_ranges_);
    SyncTimeRangeSelectionPanel(FindTimeRangePanelTarget(
        previous, selected_time_ranges_, resized_range));
  }
  if (redraw_callback_) redraw_callback_();
}
bool Timeline::RestoreSelectedTimeRange(const TimeRange& range) {
  if (!std::isfinite(range.start()) || !std::isfinite(range.end())) {
    return false;
  }
  const TimeRange normalized(std::min(range.start(), range.end()),
                             std::max(range.start(), range.end()));
  if (normalized.duration() <= 0.0) return false;
  const auto active_resize =
      time_range_resizing_state_.has_value()
          ? std::make_optional(
                std::make_pair(time_range_resizing_state_->range_index,
                               time_range_resizing_state_->original_range))
          : std::nullopt;
  if (HasCommittedRangeMatching(selected_time_ranges_, normalized,
                                kOverlayMatchTolerance, active_resize)) {
    return false;
  }
  CancelTimeRangeResize();
  selected_time_ranges_.push_back(normalized);
  time_range_undo_stack_.clear();
  time_range_redo_stack_.clear();
  if (redraw_callback_) redraw_callback_();
  return true;
}

bool Timeline::RemoveSelectedTimeRangeByBounds(const TimeRange& range) {
  if (!std::isfinite(range.start()) || !std::isfinite(range.end())) {
    return false;
  }
  const TimeRange normalized(std::min(range.start(), range.end()),
                             std::max(range.start(), range.end()));
  const auto active_resize =
      time_range_resizing_state_.has_value()
          ? std::make_optional(
                std::make_pair(time_range_resizing_state_->range_index,
                               time_range_resizing_state_->original_range))
          : std::nullopt;
  if (!HasCommittedRangeMatching(selected_time_ranges_, normalized,
                                 kOverlayMatchTolerance, active_resize)) {
    return false;
  }
  CancelTimeRangeResize();
  const auto new_end = std::remove_if(
      selected_time_ranges_.begin(), selected_time_ranges_.end(),
      [&](const TimeRange& r) {
        return MatchesOverlayRange(r, normalized, kOverlayMatchTolerance);
      });
  if (new_end == selected_time_ranges_.end()) return false;
  selected_time_ranges_.erase(new_end, selected_time_ranges_.end());
  time_range_undo_stack_.clear();
  time_range_redo_stack_.clear();
  PruneSelectedTimeRangeLabelsFor(range);
  SyncTimeRangeSelectionPanel();
  if (redraw_callback_) redraw_callback_();
  return true;
}

bool Timeline::CancelActiveTimeRangeResize() {
  if (!CancelTimeRangeResize()) return false;
  if (redraw_callback_) redraw_callback_();
  return true;
}

bool Timeline::UndoSelectedTimeRangeEdit() {
  if (CancelActiveTimeRangeResize()) return true;
  return StepTimeRangeHistory(time_range_undo_stack_, time_range_redo_stack_);
}

bool Timeline::RedoSelectedTimeRangeEdit() {
  if (time_range_redo_stack_.empty()) return false;
  if (time_range_resizing_state_.has_value()) {
    CancelActiveMouseInteraction();
  }
  return StepTimeRangeHistory(time_range_redo_stack_, time_range_undo_stack_);
}

void Timeline::AppendSelectedTimeRange(const TimeRange& range) {
  CancelTimeRangeResize();
  RecordTimeRangeUndoState();
  selected_time_ranges_.push_back(range);
  EmitSelectedTimeRangesChanged();
}

bool Timeline::RemoveSelectedTimeRange(const TimeRange& range) {
  CancelTimeRangeResize();
  auto it = absl::c_find(selected_time_ranges_, range);
  if (it == selected_time_ranges_.end()) return false;
  RecordTimeRangeUndoState();
  selected_time_ranges_.erase(it);
  PruneSelectedTimeRangeLabelsFor(range);
  EmitSelectedTimeRangesChanged();
  SyncTimeRangeSelectionPanel();
  return true;
}

void Timeline::ToggleSelectedTimeRange(const TimeRange& range) {
  if (!RemoveSelectedTimeRange(range)) {
    AppendSelectedTimeRange(range);
  }
}

void Timeline::ClearSelectedTimeRanges() {
  CancelTimeRangeResize();
  if (selected_time_ranges_.empty()) return;
  RecordTimeRangeUndoState();
  selected_time_ranges_.clear();
  selected_time_range_labels_.clear();
  EmitSelectedTimeRangesChanged();
  SyncTimeRangeSelectionPanel();
}

void Timeline::EmitEventsSelectedForTimeRange(const TimeRange& range) {
  if (event_tooltip_enabled_ || !event_callback_) return;
  const Microseconds start_us = range.start();
  const Microseconds dur_us = range.duration();
  const std::string json = absl::StrFormat(
      R"({"selectionStartUs":%.1f,"selectionExtentUs":%.1f})", start_us,
      dur_us);
  EventData event_data;
  event_data.try_emplace(kEventsSelectedData, json);
  event_data.try_emplace(kEventsSelectedStartUs, start_us);
  event_data.try_emplace(kEventsSelectedExtentUs, dur_us);
  PopulateMultiSelectionScheduleDetails(start_us, dur_us, event_data);
  SetSelectionPanelState(SelectionPanelKind::kTimeRange, range);
  event_callback_(kEventsSelected, event_data);
}

void Timeline::SyncTimeRangeSelectionPanel(
    std::optional<TimeRange> target_range) {
  if (event_tooltip_enabled_ || !event_callback_ ||
      selection_panel_kind_ == SelectionPanelKind::kNonTimeRange ||
      !selected_event_indices_.empty() || !selected_counter_points_.empty()) {
    return;
  }
  if (target_range.has_value()) {
    EmitEventsSelectedForTimeRange(*target_range);
    return;
  }
  if (selection_panel_kind_ != SelectionPanelKind::kTimeRange) return;
  if (emitted_time_range_selection_.has_value() &&
      absl::c_find(selected_time_ranges_, *emitted_time_range_selection_) !=
          selected_time_ranges_.end()) {
    return;
  }
  if (!selected_time_ranges_.empty()) {
    EmitEventsSelectedForTimeRange(selected_time_ranges_.back());
    return;
  }
  SetSelectionPanelState(SelectionPanelKind::kNone);
  event_callback_(kEventsSelected, EventData());
}

void Timeline::EmitSelectedTimeRangesChanged(
    std::optional<std::pair<TimeRange, TimeRange>> resized_range) const {
  if (!event_callback_) return;
  std::vector<EventData> ranges;
  ranges.reserve(selected_time_ranges_.size());
  for (const TimeRange& r : selected_time_ranges_) {
    EventData item;
    item.try_emplace(std::string(kSelectedTimeRangeStart), r.start());
    item.try_emplace(std::string(kSelectedTimeRangeEnd), r.end());
    ranges.push_back(std::move(item));
  }
  EventData payload;
  payload.try_emplace(std::string(kSelectedTimeRangesList), std::move(ranges));
  if (resized_range.has_value()) {
    EventData resized;
    resized.try_emplace(std::string(kSelectedTimeRangeResizedFromStart),
                        resized_range->first.start());
    resized.try_emplace(std::string(kSelectedTimeRangeResizedFromEnd),
                        resized_range->first.end());
    resized.try_emplace(std::string(kSelectedTimeRangeResizedToStart),
                        resized_range->second.start());
    resized.try_emplace(std::string(kSelectedTimeRangeResizedToEnd),
                        resized_range->second.end());
    payload.try_emplace(std::string(kSelectedTimeRangeResized),
                        std::move(resized));
  }
  event_callback_(kSelectedTimeRangesChanged, payload);
}

void Timeline::EmitBookmarksChanged() const {
  if (!event_callback_) return;
  std::vector<EventData> items;
  items.reserve(bookmarks_.size());
  for (const Microseconds b : bookmarks_) {
    EventData item;
    item.try_emplace(std::string(kBookmarkTime), b);
    items.push_back(std::move(item));
  }
  EventData payload;
  payload.try_emplace(std::string(kBookmarksList), std::move(items));
  event_callback_(kBookmarksChanged, payload);
}

ImRect Timeline::GetTimelineArea() const {
  const ImVec2 window_pos = ImGui::GetWindowPos();
  const ImVec2 content_min = ImGui::GetWindowContentRegionMin();
  const Pixel start_x = window_pos.x + content_min.x + label_width_;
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
  RecordFetchRequestRange(ComputeFetchRange(visible_range));
  ClearRefetchTrackingState();
  MaybeResolvePendingCounterReveal();
}

void Timeline::SetLoadedRequestRangeMillis(double start_ms, double end_ms) {
  SetLoadedRequestRange({MillisToMicros(start_ms), MillisToMicros(end_ms)});
}

void Timeline::SetLoadedRequestRange(const TimeRange& request) {
  // The request is not shifted into the trace, as ConstrainTimeRange() does
  // for a visible range: the data of the part of the request that is outside
  // the trace is not that of another part of the trace.
  const TimeRange loaded = request.Intersect(data_time_range_);
  // Also true for a duration that is not a number, which is that of a request
  // whose bounds are the same infinity.
  if (!(loaded.duration() > 0)) return;
  RecordFetchRequestRange(loaded);
  loaded_request_visible_range_ = visible_range_target();
  if (is_full_overview_data_) {
    SaveOverviewRequestRange();
  }
  ClearRefetchTrackingState();
  MaybeResolvePendingCounterReveal();
}

void Timeline::SaveOverviewRequestRange() {
  // A whole-trace overview follows the trace bounds even if they grow later.
  // Only a partial request limits which fetches the overview can replace.
  if (last_fetch_request_range_is_from_request_ &&
      !last_fetch_request_range_.Contains(data_time_range_)) {
    overview_request_range_ = last_fetch_request_range_;
  } else {
    overview_request_range_.reset();
  }
}

void Timeline::RecordOverviewRequestRange() {
  if (!overview_request_range_.has_value()) {
    InitializeLastFetchRequestRange(data_time_range_);
    return;
  }
  RecordFetchRequestRange(*overview_request_range_);
  ClearRefetchTrackingState();
  MaybeResolvePendingCounterReveal();
}

std::optional<size_t> Timeline::VisitDeferredProcessSubtree(
    size_t process_index, absl::FunctionRef<bool(size_t)> visit_group) const {
  const auto& groups = timeline_data_.groups;
  const Group& process = groups[process_index];
  const bool section_expanded =
      hidden_track_names_.contains(process.name)
          ? header_hidden_expanded_
          : header_pinned_expanded_ &&
                pinned_track_names_.contains(process.name);
  const bool show_children = section_expanded && process.expanded;
  size_t i = process_index + 1;
  while (i < groups.size() && groups[i].nesting_level > kProcessNestingLevel) {
    const Group& group = groups[i];
    if (show_children && !visit_group(i)) {
      return std::nullopt;
    }
    ++i;
    // The visitor already includes the leaf tracks of a collapsed preview.
    if (group.has_children && !group.expanded) {
      while (i < groups.size() &&
             groups[i].nesting_level > group.nesting_level) {
        ++i;
      }
    }
  }
  return i;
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
  const Pixel pinned_sticky_offset =
      ComputeStickyOffset(last_scroll_y_, last_tracks_window_height_);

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

  for (size_t next = 0; next < timeline_data_.groups.size();) {
    const size_t i = next++;
    const Group& g = timeline_data_.groups[i];
    if (pending_track_moves_ && g.nesting_level == kProcessNestingLevel &&
        pending_track_moves_->processes.contains(g.name)) {
      // Fetch deferred rows before their final viewport positions are known.
      const std::optional<size_t> end =
          VisitDeferredProcessSubtree(i, visit_group_tracks);
      if (!end.has_value()) {
        return;
      }
      next = *end;
      continue;
    }
    if (i < group_visible_.size() && !group_visible_[i]) {
      continue;
    }
    // Sticky pinned tracks stay in view wherever the user scrolls.
    const Pixel sticky_offset =
        IsGroupPinned(static_cast<int>(i)) ? pinned_sticky_offset : 0.0f;
    const Pixel top = GetGroupTop(&g) + sticky_offset;
    const Pixel bottom = GetGroupBottom(&g) + sticky_offset;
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

bool Timeline::ShouldRestoreSavedFullOverviewFor(const TimeRange& fetch) const {
  // A time-filtered first load can become the overview. Restoring it outside
  // its range would cancel a wider request or discard its result, causing the
  // next frame to request the same data again.
  return CanRestoreSavedFullOverview() &&
         fetch.duration() >= 0.9 * data_time_range_.duration() &&
         (!overview_request_range_.has_value() ||
          overview_request_range_->Contains(fetch));
}

bool Timeline::ShouldRestoreSavedFullOverviewForTarget() const {
  return ShouldRestoreSavedFullOverviewFor(
      ComputeFetchRange(visible_range_target()));
}

void Timeline::MaybeRequestData() {
  const TimeRange current_visible = visible_range_target();
  const TimeRange fetch = ComputeFetchRange(current_visible);

  if (ShouldRestoreSavedFullOverviewFor(fetch)) {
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

  // Until the first pan or zoom, don't widen a time filter just to fill the
  // viewport buffer. A compacted load can still trigger an immediate request
  // for full resolution if the fetch window (normally 3x the visible range)
  // covers at most 85% of the trace. Missing tracks can also trigger a fetch.
  if (loaded_request_visible_range_.has_value() &&
      current_visible != *loaded_request_visible_range_) {
    loaded_request_visible_range_.reset();
  }
  const bool is_visible_range_of_loaded_request =
      loaded_request_visible_range_.has_value();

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
  //
  // Only the buffer coverage check is deferred for the initial viewport.
  if (!zoomed_in_too_much && !needs_full_resolution_window &&
      !has_unloaded_visible_tracks &&
      (is_visible_range_of_loaded_request ||
       last_fetch_request_range_.Contains(preserve))) {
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
  RecordFetchRequestRange(fetch);
  is_incremental_loading_ = true;
  is_refetch_in_flight_ = true;

  event_callback_(kFetchData, event_data);
}

void Timeline::SetSearchQuery(absl::string_view query) {
  if (search_query_ == query) {
    if (redraw_callback_) redraw_callback_();
    return;
  }
  search_query_ = std::string(query);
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
    if (skip_prefix_matches && absl::StartsWith(name, search_query_)) {
      return;
    }
    if (!MatchesSearchQuery(timeline_data_, idx, search_query_, name)) {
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

  if (search_query_.empty()) {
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

  // Merge local loaded events that backend case-sensitive prefix search does
  // not return (case-mismatched prefixes, substrings, or event arguments).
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
    pending_counter_reveal_.reset();
    ZoomEvent(result.loaded_index);
  } else {
    pending_counter_reveal_.reset();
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

std::optional<ImRect> Timeline::VisibleSelectionRect(
    int group_index, const ImRect& selection_rect) const {
  if (sticky_offset_ <= 0.0f) return selection_rect;
  const Pixel band_bottom = StickyBandBottom();
  ImRect visible_rect = selection_rect;
  if (IsGroupPinned(group_index)) {
    if (selection_rect.Min.y >= band_bottom) return std::nullopt;
    visible_rect.Max.y = std::min(visible_rect.Max.y, band_bottom);
  } else {
    if (selection_rect.Max.y <= band_bottom) return std::nullopt;
    // Exclude the edge itself, which fully covered rows can touch.
    visible_rect.Min.y = std::max(
        visible_rect.Min.y,
        std::nextafter(band_bottom, std::numeric_limits<Pixel>::max()));
  }
  return visible_rect;
}

void Timeline::FindSelectedEvents(const ImRect& full_selection_rect) {
  ResetForMultiSelection();

  const ImRect timeline_area = GetTimelineArea();
  const Pixel screen_x_offset = timeline_area.Min.x;
  const double px_per_time = px_per_time_unit();

  for (size_t group_index = 0; group_index < timeline_data_.groups.size();
       ++group_index) {
    const auto& group = timeline_data_.groups[group_index];
    // A collapsed group shows a preview instead of its events. A group that
    // cannot be collapsed shows its events whatever its state is.
    if (!group.expanded && IsGroupExpandable(group_index, timeline_data_)) {
      continue;
    }
    // The levels of a hidden group are placed on the row that hides them.
    if (group_index < group_visible_.size() && !group_visible_[group_index]) {
      continue;
    }
    const std::optional<ImRect> visible_selection_rect =
        VisibleSelectionRect(group_index, full_selection_rect);
    if (!visible_selection_rect.has_value()) continue;
    const ImRect& selection_rect = *visible_selection_rect;

    if (group.type == Group::Type::kFlame) {
      const int start_level = std::max(0, group.start_level);
      const int end_level =
          std::min(GetNextGroupStartLevel(timeline_data_, group_index),
                   timeline_data_.total_levels());

      for (int level = start_level; level < end_level; ++level) {
        const Pixel y_top = LevelScreenY(level, tracks_start_screen_pos_.y) -
                            kEventHeight * 0.5f;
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
        EnsureLevelMipPyramid(level);
        const size_t first = FindFirstVisibleEventIndex(
            level, events, selection_start_time, /*include_equal=*/false);
        ForEachEventOverlapping(
            events, first,
            TimeRange(selection_start_time, selection_end_time),
            /*include_touching_end=*/false,
            [&](int event_index, Microseconds start, Microseconds end) {
              const Pixel left =
                  TimeToScreenX(start, screen_x_offset, px_per_time);
              Pixel right = TimeToScreenX(end, screen_x_offset, px_per_time);
              right = std::max(right, left + kEventMinimumDrawWidth);
              if (right < selection_rect.Min.x || left > selection_rect.Max.x) {
                return;
              }
              selected_event_indices_.insert(event_index);
            });
      }
    } else if (group.type == Group::Type::kCounter) {
      Pixel y_top = tracks_start_screen_pos_.y + group_offsets_[group_index] +
                    GroupStickyOffset(group_index);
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

namespace {

constexpr uint32_t kNoSelectionDetails = std::numeric_limits<uint32_t>::max();

// Totals of the selected events that share a name. Kept small, because every
// selected event can have a different name.
struct SelectionTotals {
  absl::string_view name;
  // The first event with the name, or -1 for the synthetic overflow bucket.
  int event_index = -1;
  int count = 0;
  Microseconds wall_time = 0.0;
  Microseconds self_time = 0.0;
  Microseconds min_duration = 0.0;
  Microseconds max_duration = 0.0;
  // Position of the `SelectionDetails` of the name, or `kNoSelectionDetails`.
  uint32_t details_index = kNoSelectionDetails;
  bool is_overflow = false;
};

// Further statistics of the repeated names with the largest total duration.
struct SelectionDetails {
  // Position of the `SelectionTotals` of the name.
  uint32_t totals_index = 0;
  bool omit_quantiles = false;
  Microseconds p50_duration = 0.0;
  Microseconds p90_duration = 0.0;
  // Sum of the squared deviations from the mean duration.
  double squared_deviations = 0.0;
  std::array<int, kSelectionHistogramBinCount> histogram_bins = {};
  // Immutable start offset of this name's slice in the scratch buffer, plus
  // the number of durations written into it during pass 2.
  size_t durations_begin = 0;
  size_t durations_written = 0;
  // The earliest events by (start, index), as a max-heap of limited size.
  std::vector<std::pair<Microseconds, int>> instances;
  size_t max_instances = 0;
};

struct SelectionDetailsAllocation {
  // Positions of the `SelectionTotals` by descending wall time.
  std::vector<uint32_t> order;
  std::vector<SelectionDetails> all_details;
  // Number of durations that pass 2 has to keep for the quantiles.
  size_t total_duration_count = 0;
};

// Returns the `fraction` quantile of `values`, which must not be empty. A rank
// between two values is interpolated linearly. Reorders `values`.
Microseconds Quantile(absl::Span<Microseconds> values, double fraction) {
  const double rank = fraction * static_cast<double>(values.size() - 1);
  const size_t lower_rank = static_cast<size_t>(rank);
  const auto lower = values.begin() + lower_rank;
  std::nth_element(values.begin(), lower, values.end());
  if (lower + 1 == values.end()) return *lower;
  const Microseconds upper = *std::min_element(lower + 1, values.end());
  return *lower + (upper - *lower) * (rank - static_cast<double>(lower_rank));
}

// Keeps the `max_instances` earliest events.
void AddInstance(Microseconds start, int event_index,
                 SelectionDetails& details) {
  std::vector<std::pair<Microseconds, int>>& heap = details.instances;
  const std::pair<Microseconds, int> instance(start, event_index);
  if (heap.size() == details.max_instances) {
    if (heap.empty() || heap.front() <= instance) return;
    std::pop_heap(heap.begin(), heap.end());
    heap.pop_back();
  }
  heap.push_back(instance);
  std::push_heap(heap.begin(), heap.end());
}

// Formats `value` with picosecond precision and without trailing zeros.
// Non-finite values and negative zero are normalized to "0" so emitted JSON is
// always valid.
std::string JsonNumber(double value) {
  if (!std::isfinite(value)) return "0";
  std::string text = absl::StrFormat("%.6f", value);
  const size_t last = text.find_last_not_of('0');
  text.erase(text[last] == '.' ? last : last + 1);
  if (text == "-0") return "0";
  return text;
}

void AppendTrackJsonField(absl::string_view track_name, std::string& json) {
  if (!track_name.empty()) {
    absl::StrAppend(&json, R"(,"track":")", JsonEscapeString(track_name), "\"");
  }
}

// Pass 1: accumulates per-name totals.
std::vector<SelectionTotals> AggregateSelectionTotals(
    const EntryBitset& selected_events,
    absl::FunctionRef<absl::string_view(int)> name_of,
    absl::FunctionRef<Microseconds(int)> duration_of,
    absl::FunctionRef<Microseconds(int)> self_time_of) {
  std::vector<SelectionTotals> all_totals;
  absl::flat_hash_map<absl::string_view, uint32_t> index_by_name;
  std::optional<uint32_t> overflow_index;
  selected_events.ForEachSetBit([&](int event_index) {
    const absl::string_view name = name_of(event_index);
    const Microseconds duration = duration_of(event_index);
    uint32_t totals_idx = 0;
    auto it = index_by_name.find(name);
    if (it != index_by_name.end()) {
      totals_idx = it->second;
    } else if (index_by_name.size() >= kMaxSelectionNames) {
      // Count events of all further names together in a dedicated summary-only
      // overflow bucket tracked outside `index_by_name` so it never collides
      // with a real event literally named `(other events)`.
      if (!overflow_index.has_value()) {
        overflow_index = static_cast<uint32_t>(all_totals.size());
        all_totals.push_back({.name = kOtherSelectionNames,
                              .event_index = -1,
                              .min_duration = duration,
                              .max_duration = duration,
                              .is_overflow = true});
      }
      totals_idx = *overflow_index;
    } else {
      totals_idx = static_cast<uint32_t>(all_totals.size());
      index_by_name.emplace(name, totals_idx);
      all_totals.push_back({.name = name,
                            .event_index = event_index,
                            .min_duration = duration,
                            .max_duration = duration});
    }
    SelectionTotals& totals = all_totals[totals_idx];
    ++totals.count;
    totals.wall_time += duration;
    totals.self_time += self_time_of(event_index);
    totals.min_duration = std::min(totals.min_duration, duration);
    totals.max_duration = std::max(totals.max_duration, duration);
  });
  return all_totals;
}

// Orders names by descending wall time and assigns detail/instance/duration
// budgets to the top `kMaxDetailedSelectionNames` non-overflow entries with
// several events. The statistics of a single event follow from its duration.
SelectionDetailsAllocation AllocateSelectionDetails(
    absl::Span<SelectionTotals> all_totals) {
  SelectionDetailsAllocation alloc;
  alloc.order.resize(all_totals.size());
  absl::c_iota(alloc.order, 0);
  absl::c_sort(alloc.order, [&](uint32_t a, uint32_t b) {
    const SelectionTotals& x = all_totals[a];
    const SelectionTotals& y = all_totals[b];
    if (x.wall_time != y.wall_time) return x.wall_time > y.wall_time;
    if (x.is_overflow != y.is_overflow) return !x.is_overflow;
    return x.event_index < y.event_index;
  });
  size_t remaining_instances = kMaxSelectionInstances;
  for (const uint32_t totals_index : alloc.order) {
    if (alloc.all_details.size() >= kMaxDetailedSelectionNames) break;
    SelectionTotals& totals = all_totals[totals_index];
    if (totals.is_overflow || totals.count <= 1) continue;
    totals.details_index = static_cast<uint32_t>(alloc.all_details.size());
    const size_t count = totals.count;
    SelectionDetails details = {.totals_index = totals_index};
    details.max_instances =
        std::min({count, remaining_instances,
                  static_cast<size_t>(kMaxSelectionInstancesPerName)});
    remaining_instances -= details.max_instances;
    // The quantiles of equal durations are known without a list of them.
    if (totals.max_duration > totals.min_duration) {
      // Reserve a complete slice or none: a partial sample would bias the
      // percentiles. Smaller groups can still use the remaining slots.
      if (count <= kMaxSelectionDurationSamples - alloc.total_duration_count) {
        details.durations_begin = alloc.total_duration_count;
        alloc.total_duration_count += count;
      } else {
        details.omit_quantiles = true;
      }
    }
    alloc.all_details.push_back(std::move(details));
  }
  return alloc;
}

// Pass 2: collects per-name quantiles, variance, histograms, and earliest
// instances. The durations, which take up the most memory of a large
// selection, are released before the caller builds the JSON.
void AccumulateSelectionDetails(
    const EntryBitset& selected_events,
    absl::Span<const SelectionTotals> all_totals,
    SelectionDetailsAllocation& alloc,
    absl::FunctionRef<absl::string_view(int)> name_of,
    absl::FunctionRef<Microseconds(int)> start_of,
    absl::FunctionRef<Microseconds(int)> duration_of) {
  if (alloc.all_details.empty()) return;
  // Looking up the names again takes less memory than keeping an index for
  // every selected event.
  absl::flat_hash_map<absl::string_view, uint32_t> details_index_by_name;
  details_index_by_name.reserve(alloc.all_details.size());
  for (size_t i = 0; i < alloc.all_details.size(); ++i) {
    details_index_by_name.emplace(
        all_totals[alloc.all_details[i].totals_index].name,
        static_cast<uint32_t>(i));
  }

  std::vector<Microseconds> durations(alloc.total_duration_count);
  selected_events.ForEachSetBit([&](int event_index) {
    const auto it = details_index_by_name.find(name_of(event_index));
    if (it == details_index_by_name.end()) return;
    SelectionDetails& details = alloc.all_details[it->second];
    const SelectionTotals& totals = all_totals[details.totals_index];
    const Microseconds duration = duration_of(event_index);
    const double deviation = duration - totals.wall_time / totals.count;
    details.squared_deviations += deviation * deviation;
    if (totals.max_duration > totals.min_duration) {
      if (!details.omit_quantiles) {
        durations[details.durations_begin + details.durations_written++] =
            duration;
      }
      const double position_in_range =
          (duration - totals.min_duration) /
          (totals.max_duration - totals.min_duration);
      ++details.histogram_bins[internal::ClampBinIndex(
          position_in_range * kSelectionHistogramBinCount,
          kSelectionHistogramBinCount)];
    }
    AddInstance(start_of(event_index), event_index, details);
  });

  for (SelectionDetails& details : alloc.all_details) {
    if (details.omit_quantiles) continue;
    const SelectionTotals& totals = all_totals[details.totals_index];
    if (totals.max_duration > totals.min_duration) {
      const absl::Span<Microseconds> name_durations =
          absl::MakeSpan(durations).subspan(details.durations_begin,
                                            details.durations_written);
      details.p50_duration = Quantile(name_durations, 0.5);
      details.p90_duration = Quantile(name_durations, 0.9);
    } else {
      details.p50_duration = totals.min_duration;
      details.p90_duration = totals.min_duration;
    }
  }
}

void AppendSelectionDetailsJson(
    const SelectionTotals& totals, SelectionDetails& details,
    absl::FunctionRef<Microseconds(int)> duration_of,
    absl::FunctionRef<Microseconds(int)> self_time_of,
    absl::FunctionRef<absl::string_view(int)> track_of, std::string& json) {
  const std::string min_duration_json = JsonNumber(totals.min_duration);
  const std::string max_duration_json = JsonNumber(totals.max_duration);
  absl::StrAppend(
      &json, R"(,"minDurationUs":)", min_duration_json, R"(,"maxDurationUs":)",
      max_duration_json, R"(,"stdDurationUs":)",
      JsonNumber(std::sqrt(details.squared_deviations / totals.count)));
  if (!details.omit_quantiles) {
    absl::StrAppend(&json, R"(,"p50DurationUs":)",
                    JsonNumber(details.p50_duration), R"(,"p90DurationUs":)",
                    JsonNumber(details.p90_duration));
  }
  // Durations that only differ by rounding errors have no distribution.
  if (min_duration_json != max_duration_json) {
    absl::StrAppend(&json, R"(,"histogramBins":[)",
                    absl::StrJoin(details.histogram_bins, ","), "]");
  }
  if (!details.instances.empty()) {
    absl::c_sort_heap(details.instances);
    absl::string_view separator = R"(,"instances":[)";
    for (const auto& [start, event_index] : details.instances) {
      absl::StrAppend(
          &json, separator, R"({"eventIndex":)", event_index, R"(,"startUs":)",
          JsonNumber(start), R"(,"durationUs":)",
          JsonNumber(duration_of(event_index)), R"(,"selfTimeUs":)",
          JsonNumber(self_time_of(event_index)));
      separator = ",";
      AppendTrackJsonField(track_of(event_index), json);
      absl::StrAppend(&json, "}");
    }
    absl::StrAppend(&json, "]");
  }
}

}  // namespace

absl::string_view Timeline::TrackNameOf(int event_index) const {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.total_events()) {
    return {};
  }
  const Group* const group = timeline_data_.FindGroupForLevel(
      timeline_data_.GetEntryLevelSafe(event_index));
  return group != nullptr ? absl::string_view(group->name)
                          : absl::string_view{};
}

std::string Timeline::BuildSelectionMetricsJson() const {
  // Instant events can have a NaN duration, which JSON cannot represent.
  const auto name_of = [this](int event_index) {
    return GetEventName(event_index);
  };
  const auto start_of = [this](int event_index) {
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    return std::isfinite(start) ? start : 0.0;
  };
  const auto duration_of = [this](int event_index) {
    return ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
  };
  const auto self_time_of = [this](int event_index) {
    return ClampNonNegativeDuration(
        timeline_data_.GetEntrySelfTime(event_index));
  };
  const auto track_of = [this](int event_index) {
    return TrackNameOf(event_index);
  };

  std::vector<SelectionTotals> all_totals = AggregateSelectionTotals(
      selected_event_indices_, name_of, duration_of, self_time_of);
  SelectionDetailsAllocation alloc =
      AllocateSelectionDetails(absl::MakeSpan(all_totals));
  AccumulateSelectionDetails(selected_event_indices_, all_totals, alloc,
                             name_of, start_of, duration_of);

  std::string json = "[";
  for (size_t i = 0; i < alloc.order.size(); ++i) {
    const SelectionTotals& totals = all_totals[alloc.order[i]];
    const Microseconds start_us =
        totals.is_overflow ? 0.0 : start_of(totals.event_index);
    const Microseconds duration_us =
        totals.is_overflow ? 0.0 : duration_of(totals.event_index);
    absl::StrAppend(
        &json, i > 0 ? "," : "", R"({"name":")", JsonEscapeString(totals.name),
        R"(","eventIndex":)", totals.event_index, R"(,"startUs":)",
        JsonNumber(start_us), R"(,"durationUs":)", JsonNumber(duration_us),
        R"(,"count":)", totals.count, R"(,"wallTimeUs":)",
        JsonNumber(totals.wall_time), R"(,"selfTimeUs":)",
        JsonNumber(totals.self_time), R"(,"avgWallDurationUs":)",
        JsonNumber(totals.wall_time / totals.count));
    if (totals.details_index != kNoSelectionDetails) {
      AppendSelectionDetailsJson(totals,
                                 alloc.all_details[totals.details_index],
                                 duration_of, self_time_of, track_of, json);
    }
    absl::StrAppend(&json, "}");
  }
  absl::StrAppend(&json, "]");
  return json;
}

void Timeline::CalculateAndEmitMetrics(
    const std::optional<TimeRange>& selection_range) {
  if (selected_event_indices_.empty() && selected_counter_points_.empty()) {
    SetSelectionPanelState(SelectionPanelKind::kNone);
    event_callback_(kEventsSelected, EventData());
    return;
  }

  Microseconds selection_start_us = 0;
  Microseconds selection_extent_us = 0;
  if (selection_range.has_value()) {
    selection_start_us = selection_range->start();
    selection_extent_us = selection_range->duration();
  } else if (selection_start_pos_ && selection_end_pos_ &&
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
      absl::StrAppend(&json, R"(,"metrics":)", BuildSelectionMetricsJson());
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
  event_data.try_emplace(kEventsSelectedStartUs, selection_start_us);
  event_data.try_emplace(kEventsSelectedExtentUs, selection_extent_us);

  if (!event_tooltip_enabled_) {
    PopulateMultiSelectionScheduleDetails(selection_start_us,
                                          selection_extent_us, event_data);
  }

  SetSelectionPanelState(SelectionPanelKind::kNonTimeRange);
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
  const Pixel screen_x_offset = timeline_area.Min.x;
  ImDrawList* draw_list = ImGui::GetWindowDrawList();
  // Clip bookmark lines and pills to `timeline_area` (clear of ##LabelResizer
  // and scrollbars) without painting over ImGui foreground tooltips.
  draw_list->PushClipRect(timeline_area.Min, timeline_area.Max,
                          /*intersect_with_current_clip_rect=*/true);
  const Microseconds tick_interval =
      CalculateTickInfo(px_per_time_unit_val).tick_interval;

  const Pixel line_top_y =
      std::max(timeline_area.Min.y, ruler_screen_y_ + kRulerHeight);
  const Pixel base_pill_y =
      line_top_y + kSelectedTimeRangeTextTopPadding - kOverlayPillPaddingY;
  const Pixel available_w =
      std::max(0.0f, timeline_area.GetWidth() - 4.0f);
  const Pixel pill_chrome_w = OverlayPillChromeWidth(/*has_close_button=*/true);
  const ImRect interactive_area = GetInteractiveOverlayArea();

  for (const Microseconds time : bookmarks_) {
    const Pixel x = TimeToScreenX(time, screen_x_offset, px_per_time_unit_val);

    if (x < timeline_area.Min.x || x > timeline_area.Max.x) continue;

    // Draw vertical bookmark line starting right below the ruler, with a subtle
    // 3px tick touching the bottom edge of the ruler.
    draw_list->AddLine(
        ImVec2(x, std::max(timeline_area.Min.y, line_top_y - 3.0f)),
        ImVec2(x, timeline_area.Max.y), kBookmarkColor, kBookmarkThickness);

    // Draw rounded rose pill with timestamp (plus optional user note) below the
    // ruler, matching Selected Time Range font and vertical alignment.
    const std::string time_text =
        time_axis_unit_ == TimeAxisUnit::kUnitless
            ? absl::StrCat("Bundle ",
                           FormatRulerLabel(std::floor(time), tick_interval))
            : FormatRulerLabel(time, tick_interval);
    const std::string label = FitOverlayPillText(
        GetBookmarkDisplayLabel(time), time_text,
        std::max(0.0f, available_w - pill_chrome_w));
    const ImVec2 label_size = ImGui::CalcTextSize(label.c_str());
    const ImVec2 pill_size =
        ComputeOverlayPillSize(label_size, /*has_close_button=*/true);
    const Pixel pill_w = pill_size.x;
    const Pixel pill_h = pill_size.y;
    Pixel pill_left = x + kBookmarkLabelPadding;
    if (pill_left + pill_w > timeline_area.Max.x) {
      pill_left = std::max(timeline_area.Min.x + 2.0f,
                           x - kBookmarkLabelPadding - pill_w);
    }
    const Pixel pill_y =
        ResolveOverlayPillY(base_pill_y, pill_left, pill_w, pill_h);
    const OverlayPillLayout pill_layout = ComputeOverlayPillLayout(
        pill_left, pill_y, label_size, /*has_close_button=*/true);
    OverlayPillHitTarget target = BuildOverlayPillTarget(
        pill_layout, interactive_area, label, kBookmarkColor, kWhiteColor,
        /*border_color=*/std::nullopt, kBookmarkCloseBgColor,
        kBookmarkCloseHoverColor);
    target.kind = OverlayPillHitTarget::Kind::kBookmark;
    target.bookmark_time = time;
    overlay_pill_hit_targets_.push_back(std::move(target));
  }
  draw_list->PopClipRect();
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
    EmitBookmarksChanged();
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::RemoveBookmark(Microseconds time) {
  if (!bookmarks_enabled_) return;
  auto it = absl::c_find(bookmarks_, time);
  if (it != bookmarks_.end()) {
    bookmarks_.erase(it);
    PruneBookmarkLabelsFor(time);
    EmitBookmarksChanged();
    if (redraw_callback_) redraw_callback_();
  }
}

void Timeline::SetBookmarksSilent(std::vector<Microseconds> bookmarks) {
  if (!bookmarks_enabled_) return;
  bookmarks_.clear();
  bookmarks_.reserve(bookmarks.size());
  for (const Microseconds t : bookmarks) {
    if (std::isfinite(t)) {
      bookmarks_.push_back(t);
    }
  }
  absl::c_sort(bookmarks_);
  std::vector<Microseconds> deduped;
  deduped.reserve(bookmarks_.size());
  for (const Microseconds t : bookmarks_) {
    if (deduped.empty() ||
        std::abs(t - deduped.back()) > kOverlayMatchTolerance) {
      deduped.push_back(t);
    }
  }
  bookmarks_ = std::move(deduped);
  bookmark_labels_.erase(
      std::remove_if(bookmark_labels_.begin(), bookmark_labels_.end(),
                     [&](const StoredLabeledBookmark& entry) {
                       return !absl::c_any_of(bookmarks_, [&](Microseconds t) {
                         return AreOverlayTimesClose(t, entry.time);
                       });
                     }),
      bookmark_labels_.end());
  if (redraw_callback_) redraw_callback_();
}

bool Timeline::RestoreBookmark(Microseconds time) {
  if (!bookmarks_enabled_ || !std::isfinite(time)) return false;
  const bool exists = absl::c_any_of(bookmarks_, [&](Microseconds b) {
    return std::abs(b - time) <= kOverlayMatchTolerance;
  });
  if (exists) return false;
  bookmarks_.push_back(time);
  absl::c_sort(bookmarks_);
  if (redraw_callback_) redraw_callback_();
  return true;
}

bool Timeline::RemoveBookmarkByTime(Microseconds time) {
  if (!bookmarks_enabled_ || !std::isfinite(time)) return false;
  const auto new_end =
      std::remove_if(bookmarks_.begin(), bookmarks_.end(), [&](Microseconds b) {
        return std::abs(b - time) <= kOverlayMatchTolerance;
      });
  if (new_end == bookmarks_.end()) return false;
  bookmarks_.erase(new_end, bookmarks_.end());
  PruneBookmarkLabelsFor(time);
  if (redraw_callback_) redraw_callback_();
  return true;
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

void Timeline::SetTrackManagementEnabled(bool enabled) {
  if (track_management_enabled_ == enabled) return;
  track_management_enabled_ = enabled;
  if (track_management_enabled_) {
    ApplyHtvAutoPins(timeline_data_);
  }
  ApplyTrackOrderChange(/*animate=*/false);
}

void Timeline::ApplyTrackOrderChange(bool animate) {
  // A track drag refers to the tracks by their display positions.
  CancelTrackDrag();
  DiscardPendingTrackMoves();
  pending_history_scroll_view_.reset();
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

bool Timeline::HasTrackManagementButtons(int group_index) const {
  return track_management_enabled_ && group_index >= 0 &&
         static_cast<size_t>(group_index) < timeline_data_.groups.size() &&
         timeline_data_.groups[group_index].nesting_level ==
             kProcessNestingLevel;
}

bool Timeline::ShouldShowTrackReorderHandle(int group_index) const {
  return IsGroupReorderable(group_index) ||
         (track_reordering_enabled_ && HasTrackManagementButtons(group_index));
}

int Timeline::TrailingButtonCount(int group_index) const {
  return (HasTrackManagementButtons(group_index) ? 2 : 0) +
         (ShouldShowTrackReorderHandle(group_index) ? 1 : 0);
}

void Timeline::DrawTrackReorderHandle(int group_index, Pixel row_height) {
  if (row_height <= 0.0f) return;
  const bool enabled = IsGroupReorderable(group_index);
  const ImVec2 cursor = ImGui::GetCursorScreenPos();
  const ImVec2 min(std::floor(cursor.x), std::floor(cursor.y));
  ImGui::SetCursorScreenPos(min);
  // Rows are pointer targets only; keyboard arrows navigate the timeline.
  ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
  ImGui::InvisibleButton("##reorder_handle",
                         ImVec2(kTrackIconButtonSize, row_height));
  ImGui::PopItemFlag();
  const ImGuiID handle_id = ImGui::GetItemID();
  const bool hovered = ImGui::IsItemHovered();
  const bool pressed = ImGui::IsItemActive();
  if (pressed || ImGui::IsItemDeactivated()) {
    // Pressing or releasing the handle must not clear the event selection.
    event_clicked_this_frame_ = true;
  }
  if (enabled && pressed && !is_dragging_track() &&
      ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
    BeginTrackDrag(group_index, handle_id);
  }
  const bool is_drag_source = IsTrackDragSource(group_index);
  const float emphasis =
      enabled ? HoverFade(handle_id, hovered || is_drag_source) : 0.0f;
  if (hovered && !is_dragging_track()) {
    if (enabled) {
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
      ShowCardTooltip(enabled ? kDragToReorderTooltip
                              : kNoSiblingToReorderTooltip);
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
  if (!enabled) {
    DrawDragHandleIcon(
        draw_list, center.x, center.y,
        WithOpacity(foreground_color, kTrackDisabledIconOpacity));
    return;
  }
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
  const ImVec2 drag_origin(
      tracks_start_screen_pos.x,
      tracks_start_screen_pos.y + GroupStickyOffset(track_drag_->source));
  if (ImGui::IsKeyPressed(ImGuiKey_Escape, /*repeat=*/false)) {
    CancelTrackDrag();
    if (redraw_callback_) redraw_callback_();
    return false;
  }

  const bool clip_unpinned_below_band =
      sticky_offset_ > 0.0f && !IsGroupPinned(track_drag_->source);
  if (ImGui::IsMousePosValid()) {
    AutoScrollTrackDrag();
    const Pixel pointer_y =
        clip_unpinned_below_band
            ? std::max(ImGui::GetIO().MousePos.y, StickyBandBottom())
            : ImGui::GetIO().MousePos.y;
    track_drag_->drop_slot = ComputeTrackDropSlot(pointer_y - drag_origin.y);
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
  if (clip_unpinned_below_band) {
    const ImVec2 win_pos = ImGui::GetWindowPos();
    ImGui::PushClipRect(ImVec2(win_pos.x, StickyBandBottom()),
                        ImVec2(win_pos.x + ImGui::GetWindowWidth(),
                               win_pos.y + ImGui::GetWindowHeight()),
                        /*intersect_with_current_clip_rect=*/true);
  }
  DrawTrackDropIndicator(drag_origin, content_region_avail_width);
  if (clip_unpinned_below_band) {
    ImGui::PopClipRect();
  }
  // Names the dragged track next to the pointer, as it may be out of view.
  ShowCardTooltip(
      absl::StrCat(kMovingTrackNotificationPrefix,
                   timeline_data_.groups[track_drag_->source].name));
  return false;
}

void Timeline::AutoScrollTrackDrag() {
  // Scrolling does not move the rows of a sticky Pinned section.
  if (GroupStickyOffset(track_drag_->source) > 0.0f) return;
  const Pixel top = ImGui::GetWindowPos().y + StickyBandHeight();
  const Pixel bottom = ImGui::GetWindowPos().y + ImGui::GetWindowHeight();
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
        .last_fetch_request_range_is_from_request =
            last_fetch_request_range_is_from_request_,
        .loaded_request_visible_range = loaded_request_visible_range_,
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
  last_fetch_request_range_is_from_request_ =
      state.last_fetch_request_range_is_from_request;
  loaded_request_visible_range_ = state.loaded_request_visible_range;
  stash_full_overview_on_next_update_ =
      state.stash_full_overview_on_next_update;
  full_trace_loaded_ = state.full_trace_loaded;
  is_compacted_ = state.is_compacted;
  window_at_full_resolution_ = state.window_at_full_resolution;
  has_active_track_filter_ = state.has_active_track_filter;
  loaded_active_tracks_ = std::move(state.loaded_active_tracks);
  pending_refetch_state_.reset();
}

Microseconds Timeline::LoadedDataEnd() const {
  // While a refetch is pending, `last_fetch_request_range_` is already the
  // requested range, whose data has not arrived. The loaded data is that of
  // the fetch request that it replaced.
  const bool is_refetch_pending = pending_refetch_state_.has_value();
  const TimeRange& committed_fetch_range =
      is_refetch_pending ? pending_refetch_state_->last_fetch_request_range
                         : last_fetch_request_range_;
  const bool is_from_request =
      is_refetch_pending
          ? pending_refetch_state_->last_fetch_request_range_is_from_request
          : last_fetch_request_range_is_from_request_;
  // The loaded data stops at the end of the range only if the range is that of
  // a fetch request that ends before the end of the trace. A host that does
  // not fetch time ranges always loads the whole trace.
  if (incremental_fetch_enabled_ && is_from_request &&
      committed_fetch_range.end() < data_time_range_.end()) {
    return committed_fetch_range.end();
  }
  return std::max(fetched_data_time_range_.end(), committed_fetch_range.end());
}

std::optional<double> Timeline::CounterValueAt(const CounterData& data,
                                               Microseconds time) const {
  if (data.timestamps.empty() || time < data.timestamps.front() ||
      time > std::max(data.timestamps.back(), LoadedDataEnd())) {
    return std::nullopt;
  }
  // The sample that sets the value at `time` is the last one that is not after
  // it. There is one, as `time` is not before the first sample.
  const auto next_sample =
      std::upper_bound(data.timestamps.begin(), data.timestamps.end(), time);
  return data.values[(next_sample - data.timestamps.begin()) - 1];
}

}  // namespace traceviewer
