#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

namespace traceviewer::internal {

// Releases `container`'s backing allocation by swapping with an empty instance.
template <typename Container>
void ReleaseContainer(Container& container) {
  Container().swap(container);
}

// Short-lived helper that resolves event colors from the version-checked cache
// with fallback to name hashing. Referenced `data`, `entry_colors`, and
// `palette` storage must outlive this helper.
struct EventColorLookup {
  const FlameChartTimelineData& data;
  const ImU32* absl_nullable colors_data = nullptr;
  size_t colors_size = 0;
  absl::Span<const ImU32> trace_colors;
  bool use_cached_interned_colors = false;
  bool use_cached_direct_colors = false;

  EventColorLookup(
      const FlameChartTimelineData& data ABSL_ATTRIBUTE_LIFETIME_BOUND,
      const std::vector<ImU32>& entry_colors ABSL_ATTRIBUTE_LIFETIME_BOUND,
      uint64_t cached_trace_colors_version,
      const ColorPalette& palette ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : data(data),
        colors_data(entry_colors.data()),
        colors_size(entry_colors.size()),
        trace_colors(palette.GetTraceColors()),
        use_cached_interned_colors(cached_trace_colors_version ==
                                       palette.GetTraceVersion() &&
                                   !data.interned_string_pool.empty()),
        use_cached_direct_colors(cached_trace_colors_version ==
                                     palette.GetTraceVersion() &&
                                 data.interned_string_pool.empty()) {}

  ImU32 operator()(const Group* absl_nullable group, int event_index) const {
    if (ABSL_PREDICT_FALSE(event_index < 0)) {
      return GetColorForId("", trace_colors);
    }
    const size_t idx = static_cast<size_t>(event_index);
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

}  // namespace traceviewer::internal

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_INTERNAL_H_
