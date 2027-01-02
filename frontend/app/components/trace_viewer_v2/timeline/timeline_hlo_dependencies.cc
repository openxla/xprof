// Resolves the HLO operands and consumers of the selected event to timeline
// events, so that HLO dependency arrows can be drawn between them.

#include "frontend/app/components/trace_viewer_v2/timeline/timeline_hlo_dependencies.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

// The maximum number of events checked per level on each side of the selected
// event when resolving its HLO dependencies. Bounds the cost on large traces.
// An operand or consumer that is further away on its level is not found.
constexpr size_t kMaxDependencySearchEventsPerLevel = 10000;

// Finds a module event in the same process without scanning its events.
int FindModuleEvent(const FlameChartTimelineData& data, const Group& group,
                    Microseconds time, absl::string_view track_name) {
  if (group.parent_index < 0 ||
      group.parent_index >= static_cast<int>(data.groups.size())) {
    return -1;
  }
  for (const int index : data.groups[group.parent_index].child_indices) {
    if (index < 0 || index >= static_cast<int>(data.groups.size()) ||
        data.groups[index].name != track_name) {
      continue;
    }
    const Group& modules = data.groups[index];
    for (int level = modules.start_level;
         level < modules.start_level + modules.level_count; ++level) {
      // Events on a level do not overlap, so only the last one that starts at
      // or before `time` can contain it.
      const int event = data.FindEventIndexAt(level, time);
      if (event >= 0) return event;
    }
  }
  return -1;
}

// Returns the time range of the event on the `XLA Modules` track of the process
// of `group` that contains `time`, i.e. the module run of an op that starts at
// `time`. `LookupHloModuleAtTimestamp` in data_provider.cc assigns ops to
// modules the same way. Returns std::nullopt if there is no such event.
std::optional<TimeRange> FindModuleRun(const FlameChartTimelineData& data,
                                       const Group& group, Microseconds time) {
  const int event = FindModuleEvent(data, group, time, kXlaModules);
  if (event < 0) return std::nullopt;
  const Microseconds start = data.EntryStartUs(event);
  return TimeRange(start, start + data.EntryTotalUs(event));
}

// For each of `names`, finds the event with that name in `group`'s levels
// [`group.start_level`, `group.start_level + group.level_count`) that starts
// closest to `time`, among the events that start in `search_range` and before
// `time` if `before` is true, or after it otherwise. Returns the indices of the
// events found in the order of `names`, without duplicates.
//
// For example, if the selected `fusion.7` starts at `time`, its operand
// `fusion.3` resolves to the closer `fusion.3` before it, and its consumer
// `add.2` to the closer `add.2` after it:
//
//   | fusion.3 | mul.1 | fusion.3 | fusion.7 | exp.4 | add.2 | add.2 |
//                      ^ operand  ^ time           ^ consumer
//
// Events on a level are sorted by start time, so binary searches find the
// events in `search_range` and where `time` splits them, and only events on one
// side of it are checked.
std::vector<int> FindClosestEventsByName(const FlameChartTimelineData& data,
                                         const Group& group,
                                         absl::Span<const std::string> names,
                                         Microseconds time,
                                         const TimeRange& search_range,
                                         bool before) {
  const size_t total_events = data.total_events();
  const int end_level = group.start_level + group.level_count;
  absl::flat_hash_map<absl::string_view, int> closest_by_name;
  for (const std::string& name : names) closest_by_name.try_emplace(name, -1);
  for (int level = group.start_level; level < end_level; ++level) {
    // Events on a level are sorted by start time.
    const LevelEventsView level_events = data.LevelEvents(level);
    if (level_events.empty()) continue;
    const size_t range_begin = level_events.PartitionPoint(
        [&](int i) { return data.EntryStartUs(i) < search_range.start(); });
    const LevelEventsView tail = level_events.Subrange(range_begin);
    const size_t range_len = tail.PartitionPoint(
        [&](int i) { return data.EntryStartUs(i) <= search_range.end(); });
    const LevelEventsView events = tail.Subrange(0, range_len);
    const size_t split = events.PartitionPoint([&](int i) {
      return before ? data.EntryStartUs(i) < time
                    : data.EntryStartUs(i) <= time;
    });
    const size_t take = std::min(before ? split : (events.size() - split),
                                 kMaxDependencySearchEventsPerLevel);
    const LevelEventsView candidates =
        before ? events.Subrange(split - take, take)
               : events.Subrange(split, take);
    for (size_t k = 0; k < candidates.size(); ++k) {
      const int event = candidates[k];
      if (event < 0 || static_cast<size_t>(event) >= total_events) {
        continue;
      }
      const absl::string_view name =
          data.GetEntryName(group, static_cast<size_t>(event));
      const absl::flat_hash_map<absl::string_view, int>::iterator it =
          closest_by_name.find(name);
      if (it != closest_by_name.end() &&
          (it->second == -1 ||
           std::abs(data.EntryStartUs(event) - time) <
               std::abs(data.EntryStartUs(it->second) - time))) {
        it->second = event;
      }
    }
  }
  std::vector<int> closest_events;
  for (const std::string& name : names) {
    // Resetting the entry adds each event only once, even for repeated names.
    if (const int event = std::exchange(closest_by_name[name], -1);
        event != -1) {
      closest_events.push_back(event);
    }
  }
  return closest_events;
}

}  // namespace

int FlameChartTimelineData::FindContainingModule(const Group& group,
                                                 Microseconds time) const {
  constexpr absl::string_view kSparseModules = "Sparse Core Modules";
  const bool sparse = group.name == "Sparse Core Ops" ||
                      group.name.ends_with(" Sparse Core Ops");
  if (!sparse && group.name != kXlaOps && !group.name.ends_with(" XLA Ops")) {
    return -1;
  }
  const int run = FindModuleEvent(*this, group, time,
                                  sparse ? kSparseModules : kXlaModules);
  if (run >= 0) return run;
  return FindModuleEvent(*this, group, time,
                         sparse ? kXlaModules : kSparseModules);
}

EventDependencies ResolveEventDependencies(
    const FlameChartTimelineData& data, int selected_event_index,
    std::vector<std::string> operand_names,
    std::vector<std::string> consumer_names) {
  EventDependencies dependencies = {
      .event_index = selected_event_index,
      .operand_names = std::move(operand_names),
      .consumer_names = std::move(consumer_names)};
  if (selected_event_index < 0 ||
      static_cast<size_t>(selected_event_index) >= data.total_events()) {
    return dependencies;
  }
  // Only the track of the selected event is searched, across all of its
  // levels, e.g. the `XLA Ops` line of a TPU. Operands and consumers on other
  // tracks are not found.
  const int selected_level = data.GetEntryLevelSafe(selected_event_index);
  if (selected_level < 0) return dependencies;
  const Group* const group = data.FindGroupForLevel(selected_level);
  if (group == nullptr) return dependencies;
  const Microseconds start_time = data.EntryStartUs(selected_event_index);
  // Only events in the module run of the selected event are considered, so
  // that a same-named op of another run is not picked when the right one is
  // not loaded.
  constexpr Microseconds kInfinity =
      std::numeric_limits<Microseconds>::infinity();
  const TimeRange search_range =
      FindModuleRun(data, *group, start_time)
          .value_or(TimeRange(-kInfinity, kInfinity));
  // An op runs after its operands and before its consumers.
  dependencies.producer_indices =
      FindClosestEventsByName(data, *group, dependencies.operand_names,
                              start_time, search_range, /*before=*/true);
  dependencies.consumer_indices =
      FindClosestEventsByName(data, *group, dependencies.consumer_names,
                              start_time, search_range, /*before=*/false);
  return dependencies;
}

DependencyArrowRoute RouteDependencyArrow(const BarGeometry& from,
                                          const BarGeometry& to, bool above,
                                          int slot) {
  const float toward_lane = above ? -1.0f : 1.0f;
  const Pixel half_height = kEventHeight * 0.5f;
  const Pixel rows_edge = above ? std::min(from.row_y, to.row_y) - half_height
                                : std::max(from.row_y, to.row_y) + half_height;
  const Pixel lane_y =
      rows_edge + toward_lane * (kHloDependencyArrowLaneGap +
                                 slot * kHloDependencyArrowLaneStep);
  const auto inset = [](const BarGeometry& bar) {
    return std::min(kHloDependencyArrowInset, (bar.right - bar.left) * 0.25f);
  };
  const Pixel start_x =
      above ? (from.left + from.right) * 0.5f : from.right - inset(from);
  const Pixel end_x = above ? to.left + inset(to) : (to.left + to.right) * 0.5f;
  const Pixel start_y = from.row_y + toward_lane * half_height;
  const Pixel end_y = to.row_y + toward_lane * half_height;
  const Pixel span = std::abs(end_x - start_x);
  return {.start = ImVec2(start_x, start_y),
          .lane_y = lane_y,
          .end = ImVec2(end_x, end_y),
          .corner_radius =
              std::min({kHloDependencyArrowCornerRadius, span * 0.5f,
                        std::abs(lane_y - start_y), std::abs(lane_y - end_y)}),
          .with_head = span >= kHloDependencyArrowMinSpanForHead};
}

}  // namespace traceviewer
