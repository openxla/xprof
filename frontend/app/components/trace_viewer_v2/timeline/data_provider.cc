#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "re2/re2.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/helper/time_formatter.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider_internal.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_packer.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_tree.h"

namespace traceviewer {
namespace {

TimeRange ComputeConstrainedUrlVisibleRange(
    const Timeline& timeline,
    const std::pair<Milliseconds, Milliseconds>& visible_range_from_url) {
  const Microseconds start_us = MillisToMicros(visible_range_from_url.first);
  const Microseconds end_us = MillisToMicros(visible_range_from_url.second);
  TimeRange range{std::min(start_us, end_us), std::max(start_us, end_us)};
  timeline.ConstrainTimeRange(range);
  return range;
}

}  // namespace

namespace internal {

// Resets timeline data and range state for an empty trace load while
// preserving user bookmarks, search results, selected time ranges, and
// incremental loading mode.
void ClearTimelineForEmptyTrace(Timeline& timeline) {
  timeline.ClearSavedFullOverview();
  timeline.ClearObservedTrackLevels();
  timeline.SetTimelineData({});
  timeline.set_fetched_data_time_range(TimeRange::Zero());
  timeline.set_data_time_range(TimeRange::Zero());
  timeline.set_initial_auto_visible_range(std::nullopt);
  timeline.SetVisibleRange(TimeRange::Zero());
}

void RecordThreadNameMetadata(
    ProcessId pid, ThreadId tid, absl::string_view name,
    absl::btree_map<std::pair<ProcessId, ThreadId>, std::string>& thread_names,
    absl::flat_hash_map<ProcessId, ThreadId>& xla_modules_tids,
    absl::flat_hash_map<ProcessId, ThreadId>& xla_ops_tids) {
  thread_names[{pid, tid}] = std::string(name);
  auto erase_if_matches = [&](absl::flat_hash_map<ProcessId, ThreadId>& tids) {
    if (const auto role_it = tids.find(pid);
        role_it != tids.end() && role_it->second == tid) {
      tids.erase(role_it);
    }
  };
  if (name == kXlaModules) {
    erase_if_matches(xla_ops_tids);
    xla_modules_tids[pid] = tid;
  } else if (name == kXlaOps) {
    erase_if_matches(xla_modules_tids);
    xla_ops_tids[pid] = tid;
  }
  // Renames to non-XLA names intentionally preserve existing role mappings so
  // MPMD traces retain empty XLA Modules tracks after a custom thread rename.
}

std::string GetDefaultThreadName(ThreadId tid) {
  return absl::StrCat("Thread_", tid);
}

std::string ResolveThreadName(absl::string_view thread_name, ThreadId tid) {
  return thread_name.empty() ? GetDefaultThreadName(tid)
                             : std::string(thread_name);
}

std::string GetDefaultProcessName(ProcessId pid) {
  return absl::StrCat("Process_", pid);
}

// Counts the number of contiguous 0..K-1 MPMD stage ranks in sort_indices.
uint32_t CountContiguousMpmdRanks(
    const absl::flat_hash_map<ProcessId, uint32_t>& sort_indices) {
  absl::flat_hash_set<uint32_t> values;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  values.reserve(sort_indices.size());
  for (const auto& [pid, sort_index] : sort_indices) {
    values.insert(sort_index);
  }
  uint32_t count = 0;
  while (values.contains(count)) {
    ++count;
  }
  return count;
}

std::vector<int> GetTop5FlowCategories(
    const absl::btree_map<int, int>& flow_category_counts) {
  std::vector<std::pair<int, int>> sorted_flow_categories;
  for (const auto& [cat, count] : flow_category_counts) {
    if (cat != static_cast<int>(tsl::profiler::ContextType::kGeneric)) {
      sorted_flow_categories.push_back({cat, count});
    }
  }
  absl::c_stable_sort(sorted_flow_categories, [](const auto& a, const auto& b) {
    if (a.second != b.second) {
      return a.second > b.second;
    }
    return a.first < b.first;
  });
  std::vector<int> top_5_flow_categories;
  for (int i = 0; i < std::min<size_t>(sorted_flow_categories.size(), 5); ++i) {
    top_5_flow_categories.push_back(sorted_flow_categories[i].first);
  }
  return top_5_flow_categories;
}

ImU32 GetFlowColorForCategory(tsl::profiler::ContextType category,
                              absl::Span<const int> top_5_flow_categories,
                              const ColorPalette& palette) {
  if (category == tsl::profiler::ContextType::kGeneric) {
    return kRed80;
  }

  absl::Span<const ImU32> flow_colors = palette.GetFlowColors();
  if (flow_colors.empty()) {
    return kPurple80;  // Fallback if no flow colors are provided.
  }

  for (size_t i = 0; i < top_5_flow_categories.size(); ++i) {
    if (static_cast<int>(category) == top_5_flow_categories[i]) {
      return flow_colors[i % flow_colors.size()];
    }
  }
  return kPurple80;
}

void UpdateTimelineTimeRanges(
    Timeline& timeline, const TimeBounds& bounds, bool has_known_tracks,
    const std::optional<std::pair<Milliseconds, Milliseconds>>&
        visible_range_from_url,
    const std::optional<std::pair<Milliseconds, Milliseconds>>& full_timespan,
    bool skip_default_visible_range) {
  if (bounds.min < std::numeric_limits<Microseconds>::max()) {
    timeline.set_fetched_data_time_range({bounds.min, bounds.max});
  } else if (!has_known_tracks) {
    timeline.set_fetched_data_time_range(TimeRange::Zero());
  }

  if (full_timespan.has_value()) {
    const Microseconds start_us = MillisToMicros(full_timespan->first);
    const Microseconds end_us = MillisToMicros(full_timespan->second);
    timeline.set_data_time_range({start_us, end_us});
  } else {
    timeline.set_data_time_range(timeline.fetched_data_time_range());
  }

  if (bounds.min < std::numeric_limits<Microseconds>::max()) {
    // TODO: b/460265076 - Change the logic here for visible range after
    // we decided how to handle the visible range in url.
    if (visible_range_from_url.has_value()) {
      if (timeline.visible_range() == TimeRange::Zero()) {
        timeline.SetVisibleRange(ComputeConstrainedUrlVisibleRange(
            timeline, *visible_range_from_url));
      }
    } else if (!skip_default_visible_range &&
               timeline.visible_range() == TimeRange::Zero()) {
      // If the visible range is not zero, we just keep it. This happens when
      // the incremental loading is triggered and we don't want to override the
      // current visible range.
      timeline.SetVisibleRange({bounds.min, bounds.max});
    }
  } else if (!has_known_tracks) {
    timeline.SetVisibleRange(TimeRange::Zero());
  }
}

}  // namespace internal

namespace {

using ::traceviewer::internal::AsyncTrackLevels;
using ::traceviewer::internal::CheckProcessTrackPresence;
using ::traceviewer::internal::ClearTimelineForEmptyTrace;
using ::traceviewer::internal::CompareProcessesForSort;
using ::traceviewer::internal::CompareThreadsForSort;
using ::traceviewer::internal::CompareTrackMetadata;
using ::traceviewer::internal::EmitProcessHeaderGroup;
using ::traceviewer::internal::EmitTecTracksGroup;
using ::traceviewer::internal::FinalizeProcessHeaderGroup;
using ::traceviewer::internal::GetDefaultThreadName;
using ::traceviewer::internal::GetEventFlameChartLevel;
using ::traceviewer::internal::GetFlowColorForCategory;
using ::traceviewer::internal::GetResolvedProcessName;
using ::traceviewer::internal::GetResolvedThreadName;
using ::traceviewer::internal::GetSortedProcessIds;
using ::traceviewer::internal::GetTop5FlowCategories;
using ::traceviewer::internal::IsUnrankedMpmdProcess;
using ::traceviewer::internal::kLargeFlushCooldownInterval;
using ::traceviewer::internal::kLargeFlushEventThreshold;
using ::traceviewer::internal::kSourceCode;
using ::traceviewer::internal::kSyntheticOpenSpanTidBit;
using ::traceviewer::internal::MergeProcessSortIndices;
using ::traceviewer::internal::PopulateCounterTrack;
using ::traceviewer::internal::ProcessHeaderGroup;
using ::traceviewer::internal::ProcessTrackPresence;
using ::traceviewer::internal::ResolveTecGroupExpandedState;
using ::traceviewer::internal::ResolveThreadName;
using ::traceviewer::internal::ResolveThreadTrackExpandedState;
using ::traceviewer::internal::ShouldSkipEmptyMpmdSyncTrack;
using ::traceviewer::internal::SortCounterEvents;
using ::traceviewer::internal::ThreadLevelInfo;
using ::traceviewer::internal::UpdateFlowCategories;
using ::traceviewer::internal::UpdateTimelineTimeRanges;

constexpr size_t kDefaultMaxTrackEvents = 262144;
constexpr size_t kDefaultTargetTrackEvents = 131072;
constexpr size_t kDefaultTailKeepEvents = 2048;
constexpr size_t kMinLevelCompactionThreshold = 2048;
constexpr size_t kMinLevelBudget = 512;
constexpr size_t kMaxGlobalCachedEvents = 600000;
constexpr size_t kTargetGlobalCachedEvents = 350000;
constexpr size_t kGlobalTailKeepEvents = 512;
// Relative Tier-1 water-filling weight for expanded processes vs. collapsed
// processes (weight 1) when compactable processes have mixed expansion states.
// Sized for ~40-process traces so a single expanded TPU keeps ~80K rects;
// revisit if virtual host processes are pooled into fewer groups.
constexpr size_t kExpandedPidBudgetWeight = 12;
constexpr size_t kMaxIncrementalFlowEvents = 16384;
// Cap the initial auto-anchored streaming viewport to 3 s while still
// reserving the full trace span in `data_time_range`, so long traces stream
// remaining events off-screen without view jumping.
constexpr Microseconds kMaxInitialIncrementalViewportUs = 3'000'000.0;

TimeRange CapInitialIncrementalViewport(const TimeRange& full_range) {
  if (full_range.duration() <= kMaxInitialIncrementalViewportUs) {
    return full_range;
  }
  return {full_range.start(),
          full_range.start() + kMaxInitialIncrementalViewportUs};
}

template <typename EventT>
int GetAsyncProcessPriority(ProcessId pid,
                            const TraceInformation<EventT>& trace_info) {
  absl::string_view name;
  if (auto it = trace_info.process_names.find(pid);
      it != trace_info.process_names.end()) {
    name = it->second;
    if (absl::EqualsIgnoreCase(name, kAsyncXlaOps)) return 2;
  }

  bool is_priority_1 = false;

  if (!name.empty()) {
    if (absl::StrContainsIgnoreCase(name, kDma) ||
        absl::EqualsIgnoreCase(name, kDataMotionLayersUtilization)) {
      is_priority_1 = true;
    }
  }

  for (auto it = trace_info.thread_names.lower_bound({pid, 0});
       it != trace_info.thread_names.end() && it->first.first == pid; ++it) {
    const absl::string_view thread_name = it->second;
    if (absl::EqualsIgnoreCase(thread_name, kAsyncXlaOps)) {
      return 2;
    }
    if (absl::StrContainsIgnoreCase(thread_name, kDma)) {
      is_priority_1 = true;
    }
  }

  if (is_priority_1 || trace_info.async_processes_by_events.contains(pid)) {
    return 1;
  }

  return 0;
}

// Handles a metadata event, extracting and storing metadata such as
// thread names, process names, etc.
// An example of the JSON structure for a thread name metadata event:
// {
//   "args": {
//     "name": "Steps"
//   },
//   "name": "thread_name",
//   "ph": "M",
//   "pid": 3,
//   "tid": 1
// }
void HandleMetadataEvent(const TraceEvent& event,
                         TraceInformation<TraceEvent>& trace_info) {
  if (event.name == kThreadName) {
    if (const auto it = event.args.find(kName);
        it != event.args.end() && !it->second.empty()) {
      internal::RecordThreadNameMetadata(
          event.pid, event.tid, it->second, trace_info.thread_names,
          trace_info.xla_modules_tids, trace_info.xla_ops_tids);
    }
  } else if (event.name == kProcessName) {
    if (const auto it = event.args.find(kName);
        it != event.args.end() && !it->second.empty()) {
      trace_info.process_names[event.pid] = it->second;
    }
  } else if (event.name == kProcessSortIndex) {
    if (const auto it = event.args.find(kSortIndex); it != event.args.end()) {
      double sort_index_double;
      if (absl::SimpleAtod(it->second, &sort_index_double) &&
          std::isfinite(sort_index_double) && sort_index_double >= 0.0 &&
          sort_index_double <=
              static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t sort_index = static_cast<uint32_t>(sort_index_double);
        trace_info.incoming_process_sort_indices[event.pid] = sort_index;
      }
    }
  } else if (event.name == kThreadSortIndex) {
    if (const auto it = event.args.find(kSortIndex); it != event.args.end()) {
      double sort_index_double;
      if (absl::SimpleAtod(it->second, &sort_index_double) &&
          std::isfinite(sort_index_double) && sort_index_double >= 0.0 &&
          sort_index_double <=
              static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        trace_info.thread_sort_indices[{event.pid, event.tid}] =
            static_cast<uint32_t>(sort_index_double);
      }
    }
  }
}

// Handles a complete event ('ph' == 'X'). These events represent a duration
// of activity. The function groups events by thread ID.
// An example of the JSON structure for such an event is shown below:
// {
//   "pid": 3,
//   "tid": 1,
//   "name": "0",
//   "ts": 6845940.1418570001,
//   "dur": 3208616.194286,
//   "cname": "thread_state_running",
//   "ph": "X",
//   "args": {
//     "group_id": 0,
//     "step_name": "0"
//   }
// }
void HandleCompleteEvent(const TraceEvent& event,
                         TraceInformation<TraceEvent>& trace_info) {
  trace_info.events_by_pid_tid[event.pid][event.tid].push_back(&event);
  if (event.is_async) {
    trace_info.async_processes_by_events.insert(event.pid);
  }
}

bool HasFlowId(const TraceEvent& event) {
  if (event.has_flow_id) {
    return true;
  }
  if (event.ph == Phase::kFlowStart || event.ph == Phase::kFlowEnd) {
    return !event.id.empty() || event.flow_id != 0;
  }
  return false;
}

uint64_t GetEffectiveFlowId(const TraceEvent& event) {
  if (event.flow_id != 0) {
    return event.flow_id;
  }
  return ParseFlowIdString(event.id);
}

void HandleFlowEvent(const TraceEvent& event,
                     TraceInformation<TraceEvent>& trace_info,
                     absl::btree_map<int, int>& category_counts) {
  if (!HasFlowId(event)) {
    return;
  }
  trace_info.flow_events_by_id[GetEffectiveFlowId(event)].push_back(&event);
  ++category_counts[static_cast<int>(event.category)];
}

// Handles a counter event ('ph' == 'C'). These events represent a counter value
// at a specific timestamp. The function groups events by process ID and counter
// name.
// An example of the JSON structure for such an event is shown below:
// {
//   "pid": 3,
//   "name": "HBM FW Power Meter PL2(W)",
//   "ph": "C",
//   "event_stats": "power",
//   "entries": [
//    {
//      "ts": 6845940.1418570001,
//      "value": 1.0
//    },
//    {
//      "ts": 6845940.1418570001,
//      "value": 5.0
//    }
//  ]
// }
// (See AddCounterEvent in trace_events_to_json.h for a more detailed view of
// XProf counter events.)
void HandleCounterEvent(const CounterEvent& event,
                        TraceInformation<TraceEvent>& trace_info) {
  trace_info.counters_by_pid_name[event.pid][event.name].push_back(&event);
}

const ThreadLevelInfo* GetThreadLevelInfoForEvent(
    const TraceEvent* e,
    const absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo>&
        thread_levels,
    const AsyncTrackLevels& async_track_levels) {
  if (e->is_async) {
    const auto it_pid = async_track_levels.find(e->pid);
    if (it_pid == async_track_levels.end()) return nullptr;
    const auto it = it_pid->second.find(e->name);
    return it != it_pid->second.end() ? &it->second : nullptr;
  }
  const auto it = thread_levels.find({e->pid, e->tid});
  return it != thread_levels.end() ? &it->second : nullptr;
}

void GenerateFlowLines(const TraceInformation<TraceEvent>& trace_info,
                       const absl::btree_map<std::pair<ProcessId, ThreadId>,
                                             ThreadLevelInfo>& thread_levels,
                       const AsyncTrackLevels& async_track_levels,
                       absl::Span<const int> top_5_flow_categories,
                       FlameChartTimelineData& data, TimeBounds& bounds,
                       const ColorPalette& palette) {
  for (const auto& [flow_id, flow_events] : trace_info.flow_events_by_id) {
    const std::string flow_id_str =
        (!flow_events.empty() && !flow_events[0]->id.empty())
            ? flow_events[0]->id
            : absl::StrCat(flow_id);
    for (const TraceEvent* event : flow_events) {
      const EventId event_id = GetEffectiveEventId(*event);
      std::vector<std::string>& event_flow_ids =
          data.flow_ids_by_event_id[event_id];
      if (event_flow_ids.empty() || event_flow_ids.back() != flow_id_str) {
        event_flow_ids.push_back(flow_id_str);
      }
    }
    if (flow_events.size() < 2) continue;

    for (size_t i = 0; i < flow_events.size() - 1; ++i) {
      const TraceEvent* u = flow_events[i];
      const TraceEvent* v = flow_events[i + 1];
      const ThreadLevelInfo* u_info =
          GetThreadLevelInfoForEvent(u, thread_levels, async_track_levels);
      const ThreadLevelInfo* v_info =
          GetThreadLevelInfoForEvent(v, thread_levels, async_track_levels);
      if (!u_info || !v_info) {
        continue;
      }
      const int src_level =
          GetEventFlameChartLevel(u, *u_info, async_track_levels, data);
      const int dst_level =
          GetEventFlameChartLevel(v, *v_info, async_track_levels, data);
      const ImU32 flow_color = GetFlowColorForCategory(
          GetEndpointCategory(u), top_5_flow_categories, palette);
      const Microseconds u_ts = GetEndpointTs(u);
      const Microseconds v_ts = GetEndpointTs(v);
      FlowLine flow_line{.source_ts = u_ts,
                         .target_ts = v_ts,
                         .source_level = src_level,
                         .target_level = dst_level,
                         .color = flow_color,
                         .category = GetEndpointCategory(u)};
      data.flow_lines.push_back(flow_line);
      data.flow_lines_by_flow_id[flow_id_str].push_back(flow_line);
      bounds.min = std::min(bounds.min, u_ts);
      bounds.max = std::max(bounds.max, u_ts);
      bounds.min = std::min(bounds.min, v_ts);
      bounds.max = std::max(bounds.max, v_ts);
    }
  }
}

struct TrackSpanSource {
  absl::Span<const TraceEvent* const> events;
  const CachedThreadTrack* cached_track = nullptr;
};

TrackSpanSource ResolveTrackSpanSource(
    ProcessId pid, const absl::flat_hash_map<ProcessId, ThreadId>& tid_by_pid,
    const TraceInformation<TraceEvent>& trace_info) {
  TrackSpanSource src;
  const auto it_tid = tid_by_pid.find(pid);
  if (it_tid == tid_by_pid.end()) return src;
  if (const auto it_events = trace_info.events_by_pid_tid.find(pid);
      it_events != trace_info.events_by_pid_tid.end()) {
    if (const auto it_thread = it_events->second.find(it_tid->second);
        it_thread != it_events->second.end()) {
      src.events = it_thread->second;
    }
  }
  if (src.events.empty() && trace_info.cached_sync_tracks != nullptr) {
    if (const auto it_cached =
            trace_info.cached_sync_tracks->find({pid, it_tid->second});
        it_cached != trace_info.cached_sync_tracks->end()) {
      src.cached_track = &it_cached->second;
    }
  }
  return src;
}

template <typename StartFn, typename DurFn, typename NameFn>
absl::string_view ScanSpansAtTimestamp(size_t count, StartFn get_start,
                                       DurFn get_dur, NameFn get_name,
                                       size_t& cursor, Microseconds& last_ts,
                                       Microseconds ts,
                                       absl::string_view default_name) {
  if (count == 0) return default_name;
  if (ts < last_ts || cursor >= count || get_start(cursor) > ts) {
    cursor = 0;
  }
  last_ts = ts;
  while (cursor < count && get_start(cursor) + get_dur(cursor) < ts) {
    ++cursor;
  }
  for (size_t k = cursor; k < count && get_start(k) <= ts; ++k) {
    if (get_start(k) + get_dur(k) >= ts) {
      return get_name(k);
    }
  }
  return default_name;
}

absl::string_view LookupTrackSpanAtTimestamp(
    const TrackSpanSource& src, size_t& cursor, Microseconds& last_ts,
    Microseconds ts, absl::string_view default_name = kHloModuleDefault) {
  if (!src.events.empty()) {
    return ScanSpansAtTimestamp(
        src.events.size(), [&](size_t k) { return src.events[k]->ts; },
        [&](size_t k) { return src.events[k]->dur; },
        [&](size_t k) -> absl::string_view { return src.events[k]->name; },
        cursor, last_ts, ts, default_name);
  }
  if (src.cached_track != nullptr) {
    const CachedThreadTrack& ct = *src.cached_track;
    return ScanSpansAtTimestamp(
        ct.size(), [&](size_t k) { return ct.entries.entry_start_times[k]; },
        [&](size_t k) { return ct.entries.entry_total_times[k]; },
        [&](size_t k) -> absl::string_view {
          return ct.unique_names[ct.entry_name_ids[k]];
        },
        cursor, last_ts, ts, default_name);
  }
  return default_name;
}

// Formats `hlo_module_name` by appending `(<id>)` if `hlo_module_name` does not
// already end with that suffix.
std::string FormatHloModuleWithId(absl::string_view hlo_module_name,
                                  absl::string_view id) {
  const std::string suffix = absl::StrCat("(", id, ")");
  if (absl::EndsWith(hlo_module_name, suffix)) {
    return std::string(hlo_module_name);
  }
  return absl::StrCat(hlo_module_name, suffix);
}

absl::string_view GetEventArg(const TraceEvent* event, absl::string_view key) {
  if (event->args.empty()) return "";
  if (const auto it = event->args.find(key); it != event->args.end()) {
    return it->second;
  }
  return "";
}

void AppendEventToTimelineData(
    const TraceEvent* event, int level, FlameChartTimelineData& data,
    TimeBounds& bounds, TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_name, const TrackSpanSource& module_src,
    size_t& module_cursor, Microseconds& last_module_lookup_ts,
    std::optional<Microseconds> self_time = std::nullopt,
    CachedThreadTrack* cached_name_target = nullptr) {
  static const absl::NoDestructor<RE2> kModuleRe(kModuleRegex);

  // `level` is a cumulative row index across all process, counter, thread, and
  // async tracks (bounded by hosts * tracks_per_host * padded
  // max_observed_levels; ~256 levels for single-host medium.response_pb.gz and
  // ~2,300 levels across 8 hosts / 80 TPUs). Events at level < 0 or
  // level >= 65,535 (uint16_t max) are dropped and excluded from `data` and
  // `bounds` (leaving their enclosing Group track rows empty past 65,534).
  if (level < 0 || level >= std::numeric_limits<uint16_t>::max()) {
    ++data.dropped_level_cap_events;
    LOG_FIRST_N(WARNING, 1) << "Dropping event at level " << level
                            << ": exceeds uint16_t flame chart level range";
    return;
  }
  const size_t entry_idx = data.entry_start_times.size();
  data.entry_start_times.push_back(event->ts);
  data.entry_total_times.push_back(event->dur);
  data.entry_self_times.push_back(self_time.value_or(event->dur));
  data.entry_levels.push_back(static_cast<uint16_t>(level));
  if (cached_name_target != nullptr) {
    const auto it = cached_name_target->name_to_id.find(event->name);
    uint32_t name_id;
    if (it != cached_name_target->name_to_id.end()) {
      name_id = it->second;
    } else {
      name_id = static_cast<uint32_t>(cached_name_target->unique_names.size());
      cached_name_target->unique_names.push_back(event->name);
      cached_name_target->name_to_id.emplace(event->name, name_id);
    }
    cached_name_target->entry_name_ids.push_back(name_id);
  } else {
    data.entry_name_indices.push_back(
        trace_info.name_interner.Intern(event->name));
  }
  data.entry_event_ids.push_back(GetEffectiveEventId(*event));
  if (event->has_serial) {
    data.serial_present_runs.Append(entry_idx, 1);
  }
  const bool has_wide_serial =
      event->has_serial &&
      event->serial > std::numeric_limits<uint32_t>::max();
  if (event->has_serial && event->serial != 0 && !has_wide_serial) {
    data.non_zero_uids_by_event_index.Append(
        static_cast<uint32_t>(entry_idx), static_cast<uint32_t>(event->serial));
  }
  if (event->has_flow_id && event->flow_id != 0 && !event->is_async) {
    data.flow_ids_by_event_index[static_cast<int>(entry_idx)] = event->flow_id;
  }
  if (event->has_group_id) {
    data.sparse_entry_group_ids.Append(entry_idx, event->group_id);
  }

  constexpr absl::string_view kDataMotionNameArg = "Name";
  const absl::string_view hlo_op = GetEventArg(event, kHloOp);
  const absl::string_view hlo_module = GetEventArg(event, kHloModule);
  const bool is_xla_ops_thread = thread_name == kXlaOps;
  const bool is_source_thread = thread_name == kSourceCode;
  const bool is_data_motion_layer = thread_name == kComputeUtilization ||
                                    thread_name == kDataMotionLayersUtilization;
  const bool has_hlo_in_args = !hlo_op.empty() && !hlo_module.empty();

  absl::string_view resolved_hlo_op = hlo_op;
  absl::string_view resolved_hlo_module = kHloModuleDefault;
  std::string formatted_hlo_module;

  if (is_xla_ops_thread || is_source_thread || is_data_motion_layer ||
      has_hlo_in_args) {
    if (is_data_motion_layer) {
      const absl::string_view name_arg =
          GetEventArg(event, kDataMotionNameArg);
      if (!name_arg.empty()) {
        resolved_hlo_op = name_arg;
      }
    } else if (is_source_thread && hlo_op.empty()) {
      size_t op_cursor = 0;
      Microseconds last_op_ts = std::numeric_limits<Microseconds>::lowest();
      const absl::string_view op_name = LookupTrackSpanAtTimestamp(
          ResolveTrackSpanSource(event->pid, trace_info.xla_ops_tids,
                                 trace_info),
          op_cursor, last_op_ts, event->ts, /*default_name=*/"");
      if (!op_name.empty()) {
        resolved_hlo_op = op_name;
      }
    } else if (hlo_op.empty()) {
      resolved_hlo_op = event->name;
    }

    if (!hlo_module.empty()) {
      const absl::string_view hlo_module_id = GetEventArg(event, kHloModuleId);
      const absl::string_view program_id = GetEventArg(event, kProgramId);
      if (!hlo_module_id.empty()) {
        formatted_hlo_module = FormatHloModuleWithId(hlo_module, hlo_module_id);
        resolved_hlo_module = formatted_hlo_module;
      } else if (!program_id.empty()) {
        formatted_hlo_module = FormatHloModuleWithId(hlo_module, program_id);
        resolved_hlo_module = formatted_hlo_module;
      } else {
        const absl::string_view kernel_details =
            GetEventArg(event, kKernelDetails);
        std::string module_id;
        if (!kernel_details.empty() &&
            RE2::PartialMatch(kernel_details, *kModuleRe, &module_id)) {
          formatted_hlo_module = FormatHloModuleWithId(hlo_module, module_id);
          resolved_hlo_module = formatted_hlo_module;
        } else {
          resolved_hlo_module = hlo_module;
        }
      }
    } else {
      resolved_hlo_module = LookupTrackSpanAtTimestamp(
          module_src, module_cursor, last_module_lookup_ts, event->ts);
    }
  }

  data.entry_hlo_op_indices.push_back(
      trace_info.op_interner.Intern(resolved_hlo_op));
  data.entry_hlo_module_indices.push_back(
      trace_info.module_interner.Intern(resolved_hlo_module));

  if (!event->args.empty()) {
    const bool drop_raw_hlo_op =
        (resolved_hlo_op != hlo_op) || (is_source_thread && hlo_op.empty());
    if (!drop_raw_hlo_op || event->args.size() > 1 ||
        !event->args.contains(kHloOp)) {
      absl::flat_hash_map<std::string, std::string>& stored_args =
          data.sparse_entry_args[entry_idx];
      stored_args = event->args;
      if (drop_raw_hlo_op) {
        stored_args.erase(kHloOp);
      }
    }
  }
  if (has_wide_serial) {
    data.sparse_entry_args[entry_idx].try_emplace("uid",
                                                  absl::StrCat(event->serial));
  }

  bounds.min = std::min(bounds.min, event->ts);
  bounds.max = std::max(bounds.max, event->ts + event->dur);
}

struct RestoredEntryMeta {
  Microseconds self_time = 0.0;
  int relative_level = 0;
};
using RestoredMetaMap =
    absl::flat_hash_map<const TraceEvent*, RestoredEntryMeta>;

// Orders events for flame-chart layout: ascending start time, descending
// duration, then phase rank (`kDurationEnd` < `kDurationBegin` < others) so
// closing and still-open split spans precede co-timestamped zero-duration
// complete events at chunk boundaries.
bool CompareTraceEventsForLayout(const TraceEvent* a, const TraceEvent* b) {
  if (a->ts != b->ts) return a->ts < b->ts;
  if (a->dur != b->dur) return a->dur > b->dur;
  auto phase_rank = [](Phase ph) -> int {
    if (ph == Phase::kDurationEnd) return 0;
    if (ph == Phase::kDurationBegin) return 1;
    return 2;
  };
  return phase_rank(a->ph) < phase_rank(b->ph);
}

// Reserves active columns of `CachedThreadTrack::entries` without allocating
// `entry_name_indices`, since cached tracks intern names in `entry_name_ids`.
void ReserveCachedEntries(FlameChartTimelineData& entries, size_t n) {
  entries.entry_levels.reserve(n);
  entries.entry_total_times.reserve(n);
  entries.entry_self_times.reserve(n);
  entries.entry_start_times.reserve(n);
  entries.entry_hlo_module_indices.reserve(n);
  entries.entry_hlo_op_indices.reserve(n);
  entries.entry_event_ids.reserve(n);
}

// Packs trace events for a thread track and appends them to data (inout).
// Updates max_level (inout) if any packed event exceeds it, and expands
// bounds (inout) to include the start and end timestamps of all appended
// events.
//
// Optional `proxy_fixed_levels` pins the leading `events` to pre-assigned
// rows without re-emitting them, keeping rows reserved across streamed slices
// while deducting child durations from enclosing spans.
void PopulateThreadTrackEvents(
    absl::Span<const TraceEvent* const> events, int start_level, int& max_level,
    FlameChartTimelineData& data, TimeBounds& bounds,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name,
    std::vector<CachedThreadTrack::OpenSpan>* open_spans_out = nullptr,
    absl::Span<const int> proxy_fixed_levels = {},
    std::vector<Microseconds>* proxy_self_times_out = nullptr,
    ProcessId* emitted_pid_out = nullptr,
    std::vector<ThreadId>* emitted_tids_out = nullptr,
    std::vector<uint8_t>* emitted_raw_arg_flags_out = nullptr,
    const RestoredMetaMap* restored_meta = nullptr,
    CachedThreadTrack* cached_name_target = nullptr) {
  if (events.empty()) return;

  const size_t num_proxies = proxy_fixed_levels.size();

  std::vector<const TraceEvent*> sorted_storage;
  absl::Span<const TraceEvent* const> sorted_events = events;
  if (num_proxies == 0) {
    for (size_t i = 0; i < events.size(); ++i) {
      if (events[i] == nullptr ||
          (i > 0 && events[i - 1] != nullptr &&
           CompareTraceEventsForLayout(events[i], events[i - 1]))) {
        sorted_storage.reserve(events.size());
        for (const TraceEvent* event : events) {
          if (event != nullptr) sorted_storage.push_back(event);
        }
        absl::c_sort(sorted_storage, CompareTraceEventsForLayout);
        sorted_events = sorted_storage;
        break;
      }
    }
  }

  const size_t n = sorted_events.size();
  if (n == 0) return;

  std::vector<Microseconds> self_times(n);
  std::vector<int> relative_levels(n);
  struct ParentStackEntry {
    size_t idx;
    Microseconds effective_end;
  };
  std::vector<ParentStackEntry> parent_stack;
  parent_stack.reserve(16);
  std::vector<Microseconds> row_end_times;
  row_end_times.reserve(16);
  // Reserve rows occupied by earlier-slice proxy spans so new rects do not
  // overlap them even when visited earlier. Still-open zero-duration boundary
  // proxies reserve their track until their continuation/closing event arrives,
  // capped by any enclosing closed ancestor proxy so orphaned spans never trap
  // later root events.
  const size_t proxy_limit = std::min(num_proxies, n);
  std::vector<Microseconds> proxy_effective_ends(proxy_limit);
  for (size_t p = 0; p < proxy_limit; ++p) {
    const int fixed_lvl = proxy_fixed_levels[p];
    if (fixed_lvl >= static_cast<int>(row_end_times.size())) {
      row_end_times.resize(fixed_lvl + 1,
                           std::numeric_limits<Microseconds>::lowest());
    }
    const TraceEvent* p_ev = sorted_events[p];
    Microseconds reserved_end = p_ev->ts + p_ev->dur;
    if (p_ev->ph == Phase::kDurationBegin && p_ev->dur == 0.0) {
      reserved_end = std::numeric_limits<Microseconds>::max();
      for (size_t q = 0; q < p; ++q) {
        if (proxy_fixed_levels[q] < fixed_lvl &&
            sorted_events[q]->ts <= p_ev->ts &&
            sorted_events[q]->ph != Phase::kDurationBegin &&
            proxy_effective_ends[q] >= p_ev->ts) {
          reserved_end = std::min(reserved_end, proxy_effective_ends[q]);
        }
      }
    }
    proxy_effective_ends[p] = reserved_end;
    row_end_times[fixed_lvl] = std::max(row_end_times[fixed_lvl], reserved_end);
  }

  const bool has_restored_meta =
      restored_meta != nullptr && !restored_meta->empty();
  std::vector<const RestoredEntryMeta*> entry_meta;
  std::vector<ptrdiff_t> nearest_restored_anc;
  if (has_restored_meta) {
    entry_meta.assign(n, nullptr);
    nearest_restored_anc.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
      if (const auto it = restored_meta->find(sorted_events[i]);
          it != restored_meta->end()) {
        entry_meta[i] = &it->second;
      }
    }
  }

  // Merge sorted proxies `[0, num_proxies)` and incoming events
  // `[num_proxies, n)` in chronological order.
  size_t proxy_cursor = 0;
  size_t event_cursor = proxy_limit;
  for (size_t step = 0; step < n; ++step) {
    const bool proxy_is_zero_dur_open =
        proxy_cursor < proxy_limit &&
        sorted_events[proxy_cursor]->ph == Phase::kDurationBegin &&
        sorted_events[proxy_cursor]->dur == 0.0;
    const bool take_proxy =
        proxy_cursor < proxy_limit &&
        (event_cursor == n ||
         (proxy_is_zero_dur_open
              ? sorted_events[proxy_cursor]->ts <=
                    sorted_events[event_cursor]->ts
              : !CompareTraceEventsForLayout(sorted_events[event_cursor],
                                             sorted_events[proxy_cursor])));
    const size_t i = take_proxy ? proxy_cursor++ : event_cursor++;
    const TraceEvent* ev = sorted_events[i];
    const Microseconds end_time = ev->ts + ev->dur;
    const RestoredEntryMeta* meta = has_restored_meta ? entry_meta[i] : nullptr;
    self_times[i] = meta != nullptr ? meta->self_time : ev->dur;

    std::optional<size_t> enclosing_idx;
    // Pop spans that do not enclose `ev` so crossing spans never hide enclosing
    // ancestors. Keep still-open `kDurationBegin` ancestors on the stack for
    // zero-duration boundary children (`ev->ts == p_end`) and keep still-open
    // zero-duration open spans enclosing up to their capped `effective_end`.
    while (!parent_stack.empty()) {
      const size_t p_idx = parent_stack.back().idx;
      const TraceEvent* p_ev = sorted_events[p_idx];
      const Microseconds p_start = p_ev->ts;
      const bool p_is_zero_dur_open =
          p_ev->ph == Phase::kDurationBegin && p_ev->dur == 0.0;
      const Microseconds p_end = parent_stack.back().effective_end;
      const bool ev_at_open_split_boundary =
          !p_is_zero_dur_open && p_ev->ph == Phase::kDurationBegin &&
          ev->ts <= p_end + kPicosecondRoundingToleranceUs &&
          end_time <= p_end + kPicosecondRoundingToleranceUs;
      if (ev->ts >= p_start && ((ev->ts < p_end && end_time <= p_end) ||
                                ev_at_open_split_boundary)) {
        enclosing_idx = p_idx;
        const RestoredEntryMeta* p_meta =
            has_restored_meta ? entry_meta[p_idx] : nullptr;
        if (p_meta == nullptr) {
          // Existing proxy durations were already deducted in earlier slices.
          // Keep proxy and zero-duration open-span `self_times` unclamped so
          // exact child durations carry forward via `unapplied_children_dur`.
          if (i >= num_proxies) {
            if (p_idx < num_proxies || p_is_zero_dur_open) {
              self_times[p_idx] -= ev->dur;
            } else {
              self_times[p_idx] = std::max(0.0, self_times[p_idx] - ev->dur);
            }
          }
          if (has_restored_meta && meta == nullptr) {
            nearest_restored_anc[i] = nearest_restored_anc[p_idx];
          }
        } else if (meta == nullptr) {
          nearest_restored_anc[i] = static_cast<ptrdiff_t>(p_idx);
        }
        break;
      }
      parent_stack.pop_back();
    }

    Microseconds effective_end =
        i < proxy_limit ? proxy_effective_ends[i] : end_time;
    if (i >= proxy_limit && ev->ph == Phase::kDurationBegin && ev->dur == 0.0) {
      effective_end = std::numeric_limits<Microseconds>::max();
      for (const ParentStackEntry& anc : parent_stack) {
        if (sorted_events[anc.idx]->ph != Phase::kDurationBegin) {
          effective_end = std::min(effective_end, anc.effective_end);
        }
      }
    }
    parent_stack.push_back({i, effective_end});

    int assigned_row = -1;
    if (i < num_proxies) {
      assigned_row = proxy_fixed_levels[i];
    } else {
      int min_row =
          enclosing_idx.has_value() ? (relative_levels[*enclosing_idx] + 1) : 0;
      if (meta != nullptr) {
        int parent_shift = 0;
        if (enclosing_idx.has_value() &&
            entry_meta[*enclosing_idx] != nullptr) {
          parent_shift =
              std::max(0, relative_levels[*enclosing_idx] -
                              entry_meta[*enclosing_idx]->relative_level);
        }
        min_row = std::max(min_row, meta->relative_level + parent_shift);
      }
      if (min_row > static_cast<int>(row_end_times.size())) {
        row_end_times.resize(min_row,
                             std::numeric_limits<Microseconds>::lowest());
      }
      for (size_t r = static_cast<size_t>(min_row); r < row_end_times.size();
           ++r) {
        if (row_end_times[r] <= ev->ts + kPicosecondRoundingToleranceUs) {
          assigned_row = static_cast<int>(r);
          break;
        }
      }
      if (assigned_row != -1) {
        row_end_times[assigned_row] = effective_end;
      } else {
        assigned_row = static_cast<int>(row_end_times.size());
        row_end_times.push_back(effective_end);
      }
    }
    relative_levels[i] = assigned_row;
  }

  if (has_restored_meta) {
    for (size_t i = 0; i < n; ++i) {
      if (entry_meta[i] == nullptr && nearest_restored_anc[i] >= 0) {
        const size_t anc = static_cast<size_t>(nearest_restored_anc[i]);
        const Microseconds child_dur =
            std::max<Microseconds>(0.0, self_times[i]);
        if (sorted_events[anc]->ph == Phase::kDurationBegin &&
            sorted_events[anc]->dur == 0.0) {
          self_times[anc] -= child_dur;
        } else {
          self_times[anc] = std::max(0.0, self_times[anc] - child_dur);
        }
      }
    }
  }

  if (proxy_self_times_out != nullptr) {
    proxy_self_times_out->assign(self_times.begin(),
                                 self_times.begin() + num_proxies);
  }
  if (n <= num_proxies) return;

  const ProcessId pid = sorted_events[num_proxies]->pid;
  if (emitted_pid_out != nullptr) *emitted_pid_out = pid;
  const TrackSpanSource module_src =
      ResolveTrackSpanSource(pid, trace_info.xla_modules_tids, trace_info);

  const size_t emit_count = n - num_proxies;
  const size_t new_total = data.entry_start_times.size() + emit_count;
  if (cached_name_target != nullptr) {
    ReserveCachedEntries(data, new_total);
    cached_name_target->entry_name_ids.reserve(new_total);
  } else {
    data.Reserve(new_total);
  }
  if (emitted_tids_out != nullptr) {
    emitted_tids_out->reserve(emitted_tids_out->size() + emit_count);
  }
  if (emitted_raw_arg_flags_out != nullptr) {
    emitted_raw_arg_flags_out->reserve(emitted_raw_arg_flags_out->size() +
                                       emit_count);
  }

  size_t module_cursor = 0;
  Microseconds last_module_lookup_ts =
      std::numeric_limits<Microseconds>::lowest();
  for (size_t i = num_proxies; i < n; ++i) {
    const int absolute_level = start_level + relative_levels[i];
    max_level = std::max(max_level, absolute_level);
    const size_t prev_size = data.entry_start_times.size();
    AppendEventToTimelineData(
        sorted_events[i], absolute_level, data, bounds, trace_info,
        thread_group_name, module_src, module_cursor, last_module_lookup_ts,
        std::max<Microseconds>(0.0, self_times[i]), cached_name_target);
    if (data.entry_start_times.size() > prev_size) {
      if (emitted_tids_out != nullptr) {
        emitted_tids_out->push_back(sorted_events[i]->tid);
      }
      if (emitted_raw_arg_flags_out != nullptr) {
        uint8_t flags = 0;
        if (sorted_events[i]->has_serial) {
          flags |= CachedThreadTrack::kRawArgHasUid;
        }
        if (!GetEventArg(sorted_events[i], kHloOp).empty()) {
          flags |= CachedThreadTrack::kRawArgHadHloOp;
        }
        if (!GetEventArg(sorted_events[i], kHloModule).empty()) {
          flags |= CachedThreadTrack::kRawArgHadHloModule;
        }
        emitted_raw_arg_flags_out->push_back(flags);
      }
      if (open_spans_out != nullptr &&
          sorted_events[i]->ph == Phase::kDurationBegin) {
        open_spans_out->push_back(CachedThreadTrack::OpenSpan{
            .entry_idx = prev_size,
            .start_ts = sorted_events[i]->ts,
            .current_end_ts = sorted_events[i]->ts + sorted_events[i]->dur,
            .unapplied_children_dur =
                std::max<Microseconds>(0.0, -self_times[i]),
            .relative_level = relative_levels[i],
        });
      }
    }
  }
}

void RebuildRightmostEntryByRow(CachedThreadTrack& cached) {
  cached.rightmost_entry_by_row.assign(
      cached.empty() ? 0 : static_cast<size_t>(cached.max_relative_level) + 1,
      std::numeric_limits<size_t>::max());
  for (size_t i = 0; i < cached.size(); ++i) {
    cached.rightmost_entry_by_row[cached.entries.entry_levels[i]] = i;
  }
}

void AppendToCachedThreadTrack(
    CachedThreadTrack& cached, absl::Span<const TraceEvent* const> events,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name,
    absl::Span<const int> proxy_fixed_levels = {},
    std::vector<Microseconds>* proxy_self_times_out = nullptr,
    const RestoredMetaMap* restored_meta = nullptr) {
  if (events.empty()) return;

  const size_t base_idx = cached.size();
  int max_relative_level = cached.max_relative_level;
  const size_t open_spans_base = cached.open_spans.size();
  ProcessId emitted_pid = 0;
  std::vector<ThreadId> emitted_tids;
  const auto swap_interners = [&]() {
    std::swap(trace_info.module_interner, cached.module_interner);
    std::swap(trace_info.op_interner, cached.op_interner);
  };
  swap_interners();
  PopulateThreadTrackEvents(
      events, /*start_level=*/0, max_relative_level, cached.entries,
      cached.bounds, trace_info, thread_group_name, &cached.open_spans,
      proxy_fixed_levels, proxy_self_times_out, &emitted_pid, &emitted_tids,
      &cached.raw_arg_flags, restored_meta, &cached);
  swap_interners();
  const size_t new_size = cached.size();
  if (new_size == base_idx) {
    return;
  }

  cached.max_relative_level = max_relative_level;
  if (base_idx == 0) {
    cached.pid = emitted_pid;
    cached.tid = emitted_tids.front();
  }
  bool has_per_entry_tids = !cached.entry_tids.empty();
  if (!has_per_entry_tids) {
    for (const ThreadId t : emitted_tids) {
      if (t != cached.tid) {
        cached.entry_tids.reserve(new_size);
        // Materializes `entry_tids` for all previous entries that used `tid`.
        cached.entry_tids.assign(base_idx, cached.tid);
        has_per_entry_tids = true;
        break;
      }
    }
  }
  if (has_per_entry_tids) {
    cached.entry_tids.insert(cached.entry_tids.end(), emitted_tids.begin(),
                             emitted_tids.end());
  }

  for (size_t s = open_spans_base; s < cached.open_spans.size(); ++s) {
    cached.open_spans[s].name_id =
        cached.entry_name_ids[cached.open_spans[s].entry_idx];
  }

  const size_t num_rows = static_cast<size_t>(cached.max_relative_level) + 1;
  if (cached.rightmost_entry_by_row.size() < num_rows) {
    cached.rightmost_entry_by_row.resize(num_rows,
                                         std::numeric_limits<size_t>::max());
  }
  cached.prefix_max_end_times.reserve(new_size);
  Microseconds running_max = cached.prefix_max_end_times.empty()
                                 ? std::numeric_limits<Microseconds>::lowest()
                                 : cached.prefix_max_end_times.back();
  for (size_t i = base_idx; i < new_size; ++i) {
    running_max =
        std::max(running_max, cached.entries.entry_start_times[i] +
                                  cached.entries.entry_total_times[i]);
    cached.prefix_max_end_times.push_back(running_max);
    cached.rightmost_entry_by_row[cached.entries.entry_levels[i]] = i;
  }
}

template <typename T>
void ResizeVector(std::vector<T>& vec, size_t new_size, bool shrink) {
  vec.resize(new_size);
  if (shrink && vec.capacity() > new_size * 2) {
    vec.shrink_to_fit();
  }
}

void ResizeCachedTrackArrays(CachedThreadTrack& cached, size_t new_size,
                             bool shrink) {
  FlameChartTimelineData& e = cached.entries;
  ResizeVector(e.entry_start_times, new_size, shrink);
  ResizeVector(e.entry_total_times, new_size, shrink);
  ResizeVector(e.entry_self_times, new_size, shrink);
  ResizeVector(e.entry_levels, new_size, shrink);
  ResizeVector(e.entry_event_ids, new_size, shrink);
  ResizeVector(e.entry_hlo_op_indices, new_size, shrink);
  ResizeVector(e.entry_hlo_module_indices, new_size, shrink);
  ResizeVector(cached.entry_name_ids, new_size, shrink);
  ResizeVector(cached.raw_arg_flags, new_size, shrink);
  if (!cached.entry_tids.empty()) {
    ResizeVector(cached.entry_tids, new_size, shrink);
  }
  ResizeVector(cached.prefix_max_end_times, new_size, shrink);
}

// Returns a comparator that orders entry indices in `entries` by start time
// ascending, breaking ties by total duration descending.
auto CompareEntriesByStartAscThenDurDesc(
    const FlameChartTimelineData& entries) {
  return [&entries](int idx_a, int idx_b) {
    return entries.entry_start_times[idx_a] != entries.entry_start_times[idx_b]
               ? entries.entry_start_times[idx_a] <
                     entries.entry_start_times[idx_b]
               : entries.entry_total_times[idx_a] >
                     entries.entry_total_times[idx_b];
  };
}

// Copies dense non-timing identity and attribute columns from `from_idx` to
// `to_idx` in `cached`, leaving timing, level, and sparse metadata maps
// unchanged (bulk compaction remaps sparse maps separately; single-entry
// relocation uses `RelocateSparseEntryMetadata`).
void CopyCachedTrackEntryMetadata(CachedThreadTrack& cached, size_t from_idx,
                                  size_t to_idx) {
  FlameChartTimelineData& entries = cached.entries;
  cached.entry_name_ids[to_idx] = cached.entry_name_ids[from_idx];
  entries.entry_event_ids[to_idx] = entries.entry_event_ids[from_idx];
  if (!cached.entry_tids.empty()) {
    cached.entry_tids[to_idx] = cached.entry_tids[from_idx];
  }
  entries.entry_hlo_op_indices[to_idx] = entries.entry_hlo_op_indices[from_idx];
  entries.entry_hlo_module_indices[to_idx] =
      entries.entry_hlo_module_indices[from_idx];
  cached.raw_arg_flags[to_idx] = cached.raw_arg_flags[from_idx];
}

template <typename Key, typename Value>
void MoveSparseMapEntry(absl::flat_hash_map<Key, Value>& map, Key from,
                        Key to) {
  const auto it = map.find(from);
  if (it != map.end()) {
    Value val = std::move(it->second);
    map.erase(it);
    map.insert_or_assign(to, std::move(val));
  } else if (!map.empty()) {
    map.erase(to);
  }
}

// Moves hash-map sparse per-entry metadata from `from_idx` to `to_idx` in
// `entries`, clearing any stale sparse metadata previously stored at `to_idx`.
// `sparse_entry_group_ids` is relocated in bulk during compaction; coalesced
// bursts drop UIDs instead of relocating them.
void RelocateSparseEntryMetadata(FlameChartTimelineData& entries,
                                 size_t from_idx, size_t to_idx) {
  MoveSparseMapEntry(entries.flow_ids_by_event_index,
                     static_cast<int>(from_idx), static_cast<int>(to_idx));
  MoveSparseMapEntry(entries.sparse_entry_args, from_idx, to_idx);
}

struct SortedLevelSpans {
  // Entry indices sorted by `entry_start_times` ascending (ties broken by
  // `entry_total_times` descending).
  std::vector<int> indices;
  // Parallel to `indices`: entry index among `indices[0..i]` with the maximum
  // end timestamp (`entry_start_times + entry_total_times`).
  std::vector<int> prefix_max_end_indices;
};

void RebuildPrefixMaxEndIndices(const FlameChartTimelineData& entries,
                                SortedLevelSpans& spans) {
  spans.prefix_max_end_indices.resize(spans.indices.size());
  Microseconds max_end = std::numeric_limits<Microseconds>::lowest();
  int max_idx = -1;
  for (size_t i = 0; i < spans.indices.size(); ++i) {
    const int idx = spans.indices[i];
    const Microseconds end =
        entries.entry_start_times[idx] + entries.entry_total_times[idx];
    if (max_idx < 0 || end >= max_end) {
      max_end = end;
      max_idx = idx;
    }
    spans.prefix_max_end_indices[i] = max_idx;
  }
}

// Returns true if an ancestor span with `parent_start <= start` and end
// timestamp `parent_end` encloses `[start, end]` within picosecond rounding
// tolerance. Requiring `parent_end > mid` prevents a preceding adjacent
// ancestor from matching via `kPicosecondRoundingToleranceUs` when
// `[start, end]` is sub-picosecond wide (or zero-duration).
bool EndCoversSpan(Microseconds parent_end, Microseconds start,
                   Microseconds end) {
  const Microseconds mid = start + (end - start) * 0.5;
  return parent_end > mid && parent_end + kPicosecondRoundingToleranceUs >= end;
}

// Snapshots `(start, prefix_max_end)` pairs across all pre-compaction spans on
// a level (`kept_indices` and `unkept_indices`, both sorted by `cmp_idx`)
// before coalescing mutates `entry_total_times`.
template <typename Compare>
std::vector<std::pair<Microseconds, Microseconds>>
BuildPreCompactionStartMaxEnds(const FlameChartTimelineData& entries,
                               absl::Span<const int> kept_indices,
                               absl::Span<const int> unkept_indices,
                               Compare cmp_idx) {
  std::vector<std::pair<Microseconds, Microseconds>> out;
  out.reserve(kept_indices.size() + unkept_indices.size());
  Microseconds max_end = std::numeric_limits<Microseconds>::lowest();
  auto append_idx = [&](int idx) {
    const Microseconds start = entries.entry_start_times[idx];
    max_end = std::max(max_end, start + entries.entry_total_times[idx]);
    out.emplace_back(start, max_end);
  };
  size_t i = 0;
  size_t j = 0;
  while (i < kept_indices.size() && j < unkept_indices.size()) {
    if (cmp_idx(unkept_indices[j], kept_indices[i])) {
      append_idx(unkept_indices[j++]);
    } else {
      append_idx(kept_indices[i++]);
    }
  }
  while (i < kept_indices.size()) append_idx(kept_indices[i++]);
  while (j < unkept_indices.size()) append_idx(unkept_indices[j++]);
  return out;
}

bool IsEnclosedByStartMaxEnds(
    absl::Span<const std::pair<Microseconds, Microseconds>> start_max_ends,
    Microseconds start, Microseconds end) {
  auto it = absl::c_upper_bound(
      start_max_ends, start,
      [](Microseconds ts, const std::pair<Microseconds, Microseconds>& p) {
        return ts < p.first;
      });
  if (it == start_max_ends.begin()) return false;
  return EndCoversSpan(std::prev(it)->second, start, end);
}

bool IsEnclosedByKeptSpans(const FlameChartTimelineData& entries,
                           const SortedLevelSpans& kept, Microseconds start,
                           Microseconds end) {
  auto it =
      absl::c_upper_bound(kept.indices, start, [&](Microseconds ts, int idx) {
        return ts < entries.entry_start_times[idx];
      });
  if (it == kept.indices.begin()) return false;
  const size_t pos = static_cast<size_t>(it - kept.indices.begin() - 1);
  const int max_idx = kept.prefix_max_end_indices[pos];
  const Microseconds max_end =
      entries.entry_start_times[max_idx] + entries.entry_total_times[max_idx];
  return EndCoversSpan(max_end, start, end);
}

struct CoalesceBounds {
  Microseconds min_ts = std::numeric_limits<Microseconds>::lowest();
  Microseconds max_ts = std::numeric_limits<Microseconds>::max();
};

// Computes the `[min_ts, max_ts]` interval within which a span
// `[best_start, best_end]` (`best_end > best_start`) may coalesce without
// crossing any kept ancestor or same-level span in `kept_by_level`.
//
// Preconditions: `kept_by_level` is non-empty; `0 .. kept_by_level.size() - 2`
// are ancestor levels and `kept_by_level.back()` is the current level, with
// each `SortedLevelSpans` sorted by `entry_start_times` ascending and paired
// with running `prefix_max_end_indices`.
CoalesceBounds ComputeCoalesceBounds(
    const FlameChartTimelineData& entries,
    absl::Span<const SortedLevelSpans> kept_by_level, Microseconds best_start,
    Microseconds best_end) {
  CoalesceBounds bounds;
  for (size_t lvl_idx = 0; lvl_idx < kept_by_level.size(); ++lvl_idx) {
    const SortedLevelSpans& kept = kept_by_level[lvl_idx];
    const bool is_ancestor_level = (lvl_idx + 1 < kept_by_level.size());
    auto apply_prev_span = [&](int prev_idx) {
      const Microseconds p_start = entries.entry_start_times[prev_idx];
      const Microseconds p_end = p_start + entries.entry_total_times[prev_idx];
      if (is_ancestor_level && EndCoversSpan(p_end, best_start, best_end)) {
        bounds.min_ts = std::max(bounds.min_ts, p_start);
        bounds.max_ts = std::min(bounds.max_ts, p_end);
      } else {
        bounds.min_ts = std::max(bounds.min_ts, std::min(p_end, best_start));
      }
    };
    auto it = absl::c_upper_bound(kept.indices, best_start,
                                  [&](Microseconds ts, int idx) {
                                    return ts < entries.entry_start_times[idx];
                                  });
    if (it != kept.indices.begin()) {
      const size_t pos = static_cast<size_t>(it - kept.indices.begin() - 1);
      const int prev_idx = kept.indices[pos];
      apply_prev_span(prev_idx);
      const int max_end_idx = kept.prefix_max_end_indices[pos];
      if (max_end_idx != prev_idx) {
        apply_prev_span(max_end_idx);
      }
    }
    if (it != kept.indices.end()) {
      bounds.max_ts = std::min(
          bounds.max_ts, std::max(entries.entry_start_times[*it], best_end));
    }
  }
  return bounds;
}

// Deferred group_id relocation recorded when burst coalescing reuses `kept_idx`
// for the representative span `source_idx` (`kept_idx != source_idx`).
struct GroupIdRelocation {
  uint32_t kept_idx;
  uint32_t source_idx;
};

// Rebuilds `existing` into compacted entry indices using `old_to_new` (where
// kept index `i` stores `new_idx >= 0` and dropped index `i` stores
// `~kept_before(i) < 0`), resolving deferred `kept_idx <- source_idx`
// relocations in O(R + K log R) worst-case via `AppendRange` and a same-run
// fast path. `sorted_relocations` must already be sorted by `kept_idx`
// ascending.
GroupIdRuns RemapGroupIdRunsAfterCompaction(
    const GroupIdRuns& existing, absl::Span<const int32_t> old_to_new,
    size_t new_n, absl::Span<const GroupIdRelocation> sorted_relocations) {
  if (existing.empty()) return {};
  const size_t n = old_to_new.size();
  GroupIdRuns remapped;
  const auto kept_before = [&](size_t idx) -> size_t {
    if (idx >= n) return new_n;
    const int32_t mapped = old_to_new[idx];
    return static_cast<size_t>(mapped >= 0 ? mapped : ~mapped);
  };
  const auto emit_relocated = [&](const GroupIdRelocation& reloc) {
    if (reloc.kept_idx >= n || old_to_new[reloc.kept_idx] < 0) {
      return;
    }
    if (const std::optional<int64_t> group_id = existing.Find(reloc.source_idx);
        group_id.has_value()) {
      remapped.Append(static_cast<size_t>(old_to_new[reloc.kept_idx]),
                      *group_id);
    }
  };

  size_t reloc_idx = 0;
  for (const GroupIdRuns::Run& run : existing.runs()) {
    if (run.begin >= n) break;
    const size_t end_i = std::min<size_t>(run.end, n);
    while (reloc_idx < sorted_relocations.size() &&
           sorted_relocations[reloc_idx].kept_idx < run.begin) {
      emit_relocated(sorted_relocations[reloc_idx]);
      ++reloc_idx;
    }
    size_t seg_begin = run.begin;
    while (reloc_idx < sorted_relocations.size() &&
           sorted_relocations[reloc_idx].kept_idx < end_i) {
      const GroupIdRelocation& reloc = sorted_relocations[reloc_idx];
      ++reloc_idx;
      if (reloc.kept_idx < seg_begin) continue;
      // Same-run fast path: when `source_idx` lies in the same run, the
      // relocated entry keeps `run.group_id` with no lookup and no split.
      if (reloc.source_idx >= run.begin && reloc.source_idx < run.end) {
        continue;
      }
      const size_t new_begin = kept_before(seg_begin);
      const size_t new_cut = kept_before(reloc.kept_idx);
      if (new_begin < new_cut) {
        remapped.AppendRange(new_begin, new_cut, run.group_id);
      }
      emit_relocated(reloc);
      seg_begin = static_cast<size_t>(reloc.kept_idx) + 1;
    }
    if (seg_begin < end_i) {
      const size_t new_begin = kept_before(seg_begin);
      const size_t new_end = kept_before(end_i);
      if (new_begin < new_end) {
        remapped.AppendRange(new_begin, new_end, run.group_id);
      }
    }
  }
  while (reloc_idx < sorted_relocations.size()) {
    emit_relocated(sorted_relocations[reloc_idx]);
    ++reloc_idx;
  }
  return remapped;
}

// Rebuilds `existing` into compacted entry indices using `old_to_new`, dropping
// entries whose `kRawArgHasUid` flag was cleared by burst coalescing.
SparseUidColumn RemapSparseUidColumnAfterCompaction(
    const SparseUidColumn& existing, absl::Span<const int32_t> old_to_new,
    absl::Span<const uint8_t> compacted_raw_arg_flags) {
  const absl::Span<const uint32_t> old_indices = existing.indices();
  const absl::Span<const uint32_t> old_uids = existing.uids();
  SparseUidColumn remapped;
  for (size_t i = 0; i < old_indices.size(); ++i) {
    const uint32_t old_idx = old_indices[i];
    if (old_idx < old_to_new.size() && old_to_new[old_idx] >= 0) {
      const uint32_t new_idx = static_cast<uint32_t>(old_to_new[old_idx]);
      if ((compacted_raw_arg_flags[new_idx] &
           CachedThreadTrack::kRawArgHasUid) != 0) {
        remapped.Append(new_idx, old_uids[i]);
      }
    }
  }
  return remapped;
}

// Selects the longest-duration span in `[sub_start, sub_end)` (`sub_start <
// sub_end`) and coalesces contiguous positive-duration spans around it into one
// envelope bounded by `kept_by_level` and `max_coalesce_gap`. Appends any
// deferred `sparse_entry_group_ids` relocation to `group_id_relocations` and
// returns the kept entry index in `cached.entries`.
int CoalesceBurstInSubBucket(
    CachedThreadTrack& cached, absl::Span<const int> level_vec,
    size_t sub_start, size_t sub_end, Microseconds max_coalesce_gap,
    absl::Span<const SortedLevelSpans> kept_by_level,
    std::vector<GroupIdRelocation>& group_id_relocations) {
  FlameChartTimelineData& entries = cached.entries;
  auto child_time_of = [&](int idx) {
    return std::max<Microseconds>(
        0.0, entries.entry_total_times[idx] - entries.entry_self_times[idx]);
  };
  auto can_bridge_gap = [max_coalesce_gap](Microseconds gap) {
    return gap >= -kPicosecondRoundingToleranceUs && gap <= max_coalesce_gap;
  };
  size_t best_pos = sub_start;
  Microseconds best_dur = entries.entry_total_times[level_vec[sub_start]];
  for (size_t pos = sub_start + 1; pos < sub_end; ++pos) {
    const Microseconds dur = entries.entry_total_times[level_vec[pos]];
    if (dur > best_dur) {
      best_dur = dur;
      best_pos = pos;
    }
  }
  const int best_idx = level_vec[best_pos];
  if (sub_end - sub_start <= 1 || best_dur <= 0.0) {
    return best_idx;
  }

  const Microseconds best_start = entries.entry_start_times[best_idx];
  const Microseconds best_end = best_start + best_dur;
  const CoalesceBounds bounds =
      ComputeCoalesceBounds(entries, kept_by_level, best_start, best_end);
  Microseconds burst_start = best_start;
  Microseconds burst_end = best_end;
  Microseconds child_time = child_time_of(best_idx);
  size_t first_pos = best_pos;
  bool coalesced = false;
  for (size_t pos = best_pos; pos > sub_start; --pos) {
    const int cand = level_vec[pos - 1];
    const Microseconds c_start = entries.entry_start_times[cand];
    const Microseconds c_end = c_start + entries.entry_total_times[cand];
    if (entries.entry_total_times[cand] <= 0.0 || c_start < bounds.min_ts ||
        c_start >= burst_start || !can_bridge_gap(burst_start - c_end)) {
      break;
    }
    burst_start = c_start;
    child_time += child_time_of(cand);
    first_pos = pos - 1;
    coalesced = true;
  }
  for (size_t pos = best_pos + 1; pos < sub_end; ++pos) {
    const int cand = level_vec[pos];
    const Microseconds c_start = entries.entry_start_times[cand];
    const Microseconds c_end = c_start + entries.entry_total_times[cand];
    if (entries.entry_total_times[cand] <= 0.0 ||
        c_end > bounds.max_ts + kPicosecondRoundingToleranceUs ||
        c_end <= burst_end || !can_bridge_gap(c_start - burst_end)) {
      break;
    }
    burst_end = std::min(c_end, bounds.max_ts);
    child_time += child_time_of(cand);
    coalesced = true;
  }
  Microseconds max_end = bounds.max_ts;
  if (sub_end < level_vec.size()) {
    const Microseconds next_sub_start =
        entries.entry_start_times[level_vec[sub_end]];
    // Skip clamping when `burst_end` already extends past `next_sub_start` so
    // an incremental `Phase::kDurationBegin` span that later closed past an
    // earlier-placed span on the same level is not truncated.
    if (burst_end <= next_sub_start + kPicosecondRoundingToleranceUs) {
      max_end = std::min(max_end, next_sub_start);
    }
  }
  burst_end = std::max(burst_start, std::min(burst_end, max_end));
  if (!coalesced && burst_end == best_end) {
    return best_idx;
  }
  // Reuse `level_vec[first_pos]` (at `burst_start`) to preserve sort order.
  const int kept_idx = level_vec[first_pos];
  const Microseconds coalesced_dur = burst_end - burst_start;
  if (kept_idx != best_idx) {
    CopyCachedTrackEntryMetadata(cached, best_idx, kept_idx);
    RelocateSparseEntryMetadata(entries, best_idx, kept_idx);
    if (!entries.sparse_entry_group_ids.empty()) {
      group_id_relocations.push_back(
          {.kept_idx = static_cast<uint32_t>(kept_idx),
           .source_idx = static_cast<uint32_t>(best_idx)});
    }
  }
  if (coalesced) {
    cached.raw_arg_flags[kept_idx] &= ~CachedThreadTrack::kRawArgHasUid;
    if (const auto it =
            entries.sparse_entry_args.find(static_cast<size_t>(kept_idx));
        it != entries.sparse_entry_args.end()) {
      it->second.erase("uid");
      if (it->second.empty()) {
        entries.sparse_entry_args.erase(it);
      }
    }
  }
  entries.entry_total_times[kept_idx] = coalesced_dur;
  entries.entry_self_times[kept_idx] =
      std::max<Microseconds>(0.0, coalesced_dur - child_time);
  return kept_idx;
}

// Distributes `level_budget` across non-empty time regions of `level_vec` so
// idle gaps do not waste budget, and marks one coalesced representative span
// per sub-bucket in `keep`.
//
// Preconditions: `level_vec` is sorted by `entry_start_times` ascending and
// `1 <= level_budget < level_vec.size()`.
void SelectAndCoalesceLevelSpans(
    CachedThreadTrack& cached, absl::Span<const int> level_vec,
    size_t level_budget, absl::Span<const SortedLevelSpans> kept_by_level,
    std::vector<uint8_t>& keep,
    std::vector<GroupIdRelocation>& group_id_relocations) {
  FlameChartTimelineData& entries = cached.entries;
  const Microseconds min_ts = entries.entry_start_times[level_vec.front()];
  const Microseconds max_start_ts = entries.entry_start_times[level_vec.back()];
  const Microseconds bucket_width =
      max_start_ts > min_ts
          ? (max_start_ts - min_ts) / static_cast<double>(level_budget)
          : 0.0;
  auto bucket_of = [&](int idx) -> size_t {
    return bucket_width > 0.0
               ? std::min<size_t>(
                     level_budget - 1,
                     static_cast<size_t>(std::max(
                         0.0, (entries.entry_start_times[idx] - min_ts) /
                                  bucket_width)))
               : 0;
  };
  std::vector<std::pair<size_t, size_t>> bucket_ranges;
  for (size_t pos = 0; pos < level_vec.size();) {
    const size_t b = bucket_of(level_vec[pos]);
    size_t end_pos = pos + 1;
    while (end_pos < level_vec.size() && bucket_of(level_vec[end_pos]) == b) {
      ++end_pos;
    }
    bucket_ranges.emplace_back(pos, end_pos);
    pos = end_pos;
  }
  const size_t num_buckets = bucket_ranges.size();
  const size_t extra_budget = level_budget - num_buckets;
  const size_t total_excess = level_vec.size() - num_buckets;
  // Cumulative Bresenham rounding allocates `extra_budget` proportionally to
  // each bucket's excess events so sub-bucket counts sum to `level_budget`.
  size_t cum_excess = 0;
  for (const auto& [b_start, b_end] : bucket_ranges) {
    const size_t bucket_event_count = b_end - b_start;
    const size_t next_cum_excess = cum_excess + (bucket_event_count - 1);
    const size_t sub_bucket_count =
        1 +
        (static_cast<uint64_t>(next_cum_excess) * extra_budget) / total_excess -
        (static_cast<uint64_t>(cum_excess) * extra_budget) / total_excess;
    cum_excess = next_cum_excess;
    const Microseconds max_coalesce_gap =
        std::max<Microseconds>(1.0, (bucket_width / sub_bucket_count) * 0.5);
    for (size_t s = 0; s < sub_bucket_count; ++s) {
      const size_t sub_start =
          b_start +
          static_cast<size_t>((static_cast<uint64_t>(s) * bucket_event_count) /
                              sub_bucket_count);
      const size_t sub_end =
          b_start + static_cast<size_t>(
                        (static_cast<uint64_t>(s + 1) * bucket_event_count) /
                        sub_bucket_count);
      const int kept_idx = CoalesceBurstInSubBucket(
          cached, level_vec, sub_start, sub_end, max_coalesce_gap,
          kept_by_level, group_id_relocations);
      keep[kept_idx] = 1;
    }
  }
}

// Removes the entries of `cached` whose `keep` flag is 0, keeping the order of
// the others and remapping all per-entry columns, `open_spans` (from which the
// removed entries must already be gone), names, interned HLO tables and sparse
// metadata. `group_id_relocations` holds the deferred
// `sparse_entry_group_ids` relocations of kept entries, and is sorted. Returns
// false, without changes, if every entry is kept.
bool EraseUnkeptCachedTrackEntries(
    CachedThreadTrack& cached, absl::Span<const uint8_t> keep,
    std::vector<GroupIdRelocation>& group_id_relocations,
    bool shrink = true) {
  FlameChartTimelineData& entries = cached.entries;
  const size_t n = cached.size();
  // Kept entries store `new_idx >= 0`; dropped entries store `~kept_before < 0`
  // so `RemapGroupIdRunsAfterCompaction` maps run intervals in O(1).
  std::vector<int32_t> old_to_new(n);
  size_t out_idx = 0;
  Microseconds running_max = std::numeric_limits<Microseconds>::lowest();
  for (size_t i = 0; i < n; ++i) {
    if (!keep[i]) {
      old_to_new[i] = ~static_cast<int32_t>(out_idx);
      continue;
    }
    old_to_new[i] = static_cast<int32_t>(out_idx);
    if (out_idx != i) {
      entries.entry_start_times[out_idx] = entries.entry_start_times[i];
      entries.entry_total_times[out_idx] = entries.entry_total_times[i];
      entries.entry_self_times[out_idx] = entries.entry_self_times[i];
      entries.entry_levels[out_idx] = entries.entry_levels[i];
      CopyCachedTrackEntryMetadata(cached, i, out_idx);
    }
    running_max = std::max(running_max, entries.entry_start_times[out_idx] +
                                            entries.entry_total_times[out_idx]);
    cached.prefix_max_end_times[out_idx] = running_max;
    ++out_idx;
  }

  if (out_idx == n) return false;

  ResizeCachedTrackArrays(cached, out_idx, shrink);

  for (auto& open_span : cached.open_spans) {
    if (open_span.entry_idx < n && old_to_new[open_span.entry_idx] >= 0) {
      open_span.entry_idx =
          static_cast<size_t>(old_to_new[open_span.entry_idx]);
    }
  }
  cached.retired_open_spans.erase(
      std::remove_if(cached.retired_open_spans.begin(),
                     cached.retired_open_spans.end(),
                     [&](CachedThreadTrack::OpenSpan& retired_span) {
                       if (retired_span.entry_idx >= n ||
                           old_to_new[retired_span.entry_idx] < 0) {
                         return true;
                       }
                       retired_span.entry_idx = static_cast<size_t>(
                           old_to_new[retired_span.entry_idx]);
                       return false;
                     }),
      cached.retired_open_spans.end());

  constexpr uint32_t kUnusedName = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> name_remap(cached.unique_names.size(), kUnusedName);
  size_t surviving_unique_names = 0;
  auto mark_used_name = [&](uint32_t name_id) {
    if (name_id < name_remap.size() && name_remap[name_id] == kUnusedName) {
      name_remap[name_id] = 1;
      ++surviving_unique_names;
    }
  };
  for (const uint32_t name_id : cached.entry_name_ids) {
    mark_used_name(name_id);
  }
  for (const auto& open_span : cached.open_spans) {
    mark_used_name(open_span.name_id);
  }
  for (const auto& retired_span : cached.retired_open_spans) {
    mark_used_name(retired_span.name_id);
  }
  if (surviving_unique_names < cached.unique_names.size()) {
    absl::c_fill(name_remap, kUnusedName);
    std::vector<std::string> compacted_names;
    compacted_names.reserve(surviving_unique_names);
    cached.name_to_id.clear();
    cached.name_to_id.reserve(surviving_unique_names);
    auto remap_name_id = [&](uint32_t& name_id) {
      if (name_id >= name_remap.size()) return;
      uint32_t& mapped = name_remap[name_id];
      if (mapped == kUnusedName) {
        mapped = static_cast<uint32_t>(compacted_names.size());
        compacted_names.push_back(std::move(cached.unique_names[name_id]));
        cached.name_to_id.emplace(compacted_names.back(), mapped);
      }
      name_id = mapped;
    };
    for (uint32_t& name_id : cached.entry_name_ids) {
      remap_name_id(name_id);
    }
    for (auto& open_span : cached.open_spans) {
      remap_name_id(open_span.name_id);
    }
    for (auto& retired_span : cached.retired_open_spans) {
      remap_name_id(retired_span.name_id);
    }
    cached.unique_names = std::move(compacted_names);
  }

  auto compact_table_interner = [](TableInterner& interner,
                                   std::vector<uint32_t>& indices) {
    const absl::Span<const std::string> pool = interner.pool();
    if (pool.size() <= 1) return;
    constexpr uint32_t kUnusedId = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> remap(pool.size(), kUnusedId);
    remap[0] = 0;
    size_t surviving = 1;
    for (const uint32_t id : indices) {
      if (remap[id] == kUnusedId) {
        remap[id] = 1;
        ++surviving;
      }
    }
    if (surviving >= pool.size()) return;

    std::vector<std::string> old_pool = interner.TakePool();
    absl::c_fill(remap, kUnusedId);
    remap[0] = 0;
    std::vector<std::string> new_pool;
    new_pool.reserve(surviving);
    new_pool.emplace_back("");
    for (uint32_t& id : indices) {
      uint32_t& mapped = remap[id];
      if (mapped == kUnusedId) {
        mapped = static_cast<uint32_t>(new_pool.size());
        new_pool.push_back(std::move(old_pool[id]));
      }
      id = mapped;
    }
    interner.SetInitialPool(std::move(new_pool));
  };
  compact_table_interner(cached.op_interner, entries.entry_hlo_op_indices);
  compact_table_interner(cached.module_interner,
                         entries.entry_hlo_module_indices);

  auto remap_sparse_map = [&](auto& sparse_map) {
    if (sparse_map.empty()) return;
    using Map = std::decay_t<decltype(sparse_map)>;
    using Key = typename Map::key_type;
    size_t surviving = 0;
    for (const auto& [old_i, val] : sparse_map) {
      if (old_to_new[old_i] >= 0) {
        ++surviving;
      }
    }
    if (surviving == 0) {
      Map().swap(sparse_map);
      return;
    }
    Map remapped;
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    remapped.reserve(surviving);
    for (auto& [old_i, val] : sparse_map) {
      if (old_to_new[old_i] >= 0) {
        remapped[static_cast<Key>(old_to_new[old_i])] = std::move(val);
      }
    }
    sparse_map = std::move(remapped);
  };
  remap_sparse_map(entries.flow_ids_by_event_index);
  remap_sparse_map(entries.sparse_entry_args);
  RebuildRightmostEntryByRow(cached);

  if (!group_id_relocations.empty()) {
    absl::c_sort(group_id_relocations,
                 [](const GroupIdRelocation& a, const GroupIdRelocation& b) {
                   return a.kept_idx < b.kept_idx;
                 });
  }
  if (!entries.non_zero_uids_by_event_index.empty()) {
    entries.non_zero_uids_by_event_index = RemapSparseUidColumnAfterCompaction(
        entries.non_zero_uids_by_event_index, old_to_new, cached.raw_arg_flags);
  }
  if (!entries.sparse_entry_group_ids.empty()) {
    entries.sparse_entry_group_ids = RemapGroupIdRunsAfterCompaction(
        entries.sparse_entry_group_ids, old_to_new, out_idx,
        group_id_relocations);
  }
  if (!entries.serial_present_runs.empty()) {
    IndexRuns remapped;
    for (size_t i = 0; i < cached.raw_arg_flags.size(); ++i) {
      if ((cached.raw_arg_flags[i] & CachedThreadTrack::kRawArgHasUid) != 0) {
        remapped.Append(i, 1);
      }
    }
    entries.serial_present_runs = std::move(remapped);
  }

  return true;
}

// Compacts `cached` in-place when its event count exceeds `max_cached_events`,
// reducing the track toward `target_compacted_events` while always preserving
// active `open_spans`, pinned events, and the most recent `tail_keep_count`
// events (plus active ancestors). Returns true if any entries were dropped.
bool CompactCachedThreadTrackIfNeeded(
    CachedThreadTrack& cached,
    size_t max_cached_events = kDefaultMaxTrackEvents,
    size_t target_compacted_events = kDefaultTargetTrackEvents,
    size_t tail_keep_count = kDefaultTailKeepEvents,
    const absl::flat_hash_set<EventId>* pinned_event_ids = nullptr) {
  const size_t n = cached.size();
  if (n <= max_cached_events) return false;

  FlameChartTimelineData& entries = cached.entries;
  std::vector<uint8_t> keep(n, 0);
  // Always preserve open and retired open spans, pinned events, ancestors
  // active at the last event's start time, and the recent tail at full
  // resolution so burst coalescing cannot overwrite or alias them.
  for (const auto& open_span : cached.open_spans) {
    if (open_span.entry_idx < n) keep[open_span.entry_idx] = 1;
  }
  for (const auto& retired_span : cached.retired_open_spans) {
    if (retired_span.entry_idx < n) keep[retired_span.entry_idx] = 1;
  }
  if (pinned_event_ids != nullptr && !pinned_event_ids->empty()) {
    for (size_t i = 0; i < n; ++i) {
      if (pinned_event_ids->contains(entries.entry_event_ids[i])) keep[i] = 1;
    }
  }
  const Microseconds last_start_ts = entries.entry_start_times.back();
  const size_t tail_start = n > tail_keep_count ? (n - tail_keep_count) : 0;
  for (size_t i = 0; i < n; ++i) {
    if (i >= tail_start ||
        entries.entry_start_times[i] + entries.entry_total_times[i] >
            last_start_ts) {
      keep[i] = 1;
    }
  }

  size_t already_kept = 0;
  const size_t num_levels = static_cast<size_t>(cached.max_relative_level) + 1;
  std::vector<std::vector<int>> events_by_level(num_levels);
  std::vector<SortedLevelSpans> kept_by_level(num_levels);
  for (size_t i = 0; i < n; ++i) {
    const int lvl = entries.entry_levels[i];
    if (keep[i]) {
      ++already_kept;
      kept_by_level[lvl].indices.push_back(static_cast<int>(i));
      continue;
    }
    events_by_level[lvl].push_back(static_cast<int>(i));
  }
  const size_t unkept_count = n - already_kept;
  if (unkept_count == 0) return false;
  const auto cmp_idx = CompareEntriesByStartAscThenDurDesc(entries);

  const size_t head_budget = target_compacted_events > already_kept
                                 ? (target_compacted_events - already_kept)
                                 : 0;
  const size_t non_empty_levels = std::max<size_t>(
      1, static_cast<size_t>(absl::c_count_if(
             events_by_level,
             [](const std::vector<int>& v) { return !v.empty(); })));
  const size_t per_level_cap = head_budget / non_empty_levels;
  const size_t min_level_threshold =
      std::min(kMinLevelCompactionThreshold, per_level_cap / 2);
  const size_t min_level_budget =
      std::min(kMinLevelBudget, std::max<size_t>(1, per_level_cap / 2));
  size_t remaining_budget = head_budget;
  size_t remaining_unkept = unkept_count;
  std::vector<std::pair<Microseconds, Microseconds>> pre_parent_spans;
  std::vector<GroupIdRelocation> group_id_relocations;
  for (size_t lvl = 0; lvl < num_levels; ++lvl) {
    std::vector<int>& level_vec = events_by_level[lvl];
    SortedLevelSpans& kept_spans = kept_by_level[lvl];
    if (!absl::c_is_sorted(kept_spans.indices, cmp_idx)) {
      absl::c_stable_sort(kept_spans.indices, cmp_idx);
    }
    RebuildPrefixMaxEndIndices(entries, kept_spans);
    if (!absl::c_is_sorted(level_vec, cmp_idx)) {
      absl::c_stable_sort(level_vec, cmp_idx);
    }
    std::vector<std::pair<Microseconds, Microseconds>> next_pre_parent_spans;
    if (lvl + 1 < num_levels) {
      next_pre_parent_spans = BuildPreCompactionStartMaxEnds(
          entries, kept_spans.indices, level_vec, cmp_idx);
    }
    if (lvl > 0 && !level_vec.empty()) {
      // Drop unkept child spans whose enclosing `lvl - 1` parent was dropped,
      // while preserving staggered spans never enclosed by a `lvl - 1` span.
      const size_t prev_unkept = level_vec.size();
      const SortedLevelSpans& parent_kept = kept_by_level[lvl - 1];
      level_vec.erase(
          std::remove_if(
              level_vec.begin(), level_vec.end(),
              [&](int idx) {
                const Microseconds s = entries.entry_start_times[idx];
                const Microseconds e = s + entries.entry_total_times[idx];
                return IsEnclosedByStartMaxEnds(pre_parent_spans, s, e) &&
                       !IsEnclosedByKeptSpans(entries, parent_kept, s, e);
              }),
          level_vec.end());
      remaining_unkept -=
          std::min(remaining_unkept, prev_unkept - level_vec.size());
    }
    pre_parent_spans = std::move(next_pre_parent_spans);
    if (level_vec.empty()) continue;

    const size_t level_budget =
        level_vec.size() <= min_level_threshold
            ? level_vec.size()
            : std::max<size_t>(
                  min_level_budget,
                  static_cast<size_t>(static_cast<uint64_t>(remaining_budget) *
                                      level_vec.size() /
                                      std::max<size_t>(1, remaining_unkept)));
    remaining_budget -= std::min(remaining_budget, level_budget);
    remaining_unkept -= std::min(remaining_unkept, level_vec.size());
    if (level_vec.size() <= level_budget) {
      for (const int idx : level_vec) keep[idx] = 1;
    } else {
      SelectAndCoalesceLevelSpans(
          cached, level_vec, level_budget,
          absl::MakeConstSpan(kept_by_level).subspan(0, lvl + 1), keep,
          group_id_relocations);
    }
    if (lvl + 1 < num_levels) {
      for (const int idx : level_vec) {
        if (keep[idx]) kept_spans.indices.push_back(idx);
      }
      absl::c_stable_sort(kept_spans.indices, cmp_idx);
      RebuildPrefixMaxEndIndices(entries, kept_spans);
    }
  }

  if (!EraseUnkeptCachedTrackEntries(cached, keep, group_id_relocations)) {
    return false;
  }
  cached.was_compacted = true;
  return true;
}

CachedThreadTrack BuildCachedThreadTrack(
    absl::Span<const TraceEvent* const> events,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name) {
  CachedThreadTrack cached;
  AppendToCachedThreadTrack(cached, events, trace_info, thread_group_name);
  return cached;
}

template <typename T>
void AppendVector(std::vector<T>& dst, const std::vector<T>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

// Maps each index of `local` to the index of the same string in `interner`.
// Index 0 ("") maps to 0.
std::vector<uint32_t> RemapInternedTable(const TableInterner& local,
                                         TableInterner& interner) {
  const absl::Span<const std::string> pool = local.pool();
  std::vector<uint32_t> remap(pool.size(), 0);
  for (size_t i = 1; i < pool.size(); ++i) {
    remap[i] = interner.Intern(pool[i]);
  }
  return remap;
}

void AppendCachedThreadTrackToTimelineData(
    CachedThreadTrack& cached, int start_level, int& max_level,
    FlameChartTimelineData& data, TimeBounds& bounds,
    TraceInformation<TraceEvent>& trace_info, bool consume_track = false) {
  const size_t num_entries = cached.size();
  if (num_entries == 0) return;
  if (start_level < 0 || start_level + cached.max_relative_level >=
                             std::numeric_limits<uint16_t>::max()) {
    data.dropped_level_cap_events +=
        static_cast<uint32_t>(num_entries) +
        cached.entries.dropped_level_cap_events;
    LOG_FIRST_N(WARNING, 1) << "Dropping cached track at level " << start_level
                            << ": exceeds uint16_t flame chart level range";
    return;
  }
  FlameChartTimelineData& src = cached.entries;
  data.dropped_level_cap_events += src.dropped_level_cap_events;
  const size_t base_entry_idx = data.entry_start_times.size();
  const int base_entry_int = static_cast<int>(base_entry_idx);
  max_level = std::max(max_level, start_level + cached.max_relative_level);
  bounds.min = std::min(bounds.min, cached.bounds.min);
  bounds.max = std::max(bounds.max, cached.bounds.max);

  data.Reserve(base_entry_idx + num_entries);
  AppendVector(data.entry_start_times, src.entry_start_times);
  AppendVector(data.entry_total_times, src.entry_total_times);
  AppendVector(data.entry_self_times, src.entry_self_times);
  for (const uint16_t rel_lvl : src.entry_levels) {
    data.entry_levels.push_back(
        static_cast<uint16_t>(start_level + static_cast<int>(rel_lvl)));
  }

  std::vector<uint32_t> local_to_global_name_idx(cached.unique_names.size(), 0);
  for (size_t i = 0; i < cached.unique_names.size(); ++i) {
    local_to_global_name_idx[i] =
        trace_info.name_interner.Intern(cached.unique_names[i]);
  }
  for (const uint32_t name_id : cached.entry_name_ids) {
    data.entry_name_indices.push_back(local_to_global_name_idx[name_id]);
  }

  const std::vector<uint32_t> op_remap =
      RemapInternedTable(cached.op_interner, trace_info.op_interner);
  for (const uint32_t local_idx : src.entry_hlo_op_indices) {
    data.entry_hlo_op_indices.push_back(op_remap[local_idx]);
  }
  const std::vector<uint32_t> module_remap =
      RemapInternedTable(cached.module_interner, trace_info.module_interner);
  for (const uint32_t local_idx : src.entry_hlo_module_indices) {
    data.entry_hlo_module_indices.push_back(module_remap[local_idx]);
  }
  AppendVector(data.entry_event_ids, src.entry_event_ids);

  data.non_zero_uids_by_event_index.AppendShifted(
      src.non_zero_uids_by_event_index, static_cast<uint32_t>(base_entry_idx));
  data.serial_present_runs.AppendShiftedRuns(src.serial_present_runs,
                                             base_entry_idx);
  for (const auto& [rel_idx, flow_id] : src.flow_ids_by_event_index) {
    data.flow_ids_by_event_index[base_entry_int + rel_idx] = flow_id;
  }
  data.sparse_entry_group_ids.AppendShiftedRuns(src.sparse_entry_group_ids,
                                                base_entry_idx);
  if (consume_track) {
    for (auto& [rel_idx, args] : src.sparse_entry_args) {
      data.sparse_entry_args[base_entry_idx + rel_idx] = std::move(args);
    }
    src.sparse_entry_args.clear();
  } else {
    for (const auto& [rel_idx, args] : src.sparse_entry_args) {
      data.sparse_entry_args[base_entry_idx + rel_idx] = args;
    }
  }
}

// Returns the length of the longest prefix `[0, split_idx)` of `cached` that
// can be retained intact without repacking when merging a sorted batch of new
// events whose first event starts at `min_new_ts` with duration
// `first_new_dur`.
//
// Uses `cached.prefix_max_end_times` (where `prefix_max_end_times[k]` is the
// monotonically non-decreasing maximum of `ts + dur` across `0..k`) to binary
// search for the first cached entry whose end time (or an ancestor's end time)
// extends past `min_new_ts`, and then rewinds across any cached entries at
// `ts == min_new_ts` with `dur < first_new_dur` so `(ts ascending, dur
// descending)` sort order is preserved across the boundary.
size_t FindNonOverlappingPrefixSplitIndex(const CachedThreadTrack& cached,
                                          Microseconds min_new_ts,
                                          Microseconds first_new_dur) {
  if (cached.empty()) return 0;
  const auto& starts = cached.entries.entry_start_times;
  const auto& durs = cached.entries.entry_total_times;
  auto it = absl::c_upper_bound(cached.prefix_max_end_times, min_new_ts);
  size_t split_idx =
      static_cast<size_t>(it - cached.prefix_max_end_times.begin());
  while (split_idx > 0) {
    const size_t prev = split_idx - 1;
    const Microseconds next_ts =
        split_idx < cached.size() ? std::min(min_new_ts, starts[split_idx])
                                  : min_new_ts;
    if (cached.prefix_max_end_times[prev] > next_ts) {
      --split_idx;
      continue;
    }
    if (starts[prev] < min_new_ts ||
        (starts[prev] == min_new_ts && durs[prev] >= first_new_dur)) {
      break;
    }
    --split_idx;
  }
  return split_idx;
}

TraceEvent ReconstructCachedTraceEvent(const CachedThreadTrack& cached,
                                       size_t i, bool is_async,
                                       size_t& group_run_cursor,
                                       size_t& uid_cursor) {
  const FlameChartTimelineData& e = cached.entries;
  const uint8_t flags = cached.raw_arg_flags[i];
  const int entry_idx = static_cast<int>(i);
  TraceEvent ev{
      .ph = Phase::kComplete,
      .event_id = e.entry_event_ids[i],
      .pid = cached.pid,
      .tid = cached.tid_at(i),
      .name = cached.unique_names[cached.entry_name_ids[i]],
      .ts = e.entry_start_times[i],
      .dur = e.entry_total_times[i],
      .has_serial = (flags & CachedThreadTrack::kRawArgHasUid) != 0,
      .is_async = is_async,
  };
  const absl::Span<const uint32_t> uid_indices =
      e.non_zero_uids_by_event_index.indices();
  if (uid_cursor < uid_indices.size() &&
      uid_indices[uid_cursor] == static_cast<uint32_t>(i)) {
    ev.serial = e.non_zero_uids_by_event_index.uids()[uid_cursor];
    ev.has_serial = true;
    ++uid_cursor;
  }
  if (const auto it_flow = e.flow_ids_by_event_index.find(entry_idx);
      it_flow != e.flow_ids_by_event_index.end()) {
    ev.flow_id = it_flow->second;
    ev.has_flow_id = true;
  }
  const absl::Span<const GroupIdRuns::Run> group_runs =
      e.sparse_entry_group_ids.runs();
  while (group_run_cursor < group_runs.size() &&
         group_runs[group_run_cursor].end <= i) {
    ++group_run_cursor;
  }
  if (group_run_cursor < group_runs.size() &&
      group_runs[group_run_cursor].begin <= i) {
    ev.group_id = group_runs[group_run_cursor].group_id;
    ev.has_group_id = true;
  }
  if (const auto it_args = e.sparse_entry_args.find(i);
      it_args != e.sparse_entry_args.end()) {
    ev.args = it_args->second;
  }
  return ev;
}

// Reconstructs `TraceEvent` objects for the suffix `[start_idx, cached.size())`
// of `cached` and truncates `cached` in-place to the non-overlapping prefix
// `[0, start_idx)`, updating `bounds` and `max_relative_level` to match the
// retained prefix.
std::vector<TraceEvent> RestoreAndTruncateCachedTrackFrom(
    CachedThreadTrack& cached, size_t start_idx, bool is_async) {
  const size_t n = cached.size();
  FlameChartTimelineData& e = cached.entries;
  std::vector<TraceEvent> restored;
  restored.reserve(n - start_idx);
  const absl::Span<const GroupIdRuns::Run> group_runs =
      e.sparse_entry_group_ids.runs();
  size_t group_run_cursor = static_cast<size_t>(
      absl::c_upper_bound(group_runs, start_idx,
                          [](size_t target, const GroupIdRuns::Run& run) {
                            return target < run.end;
                          }) -
      group_runs.begin());
  const absl::Span<const uint32_t> uid_indices =
      e.non_zero_uids_by_event_index.indices();
  size_t uid_cursor = static_cast<size_t>(
      absl::c_lower_bound(uid_indices, static_cast<uint32_t>(start_idx)) -
      uid_indices.begin());
  for (size_t i = start_idx; i < n; ++i) {
    restored.push_back(ReconstructCachedTraceEvent(
        cached, i, is_async, group_run_cursor, uid_cursor));
    const int entry_idx = static_cast<int>(i);
    e.flow_ids_by_event_index.erase(entry_idx);
    e.sparse_entry_args.erase(i);
  }
  e.non_zero_uids_by_event_index.TruncateFrom(static_cast<uint32_t>(start_idx));
  e.serial_present_runs.TruncateFrom(start_idx);
  e.sparse_entry_group_ids.TruncateFrom(start_idx);
  if (start_idx == 0) {
    cached = CachedThreadTrack{};
    return restored;
  }
  ResizeCachedTrackArrays(cached, start_idx, /*shrink=*/false);
  cached.bounds.min = e.entry_start_times.front();
  cached.bounds.max = cached.prefix_max_end_times.back();
  cached.open_spans.erase(
      std::remove_if(cached.open_spans.begin(), cached.open_spans.end(),
                     [start_idx](const CachedThreadTrack::OpenSpan& os) {
                       return os.entry_idx >= start_idx;
                     }),
      cached.open_spans.end());
  cached.retired_open_spans.erase(
      std::remove_if(cached.retired_open_spans.begin(),
                     cached.retired_open_spans.end(),
                     [start_idx](const CachedThreadTrack::OpenSpan& os) {
                       return os.entry_idx >= start_idx;
                     }),
      cached.retired_open_spans.end());
  cached.max_relative_level =
      e.entry_levels.empty() ? 0 : *absl::c_max_element(e.entry_levels);
  RebuildRightmostEntryByRow(cached);
  return restored;
}

// Returns true if `piece`, a piece of a split span (an open-span preview, end
// or cancellation), belongs to the span starting at `start_ts` named `name`:
// all the pieces of a span carry its start and name.
constexpr Microseconds kSplitPieceStartToleranceUs = 1e-7;
bool IsPieceOfSplitSpan(const TraceEvent& piece, Microseconds start_ts,
                        absl::string_view name) {
  return std::abs(piece.ts - start_ts) <= kSplitPieceStartToleranceUs &&
         piece.name == name;
}

struct MatchedOpenSpanEvents {
  std::vector<const TraceEvent*> matched_ev;
  std::vector<const TraceEvent*> remaining_new_events;
};

MatchedOpenSpanEvents MatchOpenSpanEvents(
    const CachedThreadTrack& cached,
    absl::Span<const TraceEvent* const> new_events) {
  MatchedOpenSpanEvents result;
  const size_t num_open = cached.open_spans.size();
  result.matched_ev.assign(num_open, nullptr);
  result.remaining_new_events.reserve(new_events.size());
  for (const TraceEvent* ev : new_events) {
    bool matched = false;
    if (ev->ph == Phase::kDurationBegin || ev->ph == Phase::kDurationEnd) {
      for (size_t s = 0; s < num_open; ++s) {
        if (result.matched_ev[s] != nullptr) continue;
        const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
        if (IsPieceOfSplitSpan(*ev, os.start_ts,
                               cached.unique_names[os.name_id])) {
          result.matched_ev[s] = ev;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      result.remaining_new_events.push_back(ev);
    }
  }
  return result;
}

// Bounds of an open span closing in the current slice, which retires the
// still-open nested spans that it encloses (see
// `IsRetiredByClosingAncestor()`).
struct ClosedSpanBounds {
  int relative_level;
  Microseconds start_ts;
  Microseconds end_ts;
};

// Returns the bounds of the open spans of `cached` that `matched_ev` closes.
std::vector<ClosedSpanBounds> GetClosedSpanBounds(
    const CachedThreadTrack& cached,
    absl::Span<const TraceEvent* const> matched_ev) {
  std::vector<ClosedSpanBounds> closed_ancestors;
  for (size_t s = 0; s < cached.open_spans.size(); ++s) {
    if (matched_ev[s] != nullptr && matched_ev[s]->ph == Phase::kDurationEnd) {
      const auto& os = cached.open_spans[s];
      const Microseconds closed_dur = std::max(
          cached.entries.entry_total_times[os.entry_idx], matched_ev[s]->dur);
      closed_ancestors.push_back(
          {os.relative_level, os.start_ts, os.start_ts + closed_dur});
    }
  }
  return closed_ancestors;
}

// Returns true if one of `closed_ancestors` encloses the still-open span `os`,
// whose duration is `full_dur` after the current slice, and so retires it. An
// ancestor ending at the start of a zero-duration `os` also encloses it.
bool IsRetiredByClosingAncestor(
    absl::Span<const ClosedSpanBounds> closed_ancestors,
    const CachedThreadTrack::OpenSpan& os, Microseconds full_dur) {
  for (const ClosedSpanBounds& ca : closed_ancestors) {
    const bool enclosed =
        full_dur > 0.0 ? (ca.start_ts <= os.start_ts && ca.end_ts > os.start_ts)
                       : (ca.start_ts <= os.start_ts && ca.end_ts >= os.start_ts);
    if (ca.relative_level < os.relative_level && enclosed) return true;
  }
  return false;
}

void StitchOpenSpansInCachedTrack(
    CachedThreadTrack& cached, absl::Span<const TraceEvent* const> matched_ev,
    absl::Span<const TraceEvent* const> remaining_new_events,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name) {
  const size_t num_open = cached.open_spans.size();
  const Microseconds min_remaining_ts =
      remaining_new_events.empty() ? std::numeric_limits<Microseconds>::max()
                                   : remaining_new_events.front()->ts;

  // Metadata for synthetic placeholder ("proxy") spans representing earlier
  // open or overlapping closed spans whose assigned rows (`proxy_levels`) stay
  // reserved while laying out `remaining_new_events`.
  struct ActiveProxyInfo {
    size_t entry_idx;
    Microseconds full_dur;
    EventId full_event_id;
    Microseconds new_end_ts;
    Microseconds added_dur = 0.0;
    Microseconds unapplied_children_dur = 0.0;
    size_t open_span_idx = std::numeric_limits<size_t>::max();
    size_t retired_span_idx = std::numeric_limits<size_t>::max();
  };
  std::vector<TraceEvent> proxy_storage;
  std::vector<int> proxy_levels;
  std::vector<ActiveProxyInfo> active_proxies;
  std::vector<CachedThreadTrack::OpenSpan> surviving_open_spans;
  const size_t max_proxies = num_open + cached.rightmost_entry_by_row.size();
  proxy_storage.reserve(max_proxies);
  proxy_levels.reserve(max_proxies);
  active_proxies.reserve(max_proxies);
  surviving_open_spans.reserve(num_open);

  FlameChartTimelineData& e = cached.entries;
  std::vector<uint8_t> row_locked(cached.rightmost_entry_by_row.size(), 0);
  // Record open spans closing in this slice so still-open nested spans beneath
  // them are retired rather than leaking or overlapping reused rows in later
  // slices.
  const std::vector<ClosedSpanBounds> closed_ancestors =
      GetClosedSpanBounds(cached, matched_ev);
  // Keep rows reserved for all active open spans, even across slices without
  // continuation updates.
  for (size_t s = 0; s < num_open; ++s) {
    CachedThreadTrack::OpenSpan os = cached.open_spans[s];
    const TraceEvent* ev = matched_ev[s];
    Microseconds full_dur = e.entry_total_times[os.entry_idx];
    EventId full_event_id = e.entry_event_ids[os.entry_idx];
    bool is_closed = false;
    if (ev != nullptr) {
      full_dur = std::max(full_dur, ev->dur);
      full_event_id = ev->event_id;
      is_closed = (ev->ph == Phase::kDurationEnd);
    }
    const Microseconds new_end_ts = os.start_ts + full_dur;
    const Microseconds added_dur =
        std::max(0.0, new_end_ts - os.current_end_ts);
    const bool retired_by_closed_ancestor =
        !is_closed &&
        IsRetiredByClosingAncestor(closed_ancestors, os, full_dur);
    size_t surviving_idx = std::numeric_limits<size_t>::max();
    size_t retired_idx = std::numeric_limits<size_t>::max();
    if (!is_closed) {
      os.current_end_ts = std::max(os.current_end_ts, new_end_ts);
      if (retired_by_closed_ancestor) {
        retired_idx = cached.retired_open_spans.size();
        cached.retired_open_spans.push_back(os);
      } else {
        surviving_idx = surviving_open_spans.size();
        surviving_open_spans.push_back(os);
      }
    }
    // Keep a proxy for every still-open span (including zero-duration boundary
    // opens, unless retired by a closing ancestor) so its track stays reserved
    // until its closing `kDurationEnd`.
    if (full_dur > 0.0 || (!is_closed && !retired_by_closed_ancestor)) {
      TraceEvent proxy;
      proxy.ph = (is_closed || retired_by_closed_ancestor)
                     ? Phase::kDurationEnd
                     : Phase::kDurationBegin;
      proxy.pid = cached.pid;
      proxy.tid = cached.tid_at(os.entry_idx);
      proxy.ts = os.start_ts;
      proxy.dur = full_dur;
      proxy_storage.push_back(std::move(proxy));
      proxy_levels.push_back(os.relative_level);
      active_proxies.push_back(ActiveProxyInfo{
          os.entry_idx, full_dur, full_event_id, new_end_ts, added_dur,
          os.unapplied_children_dur, surviving_idx, retired_idx});
      if (static_cast<size_t>(os.relative_level) < row_locked.size()) {
        row_locked[os.relative_level] = 1;
      }
    } else {
      e.entry_total_times[os.entry_idx] = full_dur;
      e.entry_event_ids[os.entry_idx] = full_event_id;
      cached.bounds.max = std::max(cached.bounds.max, new_end_ts);
      if (!cached.prefix_max_end_times.empty()) {
        cached.prefix_max_end_times.back() =
            std::max(cached.prefix_max_end_times.back(), new_end_ts);
      }
    }
  }

  // Also reserve rows whose rightmost closed span extends past
  // `min_remaining_ts` (including zero-duration entries starting after
  // `min_remaining_ts`).
  if (!remaining_new_events.empty()) {
    for (size_t row = 0; row < cached.rightmost_entry_by_row.size(); ++row) {
      if (row_locked[row]) continue;
      const size_t idx = cached.rightmost_entry_by_row[row];
      if (idx >= cached.size()) continue;
      const Microseconds span_start = e.entry_start_times[idx];
      const Microseconds span_dur = e.entry_total_times[idx];
      if (span_start + span_dur <= min_remaining_ts) {
        continue;
      }
      TraceEvent proxy;
      proxy.ph = Phase::kComplete;
      proxy.pid = cached.pid;
      proxy.tid = cached.tid_at(idx);
      proxy.ts = span_start;
      proxy.dur = span_dur;
      proxy_storage.push_back(std::move(proxy));
      proxy_levels.push_back(static_cast<int>(e.entry_levels[idx]));
      active_proxies.push_back(ActiveProxyInfo{
          idx, span_dur, e.entry_event_ids[idx], span_start + span_dur, 0.0});
    }
  }

  // Sort equal-timestamp proxies by track (`proxy_levels`) before duration so
  // an enclosing ancestor always precedes a nested zero-duration open child.
  for (size_t i = 1; i < active_proxies.size(); ++i) {
    for (size_t j = i;
         j > 0 &&
         std::make_tuple(proxy_storage[j].ts, proxy_levels[j],
                         -proxy_storage[j].dur) <
             std::make_tuple(proxy_storage[j - 1].ts, proxy_levels[j - 1],
                             -proxy_storage[j - 1].dur);
         --j) {
      std::swap(proxy_storage[j], proxy_storage[j - 1]);
      std::swap(proxy_levels[j], proxy_levels[j - 1]);
      std::swap(active_proxies[j], active_proxies[j - 1]);
    }
  }

  cached.open_spans = std::move(surviving_open_spans);

  std::vector<const TraceEvent*> combined_events;
  combined_events.reserve(proxy_storage.size() + remaining_new_events.size());
  for (const TraceEvent& proxy : proxy_storage) {
    combined_events.push_back(&proxy);
  }
  combined_events.insert(combined_events.end(), remaining_new_events.begin(),
                         remaining_new_events.end());

  std::vector<Microseconds> proxy_self_times;
  if (!combined_events.empty()) {
    AppendToCachedThreadTrack(cached, combined_events, trace_info,
                              thread_group_name, proxy_levels,
                              &proxy_self_times);
  }
  // Deduct only newly added open-span duration to avoid double-counting prior
  // slices. Keep `proxy_self_times` unclamped so child durations exceeding a
  // zero-duration open proxy carry forward via `unapplied_children_dur`.
  for (size_t c = 0; c < active_proxies.size(); ++c) {
    if (active_proxies[c].added_dur <= 0.0) continue;
    const Microseconds c_start = proxy_storage[c].ts;
    const Microseconds c_end = c_start + proxy_storage[c].dur;
    const int parent_level = proxy_levels[c] - 1;
    size_t fallback_proxy = active_proxies.size();
    bool deducted_direct_proxy = false;
    for (size_t p = c; p-- > 0;) {
      const Microseconds p_start = proxy_storage[p].ts;
      const bool p_is_zero_dur_open =
          proxy_storage[p].ph == Phase::kDurationBegin &&
          proxy_storage[p].dur == 0.0;
      const Microseconds p_end = p_start + proxy_storage[p].dur;
      if (proxy_levels[p] < proxy_levels[c] && c_start >= p_start &&
          (p_is_zero_dur_open ||
           c_end <= p_end + kPicosecondRoundingToleranceUs) &&
          p < proxy_self_times.size()) {
        if (proxy_levels[p] == parent_level) {
          proxy_self_times[p] -= active_proxies[c].added_dur;
          deducted_direct_proxy = true;
          break;
        }
        if (fallback_proxy == active_proxies.size()) fallback_proxy = p;
      }
    }
    if (!deducted_direct_proxy) {
      bool deducted_closed_parent = false;
      if (parent_level >= 0) {
        const uint16_t u_parent_level = static_cast<uint16_t>(parent_level);
        for (size_t idx = active_proxies[c].entry_idx; idx-- > 0;) {
          if (e.entry_levels[idx] > u_parent_level) continue;
          if (e.entry_levels[idx] == u_parent_level &&
              e.entry_start_times[idx] <=
                  c_start + kPicosecondRoundingToleranceUs &&
              e.entry_start_times[idx] + e.entry_total_times[idx] +
                      kPicosecondRoundingToleranceUs >=
                  c_end) {
            e.entry_self_times[idx] = std::max<Microseconds>(
                0.0, e.entry_self_times[idx] - active_proxies[c].added_dur);
            deducted_closed_parent = true;
          }
          break;
        }
      }
      if (!deducted_closed_parent && fallback_proxy < proxy_self_times.size()) {
        proxy_self_times[fallback_proxy] -= active_proxies[c].added_dur;
      }
    }
  }
  for (size_t p = 0; p < active_proxies.size(); ++p) {
    const ActiveProxyInfo& info = active_proxies[p];
    const Microseconds self_time_in_chunk = p < proxy_self_times.size()
                                                ? proxy_self_times[p]
                                                : proxy_storage[p].dur;
    const Microseconds chunk_children_dur =
        proxy_storage[p].dur - self_time_in_chunk;
    const Microseconds delta_total_time =
        info.full_dur - e.entry_total_times[info.entry_idx];
    e.entry_total_times[info.entry_idx] = info.full_dur;
    const Microseconds signed_self_time = e.entry_self_times[info.entry_idx] -
                                          info.unapplied_children_dur +
                                          delta_total_time - chunk_children_dur;
    if (signed_self_time >= 0.0) {
      e.entry_self_times[info.entry_idx] = signed_self_time;
      if (info.open_span_idx < cached.open_spans.size()) {
        cached.open_spans[info.open_span_idx].unapplied_children_dur = 0.0;
      } else if (info.retired_span_idx < cached.retired_open_spans.size()) {
        cached.retired_open_spans[info.retired_span_idx]
            .unapplied_children_dur = 0.0;
      }
    } else {
      e.entry_self_times[info.entry_idx] = 0.0;
      if (info.open_span_idx < cached.open_spans.size()) {
        cached.open_spans[info.open_span_idx].unapplied_children_dur =
            -signed_self_time;
      } else if (info.retired_span_idx < cached.retired_open_spans.size()) {
        cached.retired_open_spans[info.retired_span_idx]
            .unapplied_children_dur = -signed_self_time;
      }
    }
    e.entry_event_ids[info.entry_idx] = info.full_event_id;
    cached.bounds.max = std::max(cached.bounds.max, info.new_end_ts);
    if (!cached.prefix_max_end_times.empty()) {
      cached.prefix_max_end_times.back() =
          std::max(cached.prefix_max_end_times.back(), info.new_end_ts);
    }
  }
  if (cached.open_spans.size() > 1) {
    absl::c_sort(cached.open_spans, [](const CachedThreadTrack::OpenSpan& a,
                                       const CachedThreadTrack::OpenSpan& b) {
      return a.relative_level < b.relative_level;
    });
  }
}

// Returns the entry enclosing the open span at entry `idx` of `cached`, on
// level `parent_level` right above it, or `cached.size()` if none.
// `open_span_of_entry` maps the entries of `cached.open_spans` to their index,
// and `open_on_level` gives the open span reserving each level, if any.
//
// The enclosing span is on the level right above the span, like in
// `PopulateThreadTrackEvents()`, and is the latest entry on it starting at or
// before the span, if it encloses the span (no shallower span: the span's self
// time was taken from that level's span, which may have been compacted away).
// As the span was open at the last chunk boundary, so usually was its
// enclosing span, which is then the open span on that level: it reserves its
// row until its end (indefinitely with a zero duration), so usually no later
// entry is on that level, which is checked. Otherwise (e.g. the enclosing span
// closed since, or in a refetch), walk back over the entries on deeper levels
// to the latest one on that level. The closed entries' `prefix_max_end_times`
// can't bound the walk: they are stale once an open span before them is
// extended.
size_t FindEnclosingEntryOfOpenSpan(
    const CachedThreadTrack& cached,
    const absl::flat_hash_map<size_t, CachedThreadTrack::OpenSpan*>&
        open_span_of_entry,
    absl::Span<const size_t> open_on_level, size_t idx, size_t parent_level) {
  const FlameChartTimelineData& e = cached.entries;
  const size_t n = cached.size();
  const Microseconds start = e.entry_start_times[idx];
  const Microseconds end = start + e.entry_total_times[idx];
  const auto starts_before = [&](size_t i) {
    return e.entry_start_times[i] <= start + kPicosecondRoundingToleranceUs;
  };
  const auto open_span_encloses = [&](size_t i) {
    return starts_before(i) &&
           (e.entry_total_times[i] == 0.0 ||
            e.entry_start_times[i] + e.entry_total_times[i] >
                start + kPicosecondRoundingToleranceUs);
  };
  // The open span on `parent_level` encloses the span only if no later entry
  // took its row (e.g. after its reservation lapsed at its end).
  if (parent_level < open_on_level.size() &&
      open_on_level[parent_level] < idx &&
      parent_level < cached.rightmost_entry_by_row.size() &&
      cached.rightmost_entry_by_row[parent_level] ==
          open_on_level[parent_level] &&
      open_span_encloses(open_on_level[parent_level])) {
    return open_on_level[parent_level];
  }
  for (size_t i = idx; i-- > 0;) {
    if (e.entry_levels[i] > parent_level) continue;
    // An open span reached here encloses the span even if retired: an entry
    // placed on the span's level after it retired would be below a later
    // entry on `parent_level`, reached first.
    const bool encloses =
        e.entry_levels[i] == parent_level &&
        (open_span_of_entry.contains(i)
             ? open_span_encloses(i)
             : starts_before(i) && e.entry_start_times[i] +
                                           e.entry_total_times[i] +
                                           kPicosecondRoundingToleranceUs >=
                                       end);
    return encloses ? i : n;
  }
  return n;
}

// Returns the self time of the open spans at entries `removed` of `cached`,
// innermost first, to their enclosing entries, as if they had never been
// streamed. `open_span_of_entry` maps the entries of `cached.open_spans` and
// `cached.retired_open_spans` to their `OpenSpan` metadata.
void ReturnSelfTimesOfRemovedOpenSpans(
    CachedThreadTrack& cached,
    const absl::flat_hash_map<size_t, CachedThreadTrack::OpenSpan*>&
        open_span_of_entry,
    absl::Span<const size_t> removed) {
  FlameChartTimelineData& e = cached.entries;
  const size_t n = cached.size();
  // The active open span reserving each level, which encloses the open spans on
  // deeper levels: the spans open at a chunk boundary are nested. If several,
  // the latest starting one.
  std::vector<size_t> open_on_level;
  for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    const size_t i = os.entry_idx;
    if (i >= n) continue;
    const size_t level = e.entry_levels[i];
    if (level >= open_on_level.size()) open_on_level.resize(level + 1, n);
    if (open_on_level[level] == n ||
        e.entry_start_times[i] > e.entry_start_times[open_on_level[level]]) {
      open_on_level[level] = i;
    }
  }
  for (const size_t idx : removed) {
    const int level = e.entry_levels[idx];
    if (level == 0) continue;
    // The self time of an open span is `entry_self_times` minus its
    // `unapplied_children_dur`, which holds the duration of its children
    // exceeding its own (e.g. while its duration is 0). It can be negative,
    // which takes the duration of its children from its enclosing span.
    const CachedThreadTrack::OpenSpan& os = *open_span_of_entry.at(idx);
    const Microseconds returned_self_time =
        e.entry_self_times[idx] - os.unapplied_children_dur;
    const size_t parent_idx =
        FindEnclosingEntryOfOpenSpan(cached, open_span_of_entry, open_on_level,
                                     idx, static_cast<size_t>(level - 1));
    if (parent_idx >= n) continue;
    const auto open_it = open_span_of_entry.find(parent_idx);
    if (open_it == open_span_of_entry.end()) {
      e.entry_self_times[parent_idx] = std::clamp<Microseconds>(
          e.entry_self_times[parent_idx] + returned_self_time, 0.0,
          e.entry_total_times[parent_idx]);
    } else {
      CachedThreadTrack::OpenSpan& parent = *open_it->second;
      const Microseconds self_time = e.entry_self_times[parent_idx] -
                                     parent.unapplied_children_dur +
                                     returned_self_time;
      // Like for a closed parent, the self time does not exceed the total
      // time, unless it already did.
      e.entry_self_times[parent_idx] =
          std::clamp<Microseconds>(self_time, 0.0,
                                   std::max(e.entry_total_times[parent_idx],
                                            e.entry_self_times[parent_idx]));
      parent.unapplied_children_dur = std::max<Microseconds>(0.0, -self_time);
    }
  }
}

// Moves every entry of `e` from `first_removed` on up one level per removed
// span (`keep[i] == 0`) it is nested in, unless lifting a removed span's nested
// entries would overlap or create an out-of-order end time with a kept entry
// from a different original level on the target row (for example, when a
// retired zero-duration span's row was reused by a later entry).
void LiftEntriesNestedInRemovedSpans(FlameChartTimelineData& e,
                                     absl::Span<const uint8_t> keep,
                                     size_t first_removed) {
  const size_t n = keep.size();
  if (first_removed >= n) return;
  size_t max_level = 0;
  for (size_t i = 0; i < n; ++i) {
    max_level = std::max<size_t>(max_level, e.entry_levels[i]);
  }

  struct RowEnd {
    Microseconds end_ts = std::numeric_limits<Microseconds>::lowest();
    int original_level = -1;
    size_t innermost_removed = std::numeric_limits<size_t>::max();
  };
  struct RowMaxEnds {
    void Record(const RowEnd& candidate) {
      if (candidate.original_level == best1.original_level) {
        if (candidate.end_ts > best1.end_ts) {
          best1 = candidate;
        }
      } else if (candidate.end_ts > best1.end_ts) {
        best2 = best1;
        best1 = candidate;
      } else if (candidate.end_ts > best2.end_ts) {
        best2 = candidate;
      }
    }

    const RowEnd& MaxExcludingLevel(int original_level) const {
      return best1.original_level != original_level ? best1 : best2;
    }

    RowEnd best1;
    RowEnd best2;
  };

  std::vector<RowMaxEnds> prefix_row_maxes(max_level + 1);
  for (size_t i = 0; i < first_removed; ++i) {
    if (!keep[i]) continue;
    const int level = e.entry_levels[i];
    prefix_row_maxes[level].Record(
        {e.entry_start_times[i] + e.entry_total_times[i], level, n});
  }

  struct EnclosingRemoved {
    size_t entry_idx;
    int level;
  };
  constexpr int kMaxLiftPasses = 8;
  std::vector<uint8_t> can_lift(n, 1);
  std::vector<EnclosingRemoved> enclosing_removed;
  std::vector<RowMaxEnds> row_maxes;
  bool converged = false;
  for (int pass = 0; pass < kMaxLiftPasses; ++pass) {
    row_maxes = prefix_row_maxes;
    enclosing_removed.clear();
    bool disabled_any = false;
    for (size_t i = first_removed; i < n; ++i) {
      const int original_level = e.entry_levels[i];
      while (!enclosing_removed.empty() &&
             original_level <= enclosing_removed.back().level) {
        enclosing_removed.pop_back();
      }
      if (!keep[i]) {
        if (can_lift[i]) {
          enclosing_removed.push_back({i, original_level});
        }
        continue;
      }
      const int proposed_level =
          original_level - static_cast<int>(enclosing_removed.size());
      const Microseconds start_ts = e.entry_start_times[i];
      const RowEnd& previous =
          row_maxes[proposed_level].MaxExcludingLevel(original_level);
      if (previous.original_level != -1 &&
          previous.end_ts > start_ts + kPicosecondRoundingToleranceUs) {
        // Two kept entries from different original levels landed on the same
        // target row; the deeper original entry has strictly more active
        // enclosing removed spans, so its innermost one does not enclose the
        // shallower entry and disabling it separates them.
        const size_t to_disable =
            original_level > previous.original_level
                ? (enclosing_removed.empty()
                       ? n
                       : enclosing_removed.back().entry_idx)
                : previous.innermost_removed;
        if (to_disable < n && can_lift[to_disable]) {
          can_lift[to_disable] = 0;
          disabled_any = true;
        }
      }
      const size_t innermost =
          enclosing_removed.empty() ? n : enclosing_removed.back().entry_idx;
      row_maxes[proposed_level].Record(
          {start_ts + e.entry_total_times[i], original_level, innermost});
    }
    if (!disabled_any) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    // Bound worst-case work to O(N) by leaving kept entries at their original
    // non-overlapping levels when cascading conflicts do not converge quickly.
    return;
  }

  enclosing_removed.clear();
  for (size_t i = first_removed; i < n; ++i) {
    const int original_level = e.entry_levels[i];
    while (!enclosing_removed.empty() &&
           original_level <= enclosing_removed.back().level) {
      enclosing_removed.pop_back();
    }
    if (!keep[i]) {
      if (can_lift[i]) {
        enclosing_removed.push_back({i, original_level});
      }
      continue;
    }
    e.entry_levels[i] =
        static_cast<uint16_t>(original_level - enclosing_removed.size());
  }
}

// Removes the active open spans (`open_span_indices`) and retired open spans
// (`retired_span_indices`) from `cached`, as if their begin pieces had never
// been streamed, like the non-streaming conversion drops spans that never
// close: each removed span's self time returns to its enclosing span, and the
// entries nested in it move up one level, into its row.
void RemoveOpenSpansFromCachedTrack(
    CachedThreadTrack& cached, absl::Span<const size_t> open_span_indices,
    absl::Span<const size_t> retired_span_indices = {}, bool shrink = false) {
  if (open_span_indices.empty() && retired_span_indices.empty()) return;
  FlameChartTimelineData& e = cached.entries;
  const size_t n = cached.size();
  // The active or retired open span of each entry that has one.
  absl::flat_hash_map<size_t, CachedThreadTrack::OpenSpan*> open_span_of_entry;
  open_span_of_entry.reserve(cached.open_spans.size() +
                             cached.retired_open_spans.size());
  for (CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    if (os.entry_idx < n) open_span_of_entry[os.entry_idx] = &os;
  }
  for (CachedThreadTrack::OpenSpan& os : cached.retired_open_spans) {
    if (os.entry_idx < n) open_span_of_entry[os.entry_idx] = &os;
  }
  std::vector<size_t> removed;
  std::vector<uint8_t> remove_open_span(cached.open_spans.size(), 0);
  for (const size_t s : open_span_indices) {
    if (s >= cached.open_spans.size() || remove_open_span[s]) continue;
    remove_open_span[s] = 1;
    if (cached.open_spans[s].entry_idx < n) {
      removed.push_back(cached.open_spans[s].entry_idx);
    }
  }
  std::vector<uint8_t> remove_retired_span(cached.retired_open_spans.size(), 0);
  for (const size_t r : retired_span_indices) {
    if (r >= cached.retired_open_spans.size() || remove_retired_span[r]) {
      continue;
    }
    remove_retired_span[r] = 1;
    if (cached.retired_open_spans[r].entry_idx < n) {
      removed.push_back(cached.retired_open_spans[r].entry_idx);
    }
  }
  // Innermost spans first, so the self time of a removed span returned to a
  // removed parent is then returned with the parent's.
  absl::c_sort(removed, [&](size_t a, size_t b) {
    return e.entry_levels[a] > e.entry_levels[b];
  });
  ReturnSelfTimesOfRemovedOpenSpans(cached, open_span_of_entry, removed);
  std::vector<uint8_t> keep(n, 1);
  size_t first_removed = n;
  for (const size_t idx : removed) {
    keep[idx] = 0;
    first_removed = std::min(first_removed, idx);
  }
  LiftEntriesNestedInRemovedSpans(e, keep, first_removed);
  std::vector<CachedThreadTrack::OpenSpan> surviving_open_spans;
  surviving_open_spans.reserve(cached.open_spans.size());
  for (size_t s = 0; s < cached.open_spans.size(); ++s) {
    if (!remove_open_span[s]) {
      surviving_open_spans.push_back(cached.open_spans[s]);
    }
  }
  cached.open_spans = std::move(surviving_open_spans);
  std::vector<CachedThreadTrack::OpenSpan> surviving_retired_spans;
  surviving_retired_spans.reserve(cached.retired_open_spans.size());
  for (size_t r = 0; r < cached.retired_open_spans.size(); ++r) {
    if (!remove_retired_span[r]) {
      surviving_retired_spans.push_back(cached.retired_open_spans[r]);
    }
  }
  cached.retired_open_spans = std::move(surviving_retired_spans);
  if (removed.size() == n) {
    cached = CachedThreadTrack{};
    return;
  }
  // Shrink the track to the levels left, before
  // `EraseUnkeptCachedTrackEntries()` rebuilds `rightmost_entry_by_row`. Levels
  // only went down, so the deepest level is unchanged if its rightmost entry
  // is kept on it, which saves a scan of the track.
  const int old_max_level = cached.max_relative_level;
  const size_t old_max_rightmost =
      static_cast<size_t>(old_max_level) < cached.rightmost_entry_by_row.size()
          ? cached.rightmost_entry_by_row[old_max_level]
          : n;
  if (old_max_rightmost >= n || !keep[old_max_rightmost] ||
      e.entry_levels[old_max_rightmost] != old_max_level) {
    int max_level = 0;
    for (size_t i = 0; i < n; ++i) {
      if (keep[i]) max_level = std::max<int>(max_level, e.entry_levels[i]);
    }
    cached.max_relative_level = max_level;
  }
  std::vector<GroupIdRelocation> no_group_id_relocations;
  EraseUnkeptCachedTrackEntries(cached, keep, no_group_id_relocations, shrink);
  for (CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    os.relative_level = e.entry_levels[os.entry_idx];
  }
  for (CachedThreadTrack::OpenSpan& os : cached.retired_open_spans) {
    os.relative_level = e.entry_levels[os.entry_idx];
  }
  cached.bounds.min = e.entry_start_times.front();
  cached.bounds.max = cached.prefix_max_end_times.back();
}

// Applies the `Phase::kDurationCancel` events of `new_events` in arrival order,
// consuming at most one matching open span per cancel in LIFO order and
// dropping only earlier in-batch `Begin` previews of cancelled spans (leaving
// any later re-emitted span at the same `(ts, name)` intact). Returns true if
// any cached open span was removed.
bool ApplyOpenSpanCancellations(CachedThreadTrack& cached,
                                std::vector<const TraceEvent*>& new_events) {
  bool has_cancel = false;
  for (const TraceEvent* ev : new_events) {
    if (ev->ph == Phase::kDurationCancel) {
      has_cancel = true;
      break;
    }
  }
  if (!has_cancel) return false;

  using TimestampIndexMap = absl::btree_map<Microseconds, std::vector<size_t>>;
  absl::flat_hash_map<absl::string_view, TimestampIndexMap> cached_open_by_name;
  for (size_t s = 0; s < cached.open_spans.size(); ++s) {
    const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
    cached_open_by_name[cached.unique_names[os.name_id]][os.start_ts].push_back(
        s);
  }
  absl::flat_hash_map<absl::string_view, TimestampIndexMap>
      cached_retired_by_name;
  for (size_t r = 0; r < cached.retired_open_spans.size(); ++r) {
    const CachedThreadTrack::OpenSpan& os = cached.retired_open_spans[r];
    cached_retired_by_name[cached.unique_names[os.name_id]][os.start_ts]
        .push_back(r);
  }

  absl::flat_hash_map<absl::string_view, TimestampIndexMap>
      in_batch_begins_by_name;
  std::vector<uint8_t> keep_event(new_events.size(), 1);
  std::vector<size_t> open_span_indices;
  std::vector<size_t> retired_span_indices;

  auto first_within_tolerance = [](TimestampIndexMap& by_ts, Microseconds ts) {
    auto it = by_ts.lower_bound(ts - kSplitPieceStartToleranceUs);
    if (it != by_ts.begin()) {
      auto prev = std::prev(it);
      if (std::abs(ts - prev->first) <= kSplitPieceStartToleranceUs) {
        it = prev;
      }
    }
    return it;
  };

  auto consume_matching_cached =
      [&](absl::flat_hash_map<absl::string_view, TimestampIndexMap>& by_name,
          const TraceEvent& ev,
          std::vector<size_t>* absl_nullable out_indices) -> bool {
    const auto name_it = by_name.find(ev.name);
    if (name_it == by_name.end()) return false;
    TimestampIndexMap& by_ts = name_it->second;
    const Microseconds upper_ts = ev.ts + kSplitPieceStartToleranceUs * 2.0;
    auto best_it = by_ts.end();
    size_t best_idx = 0;
    for (auto it = first_within_tolerance(by_ts, ev.ts);
         it != by_ts.end() && it->first <= upper_ts; ++it) {
      if (std::abs(ev.ts - it->first) <= kSplitPieceStartToleranceUs &&
          !it->second.empty() &&
          (best_it == by_ts.end() || it->second.back() > best_idx)) {
        best_it = it;
        best_idx = it->second.back();
      }
    }
    if (best_it == by_ts.end()) return false;
    if (out_indices != nullptr) out_indices->push_back(best_idx);
    best_it->second.pop_back();
    if (best_it->second.empty()) by_ts.erase(best_it);
    return true;
  };

  auto erase_matching_in_batch_begins = [&](const TraceEvent& ev,
                                            bool drop_from_batch) {
    const auto name_it = in_batch_begins_by_name.find(ev.name);
    if (name_it == in_batch_begins_by_name.end()) return;
    TimestampIndexMap& by_ts = name_it->second;
    const Microseconds upper_ts = ev.ts + kSplitPieceStartToleranceUs * 2.0;
    for (auto it = first_within_tolerance(by_ts, ev.ts);
         it != by_ts.end() && it->first <= upper_ts;) {
      if (std::abs(ev.ts - it->first) <= kSplitPieceStartToleranceUs) {
        if (drop_from_batch) {
          for (const size_t b_idx : it->second) keep_event[b_idx] = 0;
        }
        it = by_ts.erase(it);
      } else {
        ++it;
      }
    }
  };

  for (size_t i = 0; i < new_events.size(); ++i) {
    const TraceEvent* ev = new_events[i];
    if (ev->ph == Phase::kDurationBegin) {
      in_batch_begins_by_name[ev->name][ev->ts].push_back(i);
    } else if (ev->ph == Phase::kDurationEnd) {
      erase_matching_in_batch_begins(*ev, /*drop_from_batch=*/false);
      // Mark one matching cached open span as closed so a later cancel in the
      // same batch for a new span at `(ts, name)` does not cancel it.
      if (!consume_matching_cached(cached_open_by_name, *ev,
                                   /*out_indices=*/nullptr)) {
        consume_matching_cached(cached_retired_by_name, *ev,
                                /*out_indices=*/nullptr);
      }
    } else if (ev->ph == Phase::kDurationCancel) {
      keep_event[i] = 0;
      erase_matching_in_batch_begins(*ev, /*drop_from_batch=*/true);
      if (!consume_matching_cached(cached_open_by_name, *ev,
                                   &open_span_indices)) {
        consume_matching_cached(cached_retired_by_name, *ev,
                                &retired_span_indices);
      }
    }
  }

  RemoveOpenSpansFromCachedTrack(cached, open_span_indices,
                                 retired_span_indices, /*shrink=*/false);
  size_t write_idx = 0;
  for (size_t i = 0; i < new_events.size(); ++i) {
    if (keep_event[i]) new_events[write_idx++] = new_events[i];
  }
  new_events.resize(write_idx);
  return !open_span_indices.empty() || !retired_span_indices.empty();
}

// Removes from `cached` any retired open span that a piece of `new_events`
// continues or closes so the incoming piece is laid out afresh in chronological
// order (recomputing ancestor self-times and registering any continuing
// `kDurationBegin` as an active open span).
// Precondition: `new_events` is sorted by ascending `ts`.
void RemoveMatchedRetiredOpenSpans(
    CachedThreadTrack& cached, absl::Span<const TraceEvent* const> new_events) {
  if (cached.retired_open_spans.empty()) return;
  std::vector<size_t> retired_span_indices;
  for (size_t r = 0; r < cached.retired_open_spans.size(); ++r) {
    const CachedThreadTrack::OpenSpan& os = cached.retired_open_spans[r];
    auto it = absl::c_lower_bound(
        new_events, os.start_ts, [](const TraceEvent* ev, Microseconds start) {
          return start - ev->ts > kSplitPieceStartToleranceUs;
        });
    for (; it != new_events.end() &&
           (*it)->ts - os.start_ts <= kSplitPieceStartToleranceUs;
         ++it) {
      const TraceEvent* ev = *it;
      if ((ev->ph == Phase::kDurationBegin || ev->ph == Phase::kDurationEnd) &&
          IsPieceOfSplitSpan(*ev, os.start_ts,
                             cached.unique_names[os.name_id])) {
        retired_span_indices.push_back(r);
        break;
      }
    }
  }
  RemoveOpenSpansFromCachedTrack(cached, /*open_span_indices=*/{},
                                 retired_span_indices, /*shrink=*/false);
}

// Restores `cached` entries from `split_idx` onward, merges them with
// `new_events`, and repacks the suffix while preserving compacted self-times
// and active/retired `OpenSpan` `unapplied_children_dur` metadata.
struct PreStitchHiddenChildren {
  size_t base_idx = 0;
  std::vector<Microseconds> hidden_child_dur;
  // Entries in `[base_idx, cached.size())` that sit below a compacted-away
  // ancestor gap or a previously-retired zero-duration open span, and thus
  // still need `restored_meta` level pinning when repacking a compacted track.
  std::vector<uint8_t> needs_level_pin;
};

// Computes the sum of direct child durations for each entry in
// `[base_idx, base_idx + count)`, matching `PopulateThreadTrackEvents`'s parent
// attribution (including capping zero-duration active/retired open spans'
// `effective_end` by enclosing non-open ancestors on the stack). When
// `needs_level_pin_out` is non-null, marks entries that sit below a
// compacted-away ancestor gap (`lvl > parent_lvl + 1`) or a previously-retired
// zero-duration open span.
std::vector<Microseconds> ComputeDirectChildDurations(
    const FlameChartTimelineData& e, size_t base_idx, size_t count,
    absl::Span<const CachedThreadTrack::OpenSpan> open_spans,
    absl::Span<const CachedThreadTrack::OpenSpan> retired_open_spans = {},
    std::vector<uint8_t>* needs_level_pin_out = nullptr) {
  std::vector<uint8_t> is_open(count, 0);
  std::vector<uint8_t> is_zero_dur_proxy(count, 0);
  std::vector<uint8_t> is_zero_dur_retired(count, 0);
  const size_t end_idx = base_idx + count;
  for (const CachedThreadTrack::OpenSpan& os : open_spans) {
    if (os.entry_idx >= base_idx && os.entry_idx < end_idx) {
      const size_t rel = os.entry_idx - base_idx;
      is_open[rel] = 1;
      if (e.entry_total_times[os.entry_idx] == 0.0) {
        is_zero_dur_proxy[rel] = 1;
      }
    }
  }
  for (const CachedThreadTrack::OpenSpan& ros : retired_open_spans) {
    if (ros.entry_idx >= base_idx && ros.entry_idx < end_idx &&
        e.entry_total_times[ros.entry_idx] == 0.0) {
      const size_t rel = ros.entry_idx - base_idx;
      is_zero_dur_proxy[rel] = 1;
      is_zero_dur_retired[rel] = 1;
    }
  }
  if (needs_level_pin_out != nullptr) {
    needs_level_pin_out->assign(count, 0);
  }
  struct StackEntry {
    size_t rel_idx;
    Microseconds effective_end;
  };
  std::vector<Microseconds> direct_children(count, 0.0);
  std::vector<StackEntry> stack;
  stack.reserve(16);
  for (size_t k = 0; k < count; ++k) {
    const size_t idx = base_idx + k;
    const Microseconds start = e.entry_start_times[idx];
    const Microseconds end = start + e.entry_total_times[idx];
    const uint16_t lvl = e.entry_levels[idx];
    int parent_lvl = -1;
    bool parent_is_retired_zero_dur = false;
    while (!stack.empty()) {
      const StackEntry& parent = stack.back();
      const size_t p_idx = base_idx + parent.rel_idx;
      const Microseconds p_start = e.entry_start_times[p_idx];
      if (e.entry_levels[p_idx] < lvl &&
          p_start <= start + kPicosecondRoundingToleranceUs &&
          (parent.effective_end == std::numeric_limits<Microseconds>::max() ||
           end <= parent.effective_end + kPicosecondRoundingToleranceUs)) {
        direct_children[parent.rel_idx] += e.entry_total_times[idx];
        parent_lvl = static_cast<int>(e.entry_levels[p_idx]);
        parent_is_retired_zero_dur = is_zero_dur_retired[parent.rel_idx] != 0;
        break;
      }
      stack.pop_back();
    }
    if (needs_level_pin_out != nullptr &&
        (static_cast<int>(lvl) > parent_lvl + 1 ||
         parent_is_retired_zero_dur)) {
      (*needs_level_pin_out)[k] = 1;
    }
    Microseconds effective_end = end;
    if (is_zero_dur_proxy[k]) {
      effective_end = std::numeric_limits<Microseconds>::max();
      for (const StackEntry& anc : stack) {
        if (!is_open[anc.rel_idx]) {
          effective_end = std::min(effective_end, anc.effective_end);
        }
      }
    }
    stack.push_back({k, effective_end});
  }
  return direct_children;
}

// Re-attributes self times and open-span `unapplied_children_dur` across the
// repacked suffix `[append_base, append_base + merged_events.size())` of a
// compacted track, preserving each restored entry's pre-stitch hidden
// (compacted-away) child duration while deducting its post-repack surviving
// direct children.
void ReattributeCompactedSuffixSelfTimes(
    CachedThreadTrack& cached, size_t append_base, size_t open_spans_base,
    size_t retired_spans_base,
    absl::Span<const TraceEvent* const> merged_events,
    const absl::flat_hash_map<const TraceEvent*, Microseconds>&
        restored_hidden_children,
    const absl::flat_hash_map<size_t, size_t>& new_open_span_by_entry,
    const absl::flat_hash_map<size_t, size_t>& new_retired_span_by_entry) {
  const size_t suffix_n = merged_events.size();
  FlameChartTimelineData& e = cached.entries;
  const std::vector<Microseconds> new_children_sum =
      ComputeDirectChildDurations(
          e, append_base, suffix_n,
          absl::MakeConstSpan(cached.open_spans).subspan(open_spans_base),
          absl::MakeConstSpan(cached.retired_open_spans)
              .subspan(retired_spans_base));
  for (size_t j = 0; j < suffix_n; ++j) {
    const auto it_hidden = restored_hidden_children.find(merged_events[j]);
    if (it_hidden == restored_hidden_children.end()) continue;
    const size_t new_idx = append_base + j;
    const Microseconds signed_self =
        e.entry_total_times[new_idx] - new_children_sum[j] - it_hidden->second;
    const Microseconds unapplied = signed_self >= 0.0 ? 0.0 : -signed_self;
    e.entry_self_times[new_idx] = std::max<Microseconds>(0.0, signed_self);
    if (const auto it_os = new_open_span_by_entry.find(new_idx);
        it_os != new_open_span_by_entry.end()) {
      cached.open_spans[it_os->second].unapplied_children_dur = unapplied;
    }
    if (const auto it_ros = new_retired_span_by_entry.find(new_idx);
        it_ros != new_retired_span_by_entry.end()) {
      cached.retired_open_spans[it_ros->second].unapplied_children_dur =
          unapplied;
    }
  }
}

// Computes each entry's hidden (compacted-away) child duration over
// `[base_idx, cached.size())` before `StitchOpenSpansInCachedTrack` mutates
// open-span durations, so `RepackCachedTrackSuffix` can re-attribute surviving
// children accurately when `cached.was_compacted` is true.
PreStitchHiddenChildren ComputePreStitchHiddenChildren(
    const CachedThreadTrack& cached, size_t base_idx) {
  PreStitchHiddenChildren result;
  const size_t n = cached.size();
  if (base_idx >= n) return result;
  result.base_idx = base_idx;
  const size_t count = n - base_idx;
  const FlameChartTimelineData& e = cached.entries;
  std::vector<Microseconds> unapplied(count, 0.0);
  for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    if (os.entry_idx >= base_idx && os.entry_idx < n) {
      unapplied[os.entry_idx - base_idx] = os.unapplied_children_dur;
    }
  }
  for (const CachedThreadTrack::OpenSpan& ros : cached.retired_open_spans) {
    if (ros.entry_idx >= base_idx && ros.entry_idx < n) {
      unapplied[ros.entry_idx - base_idx] = ros.unapplied_children_dur;
    }
  }
  const std::vector<Microseconds> surviving_children =
      ComputeDirectChildDurations(e, base_idx, count, cached.open_spans,
                                  cached.retired_open_spans,
                                  &result.needs_level_pin);
  result.hidden_child_dur.resize(count, 0.0);
  for (size_t k = 0; k < count; ++k) {
    const size_t idx = base_idx + k;
    const Microseconds total_children =
        e.entry_total_times[idx] - e.entry_self_times[idx] + unapplied[k];
    // Preserve signed adjustments: compacted-away children make this positive,
    // while coalesced child bars (whose durations span inter-event gaps) can
    // make `surviving_children[k] > total_children` so the adjustment is
    // negative and cancels the coalesced gap excess on post-repack subtraction.
    result.hidden_child_dur[k] = total_children - surviving_children[k];
  }
  return result;
}

struct SuffixRepackInputs {
  absl::Span<const size_t> newly_closed_entry_indices = {};
  absl::Span<const size_t> newly_retired_entry_indices = {};
  const PreStitchHiddenChildren* pre_stitch_hidden = nullptr;
};

// Self-referential suffix snapshot captured before repacking a cached track:
// `restored_meta`, `open_unapplied`, `retired_unapplied`, `closed_ptrs`, and
// `hidden_children` are keyed by element addresses inside `restored_events`.
// Move-only so copies cannot dangle on the original buffer, and
// `restored_events` must not be resized once the pointer-keyed maps are filled.
struct RestoredSuffixState {
  RestoredSuffixState() = default;
  RestoredSuffixState(RestoredSuffixState&&) = default;
  RestoredSuffixState& operator=(RestoredSuffixState&&) = default;
  RestoredSuffixState(const RestoredSuffixState&) = delete;
  RestoredSuffixState& operator=(const RestoredSuffixState&) = delete;

  bool was_compacted = false;
  bool reattribute_compacted_self_times = false;
  std::vector<TraceEvent> restored_events;
  RestoredMetaMap restored_meta;
  absl::flat_hash_map<const TraceEvent*, Microseconds> open_unapplied;
  absl::flat_hash_map<const TraceEvent*, Microseconds> retired_unapplied;
  absl::flat_hash_set<const TraceEvent*> closed_ptrs;
  absl::flat_hash_map<const TraceEvent*, Microseconds> hidden_children;
  std::vector<ClosedSpanBounds> post_repack_closed_ancestors;
};

// Captures per-entry metadata for `[split_idx, cached.size())`, truncates
// `cached` at `split_idx`, and builds the pointer-keyed lookup tables used to
// reattach metadata after `AppendToCachedThreadTrack` repacks the suffix.
RestoredSuffixState CaptureAndTruncateSuffixForRepack(
    CachedThreadTrack& cached, bool is_async, size_t split_idx,
    const SuffixRepackInputs& inputs) {
  RestoredSuffixState state;
  state.was_compacted = cached.was_compacted;
  std::vector<RestoredEntryMeta> saved_meta;
  if (state.was_compacted) {
    saved_meta.reserve(cached.size() - split_idx);
    for (size_t i = split_idx; i < cached.size(); ++i) {
      saved_meta.push_back({cached.entries.entry_self_times[i],
                            static_cast<int>(cached.entries.entry_levels[i])});
    }
  }
  absl::flat_hash_set<size_t> newly_retired_set(
      inputs.newly_retired_entry_indices.begin(),
      inputs.newly_retired_entry_indices.end());
  std::vector<std::pair<size_t, Microseconds>> restored_open_rel_indices;
  for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    if (os.entry_idx >= split_idx && os.entry_idx < cached.size()) {
      restored_open_rel_indices.emplace_back(os.entry_idx - split_idx,
                                             os.unapplied_children_dur);
    }
  }
  std::vector<std::pair<size_t, Microseconds>> restored_retired_rel_indices;
  for (const CachedThreadTrack::OpenSpan& ros : cached.retired_open_spans) {
    if (ros.entry_idx >= split_idx && ros.entry_idx < cached.size()) {
      if (newly_retired_set.contains(ros.entry_idx)) {
        // Spans retired during pre-repack stitching used pre-repack levels;
        // restore them as active `kDurationBegin` spans and re-evaluate
        // `IsRetiredByClosingAncestor` on their post-repack levels below.
        restored_open_rel_indices.emplace_back(ros.entry_idx - split_idx,
                                               ros.unapplied_children_dur);
      } else {
        restored_retired_rel_indices.emplace_back(ros.entry_idx - split_idx,
                                                  ros.unapplied_children_dur);
      }
    }
  }
  std::vector<size_t> restored_closed_rel_indices;
  for (const size_t closed_idx : inputs.newly_closed_entry_indices) {
    if (closed_idx >= cached.size()) continue;
    if (closed_idx >= split_idx) {
      restored_closed_rel_indices.push_back(closed_idx - split_idx);
    } else {
      const Microseconds start = cached.entries.entry_start_times[closed_idx];
      state.post_repack_closed_ancestors.push_back(
          {static_cast<int>(cached.entries.entry_levels[closed_idx]), start,
           start + cached.entries.entry_total_times[closed_idx]});
    }
  }
  state.reattribute_compacted_self_times =
      state.was_compacted && inputs.pre_stitch_hidden != nullptr &&
      !inputs.pre_stitch_hidden->hidden_child_dur.empty() &&
      split_idx >= inputs.pre_stitch_hidden->base_idx &&
      cached.size() - inputs.pre_stitch_hidden->base_idx ==
          inputs.pre_stitch_hidden->hidden_child_dur.size();
  state.restored_events =
      RestoreAndTruncateCachedTrackFrom(cached, split_idx, is_async);
  cached.was_compacted = state.was_compacted;
  for (const auto& [rel_idx, unapplied] : restored_open_rel_indices) {
    state.restored_events[rel_idx].ph = Phase::kDurationBegin;
    if (state.was_compacted && !state.reattribute_compacted_self_times &&
        unapplied > 0.0) {
      state.open_unapplied[&state.restored_events[rel_idx]] = unapplied;
    }
  }
  for (const auto& [rel_idx, unapplied] : restored_retired_rel_indices) {
    state.retired_unapplied[&state.restored_events[rel_idx]] =
        (state.was_compacted && !state.reattribute_compacted_self_times)
            ? unapplied
            : 0.0;
  }
  for (const size_t rel_idx : restored_closed_rel_indices) {
    state.closed_ptrs.insert(&state.restored_events[rel_idx]);
  }
  if (state.reattribute_compacted_self_times) {
    state.hidden_children.reserve(state.restored_events.size());
    const size_t offset = split_idx - inputs.pre_stitch_hidden->base_idx;
    for (size_t k = 0; k < state.restored_events.size(); ++k) {
      state.hidden_children.try_emplace(
          &state.restored_events[k],
          inputs.pre_stitch_hidden->hidden_child_dur[offset + k]);
    }
  }
  if (state.was_compacted) {
    state.restored_meta.reserve(state.restored_events.size());
    const size_t offset = state.reattribute_compacted_self_times
                              ? (split_idx - inputs.pre_stitch_hidden->base_idx)
                              : 0;
    for (size_t k = 0; k < state.restored_events.size(); ++k) {
      // When `reattribute_compacted_self_times` is true, self times are
      // recomputed after repacking; only pin pre-repack levels for entries
      // sitting below a compacted-away ancestor gap or a retired zero-duration
      // proxy so unpinned entries can lift onto shallower rows when repacked.
      if (!state.reattribute_compacted_self_times ||
          inputs.pre_stitch_hidden->needs_level_pin[offset + k]) {
        state.restored_meta.try_emplace(&state.restored_events[k],
                                        saved_meta[k]);
      }
    }
  }
  return state;
}

// Reattaches restored open/retired span metadata, re-attributes compacted self
// times, and retires any active open spans newly enclosed by closing ancestors
// using their post-repack levels.
void ReattachRestoredSuffixMetadataAndRetire(
    CachedThreadTrack& cached, size_t append_base, size_t open_spans_base,
    size_t retired_spans_base,
    absl::Span<const TraceEvent* const> merged_events,
    RestoredSuffixState& state) {
  if ((!state.retired_unapplied.empty() || !state.open_unapplied.empty() ||
       !state.closed_ptrs.empty() || state.reattribute_compacted_self_times) &&
      cached.size() == append_base + merged_events.size()) {
    absl::flat_hash_map<size_t, size_t> new_open_span_by_entry;
    absl::flat_hash_map<size_t, size_t> new_retired_span_by_entry;
    if (!state.open_unapplied.empty() ||
        state.reattribute_compacted_self_times) {
      for (size_t s = open_spans_base; s < cached.open_spans.size(); ++s) {
        new_open_span_by_entry[cached.open_spans[s].entry_idx] = s;
      }
    }
    for (size_t j = 0; j < merged_events.size(); ++j) {
      const size_t new_idx = append_base + j;
      if (const auto it_retired =
              state.retired_unapplied.find(merged_events[j]);
          it_retired != state.retired_unapplied.end()) {
        if (state.reattribute_compacted_self_times) {
          new_retired_span_by_entry[new_idx] = cached.retired_open_spans.size();
        }
        cached.retired_open_spans.push_back(CachedThreadTrack::OpenSpan{
            .entry_idx = new_idx,
            .name_id = cached.entry_name_ids[new_idx],
            .start_ts = cached.entries.entry_start_times[new_idx],
            .current_end_ts = cached.entries.entry_start_times[new_idx] +
                              cached.entries.entry_total_times[new_idx],
            .unapplied_children_dur = it_retired->second,
            .relative_level =
                static_cast<int>(cached.entries.entry_levels[new_idx]),
        });
      }
      if (const auto it_unapplied = state.open_unapplied.find(merged_events[j]);
          it_unapplied != state.open_unapplied.end()) {
        if (const auto it_os = new_open_span_by_entry.find(new_idx);
            it_os != new_open_span_by_entry.end()) {
          cached.open_spans[it_os->second].unapplied_children_dur +=
              it_unapplied->second;
        }
      }
      if (state.closed_ptrs.contains(merged_events[j])) {
        const Microseconds start = cached.entries.entry_start_times[new_idx];
        state.post_repack_closed_ancestors.push_back(
            {static_cast<int>(cached.entries.entry_levels[new_idx]), start,
             start + cached.entries.entry_total_times[new_idx]});
      }
    }
    if (state.reattribute_compacted_self_times) {
      ReattributeCompactedSuffixSelfTimes(
          cached, append_base, open_spans_base, retired_spans_base,
          merged_events, state.hidden_children, new_open_span_by_entry,
          new_retired_span_by_entry);
    }
  }
  if (!state.post_repack_closed_ancestors.empty() &&
      !cached.open_spans.empty()) {
    size_t write = 0;
    for (size_t s = 0; s < cached.open_spans.size(); ++s) {
      const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
      const Microseconds full_dur =
          os.entry_idx < cached.size()
              ? cached.entries.entry_total_times[os.entry_idx]
              : 0.0;
      if (IsRetiredByClosingAncestor(state.post_repack_closed_ancestors, os,
                                     full_dur)) {
        cached.retired_open_spans.push_back(os);
      } else {
        if (write != s) cached.open_spans[write] = cached.open_spans[s];
        ++write;
      }
    }
    cached.open_spans.resize(write);
  }
  if (cached.open_spans.size() > 1) {
    absl::c_sort(cached.open_spans, [](const CachedThreadTrack::OpenSpan& a,
                                       const CachedThreadTrack::OpenSpan& b) {
      return a.relative_level < b.relative_level;
    });
  }
}

void RepackCachedTrackSuffix(CachedThreadTrack& cached, bool is_async,
                             size_t split_idx,
                             absl::Span<const TraceEvent* const> new_events,
                             TraceInformation<TraceEvent>& trace_info,
                             absl::string_view thread_group_name,
                             const SuffixRepackInputs& inputs = {}) {
  RestoredSuffixState state =
      CaptureAndTruncateSuffixForRepack(cached, is_async, split_idx, inputs);
  std::vector<const TraceEvent*> merged_events;
  merged_events.reserve(state.restored_events.size() + new_events.size());
  for (const TraceEvent& ev : state.restored_events) {
    merged_events.push_back(&ev);
  }
  merged_events.insert(merged_events.end(), new_events.begin(),
                       new_events.end());
  const auto restored_end =
      merged_events.begin() +
      static_cast<ptrdiff_t>(state.restored_events.size());
  if (!std::is_sorted(merged_events.begin(), restored_end,
                      CompareTraceEventsForLayout)) {
    std::stable_sort(merged_events.begin(), restored_end,
                     CompareTraceEventsForLayout);
  }
  std::inplace_merge(merged_events.begin(), restored_end, merged_events.end(),
                     CompareTraceEventsForLayout);
  const size_t append_base = cached.size();
  const size_t open_spans_base = cached.open_spans.size();
  const size_t retired_spans_base = cached.retired_open_spans.size();
  AppendToCachedThreadTrack(
      cached, merged_events, trace_info, thread_group_name,
      /*proxy_fixed_levels=*/{}, /*proxy_self_times_out=*/nullptr,
      !state.restored_meta.empty() ? &state.restored_meta : nullptr);
  ReattachRestoredSuffixMetadataAndRetire(cached, append_base, open_spans_base,
                                          retired_spans_base, merged_events,
                                          state);
}

// Deduplicates split pieces in `new_events` in arrival order before sorting:
// within a `(ts, name)` key, an active in-batch `Begin` is superseded by a
// longer/later `Begin` or a closing `End`, while distinct same-key spans (such
// as `[End_1(0), Begin_2(80)]` or `[End_1(0), End_2(80)]`) are preserved.
// Returns true if `new_events` contains any split pieces.
bool DeduplicateSplitPiecesInArrivalOrder(
    std::vector<const TraceEvent*>& new_events) {
  const bool has_split_piece =
      absl::c_any_of(new_events, [](const TraceEvent* ev) {
        return ev->ph == Phase::kDurationBegin || ev->ph == Phase::kDurationEnd;
      });
  if (!has_split_piece) return false;
  if (new_events.size() <= 1) return true;

  using SplitKey = std::pair<Microseconds, absl::string_view>;
  std::vector<uint8_t> keep(new_events.size(), 1);
  absl::flat_hash_map<SplitKey, size_t> open_begin;
  bool dropped_any = false;
  for (size_t i = 0; i < new_events.size(); ++i) {
    const TraceEvent* ev = new_events[i];
    if (ev->ph != Phase::kDurationBegin && ev->ph != Phase::kDurationEnd) {
      continue;
    }
    const SplitKey key{ev->ts, ev->name};
    if (ev->ph == Phase::kDurationBegin) {
      auto [it, inserted] = open_begin.try_emplace(key, i);
      if (!inserted) {
        if (ev->dur >= new_events[it->second]->dur) {
          keep[it->second] = 0;
          it->second = i;
        } else {
          keep[i] = 0;
        }
        dropped_any = true;
      }
    } else {
      if (const auto it = open_begin.find(key); it != open_begin.end()) {
        keep[it->second] = 0;
        open_begin.erase(it);
        dropped_any = true;
      }
    }
  }
  if (!dropped_any) return true;
  size_t write_idx = 0;
  for (size_t i = 0; i < new_events.size(); ++i) {
    if (keep[i]) new_events[write_idx++] = new_events[i];
  }
  new_events.resize(write_idx);
  return true;
}

// Sorts `new_events` by `CompareTraceEventsForLayout` while preserving
// post-dedup arrival order across multiple surviving split pieces sharing
// `(ts, name)` so an earlier `End_1` stays ahead of a later longer `Begin_2` or
// `End_2` when matching them with open spans. The events left to lay out are
// sorted for layout again afterwards (`SortTraceEventsForLayout()`).
void SortNewEventsPreservingSameKeySplitOrder(
    std::vector<const TraceEvent*>& new_events, bool has_split_piece) {
  using SplitKey = std::pair<Microseconds, absl::string_view>;
  absl::flat_hash_map<SplitKey, std::vector<const TraceEvent*>> arrival_order;
  if (has_split_piece && new_events.size() > 1) {
    absl::flat_hash_map<SplitKey, size_t> first_idx;
    for (size_t i = 0; i < new_events.size(); ++i) {
      const TraceEvent* ev = new_events[i];
      if (ev->ph != Phase::kDurationBegin && ev->ph != Phase::kDurationEnd) {
        continue;
      }
      const SplitKey key{ev->ts, ev->name};
      auto [it, inserted] = first_idx.try_emplace(key, i);
      if (!inserted) {
        std::vector<const TraceEvent*>& seq = arrival_order[key];
        if (seq.empty()) seq.push_back(new_events[it->second]);
        seq.push_back(ev);
      }
    }
  }
  if (!std::is_sorted(new_events.begin(), new_events.end(),
                      CompareTraceEventsForLayout)) {
    absl::c_stable_sort(new_events, CompareTraceEventsForLayout);
  }
  if (arrival_order.empty()) return;
  absl::flat_hash_map<SplitKey, size_t> cursor;
  cursor.reserve(arrival_order.size());
  for (const TraceEvent*& ev : new_events) {
    if (ev->ph != Phase::kDurationBegin && ev->ph != Phase::kDurationEnd) {
      continue;
    }
    const SplitKey key{ev->ts, ev->name};
    const auto it = arrival_order.find(key);
    if (it == arrival_order.end()) continue;
    size_t& pos = cursor[key];
    ev = it->second[pos++];
  }
}

// Stable-sorts `events` by `CompareTraceEventsForLayout`, which laying them
// out requires, unless they already are.
void SortTraceEventsForLayout(std::vector<const TraceEvent*>& events) {
  if (!std::is_sorted(events.begin(), events.end(),
                      CompareTraceEventsForLayout)) {
    absl::c_stable_sort(events, CompareTraceEventsForLayout);
  }
}

// Returns true if `matched.remaining_new_events` (sorted for layout) must be
// repacked with the entries of `cached` rather than stitched after them: when
// the first one starts before the trailing entry, or at its start but longer.
// An active zero-duration open proxy stays ahead of same-timestamp children,
// unless it closes or retires in this slice; one that grows in this slice is
// repacked if still shorter than the first remaining event.
bool NeedsOutOfOrderRepack(const CachedThreadTrack& cached,
                           const MatchedOpenSpanEvents& matched) {
  if (matched.remaining_new_events.empty() || cached.empty()) return false;
  const TraceEvent* first_new = matched.remaining_new_events.front();
  const size_t back_idx = cached.size() - 1;
  const Microseconds back_ts = cached.entries.entry_start_times[back_idx];
  const Microseconds back_dur = cached.entries.entry_total_times[back_idx];
  if (first_new->ts < back_ts) return true;
  if (first_new->ts != back_ts || first_new->dur <= back_dur) return false;
  // The trailing entry is closed or non-zero.
  if (back_dur != 0.0) return true;
  for (size_t s = 0; s < cached.open_spans.size(); ++s) {
    const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
    if (os.entry_idx != back_idx) continue;
    const TraceEvent* update = matched.matched_ev[s];
    if (update != nullptr && update->ph == Phase::kDurationEnd) return true;
    const Microseconds full_dur =
        update != nullptr ? std::max(back_dur, update->dur) : back_dur;
    if (full_dur > 0.0 && first_new->dur > full_dur) return true;
    return IsRetiredByClosingAncestor(
        GetClosedSpanBounds(cached, matched.matched_ev), os, full_dur);
  }
  return true;
}

void RebuildPrefixMaxEndTimes(CachedThreadTrack& cached) {
  Microseconds running_max = std::numeric_limits<Microseconds>::lowest();
  for (size_t i = 0; i < cached.size(); ++i) {
    running_max =
        std::max(running_max, cached.entries.entry_start_times[i] +
                                  cached.entries.entry_total_times[i]);
    cached.prefix_max_end_times[i] = running_max;
  }
}

// Returns the post-stitch duration of `cached.open_spans[s]` after applying
// `matched_ev[s]`, matching `StitchOpenSpansInCachedTrack`.
Microseconds PostMatchOpenSpanDuration(
    const CachedThreadTrack& cached,
    absl::Span<const TraceEvent* const> matched_ev, size_t s) {
  const size_t entry_idx = cached.open_spans[s].entry_idx;
  const Microseconds old_dur = entry_idx < cached.size()
                                   ? cached.entries.entry_total_times[entry_idx]
                                   : 0.0;
  return (s < matched_ev.size() && matched_ev[s] != nullptr)
             ? std::max(old_dur, matched_ev[s]->dur)
             : old_dur;
}

struct OpenSpanGrowthContext {
  CachedThreadTrack& cached;
  const MatchedOpenSpanEvents& matched;
  std::vector<Microseconds> updated_durs;
  std::vector<Microseconds> updated_ends;
  absl::flat_hash_map<size_t, size_t> open_span_by_entry;
  std::vector<uint8_t> seen_level;
  bool prefix_max_refreshed = false;

  OpenSpanGrowthContext(CachedThreadTrack& cached_in,
                        const MatchedOpenSpanEvents& matched_in)
      : cached(cached_in),
        matched(matched_in),
        updated_durs(cached_in.open_spans.size(), 0.0),
        updated_ends(cached_in.open_spans.size(), 0.0) {
    const size_t num_open = cached.open_spans.size();
    open_span_by_entry.reserve(num_open);
    for (size_t s = 0; s < num_open; ++s) {
      const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
      open_span_by_entry.try_emplace(os.entry_idx, s);
      const Microseconds full_dur =
          PostMatchOpenSpanDuration(cached, matched.matched_ev, s);
      updated_durs[s] = full_dur;
      updated_ends[s] = os.start_ts + full_dur;
    }
  }

  Microseconds UpdatedDurOfEntry(size_t idx) const {
    if (const auto it = open_span_by_entry.find(idx);
        it != open_span_by_entry.end()) {
      return updated_durs[it->second];
    }
    return cached.entries.entry_total_times[idx];
  }

  bool IsOpenEntry(size_t idx) const {
    return open_span_by_entry.contains(idx);
  }

  bool IsStillOpenEntry(size_t idx) const {
    const auto it = open_span_by_entry.find(idx);
    if (it == open_span_by_entry.end()) return false;
    const TraceEvent* ev = matched.matched_ev[it->second];
    return ev == nullptr || ev->ph != Phase::kDurationEnd;
  }
};

// Rewinds `split_idx` across all contiguous preceding entries at `start_ts`
// overtaken by an open span growing to `full_dur`.
size_t RewindOvertakenSameStartSplitIndex(const OpenSpanGrowthContext& ctx,
                                          size_t entry_idx,
                                          Microseconds start_ts,
                                          Microseconds full_dur,
                                          size_t split_idx) {
  const FlameChartTimelineData& e = ctx.cached.entries;
  for (size_t pred = std::min(entry_idx, split_idx);
       pred > 0 && e.entry_start_times[pred - 1] == start_ts; --pred) {
    if (ctx.UpdatedDurOfEntry(pred - 1) < full_dur) {
      split_idx = pred - 1;
    }
  }
  return split_idx;
}

// Lowers `split_idx` if a growing open span `os` escapes an earlier enclosing
// active open span or an earlier already-closed ancestor.
size_t EscapedAncestorSplitIndex(OpenSpanGrowthContext& ctx,
                                 const CachedThreadTrack::OpenSpan& os,
                                 Microseconds old_end, Microseconds new_end,
                                 size_t split_idx) {
  const FlameChartTimelineData& e = ctx.cached.entries;
  const size_t n = ctx.cached.size();
  const size_t num_open = ctx.cached.open_spans.size();
  for (size_t a = 0; a < num_open; ++a) {
    const CachedThreadTrack::OpenSpan& anc = ctx.cached.open_spans[a];
    if (anc.entry_idx >= os.entry_idx || anc.entry_idx >= split_idx) continue;
    if (anc.start_ts > os.start_ts + kPicosecondRoundingToleranceUs) continue;
    const Microseconds a_old_dur = e.entry_total_times[anc.entry_idx];
    const Microseconds a_old_end = anc.start_ts + a_old_dur;
    const bool a_closing = ctx.matched.matched_ev[a] != nullptr &&
                           ctx.matched.matched_ev[a]->ph == Phase::kDurationEnd;
    const bool a_was_enclosing =
        (a_old_dur > 0.0 &&
         a_old_end + kPicosecondRoundingToleranceUs >= old_end) ||
        (a_old_dur == 0.0 && (ctx.updated_durs[a] > 0.0 || a_closing));
    if (a_was_enclosing &&
        new_end > ctx.updated_ends[a] + kPicosecondRoundingToleranceUs) {
      split_idx = std::min(split_idx, anc.entry_idx);
    }
  }
  const uint16_t os_level = e.entry_levels[os.entry_idx];
  if (os_level == 0) return split_idx;
  auto check_closed_ancestor = [&](size_t j) {
    if (j >= split_idx || ctx.IsOpenEntry(j)) return;
    const Microseconds j_start = e.entry_start_times[j];
    const Microseconds j_end = j_start + e.entry_total_times[j];
    if (j_start <= os.start_ts + kPicosecondRoundingToleranceUs &&
        old_end <= j_end + kPicosecondRoundingToleranceUs &&
        new_end > j_end + kPicosecondRoundingToleranceUs) {
      split_idx = j;
    }
  };
  ctx.seen_level.assign(os_level, 0);
  size_t remaining_levels = os_level;
  for (uint16_t lvl = 0; lvl < os_level; ++lvl) {
    if (lvl >= ctx.cached.rightmost_entry_by_row.size() ||
        ctx.cached.rightmost_entry_by_row[lvl] >= n) {
      ctx.seen_level[lvl] = 1;
      --remaining_levels;
    } else if (ctx.cached.rightmost_entry_by_row[lvl] < os.entry_idx) {
      check_closed_ancestor(ctx.cached.rightmost_entry_by_row[lvl]);
      ctx.seen_level[lvl] = 1;
      --remaining_levels;
    }
  }
  if (remaining_levels == 0) return split_idx;
  // Refresh `prefix_max_end_times` at most once per batch so the backward scan
  // stops as soon as no earlier entry can possibly reach `old_end`, avoiding
  // full-prefix scans when a shallower row has a compacted-away ancestor gap.
  if (!ctx.prefix_max_refreshed) {
    RebuildPrefixMaxEndTimes(ctx.cached);
    ctx.prefix_max_refreshed = true;
  }
  for (size_t j = os.entry_idx; j-- > 0 && remaining_levels > 0;) {
    if (ctx.cached.prefix_max_end_times[j] + kPicosecondRoundingToleranceUs <
        old_end) {
      break;
    }
    const uint16_t j_lvl = e.entry_levels[j];
    if (j_lvl >= os_level || ctx.seen_level[j_lvl]) continue;
    ctx.seen_level[j_lvl] = 1;
    --remaining_levels;
    check_closed_ancestor(j);
  }
  return split_idx;
}

// Returns true if a non-growing closing positive-duration open span has a
// closed zero-duration entry nested on a deeper row at its close boundary
// `new_end` (which must lift to a sibling row to match single-pass layout).
bool HasClosedZeroDurBoundaryChild(const OpenSpanGrowthContext& ctx,
                                   const CachedThreadTrack::OpenSpan& os,
                                   Microseconds new_end) {
  const FlameChartTimelineData& e = ctx.cached.entries;
  const uint16_t os_level = e.entry_levels[os.entry_idx];
  const auto lower_it = std::lower_bound(
      e.entry_start_times.begin() + static_cast<ptrdiff_t>(os.entry_idx + 1),
      e.entry_start_times.end(), new_end - kPicosecondRoundingToleranceUs);
  const size_t n = ctx.cached.size();
  for (size_t j = static_cast<size_t>(lower_it - e.entry_start_times.begin());
       j < n; ++j) {
    if (e.entry_start_times[j] > new_end + kPicosecondRoundingToleranceUs) {
      break;
    }
    if (e.entry_levels[j] > os_level && e.entry_total_times[j] == 0.0 &&
        !ctx.IsStillOpenEntry(j)) {
      return true;
    }
  }
  return false;
}

// Returns true if a zero-duration open span (which previously reserved
// `effective_end = max()`) resolves to `new_end` short of a later cached entry
// or closes at/before a later closed zero-duration entry on a deeper row.
bool ZeroDurOpenSpanNeedsRepack(const OpenSpanGrowthContext& ctx,
                                const CachedThreadTrack::OpenSpan& os,
                                bool is_closing, Microseconds new_end) {
  const FlameChartTimelineData& e = ctx.cached.entries;
  const size_t n = ctx.cached.size();
  for (size_t row = 0; row < ctx.cached.rightmost_entry_by_row.size(); ++row) {
    const size_t r_idx = ctx.cached.rightmost_entry_by_row[row];
    if (r_idx <= os.entry_idx || r_idx >= n) continue;
    const Microseconds r_start = e.entry_start_times[r_idx];
    const Microseconds r_dur = e.entry_total_times[r_idx];
    if (r_start + r_dur > new_end + kPicosecondRoundingToleranceUs) {
      return true;
    }
    if (!is_closing || r_dur != 0.0 ||
        r_start + kPicosecondRoundingToleranceUs < new_end) {
      continue;
    }
    if (!ctx.IsStillOpenEntry(r_idx)) return true;
    // The row ends in a still-open zero-duration span at `>= new_end`; scan
    // back while entries still start at `>= new_end` to catch any closed
    // zero-duration entry stranded behind it on `row`.
    for (size_t j = r_idx; j > os.entry_idx + 1;) {
      --j;
      if (e.entry_start_times[j] + kPicosecondRoundingToleranceUs < new_end) {
        break;
      }
      if (e.entry_levels[j] == row && e.entry_total_times[j] == 0.0 &&
          !ctx.IsStillOpenEntry(j)) {
        return true;
      }
    }
  }
  return false;
}

// Returns true if a positive-duration open span growing from `old_end` to
// `new_end` crosses any later cached entry whose end time exceeded `old_end`.
bool PositiveDurOpenSpanCrossesLaterEntry(const OpenSpanGrowthContext& ctx,
                                          const CachedThreadTrack::OpenSpan& os,
                                          Microseconds old_end,
                                          Microseconds new_end) {
  const FlameChartTimelineData& e = ctx.cached.entries;
  const size_t n = ctx.cached.size();
  bool has_later_entry_past_old_end = false;
  for (size_t row = 0; row < ctx.cached.rightmost_entry_by_row.size(); ++row) {
    const size_t r_idx = ctx.cached.rightmost_entry_by_row[row];
    if (r_idx > os.entry_idx && r_idx < n &&
        e.entry_start_times[r_idx] + e.entry_total_times[r_idx] >
            old_end + kPicosecondRoundingToleranceUs) {
      if (e.entry_start_times[r_idx] <=
          new_end + kPicosecondRoundingToleranceUs) {
        return true;
      }
      has_later_entry_past_old_end = true;
    }
  }
  if (!has_later_entry_past_old_end) return false;
  const auto upper_it = std::upper_bound(
      e.entry_start_times.begin() + static_cast<ptrdiff_t>(os.entry_idx + 1),
      e.entry_start_times.end(), new_end + kPicosecondRoundingToleranceUs);
  const size_t upper_idx =
      static_cast<size_t>(upper_it - e.entry_start_times.begin());
  for (size_t j = os.entry_idx + 1; j < upper_idx; ++j) {
    if (e.entry_start_times[j] + e.entry_total_times[j] >
        old_end + kPicosecondRoundingToleranceUs) {
      return true;
    }
  }
  return false;
}

struct OpenSpanGrowthRepackResult {
  size_t split_idx = 0;
  bool prefix_max_refreshed = false;
};

// Returns the smallest cached entry index that must be repacked when an active
// open span grows past a later cached entry whose end time exceeded its
// previous end time, overtakes earlier same-start entries, escapes an earlier
// enclosing ancestor whose post-update end time is smaller, resolves a
// zero-duration unbounded proxy short of later entries, or closes with a
// closed zero-duration boundary child nested beneath it. Returns
// `split_idx == cached.size()` if in-place stitching preserves layout and self
// times. May lazily refresh `cached.prefix_max_end_times` when a backward
// closed-ancestor scan is needed; sets `prefix_max_refreshed` when it does so
// callers can avoid repeating the O(N) rebuild.
OpenSpanGrowthRepackResult OpenSpanGrowthRepackSplitIndex(
    CachedThreadTrack& cached, const MatchedOpenSpanEvents& matched) {
  const size_t n = cached.size();
  if (n == 0) return {.split_idx = 0, .prefix_max_refreshed = false};
  OpenSpanGrowthContext ctx(cached, matched);
  const FlameChartTimelineData& e = cached.entries;
  const size_t num_open = cached.open_spans.size();
  size_t split_idx = n;
  for (size_t s = 0; s < num_open; ++s) {
    const TraceEvent* ev = matched.matched_ev[s];
    if (ev == nullptr) continue;
    const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
    if (os.entry_idx >= n) continue;
    const Microseconds old_dur = e.entry_total_times[os.entry_idx];
    const Microseconds full_dur = ctx.updated_durs[s];
    const Microseconds old_end = os.start_ts + old_dur;
    const Microseconds new_end = ctx.updated_ends[s];
    const bool grew = new_end > old_end + kPicosecondRoundingToleranceUs;
    const bool is_closing = ev->ph == Phase::kDurationEnd;
    if (!grew && !is_closing) continue;

    if (grew) {
      split_idx = RewindOvertakenSameStartSplitIndex(
          ctx, os.entry_idx, os.start_ts, full_dur, split_idx);
      split_idx =
          EscapedAncestorSplitIndex(ctx, os, old_end, new_end, split_idx);
    }
    if (os.entry_idx >= split_idx) continue;
    if (old_dur <= 0.0) {
      if (ZeroDurOpenSpanNeedsRepack(ctx, os, is_closing, new_end)) {
        split_idx = std::min(split_idx, os.entry_idx);
      }
    } else if (!grew) {
      if (HasClosedZeroDurBoundaryChild(ctx, os, new_end)) {
        split_idx = std::min(split_idx, os.entry_idx);
      }
    } else if (PositiveDurOpenSpanCrossesLaterEntry(ctx, os, old_end,
                                                    new_end)) {
      split_idx = std::min(split_idx, os.entry_idx);
    }
  }
  return {.split_idx = split_idx,
          .prefix_max_refreshed = ctx.prefix_max_refreshed};
}

// Expands an initial repack `split_idx` backward so the retained prefix
// `[0, split_idx)` does not overlap `[split_idx, cached.size())` or
// `remaining_new_events`, includes equal-start predecessors of `split_idx` and
// `remaining_new_events.front()`, and pulls in any zero-duration or
// boundary-touching active open spans. When `matched_ev` is non-empty
// (pre-stitch), open-span end times use their post-stitch durations.
size_t ExpandRepackSplitIndex(
    const CachedThreadTrack& cached, size_t initial_split_idx,
    absl::Span<const TraceEvent* const> remaining_new_events,
    absl::Span<const TraceEvent* const> matched_ev = {}) {
  size_t split_idx = initial_split_idx;
  if (split_idx < cached.size()) {
    split_idx = std::min(
        split_idx, FindNonOverlappingPrefixSplitIndex(
                       cached, cached.entries.entry_start_times[split_idx],
                       std::numeric_limits<Microseconds>::max()));
  }
  if (!remaining_new_events.empty()) {
    split_idx =
        std::min(split_idx, FindNonOverlappingPrefixSplitIndex(
                                cached, remaining_new_events.front()->ts,
                                remaining_new_events.front()->dur));
  }
  for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
    if (os.entry_idx < cached.size() &&
        cached.entries.entry_total_times[os.entry_idx] == 0.0) {
      split_idx = std::min(split_idx, os.entry_idx);
    }
  }
  if (split_idx >= cached.size()) return split_idx;
  // Restore the non-overlapping prefix invariant after pulling in any
  // zero-duration open spans, and include enclosing or boundary-touching
  // active open spans so repacked suffix entries cannot drop onto their rows.
  while (split_idx > 0) {
    const size_t prev_split = split_idx;
    while (split_idx > 0 && cached.prefix_max_end_times[split_idx - 1] >
                                cached.entries.entry_start_times[split_idx]) {
      --split_idx;
    }
    const Microseconds suffix_start =
        remaining_new_events.empty()
            ? cached.entries.entry_start_times[split_idx]
            : std::min(cached.entries.entry_start_times[split_idx],
                       remaining_new_events.front()->ts);
    for (size_t s = 0; s < cached.open_spans.size(); ++s) {
      const CachedThreadTrack::OpenSpan& os = cached.open_spans[s];
      if (os.entry_idx >= split_idx) continue;
      Microseconds span_end;
      bool is_zero_dur;
      if (s < matched_ev.size()) {
        const Microseconds post_dur =
            PostMatchOpenSpanDuration(cached, matched_ev, s);
        span_end = os.start_ts + post_dur;
        is_zero_dur = (post_dur == 0.0);
      } else {
        span_end = os.current_end_ts;
        is_zero_dur = (cached.entries.entry_total_times[os.entry_idx] == 0.0);
      }
      if (is_zero_dur ||
          span_end + kPicosecondRoundingToleranceUs >= suffix_start) {
        split_idx = std::min(split_idx, os.entry_idx);
      }
    }
    if (split_idx == prev_split) break;
  }
  return split_idx;
}

// Merges `new_events` into `cached` and, when `allow_compaction` is true,
// compacts `cached` if it exceeds the per-track budget. Returns true if
// compaction dropped any entries.
bool UpdateCachedTrackIncremental(
    CachedThreadTrack& cached, bool is_async,
    std::vector<const TraceEvent*>& new_events,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name, bool allow_compaction = true,
    const absl::flat_hash_set<EventId>* pinned_event_ids = nullptr,
    bool* removed_open_spans = nullptr) {
  if (new_events.empty()) return false;
  if (ApplyOpenSpanCancellations(cached, new_events) &&
      removed_open_spans != nullptr) {
    *removed_open_spans = true;
  }
  if (new_events.empty()) return false;
  const bool has_split_piece = DeduplicateSplitPiecesInArrivalOrder(new_events);
  SortNewEventsPreservingSameKeySplitOrder(new_events, has_split_piece);
  RemoveMatchedRetiredOpenSpans(cached, new_events);
  size_t open_span_repack_split_idx = cached.size();
  std::vector<size_t> newly_closed_entry_indices;
  std::vector<size_t> newly_retired_entry_indices;
  PreStitchHiddenChildren pre_stitch_hidden;
  if (!cached.open_spans.empty()) {
    MatchedOpenSpanEvents matched = MatchOpenSpanEvents(cached, new_events);
    // Matching needed the arrival order of same-key split pieces, which can
    // break the layout order of the remaining events (e.g. `[Child(10, 30),
    // Begin(10, 50)]` once `End(10, 0)` of the same key as `Begin` matched).
    SortTraceEventsForLayout(matched.remaining_new_events);
    const OpenSpanGrowthRepackResult growth_repack =
        OpenSpanGrowthRepackSplitIndex(cached, matched);
    open_span_repack_split_idx = growth_repack.split_idx;
    const bool needs_out_of_order_repack =
        open_span_repack_split_idx < cached.size() ||
        NeedsOutOfOrderRepack(cached, matched);
    if (!needs_out_of_order_repack) {
      StitchOpenSpansInCachedTrack(cached, matched.matched_ev,
                                   matched.remaining_new_events, trace_info,
                                   thread_group_name);
      return allow_compaction &&
             CompactCachedThreadTrackIfNeeded(
                 cached, kDefaultMaxTrackEvents, kDefaultTargetTrackEvents,
                 kDefaultTailKeepEvents, pinned_event_ids);
    }
    for (size_t s = 0; s < cached.open_spans.size(); ++s) {
      if (matched.matched_ev[s] != nullptr &&
          matched.matched_ev[s]->ph == Phase::kDurationEnd) {
        newly_closed_entry_indices.push_back(cached.open_spans[s].entry_idx);
      }
    }
    if (cached.was_compacted && open_span_repack_split_idx < cached.size()) {
      // Earlier in-place stitches only raise `prefix_max_end_times.back()`;
      // refresh the full prefix-max array before computing `pre_split_idx` so
      // `pre_split_idx <= split_idx` always holds after post-stitch refresh.
      if (!growth_repack.prefix_max_refreshed) {
        RebuildPrefixMaxEndTimes(cached);
      }
      const size_t pre_split_idx = ExpandRepackSplitIndex(
          cached, open_span_repack_split_idx, matched.remaining_new_events,
          matched.matched_ev);
      pre_stitch_hidden = ComputePreStitchHiddenChildren(cached, pre_split_idx);
    }
    // Apply matched open-span updates/closes in place first, then fall through
    // to suffix repacking so `entry_start_times` stays sorted without overlaps.
    const size_t retired_before_stitch = cached.retired_open_spans.size();
    StitchOpenSpansInCachedTrack(cached, matched.matched_ev,
                                 /*remaining_new_events=*/{}, trace_info,
                                 thread_group_name);
    for (size_t r = retired_before_stitch; r < cached.retired_open_spans.size();
         ++r) {
      newly_retired_entry_indices.push_back(
          cached.retired_open_spans[r].entry_idx);
    }
    RebuildPrefixMaxEndTimes(cached);
    new_events = std::move(matched.remaining_new_events);
  }
  SortTraceEventsForLayout(new_events);
  const size_t split_idx =
      ExpandRepackSplitIndex(cached, open_span_repack_split_idx, new_events);
  if (split_idx == cached.size()) {
    AppendToCachedThreadTrack(cached, new_events, trace_info,
                              thread_group_name);
  } else {
    RepackCachedTrackSuffix(
        cached, is_async, split_idx, new_events, trace_info, thread_group_name,
        SuffixRepackInputs{
            .newly_closed_entry_indices = newly_closed_entry_indices,
            .newly_retired_entry_indices = newly_retired_entry_indices,
            .pre_stitch_hidden = pre_stitch_hidden.hidden_child_dur.empty()
                                     ? nullptr
                                     : &pre_stitch_hidden,
        });
  }
  return allow_compaction &&
         CompactCachedThreadTrackIfNeeded(
             cached, kDefaultMaxTrackEvents, kDefaultTargetTrackEvents,
             kDefaultTailKeepEvents, pinned_event_ids);
}

// Re-evaluates HLO module associations for cached entries in `cached` starting
// at or after `min_dirty_xla_ts` when the process's `XLA Modules` track is
// modified by a later incremental batch. Entries whose original `TraceEvent`
// explicitly specified `kHloModule` in `args` (`kRawArgHadHloModule`) are
// left unchanged.
void RefreshCachedTrackHloModules(
    CachedThreadTrack& cached, const TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_name, Microseconds min_dirty_xla_ts) {
  const bool is_xla_ops_thread = thread_name == kXlaOps;
  const bool is_source_thread = thread_name == kSourceCode;
  const bool is_data_motion_layer = thread_name == kComputeUtilization ||
                                    thread_name == kDataMotionLayersUtilization;
  if (!is_xla_ops_thread && !is_source_thread && !is_data_motion_layer) return;

  const size_t n = cached.size();
  if (n == 0) return;
  FlameChartTimelineData& e = cached.entries;
  auto it_start = absl::c_lower_bound(e.entry_start_times, min_dirty_xla_ts);
  const size_t start_i =
      static_cast<size_t>(it_start - e.entry_start_times.begin());
  if (start_i >= n) return;

  const TrackSpanSource module_src = ResolveTrackSpanSource(
      cached.pid, trace_info.xla_modules_tids, trace_info);
  size_t module_cursor = 0;
  Microseconds last_module_lookup_ts =
      std::numeric_limits<Microseconds>::lowest();
  for (size_t i = start_i; i < n; ++i) {
    if ((cached.raw_arg_flags[i] & CachedThreadTrack::kRawArgHadHloModule) !=
        0) {
      continue;
    }
    const absl::string_view module_name = LookupTrackSpanAtTimestamp(
        module_src, module_cursor, last_module_lookup_ts,
        e.entry_start_times[i]);
    e.entry_hlo_module_indices[i] = cached.module_interner.Intern(module_name);
  }
}

// Re-evaluates HLO op associations for cached `Source code` entries in `cached`
// starting at or after `min_dirty_xla_ops_ts` when the process's `XLA Ops`
// track is modified by a later incremental batch.
void RefreshCachedTrackHloOps(CachedThreadTrack& cached,
                              const TraceInformation<TraceEvent>& trace_info,
                              absl::string_view thread_name,
                              Microseconds min_dirty_xla_ops_ts) {
  if (thread_name != kSourceCode) return;

  const size_t n = cached.size();
  FlameChartTimelineData& e = cached.entries;
  auto it_start =
      absl::c_lower_bound(e.entry_start_times, min_dirty_xla_ops_ts);
  const size_t start_i =
      static_cast<size_t>(it_start - e.entry_start_times.begin());
  if (start_i >= n) return;

  const TrackSpanSource op_src =
      ResolveTrackSpanSource(cached.pid, trace_info.xla_ops_tids, trace_info);
  size_t op_cursor = 0;
  Microseconds last_op_lookup_ts = std::numeric_limits<Microseconds>::lowest();
  for (size_t i = start_i; i < n; ++i) {
    if ((cached.raw_arg_flags[i] & CachedThreadTrack::kRawArgHadHloOp) != 0) {
      continue;
    }
    const absl::string_view op_name = LookupTrackSpanAtTimestamp(
        op_src, op_cursor, last_op_lookup_ts, e.entry_start_times[i],
        /*default_name=*/"");
    e.entry_hlo_op_indices[i] = cached.op_interner.Intern(op_name);
  }
}

template <typename CacheMap, typename Key>
CachedThreadTrack& GetOrBuildCachedTrack(
    CacheMap& cache_map, const Key& cache_key,
    absl::Span<const TraceEvent* const> events,
    TraceInformation<TraceEvent>& trace_info,
    absl::string_view thread_group_name) {
  auto it = cache_map.find(cache_key);
  if (it == cache_map.end()) {
    it = cache_map
             .emplace(cache_key, BuildCachedThreadTrack(events, trace_info,
                                                        thread_group_name))
             .first;
  }
  return it->second;
}

struct TimelineBuildContext {
  TraceInformation<TraceEvent>& trace_info;
  const ExpandedStateMap& expanded_states;
  const ObservedTrackLevels& observed_track_levels;
  const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads;
  const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
      known_counters;
  const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
      known_async_tracks;
  FlameChartTimelineData& data;
  TimeBounds& bounds;
  absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo>&
      thread_levels;
  AsyncTrackLevels& async_track_levels;
  int current_level = 0;
  bool is_initial_incremental_load = false;
};

struct TecTrackEvents {
  ThreadId tid = 0;
  absl::Span<const TraceEvent* const> events;
};

struct ThreadTrackOptions {
  int parent_index = -1;
  // When set, populates a named async track instead of a sync thread track.
  std::optional<absl::string_view> async_track_name = std::nullopt;
  bool is_tec_subtrack = false;
};

void PopulateThreadTrack(TimelineBuildContext& ctx, ProcessId pid, ThreadId tid,
                         absl::Span<const TraceEvent* const> events,
                         const std::string& process_group_name,
                         const ThreadTrackOptions& options = {}) {
  const bool is_async = options.async_track_name.has_value();
  std::string thread_group_name;
  if (is_async) {
    thread_group_name = std::string(*options.async_track_name);
  } else {
    thread_group_name = GetResolvedThreadName(ctx.trace_info, pid, tid);
  }

  const int nesting_level =
      options.is_tec_subtrack ? kSubTrackNestingLevel : kThreadNestingLevel;
  const std::string parent_group_name =
      options.is_tec_subtrack
          ? MakeScopedParentName(process_group_name, kTecTracksGroupName)
          : process_group_name;

  int child_index = static_cast<int>(ctx.data.groups.size());
  ctx.data.groups.push_back({.type = Group::Type::kFlame,
                             .name = thread_group_name,
                             .start_level = ctx.current_level,
                             .nesting_level = nesting_level,
                             .expanded = false,
                             .parent_index = options.parent_index,
                             .is_async = is_async,
                             .pid = pid,
                             .tid = tid});
  if (!is_async) {
    ctx.trace_info.htv_hints.ApplyTo(ctx.data.groups[child_index]);
  }

  if (options.parent_index != -1) {
    ctx.data.groups[options.parent_index].child_indices.push_back(child_index);
  }

  int start_level = ctx.current_level;
  int max_level = start_level;
  bool track_has_events = !events.empty();

  CachedThreadTrack* cached = nullptr;
  if (is_async && ctx.trace_info.cached_async_tracks != nullptr) {
    cached = &GetOrBuildCachedTrack(
        *ctx.trace_info.cached_async_tracks,
        std::pair<ProcessId, std::string>{pid, thread_group_name}, events,
        ctx.trace_info, thread_group_name);
  } else if (!is_async && ctx.trace_info.cached_sync_tracks != nullptr) {
    cached = &GetOrBuildCachedTrack(*ctx.trace_info.cached_sync_tracks,
                                    std::pair<ProcessId, ThreadId>{pid, tid},
                                    events, ctx.trace_info, thread_group_name);
  }
  if (cached != nullptr) {
    track_has_events = !cached->empty();
    AppendCachedThreadTrackToTimelineData(*cached, start_level, max_level,
                                          ctx.data, ctx.bounds, ctx.trace_info,
                                          ctx.trace_info.consume_cached_tracks);
  } else {
    PopulateThreadTrackEvents(events, start_level, max_level, ctx.data,
                              ctx.bounds, ctx.trace_info, thread_group_name);
  }

  const int current_levels =
      track_has_events ? (max_level - start_level + 1) : 1;
  // NOMUTANTS(SBR): Timeline::SetTimelineData backfills level_count from level
  // difference if <= 0; removal is unobservable through Timeline public API.
  ctx.data.groups[child_index].level_count = current_levels;
  ctx.data.groups[child_index].is_empty = !track_has_events;

  ctx.current_level = start_level + current_levels;
  if (!is_async || tid >= kSyntheticOpenSpanTidBit) {
    auto [it, inserted] = ctx.thread_levels.try_emplace(
        {pid, tid}, ThreadLevelInfo{start_level, ctx.current_level});
    if (!inserted) {
      it->second.start_level = std::min(it->second.start_level, start_level);
      it->second.end_level = std::max(it->second.end_level, ctx.current_level);
    }
  }

  ctx.data.groups[child_index].expanded = ResolveThreadTrackExpandedState(
      ctx.trace_info, ctx.expanded_states, ctx.observed_track_levels, pid, tid,
      thread_group_name, process_group_name, parent_group_name, nesting_level,
      current_levels, is_async, options.is_tec_subtrack);
}

struct ProcessEventGroups {
  absl::btree_map<std::string, std::vector<const TraceEvent*>> async_groups;
  absl::btree_map<ThreadId, std::vector<const TraceEvent*>> sync_groups;
};

// Groups events for a process into async event groups (keyed by name) and
// sync event groups (keyed by ThreadId), ensuring threads with only async
// events do not produce duplicate sync tracks, while retaining 0-event known
// threads and async tracks.
ProcessEventGroups CollectProcessEventGroups(
    ProcessId pid, const TraceInformation<TraceEvent>& trace_info,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks) {
  ProcessEventGroups groups;
  absl::flat_hash_set<ThreadId> async_only_tids;

  const auto it_events = trace_info.events_by_pid_tid.find(pid);
  if (it_events != trace_info.events_by_pid_tid.end()) {
    for (const auto& [tid, tid_events] : it_events->second) {
      bool has_async = false;
      bool has_sync = false;
      for (const TraceEvent* event : tid_events) {
        if (event->is_async) {
          has_async = true;
          groups.async_groups[event->name].push_back(event);
        } else {
          has_sync = true;
          groups.sync_groups[tid].push_back(event);
        }
      }
      if (has_async && !has_sync) {
        async_only_tids.insert(tid);
      }
    }
  }

  if (trace_info.cached_async_tracks != nullptr) {
    for (const auto& [pid_name, cached] : *trace_info.cached_async_tracks) {
      if (pid_name.first != pid || cached.empty()) continue;
      const size_t count = cached.entry_tids.empty() ? 1 : cached.size();
      for (size_t i = 0; i < count; ++i) {
        if (const ThreadId t = cached.tid_at(i);
            !known_threads.contains({pid, t})) {
          async_only_tids.insert(t);
        }
      }
    }
  }

  // Include known async tracks for this pid so 0-event tracks are not omitted.
  if (const auto it_async = known_async_tracks.find(pid);
      it_async != known_async_tracks.end()) {
    for (const std::string& name : it_async->second) {
      groups.async_groups.try_emplace(name);
    }
  }

  // Include threads from thread_names for this pid (excluding tids that only
  // have async events, which are already grouped into async tracks).
  for (auto it = trace_info.thread_names.lower_bound({pid, 0});
       it != trace_info.thread_names.end() && it->first.first == pid; ++it) {
    if (it->first.second < kSyntheticOpenSpanTidBit &&
        !async_only_tids.contains(it->first.second)) {
      groups.sync_groups.try_emplace(it->first.second);
    }
  }

  // Include known sync threads for this pid so 0-event threads are not omitted.
  for (auto it = known_threads.lower_bound({pid, 0});
       it != known_threads.end() && it->first == pid; ++it) {
    if (it->second < kSyntheticOpenSpanTidBit &&
        !async_only_tids.contains(it->second)) {
      groups.sync_groups.try_emplace(it->second);
    }
  }

  return groups;
}

// Populates named async tracks for a process using synthetic ThreadIds
// (starting at 0x8000000000000000ULL).
void PopulateAsyncProcessTracks(
    TimelineBuildContext& ctx, ProcessId pid,
    const absl::btree_map<std::string, std::vector<const TraceEvent*>>&
        async_groups,
    const std::string& process_group_name, int parent_index) {
  for (const auto& [name, named_events] : async_groups) {
    ThreadId tid = 0;
    if (!named_events.empty()) {
      tid = named_events.front()->tid;
    } else if (ctx.trace_info.cached_async_tracks != nullptr) {
      if (const auto it_cache =
              ctx.trace_info.cached_async_tracks->find({pid, name});
          it_cache != ctx.trace_info.cached_async_tracks->end() &&
          !it_cache->second.empty()) {
        tid = it_cache->second.tid;
      }
    }
    const int track_start_level = ctx.current_level;
    PopulateThreadTrack(
        ctx, pid, tid, named_events, process_group_name,
        {.parent_index = parent_index, .async_track_name = name});
    ctx.async_track_levels[pid][name] = {track_start_level, ctx.current_level};
  }
}

// Emits the collected TEC tracks for `pid`: a single TEC track is emitted as a
// regular thread track; two or more are grouped under a `"TEC Tracks"` parent
// with the children at `kSubTrackNestingLevel`. `"TEC Tracks"` defaults to
// collapsed for initially multi-TEC processes, but defaults to expanded when
// transitioning from an expanded single TEC track so its visible height does
// not collapse abruptly.
void PopulateTecTracks(TimelineBuildContext& ctx, ProcessId pid,
                       const std::string& process_group_name,
                       absl::Span<const TecTrackEvents> tec_tracks,
                       int parent_index) {
  std::vector<ThreadId> tec_tids;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  tec_tids.reserve(tec_tracks.size());
  for (const TecTrackEvents& track : tec_tracks) {
    tec_tids.push_back(track.tid);
  }
  EmitTecTracksGroup(
      ctx.trace_info, ctx.expanded_states, ctx.observed_track_levels,
      ctx.is_initial_incremental_load, pid, process_group_name, parent_index,
      tec_tids, ctx.current_level, ctx.data,
      [&](size_t i, const std::string& /*parent_group_name*/,
          int parent_group_index, int nesting_level) {
        PopulateThreadTrack(
            ctx, pid, tec_tracks[i].tid, tec_tracks[i].events,
            process_group_name,
            {.parent_index = parent_group_index,
             .is_tec_subtrack = (nesting_level == kSubTrackNestingLevel)});
      });
}

// Populates standard sync thread tracks for a process, sorted according to
// metadata ordering, filters out empty non-primary tracks for MPMD traces, and
// dispatches TEC tracks to PopulateTecTracks.
void PopulateSyncProcessTracks(
    TimelineBuildContext& ctx, ProcessId pid,
    const absl::btree_map<ThreadId, std::vector<const TraceEvent*>>&
        sync_groups,
    const std::string& process_group_name, int parent_index) {
  std::vector<ThreadId> sorted_tids;
  sorted_tids.reserve(sync_groups.size());
  for (const auto& [tid, _] : sync_groups) {
    sorted_tids.push_back(tid);
  }

  absl::c_stable_sort(sorted_tids, [&](ThreadId a, ThreadId b) {
    return CompareThreadsForSort(pid, ctx.trace_info, a, b);
  });

  const bool is_unranked_mpmd_process =
      IsUnrankedMpmdProcess(pid, ctx.trace_info);

  std::vector<TecTrackEvents> tec_tracks;
  for (const ThreadId tid : sorted_tids) {
    const auto it_sync = sync_groups.find(tid);
    absl::Span<const TraceEvent* const> events;
    if (it_sync != sync_groups.end()) {
      events = it_sync->second;
    }
    bool has_cached_events = false;
    if (ctx.trace_info.cached_sync_tracks != nullptr) {
      auto it_cache = ctx.trace_info.cached_sync_tracks->find({pid, tid});
      has_cached_events =
          it_cache != ctx.trace_info.cached_sync_tracks->end() &&
          !it_cache->second.empty();
    }

    const auto it_name = ctx.trace_info.thread_names.find({pid, tid});
    const absl::string_view thread_name =
        (it_name != ctx.trace_info.thread_names.end())
            ? absl::string_view(it_name->second)
            : "";

    const bool is_tec = IsTecTrack(thread_name);
    if (ctx.trace_info.is_mpmd && events.empty() && !has_cached_events) {
      const std::string resolved_name = ResolveThreadName(thread_name, tid);
      if (ShouldSkipEmptyMpmdSyncTrack(pid, tid, thread_name, resolved_name,
                                       process_group_name,
                                       is_unranked_mpmd_process, ctx.trace_info,
                                       ctx.observed_track_levels)) {
        continue;
      }
    }

    if (is_tec) {
      tec_tracks.push_back({tid, events});
      continue;
    }

    PopulateThreadTrack(ctx, pid, tid, events, process_group_name,
                        {.parent_index = parent_index});
  }

  PopulateTecTracks(ctx, pid, process_group_name, tec_tracks, parent_index);
}

// Populates counter tracks for a process, merging events from parsed counter
// events and known counter definitions.
void PopulateProcessCounterTracks(TimelineBuildContext& ctx, ProcessId pid,
                                  int parent_index) {
  const auto it_known_counters = ctx.known_counters.find(pid);
  if (it_known_counters == ctx.known_counters.end()) {
    return;
  }
  absl::btree_map<std::string, std::vector<const CounterEvent*>>
      combined_counters;
  const auto it_counters = ctx.trace_info.counters_by_pid_name.find(pid);
  if (it_counters != ctx.trace_info.counters_by_pid_name.end() &&
      !it_counters->second.empty()) {
    combined_counters = it_counters->second;
  }
  for (const std::string& counter_name : it_known_counters->second) {
    combined_counters.try_emplace(counter_name);
  }
  for (const auto& [name, events] : combined_counters) {
    PopulateCounterTrack(pid, name, events, ctx.current_level, ctx.data,
                         ctx.bounds, parent_index);
  }
}

void PopulateProcessTrack(TimelineBuildContext& ctx, ProcessId pid) {
  const auto it_events = ctx.trace_info.events_by_pid_tid.find(pid);
  const bool has_events = it_events != ctx.trace_info.events_by_pid_tid.end() &&
                          !it_events->second.empty();
  const ProcessTrackPresence presence = CheckProcessTrackPresence(
      pid, has_events, /*has_async_events=*/false, /*has_counter_events=*/false,
      ctx.trace_info, ctx.known_threads, ctx.known_counters,
      ctx.known_async_tracks);

  if (!presence.has_thread_tracks && !presence.has_known_counters) {
    return;
  }

  const ProcessHeaderGroup header = EmitProcessHeaderGroup(
      pid, ctx.trace_info, ctx.expanded_states, ctx.current_level, ctx.data);

  // 1. Populate counter tracks first.
  if (presence.has_known_counters) {
    PopulateProcessCounterTracks(ctx, pid, header.group_index);
  }

  // 2. Populate thread tracks (standard sync threads first, then named async
  // tracks).
  if (presence.has_thread_tracks) {
    ProcessEventGroups groups = CollectProcessEventGroups(
        pid, ctx.trace_info, ctx.known_threads, ctx.known_async_tracks);

    // 2a. Populate standard sync thread tracks.
    PopulateSyncProcessTracks(ctx, pid, groups.sync_groups, header.group_name,
                              header.group_index);

    // 2b. Populate named async tracks.
    PopulateAsyncProcessTracks(ctx, pid, groups.async_groups, header.group_name,
                               header.group_index);
  }

  FinalizeProcessHeaderGroup(ctx.trace_info.is_mpmd, header, ctx.current_level,
                             ctx.data);
}

FlameChartTimelineData CreateTimelineData(
    TraceInformation<TraceEvent>& trace_info,
    absl::Span<const ProcessId> sorted_pids,
    absl::Span<const int> top_5_flow_categories, TimeBounds& bounds,
    const ExpandedStateMap& expanded_states, const ColorPalette& palette,
    const ObservedTrackLevels& observed_track_levels,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks,
    bool is_initial_incremental_load = false) {
  FlameChartTimelineData data;
  if (!trace_info.is_mpmd) {
    size_t total_events = 0;
    for (const auto& [_, events_by_tid] : trace_info.events_by_pid_tid) {
      for (const auto& [__, events] : events_by_tid) {
        total_events += events.size();
      }
    }
    auto add_cached_counts = [&](const auto* tracks) {
      if (tracks == nullptr) return;
      for (const auto& [_, cached] : *tracks) total_events += cached.size();
    };
    add_cached_counts(trace_info.cached_sync_tracks);
    add_cached_counts(trace_info.cached_async_tracks);
    if (total_events > 0) {
      data.Reserve(total_events);
    }
  }
  absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo>
      thread_levels;
  AsyncTrackLevels async_track_levels;
  TimelineBuildContext ctx{
      .trace_info = trace_info,
      .expanded_states = expanded_states,
      .observed_track_levels = observed_track_levels,
      .known_threads = known_threads,
      .known_counters = known_counters,
      .known_async_tracks = known_async_tracks,
      .data = data,
      .bounds = bounds,
      .thread_levels = thread_levels,
      .async_track_levels = async_track_levels,
      .current_level = 0,
      .is_initial_incremental_load = is_initial_incremental_load,
  };

  for (const ProcessId pid : sorted_pids) {
    PopulateProcessTrack(ctx, pid);
  }
  const int current_level = ctx.current_level;

  data.level_offsets.assign(current_level + 1, 0);
  for (size_t i = 0; i < data.entry_levels.size(); ++i) {
    ++data.level_offsets[data.entry_levels[i] + 1];
  }
  std::partial_sum(data.level_offsets.begin(), data.level_offsets.end(),
                   data.level_offsets.begin());
  data.level_event_indices.resize(data.entry_levels.size());
  std::vector<size_t> cursors = data.level_offsets;
  for (size_t i = 0; i < data.entry_levels.size(); ++i) {
    int level = data.entry_levels[i];
    data.level_event_indices[cursors[level]] = i;
    ++cursors[level];
  }
  // Events are already packed by PackTraceEvents in chronological order (start
  // time ascending, duration descending), so the CSR layout preserves this
  // order per level without needing a secondary sort pass unless incremental
  // out-of-order stitching occurred.
  const auto cmp_by_start_asc_then_dur_desc =
      CompareEntriesByStartAscThenDurDesc(data);
  for (int lvl = 0; lvl < current_level; ++lvl) {
    auto begin = data.level_event_indices.begin() +
                 static_cast<ptrdiff_t>(data.level_offsets[lvl]);
    auto end = data.level_event_indices.begin() +
               static_cast<ptrdiff_t>(data.level_offsets[lvl + 1]);
    if (!std::is_sorted(begin, end, cmp_by_start_asc_then_dur_desc)) {
      std::stable_sort(begin, end, cmp_by_start_asc_then_dur_desc);
    }
  }

  GenerateFlowLines(trace_info, thread_levels, async_track_levels,
                    top_5_flow_categories, data, bounds, palette);

  data.interned_string_pool = trace_info.name_interner.TakePool();
  data.hlo_module_table = trace_info.module_interner.TakePool();
  data.hlo_op_table = trace_info.op_interner.TakePool();
  return data;
}

struct CompactableTrackInfo {
  size_t size;
  size_t levels;
};

// Computes the per-level event cap across `track_infos` that fits
// `compactable_target` while leaving tracks below their fair share uncompacted
// so their unused budget goes to dense tracks.
//
// Preconditions: `levels >= 1` for every entry in `track_infos`, and the sum of
// `size` across `track_infos` strictly exceeds `compactable_target`.
size_t ComputeWaterFillingPerLevelCap(
    std::vector<CompactableTrackInfo> track_infos, size_t compactable_target) {
  absl::c_sort(track_infos, [](const CompactableTrackInfo& a,
                               const CompactableTrackInfo& b) {
    const uint64_t lhs = static_cast<uint64_t>(a.size) * b.levels;
    const uint64_t rhs = static_cast<uint64_t>(b.size) * a.levels;
    return lhs != rhs ? lhs < rhs : a.levels < b.levels;
  });
  size_t remaining_budget = compactable_target;
  size_t remaining_levels = 0;
  for (const auto& info : track_infos) {
    remaining_levels += info.levels;
  }
  for (const auto& info : track_infos) {
    const size_t fair_cap = remaining_budget / remaining_levels;
    if (info.size <= info.levels * fair_cap) {
      remaining_budget -= info.size;
      remaining_levels -= info.levels;
    } else {
      break;
    }
  }
  return std::max<size_t>(1, remaining_budget / remaining_levels);
}

bool HasCachedSyncTrackEvents(const TraceInformation<TraceEvent>& trace_info,
                              ProcessId pid, ThreadId tid) {
  if (trace_info.cached_sync_tracks == nullptr) return false;
  const auto it = trace_info.cached_sync_tracks->find({pid, tid});
  return it != trace_info.cached_sync_tracks->end() && !it->second.empty();
}

// Per-process metadata cached across tracks within a single global compaction
// pass so process name lookup and TEC container expansion are computed at most
// once per PID.
struct PidCompactionTrackMeta {
  std::string process_group_name;
  bool tec_info_computed = false;
  bool has_multiple_tec_tracks = false;
  bool tec_group_expanded = false;
};

// Finds the first sorted process ID satisfying `is_visible` via linear scan
// over track-bearing containers, avoiding hash-set/vector allocation, sorting,
// and scanning `flow_events_by_id`.
template <typename IsVisibleFn>
std::optional<ProcessId> FindFirstVisibleProcessId(
    const TraceInformation<TraceEvent>& trace_info,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks,
    IsVisibleFn is_visible) {
  std::optional<ProcessId> best_pid;
  auto consider = [&](ProcessId pid) {
    if (best_pid.has_value() &&
        (pid == *best_pid ||
         !CompareProcessesForSort(trace_info, pid, *best_pid))) {
      return;
    }
    if (is_visible(pid)) {
      best_pid = pid;
    }
  };
  for (const auto& [pid, events_by_tid] : trace_info.events_by_pid_tid) {
    if (!events_by_tid.empty()) consider(pid);
  }
  std::optional<ProcessId> last_pid;
  for (const auto& [key, _] : trace_info.thread_names) {
    if (last_pid != key.first) {
      last_pid = key.first;
      consider(key.first);
    }
  }
  last_pid.reset();
  for (const auto& [pid, _] : known_threads) {
    if (last_pid != pid) {
      last_pid = pid;
      consider(pid);
    }
  }
  for (const auto& [pid, _] : known_counters) {
    consider(pid);
  }
  for (const auto& [pid, _] : known_async_tracks) {
    consider(pid);
  }
  return best_pid;
}

// Mirrors `PopulateProcessTrack` (including MPMD empty-process pruning) so
// global compaction identifies the same default-expanded first sorted process.
bool ProcessHasVisibleTracksForCompaction(
    ProcessId pid, const TraceInformation<TraceEvent>& trace_info,
    const ObservedTrackLevels& observed_track_levels,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks,
    const absl::flat_hash_map<ProcessId, size_t>& events_by_pid,
    absl::flat_hash_map<ProcessId, PidCompactionTrackMeta>& pid_meta_cache) {
  const bool has_compactable_events = events_by_pid.contains(pid);
  const ProcessTrackPresence presence = CheckProcessTrackPresence(
      pid, /*has_sync_events=*/has_compactable_events,
      /*has_async_events=*/false, /*has_counter_events=*/false, trace_info,
      known_threads, known_counters, known_async_tracks);
  if (!presence.has_thread_tracks && !presence.has_known_counters) {
    return false;
  }
  if (!trace_info.is_mpmd) {
    return true;
  }
  if (has_compactable_events || presence.has_known_counters ||
      known_async_tracks.contains(pid)) {
    return true;
  }
  if (const auto it_xla = trace_info.xla_modules_tids.find(pid);
      it_xla != trace_info.xla_modules_tids.end() &&
      HasCachedSyncTrackEvents(trace_info, pid, it_xla->second)) {
    return true;
  }
  if (IsUnrankedMpmdProcess(pid, trace_info)) {
    return false;
  }
  auto [it_meta, inserted] = pid_meta_cache.try_emplace(pid);
  if (inserted) {
    it_meta->second.process_group_name =
        GetResolvedProcessName(trace_info, pid);
  }
  const std::string& process_group_name = it_meta->second.process_group_name;
  for (auto it = trace_info.thread_names.lower_bound({pid, 0});
       it != trace_info.thread_names.end() && it->first.first == pid; ++it) {
    if (it->first.second < kSyntheticOpenSpanTidBit &&
        !ShouldSkipEmptyMpmdSyncTrack(
            pid, it->first.second, it->second,
            ResolveThreadName(it->second, it->first.second), process_group_name,
            /*is_unranked_mpmd_process=*/false, trace_info,
            observed_track_levels)) {
      return true;
    }
  }
  for (auto it = known_threads.lower_bound({pid, 0});
       it != known_threads.end() && it->first == pid; ++it) {
    if (it->second < kSyntheticOpenSpanTidBit &&
        !trace_info.thread_names.contains({pid, it->second}) &&
        !ShouldSkipEmptyMpmdSyncTrack(
            pid, it->second, /*thread_name=*/"",
            ResolveThreadName(/*thread_name=*/"", it->second),
            process_group_name, /*is_unranked_mpmd_process=*/false, trace_info,
            observed_track_levels)) {
      return true;
    }
  }
  return false;
}

// Returns the Tier-2 water-filling weight for a cached thread track.
// Collapsed multi-level tracks (default-collapsed and not manually expanded,
// explicitly collapsed by the user, or nested under a collapsed `"TEC Tracks"`
// container) count as a single level so their hidden levels do not starve
// expanded sibling tracks, while preserving `cached.max_relative_level` for
// the expand chevron and level-count badge.
size_t EffectiveTrackLevels(
    const TraceInformation<TraceEvent>& trace_info,
    const ExpandedStateMap& expanded_states,
    const ObservedTrackLevels& observed_track_levels,
    bool is_initial_incremental_load, ProcessId pid, ThreadId tid,
    const std::string& thread_group_name, bool is_async,
    const CachedThreadTrack& cached,
    absl::flat_hash_map<ProcessId, PidCompactionTrackMeta>& pid_meta_cache) {
  if (cached.max_relative_level <= 0) {
    return 1;
  }
  auto [it_meta, inserted] = pid_meta_cache.try_emplace(pid);
  PidCompactionTrackMeta& meta = it_meta->second;
  if (inserted) {
    meta.process_group_name = GetResolvedProcessName(trace_info, pid);
  }
  const bool is_tec = !is_async && IsTecTrack(thread_group_name);
  bool is_tec_subtrack = false;
  if (is_tec) {
    if (!meta.tec_info_computed) {
      meta.tec_info_computed = true;
      const bool is_unranked_mpmd_process =
          trace_info.is_mpmd && IsUnrankedMpmdProcess(pid, trace_info);
      std::vector<ThreadId> tec_tids;
      for (auto it = trace_info.thread_names.lower_bound({pid, 0});
           it != trace_info.thread_names.end() && it->first.first == pid;
           ++it) {
        const ThreadId candidate_tid = it->first.second;
        if (candidate_tid >= kSyntheticOpenSpanTidBit ||
            !IsTecTrack(it->second)) {
          continue;
        }
        if (trace_info.is_mpmd &&
            !HasCachedSyncTrackEvents(trace_info, pid, candidate_tid) &&
            ShouldSkipEmptyMpmdSyncTrack(
                pid, candidate_tid, it->second,
                ResolveThreadName(it->second, candidate_tid),
                meta.process_group_name, is_unranked_mpmd_process, trace_info,
                observed_track_levels)) {
          continue;
        }
        tec_tids.push_back(candidate_tid);
      }
      meta.has_multiple_tec_tracks = tec_tids.size() >= 2;
      if (meta.has_multiple_tec_tracks) {
        meta.tec_group_expanded = ResolveTecGroupExpandedState(
            trace_info, expanded_states, observed_track_levels,
            is_initial_incremental_load, pid, meta.process_group_name,
            tec_tids);
      }
    }
    if (meta.has_multiple_tec_tracks) {
      if (!meta.tec_group_expanded) {
        return 1;
      }
      is_tec_subtrack = true;
    }
  }
  const int level_count = cached.max_relative_level + 1;
  const std::string parent_group_name =
      is_tec_subtrack
          ? MakeScopedParentName(meta.process_group_name, kTecTracksGroupName)
          : meta.process_group_name;
  const int nesting_level =
      is_tec_subtrack ? kSubTrackNestingLevel : kThreadNestingLevel;
  const bool is_expanded = ResolveThreadTrackExpandedState(
      trace_info, expanded_states, observed_track_levels, pid, tid,
      thread_group_name, meta.process_group_name, parent_group_name,
      nesting_level, level_count, is_async, is_tec_subtrack);
  return is_expanded ? static_cast<size_t>(level_count) : 1;
}

template <typename TrackMap, typename SkipKeyFn, typename EffectiveLevelsFn>
bool CompactTrackMap(
    TrackMap& tracks,
    const absl::flat_hash_map<ProcessId, size_t>& per_level_cap_by_pid,
    SkipKeyFn skip_key, EffectiveLevelsFn effective_levels_fn,
    const absl::flat_hash_set<EventId>* pinned_event_ids = nullptr) {
  constexpr uint64_t kRecompactionHysteresisDivisor = 4;
  constexpr uint64_t kMaxSizeT = std::numeric_limits<size_t>::max();
  bool compacted = false;
  for (auto& [key, cached] : tracks) {
    if (skip_key(key)) continue;
    const auto it_cap = per_level_cap_by_pid.find(key.first);
    if (it_cap == per_level_cap_by_pid.end()) continue;
    const uint64_t levels = std::max<uint64_t>(
        1, static_cast<uint64_t>(effective_levels_fn(cached)));
    const uint64_t raw_target =
        std::max<uint64_t>(1, levels * static_cast<uint64_t>(it_cap->second));
    const size_t target = static_cast<size_t>(std::min(raw_target, kMaxSizeT));
    const uint64_t raw_trigger_max =
        cached.was_compacted
            ? (raw_target + raw_target / kRecompactionHysteresisDivisor)
            : raw_target;
    const size_t trigger_max =
        static_cast<size_t>(std::min(raw_trigger_max, kMaxSizeT));
    if (CompactCachedThreadTrackIfNeeded(
            cached, trigger_max, target,
            std::min(
                kGlobalTailKeepEvents,
                target / static_cast<size_t>(kRecompactionHysteresisDivisor)),
            pinned_event_ids)) {
      compacted = true;
    }
  }
  return compacted;
}

constexpr int FlowPhaseRank(Phase ph) {
  if (ph == Phase::kFlowStart) {
    return 0;
  }
  if (ph == Phase::kFlowEnd) {
    return 2;
  }
  return 1;
}
void SortFlowEvents(std::vector<const TraceEvent*>& events) {
  absl::c_stable_sort(events, [](const TraceEvent* a, const TraceEvent* b) {
    if (a->ts != b->ts) {
      return a->ts < b->ts;
    }
    if (FlowPhaseRank(a->ph) != FlowPhaseRank(b->ph)) {
      return FlowPhaseRank(a->ph) < FlowPhaseRank(b->ph);
    }
    return std::tie(a->pid, a->tid) < std::tie(b->pid, b->tid);
  });
}

}  // namespace

DataProvider::IncrementalState::EventBatch
DataProvider::IncrementalState::PartitionFlameEvents(
    absl::Span<const TraceEvent> flame_events, DataProvider& provider) {
  EventBatch batch;
  std::pair<ProcessId, ThreadId> last_sync_key{0, 0};
  std::vector<const TraceEvent*>* last_sync_vec = nullptr;

  for (const TraceEvent& stored : flame_events) {
    switch (stored.ph) {
      case Phase::kMetadata: {
        const auto old_it = trace_info.xla_modules_tids.find(stored.pid);
        const std::optional<ThreadId> old_tid =
            old_it != trace_info.xla_modules_tids.end()
                ? std::make_optional(old_it->second)
                : std::nullopt;
        const auto old_ops_it = trace_info.xla_ops_tids.find(stored.pid);
        const std::optional<ThreadId> old_ops_tid =
            old_ops_it != trace_info.xla_ops_tids.end()
                ? std::make_optional(old_ops_it->second)
                : std::nullopt;
        HandleMetadataEvent(stored, trace_info);
        const auto new_it = trace_info.xla_modules_tids.find(stored.pid);
        const std::optional<ThreadId> new_tid =
            new_it != trace_info.xla_modules_tids.end()
                ? std::make_optional(new_it->second)
                : std::nullopt;
        if (new_tid != old_tid) {
          batch.dirty_xla_module_min_ts[stored.pid] =
              std::numeric_limits<Microseconds>::lowest();
        }
        const auto new_ops_it = trace_info.xla_ops_tids.find(stored.pid);
        const std::optional<ThreadId> new_ops_tid =
            new_ops_it != trace_info.xla_ops_tids.end()
                ? std::make_optional(new_ops_it->second)
                : std::nullopt;
        if (new_ops_tid != old_ops_tid) {
          batch.dirty_xla_ops_min_ts[stored.pid] =
              std::numeric_limits<Microseconds>::lowest();
        }
      } break;
      case Phase::kComplete:
      case Phase::kDurationBegin:
      case Phase::kDurationEnd:
      case Phase::kDurationCancel:
      case Phase::kInstant:
      case Phase::kInstantDeprecated: {
        if (stored.is_async) {
          batch.async_events[{stored.pid, stored.name}].push_back(&stored);
          if (stored.ph != Phase::kDurationCancel) {
            provider.known_async_tracks_[stored.pid].insert(stored.name);
            trace_info.async_processes_by_events.insert(stored.pid);
          }
        } else {
          const std::pair<ProcessId, ThreadId> sync_key{stored.pid, stored.tid};
          if (last_sync_vec == nullptr || sync_key != last_sync_key) {
            last_sync_key = sync_key;
            last_sync_vec = &batch.sync_events[sync_key];
          }
          last_sync_vec->push_back(&stored);
        }
        break;
      }
      default:
        break;
    }
  }

  MergeProcessSortIndices(trace_info);
  for (const auto& [sync_key, events] : batch.sync_events) {
    if (absl::c_any_of(events, [](const TraceEvent* ev) {
          return ev->ph != Phase::kDurationCancel;
        })) {
      provider.known_threads_.insert(sync_key);
    }
  }
  return batch;
}

void DataProvider::IncrementalState::IngestFlowAndCounterEvents(
    ParsedTraceEvents& parsed_events, DataProvider& provider) {
  absl::flat_hash_set<uint64_t> dirty_flow_ids;
  auto ingest_single_flow = [&](TraceEvent event) {
    if (!event.is_async && event.tid < kSyntheticOpenSpanTidBit) {
      provider.known_threads_.insert({event.pid, event.tid});
      trace_info.events_by_pid_tid[event.pid].try_emplace(event.tid);
    }
    if (!HasFlowId(event)) {
      return;
    }
    const uint64_t eff_flow_id = GetEffectiveFlowId(event);
    if (flow_events.size() >= kMaxIncrementalFlowEvents &&
        !trace_info.flow_events_by_id.contains(eff_flow_id)) {
      ++flow_category_counts[static_cast<int>(event.category)];
      return;
    }
    event.event_id = GetEffectiveEventId(event);
    if (!event.is_async) {
      event.name.clear();
    }
    event.args.clear();
    flow_events.push_back(std::move(event));
    const TraceEvent& stored = flow_events.back();
    HandleFlowEvent(stored, trace_info, flow_category_counts);
    dirty_flow_ids.insert(eff_flow_id);
  };
  for (const TraceEvent& event : parsed_events.flame_events) {
    if (!HasFlowId(event)) continue;
    if (event.ph == Phase::kComplete || event.ph == Phase::kDurationBegin ||
        event.ph == Phase::kDurationEnd || event.ph == Phase::kInstant ||
        event.ph == Phase::kInstantDeprecated ||
        event.ph == Phase::kFlowStart || event.ph == Phase::kFlowEnd) {
      ingest_single_flow({.ph = event.ph,
                          .event_id = GetEffectiveEventId(event),
                          .pid = event.pid,
                          .tid = event.tid,
                          .name = event.name,
                          .ts = event.ts,
                          .dur = event.dur,
                          .id = event.id,
                          .flow_id = event.flow_id,
                          .category = event.category,
                          .has_flow_id = event.has_flow_id,
                          .is_async = event.is_async});
    }
  }
  for (TraceEvent& event : parsed_events.flow_events) {
    ingest_single_flow(std::move(event));
  }
  UpdateFlowCategories(flow_category_counts, provider.present_flow_categories_);
  for (const uint64_t flow_id : dirty_flow_ids) {
    SortFlowEvents(trace_info.flow_events_by_id[flow_id]);
  }

  absl::flat_hash_set<std::pair<ProcessId, std::string>> dirty_counters;
  for (CounterEvent& event : parsed_events.counter_events) {
    counter_events.push_back(std::move(event));
    const CounterEvent& stored = counter_events.back();
    HandleCounterEvent(stored, trace_info);
    dirty_counters.insert({stored.pid, stored.name});
    provider.known_counters_[stored.pid].insert(stored.name);
  }
  for (const auto& [pid, name] : dirty_counters) {
    SortCounterEvents(trace_info.counters_by_pid_name[pid][name]);
  }
}

void DataProvider::IncrementalState::UpdateCachedTracks(
    EventBatch& batch,
    const absl::flat_hash_set<EventId>* absl_nullable pinned_event_ids) {
  // Defer per-track compaction when finishing until after `DropOpenSpans()`
  // removes unclosed spans so real closed spans are not evicted to make room
  // for spans about to be dropped.
  const bool allow_per_track_compaction = allow_compaction && !is_finishing;
  const auto has_non_cancel = [](absl::Span<const TraceEvent* const> evs) {
    return absl::c_any_of(evs, [](const TraceEvent* ev) {
      return ev->ph != Phase::kDurationCancel;
    });
  };

  // Pass 1: Update XLA Modules tracks first so dependent tracks (such as XLA
  // Ops) see the newly appended XLA Module spans when looking up HLO modules.
  for (auto& [pid_tid, events] : batch.sync_events) {
    const auto xla_it = trace_info.xla_modules_tids.find(pid_tid.first);
    if (xla_it == trace_info.xla_modules_tids.end() ||
        xla_it->second != pid_tid.second) {
      continue;
    }
    if (!has_non_cancel(events) && !cached_sync_tracks.contains(pid_tid)) {
      events.clear();
      continue;
    }
    Microseconds min_ts = events.front()->ts;
    for (const TraceEvent* ev : events) min_ts = std::min(min_ts, ev->ts);
    auto [it_min, inserted] =
        batch.dirty_xla_module_min_ts.try_emplace(pid_tid.first, min_ts);
    if (!inserted) it_min->second = std::min(it_min->second, min_ts);
    UpdateCachedTrackIncremental(
        cached_sync_tracks[pid_tid], /*is_async=*/false, events, trace_info,
        GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second),
        /*allow_compaction=*/false, /*pinned_event_ids=*/nullptr,
        &removed_open_spans);
    events.clear();
  }

  // Refresh HLO module IDs on any existing cached entries that overlap newly
  // added or modified XLA Modules tracks.
  if (!batch.dirty_xla_module_min_ts.empty()) {
    for (auto& [pid_tid, cached] : cached_sync_tracks) {
      const auto it_min = batch.dirty_xla_module_min_ts.find(pid_tid.first);
      if (it_min == batch.dirty_xla_module_min_ts.end()) continue;
      RefreshCachedTrackHloModules(
          cached, trace_info,
          GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second),
          it_min->second);
    }
    for (auto& [pid_name, cached] : cached_async_tracks) {
      const auto it_min = batch.dirty_xla_module_min_ts.find(pid_name.first);
      if (it_min == batch.dirty_xla_module_min_ts.end()) continue;
      RefreshCachedTrackHloModules(cached, trace_info, pid_name.second,
                                   it_min->second);
    }
  }

  // Pass 1b: Update XLA Ops tracks before Source code tracks so Source code
  // entries see newly appended XLA Ops spans when looking up HLO ops.
  for (auto& [pid_tid, events] : batch.sync_events) {
    const auto ops_it = trace_info.xla_ops_tids.find(pid_tid.first);
    if (ops_it == trace_info.xla_ops_tids.end() ||
        ops_it->second != pid_tid.second) {
      continue;
    }
    if (!has_non_cancel(events) && !cached_sync_tracks.contains(pid_tid)) {
      events.clear();
      continue;
    }
    Microseconds min_ts = events.front()->ts;
    for (const TraceEvent* ev : events) min_ts = std::min(min_ts, ev->ts);
    auto [it_min, inserted] =
        batch.dirty_xla_ops_min_ts.try_emplace(pid_tid.first, min_ts);
    if (!inserted) it_min->second = std::min(it_min->second, min_ts);
    if (UpdateCachedTrackIncremental(
            cached_sync_tracks[pid_tid], /*is_async=*/false, events, trace_info,
            GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second),
            allow_per_track_compaction, pinned_event_ids,
            &removed_open_spans)) {
      was_compacted = true;
    }
    events.clear();
  }

  if (!batch.dirty_xla_ops_min_ts.empty()) {
    for (auto& [pid_tid, cached] : cached_sync_tracks) {
      const auto it_min = batch.dirty_xla_ops_min_ts.find(pid_tid.first);
      if (it_min == batch.dirty_xla_ops_min_ts.end()) continue;
      RefreshCachedTrackHloOps(
          cached, trace_info,
          GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second),
          it_min->second);
    }
    for (auto& [pid_name, cached] : cached_async_tracks) {
      const auto it_min = batch.dirty_xla_ops_min_ts.find(pid_name.first);
      if (it_min == batch.dirty_xla_ops_min_ts.end()) continue;
      RefreshCachedTrackHloOps(cached, trace_info, pid_name.second,
                               it_min->second);
    }
  }

  // Pass 2: Update all remaining sync tracks incrementally.
  for (auto& [pid_tid, events] : batch.sync_events) {
    if (events.empty()) continue;
    if (!has_non_cancel(events) && !cached_sync_tracks.contains(pid_tid)) {
      events.clear();
      continue;
    }
    if (UpdateCachedTrackIncremental(
            cached_sync_tracks[pid_tid], /*is_async=*/false, events, trace_info,
            GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second),
            allow_per_track_compaction, pinned_event_ids,
            &removed_open_spans)) {
      was_compacted = true;
    }
    events.clear();
  }

  // Pass 3: Update all async tracks incrementally.
  for (auto& [pid_name, events] : batch.async_events) {
    if (!has_non_cancel(events) && !cached_async_tracks.contains(pid_name)) {
      events.clear();
      continue;
    }
    if (UpdateCachedTrackIncremental(cached_async_tracks[pid_name],
                                     /*is_async=*/true, events, trace_info,
                                     pid_name.second,
                                     allow_per_track_compaction,
                                     pinned_event_ids, &removed_open_spans)) {
      was_compacted = true;
    }
    events.clear();
  }
}

void DataProvider::IncrementalState::CompactOversizedTracks(
    const absl::flat_hash_set<EventId>* absl_nullable pinned_event_ids) {
  if (!allow_compaction) return;
  const auto is_xla_modules_track =
      [&](const std::pair<ProcessId, ThreadId>& pid_tid) {
        const auto it = trace_info.xla_modules_tids.find(pid_tid.first);
        return it != trace_info.xla_modules_tids.end() &&
               it->second == pid_tid.second;
      };
  for (auto& [pid_tid, cached] : cached_sync_tracks) {
    if (is_xla_modules_track(pid_tid)) continue;
    if (CompactCachedThreadTrackIfNeeded(
            cached, kDefaultMaxTrackEvents, kDefaultTargetTrackEvents,
            kDefaultTailKeepEvents, pinned_event_ids)) {
      was_compacted = true;
    }
  }
  for (auto& [pid_name, cached] : cached_async_tracks) {
    if (CompactCachedThreadTrackIfNeeded(
            cached, kDefaultMaxTrackEvents, kDefaultTargetTrackEvents,
            kDefaultTailKeepEvents, pinned_event_ids)) {
      was_compacted = true;
    }
  }
}

bool DataProvider::IncrementalState::CompactCachedTracksIfOverBudget(
    Timeline& timeline, const DataProvider& provider,
    const absl::flat_hash_set<EventId>* absl_nullable pinned_event_ids) {
  if (!allow_compaction) return false;

  // Two-tier water-filling budget (process -> track level) so a single
  // high-thread-count process cannot starve other processes globally.
  const auto is_xla_modules_track =
      [&](const std::pair<ProcessId, ThreadId>& pid_tid) {
        const auto it = trace_info.xla_modules_tids.find(pid_tid.first);
        return it != trace_info.xla_modules_tids.end() &&
               it->second == pid_tid.second;
      };
  size_t exempt_events = 0;
  size_t compactable_events = 0;
  for (const auto& [pid_tid, cached] : cached_sync_tracks) {
    if (cached.empty()) continue;
    if (is_xla_modules_track(pid_tid)) {
      exempt_events += cached.size();
    } else {
      compactable_events += cached.size();
    }
  }
  for (const auto& [pid_name, cached] : cached_async_tracks) {
    compactable_events += cached.size();
  }
  if (exempt_events + compactable_events <= kMaxGlobalCachedEvents ||
      compactable_events == 0) {
    return false;
  }

  // Sync user expand/collapse toggles (and refetch single-TEC history) before
  // weighting tracks so mid-stream clicks and refetch transitions match
  // FlushTimeline.
  MergeUserExpandedStates(timeline);
  if (is_refetch) {
    timeline.SyncSingleTecExpandedStates();
  }

  absl::flat_hash_map<ProcessId, PidCompactionTrackMeta> pid_meta_cache;
  // Stores effective levels only for multi-level tracks whose weight exceeds
  // 1 so CompactTrackMap reuses the single-pass evaluation without re-running
  // key resolution or allocating strings. Track maps are not structurally
  // modified between collection and compaction.
  absl::flat_hash_map<const CachedThreadTrack*, size_t>
      effective_levels_by_track;
  absl::flat_hash_map<ProcessId, size_t> events_by_pid;
  absl::flat_hash_map<ProcessId, std::vector<CompactableTrackInfo>>
      tracks_by_pid;
  const bool is_initial_load = !is_refetch;
  const ObservedTrackLevels& observed_levels = timeline.observed_track_levels();
  auto add_compactable = [&](ProcessId pid, const CachedThreadTrack& cached,
                             size_t levels) {
    events_by_pid[pid] += cached.size();
    tracks_by_pid[pid].push_back({cached.size(), levels});
    if (levels > 1) {
      effective_levels_by_track.emplace(&cached, levels);
    }
  };
  for (const auto& [pid_tid, cached] : cached_sync_tracks) {
    if (cached.empty() || is_xla_modules_track(pid_tid)) continue;
    const size_t levels =
        cached.max_relative_level <= 0
            ? 1
            : EffectiveTrackLevels(
                  trace_info, base_expanded_states, observed_levels,
                  is_initial_load, pid_tid.first, pid_tid.second,
                  GetResolvedThreadName(trace_info, pid_tid.first,
                                        pid_tid.second),
                  /*is_async=*/false, cached, pid_meta_cache);
    add_compactable(pid_tid.first, cached, levels);
  }
  for (const auto& [pid_name, cached] : cached_async_tracks) {
    if (cached.empty()) continue;
    const size_t levels = EffectiveTrackLevels(
        trace_info, base_expanded_states, observed_levels, is_initial_load,
        pid_name.first, /*tid=*/0, pid_name.second, /*is_async=*/true, cached,
        pid_meta_cache);
    add_compactable(pid_name.first, cached, levels);
  }
  const size_t compactable_target =
      kTargetGlobalCachedEvents > exempt_events
          ? (kTargetGlobalCachedEvents - exempt_events)
          : 0;
  std::optional<ProcessId> default_expanded_pid;
  if (!trace_info.expand_all_processes_by_default) {
    default_expanded_pid = FindFirstVisibleProcessId(
        trace_info, provider.known_threads_, provider.known_counters_,
        provider.known_async_tracks_, [&](ProcessId pid) {
          return ProcessHasVisibleTracksForCompaction(
              pid, trace_info, observed_levels, provider.known_threads_,
              provider.known_counters_, provider.known_async_tracks_,
              events_by_pid, pid_meta_cache);
        });
  }

  absl::flat_hash_set<ProcessId> expanded_pids;
  for (const auto& [pid, _] : events_by_pid) {
    const bool default_expanded =
        trace_info.expand_all_processes_by_default ||
        (default_expanded_pid.has_value() && pid == *default_expanded_pid);
    auto [it_meta, inserted] = pid_meta_cache.try_emplace(pid);
    if (inserted) {
      it_meta->second.process_group_name =
          GetResolvedProcessName(trace_info, pid);
    }
    const bool is_expanded =
        FindExpandedState(
            base_expanded_states,
            {{kProcessNestingLevel, it_meta->second.process_group_name, ""},
             /*is_async=*/false})
            .value_or(default_expanded);
    if (is_expanded) {
      expanded_pids.insert(pid);
    }
  }
  // Keep uniform weight 1 when every compactable process has the same
  // expansion state (including expand_all_processes_by_default with no manual
  // collapses) so equal weighting avoids integer-division rounding.
  const bool apply_expanded_pid_weight =
      expanded_pids.size() < events_by_pid.size();
  const auto pid_weight = [&](ProcessId pid) -> size_t {
    return (apply_expanded_pid_weight && expanded_pids.contains(pid))
               ? kExpandedPidBudgetWeight
               : 1;
  };

  std::vector<CompactableTrackInfo> pid_infos;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without
  // reserve.
  pid_infos.reserve(events_by_pid.size());
  for (const auto& [pid, pid_events] : events_by_pid) {
    pid_infos.push_back({pid_events, pid_weight(pid)});
  }
  const size_t per_pid_unit_cap =
      ComputeWaterFillingPerLevelCap(std::move(pid_infos), compactable_target);
  absl::flat_hash_map<ProcessId, size_t> per_level_cap_by_pid;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without
  // reserve.
  per_level_cap_by_pid.reserve(tracks_by_pid.size());
  for (auto& [pid, track_infos] : tracks_by_pid) {
    const uint64_t raw_pid_cap = static_cast<uint64_t>(pid_weight(pid)) *
                                 static_cast<uint64_t>(per_pid_unit_cap);
    const size_t pid_cap = static_cast<size_t>(
        std::min<uint64_t>(raw_pid_cap, std::numeric_limits<size_t>::max()));
    if (events_by_pid[pid] <= pid_cap) continue;
    per_level_cap_by_pid[pid] =
        ComputeWaterFillingPerLevelCap(std::move(track_infos), pid_cap);
  }
  const auto lookup_effective_levels =
      [&](const CachedThreadTrack& cached) -> size_t {
    if (cached.max_relative_level <= 0) return 1;
    const auto it = effective_levels_by_track.find(&cached);
    return it != effective_levels_by_track.end() ? it->second : 1;
  };
  const auto no_skip = [](const std::pair<ProcessId, std::string>&) {
    return false;
  };
  bool compacted_globally = false;
  if (CompactTrackMap(cached_sync_tracks, per_level_cap_by_pid,
                      is_xla_modules_track, lookup_effective_levels,
                      pinned_event_ids)) {
    was_compacted = true;
    compacted_globally = true;
  }
  if (CompactTrackMap(cached_async_tracks, per_level_cap_by_pid, no_skip,
                      lookup_effective_levels, pinned_event_ids)) {
    was_compacted = true;
    compacted_globally = true;
  }
  return compacted_globally;
}

bool DataProvider::IncrementalState::HasOpenSpans() const {
  auto any_open = [](const auto& tracks) {
    return absl::c_any_of(tracks, [](const auto& entry) {
      return !entry.second.open_spans.empty() ||
             !entry.second.retired_open_spans.empty();
    });
  };
  return any_open(cached_sync_tracks) || any_open(cached_async_tracks);
}

void DataProvider::IncrementalState::RemoveFlowsOfRemovedSpans(
    RemovedSpanStarts removed) {
  if (removed.empty() || trace_info.flow_events_by_id.empty()) return;
  for (auto& [track, starts] : removed.sync) absl::c_sort(starts);
  for (auto& [track, starts] : removed.async) absl::c_sort(starts);
  const auto has_start = [](absl::Span<const Microseconds> starts,
                            Microseconds ts) {
    const auto it =
        absl::c_lower_bound(starts, ts - kSplitPieceStartToleranceUs);
    return it != starts.end() && *it <= ts + kSplitPieceStartToleranceUs;
  };
  const auto is_removed = [&](const TraceEvent* event) {
    if (event->ph != Phase::kDurationBegin) return false;
    if (event->is_async) {
      const auto it = removed.async.find({event->pid, event->name});
      return it != removed.async.end() && has_start(it->second, event->ts);
    }
    const auto it = removed.sync.find({event->pid, event->tid});
    return it != removed.sync.end() && has_start(it->second, event->ts);
  };
  for (auto it = trace_info.flow_events_by_id.begin();
       it != trace_info.flow_events_by_id.end();) {
    std::vector<const TraceEvent*>& endpoints = it->second;
    for (const TraceEvent* event : endpoints) {
      if (!is_removed(event)) continue;
      const auto count_it =
          flow_category_counts.find(static_cast<int>(event->category));
      if (count_it != flow_category_counts.end() && --count_it->second <= 0) {
        flow_category_counts.erase(count_it);
      }
    }
    endpoints.erase(
        std::remove_if(endpoints.begin(), endpoints.end(), is_removed),
        endpoints.end());
    it = endpoints.empty() ? trace_info.flow_events_by_id.erase(it)
                           : std::next(it);
  }
}

bool DataProvider::IncrementalState::DropOpenSpans() {
  bool dropped = false;
  RemovedSpanStarts removed;
  auto drop_all = [&](CachedThreadTrack& cached,
                      std::vector<Microseconds>& removed_starts) {
    for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
      removed_starts.push_back(os.start_ts);
    }
    for (const CachedThreadTrack::OpenSpan& os : cached.retired_open_spans) {
      removed_starts.push_back(os.start_ts);
    }
    std::vector<size_t> all_open(cached.open_spans.size());
    std::iota(all_open.begin(), all_open.end(), size_t{0});
    std::vector<size_t> all_retired(cached.retired_open_spans.size());
    std::iota(all_retired.begin(), all_retired.end(), size_t{0});
    RemoveOpenSpansFromCachedTrack(cached, all_open, all_retired,
                                   /*shrink=*/false);
    dropped = true;
  };
  // Earliest dropped `XLA Modules` and `XLA Ops` span per process, from which
  // the HLO modules and ops of the dependent tracks are refreshed, like
  // `UpdateCachedTracks()` does for new spans.
  absl::flat_hash_map<ProcessId, Microseconds> dropped_module_min_ts;
  absl::flat_hash_map<ProcessId, Microseconds> dropped_op_min_ts;
  const auto record_min_ts =
      [](const CachedThreadTrack& cached, ProcessId pid,
         absl::flat_hash_map<ProcessId, Microseconds>& min_ts_by_pid) {
        Microseconds min_ts = std::numeric_limits<Microseconds>::max();
        for (const CachedThreadTrack::OpenSpan& os : cached.open_spans) {
          min_ts = std::min(min_ts, os.start_ts);
        }
        for (const CachedThreadTrack::OpenSpan& os :
             cached.retired_open_spans) {
          min_ts = std::min(min_ts, os.start_ts);
        }
        min_ts_by_pid[pid] = min_ts;
      };
  const auto is_role_track =
      [](const absl::flat_hash_map<ProcessId, ThreadId>& tids,
         const std::pair<ProcessId, ThreadId>& pid_tid) {
        const auto it = tids.find(pid_tid.first);
        return it != tids.end() && it->second == pid_tid.second;
      };
  for (auto& [pid_tid, cached] : cached_sync_tracks) {
    if (cached.open_spans.empty() && cached.retired_open_spans.empty()) {
      continue;
    }
    if (is_role_track(trace_info.xla_modules_tids, pid_tid)) {
      record_min_ts(cached, pid_tid.first, dropped_module_min_ts);
    } else if (is_role_track(trace_info.xla_ops_tids, pid_tid)) {
      record_min_ts(cached, pid_tid.first, dropped_op_min_ts);
    }
    drop_all(cached, removed.sync[pid_tid]);
  }
  for (auto& [key, cached] : cached_async_tracks) {
    if (!cached.open_spans.empty() || !cached.retired_open_spans.empty()) {
      drop_all(cached, removed.async[key]);
    }
  }
  RemoveFlowsOfRemovedSpans(std::move(removed));
  if (dropped_module_min_ts.empty() && dropped_op_min_ts.empty()) {
    return dropped;
  }
  const auto refresh = [&](CachedThreadTrack& cached, ProcessId pid,
                           absl::string_view thread_name) {
    if (const auto it = dropped_module_min_ts.find(pid);
        it != dropped_module_min_ts.end()) {
      RefreshCachedTrackHloModules(cached, trace_info, thread_name, it->second);
    }
    if (const auto it = dropped_op_min_ts.find(pid);
        it != dropped_op_min_ts.end()) {
      RefreshCachedTrackHloOps(cached, trace_info, thread_name, it->second);
    }
  };
  for (auto& [pid_tid, cached] : cached_sync_tracks) {
    refresh(cached, pid_tid.first,
            GetResolvedThreadName(trace_info, pid_tid.first, pid_tid.second));
  }
  for (auto& [pid_name, cached] : cached_async_tracks) {
    refresh(cached, pid_name.first, pid_name.second);
  }
  return dropped;
}

bool DataProvider::IncrementalState::IsDeferredByAnimationOrLargeFlushCooldown(
    const Timeline& timeline, absl::Time now) const {
  if (!emitted_timeline_data) {
    return false;
  }
  // Defer mid-stream full-canvas rebuilds while a zoom/pan animation is in
  // flight so pointer interactions stay smooth until the viewport settles.
  if (timeline.visible_range() != timeline.visible_range_target()) {
    return true;
  }
  // Guard against non-monotonic backward wall-clock steps stalling flushes.
  const bool within_flush_cooldown =
      now >= last_flush_time &&
      (now - last_flush_time) < kLargeFlushCooldownInterval;
  return last_flushed_events > kLargeFlushEventThreshold &&
         within_flush_cooldown;
}

bool DataProvider::IncrementalState::ShouldFlushTimeline(
    const Timeline& timeline, TimelineFlushMode flush_mode, absl::Time now,
    bool compacted_globally) const {
  if (is_finishing) return true;
  if (is_refetch || flush_mode == TimelineFlushMode::kDeferFlush) {
    return false;
  }
  if (IsDeferredByAnimationOrLargeFlushCooldown(timeline, now)) {
    return false;
  }
  const bool has_new_process =
      trace_info.process_names.size() != last_flushed_processes;
  const size_t min_events_between_flushes = has_new_process ? 200000 : 1500000;
  const bool should_throttle_flush =
      emitted_timeline_data &&
      last_flushed_events > kLargeFlushEventThreshold &&
      (compacted_globally || (total_ingested_events - last_flushed_events) <
                                 min_events_between_flushes);
  return !should_throttle_flush;
}

void DataProvider::IncrementalState::ResetExpandedStates(
    const Timeline& timeline) {
  base_expanded_states = timeline.GetExpandedStatesToRestore();
  last_emitted_expanded_states = base_expanded_states;
  seen_saved_expanded_states = timeline.saved_expanded_states();
}

void DataProvider::IncrementalState::MergeUserExpandedStates(
    const Timeline& timeline) {
  for (const auto& [key, expanded] :
       GetRestoredExpandedStates(timeline.timeline_data().groups)) {
    const auto it_last = last_emitted_expanded_states.find(key);
    if (it_last == last_emitted_expanded_states.end() ||
        it_last->second != expanded) {
      base_expanded_states[key] = expanded;
      last_emitted_expanded_states[key] = expanded;
    }
  }
  // A state that the user set during this load is saved in the timeline. It
  // applies even if the track is back in the state that was last emitted.
  for (const auto& [key, expanded] : timeline.saved_expanded_states()) {
    const auto [it, inserted] =
        seen_saved_expanded_states.try_emplace(key, expanded);
    if (inserted || it->second != expanded) {
      it->second = expanded;
      base_expanded_states[key] = expanded;
    }
  }
}

void DataProvider::IncrementalState::RecordFlush(Timeline& timeline,
                                                 const DataProvider& provider,
                                                 const TimeBounds& bounds,
                                                 size_t flushed_events,
                                                 size_t flushed_processes) {
  emitted_timeline_data = true;
  has_unflushed_updates = false;
  last_flushed_events = flushed_events;
  last_flushed_processes = flushed_processes;
  last_flush_time = provider.Now();
  last_emitted_expanded_states =
      GetRestoredExpandedStates(timeline.timeline_data().groups);

  UpdateTimeRanges(timeline, bounds, provider.HasKnownTracks());
  if (is_finishing) {
    // The finishing flush drew the timeline without the removed spans.
    removed_open_spans = false;
  }
}

void DataProvider::IncrementalState::UpdateTimeRanges(
    Timeline& timeline, const TimeBounds& batch_bounds, bool has_known_tracks) {
  const bool has_valid_bounds =
      batch_bounds.min < std::numeric_limits<Microseconds>::max();
  if (has_valid_bounds) {
    observed_time_bounds.min =
        std::min(observed_time_bounds.min, batch_bounds.min);
    observed_time_bounds.max =
        std::max(observed_time_bounds.max, batch_bounds.max);
  }
  const TimeBounds& effective_bounds =
      has_valid_bounds ? observed_time_bounds : batch_bounds;
  const bool was_visible_zero = (timeline.visible_range() == TimeRange::Zero());
  const bool has_valid_full_timespan =
      !is_refetch && !visible_range_from_url.has_value() && has_valid_bounds &&
      full_timespan.has_value() && full_timespan->second > full_timespan->first;
  const bool manage_initial_auto_viewport =
      !is_refetch && !visible_range_from_url.has_value() && has_valid_bounds;
  // An initial load left with no events once spans shown in earlier flushes
  // are removed has no time range: reset the ranges those spans set, as for a
  // load without tracks.
  const bool removed_all_events =
      is_finishing && !is_refetch && removed_open_spans && !has_valid_bounds;

  UpdateTimelineTimeRanges(
      timeline, effective_bounds, has_known_tracks && !removed_all_events,
      visible_range_from_url, full_timespan,
      /*skip_default_visible_range=*/manage_initial_auto_viewport);

  const bool is_auto_viewport_unmodified =
      timeline.visible_range() == last_auto_visible_range &&
      timeline.visible_range_target() == last_auto_visible_range;
  auto should_rescale_auto_viewport = [&](const TimeRange& target_range) {
    const Microseconds old_dur = last_auto_visible_range.duration();
    const Microseconds new_dur = target_range.duration();
    if (is_finishing) {
      if (old_dur <= 0.0) return true;
      // Skip final-frame rescaling when exact observed bounds stay within
      // 2% of the Frame 0 anchored viewport to avoid end-of-stream jitter.
      constexpr double kFinishTolerance = 0.02;
      const Microseconds tolerance = old_dur * kFinishTolerance;
      return std::abs(target_range.start() -
                      last_auto_visible_range.start()) >= tolerance ||
             std::abs(target_range.end() - last_auto_visible_range.end()) >=
                 tolerance ||
             std::abs(new_dur - old_dur) >= tolerance;
    }
    return old_dur < 1000000.0 || new_dur > old_dur * 1.15;
  };
  if (manage_initial_auto_viewport) {
    // Reserve the full session span in `data_time_range` from Frame 0, while
    // capping the initial auto-anchored viewport to 3 s so longer traces
    // stream off-screen without rescaling already-rendered rects.
    TimeRange full_range{effective_bounds.min, effective_bounds.max};
    if (has_valid_full_timespan) {
      const Microseconds full_start_us = MillisToMicros(full_timespan->first);
      const Microseconds full_end_us = MillisToMicros(full_timespan->second);
      full_range = {std::min(full_start_us, effective_bounds.min),
                    std::max(full_end_us, effective_bounds.max)};
      timeline.set_data_time_range(full_range);
    }
    const TimeRange target_visible_range =
        fit_initial_viewport_to_trace
            ? full_range
            : CapInitialIncrementalViewport(full_range);
    const bool is_capped =
        target_visible_range.duration() < full_range.duration();
    has_deferred_auto_viewport_update = false;
    if (was_visible_zero) {
      timeline.SetVisibleRange(target_visible_range, /*animate=*/false);
      last_auto_visible_range = timeline.visible_range();
    } else if (is_auto_viewport_unmodified &&
               target_visible_range != last_auto_visible_range) {
      if (should_rescale_auto_viewport(target_visible_range)) {
        timeline.SetVisibleRange(target_visible_range, /*animate=*/false);
        last_auto_visible_range = timeline.visible_range();
      } else {
        has_deferred_auto_viewport_update = !is_finishing;
      }
    }
    if (was_visible_zero || is_auto_viewport_unmodified) {
      timeline.set_initial_auto_visible_range(
          is_capped ? std::make_optional(last_auto_visible_range)
                    : std::nullopt);
    }
  } else if (has_valid_bounds) {
    has_deferred_auto_viewport_update = false;
    if (was_visible_zero) {
      last_auto_visible_range = timeline.visible_range();
    } else if (!is_refetch && visible_range_from_url.has_value() &&
               is_auto_viewport_unmodified) {
      // Re-apply the URL viewport as data_time_range expands in case an
      // early frame without an upfront full-session span clamped a deeplink.
      const TimeRange desired = ComputeConstrainedUrlVisibleRange(
          timeline, *visible_range_from_url);
      if (desired != last_auto_visible_range) {
        timeline.SetVisibleRange(desired, /*animate=*/false);
        last_auto_visible_range = timeline.visible_range();
      }
    }
  }
  if (!full_timespan.has_value() &&
      initial_data_time_range != TimeRange::Zero()) {
    timeline.set_data_time_range(
        {std::min(initial_data_time_range.start(),
                  timeline.fetched_data_time_range().start()),
         std::max(initial_data_time_range.end(),
                  timeline.fetched_data_time_range().end())});
  }
}

void DataProvider::IncrementalState::FlushTimeline(Timeline& timeline,
                                                   DataProvider& provider) {
  MergeUserExpandedStates(timeline);

  TimeBounds time_bounds;
  const std::vector<ProcessId> sorted_pids = GetSortedProcessIds(
      trace_info, provider.known_threads_, provider.known_counters_,
      provider.known_async_tracks_);

  Timeline::ScopedMinimapSyncDefer minimap_defer(timeline);
  timeline.UpdateTimelineData([&]() {
    trace_info.consume_cached_tracks = is_finishing;
    FlameChartTimelineData new_timeline_data = CreateTimelineData(
        trace_info, sorted_pids, GetTop5FlowCategories(flow_category_counts),
        time_bounds, base_expanded_states, timeline.GetPalette(),
        timeline.observed_track_levels(), provider.known_threads_,
        provider.known_counters_, provider.known_async_tracks_,
        /*is_initial_incremental_load=*/!is_refetch);
    if (is_finishing) {
      cached_sync_tracks = {};
      cached_async_tracks = {};
      trace_info.flow_events_by_id.clear();
      trace_info.counters_by_pid_name.clear();
      flow_events = {};
      counter_events = {};
    }
    internal::PrepareTimelineDataForCommit(new_timeline_data);
    return new_timeline_data;
  });
  RecordFlush(timeline, provider, time_bounds, total_ingested_events,
              trace_info.process_names.size());
}

DataProvider::DataProvider() = default;
DataProvider::~DataProvider() = default;
DataProvider::DataProvider(DataProvider&&) noexcept = default;
DataProvider& DataProvider::operator=(DataProvider&&) noexcept = default;

absl::Time DataProvider::Now() const {
  return now_fn_ ? now_fn_() : absl::Now();
}

bool DataProvider::HasKnownTracks() const {
  return !known_threads_.empty() || !known_counters_.empty() ||
         !known_async_tracks_.empty();
}

void DataProvider::Reset() {
  incremental_state_.reset();
  present_flow_categories_.clear();
  process_names_.clear();
  thread_names_.clear();
  process_sort_indices_.clear();
  thread_sort_indices_.clear();
  xla_modules_tids_.clear();
  xla_ops_tids_.clear();
  htv_hints_ = HtvTrackHints();
  known_threads_.clear();
  known_async_tracks_.clear();
  known_async_processes_.clear();
  known_counters_.clear();
  was_compacted_ = false;
  last_load_was_refetch_ = false;
}

void DataProvider::SetDefaultCollapsedTrackNames(
    absl::Span<const std::string> track_names) {
  default_collapsed_tracks_.names.clear();
  default_collapsed_tracks_.names.insert(track_names.begin(),
                                         track_names.end());
}

void DataProvider::SetDefaultCollapsedTrackMaxExpandedLevels(int levels) {
  // A single-level track cannot be collapsed, so it always starts expanded.
  default_collapsed_tracks_.max_expanded_levels = std::max(1, levels);
}

void DataProvider::BeginIncrementalLoad(Timeline& timeline) {
  incremental_state_ = std::make_unique<IncrementalState>();
  incremental_state_->is_refetch =
      HasKnownTracks() && timeline.visible_range() != TimeRange::Zero();
  incremental_state_->allow_compaction = timeline.incremental_fetch_enabled();
  incremental_state_->fit_initial_viewport_to_trace =
      fit_initial_viewport_to_trace_;
  if (!incremental_state_->is_refetch) {
    timeline.ClearSavedFullOverview();
    timeline.set_initial_auto_visible_range(std::nullopt);
  }
  incremental_state_->initial_data_time_range = timeline.data_time_range();
  CopyMetadataToTraceInfo(incremental_state_->trace_info);
  incremental_state_->trace_info.cached_sync_tracks =
      &incremental_state_->cached_sync_tracks;
  incremental_state_->trace_info.cached_async_tracks =
      &incremental_state_->cached_async_tracks;
  incremental_state_->ResetExpandedStates(timeline);
  was_compacted_ = false;
  last_load_was_refetch_ = incremental_state_->is_refetch;
}

void DataProvider::MarkFinishingIncrementalLoad() {
  if (incremental_state_) {
    incremental_state_->is_finishing = true;
  }
}

void DataProvider::ResetObservedLayoutForRemovedSpans(Timeline& timeline) {
  // A refetch never flushes before finishing, so its removed spans never grew
  // the observed layout.
  if (incremental_state_ != nullptr && incremental_state_->is_refetch) return;
  timeline.ClearObservedTrackLevels();
  if (incremental_state_ != nullptr) {
    incremental_state_->observed_time_bounds = TimeBounds();
    incremental_state_->removed_open_spans = true;
  }
}

bool DataProvider::HasPendingRefetchUpdate() const {
  return incremental_state_ &&
         (incremental_state_->has_unflushed_updates ||
          (incremental_state_->is_finishing &&
           (incremental_state_->HasOpenSpans() ||
            incremental_state_->removed_open_spans)) ||
          (incremental_state_->is_finishing &&
           incremental_state_->has_deferred_auto_viewport_update) ||
          (incremental_state_->is_refetch &&
           !incremental_state_->emitted_timeline_data));
}

bool DataProvider::WouldFlushTimelineNow(const Timeline& timeline) const {
  return incremental_state_ &&
         incremental_state_->ShouldFlushTimeline(
             timeline, TimelineFlushMode::kAutoFlush, Now(),
             /*compacted_globally=*/false);
}

bool DataProvider::AppendTraceEventsIncremental(ParsedTraceEvents parsed_events,
                                                Timeline& timeline,
                                                TimelineFlushMode flush_mode) {
  if (!incremental_state_) {
    BeginIncrementalLoad(timeline);
  }
  IncrementalState& state = *incremental_state_;
  if (parsed_events.mpmd_pipeline_view) {
    state.trace_info.is_mpmd = true;
  }
  timeline.set_mpmd_pipeline_view_enabled(state.trace_info.is_mpmd);
  timeline.set_time_axis_unit(parsed_events.time_axis_unit);

  state.MergeRanges(parsed_events.full_timespan,
                    parsed_events.visible_range_from_url);

  const size_t batch_events = parsed_events.flame_events.size() +
                              parsed_events.flow_events.size() +
                              parsed_events.counter_events.size();
  if (batch_events > 0) {
    state.has_any_events = true;
    state.has_unflushed_updates = true;
    state.total_ingested_events += batch_events;
  }
  if (state.is_finishing && !state.has_unflushed_updates &&
      state.emitted_timeline_data && !state.HasOpenSpans() &&
      !state.removed_open_spans) {
    state.UpdateTimeRanges(timeline, state.observed_time_bounds,
                           HasKnownTracks());
    return true;
  }

  IncrementalState::EventBatch batch =
      state.PartitionFlameEvents(parsed_events.flame_events, *this);
  state.IngestFlowAndCounterEvents(parsed_events, *this);
  // The spans cancelled by this batch draw no flows.
  IncrementalState::RemovedSpanStarts cancelled;
  for (const TraceEvent& event : parsed_events.flame_events) {
    if (event.ph != Phase::kDurationCancel) continue;
    if (event.is_async) {
      cancelled.async[{event.pid, event.name}].push_back(event.ts);
    } else {
      cancelled.sync[{event.pid, event.tid}].push_back(event.ts);
    }
  }
  state.RemoveFlowsOfRemovedSpans(std::move(cancelled));
  UpdateFlowCategories(state.flow_category_counts, present_flow_categories_);
  SyncMetadataFromTraceInfo(state.trace_info);

  if (!state.has_any_events && !HasKnownTracks()) {
    ClearTimelineForEmptyTrace(timeline);
    state.ResetForEmptyTrace();
    // The timeline has no tracks now, so these are only the saved states. They
    // still apply to the tracks of later batches.
    state.ResetExpandedStates(timeline);
    last_load_was_refetch_ = false;
    return false;
  }

  state.trace_info.expand_all_processes_by_default =
      expand_all_processes_by_default_;
  state.trace_info.default_collapsed_tracks = &default_collapsed_tracks_;
  state.allow_compaction = timeline.incremental_fetch_enabled();
  absl::flat_hash_set<EventId> pinned_event_ids;
  if (state.allow_compaction) {
    const auto& entry_event_ids = timeline.timeline_data().entry_event_ids;
    const int sel_idx = timeline.selected_event_index();
    if (sel_idx >= 0 && static_cast<size_t>(sel_idx) < entry_event_ids.size()) {
      pinned_event_ids.insert(entry_event_ids[sel_idx]);
    }
    for (const auto& sr : timeline.get_search_results_for_test()) {
      if (sr.event_id != 0) pinned_event_ids.insert(sr.event_id);
    }
    if (const auto pending_id =
            timeline.get_pending_navigation_event_id_for_test();
        pending_id.has_value()) {
      pinned_event_ids.insert(*pending_id);
    }
  }
  state.UpdateCachedTracks(batch, &pinned_event_ids);
  if (state.is_finishing && state.DropOpenSpans()) {
    state.has_unflushed_updates = true;
    state.removed_open_spans = true;
    UpdateFlowCategories(state.flow_category_counts, present_flow_categories_);
  }
  if (state.is_finishing && state.allow_compaction) {
    state.CompactOversizedTracks(&pinned_event_ids);
  }
  const bool compacted_globally =
      state.CompactCachedTracksIfOverBudget(timeline, *this, &pinned_event_ids);
  if (state.is_finishing && !state.is_refetch && state.removed_open_spans) {
    // Let tracks shrink to the levels left and recompute time bounds from the
    // surviving tracks once the removed spans are gone. A refetch never flushes
    // before finishing, so its removed spans never grew the observed layout.
    ResetObservedLayoutForRemovedSpans(timeline);
  }
  was_compacted_ = state.was_compacted;
  // Defer mid-stream full-canvas rebuilds on the step that just ran global
  // compaction so compaction and timeline rebuild do not stack in one frame.
  if (state.ShouldFlushTimeline(timeline, flush_mode, Now(),
                                compacted_globally)) {
    state.FlushTimeline(timeline, *this);
    return true;
  }
  return false;
}

void DataProvider::FinishIncrementalLoad() { incremental_state_.reset(); }

// Processes a vector of TraceEvent structs.
// This function is independent of Emscripten types.
void DataProvider::ProcessTraceEvents(const ParsedTraceEvents& parsed_events,
                                      Timeline& timeline) {
  if (parsed_events.visible_range_from_url.has_value() &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    timeline.set_is_incremental_loading(false);
    return;
  }
  incremental_state_.reset();
  timeline.set_initial_auto_visible_range(std::nullopt);
  was_compacted_ = false;
  last_load_was_refetch_ = false;
  timeline.set_mpmd_pipeline_view_enabled(parsed_events.mpmd_pipeline_view);
  timeline.set_time_axis_unit(parsed_events.time_axis_unit);
  if (parsed_events.flame_events.empty() &&
      parsed_events.counter_events.empty() &&
      parsed_events.flow_events.empty() && !HasKnownTracks()) {
    ClearTimelineForEmptyTrace(timeline);
    if (parsed_events.full_timespan.has_value()) {
      UpdateTimelineTimeRanges(timeline, TimeBounds{}, HasKnownTracks(),
                               parsed_events.visible_range_from_url,
                               parsed_events.full_timespan);
    }
    return;
  }

  TraceInformation<TraceEvent> trace_info;
  trace_info.is_mpmd = parsed_events.mpmd_pipeline_view;
  trace_info.expand_all_processes_by_default = expand_all_processes_by_default_;
  trace_info.default_collapsed_tracks = &default_collapsed_tracks_;
  CopyMetadataToTraceInfo(trace_info);

  absl::btree_map<int, int> flow_category_counts;
  for (const TraceEvent& event : parsed_events.flame_events) {
    switch (event.ph) {
      case Phase::kMetadata:
        HandleMetadataEvent(event, trace_info);
        break;
      case Phase::kComplete:
      case Phase::kDurationBegin:
      case Phase::kDurationEnd:
      case Phase::kInstant:
      case Phase::kInstantDeprecated:
        HandleCompleteEvent(event, trace_info);
        HandleFlowEvent(event, trace_info, flow_category_counts);
        break;
      case Phase::kFlowStart:
      case Phase::kFlowEnd:
        HandleFlowEvent(event, trace_info, flow_category_counts);
        break;
      default:
        // Ignore other event types.
        // TODO: b/444013042 - Check the backend to confirm if we need to handle
        // more types in the future.
        break;
    }
  }

  MergeProcessSortIndices(trace_info);
  for (const TraceEvent& event : parsed_events.flow_events) {
    HandleFlowEvent(event, trace_info, flow_category_counts);
  }

  UpdateFlowCategories(flow_category_counts, present_flow_categories_);

  for (const CounterEvent& event : parsed_events.counter_events) {
    HandleCounterEvent(event, trace_info);
  }

  // Update persistent members from parsed events and metadata.
  SyncMetadataFromTraceInfo(trace_info);

  for (const auto& [pid, events_by_tid] : trace_info.events_by_pid_tid) {
    for (const auto& [tid, events] : events_by_tid) {
      bool has_sync_events = false;
      for (const TraceEvent* event : events) {
        if (event->is_async) {
          known_async_tracks_[pid].insert(event->name);
        } else {
          has_sync_events = true;
        }
      }
      if (has_sync_events) {
        known_threads_.insert({pid, tid});
      }
    }
  }
  for (const auto& [_, events] : trace_info.flow_events_by_id) {
    for (const TraceEvent* event : events) {
      if (!event->is_async && event->tid < kSyntheticOpenSpanTidBit) {
        known_threads_.insert({event->pid, event->tid});
        trace_info.events_by_pid_tid[event->pid].try_emplace(event->tid);
      }
    }
  }
  for (const CounterEvent& event : parsed_events.counter_events) {
    known_counters_[event.pid].insert(event.name);
  }

  // Ensure all pids/tids from sync flow events are registered so that thread
  // tracks are created for them, which is required for level calculation.
  for (const auto& [id, events] : trace_info.flow_events_by_id) {
    for (const TraceEvent* event : events) {
      if (!event->is_async) {
        trace_info.events_by_pid_tid[event->pid].try_emplace(event->tid);
      }
    }
  }

  // Sort events, first by timestamp (ascending), then by duration
  // (descending).
  for (auto& [pid, events_by_tid] : trace_info.events_by_pid_tid) {
    for (auto& [tid, events] : events_by_tid) {
      absl::c_stable_sort(events, [](const TraceEvent* a, const TraceEvent* b) {
        if (a->ts != b->ts) {
          return a->ts < b->ts;
        }
        return a->dur > b->dur;
      });
    }
  }

  for (auto& [id, events] : trace_info.flow_events_by_id) {
    SortFlowEvents(events);
  }

  for (auto& [pid, counters_by_name] : trace_info.counters_by_pid_name) {
    for (auto& [name, events] : counters_by_name) {
      SortCounterEvents(events);
    }
  }

  TimeBounds time_bounds;

  const ExpandedStateMap expanded_states =
      timeline.GetExpandedStatesToRestore();
  if (!parsed_events.visible_range_from_url.has_value() &&
      !timeline.stash_full_overview_on_next_update()) {
    timeline.ClearSavedFullOverview();
  }
  const bool is_initial_load = timeline.timeline_data().groups.empty();
  timeline.ReleaseTimelineEntriesPreservingState();

  const std::vector<ProcessId> sorted_pids = GetSortedProcessIds(
      trace_info, known_threads_, known_counters_, known_async_tracks_);

  FlameChartTimelineData data = CreateTimelineData(
      trace_info, sorted_pids, GetTop5FlowCategories(flow_category_counts),
      time_bounds, expanded_states, timeline.GetPalette(),
      timeline.observed_track_levels(), known_threads_, known_counters_,
      known_async_tracks_);
  if (is_initial_load && !expand_all_processes_by_default_) {
    ExpandDefaultProcessesToFillViewport(
        absl::MakeSpan(data.groups), expanded_states,
        timeline.DefaultExpandViewportHeight());
  }
  if (parsed_events.full_timespan.has_value()) {
    data.time_origin_ps =
        internal::DoublePsToUint64(parsed_events.full_timespan->first * 1e9);
  }

  FinalizeTimelineUpdate(timeline, std::move(data), time_bounds,
                         parsed_events.visible_range_from_url,
                         parsed_events.full_timespan);
}

void DataProvider::IncrementalState::MergeRanges(
    const std::optional<std::pair<Milliseconds, Milliseconds>>&
        incoming_full_timespan,
    const std::optional<std::pair<Milliseconds, Milliseconds>>&
        incoming_visible_range_from_url) {
  if (incoming_full_timespan.has_value()) {
    full_timespan = incoming_full_timespan;
  }
  if (incoming_visible_range_from_url.has_value()) {
    visible_range_from_url = incoming_visible_range_from_url;
  }
}

void DataProvider::IncrementalState::ResetForEmptyTrace() {
  is_refetch = false;
  has_unflushed_updates = false;
  has_deferred_auto_viewport_update = false;
  removed_open_spans = false;
  initial_data_time_range = TimeRange::Zero();
  base_expanded_states.clear();
  last_emitted_expanded_states.clear();
}

bool DataProvider::HasVisibleRangeFromUrl(
    const std::optional<std::pair<Milliseconds, Milliseconds>>&
        visible_range_from_url) const {
  return visible_range_from_url.has_value() ||
         (incremental_state_ != nullptr &&
          incremental_state_->visible_range_from_url.has_value());
}

void DataProvider::FinalizeCommittedTimelineRanges(
    Timeline& timeline, const TimeBounds& bounds,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan,
    bool was_initial_overview_load) const {
  UpdateTimelineTimeRanges(timeline, bounds, HasKnownTracks(),
                           visible_range_from_url, full_timespan);

  if (was_initial_overview_load ||
      (timeline.data_time_range().duration() > 0 &&
       timeline.last_fetch_request_range().duration() >=
           0.9 * timeline.data_time_range().duration())) {
    timeline.ClearSavedFullOverview();
    timeline.MarkCurrentDataAsFullOverview();
  }
}

void DataProvider::FinalizeTimelineUpdate(
    Timeline& timeline, FlameChartTimelineData data, const TimeBounds& bounds,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan) {
  const bool was_initial_overview_load =
      (timeline.visible_range() == TimeRange::Zero() &&
       !visible_range_from_url.has_value());
  Timeline::ScopedMinimapSyncDefer minimap_defer(timeline);
  internal::PrepareTimelineDataForCommit(data);
  timeline.SetTimelineData(std::move(data));

  FinalizeCommittedTimelineRanges(timeline, bounds, visible_range_from_url,
                                  full_timespan, was_initial_overview_load);
}

void SetCompactionFlagsForLoad(CompactionLoadOptions options,
                               Timeline& timeline) {
  const bool is_overview_load = options.is_initial_load &&
                                !options.has_url_range &&
                                timeline.incremental_fetch_enabled() &&
                                !timeline.full_fidelity_mode();
  timeline.set_full_trace_loaded((!timeline.incremental_fetch_enabled() ||
                                  timeline.full_fidelity_mode()) &&
                                 !options.has_url_range);
  timeline.set_is_compacted(is_overview_load);
  timeline.set_window_at_full_resolution(!is_overview_load);
}

const std::vector<int>& DataProvider::GetFlowCategories() const {
  return present_flow_categories_;
}

namespace {

// Returns true if `process_name` is a synthetic/internal trace entry that
// should be excluded from process filter lookups.
bool IsSyntheticProcessName(absl::string_view process_name) {
  return absl::EqualsIgnoreCase(process_name, kAsyncXlaOps) ||
         absl::EqualsIgnoreCase(process_name, kDataMotionLayersUtilization) ||
         absl::StartsWithIgnoreCase(process_name, "Async ");
}

}  // namespace

absl::flat_hash_map<ProcessId, std::string> DataProvider::GetProcessMappings()
    const {
  absl::flat_hash_map<ProcessId, std::string> map;
  for (const auto& [pid, process_name] : process_names_) {
    if (IsSyntheticProcessName(process_name)) {
      continue;
    }
    std::string host_part = process_name.substr(0, process_name.find(' '));
    if (!host_part.empty() && !absl::StartsWith(host_part, "/")) {
      map[pid] = std::move(host_part);
    }
  }
  return map;
}

absl::flat_hash_map<ProcessId, std::string> DataProvider::GetProcessNames()
    const {
  absl::flat_hash_map<ProcessId, std::string> names;
  for (const auto& [pid, process_name] : process_names_) {
    const absl::string_view trimmed_name =
        absl::StripAsciiWhitespace(process_name);
    if (trimmed_name.empty() || IsSyntheticProcessName(trimmed_name)) {
      continue;
    }
    names[pid] = std::string(trimmed_name);
  }
  return names;
}

namespace internal {
void AppendTraceEventForTesting(const TraceEvent* event, int level,
                                FlameChartTimelineData& data) {
  TimeBounds bounds;
  TraceInformation<TraceEvent> trace_info;
  const bool had_empty_pools = data.interned_string_pool.empty() &&
                               data.hlo_module_table.empty() &&
                               data.hlo_op_table.empty();
  const size_t prev_size = data.entry_start_times.size();
  trace_info.name_interner.SetInitialPool(std::move(data.interned_string_pool));
  trace_info.module_interner.SetInitialPool(std::move(data.hlo_module_table));
  trace_info.op_interner.SetInitialPool(std::move(data.hlo_op_table));
  size_t module_cursor = 0;
  Microseconds last_module_lookup_ts =
      std::numeric_limits<Microseconds>::lowest();
  AppendEventToTimelineData(event, level, data, bounds, trace_info,
                            /*thread_name=*/"", /*module_src=*/{},
                            module_cursor, last_module_lookup_ts);
  if (!had_empty_pools || data.entry_start_times.size() > prev_size) {
    data.interned_string_pool = trace_info.name_interner.TakePool();
    data.hlo_module_table = trace_info.module_interner.TakePool();
    data.hlo_op_table = trace_info.op_interner.TakePool();
  }
}

void AppendThreadTrackForTesting(const std::vector<const TraceEvent*>& events,
                                 absl::string_view thread_name, int start_level,
                                 TrackCacheMode cache_mode,
                                 const std::vector<std::string>& preseed,
                                 FlameChartTimelineData& data) {
  TimeBounds bounds;
  int max_level = start_level;
  TraceInformation<TraceEvent> trace_info;
  // Pass 1: Populate a throwaway FlameChartTimelineData with sentinel strings
  // and `events`, then call TakePool() on all three interners to verify
  // TakePool() resets both `pool_` and `map_` before Pass 2.
  {
    FlameChartTimelineData pass1_data;
    TimeBounds pass1_bounds;
    int pass1_max_level = start_level;
    trace_info.name_interner.Intern("pass1_stale_name");
    trace_info.module_interner.Intern("pass1_stale_module");
    trace_info.op_interner.Intern("pass1_stale_op");
    PopulateThreadTrackEvents(events, start_level, pass1_max_level, pass1_data,
                              pass1_bounds, trace_info, thread_name);
    (void)trace_info.name_interner.TakePool();
    (void)trace_info.module_interner.TakePool();
    (void)trace_info.op_interner.TakePool();
  }

  const auto intern_preseed = [&]() {
    for (const std::string& s : preseed) {
      trace_info.name_interner.Intern(s);
      trace_info.module_interner.Intern(s);
      trace_info.op_interner.Intern(s);
    }
  };
  if (cache_mode == TrackCacheMode::kUseCache) {
    // Build cache against `trace_info` before seeding `preseed` so any
    // failure to isolate `trace_info.name_interner` during cache construction
    // shifts `preseed` indices and is caught by tests.
    CachedThreadTrack cached =
        BuildCachedThreadTrack(events, trace_info, thread_name);
    intern_preseed();
    AppendCachedThreadTrackToTimelineData(cached, start_level, max_level, data,
                                          bounds, trace_info);
  } else {
    intern_preseed();
    PopulateThreadTrackEvents(events, start_level, max_level, data, bounds,
                              trace_info, thread_name);
  }
  data.interned_string_pool = trace_info.name_interner.TakePool();
  data.hlo_module_table = trace_info.module_interner.TakePool();
  data.hlo_op_table = trace_info.op_interner.TakePool();
}

GroupIdRuns RemapGroupIdRunsAfterCompactionForTesting(
    const GroupIdRuns& existing, absl::Span<const int32_t> old_to_new,
    size_t new_n, std::vector<GroupIdRelocationForTesting> relocations) {
  std::vector<GroupIdRelocation> internal_relocations;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  internal_relocations.reserve(relocations.size());
  for (const GroupIdRelocationForTesting& reloc : relocations) {
    internal_relocations.push_back(
        {.kept_idx = reloc.kept_idx, .source_idx = reloc.source_idx});
  }
  absl::c_stable_sort(
      internal_relocations,
      [](const GroupIdRelocation& a, const GroupIdRelocation& b) {
        return a.kept_idx < b.kept_idx;
      });
  return RemapGroupIdRunsAfterCompaction(existing, old_to_new, new_n,
                                         internal_relocations);
}
}  // namespace internal

}  // namespace traceviewer
