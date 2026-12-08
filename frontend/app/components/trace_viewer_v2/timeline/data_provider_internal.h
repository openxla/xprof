#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_INTERNAL_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_INTERNAL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

// Package-private incremental ingestion state. Method definitions live in
// `data_provider.cc`.
struct DataProvider::IncrementalState {
  struct EventBatch {
    absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                        std::vector<const TraceEvent*>>
        sync_events;
    absl::flat_hash_map<std::pair<ProcessId, std::string>,
                        std::vector<const TraceEvent*>>
        async_events;
    absl::flat_hash_map<ProcessId, Microseconds> dirty_xla_module_min_ts;
    absl::flat_hash_map<ProcessId, Microseconds> dirty_xla_ops_min_ts;
  };

  std::deque<TraceEvent> flow_events;
  std::deque<CounterEvent> counter_events;
  bool has_any_events = false;
  bool is_refetch = false;
  bool is_finishing = false;
  bool emitted_timeline_data = false;
  bool has_unflushed_updates = false;
  bool has_deferred_auto_viewport_update = false;
  bool was_compacted = false;
  bool allow_compaction = true;
  TraceInformation<TraceEvent> trace_info;
  absl::btree_map<int, int> flow_category_counts;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, CachedThreadTrack>
      cached_sync_tracks;
  absl::flat_hash_map<std::pair<ProcessId, std::string>, CachedThreadTrack>
      cached_async_tracks;
  ExpandedStateMap base_expanded_states;
  ExpandedStateMap last_emitted_expanded_states;
  std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan;
  std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url;
  TimeRange initial_data_time_range = TimeRange::Zero();
  TimeRange last_auto_visible_range = TimeRange::Zero();
  TimeBounds observed_time_bounds;
  size_t total_ingested_events = 0;
  size_t last_flushed_events = 0;
  size_t last_flushed_processes = 0;
  absl::Time last_flush_time = absl::InfinitePast();

  void CopyMetadataFromProvider(const DataProvider& provider);
  void CopyMetadataToProvider(DataProvider& provider) const;
  EventBatch PartitionFlameEvents(absl::Span<const TraceEvent> flame_events,
                                  DataProvider& provider);
  void IngestFlowAndCounterEvents(ParsedTraceEvents& parsed_events,
                                  DataProvider& provider);
  void UpdateCachedTracks(EventBatch& batch,
                          const absl::flat_hash_set<EventId>* absl_nullable
                              pinned_event_ids = nullptr);
  bool ShouldFlushTimeline(const Timeline& timeline,
                           TimelineFlushMode flush_mode, absl::Time now) const;
  void UpdateTimeRanges(Timeline& timeline, const TimeBounds& batch_bounds,
                        bool has_known_tracks);
  void FlushTimeline(Timeline& timeline, DataProvider& provider);
};

namespace internal {

// Base offset for process sort indices of devices not ranked into an MPMD
// stage. Offsets unranked devices past stage ranks with headroom for PID
// tie-breaking.
inline constexpr uint32_t kMpmdUnrankedSortIndexBase = 1u << 30;

// Bit 63 is reserved for synthetic async tracks created in
// PopulateAsyncProcessTracks. In trace JSON, resource_id is a uint64, TSL's
// derived thread IDs are in the 0xdeadbeef... range, and observed host thread
// IDs remain well below 2^59, ensuring bit 63 does not collide with real or
// derived thread IDs.
inline constexpr ThreadId kSyntheticOpenSpanTidBit = 0x8000000000000000ULL;

struct ThreadLevelInfo {
  int start_level = 0;
  int end_level = 0;
};

using AsyncTrackLevels =
    absl::flat_hash_map<ProcessId,
                        absl::btree_map<std::string, ThreadLevelInfo>>;

void ClearTimelineForEmptyTrace(Timeline& timeline);

// Records `name` for `(pid, tid)` and keeps `xla_modules_tids` and
// `xla_ops_tids` mutually exclusive for `(pid, tid)`. Non-XLA renames preserve
// prior role mappings for MPMD empty-track retention.
void RecordThreadNameMetadata(
    ProcessId pid, ThreadId tid, absl::string_view name,
    absl::btree_map<std::pair<ProcessId, ThreadId>, std::string>& thread_names,
    absl::flat_hash_map<ProcessId, ThreadId>& xla_modules_tids,
    absl::flat_hash_map<ProcessId, ThreadId>& xla_ops_tids);

std::string GetDefaultThreadName(ThreadId tid);
std::string ResolveThreadName(absl::string_view thread_name, ThreadId tid);
std::string GetDefaultProcessName(ProcessId pid);

template <typename EventT>
std::string GetResolvedThreadName(const TraceInformation<EventT>& trace_info,
                                  ProcessId pid, ThreadId tid) {
  const auto it = trace_info.thread_names.find({pid, tid});
  return ResolveThreadName(
      it != trace_info.thread_names.end() ? absl::string_view(it->second) : "",
      tid);
}

uint32_t CountContiguousMpmdRanks(
    const absl::flat_hash_map<ProcessId, uint32_t>& sort_indices);

std::vector<int> GetTop5FlowCategories(
    const absl::btree_map<int, int>& flow_category_counts);

ImU32 GetFlowColorForCategory(tsl::profiler::ContextType category,
                              absl::Span<const int> top_5_flow_categories,
                              const ColorPalette& palette);

void UpdateTimelineTimeRanges(
    Timeline& timeline, const TimeBounds& bounds, bool has_known_tracks,
    const std::optional<std::pair<Milliseconds, Milliseconds>>&
        visible_range_from_url,
    const std::optional<std::pair<Milliseconds, Milliseconds>>& full_timespan,
    bool skip_default_visible_range = false);

// Compares two tracks (threads or processes) for ordering in the timeline.
// Tracks are sorted hierarchically:
// 1. Sort index: Unindexed tracks default to sort index 0. Tracks are
//    ordered in ascending order of index value.
// 2. Name: Tracks with explicit names precede unnamed tracks, ordered
//    lexicographically.
// 3. ID: Ordered by ProcessId or ThreadId in ascending order as a tie-breaker.
template <typename IdType>
bool CompareTrackMetadata(std::optional<uint32_t> sort_index_a,
                          std::optional<uint32_t> sort_index_b,
                          std::optional<absl::string_view> name_a,
                          std::optional<absl::string_view> name_b, IdType id_a,
                          IdType id_b) {
  const uint32_t idx_a = sort_index_a.value_or(0);
  const uint32_t idx_b = sort_index_b.value_or(0);
  if (idx_a != idx_b) {
    return idx_a < idx_b;
  }

  if (name_a.has_value() && name_b.has_value()) {
    if (*name_a != *name_b) return *name_a < *name_b;
  } else if (name_a.has_value() != name_b.has_value()) {
    return name_a.has_value();
  }

  return id_a < id_b;
}

template <typename EventT>
bool CompareThreadsForSort(ProcessId pid,
                           const TraceInformation<EventT>& trace_info,
                           ThreadId a, ThreadId b) {
  auto get_thread_sort_index = [&](ThreadId tid) -> std::optional<uint32_t> {
    if (const auto it = trace_info.thread_sort_indices.find({pid, tid});
        it != trace_info.thread_sort_indices.end()) {
      return it->second;
    }
    return std::nullopt;
  };
  auto get_thread_name = [&](ThreadId tid) -> std::optional<absl::string_view> {
    if (const auto it = trace_info.thread_names.find({pid, tid});
        it != trace_info.thread_names.end()) {
      return it->second;
    }
    return std::nullopt;
  };

  return CompareTrackMetadata(get_thread_sort_index(a),
                              get_thread_sort_index(b), get_thread_name(a),
                              get_thread_name(b), a, b);
}

// Merges incoming process sort indices into trace_info.process_sort_indices.
// When incoming ranks provide a strictly better stage coverage, existing stage
// ranks are updated. Fallback indices (>= kMpmdUnrankedSortIndexBase) are only
// inserted if the process has no existing rank, and valid stage ranks (< Base)
// overwrite placeholder unranked indices.
template <typename EventT>
void MergeProcessSortIndices(TraceInformation<EventT>& trace_info) {
  if (trace_info.incoming_process_sort_indices.empty()) {
    return;
  }
  if (!trace_info.is_mpmd) {
    for (const auto& [pid, sort_index] :
         trace_info.incoming_process_sort_indices) {
      trace_info.process_sort_indices[pid] = sort_index;
    }
    return;
  }

  const uint32_t existing_ranks =
      CountContiguousMpmdRanks(trace_info.process_sort_indices);
  const uint32_t incoming_ranks =
      CountContiguousMpmdRanks(trace_info.incoming_process_sort_indices);

  const bool should_overwrite = incoming_ranks > existing_ranks;

  for (const auto& [pid, sort_index] :
       trace_info.incoming_process_sort_indices) {
    if (sort_index >= kMpmdUnrankedSortIndexBase) {
      trace_info.process_sort_indices.try_emplace(pid, sort_index);
    } else if (should_overwrite) {
      trace_info.process_sort_indices[pid] = sort_index;
    } else {
      auto [it, inserted] =
          trace_info.process_sort_indices.try_emplace(pid, sort_index);
      if (!inserted && it->second >= kMpmdUnrankedSortIndexBase) {
        it->second = sort_index;
      }
    }
  }
}

// Returns the flame chart level of the given event.
template <typename EndpointT>
int GetEventFlameChartLevel(const EndpointT& e,
                            const ThreadLevelInfo& level_info,
                            const AsyncTrackLevels& async_track_levels,
                            const FlameChartTimelineData& data) {
  const int start = level_info.start_level;
  const int end = level_info.end_level;
  const Microseconds ts = GetEndpointTs(e);

  // Search from deepest level up.
  for (int lvl = end - 1; lvl >= start; --lvl) {
    const Group* grp = data.FindGroupForLevel(lvl);
    if (grp != nullptr) {
      if (e->is_async ? grp->name != e->name : grp->tid != e->tid) {
        continue;
      }
    }
    if (data.FindEventIndexAt(lvl, ts) >= 0) return lvl;
  }

  // If no covering event was found in the sync thread's levels, check if an
  // async track under the same process and thread covers this timestamp.
  if (!e->is_async) {
    const ProcessId pid = GetEndpointPid(e);
    const ThreadId tid = GetEndpointTid(e);
    const auto it_pid = async_track_levels.find(pid);
    if (it_pid != async_track_levels.end()) {
      for (const auto& [track_name, track_info] : it_pid->second) {
        for (int lvl = track_info.end_level - 1; lvl >= track_info.start_level;
             --lvl) {
          const Group* grp = data.FindGroupForLevel(lvl);
          if (grp != nullptr && grp->tid != tid) {
            continue;
          }
          if (data.FindEventIndexAt(lvl, ts) >= 0) return lvl;
        }
      }
    }
  }

  return start;
}

// Finalizes timeline buffers prior to committing `data` to `Timeline`: logs
// any level-cap drops, frees redundant per-entry level indices when contiguous,
// and shrinks backing storage. `Timeline::UpdateTimelineData` rebuilds
// `level_to_group_index` on commit.
inline void PrepareTimelineDataForCommit(FlameChartTimelineData& data) {
  if (data.dropped_level_cap_events > 0) {
    LOG(ERROR) << "Trace exceeded uint16_t flame chart level cap (65,534); "
               << "dropped " << data.dropped_level_cap_events << " events.";
  }
  if (data.HasContiguousLevelOrder()) {
    std::vector<uint16_t>().swap(data.entry_levels);
    std::vector<int>().swap(data.level_event_indices);
  }
  data.ShrinkToFit();
}

inline void PopulateCounterTrack(
    ProcessId pid, absl::string_view name,
    absl::Span<const CounterEvent* const> events, int& current_level,
    FlameChartTimelineData& data, TimeBounds& bounds, int parent_index = -1) {
  Group group;
  group.type = Group::Type::kCounter;
  group.name = std::string(name);
  group.nesting_level = kCounterNestingLevel;
  group.start_level = current_level;
  group.parent_index = parent_index;
  group.pid = pid;

  // Counters always take one level, so force them to be expanded.
  group.expanded = true;
  group.level_count = 1;

  size_t total_entries = 0;
  // The number of counter events per counter track won't be too large, so
  // it's fine to iterate twice to reserve vector capacity.
  for (const CounterEvent* event : events) {
    total_entries += event->timestamps.size();
  }

  CounterData counter_data;
  if (!events.empty()) {
    counter_data.event_stats = events.front()->event_stats;
    counter_data.unit = events.front()->unit;
  }
  // NOMUTANTS(SBR): Counter vector preallocation hint.
  counter_data.timestamps.reserve(total_entries);
  // NOMUTANTS(SBR): Counter vector preallocation hint.
  counter_data.values.reserve(total_entries);

  // Bulk insert all data first.
  for (const CounterEvent* event : events) {
    if (event->timestamps.empty()) continue;

    counter_data.timestamps.insert(counter_data.timestamps.end(),
                                   event->timestamps.begin(),
                                   event->timestamps.end());
    counter_data.values.insert(counter_data.values.end(),
                               event->values.begin(), event->values.end());

    // Use pre-calculated min/max values from the event.
    counter_data.min_value =
        std::min(counter_data.min_value, event->min_value);
    counter_data.max_value =
        std::max(counter_data.max_value, event->max_value);
  }

  if (!counter_data.values.empty()) {
    // Timestamps are sorted, so we can just look at the first and last
    // elements.
    bounds.min = std::min(bounds.min, counter_data.timestamps.front());
    bounds.max = std::max(bounds.max, counter_data.timestamps.back());
  }

  int child_index = static_cast<int>(data.groups.size());
  group.is_empty = counter_data.values.empty();
  data.groups.push_back(std::move(group));

  if (parent_index != -1) {
    data.groups[parent_index].child_indices.push_back(child_index);
  }

  data.counter_data_by_group_index[child_index] = std::move(counter_data);

  // Increment the level by one for the next group. This will be used for binary
  // search for the visible groups.
  ++current_level;
}

template <typename EventT>
std::vector<ProcessId> GetSortedProcessIds(
    const TraceInformation<EventT>& trace_info,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks) {
  absl::flat_hash_set<ProcessId> pid_set;
  for (const auto& [pid, _] : trace_info.process_names) {
    pid_set.insert(pid);
  }
  for (const auto& [pid, _] : trace_info.events_by_pid_tid) {
    pid_set.insert(pid);
  }
  for (const auto& [pid, _] : trace_info.counters_by_pid_name) {
    pid_set.insert(pid);
  }
  for (const auto& [key, _] : trace_info.thread_names) {
    pid_set.insert(key.first);
  }
  using FlowItem = typename TraceInformation<EventT>::FlowItem;
  for (const auto& [_, events] : trace_info.flow_events_by_id) {
    for (const FlowItem& event : events) {
      pid_set.insert(GetEndpointPid(event));
    }
  }
  for (const auto& [pid, _] : known_threads) {
    pid_set.insert(pid);
  }
  for (const auto& [pid, _] : known_counters) {
    pid_set.insert(pid);
  }
  for (const auto& [pid, _] : known_async_tracks) {
    pid_set.insert(pid);
  }

  std::vector<ProcessId> pids(pid_set.begin(), pid_set.end());

  auto get_process_sort_index = [&](ProcessId pid) -> std::optional<uint32_t> {
    if (const auto it = trace_info.process_sort_indices.find(pid);
        it != trace_info.process_sort_indices.end()) {
      return it->second;
    }
    return trace_info.is_mpmd
               ? std::make_optional(std::numeric_limits<uint32_t>::max())
               : std::nullopt;
  };
  auto get_process_name =
      [&](ProcessId pid) -> std::optional<absl::string_view> {
    if (const auto it = trace_info.process_names.find(pid);
        it != trace_info.process_names.end()) {
      return it->second;
    }
    return std::nullopt;
  };

  absl::c_stable_sort(pids, [&](ProcessId a, ProcessId b) {
    return CompareTrackMetadata(get_process_sort_index(a),
                                get_process_sort_index(b), get_process_name(a),
                                get_process_name(b), a, b);
  });
  return pids;
}

// Converts a floating-point picosecond value to `uint64_t`, clamping non-finite
// or non-positive values to 0 and values >= 2^64 to `uint64_t::max()`.
inline uint64_t DoublePsToUint64(double ps) {
  if (!std::isfinite(ps) || ps <= 0.0) {
    return 0;
  }
  // 2^64 is exact in IEEE 754 double (0x1p64); casting values >= 2^64 to
  // uint64_t is undefined behavior.
  constexpr double kMaxUint64PlusOne = 18446744073709551616.0;
  const double rounded = std::round(ps);
  if (rounded >= kMaxUint64PlusOne) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(rounded);
}

}  // namespace internal

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_INTERNAL_H_
