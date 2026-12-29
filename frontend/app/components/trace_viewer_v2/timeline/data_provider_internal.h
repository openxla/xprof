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
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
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
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

// Package-private incremental ingestion state shared between `data_provider.cc`
// and `data_provider_packed.cc`. Method definitions live in `data_provider.cc`.
struct DataProvider::IncrementalState {
  // Start times of streamed open spans removed (cancelled or dropped), by
  // track.
  struct RemovedSpanStarts {
    absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                        std::vector<Microseconds>>
        sync;
    absl::flat_hash_map<std::pair<ProcessId, std::string>,
                        std::vector<Microseconds>>
        async;
    bool empty() const { return sync.empty() && async.empty(); }
  };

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
  // Whether open spans were cancelled or dropped during this load, which can
  // leave tracks with fewer levels than observed earlier in the stream.
  bool removed_open_spans = false;
  bool has_deferred_auto_viewport_update = false;
  bool was_compacted = false;
  bool allow_compaction = true;
  // Fits the initial auto viewport to the whole trace instead of capping it.
  bool fit_initial_viewport_to_trace = false;
  TraceInformation<TraceEvent> trace_info;
  absl::btree_map<int, int> flow_category_counts;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, CachedThreadTrack>
      cached_sync_tracks;
  absl::flat_hash_map<std::pair<ProcessId, std::string>, CachedThreadTrack>
      cached_async_tracks;
  ExpandedStateMap base_expanded_states;
  ExpandedStateMap last_emitted_expanded_states;
  // `Timeline::saved_expanded_states()` as of `ResetExpandedStates()`, updated
  // by `MergeUserExpandedStates()`. A saved state that differs from it was set
  // by the user since then, and is merged into `base_expanded_states`.
  ExpandedStateMap seen_saved_expanded_states;
  std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan;
  std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url;
  TimeRange initial_data_time_range = TimeRange::Zero();
  TimeRange last_auto_visible_range = TimeRange::Zero();
  TimeBounds observed_time_bounds;
  size_t total_ingested_events = 0;
  size_t last_flushed_events = 0;
  size_t last_flushed_processes = 0;
  absl::Time last_flush_time = absl::InfinitePast();

  EventBatch PartitionFlameEvents(absl::Span<const TraceEvent> flame_events,
                                  DataProvider& provider);
  void IngestFlowAndCounterEvents(ParsedTraceEvents& parsed_events,
                                  DataProvider& provider);
  void UpdateCachedTracks(EventBatch& batch,
                          const absl::flat_hash_set<EventId>* absl_nullable
                              pinned_event_ids = nullptr);
  // Returns true if any cached track still has open spans.
  bool HasOpenSpans() const;
  // Drops the spans still open at the end of the stream, which never closed,
  // like the non-streaming conversion does. Returns true if any was dropped.
  bool DropOpenSpans();
  // Removes the flow endpoints of the begin pieces of `removed` spans, so they
  // draw no flow line and do not bound the timeline.
  void RemoveFlowsOfRemovedSpans(RemovedSpanStarts removed);
  // Compacts any non-XLA-Modules track exceeding `kDefaultMaxTrackEvents`.
  // Used when finishing so per-track compaction runs after `DropOpenSpans()`.
  void CompactOversizedTracks(const absl::flat_hash_set<EventId>* absl_nullable
                                  pinned_event_ids = nullptr);
  // Returns true if global compaction ran during this batch.
  bool CompactCachedTracksIfOverBudget(
      Timeline& timeline, const DataProvider& provider,
      const absl::flat_hash_set<EventId>* absl_nullable pinned_event_ids =
          nullptr);
  bool ShouldFlushTimeline(const Timeline& timeline,
                           TimelineFlushMode flush_mode, absl::Time now,
                           bool compacted_globally = false) const;
  bool IsDeferredByAnimationOrLargeFlushCooldown(const Timeline& timeline,
                                                 absl::Time now) const;
  // Sets the expansion states of this load from `timeline`: the states to
  // restore, and the saved states that they already account for.
  void ResetExpandedStates(const Timeline& timeline);
  void MergeUserExpandedStates(const Timeline& timeline);
  void RecordFlush(Timeline& timeline, const DataProvider& provider,
                   const TimeBounds& bounds, size_t flushed_events,
                   size_t flushed_processes);
  void UpdateTimeRanges(Timeline& timeline, const TimeBounds& batch_bounds,
                        bool has_known_tracks);
  void FlushTimeline(Timeline& timeline, DataProvider& provider);
  void MergeRanges(const std::optional<std::pair<Milliseconds, Milliseconds>>&
                       incoming_full_timespan,
                   const std::optional<std::pair<Milliseconds, Milliseconds>>&
                       incoming_visible_range_from_url);
  void ResetForEmptyTrace();
};

namespace internal {

// Minimum elapsed time between consecutive large progressive flushes.
inline constexpr absl::Duration kLargeFlushCooldownInterval =
    absl::Milliseconds(500);
// Event count threshold above which progressive flushes apply cooldown
// throttling.
inline constexpr size_t kLargeFlushEventThreshold = 250000;

// Track name used for source-code flame tracks that bind to XLA Ops/Modules.
inline constexpr absl::string_view kSourceCode = "Source code";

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

template <typename EventT>
std::string GetResolvedProcessName(const TraceInformation<EventT>& trace_info,
                                   ProcessId pid) {
  if (const auto it = trace_info.process_names.find(pid);
      it != trace_info.process_names.end()) {
    return it->second;
  }
  return GetDefaultProcessName(pid);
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

// Searches a single process's async tracks in reverse level order for the
// deepest event on `tid` covering `ts`, returning its level or `std::nullopt`.
inline std::optional<int> FindAsyncTrackLevel(
    ThreadId tid, Microseconds ts,
    const absl::btree_map<std::string, ThreadLevelInfo>& pid_async_tracks,
    const FlameChartTimelineData& data) {
  for (const auto& [track_name, track_info] : pid_async_tracks) {
    for (int lvl = track_info.end_level - 1; lvl >= track_info.start_level;
         --lvl) {
      const Group* grp = data.FindGroupForLevel(lvl);
      if (grp != nullptr && grp->tid != tid) {
        continue;
      }
      if (data.FindEventIndexAt(lvl, ts) >= 0) return lvl;
    }
  }
  return std::nullopt;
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
  using CleanEndpointT = std::decay_t<EndpointT>;
  constexpr bool kIsTraceEventPtr =
      std::is_same_v<CleanEndpointT, TraceEvent*> ||
      std::is_same_v<CleanEndpointT, const TraceEvent*>;
  bool is_async = false;
  if constexpr (kIsTraceEventPtr) {
    is_async = e->is_async;
  }

  // Search from deepest level up.
  for (int lvl = end - 1; lvl >= start; --lvl) {
    const Group* grp = data.FindGroupForLevel(lvl);
    if (grp != nullptr) {
      if constexpr (kIsTraceEventPtr) {
        if (is_async ? grp->name != e->name : grp->tid != e->tid) {
          continue;
        }
      } else {
        if (grp->tid != GetEndpointTid(e)) {
          continue;
        }
      }
    }
    if (data.FindEventIndexAt(lvl, ts) >= 0) return lvl;
  }

  // If no covering event was found in the sync thread's levels, check if an
  // async track under the same process and thread covers this timestamp.
  if (!is_async) {
    const ProcessId pid = GetEndpointPid(e);
    const ThreadId tid = GetEndpointTid(e);
    const auto it_pid = async_track_levels.find(pid);
    if (it_pid != async_track_levels.end()) {
      if (const std::optional<int> async_lvl =
              FindAsyncTrackLevel(tid, ts, it_pid->second, data);
          async_lvl.has_value()) {
        return *async_lvl;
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

inline void FinalizeCounterTrack(ProcessId pid, absl::string_view name,
                                 CounterData counter_data, int& current_level,
                                 FlameChartTimelineData& data,
                                 TimeBounds& bounds, int parent_index) {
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

  if (!counter_data.values.empty()) {
    // Timestamps are sorted, so we can just look at the first and last
    // elements.
    bounds.min = std::min(bounds.min, counter_data.timestamps.front());
    bounds.max = std::max(bounds.max, counter_data.timestamps.back());
  }

  const int child_index = static_cast<int>(data.groups.size());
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

// Adds to `data` the track of the counter `name`, whose samples are those of
// `events`, one after the other.
//
// `events` must be in the order of their first samples, and their time ranges
// must not overlap, so that the samples of the track are in the order of their
// timestamps: the timeline searches them by time, and holds the value of the
// last one. The producer of a trace sorts the samples of a counter before it
// splits them into series, and a time range gets each sample once, so the
// events of a counter are consecutive parts of its samples.
inline void PopulateCounterTrack(ProcessId pid, absl::string_view name,
                                 absl::Span<const CounterEvent* const> events,
                                 int& current_level,
                                 FlameChartTimelineData& data,
                                 TimeBounds& bounds, int parent_index = -1) {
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

  FinalizeCounterTrack(pid, name, std::move(counter_data), current_level, data,
                       bounds, parent_index);
}

// Moves a single owned `CounterEvent` directly into `data` without copying its
// timestamp/value buffers. Leaves `CounterData` min/max defaults intact when
// `event.timestamps` is empty.
inline void PopulateCounterTrack(ProcessId pid, absl::string_view name,
                                 CounterEvent event, int& current_level,
                                 FlameChartTimelineData& data,
                                 TimeBounds& bounds, int parent_index = -1) {
  CounterData counter_data;
  counter_data.event_stats = std::move(event.event_stats);
  counter_data.unit = event.unit;
  if (!event.timestamps.empty()) {
    counter_data.timestamps = std::move(event.timestamps);
    counter_data.values = std::move(event.values);
    counter_data.min_value = event.min_value;
    counter_data.max_value = event.max_value;
  }
  FinalizeCounterTrack(pid, name, std::move(counter_data), current_level, data,
                       bounds, parent_index);
}

template <typename EventT>
bool CompareProcessesForSort(const TraceInformation<EventT>& trace_info,
                             ProcessId a, ProcessId b) {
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
  return CompareTrackMetadata(get_process_sort_index(a),
                              get_process_sort_index(b), get_process_name(a),
                              get_process_name(b), a, b);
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
  // ProtoEventRef flows are extracted during per-process track packing after
  // PID ordering, so only legacy TraceEvent flow maps contribute extra PIDs.
  if constexpr (!std::is_same_v<EventT, ProtoEventRef>) {
    using FlowItem = typename TraceInformation<EventT>::FlowItem;
    for (const auto& [_, events] : trace_info.flow_events_by_id) {
      for (const FlowItem& event : events) {
        pid_set.insert(GetEndpointPid(event));
      }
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
  absl::c_stable_sort(pids, [&](ProcessId a, ProcessId b) {
    return CompareProcessesForSort(trace_info, a, b);
  });
  return pids;
}

inline Microseconds CounterEventFirstTimestamp(const CounterEvent& event) {
  return event.timestamps.empty() ? std::numeric_limits<Microseconds>::max()
                                  : event.timestamps.front();
}

inline void SortCounterEvents(std::vector<const CounterEvent*>& events) {
  absl::c_stable_sort(events, [](const CounterEvent* a, const CounterEvent* b) {
    return CounterEventFirstTimestamp(*a) < CounterEventFirstTimestamp(*b);
  });
}

inline void SortCounterIndices(std::vector<size_t>& indices,
                               absl::Span<const CounterEvent> counter_storage) {
  absl::c_stable_sort(indices, [&](size_t a, size_t b) {
    return CounterEventFirstTimestamp(counter_storage[a]) <
           CounterEventFirstTimestamp(counter_storage[b]);
  });
}

inline void UpdateFlowCategories(
    const absl::btree_map<int, int>& flow_category_counts,
    std::vector<int>& present_flow_categories) {
  present_flow_categories.clear();
  for (const auto& [category, _] : flow_category_counts) {
    present_flow_categories.push_back(category);
  }
}

struct ProcessTrackPresence {
  bool has_thread_tracks = false;
  bool has_known_counters = false;
};

template <typename EventT>
ProcessTrackPresence CheckProcessTrackPresence(
    ProcessId pid, bool has_sync_events, bool has_async_events,
    bool has_counter_events, const TraceInformation<EventT>& trace_info,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks) {
  const auto it_thread_names = trace_info.thread_names.lower_bound({pid, 0});
  const bool has_named_threads =
      (it_thread_names != trace_info.thread_names.end() &&
       it_thread_names->first.first == pid);
  const auto it_known_threads = known_threads.lower_bound({pid, 0});
  const bool has_known_threads = (it_known_threads != known_threads.end() &&
                                  it_known_threads->first == pid);
  const bool has_known_async = known_async_tracks.contains(pid);
  return ProcessTrackPresence{
      .has_thread_tracks = has_sync_events || has_named_threads ||
                           has_known_threads || has_async_events ||
                           has_known_async,
      .has_known_counters = has_counter_events || known_counters.contains(pid),
  };
}

struct ProcessHeaderGroup {
  std::string group_name;
  int start_level = 0;
  int group_index = 0;
};

template <typename EventT>
ProcessHeaderGroup EmitProcessHeaderGroup(
    ProcessId pid, const TraceInformation<EventT>& trace_info,
    const ExpandedStateMap& expanded_states, int current_level,
    FlameChartTimelineData& data) {
  std::string process_group_name = GetResolvedProcessName(trace_info, pid);

  const bool process_expanded =
      FindExpandedState(
          expanded_states,
          {{kProcessNestingLevel, process_group_name, ""}, /*is_async=*/false})
          .value_or(trace_info.expand_all_processes_by_default ||
                    data.groups.empty());

  std::string track_subtitle;

  const size_t separator_pos = process_group_name.find(' ');
  if (separator_pos != std::string::npos) {
    track_subtitle = process_group_name.substr(0, separator_pos);
  }

  const int process_index = static_cast<int>(data.groups.size());
  data.groups.push_back({.name = process_group_name,
                         .subtitle = std::move(track_subtitle),
                         .start_level = current_level,
                         .nesting_level = kProcessNestingLevel,
                         .expanded = process_expanded,
                         .parent_index = -1,
                         .pid = pid});
  trace_info.htv_hints.ApplyTo(data.groups.back());
  return ProcessHeaderGroup{.group_name = std::move(process_group_name),
                            .start_level = current_level,
                            .group_index = process_index};
}

inline void FinalizeProcessHeaderGroup(bool is_mpmd,
                                       const ProcessHeaderGroup& header,
                                       int current_level,
                                       FlameChartTimelineData& data) {
  if (is_mpmd &&
      data.groups.size() == static_cast<size_t>(header.group_index + 1)) {
    data.groups.pop_back();
  } else {
    data.groups[header.group_index].level_count =
        current_level - header.start_level;
    data.groups[header.group_index].has_children =
        !data.groups[header.group_index].child_indices.empty();
  }
}

// Resolves whether the `"TEC Tracks"` container group should start expanded.
// Checks explicit saved expanded state first; outside an initial streaming
// load, defaults to expanded only when transitioning from an expanded
// standalone single sync TEC track present in `tec_tids`.
template <typename EventT>
bool ResolveTecGroupExpandedState(
    const TraceInformation<EventT>& trace_info,
    const ExpandedStateMap& expanded_states,
    const ObservedTrackLevels& observed_track_levels,
    bool is_initial_incremental_load, ProcessId pid,
    const std::string& process_group_name,
    absl::Span<const ThreadId> tec_tids) {
  const ExpandedStateKey tec_group_key{
      {kThreadNestingLevel, kTecTracksGroupName, process_group_name},
      /*is_async=*/false};
  if (const std::optional<bool> explicit_expanded =
          FindExpandedState(expanded_states, tec_group_key);
      explicit_expanded.has_value()) {
    return *explicit_expanded;
  }
  if (is_initial_incremental_load) {
    return false;
  }
  return observed_track_levels
      .FindSingleTecTransitionExpanded(
          process_group_name, pid, tec_tids, expanded_states,
          [&](ThreadId tid) {
            return GetResolvedThreadName(trace_info, pid, tid);
          })
      .value_or(false);
}

// Resolves the expanded state for a sync or async thread track, respecting
// explicit saved state, default-collapsed track rules, observed multi-level
// history, and single-to-grouped TEC alternate keys.
template <typename EventT>
bool ResolveThreadTrackExpandedState(
    const TraceInformation<EventT>& trace_info,
    const ExpandedStateMap& expanded_states,
    const ObservedTrackLevels& observed_track_levels, ProcessId pid,
    ThreadId tid, const std::string& thread_group_name,
    absl::string_view process_group_name, const std::string& parent_group_name,
    int nesting_level, int current_levels, bool is_async,
    bool is_tec_subtrack) {
  const bool is_default_collapsed_track =
      (nesting_level == kThreadNestingLevel || is_tec_subtrack) &&
      trace_info.default_collapsed_tracks != nullptr &&
      trace_info.default_collapsed_tracks->names.contains(thread_group_name);
  const int max_expanded_levels =
      is_default_collapsed_track
          ? trace_info.default_collapsed_tracks->max_expanded_levels
          : 0;
  int effective_level_count = current_levels;
  if (is_default_collapsed_track && current_levels <= max_expanded_levels) {
    const int observed_levels =
        is_async ? observed_track_levels.GetForAsyncTrack(process_group_name,
                                                          thread_group_name)
                 : observed_track_levels.GetForThreadTrack(
                       process_group_name, thread_group_name, pid, tid);
    effective_level_count = std::max(current_levels, observed_levels);
  }
  const bool fallback_expanded = !is_default_collapsed_track ||
                                 effective_level_count <= max_expanded_levels;
  const ExpandedStateKey state_key{
      {nesting_level, thread_group_name, parent_group_name}, is_async};
  std::optional<GroupKey> alternate_sync_key;
  if (!is_async && IsTecTrack(thread_group_name)) {
    alternate_sync_key =
        is_tec_subtrack
            ? MakeThreadGroupKey(process_group_name, thread_group_name)
            : MakeTecSubTrackKey(process_group_name, thread_group_name);
  }
  return FindExpandedState(expanded_states, state_key, alternate_sync_key)
      .value_or(fallback_expanded);
}

// Emits collected TEC tracks for `pid`: a single TEC track is emitted directly
// under `process_index`; two or more are grouped under a `"TEC Tracks"` parent
// that defaults to collapsed unless transitioning from an expanded standalone
// single sync TEC track.
template <typename EventT>
void EmitTecTracksGroup(
    const TraceInformation<EventT>& trace_info,
    const ExpandedStateMap& expanded_states,
    const ObservedTrackLevels& observed_track_levels,
    bool is_initial_incremental_load, ProcessId pid,
    const std::string& process_group_name, int process_index,
    absl::Span<const ThreadId> tec_tids, int& current_level,
    FlameChartTimelineData& data,
    absl::FunctionRef<void(size_t tec_index,
                           const std::string& parent_group_name,
                           int parent_index, int nesting_level)>
        emit_track) {
  if (tec_tids.empty()) {
    return;
  }
  if (tec_tids.size() == 1) {
    emit_track(/*tec_index=*/0, process_group_name, process_index,
               kThreadNestingLevel);
    return;
  }
  const bool tec_group_expanded = ResolveTecGroupExpandedState(
      trace_info, expanded_states, observed_track_levels,
      is_initial_incremental_load, pid, process_group_name, tec_tids);
  const int tec_group_index = static_cast<int>(data.groups.size());
  const int tec_start_level = current_level;
  data.groups.push_back({.type = Group::Type::kFlame,
                         .name = std::string(kTecTracksGroupName),
                         .start_level = tec_start_level,
                         .nesting_level = kThreadNestingLevel,
                         .expanded = tec_group_expanded,
                         .parent_index = process_index,
                         .has_children = true,
                         .pid = pid});
  data.groups[process_index].child_indices.push_back(tec_group_index);

  const std::string tec_parent_group_name =
      MakeScopedParentName(process_group_name, kTecTracksGroupName);
  for (size_t i = 0; i < tec_tids.size(); ++i) {
    emit_track(i, tec_parent_group_name, tec_group_index,
               kSubTrackNestingLevel);
  }
  data.groups[tec_group_index].level_count = current_level - tec_start_level;
}

template <typename EventT>
bool IsUnrankedMpmdProcess(ProcessId pid,
                           const TraceInformation<EventT>& trace_info) {
  if (trace_info.process_sort_indices.empty()) {
    return false;
  }
  const auto it_sort = trace_info.process_sort_indices.find(pid);
  return it_sort == trace_info.process_sort_indices.end() ||
         it_sort->second >= kMpmdUnrankedSortIndexBase;
}

// Returns true if an empty sync thread track should be omitted in MPMD mode.
// Precondition: `trace_info.is_mpmd` is true and the track has no events.
template <typename EventT>
bool ShouldSkipEmptyMpmdSyncTrack(
    ProcessId pid, ThreadId tid, absl::string_view thread_name,
    absl::string_view resolved_thread_name,
    absl::string_view process_group_name, bool is_unranked_mpmd_process,
    const TraceInformation<EventT>& trace_info,
    const ObservedTrackLevels& observed_track_levels) {
  if (is_unranked_mpmd_process) {
    return true;
  }
  const auto it_xla_tid = trace_info.xla_modules_tids.find(pid);
  const bool is_primary_mpmd_track =
      (thread_name == kXlaModules ||
       (it_xla_tid != trace_info.xla_modules_tids.end() &&
        it_xla_tid->second == tid));
  if (is_primary_mpmd_track) {
    return false;
  }
  return observed_track_levels.GetForThreadTrack(
             process_group_name, resolved_thread_name, pid, tid) == 0;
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

template <typename EventT>
void DataProvider::CopyMetadataToTraceInfo(
    TraceInformation<EventT>& trace_info) const {
  trace_info.process_names = process_names_;
  trace_info.thread_names = thread_names_;
  trace_info.process_sort_indices = process_sort_indices_;
  trace_info.thread_sort_indices = thread_sort_indices_;
  trace_info.xla_modules_tids = xla_modules_tids_;
  trace_info.xla_ops_tids = xla_ops_tids_;
  trace_info.htv_hints = htv_hints_;
  trace_info.async_processes_by_events = known_async_processes_;
}

template <typename EventT>
void DataProvider::SyncMetadataFromTraceInfo(
    const TraceInformation<EventT>& trace_info) {
  process_names_ = trace_info.process_names;
  thread_names_ = trace_info.thread_names;
  process_sort_indices_ = trace_info.process_sort_indices;
  thread_sort_indices_ = trace_info.thread_sort_indices;
  xla_modules_tids_ = trace_info.xla_modules_tids;
  xla_ops_tids_ = trace_info.xla_ops_tids;
  htv_hints_ = trace_info.htv_hints;
  known_async_processes_ = trace_info.async_processes_by_events;
}

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_INTERNAL_H_
