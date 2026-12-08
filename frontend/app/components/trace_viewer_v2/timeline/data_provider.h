#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

enum class TimelineFlushMode {
  kAutoFlush,
  kDeferFlush,
};

class DataProvider {
 public:
  using TimelineFlushMode = ::traceviewer::TimelineFlushMode;
  using NowFn = absl::AnyInvocable<absl::Time() const>;

  DataProvider();
  ~DataProvider();

  DataProvider(DataProvider&&) noexcept;
  DataProvider& operator=(DataProvider&&) noexcept;

  // Returns a list of flow categories present in the trace.
  const std::vector<int>& GetFlowCategories() const;

  // Returns process mappings (pid -> hostname).
  absl::flat_hash_map<ProcessId, std::string> GetProcessMappings() const;

  // Processes vectors of TraceEvent structs.
  void ProcessTraceEvents(const ParsedTraceEvents& parsed_events,
                          Timeline& timeline);

  // Prepares incremental loading state for a new fetch while keeping
  // persistent track registries across zoom/pan refetches.
  void BeginIncrementalLoad(Timeline& timeline);

  // Incrementally appends a batch of parsed trace events and updates the
  // timeline using per-track packed event caching. Returns true if the timeline
  // was flushed during this call.
  bool AppendTraceEventsIncremental(
      ParsedTraceEvents parsed_events, Timeline& timeline,
      TimelineFlushMode flush_mode = TimelineFlushMode::kAutoFlush);

  // Releases temporary incremental batch buffers after all chunks of a fetch
  // have been processed.
  void FinishIncrementalLoad();

  // Marks that the incremental load is finishing so any deferred refetch
  // timeline update is flushed.
  void MarkFinishingIncrementalLoad();

  // Returns true if any track was compacted during the current or most recent
  // incremental load. `BeginIncrementalLoad()`, `ProcessTraceEvents()`, and
  // `Reset()` clear this flag.
  bool was_compacted() const { return was_compacted_; }
  bool last_load_was_refetch() const { return last_load_was_refetch_; }

  // Returns true if a refetch is still waiting to flush its timeline update.
  bool HasPendingRefetchUpdate() const;

  // Clears persistent session metadata and track registries, preserving
  // host-configured default expansion settings. Call
  // `Timeline::ResetForNewDataset()` separately when switching datasets on a
  // `Timeline`.
  void Reset();

  // Expands every process track by default instead of only the first process.
  // Preserved across `Reset()`.
  void set_expand_all_processes_by_default(bool enabled) {
    expand_all_processes_by_default_ = enabled;
  }
  bool expand_all_processes_by_default() const {
    return expand_all_processes_by_default_;
  }

  // Configures thread-level tracks that start collapsed to a single line when
  // they span multiple levels. Preserved across `Reset()`.
  void SetDefaultCollapsedTrackNames(absl::Span<const std::string> track_names);
  const absl::flat_hash_set<std::string>& default_collapsed_track_names()
      const {
    return default_collapsed_track_names_;
  }

  // Returns true if any threads, counters, or async tracks are registered.
  bool HasKnownTracks() const;

  std::optional<ThreadId> GetXlaModulesTid(ProcessId pid) const {
    const auto it = xla_modules_tids_.find(pid);
    return it != xla_modules_tids_.end() ? std::optional<ThreadId>(it->second)
                                         : std::nullopt;
  }

  void SetNowFnForTest(NowFn now_fn) { now_fn_ = std::move(now_fn); }

 private:
  struct IncrementalState;

  absl::Time Now() const;

  // Post-ingestion hook that updates timeline data and time ranges for
  // TraceEvent ingestion.
  void FinalizeTimelineUpdate(
      Timeline& timeline, FlameChartTimelineData data, const TimeBounds& bounds,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan);

  std::vector<int> present_flow_categories_;
  absl::flat_hash_map<ProcessId, std::string> process_names_;
  absl::btree_map<std::pair<ProcessId, ThreadId>, std::string> thread_names_;
  absl::flat_hash_map<ProcessId, uint32_t> process_sort_indices_;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, uint32_t>
      thread_sort_indices_;
  absl::flat_hash_map<ProcessId, ThreadId> xla_modules_tids_;
  absl::flat_hash_map<ProcessId, ThreadId> xla_ops_tids_;
  absl::btree_set<std::pair<ProcessId, ThreadId>> known_threads_;
  absl::btree_map<ProcessId, absl::btree_set<std::string>> known_async_tracks_;
  absl::flat_hash_set<ProcessId> known_async_processes_;
  absl::btree_map<ProcessId, absl::btree_set<std::string>> known_counters_;
  std::unique_ptr<IncrementalState> incremental_state_;
  bool was_compacted_ = false;
  bool last_load_was_refetch_ = false;
  bool expand_all_processes_by_default_ = false;
  absl::flat_hash_set<std::string> default_collapsed_track_names_;
  NowFn now_fn_;
};

// Options describing an incoming trace load for `SetCompactionFlagsForLoad`.
struct CompactionLoadOptions {
  bool is_initial_load = false;
  bool has_url_range = false;
};

// Configures timeline compaction and full-resolution flags for an incoming
// trace load based on whether it is the initial overview load and whether an
// explicit URL visible range was supplied.
void SetCompactionFlagsForLoad(CompactionLoadOptions options,
                               Timeline& timeline);

namespace internal {
enum class TrackCacheMode : uint8_t {
  kDirect,
  kUseCache,
};

struct GroupIdRelocationForTesting {
  uint32_t kept_idx = 0;
  uint32_t source_idx = 0;
};

void AppendTraceEventForTesting(const TraceEvent* event, int level,
                                FlameChartTimelineData& data);
void AppendThreadTrackForTesting(const std::vector<const TraceEvent*>& events,
                                 absl::string_view thread_name, int start_level,
                                 TrackCacheMode cache_mode,
                                 const std::vector<std::string>& preseed,
                                 FlameChartTimelineData& data);
GroupIdRuns RemapGroupIdRunsAfterCompactionForTesting(
    const GroupIdRuns& existing, absl::Span<const int32_t> old_to_new,
    size_t new_n, std::vector<GroupIdRelocationForTesting> relocations);
}  // namespace internal

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_
