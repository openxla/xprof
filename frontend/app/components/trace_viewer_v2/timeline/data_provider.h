#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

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

  // Returns trimmed process names (pid -> process name), excluding empty/blank
  // and synthetic entries while keeping unprefixed device and CPU names.
  absl::flat_hash_map<ProcessId, std::string> GetProcessNames() const;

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

  // Forgets the track levels and time range observed by earlier flushes of an
  // initial incremental load, so that the final commit shrinks to the layout
  // left once spans already shown are removed.
  void ResetObservedLayoutForRemovedSpans(Timeline& timeline);

  // Returns true if any track was compacted during the current or most recent
  // incremental load. `BeginIncrementalLoad()`, `ProcessTraceEvents()`, and
  // `Reset()` clear this flag.
  bool was_compacted() const { return was_compacted_; }
  bool last_load_was_refetch() const { return last_load_was_refetch_; }

  // Returns true if a refetch is still waiting to flush its timeline update.
  bool HasPendingRefetchUpdate() const;

  // Returns true if an immediate auto-flush would pass mid-stream throttling
  // checks (cooldown, event delta, and no active viewport animation).
  bool WouldFlushTimelineNow(const Timeline& timeline) const;

  // Processes a protobuf TraceDataResponse directly into columnar timeline
  // storage in display order.
  void ProcessTraceEvents(const xprof::TraceDataResponse& response,
                          Timeline& timeline,
                          std::optional<std::pair<Milliseconds, Milliseconds>>
                              visible_range_from_url = std::nullopt);

  // Processes a serialized protobuf TraceDataResponse by indexing
  // complete_events wire slices and streaming tracks directly into columnar
  // timeline storage. Invokes `release_source_buffer` at most once once
  // `serialized_proto` is no longer needed (immediately after the track loop
  // before flow lines, colors, and mip pyramids are constructed, or upfront on
  // an ignored stale refetch), and never invokes it when returning false. If
  // `details_out` is non-null, populates it with `(name, value)` pairs from
  // `response.details` on non-stale success. Returns false if
  // `serialized_proto` is not a valid TraceDataResponse.
  bool ProcessSerializedTraceEvents(
      absl::string_view serialized_proto, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url = std::nullopt,
      std::vector<std::pair<std::string, bool>>* absl_nullable details_out =
          nullptr,
      absl::FunctionRef<void()> release_source_buffer = [] {});

  // Processes a Zstandard-compressed serialized protobuf TraceDataResponse by
  // streaming decompression through `ZstdDecompressorContext::DecompressStream`
  // and `IncrementalWireSplitter`, indexing `complete_events` wire slices and
  // streaming tracks directly into columnar timeline storage, and releasing
  // decompression and slice buffers immediately after the track loop before
  // flow lines, colors, and mip pyramids are constructed. Invokes
  // `on_compressed_consumed` at most once once `compressed_data` is no longer
  // needed—either upfront on an ignored stale refetch or immediately after Zstd
  // decompression and outer wire framing succeed. Because nested protobuf or
  // event-series slice parsing runs afterward, this method can still return
  // false after invoking `on_compressed_consumed`; callers freeing raw buffers
  // on failure must make cleanup idempotent. If `details_out` is non-null,
  // populates it with `(name, value)` pairs from `response.details` on
  // non-stale success. Returns false on decompression or wire parsing failure.
  bool ProcessCompressedTraceEvents(
      absl::string_view compressed_data, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url = std::nullopt,
      std::vector<std::pair<std::string, bool>>* absl_nullable details_out =
          nullptr,
      absl::FunctionRef<void()> on_compressed_consumed = [] {});

  // Processes pre-paired streamed trace events where complete_events are
  // provided as serialized TraceEventSeries wire slices and `response` carries
  // metadata, interned_strings, details, counter_events, and pre-paired
  // async_events. Releases input buffers via `release_input_buffers`
  // immediately after unpacking tracks. Returns false if async or complete wire
  // slice indexing fails.
  bool ProcessStreamedTraceEvents(
      const xprof::TraceDataResponse& response,
      absl::Span<const absl::string_view> complete_event_slices,
      absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url = std::nullopt,
      absl::FunctionRef<void(size_t)> release_slice_buffer = [](size_t) {});

  // Commits pre-packed streamed complete and async tracks alongside header
  // metadata, interned_strings, and pre-decoded counter events into `timeline`,
  // splicing and freeing each 12 B/ev RowBuffer::Page in display order.
  // Callers should pass at most one `StagedPackedTrack*` per `(pid, tid)` in
  // `staged_complete_tracks` (if duplicates are supplied, the last entry wins
  // and superseded tracks are released). `staged_async_tracks` entries whose
  // `name_ref()` resolve to the same `(pid, async_name)` are each emitted
  // without dropping events. When an incremental load is active, automatically
  // marks the incremental state as finishing so final viewport rescaling runs
  // even if the caller did not invoke `MarkFinishingIncrementalLoad()`
  // beforehand.
  void ProcessPrepackedStreamedTraceEvents(
      const xprof::TraceDataResponse& response,
      std::vector<std::string> interned_strings,
      absl::Span<StagedPackedTrack* const> staged_complete_tracks,
      absl::Span<StagedPackedTrack* const> staged_async_tracks,
      absl::Span<const ProcessId> async_pids,
      std::vector<CounterEvent> prepacked_counters,
      absl::FunctionRef<void()> release_header_metadata,
      absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url = std::nullopt);

  // Non-destructively publishes a progressive snapshot of staged packed tracks,
  // header metadata, interned strings, and counters into `timeline` during an
  // active incremental load. Enforces mid-animation deferral, the large-flush
  // cooldown policy shared with `IncrementalState::ShouldFlushTimeline`, and
  // initial `full_timespan` viewport anchoring without mutating or releasing
  // staged track pages. Expects unique `(pid, tid)` entries in
  // `staged_complete_tracks` (last entry wins on duplicate without releasing
  // caller-owned pages); colliding resolved `(pid, async_name)` tracks in
  // `staged_async_tracks` are each snapshotted. Returns true when a snapshot
  // was published to `timeline`, or false when deferred.
  bool PublishPackedProgressiveSnapshot(
      const xprof::TraceDataResponse& response,
      absl::Span<const std::string> interned_strings,
      absl::Span<StagedPackedTrack* const> staged_complete_tracks,
      absl::Span<StagedPackedTrack* const> staged_async_tracks,
      absl::Span<const ProcessId> async_pids,
      absl::Span<const CounterEvent> staged_counters,
      std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      Timeline& timeline);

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

  // Opens the initial load fitted to the whole trace, as Reset view does,
  // instead of to its first seconds. Preserved across `Reset()`.
  void set_fit_initial_viewport_to_trace(bool enabled) {
    fit_initial_viewport_to_trace_ = enabled;
  }

  // Configures thread-level tracks that start collapsed to a single line when
  // they span multiple levels. Preserved across `Reset()`.
  void SetDefaultCollapsedTrackNames(absl::Span<const std::string> track_names);
  const absl::flat_hash_set<std::string>& default_collapsed_track_names()
      const {
    return default_collapsed_tracks_.names;
  }

  // Keeps the tracks configured by `SetDefaultCollapsedTrackNames()` expanded
  // by default while they span at most `levels` levels. `levels` is 1 by
  // default, so every multi-level one starts collapsed; values below 1 are
  // treated as 1. Preserved across `Reset()`.
  void SetDefaultCollapsedTrackMaxExpandedLevels(int levels);
  int default_collapsed_track_max_expanded_levels() const {
    return default_collapsed_tracks_.max_expanded_levels;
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

  enum class PrepackedCommitMode : uint8_t {
    kFinalSplice,
    kProgressiveSnapshot,
  };

  struct ProtoIngestOptions {
    bool use_wire_complete_series = false;
    bool async_events_already_paired = false;
  };

  absl::Time Now() const;

  void InitProtoTraceInfo(const xprof::TraceDataResponse& response,
                          bool mpmd_pipeline_view,
                          std::vector<std::string> interned_strings,
                          absl::Span<const ProcessId> async_pids,
                          TraceInformation<ProtoEventRef>& trace_info) const;
  template <typename EventT>
  void CopyMetadataToTraceInfo(TraceInformation<EventT>& trace_info) const;
  template <typename EventT>
  void SyncMetadataFromTraceInfo(const TraceInformation<EventT>& trace_info);

  // Shared post-ingestion hook that updates timeline data and time ranges for
  // both TraceEvent and TraceDataResponse ingestion overloads.
  void FinalizeTimelineUpdate(
      Timeline& timeline, FlameChartTimelineData data, const TimeBounds& bounds,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan);

  // Updates timeline time ranges and saves the full overview after
  // `timeline` has already been updated with committed data.
  void FinalizeCommittedTimelineRanges(
      Timeline& timeline, const TimeBounds& bounds,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan,
      bool was_initial_overview_load) const;

  // Returns true if `visible_range_from_url` is set or `incremental_state_`
  // remembers a URL visible range from an earlier progressive snapshot.
  bool HasVisibleRangeFromUrl(
      const std::optional<std::pair<Milliseconds, Milliseconds>>&
          visible_range_from_url) const;

  bool IngestSplitNonCompleteWire(
      std::string non_complete_wire,
      std::vector<absl::string_view> complete_event_slices,
      std::vector<absl::string_view> async_event_slices,
      absl::FunctionRef<void()> release_backing_buffers,
      absl::FunctionRef<void(size_t)> release_slice_buffer,
      absl::FunctionRef<void(size_t)> release_async_slice_buffer,
      Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      std::vector<std::pair<std::string, bool>>* absl_nullable details_out);

  bool ProcessPrepackedTraceEventsInternal(
      const xprof::TraceDataResponse& response,
      std::vector<std::string> interned_strings,
      absl::Span<StagedPackedTrack* const> staged_complete_tracks,
      absl::Span<StagedPackedTrack* const> staged_async_tracks,
      absl::Span<const ProcessId> async_pids,
      std::vector<CounterEvent> owned_counters,
      absl::Span<const CounterEvent> borrowed_counters,
      absl::FunctionRef<void()> release_header_metadata,
      absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          explicit_full_timespan,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      PrepackedCommitMode commit_mode);

  bool ProcessProtoTraceEventsInternal(
      const xprof::TraceDataResponse& response,
      std::vector<std::string> interned_strings,
      absl::Span<const absl::string_view> complete_event_slices,
      ProtoIngestOptions options,
      absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
      std::optional<std::pair<Milliseconds, Milliseconds>>
          visible_range_from_url,
      absl::FunctionRef<void(size_t)> release_slice_buffer,
      absl::FunctionRef<void()> release_response_metadata = [] {},
      absl::Span<const absl::string_view> async_event_slices = {},
      absl::FunctionRef<void(size_t)> release_async_slice_buffer =
          [](size_t) {});
  std::vector<int> present_flow_categories_;
  absl::flat_hash_map<ProcessId, std::string> process_names_;
  absl::btree_map<std::pair<ProcessId, ThreadId>, std::string> thread_names_;
  absl::flat_hash_map<ProcessId, uint32_t> process_sort_indices_;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, uint32_t>
      thread_sort_indices_;
  absl::flat_hash_map<ProcessId, ThreadId> xla_modules_tids_;
  absl::flat_hash_map<ProcessId, ThreadId> xla_ops_tids_;
  HtvTrackHints htv_hints_;
  absl::btree_set<std::pair<ProcessId, ThreadId>> known_threads_;
  absl::btree_map<ProcessId, absl::btree_set<std::string>> known_async_tracks_;
  absl::flat_hash_set<ProcessId> known_async_processes_;
  absl::btree_map<ProcessId, absl::btree_set<std::string>> known_counters_;
  std::unique_ptr<IncrementalState> incremental_state_;
  bool was_compacted_ = false;
  bool last_load_was_refetch_ = false;
  bool expand_all_processes_by_default_ = false;
  bool fit_initial_viewport_to_trace_ = false;
  DefaultCollapsedTracks default_collapsed_tracks_;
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

struct FlowLevelRangeForTesting {
  int start_level = 0;
  int end_level = 0;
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

// Runs the packed two-pointer/galloping proto flow-line resolver directly with
// explicit thread and per-PID async track level ranges for unit testing.
void GenerateProtoFlowLinesForTesting(
    const TraceInformation<ProtoEventRef>& trace_info,
    const absl::btree_map<std::pair<ProcessId, ThreadId>,
                          FlowLevelRangeForTesting>& thread_levels,
    const absl::flat_hash_map<
        ProcessId, absl::flat_hash_map<std::string, FlowLevelRangeForTesting>>&
        async_track_levels,
    absl::Span<const int> top_5_flow_categories, FlameChartTimelineData& data,
    TimeBounds& bounds, const ColorPalette& palette);

// Reference scalar oracle (`GetEventFlameChartLevel`) for verifying bit-exact
// parity of the two-pointer/galloping proto flow-line resolver.
int GetProtoEventFlameChartLevelForTesting(
    const FlowEndpoint& e, FlowLevelRangeForTesting level_range,
    const absl::flat_hash_map<
        ProcessId, absl::flat_hash_map<std::string, FlowLevelRangeForTesting>>&
        async_track_levels,
    const FlameChartTimelineData& data);

// Exposes the streaming Zstd wire splitter with caller-specified byte and
// slice-count budgets for unit tests so cap enforcement can be tested without
// allocating 2 GiB or 1M+ slices. `chunk_size == 0` uses the default Zstd
// streaming buffer size; `max_slice_count == 0` uses the default slice cap.
bool SplitCompressedWireWithLimitForTesting(absl::string_view compressed_data,
                                            size_t max_decompressed_bytes,
                                            size_t chunk_size = 0,
                                            size_t max_slice_count = 0);
}  // namespace internal

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_DATA_PROVIDER_H_
