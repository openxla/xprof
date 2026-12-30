#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PACKED_XCHN_INGESTOR_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PACKED_XCHN_INGESTOR_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "google/protobuf/arena.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_event_unpack.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

// Bounds metadata recorded per XCHN frame during initial ingestion so later
// filtered zoom/pan refetches can skip non-overlapping frames.
struct XchnFrameSummary {
  uint64_t min_start_ps = std::numeric_limits<uint64_t>::max();
  uint64_t max_end_ps = 0;
  // True once bounds have been recorded from complete, closing or cancelling
  // split, async, or counter events in this frame. Open split previews
  // (`kDurationBegin`) are not recorded.
  bool has_non_split_bounds = false;
  bool always_process = false;
};

// Zero-DOM incremental ingestor for Zstd-compressed `XCHN` (or single-frame)
// `TraceDataResponse` streams. Streams wire slices directly into 12 B/ev
// `StagedPackedTrack` slabs with bounded step budgets, progressive snapshots,
// and a single lazily allocated reusable fallback `google::protobuf::Arena`.
class PackedXchnIngestor {
 public:
  struct FinishResult {
    bool full_trace_loaded = false;
    size_t cumulative_interned_strings_count = 0;
    std::vector<XchnFrameSummary> frame_summaries;
    // The last sample of each counter, as an event with that single sample, by
    // the process and the name of the counter. A counter holds its value until
    // its next sample, so this is its value in every time range after the
    // sample, whose frames need not have a sample of the counter. Empty unless
    // frame summaries are recorded.
    std::vector<CounterEvent> last_counter_samples;
    std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan;
    bool mpmd_pipeline_view = false;
  };

  using DetailsCallback =
      absl::FunctionRef<void(const xprof::TraceDataResponse&)>;
  using ClockCallback = absl::FunctionRef<absl::Time()>;

  // Steady time interval between mid-stream progressive snapshots for expanded
  // visible processes after the initial Frame 0 flush.
  static constexpr absl::Duration kProgressiveSnapshotInterval =
      absl::Milliseconds(250);

  PackedXchnIngestor() = default;
  ~PackedXchnIngestor() { Reset(); }

  PackedXchnIngestor(const PackedXchnIngestor&) = delete;
  PackedXchnIngestor& operator=(const PackedXchnIngestor&) = delete;

  // Starts a new packed XCHN ingestion session, releasing any prior state.
  void Begin(bool is_initial_load, bool recording_frame_summaries,
             std::optional<std::pair<Milliseconds, Milliseconds>>
                 visible_range_from_url,
             std::optional<std::pair<Milliseconds, Milliseconds>>
                 initial_full_timespan,
             bool initial_mpmd_pipeline_view);

  // Parses either an `"XCHN"`-prefixed sequence of length-delimited compressed
  // frames or a single raw compressed frame, incrementing
  // `next_enqueued_frame_index` for each enqueued frame.
  void AppendPayload(absl::string_view payload,
                     size_t& next_enqueued_frame_index);

  // Advances wire decoding and staging up to `max_events_per_step` or
  // `step_time_budget` (when `enforce_time_budget` is true). Publishes
  // progressive snapshots for expanded visible processes on a steady time
  // interval (and unconditionally after Frame 0). Returns true if more frames
  // or events remain queued.
  bool Step(size_t max_events_per_step, absl::Duration step_time_budget,
            bool enforce_time_budget, ClockCallback now_fn,
            DetailsCallback on_frame_details, DataProvider& data_provider,
            Timeline& timeline);

  // Drains all remaining frames without time budgets, seals all staged tracks,
  // commits them destructively into `data_provider` / `timeline`, updates
  // compaction/overview flags, and returns summary metadata for session cache
  // retention before releasing staging state. When `scope` is
  // `IncrementalLoadScope::kPartial` (e.g. downsampled or windowed loads),
  // `timeline.full_trace_loaded()` stays false so zoom/pan refetches remain
  // enabled.
  FinishResult Finish(
      ClockCallback now_fn, DetailsCallback on_frame_details,
      DataProvider& data_provider, Timeline& timeline,
      IncrementalLoadScope scope = IncrementalLoadScope::kFullTrace);

  // Releases all staged tracks, page pools, decompression buffers, and the
  // lazy fallback `google::protobuf::Arena`, marking the ingestor inactive.
  void Reset();

  // Releases the internal Zstd decompression window buffer without clearing
  // session state. Safe during active frames because extracted wire slices own
  // their buffers independently of `zstd_decompressor_`.
  void ReleaseZstdBuffer() { zstd_decompressor_.ReleaseBuffer(); }

  // Overrides per-frame decompressed byte and wire-slice count limits for
  // testing. Preserved across `Begin()` and `Reset()`.
  void SetDecodeLimitsForTest(size_t max_decompressed_frame_bytes,
                              size_t max_wire_slices) {
    max_decompressed_frame_bytes_ = max_decompressed_frame_bytes;
    max_wire_slices_ = max_wire_slices;
  }

  bool active() const { return active_; }
  size_t frames_flushed() const { return frames_flushed_; }
  size_t total_staged_events() const { return total_staged_events_; }
  size_t zstd_capacity() const { return zstd_decompressor_.capacity(); }
  bool has_fallback_arena_for_test() const {
    return fallback_arena_.has_value();
  }

 private:
  using PackedAsyncEventKey = std::tuple<ProcessId, uint32_t, uint64_t>;
  using ProcessSortKey =
      std::tuple<uint32_t, bool, absl::string_view, ProcessId>;

  struct OpenAsyncState {
    TrackEvent ev;
    size_t begin_frame_idx = 0;
  };

  // The latest sample of a counter in the frames that were ingested so far.
  struct LastCounterSample {
    size_t frame_idx = 0;
    uint64_t ts_ps = 0;
    double value = 0.0;
    // The stats and the unit of the event that has the sample.
    std::string event_stats;
    CounterUnit unit = CounterUnit::kNone;
  };

  enum class FrameActivationResult : uint8_t {
    kInvalid,
    kHeaderOnly,
    kReady,
  };

  enum class ProgressiveSnapshotResult : uint8_t {
    kPublished,
    kNothingDirty,
    kDeferred,
  };

  StringRemapContext MakeStringRemapContext() const;
  uint32_t RemapStringRef(uint32_t raw_ref) const;
  void EnsureFrameSummarySlot(size_t frame_idx);
  void RecordFrameBounds(size_t frame_idx, uint64_t start_ps, uint64_t end_ps);
  static void RecordSplitSpanBounds(uint64_t start_ps, uint64_t dur_ps,
                                    StreamedEventPhase phase,
                                    uint64_t& frame_min_start,
                                    uint64_t& frame_max_end,
                                    bool& frame_has_non_split);

  StagedPackedTrack* GetOrCreateCompleteTrack(ProcessId pid, ThreadId tid);
  StagedPackedTrack* GetOrCreateAsyncTrack(ProcessId pid, uint32_t name_id,
                                           ThreadId tid);
  void MergeFrameHeaderMetadata(const xprof::TraceDataResponse& header);
  void MergeFrameStrings(xprof::TraceDataResponse& frame_header);
  void FinalizeActiveFrameSummary();
  void ClearActiveFrame();

  FrameActivationResult TryActivateCompressedFrame(
      DetailsCallback on_frame_details);
  bool ActivateNextCompressedFrame(DetailsCallback on_frame_details,
                                   bool& header_only_frame_activated);
  size_t DrainCompleteSeriesFallback(absl::string_view series_wire);
  size_t StepCompleteWireChunk(size_t max_chunk_events);
  void StageAsyncEvent(
      ProcessId pid, ThreadId tid, TrackEvent ev,
      absl::flat_hash_set<PackedAsyncEventKey>& inserted_this_call,
      absl::flat_hash_set<uint32_t>& seen_name_ids, size_t& emitted);
  size_t ProcessAsyncSlice(absl::string_view async_wire);

  ProcessSortKey MakeProcessSortKey(ProcessId pid) const;
  void CollectExpandedVisiblePids(
      const DataProvider& data_provider, const Timeline& timeline,
      absl::flat_hash_set<ProcessId>& out_pids) const;
  ProgressiveSnapshotResult PublishProgressiveSnapshot(
      DataProvider& data_provider, Timeline& timeline);

  bool active_ = false;
  bool is_initial_load_ = true;
  bool recording_frame_summaries_ = false;
  bool in_finish_drain_ = false;
  bool mpmd_pipeline_view_ = false;
  std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url_;
  std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan_;

  std::deque<std::pair<size_t, std::string>> pending_compressed_frames_;
  std::vector<std::string> cumulative_interned_strings_;
  std::vector<XchnFrameSummary> building_frame_summaries_;
  size_t active_frame_index_ = 0;
  size_t track_events_unmarshaled_ = 0;
  size_t frames_flushed_ = 0;
  absl::Time last_progressive_flush_time_ = absl::InfinitePast();
  bool header_dirty_ = false;
  absl::flat_hash_set<ProcessId> dirty_pids_;
  absl::flat_hash_set<ProcessId> last_flushed_expanded_pids_;

  tensorflow::profiler::ZstdDecompressorContext zstd_decompressor_{
      /*initial_capacity=*/0};
  size_t max_decompressed_frame_bytes_ =
      IncrementalWireSplitter::kMaxTotalDecompressedBytes;
  size_t max_wire_slices_ = IncrementalWireSplitter::kMaxWireSlices;
  std::optional<google::protobuf::Arena> fallback_arena_;

  bool frame_active_ = false;
  std::vector<OwnedWireSliceBuffer> complete_slice_buffers_;
  std::vector<OwnedWireSliceBuffer> async_slice_buffers_;
  std::unique_ptr<xprof::TraceDataResponse> frame_header_;
  size_t next_complete_slice_idx_ = 0;
  size_t next_async_slice_idx_ = 0;
  size_t next_counter_idx_ = 0;
  bool has_active_wire_series_ = false;
  WireSeriesView active_wire_view_;
  std::optional<WireSeriesCursor> active_wire_cursor_;
  uint64_t active_series_ts_ps_ = 0;
  StagedPackedTrack* active_series_track_ = nullptr;
  uint64_t active_frame_min_start_ps_ = std::numeric_limits<uint64_t>::max();
  uint64_t active_frame_max_end_ps_ = 0;
  bool active_frame_has_non_split_ = false;
  bool active_frame_always_process_ = false;

  bool frame_strings_are_identity_ = true;
  std::vector<uint32_t> frame_name_remap_;
  absl::flat_hash_map<std::string, uint32_t> string_to_id_;

  xprof::TraceDataResponse accumulated_header_;
  absl::flat_hash_map<ProcessId, int> process_idx_by_pid_;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, int>
      thread_idx_by_pid_tid_;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                      std::unique_ptr<StagedPackedTrack>>
      complete_tracks_;
  absl::flat_hash_map<std::pair<ProcessId, uint32_t>,
                      std::unique_ptr<StagedPackedTrack>>
      async_tracks_;
  absl::flat_hash_set<ProcessId> async_pids_;
  std::vector<CounterEvent> counters_;
  RowPagePool row_page_pool_;
  uint64_t min_observed_start_ps_ = std::numeric_limits<uint64_t>::max();
  size_t total_staged_events_ = 0;
  absl::flat_hash_map<PackedAsyncEventKey, OpenAsyncState> open_async_events_;
  absl::flat_hash_map<std::pair<ProcessId, std::string>, LastCounterSample>
      last_counter_sample_;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PACKED_XCHN_INGESTOR_H_
