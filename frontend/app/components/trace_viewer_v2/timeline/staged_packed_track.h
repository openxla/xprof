#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_STAGED_PACKED_TRACK_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_STAGED_PACKED_TRACK_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

// Controls whether packed name IDs use 16-bit track-local indices or 32-bit
// global interned string indices.
enum class NameWidth : uint8_t {
  kNarrow16,
  kWide32,
};

// Distinguishes synchronous thread tracks from asynchronous tracks.
enum class TrackKind : uint8_t {
  kSync,
  kAsync,
};

// Indicates whether an event span is already sorted by (ts_ps asc, dur_ps
// desc).
enum class EventOrder : uint8_t {
  kUnsorted,
  kPreSorted,
};

// Phase tag for incrementally streamed complete events, including cross-chunk
// split spans emitted with begin/end duration flags.
enum class StreamedEventPhase : uint8_t {
  kComplete = 0,
  kDurationBegin = 1,
  kDurationEnd = 2,
  // Removes a previously streamed open span (same start and name) that will
  // never close.
  kDurationCancel = 3,
};

// Interns strings into a 0-based dense pool where index 0 is always "".
class TableInterner {
 public:
  TableInterner();
  TableInterner(const TableInterner&) = delete;
  TableInterner& operator=(const TableInterner&) = delete;
  TableInterner(TableInterner&&) noexcept = default;
  TableInterner& operator=(TableInterner&&) noexcept = default;

  // Initializes the pool from a pre-interned table before any Intern() calls.
  void SetInitialPool(std::vector<std::string> initial_pool);

  // Returns the 0-based interned index for `str` (0 for empty strings).
  uint32_t Intern(absl::string_view str);

  // Returns the pool, where element i is the string interned as index i.
  absl::Span<const std::string> pool() const { return pool_; }

  // Returns the pool and resets the interner to its initial {""} state.
  std::vector<std::string> TakePool();

 private:
  void RebuildMap();

  absl::flat_hash_map<absl::string_view, uint32_t> map_;
  std::vector<std::string> pool_;
  bool map_initialized_ = false;
};

// Lightweight endpoint representation for flow events on the direct protobuf
// ingestion path. `event_index` is a deterministic tie-breaker for endpoints
// sharing (flow_id, ts, pid, tid): sync tracks store global
// FlameChartTimelineData indices, while async tracks store 0-based per-track
// arrival ordinals.
struct FlowEndpoint {
  ProcessId pid = 0;
  ThreadId tid = 0;
  Microseconds ts = 0.0;
  uint32_t event_index = 0;
  tsl::profiler::ContextType category = tsl::profiler::ContextType::kGeneric;
};

inline ProcessId GetEndpointPid(const TraceEvent* event) { return event->pid; }
inline ThreadId GetEndpointTid(const TraceEvent* event) { return event->tid; }
inline Microseconds GetEndpointTs(const TraceEvent* event) { return event->ts; }
inline tsl::profiler::ContextType GetEndpointCategory(const TraceEvent* event) {
  return event->category;
}

inline ProcessId GetEndpointPid(const FlowEndpoint& endpoint) {
  return endpoint.pid;
}
inline ThreadId GetEndpointTid(const FlowEndpoint& endpoint) {
  return endpoint.tid;
}
inline Microseconds GetEndpointTs(const FlowEndpoint& endpoint) {
  return endpoint.ts;
}
inline tsl::profiler::ContextType GetEndpointCategory(
    const FlowEndpoint& endpoint) {
  return endpoint.category;
}

// Flat paged flow endpoint collector sorted once at finalize, avoiding
// per-flow btree_map nodes and inner vector heap allocations during track pack.
class FlatFlowEndpointMap {
 public:
  struct Record {
    uint64_t flow_id = 0;
    ProcessId pid = 0;
    ThreadId tid = 0;
    Microseconds ts = 0.0;
    uint32_t event_index = 0;
    uint32_t category_and_seq = 0;

    FlowEndpoint ToEndpoint() const {
      const int8_t category_i8 = static_cast<int8_t>(category_and_seq >> 24);
      return FlowEndpoint{
          .pid = pid,
          .tid = tid,
          .ts = ts,
          .event_index = event_index,
          .category = static_cast<tsl::profiler::ContextType>(category_i8),
      };
    }
  };

  struct GroupCounts {
    size_t segments = 0;
    size_t multi_endpoint_groups = 0;
  };

  // Non-owning view over the endpoints belonging to a single flow_id group
  // during a ForEachGroup callback.
  class GroupView {
   public:
    explicit GroupView(absl::Span<const Record> records) : records_(records) {}

    size_t size() const { return records_.size(); }
    bool empty() const { return records_.empty(); }
    FlowEndpoint operator[](size_t i) const { return records_[i].ToEndpoint(); }

   private:
    absl::Span<const Record> records_;
  };

  FlatFlowEndpointMap() = default;
  FlatFlowEndpointMap(const FlatFlowEndpointMap&) = delete;
  FlatFlowEndpointMap& operator=(const FlatFlowEndpointMap&) = delete;
  FlatFlowEndpointMap(FlatFlowEndpointMap&&) noexcept = default;
  FlatFlowEndpointMap& operator=(FlatFlowEndpointMap&&) noexcept = default;

  void Append(uint64_t flow_id, const FlowEndpoint& endpoint);
  void SortForFinalize();

  // Visits each flow_id group in sorted order (after SortForFinalize) or
  // adjacent run order (before SortForFinalize).
  void ForEachGroup(
      absl::FunctionRef<void(uint64_t, const GroupView&)> visitor) const;

  // Counts total flow segments (`size - 1`) and multi-endpoint groups
  // (`size >= 2`).
  GroupCounts CountMultiEndpointGroups() const;

  // Returns all endpoints matching `flow_id` (sorted if SortForFinalize was
  // called), or empty if absent.
  std::vector<FlowEndpoint> FindEndpoints(uint64_t flow_id) const;

  bool empty() const { return records_.empty(); }
  size_t size() const { return records_.size(); }
  const PagedPodArray<Record, 14>& records() const { return records_; }

  void clear() {
    records_.clear();
    // NOMUTANTS(SBR): Resets monotonic tie-breaker counter; relative order is
    // invariant to starting offset.
    next_seq_ = 0;
    // NOMUTANTS(SBR): Unobservable while empty; Append() also resets this flag.
    pages_sorted_ = false;
  }

  void release() {
    records_.release();
    // NOMUTANTS(SBR): Resets monotonic tie-breaker counter; relative order is
    // invariant to starting offset.
    next_seq_ = 0;
    // NOMUTANTS(SBR): Unobservable while empty; Append() also resets this flag.
    pages_sorted_ = false;
  }

 private:
  static bool RecordLess(const Record& a, const Record& b);

  PagedPodArray<Record, 14> records_;
  uint32_t next_seq_ = 0;
  bool pages_sorted_ = false;
};

// Accumulates minimum and maximum timestamps across packed events.
struct TimeBounds {
  Microseconds min = std::numeric_limits<Microseconds>::max();
  Microseconds max = std::numeric_limits<Microseconds>::min();
};

struct CachedThreadTrack {
  // Columnar event storage where `entries.entry_levels` stores track-relative
  // levels (0..max_relative_level) and `entries.entry_names` /
  // `entries.entry_name_indices` stay empty while names are interned via
  // `unique_names` + `entry_name_ids`. `entries.entry_hlo_op_indices` and
  // `entries.entry_hlo_module_indices` index into the cache-local
  // `op_interner` and `module_interner` below.
  FlameChartTimelineData entries;
  int max_relative_level = 0;
  TimeBounds bounds;
  ProcessId pid = 0;
  ThreadId tid = 0;
  std::vector<std::string> unique_names;
  absl::flat_hash_map<std::string, uint32_t> name_to_id;
  std::vector<uint32_t> entry_name_ids;
  TableInterner module_interner;
  TableInterner op_interner;
  // `entry_tids` remains empty when the track only has one tid, in which case
  // `tid` is used instead. `entry_tids` only materializes (matching the size
  // of events) when a different `tid` is encountered.
  std::vector<ThreadId> entry_tids;
  std::vector<Microseconds> prefix_max_end_times;

  static constexpr uint8_t kRawArgHasUid = 1 << 0;
  static constexpr uint8_t kRawArgHadHloOp = 1 << 1;
  static constexpr uint8_t kRawArgHadHloModule = 1 << 2;
  std::vector<uint8_t> raw_arg_flags;

  struct OpenSpan {
    size_t entry_idx = 0;
    uint32_t name_id = 0;
    Microseconds start_ts = 0.0;
    Microseconds current_end_ts = 0.0;
    // Child duration already attributed to this open span in earlier slices
    // that exceeded its available `entry_self_times` (e.g. while dur == 0.0).
    Microseconds unapplied_children_dur = 0.0;
    int relative_level = 0;
  };
  std::vector<OpenSpan> open_spans;
  // Open spans (zero-duration or non-zero) retired by a closing enclosing
  // span: they no longer reserve their row or block out-of-order prefix
  // repacking, but stay pinned during compaction (so burst coalescing cannot
  // overwrite them) and remain tracked until their own continuing, closing, or
  // cancelling piece (or stream end).
  std::vector<OpenSpan> retired_open_spans;
  // Index of the rightmost rect on each row (`entries`), kept to reserve rows
  // when closed spans extend into later streamed slices.
  std::vector<size_t> rightmost_entry_by_row;
  bool was_compacted = false;

  size_t size() const { return entries.total_events(); }
  bool empty() const { return entries.total_events() == 0; }
  ThreadId tid_at(size_t i) const {
    return entry_tids.empty() ? tid : entry_tids[i];
  }
};

// Host-configured thread-level tracks that start collapsed to a single line
// when they span more than `max_expanded_levels` levels.
struct DefaultCollapsedTracks {
  absl::flat_hash_set<std::string> names;
  int max_expanded_levels = 1;
};

// Hierarchical trace viewer layout hints, read from the `htv_hints` of the
// process and thread metadata of a trace.
struct HtvTrackHints {
  absl::flat_hash_map<ProcessId, xprof::HtvProcessHints> processes;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, xprof::HtvThreadHints>
      threads;

  // Copies the hints of the process (or sync thread) track `group` onto it.
  void ApplyTo(Group& group) const;
};

// Holds per-trace metadata, interners, and grouped event structures
// parameterized by the event representation.
template <typename EventT>
struct TraceInformation {
  using FlowItem = std::conditional_t<std::is_same_v<EventT, ProtoEventRef>,
                                      FlowEndpoint, const EventT*>;
  using FlowMap =
      std::conditional_t<std::is_same_v<EventT, ProtoEventRef>,
                         FlatFlowEndpointMap,
                         absl::btree_map<uint64_t, std::vector<FlowItem>>>;

  // The EventT objects pointed to must outlive this TraceInformation instance.
  absl::btree_map<ProcessId,
                  absl::btree_map<ThreadId, std::vector<const EventT*>>>
      events_by_pid_tid;
  absl::btree_map<
      ProcessId, absl::btree_map<std::string, std::vector<const CounterEvent*>>>
      counters_by_pid_name;
  absl::btree_map<std::pair<ProcessId, ThreadId>, std::string> thread_names;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, uint32_t>
      thread_sort_indices;
  absl::flat_hash_map<ProcessId, std::string> process_names;
  absl::flat_hash_map<ProcessId, uint32_t> process_sort_indices;
  absl::flat_hash_map<ProcessId, uint32_t> incoming_process_sort_indices;
  FlowMap flow_events_by_id;
  absl::flat_hash_map<ProcessId, ThreadId> xla_modules_tids;
  absl::flat_hash_map<ProcessId, ThreadId> xla_ops_tids;
  absl::flat_hash_set<ProcessId> async_processes_by_events;
  TableInterner name_interner;
  TableInterner module_interner;
  TableInterner op_interner;
  HtvTrackHints htv_hints;
  bool is_mpmd = false;
  bool consume_cached_tracks = false;
  bool expand_all_processes_by_default = false;
  const DefaultCollapsedTracks* absl_nullable default_collapsed_tracks =
      nullptr;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                      CachedThreadTrack>* absl_nullable cached_sync_tracks =
      nullptr;
  absl::flat_hash_map<std::pair<ProcessId, std::string>,
                      CachedThreadTrack>* absl_nullable cached_async_tracks =
      nullptr;
};

// Compact event representation used for per-track display-order unmarshalling
// and packing with exact 1 ps integer precision.
struct TrackEvent {
  uint64_t ts_ps = 0;
  uint64_t dur_ps = 0;
  uint64_t flow_id = 0;
  int64_t group_id = -1;
  uint32_t name_index = 0;
  uint32_t uid = 0;
  uint32_t hlo_op_ref = 0;
  uint32_t hlo_module_ref = 0;
  int8_t flow_category = -1;
};
static_assert(sizeof(TrackEvent) <= 56, "TrackEvent must be <= 56 bytes.");

// Sorts raw XLA Module intervals by (start asc, end desc) and flattens them
// into strictly disjoint half-open [start, end) segments so nested sub-modules
// never shadow outer parent modules after ending.
std::vector<ModuleInterval> BuildDisjointModuleSegments(
    std::vector<ModuleInterval> raw_intervals);

class RowPagePool;

// Paged buffer holding 12 B/ev Hybrid SoA slabs and sparse runs for a single
// flame-chart row.
struct RowBuffer {
  struct Page {
    static constexpr size_t kBytesPerEvent = 12;

    std::unique_ptr<uint8_t[]> slab;
    std::unique_ptr<uint32_t[]> wide_names;
    uint64_t origin_ps = 0;
    uint32_t capacity = 0;
    uint32_t count = 0;
  };

  struct RowFlow {
    uint32_t row_local_idx = 0;
    uint64_t flow_id = 0;
    uint64_t start_ps = 0;
    int8_t flow_category = -1;
  };

  std::vector<Page> pages;
  std::vector<PackedUint48Column::OverflowEntry> start_overflow;
  std::vector<EscapeCodedPsColumn::OverflowEntry> dur_overflow;
  size_t total_count = 0;
  uint32_t next_page_capacity = 64;
  uint64_t min_start_ps = std::numeric_limits<uint64_t>::max();
  uint64_t max_end_ps = 0;
  uint64_t max_dur_ps = 0;

  GroupIdRuns group_ids;
  IndexRuns hlo_ops;
  IndexRuns hlo_modules;
  SparseSelfTimes self_times;
  std::vector<std::pair<uint32_t, uint32_t>> uids;
  std::vector<RowFlow> flows;

  void PushEvent(uint64_t start_ps, uint64_t dur_ps, uint16_t local_name_u16,
                 uint32_t wide_name_u32, NameWidth name_width,
                 uint64_t current_origin_ps,
                 RowPagePool* absl_nullable pool = nullptr);
  void PromoteToWide(absl::Span<const uint32_t> local_names);
  void CompactTailPage(RowPagePool* absl_nullable pool = nullptr);
  void ReleasePages(RowPagePool* absl_nullable pool = nullptr);
};

// Reusable pool of geometric 12 B/ev RowBuffer::Page slabs capped at <= 4 MiB.
class RowPagePool {
 public:
  static constexpr size_t kMaxPooledBytes = 4u * 1024u * 1024u;
  static constexpr size_t kMax16384Slabs = 20u;
  static constexpr size_t kNumBins = 5u;

  RowPagePool() = default;
  ~RowPagePool() = default;
  RowPagePool(const RowPagePool&) = delete;
  RowPagePool& operator=(const RowPagePool&) = delete;

  std::unique_ptr<uint8_t[]> Acquire(uint32_t capacity);
  void Release(std::unique_ptr<uint8_t[]> slab, uint32_t capacity);
  size_t PooledBytes() const { return pooled_bytes_; }

  uint64_t NextTrackEpoch();
  uint64_t current_epoch() const { return track_epoch_; }
  void EnsureNameEpochCapacity(size_t count);
  std::vector<uint64_t>& seen_epoch() { return seen_epoch_; }
  std::vector<uint16_t>& global_to_local() { return global_to_local_; }
  size_t NameEpochCapacity() const { return seen_epoch_.capacity(); }

  void Clear();

 private:
  std::array<std::vector<std::unique_ptr<uint8_t[]>>, kNumBins> pools_;
  std::vector<uint64_t> seen_epoch_;
  std::vector<uint16_t> global_to_local_;
  uint64_t track_epoch_ = 0;
  size_t pooled_bytes_ = 0;
};

// Non-owning target references and HLO mapping context for committing a packed
// track into FlameChartTimelineData. All referenced objects must outlive the
// commit call.
struct TrackCommitContext {
  absl::string_view thread_name;
  absl::Span<const ModuleInterval> module_intervals;
  absl::Span<const ModuleInterval> op_intervals;
  uint32_t default_module_index = 0;
  int start_level = 0;
  int* absl_nonnull max_level;
  FlameChartTimelineData* absl_nonnull data;
  TimeBounds* absl_nonnull bounds;
  TraceInformation<ProtoEventRef>* absl_nonnull trace_info;
  std::vector<uint32_t>* absl_nonnull name_ref_to_op_index;
  std::vector<uint32_t>* absl_nonnull name_ref_to_module_index;
  absl::btree_map<int, int>* absl_nullable flow_category_counts = nullptr;
  Group* absl_nullable group = nullptr;
  RowPagePool* absl_nullable page_pool = nullptr;
};

// Pre-packs a single complete track into geometric 12 B/ev RowBuffer::Page
// slabs during streaming ingestion without mutating Timeline or DataProvider
// until commit time.
class StagedPackedTrack {
 public:
  StagedPackedTrack() = default;
  StagedPackedTrack(ProcessId pid, ThreadId tid,
                    TrackKind track_kind = TrackKind::kSync,
                    uint32_t name_ref = 0)
      : pid_(pid), tid_(tid), name_ref_(name_ref), track_kind_(track_kind) {}
  StagedPackedTrack(const StagedPackedTrack&) = delete;
  StagedPackedTrack& operator=(const StagedPackedTrack&) = delete;
  StagedPackedTrack(StagedPackedTrack&&) noexcept = default;
  StagedPackedTrack& operator=(StagedPackedTrack&&) noexcept = default;

  ProcessId pid() const { return pid_; }
  ThreadId tid() const { return tid_; }
  uint32_t name_ref() const { return name_ref_; }
  TrackKind track_kind() const { return track_kind_; }
  bool is_async_track() const { return track_kind_ == TrackKind::kAsync; }
  size_t total_events() const {
    return total_events_ + tie_buffer_.size() + unordered_events_.size();
  }
  uint64_t min_start_ps() const { return min_start_ps_; }
  uint64_t max_end_ps() const { return max_end_ps_; }
  bool use_wide() const { return use_wide_; }
  // Number of streamed spans removed after being staged: cancelled open spans
  // and, once sealed, spans still open at Seal().
  size_t removed_spans() const { return removed_spans_; }
  // Number of out-of-order events waiting for Seal() to merge them.
  size_t spilled_events_for_testing() const { return unordered_events_.size(); }

  // Appends one event from an ordered (ts_ps asc, dur_ps desc) stream, holding
  // back equal-ts_ps ties across segment boundaries until a strictly larger
  // ts_ps or Seal() arrives. Out-of-order events spill into `unordered_events_`
  // and are merged on Seal(). Must not be called after Seal() without an
  // intervening Release().
  void PushOrderedEvent(const TrackEvent& event, uint64_t current_origin_ps,
                        RowPagePool* absl_nullable page_pool = nullptr);

  // Appends one event from an incremental chunk stream with support for
  // cross-chunk split-span duration extensions (kDurationBegin / kDurationEnd)
  // and out-of-order fallback buffering. Split-span chunks are expected in
  // chronological kDurationBegin -> kDurationEnd order (with same-frame
  // duplicate phased pairs already deduplicated upstream). A kDurationCancel
  // removes the matching open span instead of closing it: the span is hidden
  // right away and taken out of the rows on Seal(). A cancel matching no open
  // span is ignored. Must not be called after Seal() without an intervening
  // Release().
  void PushStreamedEvent(const TrackEvent& event, StreamedEventPhase phase,
                         uint64_t current_origin_ps,
                         RowPagePool* absl_nullable page_pool = nullptr);

  // Packs an arbitrary batch of events (sorting if needed) into staged rows.
  // Must not be called after Seal() without an intervening Release().
  void PackEvents(absl::Span<TrackEvent> events, EventOrder order,
                  uint64_t current_origin_ps,
                  RowPagePool* absl_nullable page_pool = nullptr);

  // Flushes trailing equal-ts_ps ties, drops any still-open split spans,
  // repacks the rows without the removed spans (returning their self time to
  // their parents and moving enclosed events up), merges any out-of-order
  // fallback events, emits remaining parent self-times, releases transient
  // indexing state, and compacts partial tail pages.
  void Seal(uint64_t current_origin_ps,
            RowPagePool* absl_nullable page_pool = nullptr);

  // Discards all staged RowBuffer slabs and sparse runs.
  void Release(RowPagePool* absl_nullable page_pool = nullptr);

  // Non-destructively copies staged rows, buffered tie events, in-flight parent
  // self-times, and any out-of-order fallback events, leaving out removed
  // spans, into `context.data` for early progressive flushes without mutating,
  // splicing, or freeing staged pages, tie buffers, or open spans.
  void SnapshotIntoTimelineData(
      const TrackCommitContext& context,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string);

  // Splices all staged rows in level-major order into `context.data` (freeing
  // each 12 B/ev page slab immediately as it is spliced) and records HLO track
  // rules, flow endpoints, and group level metadata. Sync tracks populate
  // `data.flow_ids_by_event_index` and store global entry indices in
  // `FlowEndpoint::event_index`; async tracks intentionally omit
  // `data.flow_ids_by_event_index` and store per-track arrival ordinals in
  // `FlowEndpoint::event_index` for flow tie-breaking.
  void SpliceIntoTimelineData(
      const TrackCommitContext& context,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string);

  friend std::vector<ModuleInterval> ExtractModuleIntervalsFromStagedTrack(
      const StagedPackedTrack& staged_track,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
      TableInterner& interner);

  // Test hook forwarding to `ExtractRowsToTrackEvents` so tests can inspect
  // emitted per-row run boundaries directly.
  void ExtractRowsToTrackEventsForTest(
      std::vector<TrackEvent>& out,
      std::vector<size_t>* absl_nullable row_ends = nullptr) const {
    ExtractRowsToTrackEvents(out, row_ends);
  }

 private:
  enum class CommitMode : uint8_t {
    kSnapshot,
    kSplice,
  };

  struct ChildBounds {
    bool has_child = false;
    uint64_t max_start_ps = 0;
    uint64_t max_end_ps = 0;

    void Record(uint64_t start_ps, uint64_t end_ps) {
      if (has_child) {
        max_start_ps = std::max(max_start_ps, start_ps);
        max_end_ps = std::max(max_end_ps, end_ps);
      } else {
        max_start_ps = start_ps;
        max_end_ps = end_ps;
        has_child = true;
      }
    }

    void Merge(const ChildBounds& other) {
      if (other.has_child) Record(other.max_start_ps, other.max_end_ps);
    }

    bool EscapesClose(uint64_t end_ps) const {
      return has_child && (max_end_ps > end_ps || max_start_ps >= end_ps);
    }
  };

  struct ActiveParent {
    uint64_t end_ps = 0;
    uint64_t total_ps = 0;
    uint64_t child_dur_sum_ps = 0;
    ChildBounds child_bounds;
    uint16_t rel_row = 0;
    uint32_t row_local_idx = 0;

    uint64_t SelfTimePs() const {
      // NOMUTANTS(ROR): When total_ps == child_dur_sum_ps, both branches
      // evaluate to 0ULL.
      const bool has_self_time = total_ps > child_dur_sum_ps;
      return has_self_time ? (total_ps - child_dur_sum_ps) : 0ULL;
    }
  };

  enum class OpenSpanPinState : uint8_t {
    kPinned,
    kUnpinned,
    kRetired,
  };

  struct OpenSpan {
    uint16_t rel_row = 0;
    OpenSpanPinState pin_state = OpenSpanPinState::kPinned;
    uint32_t page_idx = 0;
    uint32_t slot_idx = 0;
    uint32_t row_local_idx = 0;
    uint32_t name_id = 0;
    uint64_t start_ps = 0;
    uint64_t current_end_ps = 0;
    ChildBounds child_bounds;
  };

  // A removed span still held in `rows_` until Seal() repacks them.
  struct RemovedSlot {
    uint16_t rel_row = 0;
    uint32_t row_local_idx = 0;
  };

  // Half-open `[begin, end)` range into a sorted `RemovedSlot` vector for a
  // single staged row.
  struct RemovedSlotRange {
    size_t begin = 0;
    size_t end = 0;
  };

  // Minimum start and maximum end timestamp (in picoseconds) emitted for a row.
  struct RowTimeRange {
    uint64_t min_start_ps = std::numeric_limits<uint64_t>::max();
    uint64_t max_end_ps = 0;
  };

  // A split span held in `unordered_events_` (which only grows until Seal()),
  // at `index`.
  struct SpilledSpanKey {
    uint64_t start_ps = 0;
    uint32_t name_id = 0;
    size_t index = 0;
  };

  void RecordAsyncFlow(const TrackEvent& event);
  bool IsOutOfOrder(const TrackEvent& event) const;
  void SpillUnordered(const TrackEvent& event);
  void PackAndRecordOrdered(const TrackEvent& event, uint64_t current_origin_ps,
                            RowPagePool* absl_nullable page_pool);
  bool TryExtendOrCloseOpenSpan(const TrackEvent& event,
                                StreamedEventPhase phase);
  bool TryExtendOrCloseSpilledSpan(const TrackEvent& event,
                                   StreamedEventPhase phase);
  // Unpins deeper open spans above `parent_idx` on `parent_stack_` when an
  // enclosing ancestor closes, retiring 0-duration children from
  // `parent_stack_` while keeping them tracked in `open_spans_`.
  void UnpinOrRetireDeeperOpenSpans(size_t parent_idx);
  // Removes the cancelled split span matching `event`, if any.
  void CancelSpan(const TrackEvent& event);
  // Hides `open_spans_[open_span_idx]` and queues its slot for removal on
  // Seal(), unpinning it so later events no longer nest under it.
  void RemoveOpenSpan(size_t open_span_idx);
  ActiveParent* absl_nullable FindActiveParent(uint16_t rel_row,
                                               uint32_t row_local_idx,
                                               size_t& idx_out);
  void ResetPackedRows(RowPagePool* absl_nullable page_pool);
  uint16_t ResolveLocalNameId(uint32_t name_id,
                              RowPagePool* absl_nullable page_pool);
  void FlushTieBuffer(uint64_t current_origin_ps,
                      RowPagePool* absl_nullable page_pool);
  void UpdateRowEndTime(uint16_t rel_row, uint64_t end_ps);
  // Returns `removed_slots_` sorted by `(rel_row, row_local_idx)`.
  std::vector<RemovedSlot> SortedRemovedSlots() const;
  // Buckets `sorted_removed` (sorted by `(rel_row, row_local_idx)`) into
  // per-row half-open ranges for `[0, row_count)`.
  static std::vector<RemovedSlotRange> ComputeRowRemovedRanges(
      absl::Span<const RemovedSlot> sorted_removed, int row_count);
  // Appends the events in `rows_`, row by row, skipping removed spans. If
  // `row_ends` is non-null, appends the end offset in `out` of each row.
  void ExtractRowsToTrackEvents(
      std::vector<TrackEvent>& out,
      std::vector<size_t>* absl_nullable row_ends = nullptr) const;
  // Collects kept events from `rows_`, `unordered_events_` (skipping removed
  // spilled spans), and optionally `tie_buffer_` in stable chronological order.
  std::vector<TrackEvent> CollectSortedTrackEvents(
      bool include_tie_buffer) const;
  void PackSingleSortedEvent(const TrackEvent& event,
                             uint64_t current_origin_ps,
                             RowPagePool* absl_nullable page_pool);
  void SwitchToWide();
  // Repacks a temporary copy of this track (including tie-buffered and spilled
  // events) and splices it into `context.data` for non-destructive snapshots.
  void SnapshotRepackedIntoTimelineData(
      const TrackCommitContext& context,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) const;
  // Streams kept slots of `rows_[row_idx]` (skipping `removed_in_row`, sorted
  // by `row_local_idx`) directly into `context.data` at `level` without sorting
  // or repacking.
  RowTimeRange EmitFilteredRowIntoTimelineData(
      int row_idx, size_t level, absl::Span<const RemovedSlot> removed_in_row,
      const TrackCommitContext& context,
      absl::FunctionRef<uint32_t(uint32_t)> remap_op,
      absl::FunctionRef<uint32_t(uint32_t)> remap_module) const;
  void CommitIntoTimelineData(
      CommitMode mode, const TrackCommitContext& context,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string);

  ProcessId pid_ = 0;
  ThreadId tid_ = 0;
  uint32_t name_ref_ = 0;
  uint32_t async_ordinal_ = 0;
  size_t total_events_ = 0;
  size_t dropped_level_cap_events_ = 0;
  uint64_t min_start_ps_ = std::numeric_limits<uint64_t>::max();
  uint64_t max_end_ps_ = 0;
  uint64_t last_ordered_ts_ps_ = 0;
  uint64_t last_ordered_dur_ps_ = 0;
  bool has_last_ordered_ts_ = false;
  bool tie_needs_sort_ = false;
  TrackKind track_kind_ = TrackKind::kSync;
  bool use_wide_ = false;
  bool sealed_ = false;
  const RowPagePool* absl_nullable active_pool_ = nullptr;
  uint64_t active_pool_epoch_ = 0;
  uint32_t last_name_id_ = 0;
  uint16_t last_local_id_ = 0;
  bool has_last_name_ = false;
  std::vector<uint32_t> local_names_;
  absl::flat_hash_map<uint32_t, uint16_t> global_to_local_;
  std::vector<RowBuffer::RowFlow> async_flows_;
  absl::InlinedVector<TrackEvent, 2> tie_buffer_;
  absl::InlinedVector<OpenSpan, 4> open_spans_;
  std::vector<TrackEvent> unordered_events_;
  // Split spans whose begin piece spilled into `unordered_events_` and has not
  // closed yet.
  std::vector<SpilledSpanKey> open_spilled_spans_;
  // Removed spans waiting for Seal() to take them out of `rows_` and
  // `unordered_events_`. Kept apart so that `total_events()` never shrinks
  // while streaming.
  std::vector<RemovedSlot> removed_slots_;
  std::vector<SpilledSpanKey> removed_spilled_spans_;
  size_t removed_spans_ = 0;
  absl::InlinedVector<uint64_t, 16> row_end_times_ps_;
  std::vector<uint64_t> row_tree_;
  size_t row_tree_base_ = 0;
  absl::InlinedVector<ActiveParent, 16> parent_stack_;
  absl::InlinedVector<RowBuffer, 8> rows_;
};

// Extracts disjoint ModuleInterval segments from a sealed or unsealed
// StagedPackedTrack ("XLA Modules" or "XLA Ops") by flattening packed rows
// together with any buffered tie or out-of-order events into
// BuildDisjointModuleSegments, without mutating or releasing staged pages.
std::vector<ModuleInterval> ExtractModuleIntervalsFromStagedTrack(
    const StagedPackedTrack& staged_track,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TableInterner& interner);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_STAGED_PACKED_TRACK_H_
