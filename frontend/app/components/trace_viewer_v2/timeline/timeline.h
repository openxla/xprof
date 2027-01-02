#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/animation.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/counter_colors.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/expanded_state_key.h"  // IWYU pragma: export
#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"  // IWYU pragma: export
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_hlo_dependencies.h"
#include "frontend/app/components/trace_viewer_v2/timeline/track_order.h"
#include "frontend/app/components/trace_viewer_v2/timeline/view_history.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

namespace internal {
struct EventColorLookup;
}  // namespace internal

namespace FlowCategoryFilter {
static constexpr int kAll = -1;
static constexpr int kNone = -2;
}  // namespace FlowCategoryFilter

enum class MouseMode {
  // Select events in an area (legacy mode 1)
  kSelect = 1,
  // Pan the view (legacy mode 2)
  kPan = 2,
  // Zoom the view (legacy mode 3)
  kZoom = 3,
  // Create or move markers (legacy mode 4)
  kTiming = 4
};

// Clamps non-positive and non-finite (e.g. NaN marker) durations to 0.0 so
// end-time comparisons and span bounds remain finite and well-ordered.
inline Microseconds ClampNonNegativeDuration(Microseconds duration) {
  return std::isfinite(duration) && duration > 0.0 ? duration : 0.0;
}

// Represents a rectangle on the screen.
struct EventRect {
  Pixel left = 0.0f;
  Pixel top = 0.0f;
  Pixel right = 0.0f;
  Pixel bottom = 0.0f;
  bool right_clipped = false;
};

struct DeleteButtonLayout {
  ImVec2 button_pos;
  ImRect hover_rect;
  bool text_fits = false;
};

struct CounterData {
  std::vector<Microseconds> timestamps;
  std::vector<double> values;
  double min_value = std::numeric_limits<double>::max();
  double max_value = std::numeric_limits<double>::lowest();
  std::string event_stats;
  CounterUnit unit = CounterUnit::kNone;
};

// Represents a grouping of timeline tracks, such as processes, threads, or
// counters.
struct Group {
  enum class Type { kFlame, kCounter };
  Type type = Type::kFlame;
  std::string name;
  std::string subtitle;
  // The start level of the groups of complete events.
  // For flame groups, we increment the group level by real events' levels.
  // For counter groups, we increment the group level by 1.
  int start_level = 0;
  int nesting_level = 0;
  bool expanded = false;
  // Parent index in groups vector, or -1 for top-level processes.
  int parent_index = -1;
  // List of child process/thread indices in the groups vector.
  // Typically 2-10 children per process group.
  std::vector<int> child_indices = {};

  // Stable index in the original sequential order.
  int original_index = -1;

  // Number of timeline event levels occupied by this track.
  int level_count = 0;
  // Indicates if this group has nested child tracks.
  bool has_children = false;
  // Indicates if this group has no events or samples.
  bool is_empty = false;
  // Indicates if this group is a named async track (distinct from sync/TEC
  // thread tracks that may share the same display name).
  bool is_async = false;

  // Cached layout offset (screen Y coordinate in pixels).
  mutable Pixel offset = 0.0f;
  // Cached full height (in pixels) of the track based on level count.
  mutable Pixel height = 0.0f;
  // Indicates if the track is visible (not hidden by a collapsed parent).
  mutable bool visible = true;

  ProcessId pid = 0;
  ThreadId tid = 0;

  std::vector<uint32_t> local_name_ids;
  size_t name_offset = 0;
  bool wide_name_ids = false;

  // Hierarchical trace viewer hints from the trace metadata. `role` is the
  // workload role of a process track, or the role of a synthetic role section
  // header (at `kHeaderNestingLevel`).
  std::string role;
  // True for a process the backend asks to pin, or a thread drawn with a
  // "Pinned" badge.
  bool htv_pinned = false;
  // True for a thread whose events were not loaded yet. Clicking its row asks
  // the host to load them.
  bool events_deferred = false;
};

// Maximum cumulative flame-chart level count supported by `uint16_t`
// `entry_levels` (level indices in `[0, kMaxTimelineLevels)`).
inline constexpr int kMaxTimelineLevels = std::numeric_limits<uint16_t>::max();

// Returns true if `name` starts with optional ASCII whitespace followed by the
// word "TEC" (case-insensitive), matching SparseCore TEC track names such as
// "TEC 0" while excluding the synthetic `"TEC Tracks"` container group.
bool IsTecTrack(absl::string_view name);

// Returns the scoped parent group name in the form
// "<process_name>/<parent_name>", or just "<parent_name>" if process_name is
// empty.
inline std::string MakeScopedParentName(absl::string_view process_name,
                                        absl::string_view parent_name) {
  if (process_name.empty()) {
    return std::string(parent_name);
  }
  return absl::StrCat(process_name, "/", parent_name);
}

// Returns the `GroupKey` for a thread-level track under `process_name`.
inline GroupKey MakeThreadGroupKey(absl::string_view process_name,
                                   absl::string_view track_name) {
  return GroupKey{kThreadNestingLevel, std::string(track_name),
                  std::string(process_name)};
}

// Returns the `GroupKey` for a TEC sub-track nested under `"TEC Tracks"` in
// `process_name`.
inline GroupKey MakeTecSubTrackKey(absl::string_view process_name,
                                   absl::string_view track_name) {
  return GroupKey{kSubTrackNestingLevel, std::string(track_name),
                  MakeScopedParentName(process_name, kTecTracksGroupName)};
}

// Returns the scoped GroupKey for groups[group_index], scoping child tracks
// (e.g. sub-tracks at kSubTrackNestingLevel) by their enclosing process name to
// distinguish them across processes. If parent_index is unset or invalid and
// fallback_process_name is non-empty, fallback_process_name is used.
GroupKey GetScopedGroupKey(absl::Span<const Group> groups, size_t group_index,
                           absl::string_view fallback_process_name = "");

// Returns restored expanded states for flame groups keyed by
// `ExpandedStateKey`, excluding non-flame (e.g. counter) tracks and empty
// collapsed leaf tracks so later data window transitions that introduce events
// can naturally expand them.
ExpandedStateMap GetRestoredExpandedStates(absl::Span<const Group> groups);

// Looks up saved expansion state for `key` in `expanded_states`, checking:
// 1. Exact `key`,
// 2. Optional `alternate_sync_key` (with `is_async = false`, e.g., bridging
//    single/multi TEC layouts for sync TEC tracks),
// 3. Parentless fallback `{nesting_level, name, ""}` for tracks above
//    `kSubTrackNestingLevel` when `key.group.parent_name` is non-empty.
std::optional<bool> FindExpandedState(
    const ExpandedStateMap& expanded_states, const ExpandedStateKey& key,
    const std::optional<GroupKey>& alternate_sync_key = std::nullopt);

// Caps the viewport height budget used for default process expansion so very
// tall screens do not auto-expand dozens of processes and inflate active-track
// fetches.
inline constexpr Pixel kMaxDefaultExpandViewportHeight = 1200.0f;

// Expands additional processes beyond the first on initial load while each
// process's expanded height fits within `viewport_height` (capped at
// `kMaxDefaultExpandViewportHeight`), stopping before the first process whose
// expanded height would exceed the budget.
//
// Processes already present in `expanded_states` keep their state and still
// contribute their actual height toward the budget. A process that is already
// expanded (such as the first process by default) stays expanded even if it
// exceeds `viewport_height`. A non-positive or NaN `viewport_height` leaves
// `groups` unchanged. Runs in a single pass that stops at the first process
// that does not fit, so it only visits the leading processes that fill the
// viewport.
void ExpandDefaultProcessesToFillViewport(
    absl::Span<Group> groups, const ExpandedStateMap& expanded_states,
    Pixel viewport_height);

// Tracks cross-slice high-water marks of maximum observed level counts for
// named leaf non-process flame tracks, isolating named async tracks from
// sync/TEC tracks, disambiguating sync tracks by `(pid, tid)`, and bridging
// single-TEC (`kThreadNestingLevel`) and multi-TEC (`kSubTrackNestingLevel`
// under `"TEC Tracks"`) layouts.
//
// Process headers, parent container groups, and counter tracks are excluded.
class ObservedTrackLevels {
 public:
  bool empty() const {
    return sync_levels_.empty() && async_levels_.empty() &&
           last_single_tec_by_process_.empty();
  }
  void Clear() {
    sync_levels_.clear();
    async_levels_.clear();
    last_single_tec_by_process_.clear();
  }

  // Returns the highest observed level count for a sync thread track
  // disambiguated by `(pid, tid)`, bridging single-TEC and multi-TEC keys when
  // `thread_name` matches `IsTecTrack()`. Returns 0 if unobserved.
  int GetForThreadTrack(absl::string_view process_name,
                        absl::string_view thread_name, ProcessId pid = 0,
                        ThreadId tid = 0) const;

  // Returns the highest observed level count for a named async track (never
  // bridged with sync/TEC tracks). Returns 0 if unobserved.
  int GetForAsyncTrack(absl::string_view process_name,
                       absl::string_view track_name) const;

  // If `process_name` is transitioning from a previously observed standalone
  // single sync TEC track to a multi-TEC layout containing one of `tec_tids`,
  // returns whether that prior single TEC track was expanded (preferring any
  // explicit override in `expanded_states` over the recorded fallback state).
  // Returns `std::nullopt` if no standalone single-TEC transition applies.
  std::optional<bool> FindSingleTecTransitionExpanded(
      absl::string_view process_name, ProcessId pid,
      absl::Span<const ThreadId> tec_tids,
      const ExpandedStateMap& expanded_states,
      absl::FunctionRef<std::string(ThreadId)> resolve_thread_name) const;

  // Syncs `last_single_tec_by_process_` from live `groups` (capturing in-place
  // UI expand/collapse toggles before a reload or idle slice replaces them).
  void SyncSingleTecExpandedStates(absl::Span<const Group> groups);

  // Returns the highest observed level count for `groups[group_index]`,
  // bridging alternate single/multi TEC layouts for sync leaf flame tracks.
  // Returns 0 if unobserved or out of bounds.
  int GetForGroup(absl::Span<const Group> groups, size_t group_index) const;

  // Records `level_count` as a new high-water mark for `groups[group_index]`.
  // Sync TEC tracks (single or multi) normalize onto the same canonical thread
  // key, updating `last_single_tec_by_process_` when at `kThreadNestingLevel`
  // and clearing it when nested under `"TEC Tracks"`.
  void RecordGroupLevels(absl::Span<const Group> groups, size_t group_index,
                         int level_count);

 private:
  struct SingleTecState {
    std::string thread_name;
    // Process/thread IDs for exact matching across reloads. When both `pid`
    // and `tid` are 0 (for example in synthetic fixtures with unset IDs),
    // callers fall back to matching by `thread_name`.
    ProcessId pid = 0;
    ThreadId tid = 0;
    bool expanded = false;
  };
  struct SyncObservedKey {
    GroupKey group_key;
    ProcessId pid = 0;
    ThreadId tid = 0;

    bool operator==(const SyncObservedKey& other) const {
      return group_key == other.group_key && pid == other.pid &&
             tid == other.tid;
    }

    bool operator!=(const SyncObservedKey& other) const {
      return !(*this == other);
    }

    template <typename H>
    friend H AbslHashValue(H h, const SyncObservedKey& k) {
      return H::combine(std::move(h), k.group_key, k.pid, k.tid);
    }
  };

  void UpdateSingleTecState(const Group& group,
                            absl::string_view canonical_parent_name,
                            bool is_tec_subtrack);

  absl::flat_hash_map<SyncObservedKey, int> sync_levels_;
  absl::flat_hash_map<GroupKey, int> async_levels_;
  absl::flat_hash_map<std::string, SingleTecState> last_single_tec_by_process_;
};

struct FlowLine {
  Microseconds source_ts = 0.0;

  Microseconds target_ts = 0.0;

  int source_level = 0;

  int target_level = 0;

  uint32_t color = traceviewer::kBlackColor;
  tsl::profiler::ContextType category = tsl::profiler::ContextType::kGeneric;
};

// Zero-allocation read-only view over the event indices belonging to a single
// timeline level, unifying contiguous level-major `[start_idx, end_idx)` ranges
// and legacy `level_event_indices` spans behind one interface.
// On legacy `level_event_indices` layouts, this view holds a non-owning span
// into the owning `FlameChartTimelineData` and must not outlive it or any
// reallocation of `level_event_indices`.
class LevelEventsView {
 public:
  LevelEventsView() = default;
  LevelEventsView(size_t start_idx, size_t end_idx)
      : start_idx_(start_idx),
        size_(end_idx > start_idx ? (end_idx - start_idx) : 0),
        contiguous_(true) {}
  explicit LevelEventsView(absl::Span<const int> indices)
      : indices_(indices), size_(indices.size()), contiguous_(false) {}

  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  bool is_contiguous() const { return contiguous_; }
  size_t start_index() const { return start_idx_; }
  absl::Span<const int> raw_span() const { return indices_; }

  int operator[](size_t pos) const {
    return contiguous_ ? static_cast<int>(start_idx_ + pos) : indices_[pos];
  }

  LevelEventsView Subrange(
      size_t offset, size_t count = std::numeric_limits<size_t>::max()) const {
    if (offset >= size_) {
      return LevelEventsView();
    }
    const size_t clamped = std::min(count, size_ - offset);
    if (contiguous_) {
      return LevelEventsView(start_idx_ + offset,
                             start_idx_ + offset + clamped);
    }
    return LevelEventsView(indices_.subspan(offset, clamped));
  }

  // Returns the first offset `i` in `[0, size()]` where `pred((*this)[i])` is
  // false, assuming `pred` partitions `[0, size())` into true followed by
  // false.
  template <typename Pred>
  size_t PartitionPoint(Pred&& pred) const {
    size_t first = 0;
    size_t count = size_;
    while (count > 0) {
      const size_t step = count >> 1;
      const size_t mid = first + step;
      if (pred((*this)[mid])) {
        first = mid + 1;
        count -= step + 1;
      } else {
        count = step;
      }
    }
    return first;
  }

 private:
  absl::Span<const int> indices_;
  size_t start_idx_ = 0;
  size_t size_ = 0;
  bool contiguous_ = true;
};

// Holds all the data required to render a flame chart and counter lines,
// including event timing, grouping information, and mappings between levels
// and events.
struct FlameChartTimelineData {
  struct FlowLineRange {
    uint32_t begin = 0;
    uint32_t end = 0;
    friend bool operator==(const FlowLineRange& a, const FlowLineRange& b) {
      return a.begin == b.begin && a.end == b.end;
    }
    friend bool operator!=(const FlowLineRange& a, const FlowLineRange& b) {
      return !(a == b);
    }
  };

  // Compact per-track rule for read-time HLO op and HLO module derivation on
  // the protobuf ingestion path, avoiding dense or per-event RLE HLO storage.
  struct HloTrackRule {
    size_t begin_entry = 0;
    size_t end_entry = 0;
    uint32_t default_module_index = 0;
    uint32_t module_intervals_index = std::numeric_limits<uint32_t>::max();
    uint32_t op_intervals_index = std::numeric_limits<uint32_t>::max();
    bool is_xla_ops = false;
    bool use_module_intervals = false;
    bool use_op_intervals = false;
  };

  // Per-level picosecond bounds and event count populated at pack time.
  struct LevelStats {
    uint64_t min_start_ps = std::numeric_limits<uint64_t>::max();
    uint64_t max_end_ps = 0;
    uint64_t max_dur_ps = 0;
    uint32_t count = 0;
    bool non_overlapping = false;
  };
  static_assert(sizeof(LevelStats) == 32);

  // Global cumulative flame chart row index across all process, counter,
  // thread, and async tracks. Capped at 65,534; events at level < 0 or
  // level >= std::numeric_limits<uint16_t>::max() (65,535) are dropped.
  std::vector<uint16_t> entry_levels;
  std::vector<Microseconds> entry_total_times;
  std::vector<Microseconds> entry_self_times;
  std::vector<Microseconds> entry_start_times;
  std::vector<uint32_t> entry_name_indices;
  SparseUidColumn non_zero_uids_by_event_index;
  std::vector<uint32_t> entry_hlo_module_indices;
  std::vector<uint32_t> entry_hlo_op_indices;
  std::vector<std::string> entry_names;
  std::vector<EventId> entry_event_ids;
  std::vector<Group> groups;
  std::vector<int> level_event_indices;
  std::vector<size_t> level_offsets;
  std::vector<FlowLine> flow_lines;
  // Map from event_id to list of flow ids that connect to this event.
  absl::flat_hash_map<EventId, std::vector<std::string>> flow_ids_by_event_id;
  // Map from event index to flow id that connects to this event.
  absl::flat_hash_map<int, uint64_t> flow_ids_by_event_index;
  // Map from flow_id to list of flow lines that belong to this flow.
  absl::flat_hash_map<std::string, std::vector<FlowLine>> flow_lines_by_flow_id;
  // Contiguous [begin, end) slices into `flow_lines` keyed by numeric flow_id
  // on the protobuf ingestion path, avoiding duplicate FlowLine copies and
  // heap-allocated string keys.
  absl::flat_hash_map<uint64_t, FlowLineRange> flow_line_ranges_by_flow_id;
  // A map from group index to counter data.
  // We use group index instead of PID as the key because a process (PID) can
  // have multiple counter tracks associated with it. The group index uniquely
  // identifies each track within the `groups` vector.
  std::map<int, CounterData> counter_data_by_group_index;
  std::vector<std::string> interned_string_pool;
  std::vector<std::string> hlo_module_table;
  std::vector<std::string> hlo_op_table;
  GroupIdRuns sparse_entry_group_ids;
  IndexRuns sparse_entry_hlo_module_indices;
  IndexRuns sparse_entry_hlo_op_indices;
  // Entries carrying a backend serial (including 0), kept separate from
  // `non_zero_uids_by_event_index` so 0-based serials remain fetchable without
  // breaking sparsity or synthetic burst suppression.
  IndexRuns serial_present_runs;
  std::vector<std::vector<ModuleInterval>> hlo_module_intervals;
  std::vector<std::vector<ModuleInterval>> hlo_op_intervals;
  std::vector<HloTrackRule> hlo_track_rules;
  SparseSelfTimes sparse_self_times;
  absl::flat_hash_map<size_t, absl::flat_hash_map<std::string, std::string>>
      sparse_entry_args;
  uint32_t dropped_level_cap_events = 0;
  uint64_t time_origin_ps = 0;
  PackedUint48Column packed_start_ps_;
  EscapeCodedPsColumn packed_total_ps_;
  PagedPodArray<uint16_t> compact_name_u16_;
  PagedPodArray<uint32_t> compact_name_u32_;
  std::vector<int32_t> level_to_group_index;
  std::vector<LevelStats> level_stats;
  bool all_levels_start_sorted = true;

  // Reserves capacity for legacy dense columns only (use ReservePacked() for
  // packed level-major columns).
  void Reserve(size_t n) {
    entry_levels.reserve(n);
    entry_total_times.reserve(n);
    entry_self_times.reserve(n);
    entry_start_times.reserve(n);
    entry_name_indices.reserve(n);
    entry_hlo_module_indices.reserve(n);
    entry_hlo_op_indices.reserve(n);
    entry_event_ids.reserve(n);
  }

  void ReservePacked(size_t n) {
    packed_start_ps_.Reserve(n);
    packed_total_ps_.Reserve(n);
    compact_name_u16_.reserve(n);
  }

  size_t total_events() const {
    if (!packed_start_ps_.empty()) {
      return packed_start_ps_.size();
    }
    if (!entry_start_times.empty()) {
      return entry_start_times.size();
    }
    if (!entry_levels.empty()) {
      return entry_levels.size();
    }
    return 0;
  }

  // Returns the number of events that have both start and total timing values
  // across the active packed or legacy columns.
  size_t TimedEventCount() const {
    if (!packed_start_ps_.empty()) {
      return std::min(packed_start_ps_.size(), packed_total_ps_.size());
    }
    return std::min(entry_start_times.size(), entry_total_times.size());
  }

  bool HasContiguousLevelOrder() const {
    return level_event_indices.empty() && !level_offsets.empty() &&
           level_offsets.back() == total_events();
  }

  // Returns true if any packed columnar storage array is populated.
  bool HasPackedColumns() const {
    return !packed_start_ps_.empty() || !packed_total_ps_.empty() ||
           !compact_name_u16_.empty() || !compact_name_u32_.empty();
  }

  uint16_t EntryLevel(size_t index) const {
    if (index < entry_levels.size()) {
      return entry_levels[index];
    }
    if (!level_event_indices.empty() || level_offsets.empty() ||
        index >= level_offsets.back()) {
      return 0;
    }
    const std::vector<size_t>::const_iterator it =
        std::upper_bound(level_offsets.begin(), level_offsets.end(), index);
    if (it == level_offsets.begin()) {
      return 0;
    }
    return static_cast<uint16_t>(std::distance(level_offsets.begin(), it) - 1);
  }

  // Returns the level index of entry `index`, or -1 when level metadata is
  // unavailable or `index` is out of range.
  int GetEntryLevelSafe(size_t index) const {
    if (index < entry_levels.size()) {
      return entry_levels[index];
    }
    if (HasContiguousLevelOrder() && index < level_offsets.back()) {
      return EntryLevel(index);
    }
    return -1;
  }

  uint64_t EntryStartPs(size_t index) const {
    if (index < packed_start_ps_.size()) {
      return time_origin_ps + packed_start_ps_.Get(index);
    }
    if (index < entry_start_times.size()) {
      const double t = entry_start_times[index];
      return t >= 0.0 ? static_cast<uint64_t>(std::llround(t * 1e6)) : 0;
    }
    return 0;
  }

  Microseconds EntryStartUs(size_t index) const {
    if (index < packed_start_ps_.size()) {
      return static_cast<double>(EntryStartPs(index)) / 1e6;
    }
    if (index < entry_start_times.size()) {
      return entry_start_times[index];
    }
    return 0.0;
  }

  uint64_t EntryTotalPs(size_t index) const {
    if (index < packed_total_ps_.size()) {
      return packed_total_ps_.Get(index);
    }
    if (index < entry_total_times.size()) {
      const double d = entry_total_times[index];
      return d >= 0.0 ? static_cast<uint64_t>(std::llround(d * 1e6)) : 0;
    }
    return 0;
  }

  Microseconds EntryTotalUs(size_t index) const {
    if (index < packed_total_ps_.size()) {
      return static_cast<double>(packed_total_ps_.Get(index)) / 1e6;
    }
    if (index < entry_total_times.size()) {
      return entry_total_times[index];
    }
    return 0.0;
  }

  uint32_t EntryNameId(const Group& group, size_t index) const {
    if (index < entry_name_indices.size()) {
      return entry_name_indices[index];
    }
    const size_t group_start_event =
        (group.start_level >= 0 &&
         static_cast<size_t>(group.start_level) < level_offsets.size())
            ? level_offsets[static_cast<size_t>(group.start_level)]
            : 0;
    if (index < group_start_event) {
      return 0;
    }
    if (group.start_level >= 0 && group.level_count > 0) {
      const size_t end_level = static_cast<size_t>(group.start_level) +
                               static_cast<size_t>(group.level_count);
      if (end_level < level_offsets.size() &&
          index >= level_offsets[end_level]) {
        return 0;
      }
    }
    const size_t rel_idx = index - group_start_event;
    if (group.wide_name_ids) {
      const size_t pos = group.name_offset + rel_idx;
      if (pos < compact_name_u32_.size()) {
        return compact_name_u32_[pos];
      }
    } else {
      const size_t pos = group.name_offset + rel_idx;
      if (pos < compact_name_u16_.size()) {
        const uint16_t local_id = compact_name_u16_[pos];
        if (group.local_name_ids.empty()) {
          return local_id;
        }
        if (local_id < group.local_name_ids.size()) {
          return group.local_name_ids[local_id];
        }
        return 0;
      }
    }
    return 0;
  }

  uint32_t EntryNameId(size_t index) const {
    if (index < entry_name_indices.size()) {
      return entry_name_indices[index];
    }
    const bool has_valid_level =
        index < entry_levels.size() ||
        (level_event_indices.empty() && !level_offsets.empty() &&
         index < level_offsets.back());
    if (has_valid_level) {
      const Group* const grp = FindGroupForLevel(EntryLevel(index));
      if (grp != nullptr) {
        return EntryNameId(*grp, index);
      }
    }
    if (groups.empty() && index < compact_name_u32_.size()) {
      return compact_name_u32_[index];
    }
    return 0;
  }

  // Returns the name of entry `index` within `group`, avoiding an O(log L)
  // level binary search on packed traces when the enclosing group is known.
  absl::string_view GetEntryName(const Group& group, size_t index) const {
    if (!interned_string_pool.empty()) {
      const uint32_t name_id = EntryNameId(group, index);
      if (name_id < interned_string_pool.size()) {
        return interned_string_pool[name_id];
      }
    }
    if (index < entry_names.size()) {
      return entry_names[index];
    }
    return "";
  }

  // Returns the name of entry `index`, reading `interned_string_pool` when
  // populated and falling back to `entry_names`.
  absl::string_view GetEntryName(size_t index) const {
    if (!interned_string_pool.empty()) {
      const uint32_t name_id = EntryNameId(index);
      if (name_id < interned_string_pool.size()) {
        return interned_string_pool[name_id];
      }
    }
    if (index < entry_names.size()) {
      return entry_names[index];
    }
    return "";
  }

  size_t LevelEventCount(int level) const {
    if (level < 0 || level >= total_levels()) {
      return 0;
    }
    const size_t start = level_offsets[level];
    const size_t end = level_offsets[level + 1];
    return end >= start ? (end - start) : 0;
  }

  std::pair<size_t, size_t> LevelEventRange(int level) const {
    if (level < 0 || level >= total_levels() ||
        level + 1 >= static_cast<int>(level_offsets.size())) {
      return {0, 0};
    }
    const size_t start = level_offsets[level];
    const size_t end = level_offsets[level + 1];
    return {start, std::max(start, end)};
  }

  void ShrinkToFit();

  void ReleaseCompactColumns() {
    packed_start_ps_.release();
    packed_total_ps_.release();
    compact_name_u16_.release();
    compact_name_u32_.release();
    std::vector<int32_t>().swap(level_to_group_index);
    for (Group& grp : groups) {
      std::vector<uint32_t>().swap(grp.local_name_ids);
    }
  }

  // Releases all entry-level, sparse, flow, counter, and string-table memory
  // while preserving `groups` so track hierarchy remains intact.
  void ReleaseEntryMemory();

  // Returns an approximate upper bound on heap bytes retained across all entry
  // columns, sparse tables, flows, counters, and string pools. Runs in O(N)
  // time because it walks heap strings, sparse arg maps, flows, and counters.
  size_t ApproximateAllocatedBytes() const;

  // Returns the self-time of entry `index`, falling back to `sparse_self_times`
  // or `EntryTotalUs(index)` when `entry_self_times` is not populated.
  Microseconds GetEntrySelfTime(size_t index) const {
    if (index < entry_self_times.size()) {
      return entry_self_times[index];
    }
    if (const std::optional<Microseconds> sparse_self =
            sparse_self_times.Find(index);
        sparse_self.has_value()) {
      return *sparse_self;
    }
    return EntryTotalUs(index);
  }

  // Invokes `fn` on every per-entry dense column vector. Shared column registry
  // for entry release, compaction, and invariant validation.
  template <typename Fn>
  void ForEachEntryColumn(Fn&& fn) {
    ForEachEntryColumnImpl(*this, std::forward<Fn>(fn));
  }

  template <typename Fn>
  void ForEachEntryColumn(Fn&& fn) const {
    ForEachEntryColumnImpl(*this, std::forward<Fn>(fn));
  }

  // Invokes `fn` on every event-index-keyed sparse map.
  // Run tables (`sparse_entry_group_ids`, `sparse_entry_hlo_*_indices`,
  // `sparse_self_times`) are handled explicitly during release.
  template <typename Fn>
  void ForEachSparseEntryMap(Fn&& fn) {
    ForEachSparseEntryMapImpl(*this, std::forward<Fn>(fn));
  }

  template <typename Fn>
  void ForEachSparseEntryMap(Fn&& fn) const {
    ForEachSparseEntryMapImpl(*this, std::forward<Fn>(fn));
  }

  // Finds the per-track HLO derivation rule covering `index`, or nullptr.
  const HloTrackRule* FindHloTrackRule(size_t index) const;

  // Returns the `hlo_op_table` index of entry `index` when backed by
  // `hlo_op_table` (dense, sparse RLE, or `hlo_op_intervals`), or 0 if none or
  // if derived from `interned_string_pool` on an `"XLA Ops"` track.
  uint32_t GetEntryHloOpTableIndex(size_t index) const;

  // Returns the non-zero HLO op index for entry `index`, or 0 if none.
  // Note: the returned ID belongs to `hlo_op_table` when
  // `GetEntryHloOpTableIndex` is non-zero, or to `interned_string_pool` when
  // derived on an `"XLA Ops"` track (both tables reserve index 0 for the empty
  // string). Callers that only need to test presence should prefer
  // `HasEntryHloOp(index)`.
  uint32_t GetEntryHloOpIndex(size_t index) const;

  // Returns true if entry `index` has a non-empty HLO op name.
  bool HasEntryHloOp(size_t index) const;

  // Returns the HLO module table index of entry `index` (0 if default/none).
  uint32_t GetEntryHloModuleIndex(size_t index) const;

  // Returns the HLO op name of entry `index` (empty if none).
  absl::string_view GetEntryHloOp(size_t index) const;

  // Returns the HLO module name of entry `index` (`kHloModuleDefault` when
  // module index is 0 and HLO module table is populated).
  absl::string_view GetEntryHloModule(size_t index) const;

  int total_levels() const {
    return level_offsets.empty() ? 0
                                 : static_cast<int>(level_offsets.size() - 1);
  }

  // Rebuilds the flat `level_to_group_index` table in O(G + L) time.
  void RebuildLevelToGroupIndex();

  // Returns a pointer to the group containing the given level, or nullptr if
  // the level falls outside all group intervals.
  const Group* FindGroupForLevel(int level) const {
    if (level < 0 || groups.empty()) return nullptr;
    if (static_cast<size_t>(level) < level_to_group_index.size()) {
      const int32_t idx = level_to_group_index[level];
      if (idx >= 0 && static_cast<size_t>(idx) < groups.size()) {
        return &groups[idx];
      }
      return nullptr;
    }
    // Fallback for empty index or level exceeding precomputed table.
    const std::vector<Group>::const_iterator it = std::upper_bound(
        groups.begin(), groups.end(), level,
        [](int lvl, const Group& g) { return lvl < g.start_level; });
    if (it == groups.begin()) return nullptr;
    const Group& grp = *std::prev(it);
    if (grp.level_count > 0 && level >= grp.start_level + grp.level_count) {
      return nullptr;
    }
    return &grp;
  }

  absl::Span<const int> level_events(int level) const {
    if (level < 0 || level >= total_levels()) {
      return {};
    }
    const size_t start = level_offsets[level];
    const size_t end = level_offsets[level + 1];
    if (end < start || end > level_event_indices.size()) {
      return {};
    }
    return absl::Span<const int>(level_event_indices.data() + start,
                                 end - start);
  }

  LevelEventsView LevelEvents(int level) const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    if (HasContiguousLevelOrder()) {
      const auto [start, end] = LevelEventRange(level);
      return LevelEventsView(start, end);
    }
    return LevelEventsView(level_events(level));
  }

  enum class EndBound { kInclusive, kExclusive };

  // Returns the index of the slice on `level` that covers `ts` (`start <= ts <=
  // start + duration` for `EndBound::kInclusive`, or `start <= ts < start +
  // duration` for `EndBound::kExclusive`), or -1 if `ts` falls in a gap or
  // `level` is out of range. Abutting slices (where `slice[i].end ==
  // slice[i+1].start`) are permitted; an exact boundary timestamp resolves to
  // the slice starting at that timestamp.
  // Precondition: slices on the given `level` must be sorted by start time
  // and non-overlapping (except for abutting endpoints).
  int FindEventIndexAt(int level, Microseconds ts,
                       EndBound end_bound = EndBound::kInclusive) const;

  // Returns the module run containing the start of an op on this process,
  // or -1 if neither module track has a matching event.
  int FindContainingModule(const Group& group, Microseconds time) const;

  bool HasSerial(size_t index) const {
    return serial_present_runs.Find(index).has_value();
  }

  bool HasEntryArgs(size_t index) const {
    if (sparse_entry_args.contains(index)) {
      return true;
    }
    return index < entry_name_indices.size() || index < entry_names.size() ||
           index < packed_start_ps_.size();
  }

  // Visits every effective `(key, value)` display argument for entry `index`
  // without heap-allocating a map, applying `sparse_entry_args`-over-columnar
  // precedence and stopping early when `fn` returns false.
  void ForEachEntryArg(
      size_t index,
      absl::FunctionRef<bool(absl::string_view key, absl::string_view value)>
          fn) const;

  // Reconstructs the display argument map for entry `index` on demand.
  absl::flat_hash_map<std::string, std::string> GetEntryArgs(
      size_t index) const;

 private:
  template <typename Self, typename Fn>
  static void ForEachEntryColumnImpl(Self& self, Fn&& fn) {
    fn(self.entry_levels);
    fn(self.entry_total_times);
    fn(self.entry_self_times);
    fn(self.entry_start_times);
    fn(self.entry_name_indices);
    fn(self.entry_hlo_module_indices);
    fn(self.entry_hlo_op_indices);
    fn(self.entry_names);
    fn(self.entry_event_ids);
  }

  template <typename Self, typename Fn>
  static void ForEachSparseEntryMapImpl(Self& self, Fn&& fn) {
    fn(self.flow_ids_by_event_index);
    fn(self.sparse_entry_args);
  }
};

// What Timeline::SetTemporaryHighlight() highlights.
struct TemporaryHighlightTarget {
  enum class Kind {
    // The time range that starts at `start_us` and lasts `duration_us`, or the
    // timestamp `start_us` if the duration is zero.
    kTimeRange,
    // The event with this name, start and duration, see EventIdentity.
    kEvent,
    // The sample at `start_us` of the counter track `name`.
    kCounter,
  };
  Kind kind = Kind::kTimeRange;
  Microseconds start_us = 0.0;
  Microseconds duration_us = 0.0;
  // The name of the event or of the counter track.
  std::string name;
  // The process of the event or of the counter track, if known.
  std::optional<ProcessId> pid;
  // The name of the track of the event, if known.
  std::string track_name;
};

// Renders an interactive timeline visualization for trace events, handling
// zooming, panning, and rendering of events grouped into lanes.
class Timeline {
 public:
  // Applies cumulative [min_value, max_value] bounds and metadata to counter
  // tracks in `data`. Exposed for testing.
  void StabilizeCounterTracksForTest(FlameChartTimelineData& data) {
    StabilizeCounterTracks(data);
  }

  void CalculateAndEmitMetrics_for_test() { CalculateAndEmitMetrics(); }
  std::optional<TimeRange> selection_metrics_time_range_for_test() const {
    return GetSelectionMetricsTimeRange();
  }
  EntryBitset& selected_event_indices_for_test() {
    return selected_event_indices_;
  }
  std::vector<std::pair<int, int>>& selected_counter_points_for_test() {
    return selected_counter_points_;
  }
  void SetPlaybackState(bool is_playing, double current_progress_us,
                        double play_speed) {
    if (!timeline_player_enabled_) return;
    is_playing_ = is_playing;
    if (current_progress_us >= 0) {
      current_play_time_ = visible_range().start() + current_progress_us;
    }
    play_speed_ = play_speed;
    if (redraw_callback_) redraw_callback_();
  }

  struct SearchResult {
    EventId event_id;
    int level;
    Microseconds start_time;
    Microseconds duration;
    ProcessId pid;
    ThreadId tid;
    std::string name;
    int loaded_index = -1;
  };

  // Controls whether `MarkCurrentDataAsFullOverview()` attempts
  // budget-triggered MIP overview compaction when upstream did not pre-compact
  // the overview.
  enum class OverviewBudgetCompaction {
    // Only compact when `is_compacted_` is already set by upstream.
    kPreCompactedOnly,
    // Also attempt budget-triggered compaction even when upstream did not
    // pre-compact the overview (when incremental fetching is enabled).
    kCompactIfOverBudget,
  };

  // A callback function to handle events from the timeline. The first argument
  // is the event type string. The second argument, EventData, is the payload
  // dispatched as the `detail` of a `CustomEvent` on the `window` object.
  // The callback is expected to be lightweight and non-blocking, as it will be
  // called on the main thread.
  using EventCallback =
      absl::AnyInvocable<void(absl::string_view, const EventData&) const>;
  using RedrawCallback = absl::AnyInvocable<void()>;
  using TrackOrderChangedCallback = absl::AnyInvocable<void(absl::string_view)>;
  // Invoked with the new expansion states of the tracks that the user expanded
  // or collapsed.
  using ExpandedStatesChangedCallback =
      absl::AnyInvocable<void(const ExpandedStateMap&)>;

  Timeline(ColorPalette& palette) : palette_(palette) {}
  // This is necessary because MockTimeline in the tests inherits from Timeline.
  virtual ~Timeline() = default;

  // Returns the width reserved on the right side of a label row for
  // `button_count` icon buttons (pin, hide, and drag handle).
  static Pixel CalculateTrackManagementButtonWidth(int button_count);

  // For testing only
  float get_copy_notification_timer_for_test() const {
    return copy_notification_timer_;
  }
  const std::string& get_copied_track_name_for_test() const {
    return copied_track_name_;
  }
  ImU32 get_group_accent_color_for_test(int group_index) const {
    return GetGroupAccentColor(group_index);
  }
  const CounterTrackColors* get_counter_track_colors_for_test(
      int group_index) {
    RebuildCounterTrackColorsIfNeeded();
    return GetCounterTrackColors(group_index);
  }
  const std::vector<bool>& get_group_striped_for_test() const {
    return group_striped_;
  }
  float get_bounds_notification_timer_for_test() const {
    return bounds_notification_timer_;
  }
  const std::string& get_bounds_notification_message_for_test() const {
    return bounds_notification_message_;
  }
  bool get_should_restore_scroll_for_test() const {
    return should_restore_scroll_;
  }
  // Sets the pending navigation event ID for testing.
  void set_pending_navigation_event_id_for_test(std::optional<EventId> id) {
    pending_navigation_event_id_ = id;
  }
  // Gets the pending navigation event ID for testing.
  std::optional<EventId> get_pending_navigation_event_id_for_test() const {
    return pending_navigation_event_id_;
  }
  const EntryBitset& get_matching_event_indices_for_test() const {
    return matching_event_indices_;
  }
  void set_selection_start_pos_for_test(std::optional<ImVec2> pos) {
    selection_start_pos_ = pos;
  }
  std::optional<ImVec2> selection_start_pos_for_test() const {
    return selection_start_pos_;
  }
  std::optional<ImVec2> selection_end_pos_for_test() const {
    return selection_end_pos_;
  }
  void set_current_timeline_width_for_test(Pixel width) {
    current_timeline_width_ = width;
  }
  void emit_viewport_changed_for_test(const TimeRange& range) {
    EmitViewportChanged(range);
  }
  void zoom_for_test(float zoom_factor, Microseconds pivot) {
    Zoom(zoom_factor, pivot);
  }
  // Applies a deterministic vertical scroll offset (in pixels) for tests,
  // reusing the production scroll-restore path so the offset takes effect
  // on the next Draw().
  void set_scroll_offset_for_test(Pixel scroll_y) {
    last_scroll_y_ = scroll_y;
    should_restore_scroll_ = true;
  }
  void set_group_offsets_for_test(const std::vector<Pixel>& offsets) {
    group_offsets_ = offsets;
  }
  void set_group_heights_for_test(const std::vector<Pixel>& heights) {
    group_heights_ = heights;
  }
  void set_label_width_for_test(Pixel width) {
    label_width_ = width;
  }
  bool get_is_resizing_label_column_for_test() const {
    return is_resizing_label_column_;
  }
  void set_track_management_enabled_for_test(bool enabled) {
    track_management_enabled_ = enabled;
  }
  size_t flattened_group_count_for_test() const {
    return flattened_groups_.size();
  }


  // The provided callback is stored and invoked during the lifetime of this
  // `Timeline` instance. Any captured references must outlive the `Timeline`
  // instance.
  void set_event_callback(EventCallback callback) {
    event_callback_ = std::move(callback);
  }
  void set_redraw_callback(RedrawCallback callback) {
    redraw_callback_ = std::move(callback);
  }
  void RequestRedraw() {
    if (redraw_callback_) {
      redraw_callback_();
    }
  }

  // Maximum event count budget for full-fidelity (resolution 0) residence in
  // the 4 GiB wasm32 address space while reserving 1 GiB of post-load headroom.
  static constexpr size_t kMaxFullFidelityEvents = 85'000'000;

  static constexpr bool CanUseFullFidelityForEventCount(uint64_t total_events) {
    return total_events <= kMaxFullFidelityEvents;
  }

  // Sets the search query to highlight events matching the query.
  // The search is case-insensitive.
  void SetSearchQuery(absl::string_view query);

  // Sets the search results from the given parsed trace events.
  void SetSearchResults(const ParsedTraceEvents& search_results);

  int get_search_results_count() const { return search_results_.size(); }
  const std::vector<SearchResult>& get_search_results_for_test() const {
    return search_results_;
  }
  int get_current_search_result_index() const {
    return current_search_result_index_;
  }

  // Sets the visible time range. If animate is true, the transition to the
  // new range will be animated, otherwise it will snap to the new time range.
  // Animation is useful for smoothing out transitions caused by user actions
  // like zooming to a selection.
  void SetVisibleRange(const TimeRange& range, bool animate = false);
  // Cancels any pending deferred counter reveal, constrains `range`, snaps the
  // visible range without animation, and emits `kViewportChanged`. Used for
  // direct user-driven viewport updates such as minimap gestures. Does nothing
  // until trace data is loaded.
  void SetUserVisibleRange(TimeRange range);
  // Animates to `range` (clamped to the loaded data range, without extra
  // padding) and emits `kViewportChanged` so the host URL/state stays in sync.
  void ShowTimeRange(TimeRange range);
  // Animates the visible range back to the full loaded data range and cancels
  // any pending deferred counter reveal when data is loaded.
  void ResetView();
  // Cancels any pending deferred counter reveal and focuses `range` as a
  // user-initiated navigation (such as locating an annotation).
  void FocusUserTimeRange(const TimeRange& range);
  const TimeRange& visible_range() const { return *visible_range_; }
  const TimeRange& visible_range_target() const {
    return visible_range_.target();
  }

  // Shows the view that the user visited before the current one, like the
  // Back button of a browser. A view is a visible time range on which the
  // user stayed for a moment; the ranges that a pan or a zoom only passes
  // through are not views. Returns false if there is no earlier view.
  bool GoToPreviousView();
  // Shows the view that the user visited after the current one, that is,
  // the view that `GoToPreviousView()` left. Returns false if there is no
  // later view.
  bool GoToNextView();
  // Whether `GoToPreviousView()` and `GoToNextView()` would show another view.
  bool CanGoToPreviousView() const;
  bool CanGoToNextView() const;
  // Replaces the clock that measures how long the user stays on a view.
  void set_clock_for_test(absl::AnyInvocable<absl::Time()> clock) {
    clock_ = std::move(clock);
  }

  // Appends a range directly without recording undo history or emitting change
  // events; intended for tests.
  void AddSelectedTimeRange(const TimeRange& range) {
    selected_time_ranges_.push_back(range);
  }
  // Smoothly frames `range` in the viewport (with padding for spans, or
  // centering the current zoom level for point timestamps such as bookmarks).
  void FocusTimeRange(const TimeRange& range);
  // Enables or disables native canvas undo/redo keyboard handling and recording
  // on this Timeline (disabled when a host owns unified undo/redo).
  void set_canvas_undo_redo_enabled(bool enabled) {
    canvas_undo_redo_enabled_ = enabled;
    if (!enabled) {
      time_range_undo_stack_.clear();
      time_range_redo_stack_.clear();
    }
  }
  bool canvas_undo_redo_enabled() const { return canvas_undo_redo_enabled_; }
  // Cancels an in-progress selected time range edge resize (restoring its
  // original bounds and ending the active drag). Returns true if a resize
  // changed the range and was reverted.
  bool CancelActiveTimeRangeResize();
  // Replaces `selected_time_ranges_` without recording an undo step or emitting
  // a change event (used by host-coordinated unified undo/redo).
  void SetSelectedTimeRangesSilent(std::vector<TimeRange> ranges);
  // Optional user note/label attached to a selected time range on the canvas.
  struct LabeledTimeRange {
    TimeRange range;
    std::string label;
  };
  // Replaces all canvas labels for selected time ranges and requests a redraw.
  void SetSelectedTimeRangeLabels(std::vector<LabeledTimeRange> labels);
  // Returns the raw, unnormalized label for the first selected time range
  // matching `range` within `kOverlayMatchTolerance` (or empty when unmatched).
  // Invalidated when `Timeline` is destroyed or `selected_time_range_labels_`
  // is mutated (e.g. `SetSelectedTimeRangeLabels`, removing/clearing ranges,
  // undo/redo, or `ResetForNewDataset`).
  absl::string_view GetSelectedTimeRangeLabel(
      const TimeRange& range) const ABSL_ATTRIBUTE_LIFETIME_BOUND;
  // Silently restores a saved selected time range without emitting a change
  // event, clearing existing undo/redo history when a range is added. Returns
  // false if an equivalent range already exists.
  bool RestoreSelectedTimeRange(const TimeRange& range);
  // Silently removes all selected time ranges matching `range` within
  // floating-point tolerance without emitting a change event, clearing existing
  // undo/redo history when any range is removed.
  bool RemoveSelectedTimeRangeByBounds(const TimeRange& range);
  // Undoes the last user edit to `selected_time_ranges_` (adding, closing, or
  // clearing ranges). Returns false if there is no edit to undo.
  bool UndoSelectedTimeRangeEdit();
  // Reapplies the last undone edit to `selected_time_ranges_`. Returns false if
  // there is no edit to redo.
  bool RedoSelectedTimeRangeEdit();
  const std::vector<TimeRange>& selected_time_ranges() const {
    return selected_time_ranges_;
  }

  const std::optional<TimeRange>& current_selected_time_range() const {
    return current_selected_time_range_;
  }

  void set_fetched_data_time_range(const TimeRange& range) {
    fetched_data_time_range_ = range;
    // If the last fetch request range is empty, it means we haven't made any
    // incremental loading yet. In this case, we initialize it to the fetched
    // data range to prevent immediate redundant fetches upon the first update.
    if (last_fetch_request_range_.duration() == 0) {
      last_fetch_request_range_ = range;
      // This is the range of the loaded events, not that of a fetch request.
      last_fetch_request_range_is_from_request_ = false;
    }
  }
  const TimeRange& fetched_data_time_range() const {
    return fetched_data_time_range_;
  }

  const TimeRange& last_fetch_request_range() const {
    return last_fetch_request_range_;
  }

  // Calculates and initializes the last_fetch_request_range_ using the same
  // logic as MaybeRequestData (scaling, min-bounds, and ConstrainTimeRange).
  void InitializeLastFetchRequestRange(const TimeRange& visible_range);

  void set_last_fetch_request_range(const TimeRange& range) {
    TimeRange clamped = range;
    ConstrainTimeRange(clamped);
    RecordFetchRequestRange(clamped);
    ClearRefetchTrackingState();
  }

  // Records that the loaded data is that of a request for the time range
  // `request` of the trace, e.g. the one that the URL of the trace asks for.
  // `request` can be unbounded on either side. Its part outside the trace is
  // ignored, as no data is loaded there, and nothing is recorded if it is all
  // outside the trace.
  //
  // Defers fetching extra data just to fill the viewport buffer until the
  // visible range changes. Missing tracks and higher resolution can still
  // trigger an immediate fetch. For a compacted load, the full-resolution
  // window (normally 3x the visible range) must fit within 85% of the trace.
  void SetLoadedRequestRange(const TimeRange& request);
  // Convenience overload converting `[start_ms, end_ms]` to microseconds.
  void SetLoadedRequestRangeMillis(double start_ms, double end_ms);

  void set_data_time_range(const TimeRange& range) {
    if (data_time_range_ != range) {
      data_time_range_ = range;
      minimap_schedule_dirty_ = true;
      SyncMinimapState();
    }
  }
  const TimeRange& data_time_range() const { return data_time_range_; }

  void set_initial_auto_visible_range(std::optional<TimeRange> range) {
    initial_auto_visible_range_ = range;
  }

  // Releases per-entry columns, sparse maps, CSR buffers, flows, string pools,
  // entry colors, and MIP pyramids before a new FlameChartTimelineData is built
  // or committed, while preserving track group metadata and scroll/selection
  // state across reloads.
  void ReleaseTimelineEntriesPreservingState();
  void SetTimelineData(FlameChartTimelineData data);
  void UpdateTimelineData(absl::FunctionRef<FlameChartTimelineData()> builder);
  const FlameChartTimelineData& timeline_data() const { return timeline_data_; }

  static constexpr size_t kDefaultMaxUncompactedOverviewEntries =
      kMaxFullFidelityEvents;
  static constexpr size_t kDefaultMaxUncompactedOverviewBytes =
      1536ULL * 1024 * 1024;
  // Entry-count cap shared by two bounds: the maximum uncompacted overview
  // size stashed across filtered refetches, and the live uncompacted cap for
  // unpacked legacy SoA timelines in EffectiveMaxUncompactedOverviewEntries().
  static constexpr size_t kMaxUncompactedOverviewStashEntries = 200'000;
  // Maximum raw entries kept uncompacted across visible expanded leaf flame
  // tracks when compacting an over-budget overview, keeping total retained
  // entries bounded once collapsed tracks and processes compact to MIP tiles.
  static constexpr size_t kMaxProtectedExpandedRawEntries = 100'000;

  void set_max_uncompacted_overview_entries_for_test(size_t max_entries) {
    max_uncompacted_overview_entries_ = max_entries;
  }
  size_t max_uncompacted_overview_entries() const {
    return max_uncompacted_overview_entries_;
  }
  // Returns the effective entry-count budget for skipping overview compaction.
  // Packed timelines use the full `max_uncompacted_overview_entries_` budget,
  // while unpacked legacy SoA timelines remain capped at
  // `kMaxUncompactedOverviewStashEntries`.
  size_t EffectiveMaxUncompactedOverviewEntries() const {
    return timeline_data_.packed_start_ps_.empty()
               ? std::min(max_uncompacted_overview_entries_,
                          kMaxUncompactedOverviewStashEntries)
               : max_uncompacted_overview_entries_;
  }
  void set_max_uncompacted_overview_bytes_for_test(size_t max_bytes) {
    max_uncompacted_overview_bytes_ = max_bytes;
  }
  size_t max_uncompacted_overview_bytes() const {
    return max_uncompacted_overview_bytes_;
  }
  size_t EstimateRetainedEntryBytes() const;

  // Marks the currently loaded timeline as the full overview. When
  // `budget_compaction` is `kCompactIfOverBudget` (and incremental fetching is
  // enabled), attempts budget-triggered MIP overview compaction even if
  // upstream did not pre-compact the overview.
  void MarkCurrentDataAsFullOverview(
      OverviewBudgetCompaction budget_compaction =
          OverviewBudgetCompaction::kPreCompactedOnly);
  // Snapshots committed pre-refetch state and clears stale-refetch suppression
  // before an unfiltered non-initial refetch mutates timeline flags. Idempotent
  // until the refetch commits, fails, or is cancelled.
  void PrepareForUnfilteredRefetch() {
    SnapshotPreRefetchState();
    last_refetch_cancelled_by_overview_restore_ = false;
  }
  // Must be called before mutating incremental-load state (loaded active tracks
  // or resolution flags) for a filtered refetch. The first call per refetch
  // snapshots the committed state so `CancelPendingRefetch()` and
  // `FailPendingRefetch()` can roll it back; later calls before the refetch
  // commits or is cancelled do not change the snapshot.
  void PrepareForFilteredRefetch() {
    PrepareForUnfilteredRefetch();
    if (is_full_overview_data_ && !saved_full_overview_.has_value()) {
      stash_full_overview_on_next_update_ = true;
    }
  }
  bool HasSavedFullOverview() const { return saved_full_overview_.has_value(); }
  bool is_showing_full_overview() const { return is_full_overview_data_; }
  bool stash_full_overview_on_next_update() const {
    return stash_full_overview_on_next_update_;
  }
  void set_stash_full_overview_on_next_update(bool stash) {
    stash_full_overview_on_next_update_ = stash;
  }
  // Returns true when the timeline is displaying the full overview after an
  // overview restore cancelled an in-flight refetch and no new refetch is
  // pending, so callers should ignore late filtered sub-window responses.
  bool ShouldIgnoreStaleFilteredRefetch() const {
    return visible_range() != TimeRange::Zero() && is_showing_full_overview() &&
           last_refetch_cancelled_by_overview_restore_ &&
           !is_refetch_in_flight_ && !stash_full_overview_on_next_update_;
  }
  bool RestoreSavedFullOverview();
  // Cancels an in-flight refetch, rolling back any snapshotted pre-refetch
  // state and clearing failed-fetch suppression and incremental-loading flags
  // so the viewport can be requested again immediately.
  void CancelPendingRefetch();
  // Handles a non-abort refetch failure by rolling back any snapshotted
  // pre-refetch state, clearing incremental-loading flags, and—when a refetch
  // was pending—suppressing retries for the same failing viewport until the
  // visible range or unloaded visible tracks change.
  void FailPendingRefetch();
  void ClearSavedFullOverview() {
    saved_full_overview_.reset();
    is_full_overview_data_ = false;
    stash_full_overview_on_next_update_ = false;
    last_refetch_cancelled_by_overview_restore_ = false;
    ClearRefetchTrackingState();
    ClearLoadedActiveTracks();
    overview_fetched_data_time_range_ = TimeRange::Zero();
    overview_data_time_range_ = TimeRange::Zero();
    overview_request_range_.reset();
    overview_full_trace_loaded_ = false;
    overview_is_compacted_ = false;
    overview_window_at_full_resolution_ = false;
  }
  bool HasCompactedMipLevels() const { return is_compacted_; }

  absl::flat_hash_set<std::pair<ProcessId, ThreadId>>
  ComputeActiveTracksForFetch(bool include_vertical_margin = true) const;
  bool HasUnloadedVisibleExpandedTracks() const;
  void SetLoadedActiveTracks(
      absl::flat_hash_set<std::pair<ProcessId, ThreadId>> tracks) {
    has_active_track_filter_ = true;
    loaded_active_tracks_ = std::move(tracks);
  }
  void ClearLoadedActiveTracks() {
    has_active_track_filter_ = false;
    loaded_active_tracks_.clear();
  }
  void set_tracks_window_height_for_test(float height) {
    last_tracks_window_height_ = height;
    measured_tracks_window_height_ = height;
  }
  // Seeds the measured tracks viewport height from the initial canvas height
  // (in logical pixels) before the first `Draw()` frame runs.
  void SetInitialCanvasHeight(Pixel canvas_height) {
    if (canvas_height > kRulerHeight &&
        !measured_tracks_window_height_.has_value()) {
      const Pixel tracks_height = canvas_height - kRulerHeight;
      last_tracks_window_height_ = tracks_height;
      measured_tracks_window_height_ = tracks_height;
    }
  }
  // Returns the tracks viewport height available for default process expansion
  // on initial load, or 0 if no viewport height has been measured yet.
  Pixel DefaultExpandViewportHeight() const {
    if (!measured_tracks_window_height_.has_value()) return 0.0f;
    const Pixel header_height =
        track_management_enabled_ ? kVirtualHeaderHeight : 0.0f;
    return std::max(0.0f, *measured_tracks_window_height_ - header_height);
  }

  int selected_event_index() const { return selected_event_index_; }
  int selected_group_index() const { return selected_group_index_; }
  int selected_counter_index() const { return selected_counter_index_; }

  // Returns the value that the counter of `data` has at `time`, or nullopt if
  // it is not known: before the first sample of the counter, or after the end
  // of the loaded data, until which its last value is held.
  std::optional<double> CounterValueAt(const CounterData& data,
                                       Microseconds time) const;

  size_t GetEntryCount() const { return timeline_data_.total_events(); }
  // Returns the display name of `event_index`, or an empty view if out of
  // range. `group` is an optional lookup hint that avoids a level-to-group
  // lookup on packed traces when the caller already holds the enclosing group.
  absl::string_view GetEventName(int event_index) const;
  absl::string_view GetEventName(const Group* absl_nullable group,
                                 int event_index) const;

  const std::vector<Pixel>& GetVisibleLevelOffsets() const {
    return visible_level_offsets_;
  }

  void set_mpmd_pipeline_view_enabled(bool enabled) {
    mpmd_pipeline_view_enabled_ = enabled;
  }
  bool mpmd_pipeline_view_enabled() const {
    return mpmd_pipeline_view_enabled_;
  }

  // The unit of the x-axis. For `TimeAxisUnit::kUnitless` (e.g. scheduled
  // bundle numbers), the ruler shows integer positions instead of times.
  void set_time_axis_unit(TimeAxisUnit unit) {
    if (time_axis_unit_ != unit) {
      time_axis_unit_ = unit;
      minimap_schedule_dirty_ = true;
      SyncMinimapState();
    }
  }
  TimeAxisUnit time_axis_unit() const { return time_axis_unit_; }


  void set_bookmarks_enabled(bool enabled) { bookmarks_enabled_ = enabled; }
  bool bookmarks_enabled() const { return bookmarks_enabled_; }
  // Enables or disables clicking canvas time-range and bookmark pills to edit
  // their annotation notes (default false; enabled by hosts with an editor).
  void set_annotation_label_editing_enabled(bool enabled) {
    annotation_label_editing_enabled_ = enabled;
    if (!enabled) {
      pressed_overlay_pill_.reset();
    }
  }
  bool annotation_label_editing_enabled() const {
    return annotation_label_editing_enabled_;
  }

  void set_view_history_enabled(bool enabled) {
    view_history_enabled_ = enabled;
    if (!enabled) {
      view_history_.Clear();
      observed_view_ = TimeRange::Zero();
      observed_view_since_ = absl::InfinitePast();
      observed_view_during_drag_ = false;
      observed_view_flushed_ = false;
      pending_history_scroll_view_.reset();
    }
    ReportViewHistoryChanges();
  }
  bool view_history_enabled() const { return view_history_enabled_; }

  // Adds a bookmark at the specified time if one doesn't already exist nearby.
  void AddBookmark(Microseconds time);

  // Removes the specified bookmark.
  void RemoveBookmark(Microseconds time);
  // Replaces `bookmarks_` without emitting a change event (used by
  // host-coordinated unified undo/redo).
  void SetBookmarksSilent(std::vector<Microseconds> bookmarks);
  // Optional user note/label attached to a bookmark on the canvas.
  struct LabeledBookmark {
    Microseconds time = 0.0;
    std::string label;
  };
  // Replaces all canvas labels for bookmarks and requests a redraw.
  void SetBookmarkLabels(std::vector<LabeledBookmark> labels);
  // Returns the raw, unnormalized label for the first bookmark matching `time`
  // within `kOverlayMatchTolerance` (or empty when unmatched). Invalidated when
  // `Timeline` is destroyed or `bookmark_labels_` is mutated.
  absl::string_view GetBookmarkLabel(Microseconds time) const
      ABSL_ATTRIBUTE_LIFETIME_BOUND;
  // Restores a saved bookmark without pixel-threshold deduplication or emitting
  // a change event. Returns false if an equivalent bookmark already exists.
  bool RestoreBookmark(Microseconds time);
  // Silently removes all bookmarks matching `time` within floating-point
  // tolerance without emitting a change event.
  bool RemoveBookmarkByTime(Microseconds time);

  const std::vector<Microseconds>& bookmarks() const { return bookmarks_; }
  // Enables motion in the track sidebar: expand / collapse transitions that
  // slide rows open and closed, rotating chevrons, and hover fades. Disabled by
  // default (rendering snaps to the final state, which keeps tests and
  // screenshots deterministic); the application enables it unless the user
  // prefers reduced motion. Disabling it finishes any motion in flight.
  void set_animations_enabled(bool enabled);
  bool animations_enabled() const { return animations_enabled_; }
  // Returns true while an expand / collapse layout transition is in flight.
  bool is_layout_transition_active() const { return layout_transition_.active; }
  // Returns the (possibly mid-transition) height of each group's row.
  const std::vector<Pixel>& group_heights() const { return group_heights_; }

  void set_track_management_enabled(bool enabled) {
    track_management_enabled_ = enabled;
  }
  // Updates track management state and immediately rebuilds flattened track
  // layout and minimap state if the flag changed.
  void SetTrackManagementEnabled(bool enabled);
  bool track_management_enabled() const { return track_management_enabled_; }

  // Asks the host to load the deferred events of the hierarchical trace viewer
  // track `groups[group_index]` by emitting `kHtvLoadTrack` with its process
  // and thread IDs, whether it is pinned, and the visible range. Does nothing
  // if the track has no deferred events.
  void RequestHtvTrackLoad(int group_index);

  // Enables reordering tracks by dragging the drag handle (three stacked lines)
  // shown at the right of a hovered track label. A track can be moved among its
  // siblings, together with its child tracks; the trace data itself is not
  // changed. The order is kept across data reloads and ResetForNewDataset(),
  // and only applies while reordering is enabled.
  void set_track_reordering_enabled(bool enabled);
  bool track_reordering_enabled() const { return track_reordering_enabled_; }
  // Returns true while a track is being dragged by its drag handle.
  bool is_dragging_track() const { return track_drag_.has_value(); }

  // Serializes the user-defined track order into a JSON string (see
  // `TrackOrder::Serialize()`), which is empty if there is nothing to save.
  std::string SerializeTrackOrder() const { return track_order_.Serialize(); }

  // Restores the user-defined track order from a JSON string produced by
  // `SerializeTrackOrder()`, and updates the layout and the minimap. Returns
  // false and changes nothing if `serialized` is malformed. Does not invoke
  // the track order changed callback.
  bool RestoreTrackOrder(absl::string_view serialized);

  // Forgets the user-defined track order, restoring the natural track order.
  // Invokes the track order changed callback if there was a custom order, so
  // that the cleared order is saved.
  void ResetTrackOrder();

  // Registers a callback invoked with `SerializeTrackOrder()` whenever the
  // track order changes: when the user drops a track, or on
  // `ResetTrackOrder()`.
  void set_track_order_changed_callback(TrackOrderChangedCallback callback) {
    track_order_changed_callback_ = std::move(callback);
  }

  // Sets the expansion states that the user chose for tracks earlier, for
  // example before the page was reloaded. When data is loaded, a track that is
  // not in the current data gets its state from them, if it has one, instead
  // of its default state.
  void set_saved_expanded_states(ExpandedStateMap states) {
    saved_expanded_states_ = std::move(states);
  }
  // Returns the saved expansion states: those set with
  // `set_saved_expanded_states()`, updated with the states that the user chose
  // since then.
  const ExpandedStateMap& saved_expanded_states() const {
    return saved_expanded_states_;
  }

  // Registers a callback invoked with the new expansion states whenever the
  // user expands or collapses tracks.
  void set_expanded_states_changed_callback(
      ExpandedStatesChangedCallback callback) {
    expanded_states_changed_callback_ = std::move(callback);
  }

  // Returns the expansion states to restore when data is loaded: the states of
  // the tracks in the current data (see `GetRestoredExpandedStates()`), and
  // the states that the user chose for other tracks (see
  // `set_saved_expanded_states()`).
  ExpandedStateMap GetExpandedStatesToRestore() const;

  void set_timeline_player_enabled(bool enabled) {
    timeline_player_enabled_ = enabled;
  }
  bool timeline_player_enabled() const { return timeline_player_enabled_; }
  void set_minimap_enabled(bool enabled) {
    if (minimap_enabled_ != enabled) {
      minimap_enabled_ = enabled;
      if (minimap_enabled_) {
        minimap_schedule_dirty_ = true;
        SyncMinimapState();
      }
    }
  }
  bool minimap_enabled() const { return minimap_enabled_; }

  // Suppresses incremental refetch requests while the user is actively
  // dragging the minimap viewport lens or handles.
  void set_minimap_dragging(bool dragging) {
    minimap_dragging_ = dragging;
    if (dragging) {
      pending_counter_reveal_.reset();
    }
  }
  bool minimap_dragging() const { return minimap_dragging_; }

  // RAII guard that defers `SyncMinimapState()` until a batch update has
  // committed both timeline data and its updated fetched/data time ranges.
  class ScopedMinimapSyncDefer {
   public:
    explicit ScopedMinimapSyncDefer(Timeline& timeline) : timeline_(timeline) {
      ++timeline_.minimap_sync_defer_depth_;
    }
    ~ScopedMinimapSyncDefer() {
      if (--timeline_.minimap_sync_defer_depth_ == 0) {
        timeline_.SyncMinimapState();
      }
    }
    ScopedMinimapSyncDefer(const ScopedMinimapSyncDefer&) = delete;
    ScopedMinimapSyncDefer& operator=(const ScopedMinimapSyncDefer&) = delete;

   private:
    Timeline& timeline_;
  };

  // Whether hovering a flame-chart event, counter track, or process utilization
  // chart shows the built-in ImGui tooltip. Hosts that draw their own tooltip
  // turn it off. Hover highlighting, the `eventhovered` callback and click
  // selection are unaffected. On by default and kept by ResetForNewDataset().
  void set_event_tooltip_enabled(bool enabled) {
    if (event_tooltip_enabled_ != enabled) {
      event_tooltip_enabled_ = enabled;
      if (!event_tooltip_enabled_) {
        minimap_schedule_dirty_ = true;
        SyncMinimapState();
      }
    }
  }
  bool event_tooltip_enabled() const { return event_tooltip_enabled_; }

  void set_hlo_dependency_arrows_enabled(bool enabled) {
    hlo_dependency_arrows_enabled_ = enabled;
  }

  // Whether selecting an event also draws a temporary, non-interactive time
  // range curtain spanning the event (see DrawSelectedTimeRanges()). Off by
  // default; the Kernel Viewer turns it on because its lanes are read as
  // intervals, whereas in the Trace Viewer the curtain only hides the slice.
  void set_selected_event_time_range_enabled(bool enabled) {
    selected_event_time_range_enabled_ = enabled;
  }
  bool selected_event_time_range_enabled() const {
    return selected_event_time_range_enabled_;
  }

  // Resolves the HLO operands and consumers of the selected event to events
  // on its track, see ResolveEventDependencies() in
  // timeline_hlo_dependencies.h. The names are resolved again when new
  // timeline data is set while the same op stays selected, and the resolved
  // names are emitted via `kSelectedEventDependencies` so the UI can mark
  // navigable neighbors. HLO dependency arrows on the canvas are drawn only
  // when HLO dependency arrows are enabled.
  void SetSelectedEventDependencies(std::vector<std::string> operand_names,
                                    std::vector<std::string> consumer_names);

  // Resolves `op_name` as an HLO operand (`is_operand = true`) or consumer
  // (`is_operand = false`) of the currently selected event and focuses the
  // timeline on it if found, or shows an "Event not found" notification.
  void SelectAdjacentEvent(std::string op_name, bool is_operand);

  // The events that the operands and consumers of the selected event resolved
  // to. Empty if HLO dependency arrows are disabled or they were set while
  // another event was selected.
  absl::Span<const int> producer_event_indices() const {
    if (!hlo_dependency_arrows_enabled_ ||
        dependencies_.event_index != selected_event_index_) {
      return {};
    }
    return dependencies_.producer_indices;
  }
  absl::Span<const int> consumer_event_indices() const {
    if (!hlo_dependency_arrows_enabled_ ||
        dependencies_.event_index != selected_event_index_) {
      return {};
    }
    return dependencies_.consumer_indices;
  }

  // Enables or disables semantic op-category coloring on `XLA Ops` tracks.
  // Off by default; falls back to name-hash coloring whenever no op-name
  // categories are loaded.
  void SetOpCategoryColoringEnabled(bool enabled);
  bool op_category_coloring_enabled() const {
    return op_category_coloring_enabled_;
  }

  // Replaces the HLO op-name to semantic category mapping used on `XLA Ops`
  // tracks when op-category coloring is enabled. When a non-empty map is
  // loaded, `XLA Ops` events whose names are absent from the map resolve to
  // `OpCategory::kOther`. Passing an empty map falls back to name-hash
  // coloring for all tracks.
  void SetOpNameCategories(
      absl::flat_hash_map<std::string, OpCategory> op_name_to_category);

  // Returns true when op-category coloring is both enabled and backed by a
  // non-empty op-name mapping.
  bool IsOpCategoryColoringActive() const {
    return op_category_coloring_enabled_ && !op_name_to_category_.empty();
  }

  void set_panning_speed(float speed) { panning_speed_ = speed; }
  float panning_speed() const { return panning_speed_; }

  void set_zoom_speed(float speed) { zoom_speed_ = speed; }
  float zoom_speed() const { return zoom_speed_; }

  bool show_grid() const { return show_grid_; }
  void set_show_grid(bool show_grid) { show_grid_ = show_grid; }

  void set_mouse_wheel_zoom_speed(float speed) {
    mouse_wheel_zoom_speed_ = speed;
  }
  float mouse_wheel_zoom_speed() const { return mouse_wheel_zoom_speed_; }

  // Enables smooth exponential interpolation on `visible_range_` during pan,
  // zoom, event reveal, and reset-view transitions. Enabled by default; the
  // application disables it when the user prefers reduced motion or disables
  // smooth navigation in Settings. Disabling it immediately snaps any
  // in-flight viewport transition to its target.
  void set_smooth_navigation_enabled(bool enabled);
  bool smooth_navigation_enabled() const {
    return smooth_navigation_enabled_;
  }

  // Enables hold-duration speed ramp-up (`kAccelerateRate` up to
  // `1 + kMaxAccelerateFactor`) while holding keyboard pan/zoom keys.
  // Explicit `Shift` modifier speed boost remains active regardless.
  void set_navigation_acceleration_enabled(bool enabled) {
    navigation_acceleration_enabled_ = enabled;
  }
  bool navigation_acceleration_enabled() const {
    return navigation_acceleration_enabled_;
  }

  // Zooms the visible time range by the given zoom factor, centered around the
  // mouse position, or the center of the visible range if the mouse is outside
  // the trace events area.
  // This method is virtual to allow derived classes to customize or extend
  // zooming behavior.
  virtual void Zoom(float zoom_factor);

  void set_mouse_mode(MouseMode mode) {
    // End an active drag (other than a time-range edge resize) whenever the
    // mouse mode changes so a pan, zoom, or timing drag never turns into a
    // different gesture mid-drag.
    const bool has_cancelable_drag =
        is_dragging_ && !time_range_resizing_state_.has_value();
    if (mode != mouse_mode_ &&
        (has_cancelable_drag || is_selecting_ ||
         cleared_multi_selection_on_press_)) {
      CancelActiveMouseInteraction();
    }
    mouse_mode_ = mode;
  }
  MouseMode mouse_mode() const { return mouse_mode_; }

  void set_is_incremental_loading(bool is_incremental_loading) {
    if (!is_incremental_loading) {
      UpdateViewHistory();
      is_refetch_in_flight_ = false;
    }
    const bool was_streaming = is_incremental_loading_;
    is_incremental_loading_ = is_incremental_loading;
    minimap_streaming_active_ = is_incremental_loading;
    if (!is_incremental_loading) {
      if (was_streaming && minimap_schedule_dirty_) {
        SyncMinimapState();
      }
      MaybeResolvePendingCounterReveal();
    }
    ReportViewHistoryChanges();
  }
  bool is_incremental_loading() const { return is_incremental_loading_; }

  void set_full_trace_loaded(bool full_trace_loaded) {
    full_trace_loaded_ = full_trace_loaded;
  }
  bool full_trace_loaded() const { return full_trace_loaded_; }
  void set_is_compacted(bool is_compacted) { is_compacted_ = is_compacted; }
  bool is_compacted() const { return is_compacted_; }
  void set_window_at_full_resolution(bool window_at_full_resolution) {
    window_at_full_resolution_ = window_at_full_resolution;
  }
  bool window_at_full_resolution() const { return window_at_full_resolution_; }

  // Whether MaybeRequestData() may emit `fetch_data` to refetch a time range at
  // higher resolution. Hosts whose backend ignores the requested range and
  // always returns the full dataset should turn this off.
  void set_incremental_fetch_enabled(bool enabled) {
    incremental_fetch_enabled_ = enabled;
  }
  bool incremental_fetch_enabled() const { return incremental_fetch_enabled_; }

  // Keeps non-empty, uncompacted traces within the uncompacted overview entry
  // and retained-byte budgets (`EffectiveMaxUncompactedOverviewEntries()` and
  // `max_uncompacted_overview_bytes_`) at full resolution across overview loads
  // and restores. If `UpdateTimelineData()` exceeds either budget, this flag
  // automatically clears and forces `incremental_fetch_enabled_` to true (so
  // range-less hosts that disable incremental fetch should not enable
  // full-fidelity mode).
  // `ResetForNewDataset()` preserves the current value without restoring after
  // auto-downgrade; callers switching datasets must re-apply it per load.
  void set_full_fidelity_mode(bool enabled) { full_fidelity_mode_ = enabled; }
  bool full_fidelity_mode() const { return full_fidelity_mode_; }
  // Returns true when full-fidelity mode has a non-empty, uncompacted store
  // (`!is_compacted_` and no MIP-compacted levels) that fits within both
  // entry-count and retained-byte overview budgets. Evaluates
  // `EstimateRetainedEntryBytes()` only when uncompacted and entry count is in
  // budget, so avoid calling unconditionally inside per-frame loops.
  bool HasFullFidelityStoreWithinBudget() const;

  // Controls whether `ResetForNewDataset()` clears or preserves transient
  // track pin/unpin/hide and role-section expanded state.
  enum class TrackStateReset : uint8_t {
    kClear,
    kPreserve,
  };

  // Returns the timeline to its pre-first-load state (data, ranges, selection,
  // search, time ranges, bookmarks, view history, and scroll) so a different
  // dataset can be loaded. Host toggles and persisted track order and expanded
  // states are kept. With `TrackStateReset::kPreserve` (used for in-session
  // HTV track-load reloads), transient track pin/unpin/hide and section-header
  // expansion states are also preserved while selection, search, time ranges,
  // bookmarks, view history, and scroll are still reset.
  void ResetForNewDataset(
      TrackStateReset track_state = TrackStateReset::kClear);

  // Returns the cross-slice high-water marks of maximum observed level counts
  // for named leaf non-process flame tracks.
  const ObservedTrackLevels& observed_track_levels() const {
    return observed_track_levels_;
  }
  void SyncSingleTecExpandedStates() {
    observed_track_levels_.SyncSingleTecExpandedStates(timeline_data_.groups);
  }
  void ClearObservedTrackLevels() { observed_track_levels_.Clear(); }

  Pixel GetLabelWidth() const { return label_width_; }

  void SetVisibleFlowCategory(int category_id) {
    flow_category_filter_ = category_id;
  }
  void SetVisibleFlowCategories(const std::vector<int>& category_ids);

  void HideTrack(absl::string_view name);

  void Draw();

  void UpdateLevelPositions(const FlameChartTimelineData& data);
  void BuildFlattenedGroups(const FlameChartTimelineData& data);
  // Splits the groups listed in `display_order` (indices into `data.groups`)
  // into hidden, pinned and other groups, keeping their order.
  void CategorizeGroupsForTrackManagement(
      const FlameChartTimelineData& data, absl::Span<const int> display_order,
      std::vector<const Group*>& hidden_groups,
      std::vector<const Group*>& pinned_groups,
      std::vector<const Group*>& all_groups);

  // Expands the minimum necessary tracks to make the event visible.
  void ExpandRelatedTracks(int event_index);
  // Selects the counter sample nearest to `time_us` on the counter track
  // matching `name` (and exact `pid` when given), expands its parent tracks
  // (and owning section header when track management is enabled), scrolls to
  // it, centers the viewport, and emits `kEventSelected`. Under incremental
  // loading, when `time_us` falls outside the loaded slice, pans to `time_us`
  // and defers selection until the fetched slice arrives. Returns `true` when
  // either selected immediately or deferred for incremental loading; `false`
  // when `time_us` is non-finite or outside the time range of the loaded trace,
  // or no matching counter track/sample exists.
  bool RevealCounterSample(absl::string_view name, Microseconds time_us,
                           std::optional<ProcessId> pid = std::nullopt);

  // Calculates the screen coordinates of the rectangle for an event.
  EventRect CalculateEventRect(Microseconds start, Microseconds end,
                               Pixel screen_x_offset, Pixel screen_y_offset,
                               double px_per_time_unit, int level_in_group,
                               Pixel timeline_width, Pixel event_height,
                               Pixel padding_bottom) const;

  // Calculates the top-left screen coordinates for the event name text.
  ImVec2 CalculateEventTextRect(absl::string_view event_name,
                                const EventRect& event_rect) const;

  // Returns text truncated with ellipsis if it's wider than available_width.
  // When `event_name` fits within `available_width`, returns a zero-copy view
  // into `event_name` directly without writing to `buf` (not guaranteed
  // null-terminated). When truncation is required, writes `prefix + "..."`
  // (null-terminated) into `buf` with the prefix capped at `buf_size - 4` bytes
  // and returns a view into `buf` (returning "" if `buf == nullptr`,
  // `buf_size == 0`, or truncation is required with `buf_size <= 4`).
  absl::string_view GetTextForDisplay(
      absl::string_view event_name ABSL_ATTRIBUTE_LIFETIME_BOUND,
      float available_width,
      char* absl_nullable buf ABSL_ATTRIBUTE_LIFETIME_BOUND,
      size_t buf_size) const;

  // Converts a pixel offset relative to the start of the visible range to a
  // time.
  Microseconds PixelToTime(Pixel pixel_offset, double px_per_time_unit) const;

  // Converts a time to a pixel offset relative to the start of the visible
  // range.
  Pixel TimeToPixel(Microseconds time, double px_per_time_unit) const;

  // Converts a time value to an absolute screen X coordinate.
  Pixel TimeToScreenX(Microseconds time, Pixel screen_x_offset,
                      double px_per_time_unit) const;

  void ConstrainTimeRange(TimeRange& range) const;

  // Selects the event with the given index and ensures it is visible.
  // If the event is already fully visible, the viewport is not changed.
  // If the event is out of view, the viewport pans horizontally to reveal it
  // without altering the zoom level.
  void RevealEvent(int event_index);

  // Legacy overload that selects the event matching the given identity (name,
  // start_us, duration_us) on any track within 1 us and ensures it is visible.
  // If `index` matches, it is used directly; otherwise the event is looked up
  // by identity, breaking ties with the first match (preferring exact over
  // near) without showing a warning toast. Displays a navigation warning toast
  // only if no loaded event matches. Unlike this overload,
  // RevealEventByIdentity() rejects ambiguous matches.
  void RevealEvent(int index, absl::string_view name, Microseconds start_us,
                   Microseconds duration_us);

  // Selects the event that `identity` identifies and ensures it is visible,
  // like RevealEvent(int). Does nothing unless exactly one loaded event
  // matches, see FindEventByIdentity(). Returns whether one did, so that the
  // caller can tell the user.
  EventLookupStatus RevealEventByIdentity(const EventIdentity& identity);

  // At most this many targets are highlighted at a time.
  static constexpr size_t kMaxTemporaryHighlightTargets = 16;

  // Highlights `targets` until they are replaced or cleared, for example while
  // the user hovers an annotation or an HLO mini graph node. For an event
  // target that uniquely matches a loaded event on a visible track within the
  // vertical viewport, draws only an amber ring around that event. Otherwise
  // (for time ranges, counter samples, unmatched/ambiguous events, or events on
  // hidden or off-screen tracks), falls back to a translucent vertical column
  // marking the target's time span. Highlighting only draws: it does not change
  // the selection, the visible time range, the scroll position, the view
  // history or the search, and a target that is out of view stays out of view.
  // Targets beyond `kMaxTemporaryHighlightTargets` are dropped.
  void SetTemporaryHighlight(std::vector<TemporaryHighlightTarget> targets);

  enum class HloNeighborKind {
    kOperand,
    kConsumer,
  };

  // Highlights the event that the HLO operand or consumer `op_name` of the
  // selected event resolved to, see SetSelectedEventDependencies(). Clears the
  // highlight and returns false if it resolved to no loaded event.
  bool SetTemporaryHighlightAdjacentEvent(absl::string_view op_name,
                                          HloNeighborKind kind);

  // Highlights the selected event. Clears the highlight and returns false if
  // no event is selected.
  bool SetTemporaryHighlightSelectedEvent();

  void ClearTemporaryHighlight();

  // The events of the targets of the temporary highlight, in the order of the
  // targets: -1 for a target without an event.
  std::vector<int> temporary_highlight_event_indices_for_test() {
    std::vector<int> indices;
    for (TemporaryHighlight& highlight : temporary_highlights_) {
      indices.push_back(FindTemporaryHighlightEvent(highlight));
    }
    return indices;
  }

  // Navigates to and selects the event with the given index, zooming to it.
  void ZoomEvent(int event_index);

  // Zooms to the selected event or, if several events are selected, to the time
  // range that they span. Returns false if no event is selected.
  bool ZoomToSelection();

  // Navigates selection to the previous event on the current level/track.
  void SelectPreviousEvent();

  // Navigates selection to the next event on the current level/track.
  void SelectNextEvent();

  void NavigateToNextSearchResult();
  void NavigateToPrevSearchResult();

  // Information about timeline ticks for drawing ruler and grid lines.
  struct TickInfo {
    // Time duration between major ticks.
    Microseconds tick_interval;
    // Pixel distance between major ticks.
    Pixel major_tick_dist_px;
    // Absolute time of the first major tick.
    Microseconds first_tick_time;
  };

  // Calculates tick information based on current zoom level (px_per_time_unit).
  TickInfo CalculateTickInfo(double px_per_time_unit_val) const;

  // Formats the label for a major ruler tick at absolute `time`. When
  // `tick_interval > 0` on a time axis, increases precision as needed so
  // adjacent ticks have distinct labels at deep zoom. Returns a time string
  // (e.g. "1.5 ms") normally, or the absolute position as a plain integer
  // (e.g. "40") on a unitless axis.
  std::string FormatRulerLabel(Microseconds time,
                               Microseconds tick_interval) const;

  // Calculates the control points for a cubic Bezier curve used to draw flows.
  static void CalculateBezierControlPoints(float start_x, float start_y,
                                           float end_x, float end_y,
                                           ImVec2& cp0, ImVec2& cp1);

  // Returns the triangle {tip, base corner, base corner} of the arrowhead at
  // the end `p1` of a cubic Bezier flow curve `(p0, cp0, cp1, p1)`.
  // It points along `p1 - B(1 - u)` at the first point moving back from `p1`
  // roughly `kFlowArrowHeadLength` away (falling back to the chord `p1 - p0`
  // when the curve stays within `kFlowArrowHeadLength`). A horizontal curve,
  // which ImGui draws as a straight segment, always uses the chord. Returns
  // nullopt when the curve is degenerate or non-finite.
  static std::optional<std::array<ImVec2, 3>> CalculateFlowArrowHead(
      const ImVec2& p0, const ImVec2& cp0, const ImVec2& cp1, const ImVec2& p1);

  // Gets the starting level index of the group immediately following the group
  // at the given index. If the given group is the last one, returns the total
  // number of levels.
  static int GetNextGroupStartLevel(const FlameChartTimelineData& data,
                                    int group_index);

  // Checks if the visible time range is close to the edge of the loaded data
  // range. If the user pans or zooms to an area where data might soon be
  // needed (i.e., outside the `preserve` range), this function triggers a data
  // fetch request for a larger range (`fetch` range) to ensure data is
  // available before it becomes visible, providing a smoother user experience.
  // Exposed for testing.
  void MaybeRequestData();
  bool IsVisibleRangeSettled() const;
  TimeRange ComputeFetchRange(const TimeRange& visible_range) const;
  bool CanRestoreSavedFullOverview() const;
  bool ShouldRestoreSavedFullOverviewForTarget() const;
  double px_per_time_unit() const;
  double px_per_time_unit(Pixel timeline_width) const;
  void DrawTimelinePlayerSync();


  // Calculates the layout for the delete button and its hover area.
  // Exposed for testing.
  DeleteButtonLayout GetDeleteButtonLayout(const ImVec2& text_size,
                                           const ImVec2& text_pos,
                                           const ImRect& visible_range_rect,
                                           const ImRect& full_range_rect) const;

  const ColorPalette& GetPalette() const { return palette_; }

  // ---------------------------------------------------------------------------
  // Accessors for testing
  // ---------------------------------------------------------------------------
  Pixel last_scroll_y_for_test() const { return last_scroll_y_; }
  void set_last_scroll_y_for_test(Pixel y) { last_scroll_y_ = y; }
  void set_selected_event_index_for_test(int idx) {
    SetSelectedEventIndex(idx);
  }
  void set_group_visible_for_test(int idx, bool visible) {
    if (idx >= 0 && idx < static_cast<int>(group_visible_.size())) {
      group_visible_[idx] = visible;
    }
  }
  void set_header_all_expanded_for_test(bool expanded) {
    header_all_expanded_ = expanded;
  }
  const Group& header_hidden_for_test() const { return header_hidden_; }
  const Group& header_pinned_for_test() const { return header_pinned_; }
  void set_search_results_for_test(std::vector<SearchResult> results) {
    search_results_ = std::move(results);
  }
  void set_current_search_result_index_for_test(int idx) {
    current_search_result_index_ = idx;
  }
  bool is_level_raw_events_compacted_for_test(int level) const {
    return level >= 0 &&
           static_cast<size_t>(level) < level_mip_pyramids_.size() &&
           level_mip_pyramids_[level].raw_events_compacted;
  }
  Pixel get_sticky_offset_for_test() const { return sticky_offset_; }
  bool is_group_pinned_for_test(int group_index) const {
    return IsGroupPinned(group_index);
  }
  bool is_level_pinned_for_test(int level) const {
    return IsLevelPinned(level);
  }
  Pixel get_header_all_offset_for_test() const { return header_all_offset_; }
  size_t header_pinned_index_for_test() const { return header_pinned_index_; }
  size_t header_all_index_for_test() const { return header_all_index_; }
  const std::vector<Group>& role_headers_for_test() const {
    return role_headers_;
  }
  int role_header_process_count_for_test(size_t index) const {
    return role_header_states_[index].process_count;
  }
  void set_role_section_expanded_for_test(absl::string_view role,
                                          bool expanded) {
    role_section_expanded_[role] = expanded;
  }

  struct GpuFlameBatch {
    uint32_t first_instance = 0;
    uint32_t instance_count = 0;
    double visible_start_us = 0.0;
    float px_per_us = 0.0f;
    float screen_x_offset = 0.0f;
    float timeline_width = 0.0f;
    float y_top = 0.0f;
    float y_bottom = 0.0f;
    float min_width_px = 1.0f;
    float padding_right_px = 0.5f;
    float alpha_multiplier = 1.0f;
    float edge_darken_factor = 0.0f;
    bool is_dynamic = false;
  };
  void set_force_gpu_flame_batch_mode_for_test(bool enabled) {
    force_gpu_flame_batch_mode_for_test_ = enabled;
  }
  void set_max_static_gpu_flame_instances_for_test(size_t max_instances) {
    max_static_gpu_flame_instances_for_test_ = max_instances;
  }
  void set_max_dynamic_gpu_flame_instances_for_test(size_t max_instances) {
    max_dynamic_gpu_flame_instances_for_test_ = max_instances;
  }
  uint32_t dynamic_flame_test_offset_for_test() const {
    return dynamic_flame_test_offset_;
  }
  const std::vector<GpuFlameBatch>& emitted_gpu_flame_batches_for_test() const {
    return emitted_gpu_flame_batches_;
  }
  size_t gpu_flame_instances_count_for_test() const;
  bool gpu_mip_upload_dirty_for_test() const { return gpu_mip_upload_dirty_; }
  uint32_t compute_max_coarse_mip_instances_for_test() const {
    return ComputeMaxCoarseMipInstances();
  }
  // Returns the raw {start_hi, start_lo, end_hi, end_lo} floats of the GPU
  // flame instance at `index`, as uploaded to the vertex shader.
  std::array<float, 4> gpu_flame_instance_times_for_test(size_t index) const {
    const CachedGpuFlameInstance& inst = gpu_flame_instances_.at(index);
    return {inst.start_hi, inst.start_lo, inst.end_hi, inst.end_lo};
  }
  size_t dynamic_raw_flame_instances_count_for_test() const {
    return dynamic_raw_scratch_.size();
  }
  const std::vector<int>& dynamic_instant_scratch_for_test() const {
    return dynamic_instant_scratch_;
  }
  size_t dynamic_scratch_total_capacity_for_test() const {
    return dynamic_raw_scratch_.capacity() +
           dynamic_instant_scratch_.capacity() +
           dynamic_text_scratch_.capacity() + mip_outline_scratch_.capacity();
  }
  uint32_t dynamic_raw_flame_instance_color_for_test(size_t index) const {
    return dynamic_raw_scratch_.at(index).color;
  }

  void draw_event_name_for_test(absl::string_view event_name,
                                const EventRect& rect,
                                ImDrawList* absl_nonnull draw_list,
                                ImU32 text_color) const {
    DrawEventName(event_name, rect, draw_list, text_color);
  }
  std::array<float, 4> dynamic_raw_flame_instance_times_for_test(
      size_t index) const {
    const CachedGpuFlameInstance& inst = dynamic_raw_scratch_.at(index);
    return {inst.start_hi, inst.start_lo, inst.end_hi, inst.end_lo};
  }
  struct LevelMipTile {
    Microseconds min_start = 0.0;
    Microseconds max_end = 0.0;
    int dominant_event_index = -1;
    float total_occupied_dur = 0.0f;
    uint32_t count = 0;
    ImU32 blended_color = 0;
  };
  static_assert(sizeof(LevelMipTile) == 32);
  struct LevelMipLevel {
    Microseconds bin_width_us = 0.0;
    std::vector<LevelMipTile> tiles;
    // Monotonic prefix maximum of `tiles[i].max_end`, populated only when
    // `tiles` has non-monotonic end times so binary search never skips a long
    // enclosing tile. Empty on monotonic tracks (0 extra bytes).
    std::vector<Microseconds> prefix_max_ends;
    uint32_t gpu_instance_offset = UINT32_MAX;
  };
  struct LevelMipPyramid {
    static constexpr int kNumMipLevels = 3;
    bool has_pyramid = false;
    bool raw_events_compacted = false;
    bool has_instant_events = false;
    bool is_built = false;
    // Tiles and `has_pyramid` are only valid after the level has been built or
    // compacted.
    bool IsMaterialized() const { return is_built || raw_events_compacted; }
    Microseconds level_min_ts = 0.0;
    Microseconds level_max_ts = 0.0;
    Microseconds level_max_duration = 0.0;
    size_t visible_event_count = 0;
    LevelMipLevel levels[kNumMipLevels];
    // Monotonic prefix maximum of rect end times on this track, populated only
    // when end times are non-monotonic. Empty on monotonic tracks.
    std::vector<Microseconds> raw_prefix_max_ends;

    enum class CompactedMipFallback {
      kNone,
      kFinestNonEmpty,
    };

    int SelectMipLevel(Microseconds max_bin_width_us,
                       CompactedMipFallback compacted_fallback =
                           CompactedMipFallback::kNone) const {
      for (int m = kNumMipLevels - 1; m >= 0; --m) {
        const LevelMipLevel& mip = levels[m];
        if (!mip.tiles.empty() && mip.bin_width_us <= max_bin_width_us) {
          return m;
        }
      }
      if (compacted_fallback == CompactedMipFallback::kFinestNonEmpty &&
          raw_events_compacted) {
        for (int m = 0; m < kNumMipLevels; ++m) {
          if (!levels[m].tiles.empty()) {
            return m;
          }
        }
      }
      return -1;
    }
  };
  const std::vector<LevelMipPyramid>& level_mip_pyramids_for_test() const {
    return level_mip_pyramids_;
  }
  void ensure_level_mip_pyramid_for_test(int lvl) {
    EnsureLevelMipPyramid(lvl);
    if (gpu_mip_upload_dirty_ && IsGpuFlameBatchingAvailable()) {
      UploadGpuFlameInstances();
    }
  }
  void build_level_mip_pyramids_for_test() { BuildLevelMipPyramids(); }
  size_t xla_ops_entry_colors_size_for_test() const {
    return xla_ops_entry_colors_.size();
  }
  ImU32 event_color_for_test(const Group* group, int event_index) const {
    return GetEventColor(group, event_index);
  }
  bool is_entry_colors_cache_stale_for_test() const {
    return IsEntryColorsCacheStale();
  }
  void refresh_mip_and_entry_colors_on_palette_change_for_test() {
    RefreshMipAndEntryColorsOnPaletteChange();
  }
  size_t mip_local_color_lut_capacity_for_test() const {
    return mip_local_color_lut_.capacity();
  }
  bool has_mip_local_color_lut_group_for_test() const {
    return mip_local_color_lut_group_ != nullptr;
  }
  std::optional<uint64_t> saved_full_overview_trace_colors_version_for_test()
      const {
    if (!saved_full_overview_.has_value()) return std::nullopt;
    return saved_full_overview_->cached_trace_colors_version;
  }
  absl::Span<const ImU32> ensure_mip_local_color_lut_for_test(
      bool can_use_group_names, bool wide_names, const Group* group) {
    return EnsureMipLocalColorLut(MipColorLookupOptions{
        .can_use_group_names = can_use_group_names,
        .wide_names = wide_names,
        .group = group,
    });
  }
  std::vector<LevelMipPyramid>& mutable_level_mip_pyramids_for_test() {
    return level_mip_pyramids_;
  }
  struct ProcessUtilizationMip {
    Microseconds min_ts = 0.0;
    Microseconds bin_width_us = 0.0;
    std::vector<float> occupied_us_bins;
  };
  struct ProcessUtilizationPyramid {
    int group_index = -1;
    int start_level = -1;
    int end_level = -1;
    std::array<ProcessUtilizationMip, LevelMipPyramid::kNumMipLevels> levels;

    int SelectMipLevel(Microseconds max_bin_width_us) const {
      for (int m = LevelMipPyramid::kNumMipLevels - 1; m >= 0; --m) {
        const ProcessUtilizationMip& mip = levels[m];
        if (!mip.occupied_us_bins.empty() &&
            mip.bin_width_us <= max_bin_width_us) {
          return m;
        }
      }
      return -1;
    }
  };
  void ensure_process_utilization_pyramids_for_test();
  std::vector<Pixel> AccumulateLevelUtilizationForTest(
      int level, double px_per_time_unit_val, int num_bins) {
    utilization_bins_.assign(num_bins, 0.0f);
    AccumulateLevelUtilization(level, px_per_time_unit_val, num_bins);
    return std::vector<Pixel>(utilization_bins_.begin(),
                              utilization_bins_.begin() + num_bins);
  }
  std::vector<std::pair<int, int>>
  process_utilization_pyramid_level_ranges_for_test() const;
  const std::vector<ProcessUtilizationPyramid>&
  process_utilization_pyramids_for_test() const {
    return process_utilization_pyramids_;
  }
  size_t process_utilization_index_size_for_test() const {
    return process_utilization_index_by_range_.size();
  }
  size_t process_utilization_index_capacity_for_test() const {
    return process_utilization_index_by_range_.capacity();
  }
  bool process_utilization_all_built_for_test() const {
    return process_utilization_all_built_;
  }
  bool TryAccumulateProcessUtilizationForTest(int start_level, int end_level,
                                              double px_per_time_unit_val,
                                              int num_bins,
                                              std::vector<Pixel>& out_bins);
  void DrawUtilizationAreaChartForTest(int group_index, int start_level,
                                       int end_level,
                                       double px_per_time_unit_val,
                                       const ImVec2& pos, Pixel group_height,
                                       ImDrawList* absl_nonnull draw_list);
  ImU32 get_event_color_for_test(int event_index) const {
    return GetEventColor(event_index);
  }
  size_t zoom_mip_cache_bytes_for_test() const {
    return zoom_mip_cached_bytes_;
  }
  size_t zoom_mip_cache_hits_for_test() const { return zoom_mip_cache_hits_; }
  size_t zoom_mip_cache_misses_for_test() const {
    return zoom_mip_cache_misses_;
  }
  void set_max_zoom_mip_cache_bytes_for_test(size_t max_bytes) {
    max_zoom_mip_cache_bytes_ = max_bytes;
    ClearZoomMipCache();
  }
  bool build_zoom_mip_chunk_for_test(int lvl, int zoom_tier, int chunk_idx) {
    return GetOrBuildZoomMipChunk(lvl, zoom_tier, chunk_idx) != nullptr;
  }
  void clear_host_gpu_flame_instances_for_test();
  void ExpandAllGroupsForTest() {
    for (Group& group : timeline_data_.groups) {
      group.expanded = true;
    }
    UpdateLevelPositions(timeline_data_);
  }
  void set_header_hidden_expanded_for_test(bool expanded) {
    header_hidden_expanded_ = expanded;
  }
  int pinned_header_process_count_for_test() const {
    return header_section_states_[static_cast<size_t>(HeaderSection::kPinned)]
        .process_count;
  }
  bool pinned_header_all_expanded_for_test() const {
    return header_section_states_[static_cast<size_t>(HeaderSection::kPinned)]
        .all_expanded;
  }
  void set_group_index_to_scroll_to_for_test(int index) {
    group_index_to_scroll_to_ = index;
  }
  uint32_t gpu_flame_instance_color_for_test(size_t index) const {
    return gpu_flame_instances_.at(index).color;
  }
  bool is_gpu_flame_batching_available_for_test() const {
    return IsGpuFlameBatchingAvailable();
  }
  void AddGpuFlameBatchForTest(ImDrawList* absl_nullable draw_list,
                               const GpuFlameBatch& batch) {
    AddGpuFlameBatch(draw_list, batch);
  }
  size_t FindFirstVisibleEventIndexForTest(int global_level,
                                           LevelEventsView events,
                                           Microseconds min_end_time,
                                           bool include_equal) const {
    return FindFirstVisibleEventIndex(global_level, events, min_end_time,
                                      include_equal);
  }
  Microseconds GetScheduleEndBundleForTest() const {
    return GetScheduleEndBundle();
  }
  void PopulateHoverScheduleDetailsForTest(int group_index, int event_index,
                                           EventData& event_data) const {
    PopulateHoverScheduleDetails(group_index, event_index, event_data);
  }
  void PopulateSelectedScheduleDetailsForTest(int group_index, int event_index,
                                              EventData& event_data) const {
    PopulateSelectedScheduleDetails(group_index, event_index, event_data);
  }

 protected:
  // Virtual method to allow mocking in tests.
  virtual ImVec2 GetTextSize(absl::string_view text) const {
    return ImGui::CalcTextSize(text.data(), text.data() + text.size());
  }

  // Prepares the display prefix once when a label is stored, collapsing
  // whitespace and truncating to `kMaxOverlayCanvasLabelChars`.
  static std::string NormalizeOverlayLabelPrefix(absl::string_view label);

  // Fits `display_label` + `time_text` within `max_text_width` pixels by
  // shrinking the label on UTF-8 code-point boundaries, falling back to bare
  // `time_text`.
  std::string FitOverlayPillText(absl::string_view display_label,
                                 absl::string_view time_text,
                                 Pixel max_text_width) const;

  // Pans the visible time range by the given pixel amount.
  // When `warn_at_boundary` is true (e.g. keyboard navigation and mouse drag),
  // a boundary toast notification is displayed if panning attempts to move
  // beyond the trace data boundary. When false (e.g. mouse wheel or trackpad
  // scroll drift), the visible range is clamped to the trace boundary without
  // displaying a toast notification.
  // This method is virtual to allow derived classes to customize or extend
  // panning behavior.
  virtual void Pan(Pixel pixel_amount, bool warn_at_boundary);

  // Scrolls the visible time range by the given pixel amount.
  // This method is virtual to allow derived classes to customize or extend
  // panning behavior.
  virtual void Scroll(Pixel pixel_amount);

  // Zooms the visible time range by the given zoom factor around the specified
  // pivot timestamp.
  // This method is virtual to allow derived classes to customize or extend
  // zooming behavior.
  virtual void Zoom(float zoom_factor, Microseconds pivot);

 protected:
  virtual void DrawEventsForLevel(int group_index,
                                  absl::Span<const int> event_indices,
                                  double px_per_time_unit, int level_in_group,
                                  const ImVec2& pos, const ImVec2& max,
                                  Pixel event_height, Pixel padding_bottom);

  virtual void DrawGroup(int group_index, double px_per_time_unit_val,
                         Pixel scroll_y, Pixel window_height);

  // Finds the index of the first visible ancestor (or the group itself if it is
  // visible) for a given group index. Decoupled from scroll-height specific
  // terms to allow general usage.
  int FindFirstVisibleAncestorIndex(int start_idx) const;

  Pixel GetGroupTop(const Group* group) const;
  Pixel GetGroupBottom(const Group* group) const;
  // Returns the height of the row of the section header `header`. The "Hidden"
  // and "Pinned" headers have no row while their sections have no processes.
  Pixel HeaderRowHeight(const Group* header) const;
  // Returns the index of `group` in `timeline_data_.groups`, or -1 for
  // nullptr, the virtual section headers, and any other pointer outside the
  // vector.
  int GetGroupIndex(const Group* group) const;

  // Returns the cached group visibility array.
  const std::vector<bool>& group_visible() const { return group_visible_; }

  void DrawEvent(int group_index, int event_index, const EventRect& rect,
                 ImDrawList* absl_nonnull draw_list);

  // Returns true if the mouse is over any part (label or canvas) of the row.
  bool IsTrackRowHovered(int group_index) const;
  // Draw the pin / hide icon buttons of a process row with the cursor at the
  // top-left of the button, vertically centering them in `height`. Return true
  // if the pinned / hidden state was toggled.
  bool DrawHideButton(int group_index, Pixel height, bool is_track_hidden,
                      Pixel hit_offset_x = 0.0f,
                      std::optional<Pixel> hit_width = std::nullopt);
  bool DrawPinButton(int group_index, Pixel height, bool is_pinned,
                     Pixel hit_offset_x = 0.0f,
                     std::optional<Pixel> hit_width = std::nullopt);
  bool DrawTrackManagementButtons(int group_index, const Group& group,
                                  const ImVec2& tracks_start_pos,
                                  Pixel centereable_height);

  // Compacts a live overview in place when `is_compacted_` is set and the
  // overview exceeds the uncompacted entry or byte budget.
  void CompactTimelineDataToMipOverview(
      std::optional<size_t> precomputed_retained_bytes = std::nullopt);

 private:
  // --- Track reordering ----------------------------------------------------
  // An in-progress drag of a track by its drag handle.
  struct TrackDrag {
    // A sibling of the dragged track (or the dragged track itself) that it can
    // be dropped next to.
    struct Sibling {
      int group_index = -1;
      // One past the group index of the last track in the sibling's subtree.
      int subtree_end = -1;
    };
    // Vertical span of a sibling's drawn subtree in tracks content coordinates.
    struct Extent {
      Pixel top = 0.0f;
      Pixel bottom = 0.0f;
    };
    // The group index of the dragged track.
    int source = -1;
    // The ImGui ID of the dragged track's drag handle.
    ImGuiID handle_id = 0;
    // The dragged track's siblings in its section (Hidden, Pinned or All),
    // including itself, in display order.
    std::vector<Sibling> siblings;
    // The position of the dragged track in `siblings`.
    int source_slot = -1;
    // Where the track would be dropped: before `siblings[drop_slot]`, or after
    // the last sibling if it equals `siblings.size()`. -1 if dropping it would
    // leave it where it is.
    int drop_slot = -1;
  };

  // Track-management section headers (Hidden, Pinned, and All) in display
  // order.
  enum class HeaderSection { kHidden = 0, kPinned = 1, kAll = 2 };
  static constexpr size_t kNumHeaderSections = 3;

  // Keep the next process under the same button during consecutive clicks.
  // Membership changes immediately; only placement above the pointer waits.
  struct PendingTrackMoves {
    ImRect button;  // Visible button bounds in screen coordinates.
    // Compare targets so an animation settling on its own doesn't end a batch.
    TimeRange target_range = TimeRange::Zero();
    // Minimum content height that keeps the bottom scroll position stable.
    Pixel content_height = 0.0f;
    // A newly added section header stays at zero height until reveal.
    const Group* new_header = nullptr;
    // Names of processes already moved but not yet drawn at the destination.
    absl::flat_hash_set<std::string> processes;
  };
  // Call immediately after DrawPinButton or DrawHideButton changes membership,
  // while ImGui still has the button bounds and the cached layout identifies
  // the pre-click source section. The destination header must outlive the
  // batch. If the clicked row is missing, a duplicate above it also moves, or
  // no other process follows it, discard the batch and restore scroll on
  // redraw.
  void DeferTrackPlacement(int group_index,
                           const Group* absl_nonnull destination);
  // Reveals deferred moves when navigation or input ends a repeated click
  // sequence, preserving any scroll target already queued for this frame.
  void MaybeRevealPendingTrackMoves();
  // Drops pending moves and requests scroll restoration without rebuilding the
  // layout. Returns true if the caller needs to refresh the layout.
  bool DiscardPendingTrackMoves();
  // Reveals deferred pinned/hidden tracks, refreshes layout, and marks scroll
  // state to be restored so the next frame re-clamps `ContentSize.y`. Returns
  // true if any pending moves were cleared.
  bool ClearPendingTrackMoves();
  // Like `ClearPendingTrackMoves()`, but when `scroll_y` is at or below the
  // first visible concrete track, anchors that track's index and shifts
  // `last_scroll_y_` by its new offset so revealing deferred rows above does
  // not jump the viewport. Otherwise sets `last_scroll_y_ = scroll_y`.
  bool ClearPendingTrackMovesPreservingScroll(Pixel scroll_y);

  // Aggregate process expansion state for a track-management section header.
  struct HeaderAggregateState {
    // Non-deferred process tracks in this section (still counted when the
    // section header itself is collapsed).
    int process_count = 0;
    // True if the section contains at least one expandable non-deferred
    // process track.
    bool any_expandable = false;
    // True if all expandable non-deferred process tracks in the section are
    // expanded.
    bool all_expanded = true;
  };

  struct ScrollAnchor {
    GroupKey group_key = {};
    std::optional<GroupKey> alternate_group_key;
    std::optional<GroupKey> parent_group_key;
    std::optional<GroupKey> grandparent_group_key;
    Group::Type type = Group::Type::kFlame;
    ProcessId pid = 0;
    ThreadId tid = 0;
    Pixel local_pixel_offset = 0.0f;
    bool is_async = false;
  };

  struct SavedSelectionState {
    EventId event_id = 0;
    ProcessId pid = 0;
    ThreadId tid = 0;
    std::string group_name;
    std::string name;
    Microseconds start = 0.0;
    Microseconds dur = 0.0;
    bool has_dependencies = false;
    std::vector<std::string> operand_names;
    std::vector<std::string> consumer_names;
  };

  EntryBitset matching_event_indices_;

  void SetSelectedEventIndex(int index) {
    selected_event_index_ = index;
    saved_selection_state_.reset();
  }
  void ClearCounterSelection(bool clear_saved = true) {
    selected_group_index_ = -1;
    selected_counter_index_ = -1;
    selected_counter_bundle_ = -1;
    if (clear_saved) {
      ++counter_selection_generation_;
      saved_counter_selection_.reset();
    }
  }
  void CaptureSelectionStateIfNeeded();

  void NavigateToSearchResult(const SearchResult& result);
  // Monotonically expands leaf flame groups in `data` to at least their
  // previously observed level counts (capped at `kMaxTimelineLevels`), clears
  // `is_empty` on previously observed leaf groups and their non-empty
  // ancestors, updates ancestor `level_count`s, and remaps `entry_levels`,
  // `level_offsets`, and flow lines.
  // Precondition: `data.groups` is in DFS pre-order and
  // `NormalizeGroupHierarchyMetadata()` has already run.
  // Returns a per-old-level non-decreasing shift vector (or empty if no
  // existing levels shifted).
  std::vector<int> ApplyMonotonicGroupHeights(FlameChartTimelineData& data);
  // Remaps `level_mip_pyramids` and `process_utilization_pyramids` in
  // `saved_full_overview_` after `ApplyMonotonicGroupHeights()` shifts levels
  // by `level_shift`.
  void RemapSavedOverviewPyramids(absl::Span<const int> level_shift);
  // Returns the index of `group` in `timeline_data_.groups` if it is a concrete
  // visible group, or -1 for virtual headers, out-of-range pointers, or
  // invisible groups.
  int VisibleGroupIndex(const Group* group) const;
  // Finds the index of a visible group matching `target_key`, `type`, and
  // `is_async`. When `track_id` is provided, prefers an exact `(pid, tid)`
  // match for sync tracks or `pid` match for async tracks (since async tracks
  // use synthetic or varying thread IDs), falling back to a matching group with
  // unset `(pid == 0 && tid == 0)` for synthetic fixtures. Returns -1 if none.
  int FindVisibleGroupIndex(const GroupKey& target_key, Group::Type type,
                            bool is_async,
                            std::optional<std::pair<ProcessId, ThreadId>>
                                track_id = std::nullopt) const;
  // Captures the topmost concrete visible track and local pixel scroll offset
  // prior to a layout rebuild so `RestoreScrollAnchor()` can compensate
  // `last_scroll_y_`. Returns `std::nullopt` when no concrete anchor is in
  // view.
  std::optional<ScrollAnchor> CaptureScrollAnchor() const {
    return CaptureScrollAnchor(last_scroll_y_);
  }
  // Like `CaptureScrollAnchor()`, for the tracks scrolled to `scroll_y`.
  std::optional<ScrollAnchor> CaptureScrollAnchor(Pixel scroll_y) const;
  // Restores `last_scroll_y_` after a layout rebuild using a 4-tier fallback:
  // exact track key (or visible alternate single/multi TEC layout key), parent
  // or grandparent track key, nearest preceding visible track, or clamped
  // scroll offset.
  void RestoreScrollAnchor(const std::optional<ScrollAnchor>& anchor);
  // Returns whether `last_scroll_y_` has drifted from `restored_view_scroll_y_`
  // beyond sub-pixel ImGui rounding tolerance.
  bool HasScrolledFromRestoredView() const;
  // Returns whether a pending history view restore still applies to `range`
  // without the user having scrolled away.
  bool IsPendingHistoryScrollUnscrolled(const TimeRange& range) const;
  // Clears `pending_history_scroll_view_` if the scroll restore has settled and
  // the user has scrolled away from the restored position.
  void ClearPendingHistoryScrollIfScrolled();
  // Reapplies `pending_history_scroll_view_` across a data reload when it still
  // applies, or clears it and falls back to `fallback_anchor`.
  void RestoreScrollAnchorForReload(
      const std::optional<ScrollAnchor>& fallback_anchor);

  // Returns whether any canvas, minimap, or track-reorder drag is active.
  bool IsAnyDragActive() const {
    return is_dragging_ || minimap_dragging_ || is_dragging_track();
  }

  enum class PendingRevealCancelMode {
    kAlways,
    kIfTargetLeavesRange,
  };
  // Applies a user-initiated viewport change, canceling any pending deferred
  // counter reveal according to `cancel_mode` so a later fetch does not jump
  // back to it.
  void ApplyUserVisibleRange(
      const TimeRange& range, bool animate,
      PendingRevealCancelMode cancel_mode = PendingRevealCancelMode::kAlways);

  // Applies snapping to selected time ranges for the given range.
  void ApplySnapping(TimeRange& range);

  // Finds the nearest event edge to a given time across all tracks.
  void FindNearestEventEdge(Microseconds time, Microseconds threshold,
                            Microseconds& best_diff, Microseconds& snapped_time,
                            bool& snapped) const;

  // Emits an event selected event to JS side.
  void EmitEventSelected(int event_index);
  // Emits resolved HLO operand and consumer names for the selected event.
  void EmitSelectedEventDependencies();
  EventData CreateBaseEventData(int event_index, bool is_hover = false) const;
  // Emits an event hovered event to JS side.
  void EmitEventHovered(int event_index, float mouse_x, float mouse_y);
  // Populates schedule context (totalBundles, bundleCounts, regions,
  // utilization, regionDepth) on `event_data` when `event_tooltip_enabled_` is
  // false.
  void PopulateEventSelectedScheduleDetails(int event_index,
                                            EventData& event_data) const;
  void PopulateCounterSelectedScheduleDetails(int group_index,
                                              size_t counter_index,
                                              Microseconds clicked_bundle,
                                              EventData& event_data) const;
  void PopulateEventHoveredScheduleDetails(int event_index,
                                           EventData& event_data) const;
  void PopulateMultiSelectionScheduleDetails(Microseconds selection_start_us,
                                             Microseconds selection_extent_us,
                                             EventData& event_data) const;
  void PopulateHoverScheduleDetails(int group_index, int event_index,
                                    EventData& event_data) const;
  // Populates schedule context at a discrete VLIW instruction bundle index on
  // the timeline x-axis (e.g. when hovering a counter or process track).
  void PopulateBundleScheduleDetails(Microseconds bundle,
                                     EventData& event_data) const;
  void PopulateBundleEvents(Microseconds bundle, int selected_event_index,
                            EventData& event_data) const;
  void PopulateSelectedScheduleDetails(int group_index, int event_index,
                                       EventData& event_data) const;
  void SyncMinimapState();
  void PopulateMinimapScheduleSummary(Microseconds data_start,
                                      Microseconds data_end,
                                      EventData& payload) const;
  Microseconds GetScheduleEndBundle() const;
  // Emits viewport changed event to JS side.
  void EmitViewportChanged(const TimeRange& range);
  // Emits mouse mode changed event to JS side.
  void EmitMouseModeChanged();
  void ShowNavigationWarningNotification(absl::string_view message);

 private:
  // The number of views that `view_history_` keeps.
  static constexpr size_t kMaxVisitedViews = 50;

  // Returns true while the trace is still undergoing initial incremental load.
  bool IsLoadingTrace() const {
    return is_incremental_loading_ && !is_refetch_in_flight_;
  }
  // Returns true when `range` has finite bounds and a strictly positive span.
  static bool IsValidViewRange(const TimeRange& range);
  // Returns true when `a` and `b` represent the same view within sub-pixel
  // convergence tolerance.
  static bool AreViewRangesClose(const TimeRange& a, const TimeRange& b);
  // A view that the user visited.
  struct VisitedView {
    // The visible time range.
    TimeRange range;
    // The vertical scroll offset of the tracks, and the track that was at the
    // top of them. Showing the view again scrolls to that track, wherever it
    // is by then, or to the offset if there was no such track.
    Pixel scroll_y = 0.0f;
    std::optional<ScrollAnchor> scroll_anchor;
  };

  // Records `observed_view_` with the current scroll position if the user
  // stayed on it long enough and it has not already been flushed.
  void FlushObservedViewIfSettled();
  // Adds the view that the user leaves to `view_history_` if the user
  // stayed on it long enough. Called once per frame.
  void UpdateViewHistory();
  // Makes the view that shows `range`, with the tracks scrolled to `scroll_y`,
  // the current view of `view_history_`. If the current view shows `range`
  // already, only its scroll position changes. Ignores a range that shows
  // nothing.
  void VisitView(const TimeRange& range, Pixel scroll_y);
  // Shows `view`, which is the current view of `view_history_`. Passed by value
  // so re-entrant `view_history_changed` listeners cannot dangle the entry.
  void ShowVisitedView(VisitedView view);
  // Whether the screen shows a view other than the current view of
  // `view_history_`. Going back or forward then adds the view on screen to
  // the history first.
  bool IsAwayFromCurrentVisitedView() const;
  // Emits `kViewHistoryChanged` if `CanGoToPreviousView()` or
  // `CanGoToNextView()` has changed since the last event. Called once per
  // frame.
  void ReportViewHistoryChanges();

  // Draws the timeline ruler UI (background, horizontal line, labels, ticks).
  void DrawRulerUI(const TickInfo& info, Pixel timeline_width);

  // Draws a section header row (All, Pinned, or Hidden) in the timeline.
  // Clicking the row toggles the section, except on the trailing
  // Collapse/Expand All button which has its own hit target. Returns true if a
  // layout update is needed.
  bool DrawHeaderRow(const Group* group_ptr,
                     const ImVec2& tracks_start_screen_pos, Pixel group_top,
                     Pixel group_bottom);

  // Applies a Collapse/Expand All click on `header_group`, setting all
  // expandable process tracks in the section to `target_expanded`. Expands the
  // section header when `target_expanded` is true, and folds the Pinned and
  // Hidden section headers on collapse while keeping All visible.
  void HandleCollapseExpandAllClick(const Group* header_group, int header_id,
                                    bool target_expanded,
                                    bool& section_expanded);

  // Returns the index of `group` in `role_headers_`, or -1 if it is not a role
  // section header.
  int RoleHeaderIndex(const Group* group) const;

  // Appends the processes in `all_groups` (with their child tracks) to
  // `flattened_groups_` under one role section header per role, in the order
  // the roles first appear. Processes without a role go to an "Other" section.
  void AppendRoleSections(absl::Span<const Group* const> all_groups);

  // Pins the processes that the backend asks to pin, unless the user unpinned
  // them.
  void ApplyHtvAutoPins(const FlameChartTimelineData& data);

  // Draws the "Not loaded" prompt of a track with deferred events over its
  // canvas row [`min`, `max`), and requests the events when it is clicked.
  void DrawDeferredTrackPrompt(int group_index, const ImVec2& min,
                               const ImVec2& max, bool hovered);

  // Copies a track's name to the clipboard and shows the copy notification.
  void CopyTrackName(int group_index);

  bool IsGroupPinned(int group_index) const {
    return group_index >= 0 &&
           static_cast<size_t>(group_index) < group_is_pinned_.size() &&
           group_is_pinned_[group_index];
  }
  bool IsLevelPinned(int level) const {
    return level >= 0 && static_cast<size_t>(level) < level_is_pinned_.size() &&
           level_is_pinned_[level];
  }
  Pixel PinnedSectionHeight() const {
    return (track_management_enabled_ && pinned_processes_count_ > 0)
               ? std::max(0.0f, header_all_offset_ - header_pinned_offset_)
               : 0.0f;
  }
  bool CanStickPinnedSection(Pixel window_height) const {
    const Pixel height = PinnedSectionHeight();
    return height > 0.0f && window_height > 0.0f &&
           height <= window_height * kMaxStickyPinnedViewportRatio;
  }
  Pixel ComputeStickyOffset(Pixel scroll_y, Pixel window_height) const {
    return (CanStickPinnedSection(window_height) &&
            scroll_y > header_pinned_offset_)
               ? (scroll_y - header_pinned_offset_)
               : 0.0f;
  }
  // Height of the band at the top of the tracks viewport that the sticky Pinned
  // section occupies, or 0 while the section scrolls with the other tracks.
  Pixel StickyBandHeight() const {
    return sticky_offset_ > 0.0f ? PinnedSectionHeight() : 0.0f;
  }
  // Screen Y of the bottom edge of the sticky band, or of the ruler while the
  // Pinned section is not sticky.
  Pixel StickyBandBottom() const {
    return ruler_screen_y_ + kRulerHeight + StickyBandHeight();
  }
  // Offset of a group from its position in the scrolled layout.
  Pixel GroupStickyOffset(int group_index) const {
    return IsGroupPinned(group_index) ? sticky_offset_ : 0.0f;
  }
  // Screen Y of the center of a level's row in a track area starting at
  // `tracks_y`.
  Pixel LevelScreenY(int level, Pixel tracks_y) const {
    return tracks_y + visible_level_offsets_[level] +
           (IsLevelPinned(level) ? sticky_offset_ : 0.0f);
  }
  // Whether an `All`-section level's row centered at `screen_y` is scrolled
  // underneath the sticky band. Rows in the `Hidden` section sit above
  // `header_all_offset_` and exit upward at the ruler instead.
  bool IsLevelUnderStickyBand(int level, Pixel screen_y) const {
    return sticky_offset_ > 0.0f && !IsLevelPinned(level) && level >= 0 &&
           static_cast<size_t>(level) < visible_level_offsets_.size() &&
           visible_level_offsets_[level] >= header_all_offset_ &&
           screen_y < StickyBandBottom();
  }
  // Limits `selection_rect` to the part in which the rows of a group are on
  // screen: the sticky band for pinned groups, the area below it for others.
  // Returns nullopt if there is none.
  std::optional<ImRect> VisibleSelectionRect(
      int group_index, const ImRect& selection_rect) const;
  // Draws the rows `flattened_groups_[begin, end)` that intersect the vertical
  // span [view_top, view_top + view_height) of the track area. Returns true if
  // the layout changed.
  bool DrawTrackRows(size_t begin, size_t end, const ImVec2& tracks_start_pos,
                     const ImVec2& tracks_start_screen_pos,
                     Pixel content_region_avail_width,
                     double px_per_time_unit_val, Pixel view_top,
                     Pixel view_height);
  struct StickyTrackRowsResult {
    bool layout_changed = false;
    bool pinned_section_toggled = false;
  };
  // Draws the Pinned section docked at the top of the viewport and the tracks
  // that scroll underneath it.
  StickyTrackRowsResult DrawStickyTrackRows(const ImVec2& tracks_start_pos,
                                            Pixel content_region_avail_width,
                                            double px_per_time_unit_val,
                                            Pixel scroll_y,
                                            Pixel window_height);
  // Keeps the rows of the sticky Pinned section in place after one of them was
  // toggled and the section became too tall to stay sticky.
  void UnstickPinnedSectionIfTooTall();

  // --- Motion -------------------------------------------------------------
  // Returns true if the group's row should be drawn: it is visible, or it is
  // folding away / sliding in as part of a layout transition.
  bool IsGroupDrawn(int group_index) const;
  // Returns the height to draw a row's events at: `full_height`, or less while
  // the row is opening or folding during a layout transition.
  Pixel AnimatedRowHeight(int group_index, Pixel full_height) const;
  // Prepares the motion for an expand / collapse toggle of the row identified
  // by `chevron_key` (a group index, or a virtual header id) whose expanded
  // state is about to flip from `was_expanded`: the next layout update is
  // animated and the chevron starts rotating.
  void BeginExpandToggleMotion(int chevron_key, bool was_expanded);
  // Returns the chevron "openness" of a row in [0, 1] (0 = collapsed, pointing
  // right; 1 = expanded, pointing down), advancing its rotation if animating.
  // Call at most once per row per frame.
  float ChevronOpenness(int chevron_key, bool expanded);
  // Returns the hover emphasis of the item `id` in [0, 1], fading it in and out
  // instead of snapping. Call at most once per item per frame.
  float HoverFade(ImGuiID id, bool hovered);
  // Advances the layout transition by `delta_time` seconds, writing the
  // interpolated offsets and heights into the live layout vectors.
  void AdvanceLayoutTransition(float delta_time);
  // Snaps the layout transition to its end state.
  void FinishLayoutTransition();
  // Stores a newly computed layout, animating to it if a toggle requested it.
  void ApplyLayout(const FlameChartTimelineData& data,
                   std::vector<Pixel> group_offsets,
                   std::vector<Pixel> group_heights,
                   std::vector<Pixel> level_offsets,
                   const std::vector<bool>& group_visible,
                   const Pixel (&from_header_offsets)[3]);
  // Turns the rows entering or leaving in a layout transition into an
  // accordion: instead of being squashed, they keep their height and slide in
  // from / out under the row above them, behind a moving clip edge.
  void SetUpAccordionRuns(const FlameChartTimelineData& data,
                          const std::vector<bool>& was_drawn,
                          const std::vector<bool>& was_visible,
                          const std::vector<bool>& will_be_visible);
  // Returns the screen-space top clip edge of a row sliding in or out during a
  // layout transition, or nullopt if the row is not clipped.
  std::optional<Pixel> AccordionClipTop(int group_index) const;

  // Returns the accent color of a track (used by collapsed-track cues): the
  // dominant event color for flame tracks, the chart color for process and
  // counter tracks, or a neutral color for tracks without events.
  ImU32 GetGroupAccentColor(int group_index) const;

  // Returns the theme-adapted colors of a counter track of the static kernel
  // schedule (see GetKernelCounterTrackBaseColor), or nullptr if the track is
  // drawn in the default counter color: on a time axis (the Trace Viewer) and
  // for tracks that are not counters. The colors are valid until the next
  // RebuildCounterTrackColorsIfNeeded() call.
  const CounterTrackColors* GetCounterTrackColors(int group_index) const;

  // Recomputes `counter_track_colors_` if the data, the palette or the x-axis
  // unit changed since they were last computed.
  void RebuildCounterTrackColorsIfNeeded();

  enum class ColorRecolorScope {
    kAllTracks,
    kXlaOpsOnly,
  };

  // Updates entry, group accent, and MIP tile colors after a palette change
  // without uploading GPU flame instances or discarding pre-compaction MIP or
  // utilization pyramids.
  void RecolorMipAndEntryColorsOnPaletteChange();

  // Recolors `saved_full_overview_` in place if its cached palette version is
  // stale, marking its cached GPU flame instances dirty for upload on restore.
  // Returns the scope recolored, or `std::nullopt` if already up to date.
  std::optional<ColorRecolorScope> RecolorSavedFullOverviewIfNeeded();

  // Rebuilds or recolors `saved_full_overview_->level_mip_pyramids` against
  // the refreshed `saved_full_overview_->entry_colors` and current palette.
  void RecolorSavedFullOverviewPyramids(ColorRecolorScope scope);

  // Borrows overview MIP pyramids (and accent colors for unloaded tracks) from
  // `saved_full_overview_` when track filtering skips non-active flame groups.
  void BorrowOverviewMipPyramids(
      ColorRecolorScope scope = ColorRecolorScope::kAllTracks);

  // Updates entry, group accent, MIP tile, and GPU flame colors after a palette
  // change without discarding pre-compaction MIP or utilization pyramids.
  void RefreshMipAndEntryColorsOnPaletteChange();

  // Draws a standard track row in the timeline: the row background, the label
  // (chevron, name, subtitle and count chip) and the events.
  // Returns true if layout update is needed.
  bool DrawTrackRow(int group_index, const ImVec2& tracks_start_pos,
                    const ImVec2& tracks_start_screen_pos,
                    Pixel content_region_avail_width,
                    double px_per_time_unit_val, Pixel scroll_y,
                    Pixel window_height);

  // Handles clicking on the timeline area of a process track header to
  // expand/collapse. Returns true if layout update is needed.
  bool HandleProcessTrackHeaderClick(int group_index, Group& group,
                                     const ImVec2& tracks_start_screen_pos,
                                     Pixel content_region_avail_width);

  // Consumes a left-button click release on a track row, flushing any cleared
  // multi-selection metrics and marking `event_clicked_this_frame_`.
  bool ConsumeTrackClick();

  // Saves the current expansion states of the groups at `group_indices`, which
  // the user just expanded or collapsed, and reports them to
  // `expanded_states_changed_callback_`.
  void SaveExpandedStates(absl::Span<const int> group_indices);

  // --- Track reordering ----------------------------------------------------
  // Recomputes `group_reorderable_` from the sections of `flattened_groups_`,
  // which must be built from `data`.
  void UpdateReorderableGroups(const FlameChartTimelineData& data);
  // Returns the indices of `groups` in display order: with `track_order_`
  // applied if track reordering is enabled, and in their natural order
  // otherwise.
  std::vector<int> GetTrackDisplayOrder(absl::Span<const Group> groups) const;
  // Returns the indices of `timeline_data_.groups` in the top-to-bottom order
  // they appear on the canvas: in display order and, when track management is
  // enabled, with the pinned processes first, then the remaining visible ones,
  // and then the hidden ones.
  std::vector<int> GetCanvasGroupOrder() const;
  // Updates everything that depends on the track order after it changed: ends
  // any track drag, updates the layout (sliding the tracks to their new places
  // if `animate`) and the minimap, and requests a redraw.
  void ApplyTrackOrderChange(bool animate = false);
  // Invokes `track_order_changed_callback_`, if set.
  void NotifyTrackOrderChanged();
  // Returns true if the track at `group_index` is being dragged.
  bool IsTrackDragSource(int group_index) const {
    return track_drag_.has_value() && track_drag_->source == group_index;
  }
  // Returns true if the group's drag handle is enabled: track reordering is on
  // and the group has a sibling in its section that it can be moved around.
  bool IsGroupReorderable(int group_index) const;
  // Returns whether this row shows Pin and Hide.
  bool HasTrackManagementButtons(int group_index) const;
  // Returns true if the group reserves and draws a drag handle: either it is
  // reorderable, or it is a process row while track management is enabled (so
  // Pin and Hide stay aligned when a section contains a single process).
  bool ShouldShowTrackReorderHandle(int group_index) const;
  // Returns the number of icon buttons at the right of a group's label: the
  // pin and hide buttons of processes, and the drag handle.
  int TrailingButtonCount(int group_index) const;
  // Draws the drag handle of a track row, `row_height` tall, with the cursor at
  // its top-left, and starts a drag once the pointer drags it.
  void DrawTrackReorderHandle(int group_index, Pixel row_height);
  // Starts dragging the track at `group_index` by the handle `handle_id`.
  void BeginTrackDrag(int group_index, ImGuiID handle_id);
  // Advances an in-progress track drag: auto-scrolls, updates and draws the
  // drop position, and drops the track when the mouse button is released (or
  // cancels the drag on Escape, or when the mouse state was cleared without a
  // release, e.g. on window blur). Must be called inside the tracks child
  // window after the track rows are drawn. Returns true if the order changed
  // and the layout needs an update.
  bool UpdateTrackDrag(const ImVec2& tracks_start_screen_pos,
                       Pixel content_region_avail_width);
  // Scrolls the tracks while the dragged track is near an edge of them.
  void AutoScrollTrackDrag();
  // Returns the drop slot (see TrackDrag::drop_slot) for a pointer at
  // `pointer_y`, in tracks content coordinates.
  int ComputeTrackDropSlot(Pixel pointer_y) const;
  // Returns the top and bottom of the rows of a sibling's subtree that are
  // drawn, in tracks content coordinates.
  TrackDrag::Extent GetSiblingExtent(const TrackDrag::Sibling& sibling) const;
  // Draws the line that shows where the dragged track would be dropped.
  void DrawTrackDropIndicator(const ImVec2& tracks_start_screen_pos,
                              Pixel content_region_avail_width);
  // Moves the dragged track to its drop slot. Returns true if the order
  // changed.
  bool DropDraggedTrack();
  // Ends an in-progress track drag without moving the track.
  void CancelTrackDrag();
  // Draws vertical grid lines across the background of the tracks.
  // `viewport_bottom` is the y-coordinate of the bottom of the viewport, used
  // to draw vertical grid lines across the tracks.
  void DrawVerticalGridLines(const TickInfo& info, Pixel timeline_width,
                             Pixel viewport_bottom);

  void DrawEventName(absl::string_view event_name, const EventRect& rect,
                     ImDrawList* absl_nonnull draw_list,
                     ImU32 text_color) const;
  void DrawEventTextOnly(int event_index, const EventRect& rect,
                         ImDrawList* absl_nonnull draw_list,
                         const Group* group = nullptr) const;

  void DrawCounterTooltip(int group_index, const CounterData& counter_data,
                          double px_per_time_unit_val, const ImVec2& pos,
                          Pixel height, float y_ratio, ImDrawList* draw_list);

  void DrawCounterTrack(int group_index, const CounterData& counter_data,
                        double px_per_time_unit_val, const ImVec2& pos,
                        Pixel height);

  // Draws the bars of a counter track whose values are not all the same: the
  // bar of each sample until the next sample, and the bar of the last sample
  // from `x_last` until `x_hold_end`. `y_ratio` is the height of a bar per
  // unit of value. Without `colors`, the bars are in the default counter color.
  void DrawCounterBars(const CounterData& counter_data,
                       double px_per_time_unit_val, const ImVec2& pos,
                       Pixel height, float y_ratio,
                       const CounterTrackColors* absl_nullable colors,
                       Pixel x_last, Pixel x_hold_end,
                       ImDrawList* absl_nonnull draw_list) const;

  // Returns the screen X at which the bar of the last sample of a counter
  // track ends, given the screen X `x_last` of that sample. A counter holds its
  // value until its next sample, and every sample up to `LoadedDataEnd()` is
  // known, so the bar ends there. It is at least 1px wide.
  Pixel CounterLastBarEndX(Pixel x_last, const ImVec2& pos,
                           double px_per_time_unit_val) const;

  void DrawGroupPreview(int group_index, double px_per_time_unit_val);
  void DrawFlameGroupPreview(int start_level, int end_level,
                             double px_per_time_unit_val, const ImVec2& pos,
                             Pixel group_height, ImDrawList* draw_list);
  void DrawUtilizationAreaChart(int group_index, int start_level, int end_level,
                                double px_per_time_unit_val, const ImVec2& pos,
                                Pixel group_height, ImDrawList* draw_list);
  void AccumulateClippedRangeOccupancy(Pixel x_start, Pixel x_end,
                                       float density, int num_bins);
  bool TryAccumulateProcessUtilization(int start_level, int end_level,
                                       double px_per_time_unit_val,
                                       int num_bins);
  struct LevelUtilizationMipSelection {
    int selected_mip = -1;
    std::optional<size_t> first_visible_index;
  };
  LevelUtilizationMipSelection SelectLevelUtilizationMip(
      int level, const LevelMipPyramid& pyramid, LevelEventsView events,
      Microseconds visible_start, Microseconds visible_end,
      Microseconds max_bin_width_us) const;
  void AccumulateLevelUtilization(int level, double px_per_time_unit_val,
                                  int num_bins);

  // Draws a single flow line.
  void DrawSingleFlow(const FlowLine& flow, Pixel timeline_x_start,
                      Pixel timeline_width, Pixel timeline_y_start,
                      double px_per_time, ImDrawList* draw_list);

  // Draws flow lines connecting events. Each flow line is rendered as a Bezier
  // curve connecting a start point (time and level) to an end point (time and
  // level).
  void DrawFlows(Pixel timeline_width, Pixel timeline_y_start);

  // Draws the arrow from `from_event` to `to_event` along the route from
  // RouteDependencyArrow: out of the row, along a lane, and into the other bar,
  // with an arrowhead where there is room for one. `slot` is the arrow's index
  // on its side of the selected event.
  void DrawDependencyArrow(int from_event, int to_event, ImU32 color, int slot,
                           Pixel timeline_x_start, Pixel timeline_y_start,
                           double px_per_time, ImDrawList* draw_list);

  // Draws arrows from the resolved HLO operands of the selected event to it,
  // and from it to its resolved consumers (see SetSelectedEventDependencies).
  // At most kMaxHloDependencyArrowsPerSide are drawn on each side.
  void DrawDependencyArrows(Pixel timeline_width, Pixel timeline_y_start);

  // Draws a range's label and duration, or just its close button if too narrow.
  void DrawSelectedTimeRangePill(const TimeRange& range,
                                 const ImRect& visible_range_rect,
                                 const ImRect& full_range_rect,
                                 bool show_delete_button,
                                 std::optional<size_t> range_index);
  // Draws a single selected time range.
  // The `show_delete_button` will be false for the currently selected time
  // time range.
  void DrawSelectedTimeRange(const TimeRange& range, Pixel timeline_width,
                             double px_per_time_unit_val,
                             bool show_delete_button = true,
                             std::optional<size_t> range_index = std::nullopt);

  // Draws all the selected time ranges, including the current selected range.
  void DrawSelectedTimeRanges(Pixel timeline_width,
                              double px_per_time_unit_val);

  // Handles keyboard input for panning and zooming.
  // Returns true if any interaction occurred.
  bool HandleKeyboard();

  // Handles mouse wheel input for scrolling.
  // Returns true if any interaction occurred.
  bool HandleWheel();

  // Processes any pending vertical scroll request to reveal a specific event.
  void ProcessPendingScroll();

  // Handles deselection of events when clicking on an empty area.
  void HandleEventDeselection();

  // Updates the search results based on the current search query.
  void RecomputeSearchResults();
  // Appends a local `SearchResult` for `index` and marks it in
  // `matching_event_indices_`.
  void AppendLocalSearchResult(int index, int level, const Group* group,
                               absl::string_view name);
  // Scans loaded events matching `search_query_` (hoisting group lookup
  // per level on contiguous layouts) and appends them via
  // `AppendLocalSearchResult()`. When `skip_prefix_matches` is true, skips
  // events already in `matching_event_indices_` or case-sensitive prefix
  // matches handled by backend prefix search.
  void ScanLocalSearchResults(bool skip_prefix_matches);

  // Handles mouse input for creating curtains.
  // Returns true if any interaction occurred.
  // Handles mouse hover, drag, and release. When a new left-button press lands
  // over the timeline, writes the timeline's x origin into
  // `pending_press_origin_x` so `Draw()` can start the interaction after the
  // overlay has had a chance to handle close-button presses.
  bool HandleMouse(std::optional<Pixel>& pending_press_origin_x);

  void HandleMouseDown(Pixel timeline_origin_x);
  void HandleMouseDrag(Pixel timeline_origin_x);
  void HandleMouseRelease();
  void CancelActiveMouseInteraction();
  // Returns whether the left mouse button has moved past the click distance
  // since it was pressed.
  bool HasMovedBeyondClickDistance() const;

  // Returns whether releasing the left mouse button now would end a click on
  // the timeline rather than a drag: no close button, overlay pill, or label
  // resizer took the press, and the pointer has stayed within the click
  // distance of where the button was pressed (if that position was recorded).
  bool IsReleaseAClick() const;

  // Helper to handle selection or time range addition upon mouse release.
  // Returns true if a selection was made or a time range was added.
  bool HandleSelectionOrTimeRangeAddition(bool cleared_multi_selection);

  // Internal storage for canvas overlay labels, pairing each caller-provided
  // label with its pre-normalized display prefix.
  struct StoredLabeledTimeRange {
    TimeRange range;
    std::string label;
    std::string display_label;
  };
  struct StoredLabeledBookmark {
    Microseconds time = 0.0;
    std::string label;
    std::string display_label;
  };

  // Layout geometry for an overlay pill (time range or bookmark) anchored at
  // `[pill_rect.Min.y, pill_rect.Max.y]`.
  struct OverlayPillLayout {
    ImRect pill_rect;
    ImVec2 text_pos;
    ImVec2 close_button_pos;
  };

  // Snapshot of selected time ranges and their canvas labels for undo/redo.
  struct TimeRangeUndoState {
    std::vector<TimeRange> ranges;
    std::vector<StoredLabeledTimeRange> labels;
  };

  // Helpers that mutate `selected_time_ranges_` in response to user actions.
  bool CancelTimeRangeResize();
  bool StepTimeRangeHistory(std::deque<TimeRangeUndoState>& from_stack,
                            std::deque<TimeRangeUndoState>& to_stack);
  // Reconcile labels per range so newer label edits on unrelated ranges are
  // preserved while resized ranges migrate and restored ranges recover labels.
  void ReconcileTimeRangeLabels(
      const TimeRangeUndoState& previous,
      std::vector<StoredLabeledTimeRange> restored_labels,
      const std::optional<std::pair<TimeRange, TimeRange>>& resized_range);
  void RecordTimeRangeUndoState();
  void RecordTimeRangeUndoState(
      std::vector<TimeRange> previous_ranges,
      std::vector<StoredLabeledTimeRange> previous_labels);
  void AppendSelectedTimeRange(const TimeRange& range);
  bool RemoveSelectedTimeRange(const TimeRange& range);
  void ToggleSelectedTimeRange(const TimeRange& range);
  void ClearSelectedTimeRanges();
  static bool AreOverlayRangesClose(const TimeRange& a, const TimeRange& b);
  static bool AreOverlayTimesClose(Microseconds a, Microseconds b);
  const StoredLabeledTimeRange* FindLabeledTimeRange(
      const TimeRange& range) const;
  const StoredLabeledBookmark* FindLabeledBookmark(Microseconds time) const;
  void PruneSelectedTimeRangeLabelsFor(const TimeRange& removed_range);
  void PruneBookmarkLabelsFor(Microseconds removed_time);
  absl::string_view GetSelectedTimeRangeDisplayLabel(
      const TimeRange& range) const;
  absl::string_view GetBookmarkDisplayLabel(Microseconds time) const;
  OverlayPillLayout ComputeOverlayPillLayout(Pixel pill_left, Pixel pill_y,
                                             const ImVec2& text_size,
                                             bool has_close_button) const;
  void DrawOverlayPillBox(
      ImDrawList* draw_list, const OverlayPillLayout& layout,
      absl::string_view text, ImU32 fill_color, ImU32 text_color,
      std::optional<ImU32> border_color = std::nullopt) const;
  // Returns the first non-overlapping row's Y, falling back to the fourth row.
  // Reserves the pill's rectangle until Draw clears the list next frame.
  Pixel ResolveOverlayPillY(Pixel base_y, Pixel pill_left, Pixel pill_w,
                            Pixel pill_h);
  void ExpandGroupAndAncestors(int group_index);
  void EmitCounterSampleSelected(int group_index, size_t sample_index,
                                 const CounterData& data, double val,
                                 std::optional<int64_t> bundle = std::nullopt);
  bool RevealCounterSampleInternal(absl::string_view name, Microseconds time_us,
                                   std::optional<ProcessId> pid,
                                   bool allow_defer);
  int FindCounterGroupIndex(absl::string_view name,
                            std::optional<ProcessId> pid) const;
  struct PendingCounterReveal;
  void RestoreSavedCounterSelection(const PendingCounterReveal& saved);
  void MaybeResolvePendingCounterReveal();

  // Notifies JS hosts (such as the Annotations panel) of user-driven edits to
  // `selected_time_ranges_` or `bookmarks_` (add, remove, clear, undo, redo,
  // and edge-resize commit). Programmatic dataset resets (`ResetForNewDataset`)
  // and test-only/restoration helpers (`AddSelectedTimeRange`) intentionally
  // skip these notifications so switching datasets or restoring state is not
  // echoed back as a user edit. When `resized_range` is set (old -> new bounds
  // from an edge-resize commit), the payload includes `resizedRange` so hosts
  // can update an existing noted range in place even across edge crossovers.
  void EmitSelectedTimeRangesChanged(
      std::optional<std::pair<TimeRange, TimeRange>> resized_range =
          std::nullopt) const;
  void EmitBookmarksChanged() const;

  enum class SelectionPanelKind : uint8_t {
    kNone,
    kNonTimeRange,
    kTimeRange,
  };
  void SetSelectionPanelState(SelectionPanelKind kind,
                              std::optional<TimeRange> range = std::nullopt) {
    selection_panel_kind_ = kind;
    emitted_time_range_selection_ = range;
  }
  void EmitEventsSelectedForTimeRange(const TimeRange& range);
  void SyncTimeRangeSelectionPanel(
      std::optional<TimeRange> target_range = std::nullopt);

  // Computes the bounding time range of the active selection, handling either
  // multiple selection (via selected_event_indices_) or single selection
  // (via selected_event_index_). Returns std::nullopt if no event is selected,
  // even if counter samples are.
  // `fallback_duration` is used for events without a positive duration. By
  // default it makes the range wide enough to see.
  std::optional<TimeRange> GetSelectionTimeRange(
      Microseconds fallback_duration = kMinVisibleEventDuration) const;
  // Computes the exact bounding time range of the active selection, including
  // counter samples, using `ClampNonNegativeDuration()` without
  // minimum-duration padding, for metrics emission. Returns std::nullopt if
  // nothing is selected.
  std::optional<TimeRange> GetSelectionMetricsTimeRange() const;

  // Returns a JSON array with the statistics of the selected events per event
  // name, in order of decreasing total duration.
  std::string BuildSelectionMetricsJson() const;

  // Adds an event to the multi-selection or removes it. An event that is
  // selected on its own becomes a part of the multi-selection first.
  void ToggleEventInMultiSelection(int event_index);
  // A completed click on an event without modifier keys.
  struct EventClick {
    int event_index = -1;
    absl::Time press_time;
    ImVec2 press_pos;
  };
  // Handles the end of the click on `plain_clicked_event_index_`, if any:
  // selects the same-named events if it completes a double click.
  void HandlePlainEventClick();
  // Selects the events of an event's track that have the same name and
  // intersect the visible range.
  void SelectSameNamedEventsInView(int event_index);
  // Returns the position in a level's `events` from which on events can reach
  // into the visible range, without building the level's MIP pyramid.
  size_t FindFirstEventInView(int level, LevelEventsView events) const;
  // Notifies the listener that there is no single selected event anymore.
  void EmitEventDeselected();

  void FindSelectedEvents(const ImRect& selection_rect);
  // The payload describes the selection as covering `selection_range` or, by
  // default, the time range of the current box selection.
  void CalculateAndEmitMetrics(
      const std::optional<TimeRange>& selection_range = std::nullopt);
  void DrawSelectionRectangle();

  // Draws a notification toast at the bottom of the timeline.
  void DrawToast(absl::string_view message, float& timer, float base_y_offset);

  // Draws all the bookmarks as vertical lines.
  void DrawBookmarks(Pixel timeline_width, double px_per_time_unit_val);

  // A target of the temporary highlight and the event that it identifies.
  struct TemporaryHighlight {
    TemporaryHighlightTarget target;
    // The index of the event, or -1 if `target` is not an event target or if
    // not exactly one loaded event matched it.
    int event_index = -1;
    // The value of `data_epoch_` when `event_index` was looked up, if it was.
    std::optional<uint64_t> data_epoch;
  };

  // Replaces the temporary highlight by the event at `event_index`. Clears it
  // and returns false if there is no such event.
  bool SetTemporaryHighlightEvent(int event_index);
  // Returns the index of the event of `highlight`, or -1 if it has none. Looks
  // the event up again if the timeline data changed since it was last looked
  // up, and only then.
  int FindTemporaryHighlightEvent(TemporaryHighlight& highlight);
  // Draws the temporary highlight over the tracks.
  void DrawTemporaryHighlight(Pixel timeline_width, Pixel timeline_y_start);

  // Draws a close (x) button visual without side effects.
  void DrawCloseButtonVisual(ImDrawList* draw_list, const ImVec2& button_pos,
                             ImU32 bg_color, ImU32 hover_color,
                             bool hovered) const;

  // Resolves hover cursor, unified pill+close-button drawing, and
  // press-then-release pill label clicks in reverse draw order across all
  // rendered overlay pills.
  void ProcessOverlayPillInteractions();
  // Returns whether the mouse currently hovers any rendered overlay pill from
  // the previous frame (used to suppress underlying track hover/tooltips).
  bool IsPointerOverOverlayPill() const;
  // Returns true when foreground chrome (an overlay pill or the label
  // splitter) owns the pointer and underlying canvas hover/tooltip effects
  // should be suppressed.
  bool IsTimelineCanvasHoverSuppressed() const {
    return pointer_over_overlay_pill_ || pointer_over_label_resizer_ ||
           is_resizing_label_column_;
  }
  // Releases active ImGui mouse-button ownership when canceling a label resize.
  void CancelLabelResize();
  // Draws the transparent sibling child window for the track-label splitter
  // and returns whether the splitter is currently hovered.
  bool DrawLabelResizer(const ImVec2& ruler_start_pos, Pixel resizer_height,
                        Pixel total_tracks_height,
                        std::optional<Pixel>& pending_press_origin_x);
  ImRect GetInteractiveOverlayArea() const;
  struct OverlayPillHitTarget;
  struct OverlayPillHoverState {
    int close_idx = -1;
    int label_idx = -1;
    int pill_idx = -1;
    bool any_hovered = false;
  };
  OverlayPillHitTarget BuildOverlayPillTarget(
      const OverlayPillLayout& layout, const ImRect& interactive_area,
      std::string text, ImU32 fill_color, ImU32 text_color,
      std::optional<ImU32> border_color, ImU32 close_bg_color,
      ImU32 close_hover_color) const;
  OverlayPillHoverState HitTestOverlayPills(bool clip = true) const;
  void DrawOverlayPills(int hovered_close_idx) const;
  void DispatchOverlayPillAction(
      const std::optional<OverlayPillHitTarget>& delete_target,
      const std::optional<OverlayPillHitTarget>& edit_target);
  void EmitEditAnnotationLabel(const OverlayPillHitTarget& target) const;

  // Computes the constrained visible range centered on `span` using the event
  // navigation zoom factor and min/max duration bounds. When
  // `keep_span_visible` is true, the range is never shorter than `span`.
  TimeRange ComputeEventNavigationRange(const TimeRange& span,
                                        bool keep_span_visible) const;

  // Clears multi-selected events and counter points.
  void ClearMultiSelection() {
    selected_event_indices_.clear();
    selected_counter_points_.clear();
  }

  // Switches selection to `event_index` and prepares scroll/track expansion
  // for RevealEvent/ZoomEvent navigation.
  void SelectSingleEventForNavigation(int event_index);

  // Returns true if `event_index` should draw a selection outline given its
  // clipped on-screen `width`. Single-selected events are always outlined;
  // multi-selected events are outlined when instant or at least
  // `kMinMultiSelectionOutlineWidth` wide.
  bool IsEventOutlined(int event_index, bool is_instant, Pixel width) const {
    return event_index == selected_event_index_ ||
           ((is_instant || width >= kMinMultiSelectionOutlineWidth) &&
            selected_event_indices_.contains(event_index));
  }

  // Clears single/counter selections and prepares multi-selection containers
  // for a fresh multi-selection pass.
  void ResetForMultiSelection();
  // Invokes `on_event(event_index, start_us, end_us)` for every valid event in
  // `events` starting at `first` whose time span overlaps `range`.
  void ForEachEventOverlapping(
      LevelEventsView events, size_t first, const TimeRange& range,
      bool include_touching_end,
      absl::FunctionRef<void(int, Microseconds, Microseconds)> on_event) const;

  // Returns the name of the track group containing `event_index`, or empty
  // if out of bounds or ungrouped.
  absl::string_view TrackNameOf(int event_index) const;

  // Helper to calculate the timeline area.
  ImRect GetTimelineArea() const;

  bool IsOpCategoryPaletteVersionStale(
      uint64_t cached_palette_op_category_version) const {
    return IsOpCategoryColoringActive() &&
           cached_palette_op_category_version !=
               palette_.GetOpCategoryVersion();
  }

  bool IsTraceColorsCacheStale() const {
    return cached_trace_colors_version_ != palette_.GetTraceVersion();
  }

  bool IsOpCategoryColorsCacheStale() const {
    return cached_op_category_version_ != op_category_version_ ||
           IsOpCategoryPaletteVersionStale(
               cached_palette_op_category_version_);
  }

  bool IsEntryColorsCacheStale() const {
    return IsTraceColorsCacheStale() || IsOpCategoryColorsCacheStale();
  }

  void ApplyOpCategoryColoringChange();
  internal::EventColorLookup MakeEventColorLookup() const;
  // Returns the 1px internal right-edge RGB darken factor for `group` when
  // op-category coloring is active on an `XLA Ops` track, or 0.0f when no
  // edge hairline should be drawn.
  float OpCategoryEdgeDarkenFactorForGroup(
      const Group* absl_nullable group) const;
  void RebuildEntryColors(
      ColorRecolorScope scope = ColorRecolorScope::kAllTracks);
  bool ShouldEagerlyBuildMipPyramids() const;
  void BuildLevelMipPyramids();
  // Returns the 0-based offset within `events` at or after which a rect can
  // end at (`include_equal`) or strictly after `min_end_time`, remaining exact
  // even if overlapping rects make end times non-monotonic on `global_level`.
  size_t FindFirstVisibleEventIndex(int global_level, LevelEventsView events,
                                    Microseconds min_end_time,
                                    bool include_equal) const;
  // Returns true if any level in `level_mip_pyramids_` has had its raw events
  // dropped by MIP overview compaction (or borrowed from an overview).
  bool HasRawEventsCompactedLevels() const;
  // Result of evaluating an overview entry-count and retained-byte budget.
  struct OverviewBudgetCheck {
    bool exceeds = false;
    std::optional<size_t> retained_bytes;
  };
  OverviewBudgetCheck CheckUncompactedOverviewBudget(
      size_t entry_budget,
      std::optional<size_t> precomputed_retained_bytes = std::nullopt) const;

  enum class OverviewCompactionMode {
    // Compacts during UpdateTimelineData() when `is_compacted_` is already
    // true; updates live flags on compaction, clears `is_compacted_` / sets
    // `window_at_full_resolution_` when within budget, and preserves existing
    // flags if an over-budget overview cannot drop any entries.
    kLiveOverview,
    // Compacts during MarkCurrentDataAsFullOverview() once the caller has
    // verified compaction eligibility; updates live flags if entries are
    // dropped and preserves existing compaction flags (e.g., upstream
    // compaction) on no-op.
    kMarkFullOverview,
    // Forces compaction before stashing into `saved_full_overview_` without
    // modifying live `is_compacted_`, `full_trace_loaded_`, or
    // `window_at_full_resolution_` flags.
    kStashSnapshot,
  };
  // Shared implementation for `CompactTimelineDataToMipOverview()`,
  // `MarkCurrentDataAsFullOverview()`, and overview-stash compaction. Non-live
  // callers (`kMarkFullOverview`, `kStashSnapshot`) must already have verified
  // `CheckUncompactedOverviewBudget(entry_budget).exceeds`. When provided,
  // `precomputed_retained_bytes` avoids re-running
  // `EstimateRetainedEntryBytes()`. Returns true if compaction dropped entries.
  bool CompactTimelineDataToMipOverviewInternal(
      size_t entry_budget, OverviewCompactionMode mode,
      std::optional<size_t> precomputed_retained_bytes = std::nullopt);
  // Releases or stashes entry memory. Standalone callers keep
  // `timeline_data_.groups` in place (`preserve_groups = true`) so
  // `flattened_groups_` stays valid until `UpdateTimelineData()` captures the
  // scroll anchor; `UpdateTimelineData()` passes `preserve_groups = false` to
  // move `groups` into `saved_full_overview_` without copying.
  void ReleaseTimelineEntriesPreservingStateInternal(bool preserve_groups);
  // Rebinds `search_results_` and `matching_event_indices_` against the current
  // `timeline_data_`. When `saved_selection` is provided, also resolves and
  // returns its remapped event index (or -1 if not found).
  int ReconcileSearchResultsAndSelection(
      const std::optional<SavedSelectionState>& saved_selection,
      bool update_result_levels);
  void BuildLevelMipPyramidForLevel(int lvl,
                                    bool force_coarse_downscale = false);
  void MaterializeAllLevelMipPyramidsForOverview();
  void EnsureLevelMipPyramid(int lvl);
  void UploadGpuFlameInstances();
  bool IsGpuFlameBatchingAvailable() const;
  void AddGpuFlameBatch(ImDrawList* absl_nullable draw_list,
                        const GpuFlameBatch& batch);
  ImU32 GetEventColor(int event_index) const;
  ImU32 GetEventColor(const Group* group, int event_index) const;

  void StabilizeCounterTracks(FlameChartTimelineData& data);

  // Private static constants.
  static constexpr ImGuiWindowFlags kImGuiWindowFlags =
      ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoCollapse |
      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
      ImGuiWindowFlags_NoMove;
  static constexpr ImGuiWindowFlags kTrackFlags =
      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;

  // Synthetic groups for headers.
  Group header_all_{.name = kAllHeaderName,
                    .nesting_level = kHeaderNestingLevel};
  Group header_hidden_{.name = kHiddenHeaderName,
                       .nesting_level = kHeaderNestingLevel};
  Group header_pinned_{.name = kPinnedHeaderName,
                       .nesting_level = kHeaderNestingLevel};
  // Y coordinate offsets of section headers cached from layout computation.
  Pixel header_all_offset_ = 0.0f;
  Pixel header_hidden_offset_ = 0.0f;
  Pixel header_pinned_offset_ = 0.0f;
  // Persistent expansion/collapse states of section headers.
  bool header_hidden_expanded_ = false;
  bool header_all_expanded_ = true;
  bool header_pinned_expanded_ = true;
  // Caching counts of unhidden, hidden, and pinned process tracks.
  int all_processes_count_ = 0;
  int hidden_processes_count_ = 0;
  int pinned_processes_count_ = 0;
  std::optional<PendingTrackMoves> pending_track_moves_;
  // Cached process expansion state for each track-management section (Hidden,
  // Pinned, and All), including folded sections. Recomputed in
  // `UpdateLevelPositions`.
  std::array<HeaderAggregateState, kNumHeaderSections> header_section_states_;
  size_t header_pinned_index_ = 0;
  size_t header_all_index_ = 0;
  // Role section headers that replace `header_all_` when any process has a
  // hierarchical trace viewer role. Rebuilt in `BuildFlattenedGroups()`, which
  // never resizes it after `flattened_groups_` points into it.
  std::vector<Group> role_headers_;
  // Per role section: header offset and aggregate state.
  std::vector<Pixel> role_header_offsets_;
  std::vector<HeaderAggregateState> role_header_states_;
  // Expansion states of role sections by role, kept across in-session reloads
  // and cleared on `ResetForNewDataset()`. Sections start expanded.
  absl::flat_hash_map<std::string, bool> role_section_expanded_;
  // Processes that the user unpinned, which are not pinned automatically
  // (cleared on `ResetForNewDataset()`).
  absl::flat_hash_set<std::string> user_unpinned_track_names_;
  // True while the pointer hovers a deferred HTV track prompt in the current
  // frame so `HandleMouse` preserves the hand cursor.
  bool deferred_prompt_hovered_this_frame_ = false;

  struct CounterTrackMetadata {
    double min_value = std::numeric_limits<double>::max();
    double max_value = std::numeric_limits<double>::lowest();
    CounterUnit unit = CounterUnit::kNone;
    std::string event_stats;
  };
  absl::flat_hash_map<std::pair<ProcessId, std::string>, CounterTrackMetadata>
      counter_metadata_;

  FlameChartTimelineData timeline_data_;
  std::vector<ImU32> entry_colors_;
  // Interned-name color table for `XLA Ops` tracks when op-category coloring
  // is active; empty (0 bytes) when disabled or when no op categories are
  // loaded. Indexed identically to `entry_colors_`.
  std::vector<ImU32> xla_ops_entry_colors_;
  // The dominant event color of each flame track, indexed by group index, or 0
  // if the track has no events (or is not a flame track). Rebuilt together
  // with `entry_colors_`.
  std::vector<ImU32> group_accent_colors_;
  uint64_t cached_trace_colors_version_ = std::numeric_limits<uint64_t>::max();
  bool op_category_coloring_enabled_ = false;
  absl::flat_hash_map<std::string, OpCategory> op_name_to_category_;
  uint64_t op_category_version_ = 0;
  uint64_t cached_op_category_version_ = std::numeric_limits<uint64_t>::max();
  uint64_t cached_palette_op_category_version_ =
      std::numeric_limits<uint64_t>::max();
  // The colors of each counter track of a unitless (static kernel schedule)
  // trace, indexed by group index; `std::nullopt` for other tracks. Empty on a
  // time axis. See GetCounterTrackColors().
  std::vector<std::optional<CounterTrackColors>> counter_track_colors_;
  // The palette version and x-axis unit `counter_track_colors_` was computed
  // for, and whether the data changed since.
  uint64_t counter_track_colors_palette_version_ =
      std::numeric_limits<uint64_t>::max();
  TimeAxisUnit counter_track_colors_axis_unit_ = TimeAxisUnit::kTime;
  bool counter_track_colors_dirty_ = true;
  std::vector<float> utilization_bins_;

  static constexpr size_t kMinEventsForMipPyramid = 64;
  static constexpr size_t kEagerMipEventThreshold = 16384;
  static constexpr size_t kMinVisibleEventsForMipDraw = 128;
  static constexpr double kMaxMipBinWidthPx = 1.25;
  static constexpr double kMaxPreviewMipBinWidthPx = 2.0;
  static constexpr double kMaxProcessUtilizationMipBinWidthPx = 2.5;
  static constexpr size_t kMinEventsForProcessUtilizationPyramid = 256;
  static constexpr int kMipDownscaleFactor = 4;
  static constexpr int kMipBinCounts[LevelMipPyramid::kNumMipLevels] = {
      2048, 512, 128};
  static_assert(kMipBinCounts[0] == kMipDownscaleFactor * kMipBinCounts[1]);
  static_assert(kMipBinCounts[1] == kMipDownscaleFactor * kMipBinCounts[2]);
  static_assert(kMipBinCounts[LevelMipPyramid::kNumMipLevels - 1] > 0);
  // Cap raw per-event scans in `AccumulateLevelUtilization` to 8x the finest
  // MIP bin count (16,384 events) before falling back to MIP tier 0 so zoomed
  // dense tracks stay O(viewport) rather than O(N).
  static constexpr size_t kMaxRawEventsForLevelUtilization =
      8 * static_cast<size_t>(kMipBinCounts[0]);
  static constexpr size_t kMinEventsForZoomMip = 256;
  static constexpr int kZoomMipChunkBins = 1024;
  static constexpr int kNumZoomMipTiers = 7;
  static constexpr std::array<int, kNumZoomMipTiers> kZoomMipBinCounts = {
      262144, 131072, 65536, 32768, 16384, 8192, 4096};
  static_assert(kZoomMipChunkBins > 0);
  static_assert(kNumZoomMipTiers > 0 && kNumZoomMipTiers <= 16);
  static_assert([]() constexpr {
    for (int t = 0; t < kNumZoomMipTiers; ++t) {
      if (kZoomMipBinCounts[t] <= 0 ||
          kZoomMipBinCounts[t] % kZoomMipChunkBins != 0) {
        return false;
      }
      if (t > 0 && kZoomMipBinCounts[t - 1] <= kZoomMipBinCounts[t]) {
        return false;
      }
    }
    return kZoomMipBinCounts[0] / kZoomMipChunkBins <= 0xFFFF;
  }());
  static constexpr size_t kMaxZoomMipCacheBytes = 8u * 1024u * 1024u;
  // Maximum number of zoom-MIP chunks selected or drawn for a single level.
  static constexpr size_t kMaxZoomMipChunksPerLevelDraw = 16u;
  // Cap remembered oversized chunk keys so tiny cache budgets cannot grow the
  // rejection set unboundedly before `ClearZoomMipCache()`.
  static constexpr size_t kMaxZoomMipOversizedKeys = 256u;
  std::vector<LevelMipPyramid> level_mip_pyramids_;

  struct CachedGpuFlameInstance {
    float start_hi = 0.0f;
    float start_lo = 0.0f;
    float end_hi = 0.0f;
    float end_lo = 0.0f;
    uint32_t color = 0;
  };
  static CachedGpuFlameInstance MakeGpuFlameInstance(Microseconds start_us,
                                                     Microseconds end_us,
                                                     uint32_t color) {
    const float start_hi = static_cast<float>(start_us);
    const float start_lo =
        static_cast<float>(start_us - static_cast<double>(start_hi));
    const double clamped_end = std::max(start_us, end_us);
    const float end_hi = static_cast<float>(clamped_end);
    const float end_lo =
        static_cast<float>(clamped_end - static_cast<double>(end_hi));
    return CachedGpuFlameInstance{
        .start_hi = start_hi,
        .start_lo = start_lo,
        .end_hi = end_hi,
        .end_lo = end_lo,
        .color = color,
    };
  }

  struct ZoomMipCacheKey {
    int lvl = 0;
    int zoom_tier = 0;
    int chunk_idx = 0;

    bool operator==(const ZoomMipCacheKey& other) const {
      return lvl == other.lvl && zoom_tier == other.zoom_tier &&
             chunk_idx == other.chunk_idx;
    }

    template <typename H>
    friend H AbslHashValue(H h, const ZoomMipCacheKey& k) {
      return H::combine(std::move(h), k.lvl, k.zoom_tier, k.chunk_idx);
    }
  };

  struct ZoomMipEntry {
    static constexpr size_t kEntryOverheadBytes = 96;
    ZoomMipCacheKey key;
    bool max_end_monotonic = true;
    Microseconds max_dom_dur = 0.0;
    std::vector<LevelMipTile> tiles;
    std::vector<CachedGpuFlameInstance> gpu_instances;
    std::vector<uint16_t> text_candidate_indices;

    size_t ByteFootprint() const {
      return kEntryOverheadBytes + tiles.capacity() * sizeof(LevelMipTile) +
             gpu_instances.capacity() * sizeof(CachedGpuFlameInstance) +
             text_candidate_indices.capacity() * sizeof(uint16_t);
    }
  };
  std::list<ZoomMipEntry> zoom_mip_lru_;
  absl::flat_hash_map<ZoomMipCacheKey, std::list<ZoomMipEntry>::iterator>
      zoom_mip_map_;
  absl::flat_hash_set<ZoomMipCacheKey> zoom_mip_oversized_keys_;
  size_t max_zoom_mip_cache_bytes_ = kMaxZoomMipCacheBytes;
  size_t zoom_mip_cached_bytes_ = 0;
  size_t zoom_mip_cache_hits_ = 0;
  size_t zoom_mip_cache_misses_ = 0;
  std::vector<LevelMipTile> zoom_visible_tiles_scratch_;
  std::vector<ImU32> mip_local_color_lut_;
  const Group* mip_local_color_lut_group_ = nullptr;
  uint64_t mip_local_color_lut_palette_version_ =
      std::numeric_limits<uint64_t>::max();
  uint64_t mip_local_color_lut_op_category_version_ =
      std::numeric_limits<uint64_t>::max();
  uint64_t mip_local_color_lut_palette_op_category_version_ =
      std::numeric_limits<uint64_t>::max();

  struct MipColorLookupOptions {
    bool can_use_group_names = false;
    bool wide_names = false;
    const Group* group = nullptr;
  };
  struct MipTileDrawRequest {
    int group_index = -1;
    int global_level = -1;
    const Group* absl_nullable group = nullptr;
    absl::Span<const LevelMipTile> tiles;
    absl::Span<const Microseconds> prefix_max_ends;
    uint32_t static_gpu_offset = UINT32_MAX;
    // Requires `prefix_max_ends` to be empty so every visible tile satisfies
    // `tile.max_end >= visible_start_time`.
    bool stream_to_dynamic_gpu = false;
    Microseconds level_max_duration = 0.0;
    bool has_instant_events = false;
    bool raw_events_compacted = false;
    size_t first_idx = 0;
    size_t last_idx = 0;
    size_t visible_count = 0;
    double px_per_time_unit = 0.0;
    int level_in_group = 0;
    ImVec2 pos{};
    ImVec2 max{};
    Pixel event_height = 0.0f;
    Pixel padding_bottom = 0.0f;
    Microseconds visible_start_time = 0.0;
    Microseconds visible_end_time = 0.0;
    ImDrawList* absl_nullable draw_list = nullptr;
    bool tiles_already_clipped = false;
  };
  struct ZoomMipChunkDrawRequest {
    MipTileDrawRequest tile_request;
    LevelEventsView events;
    Microseconds max_bin_w = 0.0;
  };
  struct DynamicGpuLevelDrawRequest {
    int group_index = -1;
    int global_level = -1;
    const Group* absl_nullable group = nullptr;
    LevelEventsView events;
    double px_per_time_unit = 0.0;
    int level_in_group = 0;
    ImVec2 pos{};
    ImVec2 max{};
    Pixel event_height = 0.0f;
    Pixel padding_bottom = 0.0f;
    Microseconds visible_start_time = 0.0;
    Microseconds visible_end_time = 0.0;
    ImDrawList* absl_nonnull draw_list;
  };

  struct HoveredTileState {
    int dom_idx = -1;
    Pixel left = 0.0f;
    Pixel right = 0.0f;
  };

  struct DynamicGpuHoveredEvent {
    int event_index = -1;
    size_t overlay_insert_index = 0;
  };

  bool UpdateHoveredTile(int dom_idx, Microseconds min_start,
                         Microseconds max_end, const ImVec2& pos,
                         Pixel timeline_width, double px_per_time_unit,
                         Pixel mouse_x, HoveredTileState& hovered) const;

  struct StaticGpuUploadBounds {
    size_t max_static = 0;
    size_t num_levels = 0;
  };
  StaticGpuUploadBounds GetStaticGpuUploadBounds() const;
  struct MipRowGeometry {
    Pixel y_top = 0.0f;
    Pixel y_bottom = 0.0f;
    ImVec2 mouse_pos{};
    bool row_hovered_y = false;
  };

  MipRowGeometry ComputeMipRowGeometry(
      const MipTileDrawRequest& request) const;
  void UpdateHoveredMipTile(const LevelMipTile& tile,
                            const MipTileDrawRequest& request, Pixel mouse_x,
                            HoveredTileState& hovered) const;
  bool PassesMipTileReductionGate(const MipTileDrawRequest& request,
                                  size_t visible_tile_count,
                                  bool use_dynamic_gpu_threshold) const;
  absl::Span<const ImU32> EnsureMipLocalColorLut(
      const MipColorLookupOptions& options);
  void ClearZoomMipCache();
  void ClearZoomMipCacheForXlaOps();
  // Context for scanning packed level columns and resolving colors when
  // building static or zoom-chunk MIP tiles.
  struct MipLevelScanContext {
    uint64_t origin_ps = 0;
    bool level_non_overlapping = false;
    absl::Span<const PackedUint48Column::OverflowEntry> start_ov;
    absl::Span<const EscapeCodedPsColumn::OverflowEntry> dur_ov;
    const PackedUint48Column::OverflowEntry* it_s = nullptr;
    const EscapeCodedPsColumn::OverflowEntry* it_d = nullptr;
    bool can_use_group_names = false;
    bool wide_names = false;
    size_t group_start_idx = 0;
    size_t group_name_offset = 0;
    absl::Span<const ImU32> colors;
    absl::Span<const ImU32> local_color_lut;
  };
  MipLevelScanContext MakeMipLevelScanContext(
      int lvl, const Group* absl_nullable lvl_group, size_t scan_begin,
      const LevelMipPyramid& pyramid);
  ZoomMipEntry BuildZoomMipEntry(const ZoomMipCacheKey& key,
                                 const LevelMipPyramid& pyramid);
  // Inserts `new_entry` into the zoom-MIP LRU cache, tracking oversized keys
  // and keeping `pinned_front_count` MRU entries pinned against self-eviction.
  const ZoomMipEntry* absl_nullable InsertZoomMipEntry(
      ZoomMipEntry new_entry, size_t pinned_front_count);
  // Returns the cached or newly built zoom-MIP chunk, or nullptr if ineligible
  // or exceeding `max_zoom_mip_cache_bytes_` while keeping `pinned_front_count`
  // MRU entries pinned against self-eviction.
  const ZoomMipEntry* absl_nullable GetOrBuildZoomMipChunk(
      int lvl, int zoom_tier, int chunk_idx, size_t pinned_front_count = 0);
  // Returns false if no event of the level can get an outline as a part of the
  // multi-selection, so that its tiles do not have to be searched for them.
  bool CanOutlineMultiSelectedEvents(const MipTileDrawRequest& request) const {
    return !selected_event_indices_.empty() &&
           (request.has_instant_events ||
            request.level_max_duration * request.px_per_time_unit >=
                kMinMultiSelectionOutlineWidth);
  }
  // Returns true if `event_index` is a visible part of the multi-selection and
  // instant or wide enough on screen to be outlined.
  bool IsMultiSelectedMipTileEventOutlined(
      int event_index, const MipTileDrawRequest& request) const;
  void DrawMipSelectedAndHoveredOverlays(
      const MipTileDrawRequest& request, const HoveredTileState& hovered,
      absl::Span<const int> multi_selected_overlays = {});
  size_t CountOverlappingEventsUpTo(int global_level, size_t first_idx,
                                    size_t last_idx,
                                    Microseconds visible_start_time,
                                    size_t limit) const;
  enum class MonotonicZoomGpuResult {
    kRendered,
    kRejected,
    kFallbackToTiles,
  };
  struct ZoomMipChunkSelection {
    int zoom_tier = -1;
    int c_vis_first = 0;
    int c_vis_last = 0;
    absl::InlinedVector<int, kMaxZoomMipChunksPerLevelDraw> chunk_indices;
  };
  struct ZoomMipChunkSlice {
    const ZoomMipEntry* entry = nullptr;
    size_t first_tile = 0;
    size_t last_tile = 0;
  };
  ZoomMipChunkSelection SelectZoomMipChunks(
      const LevelMipPyramid& pyramid,
      const ZoomMipChunkDrawRequest& request) const;
  MonotonicZoomGpuResult TryDrawMonotonicZoomMipChunksGpu(
      const ZoomMipChunkDrawRequest& request,
      const ZoomMipChunkSelection& selection,
      absl::Span<const ZoomMipEntry* const> entries);
  void DrawZoomMipSliceTextCandidates(
      const ZoomMipChunkDrawRequest& request,
      absl::Span<const ZoomMipChunkSlice> slices, int hovered_dom_idx);
  void CollectZoomVisibleTiles(const ZoomMipChunkDrawRequest& request,
                               const ZoomMipChunkSelection& selection,
                               absl::Span<const ZoomMipEntry* const> entries);
  bool TryDrawZoomMipChunksForLevel(const ZoomMipChunkDrawRequest& request);
  bool TryDrawMipTilesForLevel(const MipTileDrawRequest& request);
  // Returns a non-owning pointer invalidated by subsequent mutations to
  // `process_utilization_pyramids_`.
  const ProcessUtilizationPyramid* absl_nullable
  EnsureProcessUtilizationPyramidForRange(int proc_start, int proc_end);
  void RebuildProcessUtilizationIndex();
  void BuildProcessUtilizationPyramids();
  std::optional<ProcessUtilizationPyramid>
  BuildProcessUtilizationPyramidForRange(int proc_start, int proc_end) const;
  std::vector<ProcessUtilizationPyramid> process_utilization_pyramids_;
  // Maps `(start_level, end_level)` to an index in
  // `process_utilization_pyramids_`, or `-1` if that range was attempted and
  // yielded no pyramid.
  absl::flat_hash_map<std::pair<int, int>, int>
      process_utilization_index_by_range_;
  bool process_utilization_all_built_ = false;
  uint32_t ComputeMaxCoarseMipInstances() const;
  static void AppendMipTileInstances(absl::Span<const LevelMipTile> tiles,
                                     std::vector<CachedGpuFlameInstance>& dest);
  void AppendLevelMipToGpu(int lvl);
  bool CanGallopLevel(int global_level, LevelEventsView events) const;
  size_t GallopSubpixelRunEnd(size_t base, size_t start_k, size_t upper,
                              Microseconds col_limit,
                              Microseconds subpixel_limit) const;
  DynamicGpuHoveredEvent CollectDynamicGpuLevelInstances(
      const DynamicGpuLevelDrawRequest& request, Pixel y_top, Pixel y_bottom);
  void DrawDynamicGpuBackgroundLabels(const DynamicGpuLevelDrawRequest& request,
                                      int hovered_idx);
  void DrawDynamicGpuEventOverlays(const DynamicGpuLevelDrawRequest& request,
                                   const DynamicGpuHoveredEvent& hovered);
  bool TryDrawDynamicGpuEventsForLevel(
      const DynamicGpuLevelDrawRequest& request);
  bool TryDrawDynamicGpuPreviewForLevel(
      int global_level, LevelEventsView visible_events,
      const Group* absl_nullable group, Microseconds visible_start,
      Microseconds visible_end, double px_per_time_unit, const ImVec2& pos,
      Pixel group_height, ImDrawList* absl_nullable draw_list,
      const internal::EventColorLookup& color_lookup);
  uint32_t AppendDynamicGpuFlameInstances(
      absl::Span<const CachedGpuFlameInstance> instances);

  std::vector<CachedGpuFlameInstance> gpu_flame_instances_;
  std::vector<CachedGpuFlameInstance> dynamic_raw_scratch_;
  std::vector<int> dynamic_instant_scratch_;
  std::vector<int> dynamic_text_scratch_;
  // One row of selected event indices, shared by zoom and regular MIP tiles.
  std::vector<int> mip_outline_scratch_;
  std::vector<GpuFlameBatch> emitted_gpu_flame_batches_;
  size_t uploaded_gpu_flame_instances_count_ = 0;
  bool gpu_static_buffer_synced_ = false;
  bool force_gpu_flame_batch_mode_for_test_ = false;
  size_t max_static_gpu_flame_instances_for_test_ =
      std::numeric_limits<size_t>::max();
  size_t max_dynamic_gpu_flame_instances_for_test_ =
      kMaxDynamicGpuFlameInstances;
  uint32_t dynamic_flame_test_offset_ = 0;
  bool gpu_mip_upload_dirty_ = false;

  struct SavedFullOverview {
    FlameChartTimelineData data;
    std::vector<ImU32> entry_colors;
    std::vector<ImU32> xla_ops_entry_colors;
    std::vector<ImU32> group_accent_colors;
    uint64_t cached_trace_colors_version = std::numeric_limits<uint64_t>::max();
    uint64_t cached_op_category_version = std::numeric_limits<uint64_t>::max();
    uint64_t cached_palette_op_category_version =
        std::numeric_limits<uint64_t>::max();
    std::vector<LevelMipPyramid> level_mip_pyramids;
    std::vector<ProcessUtilizationPyramid> process_utilization_pyramids;
    bool process_utilization_all_built = false;
    TimeRange fetched_data_time_range = TimeRange::Zero();
    TimeRange data_time_range = TimeRange::Zero();
    bool full_trace_loaded = false;
    bool is_compacted = false;
    bool window_at_full_resolution = false;
  };
  // Data state committed before a refetch. Incremental loads reset the
  // resolution flags and active tracks before any data is flushed, so these are
  // restored if the refetch is cancelled or fails before its first flush.
  struct PendingRefetchState {
    TimeRange last_fetch_request_range = TimeRange::Zero();
    bool last_fetch_request_range_is_from_request = false;
    std::optional<TimeRange> loaded_request_visible_range;
    bool stash_full_overview_on_next_update = false;
    bool full_trace_loaded = false;
    bool is_compacted = false;
    bool window_at_full_resolution = false;
    bool has_active_track_filter = false;
    absl::flat_hash_set<std::pair<ProcessId, ThreadId>> loaded_active_tracks;
  };
  // Identifies a failed viewport refetch so `MaybeRequestData()` does not retry
  // the same failing window on every frame until the viewport range changes or
  // a newly visible unloaded track appears.
  struct FailedFetchKey {
    TimeRange range = TimeRange::Zero();
    absl::flat_hash_set<std::pair<ProcessId, ThreadId>> unloaded_visible_tracks;
  };
  // Snapshots committed resolution, track-filter, and fetch-range state before
  // a refetch mutates them. Idempotent until the refetch commits, fails, or is
  // cancelled.
  void SnapshotPreRefetchState();
  // Rolls back to the state captured by `SnapshotPreRefetchState()`, if any,
  // clearing the pending refetch state (or clearing
  // `stash_full_overview_on_next_update_` when no snapshot was taken).
  void RestorePreRefetchState();
  void ClearRefetchTrackingState() {
    pending_refetch_state_.reset();
    last_failed_fetch_.reset();
  }
  // Records `range` as the time range of the last fetch request.
  void RecordFetchRequestRange(const TimeRange& range) {
    last_fetch_request_range_ = range;
    last_fetch_request_range_is_from_request_ = true;
    loaded_request_visible_range_.reset();
  }
  // Saves a fixed request range only for a partial overview.
  void SaveOverviewRequestRange();
  // Restores the saved request range or uses the current whole-trace bounds.
  void RecordOverviewRequestRange();
  // Returns whether to restore the overview instead of fetching `fetch`.
  // The overview must cover the entire fetch range, not just the viewport.
  bool ShouldRestoreSavedFullOverviewFor(const TimeRange& fetch) const;
  // Returns the time until which the data of the trace is loaded, which is the
  // time until which the last value of a counter is held.
  //
  // If the loaded data is that of a fetch request that ends before the end of
  // the trace, this is the end of that request. An event that begins in the
  // range of a request is loaded whole, so the loaded events can end after the
  // range, but no counter sample after it is loaded.
  //
  // Otherwise the whole trace is loaded, or is being loaded, and this is the
  // end of the loaded events, or that of the fetch request if it is later.
  //
  // While a refetch is pending, this is still about the data that the timeline
  // shows, not about the requested range.
  Microseconds LoadedDataEnd() const;
  // Visits the groups a deferred process will show at its destination, without
  // viewport clipping: their final offsets are not available yet. Returns the
  // first index after the subtree, or nullopt if the visitor stopped early.
  std::optional<size_t> VisitDeferredProcessSubtree(
      size_t process_index, absl::FunctionRef<bool(size_t)> visit_group) const;
  void ForEachActiveTrackForFetch(
      bool include_vertical_margin,
      absl::FunctionRef<bool(std::pair<ProcessId, ThreadId>)> on_track) const;
  bool HasUnloadedVisibleTrackNotIn(
      const absl::flat_hash_set<std::pair<ProcessId, ThreadId>>& ignored) const;
  absl::flat_hash_set<std::pair<ProcessId, ThreadId>>
  ComputeUnloadedVisibleTracks() const;

  std::optional<SavedFullOverview> saved_full_overview_;
  // Captured selection identity preserved between a standalone
  // `ReleaseTimelineEntriesPreservingState()` and the next
  // `UpdateTimelineData()`. Invariant: every user-driven or reload write to
  // `selected_event_index_` MUST go through `SetSelectedEventIndex()` so this
  // cache is cleared and cannot resurrect a stale selection (only release and
  // compaction index-remapping write `selected_event_index_` directly while
  // preserving an already-captured state).
  std::optional<SavedSelectionState> saved_selection_state_;
  bool is_full_overview_data_ = false;
  bool stash_full_overview_on_next_update_ = false;
  bool last_refetch_cancelled_by_overview_restore_ = false;
  std::optional<PendingRefetchState> pending_refetch_state_;
  std::optional<FailedFetchKey> last_failed_fetch_;
  TimeRange overview_fetched_data_time_range_ = TimeRange::Zero();
  TimeRange overview_data_time_range_ = TimeRange::Zero();
  // The time range of the request whose data is the full overview, or nullopt
  // if it is the whole trace. A URL can ask for a part of the trace, and the
  // data of a refetch of most of the trace becomes the overview.
  std::optional<TimeRange> overview_request_range_;
  bool overview_full_trace_loaded_ = false;
  bool overview_is_compacted_ = false;
  bool overview_window_at_full_resolution_ = false;
  Pixel last_tracks_window_height_ = 800.0f;
  // Set once `Draw()` (or `SetInitialCanvasHeight()`) has observed a positive
  // tracks viewport height.
  std::optional<Pixel> measured_tracks_window_height_;
  bool has_active_track_filter_ = false;
  absl::flat_hash_set<std::pair<ProcessId, ThreadId>> loaded_active_tracks_;
  size_t max_uncompacted_overview_entries_ =
      kDefaultMaxUncompactedOverviewEntries;
  size_t max_uncompacted_overview_bytes_ = kDefaultMaxUncompactedOverviewBytes;

  // TODO - b/444026851: Set the label width based on the real screen width.
  Pixel label_width_ = kDefaultLabelWidth;
  // The width of the timeline track area in pixels. Calculated in Draw() and
  // cached for use in interaction handlers (Zoom, Pan).
  Pixel current_timeline_width_ = 0.0f;
  // The screen Y position of the ruler, used for culling text.
  Pixel ruler_screen_y_ = 0.0f;

  ImVec2 tracks_start_screen_pos_ = {0.0f, 0.0f};
  // Whether the user is currently resizing the label column.
  bool is_resizing_label_column_ = false;
  // Whether the current left mouse button press was captured by the
  // label-column resizer so releasing it is never treated as a timeline click.
  bool label_resizer_pressed_ = false;
  // Whether the pointer is currently over the label-column resizer handle
  // (excluding active timeline/track/minimap drags and overlay pills). Kept so
  // `Tracks` can suppress underlying hover/tooltips and cursor overrides.
  bool pointer_over_label_resizer_ = false;

  // Stores the relative Y coordinate offset of the center of each level from
  // the top of the track area. Precalculated upon updates to the tree state.
  std::vector<Pixel> visible_level_offsets_;
  // Initialized to {0.0f} to represent the total height of 0 groups.
  // This prevents memory access out of bounds when `group_offsets_.back()`
  // is called during rendering before timeline_data_ has been fully loaded.
  std::vector<Pixel> group_offsets_ = {0.0f};
  std::vector<Pixel> group_heights_;
  // Stores whether each group is visible (not hidden by a collapsed parent).
  // Precalculated in UpdateLevelPositions.
  std::vector<bool> group_visible_;
  // Stores whether each group belongs to a pinned process section.
  // Precalculated in BuildFlattenedGroups.
  std::vector<bool> group_is_pinned_;
  // Stores whether each level belongs to a pinned process section.
  // Precalculated in UpdateLevelPositions.
  std::vector<bool> level_is_pinned_;
  // Current sticky Y offset (in pixels) applied to the Pinned section during
  // vertical scrolling so pinned tracks remain fixed at the top of the
  // viewport.
  Pixel sticky_offset_ = 0.0f;
  // Motion state (see set_animations_enabled).
  struct LayoutTransition {
    bool active = false;
    // Whether the content grows (expanding) or shrinks (collapsing); picks the
    // easing curve.
    bool expanding = true;
    float elapsed = 0.0f;
    float duration = 0.0f;
    std::vector<Pixel> from_group_offsets;
    std::vector<Pixel> to_group_offsets;
    std::vector<Pixel> from_group_heights;
    std::vector<Pixel> to_group_heights;
    std::vector<Pixel> from_level_offsets;
    std::vector<Pixel> to_level_offsets;
    // The real end-state layout. `to_group_offsets` / `to_group_heights` may
    // differ for rows leaving the screen, which animate to a tucked-away
    // position instead (see SetUpAccordionRuns).
    std::vector<Pixel> final_group_offsets;
    std::vector<Pixel> final_group_heights;
    // Rows drawn during the transition: visible before or after it.
    std::vector<bool> drawn;
    // Accordion clipping of rows sliding in or out (see SetUpAccordionRuns):
    // whether each row is clipped, and its clip edge (in track content
    // coordinates) at the start, end and current point of the transition.
    std::vector<bool> clipped;
    std::vector<Pixel> from_clip_tops;
    std::vector<Pixel> to_clip_tops;
    std::vector<Pixel> clip_tops;
    // Hidden, Pinned and All section header offsets.
    Pixel from_header_offsets[3] = {};
    Pixel to_header_offsets[3] = {};
  };
  bool animations_enabled_ = false;
  // Set by BeginExpandToggleMotion; makes the next UpdateLevelPositions
  // animate.
  bool animate_next_layout_ = false;
  // Set while drawing a frame if any motion still needs more frames.
  bool motion_in_progress_ = false;
  LayoutTransition layout_transition_;
  // In-flight chevron rotations, keyed by group index or virtual header id.
  absl::flat_hash_map<int, float> chevron_openness_;
  // Chevron keys started or drawn during the current Draw() frame; entries in
  // `chevron_openness_` not in this set at the end of the frame are dropped so
  // off-screen rows do not replay stale animations when scrolled into view.
  absl::flat_hash_set<int> active_chevrons_;
  // In-flight hover fades, keyed by ImGui item id. Only items that are
  // hovered or fading out have entries, so this stays tiny.
  absl::flat_hash_map<ImGuiID, float> hover_fades_;

  // Stores whether each visible child track gets the alternating (zebra) row
  // stripe. The alternation restarts below every process header so the first
  // child of each process is never striped. Precalculated in
  // UpdateLevelPositions.
  std::vector<bool> group_striped_;

  // The visible time range in microseconds in the timeline. It is initialized
  // to {0, 0} by the `TimeRange` default constructor.
  // This range is updated through `SetVisibleRange`.
  // User interactions like panning and zooming also cause updates to this
  // range.
  Animated<TimeRange> visible_range_;
  // The total time range [min_time, max_time] in microseconds of the loaded
  // trace data. This range is set when trace data is processed.
  TimeRange fetched_data_time_range_ = TimeRange::Zero();
  // The total time range [min_time, max_time] in microseconds of the entire
  // trace. This might be larger than fetched_data_time_range_ if only a part
  // of the trace is loaded. This is used as the boundaries for constraining
  // panning and zooming.
  TimeRange data_time_range_ = TimeRange::Zero();
  // Auto-capped initial streaming viewport (at most 3 s of a longer trace).
  // While unchanged, suppresses unprompted post-load refetches on the overview;
  // cleared once the viewport moves or a new dataset loads.
  std::optional<TimeRange> initial_auto_visible_range_;
  // Latches that an arrow key was consumed by Alt+Arrow view navigation, so
  // releasing Alt before releasing the arrow does not trigger arrow panning or
  // event stepping (and wipe forward view history).
  bool alt_left_arrow_consumed_ = false;
  bool alt_right_arrow_consumed_ = false;
  // The views on which the user stayed, for `GoToPreviousView()` and
  // `GoToNextView()`.
  bool view_history_enabled_ = true;
  ViewHistory<VisitedView> view_history_{kMaxVisitedViews};
  // The target of `visible_range_` as of the last frame, and the time since
  // which it has been the target.
  TimeRange observed_view_ = TimeRange::Zero();
  absl::Time observed_view_since_ = absl::InfinitePast();
  // True when `observed_view_` was reached while a mouse drag was active, so
  // pausing mid-drag does not record an intermediate view.
  bool observed_view_during_drag_ = false;
  // True once `observed_view_` has already been flushed before a layout-mutating
  // navigation, preventing duplicate recording on the next `Draw()`.
  bool observed_view_flushed_ = false;
  // Target view from `ShowVisitedView()` kept across refetches/overview
  // restores until the user scrolls or navigates to a different range.
  std::optional<VisitedView> pending_history_scroll_view_;
  Pixel restored_view_scroll_y_ = 0.0f;
  // What the last `kViewHistoryChanged` event said.
  bool reported_can_go_back_ = false;
  bool reported_can_go_forward_ = false;
  // Tells the time for `observed_view_since_`.
  absl::AnyInvocable<absl::Time()> clock_ = [] { return absl::Now(); };

  // The host keeps the last single selection even when a viewport reload
  // drops its indices. An empty click must still dismiss those details.
  bool has_reported_single_selection_ = false;
  // Tracks which selection kind the host details panel currently displays when
  // `event_tooltip_enabled_` is false, so time-range edits keep the panel in
  // sync without clobbering active single-event or box selections.
  SelectionPanelKind selection_panel_kind_ = SelectionPanelKind::kNone;
  std::optional<TimeRange> emitted_time_range_selection_;
  // The index of the group of the currently selected event (flame or counter),
  // or -1 if no event is selected.
  int selected_group_index_ = -1;
  // The index of the currently selected event, or -1 if no event is selected.
  int selected_event_index_ = -1;
  // The index of the currently selected counter event in the counter data, or
  // -1 if no counter event is selected.
  int selected_counter_index_ = -1;
  int64_t selected_counter_bundle_ = -1;
  // A new selection supersedes an in-progress reveal. Restoring the same
  // selection after a reload keeps its generation even if its indices change.
  uint64_t counter_selection_generation_ = 0;
  bool should_restore_scroll_ = false;
  float last_scroll_y_ = 0.0f;

  EventCallback event_callback_ = [](absl::string_view, const EventData&) {};
  // Flag to track if an event was clicked in the current frame. This is used
  // to detect clicks in empty areas for deselection logic.
  bool event_clicked_this_frame_ = false;
  // Whether the latest left mouse button press was on a close button, which
  // handled it. Releasing that press is then not a click on the timeline under
  // the button.
  bool close_button_pressed_ = false;

  // Whether the user is currently dragging the mouse on the timeline.
  bool is_dragging_ = false;
  // True only while applying a direct mouse-drag pan via Pan().
  bool is_mouse_drag_panning_ = false;
  // True only while applying an unmodified wheel/trackpad horizontal pan via
  // Pan(), so incidental horizontal drift during vertical scrolling does not
  // cancel a pending counter reveal while its target stays in view.
  bool is_wheel_panning_ = false;
  // Controls which flow categories are visible:
  //   `FlowCategoryFilter::kAll`: Show all categories.
  //   `FlowCategoryFilter::kNone`: Show no categories.
  //   `>=0`: Show only the specific category with this ID.
  int flow_category_filter_ = FlowCategoryFilter::kNone;
  // Stores the set of flow category IDs that are currently visible.
  absl::flat_hash_set<int> visible_flow_categories_;
  // Whether the current drag operation is a selection (Shift + Drag).
  // If false, the drag operation is a pan/scroll.
  // This flag is latched at the start of the drag.
  bool is_selecting_ = false;
  // Whether the current Select-mode press cleared a prior multi-selection so a
  // drag that ends back within click distance still emits the cleared metrics.
  bool cleared_multi_selection_on_press_ = false;
  // Whether the user is currently resizing an existing time range.
  struct TimeRangeResizingState {
    size_t range_index;
    bool is_start_edge;
    // The range before the resize started, for undo and Escape cancellation.
    TimeRange original_range;
  };
  std::optional<TimeRangeResizingState> time_range_resizing_state_;

  MouseMode mouse_mode_ = MouseMode::kPan;

  int hovered_event_index_ = -1;
  int last_reported_hovered_event_index_ = -1;
  // The index of the hovered counter or process group when no flamechart event
  // is hovered, or -1 if none is hovered.
  int hovered_group_index_ = -1;
  int last_reported_hovered_group_index_ = -1;
  // Discrete VLIW instruction bundle index (`floor(timestamp_us)`) on the
  // timeline x-axis when hovering a counter or process track without an active
  // flamechart slice, or -1 if none is hovered.
  int64_t hovered_bundle_ = -1;
  int64_t last_reported_hovered_bundle_ = -1;
  double hovered_counter_value_ = 0.0;
  bool bookmarks_enabled_ = false;
  bool annotation_label_editing_enabled_ = false;
  bool canvas_undo_redo_enabled_ = true;
  bool track_management_enabled_ = false;
  bool timeline_player_enabled_ = false;
  bool minimap_enabled_ = false;
  // See set_event_tooltip_enabled().
  bool event_tooltip_enabled_ = true;
  bool hlo_dependency_arrows_enabled_ = false;
  // See set_selected_event_time_range_enabled().
  bool selected_event_time_range_enabled_ = false;
  // See SetSelectedEventDependencies().
  EventDependencies dependencies_;

  float panning_speed_ = kPanningSpeed;
  float zoom_speed_ = kZoomSpeed;
  float mouse_wheel_zoom_speed_ = kMouseWheelZoomSpeed;
  bool smooth_navigation_enabled_ = true;
  bool navigation_acceleration_enabled_ = true;

  bool mpmd_pipeline_view_enabled_ = false;
  TimeAxisUnit time_axis_unit_ = TimeAxisUnit::kTime;

  // The index of the event to scroll to in the next Draw call.
  int event_index_to_scroll_to_ = -1;
  // The index of the group (e.g. a counter track) to scroll to in Draw().
  int group_index_to_scroll_to_ = -1;

  // The maximum number of edits to `selected_time_ranges_` that can be undone.
  static constexpr size_t kMaxTimeRangeUndoSteps = 50;
  // Tolerance in microseconds when matching stored overlay ranges/bookmarks.
  static constexpr Microseconds kOverlayMatchTolerance = 1e-6;
  std::vector<TimeRange> selected_time_ranges_;
  // Snapshots of `selected_time_ranges_` and their labels taken before each
  // user edit, oldest first.
  std::deque<TimeRangeUndoState> time_range_undo_stack_;
  // Snapshots pushed on undo so `RedoSelectedTimeRangeEdit()` can reapply them.
  std::deque<TimeRangeUndoState> time_range_redo_stack_;
  std::vector<Microseconds> bookmarks_;
  std::vector<StoredLabeledTimeRange> selected_time_range_labels_;
  std::vector<StoredLabeledBookmark> bookmark_labels_;
  // Pill bounding boxes placed during the current frame to stagger collisions.
  std::vector<ImRect> occupied_overlay_pill_rects_;
  struct OverlayPillHitTarget {
    enum class Kind { kTimeRange, kBookmark };
    Kind kind = Kind::kTimeRange;
    TimeRange range;
    Microseconds bookmark_time = 0.0;
    OverlayPillLayout visual_layout;
    std::string pill_text;
    ImU32 fill_color = kWhiteColor;
    ImU32 text_color = kBlackColor;
    std::optional<ImU32> border_color;
    bool has_pill_box = false;
    ImVec2 button_pos = ImVec2(0.0f, 0.0f);
    ImU32 close_bg_color = kCloseButtonColor;
    ImU32 close_hover_color = kCloseButtonHoverColor;
    ImRect pill_rect;
    ImRect label_rect;
    ImRect close_rect;
    ImVec2 anchor_pos = ImVec2(0.0f, 0.0f);
    bool has_label_rect = false;
  };
  struct PressedOverlayPill {
    OverlayPillHitTarget::Kind kind = OverlayPillHitTarget::Kind::kTimeRange;
    TimeRange range;
    Microseconds bookmark_time = 0.0;
  };
  // Rendered pill/close-button hit targets in back-to-front draw order. Kept
  // across frames so `Tracks` can suppress underlying hover/tooltips.
  std::vector<OverlayPillHitTarget> overlay_pill_hit_targets_;
  std::optional<PressedOverlayPill> pressed_overlay_pill_;
  bool overlay_pill_pressed_ = false;
  bool overlay_pill_hovered_this_frame_ = false;
  bool pointer_over_overlay_pill_ = false;

  std::optional<ImVec2> selection_start_pos_;
  std::optional<ImVec2> selection_end_pos_;
  EntryBitset selected_event_indices_;
  // Event that was clicked with Ctrl/Cmd this frame, or -1.
  int toggled_event_index_ = -1;
  // Event that was clicked without modifier keys this frame, or -1.
  int plain_clicked_event_index_ = -1;
  // The last click, if another one on the same event makes it a double click.
  std::optional<EventClick> last_event_click_;
  // When the left mouse button was last pressed. ImGui's click times are not
  // used, because they fall behind while no frames are drawn.
  absl::Time mouse_press_time_ = absl::InfinitePast();
  std::vector<std::pair<int, int>> selected_counter_points_;

  Microseconds drag_start_time_ = 0.0;
  std::optional<TimeRange> current_selected_time_range_;

  // Initialize to true to prevent sending request in the initial load where
  // JS side is already fetching the data.
  bool is_incremental_loading_ = true;
  // True only when the active load was initiated by MaybeRequestData() as a
  // viewport refetch, allowing newer zoom/pan targets to supersede it without
  // interrupting an initial trace load.
  bool is_refetch_in_flight_ = false;
  bool full_trace_loaded_ = false;
  bool is_compacted_ = false;
  bool window_at_full_resolution_ = false;

  bool incremental_fetch_enabled_ = true;
  bool full_fidelity_mode_ = false;

  // Stores the last requested data range to prevent redundant refetches when
  // the returned data is empty or sparse (and thus fetched_data_time_range_
  // doesn't cover the full requested range).
  TimeRange last_fetch_request_range_ = TimeRange::Zero();
  // Whether `last_fetch_request_range_` is the range of a fetch request. If
  // not, it is the range of the events that were loaded first, which is the
  // case while the first load of a whole trace is in progress.
  bool last_fetch_request_range_is_from_request_ = false;
  // Initial viewport reported by SetLoadedRequestRange(). While unchanged,
  // suppresses only refetches to fill the buffer around the viewport.
  // Cleared when the viewport changes or a new request replaces the old one.
  std::optional<TimeRange> loaded_request_visible_range_;

  // See set_track_reordering_enabled().
  bool track_reordering_enabled_ = false;
  // The user-defined order of the tracks.
  TrackOrder track_order_;
  // See set_track_order_changed_callback().
  TrackOrderChangedCallback track_order_changed_callback_;
  // The expansion states that the user chose, by track. See
  // set_saved_expanded_states().
  ExpandedStateMap saved_expanded_states_;
  // See set_expanded_states_changed_callback().
  ExpandedStatesChangedCallback expanded_states_changed_callback_;
  // Whether each group's drag handle is enabled (see IsGroupReorderable).
  // Precomputed in UpdateLevelPositions.
  std::vector<bool> group_reorderable_;
  // The in-progress track drag, if any.
  std::optional<TrackDrag> track_drag_;

  // The query as typed, because backend prefix search is case-sensitive.
  std::string search_query_;
  std::vector<SearchResult> search_results_;
  int current_search_result_index_ = -1;
  std::optional<EventId> pending_navigation_event_id_;
  struct PendingCounterReveal {
    std::string name;
    Microseconds time_us = 0.0;
    std::optional<ProcessId> pid;
    bool pending_scroll = false;
    bool needs_focus = false;
  };
  std::optional<PendingCounterReveal> pending_counter_reveal_;
  std::optional<PendingCounterReveal> saved_counter_selection_;

  // Stores the remaining time (in seconds) to display the bounds
  // notification toast.
  float bounds_notification_timer_ = 0.0f;
  // The message to show in the bounds notification toast.
  std::string bounds_notification_message_ = "";

  // Stores the remaining time (in seconds) to display the "Copied!"
  // notification.
  float copy_notification_timer_ = 0.0f;
  // The name of the track that was recently copied to the clipboard.
  std::string copied_track_name_ = "";
  // The group index of the track that was recently copied to the clipboard,
  // used to briefly highlight its label. -1 if none.
  int copied_track_group_index_ = -1;
  RedrawCallback redraw_callback_;
  // Current color palette.
  ColorPalette& palette_;

  // Timeline Player states

  bool is_playing_ = false;

  Microseconds current_play_time_ = -1.0;
  double previous_play_time_ = -2.0;
  double previous_visible_start_ = -2.0;
  double previous_visible_duration_ = -2.0;

  double play_speed_ = 1.0;
  bool show_grid_ = true;

  bool minimap_schedule_dirty_ = true;
  bool has_minimap_schedule_ = false;
  bool minimap_streaming_active_ = false;
  bool minimap_dragging_ = false;
  int minimap_sync_defer_depth_ = 0;
  Microseconds last_minimap_data_start_ = -1.0;
  Microseconds last_minimap_data_end_ = -1.0;
  Microseconds last_minimap_visible_start_ = -1.0;
  Microseconds last_minimap_visible_end_ = -1.0;
  Pixel last_minimap_label_width_ = -1.0f;
  uint64_t last_minimap_palette_version_ = std::numeric_limits<uint64_t>::max();
  uint64_t last_minimap_trace_version_ = std::numeric_limits<uint64_t>::max();

  // Cross-slice high-water marks of maximum observed level counts for
  // non-empty leaf non-process flame tracks across incremental trace tile
  // reloads, preventing vertical track collapse and layout shifts.
  ObservedTrackLevels observed_track_levels_;

  // See SetTemporaryHighlight().
  std::vector<TemporaryHighlight> temporary_highlights_;
  // Incremented whenever the events of `timeline_data_` are replaced, released
  // or compacted, after which an event index may refer to another event.
  uint64_t data_epoch_ = 0;

 protected:
  absl::flat_hash_set<std::string> hidden_track_names_;
  absl::flat_hash_set<std::string> pinned_track_names_;

  // Flattened sequence of virtual headers and group tracks.
  // Pre-calculated in UpdateLevelPositions to avoid CPU overhead in Draw().
  // This is the primary data structure used for rendering data as it
  // currently appears in the timeline, including collapsed groups and hidden
  // tracks.
  std::vector<const Group*> flattened_groups_;
};

}  // namespace traceviewer
#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TIMELINE_H_
