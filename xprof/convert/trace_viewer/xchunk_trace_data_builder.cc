/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xprof/convert/trace_viewer/xchunk_trace_data_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xchunk/xchunk.h"
#include "xla/tsl/profiler/utils/xchunk/xchunk_visitor.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/trace_data_to_compressed_delta_series_proto.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "xprof/convert/trace_viewer/trace_events_filter_interface.h"
#include "xprof/convert/trace_viewer/trace_events_to_json.h"
#include "xprof/convert/trace_viewer/trace_options.h"
#include "xprof/convert/trace_viewer/trace_utils.h"
#include "xprof/convert/trace_viewer/trace_viewer_visibility.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"

namespace xprof {
namespace xchunk {

using ::tensorflow::profiler::CreateTraceEventsFilterFromTraceOptions;
using ::tensorflow::profiler::DeltaSeriesStringTable;
using ::tensorflow::profiler::GetThreadPoolName;
using ::tensorflow::profiler::HostThread;
using ::tensorflow::profiler::HostThreadPool;
using ::tensorflow::profiler::HostThreadPoolPartition;
using ::tensorflow::profiler::HostThreadsProcessId;
using ::tensorflow::profiler::HostThreadsSubprocessSuffix;
using ::tensorflow::profiler::IsGpuDeviceName;
using ::tensorflow::profiler::IsHostCpusDeviceName;
using ::tensorflow::profiler::IsHostThreadsDeviceName;
using ::tensorflow::profiler::IsSubprocessHostThreadsDeviceName;
using ::tensorflow::profiler::IsTpuCoreDeviceName;
using ::tensorflow::profiler::JsonTraceOptions;
using ::tensorflow::profiler::PartitionHostThreadsByPool;
using ::tensorflow::profiler::ProcessHostId;
using ::tensorflow::profiler::TraceDeviceType;
using ::tensorflow::profiler::TraceEvent;
using ::tensorflow::profiler::TraceEventsFilterInterface;
using ::tensorflow::profiler::TraceOptionsToDetails;
using ::tensorflow::profiler::TraceViewerVisibility;
using ::tensorflow::profiler::TraceVisibilityFilter;
using ::tensorflow::profiler::ZstdCompressorContext;
using ::tsl::profiler::Timespan;
using ::tsl::profiler::XFlow;
using ::tsl::profiler::xchunk::ForEachEvent;
using ::tsl::profiler::xchunk::kDurationPhaseCancel;
using ::tsl::profiler::xchunk::kDurationPhaseEndBit;
using ::tsl::profiler::xchunk::kDurationPhaseMask;
using ::tsl::profiler::xchunk::kDurationValueMask;
using ::tsl::profiler::xchunk::XChunk;
using ::tsl::profiler::xchunk::XChunkEvents;
using ::tsl::profiler::xchunk::XChunkEventVisitor;
using ::tsl::profiler::xchunk::XChunkLine;
using ::tsl::profiler::xchunk::XChunkLineVisitor;
using ::tsl::profiler::xchunk::XChunkPlane;
using ::tsl::profiler::xchunk::XChunkPlaneVisitor;
using ::tsl::profiler::xchunk::XChunkStreamHeader;

namespace {

constexpr uint8_t kHasFlow = 1 << 0;
constexpr uint8_t kHasGroupId = 1 << 1;
constexpr uint8_t kCounterUint64 = 1 << 2;
constexpr uint8_t kCounterDouble = 1 << 3;
constexpr uint8_t kNegativeUnrebasedOffset = 1 << 4;

// Synthetic internal PID range used to stage subprocess `/host:CPU [<pid>]`
// planes until the main `/host:CPU` process's thread-pool PID offset is known.
constexpr uint32_t kFirstStagingPid = 0x80000000u;

// First caller-supplied process ID whose host PID block (`kMaxDevicesPerHost`
// IDs per host) reaches the staging range: host threads, thread-pool, and host
// CPUs PIDs derived from any process ID at or above it would collide with
// staging PIDs.
constexpr uint32_t kFirstReservedHostBlockPid =
    kFirstStagingPid / tensorflow::profiler::kMaxDevicesPerHost *
    tensorflow::profiler::kMaxDevicesPerHost;

// Zero-extends 32-bit negative TSL derived thread IDs (`0xdeadbeef..`) so they
// stay in the low 32 bits instead of colliding with 64-bit frontend flags
// like `kSyntheticOpenSpanTidBit` (`1ULL << 63`).
uint64_t NormalizeThreadId(int64_t display_id) {
  if (display_id < 0 && display_id >= std::numeric_limits<int32_t>::min()) {
    return static_cast<uint64_t>(static_cast<uint32_t>(display_id));
  }
  return static_cast<uint64_t>(display_id);
}

uint64_t SaturateNanoToUnsignedPico(int64_t ts_ns) {
  if (ts_ns <= 0) {
    return 0;
  }
  const uint64_t u_ns = static_cast<uint64_t>(ts_ns);
  constexpr uint64_t kMaxNs = std::numeric_limits<uint64_t>::max() / 1000ULL;
  if (u_ns > kMaxNs) {
    return std::numeric_limits<uint64_t>::max();
  }
  return u_ns * 1000ULL;
}

uint64_t SaturateAddU64(uint64_t a, uint64_t b) {
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  return a > kMaxU64 - b ? kMaxU64 : a + b;
}

// Rank of a piece of a split span, from its raw `duration_ps`: closing pieces
// (cancellations, then ends) first, so they win the deduplication of the
// pieces of a split span over the open-span previews.
int SplitPieceRank(uint64_t duration_ps) {
  const uint64_t phase = duration_ps & kDurationPhaseMask;
  if (phase == kDurationPhaseCancel) return 0;
  if (phase == kDurationPhaseEndBit) return 1;
  return 2;
}

// Whether a raw `duration_ps` is the cancellation of a split span.
bool IsCancelPiece(uint64_t duration_ps) {
  return (duration_ps & kDurationPhaseMask) == kDurationPhaseCancel;
}

// Extracts the leading `<hostname>` token from `<hostname> <plane_name>` so
// split thread-pool virtual processes inherit the host's display prefix.
absl::string_view ExtractHostnamePrefix(
    absl::string_view process_name ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  if (const auto sub = HostThreadsSubprocessSuffix(process_name);
      sub.has_value()) {
    process_name.remove_suffix(sub->size());
  }
  for (absl::string_view plane_suffix : {tsl::profiler::kHostThreadsPlaneName,
                                         absl::string_view("Host Threads")}) {
    if (absl::EndsWith(process_name, plane_suffix)) {
      process_name.remove_suffix(plane_suffix.size());
      if (absl::EndsWith(process_name, " ")) process_name.remove_suffix(1);
      return process_name;
    }
  }
  const size_t space_pos = process_name.find(' ');
  return space_pos != absl::string_view::npos
             ? process_name.substr(0, space_pos)
             : absl::string_view();
}

// Returns whether `pid` is the primary `HostThreadsProcessId(host_id)` process
// of its host (as opposed to a thread-pool virtual process or staging PID).
bool IsMainHostThreadsPid(uint32_t pid) {
  return pid < kFirstStagingPid &&
         pid == HostThreadsProcessId(ProcessHostId(pid));
}

// Preserves `/host:CPU`'s `<thread_name>/<tid>` display name over sibling host
// planes sharing `host_pid` (such as `/host:python-tracer` or `/host:CUPTI`) so
// thread-pool extraction sees the canonical thread name.
void MaybeSetResourceName(absl::string_view plane_name,
                          absl::string_view display_name,
                          tensorflow::profiler::Resource* resource) {
  if (display_name.empty()) return;
  if (resource->name().empty() ||
      absl::StartsWith(plane_name, tsl::profiler::kHostThreadsPlaneName)) {
    resource->set_name(display_name);
  }
}

// Mirrors FlowEntryTypeFromDirection in xplane_to_trace_container.cc.
TraceEvent::FlowEntryType FlowEntryTypeFromDirection(
    XFlow::FlowDirection direction) {
  switch (direction) {
    case XFlow::kFlowIn:
      return TraceEvent::FLOW_END;
    case XFlow::kFlowOut:
      return TraceEvent::FLOW_START;
    case XFlow::kFlowInOut:
      return TraceEvent::FLOW_MID;
    case XFlow::kFlowUnspecified:
      break;
  }
  return TraceEvent::FLOW_NONE;
}

std::optional<uint64_t> MinOptional(std::optional<uint64_t> a,
                                    std::optional<uint64_t> b) {
  if (!a.has_value()) return b;
  if (!b.has_value()) return a;
  return std::min(*a, *b);
}

std::optional<uint64_t> MaxOptional(std::optional<uint64_t> a,
                                    std::optional<uint64_t> b) {
  if (!a.has_value()) return b;
  if (!b.has_value()) return a;
  return std::max(*a, *b);
}

}  // namespace

class XChunkTraceDataBuilder::Impl {
 public:
  explicit Impl(const XChunkTraceDataOptions& options) : options_(options) {}

  absl::Status Consume(const XChunk& chunk) {
    switch (chunk.kind_case()) {
      case XChunk::kStreamHeader:
        if (!chunk.stream_header().is_update()) {
          plane_index_offset_ = next_plane_index_offset_;
        }
        MergeExpectedTimespan(chunk.stream_header());
        return absl::OkStatus();
      case XChunk::kPlane:
        return AddPlane(chunk.plane());
      case XChunk::kEvents:
        return AddEvents(chunk.events());
      case XChunk::kPlaneEnd:
        return EndPlane(chunk.plane_end().plane_index());
      case XChunk::kEnd:
        CloseOpenPlanes();
        RegroupHostThreads();
        return absl::OkStatus();
      case XChunk::KIND_NOT_SET:
        return absl::InvalidArgumentError("Empty XChunk");
    }
    return absl::OkStatus();
  }

  std::optional<xprof::TraceDataResponse> Flush() {
    if (!streaming()) return std::nullopt;
    Filters filters = SetUpFilters(/*clamp_to_trace_bounds=*/false);
    FrameSplitter frames(/*max_events=*/0, &delta_converter_,
                         /*use_arena=*/false);
    bool emitted = false;
    absl::btree_set<uint32_t> remaining_dirty_pids;
    for (const uint32_t pid : dirty_pids_) {
      Process& process = processes_.at(pid);
      if (IsHoldingHostThreadsProcess(pid, process)) {
        remaining_dirty_pids.insert(pid);
        continue;
      }
      std::vector<uint64_t> pending_tids;
      absl::c_sort(process.dirty_tids);
      for (const uint64_t tid : process.dirty_tids) {
        Track& track = process.tracks.at(tid);
        if (track.pending_lines > 0) {
          pending_tids.push_back(tid);
          continue;
        }
        EmitCompleteTrack(pid, tid, track, filters, frames);
        ReleaseFlushedTrack(track);
        track.dirty = false;
        emitted = true;
      }
      process.dirty_tids.swap(pending_tids);
      if (!HasPendingLines(process) || process.name_updated) {
        AnnounceProcess(pid, process, /*force_announce_process=*/true,
                        [&] { return frames.current()->mutable_metadata(); });
      }
      if (!process.dirty_tids.empty() || !process.dirty_named_tracks.empty() ||
          !process.unannounced_tids.empty() || !process.announced) {
        remaining_dirty_pids.insert(pid);
      }
    }
    dirty_pids_.swap(remaining_dirty_pids);
    xprof::TraceDataResponse& response = frames.heap_frames().back();
    if (!emitted && response.metadata().processes().empty()) {
      return std::nullopt;
    }
    delta_converter_.FlushInternedStringsIncrement(&response);
    return std::move(response);
  }

  absl::StatusOr<xprof::TraceDataResponse> Finish() {
    CloseOpenPlanes();
    RegroupHostThreads();
    Filters filters = SetUpFilters(/*clamp_to_trace_bounds=*/true);
    FrameSplitter frames(/*max_events=*/0, &delta_converter_,
                         /*use_arena=*/false);
    xprof::TraceDataResponse& response = frames.heap_frames().back();
    // Metadata: legacy emits all the devices/resources, even those whose
    // events are all filtered out.
    for (auto& [pid, process] : processes_) {
      AnnounceProcess(pid, process, /*force_announce_process=*/true,
                      [&] { return response.mutable_metadata(); });
    }
    AddDetails(DeviceType(), &response);
    if (trace_.has_min_timestamp_ps()) {
      response.set_full_timespan_start_ps(trace_.min_timestamp_ps());
    }
    if (trace_.has_max_timestamp_ps()) {
      response.set_full_timespan_end_ps(trace_.max_timestamp_ps());
    }
    // Series, in the legacy order: processes by pid, then within a process
    // the named (counter/async) tracks and then the threads by tid.
    for (auto& [pid, process] : processes_) {
      for (auto& named_track : process.named_tracks) {
        named_track->dirty = false;
        if (named_track->events.empty()) continue;
        EmitNamedTrack(pid, *named_track, filters, frames);
        ReleaseFlushedNamedTrack(*named_track);
      }
      process.dirty_named_tracks.clear();
      for (auto& [tid, track] : process.tracks) {
        track.dirty = false;
        if (track.events.empty()) continue;
        EmitCompleteTrack(pid, tid, track, filters, frames);
        ReleaseFlushedTrack(track);
      }
      process.dirty_tids.clear();
    }
    dirty_pids_.clear();
    delta_converter_.FlushInternedStringsIncrement(&response);
    return std::move(response);
  }

  absl::StatusOr<std::string> FinishCompressed() {
    absl::StatusOr<xprof::TraceDataResponse> response = Finish();
    if (!response.ok()) return response.status();
    return tensorflow::profiler::SerializeTraceDataResponseHeaderFirst(
        *response);
  }

  absl::StatusOr<std::string> FlushCompressedFrame(bool is_final) {
    const size_t max_events = options_.max_events_per_frame > 0
                                  ? options_.max_events_per_frame
                                  : kMaxEventsPerXchnFrame;
    absl::StatusOr<std::vector<XChunkTraceDataFrame>> frames = FlushFrames(
        is_final ? FlushMode::kFinal : FlushMode::kIntermediate, max_events);
    if (!frames.ok()) return frames.status();
    std::string framed_output;
    if (!frames->empty()) {
      ZstdCompressorContext zstd_ctx;
      for (const XChunkTraceDataFrame& frame : *frames) {
        const absl::Status status = AppendCompressedFrame(
            frame.response(),
            magic_emitted_ ? FrameHeaderMode::kContinuation
                           : FrameHeaderMode::kIncludeMagicHeader,
            &zstd_ctx, &framed_output);
        if (!status.ok()) return status;
        magic_emitted_ = true;
      }
    }
    if (is_final) {
      AppendEndOfStreamFrame(&framed_output);
    }
    return framed_output;
  }

  absl::StatusOr<std::vector<XChunkTraceDataFrame>> FlushFrames(
      FlushMode mode, size_t max_events_per_frame) {
    if (!streaming()) {
      return absl::FailedPreconditionError(
          "FlushFrames requires streaming mode (resolution == 0)");
    }
    FrameSplitter frames(max_events_per_frame, &delta_converter_,
                         /*use_arena=*/true);
    if (!BuildStreamFrames(mode == FlushMode::kFinal, frames)) {
      return std::vector<XChunkTraceDataFrame>();
    }
    return std::move(frames.arena_frames());
  }

  size_t num_events() const { return num_events_; }
  size_t num_planes() const { return num_planes_; }
  bool streaming() const { return options_.resolution == 0; }

 private:
  struct Event {
    uint64_t timestamp_ps = 0;
    uint64_t duration_ps = 0;
    uint64_t flow_id = 0;
    int64_t group_id = 0;
    union {
      uint64_t u64;
      double d;
      uint64_t async_tid;  // Valid on async events (`NamedTrack::is_async`).
    } counter = {0};
    uint32_t name_ref = 0;
    uint8_t flags = 0;
    uint8_t flow_entry_type = 0;
    uint8_t flow_category = 0;
  };
  static_assert(sizeof(Event) == 48);

  struct TrackEventRange {
    uint64_t clear_epoch = 0;
    size_t start_idx = 0;
    size_t end_idx = 0;
  };

  // Complete/flow events of one (pid, tid).
  struct Track {
    std::vector<Event> events;
    int pending_lines = 0;  // lines still streaming into this track
    uint64_t clear_epoch = 0;
    bool announced = false;
    bool dirty = false;
  };

  // Counter or async events of one (pid, name, is_async).
  struct NamedTrack {
    std::string name;
    bool is_async = false;
    uint32_t insertion_order = 0;
    uint64_t clear_epoch = 0;
    bool dirty = false;
    // Originating `_counters_` line `DisplayId()` for host thread-pool
    // relocation (`!is_async` only).
    std::optional<uint64_t> counter_tid;
    std::vector<Event> events;
  };

  struct NamedTrackEventRange {
    NamedTrack* track = nullptr;
    uint64_t clear_epoch = 0;
    size_t start_idx = 0;
    size_t end_idx = 0;
  };

  struct Process {
    std::string name;
    absl::btree_map<uint64_t /*tid*/, Track> tracks;
    std::vector<std::unique_ptr<NamedTrack>> named_tracks;  // insertion order
    absl::flat_hash_map<std::string, NamedTrack*> counter_tracks_by_name;
    absl::flat_hash_map<std::string, NamedTrack*> async_tracks_by_name;
    absl::btree_set<uint64_t> unannounced_tids;
    std::vector<uint64_t> dirty_tids;
    std::vector<NamedTrack*> dirty_named_tracks;
    // Host/subprocess `counters_*` and `_counters_` lines omitted from
    // `Device::resources()` but still counted by `PartitionHostThreadsByPool`.
    absl::flat_hash_map<uint64_t, std::string> non_resource_grouper_lines;
    int open_dynamic_planes = 0;
    int pending_counter_lines = 0;
    int pending_track_lines = 0;
    bool announced = false;
    bool name_updated = false;
  };

  struct ProcessAndDevice {
    Process& process;
    tensorflow::profiler::Device& device;
  };

  void MarkTrackDirty(uint32_t pid, Process& process, uint64_t tid,
                      Track& track) {
    if (!track.dirty) {
      track.dirty = true;
      process.dirty_tids.push_back(tid);
      dirty_pids_.insert(pid);
    }
  }

  void MarkNamedTrackDirty(uint32_t pid, Process& process, NamedTrack& track) {
    if (!track.dirty) {
      track.dirty = true;
      process.dirty_named_tracks.push_back(&track);
      dirty_pids_.insert(pid);
    }
  }

  void RegisterTrackUnannounced(uint32_t pid, Process& process, uint64_t tid,
                                const Track& track) {
    if (!track.announced) {
      process.unannounced_tids.insert(tid);
      dirty_pids_.insert(pid);
    }
  }

  struct LineState {
    XChunkLineVisitor line;
    std::unique_ptr<XChunkLine> dynamic_line;
    uint32_t pid = 0;
    uint64_t tid = 0;
    bool counter_line = false;
    bool skip = false;
    bool complete = false;
    bool has_upfront_num_events = false;
    // Event ranges added to `Track::events` or `NamedTrack::events` while
    // `dynamic_line->timestamp_ns() == 0` so a later non-zero `line_info`
    // rebases only this line's buffered events without shifting sibling planes
    // sharing the same `(pid, tid)`.
    std::vector<TrackEventRange> unrebased_track_ranges;
    std::vector<NamedTrackEventRange> unrebased_named_ranges;
  };

  struct PlaneState {
    XChunkPlane plane;
    std::unique_ptr<XChunkPlaneVisitor> visitor;
    uint32_t pid = 0;
    int host_id = 0;
    absl::flat_hash_map<int64_t /*line_id*/, LineState> lines;
    std::vector<uint32_t> name_refs;  // per event metadata index, 0 = unset
    bool is_host_or_subprocess = false;
    bool is_dynamic_host_plane = false;
  };

  struct PlaneTarget {
    bool is_host_or_subprocess = false;
    int host_id = 0;
    uint32_t pid = 0;
  };

  struct Filters {
    std::unique_ptr<TraceEventsFilterInterface> options_filter;
    std::unique_ptr<TraceVisibilityFilter> visibility_filter;
    TraceEvent event;  // reused for every event
    bool Drop() {
      return options_filter->Filter(event) || visibility_filter->Filter(event);
    }
  };

  // The TraceDataResponse increments of one flush. Starts a new increment once
  // the current one holds `max_events` events (0: no limit). The increments
  // are allocated on their own arenas (arena_frames()) if `use_arena`, else on
  // the heap (heap_frames()).
  class FrameSplitter {
   public:
    FrameSplitter(size_t max_events,
                  DeltaSeriesStringTable* absl_nonnull converter,
                  bool use_arena)
        : max_events_(max_events),
          converter_(converter),
          use_arena_(use_arena) {
      DCHECK(use_arena_ || max_events_ == 0);
      AddFrame();
    }

    xprof::TraceDataResponse* current() { return current_; }

    // Number of events the current increment can still take.
    size_t remaining_capacity() const {
      return max_events_ == 0
                 ? std::numeric_limits<size_t>::max()
                 : max_events_ - std::min(max_events_, current_events_);
    }

    // Returns true if the current increment has reached `max_events_`.
    bool ShouldStartNewFrame() const {
      return max_events_ != 0 && current_events_ >= max_events_;
    }

    // Returns true if the current increment has reached twice `max_events_`,
    // the most a frame may grow to keep zero-duration async pairs together
    // (see `SplitTraceDataResponseByMaxEvents()`).
    bool AtHardAsyncCap() const {
      return max_events_ != 0 && current_events_ / 2 >= max_events_;
    }

    // Starts a new increment if the current one is full. Returns true if it
    // did: the caller must then start a new series.
    bool MaybeStartNewFrame() {
      if (!ShouldStartNewFrame()) return false;
      converter_->FlushInternedStringsIncrement(current());
      AddFrame();
      current_events_ = 0;
      return true;
    }

    void CountEvent() { ++current_events_; }

    // The increments, in order.
    size_t size() const {
      return use_arena_ ? arena_frames_.size() : heap_frames_.size();
    }
    xprof::TraceDataResponse& frame(size_t i) {
      return use_arena_ ? arena_frames_[i].response() : heap_frames_[i];
    }
    std::vector<XChunkTraceDataFrame>& arena_frames() { return arena_frames_; }
    std::vector<xprof::TraceDataResponse>& heap_frames() {
      return heap_frames_;
    }

   private:
    void AddFrame() {
      current_ = use_arena_ ? &arena_frames_.emplace_back().response()
                            : &heap_frames_.emplace_back();
    }

    const size_t max_events_;
    DeltaSeriesStringTable* const converter_;
    const bool use_arena_;
    size_t current_events_ = 0;
    std::vector<XChunkTraceDataFrame> arena_frames_;
    std::vector<xprof::TraceDataResponse> heap_frames_;
    xprof::TraceDataResponse* current_ = nullptr;
  };

  void ReleaseFlushedEvents(std::vector<Event>& events) {
    RecordFlushedSpan(events);
    constexpr size_t kMaxRetainedEvents = size_t{1} << 16;
    if (events.capacity() > kMaxRetainedEvents) {
      std::vector<Event>().swap(events);
    } else {
      events.clear();
    }
  }

  void ReleaseFlushedTrack(Track& track) {
    ReleaseFlushedEvents(track.events);
    ++track.clear_epoch;
  }

  void ReleaseFlushedNamedTrack(NamedTrack& track) {
    ReleaseFlushedEvents(track.events);
    ++track.clear_epoch;
  }

  static bool HasPendingLines(const Process& process) {
    return process.open_dynamic_planes > 0 ||
           process.pending_counter_lines > 0 || process.pending_track_lines > 0;
  }

  bool IsHoldingHostThreadsProcess(uint32_t pid, const Process& process) const {
    if (pid >= kFirstStagingPid) return true;
    const int host_id = ProcessHostId(pid);
    if (regrouped_hosts_.contains(host_id)) return false;
    return IsMainHostThreadsPid(pid) || IsHostThreadsDeviceName(process.name);
  }

  bool HasFlushableNonHeldState() const {
    for (const uint32_t pid : dirty_pids_) {
      const Process& process = processes_.at(pid);
      if (IsHoldingHostThreadsProcess(pid, process)) continue;
      if (!process.announced || !process.unannounced_tids.empty() ||
          process.name_updated || !process.dirty_named_tracks.empty() ||
          !process.dirty_tids.empty()) {
        return true;
      }
    }
    return false;
  }

  bool BuildStreamFrames(bool is_final, FrameSplitter& frames) {
    if (is_final) {
      CloseOpenPlanes();
      RegroupHostThreads();
    } else if (!HasFlushableNonHeldState()) {
      return false;
    }
    Filters filters = SetUpFilters(/*clamp_to_trace_bounds=*/false);
    const TraceDeviceType device_type = DeviceType();

    absl::btree_set<uint32_t> remaining_dirty_pids;
    for (const uint32_t pid : dirty_pids_) {
      Process& process = processes_.at(pid);
      if (!is_final && IsHoldingHostThreadsProcess(pid, process)) {
        remaining_dirty_pids.insert(pid);
        continue;
      }

      // A process is announced in the increment holding its first events,
      // not at the end of a full one.
      AnnounceProcess(pid, process, /*force_announce_process=*/true, [&frames] {
        frames.MaybeStartNewFrame();
        return frames.current()->mutable_metadata();
      });

      if (!process.dirty_named_tracks.empty()) {
        absl::c_sort(process.dirty_named_tracks,
                     [](const NamedTrack* a, const NamedTrack* b) {
                       return a->insertion_order < b->insertion_order;
                     });
        for (NamedTrack* named_track : process.dirty_named_tracks) {
          named_track->dirty = false;
          EmitNamedTrack(pid, *named_track, filters, frames);
          ReleaseFlushedNamedTrack(*named_track);
        }
        process.dirty_named_tracks.clear();
      }

      if (!process.dirty_tids.empty()) {
        absl::c_sort(process.dirty_tids);
        for (const uint64_t tid : process.dirty_tids) {
          Track& track = process.tracks.at(tid);
          track.dirty = false;
          EmitCompleteTrack(pid, tid, track, filters, frames);
          ReleaseFlushedTrack(track);
        }
        process.dirty_tids.clear();
      }
    }
    dirty_pids_.swap(remaining_dirty_pids);

    const bool need_details =
        !last_details_device_type_.has_value() ||
        (*last_details_device_type_ == TraceDeviceType::kUnknownDevice &&
         device_type != TraceDeviceType::kUnknownDevice);
    bool has_payload =
        need_details && device_type != TraceDeviceType::kUnknownDevice;
    for (size_t i = 0; i < frames.size(); ++i) {
      const xprof::TraceDataResponse& frame = frames.frame(i);
      has_payload = has_payload || !frame.metadata().processes().empty() ||
                    !frame.complete_events().empty() ||
                    !frame.async_events().empty() ||
                    !frame.counter_events().empty();
    }
    if (!has_payload && (!is_final || final_frame_emitted_)) {
      return false;
    }

    std::optional<uint64_t> emit_start_ps;
    std::optional<uint64_t> emit_end_ps;
    if (is_final) {
      if (trace_.has_min_timestamp_ps()) {
        emit_start_ps = trace_.min_timestamp_ps();
      }
      if (trace_.has_max_timestamp_ps()) {
        emit_end_ps = trace_.max_timestamp_ps();
      }
    } else {
      emit_start_ps =
          MinOptional(hint_min_timestamp_ps_, flushed_min_timestamp_ps_);
      emit_end_ps =
          MaxOptional(hint_max_timestamp_ps_, flushed_max_timestamp_ps_);
    }

    if (need_details) {
      AddDetails(device_type, &frames.frame(0));
      last_details_device_type_ = device_type;
    }
    for (size_t i = 0; i < frames.size(); ++i) {
      xprof::TraceDataResponse& frame = frames.frame(i);
      if (emit_start_ps.has_value()) {
        frame.set_full_timespan_start_ps(*emit_start_ps);
      }
      if (emit_end_ps.has_value()) {
        frame.set_full_timespan_end_ps(*emit_end_ps);
      }
    }
    delta_converter_.FlushInternedStringsIncrement(
        &frames.frame(frames.size() - 1));
    if (is_final) final_frame_emitted_ = true;
    return true;
  }

  absl::Status EndPlane(uint32_t plane_index) {
    const uint32_t plane_idx = plane_index_offset_ + plane_index;
    auto plane_it = planes_.find(plane_idx);
    if (plane_it == planes_.end()) {
      return absl::InvalidArgumentError(
          absl::StrCat(ended_planes_.contains(plane_idx)
                           ? "Duplicate XChunkPlaneEnd for plane index "
                           : "XChunkPlaneEnd for unknown plane index ",
                       plane_idx));
    }
    const bool is_host_or_subprocess = plane_it->second->is_host_or_subprocess;
    const int host_id = plane_it->second->host_id;
    CompletePlane(*plane_it->second);
    planes_.erase(plane_it);
    ended_planes_.insert(plane_idx);
    if (is_host_or_subprocess && open_host_planes_[host_id] == 0) {
      RegroupHostThreadsForHost(host_id);
    }
    return absl::OkStatus();
  }

  void CompletePlane(PlaneState& plane) {
    if (plane.is_host_or_subprocess) {
      --open_host_planes_[plane.host_id];
    }
    if (plane.is_dynamic_host_plane) {
      if (auto proc_it = processes_.find(plane.pid);
          proc_it != processes_.end()) {
        --proc_it->second.open_dynamic_planes;
      }
      plane.is_dynamic_host_plane = false;
    }
    for (auto& [line_id, line_state] : plane.lines) {
      if (line_state.complete || line_state.skip) continue;
      line_state.complete = true;
      auto proc_it = processes_.find(line_state.pid);
      if (proc_it == processes_.end()) continue;
      if (line_state.counter_line) {
        --proc_it->second.pending_counter_lines;
      } else {
        if (auto track_it = proc_it->second.tracks.find(line_state.tid);
            track_it != proc_it->second.tracks.end()) {
          --track_it->second.pending_lines;
        }
        --proc_it->second.pending_track_lines;
      }
    }
  }

  void CloseOpenPlanes() {
    for (const auto& [plane_idx, state] : planes_) {
      CompletePlane(*state);
    }
    planes_.clear();
    ended_planes_.clear();
  }

  absl::StatusOr<PlaneTarget> RegisterHostPlane(const XChunkPlane& plane) {
    if (plane.process_id() >= kFirstReservedHostBlockPid) {
      return absl::InvalidArgumentError(absl::StrCat(
          "XChunkPlane process_id is reserved for internal staging: ",
          plane.process_id()));
    }
    const int host_id = ProcessHostId(plane.process_id());
    const bool is_subprocess =
        IsSubprocessHostThreadsDeviceName(plane.process_name());
    const bool is_host_or_subprocess =
        is_subprocess || IsHostThreadsDeviceName(plane.process_name()) ||
        IsMainHostThreadsPid(plane.process_id());
    if (is_host_or_subprocess && regrouped_hosts_.contains(host_id)) {
      return absl::FailedPreconditionError(
          "Host threads plane received after host was already regrouped");
    }
    if (is_host_or_subprocess) {
      hosts_with_host_threads_.insert(host_id);
    }
    uint32_t target_pid = plane.process_id();
    if (is_subprocess) {
      uint32_t& staging_pid = host_subprocesses_[host_id][plane.process_name()];
      if (staging_pid == 0) {
        if (next_staging_pid_ < kFirstStagingPid) {
          return absl::ResourceExhaustedError(
              "Exceeded maximum number of subprocess staging PIDs");
        }
        staging_pid = next_staging_pid_++;
      }
      target_pid = staging_pid;
    }
    return PlaneTarget{.is_host_or_subprocess = is_host_or_subprocess,
                       .host_id = host_id,
                       .pid = target_pid};
  }

  ProcessAndDevice UpsertProcessAndDevice(uint32_t pid,
                                          absl::string_view process_name,
                                          bool overwrite_existing) {
    Process& process = processes_[pid];
    tensorflow::profiler::Device& device = (*trace_.mutable_devices())[pid];
    if (!device.has_device_id() || overwrite_existing) {
      process.name = std::string(process_name);
      device.set_device_id(pid);
      device.set_name(process_name);
      dirty_pids_.insert(pid);
    } else if ((!IsHostCpusDeviceName(process.name) &&
                IsHostCpusDeviceName(process_name)) ||
               (IsMainHostThreadsPid(pid) &&
                !IsHostThreadsDeviceName(process.name) &&
                IsHostThreadsDeviceName(process_name))) {
      process.name = std::string(process_name);
      device.set_name(process_name);
      if (process.announced) {
        process.name_updated = true;
      }
      dirty_pids_.insert(pid);
    }
    return {.process = process, .device = device};
  }

  LineState InitLineState(const PlaneState& plane, const XChunkLine* raw_line,
                          std::unique_ptr<XChunkLine> dynamic_line,
                          const ProcessAndDevice* pre_resolved = nullptr) {
    const bool is_dynamic_line = dynamic_line != nullptr;
    LineState line_state{XChunkLineVisitor(raw_line)};
    line_state.dynamic_line = std::move(dynamic_line);
    const XChunkLineVisitor& line = line_state.line;
    line_state.pid = plane.pid;
    line_state.skip = absl::StartsWith(line.Name(), "counters_");
    line_state.counter_line =
        line.Name() == tsl::profiler::kCounterEventsLineName;
    const uint64_t line_tid = NormalizeThreadId(line.DisplayId());
    line_state.tid = line_tid;

    if (line_state.skip) {
      if (plane.is_host_or_subprocess) {
        const ProcessAndDevice resolved =
            pre_resolved != nullptr
                ? *pre_resolved
                : UpsertProcessAndDevice(line_state.pid,
                                         plane.plane.process_name(),
                                         /*overwrite_existing=*/false);
        resolved.process.non_resource_grouper_lines.try_emplace(
            line_tid, std::string(line.DisplayName()));
      }
      return line_state;
    }

    line_state.has_upfront_num_events = line.NumEvents() > 0;
    const bool expects_event_chunks =
        is_dynamic_line || line_state.has_upfront_num_events;
    if (!expects_event_chunks) {
      line_state.complete = true;
    }
    const ProcessAndDevice resolved =
        pre_resolved != nullptr
            ? *pre_resolved
            : UpsertProcessAndDevice(line_state.pid, plane.plane.process_name(),
                                     /*overwrite_existing=*/false);
    Process& process = resolved.process;
    if (line_state.counter_line) {
      if (plane.is_host_or_subprocess) {
        process.non_resource_grouper_lines.try_emplace(
            line_tid, std::string(line.DisplayName()));
      }
      if (expects_event_chunks) {
        ++process.pending_counter_lines;
      }
      return line_state;
    }

    tensorflow::profiler::Resource& resource =
        (*resolved.device.mutable_resources())[line_tid];
    resource.set_resource_id(line_tid);
    MaybeSetResourceName(plane.plane.plane_name(), line.DisplayName(),
                         &resource);
    if (line_state.has_upfront_num_events) {
      resource.set_num_events(resource.num_events() + line.NumEvents());
    }
    Track& track = process.tracks[line_tid];
    RegisterTrackUnannounced(line_state.pid, process, line_tid, track);
    if (expects_event_chunks) {
      ++track.pending_lines;
      ++process.pending_track_lines;
    }
    return line_state;
  }

  TraceDeviceType DeviceType() const {
    TraceDeviceType device_type = TraceDeviceType::kUnknownDevice;
    for (const auto& [pid, device] : trace_.devices()) {
      if (IsGpuDeviceName(device.name())) {
        device_type = TraceDeviceType::kGpu;
      } else if (IsTpuCoreDeviceName(device.name())) {
        device_type = TraceDeviceType::kTpu;
      }
    }
    return device_type;
  }

  void AddDetails(TraceDeviceType device_type,
                  xprof::TraceDataResponse* response) const {
    const JsonTraceOptions::Details details =
        options_.details_fn
            ? options_.details_fn(device_type, options_.trace_options)
            : TraceOptionsToDetails(device_type, options_.trace_options);
    for (const auto& [name, value] : details) {
      xprof::DetailItem* detail = response->add_details();
      detail->set_name(name);
      detail->set_value(value);
    }
  }

  absl::Status AddPlane(const XChunkPlane& plane) {
    const uint32_t plane_idx = plane_index_offset_ + plane.plane_index();
    if (planes_.contains(plane_idx) || ended_planes_.contains(plane_idx)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate XChunkPlane index ", plane_idx));
    }
    absl::StatusOr<PlaneTarget> target = RegisterHostPlane(plane);
    if (!target.ok()) return target.status();
    next_plane_index_offset_ =
        std::max(next_plane_index_offset_, plane_idx + 1);
    ++num_planes_;
    auto state = std::make_unique<PlaneState>();
    state->plane = plane;
    state->visitor = std::make_unique<XChunkPlaneVisitor>(&state->plane);
    state->pid = target->pid;
    state->host_id = target->host_id;
    state->is_host_or_subprocess = target->is_host_or_subprocess;
    if (state->is_host_or_subprocess) {
      ++open_host_planes_[state->host_id];
    }
    state->name_refs.assign(plane.event_names_size(), 0);
    PlaneState* state_ptr = state.get();
    planes_.emplace(plane_idx, std::move(state));
    if (plane.lines().empty() && target->is_host_or_subprocess) {
      const ProcessAndDevice resolved =
          UpsertProcessAndDevice(state_ptr->pid, plane.process_name(),
                                 /*overwrite_existing=*/false);
      state_ptr->is_dynamic_host_plane = true;
      ++resolved.process.open_dynamic_planes;
    } else if (!plane.lines().empty()) {
      const ProcessAndDevice resolved =
          UpsertProcessAndDevice(state_ptr->pid, plane.process_name(),
                                 /*overwrite_existing=*/false);
      for (const XChunkLine& raw_line : state_ptr->plane.lines()) {
        if (state_ptr->lines.contains(raw_line.line_id())) {
          continue;
        }
        LineState line_state = InitLineState(
            *state_ptr, &raw_line, /*dynamic_line=*/nullptr, &resolved);
        const int64_t line_id = line_state.line.Id();
        state_ptr->lines.emplace(line_id, std::move(line_state));
      }
    }
    return absl::OkStatus();
  }

  absl::Status AddEvents(const XChunkEvents& chunk) {
    const uint32_t plane_idx = plane_index_offset_ + chunk.plane_index();
    auto plane_it = planes_.find(plane_idx);
    if (plane_it == planes_.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          ended_planes_.contains(plane_idx)
              ? "XChunkEvents after XChunkPlaneEnd for plane index "
              : "XChunkEvents for unknown plane index ",
          plane_idx));
    }
    PlaneState& plane = *plane_it->second;
    if (!chunk.new_event_names_vec.empty()) {
      if (!chunk.new_event_display_names_vec.empty() &&
          plane.plane.event_display_names_size() <
              plane.plane.event_names_size()) {
        plane.plane.event_display_names_vec.resize(
            plane.plane.event_names_size());
      }
      for (size_t i = 0; i < chunk.new_event_names_vec.size(); ++i) {
        const int64_t next_id =
            i < chunk.new_event_metadata_ids_vec.size()
                ? chunk.new_event_metadata_ids_vec[i]
                : (plane.plane.event_metadata_ids().empty()
                       ? 1
                       : plane.plane.event_metadata_ids().back() + 1);
        const absl::string_view display_name =
            i < chunk.new_event_display_names_vec.size()
                ? absl::string_view(chunk.new_event_display_names_vec[i])
                : absl::string_view();
        plane.plane.AddEventMetadata(next_id, chunk.new_event_names_vec[i],
                                     display_name);
      }
    } else {
      for (const std::string& dname : chunk.new_event_display_names_vec) {
        plane.plane.add_event_display_names(dname);
      }
    }
    for (size_t i = 0; i < chunk.new_stat_names_vec.size(); ++i) {
      const int64_t next_id =
          i < chunk.new_stat_metadata_ids_vec.size()
              ? chunk.new_stat_metadata_ids_vec[i]
              : (plane.plane.stat_metadata_ids().empty()
                     ? 1
                     : plane.plane.stat_metadata_ids().back() + 1);
      plane.plane.AddStatMetadata(next_id, chunk.new_stat_names_vec[i]);
    }

    const uint32_t n = chunk.num_events();
    if (chunk.offset_ps_deltas_size() < n || chunk.duration_ps_size() < n ||
        chunk.event_metadata_index_size() < n) {
      return absl::InvalidArgumentError(
          "XChunkEvents dense column size is smaller than num_events");
    }
    // `ForEachEvent` bounds sparse cursors by `event_index_size()` only, and
    // `SparseColumn` exposes its vectors publicly, so reject columns whose
    // values and event indices disagree before reading them.
    auto sparse_sizes_match = [](const auto& column) {
      return column.values_size() == column.event_index_size();
    };
    if (!sparse_sizes_match(chunk.flow()) ||
        !sparse_sizes_match(chunk.group_id()) ||
        !sparse_sizes_match(chunk.name_override()) ||
        !sparse_sizes_match(chunk.counter_uint64()) ||
        !sparse_sizes_match(chunk.counter_double())) {
      return absl::InvalidArgumentError(
          "XChunkEvents sparse column has mismatched values and event indices");
    }
    const size_t num_event_names = plane.plane.event_names_size();
    for (uint32_t i = 0; i < n; ++i) {
      if (chunk.event_metadata_index(i) >= num_event_names) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Out-of-range event_metadata_index ", chunk.event_metadata_index(i),
            " (event_names_size=", num_event_names, ")"));
      }
    }
    if (plane.name_refs.size() < num_event_names) {
      plane.name_refs.resize(num_event_names, 0);
    }

    auto line_it = plane.lines.find(chunk.line_id());
    if (line_it == plane.lines.end()) {
      auto dyn_line = std::make_unique<XChunkLine>();
      if (chunk.line_info.has_value()) {
        *dyn_line = *chunk.line_info;
      } else {
        std::string line_name;
        if (chunk.line_id() == tsl::profiler::kThreadIdSource) {
          line_name = std::string(tsl::profiler::kSourceLineName);
        } else if (chunk.line_id() == tsl::profiler::kThreadIdTfNameScope) {
          line_name = std::string(tsl::profiler::kTensorFlowNameScopeLineName);
        } else if (chunk.line_id() == tsl::profiler::kThreadIdTfOp) {
          line_name = std::string(tsl::profiler::kTensorFlowOpLineName);
        } else if (options_.dynamic_line_name_fn) {
          line_name =
              std::string(options_.dynamic_line_name_fn(chunk.line_id()));
        }
        if (line_name.empty()) {
          line_name = absl::StrCat("line_", chunk.line_id());
        }
        dyn_line->set_line_id(chunk.line_id());
        dyn_line->set_display_id(chunk.line_id());
        dyn_line->set_name(line_name);
        dyn_line->set_display_name(line_name);
      }

      const XChunkLine* raw_dyn_line = dyn_line.get();
      auto [inserted_it, _] = plane.lines.emplace(
          chunk.line_id(),
          InitLineState(plane, raw_dyn_line, std::move(dyn_line)));
      line_it = inserted_it;
    } else {
      MaybeRebaseTrackLineStart(chunk, line_it->second);
    }

    LineState& line_state = line_it->second;
    if (line_state.skip) return absl::OkStatus();
    Process& process = processes_[line_state.pid];
    const XChunkPlaneVisitor& plane_visitor = *plane.visitor;
    const bool track_unrebased_events =
        line_state.dynamic_line != nullptr &&
        line_state.dynamic_line->timestamp_ns() == 0;
    const uint64_t line_base_ps =
        SaturateNanoToUnsignedPico(line_state.line.TimestampNs());

    auto populate_event_timestamp = [&](const XChunkEventVisitor& visitor,
                                        Event& event) {
      const int64_t off_ps = visitor.OffsetPs();
      if (track_unrebased_events && off_ps < 0) {
        event.flags |= kNegativeUnrebasedOffset;
        event.timestamp_ps = static_cast<uint64_t>(off_ps);
      } else if (off_ps >= 0) {
        event.timestamp_ps =
            SaturateAddU64(line_base_ps, static_cast<uint64_t>(off_ps));
      } else {
        const uint64_t neg_mag = static_cast<uint64_t>(-(off_ps + 1)) + 1ULL;
        event.timestamp_ps =
            line_base_ps >= neg_mag ? line_base_ps - neg_mag : 0;
      }
    };

    auto record_named_unrebased = [&](NamedTrack& named, size_t named_idx) {
      if (!track_unrebased_events) return;
      if (!line_state.unrebased_named_ranges.empty() &&
          line_state.unrebased_named_ranges.back().track == &named &&
          line_state.unrebased_named_ranges.back().clear_epoch ==
              named.clear_epoch &&
          line_state.unrebased_named_ranges.back().end_idx == named_idx) {
        line_state.unrebased_named_ranges.back().end_idx = named_idx + 1;
      } else {
        line_state.unrebased_named_ranges.push_back(
            {&named, named.clear_epoch, named_idx, named_idx + 1});
      }
    };

    if (line_state.counter_line) {
      ForEachEvent(plane_visitor, line_state.line, chunk,
                   [&](const XChunkEventVisitor& visitor) {
                     if (!visitor.counter_uint64 && !visitor.counter_double) {
                       // Counter events without a single numeric argument
                       // are dropped by the legacy converter.
                       return;
                     }
                     Event event;
                     populate_event_timestamp(visitor, event);
                     if (visitor.counter_uint64) {
                       event.flags |= kCounterUint64;
                       event.counter.u64 = *visitor.counter_uint64;
                     } else {
                       event.flags |= kCounterDouble;
                       event.counter.d = *visitor.counter_double;
                     }
                     NamedTrack& track =
                         GetNamedTrack(process, visitor.TraceViewerName(),
                                       /*is_async=*/false);
                     track.counter_tid = line_state.tid;
                     ExpandSpan(event);
                     const size_t named_idx = track.events.size();
                     track.events.push_back(event);
                     record_named_unrebased(track, named_idx);
                     MarkNamedTrackDirty(line_state.pid, process, track);
                     ++num_events_;
                   });
    } else {
      Track& track = process.tracks[line_state.tid];
      const size_t start_track_idx = track.events.size();
      track.events.reserve(start_track_idx + n);
      if (!line_state.has_upfront_num_events && n > 0) {
        tensorflow::profiler::Resource& resource =
            (*(*trace_.mutable_devices())[line_state.pid]
                  .mutable_resources())[line_state.tid];
        resource.set_num_events(resource.num_events() + n);
      }
      ForEachEvent(
          plane_visitor, line_state.line, chunk,
          [&](const XChunkEventVisitor& visitor) {
            Event event;
            populate_event_timestamp(visitor, event);
            event.duration_ps = visitor.RawDurationPs();
            event.name_ref = EventNameRef(plane, visitor);
            if (visitor.group_id) {
              event.flags |= kHasGroupId;
              event.group_id = *visitor.group_id;
            }
            ExpandSpan(event);
            ++num_events_;
            if (visitor.flow) {
              event.flags |= kHasFlow;
              event.flow_id = visitor.flow->Id();
              event.flow_entry_type = static_cast<uint8_t>(
                  FlowEntryTypeFromDirection(visitor.flow->Direction()));
              event.flow_category =
                  static_cast<uint8_t>(visitor.flow->Category());
              if (visitor.is_async) {
                event.counter.async_tid = line_state.tid;
                NamedTrack& async_track =
                    GetNamedTrack(process, visitor.TraceViewerName(),
                                  /*is_async=*/true);
                const size_t named_idx = async_track.events.size();
                async_track.events.push_back(event);
                record_named_unrebased(async_track, named_idx);
                MarkNamedTrackDirty(line_state.pid, process, async_track);
                return;
              }
            }
            track.events.push_back(event);
            MarkTrackDirty(line_state.pid, process, line_state.tid, track);
          });
      if (track_unrebased_events && track.events.size() > start_track_idx) {
        line_state.unrebased_track_ranges.push_back(
            {track.clear_epoch, start_track_idx, track.events.size()});
      }
    }

    if (chunk.last_chunk() && !line_state.complete) {
      line_state.complete = true;
      if (line_state.counter_line) {
        --process.pending_counter_lines;
      } else {
        --process.tracks[line_state.tid].pending_lines;
        --process.pending_track_lines;
      }
    }
    return absl::OkStatus();
  }

  NamedTrack& GetNamedTrack(Process& process, absl::string_view name,
                            bool is_async) {
    absl::flat_hash_map<std::string, NamedTrack*>& by_name =
        is_async ? process.async_tracks_by_name
                 : process.counter_tracks_by_name;
    auto it = by_name.find(name);
    if (it != by_name.end()) return *it->second;
    auto track = std::make_unique<NamedTrack>();
    track->name = std::string(name);
    track->is_async = is_async;
    track->insertion_order = static_cast<uint32_t>(process.named_tracks.size());
    NamedTrack* ptr = track.get();
    process.named_tracks.push_back(std::move(track));
    by_name.emplace(ptr->name, ptr);
    return *ptr;
  }

  void MergeExpectedTimespan(const XChunkStreamHeader& header) {
    static constexpr uint64_t kMaxTs = std::numeric_limits<uint64_t>::max() / 2;
    if (!header.has_expected_start_ps() || !header.has_expected_end_ps()) {
      return;
    }
    const uint64_t start = header.expected_start_ps();
    const uint64_t end = header.expected_end_ps();
    if (start > end || end > kMaxTs) return;
    hint_min_timestamp_ps_ = MinOptional(hint_min_timestamp_ps_, start);
    hint_max_timestamp_ps_ = MaxOptional(hint_max_timestamp_ps_, end);
  }

  // Mirrors ExpandTraceSpan in trace_events_util.cc.
  void ExpandSpan(const Event& event) {
    // A cancellation is never laid out, so it does not bound the trace.
    if (IsCancelPiece(event.duration_ps)) return;
    static constexpr uint64_t kMaxTs = std::numeric_limits<uint64_t>::max() / 2;
    const uint64_t begin =
        (event.flags & kNegativeUnrebasedOffset) ? 0ULL : event.timestamp_ps;
    const uint64_t dur_ps = event.duration_ps & kDurationValueMask;
    const uint64_t end = SaturateAddU64(begin, dur_ps);
    if (begin <= kMaxTs &&
        (!trace_.has_min_timestamp_ps() || begin < trace_.min_timestamp_ps())) {
      trace_.set_min_timestamp_ps(begin);
    }
    if (end <= kMaxTs &&
        (!trace_.has_max_timestamp_ps() || end > trace_.max_timestamp_ps())) {
      trace_.set_max_timestamp_ps(end);
    }
  }

  void RecordFlushedSpan(absl::Span<const Event> events) {
    static constexpr uint64_t kMaxTs = std::numeric_limits<uint64_t>::max() / 2;
    for (const Event& event : events) {
      if (IsCancelPiece(event.duration_ps)) continue;
      const uint64_t begin =
          (event.flags & kNegativeUnrebasedOffset) ? 0ULL : event.timestamp_ps;
      const uint64_t dur_ps = event.duration_ps & kDurationValueMask;
      const uint64_t end = SaturateAddU64(begin, dur_ps);
      if (begin <= kMaxTs && (!flushed_min_timestamp_ps_.has_value() ||
                              begin < *flushed_min_timestamp_ps_)) {
        flushed_min_timestamp_ps_ = begin;
      }
      if (end <= kMaxTs && (!flushed_max_timestamp_ps_.has_value() ||
                            end > *flushed_max_timestamp_ps_)) {
        flushed_max_timestamp_ps_ = end;
      }
    }
  }

  void RecomputeTraceSpan() {
    trace_.clear_min_timestamp_ps();
    trace_.clear_max_timestamp_ps();
    if (flushed_min_timestamp_ps_.has_value()) {
      trace_.set_min_timestamp_ps(*flushed_min_timestamp_ps_);
    }
    if (flushed_max_timestamp_ps_.has_value()) {
      trace_.set_max_timestamp_ps(*flushed_max_timestamp_ps_);
    }
    for (const auto& [pid, process] : processes_) {
      for (const auto& named_track : process.named_tracks) {
        for (const Event& ev : named_track->events) {
          ExpandSpan(ev);
        }
      }
      for (const auto& [tid, track] : process.tracks) {
        for (const Event& ev : track.events) {
          ExpandSpan(ev);
        }
      }
    }
  }

  uint32_t EventNameRef(PlaneState& plane, const XChunkEventVisitor& visitor) {
    if (visitor.name_override) {
      return delta_converter_.InternString(*visitor.name_override);
    }
    uint32_t& ref = plane.name_refs[visitor.metadata_index];
    if (ref == 0) {
      ref = delta_converter_.InternString(
          visitor.HasDisplayName() ? visitor.DisplayName() : visitor.Name());
    }
    return ref;
  }

  Filters SetUpFilters(bool clamp_to_trace_bounds) {
    Filters filters;
    filters.options_filter =
        CreateTraceEventsFilterFromTraceOptions(options_.trace_options);
    filters.options_filter->SetUp(trace_);
    filters.visibility_filter = std::make_unique<TraceVisibilityFilter>(
        TraceViewerVisibility::Window::FromEndPoints(options_.start_time_ps,
                                                     options_.end_time_ps),
        options_.resolution, options_.trace_options);
    if (!clamp_to_trace_bounds &&
        (options_.start_time_ps > 0 || options_.end_time_ps.has_value())) {
      tensorflow::profiler::Trace unclamped_trace = trace_;
      unclamped_trace.clear_min_timestamp_ps();
      unclamped_trace.clear_max_timestamp_ps();
      filters.visibility_filter->SetUp(unclamped_trace);
    } else {
      filters.visibility_filter->SetUp(trace_);
    }
    return filters;
  }

  static bool ShouldIncludeSparseFlowId(const Event& event, bool is_async) {
    if ((event.flags & kHasFlow) == 0 || event.flow_id == 0) return false;
    if (!is_async) return true;
    return (event.duration_ps & kDurationValueMask) == 0 ||
           event.flow_entry_type != static_cast<uint8_t>(TraceEvent::FLOW_NONE);
  }

  static bool HasSparseFlowMetadata(const Event& event, bool include_flow_id) {
    if ((event.flags & kHasFlow) == 0) return false;
    const tsl::profiler::ContextType type =
        tsl::profiler::GetSafeContextType(event.flow_category);
    const bool has_non_generic_category =
        type != tsl::profiler::ContextType::kGeneric &&
        type != tsl::profiler::ContextType::kLegacy;
    return include_flow_id || has_non_generic_category;
  }

  void PopulateFlowMetadataOnly(const Event& event, bool include_flow_id,
                                xprof::TraceEventMetadata* metadata) {
    delta_converter_.PopulateFlowAndGroupMetadata(
        include_flow_id ? std::optional<uint64_t>(event.flow_id) : std::nullopt,
        std::optional<uint32_t>(event.flow_category),
        /*group_id=*/std::nullopt, metadata);
  }

  void AppendSparseEventMetadataAndRleGroupId(
      const Event& event, bool is_async, uint32_t emitted_index,
      tensorflow::profiler::GroupIdRunBuilder& group_id_runs,
      xprof::TraceEventSeries* series) {
    const int64_t group_id = (event.flags & kHasGroupId) ? event.group_id : -1;
    group_id_runs.Add(group_id, series);
    const bool include_flow_id = ShouldIncludeSparseFlowId(event, is_async);
    if (HasSparseFlowMetadata(event, include_flow_id)) {
      PopulateFlowMetadataOnly(event, include_flow_id,
                               series->add_event_metadata());
      series->add_event_metadata_indices(emitted_index);
    }
  }

  static uint64_t EffectiveTimestampPs(const Event& event) {
    return (event.flags & kNegativeUnrebasedOffset) ? 0ULL : event.timestamp_ps;
  }

  static uint64_t ClampedFilterDurationPs(uint64_t ts_ps, uint64_t dur_ps) {
    return std::min(dur_ps, std::numeric_limits<uint64_t>::max() - ts_ps);
  }

  // Fills the reusable legacy TraceEvent with the fields the filters read.
  void FillFilterEvent(const Event& event, bool set_name,
                       TraceEvent* filter_event) const {
    if (set_name) {
      filter_event->set_name(
          std::string(delta_converter_.InternedString(event.name_ref)));
    }
    const uint64_t ts_ps = EffectiveTimestampPs(event);
    filter_event->set_timestamp_ps(ts_ps);
    const uint64_t dur_ps =
        ClampedFilterDurationPs(ts_ps, event.duration_ps & kDurationValueMask);
    if (dur_ps != 0) {
      filter_event->set_duration_ps(dur_ps);
    } else {
      filter_event->clear_duration_ps();
    }
    if (event.flags & kHasFlow) {
      filter_event->set_flow_id(event.flow_id);
      filter_event->set_flow_entry_type(
          static_cast<TraceEvent::FlowEntryType>(event.flow_entry_type));
    } else {
      filter_event->clear_flow_id();
      filter_event->clear_flow_entry_type();
    }
    if (event.flags & kHasGroupId) {
      filter_event->set_group_id(event.group_id);
    } else {
      filter_event->clear_group_id();
    }
  }

  void PopulateEventMetadata(const Event& event,
                             xprof::TraceEventMetadata* metadata) {
    const bool has_flow = (event.flags & kHasFlow) != 0;
    const bool has_group_id = (event.flags & kHasGroupId) != 0;
    delta_converter_.PopulateFlowAndGroupMetadata(
        has_flow ? std::optional<uint64_t>(event.flow_id) : std::nullopt,
        has_flow ? std::optional<uint32_t>(event.flow_category) : std::nullopt,
        has_group_id ? std::optional<int64_t>(event.group_id) : std::nullopt,
        metadata);
  }

  // Returns whether to emit `event`, the cancellation of a split span, of
  // `dur_ps` (without phase bits). It removes begin pieces the client may
  // have already, so it is kept whenever it overlaps `visible_window`: it is
  // not downsampled (which would leave those pieces drawn) and takes no row,
  // and as its begin pieces are shorter, an upper duration bound of a custom
  // filter does not drop it.
  bool KeepCancel(const Event& event, uint64_t dur_ps, bool has_custom_filter,
                  const TraceViewerVisibility::Window& visible_window,
                  Filters& filters) const {
    const uint64_t ts_ps = EffectiveTimestampPs(event);
    if (!visible_window.Overlaps(
            Timespan(ts_ps, ClampedFilterDurationPs(ts_ps, dur_ps)))) {
      return false;
    }
    // The track passed `options_filter` already without a custom filter.
    if (!has_custom_filter) return true;
    TraceEvent& filter_event = filters.event;
    FillFilterEvent(event, /*set_name=*/true, &filter_event);
    if (!filters.options_filter->Filter(filter_event)) return true;
    filter_event.clear_duration_ps();
    return !filters.options_filter->Filter(filter_event);
  }

  // Returns which pieces of split spans in `events`, sorted by effective
  // timestamp, are superseded by another piece of their span: at each
  // timestamp, one piece per span (name) is kept, the closing piece, else the
  // longest preview (see `SplitPieceRank()`), whatever their durations, so a
  // cancellation always wins. Empty if `events` has no pieces of split spans.
  static std::vector<bool> SupersededSplitPieces(
      absl::Span<const Event> events) {
    std::vector<bool> superseded;
    // The kept piece of each span (name) at the current timestamp.
    std::vector<std::pair<uint32_t, size_t>> kept_at_ts;
    for (size_t i = 0; i < events.size(); ++i) {
      const Event& piece = events[i];
      if (i == 0 ||
          EffectiveTimestampPs(piece) != EffectiveTimestampPs(events[i - 1])) {
        kept_at_ts.clear();
      }
      if ((piece.duration_ps & kDurationPhaseMask) == 0) continue;
      if (superseded.empty()) superseded.resize(events.size(), false);
      auto it = absl::c_find_if(kept_at_ts, [&](const auto& kept) {
        return kept.first == piece.name_ref;
      });
      if (it == kept_at_ts.end()) {
        kept_at_ts.emplace_back(piece.name_ref, i);
        continue;
      }
      const Event& kept = events[it->second];
      const int piece_rank = SplitPieceRank(piece.duration_ps);
      const int kept_rank = SplitPieceRank(kept.duration_ps);
      if (piece_rank < kept_rank ||
          (piece_rank == kept_rank &&
           (piece.duration_ps & kDurationValueMask) >
               (kept.duration_ps & kDurationValueMask))) {
        superseded[it->second] = true;
        it->second = i;
      } else {
        superseded[i] = true;
      }
    }
    return superseded;
  }

  void EmitCompleteTrack(uint32_t pid, uint64_t tid, Track& track,
                         Filters& filters, FrameSplitter& frames) {
    if (track.events.empty()) return;
    TraceEvent& filter_event = filters.event;
    filter_event.Clear();
    filter_event.set_device_id(pid);
    filter_event.set_resource_id(tid);

    const bool has_custom_filter =
        options_.trace_options.trace_filter_config.has_value() ||
        !options_.trace_options.selected_group_ids.empty();
    if (!has_custom_filter && filters.options_filter->Filter(filter_event)) {
      return;
    }

    auto cmp = [this](const Event& a, const Event& b) {
      const uint64_t ts_a = EffectiveTimestampPs(a);
      const uint64_t ts_b = EffectiveTimestampPs(b);
      if (ts_a != ts_b) return ts_a < ts_b;
      const uint64_t dur_a = a.duration_ps & kDurationValueMask;
      const uint64_t dur_b = b.duration_ps & kDurationValueMask;
      if (dur_a != dur_b) return dur_a > dur_b;
      if (a.name_ref != b.name_ref)
        return delta_converter_.InternedString(a.name_ref) <
               delta_converter_.InternedString(b.name_ref);
      // Only for a deterministic order: `SupersededSplitPieces()` picks the
      // piece kept for each split span.
      return SplitPieceRank(a.duration_ps) < SplitPieceRank(b.duration_ps);
    };
    if (!absl::c_is_sorted(track.events, cmp)) {
      absl::c_stable_sort(track.events, cmp);
    }

    const bool zero_resolution =
        (filters.visibility_filter->ResolutionPs() == 0);
    const TraceViewerVisibility::Window& visible_window =
        filters.visibility_filter->VisibleWindow();

    xprof::TraceEventSeries* series = nullptr;
    uint64_t last_timestamp_ps = 0;
    const std::vector<bool> superseded = SupersededSplitPieces(track.events);
    tensorflow::profiler::GroupIdRunBuilder group_id_runs;
    uint32_t emitted_index = 0;
    for (size_t event_idx = 0; event_idx < track.events.size(); ++event_idx) {
      const Event& event = track.events[event_idx];
      if (!superseded.empty() && superseded[event_idx]) continue;
      const uint64_t ts_ps = EffectiveTimestampPs(event);
      const uint64_t dur_ps = event.duration_ps & kDurationValueMask;
      if (IsCancelPiece(event.duration_ps)) {
        if (!KeepCancel(event, dur_ps, has_custom_filter, visible_window,
                        filters)) {
          continue;
        }
      } else if (!has_custom_filter && (event.flags & kHasFlow) == 0 &&
                 zero_resolution) {
        if (!visible_window.Overlaps(
                Timespan(ts_ps, ClampedFilterDurationPs(ts_ps, dur_ps)))) {
          continue;
        }
      } else {
        FillFilterEvent(event, has_custom_filter, &filter_event);
        if (filters.Drop()) continue;
      }
      // Only split a series between events with different timestamps.
      if ((series == nullptr || ts_ps != last_timestamp_ps) &&
          frames.ShouldStartNewFrame()) {
        if (options_.sparse_event_metadata && series != nullptr) {
          group_id_runs.Flush(series);
        }
        frames.MaybeStartNewFrame();
        series = nullptr;
        last_timestamp_ps = 0;
        emitted_index = 0;
      }
      if (series == nullptr) {
        series = frames.current()->add_complete_events();
        series->mutable_metadata()->set_process_id(pid);
        series->mutable_metadata()->set_thread_id(
            tensorflow::profiler::ToWireThreadId(
                tid, options_.emit_64bit_thread_ids));
        last_timestamp_ps = 0;
        if (zero_resolution) {
          const int reserve_n = static_cast<int>(std::min(
              track.events.size() - event_idx, frames.remaining_capacity()));
          series->mutable_deltas()->Reserve(reserve_n);
          series->mutable_durations()->Reserve(reserve_n);
          series->mutable_name_refs()->Reserve(reserve_n);
          if (!options_.sparse_event_metadata) {
            series->mutable_event_metadata()->Reserve(reserve_n);
          }
        }
      }
      series->add_deltas(ts_ps - last_timestamp_ps);
      last_timestamp_ps = ts_ps;
      series->add_durations(event.duration_ps);
      series->add_name_refs(event.name_ref);
      if (options_.sparse_event_metadata) {
        AppendSparseEventMetadataAndRleGroupId(
            event, /*is_async=*/false, emitted_index, group_id_runs, series);
      } else {
        PopulateEventMetadata(event, series->add_event_metadata());
      }
      ++emitted_index;
      frames.CountEvent();
    }
    if (options_.sparse_event_metadata && series != nullptr) {
      group_id_runs.Flush(series);
    }
  }

  void EmitNamedTrack(uint32_t pid, NamedTrack& track, Filters& filters,
                      FrameSplitter& frames) {
    if (track.events.empty()) return;
    auto cmp = [](const Event& a, const Event& b) {
      const uint64_t ts_a = EffectiveTimestampPs(a);
      const uint64_t ts_b = EffectiveTimestampPs(b);
      if (ts_a != ts_b) return ts_a < ts_b;
      return (a.duration_ps & kDurationValueMask) >
             (b.duration_ps & kDurationValueMask);
    };
    if (!absl::c_is_sorted(track.events, cmp)) {
      absl::c_stable_sort(track.events, cmp);
    }
    const bool is_async = track.is_async;
    const bool use_sparse = is_async && options_.sparse_event_metadata;
    TraceEvent& filter_event = filters.event;
    filter_event.Clear();
    filter_event.set_device_id(pid);
    filter_event.set_name(track.name);
    xprof::TraceEventSeries* series = nullptr;
    uint64_t last_timestamp_ps = 0;
    tensorflow::profiler::GroupIdRunBuilder group_id_runs;
    uint32_t emitted_index = 0;
    // Zero-duration async Begin/End pairs (matched by `flow_id`; the name is
    // the track's) still open in the current series slice. Frontends pair
    // them only within one series for `flow_id == 0` and on N-1 clients, so
    // cuts are deferred while a pair is open, up to the hard async cap.
    absl::flat_hash_set<uint64_t> open_zero_duration_flows;
    for (const Event& event : track.events) {
      FillFilterEvent(event, /*set_name=*/false, &filter_event);
      if (filters.Drop()) continue;
      const uint64_t ts_ps = EffectiveTimestampPs(event);
      const bool defer_for_open_async_pair =
          !open_zero_duration_flows.empty() && !frames.AtHardAsyncCap();
      // Only split a series between events with different timestamps.
      if ((series == nullptr || ts_ps != last_timestamp_ps) &&
          frames.ShouldStartNewFrame() && !defer_for_open_async_pair) {
        if (use_sparse && series != nullptr) {
          group_id_runs.Flush(series);
        }
        frames.MaybeStartNewFrame();
        series = nullptr;
        last_timestamp_ps = 0;
        emitted_index = 0;
        open_zero_duration_flows.clear();
      }
      if (is_async && event.duration_ps == 0 &&
          !open_zero_duration_flows.erase(event.flow_id)) {
        open_zero_duration_flows.insert(event.flow_id);
      }
      if (series == nullptr) {
        series = is_async ? frames.current()->add_async_events()
                          : frames.current()->add_counter_events();
        series->mutable_metadata()->set_process_id(pid);
        series->mutable_metadata()->set_name_ref(
            delta_converter_.InternString(track.name));
        last_timestamp_ps = 0;
      }
      series->add_deltas(ts_ps - last_timestamp_ps);
      last_timestamp_ps = ts_ps;
      if (is_async) {
        series->add_durations(event.duration_ps);
        if (use_sparse) {
          AppendSparseEventMetadataAndRleGroupId(
              event, /*is_async=*/true, emitted_index, group_id_runs, series);
        } else {
          PopulateEventMetadata(event, series->add_event_metadata());
        }
      } else {
        xprof::TraceEventMetadata* metadata = series->add_event_metadata();
        if (event.flags & kCounterDouble) {
          metadata->set_counter_value_double(event.counter.d);
        } else {
          metadata->set_counter_value_uint64(event.counter.u64);
        }
      }
      ++emitted_index;
      frames.CountEvent();
    }
    if (use_sparse && series != nullptr) {
      group_id_runs.Flush(series);
    }
  }

  void AnnounceProcess(uint32_t pid, Process& process,
                       bool force_announce_process,
                       absl::FunctionRef<xprof::TraceMetadata*()> metadata) {
    auto dev_it = trace_.devices().find(pid);
    if (dev_it == trace_.devices().end()) return;
    const tensorflow::profiler::Device& device = dev_it->second;

    const bool has_unannounced_tids = !process.unannounced_tids.empty();
    if (!has_unannounced_tids && !process.name_updated &&
        (process.announced || !force_announce_process)) {
      return;
    }

    process.announced = true;
    process.name_updated = false;
    xprof::Process* out = metadata()->add_processes();
    out->set_id(pid);
    out->set_name(device.name());
    out->set_sort_index(pid);
    const bool sort_by_name =
        options_.sort_threads_by_name_fn
            ? options_.sort_threads_by_name_fn(device.name())
            : (!IsGpuDeviceName(device.name()) &&
               !IsTpuCoreDeviceName(device.name()));
    for (const uint64_t tid : process.unannounced_tids) {
      const tensorflow::profiler::Resource& resource =
          device.resources().at(tid);
      process.tracks.at(tid).announced = true;
      xprof::Thread* thread = out->add_threads();
      const uint64_t wire_tid = tensorflow::profiler::ToWireThreadId(
          tid, options_.emit_64bit_thread_ids);
      thread->set_id(wire_tid);
      thread->set_name(resource.name());
      if (!sort_by_name) thread->set_sort_index(wire_tid);
    }
    process.unannounced_tids.clear();
  }

  // Shifts buffered events belonging strictly to `line_state` when a dynamic
  // line initially had `timestamp_ns == 0` and a later chunk supplies a
  // positive line start timestamp.
  void MaybeRebaseTrackLineStart(const XChunkEvents& chunk,
                                 LineState& line_state) {
    if (!chunk.line_info.has_value() || line_state.dynamic_line == nullptr ||
        line_state.dynamic_line->timestamp_ns() != 0 ||
        chunk.line_info->timestamp_ns() == 0) {
      return;
    }
    const int64_t new_ts_ns = chunk.line_info->timestamp_ns();
    const int64_t clamped_ts_ns = std::max<int64_t>(0, new_ts_ns);
    if (clamped_ts_ns == 0) return;

    line_state.dynamic_line->set_timestamp_ns(clamped_ts_ns);
    if (line_state.skip) {
      line_state.unrebased_track_ranges.clear();
      line_state.unrebased_named_ranges.clear();
      return;
    }

    const uint64_t base_delta_ps = SaturateNanoToUnsignedPico(clamped_ts_ns);
    auto add_rebased_ts = [base_delta_ps](Event& ev) {
      if (ev.flags & kNegativeUnrebasedOffset) {
        ev.flags &= ~kNegativeUnrebasedOffset;
        const int64_t signed_off = static_cast<int64_t>(ev.timestamp_ps);
        const uint64_t neg_mag =
            static_cast<uint64_t>(-(signed_off + 1)) + 1ULL;
        ev.timestamp_ps =
            base_delta_ps >= neg_mag ? base_delta_ps - neg_mag : 0;
        return;
      }
      ev.timestamp_ps = SaturateAddU64(ev.timestamp_ps, base_delta_ps);
    };

    auto proc_it = processes_.find(line_state.pid);
    if (proc_it != processes_.end()) {
      Process& line_proc = proc_it->second;
      bool adjusted = false;
      if (auto track_it = line_proc.tracks.find(line_state.tid);
          track_it != line_proc.tracks.end()) {
        Track& track = track_it->second;
        for (const TrackEventRange& range : line_state.unrebased_track_ranges) {
          if (range.clear_epoch != track.clear_epoch) continue;
          const size_t end = std::min(range.end_idx, track.events.size());
          for (size_t idx = range.start_idx; idx < end; ++idx) {
            add_rebased_ts(track.events[idx]);
            adjusted = true;
          }
        }
      }
      for (const NamedTrackEventRange& range :
           line_state.unrebased_named_ranges) {
        if (range.track == nullptr ||
            range.clear_epoch != range.track->clear_epoch) {
          continue;
        }
        const size_t end = std::min(range.end_idx, range.track->events.size());
        for (size_t idx = range.start_idx; idx < end; ++idx) {
          add_rebased_ts(range.track->events[idx]);
          adjusted = true;
        }
      }
      if (adjusted) {
        RecomputeTraceSpan();
      }
    }
    line_state.unrebased_track_ranges.clear();
    line_state.unrebased_named_ranges.clear();
  }

  void RelocateNamedTracksByTid(
      uint32_t src_pid, Process& src_proc,
      const absl::flat_hash_map<uint64_t, uint32_t>& tid_to_dst_pid) {
    if (tid_to_dst_pid.empty() || src_proc.named_tracks.empty()) {
      return;
    }
    std::erase_if(
        src_proc.named_tracks, [&](std::unique_ptr<NamedTrack>& track) {
          if (!track->is_async) {
            if (!track->counter_tid.has_value()) return false;
            auto dst_it = tid_to_dst_pid.find(*track->counter_tid);
            if (dst_it == tid_to_dst_pid.end() || dst_it->second == src_pid) {
              return false;
            }
            const uint32_t dst_pid = dst_it->second;
            Process& dst_proc = processes_.at(dst_pid);
            NamedTrack& dst_track =
                GetNamedTrack(dst_proc, track->name, /*is_async=*/false);
            dst_track.counter_tid = track->counter_tid;
            if (dst_track.events.empty()) {
              dst_track.events = std::move(track->events);
            } else {
              dst_track.events.insert(dst_track.events.end(),
                                      track->events.begin(),
                                      track->events.end());
            }
            if (!dst_track.events.empty()) {
              MarkNamedTrackDirty(dst_pid, dst_proc, dst_track);
            }
            src_proc.counter_tracks_by_name.erase(track->name);
            return true;
          }
          absl::flat_hash_map<uint32_t, NamedTrack*> dst_tracks;
          std::erase_if(track->events, [&](const Event& ev) {
            auto dst_it = tid_to_dst_pid.find(ev.counter.async_tid);
            if (dst_it == tid_to_dst_pid.end()) return false;
            const uint32_t dst_pid = dst_it->second;
            if (dst_pid == src_pid) return false;
            NamedTrack*& dst_track = dst_tracks[dst_pid];
            if (dst_track == nullptr) {
              dst_track = &GetNamedTrack(processes_.at(dst_pid), track->name,
                                         /*is_async=*/true);
            }
            dst_track->events.push_back(ev);
            return true;
          });
          for (const auto& [dst_pid, dst_track] : dst_tracks) {
            if (!dst_track->events.empty()) {
              MarkNamedTrackDirty(dst_pid, processes_.at(dst_pid), *dst_track);
            }
          }
          if (track->events.empty()) {
            src_proc.async_tracks_by_name.erase(track->name);
            return true;
          }
          return false;
        });
    src_proc.dirty_named_tracks.clear();
    for (const auto& remaining : src_proc.named_tracks) {
      if (remaining->events.empty()) {
        remaining->dirty = false;
      } else if (remaining->dirty) {
        src_proc.dirty_named_tracks.push_back(remaining.get());
      }
    }
  }

  static void MergeResource(tensorflow::profiler::Resource src,
                            tensorflow::profiler::Resource* dst) {
    if (!dst->has_resource_id()) {
      *dst = std::move(src);
      return;
    }
    if (dst->name().empty() || (GetThreadPoolName(dst->name()).empty() &&
                                !GetThreadPoolName(src.name()).empty())) {
      dst->set_name(src.name());
    }
    dst->set_num_events(dst->num_events() + src.num_events());
  }

  static void MergeTrack(Track src, Track* dst) {
    if (dst->events.empty()) {
      dst->events = std::move(src.events);
    } else {
      dst->events.insert(dst->events.end(), src.events.begin(),
                         src.events.end());
    }
    dst->pending_lines += src.pending_lines;
  }

  void EraseProcessIfEmpty(uint32_t pid) {
    auto proc_it = processes_.find(pid);
    auto* devices = trace_.mutable_devices();
    auto dev_it = devices->find(pid);
    if (proc_it != processes_.end() && dev_it != devices->end() &&
        dev_it->second.resources().empty() && proc_it->second.tracks.empty() &&
        proc_it->second.named_tracks.empty() &&
        !HasPendingLines(proc_it->second) && !proc_it->second.announced) {
      processes_.erase(proc_it);
      devices->erase(dev_it);
      dirty_pids_.erase(pid);
    }
  }

  void MoveThreadsBetweenProcesses(
      uint32_t src_pid,
      const absl::flat_hash_map<uint64_t, uint32_t>& tid_to_dst_pid) {
    if (tid_to_dst_pid.empty()) return;
    auto* devices = trace_.mutable_devices();
    for (const auto& [tid, dst_pid] : tid_to_dst_pid) {
      if (dst_pid == src_pid) continue;
      (void)(*devices)[dst_pid];
      (void)processes_[dst_pid];
    }
    if (auto src_dev_it = devices->find(src_pid);
        src_dev_it != devices->end()) {
      auto* src_res = src_dev_it->second.mutable_resources();
      for (const auto& [tid, dst_pid] : tid_to_dst_pid) {
        if (dst_pid == src_pid) continue;
        if (auto res_it = src_res->find(tid); res_it != src_res->end()) {
          MergeResource(std::move(res_it->second),
                        &(*(*devices)[dst_pid].mutable_resources())[tid]);
          src_res->erase(res_it);
        }
      }
    }
    if (auto src_proc_it = processes_.find(src_pid);
        src_proc_it != processes_.end()) {
      Process& src_proc = src_proc_it->second;
      for (const auto& [tid, dst_pid] : tid_to_dst_pid) {
        if (dst_pid == src_pid) continue;
        if (auto track_it = src_proc.tracks.find(tid);
            track_it != src_proc.tracks.end()) {
          Track src_track = std::move(track_it->second);
          src_proc.pending_track_lines -= src_track.pending_lines;
          src_proc.unannounced_tids.erase(tid);
          src_proc.tracks.erase(track_it);
          Process& dst_proc = processes_[dst_pid];
          Track& dst_track = dst_proc.tracks[tid];
          dst_proc.pending_track_lines += src_track.pending_lines;
          MergeTrack(std::move(src_track), &dst_track);
          if (devices->at(dst_pid).resources().contains(tid)) {
            RegisterTrackUnannounced(dst_pid, dst_proc, tid, dst_track);
          }
          if (!dst_track.events.empty()) {
            MarkTrackDirty(dst_pid, dst_proc, tid, dst_track);
          }
        }
      }
      std::erase_if(src_proc.dirty_tids, [&](uint64_t tid) {
        return !src_proc.tracks.contains(tid);
      });
      RelocateNamedTracksByTid(src_pid, src_proc, tid_to_dst_pid);
    }
  }

  void RelocateRemainingProcessState(uint32_t src_pid, uint32_t default_pid,
                                     absl::string_view src_proc_name) {
    if (auto rem_proc_it = processes_.find(src_pid);
        rem_proc_it != processes_.end()) {
      const Process& check_proc = rem_proc_it->second;
      if (!check_proc.named_tracks.empty() || HasPendingLines(check_proc) ||
          check_proc.announced) {
        UpsertProcessAndDevice(default_pid, src_proc_name,
                               /*overwrite_existing=*/false);
        rem_proc_it = processes_.find(src_pid);
        Process& src_proc = rem_proc_it->second;
        Process& dst_proc = processes_[default_pid];
        dst_proc.open_dynamic_planes += src_proc.open_dynamic_planes;
        dst_proc.pending_counter_lines += src_proc.pending_counter_lines;
        dst_proc.announced = dst_proc.announced || src_proc.announced;
        for (auto& named : src_proc.named_tracks) {
          NamedTrack& dst =
              GetNamedTrack(dst_proc, named->name, named->is_async);
          dst.events.insert(dst.events.end(), named->events.begin(),
                            named->events.end());
          named->events.clear();
          if (!dst.events.empty()) {
            MarkNamedTrackDirty(default_pid, dst_proc, dst);
          }
        }
      }
      processes_.erase(rem_proc_it);
      dirty_pids_.erase(src_pid);
    }
    trace_.mutable_devices()->erase(src_pid);
  }

  void GroupHostProcessThreads(int host_id, uint32_t src_pid, int& pid_offset) {
    auto proc_it = processes_.find(src_pid);
    auto dev_it = trace_.devices().find(src_pid);
    if (proc_it == processes_.end() || dev_it == trace_.devices().end()) {
      ++pid_offset;
      return;
    }
    const std::string src_proc_name = proc_it->second.name;
    const absl::string_view hostname = ExtractHostnamePrefix(src_proc_name);

    std::vector<HostThread> threads;
    threads.reserve(dev_it->second.resources_size() +
                    proc_it->second.non_resource_grouper_lines.size());
    for (const auto& [tid, res] : dev_it->second.resources()) {
      threads.push_back({.tid = tid, .name = res.name()});
    }
    for (const auto& [tid, name] : proc_it->second.non_resource_grouper_lines) {
      if (!dev_it->second.resources().contains(tid)) {
        threads.push_back({.tid = tid, .name = name});
      }
    }
    const HostThreadPoolPartition partition =
        PartitionHostThreadsByPool(host_id, pid_offset, threads);
    pid_offset += partition.pids_used;

    absl::flat_hash_map<uint64_t, uint32_t> tid_to_dst_pid;
    for (const HostThreadPool& pool : partition.pools) {
      const uint32_t pool_pid = pool.pid;
      UpsertProcessAndDevice(pool_pid, absl::StrCat(hostname, " ", pool.name),
                             /*overwrite_existing=*/true);
      for (uint64_t tid : pool.tids) {
        tid_to_dst_pid.emplace(tid, pool_pid);
      }
    }

    const uint32_t default_pid = partition.default_pid;
    if (default_pid != src_pid) {
      bool has_fallback = false;
      for (const HostThread& thread : threads) {
        if (tid_to_dst_pid.emplace(thread.tid, default_pid).second) {
          has_fallback = true;
        }
      }
      if (has_fallback) {
        UpsertProcessAndDevice(default_pid, src_proc_name,
                               /*overwrite_existing=*/false);
      }
    }

    MoveThreadsBetweenProcesses(src_pid, tid_to_dst_pid);

    if (default_pid != src_pid) {
      RelocateRemainingProcessState(src_pid, default_pid, src_proc_name);
      EraseProcessIfEmpty(default_pid);
    } else {
      EraseProcessIfEmpty(src_pid);
    }
  }

  void RegroupHostThreadsForHost(int host_id) {
    if (!regrouped_hosts_.insert(host_id).second) return;
    int pid_offset = 0;
    const uint32_t main_pid = HostThreadsProcessId(host_id);
    GroupHostProcessThreads(host_id, main_pid, pid_offset);
    if (auto sub_it = host_subprocesses_.find(host_id);
        sub_it != host_subprocesses_.end()) {
      for (const auto& [proc_name, staging_pid] : sub_it->second) {
        GroupHostProcessThreads(host_id, staging_pid, pid_offset);
      }
    }
  }

  void RegroupHostThreads() {
    DCHECK(planes_.empty());
    for (int host_id : hosts_with_host_threads_) {
      RegroupHostThreadsForHost(host_id);
    }
  }

  XChunkTraceDataOptions options_;
  DeltaSeriesStringTable delta_converter_;
  uint32_t plane_index_offset_ = 0;
  uint32_t next_plane_index_offset_ = 0;
  uint32_t next_staging_pid_ = kFirstStagingPid;
  absl::btree_set<int> hosts_with_host_threads_;
  absl::flat_hash_map<int, int> open_host_planes_;
  absl::flat_hash_map<int, absl::btree_map<std::string, uint32_t>>
      host_subprocesses_;
  absl::flat_hash_set<int> regrouped_hosts_;
  absl::flat_hash_map<uint32_t /*plane_index*/, std::unique_ptr<PlaneState>>
      planes_;
  absl::flat_hash_set<uint32_t /*plane_index*/> ended_planes_;
  absl::btree_map<uint32_t /*pid*/, Process> processes_;
  absl::btree_set<uint32_t /*pid*/> dirty_pids_;
  tensorflow::profiler::Trace trace_;
  std::optional<uint64_t> flushed_min_timestamp_ps_;
  std::optional<uint64_t> flushed_max_timestamp_ps_;
  std::optional<uint64_t> hint_min_timestamp_ps_;
  std::optional<uint64_t> hint_max_timestamp_ps_;
  size_t num_events_ = 0;
  size_t num_planes_ = 0;
  bool magic_emitted_ = false;
  bool final_frame_emitted_ = false;
  std::optional<TraceDeviceType> last_details_device_type_;
};

XChunkTraceDataFrame::XChunkTraceDataFrame()
    : arena_(std::make_unique<tsl::protobuf::Arena>()),
      response_(tsl::protobuf::Arena::Create<xprof::TraceDataResponse>(
          arena_.get())) {}

XChunkTraceDataFrame::XChunkTraceDataFrame(
    XChunkTraceDataFrame&& other) noexcept
    : arena_(std::move(other.arena_)),
      response_(std::exchange(other.response_, nullptr)) {}

XChunkTraceDataFrame& XChunkTraceDataFrame::operator=(
    XChunkTraceDataFrame&& other) noexcept {
  if (this != &other) {
    arena_ = std::move(other.arena_);
    response_ = std::exchange(other.response_, nullptr);
  }
  return *this;
}

XChunkTraceDataBuilder::XChunkTraceDataBuilder(
    const XChunkTraceDataOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

XChunkTraceDataBuilder::~XChunkTraceDataBuilder() = default;

absl::Status XChunkTraceDataBuilder::Consume(const XChunk& chunk) {
  return impl_->Consume(chunk);
}

std::optional<xprof::TraceDataResponse> XChunkTraceDataBuilder::Flush() {
  return impl_->Flush();
}

absl::StatusOr<xprof::TraceDataResponse> XChunkTraceDataBuilder::Finish() {
  return impl_->Finish();
}

absl::StatusOr<std::string> XChunkTraceDataBuilder::FinishCompressed() {
  return impl_->FinishCompressed();
}

absl::StatusOr<std::string> XChunkTraceDataBuilder::FlushCompressedFrame(
    bool is_final) {
  return impl_->FlushCompressedFrame(is_final);
}

absl::StatusOr<std::vector<XChunkTraceDataFrame>>
XChunkTraceDataBuilder::FlushFrames(FlushMode mode,
                                    size_t max_events_per_frame) {
  return impl_->FlushFrames(mode, max_events_per_frame);
}

size_t XChunkTraceDataBuilder::num_events() const {
  return impl_->num_events();
}

size_t XChunkTraceDataBuilder::num_planes() const {
  return impl_->num_planes();
}

bool XChunkTraceDataBuilder::streaming() const { return impl_->streaming(); }

void RemapTraceDataResponseStrings(
    xprof::TraceDataResponse* response,
    tensorflow::profiler::DeltaSeriesStringTable* string_table) {
  std::vector<uint32_t> id_map(response->interned_strings_size(), 0);
  for (int i = 0; i < response->interned_strings_size(); ++i) {
    id_map[i] = string_table->InternString(response->interned_strings(i));
  }
  auto remap_id = [&id_map](uint32_t ref) -> uint32_t {
    return ref < id_map.size() ? id_map[ref] : 0;
  };
  auto remap_series_list = [&remap_id](tsl::protobuf::RepeatedPtrField<
                                       xprof::TraceEventSeries>* series_list) {
    for (xprof::TraceEventSeries& series : *series_list) {
      if (series.has_metadata()) {
        xprof::TraceEventSeriesMetadata* series_metadata =
            series.mutable_metadata();
        if (series_metadata->name_ref() != 0) {
          series_metadata->set_name_ref(remap_id(series_metadata->name_ref()));
        }
        if (series_metadata->has_event_stats_ref()) {
          series_metadata->set_event_stats_ref(
              remap_id(series_metadata->event_stats_ref()));
        }
      }
      for (int i = 0; i < series.name_refs_size(); ++i) {
        if (series.name_refs(i) != 0) {
          series.set_name_refs(i, remap_id(series.name_refs(i)));
        }
      }
      for (xprof::TraceEventMetadata& event_metadata :
           *series.mutable_event_metadata()) {
        if (event_metadata.flow_category() != 0) {
          event_metadata.set_flow_category(
              remap_id(event_metadata.flow_category()));
        }
        if (event_metadata.hlo_op_ref() != 0) {
          event_metadata.set_hlo_op_ref(remap_id(event_metadata.hlo_op_ref()));
        }
        if (event_metadata.hlo_module_ref() != 0) {
          event_metadata.set_hlo_module_ref(
              remap_id(event_metadata.hlo_module_ref()));
        }
      }
    }
  };
  remap_series_list(response->mutable_complete_events());
  remap_series_list(response->mutable_counter_events());
  remap_series_list(response->mutable_async_events());
  response->clear_interned_strings();
}

size_t CountTraceDataResponseEvents(const xprof::TraceDataResponse& response) {
  size_t total = 0;
  for (const xprof::TraceEventSeries& s : response.complete_events()) {
    total += static_cast<size_t>(s.deltas_size());
  }
  for (const xprof::TraceEventSeries& s : response.async_events()) {
    total += static_cast<size_t>(s.deltas_size());
  }
  for (const xprof::TraceEventSeries& s : response.counter_events()) {
    total += static_cast<size_t>(s.deltas_size());
  }
  return total;
}

namespace {

// Moves the series in `src_list` into `frame`, calling `flush_frame` whenever
// `frame_events` reaches `max_events_per_frame`. Series that do not fit are
// sliced, and each slice resets its first delta to the slice's absolute start
// timestamp so frames stay self contained.
//
// When `preserve_async_pairs` is true, keeps series of at most
// `max_events_per_frame` events whole by flushing first, and defers mid-series
// cuts (up to `2 * max_events_per_frame` events per frame) while zero-duration
// `(name_ref, flow_id)` Begin/End pairs remain open: frontends pair
// zero-duration async events only within one series for `flow_id == 0` and
// on N-1 clients.
void AppendSlicedSeriesToFrames(
    tsl::protobuf::RepeatedPtrField<xprof::TraceEventSeries>* src_list,
    absl::FunctionRef<xprof::TraceEventSeries*(xprof::TraceDataResponse*)>
        add_dst_series,
    size_t max_events_per_frame, bool preserve_async_pairs,
    xprof::TraceDataResponse& frame, size_t& frame_events,
    absl::FunctionRef<void()> flush_frame) {
  const size_t frame_cap = max_events_per_frame;
  const size_t hard_async_cap =
      frame_cap > std::numeric_limits<size_t>::max() / 2
          ? std::numeric_limits<size_t>::max()
          : frame_cap * 2;
  for (xprof::TraceEventSeries& src : *src_list) {
    const int n = src.deltas_size();
    if (n == 0) continue;
    if (frame_events >= frame_cap) {
      flush_frame();
    }
    if (preserve_async_pairs && static_cast<size_t>(n) <= frame_cap &&
        frame_events > 0 && frame_events + static_cast<size_t>(n) > frame_cap) {
      flush_frame();
    }
    if (frame_events + static_cast<size_t>(n) <= frame_cap) {
      *add_dst_series(&frame) = std::move(src);
      frame_events += static_cast<size_t>(n);
      continue;
    }
    const bool has_durations = src.durations_size() > 0;
    const bool has_name_refs = src.name_refs_size() > 0;
    const bool has_sparse_event_metadata =
        src.event_metadata_indices_size() > 0;
    const bool has_dense_event_metadata =
        !has_sparse_event_metadata && src.event_metadata_size() > 0;
    const int sparse_meta_count =
        std::min(src.event_metadata_indices_size(), src.event_metadata_size());
    const int num_group_id_runs = std::min(src.group_id_run_values_size(),
                                           src.group_id_run_lengths_size());
    const uint32_t fallback_name_ref = src.metadata().name_ref();
    uint64_t running_ts_ps = 0;
    int pos = 0;
    int sparse_cursor = 0;
    int group_run_idx = 0;
    int group_run_offset = 0;
    while (pos < n) {
      if (frame_events >= frame_cap) {
        flush_frame();
      }
      const size_t remaining_in_frame = frame_cap - frame_events;
      int end_pos =
          pos + static_cast<int>(std::min<size_t>(static_cast<size_t>(n - pos),
                                                  remaining_in_frame));
      if (preserve_async_pairs) {
        // Tracks open zero-duration pairs per emitted slice so hard-cap cuts
        // never carry stale unmatched keys into subsequent frames.
        absl::flat_hash_set<std::pair<uint32_t, uint64_t>> open_async_keys;
        int key_sparse_cursor = sparse_cursor;
        auto update_open_key = [&](int idx) {
          const uint64_t dur = (has_durations && idx < src.durations_size())
                                   ? src.durations(idx)
                                   : 0;
          if (dur != 0) return;
          const uint32_t name_ref =
              (has_name_refs && idx < src.name_refs_size()) ? src.name_refs(idx)
                                                            : fallback_name_ref;
          uint64_t flow_id = 0;
          if (has_sparse_event_metadata) {
            while (key_sparse_cursor < sparse_meta_count &&
                   src.event_metadata_indices(key_sparse_cursor) < idx) {
              ++key_sparse_cursor;
            }
            if (key_sparse_cursor < sparse_meta_count &&
                src.event_metadata_indices(key_sparse_cursor) == idx) {
              flow_id = src.event_metadata(key_sparse_cursor).flow_id();
            }
          } else if (has_dense_event_metadata &&
                     idx < src.event_metadata_size()) {
            flow_id = src.event_metadata(idx).flow_id();
          }
          const std::pair<uint32_t, uint64_t> key{name_ref, flow_id};
          if (!open_async_keys.erase(key)) {
            open_async_keys.insert(key);
          }
        };
        for (int idx = pos; idx < end_pos; ++idx) {
          update_open_key(idx);
        }
        while (end_pos < n && !open_async_keys.empty() &&
               frame_events + static_cast<size_t>(end_pos - pos) <
                   hard_async_cap) {
          update_open_key(end_pos);
          ++end_pos;
        }
      }
      const int take = end_pos - pos;
      xprof::TraceEventSeries* dst = add_dst_series(&frame);
      if (src.has_metadata()) {
        *dst->mutable_metadata() = src.metadata();
      }
      dst->mutable_deltas()->Reserve(take);
      if (has_durations) dst->mutable_durations()->Reserve(take);
      if (has_name_refs) dst->mutable_name_refs()->Reserve(take);
      if (has_dense_event_metadata) {
        dst->mutable_event_metadata()->Reserve(take);
      }
      for (int idx = pos; idx < end_pos; ++idx) {
        const uint64_t delta = src.deltas(idx);
        running_ts_ps += delta;
        dst->add_deltas(idx == pos ? running_ts_ps : delta);
        if (has_durations && idx < src.durations_size()) {
          dst->add_durations(src.durations(idx));
        }
        if (has_name_refs && idx < src.name_refs_size()) {
          dst->add_name_refs(src.name_refs(idx));
        }
        if (has_dense_event_metadata && idx < src.event_metadata_size()) {
          *dst->add_event_metadata() =
              std::move(*src.mutable_event_metadata(idx));
        }
      }
      if (has_sparse_event_metadata) {
        // Indices are compared as signed `int32` and entries before `pos`
        // (non-canonical, unsorted input) are skipped.
        while (sparse_cursor < sparse_meta_count) {
          const int32_t meta_idx = src.event_metadata_indices(sparse_cursor);
          if (meta_idx >= end_pos) break;
          if (meta_idx >= pos) {
            dst->add_event_metadata_indices(meta_idx - pos);
            *dst->add_event_metadata() =
                std::move(*src.mutable_event_metadata(sparse_cursor));
          }
          ++sparse_cursor;
        }
      }
      if (num_group_id_runs > 0) {
        // Negative (non-canonical) run lengths count as empty runs.
        int remaining_for_runs = take;
        while (remaining_for_runs > 0 && group_run_idx < num_group_id_runs) {
          const int run_len =
              std::max<int32_t>(0, src.group_id_run_lengths(group_run_idx));
          const int avail = run_len - group_run_offset;
          if (avail <= 0) {
            ++group_run_idx;
            group_run_offset = 0;
            continue;
          }
          const int take_run = std::min(remaining_for_runs, avail);
          dst->add_group_id_run_values(src.group_id_run_values(group_run_idx));
          dst->add_group_id_run_lengths(take_run);
          remaining_for_runs -= take_run;
          group_run_offset += take_run;
          if (group_run_offset >= run_len) {
            ++group_run_idx;
            group_run_offset = 0;
          }
        }
      }
      pos = end_pos;
      frame_events += static_cast<size_t>(take);
    }
    src.Clear();
  }
}

}  // namespace

void SplitTraceDataResponseByMaxEvents(
    xprof::TraceDataResponse&& response, size_t max_events_per_frame,
    absl::FunctionRef<void(xprof::TraceDataResponse&&)> emit_frame) {
  if (max_events_per_frame == 0 ||
      CountTraceDataResponseEvents(response) <= max_events_per_frame) {
    emit_frame(std::move(response));
    return;
  }

  const bool has_start = response.has_full_timespan_start_ps();
  const bool has_end = response.has_full_timespan_end_ps();
  const uint64_t start_ps = response.full_timespan_start_ps();
  const uint64_t end_ps = response.full_timespan_end_ps();

  xprof::TraceDataResponse out;
  *out.mutable_interned_strings() =
      std::move(*response.mutable_interned_strings());
  *out.mutable_metadata() = std::move(*response.mutable_metadata());
  *out.mutable_details() = std::move(*response.mutable_details());
  if (has_start) out.set_full_timespan_start_ps(start_ps);
  if (has_end) out.set_full_timespan_end_ps(end_ps);

  size_t out_events = 0;
  auto flush_out = [&]() {
    if (out_events == 0 && out.metadata().processes().empty() &&
        out.details().empty() && out.interned_strings().empty()) {
      return;
    }
    emit_frame(std::move(out));
    out.Clear();
    if (has_start) out.set_full_timespan_start_ps(start_ps);
    if (has_end) out.set_full_timespan_end_ps(end_ps);
    out_events = 0;
  };

  AppendSlicedSeriesToFrames(
      response.mutable_complete_events(),
      [](xprof::TraceDataResponse* r) { return r->add_complete_events(); },
      max_events_per_frame, /*preserve_async_pairs=*/false, out, out_events,
      flush_out);
  AppendSlicedSeriesToFrames(
      response.mutable_async_events(),
      [](xprof::TraceDataResponse* r) { return r->add_async_events(); },
      max_events_per_frame, /*preserve_async_pairs=*/true, out, out_events,
      flush_out);
  AppendSlicedSeriesToFrames(
      response.mutable_counter_events(),
      [](xprof::TraceDataResponse* r) { return r->add_counter_events(); },
      max_events_per_frame, /*preserve_async_pairs=*/false, out, out_events,
      flush_out);
  flush_out();
}

absl::Status AppendCompressedFrame(
    const xprof::TraceDataResponse& frame, FrameHeaderMode header_mode,
    tensorflow::profiler::ZstdCompressorContext* absl_nullable zstd_ctx,
    std::string* absl_nullable out) {
  if (out == nullptr) {
    return absl::InvalidArgumentError("Output frame buffer is null.");
  }
  absl::StatusOr<std::string> compressed =
      tensorflow::profiler::SerializeTraceDataResponseHeaderFirst(frame,
                                                                  zstd_ctx);
  if (!compressed.ok()) return compressed.status();
  DCHECK_LE(compressed->size(),
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  if (header_mode == FrameHeaderMode::kIncludeMagicHeader) {
    out->append(tensorflow::profiler::kXChunkMagic.data(),
                tensorflow::profiler::kXChunkMagic.size());
  }
  const uint32_t frame_len = static_cast<uint32_t>(compressed->size());
  const char len_bytes[4] = {
      static_cast<char>(frame_len & 0xff),
      static_cast<char>((frame_len >> 8) & 0xff),
      static_cast<char>((frame_len >> 16) & 0xff),
      static_cast<char>((frame_len >> 24) & 0xff),
  };
  out->append(len_bytes, 4);
  out->append(*compressed);
  return absl::OkStatus();
}

void AppendEndOfStreamFrame(std::string* absl_nullable out) {
  if (out == nullptr) return;
  constexpr char kEndOfStreamFrame[4] = {0, 0, 0, 0};
  out->append(kEndOfStreamFrame, sizeof(kEndOfStreamFrame));
}

}  // namespace xchunk
}  // namespace xprof
