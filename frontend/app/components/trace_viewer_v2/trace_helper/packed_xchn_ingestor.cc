#include "frontend/app/components/trace_viewer_v2/trace_helper/packed_xchn_ingestor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/optimization.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "google/protobuf/arena.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_event_unpack.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

// Matches `internal::kMpmdUnrankedSortIndexBase` in data_provider_internal.h.
constexpr uint32_t kMpmdUnrankedSortIndexBase = 1u << 30;

// Counts contiguous 0..K-1 MPMD stage ranks in `metadata`, matching
// `internal::CountContiguousMpmdRanks`.
uint32_t CountContiguousMpmdRanks(const xprof::TraceMetadata& metadata) {
  absl::flat_hash_set<uint32_t> values;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  values.reserve(static_cast<size_t>(metadata.processes_size()));
  for (const xprof::Process& proc : metadata.processes()) {
    if (proc.has_sort_index()) {
      values.insert(proc.sort_index());
    }
  }
  uint32_t count = 0;
  while (values.contains(count)) {
    ++count;
  }
  return count;
}

}  // namespace

void PackedXchnIngestor::Begin(
    bool is_initial_load, bool recording_frame_summaries,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::optional<std::pair<Milliseconds, Milliseconds>> initial_full_timespan,
    bool initial_mpmd_pipeline_view) {
  Reset();
  active_ = true;
  is_initial_load_ = is_initial_load;
  recording_frame_summaries_ = recording_frame_summaries;
  visible_range_from_url_ = visible_range_from_url;
  full_timespan_ = initial_full_timespan;
  mpmd_pipeline_view_ = initial_mpmd_pipeline_view;
  if (initial_full_timespan.has_value() &&
      initial_full_timespan->first >= 0.0 &&
      initial_full_timespan->first <= initial_full_timespan->second) {
    const uint64_t start_ps =
        static_cast<uint64_t>(initial_full_timespan->first * 1e9);
    const uint64_t end_ps =
        static_cast<uint64_t>(initial_full_timespan->second * 1e9);
    accumulated_header_.set_full_timespan_start_ps(start_ps);
    accumulated_header_.set_full_timespan_end_ps(end_ps);
    min_observed_start_ps_ = std::min(min_observed_start_ps_, start_ps);
  }
  if (initial_mpmd_pipeline_view) {
    xprof::DetailItem* detail = accumulated_header_.add_details();
    detail->set_name("mpmd_pipeline_view");
    detail->set_value(true);
  }
}

void PackedXchnIngestor::AppendPayload(absl::string_view payload,
                                       size_t& next_enqueued_frame_index) {
  if (payload.empty()) return;
  if (absl::StartsWith(payload, tensorflow::profiler::kXChunkMagic)) {
    size_t offset = tensorflow::profiler::kXChunkMagic.size();
    while (offset + 4 <= payload.size()) {
      const uint32_t frame_len = ReadUint32LE(
          reinterpret_cast<const uint8_t*>(payload.data() + offset));
      offset += 4;
      if (frame_len == 0 || frame_len > payload.size() - offset) {
        return;
      }
      pending_compressed_frames_.emplace_back(
          next_enqueued_frame_index++,
          std::string(payload.data() + offset, frame_len));
      offset += frame_len;
    }
    return;
  }
  pending_compressed_frames_.emplace_back(
      next_enqueued_frame_index++, std::string(payload.data(), payload.size()));
}

StringRemapContext PackedXchnIngestor::MakeStringRemapContext() const {
  return StringRemapContext{
      .pool = cumulative_interned_strings_,
      .frame_remap = frame_strings_are_identity_
                         ? absl::Span<const uint32_t>{}
                         : absl::MakeConstSpan(frame_name_remap_),
  };
}

uint32_t PackedXchnIngestor::RemapStringRef(uint32_t raw_ref) const {
  if (ABSL_PREDICT_TRUE(frame_strings_are_identity_)) {
    return raw_ref < cumulative_interned_strings_.size() ? raw_ref : 0u;
  }
  return raw_ref < frame_name_remap_.size() ? frame_name_remap_[raw_ref] : 0u;
}

void PackedXchnIngestor::EnsureFrameSummarySlot(size_t frame_idx) {
  if (building_frame_summaries_.size() <= frame_idx) {
    building_frame_summaries_.resize(frame_idx + 1);
  }
}

void PackedXchnIngestor::RecordFrameBounds(size_t frame_idx, uint64_t start_ps,
                                           uint64_t end_ps) {
  if (!recording_frame_summaries_) return;
  EnsureFrameSummarySlot(frame_idx);
  XchnFrameSummary& summary = building_frame_summaries_[frame_idx];
  summary.min_start_ps = std::min(summary.min_start_ps, start_ps);
  summary.max_end_ps = std::max(summary.max_end_ps, end_ps);
  summary.has_non_split_bounds = true;
}

// Only closing pieces bound a frame. Closing `kDurationEnd` events carry the
// full `[start_ps, end_ps]` range and metadata standalone, so an earlier
// `kDurationBegin` preview intentionally does not widen its frame (preserving
// zoomed-refetch frame skipping); spans that never close are dropped. A
// `kDurationCancel` bounds its frame too, so that a refetch of a window
// covering the span it removes still reads it.
void PackedXchnIngestor::RecordSplitSpanBounds(uint64_t start_ps,
                                               uint64_t dur_ps,
                                               StreamedEventPhase phase,
                                               uint64_t& frame_min_start,
                                               uint64_t& frame_max_end,
                                               bool& frame_has_non_split) {
  if (phase == StreamedEventPhase::kDurationBegin) return;
  frame_min_start = std::min(frame_min_start, start_ps);
  frame_max_end = std::max(frame_max_end, start_ps + dur_ps);
  frame_has_non_split = true;
}

StagedPackedTrack* PackedXchnIngestor::GetOrCreateCompleteTrack(ProcessId pid,
                                                                ThreadId tid) {
  auto [it, inserted] = complete_tracks_.try_emplace({pid, tid}, nullptr);
  if (inserted) {
    it->second = std::make_unique<StagedPackedTrack>(pid, tid);
  }
  return it->second.get();
}

StagedPackedTrack* PackedXchnIngestor::GetOrCreateAsyncTrack(ProcessId pid,
                                                             uint32_t name_id,
                                                             ThreadId tid) {
  auto [it, inserted] = async_tracks_.try_emplace({pid, name_id}, nullptr);
  if (inserted) {
    it->second = std::make_unique<StagedPackedTrack>(
        pid, tid, TrackKind::kAsync, name_id);
  }
  return it->second.get();
}

void PackedXchnIngestor::MergeFrameHeaderMetadata(
    const xprof::TraceDataResponse& header) {
  if (header.has_full_timespan_start_ps() &&
      header.has_full_timespan_end_ps()) {
    const uint64_t start_ps = header.full_timespan_start_ps();
    const uint64_t end_ps = header.full_timespan_end_ps();
    if (start_ps <= end_ps) {
      accumulated_header_.set_full_timespan_start_ps(start_ps);
      accumulated_header_.set_full_timespan_end_ps(end_ps);
      min_observed_start_ps_ = std::min(min_observed_start_ps_, start_ps);
      full_timespan_ = std::make_pair(start_ps / 1e9, end_ps / 1e9);
      header_dirty_ = true;
    }
  }

  for (const xprof::DetailItem& detail : header.details()) {
    if (detail.name() == "mpmd_pipeline_view") {
      mpmd_pipeline_view_ = detail.value();
    }
    bool updated = false;
    for (xprof::DetailItem& existing : *accumulated_header_.mutable_details()) {
      if (existing.name() == detail.name()) {
        existing.set_value(detail.value());
        updated = true;
        break;
      }
    }
    if (!updated) {
      xprof::DetailItem* added = accumulated_header_.add_details();
      added->set_name(detail.name());
      added->set_value(detail.value());
    }
  }

  const bool overwrite_mpmd_ranks =
      mpmd_pipeline_view_ &&
      CountContiguousMpmdRanks(header.metadata()) >
          CountContiguousMpmdRanks(accumulated_header_.metadata());

  for (const xprof::Process& proc : header.metadata().processes()) {
    const ProcessId pid = proc.id();
    auto [proc_it, proc_inserted] = process_idx_by_pid_.try_emplace(pid, -1);
    if (proc_inserted) {
      proc_it->second = accumulated_header_.metadata().processes_size();
      xprof::Process* added =
          accumulated_header_.mutable_metadata()->add_processes();
      added->set_id(pid);
      header_dirty_ = true;
    }
    xprof::Process* dst_proc =
        accumulated_header_.mutable_metadata()->mutable_processes(
            proc_it->second);
    if (!proc.name().empty()) {
      dst_proc->set_name(proc.name());
    }
    if (proc.has_sort_index()) {
      const uint32_t sort_index = proc.sort_index();
      if (!mpmd_pipeline_view_) {
        dst_proc->set_sort_index(sort_index);
      } else if (sort_index >= kMpmdUnrankedSortIndexBase) {
        if (!dst_proc->has_sort_index()) {
          dst_proc->set_sort_index(sort_index);
        }
      } else if (overwrite_mpmd_ranks || !dst_proc->has_sort_index() ||
                 dst_proc->sort_index() >= kMpmdUnrankedSortIndexBase) {
        dst_proc->set_sort_index(sort_index);
      }
    }
    if (proc.has_htv_hints()) {
      *dst_proc->mutable_htv_hints() = proc.htv_hints();
    }
    for (const xprof::Thread& th : proc.threads()) {
      const ThreadId tid = th.id();
      auto [th_it, th_inserted] =
          thread_idx_by_pid_tid_.try_emplace({pid, tid}, -1);
      if (th_inserted) {
        th_it->second = dst_proc->threads_size();
        xprof::Thread* added_th = dst_proc->add_threads();
        added_th->set_id(tid);
        header_dirty_ = true;
      }
      xprof::Thread* dst_th = dst_proc->mutable_threads(th_it->second);
      if (!th.name().empty()) {
        dst_th->set_name(th.name());
      }
      if (th.has_sort_index()) {
        dst_th->set_sort_index(th.sort_index());
      }
      if (th.has_htv_hints()) {
        *dst_th->mutable_htv_hints() = th.htv_hints();
      }
    }
  }
}

void PackedXchnIngestor::MergeFrameStrings(
    xprof::TraceDataResponse& frame_header) {
  const int frame_str_count = frame_header.interned_strings_size();
  if (frame_str_count == 0) {
    frame_strings_are_identity_ = true;
    return;
  }
  if (cumulative_interned_strings_.empty() &&
      frame_header.interned_strings(0).empty()) {
    frame_strings_are_identity_ = true;
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    cumulative_interned_strings_.reserve(frame_str_count);
    for (std::string& s : *frame_header.mutable_interned_strings()) {
      cumulative_interned_strings_.push_back(std::move(s));
    }
    row_page_pool_.EnsureNameEpochCapacity(cumulative_interned_strings_.size());
    return;
  }
  if (!cumulative_interned_strings_.empty() &&
      !frame_header.interned_strings(0).empty()) {
    frame_strings_are_identity_ = true;
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    cumulative_interned_strings_.reserve(cumulative_interned_strings_.size() +
                                         frame_str_count);
    for (std::string& s : *frame_header.mutable_interned_strings()) {
      const uint32_t new_id =
          static_cast<uint32_t>(cumulative_interned_strings_.size());
      cumulative_interned_strings_.push_back(std::move(s));
      if (!string_to_id_.empty()) {
        string_to_id_.try_emplace(cumulative_interned_strings_.back(), new_id);
      }
    }
    row_page_pool_.EnsureNameEpochCapacity(cumulative_interned_strings_.size());
    return;
  }

  // Standalone per-frame string table: lazily intern into cumulative pool.
  if (cumulative_interned_strings_.empty()) {
    cumulative_interned_strings_.push_back("");
  }
  if (string_to_id_.empty()) {
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    string_to_id_.reserve(cumulative_interned_strings_.size() +
                          frame_str_count);
    for (uint32_t i = 0; i < cumulative_interned_strings_.size(); ++i) {
      string_to_id_.try_emplace(cumulative_interned_strings_[i], i);
    }
  }
  frame_strings_are_identity_ = false;
  frame_name_remap_.resize(frame_str_count);
  for (int i = 0; i < frame_str_count; ++i) {
    std::string& s = (*frame_header.mutable_interned_strings())[i];
    if (s.empty()) {
      frame_name_remap_[i] = 0u;
      continue;
    }
    if (const auto it = string_to_id_.find(s); it != string_to_id_.end()) {
      frame_name_remap_[i] = it->second;
    } else {
      const uint32_t new_id =
          static_cast<uint32_t>(cumulative_interned_strings_.size());
      cumulative_interned_strings_.push_back(std::move(s));
      string_to_id_.try_emplace(cumulative_interned_strings_.back(), new_id);
      frame_name_remap_[i] = new_id;
    }
  }
  row_page_pool_.EnsureNameEpochCapacity(cumulative_interned_strings_.size());
}

void PackedXchnIngestor::FinalizeActiveFrameSummary() {
  if (recording_frame_summaries_) {
    XchnFrameSummary& summary = building_frame_summaries_[active_frame_index_];
    if (active_frame_always_process_) {
      summary.always_process = true;
    }
    if (active_frame_has_non_split_) {
      summary.min_start_ps =
          std::min(summary.min_start_ps, active_frame_min_start_ps_);
      summary.max_end_ps =
          std::max(summary.max_end_ps, active_frame_max_end_ps_);
      summary.has_non_split_bounds = true;
    }
  }
  ClearActiveFrame();
}

void PackedXchnIngestor::ClearActiveFrame() {
  frame_active_ = false;
  has_active_wire_series_ = false;
  active_wire_cursor_.reset();
  active_wire_view_ = WireSeriesView{};
  active_series_ts_ps_ = 0;
  active_series_track_ = nullptr;
  complete_slice_buffers_.clear();
  async_slice_buffers_.clear();
  frame_header_.reset();
  next_complete_slice_idx_ = 0;
  next_async_slice_idx_ = 0;
  next_counter_idx_ = 0;
  active_frame_min_start_ps_ = std::numeric_limits<uint64_t>::max();
  active_frame_max_end_ps_ = 0;
  active_frame_has_non_split_ = false;
  active_frame_always_process_ = false;
  frame_strings_are_identity_ = true;
  frame_name_remap_.clear();
}

void PackedXchnIngestor::Reset() {
  ClearActiveFrame();
  active_ = false;
  is_initial_load_ = true;
  recording_frame_summaries_ = false;
  in_finish_drain_ = false;
  mpmd_pipeline_view_ = false;
  visible_range_from_url_.reset();
  full_timespan_.reset();
  pending_compressed_frames_.clear();
  std::vector<std::string>().swap(cumulative_interned_strings_);
  building_frame_summaries_.clear();
  active_frame_index_ = 0;
  track_events_unmarshaled_ = 0;
  frames_flushed_ = 0;
  last_progressive_flush_time_ = absl::InfinitePast();
  header_dirty_ = false;
  absl::flat_hash_set<ProcessId>().swap(dirty_pids_);
  absl::flat_hash_set<ProcessId>().swap(last_flushed_expanded_pids_);
  zstd_decompressor_.ReleaseBuffer();
  fallback_arena_.reset();
  std::vector<OwnedWireSliceBuffer>().swap(complete_slice_buffers_);
  std::vector<OwnedWireSliceBuffer>().swap(async_slice_buffers_);
  std::vector<uint32_t>().swap(frame_name_remap_);
  absl::flat_hash_map<std::string, uint32_t>().swap(string_to_id_);
  accumulated_header_ = xprof::TraceDataResponse{};
  absl::flat_hash_map<ProcessId, int>().swap(process_idx_by_pid_);
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, int>().swap(
      thread_idx_by_pid_tid_);
  for (auto& [_, track] : complete_tracks_) {
    track->Release(&row_page_pool_);
  }
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                      std::unique_ptr<StagedPackedTrack>>()
      .swap(complete_tracks_);
  for (auto& [_, track] : async_tracks_) {
    track->Release(&row_page_pool_);
  }
  absl::flat_hash_map<std::pair<ProcessId, uint32_t>,
                      std::unique_ptr<StagedPackedTrack>>()
      .swap(async_tracks_);
  absl::flat_hash_set<ProcessId>().swap(async_pids_);
  std::vector<CounterEvent>().swap(counters_);
  row_page_pool_.Clear();
  min_observed_start_ps_ = std::numeric_limits<uint64_t>::max();
  total_staged_events_ = 0;
  absl::flat_hash_map<PackedAsyncEventKey, OpenAsyncState>().swap(
      open_async_events_);
  absl::flat_hash_map<std::pair<ProcessId, std::string>, LastCounterSample>()
      .swap(last_counter_sample_);
}

PackedXchnIngestor::FrameActivationResult
PackedXchnIngestor::TryActivateCompressedFrame(
    DetailsCallback on_frame_details) {
  const size_t frame_idx = pending_compressed_frames_.front().first;
  std::string compressed = std::move(pending_compressed_frames_.front().second);
  pending_compressed_frames_.pop_front();

  complete_slice_buffers_.clear();
  async_slice_buffers_.clear();
  std::string non_complete_wire;
  IncrementalWireSplitter splitter(non_complete_wire, complete_slice_buffers_,
                                   async_slice_buffers_,
                                   max_decompressed_frame_bytes_,
                                   max_wire_slices_);
  const absl::Status decompress_status = zstd_decompressor_.DecompressStream(
      compressed, [&splitter](absl::string_view chunk) -> absl::Status {
        if (!splitter.OnChunk(chunk)) {
          return absl::InvalidArgumentError(
              "Malformed or over-budget protobuf wire stream.");
        }
        return absl::OkStatus();
      });
  std::string().swap(compressed);
  if (!decompress_status.ok() || !splitter.Finish()) {
    complete_slice_buffers_.clear();
    async_slice_buffers_.clear();
    zstd_decompressor_.ReleaseBuffer();
    return FrameActivationResult::kInvalid;
  }

  // Release the reusable 8 MiB decompression window immediately after multi-
  // window (> 8 MiB) frames so transient oversized frames leave zero window
  // footprint behind while steady <= 8 MiB frames reuse the window in place.
  // NOMUTANTS(ROR): Memory-trim threshold (8 MiB); both branches preserve
  // exact decoded frame state.
  if (splitter.total_received_bytes() >
      tensorflow::profiler::ZstdDecompressorContext::kDefaultBufferSize) {
    zstd_decompressor_.ReleaseBuffer();
  }

  auto frame_header = std::make_unique<xprof::TraceDataResponse>();
  const bool parsed_header = frame_header->ParseFromString(non_complete_wire);
  std::string().swap(non_complete_wire);
  if (!parsed_header) {
    complete_slice_buffers_.clear();
    async_slice_buffers_.clear();
    zstd_decompressor_.ReleaseBuffer();
    return FrameActivationResult::kInvalid;
  }

  active_frame_index_ = frame_idx;
  if (recording_frame_summaries_) {
    EnsureFrameSummarySlot(frame_idx);
  }

  if (frame_header->details_size() > 0) {
    on_frame_details(*frame_header);
  }
  MergeFrameHeaderMetadata(*frame_header);
  MergeFrameStrings(*frame_header);
  frame_header->clear_interned_strings();
  frame_header->clear_metadata();
  frame_header->clear_details();

  const bool has_events = !complete_slice_buffers_.empty() ||
                          !async_slice_buffers_.empty() ||
                          frame_header->counter_events_size() > 0;
  if (!has_events) {
    active_frame_always_process_ = true;
    FinalizeActiveFrameSummary();
    return FrameActivationResult::kHeaderOnly;
  }

  active_frame_always_process_ = false;
  frame_header_ = std::move(frame_header);
  frame_active_ = true;
  next_complete_slice_idx_ = 0;
  next_async_slice_idx_ = 0;
  next_counter_idx_ = 0;
  has_active_wire_series_ = false;
  return FrameActivationResult::kReady;
}

bool PackedXchnIngestor::ActivateNextCompressedFrame(
    DetailsCallback on_frame_details, bool& header_only_frame_activated) {
  header_only_frame_activated = false;
  ClearActiveFrame();
  FrameActivationResult status = FrameActivationResult::kInvalid;
  while (status == FrameActivationResult::kInvalid &&
         !pending_compressed_frames_.empty()) {
    status = TryActivateCompressedFrame(on_frame_details);
  }
  header_only_frame_activated = (status == FrameActivationResult::kHeaderOnly);
  return status != FrameActivationResult::kInvalid;
}

size_t PackedXchnIngestor::DrainCompleteSeriesFallback(
    absl::string_view series_wire) {
  if (!fallback_arena_.has_value()) {
    fallback_arena_.emplace();
  }
  xprof::TraceEventSeries* series =
      google::protobuf::Arena::Create<xprof::TraceEventSeries>(&*fallback_arena_);
  // TryParseWireSeriesView already validated ParseFromString and deltas > 0.
  (void)series->ParseFromString(series_wire);
  const ProcessId pid = series->metadata().process_id();
  const ThreadId tid = series->metadata().thread_id();
  const uint32_t default_name_ref = series->metadata().name_ref();
  StagedPackedTrack* track = GetOrCreateCompleteTrack(pid, tid);
  dirty_pids_.insert(pid);
  SeriesEventMetadataCursor meta_cursor(*series);
  const StringRemapContext strings = MakeStringRemapContext();
  FlowCategoryCache flow_cache;
  uint64_t cur_ts_ps = 0;
  size_t processed = 0;
  const int n = series->deltas_size();
  for (int i = 0; i < n; ++i) {
    cur_ts_ps =
        ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(series->deltas(i)));
    const uint64_t raw_dur_ps =
        i < series->durations_size() ? series->durations(i) : 0ULL;
    const DecodedDurationPhase decoded = DecodeDurationPhase(raw_dur_ps);
    const StreamedEventPhase phase = decoded.phase;
    const uint64_t dur_ps = decoded.dur_ps;
    if (phase == StreamedEventPhase::kComplete ||
        phase == StreamedEventPhase::kDurationEnd) {
      min_observed_start_ps_ = std::min(min_observed_start_ps_, cur_ts_ps);
    }

    const uint32_t raw_name_ref =
        i < series->name_refs_size() ? series->name_refs(i) : default_name_ref;
    const TrackEvent ev =
        (phase == StreamedEventPhase::kDurationCancel)
            ? TrackEvent{.ts_ps = cur_ts_ps,
                         .name_index = RemapStringRef(raw_name_ref)}
            : BuildTrackEventFromProtoMetadata(
                  cur_ts_ps, dur_ps, raw_name_ref, meta_cursor.RleGroupIdAt(i),
                  meta_cursor.MetadataAt(i), strings, flow_cache);
    if (ABSL_PREDICT_TRUE(phase == StreamedEventPhase::kComplete)) {
      active_frame_min_start_ps_ =
          std::min(active_frame_min_start_ps_, cur_ts_ps);
      active_frame_max_end_ps_ =
          std::max(active_frame_max_end_ps_, cur_ts_ps + dur_ps);
      active_frame_has_non_split_ = true;
    } else {
      RecordSplitSpanBounds(cur_ts_ps, dur_ps, phase,
                            active_frame_min_start_ps_,
                            active_frame_max_end_ps_,
                            active_frame_has_non_split_);
    }
    const uint64_t push_origin_ps =
        min_observed_start_ps_ == std::numeric_limits<uint64_t>::max()
            ? cur_ts_ps
            : min_observed_start_ps_;
    const size_t before = track->total_events();
    track->PushStreamedEvent(ev, phase, push_origin_ps, &row_page_pool_);
    total_staged_events_ += (track->total_events() - before);
    ++processed;
  }
  fallback_arena_->Reset();
  return processed;
}

size_t PackedXchnIngestor::StepCompleteWireChunk(size_t max_chunk_events) {
  WireSeriesCursor& cursor = *active_wire_cursor_;
  const size_t chunk = std::min(max_chunk_events, cursor.remaining_events());
  const ProcessId pid = active_wire_view_.process_id;
  const ThreadId tid = active_wire_view_.thread_id;
  StagedPackedTrack* track = active_series_track_;

  uint64_t cur_ts_ps = active_series_ts_ps_;
  uint64_t min_origin_ps = min_observed_start_ps_;
  uint64_t frame_min_start = active_frame_min_start_ps_;
  uint64_t frame_max_end = active_frame_max_end_ps_;
  bool frame_has_non_split = active_frame_has_non_split_;

  const StringRemapContext strings = MakeStringRemapContext();
  RowPagePool* const page_pool = &row_page_pool_;
  WireEventMetadata wire_meta;
  bool has_meta = false;
  FlowCategoryCache flow_cache;

  size_t processed = 0;
  size_t added_staged = 0;
  uint64_t delta_ps = 0;
  uint64_t raw_dur_ps = 0;
  uint32_t raw_name_ref = 0;
  int64_t group_id = -1;
  for (size_t i = 0; i < chunk; ++i) {
    if (ABSL_PREDICT_FALSE(!cursor.ReadNext(delta_ps, raw_dur_ps, raw_name_ref,
                                            group_id, &wire_meta, &has_meta))) {
      break;
    }
    if (ABSL_PREDICT_FALSE(track == nullptr)) {
      track = GetOrCreateCompleteTrack(pid, tid);
      active_series_track_ = track;
      dirty_pids_.insert(pid);
    }
    cur_ts_ps = ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(delta_ps));

    const DecodedDurationPhase decoded = DecodeDurationPhase(raw_dur_ps);
    const StreamedEventPhase phase = decoded.phase;
    const uint64_t dur_ps = decoded.dur_ps;

    if (ABSL_PREDICT_TRUE(phase == StreamedEventPhase::kComplete)) {
      if (ABSL_PREDICT_FALSE(cur_ts_ps < min_origin_ps)) {
        min_origin_ps = cur_ts_ps;
      }
      if (ABSL_PREDICT_FALSE(cur_ts_ps < frame_min_start)) {
        frame_min_start = cur_ts_ps;
      }
      const uint64_t end_ps = cur_ts_ps + dur_ps;
      if (end_ps > frame_max_end) {
        frame_max_end = end_ps;
      }
      frame_has_non_split = true;
      const TrackEvent ev = BuildTrackEventFromWireMetadata(
          cur_ts_ps, dur_ps, raw_name_ref, group_id, wire_meta, has_meta,
          strings, flow_cache);
      track->PushStreamedEvent(ev, StreamedEventPhase::kComplete, min_origin_ps,
                               page_pool);
      ++added_staged;
    } else {
      if (phase == StreamedEventPhase::kDurationEnd &&
          ABSL_PREDICT_FALSE(cur_ts_ps < min_origin_ps)) {
        min_origin_ps = cur_ts_ps;
      }
      const TrackEvent ev =
          (phase == StreamedEventPhase::kDurationCancel)
              ? TrackEvent{.ts_ps = cur_ts_ps,
                           .name_index = RemapStringRef(raw_name_ref)}
              : BuildTrackEventFromWireMetadata(
                    cur_ts_ps, dur_ps, raw_name_ref, group_id, wire_meta,
                    has_meta, strings, flow_cache);
      RecordSplitSpanBounds(cur_ts_ps, dur_ps, phase, frame_min_start,
                            frame_max_end, frame_has_non_split);
      const uint64_t push_origin_ps =
          min_origin_ps == std::numeric_limits<uint64_t>::max() ? cur_ts_ps
                                                                : min_origin_ps;
      const size_t before = track->total_events();
      track->PushStreamedEvent(ev, phase, push_origin_ps, page_pool);
      added_staged += (track->total_events() - before);
    }
    ++processed;
  }

  active_series_ts_ps_ = cur_ts_ps;
  min_observed_start_ps_ = min_origin_ps;
  active_frame_min_start_ps_ = frame_min_start;
  active_frame_max_end_ps_ = frame_max_end;
  active_frame_has_non_split_ = frame_has_non_split;
  total_staged_events_ += added_staged;
  return processed;
}

void PackedXchnIngestor::StageAsyncEvent(
    ProcessId pid, ThreadId tid, TrackEvent ev,
    absl::flat_hash_set<PackedAsyncEventKey>& inserted_this_call,
    absl::flat_hash_set<uint32_t>& seen_name_ids, size_t& emitted) {
  seen_name_ids.insert(ev.name_index);
  if (ev.dur_ps > 0) {
    StagedPackedTrack* track = GetOrCreateAsyncTrack(pid, ev.name_index, tid);
    min_observed_start_ps_ = std::min(min_observed_start_ps_, ev.ts_ps);
    active_frame_min_start_ps_ = std::min(active_frame_min_start_ps_, ev.ts_ps);
    active_frame_max_end_ps_ =
        std::max(active_frame_max_end_ps_, ev.ts_ps + ev.dur_ps);
    active_frame_has_non_split_ = true;
    dirty_pids_.insert(pid);
    track->PushStreamedEvent(ev, StreamedEventPhase::kComplete,
                             min_observed_start_ps_, &row_page_pool_);
    ++total_staged_events_;
    ++emitted;
  } else {
    const PackedAsyncEventKey key{pid, ev.name_index, ev.flow_id};
    const auto [it, inserted] = open_async_events_.try_emplace(
        key, OpenAsyncState{.ev = ev, .begin_frame_idx = active_frame_index_});
    if (inserted) {
      inserted_this_call.insert(key);
    } else if (ev.ts_ps != it->second.ev.ts_ps ||
               inserted_this_call.contains(key)) {
      TrackEvent& begin_ev = it->second.ev;
      const size_t begin_frame_idx = it->second.begin_frame_idx;
      if (ev.ts_ps < begin_ev.ts_ps) {
        std::swap(begin_ev.ts_ps, ev.ts_ps);
      }
      begin_ev.dur_ps = ev.ts_ps - begin_ev.ts_ps;
      constexpr int8_t kGenericCategory =
          static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
      if (ev.flow_category >= 0 &&
          (begin_ev.flow_category < 0 ||
           (begin_ev.flow_category == kGenericCategory &&
            ev.flow_category != kGenericCategory))) {
        begin_ev.flow_category = ev.flow_category;
      }
      if (begin_ev.uid == 0 && ev.uid != 0) {
        begin_ev.uid = ev.uid;
      }
      if (begin_ev.group_id < 0 && ev.group_id >= 0) {
        begin_ev.group_id = ev.group_id;
      }
      if (begin_ev.hlo_op_ref == 0 && ev.hlo_op_ref != 0) {
        begin_ev.hlo_op_ref = ev.hlo_op_ref;
      }
      if (begin_ev.hlo_module_ref == 0 && ev.hlo_module_ref != 0) {
        begin_ev.hlo_module_ref = ev.hlo_module_ref;
      }
      const uint64_t end_ps = begin_ev.ts_ps + begin_ev.dur_ps;
      active_frame_min_start_ps_ =
          std::min(active_frame_min_start_ps_, begin_ev.ts_ps);
      active_frame_max_end_ps_ = std::max(active_frame_max_end_ps_, end_ps);
      active_frame_has_non_split_ = true;
      if (begin_frame_idx != active_frame_index_) {
        RecordFrameBounds(begin_frame_idx, begin_ev.ts_ps, end_ps);
      }
      dirty_pids_.insert(pid);
      StagedPackedTrack* track =
          GetOrCreateAsyncTrack(pid, begin_ev.name_index, tid);
      min_observed_start_ps_ = std::min(min_observed_start_ps_, begin_ev.ts_ps);
      track->PushStreamedEvent(begin_ev, StreamedEventPhase::kComplete,
                               min_observed_start_ps_, &row_page_pool_);
      open_async_events_.erase(it);
      ++total_staged_events_;
      ++emitted;
    }
  }
}

size_t PackedXchnIngestor::ProcessAsyncSlice(absl::string_view async_wire) {
  WireSeriesView view;
  if (!TryParseWireSeriesView(async_wire, view, /*max_end_ps_out=*/nullptr,
                              WireSeriesScanMode::kDeferLastTsPs)) {
    return 0;
  }
  if (view.deltas_count == 0) {
    return 0;
  }
  const ProcessId pid = view.process_id;
  async_pids_.insert(pid);

  absl::flat_hash_set<PackedAsyncEventKey> inserted_this_call;
  absl::flat_hash_set<uint32_t> seen_name_ids;
  seen_name_ids.insert(RemapStringRef(view.series_name_ref));
  size_t emitted = 0;

  const StringRemapContext strings = MakeStringRemapContext();
  FlowCategoryCache flow_cache;
  if (ABSL_PREDICT_TRUE(view.can_stream_directly)) {
    const ThreadId tid = view.thread_id;
    WireSeriesCursor cursor(view);
    WireEventMetadata wire_meta;
    bool has_meta = false;
    uint64_t cur_ts_ps = 0;
    uint64_t delta_ps = 0;
    uint64_t dur_ps = 0;
    uint32_t raw_name_ref = 0;
    int64_t group_id = -1;
    while (cursor.ReadNext(delta_ps, dur_ps, raw_name_ref, group_id, &wire_meta,
                           &has_meta)) {
      cur_ts_ps = ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(delta_ps));
      StageAsyncEvent(pid, tid,
                      BuildTrackEventFromWireMetadata(
                          cur_ts_ps, duration_phase::StripPhaseBits(dur_ps),
                          raw_name_ref, group_id, wire_meta, has_meta, strings,
                          flow_cache),
                      inserted_this_call, seen_name_ids, emitted);
    }
  } else {
    if (!fallback_arena_.has_value()) {
      fallback_arena_.emplace();
    }
    xprof::TraceEventSeries* series =
        google::protobuf::Arena::Create<xprof::TraceEventSeries>(&*fallback_arena_);
    // TryParseWireSeriesView already validated ParseFromString(async_wire).
    (void)series->ParseFromString(async_wire);
    const ThreadId tid = series->metadata().thread_id();
    const uint32_t default_name_ref = series->metadata().name_ref();
    SeriesEventMetadataCursor meta_cursor(*series);
    uint64_t cur_ts_ps = 0;
    for (int i = 0; i < series->deltas_size(); ++i) {
      cur_ts_ps = ApplySignedDeltaPs(cur_ts_ps,
                                     static_cast<int64_t>(series->deltas(i)));
      const uint64_t dur_ps = duration_phase::StripPhaseBits(
          i < series->durations_size() ? series->durations(i) : 0ULL);
      const uint32_t raw_name_ref = i < series->name_refs_size()
                                        ? series->name_refs(i)
                                        : default_name_ref;
      StageAsyncEvent(
          pid, tid,
          BuildTrackEventFromProtoMetadata(
              cur_ts_ps, dur_ps, raw_name_ref, meta_cursor.RleGroupIdAt(i),
              meta_cursor.MetadataAt(i), strings, flow_cache),
          inserted_this_call, seen_name_ids, emitted);
    }
    fallback_arena_->Reset();
  }

  for (const uint32_t name_id : seen_name_ids) {
    open_async_events_.erase({pid, name_id, 0ULL});
  }
  return emitted;
}

PackedXchnIngestor::ProcessSortKey PackedXchnIngestor::MakeProcessSortKey(
    ProcessId pid) const {
  const uint32_t default_sort =
      mpmd_pipeline_view_ ? std::numeric_limits<uint32_t>::max() : 0U;
  const auto proc_it = process_idx_by_pid_.find(pid);
  if (proc_it == process_idx_by_pid_.end()) {
    return std::make_tuple(default_sort, /*missing_name=*/true,
                           absl::string_view(), pid);
  }
  const xprof::Process& proc =
      accumulated_header_.metadata().processes(proc_it->second);
  const uint32_t sort_index = proc.has_sort_index()
                                  ? static_cast<uint32_t>(proc.sort_index())
                                  : default_sort;
  return std::make_tuple(sort_index, proc.name().empty(),
                         absl::string_view(proc.name()), pid);
}

void PackedXchnIngestor::CollectExpandedVisiblePids(
    const DataProvider& data_provider, const Timeline& timeline,
    absl::flat_hash_set<ProcessId>& out_pids) const {
  const std::vector<Group>& groups = timeline.timeline_data().groups;
  if (!groups.empty()) {
    const absl::flat_hash_set<std::pair<ProcessId, ThreadId>> active_tracks =
        timeline.ComputeActiveTracksForFetch(/*include_vertical_margin=*/true);
    if (!active_tracks.empty()) {
      for (const auto& [pid, _] : active_tracks) {
        out_pids.insert(pid);
      }
    } else {
      for (const Group& group : groups) {
        if (group.nesting_level == kProcessNestingLevel && group.expanded) {
          out_pids.insert(group.pid);
        }
      }
    }
  } else {
    absl::btree_set<ProcessId> candidate_pids;
    for (const auto& [key, _] : complete_tracks_) {
      candidate_pids.insert(key.first);
    }
    for (const auto& [key, _] : async_tracks_) {
      candidate_pids.insert(key.first);
    }
    for (const CounterEvent& counter : counters_) {
      candidate_pids.insert(counter.pid);
    }
    if (data_provider.expand_all_processes_by_default()) {
      out_pids.insert(candidate_pids.begin(), candidate_pids.end());
    } else {
      for (const xprof::Process& proc :
           accumulated_header_.metadata().processes()) {
        if (proc.threads_size() > 0) {
          candidate_pids.insert(proc.id());
        }
      }
      std::optional<ProcessId> best_pid;
      ProcessSortKey best_key;
      for (const ProcessId pid : candidate_pids) {
        const ProcessSortKey key = MakeProcessSortKey(pid);
        if (!best_pid.has_value() || key < best_key) {
          best_key = key;
          best_pid = pid;
        }
      }
      if (best_pid.has_value()) {
        out_pids.insert(*best_pid);
      }
    }
  }
}

PackedXchnIngestor::ProgressiveSnapshotResult
PackedXchnIngestor::PublishProgressiveSnapshot(DataProvider& data_provider,
                                               Timeline& timeline) {
  absl::flat_hash_set<ProcessId> expanded_pids;
  CollectExpandedVisiblePids(data_provider, timeline, expanded_pids);
  const bool expanded_changed = expanded_pids != last_flushed_expanded_pids_;
  const bool has_dirty_expanded = absl::c_any_of(
      expanded_pids,
      [this](ProcessId pid) { return dirty_pids_.contains(pid); });
  if (!header_dirty_ && !expanded_changed && !has_dirty_expanded) {
    return ProgressiveSnapshotResult::kNothingDirty;
  }

  std::vector<StagedPackedTrack*> staged_complete;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without
  // reserve.
  staged_complete.reserve(complete_tracks_.size());
  for (const auto& [key, track] : complete_tracks_) {
    if (expanded_pids.contains(key.first)) {
      staged_complete.push_back(track.get());
    }
  }
  std::vector<StagedPackedTrack*> staged_async;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without
  // reserve.
  staged_async.reserve(async_tracks_.size());
  for (const auto& [key, track] : async_tracks_) {
    if (expanded_pids.contains(key.first)) {
      staged_async.push_back(track.get());
    }
  }
  std::vector<ProcessId> async_pids;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without
  // reserve.
  async_pids.reserve(async_pids_.size());
  for (const ProcessId pid : async_pids_) {
    if (expanded_pids.contains(pid)) {
      async_pids.push_back(pid);
    }
  }
  std::vector<CounterEvent> visible_counters;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without
  // reserve.
  visible_counters.reserve(counters_.size());
  for (const CounterEvent& counter : counters_) {
    if (expanded_pids.contains(counter.pid)) {
      visible_counters.push_back(counter);
    }
  }
  const bool flushed = data_provider.PublishPackedProgressiveSnapshot(
      accumulated_header_, cumulative_interned_strings_, staged_complete,
      staged_async, async_pids, visible_counters, full_timespan_,
      visible_range_from_url_, timeline);
  if (flushed) {
    header_dirty_ = false;
    for (const ProcessId pid : expanded_pids) {
      dirty_pids_.erase(pid);
    }
    last_flushed_expanded_pids_ = std::move(expanded_pids);
    return ProgressiveSnapshotResult::kPublished;
  }
  return ProgressiveSnapshotResult::kDeferred;
}

bool PackedXchnIngestor::Step(size_t max_events_per_step,
                              absl::Duration step_time_budget,
                              bool enforce_time_budget, ClockCallback now_fn,
                              DetailsCallback on_frame_details,
                              DataProvider& data_provider, Timeline& timeline) {
  const absl::Time step_deadline = (in_finish_drain_ || !enforce_time_budget)
                                       ? absl::InfiniteFuture()
                                       : (now_fn() + step_time_budget);
  const auto within_step_time_budget = [&](bool made_progress) -> bool {
    return !made_progress || now_fn() < step_deadline;
  };
  const auto progressive_flush_due = [&]() -> bool {
    if (frames_flushed_ == 0) {
      return true;
    }
    const absl::Time now = now_fn();
    return now < last_progressive_flush_time_ ||
           (now - last_progressive_flush_time_) >= kProgressiveSnapshotInterval;
  };

  // NOMUTANTS(AOR): Step chunk-size pacing hint; any positive value yields
  // identical staged events.
  constexpr size_t kPackedChunkEvents = 4096;
  size_t events_processed = 0;
  bool made_progress = false;

  while (events_processed < max_events_per_step &&
         within_step_time_budget(made_progress)) {
    if (!frame_active_) {
      // On initial loads, pause at frame boundaries whenever Frame 0 has not
      // yet flushed or the steady progressive snapshot interval has elapsed.
      if (!in_finish_drain_ && is_initial_load_ && events_processed > 0 &&
          progressive_flush_due()) {
        break;
      }
      bool header_only = false;
      if (!ActivateNextCompressedFrame(on_frame_details, header_only)) {
        break;
      }
      made_progress = true;
      if (header_only) {
        continue;
      }
      if (step_deadline < absl::InfiniteFuture() && now_fn() >= step_deadline) {
        break;
      }
    }

    // 1. Complete event wire slices (resumable mid-series via
    // WireSeriesCursor).
    while (events_processed < max_events_per_step &&
           within_step_time_budget(made_progress)) {
      if (!has_active_wire_series_) {
        if (next_complete_slice_idx_ >= complete_slice_buffers_.size()) {
          break;
        }
        const size_t slice_idx = next_complete_slice_idx_++;
        const absl::string_view slice =
            complete_slice_buffers_[slice_idx].view();
        WireSeriesView& view = active_wire_view_;
        if (!TryParseWireSeriesView(slice, view, /*max_end_ps_out=*/nullptr,
                                    WireSeriesScanMode::kDeferLastTsPs)) {
          // NOMUTANTS(SBR): Releases invalid slice buffer early to bound WASM
          // heap footprint; functionally identical without Reset().
          complete_slice_buffers_[slice_idx].Reset();
          made_progress = true;
          continue;
        }
        if (view.deltas_count == 0) {
          // NOMUTANTS(SBR): Releases empty slice buffer early to bound WASM
          // heap footprint; functionally identical without Reset().
          complete_slice_buffers_[slice_idx].Reset();
          made_progress = true;
          continue;
        }
        if (ABSL_PREDICT_FALSE(!view.can_stream_directly)) {
          events_processed += DrainCompleteSeriesFallback(slice);
          // NOMUTANTS(SBR): Releases drained fallback slice buffer early to
          // bound WASM heap footprint; functionally identical without Reset().
          complete_slice_buffers_[slice_idx].Reset();
          made_progress = true;
          continue;
        }
        active_wire_cursor_.emplace(view);
        active_series_ts_ps_ = 0;
        active_series_track_ = nullptr;
        has_active_wire_series_ = true;
      }

      const size_t remaining_budget = max_events_per_step - events_processed;
      const size_t n =
          StepCompleteWireChunk(std::min(kPackedChunkEvents, remaining_budget));
      events_processed += n;
      made_progress = true;
      if (!active_wire_cursor_->has_next()) {
        active_wire_cursor_.reset();
        has_active_wire_series_ = false;
        active_series_track_ = nullptr;
        // NOMUTANTS(SBR): Releases drained slice buffer early to bound WASM
        // heap footprint; functionally identical without Reset().
        complete_slice_buffers_[next_complete_slice_idx_ - 1].Reset();
      }
    }

    const bool complete_done =
        !has_active_wire_series_ &&
        next_complete_slice_idx_ >= complete_slice_buffers_.size();
    if (!complete_done) {
      break;
    }

    // 2. Async event wire slices.
    while (next_async_slice_idx_ < async_slice_buffers_.size() &&
           events_processed < max_events_per_step &&
           within_step_time_budget(made_progress)) {
      const size_t async_idx = next_async_slice_idx_++;
      events_processed +=
          ProcessAsyncSlice(async_slice_buffers_[async_idx].view());
      // NOMUTANTS(SBR): Releases drained async slice buffer early to bound
      // WASM heap footprint; functionally identical without Reset().
      async_slice_buffers_[async_idx].Reset();
      made_progress = true;
    }
    if (next_async_slice_idx_ < async_slice_buffers_.size()) {
      break;
    }

    // 3. Counter event series from frame header.
    const size_t counter_count =
        static_cast<size_t>(frame_header_->counter_events_size());
    const StringRemapContext strings = MakeStringRemapContext();
    while (next_counter_idx_ < counter_count &&
           events_processed < max_events_per_step &&
           within_step_time_budget(made_progress)) {
      const int idx = static_cast<int>(next_counter_idx_++);
      xprof::TraceEventSeries* ctr_series =
          frame_header_->mutable_counter_events(idx);
      if (const std::optional<std::pair<uint64_t, uint64_t>> bounds =
              AppendProtoCounterSeries(*ctr_series, strings,
                                       min_observed_start_ps_, counters_);
          bounds.has_value()) {
        const CounterEvent& added_counter = counters_.back();
        uint64_t ctr_start_ps = bounds->first;
        uint64_t ctr_end_ps = bounds->second;
        if (recording_frame_summaries_) {
          auto [it, inserted] = last_counter_sample_.try_emplace(
              {added_counter.pid, added_counter.name});
          LastCounterSample& last_sample = it->second;
          if (!inserted) {
            const uint64_t seg_start_ps =
                std::min(last_sample.ts_ps, bounds->first);
            const uint64_t seg_end_ps =
                std::max(last_sample.ts_ps, bounds->first);
            RecordFrameBounds(last_sample.frame_idx, seg_start_ps, seg_end_ps);
            ctr_start_ps = std::min(ctr_start_ps, seg_start_ps);
            ctr_end_ps = std::max(ctr_end_ps, seg_end_ps);
          }
          // The series of a counter can come out of the order of their
          // samples: an earlier series does not have the last sample. The
          // samples of a series are in the order of their timestamps.
          if (inserted || bounds->second >= last_sample.ts_ps) {
            last_sample.frame_idx = active_frame_index_;
            last_sample.ts_ps = bounds->second;
            last_sample.value = added_counter.values.back();
            // This runs for every series, so the stats are assigned in place:
            // that reuses the buffer of the string.
            last_sample.event_stats = added_counter.event_stats;
            last_sample.unit = added_counter.unit;
          }
        }
        active_frame_min_start_ps_ =
            std::min(active_frame_min_start_ps_, ctr_start_ps);
        active_frame_max_end_ps_ =
            std::max(active_frame_max_end_ps_, ctr_end_ps);
        active_frame_has_non_split_ = true;
        dirty_pids_.insert(added_counter.pid);
      }
      ctr_series->Clear();
      ++events_processed;
      made_progress = true;
    }
    if (next_counter_idx_ < counter_count) {
      break;
    }

    FinalizeActiveFrameSummary();
  }

  track_events_unmarshaled_ += events_processed;
  const bool at_frame_boundary = !frame_active_;
  if (!in_finish_drain_ && is_initial_load_ && track_events_unmarshaled_ > 0 &&
      at_frame_boundary && progressive_flush_due()) {
    const ProgressiveSnapshotResult snapshot_result =
        PublishProgressiveSnapshot(data_provider, timeline);
    if (snapshot_result == ProgressiveSnapshotResult::kPublished) {
      ++frames_flushed_;
      last_progressive_flush_time_ = now_fn();
      timeline.RequestRedraw();
    } else if (snapshot_result == ProgressiveSnapshotResult::kNothingDirty) {
      last_progressive_flush_time_ = now_fn();
    }
  }

  return frame_active_ || !pending_compressed_frames_.empty();
}

PackedXchnIngestor::FinishResult PackedXchnIngestor::Finish(
    ClockCallback now_fn, DetailsCallback on_frame_details,
    DataProvider& data_provider, Timeline& timeline,
    IncrementalLoadScope scope) {
  in_finish_drain_ = true;
  (void)Step(std::numeric_limits<size_t>::max(), absl::InfiniteDuration(),
             /*enforce_time_budget=*/false, now_fn, on_frame_details,
             data_provider, timeline);
  ClearActiveFrame();
  zstd_decompressor_.ReleaseBuffer();
  fallback_arena_.reset();

  const uint64_t origin_ps =
      (min_observed_start_ps_ == std::numeric_limits<uint64_t>::max())
          ? 0ULL
          : min_observed_start_ps_;

  std::vector<StagedPackedTrack*> staged_complete;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without reserve.
  staged_complete.reserve(complete_tracks_.size());
  size_t removed_spans = 0;
  for (auto& [_, track] : complete_tracks_) {
    track->Seal(origin_ps, &row_page_pool_);
    removed_spans += track->removed_spans();
    staged_complete.push_back(track.get());
  }
  std::vector<StagedPackedTrack*> staged_async;
  // NOMUTANTS(SBR): Preallocation hint; functionally unchanged without reserve.
  staged_async.reserve(async_tracks_.size());
  for (auto& [_, track] : async_tracks_) {
    track->Seal(origin_ps, &row_page_pool_);
    staged_async.push_back(track.get());
  }
  std::vector<ProcessId> async_pids(async_pids_.begin(), async_pids_.end());
  row_page_pool_.Clear();

  const size_t cumulative_interned_strings_count =
      cumulative_interned_strings_.size();
  const std::optional<std::pair<Milliseconds, Milliseconds>> final_timespan =
      full_timespan_;
  const bool final_mpmd = mpmd_pipeline_view_;

  data_provider.MarkFinishingIncrementalLoad();
  if (removed_spans > 0 && is_initial_load_ && frames_flushed_ > 0) {
    // Progressive snapshots may have drawn the removed spans: let the tracks
    // shrink to the levels and time range left without them. Other loads drew
    // none, so they keep the observed layout.
    data_provider.ResetObservedLayoutForRemovedSpans(timeline);
  }
  data_provider.ProcessPrepackedStreamedTraceEvents(
      accumulated_header_, std::move(cumulative_interned_strings_),
      staged_complete, staged_async, async_pids, std::move(counters_),
      /*release_header_metadata=*/
      [this]() { accumulated_header_ = xprof::TraceDataResponse{}; },
      /*release_input_buffers=*/
      [this]() {
        absl::flat_hash_map<std::pair<ProcessId, ThreadId>,
                            std::unique_ptr<StagedPackedTrack>>()
            .swap(complete_tracks_);
        absl::flat_hash_map<std::pair<ProcessId, uint32_t>,
                            std::unique_ptr<StagedPackedTrack>>()
            .swap(async_tracks_);
        absl::flat_hash_set<ProcessId>().swap(async_pids_);
        absl::flat_hash_map<PackedAsyncEventKey, OpenAsyncState>().swap(
            open_async_events_);
      },
      timeline, visible_range_from_url_);

  const bool allow_full_trace = (scope == IncrementalLoadScope::kFullTrace);
  timeline.InitializeLastFetchRequestRange(timeline.data_time_range());
  if (!allow_full_trace && visible_range_from_url_.has_value()) {
    timeline.SetLoadedRequestRangeMillis(visible_range_from_url_->first,
                                         visible_range_from_url_->second);
  }
  timeline.set_full_trace_loaded(allow_full_trace);
  timeline.set_is_compacted(false);
  timeline.set_window_at_full_resolution(allow_full_trace);
  if (allow_full_trace) {
    timeline.MarkCurrentDataAsFullOverview(
        Timeline::OverviewBudgetCompaction::kCompactIfOverBudget);
  }
  const bool full_trace_loaded =
      allow_full_trace && timeline.full_trace_loaded();
  std::vector<XchnFrameSummary> frame_summaries;
  std::vector<CounterEvent> last_counter_samples;
  if (recording_frame_summaries_) {
    frame_summaries = std::move(building_frame_summaries_);
    last_counter_samples.reserve(last_counter_sample_.size());
    for (auto& [counter, last_sample] : last_counter_sample_) {
      CounterEvent& event = last_counter_samples.emplace_back();
      event.pid = counter.first;
      event.name = counter.second;
      event.event_stats = std::move(last_sample.event_stats);
      event.unit = last_sample.unit;
      event.timestamps = {static_cast<Microseconds>(last_sample.ts_ps) / 1e6};
      event.values = {last_sample.value};
      event.min_value = last_sample.value;
      event.max_value = last_sample.value;
    }
    // The order of the map is not specified.
    absl::c_sort(last_counter_samples,
                 [](const CounterEvent& a, const CounterEvent& b) {
                   return std::tie(a.pid, a.name) < std::tie(b.pid, b.name);
                 });
  }
  Reset();
  return FinishResult{
      .full_trace_loaded = full_trace_loaded,
      .cumulative_interned_strings_count = cumulative_interned_strings_count,
      .frame_summaries = std::move(frame_summaries),
      .last_counter_samples = std::move(last_counter_samples),
      .full_timespan = final_timespan,
      .mpmd_pipeline_view = final_mpmd,
  };
}

}  // namespace traceviewer
