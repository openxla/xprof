#include "frontend/app/components/trace_viewer_v2/timeline/track_packer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/arena.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

struct RawEventMetadataFields {
  uint64_t flow_id = 0;
  uint32_t flow_category = 0;
  int64_t group_id = -1;
  uint32_t serial = 0;
  int32_t hlo_op_ref = 0;
  int32_t hlo_module_ref = 0;
};

StreamedEventPhase DecodeDurationPhase(uint64_t raw_dur_ps,
                                       uint64_t& dur_ps_out) {
  dur_ps_out = duration_phase::StripPhaseBits(raw_dur_ps);
  if (ABSL_PREDICT_FALSE(duration_phase::IsCancel(raw_dur_ps))) {
    return StreamedEventPhase::kDurationCancel;
  }
  if (ABSL_PREDICT_FALSE(
          (raw_dur_ps & duration_phase::kDurationPhaseBeginBit) != 0)) {
    return StreamedEventPhase::kDurationBegin;
  }
  if (ABSL_PREDICT_FALSE((raw_dur_ps & duration_phase::kDurationPhaseEndBit) !=
                         0)) {
    return StreamedEventPhase::kDurationEnd;
  }
  return StreamedEventPhase::kComplete;
}

void PushEventWithPhase(StagedPackedTrack& track, const TrackEvent& event,
                        StreamedEventPhase phase,
                        const TrackCommitContext& context) {
  if (ABSL_PREDICT_FALSE(phase != StreamedEventPhase::kComplete)) {
    track.PushStreamedEvent(event, phase, context.data->time_origin_ps,
                            context.page_pool);
  } else {
    track.PushOrderedEvent(event, context.data->time_origin_ps,
                           context.page_pool);
  }
}

uint32_t ValidStringRef(int32_t raw_ref, uint32_t interned_strings_count) {
  // NOMUTANTS(ROR): Negative int32 casts to >= 2^31 (also rejected by
  // RemapCachedRef's cache bounds check for any table size); raw_ref == 0
  // returns 0u on both branches.
  const uint32_t ref = raw_ref > 0 ? static_cast<uint32_t>(raw_ref) : 0u;
  return ref < interned_strings_count ? ref : 0u;
}

int8_t ResolveCachedFlowCategory(
    uint32_t flow_category_ref,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint32_t& cached_ref, int8_t& cached_category) {
  if (flow_category_ref == 0) {
    return static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
  }
  if (flow_category_ref == cached_ref) {
    return cached_category;
  }
  // NOMUTANTS(SBR): Flow category lookup cache update; uncached lookup returns
  // the identical value.
  cached_ref = flow_category_ref;
  cached_category = static_cast<int8_t>(
      GetContextTypeFromString(get_interned_string(flow_category_ref)));
  return cached_category;
}

void PopulateEventMetadataFields(
    const RawEventMetadataFields& meta, uint32_t interned_strings_count,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint32_t& cached_flow_cat_ref, int8_t& cached_flow_cat, TrackEvent& event) {
  if (meta.flow_id != 0) {
    event.flow_id = meta.flow_id;
    event.flow_category =
        ResolveCachedFlowCategory(meta.flow_category, get_interned_string,
                                  cached_flow_cat_ref, cached_flow_cat);
  }
  if (event.group_id < 0 && meta.group_id > 0) {
    event.group_id = meta.group_id;
  }
  event.uid = meta.serial;
  event.hlo_op_ref = ValidStringRef(meta.hlo_op_ref, interned_strings_count);
  event.hlo_module_ref =
      ValidStringRef(meta.hlo_module_ref, interned_strings_count);
}

void UnpackAndPackWireSeriesFallback(
    ProcessId pid, ThreadId tid,
    absl::Span<const WireSeriesView* const> series_views,
    uint32_t interned_strings_count, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out,
    absl::FunctionRef<void(size_t)> on_series_consumed) {
  google::protobuf::Arena arena;
  std::vector<const xprof::TraceEventSeries*> parsed_series_list;
  // NOMUTANTS(SBR): Preallocation hint; no functional effect.
  parsed_series_list.reserve(series_views.size());
  for (size_t s = 0; s < series_views.size(); ++s) {
    xprof::TraceEventSeries* parsed =
        google::protobuf::Arena::Create<xprof::TraceEventSeries>(&arena);
    if (parsed->ParseFromString(series_views[s]->series_wire)) {
      parsed_series_list.push_back(parsed);
    }
    on_series_consumed(s);
  }
  UnpackAndPackProtoTrack(pid, tid, parsed_series_list, interned_strings_count,
                          context, get_interned_string, max_end_ps_out);
}

}  // namespace

void PackProtoEvents(
    absl::Span<TrackEvent> events, TrackKind track_kind,
    const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) {
  StagedPackedTrack track(/*pid=*/0, /*tid=*/0, track_kind);
  track.PackEvents(events, EventOrder::kUnsorted, context.data->time_origin_ps,
                   context.page_pool);
  track.SpliceIntoTimelineData(context, get_interned_string);
}

void UnpackAndPackProtoTrack(
    ProcessId pid, ThreadId tid,
    absl::Span<const xprof::TraceEventSeries* const> series_list,
    uint32_t interned_strings_count, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out) {
  StagedPackedTrack track(pid, tid, TrackKind::kSync);
  uint64_t local_max_end_ps = 0;
  uint32_t cached_flow_cat_ref = 0;
  int8_t cached_flow_cat =
      static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);

  for (const xprof::TraceEventSeries* series : series_list) {
    const xprof::TraceEventSeriesMetadata& metadata = series->metadata();
    uint64_t current_ts_ps = 0;
    const int deltas_count = series->deltas_size();
    SeriesEventMetadataCursor meta_cursor(*series);

    for (int i = 0; i < deltas_count; ++i) {
      const int64_t signed_delta_ps = static_cast<int64_t>(series->deltas(i));
      current_ts_ps = ApplySignedDeltaPs(current_ts_ps, signed_delta_ps);
      const uint32_t name_ref = i < series->name_refs_size()
                                    ? series->name_refs(i)
                                    : metadata.name_ref();
      const uint64_t raw_dur_ps =
          i < series->durations_size() ? series->durations(i) : 0;
      uint64_t dur_ps = 0;
      const StreamedEventPhase phase = DecodeDurationPhase(raw_dur_ps, dur_ps);
      local_max_end_ps = std::max(local_max_end_ps, current_ts_ps + dur_ps);

      const int64_t rle_group_id = meta_cursor.RleGroupIdAt(i);
      TrackEvent event{
          .ts_ps = current_ts_ps,
          .dur_ps = dur_ps,
          .group_id = rle_group_id >= 0 ? rle_group_id : -1,
          .name_index = name_ref < interned_strings_count ? name_ref : 0,
      };
      if (const xprof::TraceEventMetadata* ev_meta = meta_cursor.MetadataAt(i);
          ev_meta != nullptr) {
        PopulateEventMetadataFields(
            {.flow_id = ev_meta->flow_id(),
             .flow_category = ev_meta->flow_category(),
             .group_id = static_cast<int64_t>(ev_meta->group_id()),
             .serial = ev_meta->serial(),
             .hlo_op_ref = ev_meta->hlo_op_ref(),
             .hlo_module_ref = ev_meta->hlo_module_ref()},
            interned_strings_count, get_interned_string, cached_flow_cat_ref,
            cached_flow_cat, event);
      }
      PushEventWithPhase(track, event, phase, context);
    }
  }

  track.SpliceIntoTimelineData(context, get_interned_string);
  if (max_end_ps_out != nullptr) {
    *max_end_ps_out = std::max(*max_end_ps_out, local_max_end_ps);
  }
}

void UnpackAndPackProtoSeriesWire(
    ProcessId pid, ThreadId tid,
    absl::Span<const WireSeriesView* const> series_views,
    uint32_t interned_strings_count, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out,
    absl::FunctionRef<void(size_t)> on_series_consumed) {
  const bool all_can_stream_directly =
      absl::c_all_of(series_views, [](const WireSeriesView* view) {
        return view->deltas_count == 0 || view->can_stream_directly;
      });
  if (!all_can_stream_directly) {
    UnpackAndPackWireSeriesFallback(
        pid, tid, series_views, interned_strings_count, context,
        get_interned_string, max_end_ps_out, on_series_consumed);
    return;
  }

  StagedPackedTrack track(pid, tid, TrackKind::kSync);
  uint64_t local_max_end_ps = 0;
  WireEventMetadata wire_meta;
  bool has_meta = false;
  uint32_t cached_flow_cat_ref = 0;
  int8_t cached_flow_cat =
      static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);

  for (size_t s = 0; s < series_views.size(); ++s) {
    const WireSeriesView& series_view = *series_views[s];
    if (series_view.deltas_count == 0) {
      on_series_consumed(s);
      continue;
    }

    WireSeriesCursor cursor(series_view);
    uint64_t current_ts_ps = 0;
    while (cursor.has_next()) {
      uint64_t delta_ps = 0;
      uint64_t raw_dur_ps = 0;
      uint32_t name_ref = 0;
      int64_t group_id = -1;
      if (!cursor.ReadNext(delta_ps, raw_dur_ps, name_ref, group_id, &wire_meta,
                           &has_meta)) {
        break;
      }
      current_ts_ps =
          ApplySignedDeltaPs(current_ts_ps, static_cast<int64_t>(delta_ps));
      uint64_t dur_ps = 0;
      const StreamedEventPhase phase = DecodeDurationPhase(raw_dur_ps, dur_ps);
      local_max_end_ps = std::max(local_max_end_ps, current_ts_ps + dur_ps);

      TrackEvent event{
          .ts_ps = current_ts_ps,
          .dur_ps = dur_ps,
          .group_id = group_id,
          .name_index = name_ref < interned_strings_count ? name_ref : 0,
      };
      if (has_meta) {
        PopulateEventMetadataFields(
            {.flow_id = wire_meta.flow_id,
             .flow_category = wire_meta.flow_category,
             .group_id = wire_meta.group_id,
             .serial = wire_meta.serial,
             .hlo_op_ref = static_cast<int32_t>(wire_meta.hlo_op_ref),
             .hlo_module_ref = static_cast<int32_t>(wire_meta.hlo_module_ref)},
            interned_strings_count, get_interned_string, cached_flow_cat_ref,
            cached_flow_cat, event);
      }
      PushEventWithPhase(track, event, phase, context);
    }
    on_series_consumed(s);
  }

  track.SpliceIntoTimelineData(context, get_interned_string);
  if (max_end_ps_out != nullptr) {
    *max_end_ps_out = std::max(*max_end_ps_out, local_max_end_ps);
  }
}

}  // namespace traceviewer
