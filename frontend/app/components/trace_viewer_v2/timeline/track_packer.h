#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TRACK_PACKER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TRACK_PACKER_H_

#include <cstddef>
#include <cstdint>

#include "absl/base/nullability.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"  // IWYU pragma: export
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

// Packs a single track's events into columnar FlameChartTimelineData arrays,
// assigning non-overlapping relative flame chart rows and computing fused
// self-times.
void PackProtoEvents(
    absl::Span<TrackEvent> events, TrackKind track_kind,
    const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string);

// Unmarshals delta-encoded protobuf event series for a single thread track and
// packs them into FlameChartTimelineData via StagedPackedTrack. If
// `max_end_ps_out` is non-null, updates `*max_end_ps_out` with the maximum
// event end timestamp in picoseconds.
void UnpackAndPackProtoTrack(
    ProcessId pid, ThreadId tid,
    absl::Span<const xprof::TraceEventSeries* const> series_list,
    uint32_t interned_strings_count, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out = nullptr);

// Streams one or more WireSeriesView segments for a single track directly into
// FlameChartTimelineData without materializing protobuf TraceEventSeries
// messages in memory (falling back to an internal local arena only for
// non-streamable segments). Invokes `on_series_consumed(s)` as each series `s`
// finishes unpacking.
void UnpackAndPackProtoSeriesWire(
    ProcessId pid, ThreadId tid,
    absl::Span<const WireSeriesView* const> series_views,
    uint32_t interned_strings_count, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out = nullptr,
    absl::FunctionRef<void(size_t)> on_series_consumed = [](size_t) {});

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_TRACK_PACKER_H_
