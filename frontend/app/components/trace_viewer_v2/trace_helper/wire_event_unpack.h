#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_EVENT_UNPACK_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_EVENT_UNPACK_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

// Decoded split-span phase and duration (in picoseconds, phase bits stripped)
// of a raw `TraceEventSeries::durations` value.
struct DecodedDurationPhase {
  StreamedEventPhase phase = StreamedEventPhase::kComplete;
  uint64_t dur_ps = 0;
};

// Decodes the split-span phase and duration of a raw
// `TraceEventSeries::durations` value, keeping complete events on a
// single-mask fast path. The duration is stripped of all flag bits (including
// bit 63) for every phase.
inline DecodedDurationPhase DecodeDurationPhase(uint64_t raw_dur_ps) {
  const uint64_t dur_ps = duration_phase::StripPhaseBits(raw_dur_ps);
  if (ABSL_PREDICT_TRUE((raw_dur_ps & duration_phase::kDurationPhaseMask) ==
                        0)) {
    return {.phase = StreamedEventPhase::kComplete, .dur_ps = dur_ps};
  }
  if (duration_phase::IsCancel(raw_dur_ps)) {
    return {.phase = StreamedEventPhase::kDurationCancel, .dur_ps = dur_ps};
  }
  if (duration_phase::IsBegin(raw_dur_ps)) {
    return {.phase = StreamedEventPhase::kDurationBegin, .dur_ps = dur_ps};
  }
  return {.phase = StreamedEventPhase::kDurationEnd, .dur_ps = dur_ps};
}

// Maps raw per-frame interned string references into a cumulative string pool.
// When `frame_remap` is empty, indices are mapped as identity.
struct StringRemapContext {
  absl::Span<const std::string> pool;
  absl::Span<const uint32_t> frame_remap;

  uint32_t Remap(uint32_t raw_ref) const {
    if (ABSL_PREDICT_TRUE(frame_remap.empty())) {
      return raw_ref < pool.size() ? raw_ref : 0u;
    }
    return raw_ref < frame_remap.size() ? frame_remap[raw_ref] : 0u;
  }

  absl::string_view Lookup(uint32_t raw_ref) const {
    const uint32_t mapped = Remap(raw_ref);
    return mapped < pool.size() ? absl::string_view(pool[mapped])
                                : absl::string_view{};
  }
};

// One-entry cache avoiding repeated string-to-ContextType parsing for
// consecutive flow events with identical flow_category string refs.
struct FlowCategoryCache {
  uint32_t last_mapped_ref = std::numeric_limits<uint32_t>::max();
  int8_t last_category =
      static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
};

// Resolves `raw_cat_ref` into a `ContextType` byte via `strings` and
// `flow_cache`, guarding against out-of-range string pool indices.
inline int8_t ResolveFlowCategory(uint32_t raw_cat_ref,
                                  const StringRemapContext& strings,
                                  FlowCategoryCache& flow_cache) {
  const uint32_t mapped_cat_ref = strings.Remap(raw_cat_ref);
  if (mapped_cat_ref == 0 || mapped_cat_ref >= strings.pool.size()) {
    return static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
  }
  if (mapped_cat_ref == flow_cache.last_mapped_ref) {
    return flow_cache.last_category;
  }
  flow_cache.last_mapped_ref = mapped_cat_ref;
  flow_cache.last_category = static_cast<int8_t>(
      GetContextTypeFromString(strings.pool[mapped_cat_ref]));
  return flow_cache.last_category;
}

// Builds a `TrackEvent` from zero-copy wire fields and optional
// `WireEventMetadata`. Inlined for hot wire-streaming loops.
inline TrackEvent BuildTrackEventFromWireMetadata(
    uint64_t cur_ts_ps, uint64_t dur_ps, uint32_t raw_name_ref,
    int64_t ev_group_id, const WireEventMetadata& wire_meta, bool has_meta,
    const StringRemapContext& strings, FlowCategoryCache& flow_cache) {
  TrackEvent ev;
  ev.ts_ps = cur_ts_ps;
  ev.dur_ps = dur_ps;
  ev.name_index = strings.Remap(raw_name_ref);
  ev.group_id = ev_group_id;
  if (ABSL_PREDICT_FALSE(has_meta)) {
    if (wire_meta.has_flow_id && wire_meta.flow_id != 0) {
      ev.flow_id = wire_meta.flow_id;
    }
    if (wire_meta.flow_category != 0) {
      ev.flow_category =
          ResolveFlowCategory(wire_meta.flow_category, strings, flow_cache);
    } else if (ev.flow_id != 0) {
      ev.flow_category =
          static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
    }
    if (ev.group_id < 0 && wire_meta.group_id >= 0) {
      ev.group_id = wire_meta.group_id;
    }
    ev.uid = wire_meta.serial;
    if (wire_meta.has_hlo_op_ref && wire_meta.hlo_op_ref != 0) {
      ev.hlo_op_ref = strings.Remap(wire_meta.hlo_op_ref);
    }
    if (wire_meta.has_hlo_module_ref && wire_meta.hlo_module_ref != 0) {
      ev.hlo_module_ref = strings.Remap(wire_meta.hlo_module_ref);
    }
  }
  return ev;
}

// Builds a `TrackEvent` from parsed protobuf `TraceEventMetadata` + RLE
// `group_id`.
TrackEvent BuildTrackEventFromProtoMetadata(
    uint64_t cur_ts_ps, uint64_t dur_ps, uint32_t raw_name_ref,
    int64_t rle_group_id,
    const xprof::TraceEventMetadata* absl_nullable ev_meta,
    const StringRemapContext& strings, FlowCategoryCache& flow_cache);

// Appends one `(ts_ps, val)` sample to `cnt`, updating min/max bounds.
inline void AppendCounterSample(uint64_t ts_ps, double val, CounterEvent& cnt) {
  cnt.timestamps.push_back(static_cast<double>(ts_ps) / 1000000.0);
  cnt.values.push_back(val);
  cnt.min_value = std::min(cnt.min_value, val);
  cnt.max_value = std::max(cnt.max_value, val);
}

// Extracts the numeric counter value from parsed `TraceEventMetadata`.
inline double ExtractProtoCounterValue(
    const xprof::TraceEventMetadata& ev_meta) {
  if (ev_meta.has_counter_value_double()) {
    return ev_meta.counter_value_double();
  }
  if (ev_meta.has_counter_value_uint64()) {
    return static_cast<double>(ev_meta.counter_value_uint64());
  }
  return 0.0;
}

// Decodes a protobuf counter `TraceEventSeries`, updating
// `min_observed_start_ps`, appending the decoded `CounterEvent` into
// `out_counters`, and returning the `[min_ts_ps, max_ts_ps]` bounds across
// its samples (or `std::nullopt` when the series has no samples).
std::optional<std::pair<uint64_t, uint64_t>> AppendProtoCounterSeries(
    const xprof::TraceEventSeries& series, const StringRemapContext& strings,
    uint64_t& min_observed_start_ps, std::vector<CounterEvent>& out_counters);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_WIRE_EVENT_UNPACK_H_
