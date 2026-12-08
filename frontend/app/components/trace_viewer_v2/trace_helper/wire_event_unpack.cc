#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_event_unpack.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

TrackEvent BuildTrackEventFromProtoMetadata(
    uint64_t cur_ts_ps, uint64_t dur_ps, uint32_t raw_name_ref,
    int64_t rle_group_id,
    const xprof::TraceEventMetadata* absl_nullable ev_meta,
    const StringRemapContext& strings, FlowCategoryCache& flow_cache) {
  TrackEvent ev;
  ev.ts_ps = cur_ts_ps;
  ev.dur_ps = dur_ps;
  ev.name_index = strings.Remap(raw_name_ref);
  if (rle_group_id >= 0) {
    ev.group_id = rle_group_id;
  }
  if (ev_meta != nullptr) {
    if (ev_meta->flow_id() != 0) {
      ev.flow_id = ev_meta->flow_id();
    }
    if (ev_meta->flow_category() != 0) {
      ev.flow_category =
          ResolveFlowCategory(ev_meta->flow_category(), strings, flow_cache);
    } else if (ev.flow_id != 0) {
      ev.flow_category =
          static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
    }
    if (ev.group_id < 0 && ev_meta->group_id() != 0) {
      ev.group_id = static_cast<int64_t>(ev_meta->group_id());
    }
    ev.uid = ev_meta->serial();
    if (ev_meta->hlo_op_ref() > 0) {
      ev.hlo_op_ref =
          strings.Remap(static_cast<uint32_t>(ev_meta->hlo_op_ref()));
    }
    if (ev_meta->hlo_module_ref() > 0) {
      ev.hlo_module_ref =
          strings.Remap(static_cast<uint32_t>(ev_meta->hlo_module_ref()));
    }
  }
  return ev;
}

std::optional<std::pair<uint64_t, uint64_t>> AppendProtoCounterSeries(
    const xprof::TraceEventSeries& series, const StringRemapContext& strings,
    uint64_t& min_observed_start_ps, std::vector<CounterEvent>& out_counters) {
  const xprof::TraceEventSeriesMetadata& metadata = series.metadata();
  CounterEvent ev;
  ev.pid = metadata.process_id();
  ev.name = std::string(strings.Lookup(metadata.name_ref()));
  if (metadata.has_event_stats_ref()) {
    ev.event_stats = std::string(strings.Lookup(metadata.event_stats_ref()));
  }
  const int n = series.deltas_size();
  // NOMUTANTS(SBR): Counter vector preallocation hints.
  ev.timestamps.reserve(n);
  ev.values.reserve(n);
  uint64_t cur_ts_ps = 0;
  uint64_t prev_ts_ps = 0;
  bool is_sorted = true;
  uint64_t min_ts_ps = std::numeric_limits<uint64_t>::max();
  uint64_t max_ts_ps = 0;
  for (int i = 0; i < n; ++i) {
    cur_ts_ps =
        ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(series.deltas(i)));
    if (i > 0 && cur_ts_ps < prev_ts_ps) {
      is_sorted = false;
    }
    prev_ts_ps = cur_ts_ps;
    min_observed_start_ps = std::min(min_observed_start_ps, cur_ts_ps);
    min_ts_ps = std::min(min_ts_ps, cur_ts_ps);
    max_ts_ps = std::max(max_ts_ps, cur_ts_ps);
    const double val = (i < series.event_metadata_size())
                           ? ExtractProtoCounterValue(series.event_metadata(i))
                           : 0.0;
    AppendCounterSample(cur_ts_ps, val, ev);
  }
  if (ABSL_PREDICT_FALSE(!is_sorted)) {
    std::vector<size_t> order(static_cast<size_t>(n));
    for (size_t idx = 0; idx < order.size(); ++idx) {
      order[idx] = idx;
    }
    absl::c_stable_sort(order, [&ev](size_t lhs, size_t rhs) {
      return ev.timestamps[lhs] < ev.timestamps[rhs];
    });
    std::vector<Microseconds> sorted_timestamps;
    std::vector<double> sorted_values;
    // NOMUTANTS(SBR): Counter vector preallocation hints.
    sorted_timestamps.reserve(order.size());
    sorted_values.reserve(order.size());
    for (const size_t idx : order) {
      sorted_timestamps.push_back(ev.timestamps[idx]);
      sorted_values.push_back(ev.values[idx]);
    }
    ev.timestamps = std::move(sorted_timestamps);
    ev.values = std::move(sorted_values);
  }
  out_counters.push_back(std::move(ev));
  if (n == 0) {
    return std::nullopt;
  }
  return std::make_pair(min_ts_ps, max_ts_ps);
}

}  // namespace traceviewer
