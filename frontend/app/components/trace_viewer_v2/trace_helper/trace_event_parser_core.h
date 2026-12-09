#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_PARSER_CORE_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_PARSER_CORE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

// Converts a string category to its corresponding ContextType enum.
tsl::profiler::ContextType GetContextTypeFromString(absl::string_view category);

Phase ParsePhase(absl::string_view ph_str);

const absl::flat_hash_map<tsl::profiler::ContextType, absl::string_view>&
GetPrettyNames();

// Resolves per-event metadata and run-length encoded group IDs of a series.
// Supports dense `event_metadata`, sparse `event_metadata` addressed by
// `event_metadata_indices`, and `group_id_run_values`/`group_id_run_lengths`.
// Calls must use non-decreasing event indices.
class SeriesEventMetadataCursor {
 public:
  explicit SeriesEventMetadataCursor(
      const xprof::TraceEventSeries& series ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : series_(series),
        has_sparse_metadata_(series.event_metadata_indices_size() > 0),
        sparse_meta_count_(std::min(series.event_metadata_indices_size(),
                                    series.event_metadata_size())),
        has_rle_group_ids_(series.group_id_run_values_size() > 0 &&
                           series.group_id_run_values_size() ==
                               series.group_id_run_lengths_size()),
        rle_run_end_(has_rle_group_ids_
                         ? static_cast<uint64_t>(std::max<int32_t>(
                               0, series.group_id_run_lengths(0)))
                         : 0) {}

  SeriesEventMetadataCursor(const SeriesEventMetadataCursor&) = delete;
  SeriesEventMetadataCursor& operator=(const SeriesEventMetadataCursor&) =
      delete;

  // Returns the metadata of event `i`, or nullptr if it has none.
  const xprof::TraceEventMetadata* absl_nullable MetadataAt(int i) {
    if (i < 0) {
      return nullptr;
    }
    if (!has_sparse_metadata_) {
      return i < series_.event_metadata_size() ? &series_.event_metadata(i)
                                               : nullptr;
    }
    if (sparse_meta_cursor_ >= sparse_meta_count_ ||
        i < series_.event_metadata_indices(sparse_meta_cursor_)) {
      return nullptr;
    }
    return MetadataAtSparseSlow(i);
  }

  // Returns the run-length encoded group ID of event `i`, or -1 if none.
  int64_t RleGroupIdAt(int i) {
    if (!has_rle_group_ids_ || i < 0) {
      return -1;
    }
    const uint64_t target = static_cast<uint64_t>(i);
    // NOMUTANTS(ROR): Falling through to RleGroupIdAtSlow() at exact
    // `target == rle_run_start_` returns the identical group ID.
    const bool at_or_after_run_start = target >= rle_run_start_;
    if (at_or_after_run_start && target < rle_run_end_) {
      return series_.group_id_run_values(rle_run_idx_);
    }
    return RleGroupIdAtSlow(i);
  }

 private:
  const xprof::TraceEventMetadata* absl_nullable MetadataAtSparseSlow(int i);
  int64_t RleGroupIdAtSlow(int i);

  const xprof::TraceEventSeries& series_;
  const bool has_sparse_metadata_;
  const int sparse_meta_count_;
  const bool has_rle_group_ids_;
  int sparse_meta_cursor_ = 0;
  int rle_run_idx_ = 0;
  uint64_t rle_run_start_ = 0;
  uint64_t rle_run_end_ = 0;
};

// Resolves the normalized group ID of event `event_idx` from the series RLE
// stream with fallback to `ev_meta->group_id()` when RLE is unset (< 0).
// Returns -1 when neither source supplies a non-negative group ID.
int64_t ResolveSeriesEventGroupId(
    SeriesEventMetadataCursor& meta_cursor, int event_idx,
    const xprof::TraceEventMetadata* absl_nullable ev_meta);

// Copies non-empty interned `kHloOp` and `kHloModule` strings referenced by
// positive `hlo_op_ref` / `hlo_module_ref` indices into `ev.args`.
void AddHloArgsFromRefs(uint32_t hlo_op_ref, uint32_t hlo_module_ref,
                        absl::Span<const std::string> interned_strings,
                        TraceEvent& ev);

// Core Processing Functions for Protobuf Unmarshalling
void ProcessProcessMetadata(const xprof::Process& process,
                            ParsedTraceEvents& result);

void ProcessMetadataEvents(const xprof::TraceDataResponse& response,
                           ParsedTraceEvents& result);

size_t ProcessCompleteEventSeriesSlice(
    const xprof::TraceEventSeries& series,
    absl::Span<const std::string> interned_strings, size_t start_idx,
    size_t max_events, uint64_t& current_ts_ps, ParsedTraceEvents& result,
    std::optional<std::pair<uint64_t, uint64_t>> filter_range_ps =
        std::nullopt);

size_t ProcessOverviewSampledSeriesSlice(
    const xprof::TraceEventSeries& series,
    absl::Span<const std::string> interned_strings, size_t start_idx,
    size_t max_events, uint64_t& current_timestamp_ps,
    ParsedTraceEvents& result, bool& did_coalesce,
    std::vector<uint64_t>* active_parent_ends = nullptr);

void ProcessCompleteEvents(const xprof::TraceDataResponse& response,
                           ParsedTraceEvents& result);

// Key for pairing async begin/end events: (pid, name, flow_id). Uses the
// resolved name rather than the chunk-local name_ref so that unclosed events
// can be paired across streaming chunks with different interned string tables.
using AsyncEventKey = std::tuple<ProcessId, std::string, uint64_t>;

void ProcessAsyncEventSeries(const xprof::TraceEventSeries& series,
                             absl::Span<const std::string> interned_strings,
                             ParsedTraceEvents& result,
                             absl::flat_hash_map<AsyncEventKey, TraceEvent>*
                                 open_async_events = nullptr);

void ProcessAsyncEvents(const xprof::TraceDataResponse& response,
                        ParsedTraceEvents& result,
                        absl::flat_hash_map<AsyncEventKey, TraceEvent>*
                            open_async_events = nullptr);

// Decodes a counter TraceEventSeries using signed picosecond deltas (clamping
// underflow to 0). When negative deltas break timestamp order, stably sorts
// `(timestamp, value)` pairs. If `max_end_ps_out` is non-null, updates
// `*max_end_ps_out` with the maximum decoded picosecond timestamp across all
// samples.
CounterEvent DecodeCounterEventSeries(
    const xprof::TraceEventSeries& series,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out = nullptr);

void ProcessCounterEventSeries(const xprof::TraceEventSeries& series,
                               absl::Span<const std::string> interned_strings,
                               ParsedTraceEvents& result);

void ProcessCounterEvents(const xprof::TraceDataResponse& response,
                          ParsedTraceEvents& result);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_PARSER_CORE_H_
