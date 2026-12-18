#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {
namespace {

absl::string_view GetInternedString(const xprof::TraceDataResponse& response,
                                    uint32_t ref) {
  return ref < static_cast<uint32_t>(response.interned_strings_size())
             ? absl::string_view(response.interned_strings(ref))
             : "";
}

absl::string_view GetInternedString(
    absl::Span<const std::string> interned_strings, uint32_t ref) {
  return ref < interned_strings.size()
             ? absl::string_view(interned_strings[ref])
             : "";
}

uint32_t PositiveRefOrZero(int32_t ref) {
  return ref > 0 ? static_cast<uint32_t>(ref) : 0U;
}

// Sets `ev.args[key]` when `ref` is positive and resolves to a non-empty
// interned string.
void AddHloArgIfNonEmpty(
    uint32_t ref, absl::string_view key,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TraceEvent& ev) {
  if (ref == 0U) return;
  if (const absl::string_view value = get_interned_string(ref);
      !value.empty()) {
    ev.args[key] = std::string(value);
  }
}

// Copies non-empty interned HLO op/module references of `ev_meta` into
// `ev.args`.
void AddHloArgs(
    const xprof::TraceEventMetadata& ev_meta,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TraceEvent& ev) {
  AddHloArgIfNonEmpty(PositiveRefOrZero(ev_meta.hlo_op_ref()), kHloOp,
                      get_interned_string, ev);
  AddHloArgIfNonEmpty(PositiveRefOrZero(ev_meta.hlo_module_ref()), kHloModule,
                      get_interned_string, ev);
}
}  // namespace

int64_t ResolveSeriesEventGroupId(
    SeriesEventMetadataCursor& meta_cursor, int event_idx,
    const xprof::TraceEventMetadata* absl_nullable ev_meta) {
  int64_t group_id = meta_cursor.RleGroupIdAt(event_idx);
  if (group_id < 0 && ev_meta != nullptr && ev_meta->group_id() != 0) {
    group_id = ev_meta->group_id();
  }
  return group_id >= 0 ? group_id : -1;
}

void AddHloArgsFromRefs(uint32_t hlo_op_ref, uint32_t hlo_module_ref,
                        absl::Span<const std::string> interned_strings,
                        TraceEvent& ev) {
  const auto get_interned = [interned_strings](uint32_t ref) {
    return GetInternedString(interned_strings, ref);
  };
  AddHloArgIfNonEmpty(hlo_op_ref, kHloOp, get_interned, ev);
  AddHloArgIfNonEmpty(hlo_module_ref, kHloModule, get_interned, ev);
}

const xprof::TraceEventMetadata* absl_nullable
SeriesEventMetadataCursor::MetadataAtSparseSlow(int i) {
  const int32_t target = static_cast<int32_t>(i);
  // NOMUTANTS(ROR): Linear-vs-binary seek heuristic threshold; both paths land
  // on the identical cursor index.
  const bool use_binary_seek =
      static_cast<int64_t>(
          series_.event_metadata_indices(sparse_meta_cursor_)) +
          16LL <
      static_cast<int64_t>(target);
  if (use_binary_seek) {
    const absl::Span<const int32_t> remaining(
        series_.event_metadata_indices().data() + sparse_meta_cursor_,
        static_cast<size_t>(sparse_meta_count_ - sparse_meta_cursor_));
    const int32_t* const found_it = absl::c_lower_bound(remaining, target);
    sparse_meta_cursor_ =
        static_cast<int>(found_it - series_.event_metadata_indices().data());
  } else {
    while (sparse_meta_cursor_ < sparse_meta_count_ &&
           series_.event_metadata_indices(sparse_meta_cursor_) < target) {
      ++sparse_meta_cursor_;
    }
  }
  if (sparse_meta_cursor_ < sparse_meta_count_ &&
      series_.event_metadata_indices(sparse_meta_cursor_) == target) {
    return &series_.event_metadata(sparse_meta_cursor_);
  }
  return nullptr;
}

int64_t SeriesEventMetadataCursor::RleGroupIdAtSlow(int i) {
  const uint64_t target = static_cast<uint64_t>(i);
  // NOMUTANTS(ROR): target == rle_run_start_ only enters slow path on
  // zero-length runs where rewinding resolves the same run.
  const bool needs_rewind = target < rle_run_start_;
  if (needs_rewind) {
    rle_run_idx_ = 0;
    // NOMUTANTS(SBR): Resets fast-path run start cache after rewind; slow path
    // resolves the identical run.
    rle_run_start_ = 0;
    rle_run_end_ = static_cast<uint64_t>(
        std::max<int32_t>(0, series_.group_id_run_lengths(0)));
  }
  while (target >= rle_run_end_ &&
         rle_run_idx_ + 1 < series_.group_id_run_lengths_size()) {
    rle_run_start_ = rle_run_end_;
    ++rle_run_idx_;
    rle_run_end_ += static_cast<uint64_t>(
        std::max<int32_t>(0, series_.group_id_run_lengths(rle_run_idx_)));
  }
  if (target < rle_run_end_) {
    return series_.group_id_run_values(rle_run_idx_);
  }
  return -1;
}

Phase ParsePhase(absl::string_view ph_str) {
  if (!ph_str.empty()) {
    char ph_char = ph_str[0];
    switch (ph_char) {
      case static_cast<char>(Phase::kComplete):
        return Phase::kComplete;
      case static_cast<char>(Phase::kDurationBegin):
        return Phase::kDurationBegin;
      case static_cast<char>(Phase::kDurationEnd):
        return Phase::kDurationEnd;
      case static_cast<char>(Phase::kInstant):
        return Phase::kInstant;
      case static_cast<char>(Phase::kInstantDeprecated):
        return Phase::kInstantDeprecated;
      case static_cast<char>(Phase::kCounter):
        return Phase::kCounter;
      case static_cast<char>(Phase::kMetadata):
        return Phase::kMetadata;
      case static_cast<char>(Phase::kAsyncBegin):
        return Phase::kAsyncBegin;
      case static_cast<char>(Phase::kAsyncEnd):
        return Phase::kAsyncEnd;
      case static_cast<char>(Phase::kFlowStart):
        return Phase::kFlowStart;
      case static_cast<char>(Phase::kFlowEnd):
        return Phase::kFlowEnd;
      default:
        return Phase::kUnknown;
    }
  }
  return Phase::kUnknown;
}

const absl::flat_hash_map<tsl::profiler::ContextType, absl::string_view>&
GetPrettyNames() {
  static const absl::NoDestructor<
      absl::flat_hash_map<tsl::profiler::ContextType, absl::string_view>>
      kPrettyNames({
          {tsl::profiler::ContextType::kGeneric, "Generic"},
          {tsl::profiler::ContextType::kLegacy, "Legacy"},
          {tsl::profiler::ContextType::kTfExecutor, "TF Executor"},
          {tsl::profiler::ContextType::kTfrtExecutor, "TFRT Executor"},
          {tsl::profiler::ContextType::kSharedBatchScheduler,
           "Shared Batch Scheduler"},
          {tsl::profiler::ContextType::kPjRt, "PjRt"},
          {tsl::profiler::ContextType::kAdaptiveSharedBatchScheduler,
           "Adaptive Shared Batch Scheduler"},
          {tsl::profiler::ContextType::kTfrtTpuRuntime, "TFRT Tpu Runtime"},
          {tsl::profiler::ContextType::kTpuEmbeddingEngine,
           "Tpu Embedding Engine"},
          {tsl::profiler::ContextType::kGpuLaunch, "Gpu Launch"},
          {tsl::profiler::ContextType::kBatcher, "Batcher"},
          {tsl::profiler::ContextType::kTpuStream, "Tpu Stream"},
          {tsl::profiler::ContextType::kTpuLaunch, "Tpu Launch"},
          {tsl::profiler::ContextType::kPathwaysExecutor, "Pathways Executor"},
          {tsl::profiler::ContextType::kPjrtLibraryCall, "Pjrt Library Call"},
          {tsl::profiler::ContextType::kThreadpoolEvent, "Threadpool Event"},
          {tsl::profiler::ContextType::kJaxServingExecutor,
           "Jax Serving Executor"},
          {tsl::profiler::ContextType::kScOffload, "Sc Offload"},
      });
  return *kPrettyNames;
}

tsl::profiler::ContextType GetContextTypeFromString(

    absl::string_view category) {
  static const absl::NoDestructor<
      absl::flat_hash_map<absl::string_view, tsl::profiler::ContextType>>
      kCategoryMap([] {
        absl::flat_hash_map<absl::string_view, tsl::profiler::ContextType> map;

        // 1. Add pretty names
        for (const auto& [type, name] : GetPrettyNames()) {
          map[name] = type;
        }

        // 2. Add canonical names from tsl::profiler::GetContextTypeString
        for (int i = 0; i <= static_cast<int>(
                                 tsl::profiler::ContextType::kLastContextType);
             ++i) {
          auto type = static_cast<tsl::profiler::ContextType>(i);
          absl::string_view name(tsl::profiler::GetContextTypeString(type));
          if (!name.empty()) {
            map.emplace(name, type);
          }
        }
        return map;
      }());

  if (auto it = kCategoryMap->find(category); it != kCategoryMap->end()) {
    return it->second;
  }
  return tsl::profiler::ContextType::kGeneric;
}

void ProcessProcessMetadata(const xprof::Process& process,
                            ParsedTraceEvents& result) {
  TraceEvent process_ev;
  process_ev.ph = Phase::kMetadata;
  process_ev.pid = process.id();
  process_ev.name = kProcessName;
  process_ev.args[kName] = process.name();
  result.flame_events.push_back(std::move(process_ev));

  if (process.has_sort_index()) {
    TraceEvent process_sort_ev;
    process_sort_ev.ph = Phase::kMetadata;
    process_sort_ev.pid = process.id();
    process_sort_ev.name = kProcessSortIndex;
    process_sort_ev.args[kSortIndex] = absl::StrCat(process.sort_index());
    result.flame_events.push_back(std::move(process_sort_ev));
  }

  for (const xprof::Thread& thread : process.threads()) {
    TraceEvent thread_ev;
    thread_ev.ph = Phase::kMetadata;
    thread_ev.pid = process.id();
    thread_ev.tid = thread.id();
    thread_ev.name = kThreadName;
    thread_ev.args[kName] = thread.name();
    result.flame_events.push_back(std::move(thread_ev));

    if (thread.has_sort_index()) {
      TraceEvent thread_sort_ev;
      thread_sort_ev.ph = Phase::kMetadata;
      thread_sort_ev.pid = process.id();
      thread_sort_ev.tid = thread.id();
      thread_sort_ev.name = kThreadSortIndex;
      thread_sort_ev.args[kSortIndex] = absl::StrCat(thread.sort_index());
      result.flame_events.push_back(std::move(thread_sort_ev));
    }
  }
}

void ProcessMetadataEvents(const xprof::TraceDataResponse& response,
                           ParsedTraceEvents& result) {
  for (const xprof::Process& process : response.metadata().processes()) {
    ProcessProcessMetadata(process, result);
  }
}

namespace {

size_t ProcessCompleteEventSeriesSliceImpl(
    const xprof::TraceEventSeries& series,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    size_t start_idx, size_t max_events, uint64_t& current_ts_ps,
    ParsedTraceEvents& result,
    std::optional<std::pair<uint64_t, uint64_t>> filter_range_ps = std::nullopt,
    bool reserve_slice = true) {
  const size_t total = static_cast<size_t>(series.deltas_size());
  if (start_idx >= total || max_events == 0) {
    return 0;
  }
  const size_t count = std::min(max_events, total - start_idx);
  const size_t end_idx = start_idx + count;
  if (reserve_slice && !filter_range_ps.has_value()) {
    // Callers append many slices (one per series) to the same batch, so grow
    // geometrically: reserving exactly `size() + count` would reallocate and
    // move every buffered event on each call, which is quadratic in the number
    // of series per batch.
    std::vector<TraceEvent>& events = result.flame_events;
    const size_t needed = events.size() + count;
    if (needed > events.capacity()) {
      // NOMUTANTS(SBR): Preallocation hint; functionally equivalent without
      // reserve.
      events.reserve(std::max(needed, 2 * events.capacity()));
    }
  }

  const xprof::TraceEventSeriesMetadata& metadata = series.metadata();
  SeriesEventMetadataCursor meta_cursor(series);
  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    const int i = static_cast<int>(idx);
    current_ts_ps += series.deltas(i);
    const uint64_t raw_dur_ps =
        i < series.durations_size() ? series.durations(i) : 0;
    const uint64_t dur_ps = duration_phase::StripPhaseBits(raw_dur_ps);
    if (filter_range_ps.has_value()) {
      if (current_ts_ps > filter_range_ps->second) {
        return total - start_idx;
      }
      const uint64_t end_ts_ps = current_ts_ps + dur_ps;
      if (end_ts_ps < filter_range_ps->first) {
        continue;
      }
    }
    const uint32_t name_ref =
        i < series.name_refs_size() ? series.name_refs(i) : metadata.name_ref();
    TraceEvent ev;
    if (duration_phase::IsCancel(raw_dur_ps)) {
      ev.ph = Phase::kDurationCancel;
    } else if (duration_phase::IsBegin(raw_dur_ps)) {
      ev.ph = Phase::kDurationBegin;
    } else if (duration_phase::IsEnd(raw_dur_ps)) {
      ev.ph = Phase::kDurationEnd;
    } else {
      ev.ph = Phase::kComplete;
    }
    ev.pid = metadata.process_id();
    ev.tid = metadata.thread_id();
    ev.ts = current_ts_ps / 1000000.0;
    ev.dur = dur_ps / 1000000.0;
    ev.name = std::string(get_interned_string(name_ref));

    const xprof::TraceEventMetadata* const ev_meta = meta_cursor.MetadataAt(i);
    const int64_t group_id =
        ResolveSeriesEventGroupId(meta_cursor, i, ev_meta);
    if (ev_meta != nullptr) {
      if (ev_meta->flow_id() != 0) {
        ev.flow_id = ev_meta->flow_id();
        ev.has_flow_id = true;
        if (ev_meta->flow_category() != 0) {
          ev.category = GetContextTypeFromString(
              get_interned_string(ev_meta->flow_category()));
        }
      }
      ev.serial = ev_meta->serial();
      AddHloArgs(*ev_meta, get_interned_string, ev);
    } else {
      ev.serial = 0;
    }
    ev.has_serial = true;
    if (group_id >= 0) {
      ev.group_id = group_id;
      ev.has_group_id = true;
    }
    ev.event_id = GenerateEventId(ev.name, ev.ts, ev.dur);

    // Flows are registered by DataProvider from flame events carrying
    // `has_flow_id`, so they are not duplicated into `flow_events` here.
    result.flame_events.push_back(std::move(ev));
  }
  return count;
}

}  // namespace

void ProcessCompleteEvents(const xprof::TraceDataResponse& response,
                           ParsedTraceEvents& result) {
  size_t total_deltas = 0;
  for (const xprof::TraceEventSeries& series : response.complete_events()) {
    total_deltas += series.deltas_size();
  }
  for (const xprof::TraceEventSeries& series : response.async_events()) {
    total_deltas += series.deltas_size();
  }
  // NOMUTANTS(SBR): Preallocation hint; functionally equivalent without
  // reserve.
  result.flame_events.reserve(result.flame_events.size() + total_deltas);
  for (const xprof::TraceEventSeries& series : response.complete_events()) {
    uint64_t current_ts_ps = 0;
    ProcessCompleteEventSeriesSliceImpl(
        series,
        [&](uint32_t ref) -> absl::string_view {
          return GetInternedString(response, ref);
        },
        0, static_cast<size_t>(series.deltas_size()), current_ts_ps, result,
        /*filter_range_ps=*/std::nullopt, /*reserve_slice=*/false);
  }
}

size_t ProcessCompleteEventSeriesSlice(
    const xprof::TraceEventSeries& series,
    absl::Span<const std::string> interned_strings, size_t start_idx,
    size_t max_events, uint64_t& current_ts_ps, ParsedTraceEvents& result,
    std::optional<std::pair<uint64_t, uint64_t>> filter_range_ps) {
  return ProcessCompleteEventSeriesSliceImpl(
      series,
      [&](uint32_t ref) -> absl::string_view {
        return GetInternedString(interned_strings, ref);
      },
      start_idx, max_events, current_ts_ps, result, filter_range_ps);
}

namespace {

void ProcessAsyncEventSeriesImpl(
    const xprof::TraceEventSeries& series,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    absl::flat_hash_map<AsyncEventKey, TraceEvent>& open_async_events,
    absl::flat_hash_set<AsyncEventKey>& inserted_this_call,
    ParsedTraceEvents& result) {
  const xprof::TraceEventSeriesMetadata& metadata = series.metadata();
  const absl::string_view series_name =
      get_interned_string(metadata.name_ref());
  const bool has_per_event_name_refs = series.name_refs_size() > 0;
  SeriesEventMetadataCursor meta_cursor(series);
  uint64_t current_ts_ps = 0;
  for (int i = 0; i < series.deltas_size(); ++i) {
    current_ts_ps += series.deltas(i);
    const double dur =
        i < series.durations_size()
            ? duration_phase::StripPhaseBits(series.durations(i)) / 1000000.0
            : 0.0;
    uint64_t flow_id = 0;
    tsl::profiler::ContextType category = tsl::profiler::ContextType::kGeneric;
    uint64_t serial = 0;
    const xprof::TraceEventMetadata* const ev_meta = meta_cursor.MetadataAt(i);
    const int64_t group_id =
        ResolveSeriesEventGroupId(meta_cursor, i, ev_meta);
    if (ev_meta != nullptr) {
      flow_id = ev_meta->flow_id();
      if (ev_meta->flow_category() != 0) {
        category = GetContextTypeFromString(
            get_interned_string(ev_meta->flow_category()));
      }
      serial = ev_meta->serial();
    }

    const uint32_t name_ref =
        (has_per_event_name_refs && i < series.name_refs_size())
            ? series.name_refs(i)
            : metadata.name_ref();
    TraceEvent ev;
    ev.pid = metadata.process_id();
    ev.ts = current_ts_ps / 1000000.0;
    ev.name = std::string(
        has_per_event_name_refs ? get_interned_string(name_ref) : series_name);
    ev.flow_id = flow_id;
    ev.has_flow_id = (flow_id != 0);
    ev.category = category;
    ev.serial = serial;
    ev.has_serial = true;
    if (ev_meta != nullptr) {
      AddHloArgs(*ev_meta, get_interned_string, ev);
    }
    if (group_id >= 0) {
      ev.group_id = group_id;
      ev.has_group_id = true;
    }

    // Async flow endpoints are registered directly from flame_events in
    // DataProvider, so we do not duplicate them into flow_events here.
    if (dur > 0.0) {
      // Pre-computed duration available, treat as complete event.
      ev.dur = dur;
      ev.ph = Phase::kComplete;
      ev.is_async = true;
      ev.event_id = GenerateEventId(ev.name, ev.ts, ev.dur);
      result.flame_events.push_back(std::move(ev));
    } else {
      // No duration, assume it's part of a separate Begin/End pair.
      const AsyncEventKey key(ev.pid, ev.name, ev.flow_id);
      const auto [it, inserted] =
          open_async_events.try_emplace(key, std::move(ev));
      if (inserted) {
        inserted_this_call.insert(key);
        // Begin (or End if chunks arrive out of chronological order)
        it->second.ph = Phase::kAsyncBegin;
      } else {
        TraceEvent& begin_ev = it->second;
        if (ev.ts == begin_ev.ts && !inserted_this_call.contains(key)) {
          // An endpoint carried over from an earlier call was re-sent by an
          // overlapping streaming chunk; ignore it rather than closing the
          // still-open event with zero duration. Endpoints inserted during this
          // call are paired, so zero-duration async events are completed.
          continue;
        }
        // Complete the async event pair. If the user panned left so the later
        // chunk arrived before the earlier chunk, normalize start and end
        // timestamps.
        if (ev.ts < begin_ev.ts) {
          std::swap(begin_ev.ts, ev.ts);
        }
        begin_ev.ph = Phase::kComplete;
        begin_ev.is_async = true;
        begin_ev.dur = ev.ts - begin_ev.ts;
        if (begin_ev.serial == 0 && ev.serial != 0) {
          begin_ev.serial = ev.serial;
        }
        if (ev.has_group_id && !begin_ev.has_group_id) {
          begin_ev.group_id = ev.group_id;
          begin_ev.has_group_id = true;
        }
        if (!ev.args.empty()) {
          begin_ev.args.insert(ev.args.begin(), ev.args.end());
        }
        begin_ev.event_id =
            GenerateEventId(begin_ev.name, begin_ev.ts, begin_ev.dur);
        result.flame_events.push_back(std::move(begin_ev));
        open_async_events.erase(it);
      }
    }
  }
  open_async_events.erase({metadata.process_id(), std::string(series_name), 0});
  for (int i = 0; i < series.name_refs_size(); ++i) {
    open_async_events.erase(
        {metadata.process_id(),
         std::string(get_interned_string(series.name_refs(i))), 0});
  }
}

}  // namespace

void ProcessAsyncEvents(
    const xprof::TraceDataResponse& response, ParsedTraceEvents& result,
    absl::flat_hash_map<AsyncEventKey, TraceEvent>* open_async_events) {
  size_t async_deltas = 0;
  for (const xprof::TraceEventSeries& series : response.async_events()) {
    async_deltas += series.deltas_size();
  }
  // NOMUTANTS(SBR): Preallocation hint; functionally equivalent without
  // reserve.
  result.flame_events.reserve(result.flame_events.size() + async_deltas);
  absl::flat_hash_map<AsyncEventKey, TraceEvent> local_async_events;
  auto& async_map = open_async_events ? *open_async_events : local_async_events;
  absl::flat_hash_set<AsyncEventKey> inserted_this_call;
  for (const xprof::TraceEventSeries& series : response.async_events()) {
    ProcessAsyncEventSeriesImpl(
        series,
        [&](uint32_t ref) -> absl::string_view {
          return GetInternedString(response, ref);
        },
        async_map, inserted_this_call, result);
  }
}

void ProcessAsyncEventSeries(
    const xprof::TraceEventSeries& series,
    absl::Span<const std::string> interned_strings, ParsedTraceEvents& result,
    absl::flat_hash_map<AsyncEventKey, TraceEvent>* open_async_events) {
  absl::flat_hash_map<AsyncEventKey, TraceEvent> local_async_events;
  auto& async_map = open_async_events ? *open_async_events : local_async_events;
  absl::flat_hash_set<AsyncEventKey> inserted_this_call;
  ProcessAsyncEventSeriesImpl(
      series,
      [&](uint32_t ref) -> absl::string_view {
        return GetInternedString(interned_strings, ref);
      },
      async_map, inserted_this_call, result);
}

CounterEvent DecodeCounterEventSeries(
    const xprof::TraceEventSeries& series,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    uint64_t* absl_nullable max_end_ps_out) {
  const xprof::TraceEventSeriesMetadata& metadata = series.metadata();
  CounterEvent ev;
  ev.pid = metadata.process_id();
  ev.name = std::string(get_interned_string(metadata.name_ref()));
  if (metadata.has_event_stats_ref()) {
    ev.event_stats =
        std::string(get_interned_string(metadata.event_stats_ref()));
  }

  const int deltas_count = series.deltas_size();
  ev.timestamps.reserve(static_cast<size_t>(deltas_count));
  ev.values.reserve(static_cast<size_t>(deltas_count));

  uint64_t current_ts_ps = 0;
  uint64_t prev_ts_ps = 0;
  bool is_sorted = true;
  for (int i = 0; i < deltas_count; ++i) {
    current_ts_ps = ApplySignedDeltaPs(current_ts_ps,
                                       static_cast<int64_t>(series.deltas(i)));
    if (max_end_ps_out != nullptr) {
      *max_end_ps_out = std::max(*max_end_ps_out, current_ts_ps);
    }
    if (i > 0 && current_ts_ps < prev_ts_ps) {
      is_sorted = false;
    }
    prev_ts_ps = current_ts_ps;

    ev.timestamps.push_back(current_ts_ps / 1000000.0);
    double val = 0.0;
    if (i < series.event_metadata_size()) {
      const xprof::TraceEventMetadata& ev_meta = series.event_metadata(i);
      if (ev_meta.has_counter_value_double()) {
        val = ev_meta.counter_value_double();
      } else if (ev_meta.has_counter_value_uint64()) {
        val = static_cast<double>(ev_meta.counter_value_uint64());
      }
    }
    ev.values.push_back(val);
    ev.min_value = std::min(ev.min_value, val);
    ev.max_value = std::max(ev.max_value, val);
  }

  if (ABSL_PREDICT_FALSE(!is_sorted)) {
    std::vector<size_t> order(static_cast<size_t>(deltas_count));
    for (size_t idx = 0; idx < order.size(); ++idx) {
      order[idx] = idx;
    }
    absl::c_stable_sort(order, [&ev](size_t lhs, size_t rhs) {
      return ev.timestamps[lhs] < ev.timestamps[rhs];
    });
    std::vector<Microseconds> sorted_timestamps;
    std::vector<double> sorted_values;
    sorted_timestamps.reserve(order.size());
    sorted_values.reserve(order.size());
    for (size_t idx : order) {
      sorted_timestamps.push_back(ev.timestamps[idx]);
      sorted_values.push_back(ev.values[idx]);
    }
    ev.timestamps = std::move(sorted_timestamps);
    ev.values = std::move(sorted_values);
  }

  return ev;
}

void ProcessCounterEvents(const xprof::TraceDataResponse& response,
                          ParsedTraceEvents& result) {
  for (const auto& series : response.counter_events()) {
    result.counter_events.push_back(DecodeCounterEventSeries(
        series, [&](uint32_t ref) -> absl::string_view {
          return GetInternedString(response, ref);
        }));
  }
}

void ProcessCounterEventSeries(const xprof::TraceEventSeries& series,
                               absl::Span<const std::string> interned_strings,
                               ParsedTraceEvents& result) {
  result.counter_events.push_back(
      DecodeCounterEventSeries(series, [&](uint32_t ref) -> absl::string_view {
        return GetInternedString(interned_strings, ref);
      }));
}

size_t ProcessOverviewSampledSeriesSlice(
    const xprof::TraceEventSeries& series,
    absl::Span<const std::string> interned_strings, size_t start_idx,
    size_t max_events, uint64_t& current_timestamp_ps,
    ParsedTraceEvents& result, bool& did_coalesce,
    std::vector<uint64_t>* active_parent_ends) {
  const ProcessId pid = series.metadata().process_id();
  const ThreadId tid = series.metadata().thread_id();
  const size_t total_events = static_cast<size_t>(series.deltas_size());
  if (start_idx >= total_events || max_events == 0) {
    return 0;
  }
  const size_t end_idx = std::min(total_events, start_idx + max_events);
  const size_t stride = std::clamp<size_t>(total_events / 2048, 2, 32);
  SeriesEventMetadataCursor meta_cursor(series);

  std::vector<uint64_t> local_parent_ends;
  if (active_parent_ends == nullptr) {
    // NOMUTANTS(SBR): Preallocation hint; functionally equivalent without
    // reserve.
    local_parent_ends.reserve(16);
  }
  std::vector<uint64_t>& parent_ends =
      active_parent_ends != nullptr ? *active_parent_ends : local_parent_ends;

  bool in_burst = false;
  size_t burst_count = 0;
  uint64_t burst_start_ps = 0;
  uint64_t burst_end_ps = 0;
  uint64_t burst_active_dur_ps = 0;
  uint64_t burst_dom_dur_ps = 0;
  uint32_t burst_dom_name_ref = 0;
  uint32_t burst_dom_serial = 0;
  bool burst_has_serial = false;
  int64_t burst_group_id = -1;
  int32_t burst_dom_hlo_op_ref = 0;
  int32_t burst_dom_hlo_module_ref = 0;
  const auto get_interned = [&](uint32_t ref) -> absl::string_view {
    return GetInternedString(interned_strings, ref);
  };

  auto flush_burst = [&]() {
    if (!in_burst) return;
    TraceEvent ev;
    ev.ph = Phase::kComplete;
    ev.pid = pid;
    ev.tid = tid;
    ev.ts = burst_start_ps / 1000000.0;
    ev.dur = (burst_end_ps > burst_start_ps ? (burst_end_ps - burst_start_ps)
                                            : burst_active_dur_ps) /
             1000000.0;
    if (burst_dom_name_ref < interned_strings.size()) {
      ev.name = interned_strings[burst_dom_name_ref];
    }
    if (burst_count == 1) {
      ev.serial = burst_dom_serial;
      ev.has_serial = burst_has_serial;
    } else {
      // Synthetic coalesced bursts do not match a single backend row; omit
      // serial so detail lookups do not query with a stretched duration.
      ev.serial = 0;
      ev.has_serial = false;
    }
    if (burst_group_id >= 0) {
      ev.group_id = burst_group_id;
      ev.has_group_id = true;
    }
    AddHloArgsFromRefs(PositiveRefOrZero(burst_dom_hlo_op_ref),
                       PositiveRefOrZero(burst_dom_hlo_module_ref),
                       interned_strings, ev);
    ev.event_id = GenerateEventId(ev.name, ev.ts, ev.dur);
    result.flame_events.push_back(std::move(ev));
    if (burst_count > 1) {
      did_coalesce = true;
    }
    in_burst = false;
    burst_count = 0;
  };

  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    const int i = static_cast<int>(idx);
    current_timestamp_ps += series.deltas(i);
    const uint64_t start_ps = current_timestamp_ps;
    const uint64_t raw_dur_ps =
        i < series.durations_size() ? series.durations(i) : 0;
    const uint64_t dur_ps = duration_phase::StripPhaseBits(raw_dur_ps);
    const uint64_t end_ps = start_ps + dur_ps;
    const bool is_begin = duration_phase::IsBegin(raw_dur_ps);
    const bool is_end = duration_phase::IsEnd(raw_dur_ps);
    // A cancellation (both phase bits) removes a span, so it takes no part in
    // coalescing: it neither bounds nor flushes the leaves around it.
    const bool is_cancel = duration_phase::IsCancel(raw_dur_ps);
    const bool is_complete = !is_begin && !is_end && !is_cancel;
    const xprof::TraceEventMetadata* const ev_meta_ptr =
        meta_cursor.MetadataAt(i);
    const int64_t group_id =
        ResolveSeriesEventGroupId(meta_cursor, i, ev_meta_ptr);
    const xprof::TraceEventMetadata& ev_meta =
        ev_meta_ptr != nullptr ? *ev_meta_ptr
                               : xprof::TraceEventMetadata::default_instance();
    const bool has_flow = (ev_meta.flow_id() != 0);

    bool parent_boundary_crossed = false;
    while (!is_cancel && !parent_ends.empty() &&
           parent_ends.back() <= start_ps) {
      parent_ends.pop_back();
      parent_boundary_crossed = true;
    }
    if (parent_boundary_crossed) {
      flush_burst();
    }

    // Whether the event overlaps the next event laid out, skipping cancels.
    // Only read for complete events, so not computed for split pieces and
    // cancels (a run of cancels would rescan the rest of the run each).
    bool overlaps_next = false;
    if (is_complete) {
      uint64_t peek_ts_ps = start_ps;
      for (size_t j = idx + 1; j < total_events; ++j) {
        const int k = static_cast<int>(j);
        peek_ts_ps = ApplySignedDeltaPs(
            peek_ts_ps, static_cast<int64_t>(series.deltas(k)));
        if (k >= series.durations_size() ||
            !duration_phase::IsCancel(series.durations(k))) {
          overlaps_next = peek_ts_ps < end_ps;
          break;
        }
      }
    }
    const bool exceeds_parent =
        !parent_ends.empty() && (end_ps > parent_ends.back());

    const bool can_coalesce_leaf = !overlaps_next && !exceeds_parent &&
                                   is_complete && !has_flow &&
                                   idx > start_idx && idx + 1 < end_idx;

    if (!can_coalesce_leaf) {
      if (!is_cancel) flush_burst();
      if (overlaps_next && is_complete) {
        parent_ends.push_back(end_ps);
      }
      TraceEvent ev;
      if (is_cancel) {
        ev.ph = Phase::kDurationCancel;
      } else if (is_begin) {
        ev.ph = Phase::kDurationBegin;
      } else if (is_end) {
        ev.ph = Phase::kDurationEnd;
      } else {
        ev.ph = Phase::kComplete;
      }
      ev.pid = pid;
      ev.tid = tid;
      ev.ts = start_ps / 1000000.0;
      ev.dur = dur_ps / 1000000.0;
      const uint32_t name_ref = i < series.name_refs_size()
                                    ? series.name_refs(i)
                                    : series.metadata().name_ref();
      if (name_ref < interned_strings.size()) {
        ev.name = interned_strings[name_ref];
      }
      if (has_flow) {
        ev.flow_id = ev_meta.flow_id();
        ev.has_flow_id = true;
        if (ev_meta.flow_category() != 0 &&
            ev_meta.flow_category() < interned_strings.size()) {
          ev.category = GetContextTypeFromString(
              interned_strings[ev_meta.flow_category()]);
        }
      }
      ev.serial = ev_meta.serial();
      ev.has_serial = true;
      if (ev_meta_ptr != nullptr) {
        AddHloArgs(*ev_meta_ptr, get_interned, ev);
      }
      if (group_id >= 0) {
        ev.group_id = group_id;
        ev.has_group_id = true;
      }
      ev.event_id = GenerateEventId(ev.name, ev.ts, ev.dur);
      // Flows are registered by DataProvider from flame events carrying
      // `has_flow_id`, so they are not duplicated into `flow_events` here.
      result.flame_events.push_back(std::move(ev));
      continue;
    }

    const uint32_t name_ref = i < series.name_refs_size()
                                  ? series.name_refs(i)
                                  : series.metadata().name_ref();
    const uint32_t serial = ev_meta.serial();
    const int32_t hlo_op_ref = ev_meta.hlo_op_ref();
    const int32_t hlo_module_ref = ev_meta.hlo_module_ref();
    if (in_burst) {
      const uint64_t gap_ps =
          start_ps > burst_end_ps ? (start_ps - burst_end_ps) : 0ULL;
      const uint64_t max_allowed_gap_ps =
          std::max<uint64_t>(burst_active_dur_ps * 2, 500000ULL);
      if (burst_count >= stride || gap_ps > max_allowed_gap_ps ||
          group_id != burst_group_id) {
        flush_burst();
      }
    }
    if (!in_burst) {
      in_burst = true;
      burst_count = 1;
      burst_start_ps = start_ps;
      burst_end_ps = end_ps;
      burst_active_dur_ps = dur_ps;
      burst_dom_dur_ps = dur_ps;
      burst_dom_name_ref = name_ref;
      burst_dom_serial = serial;
      burst_has_serial = true;
      burst_group_id = group_id;
      burst_dom_hlo_op_ref = hlo_op_ref;
      burst_dom_hlo_module_ref = hlo_module_ref;
    } else {
      ++burst_count;
      burst_end_ps = std::max(burst_end_ps, end_ps);
      burst_active_dur_ps += dur_ps;
      if (dur_ps >= burst_dom_dur_ps) {
        burst_dom_dur_ps = dur_ps;
        burst_dom_name_ref = name_ref;
        burst_dom_serial = serial;
        burst_dom_hlo_op_ref = hlo_op_ref;
        burst_dom_hlo_module_ref = hlo_module_ref;
      }
    }
  }
  flush_burst();
  return end_idx - start_idx;
}

}  // namespace traceviewer
