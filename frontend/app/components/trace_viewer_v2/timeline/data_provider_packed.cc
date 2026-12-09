#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "google/protobuf/arena.h"
#include "tsl/profiler/lib/context_types.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider.h"
#include "frontend/app/components/trace_viewer_v2/timeline/data_provider_internal.h"
#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"
#include "frontend/app/components/trace_viewer_v2/timeline/time_range.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/track_packer.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event_parser_core.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/wire_trace_reader.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace traceviewer {

namespace {

using ::traceviewer::internal::AsyncTrackLevels;
using ::traceviewer::internal::CheckProcessTrackPresence;
using ::traceviewer::internal::ClearTimelineForEmptyTrace;
using ::traceviewer::internal::CompareThreadsForSort;
using ::traceviewer::internal::EmitProcessHeaderGroup;
using ::traceviewer::internal::EmitTecTracksGroup;
using ::traceviewer::internal::FinalizeProcessHeaderGroup;
using ::traceviewer::internal::GetEventFlameChartLevel;
using ::traceviewer::internal::GetFlowColorForCategory;
using ::traceviewer::internal::GetSortedProcessIds;
using ::traceviewer::internal::GetTop5FlowCategories;
using ::traceviewer::internal::IsUnrankedMpmdProcess;
using ::traceviewer::internal::kSourceCode;
using ::traceviewer::internal::kSyntheticOpenSpanTidBit;
using ::traceviewer::internal::MergeProcessSortIndices;
using ::traceviewer::internal::PopulateCounterTrack;
using ::traceviewer::internal::ProcessHeaderGroup;
using ::traceviewer::internal::ProcessTrackPresence;
using ::traceviewer::internal::ResolveThreadName;
using ::traceviewer::internal::ResolveThreadTrackExpandedState;
using ::traceviewer::internal::ShouldSkipEmptyMpmdSyncTrack;
using ::traceviewer::internal::SortCounterIndices;
using ::traceviewer::internal::ThreadLevelInfo;
using ::traceviewer::internal::UpdateFlowCategories;
using ::traceviewer::internal::UpdateTimelineTimeRanges;

struct FastFlowThreadInfo {
  static constexpr uint32_t kNoBucket = std::numeric_limits<uint32_t>::max();
  int start_level = 0;
  int end_level = 0;
  uint32_t bucket_id = kNoBucket;
  bool all_levels_match_tid = false;
  bool has_pid_async = false;
};

struct PendingFlowEndpoint {
  static constexpr uint8_t kWriteSource = 1 << 0;
  static constexpr uint8_t kWriteTarget = 1 << 1;
  static constexpr uint8_t kWriteNextSource = 1 << 2;

  uint64_t max_rel_ps = 0;  // MaxStartPsAtOrBelowUs(ts) - data.time_origin_ps.
  Microseconds ts = 0.0;
  uint32_t flow_line_idx = 0;
  uint32_t role_flags = 0;  // Bitmask of kWriteSource/kWriteTarget/kWriteNext*.
};
static_assert(sizeof(PendingFlowEndpoint) == 24,
              "PendingFlowEndpoint must stay compact (24 bytes).");

struct ThreadFlowBucket {
  ProcessId pid = 0;
  ThreadId tid = 0;
  int start_level = 0;
  int end_level = 0;
  bool has_pid_async = false;
  std::vector<PendingFlowEndpoint> queries;
};

// Computes the largest picosecond timestamp `p` such that
// `static_cast<double>(p) / 1e6 <= ts` for `0.0 <= ts <= 4.5e9`.
inline uint64_t MaxStartPsAtOrBelowUs(Microseconds ts) {
  uint64_t max_ps = static_cast<uint64_t>(ts * 1e6);
  while (max_ps > 0 && static_cast<double>(max_ps) / 1e6 > ts) {
    --max_ps;
  }
  while (static_cast<double>(max_ps + 1) / 1e6 <= ts) {
    ++max_ps;
  }
  return max_ps;
}

void NoOpReleaseSlice(size_t) {}

inline uint64_t SaturatingAddPs(uint64_t a, uint64_t b) {
  return (b > std::numeric_limits<uint64_t>::max() - a)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

// Resolves all deferred per-thread flow endpoint queries using a sorted
// top-down galloping sweep over packed levels, falling back to per-PID async
// tracks when `bucket.has_pid_async` is set.
void ResolveThreadFlowBucket(ThreadFlowBucket& bucket,
                             const AsyncTrackLevels& async_track_levels,
                             FlameChartTimelineData& data) {
  // Sort by (max_rel_ps asc, ts asc). Since MaxStartPsAtOrBelowUs(ts) is
  // monotonically non-decreasing in ts, BOTH max_rel_ps and ts are guaranteed
  // monotonically non-decreasing across bucket.queries.
  absl::c_sort(bucket.queries,
               [](const PendingFlowEndpoint& a, const PendingFlowEndpoint& b) {
                 if (a.max_rel_ps != b.max_rel_ps)
                   return a.max_rel_ps < b.max_rel_ps;
                 return a.ts < b.ts;
               });

  const auto write_level = [&data](const PendingFlowEndpoint& q, int lvl) {
    if (q.role_flags & PendingFlowEndpoint::kWriteSource) {
      data.flow_lines[q.flow_line_idx].source_level = lvl;
    }
    if (q.role_flags & PendingFlowEndpoint::kWriteTarget) {
      data.flow_lines[q.flow_line_idx].target_level = lvl;
    }
    if (q.role_flags & PendingFlowEndpoint::kWriteNextSource) {
      data.flow_lines[q.flow_line_idx + 1].source_level = lvl;
    }
  };

  // When the PID has async tracks, test `start_level` too so we know whether
  // to fall through to async_track_levels[pid]; otherwise `start_level` is
  // already written as the placeholder default.
  const int min_sweep_level =
      bucket.has_pid_async ? bucket.start_level : bucket.start_level + 1;
  size_t active_count = bucket.queries.size();

  for (int lvl = bucket.end_level - 1;
       lvl >= min_sweep_level && active_count > 0; --lvl) {
    const size_t start_off = data.level_offsets[lvl];
    const size_t end_off = data.level_offsets[lvl + 1];
    if (start_off >= end_off) continue;

    bool has_stats = false;
    uint64_t lvl_min_start_ps = 0;
    double lvl_max_end_us_tol = 0.0;
    if (static_cast<size_t>(lvl) < data.level_stats.size()) {
      const FlameChartTimelineData::LevelStats& stats = data.level_stats[lvl];
      if (stats.count == end_off - start_off) {
        has_stats = true;
        lvl_min_start_ps = stats.min_start_ps;
        const double lvl_max_end_us =
            static_cast<double>(stats.max_end_ps) / 1e6;
        // Cover up to 5*eps (~2.5 ULP) IEEE-754 rounding divergence between
        // `EntryStartUs(idx) + EntryTotalUs(idx)` and `max_end_ps / 1e6`
        // across all timestamp scales (fixed +1e-9 rounds to 0 at >= 16.78 s).
        lvl_max_end_us_tol = lvl_max_end_us * (1.0 + 1e-14) + 1e-9;
        if (bucket.queries[active_count - 1].max_rel_ps + data.time_origin_ps <
                lvl_min_start_ps ||
            lvl_max_end_us_tol < bucket.queries[0].ts) {
          continue;
        }
      }
    }

    size_t cursor = start_off;
    size_t cached_idx = std::numeric_limits<size_t>::max();
    double cached_end_us = 0.0;
    size_t out = 0;

    for (size_t k = 0; k < active_count; ++k) {
      const PendingFlowEndpoint q = bucket.queries[k];
      if (has_stats) {
        if (q.max_rel_ps + data.time_origin_ps < lvl_min_start_ps) {
          bucket.queries[out++] = q;
          continue;
        }
        if (lvl_max_end_us_tol < q.ts) {
          if (out != k) {
            std::move(
                bucket.queries.begin() + static_cast<ptrdiff_t>(k),
                bucket.queries.begin() + static_cast<ptrdiff_t>(active_count),
                bucket.queries.begin() + static_cast<ptrdiff_t>(out));
          }
          out += (active_count - k);
          break;
        }
      }

      // Galloping (exponential) advance of `cursor` to exact upper_bound of
      // q.max_rel_ps in [cursor, end_off): O(1 + log2(gap)) per query.
      if (cursor < end_off &&
          data.packed_start_ps_.Get(cursor) <= q.max_rel_ps) {
        // NOMUTANTS(AOR): Exponential galloping step-size hint for 2.92x flow
        // sweep; linear/other positive growth factors preserve exact
        // binary-search result.
        size_t step = 1;
        size_t hi = cursor + 1;
        while (hi < end_off && data.packed_start_ps_.Get(hi) <= q.max_rel_ps) {
          cursor = hi;
          step <<= 1;  // NOMUTANTS(AOR): Exponential galloping step-size hint.
          hi = (end_off - cursor > step) ? (cursor + step) : end_off;
        }
        // Binary search in (cursor, hi] for first element > q.max_rel_ps.
        size_t lo = cursor + 1;
        while (lo < hi) {
          const size_t mid = lo + (hi - lo) / 2;
          if (data.packed_start_ps_.Get(mid) <= q.max_rel_ps) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        cursor = lo;
      }

      bool matched = false;
      if (cursor > start_off) {
        const size_t idx = cursor - 1;
        if (idx != cached_idx) {
          cached_idx = idx;
          cached_end_us = data.EntryStartUs(idx) + data.EntryTotalUs(idx);
        }
        matched = (cached_end_us >= q.ts);
      }

      if (matched) {
        write_level(q, lvl);
      } else {
        bucket.queries[out++] = q;
      }
    }
    active_count = out;
  }

  // Only if this PID has async tracks AND queries remained uncovered after all
  // sync levels [start_level, end_level): resolve via async_track_levels[pid].
  if (bucket.has_pid_async && active_count > 0) {
    const auto it_pid = async_track_levels.find(bucket.pid);
    for (size_t k = 0; k < active_count; ++k) {
      const PendingFlowEndpoint& q = bucket.queries[k];
      int resolved = bucket.start_level;
      bool found = false;
      for (const auto& [track_name, track_info] : it_pid->second) {
        for (int lvl = track_info.end_level - 1; lvl >= track_info.start_level;
             --lvl) {
          const Group* grp = data.FindGroupForLevel(lvl);
          if (grp != nullptr && grp->tid != bucket.tid) continue;
          if (data.FindEventIndexAt(lvl, q.ts) >= 0) {
            resolved = lvl;
            found = true;
            break;
          }
        }
        if (found) break;
      }
      if (resolved != bucket.start_level) {
        write_level(q, resolved);
      }
    }
  }
}

// Builds the per-(pid, tid) lookup table for sync tracks and registers
// async-only `(pid, tid)` endpoints with empty sync ranges so flows targeting
// async tracks resolve via `async_track_levels` without widening sync tracks.
absl::flat_hash_map<std::pair<ProcessId, ThreadId>, FastFlowThreadInfo>
BuildFastFlowThreadMap(const absl::btree_map<std::pair<ProcessId, ThreadId>,
                                             ThreadLevelInfo>& thread_levels,
                       const AsyncTrackLevels& async_track_levels,
                       const FlameChartTimelineData& data) {
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, FastFlowThreadInfo>
      fast_thread_levels;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  fast_thread_levels.reserve(thread_levels.size());
  for (const auto& [pid_tid, info] : thread_levels) {
    bool all_match = true;
    for (int lvl = info.start_level; lvl < info.end_level; ++lvl) {
      const Group* grp = data.FindGroupForLevel(lvl);
      if (grp != nullptr && grp->tid != pid_tid.second) {
        all_match = false;
        break;
      }
    }
    const bool has_pid_async = async_track_levels.contains(pid_tid.first);
    fast_thread_levels.try_emplace(
        pid_tid, FastFlowThreadInfo{.start_level = info.start_level,
                                    .end_level = info.end_level,
                                    .bucket_id = FastFlowThreadInfo::kNoBucket,
                                    .all_levels_match_tid = all_match,
                                    .has_pid_async = has_pid_async});
  }
  for (const auto& [pid, tracks] : async_track_levels) {
    for (const auto& [name, info] : tracks) {
      for (int lvl = info.start_level; lvl < info.end_level; ++lvl) {
        const Group* grp = data.FindGroupForLevel(lvl);
        if (grp == nullptr) continue;
        fast_thread_levels.try_emplace(
            {pid, grp->tid},
            FastFlowThreadInfo{.start_level = grp->start_level,
                               .end_level = grp->start_level,
                               .bucket_id = FastFlowThreadInfo::kNoBucket,
                               .all_levels_match_tid = true,
                               .has_pid_async = true});
      }
    }
  }
  return fast_thread_levels;
}

struct EnqueueFlowResult {
  uint32_t bucket_id = FastFlowThreadInfo::kNoBucket;
  uint32_t query_idx = 0;
  int resolved_level = 0;
};

// Emits Phase 1 flow lines and buckets multi-level or async-eligible endpoints
// for Phase 2 sorted per-thread resolution.
class ProtoFlowLineBuilder {
 public:
  ProtoFlowLineBuilder(
      absl::flat_hash_map<std::pair<ProcessId, ThreadId>, FastFlowThreadInfo>&
          fast_thread_levels,
      const AsyncTrackLevels& async_track_levels,
      absl::Span<const int> top_5_flow_categories, const ColorPalette& palette,
      FlameChartTimelineData& data, TimeBounds& bounds,
      std::vector<ThreadFlowBucket>& buckets)
      : contiguous_(data.HasContiguousLevelOrder()),
        max_valid_lvl_(static_cast<int>(data.level_offsets.size()) - 1),
        packed_size_(data.packed_start_ps_.size()),
        fast_thread_levels_(fast_thread_levels),
        async_track_levels_(async_track_levels),
        top_5_flow_categories_(top_5_flow_categories),
        palette_(palette),
        data_(data),
        bounds_(bounds),
        buckets_(buckets) {}

  void EmitGroup(uint64_t flow_id,
                 const FlatFlowEndpointMap::GroupView& flow_events) {
    if (flow_events.size() < 2) return;
    const uint32_t range_begin = static_cast<uint32_t>(data_.flow_lines.size());
    bool have_prev_v = false;
    FastFlowThreadInfo* prev_v_info = nullptr;
    uint32_t prev_v_bucket_id = FastFlowThreadInfo::kNoBucket;
    uint32_t prev_v_query_idx = 0;
    int prev_v_resolved_level = 0;

    for (size_t i = 0; i + 1 < flow_events.size(); ++i) {
      const FlowEndpoint u = flow_events[i];
      const FlowEndpoint v = flow_events[i + 1];
      FastFlowThreadInfo* u_info =
          have_prev_v ? prev_v_info : LookupFastThread(u.pid, u.tid);
      FastFlowThreadInfo* v_info = LookupFastThread(v.pid, v.tid);
      if (u_info == nullptr || v_info == nullptr) {
        have_prev_v = false;
        continue;
      }

      const uint32_t line_idx = static_cast<uint32_t>(data_.flow_lines.size());
      const ImU32 flow_color =
          GetFlowColorForCategory(u.category, top_5_flow_categories_, palette_);
      data_.flow_lines.push_back(FlowLine{.source_ts = u.ts,
                                          .target_ts = v.ts,
                                          .source_level = u_info->start_level,
                                          .target_level = v_info->start_level,
                                          .color = flow_color,
                                          .category = u.category});

      if (have_prev_v) {
        if (prev_v_bucket_id != FastFlowThreadInfo::kNoBucket) {
          buckets_[prev_v_bucket_id].queries[prev_v_query_idx].role_flags |=
              PendingFlowEndpoint::kWriteNextSource;
        } else {
          data_.flow_lines[line_idx].source_level = prev_v_resolved_level;
        }
      } else {
        (void)EnqueueOrResolve(u, *u_info, line_idx,
                               PendingFlowEndpoint::kWriteSource);
      }

      const EnqueueFlowResult v_res = EnqueueOrResolve(
          v, *v_info, line_idx, PendingFlowEndpoint::kWriteTarget);
      have_prev_v = true;
      prev_v_info = v_info;
      prev_v_bucket_id = v_res.bucket_id;
      prev_v_query_idx = v_res.query_idx;
      prev_v_resolved_level = v_res.resolved_level;

      bounds_.min = std::min(bounds_.min, u.ts);
      bounds_.max = std::max(bounds_.max, u.ts);
      bounds_.min = std::min(bounds_.min, v.ts);
      bounds_.max = std::max(bounds_.max, v.ts);
    }

    const uint32_t range_end = static_cast<uint32_t>(data_.flow_lines.size());
    if (range_end > range_begin) {
      data_.flow_line_ranges_by_flow_id.try_emplace(
          flow_id, FlameChartTimelineData::FlowLineRange{.begin = range_begin,
                                                         .end = range_end});
    }
  }

 private:
  FastFlowThreadInfo* absl_nullable LookupFastThread(ProcessId pid,
                                                     ThreadId tid) {
    if (cached_fast_info_ != nullptr && pid == cached_pid_ &&
        tid == cached_tid_) {
      return cached_fast_info_;
    }
    const auto it = fast_thread_levels_.find({pid, tid});
    if (it == fast_thread_levels_.end()) return nullptr;
    cached_pid_ = pid;
    cached_tid_ = tid;
    cached_fast_info_ = &it->second;
    return cached_fast_info_;
  }

  void WriteDirectLevel(uint32_t line_idx, uint8_t role_flag, int lvl) {
    if (role_flag & PendingFlowEndpoint::kWriteSource) {
      data_.flow_lines[line_idx].source_level = lvl;
    } else {
      data_.flow_lines[line_idx].target_level = lvl;
    }
  }

  EnqueueFlowResult EnqueueOrResolve(const FlowEndpoint& e,
                                     FastFlowThreadInfo& info,
                                     uint32_t line_idx, uint8_t role_flag) {
    if (!contiguous_ || !info.all_levels_match_tid ||
        !(e.ts >= 0.0 && e.ts <= 4.5e9) || info.start_level < 0 ||
        info.end_level > max_valid_lvl_ ||
        data_.level_offsets[info.end_level] > packed_size_) {
      const int resolved = GetEventFlameChartLevel(
          e,
          ThreadLevelInfo{.start_level = info.start_level,
                          .end_level = info.end_level},
          async_track_levels_, data_);
      WriteDirectLevel(line_idx, role_flag, resolved);
      return {.resolved_level = resolved};
    }
    if (info.end_level <= info.start_level + 1 && !info.has_pid_async) {
      return {.resolved_level = info.start_level};
    }
    const uint64_t max_ps = MaxStartPsAtOrBelowUs(e.ts);
    if (max_ps < data_.time_origin_ps) {
      if (!info.has_pid_async) {
        return {.resolved_level = info.start_level};
      }
      const int resolved = GetEventFlameChartLevel(
          e,
          ThreadLevelInfo{.start_level = info.start_level,
                          .end_level = info.end_level},
          async_track_levels_, data_);
      WriteDirectLevel(line_idx, role_flag, resolved);
      return {.resolved_level = resolved};
    }

    if (info.bucket_id == FastFlowThreadInfo::kNoBucket) {
      info.bucket_id = static_cast<uint32_t>(buckets_.size());
      buckets_.push_back(ThreadFlowBucket{.pid = e.pid,
                                          .tid = e.tid,
                                          .start_level = info.start_level,
                                          .end_level = info.end_level,
                                          .has_pid_async = info.has_pid_async});
    }
    std::vector<PendingFlowEndpoint>& queries =
        buckets_[info.bucket_id].queries;
    const uint32_t query_idx = static_cast<uint32_t>(queries.size());
    queries.push_back(PendingFlowEndpoint{
        .max_rel_ps = max_ps - data_.time_origin_ps,
        .ts = e.ts,
        .flow_line_idx = line_idx,
        .role_flags = role_flag,
    });
    return {.bucket_id = info.bucket_id, .query_idx = query_idx};
  }

  bool contiguous_ = false;
  int max_valid_lvl_ = -1;
  size_t packed_size_ = 0;
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, FastFlowThreadInfo>&
      fast_thread_levels_;
  const AsyncTrackLevels& async_track_levels_;
  absl::Span<const int> top_5_flow_categories_;
  const ColorPalette& palette_;
  FlameChartTimelineData& data_;
  TimeBounds& bounds_;
  std::vector<ThreadFlowBucket>& buckets_;
  ProcessId cached_pid_ = 0;
  ThreadId cached_tid_ = 0;
  FastFlowThreadInfo* cached_fast_info_ = nullptr;
};

void GenerateProtoFlowLines(
    const TraceInformation<ProtoEventRef>& trace_info,
    const absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo>&
        thread_levels,
    const AsyncTrackLevels& async_track_levels,
    absl::Span<const int> top_5_flow_categories, FlameChartTimelineData& data,
    TimeBounds& bounds, const ColorPalette& palette) {
  absl::flat_hash_map<std::pair<ProcessId, ThreadId>, FastFlowThreadInfo>
      fast_thread_levels =
          BuildFastFlowThreadMap(thread_levels, async_track_levels, data);

  const FlatFlowEndpointMap::GroupCounts flow_counts =
      trace_info.flow_events_by_id.CountMultiEndpointGroups();
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  data.flow_lines.reserve(data.flow_lines.size() + flow_counts.segments);
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  data.flow_line_ranges_by_flow_id.reserve(
      data.flow_line_ranges_by_flow_id.size() +
      flow_counts.multi_endpoint_groups);

  // Phase 1: Emit flow lines with placeholder `start_level` and enqueue
  // multi-level / async-eligible endpoints into per-(pid, tid) buckets.
  std::vector<ThreadFlowBucket> buckets;
  ProtoFlowLineBuilder builder(fast_thread_levels, async_track_levels,
                               top_5_flow_categories, palette, data, bounds,
                               buckets);
  trace_info.flow_events_by_id.ForEachGroup(
      [&](uint64_t flow_id, const FlatFlowEndpointMap::GroupView& flow_events) {
        builder.EmitGroup(flow_id, flow_events);
      });

  // Phase 2: Resolve all queued endpoints via sorted per-thread galloping
  // sweeps over packed levels.
  for (ThreadFlowBucket& bucket : buckets) {
    ResolveThreadFlowBucket(bucket, async_track_levels, data);
  }
}

struct TrackCompleteSeriesSource {
  std::vector<const xprof::TraceEventSeries*> proto_series;
  std::vector<const WireSeriesView*> wire_series;
  std::vector<size_t> wire_slice_indices;
};

void AppendSeriesModuleIntervals(
    const xprof::TraceEventSeries& series,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TableInterner& module_interner,
    std::vector<ModuleInterval>& raw_module_intervals) {
  const xprof::TraceEventSeriesMetadata& meta = series.metadata();
  uint64_t cur_ts_ps = 0;
  const int xla_deltas_count = series.deltas_size();
  for (int i = 0; i < xla_deltas_count; ++i) {
    cur_ts_ps =
        ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(series.deltas(i)));
    const uint32_t name_ref =
        i < series.name_refs_size() ? series.name_refs(i) : meta.name_ref();
    const uint64_t dur_ps =
        i < series.durations_size()
            ? duration_phase::StripPhaseBits(series.durations(i))
            : 0;
    const Microseconds start = cur_ts_ps / 1000000.0;
    const Microseconds dur = dur_ps / 1000000.0;
    const uint32_t mod_idx =
        module_interner.Intern(get_interned_string(name_ref));
    raw_module_intervals.push_back(
        {.start = start, .end = start + dur, .module_index = mod_idx});
  }
}

void AppendSeriesModuleIntervals(
    WireSeriesCursor& cursor,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TableInterner& module_interner,
    std::vector<ModuleInterval>& raw_module_intervals) {
  uint64_t cur_ts_ps = 0;
  uint64_t delta_ps = 0;
  uint64_t raw_dur_ps = 0;
  uint32_t name_ref = 0;
  while (cursor.ReadNext(delta_ps, raw_dur_ps, name_ref)) {
    cur_ts_ps = ApplySignedDeltaPs(cur_ts_ps, static_cast<int64_t>(delta_ps));
    const uint64_t dur_ps = duration_phase::StripPhaseBits(raw_dur_ps);
    const Microseconds start = cur_ts_ps / 1000000.0;
    const Microseconds dur = dur_ps / 1000000.0;
    const uint32_t mod_idx =
        module_interner.Intern(get_interned_string(name_ref));
    raw_module_intervals.push_back(
        {.start = start, .end = start + dur, .module_index = mod_idx});
  }
}

// Owns a split protobuf wire slice, storing small slices in an uninitialized
// exact-size buffer and moving incrementally grown large (> 1 MiB) slices
// directly from `std::string` without a second allocation or `memcpy`.
struct OwnedWireSliceBuffer {
  std::variant<tensorflow::profiler::UninitializedByteBuffer, std::string>
      storage;

  absl::string_view view() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    if (const auto* raw =
            std::get_if<tensorflow::profiler::UninitializedByteBuffer>(
                &storage);
        raw != nullptr) {
      return raw->view();
    }
    return std::get<std::string>(storage);
  }

  void Reset() {
    if (auto* str = std::get_if<std::string>(&storage); str != nullptr) {
      std::string().swap(*str);
    }
    storage.emplace<tensorflow::profiler::UninitializedByteBuffer>();
  }
};

// Incremental streaming protobuf wire splitter that extracts Field 1
// (complete_events) and Field 3 (async_events) payloads into individual
// OwnedWireSliceBuffer instances while appending remaining wire records
// (fields 2, 4..8) into non_complete_wire.
class IncrementalWireSplitter {
 public:
  static constexpr size_t kMaxTotalDecompressedBytes = size_t{2} << 30;
  static constexpr size_t kMaxWireSlices = size_t{1} << 20;

  IncrementalWireSplitter(
      std::string& non_complete_wire,
      std::vector<OwnedWireSliceBuffer>& field1_buffers,
      std::vector<OwnedWireSliceBuffer>& field3_buffers,
      size_t max_total_decompressed_bytes = kMaxTotalDecompressedBytes,
      size_t max_slice_count = kMaxWireSlices)
      : non_complete_wire_(non_complete_wire),
        field1_buffers_(field1_buffers),
        field3_buffers_(field3_buffers),
        max_total_decompressed_bytes_(max_total_decompressed_bytes),
        max_slice_count_(max_slice_count) {}

  bool OnChunk(absl::string_view chunk) {
    if (chunk.size() > max_total_decompressed_bytes_ - total_received_bytes_) {
      return false;
    }
    total_received_bytes_ += chunk.size();
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(chunk.data());
    const uint8_t* const end = ptr + chunk.size();

    while (ptr < end) {
      switch (state_) {
        case State::kReadTag: {
          uint64_t val = 0;
          const VarintStatus status = ConsumeVarintByte(*ptr++, val);
          if (status == VarintStatus::kOverflow) {
            return false;
          }
          if (status == VarintStatus::kIncomplete) {
            break;
          }
          if (val > std::numeric_limits<uint32_t>::max()) {
            return false;
          }
          const uint32_t tag = static_cast<uint32_t>(val);
          const uint32_t field_num = tag >> 3;
          const uint32_t wire_type = tag & 7;
          if (field_num == 0 || wire_type == 3 || wire_type == 4 ||
              wire_type >= 6) {
            return false;
          }

          if (field_num == 1 || field_num == 3) {
            if (wire_type != 2) {
              return false;
            }
            active_slice_buffers_ =
                (field_num == 1) ? &field1_buffers_ : &field3_buffers_;
            varint_len_ = 0;
            state_ = State::kReadSlicedFieldLength;
          } else {
            FlushVarintToNonComplete();
            if (wire_type == 0) {
              state_ = State::kReadNonField1Varint;
            } else if (wire_type == 1) {
              fixed_bytes_remaining_ = 8;
              state_ = State::kReadNonField1Fixed;
            } else if (wire_type == 2) {
              state_ = State::kReadNonField1Length;
            } else {
              // wire_type == 5 (3, 4, 6, 7 rejected above).
              fixed_bytes_remaining_ = 4;
              state_ = State::kReadNonField1Fixed;
            }
          }
          break;
        }

        case State::kReadSlicedFieldLength: {
          uint64_t val = 0;
          const VarintStatus status = ConsumeVarintByte(*ptr++, val);
          if (status == VarintStatus::kOverflow) {
            return false;
          }
          if (status == VarintStatus::kIncomplete) {
            break;
          }
          if (val > static_cast<uint64_t>(RemainingBudget(ptr, end))) {
            return false;
          }
          if (field1_buffers_.size() + field3_buffers_.size() >=
              max_slice_count_) {
            return false;
          }
          const size_t len = static_cast<size_t>(val);
          varint_len_ = 0;
          sliced_payload_len_ = len;
          sliced_payload_pos_ = 0;
          if (len == 0) {
            active_slice_buffers_->emplace_back();
            state_ = State::kReadTag;
          } else if (len <= kMaxEagerSliceAllocBytes) {
            using_large_slice_staging_ = false;
            active_slice_buffers_->emplace_back();
            auto& buf = std::get<tensorflow::profiler::UninitializedByteBuffer>(
                active_slice_buffers_->back().storage);
            buf.size = len;
            buf.data = absl::make_unique_for_overwrite<char[]>(len);
            state_ = State::kReadSlicedFieldPayload;
          } else {
            // Avoid eagerly allocating up to 2 GiB from an untrusted length
            // varint before payload bytes arrive; grow staging incrementally
            // as decompressed bytes stream in.
            using_large_slice_staging_ = true;
            large_slice_staging_.clear();
            state_ = State::kReadSlicedFieldPayload;
          }
          break;
        }

        case State::kReadSlicedFieldPayload: {
          const size_t available = static_cast<size_t>(end - ptr);
          const size_t needed = sliced_payload_len_ - sliced_payload_pos_;
          const size_t to_copy = std::min(available, needed);
          if (using_large_slice_staging_) {
            large_slice_staging_.append(reinterpret_cast<const char*>(ptr),
                                        to_copy);
          } else {
            auto& buf = std::get<tensorflow::profiler::UninitializedByteBuffer>(
                active_slice_buffers_->back().storage);
            std::memcpy(buf.data.get() + sliced_payload_pos_, ptr, to_copy);
          }
          ptr += to_copy;
          sliced_payload_pos_ += to_copy;
          if (sliced_payload_pos_ == sliced_payload_len_) {
            if (using_large_slice_staging_) {
              OwnedWireSliceBuffer slice_buf;
              slice_buf.storage.emplace<std::string>(
                  std::move(large_slice_staging_));
              active_slice_buffers_->push_back(std::move(slice_buf));
              large_slice_staging_.clear();
              using_large_slice_staging_ = false;
            }
            state_ = State::kReadTag;
          }
          break;
        }

        case State::kReadNonField1Varint: {
          uint64_t unused_val = 0;
          const VarintStatus status = ConsumeVarintByte(*ptr++, unused_val);
          if (status == VarintStatus::kOverflow) {
            return false;
          }
          if (status == VarintStatus::kComplete) {
            FlushVarintToNonComplete();
            state_ = State::kReadTag;
          }
          break;
        }

        case State::kReadNonField1Fixed: {
          const size_t available = static_cast<size_t>(end - ptr);
          const size_t to_copy = std::min(available, fixed_bytes_remaining_);
          non_complete_wire_.append(reinterpret_cast<const char*>(ptr),
                                    to_copy);
          ptr += to_copy;
          fixed_bytes_remaining_ -= to_copy;
          if (fixed_bytes_remaining_ == 0) {
            state_ = State::kReadTag;
          }
          break;
        }

        case State::kReadNonField1Length: {
          uint64_t val = 0;
          const VarintStatus status = ConsumeVarintByte(*ptr++, val);
          if (status == VarintStatus::kOverflow) {
            return false;
          }
          if (status == VarintStatus::kIncomplete) {
            break;
          }
          if (val > static_cast<uint64_t>(RemainingBudget(ptr, end))) {
            return false;
          }
          FlushVarintToNonComplete();
          non_field1_payload_len_ = static_cast<size_t>(val);
          non_field1_payload_pos_ = 0;
          state_ = (non_field1_payload_len_ == 0)
                       ? State::kReadTag
                       : State::kReadNonField1Payload;
          break;
        }

        default: {  // State::kReadNonField1Payload
          const size_t available = static_cast<size_t>(end - ptr);
          const size_t needed =
              non_field1_payload_len_ - non_field1_payload_pos_;
          const size_t to_copy = std::min(available, needed);
          non_complete_wire_.append(reinterpret_cast<const char*>(ptr),
                                    to_copy);
          ptr += to_copy;
          non_field1_payload_pos_ += to_copy;
          if (non_field1_payload_pos_ == non_field1_payload_len_) {
            state_ = State::kReadTag;
          }
          break;
        }
      }
    }
    return true;
  }

  bool Finish() const { return state_ == State::kReadTag && varint_len_ == 0; }

 private:
  enum class State : uint8_t {
    kReadTag,
    kReadSlicedFieldLength,
    kReadSlicedFieldPayload,
    kReadNonField1Varint,
    kReadNonField1Fixed,
    kReadNonField1Length,
    kReadNonField1Payload,
  };

  enum class VarintStatus : uint8_t {
    kIncomplete,
    kComplete,
    kOverflow,
  };

  static constexpr size_t kMaxEagerSliceAllocBytes = size_t{1} << 20;

  size_t RemainingBudget(const uint8_t* ptr, const uint8_t* end) const {
    return (max_total_decompressed_bytes_ - total_received_bytes_) +
           static_cast<size_t>(end - ptr);
  }

  VarintStatus ConsumeVarintByte(uint8_t byte, uint64_t& value_out) {
    if (varint_len_ == 9 && byte > 1) {
      return VarintStatus::kOverflow;
    }
    varint_buf_[varint_len_++] = byte;
    if ((byte & 0x80) != 0) {
      return VarintStatus::kIncomplete;
    }
    uint64_t val = 0;
    int shift = 0;
    for (int i = 0; i < varint_len_; ++i) {
      val |= static_cast<uint64_t>(varint_buf_[i] & 0x7F) << shift;
      shift += 7;
    }
    value_out = val;
    return VarintStatus::kComplete;
  }

  void FlushVarintToNonComplete() {
    non_complete_wire_.append(reinterpret_cast<const char*>(varint_buf_.data()),
                              varint_len_);
    varint_len_ = 0;
  }

  std::string& non_complete_wire_;
  std::vector<OwnedWireSliceBuffer>& field1_buffers_;
  std::vector<OwnedWireSliceBuffer>& field3_buffers_;
  std::vector<OwnedWireSliceBuffer>* active_slice_buffers_ = nullptr;

  State state_ = State::kReadTag;
  bool using_large_slice_staging_ = false;
  size_t max_total_decompressed_bytes_ = kMaxTotalDecompressedBytes;
  size_t max_slice_count_ = kMaxWireSlices;
  size_t total_received_bytes_ = 0;
  std::string large_slice_staging_;

  std::array<uint8_t, 10> varint_buf_{};
  int varint_len_ = 0;

  size_t fixed_bytes_remaining_ = 0;

  size_t sliced_payload_len_ = 0;
  size_t sliced_payload_pos_ = 0;

  size_t non_field1_payload_len_ = 0;
  size_t non_field1_payload_pos_ = 0;
};

bool StreamSplitCompressedTraceDataResponse(
    absl::string_view compressed_data, size_t max_decompressed_bytes,
    size_t chunk_size, size_t max_slice_count, std::string& non_complete_wire,
    std::vector<OwnedWireSliceBuffer>& complete_buffers,
    std::vector<OwnedWireSliceBuffer>& async_buffers) {
  tensorflow::profiler::ZstdDecompressorContext dctx(
      chunk_size > 0
          ? chunk_size
          : tensorflow::profiler::ZstdDecompressorContext::kDefaultBufferSize);
  IncrementalWireSplitter splitter(non_complete_wire, complete_buffers,
                                   async_buffers, max_decompressed_bytes,
                                   max_slice_count);
  const absl::Status status = dctx.DecompressStream(
      compressed_data, [&splitter](absl::string_view chunk) -> absl::Status {
        if (!splitter.OnChunk(chunk)) {
          return absl::InvalidArgumentError("Malformed protobuf wire stream.");
        }
        return absl::OkStatus();
      });
  return status.ok() && splitter.Finish();
}

struct ProtoAsyncTrackData {
  ThreadId tid = 0;
  std::vector<TrackEvent> events;
};

using ProtoAsyncEventsByPidName =
    absl::btree_map<ProcessId,
                    absl::btree_map<std::string, ProtoAsyncTrackData>>;

struct OpenProtoAsyncEvent {
  TrackEvent ev;
  uint64_t ts_ps = 0;
  ProcessId pid = 0;
  ThreadId tid = 0;
  absl::string_view name;
};

struct AsyncEventFields {
  uint64_t ts_ps = 0;
  uint64_t dur_ps = 0;
  uint32_t name_ref = 0;
  int64_t group_id = -1;
  uint64_t flow_id = 0;
  uint32_t flow_category_ref = 0;
  uint32_t uid = 0;
  std::optional<uint32_t> hlo_op_ref;
  std::optional<uint32_t> hlo_module_ref;
};

AsyncEventFields BuildProtoAsyncEventFields(
    uint64_t ts_ps, uint64_t dur_ps, uint32_t name_ref, int64_t group_id,
    const xprof::TraceEventMetadata* absl_nullable ev_meta) {
  AsyncEventFields fields{
      .ts_ps = ts_ps,
      .dur_ps = dur_ps,
      .name_ref = name_ref,
      .group_id = group_id,
  };
  if (ev_meta != nullptr) {
    fields.flow_id = ev_meta->flow_id();
    fields.flow_category_ref = ev_meta->flow_category();
    if (fields.group_id < 0 && ev_meta->group_id() != 0) {
      fields.group_id = static_cast<int64_t>(ev_meta->group_id());
    }
    fields.uid = ev_meta->serial();
    if (ev_meta->has_hlo_op_ref()) {
      fields.hlo_op_ref = ev_meta->hlo_op_ref();
    }
    if (ev_meta->has_hlo_module_ref()) {
      fields.hlo_module_ref = ev_meta->hlo_module_ref();
    }
  }
  return fields;
}

AsyncEventFields BuildWireAsyncEventFields(
    uint64_t ts_ps, uint64_t dur_ps, uint32_t name_ref, int64_t group_id,
    const WireEventMetadata* absl_nullable wire_meta) {
  AsyncEventFields fields{
      .ts_ps = ts_ps,
      .dur_ps = dur_ps,
      .name_ref = name_ref,
      .group_id = group_id,
  };
  if (wire_meta != nullptr) {
    fields.flow_id = wire_meta->flow_id;
    fields.flow_category_ref = wire_meta->flow_category;
    if (fields.group_id < 0 && wire_meta->group_id >= 0) {
      fields.group_id = wire_meta->group_id;
    }
    fields.uid = wire_meta->serial;
    if (wire_meta->has_hlo_op_ref) {
      fields.hlo_op_ref = wire_meta->hlo_op_ref;
    }
    if (wire_meta->has_hlo_module_ref) {
      fields.hlo_module_ref = wire_meta->hlo_module_ref;
    }
  }
  return fields;
}

// Keys point into `trace_info_.name_interner.pool()`, which is immutable for
// the duration of `ExtractProtoAsyncEvents`.
using OpenAsyncEventMap =
    absl::flat_hash_map<std::tuple<ProcessId, absl::string_view, uint64_t>,
                        OpenProtoAsyncEvent>;

// Pairs an arriving zero-duration async event `ev` at `ts_ps` with its matching
// open `begin` event, normalizing out-of-order timestamps and filling missing
// metadata fields.
void MergePairedAsyncEvent(OpenProtoAsyncEvent& begin, const TrackEvent& ev,
                           uint64_t ts_ps) {
  if (ts_ps > begin.ts_ps) {
    begin.ev.dur_ps = ts_ps - begin.ts_ps;
  } else if (ts_ps < begin.ts_ps) {
    begin.ev.dur_ps = begin.ts_ps - ts_ps;
    begin.ev.ts_ps = ts_ps;
    begin.ts_ps = ts_ps;
  }
  if (begin.ev.flow_category < 0 && ev.flow_category >= 0) {
    begin.ev.flow_category = ev.flow_category;
  }
  if (begin.ev.uid == 0 && ev.uid != 0) {
    begin.ev.uid = ev.uid;
  }
  if (begin.ev.group_id < 0 && ev.group_id >= 0) {
    begin.ev.group_id = ev.group_id;
  }
  if (begin.ev.hlo_op_ref == 0 && ev.hlo_op_ref != 0) {
    begin.ev.hlo_op_ref = ev.hlo_op_ref;
  }
  if (begin.ev.hlo_module_ref == 0 && ev.hlo_module_ref != 0) {
    begin.ev.hlo_module_ref = ev.hlo_module_ref;
  }
}

// Deterministically appends remaining unpaired async events from
// `open_async_events` into `unclosed_async_events`.
void DrainRemainingOpenAsyncEvents(
    const OpenAsyncEventMap& open_async_events,
    std::vector<OpenProtoAsyncEvent>& unclosed_async_events) {
  if (open_async_events.empty()) return;
  std::vector<OpenProtoAsyncEvent> remaining;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  remaining.reserve(open_async_events.size());
  for (const auto& [_, open_ev] : open_async_events) {
    remaining.push_back(open_ev);
  }
  absl::c_sort(remaining, [](const OpenProtoAsyncEvent& a,
                             const OpenProtoAsyncEvent& b) {
    return std::tie(a.pid, a.tid, a.ev.ts_ps, a.ev.flow_id, a.ev.name_index) <
           std::tie(b.pid, b.tid, b.ev.ts_ps, b.ev.flow_id, b.ev.name_index);
  });
  for (const OpenProtoAsyncEvent& open_ev : remaining) {
    unclosed_async_events.push_back(open_ev);
  }
}

// Accumulates async series events across protobuf and zero-copy wire inputs,
// pairing zero-duration begin/end slices and tracking unclosed events.
class ProtoAsyncEventAccumulator {
 public:
  ProtoAsyncEventAccumulator(
      bool async_events_already_paired, uint32_t interned_strings_count,
      absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
      TraceInformation<ProtoEventRef>& trace_info,
      ProtoAsyncEventsByPidName& async_events_by_pid_name,
      std::vector<OpenProtoAsyncEvent>& unclosed_async_events)
      : async_events_already_paired_(async_events_already_paired),
        interned_strings_count_(interned_strings_count),
        get_interned_string_(get_interned_string),
        trace_info_(trace_info),
        async_events_by_pid_name_(async_events_by_pid_name),
        unclosed_async_events_(unclosed_async_events) {}

  void ProcessProtoSeries(const xprof::TraceEventSeries& series) {
    const xprof::TraceEventSeriesMetadata& metadata = series.metadata();
    const ProcessId pid = metadata.process_id();
    const ThreadId tid = metadata.thread_id();
    trace_info_.async_processes_by_events.insert(pid);

    const bool has_per_event_name_refs = series.name_refs_size() > 0;
    const absl::string_view series_name =
        get_interned_string_(metadata.name_ref());
    ProtoAsyncTrackData* cached_series_track = nullptr;
    uint64_t current_ts_ps = 0;
    const int deltas_count = series.deltas_size();
    SeriesEventMetadataCursor meta_cursor(series);

    for (int i = 0; i < deltas_count; ++i) {
      current_ts_ps = ApplySignedDeltaPs(
          current_ts_ps, static_cast<int64_t>(series.deltas(i)));
      const uint64_t dur_ps =
          i < series.durations_size() ? series.durations(i) : 0;
      const int64_t rle_group_id = meta_cursor.RleGroupIdAt(i);
      const int64_t group_id = rle_group_id >= 0 ? rle_group_id : -1;
      const uint32_t name_ref =
          (has_per_event_name_refs && i < series.name_refs_size())
              ? series.name_refs(i)
              : metadata.name_ref();
      EmitEvent(
          pid, tid, has_per_event_name_refs, series_name, cached_series_track,
          BuildProtoAsyncEventFields(current_ts_ps, dur_ps, name_ref, group_id,
                                     meta_cursor.MetadataAt(i)));
    }

    if (!open_async_events_.empty()) {
      if (has_per_event_name_refs) {
        for (int i = 0; i < series.name_refs_size(); ++i) {
          FlushOpenFlowZero(pid, get_interned_string_(series.name_refs(i)));
        }
      }
      FlushOpenFlowZero(pid, series_name);
    }
  }

  bool ProcessWireSeriesSlice(absl::string_view slice,
                              google::protobuf::Arena& fallback_series_arena) {
    WireSeriesView view;
    if (!TryParseWireSeriesView(slice, view)) {
      return false;
    }
    if (!view.can_stream_directly) {
      xprof::TraceEventSeries* parsed =
          google::protobuf::Arena::Create<xprof::TraceEventSeries>(
              &fallback_series_arena);
      // TryParseWireSeriesView already validated ParseFromString(slice).
      (void)parsed->ParseFromString(slice);
      ProcessProtoSeries(*parsed);
      fallback_series_arena.Reset();
      return true;
    }

    const ProcessId pid = view.process_id;
    const ThreadId tid = view.thread_id;
    trace_info_.async_processes_by_events.insert(pid);
    const bool has_per_event_name_refs = !view.name_refs_bytes.empty();
    const absl::string_view series_name =
        get_interned_string_(view.series_name_ref);
    ProtoAsyncTrackData* cached_series_track = nullptr;

    WireSeriesCursor cursor(view);
    uint64_t current_ts_ps = 0;
    for (size_t i = 0; i < view.deltas_count; ++i) {
      uint64_t delta_ps = 0;
      uint64_t dur_ps = 0;
      uint32_t name_ref = 0;
      int64_t group_id = -1;
      WireEventMetadata wire_meta;
      bool has_meta = false;
      if (!cursor.ReadNext(delta_ps, dur_ps, name_ref, group_id, &wire_meta,
                           &has_meta)) {
        return false;
      }
      current_ts_ps =
          ApplySignedDeltaPs(current_ts_ps, static_cast<int64_t>(delta_ps));
      EmitEvent(
          pid, tid, has_per_event_name_refs, series_name, cached_series_track,
          BuildWireAsyncEventFields(current_ts_ps, dur_ps, name_ref, group_id,
                                    has_meta ? &wire_meta : nullptr));
    }

    if (!open_async_events_.empty()) {
      if (has_per_event_name_refs) {
        WireByteCursor nr_cur(view.name_refs_bytes);
        uint32_t nr = 0;
        while (nr_cur.ReadVarint32(nr)) {
          FlushOpenFlowZero(pid, get_interned_string_(nr));
        }
      }
      FlushOpenFlowZero(pid, series_name);
    }
    return true;
  }

  void Finish(uint64_t& max_async_end_ps_out) {
    DrainRemainingOpenAsyncEvents(open_async_events_, unclosed_async_events_);
    max_async_end_ps_out = max_async_end_ps_;
  }

 private:
  void FlushOpenFlowZero(ProcessId pid, absl::string_view name) {
    if (const auto it = open_async_events_.find({pid, name, 0});
        it != open_async_events_.end()) {
      unclosed_async_events_.push_back(it->second);
      open_async_events_.erase(it);
    }
  }

  void AppendToTrack(ProcessId pid, absl::string_view track_name, ThreadId tid,
                     const TrackEvent& ev, bool has_per_event_name_refs,
                     ProtoAsyncTrackData*& cached_series_track) {
    ProtoAsyncTrackData* dst = nullptr;
    if (!has_per_event_name_refs) {
      if (cached_series_track == nullptr) {
        cached_series_track =
            &async_events_by_pid_name_[pid][std::string(track_name)];
      }
      dst = cached_series_track;
    } else {
      dst = &async_events_by_pid_name_[pid][std::string(track_name)];
    }
    if (dst->events.empty()) {
      dst->tid = tid;
    }
    dst->events.push_back(ev);
  }

  void EmitEvent(ProcessId pid, ThreadId tid, bool has_per_event_name_refs,
                 absl::string_view series_name,
                 ProtoAsyncTrackData*& cached_series_track,
                 const AsyncEventFields& fields) {
    int8_t flow_category = -1;
    if (fields.flow_category_ref != 0) {
      flow_category = static_cast<int8_t>(GetContextTypeFromString(
          get_interned_string_(fields.flow_category_ref)));
    } else if (fields.flow_id != 0) {
      flow_category = static_cast<int8_t>(tsl::profiler::ContextType::kGeneric);
    }
    const uint32_t hlo_op_ref = (fields.hlo_op_ref.has_value() &&
                                 *fields.hlo_op_ref < interned_strings_count_)
                                    ? *fields.hlo_op_ref
                                    : 0;
    const uint32_t hlo_module_ref =
        (fields.hlo_module_ref.has_value() &&
         *fields.hlo_module_ref < interned_strings_count_)
            ? *fields.hlo_module_ref
            : 0;
    const absl::string_view ev_name =
        has_per_event_name_refs ? get_interned_string_(fields.name_ref)
                                : series_name;
    const TrackEvent ev{
        .ts_ps = fields.ts_ps,
        .dur_ps = fields.dur_ps,
        .flow_id = fields.flow_id,
        .group_id = fields.group_id,
        .name_index =
            fields.name_ref < interned_strings_count_ ? fields.name_ref : 0,
        .uid = fields.uid,
        .hlo_op_ref = hlo_op_ref,
        .hlo_module_ref = hlo_module_ref,
        .flow_category = flow_category,
    };

    if (async_events_already_paired_ || fields.dur_ps > 0) {
      max_async_end_ps_ = std::max(
          max_async_end_ps_, SaturatingAddPs(fields.ts_ps, fields.dur_ps));
      AppendToTrack(pid, ev_name, tid, ev, has_per_event_name_refs,
                    cached_series_track);
      return;
    }

    max_async_end_ps_ = std::max(max_async_end_ps_, fields.ts_ps);
    const std::tuple<ProcessId, absl::string_view, uint64_t> key(
        pid, ev_name, fields.flow_id);
    const auto [it, inserted] = open_async_events_.try_emplace(
        key, OpenProtoAsyncEvent{.ev = ev,
                                 .ts_ps = fields.ts_ps,
                                 .pid = pid,
                                 .tid = tid,
                                 .name = ev_name});
    if (!inserted) {
      OpenProtoAsyncEvent& begin = it->second;
      MergePairedAsyncEvent(begin, ev, fields.ts_ps);
      AppendToTrack(begin.pid, begin.name, begin.tid, begin.ev,
                    has_per_event_name_refs, cached_series_track);
      open_async_events_.erase(it);
    }
  }

  bool async_events_already_paired_ = false;
  uint32_t interned_strings_count_ = 0;
  absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string_;
  TraceInformation<ProtoEventRef>& trace_info_;
  ProtoAsyncEventsByPidName& async_events_by_pid_name_;
  std::vector<OpenProtoAsyncEvent>& unclosed_async_events_;
  OpenAsyncEventMap open_async_events_;
  uint64_t max_async_end_ps_ = 0;
};

// Unpacks async event series from `response` and optional zero-copy
// `async_event_slices`, pairing begin/end slices when needed and populating
// `unclosed_async_events` and `max_async_end_ps_out`. Returns false if any
// wire slice in `async_event_slices` is malformed.
bool ExtractProtoAsyncEvents(
    const xprof::TraceDataResponse& response,
    absl::Span<const absl::string_view> async_event_slices,
    absl::FunctionRef<void(size_t)> release_async_slice_buffer,
    bool async_events_already_paired, uint32_t interned_strings_count,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TraceInformation<ProtoEventRef>& trace_info,
    ProtoAsyncEventsByPidName& async_events_by_pid_name,
    std::vector<OpenProtoAsyncEvent>& unclosed_async_events,
    uint64_t& max_async_end_ps_out) {
  ProtoAsyncEventAccumulator accumulator(
      async_events_already_paired, interned_strings_count, get_interned_string,
      trace_info, async_events_by_pid_name, unclosed_async_events);

  for (const xprof::TraceEventSeries& series : response.async_events()) {
    accumulator.ProcessProtoSeries(series);
  }

  google::protobuf::Arena fallback_series_arena;
  for (size_t s = 0; s < async_event_slices.size(); ++s) {
    if (!accumulator.ProcessWireSeriesSlice(async_event_slices[s],
                                            fallback_series_arena)) {
      return false;
    }
    release_async_slice_buffer(s);
  }

  accumulator.Finish(max_async_end_ps_out);
  return true;
}

using ProtoCountersByPidName =
    absl::btree_map<ProcessId,
                    absl::btree_map<std::string, std::vector<size_t>>>;

void IndexCountersByPidName(absl::Span<const CounterEvent> counter_storage,
                            ProtoCountersByPidName& counters_by_pid_name) {
  for (size_t i = 0; i < counter_storage.size(); ++i) {
    const CounterEvent& ev = counter_storage[i];
    counters_by_pid_name[ev.pid][ev.name].push_back(i);
  }
  for (auto& [pid, counters_by_name] : counters_by_pid_name) {
    for (auto& [name, indices] : counters_by_name) {
      SortCounterIndices(indices, counter_storage);
    }
  }
}

// Unpacks counter series from `response`, updates `known_counters`, and appends
// decoded CounterEvents to `counter_events`, returning `max_counter_end_ps`.
uint64_t ExtractProtoCounterEvents(
    const xprof::TraceDataResponse& response,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    absl::btree_map<ProcessId, absl::btree_set<std::string>>& known_counters,
    std::vector<CounterEvent>& counter_events) {
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  counter_events.reserve(counter_events.size() +
                         response.counter_events_size());
  uint64_t max_counter_end_ps = 0;
  for (const xprof::TraceEventSeries& series : response.counter_events()) {
    CounterEvent ev = DecodeCounterEventSeries(series, get_interned_string,
                                               &max_counter_end_ps);
    known_counters[ev.pid].insert(ev.name);
    counter_events.push_back(std::move(ev));
  }
  return max_counter_end_ps;
}

using CompleteSeriesByPidTid =
    absl::btree_map<ProcessId,
                    absl::btree_map<ThreadId, TrackCompleteSeriesSource>>;

using StagedCompleteByPidTid =
    absl::btree_map<ProcessId, absl::btree_map<ThreadId, StagedPackedTrack*>>;

using StagedAsyncByPidName = absl::btree_map<
    ProcessId, absl::btree_map<std::string, std::vector<StagedPackedTrack*>>>;

void UpdateMinObservedStartPsFromCounters(
    absl::Span<const CounterEvent> counter_events,
    uint64_t& min_observed_start_ps) {
  for (const CounterEvent& ev : counter_events) {
    for (const Microseconds ts : ev.timestamps) {
      const uint64_t ts_ps = internal::DoublePsToUint64(ts * 1e6);
      min_observed_start_ps = std::min(min_observed_start_ps, ts_ps);
    }
  }
}

// Computes the minimum observed event start timestamp in picoseconds across
// complete, async, and counter tracks.
uint64_t ComputeProtoMinObservedStartPs(
    bool has_full_timespan_start_ps, uint64_t full_timespan_start_ps,
    bool use_wire_complete_series,
    absl::Span<const WireSeriesView> wire_complete_series,
    const CompleteSeriesByPidTid& complete_series_by_pid_tid,
    const ProtoAsyncEventsByPidName& async_events_by_pid_name,
    absl::Span<const OpenProtoAsyncEvent> unclosed_async_events,
    absl::Span<const CounterEvent> counter_events) {
  uint64_t min_observed_start_ps = std::numeric_limits<uint64_t>::max();
  if (has_full_timespan_start_ps) {
    min_observed_start_ps = full_timespan_start_ps;
  }
  if (use_wire_complete_series) {
    for (const WireSeriesView& view : wire_complete_series) {
      if (view.deltas_count > 0) {
        min_observed_start_ps = std::min(min_observed_start_ps, view.min_ts_ps);
      }
    }
  } else {
    for (const auto& [pid, threads] : complete_series_by_pid_tid) {
      for (const auto& [tid, src] : threads) {
        for (const xprof::TraceEventSeries* series : src.proto_series) {
          uint64_t current_ts_ps = 0;
          const int deltas_count = series->deltas_size();
          for (int i = 0; i < deltas_count; ++i) {
            current_ts_ps = ApplySignedDeltaPs(
                current_ts_ps, static_cast<int64_t>(series->deltas(i)));
            min_observed_start_ps =
                std::min(min_observed_start_ps, current_ts_ps);
          }
        }
      }
    }
  }
  for (const auto& [pid, tracks] : async_events_by_pid_name) {
    for (const auto& [name, track] : tracks) {
      for (const TrackEvent& ev : track.events) {
        min_observed_start_ps = std::min(min_observed_start_ps, ev.ts_ps);
      }
    }
  }
  for (const OpenProtoAsyncEvent& unclosed : unclosed_async_events) {
    min_observed_start_ps = std::min(min_observed_start_ps, unclosed.ts_ps);
  }
  UpdateMinObservedStartPsFromCounters(counter_events, min_observed_start_ps);
  return min_observed_start_ps == std::numeric_limits<uint64_t>::max()
             ? 0
             : min_observed_start_ps;
}

struct InternedStringLookup {
  const TraceInformation<ProtoEventRef>* trace_info = nullptr;

  absl::string_view operator()(uint32_t ref) const {
    absl::Span<const std::string> pool = trace_info->name_interner.pool();
    return ref < pool.size() ? absl::string_view(pool[ref]) : "";
  }
};

struct PackedTimelineBuildState {
  uint32_t interned_strings_count = 0;
  uint32_t default_module_index = 0;
  bool is_initial_incremental_load = false;
  const ExpandedStateMap& expanded_states;
  const ObservedTrackLevels& observed_track_levels;
  const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads;
  const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
      known_counters;
  const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
      known_async_tracks;
  TraceInformation<ProtoEventRef>& trace_info;
  InternedStringLookup get_interned_string;
  std::vector<uint32_t> name_ref_to_op_index;
  std::vector<uint32_t> name_ref_to_module_index;
  FlameChartTimelineData data;
  TimeBounds bounds;
  absl::btree_map<int, int> flow_category_counts;
  absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo>
      thread_levels;
  AsyncTrackLevels async_track_levels;
  int current_level = 0;
};

PackedTimelineBuildState CreatePackedTimelineBuildState(
    uint32_t interned_strings_count, uint64_t time_origin_ps,
    size_t total_packed_events, bool is_initial_incremental_load,
    const ExpandedStateMap& expanded_states,
    const ObservedTrackLevels& observed_track_levels,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks,
    TraceInformation<ProtoEventRef>& trace_info) {
  const uint32_t default_module_index =
      trace_info.module_interner.Intern(kHloModuleDefault);
  PackedTimelineBuildState build{
      .interned_strings_count = interned_strings_count,
      .default_module_index = default_module_index,
      .is_initial_incremental_load = is_initial_incremental_load,
      .expanded_states = expanded_states,
      .observed_track_levels = observed_track_levels,
      .known_threads = known_threads,
      .known_counters = known_counters,
      .known_async_tracks = known_async_tracks,
      .trace_info = trace_info,
      .get_interned_string = InternedStringLookup{&trace_info},
      .name_ref_to_op_index = std::vector<uint32_t>(
          interned_strings_count, std::numeric_limits<uint32_t>::max()),
      .name_ref_to_module_index = std::vector<uint32_t>(
          interned_strings_count, std::numeric_limits<uint32_t>::max()),
  };
  build.data.time_origin_ps = time_origin_ps;
  build.data.ReservePacked(total_packed_events);
  return build;
}

struct ProcessPackingContext {
  PackedTimelineBuildState& build;
  ProcessId pid = 0;
  int process_index = 0;
  absl::string_view process_group_name;
  absl::Span<const ModuleInterval> module_intervals;
  absl::Span<const ModuleInterval> op_intervals;
};

// Collects all thread IDs for `pid` from `extra_tids`,
// `trace_info.thread_names`, and `known_threads`, sorted in
// `CompareThreadsForSort` display order.
std::vector<ThreadId> CollectSortedProcessTids(
    ProcessId pid, const TraceInformation<ProtoEventRef>& trace_info,
    const absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    absl::flat_hash_set<ThreadId> tids) {
  for (auto it = trace_info.thread_names.lower_bound({pid, 0});
       it != trace_info.thread_names.end() && it->first.first == pid; ++it) {
    if (it->first.second < kSyntheticOpenSpanTidBit) {
      tids.insert(it->first.second);
    }
  }
  for (auto it = known_threads.lower_bound({pid, 0});
       it != known_threads.end() && it->first == pid; ++it) {
    if (it->second < kSyntheticOpenSpanTidBit) {
      tids.insert(it->second);
    }
  }
  std::vector<ThreadId> sorted_tids(tids.begin(), tids.end());
  absl::c_stable_sort(sorted_tids, [&](ThreadId a, ThreadId b) {
    return CompareThreadsForSort(pid, trace_info, a, b);
  });
  return sorted_tids;
}

// Emits a single thread group (creating the group entry, calling
// `populate_track` to pack/splice its events, restoring expanded state against
// `ctx.build.expanded_states` and `ctx.build.observed_track_levels`, and
// recording its `[start_level, end_level)` range in `ctx.build.thread_levels`
// for sync tracks or `ctx.build.async_track_levels` for async tracks).
void EmitThreadTrackShell(
    ProcessPackingContext& ctx, ThreadId tid,
    const std::string& thread_group_name, const std::string& parent_group_name,
    int parent_group_index, int nesting_level, TrackKind track_kind,
    absl::FunctionRef<void(int start_level, int& max_level)> populate_track) {
  const bool is_async = (track_kind == TrackKind::kAsync);
  PackedTimelineBuildState& build = ctx.build;
  const int child_index = static_cast<int>(build.data.groups.size());
  build.data.groups.push_back({.type = Group::Type::kFlame,
                               .name = thread_group_name,
                               .start_level = build.current_level,
                               .nesting_level = nesting_level,
                               .expanded = false,
                               .parent_index = parent_group_index,
                               .is_async = is_async,
                               .pid = ctx.pid,
                               .tid = tid});
  build.data.groups[parent_group_index].child_indices.push_back(child_index);

  const int start_level = build.current_level;
  int max_level = start_level;
  const size_t events_before = build.data.total_events();

  populate_track(start_level, max_level);

  const bool track_has_events = build.data.total_events() > events_before;
  const int current_levels =
      !track_has_events ? 1 : (max_level - start_level + 1);
  build.data.groups[child_index].level_count = current_levels;
  build.data.groups[child_index].is_empty = !track_has_events;

  build.current_level = start_level + current_levels;
  if (is_async) {
    auto [it_lvl, inserted] = build.async_track_levels[ctx.pid].try_emplace(
        thread_group_name, ThreadLevelInfo{start_level, build.current_level});
    if (!inserted) {
      it_lvl->second.start_level =
          std::min(it_lvl->second.start_level, start_level);
      it_lvl->second.end_level =
          std::max(it_lvl->second.end_level, build.current_level);
    }
  } else {
    auto [it_lvl, inserted] = build.thread_levels.try_emplace(
        {ctx.pid, tid}, ThreadLevelInfo{start_level, build.current_level});
    if (!inserted) {
      it_lvl->second.start_level =
          std::min(it_lvl->second.start_level, start_level);
      it_lvl->second.end_level =
          std::max(it_lvl->second.end_level, build.current_level);
    }
  }

  const bool is_tec_subtrack =
      !is_async && nesting_level == kSubTrackNestingLevel;
  build.data.groups[child_index].expanded = ResolveThreadTrackExpandedState(
      build.trace_info, build.expanded_states, build.observed_track_levels,
      ctx.pid, tid, thread_group_name, ctx.process_group_name,
      parent_group_name, nesting_level, current_levels, is_async,
      is_tec_subtrack);
}

TrackCommitContext MakeTrackCommitContext(
    ProcessPackingContext& ctx, absl::string_view track_name, int start_level,
    int& max_level,
    absl::btree_map<int, int>* absl_nullable flow_category_counts,
    RowPagePool* absl_nullable page_pool) {
  PackedTimelineBuildState& build = ctx.build;
  const absl::Span<const ModuleInterval> track_op_intervals =
      (track_name == kSourceCode) ? ctx.op_intervals
                                  : absl::Span<const ModuleInterval>{};
  return TrackCommitContext{
      .thread_name = track_name,
      .module_intervals = ctx.module_intervals,
      .op_intervals = track_op_intervals,
      .default_module_index = build.default_module_index,
      .start_level = start_level,
      .max_level = &max_level,
      .data = &build.data,
      .bounds = &build.bounds,
      .trace_info = &build.trace_info,
      .name_ref_to_op_index = &build.name_ref_to_op_index,
      .name_ref_to_module_index = &build.name_ref_to_module_index,
      .flow_category_counts = flow_category_counts,
      .group = &build.data.groups.back(),
      .page_pool = page_pool,
  };
}

// Emits sorted sync thread tracks for `ctx.pid`, applying MPMD empty-track
// filtering and grouping 2+ TEC tracks under `"TEC Tracks"`.
void EmitProcessSyncTracks(
    ProcessPackingContext& ctx, absl::Span<const ThreadId> sorted_tids,
    absl::FunctionRef<bool(ThreadId)> has_events_fn,
    absl::FunctionRef<void(ThreadId, const std::string&, int, int&)>
        populate_track_fn) {
  PackedTimelineBuildState& build = ctx.build;
  const bool is_unranked_mpmd_process =
      IsUnrankedMpmdProcess(ctx.pid, build.trace_info);

  const auto emit_sync_track = [&](ThreadId tid,
                                   const std::string& thread_group_name,
                                   const std::string& parent_group_name,
                                   int parent_group_index, int nesting_level) {
    EmitThreadTrackShell(
        ctx, tid, thread_group_name, parent_group_name, parent_group_index,
        nesting_level, TrackKind::kSync, [&](int start_level, int& max_level) {
          populate_track_fn(tid, thread_group_name, start_level, max_level);
        });
  };

  const std::string process_group_name_str(ctx.process_group_name);
  std::vector<ThreadId> tec_tids;
  std::vector<std::string> tec_names;
  for (const ThreadId tid : sorted_tids) {
    const bool has_events = has_events_fn(tid);
    const auto it_name = build.trace_info.thread_names.find({ctx.pid, tid});
    const absl::string_view thread_name =
        (it_name != build.trace_info.thread_names.end())
            ? absl::string_view(it_name->second)
            : "";
    std::string thread_group_name = ResolveThreadName(thread_name, tid);

    if (build.trace_info.is_mpmd && !has_events &&
        ShouldSkipEmptyMpmdSyncTrack(ctx.pid, tid, thread_name,
                                     thread_group_name, ctx.process_group_name,
                                     is_unranked_mpmd_process, build.trace_info,
                                     build.observed_track_levels)) {
      continue;
    }

    if (IsTecTrack(thread_name)) {
      tec_tids.push_back(tid);
      tec_names.push_back(std::move(thread_group_name));
      continue;
    }

    emit_sync_track(tid, thread_group_name, process_group_name_str,
                    ctx.process_index, kThreadNestingLevel);
  }

  EmitTecTracksGroup(
      build.trace_info, build.expanded_states, build.observed_track_levels,
      build.is_initial_incremental_load, ctx.pid, process_group_name_str,
      ctx.process_index, tec_tids, build.current_level, build.data,
      [&](size_t i, const std::string& parent_group_name,
          int parent_group_index, int nesting_level) {
        emit_sync_track(tec_tids[i], tec_names[i], parent_group_name,
                        parent_group_index, nesting_level);
      });
}

// Packs all complete thread tracks for `ctx.pid` in `CompareThreadsForSort`
// display order.
void PackProcessCompleteTracks(
    ProcessPackingContext& ctx,
    const absl::btree_map<ThreadId, TrackCompleteSeriesSource>* absl_nullable
        pid_complete,
    RowPagePool& row_page_pool,
    absl::FunctionRef<void(size_t)> release_slice_once) {
  PackedTimelineBuildState& build = ctx.build;
  absl::flat_hash_set<ThreadId> tids;
  if (pid_complete != nullptr) {
    for (const auto& [tid, _] : *pid_complete) {
      tids.insert(tid);
    }
  }
  const std::vector<ThreadId> sorted_tids = CollectSortedProcessTids(
      ctx.pid, build.trace_info, build.known_threads, std::move(tids));

  EmitProcessSyncTracks(
      ctx, sorted_tids,
      [pid_complete](ThreadId tid) {
        return pid_complete != nullptr && pid_complete->contains(tid);
      },
      [&](ThreadId tid, const std::string& thread_group_name, int start_level,
          int& max_level) {
        if (pid_complete == nullptr) return;
        const auto it_series = pid_complete->find(tid);
        if (it_series == pid_complete->end()) return;
        const TrackCommitContext commit_ctx = MakeTrackCommitContext(
            ctx, thread_group_name, start_level, max_level,
            &build.flow_category_counts, &row_page_pool);
        const TrackCompleteSeriesSource& src = it_series->second;
        if (!src.proto_series.empty()) {
          UnpackAndPackProtoTrack(ctx.pid, tid, src.proto_series,
                                  build.interned_strings_count, commit_ctx,
                                  build.get_interned_string);
        } else {
          UnpackAndPackProtoSeriesWire(
              ctx.pid, tid, src.wire_series, build.interned_strings_count,
              commit_ctx, build.get_interned_string, /*max_end_ps_out=*/nullptr,
              [&](size_t s) { release_slice_once(src.wire_slice_indices[s]); });
        }
      });
}

// Stages paired async tracks into 12 B/ev RowBuffers and releases their
// transient 48 B/ev TrackEvent vectors.
void StagePairedAsyncTracksIntoRowBuffers(
    uint64_t min_observed_start_ps,
    ProtoAsyncEventsByPidName& async_events_by_pid_name,
    RowPagePool& row_page_pool,
    std::vector<std::unique_ptr<StagedPackedTrack>>& owned_staged_async,
    StagedAsyncByPidName& staged_async_by_pid_name) {
  for (auto it_pid = async_events_by_pid_name.begin();
       it_pid != async_events_by_pid_name.end();) {
    const ProcessId pid = it_pid->first;
    absl::btree_map<std::string, ProtoAsyncTrackData>& tracks_by_name =
        it_pid->second;
    for (auto it_trk = tracks_by_name.begin();
         it_trk != tracks_by_name.end();) {
      ProtoAsyncTrackData& track_data = it_trk->second;
      auto staged = std::make_unique<StagedPackedTrack>(pid, track_data.tid,
                                                        TrackKind::kAsync);
      staged->PackEvents(absl::MakeSpan(track_data.events),
                         EventOrder::kUnsorted, min_observed_start_ps,
                         &row_page_pool);
      staged->Seal(min_observed_start_ps, &row_page_pool);
      std::vector<TrackEvent>().swap(track_data.events);
      staged_async_by_pid_name[pid][it_trk->first].push_back(staged.get());
      owned_staged_async.push_back(std::move(staged));
      it_trk = tracks_by_name.erase(it_trk);
    }
    it_pid = async_events_by_pid_name.erase(it_pid);
  }
}

// Splices pre-packed staged async tracks (and packs any residual fallback
// tracks, including those sharing `(ctx.pid, async_name)` with staged tracks)
// for `ctx.pid` and erases `ctx.pid` from both async maps immediately after.
void SpliceProcessStagedAsyncTracks(
    ProcessPackingContext& ctx, StagedAsyncByPidName& staged_async_by_pid_name,
    ProtoAsyncEventsByPidName& async_events_by_pid_name,
    RowPagePool* absl_nullable page_pool = nullptr,
    bool snapshot_only = false) {
  PackedTimelineBuildState& build = ctx.build;
  absl::btree_set<std::string> all_async_names;
  const auto it_staged_pid = staged_async_by_pid_name.find(ctx.pid);
  if (it_staged_pid != staged_async_by_pid_name.end()) {
    for (const auto& [name, tracks] : it_staged_pid->second) {
      all_async_names.insert(name);
    }
  }
  const auto it_fallback_pid = async_events_by_pid_name.find(ctx.pid);
  if (it_fallback_pid != async_events_by_pid_name.end()) {
    for (const auto& [name, _] : it_fallback_pid->second) {
      all_async_names.insert(name);
    }
  }
  if (const auto it_known = build.known_async_tracks.find(ctx.pid);
      it_known != build.known_async_tracks.end()) {
    for (const std::string& name : it_known->second) {
      all_async_names.insert(name);
    }
  }

  for (const std::string& async_name : all_async_names) {
    const std::vector<StagedPackedTrack*>* staged_tracks = nullptr;
    if (it_staged_pid != staged_async_by_pid_name.end()) {
      if (const auto it_s = it_staged_pid->second.find(async_name);
          it_s != it_staged_pid->second.end()) {
        staged_tracks = &it_s->second;
      }
    }
    if (staged_tracks != nullptr) {
      for (StagedPackedTrack* staged : *staged_tracks) {
        EmitThreadTrackShell(
            ctx, staged->tid(), async_name, std::string(ctx.process_group_name),
            ctx.process_index, kThreadNestingLevel, TrackKind::kAsync,
            [&](int start_level, int& max_level) {
              const TrackCommitContext commit_ctx = MakeTrackCommitContext(
                  ctx, async_name, start_level, max_level,
                  &build.flow_category_counts, page_pool);
              if (snapshot_only) {
                staged->SnapshotIntoTimelineData(commit_ctx,
                                                 build.get_interned_string);
              } else {
                staged->SpliceIntoTimelineData(commit_ctx,
                                               build.get_interned_string);
                staged->Release(page_pool);
              }
            });
      }
    }

    std::vector<TrackEvent>* fallback_events_vec = nullptr;
    absl::Span<TrackEvent> fallback_events;
    ThreadId tid = 0;
    if (it_fallback_pid != async_events_by_pid_name.end()) {
      if (const auto it_ev = it_fallback_pid->second.find(async_name);
          it_ev != it_fallback_pid->second.end()) {
        fallback_events_vec = &it_ev->second.events;
        fallback_events = absl::MakeSpan(*fallback_events_vec);
        tid = it_ev->second.tid;
      }
    }
    if (staged_tracks != nullptr && fallback_events.empty()) {
      continue;
    }

    EmitThreadTrackShell(
        ctx, tid, async_name, std::string(ctx.process_group_name),
        ctx.process_index, kThreadNestingLevel, TrackKind::kAsync,
        [&](int start_level, int& max_level) {
          if (!fallback_events.empty()) {
            const TrackCommitContext commit_ctx = MakeTrackCommitContext(
                ctx, async_name, start_level, max_level,
                &build.flow_category_counts, /*page_pool=*/nullptr);
            StagedPackedTrack fallback_track(ctx.pid, tid, TrackKind::kAsync);
            fallback_track.PackEvents(fallback_events, EventOrder::kUnsorted,
                                      build.data.time_origin_ps,
                                      /*page_pool=*/nullptr);
            fallback_track.SpliceIntoTimelineData(commit_ctx,
                                                  build.get_interned_string);
            std::vector<TrackEvent>().swap(*fallback_events_vec);
          }
        });
  }
  staged_async_by_pid_name.erase(ctx.pid);
  async_events_by_pid_name.erase(ctx.pid);
}

std::vector<ModuleInterval> BuildProcessTrackIntervals(
    const absl::btree_map<ThreadId, TrackCompleteSeriesSource>* absl_nullable
        pid_complete_tracks,
    ThreadId target_tid,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TableInterner& interner) {
  if (pid_complete_tracks == nullptr) return {};
  const auto it_track_series = pid_complete_tracks->find(target_tid);
  if (it_track_series == pid_complete_tracks->end()) return {};
  size_t total_count = 0;
  for (const xprof::TraceEventSeries* series :
       it_track_series->second.proto_series) {
    total_count += static_cast<size_t>(series->deltas_size());
  }
  for (const WireSeriesView* view : it_track_series->second.wire_series) {
    total_count += view->deltas_count;
  }
  std::vector<ModuleInterval> raw_intervals;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  raw_intervals.reserve(total_count);
  for (const xprof::TraceEventSeries* series :
       it_track_series->second.proto_series) {
    AppendSeriesModuleIntervals(*series, get_interned_string, interner,
                                raw_intervals);
  }
  google::protobuf::Arena fallback_arena;
  for (const WireSeriesView* view : it_track_series->second.wire_series) {
    if (ABSL_PREDICT_FALSE(!view->can_stream_directly)) {
      xprof::TraceEventSeries* fallback =
          google::protobuf::Arena::Create<xprof::TraceEventSeries>(&fallback_arena);
      // TryParseWireSeriesView already validated ParseFromString(series_wire).
      (void)fallback->ParseFromString(view->series_wire);
      AppendSeriesModuleIntervals(*fallback, get_interned_string, interner,
                                  raw_intervals);
      fallback_arena.Reset();
      continue;
    }
    WireSeriesCursor cursor(*view);
    AppendSeriesModuleIntervals(cursor, get_interned_string, interner,
                                raw_intervals);
  }
  return BuildDisjointModuleSegments(std::move(raw_intervals));
}

// Splices (or non-destructively snapshots when `snapshot_only` is true) all
// pre-packed staged complete tracks for `ctx.pid` in `CompareThreadsForSort`
// display order.
void SpliceProcessStagedCompleteTracks(
    ProcessPackingContext& ctx,
    const absl::btree_map<ThreadId, StagedPackedTrack*>* absl_nullable
        pid_staged,
    bool snapshot_only = false) {
  PackedTimelineBuildState& build = ctx.build;
  absl::flat_hash_set<ThreadId> tids;
  if (pid_staged != nullptr) {
    for (const auto& [tid, staged] : *pid_staged) {
      tids.insert(tid);
    }
  }
  const std::vector<ThreadId> sorted_tids = CollectSortedProcessTids(
      ctx.pid, build.trace_info, build.known_threads, std::move(tids));

  const auto find_non_empty_staged =
      [pid_staged](ThreadId tid) -> StagedPackedTrack* {
    if (pid_staged == nullptr) return nullptr;
    const auto it_s = pid_staged->find(tid);
    return it_s != pid_staged->end() ? it_s->second : nullptr;
  };

  EmitProcessSyncTracks(
      ctx, sorted_tids,
      [&](ThreadId tid) { return find_non_empty_staged(tid) != nullptr; },
      [&](ThreadId tid, const std::string& thread_group_name, int start_level,
          int& max_level) {
        StagedPackedTrack* staged = find_non_empty_staged(tid);
        if (staged == nullptr) return;
        const TrackCommitContext commit_ctx = MakeTrackCommitContext(
            ctx, thread_group_name, start_level, max_level,
            &build.flow_category_counts, /*page_pool=*/nullptr);
        if (snapshot_only) {
          staged->SnapshotIntoTimelineData(commit_ctx,
                                           build.get_interned_string);
        } else {
          staged->SpliceIntoTimelineData(commit_ctx, build.get_interned_string);
        }
      });
}

bool ProcessHasSourceCodeTrack(
    ProcessId pid, const TraceInformation<ProtoEventRef>& trace_info,
    const StagedAsyncByPidName& staged_async_by_pid_name,
    const ProtoAsyncEventsByPidName& async_events_by_pid_name,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks) {
  for (auto it = trace_info.thread_names.lower_bound({pid, 0});
       it != trace_info.thread_names.end() && it->first.first == pid; ++it) {
    if (it->second == kSourceCode) {
      return true;
    }
  }
  if (const auto it_st = staged_async_by_pid_name.find(pid);
      it_st != staged_async_by_pid_name.end() &&
      it_st->second.contains(kSourceCode)) {
    return true;
  }
  if (const auto it_async = async_events_by_pid_name.find(pid);
      it_async != async_events_by_pid_name.end() &&
      it_async->second.contains(kSourceCode)) {
    return true;
  }
  if (const auto it_known = known_async_tracks.find(pid);
      it_known != known_async_tracks.end() &&
      it_known->second.contains(kSourceCode)) {
    return true;
  }
  return false;
}

void EmitProcessCounters(
    ProcessId pid, int process_index,
    const absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_counters,
    ProtoCountersByPidName& counters_by_pid_name,
    absl::Span<const CounterEvent> all_counters,
    std::vector<CounterEvent>* absl_nullable owned_counter_storage,
    int& current_level, FlameChartTimelineData& data, TimeBounds& bounds) {
  const auto it_cnt = counters_by_pid_name.find(pid);
  const auto it_kc = known_counters.find(pid);
  if (it_kc == known_counters.end()) {
    return;
  }
  absl::btree_set<std::string> all_counter_names = it_kc->second;
  if (it_cnt != counters_by_pid_name.end()) {
    for (const auto& [name, _] : it_cnt->second) {
      all_counter_names.insert(name);
    }
  }
  std::vector<const CounterEvent*> cnt_events;
  for (const std::string& counter_name : all_counter_names) {
    absl::Span<const size_t> cnt_indices;
    if (it_cnt != counters_by_pid_name.end()) {
      if (const auto it_e = it_cnt->second.find(counter_name);
          it_e != it_cnt->second.end()) {
        cnt_indices = it_e->second;
      }
    }
    if (owned_counter_storage != nullptr && cnt_indices.size() == 1) {
      PopulateCounterTrack(
          pid, counter_name,
          std::move((*owned_counter_storage)[cnt_indices.front()]),
          current_level, data, bounds, process_index);
      continue;
    }
    cnt_events.clear();
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    cnt_events.reserve(cnt_indices.size());
    for (const size_t idx : cnt_indices) {
      cnt_events.push_back(&all_counters[idx]);
    }
    PopulateCounterTrack(pid, counter_name, cnt_events, current_level, data,
                         bounds, process_index);
  }
  counters_by_pid_name.erase(pid);
}

void PruneUnusedProcessHloIntervals(FlameChartTimelineData& data,
                                    size_t rules_before,
                                    std::optional<uint32_t> pid_mod_slot,
                                    std::optional<uint32_t> pid_op_slot) {
  const absl::Span<const FlameChartTimelineData::HloTrackRule> process_rules =
      absl::MakeConstSpan(data.hlo_track_rules).subspan(rules_before);
  if (pid_op_slot.has_value()) {
    const bool op_used = absl::c_any_of(
        process_rules, [&](const FlameChartTimelineData::HloTrackRule& rule) {
          return rule.use_op_intervals &&
                 rule.op_intervals_index == *pid_op_slot;
        });
    if (!op_used) {
      data.hlo_op_intervals.pop_back();
    }
  }
  if (pid_mod_slot.has_value()) {
    const bool mod_used = absl::c_any_of(
        process_rules, [&](const FlameChartTimelineData::HloTrackRule& rule) {
          return rule.use_module_intervals &&
                 rule.module_intervals_index == *pid_mod_slot;
        });
    if (!mod_used) {
      data.hlo_module_intervals.pop_back();
    }
  }
}

bool ExtractMpmdDetailFlag(const xprof::TraceDataResponse& response) {
  bool mpmd_pipeline_view = false;
  for (const xprof::DetailItem& detail : response.details()) {
    if (detail.name() == "mpmd_pipeline_view") {
      mpmd_pipeline_view = detail.value();
    }
  }
  return mpmd_pipeline_view;
}

std::optional<std::pair<Milliseconds, Milliseconds>> ResolveFullTimespan(
    const xprof::TraceDataResponse& response,
    std::optional<std::pair<Milliseconds, Milliseconds>> explicit_timespan) {
  if (explicit_timespan.has_value()) {
    return explicit_timespan;
  }
  if (response.has_full_timespan_start_ps() &&
      response.has_full_timespan_end_ps()) {
    const Milliseconds start_ms = response.full_timespan_start_ps() / 1e9;
    const Milliseconds end_ms = response.full_timespan_end_ps() / 1e9;
    if (start_ms <= end_ms) {
      return std::make_pair(start_ms, end_ms);
    }
  }
  return std::nullopt;
}

struct ProtoCompleteIndexResult {
  std::vector<WireSeriesView> wire_complete_series;
  absl::flat_hash_map<ProcessId, std::vector<size_t>> pid_to_slice_indices;
  CompleteSeriesByPidTid complete_series_by_pid_tid;
  size_t total_packed_events = 0;
  uint64_t max_complete_end_ps = 0;
};

bool IndexProtoCompleteSeries(
    const xprof::TraceDataResponse& response,
    absl::Span<const absl::string_view> complete_event_slices,
    bool use_wire_complete_series, bool track_max_end_ps,
    absl::FunctionRef<void(size_t)> release_slice_once,
    absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    ProtoCompleteIndexResult& out) {
  uint64_t* const max_end_ps_ptr =
      track_max_end_ps ? &out.max_complete_end_ps : nullptr;
  if (use_wire_complete_series) {
    out.wire_complete_series.resize(complete_event_slices.size());
    for (size_t i = 0; i < complete_event_slices.size(); ++i) {
      if (!TryParseWireSeriesView(complete_event_slices[i],
                                  out.wire_complete_series[i], max_end_ps_ptr,
                                  WireSeriesScanMode::kDeferLastTsPs)) {
        return false;
      }
    }
    for (size_t i = 0; i < out.wire_complete_series.size(); ++i) {
      const WireSeriesView& view = out.wire_complete_series[i];
      if (view.deltas_count == 0) {
        release_slice_once(i);
        continue;
      }
      out.total_packed_events += view.deltas_count;
      TrackCompleteSeriesSource& dst =
          out.complete_series_by_pid_tid[view.process_id][view.thread_id];
      dst.wire_series.push_back(&view);
      dst.wire_slice_indices.push_back(i);
      out.pid_to_slice_indices[view.process_id].push_back(i);
      known_threads.insert({view.process_id, view.thread_id});
    }
    return true;
  }

  for (const xprof::TraceEventSeries& series : response.complete_events()) {
    const int deltas_count = series.deltas_size();
    if (deltas_count == 0) continue;
    out.total_packed_events += static_cast<size_t>(deltas_count);
    const ProcessId pid = series.metadata().process_id();
    const ThreadId tid = series.metadata().thread_id();
    out.complete_series_by_pid_tid[pid][tid].proto_series.push_back(&series);
    known_threads.insert({pid, tid});
    if (track_max_end_ps) {
      uint64_t current_ts_ps = 0;
      for (int i = 0; i < deltas_count; ++i) {
        current_ts_ps = ApplySignedDeltaPs(
            current_ts_ps, static_cast<int64_t>(series.deltas(i)));
        const uint64_t dur_ps =
            i < series.durations_size()
                ? duration_phase::StripPhaseBits(series.durations(i))
                : 0;
        out.max_complete_end_ps = std::max(
            out.max_complete_end_ps, SaturatingAddPs(current_ts_ps, dur_ps));
      }
    }
  }
  return true;
}

void FinalizeUnclosedProtoAsyncEvents(
    const xprof::TraceDataResponse& response, uint64_t max_async_end_ps,
    uint64_t max_counter_end_ps, uint64_t max_complete_end_ps,
    std::vector<OpenProtoAsyncEvent>& unclosed_async_events,
    ProtoAsyncEventsByPidName& async_events_by_pid_name) {
  if (unclosed_async_events.empty()) return;
  uint64_t trace_end_ps =
      std::max({max_async_end_ps, max_counter_end_ps, max_complete_end_ps});
  if (response.has_full_timespan_end_ps()) {
    trace_end_ps = std::max(trace_end_ps, response.full_timespan_end_ps());
  }
  for (OpenProtoAsyncEvent& unclosed : unclosed_async_events) {
    unclosed.ev.dur_ps = trace_end_ps > unclosed.ev.ts_ps
                             ? (trace_end_ps - unclosed.ev.ts_ps)
                             : 0;
    ProtoAsyncTrackData& track =
        async_events_by_pid_name[unclosed.pid][std::string(unclosed.name)];
    if (track.events.empty()) {
      track.tid = unclosed.tid;
    }
    track.events.push_back(unclosed.ev);
  }
}

void EmitPackedProcessGroup(
    PackedTimelineBuildState& build, ProcessId pid, bool has_complete_events,
    const StagedAsyncByPidName& staged_async_by_pid_name,
    const ProtoAsyncEventsByPidName& async_events_by_pid_name,
    ProtoCountersByPidName& counters_by_pid_name,
    absl::Span<const CounterEvent> all_counters,
    std::vector<CounterEvent>* absl_nullable owned_counter_storage,
    absl::FunctionRef<void(bool pid_has_source_code,
                           std::optional<uint32_t>& pid_mod_slot,
                           std::optional<uint32_t>& pid_op_slot)>
        extract_hlo_intervals,
    absl::FunctionRef<void(ProcessPackingContext&)> emit_tracks,
    absl::FunctionRef<void()> release_process_inputs) {
  const bool has_async_events = staged_async_by_pid_name.contains(pid) ||
                                async_events_by_pid_name.contains(pid);
  const ProcessTrackPresence presence = CheckProcessTrackPresence(
      pid, has_complete_events, has_async_events,
      counters_by_pid_name.contains(pid), build.trace_info, build.known_threads,
      build.known_counters, build.known_async_tracks);
  if (!presence.has_thread_tracks && !presence.has_known_counters) {
    return;
  }

  const ProcessHeaderGroup header =
      EmitProcessHeaderGroup(pid, build.trace_info, build.expanded_states,
                             build.current_level, build.data);

  std::optional<uint32_t> pid_mod_slot;
  std::optional<uint32_t> pid_op_slot;
  const bool pid_has_source_code = ProcessHasSourceCodeTrack(
      pid, build.trace_info, staged_async_by_pid_name, async_events_by_pid_name,
      build.known_async_tracks);
  extract_hlo_intervals(pid_has_source_code, pid_mod_slot, pid_op_slot);

  EmitProcessCounters(pid, header.group_index, build.known_counters,
                      counters_by_pid_name, all_counters, owned_counter_storage,
                      build.current_level, build.data, build.bounds);

  const size_t rules_before = build.data.hlo_track_rules.size();
  if (presence.has_thread_tracks) {
    const absl::Span<const ModuleInterval> mod_span =
        pid_mod_slot.has_value()
            ? absl::MakeConstSpan(
                  build.data.hlo_module_intervals[*pid_mod_slot])
            : absl::Span<const ModuleInterval>{};
    const absl::Span<const ModuleInterval> op_span =
        pid_op_slot.has_value()
            ? absl::MakeConstSpan(build.data.hlo_op_intervals[*pid_op_slot])
            : absl::Span<const ModuleInterval>{};
    ProcessPackingContext pack_ctx{
        .build = build,
        .pid = pid,
        .process_index = header.group_index,
        .process_group_name = header.group_name,
        .module_intervals = mod_span,
        .op_intervals = op_span,
    };
    emit_tracks(pack_ctx);
  }

  PruneUnusedProcessHloIntervals(build.data, rules_before, pid_mod_slot,
                                 pid_op_slot);
  release_process_inputs();
  FinalizeProcessHeaderGroup(build.trace_info.is_mpmd, header,
                             build.current_level, build.data);
}

void EmitProcessGroupProto(PackedTimelineBuildState& build, ProcessId pid,
                           ProtoCompleteIndexResult& indexed,
                           StagedAsyncByPidName& staged_async_by_pid_name,
                           ProtoAsyncEventsByPidName& async_events_by_pid_name,
                           ProtoCountersByPidName& counters_by_pid_name,
                           std::vector<CounterEvent>& counter_events,
                           RowPagePool& row_page_pool,
                           absl::FunctionRef<void(size_t)> release_slice_once) {
  const auto it_pid_complete = indexed.complete_series_by_pid_tid.find(pid);
  const bool has_complete_events =
      it_pid_complete != indexed.complete_series_by_pid_tid.end();
  const absl::btree_map<ThreadId, TrackCompleteSeriesSource>* pid_complete_ptr =
      has_complete_events ? &it_pid_complete->second : nullptr;

  EmitPackedProcessGroup(
      build, pid, has_complete_events, staged_async_by_pid_name,
      async_events_by_pid_name, counters_by_pid_name, counter_events,
      &counter_events,
      [&](bool pid_has_source_code, std::optional<uint32_t>& pid_mod_slot,
          std::optional<uint32_t>& pid_op_slot) {
        if (const auto it_xla_tid = build.trace_info.xla_modules_tids.find(pid);
            it_xla_tid != build.trace_info.xla_modules_tids.end()) {
          std::vector<ModuleInterval> module_intervals =
              BuildProcessTrackIntervals(pid_complete_ptr, it_xla_tid->second,
                                         build.get_interned_string,
                                         build.trace_info.module_interner);
          if (!module_intervals.empty()) {
            pid_mod_slot =
                static_cast<uint32_t>(build.data.hlo_module_intervals.size());
            build.data.hlo_module_intervals.push_back(
                std::move(module_intervals));
          }
        }
        if (pid_has_source_code) {
          if (const auto it_ops_tid = build.trace_info.xla_ops_tids.find(pid);
              it_ops_tid != build.trace_info.xla_ops_tids.end()) {
            std::vector<ModuleInterval> op_intervals =
                BuildProcessTrackIntervals(pid_complete_ptr, it_ops_tid->second,
                                           build.get_interned_string,
                                           build.trace_info.op_interner);
            if (!op_intervals.empty()) {
              pid_op_slot =
                  static_cast<uint32_t>(build.data.hlo_op_intervals.size());
              build.data.hlo_op_intervals.push_back(std::move(op_intervals));
            }
          }
        }
      },
      [&](ProcessPackingContext& pack_ctx) {
        PackProcessCompleteTracks(pack_ctx, pid_complete_ptr, row_page_pool,
                                  release_slice_once);
        SpliceProcessStagedAsyncTracks(pack_ctx, staged_async_by_pid_name,
                                       async_events_by_pid_name,
                                       &row_page_pool);
      },
      [&]() {
        if (const auto it = indexed.pid_to_slice_indices.find(pid);
            it != indexed.pid_to_slice_indices.end()) {
          for (size_t idx : it->second) {
            release_slice_once(idx);
          }
        }
        indexed.complete_series_by_pid_tid.erase(pid);
      });
}

struct PrepackedInputState {
  ProtoAsyncEventsByPidName async_events_by_pid_name;
  std::vector<CounterEvent> counter_events;
  ProtoCountersByPidName counters_by_pid_name;
  StagedCompleteByPidTid staged_by_pid_tid;
  StagedAsyncByPidName staged_async_by_pid_name;
};

void PopulatePrepackedMetadataAndCounters(
    const xprof::TraceDataResponse& response, bool snapshot_only,
    uint32_t interned_strings_count,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    absl::Span<StagedPackedTrack* const> staged_complete_tracks,
    absl::Span<StagedPackedTrack* const> staged_async_tracks,
    std::vector<CounterEvent> owned_counters,
    absl::Span<const CounterEvent> borrowed_counters,
    absl::FunctionRef<void()> release_header_metadata,
    TraceInformation<ProtoEventRef>& trace_info,
    absl::btree_set<std::pair<ProcessId, ThreadId>>& known_threads,
    absl::btree_map<ProcessId, absl::btree_set<std::string>>& known_counters,
    absl::btree_map<ProcessId, absl::btree_set<std::string>>&
        known_async_tracks,
    PrepackedInputState& out) {
  std::vector<OpenProtoAsyncEvent> unclosed_async_events;
  if (!snapshot_only && response.async_events_size() > 0) {
    uint64_t unused_max_async_end_ps = 0;
    ExtractProtoAsyncEvents(
        response, /*async_event_slices=*/{},
        /*release_async_slice_buffer=*/[](size_t) {},
        /*async_events_already_paired=*/true, interned_strings_count,
        get_interned_string, trace_info, out.async_events_by_pid_name,
        unclosed_async_events, unused_max_async_end_ps);
  }

  out.counter_events = std::move(owned_counters);
  if (snapshot_only) {
    for (const CounterEvent& ev : borrowed_counters) {
      known_counters[ev.pid].insert(ev.name);
    }
    IndexCountersByPidName(borrowed_counters, out.counters_by_pid_name);
  } else {
    for (const CounterEvent& ev : out.counter_events) {
      known_counters[ev.pid].insert(ev.name);
    }
    if (response.counter_events_size() > 0) {
      ExtractProtoCounterEvents(response, get_interned_string, known_counters,
                                out.counter_events);
    }
    release_header_metadata();
    IndexCountersByPidName(out.counter_events, out.counters_by_pid_name);
  }

  for (StagedPackedTrack* staged : staged_complete_tracks) {
    if (staged == nullptr || staged->total_events() == 0) continue;
    auto [it, inserted] =
        out.staged_by_pid_tid[staged->pid()].try_emplace(staged->tid(), staged);
    if (!inserted) {
      if (!snapshot_only && it->second != staged) {
        it->second->Release(/*page_pool=*/nullptr);
      }
      it->second = staged;
    }
    known_threads.insert({staged->pid(), staged->tid()});
  }

  for (StagedPackedTrack* staged : staged_async_tracks) {
    if (staged == nullptr || staged->total_events() == 0) continue;
    const std::string async_name(get_interned_string(staged->name_ref()));
    out.staged_async_by_pid_name[staged->pid()][async_name].push_back(staged);
    known_async_tracks[staged->pid()].insert(async_name);
  }
  for (const auto& [pid, tracks_by_name] : out.async_events_by_pid_name) {
    for (const auto& [name, _] : tracks_by_name) {
      known_async_tracks[pid].insert(name);
    }
  }
}

struct PrepackedTimeOriginEstimate {
  uint64_t min_observed_start_ps = 0;
  size_t total_packed_events = 0;
};

PrepackedTimeOriginEstimate ComputePrepackedTimeOriginAndEstimate(
    std::optional<uint64_t> response_full_timespan_start_ps,
    const std::optional<std::pair<Milliseconds, Milliseconds>>& full_timespan,
    const StagedCompleteByPidTid& staged_by_pid_tid,
    const StagedAsyncByPidName& staged_async_by_pid_name,
    const ProtoAsyncEventsByPidName& async_events_by_pid_name,
    absl::Span<const CounterEvent> all_counters) {
  size_t total_packed_events = 0;
  uint64_t min_observed_start_ps = std::numeric_limits<uint64_t>::max();
  if (response_full_timespan_start_ps.has_value()) {
    min_observed_start_ps = *response_full_timespan_start_ps;
  } else if (full_timespan.has_value() && full_timespan->first >= 0.0) {
    min_observed_start_ps =
        internal::DoublePsToUint64(full_timespan->first * 1e9);
  }
  for (const auto& [pid, tracks_by_tid] : staged_by_pid_tid) {
    for (const auto& [tid, staged] : tracks_by_tid) {
      total_packed_events += staged->total_events();
      min_observed_start_ps =
          std::min(min_observed_start_ps, staged->min_start_ps());
    }
  }
  for (const auto& [pid, tracks_by_name] : staged_async_by_pid_name) {
    for (const auto& [name, tracks] : tracks_by_name) {
      for (const StagedPackedTrack* staged : tracks) {
        total_packed_events += staged->total_events();
        min_observed_start_ps =
            std::min(min_observed_start_ps, staged->min_start_ps());
      }
    }
  }
  for (const auto& [pid, tracks] : async_events_by_pid_name) {
    for (const auto& [name, track] : tracks) {
      total_packed_events += track.events.size();
      for (const TrackEvent& ev : track.events) {
        min_observed_start_ps = std::min(min_observed_start_ps, ev.ts_ps);
      }
    }
  }
  UpdateMinObservedStartPsFromCounters(all_counters, min_observed_start_ps);
  if (min_observed_start_ps == std::numeric_limits<uint64_t>::max()) {
    min_observed_start_ps = 0;
  }
  return PrepackedTimeOriginEstimate{
      .min_observed_start_ps = min_observed_start_ps,
      .total_packed_events = total_packed_events};
}

void ExtractProcessStagedHloIntervals(
    ProcessId pid,
    const absl::btree_map<ThreadId, StagedPackedTrack*>* absl_nullable
        pid_staged_ptr,
    bool pid_has_source_code,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TraceInformation<ProtoEventRef>& trace_info, FlameChartTimelineData& data,
    std::optional<uint32_t>& pid_mod_slot,
    std::optional<uint32_t>& pid_op_slot) {
  if (pid_staged_ptr == nullptr) return;
  if (const auto it_xla_tid = trace_info.xla_modules_tids.find(pid);
      it_xla_tid != trace_info.xla_modules_tids.end()) {
    if (const auto it_st = pid_staged_ptr->find(it_xla_tid->second);
        it_st != pid_staged_ptr->end()) {
      std::vector<ModuleInterval> module_intervals =
          ExtractModuleIntervalsFromStagedTrack(
              *it_st->second, get_interned_string, trace_info.module_interner);
      if (!module_intervals.empty()) {
        pid_mod_slot = static_cast<uint32_t>(data.hlo_module_intervals.size());
        data.hlo_module_intervals.push_back(std::move(module_intervals));
      }
    }
  }
  if (!pid_has_source_code) return;
  if (const auto it_ops_tid = trace_info.xla_ops_tids.find(pid);
      it_ops_tid != trace_info.xla_ops_tids.end()) {
    if (const auto it_st = pid_staged_ptr->find(it_ops_tid->second);
        it_st != pid_staged_ptr->end()) {
      std::vector<ModuleInterval> op_intervals =
          ExtractModuleIntervalsFromStagedTrack(
              *it_st->second, get_interned_string, trace_info.op_interner);
      if (!op_intervals.empty()) {
        pid_op_slot = static_cast<uint32_t>(data.hlo_op_intervals.size());
        data.hlo_op_intervals.push_back(std::move(op_intervals));
      }
    }
  }
}

void SpliceProcessGroupPrepacked(PackedTimelineBuildState& build, ProcessId pid,
                                 bool snapshot_only,
                                 absl::Span<const CounterEvent> all_counters,
                                 PrepackedInputState& input) {
  const auto it_pid_staged = input.staged_by_pid_tid.find(pid);
  const bool has_complete_events =
      it_pid_staged != input.staged_by_pid_tid.end();
  const absl::btree_map<ThreadId, StagedPackedTrack*>* pid_staged_ptr =
      has_complete_events ? &it_pid_staged->second : nullptr;

  EmitPackedProcessGroup(
      build, pid, has_complete_events, input.staged_async_by_pid_name,
      input.async_events_by_pid_name, input.counters_by_pid_name, all_counters,
      snapshot_only ? nullptr : &input.counter_events,
      [&](bool pid_has_source_code, std::optional<uint32_t>& pid_mod_slot,
          std::optional<uint32_t>& pid_op_slot) {
        ExtractProcessStagedHloIntervals(
            pid, pid_staged_ptr, pid_has_source_code, build.get_interned_string,
            build.trace_info, build.data, pid_mod_slot, pid_op_slot);
      },
      [&](ProcessPackingContext& pack_ctx) {
        SpliceProcessStagedCompleteTracks(pack_ctx, pid_staged_ptr,
                                          snapshot_only);
        SpliceProcessStagedAsyncTracks(pack_ctx, input.staged_async_by_pid_name,
                                       input.async_events_by_pid_name,
                                       /*page_pool=*/nullptr, snapshot_only);
      },
      [&]() {
        if (!snapshot_only && pid_staged_ptr != nullptr) {
          for (const auto& [_, staged] : *pid_staged_ptr) {
            staged->Release(/*page_pool=*/nullptr);
          }
        }
        input.staged_by_pid_tid.erase(pid);
      });
}

void ReleaseStagedPrepackedBuffers(
    bool snapshot_only, PrepackedInputState& input,
    absl::FunctionRef<void()> release_input_buffers) {
  input.counters_by_pid_name.clear();
  std::vector<CounterEvent>().swap(input.counter_events);
  input.async_events_by_pid_name.clear();
  if (!snapshot_only) {
    release_input_buffers();
  }
  input.staged_async_by_pid_name.clear();
  input.staged_by_pid_tid.clear();
}

template <typename T>
void ClearAndShrink(std::vector<T>& vec) {
  vec.clear();
  // NOMUTANTS(SBR): Non-binding memory-trim hints for WASM peak RAM.
  vec.shrink_to_fit();
}

struct ParsedArenaResponse {
  std::unique_ptr<google::protobuf::Arena> arena;
  xprof::TraceDataResponse* absl_nullable response = nullptr;
};

ParsedArenaResponse ParseNonCompleteWireToArena(std::string non_complete_wire) {
  ParsedArenaResponse parsed;
  parsed.arena = std::make_unique<google::protobuf::Arena>();
  xprof::TraceDataResponse* response =
      google::protobuf::Arena::Create<xprof::TraceDataResponse>(parsed.arena.get());
  if (!response->ParseFromString(non_complete_wire)) {
    return {};
  }
  std::string().swap(non_complete_wire);
  parsed.response = response;
  return parsed;
}

std::vector<std::pair<std::string, bool>> ExtractResponseDetails(
    const xprof::TraceDataResponse& response) {
  std::vector<std::pair<std::string, bool>> extracted;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  extracted.reserve(response.details_size());
  for (const xprof::DetailItem& detail : response.details()) {
    extracted.emplace_back(detail.name(), detail.value());
  }
  return extracted;
}

void FinalizeProtoFlowLinesAndTables(
    PackedTimelineBuildState& build, const ColorPalette& palette,
    std::vector<int>& present_flow_categories) {
  while (build.data.level_offsets.size() <=
         static_cast<size_t>(build.current_level)) {
    build.data.level_offsets.push_back(build.data.total_events());
  }
  UpdateFlowCategories(build.flow_category_counts, present_flow_categories);
  build.trace_info.flow_events_by_id.SortForFinalize();
  GenerateProtoFlowLines(build.trace_info, build.thread_levels,
                         build.async_track_levels,
                         GetTop5FlowCategories(build.flow_category_counts),
                         build.data, build.bounds, palette);
  build.trace_info.flow_events_by_id.release();

  build.data.interned_string_pool = build.trace_info.name_interner.TakePool();
  build.data.hlo_module_table = build.trace_info.module_interner.TakePool();
  build.data.hlo_op_table = build.trace_info.op_interner.TakePool();
  if (const size_t total = build.data.total_events(); total > 0) {
    build.data.serial_present_runs.AppendRange(
        0, std::min<size_t>(total, std::numeric_limits<uint32_t>::max()), 1);
  }
}

std::vector<std::string> CopyInternedStrings(
    const xprof::TraceDataResponse& response) {
  std::vector<std::string> pool;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  pool.reserve(response.interned_strings_size());
  for (const std::string& str : response.interned_strings()) {
    pool.push_back(str);
  }
  return pool;
}

std::vector<std::string> TakeInternedStrings(
    xprof::TraceDataResponse& response) {
  std::vector<std::string> pool;
  // NOMUTANTS(SBR): Preallocation hint; functionally identical without reserve.
  pool.reserve(response.interned_strings_size());
  for (std::string& str : *response.mutable_interned_strings()) {
    pool.push_back(std::move(str));
  }
  return pool;
}

}  // namespace

void DataProvider::InitProtoTraceInfo(
    const xprof::TraceDataResponse& response, bool mpmd_pipeline_view,
    std::vector<std::string> interned_strings,
    absl::Span<const ProcessId> async_pids,
    TraceInformation<ProtoEventRef>& trace_info) const {
  trace_info.is_mpmd = mpmd_pipeline_view;
  trace_info.expand_all_processes_by_default = expand_all_processes_by_default_;
  trace_info.default_collapsed_track_names = &default_collapsed_track_names_;
  trace_info.process_names = process_names_;
  trace_info.thread_names = thread_names_;
  trace_info.process_sort_indices = process_sort_indices_;
  trace_info.thread_sort_indices = thread_sort_indices_;
  trace_info.xla_modules_tids = xla_modules_tids_;
  trace_info.xla_ops_tids = xla_ops_tids_;
  trace_info.async_processes_by_events = known_async_processes_;
  for (const ProcessId pid : async_pids) {
    trace_info.async_processes_by_events.insert(pid);
  }
  trace_info.name_interner.SetInitialPool(std::move(interned_strings));

  for (const xprof::Process& process : response.metadata().processes()) {
    if (!process.name().empty()) {
      trace_info.process_names[process.id()] = process.name();
    }
    if (process.has_sort_index()) {
      trace_info.incoming_process_sort_indices[process.id()] =
          process.sort_index();
    }
    for (const xprof::Thread& thread : process.threads()) {
      if (!thread.name().empty()) {
        internal::RecordThreadNameMetadata(
            process.id(), thread.id(), thread.name(), trace_info.thread_names,
            trace_info.xla_modules_tids, trace_info.xla_ops_tids);
      }
      if (thread.has_sort_index()) {
        trace_info.thread_sort_indices[{process.id(), thread.id()}] =
            thread.sort_index();
      }
    }
  }
  MergeProcessSortIndices<ProtoEventRef>(trace_info);
}

void DataProvider::SyncMetadataFromProtoTraceInfo(
    const TraceInformation<ProtoEventRef>& trace_info) {
  process_names_ = trace_info.process_names;
  thread_names_ = trace_info.thread_names;
  process_sort_indices_ = trace_info.process_sort_indices;
  thread_sort_indices_ = trace_info.thread_sort_indices;
  xla_modules_tids_ = trace_info.xla_modules_tids;
  xla_ops_tids_ = trace_info.xla_ops_tids;
  known_async_processes_ = trace_info.async_processes_by_events;
}

void DataProvider::ProcessTraceEvents(
    const xprof::TraceDataResponse& response, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>>
        visible_range_from_url) {
  ProcessProtoTraceEventsInternal(
      response, CopyInternedStrings(response), /*complete_event_slices=*/{},
      ProtoIngestOptions{.use_wire_complete_series = false,
                         .async_events_already_paired = false},
      []() {}, timeline, visible_range_from_url, NoOpReleaseSlice);
}

bool DataProvider::IngestSplitNonCompleteWire(
    std::string non_complete_wire,
    std::vector<absl::string_view> complete_event_slices,
    std::vector<absl::string_view> async_event_slices,
    absl::FunctionRef<void()> release_backing_buffers,
    absl::FunctionRef<void(size_t)> release_slice_buffer,
    absl::FunctionRef<void(size_t)> release_async_slice_buffer,
    Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::vector<std::pair<std::string, bool>>* absl_nullable details_out) {
  ParsedArenaResponse parsed =
      ParseNonCompleteWireToArena(std::move(non_complete_wire));
  if (parsed.response == nullptr) {
    return false;
  }

  std::vector<std::pair<std::string, bool>> extracted_details;
  if (details_out != nullptr) {
    extracted_details = ExtractResponseDetails(*parsed.response);
  }

  auto release_response_metadata = [&parsed]() { parsed.arena.reset(); };
  auto release_input_buffers = [&parsed, &complete_event_slices,
                                &async_event_slices,
                                &release_backing_buffers]() {
    ClearAndShrink(complete_event_slices);
    ClearAndShrink(async_event_slices);
    parsed.arena.reset();
    release_backing_buffers();
  };

  if (!ProcessProtoTraceEventsInternal(
          *parsed.response, TakeInternedStrings(*parsed.response),
          complete_event_slices,
          ProtoIngestOptions{.use_wire_complete_series = true,
                             .async_events_already_paired = false},
          release_input_buffers, timeline, visible_range_from_url,
          release_slice_buffer, release_response_metadata, async_event_slices,
          release_async_slice_buffer)) {
    return false;
  }

  if (details_out != nullptr) {
    *details_out = std::move(extracted_details);
  }
  return true;
}

bool DataProvider::ProcessSerializedTraceEvents(
    absl::string_view serialized_proto, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::vector<std::pair<std::string, bool>>* absl_nullable details_out,
    absl::FunctionRef<void()> release_source_buffer) {
  if (visible_range_from_url.has_value() &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    release_source_buffer();
    timeline.set_is_incremental_loading(false);
    return true;
  }
  std::vector<absl::string_view> complete_event_slices;
  std::vector<absl::string_view> async_event_slices;
  std::string non_complete_wire;
  if (!SplitSerializedTraceDataResponse(serialized_proto, complete_event_slices,
                                        non_complete_wire,
                                        &async_event_slices)) {
    return false;
  }
  return IngestSplitNonCompleteWire(
      std::move(non_complete_wire), std::move(complete_event_slices),
      std::move(async_event_slices), release_source_buffer, NoOpReleaseSlice,
      NoOpReleaseSlice, timeline, visible_range_from_url, details_out);
}

bool DataProvider::ProcessCompressedTraceEvents(
    absl::string_view compressed_data, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    std::vector<std::pair<std::string, bool>>* absl_nullable details_out,
    absl::FunctionRef<void()> on_compressed_consumed) {
  if (visible_range_from_url.has_value() &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    on_compressed_consumed();
    timeline.set_is_incremental_loading(false);
    return true;
  }
  if (compressed_data.empty()) {
    return false;
  }

  std::vector<OwnedWireSliceBuffer> field1_buffers;
  std::vector<OwnedWireSliceBuffer> field3_buffers;
  std::string non_complete_wire;
  if (!StreamSplitCompressedTraceDataResponse(
          compressed_data, IncrementalWireSplitter::kMaxTotalDecompressedBytes,
          /*chunk_size=*/0, IncrementalWireSplitter::kMaxWireSlices,
          non_complete_wire, field1_buffers, field3_buffers)) {
    return false;
  }
  on_compressed_consumed();

  const auto make_views = [](absl::Span<const OwnedWireSliceBuffer> bufs) {
    std::vector<absl::string_view> views;
    // NOMUTANTS(SBR): Preallocation hint; functionally identical without
    // reserve.
    views.reserve(bufs.size());
    for (const OwnedWireSliceBuffer& buf : bufs) {
      views.push_back(buf.view());
    }
    return views;
  };
  std::vector<absl::string_view> complete_event_slices =
      make_views(field1_buffers);
  std::vector<absl::string_view> async_event_slices =
      make_views(field3_buffers);

  auto release_slice_buffer = [&field1_buffers](size_t idx) {
    field1_buffers[idx].Reset();
  };
  auto release_async_slice_buffer = [&field3_buffers](size_t idx) {
    field3_buffers[idx].Reset();
  };
  auto release_backing_buffers = [&field1_buffers, &field3_buffers]() {
    ClearAndShrink(field1_buffers);
    ClearAndShrink(field3_buffers);
  };
  return IngestSplitNonCompleteWire(
      std::move(non_complete_wire), std::move(complete_event_slices),
      std::move(async_event_slices), release_backing_buffers,
      release_slice_buffer, release_async_slice_buffer, timeline,
      visible_range_from_url, details_out);
}

bool DataProvider::ProcessStreamedTraceEvents(
    const xprof::TraceDataResponse& response,
    absl::Span<const absl::string_view> complete_event_slices,
    absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    absl::FunctionRef<void(size_t)> release_slice_buffer) {
  return ProcessProtoTraceEventsInternal(
      response, CopyInternedStrings(response), complete_event_slices,
      ProtoIngestOptions{.use_wire_complete_series = true,
                         .async_events_already_paired = true},
      release_input_buffers, timeline, visible_range_from_url,
      release_slice_buffer);
}

bool DataProvider::ProcessProtoTraceEventsInternal(
    const xprof::TraceDataResponse& response,
    std::vector<std::string> interned_strings,
    absl::Span<const absl::string_view> complete_event_slices,
    ProtoIngestOptions options, absl::FunctionRef<void()> release_input_buffers,
    Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    absl::FunctionRef<void(size_t)> release_slice_buffer,
    absl::FunctionRef<void()> release_response_metadata,
    absl::Span<const absl::string_view> async_event_slices,
    absl::FunctionRef<void(size_t)> release_async_slice_buffer) {
  if (visible_range_from_url.has_value() &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    release_response_metadata();
    release_input_buffers();
    timeline.set_is_incremental_loading(false);
    return true;
  }
  const bool mpmd_pipeline_view = ExtractMpmdDetailFlag(response);
  const std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan =
      ResolveFullTimespan(response, /*explicit_timespan=*/std::nullopt);
  const bool metadata_processes_empty = response.metadata().processes().empty();
  const uint32_t interned_strings_count =
      static_cast<uint32_t>(interned_strings.size());

  TraceInformation<ProtoEventRef> trace_info;
  InitProtoTraceInfo(response, mpmd_pipeline_view, std::move(interned_strings),
                     /*async_pids=*/{}, trace_info);
  const InternedStringLookup get_interned_string{&trace_info};

  ProtoAsyncEventsByPidName async_events_by_pid_name;
  std::vector<OpenProtoAsyncEvent> unclosed_async_events;
  uint64_t max_async_end_ps = 0;
  if (!ExtractProtoAsyncEvents(
          response, async_event_slices, release_async_slice_buffer,
          options.async_events_already_paired, interned_strings_count,
          get_interned_string, trace_info, async_events_by_pid_name,
          unclosed_async_events, max_async_end_ps)) {
    return false;
  }

  std::vector<uint8_t> slice_released(complete_event_slices.size(), 0);
  const auto release_slice_once = [&](size_t idx) {
    if (slice_released[idx] == 0) {
      slice_released[idx] = 1;
      release_slice_buffer(idx);
    }
  };
  ProtoCompleteIndexResult indexed;
  if (!IndexProtoCompleteSeries(response, complete_event_slices,
                                options.use_wire_complete_series,
                                !unclosed_async_events.empty(),
                                release_slice_once, known_threads_, indexed)) {
    return false;
  }

  incremental_state_.reset();
  timeline.set_initial_auto_visible_range(std::nullopt);
  was_compacted_ = false;
  last_load_was_refetch_ = false;

  timeline.set_mpmd_pipeline_view_enabled(mpmd_pipeline_view);
  known_async_processes_ = trace_info.async_processes_by_events;

  std::vector<CounterEvent> counter_events;
  ProtoCountersByPidName counters_by_pid_name;
  const uint64_t max_counter_end_ps = ExtractProtoCounterEvents(
      response, get_interned_string, known_counters_, counter_events);
  IndexCountersByPidName(counter_events, counters_by_pid_name);

  FinalizeUnclosedProtoAsyncEvents(
      response, max_async_end_ps, max_counter_end_ps,
      indexed.max_complete_end_ps, unclosed_async_events,
      async_events_by_pid_name);

  for (const auto& [pid, tracks_by_name] : async_events_by_pid_name) {
    for (const auto& [name, track_data] : tracks_by_name) {
      known_async_tracks_[pid].insert(name);
      indexed.total_packed_events += track_data.events.size();
    }
  }

  if (metadata_processes_empty && indexed.complete_series_by_pid_tid.empty() &&
      async_events_by_pid_name.empty() && counter_events.empty() &&
      !HasKnownTracks()) {
    release_input_buffers();
    ClearTimelineForEmptyTrace(timeline);
    if (visible_range_from_url.has_value() || full_timespan.has_value()) {
      UpdateTimelineTimeRanges(timeline, TimeBounds{}, HasKnownTracks(),
                               visible_range_from_url, full_timespan);
    }
    return true;
  }

  const ExpandedStateMap expanded_states =
      GetRestoredExpandedStates(timeline.timeline_data().groups);
  if (!visible_range_from_url.has_value() &&
      !timeline.stash_full_overview_on_next_update()) {
    timeline.ClearSavedFullOverview();
  }
  timeline.ReleaseTimelineEntriesPreservingState();

  const uint64_t min_observed_start_ps = ComputeProtoMinObservedStartPs(
      response.has_full_timespan_start_ps(), response.full_timespan_start_ps(),
      options.use_wire_complete_series, indexed.wire_complete_series,
      indexed.complete_series_by_pid_tid, async_events_by_pid_name,
      unclosed_async_events, counter_events);
  std::vector<OpenProtoAsyncEvent>().swap(unclosed_async_events);

  if (options.use_wire_complete_series) {
    release_response_metadata();
  }

  RowPagePool row_page_pool;
  std::vector<std::unique_ptr<StagedPackedTrack>> owned_staged_async;
  StagedAsyncByPidName staged_async_by_pid_name;
  StagePairedAsyncTracksIntoRowBuffers(
      min_observed_start_ps, async_events_by_pid_name, row_page_pool,
      owned_staged_async, staged_async_by_pid_name);

  PackedTimelineBuildState build = CreatePackedTimelineBuildState(
      interned_strings_count, min_observed_start_ps,
      indexed.total_packed_events, /*is_initial_incremental_load=*/false,
      expanded_states, timeline.observed_track_levels(), known_threads_,
      known_counters_, known_async_tracks_, trace_info);
  const std::vector<ProcessId> sorted_pids = GetSortedProcessIds<ProtoEventRef>(
      trace_info, known_threads_, known_counters_, known_async_tracks_);

  for (const ProcessId pid : sorted_pids) {
    EmitProcessGroupProto(build, pid, indexed, staged_async_by_pid_name,
                          async_events_by_pid_name, counters_by_pid_name,
                          counter_events, row_page_pool, release_slice_once);
  }

  counters_by_pid_name.clear();
  std::vector<CounterEvent>().swap(counter_events);
  row_page_pool.Clear();
  staged_async_by_pid_name.clear();
  std::vector<std::unique_ptr<StagedPackedTrack>>().swap(owned_staged_async);
  async_events_by_pid_name.clear();
  indexed.complete_series_by_pid_tid.clear();
  std::vector<WireSeriesView>().swap(indexed.wire_complete_series);
  release_input_buffers();

  FinalizeProtoFlowLinesAndTables(build, timeline.GetPalette(),
                                  present_flow_categories_);
  SyncMetadataFromProtoTraceInfo(trace_info);

  FinalizeTimelineUpdate(timeline, std::move(build.data), build.bounds,
                         visible_range_from_url, full_timespan);
  return true;
}

bool DataProvider::ProcessPrepackedTraceEventsInternal(
    const xprof::TraceDataResponse& response,
    std::vector<std::string> interned_strings,
    absl::Span<StagedPackedTrack* const> staged_complete_tracks,
    absl::Span<StagedPackedTrack* const> staged_async_tracks,
    absl::Span<const ProcessId> async_pids,
    std::vector<CounterEvent> owned_counters,
    absl::Span<const CounterEvent> borrowed_counters,
    absl::FunctionRef<void()> release_header_metadata,
    absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>> explicit_full_timespan,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    PrepackedCommitMode commit_mode) {
  const bool snapshot_only =
      (commit_mode == PrepackedCommitMode::kProgressiveSnapshot);
  const bool has_visible_range_from_url =
      HasVisibleRangeFromUrl(visible_range_from_url);
  if (!snapshot_only && has_visible_range_from_url &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    for (StagedPackedTrack* staged : staged_complete_tracks) {
      if (staged != nullptr) staged->Release(/*page_pool=*/nullptr);
    }
    for (StagedPackedTrack* staged : staged_async_tracks) {
      if (staged != nullptr) staged->Release(/*page_pool=*/nullptr);
    }
    release_header_metadata();
    release_input_buffers();
    timeline.set_is_incremental_loading(false);
    return false;
  }
  if (!snapshot_only && incremental_state_ == nullptr) {
    timeline.set_initial_auto_visible_range(std::nullopt);
    was_compacted_ = false;
    last_load_was_refetch_ = false;
  }
  const bool mpmd_pipeline_view = ExtractMpmdDetailFlag(response);
  const std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan =
      ResolveFullTimespan(response, explicit_full_timespan);
  const std::optional<uint64_t> response_full_timespan_start_ps =
      response.has_full_timespan_start_ps()
          ? std::make_optional(response.full_timespan_start_ps())
          : std::nullopt;
  const bool metadata_processes_empty = response.metadata().processes().empty();

  const uint32_t interned_strings_count =
      static_cast<uint32_t>(interned_strings.size());

  TraceInformation<ProtoEventRef> trace_info;
  InitProtoTraceInfo(response, mpmd_pipeline_view, std::move(interned_strings),
                     async_pids, trace_info);
  const InternedStringLookup get_interned_string{&trace_info};

  PrepackedInputState input;
  PopulatePrepackedMetadataAndCounters(
      response, snapshot_only, interned_strings_count, get_interned_string,
      staged_complete_tracks, staged_async_tracks, std::move(owned_counters),
      borrowed_counters, release_header_metadata, trace_info, known_threads_,
      known_counters_, known_async_tracks_, input);

  timeline.set_mpmd_pipeline_view_enabled(mpmd_pipeline_view);
  known_async_processes_ = trace_info.async_processes_by_events;

  const bool no_counters =
      snapshot_only ? borrowed_counters.empty() : input.counter_events.empty();
  if (metadata_processes_empty && input.staged_by_pid_tid.empty() &&
      input.staged_async_by_pid_name.empty() &&
      input.async_events_by_pid_name.empty() && no_counters &&
      !HasKnownTracks()) {
    if (snapshot_only) return false;
    release_input_buffers();
    ClearTimelineForEmptyTrace(timeline);
    if (incremental_state_ != nullptr) {
      incremental_state_->ResetForEmptyTrace();
      incremental_state_->is_finishing = true;
      last_load_was_refetch_ = false;
      incremental_state_->MergeRanges(full_timespan, visible_range_from_url);
      if (incremental_state_->full_timespan.has_value() ||
          incremental_state_->visible_range_from_url.has_value()) {
        incremental_state_->UpdateTimeRanges(timeline, TimeBounds{},
                                             HasKnownTracks());
      }
    } else if (visible_range_from_url.has_value() ||
               full_timespan.has_value()) {
      UpdateTimelineTimeRanges(timeline, TimeBounds{}, HasKnownTracks(),
                               visible_range_from_url, full_timespan);
    }
    return true;
  }

  ExpandedStateMap expanded_states;
  if (incremental_state_ != nullptr) {
    incremental_state_->MergeUserExpandedStates(
        timeline.timeline_data().groups);
    expanded_states = incremental_state_->base_expanded_states;
  } else {
    expanded_states =
        GetRestoredExpandedStates(timeline.timeline_data().groups);
  }

  const bool was_initial_overview_load =
      (timeline.visible_range() == TimeRange::Zero() &&
       !visible_range_from_url.has_value());

  if (!snapshot_only && !has_visible_range_from_url &&
      !timeline.stash_full_overview_on_next_update()) {
    timeline.ClearSavedFullOverview();
  }

  const absl::Span<const CounterEvent> all_counters =
      snapshot_only ? borrowed_counters
                    : absl::MakeConstSpan(input.counter_events);
  const PrepackedTimeOriginEstimate origin_est =
      ComputePrepackedTimeOriginAndEstimate(
          response_full_timespan_start_ps, full_timespan,
          input.staged_by_pid_tid, input.staged_async_by_pid_name,
          input.async_events_by_pid_name, all_counters);

  const bool is_initial_incremental_load =
      incremental_state_ != nullptr && !incremental_state_->is_refetch;
  const ColorPalette& palette = timeline.GetPalette();

  // Sync incoming metadata before UpdateTimelineData so synchronous
  // listeners (selection, zoom, minimap, redraw) see up-to-date metadata.
  SyncMetadataFromProtoTraceInfo(trace_info);

  TimeBounds build_bounds;
  size_t emitted_events = 0;
  timeline.UpdateTimelineData([&]() -> FlameChartTimelineData {
    PackedTimelineBuildState build = CreatePackedTimelineBuildState(
        interned_strings_count, origin_est.min_observed_start_ps,
        origin_est.total_packed_events, is_initial_incremental_load,
        expanded_states, timeline.observed_track_levels(), known_threads_,
        known_counters_, known_async_tracks_, trace_info);
    const std::vector<ProcessId> sorted_pids =
        GetSortedProcessIds<ProtoEventRef>(
            trace_info, known_threads_, known_counters_, known_async_tracks_);

    for (const ProcessId pid : sorted_pids) {
      SpliceProcessGroupPrepacked(build, pid, snapshot_only, all_counters,
                                  input);
    }
    ReleaseStagedPrepackedBuffers(snapshot_only, input, release_input_buffers);

    FinalizeProtoFlowLinesAndTables(build, palette, present_flow_categories_);
    internal::PrepareTimelineDataForCommit(build.data);
    build_bounds = build.bounds;
    emitted_events = build.data.total_events();
    return std::move(build.data);
  });

  if (incremental_state_ != nullptr) {
    if (!snapshot_only) {
      incremental_state_->is_finishing = true;
    }
    incremental_state_->MergeRanges(full_timespan, visible_range_from_url);
    incremental_state_->total_ingested_events = emitted_events;
    incremental_state_->RecordFlush(timeline, *this, build_bounds,
                                    emitted_events, process_names_.size());
  } else {
    FinalizeCommittedTimelineRanges(timeline, build_bounds,
                                    visible_range_from_url, full_timespan,
                                    was_initial_overview_load);
  }
  return true;
}

void DataProvider::ProcessPrepackedStreamedTraceEvents(
    const xprof::TraceDataResponse& response,
    std::vector<std::string> interned_strings,
    absl::Span<StagedPackedTrack* const> staged_complete_tracks,
    absl::Span<StagedPackedTrack* const> staged_async_tracks,
    absl::Span<const ProcessId> async_pids,
    std::vector<CounterEvent> prepacked_counters,
    absl::FunctionRef<void()> release_header_metadata,
    absl::FunctionRef<void()> release_input_buffers, Timeline& timeline,
    std::optional<std::pair<Milliseconds, Milliseconds>>
        visible_range_from_url) {
  (void)ProcessPrepackedTraceEventsInternal(
      response, std::move(interned_strings), staged_complete_tracks,
      staged_async_tracks, async_pids, std::move(prepacked_counters),
      /*borrowed_counters=*/{}, release_header_metadata, release_input_buffers,
      timeline, /*explicit_full_timespan=*/std::nullopt, visible_range_from_url,
      PrepackedCommitMode::kFinalSplice);
}

bool DataProvider::PublishPackedProgressiveSnapshot(
    const xprof::TraceDataResponse& response,
    absl::Span<const std::string> interned_strings,
    absl::Span<StagedPackedTrack* const> staged_complete_tracks,
    absl::Span<StagedPackedTrack* const> staged_async_tracks,
    absl::Span<const ProcessId> async_pids,
    absl::Span<const CounterEvent> staged_counters,
    std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    Timeline& timeline) {
  const bool has_visible_range_from_url =
      HasVisibleRangeFromUrl(visible_range_from_url);
  if (has_visible_range_from_url &&
      timeline.ShouldIgnoreStaleFilteredRefetch()) {
    timeline.set_is_incremental_loading(false);
    return false;
  }
  if (!incremental_state_) {
    BeginIncrementalLoad(timeline);
  }
  IncrementalState& state = *incremental_state_;
  state.MergeRanges(full_timespan, visible_range_from_url);

  if (state.IsDeferredByAnimationOrLargeFlushCooldown(timeline, Now())) {
    state.has_unflushed_updates = true;
    return false;
  }

  std::vector<std::string> interned_strings_copy(interned_strings.begin(),
                                                 interned_strings.end());
  return ProcessPrepackedTraceEventsInternal(
      response, std::move(interned_strings_copy), staged_complete_tracks,
      staged_async_tracks, async_pids, /*owned_counters=*/{}, staged_counters,
      /*release_header_metadata=*/[] {}, /*release_input_buffers=*/[] {},
      timeline, full_timespan, visible_range_from_url,
      PrepackedCommitMode::kProgressiveSnapshot);
}

namespace internal {

namespace {

AsyncTrackLevels ConvertAsyncTrackLevelsForTesting(
    const absl::flat_hash_map<
        ProcessId, absl::flat_hash_map<std::string, FlowLevelRangeForTesting>>&
        async_track_levels) {
  AsyncTrackLevels async_levels;
  for (const auto& [pid, tracks] : async_track_levels) {
    absl::btree_map<std::string, ThreadLevelInfo>& dst = async_levels[pid];
    for (const auto& [name, range] : tracks) {
      dst.try_emplace(name, ThreadLevelInfo{.start_level = range.start_level,
                                            .end_level = range.end_level});
    }
  }
  return async_levels;
}

}  // namespace

void GenerateProtoFlowLinesForTesting(
    const TraceInformation<ProtoEventRef>& trace_info,
    const absl::btree_map<std::pair<ProcessId, ThreadId>,
                          FlowLevelRangeForTesting>& thread_levels,
    const absl::flat_hash_map<
        ProcessId, absl::flat_hash_map<std::string, FlowLevelRangeForTesting>>&
        async_track_levels,
    absl::Span<const int> top_5_flow_categories, FlameChartTimelineData& data,
    TimeBounds& bounds, const ColorPalette& palette) {
  absl::btree_map<std::pair<ProcessId, ThreadId>, ThreadLevelInfo> levels;
  for (const auto& [key, range] : thread_levels) {
    levels.try_emplace(key, ThreadLevelInfo{.start_level = range.start_level,
                                            .end_level = range.end_level});
  }
  const AsyncTrackLevels async_levels =
      ConvertAsyncTrackLevelsForTesting(async_track_levels);
  GenerateProtoFlowLines(trace_info, levels, async_levels,
                         top_5_flow_categories, data, bounds, palette);
}

int GetProtoEventFlameChartLevelForTesting(
    const FlowEndpoint& e, FlowLevelRangeForTesting level_range,
    const absl::flat_hash_map<
        ProcessId, absl::flat_hash_map<std::string, FlowLevelRangeForTesting>>&
        async_track_levels,
    const FlameChartTimelineData& data) {
  const AsyncTrackLevels async_levels =
      ConvertAsyncTrackLevelsForTesting(async_track_levels);
  return GetEventFlameChartLevel(
      e,
      ThreadLevelInfo{.start_level = level_range.start_level,
                      .end_level = level_range.end_level},
      async_levels, data);
}

bool SplitCompressedWireWithLimitForTesting(absl::string_view compressed_data,
                                            size_t max_decompressed_bytes,
                                            size_t chunk_size,
                                            size_t max_slice_count) {
  std::vector<OwnedWireSliceBuffer> field1_buffers;
  std::vector<OwnedWireSliceBuffer> field3_buffers;
  std::string non_complete_wire;
  return StreamSplitCompressedTraceDataResponse(
      compressed_data, max_decompressed_bytes, chunk_size,
      max_slice_count > 0 ? max_slice_count
                          : IncrementalWireSplitter::kMaxWireSlices,
      non_complete_wire, field1_buffers, field3_buffers);
}

}  // namespace internal

}  // namespace traceviewer
