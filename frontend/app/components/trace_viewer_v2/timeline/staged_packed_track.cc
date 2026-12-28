#include "frontend/app/components/trace_viewer_v2/timeline/staged_packed_track.h"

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
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/numeric/bits.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/context_types.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/proto_event_ref.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

constexpr size_t kFlowPageShift = 14;
constexpr size_t kFlowPageMask = (size_t{1} << kFlowPageShift) - 1;
constexpr uint32_t kMaxNarrowLocalNames = 65535u;
constexpr uint32_t kMaxPooledEpochNameId = 1u << 20;
constexpr uint32_t kMaxRowPageCapacity = 16384u;

uint32_t* PageStartLo(RowBuffer::Page& p) {
  return reinterpret_cast<uint32_t*>(p.slab.get());
}
const uint32_t* PageStartLo(const RowBuffer::Page& p) {
  return reinterpret_cast<const uint32_t*>(p.slab.get());
}
uint32_t* PageDurInline(RowBuffer::Page& p) {
  return reinterpret_cast<uint32_t*>(p.slab.get() +
                                     static_cast<size_t>(p.capacity) * 4);
}
const uint32_t* PageDurInline(const RowBuffer::Page& p) {
  return reinterpret_cast<const uint32_t*>(p.slab.get() +
                                           static_cast<size_t>(p.capacity) * 4);
}
uint16_t* PageStartHi(RowBuffer::Page& p) {
  return reinterpret_cast<uint16_t*>(p.slab.get() +
                                     static_cast<size_t>(p.capacity) * 8);
}
const uint16_t* PageStartHi(const RowBuffer::Page& p) {
  return reinterpret_cast<const uint16_t*>(p.slab.get() +
                                           static_cast<size_t>(p.capacity) * 8);
}
uint16_t* PageNameU16(RowBuffer::Page& p) {
  return reinterpret_cast<uint16_t*>(p.slab.get() +
                                     static_cast<size_t>(p.capacity) * 10);
}
const uint16_t* PageNameU16(const RowBuffer::Page& p) {
  return reinterpret_cast<const uint16_t*>(
      p.slab.get() + static_cast<size_t>(p.capacity) * 10);
}

template <typename Container>
void ReleaseContainer(Container& container) {
  Container().swap(container);
}

template <typename... Containers>
void TrimCapacities(Containers&... containers) {
  // NOMUTANTS(SBR): Memory-trimming hint for WASM heap footprint; no
  // observable functional change.
  (containers.shrink_to_fit(), ...);
}

template <typename EntryT>
absl::Span<const EntryT> SlicePageOverflows(const std::vector<EntryT>& entries,
                                            size_t& cursor, uint32_t end_pos) {
  const size_t begin = cursor;
  while (cursor < entries.size() && entries[cursor].index < end_pos) {
    ++cursor;
  }
  return absl::Span<const EntryT>(entries.data() + begin, cursor - begin);
}

std::optional<size_t> GetPoolBinIndex(uint32_t capacity) {
  switch (capacity) {
    case 64:
      return 0;
    case 256:
      return 1;
    case 1024:
      return 2;
    case 4096:
      return 3;
    case 16384:
      return 4;
    default:
      return std::nullopt;
  }
}

struct RowMergeCursor {
  size_t page_idx = 0;
  uint32_t in_page_idx = 0;
  uint32_t row_pos = 0;
  size_t start_ov_idx = 0;
  size_t dur_ov_idx = 0;
  uint64_t start_ps = 0;
  uint64_t dur_ps = 0;
  uint32_t name_ref = 0;
};

bool AdvanceRowMergeCursor(const RowBuffer& row, bool use_wide,
                           absl::Span<const uint32_t> local_names,
                           RowMergeCursor& cur) {
  while (cur.page_idx < row.pages.size() &&
         cur.in_page_idx >= row.pages[cur.page_idx].count) {
    ++cur.page_idx;
    cur.in_page_idx = 0;
  }
  if (cur.page_idx >= row.pages.size()) return false;

  const RowBuffer::Page& page = row.pages[cur.page_idx];
  const uint32_t slot = cur.in_page_idx++;
  ++cur.row_pos;

  // Escape sentinels in `RowBuffer` have a 1:1 sorted correspondence with
  // `start_overflow` / `dur_overflow` entries.
  uint64_t rel_start = (static_cast<uint64_t>(PageStartHi(page)[slot]) << 32) |
                       PageStartLo(page)[slot];
  if (ABSL_PREDICT_FALSE(rel_start == PackedUint48Column::kEscapeSentinel)) {
    rel_start = row.start_overflow[cur.start_ov_idx++].rel_ps;
  }
  cur.start_ps = page.origin_ps + rel_start;

  uint64_t dur_ps = PageDurInline(page)[slot];
  if (ABSL_PREDICT_FALSE(dur_ps == EscapeCodedPsColumn::kEscapeSentinel)) {
    dur_ps = row.dur_overflow[cur.dur_ov_idx++].duration_ps;
  }
  cur.dur_ps = dur_ps;

  if (ABSL_PREDICT_FALSE(use_wide)) {
    cur.name_ref = page.wide_names[slot];
  } else {
    cur.name_ref = local_names[PageNameU16(page)[slot]];
  }
  return true;
}

bool TrackEventComesBefore(const TrackEvent& a, const TrackEvent& b) {
  return std::tie(a.ts_ps, b.dur_ps) < std::tie(b.ts_ps, a.dur_ps);
}

// Sorts `events` like `absl::c_stable_sort(events, TrackEventComesBefore)`,
// in O(N log R) when it is made of R sorted runs ending at `run_ends`, by
// merging adjacent runs (ties keep the earlier run first).
void StableSortRuns(std::vector<TrackEvent>& events,
                    std::vector<size_t> run_ends) {
  DCHECK_EQ(run_ends.empty() ? 0 : run_ends.back(), events.size());
  size_t run_begin = 0;
  for (const size_t run_end : run_ends) {
    if (!std::is_sorted(events.begin() + run_begin, events.begin() + run_end,
                        TrackEventComesBefore)) {
      absl::c_stable_sort(events, TrackEventComesBefore);
      return;
    }
    run_begin = run_end;
  }
  // A single sorted run needs no merge buffer.
  if (run_ends.size() <= 1) return;
  std::vector<TrackEvent> merged(events.size());
  while (run_ends.size() > 1) {
    size_t merged_runs = 0;
    size_t begin = 0;
    for (size_t i = 0; i < run_ends.size(); i += 2) {
      const size_t mid = run_ends[i];
      const size_t end = i + 1 < run_ends.size() ? run_ends[i + 1] : mid;
      std::merge(events.begin() + begin, events.begin() + mid,
                 events.begin() + mid, events.begin() + end,
                 merged.begin() + begin, TrackEventComesBefore);
      run_ends[merged_runs++] = end;
      begin = end;
    }
    run_ends.resize(merged_runs);
    events.swap(merged);
  }
}

template <typename RunT, typename ValueT>
ValueT LookupRunValue(absl::Span<const RunT> runs, size_t& run_idx,
                      uint32_t row_pos, ValueT default_value,
                      ValueT RunT::* value_field) {
  while (run_idx < runs.size() && runs[run_idx].end <= row_pos) {
    ++run_idx;
  }
  if (run_idx < runs.size() && row_pos >= runs[run_idx].begin) {
    return runs[run_idx].*value_field;
  }
  return default_value;
}

uint32_t InternIntervalTable(
    absl::Span<const ModuleInterval> intervals,
    std::vector<std::vector<ModuleInterval>>& table_list) {
  if (!table_list.empty() &&
      absl::MakeConstSpan(table_list.back()) == intervals) {
    return static_cast<uint32_t>(table_list.size() - 1);
  }
  const uint32_t index = static_cast<uint32_t>(table_list.size());
  table_list.emplace_back(intervals.begin(), intervals.end());
  return index;
}

void ReleaseRowSparseBuffers(RowBuffer& row) {
  // NOMUTANTS(SBR): Early peak-memory release during Splice before final
  // Release(); no observable functional change.
  row.group_ids.release();
  // NOMUTANTS(SBR): Early peak-memory release during Splice.
  row.hlo_ops.release();
  // NOMUTANTS(SBR): Early peak-memory release during Splice.
  row.hlo_modules.release();
  // NOMUTANTS(SBR): Early peak-memory release during Splice.
  ReleaseContainer(row.uids);
  // NOMUTANTS(SBR): Early peak-memory release during Splice.
  ReleaseContainer(row.flows);
}

void RebuildRowMinTree(absl::Span<const uint64_t> row_end_times_ps,
                       std::vector<uint64_t>& row_tree, size_t& row_tree_base) {
  const size_t base = absl::bit_ceil(row_end_times_ps.size());
  row_tree_base = base;
  row_tree.assign(base << 1, std::numeric_limits<uint64_t>::max());
  for (size_t i = 0; i < row_end_times_ps.size(); ++i) {
    row_tree[base + i] = row_end_times_ps[i];
  }
  for (size_t node = base - 1;; --node) {
    // NOMUTANTS(ROR): Root slot row_tree[1] is never read by
    // SelectOrInsertRowEndTime().
    if (node <= 1) break;
    row_tree[node] = std::min(row_tree[node << 1], row_tree[(node << 1) + 1]);
  }
}

void UpdateRowMinTreeLeaf(size_t row_idx, uint64_t end_ps,
                          std::vector<uint64_t>& row_tree,
                          size_t row_tree_base) {
  size_t node = row_tree_base + row_idx;
  row_tree[node] = end_ps;
  for (node >>= 1;; node >>= 1) {
    // NOMUTANTS(ROR): Root slot row_tree[1] is never read by
    // SelectOrInsertRowEndTime().
    if (node <= 1) break;
    row_tree[node] = std::min(row_tree[node << 1], row_tree[(node << 1) + 1]);
  }
}

// Selects the lowest row in `[start_row, UINT16_MAX)` whose end timestamp is
// `<= start_ps` (or appends a new row), updating both `row_end_times_ps` and
// the min-segment tree. Requires `start_row <= row_end_times_ps.size()`.
// Returns -1 without mutating state if level capacity would be exceeded.
int SelectOrInsertRowEndTime(
    uint64_t start_ps, uint64_t end_ps, size_t start_row,
    absl::InlinedVector<uint64_t, 16>& row_end_times_ps,
    std::vector<uint64_t>& row_tree, size_t& row_tree_base) {
  constexpr size_t kMaxRows = static_cast<size_t>(kMaxTimelineLevels);

  if (ABSL_PREDICT_TRUE(row_end_times_ps.size() <= 8)) {
    for (size_t row = start_row; row < row_end_times_ps.size(); ++row) {
      if (row_end_times_ps[row] <= start_ps) {
        row_end_times_ps[row] = end_ps;
        return static_cast<int>(row);
      }
    }
    const int new_row = static_cast<int>(row_end_times_ps.size());
    row_end_times_ps.push_back(end_ps);
    // NOMUTANTS(ROR): Linear-vs-min-tree crossover threshold; both paths select
    // the identical lowest available row.
    const bool should_init_tree = row_end_times_ps.size() > 8;
    if (ABSL_PREDICT_FALSE(should_init_tree)) {
      RebuildRowMinTree(row_end_times_ps, row_tree, row_tree_base);
    }
    return new_row;
  }

  if (start_row < row_end_times_ps.size()) {
    size_t node = row_tree_base + start_row;
    size_t candidate = 0;
    if (row_tree[node] <= start_ps) {
      candidate = node;
    } else {
      for (;;) {
        // NOMUTANTS(ROR): At node == 1, `(node & 1U) == 0` is false and
        // `node >>= 1` terminates the loop on the next iteration.
        if (node <= 1) break;
        if ((node & 1U) == 0 && row_tree[node + 1] <= start_ps) {
          candidate = node + 1;
          break;
        }
        node >>= 1;
      }
    }
    if (candidate != 0) {
      while (candidate < row_tree_base) {
        const size_t left = candidate << 1;
        candidate = (row_tree[left] <= start_ps) ? left : (left + 1);
      }
      // Unused leaves hold UINT64_MAX (and `start_ps == UINT64_MAX` matches
      // `start_row` directly above), so `row < row_end_times_ps.size()`.
      const size_t row = candidate - row_tree_base;
      row_end_times_ps[row] = end_ps;
      UpdateRowMinTreeLeaf(row, end_ps, row_tree, row_tree_base);
      return static_cast<int>(row);
    }
  }

  const size_t new_row = row_end_times_ps.size();
  if (ABSL_PREDICT_FALSE(new_row >= kMaxRows)) return -1;
  row_end_times_ps.push_back(end_ps);
  // NOMUTANTS(ROR): Rebuilding the tree one row early at `size == base` yields
  // identical row placement.
  const bool needs_rebuild = row_end_times_ps.size() > row_tree_base;
  if (ABSL_PREDICT_FALSE(needs_rebuild)) {
    RebuildRowMinTree(row_end_times_ps, row_tree, row_tree_base);
  } else {
    UpdateRowMinTreeLeaf(new_row, end_ps, row_tree, row_tree_base);
  }
  return static_cast<int>(new_row);
}

void MergeRowLevelStats(FlameChartTimelineData& data, size_t level,
                        uint64_t min_start_ps, uint64_t max_end_ps,
                        uint64_t max_dur_ps, uint32_t count) {
  FlameChartTimelineData::LevelStats& dst = data.level_stats[level];
  if (dst.count == 0) {
    dst = {.min_start_ps = min_start_ps,
           .max_end_ps = max_end_ps,
           .max_dur_ps = max_dur_ps,
           .count = count,
           .non_overlapping = true};
  } else {
    dst.non_overlapping =
        dst.non_overlapping && (min_start_ps >= dst.max_end_ps);
    dst.min_start_ps = std::min(dst.min_start_ps, min_start_ps);
    dst.max_end_ps = std::max(dst.max_end_ps, max_end_ps);
    dst.max_dur_ps = std::max(dst.max_dur_ps, max_dur_ps);
    dst.count += count;
  }
}

void AppendFlowEndpoint(
    const RowBuffer::RowFlow& flow_entry, uint32_t event_index, ProcessId pid,
    ThreadId tid, TraceInformation<ProtoEventRef>& trace_info,
    absl::btree_map<int, int>* absl_nullable flow_category_counts) {
  trace_info.flow_events_by_id.Append(
      flow_entry.flow_id,
      FlowEndpoint{
          .pid = pid,
          .tid = tid,
          .ts = static_cast<double>(flow_entry.start_ps) / 1e6,
          .event_index = event_index,
          .category =
              static_cast<tsl::profiler::ContextType>(flow_entry.flow_category),
      });
  if (flow_category_counts != nullptr) {
    ++(*flow_category_counts)[flow_entry.flow_category];
  }
}

void AppendRowUidsAndFlows(
    const RowBuffer& row, size_t row_global_base, ProcessId pid, ThreadId tid,
    FlameChartTimelineData& data, TraceInformation<ProtoEventRef>& trace_info,
    absl::btree_map<int, int>* absl_nullable flow_category_counts) {
  for (const auto& [row_local_idx, uid] : row.uids) {
    data.non_zero_uids_by_event_index.Append(
        static_cast<uint32_t>(row_global_base + row_local_idx), uid);
  }
  for (const RowBuffer::RowFlow& flow_entry : row.flows) {
    const size_t new_idx = row_global_base + flow_entry.row_local_idx;
    data.flow_ids_by_event_index[static_cast<int>(new_idx)] =
        flow_entry.flow_id;
    if (flow_entry.flow_category >= 0) {
      AppendFlowEndpoint(flow_entry, static_cast<uint32_t>(new_idx), pid, tid,
                         trace_info, flow_category_counts);
    }
  }
}

void AppendPackedHloTrackRule(absl::string_view thread_name, size_t entry_begin,
                              size_t entry_end,
                              absl::Span<const ModuleInterval> module_intervals,
                              absl::Span<const ModuleInterval> op_intervals,
                              uint32_t default_module_index,
                              FlameChartTimelineData& data) {
  const bool is_xla_ops = (thread_name == kXlaOps);
  const bool is_source = (thread_name == "Source code");
  const bool is_util = (thread_name == kComputeUtilization ||
                        thread_name == kDataMotionLayersUtilization);
  const bool use_mod_iv =
      (is_xla_ops || is_source || is_util) && !module_intervals.empty();
  const bool use_op_iv = is_source && !op_intervals.empty();

  if (!is_xla_ops && !use_mod_iv && !use_op_iv && default_module_index == 0) {
    return;
  }

  const uint32_t mod_iv_idx =
      use_mod_iv
          ? InternIntervalTable(module_intervals, data.hlo_module_intervals)
          : std::numeric_limits<uint32_t>::max();
  const uint32_t op_iv_idx =
      use_op_iv ? InternIntervalTable(op_intervals, data.hlo_op_intervals)
                : std::numeric_limits<uint32_t>::max();

  if (!data.hlo_track_rules.empty()) {
    FlameChartTimelineData::HloTrackRule& back = data.hlo_track_rules.back();
    // `module_intervals_index` / `op_intervals_index` use UINT32_MAX iff the
    // corresponding `use_*_intervals` flag is false.
    if (back.end_entry == entry_begin &&
        back.default_module_index == default_module_index &&
        back.module_intervals_index == mod_iv_idx &&
        back.op_intervals_index == op_iv_idx && back.is_xla_ops == is_xla_ops) {
      back.end_entry = entry_end;
      return;
    }
  }
  data.hlo_track_rules.push_back({
      .begin_entry = entry_begin,
      .end_entry = entry_end,
      .default_module_index = default_module_index,
      .module_intervals_index = mod_iv_idx,
      .op_intervals_index = op_iv_idx,
      .is_xla_ops = is_xla_ops,
      .use_module_intervals = use_mod_iv,
      .use_op_intervals = use_op_iv,
  });
}

enum class RowEmitMode : uint8_t {
  kSnapshot,
  kSplice,
};

// Emits all pages of `row` into `data` (handling origin_ps rebase, direct
// memcpy, delta-add overflow promotion, and optional narrow->wide expansion).
// When `mode == RowEmitMode::kSplice`, releases each page slab as soon as it is
// emitted and clears `row`'s page/overflow storage.
void EmitRowBufferIntoTimelineData(RowBuffer& row, RowEmitMode mode,
                                   NameWidth source_width,
                                   absl::Span<const uint32_t> local_names,
                                   NameWidth target_width,
                                   FlameChartTimelineData& data,
                                   RowPagePool* absl_nullable page_pool) {
  const bool source_is_wide = (source_width == NameWidth::kWide32);
  const bool target_is_wide = (target_width == NameWidth::kWide32);
  const bool destructive = (mode == RowEmitMode::kSplice);
  uint32_t row_pos = 0;
  size_t start_ov_cursor = 0;
  size_t dur_ov_cursor = 0;

  // NOMUTANTS(AOR): Stack staging buffer size hint; any positive chunk size
  // yields identical output.
  constexpr size_t kChunk = 1024;
  uint32_t lo_buf[kChunk];
  uint16_t hi_buf[kChunk];
  uint32_t wide_buf[kChunk];

  for (RowBuffer::Page& page : row.pages) {
    const uint32_t count = page.count;
    const absl::Span<const PackedUint48Column::OverflowEntry> page_start_ov =
        SlicePageOverflows(row.start_overflow, start_ov_cursor,
                           row_pos + count);
    const absl::Span<const EscapeCodedPsColumn::OverflowEntry> page_dur_ov =
        SlicePageOverflows(row.dur_overflow, dur_ov_cursor, row_pos + count);

    // NOMUTANTS(ROR): `page.origin_ps == data.time_origin_ps` rebases by 0
    // (a no-op).
    const bool needs_rebase = page.origin_ps < data.time_origin_ps;
    if (ABSL_PREDICT_FALSE(needs_rebase)) {
      if (!data.packed_start_ps_.empty()) {
        data.packed_start_ps_.Rebase(data.time_origin_ps - page.origin_ps);
      }
      data.time_origin_ps = page.origin_ps;
    }

    if (ABSL_PREDICT_TRUE(page.origin_ps == data.time_origin_ps)) {
      data.packed_start_ps_.AppendSpanInline(
          absl::Span<const uint32_t>(PageStartLo(page), count),
          absl::Span<const uint16_t>(PageStartHi(page), count), page_start_ov,
          row_pos);
    } else {
      const uint64_t delta_ps = page.origin_ps - data.time_origin_ps;
      const uint32_t* const lo_src = PageStartLo(page);
      const uint16_t* const hi_src = PageStartHi(page);
      std::vector<PackedUint48Column::OverflowEntry> promoted_ov;
      size_t ov_idx = 0;
      for (uint32_t pos = 0; pos < count;) {
        const uint32_t take =
            static_cast<uint32_t>(std::min<size_t>(kChunk, count - pos));
        const uint32_t global_base =
            static_cast<uint32_t>(data.packed_start_ps_.size());
        promoted_ov.clear();
        for (uint32_t i = 0; i < take; ++i) {
          const uint32_t page_i = pos + i;
          uint64_t orig_rel =
              (static_cast<uint64_t>(hi_src[page_i]) << 32) | lo_src[page_i];
          if (ABSL_PREDICT_FALSE(orig_rel ==
                                 PackedUint48Column::kEscapeSentinel)) {
            orig_rel = page_start_ov[ov_idx++].rel_ps;
          }
          const uint64_t new_rel = orig_rel + delta_ps;
          if (ABSL_PREDICT_FALSE(new_rel >=
                                 PackedUint48Column::kEscapeSentinel)) {
            lo_buf[i] = 0xFFFFFFFFU;
            hi_buf[i] = 0xFFFFU;
            promoted_ov.push_back(
                {.index = global_base + i, .rel_ps = new_rel});
          } else {
            lo_buf[i] = static_cast<uint32_t>(new_rel & 0xFFFFFFFFU);
            hi_buf[i] = static_cast<uint16_t>(new_rel >> 32);
          }
        }
        data.packed_start_ps_.AppendSpanRawWithPrebuiltOverflow(
            absl::Span<const uint32_t>(lo_buf, take),
            absl::Span<const uint16_t>(hi_buf, take), promoted_ov);
        pos += take;
      }
    }

    data.packed_total_ps_.AppendSpanInline(
        absl::Span<const uint32_t>(PageDurInline(page), count), page_dur_ov,
        row_pos);

    if (ABSL_PREDICT_FALSE(target_is_wide)) {
      if (source_is_wide) {
        data.compact_name_u32_.AppendSpan(
            absl::Span<const uint32_t>(page.wide_names.get(), count));
        if (destructive) page.wide_names.reset();
      } else {
        const uint16_t* const narrow = PageNameU16(page);
        for (uint32_t pos = 0; pos < count;) {
          const uint32_t take =
              static_cast<uint32_t>(std::min<size_t>(kChunk, count - pos));
          for (uint32_t i = 0; i < take; ++i) {
            wide_buf[i] = local_names[narrow[pos + i]];
          }
          data.compact_name_u32_.AppendSpan(
              absl::Span<const uint32_t>(wide_buf, take));
          pos += take;
        }
      }
    } else {
      data.compact_name_u16_.AppendSpan(
          absl::Span<const uint16_t>(PageNameU16(page), count));
    }

    if (destructive) {
      if (page_pool != nullptr) {
        page_pool->Release(std::move(page.slab), page.capacity);
      } else {
        // NOMUTANTS(SBR): Early peak-memory release during streaming splice;
        // `Release()` frees all remaining pages immediately after the row loop.
        page.slab.reset();
      }
    }
    row_pos += count;
  }

  if (destructive) {
    // NOMUTANTS(SBR): Early peak-memory release per row; `Release()` destroys
    // `rows_` immediately after the row loop.
    ReleaseContainer(row.pages);
    // NOMUTANTS(SBR): Early peak-memory release per row; no functional change.
    ReleaseContainer(row.start_overflow);
    // NOMUTANTS(SBR): Early peak-memory release per row; no functional change.
    ReleaseContainer(row.dur_overflow);
  }
}

uint32_t RemapCachedRef(
    uint32_t raw_ref, std::vector<uint32_t>& cache, TableInterner& interner,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) {
  if (raw_ref >= cache.size()) return 0;
  uint32_t& cached = cache[raw_ref];
  if (cached == std::numeric_limits<uint32_t>::max()) {
    cached = interner.Intern(get_interned_string(raw_ref));
  }
  return cached;
}

}  // namespace

TableInterner::TableInterner() { pool_.push_back(""); }

void TableInterner::SetInitialPool(std::vector<std::string> initial_pool) {
  if (!initial_pool.empty()) {
    pool_ = std::move(initial_pool);
    map_initialized_ = false;
  }
}

uint32_t TableInterner::Intern(absl::string_view str) {
  // NOMUTANTS(SBR): Fast path for empty string; RebuildMap also maps "" to 0.
  if (str.empty()) return 0;
  if (!map_initialized_) {
    // NOMUTANTS(SBR): Lazily marks lookup map initialized; rebuilding on every
    // call returns identical indices.
    map_initialized_ = true;
    RebuildMap();
  }
  if (const absl::flat_hash_map<absl::string_view, uint32_t>::const_iterator
          it = map_.find(str);
      it != map_.end()) {
    return it->second;
  }
  const uint32_t index = static_cast<uint32_t>(pool_.size());
  const bool will_realloc = (pool_.size() == pool_.capacity());
  pool_.emplace_back(str);
  if (will_realloc) {
    RebuildMap();
  } else {
    map_.try_emplace(pool_.back(), index);
  }
  return index;
}

std::vector<std::string> TableInterner::TakePool() {
  std::vector<std::string> out = std::move(pool_);
  pool_ = {""};
  // NOMUTANTS(SBR): Releases hash-table memory immediately; RebuildMap()
  // clears map_ before the next read when map_initialized_ is false.
  map_.clear();
  // NOMUTANTS(SBR): Restores map_/pool_ invariant so RebuildMap() maps "" to 0
  // after TakePool(); Intern("") fast path also returns 0.
  map_initialized_ = false;
  return out;
}

void TableInterner::RebuildMap() {
  map_.clear();
  // NOMUTANTS(SBR): Preallocation capacity hint; functional behavior is
  // unchanged without reserve.
  map_.reserve(pool_.size());
  for (uint32_t i = 0; i < pool_.size(); ++i) {
    map_.try_emplace(pool_[i], i);
  }
}

bool FlatFlowEndpointMap::RecordLess(const Record& a, const Record& b) {
  const uint32_t a_seq = a.category_and_seq & 0x00FFFFFFU;
  const uint32_t b_seq = b.category_and_seq & 0x00FFFFFFU;
  return std::tie(a.flow_id, a.ts, a.pid, a.tid, a.event_index, a_seq) <
         std::tie(b.flow_id, b.ts, b.pid, b.tid, b.event_index, b_seq);
}

void FlatFlowEndpointMap::Append(uint64_t flow_id,
                                 const FlowEndpoint& endpoint) {
  const uint32_t category_bits = static_cast<uint32_t>(static_cast<uint8_t>(
                                     static_cast<int8_t>(endpoint.category)))
                                 << 24;
  const uint32_t seq_bits = next_seq_++ & 0x00FFFFFFU;
  pages_sorted_ = false;
  records_.push_back({
      .flow_id = flow_id,
      .pid = endpoint.pid,
      .tid = endpoint.tid,
      .ts = endpoint.ts,
      .event_index = endpoint.event_index,
      .category_and_seq = category_bits | seq_bits,
  });
}

void FlatFlowEndpointMap::SortForFinalize() {
  // NOMUTANTS(SBR): Memory-trimming hint after finalize; non-binding per the
  // C++ standard.
  records_.shrink_to_fit();
  const size_t num_pages = records_.num_pages();
  for (size_t page_idx = 0; page_idx < num_pages; ++page_idx) {
    absl::Span<Record> page = absl::MakeSpan(records_.MutablePageData(page_idx),
                                             records_.PageCount(page_idx));
    absl::c_sort(page, RecordLess);
  }
  pages_sorted_ = true;
}

void FlatFlowEndpointMap::ForEachGroup(
    absl::FunctionRef<void(uint64_t, const GroupView&)> visitor) const {
  if (records_.num_pages() == 1) {
    const absl::Span<const Record> page(records_.PageData(0),
                                        records_.PageCount(0));
    for (const Record* it = page.begin(); it != page.end();) {
      const uint64_t flow_id = it->flow_id;
      const Record* const run_end = std::find_if(
          it + 1, page.end(),
          [flow_id](const Record& rec) { return rec.flow_id != flow_id; });
      visitor(flow_id, GroupView(absl::MakeConstSpan(it, run_end - it)));
      it = run_end;
    }
    return;
  }

  absl::InlinedVector<Record, 8> group_records;
  if (!pages_sorted_) {
    const size_t total = records_.size();
    for (size_t i = 0; i < total;) {
      const uint64_t flow_id = records_[i].flow_id;
      size_t j = i + 1;
      while (j < total && records_[j].flow_id == flow_id) ++j;
      // NOMUTANTS(AOR): Zero-copy single-page fast-path check; false negatives
      // fall back to the bit-identical copy path below.
      const size_t start_page = i >> kFlowPageShift;
      // NOMUTANTS(AOR): Zero-copy single-page fast-path check; false negatives
      // fall back to the bit-identical copy path below.
      const size_t end_page = (j - 1) >> kFlowPageShift;
      if (start_page == end_page) {
        visitor(
            flow_id,
            GroupView(absl::MakeConstSpan(
                records_.PageData(start_page) + (i & kFlowPageMask), j - i)));
      } else {
        group_records.clear();
        for (size_t k = i; k < j; ++k) group_records.push_back(records_[k]);
        visitor(flow_id, GroupView(absl::MakeConstSpan(group_records)));
      }
      i = j;
    }
    return;
  }

  struct PageCursor {
    const Record* cur;
    const Record* end;
  };
  const size_t num_pages = records_.num_pages();
  std::vector<PageCursor> heap;
  // NOMUTANTS(SBR): Preallocation hint; no functional effect.
  heap.reserve(num_pages);
  for (size_t page_idx = 0; page_idx < num_pages; ++page_idx) {
    const Record* const data = records_.PageData(page_idx);
    heap.push_back({data, data + records_.PageCount(page_idx)});
  }
  const auto heap_cmp = [](const PageCursor& a, const PageCursor& b) {
    return RecordLess(*b.cur, *a.cur);
  };
  absl::c_make_heap(heap, heap_cmp);

  while (!heap.empty()) {
    const uint64_t flow_id = heap.front().cur->flow_id;
    group_records.clear();
    do {
      absl::c_pop_heap(heap, heap_cmp);
      PageCursor& top = heap.back();
      group_records.push_back(*top.cur++);
      if (top.cur < top.end) {
        absl::c_push_heap(heap, heap_cmp);
      } else {
        heap.pop_back();
      }
    } while (!heap.empty() && heap.front().cur->flow_id == flow_id);
    visitor(flow_id, GroupView(absl::MakeConstSpan(group_records)));
  }
}

FlatFlowEndpointMap::GroupCounts FlatFlowEndpointMap::CountMultiEndpointGroups()
    const {
  GroupCounts counts;
  ForEachGroup([&counts](uint64_t /*flow_id*/, const GroupView& group) {
    if (group.size() >= 2) {
      counts.segments += group.size() - 1;
      ++counts.multi_endpoint_groups;
    }
  });
  return counts;
}

std::vector<FlowEndpoint> FlatFlowEndpointMap::FindEndpoints(
    uint64_t flow_id) const {
  absl::InlinedVector<Record, 8> matched;
  const size_t num_pages = records_.num_pages();
  for (size_t page_idx = 0; page_idx < num_pages; ++page_idx) {
    const absl::Span<const Record> page(records_.PageData(page_idx),
                                        records_.PageCount(page_idx));
    if (pages_sorted_) {
      const Record* it = absl::c_lower_bound(
          page, flow_id,
          [](const Record& rec, uint64_t id) { return rec.flow_id < id; });
      while (it != page.end() && it->flow_id == flow_id) {
        matched.push_back(*it++);
      }
    } else {
      for (const Record& rec : page) {
        if (rec.flow_id == flow_id) matched.push_back(rec);
      }
    }
  }
  if (pages_sorted_) {
    absl::c_sort(matched, RecordLess);
  }
  std::vector<FlowEndpoint> endpoints;
  // NOMUTANTS(SBR): Preallocation hint for lookup result vector.
  endpoints.reserve(matched.size());
  for (const Record& rec : matched) {
    endpoints.push_back(rec.ToEndpoint());
  }
  return endpoints;
}

std::vector<ModuleInterval> BuildDisjointModuleSegments(
    std::vector<ModuleInterval> raw_intervals) {
  const auto cmp = [](const ModuleInterval& a, const ModuleInterval& b) {
    return std::tie(a.start, b.end) < std::tie(b.start, a.end);
  };
  if (!absl::c_is_sorted(raw_intervals, cmp)) {
    absl::c_stable_sort(raw_intervals, cmp);
  }
  size_t write_idx = 0;
  Microseconds max_covered_end = -std::numeric_limits<Microseconds>::infinity();
  for (const ModuleInterval& interval : raw_intervals) {
    if (interval.end <= interval.start || interval.end <= max_covered_end) {
      continue;
    }
    raw_intervals[write_idx++] = {
        .start = std::max(interval.start, max_covered_end),
        .end = interval.end,
        .module_index = interval.module_index,
    };
    max_covered_end = interval.end;
  }
  raw_intervals.resize(write_idx);
  // NOMUTANTS(SBR): Memory-trimming hint for WASM heap footprint; no observable
  // functional change.
  raw_intervals.shrink_to_fit();
  return raw_intervals;
}

std::unique_ptr<uint8_t[]> RowPagePool::Acquire(uint32_t capacity) {
  const size_t slab_bytes =
      static_cast<size_t>(capacity) * RowBuffer::Page::kBytesPerEvent;
  if (const std::optional<size_t> bin_idx = GetPoolBinIndex(capacity);
      bin_idx.has_value() && !pools_[*bin_idx].empty()) {
    std::unique_ptr<uint8_t[]> ptr = std::move(pools_[*bin_idx].back());
    pools_[*bin_idx].pop_back();
    pooled_bytes_ -= slab_bytes;
    return ptr;
  }
  return absl::make_unique_for_overwrite<uint8_t[]>(slab_bytes);
}

void RowPagePool::Release(std::unique_ptr<uint8_t[]> slab, uint32_t capacity) {
  if (slab == nullptr) return;
  const std::optional<size_t> bin_idx = GetPoolBinIndex(capacity);
  if (!bin_idx.has_value()) return;
  std::vector<std::unique_ptr<uint8_t[]>>& bin = pools_[*bin_idx];
  if (capacity == kMaxRowPageCapacity && bin.size() >= kMax16384Slabs) return;
  const size_t slab_bytes =
      static_cast<size_t>(capacity) * RowBuffer::Page::kBytesPerEvent;
  // NOMUTANTS(ROR): Every pooled slab is 0 mod 3 bytes (capacity * 12) while
  // kMaxPooledBytes (4 MiB) is 1 mod 3, so exact equality is impossible.
  if (pooled_bytes_ + slab_bytes > kMaxPooledBytes) return;
  bin.push_back(std::move(slab));
  pooled_bytes_ += slab_bytes;
}

uint64_t RowPagePool::NextTrackEpoch() { return ++track_epoch_; }

void RowPagePool::EnsureNameEpochCapacity(size_t count) {
  // NOMUTANTS(ROR): Growing when size == count only pre-allocates extra
  // capacity; newly added entries remain zero-initialized.
  const bool needs_grow = seen_epoch_.size() < count;
  if (needs_grow) {
    const size_t new_size = std::max(seen_epoch_.size() * 2, count);
    seen_epoch_.resize(new_size, 0);
    global_to_local_.resize(new_size, 0);
  }
}

void RowPagePool::Clear() {
  for (std::vector<std::unique_ptr<uint8_t[]>>& bin : pools_) {
    ReleaseContainer(bin);
  }
  ReleaseContainer(seen_epoch_);
  ReleaseContainer(global_to_local_);
  track_epoch_ = 0;
  pooled_bytes_ = 0;
}

void RowBuffer::PushEvent(uint64_t start_ps, uint64_t dur_ps,
                          uint16_t local_name_u16, uint32_t wide_name_u32,
                          NameWidth name_width, uint64_t current_origin_ps,
                          RowPagePool* absl_nullable pool) {
  const bool use_wide = (name_width == NameWidth::kWide32);
  min_start_ps = std::min(min_start_ps, start_ps);
  max_end_ps = std::max(max_end_ps, start_ps + dur_ps);
  max_dur_ps = std::max(max_dur_ps, dur_ps);
  if (pages.empty() || pages.back().count == pages.back().capacity ||
      ABSL_PREDICT_FALSE(start_ps < pages.back().origin_ps)) {
    const uint32_t capacity = next_page_capacity;
    next_page_capacity =
        std::min<uint32_t>(kMaxRowPageCapacity, next_page_capacity * 4);
    std::unique_ptr<uint8_t[]> slab =
        pool != nullptr
            ? pool->Acquire(capacity)
            : absl::make_unique_for_overwrite<uint8_t[]>(
                  static_cast<size_t>(capacity) * Page::kBytesPerEvent);
    std::unique_ptr<uint32_t[]> wide_buf =
        use_wide ? absl::make_unique_for_overwrite<uint32_t[]>(capacity)
                 : nullptr;
    pages.push_back({.slab = std::move(slab),
                     .wide_names = std::move(wide_buf),
                     .origin_ps = std::min(current_origin_ps, start_ps),
                     .capacity = capacity,
                     .count = 0});
  }

  Page& page = pages.back();
  const uint32_t slot = page.count++;
  const uint32_t row_idx = static_cast<uint32_t>(total_count++);
  const uint64_t rel_start_ps = start_ps - page.origin_ps;

  if (ABSL_PREDICT_FALSE(rel_start_ps >= PackedUint48Column::kEscapeSentinel)) {
    PageStartLo(page)[slot] = 0xFFFFFFFFU;
    PageStartHi(page)[slot] = 0xFFFFU;
    start_overflow.push_back({.index = row_idx, .rel_ps = rel_start_ps});
  } else {
    PageStartLo(page)[slot] = static_cast<uint32_t>(rel_start_ps & 0xFFFFFFFFU);
    PageStartHi(page)[slot] = static_cast<uint16_t>(rel_start_ps >> 32);
  }

  if (ABSL_PREDICT_FALSE(dur_ps >= EscapeCodedPsColumn::kEscapeSentinel)) {
    PageDurInline(page)[slot] = EscapeCodedPsColumn::kEscapeSentinel;
    dur_overflow.push_back({.index = row_idx, .duration_ps = dur_ps});
  } else {
    PageDurInline(page)[slot] = static_cast<uint32_t>(dur_ps);
  }

  if (ABSL_PREDICT_FALSE(use_wide)) {
    page.wide_names[slot] = wide_name_u32;
  } else {
    PageNameU16(page)[slot] = local_name_u16;
  }
}

void RowBuffer::PromoteToWide(absl::Span<const uint32_t> local_names) {
  for (Page& page : pages) {
    if (page.wide_names != nullptr) continue;
    page.wide_names =
        absl::make_unique_for_overwrite<uint32_t[]>(page.capacity);
    absl::c_transform(absl::MakeConstSpan(PageNameU16(page), page.count),
                      page.wide_names.get(), [local_names](uint16_t loc_id) {
                        return loc_id < local_names.size() ? local_names[loc_id]
                                                           : 0u;
                      });
  }
}

void RowBuffer::CompactTailPage(RowPagePool* absl_nullable pool) {
  if (pages.empty()) return;
  Page& tail = pages.back();
  if (tail.count >= tail.capacity) return;
  const uint32_t exact_cap = tail.count;
  Page compact{
      .slab = absl::make_unique_for_overwrite<uint8_t[]>(
          static_cast<size_t>(exact_cap) * Page::kBytesPerEvent),
      .wide_names = tail.wide_names != nullptr
                        ? absl::make_unique_for_overwrite<uint32_t[]>(exact_cap)
                        : nullptr,
      .origin_ps = tail.origin_ps,
      .capacity = exact_cap,
      .count = exact_cap,
  };
  std::memcpy(PageStartLo(compact), PageStartLo(tail),
              static_cast<size_t>(exact_cap) * sizeof(uint32_t));
  std::memcpy(PageDurInline(compact), PageDurInline(tail),
              static_cast<size_t>(exact_cap) * sizeof(uint32_t));
  std::memcpy(PageStartHi(compact), PageStartHi(tail),
              static_cast<size_t>(exact_cap) * sizeof(uint16_t));
  std::memcpy(PageNameU16(compact), PageNameU16(tail),
              static_cast<size_t>(exact_cap) * sizeof(uint16_t));
  if (tail.wide_names != nullptr) {
    std::memcpy(compact.wide_names.get(), tail.wide_names.get(),
                static_cast<size_t>(exact_cap) * sizeof(uint32_t));
  }
  if (pool != nullptr) {
    pool->Release(std::move(tail.slab), tail.capacity);
  }
  tail = std::move(compact);
}

void RowBuffer::ReleasePages(RowPagePool* absl_nullable pool) {
  if (pool != nullptr) {
    for (Page& page : pages) {
      pool->Release(std::move(page.slab), page.capacity);
    }
  }
  ReleaseContainer(pages);
  ReleaseContainer(start_overflow);
  ReleaseContainer(dur_overflow);
  total_count = 0;
  next_page_capacity = 64;
  min_start_ps = std::numeric_limits<uint64_t>::max();
  max_end_ps = 0;
  max_dur_ps = 0;
}

void StagedPackedTrack::PushOrderedEvent(const TrackEvent& event,
                                         uint64_t current_origin_ps,
                                         RowPagePool* absl_nullable page_pool) {
  DCHECK(!sealed_);
  RecordAsyncFlow(event);
  min_start_ps_ = std::min(min_start_ps_, event.ts_ps);
  max_end_ps_ = std::max(max_end_ps_, event.ts_ps + event.dur_ps);
  if (ABSL_PREDICT_FALSE(!unordered_events_.empty())) {
    unordered_events_.push_back(event);
    return;
  }
  if (ABSL_PREDICT_TRUE(!tie_buffer_.empty())) {
    const uint64_t tie_ts = tie_buffer_.front().ts_ps;
    if (ABSL_PREDICT_TRUE(event.ts_ps > tie_ts)) {
      if (ABSL_PREDICT_TRUE(tie_buffer_.size() == 1)) {
        PackAndRecordOrdered(tie_buffer_[0], current_origin_ps, page_pool);
        tie_buffer_[0] = event;
        return;
      }
      FlushTieBuffer(current_origin_ps, page_pool);
    } else if (event.ts_ps == tie_ts) {
      if (ABSL_PREDICT_FALSE(IsOutOfOrder(event))) {
        unordered_events_.push_back(event);
        return;
      }
      // NOMUTANTS(ROR): Stable-sorting equal durations preserves order
      // identically.
      const bool needs_tie_sort = event.dur_ps > tie_buffer_.back().dur_ps;
      if (needs_tie_sort) {
        tie_needs_sort_ = true;
      }
      tie_buffer_.push_back(event);
      return;
    } else {
      unordered_events_.push_back(event);
      return;
    }
  } else if (ABSL_PREDICT_FALSE(IsOutOfOrder(event))) {
    unordered_events_.push_back(event);
    return;
  }
  tie_buffer_.push_back(event);
}

void StagedPackedTrack::PushStreamedEvent(
    const TrackEvent& event, StreamedEventPhase phase,
    uint64_t current_origin_ps, RowPagePool* absl_nullable page_pool) {
  DCHECK(!sealed_);
  if (ABSL_PREDICT_FALSE(phase == StreamedEventPhase::kDurationCancel)) {
    // A cancel is never laid out: it only removes the span it matches. One
    // matching no span is expected when the span's begin piece was deduped
    // away upstream. The tie buffer is left alone, since flushing it here
    // would make a later event tied with it spill.
    CancelSpan(event);
    return;
  }
  if (ABSL_PREDICT_FALSE(!tie_buffer_.empty())) {
    FlushTieBuffer(current_origin_ps, page_pool);
  }
  if (ABSL_PREDICT_FALSE(phase != StreamedEventPhase::kComplete) &&
      TryExtendOrCloseOpenSpan(event, phase)) {
    return;
  }
  RecordAsyncFlow(event);
  if (ABSL_PREDICT_FALSE(IsOutOfOrder(event))) {
    SpillUnordered(event);
    if (phase == StreamedEventPhase::kDurationBegin) {
      open_spilled_spans_.push_back({.start_ps = event.ts_ps,
                                     .name_id = event.name_index,
                                     .index = unordered_events_.size() - 1});
    }
    return;
  }

  const size_t before_total = total_events_;
  PackAndRecordOrdered(event, current_origin_ps, page_pool);

  if (phase == StreamedEventPhase::kDurationBegin &&
      total_events_ > before_total) {
    ActiveParent& active_parent = parent_stack_.back();
    const uint16_t rel_row = active_parent.rel_row;
    const RowBuffer& row = rows_[rel_row];
    const uint32_t page_idx = static_cast<uint32_t>(row.pages.size() - 1);
    const uint32_t slot_idx = row.pages[page_idx].count - 1;
    active_parent.end_ps = std::numeric_limits<uint64_t>::max();
    open_spans_.push_back({
        .rel_row = rel_row,
        .page_idx = page_idx,
        .slot_idx = slot_idx,
        .row_local_idx = active_parent.row_local_idx,
        .name_id = event.name_index,
        .start_ps = event.ts_ps,
        .current_end_ps = event.ts_ps + event.dur_ps,
    });
  }
}

void StagedPackedTrack::PackEvents(absl::Span<TrackEvent> events,
                                   EventOrder order, uint64_t current_origin_ps,
                                   RowPagePool* absl_nullable page_pool) {
  DCHECK(!sealed_);
  if (events.empty()) return;
  if (ABSL_PREDICT_FALSE(!tie_buffer_.empty())) {
    FlushTieBuffer(current_origin_ps, page_pool);
  }
  if (track_kind_ == TrackKind::kAsync) {
    for (const TrackEvent& event : events) {
      RecordAsyncFlow(event);
    }
  }
  // NOMUTANTS(LCR): kPreSorted callers pass already-sorted events; checking
  // c_is_sorted yields identical order.
  const bool needs_sort = order == EventOrder::kUnsorted &&
                          !absl::c_is_sorted(events, TrackEventComesBefore);
  if (needs_sort) {
    absl::c_stable_sort(events, TrackEventComesBefore);
  }
  for (const TrackEvent& event : events) {
    PackAndRecordOrdered(event, current_origin_ps, page_pool);
  }
}

void StagedPackedTrack::Seal(uint64_t current_origin_ps,
                             RowPagePool* absl_nullable page_pool) {
  // NOMUTANTS(SBR): Idempotent early-exit guard; re-running Seal() on
  // already-sealed empty buffers is a no-op.
  if (sealed_) return;
  sealed_ = true;
  FlushTieBuffer(current_origin_ps, page_pool);
  // NOMUTANTS(SBR): Releases transient buffer for WASM heap footprint.
  ReleaseContainer(tie_buffer_);
  // Spans still open never got a real end, so they are dropped.
  for (size_t i = open_spans_.size(); i > 0; --i) {
    RemoveOpenSpan(i - 1);
  }
  removed_spans_ += open_spilled_spans_.size();
  removed_spilled_spans_.insert(removed_spilled_spans_.end(),
                                open_spilled_spans_.begin(),
                                open_spilled_spans_.end());
  ReleaseContainer(open_spilled_spans_);
  // NOMUTANTS(SBR): Releases transient buffer for WASM heap footprint.
  ReleaseContainer(open_spans_);

  // Repack once to take the removed spans out, which also returns their self
  // time to their parents and moves the events they enclosed up.
  if (ABSL_PREDICT_FALSE(!unordered_events_.empty() ||
                         !removed_slots_.empty())) {
    const std::vector<TrackEvent> all_events =
        CollectSortedTrackEvents(/*include_tie_buffer=*/false);
    ReleaseContainer(removed_slots_);
    ReleaseContainer(removed_spilled_spans_);
    ReleaseContainer(unordered_events_);
    ResetPackedRows(page_pool);

    for (const TrackEvent& event : all_events) {
      PackSingleSortedEvent(event, current_origin_ps, page_pool);
    }
  }

  while (!parent_stack_.empty()) {
    const ActiveParent& parent = parent_stack_.back();
    if (parent.child_dur_sum_ps > 0) {
      rows_[parent.rel_row].self_times.AppendPs(parent.row_local_idx,
                                                parent.SelfTimePs());
    }
    parent_stack_.pop_back();
  }
  // NOMUTANTS(SBR): Releases transient buffers for WASM heap footprint.
  ReleaseContainer(parent_stack_);
  // NOMUTANTS(SBR): Releases transient buffers for WASM heap footprint.
  ReleaseContainer(row_end_times_ps_);
  // NOMUTANTS(SBR): Releases transient buffers for WASM heap footprint.
  ReleaseContainer(row_tree_);
  // NOMUTANTS(SBR): Resets scratch state matching cleared row_tree_.
  row_tree_base_ = 0;
  // NOMUTANTS(SBR): Resets transient pool binding after sealing.
  active_pool_ = nullptr;
  // NOMUTANTS(SBR): Releases transient map for WASM heap footprint.
  ReleaseContainer(global_to_local_);
  // NOMUTANTS(SBR): Memory-trimming hints for WASM heap footprint; no
  // observable functional change.
  TrimCapacities(local_names_, async_flows_);

  for (RowBuffer& row : rows_) {
    row.CompactTailPage(page_pool);
    // NOMUTANTS(SBR): Memory-trimming hints for WASM heap footprint; no
    // observable functional change.
    TrimCapacities(row.start_overflow, row.dur_overflow, row.group_ids,
                   row.hlo_ops, row.hlo_modules, row.self_times, row.uids,
                   row.flows);
  }
}

void StagedPackedTrack::Release(RowPagePool* absl_nullable page_pool) {
  ResetPackedRows(page_pool);
  // NOMUTANTS(SBR): Frees capacity of already-cleared rows_ vector.
  ReleaseContainer(rows_);
  ReleaseContainer(tie_buffer_);
  ReleaseContainer(open_spans_);
  ReleaseContainer(unordered_events_);
  ReleaseContainer(open_spilled_spans_);
  ReleaseContainer(removed_slots_);
  ReleaseContainer(removed_spilled_spans_);
  removed_spans_ = 0;
  // NOMUTANTS(SBR): Frees capacity of already-cleared parent_stack_.
  ReleaseContainer(parent_stack_);
  // NOMUTANTS(SBR): Frees capacity of already-cleared row_end_times_ps_.
  ReleaseContainer(row_end_times_ps_);
  // NOMUTANTS(SBR): Frees capacity of already-cleared row_tree_.
  ReleaseContainer(row_tree_);
  // NOMUTANTS(SBR): Frees capacity of already-cleared local_names_.
  ReleaseContainer(local_names_);
  // NOMUTANTS(SBR): Frees capacity of already-cleared global_to_local_.
  ReleaseContainer(global_to_local_);
  ReleaseContainer(async_flows_);
  async_ordinal_ = 0;
  dropped_level_cap_events_ = 0;
  // NOMUTANTS(SBR): Fast-path flag; running c_stable_sort on a non-increasing
  // tie buffer is a no-op.
  tie_needs_sort_ = false;
  sealed_ = false;
}

void StagedPackedTrack::SnapshotIntoTimelineData(
    const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) {
  CommitIntoTimelineData(CommitMode::kSnapshot, context, get_interned_string);
}

void StagedPackedTrack::SpliceIntoTimelineData(
    const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) {
  CommitIntoTimelineData(CommitMode::kSplice, context, get_interned_string);
}

void StagedPackedTrack::RecordAsyncFlow(const TrackEvent& event) {
  if (ABSL_PREDICT_TRUE(track_kind_ != TrackKind::kAsync)) return;
  const uint32_t ordinal = async_ordinal_++;
  if (event.flow_id != 0 && event.flow_category >= 0) {
    async_flows_.push_back({.row_local_idx = ordinal,
                            .flow_id = event.flow_id,
                            .start_ps = event.ts_ps,
                            .flow_category = event.flow_category});
  }
}

bool StagedPackedTrack::IsOutOfOrder(const TrackEvent& event) const {
  return has_last_ordered_ts_ && (event.ts_ps < last_ordered_ts_ps_ ||
                                  (event.ts_ps == last_ordered_ts_ps_ &&
                                   event.dur_ps > last_ordered_dur_ps_));
}

void StagedPackedTrack::SpillUnordered(const TrackEvent& event) {
  unordered_events_.push_back(event);
  min_start_ps_ = std::min(min_start_ps_, event.ts_ps);
  max_end_ps_ = std::max(max_end_ps_, event.ts_ps + event.dur_ps);
}

void StagedPackedTrack::PackAndRecordOrdered(
    const TrackEvent& event, uint64_t current_origin_ps,
    RowPagePool* absl_nullable page_pool) {
  PackSingleSortedEvent(event, current_origin_ps, page_pool);
  last_ordered_ts_ps_ = event.ts_ps;
  last_ordered_dur_ps_ = event.dur_ps;
  has_last_ordered_ts_ = true;
}

StagedPackedTrack::ActiveParent* absl_nullable
StagedPackedTrack::FindActiveParent(uint16_t rel_row, uint32_t row_local_idx,
                                    size_t& idx_out) {
  for (size_t k = parent_stack_.size(); k > 0; --k) {
    ActiveParent& parent = parent_stack_[k - 1];
    if (parent.rel_row == rel_row && parent.row_local_idx == row_local_idx) {
      idx_out = k - 1;
      return &parent;
    }
  }
  return nullptr;
}

bool StagedPackedTrack::TryExtendOrCloseOpenSpan(const TrackEvent& event,
                                                 StreamedEventPhase phase) {
  for (size_t i = 0; i < open_spans_.size(); ++i) {
    OpenSpan& open_span = open_spans_[i];
    if (open_span.start_ps != event.ts_ps ||
        open_span.name_id != event.name_index) {
      continue;
    }
    const uint64_t old_dur_ps = open_span.current_end_ps - open_span.start_ps;
    const uint64_t new_dur_ps = std::max(old_dur_ps, event.dur_ps);
    const uint64_t new_end_ps = open_span.start_ps + new_dur_ps;
    const uint64_t delta_dur_ps = new_dur_ps - old_dur_ps;
    // Retired 0-duration spans released their row and are no longer on
    // `parent_stack_`, so mutating them in place risks same-row overlaps and
    // stale self-times. Remove the retired slot and return false so the
    // incoming piece lays out afresh and Seal() repacks cleanly.
    if (open_span.pin_state == OpenSpanPinState::kRetired) {
      RemoveOpenSpan(i);
      return false;
    }

    // NOMUTANTS(ROR): delta_dur_ps == 0 re-writes identical duration and max
    // bounds (no-op).
    const bool duration_grew = delta_dur_ps > 0;
    size_t parent_idx = 0;
    ActiveParent* parent = FindActiveParent(
        open_span.rel_row, open_span.row_local_idx, parent_idx);
    // An open span that now extends past a closed or unpinned enclosing parent
    // (pinned parents have `end_ps == max()`), or an unpinned open span already
    // popped from `parent_stack_` (whose row may have been reused), cannot be
    // extended in place without overlapping later spans or leaving parent
    // self-times stale. Remove the old slot and let Seal() repack cleanly.
    const bool exceeds_closed_parent =
        parent != nullptr && parent_idx > 0 &&
        new_end_ps > parent_stack_[parent_idx - 1].end_ps;
    if (duration_grew && (exceeds_closed_parent ||
                          (open_span.pin_state == OpenSpanPinState::kUnpinned &&
                           parent == nullptr))) {
      RemoveOpenSpan(i);
      return false;
    }
    // Closing an open span whose already-nested child extends past or starts
    // at/after `new_end_ps` (e.g. after a capped ancestor preview) invalidates
    // row placement and parent self-time attribution; remove it so Seal()
    // repacks cleanly.
    const bool child_escapes_close =
        phase == StreamedEventPhase::kDurationEnd &&
        (parent != nullptr ? parent->child_bounds : open_span.child_bounds)
            .EscapesClose(new_end_ps);
    if (child_escapes_close) {
      RemoveOpenSpan(i);
      return false;
    }

    if (duration_grew) {
      RowBuffer& row = rows_[open_span.rel_row];
      uint32_t& dur_slot =
          PageDurInline(row.pages[open_span.page_idx])[open_span.slot_idx];
      if (ABSL_PREDICT_FALSE(new_dur_ps >=
                             EscapeCodedPsColumn::kEscapeSentinel)) {
        const bool was_overflow =
            (dur_slot == EscapeCodedPsColumn::kEscapeSentinel);
        dur_slot = EscapeCodedPsColumn::kEscapeSentinel;
        const std::vector<EscapeCodedPsColumn::OverflowEntry>::iterator it =
            absl::c_lower_bound(row.dur_overflow, open_span.row_local_idx,
                                [](const EscapeCodedPsColumn::OverflowEntry& e,
                                   uint32_t idx) { return e.index < idx; });
        if (was_overflow) {
          it->duration_ps = new_dur_ps;
        } else {
          row.dur_overflow.insert(it, {.index = open_span.row_local_idx,
                                       .duration_ps = new_dur_ps});
        }
      } else {
        dur_slot = static_cast<uint32_t>(new_dur_ps);
      }
      row.max_end_ps = std::max(row.max_end_ps, new_end_ps);
      row.max_dur_ps = std::max(row.max_dur_ps, new_dur_ps);
      max_end_ps_ = std::max(max_end_ps_, new_end_ps);
      open_span.current_end_ps = new_end_ps;
    }

    if (parent != nullptr) {
      parent->total_ps = new_dur_ps;
      if (parent_idx > 0) {
        ActiveParent& enclosing = parent_stack_[parent_idx - 1];
        enclosing.child_dur_sum_ps += delta_dur_ps;
        enclosing.child_bounds.Record(open_span.start_ps, new_end_ps);
      }
      if (phase == StreamedEventPhase::kDurationEnd) {
        parent->end_ps = new_end_ps;
        UnpinOrRetireDeeperOpenSpans(parent_idx);
      } else if (duration_grew &&
                 parent->end_ps != std::numeric_limits<uint64_t>::max()) {
        // Keep unpinned `end_ps` and row reservation aligned when extending via
        // `kDurationBegin` while still on `parent_stack_`.
        parent->end_ps = new_end_ps;
        UpdateRowEndTime(
            open_span.rel_row,
            std::max(row_end_times_ps_[open_span.rel_row], new_end_ps));
      }
    }

    if (phase == StreamedEventPhase::kDurationEnd) {
      UpdateRowEndTime(
          open_span.rel_row,
          std::max(row_end_times_ps_[open_span.rel_row], new_end_ps));
      open_spans_.erase(open_spans_.begin() + static_cast<ptrdiff_t>(i));
    }
    return true;
  }

  return TryExtendOrCloseSpilledSpan(event, phase);
}

void StagedPackedTrack::UnpinOrRetireDeeperOpenSpans(size_t parent_idx) {
  // Unpin any deeper open spans above `parent_idx` on `parent_stack_` so
  // later events past `parent` cannot accumulate into them or transfer
  // unrelated child duration to `parent` if cancelled. Deeper 0-duration
  // open spans are retired from `parent_stack_` while staying tracked in
  // `open_spans_` for `Cancel`/`Seal`.
  for (size_t k = parent_stack_.size(); k > parent_idx + 1; --k) {
    ActiveParent& child = parent_stack_[k - 1];
    if (child.end_ps != std::numeric_limits<uint64_t>::max()) continue;
    OpenSpan* child_open = nullptr;
    for (OpenSpan& cand : open_spans_) {
      if (cand.rel_row == child.rel_row &&
          cand.row_local_idx == child.row_local_idx) {
        child_open = &cand;
        break;
      }
    }
    if (child.total_ps == 0) {
      if (child.child_dur_sum_ps > 0) {
        rows_[child.rel_row].self_times.AppendPs(child.row_local_idx,
                                                 child.SelfTimePs());
        parent_stack_[k - 2].child_dur_sum_ps += child.child_dur_sum_ps;
      }
      parent_stack_[k - 2].child_bounds.Merge(child.child_bounds);
      if (child_open != nullptr) {
        child_open->pin_state = OpenSpanPinState::kRetired;
        if (child.row_local_idx + 1 == rows_[child.rel_row].total_count) {
          UpdateRowEndTime(child.rel_row, child_open->start_ps);
        }
      }
      parent_stack_.erase(parent_stack_.begin() +
                          static_cast<ptrdiff_t>(k - 1));
    } else if (child_open != nullptr) {
      child_open->pin_state = OpenSpanPinState::kUnpinned;
      child_open->child_bounds = child.child_bounds;
      child.end_ps = child_open->current_end_ps;
      UpdateRowEndTime(
          child.rel_row,
          std::max(row_end_times_ps_[child.rel_row],
                   child_open->current_end_ps));
    }
  }
}

bool StagedPackedTrack::TryExtendOrCloseSpilledSpan(const TrackEvent& event,
                                                    StreamedEventPhase phase) {
  for (size_t k = open_spilled_spans_.size(); k > 0; --k) {
    const SpilledSpanKey& key = open_spilled_spans_[k - 1];
    if (key.start_ps != event.ts_ps || key.name_id != event.name_index) {
      continue;
    }
    TrackEvent& spilled = unordered_events_[key.index];
    spilled.dur_ps = std::max(spilled.dur_ps, event.dur_ps);
    max_end_ps_ = std::max(max_end_ps_, spilled.ts_ps + spilled.dur_ps);
    if (phase == StreamedEventPhase::kDurationEnd) {
      open_spilled_spans_.erase(open_spilled_spans_.begin() +
                                static_cast<ptrdiff_t>(k - 1));
    }
    return true;
  }
  return false;
}

void StagedPackedTrack::CancelSpan(const TrackEvent& event) {
  for (size_t i = 0; i < open_spans_.size(); ++i) {
    if (open_spans_[i].start_ps == event.ts_ps &&
        open_spans_[i].name_id == event.name_index) {
      RemoveOpenSpan(i);
      return;
    }
  }
  for (size_t i = open_spilled_spans_.size(); i > 0; --i) {
    const SpilledSpanKey key = open_spilled_spans_[i - 1];
    if (key.start_ps != event.ts_ps || key.name_id != event.name_index) {
      continue;
    }
    open_spilled_spans_.erase(open_spilled_spans_.begin() +
                              static_cast<ptrdiff_t>(i - 1));
    removed_spilled_spans_.push_back(key);
    ++removed_spans_;
    // Hide the span from module intervals until Seal() erases it.
    unordered_events_[key.index].dur_ps = 0;
    return;
  }
}

void StagedPackedTrack::RemoveOpenSpan(size_t open_span_idx) {
  const OpenSpan span = open_spans_[open_span_idx];
  open_spans_.erase(open_spans_.begin() +
                    static_cast<ptrdiff_t>(open_span_idx));

  // Hide the span from module intervals until Seal() takes it out.
  RowBuffer& row = rows_[span.rel_row];
  uint32_t& dur_slot = PageDurInline(row.pages[span.page_idx])[span.slot_idx];
  if (ABSL_PREDICT_FALSE(dur_slot == EscapeCodedPsColumn::kEscapeSentinel)) {
    const std::vector<EscapeCodedPsColumn::OverflowEntry>::iterator it =
        absl::c_lower_bound(row.dur_overflow, span.row_local_idx,
                            [](const EscapeCodedPsColumn::OverflowEntry& e,
                               uint32_t idx) { return e.index < idx; });
    DCHECK(it != row.dur_overflow.end() && it->index == span.row_local_idx);
    row.dur_overflow.erase(it);
  }
  dur_slot = 0;

  // Unpin the span: later events no longer nest under it, its parent gets its
  // self time back, and its row can be reused. The open span is the last
  // event of its row, since every event packed after it nested under it.
  size_t parent_idx = 0;
  if (const ActiveParent* span_entry =
          FindActiveParent(span.rel_row, span.row_local_idx, parent_idx);
      span_entry != nullptr) {
    if (parent_idx > 0) {
      // The removed span's children move up to the enclosing span.
      ActiveParent& enclosing = parent_stack_[parent_idx - 1];
      enclosing.child_dur_sum_ps =
          enclosing.child_dur_sum_ps -
          std::min(enclosing.child_dur_sum_ps, span_entry->total_ps) +
          span_entry->child_dur_sum_ps;
      enclosing.child_bounds.Merge(span_entry->child_bounds);
    }
    parent_stack_.erase(parent_stack_.begin() +
                        static_cast<ptrdiff_t>(parent_idx));
  }
  // Only release the row end-time when `span` is still the last event on its
  // row; a retired or previously popped span may already have later events
  // packed behind it on the same row.
  if (span.row_local_idx + 1 == row.total_count) {
    UpdateRowEndTime(span.rel_row, span.start_ps);
  }

  removed_slots_.push_back(
      {.rel_row = span.rel_row, .row_local_idx = span.row_local_idx});
  ++removed_spans_;
}

void StagedPackedTrack::ResetPackedRows(RowPagePool* absl_nullable page_pool) {
  if (page_pool != nullptr) {
    for (RowBuffer& row : rows_) {
      row.ReleasePages(page_pool);
    }
  }
  rows_.clear();
  parent_stack_.clear();
  row_end_times_ps_.clear();
  // NOMUTANTS(SBR): Overwritten by RebuildRowMinTree() before next read.
  row_tree_.clear();
  // NOMUTANTS(SBR): Overwritten by RebuildRowMinTree() before next read.
  row_tree_base_ = 0;
  use_wide_ = false;
  active_pool_ = nullptr;
  has_last_name_ = false;
  local_names_.clear();
  global_to_local_.clear();
  total_events_ = 0;
  min_start_ps_ = std::numeric_limits<uint64_t>::max();
  max_end_ps_ = 0;
  has_last_ordered_ts_ = false;
}

uint16_t StagedPackedTrack::ResolveLocalNameId(
    uint32_t name_id, RowPagePool* absl_nullable page_pool) {
  // NOMUTANTS(SBR): Single-entry name-ID cache; falling through to epoch/map
  // lookup returns the identical local ID.
  if (has_last_name_ && name_id == last_name_id_) return last_local_id_;
  uint16_t local_name_id = 0;
  if (ABSL_PREDICT_TRUE(page_pool != nullptr &&
                        name_id < kMaxPooledEpochNameId)) {
    if (ABSL_PREDICT_FALSE(active_pool_ != page_pool ||
                           active_pool_epoch_ != page_pool->current_epoch())) {
      active_pool_ = page_pool;
      active_pool_epoch_ = page_pool->NextTrackEpoch();
      for (size_t i = 0; i < local_names_.size(); ++i) {
        const uint32_t existing_id = local_names_[i];
        if (existing_id < kMaxPooledEpochNameId) {
          page_pool->EnsureNameEpochCapacity(static_cast<size_t>(existing_id) +
                                             1);
          page_pool->seen_epoch()[existing_id] = active_pool_epoch_;
          page_pool->global_to_local()[existing_id] = static_cast<uint16_t>(i);
        }
      }
    }
    page_pool->EnsureNameEpochCapacity(static_cast<size_t>(name_id) + 1);
    std::vector<uint64_t>& seen = page_pool->seen_epoch();
    std::vector<uint16_t>& global_to_local = page_pool->global_to_local();
    if (seen[name_id] == active_pool_epoch_) {
      local_name_id = global_to_local[name_id];
    } else if (ABSL_PREDICT_FALSE(local_names_.size() >=
                                  kMaxNarrowLocalNames)) {
      SwitchToWide();
      return 0;
    } else {
      local_name_id = static_cast<uint16_t>(local_names_.size());
      local_names_.push_back(name_id);
      seen[name_id] = active_pool_epoch_;
      global_to_local[name_id] = local_name_id;
    }
  } else {
    if (ABSL_PREDICT_FALSE(global_to_local_.size() != local_names_.size())) {
      // NOMUTANTS(SBR): Preallocation hint; no functional change.
      global_to_local_.reserve(local_names_.size());
      for (size_t i = 0; i < local_names_.size(); ++i) {
        global_to_local_.try_emplace(local_names_[i], static_cast<uint16_t>(i));
      }
    }
    if (const absl::flat_hash_map<uint32_t, uint16_t>::const_iterator it =
            global_to_local_.find(name_id);
        it != global_to_local_.end()) {
      local_name_id = it->second;
    } else if (ABSL_PREDICT_FALSE(local_names_.size() >=
                                  kMaxNarrowLocalNames)) {
      SwitchToWide();
      return 0;
    } else {
      local_name_id = static_cast<uint16_t>(local_names_.size());
      local_names_.push_back(name_id);
      global_to_local_.try_emplace(name_id, local_name_id);
      if (page_pool == nullptr) active_pool_ = nullptr;
    }
  }
  // NOMUTANTS(SBR): Single-entry name-ID cache update; performance only.
  has_last_name_ = true;
  // NOMUTANTS(SBR): Single-entry name-ID cache update; performance only.
  last_name_id_ = name_id;
  // NOMUTANTS(SBR): Single-entry name-ID cache update; performance only.
  last_local_id_ = local_name_id;
  return local_name_id;
}

void StagedPackedTrack::FlushTieBuffer(uint64_t current_origin_ps,
                                       RowPagePool* absl_nullable page_pool) {
  // NOMUTANTS(SBR): Fast-path early exit; sorting/iterating an empty
  // tie_buffer_ is a no-op.
  if (ABSL_PREDICT_TRUE(tie_buffer_.empty())) return;
  if (tie_needs_sort_) {
    absl::c_stable_sort(tie_buffer_,
                        [](const TrackEvent& a, const TrackEvent& b) {
                          return a.dur_ps > b.dur_ps;
                        });
  }
  for (const TrackEvent& buffered : tie_buffer_) {
    PackAndRecordOrdered(buffered, current_origin_ps, page_pool);
  }
  tie_buffer_.clear();
  // NOMUTANTS(SBR): Fast-path flag; running c_stable_sort on a non-increasing
  // tie buffer is a no-op.
  tie_needs_sort_ = false;
}

void StagedPackedTrack::UpdateRowEndTime(uint16_t rel_row, uint64_t end_ps) {
  row_end_times_ps_[rel_row] = end_ps;
  if (ABSL_PREDICT_FALSE(!row_tree_.empty())) {
    UpdateRowMinTreeLeaf(rel_row, end_ps, row_tree_, row_tree_base_);
  }
}

std::vector<StagedPackedTrack::RemovedSlot>
StagedPackedTrack::SortedRemovedSlots() const {
  std::vector<RemovedSlot> sorted(removed_slots_.begin(), removed_slots_.end());
  absl::c_sort(sorted, [](const RemovedSlot& a, const RemovedSlot& b) {
    return std::tie(a.rel_row, a.row_local_idx) <
           std::tie(b.rel_row, b.row_local_idx);
  });
  return sorted;
}

std::vector<StagedPackedTrack::RemovedSlotRange>
StagedPackedTrack::ComputeRowRemovedRanges(
    absl::Span<const RemovedSlot> sorted_removed, int row_count) {
  std::vector<RemovedSlotRange> ranges(row_count);
  size_t cursor = 0;
  for (int row_idx = 0; row_idx < row_count; ++row_idx) {
    while (cursor < sorted_removed.size() &&
           sorted_removed[cursor].rel_row < static_cast<uint16_t>(row_idx)) {
      ++cursor;
    }
    const size_t begin = cursor;
    while (cursor < sorted_removed.size() &&
           sorted_removed[cursor].rel_row == static_cast<uint16_t>(row_idx)) {
      ++cursor;
    }
    ranges[row_idx] = {.begin = begin, .end = cursor};
  }
  return ranges;
}

void StagedPackedTrack::ExtractRowsToTrackEvents(
    std::vector<TrackEvent>& out,
    std::vector<size_t>* absl_nullable row_ends) const {
  // NOMUTANTS(SBR): Vector preallocation hint; avoids reallocations without
  // altering semantics.
  out.reserve(out.size() + total_events_);
  // Removed spans are skipped, in (row, position) order.
  const std::vector<RemovedSlot> removed_slots = SortedRemovedSlots();
  size_t removed_idx = 0;
  for (size_t rel_row = 0; rel_row < rows_.size(); ++rel_row) {
    const size_t row_begin = out.size();
    const RowBuffer& row = rows_[rel_row];
    const absl::Span<const GroupIdRuns::Run> group_runs = row.group_ids.runs();
    const absl::Span<const IndexRuns::Run> op_runs = row.hlo_ops.runs();
    const absl::Span<const IndexRuns::Run> mod_runs = row.hlo_modules.runs();
    size_t group_run_idx = 0;
    size_t op_run_idx = 0;
    size_t mod_run_idx = 0;
    size_t uid_idx = 0;
    size_t flow_idx = 0;

    RowMergeCursor cursor;
    while (AdvanceRowMergeCursor(row, use_wide_, local_names_, cursor)) {
      const uint32_t row_pos = cursor.row_pos - 1;
      TrackEvent event{
          .ts_ps = cursor.start_ps,
          .dur_ps = cursor.dur_ps,
          .group_id = LookupRunValue(group_runs, group_run_idx, row_pos,
                                     int64_t{-1}, &GroupIdRuns::Run::group_id),
          .name_index = cursor.name_ref,
          .hlo_op_ref = LookupRunValue(op_runs, op_run_idx, row_pos,
                                       uint32_t{0}, &IndexRuns::Run::value),
          .hlo_module_ref = LookupRunValue(mod_runs, mod_run_idx, row_pos,
                                           uint32_t{0}, &IndexRuns::Run::value),
      };
      if (uid_idx < row.uids.size() && row.uids[uid_idx].first == row_pos) {
        event.uid = row.uids[uid_idx++].second;
      }
      if (flow_idx < row.flows.size() &&
          row.flows[flow_idx].row_local_idx == row_pos) {
        event.flow_id = row.flows[flow_idx].flow_id;
        event.flow_category = row.flows[flow_idx++].flow_category;
      }
      if (removed_idx < removed_slots.size() &&
          removed_slots[removed_idx].rel_row == rel_row &&
          removed_slots[removed_idx].row_local_idx == row_pos) {
        ++removed_idx;
        continue;
      }
      out.push_back(event);
    }
    if (row_ends != nullptr && out.size() > row_begin) {
      row_ends->push_back(out.size());
    }
  }
}

std::vector<TrackEvent> StagedPackedTrack::CollectSortedTrackEvents(
    bool include_tie_buffer) const {
  std::vector<TrackEvent> all_events;
  const size_t total = total_events();
  // NOMUTANTS(SBR): Vector preallocation hint; avoids reallocations without
  // altering semantics.
  all_events.reserve(total > removed_spilled_spans_.size()
                         ? total - removed_spilled_spans_.size()
                         : 0);
  // Each row is sorted already: merge the rows rather than sort them all.
  std::vector<size_t> run_ends;
  ExtractRowsToTrackEvents(all_events, &run_ends);
  const size_t rows_end = all_events.size();
  if (include_tie_buffer && !tie_buffer_.empty()) {
    all_events.insert(all_events.end(), tie_buffer_.begin(), tie_buffer_.end());
  }
  if (removed_spilled_spans_.empty()) {
    all_events.insert(all_events.end(), unordered_events_.begin(),
                      unordered_events_.end());
  } else {
    std::vector<uint8_t> removed_spilled(unordered_events_.size(), 0);
    for (const SpilledSpanKey& key : removed_spilled_spans_) {
      removed_spilled[key.index] = 1;
    }
    for (size_t i = 0; i < unordered_events_.size(); ++i) {
      if (!removed_spilled[i]) all_events.push_back(unordered_events_[i]);
    }
  }
  if (all_events.size() > rows_end) {
    std::stable_sort(all_events.begin() + rows_end, all_events.end(),
                     TrackEventComesBefore);
    run_ends.push_back(all_events.size());
  }
  StableSortRuns(all_events, std::move(run_ends));
  return all_events;
}

void StagedPackedTrack::PackSingleSortedEvent(
    const TrackEvent& event, uint64_t current_origin_ps,
    RowPagePool* absl_nullable page_pool) {
  const uint64_t start_ps = event.ts_ps;
  const uint64_t dur_ps = event.dur_ps;
  const uint64_t end_ps = start_ps + dur_ps;

  size_t min_row = 0;
  while (!parent_stack_.empty()) {
    const ActiveParent& parent = parent_stack_.back();
    if (start_ps < parent.end_ps && end_ps <= parent.end_ps) {
      min_row = static_cast<size_t>(parent.rel_row) + 1;
      break;
    }
    if (parent.child_dur_sum_ps > 0) {
      rows_[parent.rel_row].self_times.AppendPs(parent.row_local_idx,
                                                parent.SelfTimePs());
    }
    parent_stack_.pop_back();
  }

  const int row_idx = SelectOrInsertRowEndTime(
      start_ps, end_ps, min_row, row_end_times_ps_, row_tree_, row_tree_base_);
  if (ABSL_PREDICT_FALSE(row_idx < 0)) {
    ++dropped_level_cap_events_;
    return;
  }
  if (ABSL_PREDICT_FALSE(rows_.size() <= static_cast<size_t>(row_idx))) {
    rows_.resize(row_idx + 1);
  }
  if (!parent_stack_.empty()) {
    ActiveParent& enclosing = parent_stack_.back();
    enclosing.child_dur_sum_ps += dur_ps;
    enclosing.child_bounds.Record(start_ps, end_ps);
  }

  const uint16_t local_name_id =
      ABSL_PREDICT_TRUE(!use_wide_)
          ? ResolveLocalNameId(event.name_index, page_pool)
          : 0;

  RowBuffer& row = rows_[row_idx];
  const uint32_t row_local_idx = static_cast<uint32_t>(row.total_count);
  row.PushEvent(start_ps, dur_ps, local_name_id, event.name_index,
                use_wide_ ? NameWidth::kWide32 : NameWidth::kNarrow16,
                current_origin_ps, page_pool);

  if (event.group_id >= 0) row.group_ids.Append(row_local_idx, event.group_id);
  if (event.hlo_op_ref != 0) {
    row.hlo_ops.Append(row_local_idx, event.hlo_op_ref);
  }
  if (event.hlo_module_ref != 0) {
    row.hlo_modules.Append(row_local_idx, event.hlo_module_ref);
  }
  if (event.uid != 0) row.uids.push_back({row_local_idx, event.uid});
  if (track_kind_ == TrackKind::kSync && event.flow_id != 0) {
    row.flows.push_back({.row_local_idx = row_local_idx,
                         .flow_id = event.flow_id,
                         .start_ps = start_ps,
                         .flow_category = event.flow_category});
  }

  parent_stack_.push_back({.end_ps = end_ps,
                           .total_ps = dur_ps,
                           .child_dur_sum_ps = 0,
                           .rel_row = static_cast<uint16_t>(row_idx),
                           .row_local_idx = row_local_idx});

  min_start_ps_ = std::min(min_start_ps_, start_ps);
  max_end_ps_ = std::max(max_end_ps_, end_ps);
  ++total_events_;
}

void StagedPackedTrack::SwitchToWide() {
  use_wide_ = true;
  for (RowBuffer& row : rows_) {
    row.PromoteToWide(local_names_);
  }
  // NOMUTANTS(SBR): Releases narrow-name tables no longer read in wide mode.
  ReleaseContainer(local_names_);
  // NOMUTANTS(SBR): Releases narrow-name map no longer read in wide mode.
  ReleaseContainer(global_to_local_);
}

StagedPackedTrack::RowTimeRange
StagedPackedTrack::EmitFilteredRowIntoTimelineData(
    int row_idx, size_t level, absl::Span<const RemovedSlot> removed_in_row,
    const TrackCommitContext& context,
    absl::FunctionRef<uint32_t(uint32_t)> remap_op,
    absl::FunctionRef<uint32_t(uint32_t)> remap_module) const {
  const RowBuffer& row = rows_[row_idx];
  FlameChartTimelineData& data = *context.data;
  TraceInformation<ProtoEventRef>& trace_info = *context.trace_info;
  const bool target_use_wide = use_wide_ || (context.group == nullptr);
  const size_t row_global_base = data.total_events();

  const absl::Span<const GroupIdRuns::Run> group_runs = row.group_ids.runs();
  const absl::Span<const IndexRuns::Run> op_runs = row.hlo_ops.runs();
  const absl::Span<const IndexRuns::Run> mod_runs = row.hlo_modules.runs();
  size_t group_run_idx = 0;
  size_t op_run_idx = 0;
  size_t mod_run_idx = 0;
  size_t uid_idx = 0;
  size_t flow_idx = 0;
  size_t rem_idx = 0;
  const bool has_self_times = !row.self_times.empty();
  uint32_t active_parent_pos = std::numeric_limits<uint32_t>::max();
  uint64_t active_parent_self_ps = 0;
  for (const ActiveParent& parent : parent_stack_) {
    if (parent.rel_row == static_cast<uint16_t>(row_idx) &&
        parent.child_dur_sum_ps > 0) {
      active_parent_pos = parent.row_local_idx;
      active_parent_self_ps = parent.SelfTimePs();
      break;
    }
  }

  RowTimeRange emitted_bounds;
  uint64_t row_max_dur_ps = 0;
  uint32_t emitted_count = 0;
  size_t self_time_cursor = 0;

  RowMergeCursor cursor;
  while (AdvanceRowMergeCursor(row, use_wide_, local_names_, cursor)) {
    const uint32_t row_pos = cursor.row_pos - 1;
    while (rem_idx < removed_in_row.size() &&
           removed_in_row[rem_idx].row_local_idx < row_pos) {
      ++rem_idx;
    }
    if (rem_idx < removed_in_row.size() &&
        removed_in_row[rem_idx].row_local_idx == row_pos) {
      ++rem_idx;
      if (uid_idx < row.uids.size() && row.uids[uid_idx].first == row_pos) {
        ++uid_idx;
      }
      if (flow_idx < row.flows.size() &&
          row.flows[flow_idx].row_local_idx == row_pos) {
        ++flow_idx;
      }
      continue;
    }

    const size_t global_idx = row_global_base + emitted_count;
    if (ABSL_PREDICT_FALSE(cursor.start_ps < data.time_origin_ps)) {
      if (!data.packed_start_ps_.empty()) {
        data.packed_start_ps_.Rebase(data.time_origin_ps - cursor.start_ps);
      }
      data.time_origin_ps = cursor.start_ps;
    }
    data.packed_start_ps_.PushBack(cursor.start_ps - data.time_origin_ps);
    data.packed_total_ps_.PushBack(cursor.dur_ps);
    if (target_use_wide) {
      data.compact_name_u32_.push_back(cursor.name_ref);
    } else {
      data.compact_name_u16_.push_back(
          PageNameU16(row.pages[cursor.page_idx])[cursor.in_page_idx - 1]);
    }

    emitted_bounds.min_start_ps =
        std::min(emitted_bounds.min_start_ps, cursor.start_ps);
    emitted_bounds.max_end_ps =
        std::max(emitted_bounds.max_end_ps, cursor.start_ps + cursor.dur_ps);
    row_max_dur_ps = std::max(row_max_dur_ps, cursor.dur_ps);

    const int64_t gid =
        LookupRunValue(group_runs, group_run_idx, row_pos, int64_t{-1},
                       &GroupIdRuns::Run::group_id);
    if (gid >= 0) data.sparse_entry_group_ids.Append(global_idx, gid);
    const uint32_t raw_op = LookupRunValue(
        op_runs, op_run_idx, row_pos, uint32_t{0}, &IndexRuns::Run::value);
    if (raw_op != 0) {
      data.sparse_entry_hlo_op_indices.Append(global_idx, remap_op(raw_op));
    }
    const uint32_t raw_mod = LookupRunValue(
        mod_runs, mod_run_idx, row_pos, uint32_t{0}, &IndexRuns::Run::value);
    if (raw_mod != 0) {
      data.sparse_entry_hlo_module_indices.Append(global_idx,
                                                  remap_module(raw_mod));
    }
    if (row_pos == active_parent_pos) {
      data.sparse_self_times.AppendPs(global_idx, active_parent_self_ps);
    } else if (has_self_times) {
      if (const std::optional<uint64_t> st =
              row.self_times.FindPsSequential(row_pos, self_time_cursor);
          st.has_value()) {
        data.sparse_self_times.AppendPs(global_idx, *st);
      }
    }
    if (uid_idx < row.uids.size() && row.uids[uid_idx].first == row_pos) {
      data.non_zero_uids_by_event_index.Append(
          static_cast<uint32_t>(global_idx), row.uids[uid_idx++].second);
    }
    if (flow_idx < row.flows.size() &&
        row.flows[flow_idx].row_local_idx == row_pos) {
      const RowBuffer::RowFlow& flow_entry = row.flows[flow_idx++];
      data.flow_ids_by_event_index[static_cast<int>(global_idx)] =
          flow_entry.flow_id;
      if (flow_entry.flow_category >= 0) {
        AppendFlowEndpoint(flow_entry, static_cast<uint32_t>(global_idx), pid_,
                           tid_, trace_info, context.flow_category_counts);
      }
    }
    ++emitted_count;
  }

  MergeRowLevelStats(data, level, emitted_bounds.min_start_ps,
                     emitted_bounds.max_end_ps, row_max_dur_ps, emitted_count);
  if (data.level_offsets.size() <= level + 1) {
    data.level_offsets.push_back(data.total_events());
  } else {
    data.level_offsets[level + 1] = data.total_events();
  }
  return emitted_bounds;
}

void StagedPackedTrack::SnapshotRepackedIntoTimelineData(
    const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) const {
  std::vector<TrackEvent> all_events =
      CollectSortedTrackEvents(/*include_tie_buffer=*/true);
  StagedPackedTrack temp(pid_, tid_, track_kind_, name_ref_);
  temp.dropped_level_cap_events_ = dropped_level_cap_events_;
  temp.PackEvents(absl::MakeSpan(all_events), EventOrder::kPreSorted,
                  context.data->time_origin_ps, /*page_pool=*/nullptr);
  if (track_kind_ == TrackKind::kAsync) temp.async_flows_ = async_flows_;
  TrackCommitContext temp_context = context;
  temp_context.page_pool = nullptr;
  temp.SpliceIntoTimelineData(temp_context, get_interned_string);
}

void StagedPackedTrack::CommitIntoTimelineData(
    CommitMode mode, const TrackCommitContext& context,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string) {
  const bool is_splice = (mode == CommitMode::kSplice);
  FlameChartTimelineData& data = *context.data;
  TimeBounds& bounds = *context.bounds;
  TraceInformation<ProtoEventRef>& trace_info = *context.trace_info;
  int& max_level = *context.max_level;
  const int start_level = context.start_level;

  if (is_splice) {
    if (!sealed_) Seal(data.time_origin_ps, context.page_pool);
  } else if (ABSL_PREDICT_FALSE(!unordered_events_.empty() ||
                                !tie_buffer_.empty())) {
    SnapshotRepackedIntoTimelineData(context, get_interned_string);
    return;
  }

  if (!async_flows_.empty()) {
    for (const RowBuffer::RowFlow& flow_entry : async_flows_) {
      AppendFlowEndpoint(flow_entry, flow_entry.row_local_idx, pid_, tid_,
                         trace_info, context.flow_category_counts);
    }
    if (is_splice) ReleaseContainer(async_flows_);
  }
  data.dropped_level_cap_events += dropped_level_cap_events_;
  if (is_splice) dropped_level_cap_events_ = 0;

  if (total_events_ == 0) {
    if (is_splice) Release(context.page_pool);
    return;
  }
  if (ABSL_PREDICT_FALSE(start_level < 0 ||
                         start_level >= kMaxTimelineLevels)) {
    data.dropped_level_cap_events += total_events_;
    if (is_splice) {
      LOG_FIRST_N(WARNING, 1)
          << "Dropping staged track at level " << start_level
          << ": exceeds uint16_t flame chart level range";
      Release(context.page_pool);
    }
    return;
  }

  const int max_allowed_rows = kMaxTimelineLevels - start_level;
  const int total_rows = static_cast<int>(rows_.size());
  const int kept_rows = std::min(total_rows, max_allowed_rows);
  for (int row_idx = kept_rows; row_idx < total_rows; ++row_idx) {
    data.dropped_level_cap_events += rows_[row_idx].total_count;
    if (is_splice) {
      LOG_FIRST_N(WARNING, 1)
          << "Dropping staged row at level " << (start_level + row_idx)
          << ": exceeds uint16_t flame chart level range";
      // NOMUTANTS(SBR): Early peak-memory release before final Release().
      rows_[row_idx].ReleasePages(context.page_pool);
      // NOMUTANTS(SBR): Early peak-memory release before final Release().
      rows_[row_idx].self_times.release();
      // NOMUTANTS(SBR): Early peak-memory release before final Release().
      ReleaseRowSparseBuffers(rows_[row_idx]);
    }
  }

  // For progressive snapshots with cancelled in-order spans, skip removed slots
  // per row directly instead of extracting and repacking the whole track.
  const bool filter_removed = !is_splice && !removed_slots_.empty();
  std::vector<RemovedSlot> sorted_removed;
  std::vector<RemovedSlotRange> row_removed_ranges;
  if (ABSL_PREDICT_FALSE(filter_removed)) {
    sorted_removed = SortedRemovedSlots();
    row_removed_ranges = ComputeRowRemovedRanges(sorted_removed, kept_rows);
  }

  size_t kept_events = 0;
  size_t total_track_uids = 0;
  size_t total_track_flows = 0;
  int emitted_rows = 0;
  for (int row_idx = 0; row_idx < kept_rows; ++row_idx) {
    const RowBuffer& row = rows_[row_idx];
    const size_t removed_in_row = filter_removed
                                      ? (row_removed_ranges[row_idx].end -
                                         row_removed_ranges[row_idx].begin)
                                      : 0;
    if (removed_in_row >= row.total_count) continue;
    // NOMUTANTS(SBR): Used only for vector reserve() capacity hints below.
    kept_events += row.total_count - removed_in_row;
    // NOMUTANTS(SBR): Used only for Reserve() capacity hint below.
    total_track_uids += row.uids.size();
    // NOMUTANTS(SBR): Used only for reserve() capacity hint below.
    total_track_flows += row.flows.size();
    ++emitted_rows;
  }
  if (kept_events == 0) {
    if (is_splice) Release(context.page_pool);
    return;
  }

  uint64_t kept_min_start_ps = std::numeric_limits<uint64_t>::max();
  uint64_t kept_max_end_ps = 0;

  const size_t entry_begin = data.total_events();
  const bool target_use_wide = use_wide_ || (context.group == nullptr);
  if (target_use_wide) {
    if (context.group != nullptr) {
      context.group->wide_name_ids = true;
      context.group->name_offset = data.compact_name_u32_.size();
      context.group->local_name_ids.clear();
    }
    // NOMUTANTS(SBR): Vector preallocation hint; no functional change.
    data.compact_name_u32_.reserve(data.compact_name_u32_.size() + kept_events);
  } else {
    context.group->wide_name_ids = false;
    context.group->name_offset = data.compact_name_u16_.size();
    if (is_splice) {
      // NOMUTANTS(SBR): Memory-trimming hint; no functional change.
      local_names_.shrink_to_fit();
      context.group->local_name_ids = std::move(local_names_);
    } else {
      context.group->local_name_ids = local_names_;
    }
    // NOMUTANTS(SBR): Vector preallocation hint; no functional change.
    data.compact_name_u16_.reserve(context.group->name_offset + kept_events);
  }

  if (data.level_offsets.empty()) data.level_offsets.push_back(0);
  while (data.level_offsets.size() <= static_cast<size_t>(start_level)) {
    data.level_offsets.push_back(entry_begin);
  }
  const size_t required_levels =
      static_cast<size_t>(start_level + emitted_rows);
  // NOMUTANTS(ROR): Resizing when size == target is a no-op.
  const bool needs_resize = data.level_stats.size() < required_levels;
  if (needs_resize) {
    data.level_stats.resize(required_levels);
  }
  // NOMUTANTS(SBR, AOR): Capacity preallocation hint; no functional change.
  data.non_zero_uids_by_event_index.Reserve(
      data.non_zero_uids_by_event_index.size() + total_track_uids);
  // NOMUTANTS(SBR, AOR): Capacity preallocation hint; no functional change.
  data.flow_ids_by_event_index.reserve(data.flow_ids_by_event_index.size() +
                                       total_track_flows);

  const auto remap_op = [&](uint32_t raw_ref) -> uint32_t {
    return RemapCachedRef(raw_ref, *context.name_ref_to_op_index,
                          trace_info.op_interner, get_interned_string);
  };
  const auto remap_module = [&](uint32_t raw_ref) -> uint32_t {
    return RemapCachedRef(raw_ref, *context.name_ref_to_module_index,
                          trace_info.module_interner, get_interned_string);
  };
  const NameWidth source_width =
      use_wide_ ? NameWidth::kWide32 : NameWidth::kNarrow16;
  const NameWidth target_width =
      target_use_wide ? NameWidth::kWide32 : NameWidth::kNarrow16;
  const RowEmitMode emit_mode =
      is_splice ? RowEmitMode::kSplice : RowEmitMode::kSnapshot;

  int emitted_row_idx = 0;
  for (int row_idx = 0; row_idx < kept_rows; ++row_idx) {
    RowBuffer& row = rows_[row_idx];
    const RemovedSlotRange rem_range =
        filter_removed ? row_removed_ranges[row_idx] : RemovedSlotRange{};
    if (rem_range.end - rem_range.begin >= row.total_count) continue;

    const size_t level = static_cast<size_t>(start_level + emitted_row_idx++);
    max_level = std::max(max_level, static_cast<int>(level));
    const size_t row_global_base = data.total_events();

    if (ABSL_PREDICT_TRUE(rem_range.begin == rem_range.end)) {
      MergeRowLevelStats(data, level, row.min_start_ps, row.max_end_ps,
                         row.max_dur_ps,
                         static_cast<uint32_t>(row.total_count));
      kept_min_start_ps = std::min(kept_min_start_ps, row.min_start_ps);
      kept_max_end_ps = std::max(kept_max_end_ps, row.max_end_ps);

      EmitRowBufferIntoTimelineData(row, emit_mode, source_width, local_names_,
                                    target_width, data, context.page_pool);

      if (data.level_offsets.size() <= level + 1) {
        data.level_offsets.push_back(data.total_events());
      } else {
        data.level_offsets[level + 1] = data.total_events();
      }

      data.sparse_entry_group_ids.AppendShiftedRuns(row.group_ids,
                                                    row_global_base);
      data.sparse_entry_hlo_op_indices.AppendRemappedShiftedRuns(
          row.hlo_ops, row_global_base, remap_op);
      data.sparse_entry_hlo_module_indices.AppendRemappedShiftedRuns(
          row.hlo_modules, row_global_base, remap_module);
      if (is_splice) {
        data.sparse_self_times.AppendShifted(std::move(row.self_times),
                                             row_global_base);
      } else {
        data.sparse_self_times.AppendShifted(row.self_times, row_global_base);
        for (const ActiveParent& parent : parent_stack_) {
          if (parent.rel_row == static_cast<uint16_t>(row_idx) &&
              parent.child_dur_sum_ps > 0) {
            data.sparse_self_times.AppendPs(
                row_global_base + parent.row_local_idx, parent.SelfTimePs());
          }
        }
      }

      AppendRowUidsAndFlows(row, row_global_base, pid_, tid_, data, trace_info,
                            context.flow_category_counts);
      // NOMUTANTS(SBR): Early peak-memory release before final Release().
      if (is_splice) ReleaseRowSparseBuffers(row);
      continue;
    }

    const RowTimeRange emitted_bounds = EmitFilteredRowIntoTimelineData(
        row_idx, level,
        absl::MakeConstSpan(sorted_removed)
            .subspan(rem_range.begin, rem_range.end - rem_range.begin),
        context, remap_op, remap_module);
    kept_min_start_ps =
        std::min(kept_min_start_ps, emitted_bounds.min_start_ps);
    kept_max_end_ps = std::max(kept_max_end_ps, emitted_bounds.max_end_ps);
  }

  bounds.min =
      std::min(bounds.min, static_cast<double>(kept_min_start_ps) / 1e6);
  bounds.max = std::max(bounds.max, static_cast<double>(kept_max_end_ps) / 1e6);

  AppendPackedHloTrackRule(context.thread_name, entry_begin,
                           data.total_events(), context.module_intervals,
                           context.op_intervals, context.default_module_index,
                           data);
  if (is_splice) Release(context.page_pool);
}

std::vector<ModuleInterval> ExtractModuleIntervalsFromStagedTrack(
    const StagedPackedTrack& staged_track,
    absl::FunctionRef<absl::string_view(uint32_t)> get_interned_string,
    TableInterner& interner) {
  const absl::Span<const RowBuffer> rows = staged_track.rows_;
  const absl::Span<const uint32_t> local_names = staged_track.local_names_;
  const bool use_wide = staged_track.use_wide_;

  std::vector<ModuleInterval> raw_intervals;
  // NOMUTANTS(SBR): Vector preallocation hint; no functional change.
  raw_intervals.reserve(staged_track.total_events());
  const auto push_interval = [&](uint64_t start_ps, uint64_t dur_ps,
                                 uint32_t name_ref) {
    if (dur_ps == 0) return;
    const Microseconds start = start_ps / 1000000.0;
    const Microseconds dur = dur_ps / 1000000.0;
    const uint32_t idx = interner.Intern(get_interned_string(name_ref));
    raw_intervals.push_back(
        {.start = start, .end = start + dur, .module_index = idx});
  };

  for (const RowBuffer& row : rows) {
    RowMergeCursor cur;
    while (AdvanceRowMergeCursor(row, use_wide, local_names, cur)) {
      push_interval(cur.start_ps, cur.dur_ps, cur.name_ref);
    }
  }
  for (const TrackEvent& event : staged_track.tie_buffer_) {
    push_interval(event.ts_ps, event.dur_ps, event.name_index);
  }
  for (const TrackEvent& event : staged_track.unordered_events_) {
    push_interval(event.ts_ps, event.dur_ps, event.name_index);
  }

  return BuildDisjointModuleSegments(std::move(raw_intervals));
}

void HtvTrackHints::ApplyTo(Group& group) const {
  if (group.nesting_level == kProcessNestingLevel) {
    if (const auto it = processes.find(group.pid); it != processes.end()) {
      group.role = it->second.role();
      group.htv_pinned = it->second.pinned();
    }
    return;
  }
  if (const auto it = threads.find({group.pid, group.tid});
      it != threads.end()) {
    group.htv_pinned = it->second.pinned();
    group.events_deferred = it->second.events_deferred();
  }
}

}  // namespace traceviewer
