#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/color_generator.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_internal.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

#ifdef __EMSCRIPTEN__
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace traceviewer {
namespace {

using internal::CanUseCompactGroupNames;
using internal::ClampBinIndex;
using internal::NextOverflowFreePageEnd;
using internal::ReadEventDurPs;
using internal::ReadEventRelPs;
using internal::ReadInlineRelPs;

ImU32 DefaultTraceColor(const ColorPalette& palette) {
  return palette.GetTraceColor(0).value_or(kBlue80);
}

// Computes a safe reserve capacity hint for `dynamic_raw_scratch_` without
// risking UB or WASM `i32.trunc_f32_u` traps on non-finite, negative, or
// oversized pixel widths.
size_t ComputeDynamicRawScratchReserveCap(size_t visible_count,
                                          Pixel width_px) {
  if (!std::isfinite(width_px) || width_px <= 0.0f) {
    return std::min<size_t>(visible_count, 32u);
  }
  const double est =
      std::min<double>(static_cast<double>(width_px) * 2.0 + 32.0,
                       static_cast<double>(kMaxDynamicGpuFlameInstances));
  return std::min<size_t>(visible_count, static_cast<size_t>(est));
}

// Strict upper bound (in microseconds) for `BuildMipPyramidPackedFastPath`,
// leaving ~7.37e10 ps of headroom below `2^64` ps so `abs_s_ps + dur_ps` and
// `origin_ps + last_end_rel_ps` cannot wrap modulo 2^64. Levels exceeding this
// bound fall back to `BuildMipPyramidFallback` to preserve exact double ends.
constexpr double kMaxPackedFastPathEndUs = 1.8446744e13;

struct LevelTimeBounds {
  Microseconds min_start_ts = std::numeric_limits<Microseconds>::max();
  Microseconds max_end_ts = std::numeric_limits<Microseconds>::lowest();
  bool has_instant_events = false;
  bool has_non_finite_start = false;
};

LevelTimeBounds PopulateLevelRawPrefixMaxEnds(
    const FlameChartTimelineData& data, int level,
    std::vector<Microseconds>& raw_prefix_max_ends) {
  raw_prefix_max_ends.clear();
  LevelTimeBounds bounds;
  const size_t total_events = data.total_events();

  auto populate_from_accessor = [&](size_t count, auto get_event_idx) {
    bool has_non_monotonic_end = false;
    Microseconds running_max_end = std::numeric_limits<Microseconds>::lowest();
    for (size_t offset = 0; offset < count; ++offset) {
      const auto raw_idx = get_event_idx(offset);
      if constexpr (std::is_signed_v<std::decay_t<decltype(raw_idx)>>) {
        if (raw_idx < 0) continue;
      }
      const size_t idx = static_cast<size_t>(raw_idx);
      if (idx >= total_events) {
        continue;
      }
      const Microseconds start = data.EntryStartUs(idx);
      if (!std::isfinite(start)) {
        bounds.has_non_finite_start = true;
        continue;
      }
      const Microseconds raw_dur = data.EntryTotalUs(idx);
      if (!(raw_dur > 1e-06)) {
        bounds.has_instant_events = true;
      }
      const Microseconds end = start + ClampNonNegativeDuration(raw_dur);
      bounds.min_start_ts = std::min(bounds.min_start_ts, start);
      bounds.max_end_ts = std::max(bounds.max_end_ts, end);
      if (end < running_max_end) {
        has_non_monotonic_end = true;
      }
      running_max_end = std::max(running_max_end, end);
    }
    if (!has_non_monotonic_end) {
      internal::ReleaseContainer(raw_prefix_max_ends);
      return;
    }
    // NOMUTANTS(SBR): Capacity pre-reservation hint only; does not alter
    // elements.
    raw_prefix_max_ends.reserve(count);
    Microseconds prefix_max = std::numeric_limits<Microseconds>::lowest();
    for (size_t offset = 0; offset < count; ++offset) {
      const auto raw_idx = get_event_idx(offset);
      bool in_range = true;
      if constexpr (std::is_signed_v<std::decay_t<decltype(raw_idx)>>) {
        in_range = raw_idx >= 0;
      }
      const size_t idx = static_cast<size_t>(raw_idx);
      if (in_range && idx < total_events) {
        const Microseconds start = data.EntryStartUs(idx);
        if (std::isfinite(start)) {
          const Microseconds end =
              start + ClampNonNegativeDuration(data.EntryTotalUs(idx));
          prefix_max = std::max(prefix_max, end);
        }
      }
      raw_prefix_max_ends.push_back(prefix_max);
    }
    raw_prefix_max_ends.shrink_to_fit();
  };

  if (data.HasContiguousLevelOrder()) {
    const auto [lvl_start, lvl_end] = data.LevelEventRange(level);
    const size_t num_events = lvl_end > lvl_start ? (lvl_end - lvl_start) : 0;
    populate_from_accessor(
        num_events, [lvl_start](size_t offset) { return lvl_start + offset; });
    return bounds;
  }

  const absl::Span<const int> indices = data.level_events(level);
  populate_from_accessor(indices.size(),
                         [indices](size_t offset) { return indices[offset]; });
  return bounds;
}

// Returns the first index k in [begin, end) where rel_ps(k) >= safe_end_rel_ps.
// Assumes rel_ps is monotonically non-decreasing in [begin, end).
inline size_t FindPageBinRunEnd(const uint32_t* lo_ptr, const uint16_t* hi_ptr,
                                size_t begin, size_t end,
                                uint64_t safe_end_rel_ps) {
  if (begin >= end ||
      ReadInlineRelPs(lo_ptr, hi_ptr, begin) >= safe_end_rel_ps) {
    return begin;
  }
  if (ReadInlineRelPs(lo_ptr, hi_ptr, end - 1) < safe_end_rel_ps) {
    return end;
  }
  size_t lo = begin;
  size_t step = 1;
  while (lo + step < end &&
         ReadInlineRelPs(lo_ptr, hi_ptr, lo + step) < safe_end_rel_ps) {
    lo += step;
    // NOMUTANTS(AOR): Exponential galloping stride only; binary search
    // converges to identical index.
    step <<= 1;
  }
  size_t hi = std::min(end - 1, lo + step);
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (ReadInlineRelPs(lo_ptr, hi_ptr, mid) < safe_end_rel_ps) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

struct RgbU32 {
  uint32_t r = 0;
  uint32_t g = 0;
  uint32_t b = 0;
};

inline RgbU32 UnpackColorRgbU32(ImU32 c) {
  return {
      .r = (c >> IM_COL32_R_SHIFT) & 0xFFU,
      .g = (c >> IM_COL32_G_SHIFT) & 0xFFU,
      .b = (c >> IM_COL32_B_SHIFT) & 0xFFU,
  };
}

struct ResolvedEventColor {
  ImU32 color = 0;
  double r = 0.0;
  double g = 0.0;
  double b = 0.0;
};

inline ResolvedEventColor UnpackResolvedEventColor(ImU32 c) {
  const RgbU32 rgb = UnpackColorRgbU32(c);
  return {
      .color = c,
      .r = static_cast<double>(rgb.r),
      .g = static_cast<double>(rgb.g),
      .b = static_cast<double>(rgb.b),
  };
}

struct PageColorLookup {
  const uint16_t* name_u16_ptr = nullptr;
  const uint32_t* name_u32_ptr = nullptr;
  absl::Span<const ImU32> local_color_lut;
  absl::Span<const ImU32> colors;
};

struct WideColorCache {
  uint32_t global_id = std::numeric_limits<uint32_t>::max();
  ResolvedEventColor resolved;
};

struct DurationMaxScanResult {
  uint64_t dur_sum_ps = 0;
  uint32_t max_dur = 0;
  size_t dom_k = 0;
};

struct PageBinRunAccum {
  uint64_t dom_dur_ps = 0;
  int dom_idx = -1;
  double weight_sum = 0.0;
  double r_sum = 0.0;
  double g_sum = 0.0;
  double b_sum = 0.0;
};

template <bool kTrackMax = true>
inline DurationMaxScanResult ScanNonOverlappingDurations(
    const uint32_t* dur_ptr, size_t run_begin, size_t run_end) {
  DurationMaxScanResult result{.dom_k = run_begin};
  size_t k = run_begin;
#ifdef __wasm_simd128__
  if (run_end - k >= 8) {
    v128_t sum0 = wasm_i64x2_splat(0);
    v128_t sum1 = wasm_i64x2_splat(0);
    [[maybe_unused]] v128_t vmax = wasm_u32x4_splat(0);
    for (; k + 8 <= run_end; k += 8) {
      const v128_t v0 = wasm_v128_load(dur_ptr + k);
      const v128_t v1 = wasm_v128_load(dur_ptr + k + 4);
      sum0 = wasm_i64x2_add(sum0, wasm_u64x2_extend_low_u32x4(v0));
      sum1 = wasm_i64x2_add(sum1, wasm_u64x2_extend_high_u32x4(v0));
      sum0 = wasm_i64x2_add(sum0, wasm_u64x2_extend_low_u32x4(v1));
      sum1 = wasm_i64x2_add(sum1, wasm_u64x2_extend_high_u32x4(v1));
      if constexpr (kTrackMax) {
        const v128_t v01_max = wasm_u32x4_max(v0, v1);
        if (ABSL_PREDICT_FALSE(
                wasm_v128_any_true(wasm_u32x4_gt(v01_max, vmax)))) {
          for (size_t m = 0; m < 8; ++m) {
            const uint32_t dv = dur_ptr[k + m];
            if (dv > result.max_dur) {
              result.max_dur = dv;
              result.dom_k = k + m;
            }
          }
          vmax = wasm_u32x4_splat(result.max_dur);
        }
      }
    }
    const v128_t sum_vec = wasm_i64x2_add(sum0, sum1);
    result.dur_sum_ps =
        static_cast<uint64_t>(wasm_i64x2_extract_lane(sum_vec, 0)) +
        static_cast<uint64_t>(wasm_i64x2_extract_lane(sum_vec, 1));
  }
#endif
  for (; k < run_end; ++k) {
    const uint32_t dv = dur_ptr[k];
    result.dur_sum_ps += dv;
    if constexpr (kTrackMax) {
      if (dv > result.max_dur) {
        result.max_dur = dv;
        result.dom_k = k;
      }
    }
  }
  return result;
}

inline RgbU32 LookupPageEventRgb(
    size_t page_base_idx, size_t k, const PageColorLookup& color_lookup,
    absl::FunctionRef<ImU32(int)> fallback_color_fn) {
  ImU32 c = 0;
  if (ABSL_PREDICT_TRUE(color_lookup.name_u16_ptr != nullptr &&
                        !color_lookup.local_color_lut.empty())) {
    const uint16_t lid = color_lookup.name_u16_ptr[k];
    if (ABSL_PREDICT_TRUE(lid < color_lookup.local_color_lut.size())) {
      c = color_lookup.local_color_lut[lid];
    }
  } else if (color_lookup.name_u32_ptr != nullptr) {
    // Wide-name tracks store global interned string IDs directly in
    // compact_name_u32_ (local_name_ids is cleared on SwitchToWide).
    const uint32_t gid = color_lookup.name_u32_ptr[k];
    if (ABSL_PREDICT_TRUE(gid < color_lookup.colors.size())) {
      c = color_lookup.colors[gid];
    }
  }
  if (c == 0) {
    c = fallback_color_fn(static_cast<int>(page_base_idx + k));
  }
  return UnpackColorRgbU32(c);
}

inline uint64_t AccumulateNonOverlappingPageBinRun(
    size_t page_base_idx, size_t run_begin, size_t run_end,
    uint64_t span_cap_ps, const uint32_t* dur_ptr,
    const PageColorLookup& color_lookup,
    absl::FunctionRef<ImU32(int)> fallback_color_fn, PageBinRunAccum& accum) {
  const size_t run_len = run_end - run_begin;
  uint32_t max_dur_u32 = accum.dom_dur_ps > std::numeric_limits<uint32_t>::max()
                             ? std::numeric_limits<uint32_t>::max()
                             : static_cast<uint32_t>(accum.dom_dur_ps);

  // NOMUTANTS(AOR): Color-blending subsampling stride hint for runs >64 events;
  // dominant duration remains exact.
  const size_t stride = std::max<size_t>(1, run_len >> 6);
  size_t run_dom_k = run_begin;
  uint32_t run_max_dv = 0;
  uint64_t dur_sum_ps = 0;
  if (stride > 1) {
    const DurationMaxScanResult scan =
        ScanNonOverlappingDurations(dur_ptr, run_begin, run_end);
    run_dom_k = scan.dom_k;
    run_max_dv = scan.max_dur;
    dur_sum_ps = std::min(scan.dur_sum_ps, span_cap_ps);
    if (run_max_dv > max_dur_u32) {
      max_dur_u32 = run_max_dv;
      accum.dom_dur_ps = run_max_dv;
      accum.dom_idx = static_cast<int>(page_base_idx + run_dom_k);
    }
    const RgbU32 dom_rgb = LookupPageEventRgb(page_base_idx, run_dom_k,
                                              color_lookup, fallback_color_fn);
    const double dom_w_us =
        static_cast<double>(std::max<uint64_t>(run_max_dv, 1000ULL)) * 1e-6;
    accum.weight_sum += dom_w_us;
    accum.r_sum += dom_w_us * static_cast<double>(dom_rgb.r);
    accum.g_sum += dom_w_us * static_cast<double>(dom_rgb.g);
    accum.b_sum += dom_w_us * static_cast<double>(dom_rgb.b);
  }

  uint64_t exact_dur_sum_ps = 0;
  uint64_t w_ps_sum = 0;
  uint64_t r_ps_sum = 0;
  uint64_t g_ps_sum = 0;
  uint64_t b_ps_sum = 0;
  auto record_sample_dur = [&](size_t k) -> uint64_t {
    const uint32_t dv = dur_ptr[k];
    if (stride == 1) {
      exact_dur_sum_ps += dv;
      if (dv > max_dur_u32) {
        max_dur_u32 = dv;
        accum.dom_dur_ps = dv;
        accum.dom_idx = static_cast<int>(page_base_idx + k);
      }
    }
    const uint64_t w_ps = std::max<uint64_t>(dv, 1000ULL);
    w_ps_sum += w_ps;
    return w_ps;
  };

  if (ABSL_PREDICT_TRUE(color_lookup.name_u16_ptr != nullptr &&
                        !color_lookup.local_color_lut.empty())) {
    const ImU32* lut_ptr = color_lookup.local_color_lut.data();
    const size_t lut_size = color_lookup.local_color_lut.size();
    uint32_t prev_lid = std::numeric_limits<uint32_t>::max();
    RgbU32 cur_rgb;
    uint64_t run_same_w_ps = 0;
    for (size_t k = run_begin; k < run_end; k += stride) {
      if (stride > 1 && k == run_dom_k) continue;
      const uint64_t w_ps = record_sample_dur(k);
      const uint16_t lid = color_lookup.name_u16_ptr[k];
      if (lid == prev_lid) {
        run_same_w_ps += w_ps;
        continue;
      }
      if (run_same_w_ps > 0) {
        r_ps_sum += run_same_w_ps * cur_rgb.r;
        g_ps_sum += run_same_w_ps * cur_rgb.g;
        b_ps_sum += run_same_w_ps * cur_rgb.b;
      }
      run_same_w_ps = w_ps;
      ImU32 c = ABSL_PREDICT_TRUE(lid < lut_size) ? lut_ptr[lid] : 0;
      if (ABSL_PREDICT_FALSE(c == 0)) {
        c = fallback_color_fn(static_cast<int>(page_base_idx + k));
        prev_lid = std::numeric_limits<uint32_t>::max();
      } else {
        prev_lid = lid;
      }
      cur_rgb = UnpackColorRgbU32(c);
    }
    DCHECK_GT(run_same_w_ps, 0u);
    r_ps_sum += run_same_w_ps * cur_rgb.r;
    g_ps_sum += run_same_w_ps * cur_rgb.g;
    b_ps_sum += run_same_w_ps * cur_rgb.b;
  } else {
    for (size_t k = run_begin; k < run_end; k += stride) {
      if (stride > 1 && k == run_dom_k) continue;
      const uint64_t w_ps = record_sample_dur(k);
      const RgbU32 rgb =
          LookupPageEventRgb(page_base_idx, k, color_lookup, fallback_color_fn);
      r_ps_sum += w_ps * rgb.r;
      g_ps_sum += w_ps * rgb.g;
      b_ps_sum += w_ps * rgb.b;
    }
  }
  if (stride == 1) {
    dur_sum_ps = std::min(exact_dur_sum_ps, span_cap_ps);
  }
  DCHECK_GT(w_ps_sum, 0u);
  double scale = 1e-6;
  if (stride > 1) {
    const uint64_t rem_dur_sum_ps =
        dur_sum_ps > run_max_dv ? (dur_sum_ps - run_max_dv) : 0;
    const uint64_t rem_total_w_ps =
        std::max<uint64_t>(rem_dur_sum_ps, (run_len - 1) * 1000ULL);
    scale = static_cast<double>(rem_total_w_ps) * 1e-6 /
            static_cast<double>(w_ps_sum);
  }
  accum.weight_sum += static_cast<double>(w_ps_sum) * scale;
  accum.r_sum += static_cast<double>(r_ps_sum) * scale;
  accum.g_sum += static_cast<double>(g_ps_sum) * scale;
  accum.b_sum += static_cast<double>(b_ps_sum) * scale;
  return dur_sum_ps;
}

struct CompactNamePageSlice {
  const uint16_t* name_u16_ptr = nullptr;
  const uint32_t* name_u32_ptr = nullptr;
  size_t take = 0;
};

inline CompactNamePageSlice ResolveCompactNamePageSlice(
    bool can_use_group_names, bool wide_names, size_t idx,
    size_t group_start_idx, size_t group_name_offset,
    const PagedPodArray<uint16_t>& compact_name_u16,
    const PagedPodArray<uint32_t>& compact_name_u32, size_t take) {
  CompactNamePageSlice slice{.take = take};
  if (!can_use_group_names || idx < group_start_idx) return slice;
  const size_t name_pos = group_name_offset + (idx - group_start_idx);
  const size_t np = name_pos >> PagedPodArray<uint16_t>::kPageBits;
  const size_t noff = name_pos & PagedPodArray<uint16_t>::kPageMask;
  const size_t nrem = PagedPodArray<uint16_t>::kPageSize - noff;
  if (wide_names) {
    if (name_pos < compact_name_u32.size()) {
      slice.take = std::min({take, nrem, compact_name_u32.size() - name_pos});
      slice.name_u32_ptr = compact_name_u32.PageData(np) + noff;
    }
  } else if (name_pos < compact_name_u16.size()) {
    slice.take = std::min({take, nrem, compact_name_u16.size() - name_pos});
    slice.name_u16_ptr = compact_name_u16.PageData(np) + noff;
  }
  return slice;
}

inline uint64_t ComputeSafeBinEndRelPs(int bin, int num_bins,
                                       Microseconds level_min_ts,
                                       double bin_width_us,
                                       uint64_t origin_ps) {
  if (bin >= num_bins - 1) return std::numeric_limits<uint64_t>::max();
  constexpr double kTwoTo64 = 18446744073709551616.0;
  const double next_bin_us = std::nextafter(
      level_min_ts + static_cast<double>(bin + 1) * bin_width_us *
                         (1.0 - 4.0 * std::numeric_limits<double>::epsilon()),
      -std::numeric_limits<double>::infinity());
  const double scaled_ps = next_bin_us * 1e6;
  if (!std::isfinite(scaled_ps) || scaled_ps >= kTwoTo64) {
    return 0;
  }
  const double margin_ps = std::max(
      16.0, std::abs(scaled_ps) * 4.0 * std::numeric_limits<double>::epsilon());
  const double next_bin_abs_ps = scaled_ps - margin_ps;
  if (!std::isfinite(next_bin_abs_ps) ||
      next_bin_abs_ps <= static_cast<double>(origin_ps) ||
      next_bin_abs_ps >= kTwoTo64) {
    return 0;
  }
  return static_cast<uint64_t>(next_bin_abs_ps) - origin_ps;
}

template <typename FallbackColorFn>
inline ResolvedEventColor ResolvePageEventColor(
    size_t j, uint32_t cur_idx, const PageColorLookup& lookup,
    FallbackColorFn&& fallback_color_fn, WideColorCache& cache) {
  if (lookup.name_u16_ptr != nullptr) {
    DCHECK(!lookup.local_color_lut.empty());
    const uint16_t lid = lookup.name_u16_ptr[j];
    ImU32 c = ABSL_PREDICT_TRUE(lid < lookup.local_color_lut.size())
                  ? lookup.local_color_lut[lid]
                  : 0;
    if (ABSL_PREDICT_FALSE(c == 0)) {
      c = fallback_color_fn(static_cast<int>(cur_idx));
    }
    return UnpackResolvedEventColor(c);
  }
  if (lookup.name_u32_ptr != nullptr) {
    // Wide-name tracks store global interned string IDs directly in
    // compact_name_u32_ (local_name_ids is cleared on SwitchToWide).
    const uint32_t global_id = lookup.name_u32_ptr[j];
    if (cache.resolved.color != 0 && global_id == cache.global_id) {
      return cache.resolved;
    }
    const ImU32 resolved =
        global_id < lookup.colors.size() ? lookup.colors[global_id] : 0;
    if (ABSL_PREDICT_TRUE(resolved != 0)) {
      cache.global_id = global_id;
      cache.resolved = UnpackResolvedEventColor(resolved);
      return cache.resolved;
    }
    return UnpackResolvedEventColor(
        fallback_color_fn(static_cast<int>(cur_idx)));
  }
  return UnpackResolvedEventColor(fallback_color_fn(static_cast<int>(cur_idx)));
}

struct VisibleLevelRange {
  size_t count = 0;
  int first_idx = -1;
  int last_idx = -1;
};

inline VisibleLevelRange FindVisibleLevelRange(bool contiguous,
                                               size_t contig_start,
                                               size_t contig_end,
                                               absl::Span<const int> indices) {
  DCHECK(!contiguous || contig_end >= contig_start);
  const size_t visible_count =
      contiguous ? (contig_end - contig_start) : indices.size();
  if (visible_count == 0) {
    return {};
  }
  return {
      .count = visible_count,
      .first_idx =
          contiguous ? static_cast<int>(contig_start) : indices.front(),
      .last_idx =
          contiguous ? static_cast<int>(contig_end - 1) : indices.back(),
  };
}

struct PackedOverflowCursors {
  absl::Span<const PackedUint48Column::OverflowEntry> start_ov;
  absl::Span<const EscapeCodedPsColumn::OverflowEntry> dur_ov;
  const PackedUint48Column::OverflowEntry* it_s = nullptr;
  const EscapeCodedPsColumn::OverflowEntry* it_d = nullptr;
};

inline PackedOverflowCursors InitPackedOverflowCursors(
    const FlameChartTimelineData& data, size_t scan_begin) {
  const absl::Span<const PackedUint48Column::OverflowEntry> start_ov =
      data.packed_start_ps_.overflow();
  const absl::Span<const EscapeCodedPsColumn::OverflowEntry> dur_ov =
      data.packed_total_ps_.overflow();
  return PackedOverflowCursors{
      .start_ov = start_ov,
      .dur_ov = dur_ov,
      .it_s = absl::c_lower_bound(start_ov, static_cast<uint32_t>(scan_begin),
                                  [](const PackedUint48Column::OverflowEntry& e,
                                     uint32_t k) { return e.index < k; }),
      .it_d =
          absl::c_lower_bound(dur_ov, static_cast<uint32_t>(scan_begin),
                              [](const EscapeCodedPsColumn::OverflowEntry& e,
                                 uint32_t k) { return e.index < k; }),
  };
}

inline Timeline::GpuFlameBatch MakeMipGpuFlameBatch(
    uint32_t first_instance, uint32_t instance_count,
    Microseconds visible_start_us, double px_per_time_unit, ImVec2 pos,
    Pixel timeline_width, Pixel y_top, Pixel y_bottom, bool is_dynamic) {
  return Timeline::GpuFlameBatch{
      .first_instance = first_instance,
      .instance_count = instance_count,
      .visible_start_us = visible_start_us,
      .px_per_us = static_cast<float>(px_per_time_unit),
      .screen_x_offset = pos.x,
      .timeline_width = timeline_width,
      .y_top = y_top,
      .y_bottom = y_bottom,
      .min_width_px = kEventMinimumDrawWidth,
      .padding_right_px = 0.0f,
      .alpha_multiplier = 1.0f,
      .is_dynamic = is_dynamic,
  };
}

// Returns the visible `[first, last)` tile range for a monotonic zoom-MIP
// chunk. Strictly interior visible chunks include every tile without searching.
inline internal::TileSliceRange VisibleZoomChunkTileRange(
    absl::Span<const Timeline::LevelMipTile> tiles, int chunk_idx,
    int c_vis_first, int c_vis_last, Microseconds visible_start_time,
    Microseconds visible_end_time) {
  if (chunk_idx > c_vis_first && chunk_idx < c_vis_last) {
    return internal::TileSliceRange{.first = 0, .last = tiles.size()};
  }
  return internal::FindVisibleTileRange(tiles, visible_start_time,
                                        visible_end_time);
}

// Computes the opaque blended tile color from weighted RGB channel sums.
inline ImU32 BlendTileColor(double r_sum, double g_sum, double b_sum,
                            double weight_sum) {
  const uint32_t r =
      static_cast<uint32_t>(std::clamp(r_sum / weight_sum, 0.0, 255.0));
  const uint32_t g =
      static_cast<uint32_t>(std::clamp(g_sum / weight_sum, 0.0, 255.0));
  const uint32_t b =
      static_cast<uint32_t>(std::clamp(b_sum / weight_sum, 0.0, 255.0));
  return IM_COL32(r, g, b, 255);
}

struct PageBinRunResult {
  size_t run_end = 0;
  uint64_t last_rel_ps = 0;
  uint64_t last_end_rel_ps = 0;
  uint64_t dur_sum_ps = 0;
};

// Consumes a contiguous, overflow-free, non-overlapping page run falling within
// `safe_end_rel_ps` and updates `run_accum`. Returns `run_end == run_begin` if
// no events in the run qualify.
template <typename ScanCtx>
inline PageBinRunResult ConsumeNonOverlappingPageBinRun(
    size_t page_base_idx, size_t run_begin, uint32_t page_end_idx,
    uint64_t safe_end_rel_ps, const uint32_t* lo_ptr, const uint16_t* hi_ptr,
    const uint32_t* dur_ptr, const PageColorLookup& color_lookup,
    ScanCtx& scan_ctx,
    absl::FunctionRef<ImU32(int)> fallback_color_fn,
    PageBinRunAccum& run_accum) {
  const size_t ov_end = NextOverflowFreePageEnd(
      page_base_idx, run_begin, page_end_idx, scan_ctx.start_ov,
      scan_ctx.dur_ov, scan_ctx.it_s, scan_ctx.it_d);
  const size_t run_end =
      FindPageBinRunEnd(lo_ptr, hi_ptr, run_begin, ov_end, safe_end_rel_ps);
  if (run_end <= run_begin) {
    return PageBinRunResult{.run_end = run_begin};
  }
  const size_t last_k = run_end - 1;
  const uint64_t first_rel_ps = ReadInlineRelPs(lo_ptr, hi_ptr, run_begin);
  const uint64_t last_rel_ps = ReadInlineRelPs(lo_ptr, hi_ptr, last_k);
  const uint64_t last_end_rel_ps = last_rel_ps + dur_ptr[last_k];
  DCHECK_GE(last_end_rel_ps, first_rel_ps);
  const uint64_t span_cap_ps = last_end_rel_ps - first_rel_ps;
  const uint64_t dur_sum_ps = AccumulateNonOverlappingPageBinRun(
      page_base_idx, run_begin, run_end, span_cap_ps, dur_ptr, color_lookup,
      fallback_color_fn, run_accum);
  DCHECK_LE(last_end_rel_ps,
            std::numeric_limits<uint64_t>::max() - scan_ctx.origin_ps);
  return PageBinRunResult{
      .run_end = run_end,
      .last_rel_ps = last_rel_ps,
      .last_end_rel_ps = last_end_rel_ps,
      .dur_sum_ps = dur_sum_ps,
  };
}

// Returns the first offset in `events` whose clamped bin is `>= target_bin`,
// assuming `events` is sorted by event start time.
inline size_t FindFirstEventIndexAtOrAfterBin(
    const FlameChartTimelineData& data, LevelEventsView events,
    Microseconds level_min_ts, double inv_bin_width, int num_bins,
    int target_bin) {
  const size_t total_events = data.total_events();
  return events.PartitionPoint([&](int ev_idx) {
    if (ev_idx < 0 || static_cast<size_t>(ev_idx) >= total_events) {
      return false;
    }
    const Microseconds s_mid = data.EntryStartUs(static_cast<size_t>(ev_idx));
    return ClampBinIndex((s_mid - level_min_ts) * inv_bin_width, num_bins) <
           target_bin;
  });
}

// Shared tile-accumulation state used by both static MIP pyramids and dynamic
// zoom-MIP chunks so occupancy, dominant-event, and color-blending rules stay
// defined in one place.
struct MipTileAccumCore {
  int current_bin = -1;
  Microseconds dom_dur = -1.0;
  double occ_dur = 0.0;
  double weight_sum = 0.0;
  double r_sum = 0.0;
  double g_sum = 0.0;
  double b_sum = 0.0;
};

struct MipTileContribution {
  Microseconds min_start = 0.0;
  Microseconds max_end = 0.0;
  Microseconds occupied_dur = 0.0;
  Microseconds dominant_dur = -1.0;
  int dominant_event_index = -1;
  uint32_t count = 0;
  ImU32 initial_color = 0;
  double weight_sum = 0.0;
  double r_sum = 0.0;
  double g_sum = 0.0;
  double b_sum = 0.0;
};

inline void FinalizeMipTileCore(const MipTileAccumCore& core,
                                std::vector<Timeline::LevelMipTile>& tiles) {
  if (tiles.empty()) return;
  Timeline::LevelMipTile& tile = tiles.back();
  tile.total_occupied_dur = static_cast<float>(core.occ_dur);
  tile.blended_color =
      BlendTileColor(core.r_sum, core.g_sum, core.b_sum, core.weight_sum);
}

// Appends or merges `contrib` into `tiles` using `core`, invoking
// `on_finalize_previous()` before starting a new bin. Returns true when
// `contrib.dominant_event_index` becomes the dominant event of the active tile.
template <typename OnFinalizeFn>
inline bool AccumulateMipTileCore(int bin, const MipTileContribution& contrib,
                                  MipTileAccumCore& core,
                                  std::vector<Timeline::LevelMipTile>& tiles,
                                  OnFinalizeFn&& on_finalize_previous) {
  if (bin != core.current_bin) {
    on_finalize_previous();
    core.current_bin = bin;
    core.dom_dur = contrib.dominant_dur;
    core.occ_dur = std::max(0.0, contrib.occupied_dur);
    core.weight_sum = contrib.weight_sum;
    core.r_sum = contrib.r_sum;
    core.g_sum = contrib.g_sum;
    core.b_sum = contrib.b_sum;
    tiles.push_back(Timeline::LevelMipTile{
        .min_start = contrib.min_start,
        .max_end = contrib.max_end,
        .dominant_event_index = contrib.dominant_event_index,
        .total_occupied_dur = static_cast<float>(core.occ_dur),
        .count = contrib.count,
        .blended_color = contrib.initial_color,
    });
    return true;
  }
  Timeline::LevelMipTile& tile = tiles.back();
  const Microseconds prev_end = tile.max_end;
  tile.max_end = std::max(tile.max_end, contrib.max_end);
  if (contrib.min_start >= prev_end) {
    core.occ_dur += contrib.occupied_dur;
  } else if (contrib.max_end > prev_end) {
    core.occ_dur += std::min(contrib.occupied_dur, contrib.max_end - prev_end);
  }
  tile.count += contrib.count;
  core.weight_sum += contrib.weight_sum;
  core.r_sum += contrib.r_sum;
  core.g_sum += contrib.g_sum;
  core.b_sum += contrib.b_sum;
  if (contrib.dominant_dur > core.dom_dur) {
    core.dom_dur = contrib.dominant_dur;
    tile.dominant_event_index = contrib.dominant_event_index;
    return true;
  }
  return false;
}

struct ZoomMipAccumState {
  std::vector<Timeline::LevelMipTile> tiles;
  std::vector<uint16_t> text_candidate_indices;
  Microseconds min_text_dom_dur = 0.0;
  size_t visible_event_count = 0;
  int chunk_bins = 0;
  MipTileAccumCore core;
  Microseconds max_dom_dur = 0.0;
  Microseconds prev_finalized_max_end =
      -std::numeric_limits<Microseconds>::infinity();
  bool max_end_monotonic = true;
};

inline void FinalizeZoomMipTile(ZoomMipAccumState& acc) {
  if (acc.tiles.empty()) return;
  FinalizeMipTileCore(acc.core, acc.tiles);
  const Timeline::LevelMipTile& tile = acc.tiles.back();
  if (tile.max_end < acc.prev_finalized_max_end) {
    acc.max_end_monotonic = false;
  }
  acc.prev_finalized_max_end = tile.max_end;
  if (acc.core.dom_dur > acc.max_dom_dur) {
    acc.max_dom_dur = acc.core.dom_dur;
  }
  if (acc.core.dom_dur >= acc.min_text_dom_dur &&
      acc.tiles.size() - 1 <= std::numeric_limits<uint16_t>::max()) {
    acc.text_candidate_indices.push_back(
        static_cast<uint16_t>(acc.tiles.size() - 1));
  }
}

// Appends or merges a single event into `acc`, returning true when `idx`
// becomes the dominant event of the active tile.
inline bool AddEventToZoomMipAccum(ZoomMipAccumState& acc, int idx,
                                   Microseconds s, Microseconds d, int bin,
                                   const ResolvedEventColor& resolved_color) {
  if (acc.tiles.empty()) {
    // NOMUTANTS(SBR): Capacity pre-reservation hint only; does not alter
    // elements.
    acc.tiles.reserve(std::min<size_t>(static_cast<size_t>(acc.chunk_bins),
                                       acc.visible_event_count));
  }
  const double w = std::max(d, 1e-3);
  const MipTileContribution contrib{
      .min_start = s,
      .max_end = s + d,
      .occupied_dur = d,
      .dominant_dur = d,
      .dominant_event_index = idx,
      .count = 1,
      .initial_color = resolved_color.color,
      .weight_sum = w,
      .r_sum = resolved_color.r * w,
      .g_sum = resolved_color.g * w,
      .b_sum = resolved_color.b * w,
  };
  return AccumulateMipTileCore(bin, contrib, acc.core, acc.tiles,
                               [&]() { FinalizeZoomMipTile(acc); });
}

inline void AccumulateZoomMipEvent(
    ZoomMipAccumState& acc, const FlameChartTimelineData& data, int idx,
    Microseconds s, int bin, absl::FunctionRef<ImU32(int)> fallback_color_fn) {
  const Microseconds d =
      ClampNonNegativeDuration(data.EntryTotalUs(static_cast<size_t>(idx)));
  const ResolvedEventColor resolved_color =
      UnpackResolvedEventColor(fallback_color_fn(idx));
  AddEventToZoomMipAccum(acc, idx, s, d, bin, resolved_color);
}

template <typename ScanCtx>
void BuildZoomMipChunkPackedFastPath(
    const FlameChartTimelineData& data, size_t scan_begin, size_t lvl_end,
    int bin_begin, int bin_end, int num_bins, Microseconds level_min_ts,
    double bin_width_us, double inv_bin_width, ScanCtx& scan_ctx,
    absl::FunctionRef<ImU32(int)> fallback_color_fn, ZoomMipAccumState& acc) {
  DCHECK(data.all_levels_start_sorted);
  WideColorCache color_cache;
  uint64_t prev_rel_ps = 0;
  uint64_t safe_bin_end_rel_ps = 0;
  uint64_t dom_dur_ps = 0;

  for (size_t idx = scan_begin; idx < lvl_end;) {
    const size_t p = idx >> PagedPodArray<uint32_t>::kPageBits;
    const size_t off = idx & PagedPodArray<uint32_t>::kPageMask;
    const size_t max_take =
        std::min(lvl_end - idx, PagedPodArray<uint32_t>::kPageSize - off);
    const CompactNamePageSlice name_slice = ResolveCompactNamePageSlice(
        scan_ctx.can_use_group_names, scan_ctx.wide_names, idx,
        scan_ctx.group_start_idx, scan_ctx.group_name_offset,
        data.compact_name_u16_, data.compact_name_u32_, max_take);
    const size_t take = name_slice.take;
    const PageColorLookup color_lookup{
        .name_u16_ptr = name_slice.name_u16_ptr,
        .name_u32_ptr = name_slice.name_u32_ptr,
        .local_color_lut = scan_ctx.local_color_lut,
        .colors = scan_ctx.colors,
    };
    const uint32_t* lo_ptr = data.packed_start_ps_.lo32().PageData(p) + off;
    const uint16_t* hi_ptr = data.packed_start_ps_.hi16().PageData(p) + off;
    const uint32_t* dur_ptr =
        data.packed_total_ps_.inline_ps().PageData(p) + off;
    const uint32_t page_end_idx = static_cast<uint32_t>(idx + take);
    const bool fast_non_overlapping_level = scan_ctx.level_non_overlapping;

    auto try_consume_zoom_bin_run = [&](size_t from_j) -> size_t {
      PageBinRunAccum run_accum{
          .dom_dur_ps = dom_dur_ps,
          .dom_idx = acc.tiles.back().dominant_event_index,
          .weight_sum = acc.core.weight_sum,
          .r_sum = acc.core.r_sum,
          .g_sum = acc.core.g_sum,
          .b_sum = acc.core.b_sum,
      };
      const PageBinRunResult res = ConsumeNonOverlappingPageBinRun(
          idx, from_j, page_end_idx, safe_bin_end_rel_ps, lo_ptr, hi_ptr,
          dur_ptr, color_lookup, scan_ctx, fallback_color_fn, run_accum);
      if (res.run_end <= from_j) {
        return from_j;
      }
      dom_dur_ps = run_accum.dom_dur_ps;
      acc.tiles.back().dominant_event_index = run_accum.dom_idx;
      acc.core.weight_sum = run_accum.weight_sum;
      acc.core.r_sum = run_accum.r_sum;
      acc.core.g_sum = run_accum.g_sum;
      acc.core.b_sum = run_accum.b_sum;
      const Microseconds last_e =
          static_cast<double>(scan_ctx.origin_ps + res.last_end_rel_ps) / 1e6;
      prev_rel_ps = res.last_rel_ps;
      acc.tiles.back().max_end = std::max(acc.tiles.back().max_end, last_e);
      acc.tiles.back().count += static_cast<uint32_t>(res.run_end - from_j);
      acc.core.occ_dur += static_cast<double>(res.dur_sum_ps) / 1e6;
      acc.core.dom_dur = static_cast<double>(dom_dur_ps) / 1e6;
      return res.run_end;
    };

    size_t j = 0;
    if (fast_non_overlapping_level && acc.core.current_bin >= bin_begin) {
      DCHECK(!acc.tiles.empty());
      j = try_consume_zoom_bin_run(0);
    }

    for (; j < take; ++j) {
      const uint32_t cur_idx = static_cast<uint32_t>(idx + j);
      const uint64_t rel_ps = ReadEventRelPs(lo_ptr, hi_ptr, j, cur_idx,
                                             scan_ctx.start_ov, scan_ctx.it_s);
      const uint64_t abs_s_ps = scan_ctx.origin_ps + rel_ps;
      // Match `FlameChartTimelineData::EntryStartUs` (`/ 1e6`) bit-for-bit so
      // chunk selection and packed chunk building never disagree by 1 ULP on a
      // chunk boundary.
      const Microseconds s = static_cast<double>(abs_s_ps) / 1e6;
      int bin = acc.core.current_bin;
      if (acc.core.current_bin < bin_begin || rel_ps < prev_rel_ps ||
          rel_ps >= safe_bin_end_rel_ps) {
        bin = ClampBinIndex((s - level_min_ts) * inv_bin_width, num_bins);
        if (bin >= bin_end) {
          return;
        }
        if (bin < bin_begin) {
          continue;
        }
        safe_bin_end_rel_ps = ComputeSafeBinEndRelPs(
            bin, num_bins, level_min_ts, bin_width_us, scan_ctx.origin_ps);
      }
      prev_rel_ps = rel_ps;

      const uint64_t dur_ps =
          ReadEventDurPs(dur_ptr, j, cur_idx, scan_ctx.dur_ov, scan_ctx.it_d);
      const Microseconds d = static_cast<double>(dur_ps) / 1e6;
      const ResolvedEventColor resolved_color = ResolvePageEventColor(
          j, cur_idx, color_lookup, fallback_color_fn, color_cache);
      if (AddEventToZoomMipAccum(acc, static_cast<int>(cur_idx), s, d, bin,
                                 resolved_color)) {
        dom_dur_ps = dur_ps;
      }
      if (fast_non_overlapping_level && j + 1 < take) {
        j = try_consume_zoom_bin_run(j + 1) - 1;
      }
    }
    idx += take;
  }
}

void BuildZoomMipChunkFallback(const FlameChartTimelineData& data,
                               LevelEventsView events, int chunk_idx,
                               int bin_begin, int bin_end, int num_bins,
                               Microseconds level_min_ts, double inv_bin_width,
                               absl::FunctionRef<ImU32(int)> fallback_color_fn,
                               ZoomMipAccumState& acc) {
  DCHECK(data.all_levels_start_sorted);
  const size_t total_events = data.total_events();
  size_t scan_offset = 0;
  if (chunk_idx > 0) {
    scan_offset = FindFirstEventIndexAtOrAfterBin(
        data, events, level_min_ts, inv_bin_width, num_bins, bin_begin);
  }
  const auto process_event = [&](int idx) -> bool {
    const Microseconds s = data.EntryStartUs(static_cast<size_t>(idx));
    const int bin = ClampBinIndex((s - level_min_ts) * inv_bin_width, num_bins);
    if (bin >= bin_end) {
      return false;
    }
    if (bin < bin_begin) {
      return true;
    }
    AccumulateZoomMipEvent(acc, data, idx, s, bin, fallback_color_fn);
    return true;
  };
  if (events.is_contiguous()) {
    const size_t scan_begin = events.start_index() + scan_offset;
    const size_t scan_end =
        std::min(events.start_index() + events.size(), total_events);
    for (size_t i = scan_begin; i < scan_end; ++i) {
      if (!process_event(static_cast<int>(i))) {
        break;
      }
    }
  } else {
    const absl::Span<const int> indices = events.raw_span();
    for (size_t k = scan_offset; k < indices.size(); ++k) {
      const int idx = indices[k];
      if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
        continue;
      }
      if (!process_event(idx)) {
        break;
      }
    }
  }
}

struct MipBuilderState {
  bool active = false;
  int num_bins = 0;
  double inv_bin_width = 0.0;
  MipTileAccumCore core;
};

inline void FinalizeMipBuilderTile(
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels], int m) {
  FinalizeMipTileCore(states[m].core, pyramid.levels[m].tiles);
}

inline void AccumulateMipTileContribution(
    int bin, const MipTileContribution& contrib,
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels], int m) {
  MipTileAccumCore& core = states[m].core;
  std::vector<Timeline::LevelMipTile>& tiles = pyramid.levels[m].tiles;
  AccumulateMipTileCore(bin, contrib, core, tiles,
                        [&]() { FinalizeMipTileCore(core, tiles); });
}

int InitMipBuilderStates(
    absl::Span<const int> mip_bin_counts, size_t visible_event_count,
    Microseconds span, bool allow_coarse_downscale,
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels]) {
  int first_active_m = -1;
  for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
    int num_bins = mip_bin_counts[m];
    if (allow_coarse_downscale &&
        m == Timeline::LevelMipPyramid::kNumMipLevels - 1 &&
        static_cast<size_t>(num_bins) >= visible_event_count) {
      num_bins = std::max<int>(32, static_cast<int>(visible_event_count / 2));
    }
    if (static_cast<size_t>(num_bins) >= visible_event_count) {
      continue;
    }
    const Microseconds bin_width = span / static_cast<double>(num_bins);
    if (bin_width <= 0.0) {
      continue;
    }
    states[m].active = true;
    states[m].num_bins = num_bins;
    states[m].inv_bin_width = 1.0 / bin_width;
    pyramid.levels[m].bin_width_us = bin_width;
    pyramid.levels[m].tiles.reserve(
        std::min<size_t>(num_bins, visible_event_count));
    if (first_active_m == -1) {
      first_active_m = m;
    }
  }
  return first_active_m;
}

void FinalizeMipLevel(
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels], int m) {
  FinalizeMipBuilderTile(pyramid, states, m);
  Timeline::LevelMipLevel& mip = pyramid.levels[m];
  mip.tiles.shrink_to_fit();
  if (pyramid.raw_prefix_max_ends.empty()) {
    return;
  }
  bool has_non_monotonic_tile_end = false;
  Microseconds running_tile_max_end =
      std::numeric_limits<Microseconds>::lowest();
  for (const Timeline::LevelMipTile& tile : mip.tiles) {
    if (tile.max_end < running_tile_max_end) {
      has_non_monotonic_tile_end = true;
      break;
    }
    running_tile_max_end = std::max(running_tile_max_end, tile.max_end);
  }
  if (!has_non_monotonic_tile_end) {
    return;
  }
  mip.prefix_max_ends.reserve(mip.tiles.size());
  Microseconds prefix_max = std::numeric_limits<Microseconds>::lowest();
  for (const Timeline::LevelMipTile& tile : mip.tiles) {
    prefix_max = std::max(prefix_max, tile.max_end);
    mip.prefix_max_ends.push_back(prefix_max);
  }
  mip.prefix_max_ends.shrink_to_fit();
}

void RecolorCompactedPyramidTiles(const FlameChartTimelineData& data,
                                  const Group* grp,
                                  absl::Span<const ImU32> group_accent_colors,
                                  ImU32 default_trace_color,
                                  bool reset_gpu_offsets,
                                  absl::FunctionRef<ImU32(int)> lookup_color,
                                  Timeline::LevelMipPyramid& pyr) {
  ImU32 fallback_color = default_trace_color;
  if (grp != nullptr) {
    DCHECK(!data.groups.empty());
    const size_t group_idx = static_cast<size_t>(grp - data.groups.data());
    DCHECK_LT(group_idx, group_accent_colors.size());
    if (group_accent_colors[group_idx] != 0) {
      fallback_color = group_accent_colors[group_idx];
    }
  }
  for (Timeline::LevelMipLevel& mip : pyr.levels) {
    if (reset_gpu_offsets) {
      mip.gpu_instance_offset = UINT32_MAX;
    }
    for (Timeline::LevelMipTile& tile : mip.tiles) {
      tile.blended_color = (tile.dominant_event_index >= 0)
                               ? lookup_color(tile.dominant_event_index)
                               : fallback_color;
    }
  }
}

// Stack-local batch accumulator for `BuildMipPyramidPackedFastPath` that merges
// consecutive events falling into the same finest-tier bin before emitting one
// `MipTileContribution` across all MIP tiers.
struct PackedMipBatchAccumulator {
  bool fast_non_overlapping_level = false;
  Microseconds level_min_ts = 0.0;
  uint64_t origin_ps = 0;
  int num_bins0 = 0;
  double bin0_width_us = 0.0;
  double inv_bin0_width = 0.0;

  int bin0 = -1;
  Microseconds min_s = 0.0;
  uint64_t prev_rel_ps = 0;
  uint64_t max_end_abs_ps = 0;
  uint64_t occ_dur_ps = 0;
  uint64_t safe_end_rel_ps = 0;
  uint64_t dom_dur_ps = 0;
  Microseconds dom_dur = -1.0;
  int dom_idx = -1;
  ImU32 first_color = 0;
  double weight_sum = 0.0;
  double r_sum = 0.0;
  double g_sum = 0.0;
  double b_sum = 0.0;
  uint32_t count = 0;

  std::array<int, Timeline::LevelMipPyramid::kNumMipLevels> exact_bin;
  std::array<uint64_t, Timeline::LevelMipPyramid::kNumMipLevels>
      exact_max_end_abs_ps = {};
  std::array<uint64_t, Timeline::LevelMipPyramid::kNumMipLevels>
      exact_occ_delta_ps = {};

  PackedMipBatchAccumulator(bool fast_non_overlapping, Microseconds min_ts,
                            uint64_t origin_ps_val, Microseconds span,
                            int bins0)
      : fast_non_overlapping_level(fast_non_overlapping),
        level_min_ts(min_ts),
        origin_ps(origin_ps_val),
        num_bins0(bins0),
        bin0_width_us(span / static_cast<double>(bins0)),
        inv_bin0_width(1.0 / bin0_width_us) {
    absl::c_fill(exact_bin, -1);
  }

  inline void Flush(
      Timeline::LevelMipPyramid& pyramid,
      MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels]) {
    if (count == 0) return;
    const Microseconds batch_occ_dur = static_cast<double>(occ_dur_ps) * 1e-6;
    const Microseconds batch_max_e = static_cast<double>(max_end_abs_ps) * 1e-6;
    pyramid.level_min_ts = std::min(pyramid.level_min_ts, min_s);
    pyramid.level_max_ts = std::max(pyramid.level_max_ts, batch_max_e);
    pyramid.level_max_duration = std::max(pyramid.level_max_duration, dom_dur);

    MipTileContribution contrib{
        .min_start = min_s,
        .max_end = batch_max_e,
        .occupied_dur = batch_occ_dur,
        .dominant_dur = dom_dur,
        .dominant_event_index = dom_idx,
        .count = count,
        .initial_color = first_color,
        .weight_sum = weight_sum,
        .r_sum = r_sum,
        .g_sum = g_sum,
        .b_sum = b_sum,
    };
    for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
      if (!fast_non_overlapping_level) {
        contrib.occupied_dur =
            static_cast<double>(exact_occ_delta_ps[m]) * 1e-6;
        exact_occ_delta_ps[m] = 0;
      }
      AccumulateMipTileContribution(bin0 >> (2 * m), contrib, pyramid, states,
                                    m);
    }
    count = 0;
  }

  template <typename ScanCtx>
  inline size_t TryConsumePageBinRun(
      size_t page_base_idx, size_t run_begin, uint32_t page_end_idx,
      const uint32_t* lo_ptr, const uint16_t* hi_ptr, const uint32_t* dur_ptr,
      const PageColorLookup& color_lookup, ScanCtx& scan_ctx,
      absl::FunctionRef<ImU32(int)> fallback_color_fn) {
    PageBinRunAccum run_accum{
        .dom_dur_ps = dom_dur_ps,
        .dom_idx = dom_idx,
        .weight_sum = weight_sum,
        .r_sum = r_sum,
        .g_sum = g_sum,
        .b_sum = b_sum,
    };
    const PageBinRunResult res = ConsumeNonOverlappingPageBinRun(
        page_base_idx, run_begin, page_end_idx, safe_end_rel_ps, lo_ptr, hi_ptr,
        dur_ptr, color_lookup, scan_ctx, fallback_color_fn, run_accum);
    if (res.run_end <= run_begin) {
      return run_begin;
    }
    dom_dur_ps = run_accum.dom_dur_ps;
    dom_idx = run_accum.dom_idx;
    weight_sum = run_accum.weight_sum;
    r_sum = run_accum.r_sum;
    g_sum = run_accum.g_sum;
    b_sum = run_accum.b_sum;
    DCHECK_LE(res.last_end_rel_ps,
              std::numeric_limits<uint64_t>::max() - origin_ps);
    const uint64_t last_end_abs_ps = origin_ps + res.last_end_rel_ps;
    prev_rel_ps = res.last_rel_ps;
    max_end_abs_ps = std::max(max_end_abs_ps, last_end_abs_ps);
    occ_dur_ps += res.dur_sum_ps;
    dom_dur = static_cast<double>(dom_dur_ps) * 1e-6;
    count += static_cast<uint32_t>(res.run_end - run_begin);
    return res.run_end;
  }

  inline void AddEvent(
      uint32_t cur_idx, uint64_t rel_ps, uint64_t dur_ps,
      const ResolvedEventColor& resolved_color,
      Timeline::LevelMipPyramid& pyramid,
      MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels]) {
    const uint64_t abs_s_ps = origin_ps + rel_ps;
    DCHECK_LE(dur_ps, std::numeric_limits<uint64_t>::max() - abs_s_ps);
    const uint64_t abs_e_ps = abs_s_ps + dur_ps;
    const Microseconds d = static_cast<double>(dur_ps) * 1e-6;
    const double w = std::max(d, 1e-3);

    bool merge_into_batch = ABSL_PREDICT_TRUE(
        count > 0 && rel_ps >= prev_rel_ps && rel_ps < safe_end_rel_ps);
    Microseconds s = 0.0;
    int event_bin0 = bin0;
    if (!merge_into_batch) {
      s = static_cast<double>(abs_s_ps) * 1e-6;
      event_bin0 =
          ClampBinIndex((s - level_min_ts) * inv_bin0_width, num_bins0);
      merge_into_batch =
          (count > 0 && event_bin0 == bin0 && rel_ps >= prev_rel_ps);
    }
    if (merge_into_batch) {
      prev_rel_ps = rel_ps;
      max_end_abs_ps = std::max(max_end_abs_ps, abs_e_ps);
      if (fast_non_overlapping_level) {
        occ_dur_ps += dur_ps;
      } else {
        for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
          if (abs_e_ps > exact_max_end_abs_ps[m]) {
            const uint64_t clip_s_ps =
                std::max(abs_s_ps, exact_max_end_abs_ps[m]);
            exact_occ_delta_ps[m] += (abs_e_ps - clip_s_ps);
            exact_max_end_abs_ps[m] = abs_e_ps;
          }
        }
      }
      weight_sum += w;
      r_sum += resolved_color.r * w;
      g_sum += resolved_color.g * w;
      b_sum += resolved_color.b * w;
      if (d > dom_dur) {
        dom_dur = d;
        dom_dur_ps = dur_ps;
        dom_idx = static_cast<int>(cur_idx);
      }
      ++count;
      return;
    }

    Flush(pyramid, states);
    bin0 = event_bin0;
    min_s = s;
    prev_rel_ps = rel_ps;
    max_end_abs_ps = abs_e_ps;
    occ_dur_ps = dur_ps;
    if (!fast_non_overlapping_level) {
      for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
        const int bin_m = event_bin0 >> (2 * m);
        if (bin_m != exact_bin[m]) {
          exact_bin[m] = bin_m;
          exact_max_end_abs_ps[m] = abs_e_ps;
          exact_occ_delta_ps[m] = dur_ps;
        } else if (abs_e_ps > exact_max_end_abs_ps[m]) {
          const uint64_t clip_s_ps =
              std::max(abs_s_ps, exact_max_end_abs_ps[m]);
          exact_occ_delta_ps[m] = abs_e_ps - clip_s_ps;
          exact_max_end_abs_ps[m] = abs_e_ps;
        }
      }
    }
    safe_end_rel_ps = ComputeSafeBinEndRelPs(
        event_bin0, num_bins0, level_min_ts, bin0_width_us, origin_ps);
    dom_dur = d;
    dom_dur_ps = dur_ps;
    dom_idx = static_cast<int>(cur_idx);
    first_color = resolved_color.color;
    weight_sum = w;
    r_sum = resolved_color.r * w;
    g_sum = resolved_color.g * w;
    b_sum = resolved_color.b * w;
    count = 1;
  }
};

template <typename ScanCtx>
void BuildMipPyramidPackedFastPath(
    const FlameChartTimelineData& data, size_t contig_start, size_t contig_end,
    Microseconds level_min_ts, Microseconds span, int num_bins0,
    ScanCtx& scan_ctx,
    absl::FunctionRef<ImU32(int)> fallback_color_fn,
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels]) {
  WideColorCache color_cache;

  PackedMipBatchAccumulator batch(
      data.all_levels_start_sorted && scan_ctx.level_non_overlapping,
      level_min_ts, scan_ctx.origin_ps, span, num_bins0);

  for (size_t idx = contig_start; idx < contig_end;) {
    const size_t p = idx >> PagedPodArray<uint32_t>::kPageBits;
    const size_t off = idx & PagedPodArray<uint32_t>::kPageMask;
    const size_t max_take =
        std::min(contig_end - idx, PagedPodArray<uint32_t>::kPageSize - off);
    const CompactNamePageSlice name_slice = ResolveCompactNamePageSlice(
        scan_ctx.can_use_group_names, scan_ctx.wide_names, idx,
        scan_ctx.group_start_idx, scan_ctx.group_name_offset,
        data.compact_name_u16_, data.compact_name_u32_, max_take);
    const size_t take = name_slice.take;
    const PageColorLookup color_lookup{
        .name_u16_ptr = name_slice.name_u16_ptr,
        .name_u32_ptr = name_slice.name_u32_ptr,
        .local_color_lut = scan_ctx.local_color_lut,
        .colors = scan_ctx.colors,
    };
    const uint32_t* lo_ptr = data.packed_start_ps_.lo32().PageData(p) + off;
    const uint16_t* hi_ptr = data.packed_start_ps_.hi16().PageData(p) + off;
    const uint32_t* dur_ptr =
        data.packed_total_ps_.inline_ps().PageData(p) + off;
    const uint32_t page_end_idx = static_cast<uint32_t>(idx + take);

    size_t j = 0;
    if (batch.fast_non_overlapping_level && batch.count > 0) {
      j = batch.TryConsumePageBinRun(idx, /*run_begin=*/0, page_end_idx, lo_ptr,
                                     hi_ptr, dur_ptr, color_lookup, scan_ctx,
                                     fallback_color_fn);
    }

    for (; j < take; ++j) {
      const uint32_t cur_idx = static_cast<uint32_t>(idx + j);
      const uint64_t rel_ps = ReadEventRelPs(lo_ptr, hi_ptr, j, cur_idx,
                                             scan_ctx.start_ov, scan_ctx.it_s);
      const uint64_t dur_ps =
          ReadEventDurPs(dur_ptr, j, cur_idx, scan_ctx.dur_ov, scan_ctx.it_d);
      const ResolvedEventColor resolved_color = ResolvePageEventColor(
          j, cur_idx, color_lookup, fallback_color_fn, color_cache);

      batch.AddEvent(cur_idx, rel_ps, dur_ps, resolved_color, pyramid, states);
      if (batch.fast_non_overlapping_level && j + 1 < take) {
        const size_t run_end = batch.TryConsumePageBinRun(
            idx, j + 1, page_end_idx, lo_ptr, hi_ptr, dur_ptr, color_lookup,
            scan_ctx, fallback_color_fn);
        if (run_end > j + 1) {
          j = run_end - 1;
        }
      }
    }
    idx += take;
  }
  batch.Flush(pyramid, states);
}

size_t BuildMipPyramidFallback(
    const FlameChartTimelineData& data, bool contiguous, size_t contig_start,
    size_t contig_end, absl::Span<const int> indices, Microseconds level_min_ts,
    int first_active_m, absl::FunctionRef<ImU32(int)> fallback_color_fn,
    Timeline::LevelMipPyramid& pyramid,
    MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels]) {
  const size_t total_events = data.total_events();
  size_t actual_visible_count = 0;
  auto process_event = [&](int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
      return;
    }
    ++actual_visible_count;
    const Microseconds s = data.EntryStartUs(static_cast<size_t>(idx));
    const Microseconds d =
        ClampNonNegativeDuration(data.EntryTotalUs(static_cast<size_t>(idx)));
    const Microseconds e = s + d;
    pyramid.level_min_ts = std::min(pyramid.level_min_ts, s);
    pyramid.level_max_ts = std::max(pyramid.level_max_ts, e);
    pyramid.level_max_duration = std::max(pyramid.level_max_duration, d);
    const ImU32 c = fallback_color_fn(idx);
    const double w = std::max(d, 1e-3);
    const double cr = static_cast<double>((c >> IM_COL32_R_SHIFT) & 0xFF) * w;
    const double cg = static_cast<double>((c >> IM_COL32_G_SHIFT) & 0xFF) * w;
    const double cb = static_cast<double>((c >> IM_COL32_B_SHIFT) & 0xFF) * w;
    const Microseconds rel_s = s - level_min_ts;

    const MipTileContribution contrib{
        .min_start = s,
        .max_end = e,
        .occupied_dur = d,
        .dominant_dur = d,
        .dominant_event_index = idx,
        .count = 1,
        .initial_color = c,
        .weight_sum = w,
        .r_sum = cr,
        .g_sum = cg,
        .b_sum = cb,
    };
    for (int m = first_active_m; m < Timeline::LevelMipPyramid::kNumMipLevels;
         ++m) {
      const MipBuilderState& st = states[m];
      if (!st.active) continue;
      const int bin = ClampBinIndex(rel_s * st.inv_bin_width, st.num_bins);
      AccumulateMipTileContribution(bin, contrib, pyramid, states, m);
    }
  };

  if (contiguous) {
    for (size_t i = contig_start; i < contig_end; ++i) {
      process_event(static_cast<int>(i));
    }
  } else {
    for (int idx : indices) {
      process_event(idx);
    }
  }
  return actual_visible_count;
}

Microseconds ComputeLevelMaxDuration(const FlameChartTimelineData& data,
                                     bool contiguous, int first_idx,
                                     int last_idx,
                                     absl::Span<const int> indices) {
  const size_t total_events = data.total_events();
  Microseconds max_dur = 0.0;
  if (contiguous && first_idx >= 0 &&
      static_cast<size_t>(first_idx) < total_events) {
    DCHECK_GE(last_idx, first_idx);
    const size_t clamped_end =
        std::min(static_cast<size_t>(last_idx) + 1, total_events);
    for (size_t i = static_cast<size_t>(first_idx); i < clamped_end; ++i) {
      max_dur =
          std::max(max_dur, ClampNonNegativeDuration(data.EntryTotalUs(i)));
    }
    return max_dur;
  }
  for (int idx : indices) {
    if (idx >= 0 && static_cast<size_t>(idx) < total_events) {
      max_dur = std::max(max_dur, ClampNonNegativeDuration(data.EntryTotalUs(
                                      static_cast<size_t>(idx))));
    }
  }
  return max_dur;
}

// Populates and finalizes MIP tiers for one level using either
// `try_packed_fast_path` (when it returns true) or `BuildMipPyramidFallback`.
// Returns false if no tiers are active.
template <typename PackedFastPathFn>
bool BuildMipPyramidTiers(const FlameChartTimelineData& data,
                          absl::Span<const int> mip_bin_counts, bool contiguous,
                          size_t contig_start, size_t contig_end,
                          absl::Span<const int> indices, size_t raw_event_count,
                          Microseconds level_min_ts, Microseconds level_max_ts,
                          bool allow_coarse_downscale,
                          absl::FunctionRef<ImU32(int)> fallback_color_fn,
                          PackedFastPathFn&& try_packed_fast_path,
                          Timeline::LevelMipPyramid& pyramid) {
  MipBuilderState states[Timeline::LevelMipPyramid::kNumMipLevels];
  const int first_active_m = InitMipBuilderStates(
      mip_bin_counts, raw_event_count, level_max_ts - level_min_ts,
      allow_coarse_downscale, pyramid, states);
  if (first_active_m == -1) {
    return false;
  }
  pyramid.has_pyramid = true;
  pyramid.level_min_ts = level_min_ts;
  pyramid.level_max_ts = level_max_ts;
  size_t actual_visible_count = 0;
  if (!try_packed_fast_path(states, actual_visible_count)) {
    actual_visible_count = BuildMipPyramidFallback(
        data, contiguous, contig_start, contig_end, indices, level_min_ts,
        first_active_m, fallback_color_fn, pyramid, states);
  }
  pyramid.visible_event_count = actual_visible_count;
  for (int m = first_active_m; m < Timeline::LevelMipPyramid::kNumMipLevels;
       ++m) {
    DCHECK(states[m].active);
    FinalizeMipLevel(pyramid, states, m);
  }
  return true;
}

struct CompactionKeptEntries {
  EntryBitset kept_bits;
  std::vector<uint8_t> level_compacted;
};

// Short-lived O(1) index remapper backed by `kept_bits` and a 512-bit
// superblock `CompactionRankDirectory` (`606 KB` at `77.6M` events instead of
// allocating a `4 B/event` `old_to_new` vector of `310.5 MB`). `kept_bits`
// must outlive this remapper.
struct CompactionIndexRemapper {
  const EntryBitset* absl_nonnull kept_bits;
  absl::Span<const uint64_t> words;
  std::vector<uint32_t> rank_dir;
  size_t old_n = 0;
  size_t new_n = 0;

  static CompactionIndexRemapper Build(
      const EntryBitset* absl_nonnull kept_bits, size_t old_n) {
    const absl::Span<const uint64_t> words = kept_bits->words();
    return CompactionIndexRemapper{
        .kept_bits = kept_bits,
        .words = words,
        .rank_dir = CompactionRankDirectory::Build(
            words, words.size(),
            CompactionRankDirectory::TotalSentinel::kInclude),
        .old_n = old_n,
        .new_n = kept_bits->size(),
    };
  }

  size_t KeptBefore(size_t idx) const {
    return CompactionRankDirectory::RankOf(words, rank_dir, idx);
  }

  int MapOldIndexToNew(size_t old_idx) const {
    if (!kept_bits->ContainsIndex(old_idx)) {
      return -1;
    }
    return static_cast<int>(KeptBefore(old_idx));
  }

  int MapOldToNew(int old_idx) const {
    if (old_idx < 0) {
      return -1;
    }
    return MapOldIndexToNew(static_cast<size_t>(old_idx));
  }
};

bool IsVisibleExpandedFlameLevel(const FlameChartTimelineData& data,
                                 const std::vector<bool>& group_visible,
                                 int lvl) {
  if (static_cast<size_t>(lvl) >= data.level_to_group_index.size()) {
    return false;
  }
  const int32_t group_idx = data.level_to_group_index[lvl];
  // `RebuildLevelToGroupIndex()` writes either `-1` or a valid index into
  // `data.groups`, and `UpdateLevelPositions()` sizes `group_visible` to match.
  if (group_idx < 0) {
    return false;
  }
  DCHECK_LT(static_cast<size_t>(group_idx), data.groups.size());
  DCHECK_LT(static_cast<size_t>(group_idx), group_visible.size());
  if (!group_visible[static_cast<size_t>(group_idx)]) {
    return false;
  }
  const Group& group = data.groups[static_cast<size_t>(group_idx)];
  if (group.type != Group::Type::kFlame || group.has_children) {
    return false;
  }
  const bool is_expandable = internal::IsGroupExpandable(
      group, Timeline::GetNextGroupStartLevel(data, group_idx));
  return group.expanded || !is_expandable;
}

CompactionKeptEntries CollectCompactionKeptEntries(
    const FlameChartTimelineData& data,
    absl::Span<const Timeline::LevelMipPyramid> level_mip_pyramids,
    const std::vector<bool>& group_visible, size_t protected_raw_allowance,
    int selected_event_index, const EntryBitset& matching_event_indices,
    size_t old_n, bool had_contiguous) {
  CompactionKeptEntries result;
  result.kept_bits.ResizeZeroed(old_n);
  auto keep_if_valid = [&](int idx) {
    if (idx >= 0 && static_cast<size_t>(idx) < old_n) {
      result.kept_bits.InsertReserved(static_cast<size_t>(idx));
    }
  };
  keep_if_valid(selected_event_index);
  matching_event_indices.ForEachSetBit(keep_if_valid);

  const int total_lvls = data.total_levels();
  // Protect raw rects strictly on visible expanded leaf flame tracks up to
  // `protected_raw_allowance`. Collapsed multi-level tracks and collapsed
  // processes always compact to MIP tiles so retained entries stay bounded and
  // overview stashing keeps observing compacted levels. Prioritize expanded
  // levels across three tiers so sparse tracks avoid snapping onto coarse
  // summary tiles when many tracks are expanded:
  //   0: coarsest tier only (`levels[1]` empty, <= 512 rects),
  //   1: missing finest tier (`levels[0]` empty, 513..2048 rects),
  //   2: full MIP pyramid (`> 2048` rects).
  static_assert(Timeline::LevelMipPyramid::kNumMipLevels >= 2);
  auto protection_bucket = [](const Timeline::LevelMipPyramid& pyramid) {
    if (pyramid.levels[1].tiles.empty()) {
      return 0;
    }
    if (pyramid.levels[0].tiles.empty()) {
      return 1;
    }
    return 2;
  };
  std::vector<uint8_t> level_protected;
  if (protected_raw_allowance > 0 && total_lvls > 0) {
    level_protected.assign(total_lvls, 0);
    size_t remaining_allowance = protected_raw_allowance;
    for (int bucket = 0; bucket < 3 && remaining_allowance > 0; ++bucket) {
      for (int lvl = 0; lvl < total_lvls && remaining_allowance > 0; ++lvl) {
        if (!level_mip_pyramids[lvl].has_pyramid) {
          continue;
        }
        if (protection_bucket(level_mip_pyramids[lvl]) != bucket) {
          continue;
        }
        if (!IsVisibleExpandedFlameLevel(data, group_visible, lvl)) {
          continue;
        }
        const size_t count = data.LevelEventCount(lvl);
        if (count <= remaining_allowance) {
          level_protected[lvl] = 1;
          remaining_allowance -= count;
        }
      }
    }
  }

  result.level_compacted.assign(total_lvls, 0);
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    // `BuildLevelMipPyramidForLevel()` only sets `has_pyramid` when the level
    // has at least `kMinEventsForMipPyramid` events.
    if (!level_mip_pyramids[lvl].has_pyramid ||
        (!level_protected.empty() && level_protected[lvl])) {
      if (had_contiguous) {
        const size_t start = data.level_offsets[lvl];
        const size_t end = std::min(data.level_offsets[lvl + 1], old_n);
        result.kept_bits.InsertRange(start, end);
      } else {
        for (const int idx : data.level_events(lvl)) {
          keep_if_valid(idx);
        }
      }
      continue;
    }
    result.level_compacted[lvl] = 1;
    for (const Timeline::LevelMipLevel& mip : level_mip_pyramids[lvl].levels) {
      for (const Timeline::LevelMipTile& tile : mip.tiles) {
        keep_if_valid(tile.dominant_event_index);
      }
    }
    if (had_contiguous) {
      const size_t start = data.level_offsets[lvl];
      const size_t end = std::min(data.level_offsets[lvl + 1], old_n);
      result.kept_bits.InsertReserved(start);
      result.kept_bits.InsertReserved(end - 1);
    } else {
      // `has_pyramid` with uncompacted raw events guarantees non-empty indices.
      const absl::Span<const int> indices = data.level_events(lvl);
      keep_if_valid(indices.front());
      keep_if_valid(indices.back());
    }
  }
  return result;
}

void CompactDenseAndPackedColumns(FlameChartTimelineData& data,
                                  std::vector<ImU32>& entry_colors,
                                  std::vector<ImU32>& xla_ops_entry_colors,
                                  const EntryBitset& kept_bits, size_t old_n,
                                  size_t new_n) {
  auto compact_vec = [&](auto& vec) {
    if (vec.size() != old_n) {
      return;
    }
    using T = typename std::decay_t<decltype(vec)>::value_type;
    std::vector<T> out;
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    out.reserve(new_n);
    kept_bits.ForEachSetBit([&](int idx) {
      out.push_back(std::move(vec[static_cast<size_t>(idx)]));
    });
    vec.swap(out);
  };
  auto compact_packed_col = [&](auto& col) {
    if (col.size() != old_n) {
      return;
    }
    std::decay_t<decltype(col)> remapped;
    // NOMUTANTS(SBR): Packed column capacity preallocation hint only.
    remapped.Reserve(new_n);
    kept_bits.ForEachSetBit(
        [&](int idx) { remapped.PushBack(col.Get(static_cast<size_t>(idx))); });
    // NOMUTANTS(SBR): Packed column capacity release hint only.
    remapped.shrink_to_fit();
    col = std::move(remapped);
  };

  data.ForEachEntryColumn(compact_vec);
  compact_packed_col(data.packed_start_ps_);
  compact_packed_col(data.packed_total_ps_);
  if (data.interned_string_pool.empty()) {
    compact_vec(entry_colors);
    compact_vec(xla_ops_entry_colors);
  }
}

template <typename RunsType, typename ValueAccessor>
void RemapCompactedRuns(RunsType& runs, const CompactionIndexRemapper& remapper,
                        ValueAccessor value_of) {
  if (runs.empty()) {
    return;
  }
  RunsType remapped;
  for (const typename RunsType::Run& run : runs.runs()) {
    remapped.AppendRange(remapper.KeptBefore(run.begin),
                         remapper.KeptBefore(run.end), value_of(run));
  }
  runs = std::move(remapped);
}

void CompactSparseMetadataAndRuns(FlameChartTimelineData& data,
                                  const CompactionIndexRemapper& remapper) {
  // Count exact surviving entries before reserving remapped SwissTables so
  // post-compaction maps release excess capacity instead of pinning it.
  data.ForEachSparseEntryMap([&](auto& sparse_map) {
    if (sparse_map.empty()) {
      return;
    }
    using Map = std::decay_t<decltype(sparse_map)>;
    using Key = typename Map::key_type;
    auto map_key = [&](Key old_idx) -> int {
      if constexpr (std::is_signed_v<Key>) {
        if (old_idx < 0) return -1;
      }
      return remapper.MapOldIndexToNew(static_cast<size_t>(old_idx));
    };
    size_t surviving = 0;
    for (const auto& [old_idx, value] : sparse_map) {
      if (map_key(old_idx) >= 0) {
        ++surviving;
      }
    }
    if (surviving == 0) {
      internal::ReleaseContainer(sparse_map);
      return;
    }
    Map remapped;
    // NOMUTANTS(SBR): SwissTable capacity preallocation hint only.
    remapped.reserve(surviving);
    for (auto& [old_idx, value] : sparse_map) {
      const int mapped = map_key(old_idx);
      if (mapped >= 0) {
        remapped.try_emplace(static_cast<Key>(mapped), std::move(value));
      }
    }
    sparse_map = std::move(remapped);
  });

  data.non_zero_uids_by_event_index.RemapCompacted(
      *remapper.kept_bits, remapper.rank_dir, remapper.old_n);

  RemapCompactedRuns(data.sparse_entry_group_ids, remapper,
                     [](const GroupIdRuns::Run& run) { return run.group_id; });
  RemapCompactedRuns(data.sparse_entry_hlo_module_indices, remapper,
                     [](const IndexRuns::Run& run) { return run.value; });
  RemapCompactedRuns(data.sparse_entry_hlo_op_indices, remapper,
                     [](const IndexRuns::Run& run) { return run.value; });
  RemapCompactedRuns(data.serial_present_runs, remapper,
                     [](const IndexRuns::Run& run) { return run.value; });

  if (!data.sparse_self_times.empty()) {
    SparseSelfTimes remapped;
    size_t new_idx = 0;
    remapper.kept_bits->ForEachSetBit([&](int idx) {
      if (const std::optional<uint64_t> self_ps =
              data.sparse_self_times.FindPs(static_cast<size_t>(idx));
          self_ps.has_value()) {
        remapped.AppendPs(new_idx, *self_ps);
      }
      ++new_idx;
    });
    remapped.Seal(remapper.new_n);
    data.sparse_self_times = std::move(remapped);
  }

  if (!data.hlo_track_rules.empty()) {
    std::vector<FlameChartTimelineData::HloTrackRule> remapped_rules;
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    remapped_rules.reserve(data.hlo_track_rules.size());
    for (FlameChartTimelineData::HloTrackRule rule : data.hlo_track_rules) {
      rule.begin_entry = remapper.KeptBefore(rule.begin_entry);
      rule.end_entry = remapper.KeptBefore(rule.end_entry);
      if (rule.begin_entry < rule.end_entry) {
        remapped_rules.push_back(rule);
      }
    }
    data.hlo_track_rules.swap(remapped_rules);
  }
}

template <typename NameIdType>
size_t AppendCompactedGroupNames(const PagedPodArray<NameIdType>& src,
                                 PagedPodArray<NameIdType>& dst,
                                 const EntryBitset& kept_bits,
                                 size_t old_group_start, size_t clamped_end,
                                 size_t old_name_offset) {
  const size_t new_offset = dst.size();
  kept_bits.ForEachSetBitInRange(old_group_start, clamped_end, [&](size_t idx) {
    const size_t pos = old_name_offset + (idx - old_group_start);
    if (pos < src.size()) {
      dst.push_back(src[pos]);
    }
  });
  return new_offset;
}

void CompactGroupCompactNames(FlameChartTimelineData& data,
                              const EntryBitset& kept_bits, size_t old_n,
                              size_t new_n) {
  if (data.compact_name_u16_.empty() && data.compact_name_u32_.empty()) {
    return;
  }
  PagedPodArray<uint16_t> new_compact_name_u16;
  PagedPodArray<uint32_t> new_compact_name_u32;
  if (data.groups.empty()) {
    // NOMUTANTS(SBR): Paged array capacity preallocation hint only.
    new_compact_name_u32.reserve(new_n);
    kept_bits.ForEachSetBit([&](int idx) {
      const size_t i = static_cast<size_t>(idx);
      if (i < data.compact_name_u32_.size()) {
        new_compact_name_u32.push_back(data.compact_name_u32_[i]);
      }
    });
  } else {
    for (Group& grp : data.groups) {
      if (grp.type != Group::Type::kFlame || grp.has_children ||
          !grp.child_indices.empty()) {
        continue;
      }
      if (static_cast<size_t>(grp.start_level) >= data.level_offsets.size()) {
        continue;
      }
      const size_t old_group_start =
          data.level_offsets[static_cast<size_t>(grp.start_level)];
      // `NormalizeGroupHierarchyMetadata()` backfills `level_count >= 1` on
      // every loaded timeline.
      const size_t end_level = static_cast<size_t>(grp.start_level) +
                               static_cast<size_t>(grp.level_count);
      const size_t old_group_end = (end_level < data.level_offsets.size())
                                       ? data.level_offsets[end_level]
                                       : old_n;
      const size_t clamped_end = std::min(old_group_end, old_n);
      if (grp.wide_name_ids) {
        grp.name_offset = AppendCompactedGroupNames(
            data.compact_name_u32_, new_compact_name_u32, kept_bits,
            old_group_start, clamped_end, grp.name_offset);
      } else {
        grp.name_offset = AppendCompactedGroupNames(
            data.compact_name_u16_, new_compact_name_u16, kept_bits,
            old_group_start, clamped_end, grp.name_offset);
      }
    }
  }
  new_compact_name_u16.shrink_to_fit();
  // NOMUTANTS(SBR): Paged array capacity release hint only.
  new_compact_name_u32.shrink_to_fit();
  data.compact_name_u16_ = std::move(new_compact_name_u16);
  data.compact_name_u32_ = std::move(new_compact_name_u32);
}

void RebuildCompactedLevelOffsets(FlameChartTimelineData& data,
                                  const CompactionIndexRemapper& remapper,
                                  bool had_contiguous) {
  const int total_lvls = data.total_levels();
  std::vector<size_t> new_level_offsets(total_lvls + 1, 0);
  std::vector<int> new_level_event_indices;
  if (!had_contiguous) {
    // NOMUTANTS(SBR): Vector capacity preallocation hint only.
    new_level_event_indices.reserve(remapper.new_n);
  }
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    if (had_contiguous) {
      new_level_offsets[lvl] = remapper.KeptBefore(data.level_offsets[lvl]);
    } else {
      new_level_offsets[lvl] = new_level_event_indices.size();
      for (int idx : data.level_events(lvl)) {
        const int mapped = remapper.MapOldToNew(idx);
        if (mapped >= 0) {
          new_level_event_indices.push_back(mapped);
        }
      }
    }
  }
  new_level_offsets[total_lvls] =
      had_contiguous ? remapper.new_n : new_level_event_indices.size();
  data.level_offsets.swap(new_level_offsets);
  internal::ReleaseContainer(data.level_stats);
  if (!had_contiguous) {
    data.level_event_indices.swap(new_level_event_indices);
  } else {
    internal::ReleaseContainer(data.level_event_indices);
    internal::ReleaseContainer(data.entry_levels);
  }
}

void RemapMipPyramidsAfterCompaction(
    const FlameChartTimelineData& data, const CompactionIndexRemapper& remapper,
    absl::Span<const uint8_t> level_compacted,
    std::vector<Timeline::LevelMipPyramid>& level_mip_pyramids) {
  const int total_lvls = data.total_levels();
  DCHECK_EQ(level_mip_pyramids.size(), static_cast<size_t>(total_lvls));
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    Timeline::LevelMipPyramid& pyramid = level_mip_pyramids[lvl];
    if (level_compacted[lvl]) {
      pyramid.raw_events_compacted = true;
      for (int m = 0; m < Timeline::LevelMipPyramid::kNumMipLevels; ++m) {
        pyramid.levels[m].gpu_instance_offset = UINT32_MAX;
      }
    }
    if (!pyramid.raw_prefix_max_ends.empty()) {
      PopulateLevelRawPrefixMaxEnds(data, lvl, pyramid.raw_prefix_max_ends);
    }
    for (Timeline::LevelMipLevel& mip : pyramid.levels) {
      for (Timeline::LevelMipTile& tile : mip.tiles) {
        tile.dominant_event_index =
            remapper.MapOldToNew(tile.dominant_event_index);
      }
    }
  }
}

void RemapEventIndexList(const CompactionIndexRemapper& remapper,
                         std::vector<int>& indices) {
  std::vector<int> remapped;
  // NOMUTANTS(SBR): Vector capacity preallocation hint only.
  remapped.reserve(indices.size());
  for (const int idx : indices) {
    const int mapped = remapper.MapOldToNew(idx);
    if (mapped >= 0) {
      remapped.push_back(mapped);
    }
  }
  indices.swap(remapped);
}

void RemapEntryBitset(const CompactionIndexRemapper& remapper,
                      EntryBitset& bitset) {
  if (bitset.empty()) {
    return;
  }
  EntryBitset remapped;
  // NOMUTANTS(SBR): Bitset capacity preallocation hint only.
  remapped.reserve(remapper.new_n);
  bitset.ForEachSetBit([&](int idx) {
    const int mapped = remapper.MapOldToNew(idx);
    if (mapped >= 0) {
      remapped.insert(mapped);
    }
  });
  bitset = std::move(remapped);
}

struct ProcessRangeBounds {
  Microseconds min_ts = std::numeric_limits<Microseconds>::max();
  Microseconds max_ts = std::numeric_limits<Microseconds>::lowest();
  size_t event_count = 0;
};

template <typename Fn>
inline void ForEachValidLevelEventIndex(const FlameChartTimelineData& data,
                                        int lvl, Fn&& fn) {
  if (data.HasContiguousLevelOrder()) {
    const size_t lvl_start = data.level_offsets[lvl];
    const size_t lvl_end = data.level_offsets[lvl + 1];
    for (size_t idx = lvl_start; idx < lvl_end; ++idx) {
      fn(idx);
    }
    return;
  }
  const size_t total_events = data.total_events();
  for (int idx : data.level_events(lvl)) {
    if (static_cast<size_t>(idx) >= total_events) {
      continue;
    }
    fn(static_cast<size_t>(idx));
  }
}

inline bool IsFlameProcessGroup(const Group& group) {
  return group.nesting_level == kProcessNestingLevel &&
         group.type == Group::Type::kFlame;
}

int FindProcessGroupIndexForRange(const FlameChartTimelineData& data,
                                  int proc_start, int proc_end) {
  for (size_t group_index = 0; group_index < data.groups.size();
       ++group_index) {
    const Group& group = data.groups[group_index];
    if (!IsFlameProcessGroup(group) || group.start_level != proc_start) {
      continue;
    }
    if (internal::GetProcessEndLevel(data, group_index) == proc_end) {
      return static_cast<int>(group_index);
    }
  }
  return -1;
}

ProcessRangeBounds CollectProcessRangeBounds(
    const FlameChartTimelineData& data,
    absl::Span<const Timeline::LevelMipPyramid> level_mip_pyramids,
    int proc_start, int proc_end) {
  ProcessRangeBounds bounds;
  const auto record_event = [&](size_t idx) {
    const Microseconds s = data.EntryStartUs(idx);
    if (!std::isfinite(s)) {
      return;
    }
    ++bounds.event_count;
    bounds.min_ts = std::min(bounds.min_ts, s);
    bounds.max_ts = std::max(
        bounds.max_ts, s + ClampNonNegativeDuration(data.EntryTotalUs(idx)));
  };
  for (int lvl = proc_start; lvl < proc_end; ++lvl) {
    if (static_cast<size_t>(lvl) < data.level_stats.size()) {
      const FlameChartTimelineData::LevelStats& ls = data.level_stats[lvl];
      if (ls.count == data.LevelEventCount(lvl)) {
        if (ls.count > 0) {
          bounds.event_count += ls.count;
          bounds.min_ts = std::min(bounds.min_ts,
                                   static_cast<double>(ls.min_start_ps) * 1e-6);
          bounds.max_ts = std::max(bounds.max_ts,
                                   static_cast<double>(ls.max_end_ps) * 1e-6);
        }
        continue;
      }
    }
    if (static_cast<size_t>(lvl) < level_mip_pyramids.size()) {
      const Timeline::LevelMipPyramid& lpyr = level_mip_pyramids[lvl];
      if (lpyr.has_pyramid && !lpyr.raw_events_compacted && lpyr.is_built &&
          lpyr.visible_event_count > 0) {
        bounds.event_count += lpyr.visible_event_count;
        bounds.min_ts = std::min(bounds.min_ts, lpyr.level_min_ts);
        bounds.max_ts = std::max(bounds.max_ts, lpyr.level_max_ts);
        continue;
      }
    }
    ForEachValidLevelEventIndex(data, lvl, record_event);
  }
  return bounds;
}

template <typename AccumulateSpanFn>
inline void AccumulateNonOverlappingProcessPage(
    size_t page_base_idx, size_t take, uint32_t page_end_idx,
    const uint32_t* lo_ptr, const uint16_t* hi_ptr, const uint32_t* dur_ptr,
    uint64_t origin_ps, Microseconds proc_min_ts, double bw0, double inv_bw0,
    int num_bins0, PackedOverflowCursors& cursors, std::vector<float>& bins0,
    AccumulateSpanFn&& accumulate_span) {
  for (size_t j = 0; j < take; ++j) {
    const uint32_t cur_idx = static_cast<uint32_t>(page_base_idx + j);
    const uint64_t inline_rel_ps = ReadInlineRelPs(lo_ptr, hi_ptr, j);
    const uint32_t dur_raw = dur_ptr[j];
    if (ABSL_PREDICT_FALSE(inline_rel_ps ==
                               PackedUint48Column::kEscapeSentinel ||
                           dur_raw == EscapeCodedPsColumn::kEscapeSentinel)) {
      const uint64_t rel_ps = ReadEventRelPs(lo_ptr, hi_ptr, j, cur_idx,
                                             cursors.start_ov, cursors.it_s);
      const uint64_t dur_ps =
          ReadEventDurPs(dur_ptr, j, cur_idx, cursors.dur_ov, cursors.it_d);
      if (dur_ps != 0) {
        accumulate_span(static_cast<double>(origin_ps + rel_ps) * 1e-6,
                        static_cast<double>(dur_ps) * 1e-6);
      }
      continue;
    }
    const Microseconds s =
        static_cast<double>(origin_ps + inline_rel_ps) * 1e-6;
    const int b0 = ClampBinIndex((s - proc_min_ts) * inv_bw0, num_bins0);
    const Microseconds b0_end = proc_min_ts + (b0 + 1) * bw0;
    const uint64_t safe_end_rel_ps =
        ComputeSafeBinEndRelPs(b0, num_bins0, proc_min_ts, bw0, origin_ps);
    const size_t ov_end = NextOverflowFreePageEnd(
        page_base_idx, j + 1, page_end_idx, cursors.start_ov, cursors.dur_ov,
        cursors.it_s, cursors.it_d);
    const size_t run_end =
        FindPageBinRunEnd(lo_ptr, hi_ptr, j + 1, ov_end, safe_end_rel_ps);
    if (run_end <= j + 1) {
      if (dur_raw != 0) {
        accumulate_span(s, static_cast<double>(dur_raw) * 1e-6);
      }
      continue;
    }
    const size_t last_k = run_end - 1;
    const uint64_t last_rel_ps = ReadInlineRelPs(lo_ptr, hi_ptr, last_k);
    const Microseconds last_s =
        static_cast<double>(origin_ps + last_rel_ps) * 1e-6;
    const Microseconds last_d = static_cast<double>(dur_ptr[last_k]) * 1e-6;
    const bool last_fits_in_bin = (last_s + last_d <= b0_end);
    const size_t simd_end_k = last_fits_in_bin ? last_k : (last_k - 1);
    const uint64_t simd_end_rel_ps =
        (last_fits_in_bin ? last_rel_ps
                          : ReadInlineRelPs(lo_ptr, hi_ptr, simd_end_k)) +
        dur_ptr[simd_end_k];
    // NOMUTANTS(ROR): Defensive uint64 underflow guard; sorted
    // non-overlapping inputs guarantee end >= start.
    const uint64_t span_cap_ps = simd_end_rel_ps >= inline_rel_ps
                                     ? (simd_end_rel_ps - inline_rel_ps)
                                     : std::numeric_limits<uint64_t>::max();
    const uint64_t sum_ps =
        std::min(ScanNonOverlappingDurations</*kTrackMax=*/false>(
                     dur_ptr, j, simd_end_k + 1)
                     .dur_sum_ps,
                 span_cap_ps);
    bins0[b0] += static_cast<float>(static_cast<double>(sum_ps) * 1e-6);
    if (!last_fits_in_bin) {
      accumulate_span(last_s, last_d);
    }
    j = last_k;
  }
}

template <typename AccumulateSpanFn>
void AccumulateProcessUtilizationPackedFastPath(
    const FlameChartTimelineData& data, int proc_start, int proc_end,
    Microseconds proc_min_ts, double bw0, double inv_bw0, int num_bins0,
    std::vector<float>& bins0, AccumulateSpanFn&& accumulate_span) {
  DCHECK_GE(proc_start, 0);
  DCHECK_LT(proc_start, proc_end);
  DCHECK_LT(static_cast<size_t>(proc_end), data.level_offsets.size());
  PackedOverflowCursors cursors =
      InitPackedOverflowCursors(data, data.level_offsets[proc_start]);
  const uint64_t origin_ps = data.time_origin_ps;
  for (int lvl = proc_start; lvl < proc_end; ++lvl) {
    const size_t lvl_begin = data.level_offsets[lvl];
    const size_t lvl_end = data.level_offsets[lvl + 1];
    if (lvl_begin >= lvl_end) continue;
    const bool level_non_overlapping =
        static_cast<size_t>(lvl) < data.level_stats.size() &&
        data.level_stats[lvl].non_overlapping;
    for (size_t idx = lvl_begin; idx < lvl_end;) {
      const size_t p = idx >> PagedPodArray<uint32_t>::kPageBits;
      const size_t off = idx & PagedPodArray<uint32_t>::kPageMask;
      const size_t take =
          std::min(lvl_end - idx, PagedPodArray<uint32_t>::kPageSize - off);
      const uint32_t* lo_ptr = data.packed_start_ps_.lo32().PageData(p) + off;
      const uint16_t* hi_ptr = data.packed_start_ps_.hi16().PageData(p) + off;
      const uint32_t* dur_ptr =
          data.packed_total_ps_.inline_ps().PageData(p) + off;
      const uint32_t page_end_idx = static_cast<uint32_t>(idx + take);
      if (data.all_levels_start_sorted && level_non_overlapping) {
        AccumulateNonOverlappingProcessPage(
            idx, take, page_end_idx, lo_ptr, hi_ptr, dur_ptr, origin_ps,
            proc_min_ts, bw0, inv_bw0, num_bins0, cursors, bins0,
            accumulate_span);
        idx += take;
        continue;
      }
      for (size_t j = 0; j < take; ++j) {
        const uint32_t dur_raw = dur_ptr[j];
        if (dur_raw == 0) continue;
        const uint32_t cur_idx = static_cast<uint32_t>(idx + j);
        const uint64_t dur_ps =
            ReadEventDurPs(dur_ptr, j, cur_idx, cursors.dur_ov, cursors.it_d);
        const uint64_t rel_ps = ReadEventRelPs(lo_ptr, hi_ptr, j, cur_idx,
                                               cursors.start_ov, cursors.it_s);
        accumulate_span(static_cast<double>(origin_ps + rel_ps) * 1e-6,
                        static_cast<double>(dur_ps) * 1e-6);
      }
      idx += take;
    }
  }
}

}  // namespace

void Timeline::RecolorSavedFullOverviewPyramids(ColorRecolorScope scope) {
  if (!saved_full_overview_.has_value()) {
    return;
  }
  const FlameChartTimelineData& data = saved_full_overview_->data;
  const std::vector<ImU32>& colors = saved_full_overview_->entry_colors;
  const std::vector<ImU32>& accents = saved_full_overview_->group_accent_colors;
  std::vector<LevelMipPyramid>& pyramids =
      saved_full_overview_->level_mip_pyramids;
  const int num_levels = data.total_levels();
  DCHECK_EQ(pyramids.size(), static_cast<size_t>(num_levels));
  const bool contiguous = data.HasContiguousLevelOrder();
  const ImU32 default_trace_color = DefaultTraceColor(palette_);
  const internal::OpCategoryColorContext saved_op_category_ctx{
      .xla_ops_entry_colors = &saved_full_overview_->xla_ops_entry_colors,
      .op_name_to_category = &op_name_to_category_,
      .active = IsOpCategoryColoringActive(),
      .version_matches =
          saved_full_overview_->cached_op_category_version ==
              op_category_version_ &&
          !IsOpCategoryPaletteVersionStale(
              saved_full_overview_->cached_palette_op_category_version),
  };
  const internal::EventColorLookup lookup_saved_color(
      data, colors, saved_full_overview_->cached_trace_colors_version, palette_,
      saved_op_category_ctx);

  for (int lvl = 0; lvl < num_levels; ++lvl) {
    LevelMipPyramid& pyr = pyramids[lvl];
    const Group* const grp = data.FindGroupForLevel(lvl);
    if (scope == ColorRecolorScope::kXlaOpsOnly &&
        !internal::IsXlaOpsGroup(grp)) {
      continue;
    }
    if (pyr.raw_events_compacted) {
      RecolorCompactedPyramidTiles(
          data, grp, accents, default_trace_color,
          /*reset_gpu_offsets=*/true,
          [&](int event_idx) { return lookup_saved_color(grp, event_idx); },
          pyr);
      continue;
    }

    if (!pyr.has_pyramid) {
      continue;
    }
    const bool prev_is_built = pyr.is_built;
    const Microseconds level_min_ts = pyr.level_min_ts;
    const Microseconds level_max_ts = pyr.level_max_ts;
    const Microseconds prev_max_duration = pyr.level_max_duration;
    const bool prev_has_instant_events = pyr.has_instant_events;
    std::vector<Microseconds> raw_prefix_max_ends =
        std::move(pyr.raw_prefix_max_ends);
    pyr = LevelMipPyramid{};
    pyr.is_built = prev_is_built;
    pyr.has_instant_events = prev_has_instant_events;
    pyr.raw_prefix_max_ends = std::move(raw_prefix_max_ends);
    const auto [contig_start, contig_end] =
        contiguous ? data.LevelEventRange(lvl)
                   : std::pair<size_t, size_t>{0, 0};
    const absl::Span<const int> indices =
        contiguous ? absl::Span<const int>{} : data.level_events(lvl);
    const size_t raw_event_count =
        contiguous ? (contig_end - contig_start) : indices.size();
    // `pyr.has_pyramid` is already true, so retain coarse downscaling for
    // `<= kMipBinCounts[kNumMipLevels - 1]`-event levels even when
    // `saved_full_overview_->is_compacted` is false (no-op for larger levels).
    if (!BuildMipPyramidTiers(
            data, kMipBinCounts, contiguous, contig_start, contig_end, indices,
            raw_event_count, level_min_ts, level_max_ts,
            /*allow_coarse_downscale=*/true,
            [&](int event_idx) { return lookup_saved_color(grp, event_idx); },
            [](MipBuilderState*, size_t&) { return false; }, pyr)) {
      pyr.level_max_duration = prev_max_duration;
    }
  }
}

bool Timeline::ShouldEagerlyBuildMipPyramids() const {
  // Small traces and already-compacted views build all level pyramids up front;
  // larger raw traces defer per-level pyramid builds until first draw.
  return timeline_data_.total_events() <= kEagerMipEventThreshold ||
         is_compacted_;
}

void Timeline::RecolorMipAndEntryColorsOnPaletteChange() {
  const size_t expected_colors_size =
      !timeline_data_.interned_string_pool.empty()
          ? timeline_data_.interned_string_pool.size()
          : timeline_data_.entry_names.size();
  const bool live_trace_colors_stale =
      IsTraceColorsCacheStale() ||
      entry_colors_.size() != expected_colors_size ||
      group_accent_colors_.size() != timeline_data_.groups.size();
  const ColorRecolorScope scope = live_trace_colors_stale
                                      ? ColorRecolorScope::kAllTracks
                                      : ColorRecolorScope::kXlaOpsOnly;
  if (scope == ColorRecolorScope::kAllTracks) {
    ClearZoomMipCache();
  } else {
    ClearZoomMipCacheForXlaOps();
  }
  RebuildEntryColors(scope);
  const std::optional<ColorRecolorScope> saved_recolor_scope =
      RecolorSavedFullOverviewIfNeeded();
  const int num_levels = timeline_data_.total_levels();
  const bool eager_build = ShouldEagerlyBuildMipPyramids();
  level_mip_pyramids_.resize(num_levels);
  const ImU32 default_trace_color = DefaultTraceColor(palette_);
  for (int lvl = 0; lvl < num_levels; ++lvl) {
    const Group* const grp = timeline_data_.FindGroupForLevel(lvl);
    if (scope == ColorRecolorScope::kXlaOpsOnly &&
        !internal::IsXlaOpsGroup(grp)) {
      continue;
    }
    LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    if (pyr.raw_events_compacted) {
      RecolorCompactedPyramidTiles(
          timeline_data_, grp, group_accent_colors_, default_trace_color,
          /*reset_gpu_offsets=*/false,
          [this, grp](int event_idx) { return GetEventColor(grp, event_idx); },
          pyr);
    } else if (eager_build || pyr.is_built) {
      BuildLevelMipPyramidForLevel(lvl,
                                   /*force_coarse_downscale=*/pyr.has_pyramid);
    }
  }
  const ColorRecolorScope borrow_scope =
      (scope == ColorRecolorScope::kAllTracks ||
       saved_recolor_scope == ColorRecolorScope::kAllTracks)
          ? ColorRecolorScope::kAllTracks
          : ColorRecolorScope::kXlaOpsOnly;
  BorrowOverviewMipPyramids(borrow_scope);
}

void Timeline::RefreshMipAndEntryColorsOnPaletteChange() {
  RecolorMipAndEntryColorsOnPaletteChange();
  UploadGpuFlameInstances();
}

void Timeline::BuildLevelMipPyramids() {
  mip_local_color_lut_group_ = nullptr;
  ClearZoomMipCache();
  const int num_levels = timeline_data_.total_levels();
  level_mip_pyramids_.clear();
  level_mip_pyramids_.resize(num_levels);
  process_utilization_all_built_ = false;
  gpu_mip_upload_dirty_ = true;
  if (num_levels == 0) {
    internal::ReleaseContainer(process_utilization_pyramids_);
    internal::ReleaseContainer(process_utilization_index_by_range_);
    return;
  }
  process_utilization_pyramids_.clear();
  process_utilization_index_by_range_.clear();
  if (timeline_data_.total_events() > 0 && ShouldEagerlyBuildMipPyramids()) {
    for (int lvl = 0; lvl < num_levels; ++lvl) {
      BuildLevelMipPyramidForLevel(lvl);
    }
  }

  BorrowOverviewMipPyramids();
}

void Timeline::EnsureLevelMipPyramid(int lvl) {
  if (lvl < 0 || static_cast<size_t>(lvl) >= level_mip_pyramids_.size()) {
    return;
  }
  // Compacted levels keep only MIP representatives; keep the pre-compaction
  // pyramid.
  if (level_mip_pyramids_[lvl].raw_events_compacted) {
    return;
  }
  if (!level_mip_pyramids_[lvl].is_built) {
    const bool prev_dirty = gpu_mip_upload_dirty_;
    BuildLevelMipPyramidForLevel(lvl);
    gpu_mip_upload_dirty_ = prev_dirty;
    AppendLevelMipToGpu(lvl);
  }
}

void Timeline::ClearZoomMipCache() {
  zoom_mip_map_.clear();
  zoom_mip_lru_.clear();
  zoom_mip_oversized_keys_.clear();
  zoom_mip_cached_bytes_ = 0;
  zoom_mip_cache_hits_ = 0;
  zoom_mip_cache_misses_ = 0;
  internal::ReleaseContainer(zoom_visible_tiles_scratch_);
}

void Timeline::ClearZoomMipCacheForXlaOps() {
  for (auto it = zoom_mip_map_.begin(); it != zoom_mip_map_.end();) {
    if (internal::IsXlaOpsGroup(timeline_data_.FindGroupForLevel(it->first.lvl))) {
      const size_t entry_bytes = it->second->ByteFootprint();
      zoom_mip_cached_bytes_ = zoom_mip_cached_bytes_ >= entry_bytes
                                   ? zoom_mip_cached_bytes_ - entry_bytes
                                   : 0;
      zoom_mip_lru_.erase(it->second);
      zoom_mip_map_.erase(it++);
    } else {
      ++it;
    }
  }
  for (auto it = zoom_mip_oversized_keys_.begin();
       it != zoom_mip_oversized_keys_.end();) {
    if (internal::IsXlaOpsGroup(timeline_data_.FindGroupForLevel(it->lvl))) {
      zoom_mip_oversized_keys_.erase(it++);
    } else {
      ++it;
    }
  }
}

absl::Span<const ImU32> Timeline::EnsureMipLocalColorLut(
    const MipColorLookupOptions& options) {
  if (!options.can_use_group_names || options.wide_names ||
      options.group == nullptr || options.group->local_name_ids.empty()) {
    return {};
  }
  const uint64_t palette_version = palette_.GetTraceVersion();
  const bool is_xla_ops = internal::IsXlaOpsGroup(options.group);
  const bool use_xla_ops_colors = IsOpCategoryColoringActive() && is_xla_ops;
  const uint64_t local_op_category_version =
      is_xla_ops ? op_category_version_ : 0;
  const uint64_t palette_op_category_version =
      use_xla_ops_colors ? palette_.GetOpCategoryVersion() : 0;
  if (mip_local_color_lut_group_ == options.group &&
      mip_local_color_lut_palette_version_ == palette_version &&
      mip_local_color_lut_op_category_version_ == local_op_category_version &&
      mip_local_color_lut_palette_op_category_version_ ==
          palette_op_category_version &&
      mip_local_color_lut_.size() == options.group->local_name_ids.size()) {
    return absl::MakeConstSpan(mip_local_color_lut_);
  }
  const absl::Span<const uint32_t> local_names =
      absl::MakeConstSpan(options.group->local_name_ids);
  const absl::Span<const ImU32> colors = absl::MakeConstSpan(
      use_xla_ops_colors ? xla_ops_entry_colors_ : entry_colors_);
  mip_local_color_lut_.resize(local_names.size());
  for (size_t k = 0; k < local_names.size(); ++k) {
    const uint32_t gid = local_names[k];
    mip_local_color_lut_[k] = gid < colors.size() ? colors[gid] : 0;
  }
  mip_local_color_lut_group_ = options.group;
  mip_local_color_lut_palette_version_ = palette_version;
  mip_local_color_lut_op_category_version_ = local_op_category_version;
  mip_local_color_lut_palette_op_category_version_ =
      palette_op_category_version;
  return absl::MakeConstSpan(mip_local_color_lut_);
}

Timeline::MipLevelScanContext Timeline::MakeMipLevelScanContext(
    int lvl, const Group* absl_nullable lvl_group, size_t scan_begin,
    const LevelMipPyramid& pyramid) {
  DCHECK_GE(lvl, 0);
  const bool use_xla_ops_colors =
      IsOpCategoryColoringActive() && internal::IsXlaOpsGroup(lvl_group);
  const bool trace_colors_match =
      !IsTraceColorsCacheStale() &&
      (!use_xla_ops_colors || !IsOpCategoryColorsCacheStale());
  const std::vector<ImU32>& active_colors =
      use_xla_ops_colors ? xla_ops_entry_colors_ : entry_colors_;
  const bool can_use_group_names = CanUseCompactGroupNames(
      timeline_data_, lvl_group, trace_colors_match, active_colors);
  const bool wide_names = can_use_group_names && lvl_group->wide_name_ids;
  const absl::Span<const ImU32> local_color_lut =
      EnsureMipLocalColorLut(MipColorLookupOptions{
          .can_use_group_names = can_use_group_names,
          .wide_names = wide_names,
          .group = lvl_group,
      });
  const PackedOverflowCursors cursors =
      InitPackedOverflowCursors(timeline_data_, scan_begin);
  return MipLevelScanContext{
      .origin_ps = timeline_data_.time_origin_ps,
      .level_non_overlapping =
          static_cast<size_t>(lvl) < timeline_data_.level_stats.size() &&
          timeline_data_.level_stats[lvl].non_overlapping &&
          pyramid.raw_prefix_max_ends.empty(),
      .start_ov = cursors.start_ov,
      .dur_ov = cursors.dur_ov,
      .it_s = cursors.it_s,
      .it_d = cursors.it_d,
      .can_use_group_names = can_use_group_names,
      .wide_names = wide_names,
      .group_start_idx =
          can_use_group_names
              ? timeline_data_.level_offsets[lvl_group->start_level]
              : 0,
      .group_name_offset = can_use_group_names ? lvl_group->name_offset : 0,
      .colors = active_colors,
      .local_color_lut = local_color_lut,
  };
}

Timeline::ZoomMipEntry Timeline::BuildZoomMipEntry(
    const ZoomMipCacheKey& key, const LevelMipPyramid& pyramid) {
  const int num_bins = kZoomMipBinCounts[key.zoom_tier];
  const Microseconds level_min_ts = pyramid.level_min_ts;
  const Microseconds span = pyramid.level_max_ts - level_min_ts;
  const double bin_width_us = span / static_cast<double>(num_bins);
  const double inv_bin_width = static_cast<double>(num_bins) / span;
  const int bin_begin = key.chunk_idx * kZoomMipChunkBins;
  const int bin_end = bin_begin + kZoomMipChunkBins;
  const size_t total_events = timeline_data_.total_events();
  const Group* lvl_group = timeline_data_.FindGroupForLevel(key.lvl);
  const auto fallback_color_fn = [this, lvl_group](int event_idx) -> ImU32 {
    return GetEventColor(lvl_group, event_idx);
  };

  ZoomMipAccumState acc;
  acc.min_text_dom_dur =
      (static_cast<double>(kMinTextWidth) / kMaxMipBinWidthPx) * 0.99 *
      bin_width_us;
  acc.visible_event_count = pyramid.visible_event_count;
  acc.chunk_bins = kZoomMipChunkBins;

  if (timeline_data_.HasContiguousLevelOrder()) {
    DCHECK_LT(key.lvl,
              static_cast<int>(timeline_data_.level_offsets.size()) - 1);
    const size_t lvl_start = timeline_data_.level_offsets[key.lvl];
    const size_t lvl_end =
        std::min(timeline_data_.level_offsets[key.lvl + 1], total_events);
    DCHECK_GT(lvl_end, lvl_start);
    const LevelEventsView events(lvl_start, lvl_end);
    if (pyramid.level_max_ts < kMaxPackedFastPathEndUs &&
        timeline_data_.packed_start_ps_.size() == total_events &&
        timeline_data_.packed_total_ps_.size() == total_events) {
      size_t scan_begin = lvl_start;
      if (key.chunk_idx > 0) {
        scan_begin = lvl_start + FindFirstEventIndexAtOrAfterBin(
                                     timeline_data_, events, level_min_ts,
                                     inv_bin_width, num_bins, bin_begin);
      }
      MipLevelScanContext scan_ctx =
          MakeMipLevelScanContext(key.lvl, lvl_group, scan_begin, pyramid);
      BuildZoomMipChunkPackedFastPath(timeline_data_, scan_begin, lvl_end,
                                      bin_begin, bin_end, num_bins,
                                      level_min_ts, bin_width_us, inv_bin_width,
                                      scan_ctx, fallback_color_fn, acc);
    } else {
      BuildZoomMipChunkFallback(timeline_data_, events, key.chunk_idx,
                                bin_begin, bin_end, num_bins, level_min_ts,
                                inv_bin_width, fallback_color_fn, acc);
    }
  } else {
    BuildZoomMipChunkFallback(
        timeline_data_, LevelEventsView(timeline_data_.level_events(key.lvl)),
        key.chunk_idx, bin_begin, bin_end, num_bins, level_min_ts,
        inv_bin_width, fallback_color_fn, acc);
  }
  FinalizeZoomMipTile(acc);
  DCHECK_LE(acc.tiles.size(), static_cast<size_t>(kZoomMipChunkBins));
  acc.tiles.shrink_to_fit();

  const bool can_use_monotonic_gpu_fast_path = acc.max_end_monotonic;
  std::vector<CachedGpuFlameInstance> gpu_instances;
  if (can_use_monotonic_gpu_fast_path) {
    acc.text_candidate_indices.shrink_to_fit();
    gpu_instances.reserve(acc.tiles.size());
    for (const LevelMipTile& tile : acc.tiles) {
      gpu_instances.push_back(MakeGpuFlameInstance(tile.min_start, tile.max_end,
                                                   tile.blended_color));
    }
  } else {
    internal::ReleaseContainer(acc.text_candidate_indices);
  }

  return ZoomMipEntry{
      .key = key,
      .max_end_monotonic = acc.max_end_monotonic,
      .max_dom_dur = acc.max_dom_dur,
      .tiles = std::move(acc.tiles),
      .gpu_instances = std::move(gpu_instances),
      .text_candidate_indices = std::move(acc.text_candidate_indices),
  };
}

const Timeline::ZoomMipEntry* absl_nullable Timeline::InsertZoomMipEntry(
    ZoomMipEntry new_entry, size_t pinned_front_count) {
  const ZoomMipCacheKey key = new_entry.key;
  const size_t entry_bytes = new_entry.ByteFootprint();
  if (entry_bytes > max_zoom_mip_cache_bytes_) {
    if (zoom_mip_oversized_keys_.size() < kMaxZoomMipOversizedKeys) {
      zoom_mip_oversized_keys_.insert(key);
    }
    return nullptr;
  }

  // Verify the new entry fits alongside the `pinned_front_count` MRU entries
  // before evicting any unpinned entries.
  const size_t effective_pinned_count =
      std::min(pinned_front_count, zoom_mip_lru_.size());
  size_t pinned_bytes = 0;
  std::list<ZoomMipEntry>::const_iterator pinned_it = zoom_mip_lru_.begin();
  for (size_t i = 0; i < effective_pinned_count; ++i, ++pinned_it) {
    pinned_bytes += pinned_it->ByteFootprint();
  }
  if (pinned_bytes > max_zoom_mip_cache_bytes_ ||
      entry_bytes > max_zoom_mip_cache_bytes_ - pinned_bytes) {
    return nullptr;
  }

  while (zoom_mip_lru_.size() > effective_pinned_count &&
         zoom_mip_cached_bytes_ > max_zoom_mip_cache_bytes_ - entry_bytes) {
    const ZoomMipEntry& victim = zoom_mip_lru_.back();
    zoom_mip_cached_bytes_ -= victim.ByteFootprint();
    zoom_mip_map_.erase(victim.key);
    zoom_mip_lru_.pop_back();
  }
  DCHECK_LE(zoom_mip_cached_bytes_, max_zoom_mip_cache_bytes_ - entry_bytes);
  zoom_mip_lru_.push_front(std::move(new_entry));
  zoom_mip_map_.insert_or_assign(key, zoom_mip_lru_.begin());
  zoom_mip_cached_bytes_ += entry_bytes;
  return &zoom_mip_lru_.front();
}

const Timeline::ZoomMipEntry* absl_nullable Timeline::GetOrBuildZoomMipChunk(
    int lvl, int zoom_tier, int chunk_idx, size_t pinned_front_count) {
  if (!timeline_data_.all_levels_start_sorted || lvl < 0 ||
      static_cast<size_t>(lvl) >= level_mip_pyramids_.size() || zoom_tier < 0 ||
      zoom_tier >= kNumZoomMipTiers) {
    return nullptr;
  }
  const LevelMipPyramid& pyramid = level_mip_pyramids_[lvl];
  if (!pyramid.has_pyramid || pyramid.raw_events_compacted ||
      !pyramid.is_built) {
    return nullptr;
  }
  const int num_bins = kZoomMipBinCounts[zoom_tier];
  const int num_chunks = num_bins / kZoomMipChunkBins;
  const Microseconds span = pyramid.level_max_ts - pyramid.level_min_ts;
  if (chunk_idx < 0 || chunk_idx >= num_chunks) {
    return nullptr;
  }
  DCHECK(std::isfinite(span) && span > 0.0);

  const ZoomMipCacheKey key{
      .lvl = lvl, .zoom_tier = zoom_tier, .chunk_idx = chunk_idx};
  if (const auto it = zoom_mip_map_.find(key); it != zoom_mip_map_.end()) {
    ++zoom_mip_cache_hits_;
    zoom_mip_lru_.splice(zoom_mip_lru_.begin(), zoom_mip_lru_, it->second);
    return &(*it->second);
  }
  if (zoom_mip_oversized_keys_.contains(key)) {
    return nullptr;
  }
  ++zoom_mip_cache_misses_;
  return InsertZoomMipEntry(BuildZoomMipEntry(key, pyramid),
                            pinned_front_count);
}

void Timeline::BuildLevelMipPyramidForLevel(int lvl,
                                            bool force_coarse_downscale) {
  DCHECK(lvl >= 0 && static_cast<size_t>(lvl) < level_mip_pyramids_.size());
  LevelMipPyramid& pyramid = level_mip_pyramids_[lvl];
  pyramid = LevelMipPyramid{};
  pyramid.is_built = true;
  gpu_mip_upload_dirty_ = true;
  if (timeline_data_.total_events() == 0) {
    return;
  }

  const size_t total_events = timeline_data_.total_events();
  const Group* lvl_group = timeline_data_.FindGroupForLevel(lvl);

  const bool contiguous = timeline_data_.HasContiguousLevelOrder();
  const auto [contig_start, contig_end] =
      contiguous ? timeline_data_.LevelEventRange(lvl)
                 : std::pair<size_t, size_t>{0, 0};
  const absl::Span<const int> indices =
      contiguous ? absl::Span<const int>{} : timeline_data_.level_events(lvl);

  const LevelTimeBounds bounds = PopulateLevelRawPrefixMaxEnds(
      timeline_data_, lvl, pyramid.raw_prefix_max_ends);
  pyramid.has_instant_events = bounds.has_instant_events;

  const VisibleLevelRange visible_range =
      FindVisibleLevelRange(contiguous, contig_start, contig_end, indices);
  if (visible_range.count < kMinEventsForMipPyramid ||
      visible_range.first_idx < 0 ||
      static_cast<size_t>(visible_range.first_idx) >= total_events ||
      visible_range.last_idx < 0 ||
      static_cast<size_t>(visible_range.last_idx) >= total_events) {
    pyramid.level_max_duration = ComputeLevelMaxDuration(
        timeline_data_, contiguous, visible_range.first_idx,
        visible_range.last_idx, indices);
    return;
  }
  if (bounds.has_non_finite_start ||
      bounds.min_start_ts == std::numeric_limits<Microseconds>::max()) {
    return;
  }
  const Microseconds level_min_ts = bounds.min_start_ts;
  const Microseconds level_max_ts = bounds.max_end_ts;
  const Microseconds span = level_max_ts - level_min_ts;
  if (!std::isfinite(span) || span <= 0.0) {
    return;
  }

  const auto fallback_color_fn = [this, lvl_group](int event_idx) -> ImU32 {
    return GetEventColor(lvl_group, event_idx);
  };
  BuildMipPyramidTiers(
      timeline_data_, kMipBinCounts, contiguous, contig_start, contig_end,
      indices, visible_range.count, level_min_ts, level_max_ts,
      is_compacted_ || force_coarse_downscale, fallback_color_fn,
      [&](MipBuilderState states[LevelMipPyramid::kNumMipLevels],
          size_t& actual_visible_count) -> bool {
        if (!contiguous || !states[0].active ||
            level_max_ts >= kMaxPackedFastPathEndUs ||
            timeline_data_.packed_start_ps_.size() != total_events ||
            timeline_data_.packed_total_ps_.size() != total_events) {
          return false;
        }
        DCHECK_GE(contig_end, contig_start);
        actual_visible_count = contig_end - contig_start;
        MipLevelScanContext scan_ctx =
            MakeMipLevelScanContext(lvl, lvl_group, contig_start, pyramid);
        BuildMipPyramidPackedFastPath(
            timeline_data_, contig_start, contig_end, level_min_ts, span,
            kMipBinCounts[0], scan_ctx, fallback_color_fn, pyramid, states);
        return true;
      },
      pyramid);
}

size_t Timeline::gpu_flame_instances_count_for_test() const {
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_GetStaticFlameInstanceCount();
#else
  return gpu_flame_instances_.size();
#endif
}

void Timeline::clear_host_gpu_flame_instances_for_test() {
  internal::ReleaseContainer(gpu_flame_instances_);
#ifdef __EMSCRIPTEN__
  ImGui_ImplWGPU_AllocateStaticFlameBuffer(0);
  gpu_static_buffer_synced_ = false;
#endif
  uploaded_gpu_flame_instances_count_ = 0;
}

Timeline::StaticGpuUploadBounds Timeline::GetStaticGpuUploadBounds() const {
  return {
      // WebGPU default maxBufferSize is 256 MiB. Bounded static instances < 48
      // MiB.
      .max_static = std::min(kMaxStaticGpuFlameInstances,
                             max_static_gpu_flame_instances_for_test_),
      .num_levels = std::min<size_t>(std::max(0, timeline_data_.total_levels()),
                                     level_mip_pyramids_.size()),
  };
}

uint32_t Timeline::ComputeMaxCoarseMipInstances() const {
  const StaticGpuUploadBounds bounds = GetStaticGpuUploadBounds();
  size_t total = 0;
  for (size_t lvl = 0; lvl < bounds.num_levels; ++lvl) {
    const LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    if (pyr.IsMaterialized()) {
      for (const LevelMipLevel& mip : pyr.levels) {
        total += mip.tiles.size();
      }
    } else {
      const size_t lvl_events =
          timeline_data_.LevelEventCount(static_cast<int>(lvl));
      if (lvl_events < kMinEventsForMipPyramid) continue;
      for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
        if (static_cast<size_t>(kMipBinCounts[m]) < lvl_events) {
          total += static_cast<size_t>(kMipBinCounts[m]);
        }
      }
    }
    if (total >= bounds.max_static) {
      return static_cast<uint32_t>(bounds.max_static);
    }
  }
  return static_cast<uint32_t>(total);
}

void Timeline::AppendMipTileInstances(
    absl::Span<const LevelMipTile> tiles,
    std::vector<CachedGpuFlameInstance>& dest) {
  for (const LevelMipTile& tile : tiles) {
    dest.push_back(
        MakeGpuFlameInstance(tile.min_start, tile.max_end, tile.blended_color));
  }
}

void Timeline::AppendLevelMipToGpu(int lvl) {
  DCHECK_GE(lvl, 0);
  DCHECK_LT(static_cast<size_t>(lvl), level_mip_pyramids_.size());
  const size_t max_static = GetStaticGpuUploadBounds().max_static;
  LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
  for (LevelMipLevel& mip : pyr.levels) {
    mip.gpu_instance_offset = UINT32_MAX;
  }
  if (!pyr.has_pyramid) {
    return;
  }
#ifdef __EMSCRIPTEN__
  if (!ImGui_ImplWGPU_IsFlameBatchingAvailable()) {
    gpu_mip_upload_dirty_ = true;
    return;
  }
  if (gpu_mip_upload_dirty_ || !gpu_static_buffer_synced_) {
    UploadGpuFlameInstances();
    return;
  }
  struct PendingTierOffset {
    LevelMipLevel* mip = nullptr;
    uint32_t relative_offset = 0;
  };
  PendingTierOffset pending[LevelMipPyramid::kNumMipLevels];
  size_t pending_count = 0;
  size_t level_tile_count = 0;
  for (const LevelMipLevel& mip : pyr.levels) {
    level_tile_count += mip.tiles.size();
  }
  std::vector<CachedGpuFlameInstance> upload_scratch;
  upload_scratch.reserve(level_tile_count);
  for (LevelMipLevel& mip : pyr.levels) {
    const size_t staged_total =
        uploaded_gpu_flame_instances_count_ + upload_scratch.size();
    if (mip.tiles.empty() || staged_total >= max_static ||
        mip.tiles.size() > max_static - staged_total) {
      continue;
    }
    pending[pending_count++] = {
        .mip = &mip,
        .relative_offset = static_cast<uint32_t>(upload_scratch.size()),
    };
    AppendMipTileInstances(mip.tiles, upload_scratch);
  }
  if (!upload_scratch.empty()) {
    const uint32_t base_offset = ImGui_ImplWGPU_AppendStaticFlameInstances(
        reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
            upload_scratch.data()),
        static_cast<uint32_t>(upload_scratch.size()));
    if (base_offset != UINT32_MAX) {
      for (size_t i = 0; i < pending_count; ++i) {
        pending[i].mip->gpu_instance_offset =
            base_offset + pending[i].relative_offset;
      }
      uploaded_gpu_flame_instances_count_ += upload_scratch.size();
    }
  }
#else
  if (gpu_mip_upload_dirty_) {
    UploadGpuFlameInstances();
    return;
  }
  for (LevelMipLevel& mip : pyr.levels) {
    if (mip.tiles.empty() || gpu_flame_instances_.size() >= max_static ||
        mip.tiles.size() > max_static - gpu_flame_instances_.size()) {
      continue;
    }
    mip.gpu_instance_offset =
        static_cast<uint32_t>(gpu_flame_instances_.size());
    AppendMipTileInstances(mip.tiles, gpu_flame_instances_);
  }
  uploaded_gpu_flame_instances_count_ = gpu_flame_instances_.size();
#endif
}

void Timeline::UploadGpuFlameInstances() {
#ifdef __EMSCRIPTEN__
  static_assert(sizeof(CachedGpuFlameInstance) ==
                sizeof(ImGui_ImplWGPU_FlameInstance));
  static_assert(offsetof(CachedGpuFlameInstance, start_hi) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, start_hi));
  static_assert(offsetof(CachedGpuFlameInstance, start_lo) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, start_lo));
  static_assert(offsetof(CachedGpuFlameInstance, end_hi) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, end_hi));
  static_assert(offsetof(CachedGpuFlameInstance, end_lo) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, end_lo));
  static_assert(offsetof(CachedGpuFlameInstance, color) ==
                offsetof(ImGui_ImplWGPU_FlameInstance, color));
  internal::ReleaseContainer(gpu_flame_instances_);
#else
  gpu_flame_instances_.clear();
#endif
  uploaded_gpu_flame_instances_count_ = 0;
  gpu_mip_upload_dirty_ = false;

  for (LevelMipPyramid& pyr : level_mip_pyramids_) {
    for (LevelMipLevel& mip : pyr.levels) {
      mip.gpu_instance_offset = UINT32_MAX;
    }
  }

  const uint32_t max_cap = ComputeMaxCoarseMipInstances();
  if (max_cap == 0) {
#ifdef __EMSCRIPTEN__
    gpu_static_buffer_synced_ = ImGui_ImplWGPU_AllocateStaticFlameBuffer(0);
#endif
    return;
  }

  const StaticGpuUploadBounds bounds = GetStaticGpuUploadBounds();

#ifdef __EMSCRIPTEN__
  gpu_static_buffer_synced_ = ImGui_ImplWGPU_AllocateStaticFlameBuffer(max_cap);
  if (!gpu_static_buffer_synced_) {
    return;
  }
  constexpr size_t kStaticGpuUploadChunkInstances = 65536;
  struct PendingTierOffset {
    LevelMipLevel* mip = nullptr;
    uint32_t relative_offset = 0;
  };
  std::vector<PendingTierOffset> pending_tiers;
  std::vector<CachedGpuFlameInstance> upload_scratch;
  upload_scratch.reserve(
      std::min<size_t>(max_cap, kStaticGpuUploadChunkInstances));

  bool upload_failed = false;
  auto flush_chunk = [&]() {
    if (upload_scratch.empty()) {
      pending_tiers.clear();
      return;
    }
    const uint32_t base_offset = ImGui_ImplWGPU_AppendStaticFlameInstances(
        reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(
            upload_scratch.data()),
        static_cast<uint32_t>(upload_scratch.size()));
    if (base_offset != UINT32_MAX) {
      for (const PendingTierOffset& entry : pending_tiers) {
        entry.mip->gpu_instance_offset = base_offset + entry.relative_offset;
      }
      uploaded_gpu_flame_instances_count_ += upload_scratch.size();
    } else {
      upload_failed = true;
    }
    upload_scratch.clear();
    pending_tiers.clear();
  };
#else
  // NOMUTANTS(SBR): Preallocation hint to avoid O(L * N) reallocations.
  gpu_flame_instances_.reserve(max_cap);
  bool upload_failed = false;
#endif

  size_t staged_total = 0;
  for (size_t lvl = 0; lvl < bounds.num_levels && !upload_failed; ++lvl) {
    LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    if (!pyr.IsMaterialized() || !pyr.has_pyramid) {
      continue;
    }
    for (LevelMipLevel& mip : pyr.levels) {
      if (mip.tiles.empty() || staged_total >= bounds.max_static ||
          mip.tiles.size() > bounds.max_static - staged_total) {
        continue;
      }
#ifdef __EMSCRIPTEN__
      if (!upload_scratch.empty() && upload_scratch.size() + mip.tiles.size() >
                                         kStaticGpuUploadChunkInstances) {
        flush_chunk();
        if (upload_failed) {
          break;
        }
      }
      pending_tiers.push_back(
          {.mip = &mip,
           .relative_offset = static_cast<uint32_t>(upload_scratch.size())});
      AppendMipTileInstances(mip.tiles, upload_scratch);
#else
      mip.gpu_instance_offset = static_cast<uint32_t>(staged_total);
      AppendMipTileInstances(mip.tiles, gpu_flame_instances_);
#endif
      staged_total += mip.tiles.size();
    }
  }
#ifdef __EMSCRIPTEN__
  if (!upload_failed) {
    flush_chunk();
  }
#else
  uploaded_gpu_flame_instances_count_ = gpu_flame_instances_.size();
#endif
}

bool Timeline::IsGpuFlameBatchingAvailable() const {
  if (force_gpu_flame_batch_mode_for_test_) {
    return true;
  }
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_IsFlameBatchingAvailable();
#else
  return false;
#endif
}

void Timeline::AddGpuFlameBatch(ImDrawList* absl_nullable draw_list,
                                const GpuFlameBatch& batch) {
  if (!draw_list || batch.instance_count == 0) {
    return;
  }
  emitted_gpu_flame_batches_.push_back(batch);
#ifdef __EMSCRIPTEN__
  ImGui_ImplWGPU_AddFlameBatch(draw_list,
                               ImGui_ImplWGPU_FlameBatchParams{
                                   .first_instance = batch.first_instance,
                                   .instance_count = batch.instance_count,
                                   .visible_start_us = batch.visible_start_us,
                                   .px_per_us = batch.px_per_us,
                                   .screen_x_offset = batch.screen_x_offset,
                                   .timeline_width = batch.timeline_width,
                                   .y_top = batch.y_top,
                                   .y_bottom = batch.y_bottom,
                                   .min_width_px = batch.min_width_px,
                                   .padding_right_px = batch.padding_right_px,
                                   .alpha_multiplier = batch.alpha_multiplier,
                                   .edge_darken_factor =
                                       batch.edge_darken_factor,
                                   .is_dynamic = batch.is_dynamic,
                               });
#endif
}

void Timeline::CompactTimelineDataToMipOverview(
    std::optional<size_t> precomputed_retained_bytes) {
  CompactTimelineDataToMipOverviewInternal(
      EffectiveMaxUncompactedOverviewEntries(),
      OverviewCompactionMode::kLiveOverview, precomputed_retained_bytes);
}

void Timeline::MaterializeAllLevelMipPyramidsForOverview() {
  const int total_lvls = timeline_data_.total_levels();
  level_mip_pyramids_.resize(total_lvls);
  for (int lvl = 0; lvl < total_lvls; ++lvl) {
    const LevelMipPyramid& pyr = level_mip_pyramids_[lvl];
    if (pyr.raw_events_compacted) {
      continue;
    }
    const size_t lvl_count = timeline_data_.LevelEventCount(lvl);
    const bool needs_coarse_downscale =
        lvl_count >= kMinEventsForMipPyramid &&
        lvl_count <= static_cast<size_t>(
                         kMipBinCounts[LevelMipPyramid::kNumMipLevels - 1]);
    if (!pyr.is_built || (!pyr.has_pyramid && needs_coarse_downscale)) {
      // Lazy pyramid building skips coarsest-level downscaling when
      // `is_compacted_` is false (for example, `kMarkFullOverview` after
      // `FinishIncrementalTraceEvents` clears `is_compacted_`); build with
      // forced downscaling directly so 64..128-event levels compact in one pass
      // without triggering premature GPU buffer allocation/uploads.
      BuildLevelMipPyramidForLevel(lvl, /*force_coarse_downscale=*/true);
    }
  }
}

bool Timeline::CompactTimelineDataToMipOverviewInternal(
    size_t entry_budget, OverviewCompactionMode mode,
    std::optional<size_t> precomputed_retained_bytes) {
  // Only compact downsampled overviews (`is_compacted_` or forced overview/
  // stash compaction) when incremental refetching is enabled. Full-resolution
  // loads retain all raw events in memory so zoom-in does not lose
  // non-dominant events.
  if (!incremental_fetch_enabled_ ||
      (mode == OverviewCompactionMode::kLiveOverview && !is_compacted_)) {
    return false;
  }
  if (HasRawEventsCompactedLevels()) {
    return false;
  }
  const size_t old_n = timeline_data_.total_events();
  // Retain all raw events when both entry count and estimated retained entry
  // bytes fit within the uncompacted memory budget. Non-live callers
  // (`kMarkFullOverview`, `kStashSnapshot`) already verified `budget.exceeds`,
  // so only `kLiveOverview` reaches the early return below.
  const OverviewBudgetCheck budget =
      CheckUncompactedOverviewBudget(entry_budget, precomputed_retained_bytes);
  if (!budget.exceeds) {
    DCHECK_EQ(mode, OverviewCompactionMode::kLiveOverview);
    is_compacted_ = false;
    window_at_full_resolution_ = true;
    return false;
  }

  mip_local_color_lut_group_ = nullptr;
  ClearZoomMipCache();
  MaterializeAllLevelMipPyramidsForOverview();

  // When compaction is triggered by the retained-byte budget (including when
  // both entry and byte budgets are exceeded), compact all eligible levels to
  // reclaim memory. Otherwise reserve up to half of `entry_budget` (capped at
  // `kMaxProtectedExpandedRawEntries`) for raw rects on visible expanded tracks
  // so sparse visible tracks avoid snapping to coarse MIP tiles when collapsed
  // tracks push the overview over budget.
  size_t protected_raw_allowance = 0;
  if (old_n > entry_budget && max_uncompacted_overview_bytes_ > 0 &&
      entry_budget >= 2) {
    const size_t retained_bytes = budget.retained_bytes.has_value()
                                      ? *budget.retained_bytes
                                      : EstimateRetainedEntryBytes();
    if (retained_bytes <= max_uncompacted_overview_bytes_) {
      protected_raw_allowance =
          std::min(kMaxProtectedExpandedRawEntries, entry_budget / 2);
    }
  }

  const bool had_contiguous = timeline_data_.HasContiguousLevelOrder();
  CompactionKeptEntries kept = CollectCompactionKeptEntries(
      timeline_data_, level_mip_pyramids_, group_visible_,
      protected_raw_allowance, selected_event_index_, matching_event_indices_,
      old_n, had_contiguous);
  if (kept.kept_bits.size() >= old_n && protected_raw_allowance > 0) {
    // Protecting visible expanded levels dropped zero entries (for example,
    // when short uncompactable levels push `old_n` over budget). Retry without
    // protection so the overview still compacts and overview stashing observes
    // compacted levels.
    kept = CollectCompactionKeptEntries(
        timeline_data_, level_mip_pyramids_, group_visible_,
        /*protected_raw_allowance=*/0, selected_event_index_,
        matching_event_indices_, old_n, had_contiguous);
  }
  if (kept.kept_bits.size() >= old_n) {
    return false;
  }

  const CompactionIndexRemapper remapper =
      CompactionIndexRemapper::Build(&kept.kept_bits, old_n);
  ++data_epoch_;
  // Materialize all process utilization pyramids before
  // `CompactDenseAndPackedColumns` drops raw events from compacted levels: once
  // any level is compacted, lazy `EnsureProcessUtilizationPyramidForRange`
  // returns `nullptr` for ranges containing it.
  if (!process_utilization_all_built_) {
    BuildProcessUtilizationPyramids();
  }
  CompactDenseAndPackedColumns(timeline_data_, entry_colors_,
                               xla_ops_entry_colors_, kept.kept_bits, old_n,
                               remapper.new_n);
  CompactSparseMetadataAndRuns(timeline_data_, remapper);
  CompactGroupCompactNames(timeline_data_, kept.kept_bits, old_n,
                           remapper.new_n);
  RebuildCompactedLevelOffsets(timeline_data_, remapper, had_contiguous);
  RemapMipPyramidsAfterCompaction(timeline_data_, remapper,
                                  kept.level_compacted, level_mip_pyramids_);
  if (absl::c_any_of(kept.level_compacted, [](uint8_t c) { return c != 0; })) {
    gpu_mip_upload_dirty_ = true;
  }

  // Remap selection directly without clearing `saved_selection_state_`, which
  // `ReleaseTimelineEntriesPreservingStateInternal()` populates before invoking
  // stash compaction (`kStashSnapshot`).
  const int old_selected = selected_event_index_;
  selected_event_index_ = remapper.MapOldToNew(selected_event_index_);
  event_index_to_scroll_to_ = remapper.MapOldToNew(event_index_to_scroll_to_);
  bool dependencies_changed = false;
  if (dependencies_.event_index >= 0) {
    if (selected_event_index_ >= 0 &&
        dependencies_.event_index == old_selected) {
      const bool event_index_changed =
          dependencies_.event_index != selected_event_index_;
      const size_t prev_producers = dependencies_.producer_indices.size();
      const size_t prev_consumers = dependencies_.consumer_indices.size();
      dependencies_.event_index = selected_event_index_;
      RemapEventIndexList(remapper, dependencies_.producer_indices);
      RemapEventIndexList(remapper, dependencies_.consumer_indices);
      dependencies_changed =
          event_index_changed ||
          dependencies_.producer_indices.size() != prev_producers ||
          dependencies_.consumer_indices.size() != prev_consumers;
    } else {
      dependencies_ = {};
      dependencies_changed = true;
    }
  }
  RemapEntryBitset(remapper, selected_event_indices_);
  RemapEntryBitset(remapper, matching_event_indices_);

  for (SearchResult& result : search_results_) {
    result.loaded_index = remapper.MapOldToNew(result.loaded_index);
  }
  timeline_data_.RebuildLevelToGroupIndex();
  if (mode != OverviewCompactionMode::kStashSnapshot) {
    is_compacted_ = true;
    full_trace_loaded_ = false;
    window_at_full_resolution_ = false;
    if (dependencies_changed) {
      EmitSelectedEventDependencies();
    }
  }
  return true;
}

void Timeline::RebuildProcessUtilizationIndex() {
  process_utilization_index_by_range_.clear();
  process_utilization_index_by_range_.reserve(
      process_utilization_pyramids_.size());
  for (size_t i = 0; i < process_utilization_pyramids_.size(); ++i) {
    const ProcessUtilizationPyramid& proc_pyr =
        process_utilization_pyramids_[i];
    process_utilization_index_by_range_.insert_or_assign(
        {proc_pyr.start_level, proc_pyr.end_level}, static_cast<int>(i));
  }
}

const Timeline::ProcessUtilizationPyramid* absl_nullable
Timeline::EnsureProcessUtilizationPyramidForRange(int proc_start,
                                                  int proc_end) {
  const std::pair<int, int> range_key{proc_start, proc_end};
  const absl::flat_hash_map<std::pair<int, int>, int>::const_iterator it =
      process_utilization_index_by_range_.find(range_key);
  if (it != process_utilization_index_by_range_.end()) {
    if (it->second < 0) {
      return nullptr;
    }
    DCHECK_LT(static_cast<size_t>(it->second),
              process_utilization_pyramids_.size());
    return &process_utilization_pyramids_[it->second];
  }
  if (process_utilization_all_built_) {
    return nullptr;
  }
  // Mark as negative-cached (-1) before early returns; updated below on
  // success.
  const auto [inserted_it, inserted] =
      process_utilization_index_by_range_.try_emplace(range_key, -1);
  DCHECK(inserted);
  const int clamped_start = std::max(0, proc_start);
  const int clamped_end =
      std::min(proc_end, static_cast<int>(level_mip_pyramids_.size()));
  // Compacted levels retain only MIP representatives (not full raw events),
  // so process pyramids cannot be built lazily afterward;
  // `CompactTimelineDataToMipOverviewInternal` builds them eagerly before
  // compaction runs.
  for (int lvl = clamped_start; lvl < clamped_end; ++lvl) {
    if (level_mip_pyramids_[lvl].raw_events_compacted) {
      return nullptr;
    }
  }
  std::optional<ProcessUtilizationPyramid> process_pyramid =
      BuildProcessUtilizationPyramidForRange(proc_start, proc_end);
  if (!process_pyramid.has_value()) {
    return nullptr;
  }
  const int group_index =
      FindProcessGroupIndexForRange(timeline_data_, proc_start, proc_end);
  if (group_index >= 0) {
    process_pyramid->group_index = group_index;
  }
  const int pyramid_index =
      static_cast<int>(process_utilization_pyramids_.size());
  process_utilization_pyramids_.push_back(*std::move(process_pyramid));
  inserted_it->second = pyramid_index;
  return &process_utilization_pyramids_.back();
}

void Timeline::BuildProcessUtilizationPyramids() {
  process_utilization_all_built_ = true;
  process_utilization_pyramids_.clear();
  process_utilization_index_by_range_.clear();
  if (timeline_data_.total_levels() == 0 ||
      timeline_data_.total_events() == 0) {
    return;
  }

  for (size_t group_index = 0; group_index < timeline_data_.groups.size();
       ++group_index) {
    const Group& group = timeline_data_.groups[group_index];
    if (!IsFlameProcessGroup(group)) {
      continue;
    }

    const int process_end_level =
        internal::GetProcessEndLevel(timeline_data_, group_index);
    std::optional<ProcessUtilizationPyramid> process_pyramid =
        BuildProcessUtilizationPyramidForRange(group.start_level,
                                               process_end_level);
    if (process_pyramid.has_value()) {
      process_pyramid->group_index = static_cast<int>(group_index);
      const int pyramid_index =
          static_cast<int>(process_utilization_pyramids_.size());
      process_utilization_pyramids_.push_back(*std::move(process_pyramid));
      process_utilization_index_by_range_.insert_or_assign(
          {group.start_level, process_end_level}, pyramid_index);
    }
  }
}

std::optional<Timeline::ProcessUtilizationPyramid>
Timeline::BuildProcessUtilizationPyramidForRange(int proc_start,
                                                 int proc_end) const {
  const int start_lvl = std::max(0, proc_start);
  const int end_lvl = std::min(proc_end, timeline_data_.total_levels());

  const ProcessRangeBounds bounds = CollectProcessRangeBounds(
      timeline_data_, level_mip_pyramids_, start_lvl, end_lvl);
  if (bounds.event_count < kMinEventsForProcessUtilizationPyramid) {
    return std::nullopt;
  }

  const Microseconds proc_span = bounds.max_ts - bounds.min_ts;
  const int num_bins0 = kMipBinCounts[0];
  const double bw0 = proc_span / static_cast<double>(num_bins0);
  // NOMUTANTS(ROR): Guards against float divide-by-zero UB when `bw0 == 0.0`;
  // IEEE-754 `1.0 / 0.0 == +inf` is also rejected by `!std::isfinite(inv_bw0)`.
  const double inv_bw0 = (bw0 > 0.0) ? (1.0 / bw0) : 0.0;
  if (!std::isfinite(inv_bw0) || inv_bw0 <= 0.0) {
    return std::nullopt;
  }

  ProcessUtilizationPyramid proc_pyr;
  proc_pyr.start_level = proc_start;
  proc_pyr.end_level = proc_end;
  for (int m = 0; m < LevelMipPyramid::kNumMipLevels; ++m) {
    const int num_bins = kMipBinCounts[m];
    ProcessUtilizationMip& pmip = proc_pyr.levels[m];
    pmip.min_ts = bounds.min_ts;
    pmip.bin_width_us = proc_span / static_cast<double>(num_bins);
    pmip.occupied_us_bins.assign(num_bins, 0.0f);
  }

  const int max_b0 = num_bins0 - 1;
  std::vector<float>& bins0 = proc_pyr.levels[0].occupied_us_bins;
  const auto accumulate_span = [&](Microseconds s, Microseconds d) {
    // NOMUTANTS(ROR): Early-exit fast path for `d == 0.0`; adding 0.0f is a
    // no-op.
    const bool non_positive_duration = (d <= 0.0);
    if (!std::isfinite(s) || !std::isfinite(d) || non_positive_duration) {
      return;
    }
    const Microseconds e = s + d;
    const Microseconds rel_s = s - bounds.min_ts;
    const int b0 = ClampBinIndex(rel_s * inv_bw0, num_bins0);
    const Microseconds b0_end = bounds.min_ts + (b0 + 1) * bw0;
    if (e <= b0_end || b0 == max_b0) {
      bins0[b0] += static_cast<float>(d);
      return;
    }
    const Microseconds rel_e = e - bounds.min_ts;
    const int b1 = std::max(b0, ClampBinIndex(rel_e * inv_bw0, num_bins0));
    for (int b = b0; b <= b1; ++b) {
      const Microseconds bs = bounds.min_ts + b * bw0;
      const Microseconds ov = std::min(e, bs + bw0) - std::max(s, bs);
      if (ov > 0.0) {
        bins0[b] += static_cast<float>(ov);
      }
    }
  };

  if (timeline_data_.HasContiguousLevelOrder() &&
      timeline_data_.packed_start_ps_.size() == timeline_data_.total_events() &&
      timeline_data_.packed_total_ps_.size() == timeline_data_.total_events()) {
    AccumulateProcessUtilizationPackedFastPath(
        timeline_data_, start_lvl, end_lvl, bounds.min_ts, bw0, inv_bw0,
        num_bins0, bins0, accumulate_span);
  } else {
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      ForEachValidLevelEventIndex(timeline_data_, lvl, [&](size_t idx) {
        accumulate_span(timeline_data_.EntryStartUs(idx),
                        timeline_data_.EntryTotalUs(idx));
      });
    }
  }

  static_assert(kMipDownscaleFactor == 4);
  for (int m = 1; m < LevelMipPyramid::kNumMipLevels; ++m) {
    const std::vector<float>& prev = proc_pyr.levels[m - 1].occupied_us_bins;
    std::vector<float>& cur = proc_pyr.levels[m].occupied_us_bins;
    const int cur_n = kMipBinCounts[m];
    for (int i = 0; i < cur_n; ++i) {
      const int base = i * kMipDownscaleFactor;
      cur[i] =
          (prev[base] + prev[base + 1]) + (prev[base + 2] + prev[base + 3]);
    }
  }
  return proc_pyr;
}

bool Timeline::UpdateHoveredTile(int dom_idx, Microseconds min_start,
                                 Microseconds max_end, const ImVec2& pos,
                                 Pixel timeline_width, double px_per_time_unit,
                                 Pixel mouse_x,
                                 HoveredTileState& hovered) const {
  Pixel left = TimeToScreenX(min_start, pos.x, px_per_time_unit);
  Pixel right = TimeToScreenX(max_end, pos.x, px_per_time_unit);
  if (right < left) std::swap(left, right);
  right = std::max(right, left + kEventMinimumDrawWidth);
  left = std::max(left, pos.x);
  right = std::min(right, pos.x + timeline_width);
  if (right > left && mouse_x >= left && mouse_x <= right) {
    hovered.dom_idx = dom_idx;
    hovered.left = left;
    hovered.right = right;
    return true;
  }
  return false;
}

bool Timeline::CanGallopLevel(int global_level, LevelEventsView events) const {
  if (!events.is_contiguous() || !timeline_data_.all_levels_start_sorted ||
      global_level < 0 ||
      static_cast<size_t>(global_level) >= timeline_data_.level_stats.size() ||
      static_cast<size_t>(global_level) >= level_mip_pyramids_.size() ||
      !timeline_data_.level_stats[global_level].non_overlapping) {
    return false;
  }
  const LevelMipPyramid& pyramid = level_mip_pyramids_[global_level];
  return pyramid.IsMaterialized() && pyramid.raw_prefix_max_ends.empty() &&
         !pyramid.has_instant_events;
}

size_t Timeline::GallopSubpixelRunEnd(size_t base, size_t start_k, size_t upper,
                                      Microseconds col_limit,
                                      Microseconds subpixel_limit) const {
  size_t k = start_k;
  size_t step = 1;
  while (step < upper - k) {
    const size_t probe_idx = base + k + step;
    if (!(timeline_data_.EntryStartUs(probe_idx) < col_limit) ||
        !(timeline_data_.EntryTotalUs(probe_idx) < subpixel_limit)) {
      break;
    }
    k += step;
    // NOMUTANTS(AOR): Exponential galloping stride on instant-free monotonic
    // non-overlapping levels; binary search finishes the overshoot bracket.
    step <<= 1;
  }
  size_t lo = k;
  size_t hi = k + std::min(step, upper - k);
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    const size_t probe_idx = base + mid;
    if (timeline_data_.EntryStartUs(probe_idx) < col_limit &&
        timeline_data_.EntryTotalUs(probe_idx) < subpixel_limit) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

uint32_t Timeline::AppendDynamicGpuFlameInstances(
    absl::Span<const CachedGpuFlameInstance> instances) {
  DCHECK(!instances.empty());
#ifdef __EMSCRIPTEN__
  return ImGui_ImplWGPU_AppendDynamicFlameInstances(
      reinterpret_cast<const ImGui_ImplWGPU_FlameInstance*>(instances.data()),
      instances.size());
#else
  if (dynamic_flame_test_offset_ >= max_dynamic_gpu_flame_instances_for_test_ ||
      instances.size() > max_dynamic_gpu_flame_instances_for_test_ -
                             dynamic_flame_test_offset_) {
    return UINT32_MAX;
  }
  const uint32_t first_inst = dynamic_flame_test_offset_;
  dynamic_flame_test_offset_ += static_cast<uint32_t>(instances.size());
  return first_inst;
#endif
}

bool Timeline::IsMultiSelectedMipTileEventOutlined(
    int event_index, const MipTileDrawRequest& request) const {
  if (selected_event_indices_.empty() ||
      !selected_event_indices_.contains(event_index) ||
      static_cast<size_t>(event_index) >= timeline_data_.total_events()) {
    return false;
  }
  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  const Microseconds dur =
      ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
  const bool is_instant = dur <= 1e-06;
  const Microseconds end = start + dur;
  if (end < request.visible_start_time || start > request.visible_end_time) {
    return false;
  }
  const Pixel clipped_width = static_cast<Pixel>(
      (std::min(end, request.visible_end_time) -
       std::max(start, request.visible_start_time)) *
      request.px_per_time_unit);
  return is_instant || clipped_width >= kMinMultiSelectionOutlineWidth;
}

void Timeline::DrawMipSelectedAndHoveredOverlays(
    const MipTileDrawRequest& request, const HoveredTileState& hovered,
    absl::Span<const int> multi_selected_overlays) {
  const size_t total_events = timeline_data_.total_events();
  if (selected_event_index_ >= 0 &&
      static_cast<size_t>(selected_event_index_) < total_events &&
      timeline_data_.GetEntryLevelSafe(selected_event_index_) ==
          request.global_level) {
    const Microseconds sel_start =
        timeline_data_.EntryStartUs(selected_event_index_);
    const Microseconds sel_end =
        sel_start + timeline_data_.EntryTotalUs(selected_event_index_);
    if (sel_end >= request.visible_start_time &&
        sel_start <= request.visible_end_time) {
      EventRect sel_rect = CalculateEventRect(
          sel_start, sel_end, request.pos.x, request.pos.y,
          request.px_per_time_unit, request.level_in_group, request.max.x,
          request.event_height, request.padding_bottom);
      if (selected_event_index_ == hovered.dom_idx) {
        sel_rect.left = std::min(sel_rect.left, hovered.left);
        sel_rect.right = std::max(sel_rect.right, hovered.right);
      }
      DrawEvent(request.group_index, selected_event_index_, sel_rect,
                request.draw_list);
    }
  }
  for (const int event_index : multi_selected_overlays) {
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events ||
        event_index == selected_event_index_ ||
        event_index == hovered.dom_idx ||
        timeline_data_.GetEntryLevelSafe(event_index) != request.global_level) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds end =
        start + ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    if (end < request.visible_start_time || start > request.visible_end_time) {
      continue;
    }
    const EventRect rect = CalculateEventRect(
        start, end, request.pos.x, request.pos.y, request.px_per_time_unit,
        request.level_in_group, request.max.x, request.event_height,
        request.padding_bottom);
    DrawEvent(request.group_index, event_index, rect, request.draw_list);
  }
  if (hovered.dom_idx >= 0 &&
      static_cast<size_t>(hovered.dom_idx) < total_events &&
      hovered.dom_idx != selected_event_index_) {
    const Microseconds s = timeline_data_.EntryStartUs(hovered.dom_idx);
    const Microseconds e = s + timeline_data_.EntryTotalUs(hovered.dom_idx);
    EventRect rect = CalculateEventRect(
        s, e, request.pos.x, request.pos.y, request.px_per_time_unit,
        request.level_in_group, request.max.x, request.event_height,
        request.padding_bottom);
    rect.left = std::min(rect.left, hovered.left);
    rect.right = std::max(rect.right, hovered.right);
    DrawEvent(request.group_index, hovered.dom_idx, rect, request.draw_list);
  }
}

Timeline::MipRowGeometry Timeline::ComputeMipRowGeometry(
    const MipTileDrawRequest& request) const {
  const Pixel y_top =
      request.pos.y +
      request.level_in_group * (request.event_height + request.padding_bottom);
  const Pixel y_bottom = y_top + request.event_height;
  const ImVec2 mouse_pos = ImGui::GetMousePos();
  return MipRowGeometry{
      .y_top = y_top,
      .y_bottom = y_bottom,
      .mouse_pos = mouse_pos,
      .row_hovered_y = !IsTimelineCanvasHoverSuppressed() &&
                       mouse_pos.y >= y_top &&
                       mouse_pos.y < y_bottom + request.padding_bottom,
  };
}

void Timeline::UpdateHoveredMipTile(const LevelMipTile& tile,
                                    const MipTileDrawRequest& request,
                                    Pixel mouse_x,
                                    HoveredTileState& hovered) const {
  const int dom_idx = tile.dominant_event_index;
  if (dom_idx < 0) {
    return;
  }
  DCHECK_LT(static_cast<size_t>(dom_idx), timeline_data_.total_events());
  UpdateHoveredTile(dom_idx, tile.min_start, tile.max_end, request.pos,
                    request.max.x, request.px_per_time_unit, mouse_x, hovered);
}

bool Timeline::PassesMipTileReductionGate(
    const MipTileDrawRequest& request, size_t visible_tile_count,
    bool use_dynamic_gpu_threshold) const {
  if (request.raw_events_compacted) {
    return true;
  }
  DCHECK_GE(request.global_level, 0);
  DCHECK_LT(static_cast<size_t>(request.global_level),
            level_mip_pyramids_.size());
  if (visible_tile_count == 0) {
    return false;
  }
  const size_t tile_threshold =
      use_dynamic_gpu_threshold ? visible_tile_count : visible_tile_count * 2;
  size_t actual_visible_events = request.visible_count;
  const bool non_monotonic_raw =
      !level_mip_pyramids_[request.global_level].raw_prefix_max_ends.empty();
  if (non_monotonic_raw) {
    DCHECK_LT(request.first_idx, request.last_idx);
    const size_t needed_events =
        std::max(kMinVisibleEventsForMipDraw, tile_threshold) + 1;
    actual_visible_events = CountOverlappingEventsUpTo(
        request.global_level, request.first_idx, request.last_idx,
        request.visible_start_time, needed_events);
  }
  return actual_visible_events > kMinVisibleEventsForMipDraw &&
         tile_threshold < actual_visible_events;
}

size_t Timeline::CountOverlappingEventsUpTo(int global_level, size_t first_idx,
                                            size_t last_idx,
                                            Microseconds visible_start_time,
                                            size_t limit) const {
  DCHECK(first_idx < last_idx && limit > 0);
  const size_t total_events = timeline_data_.total_events();
  const bool is_contiguous = timeline_data_.HasContiguousLevelOrder();
  const auto [lvl_start, lvl_end] =
      is_contiguous ? timeline_data_.LevelEventRange(global_level)
                    : std::pair<size_t, size_t>{0, 0};
  const absl::Span<const int> event_indices =
      is_contiguous ? absl::Span<const int>{}
                    : timeline_data_.level_events(global_level);
  DCHECK(!is_contiguous || lvl_end >= lvl_start);
  const size_t level_len =
      is_contiguous ? (lvl_end - lvl_start) : event_indices.size();
  const size_t clamped_last = std::min(last_idx, level_len);
  size_t count = 0;
  for (size_t k = clamped_last; k > first_idx;) {
    --k;
    const int idx =
        is_contiguous ? static_cast<int>(lvl_start + k) : event_indices[k];
    if (idx < 0 || static_cast<size_t>(idx) >= total_events) {
      continue;
    }
    const Microseconds end =
        timeline_data_.EntryStartUs(idx) +
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(idx));
    if (end >= visible_start_time && ++count >= limit) {
      break;
    }
  }
  return count;
}

void Timeline::DrawZoomMipSliceTextCandidates(
    const ZoomMipChunkDrawRequest& request,
    absl::Span<const ZoomMipChunkSlice> slices, int hovered_dom_idx) {
  const MipTileDrawRequest& tr = request.tile_request;
  for (const ZoomMipChunkSlice& s : slices) {
    if (s.entry->max_dom_dur * tr.px_per_time_unit < kMinTextWidth) {
      continue;
    }
    const auto cand_before = [](uint16_t cand, size_t bound) {
      return static_cast<size_t>(cand) < bound;
    };
    const std::vector<uint16_t>::const_iterator cand_begin =
        absl::c_lower_bound(s.entry->text_candidate_indices, s.first_tile,
                            cand_before);
    const std::vector<uint16_t>::const_iterator cand_end = std::lower_bound(
        cand_begin, s.entry->text_candidate_indices.end(), s.last_tile,
        cand_before);
    for (std::vector<uint16_t>::const_iterator it = cand_begin; it != cand_end;
         ++it) {
      const size_t ti = static_cast<size_t>(*it);
      const int dom_idx = s.entry->tiles[ti].dominant_event_index;
      DCHECK_GE(dom_idx, 0);
      DCHECK_LT(static_cast<size_t>(dom_idx), timeline_data_.total_events());
      if (dom_idx == selected_event_index_ || dom_idx == hovered_dom_idx ||
          IsMultiSelectedMipTileEventOutlined(dom_idx, tr)) {
        continue;
      }
      const Microseconds dom_dur = timeline_data_.EntryTotalUs(dom_idx);
      if (dom_dur * tr.px_per_time_unit < kMinTextWidth) {
        continue;
      }
      const Microseconds dom_start = timeline_data_.EntryStartUs(dom_idx);
      const EventRect rect =
          CalculateEventRect(dom_start, dom_start + dom_dur, tr.pos.x, tr.pos.y,
                             tr.px_per_time_unit, tr.level_in_group, tr.max.x,
                             tr.event_height, tr.padding_bottom);
      DrawEventTextOnly(dom_idx, rect, tr.draw_list, tr.group);
    }
  }
}

Timeline::ZoomMipChunkSelection Timeline::SelectZoomMipChunks(
    const LevelMipPyramid& pyramid,
    const ZoomMipChunkDrawRequest& request) const {
  if (!timeline_data_.all_levels_start_sorted) {
    return {};
  }
  const MipTileDrawRequest& tr = request.tile_request;
  const Microseconds span = pyramid.level_max_ts - pyramid.level_min_ts;
  DCHECK(std::isfinite(span) && span > 0.0);
  int zoom_tier = -1;
  for (int t = kNumZoomMipTiers - 1; t >= 0; --t) {
    const Microseconds bw = span / static_cast<double>(kZoomMipBinCounts[t]);
    if (bw <= request.max_bin_w) {
      zoom_tier = t;
      break;
    }
  }
  if (zoom_tier < 0) {
    return {};
  }

  const int num_bins = kZoomMipBinCounts[zoom_tier];
  const int num_chunks = num_bins / kZoomMipChunkBins;
  const double inv_bin_width = static_cast<double>(num_bins) / span;
  const auto bin_for_time = [&](Microseconds ts) {
    return ClampBinIndex((ts - pyramid.level_min_ts) * inv_bin_width, num_bins);
  };
  const int c_vis_first =
      bin_for_time(tr.visible_start_time) / kZoomMipChunkBins;
  const int c_vis_last = std::max(
      c_vis_first, bin_for_time(tr.visible_end_time) / kZoomMipChunkBins);
  DCHECK_LT(c_vis_last, num_chunks);
  const size_t vis_chunk_count =
      static_cast<size_t>(c_vis_last - c_vis_first + 1);
  if (vis_chunk_count > kMaxZoomMipChunksPerLevelDraw) {
    return {};
  }

  ZoomMipChunkSelection selection{
      .zoom_tier = zoom_tier,
      .c_vis_first = c_vis_first,
      .c_vis_last = c_vis_last,
  };
  if (c_vis_first > 0 && pyramid.level_max_duration > 0.0) {
    const int pre_bin_limit = c_vis_first * kZoomMipChunkBins;
    const size_t total_events = timeline_data_.total_events();
    const auto event_before_bin = [&](int ev, int bin_limit) {
      return ev >= 0 && static_cast<size_t>(ev) < total_events &&
             bin_for_time(timeline_data_.EntryStartUs(
                 static_cast<size_t>(ev))) < bin_limit;
    };
    for (size_t k = tr.first_idx; k < tr.last_idx;) {
      const int ev_idx = request.events[k];
      if (ev_idx < 0 || static_cast<size_t>(ev_idx) >= total_events) {
        ++k;
        continue;
      }
      const int bin = bin_for_time(
          timeline_data_.EntryStartUs(static_cast<size_t>(ev_idx)));
      if (bin >= pre_bin_limit) {
        break;
      }
      const int c = bin / kZoomMipChunkBins;
      if (selection.chunk_indices.empty() ||
          selection.chunk_indices.back() != c) {
        if (selection.chunk_indices.size() + vis_chunk_count >=
            kMaxZoomMipChunksPerLevelDraw) {
          return {};
        }
        selection.chunk_indices.push_back(c);
      }
      const int next_chunk_bin = (c + 1) * kZoomMipChunkBins;
      size_t next_k = k + 1;
      if (next_k < tr.last_idx &&
          event_before_bin(request.events[next_k], next_chunk_bin)) {
        const size_t search_start = next_k + 1;
        next_k =
            search_start +
            request.events.Subrange(search_start, tr.last_idx - search_start)
                .PartitionPoint([&](int candidate_ev) {
                  return event_before_bin(candidate_ev, next_chunk_bin);
                });
      }
      k = next_k;
    }
  }
  for (int c = c_vis_first; c <= c_vis_last; ++c) {
    selection.chunk_indices.push_back(c);
  }
  return selection;
}

Timeline::MonotonicZoomGpuResult Timeline::TryDrawMonotonicZoomMipChunksGpu(
    const ZoomMipChunkDrawRequest& request,
    const ZoomMipChunkSelection& selection,
    absl::Span<const ZoomMipEntry* const> entries) {
  const MipTileDrawRequest& tr = request.tile_request;
  absl::InlinedVector<ZoomMipChunkSlice, kMaxZoomMipChunksPerLevelDraw> slices;
  slices.reserve(entries.size());
  size_t total_visible_tiles = 0;
  for (size_t idx = 0; idx < entries.size(); ++idx) {
    const int c = selection.chunk_indices[idx];
    const ZoomMipEntry* entry = entries[idx];
    if (entry->tiles.empty()) {
      continue;
    }
    const internal::TileSliceRange range = VisibleZoomChunkTileRange(
        entry->tiles, c, selection.c_vis_first, selection.c_vis_last,
        tr.visible_start_time, tr.visible_end_time);
    if (range.last > range.first) {
      slices.push_back(ZoomMipChunkSlice{.entry = entry,
                                         .first_tile = range.first,
                                         .last_tile = range.last});
      total_visible_tiles += (range.last - range.first);
    }
  }
  if (!PassesMipTileReductionGate(tr, total_visible_tiles,
                                  /*use_dynamic_gpu_threshold=*/true)) {
    return MonotonicZoomGpuResult::kRejected;
  }

  uint32_t first_inst = UINT32_MAX;
  const auto append_slices_to_scratch = [&]() {
    dynamic_raw_scratch_.clear();
    dynamic_raw_scratch_.reserve(total_visible_tiles);
    for (const ZoomMipChunkSlice& s : slices) {
      dynamic_raw_scratch_.insert(
          dynamic_raw_scratch_.end(),
          s.entry->gpu_instances.begin() + static_cast<ptrdiff_t>(s.first_tile),
          s.entry->gpu_instances.begin() + static_cast<ptrdiff_t>(s.last_tile));
    }
  };
#ifdef __EMSCRIPTEN__
  if (slices.size() == 1) {
    const ZoomMipChunkSlice& s = slices.front();
    first_inst = AppendDynamicGpuFlameInstances(
        absl::MakeConstSpan(s.entry->gpu_instances)
            .subspan(s.first_tile, s.last_tile - s.first_tile));
  } else {
    append_slices_to_scratch();
    first_inst = AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
  }
#else
  if (total_visible_tiles <= max_dynamic_gpu_flame_instances_for_test_ &&
      dynamic_flame_test_offset_ <=
          max_dynamic_gpu_flame_instances_for_test_ - total_visible_tiles) {
    append_slices_to_scratch();
    first_inst = AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
  }
#endif
  if (first_inst == UINT32_MAX) {
    return MonotonicZoomGpuResult::kFallbackToTiles;
  }

  const MipRowGeometry row = ComputeMipRowGeometry(tr);
  AddGpuFlameBatch(tr.draw_list,
                   MakeMipGpuFlameBatch(
                       first_inst, static_cast<uint32_t>(total_visible_tiles),
                       tr.visible_start_time, tr.px_per_time_unit, tr.pos,
                       tr.max.x, row.y_top, row.y_bottom,
                       /*is_dynamic=*/true));

  HoveredTileState hovered;
  std::vector<int>& multi_selected_overlays = mip_outline_scratch_;
  multi_selected_overlays.clear();
  const bool can_outline_multi_selected = CanOutlineMultiSelectedEvents(tr);
  if (row.row_hovered_y || can_outline_multi_selected) {
    for (const ZoomMipChunkSlice& s : slices) {
      const bool slice_can_outline_multi_selected =
          can_outline_multi_selected &&
          (tr.has_instant_events ||
           s.entry->max_dom_dur * tr.px_per_time_unit >=
               kMinMultiSelectionOutlineWidth);
      if (!row.row_hovered_y && !slice_can_outline_multi_selected) continue;
      for (size_t ti = s.first_tile; ti < s.last_tile; ++ti) {
        const LevelMipTile& tile = s.entry->tiles[ti];
        if (row.row_hovered_y) {
          UpdateHoveredMipTile(tile, tr, row.mouse_pos.x, hovered);
        }
        if (slice_can_outline_multi_selected &&
            IsMultiSelectedMipTileEventOutlined(tile.dominant_event_index,
                                                tr)) {
          multi_selected_overlays.push_back(tile.dominant_event_index);
        }
      }
    }
  }
  if (multi_selected_overlays.size() > 1) {
    absl::c_sort(multi_selected_overlays);
    multi_selected_overlays.erase(
        std::unique(multi_selected_overlays.begin(),
                    multi_selected_overlays.end()),
        multi_selected_overlays.end());
  }

  if (tr.level_max_duration * tr.px_per_time_unit >= kMinTextWidth) {
    DrawZoomMipSliceTextCandidates(request, slices, hovered.dom_idx);
  }

  DrawMipSelectedAndHoveredOverlays(tr, hovered, multi_selected_overlays);
  return MonotonicZoomGpuResult::kRendered;
}

void Timeline::CollectZoomVisibleTiles(
    const ZoomMipChunkDrawRequest& request,
    const ZoomMipChunkSelection& selection,
    absl::Span<const ZoomMipEntry* const> entries) {
  DCHECK(timeline_data_.all_levels_start_sorted);
  const MipTileDrawRequest& tr = request.tile_request;
  zoom_visible_tiles_scratch_.clear();
  for (size_t idx = 0; idx < entries.size(); ++idx) {
    const int c = selection.chunk_indices[idx];
    const ZoomMipEntry* entry = entries[idx];
    if (entry->tiles.empty()) {
      continue;
    }
    if (entry->max_end_monotonic ||
        (c > selection.c_vis_first && c < selection.c_vis_last)) {
      const internal::TileSliceRange range = VisibleZoomChunkTileRange(
          entry->tiles, c, selection.c_vis_first, selection.c_vis_last,
          tr.visible_start_time, tr.visible_end_time);
      zoom_visible_tiles_scratch_.insert(
          zoom_visible_tiles_scratch_.end(),
          entry->tiles.begin() + static_cast<ptrdiff_t>(range.first),
          entry->tiles.begin() + static_cast<ptrdiff_t>(range.last));
    } else {
      for (const LevelMipTile& tile : entry->tiles) {
        if (tile.max_end >= tr.visible_start_time &&
            tile.min_start <= tr.visible_end_time) {
          zoom_visible_tiles_scratch_.push_back(tile);
        }
      }
    }
  }
}

bool Timeline::TryDrawZoomMipChunksForLevel(
    const ZoomMipChunkDrawRequest& request) {
  if (!timeline_data_.all_levels_start_sorted) {
    return false;
  }
  const MipTileDrawRequest& tr = request.tile_request;
  DCHECK_GE(tr.global_level, 0);
  DCHECK_LT(static_cast<size_t>(tr.global_level), level_mip_pyramids_.size());
  const ZoomMipChunkSelection selection =
      SelectZoomMipChunks(level_mip_pyramids_[tr.global_level], request);
  if (selection.chunk_indices.empty()) {
    return false;
  }
  absl::InlinedVector<const ZoomMipEntry*, kMaxZoomMipChunksPerLevelDraw>
      entries;
  entries.reserve(selection.chunk_indices.size());
  bool all_monotonic = true;
  for (const int c : selection.chunk_indices) {
    const ZoomMipEntry* entry =
        GetOrBuildZoomMipChunk(tr.global_level, selection.zoom_tier, c,
                               /*pinned_front_count=*/entries.size());
    if (entry == nullptr) {
      return false;
    }
    entries.push_back(entry);
    if (!entry->max_end_monotonic) {
      all_monotonic = false;
    }
  }

  bool gpu_append_failed = false;
  if (all_monotonic && IsGpuFlameBatchingAvailable()) {
    const MonotonicZoomGpuResult gpu_result =
        TryDrawMonotonicZoomMipChunksGpu(request, selection, entries);
    if (gpu_result == MonotonicZoomGpuResult::kRendered) {
      return true;
    }
    if (gpu_result == MonotonicZoomGpuResult::kRejected) {
      return false;
    }
    gpu_append_failed = true;
  }

  CollectZoomVisibleTiles(request, selection, entries);
  MipTileDrawRequest tile_request = tr;
  tile_request.tiles = zoom_visible_tiles_scratch_;
  tile_request.prefix_max_ends = {};
  tile_request.static_gpu_offset = UINT32_MAX;
  tile_request.stream_to_dynamic_gpu = !gpu_append_failed;
  tile_request.raw_events_compacted = false;
  tile_request.tiles_already_clipped = true;
  return TryDrawMipTilesForLevel(tile_request);
}

bool Timeline::TryDrawMipTilesForLevel(const MipTileDrawRequest& request) {
  internal::TileSliceRange range{.first = 0, .last = request.tiles.size()};
  if (!request.tiles_already_clipped) {
    range = internal::FindVisibleTileRange(
        request.tiles, request.visible_start_time, request.visible_end_time,
        request.prefix_max_ends);
  }
  const absl::Span<const LevelMipTile> visible_tiles =
      request.tiles.subspan(range.first, range.last - range.first);
  size_t actual_visible_tiles = visible_tiles.size();
  if (!request.raw_events_compacted && !request.prefix_max_ends.empty()) {
    actual_visible_tiles = 0;
    for (const LevelMipTile& tile : visible_tiles) {
      if (tile.max_end >= request.visible_start_time) {
        ++actual_visible_tiles;
      }
    }
  }
  const bool dynamic_gpu_mip =
      request.stream_to_dynamic_gpu && IsGpuFlameBatchingAvailable();
  if (!PassesMipTileReductionGate(request, actual_visible_tiles,
                                  dynamic_gpu_mip)) {
    return false;
  }

  const MipRowGeometry row = ComputeMipRowGeometry(request);

  const size_t total_events = timeline_data_.total_events();
  HoveredTileState hovered;
  uint32_t first_inst = UINT32_MAX;
  uint32_t batch_instance_count = 0;
  bool is_dynamic = false;
  if (!visible_tiles.empty() && IsGpuFlameBatchingAvailable()) {
    if (request.stream_to_dynamic_gpu) {
      dynamic_raw_scratch_.clear();
      dynamic_raw_scratch_.reserve(visible_tiles.size());
      for (const LevelMipTile& tile : visible_tiles) {
        DCHECK_GE(tile.max_end, request.visible_start_time);
        dynamic_raw_scratch_.push_back(MakeGpuFlameInstance(
            tile.min_start, tile.max_end, tile.blended_color));
      }
      batch_instance_count = static_cast<uint32_t>(dynamic_raw_scratch_.size());
      DCHECK_GT(batch_instance_count, 0u);
      first_inst = AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
      if (first_inst == UINT32_MAX &&
          !PassesMipTileReductionGate(request, actual_visible_tiles,
                                      /*use_dynamic_gpu_threshold=*/false)) {
        return false;
      }
      is_dynamic = true;
    } else if (request.static_gpu_offset != UINT32_MAX) {
      first_inst =
          request.static_gpu_offset + static_cast<uint32_t>(range.first);
      batch_instance_count = static_cast<uint32_t>(visible_tiles.size());
    }
  }

  std::vector<int>& multi_selected_overlays = mip_outline_scratch_;
  multi_selected_overlays.clear();
  const bool can_outline_multi_selected =
      CanOutlineMultiSelectedEvents(request);
  if (first_inst != UINT32_MAX && batch_instance_count > 0) {
    AddGpuFlameBatch(request.draw_list,
                     MakeMipGpuFlameBatch(first_inst, batch_instance_count,
                                          request.visible_start_time,
                                          request.px_per_time_unit, request.pos,
                                          request.max.x, row.y_top,
                                          row.y_bottom, is_dynamic));
    const bool can_draw_text =
        request.level_max_duration * request.px_per_time_unit >= kMinTextWidth;
    if (row.row_hovered_y || can_draw_text || can_outline_multi_selected) {
      for (const LevelMipTile& tile : visible_tiles) {
        if (tile.max_end < request.visible_start_time) {
          continue;
        }
        const int dom_idx = tile.dominant_event_index;
        if (dom_idx < 0 || static_cast<size_t>(dom_idx) >= total_events) {
          continue;
        }
        if (row.row_hovered_y) {
          UpdateHoveredMipTile(tile, request, row.mouse_pos.x, hovered);
        }
        const bool is_multi_selected_outlined =
            can_outline_multi_selected &&
            IsMultiSelectedMipTileEventOutlined(dom_idx, request);
        if (is_multi_selected_outlined) {
          multi_selected_overlays.push_back(dom_idx);
        }
        const bool passes_occ_prefilter =
            !timeline_data_.all_levels_start_sorted ||
            static_cast<double>(tile.total_occupied_dur) * (1.0 + 1e-6) *
                    request.px_per_time_unit >=
                kMinTextWidth;
        if (can_draw_text && passes_occ_prefilter) {
          const Microseconds dom_start = timeline_data_.EntryStartUs(dom_idx);
          const Microseconds dom_dur = timeline_data_.EntryTotalUs(dom_idx);
          const Microseconds dom_end = dom_start + dom_dur;
          if (dom_idx != selected_event_index_ &&
              !is_multi_selected_outlined &&
              dom_dur * request.px_per_time_unit >= kMinTextWidth &&
              hovered.dom_idx != dom_idx) {
            const EventRect rect = CalculateEventRect(
                dom_start, dom_end, request.pos.x, request.pos.y,
                request.px_per_time_unit, request.level_in_group, request.max.x,
                request.event_height, request.padding_bottom);
            DrawEventTextOnly(dom_idx, rect, request.draw_list, request.group);
          }
        }
      }
    }
  } else {
    Pixel last_mip_right = -std::numeric_limits<Pixel>::infinity();
    for (const LevelMipTile& tile : visible_tiles) {
      if (tile.max_end < request.visible_start_time) {
        continue;
      }
      const int dom_idx = tile.dominant_event_index;
      const bool has_valid_dom =
          dom_idx >= 0 && static_cast<size_t>(dom_idx) < total_events;
      // Drawn after all tiles, so that no other tile covers the outline.
      const bool is_multi_selected_outlined =
          can_outline_multi_selected &&
          IsMultiSelectedMipTileEventOutlined(dom_idx, request);
      if (is_multi_selected_outlined) {
        multi_selected_overlays.push_back(dom_idx);
      }
      if (has_valid_dom) {
        const Microseconds dom_start = timeline_data_.EntryStartUs(dom_idx);
        const Microseconds dom_dur = timeline_data_.EntryTotalUs(dom_idx);
        const Microseconds dom_end = dom_start + dom_dur;

        if (dom_idx != selected_event_index_ && !is_multi_selected_outlined &&
            (tile.count == 1 ||
             (dom_end - dom_start) * request.px_per_time_unit >=
                 kMinTextWidth)) {
          const EventRect rect = CalculateEventRect(
              dom_start, dom_end, request.pos.x, request.pos.y,
              request.px_per_time_unit, request.level_in_group, request.max.x,
              request.event_height, request.padding_bottom);
          if (rect.right > rect.left) {
            last_mip_right = std::max(last_mip_right, rect.right);
          }
          DrawEvent(request.group_index, dom_idx, rect, request.draw_list);
          continue;
        }
      } else if (tile.blended_color == 0) {
        continue;
      }

      Pixel left = TimeToScreenX(tile.min_start, request.pos.x,
                                 request.px_per_time_unit);
      Pixel right =
          TimeToScreenX(tile.max_end, request.pos.x, request.px_per_time_unit);
      if (right < left) std::swap(left, right);
      right = std::max(right, left + kEventMinimumDrawWidth);
      if (left < last_mip_right && right <= last_mip_right + 0.5f) {
        continue;
      }
      left = std::max(left, request.pos.x);
      right = std::min(right, request.pos.x + request.max.x);
      if (right <= left) continue;

      if (has_valid_dom && row.row_hovered_y && row.mouse_pos.x >= left &&
          row.mouse_pos.x <= right) {
        hovered.dom_idx = dom_idx;
        hovered.left = left;
        hovered.right = right;
      }

      const ImU32 color =
          tile.blended_color != 0
              ? tile.blended_color
              : (has_valid_dom ? GetEventColor(request.group, dom_idx) : 0u);
      last_mip_right = std::max(last_mip_right, right);
      request.draw_list->AddRectFilled(ImVec2(left, row.y_top),
                                       ImVec2(right, row.y_bottom), color,
                                       kCornerRounding, kImDrawFlags);
    }
  }
  if (multi_selected_overlays.size() > 1) {
    absl::c_sort(multi_selected_overlays);
    multi_selected_overlays.erase(
        std::unique(multi_selected_overlays.begin(),
                    multi_selected_overlays.end()),
        multi_selected_overlays.end());
  }

  DrawMipSelectedAndHoveredOverlays(request, hovered, multi_selected_overlays);
  return true;
}

Timeline::DynamicGpuHoveredEvent Timeline::CollectDynamicGpuLevelInstances(
    const DynamicGpuLevelDrawRequest& request, Pixel y_top, Pixel y_bottom) {
  const size_t visible_count = request.events.size();
  dynamic_raw_scratch_.clear();
  // NOMUTANTS(SBR): Capacity hint only; emitted instances are unchanged.
  dynamic_raw_scratch_.reserve(
      ComputeDynamicRawScratchReserveCap(visible_count, request.max.x));
  dynamic_instant_scratch_.clear();
  dynamic_text_scratch_.clear();

  const double subpixel_limit = 0.5 / request.px_per_time_unit;
  const size_t total_events = timeline_data_.total_events();
  const internal::EventColorLookup color_lookup = MakeEventColorLookup();
  const bool is_contiguous = request.events.is_contiguous();
  const size_t base = is_contiguous ? request.events.start_index() : 0;
  const bool can_gallop = CanGallopLevel(request.global_level, request.events);

  const ImVec2 mouse_pos = ImGui::GetMousePos();
  const bool row_hovered_y = !IsTimelineCanvasHoverSuppressed() &&
                             mouse_pos.y >= y_top && mouse_pos.y <= y_bottom;
  HoveredTileState hovered;
  size_t hovered_overlay_insert_index = 0;

  for (size_t k = 0; k < visible_count; ++k) {
    const int event_index = request.events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const Microseconds end = start + dur;
    if (!(end >= request.visible_start_time &&
          start <= request.visible_end_time)) {
      continue;
    }
    const bool is_instant = dur <= 1e-06;
    const Pixel clipped_width = static_cast<Pixel>(
        (std::min(end, request.visible_end_time) -
         std::max(start, request.visible_start_time)) *
        request.px_per_time_unit);
    // Outlined events are drawn on top of the GPU batch. The width limit keeps
    // subpixel runs intact and bounds the number of these events per row.
    if (is_instant || IsEventOutlined(event_index, is_instant, clipped_width)) {
      dynamic_instant_scratch_.push_back(event_index);
      continue;
    }

    if (row_hovered_y &&
        UpdateHoveredTile(event_index, start, end, request.pos, request.max.x,
                          request.px_per_time_unit, mouse_pos.x, hovered)) {
      hovered_overlay_insert_index = dynamic_instant_scratch_.size();
    }

    if (dur * request.px_per_time_unit >= kMinTextWidth) {
      dynamic_text_scratch_.push_back(event_index);
    }

    if (dur < subpixel_limit) {
      const double pending_start = start;
      double pending_end = end;
      const uint32_t pending_color = color_lookup(request.group, event_index);
      const Microseconds col_limit = pending_start + subpixel_limit;

      if (can_gallop) {
        size_t upper = visible_count;
        if (selected_event_index_ >= 0 &&
            static_cast<size_t>(selected_event_index_) > base + k) {
          upper = std::min(upper,
                           static_cast<size_t>(selected_event_index_) - base);
        }
        k = GallopSubpixelRunEnd(base, k, upper, col_limit, subpixel_limit);
        const size_t last_idx = base + k;
        pending_end =
            std::max(pending_end, timeline_data_.EntryStartUs(last_idx) +
                                      timeline_data_.EntryTotalUs(last_idx));
      } else {
        while (k + 1 < visible_count) {
          const int probe_idx = request.events[k + 1];
          if (probe_idx < 0 || static_cast<size_t>(probe_idx) >= total_events ||
              probe_idx == selected_event_index_) {
            break;
          }
          const Microseconds probe_start =
              timeline_data_.EntryStartUs(probe_idx);
          if (!(probe_start >= pending_start && probe_start < col_limit)) {
            break;
          }
          const Microseconds probe_dur = timeline_data_.EntryTotalUs(probe_idx);
          if (!(probe_dur > 1e-06 && probe_dur < subpixel_limit)) {
            break;
          }
          pending_end = std::max(pending_end, probe_start + probe_dur);
          ++k;
        }
      }
      dynamic_raw_scratch_.push_back(
          MakeGpuFlameInstance(pending_start, pending_end, pending_color));
    } else {
      dynamic_raw_scratch_.push_back(MakeGpuFlameInstance(
          start, end, color_lookup(request.group, event_index)));
    }
  }
  return {.event_index = hovered.dom_idx,
          .overlay_insert_index = hovered_overlay_insert_index};
}

void Timeline::DrawDynamicGpuBackgroundLabels(
    const DynamicGpuLevelDrawRequest& request, int hovered_idx) {
  const auto make_event_rect = [this, &request](Microseconds start,
                                                Microseconds end) {
    return CalculateEventRect(start, end, request.pos.x, request.pos.y,
                              request.px_per_time_unit, request.level_in_group,
                              request.max.x, request.event_height,
                              request.padding_bottom);
  };
  for (size_t t = 0; t < dynamic_text_scratch_.size(); ++t) {
    const int event_index = dynamic_text_scratch_[t];
    if (hovered_idx == event_index) {
      continue;
    }
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds end = start + timeline_data_.EntryTotalUs(event_index);
    EventRect rect = make_event_rect(start, end);
    if (t + 1 < dynamic_text_scratch_.size()) {
      const int next_idx = dynamic_text_scratch_[t + 1];
      const Microseconds next_start = timeline_data_.EntryStartUs(next_idx);
      const Microseconds next_end =
          next_start + timeline_data_.EntryTotalUs(next_idx);
      const EventRect next_rect = make_event_rect(next_start, next_end);
      if (next_rect.left <= rect.left && next_rect.right >= rect.right) {
        continue;
      }
      if (next_rect.left > rect.left && next_rect.left < rect.right) {
        rect.right = next_rect.left;
      }
    }
    if (rect.right - rect.left >= kMinTextWidth) {
      DrawEventTextOnly(event_index, rect, request.draw_list, request.group);
    }
  }
}

void Timeline::DrawDynamicGpuEventOverlays(
    const DynamicGpuLevelDrawRequest& request,
    const DynamicGpuHoveredEvent& hovered) {
  const auto make_event_rect = [this, &request](Microseconds start,
                                                Microseconds end) {
    return CalculateEventRect(start, end, request.pos.x, request.pos.y,
                              request.px_per_time_unit, request.level_in_group,
                              request.max.x, request.event_height,
                              request.padding_bottom);
  };
  auto draw_hovered_event = [&]() {
    const Microseconds s = timeline_data_.EntryStartUs(hovered.event_index);
    const Microseconds e =
        s + ClampNonNegativeDuration(
                timeline_data_.EntryTotalUs(hovered.event_index));
    DrawEvent(request.group_index, hovered.event_index, make_event_rect(s, e),
              request.draw_list);
  };

  bool hovered_drawn = false;
  const int initial_selected_event_index = selected_event_index_;
  Pixel last_instant_px_col = -std::numeric_limits<Pixel>::infinity();
  Pixel last_multi_selected_instant_px_col = last_instant_px_col;
  for (size_t i = 0; i < dynamic_instant_scratch_.size(); ++i) {
    if (hovered.event_index >= 0 && !hovered_drawn &&
        i == hovered.overlay_insert_index) {
      draw_hovered_event();
      hovered_drawn = true;
    }
    const int event_index = dynamic_instant_scratch_[i];
    const Microseconds start = timeline_data_.EntryStartUs(event_index);
    const Microseconds dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const Microseconds end = start + dur;
    const bool is_instant = dur <= 1e-06;
    if (is_instant) {
      const Pixel px_col = std::floor(
          TimeToScreenX(start, request.pos.x, request.px_per_time_unit));
      // Besides the selected event, draw at most one instant event per pixel
      // column, plus one of the multi-selection so that its outline shows.
      const bool is_multi_selected =
          selected_event_indices_.contains(event_index);
      if (event_index != initial_selected_event_index &&
          event_index != selected_event_index_ &&
          px_col == (is_multi_selected ? last_multi_selected_instant_px_col
                                       : last_instant_px_col)) {
        continue;
      }
      last_instant_px_col = px_col;
      if (is_multi_selected) last_multi_selected_instant_px_col = px_col;
    }
    DrawEvent(request.group_index, event_index, make_event_rect(start, end),
              request.draw_list);
  }

  if (hovered.event_index >= 0 && !hovered_drawn) {
    draw_hovered_event();
  }
}

bool Timeline::TryDrawDynamicGpuEventsForLevel(
    const DynamicGpuLevelDrawRequest& request) {
  if (request.events.empty() || request.px_per_time_unit <= 0.0 ||
      !IsGpuFlameBatchingAvailable()) {
    return false;
  }

  const Pixel y_top =
      request.pos.y +
      request.level_in_group * (request.event_height + request.padding_bottom);
  const Pixel y_bottom = y_top + request.event_height;
  const DynamicGpuHoveredEvent hovered =
      CollectDynamicGpuLevelInstances(request, y_top, y_bottom);

  if (!dynamic_raw_scratch_.empty()) {
    const uint32_t first_inst =
        AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
    if (first_inst == UINT32_MAX) {
      return false;
    }
    AddGpuFlameBatch(
        request.draw_list,
        GpuFlameBatch{
            .first_instance = first_inst,
            .instance_count =
                static_cast<uint32_t>(dynamic_raw_scratch_.size()),
            .visible_start_us = request.visible_start_time,
            .px_per_us = static_cast<float>(request.px_per_time_unit),
            .screen_x_offset = request.pos.x,
            .timeline_width = request.max.x,
            .y_top = y_top,
            .y_bottom = y_bottom,
            .min_width_px = kEventMinimumDrawWidth,
            .padding_right_px = kEventPaddingRight,
            .alpha_multiplier = 1.0f,
            .edge_darken_factor =
                OpCategoryEdgeDarkenFactorForGroup(request.group),
            .is_dynamic = true,
        });
  }

  DrawDynamicGpuBackgroundLabels(request, hovered.event_index);
  DrawDynamicGpuEventOverlays(request, hovered);
  return true;
}

bool Timeline::TryDrawDynamicGpuPreviewForLevel(
    int global_level, LevelEventsView visible_events,
    const Group* absl_nullable group, Microseconds visible_start,
    Microseconds visible_end, double px_per_time_unit, const ImVec2& pos,
    Pixel group_height, ImDrawList* absl_nullable draw_list,
    const internal::EventColorLookup& color_lookup) {
  if (px_per_time_unit <= 0.0 || visible_events.empty() ||
      !IsGpuFlameBatchingAvailable()) {
    return false;
  }
  dynamic_raw_scratch_.clear();
  // NOMUTANTS(SBR): Capacity hint only; emitted preview instances are
  // unchanged.
  dynamic_raw_scratch_.reserve(ComputeDynamicRawScratchReserveCap(
      visible_events.size(), current_timeline_width_));

  const size_t total_events = timeline_data_.total_events();
  const double subpixel_limit = 0.5 / px_per_time_unit;
  const bool can_gallop = CanGallopLevel(global_level, visible_events);
  const size_t base = can_gallop ? visible_events.start_index() : 0;
  double pending_start = -1.0;
  double pending_end = -1.0;
  uint32_t pending_color = 0;
  bool has_pending = false;

  auto append_inst = [&](double s_val, double e_val, uint32_t c) {
    dynamic_raw_scratch_.push_back(MakeGpuFlameInstance(s_val, e_val, c));
  };

  for (size_t k = 0; k < visible_events.size(); ++k) {
    const int event_index = visible_events[k];
    if (event_index < 0 || static_cast<size_t>(event_index) >= total_events) {
      continue;
    }
    const double s = timeline_data_.EntryStartUs(event_index);
    const double dur =
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(event_index));
    const double e = s + dur;
    if (!(e > visible_start && s < visible_end && dur > 1e-06)) {
      continue;
    }
    if (dur < subpixel_limit) {
      if (can_gallop) {
        const size_t run_end_k = GallopSubpixelRunEnd(
            base, k, visible_events.size(),
            std::min(s + subpixel_limit, visible_end), subpixel_limit);
        const size_t last_idx = base + run_end_k;
        const double run_end =
            std::max(e, timeline_data_.EntryStartUs(last_idx) +
                            timeline_data_.EntryTotalUs(last_idx));
        append_inst(s, run_end, color_lookup(group, event_index));
        k = run_end_k;
        continue;
      }
      if (has_pending && s >= pending_start &&
          s < pending_start + subpixel_limit) {
        pending_end = std::max(pending_end, e);
        continue;
      }
      if (has_pending) {
        append_inst(pending_start, pending_end, pending_color);
      }
      pending_start = s;
      pending_end = e;
      pending_color = color_lookup(group, event_index);
      has_pending = true;
      continue;
    }
    if (has_pending) {
      append_inst(pending_start, pending_end, pending_color);
      has_pending = false;
    }
    append_inst(s, e, color_lookup(group, event_index));
  }
  if (has_pending) {
    append_inst(pending_start, pending_end, pending_color);
  }

  if (dynamic_raw_scratch_.empty()) {
    return true;
  }
  const uint32_t first_inst =
      AppendDynamicGpuFlameInstances(dynamic_raw_scratch_);
  if (first_inst == UINT32_MAX) {
    return false;
  }
  AddGpuFlameBatch(
      draw_list,
      GpuFlameBatch{
          .first_instance = first_inst,
          .instance_count = static_cast<uint32_t>(dynamic_raw_scratch_.size()),
          .visible_start_us = visible_start,
          .px_per_us = static_cast<float>(px_per_time_unit),
          .screen_x_offset = pos.x,
          .timeline_width = current_timeline_width_,
          .y_top = pos.y,
          .y_bottom = pos.y + group_height,
          .min_width_px = kEventMinimumDrawWidth,
          .padding_right_px = 0.0f,
          .alpha_multiplier = kGroupPreviewOpacity,
          .is_dynamic = true,
      });
  return true;
}

}  // namespace traceviewer
