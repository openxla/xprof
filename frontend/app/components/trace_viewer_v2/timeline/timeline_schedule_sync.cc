#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

// Returns true for non-instruction scope/region flame tracks in Static Kernel
// Viewer ("Regions", "Named Scope", and "Pallas Primitives").
bool IsScopeOrRegionFlameGroup(absl::string_view group_name) {
  return group_name == "Regions" || group_name == "Named Scope" ||
         group_name == "Pallas Primitives";
}

// Returns true for Static Kernel Viewer lanes whose events mirror instructions
// that are already present on a functional-unit lane (e.g. "Spills / Fills"
// re-plots the register allocator's spill and fill instructions from the VLD /
// VST lanes). Such lanes hover and select like unit lanes but must be excluded
// from per-unit instruction aggregates so nothing is double-counted.
bool IsDerivedInstructionLane(absl::string_view group_name) {
  return group_name == "Spills / Fills";
}

// Counts events on `level` whose start timestamp falls in `[start, end)`.
int CountLevelEventsInStartRange(const FlameChartTimelineData& data, int level,
                                 Microseconds start, Microseconds end) {
  const size_t num_entries = data.TimedEventCount();
  const LevelEventsView events = data.LevelEvents(level);
  const size_t first = events.PartitionPoint([&](int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < num_entries &&
           data.EntryStartUs(idx) < start;
  });
  const size_t count = events.Subrange(first).PartitionPoint([&](int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < num_entries &&
           data.EntryStartUs(idx) < end;
  });
  return static_cast<int>(count);
}

// Invokes `fn(int idx)` for each valid event on `level` starting from the first
// event where `is_before(idx)` is false, stopping early if `fn` returns false.
template <typename BeforePred, typename Fn>
void ForEachLevelEventFrom(const FlameChartTimelineData& data, int level,
                           BeforePred&& is_before, Fn&& fn) {
  const size_t num_entries = data.TimedEventCount();
  const LevelEventsView events = data.LevelEvents(level);
  const size_t first = events.PartitionPoint([&](int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < num_entries && is_before(idx);
  });
  for (size_t i = first; i < events.size(); ++i) {
    const int idx = events[i];
    if (idx < 0 || static_cast<size_t>(idx) >= num_entries) continue;
    if (!fn(idx)) break;
  }
}

// Invokes `fn(int idx, size_t weight)` for events on `level`. When the level
// exceeds `max_samples`, advances by time bucket using `PartitionPoint` so wide
// spans after dense bursts are never skipped and `weight` reflects the exact
// number of events represented (`next_i - i`).
template <typename Fn>
void ForEachSampledLevelEvent(const FlameChartTimelineData& data, int level,
                              Microseconds data_start, Microseconds data_end,
                              size_t max_samples, Fn&& fn) {
  const size_t num_entries = data.TimedEventCount();
  const LevelEventsView events = data.LevelEvents(level);
  const size_t count = events.size();
  if (count == 0) return;
  const Microseconds bucket_width =
      (max_samples > 0 && count > max_samples && data_end > data_start)
          ? (data_end - data_start) / static_cast<double>(max_samples)
          : 0.0;
  if (bucket_width <= 0.0) {
    for (size_t i = 0; i < count; ++i) {
      const int idx = events[i];
      if (idx < 0 || static_cast<size_t>(idx) >= num_entries) continue;
      fn(idx, size_t{1});
    }
    return;
  }
  for (size_t i = 0; i < count;) {
    const int idx = events[i];
    if (idx < 0 || static_cast<size_t>(idx) >= num_entries) {
      ++i;
      continue;
    }
    const Microseconds s = data.EntryStartUs(idx);
    const Microseconds e = s + data.EntryTotalUs(idx);
    const Microseconds next_time = std::max(s + bucket_width, e);
    size_t next_i =
        i + 1 + events.Subrange(i + 1).PartitionPoint([&](int candidate) {
          return candidate >= 0 &&
                 static_cast<size_t>(candidate) < num_entries &&
                 data.EntryStartUs(candidate) < next_time;
        });
    // Avoid skipping a wide event that starts inside the bucket and extends
    // past `next_time`.
    if (next_i > i + 1) {
      const int last_idx = events[next_i - 1];
      if (last_idx >= 0 && static_cast<size_t>(last_idx) < num_entries &&
          data.EntryStartUs(last_idx) + data.EntryTotalUs(last_idx) >
              next_time) {
        --next_i;
      }
    }
    fn(idx, next_i - i);
    i = next_i;
  }
}

// Returns true for flame lanes whose events each represent exactly one
// scheduled instruction and should therefore contribute to per-unit counts.
bool IsUnitInstructionLane(absl::string_view group_name) {
  return !IsScopeOrRegionFlameGroup(group_name) &&
         !IsDerivedInstructionLane(group_name);
}

// Formats an ImU32 color (0xAABBGGRR) as a lowercase CSS #rrggbb hex string.
std::string FormatCssHexColor(ImU32 color) {
  return absl::StrFormat("#%02x%02x%02x", color & 0xFF, (color >> 8) & 0xFF,
                         (color >> 16) & 0xFF);
}

// Formats an ImU32 color (0xAABBGGRR) as a lowercase CSS #rrggbbaa hex string.
std::string FormatCssHexColorWithAlpha(ImU32 color) {
  return absl::StrFormat("#%02x%02x%02x%02x", color & 0xFF, (color >> 8) & 0xFF,
                         (color >> 16) & 0xFF, (color >> 24) & 0xFF);
}

// Accumulates duration-weighted RGB channels, mirroring how the canvas blends
// the colors of sub-pixel events into a single overview tile.
struct ColorAccumulator {
  double weight = 0.0;
  double r = 0.0;
  double g = 0.0;
  double b = 0.0;

  void Add(ImU32 color, double w) {
    weight += w;
    r += w * static_cast<double>((color >> IM_COL32_R_SHIFT) & 0xFF);
    g += w * static_cast<double>((color >> IM_COL32_G_SHIFT) & 0xFF);
    b += w * static_cast<double>((color >> IM_COL32_B_SHIFT) & 0xFF);
  }

  void Add(const ColorAccumulator& other) {
    weight += other.weight;
    r += other.r;
    g += other.g;
    b += other.b;
  }

  // Returns the blended color with the given alpha, or 0 if nothing was added.
  ImU32 Blend(ImU32 alpha = 0xFF) const {
    if (weight <= 0.0) return 0;
    auto channel = [this](double sum) {
      return static_cast<ImU32>(
          std::clamp(std::lround(sum / weight), 0L, 255L));
    };
    return IM_COL32(channel(r), channel(g), channel(b), alpha);
  }
};

// One cell of a minimap activity lane. `coverage_slots` is a bitmask of the
// equal-width sub-slots of the cell that contain at least one event, which
// approximates how much of the cell the canvas paints at overview zoom.
struct MinimapLaneCell {
  ColorAccumulator color;
  uint8_t coverage_slots = 0;
};

// Number of coverage sub-slots tracked per lane cell (bits of
// `MinimapLaneCell::coverage_slots`).
constexpr int kLaneCellCoverageSlots = 8;

// Opacity of a lane cell with a single occupied sub-slot. Fully covered cells
// are opaque so dense activity matches the canvas colors exactly.
constexpr double kMinLaneCellAlpha = 0.4;

struct InstructionSummary {
  std::string track_name;
  std::string name;
  int count = 0;
  Microseconds total_bundles = 0.0;
  int first_event_index = -1;
};

std::vector<EventData> BuildTopInstructionEventData(
    absl::flat_hash_map<std::pair<absl::string_view, absl::string_view>,
                        InstructionSummary>& instruction_map) {
  std::vector<InstructionSummary> sorted_instructions;
  sorted_instructions.reserve(instruction_map.size());
  for (auto& [key, summary] : instruction_map) {
    sorted_instructions.push_back(std::move(summary));
  }
  std::sort(sorted_instructions.begin(), sorted_instructions.end(),
            [](const InstructionSummary& a, const InstructionSummary& b) {
              if (a.count != b.count) return a.count > b.count;
              if (a.total_bundles != b.total_bundles) {
                return a.total_bundles > b.total_bundles;
              }
              return a.name < b.name;
            });

  constexpr size_t kMaxTopInstructions = 24;
  std::vector<EventData> top_instructions;
  const size_t limit =
      std::min(sorted_instructions.size(), kMaxTopInstructions);
  top_instructions.reserve(limit);
  for (size_t i = 0; i < limit; ++i) {
    const auto& s = sorted_instructions[i];
    EventData item;
    item.try_emplace(kEventSelectedName, s.name);
    item.try_emplace("trackName", s.track_name);
    item.try_emplace("count", s.count);
    item.try_emplace("totalBundles", s.total_bundles);
    item.try_emplace("firstEventIndex", s.first_event_index);
    top_instructions.push_back(std::move(item));
  }
  return top_instructions;
}

struct CounterRangeSummary {
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
  Microseconds peak_bundle = 0.0;
  Microseconds active_bundles = 0.0;
  int sample_count = 0;
};

CounterRangeSummary ComputeCounterRangeSummary(const CounterData& counter_data,
                                               Microseconds start,
                                               Microseconds end) {
  CounterRangeSummary summary;
  const Microseconds dur = end - start;
  if (dur <= 0.0 || counter_data.timestamps.empty() ||
      counter_data.values.empty()) {
    return summary;
  }
  const auto& ts = counter_data.timestamps;
  const auto& vals = counter_data.values;
  double weighted_sum = 0.0;
  double min_val = std::numeric_limits<double>::infinity();
  double max_val = -std::numeric_limits<double>::infinity();
  Microseconds peak_bundle = std::floor(start);
  Microseconds active_bundles = 0.0;
  int samples = 0;

  auto it = std::upper_bound(ts.begin(), ts.end(), start);
  size_t i = (it == ts.begin()) ? 0 : std::distance(ts.begin(), std::prev(it));
  for (; i < ts.size() && i < vals.size(); ++i) {
    const Microseconds seg_start = std::max(start, ts[i]);
    if (seg_start >= end) break;
    const Microseconds seg_end =
        (i + 1 < ts.size()) ? std::min(end, ts[i + 1]) : end;
    const Microseconds seg_dur = seg_end - seg_start;
    if (seg_dur > 0.0) {
      const double v = vals[i];
      weighted_sum += v * seg_dur;
      if (v < min_val) min_val = v;
      if (v > max_val) {
        max_val = v;
        peak_bundle = std::floor(seg_start);
      }
      if (v > 0.0) {
        active_bundles += seg_dur;
      }
      ++samples;
    }
  }
  summary.mean = weighted_sum / dur;
  summary.min = std::isfinite(min_val) ? min_val : 0.0;
  summary.max = std::isfinite(max_val) ? max_val : 0.0;
  summary.peak_bundle = peak_bundle;
  summary.active_bundles = active_bundles;
  summary.sample_count = samples;
  return summary;
}

void PopulateMeanCounterUtilization(const FlameChartTimelineData& timeline_data,
                                    Microseconds start, Microseconds end,
                                    EventData& event_data) {
  const Microseconds dur = end - start;
  if (dur <= 0.0) return;
  EventData mean_util;
  for (const auto& [g_idx, counter_data] :
       timeline_data.counter_data_by_group_index) {
    if (g_idx < 0 || g_idx >= static_cast<int>(timeline_data.groups.size()) ||
        counter_data.timestamps.empty() || counter_data.values.empty()) {
      continue;
    }
    const CounterRangeSummary s =
        ComputeCounterRangeSummary(counter_data, start, end);
    mean_util.try_emplace(timeline_data.groups[g_idx].name, s.mean);
  }
  if (!mean_util.empty()) {
    event_data.try_emplace("utilization", std::move(mean_util));
  }
}

void PopulateMinimapTheme(const ColorPalette& palette, EventData& payload) {
  const ImU32 on_surface_color =
      palette.GetColor(ColorPalette::Key::kOnSurface).value_or(kOnSurfaceColor);
  const ImU32 inverse_on_surface_color =
      palette.GetColor(ColorPalette::Key::kInverseOnSurface)
          .value_or(kInverseOnSurfaceColor);

  auto get_hex_color = [&](ColorPalette::Key key, ImU32 fallback) {
    return FormatCssHexColor(palette.GetColor(key).value_or(fallback));
  };
  EventData theme;
  theme.try_emplace("paletteName", palette.GetCurrentPresetName());
  theme.try_emplace("background",
                    get_hex_color(ColorPalette::Key::kBackground, 0xFFFFFFFF));
  theme.try_emplace("foreground",
                    get_hex_color(ColorPalette::Key::kForeground, 0xFF000000));
  theme.try_emplace("midtone", get_hex_color(ColorPalette::Key::kMidtone,
                                             kInverseOnSurfaceColor));
  theme.try_emplace("flameHeader",
                    get_hex_color(ColorPalette::Key::kFlameHeader, kBlue70));
  theme.try_emplace("collapsedHeader",
                    get_hex_color(ColorPalette::Key::kCollapsedHeader,
                                  kInverseOnSurfaceColor));
  theme.try_emplace("expandedHeader",
                    get_hex_color(ColorPalette::Key::kExpandedHeader,
                                  kSecondaryContainerColor));
  theme.try_emplace("subtitle", get_hex_color(ColorPalette::Key::kSubtitle,
                                              kOnSecondaryFixedVariantColor));
  theme.try_emplace(
      "rulerText", get_hex_color(ColorPalette::Key::kRulerText, kOutlineColor));
  theme.try_emplace("rulerLine", get_hex_color(ColorPalette::Key::kRulerLine,
                                               kOutlineVariantColor));
  theme.try_emplace("selection",
                    get_hex_color(ColorPalette::Key::kSelection, 0xFFFFC9A1));
  theme.try_emplace("onSurface", FormatCssHexColor(on_surface_color));
  theme.try_emplace("inverseOnSurface",
                    FormatCssHexColor(inverse_on_surface_color));
  std::vector<std::string> trace_colors;
  const absl::Span<const ImU32> raw_trace_colors = palette.GetTraceColors();
  trace_colors.reserve(raw_trace_colors.size());
  for (ImU32 tc : raw_trace_colors) {
    trace_colors.push_back(FormatCssHexColor(tc));
  }
  theme.try_emplace("traceColors", std::move(trace_colors));
  payload.try_emplace("theme", std::move(theme));
}

}  // namespace

Microseconds Timeline::GetScheduleEndBundle() const {
  Microseconds end_bundle =
      std::max(data_time_range_.end(), fetched_data_time_range_.end());
  if (end_bundle > 0.0) {
    return end_bundle;
  }
  const size_t n = timeline_data_.TimedEventCount();
  for (size_t i = 0; i < n; ++i) {
    end_bundle = std::max(end_bundle, timeline_data_.EntryStartUs(i) +
                                          timeline_data_.EntryTotalUs(i));
  }
  return end_bundle;
}

void Timeline::PopulateEventSelectedScheduleDetails(
    int event_index, EventData& event_data) const {
  if (event_index < 0 || static_cast<size_t>(event_index) >= GetEntryCount()) {
    return;
  }
  const int level = timeline_data_.GetEntryLevelSafe(event_index);
  if (level < 0) {
    return;
  }
  int group_index = -1;
  for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
    const int next_group_start_level =
        GetNextGroupStartLevel(timeline_data_, i);
    if (level >= timeline_data_.groups[i].start_level &&
        level < next_group_start_level) {
      group_index = static_cast<int>(i);
      break;
    }
  }
  if (group_index != -1) {
    event_data.try_emplace("trackName",
                           timeline_data_.groups[group_index].name);
    PopulateHoverScheduleDetails(group_index, event_index, event_data);
    PopulateSelectedScheduleDetails(group_index, event_index, event_data);
  }
}

void Timeline::PopulateCounterSelectedScheduleDetails(
    int group_index, size_t counter_index, Microseconds clicked_bundle,
    EventData& event_data) const {
  if (group_index < 0 ||
      static_cast<size_t>(group_index) >= timeline_data_.groups.size()) {
    return;
  }
  const auto it = timeline_data_.counter_data_by_group_index.find(group_index);
  if (it == timeline_data_.counter_data_by_group_index.end()) return;
  const CounterData& data = it->second;
  if (counter_index >= data.timestamps.size() ||
      counter_index >= data.values.size()) {
    return;
  }
  const std::string& name = timeline_data_.groups[group_index].name;
  const Microseconds total_bundles = GetScheduleEndBundle();
  const Microseconds step_start_bundle =
      std::floor(data.timestamps[counter_index]);
  const Microseconds step_end_bundle =
      (counter_index + 1 < data.timestamps.size())
          ? std::floor(data.timestamps[counter_index + 1])
          : std::max(step_start_bundle + 1.0, total_bundles);
  const Microseconds bundle =
      (clicked_bundle >= step_start_bundle && clicked_bundle < step_end_bundle)
          ? std::floor(clicked_bundle)
          : step_start_bundle;
  event_data.try_emplace("trackName", name);
  event_data.try_emplace("trackType", std::string("counter"));
  event_data.try_emplace("color",
                         FormatCssHexColor(GetGroupAccentColor(group_index)));
  event_data.try_emplace(kEventSelectedStart, bundle);
  event_data.try_emplace(kEventSelectedDuration, 1.0);
  event_data.try_emplace(kEventSelectedCounterValue, data.values[counter_index]);
  event_data.try_emplace("stepStartBundle", step_start_bundle);
  event_data.try_emplace("stepEndBundle",
                         std::max(step_start_bundle + 1.0, step_end_bundle));
  event_data.try_emplace("stepDurationBundles",
                         std::max(1.0, step_end_bundle - step_start_bundle));
  if (total_bundles > 0.0) {
    event_data.try_emplace("totalBundles", total_bundles);
  }
  const Microseconds summary_end =
      total_bundles > 0.0
          ? total_bundles
          : std::max(step_end_bundle, std::floor(data.timestamps.back()) + 1.0);
  const CounterRangeSummary stats =
      ComputeCounterRangeSummary(data, 0.0, summary_end);
  EventData counter_stats;
  counter_stats.try_emplace("mean", stats.mean);
  counter_stats.try_emplace("min", stats.min);
  counter_stats.try_emplace("max", stats.max);
  counter_stats.try_emplace("peakBundle", stats.peak_bundle);
  counter_stats.try_emplace("activeBundles", stats.active_bundles);
  counter_stats.try_emplace("sampleCount", stats.sample_count);
  event_data.try_emplace("counterStats", std::move(counter_stats));
  PopulateBundleScheduleDetails(bundle, event_data);
  PopulateBundleEvents(bundle, -1, event_data);
}

void Timeline::PopulateEventHoveredScheduleDetails(
    int event_index, EventData& event_data) const {
  const int level =
      (event_index >= 0 && static_cast<size_t>(event_index) < GetEntryCount())
          ? timeline_data_.GetEntryLevelSafe(event_index)
          : -1;
  if (level >= 0) {
    int group_index = -1;
    for (size_t i = 0; i < timeline_data_.groups.size(); ++i) {
      const int next_group_start_level =
          GetNextGroupStartLevel(timeline_data_, i);
      if (level >= timeline_data_.groups[i].start_level &&
          level < next_group_start_level) {
        group_index = static_cast<int>(i);
        break;
      }
    }
    if (group_index != -1) {
      event_data.try_emplace("trackName",
                             timeline_data_.groups[group_index].name);
      PopulateHoverScheduleDetails(group_index, event_index, event_data);
    }
  } else if (hovered_group_index_ >= 0 &&
             hovered_group_index_ <
                 static_cast<int>(timeline_data_.groups.size()) &&
             hovered_bundle_ >= 0) {
    const Group& group = timeline_data_.groups[hovered_group_index_];
    event_data.try_emplace("trackName", group.name);
    event_data.try_emplace("trackType", group.type == Group::Type::kCounter
                                            ? std::string("counter")
                                            : std::string("process"));
    event_data.try_emplace(kEventSelectedName, group.name);
    event_data.try_emplace(kEventSelectedStart,
                           static_cast<double>(hovered_bundle_));
    event_data.try_emplace(kEventSelectedDuration, 1.0);
    event_data.try_emplace("counterValue", hovered_counter_value_);
    event_data.try_emplace(
        "color", FormatCssHexColor(GetGroupAccentColor(hovered_group_index_)));
    const Microseconds total_bundles = GetScheduleEndBundle();
    if (total_bundles > 0.0) {
      event_data.try_emplace("totalBundles", total_bundles);
    }
    PopulateBundleScheduleDetails(static_cast<Microseconds>(hovered_bundle_),
                                  event_data);
  }
}

void Timeline::PopulateBundleScheduleDetails(Microseconds bundle,
                                             EventData& event_data) const {
  EventData bundle_counts;
  std::vector<std::string> regions;
  std::vector<EventData> region_ancestors;
  const int total_levels = timeline_data_.total_levels();

  for (size_t g_idx = 0; g_idx < timeline_data_.groups.size(); ++g_idx) {
    const Group& g = timeline_data_.groups[g_idx];
    if (g.type != Group::Type::kFlame ||
        (g.nesting_level == kProcessNestingLevel && g.has_children)) {
      continue;
    }
    const int start_lvl = std::max(0, g.start_level);
    const int end_lvl =
        std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
    if (g.name == "Regions") {
      for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
        const int idx = timeline_data_.FindEventIndexAt(
            lvl, bundle, FlameChartTimelineData::EndBound::kExclusive);
        if (idx >= 0) {
          const Microseconds s = timeline_data_.EntryStartUs(idx);
          const Microseconds d = timeline_data_.EntryTotalUs(idx);
          const std::string region_name(GetEventName(idx));
          regions.push_back(region_name);
          EventData ancestor;
          ancestor.try_emplace(kEventSelectedIndex, idx);
          ancestor.try_emplace(kEventSelectedName, region_name);
          ancestor.try_emplace(kEventSelectedStart, s);
          ancestor.try_emplace(kEventSelectedDuration, d);
          region_ancestors.push_back(std::move(ancestor));
        }
      }
      continue;
    }
    if (!IsUnitInstructionLane(g.name)) {
      continue;
    }

    int count = 0;
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      if (timeline_data_.FindEventIndexAt(
              lvl, bundle, FlameChartTimelineData::EndBound::kExclusive) >= 0) {
        ++count;
      }
    }
    if (count > 0) {
      bundle_counts.try_emplace(g.name, count);
    }
  }

  event_data.try_emplace("bundleCounts", std::move(bundle_counts));
  event_data.try_emplace("regions", std::move(regions));
  if (!region_ancestors.empty()) {
    event_data.try_emplace("regionAncestors", std::move(region_ancestors));
  }

  EventData utilization;
  for (const auto& [g_idx, counter_data] :
       timeline_data_.counter_data_by_group_index) {
    if (g_idx < 0 || g_idx >= static_cast<int>(timeline_data_.groups.size()) ||
        counter_data.timestamps.empty() || counter_data.values.empty()) {
      continue;
    }
    auto it = std::upper_bound(counter_data.timestamps.begin(),
                               counter_data.timestamps.end(), bundle);
    double val = 0.0;
    if (it != counter_data.timestamps.begin()) {
      const size_t idx =
          std::distance(counter_data.timestamps.begin(), std::prev(it));
      if (idx < counter_data.values.size()) {
        val = counter_data.values[idx];
      }
    }
    utilization.try_emplace(timeline_data_.groups[g_idx].name, val);
  }
  if (!utilization.empty()) {
    event_data.try_emplace("utilization", std::move(utilization));
  }
}

void Timeline::PopulateHoverScheduleDetails(int group_index, int event_index,
                                            EventData& event_data) const {
  const Microseconds total_bundles = GetScheduleEndBundle();
  if (total_bundles > 0.0) {
    event_data.try_emplace("totalBundles", total_bundles);
  }
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount()) {
    return;
  }

  const size_t event_idx = static_cast<size_t>(event_index);
  if (event_idx < GetEntryCount()) {
    event_data.try_emplace("color",
                           FormatCssHexColor(GetEventColor(event_index)));
  }
  if (timeline_data_.HasEntryArgs(event_idx)) {
    const auto raw_args = timeline_data_.GetEntryArgs(event_idx);
    EventData args_data;
    for (const auto& [key, val] : raw_args) {
      if (!val.empty() && !(key == kHloModule && val == kHloModuleDefault)) {
        args_data.try_emplace(key, val);
      }
    }
    if (!args_data.empty()) {
      event_data.try_emplace("args", std::move(args_data));
    }
  }

  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  const Microseconds dur = timeline_data_.EntryTotalUs(event_index);
  const Microseconds end = start + dur;
  const Group& hovered_group = timeline_data_.groups[group_index];

  if (!IsScopeOrRegionFlameGroup(hovered_group.name)) {
    PopulateBundleScheduleDetails(std::floor(start), event_data);
    return;
  }

  const int total_levels = timeline_data_.total_levels();
  const int raw_level = timeline_data_.GetEntryLevelSafe(event_index);
  const int event_level =
      raw_level >= 0 ? raw_level : hovered_group.start_level;
  const int depth = std::max(0, event_level - hovered_group.start_level);
  event_data.try_emplace("regionDepth", depth);

  std::vector<std::string> parent_regions;
  std::vector<EventData> region_ancestors;
  const int region_start_lvl = std::max(0, hovered_group.start_level);
  const int region_end_lvl = std::min(event_level, total_levels);
  for (int lvl = region_start_lvl; lvl < region_end_lvl; ++lvl) {
    const int idx = timeline_data_.FindEventIndexAt(
        lvl, start, FlameChartTimelineData::EndBound::kExclusive);
    if (idx >= 0) {
      const Microseconds s = timeline_data_.EntryStartUs(idx);
      const Microseconds d = timeline_data_.EntryTotalUs(idx);
      const std::string region_name(GetEventName(idx));
      parent_regions.push_back(region_name);
      EventData ancestor;
      ancestor.try_emplace(kEventSelectedIndex, idx);
      ancestor.try_emplace(kEventSelectedName, region_name);
      ancestor.try_emplace(kEventSelectedStart, s);
      ancestor.try_emplace(kEventSelectedDuration, d);
      region_ancestors.push_back(std::move(ancestor));
    }
  }
  event_data.try_emplace("regions", std::move(parent_regions));
  if (!region_ancestors.empty()) {
    event_data.try_emplace("regionAncestors", std::move(region_ancestors));
  }

  EventData mix_counts;
  for (size_t g_idx = 0; g_idx < timeline_data_.groups.size(); ++g_idx) {
    const Group& g = timeline_data_.groups[g_idx];
    if (g.type != Group::Type::kFlame ||
        (g.nesting_level == kProcessNestingLevel && g.has_children) ||
        !IsUnitInstructionLane(g.name)) {
      continue;
    }
    const int start_lvl = std::max(0, g.start_level);
    const int end_lvl =
        std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
    int count = 0;
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      count += CountLevelEventsInStartRange(timeline_data_, lvl, start, end);
    }
    if (count > 0) {
      mix_counts.try_emplace(g.name, count);
    }
  }
  event_data.try_emplace("bundleCounts", std::move(mix_counts));

  PopulateMeanCounterUtilization(timeline_data_, start, end, event_data);
}

void Timeline::PopulateBundleEvents(Microseconds bundle,
                                    int selected_event_index,
                                    EventData& event_data) const {
  std::vector<EventData> bundle_events;
  const int total_levels = timeline_data_.total_levels();

  for (size_t g_idx = 0; g_idx < timeline_data_.groups.size(); ++g_idx) {
    const Group& g = timeline_data_.groups[g_idx];
    if (g.type != Group::Type::kFlame ||
        (g.nesting_level == kProcessNestingLevel && g.has_children) ||
        !IsUnitInstructionLane(g.name)) {
      continue;
    }
    const int start_lvl = std::max(0, g.start_level);
    const int end_lvl =
        std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      const int idx = timeline_data_.FindEventIndexAt(
          lvl, bundle, FlameChartTimelineData::EndBound::kExclusive);
      if (idx >= 0) {
        const Microseconds s = timeline_data_.EntryStartUs(idx);
        const Microseconds d = timeline_data_.EntryTotalUs(idx);
        EventData item;
        item.try_emplace(kEventSelectedIndex, idx);
        item.try_emplace(kEventSelectedName, std::string(GetEventName(idx)));
        item.try_emplace("trackName", g.name);
        item.try_emplace(kEventSelectedStart, s);
        item.try_emplace(kEventSelectedDuration, d);
        item.try_emplace("selected", idx == selected_event_index);
        if (timeline_data_.HasEntryArgs(static_cast<size_t>(idx))) {
          const absl::flat_hash_map<std::string, std::string> raw_args =
              timeline_data_.GetEntryArgs(static_cast<size_t>(idx));
          for (const char* key : {"produces", "dest", "result"}) {
            if (const auto arg_it = raw_args.find(key);
                arg_it != raw_args.end() && !arg_it->second.empty()) {
              item.try_emplace("produces", arg_it->second);
              break;
            }
          }
          for (const char* key :
               {"ordinal", "program_order", "instruction_ordinal"}) {
            if (const auto arg_it = raw_args.find(key);
                arg_it != raw_args.end() && !arg_it->second.empty()) {
              item.try_emplace("ordinal", arg_it->second);
              break;
            }
          }
        }
        bundle_events.push_back(std::move(item));
      }
    }
  }
  event_data.try_emplace("bundleEvents", std::move(bundle_events));
}

void Timeline::PopulateSelectedScheduleDetails(int group_index, int event_index,
                                               EventData& event_data) const {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount() ||
      group_index < 0 ||
      static_cast<size_t>(group_index) >= timeline_data_.groups.size()) {
    return;
  }

  const int total_levels = timeline_data_.total_levels();
  const size_t num_entries = timeline_data_.TimedEventCount();
  const Microseconds start = timeline_data_.EntryStartUs(event_index);
  const Microseconds dur = timeline_data_.EntryTotalUs(event_index);
  const Microseconds end = start + dur;
  const Group& selected_group = timeline_data_.groups[group_index];

  const int event_level = timeline_data_.GetEntryLevelSafe(event_index);

  int prev_event_index = -1;
  int next_event_index = -1;
  if (event_level >= 0 && event_level < total_levels) {
    if (timeline_data_.HasContiguousLevelOrder()) {
      const auto [level_begin, level_end] =
          timeline_data_.LevelEventRange(event_level);
      const size_t timed_end = std::min(level_end, num_entries);
      const size_t ev = static_cast<size_t>(event_index);
      if (ev >= level_begin && ev < timed_end) {
        if (ev > level_begin) {
          prev_event_index = static_cast<int>(ev - 1);
        }
        if (ev + 1 < timed_end) {
          next_event_index = static_cast<int>(ev + 1);
        }
      }
    } else {
      const LevelEventsView level_indices =
          timeline_data_.LevelEvents(event_level);
      size_t pos = level_indices.PartitionPoint([&](int idx) {
        return idx >= 0 && static_cast<size_t>(idx) < num_entries &&
               timeline_data_.EntryStartUs(idx) < start;
      });
      while (pos < level_indices.size() && level_indices[pos] != event_index &&
             level_indices[pos] >= 0 &&
             static_cast<size_t>(level_indices[pos]) < num_entries &&
             timeline_data_.EntryStartUs(level_indices[pos]) <= start) {
        ++pos;
      }
      if (pos < level_indices.size() && level_indices[pos] == event_index) {
        if (pos > 0) {
          const int prev = level_indices[pos - 1];
          if (prev >= 0 && static_cast<size_t>(prev) < num_entries) {
            prev_event_index = prev;
          }
        }
        if (pos + 1 < level_indices.size()) {
          const int next = level_indices[pos + 1];
          if (next >= 0 && static_cast<size_t>(next) < num_entries) {
            next_event_index = next;
          }
        }
      }
    }
  }
  event_data.try_emplace("prevEventIndex", prev_event_index);
  event_data.try_emplace("nextEventIndex", next_event_index);

  if (!IsScopeOrRegionFlameGroup(selected_group.name)) {
    PopulateBundleEvents(std::floor(start), event_index, event_data);
    return;
  }

  // Populate direct child regions on (event_level + 1) inside [start, end).
  const int group_end_lvl = std::min(
      GetNextGroupStartLevel(timeline_data_, group_index), total_levels);
  const int child_lvl = event_level + 1;
  if (event_level >= 0 && child_lvl >= selected_group.start_level &&
      child_lvl < group_end_lvl) {
    std::vector<EventData> child_regions;
    constexpr int kMaxChildRegions = 24;
    ForEachLevelEventFrom(
        timeline_data_, child_lvl,
        [this, start](int idx) {
          return timeline_data_.EntryStartUs(idx) < start;
        },
        [&](int idx) {
          if (static_cast<int>(child_regions.size()) >= kMaxChildRegions) {
            return false;
          }
          const Microseconds child_start = timeline_data_.EntryStartUs(idx);
          if (child_start >= end) return false;
          const Microseconds child_dur = timeline_data_.EntryTotalUs(idx);
          EventData child_item;
          child_item.try_emplace(kEventSelectedIndex, idx);
          child_item.try_emplace(kEventSelectedName,
                                 std::string(GetEventName(idx)));
          child_item.try_emplace(kEventSelectedStart, child_start);
          child_item.try_emplace(kEventSelectedDuration, child_dur);
          child_regions.push_back(std::move(child_item));
          return true;
        });
    if (!child_regions.empty()) {
      event_data.try_emplace("childRegions", std::move(child_regions));
    }
  }

  // Aggregate top instructions scheduled inside [start, end).
  absl::flat_hash_map<std::pair<absl::string_view, absl::string_view>,
                      InstructionSummary>
      instruction_map;
  int total_instructions = 0;

  for (size_t g_idx = 0; g_idx < timeline_data_.groups.size(); ++g_idx) {
    const Group& g = timeline_data_.groups[g_idx];
    if (g.type != Group::Type::kFlame ||
        (g.nesting_level == kProcessNestingLevel && g.has_children) ||
        !IsUnitInstructionLane(g.name)) {
      continue;
    }
    const int start_lvl = std::max(0, g.start_level);
    const int end_lvl =
        std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      ForEachLevelEventFrom(
          timeline_data_, lvl,
          [this, start](int idx) {
            return timeline_data_.EntryStartUs(idx) < start;
          },
          [&](int idx) {
            if (timeline_data_.EntryStartUs(idx) >= end) return false;
            const absl::string_view instr_name = GetEventName(&g, idx);
            InstructionSummary& summary =
                instruction_map[{absl::string_view(g.name), instr_name}];
            if (summary.count == 0) {
              summary.track_name = g.name;
              summary.name = std::string(instr_name);
              summary.first_event_index = idx;
            }
            ++summary.count;
            summary.total_bundles += timeline_data_.EntryTotalUs(idx);
            ++total_instructions;
            return true;
          });
    }
  }

  event_data.try_emplace("topInstructions",
                         BuildTopInstructionEventData(instruction_map));
  event_data.try_emplace("totalInstructions", total_instructions);
}

void Timeline::PopulateMultiSelectionScheduleDetails(
    Microseconds selection_start_us, Microseconds selection_extent_us,
    EventData& event_data) const {
  const size_t timed_events = timeline_data_.TimedEventCount();
  const size_t num_entries =
      (timeline_data_.HasPackedColumns() ||
       (timeline_data_.entry_levels.empty() &&
        timeline_data_.HasContiguousLevelOrder()))
          ? timed_events
          : std::min(timed_events, timeline_data_.entry_levels.size());

  Microseconds min_start = std::numeric_limits<Microseconds>::max();
  Microseconds max_end = 0.0;
  selected_event_indices_.ForEachSetBit([&](int idx) {
    if (static_cast<size_t>(idx) >= num_entries) return;
    const Microseconds s = timeline_data_.EntryStartUs(idx);
    const Microseconds e = s + timeline_data_.EntryTotalUs(idx);
    min_start = std::min(min_start, s);
    max_end = std::max(max_end, e);
  });
  for (const auto& [g_idx, pt_idx] : selected_counter_points_) {
    const auto it = timeline_data_.counter_data_by_group_index.find(g_idx);
    if (it == timeline_data_.counter_data_by_group_index.end()) continue;
    if (pt_idx < it->second.timestamps.size()) {
      const Microseconds ts = std::floor(it->second.timestamps[pt_idx]);
      min_start = std::min(min_start, ts);
      max_end = std::max(max_end, ts + 1.0);
    }
  }

  const Microseconds range_start =
      selection_extent_us > 0.0
          ? std::max(0.0, std::floor(selection_start_us))
          : (min_start < std::numeric_limits<Microseconds>::max()
                 ? std::max(0.0, std::floor(min_start))
                 : 0.0);
  const Microseconds range_end =
      selection_extent_us > 0.0
          ? std::ceil(selection_start_us + selection_extent_us)
          : std::max(range_start, std::ceil(max_end));
  const Microseconds range_dur = std::max(0.0, range_end - range_start);

  event_data.try_emplace("selectionStart", range_start);
  event_data.try_emplace("selectionExtent", range_dur);
  event_data.try_emplace("totalSelectedEvents",
                         static_cast<int>(selected_event_indices_.size()));
  const Microseconds total_bundles = GetScheduleEndBundle();
  if (total_bundles > 0.0) {
    event_data.try_emplace("totalBundles", total_bundles);
  }

  absl::flat_hash_map<absl::string_view, int> unit_counts;
  absl::flat_hash_map<std::pair<absl::string_view, absl::string_view>,
                      InstructionSummary>
      instruction_map;
  std::vector<int> sorted_indices;
  sorted_indices.reserve(selected_event_indices_.size());
  int total_instructions = 0;

  selected_event_indices_.ForEachSetBit([&](int idx) {
    if (static_cast<size_t>(idx) >= num_entries) return;
    sorted_indices.push_back(idx);
    const Group* const grp =
        timeline_data_.FindGroupForLevel(timeline_data_.GetEntryLevelSafe(idx));
    if (grp == nullptr || grp->name.empty() ||
        !IsUnitInstructionLane(grp->name)) {
      return;
    }
    const absl::string_view track_name = grp->name;
    ++unit_counts[track_name];
    ++total_instructions;
    const absl::string_view instr_name = GetEventName(grp, idx);
    InstructionSummary& summary = instruction_map[{track_name, instr_name}];
    if (summary.count == 0) {
      summary.track_name = std::string(track_name);
      summary.name = std::string(instr_name);
      summary.first_event_index = idx;
    }
    ++summary.count;
    summary.total_bundles +=
        ClampNonNegativeDuration(timeline_data_.EntryTotalUs(idx));
  });

  // When a range is selected across Utilization/Memory counter tracks without
  // directly box-selecting instruction flame tracks, aggregate the schedule
  // instructions executing inside [range_start, range_end).
  if (total_instructions == 0 && range_dur > 0.0) {
    const int total_levels = timeline_data_.total_levels();
    for (size_t g_idx = 0; g_idx < timeline_data_.groups.size(); ++g_idx) {
      const Group& g = timeline_data_.groups[g_idx];
      if (g.type != Group::Type::kFlame ||
          (g.nesting_level == kProcessNestingLevel && g.has_children) ||
          !IsUnitInstructionLane(g.name)) {
        continue;
      }
      const int start_lvl = std::max(0, g.start_level);
      const int end_lvl =
          std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
      for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
        const LevelEventsView events = timeline_data_.LevelEvents(lvl);
        const size_t first_offset = FindFirstVisibleEventIndex(
            lvl, events, range_start, /*include_equal=*/false);
        for (size_t i = first_offset; i < events.size(); ++i) {
          const int idx = events[i];
          if (idx < 0 || static_cast<size_t>(idx) >= num_entries) continue;
          const Microseconds s = timeline_data_.EntryStartUs(idx);
          if (s >= range_end) break;
          const Microseconds dur =
              ClampNonNegativeDuration(timeline_data_.EntryTotalUs(idx));
          if (s + dur <= range_start) {
            continue;
          }
          if (sorted_indices.size() < 100) {
            sorted_indices.push_back(idx);
          }
          ++unit_counts[absl::string_view(g.name)];
          ++total_instructions;
          const absl::string_view instr_name = GetEventName(&g, idx);
          InstructionSummary& summary =
              instruction_map[{absl::string_view(g.name), instr_name}];
          if (summary.count == 0) {
            summary.track_name = g.name;
            summary.name = std::string(instr_name);
            summary.first_event_index = idx;
          }
          ++summary.count;
          summary.total_bundles += dur;
        }
      }
    }
  }

  EventData bundle_counts;
  for (const auto& [unit, count] : unit_counts) {
    bundle_counts.try_emplace(std::string(unit), count);
  }
  event_data.try_emplace("bundleCounts", std::move(bundle_counts));
  event_data.try_emplace("totalInstructions", total_instructions);
  event_data.try_emplace("topInstructions",
                         BuildTopInstructionEventData(instruction_map));

  std::sort(sorted_indices.begin(), sorted_indices.end(), [this](int a, int b) {
    const Microseconds sa = timeline_data_.EntryStartUs(a);
    const Microseconds sb = timeline_data_.EntryStartUs(b);
    if (sa != sb) return sa < sb;
    return a < b;
  });
  constexpr size_t kMaxSelectedEvents = 100;
  std::vector<EventData> selected_events;
  const size_t ev_limit = std::min(sorted_indices.size(), kMaxSelectedEvents);
  selected_events.reserve(ev_limit);
  for (size_t i = 0; i < ev_limit; ++i) {
    const int idx = sorted_indices[i];
    const Group* const grp =
        timeline_data_.FindGroupForLevel(timeline_data_.GetEntryLevelSafe(idx));
    EventData item;
    item.try_emplace(kEventSelectedIndex, idx);
    item.try_emplace(kEventSelectedName, std::string(GetEventName(grp, idx)));
    item.try_emplace("trackName", grp != nullptr ? grp->name : std::string());
    item.try_emplace(kEventSelectedStart, timeline_data_.EntryStartUs(idx));
    item.try_emplace(kEventSelectedDuration, timeline_data_.EntryTotalUs(idx));
    selected_events.push_back(std::move(item));
  }
  event_data.try_emplace("selectedEvents", std::move(selected_events));

  PopulateMeanCounterUtilization(timeline_data_, range_start, range_end,
                                 event_data);

  // Populate detailed per-counter-track range metrics (mean, min, max, peak
  // bundle, active bundles, kernel mean, and whether directly box-selected).
  if (range_dur > 0.0 && !timeline_data_.counter_data_by_group_index.empty()) {
    absl::flat_hash_set<int> selected_counter_groups;
    for (const auto& [g_idx, _] : selected_counter_points_) {
      selected_counter_groups.insert(g_idx);
    }
    const Microseconds kernel_end =
        total_bundles > 0.0 ? total_bundles : range_end;
    std::vector<EventData> counter_metrics;
    counter_metrics.reserve(timeline_data_.counter_data_by_group_index.size());
    for (const auto& [g_idx, counter_data] :
         timeline_data_.counter_data_by_group_index) {
      if (g_idx < 0 ||
          g_idx >= static_cast<int>(timeline_data_.groups.size()) ||
          counter_data.timestamps.empty() || counter_data.values.empty()) {
        continue;
      }
      const CounterRangeSummary range_summary =
          ComputeCounterRangeSummary(counter_data, range_start, range_end);
      const CounterRangeSummary kernel_summary =
          ComputeCounterRangeSummary(counter_data, 0.0, kernel_end);
      EventData cm;
      cm.try_emplace("trackName", timeline_data_.groups[g_idx].name);
      cm.try_emplace("mean", range_summary.mean);
      cm.try_emplace("min", range_summary.min);
      cm.try_emplace("max", range_summary.max);
      cm.try_emplace("peakBundle", range_summary.peak_bundle);
      cm.try_emplace("activeBundles", range_summary.active_bundles);
      cm.try_emplace("sampleCount", range_summary.sample_count);
      cm.try_emplace("kernelMean", kernel_summary.mean);
      cm.try_emplace("kernelMax", kernel_summary.max);
      cm.try_emplace("selected", selected_counter_groups.contains(g_idx));
      counter_metrics.push_back(std::move(cm));
    }
    if (!counter_metrics.empty()) {
      event_data.try_emplace("counterMetrics", std::move(counter_metrics));
    }
  }
}

void Timeline::SyncMinimapState() {
  if (minimap_sync_defer_depth_ > 0 ||
      (event_tooltip_enabled_ && !minimap_enabled_) || !event_callback_) {
    return;
  }
  if (event_tooltip_enabled_ && data_time_range_.duration() <= 0.0 &&
      fetched_data_time_range_.duration() <= 0.0) {
    return;
  }
  const Microseconds data_start = data_time_range_.duration() > 0.0
                                      ? data_time_range_.start()
                                      : fetched_data_time_range_.start();
  const Microseconds data_end = GetScheduleEndBundle();
  if (data_end <= data_start) {
    return;
  }
  const Microseconds visible_start = visible_range().start();
  const Microseconds visible_end = visible_range().end();

  const bool data_bounds_changed =
      std::abs(data_start - last_minimap_data_start_) > 1e-6 ||
      std::abs(data_end - last_minimap_data_end_) > 1e-6;
  const bool palette_changed =
      palette_.GetVersion() != last_minimap_palette_version_ ||
      palette_.GetTraceVersion() != last_minimap_trace_version_;
  const bool fetched_covers_full_range =
      !saved_full_overview_.has_value() &&
      (is_full_overview_data_ || fetched_data_time_range_.duration() <= 0.0 ||
       fetched_data_time_range_.duration() >= (data_end - data_start) * 0.8);
  // Defer redundant mid-stream minimap schedule rebuilds once an initial
  // summary is visible; `set_is_incremental_loading(false)` flushes
  // `minimap_schedule_dirty_` once loading finishes.
  const bool defer_mid_stream_schedule =
      event_tooltip_enabled_ && minimap_streaming_active_ &&
      has_minimap_schedule_;
  const bool include_schedule =
      !has_minimap_schedule_ || data_bounds_changed ||
      (!defer_mid_stream_schedule &&
       (palette_changed || minimap_schedule_dirty_) &&
       fetched_covers_full_range);
  const bool include_theme_only = palette_changed && !include_schedule;
  if (include_theme_only) {
    // Emit updated minimap chrome/theme tokens immediately while zoomed, and
    // defer lane/bin recoloring until the full-range schedule is rebuilt.
    minimap_schedule_dirty_ = true;
  }
  const bool viewport_changed =
      std::abs(visible_start - last_minimap_visible_start_) > 1e-3 ||
      std::abs(visible_end - last_minimap_visible_end_) > 1e-3 ||
      std::abs(label_width_ - last_minimap_label_width_) > 0.5f;

  if (!include_schedule && !include_theme_only && !viewport_changed) {
    return;
  }

  last_minimap_data_start_ = data_start;
  last_minimap_data_end_ = data_end;
  last_minimap_visible_start_ = visible_start;
  last_minimap_visible_end_ = visible_end;
  last_minimap_label_width_ = label_width_;

  EventData payload;
  payload.try_emplace("dataStartUs", data_start);
  payload.try_emplace("dataEndUs", data_end);
  payload.try_emplace("visibleStartUs", visible_start);
  payload.try_emplace("visibleEndUs", visible_end);
  payload.try_emplace("labelWidthPx", static_cast<double>(label_width_));
  payload.try_emplace(
      "timeAxisUnit",
      (time_axis_unit_ == TimeAxisUnit::kUnitless || !event_tooltip_enabled_)
          ? std::string("unitless")
          : std::string("time"));

  if (include_schedule || include_theme_only) {
    last_minimap_palette_version_ = palette_.GetVersion();
    last_minimap_trace_version_ = palette_.GetTraceVersion();
    PopulateMinimapTheme(palette_, payload);
  }
  if (include_schedule) {
    minimap_schedule_dirty_ = false;
    has_minimap_schedule_ = true;
    PopulateMinimapScheduleSummary(data_start, data_end, payload);
  }

  event_callback_(kMinimapUpdated, payload);
}

void Timeline::PopulateMinimapScheduleSummary(Microseconds data_start,
                                              Microseconds data_end,
                                              EventData& payload) const {
  // Hover detail bins sent to the minimap.
  constexpr int kNumMinimapBins = 160;
  // Activity lanes are rasterized at a finer resolution than the hover bins;
  // every bin spans exactly `kLaneCellsPerBin` lane cells.
  constexpr int kLaneCellsPerBin = 2;
  constexpr int kNumMinimapLaneCells = kNumMinimapBins * kLaneCellsPerBin;
  constexpr size_t kMaxMinimapUnits = 32;
  // Consecutive unit tracks are merged into one lane once there are more of
  // them than lanes, like downsampling the canvas vertically.
  constexpr size_t kMaxMinimapLanes = 12;
  constexpr int kMaxLevelsPerUnitGroup = 8;
  // Scope tracks (Regions, Pallas Primitives, ...) mirror their top flame
  // levels, one minimap row per canvas level.
  constexpr int kMaxMinimapScopeRows = 3;
  // Scope events shorter than `total_span / kMinimapScopeResolution` are
  // merged with close neighbors into blended tiles, like the canvas does for
  // sub-pixel events at overview zoom.
  constexpr double kMinimapScopeResolution = 640.0;
  // Merged scope tiles never grow wider than this many resolution units, so
  // long runs of tiny events keep their local colors.
  constexpr double kMaxMinimapScopeTileUnits = 8.0;
  constexpr size_t kMaxMinimapMarkersPerRow = 128;
  const Microseconds total_span = data_end - data_start;
  if (total_span <= 0.0) {
    return;
  }
  const ImU32 on_surface_color =
      palette_.GetColor(ColorPalette::Key::kOnSurface)
          .value_or(kOnSurfaceColor);
  const ImU32 inverse_on_surface_color =
      palette_.GetColor(ColorPalette::Key::kInverseOnSurface)
          .value_or(kInverseOnSurfaceColor);

  const Microseconds bin_width = total_span / kNumMinimapBins;
  const int total_levels = timeline_data_.total_levels();

  std::vector<std::string> unit_names;
  std::vector<int> unit_group_indices;
  std::vector<int> all_flame_group_indices;
  int regions_group_index = -1;
  int pallas_group_index = -1;
  int named_scope_group_index = -1;
  int steps_group_index = -1;
  int xla_modules_group_index = -1;
  int framework_scope_group_index = -1;
  // Tracks without any events would only add empty minimap lanes.
  auto group_has_events = [&](int g_idx) {
    const int start_lvl = std::max(0, timeline_data_.groups[g_idx].start_level);
    const int end_lvl =
        std::min(GetNextGroupStartLevel(timeline_data_, g_idx), total_levels);
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      if (timeline_data_.LevelEventCount(lvl) > 0) return true;
    }
    return false;
  };
  // The tracks are visited in canvas order, so that the minimap lanes follow
  // the order of the tracks on the canvas, including a user-defined one. If
  // several tracks have one of the names below, the topmost one is used.
  const std::vector<int> canvas_group_order = GetCanvasGroupOrder();
  // The position of each group in `canvas_group_order`.
  std::vector<int> canvas_rank(timeline_data_.groups.size(), 0);
  for (size_t rank = 0; rank < canvas_group_order.size(); ++rank) {
    canvas_rank[canvas_group_order[rank]] = static_cast<int>(rank);
  }
  for (const int g_idx : canvas_group_order) {
    const Group& g = timeline_data_.groups[g_idx];
    if (g.type != Group::Type::kFlame ||
        (g.nesting_level == kProcessNestingLevel && g.has_children)) {
      continue;
    }
    all_flame_group_indices.push_back(g_idx);
    if (g.name == "Regions") {
      if (regions_group_index < 0) {
        regions_group_index = g_idx;
      }
      continue;
    }
    if (g.name == "Pallas Primitives") {
      if (pallas_group_index < 0) {
        pallas_group_index = g_idx;
      }
      continue;
    }
    if (g.name == "Named Scope") {
      if (named_scope_group_index < 0) {
        named_scope_group_index = g_idx;
      }
      continue;
    }
    if (g.name == "Steps" || g.name == "StepMarker") {
      if (steps_group_index < 0) {
        steps_group_index = g_idx;
      }
      continue;
    }
    if (g.name == "XLA Modules" || g.name == "HLO Modules") {
      if (xla_modules_group_index < 0) {
        xla_modules_group_index = g_idx;
      }
      continue;
    }
    if (g.name == "Framework Name Scope" || g.name == "Name Scope") {
      if (framework_scope_group_index < 0) {
        framework_scope_group_index = g_idx;
      }
      continue;
    }
    // Lanes that re-plot instructions from a unit lane are not units.
    if (IsDerivedInstructionLane(g.name)) {
      continue;
    }
    if (unit_names.size() < kMaxMinimapUnits && group_has_events(g_idx)) {
      unit_names.push_back(g.name);
      unit_group_indices.push_back(g_idx);
    }
  }
  if (unit_names.empty()) {
    for (int g_idx : all_flame_group_indices) {
      if (unit_names.size() >= kMaxMinimapUnits) break;
      if (!group_has_events(g_idx)) continue;
      unit_names.push_back(timeline_data_.groups[g_idx].name);
      unit_group_indices.push_back(g_idx);
    }
  }

  // Rasterize every unit track into lane cells. Each cell keeps the
  // overlap-weighted blend of its event colors (the canvas's overview tile
  // color) and which sub-slots are occupied (how much of the cell the canvas
  // paints).
  const size_t num_units = unit_names.size();
  const Microseconds lane_cell_width = total_span / kNumMinimapLaneCells;
  const Microseconds coverage_slot_width =
      lane_cell_width / kLaneCellCoverageSlots;
  std::vector<MinimapLaneCell> unit_cells(num_units * kNumMinimapLaneCells);

  constexpr size_t kMaxMinimapSampledEventsPerLevel = 4096;
  for (size_t u = 0; u < num_units; ++u) {
    const int g_idx = unit_group_indices[u];
    const Group& g = timeline_data_.groups[g_idx];
    const int start_lvl = std::max(0, g.start_level);
    const int end_lvl =
        std::min({GetNextGroupStartLevel(timeline_data_, g_idx), total_levels,
                  start_lvl + kMaxLevelsPerUnitGroup});
    MinimapLaneCell* cells = &unit_cells[u * kNumMinimapLaneCells];
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      std::array<double, kNumMinimapLaneCells> level_weight{};
      ForEachSampledLevelEvent(
          timeline_data_, lvl, data_start, data_end,
          kMaxMinimapSampledEventsPerLevel,
          [&](int idx, size_t stride) {
            const Microseconds s =
                std::max(data_start, timeline_data_.EntryStartUs(idx));
            const Microseconds e =
                std::min(data_end, timeline_data_.EntryStartUs(idx) +
                                       timeline_data_.EntryTotalUs(idx));
            if (e <= s) return;
            const ImU32 color = GetEventColor(&g, idx);
            const int c0 = std::clamp(
                static_cast<int>((s - data_start) / lane_cell_width), 0,
                kNumMinimapLaneCells - 1);
            const int c1 = std::clamp(
                static_cast<int>((e - data_start - 1e-9) / lane_cell_width), 0,
                kNumMinimapLaneCells - 1);
            for (int c = c0; c <= c1; ++c) {
              const Microseconds cell_s = data_start + c * lane_cell_width;
              const Microseconds lo = std::max(s, cell_s);
              const Microseconds hi = std::min(e, cell_s + lane_cell_width);
              if (hi <= lo) continue;
              MinimapLaneCell& cell = cells[c];
              const double remaining = lane_cell_width - level_weight[c];
              if (remaining > 0.0) {
                const double w = std::min(
                    remaining, (hi - lo) * static_cast<double>(stride));
                level_weight[c] += w;
                cell.color.Add(color, w);
              }
              const int k0 = std::clamp(
                  static_cast<int>((lo - cell_s) / coverage_slot_width), 0,
                  kLaneCellCoverageSlots - 1);
              const int k1 = std::clamp(
                  static_cast<int>((hi - cell_s - 1e-9) / coverage_slot_width),
                  0, kLaneCellCoverageSlots - 1);
              for (int k = k0; k <= k1; ++k) {
                cell.coverage_slots |= static_cast<uint8_t>(1u << k);
              }
            }
          });
    }
  }

  struct ScopeTile {
    // Longest (dominant) event of the tile; identifies it on hover and click.
    int event_index;
    Microseconds dominant_duration;
    Microseconds start_us;
    Microseconds end_us;
    int depth;
    int count;
    ColorAccumulator color;
  };
  const Microseconds scope_resolution = total_span / kMinimapScopeResolution;
  const Microseconds max_scope_tile_span =
      scope_resolution * kMaxMinimapScopeTileUnits;
  // Mirrors the top `max_rows` flame levels of a scope track, one row per
  // canvas level, so nested scopes keep the exact shapes drawn by the canvas.
  // Also records the scope name active in each hover bin (all levels).
  auto extract_scope_group = [&](int group_index, int max_rows,
                                 bool prefer_innermost,
                                 std::vector<absl::string_view>& bin_names,
                                 std::vector<EventData>& out_markers) {
    if (group_index < 0) return;
    const Group& grp = timeline_data_.groups[group_index];
    const int start_lvl = std::max(0, grp.start_level);
    const int end_lvl = std::min(
        GetNextGroupStartLevel(timeline_data_, group_index), total_levels);
    std::vector<ScopeTile> tiles;
    for (int lvl = start_lvl; lvl < end_lvl; ++lvl) {
      const int depth = lvl - start_lvl;
      const size_t row_begin = tiles.size();
      bool has_open_tile = false;
      ForEachSampledLevelEvent(
          timeline_data_, lvl, data_start, data_end,
          kMaxMinimapSampledEventsPerLevel,
          [&](int idx, size_t stride) {
            const Microseconds s = timeline_data_.EntryStartUs(idx);
            const Microseconds d = timeline_data_.EntryTotalUs(idx);
            const Microseconds e = s + d;
            if (e <= data_start || s >= data_end || d <= 0.0) return;
            const absl::string_view evt_name = GetEventName(&grp, idx);
            const int b0 = std::clamp(
                static_cast<int>((std::max(data_start, s) - data_start) /
                                 bin_width),
                0, kNumMinimapBins - 1);
            const int b1 = std::clamp(
                static_cast<int>((std::min(data_end, e) - data_start - 1e-9) /
                                 bin_width),
                0, kNumMinimapBins - 1);
            for (int b = b0; b <= b1; ++b) {
              if (prefer_innermost || bin_names[b].empty()) {
                bin_names[b] = evt_name;
              }
            }
            if (depth >= max_rows) return;
            const ImU32 event_color = GetEventColor(&grp, idx);
            const bool is_narrow = d < scope_resolution;
            const int sample_count = is_narrow ? static_cast<int>(stride) : 1;
            const double sample_weight =
                is_narrow ? d * static_cast<double>(stride) : d;
            if (is_narrow && has_open_tile) {
              ScopeTile& open = tiles.back();
              if (s - open.end_us <= scope_resolution &&
                  e - open.start_us <= max_scope_tile_span) {
                open.end_us = std::max(open.end_us, e);
                open.count += sample_count;
                open.color.Add(event_color, sample_weight);
                if (d > open.dominant_duration) {
                  open.dominant_duration = d;
                  open.event_index = idx;
                }
                return;
              }
            }
            ScopeTile tile{.event_index = idx,
                           .dominant_duration = d,
                           .start_us = s,
                           .end_us = e,
                           .depth = depth,
                           .count = sample_count};
            tile.color.Add(event_color, sample_weight);
            tiles.push_back(tile);
            has_open_tile = is_narrow;
          });
      // Bound the DOM cost of pathological rows by keeping the widest shapes.
      if (tiles.size() - row_begin > kMaxMinimapMarkersPerRow) {
        const auto row_start = tiles.begin() + row_begin;
        std::nth_element(row_start, row_start + kMaxMinimapMarkersPerRow,
                         tiles.end(),
                         [](const ScopeTile& a, const ScopeTile& b) {
                           return a.end_us - a.start_us > b.end_us - b.start_us;
                         });
        tiles.resize(row_begin + kMaxMinimapMarkersPerRow);
        std::sort(tiles.begin() + row_begin, tiles.end(),
                  [](const ScopeTile& a, const ScopeTile& b) {
                    return a.start_us < b.start_us;
                  });
      }
    }
    out_markers.reserve(tiles.size());
    for (const ScopeTile& t : tiles) {
      EventData reg;
      reg.try_emplace(kEventSelectedIndex, t.event_index);
      reg.try_emplace(kEventSelectedName,
                      std::string(GetEventName(&grp, t.event_index)));
      reg.try_emplace(kEventSelectedStart, t.start_us);
      reg.try_emplace(kEventSelectedDuration, t.end_us - t.start_us);
      reg.try_emplace("depth", t.depth);
      // Single events keep their exact canvas color; merged tiles use the
      // blended color the canvas paints for them.
      const ImU32 color =
          t.count > 1 ? t.color.Blend() : GetEventColor(&grp, t.event_index);
      const ImU32 text_color = GetTextColorForContrast(
          color, on_surface_color, inverse_on_surface_color);
      reg.try_emplace("color", FormatCssHexColor(color));
      reg.try_emplace("textColor", FormatCssHexColor(text_color));
      if (t.count > 1) {
        reg.try_emplace("count", t.count);
      }
      if (timeline_data_.HasEntryArgs(static_cast<size_t>(t.event_index))) {
        const auto raw_args =
            timeline_data_.GetEntryArgs(static_cast<size_t>(t.event_index));
        if (auto it = raw_args.find("source");
            it != raw_args.end() && !it->second.empty()) {
          reg.try_emplace("source", it->second);
        }
      }
      out_markers.push_back(std::move(reg));
    }
  };

  const int primary_region_group =
      regions_group_index >= 0 ? regions_group_index : steps_group_index;
  const int primary_pallas_group =
      pallas_group_index >= 0 ? pallas_group_index : xla_modules_group_index;
  const int primary_named_scope_group = named_scope_group_index >= 0
                                            ? named_scope_group_index
                                            : framework_scope_group_index;

  std::vector<absl::string_view> bin_region_names(kNumMinimapBins);
  std::vector<EventData> regions;
  extract_scope_group(primary_region_group, kMaxMinimapScopeRows,
                      /*prefer_innermost=*/true, bin_region_names, regions);
  int regions_source_group = primary_region_group;

  std::vector<absl::string_view> bin_pallas_names(kNumMinimapBins);
  std::vector<EventData> pallas_primitives;
  extract_scope_group(primary_pallas_group, kMaxMinimapScopeRows,
                      /*prefer_innermost=*/false, bin_pallas_names,
                      pallas_primitives);
  int pallas_source_group = primary_pallas_group;

  std::vector<absl::string_view> bin_named_scope_names(kNumMinimapBins);
  std::vector<EventData> named_scopes;
  extract_scope_group(primary_named_scope_group, kMaxMinimapScopeRows,
                      /*prefer_innermost=*/true, bin_named_scope_names,
                      named_scopes);
  if (pallas_primitives.empty() && !named_scopes.empty()) {
    pallas_primitives = std::move(named_scopes);
    pallas_source_group = primary_named_scope_group;
  }
  if (regions.empty() && !pallas_primitives.empty() &&
      primary_region_group < 0 && pallas_group_index < 0) {
    regions = std::move(pallas_primitives);
    pallas_primitives.clear();
    regions_source_group = pallas_source_group;
    pallas_source_group = -1;
  }
  if (regions.empty() && pallas_primitives.empty() &&
      !unit_group_indices.empty()) {
    extract_scope_group(unit_group_indices.front(), /*max_rows=*/1,
                        /*prefer_innermost=*/false, bin_region_names, regions);
    regions_source_group = unit_group_indices.front();
  }

  // Total unit activity per hover bin, which normalizes the density strip.
  std::vector<double> bin_total_overlap(kNumMinimapBins, 0.0);
  for (size_t u = 0; u < num_units; ++u) {
    for (int c = 0; c < kNumMinimapLaneCells; ++c) {
      bin_total_overlap[c / kLaneCellsPerBin] +=
          unit_cells[u * kNumMinimapLaneCells + c].color.weight;
    }
  }
  // Activity of unit `u` in hover bin `b`, merged from its lane cells.
  auto unit_bin_color = [&](size_t u, int b) {
    ColorAccumulator color;
    for (int j = 0; j < kLaneCellsPerBin; ++j) {
      color.Add(unit_cells[u * kNumMinimapLaneCells + b * kLaneCellsPerBin + j]
                    .color);
    }
    return color;
  };

  double max_bin_total = bin_width;
  for (double val : bin_total_overlap) {
    max_bin_total = std::max(max_bin_total, val);
  }

  std::vector<EventData> bins;
  bins.reserve(kNumMinimapBins);
  for (int b = 0; b < kNumMinimapBins; ++b) {
    int best_u = -1;
    int second_u = -1;
    ColorAccumulator best_color;
    ColorAccumulator second_color;
    for (size_t u = 0; u < num_units; ++u) {
      const ColorAccumulator color = unit_bin_color(u, b);
      if (color.weight > best_color.weight) {
        second_color = best_color;
        second_u = best_u;
        best_color = color;
        best_u = static_cast<int>(u);
      } else if (color.weight > second_color.weight) {
        second_color = color;
        second_u = static_cast<int>(u);
      }
    }
    EventData bin_data;
    bin_data.try_emplace("unit",
                         best_u >= 0 ? unit_names[best_u] : std::string());
    // Unit colors match the blended lane color the minimap draws for the unit.
    if (best_u >= 0) {
      bin_data.try_emplace("unitColor", FormatCssHexColor(best_color.Blend()));
    }
    if (second_u >= 0 && best_color.weight > 0.0 &&
        second_color.weight >= best_color.weight * 0.25) {
      bin_data.try_emplace("secondaryUnit", unit_names[second_u]);
      bin_data.try_emplace("secondaryUnitColor",
                           FormatCssHexColor(second_color.Blend()));
    }
    const double density =
        (max_bin_total > 0.0 && bin_total_overlap[b] > 0.0)
            ? std::min(1.0, bin_total_overlap[b] / max_bin_total)
            : 0.0;
    bin_data.try_emplace("density", density);
    if (!bin_region_names[b].empty()) {
      bin_data.try_emplace("region", std::string(bin_region_names[b]));
    } else if (!bin_named_scope_names[b].empty()) {
      bin_data.try_emplace("region", std::string(bin_named_scope_names[b]));
    }
    if (!bin_pallas_names[b].empty()) {
      bin_data.try_emplace("pallasPrimitive", std::string(bin_pallas_names[b]));
    }
    if (!bin_named_scope_names[b].empty()) {
      bin_data.try_emplace("namedScope", std::string(bin_named_scope_names[b]));
    }
    bins.push_back(std::move(bin_data));
  }

  // One activity lane per unit track, in canvas order. Cell alpha encodes how
  // much of the cell holds events, so sparse activity reads lighter while
  // dense activity matches the canvas colors exactly.
  const size_t num_lanes = std::min(num_units, kMaxMinimapLanes);
  std::vector<EventData> lanes;
  lanes.reserve(num_lanes);
  for (size_t lane = 0; lane < num_lanes; ++lane) {
    const size_t first_unit = lane * num_units / num_lanes;
    const size_t end_unit = (lane + 1) * num_units / num_lanes;
    std::vector<std::string> cells(kNumMinimapLaneCells);
    for (int c = 0; c < kNumMinimapLaneCells; ++c) {
      ColorAccumulator color;
      uint8_t coverage_slots = 0;
      for (size_t u = first_unit; u < end_unit; ++u) {
        const MinimapLaneCell& cell = unit_cells[u * kNumMinimapLaneCells + c];
        color.Add(cell.color);
        coverage_slots |= cell.coverage_slots;
      }
      if (color.weight <= 0.0) continue;
      const size_t occupied_slots =
          std::bitset<kLaneCellCoverageSlots>(coverage_slots).count();
      const double coverage =
          static_cast<double>(std::max<size_t>(occupied_slots, 1) - 1) /
          (kLaneCellCoverageSlots - 1);
      const double alpha =
          kMinLaneCellAlpha + (1.0 - kMinLaneCellAlpha) * coverage;
      cells[c] = FormatCssHexColorWithAlpha(
          color.Blend(static_cast<ImU32>(std::lround(alpha * 255.0))));
    }
    EventData lane_data;
    lane_data.try_emplace(kEventSelectedName,
                          end_unit - first_unit > 1
                              ? absl::StrCat(unit_names[first_unit], " +",
                                             end_unit - first_unit - 1)
                              : unit_names[first_unit]);
    lane_data.try_emplace("cells", std::move(cells));
    lanes.push_back(std::move(lane_data));
  }

  payload.try_emplace("bins", std::move(bins));
  payload.try_emplace("lanes", std::move(lanes));
  // Scope rows are stacked in the same order as their tracks on the canvas.
  payload.try_emplace("regionsFirst", regions_source_group >= 0 &&
                                          pallas_source_group >= 0 &&
                                          canvas_rank[regions_source_group] <
                                              canvas_rank[pallas_source_group]);
  if (regions_source_group >= 0) {
    payload.try_emplace("regionsTrackName",
                        timeline_data_.groups[regions_source_group].name);
  }
  if (pallas_source_group >= 0) {
    payload.try_emplace("pallasTrackName",
                        timeline_data_.groups[pallas_source_group].name);
  }
  payload.try_emplace("regions", std::move(regions));
  payload.try_emplace("pallasPrimitives", std::move(pallas_primitives));
}

}  // namespace traceviewer
