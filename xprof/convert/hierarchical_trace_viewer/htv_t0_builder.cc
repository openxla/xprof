#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/numeric/int128.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_track_classifier.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace htv {
namespace {

using ::tensorflow::profiler::XEvent;
using ::tensorflow::profiler::XEventMetadata;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;
using ::tensorflow::profiler::XStat;
using ::tensorflow::profiler::XStatMetadata;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XEventVisitor;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XLineVisitor;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatsBuilder;
using ::tsl::profiler::XStatVisitor;

constexpr absl::int128 kPicoPerNano = 1000;
constexpr absl::string_view kMegascaleTracePlaneName =
    "/device:CUSTOM:Megascale Trace";
constexpr absl::string_view kFallbackSamplerStage = "sampler";
constexpr absl::string_view kFallbackTrainStage = "train";
constexpr absl::string_view kFallbackWeightSyncStage = "sync_sampler_weights";

// Custom stat-type enum for XPlaneVisitor so AddHostPlane can check stat types
// by integer ID instead of comparing strings on every host event.
enum RlStatType : int64_t {
  kRlStageStat = 1,
  kRlStepStat,
  kRlRoleStat,
  kRlPlacementStat,
  kStepNumStat,
  kIsRootStat,
};

std::optional<int64_t> FindRlStatType(absl::string_view name) {
  if (name == kStageStatName) return kRlStageStat;
  if (name == kRlStepStatName) return kRlStepStat;
  if (name == kRlRoleStatName) return kRlRoleStat;
  if (name == kRlPlacementStatName) return kRlPlacementStat;
  if (name ==
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kStepNum)) {
    return kStepNumStat;
  }
  if (name == tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kIsRoot)) {
    return kIsRootStat;
  }
  return std::nullopt;
}

// Strips a trailing " <digits>" suffix from formatted StepTraceAnnotation names
// (e.g. "sampler 12" -> "sampler").
absl::string_view StripTrailingStepNumber(absl::string_view name) {
  const size_t space = name.rfind(' ');
  if (space == absl::string_view::npos || space + 1 == name.size()) {
    return name;
  }
  for (char c : name.substr(space + 1)) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) return name;
  }
  return name.substr(0, space);
}

bool IsFallbackRlStepStage(absl::string_view label) {
  return label == kFallbackSamplerStage || label == kFallbackTrainStage ||
         label == kFallbackWeightSyncStage;
}

// Clamps 128-bit timestamp math back to int64_t so malformed or
// mismatched-epoch inputs never trigger signed-overflow UB or wrap around.
int64_t ClampToInt64(absl::int128 value) {
  return static_cast<int64_t>(
      std::clamp<absl::int128>(value, std::numeric_limits<int64_t>::min(),
                               std::numeric_limits<int64_t>::max()));
}

// Converts a chunk-relative line timestamp to absolute Unix epoch ns (or leaves
// already-absolute epoch timestamps unchanged; see `HtvLineBaseNs`).
int64_t AbsoluteLineNs(int64_t line_timestamp_ns, int64_t profile_start_ns) {
  return ClampToInt64(absl::int128(line_timestamp_ns) +
                      HtvLineBaseNs(line_timestamp_ns, profile_start_ns));
}

// Rebases an event offset from `src_line_ns` to `dst_line_ns` using 128-bit
// arithmetic because `(epoch_ns - 0) * 1000` (~1.7e21 ps) overflows int64_t.
int64_t RebaseOffsetPs(int64_t offset_ps, int64_t src_line_ns,
                       int64_t dst_line_ns) {
  const absl::int128 delta_ns =
      absl::int128(src_line_ns) - absl::int128(dst_line_ns);
  return ClampToInt64(absl::int128(offset_ps) + delta_ns * kPicoPerNano);
}

// Shifts `line`'s start timestamp to `new_start_ns` and rebases existing
// non-aggregated event offsets. Does not use
// `XLineBuilder::SetTimestampNsAndAdjustEventOffsets`, which writes `offset_ps`
// on aggregated (`num_occurrences`) events (corrupting the shared `data` oneof)
// and does not clamp 64-bit picosecond shifts.
void MoveLineStartAndRebaseEvents(XLineBuilder& line, int64_t new_start_ns) {
  const int64_t old_ns = line.TimestampNs();
  line.SetTimestampNs(new_start_ns);
  for (XEvent& existing : *line.GetLine()->mutable_events()) {
    if (existing.data_case() != XEvent::kNumOccurrences) {
      existing.set_offset_ps(
          RebaseOffsetPs(existing.offset_ps(), old_ns, new_start_ns));
    }
  }
}

// Reads a positive timestamp from an XStat. Task Environment bounds may be
// stored as either int64 or uint64 depending on the producer; <= 0 and
// non-integer stats are treated as absent/invalid.
std::optional<int64_t> ReadPositiveInt64(const XStat& stat) {
  if (stat.value_case() == XStat::kInt64Value) {
    return stat.int64_value() > 0 ? std::optional<int64_t>(stat.int64_value())
                                  : std::nullopt;
  }
  if (stat.value_case() == XStat::kUint64Value) {
    return stat.uint64_value() > 0
               ? std::optional<int64_t>(static_cast<int64_t>(std::min<uint64_t>(
                     stat.uint64_value(), std::numeric_limits<int64_t>::max())))
               : std::nullopt;
  }
  return std::nullopt;
}

// Returns true for thread-bearing host planes (`/host:CPU`, `/host:CPU [pid]`,
// `/host:python-tracer`, `/host:python-tracer [pid]`), excluding non-thread
// metadata/metric host planes such as `/host:metadata` or `/host:tfstreamz`.
bool IsHostThreadPlane(absl::string_view plane_name) {
  return absl::StartsWith(plane_name, tsl::profiler::kHostThreadsPlaneName) ||
         absl::StartsWith(plane_name, tsl::profiler::kPythonTracerPlaneName);
}

struct ParsedRlEvent {
  std::optional<HtvStageEvent> stage_event;
  std::optional<HtvStageEvent> fallback_stage_event;
  std::string rl_placement;
};

// Extracts RL stage and placement stats from a host event. Accepts integer as
// well as numeric string/ref `rl_step` values because Python TraceMe
// annotations encode numeric metadata as strings or string refs. Also extracts
// fallback `StepTraceAnnotation` roots as candidate RL stages.
ParsedRlEvent ParseRlEvent(const XEventVisitor& event) {
  std::string stage;
  std::optional<int64_t> rl_step;
  std::string role;
  bool is_step_root = false;
  ParsedRlEvent result;

  event.ForEachStat([&](const XStatVisitor& stat) {
    if (!stat.Type().has_value()) return;
    switch (*stat.Type()) {
      case kRlStageStat:
        stage = stat.ToString();
        break;
      case kRlStepStat:
        if (stat.ValueCase() == XStat::kInt64Value) {
          rl_step = stat.IntValue();
        } else if (stat.ValueCase() == XStat::kUint64Value) {
          if (stat.UintValue() <=
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            rl_step = static_cast<int64_t>(stat.UintValue());
          }
        } else if (int64_t parsed = 0;
                   (stat.ValueCase() == XStat::kStrValue ||
                    stat.ValueCase() == XStat::kRefValue) &&
                   absl::SimpleAtoi(stat.StrOrRefValue(), &parsed)) {
          rl_step = parsed;
        }
        break;
      case kRlRoleStat:
        role = stat.ToString();
        break;
      case kRlPlacementStat:
        if (std::string value = stat.ToString(); !value.empty()) {
          result.rl_placement = std::move(value);
        }
        break;
      case kStepNumStat:
      case kIsRootStat:
        is_step_root = true;
        break;
    }
  });

  if (!stage.empty() && rl_step.has_value()) {
    result.stage_event =
        HtvStageEvent{event.OffsetPs(), event.DurationPs(), std::move(stage),
                      *rl_step, std::move(role)};
  } else if (is_step_root) {
    const absl::string_view label = StripTrailingStepNumber(event.Name());
    if (IsFallbackRlStepStage(label)) {
      result.fallback_stage_event = HtvStageEvent{
          event.OffsetPs(), event.DurationPs(), std::string(label),
          /*rl_step=*/0, /*role=*/""};
    }
  }
  return result;
}

// Copies `event` into `dst_line`, translating its offset from `src_line_ns`
// (absolute) to `dst_line.TimestampNs()`. Skips events with empty names.
void CopyEvent(const XEventVisitor& event, int64_t src_line_ns,
               const XPlane& src_plane, XPlaneBuilder& dst_plane,
               XLineBuilder& dst_line) {
  if (event.Name().empty()) return;
  XEventMetadata* dst_metadata =
      dst_plane.GetOrCreateEventMetadata(event.Name());
  if (dst_metadata->display_name().empty() && event.HasDisplayName()) {
    dst_metadata->set_display_name(std::string(event.DisplayName()));
  }
  if (dst_metadata->metadata().empty() &&
      !event.metadata()->metadata().empty()) {
    dst_metadata->set_metadata(event.metadata()->metadata());
  }
  if (dst_metadata->stats().empty()) {
    XStatsBuilder<XEventMetadata> metadata_stats(dst_metadata, &dst_plane);
    event.Metadata().ForEachStat([&](const XStatVisitor& stat) {
      metadata_stats.AddStat(*dst_plane.GetOrCreateStatMetadata(stat.Name()),
                             stat.RawStat(), src_plane);
    });
  }
  XEventBuilder dst_event = dst_line.AddEvent(*dst_metadata);
  if (event.IsAggregatedEvent()) {
    dst_event.SetNumOccurrences(event.NumOccurrences());
  } else {
    dst_event.SetOffsetPs(
        RebaseOffsetPs(event.OffsetPs(), src_line_ns, dst_line.TimestampNs()));
  }
  dst_event.SetDurationPs(event.DurationPs());
  event.ForEachStat([&](const XStatVisitor& stat) {
    dst_event.AddStat(*dst_plane.GetOrCreateStatMetadata(stat.Name()),
                      stat.RawStat(), src_plane);
  });
}

// Appends a "+<count> <unit>" placeholder line at `kHtvPlaceholderLineId` when
// `count > 0`, unless a real line already occupies that ID.
void AddPlaceholderLineIfAbsent(XPlaneBuilder& plane, size_t count,
                                absl::string_view unit) {
  if (count == 0) return;
  bool has_placeholder_id = false;
  plane.ForEachLine([&](const XLineBuilder& line) {
    if (line.Id() == kHtvPlaceholderLineId) has_placeholder_id = true;
  });
  if (has_placeholder_id) return;
  plane.GetOrCreateLine(kHtvPlaceholderLineId)
      .SetName(absl::StrCat("+", count, " ", unit));
}

}  // namespace

absl::flat_hash_map<std::string, std::vector<int64_t>> PinnedLineIdsByPlane(
    const HtvRlSummary& summary) {
  absl::flat_hash_map<std::string, std::vector<int64_t>> result;
  for (const HtvStageLine& line : summary.stage_lines) {
    result[line.plane_name].push_back(line.line_id);
  }
  for (auto& [plane_name, line_ids] : result) {
    absl::c_sort(line_ids);
    line_ids.erase(std::unique(line_ids.begin(), line_ids.end()),
                   line_ids.end());
  }
  return result;
}

int64_t HtvProfileStartNs(const XSpace& space) {
  const XPlane* task_env =
      tsl::profiler::FindPlaneWithName(space, tsl::profiler::kTaskEnvPlaneName);
  if (task_env == nullptr) return 0;
  const XPlaneVisitor visitor(task_env, {},
                              {tsl::profiler::FindTaskEnvStatType});
  const std::optional<XStatVisitor> stat =
      visitor.GetStat(tsl::profiler::kEnvProfileStartTime);
  if (!stat.has_value()) return 0;
  return ReadPositiveInt64(stat->RawStat()).value_or(0);
}

XPlaneBuilder& HtvT0Builder::GetOrCreateOutputPlane(const XPlane& src) {
  std::unique_ptr<XPlaneBuilder>& builder = plane_builders_[src.name()];
  if (builder == nullptr) {
    XPlane* plane = space_.add_planes();
    plane->set_id(src.id());
    plane->set_name(src.name());
    builder = std::make_unique<XPlaneBuilder>(plane);
  }
  return *builder;
}

void HtvT0Builder::ShiftBufferedLinesToEpoch() {
  for (XPlane& plane : *space_.mutable_planes()) {
    for (XLine& line : *plane.mutable_lines()) {
      line.set_timestamp_ns(
          AbsoluteLineNs(line.timestamp_ns(), profile_start_ns_));
    }
  }
  for (auto& [plane_name, lines] : host_lines_) {
    for (auto& [line_id, state] : lines) {
      // Shift every pre-Task-Env timestamp individually before taking the min
      // so an earlier non-stage epoch chunk is not lost behind a smaller
      // unshifted normalized timestamp.
      if (!state.pre_task_env_timestamps_ns.empty()) {
        int64_t earliest = AbsoluteLineNs(
            state.pre_task_env_timestamps_ns.front(), profile_start_ns_);
        for (int64_t ts : state.pre_task_env_timestamps_ns) {
          earliest = std::min(earliest, AbsoluteLineNs(ts, profile_start_ns_));
        }
        state.timestamp_ns = earliest;
        state.pre_task_env_timestamps_ns.clear();
        state.pre_task_env_timestamps_ns.shrink_to_fit();
      }
      for (RawStageEvent& raw : state.stage_events) {
        raw.line_timestamp_ns =
            AbsoluteLineNs(raw.line_timestamp_ns, profile_start_ns_);
      }
      for (RawStageEvent& raw : state.fallback_stage_events) {
        raw.line_timestamp_ns =
            AbsoluteLineNs(raw.line_timestamp_ns, profile_start_ns_);
      }
    }
  }
}

void HtvT0Builder::AddSpace(const XSpace& chunk) {
  for (const std::string& hostname : chunk.hostnames()) {
    if (!absl::c_linear_search(space_.hostnames(), hostname)) {
      space_.add_hostnames(hostname);
    }
  }
  const int64_t chunk_start_ns = HtvProfileStartNs(chunk);
  if (chunk_start_ns > 0) {
    const bool first_start = profile_start_ns_ == 0;
    profile_start_ns_ = first_start
                            ? chunk_start_ns
                            : std::min(profile_start_ns_, chunk_start_ns);
    // Backfill epoch timestamps if device/host chunks arrived before Task Env.
    if (first_start) ShiftBufferedLinesToEpoch();
  }
  const int64_t profile_start_ns =
      chunk_start_ns > 0 ? chunk_start_ns : profile_start_ns_;
  for (const XPlane& plane : chunk.planes()) {
    if (IsMacroStagesPlane(plane.name())) {
      continue;  // Derived plane; rebuilt across hosts during merging.
    }
    if (plane.name() == tsl::profiler::kTaskEnvPlaneName) {
      AddTaskEnvPlane(plane);
    } else if (tsl::profiler::IsDevicePlane(plane)) {
      AddDevicePlane(plane, profile_start_ns);
    } else if (IsHostThreadPlane(plane.name())) {
      AddHostPlane(plane, profile_start_ns);
    }
  }
}

void HtvT0Builder::AddTaskEnvPlane(const XPlane& src) {
  XPlaneBuilder& dst = GetOrCreateOutputPlane(src);
  const XPlaneVisitor visitor(&src, {}, {tsl::profiler::FindTaskEnvStatType});
  visitor.ForEachStat([&](const XStatVisitor& stat) {
    const bool is_start = stat.Type() == tsl::profiler::kEnvProfileStartTime;
    const bool is_stop = stat.Type() == tsl::profiler::kEnvProfileStopTime;
    const XStatMetadata& metadata = *dst.GetOrCreateStatMetadata(stat.Name());
    if (is_start || is_stop) {
      const std::optional<int64_t> incoming = ReadPositiveInt64(stat.RawStat());
      if (!incoming.has_value()) return;
      if (const XStat* existing = dst.GetStat(metadata); existing != nullptr) {
        if (const std::optional<int64_t> current = ReadPositiveInt64(*existing);
            current.has_value() &&
            (is_start ? *current <= *incoming : *current >= *incoming)) {
          return;
        }
      }
    }
    dst.SetOrAddStat(metadata, stat.RawStat(), src);
  });
}

void HtvT0Builder::AddDevicePlane(const XPlane& src, int64_t profile_start_ns) {
  if (absl::StartsWith(src.name(), tsl::profiler::kTpuPlanePrefix)) {
    has_tpu_plane_ = true;
  } else if (absl::StartsWith(src.name(), tsl::profiler::kGpuPlanePrefix)) {
    has_gpu_plane_ = true;
  } else if (src.name() == kMegascaleTracePlaneName) {
    has_megascale_plane_ = true;
  }
  XPlaneBuilder& dst = GetOrCreateOutputPlane(src);
  XPlaneVisitor visitor(&src);
  visitor.ForEachStat([&](const XStatVisitor& stat) {
    dst.SetOrAddStat(*dst.GetOrCreateStatMetadata(stat.Name()), stat.RawStat(),
                     src);
  });
  visitor.ForEachLine([&](const XLineVisitor& line) {
    if (line.NumEvents() == 0) return;
    if (ClassifyHtvTrackTier(src.name(), line.Name(),
                             HostThreadPinState::kUnpinned) != TRACK_TIER_T0) {
      deferred_device_lines_[src.name()].insert(line.Id());
      return;
    }
    const int64_t line_ns =
        AbsoluteLineNs(line.TimestampNs(), profile_start_ns);
    std::optional<XLineBuilder> dst_line;
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name().empty()) return;
      if (!dst_line.has_value()) {
        dst_line.emplace(dst.GetOrCreateLine(line.Id()));
        if (dst_line->NumEvents() == 0) {
          dst_line->SetNameIfEmpty(line.Name());
          dst_line->SetTimestampNs(line_ns);
        } else if (line_ns < dst_line->TimestampNs()) {
          MoveLineStartAndRebaseEvents(*dst_line, line_ns);
        }
      }
      CopyEvent(event, line_ns, src, dst, *dst_line);
    });
  });
}

void HtvT0Builder::AddHostPlane(const XPlane& src, int64_t profile_start_ns) {
  if (absl::StartsWith(src.name(), tsl::profiler::kPythonTracerPlaneName)) {
    has_coordinator_signal_ = true;
  }
  const XPlaneVisitor visitor(&src, {}, {FindRlStatType});
  const bool has_rl_stats =
      visitor.GetStatMetadataByType(kRlStageStat) != nullptr ||
      visitor.GetStatMetadataByType(kRlStepStat) != nullptr ||
      visitor.GetStatMetadataByType(kRlPlacementStat) != nullptr ||
      (!has_explicit_rl_stages_ &&
       (visitor.GetStatMetadataByType(kStepNumStat) != nullptr ||
        visitor.GetStatMetadataByType(kIsRootStat) != nullptr));
  auto& lines = host_lines_[src.name()];
  visitor.ForEachLine([&](const XLineVisitor& line) {
    if (line.NumEvents() == 0) return;
    if (lines.empty()) GetOrCreateOutputPlane(src);
    const int64_t line_ns =
        AbsoluteLineNs(line.TimestampNs(), profile_start_ns);
    auto [it, inserted] = lines.try_emplace(line.Id());
    HostLineState& state = it->second;
    if (state.name.empty()) state.name = std::string(line.Name());
    state.timestamp_ns =
        inserted ? line_ns : std::min(state.timestamp_ns, line_ns);
    if (profile_start_ns == 0) {
      state.pre_task_env_timestamps_ns.push_back(line_ns);
    }
    if (!has_rl_stats) return;

    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.RawEvent().stats().empty()) return;
      ParsedRlEvent parsed = ParseRlEvent(event);
      if (!parsed.rl_placement.empty()) {
        rl_placement_ = std::move(parsed.rl_placement);
      }
      if (parsed.stage_event.has_value()) {
        has_explicit_rl_stages_ = true;
        has_coordinator_signal_ = true;
        state.stage_events.push_back(
            RawStageEvent{line_ns, *std::move(parsed.stage_event)});
      } else if (!has_explicit_rl_stages_ &&
                 parsed.fallback_stage_event.has_value()) {
        state.fallback_stage_events.push_back(
            RawStageEvent{line_ns, *std::move(parsed.fallback_stage_event)});
      }
    });
  });
}

void HtvT0Builder::FinishDevicePlanes() {
  for (const auto& [plane_name, line_ids] : deferred_device_lines_) {
    AddPlaceholderLineIfAbsent(*plane_builders_[plane_name], line_ids.size(),
                               "tracks");
  }
}

void HtvT0Builder::SortRawStageEvents(std::vector<RawStageEvent>& events) {
  absl::c_stable_sort(events,
                      [](const RawStageEvent& a, const RawStageEvent& b) {
                        return a.StartPs() < b.StartPs();
                      });
}

std::optional<std::vector<absl::int128>>
HtvT0Builder::CollectFallbackRlStepBoundaries() const {
  bool has_sync = false;
  bool has_sampler = false;
  bool has_train = false;
  std::vector<absl::int128> sync_ends;
  std::vector<absl::int128> train_ends;
  for (const auto& [plane_name, lines] : host_lines_) {
    for (const auto& [line_id, state] : lines) {
      for (const RawStageEvent& raw : state.fallback_stage_events) {
        const absl::string_view stage = raw.event.stage;
        if (stage == kFallbackWeightSyncStage) {
          has_sync = true;
          if (raw.event.duration_ps > 0) sync_ends.push_back(raw.EndPs());
        } else if (stage == kFallbackSamplerStage) {
          has_sampler = true;
        } else if (stage == kFallbackTrainStage) {
          has_train = true;
          if (raw.event.duration_ps > 0) train_ends.push_back(raw.EndPs());
        }
      }
    }
  }
  // Only activate fallback when host step roots look like an RL loop (avoid
  // pinning plain SFT training loops that only emit `train`).
  if (!has_sync && !(has_sampler && has_train)) return std::nullopt;
  std::vector<absl::int128> boundaries =
      !sync_ends.empty() ? std::move(sync_ends) : std::move(train_ends);
  absl::c_sort(boundaries);
  return boundaries;
}

std::vector<HtvT0Builder::RawStageEvent>
HtvT0Builder::MergeFallbackStagesByRlStep(
    std::vector<RawStageEvent> events,
    const std::vector<absl::int128>& boundaries) {
  SortRawStageEvents(events);
  std::vector<RawStageEvent> merged;
  merged.reserve(events.size());
  for (RawStageEvent& raw : events) {
    const absl::int128 start_ps = raw.StartPs();
    raw.event.rl_step = static_cast<int64_t>(
        absl::c_upper_bound(boundaries, start_ps) - boundaries.begin());
    if (!merged.empty() && merged.back().event.stage == raw.event.stage &&
        merged.back().event.rl_step == raw.event.rl_step) {
      RawStageEvent& last = merged.back();
      const absl::int128 curr_end = raw.EndPs();
      if (curr_end > last.EndPs()) {
        last.event.duration_ps = ClampToInt64(curr_end - last.StartPs());
      }
    } else {
      merged.push_back(std::move(raw));
    }
  }
  return merged;
}

void HtvT0Builder::PromoteFallbackStagesIfNeeded() {
  if (has_explicit_rl_stages_) return;
  std::optional<std::vector<absl::int128>> boundaries =
      CollectFallbackRlStepBoundaries();
  if (!boundaries.has_value()) return;
  has_coordinator_signal_ = true;
  for (auto& [plane_name, lines] : host_lines_) {
    for (auto& [line_id, state] : lines) {
      if (state.fallback_stage_events.empty()) continue;
      state.stage_events = MergeFallbackStagesByRlStep(
          std::move(state.fallback_stage_events), *boundaries);
    }
  }
}

HtvHostKind HtvT0Builder::ClassifyHostKind() const {
  if (has_tpu_plane_) return HtvHostKind::kTpuWorker;
  if (has_gpu_plane_) return HtvHostKind::kUnknown;
  if (has_coordinator_signal_) return HtvHostKind::kCoordinator;
  if (has_megascale_plane_) return HtvHostKind::kPathwaysClient;
  return HtvHostKind::kUnknown;
}

HtvStageLine HtvT0Builder::TakeStageLine(absl::string_view plane_name,
                                         int64_t line_id, HostLineState state) {
  // Sort by absolute start picoseconds (128-bit to avoid epoch overflow),
  // then rebase offsets relative to `state.timestamp_ns`.
  std::vector<RawStageEvent>& raw = state.stage_events;
  SortRawStageEvents(raw);
  HtvStageLine stage_line;
  stage_line.plane_name = std::string(plane_name);
  stage_line.line_id = line_id;
  stage_line.name = std::move(state.name);
  stage_line.timestamp_ns = state.timestamp_ns;
  stage_line.events.reserve(raw.size());
  for (RawStageEvent& item : raw) {
    item.event.offset_ps = RebaseOffsetPs(
        item.event.offset_ps, item.line_timestamp_ns, state.timestamp_ns);
    stage_line.events.push_back(std::move(item.event));
  }
  return stage_line;
}

void HtvT0Builder::FinishHostPlanes(HtvT0Result& result) {
  // Single sorted pass over `host_lines_` emits pinned T1 line headers and
  // `rl_summary.stage_lines` together so they stay 1:1.
  for (auto& [plane_name, lines] : host_lines_) {
    if (lines.empty()) continue;
    XPlaneBuilder& plane = *plane_builders_[plane_name];
    size_t num_pinned = 0;
    for (auto& [line_id, state] : lines) {
      if (state.stage_events.empty()) continue;
      ++num_pinned;

      XLineBuilder t1_line = plane.GetOrCreateLine(line_id);
      t1_line.SetName(state.name);
      t1_line.SetTimestampNs(state.timestamp_ns);
      result.rl_summary.stage_lines.push_back(
          TakeStageLine(plane_name, line_id, std::move(state)));
    }
    AddPlaceholderLineIfAbsent(plane, lines.size() - num_pinned, "threads");
  }
}

HtvT0Result HtvT0Builder::Finish() && {
  FinishDevicePlanes();
  PromoteFallbackStagesIfNeeded();
  HtvT0Result result;
  result.rl_summary.host_kind = ClassifyHostKind();
  result.rl_summary.rl_placement = std::move(rl_placement_);
  FinishHostPlanes(result);
  tsl::profiler::SortXSpace(&space_);
  result.space = std::move(space_);
  return result;
}

}  // namespace htv
}  // namespace xprof
