#include "xprof/convert/hierarchical_trace_viewer/htv_rl_structure.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/numeric/int128.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/tpu_xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_role_names.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_track_classifier.h"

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
using ::tsl::profiler::NanoToPico;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatVisitor;

constexpr absl::string_view kColocatedPlacement = "colocated";
constexpr absl::string_view kDisaggregatedPlacement = "disaggregated";
constexpr absl::string_view kProfilerFlushName = "Profiler Flush";

constexpr std::array<absl::string_view, 6> kSamplerKeywords = {
    "decode", "prefill", "generate", "sample", "sampler", "run_model"};
constexpr std::array<absl::string_view, 5> kTrainerKeywords = {
    "train", "trainer", "fwd_bwd", "grad", "grads"};
// Also appears in sampler helper modules (e.g. loop state updates), so it only
// counts when no sampler keyword matched.
constexpr absl::string_view kWeakTrainerKeyword = "update";
// Upper bound (exclusive) for timestamps, offsets and durations read from the
// input, so that sums in nanoseconds or picoseconds cannot overflow int64.
constexpr int64_t kMaxTimeValue = int64_t{1} << 62;
constexpr int64_t kPicoPerNano = 1000;

constexpr size_t kNumRlRoles = static_cast<size_t>(HtvRlRole::kOther) + 1;

bool IsValidTime(int64_t value) { return value >= 0 && value < kMaxTimeValue; }

bool MatchesKeywordToken(absl::string_view lower_name,
                         absl::string_view keyword) {
  size_t pos = 0;
  while ((pos = lower_name.find(keyword, pos)) != absl::string_view::npos) {
    const bool start_ok =
        pos == 0 ||
        !absl::ascii_isalnum(static_cast<unsigned char>(lower_name[pos - 1]));
    const size_t end = pos + keyword.size();
    const bool end_ok =
        end == lower_name.size() ||
        !absl::ascii_isalnum(static_cast<unsigned char>(lower_name[end]));
    if (start_ok && end_ok) {
      return true;
    }
    ++pos;
  }
  return false;
}

struct HostInfo {
  absl::string_view hostname;
  HtvHostKind host_kind = HtvHostKind::kUnknown;
  absl::string_view placement;
  // First TensorCore plane (lowest core id), if any.
  const XPlane* absl_nullable tensor_core = nullptr;
  int tensor_core_id = 0;
  std::optional<int64_t> profile_stop_ns;
  std::vector<HtvStageLine> stage_lines;
};

const XLine* absl_nullable FindXlaModulesLine(const XPlane& plane) {
  return tsl::profiler::FindLineWithName(plane,
                                         tsl::profiler::kXlaModuleLineName);
}

absl::int128 StartPs(int64_t line_timestamp_ns, const HtvStageEvent& event) {
  return absl::int128(line_timestamp_ns) * kPicoPerNano + event.offset_ps;
}

// Reads a positive `profile_stop_time` stat from `space`'s Task Environment
// plane, rejecting non-integer, non-positive, and out-of-range values.
std::optional<int64_t> ReadProfileStopNs(const XSpace& space) {
  const XPlane* env =
      tsl::profiler::FindPlaneWithName(space, tsl::profiler::kTaskEnvPlaneName);
  if (env == nullptr) {
    return std::nullopt;
  }
  const XPlaneVisitor visitor(env, {}, {tsl::profiler::FindTaskEnvStatType});
  std::optional<XStatVisitor> stat =
      visitor.GetStat(tsl::profiler::kEnvProfileStopTime);
  if (!stat.has_value()) {
    return std::nullopt;
  }
  if (stat->ValueCase() == XStat::kInt64Value) {
    const int64_t stop_ns = stat->IntValue();
    return stop_ns > 0 && stop_ns < kMaxTimeValue
               ? std::optional<int64_t>(stop_ns)
               : std::nullopt;
  }
  if (stat->ValueCase() == XStat::kUint64Value) {
    const uint64_t stop_ns = stat->UintValue();
    return stop_ns > 0 && stop_ns < static_cast<uint64_t>(kMaxTimeValue)
               ? std::optional<int64_t>(static_cast<int64_t>(stop_ns))
               : std::nullopt;
  }
  return std::nullopt;
}

HostInfo ReadHost(const HtvHostInput& input) {
  HostInfo host;
  host.hostname = input.hostname;
  if (input.t0_space != nullptr) {
    const XSpace& space = *input.t0_space;
    for (const XPlane& plane : space.planes()) {
      std::optional<int> core_id = tsl::profiler::GetTensorCoreId(plane.name());
      if (core_id.has_value() &&
          (host.tensor_core == nullptr || *core_id < host.tensor_core_id)) {
        host.tensor_core = &plane;
        host.tensor_core_id = *core_id;
      }
    }
    host.profile_stop_ns = ReadProfileStopNs(space);
  }
  if (input.rl_summary == nullptr) {
    return host;
  }
  host.host_kind = input.rl_summary->host_kind;
  host.placement = input.rl_summary->rl_placement;
  for (const HtvStageLine& src_line : input.rl_summary->stage_lines) {
    if (!IsValidTime(src_line.timestamp_ns)) {
      continue;
    }
    HtvStageLine filtered;
    filtered.name = src_line.name;
    filtered.timestamp_ns = src_line.timestamp_ns;
    for (const HtvStageEvent& event : src_line.events) {
      if (event.stage.empty() || !IsValidTime(event.offset_ps) ||
          !IsValidTime(event.duration_ps)) {
        continue;
      }
      filtered.events.push_back(event);
    }
    if (!filtered.events.empty()) {
      host.stage_lines.push_back(std::move(filtered));
    }
  }
  return host;
}

// Resolves session placement from known annotation values across hosts;
// "colocated" on any host takes precedence over "disaggregated".
absl::string_view ResolvePlacement(absl::Span<const HostInfo> hosts) {
  absl::string_view placement;
  for (const HostInfo& host : hosts) {
    if (host.placement == kColocatedPlacement) {
      return kColocatedPlacement;
    }
    if (placement.empty() && host.placement == kDisaggregatedPlacement) {
      placement = kDisaggregatedPlacement;
    }
  }
  return placement;
}

// Selects the single host contributing stage rows: the first Coordinator with
// RL stages, else the first host with RL stages.
const HostInfo* absl_nullable SelectStageHost(
    absl::Span<const HostInfo> hosts) {
  const HostInfo* stage_host = nullptr;
  for (const HostInfo& host : hosts) {
    if (host.stage_lines.empty()) {
      continue;
    }
    if (stage_host == nullptr ||
        (host.host_kind == HtvHostKind::kCoordinator &&
         stage_host->host_kind != HtvHostKind::kCoordinator)) {
      stage_host = &host;
    }
  }
  return stage_host;
}

// Number of XLA module events matching each role's keywords.
struct TpuRoleMatch {
  int64_t trainer_events = 0;
  int64_t sampler_events = 0;
};

enum class ModuleRole {
  kNone,
  kSampler,
  kTrainer,
  kWeakTrainer,
};

ModuleRole ClassifyModuleName(absl::string_view name) {
  const std::string lower_name = absl::AsciiStrToLower(name);
  auto matches_any = [&lower_name](
                         absl::Span<const absl::string_view> keywords) {
    return absl::c_any_of(keywords, [&lower_name](absl::string_view keyword) {
      return MatchesKeywordToken(lower_name, keyword);
    });
  };
  if (matches_any(kSamplerKeywords)) return ModuleRole::kSampler;
  if (matches_any(kTrainerKeywords)) return ModuleRole::kTrainer;
  if (MatchesKeywordToken(lower_name, kWeakTrainerKeyword)) {
    return ModuleRole::kWeakTrainer;
  }
  return ModuleRole::kNone;
}

TpuRoleMatch MatchTpuRoles(const XPlane& tensor_core) {
  TpuRoleMatch match;
  const XLine* line = FindXlaModulesLine(tensor_core);
  if (line == nullptr) {
    return match;
  }
  // Cache classification per metadata_id so repeated module invocations avoid
  // redundant protobuf map lookups and keyword token scans.
  absl::flat_hash_map<int64_t, ModuleRole> role_by_metadata_id;
  int64_t weak_trainer_events = 0;
  for (const XEvent& event : line->events()) {
    auto [cache_it, inserted] =
        role_by_metadata_id.try_emplace(event.metadata_id(), ModuleRole::kNone);
    if (inserted) {
      auto meta_it = tensor_core.event_metadata().find(event.metadata_id());
      if (meta_it != tensor_core.event_metadata().end()) {
        cache_it->second = ClassifyModuleName(meta_it->second.name());
      }
    }
    switch (cache_it->second) {
      case ModuleRole::kSampler:
        ++match.sampler_events;
        break;
      case ModuleRole::kTrainer:
        ++match.trainer_events;
        break;
      case ModuleRole::kWeakTrainer:
        ++weak_trainer_events;
        break;
      case ModuleRole::kNone:
        break;
    }
  }
  if (match.sampler_events == 0) {
    match.trainer_events += weak_trainer_events;
  }
  return match;
}

HtvRlRole TpuRole(const TpuRoleMatch& match, absl::string_view placement) {
  if (placement == kColocatedPlacement) {
    return HtvRlRole::kTrainerAndSampler;
  }
  const bool trainer = match.trainer_events > 0;
  const bool sampler = match.sampler_events > 0;
  if (trainer && sampler) {
    if (placement != kDisaggregatedPlacement) {
      return HtvRlRole::kTrainerAndSampler;
    }
    return match.trainer_events >= match.sampler_events ? HtvRlRole::kTrainer
                                                        : HtvRlRole::kSampler;
  }
  if (trainer) {
    return HtvRlRole::kTrainer;
  }
  if (sampler) {
    return HtvRlRole::kSampler;
  }
  return HtvRlRole::kTpuWorker;
}

HtvRlRole ClassifyHostRole(const HostInfo& host, absl::string_view placement) {
  if (host.tensor_core != nullptr ||
      host.host_kind == HtvHostKind::kTpuWorker) {
    return TpuRole(host.tensor_core == nullptr
                       ? TpuRoleMatch()
                       : MatchTpuRoles(*host.tensor_core),
                   placement);
  }
  if (host.host_kind == HtvHostKind::kCoordinator) {
    return HtvRlRole::kCoordinator;
  }
  if (host.host_kind == HtvHostKind::kPathwaysClient) {
    return HtvRlRole::kPathwaysClient;
  }
  return HtvRlRole::kOther;
}

void AddModulesLine(const HostInfo& host, HtvRlRole role, int64_t line_id,
                    XPlaneBuilder& plane) {
  const XLine* src_line = FindXlaModulesLine(*host.tensor_core);
  if (src_line == nullptr || src_line->events().empty()) {
    return;
  }
  XLineBuilder line = plane.GetOrCreateLine(line_id);
  line.SetName(absl::StrFormat(
      "%s (TPU:%d)", absl::AsciiStrToLower(HtvRlRoleDisplayName(role)),
      host.tensor_core_id));
  line.SetTimestampNs(src_line->timestamp_ns());
  for (const XEvent& src_event : src_line->events()) {
    auto it = host.tensor_core->event_metadata().find(src_event.metadata_id());
    if (it == host.tensor_core->event_metadata().end()) {
      continue;
    }
    XEventMetadata& metadata =
        *plane.GetOrCreateEventMetadata(it->second.name());
    if (metadata.display_name().empty()) {
      metadata.set_display_name(it->second.display_name());
    }
    XEventBuilder event = line.AddEvent(metadata);
    event.SetOffsetPs(src_event.offset_ps());
    event.SetDurationPs(src_event.duration_ps());
  }
}

void AddStageLines(const HostInfo& host, int64_t& next_line_id,
                   XPlaneBuilder& plane) {
  std::vector<std::pair<absl::int128, const HtvStageLine*>> lines;
  lines.reserve(host.stage_lines.size());
  for (const HtvStageLine& line : host.stage_lines) {
    absl::int128 first_start_ps =
        StartPs(line.timestamp_ns, line.events.front());
    for (const HtvStageEvent& event : line.events) {
      first_start_ps =
          std::min(first_start_ps, StartPs(line.timestamp_ns, event));
    }
    lines.emplace_back(first_start_ps, &line);
  }
  absl::c_stable_sort(
      lines, [](const auto& a, const auto& b) { return a.first < b.first; });
  const XStatMetadata& rl_step_stat =
      *plane.GetOrCreateStatMetadata(kRlStepStatName);
  int thread_index = 1;
  for (const auto& [unused_start_ps, src_line] : lines) {
    XLineBuilder line = plane.GetOrCreateLine(next_line_id++);
    line.SetName(absl::StrCat("Host - Thread ", thread_index++));
    line.SetTimestampNs(src_line->timestamp_ns);
    for (const HtvStageEvent& src_event : src_line->events) {
      XEventBuilder event = line.AddEvent(*plane.GetOrCreateEventMetadata(
          absl::StrFormat("%s (step=%d)", src_event.stage, src_event.rl_step)));
      event.SetOffsetPs(src_event.offset_ps);
      event.SetDurationPs(src_event.duration_ps);
      event.AddStatValue(rl_step_stat, src_event.rl_step);
    }
  }
}

void AddProfilerFlushLine(absl::Span<const HostInfo> hosts, int64_t line_id,
                          XPlaneBuilder& plane) {
  std::optional<int64_t> min_stop_ns;
  std::optional<int64_t> max_stop_ns;
  for (const HostInfo& host : hosts) {
    if (!host.profile_stop_ns.has_value()) {
      continue;
    }
    min_stop_ns = std::min(min_stop_ns.value_or(*host.profile_stop_ns),
                           *host.profile_stop_ns);
    max_stop_ns = std::max(max_stop_ns.value_or(*host.profile_stop_ns),
                           *host.profile_stop_ns);
  }
  if (!min_stop_ns.has_value() || *max_stop_ns <= *min_stop_ns ||
      *max_stop_ns - *min_stop_ns >
          std::numeric_limits<int64_t>::max() / kPicoPerNano) {
    return;
  }
  XLineBuilder line = plane.GetOrCreateLine(line_id);
  line.SetName(kProfilerFlushName);
  line.SetTimestampNs(*min_stop_ns);
  XEventBuilder event =
      line.AddEvent(*plane.GetOrCreateEventMetadata(kProfilerFlushName));
  event.SetOffsetPs(0);
  event.SetDurationPs(
      NanoToPico(static_cast<uint64_t>(*max_stop_ns - *min_stop_ns)));
}

XPlane BuildMacroStagesPlane(
    absl::Span<const HostInfo> hosts,
    const std::array<const HostInfo*, kNumRlRoles>& first_host_by_role,
    const HostInfo* absl_nullable stage_host) {
  XPlane macro_stages;
  XPlaneBuilder plane(&macro_stages);
  plane.SetName(
      absl::StrCat(tsl::profiler::kCustomPlanePrefix, kMacroStagesPlaneSuffix));
  int64_t next_line_id = 1;
  static constexpr std::array<HtvRlRole, 3> kMacroStageTpuRoles = {
      HtvRlRole::kTrainer, HtvRlRole::kSampler, HtvRlRole::kTrainerAndSampler};
  for (HtvRlRole role : kMacroStageTpuRoles) {
    if (const HostInfo* host = first_host_by_role[static_cast<size_t>(role)];
        host != nullptr) {
      AddModulesLine(*host, role, next_line_id++, plane);
    }
  }
  if (stage_host != nullptr) {
    AddStageLines(*stage_host, next_line_id, plane);
  }
  AddProfilerFlushLine(hosts, next_line_id++, plane);
  return macro_stages;
}

}  // namespace

absl::string_view HtvRlRoleDisplayName(HtvRlRole role) {
  switch (role) {
    case HtvRlRole::kTrainer:
      return kHtvRoleTrainer;
    case HtvRlRole::kSampler:
      return kHtvRoleSampler;
    case HtvRlRole::kTrainerAndSampler:
      return kHtvRoleTrainerAndSampler;
    case HtvRlRole::kCoordinator:
      return kHtvRoleCoordinator;
    case HtvRlRole::kPathwaysClient:
      return kHtvRolePathwaysClient;
    case HtvRlRole::kTpuWorker:
      return kHtvRoleTpuWorker;
    case HtvRlRole::kOther:
      return kHtvRoleOther;
  }
  return "";
}

HtvRlStructure BuildRlStructure(absl::Span<const HtvHostInput> hosts) {
  std::vector<HostInfo> infos;
  infos.reserve(hosts.size());
  for (const HtvHostInput& input : hosts) {
    infos.push_back(ReadHost(input));
  }
  absl::c_stable_sort(infos, [](const HostInfo& a, const HostInfo& b) {
    return a.hostname < b.hostname;
  });

  const absl::string_view placement = ResolvePlacement(infos);
  const HostInfo* stage_host = SelectStageHost(infos);

  HtvRlStructure result;
  std::array<const HostInfo*, kNumRlRoles> first_host_by_role = {};
  std::array<int, kNumRlRoles> num_hosts_by_role = {};
  for (const HostInfo& host : infos) {
    const HtvRlRole role = ClassifyHostRole(host, placement);
    if (!result.host_roles.try_emplace(host.hostname, role).second) {
      continue;
    }
    result.host_index_in_role.emplace(
        host.hostname, num_hosts_by_role[static_cast<size_t>(role)]++);
    if (host.tensor_core != nullptr &&
        first_host_by_role[static_cast<size_t>(role)] == nullptr) {
      if (const XLine* modules = FindXlaModulesLine(*host.tensor_core);
          modules != nullptr && !modules->events().empty()) {
        first_host_by_role[static_cast<size_t>(role)] = &host;
      }
    }
  }

  const bool has_trainer =
      num_hosts_by_role[static_cast<size_t>(HtvRlRole::kTrainer)] > 0;
  const bool has_sampler =
      num_hosts_by_role[static_cast<size_t>(HtvRlRole::kSampler)] > 0;
  const bool has_trainer_and_sampler =
      num_hosts_by_role[static_cast<size_t>(HtvRlRole::kTrainerAndSampler)] > 0;
  const bool has_coordinator =
      num_hosts_by_role[static_cast<size_t>(HtvRlRole::kCoordinator)] > 0;
  // Require a backing RL signal (stage events, explicit placement, or a
  // separate Coordinator host) before treating single-host mixed modules as RL,
  // avoiding false positives on plain training/diffusion jobs with sampling.
  const bool has_tpu_roles =
      (has_trainer && has_sampler) ||
      (has_trainer_and_sampler && (!placement.empty() || has_coordinator));
  if (stage_host == nullptr && !has_tpu_roles) {
    return HtvRlStructure();
  }

  for (size_t i = 0; i < kNumRlRoles; ++i) {
    if (num_hosts_by_role[i] > 0) {
      result.role_order.push_back(static_cast<HtvRlRole>(i));
    }
  }
  result.macro_stages =
      BuildMacroStagesPlane(infos, first_host_by_role, stage_host);
  return result;
}

}  // namespace htv
}  // namespace xprof
