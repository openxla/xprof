#include "xprof/convert/hierarchical_trace_viewer/htv_rl_structure.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/ascii.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/tpu_xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

namespace xprof {
namespace htv {
namespace {

using ::tensorflow::profiler::XEvent;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;

constexpr absl::string_view kColocatedPlacement = "colocated";
constexpr absl::string_view kDisaggregatedPlacement = "disaggregated";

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
  bool has_rl_stages = false;
};

const XLine* absl_nullable FindXlaModulesLine(const XPlane& plane) {
  return tsl::profiler::FindLineWithName(plane,
                                         tsl::profiler::kXlaModuleLineName);
}

bool HasValidStageEvents(const HtvRlSummary& summary) {
  for (const HtvStageLine& line : summary.stage_lines) {
    if (!IsValidTime(line.timestamp_ns)) continue;
    for (const HtvStageEvent& event : line.events) {
      if (!event.stage.empty() && IsValidTime(event.offset_ps) &&
          IsValidTime(event.duration_ps)) {
        return true;
      }
    }
  }
  return false;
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
  }
  if (input.rl_summary == nullptr) {
    return host;
  }
  host.host_kind = input.rl_summary->host_kind;
  host.placement = input.rl_summary->rl_placement;
  host.has_rl_stages = HasValidStageEvents(*input.rl_summary);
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

}  // namespace

absl::string_view HtvRlRoleDisplayName(HtvRlRole role) {
  switch (role) {
    case HtvRlRole::kTrainer:
      return "Trainer";
    case HtvRlRole::kSampler:
      return "Sampler";
    case HtvRlRole::kTrainerAndSampler:
      return "Trainer + Sampler";
    case HtvRlRole::kCoordinator:
      return "Coordinator";
    case HtvRlRole::kPathwaysClient:
      return "Pathways Client";
    case HtvRlRole::kTpuWorker:
      return "TPU Worker";
    case HtvRlRole::kOther:
      return "Other";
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
  const bool has_stage_host = absl::c_any_of(
      infos, [](const HostInfo& host) { return host.has_rl_stages; });

  HtvRlStructure result;
  std::array<int, kNumRlRoles> num_hosts_by_role = {};
  for (const HostInfo& host : infos) {
    const HtvRlRole role = ClassifyHostRole(host, placement);
    if (!result.host_roles.try_emplace(host.hostname, role).second) {
      continue;
    }
    result.host_index_in_role.emplace(
        host.hostname, num_hosts_by_role[static_cast<size_t>(role)]++);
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
  if (!has_stage_host && !has_tpu_roles) {
    return HtvRlStructure();
  }

  for (size_t i = 0; i < kNumRlRoles; ++i) {
    if (num_hosts_by_role[i] > 0) {
      result.role_order.push_back(static_cast<HtvRlRole>(i));
    }
  }
  return result;
}

}  // namespace htv
}  // namespace xprof
