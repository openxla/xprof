/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xprof/convert/xplane_to_dcn_collective_stats.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/tpu_xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/dcn_slack_analysis_combiner.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xspace_to_dcn_slack_analysis.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace tensorflow {
namespace profiler {

namespace {

absl::StatusOr<std::pair<bool, std::string>> HasDcnCollectiveStatsCacheFile(
    const SessionSnapshot& session_snapshot) {
  absl::StatusOr<std::pair<bool, std::string>> has_cache_file =
      session_snapshot.HasCacheFile(StoredDataType::DCN_COLLECTIVE_STATS);
  if (!has_cache_file.ok()) {
    return xprof::SanitizeFilesystemStatus(
        has_cache_file.status(), "DCN collective stats directory not found.",
        "Failed to list DCN collective stats directory.");
  }
  return has_cache_file;
}

// Returns true if `hostname` is a safe single filename component, or `""` when
// `session_snapshot` explicitly contains a hostless XSpace entry (for example,
// `.xplane.pb`).
bool IsSafeOrHostlessHostname(const SessionSnapshot& session_snapshot,
                              absl::string_view hostname) {
  return xprof::IsSafeFilenameComponent(hostname) ||
         (hostname.empty() && session_snapshot.HasHost(""));
}

absl::Status WriteDcnCollectiveStatsProto(
    const SessionSnapshot& session_snapshot, absl::string_view hostname,
    const DcnSlackAnalysis& dcn_slack_analysis) {
  if (!IsSafeOrHostlessHostname(session_snapshot, hostname)) {
    return absl::InvalidArgumentError("Invalid hostname.");
  }
  return xprof::SanitizeFilesystemStatus(
      WriteBinaryProto(session_snapshot, StoredDataType::DCN_COLLECTIVE_STATS,
                       hostname, dcn_slack_analysis),
      "Failed to write DCN collective stats file.");
}

// Returns whether MegaScale per-slice device IDs map 1:1 to global chip IDs
// (DcnTracker's `is_megacore=true` mode) rather than 2 logical TensorCores per
// chip (`2 * global_chip_id + core`). Both dual-TC megacore chips (e.g., TPU
// v4/v5p in megacore mode) and single-TC chips (e.g., TPU v5e/v6e) use 1:1
// chip-ID numbering, yet TPU v4/v5p captures emit one `/device:TPU:<ordinal>`
// plane per physical TensorCore (`2 * chips_per_host` planes) even in megacore
// mode, so physical plane count alone cannot distinguish megacore from
// split-core dual-TC runs.
//
// First returns `true` whenever `num_tensor_core_planes != 2 * chips_per_host`
// (including single-TC chips, partial captures, and non-positive bounds). When
// the plane count matches `2 * chips_per_host`, inspects TensorCore plane stats
// via a plain `XPlaneVisitor` (`ForEachStat`, avoiding event/stat type map
// builds):
// - If `StatType::kUsesMegaCore` is present and `true` on any plane, returns
//   `true`. If present and `false` on all planes carrying it, returns `false`.
// - If `StatType::kUsesMegaCore` is absent, returns `true` when any plane sets
//   `StatType::kDevHasMegacore = true` (preserving 1:1 megacore behavior when
//   runtime megacore mode is not recorded) or when neither stat is present;
//   otherwise returns `false` (dual-TC non-megacore chips such as TPU v7x).
//
// Caveats: assumes all chips on the host were profiled (a partial capture with
// fewer than 2 * chips_per_host planes defaults to true), and relies on
// FindTensorCorePlanes over the XSpace returned by GetSanitizedXSpace (which
// only sanitizes filesystem error statuses, not plane contents).
bool UsesOneLogicalDevicePerChip(const XSpace& xspace,
                                 const Topology* topology) {
  if (topology == nullptr) {
    return true;
  }
  const TopologyDimension& bounds = topology->chips_per_host_bounds();
  // Non-positive z is rejected below since rem_yz / bounds.y() >= 1.
  if (bounds.x() <= 0 || bounds.y() <= 0) {
    return true;
  }
  const std::vector<const XPlane*> tensor_core_planes =
      tsl::profiler::FindTensorCorePlanes(xspace);
  const size_t num_tensor_core_planes = tensor_core_planes.size();
  if (num_tensor_core_planes == 0 || num_tensor_core_planes % 2 != 0) {
    return true;
  }
  const int64_t half_planes = static_cast<int64_t>(num_tensor_core_planes / 2);
  if (half_planes % bounds.x() != 0) {
    return true;
  }
  const int64_t rem_yz = half_planes / bounds.x();
  if (rem_yz % bounds.y() != 0 || (rem_yz / bounds.y()) != bounds.z()) {
    return true;
  }

  const absl::string_view uses_megacore_name =
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kUsesMegaCore);
  const absl::string_view dev_has_megacore_name =
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kDevHasMegacore);
  bool saw_uses_megacore = false;
  bool any_uses_megacore = false;
  bool saw_dev_has_megacore = false;
  bool any_dev_has_megacore = false;
  for (const XPlane* plane : tensor_core_planes) {
    const tsl::profiler::XPlaneVisitor visitor(plane);
    visitor.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
      const absl::string_view name = stat.Name();
      if (name == uses_megacore_name) {
        saw_uses_megacore = true;
        if (stat.BoolValue()) {
          any_uses_megacore = true;
        }
      } else if (name == dev_has_megacore_name) {
        saw_dev_has_megacore = true;
        if (stat.BoolValue()) {
          any_dev_has_megacore = true;
        }
      }
    });
    if (any_uses_megacore) {
      return true;
    }
  }
  return !saw_uses_megacore && (!saw_dev_has_megacore || any_dev_has_megacore);
}

absl::StatusOr<bool> GetDcnCollectiveStatsFromMultiXSpaceAndSaveToFile(
    const SessionSnapshot& session_snapshot) {
  for (size_t idx = 0; idx < session_snapshot.XSpaceSize(); ++idx) {
    const std::string hostname = session_snapshot.GetHostname(idx);
    if (!IsSafeOrHostlessHostname(session_snapshot, hostname) ||
        hostname == kNoHostIdentifier || hostname == kAllHostsIdentifier) {
      return absl::InvalidArgumentError("Invalid hostname.");
    }
  }
  DcnSlackAnalysisCombiner combiner;
  bool has_any_dcn_stats = false;
  std::vector<std::string> empty_hosts;
  for (int idx = 0; idx < session_snapshot.XSpaceSize(); idx++) {
    std::string hostname = session_snapshot.GetHostname(idx);
    google::protobuf::Arena arena;
    TF_ASSIGN_OR_RETURN(XSpace * xspace,
                        GetSanitizedXSpace(session_snapshot, idx, &arena));

    if (!HasDcnCollectiveStatsInXSpace(*xspace)) {
      empty_hosts.push_back(std::move(hostname));
      continue;
    }
    has_any_dcn_stats = true;

    const XPlane* dcn_host_plane = tsl::profiler::FindPlaneWithName(
        *xspace, "/device:CUSTOM:Megascale Trace");
    Topology topology;
    const Topology* topology_ptr = nullptr;
    if (const XPlane* task_env = tsl::profiler::FindPlaneWithName(
            *xspace, tsl::profiler::kTaskEnvPlaneName);
        task_env != nullptr) {
      tsl::profiler::XPlaneVisitor task_env_visitor(task_env);
      task_env_visitor.ForEachStat(
          [&](const tsl::profiler::XStatVisitor& stat) {
            if (stat.Name() == "system_topology") {
              Topology parsed_topology;
              if (parsed_topology.ParseFromString(stat.BytesValue())) {
                topology = std::move(parsed_topology);
                topology_ptr = &topology;
              } else {
                topology_ptr = nullptr;
              }
            }
          });
    }

    DcnSlackAnalysis dcnSlackAnalysis = ConvertXSpaceToDcnSlackAnalysis(
        *xspace, dcn_host_plane, topology_ptr,
        UsesOneLogicalDevicePerChip(*xspace, topology_ptr));

    TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(session_snapshot, hostname,
                                                    dcnSlackAnalysis));

    combiner.Combine(dcnSlackAnalysis);
  }

  if (!has_any_dcn_stats) {
    DcnSlackAnalysis empty_analysis;
    TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(
        session_snapshot, kNoHostIdentifier, empty_analysis));
    return false;
  }

  DcnSlackAnalysis empty_analysis;
  for (const std::string& hostname : empty_hosts) {
    TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(session_snapshot, hostname,
                                                    empty_analysis));
  }

  DcnSlackAnalysis dcnSlackAnalysis = combiner.Finalize();
  TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(
      session_snapshot, kAllHostsIdentifier, dcnSlackAnalysis));

  // Best-effort removal of any stale NO_HOST sentinel (e.g. written by a
  // concurrent older replica during a rolling rollout).
  if (absl::StatusOr<std::string> no_host_path = GetHostDataFilePath(
          session_snapshot, StoredDataType::DCN_COLLECTIVE_STATS,
          kNoHostIdentifier);
      no_host_path.ok() &&
      tsl::Env::Default()->FileExists(*no_host_path).ok()) {
    absl::Status delete_status = tsl::Env::Default()->DeleteFile(*no_host_path);
    if (!delete_status.ok() && !absl::IsNotFound(delete_status)) {
      LOG(WARNING) << "Failed to delete stale NO_HOST DCN collective stats "
                      "cache file: "
                   << delete_status;
    }
  }

  // The profile has dcn collective stats.
  return true;
}

}  // namespace

bool HasDcnCollectiveStatsInXSpace(const XSpace& xspace) {
  for (const XPlane& plane : xspace.planes()) {
    if (absl::StrContains(plane.name(), "Megascale") &&
        absl::c_any_of(plane.lines(), [](const XLine& line) {
          return !line.events().empty();
        })) {
      return true;
    }
  }
  if (const tsl::profiler::XPlane* xplane = tsl::profiler::FindPlaneWithName(
          xspace, tsl::profiler::kHostThreadsPlaneName);
      xplane != nullptr) {
    for (const auto& [_, metadata] : xplane->event_metadata()) {
      if (absl::StartsWith(metadata.name(), "MegaScale:")) {
        return true;
      }
    }
  }
  return false;
}

absl::StatusOr<bool> HasDcnCollectiveStatsInMultiXSpace(
    const SessionSnapshot& session_snapshot) {
  std::pair<bool, std::string> hasCacheFile;
  TF_ASSIGN_OR_RETURN(hasCacheFile,
                      HasDcnCollectiveStatsCacheFile(session_snapshot));

  // Cache file not present, check if trace contains dcn collective stats.
  if (!hasCacheFile.first) {
    for (int idx = 0; idx < session_snapshot.XSpaceSize(); idx++) {
      [[maybe_unused]] std::string hostname = session_snapshot.GetHostname(idx);
      google::protobuf::Arena arena;
      TF_ASSIGN_OR_RETURN(XSpace * xspace,
                          GetSanitizedXSpace(session_snapshot, idx, &arena));

      if (HasDcnCollectiveStatsInXSpace(*xspace)) {
        return true;
      }
    }
    return false;
  }

  if (hasCacheFile.second.empty()) {
    // If the profiler finds a file NO_HOST.dcn_collective_stats.pb, this means
    // dcn collective stats are not present in the profile.
    return false;
  } else {
    // If the profiler finds a file ALL_HOSTS.dcn_collective_stats.pb, this
    // means dcn collective stats are present in the profile.
    return true;
  }
}

absl::StatusOr<bool> ConvertMultiXSpaceToDcnCollectiveStats(
    const SessionSnapshot& session_snapshot) {
  std::pair<bool, std::string> hasCacheFile;
  TF_ASSIGN_OR_RETURN(hasCacheFile,
                      HasDcnCollectiveStatsCacheFile(session_snapshot));

  // Cache file not present, generate dcn collective stats.
  if (!hasCacheFile.first) {
    return GetDcnCollectiveStatsFromMultiXSpaceAndSaveToFile(session_snapshot);
  }

  if (hasCacheFile.second.empty()) {
    // If the profiler finds a file NO_HOST.dcn_collective_stats.pb, this means
    // dcn collective stats are not present in the profile.
    return false;
  } else {
    // If the profiler finds a file ALL_HOSTS.dcn_collective_stats.pb, this
    // means dcn collective stats are present in the profile.
    return true;
  }
}

absl::StatusOr<DcnSlackAnalysis> GetDcnSlackAnalysisByHostName(
    const SessionSnapshot& session_snapshot, const std::string hostname) {
  if (!IsSafeOrHostlessHostname(session_snapshot, hostname) ||
      (hostname != kAllHostsIdentifier &&
       !session_snapshot.HasHost(hostname))) {
    return absl::InvalidArgumentError("Invalid hostname.");
  }
  TF_ASSIGN_OR_RETURN(bool has_dcn_collective_stats,
                      ConvertMultiXSpaceToDcnCollectiveStats(session_snapshot));

  DcnSlackAnalysis dcn_slack_analysis;
  if (has_dcn_collective_stats) {
    absl::Status status =
        ReadBinaryProto(session_snapshot, StoredDataType::DCN_COLLECTIVE_STATS,
                        hostname, &dcn_slack_analysis);
    if (!status.ok()) {
      return xprof::SanitizeFilesystemStatus(
          status,
          absl::StrCat("DCN collective stats for host ", hostname,
                       " not found."),
          absl::StrCat("Failed to read DCN collective stats for host ",
                       hostname, "."));
    }
  }

  return dcn_slack_analysis;
}

}  // namespace profiler
}  // namespace tensorflow
