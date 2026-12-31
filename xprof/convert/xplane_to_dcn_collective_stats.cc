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
#include <optional>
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
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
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

// Returns true if `hostname` stands for all hosts or for no host.
bool IsReservedHostname(absl::string_view hostname) {
  return hostname == kNoHostIdentifier || hostname == kAllHostsIdentifier;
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

absl::StatusOr<bool> GetDcnCollectiveStatsFromMultiXSpaceAndSaveToFile(
    const SessionSnapshot& session_snapshot) {
  for (size_t idx = 0; idx < session_snapshot.XSpaceSize(); ++idx) {
    const std::string hostname = session_snapshot.GetHostname(idx);
    if (!IsSafeOrHostlessHostname(session_snapshot, hostname) ||
        IsReservedHostname(hostname)) {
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
    const std::optional<Topology> topology = GetSystemTopology(*xspace);
    const Topology* topology_ptr = topology.has_value() ? &*topology : nullptr;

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
  if (const XPlane* xplane = tsl::profiler::FindPlaneWithName(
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

bool HasCachedDcnSlackAnalysis(const SessionSnapshot& session_snapshot) {
  if (!session_snapshot.HasAccessibleRunDir()) return false;
  const absl::StatusOr<std::pair<bool, std::string>> has_cache_file =
      HasDcnCollectiveStatsCacheFile(session_snapshot);
  // An empty path stands for the NO_HOST file, which is written when no host
  // has dcn collective stats.
  return has_cache_file.ok() && has_cache_file->first &&
         !has_cache_file->second.empty();
}

std::optional<DcnSlackAnalysis> ReadCachedDcnSlackAnalysis(
    const SessionSnapshot& session_snapshot, absl::string_view hostname) {
  if (!session_snapshot.HasAccessibleRunDir() ||
      !IsSafeOrHostlessHostname(session_snapshot, hostname) ||
      IsReservedHostname(hostname) || !session_snapshot.HasHost(hostname)) {
    return std::nullopt;
  }
  DcnSlackAnalysis dcn_slack_analysis;
  if (!ReadBinaryProto(session_snapshot, StoredDataType::DCN_COLLECTIVE_STATS,
                       hostname, &dcn_slack_analysis)
           .ok()) {
    return std::nullopt;
  }
  return dcn_slack_analysis;
}

}  // namespace profiler
}  // namespace tensorflow
