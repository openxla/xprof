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

#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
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

// Allows safe non-empty filename components and empty hostnames when the
// session snapshot contains a hostless XPlane file.
bool IsSafeOrHostlessHostname(const SessionSnapshot& session_snapshot,
                              absl::string_view hostname) {
  return (hostname.empty() && session_snapshot.HasHost("")) ||
         xprof::IsSafeFilenameComponent(hostname);
}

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

absl::Status WriteDcnCollectiveStatsProto(
    const SessionSnapshot& session_snapshot, absl::string_view hostname,
    const DcnSlackAnalysis& dcn_slack_analysis) {
  return xprof::SanitizeFilesystemStatus(
      WriteBinaryProto(session_snapshot, StoredDataType::DCN_COLLECTIVE_STATS,
                       hostname, dcn_slack_analysis),
      "Failed to write DCN collective stats file.");
}

absl::StatusOr<bool> GetDcnCollectiveStatsFromMultiXSpaceAndSaveToFile(
    const SessionSnapshot& session_snapshot) {
  DcnSlackAnalysisCombiner combiner;
  for (int idx = 0; idx < session_snapshot.XSpaceSize(); idx++) {
    std::string hostname = session_snapshot.GetHostname(idx);
    google::protobuf::Arena arena;
    TF_ASSIGN_OR_RETURN(XSpace * xspace,
                        GetSanitizedXSpace(session_snapshot, idx, &arena));

    // The profile does not have dcn collective stats.
    if (!HasDcnCollectiveStatsInXSpace(*xspace)) {
      DcnSlackAnalysis dcnSlackAnalysis;
      TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(
          session_snapshot, kNoHostIdentifier, dcnSlackAnalysis));
      return false;
    }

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

    DcnSlackAnalysis dcnSlackAnalysis =
        ConvertXSpaceToDcnSlackAnalysis(*xspace, dcn_host_plane, topology_ptr);

    TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(session_snapshot, hostname,
                                                    dcnSlackAnalysis));

    combiner.Combine(dcnSlackAnalysis);
  }

  DcnSlackAnalysis dcnSlackAnalysis = combiner.Finalize();
  TF_RETURN_IF_ERROR(WriteDcnCollectiveStatsProto(
      session_snapshot, kAllHostsIdentifier, dcnSlackAnalysis));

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
