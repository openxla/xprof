/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xprof/convert/grpc_metrics/xplane_to_grpc_metrics.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_utils.h"
#include "xprof/convert/grpc_metrics/xspace_extractor.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/xplane_to_dcn_collective_stats.h"
#include "xprof/convert/xspace_to_dcn_slack_analysis.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace xprof::grpc_metrics {

namespace {

using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::Topology;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;

// Formats the byte limit with an explicit "256 MiB" label for the default cap.
std::string FormatPayloadLimit(size_t max_bytes) {
  if (max_bytes == kMaxGrpcMetricsResponseBytes) {
    return absl::StrCat(max_bytes, " bytes (256 MiB)");
  }
  return absl::StrCat(max_bytes, " bytes");
}

// Builds a sanitized RESOURCE_EXHAUSTED status when cumulative per-host proto
// bytes exceed `max_bytes`.
absl::Status HostProtoBudgetExceededError(size_t projected_bytes,
                                          size_t max_bytes, bool saturated) {
  return absl::ResourceExhaustedError(absl::StrCat(
      "DCN Analyzer payload exceeds the ", FormatPayloadLimit(max_bytes),
      " limit (at least ", projected_bytes,
      saturated ? "+ bytes of host data" : " bytes of host data",
      "). Capture a shorter profile window or fewer hosts."));
}

// Builds a sanitized RESOURCE_EXHAUSTED status when final serialized JSON
// exceeds `max_bytes`.
absl::Status SerializedJsonBudgetExceededError(size_t actual_bytes,
                                               size_t max_bytes) {
  return absl::ResourceExhaustedError(absl::StrCat(
      "DCN Analyzer serialized JSON payload exceeds the ",
      FormatPayloadLimit(max_bytes), " limit (", actual_bytes,
      " bytes). Capture a shorter profile window or fewer hosts."));
}

// Returns true if `xspace` has events in the MegaScale trace plane. Only then
// does the cached slack analysis of a host equal the one that the extractor
// computes. The cache writer also looks at other planes, so it caches slack for
// hosts without this plane (the extractor reports none), and no slack for hosts
// whose plane is empty (the extractor still analyzes the device plane).
bool HasMegascaleTraceEvents(const XSpace& xspace) {
  const XPlane* plane =
      tsl::profiler::FindPlaneWithName(xspace, kMegascaleTracePlaneName);
  return plane != nullptr &&
         absl::c_any_of(plane->lines(), [](const XLine& line) {
           return !line.events().empty();
         });
}

}  // namespace

absl::StatusOr<size_t> CheckHostPayloadBudget(size_t total_host_bytes,
                                              size_t host_bytes,
                                              size_t max_response_bytes) {
  if (host_bytes > std::numeric_limits<size_t>::max() - total_host_bytes) {
    return HostProtoBudgetExceededError(std::numeric_limits<size_t>::max(),
                                        max_response_bytes,
                                        /*saturated=*/true);
  }
  const size_t projected_bytes = total_host_bytes + host_bytes;
  if (projected_bytes > max_response_bytes) {
    return HostProtoBudgetExceededError(projected_bytes, max_response_bytes,
                                        /*saturated=*/false);
  }
  return projected_bytes;
}

absl::StatusOr<std::string> ConvertMultiXSpacesToGrpcMetricsJson(
    const SessionSnapshot& session_snapshot) {
  return ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(
      session_snapshot, kMaxGrpcMetricsResponseBytes);
}

absl::StatusOr<std::string> ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(
    const SessionSnapshot& session_snapshot, size_t max_response_bytes) {
  // Check once whether DCN collective stats were already cached on disk.
  // Never trigger a full multi-host cache build here (which would re-read all
  // XSpaces or retry O(N^2) times when a host is unreadable).
  const bool has_dcn_cache =
      tensorflow::profiler::HasCachedDcnSlackAnalysis(session_snapshot);

  xprof::GrpcMetricsDatabase merged_db;
  size_t total_host_bytes = 0;
  size_t hosts_read = 0;
  absl::Status last_error;
  for (size_t host_index = 0; host_index < session_snapshot.XSpaceSize();
       ++host_index) {
    const std::string host_name = session_snapshot.GetHostname(host_index);
    google::protobuf::Arena arena;
    const absl::StatusOr<XSpace*> xspace =
        tensorflow::profiler::GetSanitizedXSpace(session_snapshot, host_index,
                                                 &arena);
    if (!xspace.ok()) {
      // A host that cannot be read is skipped and surfaced via `warnings`
      // instead of failing the entire tool (unless no host can be read).
      LOG(WARNING) << "Skipping host " << host_name
                   << " in the DCN Analyzer: " << xspace.status();
      merged_db.add_warnings(absl::StrCat(
          "Skipped host ", host_name, ": ", xspace.status().message()));
      last_error = xspace.status();
      continue;
    }
    ++hosts_read;

    // Reuse the cached DCN slack of this host if it is what the extractor would
    // compute, and skip the topology and megacore lookups then.
    std::optional<tensorflow::profiler::DcnSlackAnalysis> cached_dcn_slack;
    if (has_dcn_cache && HasMegascaleTraceEvents(**xspace)) {
      cached_dcn_slack = tensorflow::profiler::ReadCachedDcnSlackAnalysis(
          session_snapshot, host_name);
    }
    const tensorflow::profiler::DcnSlackAnalysis* const precomputed_dcn_slack =
        cached_dcn_slack.has_value() ? &*cached_dcn_slack : nullptr;

    // Per-host step: parse the events, then finish the host's database.
    std::optional<Topology> topology;
    bool is_megacore = false;
    if (precomputed_dcn_slack == nullptr) {
      topology = tensorflow::profiler::GetSystemTopology(**xspace);
      is_megacore = tensorflow::profiler::UsesOneLogicalDevicePerChip(
          **xspace, topology.has_value() ? &*topology : nullptr);
    }
    xprof::GrpcMetricsDatabase host_db;
    GrpcMetricsParseResults results = ProcessXSpaceToGrpcMetrics(
        **xspace, host_name, topology.has_value() ? &*topology : nullptr,
        is_megacore, &host_db, precomputed_dcn_slack);
    FinalizeHostGrpcMetrics(std::move(results), &host_db);

    // Track cumulative serialized proto bytes in O(H) time so oversized
    // multi-host sessions fail fast before merging all hosts.
    const size_t host_bytes = host_db.ByteSizeLong();
    const absl::StatusOr<size_t> next_total_bytes = CheckHostPayloadBudget(
        total_host_bytes, host_bytes, max_response_bytes);
    if (!next_total_bytes.ok()) return next_total_bytes.status();
    total_host_bytes = *next_total_bytes;
    MergeHostGrpcMetrics(std::move(host_db), &merged_db);
  }

  if (session_snapshot.XSpaceSize() > 0 && hosts_read == 0) {
    return last_error;
  }

  // Cross-host step, then the JSON that the page reads.
  FinalizeMergedGrpcMetrics(&merged_db);
  std::string json;
  TF_RETURN_IF_ERROR(ConvertGrpcMetricsToJson(merged_db, &json));
  if (json.size() > max_response_bytes) {
    return SerializedJsonBudgetExceededError(json.size(), max_response_bytes);
  }
  return json;
}

}  // namespace xprof::grpc_metrics
