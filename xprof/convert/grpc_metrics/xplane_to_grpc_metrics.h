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

#ifndef XPROF_CONVERT_GRPC_METRICS_XPLANE_TO_GRPC_METRICS_H_
#define XPROF_CONVERT_GRPC_METRICS_XPLANE_TO_GRPC_METRICS_H_

#include <cstddef>
#include <string>

#include "absl/status/statusor.h"
#include "xprof/convert/repository.h"

namespace xprof::grpc_metrics {

// Maximum cumulative per-host serialized proto bytes (before merge) and final
// serialized JSON response bytes (256 MiB) enforced independently by
// ConvertMultiXSpacesToGrpcMetricsJson. This bounds response payload size
// rather than peak server process memory (RSS).
inline constexpr size_t kMaxGrpcMetricsResponseBytes = 256u * 1024u * 1024u;

// Checks whether adding `host_bytes` to `total_host_bytes` exceeds
// `max_response_bytes` using overflow-safe arithmetic. Returns the new
// cumulative byte total on success, or RESOURCE_EXHAUSTED otherwise.
absl::StatusOr<size_t> CheckHostPayloadBudget(size_t total_host_bytes,
                                              size_t host_bytes,
                                              size_t max_response_bytes);

// Builds the JSON of the DCN Analyzer tool (grpc_metrics) for a session: reads
// the XSpace of each host, finishes each host, merges the hosts and prints the
// result. A host whose XSpace cannot be read is skipped. Returns
// RESOURCE_EXHAUSTED if the payload exceeds kMaxGrpcMetricsResponseBytes.
absl::StatusOr<std::string> ConvertMultiXSpacesToGrpcMetricsJson(
    const tensorflow::profiler::SessionSnapshot& session_snapshot);

// Same as ConvertMultiXSpacesToGrpcMetricsJson with an explicit payload size
// cap in bytes (exposed for unit testing).
absl::StatusOr<std::string> ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(
    const tensorflow::profiler::SessionSnapshot& session_snapshot,
    size_t max_response_bytes);

}  // namespace xprof::grpc_metrics

#endif  // XPROF_CONVERT_GRPC_METRICS_XPLANE_TO_GRPC_METRICS_H_
