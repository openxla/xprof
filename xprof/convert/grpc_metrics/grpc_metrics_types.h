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

#ifndef XPROF_CONVERT_GRPC_METRICS_GRPC_METRICS_TYPES_H_
#define XPROF_CONVERT_GRPC_METRICS_GRPC_METRICS_TYPES_H_

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"

namespace xprof::grpc_metrics {

// Maximum number of stragglers kept for one host.
inline constexpr int kMaxLocalStragglers = 100000;

// Summary timing and endpoint metadata for a single MegaScale/gRPC flow.
struct FlowInfo {
  // Unique flow identifier (gRPC flow ID or MegaScale chunk ID).
  std::string flow_id;
  // Flow start timestamp in picoseconds (profiler clock).
  int64_t start_ps;
  // Flow duration in picoseconds.
  int64_t duration_ps;
  // TPU VM / host name where this flow was observed.
  std::string host_name;
  // Qualified endpoint identifier ("<host>_<endpoint_id>"), empty if unknown.
  std::string endpoint_id;
};

// A single extracted time-series sample before serialization to protobuf.
struct PendingPoint {
  // Timestamp in seconds relative to the host's earliest observed event.
  double timestamp_rel_sec;
  // Metric value (units match the corresponding GrpcMetricsDatabase series).
  double value;
  // TPU VM / host name.
  std::string host_name;
  // Qualified endpoint identifier ("<host>_<endpoint_id>"), empty for host-wide
  // series.
  std::string endpoint_id;
};

// Kernel TCP write-lifecycle event metadata used to compute TCP write latency.
struct TcpMetrics {
  // Kernel epoch timestamp in nanoseconds (from wire key "fathom_timestamp"),
  // unset if unavailable.
  std::optional<int64_t> kernel_timestamp_ns;
  // Profiler event timestamp in picoseconds.
  int64_t timestamp_ps;
  // Normalized lifecycle stage: "SENDMSG", "SCHEDULED", "SENT", "ACKED", or
  // "CLOSED".
  std::string type;
  // Qualified endpoint identifier ("<host>_<endpoint_id>").
  std::string endpoint_id;
  // Flow IDs associated with this TCP write event.
  std::vector<std::string> flow_ids;
  // Write byte offset from the start of the write: last byte sent (SENDMSG) or
  // acknowledged (ACKED), in bytes.
  std::optional<int64_t> write_byte_offset;
};

// gRPC application-level call latency and status extracted from call metrics.
struct GrpcCallStats {
  // Client-side call latency in milliseconds (unset if absent or non-finite).
  std::optional<double> client_latency_ms;
  // Server-side call latency in milliseconds (unset if absent or non-finite).
  std::optional<double> server_latency_ms;
  // Estimated client call start timestamp in picoseconds (-1 if unknown).
  int64_t client_start_ps = -1;
  // gRPC status code (-1 if absent or unparseable).
  int status = -1;
};

// Computes `a - b` into `*out` using standard C++ overflow checks. Returns true
// on success and false if the signed 64-bit difference would overflow.
inline bool CheckedSubInt64(int64_t a, int64_t b, int64_t* out) {
  if ((b > 0 && a < std::numeric_limits<int64_t>::min() + b) ||
      (b < 0 && a > std::numeric_limits<int64_t>::max() + b)) {
    return false;
  }
  *out = a - b;
  return true;
}

// Computes `a + b` into `*out` using standard C++ overflow checks. Returns true
// on success and false if the signed 64-bit sum would overflow.
inline bool CheckedAddInt64(int64_t a, int64_t b, int64_t* out) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    return false;
  }
  *out = a + b;
  return true;
}

// Computes `a - b` as double without signed overflow UB, preserving full
// 64-bit integer precision when the difference fits in int64_t.
inline double SafeDiffToDouble(int64_t a, int64_t b) {
  int64_t diff = 0;
  if (CheckedSubInt64(a, b, &diff)) {
    return static_cast<double>(diff);
  }
  return static_cast<double>(a) - static_cast<double>(b);
}

// Converts `value` to int64_t without UB: values out of range saturate, and
// NaN and Inf give std::nullopt.
inline std::optional<int64_t> SaturatingDoubleToInt64(double value) {
  if (!std::isfinite(value)) return std::nullopt;
  // -2^63, and the largest double below 2^63. Both are exact in int64_t.
  constexpr double kMinInt64 = -9223372036854775808.0;
  constexpr double kMaxInt64 = 9223372036854774784.0;
  if (value < kMinInt64) return std::numeric_limits<int64_t>::min();
  if (value > kMaxInt64) return std::numeric_limits<int64_t>::max();
  return static_cast<int64_t>(value);
}

// Cross-host summary values returned by DatabasePopulator::Populate.
struct GrpcMetricsParseResults {
  // TPU VM / host name that produced these results.
  std::string host_name;
  // Total DCN network stall duration across collectives on this host (ms).
  double total_network_stall_ms = 0.0;
  // Total DCN compute overlap (slack) duration across collectives (ms).
  double total_compute_overlap_ms = 0.0;
  // Map from flow_id to server-side gRPC latency (ms) observed on this host.
  absl::flat_hash_map<std::string, double> server_latencies;
  // Count of malformed, non-object, or overly nested JSON trace events
  // skipped on this host.
  int64_t rejected_json_events = 0;
};

}  // namespace xprof::grpc_metrics

#endif  // XPROF_CONVERT_GRPC_METRICS_GRPC_METRICS_TYPES_H_
