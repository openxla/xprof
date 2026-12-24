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

#ifndef XPROF_CONVERT_GRPC_METRICS_XSPACE_EXTRACTOR_H_
#define XPROF_CONVERT_GRPC_METRICS_XSPACE_EXTRACTOR_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace xprof::grpc_metrics {

// Name of the XPlane that holds the MegaScale (DCN) trace events.
inline constexpr absl::string_view kMegascaleTracePlaneName =
    "/device:CUSTOM:Megascale Trace";

// Number of log-spaced latency histogram bins between 100 ns and 1 hour.
inline constexpr int kLatencyBins = 512;

// Returns the latency (ms) at which histogram bin `bin` ends.
double LatencyBinUpperMs(int bin);

// Categories of /host:CPU events recognized by the DCN Analyzer.
enum class GrpcEventKind {
  kSendRpc,
  kSendRpcDone,
  kEndpointWrite,
  kClientCall,
  kServerCall,
  kSystemConfig,
};

// Classifies an XEvent metadata name into its DCN Analyzer event category, or
// returns std::nullopt if the event is unrelated.
std::optional<GrpcEventKind> ClassifyGrpcMetricsEvent(
    absl::string_view event_name);

// Structured fields parsed from a MegaScale SendRpc transfer key.
struct DcnTransferDetails {
  std::string dcn_source_device_id;
  std::string dcn_destination_device_id;
  std::string dcn_launch_id;
  std::string dcn_loop_index;
  std::string dcn_chunk_index;
  std::string dcn_shard_range;
  std::string dcn_collective_label;
  std::string raw_transfer_key;
};

// Intermediate per-host data extracted from an XSpace before populating
// GrpcMetricsDatabase.
struct RawMetricsData {
  // TPU VM / host name for this XSpace.
  std::string host_name;
  // Map from flow_id to {start_timestamp_ps, host_name} from SendRpc events.
  absl::flat_hash_map<std::string, std::pair<int64_t, std::string>>
      flow_start_times;
  // Map from flow_id to end_timestamp_ps from SendRpcDone events.
  absl::flat_hash_map<std::string, int64_t> flow_end_times;
  // Map from flow_id to qualified endpoint_id ("<host>_<endpoint_id>").
  absl::flat_hash_map<std::string, std::string> flow_to_endpoint;
  // Map from qualified endpoint_id to kernel TCP write-lifecycle events.
  absl::flat_hash_map<std::string, std::vector<TcpMetrics>>
      endpoint_tcp_metrics;
  // Map from flow_id to gRPC client/server call latency and status.
  absl::flat_hash_map<std::string, GrpcCallStats> flow_grpc_stats;
  // Map from series name (e.g. "tcp_min_rtt") to extracted time-series points.
  absl::flat_hash_map<std::string, std::vector<PendingPoint>> points_by_series;
  // Per-collective DCN slack summaries computed from the MegaScale trace plane.
  std::vector<tensorflow::profiler::DcnSlackSummary> dcn_slack_summaries;
  // Map from flow_id to collective rendezvous name.
  absl::flat_hash_map<std::string, std::string> flow_to_rendezvous;
  // Map from flow_id to parsed MegaScale transfer key fields.
  absl::flat_hash_map<std::string, DcnTransferDetails> flow_to_dcn_details;
  // MegaScale payload size of each chunk (SendRpc `buffer_size`), in bytes.
  absl::flat_hash_map<std::string, int64_t> flow_buffer_sizes;
  // Number of RPCs by payload size in bytes (SendRpc `buffer_size`). Only first
  // attempts are counted, so each RPC is counted once even if retried/hedged.
  absl::flat_hash_map<int64_t, int64_t> rpc_size_counts;
  // Latencies of H2D DMAs, D2H DMAs, and network transfers from the MegaScale
  // trace, one histogram per kind.
  std::vector<xprof::LatencyDistribution> latency_distributions;

  // Baseline `data_sent` in bits at first SENDMSG per qualified endpoint_id.
  absl::flat_hash_map<std::string, double> endpoint_constant_offsets;

  // Earliest and latest profiler timestamps (in picoseconds) among matched
  // gRPC/MegaScale events on this host.
  int64_t min_timestamp_ps = std::numeric_limits<int64_t>::max();
  int64_t max_timestamp_ps = std::numeric_limits<int64_t>::min();

  // Aggregate DCN stall and compute-overlap durations (in ms).
  double total_network_stall_ms = 0.0;
  double total_compute_overlap_ms = 0.0;

  // Serialized JSON of filtered trace events (TCP, gRPC call metrics, and
  // host system config).
  std::vector<std::string> trace_events_json;

  // Count of malformed, non-object, or overly nested JSON trace events
  // skipped on this host.
  int64_t rejected_json_events = 0;
};

// Extracts raw MegaScale, gRPC, TCP, and system-configuration metrics from a
// single host's XSpace.
class XSpaceExtractor {
 public:
  // Parses `xspace` for `host_name` and returns the extracted RawMetricsData.
  // `topology` may be null if unavailable; `is_megacore` selects megacore DCN
  // slack analysis when a MegaScale Trace plane is present. When
  // `precomputed_dcn_slack` is non-null, reuses it instead of recomputing DCN
  // slack analysis from `xspace`.
  RawMetricsData Extract(
      const tensorflow::profiler::XSpace& xspace, absl::string_view host_name,
      const tensorflow::profiler::Topology* topology, bool is_megacore,
      const tensorflow::profiler::DcnSlackAnalysis* precomputed_dcn_slack =
          nullptr);

 private:
  using EventKindMap = absl::flat_hash_map<int64_t, GrpcEventKind>;

  struct StatMetadataIds {
    absl::flat_hash_set<int64_t> flow_stat_ids;
    absl::flat_hash_set<int64_t> key_stat_ids;
    absl::flat_hash_set<int64_t> event_args_stat_ids;
    absl::flat_hash_set<int64_t> trace_args_stat_ids;
    absl::flat_hash_set<int64_t> args_stat_ids;
    absl::flat_hash_set<int64_t> buffer_size_stat_ids;
    absl::flat_hash_set<int64_t> attempt_stat_ids;
  };

  void AppendDcnSlackSummaries(
      const tensorflow::profiler::DcnSlackAnalysis& dcn_slack_analysis);
  void ParseDcnSlack(const tensorflow::profiler::XSpace& xspace,
                     const tensorflow::profiler::Topology* topology,
                     bool is_megacore);

  void ProcessMegascaleLatencies(const tensorflow::profiler::XSpace& xspace,
                                 absl::string_view host_name);

  EventKindMap ResolveMetadataIds(const tensorflow::profiler::XPlane* plane);

  StatMetadataIds ResolveStatMetadataIds(
      const tensorflow::profiler::XPlane* plane);

  void CalculateTimestampBounds(
      const tsl::profiler::XPlaneVisitor& plane_visitor,
      const EventKindMap& event_kinds);

  void ProcessSendRpcEvent(const tsl::profiler::XEventVisitor& event,
                           const StatMetadataIds& stat_ids,
                           absl::string_view host_name);

  void ProcessSendRpcDoneEvent(
      const tsl::profiler::XEventVisitor& event,
      const absl::flat_hash_set<int64_t>& flow_stat_ids);

  void ProcessJsonEvent(const tsl::profiler::XEventVisitor& event,
                        GrpcEventKind kind, const StatMetadataIds& stat_ids,
                        absl::string_view host_name);

  double ComputeRelativeByteOffset(
      absl::string_view qualified_endpoint_id,
      absl::string_view normalized_type, std::optional<double> data_sent,
      std::optional<int64_t> write_byte_offset,
      std::optional<double> fallback_byte_offset);

  RawMetricsData data_;
};

// Returns true if the host plane of `xspace` has any of the gRPC or TCP flow
// events that XSpaceExtractor reads, so that the DCN Analyzer has data to
// show.
bool HasGrpcMetricsEvents(const tensorflow::profiler::XSpace& xspace);

}  // namespace xprof::grpc_metrics

#endif  // XPROF_CONVERT_GRPC_METRICS_XSPACE_EXTRACTOR_H_
