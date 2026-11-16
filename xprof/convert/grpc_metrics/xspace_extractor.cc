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

#include "xprof/convert/grpc_metrics/xspace_extractor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/time/time.h"
#include "nlohmann/json.hpp"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "xprof/convert/grpc_metrics/json_utils.h"
#include "xprof/convert/grpc_metrics/transfer_key_parser.h"
#include "xprof/convert/xspace_to_dcn_slack_analysis.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace xprof::grpc_metrics {

namespace {

using ::tsl::profiler::FindPlaneWithName;
using ::tsl::profiler::XPlane;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XSpace;

constexpr char kSendRpcEvent[] = "Megascale_gRPC:SendRpc";
constexpr char kSendRpcDoneEvent[] = "Megascale_gRPC:SendRpcDone";
constexpr char kGrpcFlowWriteMetricsTrace[] = "GrpcFlowWriteMetricsTrace";
constexpr char kClientCallMetrics[] = "ClientCallMetrics";
constexpr char kServerCallMetrics[] = "ServerCallMetrics";
constexpr char kSystemConfigEvent[] = "GrpcSystemConfigTrace";

constexpr char kFlowStat[] = "flow";
constexpr char kKeyStat[] = "key";
constexpr char kBufferSizeStat[] = "buffer_size";
constexpr char kAttemptStat[] = "attempt";
constexpr char kEventArgsStat[] = "event_args";
constexpr char kTraceArgsStat[] = "trace_args";
constexpr char kArgsStat[] = "args";

constexpr char kNetworkReceiveAction[] = "NetworkReceive";
constexpr char kHostToDeviceAction[] = "HostToDevice";
constexpr char kDeviceToHostAction[] = "DeviceToHost";
constexpr char kNetworkTransportLatencyStat[] = "network_transport_latency_us";
constexpr char kActionDurationStat[] = "action_duration_ns";
constexpr char kGraphKeyStat[] = "graph_key";
// Graph key of the MegaScale global barriers, which sync the hosts and carry no
// workload data.
constexpr char kGlobalBarrierGraphKey[] = "MegascaleGlobalBarrier";

// Latencies are counted in 512 log-spaced bins between 100 ns and 1 hour
// (well above any real stall, well below ~1.7e12 ms missing-START timestamps).
constexpr double kLatencyBinLoMs = 1e-4;
constexpr double kLatencyBinHiMs = 3.6e6;

inline double BytesToBits(double bytes) { return bytes * 8.0; }

// Returns the bin of a latency (bin 0 for latencies <= 100 ns).
int LatencyBin(double ms) {
  if (ms <= kLatencyBinLoMs) return 0;
  const int bin = static_cast<int>(std::log(ms / kLatencyBinLoMs) /
                                   std::log(kLatencyBinHiMs / kLatencyBinLoMs) *
                                   kLatencyBins);
  return std::min(bin, kLatencyBins - 1);
}

// True for "<action> END" events, and for "<action>" events, which cover the
// whole action.
bool IsActionEnd(absl::string_view name, absl::string_view action) {
  return absl::ConsumePrefix(&name, action) && (name.empty() || name == " END");
}

// True for `name` itself and for "<scope>::<name>". The page matches the names
// of the call metrics events in the same way.
bool IsUnqualifiedOrNamespacedName(absl::string_view event_name,
                                   absl::string_view name) {
  return absl::ConsumeSuffix(&event_name, name) &&
         (event_name.empty() || absl::EndsWith(event_name, "::"));
}

// Removes the fields of `args` whose value is null. NaN and Inf arrive here as
// null, and the page would convert a null number to 0.
void RemoveNullFields(nlohmann::json& args) {
  for (auto it = args.begin(); it != args.end();) {
    if (it->is_null()) {
      it = args.erase(it);
    } else {
      ++it;
    }
  }
}

// Reads typed fields from a validated, bounded JSON object DOM by delegating to
// shared json_utils DOM helpers.
class JsonArgsReader {
 public:
  explicit JsonArgsReader(const nlohmann::json& parsed) : parsed_(parsed) {}

  std::string GetId(absl::string_view key) const {
    return GetIdFromJsonObject(parsed_, key);
  }

  std::optional<double> TryGetNum(absl::string_view key) const {
    return TryGetNumFromJsonObject(parsed_, key);
  }

  std::optional<double> TryGetScaledNum(absl::string_view key,
                                        bool scale_bits) const {
    const std::optional<double> val = TryGetNum(key);
    if (!val.has_value()) return std::nullopt;
    if (!scale_bits) return val;
    const double scaled = BytesToBits(*val);
    return std::isfinite(scaled) ? std::optional<double>(scaled) : std::nullopt;
  }

  std::optional<int64_t> TryGetInt64(absl::string_view key) const {
    return TryGetInt64FromJsonObject(parsed_, key);
  }

  std::string GetTimestampToken(absl::string_view key) const {
    return GetTimestampTokenFromJsonObject(parsed_, key);
  }

 private:
  const nlohmann::json& parsed_;
};

std::string ResolveFlowWriteEndpointId(const JsonArgsReader& args) {
  std::string endpoint_id = args.GetId("endpoint_id");
  if (!endpoint_id.empty()) return endpoint_id;
  const std::string local_addr = args.GetId("local_addr");
  const std::string peer_addr = args.GetId("peer_addr");
  if (!local_addr.empty() && !peer_addr.empty()) {
    return absl::StrCat(local_addr, "-", peer_addr);
  }
  return peer_addr;
}

std::string NormalizeTcpMetadataType(absl::string_view metadata_type) {
  if (absl::StrContains(metadata_type, "SENDMSG") ||
      absl::StrContains(metadata_type, "SEND_MSG")) {
    return "SENDMSG";
  }
  if (absl::StrContains(metadata_type, "SCHEDULED")) return "SCHEDULED";
  if (absl::StrContains(metadata_type, "ACKED")) return "ACKED";
  if (absl::StrContains(metadata_type, "SENT")) return "SENT";
  if (absl::StrContains(metadata_type, "CLOSED")) return "CLOSED";
  return "";
}

std::optional<int64_t> ParseKernelTimestampNs(const JsonArgsReader& args) {
  // Wire key emitted by gRPC's TCP ztrace collector is "fathom_timestamp".
  const std::string timestamp_str = args.GetTimestampToken("fathom_timestamp");
  if (timestamp_str.empty()) return std::nullopt;
  absl::Time time;
  std::string err;
  int64_t nanos = 0;
  if (absl::ParseTime(absl::RFC3339_full, timestamp_str, &time, &err)) {
    return absl::ToUnixNanos(time);
  }
  if (absl::SimpleAtoi(timestamp_str, &nanos)) {
    return nanos;
  }
  return std::nullopt;
}

void RecordTcpSeriesPoints(
    const JsonArgsReader& args, double byte_offset,
    std::optional<double> data_sent, double rel_time_sec,
    absl::string_view host_name, absl::string_view qualified_endpoint_id,
    absl::flat_hash_map<std::string, std::vector<PendingPoint>>&
        points_by_series) {
  auto add_pt = [&](absl::string_view series_name, double value) {
    if (!std::isfinite(value)) return;
    points_by_series[series_name].push_back({rel_time_sec, value,
                                             std::string(host_name),
                                             std::string(qualified_endpoint_id)});
  };
  auto add_opt = [&](absl::string_view series_name, absl::string_view json_key,
                     bool scale_bits = false) {
    if (const std::optional<double> val =
            args.TryGetScaledNum(json_key, scale_bits);
        val.has_value()) {
      add_pt(series_name, *val);
    }
  };

  add_opt("tcp_min_rtt", "min_rtt");
  add_opt("tcp_pacing_rate", "pacing_rate", /*scale_bits=*/true);
  add_opt("tcp_delivery_rate", "delivery_rate", /*scale_bits=*/true);

  // Kernel TCP telemetry reports the slow-start threshold as "snd_ssthresh".
  // TCP_INFINITE_SSTHRESH (INT32_MAX) means it is not set.
  if (const std::optional<double> ssthresh = args.TryGetNum("snd_ssthresh");
      ssthresh.has_value() &&
      *ssthresh < std::numeric_limits<int32_t>::max()) {
    add_pt("tcp_ssthresh", *ssthresh);
  }

  add_opt("tcp_is_delivery_rate_app_limited", "is_delivery_rate_app_limited");
  add_pt("tcp_byte_offset", byte_offset);
  add_opt("tcp_data_notsent", "data_notsent", /*scale_bits=*/true);
  add_opt("tcp_busy_usec", "busy_usec");
  add_opt("tcp_rwnd_limited_usec", "rwnd_limited_usec");
  add_opt("tcp_sndbuf_limited_usec", "sndbuf_limited_usec");
  add_opt("tcp_congestion_window", "congestion_window");
  add_opt("tcp_packet_retx", "packet_retx");
  add_opt("tcp_packet_spurious_retx", "packet_spurious_retx");
  add_opt("tcp_packet_delivered_ce", "packet_delivered_ce");
  add_opt("tcp_reordering", "reordering");
  add_opt("tcp_recurring_retrans", "recurring_retrans");
  add_opt("tcp_packet_sent", "packet_sent");
  add_opt("tcp_packet_delivered", "packet_delivered");
  if (data_sent.has_value()) {
    add_pt("tcp_data_sent", BytesToBits(*data_sent));
  }
}

void RecordClientCallMetrics(const tsl::profiler::XEventVisitor& event,
                             const JsonArgsReader& args, double rel_time_sec,
                             absl::string_view host_name,
                             RawMetricsData& data) {
  const std::string flow_id = args.GetId("flow_id");
  if (flow_id.empty()) return;
  GrpcCallStats& stats = data.flow_grpc_stats[flow_id];
  const std::optional<double> raw_latency =
      args.TryGetNum("client_latency_ns");
  if (raw_latency.has_value()) {
    // client_latency_ns is always emitted in nanoseconds by the gRPC
    // call-metrics filter, so convert to milliseconds unconditionally.
    const double latency_ms = *raw_latency / 1e6;
    stats.client_latency_ms = latency_ms;
    const std::optional<int64_t> latency_ps =
        SaturatingDoubleToInt64(*raw_latency * 1e3);
    if (latency_ps.has_value()) {
      int64_t start_ps = 0;
      if (CheckedSubInt64(event.TimestampPs(), *latency_ps, &start_ps)) {
        stats.client_start_ps = start_ps;
      }
    }
    data.points_by_series["grpc_client_latency"].push_back(
        {rel_time_sec, latency_ms, std::string(host_name), ""});
  }
  if (const std::optional<int64_t> status = args.TryGetInt64("status");
      status.has_value() && *status >= std::numeric_limits<int>::min() &&
      *status <= std::numeric_limits<int>::max()) {
    stats.status = static_cast<int>(*status);
  }
}

void RecordServerCallMetrics(const JsonArgsReader& args, double rel_time_sec,
                             absl::string_view host_name,
                             RawMetricsData& data) {
  const std::string flow_id = args.GetId("flow_id");
  if (flow_id.empty()) return;
  const std::optional<double> raw_latency =
      args.TryGetNum("server_latency_ns");
  if (!raw_latency.has_value()) return;
  // server_latency_ns is always emitted in nanoseconds; convert to
  // milliseconds unconditionally.
  const double server_latency_ms = *raw_latency / 1e6;
  data.flow_grpc_stats[flow_id].server_latency_ms = server_latency_ms;
  data.points_by_series["grpc_server_latency"].push_back(
      {rel_time_sec, server_latency_ms, std::string(host_name), ""});
}

}  // namespace

std::optional<GrpcEventKind> ClassifyGrpcMetricsEvent(
    absl::string_view event_name) {
  if (event_name == kSendRpcEvent) return GrpcEventKind::kSendRpc;
  if (event_name == kSendRpcDoneEvent) return GrpcEventKind::kSendRpcDone;
  if (absl::StrContains(event_name, kGrpcFlowWriteMetricsTrace)) {
    return GrpcEventKind::kEndpointWrite;
  }
  if (IsUnqualifiedOrNamespacedName(event_name, kClientCallMetrics)) {
    return GrpcEventKind::kClientCall;
  }
  if (IsUnqualifiedOrNamespacedName(event_name, kServerCallMetrics)) {
    return GrpcEventKind::kServerCall;
  }
  if (absl::StrContains(event_name, kSystemConfigEvent)) {
    return GrpcEventKind::kSystemConfig;
  }
  return std::nullopt;
}

double LatencyBinUpperMs(int bin) {
  return kLatencyBinLoMs *
         std::pow(kLatencyBinHiMs / kLatencyBinLoMs,
                  (bin + 1.0) / kLatencyBins);
}

RawMetricsData XSpaceExtractor::Extract(
    const XSpace& xspace, absl::string_view host_name,
    const tensorflow::profiler::Topology* topology, bool is_megacore,
    const tensorflow::profiler::DcnSlackAnalysis* precomputed_dcn_slack) {
  data_ = RawMetricsData();  // Reset.
  data_.host_name = std::string(host_name);

  for (const auto& p : xspace.planes()) {
    VLOG(1) << "Plane seen in xspace: " << p.name();
  }
  ProcessMegascaleLatencies(xspace, host_name);

  const XPlane* plane =
      FindPlaneWithName(xspace, tsl::profiler::kHostThreadsPlaneName);
  if (!plane) return std::move(data_);

  if (precomputed_dcn_slack != nullptr) {
    AppendDcnSlackSummaries(*precomputed_dcn_slack);
  } else {
    ParseDcnSlack(xspace, topology, is_megacore);
  }

  const EventKindMap event_kinds = ResolveMetadataIds(plane);
  if (event_kinds.empty()) return std::move(data_);
  const StatMetadataIds stat_ids = ResolveStatMetadataIds(plane);

  // Events are matched by metadata ID, so the visitor does not need the maps of
  // event and stat types.
  const XPlaneVisitor plane_visitor(plane);
  CalculateTimestampBounds(plane_visitor, event_kinds);

  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      const auto kind_it = event_kinds.find(event.Id());
      if (kind_it == event_kinds.end()) return;
      switch (kind_it->second) {
        case GrpcEventKind::kSendRpc:
          ProcessSendRpcEvent(event, stat_ids, host_name);
          break;
        case GrpcEventKind::kSendRpcDone:
          ProcessSendRpcDoneEvent(event, stat_ids.flow_stat_ids);
          break;
        case GrpcEventKind::kEndpointWrite:
        case GrpcEventKind::kClientCall:
        case GrpcEventKind::kServerCall:
        case GrpcEventKind::kSystemConfig:
          ProcessJsonEvent(event, kind_it->second, stat_ids, host_name);
          break;
      }
    });
  });

  if (data_.rejected_json_events > 0) {
    LOG(WARNING) << "Skipped " << data_.rejected_json_events
                 << " gRPC metrics events with invalid JSON arguments on host "
                 << data_.host_name << ".";
  }

  return std::move(data_);
}

void XSpaceExtractor::AppendDcnSlackSummaries(
    const tensorflow::profiler::DcnSlackAnalysis& dcn_slack_analysis) {
  for (const auto& summary : dcn_slack_analysis.dcn_slack_summary()) {
    VLOG(1) << "Summary name: " << summary.rendezvous()
            << " stall: " << summary.stall_duration_us()
            << " slack: " << summary.slack_us();
    data_.total_network_stall_ms +=
        (summary.stall_duration_us() * summary.occurrences()) / 1000.0;
    data_.total_compute_overlap_ms +=
        (summary.slack_us() * summary.occurrences()) / 1000.0;
    data_.dcn_slack_summaries.push_back(summary);
  }
}

void XSpaceExtractor::ParseDcnSlack(
    const XSpace& xspace, const tensorflow::profiler::Topology* topology,
    bool is_megacore) {
  const XPlane* dcn_plane = FindPlaneWithName(xspace, kMegascaleTracePlaneName);
  if (dcn_plane) {
    if (topology == nullptr) {
      LOG(WARNING)
          << "Topology is null, but running DCN slack analysis anyway.";
    }
    tensorflow::profiler::DcnSlackAnalysis dcn_slack_analysis =
        tensorflow::profiler::ConvertXSpaceToDcnSlackAnalysis(
            xspace, dcn_plane, topology, is_megacore);
    LOG_EVERY_N(INFO, 10000) << "Dcn slack summary size: "
                             << dcn_slack_analysis.dcn_slack_summary_size();
    AppendDcnSlackSummaries(dcn_slack_analysis);
  }
}

void XSpaceExtractor::ProcessMegascaleLatencies(const XSpace& xspace,
                                                absl::string_view host_name) {
  const XPlane* plane = FindPlaneWithName(xspace, kMegascaleTracePlaneName);
  if (plane == nullptr) return;

  struct Histogram {
    xprof::LatencyDistribution dist;
    std::vector<int64_t> bin_counts = std::vector<int64_t>(kLatencyBins, 0);
  };
  Histogram h2d;
  Histogram d2h;
  Histogram network;
  h2d.dist.set_kind("h2d_dma");
  d2h.dist.set_kind("d2h_dma");
  network.dist.set_kind("network_transport");

  absl::flat_hash_set<int64_t> network_latency_stat_ids;
  absl::flat_hash_set<int64_t> action_duration_stat_ids;
  absl::flat_hash_set<int64_t> graph_key_stat_ids;
  for (const auto& [stat_id, meta] : plane->stat_metadata()) {
    if (stat_id < 0) continue;
    if (meta.name() == kNetworkTransportLatencyStat) {
      network_latency_stat_ids.insert(stat_id);
    } else if (meta.name() == kActionDurationStat) {
      action_duration_stat_ids.insert(stat_id);
    } else if (meta.name() == kGraphKeyStat) {
      graph_key_stat_ids.insert(stat_id);
    }
  }

  struct ActionSpec {
    Histogram* histogram;
    const absl::flat_hash_set<int64_t>* stat_ids;
    double ms_per_unit;
  };
  absl::flat_hash_map<int64_t, ActionSpec> event_specs;
  for (const auto& [event_id, meta] : plane->event_metadata()) {
    if (event_id < 0) continue;
    if (IsActionEnd(meta.name(), kNetworkReceiveAction)) {
      event_specs[event_id] = {&network, &network_latency_stat_ids, 1e-3};
    } else if (IsActionEnd(meta.name(), kHostToDeviceAction)) {
      event_specs[event_id] = {&h2d, &action_duration_stat_ids, 1e-6};
    } else if (IsActionEnd(meta.name(), kDeviceToHostAction)) {
      event_specs[event_id] = {&d2h, &action_duration_stat_ids, 1e-6};
    }
  }
  if (event_specs.empty()) return;

  const XPlaneVisitor plane_visitor(plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      if (event.Id() < 0) return;
      const auto spec_it = event_specs.find(event.Id());
      if (spec_it == event_specs.end()) return;
      const ActionSpec& spec = spec_it->second;

      std::optional<int64_t> value;
      bool is_barrier = false;
      event.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
        if (stat.Id() < 0) return;
        if (spec.stat_ids->contains(stat.Id())) {
          value = stat.IntOrUintValue();
        } else if (graph_key_stat_ids.contains(stat.Id())) {
          is_barrier =
              absl::StrContains(stat.StrOrRefValue(), kGlobalBarrierGraphKey);
        }
      });
      if (is_barrier) return;
      // Skip missing, non-positive, and Unix-timestamp values
      // (action_duration_ns is an epoch timestamp when the START of the action
      // was not traced).
      if (!value.has_value()) return;
      const double ms = *value * spec.ms_per_unit;
      if (ms <= 0 || ms > kLatencyBinHiMs) {
        spec.histogram->dist.set_dropped_count(
            spec.histogram->dist.dropped_count() + 1);
        return;
      }

      xprof::LatencyDistribution& dist = spec.histogram->dist;
      if (dist.count() == 0 || ms < dist.min_ms()) dist.set_min_ms(ms);
      if (dist.count() == 0 || ms > dist.max_ms()) dist.set_max_ms(ms);
      dist.set_count(dist.count() + 1);
      ++spec.histogram->bin_counts[LatencyBin(ms)];
    });
  });

  for (Histogram* histogram : {&h2d, &d2h, &network}) {
    xprof::LatencyDistribution& dist = histogram->dist;
    if (dist.count() == 0 && dist.dropped_count() == 0) continue;
    dist.set_tpu_vm(host_name);
    for (int bin = 0; bin < kLatencyBins; ++bin) {
      if (histogram->bin_counts[bin] == 0) continue;
      dist.add_bin_indices(bin);
      dist.add_bin_counts(histogram->bin_counts[bin]);
    }
    data_.latency_distributions.push_back(std::move(dist));
  }
}

XSpaceExtractor::EventKindMap XSpaceExtractor::ResolveMetadataIds(
    const XPlane* plane) {
  EventKindMap event_kinds;
  // Events refer to the key of the metadata map. The `id` field inside the
  // metadata may be unset.
  for (const auto& [event_id, meta] : plane->event_metadata()) {
    if (event_id < 0) continue;
    if (const std::optional<GrpcEventKind> kind =
            ClassifyGrpcMetricsEvent(meta.name());
        kind.has_value()) {
      event_kinds[event_id] = *kind;
    }
  }
  return event_kinds;
}

XSpaceExtractor::StatMetadataIds XSpaceExtractor::ResolveStatMetadataIds(
    const XPlane* plane) {
  StatMetadataIds stat_ids;
  for (const auto& [stat_id, meta] : plane->stat_metadata()) {
    if (stat_id < 0) continue;
    if (meta.name() == kFlowStat) {
      stat_ids.flow_stat_ids.insert(stat_id);
    } else if (meta.name() == kKeyStat) {
      stat_ids.key_stat_ids.insert(stat_id);
    } else if (meta.name() == kEventArgsStat) {
      stat_ids.event_args_stat_ids.insert(stat_id);
    } else if (meta.name() == kTraceArgsStat) {
      stat_ids.trace_args_stat_ids.insert(stat_id);
    } else if (meta.name() == kArgsStat) {
      stat_ids.args_stat_ids.insert(stat_id);
    } else if (meta.name() == kBufferSizeStat) {
      stat_ids.buffer_size_stat_ids.insert(stat_id);
    } else if (meta.name() == kAttemptStat) {
      stat_ids.attempt_stat_ids.insert(stat_id);
    }
  }
  return stat_ids;
}

void XSpaceExtractor::CalculateTimestampBounds(
    const XPlaneVisitor& plane_visitor, const EventKindMap& event_kinds) {
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      if (event_kinds.contains(event.Id())) {
        data_.min_timestamp_ps =
            std::min(data_.min_timestamp_ps, event.TimestampPs());
        data_.max_timestamp_ps =
            std::max(data_.max_timestamp_ps, event.TimestampPs());
      }
    });
  });
}

void XSpaceExtractor::ProcessSendRpcEvent(
    const tsl::profiler::XEventVisitor& event, const StatMetadataIds& stat_ids,
    absl::string_view host_name) {
  std::string flow_id;
  std::optional<std::string> key_str;
  int64_t buffer_size = 0;
  int64_t attempt = 0;
  event.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
    if (stat.Id() < 0) return;
    if (stat_ids.flow_stat_ids.contains(stat.Id())) {
      flow_id = std::to_string(stat.IntOrUintValue());
    } else if (stat_ids.key_stat_ids.contains(stat.Id())) {
      key_str = std::string(stat.StrOrRefValue());
    } else if (stat_ids.buffer_size_stat_ids.contains(stat.Id())) {
      buffer_size = stat.IntOrUintValue();
    } else if (stat_ids.attempt_stat_ids.contains(stat.Id())) {
      attempt = stat.IntOrUintValue();
    }
  });

  if (!flow_id.empty()) {
    data_.flow_start_times[flow_id] = {event.TimestampPs(),
                                       std::string(host_name)};
    if (key_str.has_value()) {
      std::string rendezvous_name = *key_str;
      const std::optional<TransferKeyFields> transfer_key =
          ParseTransferKey(*key_str);
      DcnTransferDetails dcn_details;
      dcn_details.raw_transfer_key = *key_str;
      if (transfer_key.has_value()) {
        const TransferKeyFields& tk = *transfer_key;
        rendezvous_name = tk.label;
        dcn_details.dcn_source_device_id =
            std::to_string(tk.source_megascale_id);
        dcn_details.dcn_destination_device_id =
            std::to_string(tk.destination_megascale_id);
        if (tk.launch_id.has_value()) {
          dcn_details.dcn_launch_id = std::to_string(tk.launch_id.value());
        }
        if (tk.loop_index.has_value()) {
          dcn_details.dcn_loop_index = std::to_string(tk.loop_index.value());
        }
        if (tk.chunk.has_value()) {
          dcn_details.dcn_chunk_index = std::to_string(tk.chunk.value());
        }
        dcn_details.dcn_collective_label = tk.label;
      }
      data_.flow_to_rendezvous[flow_id] = std::move(rendezvous_name);
      data_.flow_to_dcn_details[flow_id] = std::move(dcn_details);
    }
    if (buffer_size > 0) {
      data_.flow_buffer_sizes[flow_id] = buffer_size;
    }
  }
  // Each attempt of an RPC is a separate SendRpc event; count the first only.
  if (buffer_size > 0 && attempt == 0) {
    ++data_.rpc_size_counts[buffer_size];
  }
}

void XSpaceExtractor::ProcessSendRpcDoneEvent(
    const tsl::profiler::XEventVisitor& event,
    const absl::flat_hash_set<int64_t>& flow_stat_ids) {
  event.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
    if (stat.Id() < 0) return;
    if (flow_stat_ids.contains(stat.Id())) {
      data_.flow_end_times[std::to_string(stat.IntOrUintValue())] =
          event.TimestampPs();
    }
  });
}

double XSpaceExtractor::ComputeRelativeByteOffset(
    absl::string_view qualified_endpoint_id, absl::string_view normalized_type,
    std::optional<double> data_sent, std::optional<int64_t> write_byte_offset,
    std::optional<double> fallback_byte_offset) {
  if (data_sent.has_value()) {
    const double data_sent_bits = BytesToBits(*data_sent);
    if (!std::isfinite(data_sent_bits)) return -1.0;
    auto it = data_.endpoint_constant_offsets.find(qualified_endpoint_id);
    if (it == data_.endpoint_constant_offsets.end() &&
        normalized_type == "SENDMSG") {
      it = data_.endpoint_constant_offsets
               .insert({std::string(qualified_endpoint_id), data_sent_bits})
               .first;
    }
    if (it != data_.endpoint_constant_offsets.end()) {
      return data_sent_bits - it->second;
    }
    return -1.0;
  }
  if (write_byte_offset.has_value()) {
    return BytesToBits(static_cast<double>(*write_byte_offset));
  }
  if (fallback_byte_offset.has_value()) {
    return BytesToBits(*fallback_byte_offset);
  }
  return 0.0;
}

void XSpaceExtractor::ProcessJsonEvent(
    const tsl::profiler::XEventVisitor& event, GrpcEventKind kind,
    const StatMetadataIds& stat_ids, absl::string_view host_name) {
  // Resolve stat aliases on each event in fixed priority:
  // event_args (3) > trace_args (2) > args (1).
  std::string args_str;
  int args_priority = 0;
  event.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
    if (stat.Id() < 0) return;
    int priority = 0;
    if (stat_ids.event_args_stat_ids.contains(stat.Id())) {
      priority = 3;
    } else if (stat_ids.trace_args_stat_ids.contains(stat.Id())) {
      priority = 2;
    } else if (stat_ids.args_stat_ids.contains(stat.Id())) {
      priority = 1;
    }
    if (priority > args_priority) {
      args_str = std::string(stat.StrOrRefValue());
      args_priority = priority;
    }
  });
  if (args_str.empty()) return;

  std::optional<nlohmann::json> parsed = ParseBoundedJson(args_str);
  if (!parsed.has_value() || !parsed->is_object()) {
    ++data_.rejected_json_events;
    return;
  }
  nlohmann::json& args_json = *parsed;
  const double rel_time_sec =
      SafeDiffToDouble(event.TimestampPs(), data_.min_timestamp_ps) / 1e12;
  const JsonArgsReader args(args_json);

  switch (kind) {
    case GrpcEventKind::kEndpointWrite: {
      const std::string endpoint_id = ResolveFlowWriteEndpointId(args);
      std::string flow_id = args.GetId("flow_id");
      if (flow_id.empty()) {
        flow_id = args.GetId("chunk_id");
      }
      if (!endpoint_id.empty() && !flow_id.empty()) {
        const std::string qualified_endpoint_id =
            absl::StrCat(host_name, "_", endpoint_id);
        data_.flow_to_endpoint[flow_id] = qualified_endpoint_id;

        const std::string normalized_type =
            NormalizeTcpMetadataType(args.GetId("metadata_type"));
        const std::optional<double> data_sent = args.TryGetNum("data_sent");
        const std::optional<int64_t> write_byte_offset =
            args.TryGetInt64("byte_offset");
        const std::optional<double> fallback_byte_offset =
            write_byte_offset.has_value() ? std::nullopt
                                          : args.TryGetNum("byte_offset");
        const double byte_offset = ComputeRelativeByteOffset(
            qualified_endpoint_id, normalized_type, data_sent,
            write_byte_offset, fallback_byte_offset);
        const std::optional<int64_t> kernel_timestamp_ns =
            ParseKernelTimestampNs(args);

        data_.endpoint_tcp_metrics[qualified_endpoint_id].push_back(TcpMetrics{
            kernel_timestamp_ns, event.TimestampPs(), normalized_type,
            qualified_endpoint_id, std::vector<std::string>{flow_id},
            write_byte_offset});
        RecordTcpSeriesPoints(args, byte_offset, data_sent, rel_time_sec,
                              host_name, qualified_endpoint_id,
                              data_.points_by_series);
      }
      break;
    }
    case GrpcEventKind::kClientCall: {
      RecordClientCallMetrics(event, args, rel_time_sec, host_name, data_);
      RemoveNullFields(args_json);
      break;
    }
    case GrpcEventKind::kServerCall: {
      RecordServerCallMetrics(args, rel_time_sec, host_name, data_);
      RemoveNullFields(args_json);
      break;
    }
    case GrpcEventKind::kSystemConfig: {
      args_json["tpu_vm"] = std::string(host_name);
      break;
    }
    case GrpcEventKind::kSendRpc:
    case GrpcEventKind::kSendRpcDone:
      return;
  }
  // Preserve event.Name() verbatim for flow/call events so mixed-version
  // frontend bundles and cached responses stay wire-compatible without
  // embedding internal filter prefixes in open-source code.
  const std::string trace_name = kind == GrpcEventKind::kSystemConfig
                                     ? std::string(kSystemConfigEvent)
                                     : std::string(event.Name());
  nlohmann::json trace_event = {
      {"name", trace_name},
      {"args", std::move(args_json)},
  };
  data_.trace_events_json.push_back(DumpJsonSafe(trace_event));
}

bool HasGrpcMetricsEvents(const XSpace& xspace) {
  const XPlane* plane =
      FindPlaneWithName(xspace, tsl::profiler::kHostThreadsPlaneName);
  if (plane == nullptr) return false;
  for (const auto& [metadata_id, metadata] : plane->event_metadata()) {
    if (metadata_id < 0) continue;
    if (ClassifyGrpcMetricsEvent(metadata.name()).has_value()) {
      return true;
    }
  }
  return false;
}

}  // namespace xprof::grpc_metrics
