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

#include "xprof/convert/grpc_metrics/database_populator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "xprof/convert/grpc_metrics/xspace_extractor.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"

namespace xprof::grpc_metrics {

namespace {

using EndpointTcpMetricsMap =
    absl::flat_hash_map<std::string, std::vector<TcpMetrics>>;
using FlowToTcpMetricsMap =
    absl::flat_hash_map<std::string, std::vector<const TcpMetrics*>>;

// Kernel TCP timestamps are epoch ns; scaling them to ps overflows int64_t.
int64_t GetTimestampNs(const TcpMetrics& m) {
  return m.kernel_timestamp_ns.has_value() ? *m.kernel_timestamp_ns
                                           : m.timestamp_ps / 1000;
}

// Computes max(0, end_ps - start_ps) without signed overflow UB.
int64_t ClampedDurationPs(int64_t end_ps, int64_t start_ps) {
  if (end_ps <= start_ps) return 0;
  int64_t diff = 0;
  if (!CheckedSubInt64(end_ps, start_ps, &diff)) {
    return std::numeric_limits<int64_t>::max();
  }
  return diff;
}

// Converts a latency in ms to a non-negative duration in ps, saturating at
// int64_t::max(). NaN and non-positive latencies become 0.
int64_t LatencyMsToDurationPs(double latency_ms) {
  const double duration_ps = latency_ms * 1e9;
  if (std::isnan(duration_ps) || duration_ps <= 0.0) return 0;
  // nullopt here means that `duration_ps` overflowed to +Inf.
  return SaturatingDoubleToInt64(duration_ps)
      .value_or(std::numeric_limits<int64_t>::max());
}

// Resolves the mutable proto series field for `series_name` once per series.
tsl::protobuf::RepeatedPtrField<xprof::TimeSeriesPoint>* GetMutableSeries(
    xprof::GrpcMetricsDatabase* db, absl::string_view series_name) {
  using SeriesField = tsl::protobuf::RepeatedPtrField<xprof::TimeSeriesPoint>;
  using Accessor = SeriesField* (xprof::GrpcMetricsDatabase::*)();
  static const auto* const kSeriesMap =
      new absl::flat_hash_map<absl::string_view, Accessor>{
          {"tcp_min_rtt", &xprof::GrpcMetricsDatabase::mutable_tcp_min_rtt_series},
          {"tcp_packet_retx",
           &xprof::GrpcMetricsDatabase::mutable_tcp_packet_retx_series},
          {"tcp_data_sent",
           &xprof::GrpcMetricsDatabase::mutable_tcp_data_sent_series},
          {"tcp_pacing_rate",
           &xprof::GrpcMetricsDatabase::mutable_tcp_pacing_rate_series},
          {"tcp_delivery_rate",
           &xprof::GrpcMetricsDatabase::mutable_tcp_delivery_rate_series},
          {"tcp_ssthresh",
           &xprof::GrpcMetricsDatabase::mutable_tcp_ssthresh_series},
          {"tcp_is_delivery_rate_app_limited",
           &xprof::GrpcMetricsDatabase::
               mutable_tcp_is_delivery_rate_app_limited_series},
          {"tcp_byte_offset",
           &xprof::GrpcMetricsDatabase::mutable_tcp_byte_offset_series},
          {"tcp_data_notsent",
           &xprof::GrpcMetricsDatabase::mutable_tcp_data_notsent_series},
          {"tcp_packet_spurious_retx",
           &xprof::GrpcMetricsDatabase::
               mutable_tcp_packet_spurious_retx_series},
          {"tcp_packet_delivered_ce",
           &xprof::GrpcMetricsDatabase::mutable_tcp_packet_delivered_ce_series},
          {"tcp_reordering",
           &xprof::GrpcMetricsDatabase::mutable_tcp_reordering_series},
          {"tcp_recurring_retrans",
           &xprof::GrpcMetricsDatabase::mutable_tcp_recurring_retrans_series},
          {"tcp_busy_usec",
           &xprof::GrpcMetricsDatabase::mutable_tcp_busy_usec_series},
          {"tcp_rwnd_limited_usec",
           &xprof::GrpcMetricsDatabase::mutable_tcp_rwnd_limited_usec_series},
          {"tcp_sndbuf_limited_usec",
           &xprof::GrpcMetricsDatabase::mutable_tcp_sndbuf_limited_usec_series},
          {"tcp_congestion_window",
           &xprof::GrpcMetricsDatabase::mutable_tcp_congestion_window_series},
          {"tcp_packet_sent",
           &xprof::GrpcMetricsDatabase::mutable_tcp_packet_sent_series},
          {"tcp_packet_delivered",
           &xprof::GrpcMetricsDatabase::mutable_tcp_packet_delivered_series},
          {"grpc_client_latency",
           &xprof::GrpcMetricsDatabase::mutable_grpc_client_latency_series},
          {"grpc_server_latency",
           &xprof::GrpcMetricsDatabase::mutable_grpc_server_latency_series},
          {"chunk_latency",
           &xprof::GrpcMetricsDatabase::mutable_chunk_latency_series},
      };
  auto it = kSeriesMap->find(series_name);
  if (it == kSeriesMap->end()) return nullptr;
  return (db->*(it->second))();
}

// Why the TCP latency of a flow is missing (first two) or incomplete (rest).
enum class TcpLatencyRejection {
  kNone,
  kMissingEvents,
  kNoAckAfterFirstSendmsg,
  // The last ACK is not after the last SENDMSG.
  kAckBeforeSendmsg,
  // The last ACK covers fewer bytes than the last SENDMSG wrote.
  kFinalAckMissing,
  // The last SENDMSG ends before the end of the write.
  kWriteNotFinished,
};

// A TCP write and the RPCs in it. Chaotic good sends all frames queued on a
// data connection in one write, and each of them gets the write's events.
struct TcpWrite {
  absl::flat_hash_set<absl::string_view> flow_ids;
  // Sum of the payload sizes of those RPCs (a lower bound of the write size).
  int64_t payload_bytes = 0;
};

// (connection, kernel time, byte offset) of a SENDMSG identifies its write.
using TcpWriteKey = std::tuple<absl::string_view, int64_t, int64_t>;
using TcpWriteIndex = absl::flat_hash_map<TcpWriteKey, TcpWrite>;

std::optional<TcpWriteKey> GetTcpWriteKey(const TcpMetrics& metric) {
  if (metric.type != "SENDMSG" || !metric.kernel_timestamp_ns.has_value() ||
      !metric.write_byte_offset.has_value()) {
    return std::nullopt;
  }
  return TcpWriteKey(metric.endpoint_id, *metric.kernel_timestamp_ns,
                     *metric.write_byte_offset);
}

// Groups SENDMSG events by write. Keys point into `endpoint_tcp_metrics`.
TcpWriteIndex BuildTcpWriteIndex(
    const EndpointTcpMetricsMap& endpoint_tcp_metrics,
    const absl::flat_hash_map<std::string, int64_t>& flow_buffer_sizes) {
  TcpWriteIndex index;
  for (const auto& [endpoint_id, metrics] : endpoint_tcp_metrics) {
    for (const TcpMetrics& metric : metrics) {
      const std::optional<TcpWriteKey> key = GetTcpWriteKey(metric);
      if (!key.has_value()) continue;
      TcpWrite& write = index[*key];
      for (const std::string& flow_id : metric.flow_ids) {
        if (!write.flow_ids.insert(flow_id).second) continue;
        const auto size_it = flow_buffer_sizes.find(flow_id);
        if (size_it != flow_buffer_sizes.end() && size_it->second > 0) {
          int64_t sum = 0;
          if (!CheckedAddInt64(write.payload_bytes, size_it->second, &sum)) {
            write.payload_bytes = std::numeric_limits<int64_t>::max();
          } else {
            write.payload_bytes = sum;
          }
        }
      }
    }
  }
  return index;
}

struct TcpLatencyResult {
  const TcpMetrics* first_sendmsg = nullptr;
  const TcpMetrics* last_sendmsg = nullptr;
  const TcpMetrics* last_acked = nullptr;
  std::optional<double> ack_to_sendmsg_ms;
  TcpLatencyRejection rejection = TcpLatencyRejection::kNone;
  // RPCs, including this one, in the write of the last SENDMSG.
  int rpcs_in_write = 1;

  bool IsIncomplete() const {
    return ack_to_sendmsg_ms.has_value() &&
           rejection != TcpLatencyRejection::kNone;
  }
};

// Later by time; equal times are broken by the larger byte offset.
bool IsLaterTcpEvent(const TcpMetrics& candidate, const TcpMetrics* current) {
  if (current == nullptr) return true;
  const int64_t candidate_ns = GetTimestampNs(candidate);
  const int64_t current_ns = GetTimestampNs(*current);
  if (candidate_ns != current_ns) return candidate_ns > current_ns;
  return candidate.write_byte_offset.value_or(-1) >
         current->write_byte_offset.value_or(-1);
}

// TCP latency = first SENDMSG -> last ACK of the flow on `endpoint_id`. A write
// can need several sendmsg() calls, and the ACK of its last byte can be lost;
// the latency is then reported as incomplete. `chunk_bytes` is the chunk's
// payload size (0 if unknown). Kernel and profiler times are never mixed:
// events without a kernel timestamp are ignored if the flow has any.
TcpLatencyResult ComputeTcpLatency(
    absl::Span<const TcpMetrics* const> matched_metrics,
    absl::string_view endpoint_id, int64_t chunk_bytes,
    const TcpWriteIndex& tcp_writes) {
  bool has_kernel_timestamps = false;
  for (const TcpMetrics* metric : matched_metrics) {
    if (metric->endpoint_id == endpoint_id &&
        metric->kernel_timestamp_ns.has_value()) {
      has_kernel_timestamps = true;
      break;
    }
  }

  TcpLatencyResult result;
  for (const TcpMetrics* metric : matched_metrics) {
    if (metric->endpoint_id != endpoint_id ||
        (has_kernel_timestamps && !metric->kernel_timestamp_ns.has_value())) {
      continue;
    }
    if (metric->type == "SENDMSG") {
      if (result.first_sendmsg == nullptr ||
          GetTimestampNs(*metric) < GetTimestampNs(*result.first_sendmsg)) {
        result.first_sendmsg = metric;
      }
      if (IsLaterTcpEvent(*metric, result.last_sendmsg)) {
        result.last_sendmsg = metric;
      }
    } else if (metric->type == "ACKED") {
      if (IsLaterTcpEvent(*metric, result.last_acked)) {
        result.last_acked = metric;
      }
    }
  }

  if (result.first_sendmsg == nullptr || result.last_acked == nullptr) {
    result.rejection = TcpLatencyRejection::kMissingEvents;
    return result;
  }

  // A shared write ends after all of its RPCs, not at the end of this chunk.
  int64_t write_bytes = chunk_bytes;
  if (const std::optional<TcpWriteKey> key =
          GetTcpWriteKey(*result.last_sendmsg);
      key.has_value()) {
    const auto write_it = tcp_writes.find(*key);
    if (write_it != tcp_writes.end()) {
      result.rpcs_in_write = static_cast<int>(write_it->second.flow_ids.size());
      write_bytes = std::max(write_bytes, write_it->second.payload_bytes);
    }
  }

  const int64_t first_sendmsg_ns = GetTimestampNs(*result.first_sendmsg);
  const int64_t last_sendmsg_ns = GetTimestampNs(*result.last_sendmsg);
  const int64_t last_acked_ns = GetTimestampNs(*result.last_acked);
  if (last_acked_ns <= first_sendmsg_ns) {
    result.rejection = TcpLatencyRejection::kNoAckAfterFirstSendmsg;
    return result;
  }
  result.ack_to_sendmsg_ms =
      SafeDiffToDouble(last_acked_ns, first_sendmsg_ns) / 1e6;

  if (last_acked_ns <= last_sendmsg_ns) {
    result.rejection = TcpLatencyRejection::kAckBeforeSendmsg;
    return result;
  }
  const std::optional<int64_t> last_sendmsg_offset =
      result.last_sendmsg->write_byte_offset;
  if (result.last_acked->write_byte_offset.has_value() &&
      last_sendmsg_offset.has_value() &&
      *result.last_acked->write_byte_offset < *last_sendmsg_offset) {
    result.rejection = TcpLatencyRejection::kFinalAckMissing;
    return result;
  }
  if (write_bytes > 0 && last_sendmsg_offset.has_value() &&
      *last_sendmsg_offset < write_bytes - 1) {
    result.rejection = TcpLatencyRejection::kWriteNotFinished;
  }
  return result;
}

void CopyPreExtractedFields(RawMetricsData& data,
                            xprof::GrpcMetricsDatabase* db) {
  db->mutable_trace_events_json()->Reserve(
      db->trace_events_json_size() +
      static_cast<int>(data.trace_events_json.size()));
  for (std::string& json : data.trace_events_json) {
    db->add_trace_events_json(std::move(json));
  }
  data.trace_events_json.clear();

  auto* rpc_size_counts = db->mutable_rpc_size_counts();
  for (const auto& [size_bytes, count] : data.rpc_size_counts) {
    (*rpc_size_counts)[size_bytes] += count;
  }

  if (!data.latency_distributions.empty() &&
      db->latency_bin_upper_ms().empty()) {
    db->mutable_latency_bin_upper_ms()->Reserve(kLatencyBins);
    for (int bin = 0; bin < kLatencyBins; ++bin) {
      db->add_latency_bin_upper_ms(LatencyBinUpperMs(bin));
    }
  }
  for (xprof::LatencyDistribution& dist : data.latency_distributions) {
    *db->add_latency_distributions() = std::move(dist);
  }
  data.latency_distributions.clear();
}

void AddFlowAndChunkPoint(
    absl::string_view flow_id, int64_t start_ps, int64_t duration_ps,
    const std::string& host_name, int64_t min_timestamp_ps,
    std::vector<FlowInfo>& flows,
    absl::flat_hash_map<std::string, std::vector<PendingPoint>>&
        points_by_series) {
  flows.push_back({std::string(flow_id), start_ps, duration_ps, host_name, ""});
  const double rel_time_sec =
      SafeDiffToDouble(start_ps, min_timestamp_ps) / 1e12;
  points_by_series["chunk_latency"].push_back(
      {rel_time_sec, static_cast<double>(duration_ps) / 1e9, host_name, ""});
}

void BuildTcpMetricsIndex(EndpointTcpMetricsMap& endpoint_tcp_metrics,
                          FlowToTcpMetricsMap& flow_to_tcp_metrics) {
  for (auto& [endpoint_id, metrics_vector] : endpoint_tcp_metrics) {
    std::sort(metrics_vector.begin(), metrics_vector.end(),
              [](const TcpMetrics& a, const TcpMetrics& b) {
                return GetTimestampNs(a) < GetTimestampNs(b);
              });
  }
  for (const auto& [endpoint_id, metrics_list] : endpoint_tcp_metrics) {
    for (const TcpMetrics& metric : metrics_list) {
      for (const std::string& fid : metric.flow_ids) {
        flow_to_tcp_metrics[fid].push_back(&metric);
      }
    }
  }
}

std::vector<FlowInfo> CollectFlows(
    RawMetricsData& data, const FlowToTcpMetricsMap& flow_to_tcp_metrics) {
  std::vector<FlowInfo> flows;
  absl::flat_hash_set<absl::string_view> known_flows;
  auto& points_by_series = data.points_by_series;

  for (const auto& [flow_id, start_info] : data.flow_start_times) {
    known_flows.insert(flow_id);
    const int64_t start_ps = start_info.first;
    const std::string& host_name = start_info.second;
    const auto end_it = data.flow_end_times.find(flow_id);
    const int64_t end_ps = end_it != data.flow_end_times.end()
                               ? end_it->second
                               : data.max_timestamp_ps;
    AddFlowAndChunkPoint(flow_id, start_ps, ClampedDurationPs(end_ps, start_ps),
                         host_name, data.min_timestamp_ps, flows,
                         points_by_series);
  }

  for (const auto& [flow_id, end_ps] : data.flow_end_times) {
    if (!known_flows.insert(flow_id).second) continue;
    AddFlowAndChunkPoint(
        flow_id, data.min_timestamp_ps,
        ClampedDurationPs(end_ps, data.min_timestamp_ps), data.host_name,
        data.min_timestamp_ps, flows, points_by_series);
  }

  for (const auto& [flow_id, stats] : data.flow_grpc_stats) {
    if (!stats.client_latency_ms.has_value() || *stats.client_latency_ms <= 0 ||
        !known_flows.insert(flow_id).second) {
      continue;
    }
    const int64_t start_ps = stats.client_start_ps > 0 ? stats.client_start_ps
                                                       : data.min_timestamp_ps;
    const int64_t duration_ps = LatencyMsToDurationPs(*stats.client_latency_ms);
    AddFlowAndChunkPoint(flow_id, start_ps, duration_ps, data.host_name,
                         data.min_timestamp_ps, flows, points_by_series);
  }

  for (const auto& [flow_id, metrics_list] : flow_to_tcp_metrics) {
    if (!known_flows.insert(flow_id).second) continue;
    // Profiler times (same base as min_timestamp_ps); the list is sorted by
    // kernel TCP time.
    int64_t start_ps = data.min_timestamp_ps;
    int64_t duration_ps = 0;
    if (!metrics_list.empty()) {
      start_ps = metrics_list.front()->timestamp_ps;
      int64_t end_ps = start_ps;
      for (const TcpMetrics* metric : metrics_list) {
        start_ps = std::min(start_ps, metric->timestamp_ps);
        end_ps = std::max(end_ps, metric->timestamp_ps);
      }
      duration_ps = ClampedDurationPs(end_ps, start_ps);
    }
    AddFlowAndChunkPoint(flow_id, start_ps, duration_ps, data.host_name,
                         data.min_timestamp_ps, flows, points_by_series);
  }

  std::sort(flows.begin(), flows.end(),
            [](const FlowInfo& a, const FlowInfo& b) {
              return a.start_ps < b.start_ps;
            });

  for (FlowInfo& flow : flows) {
    auto ep_it = data.flow_to_endpoint.find(flow.flow_id);
    if (ep_it != data.flow_to_endpoint.end()) {
      flow.endpoint_id = ep_it->second;
    }
  }
  return flows;
}

const tensorflow::profiler::DcnSlackSummary* LookupSlackSummary(
    const std::string& rendezvous_name,
    const absl::flat_hash_map<absl::string_view,
                              const tensorflow::profiler::DcnSlackSummary*>&
        slack_map,
    absl::flat_hash_map<absl::string_view,
                        const tensorflow::profiler::DcnSlackSummary*>&
        prefix_cache) {
  auto cache_it = prefix_cache.find(rendezvous_name);
  if (cache_it != prefix_cache.end()) return cache_it->second;

  const tensorflow::profiler::DcnSlackSummary* matched = nullptr;
  auto slack_it = slack_map.find(rendezvous_name);
  if (slack_it != slack_map.end()) {
    matched = slack_it->second;
  } else {
    // Walk `_` boundaries from right to left to find the longest prefix key
    // without allocating. An empty prefix never matches.
    absl::string_view view(rendezvous_name);
    size_t sep = view.rfind('_');
    while (sep != absl::string_view::npos && sep > 0) {
      auto prefix_it = slack_map.find(view.substr(0, sep));
      if (prefix_it != slack_map.end()) {
        matched = prefix_it->second;
        break;
      }
      sep = view.rfind('_', sep - 1);
    }
  }
  prefix_cache[rendezvous_name] = matched;
  return matched;
}

void PopulateStragglers(const RawMetricsData& data,
                        const std::vector<FlowInfo>& flows,
                        const FlowToTcpMetricsMap& flow_to_tcp_metrics,
                        const TcpWriteIndex& tcp_writes,
                        xprof::GrpcMetricsDatabase* db) {
  absl::flat_hash_map<absl::string_view,
                      const tensorflow::profiler::DcnSlackSummary*>
      slack_map;
  for (const auto& summary : data.dcn_slack_summaries) {
    slack_map[summary.rendezvous()] = &summary;
  }
  absl::flat_hash_map<absl::string_view,
                      const tensorflow::profiler::DcnSlackSummary*>
      slack_prefix_cache;

  int added_to_db = 0;
  int total_flows_with_endpoint = 0;
  int total_matched_tcp_index = 0;
  int total_unmatched_tcp_index = 0;
  int total_first_sendmsg_matched = 0;
  int total_last_acked_matched = 0;
  int total_failed_last_acked = 0;
  int total_incomplete_ack_before_sendmsg = 0;
  int total_incomplete_final_ack_missing = 0;
  int total_incomplete_write_not_finished = 0;
  int total_shared_tcp_writes = 0;

  db->mutable_top_stragglers()->Reserve(db->top_stragglers_size() +
                                        static_cast<int>(flows.size()));
  for (const FlowInfo& flow : flows) {
    xprof::GrpcStraggler* straggler = db->add_top_stragglers();
    straggler->set_chunk_id(flow.flow_id);
    straggler->set_tpu_vm(flow.host_name);
    straggler->set_latency_ms(static_cast<double>(flow.duration_ps) / 1e9);
    if (!flow.endpoint_id.empty()) {
      straggler->set_peer_address(flow.endpoint_id);
      straggler->add_endpoint_ids(flow.endpoint_id);
    }

    if (auto grpc_it = data.flow_grpc_stats.find(flow.flow_id);
        grpc_it != data.flow_grpc_stats.end()) {
      const GrpcCallStats& stats = grpc_it->second;
      if (stats.client_latency_ms.has_value()) {
        straggler->set_grpc_client_latency_ms(*stats.client_latency_ms);
      }
      if (stats.server_latency_ms.has_value()) {
        straggler->set_grpc_server_latency_ms(*stats.server_latency_ms);
      }
      if (stats.status >= 0) {
        straggler->set_grpc_status(stats.status);
      }
    }

    if (auto dcn_it = data.flow_to_dcn_details.find(flow.flow_id);
        dcn_it != data.flow_to_dcn_details.end()) {
      const DcnTransferDetails& dcn_info = dcn_it->second;
      straggler->set_dcn_source_device_id(dcn_info.dcn_source_device_id);
      straggler->set_dcn_destination_device_id(
          dcn_info.dcn_destination_device_id);
      straggler->set_dcn_launch_id(dcn_info.dcn_launch_id);
      straggler->set_dcn_loop_index(dcn_info.dcn_loop_index);
      straggler->set_dcn_chunk_index(dcn_info.dcn_chunk_index);
      straggler->set_dcn_shard_range(dcn_info.dcn_shard_range);
      straggler->set_dcn_collective_label(dcn_info.dcn_collective_label);
      straggler->set_raw_transfer_key(dcn_info.raw_transfer_key);
    }

    if (auto r_it = data.flow_to_rendezvous.find(flow.flow_id);
        r_it != data.flow_to_rendezvous.end()) {
      const std::string& r_name = r_it->second;
      straggler->set_hlo_collective_name(r_name);
      if (const tensorflow::profiler::DcnSlackSummary* matched =
              LookupSlackSummary(r_name, slack_map, slack_prefix_cache);
          matched != nullptr) {
        straggler->set_slack_time_ms(matched->slack_us() / 1000.0);
        straggler->set_tpu_stall_time_ms(matched->stall_duration_us() / 1000.0);
        straggler->set_communication_overlap_ms(matched->slack_us() / 1000.0);
        if (!matched->recv_op_name().empty()) {
          straggler->set_hlo_collective_name(matched->recv_op_name());
        }
        if (!matched->rendezvous().empty()) {
          straggler->set_dcn_collective_label(matched->rendezvous());
        }
      }
    }

    if (flow.endpoint_id.empty()) continue;
    total_flows_with_endpoint++;
    auto tcp_it = flow_to_tcp_metrics.find(flow.flow_id);
    if (tcp_it == flow_to_tcp_metrics.end()) {
      total_unmatched_tcp_index++;
      continue;
    }
    total_matched_tcp_index++;
    const auto size_it = data.flow_buffer_sizes.find(flow.flow_id);
    const int64_t chunk_bytes =
        size_it == data.flow_buffer_sizes.end() ? 0 : size_it->second;
    const TcpLatencyResult tcp_latency = ComputeTcpLatency(
        tcp_it->second, flow.endpoint_id, chunk_bytes, tcp_writes);
    if (tcp_latency.rpcs_in_write > 1) {
      total_shared_tcp_writes++;
      straggler->set_tcp_write_shared(true);
    }
    if (tcp_latency.first_sendmsg != nullptr) total_first_sendmsg_matched++;
    if (tcp_latency.last_acked != nullptr) {
      total_last_acked_matched++;
    } else {
      total_failed_last_acked++;
    }
    if (tcp_latency.ack_to_sendmsg_ms.has_value()) {
      straggler->set_ack_to_sendmsg_ms(*tcp_latency.ack_to_sendmsg_ms);
      if (tcp_latency.IsIncomplete()) {
        straggler->set_tcp_latency_incomplete(true);
      }
    }
    switch (tcp_latency.rejection) {
      case TcpLatencyRejection::kNone:
        added_to_db++;
        break;
      case TcpLatencyRejection::kMissingEvents:
      case TcpLatencyRejection::kNoAckAfterFirstSendmsg:
        break;
      case TcpLatencyRejection::kAckBeforeSendmsg:
        total_incomplete_ack_before_sendmsg++;
        break;
      case TcpLatencyRejection::kFinalAckMissing:
        total_incomplete_final_ack_missing++;
        break;
      case TcpLatencyRejection::kWriteNotFinished:
        total_incomplete_write_not_finished++;
        break;
    }
  }

  LOG(INFO) << "PopulateDatabase: host=" << data.host_name
            << " merged flows=" << added_to_db << "/" << flows.size()
            << " (flows_with_endpoint=" << total_flows_with_endpoint
            << ", matched_tcp_index=" << total_matched_tcp_index
            << ", unmatched_tcp_index=" << total_unmatched_tcp_index
            << ", first_sendmsg_matched=" << total_first_sendmsg_matched
            << ", last_acked_matched=" << total_last_acked_matched
            << ", failed_last_acked=" << total_failed_last_acked
            << ", incomplete_ack_before_sendmsg="
            << total_incomplete_ack_before_sendmsg
            << ", incomplete_final_ack_missing="
            << total_incomplete_final_ack_missing
            << ", incomplete_write_not_finished="
            << total_incomplete_write_not_finished
            << ", in_shared_tcp_write=" << total_shared_tcp_writes << ")";

  std::sort(db->mutable_top_stragglers()->pointer_begin(),
            db->mutable_top_stragglers()->pointer_end(),
            [](const xprof::GrpcStraggler* a, const xprof::GrpcStraggler* b) {
              return a->latency_ms() > b->latency_ms();
            });
  if (db->top_stragglers_size() > kMaxLocalStragglers) {
    db->mutable_top_stragglers()->DeleteSubrange(
        kMaxLocalStragglers, db->top_stragglers_size() - kMaxLocalStragglers);
  }
}

void PopulateTimeSeries(
    absl::flat_hash_map<std::string, std::vector<PendingPoint>>&
        points_by_series,
    xprof::GrpcMetricsDatabase* db) {
  for (auto& [series_name, points] : points_by_series) {
    auto* series = GetMutableSeries(db, series_name);
    if (series == nullptr) continue;
    std::sort(points.begin(), points.end(),
              [](const PendingPoint& a, const PendingPoint& b) {
                if (a.host_name != b.host_name) {
                  return a.host_name < b.host_name;
                }
                return a.timestamp_rel_sec < b.timestamp_rel_sec;
              });

    const bool include_endpoint = (series_name != "chunk_latency");
    series->Reserve(series->size() + static_cast<int>(points.size()));
    for (PendingPoint& pt : points) {
      xprof::TimeSeriesPoint* new_pt = series->Add();
      new_pt->set_timestamp_rel_sec(pt.timestamp_rel_sec);
      new_pt->set_value(pt.value);
      new_pt->set_tpu_vm(std::move(pt.host_name));
      if (include_endpoint && !pt.endpoint_id.empty()) {
        new_pt->set_endpoint_id(std::move(pt.endpoint_id));
      }
    }
    points.clear();
  }
}

}  // namespace

GrpcMetricsParseResults DatabasePopulator::Populate(
    RawMetricsData data, xprof::GrpcMetricsDatabase* db) {
  CopyPreExtractedFields(data, db);

  EndpointTcpMetricsMap endpoint_tcp_metrics =
      std::move(data.endpoint_tcp_metrics);
  FlowToTcpMetricsMap flow_to_tcp_metrics;
  BuildTcpMetricsIndex(endpoint_tcp_metrics, flow_to_tcp_metrics);
  // Keys in `tcp_writes` point into `endpoint_tcp_metrics`, which is immutable
  // from this point onward.
  const TcpWriteIndex tcp_writes =
      BuildTcpWriteIndex(endpoint_tcp_metrics, data.flow_buffer_sizes);

  const std::vector<FlowInfo> flows = CollectFlows(data, flow_to_tcp_metrics);
  LOG_EVERY_N(INFO, 10000) << "PopulateDatabase: host=" << data.host_name
                           << " flows_size=" << flows.size()
                           << " active_sockets_size="
                           << data.flow_to_endpoint.size();
  if (endpoint_tcp_metrics.empty()) {
    VLOG(1) << "No TCP flow metrics found for host " << data.host_name
            << "; TCP latency is not shown.";
  }

  PopulateStragglers(data, flows, flow_to_tcp_metrics, tcp_writes, db);
  PopulateTimeSeries(data.points_by_series, db);

  GrpcMetricsParseResults results;
  results.host_name = data.host_name;
  results.total_network_stall_ms = data.total_network_stall_ms;
  results.total_compute_overlap_ms = data.total_compute_overlap_ms;
  results.rejected_json_events = data.rejected_json_events;
  for (const auto& [flow, stats] : data.flow_grpc_stats) {
    // The proto treats 0 as "no server latency", so exporting 0 or a negative
    // value could overwrite the valid latency of the same flow from another
    // host when the hosts are merged.
    if (stats.server_latency_ms.has_value() && *stats.server_latency_ms > 0) {
      results.server_latencies[flow] = *stats.server_latency_ms;
    }
  }
  return results;
}

}  // namespace xprof::grpc_metrics
