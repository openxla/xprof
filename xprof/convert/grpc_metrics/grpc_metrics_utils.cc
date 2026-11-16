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

#include "xprof/convert/grpc_metrics/grpc_metrics_utils.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/grpc_metrics/database_populator.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "xprof/convert/grpc_metrics/xspace_extractor.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace xprof::grpc_metrics {

namespace {

template <typename RepeatedField>
void MoveRepeatedField(RepeatedField* src, RepeatedField* dst) {
  if (src->empty()) return;
  dst->Reserve(dst->size() + src->size());
  for (auto& elem : *src) {
    *dst->Add() = std::move(elem);
  }
  src->Clear();
}

}  // namespace

GrpcMetricsParseResults ProcessXSpaceToGrpcMetrics(
    const tensorflow::profiler::XSpace& xspace, absl::string_view host_name,
    const tensorflow::profiler::Topology* topology, bool is_megacore,
    xprof::GrpcMetricsDatabase* db,
    const tensorflow::profiler::DcnSlackAnalysis* precomputed_dcn_slack) {
  XSpaceExtractor extractor;
  RawMetricsData data = extractor.Extract(xspace, host_name, topology,
                                          is_megacore, precomputed_dcn_slack);

  DatabasePopulator populator;
  return populator.Populate(std::move(data), db);
}

void FinalizeHostGrpcMetrics(GrpcMetricsParseResults results,
                             xprof::GrpcMetricsDatabase* host_db) {
  host_db->set_total_network_stall_ms(results.total_network_stall_ms);
  host_db->set_total_compute_overlap_ms(results.total_compute_overlap_ms);

  if (results.rejected_json_events > 0) {
    host_db->add_warnings(absl::StrCat(
        "Skipped ", results.rejected_json_events,
        " malformed JSON telemetry event",
        results.rejected_json_events == 1 ? "" : "s", " on host ",
        results.host_name, "."));
  }

  // Server latencies of flows that have a straggler on this host.
  const absl::flat_hash_map<std::string, double> host_server_latencies =
      std::move(results.server_latencies);
  absl::flat_hash_set<std::string> matched_flow_ids;
  for (xprof::GrpcStraggler& straggler : *host_db->mutable_top_stragglers()) {
    const auto latency_it = host_server_latencies.find(straggler.chunk_id());
    if (latency_it != host_server_latencies.end()) {
      straggler.set_grpc_server_latency_ms(latency_it->second);
      matched_flow_ids.insert(straggler.chunk_id());
    }
  }

  // The other server latencies are matched against the stragglers of the
  // other hosts by FinalizeMergedGrpcMetrics.
  auto* unmatched_server_latencies =
      host_db->mutable_unmatched_server_latencies();
  for (const auto& [flow_id, latency_ms] : host_server_latencies) {
    if (!matched_flow_ids.contains(flow_id)) {
      (*unmatched_server_latencies)[flow_id] = latency_ms;
    }
  }

  if (host_db->top_stragglers_size() > kMaxLocalStragglers) {
    host_db->mutable_top_stragglers()->DeleteSubrange(
        kMaxLocalStragglers,
        host_db->top_stragglers_size() - kMaxLocalStragglers);
  }
}

void MergeHostGrpcMetrics(xprof::GrpcMetricsDatabase host_db,
                          xprof::GrpcMetricsDatabase* merged_db) {
  merged_db->set_total_network_stall_ms(merged_db->total_network_stall_ms() +
                                        host_db.total_network_stall_ms());
  merged_db->set_total_compute_overlap_ms(
      merged_db->total_compute_overlap_ms() +
      host_db.total_compute_overlap_ms());
  host_db.clear_total_network_stall_ms();
  host_db.clear_total_compute_overlap_ms();

  MoveRepeatedField(host_db.mutable_top_stragglers(),
                    merged_db->mutable_top_stragglers());
  MoveRepeatedField(host_db.mutable_chunk_latency_series(),
                    merged_db->mutable_chunk_latency_series());
  MoveRepeatedField(host_db.mutable_tcp_min_rtt_series(),
                    merged_db->mutable_tcp_min_rtt_series());
  MoveRepeatedField(host_db.mutable_grpc_client_latency_series(),
                    merged_db->mutable_grpc_client_latency_series());
  MoveRepeatedField(host_db.mutable_grpc_server_latency_series(),
                    merged_db->mutable_grpc_server_latency_series());
  MoveRepeatedField(host_db.mutable_tcp_packet_retx_series(),
                    merged_db->mutable_tcp_packet_retx_series());
  MoveRepeatedField(host_db.mutable_tcp_data_sent_series(),
                    merged_db->mutable_tcp_data_sent_series());
  MoveRepeatedField(host_db.mutable_tcp_pacing_rate_series(),
                    merged_db->mutable_tcp_pacing_rate_series());
  MoveRepeatedField(host_db.mutable_tcp_delivery_rate_series(),
                    merged_db->mutable_tcp_delivery_rate_series());
  MoveRepeatedField(host_db.mutable_tcp_ssthresh_series(),
                    merged_db->mutable_tcp_ssthresh_series());
  MoveRepeatedField(host_db.mutable_tcp_is_delivery_rate_app_limited_series(),
                    merged_db->mutable_tcp_is_delivery_rate_app_limited_series());
  MoveRepeatedField(host_db.mutable_tcp_byte_offset_series(),
                    merged_db->mutable_tcp_byte_offset_series());
  MoveRepeatedField(host_db.mutable_tcp_data_notsent_series(),
                    merged_db->mutable_tcp_data_notsent_series());
  MoveRepeatedField(host_db.mutable_tcp_packet_spurious_retx_series(),
                    merged_db->mutable_tcp_packet_spurious_retx_series());
  MoveRepeatedField(host_db.mutable_tcp_packet_delivered_ce_series(),
                    merged_db->mutable_tcp_packet_delivered_ce_series());
  MoveRepeatedField(host_db.mutable_tcp_reordering_series(),
                    merged_db->mutable_tcp_reordering_series());
  MoveRepeatedField(host_db.mutable_tcp_recurring_retrans_series(),
                    merged_db->mutable_tcp_recurring_retrans_series());
  MoveRepeatedField(host_db.mutable_tcp_busy_usec_series(),
                    merged_db->mutable_tcp_busy_usec_series());
  MoveRepeatedField(host_db.mutable_tcp_rwnd_limited_usec_series(),
                    merged_db->mutable_tcp_rwnd_limited_usec_series());
  MoveRepeatedField(host_db.mutable_tcp_sndbuf_limited_usec_series(),
                    merged_db->mutable_tcp_sndbuf_limited_usec_series());
  MoveRepeatedField(host_db.mutable_tcp_congestion_window_series(),
                    merged_db->mutable_tcp_congestion_window_series());
  MoveRepeatedField(host_db.mutable_tcp_packet_sent_series(),
                    merged_db->mutable_tcp_packet_sent_series());
  MoveRepeatedField(host_db.mutable_tcp_packet_delivered_series(),
                    merged_db->mutable_tcp_packet_delivered_series());
  MoveRepeatedField(host_db.mutable_downsampled_info(),
                    merged_db->mutable_downsampled_info());
  MoveRepeatedField(host_db.mutable_trace_events_json(),
                    merged_db->mutable_trace_events_json());
  MoveRepeatedField(host_db.mutable_latency_distributions(),
                    merged_db->mutable_latency_distributions());
  MoveRepeatedField(host_db.mutable_warnings(), merged_db->mutable_warnings());

  // Sum per-size RPC counts instead of letting MergeFrom overwrite keys.
  auto* merged_rpc_sizes = merged_db->mutable_rpc_size_counts();
  for (const auto& [size_bytes, count] : host_db.rpc_size_counts()) {
    (*merged_rpc_sizes)[size_bytes] += count;
  }
  host_db.clear_rpc_size_counts();

  // Keep only one copy of the shared latency bin edges across all hosts.
  if (merged_db->latency_bin_upper_ms().empty() &&
      !host_db.latency_bin_upper_ms().empty()) {
    *merged_db->mutable_latency_bin_upper_ms() =
        std::move(*host_db.mutable_latency_bin_upper_ms());
  }
  host_db.clear_latency_bin_upper_ms();

  // Merge remaining fields (such as unmatched_server_latencies and any newly
  // added fields) so schema additions are never silently dropped.
  merged_db->MergeFrom(host_db);
}

void FinalizeMergedGrpcMetrics(xprof::GrpcMetricsDatabase* merged_db,
                               int max_global_stragglers) {
  // Cross-host pass: match stragglers against the server latencies that no
  // straggler of their own host used.
  const auto& unmatched_server_latencies =
      merged_db->unmatched_server_latencies();
  for (xprof::GrpcStraggler& straggler : *merged_db->mutable_top_stragglers()) {
    if (straggler.grpc_server_latency_ms() > 0) continue;
    const auto latency_it =
        unmatched_server_latencies.find(straggler.chunk_id());
    if (latency_it != unmatched_server_latencies.end()) {
      straggler.set_grpc_server_latency_ms(latency_it->second);
    }
  }
  merged_db->mutable_unmatched_server_latencies()->clear();

  if (max_global_stragglers >= 0 &&
      merged_db->top_stragglers_size() > max_global_stragglers) {
    auto* stragglers = merged_db->mutable_top_stragglers();
    std::sort(
        stragglers->pointer_begin(), stragglers->pointer_end(),
        [](const xprof::GrpcStraggler* a, const xprof::GrpcStraggler* b) {
          const bool a_nan = std::isnan(a->latency_ms());
          const bool b_nan = std::isnan(b->latency_ms());
          if (a_nan != b_nan) return !a_nan;
          if (!a_nan && a->latency_ms() != b->latency_ms()) {
            return a->latency_ms() > b->latency_ms();
          }
          if (a->chunk_id() != b->chunk_id()) {
            return a->chunk_id() < b->chunk_id();
          }
          return a->tpu_vm() < b->tpu_vm();
        });
    stragglers->DeleteSubrange(max_global_stragglers,
                               stragglers->size() - max_global_stragglers);
  }
}

absl::Status ConvertGrpcMetricsToJson(const xprof::GrpcMetricsDatabase& db,
                                      std::string* json) {
  // All other options keep their defaults, so fields with default values are
  // left out.
  tsl::protobuf::util::JsonPrintOptions options;
  options.preserve_proto_field_names = true;
  return tsl::protobuf::util::MessageToJsonString(db, json, options);
}

}  // namespace xprof::grpc_metrics
