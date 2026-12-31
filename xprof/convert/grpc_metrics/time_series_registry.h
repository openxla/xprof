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

#ifndef THIRD_PARTY_XPROF_CONVERT_GRPC_METRICS_TIME_SERIES_REGISTRY_H_
#define THIRD_PARTY_XPROF_CONVERT_GRPC_METRICS_TIME_SERIES_REGISTRY_H_

#include <array>

#include "absl/strings/string_view.h"
#include "tsl/platform/protobuf.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"

namespace xprof::grpc_metrics {

// Maps a canonical time-series name to its mutable repeated field accessor on
// xprof::GrpcMetricsDatabase.
struct TimeSeriesDescriptor {
  using SeriesField = tsl::protobuf::RepeatedPtrField<xprof::TimeSeriesPoint>;
  using Accessor = SeriesField* (xprof::GrpcMetricsDatabase::*)();

  absl::string_view name;
  Accessor mutable_series;
};

inline constexpr std::array<TimeSeriesDescriptor, 22> kTimeSeriesDescriptors = {
    {
        {"chunk_latency",
         &xprof::GrpcMetricsDatabase::mutable_chunk_latency_series},
        {"tcp_min_rtt",
         &xprof::GrpcMetricsDatabase::mutable_tcp_min_rtt_series},
        {"grpc_client_latency",
         &xprof::GrpcMetricsDatabase::mutable_grpc_client_latency_series},
        {"grpc_server_latency",
         &xprof::GrpcMetricsDatabase::mutable_grpc_server_latency_series},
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
         &xprof::GrpcMetricsDatabase::mutable_tcp_packet_spurious_retx_series},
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
    }};

}  // namespace xprof::grpc_metrics

#endif  // THIRD_PARTY_XPROF_CONVERT_GRPC_METRICS_TIME_SERIES_REGISTRY_H_
