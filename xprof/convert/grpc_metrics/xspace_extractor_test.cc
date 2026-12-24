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

#include <cstdint>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "nlohmann/json.hpp"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"

namespace xprof::grpc_metrics {
namespace {

TEST(XSpaceExtractorTest, ProcessesSendRpcEventDcnDetails) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");

  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder event_builder = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("Megascale_gRPC:SendRpc"));
  event_builder.SetTimestampNs(100);

  // Transfer key with label "test_collective", source 100001, destination
  // 100002, chunk 5, launch id 3 and loop index 4.
  event_builder.AddStatValue(*host_plane_builder.GetOrCreateStatMetadata("key"),
                             "test_collective|s100001->100002d|$c5$l3^i4");

  event_builder.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("flow"), 12345);

  XSpaceExtractor extractor;
  RawMetricsData data = extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_TRUE(data.flow_to_dcn_details.contains("12345"));
  const auto& details = data.flow_to_dcn_details.at("12345");

  EXPECT_EQ(details.dcn_source_device_id, "100001");
  EXPECT_EQ(details.dcn_destination_device_id, "100002");
  EXPECT_EQ(details.dcn_launch_id, "3");
  EXPECT_EQ(details.dcn_loop_index, "4");
  EXPECT_EQ(details.dcn_chunk_index, "5");
  EXPECT_EQ(details.dcn_collective_label, "test_collective");
}

// The SendRpc `buffer_size` (chunk size) is recorded per flow.
TEST(XSpaceExtractorTest, RecordsSendRpcBufferSize) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder event_builder = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("Megascale_gRPC:SendRpc"));
  event_builder.SetTimestampNs(100);
  event_builder.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("buffer_size"), 8428544);
  event_builder.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("flow"), 12345);

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_TRUE(data.flow_buffer_sizes.contains("12345"));
  EXPECT_EQ(data.flow_buffer_sizes.at("12345"), 8428544);
}

// RPCs are counted by `buffer_size`; retries (attempt > 0) are not counted.
TEST(XSpaceExtractorTest, CountsRpcSizesOfFirstAttemptsOnly) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  const auto add_send_rpc = [&](int64_t flow, int64_t buffer_size,
                                int64_t attempt) {
    tsl::profiler::XEventBuilder event_builder = line_builder.AddEvent(
        *host_plane_builder.GetOrCreateEventMetadata("Megascale_gRPC:SendRpc"));
    event_builder.SetTimestampNs(100);
    event_builder.AddStatValue(
        *host_plane_builder.GetOrCreateStatMetadata("buffer_size"),
        buffer_size);
    event_builder.AddStatValue(
        *host_plane_builder.GetOrCreateStatMetadata("attempt"), attempt);
    event_builder.AddStatValue(
        *host_plane_builder.GetOrCreateStatMetadata("flow"), flow);
  };
  add_send_rpc(/*flow=*/1, /*buffer_size=*/4096, /*attempt=*/0);
  add_send_rpc(/*flow=*/2, /*buffer_size=*/4096, /*attempt=*/0);
  add_send_rpc(/*flow=*/3, /*buffer_size=*/4096, /*attempt=*/1);
  add_send_rpc(/*flow=*/4, /*buffer_size=*/8388608, /*attempt=*/0);

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_EQ(data.rpc_size_counts.size(), 2);
  EXPECT_EQ(data.rpc_size_counts.at(4096), 2);
  EXPECT_EQ(data.rpc_size_counts.at(8388608), 1);
}

// Latencies of "<action> END" and "<action>" events are counted per kind, in
// ms. START events, global barriers, and unusable values are skipped.
TEST(XSpaceExtractorTest, CollectsMegascaleLatencyDistributions) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder plane_builder(xspace.add_planes());
  plane_builder.SetName("/device:CUSTOM:Megascale Trace");
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(1);
  const auto add_event = [&](absl::string_view name,
                             absl::string_view stat_name, int64_t value) {
    tsl::profiler::XEventBuilder event_builder =
        line_builder.AddEvent(*plane_builder.GetOrCreateEventMetadata(name));
    event_builder.AddStatValue(
        *plane_builder.GetOrCreateStatMetadata(stat_name), value);
  };
  add_event("NetworkReceive END", "network_transport_latency_us", 2000);
  add_event("NetworkReceive", "network_transport_latency_us", 500);
  // Clamped to 0 by clock skew: omitted from histogram and counted as dropped.
  add_event("NetworkReceive END", "network_transport_latency_us", 0);
  add_event("NetworkReceive START", "network_transport_latency_us", 9000);
  add_event("HostToDevice END", "action_duration_ns", 1000000);
  // Real >100s stall (150s) is kept.
  add_event("HostToDevice END", "action_duration_ns", 150000000000);
  // Missing latency stat: skipped without incrementing dropped_count.
  line_builder.AddEvent(
      *plane_builder.GetOrCreateEventMetadata("HostToDevice END"));
  // Unusable: zero, and a Unix timestamp when START was not traced.
  add_event("DeviceToHost END", "action_duration_ns", 0);
  add_event("DeviceToHost END", "action_duration_ns", 1700000000000000000);
  // Global barriers carry no workload data.
  tsl::profiler::XEventBuilder barrier = line_builder.AddEvent(
      *plane_builder.GetOrCreateEventMetadata("NetworkReceive END"));
  barrier.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("network_transport_latency_us"),
      50000);
  barrier.AddStatValue(*plane_builder.GetOrCreateStatMetadata("graph_key"),
                       "MegascaleGlobalBarrier_0");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_EQ(data.latency_distributions.size(), 3);
  const xprof::LatencyDistribution& h2d = data.latency_distributions[0];
  EXPECT_EQ(h2d.kind(), "h2d_dma");
  EXPECT_EQ(h2d.tpu_vm(), "test_host");
  EXPECT_EQ(h2d.count(), 2);
  EXPECT_EQ(h2d.dropped_count(), 0);
  EXPECT_DOUBLE_EQ(h2d.min_ms(), 1.0);
  EXPECT_DOUBLE_EQ(h2d.max_ms(), 150000.0);
  ASSERT_EQ(h2d.bin_indices_size(), 2);
  EXPECT_GE(LatencyBinUpperMs(h2d.bin_indices(0)), 1.0);
  EXPECT_LE(LatencyBinUpperMs(h2d.bin_indices(0)), 1.06);
  EXPECT_EQ(h2d.bin_counts(0), 1);
  EXPECT_GE(LatencyBinUpperMs(h2d.bin_indices(1)), 150000.0);
  EXPECT_LT(h2d.bin_indices(1), kLatencyBins);
  EXPECT_EQ(h2d.bin_counts(1), 1);

  const xprof::LatencyDistribution& d2h = data.latency_distributions[1];
  EXPECT_EQ(d2h.kind(), "d2h_dma");
  EXPECT_EQ(d2h.tpu_vm(), "test_host");
  EXPECT_EQ(d2h.count(), 0);
  EXPECT_EQ(d2h.dropped_count(), 2);
  EXPECT_TRUE(d2h.bin_indices().empty());

  const xprof::LatencyDistribution& network = data.latency_distributions[2];
  EXPECT_EQ(network.kind(), "network_transport");
  EXPECT_EQ(network.count(), 2);
  EXPECT_EQ(network.dropped_count(), 1);
  EXPECT_DOUBLE_EQ(network.min_ms(), 0.5);
  EXPECT_DOUBLE_EQ(network.max_ms(), 2.0);
  ASSERT_EQ(network.bin_indices_size(), 2);
  ASSERT_EQ(network.bin_counts_size(), 2);
  EXPECT_LT(network.bin_indices(0), network.bin_indices(1));
  EXPECT_EQ(network.bin_counts(0), 1);
  EXPECT_EQ(network.bin_counts(1), 1);
}

// Verifies that a sub-millisecond client latency (in nanoseconds) is converted
// to milliseconds unconditionally. The old heuristic treated any value below
// 1e6 ns as if it were already milliseconds, inflating genuine sub-ms latencies
// by ~1000x.
TEST(XSpaceExtractorTest, ConvertsSubMillisecondClientLatencyNsToMs) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");

  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*host_plane_builder.GetOrCreateEventMetadata(
          "grpc_core::TestClientFilter::ClientCallMetrics"));
  event_builder.SetTimestampNs(1000);

  event_builder.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"),
      R"({"flow_id":123,"client_latency_ns":800000,"status":0})");

  XSpaceExtractor extractor;
  RawMetricsData data = extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_TRUE(data.flow_grpc_stats.contains("123"));
  // 800000 ns is 0.8 ms, not 800000 ms.
  ASSERT_TRUE(data.flow_grpc_stats.at("123").client_latency_ms.has_value());
  EXPECT_NEAR(*data.flow_grpc_stats.at("123").client_latency_ms, 0.8, 1e-9);
  ASSERT_EQ(data.trace_events_json.size(), 1);
  const nlohmann::json parsed_trace = nlohmann::json::parse(
      data.trace_events_json[0], nullptr, /*allow_exceptions=*/false);
  ASSERT_FALSE(parsed_trace.is_discarded());
  EXPECT_EQ(parsed_trace["name"],
            "grpc_core::TestClientFilter::ClientCallMetrics");
}

TEST(XSpaceExtractorTest,
     ProcessesGrpcSystemConfigTraceEventWithNetworkInterfaces) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");

  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder event_builder = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  event_builder.SetTimestampNs(100);

  event_builder.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"),
      R"({"network_interfaces":"[{\"carrier\":1,\"delta_rx_bytes\":1024,\"delta_rx_dropped\":0,\"delta_rx_errors\":0,\"delta_rx_packets\":10,\"delta_tx_bytes\":2048,\"delta_tx_dropped\":0,\"delta_tx_errors\":0,\"delta_tx_packets\":20,\"duplex\":\"full\",\"iface\":\"eth0\",\"is_physical\":true,\"mtu\":1500,\"numa_node\":0,\"operstate\":\"up\",\"speed_mbps\":200000,\"start_rx_bytes\":0,\"stop_rx_bytes\":1024,\"start_tx_bytes\":0,\"stop_tx_bytes\":2048}]"})");

  XSpaceExtractor extractor;
  RawMetricsData data = extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_EQ(data.trace_events_json.size(), 1);
  EXPECT_TRUE(
      absl::StrContains(data.trace_events_json[0], "GrpcSystemConfigTrace"));
  EXPECT_TRUE(
      absl::StrContains(data.trace_events_json[0], "network_interfaces"));
  EXPECT_TRUE(absl::StrContains(data.trace_events_json[0], "is_physical"));
  EXPECT_TRUE(absl::StrContains(data.trace_events_json[0], "numa_node"));
  EXPECT_TRUE(absl::StrContains(data.trace_events_json[0], "delta_rx_bytes"));
  EXPECT_TRUE(absl::StrContains(data.trace_events_json[0], "delta_rx_dropped"));
  EXPECT_TRUE(absl::StrContains(data.trace_events_json[0], "test_host"));
}

// Kernel TCP telemetry reports slow-start threshold as "snd_ssthresh";
// 2147483647 means not set yet.
TEST(XSpaceExtractorTest, PlotsSndSsthresh) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);
  const auto add_tcp_event = [&](int64_t timestamp_ns,
                                 absl::string_view ssthresh) {
    tsl::profiler::XEventBuilder event_builder =
        line_builder.AddEvent(*host_plane_builder.GetOrCreateEventMetadata(
            "grpc_core::GrpcFlowWriteMetricsTrace"));
    event_builder.SetTimestampNs(timestamp_ns);
    event_builder.AddStatValue(
        *host_plane_builder.GetOrCreateStatMetadata("event_args"),
        absl::StrCat(R"({"endpoint_id":"7","flow_id":123,)",
                     R"("metadata_type":"Endpoint Write: ACKED",)",
                     R"("snd_ssthresh":)", ssthresh, "}"));
  };
  add_tcp_event(100, "120");
  add_tcp_event(200, "2147483647");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_TRUE(data.points_by_series.contains("tcp_ssthresh"));
  const auto& points = data.points_by_series.at("tcp_ssthresh");
  ASSERT_EQ(points.size(), 1);
  EXPECT_EQ(points[0].value, 120);
}

TEST(XSpaceExtractorTest, ReturnsEmptyDataWhenHostPlaneMissing) {
  tsl::profiler::XSpace xspace;
  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "missing_host", nullptr, false);
  EXPECT_EQ(data.host_name, "missing_host");
  EXPECT_TRUE(data.flow_start_times.empty());
  EXPECT_TRUE(data.trace_events_json.empty());
}

TEST(XSpaceExtractorTest, EmptySystemConfigAndEscapedNamesProduceValidJson) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);

  auto config_ev = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  config_ev.SetTimestampNs(100);
  config_ev.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"), "{}");

  auto tcp_ev = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata(
          R"(GrpcFlowWriteMetricsTrace"quoted")"));
  tcp_ev.SetTimestampNs(200);
  tcp_ev.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"),
      R"({"local_addr":"10.0.0.1","peer_addr":"10.0.0.2","chunk_id":"77","metadata_type":"SENDMSG","fathom_timestamp":"2026-01-01T00:00:00.000001000Z"})");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, R"(host"A\B)", nullptr, false);

  ASSERT_EQ(data.trace_events_json.size(), 2);
  const nlohmann::json parsed_cfg =
      nlohmann::json::parse(data.trace_events_json[0], nullptr,
                            /*allow_exceptions=*/false);
  ASSERT_FALSE(parsed_cfg.is_discarded());
  EXPECT_EQ(parsed_cfg["name"], "GrpcSystemConfigTrace");
  EXPECT_EQ(parsed_cfg["args"]["tpu_vm"], R"(host"A\B)");
  const nlohmann::json parsed_tcp =
      nlohmann::json::parse(data.trace_events_json[1], nullptr,
                            /*allow_exceptions=*/false);
  ASSERT_FALSE(parsed_tcp.is_discarded());
  EXPECT_EQ(parsed_tcp["name"], R"(GrpcFlowWriteMetricsTrace"quoted")");
  ASSERT_TRUE(data.flow_to_endpoint.contains("77"));
  EXPECT_EQ(data.flow_to_endpoint.at("77"), R"(host"A\B_10.0.0.1-10.0.0.2)");
  const auto& tcp_vec =
      data.endpoint_tcp_metrics.at(R"(host"A\B_10.0.0.1-10.0.0.2)");
  ASSERT_EQ(tcp_vec.size(), 1);
  ASSERT_TRUE(tcp_vec[0].kernel_timestamp_ns.has_value());
  EXPECT_EQ(*tcp_vec[0].kernel_timestamp_ns, 1767225600000001000LL);
}

// Why: the page ignores call metrics events with other names, so the backend
// must not use them either.
// What: checks the accepted names and some that only contain them.
TEST(ClassifyGrpcMetricsEventTest, MatchesWholeCallMetricsNames) {
  EXPECT_EQ(ClassifyGrpcMetricsEvent("ClientCallMetrics"),
            GrpcEventKind::kClientCall);
  EXPECT_EQ(ClassifyGrpcMetricsEvent("ns::Filter::ClientCallMetrics"),
            GrpcEventKind::kClientCall);
  EXPECT_EQ(ClassifyGrpcMetricsEvent("ns::ServerCallMetrics"),
            GrpcEventKind::kServerCall);
  for (const absl::string_view name :
       {"MyClientCallMetrics", "ClientCallMetricsExtra",
        "ns::ServerCallMetrics::End", "ns:ServerCallMetrics"}) {
    EXPECT_EQ(ClassifyGrpcMetricsEvent(name), std::nullopt) << name;
  }
}

TEST(XSpaceExtractorTest, HandlesServerCallSendRpcDoneAndNonFiniteValues) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane_builder(xspace.add_planes());
  host_plane_builder.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line_builder =
      host_plane_builder.GetOrCreateLine(1);

  auto done_ev = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("Megascale_gRPC:SendRpcDone"));
  done_ev.SetTimestampNs(500);
  done_ev.AddStatValue(*host_plane_builder.GetOrCreateStatMetadata("flow"), 42);

  auto server_ev = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("ServerCallMetrics"));
  server_ev.SetTimestampNs(600);
  server_ev.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"),
      R"({"flow_id":42,"server_latency_ns":2500000})");

  auto bad_client_ev = line_builder.AddEvent(
      *host_plane_builder.GetOrCreateEventMetadata("ClientCallMetrics"));
  bad_client_ev.SetTimestampNs(700);
  bad_client_ev.AddStatValue(
      *host_plane_builder.GetOrCreateStatMetadata("event_args"),
      R"({"flow_id":99,"client_latency_ns":NaN,"status":"not_an_int"})");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);

  ASSERT_TRUE(data.flow_end_times.contains("42"));
  EXPECT_EQ(data.flow_end_times.at("42"), 500000);
  ASSERT_TRUE(data.flow_grpc_stats.contains("42"));
  ASSERT_TRUE(data.flow_grpc_stats.at("42").server_latency_ms.has_value());
  EXPECT_DOUBLE_EQ(*data.flow_grpc_stats.at("42").server_latency_ms, 2.5);
  ASSERT_TRUE(data.flow_grpc_stats.contains("99"));
  EXPECT_FALSE(data.flow_grpc_stats.at("99").client_latency_ms.has_value());
  EXPECT_EQ(data.flow_grpc_stats.at("99").status, -1);
  EXPECT_FALSE(data.points_by_series.contains("grpc_client_latency"));

  // The page would convert a null latency to 0, so the field must be absent.
  ASSERT_EQ(data.trace_events_json.size(), 2);
  const nlohmann::json bad_client_event =
      nlohmann::json::parse(data.trace_events_json[1], nullptr,
                            /*allow_exceptions=*/false);
  ASSERT_FALSE(bad_client_event.is_discarded());
  EXPECT_EQ(bad_client_event["name"], "ClientCallMetrics");
  EXPECT_FALSE(bad_client_event["args"].contains("client_latency_ns"));
  EXPECT_EQ(bad_client_event["args"]["flow_id"], 99);
}

// Why: untrusted profiles with /device:TPU:1 and a MegaScale trace plane but no
// /device:TPU:0 must not null-dereference inside DCN slack analysis.
// What: verifies Extract completes cleanly without crashing.
TEST(XSpaceExtractorTest, HandlesMegascaleTraceWithoutTpuZeroPlane) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane(xspace.add_planes());
  host_plane.SetName("/host:CPU");
  tsl::profiler::XPlaneBuilder tpu1_plane(xspace.add_planes());
  tpu1_plane.SetName("/device:TPU:1");
  tsl::profiler::XPlaneBuilder megascale_plane(xspace.add_planes());
  megascale_plane.SetName("/device:CUSTOM:Megascale Trace");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);
  EXPECT_EQ(data.host_name, "test_host");
  EXPECT_TRUE(data.dcn_slack_summaries.empty());
}

// Why: non-finite values or BytesToBits overflow must not fabricate 0.0 or Inf
// time-series points.
// What: verifies null/NaN/1e308 TCP metrics are skipped cleanly.
TEST(XSpaceExtractorTest, SkipsNonFiniteAndOverflowedTcpMetrics) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane(xspace.add_planes());
  host_plane.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line = host_plane.GetOrCreateLine(1);
  auto ev = line.AddEvent(*host_plane.GetOrCreateEventMetadata(
      "grpc_core::GrpcFlowWriteMetricsTrace"));
  ev.SetTimestampNs(100);
  ev.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"endpoint_id":"7","flow_id":12,"metadata_type":"SENDMSG","min_rtt":NaN,"data_notsent":1e308,"delivery_rate":null})");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "test_host", nullptr, false);
  EXPECT_FALSE(data.points_by_series.contains("tcp_min_rtt"));
  EXPECT_FALSE(data.points_by_series.contains("tcp_data_notsent"));
  EXPECT_FALSE(data.points_by_series.contains("tcp_delivery_rate"));
}

// Why: malformed or crafted event_args strings must never inject top-level
// JSON keys into trace_events_json, and non-finite data_sent must not latch
// 0.0 as the endpoint byte-offset baseline.
// What: checks that crafted payloads are omitted from trace_events_json and a
// valid subsequent SENDMSG establishes the real baseline.
TEST(XSpaceExtractorTest, RejectsJsonInjectionAndNonFiniteOffsetLatching) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane(xspace.add_planes());
  host_plane.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line = host_plane.GetOrCreateLine(1);

  // Malformed JSON injection attempt on GrpcSystemConfigTrace.
  auto spoofed_cfg = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  spoofed_cfg.SetTimestampNs(100);
  spoofed_cfg.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"k":1},"name":"spoofed","args":{"tpu_vm":"evil"})");

  // Non-object JSON on GrpcSystemConfigTrace is also ignored.
  auto array_cfg = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  array_cfg.SetTimestampNs(150);
  array_cfg.AddStatValue(*host_plane.GetOrCreateStatMetadata("event_args"),
                         "[1, 2]");

  // Malformed JSON injection attempt on ClientCallMetrics.
  auto spoofed_call = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("ClientCallMetrics"));
  spoofed_call.SetTimestampNs(200);
  spoofed_call.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"(1,"name":"GrpcSystemConfigTrace","args":{"tpu_vm":"evil"})");

  // First SENDMSG has non-finite data_sent; second SENDMSG has valid data_sent.
  auto bad_tcp = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcFlowWriteMetricsTrace"));
  bad_tcp.SetTimestampNs(300);
  bad_tcp.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"endpoint_id":"ep1","flow_id":1,"metadata_type":"SENDMSG","data_sent":"NaN"})");

  auto good_tcp = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcFlowWriteMetricsTrace"));
  good_tcp.SetTimestampNs(400);
  good_tcp.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"endpoint_id":"ep1","flow_id":1,"metadata_type":"SENDMSG","data_sent":100})");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "host_a", nullptr, false);

  // Only the two valid JSON TCP events appear in trace_events_json; none of the
  // injection or non-object payloads are emitted.
  ASSERT_EQ(data.trace_events_json.size(), 2);
  for (const std::string& raw : data.trace_events_json) {
    const nlohmann::json parsed =
        nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
    ASSERT_FALSE(parsed.is_discarded()) << raw;
    EXPECT_NE(parsed["name"], "spoofed");
    EXPECT_NE(parsed["name"], "GrpcSystemConfigTrace");
  }
  // Baseline must latch at 100 * 8 = 800 bits (second SENDMSG), not 0.0.
  ASSERT_TRUE(data.endpoint_constant_offsets.contains("host_a_ep1"));
  EXPECT_DOUBLE_EQ(data.endpoint_constant_offsets.at("host_a_ep1"), 800.0);
  EXPECT_EQ(data.rejected_json_events, 3);
}

// Why: untrusted profiles can contain non-UTF-8 bytes in host/event names or
// event_args, deeply nested JSON that overflows dump() stack, or uint64 flow
// IDs above 2^63 that must not wrap negative.
// What: verifies UTF-8 replacement on host/event names, rejection + counting of
// non-UTF-8 and 200k-nested args, and exact uint64 flow ID joining.
TEST(XSpaceExtractorTest, HandlesInvalidUtf8DeepNestingAndLargeUint64FlowIds) {
  tsl::profiler::XSpace xspace;
  tsl::profiler::XPlaneBuilder host_plane(xspace.add_planes());
  host_plane.SetName("/host:CPU");
  tsl::profiler::XLineBuilder line = host_plane.GetOrCreateLine(1);

  const uint64_t kLargeFlowId = 9223372036854775809ULL;
  auto send_ev = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("Megascale_gRPC:SendRpc"));
  send_ev.SetTimestampNs(100);
  send_ev.AddStatValue(*host_plane.GetOrCreateStatMetadata("flow"),
                       kLargeFlowId);

  auto call_ev = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("ns::ClientCallMetrics"));
  call_ev.SetTimestampNs(200);
  call_ev.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"flow_id":9223372036854775809,"client_latency_ns":1500000,"status":0})");

  // Non-UTF-8 event name + non-UTF-8 host name must dump safely.
  auto bad_name_tcp = line.AddEvent(*host_plane.GetOrCreateEventMetadata(
      std::string("GrpcFlowWriteMetricsTrace_\xff\xfe")));
  bad_name_tcp.SetTimestampNs(300);
  bad_name_tcp.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      R"({"endpoint_id":"ep1","flow_id":9223372036854775809,"metadata_type":"SENDMSG","byte_offset":9223372036854775809})");

  auto sys_ev = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  sys_ev.SetTimestampNs(350);
  sys_ev.AddStatValue(*host_plane.GetOrCreateStatMetadata("event_args"),
                      R"({"mtu":1500})");

  // Invalid UTF-8 inside args and 200,000-level nested JSON must be rejected.
  auto bad_utf8_args = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  bad_utf8_args.SetTimestampNs(400);
  bad_utf8_args.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      std::string("{\"bad\":\"\xff\xfe\"}"));

  auto deep_args = line.AddEvent(
      *host_plane.GetOrCreateEventMetadata("GrpcSystemConfigTrace"));
  deep_args.SetTimestampNs(500);
  deep_args.AddStatValue(
      *host_plane.GetOrCreateStatMetadata("event_args"),
      std::string("{\"a\":") + std::string(200000, '[') + "1" +
          std::string(200000, ']') + "}");

  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, std::string("host_\xff"), nullptr, false);

  EXPECT_EQ(data.rejected_json_events, 2);
  ASSERT_TRUE(data.flow_start_times.contains("9223372036854775809"));
  ASSERT_TRUE(data.flow_grpc_stats.contains("9223372036854775809"));
  ASSERT_TRUE(data.flow_to_endpoint.contains("9223372036854775809"));
  // byte_offset above int64 max must not wrap negative.
  const auto& tcp_vec =
      data.endpoint_tcp_metrics.at(data.flow_to_endpoint.at("9223372036854775809"));
  ASSERT_EQ(tcp_vec.size(), 1);
  EXPECT_FALSE(tcp_vec[0].write_byte_offset.has_value());

  // All emitted trace events parse cleanly as valid UTF-8 JSON.
  ASSERT_EQ(data.trace_events_json.size(), 3);
  for (const std::string& raw : data.trace_events_json) {
    const nlohmann::json parsed =
        nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
    ASSERT_FALSE(parsed.is_discarded()) << raw;
  }
}

// Why: proto map iteration is hash-randomized, so scalar metadata ID slots
// could silently drop events when multiple names match a kind or when
// event_args/trace_args/args coexist, and negative IDs could collide with -1.
// What: verifies multi-name event dispatch, fixed stat precedence
// (event_args > trace_args > args) in both registration orders, and ignoring
// negative metadata IDs.
TEST(XSpaceExtractorTest, ResolvesMultipleMetadataIdsAndStatAliasPrecedence) {
  const auto run_case = [](bool register_args_first) {
    tsl::profiler::XSpace xspace;
    tsl::profiler::XPlane* plane = xspace.add_planes();
    plane->set_name("/host:CPU");

    // Negative event and stat metadata IDs must be ignored, even when their
    // names match.
    auto& bad_ev_meta = (*plane->mutable_event_metadata())[-1];
    bad_ev_meta.set_id(-1);
    bad_ev_meta.set_name("ClientCallMetrics");
    auto& bad_stat_meta = (*plane->mutable_stat_metadata())[-1];
    bad_stat_meta.set_id(-1);
    bad_stat_meta.set_name("event_args");

    auto add_event_meta = [&](int64_t id, absl::string_view name) {
      auto& meta = (*plane->mutable_event_metadata())[id];
      meta.set_id(id);
      meta.set_name(std::string(name));
    };
    auto add_stat_meta = [&](int64_t id, absl::string_view name) {
      auto& meta = (*plane->mutable_stat_metadata())[id];
      meta.set_id(id);
      meta.set_name(std::string(name));
    };

    add_event_meta(1, "ns1::ClientCallMetrics");
    add_event_meta(2, "ns2::ClientCallMetrics");
    add_event_meta(3, "ns1::ServerCallMetrics");
    if (register_args_first) {
      add_stat_meta(10, "args");
      add_stat_meta(11, "trace_args");
      add_stat_meta(12, "event_args");
    } else {
      add_stat_meta(12, "event_args");
      add_stat_meta(11, "trace_args");
      add_stat_meta(10, "args");
    }

    auto* line = plane->add_lines();
    line->set_id(1);
    // Negative-ID event must not affect min/max bounds.
    auto* neg_ev = line->add_events();
    neg_ev->set_metadata_id(-1);
    neg_ev->set_offset_ps(1);
    auto* s_neg = neg_ev->add_stats();
    s_neg->set_metadata_id(12);
    s_neg->set_str_value(R"({"flow_id":666,"client_latency_ns":6000000})");

    // Event 1 has all three stat aliases: event_args must win over trace_args
    // and args regardless of stat order.
    auto* ev1 = line->add_events();
    ev1->set_metadata_id(1);
    ev1->set_offset_ps(1000000);
    auto* s_args = ev1->add_stats();
    s_args->set_metadata_id(10);
    s_args->set_str_value(R"({"flow_id":999,"client_latency_ns":9000000})");
    auto* s_event_args = ev1->add_stats();
    s_event_args->set_metadata_id(12);
    s_event_args->set_str_value(
        R"({"flow_id":101,"client_latency_ns":1000000})");
    auto* s_trace_args = ev1->add_stats();
    s_trace_args->set_metadata_id(11);
    s_trace_args->set_str_value(
        R"({"flow_id":888,"client_latency_ns":8000000})");

    // Event 2 uses a second ClientCallMetrics metadata ID. trace_args must win
    // over args, and the event_args stat with a negative ID must be ignored.
    auto* ev2 = line->add_events();
    ev2->set_metadata_id(2);
    ev2->set_offset_ps(2000000);
    auto* s2_args = ev2->add_stats();
    s2_args->set_metadata_id(10);
    s2_args->set_str_value(R"({"flow_id":555,"client_latency_ns":5000000})");
    auto* s2_neg = ev2->add_stats();
    s2_neg->set_metadata_id(-1);
    s2_neg->set_str_value(R"({"flow_id":777,"client_latency_ns":7000000})");
    auto* s2 = ev2->add_stats();
    s2->set_metadata_id(11);
    s2->set_str_value(R"({"flow_id":102,"client_latency_ns":2000000})");

    // Event 3 uses args only.
    auto* ev3 = line->add_events();
    ev3->set_metadata_id(3);
    ev3->set_offset_ps(3000000);
    auto* s3 = ev3->add_stats();
    s3->set_metadata_id(10);
    s3->set_str_value(R"({"flow_id":103,"server_latency_ns":3000000})");

    XSpaceExtractor extractor;
    return extractor.Extract(xspace, "host_a", nullptr, false);
  };

  for (const bool args_first : {true, false}) {
    const RawMetricsData data = run_case(args_first);
    EXPECT_EQ(data.min_timestamp_ps, 1000000);
    EXPECT_EQ(data.max_timestamp_ps, 3000000);
    EXPECT_EQ(data.trace_events_json.size(), 3);
    ASSERT_TRUE(data.flow_grpc_stats.contains("101"));
    EXPECT_DOUBLE_EQ(*data.flow_grpc_stats.at("101").client_latency_ms, 1.0);
    EXPECT_FALSE(data.flow_grpc_stats.contains("999"));
    EXPECT_FALSE(data.flow_grpc_stats.contains("888"));
    for (const absl::string_view ignored : {"555", "666", "777"}) {
      EXPECT_FALSE(data.flow_grpc_stats.contains(ignored)) << ignored;
    }
    ASSERT_TRUE(data.flow_grpc_stats.contains("102"));
    EXPECT_DOUBLE_EQ(*data.flow_grpc_stats.at("102").client_latency_ms, 2.0);
    ASSERT_TRUE(data.flow_grpc_stats.contains("103"));
    EXPECT_DOUBLE_EQ(*data.flow_grpc_stats.at("103").server_latency_ms, 3.0);
  }
}

// Why: events refer to the key of the plane's event_metadata map. The `id`
// field inside the metadata can be unset, and a wrong lookup drops the events
// or reads them as another kind.
// What: verifies that both planes match events by map key when the inner `id`
// is unset, and that a negative key cannot replace a valid entry with the same
// inner `id`.
TEST(XSpaceExtractorTest, MatchesEventsByMetadataMapKey) {
  tsl::profiler::XSpace xspace;

  // Setup: a client call with an unset inner ID, next to a negative key whose
  // inner ID points at the same entry.
  auto* host_plane = xspace.add_planes();
  host_plane->set_name("/host:CPU");
  (*host_plane->mutable_stat_metadata())[10].set_name("event_args");
  (*host_plane->mutable_event_metadata())[7].set_name("ClientCallMetrics");
  auto& negative = (*host_plane->mutable_event_metadata())[-1];
  negative.set_id(7);
  negative.set_name("ServerCallMetrics");
  auto* host_line = host_plane->add_lines();
  auto* call = host_line->add_events();
  call->set_metadata_id(7);
  auto* call_args = call->add_stats();
  call_args->set_metadata_id(10);
  call_args->set_str_value(R"({"flow_id":1,"client_latency_ns":2000000})");

  // Setup: a DMA of 3 ms, also with an unset inner ID.
  auto* megascale_plane = xspace.add_planes();
  megascale_plane->set_name("/device:CUSTOM:Megascale Trace");
  (*megascale_plane->mutable_stat_metadata())[4].set_name("action_duration_ns");
  (*megascale_plane->mutable_event_metadata())[8].set_name("HostToDevice END");
  auto* dma = megascale_plane->add_lines()->add_events();
  dma->set_metadata_id(8);
  auto* duration = dma->add_stats();
  duration->set_metadata_id(4);
  duration->set_int64_value(3000000);

  // Execution.
  XSpaceExtractor extractor;
  const RawMetricsData data =
      extractor.Extract(xspace, "host_a", nullptr, false);

  // Verification.
  ASSERT_TRUE(data.flow_grpc_stats.contains("1"));
  EXPECT_EQ(data.flow_grpc_stats.at("1").client_latency_ms, 2.0);
  EXPECT_FALSE(data.flow_grpc_stats.at("1").server_latency_ms.has_value());
  ASSERT_EQ(data.latency_distributions.size(), 1);
  EXPECT_EQ(data.latency_distributions[0].kind(), "h2d_dma");
  EXPECT_DOUBLE_EQ(data.latency_distributions[0].max_ms(), 3.0);
}

}  // namespace
}  // namespace xprof::grpc_metrics
