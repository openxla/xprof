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

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xprof/convert/grpc_metrics/grpc_metrics_types.h"
#include "xprof/convert/grpc_metrics/xspace_extractor.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"

namespace xprof::grpc_metrics {
namespace {

TEST(DatabasePopulatorTest, PopulatesDcnTransferDetails) {
  RawMetricsData data;
  data.host_name = "test_host";

  // Set up a flow.
  data.flow_start_times["123"] = {1000, "test_host"};
  data.flow_end_times["123"] = 2000;

  // Set up DCN details.
  DcnTransferDetails dcn_details;
  dcn_details.dcn_source_device_id = "100001";
  dcn_details.dcn_destination_device_id = "100002";
  dcn_details.dcn_launch_id = "3";
  dcn_details.dcn_loop_index = "4";
  dcn_details.dcn_chunk_index = "5";
  dcn_details.dcn_shard_range = "6-7";
  dcn_details.dcn_collective_label = "test_collective";
  dcn_details.raw_transfer_key = "test_key";

  data.flow_to_dcn_details["123"] = dcn_details;

  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  populator.Populate(std::move(data), &db);

  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).dcn_source_device_id(), "100001");
  EXPECT_EQ(db.top_stragglers(0).dcn_destination_device_id(), "100002");
  EXPECT_EQ(db.top_stragglers(0).dcn_launch_id(), "3");
  EXPECT_EQ(db.top_stragglers(0).dcn_loop_index(), "4");
  EXPECT_EQ(db.top_stragglers(0).dcn_chunk_index(), "5");
  EXPECT_EQ(db.top_stragglers(0).dcn_shard_range(), "6-7");
  EXPECT_EQ(db.top_stragglers(0).dcn_collective_label(), "test_collective");
  EXPECT_EQ(db.top_stragglers(0).raw_transfer_key(), "test_key");
}

// Tests prefix matching fallback for DCN slack summaries when rendezvous name
// has suffixes. Verifies that a base collective name in slack_map matches a
// suffixed rendezvous name.
TEST(DatabasePopulatorTest, PopulatesDcnSlackSummaryWithPrefixMatching) {
  // Setup.
  RawMetricsData data;
  data.host_name = "test_host";
  data.flow_start_times["123"] = {1000, "test_host"};
  data.flow_end_times["123"] = 2000;
  data.flow_to_rendezvous["123"] = "all-reduce.76_0_rs_0_sr_0_1";

  tensorflow::profiler::DcnSlackSummary summary;
  summary.set_rendezvous("all-reduce.76");
  summary.set_recv_op_name("all-reduce-recv");
  summary.set_slack_us(5000);
  summary.set_stall_duration_us(2000);
  data.dcn_slack_summaries.push_back(summary);

  // Execution.
  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  populator.Populate(std::move(data), &db);

  // Verification.
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).slack_time_ms(), 5.0);
  EXPECT_EQ(db.top_stragglers(0).tpu_stall_time_ms(), 2.0);
  EXPECT_EQ(db.top_stragglers(0).communication_overlap_ms(), 5.0);
  EXPECT_EQ(db.top_stragglers(0).hlo_collective_name(), "all-reduce-recv");
  EXPECT_EQ(db.top_stragglers(0).dcn_collective_label(), "all-reduce.76");
}

// TCP latency tests. The times come from a real profile where an
// 8,428,736-byte write needed two sendmsg() calls.
constexpr char kTcpFlowId[] = "282674346809085379";
constexpr char kTcpEndpointId[] = "test_host_[::ffff:192.0.2.1]:38044";
constexpr int64_t kTcpBaseNs = 1792002492620818970;
constexpr int64_t kNsPerMs = 1000000;

TcpMetrics MakeTcpEvent(absl::string_view type, int64_t offset_from_base_ns,
                        int64_t write_byte_offset,
                        absl::string_view flow_id = kTcpFlowId) {
  TcpMetrics metric{};
  metric.type = std::string(type);
  metric.kernel_timestamp_ns = kTcpBaseNs + offset_from_base_ns;
  metric.timestamp_ps = offset_from_base_ns * 1000;
  metric.write_byte_offset = write_byte_offset;
  metric.endpoint_id = kTcpEndpointId;
  metric.flow_ids = {std::string(flow_id)};
  return metric;
}

// Adds a flow with `chunk_bytes` (0 = unknown) to `data`.
void AddTcpFlow(absl::string_view flow_id, int64_t chunk_bytes,
                RawMetricsData& data) {
  const std::string id(flow_id);
  data.host_name = "test_host";
  data.flow_start_times[id] = {0, "test_host"};
  data.flow_end_times[id] = 100 * kNsPerMs * 1000;
  data.flow_to_endpoint[id] = kTcpEndpointId;
  if (chunk_bytes > 0) data.flow_buffer_sizes[id] = chunk_bytes;
}

xprof::GrpcStraggler FindStraggler(const xprof::GrpcMetricsDatabase& db,
                                   absl::string_view chunk_id) {
  for (const xprof::GrpcStraggler& straggler : db.top_stragglers()) {
    if (straggler.chunk_id() == chunk_id) return straggler;
  }
  ADD_FAILURE() << "No straggler for chunk " << chunk_id;
  return xprof::GrpcStraggler();
}

xprof::GrpcMetricsDatabase Populate(RawMetricsData data) {
  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  populator.Populate(std::move(data), &db);
  return db;
}

struct TcpLatencyCase {
  std::string name;
  std::vector<TcpMetrics> events;
  int64_t chunk_bytes;
  // Unset: no TCP latency.
  std::optional<double> latency_ms;
  bool incomplete;
};

class TcpLatencyTest : public testing::TestWithParam<TcpLatencyCase> {};

// Each case checks the TCP latency (first SENDMSG -> last ACK) and whether it
// is flagged as incomplete.
TEST_P(TcpLatencyTest, ComputesLatencyAndIncompleteFlag) {
  RawMetricsData data;
  AddTcpFlow(kTcpFlowId, GetParam().chunk_bytes, data);
  data.endpoint_tcp_metrics[kTcpEndpointId] = GetParam().events;

  const xprof::GrpcStraggler straggler =
      FindStraggler(Populate(std::move(data)), kTcpFlowId);

  ASSERT_EQ(straggler.has_ack_to_sendmsg_ms(),
            GetParam().latency_ms.has_value());
  if (GetParam().latency_ms.has_value()) {
    EXPECT_DOUBLE_EQ(straggler.ack_to_sendmsg_ms(), *GetParam().latency_ms);
  }
  EXPECT_EQ(straggler.tcp_latency_incomplete(), GetParam().incomplete);
  EXPECT_FALSE(straggler.tcp_write_shared());
}

TcpMetrics WithoutKernelTime(TcpMetrics metric) {
  metric.kernel_timestamp_ns.reset();
  return metric;
}

INSTANTIATE_TEST_SUITE_P(
    DatabasePopulatorTest, TcpLatencyTest,
    testing::ValuesIn(std::vector<TcpLatencyCase>{
        {"Complete",
         {MakeTcpEvent("SENDMSG", 0, 2064575),
          MakeTcpEvent("SCHEDULED", 10000, 63),
          MakeTcpEvent("ACKED", 5 * kNsPerMs, 2064575)},
         0,
         5.0,
         false},
        // Unsorted, two sendmsg() calls, both ACKs recorded.
        {"FirstSendmsgToLastAck",
         {MakeTcpEvent("ACKED", 60 * kNsPerMs, 8428735),
          MakeTcpEvent("SENDMSG", 44 * kNsPerMs, 8428735),
          MakeTcpEvent("ACKED", 28 * kNsPerMs, 2971647),
          MakeTcpEvent("SENDMSG", 0, 2971647)},
         0,
         60.0,
         false},
        // From the real profile: no ACK after the second SENDMSG.
        {"AckBeforeLastSendmsg",
         {MakeTcpEvent("SENDMSG", 51918, 2971647),
          MakeTcpEvent("ACKED", 28345434, 2971647),
          MakeTcpEvent("SENDMSG", 44475093, 8428735)},
         0,
         28.293516,
         true},
        {"AckDoesNotCoverLastByte",
         {MakeTcpEvent("SENDMSG", 0, 1000),
          MakeTcpEvent("SENDMSG", 1 * kNsPerMs, 2000),
          MakeTcpEvent("ACKED", 5 * kNsPerMs, 1000)},
         0,
         5.0,
         true},
        // The rest of the write went out without timestamps.
        {"WriteNotFinished",
         {MakeTcpEvent("SENDMSG", 0, 7862379),
          MakeTcpEvent("ACKED", 5 * kNsPerMs, 7862379)},
         8428544,
         5.0,
         true},
        {"WriteFinished",
         {MakeTcpEvent("SENDMSG", 0, 8428735),
          MakeTcpEvent("ACKED", 6 * kNsPerMs, 8428735)},
         8428544,
         6.0,
         false},
        // From the real profile: the only ACK is before the SENDMSG.
        {"NoAckAfterSendmsg",
         {MakeTcpEvent("ACKED", 16575145, 3369627),
          MakeTcpEvent("SENDMSG", 20310328, 8428735)},
         0,
         std::nullopt,
         false},
        // Kernel and profiler times are never subtracted.
        {"IgnoresEventsWithoutKernelTime",
         {WithoutKernelTime(MakeTcpEvent("SENDMSG", 0, 8428735)),
          MakeTcpEvent("ACKED", 5 * kNsPerMs, 8428735)},
         0,
         std::nullopt,
         false},
    }),
    [](const testing::TestParamInfo<TcpLatencyCase>& info) {
      return info.param.name;
    });

// RPCs A (3 MiB) and B (5 MiB) went out in one write; C alone in a later one.
// Every RPC in a write gets the write's events.
RawMetricsData MakeSharedWriteData(int64_t write_last_byte) {
  constexpr int64_t kMiB = 1024 * 1024;
  RawMetricsData data;
  AddTcpFlow("111", 3 * kMiB, data);
  AddTcpFlow("222", 5 * kMiB, data);
  AddTcpFlow("333", 1 * kMiB, data);
  std::vector<TcpMetrics>& events = data.endpoint_tcp_metrics[kTcpEndpointId];
  for (const absl::string_view flow_id : {"111", "222"}) {
    events.push_back(MakeTcpEvent("SENDMSG", 0, write_last_byte, flow_id));
    events.push_back(
        MakeTcpEvent("ACKED", 6 * kNsPerMs, write_last_byte, flow_id));
  }
  events.push_back(MakeTcpEvent("SENDMSG", 20 * kNsPerMs, 1048639, "333"));
  events.push_back(MakeTcpEvent("ACKED", 22 * kNsPerMs, 1048639, "333"));
  return data;
}

// RPCs in one write are flagged as shared, and the end-of-write check uses the
// size of all of them, not of one chunk.
TEST(DatabasePopulatorTest, TcpLatencyOfSharedWrites) {
  // The write is acked to its last byte (8 MiB plus two 64-byte headers).
  const xprof::GrpcMetricsDatabase complete =
      Populate(MakeSharedWriteData(8 * 1024 * 1024 + 2 * 64 - 1));
  // The only SENDMSG ends at 6,000,000 bytes, past either chunk alone.
  const xprof::GrpcMetricsDatabase unfinished =
      Populate(MakeSharedWriteData(5999999));

  for (const absl::string_view flow_id : {"111", "222"}) {
    const xprof::GrpcStraggler straggler = FindStraggler(complete, flow_id);
    EXPECT_DOUBLE_EQ(straggler.ack_to_sendmsg_ms(), 6.0) << flow_id;
    EXPECT_TRUE(straggler.tcp_write_shared()) << flow_id;
    EXPECT_FALSE(straggler.tcp_latency_incomplete()) << flow_id;
    EXPECT_TRUE(FindStraggler(unfinished, flow_id).tcp_latency_incomplete())
        << flow_id;
  }
  const xprof::GrpcStraggler other = FindStraggler(complete, "333");
  EXPECT_DOUBLE_EQ(other.ack_to_sendmsg_ms(), 2.0);
  EXPECT_FALSE(other.tcp_write_shared());
}

TEST(DatabasePopulatorTest, HandlesEmptyInputAndLongestPrefixTieBreak) {
  const xprof::GrpcMetricsDatabase empty_db = Populate(RawMetricsData{});
  EXPECT_EQ(empty_db.top_stragglers_size(), 0);
  EXPECT_EQ(empty_db.chunk_latency_series_size(), 0);

  RawMetricsData data;
  data.host_name = "test_host";
  data.flow_start_times["1"] = {1000, "test_host"};
  data.flow_end_times["1"] = 2000;
  data.flow_to_rendezvous["1"] = "all_reduce_v2_step_0";

  tensorflow::profiler::DcnSlackSummary short_summary;
  short_summary.set_rendezvous("all_reduce");
  short_summary.set_recv_op_name("short-recv");
  short_summary.set_slack_us(1000);
  tensorflow::profiler::DcnSlackSummary long_summary;
  long_summary.set_rendezvous("all_reduce_v2");
  long_summary.set_recv_op_name("long-recv");
  long_summary.set_slack_us(9000);
  data.dcn_slack_summaries.push_back(short_summary);
  data.dcn_slack_summaries.push_back(long_summary);

  const xprof::GrpcMetricsDatabase db = Populate(std::move(data));
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).hlo_collective_name(), "long-recv");
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).slack_time_ms(), 9.0);
}

// Why: a slack summary without a rendezvous name must not become the prefix of
// every name that starts with '_'.
// What: checks that such a flow keeps its own name and gets no slack values.
TEST(DatabasePopulatorTest, EmptyRendezvousNeverMatchesAsPrefix) {
  RawMetricsData data;
  data.host_name = "test_host";
  data.flow_start_times["1"] = {1000, "test_host"};
  data.flow_end_times["1"] = 2000;
  data.flow_to_rendezvous["1"] = "_unnamed_0";
  tensorflow::profiler::DcnSlackSummary unnamed_summary;
  unnamed_summary.set_recv_op_name("unrelated-recv");
  unnamed_summary.set_slack_us(7000);
  data.dcn_slack_summaries.push_back(unnamed_summary);

  const xprof::GrpcMetricsDatabase db = Populate(std::move(data));

  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).hlo_collective_name(), "_unnamed_0");
  EXPECT_FALSE(db.top_stragglers(0).has_slack_time_ms());
}

// Why: an unknown status must not look like an error on the page, and a zero or
// negative server latency must not overwrite the valid one of another host.
// What: checks the straggler status and the exported server latencies.
TEST(DatabasePopulatorTest, SkipsUnknownStatusAndNonPositiveServerLatency) {
  RawMetricsData data;
  data.host_name = "test_host";
  data.flow_start_times["unknown"] = {1000, "test_host"};
  data.flow_start_times["failed"] = {1000, "test_host"};
  data.flow_grpc_stats["unknown"].status = -1;
  data.flow_grpc_stats["failed"].status = 14;
  data.flow_grpc_stats["zero"].server_latency_ms = 0.0;
  data.flow_grpc_stats["negative"].server_latency_ms = -3.0;
  data.flow_grpc_stats["positive"].server_latency_ms = 2.5;

  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  const GrpcMetricsParseResults results =
      populator.Populate(std::move(data), &db);

  EXPECT_EQ(FindStraggler(db, "unknown").grpc_status(), 0);
  EXPECT_EQ(FindStraggler(db, "failed").grpc_status(), 14);
  EXPECT_THAT(results.server_latencies,
              testing::UnorderedElementsAre(testing::Pair("positive", 2.5)));
}

// Why: converting an out-of-range double to int64_t is undefined behavior, and
// a latency that overflows must stay the largest one instead of becoming 0.
// What: checks the limits of the conversion and a flow with a huge latency.
TEST(DatabasePopulatorTest, SaturatesOutOfRangeLatencies) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(SaturatingDoubleToInt64(-1.5), -1);
  EXPECT_EQ(SaturatingDoubleToInt64(9223372036854774784.0), kMax - 1023);
  EXPECT_EQ(SaturatingDoubleToInt64(9223372036854775808.0), kMax);
  EXPECT_EQ(SaturatingDoubleToInt64(-1e300),
            std::numeric_limits<int64_t>::min());
  EXPECT_EQ(SaturatingDoubleToInt64(kInf), std::nullopt);
  EXPECT_EQ(SaturatingDoubleToInt64(std::nan("")), std::nullopt);

  RawMetricsData data;
  data.host_name = "test_host";
  data.min_timestamp_ps = 0;
  data.flow_grpc_stats["large"].client_latency_ms = 1e20;
  data.flow_grpc_stats["overflow"].client_latency_ms = 1e300;
  const xprof::GrpcMetricsDatabase db = Populate(std::move(data));
  EXPECT_DOUBLE_EQ(FindStraggler(db, "large").latency_ms(), kMax / 1e9);
  EXPECT_DOUBLE_EQ(FindStraggler(db, "overflow").latency_ms(), kMax / 1e9);
}

TEST(DatabasePopulatorTest, CopiesAndAccumulatesRpcSizeCounts) {
  RawMetricsData host0_data;
  host0_data.host_name = "host-0";
  host0_data.rpc_size_counts = {{4096, 2}, {8388608, 1}};

  RawMetricsData host1_data;
  host1_data.host_name = "host-1";
  host1_data.rpc_size_counts = {{4096, 3}, {65536, 5}};

  xprof::GrpcMetricsDatabase db;
  DatabasePopulator host0_populator;
  host0_populator.Populate(std::move(host0_data), &db);

  EXPECT_THAT(db.rpc_size_counts(),
              testing::UnorderedElementsAre(testing::Pair(4096, 2),
                                            testing::Pair(8388608, 1)));

  DatabasePopulator host1_populator;
  host1_populator.Populate(std::move(host1_data), &db);

  EXPECT_THAT(db.rpc_size_counts(),
              testing::UnorderedElementsAre(testing::Pair(4096, 5),
                                            testing::Pair(65536, 5),
                                            testing::Pair(8388608, 1)));
}

// Why: callers tell the user that events were skipped, which is otherwise
// invisible in the exported metrics.
// What: verifies that the count of rejected events reaches the parse results.
TEST(DatabasePopulatorTest, ReturnsRejectedJsonEventCount) {
  RawMetricsData data;
  data.host_name = "test_host";
  data.rejected_json_events = 3;

  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  const GrpcMetricsParseResults results =
      populator.Populate(std::move(data), &db);

  EXPECT_EQ(results.rejected_json_events, 3);
}

TEST(DatabasePopulatorTest, PopulatesLatencyDistributions) {
  RawMetricsData data;
  data.host_name = "test_host";

  xprof::LatencyDistribution h2d;
  h2d.set_kind("h2d_dma");
  h2d.set_tpu_vm("test_host");
  h2d.set_count(3);
  h2d.set_min_ms(0.25);
  h2d.set_max_ms(1.5);
  h2d.add_bin_indices(200);
  h2d.add_bin_counts(1);
  h2d.add_bin_indices(240);
  h2d.add_bin_counts(2);
  data.latency_distributions.push_back(h2d);

  xprof::LatencyDistribution network;
  network.set_kind("network_transport");
  network.set_tpu_vm("test_host");
  network.set_count(1);
  network.set_min_ms(4.0);
  network.set_max_ms(4.0);
  network.add_bin_indices(260);
  network.add_bin_counts(1);
  data.latency_distributions.push_back(network);

  const xprof::GrpcMetricsDatabase db = Populate(std::move(data));

  ASSERT_EQ(db.latency_bin_upper_ms_size(), kLatencyBins);
  EXPECT_DOUBLE_EQ(db.latency_bin_upper_ms(0), LatencyBinUpperMs(0));
  EXPECT_DOUBLE_EQ(db.latency_bin_upper_ms(kLatencyBins - 1),
                   LatencyBinUpperMs(kLatencyBins - 1));
  ASSERT_EQ(db.latency_distributions_size(), 2);

  const xprof::LatencyDistribution& got_h2d = db.latency_distributions(0);
  EXPECT_EQ(got_h2d.kind(), "h2d_dma");
  EXPECT_EQ(got_h2d.tpu_vm(), "test_host");
  EXPECT_EQ(got_h2d.count(), 3);
  EXPECT_DOUBLE_EQ(got_h2d.min_ms(), 0.25);
  EXPECT_DOUBLE_EQ(got_h2d.max_ms(), 1.5);
  ASSERT_EQ(got_h2d.bin_indices_size(), 2);
  ASSERT_EQ(got_h2d.bin_counts_size(), 2);
  EXPECT_EQ(got_h2d.bin_indices(0), 200);
  EXPECT_EQ(got_h2d.bin_counts(0), 1);
  EXPECT_EQ(got_h2d.bin_indices(1), 240);
  EXPECT_EQ(got_h2d.bin_counts(1), 2);

  const xprof::LatencyDistribution& got_network = db.latency_distributions(1);
  EXPECT_EQ(got_network.kind(), "network_transport");
  EXPECT_EQ(got_network.tpu_vm(), "test_host");
  EXPECT_EQ(got_network.count(), 1);
  EXPECT_DOUBLE_EQ(got_network.min_ms(), 4.0);
  EXPECT_DOUBLE_EQ(got_network.max_ms(), 4.0);
  ASSERT_EQ(got_network.bin_indices_size(), 1);
  ASSERT_EQ(got_network.bin_counts_size(), 1);
  EXPECT_EQ(got_network.bin_indices(0), 260);
  EXPECT_EQ(got_network.bin_counts(0), 1);
}

// Verifies that a direct caller passing NaN client_latency_ms does not create
// a zero-duration flow and still lets the TCP timestamps fallback supply it.
TEST(DatabasePopulatorTest, SkipsNanClientLatencyAndFallsBackToTcp) {
  RawMetricsData data;
  data.host_name = "test_host";
  data.min_timestamp_ps = 1000000000LL;
  data.max_timestamp_ps = 5000000000LL;
  data.flow_grpc_stats["flow_nan"].client_latency_ms =
      std::numeric_limits<double>::quiet_NaN();
  data.endpoint_tcp_metrics["test_host_ep1"] = {
      TcpMetrics{1000000, 1000000000LL, "SENDMSG", "test_host_ep1",
                 {"flow_nan"}, 0},
      TcpMetrics{3000000, 3000000000LL, "ACKED", "test_host_ep1", {"flow_nan"},
                 1024},
  };

  xprof::GrpcMetricsDatabase db;
  DatabasePopulator populator;
  populator.Populate(std::move(data), &db);

  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).chunk_id(), "flow_nan");
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).latency_ms(), 2.0);
}

}  // namespace
}  // namespace xprof::grpc_metrics
