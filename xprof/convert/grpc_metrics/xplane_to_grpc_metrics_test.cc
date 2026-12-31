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
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/grpc_metrics/xspace_extractor.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xspace_to_dcn_slack_analysis.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/grpc_metrics.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace xprof::grpc_metrics {
namespace {

using ::tensorflow::profiler::GetSystemTopology;
using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::Topology;
using ::tensorflow::profiler::XSpace;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XPlaneBuilder;

// Adds an event named `event_name` at `timestamp_ps` to line 0 of `plane`.
XEventBuilder AddEvent(XPlaneBuilder* plane, absl::string_view event_name,
                       int64_t timestamp_ps) {
  XEventBuilder event = plane->GetOrCreateLine(0).AddEvent(
      *plane->GetOrCreateEventMetadata(event_name));
  event.SetTimestampPs(timestamp_ps);
  return event;
}

// Returns an XSpace whose host plane has one event named `event_name`.
XSpace XSpaceWithHostEvent(absl::string_view event_name) {
  XSpace xspace;
  XPlaneBuilder host_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      &xspace, tsl::profiler::kHostThreadsPlaneName));
  AddEvent(&host_plane, event_name, 1000);
  return xspace;
}

// Adds one event to the MegaScale trace plane of `xspace`, without which the
// cached DCN slack is not used.
void AddMegascaleTraceEvent(XSpace* xspace) {
  XPlaneBuilder plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace, kMegascaleTracePlaneName));
  AddEvent(&plane, "NetworkReceive END", 1000);
}

// Why: the tool list shows the DCN Analyzer only for profiles that have its
// events.
// What: checks the events that count and that other events do not.
TEST(HasGrpcMetricsEventsTest, DetectsGrpcAndTcpFlowEvents) {
  // Setup.
  const XSpace with_send_rpc = XSpaceWithHostEvent("Megascale_gRPC:SendRpc");
  const XSpace with_tcp_write =
      XSpaceWithHostEvent("GrpcFlowWriteMetricsTrace");
  const XSpace with_other_event = XSpaceWithHostEvent("SomeOtherEvent");
  const XSpace empty_xspace;

  // Execution and verification.
  EXPECT_TRUE(HasGrpcMetricsEvents(with_send_rpc));
  EXPECT_TRUE(HasGrpcMetricsEvents(with_tcp_write));
  EXPECT_FALSE(HasGrpcMetricsEvents(with_other_event));
  EXPECT_FALSE(HasGrpcMetricsEvents(empty_xspace));
}

// Why: the DCN slack analysis uses the system topology when the profile has
// one.
// What: checks that the topology is read from the Task Environment plane and
// that a profile without it gives std::nullopt.
TEST(GetSystemTopologyTest, ReadsTopologyStatWhenPresent) {
  // Setup.
  Topology expected_topology;
  expected_topology.mutable_host_bounds()->set_x(2);
  expected_topology.mutable_chips_per_host_bounds()->set_y(4);
  XSpace with_topology;
  XPlaneBuilder task_env_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      &with_topology, tsl::profiler::kTaskEnvPlaneName));
  task_env_plane.AddStatValue(
      *task_env_plane.GetOrCreateStatMetadata("system_topology"),
      expected_topology);
  const XSpace without_topology;

  // Execution.
  const std::optional<Topology> topology = GetSystemTopology(with_topology);

  // Verification.
  ASSERT_TRUE(topology.has_value());
  EXPECT_EQ(topology->host_bounds().x(), 2);
  EXPECT_EQ(topology->chips_per_host_bounds().y(), 4);
  EXPECT_FALSE(GetSystemTopology(without_topology).has_value());

  // A later topology that cannot be parsed wins over the earlier one.
  XSpace with_broken_topology = with_topology;
  tsl::profiler::XStat& broken_stat =
      *with_broken_topology.mutable_planes(0)->add_stats();
  broken_stat = with_topology.planes(0).stats(0);
  broken_stat.set_bytes_value("\xff");
  EXPECT_FALSE(GetSystemTopology(with_broken_topology).has_value());
}

// Why: the tool must finish each host, merge the hosts and then match
// stragglers across hosts.
// What: host A sends chunk 123 and host B records its server latency; the
// merged JSON has one straggler from host A with host B's server latency.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest, MergesHostsAndMatchesLatency) {
  // Setup.
  auto host_a = std::make_unique<XSpace>();
  XPlaneBuilder host_a_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      host_a.get(), tsl::profiler::kHostThreadsPlaneName));
  const tsl::profiler::XStatMetadata& flow_stat =
      *host_a_plane.GetOrCreateStatMetadata("flow");
  AddEvent(&host_a_plane, "Megascale_gRPC:SendRpc", 1000000000)
      .AddStatValue(flow_stat, uint64_t{123});
  AddEvent(&host_a_plane, "Megascale_gRPC:SendRpcDone", 3000000000)
      .AddStatValue(flow_stat, uint64_t{123});

  auto host_b = std::make_unique<XSpace>();
  XPlaneBuilder host_b_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      host_b.get(), tsl::profiler::kHostThreadsPlaneName));
  AddEvent(&host_b_plane, "grpc_core::TestServerFilter::ServerCallMetrics",
           1100000000)
      .AddStatValue(*host_b_plane.GetOrCreateStatMetadata("args"),
                    R"({"flow_id":123, "server_latency_ns":5000000})");

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(host_a));
  xspaces.push_back(std::move(host_b));
  absl::StatusOr<SessionSnapshot> session_snapshot =
      SessionSnapshot::Create({"ram://grpc_metrics_test/host_a.xplane.pb",
                               "ram://grpc_metrics_test/host_b.xplane.pb"},
                              std::move(xspaces));
  ASSERT_TRUE(session_snapshot.ok()) << session_snapshot.status();

  // Execution.
  const absl::StatusOr<std::string> json =
      ConvertMultiXSpacesToGrpcMetricsJson(*session_snapshot);

  // Verification.
  ASSERT_TRUE(json.ok()) << json.status();
  xprof::GrpcMetricsDatabase db;
  ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).chunk_id(), "123");
  EXPECT_EQ(db.top_stragglers(0).tpu_vm(), "host_a");
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).latency_ms(), 2.0);
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).grpc_server_latency_ms(), 5.0);
  EXPECT_EQ(db.unmatched_server_latencies_size(), 0);
  ASSERT_EQ(db.trace_events_json_size(), 1);
  EXPECT_TRUE(absl::StrContains(
      db.trace_events_json(0),
      "\"grpc_core::TestServerFilter::ServerCallMetrics\""));
}

// Why: malformed JSON events must be counted into one sanitized warning per
// affected host without leaking raw payload bytes or dropping valid siblings.
// What: checks one malformed event plus one valid event on host_a.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     SurfacesSanitizedWarningForMalformedJsonEvents) {
  auto host_a = std::make_unique<XSpace>();
  XPlaneBuilder host_a_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      host_a.get(), tsl::profiler::kHostThreadsPlaneName));
  const tsl::profiler::XStatMetadata& args_stat =
      *host_a_plane.GetOrCreateStatMetadata("event_args");
  AddEvent(&host_a_plane, "ClientCallMetrics", 1000000000)
      .AddStatValue(args_stat, R"({"flow_id":1,"client_latency_ns":2000000})");
  AddEvent(&host_a_plane, "ClientCallMetrics", 2000000000)
      .AddStatValue(args_stat, R"({"broken":"SECRET_RAW_PAYLOAD")");

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(host_a));
  absl::StatusOr<SessionSnapshot> snapshot = SessionSnapshot::Create(
      {"ram://grpc_metrics_bad_json/host_a.xplane.pb"}, std::move(xspaces));
  ASSERT_TRUE(snapshot.ok()) << snapshot.status();

  const absl::StatusOr<std::string> json =
      ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
  ASSERT_TRUE(json.ok()) << json.status();
  xprof::GrpcMetricsDatabase db;
  ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).chunk_id(), "1");
  ASSERT_EQ(db.warnings_size(), 1);
  EXPECT_TRUE(absl::StrContains(db.warnings(0), "1 malformed JSON"));
  EXPECT_TRUE(absl::StrContains(db.warnings(0), "host_a"));
  EXPECT_FALSE(absl::StrContains(db.warnings(0), "SECRET_RAW_PAYLOAD"));
}

// Why: cache lookups must handle misses, empty NO_HOST markers, explicit
// hostless entries, and reject reserved host identifiers like ALL_HOSTS.
// What: exercises each cache path in ConvertMultiXSpacesToGrpcMetricsJson.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     HandlesCacheMissEmptyMarkerHostlessAndReservedHostnames) {
  auto make_flow_xspace = []() {
    auto host = std::make_unique<XSpace>();
    XPlaneBuilder host_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
        host.get(), tsl::profiler::kHostThreadsPlaneName));
    const tsl::profiler::XStatMetadata& flow_stat =
        *host_plane.GetOrCreateStatMetadata("flow");
    const tsl::profiler::XStatMetadata& key_stat =
        *host_plane.GetOrCreateStatMetadata("key");
    auto ev_start = AddEvent(&host_plane, "Megascale_gRPC:SendRpc", 1000000000);
    ev_start.AddStatValue(flow_stat, uint64_t{55});
    ev_start.AddStatValue(key_stat, "all-reduce.1_0_1_0_0_0");
    AddEvent(&host_plane, "Megascale_gRPC:SendRpcDone", 2000000000)
        .AddStatValue(flow_stat, uint64_t{55});
    AddMegascaleTraceEvent(host.get());
    return host;
  };

  // 1) Empty cache marker (NO_HOST.dcn_collective_stats.pb) fast path.
  {
    const std::string dir = "ram://grpc_metrics_empty_cache";
    const std::string host_path = dir + "/host_a.xplane.pb";
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path,
                              *make_flow_xspace())
            .ok());
    absl::StatusOr<SessionSnapshot> snapshot =
        SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
    ASSERT_TRUE(snapshot.ok()) << snapshot.status();
    tensorflow::profiler::DcnSlackAnalysis empty_slack;
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kNoHostIdentifier, empty_slack)
            .ok());
    // A stale per-host file must not be read when the marker is there.
    tensorflow::profiler::DcnSlackAnalysis stale_slack;
    auto* summary = stale_slack.add_dcn_slack_summary();
    summary->set_rendezvous("all-reduce.1");
    summary->set_recv_op_name("stale-host-file");
    summary->set_slack_us(99000);
    summary->set_occurrences(1);
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                "host_a", stale_slack)
            .ok());
    const absl::StatusOr<std::string> json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(json.ok()) << json.status();
    xprof::GrpcMetricsDatabase db;
    ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
    ASSERT_EQ(db.top_stragglers_size(), 1);
    EXPECT_NE(db.top_stragglers(0).hlo_collective_name(), "stale-host-file");
    EXPECT_FALSE(db.top_stragglers(0).has_slack_time_ms());
  }

  // 2) Explicit hostless entry (`.xplane.pb`) reuses `.dcn_collective_stats.pb`.
  {
    const std::string dir = "ram://grpc_metrics_hostless_cache";
    const std::string host_path = dir + "/.xplane.pb";
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path,
                              *make_flow_xspace())
            .ok());
    absl::StatusOr<SessionSnapshot> snapshot =
        SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
    ASSERT_TRUE(snapshot.ok()) << snapshot.status();
    tensorflow::profiler::DcnSlackAnalysis cached_slack;
    auto* summary = cached_slack.add_dcn_slack_summary();
    summary->set_rendezvous("all-reduce.1");
    summary->set_recv_op_name("all-reduce-done.1");
    summary->set_slack_us(3000);
    summary->set_stall_duration_us(7000);
    summary->set_occurrences(1);
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kAllHostsIdentifier, cached_slack)
            .ok());
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS, "",
                cached_slack)
            .ok());
    const absl::StatusOr<std::string> json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(json.ok()) << json.status();
    xprof::GrpcMetricsDatabase db;
    ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
    ASSERT_EQ(db.top_stragglers_size(), 1);
    EXPECT_DOUBLE_EQ(db.top_stragglers(0).slack_time_ms(), 3.0);
  }

  // 3) Reserved hostname ALL_HOSTS must not read ALL_HOSTS.dcn_collective_stats.pb
  //    as a per-host cache entry; falls back cleanly to computing from XSpace.
  {
    const std::string dir = "ram://grpc_metrics_reserved_host";
    const std::string host_path = dir + "/ALL_HOSTS.xplane.pb";
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path,
                              *make_flow_xspace())
            .ok());
    absl::StatusOr<SessionSnapshot> snapshot =
        SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
    ASSERT_TRUE(snapshot.ok()) << snapshot.status();
    tensorflow::profiler::DcnSlackAnalysis sentinel_slack;
    auto* summary = sentinel_slack.add_dcn_slack_summary();
    summary->set_rendezvous("all-reduce.1");
    summary->set_recv_op_name("poisoned-aggregate");
    summary->set_slack_us(99000);
    summary->set_occurrences(1);
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kAllHostsIdentifier, sentinel_slack)
            .ok());
    const absl::StatusOr<std::string> json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(json.ok()) << json.status();
    xprof::GrpcMetricsDatabase db;
    ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
    ASSERT_EQ(db.top_stragglers_size(), 1);
    EXPECT_NE(db.top_stragglers(0).hlo_collective_name(), "poisoned-aggregate");
    EXPECT_DOUBLE_EQ(db.top_stragglers(0).slack_time_ms(), 0.0);
  }

  // 3b) Reserved hostname NO_HOST must not read NO_HOST.dcn_collective_stats.pb
  //     even when an ALL_HOSTS marker is present in the run directory.
  {
    const std::string dir = "ram://grpc_metrics_reserved_no_host";
    const std::string host_path = dir + "/NO_HOST.xplane.pb";
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path,
                              *make_flow_xspace())
            .ok());
    absl::StatusOr<SessionSnapshot> snapshot =
        SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
    ASSERT_TRUE(snapshot.ok()) << snapshot.status();
    tensorflow::profiler::DcnSlackAnalysis marker_slack;
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kAllHostsIdentifier, marker_slack)
            .ok());
    tensorflow::profiler::DcnSlackAnalysis poisoned_no_host_slack;
    auto* summary = poisoned_no_host_slack.add_dcn_slack_summary();
    summary->set_rendezvous("all-reduce.1");
    summary->set_recv_op_name("poisoned-no-host");
    summary->set_slack_us(99000);
    summary->set_occurrences(1);
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kNoHostIdentifier, poisoned_no_host_slack)
            .ok());
    const absl::StatusOr<std::string> json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(json.ok()) << json.status();
    xprof::GrpcMetricsDatabase db;
    ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
    ASSERT_EQ(db.top_stragglers_size(), 1);
    EXPECT_EQ(db.top_stragglers(0).chunk_id(), "55");
    EXPECT_NE(db.top_stragglers(0).hlo_collective_name(), "poisoned-no-host");
    EXPECT_DOUBLE_EQ(db.top_stragglers(0).slack_time_ms(), 0.0);
  }

  // 4) Per-host cache miss (ALL_HOSTS marker exists, host_a file missing) falls
  //    back to computing without failing.
  {
    const std::string dir = "ram://grpc_metrics_cache_miss";
    const std::string host_path = dir + "/host_a.xplane.pb";
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path,
                              *make_flow_xspace())
            .ok());
    absl::StatusOr<SessionSnapshot> snapshot =
        SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
    ASSERT_TRUE(snapshot.ok()) << snapshot.status();
    tensorflow::profiler::DcnSlackAnalysis aggregate_only;
    ASSERT_TRUE(
        snapshot
            ->WriteBinaryProto(
                tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                tensorflow::profiler::kAllHostsIdentifier, aggregate_only)
            .ok());
    const absl::StatusOr<std::string> json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(json.ok()) << json.status();
  }
}

// Why: an empty host without /host:CPU must still return valid empty JSON.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     HostWithoutHostPlaneReturnsEmptyJson) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::make_unique<XSpace>());
  absl::StatusOr<SessionSnapshot> session_snapshot = SessionSnapshot::Create(
      {"ram://grpc_metrics_empty/host_a.xplane.pb"}, std::move(xspaces));
  ASSERT_TRUE(session_snapshot.ok()) << session_snapshot.status();

  const absl::StatusOr<std::string> json =
      ConvertMultiXSpacesToGrpcMetricsJson(*session_snapshot);
  ASSERT_TRUE(json.ok()) << json.status();
  EXPECT_EQ(*json, "{}");
}

// Why: unreadable hosts must be surfaced via warnings while keeping readable
// hosts, and failing all hosts must return an error.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     SurfacesSkippedUnreadableHostAndFailsWhenAllUnreadable) {
  // Missing ram:// files trigger a read error inside GetXSpace.
  absl::StatusOr<SessionSnapshot> all_missing = SessionSnapshot::Create(
      {"ram://grpc_metrics_missing_dir/missing_host.xplane.pb"},
      /*xspaces=*/std::nullopt);
  ASSERT_TRUE(all_missing.ok()) << all_missing.status();
  EXPECT_FALSE(ConvertMultiXSpacesToGrpcMetricsJson(*all_missing).ok());

  // One readable host + one unreadable host keeps the readable host and records
  // a warning.
  auto host_a = std::make_unique<XSpace>();
  XPlaneBuilder host_a_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      host_a.get(), tsl::profiler::kHostThreadsPlaneName));
  const tsl::profiler::XStatMetadata& flow_stat =
      *host_a_plane.GetOrCreateStatMetadata("flow");
  AddEvent(&host_a_plane, "Megascale_gRPC:SendRpc", 1000000000)
      .AddStatValue(flow_stat, uint64_t{77});
  AddEvent(&host_a_plane, "Megascale_gRPC:SendRpcDone", 2000000000)
      .AddStatValue(flow_stat, uint64_t{77});
  const std::string readable_path =
      "ram://grpc_metrics_partial/host_a.xplane.pb";
  ASSERT_TRUE(
      tsl::WriteBinaryProto(tsl::Env::Default(), readable_path, *host_a).ok());

  absl::StatusOr<SessionSnapshot> partial_snapshot = SessionSnapshot::Create(
      {readable_path, "ram://grpc_metrics_partial/missing_b.xplane.pb"},
      /*xspaces=*/std::nullopt);
  ASSERT_TRUE(partial_snapshot.ok()) << partial_snapshot.status();

  const absl::StatusOr<std::string> json =
      ConvertMultiXSpacesToGrpcMetricsJson(*partial_snapshot);
  ASSERT_TRUE(json.ok()) << json.status();
  xprof::GrpcMetricsDatabase db;
  ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).chunk_id(), "77");
  ASSERT_EQ(db.warnings_size(), 1);
  EXPECT_TRUE(absl::StrContains(db.warnings(0), "missing_b"));
  EXPECT_FALSE(absl::StrContains(db.warnings(0), "ram://"));
}

// Why: when DCN collective stats are already cached on disk, the converter must
// reuse them directly without re-running DCN slack analysis.
// What: writes a cached DcnSlackAnalysis for host_a + ALL_HOSTS marker and
// verifies slack/stall totals appear on the matching flow.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     ReusesPreExistingCachedDcnSlackAnalysis) {
  auto host_a = std::make_unique<XSpace>();
  XPlaneBuilder host_a_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
      host_a.get(), tsl::profiler::kHostThreadsPlaneName));
  const tsl::profiler::XStatMetadata& flow_stat =
      *host_a_plane.GetOrCreateStatMetadata("flow");
  const tsl::profiler::XStatMetadata& key_stat =
      *host_a_plane.GetOrCreateStatMetadata("key");
  auto ev_start = AddEvent(&host_a_plane, "Megascale_gRPC:SendRpc", 1000000000);
  ev_start.AddStatValue(flow_stat, uint64_t{88});
  ev_start.AddStatValue(key_stat,
                        "all-reduce.1_0_1_0_0_0");
  AddEvent(&host_a_plane, "Megascale_gRPC:SendRpcDone", 2000000000)
      .AddStatValue(flow_stat, uint64_t{88});
  // The cache has slack for each of the three hosts, but the extractor only
  // finds DCN slack through a MegaScale trace plane that has events.
  auto host_without_plane = std::make_unique<XSpace>(*host_a);
  auto host_with_empty_plane = std::make_unique<XSpace>(*host_a);
  tsl::profiler::FindOrAddMutablePlaneWithName(host_with_empty_plane.get(),
                                               kMegascaleTracePlaneName);
  AddMegascaleTraceEvent(host_a.get());

  const std::string dir = "ram://grpc_metrics_cached_slack";
  const std::string host_path = dir + "/host_a.xplane.pb";
  ASSERT_TRUE(
      tsl::WriteBinaryProto(tsl::Env::Default(), host_path, *host_a).ok());

  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt);
  ASSERT_TRUE(snapshot.ok()) << snapshot.status();

  tensorflow::profiler::DcnSlackAnalysis cached_slack;
  auto* summary = cached_slack.add_dcn_slack_summary();
  summary->set_rendezvous("all-reduce.1");
  summary->set_recv_op_name("all-reduce-done.1");
  summary->set_slack_us(4000);
  summary->set_stall_duration_us(6000);
  summary->set_occurrences(1);
  ASSERT_TRUE(snapshot
                  ->WriteBinaryProto(
                      tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                      tensorflow::profiler::kAllHostsIdentifier, cached_slack)
                  .ok());
  ASSERT_TRUE(snapshot
                  ->WriteBinaryProto(
                      tensorflow::profiler::StoredDataType::DCN_COLLECTIVE_STATS,
                      "host_a", cached_slack)
                  .ok());

  const absl::StatusOr<std::string> json =
      ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
  ASSERT_TRUE(json.ok()) << json.status();
  xprof::GrpcMetricsDatabase db;
  ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*json, &db).ok());
  ASSERT_EQ(db.top_stragglers_size(), 1);
  EXPECT_EQ(db.top_stragglers(0).hlo_collective_name(), "all-reduce-done.1");
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).slack_time_ms(), 4.0);
  EXPECT_DOUBLE_EQ(db.top_stragglers(0).tpu_stall_time_ms(), 6.0);

  // The same cache with the other two hosts: a warm cache must give the same
  // result as no cache.
  for (const XSpace* host :
       {host_without_plane.get(), host_with_empty_plane.get()}) {
    ASSERT_TRUE(
        tsl::WriteBinaryProto(tsl::Env::Default(), host_path, *host).ok());
    const absl::StatusOr<std::string> uncached_slack_json =
        ConvertMultiXSpacesToGrpcMetricsJson(*snapshot);
    ASSERT_TRUE(uncached_slack_json.ok()) << uncached_slack_json.status();
    xprof::GrpcMetricsDatabase uncached_slack_db;
    ASSERT_TRUE(tsl::protobuf::util::JsonStringToMessage(*uncached_slack_json,
                                                         &uncached_slack_db)
                    .ok());
    ASSERT_EQ(uncached_slack_db.top_stragglers_size(), 1);
    EXPECT_FALSE(uncached_slack_db.top_stragglers(0).has_slack_time_ms());
  }
}

// Why: multi-host sessions that exceed the payload memory budget must fail fast
// with RESOURCE_EXHAUSTED before exhausting server memory.
// What: checks both the per-host proto accumulation cap and the post-JSON
// serialization cap via ConvertMultiXSpacesToGrpcMetricsJsonWithLimit.
TEST(ConvertMultiXSpacesToGrpcMetricsJsonTest,
     EnforcesPayloadBudgetOnProtoAccumulationAndSerializedJson) {
  auto make_host = [](uint64_t flow_id) {
    auto host = std::make_unique<XSpace>();
    XPlaneBuilder host_plane(tsl::profiler::FindOrAddMutablePlaneWithName(
        host.get(), tsl::profiler::kHostThreadsPlaneName));
    const tsl::profiler::XStatMetadata& flow_stat =
        *host_plane.GetOrCreateStatMetadata("flow");
    AddEvent(&host_plane, "Megascale_gRPC:SendRpc", 1000000000)
        .AddStatValue(flow_stat, flow_id);
    AddEvent(&host_plane, "Megascale_gRPC:SendRpcDone", 3000000000)
        .AddStatValue(flow_stat, flow_id);
    return host;
  };

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(make_host(100));
  xspaces.push_back(make_host(200));
  absl::StatusOr<SessionSnapshot> snapshot = SessionSnapshot::Create(
      {"ram://grpc_metrics_limit/host_a.xplane.pb",
       "ram://grpc_metrics_limit/host_b.xplane.pb"},
      std::move(xspaces));
  ASSERT_TRUE(snapshot.ok()) << snapshot.status();

  // Baseline succeeds with an ample limit and lets us measure JSON and proto
  // sizes.
  const absl::StatusOr<std::string> full_json =
      ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(*snapshot, 1024 * 1024);
  ASSERT_TRUE(full_json.ok()) << full_json.status();
  ASSERT_GT(full_json->size(), 40u);

  // Exact equality with serialized JSON size must succeed (rejects strictly >).
  const absl::StatusOr<std::string> exact_json =
      ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(*snapshot,
                                                    full_json->size());
  EXPECT_TRUE(exact_json.ok()) << exact_json.status();

  // Tight cap triggers the early per-host proto byte accumulation guard and
  // reports the actual projected byte count ("at least ... bytes of host data"),
  // never a synthetic `limit + 1`.
  const absl::StatusOr<std::string> proto_exceeded =
      ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(*snapshot, 10);
  EXPECT_TRUE(absl::IsResourceExhausted(proto_exceeded.status()))
      << proto_exceeded.status();
  EXPECT_TRUE(
      absl::StrContains(proto_exceeded.status().message(), "at least "));
  EXPECT_TRUE(absl::StrContains(proto_exceeded.status().message(),
                                "bytes of host data"));
  EXPECT_FALSE(absl::StrContains(proto_exceeded.status().message(), "(at least 11 "));

  // Cap below JSON size (JSON is larger than binary proto) triggers the
  // serialized JSON guard with the exact serialized size.
  const absl::StatusOr<std::string> json_exceeded =
      ConvertMultiXSpacesToGrpcMetricsJsonWithLimit(*snapshot,
                                                    full_json->size() - 1);
  EXPECT_TRUE(absl::IsResourceExhausted(json_exceeded.status()))
      << json_exceeded.status();
  EXPECT_TRUE(absl::StrContains(json_exceeded.status().message(),
                                "serialized JSON payload"));
  EXPECT_TRUE(absl::StrContains(json_exceeded.status().message(),
                                std::to_string(full_json->size())));

  // Arithmetic boundary: exact equality succeeds; overflow saturates without
  // wrapping or reporting limit+1; default limit names 256 MiB.
  const absl::StatusOr<size_t> exact_total =
      CheckHostPayloadBudget(100, 50, 150);
  ASSERT_TRUE(exact_total.ok()) << exact_total.status();
  EXPECT_EQ(*exact_total, 150u);

  const absl::StatusOr<size_t> over_default = CheckHostPayloadBudget(
      kMaxGrpcMetricsResponseBytes, 12, kMaxGrpcMetricsResponseBytes);
  EXPECT_TRUE(absl::IsResourceExhausted(over_default.status()));
  EXPECT_TRUE(absl::StrContains(over_default.status().message(), "256 MiB"));
  EXPECT_TRUE(absl::StrContains(over_default.status().message(), "at least "));

  const absl::StatusOr<size_t> overflow_status = CheckHostPayloadBudget(
      std::numeric_limits<size_t>::max() - 5, 10, kMaxGrpcMetricsResponseBytes);
  EXPECT_TRUE(absl::IsResourceExhausted(overflow_status.status()));
  EXPECT_TRUE(absl::StrContains(
      overflow_status.status().message(),
      std::to_string(std::numeric_limits<size_t>::max()) +
          "+ bytes of host data"));
}

}  // namespace
}  // namespace xprof::grpc_metrics
