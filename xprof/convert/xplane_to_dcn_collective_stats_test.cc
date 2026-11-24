/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/xplane_to_dcn_collective_stats.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

DcnSlackAnalysis CreateDcnSlackAnalysisProto() {
  DcnSlackAnalysis dcn_slack_analysis;
  DcnSlackSummary* dcn_slack_summary =
      dcn_slack_analysis.add_dcn_slack_summary();
  dcn_slack_summary->set_rendezvous("collective");
  dcn_slack_summary->set_recv_op_name("recv-done");
  dcn_slack_summary->set_send_op_name("send");
  dcn_slack_summary->set_slack_us(2);
  dcn_slack_summary->set_observed_duration_us(12);
  dcn_slack_summary->set_stall_duration_us(5);
  dcn_slack_summary->set_occurrences(4);
  dcn_slack_summary->set_bytes_transmitted_over_network(819200);
  return dcn_slack_analysis;
}

SessionSnapshot CreateSessionSnapshot(bool create_cache_file,
                                      bool has_dcn_collective_stats) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::unique_ptr<tsl::WritableFile> xplane_file;
  std::vector<std::string> paths = {absl::StrCat(path, "hostname.xplane.pb")};

  auto xspace = std::make_unique<XSpace>();
  XPlane* xplane =
      tsl::profiler::FindOrAddMutablePlaneWithName(xspace.get(), "/host:CPU");
  if (has_dcn_collective_stats) {
    tsl::profiler::XPlaneBuilder xplane_builder(xplane);
    xplane_builder.GetOrCreateEventMetadata("MegaScale:");
  }

  if (create_cache_file) {
    if (has_dcn_collective_stats) {
      tsl::Env::Default()
          ->NewAppendableFile(
              absl::StrCat(path, "hostname.dcn_collective_stats.pb"),
              &xplane_file)
          .IgnoreError();
      tsl::Env::Default()
          ->NewAppendableFile(
              absl::StrCat(path, "ALL_HOSTS.dcn_collective_stats.pb"),
              &xplane_file)
          .IgnoreError();
    } else {
      tsl::Env::Default()
          ->NewAppendableFile(
              absl::StrCat(path, "NO_HOST.dcn_collective_stats.pb"),
              &xplane_file)
          .IgnoreError();
    }
  }

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(xspace));

  absl::StatusOr<SessionSnapshot> session_snapshot_status =
      SessionSnapshot::Create(paths, std::move(xspaces));
  TF_CHECK_OK(session_snapshot_status.status());
  SessionSnapshot session_snapshot = std::move(session_snapshot_status.value());
  if (has_dcn_collective_stats) {
    DcnSlackAnalysis dcn_slack_analysis = CreateDcnSlackAnalysisProto();
    TF_CHECK_OK(session_snapshot.WriteBinaryProto(
        DCN_COLLECTIVE_STATS, "hostname", dcn_slack_analysis));
    TF_CHECK_OK(session_snapshot.WriteBinaryProto(
        DCN_COLLECTIVE_STATS, kAllHostsIdentifier, dcn_slack_analysis));
  }
  return session_snapshot;
}

TEST(ConvertXplaneToDcnCollectiveStats,
     HasAllHostsDcnCollectiveStatsCacheFile) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(true, true);

  absl::StatusOr<bool> status =
      HasDcnCollectiveStatsInMultiXSpace(session_snapshot);
  EXPECT_EQ(status.value(), true);
}

TEST(ConvertXplaneToDcnCollectiveStats, HasNoHostDcnCollectiveStatsCacheFile) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(true, false);

  absl::StatusOr<bool> status =
      HasDcnCollectiveStatsInMultiXSpace(session_snapshot);
  EXPECT_EQ(status.value(), false);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     NoCacheFileButTraceHasDcnCollectiveStats) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(false, true);

  absl::StatusOr<bool> status =
      HasDcnCollectiveStatsInMultiXSpace(session_snapshot);
  EXPECT_EQ(status.value(), true);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     NoCacheFileNoDcnCollectiveStatsPresent) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(false, false);

  absl::StatusOr<bool> status =
      HasDcnCollectiveStatsInMultiXSpace(session_snapshot);
  EXPECT_EQ(status.value(), false);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     ConvertXSpaceToDcnCollectiveStatsWhenStatsPresent) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(false, true);

  absl::StatusOr<bool> status =
      ConvertMultiXSpaceToDcnCollectiveStats(session_snapshot);
  absl::StatusOr<std::optional<std::string>> all_hosts_filepath =
      session_snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                           kAllHostsIdentifier);
  absl::StatusOr<std::optional<std::string>> host_filepath =
      session_snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                           "hostname");

  EXPECT_EQ(status.value(), true);
  TF_EXPECT_OK(all_hosts_filepath.status());
  EXPECT_TRUE(all_hosts_filepath.value().has_value());
  EXPECT_FALSE(all_hosts_filepath.value().value().empty());
  TF_EXPECT_OK(host_filepath.status());
  EXPECT_TRUE(host_filepath.value().has_value());
  EXPECT_FALSE(host_filepath.value().value().empty());
}

TEST(ConvertXplaneToDcnCollectiveStats,
     ConvertXSpaceToDcnCollectiveStatsWhenStatsNotPresent) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(false, false);

  absl::StatusOr<bool> status =
      ConvertMultiXSpaceToDcnCollectiveStats(session_snapshot);
  absl::StatusOr<std::optional<std::string>> filepath =
      session_snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                           kNoHostIdentifier);

  EXPECT_EQ(status.value(), false);
  TF_EXPECT_OK(filepath.status());
  EXPECT_TRUE(filepath.value().has_value());
  EXPECT_FALSE(filepath.value().value().empty());
}

TEST(ConvertXplaneToDcnCollectiveStats,
     GetHostDcnSlackAnalysisWhenStatsNotPresent) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(false, false);

  absl::StatusOr<DcnSlackAnalysis> host_dcn_slack_analysis =
      GetDcnSlackAnalysisByHostName(session_snapshot, "hostname");

  TF_EXPECT_OK(host_dcn_slack_analysis.status());
  EXPECT_EQ(host_dcn_slack_analysis.value().dcn_slack_summary_size(), 0);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     GetHostDcnSlackAnalysisWhenStatsPresent) {
  SessionSnapshot session_snapshot = CreateSessionSnapshot(true, true);

  absl::StatusOr<DcnSlackAnalysis> host_dcn_slack_analysis =
      GetDcnSlackAnalysisByHostName(session_snapshot, "hostname");

  TF_EXPECT_OK(host_dcn_slack_analysis.status());
  EXPECT_EQ(host_dcn_slack_analysis.value().dcn_slack_summary_size(), 1);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     HasDcnCollectiveStatsWithMegascaleTracePlaneOnly) {
  XSpace xspace;
  XPlane* plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      &xspace, "/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder plane_builder(plane);
  tsl::profiler::XLineBuilder line = plane_builder.GetOrCreateLine(0);
  line.AddEvent(*plane_builder.GetOrCreateEventMetadata("megascale_op"));
  EXPECT_TRUE(HasDcnCollectiveStatsInXSpace(xspace));
}

TEST(ConvertXplaneToDcnCollectiveStats,
     HasNoDcnCollectiveStatsForEmptyMegascaleTracePlane) {
  XSpace xspace;
  tsl::profiler::FindOrAddMutablePlaneWithName(
      &xspace, "/device:CUSTOM:Megascale Trace");
  EXPECT_FALSE(HasDcnCollectiveStatsInXSpace(xspace));
}

TEST(ConvertXplaneToDcnCollectiveStats,
     ConvertMultiXSpaceExtractsMegascaleTraceAndTopology) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host0.xplane.pb")};

  auto xspace = std::make_unique<XSpace>();

  // Metadata plane with valid HLO proto containing send & recv-done.
  constexpr absl::string_view kHloText = R"(
HloModule test_module
ENTRY main {
  p0 = f32[4] parameter(0)
  after-all.1 = token[] after-all()
  send.1 = (f32[4], u32[], token[]) send(p0, after-all.1), channel_id=1, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="all-reduce-1",_xla_megascale_transfer_type="ALL_REDUCE"}
  send-done.1 = token[] send-done(send.1), channel_id=1, is_host_transfer=true
  recv.1 = (f32[4], u32[], token[]) recv(after-all.1), channel_id=2, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="all-reduce-1",_xla_megascale_transfer_type="ALL_REDUCE"}
  ROOT recv-done.1 = (f32[4], token[]) recv-done(recv.1), channel_id=2, is_host_transfer=true
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto parsed_module,
                          xla::ParseAndReturnUnverifiedModule(kHloText));
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = parsed_module->ToProto();

  XPlane* metadata_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), tsl::profiler::kMetadataPlaneName);
  tsl::profiler::XPlaneBuilder metadata_builder(metadata_plane);
  auto* hlo_stat_meta = metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  auto* hlo_meta = metadata_builder.GetOrCreateEventMetadata("test_module");
  XStat* hlo_stat = hlo_meta->add_stats();
  hlo_stat->set_metadata_id(hlo_stat_meta->id());
  hlo_stat->set_bytes_value(hlo_proto.SerializeAsString());

  // TPU device plane with XLA Modules and XLA Ops lines.
  XPlane* tpu_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), tsl::profiler::TpuPlaneName(0));
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tpu_builder.SetId(0);
  auto mod_line = tpu_builder.GetOrCreateLine(0);
  mod_line.SetName(tsl::profiler::kXlaModuleLineName);
  mod_line.SetTimestampNs(0);
  auto mod_event = mod_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata(
      absl::StrCat("test_module(", hlo_meta->id(), ")")));
  mod_event.SetOffsetPs(0);
  mod_event.SetDurationPs(tsl::profiler::NanoToPico(15000));

  auto op_line = tpu_builder.GetOrCreateLine(1);
  op_line.SetName(tsl::profiler::kXlaOpLineName);
  op_line.SetTimestampNs(0);
  const auto& hlo_cat_stat = *tpu_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloCategory));

  auto add_op = [&](absl::string_view name, absl::string_view cat,
                    int64_t offset_ns, int64_t duration_ns) {
    auto* meta = tpu_builder.GetOrCreateEventMetadata(name);
    meta->set_display_name(std::string(name));
    tsl::profiler::XStatsBuilder<XEventMetadata> stats(meta, &tpu_builder);
    stats.AddStatValue(hlo_cat_stat, cat);
    auto ev = op_line.AddEvent(*meta);
    ev.SetOffsetPs(tsl::profiler::NanoToPico(offset_ns));
    ev.SetDurationPs(tsl::profiler::NanoToPico(duration_ns));
  };
  add_op("send.1", "host send", 1000, 1000);
  add_op("send-done.1", "host send-done", 2000, 1000);
  add_op("recv.1", "host recv", 8000, 1000);
  add_op("recv-done.1", "host recv-done", 9000, 1000);

  // Megascale Trace plane with an overlapping Host Stall event.
  XPlane* megascale_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), "/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder ms_builder(megascale_plane);
  auto ms_line = ms_builder.GetOrCreateLine(0);
  ms_line.SetTimestampNs(0);
  auto* host_meta =
      ms_builder.GetOrCreateEventMetadata("device_000004_gid_all-reduce-1");
  auto host_event = ms_line.AddEvent(*host_meta);
  host_event.SetOffsetPs(tsl::profiler::NanoToPico(3000));
  host_event.SetDurationPs(tsl::profiler::NanoToPico(3000));

  // Task Environment plane with a non-matching stat and system_topology stat.
  XPlane* task_env = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), tsl::profiler::kTaskEnvPlaneName);
  tsl::profiler::XPlaneBuilder env_builder(task_env);
  auto* other_meta = env_builder.GetOrCreateStatMetadata("other_stat");
  XStat* other_stat = task_env->add_stats();
  other_stat->set_metadata_id(other_meta->id());
  other_stat->set_str_value("ignored");
  Topology topology;
  auto* loc = topology.add_mesh_location();
  loc->set_x(1);
  loc->set_global_id(4);
  loc->set_index_on_host(0);
  auto* topo_meta = env_builder.GetOrCreateStatMetadata("system_topology");
  XStat* topo_stat = task_env->add_stats();
  topo_stat->set_metadata_id(topo_meta->id());
  topo_stat->set_bytes_value(topology.SerializeAsString());

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(xspace));
  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(
      bool converted, ConvertMultiXSpaceToDcnCollectiveStats(session_snapshot));
  EXPECT_TRUE(converted);

  TF_ASSERT_OK_AND_ASSIGN(
      DcnSlackAnalysis analysis,
      GetDcnSlackAnalysisByHostName(session_snapshot, "host0"));
  ASSERT_EQ(analysis.dcn_slack_summary_size(), 1);
  EXPECT_EQ(analysis.dcn_slack_summary(0).host_events_count(), 1);
  EXPECT_EQ(analysis.dcn_slack_summary(0).recv_duration_us(), 1);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     GetDcnSlackAnalysisByHostNameRejectsInvalidAndUnknownHostNames) {
  using absl_testing::IsOk;
  using absl_testing::StatusIs;

  SessionSnapshot session_snapshot =
      CreateSessionSnapshot(/*create_cache_file=*/true,
                            /*has_dcn_collective_stats=*/true);

  const std::vector<std::string> invalid_hostnames = {
      "",
      ".",
      "..",
      "../victim",
      "sub/host",
      "sub\\host",
      "C:host",
      std::string("host\0evil", 9),
      "unknown_host",
  };
  for (const std::string& bad_host : invalid_hostnames) {
    SCOPED_TRACE(bad_host);
    EXPECT_THAT(GetDcnSlackAnalysisByHostName(session_snapshot, bad_host),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  EXPECT_THAT(
      GetDcnSlackAnalysisByHostName(session_snapshot, kAllHostsIdentifier),
      IsOk());
  EXPECT_THAT(GetDcnSlackAnalysisByHostName(session_snapshot, "hostname"),
              IsOk());
}

std::string GetIsolatedTestDir() {
  return tsl::io::JoinPath(
      testing::TempDir(),
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

void CleanupTestDir(const std::string& dir) {
  int64_t undeleted_files = 0;
  int64_t undeleted_dirs = 0;
  tsl::Env::Default()
      ->DeleteRecursively(dir, &undeleted_files, &undeleted_dirs)
      .IgnoreError();
}

TEST(ConvertXplaneToDcnCollectiveStats,
     GetDcnSlackAnalysisByHostNameSanitizesCorruptAndMissingHostCacheErrors) {
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  std::string base_dir = GetIsolatedTestDir();
  absl::Cleanup delete_dir = [&base_dir] { CleanupTestDir(base_dir); };
  std::string run_dir = tsl::io::JoinPath(base_dir, "run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname.xplane.pb");
  TF_ASSERT_OK(xprof::WriteBinaryProto(xplane_path, XSpace()));
  TF_ASSERT_OK(xprof::WriteBinaryProto(
      tsl::io::JoinPath(run_dir, "ALL_HOSTS.dcn_collective_stats.pb"),
      CreateDcnSlackAnalysisProto()));
  TF_ASSERT_OK(tsl::WriteStringToFile(
      tsl::Env::Default(),
      tsl::io::JoinPath(run_dir, "hostname.dcn_collective_stats.pb"),
      "not a valid binary proto"));

  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  EXPECT_THAT(
      GetDcnSlackAnalysisByHostName(session_snapshot, "hostname"),
      StatusIs(absl::StatusCode::kDataLoss,
               AllOf(HasSubstr("Failed to read DCN collective stats for host "
                               "hostname."),
                     Not(HasSubstr(session_snapshot.GetSessionRunDir())))));

  TF_ASSERT_OK(tsl::Env::Default()->DeleteFile(
      tsl::io::JoinPath(run_dir, "hostname.dcn_collective_stats.pb")));
  EXPECT_THAT(
      GetDcnSlackAnalysisByHostName(session_snapshot, "hostname"),
      StatusIs(
          absl::StatusCode::kNotFound,
          AllOf(HasSubstr("DCN collective stats for host hostname not found."),
                Not(HasSubstr(session_snapshot.GetSessionRunDir())))));
}

TEST(ConvertXplaneToDcnCollectiveStats,
     ConvertMultiXSpaceToDcnCollectiveStatsSanitizesDirectoryAndXSpaceErrors) {
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::AnyOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  std::string base_dir = GetIsolatedTestDir();
  absl::Cleanup delete_dir = [&base_dir] { CleanupTestDir(base_dir); };
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(base_dir));

  // Missing run directory sanitizes NotFound (at directory listing or XSpace
  // open depending on filesystem implementation) without exposing run_dir.
  std::string missing_dir = tsl::io::JoinPath(base_dir, "missing_run");
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(missing_dir, "hostname.xplane.pb")},
          /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpaceToDcnCollectiveStats(missing_snapshot),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(AnyOf(HasSubstr("DCN collective stats directory not "
                                     "found."),
                           HasSubstr("XSpace file not found.")),
                     Not(HasSubstr(missing_snapshot.GetSessionRunDir())))));

  // Non-directory run path sanitizes non-NotFound errors without exposing
  // run_dir.
  std::string file_as_dir = tsl::io::JoinPath(base_dir, "not_a_dir");
  TF_ASSERT_OK(
      tsl::WriteStringToFile(tsl::Env::Default(), file_as_dir, "file"));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot file_dir_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(file_as_dir, "hostname.xplane.pb")},
          /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpaceToDcnCollectiveStats(file_dir_snapshot),
      StatusIs(
          AllOf(Not(absl::StatusCode::kOk), Not(absl::StatusCode::kNotFound)),
          AllOf(AnyOf(HasSubstr("Failed to list DCN collective stats "
                                "directory."),
                      HasSubstr("Failed to read XSpace file.")),
                Not(HasSubstr(file_dir_snapshot.GetSessionRunDir())))));

  // Missing XSpace file in existing dir sanitizes GetXSpace NotFound.
  std::string empty_dir = tsl::io::JoinPath(base_dir, "empty_run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(empty_dir));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_xspace_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(empty_dir, "hostname.xplane.pb")},
          /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpaceToDcnCollectiveStats(missing_xspace_snapshot),
      StatusIs(
          absl::StatusCode::kNotFound,
          AllOf(HasSubstr("XSpace file not found."),
                Not(HasSubstr(missing_xspace_snapshot.GetSessionRunDir())))));

  // Corrupt XSpace file sanitizes GetXSpace kDataLoss.
  std::string corrupt_dir = tsl::io::JoinPath(base_dir, "corrupt_xspace_run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(corrupt_dir));
  std::string corrupt_xplane_path =
      tsl::io::JoinPath(corrupt_dir, "hostname.xplane.pb");
  TF_ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), corrupt_xplane_path,
                                      "not a valid xspace"));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot corrupt_xspace_snapshot,
      SessionSnapshot::Create({corrupt_xplane_path}, /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpaceToDcnCollectiveStats(corrupt_xspace_snapshot),
      StatusIs(
          absl::StatusCode::kDataLoss,
          AllOf(HasSubstr("Failed to read XSpace file."),
                Not(HasSubstr(corrupt_xspace_snapshot.GetSessionRunDir())))));
}

TEST(ConvertXplaneToDcnCollectiveStats,
     ConvertMultiXSpaceToDcnCollectiveStatsSanitizesWriteErrors) {
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  std::string base_dir = GetIsolatedTestDir();
  absl::Cleanup delete_dir = [&base_dir] { CleanupTestDir(base_dir); };
  std::string run_dir = tsl::io::JoinPath(base_dir, "write_error_run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::FindOrAddMutablePlaneWithName(&xspace, "/host:CPU");
  tsl::profiler::XPlaneBuilder xplane_builder(xplane);
  xplane_builder.GetOrCreateEventMetadata("MegaScale:");

  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname.xplane.pb");
  TF_ASSERT_OK(xprof::WriteBinaryProto(xplane_path, xspace));

  // Occupy the host cache path with a non-empty directory so WriteBinaryProto
  // fails during atomic rename without exposing run_dir.
  std::string dir_collision =
      tsl::io::JoinPath(run_dir, "hostname.dcn_collective_stats.pb");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(dir_collision));
  TF_ASSERT_OK(tsl::WriteStringToFile(
      tsl::Env::Default(), tsl::io::JoinPath(dir_collision, "keep.txt"),
      "occupied"));

  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpaceToDcnCollectiveStats(session_snapshot),
      StatusIs(Not(absl::StatusCode::kOk),
               AllOf(HasSubstr("Failed to write DCN collective stats file."),
                     Not(HasSubstr(session_snapshot.GetSessionRunDir())))));
}

TEST(ConvertXplaneToDcnCollectiveStats,
     HasDcnCollectiveStatsInMultiXSpaceSanitizesFilesystemErrors) {
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::AnyOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  std::string base_dir = GetIsolatedTestDir();
  absl::Cleanup delete_dir = [&base_dir] { CleanupTestDir(base_dir); };
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(base_dir));

  std::string missing_dir = tsl::io::JoinPath(base_dir, "missing_run");
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(missing_dir, "hostname.xplane.pb")},
          /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      HasDcnCollectiveStatsInMultiXSpace(missing_snapshot),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(AnyOf(HasSubstr("DCN collective stats directory not "
                                     "found."),
                           HasSubstr("XSpace file not found.")),
                     Not(HasSubstr(missing_snapshot.GetSessionRunDir())))));

  std::string empty_dir = tsl::io::JoinPath(base_dir, "empty_run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(empty_dir));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_xspace_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(empty_dir, "hostname.xplane.pb")},
          /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      HasDcnCollectiveStatsInMultiXSpace(missing_xspace_snapshot),
      StatusIs(
          absl::StatusCode::kNotFound,
          AllOf(HasSubstr("XSpace file not found."),
                Not(HasSubstr(missing_xspace_snapshot.GetSessionRunDir())))));

  std::string corrupt_dir = tsl::io::JoinPath(base_dir, "corrupt_xspace_run");
  TF_ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(corrupt_dir));
  std::string corrupt_xplane_path =
      tsl::io::JoinPath(corrupt_dir, "hostname.xplane.pb");
  TF_ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), corrupt_xplane_path,
                                      "not a valid xspace"));
  TF_ASSERT_OK_AND_ASSIGN(
      SessionSnapshot corrupt_xspace_snapshot,
      SessionSnapshot::Create({corrupt_xplane_path}, /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      HasDcnCollectiveStatsInMultiXSpace(corrupt_xspace_snapshot),
      StatusIs(
          absl::StatusCode::kDataLoss,
          AllOf(HasSubstr("Failed to read XSpace file."),
                Not(HasSubstr(corrupt_xspace_snapshot.GetSessionRunDir())))));
}

std::unique_ptr<XSpace> CreateActiveMegascaleXSpace(int num_tpu_planes,
                                                    int dcn_device_id,
                                                    const Topology& topology) {
  auto xspace = std::make_unique<XSpace>();

  constexpr absl::string_view kHloText = R"(
HloModule test_module
ENTRY main {
  p0 = f32[4] parameter(0)
  after-all.1 = token[] after-all()
  send.1 = (f32[4], u32[], token[]) send(p0, after-all.1), channel_id=1, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="all-reduce-1",_xla_megascale_transfer_type="ALL_REDUCE"}
  send-done.1 = token[] send-done(send.1), channel_id=1, is_host_transfer=true
  recv.1 = (f32[4], u32[], token[]) recv(after-all.1), channel_id=2, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="all-reduce-1",_xla_megascale_transfer_type="ALL_REDUCE"}
  ROOT recv-done.1 = (f32[4], token[]) recv-done(recv.1), channel_id=2, is_host_transfer=true
}
)";
  auto parsed_module = xla::ParseAndReturnUnverifiedModule(kHloText);
  TF_CHECK_OK(parsed_module.status());
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = (*parsed_module)->ToProto();

  XPlane* metadata_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), tsl::profiler::kMetadataPlaneName);
  tsl::profiler::XPlaneBuilder metadata_builder(metadata_plane);
  auto* hlo_stat_meta = metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  auto* hlo_meta = metadata_builder.GetOrCreateEventMetadata("test_module");
  XStat* hlo_stat = hlo_meta->add_stats();
  hlo_stat->set_metadata_id(hlo_stat_meta->id());
  hlo_stat->set_bytes_value(hlo_proto.SerializeAsString());

  for (int core = 0; core < num_tpu_planes; ++core) {
    XPlane* tpu_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
        xspace.get(), tsl::profiler::TpuPlaneName(core));
    tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
    tpu_builder.SetId(core);
    if (core != 0) continue;

    auto mod_line = tpu_builder.GetOrCreateLine(0);
    mod_line.SetName(tsl::profiler::kXlaModuleLineName);
    mod_line.SetTimestampNs(0);
    auto mod_event = mod_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata(
        absl::StrCat("test_module(", hlo_meta->id(), ")")));
    mod_event.SetOffsetPs(0);
    mod_event.SetDurationPs(tsl::profiler::NanoToPico(15000));

    auto op_line = tpu_builder.GetOrCreateLine(1);
    op_line.SetName(tsl::profiler::kXlaOpLineName);
    op_line.SetTimestampNs(0);
    const auto& hlo_cat_stat = *tpu_builder.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloCategory));

    auto add_op = [&](absl::string_view name, absl::string_view cat,
                      int64_t offset_ns, int64_t duration_ns) {
      auto* meta = tpu_builder.GetOrCreateEventMetadata(name);
      meta->set_display_name(std::string(name));
      tsl::profiler::XStatsBuilder<XEventMetadata> stats(meta, &tpu_builder);
      stats.AddStatValue(hlo_cat_stat, cat);
      auto ev = op_line.AddEvent(*meta);
      ev.SetOffsetPs(tsl::profiler::NanoToPico(offset_ns));
      ev.SetDurationPs(tsl::profiler::NanoToPico(duration_ns));
    };
    add_op("send.1", "host send", 1000, 1000);
    add_op("send-done.1", "host send-done", 2000, 1000);
    add_op("recv.1", "host recv", 8000, 1000);
    add_op("recv-done.1", "host recv-done", 9000, 1000);
  }

  XPlane* megascale_plane = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), "/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder ms_builder(megascale_plane);
  auto ms_line = ms_builder.GetOrCreateLine(0);
  ms_line.SetTimestampNs(0);
  std::string device_str = absl::StrCat(dcn_device_id);
  if (device_str.size() < 6) {
    device_str =
        absl::StrCat(std::string(6 - device_str.size(), '0'), device_str);
  }
  auto* host_meta = ms_builder.GetOrCreateEventMetadata(
      absl::StrCat("device_", device_str, "_gid_all-reduce-1"));
  auto host_event = ms_line.AddEvent(*host_meta);
  host_event.SetOffsetPs(tsl::profiler::NanoToPico(3000));
  host_event.SetDurationPs(tsl::profiler::NanoToPico(3000));

  XPlane* task_env = tsl::profiler::FindOrAddMutablePlaneWithName(
      xspace.get(), tsl::profiler::kTaskEnvPlaneName);
  tsl::profiler::XPlaneBuilder env_builder(task_env);
  auto* topo_meta = env_builder.GetOrCreateStatMetadata("system_topology");
  XStat* topo_stat = task_env->add_stats();
  topo_stat->set_metadata_id(topo_meta->id());
  topo_stat->set_bytes_value(topology.SerializeAsString());

  return xspace;
}

TEST(ConvertXplaneToDcnCollectiveStats,
     MixedHostsActiveFirstDoesNotPoisonCacheNoHost) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "active.xplane.pb"),
                                    absl::StrCat(path, "idle.xplane.pb")};

  Topology topology;
  auto* loc = topology.add_mesh_location();
  loc->set_global_id(0);
  loc->set_index_on_host(0);

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(CreateActiveMegascaleXSpace(1, 0, topology));
  auto idle_xspace = std::make_unique<XSpace>();
  tsl::profiler::FindOrAddMutablePlaneWithName(idle_xspace.get(), "/host:CPU");
  xspaces.push_back(std::move(idle_xspace));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(
      std::optional<std::string> no_host_path,
      snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                   kNoHostIdentifier));
  EXPECT_FALSE(no_host_path.has_value());

  TF_ASSERT_OK_AND_ASSIGN(std::optional<std::string> idle_host_path,
                          snapshot.GetHostDataFilePath(
                              StoredDataType::DCN_COLLECTIVE_STATS, "idle"));
  EXPECT_TRUE(idle_host_path.has_value());

  TF_ASSERT_OK_AND_ASSIGN(
      DcnSlackAnalysis all_hosts,
      GetDcnSlackAnalysisByHostName(snapshot, kAllHostsIdentifier));
  ASSERT_EQ(all_hosts.dcn_slack_summary_size(), 1);
  EXPECT_EQ(all_hosts.dcn_slack_summary(0).rendezvous(), "all-reduce-1");

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis active_host,
                          GetDcnSlackAnalysisByHostName(snapshot, "active"));
  ASSERT_EQ(active_host.dcn_slack_summary_size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis idle_host,
                          GetDcnSlackAnalysisByHostName(snapshot, "idle"));
  EXPECT_EQ(idle_host.dcn_slack_summary_size(), 0);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     MixedHostsEmptyFirstDoesNotPoisonCacheNoHost) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "idle.xplane.pb"),
                                    absl::StrCat(path, "active.xplane.pb")};

  Topology topology;
  auto* loc = topology.add_mesh_location();
  loc->set_global_id(0);
  loc->set_index_on_host(0);

  std::vector<std::unique_ptr<XSpace>> xspaces;
  auto idle_xspace = std::make_unique<XSpace>();
  tsl::profiler::FindOrAddMutablePlaneWithName(idle_xspace.get(), "/host:CPU");
  xspaces.push_back(std::move(idle_xspace));
  xspaces.push_back(CreateActiveMegascaleXSpace(1, 0, topology));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(
      std::optional<std::string> no_host_path,
      snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                   kNoHostIdentifier));
  EXPECT_FALSE(no_host_path.has_value());

  TF_ASSERT_OK_AND_ASSIGN(std::optional<std::string> idle_host_path,
                          snapshot.GetHostDataFilePath(
                              StoredDataType::DCN_COLLECTIVE_STATS, "idle"));
  EXPECT_TRUE(idle_host_path.has_value());

  TF_ASSERT_OK_AND_ASSIGN(
      DcnSlackAnalysis all_hosts,
      GetDcnSlackAnalysisByHostName(snapshot, kAllHostsIdentifier));
  ASSERT_EQ(all_hosts.dcn_slack_summary_size(), 1);
  EXPECT_EQ(all_hosts.dcn_slack_summary(0).rendezvous(), "all-reduce-1");

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis active_host,
                          GetDcnSlackAnalysisByHostName(snapshot, "active"));
  ASSERT_EQ(active_host.dcn_slack_summary_size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis idle_host,
                          GetDcnSlackAnalysisByHostName(snapshot, "idle"));
  EXPECT_EQ(idle_host.dcn_slack_summary_size(), 0);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     AllHostsEmptyWritesOnlyNoHostCacheFile) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host0.xplane.pb"),
                                    absl::StrCat(path, "host1.xplane.pb")};

  std::vector<std::unique_ptr<XSpace>> xspaces;
  for (int i = 0; i < 2; ++i) {
    auto xspace = std::make_unique<XSpace>();
    tsl::profiler::FindOrAddMutablePlaneWithName(xspace.get(), "/host:CPU");
    xspaces.push_back(std::move(xspace));
  }

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_FALSE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(
      std::optional<std::string> no_host_path,
      snapshot.GetHostDataFilePath(StoredDataType::DCN_COLLECTIVE_STATS,
                                   kNoHostIdentifier));
  EXPECT_TRUE(no_host_path.has_value());
  EXPECT_FALSE(no_host_path->empty());

  for (const char* host : {"host0", "host1", kAllHostsIdentifier}) {
    TF_ASSERT_OK_AND_ASSIGN(std::optional<std::string> host_path,
                            snapshot.GetHostDataFilePath(
                                StoredDataType::DCN_COLLECTIVE_STATS, host));
    EXPECT_FALSE(host_path.has_value()) << host;
  }
}

TEST(ConvertXplaneToDcnCollectiveStats,
     DerivesNonMegacoreFromTensorCorePlanesAndTopology) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host1.xplane.pb")};

  // 2x2x1 = 4 chips per host, non-megacore => 8 TensorCore planes.
  // Host 1 has chips with global_id 4..7 mapped to index_on_host 0..3.
  // Chip 4 core 0 has dcn_device_id = 2 * 4 + 0 = 8, which must map to core 0
  // only when is_megacore = false is derived.
  Topology topology;
  topology.mutable_chips_per_host_bounds()->set_x(2);
  topology.mutable_chips_per_host_bounds()->set_y(2);
  topology.mutable_chips_per_host_bounds()->set_z(1);
  for (int i = 0; i < 4; ++i) {
    auto* loc = topology.add_mesh_location();
    loc->set_global_id(4 + i);
    loc->set_index_on_host(i);
  }

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(CreateActiveMegascaleXSpace(/*num_tpu_planes=*/8,
                                                /*dcn_device_id=*/8, topology));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis host1,
                          GetDcnSlackAnalysisByHostName(snapshot, "host1"));
  ASSERT_EQ(host1.dcn_slack_summary_size(), 1);
  EXPECT_EQ(host1.dcn_slack_summary(0).host_events_count(), 1);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     PreservesMegacoreWhenTensorCorePlanesMatchChipsPerHost) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host1.xplane.pb")};

  // 2x2x1 = 4 chips per host, megacore => 4 TensorCore planes.
  // Host 1 chip 4 has dcn_device_id = 4, which maps to core 0 only when
  // is_megacore = true.
  Topology topology;
  topology.mutable_chips_per_host_bounds()->set_x(2);
  topology.mutable_chips_per_host_bounds()->set_y(2);
  topology.mutable_chips_per_host_bounds()->set_z(1);
  for (int i = 0; i < 4; ++i) {
    auto* loc = topology.add_mesh_location();
    loc->set_global_id(4 + i);
    loc->set_index_on_host(i);
  }

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(CreateActiveMegascaleXSpace(/*num_tpu_planes=*/4,
                                                /*dcn_device_id=*/4, topology));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis host1,
                          GetDcnSlackAnalysisByHostName(snapshot, "host1"));
  ASSERT_EQ(host1.dcn_slack_summary_size(), 1);
  EXPECT_EQ(host1.dcn_slack_summary(0).host_events_count(), 1);
}

TEST(ConvertXplaneToDcnCollectiveStats,
     SingleTensorCoreChipUsesDirectGlobalChipIdMapping) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host1.xplane.pb")};

  // Single-TC chips (e.g. v5e/v6e): kDevHasMegacore is false, 2x2x1 = 4 chips
  // per host, 4 TensorCore planes. Slice topology includes both Host 0
  // (global_id 0..3) and Host 1 (global_id 4..7). MegaScale emits logical
  // device IDs equal to global_chip_id (4..7 on Host 1), so Host 1 chip 4
  // (dcn_device_id = 4) must map directly to index_on_host 0 rather than being
  // halved to chip 2 (index_on_host 2 -> local index 4).
  Topology topology;
  topology.mutable_chips_per_host_bounds()->set_x(2);
  topology.mutable_chips_per_host_bounds()->set_y(2);
  topology.mutable_chips_per_host_bounds()->set_z(1);
  for (int i = 0; i < 4; ++i) {
    auto* host0_loc = topology.add_mesh_location();
    host0_loc->set_global_id(i);
    host0_loc->set_index_on_host(i);
  }
  for (int i = 0; i < 4; ++i) {
    auto* host1_loc = topology.add_mesh_location();
    host1_loc->set_global_id(4 + i);
    host1_loc->set_index_on_host(i);
  }

  std::unique_ptr<XSpace> host1_xspace = CreateActiveMegascaleXSpace(
      /*num_tpu_planes=*/4, /*dcn_device_id=*/4, topology);
  for (int core = 0; core < 4; ++core) {
    XPlane* tpu_plane = tsl::profiler::FindMutablePlaneWithName(
        host1_xspace.get(), tsl::profiler::TpuPlaneName(core));
    ASSERT_NE(tpu_plane, nullptr);
    tsl::profiler::XPlaneBuilder builder(tpu_plane);
    builder.AddStatValue(
        *builder.GetOrCreateStatMetadata(tsl::profiler::GetStatTypeStr(
            tsl::profiler::StatType::kDevHasMegacore)),
        false);
  }

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(host1_xspace));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis host1,
                          GetDcnSlackAnalysisByHostName(snapshot, "host1"));
  ASSERT_EQ(host1.dcn_slack_summary_size(), 1);
  EXPECT_EQ(host1.dcn_slack_summary(0).host_events_count(), 1);
}

TEST(ConvertXplaneToDcnCollectiveStats, MissingTopologyDefaultsToMegacore) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host0.xplane.pb")};

  Topology empty_topology;
  std::unique_ptr<XSpace> xspace = CreateActiveMegascaleXSpace(
      /*num_tpu_planes=*/1, /*dcn_device_id=*/0, empty_topology);
  // Remove system_topology stat so topology_ptr is nullptr.
  XPlane* task_env = tsl::profiler::FindMutablePlaneWithName(
      xspace.get(), tsl::profiler::kTaskEnvPlaneName);
  ASSERT_NE(task_env, nullptr);
  task_env->clear_stats();

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::move(xspace));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis host0,
                          GetDcnSlackAnalysisByHostName(snapshot, "host0"));
  ASSERT_EQ(host0.dcn_slack_summary_size(), 1);
  EXPECT_EQ(host0.dcn_slack_summary(0).host_events_count(), 1);
}

struct NonPositiveBoundsCase {
  std::string test_name;
  int x;
  int y;
  int z;
};

class NonPositiveChipsPerHostBoundsTest
    : public ::testing::TestWithParam<NonPositiveBoundsCase> {};

TEST_P(NonPositiveChipsPerHostBoundsTest, DefaultsToMegacore) {
  const NonPositiveBoundsCase& param = GetParam();
  std::string path = absl::StrCat("ram://NonPositiveChipsPerHostBounds_",
                                  param.test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "host1.xplane.pb")};

  Topology topology;
  topology.mutable_chips_per_host_bounds()->set_x(param.x);
  topology.mutable_chips_per_host_bounds()->set_y(param.y);
  topology.mutable_chips_per_host_bounds()->set_z(param.z);
  for (int i = 0; i < 4; ++i) {
    TopologyLocation* loc = topology.add_mesh_location();
    loc->set_global_id(4 + i);
    loc->set_index_on_host(i);
  }

  // Use 8 TensorCore planes (even, non-zero) and Host 1 chip 4
  // (dcn_device_id = 4) so falling through with non-positive bounds either
  // traps on modulo-by-zero or mis-maps chip 4 as non-megacore.
  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(CreateActiveMegascaleXSpace(/*num_tpu_planes=*/8,
                                                /*dcn_device_id=*/4, topology));

  TF_ASSERT_OK_AND_ASSIGN(SessionSnapshot snapshot,
                          SessionSnapshot::Create(paths, std::move(xspaces)));

  TF_ASSERT_OK_AND_ASSIGN(bool has_stats,
                          ConvertMultiXSpaceToDcnCollectiveStats(snapshot));
  EXPECT_TRUE(has_stats);

  TF_ASSERT_OK_AND_ASSIGN(DcnSlackAnalysis host1,
                          GetDcnSlackAnalysisByHostName(snapshot, "host1"));
  ASSERT_EQ(host1.dcn_slack_summary_size(), 1);
  EXPECT_EQ(host1.dcn_slack_summary(0).host_events_count(), 1);
}

INSTANTIATE_TEST_SUITE_P(
    ConvertXplaneToDcnCollectiveStats, NonPositiveChipsPerHostBoundsTest,
    ::testing::Values(NonPositiveBoundsCase{"ZeroXBound", 0, 2, 1},
                      NonPositiveBoundsCase{"ZeroYBound", 2, 0, 1},
                      NonPositiveBoundsCase{"ZeroZBound", 2, 2, 0},
                      NonPositiveBoundsCase{"NegativeXBound", -2, 2, -1},
                      NonPositiveBoundsCase{"NegativeYBound", 2, -2, -1}),
    [](const ::testing::TestParamInfo<NonPositiveBoundsCase>& info) {
      return info.param.test_name;
    });

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
