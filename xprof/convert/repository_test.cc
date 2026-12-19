/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/repository.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "google/protobuf/arena.h"
#include "riegeli/bytes/string_writer.h"
#include "riegeli/records/record_writer.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/status.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::Eq;

TEST(Repository, GetHostName) {
  auto session_snapshot_or =
      SessionSnapshot::Create({"log/plugins/profile/hostname0.xplane.pb",
                               "log/plugins/profile/hostname1.xplane.pb"},
                              /*xspaces=*/std::nullopt);
  TF_CHECK_OK(session_snapshot_or.status());
  EXPECT_THAT(session_snapshot_or.value().GetHostname(0), Eq("hostname0"));
  EXPECT_THAT(session_snapshot_or.value().GetHostname(1), Eq("hostname1"));
  EXPECT_TRUE(session_snapshot_or.value().HasHost("hostname0"));
  EXPECT_TRUE(session_snapshot_or.value().HasHost("hostname1"));
  EXPECT_FALSE(session_snapshot_or.value().HasHost("missing"));
  EXPECT_TRUE(session_snapshot_or.value().HasAccessibleRunDir());
}

TEST(Repository, GetHostNameWithPeriods) {
  auto session_snapshot_or =
      SessionSnapshot::Create({"log/plugins/profile/127.0.0.1_6009.xplane.pb"},
                              /*xspaces=*/std::nullopt);
  TF_CHECK_OK(session_snapshot_or.status());
  EXPECT_THAT(session_snapshot_or.value().GetHostname(0), Eq("127.0.0.1_6009"));
  EXPECT_TRUE(session_snapshot_or.value().HasAccessibleRunDir());
}

TEST(Repository, GetSpaceByHostName) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  // prepare host 1.
  auto space1 = std::make_unique<XSpace>();
  *(space1->add_hostnames()) = "hostname1";
  // with index 0 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space1));

  // prepare host 0.
  auto space0 = std::make_unique<XSpace>();
  *(space0->add_hostnames()) = "hostname0";
  // with index 1 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space0));

  auto session_snapshot_or =
      SessionSnapshot::Create({"log/plugins/profile/hostname1.xplane.pb",
                               "log/plugins/profile/hostname0.xplane.pb"},
                              std::move(xspaces));
  TF_CHECK_OK(session_snapshot_or.status());
  google::protobuf::Arena arena;
  auto xspace0_or =
      session_snapshot_or.value().GetXSpaceByName("hostname0", &arena);
  TF_CHECK_OK(xspace0_or.status());
  google::protobuf::Arena arena2;
  auto xspace1_or =
      session_snapshot_or.value().GetXSpaceByName("hostname1", &arena2);
  EXPECT_FALSE(session_snapshot_or.value().HasAccessibleRunDir());
  TF_CHECK_OK(xspace1_or.status());
  EXPECT_THAT(xspace0_or.value()->hostnames(0), Eq("hostname0"));
  EXPECT_THAT(xspace1_or.value()->hostnames(0), Eq("hostname1"));
}

TEST(Repository, GetSSTableFile) {
  auto session_snapshot_or =
      SessionSnapshot::Create({"log/plugins/profile/hostname0.xplane.pb"},
                              /*xspaces=*/std::nullopt);
  TF_CHECK_OK(session_snapshot_or.status());
  auto sstable_path =
      session_snapshot_or.value().GetFilePath("trace_viewer@", "hostname0");
  auto not_found_path =
      session_snapshot_or.value().GetFilePath("memory_viewer", "hostname0");
  EXPECT_THAT(sstable_path, Eq("log/plugins/profile/hostname0.SSTABLE"));
  EXPECT_THAT(not_found_path, Eq(std::nullopt));
}

TEST(Repository, GetSSTableFileWithXSpace) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  // prepare host 0.
  auto space0 = std::make_unique<XSpace>();
  *(space0->add_hostnames()) = "hostname0";
  // with index 1 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space0));
  auto session_snapshot_or = SessionSnapshot::Create(
      {"log/plugins/profile/hostname0.xplane.pb"}, std::move(xspaces));
  TF_CHECK_OK(session_snapshot_or.status());
  auto file_path_init_by_xspace =
      session_snapshot_or.value().GetFilePath("trace_viewer@", "hostname0");
  // The file path should be disabled in this mode.
  EXPECT_THAT(file_path_init_by_xspace, Eq(std::nullopt));
}

TEST(Repository, MismatchedXSpaceAndPath) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  // prepare host 1.
  auto space1 = std::make_unique<XSpace>();
  *(space1->add_hostnames()) = "hostname1";
  // with index 0 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space1));

  // prepare host 0.
  auto space0 = std::make_unique<XSpace>();
  *(space0->add_hostnames()) = "hostname0";
  // with index 1 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space0));

  auto session_snapshot_or =
      SessionSnapshot::Create({"log/plugins/profile/hostname0.xplane.pb",
                               "log/plugins/profile/hostname1.xplane.pb"},
                              std::move(xspaces));
  auto error =
      "The hostname of xspace path and preloaded xpace don't match at index: "
      "0. \nThe host name of xpace path is hostname0 but the host name of "
      "preloaded xpace is hostname1.";
  EXPECT_THAT(session_snapshot_or.status().code(),
              Eq(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(session_snapshot_or.status().message(), error);
}

TEST(Repository, ClearCacheFiles) {
  // Create a temp directory for the test.
  auto temp_dir = ::testing::TempDir();
  auto profile_dir = tsl::io::JoinPath(temp_dir, "log/plugins/profile");
  TF_CHECK_OK(tsl::Env::Default()->RecursivelyCreateDir(profile_dir));
  auto xplane_path = tsl::io::JoinPath(profile_dir, "hostname0.xplane.pb");
  std::unique_ptr<tsl::WritableFile> xplane_file;
  TF_CHECK_OK(
      tsl::Env::Default()->NewAppendableFile(xplane_path, &xplane_file));

  std::vector<std::unique_ptr<XSpace>> xspaces;
  // prepare host 0.
  auto space0 = std::make_unique<XSpace>();
  *(space0->add_hostnames()) = "hostname0";
  // with index 1 which shouldn't impact the space finding by name.
  xspaces.push_back(std::move(space0));
  auto session_snapshot_or =
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt);
  TF_CHECK_OK(session_snapshot_or.status());
  EXPECT_TRUE(session_snapshot_or.value().HasAccessibleRunDir());

  // Generate Dummy HLO OpStats file and LLO XPlane cache file.
  OpStats op_stats;
  op_stats.set_allocated_run_environment(new RunEnvironment());
  TF_CHECK_OK(session_snapshot_or.value().WriteBinaryProto(
      StoredDataType::OP_STATS, "hostname0", op_stats));
  auto opt_statsfile_path = session_snapshot_or.value().GetHostDataFilePath(
      StoredDataType::OP_STATS, "hostname0");
  EXPECT_TRUE(opt_statsfile_path.value().has_value());

  XPlane llo_plane;
  TF_CHECK_OK(session_snapshot_or.value().WriteBinaryProto(
      StoredDataType::LLO_XPLANE, "hostname0", llo_plane));
  auto llo_xplane_path = session_snapshot_or.value().GetHostDataFilePath(
      StoredDataType::LLO_XPLANE, "hostname0");
  EXPECT_TRUE(llo_xplane_path.value().has_value());

  // Check that the cache files should be deleted
  TF_CHECK_OK(session_snapshot_or.value().ClearCacheFiles());
  opt_statsfile_path = session_snapshot_or.value().GetHostDataFilePath(
      StoredDataType::OP_STATS, "hostname0");
  EXPECT_FALSE(opt_statsfile_path.value().has_value());
  llo_xplane_path = session_snapshot_or.value().GetHostDataFilePath(
      StoredDataType::LLO_XPLANE, "hostname0");
  EXPECT_FALSE(llo_xplane_path.value().has_value());
  EXPECT_TRUE(tsl::Env::Default()->FileExists(xplane_path).ok());
}

TEST(Repository, GetXSpaceFromRiegeli) {
  auto temp_dir = ::testing::TempDir();
  auto profile_dir = tsl::io::JoinPath(temp_dir, "log/plugins/profile");
  TF_CHECK_OK(tsl::Env::Default()->RecursivelyCreateDir(profile_dir));
  auto xplane_path = tsl::io::JoinPath(profile_dir, "hostname0.xplane.riegeli");

  XSpace space1;
  space1.add_hostnames("hostname0");
  XPlane* plane1 = space1.add_planes();
  plane1->set_name("plane1");

  XSpace space2;
  space2.add_hostnames("hostname0");
  XPlane* plane2 = space2.add_planes();
  plane2->set_name("plane2");

  std::string contents;
  {
    riegeli::RecordWriter<riegeli::StringWriter<>> writer{
        riegeli::StringWriter<>(&contents)};
    writer.WriteRecord(space1);
    writer.WriteRecord(space2);
    writer.Close();
  }

  std::unique_ptr<tsl::WritableFile> file;
  TF_CHECK_OK(tsl::Env::Default()->NewWritableFile(xplane_path, &file));
  TF_CHECK_OK(file->Append(contents));
  TF_CHECK_OK(file->Close());

  auto session_snapshot_or =
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt);
  TF_CHECK_OK(session_snapshot_or.status());

  google::protobuf::Arena arena;
  auto xspace_or = session_snapshot_or.value().GetXSpace(0, &arena);
  TF_CHECK_OK(xspace_or.status());

  EXPECT_THAT(xspace_or.value()->hostnames(0), Eq("hostname0"));
  EXPECT_EQ(xspace_or.value()->planes_size(), 2);
  EXPECT_THAT(xspace_or.value()->planes(0).name(), Eq("plane1"));
  EXPECT_THAT(xspace_or.value()->planes(1).name(), Eq("plane2"));

  TF_CHECK_OK(tsl::Env::Default()->DeleteFile(xplane_path));
}

TEST(Repository, GetSanitizedXSpaceLoadsValidFile) {
  using ::absl_testing::IsOk;
  using ::testing::ElementsAre;

  tsl::Env* env = tsl::Env::Default();
  std::string run_dir =
      tsl::io::JoinPath(::testing::TempDir(), "sanitized_xspace_valid");
  ASSERT_THAT(env->RecursivelyCreateDir(run_dir), IsOk());

  std::string valid_path = tsl::io::JoinPath(run_dir, "host0.xplane.pb");
  XSpace expected_space;
  expected_space.add_hostnames("host0");
  ASSERT_THAT(tsl::WriteBinaryProto(env, valid_path, expected_space), IsOk());

  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({valid_path}, /*xspaces=*/std::nullopt);
  ASSERT_THAT(snapshot, IsOk());

  google::protobuf::Arena arena;
  absl::StatusOr<XSpace*> loaded =
      GetSanitizedXSpace(*snapshot, /*index=*/0, &arena);
  ASSERT_THAT(loaded, IsOk());
  ASSERT_NE(*loaded, nullptr);
  EXPECT_THAT((*loaded)->hostnames(), ElementsAre("host0"));
}

TEST(Repository, GetSanitizedXSpaceSanitizesNotFoundError) {
  using ::absl_testing::IsOk;
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  tsl::Env* env = tsl::Env::Default();
  std::string secret_dir =
      tsl::io::JoinPath(::testing::TempDir(), "secret_xspace_not_found");
  ASSERT_THAT(env->RecursivelyCreateDir(secret_dir), IsOk());

  std::string missing_path = tsl::io::JoinPath(secret_dir, "missing.xplane.pb");
  env->DeleteFile(missing_path).IgnoreError();

  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({missing_path}, /*xspaces=*/std::nullopt);
  ASSERT_THAT(snapshot, IsOk());

  google::protobuf::Arena arena;
  EXPECT_THAT(
      GetSanitizedXSpace(*snapshot, /*index=*/0, &arena),
      StatusIs(absl::StatusCode::kNotFound, AllOf(Eq("XSpace file not found."),
                                                  Not(HasSubstr(secret_dir)))));
}

TEST(Repository, GetSanitizedXSpaceSanitizesCorruptFileError) {
  using ::absl_testing::IsOk;
  using ::absl_testing::StatusIs;
  using ::testing::AllOf;
  using ::testing::HasSubstr;
  using ::testing::Not;

  tsl::Env* env = tsl::Env::Default();
  std::string secret_dir =
      tsl::io::JoinPath(::testing::TempDir(), "secret_xspace_corrupt");
  ASSERT_THAT(env->RecursivelyCreateDir(secret_dir), IsOk());

  std::string corrupt_path = tsl::io::JoinPath(secret_dir, "corrupt.xplane.pb");
  ASSERT_THAT(
      tsl::WriteStringToFile(env, corrupt_path, "not a valid binary proto"),
      IsOk());

  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({corrupt_path}, /*xspaces=*/std::nullopt);
  ASSERT_THAT(snapshot, IsOk());

  google::protobuf::Arena arena;
  EXPECT_THAT(GetSanitizedXSpace(*snapshot, /*index=*/0, &arena),
              StatusIs(absl::StatusCode::kDataLoss,
                       AllOf(Eq("Failed to read XSpace file."),
                             Not(HasSubstr(secret_dir)))));
}

TEST(Repository, HasCacheFilePrefersAllHostsOverNoHost) {
  using ::absl_testing::IsOk;
  using ::absl_testing::IsOkAndHolds;
  using ::testing::Pair;

  tsl::Env* env = tsl::Env::Default();
  std::string run_dir =
      tsl::io::JoinPath(::testing::TempDir(), "has_cache_file_precedence");
  ASSERT_THAT(env->RecursivelyCreateDir(run_dir), IsOk());

  absl::StatusOr<SessionSnapshot> snapshot =
      SessionSnapshot::Create({tsl::io::JoinPath(run_dir, "host0.xplane.pb")},
                              /*xspaces=*/std::nullopt);
  ASSERT_THAT(snapshot, IsOk());

  EXPECT_THAT(snapshot->HasCacheFile(StoredDataType::OP_STATS),
              IsOkAndHolds(Pair(false, "")));

  OpStats empty_stats;
  ASSERT_THAT(snapshot->WriteBinaryProto(StoredDataType::OP_STATS,
                                         kNoHostIdentifier, empty_stats),
              IsOk());
  EXPECT_THAT(snapshot->HasCacheFile(StoredDataType::OP_STATS),
              IsOkAndHolds(Pair(true, "")));

  ASSERT_THAT(snapshot->WriteBinaryProto(StoredDataType::OP_STATS,
                                         kAllHostsIdentifier, empty_stats),
              IsOk());
  EXPECT_THAT(
      snapshot->HasCacheFile(StoredDataType::OP_STATS),
      IsOkAndHolds(
          Pair(true, tsl::io::JoinPath(run_dir, "ALL_HOSTS.op_stats_v2.pb"))));
}

TEST(Repository, GetHostDataFilePathMatchesExactBasename) {
  using ::absl_testing::IsOk;
  using ::absl_testing::IsOkAndHolds;
  using ::testing::Optional;
  using ::testing::Pair;

  tsl::Env* env = tsl::Env::Default();
  std::string run_dir =
      tsl::io::JoinPath(::testing::TempDir(), "host_data_exact_basename");
  ASSERT_THAT(env->RecursivelyCreateDir(run_dir), IsOk());

  absl::StatusOr<SessionSnapshot> snapshot = SessionSnapshot::Create(
      {tsl::io::JoinPath(run_dir, "worker_NO_HOST.xplane.pb")},
      /*xspaces=*/std::nullopt);
  ASSERT_THAT(snapshot, IsOk());

  OpStats stats;
  ASSERT_THAT(snapshot->WriteBinaryProto(StoredDataType::OP_STATS,
                                         "worker_NO_HOST", stats),
              IsOk());
  EXPECT_THAT(snapshot->GetHostDataFilePath(StoredDataType::OP_STATS,
                                            kNoHostIdentifier),
              IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(snapshot->HasCacheFile(StoredDataType::OP_STATS),
              IsOkAndHolds(Pair(false, "")));
  EXPECT_THAT(
      snapshot->GetHostDataFilePath(StoredDataType::OP_STATS, "worker_NO_HOST"),
      IsOkAndHolds(Optional(
          tsl::io::JoinPath(run_dir, "worker_NO_HOST.op_stats_v2.pb"))));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
