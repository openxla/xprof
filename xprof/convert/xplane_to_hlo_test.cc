/* Copyright 2025 The OpenXLA Authors. All Rights Reserved.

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

#include "xprof/convert/xplane_to_hlo.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

class XPlaneToHloTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string temp_dir = testing::TempDir();
    profile_dir_ =
        tsl::io::JoinPath(temp_dir, "log/plugins/profile/hlo_proto_test_dir");
    CHECK_OK(tsl::Env::Default()->RecursivelyCreateDir(profile_dir_));
    xplane_path_ = tsl::io::JoinPath(profile_dir_, "hostname0.xplane.pb");
    std::unique_ptr<tsl::WritableFile> xplane_file;
    CHECK_OK(
        tsl::Env::Default()->NewAppendableFile(xplane_path_, &xplane_file));
  }

  void WriteDummyHloWithNode(absl::string_view module_name,
                             absl::string_view node_name) {
    xla::HloProto hlo;
    hlo.mutable_hlo_module()->set_name(std::string(module_name));
    xla::HloComputationProto* computation =
        hlo.mutable_hlo_module()->add_computations();
    computation->add_instructions()->set_name(std::string(node_name));
    std::string path = tsl::io::JoinPath(
        profile_dir_, absl::StrCat(module_name, ".hlo_proto.pb"));
    ASSERT_OK(xprof::WriteBinaryProto(path, hlo));
  }

  absl::StatusOr<SessionSnapshot> CreateSnapshot() {
    return SessionSnapshot::Create({xplane_path_}, /*xspaces=*/std::nullopt);
  }

  std::string profile_dir_;
  std::string xplane_path_;
};

TEST_F(XPlaneToHloTest, GetHloProtoByNodeNameSuccess) {
  // Arrange
  // Write an HloProto without an hlo_module.
  xla::HloProto empty_hlo;
  std::string empty_hlo_path =
      tsl::io::JoinPath(profile_dir_, "empty_module.hlo_proto.pb");
  ASSERT_OK(xprof::WriteBinaryProto(empty_hlo_path, empty_hlo));
  WriteDummyHloWithNode("other_module", "other_node");
  WriteDummyHloWithNode("my_module", "my_target_node");
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByNodeName(session_snapshot, "my_target_node");

  // Assert
  ASSERT_OK(hlo_proto_or.status());
  EXPECT_THAT(hlo_proto_or->hlo_module().name(), Eq("my_module"));
}

TEST_F(XPlaneToHloTest, GetHloProtoByNodeNameNotFound) {
  // Arrange
  // Write a bad HloProto file.
  std::string bad_hlo_path =
      tsl::io::JoinPath(profile_dir_, "bad_module.hlo_proto.pb");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), bad_hlo_path,
                                   "this is not a valid proto"));
  WriteDummyHloWithNode("my_module", "other_node");
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByNodeName(session_snapshot, "my_target_node");

  // Assert
  EXPECT_THAT(hlo_proto_or,
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("not found")));
}

TEST_F(XPlaneToHloTest, GetHloProtoByNodeNameIgnoresOtherFiles) {
  // Arrange
  // Write a dummy file that shouldn't be read.
  std::string other_file_path =
      tsl::io::JoinPath(profile_dir_, "some_other_file.txt");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), other_file_path,
                                   "not a proto"));

  // Also include a file ending in .hlo_proto.pb to cover ConsumeSuffix.
  std::string dummy_file_path =
      tsl::io::JoinPath(profile_dir_, ".hlo_proto.pb");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), dummy_file_path,
                                   "not a proto"));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByNodeName(session_snapshot, "my_target_node");

  // Assert
  EXPECT_FALSE(hlo_proto_or.ok());
}

TEST_F(XPlaneToHloTest, GetHloProtoByNodeNameInvalidDir) {
  // Arrange
  std::string temp_dir = testing::TempDir();
  std::string invalid_profile_dir =
      tsl::io::JoinPath(temp_dir, "non_existent_dir");
  std::string invalid_xplane_path =
      tsl::io::JoinPath(invalid_profile_dir, "hostname0.xplane.pb");

  absl::StatusOr<SessionSnapshot> session_snapshot_or =
      SessionSnapshot::Create({invalid_xplane_path}, /*xspaces=*/std::nullopt);
  ASSERT_OK(session_snapshot_or.status());
  const SessionSnapshot& session_snapshot = *session_snapshot_or;

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByNodeName(session_snapshot, "my_target_node");

  // Assert
  EXPECT_THAT(hlo_proto_or, StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(XPlaneToHloTest, GetHloProtoByProgramIdSuccess) {
  // Arrange
  // Write a dummy HloProto that matches.
  xla::HloProto dummy_hlo;
  dummy_hlo.mutable_hlo_module()->set_name("my_module_prog_123");

  std::string hlo_path =
      tsl::io::JoinPath(profile_dir_, "my_module_prog_123.hlo_proto.pb");
  ASSERT_OK(xprof::WriteBinaryProto(hlo_path, dummy_hlo));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByProgramId(session_snapshot, "prog_123");

  // Assert
  ASSERT_OK(hlo_proto_or.status());
  EXPECT_THAT(hlo_proto_or->hlo_module().name(), Eq("my_module_prog_123"));
}

TEST_F(XPlaneToHloTest, GetHloProtoByProgramIdNotFound) {
  // Arrange
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByProgramId(session_snapshot, "prog_456");

  // Assert
  EXPECT_THAT(hlo_proto_or,
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("not found")));
}

TEST_F(XPlaneToHloTest, GetHloProtoByOptionsSuccessModule) {
  // Arrange
  xla::HloProto dummy_hlo;
  dummy_hlo.mutable_hlo_module()->set_name("my_module");

  std::string hlo_path =
      tsl::io::JoinPath(profile_dir_, "my_module.hlo_proto.pb");
  ASSERT_OK(xprof::WriteBinaryProto(hlo_path, dummy_hlo));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());
  ToolOptions options;
  options.insert(
      {std::string(tensorflow::profiler::kModuleNameOption), "my_module"});

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByOptions(session_snapshot, options);

  // Assert
  ASSERT_OK(hlo_proto_or.status());
  EXPECT_THAT(hlo_proto_or->hlo_module().name(), Eq("my_module"));
}

TEST_F(XPlaneToHloTest, GetHloProtoByOptionsSuccessProgramId) {
  // Arrange
  xla::HloProto dummy_hlo;
  dummy_hlo.mutable_hlo_module()->set_name("my_module_prog_123");

  std::string hlo_path =
      tsl::io::JoinPath(profile_dir_, "my_module_prog_123.hlo_proto.pb");
  ASSERT_OK(xprof::WriteBinaryProto(hlo_path, dummy_hlo));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());
  ToolOptions options;
  options["program_id"] = "prog_123";

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByOptions(session_snapshot, options);

  // Assert
  ASSERT_OK(hlo_proto_or.status());
  EXPECT_THAT(hlo_proto_or->hlo_module().name(), Eq("my_module_prog_123"));
}

TEST_F(XPlaneToHloTest, GetHloProtoByOptionsFailure) {
  // Arrange
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot, CreateSnapshot());
  ToolOptions options;

  // Act
  absl::StatusOr<xla::HloProto> hlo_proto_or =
      GetHloProtoByOptions(session_snapshot, options);

  // Assert
  EXPECT_THAT(hlo_proto_or, StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("Can not load")));
}

std::string CreateIsolatedTestDir() {
  return tsl::io::JoinPath(
      testing::TempDir(),
      testing::UnitTest::GetInstance()->current_test_info()->name());
}

XSpace BuildXSpaceWithHloModules(
    const std::vector<std::pair<absl::string_view, absl::string_view>>&
        event_and_modules) {
  XSpace xspace;
  XPlane* metadata_plane = xspace.add_planes();
  metadata_plane->set_name(tsl::profiler::kMetadataPlaneName);
  tsl::profiler::XPlaneBuilder metadata_builder(metadata_plane);
  const XStatMetadata* hlo_stat_meta = metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  for (const auto& [event_name, module_name] : event_and_modules) {
    xla::HloProto hlo_proto;
    hlo_proto.mutable_hlo_module()->set_name(std::string(module_name));
    XEventMetadata* event_meta =
        metadata_builder.GetOrCreateEventMetadata(event_name);
    XStat* stat = event_meta->add_stats();
    stat->set_metadata_id(hlo_stat_meta->id());
    stat->set_bytes_value(hlo_proto.SerializeAsString());
  }
  return xspace;
}

TEST(XPlaneToHloSecurityTest, GetHloProtoByModuleNameRejectsInvalidNames) {
  std::string base_dir = CreateIsolatedTestDir();
  std::string run_dir = tsl::io::JoinPath(base_dir, "run");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  // Place a valid HloProto outside the session run directory so traversal
  // would succeed if unblocked.
  xla::HloProto victim_hlo;
  victim_hlo.mutable_hlo_module()->set_name("victim");
  ASSERT_OK(xprof::WriteBinaryProto(
      tsl::io::JoinPath(base_dir, "victim.hlo_proto.pb"), victim_hlo));

  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, XSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  const std::vector<std::string> invalid_module_names = {
      "",        ".",        "..",    "../victim",
      "sub/mod", "sub\\mod", "C:mod", std::string("mod\0evil", 8),
  };
  for (const std::string& bad_name : invalid_module_names) {
    SCOPED_TRACE(bad_name);
    EXPECT_THAT(GetHloProtoByModuleName(session_snapshot, bad_name),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(XPlaneToHloSecurityTest,
     GetHloProtoByModuleNameAcceptsValidComplexNamesAndSanitizesNotFound) {
  std::string run_dir = CreateIsolatedTestDir();
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  constexpr absl::string_view kComplexModule = "jit_add(3326385976583000095)";
  xla::HloProto dummy_hlo;
  dummy_hlo.mutable_hlo_module()->set_name(std::string(kComplexModule));
  ASSERT_OK(xprof::WriteBinaryProto(
      tsl::io::JoinPath(run_dir, absl::StrCat(kComplexModule, ".hlo_proto.pb")),
      dummy_hlo));

  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, XSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(
      xla::HloProto loaded_hlo,
      GetHloProtoByModuleName(session_snapshot, kComplexModule));
  EXPECT_THAT(loaded_hlo.hlo_module().name(), Eq(kComplexModule));

  EXPECT_THAT(
      GetHloProtoByModuleName(session_snapshot, "missing_module(1)"),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(HasSubstr(".hlo_proto.pb"), HasSubstr("not found"),
                     Not(HasSubstr(session_snapshot.GetSessionRunDir())))));
}

TEST(XPlaneToHloSecurityTest,
     GetHloProtoByNodeNameAndProgramIdSanitizeNotFoundErrors) {
  std::string base_dir = CreateIsolatedTestDir();
  std::string empty_dir = tsl::io::JoinPath(base_dir, "empty_run");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(empty_dir));
  std::string xplane_path = tsl::io::JoinPath(empty_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, XSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot empty_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  EXPECT_THAT(
      GetHloProtoByNodeName(empty_snapshot, "missing_node"),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(HasSubstr("not found"),
                     Not(HasSubstr(empty_snapshot.GetSessionRunDir())))));
  EXPECT_THAT(
      GetHloProtoByProgramId(empty_snapshot, "missing_prog"),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(HasSubstr("not found"),
                     Not(HasSubstr(empty_snapshot.GetSessionRunDir())))));

  std::string missing_dir = tsl::io::JoinPath(base_dir, "nonexistent_run");
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(missing_dir, "hostname0.xplane.pb")},
          /*xspaces=*/std::nullopt));

  EXPECT_THAT(GetHloProtoByNodeName(missing_snapshot, "missing_node"),
              StatusIs(absl::StatusCode::kNotFound,
                       Not(HasSubstr(missing_snapshot.GetSessionRunDir()))));
  EXPECT_THAT(GetHloProtoByProgramId(missing_snapshot, "missing_prog"),
              StatusIs(absl::StatusCode::kNotFound,
                       Not(HasSubstr(missing_snapshot.GetSessionRunDir()))));
  EXPECT_THAT(ConvertMultiXSpaceToHloProto(missing_snapshot),
              StatusIs(absl::StatusCode::kNotFound,
                       Not(HasSubstr(missing_snapshot.GetSessionRunDir()))));
}

TEST(
    XPlaneToHloSecurityTest,
    ConvertMultiXSpaceToHloProtoSkipsTraversalModuleNameAndSavesValidSiblings) {
  std::string base_dir = CreateIsolatedTestDir();
  std::string run_dir = tsl::io::JoinPath(base_dir, "run");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  XSpace xspace = BuildXSpaceWithHloModules(
      {{"valid_mod", "valid_mod"}, {"escaped_mod", "../escaped_module"}});
  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, xspace));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  EXPECT_THAT(ConvertMultiXSpaceToHloProto(session_snapshot),
              IsOkAndHolds(true));

  // Verify the traversal module name never writes outside `run_dir`, while the
  // valid sibling module is saved and readable.
  std::vector<std::string> base_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(base_dir, &base_children));
  EXPECT_THAT(base_children, ElementsAre("run"));

  std::vector<std::string> run_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(run_dir, &run_children));
  EXPECT_THAT(run_children, UnorderedElementsAre("hostname0.xplane.pb",
                                                 "valid_mod(1).hlo_proto.pb"));

  ASSERT_OK_AND_ASSIGN(
      xla::HloProto loaded_hlo,
      GetHloProtoByModuleName(session_snapshot, "valid_mod(1)"));
  EXPECT_THAT(loaded_hlo.hlo_module().name(), Eq("valid_mod"));
}

TEST(XPlaneToHloSecurityTest,
     ConvertMultiXSpaceToHloProtoWritesNoModuleWhenOnlyUnsafeNamesExist) {
  std::string base_dir = CreateIsolatedTestDir();
  std::string run_dir = tsl::io::JoinPath(base_dir, "run");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  XSpace xspace = BuildXSpaceWithHloModules(
      {{"escaped_mod", "../escaped_module"}, {"slash_mod", "sub/mod"}});
  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, xspace));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  EXPECT_THAT(ConvertMultiXSpaceToHloProto(session_snapshot),
              IsOkAndHolds(false));

  // Nothing is written outside `run_dir`, and NO_MODULE marker is cached inside
  // `run_dir` so subsequent lookups return false cleanly without re-parsing.
  std::vector<std::string> base_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(base_dir, &base_children));
  EXPECT_THAT(base_children, ElementsAre("run"));

  std::vector<std::string> run_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(run_dir, &run_children));
  EXPECT_THAT(run_children, UnorderedElementsAre("hostname0.xplane.pb",
                                                 "NO_MODULE.hlo_proto.pb"));

  EXPECT_THAT(ConvertMultiXSpaceToHloProto(session_snapshot),
              IsOkAndHolds(false));
}

TEST(XPlaneToHloSecurityTest,
     GetHloProtoByModuleNameSanitizesNonNotFoundErrors) {
  std::string run_dir = CreateIsolatedTestDir();
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, XSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  // Overlong filename triggers a filesystem error (ENAMETOOLONG) without
  // disclosing `run_dir`.
  EXPECT_THAT(GetHloProtoByModuleName(session_snapshot, std::string(300, 'a')),
              StatusIs(Not(absl::StatusCode::kOk), Not(HasSubstr(run_dir))));

  // Corrupt proto triggers kDataLoss without disclosing `run_dir` or the
  // `.hlo_proto.pb` suffix.
  std::string corrupt_path = tsl::io::JoinPath(run_dir, "corrupt.hlo_proto.pb");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), corrupt_path,
                                   "not a valid binary proto"));
  EXPECT_THAT(GetHloProtoByModuleName(session_snapshot, "corrupt"),
              StatusIs(absl::StatusCode::kDataLoss,
                       AllOf(Not(HasSubstr(run_dir)),
                             Not(HasSubstr(".hlo_proto.pb")))));

  // Directory at target path triggers a non-NotFound error without disclosing
  // `run_dir` or the `.hlo_proto.pb` suffix.
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(
      tsl::io::JoinPath(run_dir, "dir_module.hlo_proto.pb")));
  EXPECT_THAT(
      GetHloProtoByModuleName(session_snapshot, "dir_module"),
      StatusIs(
          AllOf(Not(absl::StatusCode::kOk), Not(absl::StatusCode::kNotFound)),
          AllOf(Not(HasSubstr(run_dir)), Not(HasSubstr(".hlo_proto.pb")))));
}

TEST(XPlaneToHloSecurityTest,
     ConvertMultiXSpaceToHloProtoSanitizesMissingXSpaceInExistingDir) {
  std::string run_dir = CreateIsolatedTestDir();
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  // Existing empty run directory referencing a missing `.xplane.pb` file must
  // exercise the `GetXSpace` NotFound path and omit `run_dir`.
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot,
                       SessionSnapshot::Create(
                           {tsl::io::JoinPath(run_dir, "hostname0.xplane.pb")},
                           /*xspaces=*/std::nullopt));

  EXPECT_THAT(ConvertMultiXSpaceToHloProto(session_snapshot),
              StatusIs(absl::StatusCode::kNotFound,
                       AllOf(HasSubstr("XSpace file not found"),
                             Not(HasSubstr(run_dir)))));
}

TEST(XPlaneToHloSecurityTest,
     ConvertMultiXSpaceToHloProtoSanitizesWriteAndDirListingErrors) {
  std::string base_dir = CreateIsolatedTestDir();
  std::string run_dir = tsl::io::JoinPath(base_dir, "run");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(run_dir));

  // Synthetic XSpace with an overlong module name causes WriteBinaryProto to
  // fail with ENAMETOOLONG; the returned status must not leak `run_dir`.
  const std::string overlong_module(300, 'b');
  XSpace xspace =
      BuildXSpaceWithHloModules({{"overlong_mod", overlong_module}});
  std::string xplane_path = tsl::io::JoinPath(run_dir, "hostname0.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xplane_path, xspace));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot write_snapshot,
      SessionSnapshot::Create({xplane_path}, /*xspaces=*/std::nullopt));

  EXPECT_THAT(ConvertMultiXSpaceToHloProto(write_snapshot),
              StatusIs(Not(absl::StatusCode::kOk), Not(HasSubstr(run_dir))));

  // Non-directory session_run_dir triggers a non-NotFound error in
  // GetHloProtoDirFiles without leaking the path.
  std::string file_as_dir = tsl::io::JoinPath(base_dir, "not_a_dir");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), file_as_dir, "file"));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot file_dir_snapshot,
      SessionSnapshot::Create(
          {tsl::io::JoinPath(file_as_dir, "hostname0.xplane.pb")},
          /*xspaces=*/std::nullopt));

  EXPECT_THAT(
      GetHloProtoByNodeName(file_dir_snapshot, "any_node"),
      StatusIs(Not(absl::StatusCode::kOk), Not(HasSubstr(file_as_dir))));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
