#include "xprof/convert/xplane_to_tools_data.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "file/base/filesystem.h"
#include "file/base/options.h"
#include "file/base/path.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/kernel_viewer_registry.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_session_snapshot.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::tsl::profiler::kHostThreadsPlaneName;

XSpace CreateTestXSpace() {
  XSpace space;
  XPlane* plane = space.add_planes();
  plane->set_name(kHostThreadsPlaneName);

  // Setup Event Metadata
  int64_t event_id =
      static_cast<int64_t>(tsl::profiler::HostEventType::kTraceContext);
  XEventMetadata& event_metadata = (*plane->mutable_event_metadata())[event_id];
  event_metadata.set_id(event_id);
  event_metadata.set_name(
      GetHostEventTypeStr(tsl::profiler::HostEventType::kTraceContext));

  // Setup Stat Metadata
  const int64_t kGroupIdType =
      static_cast<int64_t>(tsl::profiler::StatType::kGroupId);
  XStatMetadata& group_id_metadata =
      (*plane->mutable_stat_metadata())[kGroupIdType];
  group_id_metadata.set_id(kGroupIdType);
  group_id_metadata.set_name("MetadataWithFoo");

  XLine* line = plane->add_lines();
  line->set_id(1);
  line->set_name("Test Line");

  XEvent* event = line->add_events();
  event->set_metadata_id(event_id);
  event->set_offset_ps(1000000000);
  event->set_duration_ps(100000000);
  XStat* stat = event->add_stats();
  stat->set_metadata_id(kGroupIdType);
  stat->set_int64_value(123);

  return space;
}

TEST(XplaneToToolsDataTest, TraceViewerSearchMetadataOption) {
  // Arrange
  std::string session_dir =
      file::JoinPath(testing::TempDir(), "xplane_to_tools_data_test");
  ASSERT_OK(file::CreateDir(session_dir, file::Defaults()));

  std::string xspace_path = file::JoinPath(session_dir, "test_host.xplane.pb");
  XSpace space = CreateTestXSpace();
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, space));

  absl::StatusOr<SessionSnapshot> session_snapshot =
      SessionSnapshot::Create({xspace_path}, std::nullopt);
  ASSERT_OK(session_snapshot);

  ToolOptions options;
  // Searching for "TraceContext" should match the event.
  // With search_metadata=true, it should load and return the metadata (e.g.
  // MetadataWithFoo)
  options["search_prefix"] = "TraceContext";
  options["search_metadata"] = true;
  options["resolution"] = "0";
  options["start_time_ms"] = "0.0";
  options["end_time_ms"] = "0.0";
  options["duration_ms"] = "0.0";

  // Act
  absl::StatusOr<std::string> tool_data = ConvertMultiXSpacesToToolData(
      *session_snapshot, "trace_viewer@", options);

  // Assert
  ASSERT_OK(tool_data);
  EXPECT_THAT(*tool_data, Not(IsEmpty()));
  EXPECT_THAT(*tool_data, HasSubstr("TraceContext"));
  EXPECT_THAT(*tool_data, HasSubstr("MetadataWithFoo"));

  // Arrange (No Metadata)
  // With search_metadata=false, it should still match the event but not return
  // its metadata
  ToolOptions options_no_metadata = options;
  options_no_metadata["search_metadata"] = false;

  // Act
  absl::StatusOr<std::string> tool_data_no_metadata =
      ConvertMultiXSpacesToToolData(*session_snapshot, "trace_viewer@",
                                    options_no_metadata);

  // Assert
  ASSERT_OK(tool_data_no_metadata);
  EXPECT_THAT(*tool_data_no_metadata, HasSubstr("TraceContext"));
  EXPECT_THAT(*tool_data_no_metadata, Not(HasSubstr("MetadataWithFoo")));

  // Clean up
  ASSERT_OK(file::RecursivelyDelete(session_dir, file::Defaults()));
}

TEST(XplaneToToolsDataTest, KernelViewerDispatch) {
  std::string session_dir =
      file::JoinPath(testing::TempDir(), "kernel_viewer_tools_data_test");
  ASSERT_OK(file::CreateDir(session_dir, file::Defaults()));
  absl::Cleanup delete_dir = [&session_dir] {
    file::RecursivelyDelete(session_dir, file::Defaults()).IgnoreError();
  };

  std::string xspace_path = file::JoinPath(session_dir, "test_host.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, CreateTestXSpace()));
  absl::StatusOr<SessionSnapshot> session_snapshot =
      SessionSnapshot::Create({xspace_path}, std::nullopt);
  ASSERT_OK(session_snapshot);

  RegisterKernelViewerHandler(nullptr);
  absl::Cleanup clear_handler = [] { RegisterKernelViewerHandler(nullptr); };

  ToolOptions options;
  options["kernel_name"] = "copy.1";
  EXPECT_THAT(ConvertMultiXSpacesToToolData(*session_snapshot, "kernel_viewer",
                                            options),
              StatusIs(absl::StatusCode::kUnimplemented));

  RegisterKernelViewerHandler(
      [](const SessionSnapshot& snapshot,
         const ToolOptions& opts) -> absl::StatusOr<std::string> {
        return absl::StrCat(
            snapshot.GetHostname(0), ":",
            GetParamWithDefault<std::string>(opts, "kernel_name", ""));
      });
  EXPECT_THAT(ConvertMultiXSpacesToToolData(*session_snapshot, "kernel_viewer",
                                            options),
              IsOkAndHolds("test_host:copy.1"));
}

TEST(XplaneToToolsDataTest, ToolNamesSucceedsWhenXSpaceHasUnsafeHloModuleName) {
  using ::testing::AllOf;
  using ::testing::ElementsAre;
  using ::testing::UnorderedElementsAre;

  std::string base_dir = file::JoinPath(
      testing::TempDir(), "tool_names_unsafe_hlo_module_name_test");
  std::string session_dir = file::JoinPath(base_dir, "run");
  ASSERT_OK(file::RecursivelyCreateDir(session_dir, file::Defaults()));
  absl::Cleanup delete_dir = [&base_dir] {
    file::RecursivelyDelete(base_dir, file::Defaults()).IgnoreError();
  };

  XSpace space = CreateTestXSpace();
  XPlane* metadata_plane = space.add_planes();
  metadata_plane->set_name(tsl::profiler::kMetadataPlaneName);
  tsl::profiler::XPlaneBuilder metadata_builder(metadata_plane);
  const XStatMetadata* hlo_stat_meta = metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  xla::HloProto hlo_proto;
  hlo_proto.mutable_hlo_module()->set_name("../escaped_module");
  XEventMetadata* event_meta =
      metadata_builder.GetOrCreateEventMetadata("escaped_mod");
  XStat* stat = event_meta->add_stats();
  stat->set_metadata_id(hlo_stat_meta->id());
  stat->set_bytes_value(hlo_proto.SerializeAsString());

  std::string xspace_path = file::JoinPath(session_dir, "test_host.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, space));
  absl::StatusOr<SessionSnapshot> session_snapshot =
      SessionSnapshot::Create({xspace_path}, std::nullopt);
  ASSERT_OK(session_snapshot);

  EXPECT_THAT(
      ConvertMultiXSpacesToToolData(*session_snapshot, "tool_names", {}),
      IsOkAndHolds(
          AllOf(HasSubstr("overview_page"), HasSubstr("trace_viewer@"))));

  std::vector<std::string> base_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(base_dir, &base_children));
  EXPECT_THAT(base_children, ElementsAre("run"));

  std::vector<std::string> session_children;
  ASSERT_OK(tsl::Env::Default()->GetChildren(session_dir, &session_children));
  EXPECT_THAT(session_children, UnorderedElementsAre("test_host.xplane.pb",
                                                     "NO_MODULE.hlo_proto.pb"));
}

TEST(XplaneToToolsDataTest,
     MegascaleStatsResolvesHostlessAndRejectsUnknownDefault) {
  std::string dir =
      file::JoinPath(::testing::TempDir(), "megascale_default_host_test");
  ASSERT_OK(file::RecursivelyCreateDir(dir, file::Defaults()));
  absl::Cleanup cleanup = [&dir] {
    file::RecursivelyDelete(dir, file::Defaults()).IgnoreError();
  };

  XSpace space;
  XPlane* plane = space.add_planes();
  plane->set_name(kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder builder(plane);
  tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(0);
  line.AddEvent(*builder.GetOrCreateEventMetadata("MegaScale:test"));

  std::string named_path = file::JoinPath(dir, "host0.xplane.pb");
  std::string dot_path = file::JoinPath(dir, ".xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(named_path, space));
  ASSERT_OK(xprof::WriteBinaryProto(dot_path, space));

  ToolOptions default_opts;
  default_opts["host_name"] = std::string("default");

  // Named-only session must reject "default" rather than silently serving
  // host0.
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot named_only,
      SessionSnapshot::Create({named_path}, /*xspaces=*/std::nullopt));
  EXPECT_THAT(ConvertMultiXSpacesToToolData(named_only, "megascale_stats",
                                            default_opts),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ToolOptions perfetto_default_opts = default_opts;
  perfetto_default_opts["perfetto"] = true;
  EXPECT_THAT(ConvertMultiXSpacesToToolData(named_only, "megascale_stats",
                                            perfetto_default_opts),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("Can't find host: default")));

  // Mixed session resolves "default" to the hostless ".xplane.pb" file.
  ASSERT_OK_AND_ASSIGN(SessionSnapshot mixed,
                       SessionSnapshot::Create({named_path, dot_path},
                                               /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpacesToToolData(mixed, "megascale_stats", default_opts),
      IsOkAndHolds(Not(IsEmpty())));
  EXPECT_THAT(ConvertMultiXSpacesToToolData(mixed, "megascale_stats",
                                            perfetto_default_opts),
              IsOkAndHolds(Not(IsEmpty())));
}

TEST(XplaneToToolsDataTest, MegascaleStatsPerfettoSanitizesFilesystemPaths) {
  std::string dir =
      file::JoinPath(::testing::TempDir(), "megascale_sanitize_path_test");
  ASSERT_OK(file::RecursivelyCreateDir(dir, file::Defaults()));
  absl::Cleanup cleanup = [&dir] {
    file::RecursivelyDelete(dir, file::Defaults()).IgnoreError();
  };

  std::string missing_path = file::JoinPath(dir, "host0.xplane.pb");
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_snapshot,
      SessionSnapshot::Create({missing_path}, /*xspaces=*/std::nullopt));
  ToolOptions opts;
  opts["host_name"] = std::string("host0");
  opts["perfetto"] = true;
  absl::StatusOr<std::string> missing_res =
      ConvertMultiXSpacesToToolData(missing_snapshot, "megascale_stats", opts);
  EXPECT_THAT(missing_res, StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(missing_res.status().message(), Not(HasSubstr(dir)));
  EXPECT_THAT(missing_res.status().message(),
              Not(HasSubstr("host0.xplane.pb")));

  std::string corrupt_path = file::JoinPath(dir, "host1.xplane.pb");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), corrupt_path,
                                   "\xff\xff\xff\xff"));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot corrupt_snapshot,
      SessionSnapshot::Create({corrupt_path}, /*xspaces=*/std::nullopt));
  opts["host_name"] = std::string("host1");
  absl::StatusOr<std::string> corrupt_res =
      ConvertMultiXSpacesToToolData(corrupt_snapshot, "megascale_stats", opts);
  EXPECT_FALSE(corrupt_res.ok());
  EXPECT_THAT(corrupt_res.status().message(), Not(HasSubstr(dir)));
  EXPECT_THAT(corrupt_res.status().message(),
              Not(HasSubstr("host1.xplane.pb")));
}

TEST(XplaneToToolsDataTest,
     MegascaleStatsPerfettoReturnsNotFoundForUnknownHost) {
  std::string dir =
      file::JoinPath(::testing::TempDir(), "megascale_unknown_host_test");
  ASSERT_OK(file::RecursivelyCreateDir(dir, file::Defaults()));
  absl::Cleanup cleanup = [&dir] {
    file::RecursivelyDelete(dir, file::Defaults()).IgnoreError();
  };

  std::string host_path = file::JoinPath(dir, "host0.xplane.pb");
  XSpace space;
  space.add_planes()->set_name(kHostThreadsPlaneName);
  ASSERT_OK(xprof::WriteBinaryProto(host_path, space));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot snapshot,
      SessionSnapshot::Create({host_path}, /*xspaces=*/std::nullopt));

  ToolOptions opts;
  opts["host_name"] = std::string("unknown_host");
  opts["perfetto"] = true;
  EXPECT_THAT(ConvertMultiXSpacesToToolData(snapshot, "megascale_stats", opts),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("Can't find host: unknown_host")));
}

TEST(XplaneToToolsDataTest,
     TraceViewerSanitizesFilesystemPathsAndPreservesValidationErrors) {
  std::string dir =
      file::JoinPath(::testing::TempDir(), "trace_viewer_sanitize_path_test");
  ASSERT_OK(file::RecursivelyCreateDir(dir, file::Defaults()));
  absl::Cleanup cleanup = [&dir] {
    file::RecursivelyDelete(dir, file::Defaults()).IgnoreError();
  };

  std::string missing_path = file::JoinPath(dir, "host0.xplane.pb");
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot missing_snapshot,
      SessionSnapshot::Create({missing_path}, /*xspaces=*/std::nullopt));
  for (absl::string_view tool : {"trace_viewer", "trace_viewer@",
                                 "kernel_utilization", "utilization_viewer"}) {
    absl::StatusOr<std::string> res =
        ConvertMultiXSpacesToToolData(missing_snapshot, tool, {});
    EXPECT_THAT(res, StatusIs(absl::StatusCode::kNotFound));
    EXPECT_THAT(res.status().message(), Not(HasSubstr(dir)));
    EXPECT_THAT(res.status().message(), Not(HasSubstr("host0.xplane.pb")));
  }

  ToolOptions bad_opts;
  bad_opts["resolution"] = std::string("abc");
  // Options validation must happen before XSpace I/O, so even a missing
  // XSpace returns InvalidArgument rather than NotFound.
  EXPECT_THAT(ConvertMultiXSpacesToToolData(missing_snapshot, "trace_viewer@",
                                            bad_opts),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("resolution must be a number")));

  std::string valid_path = file::JoinPath(dir, "valid_host.xplane.pb");
  XSpace space;
  space.add_planes()->set_name(kHostThreadsPlaneName);
  ASSERT_OK(xprof::WriteBinaryProto(valid_path, space));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot valid_snapshot,
      SessionSnapshot::Create({valid_path}, /*xspaces=*/std::nullopt));
  EXPECT_THAT(
      ConvertMultiXSpacesToToolData(valid_snapshot, "trace_viewer@", bad_opts),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("resolution must be a number")));

  // Multi-host `trace_viewer@` requests with invalid options must also preserve
  // the option validation error rather than overwriting it with the single-host
  // XSpaceSize() error.
  std::string valid_path_2 = file::JoinPath(dir, "valid_host_2.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(valid_path_2, space));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot multi_host_snapshot,
                       SessionSnapshot::Create({valid_path, valid_path_2},
                                               /*xspaces=*/std::nullopt));
  EXPECT_THAT(ConvertMultiXSpacesToToolData(multi_host_snapshot,
                                            "trace_viewer@", bad_opts),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("resolution must be a number")));
}

TEST(XplaneToToolsDataTest,
     StreamingTraceViewerMultiHostPreloadedReturnsUnimplemented) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::make_unique<XSpace>(CreateTestXSpace()));
  xspaces.push_back(std::make_unique<XSpace>(CreateTestXSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot preloaded_snapshot,
      SessionSnapshot::Create({"host0.xplane.pb", "host1.xplane.pb"},
                              std::move(xspaces)));
  ASSERT_FALSE(preloaded_snapshot.HasAccessibleRunDir());

  // Multi-host preloaded snapshots without an accessible run directory must
  // preserve kUnimplemented rather than falling through to
  // ValidateSingleTraceXSpace (kInvalidArgument / HTTP 400).
  EXPECT_THAT(
      ConvertMultiXSpacesToToolData(preloaded_snapshot, "trace_viewer@", {}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("streaming trace viewer hasn't been supported")));

  ToolOptions bad_opts;
  bad_opts["resolution"] = std::string("abc");
  EXPECT_THAT(ConvertMultiXSpacesToToolData(preloaded_snapshot,
                                            "trace_viewer@", bad_opts),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("resolution must be a number")));
}

TEST(XplaneToToolsDataTest,
     StreamingTraceViewerCacheHitSkipsXSpaceReadAndSanitizesWriteErrors) {
  std::string dir = file::JoinPath(::testing::TempDir(),
                                   "streaming_trace_cache_lazy_load_test");
  ASSERT_OK(file::RecursivelyCreateDir(dir, file::Defaults()));
  absl::Cleanup cleanup = [&dir] {
    file::RecursivelyDelete(dir, file::Defaults()).IgnoreError();
  };

  std::string xspace_path = file::JoinPath(dir, "test_host.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, CreateTestXSpace()));
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot snapshot,
      SessionSnapshot::Create({xspace_path}, /*xspaces=*/std::nullopt));

  ToolOptions options;
  options["resolution"] = "100";
  options["start_time_ms"] = "0.0";
  options["end_time_ms"] = "2.0";

  // Initial request generates the LevelDB trace cache.
  EXPECT_THAT(ConvertMultiXSpacesToToolData(snapshot, "trace_viewer@", options),
              IsOkAndHolds(HasSubstr("TraceContext")));

  // Deleting the backing XSpace proves subsequent cache hits do not eagerly
  // read or preprocess XSpace.
  ASSERT_OK(tsl::Env::Default()->DeleteFile(xspace_path));
  EXPECT_THAT(ConvertMultiXSpacesToToolData(snapshot, "trace_viewer@", options),
              IsOkAndHolds(HasSubstr("TraceContext")));

  // Removing one auxiliary cache table must invalidate the cache hit (not
  // serve partial tables) and return a sanitized NotFound while XSpace is
  // absent.
  std::optional<std::string> metadata_path = snapshot.MakeHostDataFilePath(
      StoredDataType::TRACE_EVENTS_METADATA_LEVELDB, "test_host");
  ASSERT_TRUE(metadata_path.has_value());
  ASSERT_OK(tsl::Env::Default()->DeleteFile(*metadata_path));
  absl::StatusOr<std::string> incomplete_res =
      ConvertMultiXSpacesToToolData(snapshot, "trace_viewer@", options);
  EXPECT_THAT(incomplete_res, StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(incomplete_res.status().message(), Not(HasSubstr(dir)));
  EXPECT_THAT(incomplete_res.status().message(),
              Not(HasSubstr("test_host.xplane.pb")));

  // Restoring XSpace allows atomic regeneration of the incomplete cache.
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, CreateTestXSpace()));
  EXPECT_THAT(ConvertMultiXSpacesToToolData(snapshot, "trace_viewer@", options),
              IsOkAndHolds(HasSubstr("TraceContext")));
  EXPECT_OK(tsl::Env::Default()->FileExists(*metadata_path));

  // Blocking atomic publish with a non-empty directory at the primary SSTable
  // path must return a sanitized write error without exposing server paths.
  ASSERT_OK(snapshot.ClearCacheFiles());
  std::optional<std::string> primary_sstable =
      snapshot.MakeHostDataFilePath(StoredDataType::TRACE_LEVELDB, "test_host");
  ASSERT_TRUE(primary_sstable.has_value());
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(*primary_sstable));
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(),
                                   file::JoinPath(*primary_sstable, "keep.txt"),
                                   "occupied"));
  absl::StatusOr<std::string> write_err =
      ConvertMultiXSpacesToToolData(snapshot, "trace_viewer@", options);
  EXPECT_FALSE(write_err.ok());
  EXPECT_THAT(write_err.status().message(),
              HasSubstr("Failed to write trace cache files."));
  EXPECT_THAT(write_err.status().message(), Not(HasSubstr(dir)));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
