#include "xprof/convert/xplane_to_tools_data.h"

#include <cstdint>
#include <optional>
#include <string>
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
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/inference_stats_processor.h"
#include "xprof/convert/kernel_viewer_registry.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
#if defined(PLATFORM_GOOGLE)
using ::testing::AllOf;
#endif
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

TEST(XplaneToToolsDataTest, RooflineModelForwardsApplyTimeScaleMultiplier) {
  std::string session_dir =
      file::JoinPath(testing::TempDir(), "roofline_dvfs_tools_data_test");
  ASSERT_OK(file::CreateDir(session_dir, file::Defaults()));
  absl::Cleanup delete_dir = [&session_dir] {
    file::RecursivelyDelete(session_dir, file::Defaults()).IgnoreError();
  };

  std::string xspace_path = file::JoinPath(session_dir, "test_host.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, CreateTestXSpace()));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot,
                       SessionSnapshot::Create({xspace_path}, std::nullopt));

  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(HardwareType::TPU);
  op_stats.mutable_run_environment()->set_device_type("TPU v5");
  op_stats.mutable_run_environment()->set_device_core_count(1);
  auto* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(100.0);
  perf_env->set_has_merged_vmem(true);
  for (int i = 0; i < 7; ++i) {
    perf_env->add_peak_bws_giga_bytes_per_second(1000.0);
  }
  OpMetricsDb* db = op_stats.mutable_device_op_metrics_db();
  db->set_total_time_ps(2000000);
  db->set_total_op_time_ps(2000000);
  db->set_normalized_total_op_time_ps(1000000);
  OpMetrics* op = db->add_metrics_db();
  op->set_name("fusion.1");
  op->set_category("convolution");
  op->set_occurrences(1);
  op->set_time_ps(2000000);
  op->set_self_time_ps(2000000);
  op->set_normalized_time_ps(1000000);
  op->set_flops_v2(100000.0);
  op->set_bytes_accessed(2048);
  auto* vmem = op->add_memory_accessed_breakdown();
  vmem->set_memory_space(PerformanceInfo::MemoryAccessed::VMEM);
  vmem->set_operation_type(OpMetrics::MemoryAccessed::READ);
  vmem->set_bytes_accessed(2048);

  ASSERT_OK(WriteBinaryProto(session_snapshot, StoredDataType::OP_STATS,
                             kAllHostsIdentifier, op_stats));

  ToolOptions options_off = {{"apply_time_scale_multiplier", false}};
  ToolOptions options_on = {{"apply_time_scale_multiplier", true}};
  ASSERT_OK_AND_ASSIGN(std::string json_off,
                       ConvertMultiXSpacesToToolData(
                           session_snapshot, "roofline_model", options_off));
  ASSERT_OK_AND_ASSIGN(std::string json_on,
                       ConvertMultiXSpacesToToolData(
                           session_snapshot, "roofline_model", options_on));

  EXPECT_NE(json_off, json_on);
  nlohmann::json table_off = nlohmann::json::parse(json_off)[0];
  nlohmann::json table_on = nlohmann::json::parse(json_on)[0];
  auto col_idx = [&](const char* id) {
    for (int i = 0; i < static_cast<int>(table_on["cols"].size()); ++i) {
      if (table_on["cols"][i]["id"] == id) return i;
    }
    return -1;
  };
  int vmem_col = col_idx("vmem_read_bw");
  int eff_col = col_idx("compute_efficiency");
  ASSERT_GE(vmem_col, 0);
  ASSERT_GE(eff_col, 0);
  EXPECT_GT(table_on["rows"][0]["c"][vmem_col]["v"].get<double>(), 0.0);
  EXPECT_NEAR(table_on["rows"][0]["c"][vmem_col]["v"].get<double>(),
              2.0 * table_off["rows"][0]["c"][vmem_col]["v"].get<double>(),
              1e-6);
  EXPECT_NEAR(table_on["rows"][0]["c"][eff_col]["v"].get<double>(),
              2.0 * table_off["rows"][0]["c"][eff_col]["v"].get<double>(),
              1e-6);
}

TEST(XplaneToToolsDataTest, InferenceProfileForwardsSessionIdAndOmitsAvgLink) {
  std::string logdir = file::JoinPath(testing::TempDir(), "logdir");
  std::string session_dir =
      file::JoinPath(logdir, "plugins", "profile", "run1");
  ASSERT_OK(file::RecursivelyCreateDir(session_dir, file::Defaults()));
  absl::Cleanup delete_dir = [&logdir] {
    file::RecursivelyDelete(logdir, file::Defaults()).IgnoreError();
  };

  XSpace space;
  XPlane* host_plane = space.add_planes();
  host_plane->set_name(kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder builder(host_plane);
  tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(0);
  auto* session_run_meta = builder.GetOrCreateEventMetadata(
      GetHostEventTypeStr(tsl::profiler::HostEventType::kSessionRun));
  tsl::profiler::XEventBuilder event = line.AddEvent(*session_run_meta);
  event.SetOffsetPs(1000);
  event.SetDurationPs(5000);
  event.AddStatValue(*builder.GetOrCreateStatMetadata(
                         GetStatTypeStr(tsl::profiler::StatType::kIsRoot)),
                     static_cast<int64_t>(1));
  event.AddStatValue(*builder.GetOrCreateStatMetadata(
                         GetStatTypeStr(tsl::profiler::StatType::kModelId)),
                     "my_model");

  std::string xspace_path = file::JoinPath(session_dir, "test_host.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(xspace_path, space));
  ASSERT_OK_AND_ASSIGN(SessionSnapshot session_snapshot,
                       SessionSnapshot::Create({xspace_path}, std::nullopt));

  auto first_link = [](const std::string& json_str) -> std::string {
    nlohmann::json tables = nlohmann::json::parse(json_str);
    return tables[1]["rows"][0]["c"][tables[1]["cols"].size() - 1]["v"];
  };
#if defined(PLATFORM_GOOGLE)
  auto has_run = [](const std::string& run) {
    return AllOf(HasSubstr(absl::StrCat("/trace_viewer/", run, "?")),
                 Not(HasSubstr("logdir")), Not(HasSubstr("plugins")));
  };
#endif

  ASSERT_OK_AND_ASSIGN(
      std::string json_str,
      ConvertMultiXSpacesToToolData(session_snapshot, "inference_profile", {}));
  nlohmann::json tables = nlohmann::json::parse(json_str);
  ASSERT_GE(tables.size(), 2);
  const nlohmann::json& rows = tables[1]["rows"];
  ASSERT_EQ(rows.size(), 2);  // 1 sampled request + 1 Average row.
  const int url_col = static_cast<int>(tables[1]["cols"].size()) - 1;
  // Without an explicit session_id option, omit trace viewer links rather than
  // guessing a truncated basename.
  EXPECT_EQ(rows[0]["c"][url_col]["v"], "N/A");
  EXPECT_EQ(rows[1]["c"][0]["v"], "Average");
  EXPECT_EQ(rows[1]["c"][url_col]["v"], "N/A");

  ToolOptions opts = {{"session_id", std::string("train/run1")}};
  ASSERT_OK_AND_ASSIGN(std::string explicit_json,
                       ConvertMultiXSpacesToToolData(
                           session_snapshot, "inference_profile", opts));
  nlohmann::json explicit_tables = nlohmann::json::parse(explicit_json);
  ASSERT_GE(explicit_tables.size(), 2);
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(
      first_link(explicit_json),
      AllOf(has_run("train%2Frun1"), Not(HasSubstr("selected_group_ids=0,"))));
#else
  EXPECT_EQ(first_link(explicit_json), "N/A");
#endif
  EXPECT_EQ(explicit_tables[1]["rows"][1]["c"][0]["v"], "Average");
  EXPECT_EQ(explicit_tables[1]["rows"][1]["c"][url_col]["v"], "N/A");

  xprof::InferenceStatsProcessor processor({});
  ASSERT_OK(processor.ProcessSession(session_snapshot, {}));
  EXPECT_EQ(first_link(processor.GetData()), "N/A");
  ASSERT_OK(processor.ProcessSession(session_snapshot, opts));
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(first_link(processor.GetData()), has_run("train%2Frun1"));
#else
  EXPECT_EQ(first_link(processor.GetData()), "N/A");
#endif
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
