#include "xprof/convert/multi_xspace_to_inference_stats.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "xla/tsl/profiler/utils/device_utils.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/data_table_utils.h"
#include "xprof/convert/inference_stats.h"
#include "xprof/convert/repository.h"
#include "plugin/xprof/protobuf/inference_stats.pb.h"
#include "xprof/utils/event_span.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Field;
#if defined(PLATFORM_GOOGLE)
using ::testing::HasSubstr;
#endif
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Property;

using ::tsl::profiler::DeviceType;
using ::tsl::profiler::GetHostEventTypeStr;
using ::tsl::profiler::GetStatTypeStr;
using ::tsl::profiler::GroupMetadata;
using ::tsl::profiler::GroupMetadataMap;
using ::tsl::profiler::HostEventType;
using ::tsl::profiler::kHostThreadsPlaneName;
using ::tsl::profiler::kTpuPlanePrefix;
using ::tsl::profiler::kXlaModuleLineName;
using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XEventMetadata;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XStatsBuilder;

class ConvertMultiXSpaceToInferenceStatsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Set up mock XSpace data here.
    xspace_ = std::make_unique<XSpace>();
    XPlane* plane = xspace_->add_planes();
    plane->set_name(kHostThreadsPlaneName);
    // Add more lines and events to simulate real data
    XLine* line = plane->add_lines();
    line->set_name("MyThread");
    XEvent* event = line->add_events();
    event->set_offset_ps(1000);
    event->set_duration_ps(2000);
    // Add stats to the event
    XStat* stat = event->add_stats();
    stat->set_int64_value(12345);
  }

  std::unique_ptr<XSpace> xspace_;
};

TEST_F(ConvertMultiXSpaceToInferenceStatsTest, TestWithMultipleXSpaces) {
  std::string test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  std::string path = absl::StrCat("ram://", test_name, "/");
  std::vector<std::string> paths = {absl::StrCat(path, "hostname1.xplane.pb"),
                                    absl::StrCat(path, "hostname2.xplane.pb")};

  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.push_back(std::make_unique<XSpace>());
  xspaces.push_back(std::make_unique<XSpace>());

  absl::StatusOr<SessionSnapshot> session_snapshot_status =
      SessionSnapshot::Create(paths, std::move(xspaces));
  SessionSnapshot session_snapshot = std::move(session_snapshot_status.value());

  InferenceStats inference_stats;
  absl::Status status = ConvertMultiXSpaceToInferenceStats(
      session_snapshot, "request", "batch", &inference_stats);

  EXPECT_OK(status);
}

TEST_F(ConvertMultiXSpaceToInferenceStatsTest,
       PopulatesProgramIdFromTpuModuleMetadata) {
  XSpace xspace;

  // 1. Set up TPU device plane (/device:TPU:0)
  XPlane* device_plane = xspace.add_planes();
  device_plane->set_name(absl::StrCat(kTpuPlanePrefix, "0"));
  XPlaneBuilder device_builder(device_plane);
  XLineBuilder xla_line = device_builder.GetOrCreateLine(0);
  xla_line.SetName(kXlaModuleLineName);

  // Store program_id on XEventMetadata
  constexpr uint64_t kExpectedProgramId = 9876543210ULL;
  constexpr int64_t kGroupId = 42;
  XEventMetadata* event_metadata =
      device_builder.GetOrCreateEventMetadata("my_hlo_module");
  XStatsBuilder<XEventMetadata> metadata_stats(event_metadata, &device_builder);
  metadata_stats.AddStatValue(*device_builder.GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kProgramId)),
                              kExpectedProgramId);

  // Create TPU device event referencing the metadata and carrying kGroupId
  XEventBuilder compute_event = xla_line.AddEvent(*event_metadata);
  compute_event.SetTimestampNs(1000);
  compute_event.SetDurationNs(2000);
  compute_event.AddStatValue(*device_builder.GetOrCreateStatMetadata(
                                 GetStatTypeStr(StatType::kGroupId)),
                             kGroupId);

  // 2. Set up Host CPU plane (/host:CPU) with ProcessBatch event
  XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(kHostThreadsPlaneName);
  XPlaneBuilder host_builder(host_plane);
  XLineBuilder host_line = host_builder.GetOrCreateLine(0);
  host_line.SetName("BatchThread");

  XEventMetadata* batch_metadata = host_builder.GetOrCreateEventMetadata(
      GetHostEventTypeStr(HostEventType::kProcessBatch));
  XEventBuilder batch_event = host_line.AddEvent(*batch_metadata);
  batch_event.SetTimestampNs(500);
  batch_event.SetDurationNs(3000);
  batch_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGroupId)),
      kGroupId);

  // 3. Populate group metadata
  GroupMetadataMap group_metadata_map;
  group_metadata_map[kGroupId] = GroupMetadata();

  // 4. Run GenerateInferenceStats
  std::vector<XPlane*> device_traces = {device_plane};
  StepEvents nonoverlapped_step_events;
  InferenceStats inference_stats;
  GenerateInferenceStats(device_traces, nonoverlapped_step_events,
                         group_metadata_map, xspace, DeviceType::kTpu,
                         /*host_id=*/0, &inference_stats);

  // 5. Assert batch_details has program_id populated!
  EXPECT_THAT(
      inference_stats.inference_stats_per_host(),
      Contains(Pair(
          0,
          Property(&PerHostInferenceStats::batch_details,
                   Contains(AllOf(Property(&BatchDetail::batch_id, kGroupId),
                                  Property(&BatchDetail::program_ids,
                                           Contains(kExpectedProgramId))))))));

  // 6. Verify data table generation exports Program ID(s) column
  bool has_batching = true;
  bool has_tensor_pattern = false;
  std::vector<std::string> sorted_model_ids = {"my_model"};
  std::vector<DataTable> tables;
  SampledInferenceStatsProto sampled_stats;
  SampledPerModelInferenceStatsProto per_model_sampled;
  const auto& batch_detail =
      inference_stats.inference_stats_per_host().at(0).batch_details(0);
  *per_model_sampled.add_sampled_batches() = batch_detail;
  sampled_stats.mutable_sampled_inference_stats_per_model()->insert(
      {0, per_model_sampled});
  inference_stats.mutable_inference_stats_per_model()->insert(
      {0, PerModelInferenceStats()});
  inference_stats.mutable_model_id_db()->mutable_id_to_index()->insert(
      {"my_model", 0});
  GeneratePerModelInferenceDataTables(
      inference_stats, sampled_stats, sorted_model_ids, tables, has_batching,
      has_tensor_pattern, "test_session", /*is_tpu=*/true);
  EXPECT_THAT(
      tables,
      ElementsAre(
          testing::_,
          AllOf(Property(&DataTable::GetColumns,
                         Contains(AllOf(
                             Field(&TableColumn::type, "string"),
                             Field(&TableColumn::label, "Program ID(s)")))),
                Property(&DataTable::GetRows, Not(IsEmpty())))));
}

TEST_F(ConvertMultiXSpaceToInferenceStatsTest,
       ExtractsProgramIdFromEventNameIfStatMissing) {
  XSpace xspace;

  // 1. Set up TPU device plane (/device:TPU:0)
  XPlane* device_plane = xspace.add_planes();
  device_plane->set_name(absl::StrCat(kTpuPlanePrefix, "0"));
  XPlaneBuilder device_builder(device_plane);
  XLineBuilder xla_line = device_builder.GetOrCreateLine(0);
  xla_line.SetName(kXlaModuleLineName);

  // Expected program ID matches the 12345 in the string
  constexpr uint64_t kExpectedProgramId = 12345ULL;
  constexpr int64_t kGroupId = 42;

  // Note: kProgramId stat is NOT added; the program ID string format is used
  // instead.
  XEventMetadata* event_metadata =
      device_builder.GetOrCreateEventMetadata("my_hlo_module(12345)");

  // Create TPU device event referencing the metadata and carrying kGroupId
  XEventBuilder compute_event = xla_line.AddEvent(*event_metadata);
  compute_event.SetTimestampNs(1000);
  compute_event.SetDurationNs(2000);
  compute_event.AddStatValue(*device_builder.GetOrCreateStatMetadata(
                                 GetStatTypeStr(StatType::kGroupId)),
                             kGroupId);

  // 2. Set up Host CPU plane (/host:CPU) with ProcessBatch event
  XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(kHostThreadsPlaneName);
  XPlaneBuilder host_builder(host_plane);
  XLineBuilder host_line = host_builder.GetOrCreateLine(0);
  host_line.SetName("BatchThread");

  XEventMetadata* batch_metadata = host_builder.GetOrCreateEventMetadata(
      GetHostEventTypeStr(HostEventType::kProcessBatch));
  XEventBuilder batch_event = host_line.AddEvent(*batch_metadata);
  batch_event.SetTimestampNs(500);
  batch_event.SetDurationNs(3000);
  batch_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGroupId)),
      kGroupId);

  // 3. Populate group metadata
  GroupMetadataMap group_metadata_map;
  group_metadata_map[kGroupId] = GroupMetadata();

  // 4. Run GenerateInferenceStats
  std::vector<XPlane*> device_traces = {device_plane};
  StepEvents nonoverlapped_step_events;
  InferenceStats inference_stats;
  GenerateInferenceStats(device_traces, nonoverlapped_step_events,
                         group_metadata_map, xspace, DeviceType::kTpu,
                         /*host_id=*/0, &inference_stats);

  // 5. Assert batch_details has program_id populated!
  EXPECT_THAT(
      inference_stats.inference_stats_per_host(),
      Contains(Pair(
          0,
          Property(&PerHostInferenceStats::batch_details,
                   Contains(AllOf(Property(&BatchDetail::batch_id, kGroupId),
                                  Property(&BatchDetail::program_ids,
                                           Contains(kExpectedProgramId))))))));
}

TEST_F(ConvertMultiXSpaceToInferenceStatsTest,
       AppendsProgramIdOnBatchCollision) {
  XSpace xspace;

  // 1. Set up TPU device plane with two different program_ids for the same
  // group_id
  XPlane* device_plane = xspace.add_planes();
  device_plane->set_name(absl::StrCat(kTpuPlanePrefix, "0"));
  XPlaneBuilder device_builder(device_plane);
  XLineBuilder xla_line = device_builder.GetOrCreateLine(0);
  xla_line.SetName(kXlaModuleLineName);

  constexpr uint64_t kProgramId1 = 11111ULL;
  constexpr uint64_t kProgramId2 = 22222ULL;
  constexpr int64_t kGroupId = 42;

  // Event 1 with kProgramId1
  XEventMetadata* meta1 =
      device_builder.GetOrCreateEventMetadata("hlo_module_1");
  XStatsBuilder<XEventMetadata>(meta1, &device_builder)
      .AddStatValue(*device_builder.GetOrCreateStatMetadata(
                        GetStatTypeStr(StatType::kProgramId)),
                    kProgramId1);
  XEventBuilder event1 = xla_line.AddEvent(*meta1);
  event1.SetTimestampNs(1000);
  event1.SetDurationNs(1000);
  event1.AddStatValue(*device_builder.GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kGroupId)),
                      kGroupId);

  // Event 2 with kProgramId2 on the same group_id (collision)
  XEventMetadata* meta2 =
      device_builder.GetOrCreateEventMetadata("hlo_module_2");
  XStatsBuilder<XEventMetadata>(meta2, &device_builder)
      .AddStatValue(*device_builder.GetOrCreateStatMetadata(
                        GetStatTypeStr(StatType::kProgramId)),
                    kProgramId2);
  XEventBuilder event2 = xla_line.AddEvent(*meta2);
  event2.SetTimestampNs(2000);
  event2.SetDurationNs(1000);
  event2.AddStatValue(*device_builder.GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kGroupId)),
                      kGroupId);

  // 2. Set up Host CPU plane with ProcessBatch event
  XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(kHostThreadsPlaneName);
  XPlaneBuilder host_builder(host_plane);
  XLineBuilder host_line = host_builder.GetOrCreateLine(0);
  host_line.SetName("BatchThread");
  XEventMetadata* batch_metadata = host_builder.GetOrCreateEventMetadata(
      GetHostEventTypeStr(HostEventType::kProcessBatch));
  XEventBuilder batch_event = host_line.AddEvent(*batch_metadata);
  batch_event.SetTimestampNs(500);
  batch_event.SetDurationNs(3000);
  batch_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGroupId)),
      kGroupId);

  // 3. Populate group metadata
  GroupMetadataMap group_metadata_map;
  group_metadata_map[kGroupId] = GroupMetadata();

  // 4. Run GenerateInferenceStats
  std::vector<XPlane*> device_traces = {device_plane};
  StepEvents nonoverlapped_step_events;
  InferenceStats inference_stats;
  GenerateInferenceStats(device_traces, nonoverlapped_step_events,
                         group_metadata_map, xspace, DeviceType::kTpu,
                         /*host_id=*/0, &inference_stats);

  // 5. Verify both program IDs are present due to collision
  EXPECT_THAT(
      inference_stats.inference_stats_per_host(),
      Contains(Pair(0, Property(&PerHostInferenceStats::batch_details,
                                Contains(Property(
                                    &BatchDetail::program_ids,
                                    ElementsAre(kProgramId1, kProgramId2)))))));
}

TEST_F(ConvertMultiXSpaceToInferenceStatsTest,
       InferenceStatsToDataTableJsonSetsHasTensorPatternAndSessionLinks) {
  InferenceStats inference_stats;
  inference_stats.mutable_model_id_db()->add_ids("model_a");
  (*inference_stats.mutable_model_id_db()->mutable_id_to_index())["model_a"] =
      0;
  inference_stats.mutable_tensor_pattern_db()->add_tensor_pattern(
      "Linearize f32[1,2] {0,1}");

  PerModelInferenceStats& per_model =
      (*inference_stats.mutable_inference_stats_per_model())[0];
  per_model.set_request_throughput(10.0);
  per_model.set_request_average_latency_us(1500.0);

  // Batch size aggregated request row (request_id defaults to -1).
  auto* per_batch_agg = per_model.add_per_batch_size_aggregated_result();
  per_batch_agg->set_batch_size(4);
  per_batch_agg->set_request_throughput(8.0);
  per_batch_agg->mutable_aggregated_request_result()->set_start_time_ps(0);
  per_batch_agg->mutable_aggregated_request_result()->set_end_time_ps(1000000);

  // Overall Average request row (request_id defaults to -1).
  per_model.mutable_aggregated_request_detail()->set_start_time_ps(0);
  per_model.mutable_aggregated_request_detail()->set_end_time_ps(1500000);

  // Tensor pattern result for model_a.
  auto* tp_result = per_model.mutable_tensor_transfer_aggregated_result()
                        ->add_tensor_pattern_results();
  tp_result->set_tensor_pattern_index(0);
  tp_result->set_count(3);

  // Sampled requests: one without related batches, one with related batches.
  auto& sampled_per_model =
      (*inference_stats.mutable_sampled_inference_stats()
            ->mutable_sampled_inference_stats_per_model())[0];
  RequestDetail* req1 = sampled_per_model.add_sampled_requests();
  req1->set_request_id(42);
  req1->set_host_id(0);
  req1->set_percentile(50.0);
  req1->set_start_time_ps(0);
  req1->set_end_time_ps(1000000);

  RequestDetail* req2 = sampled_per_model.add_sampled_requests();
  req2->set_request_id(99);
  req2->set_host_id(1);
  req2->set_percentile(99.0);
  req2->set_start_time_ps(0);
  req2->set_end_time_ps(2000000);
  req2->add_related_batch_ids(101);
  req2->add_related_batch_ids(102);

  std::string json_str =
      InferenceStatsToDataTableJson(inference_stats, "my_session/run 1");
  nlohmann::json tables = nlohmann::json::parse(json_str);

  // 1 metadata + 1 request + 1 tensor pattern = 3 tables (no batching).
  ASSERT_EQ(tables.size(), 3);
  EXPECT_EQ(tables[0]["p"]["hasBatching"], "false");
  EXPECT_EQ(tables[0]["p"]["hasTensorPattern"], "true");

  const nlohmann::json& request_rows = tables[1]["rows"];
  ASSERT_EQ(request_rows.size(), 4);
  const int url_col = static_cast<int>(tables[1]["cols"].size()) - 1;

#if defined(PLATFORM_GOOGLE)
  // Row 0: request_id=42, no related batches -> encoded session_id, no trailing
  // comma.
  std::string req1_link = request_rows[0]["c"][url_col]["v"];
  EXPECT_THAT(req1_link, HasSubstr("my_session%2Frun%201"));
  EXPECT_THAT(req1_link, HasSubstr("selected_group_ids=42"));
  EXPECT_THAT(req1_link, Not(HasSubstr("selected_group_ids=42,")));
  EXPECT_THAT(req1_link, HasSubstr("rel=\"noopener noreferrer\""));

  // Row 1: request_id=99, related_batch_ids={101, 102}.
  std::string req2_link = request_rows[1]["c"][url_col]["v"];
  EXPECT_THAT(req2_link, HasSubstr("selected_group_ids=99,101,102"));
#else
  // OSS GenerateTraceViewerUrl returns "" until origin/path/host context is
  // available, so sampled rows emit "N/A".
  EXPECT_EQ(request_rows[0]["c"][url_col]["v"], "N/A");
  EXPECT_EQ(request_rows[1]["c"][url_col]["v"], "N/A");
#endif

  // Row 2 ("Batch size 4") and Row 3 ("Average") have request_id == -1 -> N/A.
  EXPECT_EQ(request_rows[2]["c"][0]["v"], "Batch size 4");
  EXPECT_EQ(request_rows[2]["c"][url_col]["v"], "N/A");
  EXPECT_EQ(request_rows[3]["c"][0]["v"], "Average");
  EXPECT_EQ(request_rows[3]["c"][url_col]["v"], "N/A");
}

TEST_F(ConvertMultiXSpaceToInferenceStatsTest,
       InferenceStatsToDataTableJsonShowsNaWhenSessionIdIsEmpty) {
  InferenceStats inference_stats;
  inference_stats.mutable_model_id_db()->add_ids("model_a");
  (*inference_stats.mutable_model_id_db()->mutable_id_to_index())["model_a"] =
      0;
  PerModelInferenceStats& per_model =
      (*inference_stats.mutable_inference_stats_per_model())[0];
  per_model.set_request_throughput(10.0);
  per_model.set_batch_throughput(5.0);
  per_model.add_batch_details()->set_batch_id(77);

  auto& sampled_per_model =
      (*inference_stats.mutable_sampled_inference_stats()
            ->mutable_sampled_inference_stats_per_model())[0];
  RequestDetail* req = sampled_per_model.add_sampled_requests();
  req->set_request_id(42);
  req->set_host_id(0);
  req->set_percentile(50.0);
  req->set_start_time_ps(0);
  req->set_end_time_ps(1000000);

  BatchDetail* batch = sampled_per_model.add_sampled_batches();
  batch->set_batch_id(77);
  batch->set_host_id(0);
  batch->set_percentile(50.0);
  batch->set_start_time_ps(0);
  batch->set_end_time_ps(1000000);

  std::string json_str = InferenceStatsToDataTableJson(inference_stats, "");
  nlohmann::json tables = nlohmann::json::parse(json_str);

  // 1 metadata + 1 request + 1 batch = 3 tables.
  ASSERT_EQ(tables.size(), 3);
  const int req_url_col = static_cast<int>(tables[1]["cols"].size()) - 1;
  EXPECT_EQ(tables[1]["rows"][0]["c"][req_url_col]["v"], "N/A");
  const int batch_url_col = static_cast<int>(tables[2]["cols"].size()) - 1;
  EXPECT_EQ(tables[2]["rows"][0]["c"][batch_url_col]["v"], "N/A");
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
