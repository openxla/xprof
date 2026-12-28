/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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

#include "xprof/convert/events_db/xspace_parser.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/event_utils.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/events_db/tpu_component.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"
#include "xprof/utils/hlo_module_map.h"

namespace xprof::events_db {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::FieldsAre;
using ::testing::IsEmpty;
using ::testing::Ne;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;

constexpr absl::string_view kHloText = R"(
  HloModule test_module
  ENTRY main {
    arg0 = f32[2,2] parameter(0)
    ROOT negate = f32[2,2] negate(arg0)
  })";

TEST(XSpaceParserTest, ParsesMultiPlaneXSpaceWithTpuAndHloProtos) {
  tensorflow::profiler::XSpace xspace;

  // 1. Host Plane
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event = host_line.AddEvent(
      *host_builder.GetOrCreateEventMetadata("model/train_step"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(900);

  // 2. TPU Plane
  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line =
      tpu_builder.GetOrCreateLine(internal::TpuComponent::kTensorCore);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder tpu_event =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("fused_mha"));
  tpu_event.SetTimestampNs(200);
  tpu_event.SetDurationNs(500);

  // 3. Custom Plane
  tensorflow::profiler::XPlane* custom_plane = xspace.add_planes();
  custom_plane->set_name("/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder custom_builder(custom_plane);
  tsl::profiler::XLineBuilder custom_line = custom_builder.GetOrCreateLine(1);
  custom_line.SetName("DCN Ring");
  tsl::profiler::XEventBuilder custom_event = custom_line.AddEvent(
      *custom_builder.GetOrCreateEventMetadata("SendRecv"));
  custom_event.SetTimestampNs(300);
  custom_event.SetDurationNs(200);

  // 4. Metadata Plane containing HLO Proto
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       xla::ParseAndReturnUnverifiedModule(kHloText));
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = hlo_module->ToProto();

  tensorflow::profiler::XPlane* metadata_plane = xspace.add_planes();
  metadata_plane->set_name(tsl::profiler::kMetadataPlaneName);
  tsl::profiler::XPlaneBuilder metadata_builder(metadata_plane);
  metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  metadata_builder.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kProgramId));
  tensorflow::profiler::XEventMetadata* hlo_event_meta =
      metadata_builder.GetOrCreateEventMetadata("test_module");
  hlo_event_meta->set_id(12345);
  tensorflow::profiler::XStat* stat = hlo_event_meta->add_stats();
  stat->set_metadata_id(
      metadata_builder
          .GetOrCreateStatMetadata(
              tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto))
          ->id());
  stat->set_bytes_value(hlo_proto.SerializeAsString());

  // 5. Unclassified plane to exercise classification fallthrough
  tensorflow::profiler::XPlane* unclassified_plane = xspace.add_planes();
  unclassified_plane->set_name("/other:metadata");

  Schema schema;
  internal::FieldIndices indices(schema);

  std::vector<Record> parsed_records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        parsed_records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(parsed_records.size(), 3);

  EXPECT_EQ(parsed_records[0][indices.device], "cpu:0");
  EXPECT_EQ(parsed_records[0][indices.kernel_name], "model/train_step");

  EXPECT_EQ(parsed_records[1][indices.device],
            "/device:CUSTOM:Megascale Trace");
  EXPECT_EQ(parsed_records[1][indices.kernel_name], "SendRecv");

  EXPECT_EQ(parsed_records[2][indices.device], "TPU:0");
  EXPECT_EQ(parsed_records[2][indices.kernel_name], "fused_mha");
}

TEST(XSpaceParserTest, ParsesGpuXSpace) {
  tensorflow::profiler::XSpace xspace;

  // 1. Host Plane
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("host_op"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(900);

  // 2. GPU Plane
  tensorflow::profiler::XPlane* gpu_plane = xspace.add_planes();
  gpu_plane->set_name("/device:GPU:0");
  tsl::profiler::XPlaneBuilder gpu_builder(gpu_plane);
  tsl::profiler::XLineBuilder gpu_line = gpu_builder.GetOrCreateLine(1);
  gpu_line.SetName("Stream: 7");
  tsl::profiler::XEventBuilder gpu_event =
      gpu_line.AddEvent(*gpu_builder.GetOrCreateEventMetadata("matmul_kernel"));
  gpu_event.SetTimestampNs(200);
  gpu_event.SetDurationNs(500);

  Schema schema;
  internal::FieldIndices indices(schema);

  std::vector<Record> parsed_records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        parsed_records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(parsed_records.size(), 2);

  EXPECT_EQ(parsed_records[0][indices.device], "cpu:0");
  EXPECT_EQ(parsed_records[0][indices.kernel_name], "host_op");

  EXPECT_EQ(parsed_records[1][indices.device], "gpu:0");
  EXPECT_EQ(parsed_records[1][indices.kernel_name], "matmul_kernel");
}

TEST(XSpaceParserTest, HandlesCpuOnlyXSpace) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("cpu_event"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(500);

  Schema schema;
  internal::FieldIndices indices(schema);

  std::vector<Record> parsed_records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        parsed_records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(parsed_records.size(), 1);
  EXPECT_EQ(parsed_records[0][indices.kernel_name], "cpu_event");
}

TEST(XSpaceParserTest, SupportsEarlyStoppingOnHostPlane) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");

  for (int64_t i = 0; i < 10; ++i) {
    tsl::profiler::XEventBuilder ev =
        host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("event"));
    ev.SetTimestampNs(i * 100);
    ev.SetDurationNs(50);
  }

  Schema schema;

  int64_t received_count = 0;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        ++received_count;
        return received_count < 3 ? StepControl::kContinue : StepControl::kStop;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_EQ(received_count, 3);
}

TEST(XSpaceParserTest, SupportsEarlyStoppingOnCustomPlane) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* custom_plane = xspace.add_planes();
  custom_plane->set_name("/device:CUSTOM:Test");
  tsl::profiler::XPlaneBuilder custom_builder(custom_plane);
  tsl::profiler::XLineBuilder custom_line = custom_builder.GetOrCreateLine(1);
  custom_line.SetName("Stream");

  for (int64_t i = 0; i < 5; ++i) {
    tsl::profiler::XEventBuilder ev =
        custom_line.AddEvent(*custom_builder.GetOrCreateEventMetadata("event"));
    ev.SetTimestampNs(i * 100);
    ev.SetDurationNs(50);
  }

  Schema schema;

  int64_t received_count = 0;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        ++received_count;
        return received_count < 2 ? StepControl::kContinue : StepControl::kStop;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_EQ(received_count, 2);
}

TEST(XSpaceParserTest, SupportsEarlyStoppingOnDevicePlane) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
  tpu_line.SetName("Tensor Core");

  for (int64_t i = 0; i < 5; ++i) {
    tsl::profiler::XEventBuilder ev =
        tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tpu_event"));
    ev.SetTimestampNs(i * 100);
    ev.SetDurationNs(50);
  }

  Schema schema;

  int64_t received_count = 0;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        ++received_count;
        return received_count < 2 ? StepControl::kContinue : StepControl::kStop;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_EQ(received_count, 2);
}

TEST(XSpaceParserTest, PropagatesHostError) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder ev =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("event"));
  ev.SetTimestampNs(100);
  ev.SetDurationNs(50);

  Schema schema;

  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        return absl::InternalError("host disk write failure");
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or,
              StatusIs(absl::StatusCode::kInternal, "host disk write failure"));
}

TEST(XSpaceParserTest, PropagatesCustomError) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* custom_plane = xspace.add_planes();
  custom_plane->set_name("/device:CUSTOM:Test");
  tsl::profiler::XPlaneBuilder custom_builder(custom_plane);
  tsl::profiler::XLineBuilder custom_line = custom_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder ev =
      custom_line.AddEvent(*custom_builder.GetOrCreateEventMetadata("event"));
  ev.SetTimestampNs(100);
  ev.SetDurationNs(50);

  Schema schema;

  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        return absl::InternalError("custom disk write failure");
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, StatusIs(absl::StatusCode::kInternal,
                                  "custom disk write failure"));
}

TEST(XSpaceParserTest, PropagatesDeviceError) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder ev =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tpu_event"));
  ev.SetTimestampNs(100);
  ev.SetDurationNs(50);

  Schema schema;

  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        return absl::InternalError("device disk write failure");
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, StatusIs(absl::StatusCode::kInternal,
                                  "device disk write failure"));
}

TEST(XSpaceParserTest, ParsesMultiPlaneXSpaceWithParallelExecutor) {
  tensorflow::profiler::XSpace xspace;

  // 1. Host Plane
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event = host_line.AddEvent(
      *host_builder.GetOrCreateEventMetadata("model/train_step"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(900);

  // 2. Multiple TPU Planes
  for (int i = 0; i < 4; ++i) {
    tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
    tpu_plane->set_name(absl::StrCat("/device:TPU:", i));
    tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
    tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
    tpu_line.SetName("Tensor Core");
    tsl::profiler::XEventBuilder tpu_event = tpu_line.AddEvent(
        *tpu_builder.GetOrCreateEventMetadata(absl::StrCat("op_", i)));
    tpu_event.SetTimestampNs(200 + i * 10);
    tpu_event.SetDurationNs(500);
  }

  // 3. Custom Plane
  tensorflow::profiler::XPlane* custom_plane = xspace.add_planes();
  custom_plane->set_name("/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder custom_builder(custom_plane);
  tsl::profiler::XLineBuilder custom_line = custom_builder.GetOrCreateLine(1);
  custom_line.SetName("DCN Ring");
  tsl::profiler::XEventBuilder custom_event = custom_line.AddEvent(
      *custom_builder.GetOrCreateEventMetadata("SendRecv"));
  custom_event.SetTimestampNs(300);
  custom_event.SetDurationNs(200);

  Schema schema;

  absl::Mutex mu;
  std::vector<Record> received_records;

  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        absl::MutexLock lock(mu);
        received_records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      [] {
        return tensorflow::profiler::CreateXprofThreadPoolExecutor(
            "test_executor", 4);
      });

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  // 1 host + 4 TPU + 1 custom = 6 records total
  EXPECT_EQ(received_records.size(), 6);
}

TEST(XSpaceParserTest,
     ParsesMultiPlaneXSpaceWithInlineExecutorFactorySingleThreaded) {
  tensorflow::profiler::XSpace xspace;

  // 1. Host Plane
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event = host_line.AddEvent(
      *host_builder.GetOrCreateEventMetadata("model/train_step"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(900);

  // 2. Multiple TPU Planes
  for (int i = 0; i < 4; ++i) {
    tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
    tpu_plane->set_name(absl::StrCat("/device:TPU:", i));
    tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
    tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
    tpu_line.SetName("Tensor Core");
    tsl::profiler::XEventBuilder tpu_event = tpu_line.AddEvent(
        *tpu_builder.GetOrCreateEventMetadata(absl::StrCat("op_", i)));
    tpu_event.SetTimestampNs(200 + i * 10);
    tpu_event.SetDurationNs(500);
  }

  // 3. Custom Plane
  tensorflow::profiler::XPlane* custom_plane = xspace.add_planes();
  custom_plane->set_name("/device:CUSTOM:Megascale Trace");
  tsl::profiler::XPlaneBuilder custom_builder(custom_plane);
  tsl::profiler::XLineBuilder custom_line = custom_builder.GetOrCreateLine(1);
  custom_line.SetName("DCN Ring");
  tsl::profiler::XEventBuilder custom_event = custom_line.AddEvent(
      *custom_builder.GetOrCreateEventMetadata("SendRecv"));
  custom_event.SetTimestampNs(300);
  custom_event.SetDurationNs(200);

  Schema schema;
  std::vector<Record> received_records;

  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        received_records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(received_records.size(), 6);
}

TEST(XSpaceParserTest, ParallelExecutorHandlesEarlyStopping) {
  tensorflow::profiler::XSpace xspace;

  for (int i = 0; i < 8; ++i) {
    tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
    tpu_plane->set_name(absl::StrCat("/device:TPU:", i));
    tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
    tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
    tpu_line.SetName("Tensor Core");
    tsl::profiler::XEventBuilder tpu_event = tpu_line.AddEvent(
        *tpu_builder.GetOrCreateEventMetadata(absl::StrCat("op_", i)));
    tpu_event.SetTimestampNs(200 + i * 10);
    tpu_event.SetDurationNs(500);
  }

  Schema schema;

  std::atomic<int> received_count = 0;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        int prev = received_count.fetch_add(1);
        return prev < 2 ? StepControl::kContinue : StepControl::kStop;
      },
      /*hlo_module_map=*/std::nullopt,
      [] {
        return tensorflow::profiler::CreateXprofThreadPoolExecutor(
            "test_stop_executor", 4);
      });

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
}

TEST(XSpaceParserTest, InlineExecutorFactoryHandlesEarlyStopping) {
  tensorflow::profiler::XSpace xspace;

  for (int i = 0; i < 8; ++i) {
    tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
    tpu_plane->set_name(absl::StrCat("/device:TPU:", i));
    tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
    tsl::profiler::XLineBuilder tpu_line = tpu_builder.GetOrCreateLine(1);
    tpu_line.SetName("Tensor Core");
    tsl::profiler::XEventBuilder tpu_event = tpu_line.AddEvent(
        *tpu_builder.GetOrCreateEventMetadata(absl::StrCat("op_", i)));
    tpu_event.SetTimestampNs(200 + i * 10);
    tpu_event.SetDurationNs(500);
  }

  Schema schema;

  int received_count = 0;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record&) -> absl::StatusOr<StepControl> {
        return ++received_count < 2 ? StepControl::kContinue
                                    : StepControl::kStop;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
}

TEST(XSpaceParserTest, DefaultExecutorFactoryCreatesValidExecutor) {
  std::unique_ptr<tensorflow::profiler::Executor> executor =
      tensorflow::profiler::DefaultExecutorFactory();
  ASSERT_NE(executor, nullptr);
  bool executed = false;
  executor->Execute([&] { executed = true; });
  executor->JoinAll();
  EXPECT_TRUE(executed);
}

TEST(XSpaceParserTest, ParsesMixedTpuAndGpuPlanesInSameXSpace) {
  tensorflow::profiler::XSpace xspace;

  // 1. TPU Plane
  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line =
      tpu_builder.GetOrCreateLine(internal::TpuComponent::kTensorCore);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder tpu_event =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tpu_kernel"));
  tpu_event.SetTimestampNs(100);
  tpu_event.SetDurationNs(200);

  // 2. GPU Plane
  tensorflow::profiler::XPlane* gpu_plane = xspace.add_planes();
  gpu_plane->set_name("/device:GPU:0");
  tsl::profiler::XPlaneBuilder gpu_builder(gpu_plane);
  tsl::profiler::XLineBuilder gpu_line = gpu_builder.GetOrCreateLine(1);
  gpu_line.SetName("Stream:7");
  tsl::profiler::XEventBuilder gpu_event =
      gpu_line.AddEvent(*gpu_builder.GetOrCreateEventMetadata("gpu_kernel"));
  gpu_event.SetTimestampNs(300);
  gpu_event.SetDurationNs(400);

  Schema schema;
  const internal::FieldIndices indices(schema);

  std::vector<Record> records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 2);
  EXPECT_EQ(records[0][indices.kernel_name], "tpu_kernel");
  EXPECT_EQ(records[1][indices.kernel_name], "gpu_kernel");
}

TEST(XSpaceParserTest, ResolvesStepFromGroupMetadataMap) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("step_op"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(200);
  host_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kGroupId)),
      42);

  tsl::profiler::GroupMetadataMap group_metadata_map{
      {42, tsl::profiler::GroupMetadata{.name = "train_step 42"}}};

  Schema schema;
  const internal::FieldIndices indices(schema);

  std::vector<Record> records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, group_metadata_map, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 1);
  EXPECT_EQ(records[0][indices.step], "train_step 42");
}

TEST(XSpaceParserTest, UsesPrecomputedHloModuleMap) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* gpu_plane = xspace.add_planes();
  gpu_plane->set_name("/device:GPU:0");
  tsl::profiler::XPlaneBuilder gpu_builder(gpu_plane);
  tsl::profiler::XLineBuilder gpu_line = gpu_builder.GetOrCreateLine(1);
  gpu_line.SetName("Stream:7");
  tsl::profiler::XEventBuilder gpu_event =
      gpu_line.AddEvent(*gpu_builder.GetOrCreateEventMetadata("custom_kernel"));
  gpu_event.SetTimestampNs(100);
  gpu_event.SetDurationNs(200);
  gpu_event.AddStatValue(
      *gpu_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloOp)),
      "fusion_1");
  gpu_event.AddStatValue(
      *gpu_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloModule)),
      "test_module");
  gpu_event.AddStatValue(
      *gpu_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kProgramId)),
      static_cast<uint64_t>(12345));

  absl::string_view kModuleText = R"(
    HloModule test_module

    fused_comp {
      p0 = f32[64,64]{1,0} parameter(0)
      ROOT res = f32[64,128]{1,0} custom-call(p0), custom_call_target="dense"
    }

    ENTRY main {
      param0 = f32[64,64]{1,0} parameter(0)
      ROOT fusion_1 = f32[64,128]{1,0} fusion(param0), kind=kCustom, calls=fused_comp, metadata={op_name="model/layer/Dense" op_type="Dense"}
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       xla::ParseAndReturnUnverifiedModule(kModuleText));
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = hlo_module->ToProto();

  tensorflow::profiler::HloModuleMap hlo_module_map;
  tensorflow::profiler::AddHloProto(hlo_module_map, 12345, hlo_proto,
                                    /*cost_analysis=*/nullptr);

  Schema schema;
  const internal::FieldIndices indices(schema);

  std::vector<Record> records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        records.push_back(record);
        return StepControl::kContinue;
      },
      hlo_module_map, tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 1);
  EXPECT_EQ(records[0][indices.kernel_name], "custom_kernel");
  EXPECT_EQ(records[0][indices.hlo_module], "test_module");
  EXPECT_EQ(records[0][indices.hlo_op], "fusion_1");
  EXPECT_EQ(records[0][indices.tf_op_name], "model/layer/Dense");
}

TEST(XSpaceParserTest, AutoGroupsEventsWhenGroupMetadataMapOmitted) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event = host_line.AddEvent(
      *host_builder.GetOrCreateEventMetadata(tsl::profiler::GetHostEventTypeStr(
          tsl::profiler::HostEventType::kTraceContext)));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(200);
  host_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kGraphType)),
      "train");
  host_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kStepNum)),
      123);

  Schema schema;
  const internal::FieldIndices indices(schema);

  std::vector<Record> records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      /*group_metadata_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 1);
  EXPECT_EQ(records[0][indices.kernel_name],
            tsl::profiler::GetHostEventTypeStr(
                tsl::profiler::HostEventType::kTraceContext));
  EXPECT_EQ(records[0][indices.step], "train 123");
}

TEST(XSpaceParserTest, HandlesEmptyXSpaceGracefully) {
  tensorflow::profiler::XSpace xspace;
  Schema schema;

  std::vector<Record> records;
  const absl::StatusOr<ParseStatus> status_or = ParseXSpace(
      xspace, {}, schema,
      [&](Record& record) -> absl::StatusOr<StepControl> {
        records.push_back(record);
        return StepControl::kContinue;
      },
      /*hlo_module_map=*/std::nullopt,
      tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(records, IsEmpty());
}

TEST(XSpaceParserTest, ReturnsErrorWhenExecutorFactoryReturnsNull) {
  struct TrackingConsumer {
    bool finalized = false;

    absl::StatusOr<StepControl> Consume(Record&) {
      return StepControl::kContinue;
    }

    absl::Status Finalize(const absl::StatusOr<ParseStatus>&) {
      finalized = true;
      return absl::OkStatus();
    }
  };
  auto null_factory = []() -> std::unique_ptr<tensorflow::profiler::Executor> {
    return nullptr;
  };

  tensorflow::profiler::XSpace empty_xspace;
  Schema empty_schema;
  TrackingConsumer empty_consumer;
  EXPECT_THAT(ParseXSpace(empty_xspace, {}, empty_schema, empty_consumer,
                          /*hlo_module_map=*/std::nullopt, null_factory),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(empty_consumer.finalized);

  tensorflow::profiler::XSpace single_plane_xspace;
  tensorflow::profiler::XPlane* host_plane = single_plane_xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("host_op"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(50);

  Schema single_schema;
  TrackingConsumer single_consumer;
  EXPECT_THAT(
      ParseXSpace(single_plane_xspace, {}, single_schema, single_consumer,
                  /*hlo_module_map=*/std::nullopt, null_factory),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(single_consumer.finalized);
}

TEST(XSpaceParserTest, CallsFinalizeOnStatefulConsumer) {
  tensorflow::profiler::XSpace xspace;
  Schema schema;

  struct StatefulConsumer {
    int records_seen = 0;
    bool finalized = false;
    std::optional<ParseStatus> parse_outcome;

    absl::StatusOr<StepControl> Consume(Record&) {
      records_seen++;
      return StepControl::kContinue;
    }

    absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
      finalized = true;
      if (result.ok()) {
        parse_outcome = *result;
      }
      return absl::OkStatus();
    }
  };

  StatefulConsumer consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_TRUE(consumer.finalized);
  EXPECT_THAT(consumer.parse_outcome, Optional(Eq(ParseStatus::kComplete)));
}

TEST(XSpaceParserTest, FinalizeReceivesStoppedEarlyResult) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  for (int i = 0; i < 3; ++i) {
    tsl::profiler::XEventBuilder ev =
        host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("event"));
    ev.SetTimestampNs(100 * (i + 1));
    ev.SetDurationNs(50);
  }

  Schema schema;

  struct EarlyStoppingConsumer {
    int records_seen = 0;
    bool finalized = false;
    std::optional<ParseStatus> parse_outcome;

    absl::StatusOr<StepControl> Consume(Record&) {
      records_seen++;
      return StepControl::kStop;
    }

    absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
      finalized = true;
      if (result.ok()) {
        parse_outcome = *result;
      }
      return absl::OkStatus();
    }
  };

  EarlyStoppingConsumer consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_TRUE(consumer.finalized);
  EXPECT_THAT(consumer.parse_outcome, Optional(Eq(ParseStatus::kStoppedEarly)));
}

TEST(XSpaceParserTest, FinalizeReceivesErrorResultOnFailure) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  tsl::profiler::XEventBuilder ev =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("event"));
  ev.SetTimestampNs(100);
  ev.SetDurationNs(50);

  Schema schema;

  struct FailingConsumerWithFinalize {
    bool finalized = false;
    absl::Status received_error;

    absl::StatusOr<StepControl> Consume(Record&) {
      return absl::InternalError("worker failed");
    }

    absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
      finalized = true;
      if (!result.ok()) {
        received_error = result.status();
      }
      return absl::OkStatus();
    }
  };

  FailingConsumerWithFinalize consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or,
              StatusIs(absl::StatusCode::kInternal, "worker failed"));
  EXPECT_TRUE(consumer.finalized);
  EXPECT_THAT(consumer.received_error,
              StatusIs(absl::StatusCode::kInternal, "worker failed"));
}

TEST(XSpaceParserTest, PropagatesFinalizeError) {
  tensorflow::profiler::XSpace xspace;
  Schema schema;

  struct FailingFinalizeConsumer {
    absl::StatusOr<StepControl> Consume(Record&) {
      return StepControl::kContinue;
    }

    absl::Status Finalize() {
      return absl::InternalError("flush failed during finalize");
    }
  };

  FailingFinalizeConsumer consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or.status(), StatusIs(absl::StatusCode::kInternal,
                                           "flush failed during finalize"));
}

TEST(XSpaceParserTest, WorksWithStatefulConsumerWithoutFinalize) {
  tensorflow::profiler::XSpace xspace;
  Schema schema;

  struct ConsumerWithoutFinalize {
    int count = 0;
    absl::StatusOr<StepControl> Consume(Record&) {
      count++;
      return StepControl::kContinue;
    }
  };

  ConsumerWithoutFinalize consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
}

TEST(XSpaceParserTest, WorksWithVoidFinalizeConsumer) {
  tensorflow::profiler::XSpace xspace;
  Schema schema;

  struct VoidFinalizeConsumer {
    int count = 0;
    bool finalized = false;
    absl::StatusOr<StepControl> Consume(Record&) {
      count++;
      return StepControl::kContinue;
    }
    void Finalize() { finalized = true; }
  };

  VoidFinalizeConsumer consumer;
  const absl::StatusOr<ParseStatus> status_or =
      ParseXSpace(xspace, {}, schema, consumer,
                  /*hlo_module_map=*/std::nullopt,
                  tensorflow::profiler::InlineExecutorFactory);

  EXPECT_THAT(status_or, IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_TRUE(consumer.finalized);
}

TEST(XSpaceParserTest, ParsesXSpaceFromFilePath) {
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event =
      host_line.AddEvent(*host_builder.GetOrCreateEventMetadata("step"));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(200);

  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/test_file.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(file_path, xspace));

  Schema schema;
  int record_count = 0;
  auto consumer = [&](Record&) -> absl::StatusOr<StepControl> {
    record_count++;
    return StepControl::kContinue;
  };

  EXPECT_THAT(ParseXSpace(file_path, schema, consumer,
                          /*hlo_module_map=*/std::nullopt,
                          /*group_metadata_map=*/std::nullopt,
                          tensorflow::profiler::InlineExecutorFactory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(record_count, 1);
}

TEST(XSpaceParserTest, ParseXSpaceFileReturnsErrorOnNonExistentPath) {
  Schema schema;
  auto consumer = [](Record&) { return StepControl::kContinue; };
  EXPECT_THAT(ParseXSpace("/non_existent/path/trace.pb", schema, consumer),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(XSpaceParserTest, ParsesTpuNonCoreChipPlanes) {
  tensorflow::profiler::XSpace xspace;

  // TensorCore plane.
  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line =
      tpu_builder.GetOrCreateLine(internal::TpuComponent::kTensorCore);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder tpu_event =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tc_op"));
  tpu_event.SetTimestampNs(100);
  tpu_event.SetDurationNs(200);

  // Host Interface non-core plane.
  tensorflow::profiler::XPlane* host_interface_plane = xspace.add_planes();
  host_interface_plane->set_name("#Chip0 Host Interface");
  tsl::profiler::XPlaneBuilder host_interface_builder(host_interface_plane);
  tsl::profiler::XLineBuilder host_interface_line =
      host_interface_builder.GetOrCreateLine(10);
  host_interface_line.SetName("Host Interface");
  tsl::profiler::XEventBuilder host_interface_event =
      host_interface_line.AddEvent(
          *host_interface_builder.GetOrCreateEventMetadata("dma_transfer"));
  host_interface_event.SetTimestampNs(200);
  host_interface_event.SetDurationNs(250);
  host_interface_event.AddStatValue(
      *host_interface_builder.GetOrCreateStatMetadata("bytes"), int64_t{1024});

  // HBM non-core plane with both regular and counter lines.
  tensorflow::profiler::XPlane* hbm_plane = xspace.add_planes();
  hbm_plane->set_name("#Chip0 HBM 0");
  tsl::profiler::XPlaneBuilder hbm_builder(hbm_plane);
  tsl::profiler::XLineBuilder hbm_line = hbm_builder.GetOrCreateLine(20);
  hbm_line.SetName("HBM");
  tsl::profiler::XEventBuilder hbm_event =
      hbm_line.AddEvent(*hbm_builder.GetOrCreateEventMetadata("hbm_op"));
  hbm_event.SetTimestampNs(300);
  hbm_event.SetDurationNs(200);

  tsl::profiler::XLineBuilder counter_line = hbm_builder.GetOrCreateLine(21);
  counter_line.SetName(tsl::profiler::kCounterEventsLineName);
  tsl::profiler::XEventBuilder counter_event = counter_line.AddEvent(
      *hbm_builder.GetOrCreateEventMetadata("HBM Counter"));
  counter_event.SetTimestampNs(350);
  counter_event.SetDurationNs(0);
  counter_event.AddStatValue(*hbm_builder.GetOrCreateStatMetadata("bw"),
                             int64_t{800});

  // ICI Router non-core plane.
  tensorflow::profiler::XPlane* ici_plane = xspace.add_planes();
  ici_plane->set_name("#Chip0 ICI Router");
  tsl::profiler::XPlaneBuilder ici_builder(ici_plane);
  tsl::profiler::XLineBuilder ici_line = ici_builder.GetOrCreateLine(30);
  ici_line.SetName("ICI Router");
  tsl::profiler::XEventBuilder ici_event =
      ici_line.AddEvent(*ici_builder.GetOrCreateEventMetadata("ici_packet"));
  ici_event.SetTimestampNs(400);
  ici_event.SetDurationNs(150);

  // Empty Misc non-core plane (should emit 0 records).
  tensorflow::profiler::XPlane* misc_plane = xspace.add_planes();
  misc_plane->set_name("#Chip0 Misc");
  tsl::profiler::XPlaneBuilder misc_builder(misc_plane);
  tsl::profiler::XLineBuilder misc_line = misc_builder.GetOrCreateLine(40);
  misc_line.SetName("Misc");

  Schema schema;
  const internal::FieldIndices indices(schema);
  std::vector<Record> records;

  EXPECT_THAT(
      ParseXSpace(
          xspace, {}, schema,
          [&](Record& record) -> absl::StatusOr<StepControl> {
            records.push_back(record);
            return StepControl::kContinue;
          },
          /*hlo_module_map=*/std::nullopt,
          tensorflow::profiler::InlineExecutorFactory),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 5);

  EXPECT_EQ(records[0][indices.device], "TPU:0");
  EXPECT_EQ(records[0][indices.kernel_name], "tc_op");
  EXPECT_EQ(records[0][indices.category], "Tensor Core");
  EXPECT_EQ(records[0][indices.stream_id], internal::TpuComponent::kTensorCore);
  EXPECT_EQ(records[0][indices.start_ns], 100);
  EXPECT_EQ(records[0][indices.end_ns], 300);

  EXPECT_EQ(records[1][indices.device], "#Chip0 Host Interface");
  EXPECT_FALSE(records[1].HasField(indices.kernel_name));
  EXPECT_EQ(records[1][indices.category], "Host Interface");
  EXPECT_EQ(records[1][indices.stream_id], 10);
  EXPECT_EQ(records[1][indices.start_ns], 200);
  EXPECT_EQ(records[1][indices.end_ns], 450);
  EXPECT_EQ(records[1][indices.self_time_ns], 250);
  EXPECT_EQ(records[1][indices.trace_args], "bytes=1024");

  EXPECT_EQ(records[2][indices.device], "#Chip0 HBM 0");
  EXPECT_FALSE(records[2].HasField(indices.kernel_name));
  EXPECT_EQ(records[2][indices.category], "HBM");
  EXPECT_EQ(records[2][indices.stream_id], 20);
  EXPECT_EQ(records[2][indices.start_ns], 300);
  EXPECT_EQ(records[2][indices.end_ns], 500);
  EXPECT_EQ(records[2][indices.self_time_ns], 200);

  EXPECT_EQ(records[3][indices.device], "#Chip0 HBM 0");
  EXPECT_FALSE(records[3].HasField(indices.kernel_name));
  EXPECT_EQ(records[3][indices.category],
            tsl::profiler::kCounterEventsLineName);
  EXPECT_EQ(records[3][indices.stream_id], 21);
  EXPECT_EQ(records[3][indices.start_ns], 350);
  EXPECT_EQ(records[3][indices.end_ns], 350);
  EXPECT_EQ(records[3][indices.self_time_ns], 0);
  EXPECT_EQ(records[3][indices.trace_args], "bw=800");

  EXPECT_EQ(records[4][indices.device], "#Chip0 ICI Router");
  EXPECT_FALSE(records[4].HasField(indices.kernel_name));
  EXPECT_EQ(records[4][indices.category], "ICI Router");
  EXPECT_EQ(records[4][indices.stream_id], 30);
  EXPECT_EQ(records[4][indices.start_ns], 400);
  EXPECT_EQ(records[4][indices.end_ns], 550);
  EXPECT_EQ(records[4][indices.self_time_ns], 150);
}

TEST(XSpaceParserTest, AutoGroupsEventsWithTpuNonCoreChipPlanes) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* host_plane = xspace.add_planes();
  host_plane->set_name(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XPlaneBuilder host_builder(host_plane);
  tsl::profiler::XLineBuilder host_line = host_builder.GetOrCreateLine(1);
  host_line.SetName("MainThread");
  tsl::profiler::XEventBuilder host_event = host_line.AddEvent(
      *host_builder.GetOrCreateEventMetadata(tsl::profiler::GetHostEventTypeStr(
          tsl::profiler::HostEventType::kTraceContext)));
  host_event.SetTimestampNs(100);
  host_event.SetDurationNs(200);
  host_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kGraphType)),
      "train");
  host_event.AddStatValue(
      *host_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kStepNum)),
      123);

  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line =
      tpu_builder.GetOrCreateLine(internal::TpuComponent::kTensorCore);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder tpu_event =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tc_op"));
  tpu_event.SetTimestampNs(150);
  tpu_event.SetDurationNs(100);

  tensorflow::profiler::XPlane* chip_plane = xspace.add_planes();
  chip_plane->set_name("#Chip0 Host Interface");
  tsl::profiler::XPlaneBuilder chip_builder(chip_plane);
  tsl::profiler::XLineBuilder chip_line = chip_builder.GetOrCreateLine(10);
  chip_line.SetName("Host Interface");
  tsl::profiler::XEventBuilder chip_event =
      chip_line.AddEvent(*chip_builder.GetOrCreateEventMetadata("dma_op"));
  chip_event.SetTimestampNs(180);
  chip_event.SetDurationNs(40);

  Schema schema;
  const internal::FieldIndices indices(schema);
  std::vector<Record> records;

  EXPECT_THAT(
      ParseXSpace(
          xspace, schema,
          [&](Record& record) -> absl::StatusOr<StepControl> {
            records.push_back(record);
            return StepControl::kContinue;
          },
          /*hlo_module_map=*/std::nullopt,
          /*group_metadata_map=*/std::nullopt,
          tensorflow::profiler::InlineExecutorFactory),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 3);
  EXPECT_EQ(records[0][indices.device], "cpu:0");
  EXPECT_EQ(records[0][indices.step], "train 123");
  EXPECT_EQ(records[1][indices.device], "TPU:0");
  EXPECT_EQ(records[1][indices.kernel_name], "tc_op");
  EXPECT_EQ(records[2][indices.device], "#Chip0 Host Interface");
  EXPECT_FALSE(records[2].HasField(indices.kernel_name));
  EXPECT_EQ(records[2][indices.category], "Host Interface");
  EXPECT_EQ(records[2][indices.start_ns], 180);
  EXPECT_EQ(records[2][indices.end_ns], 220);
}

TEST(XSpaceParserTest, SupportsEarlyStoppingOnTpuNonCoreChipPlane) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* chip_plane = xspace.add_planes();
  chip_plane->set_name("#Chip0 HBM 0");
  tsl::profiler::XPlaneBuilder chip_builder(chip_plane);
  tsl::profiler::XLineBuilder chip_line = chip_builder.GetOrCreateLine(1);
  chip_line.SetName("HBM");

  for (int64_t i = 0; i < 5; ++i) {
    tsl::profiler::XEventBuilder ev =
        chip_line.AddEvent(*chip_builder.GetOrCreateEventMetadata("hbm_event"));
    ev.SetTimestampNs(i * 100);
    ev.SetDurationNs(50);
  }

  Schema schema;
  int64_t received_count = 0;
  EXPECT_THAT(
      ParseXSpace(
          xspace, {}, schema,
          [&](Record&) -> absl::StatusOr<StepControl> {
            ++received_count;
            return received_count < 2 ? StepControl::kContinue
                                      : StepControl::kStop;
          },
          /*hlo_module_map=*/std::nullopt,
          tensorflow::profiler::InlineExecutorFactory),
      IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  EXPECT_EQ(received_count, 2);
}

TEST(XSpaceParserTest, ParsesTpuNonCoreChipPlanesWithParallelExecutor) {
  tensorflow::profiler::XSpace xspace;

  tensorflow::profiler::XPlane* tpu_plane = xspace.add_planes();
  tpu_plane->set_name("/device:TPU:0");
  tsl::profiler::XPlaneBuilder tpu_builder(tpu_plane);
  tsl::profiler::XLineBuilder tpu_line =
      tpu_builder.GetOrCreateLine(internal::TpuComponent::kTensorCore);
  tpu_line.SetName("Tensor Core");
  tsl::profiler::XEventBuilder tpu_event =
      tpu_line.AddEvent(*tpu_builder.GetOrCreateEventMetadata("tc_op"));
  tpu_event.SetTimestampNs(100);
  tpu_event.SetDurationNs(50);

  for (int i = 0; i < 4; ++i) {
    tensorflow::profiler::XPlane* chip_plane = xspace.add_planes();
    chip_plane->set_name(absl::StrCat("#Chip", i, " HBM 0"));
    tsl::profiler::XPlaneBuilder chip_builder(chip_plane);
    tsl::profiler::XLineBuilder chip_line = chip_builder.GetOrCreateLine(1);
    chip_line.SetName("HBM");
    tsl::profiler::XEventBuilder chip_event = chip_line.AddEvent(
        *chip_builder.GetOrCreateEventMetadata(absl::StrCat("hbm_op_", i)));
    chip_event.SetTimestampNs(200 + i * 10);
    chip_event.SetDurationNs(50);
  }

  Schema schema;
  const internal::FieldIndices indices(schema);
  absl::Mutex mu;
  std::vector<Record> received_records;

  EXPECT_THAT(
      ParseXSpace(
          xspace, {}, schema,
          [&](Record& record) -> absl::StatusOr<StepControl> {
            absl::MutexLock lock(mu);
            received_records.push_back(record);
            return StepControl::kContinue;
          },
          /*hlo_module_map=*/std::nullopt,
          [] {
            return tensorflow::profiler::CreateXprofThreadPoolExecutor(
                "test_chip_executor", 4);
          }),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  std::vector<std::string> devices;
  devices.reserve(received_records.size());
  for (const Record& record : received_records) {
    devices.push_back(record[indices.device]);
  }
  EXPECT_THAT(devices,
              UnorderedElementsAre("TPU:0", "#Chip0 HBM 0", "#Chip1 HBM 0",
                                   "#Chip2 HBM 0", "#Chip3 HBM 0"));
}

void AddSingleEventPlane(tensorflow::profiler::XSpace& xspace,
                         absl::string_view plane_name, int64_t line_id,
                         absl::string_view line_name,
                         absl::string_view event_name, int64_t timestamp_ns,
                         int64_t duration_ns) {
  tensorflow::profiler::XPlane* plane = xspace.add_planes();
  plane->set_name(plane_name);
  tsl::profiler::XPlaneBuilder builder(plane);
  tsl::profiler::XLineBuilder line = builder.GetOrCreateLine(line_id);
  line.SetName(line_name);
  tsl::profiler::XEventBuilder event =
      line.AddEvent(*builder.GetOrCreateEventMetadata(event_name));
  event.SetTimestampNs(timestamp_ns);
  event.SetDurationNs(duration_ns);
}

TEST(XSpaceParserTest, ParsesExtraCustomPlaneNames) {
  tensorflow::profiler::XSpace xspace;
  AddSingleEventPlane(xspace, tsl::profiler::kHostThreadsPlaneName, 1,
                      "MainThread", "host_op", 100, 50);
  AddSingleEventPlane(xspace, "/device:TPU:0",
                      internal::TpuComponent::kTensorCore, "Tensor Core",
                      "tpu_op", 200, 100);

  tensorflow::profiler::XPlane* extra_plane = xspace.add_planes();
  extra_plane->set_name("/other:device0");
  tsl::profiler::XPlaneBuilder extra_builder(extra_plane);
  tsl::profiler::XLineBuilder extra_line = extra_builder.GetOrCreateLine(7);
  extra_line.SetName("Worker Queue");
  tsl::profiler::XEventBuilder extra_event =
      extra_line.AddEvent(*extra_builder.GetOrCreateEventMetadata("run_layer"));
  extra_event.SetTimestampNs(300);
  extra_event.SetDurationNs(150);
  extra_event.AddStatValue(
      *extra_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kFlops)),
      int64_t{4096});
  extra_event.AddStatValue(*extra_builder.GetOrCreateStatMetadata("bytes"),
                           int64_t{256});

  AddSingleEventPlane(xspace, "/other:ignored", 2, "Unused", "skip_op", 500,
                      10);

  Schema empty_schema;
  const internal::FieldIndices empty_indices(empty_schema);
  std::vector<Record> default_records;
  const XSpaceParseOptions empty_options{};
  EXPECT_THAT(ParseXSpace(
                  xspace, {}, empty_schema,
                  [&](Record& record) -> absl::StatusOr<StepControl> {
                    default_records.push_back(record);
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, empty_options,
                  tensorflow::profiler::InlineExecutorFactory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(default_records.size(), 2);
  EXPECT_EQ(default_records[0][empty_indices.device], "cpu:0");
  EXPECT_EQ(default_records[0][empty_indices.kernel_name], "host_op");
  EXPECT_EQ(default_records[1][empty_indices.device], "TPU:0");
  EXPECT_EQ(default_records[1][empty_indices.kernel_name], "tpu_op");

  Schema schema;
  const internal::FieldIndices indices(schema);
  std::vector<Record> records;
  XSpaceParseOptions options;
  options.extra_custom_plane_names = {"/other:device0", "/other:missing"};
  EXPECT_THAT(ParseXSpace(
                  xspace, {}, schema,
                  [&](Record& record) -> absl::StatusOr<StepControl> {
                    records.push_back(record);
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, options,
                  tensorflow::profiler::InlineExecutorFactory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(records.size(), 3);

  EXPECT_EQ(records[0][indices.device], "cpu:0");
  EXPECT_EQ(records[0][indices.kernel_name], "host_op");

  EXPECT_EQ(records[1][indices.device], "/other:device0");
  EXPECT_EQ(records[1][indices.category], "Worker Queue");
  EXPECT_EQ(records[1][indices.kernel_name], "run_layer");
  EXPECT_EQ(records[1][indices.stream_id], 7);
  EXPECT_EQ(records[1][indices.start_ns], 300);
  EXPECT_EQ(records[1][indices.end_ns], 450);
  EXPECT_EQ(records[1][indices.self_time_ns], 150);
  EXPECT_EQ(records[1][indices.flops], 4096);
  EXPECT_EQ(records[1][indices.trace_args], "bytes=256");

  EXPECT_EQ(records[2][indices.device], "TPU:0");
  EXPECT_EQ(records[2][indices.kernel_name], "tpu_op");
}

TEST(XSpaceParserTest, ExtraCustomPlaneNamesDeduplicatesAndOverridesBuiltin) {
  tensorflow::profiler::XSpace xspace;
  AddSingleEventPlane(xspace, "/other:device0", 1, "Lane", "extra_op", 100, 50);
  AddSingleEventPlane(xspace, "/device:CUSTOM:User Trace", 2, "Ring",
                      "custom_op", 200, 50);
  AddSingleEventPlane(xspace, "/device:TPU:0",
                      internal::TpuComponent::kTensorCore, "Tensor Core",
                      "tpu_op", 300, 50);
  AddSingleEventPlane(xspace, tsl::profiler::kHostThreadsPlaneName, 4,
                      "MainThread", "host_op", 400, 50);
  AddSingleEventPlane(xspace, "/other:shared", 5, "Lane A", "shared_first", 500,
                      50);
  AddSingleEventPlane(xspace, "/other:shared", 6, "Lane B", "shared_second",
                      600, 50);

  XSpaceParseOptions options;
  options.extra_custom_plane_names = {
      "/other:device0",
      "/other:device0",
      "/device:CUSTOM:User Trace",
      "/device:TPU:0",
      std::string(tsl::profiler::kHostThreadsPlaneName),
      "/other:shared",
  };

  Schema schema;
  const internal::FieldIndices indices(schema);
  std::vector<std::tuple<std::string, std::string, std::string>> events;
  EXPECT_THAT(ParseXSpace(
                  xspace, {}, schema,
                  [&](Record& record) -> absl::StatusOr<StepControl> {
                    events.emplace_back(record[indices.device],
                                        record[indices.category],
                                        record[indices.kernel_name]);
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, options,
                  tensorflow::profiler::InlineExecutorFactory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(
      events,
      ElementsAre(FieldsAre("/other:device0", "Lane", "extra_op"),
                  FieldsAre("/device:CUSTOM:User Trace", "Ring", "custom_op"),
                  FieldsAre("/device:TPU:0", "Tensor Core", "tpu_op"),
                  FieldsAre(std::string(tsl::profiler::kHostThreadsPlaneName),
                            "MainThread", "host_op"),
                  FieldsAre("/other:shared", "Lane A", "shared_first"),
                  FieldsAre("/other:shared", "Lane B", "shared_second")));
}

TEST(XSpaceParserTest, ExtraCustomPlaneNamesOrderingAndDefaultExecutor) {
  tensorflow::profiler::XSpace xspace;
  AddSingleEventPlane(xspace, "Custom Device A", 1, "Lane", "extra_a", 100, 50);
  AddSingleEventPlane(xspace, "/device:CUSTOM:First", 2, "Lane", "builtin_1",
                      200, 50);
  AddSingleEventPlane(xspace, "/other:device_b", 3, "Lane", "extra_b", 300, 50);
  AddSingleEventPlane(xspace, "/device:CUSTOM:Second", 4, "Lane", "builtin_2",
                      400, 50);

  // Reverse the order relative to `xspace.planes()` to confirm emission follows
  // `xspace.planes()` order rather than `extra_custom_plane_names` order.
  XSpaceParseOptions options;
  options.extra_custom_plane_names = {"/other:device_b", "Custom Device A"};

  Schema inline_schema;
  const internal::FieldIndices inline_indices(inline_schema);
  std::vector<std::string> inline_devices;
  EXPECT_THAT(ParseXSpace(
                  xspace, {}, inline_schema,
                  [&](Record& record) -> absl::StatusOr<StepControl> {
                    inline_devices.push_back(record[inline_indices.device]);
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, options,
                  tensorflow::profiler::InlineExecutorFactory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(inline_devices,
              ElementsAre("/device:CUSTOM:First", "/device:CUSTOM:Second",
                          "Custom Device A", "/other:device_b"));

  Schema default_schema;
  const internal::FieldIndices default_indices(default_schema);
  absl::Mutex mu;
  std::vector<std::string> default_devices;
  EXPECT_THAT(ParseXSpace(
                  xspace, {}, default_schema,
                  [&](Record& record) -> absl::StatusOr<StepControl> {
                    absl::MutexLock lock(mu);
                    default_devices.push_back(record[default_indices.device]);
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, options),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_THAT(
      default_devices,
      UnorderedElementsAre("/device:CUSTOM:First", "/device:CUSTOM:Second",
                           "Custom Device A", "/other:device_b"));
}

TEST(XSpaceParserTest, DefaultExecutorRunsInlineForAtMostOneSelectedPlane) {
  struct ThreadCapturingConsumer {
    int record_count = 0;
    bool finalized = false;
    std::optional<int64_t> last_thread_id;

    absl::StatusOr<StepControl> Consume(Record&) {
      ++record_count;
      last_thread_id = tsl::Env::Default()->GetCurrentThreadId();
      return StepControl::kContinue;
    }

    absl::Status Finalize(const absl::StatusOr<ParseStatus>&) {
      finalized = true;
      return absl::OkStatus();
    }
  };

  tensorflow::profiler::XSpace empty_xspace;
  Schema empty_schema;
  ThreadCapturingConsumer empty_consumer;
  EXPECT_THAT(ParseXSpace(empty_xspace, {}, empty_schema, empty_consumer),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(empty_consumer.record_count, 0);
  EXPECT_TRUE(empty_consumer.finalized);

  tensorflow::profiler::XSpace single_selected_xspace;
  AddSingleEventPlane(single_selected_xspace,
                      tsl::profiler::kHostThreadsPlaneName, 1, "MainThread",
                      "host_op", 100, 50);
  AddSingleEventPlane(single_selected_xspace, tsl::profiler::kMetadataPlaneName,
                      2, "Metadata", "meta_op", 200, 50);
  AddSingleEventPlane(single_selected_xspace, "/other:ignored", 3, "Ignored",
                      "skip_op", 300, 50);

  const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();
  Schema single_schema;
  ThreadCapturingConsumer single_consumer;
  EXPECT_THAT(
      ParseXSpace(single_selected_xspace, {}, single_schema, single_consumer),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(single_consumer.record_count, 1);
  EXPECT_TRUE(single_consumer.finalized);
  EXPECT_THAT(single_consumer.last_thread_id, Optional(Eq(caller_thread)));
}

TEST(XSpaceParserTest, DefaultExecutorOverloadsAllCompileAndRun) {
  const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();

  tensorflow::profiler::XSpace host_xspace;
  AddSingleEventPlane(host_xspace, tsl::profiler::kHostThreadsPlaneName, 1,
                      "MainThread", "host_op", 100, 50);
  const tensorflow::profiler::XSpace& const_host_xspace = host_xspace;

  // 1. const XSpace& overload without options.
  Schema const_schema;
  std::optional<int64_t> const_thread;
  int const_count = 0;
  EXPECT_THAT(ParseXSpace(const_host_xspace, {}, const_schema,
                          [&](Record&) -> absl::StatusOr<StepControl> {
                            ++const_count;
                            const_thread =
                                tsl::Env::Default()->GetCurrentThreadId();
                            return StepControl::kContinue;
                          }),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(const_count, 1);
  EXPECT_THAT(const_thread, Optional(Eq(caller_thread)));

  // 2. const XSpace& overload with options.
  tensorflow::profiler::XSpace extra_xspace;
  AddSingleEventPlane(extra_xspace, "/other:extra", 1, "Lane", "extra_op", 100,
                      50);
  AddSingleEventPlane(extra_xspace, "/other:ignored", 2, "Lane", "skip_op", 200,
                      50);
  XSpaceParseOptions options;
  options.extra_custom_plane_names = {"/other:extra"};
  Schema options_schema;
  std::optional<int64_t> options_thread;
  int options_count = 0;
  EXPECT_THAT(ParseXSpace(
                  extra_xspace, {}, options_schema,
                  [&](Record&) -> absl::StatusOr<StepControl> {
                    ++options_count;
                    options_thread = tsl::Env::Default()->GetCurrentThreadId();
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, options),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(options_count, 1);
  EXPECT_THAT(options_thread, Optional(Eq(caller_thread)));

  // 3. Mutable XSpace& overload (omitted and explicit group_metadata_map).
  tensorflow::profiler::XSpace mutable_grouped_xspace = host_xspace;
  Schema mutable_grouped_schema;
  std::optional<int64_t> mutable_grouped_thread;
  int mutable_grouped_count = 0;
  EXPECT_THAT(ParseXSpace(mutable_grouped_xspace, mutable_grouped_schema,
                          [&](Record&) -> absl::StatusOr<StepControl> {
                            ++mutable_grouped_count;
                            mutable_grouped_thread =
                                tsl::Env::Default()->GetCurrentThreadId();
                            return StepControl::kContinue;
                          }),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(mutable_grouped_count, 1);
  EXPECT_THAT(mutable_grouped_thread, Optional(Eq(caller_thread)));

  tensorflow::profiler::XSpace mutable_with_map_xspace = host_xspace;
  const tsl::profiler::GroupMetadataMap empty_group_map;
  Schema mutable_with_map_schema;
  std::optional<int64_t> mutable_with_map_thread;
  int mutable_with_map_count = 0;
  EXPECT_THAT(ParseXSpace(
                  mutable_with_map_xspace, mutable_with_map_schema,
                  [&](Record&) -> absl::StatusOr<StepControl> {
                    ++mutable_with_map_count;
                    mutable_with_map_thread =
                        tsl::Env::Default()->GetCurrentThreadId();
                    return StepControl::kContinue;
                  },
                  /*hlo_module_map=*/std::nullopt, empty_group_map),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(mutable_with_map_count, 1);
  EXPECT_THAT(mutable_with_map_thread, Optional(Eq(caller_thread)));

  // 4. File path overload.
  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/default_executor_test.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(file_path, host_xspace));
  Schema file_schema;
  std::optional<int64_t> file_thread;
  int file_count = 0;
  EXPECT_THAT(ParseXSpace(file_path, file_schema,
                          [&](Record&) -> absl::StatusOr<StepControl> {
                            ++file_count;
                            file_thread =
                                tsl::Env::Default()->GetCurrentThreadId();
                            return StepControl::kContinue;
                          }),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(file_count, 1);
  EXPECT_THAT(file_thread, Optional(Eq(caller_thread)));
}

TEST(XSpaceParserTest, ExplicitExecutorFactoryIsInvokedForAtMostOnePlane) {
  int factory_calls = 0;
  auto counting_factory =
      [&]() -> std::unique_ptr<tensorflow::profiler::Executor> {
    ++factory_calls;
    return tensorflow::profiler::InlineExecutorFactory();
  };
  auto noop = [](Record&) -> absl::StatusOr<StepControl> {
    return StepControl::kContinue;
  };

  Schema schema;
  tensorflow::profiler::XSpace empty_xspace;
  EXPECT_THAT(ParseXSpace(empty_xspace, {}, schema, noop,
                          /*hlo_module_map=*/std::nullopt, counting_factory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(factory_calls, 1);

  tensorflow::profiler::XSpace single_xspace;
  AddSingleEventPlane(single_xspace, tsl::profiler::kHostThreadsPlaneName, 1,
                      "MainThread", "host_op", 100, 50);
  AddSingleEventPlane(single_xspace, "/other:ignored", 2, "Ignored", "skip_op",
                      200, 50);
  const tensorflow::profiler::XSpace& const_single_xspace = single_xspace;

  EXPECT_THAT(ParseXSpace(const_single_xspace, {}, schema, noop,
                          /*hlo_module_map=*/std::nullopt, counting_factory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(factory_calls, 2);

  const XSpaceParseOptions empty_options;
  EXPECT_THAT(ParseXSpace(const_single_xspace, {}, schema, noop,
                          /*hlo_module_map=*/std::nullopt, empty_options,
                          counting_factory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(factory_calls, 3);

  const tsl::profiler::GroupMetadataMap empty_group_map;
  EXPECT_THAT(ParseXSpace(single_xspace, schema, noop,
                          /*hlo_module_map=*/std::nullopt, empty_group_map,
                          counting_factory),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(factory_calls, 4);

  const std::string file_path =
      absl::StrCat(testing::TempDir(), "/explicit_executor_test.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(file_path, single_xspace));
  EXPECT_THAT(
      ParseXSpace(file_path, schema, noop,
                  /*hlo_module_map=*/std::nullopt,
                  /*group_metadata_map=*/std::nullopt, counting_factory),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(factory_calls, 5);
}

TEST(XSpaceParserTest, DefaultExecutorParsesMultiplePlanes) {
  struct ParseResult {
    std::vector<std::string> devices;
    std::vector<int64_t> threads;
  };
  const auto parse_devices_and_threads =
      [](const tensorflow::profiler::XSpace& xspace) {
        Schema schema;
        const internal::FieldIndices indices(schema);
        absl::Mutex mu;
        ParseResult result;
        EXPECT_THAT(
            ParseXSpace(xspace, {}, schema,
                        [&](Record& record) -> absl::StatusOr<StepControl> {
                          absl::MutexLock lock(mu);
                          result.devices.push_back(record[indices.device]);
                          result.threads.push_back(
                              tsl::Env::Default()->GetCurrentThreadId());
                          return StepControl::kContinue;
                        }),
            IsOkAndHolds(Eq(ParseStatus::kComplete)));
        return result;
      };

  const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();
  tensorflow::profiler::XSpace xspace;
  AddSingleEventPlane(xspace, tsl::profiler::kHostThreadsPlaneName, 1,
                      "MainThread", "host_op", 100, 50);
  AddSingleEventPlane(xspace, "/device:TPU:0",
                      internal::TpuComponent::kTensorCore, "Tensor Core",
                      "tpu_op_0", 200, 50);
  const ParseResult two_plane = parse_devices_and_threads(xspace);
  EXPECT_THAT(two_plane.devices, UnorderedElementsAre("cpu:0", "TPU:0"));
  EXPECT_THAT(two_plane.threads,
              ElementsAre(Ne(caller_thread), Ne(caller_thread)));

  AddSingleEventPlane(xspace, "/device:TPU:1",
                      internal::TpuComponent::kTensorCore, "Tensor Core",
                      "tpu_op_1", 300, 50);
  const ParseResult three_plane = parse_devices_and_threads(xspace);
  EXPECT_THAT(three_plane.devices,
              UnorderedElementsAre("cpu:0", "TPU:0", "TPU:1"));
  EXPECT_THAT(
      three_plane.threads,
      ElementsAre(Ne(caller_thread), Ne(caller_thread), Ne(caller_thread)));
}

TEST(XSpaceParserTest, TraceEventColumnsRegistersAndMatchesInternalColumns) {
  Schema schema;
  const std::vector<ColumnSpec> columns = TraceEventColumns(schema);
  EXPECT_EQ(schema.size(), 31);
  EXPECT_EQ(columns.size(), 31);
  EXPECT_EQ(columns,
            internal::TraceEventColumns(internal::FieldIndices(schema)));
  EXPECT_EQ(schema.size(), 31);
}

}  // namespace
}  // namespace xprof::events_db
