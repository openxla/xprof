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

#include "xprof/convert/events_db/event_utils.h"

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/schema.h"

namespace xprof::events_db::internal {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Optional;

TEST(FieldIndicesTest, ValidIndices) {
  Schema schema;
  FieldIndices indices(schema);
  EXPECT_TRUE(indices.device.untyped().is_valid());
  EXPECT_TRUE(indices.stream_id.untyped().is_valid());
  EXPECT_TRUE(indices.thread_id.untyped().is_valid());
  EXPECT_TRUE(indices.thread_name.untyped().is_valid());
  EXPECT_TRUE(indices.correlation_id.untyped().is_valid());
  EXPECT_TRUE(indices.kernel_name.untyped().is_valid());
  EXPECT_TRUE(indices.kernel_details.untyped().is_valid());
  EXPECT_TRUE(indices.tf_op_name.untyped().is_valid());
  EXPECT_TRUE(indices.tf_op_type.untyped().is_valid());
  EXPECT_TRUE(indices.hlo_op.untyped().is_valid());
  EXPECT_TRUE(indices.hlo_module.untyped().is_valid());
  EXPECT_TRUE(indices.start_ns.untyped().is_valid());
  EXPECT_TRUE(indices.end_ns.untyped().is_valid());
  EXPECT_TRUE(indices.self_time_ns.untyped().is_valid());
  EXPECT_TRUE(indices.step.untyped().is_valid());
  EXPECT_TRUE(indices.category.untyped().is_valid());
  EXPECT_TRUE(indices.flops.untyped().is_valid());
  EXPECT_TRUE(indices.memory_accessed.untyped().is_valid());
  EXPECT_TRUE(indices.input_tensors.untyped().is_valid());
  EXPECT_TRUE(indices.output_tensors.untyped().is_valid());
  EXPECT_TRUE(indices.trace_args.untyped().is_valid());
  EXPECT_TRUE(indices.hlo_fingerprint.untyped().is_valid());
  EXPECT_TRUE(indices.flow.untyped().is_valid());
  EXPECT_TRUE(indices.source_line.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_src_slice_id.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_dst_slice_id.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_src_logical_device_id.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_dst_logical_device_id.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_collective_name.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_duration_us.untyped().is_valid());
  EXPECT_TRUE(indices.dcn_payload_size_bytes.untyped().is_valid());
}

TEST(EventUtilsTest, ClassifyPlane) {
  EXPECT_EQ(ClassifyPlane(tsl::profiler::kHostThreadsPlaneName),
            PlaneKind::kHost);
  EXPECT_EQ(ClassifyPlane("/host:CPU:extra"), PlaneKind::kIgnored);
  EXPECT_EQ(ClassifyPlane("/device:CUSTOM:Megascale Trace"),
            PlaneKind::kCustom);
  EXPECT_EQ(ClassifyPlane("/device:TPU:0"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("/device:TPU:0 SparseCore 0"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("/device:TPU:0 NonCore"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip0 HBM 0"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip 0 HBM 0"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip0 Host Interface"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip0 ICI Router"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip0 Misc"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("#Chip"), PlaneKind::kTpu);
  EXPECT_EQ(ClassifyPlane("/device:GPU:0"), PlaneKind::kGpu);
  EXPECT_EQ(ClassifyPlane(tsl::profiler::kMetadataPlaneName),
            PlaneKind::kIgnored);
  EXPECT_EQ(ClassifyPlane("/other:metadata"), PlaneKind::kIgnored);
  EXPECT_EQ(ClassifyPlane("Chip0 HBM 0"), PlaneKind::kIgnored);
  EXPECT_EQ(ClassifyPlane("/host:#Chip0"), PlaneKind::kIgnored);
  EXPECT_EQ(ClassifyPlane(""), PlaneKind::kIgnored);
}

TEST(EventUtilsTest, GetTpuDeviceName) {
  EXPECT_EQ(GetTpuDeviceName("/device:TPU:0"), "TPU:0");
  EXPECT_EQ(GetTpuDeviceName("/device:TPU_SPARSE_CORE:1"), "TPU_SPARSE_CORE:1");
  EXPECT_EQ(GetTpuDeviceName("#Chip0 HBM 0"), "#Chip0 HBM 0");
  // Unexpected / non-prefixed inputs returned unchanged
  EXPECT_EQ(GetTpuDeviceName("TPU:1"), "TPU:1");
  EXPECT_EQ(GetTpuDeviceName("CustomPlane"), "CustomPlane");
  EXPECT_EQ(GetTpuDeviceName(""), "");
}

TEST(EventUtilsTest, GetProgramIdFromHloModuleName) {
  EXPECT_THAT(GetProgramIdFromHloModuleName("jit_model_eval(12345)"),
              Optional(12345));
  EXPECT_THAT(GetProgramIdFromHloModuleName("train_step(0)"), Optional(0));

  // Unexpected / non-conforming inputs return nullopt
  EXPECT_THAT(GetProgramIdFromHloModuleName("non_conforming_module"),
              Eq(std::nullopt));
  EXPECT_THAT(GetProgramIdFromHloModuleName("model()"), Eq(std::nullopt));
  EXPECT_THAT(GetProgramIdFromHloModuleName("model(abc)"), Eq(std::nullopt));
  EXPECT_THAT(GetProgramIdFromHloModuleName(""), Eq(std::nullopt));
  // Overflowing uint64_t value returned as nullopt
  EXPECT_THAT(GetProgramIdFromHloModuleName("model(18446744073709551616)"),
              Eq(std::nullopt));
}

TEST(EventUtilsTest, FieldIndicesRegistration) {
  Schema schema;
  FieldIndices indices(schema);

  Record record;
  record[indices.device] = "gpu:0";
  record[indices.start_ns] = uint64_t{1000};
  record[indices.end_ns] = uint64_t{2000};

  EXPECT_EQ(record[indices.device], "gpu:0");
  EXPECT_EQ(record[indices.start_ns], 1000);
  EXPECT_EQ(record[indices.end_ns], 2000);
}

TEST(EventUtilsTest, FormatTraceArgsEmpty) {
  const std::vector<std::pair<absl::string_view, std::string>> empty_pairs;
  EXPECT_EQ(FormatTraceArgs(empty_pairs), "");
}

TEST(EventUtilsTest, FormatTraceArgsSinglePair) {
  const std::vector<std::pair<absl::string_view, std::string>> pairs = {
      {"key", "value"},
  };
  EXPECT_EQ(FormatTraceArgs(pairs), "key=value");
}

TEST(EventUtilsTest, FormatTraceArgsMultiplePairs) {
  const std::vector<std::pair<absl::string_view, std::string>> pairs = {
      {"counter", "42"},
      {"model", "resnet"},
      {"phase", "train"},
  };
  EXPECT_EQ(FormatTraceArgs(pairs), "counter=42,model=resnet,phase=train");
}

TEST(EventUtilsTest, FormatTraceArgsDuplicateKeysAndEmptyValues) {
  const std::vector<std::pair<absl::string_view, std::string>> pairs = {
      {"tag", ""},
      {"tag", "second_val"},
  };
  EXPECT_EQ(FormatTraceArgs(pairs), "tag=,tag=second_val");
}

TEST(EventUtilsTest, ExtractCommonInfo) {
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(1);
  line_builder.SetName("Tensor Core");

  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*plane_builder.GetOrCreateEventMetadata("matmul"));
  event_builder.SetTimestampNs(1000);
  event_builder.SetDurationNs(500);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kFlops)),
      static_cast<int64_t>(1000000));
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata(tsl::profiler::GetStatTypeStr(
          tsl::profiler::StatType::kBytesAccessed)),
      static_cast<int64_t>(2048));
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kTfOp)),
      "model/dense/MatMul:MatMul");
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kSourceInfo)),
      "file.cc:123");
  // Stat with recognized StatType not handled in the switch (falls through to
  // key_value_pairs).
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata(tsl::profiler::GetStatTypeStr(
          tsl::profiler::StatType::kCorrelationId)),
      static_cast<uint64_t>(999));
  // Custom stats with no StatType.
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("custom_counter"), 42);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("extra_param"), "abc");

  Schema schema;
  FieldIndices indices(schema);
  Record record;

  tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      ExtractCommonInfo("TPU:0", line, event, indices, record);
    });
  });

  EXPECT_EQ(record[indices.device], "TPU:0");
  EXPECT_EQ(record[indices.category], "Tensor Core");
  EXPECT_EQ(record[indices.stream_id], 1);
  EXPECT_EQ(record[indices.start_ns], 1000);
  EXPECT_EQ(record[indices.end_ns], 1500);
  EXPECT_EQ(record[indices.self_time_ns], 500);
  EXPECT_EQ(record[indices.flops], 1000000);
  EXPECT_EQ(record[indices.memory_accessed], 2048);
  EXPECT_EQ(record[indices.tf_op_name], "model/dense/MatMul");
  EXPECT_EQ(record[indices.tf_op_type], "MatMul");
  EXPECT_EQ(record[indices.source_line], "file.cc:123");
  EXPECT_EQ(record[indices.trace_args],
            "correlation_id=999,custom_counter=42,extra_param=abc");
}

TEST(EventUtilsTest, ExtractCommonInfoWithoutTraceArgs) {
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(1);
  line_builder.SetName("Compute Line");

  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*plane_builder.GetOrCreateEventMetadata("op"));
  event_builder.SetTimestampNs(2000);
  event_builder.SetDurationNs(100);

  Schema schema;
  FieldIndices indices(schema);
  Record record;

  tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      ExtractCommonInfo("GPU:0", line, event, indices, record);
    });
  });

  EXPECT_EQ(record[indices.device], "GPU:0");
  EXPECT_EQ(record[indices.category], "Compute Line");
  EXPECT_EQ(record[indices.stream_id], 1);
  EXPECT_EQ(record[indices.start_ns], 2000);
  EXPECT_EQ(record[indices.end_ns], 2100);
  EXPECT_EQ(record[indices.self_time_ns], 100);
  EXPECT_FALSE(record.HasField(indices.trace_args));
}

TEST(EventUtilsTest, ExtractDcnEvent) {
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(0);

  tsl::profiler::XEventMetadata* event_metadata =
      plane_builder.GetOrCreateEventMetadata(1);
  event_metadata->set_name(std::string(tsl::profiler::kMegaScaleDcnReceive));

  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*event_metadata);
  event_builder.SetTimestampNs(100000);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_label"),
      "all-reduce.273_312");
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_source_slice_id"), 2);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_source_per_slice_device_id"),
      3);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_destination_slice_id"), 1);
  event_builder.AddStatValue(*plane_builder.GetOrCreateStatMetadata(
                                 "dcn_destination_per_slice_device_id"),
                             3);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_chunk"), 0);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_loop_index"), 24);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("duration_us"), 50);
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("payload_size_bytes"), 32768);

  Schema schema;
  FieldIndices indices(schema);
  Record record;

  tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      ExtractDcnEvent(event, indices, record);
    });
  });

  EXPECT_EQ(record[indices.dcn_collective_name], "all-reduce.273_312");
  EXPECT_EQ(record[indices.dcn_src_slice_id], 2);
  EXPECT_EQ(record[indices.dcn_src_logical_device_id], 3);
  EXPECT_EQ(record[indices.dcn_dst_slice_id], 1);
  EXPECT_EQ(record[indices.dcn_dst_logical_device_id], 3);
  EXPECT_EQ(record[indices.dcn_duration_us], 50);
  EXPECT_EQ(record[indices.dcn_payload_size_bytes], 32768);
}

TEST(EventUtilsTest, ExtractDcnEventNonDcnIgnored) {
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(0);
  tsl::profiler::XEventMetadata* event_metadata =
      plane_builder.GetOrCreateEventMetadata(1);
  event_metadata->set_name("regular_host_event");
  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*event_metadata);
  event_builder.SetTimestampNs(100000);

  Schema schema;
  FieldIndices indices(schema);
  Record record;

  tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      ExtractDcnEvent(event, indices, record);
    });
  });

  EXPECT_FALSE(record.HasField(indices.dcn_collective_name));
}

TEST(EventUtilsTest, ExtractDcnEventInvalidSkipped) {
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line_builder = plane_builder.GetOrCreateLine(0);

  tsl::profiler::XEventMetadata* event_metadata =
      plane_builder.GetOrCreateEventMetadata(1);
  event_metadata->set_name(std::string(tsl::profiler::kMegaScaleDcnReceive));

  tsl::profiler::XEventBuilder event_builder =
      line_builder.AddEvent(*event_metadata);
  event_builder.SetTimestampNs(100000);
  // Missing required DCN fields, leading to DCN_MESSAGE_INVALID_BAD_KEY
  event_builder.AddStatValue(
      *plane_builder.GetOrCreateStatMetadata("dcn_label"),
      "invalid_collective");

  Schema schema;
  FieldIndices indices(schema);
  Record record;

  tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      ExtractDcnEvent(event, indices, record);
    });
  });

  // Since message is invalid, no DCN fields should be populated.
  EXPECT_FALSE(record.HasField(indices.dcn_collective_name));
  EXPECT_FALSE(record.HasField(indices.dcn_src_slice_id));
  EXPECT_FALSE(record.HasField(indices.dcn_dst_slice_id));
  EXPECT_FALSE(record.HasField(indices.dcn_src_logical_device_id));
  EXPECT_FALSE(record.HasField(indices.dcn_dst_logical_device_id));
  EXPECT_FALSE(record.HasField(indices.dcn_duration_us));
  EXPECT_FALSE(record.HasField(indices.dcn_payload_size_bytes));
}

TEST(EventUtilsTest, TraceEventColumnsMatchesConstantsAndFieldIndices) {
  Schema schema;
  const FieldIndices indices(schema);
  const std::vector<ColumnSpec> columns = TraceEventColumns(indices);

  EXPECT_THAT(
      columns,
      ::testing::ElementsAre(
          ColumnSpec(indices.device, kDevice),
          ColumnSpec(indices.stream_id, kStreamId),
          ColumnSpec(indices.thread_id, kThreadId),
          ColumnSpec(indices.thread_name, kThreadName),
          ColumnSpec(indices.correlation_id, kCorrelationId),
          ColumnSpec(indices.kernel_name, kKernelName),
          ColumnSpec(indices.kernel_details, kKernelDetails),
          ColumnSpec(indices.tf_op_name, kTfOpName),
          ColumnSpec(indices.tf_op_type, kTfOpType),
          ColumnSpec(indices.hlo_op, kHloOp),
          ColumnSpec(indices.hlo_module, kHloModule),
          ColumnSpec(indices.start_ns, kStartNs),
          ColumnSpec(indices.end_ns, kEndNs),
          ColumnSpec(indices.self_time_ns, kSelfTimeNs),
          ColumnSpec(indices.step, kStep),
          ColumnSpec(indices.category, kCategory),
          ColumnSpec(indices.flops, kFlops),
          ColumnSpec(indices.memory_accessed, kMemoryAccessed),
          ColumnSpec(indices.input_tensors, kInputTensors),
          ColumnSpec(indices.output_tensors, kOutputTensors),
          ColumnSpec(indices.trace_args, kTraceArgs),
          ColumnSpec(indices.hlo_fingerprint, kHloFingerprint),
          ColumnSpec(indices.flow, kFlow),
          ColumnSpec(indices.source_line, kSourceLine),
          ColumnSpec(indices.dcn_src_slice_id, kDcnSrcSliceId),
          ColumnSpec(indices.dcn_dst_slice_id, kDcnDstSliceId),
          ColumnSpec(indices.dcn_src_logical_device_id, kDcnSrcLogicalDeviceId),
          ColumnSpec(indices.dcn_dst_logical_device_id, kDcnDstLogicalDeviceId),
          ColumnSpec(indices.dcn_collective_name, kDcnCollectiveName),
          ColumnSpec(indices.dcn_duration_us, kDcnDurationUs),
          ColumnSpec(indices.dcn_payload_size_bytes, kDcnPayloadSizeBytes)));

  for (const ColumnSpec& col : columns) {
    EXPECT_THAT(schema.GetFieldName(col.field), Optional(Eq(col.name)));
  }
}

// Adds an event at [offset_ps, offset_ps + duration_ps) to `line`.
void AddEventPs(tensorflow::profiler::XLine& line, int64_t offset_ps,
                int64_t duration_ps) {
  tensorflow::profiler::XEvent* event = line.add_events();
  event->set_offset_ps(offset_ps);
  event->set_duration_ps(duration_ps);
}

TEST(EventUtilsTest, TrackerEventOrderIsEmptyForSortedLine) {
  tensorflow::profiler::XLine line;
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/2'000'000);
  AddEventPs(line, /*offset_ps=*/9'000'000, /*duration_ps=*/1'000'000);

  EXPECT_THAT(TrackerEventOrder(line), IsEmpty());
}

TEST(EventUtilsTest, TrackerEventOrderSortsByStartThenLongestFirst) {
  tensorflow::profiler::XLine line;
  AddEventPs(line, /*offset_ps=*/9'000'000, /*duration_ps=*/1'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/2'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(2, 1, 0));
}

TEST(EventUtilsTest, TrackerEventOrderSortsLineWhoseLastPairIsSorted) {
  tensorflow::profiler::XLine line;
  // Only the first pair is out of order. The sorted last pair must not hide it.
  AddEventPs(line, /*offset_ps=*/2'000'000, /*duration_ps=*/1'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/1'000'000);
  AddEventPs(line, /*offset_ps=*/3'000'000, /*duration_ps=*/1'000'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(1, 0, 2));
}

TEST(EventUtilsTest, TrackerEventOrderComparesNanosecondTimes) {
  tensorflow::profiler::XLine line;
  // Both events start at 1 ns. In picoseconds the stored order is sorted, but
  // the longer event must come first in nanoseconds.
  AddEventPs(line, /*offset_ps=*/1'000, /*duration_ps=*/1'000);
  AddEventPs(line, /*offset_ps=*/1'500, /*duration_ps=*/5'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(1, 0));
}

TEST(EventUtilsTest, TrackerEventOrderAcceptsInstantEventBeforeLongerEvent) {
  tensorflow::profiler::XLine line;
  // All events start at 1 us. The parent tracker accepts an instant event
  // before a longer event with the same start time.
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/0);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/0);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/2'000'000);

  EXPECT_THAT(TrackerEventOrder(line), IsEmpty());
}

TEST(EventUtilsTest, TrackerEventOrderSortsLongerEventAfterInstantEvent) {
  tensorflow::profiler::XLine line;
  // The instant event does not reset the duration limit, so the 5 us event
  // after the 2 us event with the same start time is out of order.
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/2'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/0);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(2, 0, 1));
}

TEST(EventUtilsTest, TrackerEventOrderTightensLimitAfterShorterEvent) {
  tensorflow::profiler::XLine line;
  // All events start at 1 us. The 5 us event sets the limit to 5 us, so the
  // 8 us event after it is out of order.
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/10'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/8'000'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(0, 2, 1));
}

TEST(EventUtilsTest, TrackerEventOrderIsEmptyForLongerEventThatStartsLater) {
  tensorflow::profiler::XLine line;
  // The second event is longer, but it starts later, so the line is in order.
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/1'000'000);
  AddEventPs(line, /*offset_ps=*/5'000'000, /*duration_ps=*/3'000'000);

  EXPECT_THAT(TrackerEventOrder(line), IsEmpty());
}

TEST(EventUtilsTest,
     TrackerEventOrderAcceptsLongerEventAfterInstantAtNewStart) {
  tensorflow::profiler::XLine line;
  // The instant event at 2 us starts a new start time, so it resets the
  // duration limit. The 7 us event after it is in order, although it is
  // longer than the 5 us event at 1 us.
  AddEventPs(line, /*offset_ps=*/1'000'000, /*duration_ps=*/5'000'000);
  AddEventPs(line, /*offset_ps=*/2'000'000, /*duration_ps=*/0);
  AddEventPs(line, /*offset_ps=*/2'000'000, /*duration_ps=*/7'000'000);

  EXPECT_THAT(TrackerEventOrder(line), IsEmpty());
}

TEST(EventUtilsTest, TrackerEventOrderUsesXEventVisitorRoundingForEpochTimes) {
  // About December 2025 in Unix epoch nanoseconds.
  constexpr int64_t kLineTimestampNs = 1'767'000'000'000'000'000;
  tensorflow::profiler::XLine line;
  // Real line timestamps are Unix epoch nanoseconds. At that size a double has
  // a step of 256 ns, so XEventVisitor::TimestampNs() gives both events the
  // same start, and the longer event must come first.
  line.set_timestamp_ns(kLineTimestampNs);
  AddEventPs(line, /*offset_ps=*/50'000, /*duration_ps=*/10'000);
  AddEventPs(line, /*offset_ps=*/100'000, /*duration_ps=*/500'000);

  EXPECT_THAT(TrackerEventOrder(line), ElementsAre(1, 0));
}

class ContainingEventFinderTest : public testing::Test {
 protected:
  // Adds a context event named `name` at [offset_ps, offset_ps + duration_ps)
  // on a line that starts at `line_timestamp_ns`.
  void AddContext(absl::string_view name, int64_t offset_ps,
                  int64_t duration_ps, int64_t line_timestamp_ns = 0) {
    tsl::profiler::XLineBuilder line = plane_builder_.GetOrCreateLine(0);
    line.SetTimestampNs(line_timestamp_ns);
    tsl::profiler::XEventBuilder event =
        line.AddEvent(*plane_builder_.GetOrCreateEventMetadata(name));
    event.SetOffsetPs(offset_ps);
    event.SetDurationPs(duration_ps);
  }

  // Returns the name of the context event that contains
  // [begin_ps, begin_ps + duration_ps), or an empty string if none does.
  std::string ContainingName(uint64_t begin_ps, uint64_t duration_ps) {
    const tsl::profiler::XPlaneVisitor plane =
        tsl::profiler::CreateTfXPlaneVisitor(&plane_);
    const ContainingEventFinder finder(&plane, &plane_.lines(0));
    const std::optional<tsl::profiler::XEventVisitor> event =
        finder.GetContainingEvent(
            tsl::profiler::Timespan(begin_ps, duration_ps));
    return event.has_value() ? std::string(event->Name()) : "";
  }

  tensorflow::profiler::XPlane plane_;
  tsl::profiler::XPlaneBuilder plane_builder_{&plane_};
};

TEST_F(ContainingEventFinderTest, ReturnsEventThatContainsSpan) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/1'500, /*duration_ps=*/10), "b");
  EXPECT_EQ(ContainingName(/*begin_ps=*/200, /*duration_ps=*/100), "a");
}

TEST_F(ContainingEventFinderTest, SpanThatStartsOnBoundaryGetsLaterEvent) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/1'000, /*duration_ps=*/100), "b");
}

TEST_F(ContainingEventFinderTest, InstantSpanOnBoundaryGetsEarlierEvent) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/1'000, /*duration_ps=*/0), "a");
}

TEST_F(ContainingEventFinderTest, ReturnsNoEventForSpanInGapOrAcrossBoundary) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);
  AddContext("c", /*offset_ps=*/3'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/2'200, /*duration_ps=*/100), "");
  EXPECT_EQ(ContainingName(/*begin_ps=*/900, /*duration_ps=*/200), "");
}

TEST_F(ContainingEventFinderTest, AddsLineTimestamp) {
  // The line starts at 1 ns, so the event covers [1000, 2000) ps.
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000,
             /*line_timestamp_ns=*/1);

  EXPECT_EQ(ContainingName(/*begin_ps=*/1'500, /*duration_ps=*/10), "a");
  EXPECT_EQ(ContainingName(/*begin_ps=*/500, /*duration_ps=*/10), "");
}

TEST_F(ContainingEventFinderTest, SpanThatEndsAtEventEndGetsThatEvent) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/900, /*duration_ps=*/100), "a");
}

TEST_F(ContainingEventFinderTest, SkipsInstantEventBetweenTouchingEvents) {
  AddContext("a", /*offset_ps=*/0, /*duration_ps=*/1'000);
  AddContext("instant", /*offset_ps=*/1'000, /*duration_ps=*/0);
  AddContext("b", /*offset_ps=*/1'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/1'000, /*duration_ps=*/100), "b");
}

TEST_F(ContainingEventFinderTest, ReturnsNoEventForEmptyLine) {
  plane_builder_.GetOrCreateLine(0);

  EXPECT_EQ(ContainingName(/*begin_ps=*/0, /*duration_ps=*/10), "");
}

TEST_F(ContainingEventFinderTest, FindsOuterEventOnLineWithOverlappingEvents) {
  // The inner event ends before the outer event, so the end times are not
  // sorted.
  AddContext("outer", /*offset_ps=*/0, /*duration_ps=*/5'000);
  AddContext("inner", /*offset_ps=*/1'000, /*duration_ps=*/1'000);
  AddContext("later", /*offset_ps=*/6'000, /*duration_ps=*/1'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/3'000, /*duration_ps=*/100), "outer");
  EXPECT_EQ(ContainingName(/*begin_ps=*/1'500, /*duration_ps=*/100), "outer");
  EXPECT_EQ(ContainingName(/*begin_ps=*/6'500, /*duration_ps=*/100), "later");
}

TEST_F(ContainingEventFinderTest, FindsEventOnLineWithUnsortedStarts) {
  AddContext("late_start", /*offset_ps=*/1'000, /*duration_ps=*/1'000);
  AddContext("early_start", /*offset_ps=*/0, /*duration_ps=*/3'000);

  EXPECT_EQ(ContainingName(/*begin_ps=*/100, /*duration_ps=*/10),
            "early_start");
}

TEST_F(ContainingEventFinderTest, ReturnsNoEventForSpanWhoseEndWrapsAround) {
  // The starts are not sorted, so the finder uses its index.
  AddContext("late", /*offset_ps=*/100, /*duration_ps=*/10);
  AddContext("early", /*offset_ps=*/0, /*duration_ps=*/1'000);

  // The span begins at 500 ps and its uint64_t end wraps around to 400 ps.
  EXPECT_EQ(ContainingName(/*begin_ps=*/500, /*duration_ps=*/uint64_t{0} - 100),
            "");
}

TEST(ContainingEventFinderRandomTest, MatchesFirstIncludingEventInLineOrder) {
  // Random small lines, sorted or not, with nested, overlapping and instant
  // events. The finder must return the first event in line order that
  // includes the span, as a scan of the whole line does.
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> size_dist(1, 8);
  std::uniform_int_distribution<int64_t> offset_dist(0, 30);
  std::uniform_int_distribution<int64_t> duration_dist(0, 10);
  std::uniform_int_distribution<int64_t> query_duration_dist(0, 6);
  for (int trial = 0; trial < 2'000; ++trial) {
    tensorflow::profiler::XPlane plane;
    tsl::profiler::XPlaneBuilder plane_builder(&plane);
    tsl::profiler::XLineBuilder line = plane_builder.GetOrCreateLine(0);
    std::vector<tsl::profiler::Timespan> spans;
    const int num_events = size_dist(rng);
    for (int i = 0; i < num_events; ++i) {
      const int64_t offset_ps = offset_dist(rng);
      const int64_t duration_ps = duration_dist(rng);
      tsl::profiler::XEventBuilder event = line.AddEvent(
          *plane_builder.GetOrCreateEventMetadata(std::to_string(i)));
      event.SetOffsetPs(offset_ps);
      event.SetDurationPs(duration_ps);
      spans.push_back(tsl::profiler::Timespan(offset_ps, duration_ps));
    }
    const tsl::profiler::XPlaneVisitor visitor =
        tsl::profiler::CreateTfXPlaneVisitor(&plane);
    const ContainingEventFinder finder(&visitor, &plane.lines(0));
    for (int q = 0; q < 10; ++q) {
      const int64_t query_begin_ps = offset_dist(rng);
      const int64_t query_duration_ps = query_duration_dist(rng);
      const tsl::profiler::Timespan query(query_begin_ps, query_duration_ps);
      std::string expected;
      for (int i = 0; i < num_events; ++i) {
        if (spans[i].Includes(query)) {
          expected = std::to_string(i);
          break;
        }
      }
      const std::optional<tsl::profiler::XEventVisitor> event =
          finder.GetContainingEvent(query);
      ASSERT_EQ(event.has_value() ? std::string(event->Name()) : "", expected)
          << "trial " << trial << ", query " << q;
    }
  }
}

TEST(ContainingEventFinderScaleTest, AnswersManyQueriesOnLargeUnsortedLine) {
  constexpr int kNumSteps = 10'000;
  constexpr int kNumQueries = 100'000;
  constexpr int64_t kStepPs = 1'000;
  tensorflow::profiler::XPlane plane;
  tsl::profiler::XPlaneBuilder plane_builder(&plane);
  tsl::profiler::XLineBuilder line = plane_builder.GetOrCreateLine(0);
  for (int i = 0; i < kNumSteps; ++i) {
    tsl::profiler::XEventBuilder event =
        line.AddEvent(*plane_builder.GetOrCreateEventMetadata("step"));
    event.SetOffsetPs(i * kStepPs);
    event.SetDurationPs(kStepPs);
  }
  // One instant event inside the first step, stored last, so the line is not
  // sorted.
  tsl::profiler::XEventBuilder marker =
      line.AddEvent(*plane_builder.GetOrCreateEventMetadata("marker"));
  marker.SetOffsetPs(kStepPs / 2);
  const tsl::profiler::XPlaneVisitor visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  const ContainingEventFinder finder(&visitor, &plane.lines(0));

  int num_found = 0;
  for (int q = 0; q < kNumQueries; ++q) {
    const int64_t step_begin_ps = (q % kNumSteps) * kStepPs;
    const std::optional<tsl::profiler::XEventVisitor> event =
        finder.GetContainingEvent(
            tsl::profiler::Timespan(step_begin_ps + 100, 10));
    if (event.has_value() && event->OffsetPs() == step_begin_ps) ++num_found;
  }
  EXPECT_EQ(num_found, kNumQueries);
}

TEST(ContainingEventFinderNullLineTest, ReturnsNoEventForNullLine) {
  tensorflow::profiler::XPlane plane;
  const tsl::profiler::XPlaneVisitor plane_visitor =
      tsl::profiler::CreateTfXPlaneVisitor(&plane);
  const ContainingEventFinder finder(&plane_visitor, /*line=*/nullptr);

  EXPECT_EQ(finder.GetContainingEvent(tsl::profiler::Timespan(0, 10)),
            std::nullopt);
}

}  // namespace
}  // namespace xprof::events_db::internal
