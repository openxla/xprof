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

#include "xprof/convert/xplane_to_op_metrics_db.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "net/proto2/contrib/parse_proto/parse_text_proto.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_test_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/source_info.pb.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/op_metrics_db_utils.h"
#include "xprof/utils/xprof_gpu_cost_analysis.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XEventMetadata;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XStatsBuilder;

#if defined(PLATFORM_GOOGLE)
// NOLINTNEXTLINE: clang-tidy missing-includes
using ::testing::EqualsProto;
using ::testing::proto::IgnoringRepeatedFieldOrdering;
#endif

struct TpuEvent {
  enum class EventType { kHloOp, kModule } type = EventType::kHloOp;
  absl::string_view name = "";
  absl::string_view long_name = "";
  absl::string_view category = "";
  int64_t start_timestamp_ns = 0;
  int64_t duration_ns = 0;
  uint64_t flops = 0;
  uint64_t bytes_accessed = 0;
  int64_t occurrences = 0;
  int64_t self_duration = 0;
  uint64_t module_id = 0;
  int64_t program_id = 0;
  int64_t symbol_id = 0;
};

template <typename T>
XEventBuilder AddXlaTpuEvent(
    const TpuEvent& event,
    absl::Span<const std::pair<absl::string_view, T>> stats,
    XPlaneBuilder* plane, XLineBuilder* line) {
  XEventBuilder builder =
      line->AddEvent(*plane->GetOrCreateEventMetadata(event.name));
  builder.SetTimestampNs(event.start_timestamp_ns);
  builder.SetDurationNs(event.duration_ns);
  builder.SetNumOccurrences(event.occurrences);
  XStatsBuilder<XEventMetadata> event_metadata(
      plane->GetOrCreateEventMetadata(event.name), plane);
  if (event.type == TpuEvent::EventType::kHloOp) {
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
        event.long_name);
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kSymbolId)),
        event.symbol_id);
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kProgramId)),
        event.program_id);
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloCategory)),
        event.category);
  } else if (event.type == TpuEvent::EventType::kModule) {
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloModule)),
        event.long_name);
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kSymbolId)),
        event.symbol_id);
    event_metadata.AddStatValue(
        *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kProgramId)),
        event.program_id);
  }
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kFlops)),
      event.flops);
  for (const auto& [stat_str, value] : stats) {
    builder.AddStatValue(*plane->GetOrCreateStatMetadata(stat_str), value);
  }
  return builder;
}

void AddTensorFlowTpuOpEvent(std::string&& name, std::string&& tf_op_fullname,
                             int64_t start_timestamp_ns, int64_t duration_ns,
                             std::string&& hlo_category, uint64_t flops,
                             int64_t occurrences, int64_t program_id,
                             int64_t symbol_id, double time_scale_multiplier,
                             XPlaneBuilder* plane, XLineBuilder* line) {
  XEventBuilder event = line->AddEvent(*plane->GetOrCreateEventMetadata(name));
  event.SetTimestampNs(start_timestamp_ns);
  event.SetDurationNs(duration_ns);
  event.SetNumOccurrences(occurrences);
  XStatsBuilder<XEventMetadata> event_metadata(
      plane->GetOrCreateEventMetadata(name), plane);
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
      tf_op_fullname);
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloCategory)),
      hlo_category);
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kFlops)), flops);
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kSymbolId)),
      symbol_id);
  event_metadata.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kProgramId)),
      program_id);
  XStatMetadata* time_scale_multiplier_stat = plane->GetOrCreateStatMetadata(
      GetStatTypeStr(StatType::kTimeScaleMultiplier));
  event.AddStatValue(*time_scale_multiplier_stat, time_scale_multiplier);
}

void AddTensorFlowOpEvent(std::string&& tf_op_fullname,
                          int64_t start_timestamp_ns, int64_t duration_ns,
                          bool on_device, absl::string_view kernel_name,
                          XPlaneBuilder* plane, XLineBuilder* line) {
  absl::string_view name = on_device ? kernel_name : tf_op_fullname;
  XEventBuilder event = line->AddEvent(*plane->GetOrCreateEventMetadata(name));
  event.SetTimestampNs(start_timestamp_ns);
  event.SetDurationNs(duration_ns);
  if (!on_device) return;
  event.AddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
      *plane->GetOrCreateStatMetadata(std::move(tf_op_fullname)));
}

void AddXlaCpuOpEvent(std::string&& hlo_op_name, std::string&& tf_op,
                      int64_t start_timestamp_ns, int64_t duration_ns,
                      XPlaneBuilder* plane, XLineBuilder* line) {
  XEventBuilder event =
      line->AddEvent(*plane->GetOrCreateEventMetadata(hlo_op_name));
  event.SetTimestampNs(start_timestamp_ns);
  event.SetDurationNs(duration_ns);
  event.ParseAndAddStatValue(
      *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)), tf_op);
}

TEST(ConvertXPlaneToOpMetricsDb, HostOpMetricsDb) {
  static constexpr char kTfOp1[] = "TfOp1";
  static constexpr char kTfOp2[] = "TfOp2";
  constexpr int64_t kTfOp1StartNs = 100000;
  constexpr int64_t kTfOp1DurationNs = 8000;
  constexpr int64_t kTfOp2StartNs = 110000;
  constexpr int64_t kTfOp2DurationNs = 10000;

  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateHostXPlane(&xspace);
  XPlaneBuilder host_plane(xplane);
  XLineBuilder thread1 = host_plane.GetOrCreateLine(/*line_id=*/10);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kTfOp1StartNs,
                       kTfOp1DurationNs, /*on_device=*/false,
                       /*kernel_name=*/"", &host_plane, &thread1);
  XLineBuilder thread2 = host_plane.GetOrCreateLine(/*line_id=*/20);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kTfOp1StartNs,
                       kTfOp1DurationNs, /*on_device=*/false,
                       /*kernel_name=*/"", &host_plane, &thread2);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp2, ":", kTfOp2), kTfOp2StartNs,
                       kTfOp2DurationNs, /*on_device=*/false,
                       /*kernel_name=*/"", &host_plane, &thread2);

  OpMetricsDb op_metrics = ConvertHostThreadsXPlaneToOpMetricsDb(*xplane);
  // Op1, Op2, Idle.
  EXPECT_EQ(3, op_metrics.metrics_db_size());
  uint64_t total_op_duration =
      tsl::profiler::NanoToPico(kTfOp1DurationNs * 2 + kTfOp2DurationNs);
  EXPECT_EQ(total_op_duration, op_metrics.total_op_time_ps());
  uint64_t total_duration = tsl::profiler::NanoToPico(
      kTfOp2StartNs - kTfOp1StartNs + kTfOp2DurationNs + kTfOp1DurationNs);
  EXPECT_EQ(total_duration, op_metrics.total_time_ps());

  // Verifies OpMetricsDb is built correctly.
  const OpMetrics& op_1 = op_metrics.metrics_db().at(0);
  EXPECT_EQ(kTfOp1, op_1.name());
  EXPECT_EQ(kTfOp1, op_1.category());
  EXPECT_EQ(2, op_1.occurrences());
  EXPECT_EQ(tsl::profiler::NanoToPico(kTfOp1DurationNs) * 2, op_1.time_ps());

  const OpMetrics& idle = op_metrics.metrics_db().at(1);
  EXPECT_EQ(kIdle, idle.name());
  EXPECT_EQ(kIdle, idle.category());
  // Idle time is the gap between Op2 start and the end of Op1, which is 2000ns.
  EXPECT_EQ(tsl::profiler::NanoToPico(2000), idle.time_ps());

  const OpMetrics& op_2 = op_metrics.metrics_db().at(2);
  EXPECT_EQ(kTfOp2, op_2.name());
  EXPECT_EQ(kTfOp2, op_2.category());
  EXPECT_EQ(1, op_2.occurrences());
  EXPECT_EQ(tsl::profiler::NanoToPico(kTfOp2DurationNs), op_2.time_ps());
}

TEST(ConvertXPlaneToOpMetricsDb, DeviceOpMetricsDb) {
  // TfOp1 has kernel1 and kernel2; TfOp2 has kernel3.
  static constexpr char kTfOp1[] = "TfOp1";
  static constexpr char kTfOp2[] = "TfOp2";
  static constexpr char kKernel1[] = "kernel1";
  static constexpr char kKernel2[] = "kernel2";
  static constexpr char kKernel3[] = "kernel3";
  constexpr int64_t kKernel1StartNs = 100000;
  constexpr int64_t kKernel1DurationNs = 8000;
  constexpr int64_t kKernel2StartNs = 110000;
  constexpr int64_t kKernel2DurationNs = 10000;
  constexpr int64_t kKernel3StartNs = 120000;
  constexpr int64_t kKernel3DurationNs = 10000;

  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kKernel1StartNs,
                       kKernel1DurationNs, /*on_device=*/true, kKernel1,
                       &device_plane, &stream1);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kKernel2StartNs,
                       kKernel2DurationNs, /*on_device=*/true, kKernel2,
                       &device_plane, &stream1);
  XLineBuilder stream2 = device_plane.GetOrCreateLine(/*line_id=*/20);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kKernel1StartNs,
                       kKernel1DurationNs, /*on_device=*/true, kKernel1,
                       &device_plane, &stream2);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp1, ":", kTfOp1), kKernel2StartNs,
                       kKernel2DurationNs, /*on_device=*/true, kKernel2,
                       &device_plane, &stream2);
  AddTensorFlowOpEvent(absl::StrCat(kTfOp2, ":", kTfOp2), kKernel3StartNs,
                       kKernel3DurationNs, /*on_device=*/true, kKernel3,
                       &device_plane, &stream2);
  HloModuleMap hlo_module_map;
  tensorflow::profiler::HloCostAnalysisWrapper::Factory create_cost_analysis =
      []() { return tensorflow::profiler::CreateXprofGpuCostAnalysis(); };
  ProcessHloModuleMapFromXSpace(hlo_module_map, &xspace, create_cost_analysis);
  OpMetricsDb op_metrics =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);

  // kernel1, kernel2, kernel3, Idle.
  EXPECT_EQ(4, op_metrics.metrics_db_size());
  uint64_t total_op_duration = tsl::profiler::NanoToPico(
      kKernel1DurationNs * 2 + kKernel2DurationNs * 2 + kKernel3DurationNs);
  EXPECT_EQ(total_op_duration, op_metrics.total_op_time_ps());
  // For device, the total_duration for each device is the total duration
  // merged from all GPU streams, which is from 100000 to 130000.
  uint64_t total_duration = tsl::profiler::NanoToPico(
      kKernel3StartNs + kKernel3DurationNs - kKernel1StartNs);
  EXPECT_EQ(std::max(total_duration, total_op_duration),
            op_metrics.total_time_ps());

  // Verifies OpMetricsDb is built correctly.
  const OpMetrics& op_1 = op_metrics.metrics_db().at(0);
  EXPECT_EQ(absl::StrCat(kTfOp1, "/", kKernel1), op_1.name());
  EXPECT_EQ(kTfOp1, op_1.category());
  EXPECT_EQ(2, op_1.occurrences());
  EXPECT_EQ(tsl::profiler::NanoToPico(kKernel1DurationNs) * 2, op_1.time_ps());

  const OpMetrics& op_2 = op_metrics.metrics_db().at(1);
  EXPECT_EQ(absl::StrCat(kTfOp1, "/", kKernel2), op_2.name());
  EXPECT_EQ(kTfOp1, op_2.category());
  EXPECT_EQ(2, op_2.occurrences());
  EXPECT_EQ(tsl::profiler::NanoToPico(kKernel2DurationNs) * 2, op_2.time_ps());

  const OpMetrics& op_3 = op_metrics.metrics_db().at(2);
  EXPECT_EQ(absl::StrCat(kTfOp2, "/", kKernel3), op_3.name());
  EXPECT_EQ(kTfOp2, op_3.category());
  EXPECT_EQ(1, op_3.occurrences());
  EXPECT_EQ(tsl::profiler::NanoToPico(kKernel3DurationNs), op_3.time_ps());

  const OpMetrics& idle = op_metrics.metrics_db().at(3);
  EXPECT_EQ(kIdle, idle.name());
  EXPECT_EQ(kIdle, idle.category());
  // GPU is always busy in this example.
  EXPECT_EQ(tsl::profiler::NanoToPico(0), idle.time_ps());
}

TEST(ConvertXPlaneToOpMetricsDb, TensorCoreDeviceOpMetricsDb) {
  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateTpuXPlane(
      &xspace, /*device_ordinal=*/0, "TPU V4",
      /*peak_tera_flops_per_second=*/0,
      /*peak_hbm_bw_gigabytes_per_second=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  stream1.SetName(tsl::profiler::kTensorFlowOpLineName);
  AddTensorFlowTpuOpEvent("MatMul", "while:MatMul", 0, 10, "MatMul", 34, 2, 1,
                          1, 2.0, &device_plane, &stream1);
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  OpMetricsDb op_metrics = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      *xplane, sparse_core_metrics_map);
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(op_metrics,
              EqualsProto(R"pb(metrics_db {
                                 hlo_module_id: 1
                                 self_time_ps: 10000
                                 flops: 68
                                 flops_v2: 68
                                 model_flops: 68
                                 model_flops_v2: 68
                                 num_cores: 1
                                 occurrences: 2
                                 name: "MatMul"
                                 time_ps: 10000
                                 category: "MatMul"
                                 normalized_time_ps: 20000
                                 provenance: "while:MatMul"
                                 min_time_ps: 10000
                                 core_type: TENSOR_CORE
                               }
                               metrics_db { name: "IDLE" category: "IDLE" }
                               total_time_ps: 10000
                               total_op_time_ps: 10000
                               normalized_total_op_time_ps: 20000
              )pb"));
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, TensorCoreDeviceOpMetricsDbExtractsVddEnergy) {
  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateTpuXPlane(
      &xspace, /*device_ordinal=*/0, "TPU V4",
      /*peak_tera_flops_per_second=*/0,
      /*peak_hbm_bw_gigabytes_per_second=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  stream1.SetName(tsl::profiler::kXlaOpLineName);

  TpuEvent event_data;
  event_data.name = "MatMul";
  event_data.long_name = "while:MatMul";
  event_data.category = "MatMul";
  event_data.start_timestamp_ns = 0;
  event_data.duration_ns = 10;
  event_data.occurrences = 1;
  event_data.program_id = 1;
  event_data.symbol_id = 1;
  event_data.type = TpuEvent::EventType::kHloOp;

  std::vector<std::pair<absl::string_view, double>> stats = {
      {"vdd_energy_j", 42.0}};

  AddXlaTpuEvent<double>(event_data, absl::MakeSpan(stats), &device_plane,
                         &stream1);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;

  OpMetricsDb op_metrics = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      *xplane, sparse_core_metrics_map);

  ASSERT_GE(op_metrics.metrics_db_size(), 1);
  EXPECT_DOUBLE_EQ(op_metrics.metrics_db(0).vdd_energy_j(), 42.0);
}

TEST(ConvertXPlaneToOpMetricsDb,
     TensorCoreDeviceOpMetricsDbSumsEstimatedCustomCallCost) {
  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateTpuXPlane(
      &xspace, /*device_ordinal=*/0, "TPU V4",
      /*peak_tera_flops_per_second=*/0,
      /*peak_hbm_bw_gigabytes_per_second=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  stream1.SetName(tsl::profiler::kXlaOpLineName);

  // The annotated cost is reported per occurrence on the event metadata, and
  // the estimated cost is reported as a per-event total on each event.
  TpuEvent event_data;
  event_data.name = "custom-call.1";
  event_data.long_name = "custom-call.1";
  event_data.category = "custom-call";
  event_data.duration_ns = 10;
  event_data.flops = 1000;
  event_data.occurrences = 1;
  event_data.program_id = 1;
  event_data.symbol_id = 1;
  event_data.type = TpuEvent::EventType::kHloOp;

  const absl::string_view estimated_flops =
      GetStatTypeStr(StatType::kEstimatedFlops);
  const absl::string_view estimated_bytes_accessed =
      GetStatTypeStr(StatType::kEstimatedBytesAccessed);
  event_data.start_timestamp_ns = 0;
  std::vector<std::pair<absl::string_view, int64_t>> stats_1 = {
      {estimated_flops, 300}, {estimated_bytes_accessed, 500}};
  AddXlaTpuEvent<int64_t>(event_data, absl::MakeSpan(stats_1), &device_plane,
                          &stream1);
  event_data.start_timestamp_ns = 20;
  std::vector<std::pair<absl::string_view, int64_t>> stats_2 = {
      {estimated_flops, 200}, {estimated_bytes_accessed, 100}};
  AddXlaTpuEvent<int64_t>(event_data, absl::MakeSpan(stats_2), &device_plane,
                          &stream1);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  OpMetricsDb op_metrics = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      *xplane, sparse_core_metrics_map);

  ASSERT_GE(op_metrics.metrics_db_size(), 1);
  const OpMetrics& op = op_metrics.metrics_db(0);
  EXPECT_EQ(op.name(), "custom-call.1");
  EXPECT_EQ(op.occurrences(), 2);
  // The annotated cost is scaled by occurrences, like any other op.
  EXPECT_EQ(op.flops(), 2000);
  // The estimated cost is summed over events and not scaled by occurrences.
  EXPECT_DOUBLE_EQ(op.estimated_flops(), 500.0);
  EXPECT_DOUBLE_EQ(op.estimated_bytes_accessed(), 600.0);
}

TEST(ConvertXPlaneToOpMetricsDb,
     TensorCoreDeviceOpMetricsDbFindsSparseCoreOffload) {
  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateTpuXPlane(
      &xspace, /*device_ordinal=*/0, "TPU V5",
      /*peak_tera_flops_per_second=*/0,
      /*peak_hbm_bw_gigabytes_per_second=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  stream1.SetName(tsl::profiler::kXlaOpLineName);
  AddXlaTpuEvent<int64_t>(
      TpuEvent{
          .type = TpuEvent::EventType::kHloOp,
          .name = "call-start",
          .category = "async-start",
          .start_timestamp_ns = 0,
          .duration_ns = 10,
          .flops = 20,
          .bytes_accessed = 100,
          .occurrences = 2,
          .self_duration = 5,
          .module_id = 1,
          .program_id = 1,
          .symbol_id = 2,
      },
      {
          {GetStatTypeStr(StatType::kTcOffloadStartId),
           static_cast<int64_t>(0x8F30A352)},
          {GetStatTypeStr(StatType::kOffloadCoreId), static_cast<int64_t>(0)},
      },
      &device_plane, &stream1);
  OpMetricsDb sparse_core_op_metrics =
      google::protobuf::contrib::parse_proto::ParseTextProtoOrDie(R"pb(
        metrics_db {
          hlo_module_id: 1
          self_time_ps: 10000
          flops: 68
          flops_v2: 68
          model_flops: 68
          model_flops_v2: 68
          occurrences: 2
          name: "fusion"
          time_ps: 10000
          category: "async-start"
          normalized_time_ps: 20000
          min_time_ps: 10000
          core_type: SPARSE_CORE
        }
        precision_stats {}
        metrics_db { name: "IDLE" category: "IDLE" }
        total_time_ps: 10000
        total_op_time_ps: 10000
        normalized_total_op_time_ps: 20000
      )pb");
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map = {
          {std::make_pair(0, 0x8F30A352), sparse_core_op_metrics}};
  OpMetricsDb op_metrics = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      *xplane, sparse_core_metrics_map);
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(op_metrics.metrics_db(0).children(),
              EqualsProto(sparse_core_op_metrics));
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, SparseCoreDeviceOpMetricsDb) {
  XSpace xspace;
  XPlane* xplane = tsl::profiler::GetOrCreateTpuXPlane(
      &xspace, /*device_ordinal=*/0, "TPU V5",
      /*peak_tera_flops_per_second=*/0,
      /*peak_hbm_bw_gigabytes_per_second=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder module_line = device_plane.GetOrCreateLine(/*line_id=*/65);
  XLineBuilder op_line = device_plane.GetOrCreateLine(/*line_id=*/66);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);
  // Add XLA Module
  XEventBuilder module_event = AddXlaTpuEvent(
      TpuEvent{
          .type = TpuEvent::EventType::kModule,
          .name = "Main",
          .long_name = "",
          .start_timestamp_ns = 0,
          .duration_ns = 100,
          .flops = 200,
          .bytes_accessed = 1000,
          .occurrences = 1,
          .self_duration = 100,
          .module_id = 1,
          .program_id = 1,
          .symbol_id = 2,
      },
      absl::Span<const std::pair<absl::string_view, uint64_t>>(), &device_plane,
      &module_line);
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kOffloadCoreId)),
                            0);
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kTcOffloadStartId)),
                            123);
  // Add XLA Ops
  AddXlaTpuEvent(
      TpuEvent{
          .type = TpuEvent::EventType::kHloOp,
          .name = "Fusion",
          .category = "XlaFusionOp",
          .start_timestamp_ns = 0,
          .duration_ns = 10,
          .flops = 20,
          .bytes_accessed = 100,
          .occurrences = 2,
          .self_duration = 5,
          .module_id = 1,
          .program_id = 1,
          .symbol_id = 2,
      },
      absl::Span<const std::pair<absl::string_view, int64_t>>(), &device_plane,
      &op_line);
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  ConvertSparseCoreDeviceTraceXPlaneToOpMetricsDb(*xplane,
                                                  sparse_core_metrics_map);
  ASSERT_EQ(sparse_core_metrics_map.size(), 1);
  OpMetricsDb op_metrics = sparse_core_metrics_map.begin()->second;
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(op_metrics, EqualsProto(R"pb(metrics_db {
                                             self_time_ps: 10000
                                             flops: 40
                                             flops_v2: 40
                                             model_flops: 40
                                             model_flops_v2: 40
                                             num_cores: 1
                                             occurrences: 2
                                             name: "Fusion"
                                             time_ps: 10000
                                             category: "XlaFusionOp"
                                             hlo_module_id: 1
                                             min_time_ps: 10000
                                             core_type: SPARSE_CORE
                                           }
                                           metrics_db {
                                             name: "IDLE"
                                             category: "IDLE"
                                             self_time_ps: 90000
                                             time_ps: 90000
                                           }
                                           total_time_ps: 100000
                                           total_op_time_ps: 10000
              )pb"));
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, HostXPlaneWithXlaOps) {
  XPlane xplane;
  XPlaneBuilder plane(&xplane);
  XLineBuilder line = plane.GetOrCreateLine(/*line_id=*/10);
  AddXlaCpuOpEvent("xla_op", "tf_op", 100000, 8000, &plane, &line);
  AddXlaCpuOpEvent("xla_op2", "tf_op2", 110000, 10000, &plane, &line);
  OpMetricsDb op_metrics = ConvertHostThreadsXPlaneToOpMetricsDb(xplane);
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(op_metrics, EqualsProto(R"pb(metrics_db {
                                             self_time_ps: 8000000
                                             occurrences: 1
                                             name: "tf_op"
                                             time_ps: 8000000
                                           }
                                           metrics_db {
                                             self_time_ps: 10000000
                                             occurrences: 1
                                             name: "tf_op2"
                                             time_ps: 10000000
                                           }
                                           metrics_db {
                                             self_time_ps: 2000000
                                             name: "IDLE"
                                             time_ps: 2000000
                                             category: "IDLE"
                                           }
                                           total_time_ps: 20000000
                                           total_op_time_ps: 18000000
                                           precision_stats {}
              )pb"));
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, HostXPlaneWithInputPipelineTracemeOps) {
  XPlane xplane;
  XPlaneBuilder plane(&xplane);
  XLineBuilder line = plane.GetOrCreateLine(/*line_id=*/10);
  tsl::profiler::CreateXEvent(
      &plane, &line, "ShuffleMapDataset", /*offset_ps=*/100000000,
      /*duration_ps=*/10000000,
      {{StatType::kInputPipelineStageId, 1},
       {StatType::kInputPipelineStageCategory, "preprocessing"}});
  tsl::profiler::CreateXEvent(
      &plane, &line, "MapMapDataset", /*offset_ps=*/100000000,
      /*duration_ps=*/8000000,
      {{StatType::kInputPipelineStageId, 2},
       {StatType::kInputPipelineStageCategory, "preprocessing"}});
  tsl::profiler::CreateXEvent(
      &plane, &line, "ShuffleMapDataset", /*offset_ps=*/120000000,
      /*duration_ps=*/10000000,
      {{StatType::kInputPipelineStageId, 3},
       {StatType::kInputPipelineStageCategory, "preprocessing"}});
  tsl::profiler::CreateXEvent(
      &plane, &line, "MapMapDataset", /*offset_ps=*/120000000,
      /*duration_ps=*/8000000,
      {{StatType::kInputPipelineStageId, 4},
       {StatType::kInputPipelineStageCategory, "preprocessing"}});

  OpMetricsDb op_metrics = ConvertHostThreadsXPlaneToOpMetricsDb(xplane);
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(op_metrics, IgnoringRepeatedFieldOrdering(
                              EqualsProto(R"pb(metrics_db {
                                                 self_time_ps: 2000000
                                                 occurrences: 1
                                                 name: "ShuffleMapDataset"
                                                 category: "preprocessing"
                                                 hlo_module_id: 1
                                                 time_ps: 10000000
                                               }
                                               metrics_db {
                                                 self_time_ps: 8000000
                                                 occurrences: 1
                                                 name: "MapMapDataset"
                                                 category: "preprocessing"
                                                 hlo_module_id: 2
                                                 time_ps: 8000000
                                               }
                                               metrics_db {
                                                 self_time_ps: 2000000
                                                 occurrences: 1
                                                 name: "ShuffleMapDataset"
                                                 category: "preprocessing"
                                                 hlo_module_id: 3
                                                 time_ps: 10000000
                                               }
                                               metrics_db {
                                                 self_time_ps: 8000000
                                                 occurrences: 1
                                                 name: "MapMapDataset"
                                                 category: "preprocessing"
                                                 hlo_module_id: 4
                                                 time_ps: 8000000
                                               }
                                               metrics_db {
                                                 self_time_ps: 10000000
                                                 name: "IDLE"
                                                 time_ps: 10000000
                                                 category: "IDLE"
                                               }
                                               total_time_ps: 30000000
                                               total_op_time_ps: 20000000
                                               precision_stats {}
                              )pb")));
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, DeviceOpMetricsDbWithNullPerformanceInfo) {
  std::string hlo_string = R"(
    HloModule TestModule

    fused_computation {
      param_0 = f32[3,3]{1,0} parameter(0)
      param_1 = f32[1,1]{1,0} parameter(1)
      convolution.1 = f32[3,3]{1,0} convolution(param_0, param_1), dim_labels=bf_oi->bf
      param_2 = f32[3,3]{1,0} parameter(2)
      ROOT add.1 = f32[3,3]{1,0} add(convolution.1, param_2)
    }

    ENTRY test {
      input0 = f32[3,3]{1,0} parameter(0)
      filter = f32[1,1]{1,0} parameter(1)
      input1 = f32[3,3]{1,0} parameter(2)
      ROOT fusion.1 = f32[3,3]{1,0} fusion(input0, filter, input1), kind=kCustom, calls=fused_computation
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       xla::ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleMap hlo_module_map;
  hlo_module_map.try_emplace(
      /*program_id=*/1,
      HloModuleWrapper(std::move(hlo_module), /*cost_analysis=*/nullptr));
  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  tsl::profiler::CreateXEvent(
      &device_plane, &stream1, "Add", /*offset_ps=*/100,
      /*duration_ps=*/10,
      {{StatType::kHloOp, "xla::op::add.1"}, {StatType::kProgramId, 1}});

  OpMetricsDb op_metrics =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);

  EXPECT_EQ(2, op_metrics.metrics_db_size());
  OpMetrics op = op_metrics.metrics_db().at(0);
  EXPECT_EQ(op.name(), "add.1");
  EXPECT_EQ(op.occurrences(), 1);
  EXPECT_EQ(op.time_ps(), 10);
  EXPECT_EQ(op.flops(), 0);
  EXPECT_EQ(op.flops_v2(), 0);
  OpMetrics idle = op_metrics.metrics_db().at(1);
  EXPECT_EQ(idle.name(), "IDLE");
  EXPECT_EQ(idle.category(), "IDLE");
}

TEST(ConvertXPlaneToOpMetricsDb, DeviceOpMetricsDbWithSourceInfo) {
  std::string hlo_string = R"(
    HloModule TestModule

    ENTRY test {
      input0 = f32[3,3]{1,0} parameter(0)
      input1 = f32[3,3]{1,0} parameter(1)
      ROOT add.1 = f32[3,3]{1,0} add(input0, input1), metadata={op_type="Add" op_name="add" source_file="models/mnist.py" source_line=42}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       xla::ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleMap hlo_module_map;
  hlo_module_map.try_emplace(
      /*program_id=*/1,
      HloModuleWrapper(std::move(hlo_module), /*cost_analysis=*/nullptr));
  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  tsl::profiler::CreateXEvent(
      &device_plane, &stream1, "Add", /*offset_ps=*/100,
      /*duration_ps=*/10,
      {{StatType::kHloOp, "xla::op::add.1"}, {StatType::kProgramId, 1}});

  OpMetricsDb op_metrics =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);

#if defined(PLATFORM_GOOGLE)
  using ::testing::_;
  using ::testing::ElementsAre;
  using ::testing::proto::Partially;
  EXPECT_THAT(
      op_metrics.metrics_db(),
      ElementsAre(
          Partially(EqualsProto(R"pb(
            name: "add.1"
            occurrences: 1
            time_ps: 10
            source_info { file_name: "models/mnist.py" line_number: 42 })pb")),
          _));
#else
  ASSERT_EQ(2, op_metrics.metrics_db_size());
  OpMetrics op = op_metrics.metrics_db().at(0);
  EXPECT_EQ(op.name(), "add.1");
  EXPECT_EQ(op.occurrences(), 1);
  EXPECT_EQ(op.time_ps(), 10);

  // Verify source info is populated.
  EXPECT_EQ(op.source_info().file_name(), "models/mnist.py");
  EXPECT_EQ(op.source_info().line_number(), 42);
#endif
}

TEST(ConvertXPlaneToOpMetricsDb, DeviceOpMetricsDbWithPerformanceInfo) {
  std::string hlo_string = R"(
    HloModule TestModule

    ENTRY test {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT custom-call.1 = (f32[100,100]{1,0}) custom-call(p0),
      custom_call_target="triton_kernel_call_ffi",
      backend_config="{cost_estimate_json = \"{\\\"flops\\\": 1000, \\\"bytes_accessed\\\": 2000}\"}"
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       xla::ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleMap hlo_module_map;
  auto cost_analysis = tensorflow::profiler::CreateXprofGpuCostAnalysis();
  hlo_module_map.try_emplace(
      /*program_id=*/1,
      HloModuleWrapper(std::move(hlo_module), std::move(cost_analysis)));

  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);

  // Create two contiguous events for the same XLA op.
  tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                              /*offset_ps=*/100,
                              /*duration_ps=*/10,
                              {{StatType::kHloOp, "xla::op::custom-call.1"},
                               {StatType::kProgramId, 1}});
  tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                              /*offset_ps=*/110,
                              /*duration_ps=*/15,
                              {{StatType::kHloOp, "xla::op::custom-call.1"},
                               {StatType::kProgramId, 1}});

  OpMetricsDb op_metrics =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);

  // We expect 2 metrics: the custom-call op, and IDLE.
  ASSERT_EQ(2, op_metrics.metrics_db_size());

  OpMetrics op = op_metrics.metrics_db().at(0);
  EXPECT_EQ(op.name(), "custom-call.1");
  EXPECT_EQ(op.occurrences(), 2);
  EXPECT_EQ(op.time_ps(), 25);  // 10 + 15

  // Costs should be scaled by occurrences (2).
  EXPECT_EQ(op.flops(), 2000);  // 1000 * 2
  EXPECT_EQ(op.flops_v2(), 2000.0);
  EXPECT_EQ(op.bytes_accessed(), 4000);  // 2000 * 2

  OpMetrics idle = op_metrics.metrics_db().at(1);
  EXPECT_EQ(idle.name(), "IDLE");
}

TEST(ConvertXPlaneToOpMetricsDb,
     EmptyTensorCorePlaneDoesNotUnderflowTotalTime) {
  XPlane xplane;
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  OpMetricsDb op_metrics = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      xplane, sparse_core_metrics_map);
  EXPECT_EQ(op_metrics.total_time_ps(), 0);
}

TEST(ConvertXPlaneToOpMetricsDb,
     OverlappingChildrenDoNotUnderflowTensorCoreSelfTime) {
  XPlane xplane;
  XPlaneBuilder plane(&xplane);
  XLineBuilder line = plane.GetOrCreateLine(0);
  line.SetName(tsl::profiler::kXlaOpLineName);
  auto* program_id_meta = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kProgramId));
  auto* symbol_id_meta = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kSymbolId));
  auto add_op_event = [&](absl::string_view name, int64_t offset_ps,
                          int64_t duration_ps, uint64_t symbol_id) {
    XEventMetadata* meta = plane.GetOrCreateEventMetadata(name);
    auto* prog_stat = meta->add_stats();
    prog_stat->set_metadata_id(program_id_meta->id());
    prog_stat->set_uint64_value(1);
    auto* sym_stat = meta->add_stats();
    sym_stat->set_metadata_id(symbol_id_meta->id());
    sym_stat->set_uint64_value(symbol_id);
    XEventBuilder event = line.AddEvent(*meta);
    event.SetOffsetPs(offset_ps);
    event.SetDurationPs(duration_ps);
  };
  add_op_event("parent", /*offset_ps=*/0, /*duration_ps=*/100, /*symbol_id=*/1);
  add_op_event("child_a", /*offset_ps=*/0, /*duration_ps=*/80, /*symbol_id=*/2);
  add_op_event("child_b", /*offset_ps=*/20, /*duration_ps=*/80,
               /*symbol_id=*/3);
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  OpMetricsDb db = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
      xplane, sparse_core_metrics_map);
  bool found_parent = false;
  for (const OpMetrics& op : db.metrics_db()) {
    if (op.name() == "parent") {
      found_parent = true;
      EXPECT_EQ(op.self_time_ps(), 0);
      EXPECT_EQ(op.time_ps(), 100);
    }
  }
  EXPECT_TRUE(found_parent);
}

TEST(ConvertXPlaneToOpMetricsDb,
     OverlappingChildrenDoNotUnderflowSparseCoreSelfTime) {
  XSpace xspace;
  XPlane* xplane = xspace.add_planes();
  XPlaneBuilder device_plane(xplane);
  XLineBuilder module_line = device_plane.GetOrCreateLine(0);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);
  XLineBuilder op_line = device_plane.GetOrCreateLine(1);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  XEventBuilder module_event = AddXlaTpuEvent(
      TpuEvent{
          .type = TpuEvent::EventType::kModule,
          .name = "Main",
          .start_timestamp_ns = 1000,
          .duration_ns = 500,
          .occurrences = 1,
          .self_duration = 500,
          .module_id = 1,
          .program_id = 1,
          .symbol_id = 10,
      },
      absl::Span<const std::pair<absl::string_view, uint64_t>>(), &device_plane,
      &module_line);
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kDeviceOffsetPs)),
                            int64_t{1000000});
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kDeviceDurationPs)),
                            int64_t{500000});
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kOffloadCoreId)),
                            0);
  module_event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kTcOffloadStartId)),
                            123);

  auto add_sc_op = [&](absl::string_view name, int64_t start_ns,
                       int64_t duration_ns, int64_t symbol_id) {
    XEventBuilder ev = AddXlaTpuEvent(
        TpuEvent{
            .type = TpuEvent::EventType::kHloOp,
            .name = name,
            .category = "XlaFusionOp",
            .start_timestamp_ns = start_ns,
            .duration_ns = duration_ns,
            .occurrences = 1,
            .self_duration = duration_ns,
            .module_id = 1,
            .program_id = 1,
            .symbol_id = symbol_id,
        },
        absl::Span<const std::pair<absl::string_view, int64_t>>(),
        &device_plane, &op_line);
    ev.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                        GetStatTypeStr(StatType::kDeviceOffsetPs)),
                    start_ns * 1000);
    ev.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                        GetStatTypeStr(StatType::kDeviceDurationPs)),
                    duration_ns * 1000);
  };
  add_sc_op("sc_parent", /*start_ns=*/1000, /*duration_ns=*/100,
            /*symbol_id=*/1);
  add_sc_op("sc_child_a", /*start_ns=*/1000, /*duration_ns=*/80,
            /*symbol_id=*/2);
  add_sc_op("sc_child_b", /*start_ns=*/1020, /*duration_ns=*/80,
            /*symbol_id=*/3);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
      sparse_core_metrics_map;
  ConvertSparseCoreDeviceTraceXPlaneToOpMetricsDb(*xplane,
                                                  sparse_core_metrics_map);
  ASSERT_EQ(sparse_core_metrics_map.size(), 1);
  const OpMetricsDb& db = sparse_core_metrics_map.begin()->second;
  bool found_parent = false;
  for (const OpMetrics& op : db.metrics_db()) {
    if (op.name() == "sc_parent") {
      found_parent = true;
      EXPECT_EQ(op.self_time_ps(), 0);
      EXPECT_EQ(op.time_ps(), 100000);
    }
  }
  EXPECT_TRUE(found_parent);
}

constexpr absl::string_view kOpaqueCustomCallHlo = R"(
  HloModule TestModule

  ENTRY test {
    p0 = f32[100,100]{1,0} parameter(0)
    ROOT custom-call.1 = (f32[100,100]{1,0}) custom-call(p0),
    custom_call_target="triton_kernel_call_ffi"
  }
)";

constexpr absl::string_view kCostEstimatedCustomCallHlo = R"(
  HloModule TestModule

  ENTRY test {
    p0 = f32[100,100]{1,0} parameter(0)
    ROOT custom-call.1 = (f32[100,100]{1,0}) custom-call(p0),
    custom_call_target="triton_kernel_call_ffi",
    backend_config="{cost_estimate_json = \"{\\\"flops\\\": 1000, \\\"bytes_accessed\\\": 2000}\"}"
  }
)";

absl::StatusOr<HloModuleMap> MakeGpuHloModuleMap(
    absl::Span<const std::pair<uint64_t, absl::string_view>> modules) {
  HloModuleMap hlo_module_map;
  for (const auto& [program_id, hlo_string] : modules) {
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
        xla::ParseAndReturnUnverifiedModule(hlo_string);
    if (!hlo_module.ok()) return hlo_module.status();
    hlo_module_map.try_emplace(
        program_id,
        HloModuleWrapper(std::move(*hlo_module),
                         tensorflow::profiler::CreateXprofGpuCostAnalysis()));
  }
  return hlo_module_map;
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuGroupIdZeroCoalescesAndStaysSeparateFromUngrouped) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));

  // Ungrouped events must flush individually so each preserves its own flops
  // (100 + 200 + 500 + 700 = 1500) while staying separate from group_id=0.
  {
    XSpace xspace;
    XPlane* xplane =
        tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
    XPlaneBuilder device_plane(xplane);
    XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);

    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/100, /*duration_ps=*/10,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kFlops, int64_t{100}}});
    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/110, /*duration_ps=*/15,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kFlops, int64_t{200}}});
    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/125, /*duration_ps=*/20,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kGroupId, int64_t{0}},
                                 {StatType::kFlops, int64_t{500}}});
    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/145, /*duration_ps=*/25,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kFlops, int64_t{700}}});

    OpMetricsDb db =
        ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
    bool found_op = false;
    for (const OpMetrics& op : db.metrics_db()) {
      if (op.name() == "custom-call.1") {
        found_op = true;
        EXPECT_EQ(op.occurrences(), 4);
        EXPECT_EQ(op.time_ps(), 70);
        EXPECT_EQ(op.flops(), 1500);
      }
    }
    EXPECT_TRUE(found_op);
  }

  // Consecutive group_id=0 events coalesce into a single EnterOp batch.
  {
    XSpace xspace;
    XPlane* xplane =
        tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
    XPlaneBuilder device_plane(xplane);
    XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);

    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/100, /*duration_ps=*/10,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kGroupId, int64_t{0}},
                                 {StatType::kFlops, int64_t{100}}});
    tsl::profiler::CreateXEvent(&device_plane, &stream1, "custom-call.1",
                                /*offset_ps=*/110, /*duration_ps=*/15,
                                {{StatType::kHloOp, "xla::op::custom-call.1"},
                                 {StatType::kProgramId, 1},
                                 {StatType::kGroupId, int64_t{0}},
                                 {StatType::kFlops, int64_t{200}}});

    OpMetricsDb db =
        ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
    bool found_op = false;
    for (const OpMetrics& op : db.metrics_db()) {
      if (op.name() == "custom-call.1") {
        found_op = true;
        EXPECT_EQ(op.occurrences(), 1);
        EXPECT_EQ(op.time_ps(), 25);
        // Consecutive group_id=0 sub-events coalesce into a single execution
        // occurrence whose op-level FLOPs is taken from the event stat (200).
        EXPECT_EQ(op.flops(), 200);
      }
    }
    EXPECT_TRUE(found_op);
  }
}

struct GpuHloEventOptions {
  absl::string_view event_name = "custom-call.1";
  int64_t offset_ps = 0;
  int64_t duration_ps = 0;
  std::optional<absl::string_view> hlo_op = "xla::op::custom-call.1";
  std::optional<uint64_t> program_id = 1;
  std::optional<int64_t> group_id;
  std::optional<int64_t> scope_range_id;
  std::optional<int64_t> flops;
  std::optional<int64_t> bytes_accessed;
  std::optional<double> vdd_energy_j;
};

XEventBuilder AddGpuHloEvent(XPlaneBuilder& device_plane, XLineBuilder& stream,
                             const GpuHloEventOptions& options) {
  XEventBuilder event = stream.AddEvent(
      *device_plane.GetOrCreateEventMetadata(options.event_name));
  event.SetOffsetPs(options.offset_ps);
  event.SetDurationPs(options.duration_ps);
  auto add_stat = [&](absl::string_view name, const auto& value) {
    if (value.has_value()) {
      event.AddStatValue(*device_plane.GetOrCreateStatMetadata(name), *value);
    }
  };
  add_stat(GetStatTypeStr(StatType::kHloOp), options.hlo_op);
  add_stat(GetStatTypeStr(StatType::kProgramId), options.program_id);
  add_stat(GetStatTypeStr(StatType::kGroupId), options.group_id);
  add_stat(GetStatTypeStr(StatType::kScopeRangeId), options.scope_range_id);
  add_stat(GetStatTypeStr(StatType::kFlops), options.flops);
  add_stat(GetStatTypeStr(StatType::kBytesAccessed), options.bytes_accessed);
  add_stat("vdd_energy_j", options.vdd_energy_j);
  return event;
}

OpMetricsDb ConvertSingleGpuStream(
    const HloModuleMap& hlo_module_map,
    absl::Span<const GpuHloEventOptions> events) {
  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream = device_plane.GetOrCreateLine(/*line_id=*/10);
  for (const GpuHloEventOptions& event : events) {
    AddGpuHloEvent(device_plane, stream, event);
  }
  return ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
}

const OpMetrics* FindOpMetrics(const OpMetricsDb& db, uint64_t hlo_module_id,
                               absl::string_view name) {
  for (const OpMetrics& op : db.metrics_db()) {
    if (op.hlo_module_id() == hlo_module_id && op.name() == name) {
      return &op;
    }
  }
  return nullptr;
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuUngroupedMultiKernelHloCoalescesByScopeRangeId) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kCostEstimatedCustomCallHlo}}));
  OpMetricsDb db =
      ConvertSingleGpuStream(hlo_module_map, {
                                                 {.event_name = "Memset 3",
                                                  .offset_ps = 100,
                                                  .duration_ps = 10,
                                                  .scope_range_id = 500},
                                                 {.event_name = "pad_kernel",
                                                  .offset_ps = 110,
                                                  .duration_ps = 20,
                                                  .scope_range_id = 500},
                                                 {.event_name = "conv_kernel",
                                                  .offset_ps = 130,
                                                  .duration_ps = 30,
                                                  .scope_range_id = 500},
                                                 {.event_name = "Memset 3",
                                                  .offset_ps = 200,
                                                  .duration_ps = 15,
                                                  .scope_range_id = 502},
                                                 {.event_name = "conv_kernel",
                                                  .offset_ps = 215,
                                                  .duration_ps = 25,
                                                  .scope_range_id = 502},
                                             });
  const OpMetrics* op = FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 2);
  EXPECT_EQ(op->time_ps(), 100);
  EXPECT_EQ(op->flops(), 2000);
  EXPECT_EQ(op->flops_v2(), 2000.0);
  EXPECT_EQ(op->bytes_accessed(), 4000);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuGroupedMultiKernelHloCoalescesByScopeRangeId) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kCostEstimatedCustomCallHlo}}));
  OpMetricsDb db =
      ConvertSingleGpuStream(hlo_module_map, {
                                                 {.event_name = "Memset 3",
                                                  .offset_ps = 100,
                                                  .duration_ps = 10,
                                                  .group_id = 0,
                                                  .scope_range_id = 700},
                                                 {.event_name = "conv_kernel",
                                                  .offset_ps = 110,
                                                  .duration_ps = 20,
                                                  .group_id = 0,
                                                  .scope_range_id = 700},
                                             });
  const OpMetrics* op = FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 1);
  EXPECT_EQ(op->time_ps(), 30);
  EXPECT_EQ(op->flops(), 1000);
  EXPECT_EQ(op->bytes_accessed(), 2000);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuMismatchedGroupOrScopeSplitsConsecutiveOps) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));
  OpMetricsDb db = ConvertSingleGpuStream(hlo_module_map,
                                          {
                                              {.offset_ps = 100,
                                               .duration_ps = 10,
                                               .group_id = std::nullopt,
                                               .scope_range_id = 700,
                                               .flops = 100},
                                              {.offset_ps = 110,
                                               .duration_ps = 20,
                                               .group_id = 0,
                                               .scope_range_id = 700,
                                               .flops = 200},
                                              {.offset_ps = 130,
                                               .duration_ps = 30,
                                               .group_id = 0,
                                               .scope_range_id = 702,
                                               .flops = 300},
                                              {.offset_ps = 160,
                                               .duration_ps = 40,
                                               .group_id = 1,
                                               .scope_range_id = 702,
                                               .flops = 400},
                                              {.offset_ps = 200,
                                               .duration_ps = 50,
                                               .group_id = 1,
                                               .scope_range_id = std::nullopt,
                                               .flops = 500},
                                          });
  const OpMetrics* op = FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 5);
  EXPECT_EQ(op->time_ps(), 150);
  EXPECT_EQ(op->flops(), 1500);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuCoalescedSubEventsPreserveEventStatFlopsAndSumEnergy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));
  OpMetricsDb db = ConvertSingleGpuStream(
      hlo_module_map, {
                          // First execution: leading stat-less memset, compute
                          // kernel with op-level cost stats, trailing
                          // explicit-zero auxiliary kernel, and trailing
                          // negative sentinel stats that must be ignored.
                          {.event_name = "Memset 3",
                           .offset_ps = 100,
                           .duration_ps = 5,
                           .scope_range_id = 900,
                           .vdd_energy_j = 0.25},
                          {.event_name = "kernel",
                           .offset_ps = 105,
                           .duration_ps = 15,
                           .scope_range_id = 900,
                           .flops = 500,
                           .bytes_accessed = 800,
                           .vdd_energy_j = 0.50},
                          {.event_name = "epilogue_copy",
                           .offset_ps = 120,
                           .duration_ps = 4,
                           .scope_range_id = 900,
                           .flops = 0,
                           .bytes_accessed = 0,
                           .vdd_energy_j = 0.25},
                          {.event_name = "epilogue_sentinel",
                           .offset_ps = 124,
                           .duration_ps = 2,
                           .scope_range_id = 900,
                           .flops = -1,
                           .bytes_accessed = -1},
                          {.event_name = "epilogue_smaller_cost",
                           .offset_ps = 126,
                           .duration_ps = 3,
                           .scope_range_id = 900,
                           .flops = 200,
                           .bytes_accessed = 300},
                          // Second execution: stat-bearing kernel followed by
                          // trailing stat-less event.
                          {.event_name = "kernel",
                           .offset_ps = 130,
                           .duration_ps = 10,
                           .scope_range_id = 902,
                           .flops = 500,
                           .bytes_accessed = 800,
                           .vdd_energy_j = 0.35},
                          {.event_name = "epilogue_memset",
                           .offset_ps = 140,
                           .duration_ps = 6,
                           .scope_range_id = 902,
                           .vdd_energy_j = 0.15},
                      });
  const OpMetrics* op = FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 2);
  EXPECT_EQ(op->time_ps(), 45);
  EXPECT_EQ(op->flops(), 1000);
  EXPECT_EQ(op->bytes_accessed(), 1600);
  EXPECT_NEAR(op->vdd_energy_j(), 1.5, 1e-6);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuSameNameOpsAcrossDistinctModulesStaySeparate) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo},
                                            {2, kOpaqueCustomCallHlo}}));
  OpMetricsDb db =
      ConvertSingleGpuStream(hlo_module_map, {
                                                 {.offset_ps = 100,
                                                  .duration_ps = 10,
                                                  .program_id = 1,
                                                  .group_id = 0,
                                                  .flops = 100},
                                                 {.offset_ps = 110,
                                                  .duration_ps = 20,
                                                  .program_id = 2,
                                                  .group_id = 0,
                                                  .flops = 200},
                                             });
  const OpMetrics* op1 =
      FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  const OpMetrics* op2 =
      FindOpMetrics(db, /*hlo_module_id=*/2, "custom-call.1");
  ASSERT_NE(op1, nullptr);
  ASSERT_NE(op2, nullptr);
  EXPECT_EQ(op1->occurrences(), 1);
  EXPECT_EQ(op1->time_ps(), 10);
  EXPECT_EQ(op1->flops(), 100);
  EXPECT_EQ(op2->occurrences(), 1);
  EXPECT_EQ(op2->time_ps(), 20);
  EXPECT_EQ(op2->flops(), 200);
}

TEST(ConvertXPlaneToOpMetricsDb, GpuEventStatUint64AndNonIntegerHandling) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));
  constexpr uint64_t kMaxInt64 =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  constexpr uint64_t kMaxUint64 = std::numeric_limits<uint64_t>::max();
  const absl::string_view flops_key = GetStatTypeStr(StatType::kFlops);
  const absl::string_view bytes_key = GetStatTypeStr(StatType::kBytesAccessed);

  auto add_cost_event = [&](XPlaneBuilder& plane, XLineBuilder& stream,
                            int64_t offset_ps,
                            std::optional<int64_t> scope_range_id,
                            const auto& flops, const auto& bytes) {
    XEventBuilder event = AddGpuHloEvent(plane, stream,
                                         {.offset_ps = offset_ps,
                                          .duration_ps = 10,
                                          .scope_range_id = scope_range_id});
    event.AddStatValue(*plane.GetOrCreateStatMetadata(flops_key), flops);
    event.AddStatValue(*plane.GetOrCreateStatMetadata(bytes_key), bytes);
  };
  auto convert_single = [&](const auto& value) -> std::optional<OpMetrics> {
    XSpace xspace;
    XPlane* xplane =
        tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
    XPlaneBuilder device_plane(xplane);
    XLineBuilder stream = device_plane.GetOrCreateLine(/*line_id=*/10);
    add_cost_event(device_plane, stream, /*offset_ps=*/100, std::nullopt, value,
                   value);
    OpMetricsDb db =
        ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
    const OpMetrics* op =
        FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
    return op != nullptr ? std::optional<OpMetrics>(*op) : std::nullopt;
  };

  // Zero, UINT64_MAX sentinel, and non-integer stats must not override valid
  // positive uint64_t stats within a coalesced execution.
  XSpace coalesced_space;
  XPlane* coalesced_plane = tsl::profiler::GetOrCreateGpuXPlane(
      &coalesced_space, /*device_ordinal=*/0);
  XPlaneBuilder plane_builder(coalesced_plane);
  XLineBuilder stream = plane_builder.GetOrCreateLine(/*line_id=*/10);
  add_cost_event(plane_builder, stream, 100, 100, uint64_t{500}, uint64_t{800});
  add_cost_event(plane_builder, stream, 110, 100, uint64_t{0}, uint64_t{0});
  add_cost_event(plane_builder, stream, 120, 100, kMaxUint64, kMaxUint64);
  add_cost_event(plane_builder, stream, 130, 100, 9999.0, 9999.0);
  add_cost_event(plane_builder, stream, 140, 100, absl::string_view("9999"),
                 absl::string_view("9999"));
  OpMetricsDb coalesced_db =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*coalesced_plane, hlo_module_map);
  const OpMetrics* coalesced_op =
      FindOpMetrics(coalesced_db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(coalesced_op, nullptr);
  EXPECT_EQ(coalesced_op->occurrences(), 1);
  EXPECT_EQ(coalesced_op->flops(), 500);
  EXPECT_EQ(coalesced_op->bytes_accessed(), 800);

  std::optional<OpMetrics> zero_op = convert_single(uint64_t{0});
  ASSERT_TRUE(zero_op.has_value());
  EXPECT_EQ(zero_op->flops(), 0);
  EXPECT_EQ(zero_op->bytes_accessed(), 0);

  std::optional<OpMetrics> max_int64_op = convert_single(kMaxInt64);
  ASSERT_TRUE(max_int64_op.has_value());
  EXPECT_EQ(max_int64_op->flops(), kMaxInt64);
  EXPECT_EQ(max_int64_op->bytes_accessed(), kMaxInt64);

  std::optional<OpMetrics> overflow_op = convert_single(kMaxInt64 + 1);
  ASSERT_TRUE(overflow_op.has_value());
  EXPECT_EQ(overflow_op->flops(), 0);
  EXPECT_EQ(overflow_op->bytes_accessed(), 0);

  std::optional<OpMetrics> max_uint64_op = convert_single(kMaxUint64);
  ASSERT_TRUE(max_uint64_op.has_value());
  EXPECT_EQ(max_uint64_op->flops(), 0);
  EXPECT_EQ(max_uint64_op->bytes_accessed(), 0);

  std::optional<OpMetrics> double_op = convert_single(9999.0);
  ASSERT_TRUE(double_op.has_value());
  EXPECT_EQ(double_op->flops(), 0);
  EXPECT_EQ(double_op->bytes_accessed(), 0);

  std::optional<OpMetrics> string_op =
      convert_single(absl::string_view("9999"));
  ASSERT_TRUE(string_op.has_value());
  EXPECT_EQ(string_op->flops(), 0);
  EXPECT_EQ(string_op->bytes_accessed(), 0);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuInterveningNonXlaAndUnmappedXlaFlushPendingOp) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));
  OpMetricsDb non_xla_db =
      ConvertSingleGpuStream(hlo_module_map, {
                                                 {.offset_ps = 100,
                                                  .duration_ps = 10,
                                                  .scope_range_id = 800,
                                                  .flops = 100},
                                                 {.event_name = "MemcpyH2D",
                                                  .offset_ps = 110,
                                                  .duration_ps = 5,
                                                  .hlo_op = std::nullopt,
                                                  .program_id = std::nullopt},
                                                 {.offset_ps = 115,
                                                  .duration_ps = 20,
                                                  .scope_range_id = 800,
                                                  .flops = 200},
                                             });
  const OpMetrics* non_xla_op =
      FindOpMetrics(non_xla_db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(non_xla_op, nullptr);
  EXPECT_EQ(non_xla_op->occurrences(), 2);
  EXPECT_EQ(non_xla_op->time_ps(), 30);
  EXPECT_EQ(non_xla_op->flops(), 300);

  OpMetricsDb unmapped_db = ConvertSingleGpuStream(
      hlo_module_map,
      {
          {.offset_ps = 100, .duration_ps = 10, .group_id = 0, .flops = 100},
          {.event_name = "unmapped.1",
           .offset_ps = 110,
           .duration_ps = 5,
           .hlo_op = "unmapped.1",
           .program_id = std::nullopt},
          {.offset_ps = 115, .duration_ps = 20, .group_id = 0, .flops = 200},
      });
  const OpMetrics* unmapped_op =
      FindOpMetrics(unmapped_db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(unmapped_op, nullptr);
  EXPECT_EQ(unmapped_op->occurrences(), 2);
  EXPECT_EQ(unmapped_op->time_ps(), 30);
  EXPECT_EQ(unmapped_op->flops(), 300);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuConsecutiveIdenticalOpsOnSeparateStreamsDoNotCoalesce) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));
  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(/*line_id=*/10);
  XLineBuilder stream2 = device_plane.GetOrCreateLine(/*line_id=*/11);
  AddGpuHloEvent(device_plane, stream1,
                 {.offset_ps = 100,
                  .duration_ps = 10,
                  .group_id = 0,
                  .scope_range_id = 500,
                  .flops = 100});
  AddGpuHloEvent(device_plane, stream2,
                 {.offset_ps = 110,
                  .duration_ps = 20,
                  .group_id = 0,
                  .scope_range_id = 500,
                  .flops = 200});

  OpMetricsDb db =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
  const OpMetrics* op = FindOpMetrics(db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 2);
  EXPECT_EQ(op->time_ps(), 30);
  EXPECT_EQ(op->flops(), 300);
}

TEST(ConvertXPlaneToOpMetricsDb,
     GpuNegativeDurationClampsToZeroForXlaAndTfOps) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));

  // Coalesced XLA sub-event with negative duration clamps to 0 instead of
  // wrapping to ~UINT64_MAX.
  OpMetricsDb coalesced_db =
      ConvertSingleGpuStream(hlo_module_map, {
                                                 {.offset_ps = 100,
                                                  .duration_ps = -10,
                                                  .scope_range_id = 500,
                                                  .flops = 100},
                                                 {.offset_ps = 110,
                                                  .duration_ps = 25,
                                                  .scope_range_id = 500,
                                                  .flops = 100},
                                             });
  const OpMetrics* coalesced_op =
      FindOpMetrics(coalesced_db, /*hlo_module_id=*/1, "custom-call.1");
  ASSERT_NE(coalesced_op, nullptr);
  EXPECT_EQ(coalesced_op->occurrences(), 1);
  EXPECT_EQ(coalesced_op->time_ps(), 25);
  EXPECT_EQ(coalesced_db.total_op_time_ps(), 25);
  EXPECT_EQ(coalesced_db.total_time_ps(), 35);

  // Single XLA op and TF op with negative durations clamp to 0 without
  // underflowing total_time_ps.
  XSpace xspace;
  XPlane* xplane =
      tsl::profiler::GetOrCreateGpuXPlane(&xspace, /*device_ordinal=*/0);
  XPlaneBuilder device_plane(xplane);
  XLineBuilder stream = device_plane.GetOrCreateLine(/*line_id=*/10);
  AddGpuHloEvent(device_plane, stream,
                 {.offset_ps = 100, .duration_ps = -10, .flops = 50});
  XEventBuilder tf_event = AddGpuHloEvent(device_plane, stream,
                                          {.event_name = "tf_kernel",
                                           .offset_ps = 100,
                                           .duration_ps = -5,
                                           .hlo_op = std::nullopt,
                                           .program_id = std::nullopt});
  tf_event.AddStatValue(
      *device_plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
      "TfOpName:TfOpType");
  OpMetricsDb neg_db =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane, hlo_module_map);
  const OpMetrics* xla_op =
      FindOpMetrics(neg_db, /*hlo_module_id=*/1, "custom-call.1");
  const OpMetrics* tf_op =
      FindOpMetrics(neg_db, /*hlo_module_id=*/0, "TfOpName/tf_kernel");
  ASSERT_NE(xla_op, nullptr);
  ASSERT_NE(tf_op, nullptr);
  EXPECT_EQ(xla_op->time_ps(), 0);
  EXPECT_EQ(tf_op->time_ps(), 0);
  EXPECT_EQ(neg_db.total_op_time_ps(), 0);
  EXPECT_EQ(neg_db.total_time_ps(), 0);
}

TEST(ConvertXPlaneToOpMetricsDb, GpuEmptyPlaneAndNegativeOffsetTotalTime) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeGpuHloModuleMap({{1, kOpaqueCustomCallHlo}}));

  // Empty GPU plane yields zero total_time_ps and zero idle time.
  XSpace empty_space;
  XPlane* empty_plane =
      tsl::profiler::GetOrCreateGpuXPlane(&empty_space, /*device_ordinal=*/0);
  OpMetricsDb empty_db =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*empty_plane, hlo_module_map);
  EXPECT_EQ(empty_db.total_op_time_ps(), 0);
  EXPECT_EQ(empty_db.total_time_ps(), 0);
  const OpMetrics* empty_idle = FindOpMetrics(empty_db, 0, kIdle);
  ASSERT_NE(empty_idle, nullptr);
  EXPECT_EQ(empty_idle->time_ps(), 0);

  // Events with negative offsets ending at 0 preserve the 30 ps idle gap.
  OpMetricsDb zero_end_db = ConvertSingleGpuStream(
      hlo_module_map,
      {
          {.offset_ps = -100, .duration_ps = 50, .scope_range_id = 1},
          {.offset_ps = -20, .duration_ps = 20, .scope_range_id = 2},
      });
  EXPECT_EQ(zero_end_db.total_op_time_ps(), 70);
  EXPECT_EQ(zero_end_db.total_time_ps(), 100);
  const OpMetrics* zero_end_idle = FindOpMetrics(zero_end_db, 0, kIdle);
  ASSERT_NE(zero_end_idle, nullptr);
  EXPECT_EQ(zero_end_idle->time_ps(), 30);

  // Single event ending before 0 does not inflate total_time_ps up to 0.
  OpMetricsDb neg_end_db = ConvertSingleGpuStream(
      hlo_module_map,
      {{.offset_ps = -100, .duration_ps = 50, .scope_range_id = 1}});
  EXPECT_EQ(neg_end_db.total_op_time_ps(), 50);
  EXPECT_EQ(neg_end_db.total_time_ps(), 50);
  const OpMetrics* neg_end_idle = FindOpMetrics(neg_end_db, 0, kIdle);
  ASSERT_NE(neg_end_idle, nullptr);
  EXPECT_EQ(neg_end_idle->time_ps(), 0);
}

TEST(ConvertXPlaneToOpMetricsDb, GpuEndOffsetSaturationAvoidsSignedOverflow) {
  HloModuleMap hlo_module_map;
  OpMetricsDb db = ConvertSingleGpuStream(
      hlo_module_map, {{.event_name = "MemcpyH2D",
                        .offset_ps = std::numeric_limits<int64_t>::max() - 5,
                        .duration_ps = 20,
                        .hlo_op = std::nullopt,
                        .program_id = std::nullopt}});
  EXPECT_EQ(db.total_op_time_ps(), 0);
  EXPECT_EQ(db.total_time_ps(), 5);
  const OpMetrics* idle = FindOpMetrics(db, 0, kIdle);
  ASSERT_NE(idle, nullptr);
  EXPECT_EQ(idle->time_ps(), 5);
}

TEST(ConvertXPlaneToOpMetricsDb, GpuSpanExceedingInt64MaxAvoidsSignedOverflow) {
  HloModuleMap hlo_module_map;
  OpMetricsDb db = ConvertSingleGpuStream(
      hlo_module_map, {{.event_name = "MemcpyH2D",
                        .offset_ps = -10,
                        .duration_ps = 0,
                        .hlo_op = std::nullopt,
                        .program_id = std::nullopt},
                       {.event_name = "MemcpyH2D",
                        .offset_ps = std::numeric_limits<int64_t>::max(),
                        .duration_ps = 0,
                        .hlo_op = std::nullopt,
                        .program_id = std::nullopt}});
  constexpr uint64_t kExpectedSpanPs =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 10;
  EXPECT_EQ(db.total_op_time_ps(), 0);
  EXPECT_EQ(db.total_time_ps(), kExpectedSpanPs);
  const OpMetrics* idle = FindOpMetrics(db, 0, kIdle);
  ASSERT_NE(idle, nullptr);
  EXPECT_EQ(idle->time_ps(), kExpectedSpanPs);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
