/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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
#include "xprof/convert/op_stats_to_input_pipeline_analysis.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/data_table_utils.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/input_pipeline.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "plugin/xprof/protobuf/tpu_input_pipeline.pb.h"
#include "xprof/utils/event_span.h"
#include "xprof/utils/op_metrics_db_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tensorflow::profiler::CoreDetails;
using ::tensorflow::profiler::OpMetricsDb;
using ::tensorflow::profiler::StepDatabaseResult;
using ::tensorflow::profiler::StepEvents;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::Pair;

constexpr uint64_t kPicosPerMilli = 1000000000;

struct TensorCoreStepInput {
  uint32_t core_id = 0;
  uint64_t duration_ms = 0;
  uint64_t infeed_ms = 0;
  uint64_t outfeed_ms = 0;
  uint64_t tc_idle_ms = 0;
  uint64_t tc_busy_ms = 0;
  uint64_t host_send_ms = 0;
  uint64_t wait_for_scv0_ms = 0;
  double scv0_infeed_percent = 0.0;

  TensorCoreStepInput& SetCoreId(uint32_t value) {
    core_id = value;
    return *this;
  }
  TensorCoreStepInput& SetDurationMs(uint64_t value) {
    duration_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetInfeedMs(uint64_t value) {
    infeed_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetOutfeedMs(uint64_t value) {
    outfeed_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetTcIdleMs(uint64_t value) {
    tc_idle_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetTcBusyMs(uint64_t value) {
    tc_busy_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetHostSendMs(uint64_t value) {
    host_send_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetWaitForScV0Ms(uint64_t value) {
    wait_for_scv0_ms = value;
    return *this;
  }
  TensorCoreStepInput& SetScV0InfeedPercent(double value) {
    scv0_infeed_percent = value;
    return *this;
  }
};

void AddTensorCoreStepInfo(PerCoreStepInfo& per_core_step_info,
                           const TensorCoreStepInput& input) {
  StepInfoResult& step_info =
      (*per_core_step_info.mutable_step_info_per_core())[input.core_id];
  step_info.set_step_num(per_core_step_info.step_num());
  step_info.set_duration_ps(input.duration_ms * kPicosPerMilli);
  TpuStepBreakdown breakdown;
  breakdown.set_infeed_duration_ps(input.infeed_ms * kPicosPerMilli);
  breakdown.set_host_outfeed_ps(input.outfeed_ms * kPicosPerMilli);
  breakdown.set_tc_idle_ps(input.tc_idle_ms * kPicosPerMilli);
  breakdown.set_tc_busy_ps(input.tc_busy_ms * kPicosPerMilli);
  breakdown.set_host_send_duration_ps(input.host_send_ms * kPicosPerMilli);
  breakdown.set_wait_for_scv0_duration_ps(input.wait_for_scv0_ms *
                                          kPicosPerMilli);
  breakdown.set_scv0_infeed_percent(input.scv0_infeed_percent);
  step_info.mutable_step_breakdown()->PackFrom(breakdown);
}

StepEvents MakeHostWaitInputEvents(uint64_t step_num, uint64_t wait_input_ms) {
  StepDetails step_details;
  step_details.AddEvent(EventTypeSpan(EventType::HOST_WAIT_INPUT,
                                      tsl::profiler::Timespan::FromEndPoints(
                                          0, wait_input_ms * kPicosPerMilli)));
  return {{step_num, step_details}};
}

// Returns the tooltip cell of the first data table row, or std::nullopt if
// absent.
std::optional<std::string> FirstRowTooltip(const DataTable& data_table) {
  const std::vector<TableColumn>& columns = data_table.GetColumns();
  auto tooltip_col_it = absl::c_find_if(
      columns, [](const TableColumn& col) { return col.id == "tooltip"; });
  if (tooltip_col_it == columns.end() || data_table.GetRows().empty()) {
    return std::nullopt;
  }
  const size_t tooltip_col_index =
      static_cast<size_t>(tooltip_col_it - columns.begin());
  const std::vector<const TableCell*> cells =
      data_table.GetRows()[0]->GetCells();
  if (cells.size() <= tooltip_col_index) return std::nullopt;
  return cells[tooltip_col_index]->GetCellValueStr();
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     AttributeHostInputTimeToTCWhenInfeedMissing) {
  uint64_t step_num = 1;
  tensorflow::profiler::StepDetails step_details;
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_WAIT_INPUT,
      tsl::profiler::Timespan::FromEndPoints(50, 100)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(110, 200)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(430, 500)));
  StepEvents host_step_events = {{step_num, step_details}};
  StepDatabaseResult step_db;
  tensorflow::profiler::PerCoreStepInfo* pcsi = step_db.add_step_sequence();
  pcsi->set_step_num(step_num);
  auto& sipc_map = *pcsi->mutable_step_info_per_core();
  tensorflow::profiler::StepInfoResult& sir = sipc_map[/* core_id= */ 2];
  sir.set_step_num(step_num);
  sir.set_begin_ps(40);
  sir.set_duration_ps(1000);
  tensorflow::profiler::GenericStepBreakdown step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] = 50;
  sir.mutable_step_breakdown()->PackFrom(step_breakdown);
  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown;
  sir.step_breakdown().UnpackTo(&updated_step_breakdown);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps =
      updated_step_breakdown.category_ps();
  EXPECT_EQ(updated_category_ps.at(tensorflow::profiler::kIdle), 90);
  ASSERT_TRUE(updated_category_ps.contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  EXPECT_EQ(
      updated_category_ps.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      210);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     AttributeHostInputTimeToTCWhenInfeedMissingMultiCore) {
  uint64_t step_num = 1;
  tensorflow::profiler::StepDetails step_details;
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_WAIT_INPUT,
      tsl::profiler::Timespan::FromEndPoints(50, 100)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(110, 200)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(430, 500)));
  StepEvents host_step_events = {{step_num, step_details}};
  StepDatabaseResult step_db;
  tensorflow::profiler::PerCoreStepInfo* pcsi = step_db.add_step_sequence();
  pcsi->set_step_num(step_num);
  tsl::protobuf::Map<uint32_t, tensorflow::profiler::StepInfoResult>& sipc_map =
      *pcsi->mutable_step_info_per_core();
  tensorflow::profiler::StepInfoResult& sir = sipc_map[/* core_id= */ 2];
  sir.set_step_num(step_num);
  sir.set_begin_ps(40);
  sir.set_duration_ps(1000);
  tensorflow::profiler::GenericStepBreakdown step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] = 50;
  sir.mutable_step_breakdown()->PackFrom(step_breakdown);
  tensorflow::profiler::StepInfoResult& sir2 = sipc_map[/* core_id= */ 1];
  sir2.set_step_num(step_num);
  sir2.set_begin_ps(45);
  sir2.set_duration_ps(900);
  tensorflow::profiler::GenericStepBreakdown step_breakdown2;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps2 =
      *step_breakdown2.mutable_category_ps();
  category_ps2[tensorflow::profiler::kIdle] = 250;
  category_ps2[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps2[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 250;
  category_ps2[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps2[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] = 50;
  sir2.mutable_step_breakdown()->PackFrom(step_breakdown2);
  OpMetricsDb device_op_metrics_db;
  MayFixTpuStepAnalysis(host_step_events, device_op_metrics_db, step_db);
  // Host input is 50 + 90 + 70 = 210 ps and the max per-core idle is 300 ps,
  // so each core moves 70% of its idle to infeed: 300 -> 90/210 for core 2
  // and 250 -> 75/175 for core 1.
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown;
  sir.step_breakdown().UnpackTo(&updated_step_breakdown);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps =
      updated_step_breakdown.category_ps();
  EXPECT_EQ(updated_category_ps.at(tensorflow::profiler::kIdle), 90);
  ASSERT_TRUE(updated_category_ps.contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  EXPECT_EQ(
      updated_category_ps.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      210);
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown2;
  sir2.step_breakdown().UnpackTo(&updated_step_breakdown2);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps2 =
      updated_step_breakdown2.category_ps();
  EXPECT_EQ(updated_category_ps2.at(tensorflow::profiler::kIdle), 75);
  ASSERT_TRUE(updated_category_ps2.contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  EXPECT_EQ(
      updated_category_ps2.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      175);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     SkipMayFixTpuStepAnalysisWhenInfeedExists) {
  uint64_t step_num = 1;
  tensorflow::profiler::StepDetails step_details;
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_WAIT_INPUT,
      tsl::profiler::Timespan::FromEndPoints(50, 100)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(110, 200)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(430, 500)));
  StepEvents host_step_events = {{step_num, step_details}};
  StepDatabaseResult step_db;
  tensorflow::profiler::PerCoreStepInfo* pcsi = step_db.add_step_sequence();
  pcsi->set_step_num(step_num);
  tsl::protobuf::Map<uint32_t, tensorflow::profiler::StepInfoResult>& sipc_map =
      *pcsi->mutable_step_info_per_core();
  tensorflow::profiler::StepInfoResult& sir = sipc_map[/* core_id= */ 2];
  sir.set_step_num(step_num);
  sir.set_begin_ps(40);
  sir.set_duration_ps(1000);
  tensorflow::profiler::GenericStepBreakdown step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kInfeed)] = 50;
  sir.mutable_step_breakdown()->PackFrom(step_breakdown);
  OpMetricsDb device_op_metrics_db;
  device_op_metrics_db.add_metrics_db()->set_category(
      std::string(xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  MayFixTpuStepAnalysis(host_step_events, device_op_metrics_db, step_db);
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown;
  sir.step_breakdown().UnpackTo(&updated_step_breakdown);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps =
      updated_step_breakdown.category_ps();
  EXPECT_EQ(updated_category_ps.at(tensorflow::profiler::kIdle), 300);
  EXPECT_EQ(
      updated_category_ps.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      50);
}

TEST(TfOpStatsToInputPipelineAnalysisTest, EnsureSparseCoreStepsSetStepNumber) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();
  StepInfoResult& step_info =
      step_info_per_core[/* core_id= */ kSparseCoreIndexStart + 1];
  step_info.set_step_num(1);
  step_info.set_begin_ps(100);
  step_info.set_duration_ps(1000);
  GenericStepBreakdown sparse_core_step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *sparse_core_step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 500;
  step_info.mutable_step_breakdown()->PackFrom(sparse_core_step_breakdown);

  tsl::protobuf::Map<uint32_t, CoreDetails> core_details_map;
  CoreDetails& core_details =
      core_details_map[/* core_id= */ kSparseCoreIndexStart + 1];
  core_details.set_is_sparse_core(true);

  PerTpuStepDetails per_step_data =
      ComputeTpuPerStepDataAcrossCores(per_core_step_info, core_details_map);
  EXPECT_EQ(per_step_data.step_number(), 1);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataAcrossCoresSparseCoreOnly) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  // Add a SparseCore step
  uint32_t sparse_core_id = kSparseCoreIndexStart + 1;
  StepInfoResult& sc_step_info = step_info_per_core[sparse_core_id];
  sc_step_info.set_step_num(1);
  sc_step_info.set_begin_ps(100);
  sc_step_info.set_duration_ps(1000 * 1e9);
  GenericStepBreakdown sparse_core_step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& sc_category_ps =
      *sparse_core_step_breakdown.mutable_category_ps();
  sc_category_ps[tensorflow::profiler::kIdle] = 200 * 1e9;
  sc_step_info.mutable_step_breakdown()->PackFrom(sparse_core_step_breakdown);

  // Setup CoreDetails for the SparseCore
  tsl::protobuf::Map<uint32_t, CoreDetails> core_details_map;
  CoreDetails& sc_core_details = core_details_map[sparse_core_id];
  sc_core_details.set_is_sparse_core(true);

  PerTpuStepDetails per_step_data =
      ComputeTpuPerStepDataAcrossCores(per_core_step_info, core_details_map);

  // Verify that TensorCore related fields are not UINT64_MAX and are 0.
  EXPECT_EQ(per_step_data.tc_compute_time_ms(), 0);
  EXPECT_EQ(per_step_data.tc_infeed_time_ms(), 0);
  EXPECT_EQ(per_step_data.tc_outfeed_time_ms(), 0);
  EXPECT_EQ(per_step_data.tc_idle_time_ms(), 0);
  EXPECT_EQ(per_step_data.all_reduce_compute_time_ms(), 0);
  EXPECT_EQ(per_step_data.all_reduce_sync_time_ms(), 0);
  EXPECT_EQ(per_step_data.scv0_compute_time_ms(), 0);
  EXPECT_EQ(per_step_data.scv0_infeed_time_ms(), 0);
  EXPECT_EQ(per_step_data.host_transfer_ms(), 0);

  // Also check SparseCore fields are populated correctly.
  EXPECT_EQ(per_step_data.sc_compute_time_ms(), 800);
  EXPECT_EQ(per_step_data.sc_idle_time_ms(), 200);
  EXPECT_EQ(per_step_data.sc_outfeed_time_ms(), 0);
  EXPECT_EQ(per_step_data.sc_infeed_time_ms(), 0);
  EXPECT_EQ(per_step_data.sc_step_time_ms(), 1000);
  EXPECT_EQ(per_step_data.tc_active_time_ms(), 0);
  EXPECT_EQ(per_step_data.sc_active_time_ms(), 800);
  EXPECT_EQ(per_step_data.active_step_time_ms(), 800);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataAcrossCoresExcludesScSyncWaitAndComputesActiveTime) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  // Add a TensorCore step (1000 ms total: 600 ms compute, 100 ms infeed,
  // 200 ms async-done/call-done, 100 ms idle -> 600 ms active).
  uint32_t tc_core_id = 0;
  StepInfoResult& tc_step_info = step_info_per_core[tc_core_id];
  tc_step_info.set_step_num(1);
  tc_step_info.set_begin_ps(0);
  tc_step_info.set_duration_ps(1000 * 1000000000ULL);
  GenericStepBreakdown tc_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& tc_cat =
      *tc_breakdown.mutable_category_ps();
  tc_cat[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 600 * 1000000000ULL;
  tc_cat[xla::HloOpcodeString(xla::HloOpcode::kInfeed)] = 100 * 1000000000ULL;
  tc_cat[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] =
      200 * 1000000000ULL;
  tc_cat[tensorflow::profiler::kIdle] = 100 * 1000000000ULL;
  tc_step_info.mutable_step_breakdown()->PackFrom(tc_breakdown);

  // Add a SparseCore step via GenericStepBreakdown (1000 ms total:
  // 500 ms compute, 300 ms async-done/call-done, 100 ms infeed, 100 ms idle
  // -> 500 ms active).
  uint32_t sc_core_id = kSparseCoreIndexStart + 1;
  StepInfoResult& sc_step_info = step_info_per_core[sc_core_id];
  sc_step_info.set_step_num(1);
  sc_step_info.set_begin_ps(0);
  sc_step_info.set_duration_ps(1000 * 1000000000ULL);
  GenericStepBreakdown sc_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& sc_cat =
      *sc_breakdown.mutable_category_ps();
  sc_cat[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] =
      300 * 1000000000ULL;
  sc_cat[xla::HloOpcodeString(xla::HloOpcode::kInfeed)] = 100 * 1000000000ULL;
  sc_cat[tensorflow::profiler::kIdle] = 100 * 1000000000ULL;
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  tsl::protobuf::Map<uint32_t, CoreDetails> core_details_map;
  core_details_map[tc_core_id].set_is_sparse_core(false);
  core_details_map[sc_core_id].set_is_sparse_core(true);

  PerTpuStepDetails per_step_data =
      ComputeTpuPerStepDataAcrossCores(per_core_step_info, core_details_map);

  // tc_compute_time_ms includes async-done time and tc_idle_time_ms is the
  // step-time residual, while tc_active_time_ms excludes async-done.
  EXPECT_NEAR(per_step_data.tc_compute_time_ms(), 800.0, 1e-6);
  EXPECT_NEAR(per_step_data.tc_idle_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(per_step_data.tc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_compute_time_ms(), 500.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_idle_time_ms(), 400.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(per_step_data.tc_active_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_active_time_ms(), 500.0, 1e-6);
  EXPECT_NEAR(per_step_data.active_step_time_ms(), 600.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisFlatOpMetricsDb) {
  uint64_t step_num = 1;
  tensorflow::profiler::StepDetails step_details;
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_WAIT_INPUT,
      tsl::profiler::Timespan::FromEndPoints(50, 100)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(110, 200)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(430, 500)));
  StepEvents host_step_events = {{step_num, step_details}};
  StepDatabaseResult step_db;
  tensorflow::profiler::PerCoreStepInfo* pcsi = step_db.add_step_sequence();
  pcsi->set_step_num(step_num);
  tsl::protobuf::Map<uint32_t, tensorflow::profiler::StepInfoResult>& sipc_map =
      *pcsi->mutable_step_info_per_core();
  tensorflow::profiler::StepInfoResult& sir = sipc_map[/* core_id= */ 2];
  sir.set_step_num(step_num);
  sir.set_begin_ps(40);
  sir.set_duration_ps(1000);
  tensorflow::profiler::GenericStepBreakdown step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] = 50;
  sir.mutable_step_breakdown()->PackFrom(step_breakdown);
  FlatOpMetricsDb flat_device_op_metrics_db;
  MayFixTpuStepAnalysis(host_step_events, flat_device_op_metrics_db, step_db);
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown;
  sir.step_breakdown().UnpackTo(&updated_step_breakdown);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps =
      updated_step_breakdown.category_ps();
  EXPECT_EQ(updated_category_ps.at(tensorflow::profiler::kIdle), 90);
  ASSERT_TRUE(updated_category_ps.contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  EXPECT_EQ(
      updated_category_ps.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      210);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     SkipMayFixTpuStepAnalysisWhenInfeedExistsFlatOpMetricsDb) {
  uint64_t step_num = 1;
  tensorflow::profiler::StepDetails step_details;
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_WAIT_INPUT,
      tsl::profiler::Timespan::FromEndPoints(50, 100)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(110, 200)));
  step_details.AddEvent(tensorflow::profiler::EventTypeSpan(
      tensorflow::profiler::EventType::HOST_TO_DEVICE,
      tsl::profiler::Timespan::FromEndPoints(430, 500)));
  StepEvents host_step_events = {{step_num, step_details}};
  StepDatabaseResult step_db;
  tensorflow::profiler::PerCoreStepInfo* pcsi = step_db.add_step_sequence();
  pcsi->set_step_num(step_num);
  tsl::protobuf::Map<uint32_t, tensorflow::profiler::StepInfoResult>& sipc_map =
      *pcsi->mutable_step_info_per_core();
  tensorflow::profiler::StepInfoResult& sir = sipc_map[/* core_id= */ 2];
  sir.set_step_num(step_num);
  sir.set_begin_ps(40);
  sir.set_duration_ps(1000);
  tensorflow::profiler::GenericStepBreakdown step_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *step_breakdown.mutable_category_ps();
  category_ps[tensorflow::profiler::kIdle] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kMultiply)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAllGather)] = 300;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncStart)] = 50;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kInfeed)] = 50;
  sir.mutable_step_breakdown()->PackFrom(step_breakdown);
  FlatOpMetricsDb flat_device_op_metrics_db;
  flat_device_op_metrics_db.add_op_instances()->set_category(
      std::string(xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
  MayFixTpuStepAnalysis(host_step_events, flat_device_op_metrics_db, step_db);
  tensorflow::profiler::GenericStepBreakdown updated_step_breakdown;
  sir.step_breakdown().UnpackTo(&updated_step_breakdown);
  const tsl::protobuf::Map<std::string, uint64_t>& updated_category_ps =
      updated_step_breakdown.category_ps();
  EXPECT_EQ(updated_category_ps.at(tensorflow::profiler::kIdle), 300);
  EXPECT_EQ(
      updated_category_ps.at(xla::HloOpcodeString(xla::HloOpcode::kInfeed)),
      50);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataAcrossCoresUsesSparseCoreStepBreakdownBusyPs) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  uint32_t sc_core_id = kSparseCoreIndexStart + 1;
  StepInfoResult& sc_step_info = step_info_per_core[sc_core_id];
  sc_step_info.set_step_num(1);
  sc_step_info.set_begin_ps(0);
  sc_step_info.set_duration_ps(1000 * 1000000000ULL);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_compute_ps(450 * 1000000000ULL);
  sc_breakdown.set_sc_busy_ps(450 * 1000000000ULL);
  sc_breakdown.set_sc_infeed_ps(50 * 1000000000ULL);
  sc_breakdown.set_sc_idle_ps(500 * 1000000000ULL);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  tsl::protobuf::Map<uint32_t, CoreDetails> core_details_map;
  core_details_map[sc_core_id].set_is_sparse_core(true);

  PerTpuStepDetails per_step_data =
      ComputeTpuPerStepDataAcrossCores(per_core_step_info, core_details_map);

  EXPECT_NEAR(per_step_data.sc_compute_time_ms(), 450.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_active_time_ms(), 450.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_idle_time_ms(), 500.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_infeed_time_ms(), 50.0, 1e-6);
  EXPECT_NEAR(per_step_data.active_step_time_ms(), 450.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataAcrossCoresAveragesTcBusyAndClampsToDuration) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  // Core 1 has 800 ms of optimal step time (1000 - 100 infeed - 100 idle) and
  // 750 ms of TensorCore busy time.
  StepInfoResult& core1_step_info = step_info_per_core[/*core_id=*/1];
  core1_step_info.set_step_num(1);
  core1_step_info.set_duration_ps(1000 * kPicosPerMilli);
  TpuStepBreakdown core1_breakdown;
  core1_breakdown.set_infeed_duration_ps(100 * kPicosPerMilli);
  core1_breakdown.set_tc_idle_ps(100 * kPicosPerMilli);
  core1_breakdown.set_wait_for_megacore_fusion_peer_duration_ps(50 *
                                                                kPicosPerMilli);
  core1_breakdown.set_tc_busy_ps(750 * kPicosPerMilli);
  core1_step_info.mutable_step_breakdown()->PackFrom(core1_breakdown);

  // Core 2 reports 600 ms of TensorCore busy time.
  StepInfoResult& core2_step_info = step_info_per_core[/*core_id=*/2];
  core2_step_info.set_step_num(1);
  core2_step_info.set_duration_ps(1000 * kPicosPerMilli);
  TpuStepBreakdown core2_breakdown;
  core2_breakdown.set_tc_busy_ps(600 * kPicosPerMilli);
  core2_step_info.mutable_step_breakdown()->PackFrom(core2_breakdown);

  PerTpuStepDetails per_step_data = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_NEAR(per_step_data.tc_compute_time_ms(), 800.0, 1e-6);
  // The step's active time is the average across cores: (750 + 600) / 2.
  EXPECT_NEAR(per_step_data.tc_active_time_ms(), 675.0, 1e-6);
  EXPECT_NEAR(per_step_data.active_step_time_ms(), 675.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataAcrossCoresClampsInconsistentBreakdowns) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  // A zero-length TensorCore step must not divide by zero.
  StepInfoResult& empty_step_info = step_info_per_core[/*core_id=*/1];
  empty_step_info.set_step_num(1);
  TpuStepBreakdown empty_breakdown;
  empty_breakdown.set_infeed_duration_ps(10);
  empty_step_info.mutable_step_breakdown()->PackFrom(empty_breakdown);

  // Waits longer than the step must not wrap the optimal step time around.
  StepInfoResult& tc_step_info = step_info_per_core[/*core_id=*/2];
  tc_step_info.set_step_num(1);
  tc_step_info.set_duration_ps(100);
  TpuStepBreakdown tc_breakdown;
  tc_breakdown.set_infeed_duration_ps(150);
  tc_step_info.mutable_step_breakdown()->PackFrom(tc_breakdown);

  // SparseCore infeed longer than the step must not wrap compute time around.
  StepInfoResult& sc_step_info =
      step_info_per_core[/*core_id=*/kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(100);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_infeed_ps(120);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  PerTpuStepDetails per_step_data = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_DOUBLE_EQ(per_step_data.infeed_percent_maximum(), 150.0);
  EXPECT_EQ(per_step_data.tc_compute_time_ms(), 0);
  EXPECT_EQ(per_step_data.tc_active_time_ms(), 0);
  EXPECT_EQ(per_step_data.sc_compute_time_ms(), 0);
  EXPECT_EQ(per_step_data.sc_active_time_ms(), 0);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ConvertOpStatsToInputPipelineAnalysisSummarizesActiveTimes) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  StepInfoResult& tc_step_info = step_info_per_core[/*core_id=*/1];
  tc_step_info.set_step_num(1);
  tc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  TpuStepBreakdown tc_breakdown;
  tc_breakdown.set_tc_busy_ps(600 * kPicosPerMilli);
  tc_step_info.mutable_step_breakdown()->PackFrom(tc_breakdown);

  // The SparseCore has no CoreDetails, so only its step data shows that the
  // profile has a SparseCore.
  StepInfoResult& sc_step_info =
      step_info_per_core[/*core_id=*/kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_busy_ps(700 * kPicosPerMilli);
  sc_breakdown.set_sc_idle_ps(300 * kPicosPerMilli);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  TpuStepTimeBreakdown breakdown;
  ASSERT_TRUE(result.step_time_breakdown().UnpackTo(&breakdown));
  EXPECT_NEAR(breakdown.tc_active_ms_summary().average(), 600.0, 1e-6);
  EXPECT_NEAR(breakdown.active_step_time_ms_summary().average(), 700.0, 1e-6);
  ASSERT_TRUE(breakdown.has_sparse_core_step_summary());
  const SparseCoreStepSummary& sc_summary =
      breakdown.sparse_core_step_summary();
  EXPECT_NEAR(sc_summary.sc_active_ms_summary().average(), 700.0, 1e-6);
  EXPECT_NEAR(sc_summary.sc_step_time_ms_summary().average(), 1000.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ConvertOpStatsToInputPipelineAnalysisKeepsZeroActiveTimeForWaitingCore) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  tsl::protobuf::Map<uint32_t, StepInfoResult>& step_info_per_core =
      *per_core_step_info.mutable_step_info_per_core();

  StepInfoResult& tc_step_info = step_info_per_core[/*core_id=*/1];
  tc_step_info.set_step_num(1);
  tc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  // Core 1 (GenericStepBreakdown) only waits: 600 ms on async-done and 400 ms
  // idle.
  GenericStepBreakdown tc_breakdown;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *tc_breakdown.mutable_category_ps();
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kAsyncDone)] =
      600 * kPicosPerMilli;
  category_ps[tensorflow::profiler::kIdle] = 400 * kPicosPerMilli;
  tc_step_info.mutable_step_breakdown()->PackFrom(tc_breakdown);

  // Core 2 (TpuStepBreakdown) also has 0 tc_busy_ps and 400 ms idle.
  StepInfoResult& tc2_step_info = step_info_per_core[/*core_id=*/2];
  tc2_step_info.set_step_num(1);
  tc2_step_info.set_duration_ps(1000 * kPicosPerMilli);
  TpuStepBreakdown tc2_breakdown;
  tc2_breakdown.set_tc_busy_ps(0);
  tc2_breakdown.set_tc_idle_ps(400 * kPicosPerMilli);
  tc2_step_info.mutable_step_breakdown()->PackFrom(tc2_breakdown);

  // SparseCore (SparseCoreStepBreakdown) also has 0 sc_busy_ps and 400 ms idle.
  StepInfoResult& sc_step_info =
      step_info_per_core[/*core_id=*/kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_busy_ps(0);
  sc_breakdown.set_sc_idle_ps(400 * kPicosPerMilli);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  TpuStepTimeBreakdown breakdown;
  ASSERT_TRUE(result.step_time_breakdown().UnpackTo(&breakdown));
  // Compute time still counts the async-done wait, but active time does not,
  // and it is not replaced by compute time when it is zero.
  EXPECT_NEAR(breakdown.tc_compute_ms_summary().average(), 600.0, 1e-6);
  EXPECT_EQ(breakdown.tc_active_ms_summary().average(), 0);
  EXPECT_EQ(breakdown.active_step_time_ms_summary().average(), 0);
  const SparseCoreStepSummary& sc_summary =
      breakdown.sparse_core_step_summary();
  EXPECT_NEAR(sc_summary.sc_compute_ms_summary().average(), 600.0, 1e-6);
  EXPECT_EQ(sc_summary.sc_active_ms_summary().average(), 0);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataUsesActiveCategoryWhenSparseCoreIoOverlaps) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  StepInfoResult& sc_step_info =
      (*per_core_step_info
            .mutable_step_info_per_core())[kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  GenericStepBreakdown sc_generic;
  tsl::protobuf::Map<std::string, uint64_t>& category_ps =
      *sc_generic.mutable_category_ps();
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kInfeed)] =
      500 * kPicosPerMilli;
  category_ps[xla::HloOpcodeString(xla::HloOpcode::kOutfeed)] =
      500 * kPicosPerMilli;
  category_ps["Sparse Core Ops"] = 600 * kPicosPerMilli;
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_generic);

  PerTpuStepDetails per_step_data = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_NEAR(per_step_data.sc_compute_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(per_step_data.sc_active_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(per_step_data.active_step_time_ms(), 600.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     GenerateTpuInputPipelineAnalysisDataTableAddsActiveTimes) {
  TpuStepTimeBreakdown breakdown;
  breakdown.mutable_tc_active_ms_summary()->set_average(20);
  breakdown.mutable_active_step_time_ms_summary()->set_average(25);
  SparseCoreStepSummary& sc_summary =
      *breakdown.mutable_sparse_core_step_summary();
  // Minimum is 0 (e.g. when one step has no SparseCore events), but average >
  // 0.
  sc_summary.mutable_sc_step_time_ms_summary()->set_minimum(0);
  sc_summary.mutable_sc_step_time_ms_summary()->set_average(40);
  sc_summary.mutable_sc_compute_ms_summary()->set_average(30);
  sc_summary.mutable_sc_active_ms_summary()->set_average(25);
  InputPipelineAnalysisResult result;
  result.mutable_step_time_breakdown()->PackFrom(breakdown);

  DataTable data_table = GenerateTpuInputPipelineAnalysisDataTable(result);

  const auto& properties = data_table.GetCustomProperties();
  EXPECT_EQ(properties.at("tc_active_ms_average"), "20.00");
  EXPECT_EQ(properties.at("active_steptime_ms_average"), "25.00");
  EXPECT_EQ(properties.at("sc_compute_ms_average"), "30.00");
  EXPECT_EQ(properties.at("sc_active_ms_average"), "25.00");
  EXPECT_EQ(properties.at("sc_step_time_ms_average"), "40.0");
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     GenerateGenericInputPipelineAnalysisDataTablePopulatesClassifications) {
  GenericStepTimeBreakdown breakdown;
  BottleneckAnalysis bottleneck;
  bottleneck.set_input_statement("Input statement");
  bottleneck.set_device_collectives_classification("high");
  bottleneck.set_device_collectives_statement("Collectives statement");
  bottleneck.set_kernel_launch_classification("moderate");
  bottleneck.set_kernel_launch_statement("Kernel launch statement");
  bottleneck.set_all_other_classification("no");
  bottleneck.set_all_other_statement("All other statement");

  InputPipelineAnalysisResult result;
  result.set_tag(false);
  result.mutable_step_time_breakdown()->PackFrom(breakdown);
  result.mutable_recommendation()->mutable_bottleneck_analysis()->PackFrom(
      bottleneck);

  DataTable data_table = GenerateInputPipelineAnalysisDataTable(result);

  const auto& properties = data_table.GetCustomProperties();
  EXPECT_EQ(properties.at("device_collectives_bottleneck"), "high");
  EXPECT_EQ(properties.at("device_collectives_statement"),
            "Collectives statement");
  EXPECT_EQ(properties.at("kernel_launch_bottleneck"), "moderate");
  EXPECT_EQ(properties.at("kernel_launch_statement"),
            "Kernel launch statement");
  EXPECT_EQ(properties.at("all_other_bottleneck"), "no");
  EXPECT_EQ(properties.at("all_other_statement"), "All other statement");
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataUsesMaxStepDurationForIdleAndConservesStepTime) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(200)
                                                .SetTcIdleMs(750)
                                                .SetTcBusyMs(50));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(750)
                                                .SetTcIdleMs(740)
                                                .SetTcBusyMs(10));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(2)
                                                .SetDurationMs(700)
                                                .SetTcIdleMs(680)
                                                .SetTcBusyMs(20));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(3)
                                                .SetDurationMs(720)
                                                .SetTcIdleMs(700)
                                                .SetTcBusyMs(20));

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  EXPECT_NEAR(result.step_time_summary().average(), 1000.0, 1e-6);
  TpuStepTimeBreakdown breakdown;
  ASSERT_TRUE(result.step_time_breakdown().UnpackTo(&breakdown));
  EXPECT_NEAR(breakdown.tc_compute_ms_summary().average(), 50.0, 1e-6);
  EXPECT_NEAR(breakdown.tc_infeed_ms_summary().average(), 200.0, 1e-6);
  EXPECT_NEAR(breakdown.tc_idle_ms_summary().average(), 750.0, 1e-6);
  double component_sum_ms = breakdown.tc_compute_ms_summary().average() +
                            breakdown.tc_infeed_ms_summary().average() +
                            breakdown.tc_outfeed_ms_summary().average() +
                            breakdown.tc_idle_ms_summary().average() +
                            breakdown.scv0_compute_ms_summary().average() +
                            breakdown.scv0_infeed_ms_summary().average() +
                            breakdown.host_transfer_ms_summary().average();
  EXPECT_NEAR(component_sum_ms, result.step_time_summary().average(), 1e-6);
  EXPECT_NEAR(result.input_percent(), 20.0, 1e-6);
  EXPECT_NEAR(result.idle_percent(), 75.0, 1e-6);
  EXPECT_NEAR(result.compute_percent(), 5.0, 1e-6);

  DataTable data_table = GenerateTpuInputPipelineAnalysisDataTable(result);
  EXPECT_THAT(data_table.GetCustomProperties(),
              Contains(Pair("steptime_ms_average", "1000.00")));
  EXPECT_THAT(FirstRowTooltip(data_table),
              Optional(HasSubstr("Step time = 1000.000 ms")));
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataDoesNotClampIdleWhenInfeedExceedsMinStepTime) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(600)
                                                .SetTcIdleMs(300)
                                                .SetTcBusyMs(100));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(400)
                                                .SetTcBusyMs(100));

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  ASSERT_EQ(result.step_details_size(), 1);
  PerTpuStepDetails details;
  ASSERT_TRUE(result.step_details(0).UnpackTo(&details));
  EXPECT_NEAR(details.tc_compute_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 300.0, 1e-6);
  EXPECT_NEAR(result.input_percent(), 60.0, 1e-6);
  EXPECT_NEAR(result.idle_percent(), 30.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataConservesStepTimeWithHostTransferAndAllReduce) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  // Core 0 optimal step: 1000 - (100 infeed + 50 host send + 200 idle) = 650.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(100)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(600)
                                                .SetHostSendMs(50));
  // Core 1 optimal step: 800 - 300 idle = 500.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(800)
                                                .SetTcIdleMs(300)
                                                .SetTcBusyMs(500));
  // All-reduce runs inside TC compute, so it must not shrink idle time.
  auto add_all_reduce = [&](uint32_t core_id, uint64_t duration_ms) {
    AllReduceInfo* all_reduce =
        (*per_core_step_info.mutable_all_reduce_db_per_core())[core_id]
            .add_all_reduce_info();
    all_reduce->set_id(1);
    all_reduce->set_start_time_ps(0);
    all_reduce->set_end_time_ps(duration_ms * kPicosPerMilli);
  };
  add_all_reduce(/*core_id=*/0, /*duration_ms=*/80);
  add_all_reduce(/*core_id=*/1, /*duration_ms=*/30);

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  ASSERT_EQ(result.step_details_size(), 1);
  PerTpuStepDetails details;
  ASSERT_TRUE(result.step_details(0).UnpackTo(&details));
  // Mutually exclusive components come from core 0 (the max-duration core),
  // so core 1's lower compute does not inflate idle time.
  EXPECT_NEAR(details.tc_compute_time_ms(), 650.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(details.host_transfer_ms(), 50.0, 1e-6);
  EXPECT_NEAR(
      details.all_reduce_compute_time_ms() + details.all_reduce_sync_time_ms(),
      80.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 200.0, 1e-6);

  EXPECT_NEAR(result.step_time_summary().average(), 1000.0, 1e-6);
  TpuStepTimeBreakdown breakdown;
  ASSERT_TRUE(result.step_time_breakdown().UnpackTo(&breakdown));
  double component_sum_ms = breakdown.tc_compute_ms_summary().average() +
                            breakdown.tc_infeed_ms_summary().average() +
                            breakdown.tc_outfeed_ms_summary().average() +
                            breakdown.tc_idle_ms_summary().average() +
                            breakdown.scv0_compute_ms_summary().average() +
                            breakdown.scv0_infeed_ms_summary().average() +
                            breakdown.host_transfer_ms_summary().average();
  EXPECT_NEAR(component_sum_ms, result.step_time_summary().average(), 1e-6);
  // Bottleneck percentages use the reported step time as the denominator.
  EXPECT_NEAR(result.input_percent(), 10.0, 1e-6);
  EXPECT_NEAR(result.idle_percent(), 20.0, 1e-6);
  EXPECT_NEAR(result.compute_percent(), 65.0, 1e-6);

  DataTable data_table = GenerateTpuInputPipelineAnalysisDataTable(result);
  EXPECT_THAT(FirstRowTooltip(data_table),
              Optional(HasSubstr("Step time = 1000.000 ms")));
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataClampsIdleWhenComponentsExceedMaxStepDuration) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  // Winning core has non-idle components (600 infeed + 600 host send = 1200 ms)
  // exceeding its 1000 ms duration.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(600)
                                                .SetTcIdleMs(400)
                                                .SetHostSendMs(600));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(800)
                                                .SetTcIdleMs(300)
                                                .SetTcBusyMs(500));

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  ASSERT_EQ(result.step_details_size(), 1);
  PerTpuStepDetails details;
  ASSERT_TRUE(result.step_details(0).UnpackTo(&details));
  EXPECT_NEAR(details.tc_compute_time_ms(), 0.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(details.host_transfer_ms(), 600.0, 1e-6);
  EXPECT_EQ(details.tc_idle_time_ms(), 0.0);

  // Non-idle components sum to 1200 ms > max step duration (1000 ms), so
  // tc_idle_time_ms clamps to 0 and TpuStepDurationMs is 1200 ms.
  TpuBottleneckAnalysis bottleneck =
      ComputeTpuBottleneckAnalysis(/*all_cores_profiled=*/true, result);
  EXPECT_NEAR(bottleneck.input_percent(), 50.0, 1e-6);
  EXPECT_NEAR(bottleneck.tc_idle_percent(), 0.0, 1e-6);
  EXPECT_NEAR(bottleneck.compute_percent(), 0.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataTrimsSingleCoreOverflowFromIdle) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  // Non-idle waits (600 + 200 = 800 ms) fit within 1000 ms, while adding
  // reported tc_idle_ms (400 ms) exceeds 1000 ms.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(600)
                                                .SetTcIdleMs(400)
                                                .SetHostSendMs(200));

  PerTpuStepDetails details = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_NEAR(details.tc_compute_time_ms(), 0.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(details.host_transfer_ms(), 200.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 200.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataBreaksMaxDurationTiesByLargerInputWait) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  // All three non-SparseCore cores tie at 1000 ms step duration with distinct
  // values for all seven mutually exclusive components:
  // - Core 4 (non-smallest core_id): 480 ms combined input wait (400 TC + 80
  //   SCv0), the input-starved winner.
  // - Core 1 (smallest core_id): 130 ms combined input wait (100 TC + 30 SCv0).
  // - Core 7: strictly larger TC-only infeed (420 ms) than core 4, but smaller
  //   combined input wait (420 TC + 10 SCv0 = 430 ms).
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(4)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(400)
                                                .SetOutfeedMs(60)
                                                .SetTcIdleMs(140)
                                                .SetTcBusyMs(120)
                                                .SetHostSendMs(80)
                                                .SetWaitForScV0Ms(200)
                                                .SetScV0InfeedPercent(40.0));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(100)
                                                .SetOutfeedMs(20)
                                                .SetTcIdleMs(150)
                                                .SetTcBusyMs(600)
                                                .SetHostSendMs(30)
                                                .SetWaitForScV0Ms(100)
                                                .SetScV0InfeedPercent(30.0));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(7)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(420)
                                                .SetOutfeedMs(40)
                                                .SetTcIdleMs(160)
                                                .SetTcBusyMs(240)
                                                .SetHostSendMs(40)
                                                .SetWaitForScV0Ms(100)
                                                .SetScV0InfeedPercent(10.0));
  CoreDetails& core7_details = (*op_stats.mutable_core_id_to_details())[7];
  core7_details.set_hostname("host7");
  core7_details.set_device_ordinal(7);

  InputPipelineAnalysisResult result =
      ConvertOpStatsToInputPipelineAnalysis(op_stats);

  ASSERT_EQ(result.step_details_size(), 1);
  PerTpuStepDetails details;
  ASSERT_TRUE(result.step_details(0).UnpackTo(&details));
  // Core 4 wins the equal-duration tie by larger TC + SCv0 input wait (480 ms)
  // even though core 1 has a smaller core_id and core 7 has larger TC-only
  // infeed.
  EXPECT_NEAR(details.tc_compute_time_ms(), 120.0, 1e-6);
  EXPECT_NEAR(details.scv0_compute_time_ms(), 120.0, 1e-6);
  EXPECT_NEAR(details.scv0_infeed_time_ms(), 80.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 400.0, 1e-6);
  EXPECT_NEAR(details.tc_outfeed_time_ms(), 60.0, 1e-6);
  EXPECT_NEAR(details.host_transfer_ms(), 80.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 140.0, 1e-6);
  // Cross-core summary fields continue to aggregate across all cores.
  EXPECT_EQ(details.coreid_max_infeed_time(), 7);
  EXPECT_EQ(details.max_infeed_time_core_name(), "host7:7");
  EXPECT_NEAR(details.infeed_percent_maximum(), 48.0, 1e-6);
  EXPECT_NEAR(details.infeed_percent_minimum(), 13.0, 1e-6);
  EXPECT_NEAR(details.tc_active_time_ms(), 320.0, 1e-6);

  // Bottleneck analysis reflects the input-starved core (48% -> HIGHLY
  // input-bound) rather than hiding it behind smallest core_id 1 (13%).
  EXPECT_NEAR(result.input_percent(), 48.0, 1e-6);
  TpuBottleneckAnalysis bottleneck =
      ComputeTpuBottleneckAnalysis(/*all_cores_profiled=*/true, result);
  EXPECT_NEAR(bottleneck.input_percent(), 48.0, 1e-6);
  EXPECT_EQ(bottleneck.input_classification(), "host");
  EXPECT_THAT(bottleneck.input_statement(), HasSubstr("HIGHLY input-bound"));
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataBreaksEqualDurationAndInputWaitTiesBySmallestCoreId) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  // All three non-SparseCore cores tie on both step duration (1000 ms) and
  // combined TC + SCv0 input wait (130 ms), using distinct TC/SCv0 splits so
  // core 1 has neither the largest TC-only infeed (core 7: 110 ms) nor the
  // largest SCv0 infeed (core 4: 40 ms), and every emitted field distinguishes
  // winning core 1 from cores 4 and 7.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(4)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(90)
                                                .SetOutfeedMs(60)
                                                .SetTcIdleMs(210)
                                                .SetTcBusyMs(400)
                                                .SetHostSendMs(80)
                                                .SetWaitForScV0Ms(160)
                                                .SetScV0InfeedPercent(25.0));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(7)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(110)
                                                .SetOutfeedMs(40)
                                                .SetTcIdleMs(220)
                                                .SetTcBusyMs(380)
                                                .SetHostSendMs(50)
                                                .SetWaitForScV0Ms(200)
                                                .SetScV0InfeedPercent(10.0));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(100)
                                                .SetOutfeedMs(20)
                                                .SetTcIdleMs(150)
                                                .SetTcBusyMs(600)
                                                .SetHostSendMs(30)
                                                .SetWaitForScV0Ms(100)
                                                .SetScV0InfeedPercent(30.0));
  tsl::protobuf::Map<uint32_t, CoreDetails> core_details_map;
  core_details_map[7].set_hostname("host7");
  core_details_map[7].set_device_ordinal(7);

  PerTpuStepDetails details =
      ComputeTpuPerStepDataAcrossCores(per_core_step_info, core_details_map);

  // Core 1 wins the secondary tie (core_id 1 < 4 < 7) for all mutually
  // exclusive fields.
  EXPECT_NEAR(details.tc_compute_time_ms(), 600.0, 1e-6);
  EXPECT_NEAR(details.scv0_compute_time_ms(), 70.0, 1e-6);
  EXPECT_NEAR(details.scv0_infeed_time_ms(), 30.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(details.tc_outfeed_time_ms(), 20.0, 1e-6);
  EXPECT_NEAR(details.host_transfer_ms(), 30.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 150.0, 1e-6);
  // Cross-core summary fields continue to aggregate across all cores.
  EXPECT_EQ(details.coreid_max_infeed_time(), 7);
  EXPECT_EQ(details.max_infeed_time_core_name(), "host7:7");
  EXPECT_NEAR(details.infeed_percent_maximum(), 13.0, 1e-6);
  EXPECT_NEAR(details.infeed_percent_minimum(), 13.0, 1e-6);
  EXPECT_NEAR(details.tc_active_time_ms(), 460.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataPrefersMaxDurationOverLargerInputWait) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  // Core 2 has the strictly longer step duration (1000 ms), while core 0 has
  // both larger input wait (500 ms vs 100 ms) and smaller core_id.
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(2)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(100)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(700));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(800)
                                                .SetInfeedMs(500)
                                                .SetTcIdleMs(100)
                                                .SetTcBusyMs(200));

  PerTpuStepDetails details = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_NEAR(details.tc_compute_time_ms(), 700.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 200.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     ComputeTpuPerStepDataExcludesSparseCoreFromMaxDurationSelection) {
  PerCoreStepInfo per_core_step_info;
  per_core_step_info.set_step_num(1);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetInfeedMs(100)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(700));
  AddTensorCoreStepInfo(per_core_step_info,
                        TensorCoreStepInput()
                            .SetCoreId(kSparseCoreIndexStart + 2)
                            .SetDurationMs(3000)
                            .SetInfeedMs(500)
                            .SetTcIdleMs(2000)
                            .SetTcBusyMs(500));
  StepInfoResult& sc_step_info =
      (*per_core_step_info
            .mutable_step_info_per_core())[kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(2000 * kPicosPerMilli);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_busy_ps(1200 * kPicosPerMilli);
  sc_breakdown.set_sc_idle_ps(800 * kPicosPerMilli);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  PerTpuStepDetails details = ComputeTpuPerStepDataAcrossCores(
      per_core_step_info, tsl::protobuf::Map<uint32_t, CoreDetails>());

  EXPECT_NEAR(details.tc_compute_time_ms(), 700.0, 1e-6);
  EXPECT_NEAR(details.tc_infeed_time_ms(), 100.0, 1e-6);
  EXPECT_NEAR(details.tc_idle_time_ms(), 200.0, 1e-6);
  EXPECT_NEAR(details.sc_step_time_ms(), 2000.0, 1e-6);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisDoesNotDiluteInputUnderCrossCoreStepSkew) {
  constexpr uint64_t kStepNum = 1;
  StepEvents host_step_events =
      MakeHostWaitInputEvents(kStepNum, /*wait_input_ms=*/200);

  StepDatabaseResult step_db;
  PerCoreStepInfo& per_core_step_info = *step_db.add_step_sequence();
  per_core_step_info.set_step_num(kStepNum);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(1000)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(800));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(400)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(200));

  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);

  TpuStepBreakdown core0_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(0).step_breakdown().UnpackTo(
          &core0_breakdown));
  EXPECT_EQ(core0_breakdown.infeed_duration_ps(), 200 * kPicosPerMilli);
  EXPECT_EQ(core0_breakdown.tc_idle_ps(), 0);

  TpuStepBreakdown core1_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(1).step_breakdown().UnpackTo(
          &core1_breakdown));
  EXPECT_EQ(core1_breakdown.infeed_duration_ps(), 200 * kPicosPerMilli);
  EXPECT_EQ(core1_breakdown.tc_idle_ps(), 0);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisIgnoresSparseCoreIdleWhenComputingRatio) {
  constexpr uint64_t kStepNum = 1;
  const uint32_t sparse_core_id = kSparseCoreIndexStart + 1;
  StepEvents host_step_events =
      MakeHostWaitInputEvents(kStepNum, /*wait_input_ms=*/150);

  StepDatabaseResult step_db;
  PerCoreStepInfo& per_core_step_info = *step_db.add_step_sequence();
  per_core_step_info.set_step_num(kStepNum);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(300)
                                                .SetTcBusyMs(200));

  // SparseCore has a much larger idle time that must not dilute the TC ratio.
  StepInfoResult& sc_step_info =
      (*per_core_step_info.mutable_step_info_per_core())[sparse_core_id];
  sc_step_info.set_step_num(kStepNum);
  sc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  GenericStepBreakdown sc_breakdown;
  (*sc_breakdown.mutable_category_ps())[kIdle] = 900 * kPicosPerMilli;
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);

  TpuStepBreakdown tc_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(0).step_breakdown().UnpackTo(
          &tc_breakdown));
  EXPECT_EQ(tc_breakdown.infeed_duration_ps(), 150 * kPicosPerMilli);
  EXPECT_EQ(tc_breakdown.tc_idle_ps(), 150 * kPicosPerMilli);

  GenericStepBreakdown updated_sc_breakdown;
  ASSERT_TRUE(sc_step_info.step_breakdown().UnpackTo(&updated_sc_breakdown));
  EXPECT_EQ(updated_sc_breakdown.category_ps().at(kIdle), 900 * kPicosPerMilli);
  EXPECT_FALSE(updated_sc_breakdown.category_ps().contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisScalesAsymmetricTpuStepBreakdownIdleByMax) {
  constexpr uint64_t kStepNum = 1;
  StepEvents host_step_events =
      MakeHostWaitInputEvents(kStepNum, /*wait_input_ms=*/150);

  StepDatabaseResult step_db;
  PerCoreStepInfo& per_core_step_info = *step_db.add_step_sequence();
  per_core_step_info.set_step_num(kStepNum);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(300)
                                                .SetTcBusyMs(200));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(100)
                                                .SetTcBusyMs(400));

  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);

  TpuStepBreakdown core0_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(0).step_breakdown().UnpackTo(
          &core0_breakdown));
  EXPECT_EQ(core0_breakdown.infeed_duration_ps(), 150 * kPicosPerMilli);
  EXPECT_EQ(core0_breakdown.tc_idle_ps(), 150 * kPicosPerMilli);

  TpuStepBreakdown core1_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(1).step_breakdown().UnpackTo(
          &core1_breakdown));
  EXPECT_EQ(core1_breakdown.infeed_duration_ps(), 50 * kPicosPerMilli);
  EXPECT_EQ(core1_breakdown.tc_idle_ps(), 50 * kPicosPerMilli);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisClampsInputRatioWhenHostInputExceedsIdle) {
  constexpr uint64_t kStepNum = 1;
  StepEvents host_step_events =
      MakeHostWaitInputEvents(kStepNum, /*wait_input_ms=*/500);

  StepDatabaseResult step_db;
  PerCoreStepInfo& per_core_step_info = *step_db.add_step_sequence();
  per_core_step_info.set_step_num(kStepNum);
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(0)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(200)
                                                .SetTcBusyMs(300));
  AddTensorCoreStepInfo(per_core_step_info, TensorCoreStepInput()
                                                .SetCoreId(1)
                                                .SetDurationMs(500)
                                                .SetTcIdleMs(100)
                                                .SetTcBusyMs(400));

  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);

  TpuStepBreakdown core0_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(0).step_breakdown().UnpackTo(
          &core0_breakdown));
  EXPECT_EQ(core0_breakdown.infeed_duration_ps(), 200 * kPicosPerMilli);
  EXPECT_EQ(core0_breakdown.tc_idle_ps(), 0);

  TpuStepBreakdown core1_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(1).step_breakdown().UnpackTo(
          &core1_breakdown));
  EXPECT_EQ(core1_breakdown.infeed_duration_ps(), 100 * kPicosPerMilli);
  EXPECT_EQ(core1_breakdown.tc_idle_ps(), 0);
}

TEST(TfOpStatsToInputPipelineAnalysisTest,
     MayFixTpuStepAnalysisSkipsStepWhenAllTensorCoresHaveZeroIdle) {
  constexpr uint64_t kStepNum = 1;
  StepEvents host_step_events =
      MakeHostWaitInputEvents(kStepNum, /*wait_input_ms=*/100);

  StepDatabaseResult step_db;
  PerCoreStepInfo& per_core_step_info = *step_db.add_step_sequence();
  per_core_step_info.set_step_num(kStepNum);
  AddTensorCoreStepInfo(
      per_core_step_info,
      TensorCoreStepInput().SetCoreId(0).SetDurationMs(500).SetTcBusyMs(500));

  StepInfoResult& core1_step_info =
      (*per_core_step_info.mutable_step_info_per_core())[/*core_id=*/1];
  core1_step_info.set_step_num(kStepNum);
  core1_step_info.set_duration_ps(500 * kPicosPerMilli);
  GenericStepBreakdown core1_generic;
  (*core1_generic.mutable_category_ps())[xla::HloOpcodeString(
      xla::HloOpcode::kMultiply)] = 500 * kPicosPerMilli;
  core1_step_info.mutable_step_breakdown()->PackFrom(core1_generic);

  MayFixTpuStepAnalysis(host_step_events, OpMetricsDb(), step_db);

  TpuStepBreakdown core0_breakdown;
  ASSERT_TRUE(
      per_core_step_info.step_info_per_core().at(0).step_breakdown().UnpackTo(
          &core0_breakdown));
  EXPECT_EQ(core0_breakdown.infeed_duration_ps(), 0);
  EXPECT_EQ(core0_breakdown.tc_idle_ps(), 0);

  GenericStepBreakdown updated_core1_breakdown;
  ASSERT_TRUE(
      core1_step_info.step_breakdown().UnpackTo(&updated_core1_breakdown));
  EXPECT_FALSE(updated_core1_breakdown.category_ps().contains(kIdle));
  EXPECT_FALSE(updated_core1_breakdown.category_ps().contains(
      xla::HloOpcodeString(xla::HloOpcode::kInfeed)));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
