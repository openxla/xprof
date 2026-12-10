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

#include "xprof/convert/xplane_to_kernel_stats_db.h"

#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_test_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/data_table_utils.h"
#include "plugin/xprof/protobuf/kernel_stats.pb.h"
#include "xprof/utils/gpu_event_stats.h"
#include "xprof/utils/kernel_stats_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::profiler::StatType;

TEST(ConvertXplaneToKernelStats, MultiKernels) {
  XSpace space;
  XPlane* device_trace = space.add_planes();
  tsl::profiler::XPlaneBuilder device_trace_builder(device_trace);
  device_trace_builder.AddStatValue(
      *device_trace_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(StatType::kDevVendor)),
      tsl::profiler::kDeviceVendorNvidia);

  // Empty default stream
  device_trace_builder.GetOrCreateLine(0);

  tsl::profiler::XLineBuilder line_builder =
      device_trace_builder.GetOrCreateLine(0);
  CreateXEvent(&device_trace_builder, &line_builder, "kernel_name_shortest",
               /*offset_ps=*/10000, /*duration_ps=*/1000,
               {{StatType::kTfOp, "mul_786"},
                {StatType::kKernelDetails, R"MULTI(regs:16
static_shared:0
dynamic_shared:0
grid:1,1,1
block:1,1,1
occ_pct:50.0)MULTI"},
                {StatType::kEquation, ""}});

  CreateXEvent(&device_trace_builder, &line_builder, "kernel_name_middle",
               /*offset_ps=*/20000, /*duration_ps=*/2000,
               {{StatType::kTfOp, "Conv2D"},
                {StatType::kKernelDetails, R"MULTI(regs:32
static_shared:0
dynamic_shared:16384
grid:2,1,1
block:32,1,1
occ_pct=13.0)MULTI"},
                {StatType::kEquation, ""}});

  CreateXEvent(&device_trace_builder, &line_builder,
               "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn",
               /*offset_ps=*/30000, /*duration_ps=*/3000,
               {{StatType::kTfOp, "Einsum_80"},
                {StatType::kKernelDetails, R"MULTI(regs:32
static_shared:0
dynamic_shared:16384
grid:3,1,1
block:64,1,1
occ_pct:25.0)MULTI"},
                {StatType::kEquation, ""}});

  KernelReportMap reports;
  ConvertDeviceTraceXPlaneToKernelReports(*device_trace, {}, &reports);
  KernelStatsDb kernel_stats;
  CopyTopKDurationKernelReportsToDb(reports, &kernel_stats);

  EXPECT_EQ(kernel_stats.reports_size(), 3);

  {
    const auto& kernel = kernel_stats.reports().at(2);
    EXPECT_EQ(kernel.name(), "kernel_name_shortest");
    EXPECT_EQ(kernel.registers_per_thread(), 16);
    EXPECT_EQ(kernel.static_shmem_bytes(), 0);
    EXPECT_EQ(kernel.dynamic_shmem_bytes(), 0);
    EXPECT_EQ(kernel.grid_dim().at(0), 1);
    EXPECT_EQ(kernel.grid_dim().at(1), 1);
    EXPECT_EQ(kernel.grid_dim().at(2), 1);
    EXPECT_EQ(kernel.block_dim().at(0), 1);
    EXPECT_EQ(kernel.block_dim().at(1), 1);
    EXPECT_EQ(kernel.block_dim().at(2), 1);
    EXPECT_EQ(kernel.total_duration_ns(), 1);
    EXPECT_FALSE(kernel.is_kernel_using_tensor_core());
    EXPECT_FALSE(kernel.is_op_tensor_core_eligible());
    EXPECT_EQ(kernel.op_name(), "mul_786");
  }

  {
    const auto& kernel = kernel_stats.reports().at(1);
    EXPECT_EQ(kernel.name(), "kernel_name_middle");
    EXPECT_EQ(kernel.registers_per_thread(), 32);
    EXPECT_EQ(kernel.static_shmem_bytes(), 0);
    EXPECT_EQ(kernel.dynamic_shmem_bytes(), 16384);
    EXPECT_EQ(kernel.grid_dim().at(0), 2);
    EXPECT_EQ(kernel.grid_dim().at(1), 1);
    EXPECT_EQ(kernel.grid_dim().at(2), 1);
    EXPECT_EQ(kernel.block_dim().at(0), 32);
    EXPECT_EQ(kernel.block_dim().at(1), 1);
    EXPECT_EQ(kernel.block_dim().at(2), 1);
    EXPECT_EQ(kernel.total_duration_ns(), 2);
    EXPECT_FALSE(kernel.is_kernel_using_tensor_core());
    EXPECT_TRUE(kernel.is_op_tensor_core_eligible());
    EXPECT_EQ(kernel.op_name(), "Conv2D");
  }

  {
    const auto& kernel = kernel_stats.reports().at(0);
    EXPECT_EQ(kernel.name(), "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn");
    EXPECT_EQ(kernel.registers_per_thread(), 32);
    EXPECT_EQ(kernel.static_shmem_bytes(), 0);
    EXPECT_EQ(kernel.dynamic_shmem_bytes(), 16384);
    EXPECT_EQ(kernel.grid_dim().at(0), 3);
    EXPECT_EQ(kernel.grid_dim().at(1), 1);
    EXPECT_EQ(kernel.grid_dim().at(2), 1);
    EXPECT_EQ(kernel.block_dim().at(0), 64);
    EXPECT_EQ(kernel.block_dim().at(1), 1);
    EXPECT_EQ(kernel.block_dim().at(2), 1);
    EXPECT_EQ(kernel.total_duration_ns(), 3);
    EXPECT_TRUE(kernel.is_kernel_using_tensor_core());
    EXPECT_TRUE(kernel.is_op_tensor_core_eligible());
    EXPECT_EQ(kernel.op_name(), "Einsum_80");
  }
}

TEST(ConvertXplaneToKernelStats, AmdMatrixCoreKernels) {
  XSpace space;
  XPlane* device_trace = space.add_planes();
  tsl::profiler::XPlaneBuilder device_trace_builder(device_trace);
  device_trace_builder.AddStatValue(
      *device_trace_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(StatType::kDevVendor)),
      tsl::profiler::kDeviceVendorAMD);

  tsl::profiler::XLineBuilder line_builder =
      device_trace_builder.GetOrCreateLine(0);
  CreateXEvent(&device_trace_builder, &line_builder,
               "Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI32x32x8x1_SE_K1",
               /*offset_ps=*/10000, /*duration_ps=*/2000,
               {{StatType::kTfOp, "mul_786"},
                {StatType::kKernelDetails, R"MULTI(regs:32
static_shared:0
dynamic_shared:16384
grid:2,1,1
block:64,1,1
occ_pct:25.0)MULTI"},
                {StatType::kEquation, ""}});

  CreateXEvent(&device_trace_builder, &line_builder,
               "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn",
               /*offset_ps=*/20000, /*duration_ps=*/1000,
               {{StatType::kTfOp, "mul_786"},
                {StatType::kKernelDetails, R"MULTI(regs:32
static_shared:0
dynamic_shared:16384
grid:2,1,1
block:64,1,1
occ_pct:25.0)MULTI"},
                {StatType::kEquation, ""}});

  KernelReportMap reports;
  ConvertDeviceTraceXPlaneToKernelReports(*device_trace, {}, &reports);
  KernelStatsDb kernel_stats;
  CopyTopKDurationKernelReportsToDb(reports, &kernel_stats);

  ASSERT_EQ(kernel_stats.reports_size(), 2);

  {
    // Tensile's MatrixInstruction token matches, which also promotes the op to
    // eligible even though "mul_786" is not on the eligibility list.
    const auto& kernel = kernel_stats.reports().at(0);
    EXPECT_EQ(kernel.name(),
              "Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI32x32x8x1_SE_K1");
    EXPECT_TRUE(kernel.is_kernel_using_tensor_core());
    EXPECT_TRUE(kernel.is_op_tensor_core_eligible());
  }

  {
    // The Nvidia patterns are not applied to an AMD plane.
    const auto& kernel = kernel_stats.reports().at(1);
    EXPECT_EQ(kernel.name(), "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn");
    EXPECT_FALSE(kernel.is_kernel_using_tensor_core());
    EXPECT_FALSE(kernel.is_op_tensor_core_eligible());
  }
}

TEST(ConvertXplaneToKernelStats, DropsNonPositiveDurationAndKeepsSubNsSpans) {
  XSpace space;
  XPlane* device_trace = space.add_planes();
  tsl::profiler::XPlaneBuilder device_trace_builder(device_trace);
  device_trace_builder.AddStatValue(
      *device_trace_builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(StatType::kDevVendor)),
      tsl::profiler::kDeviceVendorNvidia);
  tsl::profiler::XLineBuilder line_builder =
      device_trace_builder.GetOrCreateLine(0);

  const absl::string_view kDetails =
      "regs:32 static_shared:0 dynamic_shared:0 grid:1,1,1 block:32,1,1 "
      "occ_pct:50.0";
  CreateXEvent(&device_trace_builder, &line_builder,
               "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn",
               /*offset_ps=*/10000, /*duration_ps=*/10000000,
               {{StatType::kTfOp, "model/dense/MatMul"},
                {StatType::kKernelDetails, kDetails}});
  CreateXEvent(&device_trace_builder, &line_builder,
               "skewed_neg_duration_kernel", /*offset_ps=*/20000,
               /*duration_ps=*/-100000,
               {{StatType::kTfOp, "model/dense/MatMul"},
                {StatType::kKernelDetails, kDetails}});
  CreateXEvent(&device_trace_builder, &line_builder, "zero_duration_kernel",
               /*offset_ps=*/30000, /*duration_ps=*/0,
               {{StatType::kTfOp, "model/dense/MatMul"},
                {StatType::kKernelDetails, kDetails}});
  CreateXEvent(&device_trace_builder, &line_builder, "sub_ns_kernel",
               /*offset_ps=*/40000, /*duration_ps=*/500,
               {{StatType::kTfOp, "model/bias/Add"},
                {StatType::kKernelDetails, kDetails}});

  KernelReportMap reports;
  std::vector<KernelReport> callback_kernels;
  ConvertDeviceTraceXPlaneToKernelReports(
      *device_trace,
      [&](const GpuEventStats&, KernelReport* kernel) {
        callback_kernels.push_back(*kernel);
      },
      &reports);
  ASSERT_EQ(callback_kernels.size(), 2);
  EXPECT_EQ(callback_kernels[0].name(),
            "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn");
  EXPECT_EQ(callback_kernels[0].total_duration_ns(), 10000);
  EXPECT_EQ(callback_kernels[0].min_duration_ns(), 10000);
  EXPECT_EQ(callback_kernels[0].max_duration_ns(), 10000);
  EXPECT_EQ(callback_kernels[1].name(), "sub_ns_kernel");
  EXPECT_EQ(callback_kernels[1].total_duration_ns(), 0);
  EXPECT_EQ(callback_kernels[1].min_duration_ns(), 0);
  EXPECT_EQ(callback_kernels[1].max_duration_ns(), 0);

  KernelStatsDb kernel_stats;
  CopyTopKDurationKernelReportsToDb(reports, &kernel_stats);

  ASSERT_EQ(kernel_stats.reports_size(), 2);
  EXPECT_EQ(kernel_stats.reports(0).name(),
            "volta_fp16_s884gemm_fp16_128x128_ldg8_f2f_tn");
  EXPECT_EQ(kernel_stats.reports(0).total_duration_ns(), 10000);
  EXPECT_EQ(kernel_stats.reports(1).name(), "sub_ns_kernel");
  EXPECT_EQ(kernel_stats.reports(1).total_duration_ns(), 0);
  EXPECT_EQ(kernel_stats.reports(1).occurrences(), 1);

  KernelStatsByOpName by_op = GroupKernelReportsByOpName(kernel_stats);
  ASSERT_TRUE(by_op.contains("model/dense/MatMul"));
  EXPECT_EQ(by_op.at("model/dense/MatMul").total_duration_ns, 10000);
  EXPECT_EQ(by_op.at("model/dense/MatMul").tensor_core_duration_ns, 10000);
}

TEST(ConvertXplaneToKernelStats, GenerateDataTableGuardsZeroOccurrences) {
  KernelStatsDb kernel_stats_db;
  KernelReport* pos_report = kernel_stats_db.add_reports();
  pos_report->set_name("pos_occ_kernel");
  pos_report->set_op_name("op_pos");
  pos_report->set_occurrences(4);
  pos_report->set_total_duration_ns(10000);

  KernelReport* zero_report = kernel_stats_db.add_reports();
  zero_report->set_name("zero_occ_kernel");
  zero_report->set_op_name("op_zero");
  zero_report->set_occurrences(0);
  zero_report->set_total_duration_ns(1000);

  std::unique_ptr<DataTable> table =
      GenerateKernelStatsDataTable(kernel_stats_db);
  ASSERT_EQ(table->GetRows().size(), 2);
  ASSERT_GT(table->GetColumns().size(), 12);
  ASSERT_EQ(table->GetColumns()[12].id, "avg_duration_us");
  const TableCell* pos_avg = table->GetRows()[0]->GetCells()[12];
  const TableCell* zero_avg = table->GetRows()[1]->GetCells()[12];
  ASSERT_EQ(pos_avg->value->GetType(), kNumberTypeCode);
  ASSERT_EQ(zero_avg->value->GetType(), kNumberTypeCode);
  EXPECT_DOUBLE_EQ(static_cast<const NumberValue*>(pos_avg->value.get())
                       ->GetValue(),
                   2.5);
  EXPECT_DOUBLE_EQ(static_cast<const NumberValue*>(zero_avg->value.get())
                       ->GetValue(),
                   0.0);

  const std::string json = KernelStatsToDataTableJson(kernel_stats_db);
  EXPECT_NE(json.find("zero_occ_kernel"), std::string::npos);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
