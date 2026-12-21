// Copyright 2026 The TensorFlow Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
#include "xprof/convert/op_stats_to_overview_page.h"

#include <cstdint>
#include <memory>

#include "google/protobuf/any.pb.h"
#include "net/proto2/contrib/parse_proto/parse_text_proto.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xprof/convert/data_table_utils.h"
#include "plugin/xprof/protobuf/flat_op_metrics.pb.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/overview_page.pb.h"
#include "plugin/xprof/protobuf/power_metrics.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "xprof/utils/op_metrics_db_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::google::protobuf::contrib::parse_proto::ParseTextProtoOrDie;
using ::testing::Contains;
using ::testing::Key;
using ::testing::Not;
using ::testing::Pair;

TEST(OpStatsToOverviewPageTest, TpuDutyCycle) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_device_op_metrics_db()->set_busy_time_ps(70);
  op_stats.mutable_device_op_metrics_db()->set_idle_time_ps(30);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_DOUBLE_EQ(overview_page.analysis().device_duty_cycle_percent(), 70.0);
}

TEST(OpStatsToOverviewPageTest,
     TpuDutyCycleUsesHardwareTypeWhenDeviceTypeIsUnrecognized) {
  OpStats op_stats;
  // A device type string that does not contain "TPU".
  op_stats.mutable_run_environment()->set_device_type("SomeAccelerator");
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  op_stats.mutable_device_op_metrics_db()->set_busy_time_ps(70);
  op_stats.mutable_device_op_metrics_db()->set_idle_time_ps(30);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_EQ(overview_page.run_environment().device_type(), "SomeAccelerator");
  EXPECT_DOUBLE_EQ(overview_page.analysis().device_duty_cycle_percent(), 70.0);
}

TEST(OpStatsToOverviewPageTest, GenerateInferenceLatencyDataTable_AverageBug) {
  OverviewInferenceLatency result;
  result.add_percentile_numbers(50.0);

  // Average
  auto* avg = result.add_latency_breakdowns();
  avg->set_device_latency_us(2000);  // 2.0 ms
  avg->set_host_latency_us(3000);
  avg->set_communication_latency_us(1000);
  avg->set_total_latency_us(6000);

  // Median
  auto* median = result.add_latency_breakdowns();
  median->set_device_latency_us(1000);  // 1.0 ms
  median->set_host_latency_us(2000);
  median->set_communication_latency_us(500);
  median->set_total_latency_us(3500);

  std::unique_ptr<DataTable> data_table =
      GenerateInferenceLatencyDataTable(result);
  auto rows = data_table->GetRows();
  ASSERT_EQ(rows.size(), 2);

  // Row 0 is "Avg"
  auto cells_avg = rows[0]->GetCells();
  EXPECT_EQ(cells_avg[0]->GetCellValueStr(), "Avg");

  // Device Time
  ASSERT_EQ(cells_avg[2]->value->GetType(), kNumberTypeCode);
  double device_time_ms =
      static_cast<const NumberValue*>(cells_avg[2]->value.get())->GetValue();

  // Expect Average (2.0 ms), not Median (1.0 ms)
  EXPECT_DOUBLE_EQ(device_time_ms, 2.0);
}

TEST(OpStatsToOverviewPageTest, HighConfidenceTpuDutyCycle) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_device_op_metrics_db()->set_busy_time_ps(70);
  op_stats.mutable_device_op_metrics_db()->set_idle_time_ps(30);

  // Set high-confidence metrics
  op_stats.mutable_device_op_metrics_db()->set_busy_time_high_confidence_ps(60);
  op_stats.mutable_device_op_metrics_db()->set_idle_time_high_confidence_ps(20);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  // Still standard Duty Cycle is 70%
  EXPECT_DOUBLE_EQ(overview_page.analysis().device_duty_cycle_percent(), 70.0);
  // HC Duty Cycle is 60 / (60 + 20) = 75%
  EXPECT_DOUBLE_EQ(
      overview_page.analysis().device_duty_cycle_high_confidence_percent(),
      75.0);
  EXPECT_DOUBLE_EQ(overview_page.analysis().idle_time_high_confidence_ps(),
                   20.0);

  auto data_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(data_table, nullptr);
  EXPECT_TRUE(data_table->GetCustomProperties().contains(
      "device_duty_cycle_high_confidence_percent"));
  EXPECT_TRUE(data_table->GetCustomProperties().contains(
      "idle_time_high_confidence_ps"));
}

TEST(OpStatsToOverviewPageTest, HighConfidenceZeroTimeTest) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_device_op_metrics_db()->set_busy_time_high_confidence_ps(0);
  op_stats.mutable_device_op_metrics_db()->set_idle_time_high_confidence_ps(0);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);
  EXPECT_DOUBLE_EQ(
      overview_page.analysis().device_duty_cycle_high_confidence_percent(),
      0.0);
}

TEST(OpStatsToOverviewPageTest, TpuActiveTimesAndSparseCoreStepAverages) {
  constexpr uint64_t kPicosPerMilli = 1000000000;
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_run_environment()->set_hardware_type(TPU);
  PerCoreStepInfo& per_core_step_info =
      *op_stats.mutable_step_db()->add_step_sequence();
  per_core_step_info.set_step_num(1);
  auto& step_info_per_core = *per_core_step_info.mutable_step_info_per_core();

  StepInfoResult& tc_step_info = step_info_per_core[/*core_id=*/1];
  tc_step_info.set_step_num(1);
  tc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  TpuStepBreakdown tc_breakdown;
  tc_breakdown.set_tc_busy_ps(600 * kPicosPerMilli);
  tc_step_info.mutable_step_breakdown()->PackFrom(tc_breakdown);

  StepInfoResult& sc_step_info =
      step_info_per_core[/*core_id=*/kSparseCoreIndexStart + 1];
  sc_step_info.set_step_num(1);
  sc_step_info.set_duration_ps(1000 * kPicosPerMilli);
  SparseCoreStepBreakdown sc_breakdown;
  sc_breakdown.set_sc_busy_ps(700 * kPicosPerMilli);
  sc_breakdown.set_sc_infeed_ps(100 * kPicosPerMilli);
  sc_breakdown.set_sc_idle_ps(200 * kPicosPerMilli);
  sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  const OverviewPageAnalysis& analysis = overview_page.analysis();
  EXPECT_DOUBLE_EQ(analysis.tc_active_time_ms_average(), 600.0);
  EXPECT_DOUBLE_EQ(analysis.sc_active_time_ms_average(), 700.0);
  EXPECT_DOUBLE_EQ(analysis.active_step_time_ms_average(), 700.0);
  EXPECT_DOUBLE_EQ(analysis.sc_step_time_ms_average(), 1000.0);
  EXPECT_DOUBLE_EQ(analysis.sc_infeed_time_ms_avg(), 100.0);
  EXPECT_DOUBLE_EQ(analysis.sc_outfeed_time_ms_avg(), 0.0);
  EXPECT_DOUBLE_EQ(analysis.sc_idle_time_ms_avg(), 200.0);

  auto data_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_EQ(properties.at("tc_active_ms_average"), "600.00");
  EXPECT_EQ(properties.at("sc_active_ms_average"), "700.00");
  EXPECT_EQ(properties.at("active_steptime_ms_average"), "700.00");
  EXPECT_EQ(properties.at("sc_steptime_average"), "1000.0");
}

TEST(OpStatsToOverviewPageTest, HardwareUtilizationUnavailableWithoutCounters) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_TRUE(overview_page.analysis().hardware_utilization_unavailable());
  auto data_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_EQ(properties.at("hardware_utilization_unavailable"), "true");
  // The MXU value keeps its old format. Readers use the new flag to tell an
  // unknown value from a measured zero.
  EXPECT_EQ(properties.at("mxu_utilization_percent"), "0.0%");
}

TEST(OpStatsToOverviewPageTest, HardwareUtilizationAvailableForMeasuredZero) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(0.0);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_FALSE(overview_page.analysis().hardware_utilization_unavailable());
  auto data_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_EQ(properties.at("hardware_utilization_unavailable"), "false");
  EXPECT_EQ(properties.at("mxu_utilization_percent"), "0.0%");
}

TEST(OpStatsToOverviewPageTest, HardwareUtilizationAvailableForMeasuredValue) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("TPU");
  op_stats.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(42.5);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_FALSE(overview_page.analysis().hardware_utilization_unavailable());
  auto data_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_EQ(properties.at("hardware_utilization_unavailable"), "false");
  EXPECT_EQ(properties.at("mxu_utilization_percent"), "42.5%");
}

TEST(OpStatsToOverviewPageTest, TpuAnalysisPropertiesOmitUnsetHardwareFlag) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type("TPU");

  auto data_table = GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_THAT(properties,
              Not(Contains(Key("hardware_utilization_unavailable"))));
  EXPECT_THAT(properties, Contains(Key("mxu_utilization_percent")));
  EXPECT_THAT(properties, Contains(Key("hbm_utilization_percent")));
}

TEST(OpStatsToOverviewPageTest, GpuAnalysisPropertiesOmitUnsetHardwareFlag) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type("GPU");

  auto data_table = GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  const auto& properties = data_table->GetCustomProperties();
  EXPECT_THAT(properties,
              Not(Contains(Key("hardware_utilization_unavailable"))));
  EXPECT_THAT(properties, Contains(Key("mxu_utilization_percent")));
  EXPECT_THAT(properties, Contains(Key("hbm_utilization_percent")));
}

TEST(OpStatsToOverviewPageTest, AnalysisPropertiesPrintSetHardwareFlag) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type("TPU");

  overview_page.mutable_analysis()->set_hardware_utilization_unavailable(false);
  auto false_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(false_table, nullptr);
  EXPECT_EQ(
      false_table->GetCustomProperties().at("hardware_utilization_unavailable"),
      "false");

  overview_page.mutable_analysis()->set_hardware_utilization_unavailable(true);
  auto true_table = GenerateAnalysisResultDataTable(overview_page);
  ASSERT_NE(true_table, nullptr);
  EXPECT_EQ(
      true_table->GetCustomProperties().at("hardware_utilization_unavailable"),
      "true");
}

TEST(OpStatsToOverviewPageTest, RooflineMetrics) {
  OpStats op_stats;
  OpMetricsDb* hlo_db = op_stats.mutable_hlo_metrics_db_complete_steps_only();
  hlo_db->set_total_time_ps(1000000);  // 1 us

  OpMetrics* metrics = hlo_db->add_metrics_db();
  metrics->set_occurrences(1);
  metrics->set_category("convolution");
  metrics->set_flops_v2(1000);
  metrics->set_time_ps(1000000);

  auto* breakdown = metrics->add_memory_accessed_breakdown();
  breakdown->set_memory_space(1);  // HBM
  breakdown->set_operation_type(OpMetrics::MemoryAccessed::READ);
  breakdown->set_bytes_accessed(500);

  breakdown = metrics->add_memory_accessed_breakdown();
  breakdown->set_memory_space(1);  // HBM
  breakdown->set_operation_type(OpMetrics::MemoryAccessed::WRITE);
  breakdown->set_bytes_accessed(500);

  OverviewPageAnalysis analysis;
  ComputeTpuAnalysisResult(op_stats, &analysis, TpuPerformanceLimits{2.0, 2.0});

  EXPECT_DOUBLE_EQ(
      analysis.flop_rate_utilization_relative_to_roofline_percent(), 50.0);
  EXPECT_DOUBLE_EQ(
      analysis.memory_bw_utilization_relative_to_hw_limit_percent(), 50.0);
}

TEST(OpStatsToOverviewPageTest, RooflineMetrics_FilteringAndAggregation) {
  OpStats op_stats;
  OpMetricsDb* hlo_db = op_stats.mutable_hlo_metrics_db_complete_steps_only();
  hlo_db->set_total_time_ps(2000000);  // 2 us

  // Valid Op 1
  OpMetrics* metrics1 = hlo_db->add_metrics_db();
  metrics1->set_occurrences(1);
  metrics1->set_category("convolution");
  metrics1->set_flops_v2(1000);
  metrics1->set_time_ps(1000000);
  auto* breakdown1 = metrics1->add_memory_accessed_breakdown();
  breakdown1->set_memory_space(1);  // HBM
  breakdown1->set_operation_type(OpMetrics::MemoryAccessed::READ);
  breakdown1->set_bytes_accessed(500);
  breakdown1 = metrics1->add_memory_accessed_breakdown();
  breakdown1->set_memory_space(1);  // HBM
  breakdown1->set_operation_type(OpMetrics::MemoryAccessed::WRITE);
  breakdown1->set_bytes_accessed(500);

  // Filtered Op (while)
  OpMetrics* metrics2 = hlo_db->add_metrics_db();
  metrics2->set_occurrences(1);
  metrics2->set_category("while");
  metrics2->set_flops_v2(5000);
  metrics2->set_time_ps(5000000);

  // Ignored Op (0 occurrences)
  OpMetrics* metrics3 = hlo_db->add_metrics_db();
  metrics3->set_occurrences(0);
  metrics3->set_category("convolution");
  metrics3->set_flops_v2(2000);

  // Valid Op 2
  OpMetrics* metrics4 = hlo_db->add_metrics_db();
  metrics4->set_occurrences(1);
  metrics4->set_category("convolution");
  metrics4->set_flops_v2(1000);
  metrics4->set_time_ps(1000000);
  auto* breakdown4 = metrics4->add_memory_accessed_breakdown();
  breakdown4->set_memory_space(1);  // HBM
  breakdown4->set_operation_type(OpMetrics::MemoryAccessed::READ);
  breakdown4->set_bytes_accessed(500);
  breakdown4 = metrics4->add_memory_accessed_breakdown();
  breakdown4->set_memory_space(1);  // HBM
  breakdown4->set_operation_type(OpMetrics::MemoryAccessed::WRITE);
  breakdown4->set_bytes_accessed(500);

  OverviewPageAnalysis analysis;
  ComputeTpuAnalysisResult(op_stats, &analysis, TpuPerformanceLimits{2.0, 2.0});

  EXPECT_DOUBLE_EQ(
      analysis.flop_rate_utilization_relative_to_roofline_percent(), 50.0);
  EXPECT_DOUBLE_EQ(
      analysis.memory_bw_utilization_relative_to_hw_limit_percent(), 50.0);
}

TEST(OpStatsToOverviewPageTest, RooflineMetrics_MemoryBound) {
  OpStats op_stats;
  OpMetricsDb* hlo_db = op_stats.mutable_hlo_metrics_db_complete_steps_only();
  hlo_db->set_total_time_ps(1000000);  // 1 us

  OpMetrics* metrics = hlo_db->add_metrics_db();
  metrics->set_occurrences(1);
  metrics->set_category("convolution");
  metrics->set_flops_v2(500);  // Low FLOPs
  metrics->set_time_ps(1000000);

  auto* breakdown = metrics->add_memory_accessed_breakdown();
  breakdown->set_memory_space(1);  // HBM
  breakdown->set_operation_type(OpMetrics::MemoryAccessed::READ);
  breakdown->set_bytes_accessed(1000);  // High bytes

  breakdown = metrics->add_memory_accessed_breakdown();
  breakdown->set_memory_space(1);  // HBM
  breakdown->set_operation_type(OpMetrics::MemoryAccessed::WRITE);
  breakdown->set_bytes_accessed(1000);

  OverviewPageAnalysis analysis;
  ComputeTpuAnalysisResult(op_stats, &analysis, TpuPerformanceLimits{2.0, 4.0});

  EXPECT_DOUBLE_EQ(
      analysis.flop_rate_utilization_relative_to_roofline_percent(), 50.0);
  EXPECT_DOUBLE_EQ(
      analysis.memory_bw_utilization_relative_to_hw_limit_percent(), 50.0);
}

TEST(OpStatsToOverviewPageTest, ComputeAnalysisResult_FlatDeviceOpMetricsDb) {
  OpStats op_stats = ParseTextProtoOrDie(R"pb(
    flat_device_op_metrics_db {
      total_time_ps: 1000000
      total_op_time_ps: 800000
      precision_stats {
        compute_16bit_ps: 600000
        compute_32bit_ps: 200000
      }
      op_instances {
        hlo_name: "op1"
        category: "convolution"
        occurrences: 1
        self_time_ps: 500000
        time_ps: 500000
        flops_v2: 1000
        is_eager: true
      }
      op_instances {
        hlo_name: "op2"
        category: "outside_compilation"
        provenance: "outside_compilation_tag:XlaSendToHost"
        occurrences: 1
        self_time_ps: 300000
        time_ps: 300000
        flops_v2: 500
        is_eager: false
      }
    }
    host_op_metrics_db {
      total_time_ps: 1000000
      total_op_time_ps: 200000
      metrics_db {
        name: "host_op"
        occurrences: 2
        self_time_ps: 200000
        is_eager: true
      }
    }
  )pb");

  OverviewPageAnalysis analysis =
      ComputeAnalysisResult(op_stats, /*use_flat_op_metrics_db=*/true);

  EXPECT_EQ(analysis.top_device_ops_size(), 2);
  EXPECT_EQ(analysis.top_device_ops(0).name(), "op1");
  EXPECT_DOUBLE_EQ(analysis.device_compute_16bit_percent(), 75.0);
  EXPECT_DOUBLE_EQ(analysis.device_compute_32bit_percent(), 25.0);
  // Total device ops = 2, total host ops = 2, total = 4
  EXPECT_DOUBLE_EQ(analysis.device_tf_op_percent(), 50.0);
  EXPECT_DOUBLE_EQ(analysis.host_tf_op_percent(), 50.0);
  // Device op time eager: 500000 / 800000 = 62.5%
  EXPECT_DOUBLE_EQ(analysis.device_op_time_eager_percent(), 62.5);
  // Device outside compilation: 300000 / 800000 = 37.5%
  EXPECT_DOUBLE_EQ(analysis.device_op_time_outside_compilation_percent(), 37.5);
}

TEST(OpStatsToOverviewPageTest, ComputeTpuAnalysisResult_FlatMetrics) {
  OpStats op_stats = ParseTextProtoOrDie(R"pb(
    flat_device_op_metrics_db {
      busy_time_ps: 800000
      idle_time_ps: 200000
      busy_time_high_confidence_ps: 900000
      idle_time_high_confidence_ps: 100000
      total_time_ps: 1000000
      total_op_time_ps: 800000
    }
    flat_hlo_metrics_db_complete_steps_only {
      total_time_ps: 1000000
      op_instances {
        occurrences: 1
        category: "convolution"
        flops_v2: 1000
        time_ps: 1000000
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: READ
          bytes_accessed: 500
        }
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: WRITE
          bytes_accessed: 500
        }
      }
      # Fusion child: its flops/bytes are already included in the parent, so it
      # must not be counted again in the roofline.
      op_instances {
        occurrences: 1
        category: "add"
        is_fusion_child: true
        flops_v2: 1000
        time_ps: 1000000
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: READ
          bytes_accessed: 500
        }
      }
    }
  )pb");

  OverviewPageAnalysis analysis;
  ComputeTpuAnalysisResult(op_stats, &analysis, TpuPerformanceLimits{2.0, 2.0},
                           /*use_flat_op_metrics_db=*/true);

  EXPECT_DOUBLE_EQ(analysis.device_duty_cycle_percent(), 80.0);
  EXPECT_DOUBLE_EQ(analysis.device_idle_time_percent(), 20.0);
  // High-confidence values are distinct from the regular ones above, so these
  // fail if the wrong pair of fields is read.
  EXPECT_DOUBLE_EQ(analysis.device_duty_cycle_high_confidence_percent(), 90.0);
  EXPECT_DOUBLE_EQ(analysis.idle_time_high_confidence_ps(), 100000);
  EXPECT_DOUBLE_EQ(
      analysis.flop_rate_utilization_relative_to_roofline_percent(), 50.0);
  EXPECT_DOUBLE_EQ(
      analysis.memory_bw_utilization_relative_to_hw_limit_percent(), 50.0);
}

TEST(OpStatsToOverviewPageTest, GpuPowerMetricsPopulatedInDataTable) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_device_type("Nvidia GPU (Blackwell)");
  PowerComponentMetrics* gpu_power = op_stats.mutable_run_environment()
                                         ->mutable_power_metrics()
                                         ->add_power_component_metrics();
  gpu_power->set_component_name("GPU");
  gpu_power->set_avg_power(500.0);
  gpu_power->set_max_power(600.0);

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);
  std::unique_ptr<DataTable> data_table =
      GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  EXPECT_THAT(
      data_table->GetCustomProperties(),
      Contains(Pair("power_metrics",
                    "Avg Power:##GPU: 500.00W####Max Power:##GPU: 600.00W")));
}

TEST(OpStatsToOverviewPageTest, GpuPowerMetricsMultipleComponentsInDataTable) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type(
      "Nvidia GPU (Blackwell)");
  PowerComponentMetrics* gpu_power = overview_page.mutable_run_environment()
                                         ->mutable_power_metrics()
                                         ->add_power_component_metrics();
  gpu_power->set_component_name("GPU");
  gpu_power->set_avg_power(500.0);
  gpu_power->set_max_power(600.0);
  PowerComponentMetrics* hbm_power = overview_page.mutable_run_environment()
                                         ->mutable_power_metrics()
                                         ->add_power_component_metrics();
  hbm_power->set_component_name("HBM");
  hbm_power->set_avg_power(120.5);
  hbm_power->set_max_power(150.25);

  std::unique_ptr<DataTable> data_table =
      GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  EXPECT_THAT(data_table->GetCustomProperties(),
              Contains(Pair("power_metrics",
                            "Avg Power:##GPU: 500.00W##HBM: 120.50W####"
                            "Max Power:##GPU: 600.00W##HBM: 150.25W")));
}

TEST(OpStatsToOverviewPageTest,
     GpuPowerMetricsSanitizesDelimiterInComponentName) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type(
      "Nvidia GPU (Blackwell)");
  PowerComponentMetrics* gpu_power = overview_page.mutable_run_environment()
                                         ->mutable_power_metrics()
                                         ->add_power_component_metrics();
  gpu_power->set_component_name("GPU##Injected");
  gpu_power->set_avg_power(500.0);
  gpu_power->set_max_power(600.0);

  std::unique_ptr<DataTable> data_table =
      GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  EXPECT_THAT(data_table->GetCustomProperties(),
              Contains(Pair("power_metrics",
                            "Avg Power:##GPUInjected: 500.00W####Max Power:##"
                            "GPUInjected: 600.00W")));
}

TEST(OpStatsToOverviewPageTest, GpuPowerMetricsOmittedWhenAbsent) {
  OverviewPage overview_page;
  overview_page.mutable_run_environment()->set_device_type(
      "Nvidia GPU (Blackwell)");

  std::unique_ptr<DataTable> data_table =
      GenerateAnalysisResultDataTable(overview_page);

  ASSERT_NE(data_table, nullptr);
  EXPECT_THAT(data_table->GetCustomProperties(),
              Not(Contains(Key("power_metrics"))));
}

TEST(OpStatsToOverviewPageTest,
     ConvertOpStatsToOverviewPagePopulatesTpuRooflineFromPerfEnv) {
  OpStats op_stats = ParseTextProtoOrDie(R"pb(
    run_environment { device_type: "TPU" }
    perf_env {
      peak_tera_flops_per_second: 0.002
      peak_bws_giga_bytes_per_second: 2.0
    }
    hlo_metrics_db_complete_steps_only {
      total_time_ps: 1000000
      metrics_db {
        occurrences: 1
        category: "convolution"
        flops_v2: 1000
        time_ps: 1000000
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: READ
          bytes_accessed: 500
        }
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: WRITE
          bytes_accessed: 500
        }
      }
    }
  )pb");

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .flop_rate_utilization_relative_to_roofline_percent(),
                   50.0);
  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .memory_bw_utilization_relative_to_hw_limit_percent(),
                   50.0);
}

TEST(OpStatsToOverviewPageTest,
     ConvertOpStatsToOverviewPageZeroRooflineWithoutPerfEnv) {
  OpStats op_stats = ParseTextProtoOrDie(R"pb(
    run_environment { device_type: "TPU" }
    hlo_metrics_db_complete_steps_only {
      total_time_ps: 1000000
      metrics_db {
        occurrences: 1
        category: "convolution"
        flops_v2: 1000
        time_ps: 1000000
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: READ
          bytes_accessed: 500
        }
      }
    }
  )pb");

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .flop_rate_utilization_relative_to_roofline_percent(),
                   0.0);
  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .memory_bw_utilization_relative_to_hw_limit_percent(),
                   0.0);
}

TEST(OpStatsToOverviewPageTest,
     ConvertOpStatsToOverviewPageZeroRooflineWithoutPeakFlops) {
  OpStats op_stats = ParseTextProtoOrDie(R"pb(
    run_environment { device_type: "TPU" }
    perf_env { peak_bws_giga_bytes_per_second: 2.0 }
    hlo_metrics_db_complete_steps_only {
      total_time_ps: 1000000
      metrics_db {
        occurrences: 1
        category: "convolution"
        flops_v2: 1000
        time_ps: 1000000
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: READ
          bytes_accessed: 500
        }
        memory_accessed_breakdown {
          memory_space: 1
          operation_type: WRITE
          bytes_accessed: 500
        }
      }
    }
  )pb");

  OverviewPage overview_page = ConvertOpStatsToOverviewPage(op_stats);

  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .flop_rate_utilization_relative_to_roofline_percent(),
                   0.0);
  EXPECT_DOUBLE_EQ(overview_page.analysis()
                       .memory_bw_utilization_relative_to_hw_limit_percent(),
                   0.0);
}

TEST(OpStatsToOverviewPageTest,
     GenerateInferenceLatencyDataTableSetsSessionsPerSecond) {
  OverviewInferenceLatency with_throughput;
  with_throughput.set_sessions_per_second(7.54);

  std::unique_ptr<DataTable> table_with =
      GenerateInferenceLatencyDataTable(with_throughput);
  EXPECT_EQ(table_with->GetCustomProperties().at("sessionsPerSecond"), "7.5");

  OverviewInferenceLatency without_throughput;
  std::unique_ptr<DataTable> table_without =
      GenerateInferenceLatencyDataTable(without_throughput);
  EXPECT_THAT(table_without->GetCustomProperties(),
              Not(Contains(Key("sessionsPerSecond"))));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
