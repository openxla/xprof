/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xprof/convert/unified_roofline_model_processor.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/op_stats_to_roofline_model.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_profile_processor.h"
#include "xprof/convert/unified_profile_processor_factory.h"
#include "xprof/convert/unified_tools_registration.h"
#include "plugin/xprof/protobuf/flat_op_metrics.pb.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/roofline_model.pb.h"

namespace xprof {
namespace {

using ::tensorflow::profiler::OpMetrics;
using ::tensorflow::profiler::OpMetricsDb;
using ::tensorflow::profiler::OpStats;
using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::ToolOptions;
using ::tensorflow::profiler::XSpace;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

OpStats MakeTpuOpStats() {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(
      tensorflow::profiler::TPU);
  op_stats.mutable_run_environment()->set_device_type("TPU v5");
  op_stats.mutable_run_environment()->set_device_core_count(1);
  tensorflow::profiler::PerfEnv* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(100.0);
  perf_env->set_has_merged_vmem(true);
  for (int i = 0; i < 7; ++i) {
    perf_env->add_peak_bws_giga_bytes_per_second(1000.0);
  }
  return op_stats;
}

template <typename MetricsT>
void AddVmemBreakdown(MetricsT& metrics,
                      typename MetricsT::MemoryAccessed::OperationType op_type,
                      uint64_t bytes) {
  auto* entry = metrics.add_memory_accessed_breakdown();
  entry->set_memory_space(
      tensorflow::profiler::PerformanceInfo::MemoryAccessed::VMEM);
  entry->set_operation_type(op_type);
  entry->set_bytes_accessed(bytes);
}

TEST(UnifiedRooflineModelProcessorTest, MinimalTest) {
  RegisterUnifiedToolRegistrations();
  ToolOptions options;
  std::unique_ptr<UnifiedProfileProcessor> processor =
      UnifiedProfileProcessorFactory::GetInstance().Create("roofline_model",
                                                           options);
  ASSERT_NE(processor, nullptr);

  std::string session_dir = tsl::io::JoinPath(
      testing::TempDir(), "unified_roofline_model_processor_test");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(session_dir));
  std::string xspace_path =
      tsl::io::JoinPath(session_dir, "test_host.xplane.pb");
  XSpace dummy_space;
  ASSERT_OK(WriteBinaryProto(xspace_path, dummy_space));

  std::vector<std::string> xspace_paths = {xspace_path};
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create(xspace_paths, /*xspaces=*/std::nullopt));

  EXPECT_OK(processor->ProcessSession(session_snapshot, options));
  EXPECT_EQ(processor->GetContentType(), "application/json");
  EXPECT_THAT(processor->GetData(), Not(IsEmpty()));
}

TEST(UnifiedRooflineModelProcessorTest, FlatOpMetricsDbTest) {
  RegisterUnifiedToolRegistrations();
  ToolOptions options;
  options["use_flat_metric"] = true;
  options["apply_time_scale_multiplier"] = true;

  std::unique_ptr<UnifiedProfileProcessor> processor =
      UnifiedProfileProcessorFactory::GetInstance().Create("roofline_model",
                                                           options);
  ASSERT_NE(processor, nullptr);

  std::string session_dir = tsl::io::JoinPath(
      testing::TempDir(), "unified_roofline_model_processor_flat_test");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(session_dir));
  std::string xspace_path =
      tsl::io::JoinPath(session_dir, "test_host.xplane.pb");
  XSpace dummy_space;
  ASSERT_OK(WriteBinaryProto(xspace_path, dummy_space));

  std::vector<std::string> xspace_paths = {xspace_path};
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create(xspace_paths, /*xspaces=*/std::nullopt));

  EXPECT_OK(processor->ProcessSession(session_snapshot, options));
  EXPECT_EQ(processor->GetContentType(), "application/json");
  EXPECT_THAT(processor->GetData(), Not(IsEmpty()));
}

// The OpStats combiner always creates the flat op metrics submessage, even when
// flat metrics were not requested and only the legacy `device_op_metrics_db`
// is populated. The processor must not treat the mere presence of an empty
// flat DB as a signal to read from it, or every per-op record is dropped.
TEST(UnifiedRooflineModelProcessorTest,
     UsesLegacyOpMetricsDbWhenFlatDbIsPresentButEmpty) {
  ToolOptions options;  // `use_flat_metric` is not requested.
  UnifiedRooflineModelProcessor processor(options);

  std::string session_dir = tsl::io::JoinPath(
      testing::TempDir(), "unified_roofline_model_processor_legacy_db_test");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(session_dir));
  std::string xspace_path =
      tsl::io::JoinPath(session_dir, "test_host.xplane.pb");
  XSpace dummy_space;
  ASSERT_OK(WriteBinaryProto(xspace_path, dummy_space));
  std::vector<std::string> xspace_paths = {xspace_path};
  ASSERT_OK_AND_ASSIGN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create(xspace_paths, /*xspaces=*/std::nullopt));

  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(
      tensorflow::profiler::TPU);
  OpMetricsDb* device_op_metrics_db = op_stats.mutable_device_op_metrics_db();
  device_op_metrics_db->set_total_time_ps(1000);
  device_op_metrics_db->set_total_op_time_ps(1000);
  OpMetrics* op_metrics = device_op_metrics_db->add_metrics_db();
  op_metrics->set_name("fusion.123");
  op_metrics->set_category("convolution");
  op_metrics->set_occurrences(1);
  op_metrics->set_time_ps(1000);
  op_metrics->set_self_time_ps(1000);
  op_metrics->set_flops(100);
  op_metrics->set_bytes_accessed(10);
  // Present but empty, mirroring the OpStats combiner output.
  op_stats.mutable_flat_device_op_metrics_db();
  ASSERT_TRUE(op_stats.has_flat_device_op_metrics_db());

  ASSERT_OK(
      processor.ProcessCombinedOpStats(session_snapshot, op_stats, options));
  EXPECT_THAT(processor.GetData(), HasSubstr("fusion.123"));
}

TEST(UnifiedRooflineModelProcessorTest,
     RooflineModelOptionsPerfEnvOverrideAppliesToDbAndRecords) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(
      tensorflow::profiler::TPU);
  op_stats.mutable_run_environment()->set_device_type("TPU v4");
  // Set low flop peak in op_stats.perf_env(); the override will raise it.
  op_stats.mutable_perf_env()->set_peak_tera_flops_per_second(1.0);
  op_stats.mutable_perf_env()->add_peak_bws_giga_bytes_per_second(1000.0);

  OpMetricsDb* device_op_metrics_db = op_stats.mutable_device_op_metrics_db();
  device_op_metrics_db->set_total_time_ps(1000000);
  device_op_metrics_db->set_total_op_time_ps(1000000);
  OpMetrics* op = device_op_metrics_db->add_metrics_db();
  op->set_name("fusion.1");
  op->set_category("convolution");
  op->set_occurrences(1);
  op->set_time_ps(1000000);
  op->set_self_time_ps(1000000);
  op->set_flops(10000000);
  op->set_flops_v2(10000000);
  op->set_bytes_accessed(100000);
  auto* hbm_read = op->add_memory_accessed_breakdown();
  hbm_read->set_operation_type(OpMetrics::MemoryAccessed::READ);
  hbm_read->set_memory_space(
      tensorflow::profiler::PerformanceInfo::MemoryAccessed::HBM);
  hbm_read->set_bytes_accessed(100000);

  tensorflow::profiler::PerfEnv override_perf_env;
  override_perf_env.set_peak_tera_flops_per_second(275.0);
  override_perf_env.add_peak_bws_giga_bytes_per_second(1200.0);
  override_perf_env.set_has_merged_vmem(true);
  while (override_perf_env.peak_bws_giga_bytes_per_second_size() <=
         tensorflow::profiler::MEM_BW_TYPE_VMEM_WR) {
    override_perf_env.add_peak_bws_giga_bytes_per_second(0.0);
  }
  override_perf_env.set_peak_bws_giga_bytes_per_second(
      tensorflow::profiler::MEM_BW_TYPE_VMEM_RD, 20000.0);

  tensorflow::profiler::RooflineModelOptions options;
  options.perf_env = &override_perf_env;
  tensorflow::profiler::roofline_model::RooflineModelDatabase db =
      tensorflow::profiler::ConvertOpStatsToRooflineModel(op_stats, options);

  EXPECT_DOUBLE_EQ(db.peak_flop_rate(), 275000.0);
  EXPECT_TRUE(db.has_merged_vmem());
  EXPECT_GT(db.peak_vmem_read_bw(), 0.0);
  ASSERT_GE(db.roofline_model_record_size(), 2);
  EXPECT_EQ(db.roofline_model_record(1).bound_by(), "HBM");
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingPopulatesProgramNormalizedTimeAndScalesOnChipBw) {
  OpStats op_stats = MakeTpuOpStats();

  // Total 1000ns (200ns IDLE), op 800ns, normalized op 400ns -> dvfs = 0.5.
  OpMetricsDb* db = op_stats.mutable_device_op_metrics_db();
  db->set_total_time_ps(1000000);
  db->set_total_op_time_ps(800000);
  db->set_normalized_total_op_time_ps(400000);

  OpMetrics* op = db->add_metrics_db();
  op->set_name("fusion.1");
  op->set_category("convolution");
  op->set_occurrences(1);
  op->set_time_ps(600000);
  op->set_self_time_ps(600000);
  op->set_normalized_time_ps(300000);
  op->set_flops_v2(100000.0);
  op->set_bytes_accessed(4096);
  AddVmemBreakdown(*op, OpMetrics::MemoryAccessed::READ, 2048);
  AddVmemBreakdown(*op, OpMetrics::MemoryAccessed::WRITE, 1024);

  OpMetrics* infeed = db->add_metrics_db();
  infeed->set_name("infeed.1");
  infeed->set_category("infeed");
  infeed->set_occurrences(1);
  infeed->set_time_ps(200000);
  infeed->set_self_time_ps(200000);
  infeed->set_normalized_time_ps(100000);

  for (bool include_infeed : {true, false}) {
    SCOPED_TRACE(include_infeed);
    auto unscaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
        op_stats, {.include_infeed_outfeed = include_infeed,
                   .apply_time_scale_multiplier = false});
    auto scaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
        op_stats, {.include_infeed_outfeed = include_infeed,
                   .apply_time_scale_multiplier = true});
    ASSERT_FALSE(unscaled.roofline_model_record().empty());
    ASSERT_FALSE(scaled.roofline_model_record().empty());
    const auto& pu = unscaled.roofline_model_record(0);
    const auto& ps = scaled.roofline_model_record(0);
    EXPECT_EQ(ps.hlo_category(), "Program");
    EXPECT_GT(ps.vmem_read_bw(), 0.0);
    EXPECT_NEAR(ps.vmem_read_bw(), 2.0 * pu.vmem_read_bw(), 1e-6);
    EXPECT_NEAR(ps.vmem_write_bw(), 2.0 * pu.vmem_write_bw(), 1e-6);
    EXPECT_NEAR(ps.flop_rate_relative_to_hw_limit(),
                2.0 * pu.flop_rate_relative_to_hw_limit(), 1e-6);
  }
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingScalesFlatOpMetricsDbProgramOnChipBw) {
  OpStats op_stats = MakeTpuOpStats();

  // Total 1000ns, op 800ns, normalized op 400ns -> dvfs = 0.5.
  auto* flat_db = op_stats.mutable_flat_device_op_metrics_db();
  flat_db->set_total_time_ps(1000000);
  flat_db->set_total_op_time_ps(800000);
  flat_db->set_normalized_total_op_time_ps(400000);
  auto* flat_op = flat_db->add_op_instances();
  flat_op->set_hlo_name("fusion.1");
  flat_op->set_category("convolution");
  flat_op->set_occurrences(1);
  flat_op->set_time_ps(600000);
  flat_op->set_self_time_ps(600000);
  flat_op->set_normalized_time_ps(300000);
  flat_op->set_flops_v2(100000.0);
  flat_op->set_bytes_accessed(2048);
  AddVmemBreakdown(*flat_op,
                   tensorflow::profiler::FlatOpMetrics::MemoryAccessed::READ,
                   2048);

  auto flat_unscaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
      op_stats, {.include_infeed_outfeed = true,
                 .apply_time_scale_multiplier = false,
                 .use_flat_op_metrics_db = true});
  auto flat_scaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
      op_stats, {.include_infeed_outfeed = true,
                 .apply_time_scale_multiplier = true,
                 .use_flat_op_metrics_db = true});
  ASSERT_FALSE(flat_unscaled.roofline_model_record().empty());
  ASSERT_FALSE(flat_scaled.roofline_model_record().empty());
  EXPECT_GT(flat_scaled.roofline_model_record(0).vmem_read_bw(), 0.0);
  EXPECT_NEAR(flat_scaled.roofline_model_record(0).vmem_read_bw(),
              2.0 * flat_unscaled.roofline_model_record(0).vmem_read_bw(),
              1e-6);
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingAverageStepFallsBackToTimeScaleMultiplier) {
  OpStats op_stats = MakeTpuOpStats();

  // Populate device DB ratio (400ns / 800ns = 0.5) so roofline_model_db sets
  // time_scale_multiplier = 0.5 while complete_db omits normalized op time.
  OpMetricsDb* device_db = op_stats.mutable_device_op_metrics_db();
  device_db->set_total_time_ps(1000000);
  device_db->set_total_op_time_ps(800000);
  device_db->set_normalized_total_op_time_ps(400000);

  OpMetricsDb* complete_db =
      op_stats.mutable_hlo_metrics_db_complete_steps_only();
  complete_db->set_total_time_ps(1000000);
  complete_db->set_total_op_time_ps(800000);
  OpMetrics* step_op = complete_db->add_metrics_db();
  step_op->set_name("fusion.step");
  step_op->set_category("convolution");
  step_op->set_occurrences(1);
  step_op->set_time_ps(600000);
  step_op->set_self_time_ps(600000);
  step_op->set_flops_v2(100000.0);
  step_op->set_bytes_accessed(2048);
  AddVmemBreakdown(*step_op, OpMetrics::MemoryAccessed::READ, 2048);
  OpMetrics* unnormalized_infeed = complete_db->add_metrics_db();
  unnormalized_infeed->set_name("infeed.unnorm");
  unnormalized_infeed->set_category("infeed");
  unnormalized_infeed->set_occurrences(1);
  unnormalized_infeed->set_time_ps(200000);
  unnormalized_infeed->set_self_time_ps(200000);
  // Leave normalized_time_ps == 0 to exercise unnormalized infeed exclusion.

  auto step_unscaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
      op_stats, {.include_infeed_outfeed = false,
                 .apply_time_scale_multiplier = false});
  auto step_scaled = tensorflow::profiler::ConvertOpStatsToRooflineModel(
      op_stats, {.include_infeed_outfeed = false,
                 .apply_time_scale_multiplier = true});
  ASSERT_FALSE(step_unscaled.roofline_model_record().empty());
  ASSERT_FALSE(step_scaled.roofline_model_record().empty());
  const auto& avg_u = step_unscaled.roofline_model_record(
      step_unscaled.roofline_model_record_size() - 1);
  const auto& avg_s = step_scaled.roofline_model_record(
      step_scaled.roofline_model_record_size() - 1);
  ASSERT_EQ(avg_u.record_type(),
            tensorflow::profiler::roofline_model::AVERAGE_STEP);
  ASSERT_EQ(avg_s.record_type(),
            tensorflow::profiler::roofline_model::AVERAGE_STEP);
  EXPECT_GT(avg_s.vmem_read_bw(), 0.0);
  EXPECT_NEAR(avg_s.vmem_read_bw(), 2.0 * avg_u.vmem_read_bw(), 1e-6);
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingClampsInfeedOnlyProgramTimeToZero) {
  OpStats op_stats = MakeTpuOpStats();
  auto roofline_db =
      tensorflow::profiler::InitializeRooflineModelDatabaseFromOpStats(
          op_stats);
  roofline_db.set_time_scale_multiplier(0.5);

  OpMetricsDb infeed_only_db;
  infeed_only_db.set_total_time_ps(200000);
  infeed_only_db.set_total_op_time_ps(200000);
  infeed_only_db.set_normalized_total_op_time_ps(100000);
  OpMetrics* only_infeed = infeed_only_db.add_metrics_db();
  only_infeed->set_name("infeed.only");
  only_infeed->set_category("infeed");
  only_infeed->set_occurrences(1);
  only_infeed->set_time_ps(250000);
  only_infeed->set_normalized_time_ps(150000);

  auto clamped = tensorflow::profiler::GenerateRooflineModelProgramRecord(
      op_stats, infeed_only_db, tensorflow::profiler::roofline_model::ALL,
      /*step_num=*/0, roofline_db,
      {.include_infeed_outfeed = false, .apply_time_scale_multiplier = true});
  EXPECT_EQ(clamped.total_time_in_us(), 0.0);
  EXPECT_EQ(clamped.vmem_read_bw(), 0.0);
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingFallsBackToRawTimeWhenNormalizedInfeedOverExcluded) {
  OpStats op_stats = MakeTpuOpStats();
  auto roofline_db =
      tensorflow::profiler::InitializeRooflineModelDatabaseFromOpStats(
          op_stats);
  roofline_db.set_time_scale_multiplier(0.5);

  // Excluded normalized infeed time exceeds total normalized time while raw
  // total_time_ps remains positive, so normalized_time_ps clamps to 0 and falls
  // back to raw time_ps instead of underflowing.
  OpMetricsDb over_excluded_db;
  over_excluded_db.set_total_time_ps(300000);
  over_excluded_db.set_total_op_time_ps(300000);
  over_excluded_db.set_normalized_total_op_time_ps(150000);
  OpMetrics* compute_op = over_excluded_db.add_metrics_db();
  compute_op->set_name("fusion.rem");
  compute_op->set_category("convolution");
  compute_op->set_occurrences(1);
  compute_op->set_time_ps(100000);
  compute_op->set_self_time_ps(100000);
  compute_op->set_flops_v2(10000.0);
  OpMetrics* heavy_infeed = over_excluded_db.add_metrics_db();
  heavy_infeed->set_name("infeed.heavy");
  heavy_infeed->set_category("infeed");
  heavy_infeed->set_occurrences(1);
  heavy_infeed->set_time_ps(200000);
  heavy_infeed->set_normalized_time_ps(200000);

  auto fallback_unscaled =
      tensorflow::profiler::GenerateRooflineModelProgramRecord(
          op_stats, over_excluded_db, tensorflow::profiler::roofline_model::ALL,
          /*step_num=*/0, roofline_db,
          {.include_infeed_outfeed = false,
           .apply_time_scale_multiplier = false});
  auto fallback_scaled =
      tensorflow::profiler::GenerateRooflineModelProgramRecord(
          op_stats, over_excluded_db, tensorflow::profiler::roofline_model::ALL,
          /*step_num=*/0, roofline_db,
          {.include_infeed_outfeed = false,
           .apply_time_scale_multiplier = true});
  EXPECT_NEAR(fallback_scaled.flop_rate_relative_to_hw_limit(),
              fallback_unscaled.flop_rate_relative_to_hw_limit(), 1e-6);
}

TEST(UnifiedRooflineModelProcessorTest,
     DvfsScalingPreservesPerDbRatioOverDatabaseMultiplier) {
  OpStats op_stats = MakeTpuOpStats();
  auto roofline_db =
      tensorflow::profiler::InitializeRooflineModelDatabaseFromOpStats(
          op_stats);
  roofline_db.set_time_scale_multiplier(0.5);

  // Per-DB ratio is 200ns / 800ns = 0.25, overriding the DB multiplier of 0.5.
  OpMetricsDb custom_ratio_db;
  custom_ratio_db.set_total_time_ps(1000000);
  custom_ratio_db.set_total_op_time_ps(800000);
  custom_ratio_db.set_normalized_total_op_time_ps(200000);
  OpMetrics* custom_op = custom_ratio_db.add_metrics_db();
  custom_op->set_name("fusion.custom_dvfs");
  custom_op->set_category("convolution");
  custom_op->set_occurrences(1);
  custom_op->set_time_ps(800000);
  custom_op->set_self_time_ps(800000);
  custom_op->set_normalized_time_ps(200000);
  custom_op->set_bytes_accessed(2048);
  AddVmemBreakdown(*custom_op, OpMetrics::MemoryAccessed::READ, 2048);

  auto custom_unscaled =
      tensorflow::profiler::GenerateRooflineModelProgramRecord(
          op_stats, custom_ratio_db,
          tensorflow::profiler::roofline_model::PER_STEP, /*step_num=*/1,
          roofline_db,
          {.include_infeed_outfeed = true,
           .apply_time_scale_multiplier = false});
  auto custom_scaled = tensorflow::profiler::GenerateRooflineModelProgramRecord(
      op_stats, custom_ratio_db, tensorflow::profiler::roofline_model::PER_STEP,
      /*step_num=*/1, roofline_db,
      {.include_infeed_outfeed = true, .apply_time_scale_multiplier = true});
  EXPECT_GT(custom_scaled.vmem_read_bw(), 0.0);
  EXPECT_NEAR(custom_scaled.vmem_read_bw(),
              4.0 * custom_unscaled.vmem_read_bw(), 1e-6);
}

TEST(UnifiedRooflineModelProcessorTest,
     ConvertOpMetricsDbToRooflineModelRecordsClampsInfeedOutfeedTime) {
  OpStats op_stats = MakeTpuOpStats();
  auto roofline_db =
      tensorflow::profiler::InitializeRooflineModelDatabaseFromOpStats(
          op_stats);

  // OpMetricsDb where excluded infeed inclusive time (250000) exceeds
  // db.total_time_ps() (200000), while excluded normalized time (50000) is
  // smaller than total_time_ps * dvfs_ratio (100000). Both total_time_ps and
  // Program normalized_time_ps must clamp to 0 without uint64_t underflow.
  OpMetricsDb clamped_db;
  clamped_db.set_total_time_ps(200000);
  clamped_db.set_total_op_time_ps(200000);
  clamped_db.set_normalized_total_op_time_ps(100000);
  OpMetrics* compute_op = clamped_db.add_metrics_db();
  compute_op->set_name("fusion.compute");
  compute_op->set_category("convolution");
  compute_op->set_occurrences(1);
  compute_op->set_time_ps(100000);
  compute_op->set_self_time_ps(100000);
  compute_op->set_flops_v2(10000.0);
  compute_op->set_bytes_accessed(2048);
  AddVmemBreakdown(*compute_op, OpMetrics::MemoryAccessed::READ, 2048);
  OpMetrics* infeed_op = clamped_db.add_metrics_db();
  infeed_op->set_name("infeed.excess");
  infeed_op->set_category("infeed");
  infeed_op->set_occurrences(1);
  infeed_op->set_time_ps(250000);
  infeed_op->set_self_time_ps(250000);
  infeed_op->set_normalized_time_ps(50000);

  auto records = tensorflow::profiler::ConvertOpMetricsDbToRooflineModelRecords(
      op_stats, clamped_db, tensorflow::profiler::roofline_model::ALL,
      /*step_num=*/0, roofline_db,
      {.include_infeed_outfeed = false, .apply_time_scale_multiplier = true});
  ASSERT_EQ(records.size(), 2);
  EXPECT_EQ(records[0].hlo_category(), "Program");
  EXPECT_DOUBLE_EQ(records[0].total_time_in_us(), 0.0);
  EXPECT_DOUBLE_EQ(records[0].vmem_read_bw(), 0.0);
  EXPECT_EQ(records[1].hlo_name(), "fusion.compute");
  EXPECT_DOUBLE_EQ(records[1].total_time_in_percentage(), 0.0);
  EXPECT_DOUBLE_EQ(records[1].total_self_time_as_fraction(), 0.0);
  EXPECT_DOUBLE_EQ(records[1].cumulative_total_self_time_as_fraction(), 0.0);

  // Also verify normal (non-clamped) exclusion computes exact fractions.
  OpMetricsDb normal_db;
  normal_db.set_total_time_ps(500000);
  normal_db.set_total_op_time_ps(500000);
  OpMetrics* normal_compute = normal_db.add_metrics_db();
  normal_compute->set_name("fusion.normal");
  normal_compute->set_category("convolution");
  normal_compute->set_occurrences(1);
  normal_compute->set_time_ps(100000);
  normal_compute->set_self_time_ps(100000);
  OpMetrics* normal_infeed = normal_db.add_metrics_db();
  normal_infeed->set_name("infeed.normal");
  normal_infeed->set_category("infeed");
  normal_infeed->set_occurrences(1);
  normal_infeed->set_time_ps(100000);
  normal_infeed->set_self_time_ps(100000);

  auto normal_records =
      tensorflow::profiler::ConvertOpMetricsDbToRooflineModelRecords(
          op_stats, normal_db, tensorflow::profiler::roofline_model::ALL,
          /*step_num=*/0, roofline_db, {.include_infeed_outfeed = false});
  ASSERT_EQ(normal_records.size(), 2);
  EXPECT_DOUBLE_EQ(normal_records[1].total_time_in_percentage(), 0.25);
  EXPECT_DOUBLE_EQ(normal_records[1].total_self_time_as_fraction(), 0.25);
  EXPECT_DOUBLE_EQ(normal_records[1].cumulative_total_self_time_as_fraction(),
                   0.25);

  // Also verify FlatOpMetricsDb clamps without uint64_t underflow.
  tensorflow::profiler::FlatOpMetricsDb flat_clamped_db;
  flat_clamped_db.set_total_time_ps(200000);
  flat_clamped_db.set_total_op_time_ps(200000);
  auto* flat_compute = flat_clamped_db.add_op_instances();
  flat_compute->set_hlo_name("fusion.flat");
  flat_compute->set_category("convolution");
  flat_compute->set_occurrences(1);
  flat_compute->set_time_ps(100000);
  flat_compute->set_self_time_ps(100000);
  auto* flat_infeed = flat_clamped_db.add_op_instances();
  flat_infeed->set_hlo_name("infeed.flat");
  flat_infeed->set_category("infeed");
  flat_infeed->set_occurrences(1);
  flat_infeed->set_time_ps(250000);
  flat_infeed->set_self_time_ps(250000);

  auto flat_records =
      tensorflow::profiler::ConvertOpMetricsDbToRooflineModelRecords(
          op_stats, flat_clamped_db, tensorflow::profiler::roofline_model::ALL,
          /*step_num=*/0, roofline_db, {.include_infeed_outfeed = false});
  ASSERT_EQ(flat_records.size(), 2);
  EXPECT_EQ(flat_records[0].hlo_category(), "Program");
  EXPECT_DOUBLE_EQ(flat_records[0].total_time_in_us(), 0.0);
  EXPECT_EQ(flat_records[1].hlo_name(), "fusion.flat");
  EXPECT_DOUBLE_EQ(flat_records[1].total_time_in_percentage(), 0.0);
  EXPECT_DOUBLE_EQ(flat_records[1].total_self_time_as_fraction(), 0.0);
  EXPECT_DOUBLE_EQ(flat_records[1].cumulative_total_self_time_as_fraction(),
                   0.0);
}

TEST(UnifiedRooflineModelProcessorTest,
     PopulatesBothCmemAndVmemPeakBandwidthsIndependently) {
  OpStats op_stats;
  op_stats.mutable_run_environment()->set_hardware_type(
      tensorflow::profiler::TPU);
  auto* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(200.0);
  perf_env->set_has_cmem(true);
  perf_env->set_has_merged_vmem(true);
  for (double bw : {800.0, 0.0, 0.0, 2000.0, 1000.0, 3000.0, 1500.0}) {
    perf_env->add_peak_bws_giga_bytes_per_second(bw);
  }
  auto db = tensorflow::profiler::InitializeRooflineModelDatabaseFromOpStats(
      op_stats);
  EXPECT_TRUE(db.has_cmem());
  EXPECT_TRUE(db.has_merged_vmem());
  EXPECT_GT(db.peak_cmem_read_bw(), 0.0);
  EXPECT_GT(db.peak_cmem_write_bw(), 0.0);
  EXPECT_GT(db.peak_vmem_read_bw(), 0.0);
  EXPECT_GT(db.peak_vmem_write_bw(), 0.0);
}

}  // namespace
}  // namespace xprof
