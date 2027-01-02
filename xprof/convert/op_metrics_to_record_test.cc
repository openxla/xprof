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

#include "xprof/convert/op_metrics_to_record.h"

#include <cstdint>

#include <gtest/gtest.h>
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/roofline_model.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

constexpr double kMaxError = 1E-10;

TEST(OpMetricsToRecordTest, GigaFlopsPerSecondPerCoreNormalizedOnDvfs) {
  OpMetrics metrics;
  metrics.set_time_ps(100);
  metrics.set_normalized_time_ps(200);
  metrics.set_flops_v2(1000);
  metrics.set_occurrences(1);
  metrics.set_num_cores(1);

  // GigaFlopsPerSecondPerCore = (flops_v2 / (time_ps / 1000.0)) = 1000 / 0.1 =
  // 10000. Multiplier = time_ps / normalized_time_ps = 100 / 200 = 0.5.
  // Expected normalized GFLOPS = 10000 * 0.5 = 5000.
  EXPECT_NEAR(5000.0, GigaFlopsPerSecondPerCoreNormalizedOnDvfs(metrics),
              kMaxError);
}

TEST(OpMetricsToRecordTest, GigaFlopsPerSecondPerCoreNormalizedOnDvfsFallback) {
  OpMetrics metrics;
  metrics.set_time_ps(100);
  metrics.set_normalized_time_ps(0);
  metrics.set_flops_v2(1000);
  metrics.set_occurrences(1);
  metrics.set_num_cores(1);

  EXPECT_NEAR(10000.0, GigaFlopsPerSecondPerCoreNormalizedOnDvfs(metrics),
              kMaxError);
}

void AddMemAccess(OpMetrics& metrics, uint32_t space,
                  OpMetrics::MemoryAccessed::OperationType op_type,
                  uint64_t bytes) {
  auto* mem = metrics.add_memory_accessed_breakdown();
  mem->set_memory_space(space);
  mem->set_operation_type(op_type);
  mem->set_bytes_accessed(bytes);
}

PerfEnv MakeTpuPerfEnv(double peak_tflops, double peak_bw_gbps) {
  PerfEnv env;
  env.set_peak_tera_flops_per_second(peak_tflops);
  for (int i = 0; i < 7; ++i) {
    env.add_peak_bws_giga_bytes_per_second(peak_bw_gbps);
  }
  return env;
}

TEST(OpMetricsToRecordTest, SetRooflineMetricsFallsBackWhenNormalizedTimeZero) {
  OpMetrics metrics;
  metrics.set_time_ps(1000000);
  metrics.set_normalized_time_ps(0);
  metrics.set_flops_v2(1000.0);
  metrics.set_bytes_accessed(4096);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::VMEM,
               OpMetrics::MemoryAccessed::READ, 1024);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::VMEM,
               OpMetrics::MemoryAccessed::WRITE, 2048);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::CMEM,
               OpMetrics::MemoryAccessed::READ, 512);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::CMEM,
               OpMetrics::MemoryAccessed::WRITE, 512);

  PerfEnv perf_env = MakeTpuPerfEnv(100.0, 1000.0);
  RunEnvironment run_env;
  run_env.set_hardware_type(HardwareType::TPU);

  roofline_model::RooflineModelRecord unscaled, scaled;
  SetRooflineMetrics(metrics, perf_env, run_env, &unscaled, false);
  SetRooflineMetrics(metrics, perf_env, run_env, &scaled, true);

  EXPECT_GT(scaled.vmem_read_bw(), 0.0);
  EXPECT_GT(scaled.vmem_write_bw(), 0.0);
  EXPECT_GT(scaled.cmem_read_bw(), 0.0);
  EXPECT_GT(scaled.cmem_write_bw(), 0.0);
  EXPECT_NEAR(scaled.vmem_read_bw(), unscaled.vmem_read_bw(), kMaxError);
  EXPECT_NEAR(scaled.vmem_write_bw(), unscaled.vmem_write_bw(), kMaxError);
  EXPECT_NEAR(scaled.cmem_read_bw(), unscaled.cmem_read_bw(), kMaxError);
  EXPECT_NEAR(scaled.cmem_write_bw(), unscaled.cmem_write_bw(), kMaxError);
}

TEST(OpMetricsToRecordTest, SetRooflineMetricsUsesDvfsScaledFlopsForBoundBy) {
  OpMetrics metrics;
  // 0.5x DVFS: 50% unscaled vs 100% DVFS-scaled Compute; 75% HBM.
  metrics.set_time_ps(2000000);
  metrics.set_normalized_time_ps(1000000);
  metrics.set_flops_v2(100000.0);
  metrics.set_bytes_accessed(150000);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::HBM,
               OpMetrics::MemoryAccessed::READ, 150000);
  AddMemAccess(metrics, PerformanceInfo::MemoryAccessed::VMEM,
               OpMetrics::MemoryAccessed::READ, 10000);

  PerfEnv perf_env = MakeTpuPerfEnv(0.1, 100.0);
  RunEnvironment run_env;
  run_env.set_hardware_type(HardwareType::TPU);

  roofline_model::RooflineModelRecord unscaled, scaled;
  SetRooflineMetrics(metrics, perf_env, run_env, &unscaled, false);
  SetRooflineMetrics(metrics, perf_env, run_env, &scaled, true);

  EXPECT_EQ(unscaled.bound_by(), "HBM");
  EXPECT_EQ(scaled.bound_by(), "Compute");
  EXPECT_NEAR(scaled.hbm_bw(), unscaled.hbm_bw(), kMaxError);
  EXPECT_NEAR(scaled.vmem_read_bw(), 2.0 * unscaled.vmem_read_bw(), kMaxError);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
