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

#include "xprof/convert/op_stats_combiner.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/util/message_differencer.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/kernel_stats.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/power_metrics.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "xprof/utils/step_intersection.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::proto_testing::EqualsProto;

// Tests that the run_environment field of the combined op stats is set
// correctly.
TEST(CombineAllOpStatsTest, CombineRunEnvironment) {
  // Construct OpStatsInfo and all_op_stats_info.
  OpStats dst_op_stats, op_stats_1, op_stats_2;
  op_stats_1.mutable_run_environment()
      ->mutable_host_independent_job_info()
      ->set_profile_duration_ms(100);
  op_stats_2.mutable_run_environment()
      ->mutable_host_independent_job_info()
      ->set_profile_duration_ms(0);
  OpStatsInfo op_stats_info_1(&op_stats_1, TPU, 0),
      op_stats_info_2(&op_stats_2, TPU, 0);
  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info_1,
                                                op_stats_info_2};

  // Construct dummy step_intersection.
  StepDatabaseResult dummy_step_db_result;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &dummy_step_db_result});
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  // Combine all op stats.
  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats);

  // Verify that the profile_duration_ms field of the second object is now set.
  EXPECT_EQ(100, dst_op_stats.run_environment()
                     .host_independent_job_info()
                     .profile_duration_ms());
}

TEST(CombineAllOpStatsTest, CombineRunEnvironmentWithUnknownDevice) {
  OpStats dst_op_stats, op_stats_1, op_stats_2;
  op_stats_1.mutable_run_environment()->set_device_type("TPU");
  op_stats_2.mutable_run_environment()->set_device_type("Device");
  OpStatsInfo op_stats_info_1(&op_stats_1, TPU, 0),
      op_stats_info_2(&op_stats_2, TPU, 0);
  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info_1,
                                                op_stats_info_2};

  // Construct dummy step_intersection.
  StepDatabaseResult dummy_step_db_result;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &dummy_step_db_result});
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats);

  EXPECT_EQ("TPU", dst_op_stats.run_environment().device_type());
}

TEST(CombineAllOpStatsTest, CombinePerfEnvOrderZero) {
  // Ensure CombinePerfEnv behaves consistently regardless of order of op stats.
  OpStats dst_op_stats1, dst_op_stats2, op_stats_1, op_stats_2;
  op_stats_1.mutable_perf_env()->set_peak_tera_flops_per_second(100);
  op_stats_2.mutable_perf_env()->set_peak_tera_flops_per_second(0);
  // Construct dummy step_intersection which is required by CombineAllOpStats().
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  OpStatsInfo op_stats_info_1(&op_stats_1, TPU, 0),
      op_stats_info_2(&op_stats_2, TPU, 0);

  // Test order 1.
  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info_1,
                                                op_stats_info_2};
  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats1);
  EXPECT_EQ(100, dst_op_stats1.perf_env().peak_tera_flops_per_second());

  // Test order 2.
  all_op_stats_info = {
      op_stats_info_2,
      op_stats_info_1,
  };
  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats2);
  EXPECT_EQ(100, dst_op_stats2.perf_env().peak_tera_flops_per_second());
}

TEST(CombineAllOpStatsTest, CombineRunEnvironmentWithMismatchHardwareType) {
  OpStats coordinator_op_stats, device_op_stats, dst_op_stats;
  coordinator_op_stats.mutable_run_environment()->set_hardware_type(
      HardwareType::CPU_ONLY);
  device_op_stats.mutable_run_environment()->set_hardware_type(
      HardwareType::TPU);
  CombineAllOpStats({OpStatsInfo(&coordinator_op_stats, CPU_ONLY, 0),
                     OpStatsInfo(&device_op_stats, TPU, 1)},
                    StepIntersection(1, {}), &dst_op_stats);
  EXPECT_EQ(dst_op_stats.run_environment().hardware_type(), HardwareType::TPU);
}

TEST(CombineAllOpStatsTest, CombineRunEnvironmentPowerMetricsSingleHost) {
  OpStats dst_op_stats, src_op_stats;
  PowerComponentMetrics* component_metric =
      src_op_stats.mutable_run_environment()
          ->mutable_power_metrics()
          ->add_power_component_metrics();
  component_metric->set_component_name("HBM");
  component_metric->set_max_power(100);
  component_metric->set_avg_power(50);

  OpStatsInfo op_stats_info(&src_op_stats, TPU, 0);
  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info};

  // Construct dummy step_intersection.
  StepDatabaseResult dummy_step_db_result;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &dummy_step_db_result});
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats);

  EXPECT_TRUE(
      google::protobuf::util::MessageDifferencer::Equals(dst_op_stats, src_op_stats));
}

TEST(CombineAllOpStatsTest, CombineRunEnvironmentPowerMetricsMultipleHost) {
  OpStats dst_op_stats, src_op_stats_1, src_op_stats_2;

  // Source OpStats 1
  RunEnvironment* env_1 = src_op_stats_1.mutable_run_environment();
  env_1->mutable_hostnames()->insert({"host1", true});
  PowerComponentMetrics* component_metric_1 =
      src_op_stats_1.mutable_run_environment()
          ->mutable_power_metrics()
          ->add_power_component_metrics();
  component_metric_1->set_component_name("HBM");
  component_metric_1->set_max_power(100);
  component_metric_1->set_avg_power(50);
  component_metric_1->set_max_moving_avg_power_100us(95);
  component_metric_1->set_max_moving_avg_power_1ms(90);
  component_metric_1->set_max_moving_avg_power_10ms(80);
  component_metric_1->set_max_moving_avg_power_1s(70);
  component_metric_1->set_sample_count(10);

  // Source OpStats 2
  RunEnvironment* env_2 = src_op_stats_2.mutable_run_environment();
  env_2->mutable_hostnames()->insert({"host2", true});
  PowerComponentMetrics* component_metric_2 =
      src_op_stats_2.mutable_run_environment()
          ->mutable_power_metrics()
          ->add_power_component_metrics();
  component_metric_2->set_component_name("HBM");
  component_metric_2->set_max_power(120);
  component_metric_2->set_avg_power(60);
  component_metric_2->set_max_moving_avg_power_100us(90);
  component_metric_2->set_max_moving_avg_power_1ms(110);
  component_metric_2->set_max_moving_avg_power_10ms(105);
  component_metric_2->set_max_moving_avg_power_1s(85);
  component_metric_2->set_sample_count(15);

  OpStatsInfo op_stats_info_1(&src_op_stats_1, TPU, 0);
  OpStatsInfo op_stats_info_2(&src_op_stats_2, TPU, 1);

  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info_1,
                                                op_stats_info_2};

  // Construct dummy step_intersection.
  StepDatabaseResult dummy_step_db_result;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &dummy_step_db_result});
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats);

  // Calculation:
  // Iter 1: dst={} src=op1(50) -> dst=50
  // Iter 2: dst=op1(50) src=op2(60) -> dst = 50 * 1/2 + 60 * 1/2 = 55
  EXPECT_THAT(dst_op_stats.run_environment().power_metrics(), EqualsProto(R"pb(
                power_component_metrics {
                  component_name: "HBM"
                  max_power: 120
                  avg_power: 55
                  max_moving_avg_power_100us: 95
                  max_moving_avg_power_1ms: 110
                  max_moving_avg_power_10ms: 105
                  max_moving_avg_power_1s: 85
                  sample_count: 25
                }
              )pb"));
}

TEST(CombineAllOpStatsTest, CombineDisaggregatedServingStats) {
  OpStats dst_op_stats, src_op_stats_1, src_op_stats_2;

  // Source OpStats 1
  auto* serving_stats_1 =
      src_op_stats_1.mutable_disaggregated_serving_latency();
  serving_stats_1->set_num_decode_steps(10);
  serving_stats_1->mutable_decode_step_time_us()->set_avg(100.0);

  // Source OpStats 2
  auto* serving_stats_2 =
      src_op_stats_2.mutable_disaggregated_serving_latency();
  serving_stats_2->set_num_decode_steps(20);
  serving_stats_2->mutable_decode_step_time_us()->set_avg(200.0);

  OpStatsInfo op_stats_info_1(&src_op_stats_1, TPU, 0);
  OpStatsInfo op_stats_info_2(&src_op_stats_2, TPU, 1);

  std::vector<OpStatsInfo> all_op_stats_info = {op_stats_info_1,
                                                op_stats_info_2};

  // Construct dummy step_intersection.
  StepDatabaseResult dummy_step_db_result;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &dummy_step_db_result});
  StepIntersection dummy_step_intersection = StepIntersection(1, result);

  CombineAllOpStats(all_op_stats_info, dummy_step_intersection, &dst_op_stats);

  const auto& dst_serving_stats = dst_op_stats.disaggregated_serving_latency();
  EXPECT_EQ(30, dst_serving_stats.num_decode_steps());
  // (10 * 100 + 20 * 200) / 30 = 5000 / 30 = 166.666...
  EXPECT_NEAR(166.666666666, dst_serving_stats.decode_step_time_us().avg(),
              1e-6);
}

// Returns a StepIntersection with one host and no steps, for tests that do not
// combine steps. StepIntersection does not keep the step database pointer.
StepIntersection EmptyStepIntersection() {
  StepDatabaseResult empty_step_db;
  absl::flat_hash_map<uint32_t /*host_id*/, const StepDatabaseResult*> result;
  result.insert({0, &empty_step_db});
  return StepIntersection(1, result);
}

TEST(CombineAllOpStatsTest, PerformanceCounterResultAllHostsHaveValues) {
  OpStats op_stats_1, op_stats_2, op_stats_3, dst_op_stats;
  op_stats_1.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(10.0);
  op_stats_1.mutable_performance_counter_result()->set_hbm_utilization_percent(
      40.0);
  op_stats_2.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(20.0);
  op_stats_2.mutable_performance_counter_result()->set_hbm_utilization_percent(
      50.0);
  op_stats_3.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(30.0);
  op_stats_3.mutable_performance_counter_result()->set_hbm_utilization_percent(
      60.0);
  std::vector<OpStatsInfo> all_op_stats_info = {
      OpStatsInfo(&op_stats_1, TPU, 0), OpStatsInfo(&op_stats_2, TPU, 1),
      OpStatsInfo(&op_stats_3, TPU, 2)};

  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &dst_op_stats);

  const PerformanceCounterResult& result =
      dst_op_stats.performance_counter_result();
  EXPECT_TRUE(result.has_matrix_unit_utilization_percent());
  EXPECT_DOUBLE_EQ(result.matrix_unit_utilization_percent(), 20.0);
  EXPECT_TRUE(result.has_hbm_utilization_percent());
  EXPECT_DOUBLE_EQ(result.hbm_utilization_percent(), 50.0);
}

TEST(CombineAllOpStatsTest, PerformanceCounterResultSomeHostsHaveValues) {
  // Hosts 0 and 2 have hardware counters. Hosts 1 and 3 have none.
  OpStats op_stats_0, op_stats_1, op_stats_2, op_stats_3, dst_op_stats;
  op_stats_0.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(30.0);
  op_stats_0.mutable_performance_counter_result()->set_hbm_utilization_percent(
      60.0);
  op_stats_2.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(50.0);
  op_stats_2.mutable_performance_counter_result()->set_hbm_utilization_percent(
      80.0);
  std::vector<OpStatsInfo> all_op_stats_info = {
      OpStatsInfo(&op_stats_0, TPU, 0), OpStatsInfo(&op_stats_1, TPU, 1),
      OpStatsInfo(&op_stats_2, TPU, 2), OpStatsInfo(&op_stats_3, TPU, 3)};

  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &dst_op_stats);

  // The mean covers only the 2 hosts that have values.
  EXPECT_DOUBLE_EQ(dst_op_stats.performance_counter_result()
                       .matrix_unit_utilization_percent(),
                   40.0);
  EXPECT_DOUBLE_EQ(
      dst_op_stats.performance_counter_result().hbm_utilization_percent(),
      70.0);
}

TEST(CombineAllOpStatsTest, PerformanceCounterResultNoHostHasValues) {
  OpStats op_stats_1, op_stats_2, dst_op_stats;
  std::vector<OpStatsInfo> all_op_stats_info = {
      OpStatsInfo(&op_stats_1, TPU, 0), OpStatsInfo(&op_stats_2, TPU, 1)};

  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &dst_op_stats);

  EXPECT_FALSE(dst_op_stats.performance_counter_result()
                   .has_matrix_unit_utilization_percent());
  EXPECT_FALSE(
      dst_op_stats.performance_counter_result().has_hbm_utilization_percent());
}

TEST(CombineAllOpStatsTest, PerformanceCounterResultMeasuredZeroIsKept) {
  OpStats op_stats_1, op_stats_2, dst_op_stats;
  op_stats_1.mutable_performance_counter_result()
      ->set_matrix_unit_utilization_percent(0.0);
  std::vector<OpStatsInfo> all_op_stats_info = {
      OpStatsInfo(&op_stats_1, TPU, 0), OpStatsInfo(&op_stats_2, TPU, 1)};

  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &dst_op_stats);

  EXPECT_TRUE(dst_op_stats.performance_counter_result()
                  .has_matrix_unit_utilization_percent());
  EXPECT_DOUBLE_EQ(dst_op_stats.performance_counter_result()
                       .matrix_unit_utilization_percent(),
                   0.0);
  EXPECT_FALSE(
      dst_op_stats.performance_counter_result().has_hbm_utilization_percent());
}

// OpStats files written before the fields became `optional` must still read
// correctly. The old schema wrote a non-zero value and omitted a zero value.
TEST(PerformanceCounterResultTest, ParsesBytesWrittenWithOldSchema) {
  // OpStats.performance_counter_result (field 13) holds
  // matrix_unit_utilization_percent (field 1) = 37.5. There are no HBM bytes.
  const std::string value_present(
      "\x6a\x09\x09\x00\x00\x00\x00\x00\xc0\x42\x40", 11);
  OpStats op_stats;
  ASSERT_TRUE(op_stats.ParseFromString(value_present));
  EXPECT_TRUE(op_stats.performance_counter_result()
                  .has_matrix_unit_utilization_percent());
  EXPECT_DOUBLE_EQ(
      op_stats.performance_counter_result().matrix_unit_utilization_percent(),
      37.5);
  EXPECT_FALSE(
      op_stats.performance_counter_result().has_hbm_utilization_percent());
  EXPECT_DOUBLE_EQ(
      op_stats.performance_counter_result().hbm_utilization_percent(), 0.0);

  // An empty performance_counter_result: the old schema wrote both values as
  // 0.0, so neither value is in the bytes.
  const std::string value_absent("\x6a\x00", 2);
  ASSERT_TRUE(op_stats.ParseFromString(value_absent));
  EXPECT_FALSE(op_stats.performance_counter_result()
                   .has_matrix_unit_utilization_percent());
  EXPECT_DOUBLE_EQ(
      op_stats.performance_counter_result().matrix_unit_utilization_percent(),
      0.0);
}

OpStats MakePowerOpStats(const std::vector<std::string>& hostnames,
                         double max_power, double avg_power) {
  OpStats stats;
  for (const std::string& host : hostnames) {
    stats.mutable_run_environment()->mutable_hostnames()->insert({host, true});
  }
  PowerComponentMetrics* metric = stats.mutable_run_environment()
                                      ->mutable_power_metrics()
                                      ->add_power_component_metrics();
  metric->set_component_name("HBM");
  metric->set_max_power(max_power);
  metric->set_avg_power(avg_power);
  return stats;
}

OpStats CombinePowerOpStats(const std::vector<const OpStats*>& inputs) {
  std::vector<OpStatsInfo> infos;
  infos.reserve(inputs.size());
  for (uint32_t i = 0; i < inputs.size(); ++i) {
    infos.emplace_back(inputs[i], TPU, i);
  }
  OpStats dst;
  CombineAllOpStats(infos, EmptyStepIntersection(), &dst);
  return dst;
}

TEST(CombineAllOpStatsTest, CombinePowerMetricsThreeZeroAndMixedHostnames) {
  // Three hosts with empty hostnames average equally without NaN:
  // (30 + 60 + 90) / 3 = 60.
  {
    OpStats s1 = MakePowerOpStats({}, 100, 30);
    OpStats s2 = MakePowerOpStats({}, 110, 60);
    OpStats s3 = MakePowerOpStats({}, 120, 90);
    OpStats dst = CombinePowerOpStats({&s1, &s2, &s3});
    EXPECT_THAT(dst.run_environment().power_metrics(), EqualsProto(R"pb(
                  power_component_metrics {
                    component_name: "HBM"
                    max_power: 120
                    avg_power: 60
                  }
                )pb"));
  }

  // Mixed: 2-host entry (avg 100) + 0-hostname entry (weight 1, avg 40) -> 80,
  // regardless of input order. The larger max_power wins in both orders.
  {
    OpStats populated = MakePowerOpStats({"h1", "h2"}, 150, 100);
    OpStats empty_hosts = MakePowerOpStats({}, 90, 40);
    OpStats dst_ab = CombinePowerOpStats({&populated, &empty_hosts});
    OpStats dst_ba = CombinePowerOpStats({&empty_hosts, &populated});
    constexpr absl::string_view kExpectedMixed = R"pb(
      power_component_metrics {
        component_name: "HBM"
        max_power: 150
        avg_power: 80
      }
    )pb";
    EXPECT_THAT(dst_ab.run_environment().power_metrics(),
                EqualsProto(kExpectedMixed));
    EXPECT_THAT(dst_ba.run_environment().power_metrics(),
                EqualsProto(kExpectedMixed));
  }
}

TEST(CombineAllOpStatsTest, CombinePowerMetricsPreservesAuxiliaryFields) {
  OpStats s1 = MakePowerOpStats({"h1"}, 100.0, 50.0);
  PowerComponentMetrics* m1 = s1.mutable_run_environment()
                                  ->mutable_power_metrics()
                                  ->mutable_power_component_metrics(0);
  m1->set_timescale_us(0);
  m1->set_sample_count(10);
  m1->set_max_moving_avg_power_100us(95.0);
  m1->set_max_moving_avg_power_1ms(80.0);
  m1->set_max_moving_avg_power_10ms(70.0);
  m1->set_max_moving_avg_power_1s(60.0);

  OpStats s2 = MakePowerOpStats({"h2"}, 120.0, 70.0);
  PowerComponentMetrics* m2 = s2.mutable_run_environment()
                                  ->mutable_power_metrics()
                                  ->mutable_power_component_metrics(0);
  m2->set_timescale_us(1000);
  m2->set_sample_count(25);
  m2->set_max_moving_avg_power_100us(90.0);
  m2->set_max_moving_avg_power_1ms(85.0);
  m2->set_max_moving_avg_power_10ms(75.0);
  m2->set_max_moving_avg_power_1s(55.0);

  // Each host has the larger value for some max field, so both input orders
  // check every std::max and the first non-zero `timescale_us`.
  const OpStats forward = CombinePowerOpStats({&s1, &s2});
  const OpStats reverse = CombinePowerOpStats({&s2, &s1});
  constexpr absl::string_view kExpected = R"pb(
    power_component_metrics {
      component_name: "HBM"
      max_power: 120
      avg_power: 60
      max_moving_avg_power_100us: 95
      max_moving_avg_power_1ms: 85
      max_moving_avg_power_10ms: 75
      timescale_us: 1000
      sample_count: 35
      max_moving_avg_power_1s: 60
    }
  )pb";
  EXPECT_THAT(forward.run_environment().power_metrics(),
              EqualsProto(kExpected));
  EXPECT_THAT(reverse.run_environment().power_metrics(),
              EqualsProto(kExpected));
}

TEST(CombineAllOpStatsTest, CombinePowerMetricsMatchesComponentsByName) {
  // h1 reports HBM and Core, h2 and h3 report only Core, h4 has no power
  // metrics, and h5 has power metrics without components.
  OpStats s1 = MakePowerOpStats({"h1"}, 100.0, 40.0);
  PowerComponentMetrics* core1 = s1.mutable_run_environment()
                                     ->mutable_power_metrics()
                                     ->add_power_component_metrics();
  core1->set_component_name("Core");
  core1->set_max_power(50.0);
  core1->set_avg_power(20.0);

  OpStats s2 = MakePowerOpStats({"h2", "h3"}, 70.0, 80.0);
  s2.mutable_run_environment()
      ->mutable_power_metrics()
      ->mutable_power_component_metrics(0)
      ->set_component_name("Core");

  OpStats no_power;
  no_power.mutable_run_environment()->mutable_hostnames()->insert({"h4", true});

  OpStats no_components;
  no_components.mutable_run_environment()->mutable_hostnames()->insert(
      {"h5", true});
  no_components.mutable_run_environment()->mutable_power_metrics();

  // HBM comes only from h1 (avg 40). Core averages h1 (weight 1, avg 20) and
  // h2/h3 (weight 2, avg 80): (20 + 2 * 80) / 3 = 60. Inputs without a
  // component add no weight to it.
  OpStats dst = CombinePowerOpStats({&s1, &no_power, &s2, &no_components});
  EXPECT_THAT(dst.run_environment().power_metrics(), EqualsProto(R"pb(
                power_component_metrics {
                  component_name: "HBM"
                  max_power: 100
                  avg_power: 40
                }
                power_component_metrics {
                  component_name: "Core"
                  max_power: 70
                  avg_power: 60
                }
              )pb"));

  // Components keep the order they first appear in.
  OpStats reversed = CombinePowerOpStats({&no_components, &s2, &no_power, &s1});
  EXPECT_THAT(reversed.run_environment().power_metrics(), EqualsProto(R"pb(
                power_component_metrics {
                  component_name: "Core"
                  max_power: 70
                  avg_power: 60
                }
                power_component_metrics {
                  component_name: "HBM"
                  max_power: 100
                  avg_power: 40
                }
              )pb"));
}

TEST(CombineAllOpStatsTest,
     CombinePowerMetricsLeavesUnsetWhenNoHostHasComponents) {
  OpStats no_power;
  no_power.mutable_run_environment()->mutable_hostnames()->insert({"h1", true});

  OpStats no_components;
  no_components.mutable_run_environment()->mutable_hostnames()->insert(
      {"h2", true});
  no_components.mutable_run_environment()->mutable_power_metrics();

  OpStats dst = CombinePowerOpStats({&no_power, &no_components});
  EXPECT_FALSE(dst.run_environment().has_power_metrics());
}

void AddKernelReport(OpStats* op_stats, const std::string& name,
                     const std::string& op_name, uint32_t occurrences,
                     uint64_t total_ns, uint64_t min_ns, uint64_t max_ns,
                     uint32_t bx = 0, uint32_t gx = 0) {
  KernelReport* r = op_stats->mutable_kernel_stats_db()->add_reports();
  r->set_name(name);
  r->set_op_name(op_name);
  r->set_occurrences(occurrences);
  r->set_total_duration_ns(total_ns);
  r->set_min_duration_ns(min_ns);
  r->set_max_duration_ns(max_ns);
  if (bx > 0) {
    r->add_block_dim(bx);
    r->add_block_dim(1);
    r->add_block_dim(1);
  }
  if (gx > 0) {
    r->add_grid_dim(gx);
    r->add_grid_dim(1);
    r->add_grid_dim(1);
  }
}

TEST(CombineAllOpStatsTest, CombineKernelStatsDeduplicatesAcrossFourHosts) {
  std::vector<OpStats> per_host(4);
  std::vector<OpStatsInfo> all_op_stats_info;
  for (int h = 0; h < 4; ++h) {
    AddKernelReport(&per_host[h], "nccl_reduce_scatter", "all_reduce", 100 + h,
                    10000 + h * 1000, 50 + h, 500 + h * 10, 256, 8);
    AddKernelReport(&per_host[h], "empty_kernel", "empty_op", 0, 0, 0, 0);
    all_op_stats_info.emplace_back(&per_host[h], GPU, h);
  }

  OpStats combined;
  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &combined);

  ASSERT_EQ(combined.kernel_stats_db().reports_size(), 1);
  const KernelReport& merged = combined.kernel_stats_db().reports(0);
  EXPECT_EQ(merged.name(), "nccl_reduce_scatter");
  EXPECT_EQ(merged.occurrences(), 406);
  EXPECT_EQ(merged.total_duration_ns(), 46000);
  EXPECT_EQ(merged.min_duration_ns(), 50);
  EXPECT_EQ(merged.max_duration_ns(), 530);
}

TEST(CombineAllOpStatsTest,
     CombineKernelStatsDoesNotEvictDistinctKernelsBeforeDedup) {
  constexpr int kNumHosts = 4;
  constexpr int kDistinctKernels = 300;
  std::vector<OpStats> per_host(kNumHosts);
  std::vector<OpStatsInfo> all_op_stats_info;
  for (int h = 0; h < kNumHosts; ++h) {
    for (int k = 0; k < kDistinctKernels; ++k) {
      AddKernelReport(&per_host[h], absl::StrCat("kernel_", k),
                      absl::StrCat("op_", k), 2, (kDistinctKernels - k) * 100,
                      10, 100, 128, 4);
    }
    all_op_stats_info.emplace_back(&per_host[h], GPU, h);
  }

  OpStats combined;
  CombineAllOpStats(all_op_stats_info, EmptyStepIntersection(), &combined);

  ASSERT_EQ(combined.kernel_stats_db().reports_size(), kDistinctKernels);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).name(), "kernel_0");
  EXPECT_EQ(combined.kernel_stats_db().reports(0).occurrences(), 8);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).total_duration_ns(),
            kDistinctKernels * 100 * kNumHosts);
  EXPECT_EQ(combined.kernel_stats_db().reports(kDistinctKernels - 1).name(),
            absl::StrCat("kernel_", kDistinctKernels - 1));
}

TEST(CombineAllOpStatsTest, CombineKernelStatsHandlesMissingDims) {
  OpStats host0, host1, combined;
  AddKernelReport(&host0, "sparse_dim_kernel", "op_sparse", 3, 300, 100, 100);
  AddKernelReport(&host1, "sparse_dim_kernel", "op_sparse", 4, 400, 50, 150);
  host1.mutable_kernel_stats_db()->mutable_reports(0)->add_block_dim(1);
  host1.mutable_kernel_stats_db()->mutable_reports(0)->add_grid_dim(1);

  CombineAllOpStats({OpStatsInfo(&host0, GPU, 0), OpStatsInfo(&host1, GPU, 1)},
                    EmptyStepIntersection(), &combined);

  ASSERT_EQ(combined.kernel_stats_db().reports_size(), 1);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).occurrences(), 7);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).total_duration_ns(), 700);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).min_duration_ns(), 50);
  EXPECT_EQ(combined.kernel_stats_db().reports(0).max_duration_ns(), 150);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
