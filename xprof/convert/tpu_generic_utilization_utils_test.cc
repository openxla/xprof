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

#include "xprof/convert/tpu_generic_utilization_utils.h"

#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "xprof/convert/tpu_counter_util.h"
#include "xprof/utils/tpu_counter_ids_v6e.h"
#include "xprof/utils/tpu_counter_ids_v7x.h"

namespace xprof {
namespace {

using ::testing::AllOf;
using ::testing::Contains;
using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

TpuCounterUtil MakeCounters(
    const absl::flat_hash_map<uint64_t, uint64_t>& counters_map) {
  return TpuCounterUtil(/*host_id=*/0, /*device_id=*/0, /*correlation_id=*/0,
                        counters_map);
}

TpuGenericUtilizationOptions MakeIciOptions(bool is_tpu6e, double frequency_hz,
                                            double peak_ici_bw_bps) {
  return {
      .num_mxu_per_tensor_core = 2,
      .cycles_per_xlu_instruction = is_tpu6e ? 4 : 1,
      .is_tpu6e = is_tpu6e,
      .frequency_hz = frequency_hz,
      .peak_hbm_bw_bps = 1.0,
      .pstate_normalized_frequency_hz = 0.0,
      .peak_ici_bw_bps = peak_ici_bw_bps,
  };
}

void ExpectIciMetrics(const UtilizationCounters& utilization,
                      double expected_peak) {
  ASSERT_THAT(utilization.metrics, SizeIs(2));
  EXPECT_EQ(utilization.metrics[0].metric, "ICI (Read)");
  EXPECT_DOUBLE_EQ(utilization.metrics[0].achieved, 1280.0);
  EXPECT_NEAR(utilization.metrics[0].peak, expected_peak, 1e-3);
  EXPECT_EQ(utilization.metrics[1].metric, "ICI (Write)");
  EXPECT_DOUBLE_EQ(utilization.metrics[1].achieved, 640.0);
  EXPECT_NEAR(utilization.metrics[1].peak, expected_peak, 1e-3);
}

TEST(TpuGenericUtilizationUtilsTest, HbmBandwidthSkipsNonPositiveFrequency) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES,  // NOLINT
       1750},
      {TpuCounterIdsTpu6e::
           VF_CHIP_HBM_0_HBMC_0_CMN_HI_FREQ_STATS_COUNTERS_UNPRIVILEGED_RD_RESP_PS0,  // NOLINT
       10},
  });
  for (double freq_hz : {0.0, -1.75e9}) {
    UtilizationCounters utilization;
    ComputeTpuGenericBandwidthUtilization(
        counters, MakeIciOptions(/*is_tpu6e=*/true, freq_hz, 2.94e11),
        /*core=*/0, &utilization);
    EXPECT_THAT(utilization.metrics, IsEmpty());
  }
}

TEST(TpuGenericUtilizationUtilsTest,
     IciBandwidthEmitsAchievedWithZeroPeakWhenFrequencyOrPeakNonPositive) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu6e::VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES, 1750},  // NOLINT
      {TpuCounterIdsTpu6e::VF_CHIP_OCI_ICR_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_RD_REQ_0_INSERTION_COUNT, 10},  // NOLINT
  });
  for (double freq_hz : {0.0, -1.75e9}) {
    UtilizationCounters utilization;
    ComputeTpuGenericIciBandwidthUtilization(
        counters, MakeIciOptions(/*is_tpu6e=*/true, freq_hz, 2.94e11),
        &utilization);
    ASSERT_THAT(utilization.metrics, SizeIs(2));
    EXPECT_EQ(utilization.metrics[0].metric, "ICI (Read)");
    EXPECT_DOUBLE_EQ(utilization.metrics[0].achieved, 1280.0);
    EXPECT_DOUBLE_EQ(utilization.metrics[0].peak, 0.0);
    EXPECT_EQ(utilization.metrics[1].metric, "ICI (Write)");
    EXPECT_DOUBLE_EQ(utilization.metrics[1].achieved, 0.0);
    EXPECT_DOUBLE_EQ(utilization.metrics[1].peak, 0.0);
  }
  for (double peak_bps : {0.0, -1.0}) {
    UtilizationCounters utilization;
    ComputeTpuGenericIciBandwidthUtilization(
        counters, MakeIciOptions(/*is_tpu6e=*/true, 1.75e9, peak_bps),
        &utilization);
    ASSERT_THAT(utilization.metrics, SizeIs(2));
    EXPECT_EQ(utilization.metrics[0].metric, "ICI (Read)");
    EXPECT_DOUBLE_EQ(utilization.metrics[0].achieved, 1280.0);
    EXPECT_DOUBLE_EQ(utilization.metrics[0].peak, 0.0);
    EXPECT_EQ(utilization.metrics[1].metric, "ICI (Write)");
    EXPECT_DOUBLE_EQ(utilization.metrics[1].achieved, 0.0);
    EXPECT_DOUBLE_EQ(utilization.metrics[1].peak, 0.0);
  }
}

TEST(TpuGenericUtilizationUtilsTest, IciBandwidthDefaultInitializedOptions) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES,  // NOLINT
       1750},
      {TpuCounterIdsTpu6e::
           VF_CHIP_OCI_ICR_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_RD_REQ_0_INSERTION_COUNT,  // NOLINT
       10},
      {TpuCounterIdsTpu6e::
           VF_CHIP_OCI_ICR_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_WR_REQ_0_INSERTION_COUNT,  // NOLINT
       5},
  });
  TpuGenericUtilizationOptions options;
  options.is_tpu6e = true;
  UtilizationCounters utilization;
  ComputeTpuGenericIciBandwidthUtilization(counters, options, &utilization);
  ExpectIciMetrics(utilization, /*expected_peak=*/0.0);

  TpuCounterUtil zero_flit_counters = MakeCounters({
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES,  // NOLINT
       1750},
  });
  UtilizationCounters zero_flit_utilization;
  ComputeTpuGenericIciBandwidthUtilization(zero_flit_counters, options,
                                           &zero_flit_utilization);
  ASSERT_THAT(zero_flit_utilization.metrics, SizeIs(2));
  EXPECT_EQ(zero_flit_utilization.metrics[0].metric, "ICI (Read)");
  EXPECT_DOUBLE_EQ(zero_flit_utilization.metrics[0].achieved, 0.0);
  EXPECT_DOUBLE_EQ(zero_flit_utilization.metrics[0].peak, 0.0);
  EXPECT_EQ(zero_flit_utilization.metrics[1].metric, "ICI (Write)");
  EXPECT_DOUBLE_EQ(zero_flit_utilization.metrics[1].achieved, 0.0);
  EXPECT_DOUBLE_EQ(zero_flit_utilization.metrics[1].peak, 0.0);

  TpuCounterUtil zero_cycle_counters = MakeCounters({});
  UtilizationCounters zero_cycle_utilization;
  ComputeTpuGenericIciBandwidthUtilization(zero_cycle_counters, options,
                                           &zero_cycle_utilization);
  EXPECT_THAT(zero_cycle_utilization.metrics, IsEmpty());
}

TEST(TpuGenericUtilizationUtilsTest, IciBandwidthTpuV6ePeakAndAchieved) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu6e::VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES, 1750},  // NOLINT
      {TpuCounterIdsTpu6e::VF_CHIP_OCI_ICR_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_RD_REQ_0_INSERTION_COUNT, 10},  // NOLINT
      {TpuCounterIdsTpu6e::VF_CHIP_OCI_ICR_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_WR_REQ_0_INSERTION_COUNT, 5},  // NOLINT
  });
  UtilizationCounters utilization;
  ComputeTpuGenericIciBandwidthUtilization(
      counters, MakeIciOptions(/*is_tpu6e=*/true, 1.75e9, 2.94e11),
      &utilization);
  ExpectIciMetrics(utilization, 294000.0);
}

TEST(TpuGenericUtilizationUtilsTest, IciBandwidthTpuV7xPeakAndAchieved) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu7x::VF_CHIP_DIE0_PWRMGR_PWRMGR_TC_THROTTLE_CORE_DEBUG_STATS_UNPRIVILEGED_CYCLE_COUNT, 1900},  // NOLINT
      {TpuCounterIdsTpu7x::VF_CHIP_DIE1_OCI_ICR_0_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_RD_REQ_0_INSERTION_COUNT, 10},  // NOLINT
      {TpuCounterIdsTpu7x::VF_CHIP_DIE1_OCI_ICR_0_PERF_COUNTERS_FIFO_STATS_COUNTERS_UNPRIVILEGED_BN_WR_REQ_0_INSERTION_COUNT, 5},  // NOLINT
  });
  UtilizationCounters utilization;
  ComputeTpuGenericIciBandwidthUtilization(
      counters, MakeIciOptions(/*is_tpu6e=*/false, 1.9e9, 5.604e11),
      &utilization);
  ExpectIciMetrics(utilization, 560400.0);
}

TEST(TpuGenericUtilizationUtilsTest,
     ScUnitUtilizationSkipsZeroCycleSubsystems) {
  TpuCounterUtil empty_counters = MakeCounters({});
  UtilizationCounters v6e_idle;
  ComputeTpuv6eScUnitUtilization(empty_counters, /*die=*/0, /*core=*/0,
                                 &v6e_idle);
  EXPECT_THAT(v6e_idle.metrics, IsEmpty());

  UtilizationCounters v7x_idle;
  ComputeTpuv7xScUnitUtilization(empty_counters, /*die=*/0, /*core=*/0,
                                 &v7x_idle);
  EXPECT_THAT(v7x_idle.metrics, IsEmpty());

  // Only SCS cycles non-zero: emits 4 SCS rows and skips all 12 TEC/SC rows.
  UtilizationCounters v6e_partial;
  ComputeTpuv6eScUnitUtilization(
      MakeCounters({{TpuCounterIdsTpu6e::VF_CHIP_SC_0_SCS_SC_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES, 100}}),  // NOLINT
      /*die=*/0, /*core=*/0, &v6e_partial);
  EXPECT_THAT(v6e_partial.metrics, SizeIs(4));

  UtilizationCounters v7x_partial;
  ComputeTpuv7xScUnitUtilization(
      MakeCounters({{TpuCounterIdsTpu7x::VF_CHIP_DIE0_SC_0_SCS_SC_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES, 100}}),  // NOLINT
      /*die=*/0, /*core=*/0, &v7x_partial);
  EXPECT_THAT(v7x_partial.metrics, SizeIs(4));
}

TEST(TpuGenericUtilizationUtilsTest,
     TcUnitUtilizationGuardsCyclesPerXluInstruction) {
  TpuCounterUtil counters = MakeCounters({
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_CYCLES,  // NOLINT
       100},
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_PACKED_XLU_0,  // NOLINT
       8},
      {TpuCounterIdsTpu6e::
           VF_CHIP_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_PACKED_XLU_1,  // NOLINT
       4},
  });

  for (int cycles_per_xlu : {0, -1}) {
    TpuGenericUtilizationOptions options;
    options.num_mxu_per_tensor_core = 2;
    options.is_tpu6e = true;
    options.cycles_per_xlu_instruction = cycles_per_xlu;
    UtilizationCounters utilization;
    ComputeTpuGenericTcUnitUtilization(counters, options, /*core=*/0,
                                       &utilization);
    EXPECT_THAT(utilization.metrics, Not(IsEmpty()));
    EXPECT_THAT(utilization.metrics,
                Not(Contains(Field(&UtilizationMetrics::metric, "XLU0"))));
    EXPECT_THAT(utilization.metrics,
                Not(Contains(Field(&UtilizationMetrics::metric, "XLU1"))));
  }

  TpuGenericUtilizationOptions valid_options;
  valid_options.num_mxu_per_tensor_core = 2;
  valid_options.is_tpu6e = true;
  valid_options.cycles_per_xlu_instruction = 4;
  UtilizationCounters valid_utilization;
  ComputeTpuGenericTcUnitUtilization(counters, valid_options, /*core=*/0,
                                     &valid_utilization);
  EXPECT_THAT(
      valid_utilization.metrics,
      AllOf(Contains(AllOf(Field(&UtilizationMetrics::metric, "XLU0"),
                           Field(&UtilizationMetrics::achieved, DoubleEq(8.0)),
                           Field(&UtilizationMetrics::peak, DoubleEq(25.0)))),
            Contains(AllOf(Field(&UtilizationMetrics::metric, "XLU1"),
                           Field(&UtilizationMetrics::achieved, DoubleEq(4.0)),
                           Field(&UtilizationMetrics::peak, DoubleEq(25.0))))));
}

TEST(TpuGenericUtilizationUtilsTest,
     ScUnitUtilizationKeepsRowWhenPeakIsZeroAndAchievedIsPositive) {
  UtilizationCounters utilization;
  ComputeTpuv6eScUnitUtilization(
      MakeCounters({
          {TpuCounterIdsTpu6e::
               VF_CHIP_SC_0_SCS_SC_STATS_COUNTERS_UNPRIVILEGED_COUNT_SCALAR_ISSUE,  // NOLINT
           5},
      }),
      /*die=*/0, /*core=*/0, &utilization);
  EXPECT_THAT(
      utilization.metrics,
      ElementsAre(AllOf(Field(&UtilizationMetrics::metric, "SCS Scalar Issue"),
                        Field(&UtilizationMetrics::achieved, DoubleEq(5.0)),
                        Field(&UtilizationMetrics::peak, DoubleEq(0.0)))));
}

}  // namespace
}  // namespace xprof
