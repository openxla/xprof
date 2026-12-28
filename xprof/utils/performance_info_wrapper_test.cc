/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/utils/performance_info_wrapper.h"

#include <memory>
#include <utility>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/protobuf.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/xprof_gpu_cost_analysis.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::UnorderedElementsAre;
#if defined(PLATFORM_GOOGLE)
using ::testing::EqualsProto;
using ::testing::proto::IgnoringRepeatedFieldOrdering;
#endif  // PLATFORM_GOOGLE

TEST(PerformanceInfoWrapper, Test16BitPricision) {
  absl::string_view hlo_text = R"hlo(
HloModule test_module
ENTRY test {
  x = bf16[2,4]{1,0} parameter(0)
  y = bf16[2,4]{1,0} parameter(1)
  ROOT add = f32[2,4]{1,0} convolution(x,y), dim_labels=012_012->012
}
)hlo";
  auto hlo_module = xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  std::unique_ptr<HloCostAnalysisWrapper> cost_analysis_wrapper =
      CreateXprofGpuCostAnalysis();
  ASSERT_OK(InitializeHloCostAnalysis(
      *hlo_module, *cost_analysis_wrapper->GetXlaCostAnalysis()));
  std::unique_ptr<PerformanceInfoWrapper> performance_info_wrapper =
      PerformanceInfoWrapper::Create(cost_analysis_wrapper.get(), root);
  EXPECT_EQ(performance_info_wrapper->DeviceFlops(),
            performance_info_wrapper->ModelFlops());
  EXPECT_EQ(performance_info_wrapper->ComputationalPrimitiveBitwidth(), 16);
  EXPECT_GT(performance_info_wrapper->DeviceFlops(), 0);
}

TEST(PerformanceInfoWrapper, Test4BitPricision) {
  absl::string_view hlo_text = R"hlo(
HloModule test_module
ENTRY test {
  x = s4[2,4]{1,0} parameter(0)
  y = s4[2,4]{1,0} parameter(1)
  ROOT add = f32[2,4]{1,0} convolution(x,y), dim_labels=012_012->012
}
)hlo";
  auto hlo_module = xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  std::unique_ptr<HloCostAnalysisWrapper> cost_analysis_wrapper =
      CreateXprofGpuCostAnalysis();
  ASSERT_OK(InitializeHloCostAnalysis(
      *hlo_module, *cost_analysis_wrapper->GetXlaCostAnalysis()));
  std::unique_ptr<PerformanceInfoWrapper> performance_info_wrapper =
      PerformanceInfoWrapper::Create(cost_analysis_wrapper.get(), root);
  EXPECT_EQ(performance_info_wrapper->DeviceFlops(),
            performance_info_wrapper->ModelFlops() / 4);
  EXPECT_EQ(performance_info_wrapper->ComputationalPrimitiveBitwidth(), 4);
  EXPECT_GT(performance_info_wrapper->DeviceFlops(), 0);
}

TEST(PerformanceInfoWrapper, TestInputBitwidths) {
  absl::string_view hlo_text = R"hlo(
HloModule test_module
ENTRY test {
  x = s16[2,4]{1,0} parameter(0)
  y = s4[2,4]{1,0} parameter(1)
  ROOT add = f32[2,4]{1,0} convolution(x,y), dim_labels=012_012->012
}
)hlo";
  auto hlo_module = xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  std::unique_ptr<HloCostAnalysisWrapper> cost_analysis_wrapper =
      CreateXprofGpuCostAnalysis();
  ASSERT_OK(InitializeHloCostAnalysis(
      *hlo_module, *cost_analysis_wrapper->GetXlaCostAnalysis()));
  std::unique_ptr<PerformanceInfoWrapper> performance_info_wrapper =
      PerformanceInfoWrapper::Create(cost_analysis_wrapper.get(), root);
  // Expect the input bitwidths to be 16 and 4 based on the graph created above.
  EXPECT_THAT(performance_info_wrapper->InputBitwidths(),
              UnorderedElementsAre(16, 4));
}

TEST(PerformanceInfoWrapper, TestMemoryAccessed) {
  auto performance_info =
      std::make_unique<PerformanceInfoWrapper::PerfInfoType>();
  tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        flops: 1000000
        bytes_accessed: 100
        memory_accessed_breakdown {
          is_read: true
          memory_space: 1
          bytes_accessed: 200
        }
        memory_accessed_breakdown {
          is_read: false
          memory_space: 1
          bytes_accessed: 300
        }
      )pb",
      performance_info.get());
  std::unique_ptr<PerformanceInfoWrapper> performance_info_wrapper =
      PerformanceInfoWrapper::Create(std::move(performance_info));
#if defined(PLATFORM_GOOGLE)
  EXPECT_THAT(performance_info_wrapper->GetMemmoryAccessBreakdown(),
              IgnoringRepeatedFieldOrdering(EqualsProto(R"pb(
                memory_accessed {
                  operation_type: READ
                  memory_space: 1
                  bytes_accessed: 200
                }
                memory_accessed {
                  operation_type: WRITE
                  memory_space: 1
                  bytes_accessed: 300
                })pb")));
#endif  // PLATFORM_GOOGLE
}

TEST(PerformanceInfoWrapper,
     CreateFromProtoClampsNegativeFlopsBytesAndMemoryBreakdown) {
  auto performance_info =
      std::make_unique<PerformanceInfoWrapper::PerfInfoType>();
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        flops: -19
        bytes_accessed: -19
        memory_accessed_breakdown {
          is_read: true
          memory_space: 1
          bytes_accessed: -1
        }
        memory_accessed_breakdown {
          is_read: false
          memory_space: 2
          bytes_accessed: -50
        }
        memory_accessed_breakdown {
          is_read: true
          memory_space: 1
          bytes_accessed: 256
        }
      )pb",
      performance_info.get()));
  std::unique_ptr<PerformanceInfoWrapper> wrapper =
      PerformanceInfoWrapper::Create(std::move(performance_info));
  ASSERT_NE(wrapper, nullptr);
  EXPECT_EQ(wrapper->ModelFlops(), 0);
  EXPECT_EQ(wrapper->DeviceFlops(), 0);
  EXPECT_EQ(wrapper->BytesAccessed(), 0);
  EXPECT_EQ(wrapper->flops(), 0);
  EXPECT_EQ(wrapper->bytes_accessed(), 0);

  ASSERT_EQ(wrapper->MemoryAccessedBreakdown().size(), 3);
  EXPECT_EQ(wrapper->MemoryAccessedBreakdown().Get(0).bytes_accessed(), 0);
  EXPECT_EQ(wrapper->MemoryAccessedBreakdown().Get(1).bytes_accessed(), 0);
  EXPECT_EQ(wrapper->MemoryAccessedBreakdown().Get(2).bytes_accessed(), 256);

  ASSERT_EQ(wrapper->memory_accessed_breakdown().size(), 3);
  EXPECT_EQ(wrapper->memory_accessed_breakdown().Get(0).bytes_accessed(), 0);
  EXPECT_EQ(wrapper->memory_accessed_breakdown().Get(1).bytes_accessed(), 0);
  EXPECT_EQ(wrapper->memory_accessed_breakdown().Get(2).bytes_accessed(), 256);

  MemoryAccessBreakdown breakdown = wrapper->GetMemmoryAccessBreakdown();
  ASSERT_EQ(breakdown.memory_accessed_size(), 3);
  EXPECT_EQ(breakdown.memory_accessed(0).operation_type(),
            OpMetrics::MemoryAccessed::READ);
  EXPECT_EQ(breakdown.memory_accessed(0).memory_space(), 1);
  EXPECT_EQ(breakdown.memory_accessed(0).bytes_accessed(), 0);
  EXPECT_EQ(breakdown.memory_accessed(1).operation_type(),
            OpMetrics::MemoryAccessed::WRITE);
  EXPECT_EQ(breakdown.memory_accessed(1).memory_space(), 2);
  EXPECT_EQ(breakdown.memory_accessed(1).bytes_accessed(), 0);
  EXPECT_EQ(breakdown.memory_accessed(2).operation_type(),
            OpMetrics::MemoryAccessed::READ);
  EXPECT_EQ(breakdown.memory_accessed(2).memory_space(), 1);
  EXPECT_EQ(breakdown.memory_accessed(2).bytes_accessed(), 256);

  auto sentinel_info = std::make_unique<PerformanceInfoWrapper::PerfInfoType>();
  sentinel_info->set_flops(-1);
  sentinel_info->set_bytes_accessed(-1);
  std::unique_ptr<PerformanceInfoWrapper> sentinel_wrapper =
      PerformanceInfoWrapper::Create(std::move(sentinel_info));
  ASSERT_NE(sentinel_wrapper, nullptr);
  EXPECT_EQ(sentinel_wrapper->ModelFlops(), 0);
  EXPECT_EQ(sentinel_wrapper->DeviceFlops(), 0);
  EXPECT_EQ(sentinel_wrapper->BytesAccessed(), 0);
}

TEST(PerformanceInfoWrapper,
     CreateFromProtoPreservesPositiveDeviceFlopsAndModelFlops) {
  auto performance_info =
      std::make_unique<PerformanceInfoWrapper::PerfInfoType>();
  performance_info->set_flops(1000000);
  performance_info->set_bytes_accessed(100);
  std::unique_ptr<PerformanceInfoWrapper> wrapper =
      PerformanceInfoWrapper::Create(std::move(performance_info));
  ASSERT_NE(wrapper, nullptr);
  EXPECT_EQ(wrapper->DeviceFlops(), 1000000);
  EXPECT_EQ(wrapper->ModelFlops(), 1000000);
  EXPECT_EQ(wrapper->BytesAccessed(), 100);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
