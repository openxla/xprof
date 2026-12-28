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

#include "xprof/utils/hlo_cost_analysis_wrapper.h"

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/tsl/platform/test.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"

namespace tensorflow {
namespace profiler {
namespace {
using ::testing::ElementsAre;

using MemorySpace = PerformanceInfo::MemoryAccessed::MemorySpace;

// Wrapper with a fixed mapping of the XProf memory spaces to XLA memory
// spaces 0 to 3.
class FakeHloCostAnalysisWrapper : public HloCostAnalysisWrapper {
 public:
  explicit FakeHloCostAnalysisWrapper(int64_t device_flops_adjustment = 0)
      : cost_analysis_(std::make_unique<xla::HloCostAnalysis>()),
        device_flops_adjustment_(device_flops_adjustment) {}

  xla::HloCostAnalysis* GetXlaCostAnalysis() const override {
    return cost_analysis_.get();
  }

  int device_flops_adjustment_calls() const {
    return device_flops_adjustment_calls_;
  }
  int cost_adjustment_calls() const { return cost_adjustment_calls_; }

 protected:
  CostAdjustmentFn GetCostAdjustmentFunction(
      const xla::HloInstruction& hlo) const override {
    ++cost_adjustment_calls_;
    return HloCostAnalysisWrapper::GetCostAdjustmentFunction(hlo);
  }

  MemorySpaceMap GetMemorySpaceMapping() const override {
    return {{PerformanceInfo::MemoryAccessed::VMEM, 2},
            {PerformanceInfo::MemoryAccessed::CMEM, 1},
            {PerformanceInfo::MemoryAccessed::HBM, 0},
            {PerformanceInfo::MemoryAccessed::UNKNOWN, 3}};
  }

  int64_t GetDeviceFlopsAdjustment(
      const xla::HloInstruction& hlo) const override {
    ++device_flops_adjustment_calls_;
    return device_flops_adjustment_;
  }

 private:
  std::unique_ptr<xla::HloCostAnalysis> cost_analysis_;
  int64_t device_flops_adjustment_;
  mutable int device_flops_adjustment_calls_ = 0;
  mutable int cost_adjustment_calls_ = 0;
};

TEST(TpuHloCostAnalysisTest, GetInputBitwidths) {
  absl::string_view hlo_text = R"hlo(
HloModule test_module
ENTRY test {
   x = bf16[2,4]{1,0} parameter(0)
   y = s4[2,4]{1,0} parameter(1)
   ROOT add = f32[2,4]{1,0} convolution(x,y), dim_labels=012_012->012
   }
)hlo";
  auto hlo_module = xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  EXPECT_THAT(GetInputBitwidths(*root), ElementsAre(16, 4));
}

TEST(HloCostAnalysisWrapperTest, MemoryAccessedBreakdownIsInMemorySpaceOrder) {
  // Each operand is in a different XLA memory space. The output is in memory
  // space 2.
  absl::string_view hlo_text = R"hlo(
HloModule test_module
ENTRY test {
   a = f32[4]{0} parameter(0)
   b = f32[4]{0:S(1)} parameter(1)
   c = f32[4]{0:S(2)} parameter(2)
   d = f32[4]{0:S(3)} parameter(3)
   ROOT concat = f32[16]{0:S(2)} concatenate(a, b, c, d), dimensions={0}
   }
)hlo";
  auto hlo_module = xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  FakeHloCostAnalysisWrapper wrapper;
  ASSERT_TRUE(hlo_module->entry_computation()
                  ->Accept(wrapper.GetXlaCostAnalysis())
                  .ok());
  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();

  std::unique_ptr<PerformanceInfo> performance_info =
      wrapper.GeneratePerformanceInfo(*root);

  std::vector<std::tuple<MemorySpace, bool, int64_t>> breakdown;
  for (const PerformanceInfo::MemoryAccessed& memory_accessed :
       performance_info->memory_accessed_breakdown()) {
    breakdown.emplace_back(memory_accessed.memory_space(),
                           memory_accessed.is_read(),
                           memory_accessed.bytes_accessed());
  }
  // GetMemorySpaceMapping() lists the memory spaces in reverse order, and
  // MemorySpaceMap orders them by MemorySpace.
  EXPECT_THAT(
      breakdown,
      ElementsAre(
          std::make_tuple(PerformanceInfo::MemoryAccessed::UNKNOWN, true, 16),
          std::make_tuple(PerformanceInfo::MemoryAccessed::HBM, true, 16),
          std::make_tuple(PerformanceInfo::MemoryAccessed::CMEM, true, 16),
          std::make_tuple(PerformanceInfo::MemoryAccessed::VMEM, true, 16),
          std::make_tuple(PerformanceInfo::MemoryAccessed::VMEM, false, 64)));
}

struct NegativeCostHloCase {
  std::string test_name;
  std::string hlo_text;
};

class NegativeCostHloTest
    : public ::testing::TestWithParam<NegativeCostHloCase> {};

TEST_P(NegativeCostHloTest, ClampsSummedNegativeCostsToZero) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(GetParam().hlo_text);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  FakeHloCostAnalysisWrapper wrapper;
  absl::Status accept_status =
      (*hlo_module)->entry_computation()->Accept(wrapper.GetXlaCostAnalysis());
  ASSERT_TRUE(accept_status.ok()) << accept_status;
  const xla::HloInstruction* root =
      (*hlo_module)->entry_computation()->root_instruction();

  // Precondition: raw XLA HloCostAnalysis sums uncosted custom calls to < -1.
  ASSERT_LT(wrapper.GetXlaCostAnalysis()->flop_count(*root), -1);
  ASSERT_LT(wrapper.GetXlaCostAnalysis()->bytes_accessed(*root), -1);

  EXPECT_EQ(wrapper.GetModelFlops(*root), 0);
  EXPECT_EQ(wrapper.GetDeviceFlops(*root), 0);
  std::unique_ptr<PerformanceInfo> performance_info =
      wrapper.GeneratePerformanceInfo(*root);
  ASSERT_NE(performance_info, nullptr);
  EXPECT_EQ(performance_info->flops(), 0);
  EXPECT_EQ(performance_info->bytes_accessed(), 0);
  EXPECT_TRUE(performance_info->memory_accessed_breakdown().empty());
}

INSTANTIATE_TEST_SUITE_P(
    CompositeOpsWithUncostedCustomCalls, NegativeCostHloTest,
    ::testing::Values(
        NegativeCostHloCase{
            "ConditionalWithMultipleUncostedCustomCalls",
            R"hlo(
HloModule test_module

true_branch {
  p = f32[4]{0} parameter(0)
  c0 = f32[4]{0} custom-call(p), custom_call_target="ConcatBitcast"
  c1 = f32[4]{0} custom-call(c0), custom_call_target="ConcatBitcast"
  ROOT c2 = f32[4]{0} custom-call(c1), custom_call_target="ConcatBitcast"
}

false_branch {
  p = f32[4]{0} parameter(0)
  c0 = f32[4]{0} custom-call(p), custom_call_target="ConcatBitcast"
  ROOT c1 = f32[4]{0} custom-call(c0), custom_call_target="ConcatBitcast"
}

ENTRY test {
  predicate = pred[] parameter(0)
  x = f32[4]{0} parameter(1)
  ROOT cond = f32[4]{0} conditional(predicate, x, x), true_computation=true_branch, false_computation=false_branch
}
)hlo",
        },
        NegativeCostHloCase{
            "CallWithMultipleUncostedCustomCalls",
            R"hlo(
HloModule test_module

callee {
  p = f32[4]{0} parameter(0)
  c0 = f32[4]{0} custom-call(p), custom_call_target="ConcatBitcast"
  ROOT c1 = f32[4]{0} custom-call(c0), custom_call_target="ConcatBitcast"
}

ENTRY test {
  x = f32[4]{0} parameter(0)
  ROOT call_op = f32[4]{0} call(x), to_apply=callee
}
)hlo",
        }),
    [](const ::testing::TestParamInfo<NegativeCostHloCase>& info) {
      return info.param.test_name;
    });

constexpr absl::string_view kAddHloText = R"hlo(
HloModule test_module
ENTRY test {
  a = f32[4]{0} parameter(0)
  b = f32[4]{0} parameter(1)
  ROOT add = f32[4]{0} add(a, b)
}
)hlo";

absl::StatusOr<std::unique_ptr<xla::HloModule>> ParseAndAnalyzeModule(
    absl::string_view hlo_text, HloCostAnalysisWrapper& wrapper) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(hlo_text);
  if (!hlo_module.ok()) {
    return hlo_module.status();
  }
  absl::Status accept_status =
      (*hlo_module)->entry_computation()->Accept(wrapper.GetXlaCostAnalysis());
  if (!accept_status.ok()) {
    return accept_status;
  }
  return hlo_module;
}

TEST(HloCostAnalysisWrapperTest, GetDeviceFlopsAppliesNegativeAdjustment) {
  FakeHloCostAnalysisWrapper wrapper(/*device_flops_adjustment=*/-8);
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      ParseAndAnalyzeModule(kAddHloText, wrapper);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  const xla::HloInstruction* root =
      (*hlo_module)->entry_computation()->root_instruction();

  const int64_t raw_flops = wrapper.GetXlaCostAnalysis()->flop_count(*root);
  EXPECT_GT(raw_flops, 0);
  EXPECT_EQ(wrapper.GetDeviceFlops(*root), raw_flops + 8);
  EXPECT_EQ(wrapper.device_flops_adjustment_calls(), 1);
  EXPECT_EQ(wrapper.cost_adjustment_calls(), 1);

  // raw_flops == 0 is a valid non-negative cost, so the adjustment still
  // applies.
  const xla::HloInstruction* param = root->operand(0);
  EXPECT_EQ(wrapper.GetXlaCostAnalysis()->flop_count(*param), 0);
  EXPECT_EQ(wrapper.GetDeviceFlops(*param), 8);
  EXPECT_EQ(wrapper.device_flops_adjustment_calls(), 2);
  EXPECT_EQ(wrapper.cost_adjustment_calls(), 2);

  EXPECT_EQ(wrapper.GetModelFlops(*root), raw_flops);
  EXPECT_EQ(wrapper.GetModelFlops(*param), 0);
}

TEST(HloCostAnalysisWrapperTest,
     GetDeviceFlopsClampsOverSubtractedPositiveAdjustmentToZero) {
  constexpr int64_t kDeviceFlopsAdjustment = 100;
  FakeHloCostAnalysisWrapper wrapper(kDeviceFlopsAdjustment);
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      ParseAndAnalyzeModule(kAddHloText, wrapper);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  const xla::HloInstruction* root =
      (*hlo_module)->entry_computation()->root_instruction();

  const int64_t raw_flops = wrapper.GetXlaCostAnalysis()->flop_count(*root);
  EXPECT_GE(raw_flops, 0);
  EXPECT_LT(raw_flops - kDeviceFlopsAdjustment, -1);
  EXPECT_EQ(wrapper.GetDeviceFlops(*root), 0);
  EXPECT_EQ(wrapper.device_flops_adjustment_calls(), 1);
  EXPECT_EQ(wrapper.cost_adjustment_calls(), 1);
  EXPECT_EQ(wrapper.GetModelFlops(*root), raw_flops);
}

TEST(HloCostAnalysisWrapperTest,
     GetDeviceFlopsReturnsZeroForNegativeRawFlopsEvenWithNegativeAdjustment) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

callee {
  p = f32[4]{0} parameter(0)
  c0 = f32[4]{0} custom-call(p), custom_call_target="ConcatBitcast"
  ROOT c1 = f32[4]{0} custom-call(c0), custom_call_target="ConcatBitcast"
}

ENTRY test {
  x = f32[4]{0} parameter(0)
  single_custom_call = f32[4]{0} custom-call(x), custom_call_target="ConcatBitcast"
  ROOT call_op = f32[4]{0} call(single_custom_call), to_apply=callee
}
)hlo";
  constexpr int64_t kDeviceFlopsAdjustment = -100;
  FakeHloCostAnalysisWrapper wrapper(kDeviceFlopsAdjustment);
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      ParseAndAnalyzeModule(kHloText, wrapper);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  const xla::HloInstruction* root =
      (*hlo_module)->entry_computation()->root_instruction();

  const int64_t raw_flops = wrapper.GetXlaCostAnalysis()->flop_count(*root);
  EXPECT_LT(raw_flops, -1);
  EXPECT_GT(raw_flops - kDeviceFlopsAdjustment, 0);
  const xla::HloInstruction* single_custom_call = root->operand(0);
  EXPECT_EQ(wrapper.GetXlaCostAnalysis()->flop_count(*single_custom_call), -1);

  EXPECT_EQ(wrapper.GetDeviceFlops(*root), 0);
  EXPECT_EQ(wrapper.GetDeviceFlops(*single_custom_call), 0);
  EXPECT_EQ(wrapper.device_flops_adjustment_calls(), 0);
  EXPECT_EQ(wrapper.cost_adjustment_calls(), 0);

  EXPECT_EQ(wrapper.GetModelFlops(*root), 0);
  EXPECT_EQ(wrapper.GetModelFlops(*single_custom_call), 0);
  EXPECT_EQ(wrapper.device_flops_adjustment_calls(), 0);
  EXPECT_EQ(wrapper.cost_adjustment_calls(), 2);
}
}  // namespace
}  // namespace profiler
}  // namespace tensorflow
