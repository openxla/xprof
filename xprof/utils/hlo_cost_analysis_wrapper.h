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

#ifndef XPROF_UTILS_HLO_COST_ANALYSIS_WRAPPER_H_
#define XPROF_UTILS_HLO_COST_ANALYSIS_WRAPPER_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/functional/any_invocable.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/hlo_cost_analysis.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/function_registry.h"
#include "xprof/utils/cost_utils.h"

namespace tensorflow {
namespace profiler {

using ::tensorflow::profiler::ValidHloCost;

struct CostAnalysisConfig {
  virtual ~CostAnalysisConfig() = default;
};

// Returns the input bitwidths of the given HLO instruction.
std::vector<uint32_t> GetInputBitwidths(const xla::HloInstruction& hlo);

// Wrapper class for mixing in unified logic across different HloCostAnalysis
// implementations.
class HloCostAnalysisWrapper {
 public:
  virtual ~HloCostAnalysisWrapper() = default;

  // Factory function type for creating a HloCostAnalysisWrapper.
  using Factory = absl::AnyInvocable<std::unique_ptr<HloCostAnalysisWrapper>()>;
  // Function type for the cost adjustment function associated with a given HLO.
  // The input is the cost associated with the HLO instruction and the output is
  // the adjusted cost.
  using CostAdjustmentFn = absl::AnyInvocable<int64_t(int64_t)>;
  // Type for mapping from XProf memory space to XLA memory space. Ordered by
  // MemorySpace so the memory accessed breakdown of an HLO instruction has a
  // deterministic order across runs.
  using MemorySpaceMap =
      absl::btree_map<PerformanceInfo::MemoryAccessed::MemorySpace, int64_t>;

  // Generates a PerformanceInfo proto for the given HLO instruction. Should be
  // used in conjunction with PerformanceInfoWrapper.
  std::unique_ptr<PerformanceInfo> GeneratePerformanceInfo(
      const xla::HloInstruction& hlo) const;

  // Returns the number of operations required to compute the HLO.
  int64_t GetModelFlops(const xla::HloInstruction& hlo) const;

  // Returns the normalized model flops against the peak bandwidth. Returns 0
  // immediately without calling GetDeviceFlopsAdjustment or
  // GetCostAdjustmentFunction when the underlying flop count is negative.
  int64_t GetDeviceFlops(const xla::HloInstruction& hlo) const;

  // Returns the underlying xla::HloCostAnalysis object. This wrapper still
  // maintains ownership of the object.
  // Note: the cost_analysis returned should never be nullptr. As it should be
  // dedicated constructed tied to a specific device type.
  virtual xla::HloCostAnalysis* GetXlaCostAnalysis() const = 0;

 protected:
  // Returns a function that can be used to adjust the associated costs for the
  // given HLO instruction. Overrides should clamp negative costs to 0 (e.g.,
  // via ValidHloCost) and return 0 for an input of 0. GetDeviceFlops bypasses
  // this hook when raw flops are negative.
  virtual CostAdjustmentFn GetCostAdjustmentFunction(
      const xla::HloInstruction& hlo) const {
    return ValidHloCost;
  };

  // Returns a mapping from XProf memory space to XLA memory space.
  virtual MemorySpaceMap GetMemorySpaceMapping() const = 0;

  // Returns the flops adjustment for the given HLO instruction (e.g., when
  // quantization is used). GetDeviceFlops subtracts this value from
  // non-negative raw flop counts (so negative values increase device flops)
  // and does not call this method when raw flops are negative.
  virtual int64_t GetDeviceFlopsAdjustment(
      const xla::HloInstruction& hlo) const = 0;
};
using HloCostAnalysisWrapperRegistry = FunctionRegistry<
        std::string, std::unique_ptr<HloCostAnalysisWrapper>(
                         const CostAnalysisConfig* cost_analysis_config)>;

// Returns the HloCostAnalysisWrapperRegistry, which is used to register and
// create HloCostAnalysisWrapper instances for different device types.
//
// To register a new HloCostAnalysisWrapper, create a .cc file and use the
// following code:
//   const auto kUnused = GetHloCostAnalysisWrapperRegistry().Register(
//      "function_name_to_be_registered",
//      [](const CostAnalysisConfig* config) {
//        return std::make_unique<MyHloCostAnalysisWrapper>(config);
//      });
//
// To create a HloCostAnalysisWrapper, use the following code:
//   auto creator =
//   GetHloCostAnalysisWrapperRegistry().Get("function_name_to_be_registered");
//   if (creator) {
//     std::unique_ptr<HloCostAnalysisWrapper> wrapper = creator(config);
//   }
HloCostAnalysisWrapperRegistry& GetHloCostAnalysisWrapperRegistry();

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_UTILS_HLO_COST_ANALYSIS_WRAPPER_H_
