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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/xla_data.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/cost_utils.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"

namespace tensorflow {
namespace profiler {
namespace {

// Clamps negative cost fields in `performance_info` to 0 so all
// PerformanceInfoWrapper accessors observe non-negative values.
void SanitizePerformanceInfo(
    PerformanceInfoWrapper::PerfInfoType& performance_info) {
  performance_info.set_flops(ValidHloCost(performance_info.flops()));
  performance_info.set_bytes_accessed(
      ValidHloCost(performance_info.bytes_accessed()));
  for (PerformanceInfoWrapper::PerfInfoType::MemoryAccessed& memory_access :
       *performance_info.mutable_memory_accessed_breakdown()) {
    memory_access.set_bytes_accessed(
        ValidHloCost(memory_access.bytes_accessed()));
  }
}

}  // namespace

MemoryAccessBreakdown PerformanceInfoWrapper::GetMemmoryAccessBreakdown()
    const {
  MemoryAccessBreakdown breakdown;
  for (const auto& m : performance_info_->memory_accessed_breakdown()) {
    auto* memory_access = breakdown.add_memory_accessed();
    memory_access->set_operation_type(m.is_read()
                                          ? OpMetrics::MemoryAccessed::READ
                                          : OpMetrics::MemoryAccessed::WRITE);
    memory_access->set_memory_space(m.memory_space());
    memory_access->set_bytes_accessed(m.bytes_accessed());
  }
  return breakdown;
}

std::unique_ptr<PerformanceInfoWrapper> PerformanceInfoWrapper::Create(
    const HloCostAnalysisWrapper* hlo_cost_analysis,
    const xla::HloInstruction* hlo_instruction) {
  std::unique_ptr<PerfInfoType> performance_info =
      hlo_cost_analysis->GeneratePerformanceInfo(*hlo_instruction);
  if (performance_info == nullptr) {
    return nullptr;
  }

  // Using `new` to access non public constructor
  return absl::WrapUnique(new PerformanceInfoWrapper(
      std::move(performance_info), hlo_instruction->opcode(),
      hlo_cost_analysis->GetDeviceFlops(*hlo_instruction),
      GetInputBitwidths(*hlo_instruction)));
}

std::unique_ptr<PerformanceInfoWrapper> PerformanceInfoWrapper::Create(
    std::unique_ptr<PerfInfoType> performance_info) {
  if (!performance_info) {
    return nullptr;
  }

  auto flops = performance_info->flops();
  std::optional<xla::HloOpcode> opcode;
  return absl::WrapUnique(new PerformanceInfoWrapper(
      std::move(performance_info), opcode, flops, /*input_bitwidths=*/{}));
}

int64_t PerformanceInfoWrapper::DeviceFlops() const { return device_flops_; }

std::vector<uint32_t> PerformanceInfoWrapper::InputBitwidths() const {
  return input_bitwidths_;
}

int64_t PerformanceInfoWrapper::ComputationalPrimitiveBitwidth() const {
  return input_bitwidths_.size() == 2 && opcode_.has_value() &&
                 opcode_ == xla::HloOpcode::kConvolution
             ? std::max(input_bitwidths_[0], input_bitwidths_[1])
             : 0;
}
PerformanceInfoWrapper::PerformanceInfoWrapper(
    std::unique_ptr<PerfInfoType> performance_info,
    std::optional<xla::HloOpcode> opcode, int64_t device_flops,
    std::vector<uint32_t> input_bitwidths)
    : performance_info_(std::move(performance_info)),
      opcode_(opcode),
      device_flops_(ValidHloCost(device_flops)),
      input_bitwidths_(input_bitwidths) {
  // Both Create() factory overloads enforce non-null `performance_info`.
  SanitizePerformanceInfo(*performance_info_);
}

}  // namespace profiler
}  // namespace tensorflow
