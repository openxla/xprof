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

#ifndef THIRD_PARTY_XPROF_CONVERT_GPU_HLO_TRACKER_H_
#define THIRD_PARTY_XPROF_CONVERT_GPU_HLO_TRACKER_H_

#include <algorithm>
#include <cstdint>
#include <optional>

#include "absl/base/nullability.h"
#include "xprof/utils/gpu_event_stats.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/op_utils.h"

namespace tensorflow {
namespace profiler {

// Tracks consecutive GPU stream events belonging to a single HLO op execution
// so multi-kernel lowerings are recorded as one occurrence. Destruction does
// not flush; callers must call `Flush(builder)` at end of stream.
class GpuHloTracker {
 public:
  struct EventMetrics {
    uint64_t duration_ps = 0;
    double vdd_energy_j = 0.0;
    int64_t flops = 0;
    int64_t bytes_accessed = 0;
  };

  // Coalesces an incoming XLA event into the currently tracked execution when
  // `next_instruction` matches by pointer identity and `stats.program_id`,
  // `stats.group_id`, and `stats.scope_range_id` are all equal with at least
  // one of `group_id` or `scope_range_id` set; otherwise flushes the pending
  // execution and starts tracking the new one, latching `stats.is_eager` from
  // the first sub-event. Across coalesced sub-events, `duration_ps` and
  // `vdd_energy_j` are summed while `flops` and `bytes_accessed` retain the
  // non-negative maximum (floored at 0). `next_instruction` is non-owning and
  // must remain alive until flushed either explicitly via `Flush(builder)` or
  // implicitly by a subsequent `Advance()`. Passing a null `next_instruction`
  // or unset `stats.program_id` flushes any pending op and returns. `Builder`
  // must provide `EnterOp(const DeviceOpMetricsDbBuilder::OpIdentifier&, const
  // DeviceOpMetricsDbBuilder::OpData&)`.
  template <typename Builder>
  void Advance(const HloInstructionWrapper* absl_nullable next_instruction,
               const GpuEventStats& stats, const EventMetrics& metrics,
               Builder& builder) {
    if (next_instruction == nullptr || !stats.program_id.has_value()) {
      Flush(builder);
      return;
    }
    if (!ShouldCoalesce(next_instruction, stats)) {
      Flush(builder);
      pending_ = PendingOp{
          .program_id = *stats.program_id,
          .group_id = stats.group_id,
          .scope_range_id = stats.scope_range_id,
          .is_eager = stats.is_eager,
          .hlo_instruction = next_instruction,
      };
    }
    pending_->duration_ps += metrics.duration_ps;
    pending_->vdd_energy_j += metrics.vdd_energy_j;
    // Sub-events of one HLO execution share the op-level cost.
    pending_->flops = std::max(pending_->flops, metrics.flops);
    pending_->bytes_accessed =
        std::max(pending_->bytes_accessed, metrics.bytes_accessed);
  }

  // Emits the currently tracked HLO op execution (if any) to `builder` as a
  // single occurrence and resets the tracker. Callers must invoke this at end
  // of stream because destruction does not flush. `Builder` must provide
  // `EnterOp(const DeviceOpMetricsDbBuilder::OpIdentifier&, const
  // DeviceOpMetricsDbBuilder::OpData&)`.
  template <typename Builder>
  void Flush(Builder& builder) {
    if (!pending_.has_value()) return;
    DeviceOpMetricsDbBuilder::OpIdentifier op_id = {
        .program_id = pending_->program_id,
        .name = pending_->hlo_instruction->Name(),
        .category = pending_->hlo_instruction->Category(),
        .provenance = pending_->hlo_instruction->TfOpName(),
        .deduplicated_name = pending_->hlo_instruction->DeduplicatedName(),
        .long_name = pending_->hlo_instruction->Expression(),
        .op_source_info = pending_->hlo_instruction->SourceInfo(),
    };
    DeviceOpMetricsDbBuilder::OpData event_data = {
        .is_eager = pending_->is_eager,
        .occurrences = 1,
        .time_ps = pending_->duration_ps,
        .children_time_ps = 0,
        .perf_info = pending_->hlo_instruction->GetPerformanceInfoWrapper(),
        // TODO: Differentiate flops and model flops to account for data type
        // variance.
        .flops = pending_->flops,
        .bytes_accessed = pending_->bytes_accessed,
        .model_flops = pending_->flops,
        .vdd_energy_j = pending_->vdd_energy_j,
    };
    builder.EnterOp(op_id, event_data);
    pending_.reset();
  }

 private:
  struct PendingOp {
    uint64_t duration_ps = 0;
    double vdd_energy_j = 0.0;
    uint64_t program_id = 0;
    std::optional<int64_t> group_id;
    std::optional<int64_t> scope_range_id;
    bool is_eager = false;
    const HloInstructionWrapper* absl_nonnull hlo_instruction;
    int64_t flops = 0;
    int64_t bytes_accessed = 0;
  };

  // Returns whether the incoming GPU XLA event belongs to the currently tracked
  // HLO op execution. Pointer identity on `HloInstructionWrapper` and
  // `stats.program_id` equality separate same-named ops across distinct
  // modules.
  bool ShouldCoalesce(const HloInstructionWrapper* absl_nonnull hlo_instruction,
                      const GpuEventStats& stats) const {
    if (!pending_.has_value()) return false;
    if (hlo_instruction != pending_->hlo_instruction ||
        *stats.program_id != pending_->program_id ||
        stats.group_id != pending_->group_id ||
        stats.scope_range_id != pending_->scope_range_id) {
      return false;
    }
    // Without scope_range_id (legacy or synthetic traces), only coalesce
    // grouped events so distinct ungrouped invocations remain separate.
    return stats.scope_range_id.has_value() || stats.group_id.has_value();
  }

  std::optional<PendingOp> pending_;
};

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_GPU_HLO_TRACKER_H_
