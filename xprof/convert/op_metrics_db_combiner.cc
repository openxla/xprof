/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/op_metrics_db_combiner.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "xla/tsl/platform/logging.h"
#include "tsl/platform/protobuf.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/source_info.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using OperationType = OpMetrics::MemoryAccessed::OperationType;

void CombinePrecisionStats(const PrecisionStats& src, PrecisionStats* dst) {
  dst->set_compute_16bit_ps(src.compute_16bit_ps() + dst->compute_16bit_ps());
  dst->set_compute_32bit_ps(src.compute_32bit_ps() + dst->compute_32bit_ps());
}

// Combines `src_children` into `dst->children()`, matching child ops by
// (hlo_module_id, name). Children are aggregated like top-level ops, so nested
// metrics (e.g. SparseCore ops under a TensorCore offload op) are summed across
// cores instead of keeping only the first core's copy.
void CombineChildren(const OpMetricsDb& src_children, OpMetrics* dst,
                     bool update_num_cores) {
  if (!dst->has_children()) {
    *dst->mutable_children() = src_children;
    return;
  }
  const bool has_precision_stats = dst->children().has_precision_stats() ||
                                   src_children.has_precision_stats();
  // OpMetricsDbCombiner only indexes ops it inserts itself, so rebuild the
  // children from the existing dst children plus src. Combining into an empty
  // db is an exact copy, so the existing values are preserved.
  OpMetricsDb combined_children;
  OpMetricsDbCombiner children_combiner(&combined_children);
  children_combiner.Combine(dst->children(), update_num_cores);
  children_combiner.Combine(src_children, update_num_cores);
  // Combine() always creates precision_stats; don't add an empty one that
  // neither input had.
  if (!has_precision_stats) combined_children.clear_precision_stats();
  *dst->mutable_children() = std::move(combined_children);
}

}  // namespace

namespace {

// Copies the metadata that CopyOpMetricsMetadata copies, except `children`,
// which OpMetricsDbCombiner::Combine merges with CombineChildren instead.
void CopyOpMetricsMetadataExceptChildren(const OpMetrics& src, OpMetrics* dst) {
  DCHECK(dst != nullptr);
  DCHECK_EQ(src.hlo_module_id(), dst->hlo_module_id());
  DCHECK_EQ(src.name(), dst->name());
  if (dst->long_name().empty()) {
    dst->set_long_name(src.long_name());
  }
  if (dst->fingerprint() == 0) {
    dst->set_fingerprint(src.fingerprint());
  }
  if (dst->category().empty()) {
    dst->set_category(src.category());
  }
  if (dst->provenance().empty()) {
    dst->set_provenance(src.provenance());
  }
  if (dst->deduplicated_name().empty()) {
    dst->set_deduplicated_name(src.deduplicated_name());
  }
  if (!dst->has_layout() && src.has_layout()) {
    *dst->mutable_layout() = src.layout();
  }
  if (!dst->has_source_info() && src.has_source_info()) {
    *dst->mutable_source_info() = src.source_info();
  }
  if (dst->core_type() == OpMetrics_TpuCoreType_UNKNOWN) {
    dst->set_core_type(src.core_type());
  }
}

}  // namespace

void CopyOpMetricsMetadata(const OpMetrics& src, OpMetrics* dst) {
  CopyOpMetricsMetadataExceptChildren(src, dst);
  // First wins, as for the other metadata. OpMetricsDbCombiner::Combine does
  // not use this: it sums children across sources (CombineChildren).
  if (!dst->has_children() && src.has_children()) {
    *dst->mutable_children() = src.children();
  }
}

void CombineOpMetrics(const OpMetrics& src, OpMetrics* dst,
                      bool update_num_cores) {
  DCHECK(dst != nullptr);
  if (dst->occurrences() == 0) {
    dst->set_min_time_ps(src.min_time_ps());
  } else {
    dst->set_min_time_ps(std::min(src.min_time_ps(), dst->min_time_ps()));
  }
  dst->set_is_eager(dst->is_eager() || src.is_eager());
  dst->set_occurrences(src.occurrences() + dst->occurrences());
  dst->set_time_ps(src.time_ps() + dst->time_ps());
  dst->set_self_time_ps(src.self_time_ps() + dst->self_time_ps());
  dst->set_normalized_time_ps(src.normalized_time_ps() +
                              dst->normalized_time_ps());
  dst->set_flops(src.flops() + dst->flops());
  dst->set_model_flops(src.model_flops() + dst->model_flops());
  dst->set_flops_v2(src.flops_v2() + dst->flops_v2());
  dst->set_model_flops_v2(src.model_flops_v2() + dst->model_flops_v2());
  dst->set_bytes_accessed(src.bytes_accessed() + dst->bytes_accessed());
  dst->set_estimated_flops(src.estimated_flops() + dst->estimated_flops());
  dst->set_estimated_bytes_accessed(src.estimated_bytes_accessed() +
                                    dst->estimated_bytes_accessed());
  dst->set_autotuned(dst->autotuned() || src.autotuned());
  if (update_num_cores) {
    dst->set_num_cores(src.num_cores() + dst->num_cores());
  }
  CombineMemoryAccessedBreakdown(src.memory_accessed_breakdown(),
                                 dst->mutable_memory_accessed_breakdown());
  dst->set_dma_stall_ps(src.dma_stall_ps() + dst->dma_stall_ps());
  if (src.has_vdd_energy_j() || dst->has_vdd_energy_j()) {
    dst->set_vdd_energy_j(src.vdd_energy_j() + dst->vdd_energy_j());
  }
}

void CombineMemoryAccessedBreakdown(
    const tsl::protobuf::RepeatedPtrField<OpMetrics_MemoryAccessed>& src,
    tsl::protobuf::RepeatedPtrField<OpMetrics_MemoryAccessed>* dst) {
  if (src.empty()) return;
  absl::flat_hash_map<std::pair<uint64_t /*memory_space*/, OperationType>,
                      OpMetrics_MemoryAccessed*>
      dst_memory_accessed_map;
  for (auto& dst_memory_accessed : *dst) {
    dst_memory_accessed_map[{dst_memory_accessed.memory_space(),
                             dst_memory_accessed.operation_type()}] =
        &dst_memory_accessed;
  }
  for (const auto& src_memory_accessed : src) {
    uint64_t memory_space = src_memory_accessed.memory_space();
    OperationType operation_type = src_memory_accessed.operation_type();
    auto*& dst_memory_accessed =
        dst_memory_accessed_map[{memory_space, operation_type}];
    if (dst_memory_accessed == nullptr) {
      dst_memory_accessed = dst->Add();
      dst_memory_accessed->set_memory_space(memory_space);
      dst_memory_accessed->set_operation_type(operation_type);
    }
    dst_memory_accessed->set_bytes_accessed(
        src_memory_accessed.bytes_accessed() +
        dst_memory_accessed->bytes_accessed());
  }
}

void OpMetricsDbCombiner::Combine(const OpMetricsDb& src,
                                  bool update_num_cores) {
  OpMetricsDb* dst = db();
  dst->set_total_host_infeed_enq_duration_ps(
      src.total_host_infeed_enq_duration_ps() +
      dst->total_host_infeed_enq_duration_ps());
  dst->set_total_host_infeed_enq_start_timestamp_ps_diff(
      src.total_host_infeed_enq_start_timestamp_ps_diff() +
      dst->total_host_infeed_enq_start_timestamp_ps_diff());
  dst->set_total_time_ps(src.total_time_ps() + dst->total_time_ps());
  dst->set_total_op_time_ps(src.total_op_time_ps() + dst->total_op_time_ps());
  dst->set_idle_time_ps(src.idle_time_ps() + dst->idle_time_ps());
  dst->set_busy_time_ps(src.busy_time_ps() + dst->busy_time_ps());
  dst->set_idle_time_high_confidence_ps(src.idle_time_high_confidence_ps() +
                                        dst->idle_time_high_confidence_ps());
  dst->set_busy_time_high_confidence_ps(src.busy_time_high_confidence_ps() +
                                        dst->busy_time_high_confidence_ps());
  dst->set_normalized_total_op_time_ps(src.normalized_total_op_time_ps() +
                                       dst->normalized_total_op_time_ps());
  CombinePrecisionStats(src.precision_stats(), dst->mutable_precision_stats());

  for (const auto& src_metrics : src.metrics_db()) {
    auto* dst_metrics = LookupOrInsertNewOpMetrics(src_metrics.hlo_module_id(),
                                                   src_metrics.name());
    CopyOpMetricsMetadataExceptChildren(src_metrics, dst_metrics);
    CombineOpMetrics(src_metrics, dst_metrics, update_num_cores);
    if (src_metrics.has_children()) {
      CombineChildren(src_metrics.children(), dst_metrics, update_num_cores);
    }
  }
}

}  // namespace profiler
}  // namespace tensorflow
