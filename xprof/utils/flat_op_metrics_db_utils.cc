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

// This file contains utilities for building and manipulating FlatOpMetricsDb,
// which is a flattened representation of operation metrics, used for profiling
// and performance analysis.

#include "xprof/utils/flat_op_metrics_db_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/tf_op_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "plugin/xprof/protobuf/flat_op_metrics.pb.h"
#include "plugin/xprof/protobuf/source_info.pb.h"
#include "xprof/utils/cost_utils.h"
#include "xprof/utils/op_metrics_db_utils.h"

namespace tensorflow {
namespace profiler {

using tsl::profiler::StatType;
using tsl::profiler::XEventMetadataVisitor;
using tsl::profiler::XStatVisitor;

namespace {

const int64_t kSingleOccurrence = 1;
constexpr uint64_t kRootSymbolId = 0;

// Extracts the source filename and line from the input `source_top_line`, which
// is in the format of `<source_filename>:<source_line_number>`.
absl::StatusOr<std::pair<std::string, int32_t>>
ExtractSourceFileNameAndLineNumber(absl::string_view source_top_line) {
  const auto delimiterPos = source_top_line.find(':');
  if (delimiterPos == std::string_view::npos) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid source info expression: '",
                     std::string(source_top_line), "'"));
  }
  const auto source_file = source_top_line.substr(0, delimiterPos);
  const auto line_str = source_top_line.substr(delimiterPos + 1);
  int32_t source_line;
  if (!absl::SimpleAtoi(line_str, &source_line)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid source line: '", std::string(line_str), "'"));
  }
  return std::make_pair(std::string(source_file), source_line);
}

// Populates the source filename and line number in the `source_info` from the
// input `source_top_line`, which is expected to be in the format of
// `<source_filename>:<source_line_number>`. If the `source_top_line` is not in
// the expected format, then `source_info` will not be populated.`
void PopulateSourceInfo(absl::string_view source_top_line,
                        tensorflow::profiler::SourceInfo& source_info) {
  const auto file_and_line =
      ExtractSourceFileNameAndLineNumber(source_top_line);
  if (file_and_line.ok()) {
    source_info.set_file_name(std::move(file_and_line->first));
    source_info.set_line_number(file_and_line->second);
  } else {
    LOG(ERROR) << "Failed to extract source filename and line from the input "
                  "source_top_line: '"
               << source_top_line
               << "' with status: " << file_and_line.status();
  }
}

// Extracts metadata from an XEventMetadataVisitor and populates the
// corresponding fields in a FlatOpMetrics protobuf message.
// This function handles names, categories, and various statistics associated
// with the event.
void SetOpMetadataFromHloEventMetadata(
    const XEventMetadataVisitor& hlo_event_metadata,
    FlatOpMetrics* op_metrics) {
  // Fill Names & Categories group.
  // We prefer the display name if available, as it is usually more readable.
  if (hlo_event_metadata.HasDisplayName()) {
    op_metrics->set_hlo_name(std::string(hlo_event_metadata.DisplayName()));
    op_metrics->set_long_name(std::string(hlo_event_metadata.Name()));
  } else {
    op_metrics->set_hlo_name(std::string(hlo_event_metadata.Name()));
  }

  // Iterate through all statistics associated with the event metadata.
  hlo_event_metadata.ForEachStat([&](const XStatVisitor& stat) {
    if (stat.Type().has_value()) {
      switch (static_cast<StatType>(*stat.Type())) {
        case StatType::kProgramId:
          // Fill Hierarchy & Identification.
          // The program ID maps to the HLO module ID in FlatOpMetrics.
          op_metrics->set_hlo_module_id(stat.IntOrUintValue());
          break;

        case StatType::kSymbolId:
          // Fill Hierarchy & Identification.
          op_metrics->set_symbol_id(stat.IntOrUintValue());
          break;

        case StatType::kHloCategory:
          // Fill Names & Categories.
          op_metrics->set_category(std::string(stat.StrOrRefValue()));
          break;

        case StatType::kTfOp:
          // Fill Names & Categories.
          // Provenance indicates the source operation (e.g., TF or JAX op).
          op_metrics->set_provenance(std::string(stat.StrOrRefValue()));
          break;

        case StatType::kFlops: {
          // Fill Performance Metrics.
          // We populate both deprecated and v2 fields for compatibility.
          const uint64_t flops = NonNegativeIntOrUintValue(stat);
          op_metrics->set_flops(flops);
          op_metrics->set_flops_v2(static_cast<double>(flops));
          break;
        }

        case StatType::kModelFlops: {
          // Fill Performance Metrics.
          const uint64_t model_flops = NonNegativeIntOrUintValue(stat);
          op_metrics->set_model_flops(model_flops);
          op_metrics->set_model_flops_v2(static_cast<double>(model_flops));
          break;
        }

        case StatType::kBytesAccessed:
          // Fill Performance Metrics.
          op_metrics->set_bytes_accessed(NonNegativeIntOrUintValue(stat));
          break;

        case StatType::kDeduplicatedName:
          // Fill Names & Categories.
          op_metrics->set_deduplicated_name(std::string(stat.StrOrRefValue()));
          break;

        case StatType::kMemoryAccessBreakdown: {
          // Fill Memory Breakdown.
          // Parse the serialized MemoryAccessBreakdown proto.
          tensorflow::profiler::MemoryAccessBreakdown breakdown;
          const auto& value = stat.BytesValue();
          if (breakdown.ParseFromString(value)) {
            for (const auto& mem_accessed : breakdown.memory_accessed()) {
              auto* flat_mem_accessed =
                  op_metrics->add_memory_accessed_breakdown();
              flat_mem_accessed->set_operation_type(
                  static_cast<FlatOpMetrics::MemoryAccessed::OperationType>(
                      mem_accessed.operation_type()));
              flat_mem_accessed->set_memory_space(mem_accessed.memory_space());
              flat_mem_accessed->set_bytes_accessed(
                  mem_accessed.bytes_accessed());
            }
          }
          break;
        }

        case StatType::kSourceInfo:
          PopulateSourceInfo(stat.StrOrRefValue(),
                             *op_metrics->mutable_source_info());
          break;

        case StatType::kSourceStack:
          op_metrics->mutable_source_info()->set_stack_frame(
              std::string(stat.StrOrRefValue()));
          break;

        default:
          break;
      }
    }
  });
}

// Extracts execution metrics from an XEventVisitor and populates or updates
// the corresponding fields in a FlatOpMetrics protobuf message.
// If the metrics already exist (occurrences > 0), the new metrics are
// aggregated.
void SetOpMetricsFromHloEvent(const tsl::profiler::XEventVisitor& hlo_event,
                              FlatOpMetrics* flat_op_metrics) {
  uint64_t duration_ps = hlo_event.DurationPs();
  uint64_t min_duration_ps = duration_ps;
  uint64_t self_duration_ps = duration_ps;
  uint64_t normalized_duration_ps = 0;
  uint64_t dma_stall_ps = 0;
  // LLO-derived estimated cost of a custom call. It is reported per event (not
  // on the event metadata) and is already a total for the event, so it is
  // accumulated as is and not scaled by occurrences.
  double estimated_flops = 0;
  double estimated_bytes_accessed = 0;

  // Extract durations and estimated costs from stats if available.
  hlo_event.ForEachStat([&](const XStatVisitor& stat) {
    if (!stat.Type()) return;
    switch (static_cast<StatType>(*stat.Type())) {
      case StatType::kMinDurationPs:
        min_duration_ps = stat.IntValue();
        break;
      case StatType::kSelfDurationPs:
        self_duration_ps = stat.IntValue();
        break;
      case StatType::kDmaStallDurationPs:
        dma_stall_ps = stat.IntValue();
        break;
      case StatType::kEstimatedFlops:
        estimated_flops += static_cast<double>(NonNegativeIntOrUintValue(stat));
        break;
      case StatType::kEstimatedBytesAccessed:
        estimated_bytes_accessed +=
            static_cast<double>(NonNegativeIntOrUintValue(stat));
        break;
      default:
        break;
    }
  });

  // Calculate normalized duration if time scale multiplier is present.
  std::optional<XStatVisitor> time_scale_multiplier_stat =
      hlo_event.GetStat(StatType::kTimeScaleMultiplier);
  if (time_scale_multiplier_stat.has_value()) {
    normalized_duration_ps =
        duration_ps * time_scale_multiplier_stat->DoubleValue();
  }

  const int64_t num_occurrences =
      std::max(kSingleOccurrence, hlo_event.NumOccurrences());
  // If this is the first occurrence, we initialize the metrics.
  if (flat_op_metrics->occurrences() == 0) {
    // Fill Names & Categories.
    SetOpMetadataFromHloEventMetadata(hlo_event.Metadata(), flat_op_metrics);

    // Fill Performance Metrics.
    flat_op_metrics->set_occurrences(num_occurrences);

    // Fill Execution Context & Target.
    flat_op_metrics->set_num_cores(1);

    // Fill Time Metrics (in picoseconds).
    flat_op_metrics->set_time_ps(duration_ps);
    flat_op_metrics->set_min_time_ps(min_duration_ps);
    flat_op_metrics->set_self_time_ps(self_duration_ps);
    flat_op_metrics->set_normalized_time_ps(normalized_duration_ps);
    flat_op_metrics->set_dma_stall_ps(dma_stall_ps);
    flat_op_metrics->set_estimated_flops(estimated_flops);
    flat_op_metrics->set_estimated_bytes_accessed(estimated_bytes_accessed);
  } else {
    // If this operation has been seen before, we update the metrics by
    // aggregating them.

    // Update Performance Metrics.
    flat_op_metrics->set_occurrences(flat_op_metrics->occurrences() +
                                     num_occurrences);

    // Update Time Metrics (in picoseconds).
    flat_op_metrics->set_time_ps(flat_op_metrics->time_ps() + duration_ps);
    flat_op_metrics->set_min_time_ps(
        std::min<uint64_t>(flat_op_metrics->min_time_ps(), min_duration_ps));
    flat_op_metrics->set_self_time_ps(flat_op_metrics->self_time_ps() +
                                      self_duration_ps);
    flat_op_metrics->set_normalized_time_ps(
        flat_op_metrics->normalized_time_ps() + normalized_duration_ps);
    flat_op_metrics->set_dma_stall_ps(flat_op_metrics->dma_stall_ps() +
                                      dma_stall_ps);
    flat_op_metrics->set_estimated_flops(flat_op_metrics->estimated_flops() +
                                         estimated_flops);
    flat_op_metrics->set_estimated_bytes_accessed(
        flat_op_metrics->estimated_bytes_accessed() + estimated_bytes_accessed);
  }
}

// Merges metrics from a source FlatOpMetrics into a destination FlatOpMetrics.
// This is used to aggregate metrics from multiple occurrences or different
// threads/cores.
void MergeOpMetrics(const FlatOpMetrics& src, FlatOpMetrics& dst) {
  // If the destination is empty, we can simply copy the source.
  if (dst.occurrences() == 0) {
    dst = src;
  } else {
    // Otherwise, we aggregate the metrics.

    // Merge Performance Metrics.
    dst.set_occurrences(src.occurrences() + dst.occurrences());

    // Merge Execution Context & Target.
    dst.set_core_type(src.core_type());

    // Merge Time Metrics (in picoseconds).
    dst.set_time_ps(src.time_ps() + dst.time_ps());

    // For min time, we take the minimum of both.
    dst.set_min_time_ps(
        std::min<uint64_t>(src.min_time_ps(), dst.min_time_ps()));

    dst.set_self_time_ps(src.self_time_ps() + dst.self_time_ps());
    dst.set_dma_stall_ps(src.dma_stall_ps() + dst.dma_stall_ps());
    dst.set_normalized_time_ps(src.normalized_time_ps() +
                               dst.normalized_time_ps());

    // The estimated cost of a custom call is a per-event total, so it is
    // summed across events rather than scaled by occurrences.
    dst.set_estimated_flops(dst.estimated_flops() + src.estimated_flops());
    dst.set_estimated_bytes_accessed(dst.estimated_bytes_accessed() +
                                     src.estimated_bytes_accessed());
  }
}

// Adjusts FLOPs and bytes accessed metrics by multiplying them by the number
// of occurrences. This is needed because the raw metrics from events are
// usually per-occurrence, but we want total metrics in the finalized database.
void AdjustFlopsAndBytesAccessed(FlatOpMetrics& op_metrics) {
  op_metrics.set_flops(op_metrics.flops() * op_metrics.occurrences());
  op_metrics.set_flops_v2(op_metrics.flops_v2() * op_metrics.occurrences());

  // If model_flops is explicitly set, we scale it.
  // Otherwise, we fallback to scaling the standard flops.
  if (op_metrics.model_flops() > 0) {
    op_metrics.set_model_flops(op_metrics.model_flops() *
                               op_metrics.occurrences());
    op_metrics.set_model_flops_v2(op_metrics.model_flops_v2() *
                                  op_metrics.occurrences());
  } else {
    op_metrics.set_model_flops(op_metrics.flops());
    op_metrics.set_model_flops_v2(op_metrics.flops_v2());
  }

  op_metrics.set_bytes_accessed(op_metrics.bytes_accessed() *
                                op_metrics.occurrences());

  // Scale memory access breakdown by occurrences as well.
  for (auto& memory_access : *op_metrics.mutable_memory_accessed_breakdown()) {
    memory_access.set_bytes_accessed(memory_access.bytes_accessed() *
                                     op_metrics.occurrences());
  }
}

// Returns true if `key` identifies an HLO op that can be aggregated into
// `flat_op_metric_`. Events without a program or symbol ID cannot be keyed by
// `(program_id, symbol_id)`, and `kRootSymbolId` (0) is reserved for synthetic
// module-root events rather than individual HLO ops.
bool IsAggregatableOpKey(const XEventsFlatOpMetricsDbBuilder::OpKey& key) {
  return key.program_id.has_value() && key.symbol_id.has_value() &&
         *key.symbol_id != kRootSymbolId;
}

// Appends `op_metrics` to `db` and accumulates its self time and normalized
// self time into `db`'s summary totals.
void EmitOpMetrics(FlatOpMetrics&& op_metrics, FlatOpMetricsDb& db) {
  db.set_total_op_time_ps(db.total_op_time_ps() + op_metrics.self_time_ps());
  db.set_normalized_total_op_time_ps(
      db.normalized_total_op_time_ps() +
      static_cast<uint64_t>(
          op_metrics.self_time_ps() *
          tsl::profiler::SafeDivide(op_metrics.normalized_time_ps() * 1.0,
                                    op_metrics.time_ps())));
  *db.add_op_instances() = std::move(op_metrics);
}

}  // namespace

// Constructor for FlatOpMetricsDbBuilder.
// Initializes the builder with a pointer to the FlatOpMetricsDb to be
// populated. It also builds a lookup map for fast access to existing metrics.
FlatOpMetricsDbBuilder::FlatOpMetricsDbBuilder(FlatOpMetricsDb* db) : db_(db) {
  DCHECK_NE(db_, nullptr);
  for (auto& op_metrics : *db_->mutable_op_instances()) {
    op_metrics_map_[op_metrics.hlo_module_id()][op_metrics.hlo_name()] =
        &op_metrics;
  }
}

// Looks up an existing FlatOpMetrics instance for the given HLO module ID and
// name. If it doesn't exist, a new one is inserted and initialized with the ID
// and name.
FlatOpMetrics* FlatOpMetricsDbBuilder::LookupOrInsertNewFlatOpMetrics(
    uint64_t hlo_module_id, absl::string_view hlo_name) {
  ModuleMap& module_map = op_metrics_map_[hlo_module_id];
  if (auto it = module_map.find(hlo_name); it != module_map.end()) {
    return it->second;
  }
  FlatOpMetrics* op_metrics = db_->add_op_instances();
  op_metrics->set_hlo_module_id(hlo_module_id);
  op_metrics->set_hlo_name(hlo_name);
  module_map.emplace(hlo_name, op_metrics);
  return op_metrics;
}

// Creates a FlatOpMetrics message from a tsl::profiler::XEventVisitor.
// This is a static helper method.
FlatOpMetrics XEventsFlatOpMetricsDbBuilder::FromXEvent(
    const tsl::profiler::XEventVisitor& xevent) {
  FlatOpMetrics op_metrics;
  SetOpMetricsFromHloEvent(xevent, &op_metrics);
  return op_metrics;
}

XEventsFlatOpMetricsDbBuilder::OpKey
XEventsFlatOpMetricsDbBuilder::GetFlatOpKeyFromXEvent(
    const tsl::profiler::XEventVisitor& event) {
  XEventsFlatOpMetricsDbBuilder::OpKey op_key;
  if (event.metadata() == nullptr) return op_key;
  tsl::profiler::XEventMetadataVisitor metadata = event.Metadata();
  if (auto stat = metadata.GetStat(StatType::kProgramId); stat.has_value()) {
    op_key.program_id = stat->IntOrUintValue();
  }
  if (auto stat = metadata.GetStat(StatType::kSymbolId); stat.has_value()) {
    op_key.symbol_id = stat->IntOrUintValue();
  }
  return op_key;
}

// Adds an operation metric from a tsl::profiler::XEventVisitor to the builder.
// It extracts the key and aggregates the metrics.
void XEventsFlatOpMetricsDbBuilder::AddOpMetric(
    const tsl::profiler::XEventVisitor& event) {
  const OpKey key = GetFlatOpKeyFromXEvent(event);
  if (!IsAggregatableOpKey(key)) return;
  SetOpMetricsFromHloEvent(event,
                           &flat_op_metric_[*key.program_id][*key.symbol_id]);
}

// Adds a FlatOpMetrics message with a specific OpKey to the builder.
// This handles the actual aggregation logic.
void XEventsFlatOpMetricsDbBuilder::AddOpMetric(const FlatOpMetrics& op_metrics,
                                                const OpKey& key) {
  if (!IsAggregatableOpKey(key)) return;
  MergeOpMetrics(
      op_metrics,
      flat_op_metric_[key.program_id.value()][key.symbol_id.value()]);
}

// Finalizes the database and sets the total time.
// This overload accepts a total time in picoseconds.
// Currently, it just calls the parameterless Finalize() and returns the result.
// TODO: Implement SetTotalTimePs and AddIdleOp for FlatOpMetricsDb if needed.
FlatOpMetricsDb XEventsFlatOpMetricsDbBuilder::Finalize(
    uint64_t total_time_ps) {
  FlatOpMetricsDb db = Finalize();
  SetTotalTimePs(db, total_time_ps);
  AddIdleOp(db);
  return db;
}

// Finalizes the database by aggregating all collected metrics.
// It iterates through the internal map, adjusts flops and bytes accessed,
// and adds the metrics to the FlatOpMetricsDb proto message.
FlatOpMetricsDb XEventsFlatOpMetricsDbBuilder::Finalize() {
  FlatOpMetricsDb db;

  // Iterate over all programs and symbols to collect metrics.
  for (auto& [program_id, op_metric_by_symbol] : flat_op_metric_) {
    for (auto& [symbol_id, op_metrics] : op_metric_by_symbol) {
      // Scale metrics by occurrences before adding to the DB.
      AdjustFlopsAndBytesAccessed(op_metrics);
      EmitOpMetrics(std::move(op_metrics), db);
    }
  }
  return db;
}

// Finalizes the database by Topologically Sorting the operations.
FlatOpMetricsDb XEventsFlatOpMetricsDbBuilder::FinalizeSorted() {
  FlatOpMetricsDb db;

  // Store nodes in a dense vector indexed by position so ops without an
  // explicit op_id (or with colliding names) cannot overwrite each other.
  std::vector<FlatOpMetrics> nodes;
  absl::flat_hash_map<uint64_t, std::vector<size_t>> children_map;
  std::queue<size_t> roots_queue;

  for (auto& [program_id, op_metric_by_symbol] : flat_op_metric_) {
    for (auto& [symbol_id, op_metrics] : op_metric_by_symbol) {
      AdjustFlopsAndBytesAccessed(op_metrics);
      const size_t idx = nodes.size();
      const uint64_t parent_id = op_metrics.parent_op_id();
      nodes.push_back(std::move(op_metrics));

      if (parent_id == 0) {
        roots_queue.push(idx);
      } else {
        children_map[parent_id].push_back(idx);
      }
    }
  }
  flat_op_metric_.clear();
  db.mutable_op_instances()->Reserve(nodes.size());
  std::vector<bool> emitted(nodes.size(), false);

  while (!roots_queue.empty()) {
    const size_t idx = roots_queue.front();
    roots_queue.pop();
    if (emitted[idx]) continue;
    emitted[idx] = true;

    const uint64_t curr_op_id = nodes[idx].op_id();
    EmitOpMetrics(std::move(nodes[idx]), db);

    if (curr_op_id != 0) {
      if (auto it = children_map.find(curr_op_id); it != children_map.end()) {
        for (size_t child_idx : it->second) {
          roots_queue.push(child_idx);
        }
        children_map.erase(it);
      }
    }
  }

  // Preserve orphan nodes (nodes whose parent_op_id was missing/filtered out).
  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    if (emitted[idx]) continue;
    EmitOpMetrics(std::move(nodes[idx]), db);
  }

  return db;
}

// Finalizes the database with Topologically sorted operations and add total
// time.
FlatOpMetricsDb XEventsFlatOpMetricsDbBuilder::FinalizeSorted(
    uint64_t total_time_ps) {
  FlatOpMetricsDb db = FinalizeSorted();
  SetTotalTimePs(db, total_time_ps);
  AddIdleOp(db);
  return db;
}

void AddIdleOp(FlatOpMetricsDb& db) {
  uint64_t idle_time_ps = IdleTimePs(db);
  // Update only the top-level device idle record (parent_op_id == 0) so nested
  // child idle records attributed under a parent op remain intact.
  for (FlatOpMetrics& op : *db.mutable_op_instances()) {
    if (IsIdleOp(op) && op.parent_op_id() == 0) {
      SetIdleOp(idle_time_ps, op);
      return;
    }
  }
  SetIdleOp(idle_time_ps, *db.add_op_instances());
}

uint64_t IdleTimePs(const FlatOpMetricsDb& db) {
  DCHECK_GE(db.total_time_ps(), db.total_op_time_ps());
  return db.total_time_ps() - db.total_op_time_ps();
}

double IdleTimeRatio(const FlatOpMetricsDb& db) {
  return 1.0 -
         tsl::profiler::SafeDivide(db.total_op_time_ps(), db.total_time_ps());
}

void SetIdleOp(uint64_t idle_time_ps, FlatOpMetrics& idle_op) {
  // Assign a deterministic non-zero op_id for top-level idle records matching
  // post-symbolization idle records so downstream flat DB combiners merge them
  // consistently across hosts, while leaving caller-assigned nested op_ids
  // untouched.
  if (idle_op.parent_op_id() == 0) {
    idle_op.set_op_id(StableOpId(/*hlo_module_id=*/0, kIdle));
  }
  idle_op.set_hlo_name(kIdle);
  idle_op.set_category(kIdle);
  idle_op.set_occurrences(0);
  idle_op.set_time_ps(idle_time_ps);
  idle_op.set_self_time_ps(idle_time_ps);
}

namespace {

class DeviceTfFlatOpMetricsDbBuilder : public FlatOpMetricsDbBuilder {
 public:
  explicit DeviceTfFlatOpMetricsDbBuilder(FlatOpMetricsDb* db)
      : FlatOpMetricsDbBuilder(db) {}

  void UpdateTfOpMetricsWithDeviceOpMetrics(
      absl::string_view tf_op_name, absl::string_view tf_op_type,
      const FlatOpMetrics& device_op_metrics) {
    FlatOpMetrics* tf_op_metrics =
        FlatOpMetricsDbBuilder::LookupOrInsertNewFlatOpMetrics(
            /*hlo_module_id=*/0, tf_op_name);
    if (tf_op_metrics->category().empty()) {
      tf_op_metrics->set_category(tf_op_type == tsl::profiler::kUnknownOp
                                      ? "Unknown"
                                      : std::string(tf_op_type));
    }
    tf_op_metrics->set_is_eager(device_op_metrics.is_eager());
    // The occurrences of a TF-op is the maximum among the occurrences of all
    // device ops that it contains.
    tf_op_metrics->set_occurrences(std::max<uint64_t>(
        tf_op_metrics->occurrences(), device_op_metrics.occurrences()));
    tf_op_metrics->set_time_ps(tf_op_metrics->time_ps() +
                               device_op_metrics.time_ps());
    tf_op_metrics->set_self_time_ps(tf_op_metrics->self_time_ps() +
                                    device_op_metrics.self_time_ps());
    tf_op_metrics->set_flops(tf_op_metrics->flops() +
                             device_op_metrics.flops());
    tf_op_metrics->set_flops_v2(tf_op_metrics->flops_v2() +
                                device_op_metrics.flops_v2());
    tf_op_metrics->set_model_flops(tf_op_metrics->model_flops() +
                                   device_op_metrics.model_flops());
    tf_op_metrics->set_model_flops_v2(tf_op_metrics->model_flops_v2() +
                                      device_op_metrics.model_flops_v2());
    tf_op_metrics->set_bytes_accessed(tf_op_metrics->bytes_accessed() +
                                      device_op_metrics.bytes_accessed());
    tf_op_metrics->set_estimated_flops(tf_op_metrics->estimated_flops() +
                                       device_op_metrics.estimated_flops());
    tf_op_metrics->set_estimated_bytes_accessed(
        tf_op_metrics->estimated_bytes_accessed() +
        device_op_metrics.estimated_bytes_accessed());
    tf_op_metrics->set_core_type(device_op_metrics.core_type());
  }
};

}  // namespace

FlatOpMetricsDb CreateTfMetricsDbFromDeviceOpMetricsDb(
    const FlatOpMetricsDb& device_op_metrics_db, bool with_idle) {
  FlatOpMetricsDb tf_op_metrics_db;
  DeviceTfFlatOpMetricsDbBuilder builder(&tf_op_metrics_db);
  for (const auto& device_op_metrics : device_op_metrics_db.op_instances()) {
    // Fusion children are stored as top-level entries in the flat DB, but their
    // time, flops and bytes are already accounted for by the parent fusion.
    // Skip them to match the legacy OpMetricsDb, where children are nested.
    if (device_op_metrics.is_fusion_child()) continue;
    if (IsIdleOp(device_op_metrics)) {
      if (with_idle) {
        builder.UpdateTfOpMetricsWithDeviceOpMetrics(kIdle, kIdle,
                                                     device_op_metrics);
      }
    } else if (device_op_metrics.provenance().empty()) {
      builder.UpdateTfOpMetricsWithDeviceOpMetrics(device_op_metrics.hlo_name(),
                                                   tsl::profiler::kUnknownOp,
                                                   device_op_metrics);
    } else {
      tsl::profiler::TfOp tf_op =
          tsl::profiler::ParseTfOpFullname(device_op_metrics.provenance());
      builder.UpdateTfOpMetricsWithDeviceOpMetrics(tf_op.name, tf_op.type,
                                                   device_op_metrics);
    }
  }
  tf_op_metrics_db.set_total_op_time_ps(
      device_op_metrics_db.total_op_time_ps());

  tf_op_metrics_db.set_total_time_ps(
      with_idle ? device_op_metrics_db.total_time_ps()
                : device_op_metrics_db.total_op_time_ps());

  return tf_op_metrics_db;
}

}  // namespace profiler
}  // namespace tensorflow
