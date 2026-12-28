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

#include "xprof/utils/op_metrics_db_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stack>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/tf_op_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/source_info.pb.h"
#include "xprof/utils/cost_utils.h"

namespace tensorflow {
namespace profiler {

ABSL_CONST_INIT const absl::string_view kIdle = "IDLE";
ABSL_CONST_INIT const uint32_t kSparseCoreIndexStart = 1000000;
const int64_t kSingleOccurrence = 1;

namespace {

constexpr uint64_t kRootSymbolId = 0;

using tsl::profiler::StatType;
using tsl::profiler::XEventMetadataVisitor;
using tsl::profiler::XStatVisitor;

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

// Populates the source filename and line number in the `op_metrics` from the
// input `source_top_line`, which is expected to be in the format of
// `<source_filename>:<source_line_number>`. If the `source_top_line` is not in
// the expected format, then `op_metrics` will not be populated.`
void PopulateSourceInfo(absl::string_view source_top_line,
                        SourceInfo& source_info) {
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

class DeviceTfOpMetricsDbBuilder : public OpMetricsDbBuilder {
 public:
  explicit DeviceTfOpMetricsDbBuilder(OpMetricsDb* db)
      : OpMetricsDbBuilder(db) {}

  void UpdateTfOpMetricsWithDeviceOpMetrics(
      absl::string_view tf_op_name, absl::string_view tf_op_type,
      const OpMetrics& device_op_metrics) {
    OpMetrics* tf_op_metrics = OpMetricsDbBuilder::LookupOrInsertNewOpMetrics(
        /*hlo_module_id=*/0, tf_op_name);
    if (tf_op_metrics->category().empty()) {
      tf_op_metrics->set_category(tf_op_type == tsl::profiler::kUnknownOp
                                      ? "Unknown"
                                      : std::string(tf_op_type));
    }
    tf_op_metrics->set_is_eager(device_op_metrics.is_eager());
    // The occurrences of a TF-op is the maximum among the occurrences of all
    // device ops that it contains.
    tf_op_metrics->set_occurrences(std::max(tf_op_metrics->occurrences(),
                                            device_op_metrics.occurrences()));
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

void SetOpMetadataFromHloEventMetadata(
    const XEventMetadataVisitor& hlo_event_metadata, OpMetrics* op_metrics,
    OpMetadataDetail metadata_detail = OpMetadataDetail::kFull) {
  const bool include_source_info_and_children =
      metadata_detail == OpMetadataDetail::kFull;
  if (hlo_event_metadata.HasDisplayName()) {
    op_metrics->set_name(std::string(hlo_event_metadata.DisplayName()));
    op_metrics->set_long_name(std::string(hlo_event_metadata.Name()));
  } else {
    op_metrics->set_name(std::string(hlo_event_metadata.Name()));
  }
  hlo_event_metadata.ForEachStat([&](const XStatVisitor& stat) {
    if (stat.Type().has_value()) {
      switch (static_cast<StatType>(*stat.Type())) {
        case StatType::kProgramId:
          op_metrics->set_hlo_module_id(stat.IntOrUintValue());
          break;
        case StatType::kHloCategory:
          op_metrics->set_category(std::string(stat.StrOrRefValue()));
          break;
        case StatType::kTfOp:
          op_metrics->set_provenance(std::string(stat.StrOrRefValue()));
          break;
        case StatType::kFlops: {
          const uint64_t flops = NonNegativeIntOrUintValue(stat);
          op_metrics->set_flops(flops);
          op_metrics->set_flops_v2(static_cast<double>(flops));
          break;
        }
        case StatType::kModelFlops: {
          const uint64_t model_flops = NonNegativeIntOrUintValue(stat);
          op_metrics->set_model_flops(model_flops);
          op_metrics->set_model_flops_v2(static_cast<double>(model_flops));
          break;
        }
        case StatType::kBytesAccessed:
          op_metrics->set_bytes_accessed(NonNegativeIntOrUintValue(stat));
          break;
        case StatType::kMemoryAccessBreakdown: {
          tensorflow::profiler::MemoryAccessBreakdown breakdown;
          const auto& value = stat.BytesValue();
          if (breakdown.ParseFromString(value)) {
            *op_metrics->mutable_memory_accessed_breakdown() =
                breakdown.memory_accessed();
          }
          break;
        }
        case StatType::kDeduplicatedName:
          op_metrics->set_deduplicated_name(std::string(stat.StrOrRefValue()));
          break;
        case StatType::kSourceInfo:
          if (include_source_info_and_children) {
            PopulateSourceInfo(stat.StrOrRefValue(),
                               *op_metrics->mutable_source_info());
          }
          break;
        case StatType::kSourceStack:
          if (include_source_info_and_children) {
            op_metrics->mutable_source_info()->set_stack_frame(
                std::string(stat.StrOrRefValue()));
          }
          break;
        default:
          break;
      }
    }
  });
  if (include_source_info_and_children) {
    hlo_event_metadata.ForEachChild(
        [&](const XEventMetadataVisitor& child_hlo_event_metadata) {
          OpMetrics* child = op_metrics->mutable_children()->add_metrics_db();
          child->set_occurrences(1);
          SetOpMetadataFromHloEventMetadata(child_hlo_event_metadata, child,
                                            metadata_detail);
        });
  }
}

// Costs of a single HLO event.
struct HloEventCosts {
  int64_t occurrences = kSingleOccurrence;
  uint64_t time_ps = 0;
  uint64_t min_time_ps = 0;
  uint64_t self_time_ps = 0;
  // Duration normalized given the scaling factor.
  uint64_t normalized_time_ps = 0;
  uint64_t dma_stall_ps = 0;
  std::optional<double> vdd_energy_j;
  // LLO-derived estimated cost of a custom call. It is reported per event (not
  // on the event metadata) and is already a total for the event, so it is
  // accumulated as is and not scaled by occurrences.
  double estimated_flops = 0;
  double estimated_bytes_accessed = 0;
};

// Returns the costs of `hlo_event` read from its stats. The event duration is
// the default time, min time and self time, and the base of the normalized
// time.
HloEventCosts GetHloEventCosts(const tsl::profiler::XEventVisitor& hlo_event) {
  const uint64_t duration_ps = hlo_event.DurationPs();
  HloEventCosts costs;
  costs.occurrences = std::max(kSingleOccurrence, hlo_event.NumOccurrences());
  costs.time_ps = duration_ps;
  costs.min_time_ps = duration_ps;
  costs.self_time_ps = duration_ps;
  hlo_event.ForEachStat([&](const XStatVisitor& stat) {
    if (stat.Name() == "vdd_energy_j") {
      costs.vdd_energy_j =
          costs.vdd_energy_j.value_or(0.0) + stat.DoubleValue();
      return;
    }
    if (!stat.Type()) return;
    switch (static_cast<StatType>(*stat.Type())) {
      case StatType::kMinDurationPs:
        costs.min_time_ps = stat.IntValue();
        break;
      case StatType::kSelfDurationPs:
        costs.self_time_ps = stat.IntValue();
        break;
      case StatType::kDmaStallDurationPs:
        costs.dma_stall_ps = stat.IntValue();
        break;
      case StatType::kTimeScaleMultiplier:
        costs.normalized_time_ps = duration_ps * stat.DoubleValue();
        break;
      case StatType::kEstimatedFlops:
        costs.estimated_flops +=
            static_cast<double>(NonNegativeIntOrUintValue(stat));
        break;
      case StatType::kEstimatedBytesAccessed:
        costs.estimated_bytes_accessed +=
            static_cast<double>(NonNegativeIntOrUintValue(stat));
        break;
      default:
        break;
    }
  });
  return costs;
}

// Adds the `costs` of one HLO event to `op_metrics`. On the first occurrence,
// also populates the op metadata from `hlo_event_metadata` with the given
// detail.
void AddHloEventCosts(const XEventMetadataVisitor& hlo_event_metadata,
                      const HloEventCosts& costs,
                      OpMetadataDetail metadata_detail, OpMetrics& op_metrics) {
  if (op_metrics.occurrences() == 0) {
    SetOpMetadataFromHloEventMetadata(hlo_event_metadata, &op_metrics,
                                      metadata_detail);
    op_metrics.set_occurrences(costs.occurrences);
    op_metrics.set_time_ps(costs.time_ps);
    op_metrics.set_min_time_ps(costs.min_time_ps);
    op_metrics.set_self_time_ps(costs.self_time_ps);
    op_metrics.set_normalized_time_ps(costs.normalized_time_ps);
    op_metrics.set_dma_stall_ps(costs.dma_stall_ps);
    op_metrics.set_num_cores(1);
    op_metrics.set_estimated_flops(costs.estimated_flops);
    op_metrics.set_estimated_bytes_accessed(costs.estimated_bytes_accessed);
  } else {
    op_metrics.set_occurrences(op_metrics.occurrences() + costs.occurrences);
    op_metrics.set_time_ps(op_metrics.time_ps() + costs.time_ps);
    op_metrics.set_min_time_ps(
        std::min<uint64_t>(op_metrics.min_time_ps(), costs.min_time_ps));
    op_metrics.set_self_time_ps(op_metrics.self_time_ps() + costs.self_time_ps);
    op_metrics.set_normalized_time_ps(op_metrics.normalized_time_ps() +
                                      costs.normalized_time_ps);
    op_metrics.set_dma_stall_ps(op_metrics.dma_stall_ps() + costs.dma_stall_ps);
    op_metrics.set_estimated_flops(op_metrics.estimated_flops() +
                                   costs.estimated_flops);
    op_metrics.set_estimated_bytes_accessed(
        op_metrics.estimated_bytes_accessed() + costs.estimated_bytes_accessed);
  }
  if (costs.vdd_energy_j.has_value()) {
    op_metrics.set_vdd_energy_j(op_metrics.vdd_energy_j() +
                                *costs.vdd_energy_j);
  }
}

// Returns true if ops with `key` are recorded by XEventsOpMetricsDbBuilder.
// Keys without a program or symbol id, or with the root symbol id, are ignored.
bool IsRecordedOpKey(const XEventsOpMetricsDbBuilder::OpKey& key) {
  return key.program_id.has_value() && key.symbol_id.has_value() &&
         key.symbol_id != kRootSymbolId;
}

void MergeOpMetrics(const OpMetrics& src, OpMetrics& dst) {
  if (dst.occurrences() == 0) {
    dst = src;
  } else {
    dst.set_occurrences(src.occurrences() + dst.occurrences());
    dst.set_time_ps(src.time_ps() + dst.time_ps());
    dst.set_min_time_ps(
        std::min<uint64_t>(src.min_time_ps(), dst.min_time_ps()));
    dst.set_self_time_ps(src.self_time_ps() + dst.self_time_ps());
    dst.set_dma_stall_ps(src.dma_stall_ps() + dst.dma_stall_ps());
    dst.set_normalized_time_ps(src.normalized_time_ps() +
                               dst.normalized_time_ps());
    dst.set_core_type(src.core_type());
    if (src.has_vdd_energy_j() || dst.has_vdd_energy_j()) {
      dst.set_vdd_energy_j(src.vdd_energy_j() + dst.vdd_energy_j());
    }
    dst.set_estimated_flops(dst.estimated_flops() + src.estimated_flops());
    dst.set_estimated_bytes_accessed(dst.estimated_bytes_accessed() +
                                     src.estimated_bytes_accessed());
  }
}

void AdjustFlopsAndBytesAccessed(OpMetrics& op_metrics) {
  op_metrics.set_flops(op_metrics.flops() * op_metrics.occurrences());
  op_metrics.set_flops_v2(op_metrics.flops_v2() * op_metrics.occurrences());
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
  for (auto& memory_access : *op_metrics.mutable_memory_accessed_breakdown()) {
    memory_access.set_bytes_accessed(memory_access.bytes_accessed() *
                                     op_metrics.occurrences());
  }
}

}  // namespace

OpMetricsDbBuilder::OpMetricsDbBuilder(OpMetricsDb* db) : db_(db) {
  DCHECK_NE(db_, nullptr);
  DCHECK_EQ(db_->metrics_db_size(), db->metrics_db_size());
}

OpMetrics* OpMetricsDbBuilder::LookupOrInsertNewOpMetrics(
    uint64_t hlo_module_id, absl::string_view name) {
  OpMetrics*& op_metrics = op_metrics_map_[hlo_module_id][name];
  if (op_metrics == nullptr) {
    op_metrics = db_->add_metrics_db();
    op_metrics->set_hlo_module_id(hlo_module_id);
    op_metrics->set_name(name.data(), name.size());
  }
  return op_metrics;
}

void XEventsOpMetricsDbBuilder::AddOpMetric(
    const tsl::profiler::XEventVisitor& event) {
  AddOpMetric(FromXEvent(event), GetOpKeyFromXEvent(event));
}

void XEventsOpMetricsDbBuilder::AddOpMetric(const OpMetrics& op_metrics,
                                            const OpKey& key) {
  if (!IsRecordedOpKey(key)) return;
  MergeOpMetrics(
      op_metrics,
      flat_op_metric_[key.program_id.value()][key.symbol_id.value()]);
}

void XEventsOpMetricsDbBuilder::AddOpMetric(
    const tsl::profiler::XEventVisitor& event, const OpKey& key,
    uint64_t total_time_ps, uint64_t self_time_ps,
    OpMetadataDetail metadata_detail) {
  if (!IsRecordedOpKey(key)) return;
  HloEventCosts costs = GetHloEventCosts(event);
  costs.time_ps = total_time_ps;
  costs.self_time_ps = self_time_ps;
  AddHloEventCosts(event.Metadata(), costs, metadata_detail,
                   flat_op_metric_[*key.program_id][*key.symbol_id]);
}

OpMetricsDb XEventsOpMetricsDbBuilder::Finalize(uint64_t total_time_ps) {
  OpMetricsDb db = Finalize();
  SetTotalTimePs(db, total_time_ps);
  AddIdleOp(db);
  return db;
}

OpMetricsDb XEventsOpMetricsDbBuilder::Finalize() {
  OpMetricsDb db;
  uint64_t total_op_time_ps = 0;
  uint64_t normalized_total_op_time_ps = 0;
  for (auto& [program_id, op_metric_by_symbol] : flat_op_metric_) {
    for (auto& [symbol_id, op_metrics] : op_metric_by_symbol) {
      AdjustFlopsAndBytesAccessed(op_metrics);
      total_op_time_ps += op_metrics.self_time_ps();
      normalized_total_op_time_ps +=
          op_metrics.self_time_ps() *
          tsl::profiler::SafeDivide(op_metrics.normalized_time_ps() * 1.0,
                                    op_metrics.time_ps());
      db.add_metrics_db()->Swap(&op_metrics);
    }
  }
  flat_op_metric_.clear();
  db.set_total_op_time_ps(total_op_time_ps);
  db.set_normalized_total_op_time_ps(normalized_total_op_time_ps);
  return db;
}

double IdleTimeRatio(const OpMetricsDb& db) {
  return 1.0 -
         tsl::profiler::SafeDivide(db.total_op_time_ps(), db.total_time_ps());
}

uint64_t IdleTimePs(const OpMetricsDb& db) {
  DCHECK_GE(db.total_time_ps(), db.total_op_time_ps());
  return db.total_time_ps() - db.total_op_time_ps();
}

void SetIdleOp(uint64_t idle_time_ps, OpMetrics& metrics) {
  metrics.set_name(std::string(kIdle));
  metrics.set_category(std::string(kIdle));
  metrics.set_occurrences(0);
  metrics.set_time_ps(idle_time_ps);
  metrics.set_self_time_ps(idle_time_ps);
}

void AddIdleOp(OpMetricsDb& db) {
  uint64_t idle_time_ps = IdleTimePs(db);
  for (OpMetrics& metrics : *db.mutable_metrics_db()) {
    if (IsIdleOp(metrics)) {
      SetIdleOp(idle_time_ps, metrics);
      return;
    }
  }
  SetIdleOp(idle_time_ps, *db.add_metrics_db());
}

std::optional<double> HostInfeedEnqueueRatio(const OpMetricsDb& db) {
  if (db.total_host_infeed_enq_start_timestamp_ps_diff() > 0) {
    // We use total_host_infeed_enq_start_timestamp_ps_diff to approximate the
    // total host time.
    return tsl::profiler::SafeDivide(
        db.total_host_infeed_enq_duration_ps(),
        db.total_host_infeed_enq_start_timestamp_ps_diff());
  }
  return std::nullopt;
}

std::vector<std::string> ParseProvenance(absl::string_view provenance) {
  std::vector<std::string> result;
  std::vector<absl::string_view> parts =
      absl::StrSplit(provenance, '/', absl::SkipEmpty());

  if (parts.empty()) {
    return result;
  }

  for (size_t i = 0; i < parts.size() - 1; ++i) {
    result.emplace_back(parts[i]);
  }

  absl::string_view last_part = parts.back();
  size_t colon_pos = last_part.find(':');
  result.emplace_back(last_part.substr(0, colon_pos));

  return result;
}

OpMetricsDb CreateTfMetricsDbFromDeviceOpMetricsDb(
    const OpMetricsDb& device_op_metrics_db, bool with_idle) {
  OpMetricsDb tf_op_metrics_db;
  DeviceTfOpMetricsDbBuilder builder(&tf_op_metrics_db);
  for (const auto& device_op_metrics : device_op_metrics_db.metrics_db()) {
    if (IsIdleOp(device_op_metrics)) {
      if (with_idle) {
        builder.UpdateTfOpMetricsWithDeviceOpMetrics(kIdle, kIdle,
                                                     device_op_metrics);
      }
    } else if (device_op_metrics.provenance().empty()) {
      builder.UpdateTfOpMetricsWithDeviceOpMetrics(device_op_metrics.name(),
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

OpMetrics FromXEvent(const tsl::profiler::XEventVisitor& xevent) {
  OpMetrics op_metrics;
  AddHloEventCosts(xevent.Metadata(), GetHloEventCosts(xevent),
                   OpMetadataDetail::kFull, op_metrics);
  return op_metrics;
}

XEventsOpMetricsDbBuilder::OpKey GetOpKeyFromXEvent(
    const tsl::profiler::XEventVisitor& event) {
  XEventsOpMetricsDbBuilder::OpKey op_key;
  DCHECK(event.metadata() != nullptr);
  event.Metadata().ForEachStat([&](const XStatVisitor& stat) {
    if (stat.Type().has_value()) {
      switch (static_cast<StatType>(*stat.Type())) {
        case StatType::kProgramId:
          op_key.program_id = stat.IntOrUintValue();
          break;
        case StatType::kSymbolId:
          op_key.symbol_id = stat.IntOrUintValue();
          break;
        default:
          break;
      }
    }
  });
  return op_key;
}

std::vector<const OpMetrics*> GetRootOpMetricsFromDb(
    const OpMetricsDb& op_metrics_db) {
  std::stack<const OpMetrics*> child_op_stack;
  // Seed the stack with all *direct children* from the input `op_metrics`.
  // Any node that appears as a child is, by definition, not a root.
  for (const OpMetrics& op_metric : op_metrics_db.metrics_db()) {
    for (const OpMetrics& child : op_metric.children().metrics_db()) {
      child_op_stack.push(&child);
    }
  }
  // Perform DFS to traverse the tree and collect all the descendants of the
  // input nodes.
  //
  // We assume that `hlo_module_id` (an integer) and `name` (a string)
  // uniquely identify an HLO op across our forest. `HloOpId` is a pair
  // holding these two values.
  using HloOpId = std::pair<int64_t, absl::string_view>;
  absl::flat_hash_set<HloOpId> descendants;
  while (!child_op_stack.empty()) {
    const OpMetrics* const node = child_op_stack.top();
    child_op_stack.pop();
    if (!descendants.insert({node->hlo_module_id(), node->name()}).second) {
      continue;
    }
    // Add this node's children to the stack to continue the traversal.
    for (const OpMetrics& child : node->children().metrics_db()) {
      child_op_stack.push(&child);
    }
  }
  // Any node in the input `OpMetrics` that is *not* in the `descendants` set
  // is a root.
  std::vector<const OpMetrics*> root_op_metrics;
  // Prevents unsigned integer underflow when descendants.size() is larger
  // than op_metrics_db.size(), which occurs when children nodes are reachable
  // but themselves not present in op_metrics. Skipping reserve() is safe, as
  // it is only a performance optimization and does not affect correctness.
  if (op_metrics_db.metrics_db().size() > descendants.size()) {
    root_op_metrics.reserve(op_metrics_db.metrics_db().size() -
                            descendants.size());
  }
  for (const OpMetrics& op_metric : op_metrics_db.metrics_db()) {
    if (!descendants.contains({op_metric.hlo_module_id(), op_metric.name()})) {
      root_op_metrics.push_back(&op_metric);
    }
  }
  return root_op_metrics;
}

}  // namespace profiler
}  // namespace tensorflow
