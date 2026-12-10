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

#include "xprof/convert/xplane_to_op_stats.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/tsl/profiler/convert/xla_op_utils.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/tf_op_utils.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/tpu_xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "xla/tsl/util/stats_calculator.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/custom_call_duty_cycle.h"
#include "xprof/convert/duty_cycle_combiner.h"
#include "xprof/convert/duty_cycle_tracker.h"
#include "xprof/convert/flat_op_metrics_db_combiner.h"
#include "xprof/convert/model_tracker.h"
#include "xprof/convert/op_metrics_db_combiner.h"
#include "xprof/convert/op_stats_to_input_pipeline_analysis.h"
#include "xprof/convert/step_events_to_steps_db.h"
#include "xprof/convert/xplane_to_flat_op_metrics_db.h"
#include "xprof/convert/xplane_to_kernel_stats_db.h"
#include "xprof/convert/xplane_to_op_metrics_db.h"
#include "xprof/convert/xplane_to_step_events.h"
#include "xprof/convert/xplane_to_tf_functions.h"
#include "xprof/convert/xprof_thread_pool_executor.h"
#include "plugin/xprof/protobuf/diagnostics.pb.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/power_metrics.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "plugin/xprof/protobuf/tf_function.pb.h"
#include "xprof/utils/device_caps_utils.h"
#include "xprof/utils/event_span.h"
#include "xprof/utils/flat_op_metrics_db_utils.h"
#include "xprof/utils/gpu_event_stats.h"
#include "xprof/utils/hardware_type_utils.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/hlo_proto_map.h"
#include "xprof/utils/kernel_stats_utils.h"
#include "xprof/utils/op_metrics_db_utils.h"
#include "xprof/utils/op_utils.h"
#include "xprof/utils/xprof_gpu_cost_analysis_types.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tensorflow::profiler::DisaggregatedServingLatency;
using tsl::profiler::FindPlanesWithPrefix;
using tsl::profiler::FindTensorCorePlanes;
using ::tsl::profiler::kGpuPlanePrefix;
using ::tsl::profiler::kTpuPlanePrefix;

// Name prefix of the SparseCore Tile Execution Core (TEC) op lines, e.g.
// "TEC 0".
constexpr absl::string_view kSparseCoreTecLinePrefix = "TEC ";

// Returns true for the SparseCore TEC op lines ("TEC 0", "TEC 1", ...), and
// false for other lines with the same prefix, such as "TEC TraceMe 0".
bool IsSparseCoreTecOpLine(absl::string_view line_name) {
  uint32_t tec_index;
  return absl::ConsumePrefix(&line_name, kSparseCoreTecLinePrefix) &&
         absl::SimpleAtoi(line_name, &tec_index);
}

std::string Hostname(const XSpace& space) {
  if (space.hostnames().empty()) return "localhost";
  DCHECK_EQ(space.hostnames_size(), 1);
  const std::string& hostname = space.hostnames(0);
  return hostname;
}

double GetDoubleStatOrZero(const XPlaneVisitor& visitor, StatType stat_type) {
  std::optional<XStatVisitor> stat = visitor.GetStat(stat_type);
  return stat.has_value() ? stat->DoubleValue() : 0.0;
}

constexpr absl::string_view kGpuPowerCounterName = "power_mw";
constexpr absl::string_view kGpuPowerComponentName = "GPU";
constexpr double kMilliwattsPerWatt = 1000.0;

// Extracts a numeric value from `stat`, returning std::nullopt for non-numeric
// stat types.
std::optional<double> GetNumericStatValue(
    const tsl::profiler::XStatVisitor& stat) {
  switch (stat.ValueCase()) {
    case tsl::profiler::XStat::kDoubleValue:
      return stat.DoubleValue();
    case tsl::profiler::XStat::kUint64Value:
      return static_cast<double>(stat.UintValue());
    case tsl::profiler::XStat::kInt64Value:
      return static_cast<double>(stat.IntValue());
    default:
      return std::nullopt;
  }
}

// Aggregates finite, non-negative "power_mw" counter events across `gpu_planes`
// into a "GPU" PowerComponentMetrics entry (in Watts) on `env`.
void PopulateGpuPowerMetrics(absl::Span<const XPlane* const> gpu_planes,
                             RunEnvironment& env) {
  double max_power_w = 0.0;
  double sum_gpu_avg_power_w = 0.0;
  uint64_t gpus_with_power = 0;
  uint64_t total_samples = 0;

  for (const XPlane* gpu_plane : gpu_planes) {
    if (gpu_plane == nullptr) continue;
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(gpu_plane);
    double plane_power_sum_w = 0.0;
    uint64_t plane_sample_count = 0;
    visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
      if (line.Name() != tsl::profiler::kCounterEventsLineName) return;
      line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
        if (event.Name() != kGpuPowerCounterName) return;
        event.ForEachStat([&](const tsl::profiler::XStatVisitor& stat) {
          if (stat.Name() != kGpuPowerCounterName) return;
          std::optional<double> power_mw = GetNumericStatValue(stat);
          if (!power_mw.has_value() || !std::isfinite(*power_mw) ||
              *power_mw < 0.0) {
            return;
          }
          const double power_w = *power_mw / kMilliwattsPerWatt;
          max_power_w = std::max(max_power_w, power_w);
          plane_power_sum_w += power_w;
          ++plane_sample_count;
        });
      });
    });
    if (plane_sample_count > 0) {
      sum_gpu_avg_power_w += plane_power_sum_w / plane_sample_count;
      ++gpus_with_power;
      total_samples += plane_sample_count;
    }
  }

  if (gpus_with_power == 0) return;
  PowerComponentMetrics* component =
      env.mutable_power_metrics()->add_power_component_metrics();
  component->set_component_name(kGpuPowerComponentName);
  component->set_max_power(max_power_w);
  component->set_avg_power(sum_gpu_avg_power_w / gpus_with_power);
  component->set_sample_count(total_samples);
}

}  // namespace

PerfEnv MakePerfEnv(double peak_tera_flops_per_second,
                    std::vector<double> peak_bws) {
  PerfEnv result;
  result.set_peak_tera_flops_per_second(peak_tera_flops_per_second);

  for (const auto bw : peak_bws) {
    result.add_peak_bws_giga_bytes_per_second(bw);
  }
  const double hbm_bw =
      peak_bws.size() > MemBwType::MEM_BW_TYPE_HBM_RW
          ? peak_bws[MemBwType::MEM_BW_TYPE_HBM_RW]
          : 0.0;
  result.set_ridge_point(tsl::profiler::SafeDivide(
      tsl::profiler::TeraToGiga(peak_tera_flops_per_second), hbm_bw));
  return result;
}

PerfEnv MakePerfEnvForTpu(double peak_tera_flops_per_second,
                          std::vector<double> peak_bws, bool has_merged_vmem,
                          bool has_megacore) {
  PerfEnv result = MakePerfEnv(peak_tera_flops_per_second, peak_bws);
  result.set_has_cmem(peak_bws[MemBwType::MEM_BW_TYPE_CMEM_RD] > 0 ||
                      peak_bws[MemBwType::MEM_BW_TYPE_CMEM_WR] > 0);
  result.set_has_merged_vmem(has_merged_vmem);
  result.set_has_megacore(has_megacore);
  return result;
}

PerfEnv MakePerfEnvForGpu(double peak_tera_flops_per_second,
                          std::vector<double> peak_bws) {
  return MakePerfEnv(peak_tera_flops_per_second, peak_bws);
}

PerfEnv GetPerfEnvFromXPlane(const XPlane& device_plane) {
  DeviceCapabilities cap = GetDeviceCaps(device_plane);
  if (!absl::StartsWith(device_plane.name(), kTpuPlanePrefix)) {
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(&device_plane);
    // An XLA profiler backend may populate the stat in the XPlane directly, as
    // libtpu does for TPU. If so, prefer the provided stat, as in future XLA
    // GPU backends may choose to provide it directly too.
    double peak_tera_flops_per_second =
        GetDoubleStatOrZero(visitor, StatType::kDevCapPeakTeraflopsPerSecond);
    if (peak_tera_flops_per_second <= 0.0) {
      peak_tera_flops_per_second =
          cap.num_cores() *
          tsl::profiler::GigaToTera(GetFlopMaxThroughputPerCore(cap));
    }
    double hbm_bw_giga_bytes_per_second =
        tsl::profiler::UniToGiga(cap.memory_bandwidth());
    double derived_shm_giga_bytes_per_second =
        cap.num_cores() *
        tsl::profiler::UniToGiga(GetSharedMemoryBandwidthPerCore(cap));
    // Note that treat SRAM_RD and SRAM_WR as the same. So in future, we could
    // only use one for shared memory / L1 cache, one for another like L2.
    double sram_rd_giga_bytes_per_second = GetDoubleStatOrZero(
        visitor, StatType::kDevCapPeakSramRdBwGigabytesPerSecond);
    double sram_wr_giga_bytes_per_second = GetDoubleStatOrZero(
        visitor, StatType::kDevCapPeakSramWrBwGigabytesPerSecond);
    if (sram_rd_giga_bytes_per_second <= 0.0) {
      sram_rd_giga_bytes_per_second = derived_shm_giga_bytes_per_second;
    }
    if (sram_wr_giga_bytes_per_second <= 0.0) {
      sram_wr_giga_bytes_per_second = derived_shm_giga_bytes_per_second;
    }
    return MakePerfEnvForGpu(peak_tera_flops_per_second,
                             {/*HBM_RW=*/hbm_bw_giga_bytes_per_second,
                              /*SRAM_RD=*/sram_rd_giga_bytes_per_second,
                              /*SRAM_WR=*/sram_wr_giga_bytes_per_second});
  } else {
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(&device_plane);
    auto get_double_stat = [&](StatType stat_type) -> double {
      auto stat = visitor.GetStat(stat_type);
      return stat.has_value() ? stat->DoubleValue() : 0.0;
    };
    double peak_tera_flops_per_second_val =
        get_double_stat(StatType::kDevCapPeakTeraflopsPerSecond);
    double peak_hbm_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakHbmBwGigabytesPerSecond);
    double peak_sram_rd_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakSramRdBwGigabytesPerSecond);
    double peak_sram_wr_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakSramWrBwGigabytesPerSecond);
    double cmem_rd_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakCmemRdBwGigabytesPerSecond);
    double cmem_wr_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakCmemWrBwGigabytesPerSecond);
    double vmem_rd_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakVmemRdBwGigabytesPerSecond);
    double vmem_wr_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakVmemWrBwGigabytesPerSecond);
    double spmem_rd_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakSpmemRdBwGigabytesPerSecond);
    double spmem_wr_bw_giga_bytes_per_second_val =
        get_double_stat(StatType::kDevCapPeakSpmemWrBwGigabytesPerSecond);
    double peak_sc_teraflops_per_second_val =
        get_double_stat(StatType::kDevCapPeakScTeraflopsPerSecond);

    std::optional<XStatVisitor> has_megacore =
        visitor.GetStat(StatType::kDevHasMegacore);
    bool has_megacore_val =
        has_megacore.has_value() ? has_megacore->BoolValue() : false;
    std::optional<XStatVisitor> has_merged_vmem =
        visitor.GetStat(StatType::kDevHasMergedVmem);
    bool has_merged_vmem_val =
        has_merged_vmem.has_value() ? has_merged_vmem->BoolValue() : false;
    std::optional<XStatVisitor> num_sparse_core_tiles =
        visitor.GetStat(StatType::kDevCapNumSparseCoreTiles);
    int32_t num_sparse_core_tiles_val =
        num_sparse_core_tiles.has_value()
            ? static_cast<int32_t>(num_sparse_core_tiles->IntOrUintValue())
            : 0;
    PerfEnv perf_env = MakePerfEnvForTpu(
        peak_tera_flops_per_second_val,
        {/*HBM_RW=*/peak_hbm_bw_giga_bytes_per_second_val,
         /*SRAM_RD=*/peak_sram_rd_bw_giga_bytes_per_second_val,
         /*SRAM_WR=*/peak_sram_wr_bw_giga_bytes_per_second_val,
         /**CMEM_RD=*/cmem_rd_bw_giga_bytes_per_second_val,
         /**CMEM_WR=*/cmem_wr_bw_giga_bytes_per_second_val,
         /**VMEM_RD=*/vmem_rd_bw_giga_bytes_per_second_val,
         /**VMEM_WR=*/vmem_wr_bw_giga_bytes_per_second_val,
         /**SPMEM_RD=*/spmem_rd_bw_giga_bytes_per_second_val,
         /**SPMEM_WR=*/spmem_wr_bw_giga_bytes_per_second_val},
        has_merged_vmem_val, has_megacore_val);
    perf_env.set_peak_sc_tera_flops_per_second(
        peak_sc_teraflops_per_second_val);
    perf_env.set_num_sparse_core_tiles(num_sparse_core_tiles_val);
    return perf_env;
  }
}

void SetRunEnvironment(const XSpace& space, RunEnvironment* env) {
  // Currently, we only support profiling one host and one program.
  env->set_host_count(1);
  env->set_task_count(1);
  env->mutable_hostnames()->insert({Hostname(space), true});

  std::vector<const XPlane*> gpu_planes =
      FindPlanesWithPrefix(space, kGpuPlanePrefix);
  if (!gpu_planes.empty()) {
    std::string gpu_model = GpuModelName(GetDeviceCaps(*gpu_planes.front()));
    if (!gpu_model.empty()) {
      env->set_device_type(std::move(gpu_model));
    } else {
      env->set_device_type("GPU");
    }
    env->set_device_core_count(gpu_planes.size());
    env->set_hardware_type(tensorflow::profiler::HardwareType::GPU);
    PopulateGpuPowerMetrics(gpu_planes, *env);
  } else if (std::vector<const XPlane*> tpu_planes =
                 FindTensorCorePlanes(space);
             !tpu_planes.empty()) {
    XPlaneVisitor visitor =
        tsl::profiler::CreateTfXPlaneVisitor(tpu_planes.at(0));
    auto xstat = visitor.GetStat(StatType::kDeviceTypeString);
    if (xstat.has_value()) {
      env->set_device_type(std::string(xstat->StrOrRefValue()));
    }
    env->set_device_core_count(tpu_planes.size());
    env->set_hardware_type(tensorflow::profiler::HardwareType::TPU);
  } else {
    env->set_device_type("CPU");
    env->set_device_core_count(0);
    env->set_hardware_type(tensorflow::profiler::HardwareType::CPU_ONLY);
  }
}

void PropagateXSpaceDiagnosticsToOpStats(const XSpace& space,
                                         OpStats* op_stats) {
  if (!space.errors().empty()) {
    absl::flat_hash_set<std::string> unique_errors;
    unique_errors.insert(space.errors().begin(), space.errors().end());
    *op_stats->mutable_diagnostics()->mutable_errors() = {unique_errors.begin(),
                                                          unique_errors.end()};
  }
  if (!space.warnings().empty()) {
    absl::flat_hash_set<std::string> unique_warnings;
    unique_warnings.insert(space.warnings().begin(), space.warnings().end());
    *op_stats->mutable_diagnostics()->mutable_warnings() = {
        unique_warnings.begin(), unique_warnings.end()};
  }
}

// This function should be idempotent to be called
void SetProgramIdToNameMap(const HloProtoMap& hlo_proto_map,
                           tensorflow::profiler::OpStats& op_stats) {
  auto& program_id_to_name_map = *op_stats.mutable_program_id_to_name_map();
  for (const auto& [program_id, hlo_proto] : hlo_proto_map) {
    program_id_to_name_map[program_id] = hlo_proto->hlo_module().name();
  }
}

// Removed SetProgramIdToNameMap for FlatOpMetricsDb as it was removed from
// proto.

void UpdateOpMetricsDbFromHloModuleMap(OpMetricsDb& op_metrics_db,
                                       const HloModuleMap& hlo_module_map) {
  for (OpMetrics& op_metrics : *op_metrics_db.mutable_metrics_db()) {
    EnterOpMetadataFromHloModuleMap(&op_metrics, hlo_module_map);
  }
}

FlatOpMetrics CreateFusionChildMetrics(
    const FlatOpMetricMeta& parent_op_metrics,
    FlatOpMetrics::TpuCoreType core_type, const HloInstructionWrapper* child,
    uint64_t op_id) {
  FlatOpMetrics child_metrics;
  child_metrics.set_parent_op_id(parent_op_metrics.op_id);
  child_metrics.set_hlo_module_id(parent_op_metrics.hlo_module_id);
  child_metrics.set_hlo_name(std::string(child->Name()));
  child_metrics.set_op_id(op_id);
  child_metrics.set_category(std::string(child->Category()));
  child_metrics.set_deduplicated_name(child->Metadata().deduplicated_name());
  child_metrics.set_provenance(std::string(child->op_full_name()));
  child_metrics.set_num_cores(parent_op_metrics.num_cores);
  child_metrics.set_occurrences(parent_op_metrics.occurrences);
  child_metrics.set_flops(child->flops());
  child_metrics.set_flops_v2(static_cast<double>(child->flops()));
  child_metrics.set_bytes_accessed(child->bytes_accessed());
  child_metrics.set_long_name(child->Expression());
  child_metrics.set_core_type(core_type);
  child_metrics.set_is_fusion_child(true);
  return child_metrics;
}

void AddFusionChildrenToFlatOpMetrics(
    const FlatOpMetricMeta& parent_op_metrics,
    FlatOpMetrics::TpuCoreType core_type,
    const HloInstructionWrapper* instr_wrapper, FlatOpMetricsDb& children_db) {
  if (instr_wrapper->FusedChildren().empty()) return;
  for (const HloInstructionWrapper* child : instr_wrapper->FusedChildren()) {
    if (child->HloOpcode() == xla::HloOpcode::kParameter ||
        child->HloOpcode() == xla::HloOpcode::kTuple)
      continue;

    uint64_t op_id = StableOpId(parent_op_metrics.hlo_module_id, child->Name());
    FlatOpMetrics child_metrics =
        CreateFusionChildMetrics(parent_op_metrics, core_type, child, op_id);

    children_db.add_op_instances()->Swap(&child_metrics);

    // Recursively add any sub-children of this fused child using its
    // deterministic op_id as parent
    AddFusionChildrenToFlatOpMetrics(
        {.hlo_module_id = parent_op_metrics.hlo_module_id,
         .op_id = op_id,
         .num_cores = parent_op_metrics.num_cores,
         .occurrences = parent_op_metrics.occurrences},
        core_type, child, children_db);
  }
}

void UpdateFlatOpMetricsDbFromHloModuleMap(FlatOpMetricsDb& op_metrics_db,
                                           const HloModuleMap& hlo_module_map) {
  // Collect new children into a separate vector to avoid container
  // reallocation and iterator invalidation while looping over base records.
  FlatOpMetricsDb children_db;

  int initial_size = op_metrics_db.op_instances_size();
  for (int i = 0; i < initial_size; ++i) {
    FlatOpMetrics* op_metrics = op_metrics_db.mutable_op_instances(i);
    if (op_metrics->op_id() == 0) {
      op_metrics->set_op_id(
          StableOpId(op_metrics->hlo_module_id(), op_metrics->hlo_name()));
    }

    const HloInstructionWrapper* instr_wrapper = GetHloInstruction(
        hlo_module_map, op_metrics->hlo_module_id(), op_metrics->hlo_name());
    if (instr_wrapper != nullptr) {
      const auto* performance_info_wrapper =
          instr_wrapper->GetPerformanceInfoWrapper();
      if (performance_info_wrapper != nullptr) {
        for (const auto& m :
             performance_info_wrapper->memory_accessed_breakdown()) {
          auto* memory_access = op_metrics->add_memory_accessed_breakdown();
          memory_access->set_operation_type(
              m.is_read() ? FlatOpMetrics::MemoryAccessed::READ
                          : FlatOpMetrics::MemoryAccessed::WRITE);
          memory_access->set_memory_space(m.memory_space());
          memory_access->set_bytes_accessed(m.bytes_accessed() *
                                            op_metrics->occurrences());
        }
      }

      AddFusionChildrenToFlatOpMetrics(
          {.hlo_module_id = op_metrics->hlo_module_id(),
           .op_id = op_metrics->op_id(),
           .num_cores = op_metrics->num_cores(),
           .occurrences = op_metrics->occurrences()},
          op_metrics->core_type(), instr_wrapper, children_db);
    }
  }
  FlatOpMetricsDbCombiner combiner(&op_metrics_db);
  combiner.Combine(children_db);
}

DutyCycleTrackers ConstructDutyCycleTrackers(XPlaneVisitor& visitor) {
  DutyCycleTracker duty_cycle_tracker;
  DutyCycleTracker duty_cycle_hc_tracker;
  struct OpEventNode {
    tsl::profiler::Timespan timespan;
    uint64_t cursor_ps = 0;
    bool is_active = false;
    bool is_active_hc = false;
    bool has_active_descendant = false;
    // True for a SparseCore event without an HLO category, such as an HLO
    // module event on a TEC line. Once it has an active child, only its
    // children count, so its own time is idle. (Note: if a tile reports a
    // module marker without any active op markers inside it, or an
    // unsymbolized op wraps only an off-duty wait, the unoccluded part of the
    // parent still counts as active.)
    bool is_idle_if_parent = false;
    std::vector<tsl::profiler::Timespan> unoccluded_spans;
  };
  auto flush_op_event_node = [&](const OpEventNode& node) {
    duty_cycle_tracker.AddInterval(node.timespan, /*is_active=*/false);
    duty_cycle_hc_tracker.AddInterval(node.timespan, /*is_active=*/false);
    if (!node.is_active && !node.is_active_hc) {
      return;
    }
    for (const tsl::profiler::Timespan& span : node.unoccluded_spans) {
      duty_cycle_tracker.AddInterval(span, node.is_active);
      duty_cycle_hc_tracker.AddInterval(span, node.is_active_hc);
    }
    if (node.cursor_ps < node.timespan.end_ps()) {
      tsl::profiler::Timespan tail_span =
          tsl::profiler::Timespan::FromEndPoints(node.cursor_ps,
                                                 node.timespan.end_ps());
      duty_cycle_tracker.AddInterval(tail_span, node.is_active);
      duty_cycle_hc_tracker.AddInterval(tail_span, node.is_active_hc);
    }
  };
  auto link_parent_child = [&](OpEventNode& parent, OpEventNode& child) {
    if (child.is_active || child.has_active_descendant) {
      parent.has_active_descendant = true;
      if (parent.is_idle_if_parent) {
        parent.is_active = false;
        parent.is_active_hc = false;
      }
    }
    if (child.timespan.begin_ps() > parent.cursor_ps) {
      parent.unoccluded_spans.push_back(tsl::profiler::Timespan::FromEndPoints(
          parent.cursor_ps, child.timespan.begin_ps()));
    }
    parent.cursor_ps = std::max(parent.cursor_ps, child.timespan.end_ps());
  };
  visitor.ForEachLine([&](const XLineVisitor& line) {
    if (line.Name() == tsl::profiler::kXlaOpLineName ||
        line.Name() == tsl::profiler::kSparseCoreOpLineName ||
        IsSparseCoreTecOpLine(line.Name())) {
      const bool is_tc_line = (line.Name() == tsl::profiler::kXlaOpLineName);
      tsl::profiler::AncestorStack<OpEventNode> event_stack(
          flush_op_event_node,
          [](const OpEventNode& parent, const OpEventNode& child) {
            return parent.timespan.Includes(child.timespan);
          },
          link_parent_child);
      line.ForEachEvent([&](const XEventVisitor& event) {
        auto hlo_category_stat =
            event.Metadata().GetStat(StatType::kHloCategory);
        if (!hlo_category_stat) {
          hlo_category_stat = event.GetStat(StatType::kHloCategory);
        }

        // For HLO ops, Name() is the full HLO text (operands included), so
        // only the short op name is matched.
        absl::string_view op_name =
            event.HasDisplayName() ? event.DisplayName() : event.Name();
        bool is_off_duty =
            (hlo_category_stat &&
             tsl::profiler::IsOffDutyOp(hlo_category_stat->StrOrRefValue())) ||
            IsSyncWaitDoneOp(op_name);

        bool is_custom_call =
            is_tc_line && hlo_category_stat &&
            hlo_category_stat->StrOrRefValue() ==
                xla::HloOpcodeString(xla::HloOpcode::kCustomCall);
        bool is_off_duty_hc =
            is_off_duty ||
            (is_custom_call && xprof::IsCustomCallEventOffDuty(event));
        tsl::profiler::Timespan span = event.GetTimespan();
        event_stack.Push(OpEventNode{
            .timespan = span,
            .cursor_ps = span.begin_ps(),
            .is_active = !is_off_duty,
            .is_active_hc = !is_off_duty_hc,
            .is_idle_if_parent = !is_tc_line && !hlo_category_stat,
        });
      });
      event_stack.Flush();
    } else if (line.Name() == tsl::profiler::kXlaModuleLineName ||
               line.Name() == tsl::profiler::kSparseCoreModuleLineName) {
      line.ForEachEvent([&](const XEventVisitor& event) {
        duty_cycle_tracker.AddInterval(event.GetTimespan(),
                                       /*is_active=*/false);
        duty_cycle_hc_tracker.AddInterval(event.GetTimespan(),
                                          /*is_active=*/false);
      });
    }
  });
  return DutyCycleTrackers{.duty_cycle_tracker = duty_cycle_tracker,
                           .duty_cycle_hc_tracker = duty_cycle_hc_tracker};
}

DisaggregatedServingLatency ComputeDisaggregatedServingLatency(
    const XPlane* host_plane, const std::vector<const XPlane*>& device_planes) {
  // TODO(b/477631842): Refactor the logic to make it more stable.
  DisaggregatedServingLatency disaggregated_serving_latency;
  bool is_wiz_inference_request = false;
  if (host_plane != nullptr) {
    // Identify wiz_inference_request by checking if there is any event with
    // name starting with "WizServable" in event_metadata.
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(host_plane);
    visitor.ForEachLine([&](const XLineVisitor& line) {
      line.ForEachEvent([&](const XEventVisitor& event) {
        if (!is_wiz_inference_request &&
            absl::StartsWith(event.Name(), "WizServable")) {
          is_wiz_inference_request = true;
        }
      });
    });
  }

  if (!is_wiz_inference_request) {
    return disaggregated_serving_latency;
  }
  tsl::Stat<double> jit_generate_stats;
  for (const XPlane* plane : device_planes) {
    // Calculate average decoding step time by averaging the duration of
    // jit_generate events in the device planes' XlaModule lines.
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(plane);
    visitor.ForEachLine([&](const XLineVisitor& line) {
      if (absl::StartsWith(line.Name(), tsl::profiler::kXlaModuleLineName)) {
        line.ForEachEvent([&](const XEventVisitor& event) {
          if (absl::StartsWith(event.Name(), "jit_generate")) {
            jit_generate_stats.UpdateStat(event.GetTimespan().duration_ps());
          }
        });
      }
    });
  }
  if (!jit_generate_stats.empty()) {
    double avg_duration_us =
        tsl::profiler::PicoToMicro(jit_generate_stats.avg());
    disaggregated_serving_latency.mutable_decode_step_time_us()->set_avg(
        avg_duration_us);
    disaggregated_serving_latency.set_num_decode_steps(
        jit_generate_stats.count());
  }
  return disaggregated_serving_latency;
}

absl::StatusOr<OpStats> ConvertXSpaceToOpStats(const XSpace& space,
                                               const OpStatsOptions& options) {
  bool use_flat_op_metrics_db = options.use_flat_op_metrics_db;
  OpStats op_stats;
  StepEvents step_events;
  PropagateXSpaceDiagnosticsToOpStats(space, &op_stats);
  // Convert device planes.
  OpMetricsDbCombiner op_metrics_db_combiner(
      op_stats.mutable_device_op_metrics_db());
  FlatOpMetricsDbCombiner flat_op_metrics_db_combiner(
      op_stats.mutable_flat_device_op_metrics_db());
  SetRunEnvironment(space, op_stats.mutable_run_environment());

  KernelReportMap reports;

  // Handle device planes first. device_planes will contain either GPU or TPU.
  std::vector<const XPlane*> device_planes =
      FindPlanesWithPrefix(space, kTpuPlanePrefix);
  const bool is_gpu = device_planes.empty();
  if (is_gpu) {
    device_planes = FindPlanesWithPrefix(space, kGpuPlanePrefix);
  }
  const bool is_tpu = !is_gpu;
  std::string hostname = Hostname(space);
  auto& core_id_to_details_map = *op_stats.mutable_core_id_to_details();
  if (is_gpu) {
    core_id_to_details_map[kDefaultGpuLocalCoreId].set_hostname(hostname);
  }
  DutyCycleCombiner duty_cycle_combiner;
  DutyCycleCombiner duty_cycle_hc_combiner;
  struct DeviceTraceResult {
    DutyCycleTracker duty_cycle_tracker;
    DutyCycleTracker duty_cycle_hc_tracker;
    std::optional<CoreDetails> core_details;
  };
  std::vector<DeviceTraceResult> device_trace_results;
  // TODO(b/161942993) parallelize XPlane processing per thread.
  HloModuleMap hlo_module_map;

  // Generate HloModuleMap if kernel stats or op metrics for TPU are requested.
  bool generate_hlo_module_map = options.generate_kernel_stats_db ||
                                 (is_tpu && options.generate_op_metrics_db);
  if (generate_hlo_module_map) {
    tensorflow::profiler::HloCostAnalysisWrapper::Factory create_cost_analysis;
    if (is_gpu) {
      std::optional<DeviceCapabilities> device_caps;
      if (!device_planes.empty()) {
        device_caps = GetDeviceCaps(*device_planes[0]);
      }
      HloCostAnalysisWrapperRegistry::Function cost_analysis_factory =
          GetHloCostAnalysisWrapperRegistry().Get(kXprofGpuCostAnalysisName);
      if (cost_analysis_factory != nullptr) {
        create_cost_analysis =
            [device_caps = std::move(device_caps),
             cost_analysis_factory = std::move(cost_analysis_factory)]() {
              XprofGpuCostAnalysisConfig config(device_caps);
              return cost_analysis_factory(&config);
            };
      } else {
        create_cost_analysis = []() { return nullptr; };
      }
    } else {
      // we pass nullptr for the cost analysis for TPU.
      create_cost_analysis = []() { return nullptr; };
    }
    ProcessHloModuleMapFromXSpace(hlo_module_map, &space, create_cost_analysis);
  }
  {
    LOG(INFO) << "ConvertXSpaceToOpStats: creating op_stats_threads "
                 "XprofThreadPoolExecutor";
    auto executor =
        std::make_unique<XprofThreadPoolExecutor>("op_stats_threads");

    // OpMetricDb Generation.
    std::vector<OpMetricsDb> all_op_metrics_dbs;
    std::vector<FlatOpMetricsDb> all_flat_op_metrics_dbs;

    auto op_metrics_cleanup = absl::MakeCleanup([&]() {
      if (use_flat_op_metrics_db) {
        LOG(INFO) << "ConvertXSpaceToOpStats (FlatOpMetricsDb): Combining "
                  << all_flat_op_metrics_dbs.size() << " op_metrics_dbs.";
        for (auto& flat_op_metrics_db : all_flat_op_metrics_dbs) {
          flat_op_metrics_db_combiner.Combine(flat_op_metrics_db);
        }
        LOG(INFO)
            << "ConvertXSpaceToOpStats (FlatOpMetricsDb): Finished combining "
               "op_metrics_dbs.";
        UpdateFlatOpMetricsDbFromHloModuleMap(
            *op_stats.mutable_flat_device_op_metrics_db(), hlo_module_map);
      } else {
        LOG(INFO) << "ConvertXSpaceToOpStats: Combining "
                  << all_op_metrics_dbs.size() << " op_metrics_dbs.";
        for (auto& op_metrics_db : all_op_metrics_dbs) {
          op_metrics_db_combiner.Combine(op_metrics_db);
        }
        LOG(INFO)
            << "ConvertXSpaceToOpStats: Finished combining op_metrics_dbs.";
      }
    });

    if (options.generate_op_metrics_db) {
      if (use_flat_op_metrics_db) {
        all_flat_op_metrics_dbs.resize(device_planes.size());
      } else {
      all_op_metrics_dbs.resize(device_planes.size());  // Resize here
      }

      if (!device_planes.empty() && !op_stats.has_perf_env()) {
        *op_stats.mutable_perf_env() = GetPerfEnvFromXPlane(*device_planes[0]);
      }
      absl::flat_hash_map<std::pair<uint64_t, uint64_t>, OpMetricsDb>
          sparse_core_metrics_map;
      absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
          sparse_core_flat_op_metrics_map;
      std::vector<const XPlane*> other_planes;
      for (const auto device_plane : device_planes) {
        if (tsl::profiler::GetSparseCoreId(device_plane->name()).has_value()) {
          if (use_flat_op_metrics_db) {
            ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(
                *device_plane, sparse_core_flat_op_metrics_map);
          } else {
            ConvertSparseCoreDeviceTraceXPlaneToOpMetricsDb(
                *device_plane, sparse_core_metrics_map);
          }
        } else {
          other_planes.push_back(device_plane);
        }
      }
      if (use_flat_op_metrics_db) {
        for (size_t i = 0; i < other_planes.size(); ++i) {
          const XPlane* device_plane = other_planes[i];
          FlatOpMetricsDb& flat_op_metrics_db = all_flat_op_metrics_dbs[i];
          executor->Execute([device_plane, &hlo_module_map, is_tpu,
                             &flat_op_metrics_db,
                             sparse_core_flat_op_metrics_map]() {
            if (!is_tpu) {
              flat_op_metrics_db = ConvertDeviceTraceXPlaneToFlatOpMetricsDb(
                  *device_plane, hlo_module_map);
            } else {
              flat_op_metrics_db =
                  ConvertTensorCoreDeviceTraceXPlaneToFlatOpMetricsDb(
                      *device_plane, sparse_core_flat_op_metrics_map);
            }
          });
        }
        // Children Fusion Additions are handled by the Cleanup block for
        // FlatOpMetricDb.
      } else {
        for (auto& [_, op_metrics_db] : sparse_core_metrics_map) {
          UpdateOpMetricsDbFromHloModuleMap(op_metrics_db, hlo_module_map);
        }
        for (size_t i = 0; i < other_planes.size(); ++i) {
          const XPlane* device_plane = other_planes[i];
          OpMetricsDb& op_metrics_db = all_op_metrics_dbs[i];
          executor->Execute([device_plane, &hlo_module_map, is_tpu,
                             &op_metrics_db, sparse_core_metrics_map]() {
            if (!is_tpu) {
              op_metrics_db = ConvertDeviceTraceXPlaneToOpMetricsDb(
                  *device_plane, hlo_module_map);
            } else {
              op_metrics_db = ConvertTensorCoreDeviceTraceXPlaneToOpMetricsDb(
                  *device_plane, sparse_core_metrics_map);
              UpdateOpMetricsDbFromHloModuleMap(op_metrics_db, hlo_module_map);
            }
          });
        }
      }
    }
    LOG(INFO) << "ConvertXSpaceToOpStats: Scheduled " << device_planes.size()
              << " OpMetricsDb generation tasks.";

    // StepDb Generation.
    std::vector<StepEvents> all_step_events;

    // Ensure step_events threads are joined and results combined when the
    // function exits.
    auto step_events_cleanup =
        absl::MakeCleanup([&all_step_events, &step_events, is_tpu]() {
          for (auto& device_step_events : all_step_events) {
            if (device_step_events.empty()) {
              continue;
            }
            if (is_tpu) {
              // In TPU, we take the intersection of step events across cores
              // as well as hosts.see b/158249775 and cl/331842545.
              IntersectMoveCombineStepEvents(std::move(device_step_events),
                                             &step_events);
            } else {
              UnionMoveCombineStepEvents(std::move(device_step_events),
                                         &step_events);
            }
          }
        });
    if (options.generate_step_db) {
      all_step_events.resize(device_planes.size());
      for (size_t i = 0; i < device_planes.size(); ++i) {
        const XPlane* device_trace = device_planes[i];
        auto& current_step_events = all_step_events[i];
        executor->Execute([device_trace, &current_step_events]() {
          current_step_events =
              ConvertDeviceTraceXPlaneToStepEvents(*device_trace);
        });
      }
    }
    std::vector<KernelReportMap> kernel_reports;
    // Ensure step_events threads are joined and results combined when the
    // function exits.
    auto kernel_reports_cleanup =
        absl::MakeCleanup([&kernel_reports, &reports]() {
          for (auto& kernel_report : kernel_reports) {
            for (auto& kernel_report_entry : kernel_report) {
              InsertOrUpdateKernelReport(kernel_report_entry.first,
                                         kernel_report_entry.second, &reports);
            }
          }
        });
    if (options.generate_kernel_stats_db) {
      kernel_reports.resize(device_planes.size());
      for (size_t i = 0; i < device_planes.size(); ++i) {
        const XPlane* device_trace = device_planes[i];
        KernelReportMap& current_report = kernel_reports[i];
        executor->Execute([device_trace, &hlo_module_map, &current_report]() {
          ConvertDeviceTraceXPlaneToKernelReports(
              *device_trace,
              // TODO(cleanup): Move this to xplane_to_kernel_stats_db.cc
              [&](const GpuEventStats& stats, KernelReport* kernel) {
                if (!stats.IsXlaOp()) return;
                const HloInstructionWrapper* hlo_instruction =
                    GetHloInstruction(hlo_module_map, stats.program_id,
                                      stats.hlo_op_names.back());
                if (hlo_instruction != nullptr) {
                  tsl::profiler::TfOp tf_op = tsl::profiler::ParseTfOpFullname(
                      hlo_instruction->TfOpName());
                  kernel->set_op_name(std::string(tf_op.name));
                  bool tc_eligible = IsOpTensorCoreEligible(kernel->op_name());
                  if (VLOG_IS_ON(1) && !tc_eligible &&
                      kernel->is_kernel_using_tensor_core()) {
                    VLOG(1) << "Detected new Op using TensorCores: "
                            << kernel->op_name() << std::endl;
                  }
                  kernel->set_is_op_tensor_core_eligible(
                      tc_eligible || kernel->is_op_tensor_core_eligible());
                }
              },
              &current_report);  // Write to the thread-local report map
        });
      }
    }

    // Device Trace generation.
    // Ensure device_trace threads are joined and results processed when the
    // function exits.
    auto device_trace_cleanup = absl::MakeCleanup(
        [&device_trace_results, &device_planes, &core_id_to_details_map,
         &duty_cycle_combiner, &duty_cycle_hc_combiner]() {
          for (size_t i = 0; i < device_planes.size(); ++i) {
            const XPlane* device_trace = device_planes[i];
            const auto& result = device_trace_results[i];
            if (result.core_details.has_value()) {
              core_id_to_details_map[device_trace->id()] = *result.core_details;
              duty_cycle_combiner.CombineCore(
                  result.duty_cycle_tracker,
                  result.core_details->local_chip_id());
              duty_cycle_hc_combiner.CombineCore(
                  result.duty_cycle_hc_tracker,
                  result.core_details->local_chip_id());
            } else {
              LOG(WARNING) << "No CoreDetails found for TPU device plane: "
                           << device_trace->name();
              duty_cycle_combiner.CombineChip(result.duty_cycle_tracker);
              duty_cycle_hc_combiner.CombineChip(result.duty_cycle_hc_tracker);
            }
          }
        });
    device_trace_results.resize(device_planes.size());
    for (size_t i = 0; i < device_planes.size(); ++i) {
      const XPlane* device_trace = device_planes[i];
      auto& device_trace_result = device_trace_results[i];
      executor->Execute([device_trace, &hostname, &device_trace_result]() {
        XPlaneVisitor visitor =
            tsl::profiler::CreateTfXPlaneVisitor(device_trace);
        auto duty_cycle_trackers = ConstructDutyCycleTrackers(visitor);
        DutyCycleTracker duty_cycle_tracker =
            duty_cycle_trackers.duty_cycle_tracker;
        DutyCycleTracker duty_cycle_hc_tracker =
            duty_cycle_trackers.duty_cycle_hc_tracker;
        std::optional<CoreDetails> core_details;
        if (std::optional<XStatVisitor> core_details_stat =
                visitor.GetStat(StatType::kCoreDetails)) {
          core_details.emplace();
          absl::string_view core_details_bytes =
              core_details_stat->BytesValue();
          if (core_details->ParseFromString(core_details_bytes)) {
            core_details->set_hostname(hostname);
            core_details->set_is_sparse_core(
                tsl::profiler::GetSparseCoreId(device_trace->name())
                    .has_value());
          } else {
            core_details.reset();
          }
        }
        device_trace_result = {duty_cycle_tracker, duty_cycle_hc_tracker,
                               core_details};
      });
    }
    // All event generation should end in this block before we start combining
    executor->JoinAll();  // Wait for all scheduled tasks to complete.
                          // The cleanup blocks will execute after this step.
  }

  for (const auto& [program_id, hlo_module] : hlo_module_map) {
    ModelTracker model_tracker;
    model_tracker.ProcessHloModule(hlo_module);
    if (model_tracker.IsTraining()) {
      op_stats.mutable_run_environment()->set_is_training(true);
      break;
    }
  }

  // Start combining data.
  if (is_tpu) {
    uint64_t idle_time_ps = duty_cycle_combiner.GetTotalIdleTimePs();
    uint64_t busy_time_ps = duty_cycle_combiner.GetTotalActiveTimePs();
    uint64_t busy_time_hc_ps = duty_cycle_hc_combiner.GetTotalActiveTimePs();
    uint64_t idle_time_hc_ps = duty_cycle_hc_combiner.GetTotalIdleTimePs();
    if (use_flat_op_metrics_db) {
      FlatOpMetricsDb* flat_db = op_stats.mutable_flat_device_op_metrics_db();
      flat_db->set_idle_time_ps(idle_time_ps);
      flat_db->set_busy_time_ps(busy_time_ps);
      flat_db->set_busy_time_high_confidence_ps(busy_time_hc_ps);
      flat_db->set_idle_time_high_confidence_ps(idle_time_hc_ps);
    } else {
      op_stats.mutable_device_op_metrics_db()->set_idle_time_ps(idle_time_ps);
      op_stats.mutable_device_op_metrics_db()->set_busy_time_ps(busy_time_ps);
      op_stats.mutable_device_op_metrics_db()->set_busy_time_high_confidence_ps(
          busy_time_hc_ps);
      op_stats.mutable_device_op_metrics_db()->set_idle_time_high_confidence_ps(
          idle_time_hc_ps);
    }
  }

  // Combine into reports.
  if (options.generate_kernel_stats_db) {
    CopyTopKDurationKernelReportsToDb(reports,
                                      op_stats.mutable_kernel_stats_db());
  }

  bool has_device = !device_planes.empty();
  // Convert a host plane.
  const XPlane* host_plane = tsl::profiler::FindPlaneWithName(
      space, tsl::profiler::kHostThreadsPlaneName);
  StepEvents host_step_events;
  if (host_plane) {
    if (options.generate_op_metrics_db) {
      *op_stats.mutable_host_op_metrics_db() =
          ConvertHostThreadsXPlaneToOpMetricsDb(*host_plane);
    }
    host_step_events =
        ConvertHostThreadsXPlaneToStepEvents(*host_plane, nullptr);
    if (options.generate_step_db && !has_device) {
      UnionCombineStepEvents(host_step_events, &step_events);
    }
    XPlaneVisitor visitor = tsl::profiler::CreateTfXPlaneVisitor(host_plane);
    auto mxu_stat = visitor.GetStat(StatType::kMatrixUnitUtilizationPercent);
    if (mxu_stat.has_value()) {
      op_stats.mutable_performance_counter_result()
          ->set_matrix_unit_utilization_percent(mxu_stat->DoubleValue());
    }
    auto hbm_stat = visitor.GetStat(StatType::kHbmUtilizationPercent);
    if (hbm_stat.has_value()) {
      op_stats.mutable_performance_counter_result()
          ->set_hbm_utilization_percent(hbm_stat->DoubleValue());
    }
    TfFunctionDb* tf_function_db = op_stats.mutable_tf_function_db();
    visitor.ForEachLine([&](const XLineVisitor& line) {
      CombineTfFunctionDb(ConvertHostThreadsXLineToTfFunctionDb(line),
                          tf_function_db);
    });
  }
  if (options.generate_step_db) {
    if (is_tpu) {
      // TPU steps relies on step number in step line in Xplane which has
      // already dropped the incomplete steps at both beginning and end.
      *op_stats.mutable_step_db() = ConvertStepEventsToStepDb(
          has_device, /*maybe_drop_incomplete_steps=*/false, step_events);
      // A SparseCore step's idle time is the part of the step that is neither
      // active, per the SparseCore duty cycle, nor infeed or outfeed. Its other
      // off-duty categories, such as sync waits, become idle time.
      // A SparseCore without its own step line gets a step with the
      // TensorCore step span, if it was active during the trace.
      GenericStepBreakdown generic;
      SparseCoreStepBreakdown sc_breakdown;
      for (PerCoreStepInfo& per_core_step_info :
           *op_stats.mutable_step_db()->mutable_step_sequence()) {
        // Every TensorCore gets the step's longest device step marker as its
        // span, so this union is that span.
        tsl::profiler::Timespan tc_step_span;
        for (const auto& [core_id, step_info] :
             per_core_step_info.step_info_per_core()) {
          if (core_id < kSparseCoreIndexStart && step_info.duration_ps() > 0) {
            tc_step_span.ExpandToInclude(tsl::profiler::Timespan(
                step_info.begin_ps(), step_info.duration_ps()));
          }
        }
        auto& step_info_map = *per_core_step_info.mutable_step_info_per_core();
        auto step_events_it = step_events.find(per_core_step_info.step_num());
        for (size_t i = 0; i < device_planes.size(); ++i) {
          if (!tsl::profiler::GetSparseCoreId(device_planes[i]->name())
                   .has_value()) {
            continue;
          }
          uint32_t sc_core_id = kSparseCoreIndexStart + device_planes[i]->id();
          auto it = step_info_map.find(sc_core_id);
          if (it == step_info_map.end()) {
            tsl::profiler::Timespan marker_span;
            if (step_events_it != step_events.end()) {
              marker_span = step_events_it->second.StepTimeOnCore(sc_core_id);
            }
            if (!marker_span.Empty()) {
              StepInfoResult sc_step_info;
              sc_step_info.set_step_num(per_core_step_info.step_num());
              sc_step_info.set_begin_ps(marker_span.begin_ps());
              sc_step_info.set_duration_ps(marker_span.duration_ps());
              generic.Clear();
              sc_step_info.mutable_step_breakdown()->PackFrom(generic);
              it = step_info_map.emplace(sc_core_id, std::move(sc_step_info))
                       .first;
            } else {
              if (tc_step_span.Empty() ||
                  device_trace_results[i]
                          .duty_cycle_tracker.GetActiveTimePs() == 0) {
                continue;
              }
              uint64_t sc_active_ps = std::min(
                  tc_step_span.duration_ps(),
                  device_trace_results[i].duty_cycle_tracker.GetActiveTimePs(
                      tc_step_span));
              StepInfoResult sc_step_info;
              sc_step_info.set_step_num(per_core_step_info.step_num());
              sc_step_info.set_begin_ps(tc_step_span.begin_ps());
              sc_step_info.set_duration_ps(tc_step_span.duration_ps());
              sc_breakdown.Clear();
              sc_breakdown.set_sc_compute_ps(sc_active_ps);
              sc_breakdown.set_sc_busy_ps(sc_active_ps);
              sc_breakdown.set_sc_idle_ps(tc_step_span.duration_ps() -
                                          sc_active_ps);
              sc_step_info.mutable_step_breakdown()->PackFrom(sc_breakdown);
              step_info_map[sc_core_id] = std::move(sc_step_info);
              continue;
            }
          }
          StepInfoResult& sc_step_info = it->second;
          generic.Clear();
          if (!sc_step_info.step_breakdown().UnpackTo(&generic)) continue;
          tsl::profiler::Timespan sc_step_span(sc_step_info.begin_ps(),
                                               sc_step_info.duration_ps());
          uint64_t sc_active_ps = std::min(
              sc_step_span.duration_ps(),
              device_trace_results[i].duty_cycle_tracker.GetActiveTimePs(
                  sc_step_span));
          auto& category_ps = *generic.mutable_category_ps();
          uint64_t infeed_outfeed_ps = 0;
          uint64_t active_category_ps = 0;
          for (auto cat_it = category_ps.begin();
               cat_it != category_ps.end();) {
            if (cat_it->first == tsl::profiler::kHloInfeed ||
                cat_it->first == tsl::profiler::kHloOutfeed) {
              infeed_outfeed_ps += cat_it->second;
              ++cat_it;
            } else if (tsl::profiler::IsOffDutyOp(cat_it->first) ||
                       cat_it->first == kIdle) {
              category_ps.erase(cat_it++);
            } else {
              active_category_ps += cat_it->second;
              ++cat_it;
            }
          }
          if (sc_active_ps > active_category_ps) {
            category_ps[std::string(tsl::profiler::kSparseCoreOpLineName)] +=
                sc_active_ps - active_category_ps;
          }
          uint64_t non_idle_ps = std::min(sc_step_span.duration_ps(),
                                          sc_active_ps + infeed_outfeed_ps);
          category_ps[kIdle] = sc_step_span.duration_ps() - non_idle_ps;
          sc_step_info.mutable_step_breakdown()->PackFrom(generic);
        }
      }
      auto set_precision_stats = [&](auto* db) {
        *db->mutable_precision_stats() = ComputePrecisionStats(step_events);
      };
      if (use_flat_op_metrics_db) {
        set_precision_stats(op_stats.mutable_flat_device_op_metrics_db());
      } else {
        set_precision_stats(op_stats.mutable_device_op_metrics_db());
      }
      OpMetricsDbCombiner combiner(
          op_stats.mutable_hlo_metrics_db_complete_steps_only());
      for (const auto& step_info : op_stats.step_db().step_sequence()) {
        combiner.Combine(step_info.hlo_metrics_db());
      }
      if (host_plane != nullptr) {
        auto run_step_analysis = [&](const auto& db) {
          MayFixTpuStepAnalysis(host_step_events, db,
                                *op_stats.mutable_step_db(),
                                op_stats.core_id_to_details());
        };
        if (use_flat_op_metrics_db) {
          run_step_analysis(op_stats.flat_device_op_metrics_db());
        } else {
          run_step_analysis(op_stats.device_op_metrics_db());
        }
      }
    } else {
      StepEvents nonoverlapped_step_events =
          ToNonOverlappedStepEvents(step_events);
      *op_stats.mutable_step_db() = ConvertStepEventsToStepDb(
          has_device, options.maybe_drop_incomplete_steps,
          nonoverlapped_step_events);
      if (use_flat_op_metrics_db) {
        *op_stats.mutable_flat_device_op_metrics_db()
             ->mutable_precision_stats() =
            ComputePrecisionStats(nonoverlapped_step_events);
      } else {
        *op_stats.mutable_device_op_metrics_db()
             ->mutable_precision_stats() =
            ComputePrecisionStats(nonoverlapped_step_events);
      }
    }
  }

  // Set program_id_to_name map in OpStats from Xspace
  // Will be non-op if the space does not have materialized device traces
  HloProtoMap hlo_proto_map;
  hlo_proto_map.AddHloProtosFromXSpace(space);
  SetProgramIdToNameMap(hlo_proto_map, op_stats);

  size_t final_size = op_stats.ByteSizeLong();
  LOG(INFO) << "ConvertXSpaceToOpStats: Final OpStats size: " << final_size
            << " bytes (" << (final_size / 1024.0 / 1024.0) << " MiB).";
  if (final_size > 2147483647) {
    return absl::DataLossError(absl::StrCat(
        "ConvertXSpaceToOpStats: OpStats size ", final_size,
        " bytes exceeds 2GB protobuf limit and cannot be serialized."));
  }

  if (!op_stats.run_environment().is_training()) {
    DisaggregatedServingLatency disaggregated_serving_latency =
        ComputeDisaggregatedServingLatency(host_plane, device_planes);
    if (disaggregated_serving_latency.num_decode_steps() > 0 ||
        disaggregated_serving_latency.num_prefill_steps() > 0) {
      *op_stats.mutable_disaggregated_serving_latency() =
          std::move(disaggregated_serving_latency);
    }
  }
  return op_stats;
}


}  // namespace profiler
}  // namespace tensorflow
