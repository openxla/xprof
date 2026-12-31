/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/op_stats_combiner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "xprof/convert/flat_op_metrics_db_combiner.h"
#include "xprof/convert/op_metrics_db_combiner.h"
#include "xprof/convert/xplane_to_tf_functions.h"
#include "plugin/xprof/protobuf/diagnostics.pb.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/kernel_stats.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/power_metrics.pb.h"
#include "plugin/xprof/protobuf/source_stats.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "plugin/xprof/protobuf/topology.pb.h"
#include "xprof/utils/hardware_type_utils.h"
#include "xprof/utils/kernel_stats_utils.h"
#include "xprof/utils/step_intersection.h"

namespace tensorflow {
namespace profiler {

namespace {

// Combines the src PerCoreStepInfo into the dst PerCoreStepInfo.
void CombinePerCoreStepInfo(
    int src_host_id, const PerCoreStepInfo& src, bool use_incomplete_step,
    PerCoreStepInfo* dst,
    OpMetricsDbCombiner* hlo_metrics_db_complete_steps_only_combiner,
    OpMetricsDbCombiner* hlo_metrics_db_per_step_combiner) {
  CombineCoreIdMap(src_host_id, src.step_info_per_core(),
                   dst->mutable_step_info_per_core());

  // Since we have assigned a new step number to the combined result, update
  // the step number on each core to this new step number.
  uint32_t new_step_num = dst->step_num();
  for (auto& percore_stepinfo : *dst->mutable_step_info_per_core()) {
    auto& stepinfo = percore_stepinfo.second;
    stepinfo.set_step_num(new_step_num);
  }

  if (!use_incomplete_step) {
    hlo_metrics_db_complete_steps_only_combiner->Combine(src.hlo_metrics_db());
  }
  hlo_metrics_db_per_step_combiner->Combine(src.hlo_metrics_db());
  CombineCoreIdMap(src_host_id, src.all_reduce_db_per_core(),
                   dst->mutable_all_reduce_db_per_core());
  CombineCoreIdMap(src_host_id, src.core_id_to_replica_id_map(),
                   dst->mutable_core_id_to_replica_id_map());
}

void CombineStepDatabase(
    int src_host_id, const StepIntersection& step_intersection,
    const StepDatabaseResult& src, StepDatabaseResult* dst,
    OpMetricsDbCombiner* hlo_metrics_db_complete_steps_only_combiner,
    std::vector<OpMetricsDbCombiner>* hlo_metrics_db_per_step_combiners) {
  if (src.use_incomplete_step()) dst->set_use_incomplete_step(true);
  uint32_t src_first_step_idx = step_intersection.FirstStepIndex(src_host_id);
  for (uint32_t i = 0; i < step_intersection.NumSteps(); i++) {
    CombinePerCoreStepInfo(
        src_host_id, src.step_sequence(src_first_step_idx + i),
        src.use_incomplete_step(), dst->mutable_step_sequence(i),
        hlo_metrics_db_complete_steps_only_combiner,
        &(*hlo_metrics_db_per_step_combiners)[i]);
  }
}

// Merges all fields of `src` into `dst` except `avg_power`, which the caller
// averages across hosts.
void MergePowerComponentMetrics(const PowerComponentMetrics& src,
                                PowerComponentMetrics& dst) {
  dst.set_max_power(std::max(dst.max_power(), src.max_power()));
  dst.set_max_moving_avg_power_100us(std::max(
      dst.max_moving_avg_power_100us(), src.max_moving_avg_power_100us()));
  dst.set_max_moving_avg_power_1ms(
      std::max(dst.max_moving_avg_power_1ms(), src.max_moving_avg_power_1ms()));
  dst.set_max_moving_avg_power_10ms(std::max(dst.max_moving_avg_power_10ms(),
                                             src.max_moving_avg_power_10ms()));
  dst.set_max_moving_avg_power_1s(
      std::max(dst.max_moving_avg_power_1s(), src.max_moving_avg_power_1s()));
  if (dst.timescale_us() == 0) {
    dst.set_timescale_us(src.timescale_us());
  }
  dst.set_sample_count(dst.sample_count() + src.sample_count());
}

// Combines `power_metrics` across all inputs into `dst`:
// - `avg_power` from each input is weighted by `max(1, hostnames_size())`, so
//   an input with no host names counts as one host. Inputs that do not report
//   a component add no weight to it.
// - `max_power` and all four `max_moving_avg_power_*` fields take the max
//   across hosts.
// - `sample_count` is summed.
// - `timescale_us` keeps the first non-zero value seen (if hosts report
//   different values, the result depends on input order).
// - Components are matched by `component_name` and keep the order they first
//   appear in. Leaves `dst` unchanged when no input reports power components;
//   otherwise replaces any `power_component_metrics` already on `dst`.
void CombinePowerMetrics(const std::vector<OpStatsInfo>& all_op_stats_info,
                         RunEnvironment* dst) {
  struct PowerAccum {
    PowerComponentMetrics merged;
    double weighted_avg_sum = 0.0;
    double total_weight = 0.0;
  };
  std::vector<PowerAccum> accums;
  absl::flat_hash_map<std::string, size_t> component_index;

  for (const OpStatsInfo& op_stats_info : all_op_stats_info) {
    const RunEnvironment& src = op_stats_info.op_stats->run_environment();
    const double weight =
        static_cast<double>(std::max<size_t>(1, src.hostnames_size()));
    for (const PowerComponentMetrics& metric :
         src.power_metrics().power_component_metrics()) {
      auto [it, inserted] =
          component_index.try_emplace(metric.component_name(), accums.size());
      if (inserted) {
        accums.push_back({.merged = metric});
      } else {
        MergePowerComponentMetrics(metric, accums[it->second].merged);
      }
      PowerAccum& accum = accums[it->second];
      accum.weighted_avg_sum += metric.avg_power() * weight;
      accum.total_weight += weight;
    }
  }

  if (accums.empty()) return;
  PowerMetrics* dst_power = dst->mutable_power_metrics();
  dst_power->clear_power_component_metrics();
  for (PowerAccum& accum : accums) {
    accum.merged.set_avg_power(accum.weighted_avg_sum / accum.total_weight);
    *dst_power->add_power_component_metrics() = std::move(accum.merged);
  }
}

void CombineRunEnvironment(const RunEnvironment& src, RunEnvironment* dst) {
  dst->mutable_hostnames()->insert(src.hostnames().begin(),
                                   src.hostnames().end());
  dst->set_host_count(dst->hostnames_size());
  // Ignore CPU and Unknown Device type for device type selection if the
  // destination does not have a device type already.
  if (src.device_type() != "CPU" && src.device_type() != "Device") {
    dst->set_device_type(src.device_type());
    dst->set_device_core_count(src.device_core_count() +
                               dst->device_core_count());
    // Replica count and num cores per replica must be same for all copies.
    dst->set_replica_count(std::max(src.replica_count(), dst->replica_count()));
    dst->set_num_cores_per_replica(
        std::max(src.num_cores_per_replica(), dst->num_cores_per_replica()));
    *dst->mutable_system_topology() = src.system_topology();
  } else if (dst->device_type().empty()) {
    dst->set_device_type(src.device_type());
  }
  if (src.hardware_type() != dst->hardware_type()) {
    // Select the highest hardware type as TPU/GPU should override CPU_ONLY
    // (e.g. coordinator).
    dst->set_hardware_type(std::max(src.hardware_type(), dst->hardware_type()));
  }
  dst->set_task_count(src.task_count() + dst->task_count());
  // Only overwrite the dst if profile_duration_ms in dst is not defined or
  // is zero and profile_duration_ms in src is greater than zero.
  if (dst->host_independent_job_info().profile_duration_ms() == 0 &&
      src.host_independent_job_info().profile_duration_ms() > 0) {
    (*dst->mutable_host_independent_job_info()) =
        src.host_independent_job_info();
  }
  for (const auto& job_info : src.host_dependent_job_info()) {
    *(dst->add_host_dependent_job_info()) = job_info;
  }
  dst->set_host_trace_level(src.host_trace_level());
  dst->set_is_training(src.is_training());
}

// Combines the src PerfEnv into the dst PerfEnv.
void CombinePerfEnv(const PerfEnv& src, PerfEnv* dst) {
  if (src.peak_tera_flops_per_second() > 0) {
    dst->set_peak_tera_flops_per_second(src.peak_tera_flops_per_second());
  }

  if (src.peak_bws_giga_bytes_per_second_size() > 0 &&
      dst->peak_bws_giga_bytes_per_second_size() == 0) {
    *dst->mutable_peak_bws_giga_bytes_per_second() =
        src.peak_bws_giga_bytes_per_second();
  }
  if (src.ridge_point() > 0) {
    dst->set_ridge_point(src.ridge_point());
  }
}

// Combines the src Diagnostics into the dst Diagnostics without duplicating
// entries, preserving first-seen order.
void CombineDiagnostics(const Diagnostics& src, Diagnostics* dst) {
  auto append_unique = [](const auto& src_field, auto* dst_field) {
    if (src_field.empty()) return;
    absl::flat_hash_set<absl::string_view> seen(dst_field->begin(),
                                                dst_field->end());
    for (const std::string& entry : src_field) {
      if (seen.insert(entry).second) {
        *dst_field->Add() = entry;
      }
    }
  };
  append_unique(src.info(), dst->mutable_info());
  append_unique(src.warnings(), dst->mutable_warnings());
  append_unique(src.errors(), dst->mutable_errors());
}

// Combine the src OpStats into the dst OpStats.
void CombineOpStats(
    bool no_accelerator_in_system, int src_host_id, HardwareType hardware_type,
    const StepIntersection& step_intersection, const OpStats& src, OpStats* dst,
    OpMetricsDbCombiner* host_op_metrics_db_combiner,
    OpMetricsDbCombiner* device_op_metrics_db_combiner,
    FlatOpMetricsDbCombiner* flat_op_metrics_db_combiner,
    OpMetricsDbCombiner* hlo_metrics_db_complete_steps_only_combiner,
    std::vector<OpMetricsDbCombiner>* hlo_metrics_db_per_step_combiners) {
  // Combine host_metrics_db.
  // Host OpMetricsDb does not need to update the number of cores a certain op
  // occurs.
  host_op_metrics_db_combiner->Combine(src.host_op_metrics_db(),
                                       /*update_num_cores=*/false);
  // Combine device_metrics_db.
  device_op_metrics_db_combiner->Combine(src.device_op_metrics_db());

  // Combine flat_device_op_metrics_db.
  if (src.has_flat_device_op_metrics_db()) {
    flat_op_metrics_db_combiner->Combine(src.flat_device_op_metrics_db());
  }

  // Combine step_db.
  if (!IsCoordinator(no_accelerator_in_system, hardware_type)) {
    CombineStepDatabase(src_host_id, step_intersection, src.step_db(),
                        dst->mutable_step_db(),
                        hlo_metrics_db_complete_steps_only_combiner,
                        hlo_metrics_db_per_step_combiners);
  }

  // Combine run environment info.
  CombineRunEnvironment(src.run_environment(), dst->mutable_run_environment());

  // Combine the perf environment info.
  CombinePerfEnv(src.perf_env(), dst->mutable_perf_env());

  // Combine diagnostics.
  CombineDiagnostics(src.diagnostics(), dst->mutable_diagnostics());

  // Combine kernel stats.
  dst->mutable_kernel_stats_db()->mutable_reports()->MergeFrom(
      src.kernel_stats_db().reports());

  // Combine the mapping from program ID to name.
  dst->mutable_program_id_to_name_map()->insert(
      src.program_id_to_name_map().begin(), src.program_id_to_name_map().end());

  dst->mutable_source_stats()->MergeFrom(src.source_stats());

  // Combine tf-function stats.
  CombineTfFunctionDb(src.tf_function_db(), dst->mutable_tf_function_db());

  // Combine the mapping from core ID to details.
  CombineCoreIdMap(src_host_id, src.core_id_to_details(),
                   dst->mutable_core_id_to_details());

  // Combine Disaggregated Serving Latency.
  if (src.has_disaggregated_serving_latency()) {
    DisaggregatedServingLatency* dst_stats =
        dst->mutable_disaggregated_serving_latency();
    const DisaggregatedServingLatency& src_stats =
        src.disaggregated_serving_latency();
    // Combine decode_step_time_us
    if (src_stats.has_decode_step_time_us()) {
      double src_avg = src_stats.decode_step_time_us().avg();
      int64_t src_count = src_stats.num_decode_steps();
      double dst_avg = dst_stats->decode_step_time_us().avg();
      int64_t dst_count = dst_stats->num_decode_steps();
      int64_t total_count = src_count + dst_count;
      if (total_count > 0) {
        dst_stats->mutable_decode_step_time_us()->set_avg(
            (src_avg * src_count + dst_avg * dst_count) / total_count);
        dst_stats->set_num_decode_steps(total_count);
      }
    }
  }
}

// Sets each field of `dst` to the mean over the hosts that have that field. A
// host without hardware counters does not lower the mean. A field stays unset
// if no host has it.
void CombinePerformanceCounterResults(
    const std::vector<OpStatsInfo>& all_op_stats_info,
    PerformanceCounterResult* dst) {
  double mxu_sum = 0.0;
  int mxu_host_count = 0;
  double hbm_sum = 0.0;
  int hbm_host_count = 0;
  for (const OpStatsInfo& op_stats_info : all_op_stats_info) {
    const PerformanceCounterResult& src =
        op_stats_info.op_stats->performance_counter_result();
    if (src.has_matrix_unit_utilization_percent()) {
      mxu_sum += src.matrix_unit_utilization_percent();
      ++mxu_host_count;
    }
    if (src.has_hbm_utilization_percent()) {
      hbm_sum += src.hbm_utilization_percent();
      ++hbm_host_count;
    }
  }
  if (mxu_host_count > 0) {
    dst->set_matrix_unit_utilization_percent(mxu_sum / mxu_host_count);
  }
  if (hbm_host_count > 0) {
    dst->set_hbm_utilization_percent(hbm_sum / hbm_host_count);
  }
}

}  // namespace

bool IsCoordinator(bool no_accelerator_in_system, HardwareType hardware_type) {
  // A host is a coordinator if:
  //   (1) The host doesn't have a device, and
  //   (2) The system does use accelerator (if not, it uses CPU only and so this
  //   host should be regarded as a worker as well).
  return !HasDevice(hardware_type) && !no_accelerator_in_system;
}

bool NoAcceleratorInSystem(const std::vector<OpStatsInfo>& all_op_stats_info) {
  for (const auto& op_stats_info : all_op_stats_info) {
    if (HasDevice(op_stats_info.hardware_type)) {
      return false;
    }
  }
  return true;
}

uint32_t GlobalCoreId(int host_id, uint32_t device_ordinal) {
  constexpr uint32_t kMaxDevicesPerHost =
      1000;  // power-of-10 for debuggability
  return host_id * kMaxDevicesPerHost + device_ordinal;
}

StepIntersection ComputeStepIntersectionToMergeOpStats(
    const std::vector<OpStatsInfo>& all_op_stats_info,
    uint32_t max_step_per_host) {
  bool no_accelerator_in_system = NoAcceleratorInSystem(all_op_stats_info);

  absl::flat_hash_map<uint32_t, const StepDatabaseResult*> per_host_step_db;
  for (const auto& op_stats_info : all_op_stats_info) {
    if (IsCoordinator(no_accelerator_in_system, op_stats_info.hardware_type))
      continue;
    // Includes only workers in per_host_step_db.
    per_host_step_db[op_stats_info.src_host_id] =
        &op_stats_info.op_stats->step_db();
  }

  return StepIntersection(max_step_per_host, per_host_step_db);
}

void CombineAllOpStats(const std::vector<OpStatsInfo>& all_op_stats_info,
                       const StepIntersection& step_intersection,
                       OpStats* combined_op_stats) {
  // A shortcut code path for a single OpStats. There is no need to merge.
  if (all_op_stats_info.size() == 1) {
    *combined_op_stats = *all_op_stats_info[0].op_stats;
    return;
  }

  StepDatabaseResult* combined_step_db = combined_op_stats->mutable_step_db();
  // Initialize the StepDatabaseResult field that depends on the number of
  // steps.
  for (uint32_t dst_step_num : step_intersection.DstStepNumbers()) {
    combined_step_db->add_step_sequence()->set_step_num(dst_step_num);
  }
  // Record the number of steps that are dropped.
  combined_step_db->set_num_steps_dropped(step_intersection.StepsDropped());

  combined_step_db->set_empty_intersect(step_intersection.EmptyIntersect());

  // Initialize all the OpMetricsDbCombiners.
  OpMetricsDbCombiner host_op_metrics_db_combiner(
      combined_op_stats->mutable_host_op_metrics_db());
  OpMetricsDbCombiner device_op_metrics_db_combiner(
      combined_op_stats->mutable_device_op_metrics_db());
  FlatOpMetricsDbCombiner flat_op_metrics_db_combiner(
      combined_op_stats->mutable_flat_device_op_metrics_db());
  OpMetricsDbCombiner hlo_metrics_db_complete_steps_only_combiner(
      combined_op_stats->mutable_hlo_metrics_db_complete_steps_only());
  std::vector<OpMetricsDbCombiner> hlo_metrics_db_per_step_combiners;
  hlo_metrics_db_per_step_combiners.reserve(
      combined_step_db->step_sequence_size());
  for (PerCoreStepInfo& step_info :
       *combined_step_db->mutable_step_sequence()) {
    hlo_metrics_db_per_step_combiners.emplace_back(
        step_info.mutable_hlo_metrics_db());
  }

  bool no_accelerator_in_system = NoAcceleratorInSystem(all_op_stats_info);

  for (const auto& op_stats_info : all_op_stats_info) {
    CombineOpStats(no_accelerator_in_system, op_stats_info.src_host_id,
                   op_stats_info.hardware_type, step_intersection,
                   *op_stats_info.op_stats, combined_op_stats,
                   &host_op_metrics_db_combiner, &device_op_metrics_db_combiner,
                   &flat_op_metrics_db_combiner,
                   &hlo_metrics_db_complete_steps_only_combiner,
                   &hlo_metrics_db_per_step_combiners);
  }

  // Sorts all the kernel reports that have been merged by CombineTfOpStats and
  // keeps only the top kernel reports with long kernel duration.
  SortAndKeepTopKDurationKernelReportsInDb(
      combined_op_stats->mutable_kernel_stats_db());

  CombinePowerMetrics(all_op_stats_info,
                      combined_op_stats->mutable_run_environment());

  CombinePerformanceCounterResults(
      all_op_stats_info,
      combined_op_stats->mutable_performance_counter_result());
}

}  // namespace profiler
}  // namespace tensorflow
