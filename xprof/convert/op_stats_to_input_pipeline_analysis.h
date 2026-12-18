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

#ifndef XPROF_CONVERT_OP_STATS_TO_INPUT_PIPELINE_ANALYSIS_H_
#define XPROF_CONVERT_OP_STATS_TO_INPUT_PIPELINE_ANALYSIS_H_

#include <cstdint>
#include <memory>
#include <string>

#include "google/protobuf/any.pb.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/types.h"
#include "xla/tsl/util/stats_calculator.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/data_table_utils.h"
#include "plugin/xprof/protobuf/flat_op_metrics.pb.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/input_pipeline.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "plugin/xprof/protobuf/tpu_input_pipeline.pb.h"
#include "xprof/utils/event_span.h"

namespace tensorflow {
namespace profiler {

struct AllReduceBreakdown {
  uint64_t compute_duration_ps = 0;
  uint64_t sync_duration_ps = 0;

  uint64_t DurationPs() const { return compute_duration_ps + sync_duration_ps; }
};

// Used to store AllReduceBreakdown per core id. Just an alias for user
// convenience.
using PerCoreAllReduceBreakdown =
    absl::flat_hash_map<uint32_t /*core_id*/, AllReduceBreakdown>;

// Breakdown AllReduce time into synchronization time and actual compute time
// for each core and step.
PerCoreAllReduceBreakdown ComputePerStepAllReduceBreakdownAcrossCores(
    const PerCoreStepInfo& coreid_stepinfo_map);

// Aggregates per-core step breakdowns for a single TPU step into
// PerTpuStepDetails. The mutually exclusive step-time breakdown components
// (tc_compute_time_ms, scv0_compute_time_ms, scv0_infeed_time_ms,
// tc_infeed_time_ms, tc_outfeed_time_ms, host_transfer_ms, and
// tc_idle_time_ms) are taken from the non-SparseCore core with the maximum
// step duration (breaking ties by larger TC + SCv0 input wait, then smallest
// core_id), so they reflect a single core and match ComputeStepTimeSummaryInMs
// without attributing cross-core skew to idle time. Cross-core summary fields
// (tc_active_time_ms, coreid_max_infeed_time, max_infeed_time_core_name,
// infeed_percent_*, overlapping all-reduce fields, and SparseCore fields)
// continue to aggregate across cores.
PerTpuStepDetails ComputeTpuPerStepDataAcrossCores(
    const PerCoreStepInfo& coreid_stepinfo_map,
    const tsl::protobuf::Map<uint32_t, tensorflow::profiler::CoreDetails>&
        core_details_map);

StepSummary GetStepSummaryForSampleStats(const tsl::Stat<double>& sample_stats);

// If the percent of input-time spent on host-to-device transfer is greater than
// kHostToDeviceTimePercentAsSignificant, we should advise the
// user to optimize this transfer.
constexpr double kHostToDeviceTimePercentAsSignificant = 10.0;

// If the percent of input-time spent on host-to-device transfer is greater than
// kHostToDeviceTimePercentAsDominant, we should ONLY advise the
// user to optimize this transfer; we won't bother to suggest optimization for
// tf.data.
constexpr double kHostToDeviceTimePercentAsDominant = 90.0;

// Computes the summary of step time in milliseconds.
StepSummary ComputeStepTimeSummaryInMs(
    const tsl::protobuf::RepeatedPtrField<PerCoreStepInfo>& grouped_by_step);

void GenerateHostResult(const OpMetricsDb& host_tf_metrics_db,
                        InputPipelineAnalysisResult* result);

InputPipelineAnalysisRecommendation GenerateRecommendation();

// For TPU, we may have mis-regarded some host overhead as idle time.
// This function checks if this is the case using host_step_events. If this is,
// it will do the correction in op_stats.
void MayFixTpuStepAnalysis(const StepEvents& host_step_events,
                           const OpMetricsDb& device_op_metrics_db,
                           StepDatabaseResult& step_db);

void MayFixTpuStepAnalysis(const StepEvents& host_step_events,
                           const FlatOpMetricsDb& flat_op_metrics_db,
                           StepDatabaseResult& step_db);

// Returns a struct that describes the performance bottleneck of the
// program executed on TPU.
TpuBottleneckAnalysis ComputeTpuBottleneckAnalysis(
    bool all_cores_profiled, const InputPipelineAnalysisResult& result);

// Returns the performance bottleneck of the program executed.
BottleneckAnalysis ComputeBottleneckAnalysis(
    const InputTimeBreakdown& input_time_breakdown,
    const tsl::protobuf::RepeatedPtrField<::google::protobuf::Any>&
        any_step_details);

InputPipelineAnalysisResult ConvertOpStatsToInputPipelineAnalysis(
    const OpStats& op_stats);

// Returns true if explanation for "All Others" time is also included in
// input_statement.
bool InputAnalysis(double input_percent, double all_other_percent,
                   std::string* input_classification,
                   std::string* input_statement);

void OutputAnalysis(double output_percent, std::string* output_classification,
                    std::string* output_statement);

tsl::string GetSummaryNextStep(absl::string_view input_classification,
                               const InputTimeBreakdown& breakdown);

// Returns the percentage of the input time that is spent on transferring the
// data from host to device.
double HostToDeviceTransferAsPercentOfInputTime(
    const InputTimeBreakdown& breakdown);

void AddErrorMessages(const OpStats& op_stats,
                      InputPipelineAnalysisResult* result);

void AddInputAnalysisTPUSummary(const InputPipelineAnalysisResult& result,
                                DataTable& data_table);

DataTable GenerateTpuInputPipelineAnalysisDataTable(
    const InputPipelineAnalysisResult& result);

DataTable GenerateGenericInputPipelineAnalysisDataTable(
    const InputPipelineAnalysisResult& result);

DataTable GenerateInputPipelineAnalysisDataTable(
    const InputPipelineAnalysisResult& result);

std::unique_ptr<DataTable> GenerateHostTable(
    const InputPipelineAnalysisResult& result);

std::unique_ptr<DataTable> GenerateRecommendationDataTable(
    const InputPipelineAnalysisResult& result);

std::unique_ptr<DataTable> GenerateMaxInfeedCoreTable(
    const InputPipelineAnalysisResult& result);

std::unique_ptr<DataTable> GenerateDiagnosticsDataTable(
    const tensorflow::profiler::Diagnostics& diag);

std::string InputPipelineAnalysisResultToDataTableJson(
    const InputPipelineAnalysisResult& result);

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_CONVERT_OP_STATS_TO_INPUT_PIPELINE_ANALYSIS_H_
