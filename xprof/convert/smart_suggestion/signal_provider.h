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

#ifndef THIRD_PARTY_XPROF_CONVERT_SMART_SUGGESTION_SIGNAL_PROVIDER_H_
#define THIRD_PARTY_XPROF_CONVERT_SMART_SUGGESTION_SIGNAL_PROVIDER_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/stats_calculator.h"
#include "xprof/convert/smart_suggestion/constants.h"
#include "xprof/convert/smart_suggestion/tool_data_provider.h"
#include "plugin/xprof/protobuf/event_time_fraction_analyzer.pb.h"
#include "plugin/xprof/protobuf/input_pipeline.pb.h"
#include "plugin/xprof/protobuf/memory_profile.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "plugin/xprof/protobuf/overview_page.pb.h"
#include "plugin/xprof/protobuf/steps_db.pb.h"
#include "plugin/xprof/protobuf/tpu_input_pipeline.pb.h"
#include "xprof/utils/op_metrics_db_utils.h"

namespace tensorflow {
namespace profiler {

// SignalProvider is a helper class to provide signals for smart suggestion
// rules. It wraps a ToolDataProvider and provides methods to extract specific
// signals from the tool data.
class SignalProvider {
 public:
  struct HostStraggler {
    std::string hostname;
    double avg_fraction_percent;
    double modified_z_score;
  };

  explicit SignalProvider(std::unique_ptr<ToolDataProvider> tool_data_provider)
      : tool_data_provider_(std::move(tool_data_provider)) {}

  // Average HBM utilization from overview page.
  absl::StatusOr<double> GetHbmUtilization() const {
    TF_ASSIGN_OR_RETURN(const auto* overview_page,
                     tool_data_provider_->GetOverviewPage());
    return overview_page->analysis()
        .memory_bw_utilization_relative_to_hw_limit_percent();
  }

  // Average MXU utilization from overview page. Returns an `UnavailableError`
  // if the overview page says that the profile has no hardware utilization
  // counters. In that case the stored 0.0 is not a measured value. An unset
  // flag (old data, or a producer that does not check for counters) keeps the
  // stored value.
  absl::StatusOr<double> GetMxuUtilization() const {
    TF_ASSIGN_OR_RETURN(const auto* overview_page,
                     tool_data_provider_->GetOverviewPage());
    const OverviewPageAnalysis& analysis = overview_page->analysis();
    if (analysis.hardware_utilization_unavailable()) {
      return absl::UnavailableError(
          "MXU utilization is unavailable: the profile has no hardware "
          "counters.");
    }
    return analysis.mxu_utilization_percent();
  }

  // Returns the input percentage of step time from input pipeline analysis.
  // Used for the input bound rule.
  absl::StatusOr<double> GetInputPercentOfStepTime() const {
    TF_ASSIGN_OR_RETURN(const auto* input_pipeline_analysis,
                     tool_data_provider_->GetInputPipelineAnalysisResult());
    return input_pipeline_analysis->input_percent();
  }

  // Returns the enqueue time (data transfer time: host-to-device) in
  // microseconds from host-side input analysis.
  // Used for the input bound rule.
  absl::StatusOr<double> GetEnqueueUs() const {
    TF_ASSIGN_OR_RETURN(const auto* input_pipeline_analysis,
                     tool_data_provider_->GetInputPipelineAnalysisResult());
    return input_pipeline_analysis->input_time_breakdown().enqueue_us();
  }

  // Returns the total non-enqueue time (non data transfer time) in microseconds
  // from host-side input analysis.
  // Used for the input bound rule.
  absl::StatusOr<double> GetNonEnqueueUs() const {
    TF_ASSIGN_OR_RETURN(const auto* input_pipeline_analysis,
                     tool_data_provider_->GetInputPipelineAnalysisResult());
    const auto& breakdown = input_pipeline_analysis->input_time_breakdown();
    return breakdown.demanded_file_read_us() +
           breakdown.advanced_file_read_us() + breakdown.preprocessing_us() +
           breakdown.unclassified_non_enqueue_us();
  }

  // Returns the percentage of input time that is due to enqueuing data.
  absl::StatusOr<double> GetEnqueuePercentOfInput() const {
    TF_ASSIGN_OR_RETURN(double enqueue_us, GetEnqueueUs());
    TF_ASSIGN_OR_RETURN(double non_enqueue_us, GetNonEnqueueUs());
    double total_input_time_us = enqueue_us + non_enqueue_us;
    if (total_input_time_us == 0) {
      return 0.0;
    }
    return (enqueue_us / total_input_time_us) * 100.0;
  }

  // Returns the percentage of input time that is due to non-enqueuing
  // activities.
  absl::StatusOr<double> GetNonEnqueuePercentOfInput() const {
    TF_ASSIGN_OR_RETURN(double non_enqueue_us, GetNonEnqueueUs());
    TF_ASSIGN_OR_RETURN(double enqueue_us, GetEnqueueUs());
    double total_input_time_us = non_enqueue_us + enqueue_us;
    if (total_input_time_us == 0) {
      return 0.0;
    }
    return (non_enqueue_us / total_input_time_us) * 100.0;
  }

  // Returns the collective time fraction of each step for collective ops.
  absl::StatusOr<std::vector<float>> GetCollectiveTimeFractionEachStep() const {
    return GetTimeFractionEachStepImpl([this](absl::string_view category) {
      return IsCollective(category);
    });
  }

  // Returns the average percentage from a vector of fractions.
  double CalculateAveragePercent(const std::vector<float>& fractions) const {
    if (fractions.empty()) {
      return 0.0;
    }
    tsl::Stat<float> stat;
    for (float fraction : fractions) {
      stat.UpdateStat(fraction);
    }
    return stat.avg() * 100.0;
  }

  // Returns the average percentage of step time for collective operations.
  absl::StatusOr<double> GetAvgCollectiveTimePercent() const {
    TF_ASSIGN_OR_RETURN(auto collective_fractions,
                        GetCollectiveTimeFractionEachStep());
    return CalculateAveragePercent(collective_fractions);
  }

  // Returns the percentage of time when the TensorCore is idle.
  absl::StatusOr<double> GetTensorCoreIdleTimePercent() const {
    TF_ASSIGN_OR_RETURN(const auto* input_pipeline_analysis,
                        tool_data_provider_->GetInputPipelineAnalysisResult());
    TpuStepTimeBreakdown step_time_breakdown;
    double tensor_core_idle_time_ms = 0.0;
    if (input_pipeline_analysis->step_time_breakdown().UnpackTo(
            &step_time_breakdown)) {
      tensor_core_idle_time_ms =
          step_time_breakdown.tc_idle_ms_summary().average();
    } else {
      return absl::NotFoundError("Failed to unpack TpuStepTimeBreakdown.");
    }
    double step_time_ms =
        input_pipeline_analysis->step_time_summary().average();
    if (step_time_ms == 0) {
      return 0.0;
    }
    return (tensor_core_idle_time_ms / step_time_ms) * 100.0;
  }

  // Returns the average percentage of step time for a given event name.
  absl::StatusOr<double> GetAvgEventTimePercent(
      const std::string& event_name) const {
    auto it = avg_event_time_percent_cache_.find(event_name);
    if (it != avg_event_time_percent_cache_.end()) {
      return it->second;
    }

    TF_ASSIGN_OR_RETURN(const auto* analyzer_result,
                        GetEventTimeFractionAnalyzerResult(event_name));

    tsl::Stat<float> event_time_fractions;
    for (const auto& fractions_per_chip :
         analyzer_result->chip_event_time_fractions()) {
      for (float event_time_fraction :
           fractions_per_chip.second.event_time_fractions()) {
        event_time_fractions.UpdateStat(event_time_fraction);
      }
    }

    double result = 0.0;
    if (event_time_fractions.count() > 0) {
      result = event_time_fractions.avg() * 100.0;
    }
    avg_event_time_percent_cache_[event_name] = result;
    return result;
  }

  // Returns the percentage of step time spent on SparseCore active compute
  // time (excluding idle, infeed, outfeed, and sync waits). Prefers
  // `sc_active_ms_summary` when set; otherwise falls back to
  // `sc_step_time - sc_idle - sc_infeed - sc_outfeed`, or `sc_compute` when
  // `sc_step_time` is unset.
  absl::StatusOr<double> GetSparseCoreTimePercent() const {
    TF_ASSIGN_OR_RETURN(const auto* input_pipeline_analysis,
                        tool_data_provider_->GetInputPipelineAnalysisResult());
    TpuStepTimeBreakdown step_time_breakdown;
    double sparse_core_time_ms = 0.0;
    if (input_pipeline_analysis->step_time_breakdown().UnpackTo(
            &step_time_breakdown)) {
      const SparseCoreStepSummary& sc_summary =
          step_time_breakdown.sparse_core_step_summary();
      if (sc_summary.has_sc_active_ms_summary()) {
        sparse_core_time_ms =
            std::max(0.0, sc_summary.sc_active_ms_summary().average());
      } else if (sc_summary.sc_step_time_ms_summary().average() > 0.0) {
        sparse_core_time_ms = std::max(
            0.0, sc_summary.sc_step_time_ms_summary().average() -
                     sc_summary.sc_idle_ms_summary().average() -
                     sc_summary.sc_infeed_ms_summary().average() -
                     sc_summary.sc_outfeed_ms_summary().average());
      } else {
        sparse_core_time_ms =
            std::max(0.0, sc_summary.sc_compute_ms_summary().average());
      }
    } else {
      return absl::NotFoundError("Failed to unpack TpuStepTimeBreakdown.");
    }
    double step_time_ms =
        input_pipeline_analysis->step_time_summary().average();
    if (!(step_time_ms > 0.0)) {
      return 0.0;
    }
    return (sparse_core_time_ms / step_time_ms) * 100.0;
  }

  // Returns true if the profile is latency bound, i.e. MXU and HBM utilization
  // are both below 50%.
  bool IsLatencyBound() const {
    absl::StatusOr<double> mxu_utilization = GetMxuUtilization();
    absl::StatusOr<double> hbm_utilization = GetHbmUtilization();
    if (!mxu_utilization.ok() || !hbm_utilization.ok()) {
      return false;
    }

    return *mxu_utilization < kMxuUtilizationLowThreshold &&
           *hbm_utilization < kHbmUtilizationLowThreshold;
  }

  // Returns true if the input percentage of step time is above the threshold.
  bool IsInputBound() const {
    absl::StatusOr<double> input_percent = GetInputPercentOfStepTime();
    if (!input_percent.ok()) {
      return false;
    }
    return *input_percent > kInfeedPercentageThreshold;
  }

  // Returns the time fraction of each step for data shuffle ops.
  absl::StatusOr<std::vector<float>> GetDataShuffleTimeFractionEachStep()
      const {
    return GetTimeFractionEachStepImpl([this](absl::string_view category) {
      return IsDataShuffle(category);
    });
  }

  // Returns per-host average event time percent for a given event name.
  absl::StatusOr<std::vector<std::pair<std::string, double>>>
  GetPerHostAvgEventTimePercent(const std::string& event_name) const {
    TF_ASSIGN_OR_RETURN(const auto* analyzer_result,
                        GetEventTimeFractionAnalyzerResult(event_name));

    std::vector<std::pair<std::string, double>> host_stats;
    for (const auto& [hostname, host_data] :
         analyzer_result->host_event_time_fractions()) {
      if (host_data.event_time_fractions().empty()) continue;
      tsl::Stat<float> stat;
      for (float f : host_data.event_time_fractions()) {
        stat.UpdateStat(f);
      }
      double avg_percent = stat.avg() * 100.0;
      host_stats.push_back({hostname, avg_percent});
    }
    return host_stats;
  }

  // Returns the average percentage of step time for data shuffle operations.
  absl::StatusOr<double> GetAvgDataShuffleTimePercent() const {
    TF_ASSIGN_OR_RETURN(auto data_shuffle_fractions,
                        GetDataShuffleTimeFractionEachStep());
    return CalculateAveragePercent(data_shuffle_fractions);
  }

  // Identifies straggler hosts based on the event time fraction.
  // Uses Modified Z-Score based on Median Absolute Deviation (MAD).
  // A threshold of 3.5 is commonly used to detect outliers.
  // The source of the algorithm is at:
  // https://docs.oracle.com/en/cloud/saas/planning-budgeting-cloud/pfusu/insights_metrics_MODIFIED_Z_SCORE.html
  absl::StatusOr<std::vector<HostStraggler>> GetHostStragglers(
      const std::string& event_name, double straggler_threshold = 3.5,
      double mad_threshold = 0.1) const {
    TF_ASSIGN_OR_RETURN(auto host_stats,
                        GetPerHostAvgEventTimePercent(event_name));

    tsl::StatWithPercentiles<double> fractions_stats;
    for (const auto& [hostname, avg_percent] : host_stats) {
      fractions_stats.UpdateStat(avg_percent);
    }

    // We assume that 3 hosts is the minimum required for straggler detection.
    // For example, with 3 hosts, if two hosts have similar performance,
    // the third one can be identified as a straggler.
    if (fractions_stats.count() < 3) {
      return std::vector<HostStraggler>();
    }

    double median = fractions_stats.percentile(50);

    tsl::StatWithPercentiles<double> deviations_stats;
    for (const auto& [hostname, avg_percent] : host_stats) {
      deviations_stats.UpdateStat(std::abs(avg_percent - median));
    }
    double mad = deviations_stats.percentile(50);

    std::vector<HostStraggler> stragglers;
    // Constant k = 0.6745. Modified Z-score = k * (x - median) / MAD.
    constexpr double k = 0.6745;

    for (const auto& [hostname, avg_percent] : host_stats) {
      double score = 0.0;
      if (mad == 0) {
        if (std::abs(avg_percent - median) > kEpsilon) {
          score = std::numeric_limits<double>::infinity();
        }
      } else {
        double effective_mad = fmax(mad, mad_threshold);
        score = k * (avg_percent - median) / effective_mad;
      }

      if (std::abs(score) > straggler_threshold) {
        stragglers.push_back({hostname, avg_percent, score});
      }
    }
    return stragglers;
  }

  // Returns the time spent in offloaded collective ops under
  // `async-done (OFFLOAD_COLLECTIVE)` (using category metrics when set, or
  // summing children otherwise) and `async-done` (collective-prefixed
  // children), ignoring other suffixed categories, summed across all programs
  // as a percentage of total program time. Returns 0.0 when there is no
  // program time.
  absl::StatusOr<double> GetAsyncDoneOpPercent() const {
    static const absl::flat_hash_set<absl::string_view> kAsyncDoneOpPrefixes = {
        "all-gather",        "all-reduce",    "all-to-all",
        "ragged-all-to-all", "reduce-gather", "reduce-scatter",
    };

    TF_ASSIGN_OR_RETURN(const auto* op_profile,
                        tool_data_provider_->GetOpProfile());
    const auto& root_node = op_profile->by_program_exclude_idle();
    if (root_node.children().empty() ||
        !(root_node.metrics().raw_time() > 0.0)) {
      return 0.0;
    }

    double async_done_op_time_ps = 0;
    for (const auto& program_node : root_node.children()) {
      for (const auto& node : program_node.children()) {
        absl::string_view category_name = node.name();
        if (category_name == "async-done (OFFLOAD_COLLECTIVE)") {
          if (node.has_metrics()) {
            async_done_op_time_ps += node.metrics().raw_time();
          } else {
            for (const auto& child : node.children()) {
              async_done_op_time_ps += child.metrics().raw_time();
            }
          }
        } else if (category_name == "async-done") {
          for (const auto& child : node.children()) {
            // TODO(b/475282356): Determine by Node's offload_type instead of
            // HLO op name's prefix.
            absl::string_view op_name = child.name();
            absl::string_view op_prefix = op_name.substr(0, op_name.find('.'));
            op_prefix = absl::StripSuffix(op_prefix, " and its duplicate(s)");
            op_prefix = absl::StripPrefix(op_prefix, "%");
            op_prefix = absl::StripSuffix(op_prefix, "-done");
            if (kAsyncDoneOpPrefixes.contains(op_prefix)) {
              async_done_op_time_ps += child.metrics().raw_time();
            }
          }
        }
      }
    }
    return async_done_op_time_ps / root_node.metrics().raw_time() * 100.0;
  }

  // Returns the peak memory usage as a percentage of memory capacity, summed
  // across device allocators. Host and CPU allocators, and allocators without
  // a positive capacity, are excluded. Returns an `UnavailableError` when no
  // device allocator reports a positive capacity.
  absl::StatusOr<double> GetPeakMemoryUtilization() const {
    TF_ASSIGN_OR_RETURN(const auto* memory_profile,
                        tool_data_provider_->GetMemoryProfile());
    auto is_host_allocator = [](absl::string_view id) {
      return absl::StrContainsIgnoreCase(id, "host") ||
             absl::StrContainsIgnoreCase(id, "cpu");
    };
    double memory_usage = 0.0;
    double memory_capacity = 0.0;
    for (const auto& [memory_id, per_allocator_profile] :
         memory_profile->memory_profile_per_allocator()) {
      const MemoryProfileSummary& summary =
          per_allocator_profile.profile_summary();
      if (is_host_allocator(memory_id) || summary.memory_capacity() <= 0) {
        continue;
      }
      memory_usage +=
          std::max<int64_t>(0, summary.peak_stats().peak_bytes_in_use());
      memory_capacity += summary.memory_capacity();
    }
    if (!(memory_capacity > 0.0)) {
      return absl::UnavailableError(
          "Peak memory utilization is unavailable: no device memory allocator "
          "reports a positive capacity.");
    }
    return memory_usage / memory_capacity * 100.0;
  }

 private:
  // Helper function to get time fractions for each step based on a category.
  template <typename CategoryPredicateType>
  absl::StatusOr<std::vector<float>> GetTimeFractionEachStepImpl(
      CategoryPredicateType category_predicate) const {
    TF_ASSIGN_OR_RETURN(const auto* op_stats,
                        tool_data_provider_->GetOpStats());

    const auto& step_db = op_stats->step_db();
    std::vector<float> fractions;
    for (const auto& step : step_db.step_sequence()) {
      if (step.step_info_per_core().empty()) continue;
      uint64_t total_duration_ps = 0;
      for (const auto& [core_id, step_info] : step.step_info_per_core()) {
        // Right now we only consider TensorCore and skip SparseCore steps.
        // We need to update later to take into consideration once the
        // SparseCore related data is available.
        if (core_id >= kSparseCoreIndexStart) continue;
        total_duration_ps += step_info.duration_ps();
      }
      if (total_duration_ps == 0) continue;

      uint64_t category_time_ps = 0;
      for (const auto& it : step.hlo_metrics_db().metrics_db()) {
        if (category_predicate(it.category())) {
          category_time_ps += it.self_time_ps();
        }
      }
      fractions.push_back(static_cast<float>(category_time_ps) /
                          total_duration_ps);
    }
    return fractions;
  }

  bool IsCollective(absl::string_view value) const {
    static const absl::flat_hash_set<absl::string_view> kCollectives = {
        "all-reduce",
        "all-reduce fusion",
        "all-reduce-scatter fusion",
        "all-to-all",
        "all-gather",
        "all-gather-start",
        "all-gather-done",
        "all-gather fusion",
        "reduce-scatter",
        "collective-permute",
        "collective-permute-done",
        "collective-permute-start",
        "megacore fusion",
        "host recv",
        "host recv-done",
        "host send",
        "host send-done",
    };
    return kCollectives.contains(value);
  }

  bool IsDataShuffle(absl::string_view value) const {
    static const absl::flat_hash_set<absl::string_view> kDataShuffle = {
        "broadcast",
        "concatenate",
        "data formatting",
        "dynamic-slice",
        "dynamic-update-slice",
        "gather",
        "pad",
        "reverse",
        "scatter",
        "select",
        "select-and-scatter",
        "shuffle",
        "slice",
        "sort",
    };
    return kDataShuffle.contains(value);
  }

  absl::StatusOr<const tensorflow::profiler::EventTimeFractionAnalyzerResult*>
  GetEventTimeFractionAnalyzerResult(const std::string& event_name) const {
    auto it = event_time_fraction_analyzer_cache_.find(event_name);
    if (it != event_time_fraction_analyzer_cache_.end()) {
      return it->second;
    }
    TF_ASSIGN_OR_RETURN(const auto* analyzer_result,
                        tool_data_provider_->GetEventTimeFractionAnalyzerResult(
                            event_name));
    event_time_fraction_analyzer_cache_[event_name] = analyzer_result;
    return analyzer_result;
  }

  std::unique_ptr<ToolDataProvider> tool_data_provider_;
  mutable absl::flat_hash_map<std::string, double>
      avg_event_time_percent_cache_;
  mutable absl::flat_hash_map<
      std::string, const tensorflow::profiler::EventTimeFractionAnalyzerResult*>
      event_time_fraction_analyzer_cache_;
  // Static constant threshold used in Modified Z-Score calculation.
  static constexpr double kEpsilon = 1e-6;
};

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_SMART_SUGGESTION_SIGNAL_PROVIDER_H_
