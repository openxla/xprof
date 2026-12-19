/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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
#include "xprof/convert/dcn_slack_analysis_combiner.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "xla/tsl/profiler/utils/math_utils.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

int64_t ClampToInt64(double value) {
  if (!std::isfinite(value)) {
    if (std::isnan(value)) {
      return 0;
    }
    return value > 0.0 ? std::numeric_limits<int64_t>::max()
                       : std::numeric_limits<int64_t>::min();
  }
  // INT64_MAX rounds up to 2^63 in IEEE 754 double, so clamp at and above that
  // boundary before converting back to int64_t to avoid undefined behavior.
  if (value >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
    return std::numeric_limits<int64_t>::max();
  }
  if (value <= static_cast<double>(std::numeric_limits<int64_t>::min())) {
    return std::numeric_limits<int64_t>::min();
  }
  return static_cast<int64_t>(value);
}

}  // namespace

using tensorflow::profiler::DcnSlackAnalysis;
using tensorflow::profiler::DcnSlackSummary;
using tsl::profiler::SafeDivide;

void DcnSlackAnalysisCombiner::Combine(const DcnSlackAnalysis& slack_analysis) {
  constexpr uint64_t kMaxUint64 = std::numeric_limits<uint64_t>::max();
  for (const auto& slack : slack_analysis.dcn_slack_summary()) {
    uint64_t occurrences = slack.occurrences();
    CombinedSummary& combined = slack_summary_[slack.rendezvous()];
    DcnSlackSummary& summary = combined.summary;
    summary.set_slack_us(summary.slack_us() + slack.slack_us() * occurrences);
    summary.set_observed_duration_us(summary.observed_duration_us() +
                                     slack.observed_duration_us() *
                                         occurrences);
    summary.set_stall_duration_us(summary.stall_duration_us() +
                                  slack.stall_duration_us() * occurrences);
    summary.set_send_done_duration_us(summary.send_done_duration_us() +
                                      slack.send_done_duration_us() *
                                          occurrences);
    summary.set_recv_done_duration_us(summary.recv_done_duration_us() +
                                      slack.recv_done_duration_us() *
                                          occurrences);
    summary.set_send_duration_us(summary.send_duration_us() +
                                 slack.send_duration_us() * occurrences);
    summary.set_recv_duration_us(summary.recv_duration_us() +
                                 slack.recv_duration_us() * occurrences);
    const double host_events_count =
        static_cast<double>(slack.host_events_count());
    combined.weighted_host_stall_us +=
        static_cast<double>(slack.host_stall_us()) * host_events_count;
    combined.total_host_events_count += host_events_count;
    summary.set_occurrences(summary.occurrences() + slack.occurrences());
    summary.set_bytes_transmitted_over_network(
        slack.bytes_transmitted_over_network());
    summary.set_recv_op_name(slack.recv_op_name());
    summary.set_send_op_name(slack.send_op_name());
    summary.set_transfer_type(slack.transfer_type());
    if (slack.host_events_count() > kMaxUint64 - summary.host_events_count()) {
      summary.set_host_events_count(kMaxUint64);
    } else {
      summary.set_host_events_count(summary.host_events_count() +
                                    slack.host_events_count());
    }
  }
}

DcnSlackAnalysis DcnSlackAnalysisCombiner::Finalize() {
  DcnSlackAnalysis analysis;
  for (const auto& [rendezvous, combined] : slack_summary_) {
    const DcnSlackSummary& summary = combined.summary;
    auto* slack = analysis.add_dcn_slack_summary();
    slack->set_rendezvous(rendezvous);
    slack->set_recv_op_name(summary.recv_op_name());
    slack->set_send_op_name(summary.send_op_name());
    slack->set_transfer_type(summary.transfer_type());
    slack->set_slack_us(SafeDivide(summary.slack_us(), summary.occurrences()));
    slack->set_observed_duration_us(
        SafeDivide(summary.observed_duration_us(), summary.occurrences()));
    slack->set_stall_duration_us(
        SafeDivide(summary.stall_duration_us(), summary.occurrences()));
    slack->set_send_done_duration_us(
        SafeDivide(summary.send_done_duration_us(), summary.occurrences()));
    slack->set_recv_done_duration_us(
        SafeDivide(summary.recv_done_duration_us(), summary.occurrences()));
    slack->set_send_duration_us(
        SafeDivide(summary.send_duration_us(), summary.occurrences()));
    slack->set_recv_duration_us(
        SafeDivide(summary.recv_duration_us(), summary.occurrences()));
    slack->set_host_stall_us(ClampToInt64(SafeDivide(
        combined.weighted_host_stall_us, combined.total_host_events_count)));
    slack->set_occurrences(summary.occurrences());
    slack->set_bytes_transmitted_over_network(
        summary.bytes_transmitted_over_network());
    slack->set_host_events_count(summary.host_events_count());
  }

  return analysis;
}

}  // namespace profiler
}  // namespace tensorflow
