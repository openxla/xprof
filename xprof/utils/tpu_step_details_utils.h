/* Copyright 2024 The OpenXLA Authors.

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
#ifndef XPROF_UTILS_TPU_STEP_DETAILS_UTILS_H_
#define XPROF_UTILS_TPU_STEP_DETAILS_UTILS_H_

#include "plugin/xprof/protobuf/tpu_input_pipeline.pb.h"

namespace tensorflow {
namespace profiler {

inline double ComputeTimeMs(const PerTpuStepDetails& details) {
  return details.tc_compute_time_ms() + details.scv0_compute_time_ms();
}

inline double InfeedTimeMs(const PerTpuStepDetails& details) {
  return details.tc_infeed_time_ms() + details.scv0_infeed_time_ms();
}

// Sum of non-idle step-time components that are mutually exclusive with
// TC idle time (all-reduce overlaps TC compute and is excluded).
inline double NonIdleStepComponentsMs(const PerTpuStepDetails& details) {
  return ComputeTimeMs(details) + InfeedTimeMs(details) +
         details.tc_outfeed_time_ms() + details.host_transfer_ms();
}

// Returns the sum of mutually exclusive stacked TPU step-time components
// (excluding overlapping all-reduce and including host transfer). Matches the
// slowest non-SparseCore core's step duration unless its non-idle components
// exceed that duration and tc_idle_time_ms clamps to 0.
inline double TpuStepDurationMs(const PerTpuStepDetails& details) {
  return NonIdleStepComponentsMs(details) + details.tc_idle_time_ms();
}

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_UTILS_TPU_STEP_DETAILS_UTILS_H_
