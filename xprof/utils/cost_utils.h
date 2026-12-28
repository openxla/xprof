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
#ifndef XPROF_UTILS_COST_UTILS_H_
#define XPROF_UTILS_COST_UTILS_H_

#include <algorithm>
#include <cstdint>

#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tensorflow {
namespace profiler {

using ::tsl::profiler::XEventVisitor;

// Clamps negative costs returned by HloCostAnalysis to 0.
// HloCostAnalysis returns -1 when an instruction has no cost, and composite
// instructions (such as conditional or call) can sum multiple uncosted
// instructions into negative values smaller than -1. Callers that apply signed
// precision adjustments (such as GetDeviceFlopsAdjustment) should apply those
// adjustments only to non-negative raw costs before clamping the final cost
// with ValidHloCost.
inline int64_t ValidHloCost(int64_t cost) { return std::max<int64_t>(0, cost); }

// Returns the value of `stat` as an unsigned 64-bit integer, clamping negative
// signed integer values to 0. Unsigned integer stats are returned as-is;
// non-integer or unset stats return 0.
inline uint64_t NonNegativeIntOrUintValue(
    const tsl::profiler::XStatVisitor& stat) {
  switch (stat.ValueCase()) {
    case XStat::kUint64Value:
      return stat.UintValue();
    case XStat::kInt64Value:
      return static_cast<uint64_t>(std::max<int64_t>(0, stat.IntValue()));
    default:
      return 0;
  }
}

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_UTILS_COST_UTILS_H_
