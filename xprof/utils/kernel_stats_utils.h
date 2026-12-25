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

#ifndef XPROF_UTILS_KERNEL_STATS_UTILS_H_
#define XPROF_UTILS_KERNEL_STATS_UTILS_H_

#include <cstddef>
#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/types.h"
#include "plugin/xprof/protobuf/kernel_stats.pb.h"

namespace tensorflow {
namespace profiler {

// Populates kernel launch information from a kKernelDetails XStat.
void ParseKernelLaunchParams(absl::string_view xstat_kernel_details,
                             KernelReport* kernel);

// Returns true if kernel uses Tensor Cores. Unrecognised/unimplemented vendors
// return false.
bool IsKernelUsingTensorCore(absl::string_view kernel_name,
                             absl::string_view device_vendor);

// Returns true if operation is eligible to use TensorCores.
bool IsOpTensorCoreEligible(absl::string_view tf_op_name);

// Returns true if Einsum equation is eligible to use TensorCores.
bool IsEinsumTensorCoreEligible(absl::string_view equation);

// Less than comparator for Kernel Reports.
struct KernelReportLessThanComparator {
  bool operator()(const KernelReport& lhs, const KernelReport& rhs) const;
};

// Equal to comparator for Kernel Reports.
struct KernelReportEqualToComparator {
  bool operator()(const KernelReport& lhs, const KernelReport& rhs) const;
};

struct KernelReportValue {
  uint64_t total_duration_ns = 0;
  uint64_t min_duration_ns = 0;
  uint64_t max_duration_ns = 0;
  uint64_t occurrences = 0;
};

// Extracts aggregated timing and occurrence metrics from a KernelReport.
inline KernelReportValue KernelReportValueFromReport(
    const KernelReport& report) {
  KernelReportValue value;
  value.total_duration_ns = report.total_duration_ns();
  value.min_duration_ns = report.min_duration_ns();
  value.max_duration_ns = report.max_duration_ns();
  value.occurrences = report.occurrences();
  return value;
}

// Returns the block dimension at `index`, or 1 if absent (matching
// ParseKernelLaunchParams defaults). Hashing, equality, and ordering must all
// use this helper so KernelReportMap invariants hold.
inline uint32_t KernelBlockDim(const KernelReport& report, int index) {
  return index >= 0 && index < report.block_dim_size() ? report.block_dim(index)
                                                       : 1;
}

// Returns the grid dimension at `index`, or 1 if absent (matching
// ParseKernelLaunchParams defaults). Hashing, equality, and ordering must all
// use this helper so KernelReportMap invariants hold.
inline uint32_t KernelGridDim(const KernelReport& report, int index) {
  return index >= 0 && index < report.grid_dim_size() ? report.grid_dim(index)
                                                      : 1;
}

struct KernelKeyWrap {
  const KernelReport* key;

  template <typename H>
  friend H AbslHashValue(H h, KernelKeyWrap wrap) {
    // Kernel reports are grouped by these fields, hence they are used as
    // hashing criteria.
    // clang-format off
    return H::combine(
        std::move(h),
        wrap.key->is_kernel_using_tensor_core(),
        wrap.key->is_op_tensor_core_eligible(),
        KernelBlockDim(*wrap.key, 0),
        KernelBlockDim(*wrap.key, 1),
        KernelBlockDim(*wrap.key, 2),
        KernelGridDim(*wrap.key, 0),
        KernelGridDim(*wrap.key, 1),
        KernelGridDim(*wrap.key, 2),
        wrap.key->registers_per_thread(),
        wrap.key->static_shmem_bytes(),
        wrap.key->dynamic_shmem_bytes(),
        wrap.key->name(),
        wrap.key->op_name());
    // clang-format on
  }
};

struct KernelHash {
  size_t operator()(const KernelReport& key) const {
    return absl::Hash<KernelKeyWrap>()(KernelKeyWrap{&key});
  }
};

using KernelReportMap =
    absl::flat_hash_map<KernelReport, KernelReportValue, KernelHash,
                        KernelReportEqualToComparator>;

// Copies the top kernel reports with long kernel duration into the given
// KernelStatsDb.
void CopyTopKDurationKernelReportsToDb(const KernelReportMap& reports,
                                       KernelStatsDb* dst);

// Inserts or aggregates KernelReports into the given KernelReportMap.
void InsertOrUpdateKernelReport(const KernelReport& kernel,
                                const KernelReportValue& value,
                                KernelReportMap* dst);

// Aggregates values from one KernelReportMap into another.
void MergeKernelReports(const KernelReportMap& reports, KernelReportMap* dst);

// Kernel stats aggregated at TF operation level.
struct OpLevelKernelStats {
  // Whether op is eligible to use TensorCore.
  bool is_op_tensor_core_eligible = false;
  // The accumulated duration of all the kernels launched in this op.
  uint64_t total_duration_ns = 0;
  // The accumulated duration of all the kernels using TensorCore in this op.
  // If this value is not 0, at least one of the kernels launched by this op
  // is using TensorCore.
  uint64_t tensor_core_duration_ns = 0;
};

using KernelStatsByOpName =
    absl::flat_hash_map<absl::string_view, OpLevelKernelStats>;

// Groups KernelReport in <kernel_stats_db> by tensorflow operation name.
KernelStatsByOpName GroupKernelReportsByOpName(
    const KernelStatsDb& kernel_stats_db);

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_UTILS_KERNEL_STATS_UTILS_H_
