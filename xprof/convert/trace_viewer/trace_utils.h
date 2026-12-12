#ifndef THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_UTILS_H
#define THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_UTILS_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/log/check.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"

namespace tensorflow {
namespace profiler {

inline bool IsTpuCoreDeviceName(absl::string_view device_name) {
  constexpr absl::string_view kDeprecatedCoreName = "TensorNode";
  constexpr absl::string_view kDeprecatedCoreNameForCloud = "TPU Core";
  return absl::StrContains(device_name, ::tsl::profiler::kTpuPlanePrefix) ||
         absl::StrContains(device_name, kDeprecatedCoreName) ||
         absl::StrContains(device_name, kDeprecatedCoreNameForCloud);
}

inline bool MaybeTpuHostInterfaceDeviceName(absl::string_view device_name) {
  return absl::StrContains(device_name, "Host Interface");
}

inline bool IsTpuHbmDeviceName(absl::string_view device_name) {
  return absl::StrContains(device_name, "HBM");
}

inline bool IsTpuIciRouterDeviceName(absl::string_view device_name) {
  return absl::StrContains(device_name, "ICI Router");
}

inline bool MaybeTpuNonCoreDeviceName(absl::string_view device_name) {
  return absl::StrContains(device_name,
                           ::tsl::profiler::kTpuNonCorePlaneNamePrefix) &&
         (MaybeTpuHostInterfaceDeviceName(device_name) ||
          IsTpuHbmDeviceName(device_name) ||
          IsTpuIciRouterDeviceName(device_name));
}

inline bool IsHostThreadsDeviceName(absl::string_view device_name) {
  constexpr absl::string_view kDeprecatedHostThreads = "Host Threads";
  return absl::StrContains(device_name,
                           ::tsl::profiler::kHostThreadsPlaneName) ||
         absl::EndsWith(device_name, kDeprecatedHostThreads);
}

inline bool IsHostCpusDeviceName(absl::string_view device_name) {
  return absl::EndsWith(device_name, ::tsl::profiler::kHostCpusPlaneName);
}

inline bool IsGpuDeviceName(absl::string_view device_name) {
  return absl::StrContains(device_name, ::tsl::profiler::kGpuPlanePrefix) ||
         absl::StrContains(device_name, "Nvidia GPU") ||
         absl::StrContains(device_name, "NVIDIA GPU");
}

static constexpr int kMaxDevicesPerHost = 1000;

inline constexpr uint32_t kFirstThreadPoolDeviceId =
    ::tsl::profiler::kHostThreadsDeviceId + 1;
inline constexpr uint32_t kHostCpusDeviceId = kMaxDevicesPerHost - 1;
inline constexpr uint32_t kLastThreadPoolDeviceId = kHostCpusDeviceId - 1;
static_assert(kFirstThreadPoolDeviceId < kLastThreadPoolDeviceId);

inline constexpr uint32_t MaxThreadPoolsPerHost() {
  return kLastThreadPoolDeviceId - kFirstThreadPoolDeviceId + 1;
}

inline uint32_t HostThreadsProcessId(int host_id) {
  return static_cast<uint32_t>(host_id) * kMaxDevicesPerHost +
         ::tsl::profiler::kHostThreadsDeviceId;
}

inline uint32_t HostThreadPoolProcessId(int host_id, int n) {
  const uint32_t thread_pool_pid = kFirstThreadPoolDeviceId + n;
  DCHECK_LE(thread_pool_pid, kLastThreadPoolDeviceId);
  return static_cast<uint32_t>(host_id) * kMaxDevicesPerHost + thread_pool_pid;
}

inline uint32_t HostCpusProcessId(int host_id) {
  return static_cast<uint32_t>(host_id) * kMaxDevicesPerHost +
         kHostCpusDeviceId;
}

inline int ProcessHostId(uint32_t pid) {
  return static_cast<int>(pid / kMaxDevicesPerHost);
}

// Host thread identifier and resource display name for thread-pool grouping.
struct HostThread {
  uint64_t tid = 0;
  // Non-owning view into the caller's thread name storage.
  absl::string_view name;
};

// Distinct thread pool name and member count for pool selection.
struct HostThreadPoolCount {
  // Non-owning view into the caller's pool name storage.
  absl::string_view name;
  size_t count = 0;
};

// Virtual process assigned to a multi-thread host thread pool so threads from
// the same pool render in a dedicated Trace Viewer process track group.
struct HostThreadPool {
  uint32_t pid = 0;
  std::string name;
  std::vector<uint64_t> tids;
};

// Result of partitioning a host or subprocess CPU plane's threads into
// dedicated thread-pool virtual processes and a fallback default process.
struct HostThreadPoolPartition {
  uint32_t default_pid = 0;
  std::vector<HostThreadPool> pools;
  int pids_used = 1;
};

// Returns the logical group key for a host thread `resource_name` formatted as
// `<thread_name>/<tid>[[:-]<suffix>]`. The returned view aliases
// `resource_name`.
absl::string_view GetThreadPoolName(
    absl::string_view resource_name ABSL_ATTRIBUTE_LIFETIME_BOUND);

// Returns up to `max_pools` multi-thread (> 1) pool names from `pool_counts`
// in alphabetical order, retaining the largest pools on overflow.
std::vector<std::string> SelectHostThreadPoolNames(
    absl::Span<const HostThreadPoolCount> pool_counts, size_t max_pools);

// Partitions `threads` from a host or subprocess CPU plane on `host_id` into
// multi-thread pool virtual processes and a fallback `default_pid`.
HostThreadPoolPartition PartitionHostThreadsByPool(
    int host_id, int pid_offset, absl::Span<const HostThread> threads);

// Returns the `" [<pid>]"` suffix if `name` ends with a bracketed subprocess
// identifier, or `std::nullopt` otherwise. The returned view aliases `name`.
inline std::optional<absl::string_view> HostThreadsSubprocessSuffix(
    absl::string_view name ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  const size_t pos = name.rfind(" [");
  if (pos == absl::string_view::npos || !absl::EndsWith(name, "]")) {
    return std::nullopt;
  }
  absl::string_view pid = name.substr(pos + 2, name.size() - pos - 3);
  if (absl::StartsWith(pid, "-")) pid.remove_prefix(1);
  if (pid.empty() || !absl::c_all_of(pid, [](unsigned char c) {
        return absl::ascii_isdigit(c);
      })) {
    return std::nullopt;
  }
  return name.substr(pos);
}

// Returns whether `device_name` identifies a subprocess host-threads process
// (e.g. `<host> /host:CPU [<pid>]`).
inline bool IsSubprocessHostThreadsDeviceName(absl::string_view device_name) {
  const std::optional<absl::string_view> suffix =
      HostThreadsSubprocessSuffix(device_name);
  return suffix.has_value() && IsHostThreadsDeviceName(device_name.substr(
                                   0, device_name.size() - suffix->size()));
}

}  // namespace profiler
}  // namespace tensorflow

#endif  // THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_TRACE_UTILS_H
