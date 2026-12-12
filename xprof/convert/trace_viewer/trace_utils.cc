/* Copyright 2026 The OpenXLA Authors.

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

#include "xprof/convert/trace_viewer/trace_utils.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace tensorflow {
namespace profiler {

absl::string_view GetThreadPoolName(absl::string_view resource_name) {
  if (absl::StrContains(resource_name, '\n')) return "";

  // Match `<thread_name>/<thread_id>[:?-derived_line_name]` greedily from the
  // rightmost valid `/`.
  absl::string_view thread_name;
  bool matched = false;
  for (size_t slash = resource_name.rfind('/');
       slash != absl::string_view::npos;
       slash = slash == 0 ? absl::string_view::npos
                          : resource_name.rfind('/', slash - 1)) {
    absl::string_view tail = resource_name.substr(slash + 1);
    size_t digit_end = 0;
    while (digit_end < tail.size() &&
           absl::ascii_isdigit(static_cast<unsigned char>(tail[digit_end]))) {
      ++digit_end;
    }
    if (digit_end == 0) continue;
    absl::string_view suffix = tail.substr(digit_end);
    if (suffix.empty() || absl::StartsWith(suffix, "-") ||
        absl::StartsWith(suffix, ":-")) {
      thread_name = resource_name.substr(0, slash);
      matched = true;
      break;
    }
  }
  if (!matched) return "";

  // Strip a trailing `[-_]<ordinal>` from `<thread_name>` so numbered worker
  // threads group under their shared pool name.
  size_t digit_start = thread_name.size();
  while (digit_start > 0 && absl::ascii_isdigit(static_cast<unsigned char>(
                                thread_name[digit_start - 1]))) {
    --digit_start;
  }
  if (digit_start < thread_name.size() && digit_start > 0 &&
      (thread_name[digit_start - 1] == '-' ||
       thread_name[digit_start - 1] == '_')) {
    return thread_name.substr(0, digit_start - 1);
  }
  return thread_name;
}

std::vector<std::string> SelectHostThreadPoolNames(
    absl::Span<const HostThreadPoolCount> pool_counts, size_t max_pools) {
  if (max_pools == 0 || pool_counts.size() <= 1) return {};
  std::vector<HostThreadPoolCount> candidates;
  candidates.reserve(pool_counts.size());
  for (const HostThreadPoolCount& entry : pool_counts) {
    if (entry.count > 1) {
      candidates.push_back(entry);
    }
  }
  if (candidates.size() > max_pools) {
    absl::c_partial_sort(
        candidates, candidates.begin() + max_pools,
        [](const HostThreadPoolCount& a, const HostThreadPoolCount& b) {
          return a.count != b.count ? a.count > b.count : a.name < b.name;
        });
    candidates.resize(max_pools);
  }
  absl::c_sort(candidates,
               [](const HostThreadPoolCount& a, const HostThreadPoolCount& b) {
                 return a.name < b.name;
               });
  std::vector<std::string> selected;
  selected.reserve(candidates.size());
  for (const HostThreadPoolCount& entry : candidates) {
    selected.emplace_back(entry.name);
  }
  return selected;
}

HostThreadPoolPartition PartitionHostThreadsByPool(
    int host_id, int pid_offset, absl::Span<const HostThread> threads) {
  DCHECK_GE(pid_offset, 0);
  const int max_pools_per_host = static_cast<int>(MaxThreadPoolsPerHost());
  HostThreadPoolPartition partition;
  partition.default_pid = (pid_offset > 0 && pid_offset < max_pools_per_host)
                              ? HostThreadPoolProcessId(host_id, pid_offset - 1)
                              : HostThreadsProcessId(host_id);
  if (threads.size() <= 1 || pid_offset >= max_pools_per_host) {
    return partition;
  }

  absl::flat_hash_map<absl::string_view, std::vector<uint64_t>> groups;
  for (const HostThread& thread : threads) {
    groups[GetThreadPoolName(thread.name)].push_back(thread.tid);
  }
  if (groups.size() <= 1) {
    return partition;
  }

  std::vector<HostThreadPoolCount> pool_counts;
  pool_counts.reserve(groups.size());
  for (const auto& [name, tids] : groups) {
    pool_counts.push_back({.name = name, .count = tids.size()});
  }
  std::vector<std::string> pool_names = SelectHostThreadPoolNames(
      pool_counts, static_cast<size_t>(max_pools_per_host - pid_offset));
  partition.pools.reserve(pool_names.size());
  for (size_t i = 0; i < pool_names.size(); ++i) {
    std::string& pool_name = pool_names[i];
    std::vector<uint64_t> tids = std::move(groups[pool_name]);
    partition.pools.push_back(HostThreadPool{
        .pid =
            HostThreadPoolProcessId(host_id, static_cast<int>(i) + pid_offset),
        .name = std::move(pool_name),
        .tids = std::move(tids),
    });
  }
  partition.pids_used = 1 + static_cast<int>(partition.pools.size());
  return partition;
}

}  // namespace profiler
}  // namespace tensorflow
