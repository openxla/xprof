#include "xprof/convert/trace_viewer/trace_utils.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

constexpr int kHostId = 10;

TEST(TraceUtilsTest, IsTpuCoreDeviceNameTest) {
  EXPECT_TRUE(IsTpuCoreDeviceName("/device:TPU:0"));
  EXPECT_TRUE(IsTpuCoreDeviceName("TensorNode"));
  EXPECT_TRUE(IsTpuCoreDeviceName("TPU Core"));
  EXPECT_FALSE(IsTpuCoreDeviceName("GPU"));
  EXPECT_FALSE(IsTpuCoreDeviceName("Host Interface"));
}

TEST(TraceUtilsTest, MaybeTpuHostInterfaceDeviceNameTest) {
  EXPECT_TRUE(MaybeTpuHostInterfaceDeviceName("TPU v2 Host Interface"));
  EXPECT_FALSE(MaybeTpuHostInterfaceDeviceName("TPU v2"));
}

TEST(TraceUtilsTest, IsTpuHbmDeviceNameTest) {
  EXPECT_TRUE(IsTpuHbmDeviceName("TPU v2 HBM"));
  EXPECT_FALSE(IsTpuHbmDeviceName("TPU v2"));
}

TEST(TraceUtilsTest, IsTpuIciRouterDeviceNameTest) {
  EXPECT_TRUE(IsTpuIciRouterDeviceName("TPU v2 ICI Router"));
  EXPECT_FALSE(IsTpuIciRouterDeviceName("TPU v2"));
}

TEST(TraceUtilsTest, MaybeTpuNonCoreDeviceNameTest) {
  EXPECT_TRUE(MaybeTpuNonCoreDeviceName("#Chip TPU Non-Core HBM"));
  EXPECT_TRUE(MaybeTpuNonCoreDeviceName("#Chip TPU Non-Core Host Interface"));
  EXPECT_TRUE(MaybeTpuNonCoreDeviceName("#Chip TPU Non-Core ICI Router"));
  EXPECT_FALSE(MaybeTpuNonCoreDeviceName("TPU v2"));
  EXPECT_FALSE(MaybeTpuNonCoreDeviceName("TPU Non-Core Other"));
}

TEST(TraceUtilsTest, IsHostThreadsDeviceNameTest) {
  EXPECT_TRUE(IsHostThreadsDeviceName("host0 /host:CPU"));
  EXPECT_TRUE(IsHostThreadsDeviceName("host0 /host:CPU [1234]"));
  EXPECT_TRUE(IsHostThreadsDeviceName("/host:CPU"));
  EXPECT_TRUE(IsHostThreadsDeviceName("host0 Host Threads"));
  EXPECT_FALSE(IsHostThreadsDeviceName("host0 /device:GPU:0"));
  EXPECT_FALSE(IsHostThreadsDeviceName("host0 Host CPUs"));
}

TEST(TraceUtilsTest, IsHostCpusDeviceNameTest) {
  EXPECT_TRUE(IsHostCpusDeviceName("host0 Host CPUs"));
  EXPECT_FALSE(IsHostCpusDeviceName("host0 /host:CPU"));
}

TEST(TraceUtilsTest, IsGpuDeviceNameTest) {
  EXPECT_TRUE(IsGpuDeviceName("host0 /device:GPU:0"));
  EXPECT_TRUE(IsGpuDeviceName("Nvidia GPU (Hopper)"));
  EXPECT_TRUE(IsGpuDeviceName("NVIDIA GPU"));
  EXPECT_FALSE(IsGpuDeviceName("host0 /device:TPU:0"));
  EXPECT_FALSE(IsGpuDeviceName("host0 /host:CPU"));
}

TEST(TraceUtilsTest, GetThreadPoolNameParsesPoolAndNonPoolThreadNames) {
  EXPECT_EQ(GetThreadPoolName("pjrt-tpu-tasks-0/101"), "pjrt-tpu-tasks");
  EXPECT_EQ(GetThreadPoolName("gpu_thread_pool_3/102-derived"),
            "gpu_thread_pool");
  EXPECT_EQ(GetThreadPoolName("worker-2/103:-derived"), "worker");
  EXPECT_EQ(GetThreadPoolName("main_thread/100"), "main_thread");
  EXPECT_EQ(GetThreadPoolName("a/b/123-foo/456"), "a/b/123-foo");
  EXPECT_EQ(GetThreadPoolName("a/123-foo/bar"), "a");
  EXPECT_EQ(GetThreadPoolName("foo-1-2/99"), "foo-1");
  EXPECT_EQ(GetThreadPoolName("unformatted_thread_name"), "");
  EXPECT_EQ(GetThreadPoolName("foo/123bar"), "");
  EXPECT_EQ(GetThreadPoolName("foo/123:bar"), "");
  EXPECT_EQ(GetThreadPoolName("/123"), "");
  EXPECT_EQ(GetThreadPoolName("-123/456"), "");
  EXPECT_EQ(GetThreadPoolName("worker-0/123\nextra"), "");
}

TEST(TraceUtilsTest, SelectHostThreadPoolNamesFiltersSortsAndCaps) {
  const std::vector<HostThreadPoolCount> counts = {
      {.name = "", .count = 5},        {.name = "solo", .count = 1},
      {.name = "tie_b", .count = 2},   {.name = "tie_a", .count = 2},
      {.name = "biggest", .count = 4},
  };
  EXPECT_THAT(SelectHostThreadPoolNames(counts, /*max_pools=*/3),
              ElementsAre("", "biggest", "tie_a"));
  EXPECT_THAT(SelectHostThreadPoolNames(counts, /*max_pools=*/2),
              ElementsAre("", "biggest"));
  EXPECT_THAT(SelectHostThreadPoolNames(counts, /*max_pools=*/0),
              ElementsAre());

  const std::vector<HostThreadPoolCount> single_empty = {
      {.name = "", .count = 5},
  };
  EXPECT_THAT(SelectHostThreadPoolNames(single_empty, /*max_pools=*/2),
              ElementsAre());

  const std::vector<HostThreadPoolCount> single_named = {
      {.name = "worker", .count = 4},
  };
  EXPECT_THAT(SelectHostThreadPoolNames(single_named, /*max_pools=*/2),
              ElementsAre());
}

TEST(TraceUtilsTest, PartitionHostThreadsByPoolExtractsMultiThreadPoolsSorted) {
  const std::vector<HostThread> threads = {
      {.tid = 1, .name = "main/1"},
      {.tid = 2, .name = "beta_pool-0/2"},
      {.tid = 3, .name = "beta_pool-1/3"},
      {.tid = 4, .name = "alpha_pool_0/4"},
      {.tid = 5, .name = "alpha_pool_1/5"},
  };

  HostThreadPoolPartition main_partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, threads);
  EXPECT_EQ(main_partition.default_pid, HostThreadsProcessId(kHostId));
  EXPECT_EQ(main_partition.pids_used, 3);
  ASSERT_EQ(main_partition.pools.size(), 2);
  EXPECT_EQ(main_partition.pools[0].name, "alpha_pool");
  EXPECT_EQ(main_partition.pools[0].pid, HostThreadPoolProcessId(kHostId, 0));
  EXPECT_THAT(main_partition.pools[0].tids, UnorderedElementsAre(4, 5));
  EXPECT_EQ(main_partition.pools[1].name, "beta_pool");
  EXPECT_EQ(main_partition.pools[1].pid, HostThreadPoolProcessId(kHostId, 1));
  EXPECT_THAT(main_partition.pools[1].tids, UnorderedElementsAre(2, 3));

  const std::vector<HostThread> subprocess_threads = {
      {.tid = 10, .name = "sub_main/10"},
      {.tid = 11, .name = "sub_worker-0/11"},
      {.tid = 12, .name = "sub_worker-1/12"},
  };
  HostThreadPoolPartition sub_partition = PartitionHostThreadsByPool(
      kHostId, /*pid_offset=*/main_partition.pids_used, subprocess_threads);
  EXPECT_EQ(sub_partition.default_pid,
            HostThreadPoolProcessId(kHostId, main_partition.pids_used - 1));
  EXPECT_EQ(sub_partition.pids_used, 2);
  ASSERT_EQ(sub_partition.pools.size(), 1);
  EXPECT_EQ(sub_partition.pools[0].name, "sub_worker");
  EXPECT_EQ(sub_partition.pools[0].pid,
            HostThreadPoolProcessId(kHostId, main_partition.pids_used));
  EXPECT_THAT(sub_partition.pools[0].tids, UnorderedElementsAre(11, 12));
}

TEST(TraceUtilsTest,
     PartitionHostThreadsByPoolCapsAtMaxPoolsBySizeAndTieBreaksByName) {
  const uint32_t max_pools = MaxThreadPoolsPerHost();
  std::vector<std::string> owned_names;
  owned_names.reserve(max_pools * 3 + 16);
  uint64_t next_tid = 1;
  auto add_pool = [&](absl::string_view pool_name, int count) {
    for (int i = 0; i < count; ++i) {
      const uint64_t tid = next_tid++;
      owned_names.push_back(absl::StrFormat("%s-%d/%u", pool_name, i, tid));
    }
  };

  // 1 largest pool (size 4), `max_pools - 2` medium pools (size 3), and 3 tied
  // size-2 pools competing for the single remaining slot ("tie_a" wins over
  // "tie_b" and "tie_c" by alphabetical tie-breaking), plus a singleton thread.
  add_pool("zzz_largest", 4);
  for (uint32_t i = 0; i < max_pools - 2; ++i) {
    add_pool(absl::StrFormat("mid_%03u", i), 3);
  }
  add_pool("tie_c", 2);
  add_pool("tie_a", 2);
  add_pool("tie_b", 2);
  owned_names.push_back(absl::StrFormat("singleton/%u", next_tid++));

  std::vector<HostThread> threads;
  threads.reserve(owned_names.size());
  for (size_t i = 0; i < owned_names.size(); ++i) {
    threads.push_back(
        {.tid = static_cast<uint64_t>(i + 1), .name = owned_names[i]});
  }

  const HostThreadPoolPartition partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, threads);
  ASSERT_EQ(partition.pools.size(), max_pools);
  EXPECT_EQ(partition.pids_used, static_cast<int>(max_pools) + 1);
  EXPECT_EQ(partition.pools.front().name, "mid_000");
  EXPECT_EQ(partition.pools[max_pools - 2].name, "tie_a");
  EXPECT_EQ(partition.pools.back().name, "zzz_largest");
  EXPECT_EQ(partition.pools.back().tids.size(), 4u);
}

TEST(TraceUtilsTest,
     PartitionHostThreadsByPoolRetainsEmptyPoolWithMultipleGroups) {
  const std::vector<HostThread> only_unformatted = {
      {.tid = 1, .name = "unformatted_a"},
      {.tid = 2, .name = "unformatted_b"},
  };
  const HostThreadPoolPartition single_empty_partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, only_unformatted);
  EXPECT_EQ(single_empty_partition.pids_used, 1);
  EXPECT_TRUE(single_empty_partition.pools.empty());

  const std::vector<HostThread> unformatted_with_singleton = {
      {.tid = 1, .name = "unformatted_a"},
      {.tid = 2, .name = "unformatted_b"},
      {.tid = 3, .name = "solo/3"},
  };
  const HostThreadPoolPartition singleton_partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0,
                                 unformatted_with_singleton);
  EXPECT_EQ(singleton_partition.pids_used, 2);
  ASSERT_EQ(singleton_partition.pools.size(), 1u);
  EXPECT_EQ(singleton_partition.pools[0].name, "");
  EXPECT_EQ(singleton_partition.pools[0].pid,
            HostThreadPoolProcessId(kHostId, 0));
  EXPECT_THAT(singleton_partition.pools[0].tids, UnorderedElementsAre(1, 2));

  const std::vector<HostThread> with_valid_pool = {
      {.tid = 1, .name = "unformatted_a"},
      {.tid = 2, .name = "unformatted_b"},
      {.tid = 3, .name = "worker-0/3"},
      {.tid = 4, .name = "worker-1/4"},
  };
  const HostThreadPoolPartition partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, with_valid_pool);
  EXPECT_EQ(partition.pids_used, 3);
  ASSERT_EQ(partition.pools.size(), 2u);
  EXPECT_EQ(partition.pools[0].name, "");
  EXPECT_EQ(partition.pools[0].pid, HostThreadPoolProcessId(kHostId, 0));
  EXPECT_THAT(partition.pools[0].tids, UnorderedElementsAre(1, 2));
  EXPECT_EQ(partition.pools[1].name, "worker");
  EXPECT_EQ(partition.pools[1].pid, HostThreadPoolProcessId(kHostId, 1));
  EXPECT_THAT(partition.pools[1].tids, UnorderedElementsAre(3, 4));
}

TEST(TraceUtilsTest, PartitionHostThreadsByPoolEarlyReturnBranches) {
  const HostThreadPoolPartition empty_threads =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, {});
  EXPECT_EQ(empty_threads.default_pid, HostThreadsProcessId(kHostId));
  EXPECT_EQ(empty_threads.pids_used, 1);
  EXPECT_TRUE(empty_threads.pools.empty());

  const std::vector<HostThread> single_thread = {
      {.tid = 1, .name = "worker-0/1"},
  };
  const HostThreadPoolPartition one_thread =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, single_thread);
  EXPECT_EQ(one_thread.default_pid, HostThreadsProcessId(kHostId));
  EXPECT_EQ(one_thread.pids_used, 1);
  EXPECT_TRUE(one_thread.pools.empty());

  const std::vector<HostThread> single_pool_threads = {
      {.tid = 1, .name = "worker-0/1"},
      {.tid = 2, .name = "worker-1/2"},
  };
  const HostThreadPoolPartition single_pool = PartitionHostThreadsByPool(
      kHostId, /*pid_offset=*/0, single_pool_threads);
  EXPECT_EQ(single_pool.default_pid, HostThreadsProcessId(kHostId));
  EXPECT_EQ(single_pool.pids_used, 1);
  EXPECT_TRUE(single_pool.pools.empty());

  const std::vector<HostThread> multi_pool_threads = {
      {.tid = 1, .name = "alpha-0/1"},
      {.tid = 2, .name = "alpha-1/2"},
      {.tid = 3, .name = "beta-0/3"},
      {.tid = 4, .name = "beta-1/4"},
  };
  const HostThreadPoolPartition overflow = PartitionHostThreadsByPool(
      kHostId,
      /*pid_offset=*/static_cast<int>(MaxThreadPoolsPerHost()),
      multi_pool_threads);
  EXPECT_EQ(overflow.default_pid, HostThreadsProcessId(kHostId));
  EXPECT_EQ(overflow.pids_used, 1);
  EXPECT_TRUE(overflow.pools.empty());
}

TEST(TraceUtilsTest, SubprocessHostThreadsDeviceNameParsing) {
  EXPECT_EQ(HostThreadsSubprocessSuffix("/host:CPU [42]"), " [42]");
  EXPECT_EQ(HostThreadsSubprocessSuffix("/host:CPU [-1]"), " [-1]");
  EXPECT_EQ(HostThreadsSubprocessSuffix("/host:python-tracer [99]"), " [99]");
  EXPECT_FALSE(HostThreadsSubprocessSuffix("/host:CPU").has_value());
  EXPECT_FALSE(HostThreadsSubprocessSuffix("/host:CPU [42").has_value());
  EXPECT_FALSE(HostThreadsSubprocessSuffix("/host:CPU []").has_value());
  EXPECT_FALSE(HostThreadsSubprocessSuffix("/host:CPU [-]").has_value());
  EXPECT_FALSE(HostThreadsSubprocessSuffix("/host:CPU [worker]").has_value());
  EXPECT_FALSE(
      HostThreadsSubprocessSuffix("/host:CPU [42] extra]").has_value());

  EXPECT_TRUE(IsSubprocessHostThreadsDeviceName("host0 /host:CPU [42]"));
  EXPECT_TRUE(IsSubprocessHostThreadsDeviceName("host0 Host Threads [42]"));
  EXPECT_FALSE(IsSubprocessHostThreadsDeviceName("host0 /host:CPU"));
  EXPECT_FALSE(IsSubprocessHostThreadsDeviceName("host0 /host:CPU []"));
  EXPECT_FALSE(IsSubprocessHostThreadsDeviceName("host0 /host:CPU [worker]"));
  EXPECT_FALSE(
      IsSubprocessHostThreadsDeviceName("host0 /host:CPU [42] extra]"));
  EXPECT_FALSE(
      IsSubprocessHostThreadsDeviceName("host0 /host:python-tracer [42]"));
  EXPECT_FALSE(IsSubprocessHostThreadsDeviceName("host0 /device:TPU:0 [42]"));
}

TEST(TraceUtilsTest, PartitionHostThreadsByPoolKeeps64BitThreadIds) {
  constexpr uint64_t kHighTidA = (uint64_t{1} << 32) | 5;
  constexpr uint64_t kHighTidB = (uint64_t{2} << 32) | 5;
  const std::vector<HostThread> threads = {
      {.tid = kHighTidA, .name = "pool_0/5"},
      {.tid = kHighTidB, .name = "pool_1/5"},
      {.tid = 7, .name = "main/7"},
  };
  const HostThreadPoolPartition partition =
      PartitionHostThreadsByPool(kHostId, /*pid_offset=*/0, threads);
  ASSERT_THAT(partition.pools, ::testing::SizeIs(1));
  EXPECT_EQ(partition.pools[0].name, "pool");
  EXPECT_THAT(partition.pools[0].tids,
              UnorderedElementsAre(kHighTidA, kHighTidB));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
