#include "xprof/convert/trace_viewer/trace_utils.h"

#include <gtest/gtest.h>

namespace tensorflow {
namespace profiler {
namespace {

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
  EXPECT_TRUE(IsGpuDeviceName("nvidia gpu"));
  EXPECT_FALSE(IsGpuDeviceName("host0 /device:TPU:0"));
  EXPECT_FALSE(IsGpuDeviceName("host0 /host:CPU"));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
