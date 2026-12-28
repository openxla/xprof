/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/utils/cost_utils.h"

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatVisitor;

template <typename ValueT>
uint64_t ReadNonNegativeStatValue(ValueT value) {
  XPlane raw_plane;
  XPlaneBuilder plane(&raw_plane);
  const XStatMetadata* stat_metadata = plane.GetOrCreateStatMetadata("cost");
  plane.AddStatValue(*stat_metadata, value);
  XPlaneVisitor visitor(&raw_plane);
  return NonNegativeIntOrUintValue(XStatVisitor(&visitor, &raw_plane.stats(0)));
}

TEST(CostUtilsTest, ValidHloCostClampsNegativeValuesAndPreservesNonNegative) {
  EXPECT_EQ(ValidHloCost(std::numeric_limits<int64_t>::min()), 0);
  EXPECT_EQ(ValidHloCost(-19), 0);
  EXPECT_EQ(ValidHloCost(-2), 0);
  EXPECT_EQ(ValidHloCost(-1), 0);
  EXPECT_EQ(ValidHloCost(0), 0);
  EXPECT_EQ(ValidHloCost(1), 1);
  EXPECT_EQ(ValidHloCost(42), 42);
  EXPECT_EQ(ValidHloCost(std::numeric_limits<int64_t>::max()),
            std::numeric_limits<int64_t>::max());
}

TEST(CostUtilsTest, NonNegativeIntOrUintValueClampsNegativeInt64) {
  EXPECT_EQ(ReadNonNegativeStatValue(std::numeric_limits<int64_t>::min()), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(int64_t{-19}), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(int64_t{-1}), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(int64_t{0}), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(int64_t{1}), 1);
  EXPECT_EQ(ReadNonNegativeStatValue(int64_t{42}), 42);
  EXPECT_EQ(ReadNonNegativeStatValue(std::numeric_limits<int64_t>::max()),
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
}

TEST(CostUtilsTest, NonNegativeIntOrUintValuePreservesFullUint64Range) {
  constexpr uint64_t kAboveInt64Max =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1;
  EXPECT_EQ(ReadNonNegativeStatValue(uint64_t{0}), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(uint64_t{42}), 42);
  EXPECT_EQ(ReadNonNegativeStatValue(kAboveInt64Max), kAboveInt64Max);
  EXPECT_EQ(ReadNonNegativeStatValue(std::numeric_limits<uint64_t>::max()),
            std::numeric_limits<uint64_t>::max());
}

TEST(CostUtilsTest, NonNegativeIntOrUintValueReturnsZeroForNonIntegerStats) {
  EXPECT_EQ(ReadNonNegativeStatValue(3.5), 0);
  EXPECT_EQ(ReadNonNegativeStatValue(-3.5), 0);
  EXPECT_EQ(ReadNonNegativeStatValue("42"), 0);

  XPlane raw_plane;
  XPlaneBuilder plane(&raw_plane);
  const XStatMetadata* stat_metadata = plane.GetOrCreateStatMetadata("empty");
  XStat* empty_stat = raw_plane.add_stats();
  empty_stat->set_metadata_id(stat_metadata->id());
  XPlaneVisitor visitor(&raw_plane);
  ASSERT_EQ(empty_stat->value_case(), XStat::VALUE_NOT_SET);
  EXPECT_EQ(NonNegativeIntOrUintValue(XStatVisitor(&visitor, empty_stat)), 0);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
