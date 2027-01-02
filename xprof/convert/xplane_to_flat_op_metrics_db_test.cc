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

#include "xprof/convert/xplane_to_flat_op_metrics_db.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/xplane_to_op_metrics_db.h"
#include "plugin/xprof/protobuf/flat_op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/xprof_gpu_cost_analysis.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::Eq;
using ::testing::SizeIs;
using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;

class XPlaneToFlatOpMetricsDbTest : public ::testing::Test {
 protected:
  void SetUp() override {
    xplane_ = std::make_unique<XPlane>();
    plane_builder_ = std::make_unique<XPlaneBuilder>(xplane_.get());
  }

  std::unique_ptr<XPlane> xplane_;
  std::unique_ptr<XPlaneBuilder> plane_builder_;

  // Helper to add a module event to the plane.
  // Now explicitly sets kDeviceOffsetPs and kDeviceDurationPs in picoseconds.
  XEventBuilder AddModuleEvent(XLineBuilder& line, const std::string& name,
                               int64_t start_ns, int64_t duration_ns,
                               uint64_t offload_core_id, uint64_t tc_start_id) {
    XEventBuilder builder =
        line.AddEvent(*plane_builder_->GetOrCreateEventMetadata(name));
    builder.SetTimestampNs(start_ns);
    builder.SetDurationNs(duration_ns);

    // Set explicit device stats to avoid fallback issues.
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceOffsetPs)),
                         start_ns * 1000);
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceDurationPs)),
                         duration_ns * 1000);

    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kOffloadCoreId)),
                         offload_core_id);
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kTcOffloadStartId)),
                         tc_start_id);
    return builder;
  }

  // Helper to add an HLO op event to the plane.
  // Now explicitly sets kDeviceOffsetPs and kDeviceDurationPs in picoseconds.
  XEventBuilder AddHloOpEvent(XLineBuilder& line, const std::string& name,
                              int64_t start_ns, int64_t duration_ns,
                              uint64_t program_id, uint64_t symbol_id) {
    XEventBuilder builder =
        line.AddEvent(*plane_builder_->GetOrCreateEventMetadata(name));
    builder.SetTimestampNs(start_ns);
    builder.SetDurationNs(duration_ns);

    // Set explicit device stats to avoid fallback issues.
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceOffsetPs)),
                         start_ns * 1000);
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceDurationPs)),
                         duration_ns * 1000);

    tsl::profiler::XStatsBuilder<XEventMetadata> event_metadata(
        plane_builder_->GetOrCreateEventMetadata(name), plane_builder_.get());
    event_metadata.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                    GetStatTypeStr(StatType::kProgramId)),
                                program_id);
    event_metadata.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                    GetStatTypeStr(StatType::kSymbolId)),
                                symbol_id);
    return builder;
  }

  // Helper to add a step event to the plane.
  XEventBuilder AddStepEvent(XLineBuilder* line, const std::string& name,
                             int64_t start_ns, int64_t duration_ns) {
    XEventBuilder builder =
        line->AddEvent(*plane_builder_->GetOrCreateEventMetadata(name));
    builder.SetTimestampNs(start_ns);
    builder.SetDurationNs(duration_ns);

    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceOffsetPs)),
                         start_ns * 1000);
    builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                             GetStatTypeStr(StatType::kDeviceDurationPs)),
                         duration_ns * 1000);
    return builder;
  }
};

// Test Case 1: Empty XPlane should result in an empty metrics map.
TEST_F(XPlaneToFlatOpMetricsDbTest, EmptyPlane) {
  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  EXPECT_THAT(sparse_core_metrics_map, SizeIs(0));
}

// Test Case 2: A single module with a single operation.
TEST_F(XPlaneToFlatOpMetricsDbTest, SingleModuleSingleOp) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event.
  AddModuleEvent(module_line, "Module1", 1000, 500, 0, 123);

  // Add one op event that falls within the module's timespan.
  AddHloOpEvent(op_line, "Op1", 1100, 200, 1, 2);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  // We expect one entry in the map for key (0, 123).
  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  auto it = sparse_core_metrics_map.find({0, 123});
  ASSERT_NE(it, sparse_core_metrics_map.end());

  const FlatOpMetricsDb& db = it->second;
  // Expect Op1 and IDLE.
  ASSERT_THAT(db.op_instances(), SizeIs(2));

  const FlatOpMetrics& op1 = db.op_instances(0);
  EXPECT_THAT(op1.hlo_name(), Eq("Op1"));
  EXPECT_THAT(op1.time_ps(), Eq(200000));  // 200 ns to ps
  EXPECT_THAT(op1.self_time_ps(), Eq(200000));
  EXPECT_THAT(op1.core_type(), Eq(FlatOpMetrics::SPARSE_CORE));

  const FlatOpMetrics& idle = db.op_instances(1);
  EXPECT_THAT(idle.hlo_name(), Eq("IDLE"));
  EXPECT_THAT(idle.time_ps(),
              Eq(300000));  // Total (500) - Op (200) = 300 ns = 300000 ps
}

// Test Case 3: Multiple modules should be separated correctly.
TEST_F(XPlaneToFlatOpMetricsDbTest, MultipleModules) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Module 1: Core 0, Start ID 123
  AddModuleEvent(module_line, "Module1", 1000, 500, 0, 123);
  // Module 2: Core 1, Start ID 456
  AddModuleEvent(module_line, "Module2", 2000, 600, 1, 456);

  // Op for Module 1
  AddHloOpEvent(op_line, "Op1", 1100, 100, 1, 2);
  // Op for Module 2
  AddHloOpEvent(op_line, "Op2", 2100, 150, 1, 3);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(2));

  // Check Module 1
  {
    auto it = sparse_core_metrics_map.find({0, 123});
    ASSERT_NE(it, sparse_core_metrics_map.end());
    const FlatOpMetricsDb& db = it->second;
    ASSERT_THAT(db.op_instances(), SizeIs(2));
    EXPECT_THAT(db.op_instances(0).hlo_name(), Eq("Op1"));
    EXPECT_THAT(db.op_instances(1).hlo_name(), Eq("IDLE"));
    EXPECT_THAT(db.op_instances(1).time_ps(),
                Eq(400000));  // 500 - 100 = 400 ns
  }

  // Check Module 2
  {
    auto it = sparse_core_metrics_map.find({1, 456});
    ASSERT_NE(it, sparse_core_metrics_map.end());
    const FlatOpMetricsDb& db = it->second;
    ASSERT_THAT(db.op_instances(), SizeIs(2));
    EXPECT_THAT(db.op_instances(0).hlo_name(), Eq("Op2"));
    EXPECT_THAT(db.op_instances(1).hlo_name(), Eq("IDLE"));
    EXPECT_THAT(db.op_instances(1).time_ps(),
                Eq(450000));  // 600 - 150 = 450 ns
  }
}

// Test Case 4: Nested operations to verify topological sort and self-time.
TEST_F(XPlaneToFlatOpMetricsDbTest, NestedOpsAndTopologicalSort) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event.
  AddModuleEvent(module_line, "Module1", 1000, 1000, 0, 123);

  // Add nested op events.
  // Parent Op: spans from 1100 to 1600 (duration 500)
  AddHloOpEvent(op_line, "ParentOp", 1100, 500, 1, 10);

  // Child Op 1: spans from 1200 to 1300 (duration 100). Nested in ParentOp.
  AddHloOpEvent(op_line, "ChildOp1", 1200, 100, 1, 11);

  // Child Op 2: spans from 1400 to 1550 (duration 150). Nested in ParentOp.
  AddHloOpEvent(op_line, "ChildOp2", 1400, 150, 1, 12);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;

  // Expect ParentOp, ChildOp1, ChildOp2, and IDLE.
  // Due to topological sort, Parent should come first, then children.
  ASSERT_THAT(db.op_instances(), SizeIs(4));

  const FlatOpMetrics& op0 = db.op_instances(0);
  EXPECT_THAT(op0.hlo_name(), Eq("ParentOp"));
  EXPECT_THAT(op0.time_ps(), Eq(500000));  // 500 ns
  // Self time = Total (500) - Children (100 + 150) = 250 ns = 250000 ps
  EXPECT_THAT(op0.self_time_ps(), Eq(250000));

  const FlatOpMetrics& op1 = db.op_instances(1);
  const FlatOpMetrics& op2 = db.op_instances(2);

  if (op1.hlo_name() == "ChildOp1") {
    EXPECT_THAT(op1.time_ps(), Eq(100000));
    EXPECT_THAT(op1.self_time_ps(), Eq(100000));
    EXPECT_THAT(op2.hlo_name(), Eq("ChildOp2"));
    EXPECT_THAT(op2.time_ps(), Eq(150000));
    EXPECT_THAT(op2.self_time_ps(), Eq(150000));
  } else {
    EXPECT_THAT(op1.hlo_name(), Eq("ChildOp2"));
    EXPECT_THAT(op1.time_ps(), Eq(150000));
    EXPECT_THAT(op1.self_time_ps(), Eq(150000));
    EXPECT_THAT(op2.hlo_name(), Eq("ChildOp1"));
    EXPECT_THAT(op2.time_ps(), Eq(100000));
    EXPECT_THAT(op2.self_time_ps(), Eq(100000));
  }

  const FlatOpMetrics& idle = db.op_instances(3);
  EXPECT_THAT(idle.hlo_name(), Eq("IDLE"));
  // Total module time (1000) - Total Op time (500) = 500 ns = 500000 ps
  EXPECT_THAT(idle.time_ps(), Eq(500000));
}

// Test Case 5: Ops outside any module should be ignored.
TEST_F(XPlaneToFlatOpMetricsDbTest, IgnoreOpsOutsideModule) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event.
  AddModuleEvent(module_line, "Module1", 1000, 500, 0, 123);

  // Add an op event that falls WITHIN the module's timespan.
  AddHloOpEvent(op_line, "ValidOp", 1100, 100, 1, 2);

  // Add an op event that falls OUTSIDE the module's timespan.
  AddHloOpEvent(op_line, "IgnoredOp", 2000, 100, 1, 3);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;

  // Expect only ValidOp and IDLE.
  ASSERT_THAT(db.op_instances(), SizeIs(2));
  EXPECT_THAT(db.op_instances(0).hlo_name(), Eq("ValidOp"));
  EXPECT_THAT(db.op_instances(1).hlo_name(), Eq("IDLE"));
}

// Test Case: Operations that partially overlap with a module's timespan
// should be ignored.
TEST_F(XPlaneToFlatOpMetricsDbTest, PartiallyOverlappingOpsIgnored) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event: 1000 ns to 2000 ns.
  AddModuleEvent(module_line, "Module1", 1000, 1000, 0, 123);

  // Add a valid op event that falls WITHIN the module's timespan.
  AddHloOpEvent(op_line, "ValidOp", 1100, 100, 1, 2);

  // Add an op event that starts BEFORE the module but ends WITHIN it.
  AddHloOpEvent(op_line, "PartialStartOp", 900, 200, 1, 3);

  // Add an op event that starts WITHIN the module but ends AFTER it.
  AddHloOpEvent(op_line, "PartialEndOp", 1900, 200, 1, 4);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;

  // Expect only ValidOp and IDLE.
  ASSERT_THAT(db.op_instances(), SizeIs(2));
  EXPECT_THAT(db.op_instances(0).hlo_name(), Eq("ValidOp"));
  EXPECT_THAT(db.op_instances(1).hlo_name(), Eq("IDLE"));
  // Total module time (1000) - ValidOp (100) = 900 ns = 900000 ps.
  EXPECT_THAT(db.op_instances(1).time_ps(), Eq(900000));
}

// Test Case 6: Multiple op lines should be processed correctly.
TEST_F(XPlaneToFlatOpMetricsDbTest, MultipleOpLines) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line1 = plane_builder_->GetOrCreateLine(2);
  op_line1.SetName(tsl::profiler::kSparseCoreOpLineName);

  XLineBuilder op_line2 = plane_builder_->GetOrCreateLine(3);
  op_line2.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event.
  AddModuleEvent(module_line, "Module1", 1000, 1000, 0, 123);

  // Add ops on line 1.
  AddHloOpEvent(op_line1, "OpLine1_1", 1100, 100, 1, 2);
  AddHloOpEvent(op_line1, "OpLine1_2", 1300, 100, 1, 3);

  // Add ops on line 2.
  AddHloOpEvent(op_line2, "OpLine2_1", 1200, 100, 1, 4);
  AddHloOpEvent(op_line2, "OpLine2_2", 1400, 100, 1, 5);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;

  // Expect 4 ops and IDLE.
  ASSERT_THAT(db.op_instances(), SizeIs(5));

  std::vector<std::string> op_names;
  for (int i = 0; i < 4; ++i) {
    op_names.push_back(db.op_instances(i).hlo_name());
  }
  EXPECT_THAT(op_names,
              ::testing::UnorderedElementsAre("OpLine1_1", "OpLine1_2",
                                              "OpLine2_1", "OpLine2_2"));

  EXPECT_THAT(db.op_instances(4).hlo_name(), Eq("IDLE"));
  // Total module time (1000) - Ops (100*4 = 400) = 600 ns = 600000 ps.
  EXPECT_THAT(db.op_instances(4).time_ps(), Eq(600000));
}

// Test Case 7: Deeply nested operations to further verify self-time and tree
// structure.
TEST_F(XPlaneToFlatOpMetricsDbTest, DeeplyNestedOps) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add one module event.
  AddModuleEvent(module_line, "Module1", 1000, 2000, 0, 123);

  // Level 1 Parent: 1100 - 1900 (duration 800)
  AddHloOpEvent(op_line, "L1_Parent", 1100, 800, 1, 10);

  // Level 2 Child: 1200 - 1700 (duration 500)
  AddHloOpEvent(op_line, "L2_Child", 1200, 500, 1, 11);

  // Level 3 Grandchild: 1300 - 1500 (duration 200)
  AddHloOpEvent(op_line, "L3_Grandchild", 1300, 200, 1, 12);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;

  ASSERT_THAT(db.op_instances(), SizeIs(4));  // L1, L2, L3, IDLE

  // Topological sort should put L1 first, then L2, then L3.
  const FlatOpMetrics& l1 = db.op_instances(0);
  EXPECT_THAT(l1.hlo_name(), Eq("L1_Parent"));
  EXPECT_THAT(l1.time_ps(), Eq(800000));
  // Self time = 800 - 500 = 300 ns = 300000 ps
  EXPECT_THAT(l1.self_time_ps(), Eq(300000));

  const FlatOpMetrics& l2 = db.op_instances(1);
  EXPECT_THAT(l2.hlo_name(), Eq("L2_Child"));
  EXPECT_THAT(l2.time_ps(), Eq(500000));
  // Self time = 500 - 200 = 300 ns = 300000 ps
  EXPECT_THAT(l2.self_time_ps(), Eq(300000));

  const FlatOpMetrics& l3 = db.op_instances(2);
  EXPECT_THAT(l3.hlo_name(), Eq("L3_Grandchild"));
  EXPECT_THAT(l3.time_ps(), Eq(200000));
  EXPECT_THAT(l3.self_time_ps(), Eq(200000));

  const FlatOpMetrics& idle = db.op_instances(3);
  EXPECT_THAT(idle.hlo_name(), Eq("IDLE"));
  // Total (2000) - L1 (800) = 1200 ns = 1200000 ps
  EXPECT_THAT(idle.time_ps(), Eq(1200000));
}

TEST_F(XPlaneToFlatOpMetricsDbTest, ModuleEventMissingStatsIgnored) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add a module event with ONLY offload_core_id.
  XEventBuilder module_builder = module_line.AddEvent(
      *plane_builder_->GetOrCreateEventMetadata("Module1"));
  module_builder.SetTimestampNs(1000);
  module_builder.SetDurationNs(500);
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kDeviceOffsetPs)),
                              int64_t{1000000});
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kDeviceDurationPs)),
                              int64_t{500000});
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kOffloadCoreId)),
                              uint64_t{0});
  // Missing kTcOffloadStartId!

  // Add an op event that falls WITHIN the module's timespan.
  AddHloOpEvent(op_line, "ValidOp", 1100, 100, 1, 2);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  // Since the module was ignored due to missing stat, the op should also be
  // ignored.
  EXPECT_TRUE(sparse_core_metrics_map.empty());
}

// Test Case: A module event missing kOffloadCoreId should be ignored.
TEST_F(XPlaneToFlatOpMetricsDbTest, ModuleEventMissingOffloadCoreIdIgnored) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);

  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  // Add a module event with ONLY kTcOffloadStartId.
  XEventBuilder module_builder = module_line.AddEvent(
      *plane_builder_->GetOrCreateEventMetadata("Module1"));
  module_builder.SetTimestampNs(1000);
  module_builder.SetDurationNs(500);
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kDeviceOffsetPs)),
                              int64_t{1000000});
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kDeviceDurationPs)),
                              int64_t{500000});
  module_builder.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kTcOffloadStartId)),
                              uint64_t{123});
  // Missing kOffloadCoreId!

  // Add an op event that falls WITHIN the module's timespan.
  AddHloOpEvent(op_line, "ValidOp", 1100, 100, 1, 2);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;

  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);

  // Since the module was ignored due to missing stat, the op should also be
  // ignored.
  EXPECT_TRUE(sparse_core_metrics_map.empty());
}

const FlatOpMetrics* FindFlatOpMetrics(const FlatOpMetricsDb& db,
                                       uint64_t hlo_module_id,
                                       absl::string_view name) {
  for (const FlatOpMetrics& op : db.op_instances()) {
    if (op.hlo_module_id() == hlo_module_id && op.hlo_name() == name) {
      return &op;
    }
  }
  return nullptr;
}

::testing::AssertionResult MatchesLegacyOpMetricsDb(
    const FlatOpMetricsDb& flat_db, const OpMetricsDb& legacy_db) {
  ::testing::AssertionResult failure = ::testing::AssertionFailure();
  bool ok = true;
  auto check_eq = [&](const auto& flat_value, const auto& legacy_value,
                      const char* field, const std::string& context) {
    if (flat_value != legacy_value) {
      if (!ok) failure << "; ";
      ok = false;
      failure << context << field << " mismatch: flat=" << flat_value
              << ", legacy=" << legacy_value;
    }
  };
  check_eq(flat_db.op_instances_size(), legacy_db.metrics_db_size(),
           "op_instances_size", "");
  check_eq(flat_db.total_op_time_ps(), legacy_db.total_op_time_ps(),
           "total_op_time_ps", "");
  check_eq(flat_db.total_time_ps(), legacy_db.total_time_ps(), "total_time_ps",
           "");
  for (const OpMetrics& legacy_op : legacy_db.metrics_db()) {
    const std::string context = absl::StrCat(
        "module=", legacy_op.hlo_module_id(), " name=", legacy_op.name(), " ");
    const FlatOpMetrics* flat_op =
        FindFlatOpMetrics(flat_db, legacy_op.hlo_module_id(), legacy_op.name());
    if (flat_op == nullptr) {
      if (!ok) failure << "; ";
      ok = false;
      failure << "missing op in flat DB: " << context;
      continue;
    }
    check_eq(flat_op->occurrences(), legacy_op.occurrences(), "occurrences",
             context);
    check_eq(flat_op->time_ps(), legacy_op.time_ps(), "time_ps", context);
    check_eq(flat_op->self_time_ps(), legacy_op.self_time_ps(), "self_time_ps",
             context);
    check_eq(flat_op->flops(), legacy_op.flops(), "flops", context);
    check_eq(flat_op->bytes_accessed(), legacy_op.bytes_accessed(),
             "bytes_accessed", context);
    check_eq(flat_op->is_eager(), legacy_op.is_eager(), "is_eager", context);
    check_eq(flat_op->category(), legacy_op.category(), "category", context);
    check_eq(flat_op->provenance(), legacy_op.provenance(), "provenance",
             context);
  }
  return ok ? ::testing::AssertionSuccess() : failure;
}

TEST_F(XPlaneToFlatOpMetricsDbTest, GpuEquivalenceTest) {
  XLineBuilder stream1 = plane_builder_->GetOrCreateLine(1);
  stream1.SetName("Stream #1");
  XLineBuilder stream2 = plane_builder_->GetOrCreateLine(2);
  stream2.SetName("Stream #2");

  // XlaOp event on stream1
  XEventBuilder xla_op =
      stream1.AddEvent(*plane_builder_->GetOrCreateEventMetadata("xla_op_1"));
  xla_op.SetTimestampNs(1000);
  xla_op.SetDurationNs(500);
  xla_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kDeviceOffsetPs)),
                      int64_t{1000000});
  xla_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kDeviceDurationPs)),
                      int64_t{500000});
  tsl::profiler::XStatsBuilder<XEventMetadata> xla_op_meta(
      plane_builder_->GetOrCreateEventMetadata("xla_op_1"),
      plane_builder_.get());
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kProgramId)),
                           uint64_t{10});
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kSymbolId)),
                           uint64_t{20});
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kHloOp)),
                           "hlo_op_1");
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kHloCategory)),
                           "hlo_cat_1");
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kFlops)),
                           int64_t{12345});
  xla_op_meta.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kBytesAccessed)),
                           int64_t{67890});

  // Nested TfOp on stream 1
  XEventBuilder child_tf_op = stream1.AddEvent(
      *plane_builder_->GetOrCreateEventMetadata("child_tf_op"));
  child_tf_op.SetTimestampNs(1100);
  child_tf_op.SetDurationNs(100);
  child_tf_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kDeviceOffsetPs)),
                           int64_t{1100000});
  child_tf_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                               GetStatTypeStr(StatType::kDeviceDurationPs)),
                           int64_t{100000});
  tsl::profiler::XStatsBuilder<XEventMetadata> child_tf_op_meta(
      plane_builder_->GetOrCreateEventMetadata("child_tf_op"),
      plane_builder_.get());
  child_tf_op_meta.AddStatValue(
      *plane_builder_->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
      "TfOpCategory:ChildTfOpName");

  // TfOp event on stream2 (overlapping with idle gap on stream1)
  XEventBuilder tf_op =
      stream2.AddEvent(*plane_builder_->GetOrCreateEventMetadata("tf_op_1"));
  tf_op.SetTimestampNs(2000);
  tf_op.SetDurationNs(600);
  tf_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                         GetStatTypeStr(StatType::kDeviceOffsetPs)),
                     int64_t{2000000});
  tf_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                         GetStatTypeStr(StatType::kDeviceDurationPs)),
                     int64_t{600000});
  tsl::profiler::XStatsBuilder<XEventMetadata> tf_op_meta(
      plane_builder_->GetOrCreateEventMetadata("tf_op_1"),
      plane_builder_.get());
  tf_op_meta.AddStatValue(
      *plane_builder_->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
      "TfOpCategory:TfOpName");
  tf_op.AddStatValue(*plane_builder_->GetOrCreateStatMetadata(
                         GetStatTypeStr(StatType::kIsEager)),
                     int64_t{1});

  HloModuleMap hlo_module_map;

  OpMetricsDb legacy_db =
      ConvertDeviceTraceXPlaneToOpMetricsDb(*xplane_, hlo_module_map);
  FlatOpMetricsDb new_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_, hlo_module_map);

  EXPECT_TRUE(MatchesLegacyOpMetricsDb(new_db, legacy_db));
}

TEST_F(XPlaneToFlatOpMetricsDbTest,
       OverlappingChildrenDoNotUnderflowSparseCoreSelfTime) {
  XLineBuilder module_line = plane_builder_->GetOrCreateLine(1);
  module_line.SetName(tsl::profiler::kSparseCoreModuleLineName);
  XLineBuilder op_line = plane_builder_->GetOrCreateLine(2);
  op_line.SetName(tsl::profiler::kSparseCoreOpLineName);

  AddModuleEvent(module_line, "Module1", 1000, 500, 0, 123);
  AddHloOpEvent(op_line, "sc_parent", 1000, 100, 1, 1);
  AddHloOpEvent(op_line, "sc_child_a", 1000, 80, 1, 2);
  AddHloOpEvent(op_line, "sc_child_b", 1020, 80, 1, 3);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;
  ConvertSparseCoreDeviceTraceXPlaneToFlatOpMetricsDb(*xplane_,
                                                      sparse_core_metrics_map);
  ASSERT_THAT(sparse_core_metrics_map, SizeIs(1));
  const FlatOpMetricsDb& db = sparse_core_metrics_map.begin()->second;
  bool found_parent = false;
  for (const FlatOpMetrics& op : db.op_instances()) {
    if (op.hlo_name() == "sc_parent") {
      found_parent = true;
      EXPECT_EQ(op.self_time_ps(), 0);
      EXPECT_EQ(op.time_ps(), 100000);
    }
  }
  EXPECT_TRUE(found_parent);
}

TEST_F(XPlaneToFlatOpMetricsDbTest,
       OverlappingChildrenDoNotUnderflowTensorCoreSelfTime) {
  XLineBuilder op_line = plane_builder_->GetOrCreateLine(1);
  op_line.SetName(tsl::profiler::kXlaOpLineName);

  AddHloOpEvent(op_line, "tc_parent", 1000, 100, 1, 1);
  AddHloOpEvent(op_line, "tc_child_a", 1000, 80, 1, 2);
  AddHloOpEvent(op_line, "tc_child_b", 1020, 80, 1, 3);

  absl::flat_hash_map<std::pair<uint64_t, uint64_t>, FlatOpMetricsDb>
      sparse_core_metrics_map;
  FlatOpMetricsDb db = ConvertTensorCoreDeviceTraceXPlaneToFlatOpMetricsDb(
      *xplane_, sparse_core_metrics_map);
  bool found_parent = false;
  for (const FlatOpMetrics& op : db.op_instances()) {
    if (op.hlo_name() == "tc_parent") {
      found_parent = true;
      EXPECT_EQ(op.self_time_ps(), 0);
      EXPECT_EQ(op.time_ps(), 100000);
    }
  }
  EXPECT_TRUE(found_parent);
}

TEST_F(XPlaneToFlatOpMetricsDbTest,
       GpuGroupIdZeroCoalescesAndStaysSeparateFromUngrouped) {
  xla::HloProto hlo_proto;
  auto* mod = hlo_proto.mutable_hlo_module();
  mod->set_name("TestModule");
  mod->set_entry_computation_name("entry");
  mod->set_entry_computation_id(1);
  auto* ps = mod->mutable_host_program_shape();
  auto* p_shape = ps->add_parameters();
  p_shape->set_element_type(xla::F32);
  ps->add_parameter_names("p0");
  ps->mutable_result()->set_element_type(xla::F32);
  auto* comp = mod->add_computations();
  *comp->mutable_program_shape() = *ps;
  comp->set_name("entry");
  comp->set_id(1);
  comp->set_root_id(2);
  auto* p0 = comp->add_instructions();
  p0->set_name("p0");
  p0->set_opcode("parameter");
  p0->set_id(1);
  p0->set_parameter_number(0);
  p0->mutable_shape()->set_element_type(xla::F32);
  auto* instr = comp->add_instructions();
  instr->set_name("add.1");
  instr->set_opcode("add");
  instr->set_id(2);
  instr->add_operand_ids(1);
  instr->add_operand_ids(1);
  instr->mutable_shape()->set_element_type(xla::F32);
  HloModuleMap hlo_module_map;
  AddHloProto(hlo_module_map, /*program_id=*/1, hlo_proto);

  auto add_gpu_event = [](XPlaneBuilder& builder, XLineBuilder& stream,
                          int64_t start_ns, int64_t duration_ns,
                          std::optional<int64_t> group_id) {
    XEventBuilder ev =
        stream.AddEvent(*builder.GetOrCreateEventMetadata("add.1"));
    ev.SetTimestampNs(start_ns);
    ev.SetDurationNs(duration_ns);
    ev.AddStatValue(
        *builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
        "add.1");
    ev.AddStatValue(
        *builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kProgramId)),
        uint64_t{1});
    if (group_id.has_value()) {
      ev.AddStatValue(
          *builder.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kGroupId)),
          *group_id);
    }
  };

  // Case 1: Two consecutive ungrouped events stay separate (2 occurrences).
  {
    XPlane plane;
    XPlaneBuilder builder(&plane);
    builder.SetName("/device:GPU:0");
    XLineBuilder stream = builder.GetOrCreateLine(1);
    stream.SetName("Stream #1");
    add_gpu_event(builder, stream, 100, 10, std::nullopt);
    add_gpu_event(builder, stream, 110, 15, std::nullopt);

    FlatOpMetricsDb db =
        ConvertDeviceTraceXPlaneToFlatOpMetricsDb(plane, hlo_module_map);
    bool found_op = false;
    for (const FlatOpMetrics& op : db.op_instances()) {
      if (op.hlo_name() == "add.1") {
        found_op = true;
        EXPECT_EQ(op.occurrences(), 2);
        EXPECT_EQ(op.time_ps(), 25000);
      }
    }
    EXPECT_TRUE(found_op);
  }

  // Case 2: An ungrouped event followed by group_id=0 stays separate (2).
  {
    XPlane plane;
    XPlaneBuilder builder(&plane);
    builder.SetName("/device:GPU:0");
    XLineBuilder stream = builder.GetOrCreateLine(1);
    stream.SetName("Stream #1");
    add_gpu_event(builder, stream, 100, 10, std::nullopt);
    add_gpu_event(builder, stream, 110, 20, /*group_id=*/0);

    FlatOpMetricsDb db =
        ConvertDeviceTraceXPlaneToFlatOpMetricsDb(plane, hlo_module_map);
    bool found_op = false;
    for (const FlatOpMetrics& op : db.op_instances()) {
      if (op.hlo_name() == "add.1") {
        found_op = true;
        EXPECT_EQ(op.occurrences(), 2);
        EXPECT_EQ(op.time_ps(), 30000);
      }
    }
    EXPECT_TRUE(found_op);
  }

  // Case 3: Two consecutive group_id=0 events coalesce into 1 occurrence.
  {
    XPlane plane;
    XPlaneBuilder builder(&plane);
    builder.SetName("/device:GPU:0");
    XLineBuilder stream = builder.GetOrCreateLine(1);
    stream.SetName("Stream #1");
    add_gpu_event(builder, stream, 100, 10, /*group_id=*/0);
    add_gpu_event(builder, stream, 110, 20, /*group_id=*/0);

    FlatOpMetricsDb db =
        ConvertDeviceTraceXPlaneToFlatOpMetricsDb(plane, hlo_module_map);
    bool found_op = false;
    for (const FlatOpMetrics& op : db.op_instances()) {
      if (op.hlo_name() == "add.1") {
        found_op = true;
        EXPECT_EQ(op.occurrences(), 1);
        EXPECT_EQ(op.time_ps(), 30000);
      }
    }
    EXPECT_TRUE(found_op);
  }
}

// Expected per-execution device costs from XProfGpuCostAnalysis for
// `add.1 = f32[100] add(p0, p0)` (100 F32 adds scaled to BF16 device FLOPs =
// 300; 2 x 400B reads + 400B write = 1200 bytes).
constexpr uint64_t kAddOpFlopsPerOccurrence = 300;
constexpr double kAddOpBytesAccessedPerOccurrence = 1200.0;

constexpr absl::string_view kAddVectorHlo = R"(
  HloModule TestModule

  ENTRY entry {
    p0 = f32[100]{0} parameter(0)
    ROOT add.1 = f32[100]{0} add(p0, p0)
  }
)";

struct GpuStreamEventOptions {
  std::string event_name = "add.1";
  int64_t start_ns = 0;
  int64_t duration_ns = 0;
  std::optional<int64_t> offset_ps;
  std::optional<int64_t> duration_ps;
  std::optional<uint64_t> program_id = 1;
  std::optional<std::string> hlo_op = "add.1";
  std::optional<int64_t> group_id;
  std::optional<int64_t> scope_range_id;
  std::optional<bool> is_eager;
  std::optional<std::string> tf_op;
};

absl::StatusOr<HloModuleMap> MakeCostAnalyzedGpuModuleMap() {
  HloModuleMap hlo_module_map;
  for (uint64_t program_id : {uint64_t{1}, uint64_t{2}}) {
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
        xla::ParseAndReturnUnverifiedModule(kAddVectorHlo);
    if (!hlo_module.ok()) return hlo_module.status();
    hlo_module_map.try_emplace(
        program_id,
        HloModuleWrapper(std::move(*hlo_module),
                         tensorflow::profiler::CreateXprofGpuCostAnalysis()));
  }
  return hlo_module_map;
}

void AddGpuStreamEvent(XPlaneBuilder& builder, XLineBuilder& stream,
                       const GpuStreamEventOptions& options) {
  XEventBuilder event =
      stream.AddEvent(*builder.GetOrCreateEventMetadata(options.event_name));
  if (options.offset_ps.has_value()) {
    event.SetOffsetPs(*options.offset_ps);
  } else {
    event.SetTimestampNs(options.start_ns);
  }
  if (options.duration_ps.has_value()) {
    event.SetDurationPs(*options.duration_ps);
  } else {
    event.SetDurationNs(options.duration_ns);
  }
  auto add_stat = [&](StatType type, const auto& value) {
    if (value.has_value()) {
      event.AddStatValue(*builder.GetOrCreateStatMetadata(GetStatTypeStr(type)),
                         *value);
    }
  };
  if (options.hlo_op.has_value()) {
    add_stat(StatType::kHloOp,
             std::optional<absl::string_view>(*options.hlo_op));
  }
  add_stat(StatType::kProgramId, options.program_id);
  add_stat(StatType::kGroupId, options.group_id);
  add_stat(StatType::kScopeRangeId, options.scope_range_id);
  if (options.is_eager.has_value()) {
    add_stat(StatType::kIsEager,
             std::optional<int64_t>(*options.is_eager ? 1 : 0));
  }
  if (options.tf_op.has_value()) {
    add_stat(StatType::kTfOp, std::optional<absl::string_view>(*options.tf_op));
  }
}

XPlane BuildSingleGpuStreamPlane(
    const std::vector<GpuStreamEventOptions>& events) {
  XPlane xplane;
  XPlaneBuilder plane_builder(&xplane);
  plane_builder.SetName("/device:GPU:0");
  XLineBuilder stream = plane_builder.GetOrCreateLine(1);
  stream.SetName("Stream #1");
  for (const GpuStreamEventOptions& event : events) {
    AddGpuStreamEvent(plane_builder, stream, event);
  }
  return xplane;
}

TEST(ConvertDeviceTraceXPlaneToFlatOpMetricsDbTest,
     GpuCrossModuleSameNameOpsStaySeparateAndMatchesLegacy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane = BuildSingleGpuStreamPlane({
      {.start_ns = 100, .duration_ns = 10, .program_id = 1, .group_id = 0},
      {.start_ns = 110, .duration_ns = 20, .program_id = 2, .group_id = 0},
  });
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  const FlatOpMetrics* op1 =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/1, "add.1");
  const FlatOpMetrics* op2 =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/2, "add.1");
  ASSERT_NE(op1, nullptr);
  ASSERT_NE(op2, nullptr);
  EXPECT_EQ(op1->occurrences(), 1);
  EXPECT_EQ(op1->time_ps(), 10000);
  EXPECT_EQ(op1->flops(), kAddOpFlopsPerOccurrence);
  EXPECT_EQ(op1->bytes_accessed(), kAddOpBytesAccessedPerOccurrence);
  EXPECT_EQ(op2->occurrences(), 1);
  EXPECT_EQ(op2->time_ps(), 20000);
  EXPECT_EQ(op2->flops(), kAddOpFlopsPerOccurrence);
  EXPECT_EQ(op2->bytes_accessed(), kAddOpBytesAccessedPerOccurrence);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

TEST(ConvertDeviceTraceXPlaneToFlatOpMetricsDbTest,
     GpuSeparateStreamsDoNotCoalesceAndMatchesLegacy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane;
  XPlaneBuilder plane_builder(&xplane);
  plane_builder.SetName("/device:GPU:0");
  XLineBuilder stream1 = plane_builder.GetOrCreateLine(1);
  stream1.SetName("Stream #1");
  XLineBuilder stream2 = plane_builder.GetOrCreateLine(2);
  stream2.SetName("Stream #2");
  AddGpuStreamEvent(plane_builder, stream1,
                    {.start_ns = 100,
                     .duration_ns = 10,
                     .program_id = 1,
                     .group_id = 0,
                     .scope_range_id = 500});
  AddGpuStreamEvent(plane_builder, stream2,
                    {.start_ns = 110,
                     .duration_ns = 20,
                     .program_id = 1,
                     .group_id = 0,
                     .scope_range_id = 500});

  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  const FlatOpMetrics* op =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/1, "add.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 2);
  EXPECT_EQ(op->time_ps(), 30000);
  EXPECT_EQ(op->flops(), 2 * kAddOpFlopsPerOccurrence);
  EXPECT_EQ(op->bytes_accessed(), 2 * kAddOpBytesAccessedPerOccurrence);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

struct GpuStreamCoalescingCase {
  std::string name;
  std::vector<GpuStreamEventOptions> events;
  uint64_t expected_occurrences = 0;
  uint64_t expected_time_ps = 0;
  bool expected_is_eager = false;
};

class GpuStreamCoalescingParityTest
    : public ::testing::TestWithParam<GpuStreamCoalescingCase> {};

TEST_P(GpuStreamCoalescingParityTest, CoalescesAsExpectedAndMatchesLegacy) {
  const GpuStreamCoalescingCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane = BuildSingleGpuStreamPlane(test_case.events);
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  const FlatOpMetrics* op =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/1, "add.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), test_case.expected_occurrences);
  EXPECT_EQ(op->time_ps(), test_case.expected_time_ps);
  EXPECT_EQ(op->flops(),
            test_case.expected_occurrences * kAddOpFlopsPerOccurrence);
  EXPECT_EQ(op->bytes_accessed(),
            test_case.expected_occurrences * kAddOpBytesAccessedPerOccurrence);
  EXPECT_EQ(op->is_eager(), test_case.expected_is_eager);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

INSTANTIATE_TEST_SUITE_P(
    XPlaneToFlatOpMetricsDb, GpuStreamCoalescingParityTest,
    ::testing::Values(
        GpuStreamCoalescingCase{
            .name = "UngroupedMultiKernelCoalescesByScopeRangeId",
            .events =
                {
                    {.event_name = "Memset 3",
                     .start_ns = 100,
                     .duration_ns = 10,
                     .scope_range_id = 500},
                    {.event_name = "pad",
                     .start_ns = 110,
                     .duration_ns = 20,
                     .scope_range_id = 500},
                    {.event_name = "kernel",
                     .start_ns = 130,
                     .duration_ns = 30,
                     .scope_range_id = 500},
                    {.event_name = "Memset 3",
                     .start_ns = 200,
                     .duration_ns = 15,
                     .scope_range_id = 502},
                    {.event_name = "kernel",
                     .start_ns = 215,
                     .duration_ns = 25,
                     .scope_range_id = 502},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 100000,
        },
        GpuStreamCoalescingCase{
            .name = "GroupedDistinctScopeRangeIdsStaySeparate",
            .events =
                {
                    {.event_name = "Memset 3",
                     .start_ns = 100,
                     .duration_ns = 10,
                     .group_id = 0,
                     .scope_range_id = 600},
                    {.event_name = "kernel",
                     .start_ns = 110,
                     .duration_ns = 20,
                     .group_id = 0,
                     .scope_range_id = 600},
                    {.event_name = "kernel",
                     .start_ns = 130,
                     .duration_ns = 25,
                     .group_id = 0,
                     .scope_range_id = 602},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 55000,
        },
        GpuStreamCoalescingCase{
            .name = "MatchingScopeWithMismatchedGroupIdsStaysSeparate",
            .events =
                {
                    {.start_ns = 100,
                     .duration_ns = 10,
                     .group_id = std::nullopt,
                     .scope_range_id = 400},
                    {.start_ns = 110,
                     .duration_ns = 20,
                     .group_id = 0,
                     .scope_range_id = 400},
                    {.start_ns = 130,
                     .duration_ns = 30,
                     .group_id = 1,
                     .scope_range_id = 400},
                },
            .expected_occurrences = 3,
            .expected_time_ps = 60000,
        },
        GpuStreamCoalescingCase{
            .name = "MixedScopeRangeIdPresenceStaysSeparate",
            .events =
                {
                    {.start_ns = 100,
                     .duration_ns = 10,
                     .group_id = 0,
                     .scope_range_id = 700},
                    {.start_ns = 110,
                     .duration_ns = 20,
                     .group_id = 0,
                     .scope_range_id = std::nullopt},
                    {.start_ns = 130,
                     .duration_ns = 30,
                     .group_id = 0,
                     .scope_range_id = 700},
                },
            .expected_occurrences = 3,
            .expected_time_ps = 60000,
        },
        GpuStreamCoalescingCase{
            .name = "InterveningNonXlaEventFlushesGroupedHlo",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.event_name = "MemcpyH2D",
                     .start_ns = 110,
                     .duration_ns = 5,
                     .program_id = std::nullopt,
                     .hlo_op = std::nullopt},
                    {.start_ns = 115, .duration_ns = 20, .group_id = 0},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "InterveningNonXlaEventFlushesSameScopeRangeId",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .scope_range_id = 800},
                    {.event_name = "MemcpyH2D",
                     .start_ns = 110,
                     .duration_ns = 5,
                     .program_id = std::nullopt,
                     .hlo_op = std::nullopt},
                    {.start_ns = 115, .duration_ns = 20, .scope_range_id = 800},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "InterveningUnmappedXlaEventFlushesPendingHlo",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.event_name = "unmapped.1",
                     .start_ns = 110,
                     .duration_ns = 5,
                     .program_id = std::nullopt,
                     .hlo_op = "unmapped.1"},
                    {.start_ns = 115, .duration_ns = 20, .group_id = 0},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "UngroupedWithoutScopeRangeIdStaysSeparate",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10},
                    {.start_ns = 110, .duration_ns = 20},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "GroupedWithoutScopeRangeIdCoalesces",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.start_ns = 110, .duration_ns = 20, .group_id = 0},
                },
            .expected_occurrences = 1,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "GroupedDistinctGroupIdsWithoutScopeRangeIdStaysSeparate",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.start_ns = 110, .duration_ns = 20, .group_id = 1},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "InterveningUnmappedXlaEventWithProgramIdFlushesPendingHlo",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.event_name = "missing_op",
                     .start_ns = 110,
                     .duration_ns = 5,
                     .program_id = 1,
                     .hlo_op = "missing_op"},
                    {.start_ns = 115, .duration_ns = 20, .group_id = 0},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        },
        GpuStreamCoalescingCase{
            .name = "CoalescedGroupedSubEventsLatchFirstIsEager",
            .events =
                {
                    {.start_ns = 100,
                     .duration_ns = 10,
                     .group_id = 0,
                     .is_eager = true},
                    {.start_ns = 110,
                     .duration_ns = 20,
                     .group_id = 0,
                     .is_eager = false},
                },
            .expected_occurrences = 1,
            .expected_time_ps = 30000,
            .expected_is_eager = true,
        },
        GpuStreamCoalescingCase{
            .name = "InterveningTfOpFlushesPendingHlo",
            .events =
                {
                    {.start_ns = 100, .duration_ns = 10, .group_id = 0},
                    {.event_name = "tf_kernel",
                     .start_ns = 110,
                     .duration_ns = 5,
                     .program_id = std::nullopt,
                     .hlo_op = std::nullopt,
                     .tf_op = "TfOpType:TfOpName"},
                    {.start_ns = 115, .duration_ns = 20, .group_id = 0},
                },
            .expected_occurrences = 2,
            .expected_time_ps = 30000,
        }),
    [](const ::testing::TestParamInfo<GpuStreamCoalescingCase>& info) {
      return info.param.name;
    });

TEST(ConvertDeviceTraceXPlaneToFlatOpMetricsDbTest,
     GpuCoalescedNegativeDurationClampsToZeroMatchingLegacy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane = BuildSingleGpuStreamPlane({
      {.offset_ps = 100, .duration_ps = -25, .scope_range_id = 500},
      {.offset_ps = 110, .duration_ps = 30, .scope_range_id = 500},
  });
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  const FlatOpMetrics* op =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/1, "add.1");
  ASSERT_NE(op, nullptr);
  EXPECT_EQ(op->occurrences(), 1);
  EXPECT_EQ(op->time_ps(), 30);
  EXPECT_EQ(flat_db.total_op_time_ps(), 30);
  EXPECT_EQ(flat_db.total_time_ps(), 40);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

TEST(ConvertDeviceTraceXPlaneToFlatOpMetricsDbTest,
     GpuStandaloneNegativeDurationClampsToZeroForXlaAndTfOpsMatchingLegacy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane = BuildSingleGpuStreamPlane({
      {.offset_ps = 100, .duration_ps = -10},
      {.event_name = "tf_kernel",
       .offset_ps = 100,
       .duration_ps = -5,
       .program_id = std::nullopt,
       .hlo_op = std::nullopt,
       .tf_op = "TfOpName:TfOpType"},
  });
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  const FlatOpMetrics* xla_op =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/1, "add.1");
  const FlatOpMetrics* tf_op =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/0, "TfOpName/tf_kernel");
  ASSERT_NE(xla_op, nullptr);
  ASSERT_NE(tf_op, nullptr);
  EXPECT_EQ(xla_op->time_ps(), 0);
  EXPECT_EQ(tf_op->time_ps(), 0);
  EXPECT_EQ(flat_db.total_op_time_ps(), 0);
  EXPECT_EQ(flat_db.total_time_ps(), 0);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

TEST(ConvertDeviceTraceXPlaneToFlatOpMetricsDbTest,
     GpuEmptyPlaneTotalTimeIsZeroMatchesLegacy) {
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane empty_plane;
  XPlaneBuilder(&empty_plane).SetName("/device:GPU:0");
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(empty_plane, hlo_module_map);
  EXPECT_EQ(flat_db.total_op_time_ps(), 0);
  EXPECT_EQ(flat_db.total_time_ps(), 0);
  const FlatOpMetrics* idle =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/0, "IDLE");
  ASSERT_NE(idle, nullptr);
  EXPECT_EQ(idle->time_ps(), 0);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db,
      ConvertDeviceTraceXPlaneToOpMetricsDb(empty_plane, hlo_module_map)));
}

struct GpuTotalTimeParityCase {
  std::string name;
  std::vector<GpuStreamEventOptions> events;
  uint64_t expected_op_ps = 0;
  uint64_t expected_total_ps = 0;
  uint64_t expected_idle_ps = 0;
};

class GpuTotalTimeParityTest
    : public ::testing::TestWithParam<GpuTotalTimeParityCase> {};

TEST_P(GpuTotalTimeParityTest, MatchesLegacyTotalAndIdleTime) {
  const GpuTotalTimeParityCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(HloModuleMap hlo_module_map,
                       MakeCostAnalyzedGpuModuleMap());
  XPlane xplane = BuildSingleGpuStreamPlane(test_case.events);
  FlatOpMetricsDb flat_db =
      ConvertDeviceTraceXPlaneToFlatOpMetricsDb(xplane, hlo_module_map);
  EXPECT_EQ(flat_db.total_op_time_ps(), test_case.expected_op_ps);
  EXPECT_EQ(flat_db.total_time_ps(), test_case.expected_total_ps);
  const FlatOpMetrics* idle =
      FindFlatOpMetrics(flat_db, /*hlo_module_id=*/0, "IDLE");
  ASSERT_NE(idle, nullptr);
  EXPECT_EQ(idle->time_ps(), test_case.expected_idle_ps);
  EXPECT_TRUE(MatchesLegacyOpMetricsDb(
      flat_db, ConvertDeviceTraceXPlaneToOpMetricsDb(xplane, hlo_module_map)));
}

constexpr uint64_t kSpanExceedingInt64MaxPs =
    static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 10;

INSTANTIATE_TEST_SUITE_P(
    XPlaneToFlatOpMetricsDb, GpuTotalTimeParityTest,
    ::testing::Values(
        GpuTotalTimeParityCase{
            .name = "NegativeOffsetsEndingAtZero",
            .events = {
                {.offset_ps = -100, .duration_ps = 50, .scope_range_id = 1},
                {.offset_ps = -20, .duration_ps = 20, .scope_range_id = 2},
            },
            .expected_op_ps = 70,
            .expected_total_ps = 100,
            .expected_idle_ps = 30,
        },
        GpuTotalTimeParityCase{
            .name = "NegativeOffsetEndingBeforeZero",
            .events = {
                {.offset_ps = -100, .duration_ps = 50, .scope_range_id = 1},
            },
            .expected_op_ps = 50,
            .expected_total_ps = 50,
            .expected_idle_ps = 0,
        },
        GpuTotalTimeParityCase{
            .name = "EndOffsetSaturationAvoidsSignedOverflow",
            .events = {
                {.event_name = "MemcpyH2D",
                 .offset_ps = std::numeric_limits<int64_t>::max() - 5,
                 .duration_ps = 20,
                 .program_id = std::nullopt,
                 .hlo_op = std::nullopt},
            },
            .expected_op_ps = 0,
            .expected_total_ps = 5,
            .expected_idle_ps = 5,
        },
        GpuTotalTimeParityCase{
            .name = "SpanExceedingInt64MaxAvoidsSignedOverflow",
            .events = {
                {.event_name = "MemcpyH2D",
                 .offset_ps = -10,
                 .duration_ps = 0,
                 .program_id = std::nullopt,
                 .hlo_op = std::nullopt},
                {.event_name = "MemcpyH2D",
                 .offset_ps = std::numeric_limits<int64_t>::max(),
                 .duration_ps = 0,
                 .program_id = std::nullopt,
                 .hlo_op = std::nullopt},
            },
            .expected_op_ps = 0,
            .expected_total_ps = kSpanExceedingInt64MaxPs,
            .expected_idle_ps = kSpanExceedingInt64MaxPs,
        }),
    [](const ::testing::TestParamInfo<GpuTotalTimeParityCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
