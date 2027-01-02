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

#include "xprof/convert/gpu_hlo_tracker.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/utils/gpu_event_stats.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/op_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr absl::string_view kSimpleHlo = R"(
  HloModule test_module
  ENTRY test {
    p0 = f32[4]{0} parameter(0)
    ROOT neg.1 = f32[4]{0} negate(p0)
  }
)";

struct RecordedOp {
  uint64_t program_id = 0;
  std::string name;
  bool is_eager = false;
  uint64_t occurrences = 0;
  uint64_t time_ps = 0;
  int64_t flops = 0;
  int64_t bytes_accessed = 0;
  int64_t model_flops = 0;
  double vdd_energy_j = 0.0;
};

class RecordingBuilder {
 public:
  void EnterOp(const DeviceOpMetricsDbBuilder::OpIdentifier& op_id,
               const DeviceOpMetricsDbBuilder::OpData& event_data) {
    entries_.push_back(RecordedOp{
        .program_id = op_id.program_id,
        .name = std::string(op_id.name),
        .is_eager = event_data.is_eager,
        .occurrences = event_data.occurrences,
        .time_ps = event_data.time_ps,
        .flops = event_data.flops,
        .bytes_accessed = event_data.bytes_accessed,
        .model_flops = event_data.model_flops,
        .vdd_energy_j = event_data.vdd_energy_j,
    });
  }

  const std::vector<RecordedOp>& entries() const { return entries_; }

 private:
  std::vector<RecordedOp> entries_;
};

GpuEventStats MakeStats(std::optional<uint64_t> program_id,
                        std::optional<int64_t> group_id = std::nullopt,
                        std::optional<int64_t> scope_range_id = std::nullopt,
                        bool is_eager = false) {
  tsl::profiler::XPlane plane;
  tsl::profiler::XLine line;
  tsl::profiler::XEvent event;
  tsl::profiler::XPlaneVisitor plane_visitor(&plane);
  tsl::profiler::XEventVisitor event_visitor(&plane_visitor, &line, &event);
  GpuEventStats stats(&event_visitor);
  stats.program_id = program_id;
  stats.group_id = group_id;
  stats.scope_range_id = scope_range_id;
  stats.is_eager = is_eager;
  return stats;
}

TEST(GpuHloTrackerTest, NullInstructionFlushesPendingAndIgnoresEmpty) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  tracker.Advance(nullptr, MakeStats(/*program_id=*/1), {.duration_ps = 5},
                  builder);
  EXPECT_THAT(builder.entries(), IsEmpty());

  tracker.Advance(&instruction, MakeStats(/*program_id=*/1),
                  {.duration_ps = 10}, builder);
  EXPECT_THAT(builder.entries(), IsEmpty());

  tracker.Advance(nullptr, MakeStats(/*program_id=*/1), {.duration_ps = 20},
                  builder);
  ASSERT_THAT(builder.entries(), SizeIs(1));
  EXPECT_EQ(builder.entries()[0].program_id, 1);
  EXPECT_EQ(builder.entries()[0].name, "neg.1");
  EXPECT_EQ(builder.entries()[0].occurrences, 1);
  EXPECT_EQ(builder.entries()[0].time_ps, 10);

  tracker.Flush(builder);
  EXPECT_THAT(builder.entries(), SizeIs(1));
}

TEST(GpuHloTrackerTest, UnsetProgramIdFlushesPendingAndIgnoresEmpty) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  tracker.Advance(&instruction, MakeStats(/*program_id=*/std::nullopt),
                  {.duration_ps = 5}, builder);
  EXPECT_THAT(builder.entries(), IsEmpty());

  tracker.Advance(&instruction, MakeStats(/*program_id=*/2),
                  {.duration_ps = 15}, builder);
  tracker.Advance(&instruction, MakeStats(/*program_id=*/std::nullopt),
                  {.duration_ps = 25}, builder);
  ASSERT_THAT(builder.entries(), SizeIs(1));
  EXPECT_EQ(builder.entries()[0].program_id, 2);
  EXPECT_EQ(builder.entries()[0].time_ps, 15);

  tracker.Flush(builder);
  EXPECT_THAT(builder.entries(), SizeIs(1));
}

TEST(GpuHloTrackerTest, NegativeFlopsAndBytesFloorAtZero) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  // Negative values on the only sub-event floor at 0.
  tracker.Advance(&instruction,
                  MakeStats(/*program_id=*/1, /*group_id=*/std::nullopt,
                            /*scope_range_id=*/1),
                  {.duration_ps = 10, .flops = -50, .bytes_accessed = -100},
                  builder);

  // Negative followed by positive retains the positive maximum.
  GpuEventStats scope_two = MakeStats(
      /*program_id=*/1, /*group_id=*/std::nullopt, /*scope_range_id=*/2);
  tracker.Advance(&instruction, scope_two,
                  {.duration_ps = 5, .flops = -50, .bytes_accessed = -100},
                  builder);
  tracker.Advance(&instruction, scope_two,
                  {.duration_ps = 7, .flops = 300, .bytes_accessed = 400},
                  builder);

  // Positive followed by negative retains the positive maximum.
  GpuEventStats scope_three = MakeStats(
      /*program_id=*/1, /*group_id=*/std::nullopt, /*scope_range_id=*/3);
  tracker.Advance(&instruction, scope_three,
                  {.duration_ps = 8, .flops = 300, .bytes_accessed = 400},
                  builder);
  tracker.Advance(&instruction, scope_three,
                  {.duration_ps = 9, .flops = -50, .bytes_accessed = -100},
                  builder);
  tracker.Flush(builder);

  ASSERT_THAT(builder.entries(), SizeIs(3));
  EXPECT_EQ(builder.entries()[0].flops, 0);
  EXPECT_EQ(builder.entries()[0].bytes_accessed, 0);
  EXPECT_EQ(builder.entries()[0].model_flops, 0);

  EXPECT_EQ(builder.entries()[1].occurrences, 1);
  EXPECT_EQ(builder.entries()[1].time_ps, 12);
  EXPECT_EQ(builder.entries()[1].flops, 300);
  EXPECT_EQ(builder.entries()[1].bytes_accessed, 400);
  EXPECT_EQ(builder.entries()[1].model_flops, 300);

  EXPECT_EQ(builder.entries()[2].occurrences, 1);
  EXPECT_EQ(builder.entries()[2].time_ps, 17);
  EXPECT_EQ(builder.entries()[2].flops, 300);
  EXPECT_EQ(builder.entries()[2].bytes_accessed, 400);
  EXPECT_EQ(builder.entries()[2].model_flops, 300);
}

TEST(GpuHloTrackerTest,
     SameInstructionPointerWithDifferentProgramIdDoesNotCoalesce) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  tracker.Advance(
      &instruction,
      MakeStats(/*program_id=*/1, /*group_id=*/7, /*scope_range_id=*/9),
      {.duration_ps = 10, .flops = 100, .bytes_accessed = 200}, builder);
  tracker.Advance(
      &instruction,
      MakeStats(/*program_id=*/2, /*group_id=*/7, /*scope_range_id=*/9),
      {.duration_ps = 20, .flops = 300, .bytes_accessed = 400}, builder);
  tracker.Flush(builder);

  ASSERT_THAT(builder.entries(), SizeIs(2));
  EXPECT_EQ(builder.entries()[0].program_id, 1);
  EXPECT_EQ(builder.entries()[0].occurrences, 1);
  EXPECT_EQ(builder.entries()[0].time_ps, 10);
  EXPECT_EQ(builder.entries()[0].flops, 100);
  EXPECT_EQ(builder.entries()[0].bytes_accessed, 200);

  EXPECT_EQ(builder.entries()[1].program_id, 2);
  EXPECT_EQ(builder.entries()[1].occurrences, 1);
  EXPECT_EQ(builder.entries()[1].time_ps, 20);
  EXPECT_EQ(builder.entries()[1].flops, 300);
  EXPECT_EQ(builder.entries()[1].bytes_accessed, 400);
}

TEST(GpuHloTrackerTest, CoalescesMatchingProgramIdAndLatchesIsEager) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  tracker.Advance(&instruction,
                  MakeStats(/*program_id=*/1, /*group_id=*/7,
                            /*scope_range_id=*/9, /*is_eager=*/true),
                  {.duration_ps = 10,
                   .vdd_energy_j = 1.5,
                   .flops = 100,
                   .bytes_accessed = 500},
                  builder);
  tracker.Advance(&instruction,
                  MakeStats(/*program_id=*/1, /*group_id=*/7,
                            /*scope_range_id=*/9, /*is_eager=*/false),
                  {.duration_ps = 25,
                   .vdd_energy_j = 2.0,
                   .flops = 400,
                   .bytes_accessed = 200},
                  builder);
  tracker.Flush(builder);

  ASSERT_THAT(builder.entries(), SizeIs(1));
  EXPECT_EQ(builder.entries()[0].program_id, 1);
  EXPECT_TRUE(builder.entries()[0].is_eager);
  EXPECT_EQ(builder.entries()[0].occurrences, 1);
  EXPECT_EQ(builder.entries()[0].time_ps, 35);
  EXPECT_EQ(builder.entries()[0].flops, 400);
  EXPECT_EQ(builder.entries()[0].bytes_accessed, 500);
  EXPECT_EQ(builder.entries()[0].model_flops, 400);
  EXPECT_DOUBLE_EQ(builder.entries()[0].vdd_energy_j, 3.5);
}

TEST(GpuHloTrackerTest, DoubleFlushAndEmptyFlushEmitNothing) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module =
      xla::ParseAndReturnUnverifiedModule(kSimpleHlo);
  ASSERT_TRUE(hlo_module.ok()) << hlo_module.status();
  HloInstructionWrapper instruction(
      (*hlo_module)->entry_computation()->root_instruction());

  GpuHloTracker tracker;
  RecordingBuilder builder;

  tracker.Flush(builder);
  EXPECT_THAT(builder.entries(), IsEmpty());

  tracker.Advance(&instruction, MakeStats(/*program_id=*/1),
                  {.duration_ps = 12}, builder);
  tracker.Flush(builder);
  ASSERT_THAT(builder.entries(), SizeIs(1));
  EXPECT_EQ(builder.entries()[0].program_id, 1);
  EXPECT_EQ(builder.entries()[0].time_ps, 12);

  tracker.Flush(builder);
  EXPECT_THAT(builder.entries(), SizeIs(1));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
