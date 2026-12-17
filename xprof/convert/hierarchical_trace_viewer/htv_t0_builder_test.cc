#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "net/proto2/contrib/parse_proto/parse_text_proto.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xprof {
namespace htv {
namespace {

using ::google::protobuf::contrib::parse_proto::ParseTextProtoOrDie;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::tsl::profiler::FindPlaneWithName;
using ::tsl::profiler::kHostThreadsPlaneName;
using ::tsl::profiler::kMetadataPlaneName;
using ::tsl::profiler::kStepLineName;
using ::tsl::profiler::kTaskEnvPlaneName;
using ::tsl::profiler::kTFStreamzPlaneName;
using ::tsl::profiler::kXlaModuleLineName;
using ::tsl::profiler::XEventVisitor;
using ::tsl::profiler::XPlaneVisitor;

std::vector<std::string> LineNames(const XPlane& plane) {
  std::vector<std::string> names;
  for (const XLine& line : plane.lines()) names.push_back(line.name());
  return names;
}

std::string PlaneStat(const XPlane& plane, absl::string_view name) {
  std::string value;
  XPlaneVisitor(&plane).ForEachStat([&](const tsl::profiler::XStatVisitor& s) {
    if (s.Name() == name) value = s.ToString();
  });
  return value;
}

XSpace BuildT0(const std::vector<XSpace>& chunks) {
  HtvT0Builder builder;
  for (const XSpace& chunk : chunks) builder.AddSpace(chunk);
  return std::move(builder).Finish();
}

TEST(HtvT0BuilderTest, ProfileStartAndLineBaseHelpers) {
  constexpr int64_t kEpochNs = 1'700'000'000'000'000'000;
  EXPECT_EQ(HtvProfileStartNs(XSpace()), 0);
  const XSpace with_start = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000000 }
    }
  )pb");
  EXPECT_EQ(HtvProfileStartNs(with_start), kEpochNs);
  EXPECT_EQ(HtvLineBaseNs(/*line_timestamp_ns=*/500, kEpochNs), kEpochNs);
  EXPECT_EQ(HtvLineBaseNs(/*line_timestamp_ns=*/kEpochNs + 500, kEpochNs), 0);
  EXPECT_EQ(HtvLineBaseNs(/*line_timestamp_ns=*/500, /*profile_start_ns=*/0),
            0);
}

TEST(HtvT0BuilderTest, KeepsTensorCoreT0LinesAndDefersOtherLines) {
  const XSpace space = ParseTextProtoOrDie(R"pb(
    planes {
      id: 7
      name: "/device:TPU:0"
      stats { metadata_id: 1 str_value: "details" }
      stat_metadata {
        key: 1
        value { id: 1 name: "core_details" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "program_id" }
      }
      stat_metadata {
        key: 3
        value { id: 3 name: "step_id" }
      }
      event_metadata {
        key: 1
        value { id: 1 name: "1" }
      }
      event_metadata {
        key: 2
        value {
          id: 2
          name: "jit_train_step(12)"
          display_name: "train_step"
          metadata: "hlo_meta"
          stats { metadata_id: 2 int64_value: 12 }
        }
      }
      event_metadata {
        key: 3
        value { id: 3 name: "fusion.1" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 0 duration_ps: 100000 }
      }
      lines {
        id: 2
        name: "XLA Modules"
        timestamp_ns: 1700000000000000000
        events {
          metadata_id: 2
          offset_ps: 0
          duration_ps: 40000
          stats { metadata_id: 3 int64_value: 7 }
        }
        events { metadata_id: 2 offset_ps: 50000 duration_ps: 40000 }
      }
      lines {
        id: 3
        name: "XLA Ops"
        events { metadata_id: 3 duration_ps: 10000 }
      }
      lines {
        id: 4
        name: "Source code"
        events { metadata_id: 3 duration_ps: 10000 }
      }
      lines { id: 5 name: "XLA TraceMe" }  # Empty lines are not counted.
    }
  )pb");

  // A later chunk repeating the same event name without metadata must not
  // overwrite previously copied event metadata.
  const XSpace chunk2 = ParseTextProtoOrDie(R"pb(
    planes {
      id: 7
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "jit_train_step(12)" }
      }
      lines {
        id: 2
        name: "XLA Modules"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 100000 duration_ps: 30000 }
      }
    }
  )pb");

  XSpace t0 = BuildT0({space, chunk2});
  const XPlane* plane = FindPlaneWithName(t0, "/device:TPU:0");
  ASSERT_NE(plane, nullptr);
  EXPECT_EQ(plane->id(), 7);
  EXPECT_THAT(LineNames(*plane),
              ElementsAre(kStepLineName, kXlaModuleLineName, "+2 tracks"));
  EXPECT_EQ(plane->lines(1).events_size(), 3);
  EXPECT_EQ(plane->lines(1).events(0).duration_ps(), 40'000);
  EXPECT_EQ(plane->lines(1).events(1).offset_ps(), 50'000);
  EXPECT_EQ(plane->lines(2).id(), kHtvPlaceholderLineId);
  EXPECT_THAT(plane->lines(2).events(), IsEmpty());
  EXPECT_EQ(PlaneStat(*plane, "core_details"), "details");

  bool has_module_meta = false;
  bool has_op_meta = false;
  for (const auto& [id, meta] : plane->event_metadata()) {
    if (meta.name() == "jit_train_step(12)" &&
        meta.display_name() == "train_step" && meta.metadata() == "hlo_meta" &&
        meta.stats_size() == 1 && meta.stats(0).int64_value() == 12) {
      has_module_meta = true;
    }
    if (meta.name() == "fusion.1") has_op_meta = true;
  }
  EXPECT_TRUE(has_module_meta);
  EXPECT_FALSE(has_op_meta);
  EXPECT_EQ(plane->lines(1).events(0).stats_size(), 1);
  EXPECT_EQ(plane->lines(1).events(0).stats(0).int64_value(), 7);
}

TEST(HtvT0BuilderTest, DefersNonTensorCoreDevicesAndHostThreadsOnly) {
  const XSpace space = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0 SparseCore 0"
      lines {
        id: 1
        name: "Steps"
        events { metadata_id: 1 }
      }
      lines {
        id: 2
        name: "XLA Ops"
        events { metadata_id: 1 }
      }
    }
    planes {
      name: "#Chip 0"
      lines {
        id: 1
        name: "HBM"
        events { metadata_id: 1 }
      }
    }
    planes {
      name: "/device:CUSTOM:Empty"
      lines { id: 1 name: "No events" }
    }
    planes {
      name: "/host:CPU"
      lines {
        id: 11
        name: "worker-1"
        events { metadata_id: 1 }
      }
      lines {
        id: 12
        name: "worker-2"
        events { metadata_id: 1 }
      }
      lines { id: 13 name: "idle" }
    }
    planes {
      name: "/host:python-tracer [42]"
      lines {
        id: 21
        name: "py-thread"
        events { metadata_id: 1 }
      }
    }
    planes {
      name: "/host:tfstreamz"
      lines {
        id: 1
        name: "metrics"
        events { metadata_id: 1 }
      }
    }
    planes { name: "/host:metadata" }
  )pb");

  XSpace t0 = BuildT0({space});
  EXPECT_THAT(LineNames(*FindPlaneWithName(t0, "/device:TPU:0 SparseCore 0")),
              ElementsAre("+2 tracks"));
  EXPECT_THAT(LineNames(*FindPlaneWithName(t0, "#Chip 0")),
              ElementsAre("+1 tracks"));
  EXPECT_THAT(LineNames(*FindPlaneWithName(t0, "/device:CUSTOM:Empty")),
              IsEmpty());
  const XPlane* host = FindPlaneWithName(t0, kHostThreadsPlaneName);
  ASSERT_NE(host, nullptr);
  EXPECT_THAT(LineNames(*host), ElementsAre("+2 threads"));
  EXPECT_EQ(host->lines(0).id(), kHtvPlaceholderLineId);
  const XPlane* py_subproc = FindPlaneWithName(t0, "/host:python-tracer [42]");
  ASSERT_NE(py_subproc, nullptr);
  EXPECT_THAT(LineNames(*py_subproc), ElementsAre("+1 threads"));
  EXPECT_EQ(FindPlaneWithName(t0, kTFStreamzPlaneName), nullptr);
  EXPECT_EQ(FindPlaneWithName(t0, kMetadataPlaneName), nullptr);
}

TEST(HtvT0BuilderTest, MakesNormalizedTimestampsAbsoluteAndMergesChunks) {
  const XSpace chunk1 = ParseTextProtoOrDie(R"pb(
    hostnames: "host-a"
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "profile_stop_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000000 }
      stats { metadata_id: 2 uint64_value: 1700000000000002000 }
    }
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "step2" }
      }
      event_metadata {
        key: 2
        value { id: 2 name: "agg" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 1000
        events { metadata_id: 1 offset_ps: 0 duration_ps: 100000 }
        events { metadata_id: 2 num_occurrences: 5 duration_ps: 50000 }
      }
      lines {
        id: 3
        name: "XLA Ops"
        events { metadata_id: 1 }
      }
    }
  )pb");
  const XSpace chunk2 = ParseTextProtoOrDie(R"pb(
    hostnames: "host-a"
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "profile_stop_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000500 }
      stats { metadata_id: 2 uint64_value: 1700000000000003000 }
    }
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "step1" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 0
        events { metadata_id: 1 offset_ps: 0 duration_ps: 100000 }
      }
      lines {
        id: 4
        name: "TC Overlay"
        events { metadata_id: 1 }
      }
    }
  )pb");

  XSpace t0 = BuildT0({chunk1, chunk2});
  EXPECT_THAT(t0.hostnames(), ElementsAre("host-a"));
  const XPlane* env = FindPlaneWithName(t0, kTaskEnvPlaneName);
  ASSERT_NE(env, nullptr);
  EXPECT_EQ(PlaneStat(*env, "profile_start_time"), "1700000000000000000");
  EXPECT_EQ(PlaneStat(*env, "profile_stop_time"), "1700000000000003000");

  const XPlane* tpu = FindPlaneWithName(t0, "/device:TPU:0");
  ASSERT_NE(tpu, nullptr);
  EXPECT_THAT(LineNames(*tpu), ElementsAre(kStepLineName, "+2 tracks"));
  EXPECT_EQ(tpu->lines(0).timestamp_ns(), 1'700'000'000'000'000'500);
  std::vector<std::pair<std::string, int64_t>> offsets;
  std::vector<std::pair<std::string, int64_t>> aggregated;
  XPlaneVisitor(tpu).ForEachLine([&](const tsl::profiler::XLineVisitor& l) {
    l.ForEachEvent([&](const XEventVisitor& ev) {
      if (ev.IsAggregatedEvent()) {
        aggregated.emplace_back(std::string(ev.Name()), ev.NumOccurrences());
      } else {
        offsets.emplace_back(std::string(ev.Name()), ev.OffsetPs());
      }
    });
  });
  EXPECT_THAT(offsets, ElementsAre(Pair("step1", 0), Pair("step2", 500'000)));
  EXPECT_THAT(aggregated, ElementsAre(Pair("agg", 5)));
}

TEST(HtvT0BuilderTest, ReusesProfileStartForChunksWithoutTaskEnvironment) {
  const XSpace chunk1 = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000000 }
    }
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "step1" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 0 duration_ps: 10000 }
      }
    }
  )pb");
  // Chunk 2 omits Task Environment and carries a normalized line timestamp.
  const XSpace chunk2 = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "step2" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 500
        events { metadata_id: 1 offset_ps: 0 duration_ps: 10000 }
      }
    }
  )pb");

  // A zero profile_start_time is treated as absent and ignored.
  const XSpace zero_start = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stats { metadata_id: 1 uint64_value: 0 }
    }
  )pb");

  // Works whether Task Environment arrives before or after the normalized
  // chunk, and ignores an earlier profile_start_time = 0.
  for (const auto& chunks : {std::vector<XSpace>{zero_start, chunk1, chunk2},
                             std::vector<XSpace>{zero_start, chunk2, chunk1}}) {
    XSpace t0 = BuildT0(chunks);
    const XPlane* env = FindPlaneWithName(t0, kTaskEnvPlaneName);
    ASSERT_NE(env, nullptr);
    EXPECT_EQ(PlaneStat(*env, "profile_start_time"), "1700000000000000000");
    const XPlane* tpu = FindPlaneWithName(t0, "/device:TPU:0");
    ASSERT_NE(tpu, nullptr);
    ASSERT_EQ(tpu->lines_size(), 1);
    EXPECT_EQ(tpu->lines(0).timestamp_ns(), 1'700'000'000'000'000'000);
    std::vector<std::pair<std::string, int64_t>> offsets;
    XPlaneVisitor(tpu).ForEachLine([&](const tsl::profiler::XLineVisitor& l) {
      l.ForEachEvent([&](const XEventVisitor& ev) {
        offsets.emplace_back(std::string(ev.Name()), ev.OffsetPs());
      });
    });
    EXPECT_THAT(offsets, ElementsAre(Pair("step1", 0), Pair("step2", 500'000)));
  }
}

TEST(HtvT0BuilderTest, HandlesMalformedInputClampingAndPlaceholderCollision) {
  const XSpace malformed = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "profile_stop_time" }
      }
      stats { metadata_id: 1 str_value: "bad" }
      stats { metadata_id: 2 int64_value: -1 }
    }
    planes {
      name: "/device:CUSTOM:Macro Stages"
      lines {
        id: 1
        events { metadata_id: 1 }
      }
    }
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "jit_train(1)" }
      }
      lines {
        id: 2147483647
        name: "XLA Modules"
        events { metadata_id: 12345 }  # Missing metadata is skipped.
        events { metadata_id: 1 offset_ps: 10000 }
      }
      lines {
        id: 2
        name: "XLA Ops"
        events { metadata_id: 1 }
      }
    }
  )pb");
  const XSpace valid_stop = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_stop_time" }
      }
      stats { metadata_id: 1 int64_value: 200 }
    }
  )pb");

  XSpace t0 = BuildT0({malformed, valid_stop});
  const XPlane* env = FindPlaneWithName(t0, kTaskEnvPlaneName);
  ASSERT_NE(env, nullptr);
  EXPECT_THAT(PlaneStat(*env, "profile_start_time"), IsEmpty());
  EXPECT_EQ(PlaneStat(*env, "profile_stop_time"), "200");
  EXPECT_EQ(FindPlaneWithName(t0, "/device:CUSTOM:Macro Stages"), nullptr);
  const XPlane* tpu = FindPlaneWithName(t0, "/device:TPU:0");
  ASSERT_NE(tpu, nullptr);
  // Existing INT32_MAX line is preserved; deferred placeholder is not added.
  EXPECT_THAT(LineNames(*tpu), ElementsAre(kXlaModuleLineName));
  EXPECT_EQ(tpu->lines(0).events_size(), 1);

  // An earlier chunk whose events are all skipped must neither leave an empty
  // XLine (which would suppress "+N tracks" if its id collides with
  // kHtvPlaceholderLineId) nor pin the timestamp to 0 for later epoch chunks.
  const XSpace skipped_zero = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0"
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 0
        events { metadata_id: 99999 offset_ps: 0 }
      }
      lines {
        id: 2147483647
        name: "XLA Modules"
        timestamp_ns: 0
        events { metadata_id: 99999 offset_ps: 0 }
      }
      lines {
        id: 2
        name: "XLA Ops"
        events { metadata_id: 1 }
      }
    }
  )pb");
  XSpace skipped_only = BuildT0({skipped_zero});
  const XPlane* skipped_only_tpu =
      FindPlaneWithName(skipped_only, "/device:TPU:0");
  ASSERT_NE(skipped_only_tpu, nullptr);
  EXPECT_THAT(LineNames(*skipped_only_tpu), ElementsAre("+1 tracks"));

  const XSpace valid_epoch = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "step1" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 10000 }
      }
    }
  )pb");
  XSpace after_skipped = BuildT0({skipped_zero, valid_epoch});
  const XPlane* after_skipped_tpu =
      FindPlaneWithName(after_skipped, "/device:TPU:0");
  ASSERT_NE(after_skipped_tpu, nullptr);
  EXPECT_THAT(LineNames(*after_skipped_tpu),
              ElementsAre(kStepLineName, "+1 tracks"));
  EXPECT_EQ(after_skipped_tpu->lines(0).timestamp_ns(),
            1'700'000'000'000'000'000);
  ASSERT_EQ(after_skipped_tpu->lines(0).events_size(), 1);
  EXPECT_EQ(after_skipped_tpu->lines(0).events(0).offset_ps(), 10'000);

  // Large timestamp delta clamps to int64_t::max() in both chunk orders.
  const XSpace epoch = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "epoch" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 10000 }
      }
    }
  )pb");
  const XSpace zero = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/device:TPU:0"
      event_metadata {
        key: 1
        value { id: 1 name: "zero" }
      }
      lines {
        id: 1
        name: "Steps"
        timestamp_ns: 0
        events { metadata_id: 1 offset_ps: 5000 }
      }
    }
  )pb");
  for (const auto& chunks :
       {std::vector<XSpace>{epoch, zero}, std::vector<XSpace>{zero, epoch}}) {
    XSpace clamped = BuildT0(chunks);
    const XPlane* plane = FindPlaneWithName(clamped, "/device:TPU:0");
    ASSERT_NE(plane, nullptr);
    std::vector<std::pair<std::string, int64_t>> offsets;
    XPlaneVisitor(plane).ForEachLine([&](const tsl::profiler::XLineVisitor& l) {
      l.ForEachEvent([&](const XEventVisitor& ev) {
        offsets.emplace_back(std::string(ev.Name()), ev.OffsetPs());
      });
    });
    EXPECT_THAT(offsets,
                UnorderedElementsAre(
                    Pair("zero", 5'000),
                    Pair("epoch", std::numeric_limits<int64_t>::max())));
  }
}

}  // namespace
}  // namespace htv
}  // namespace xprof
