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

HtvT0Result BuildT0(const std::vector<XSpace>& chunks) {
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

  HtvT0Result result = BuildT0({space, chunk2});
  const XPlane* plane = FindPlaneWithName(result.space, "/device:TPU:0");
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

  HtvT0Result result = BuildT0({space});
  EXPECT_THAT(
      LineNames(*FindPlaneWithName(result.space, "/device:TPU:0 SparseCore 0")),
      ElementsAre("+2 tracks"));
  EXPECT_THAT(LineNames(*FindPlaneWithName(result.space, "#Chip 0")),
              ElementsAre("+1 tracks"));
  EXPECT_THAT(
      LineNames(*FindPlaneWithName(result.space, "/device:CUSTOM:Empty")),
      IsEmpty());
  const XPlane* host = FindPlaneWithName(result.space, kHostThreadsPlaneName);
  ASSERT_NE(host, nullptr);
  EXPECT_THAT(LineNames(*host), ElementsAre("+2 threads"));
  EXPECT_EQ(host->lines(0).id(), kHtvPlaceholderLineId);
  const XPlane* py_subproc =
      FindPlaneWithName(result.space, "/host:python-tracer [42]");
  ASSERT_NE(py_subproc, nullptr);
  EXPECT_THAT(LineNames(*py_subproc), ElementsAre("+1 threads"));
  EXPECT_EQ(FindPlaneWithName(result.space, kTFStreamzPlaneName), nullptr);
  EXPECT_EQ(FindPlaneWithName(result.space, kMetadataPlaneName), nullptr);
  EXPECT_THAT(PinnedLineIdsByPlane(result.rl_summary), IsEmpty());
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

  HtvT0Result result = BuildT0({chunk1, chunk2});
  EXPECT_THAT(result.space.hostnames(), ElementsAre("host-a"));
  const XPlane* env = FindPlaneWithName(result.space, kTaskEnvPlaneName);
  ASSERT_NE(env, nullptr);
  EXPECT_EQ(PlaneStat(*env, "profile_start_time"), "1700000000000000000");
  EXPECT_EQ(PlaneStat(*env, "profile_stop_time"), "1700000000000003000");

  const XPlane* tpu = FindPlaneWithName(result.space, "/device:TPU:0");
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
    HtvT0Result result = BuildT0(chunks);
    const XPlane* env = FindPlaneWithName(result.space, kTaskEnvPlaneName);
    ASSERT_NE(env, nullptr);
    EXPECT_EQ(PlaneStat(*env, "profile_start_time"), "1700000000000000000");
    const XPlane* tpu = FindPlaneWithName(result.space, "/device:TPU:0");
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

  HtvT0Result result = BuildT0({malformed, valid_stop});
  const XPlane* env = FindPlaneWithName(result.space, kTaskEnvPlaneName);
  ASSERT_NE(env, nullptr);
  EXPECT_THAT(PlaneStat(*env, "profile_start_time"), IsEmpty());
  EXPECT_EQ(PlaneStat(*env, "profile_stop_time"), "200");
  EXPECT_EQ(FindPlaneWithName(result.space, "/device:CUSTOM:Macro Stages"),
            nullptr);
  const XPlane* tpu = FindPlaneWithName(result.space, "/device:TPU:0");
  ASSERT_NE(tpu, nullptr);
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
  HtvT0Result skipped_only = BuildT0({skipped_zero});
  const XPlane* skipped_only_tpu =
      FindPlaneWithName(skipped_only.space, "/device:TPU:0");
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
  HtvT0Result after_skipped = BuildT0({skipped_zero, valid_epoch});
  const XPlane* after_skipped_tpu =
      FindPlaneWithName(after_skipped.space, "/device:TPU:0");
  ASSERT_NE(after_skipped_tpu, nullptr);
  EXPECT_THAT(LineNames(*after_skipped_tpu),
              ElementsAre(kStepLineName, "+1 tracks"));
  EXPECT_EQ(after_skipped_tpu->lines(0).timestamp_ns(),
            1'700'000'000'000'000'000);
  ASSERT_EQ(after_skipped_tpu->lines(0).events_size(), 1);
  EXPECT_EQ(after_skipped_tpu->lines(0).events(0).offset_ps(), 10'000);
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
    HtvT0Result clamped = BuildT0(chunks);
    const XPlane* plane = FindPlaneWithName(clamped.space, "/device:TPU:0");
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

TEST(HtvT0BuilderTest, PinsRlHostThreadsAndBuildsTypedSummary) {
  const XSpace space = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000000 }
    }
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      stat_metadata {
        key: 3
        value { id: 3 name: "rl_role" }
      }
      stat_metadata {
        key: 4
        value { id: 4 name: "rl_placement" }
      }
      event_metadata {
        key: 1
        value { id: 1 name: "train" }
      }
      lines {
        id: 5
        name: "python3"
        timestamp_ns: 100
        events {
          metadata_id: 1
          offset_ps: 50000
          duration_ps: 400000
          stats { metadata_id: 1 str_value: "peft_train" }
          stats { metadata_id: 2 str_value: "7" }
          stats { metadata_id: 3 str_value: "actor" }
          stats { metadata_id: 4 str_value: "disaggregated" }
        }
        # Empty stage and non-numeric rl_step are ignored.
        events {
          metadata_id: 1
          stats { metadata_id: 1 str_value: "" }
          stats { metadata_id: 2 int64_value: 1 }
        }
        events {
          metadata_id: 1
          stats { metadata_id: 1 str_value: "bad" }
          stats { metadata_id: 2 str_value: "nan" }
        }
      }
      lines {
        id: 6
        name: "pool-1"
        events { metadata_id: 1 }
      }
    }
  )pb");

  HtvT0Result result = BuildT0({space});
  const XPlane* host = FindPlaneWithName(result.space, kHostThreadsPlaneName);
  ASSERT_NE(host, nullptr);
  EXPECT_THAT(LineNames(*host), ElementsAre("python3", "+1 threads"));
  EXPECT_EQ(host->lines(0).id(), 5);
  EXPECT_EQ(host->lines(0).timestamp_ns(), 1'700'000'000'000'000'100);
  EXPECT_THAT(host->lines(0).events(), IsEmpty());
  EXPECT_THAT(PinnedLineIdsByPlane(result.rl_summary),
              UnorderedElementsAre(Pair("/host:CPU", ElementsAre(5))));

  EXPECT_EQ(result.rl_summary.host_kind, HtvHostKind::kCoordinator);
  EXPECT_EQ(result.rl_summary.rl_placement, "disaggregated");
  ASSERT_EQ(result.rl_summary.stage_lines.size(), 1);
  const HtvStageLine& line = result.rl_summary.stage_lines[0];
  EXPECT_EQ(line.plane_name, "/host:CPU");
  EXPECT_EQ(line.line_id, 5);
  EXPECT_EQ(line.name, "python3");
  EXPECT_EQ(line.timestamp_ns, 1'700'000'000'000'000'100);
  ASSERT_EQ(line.events.size(), 1);
  EXPECT_EQ(line.events[0].stage, "peft_train");
  EXPECT_EQ(line.events[0].rl_step, 7);
  EXPECT_EQ(line.events[0].role, "actor");
  EXPECT_EQ(line.events[0].offset_ps, 50'000);
  EXPECT_EQ(line.events[0].duration_ps, 400'000);
}

TEST(HtvT0BuilderTest, DetectsHostKindPrecedenceAndRebasesStageLines) {
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/device:TPU:0" }
              planes { name: "/device:CUSTOM:Megascale Trace" }
              planes { name: "/host:python-tracer" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kTpuWorker);
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/device:GPU:0" }
              planes { name: "/host:python-tracer" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kUnknown);
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/host:python-tracer" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kCoordinator);
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/host:python-tracer" }
              planes { name: "/device:CUSTOM:Megascale Trace" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kCoordinator);
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/host:python-tracer [42]" }
              planes { name: "/device:CUSTOM:Megascale Trace" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kCoordinator);
  EXPECT_EQ(BuildT0({ParseTextProtoOrDie(R"pb(
              planes { name: "/device:CUSTOM:Megascale Trace" }
            )pb")})
                .rl_summary.host_kind,
            HtvHostKind::kPathwaysClient);
  EXPECT_EQ(BuildT0({XSpace()}).rl_summary.host_kind, HtvHostKind::kUnknown);

  // Stage events across chunks with large timestamp delta sort and clamp.
  const XSpace chunk1 = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 1700000000000000000
        events {
          metadata_id: 1
          offset_ps: 20000
          stats { metadata_id: 1 str_value: "train" }
          stats { metadata_id: 2 uint64_value: 2 }
        }
      }
    }
  )pb");
  const XSpace chunk2 = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 0
        events {
          metadata_id: 1
          offset_ps: 5000
          stats { metadata_id: 1 str_value: "rollout" }
          stats { metadata_id: 2 int64_value: 1 }
        }
      }
    }
  )pb");
  HtvT0Result merged = BuildT0({chunk1, chunk2});
  // All threads on /host:CPU are pinned, so no "+0 threads" placeholder
  // appears.
  const XPlane* merged_host =
      FindPlaneWithName(merged.space, kHostThreadsPlaneName);
  ASSERT_NE(merged_host, nullptr);
  EXPECT_THAT(LineNames(*merged_host), ElementsAre("python3"));
  ASSERT_EQ(merged.rl_summary.stage_lines.size(), 1);
  EXPECT_EQ(merged.rl_summary.stage_lines[0].timestamp_ns, 0);
  ASSERT_EQ(merged.rl_summary.stage_lines[0].events.size(), 2);
  EXPECT_EQ(merged.rl_summary.stage_lines[0].events[0].offset_ps, 5'000);
  EXPECT_EQ(merged.rl_summary.stage_lines[0].events[1].offset_ps,
            std::numeric_limits<int64_t>::max());

  // An earlier non-stage chunk shares its earliest timestamp base with both the
  // pinned T1 line and the summary stage line.
  const XSpace non_stage_earlier = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 1700000000000000000
        events { metadata_id: 1 offset_ps: 0 }
      }
    }
  )pb");
  const XSpace stage_later = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 1700000000000001000
        events {
          metadata_id: 1
          offset_ps: 20000
          stats { metadata_id: 1 str_value: "train" }
          stats { metadata_id: 2 int64_value: 1 }
        }
      }
    }
  )pb");
  HtvT0Result shared_base = BuildT0({non_stage_earlier, stage_later});
  const XPlane* shared_host =
      FindPlaneWithName(shared_base.space, kHostThreadsPlaneName);
  ASSERT_NE(shared_host, nullptr);
  ASSERT_EQ(shared_host->lines_size(), 1);
  EXPECT_EQ(shared_host->lines(0).timestamp_ns(), 1'700'000'000'000'000'000);
  ASSERT_EQ(shared_base.rl_summary.stage_lines.size(), 1);
  EXPECT_EQ(shared_base.rl_summary.stage_lines[0].timestamp_ns,
            1'700'000'000'000'000'000);
  ASSERT_EQ(shared_base.rl_summary.stage_lines[0].events.size(), 1);
  EXPECT_EQ(shared_base.rl_summary.stage_lines[0].events[0].offset_ps,
            1'020'000);

  // Normalized host stage events arriving before Task Environment are shifted
  // to epoch time once Task Environment arrives.
  const XSpace host_before_env = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 200
        events {
          metadata_id: 1
          offset_ps: 5000
          stats { metadata_id: 1 str_value: "rollout" }
          stats { metadata_id: 2 int64_value: 1 }
        }
      }
    }
  )pb");
  const XSpace late_env = ParseTextProtoOrDie(R"pb(
    planes {
      name: "Task Environment"
      stat_metadata {
        key: 1
        value { id: 1 name: "profile_start_time" }
      }
      stats { metadata_id: 1 uint64_value: 1700000000000000000 }
    }
  )pb");
  HtvT0Result shifted = BuildT0({host_before_env, late_env});
  const XPlane* shifted_host =
      FindPlaneWithName(shifted.space, kHostThreadsPlaneName);
  ASSERT_NE(shifted_host, nullptr);
  EXPECT_EQ(shifted_host->lines(0).timestamp_ns(), 1'700'000'000'000'000'200);
  ASSERT_EQ(shifted.rl_summary.stage_lines.size(), 1);
  EXPECT_EQ(shifted.rl_summary.stage_lines[0].timestamp_ns,
            1'700'000'000'000'000'200);
  EXPECT_EQ(shifted.rl_summary.stage_lines[0].events[0].offset_ps, 5'000);

  // Mixed epoch + normalized stage chunks before Task Environment keep the
  // earliest epoch base after shifting so offsets remain non-negative.
  const XSpace epoch_before_env = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        timestamp_ns: 1700000000000000000
        events {
          metadata_id: 1
          offset_ps: 1000
          stats { metadata_id: 1 str_value: "weight_sync" }
          stats { metadata_id: 2 int64_value: 0 }
        }
      }
    }
  )pb");
  HtvT0Result mixed_before_env =
      BuildT0({epoch_before_env, host_before_env, late_env});
  ASSERT_EQ(mixed_before_env.rl_summary.stage_lines.size(), 1);
  EXPECT_EQ(mixed_before_env.rl_summary.stage_lines[0].timestamp_ns,
            1'700'000'000'000'000'000);
  ASSERT_EQ(mixed_before_env.rl_summary.stage_lines[0].events.size(), 2);
  EXPECT_EQ(mixed_before_env.rl_summary.stage_lines[0].events[0].offset_ps,
            1'000);
  EXPECT_EQ(mixed_before_env.rl_summary.stage_lines[0].events[1].offset_ps,
            205'000);

  // Mixed non-stage epoch chunk + normalized stage chunk before Task
  // Environment preserves the earlier epoch timestamp on both the pinned T1
  // line and the stage line after shifting.
  HtvT0Result mixed_non_stage_before_env =
      BuildT0({non_stage_earlier, host_before_env, late_env});
  const XPlane* mixed_non_stage_host = FindPlaneWithName(
      mixed_non_stage_before_env.space, kHostThreadsPlaneName);
  ASSERT_NE(mixed_non_stage_host, nullptr);
  ASSERT_EQ(mixed_non_stage_host->lines_size(), 1);
  EXPECT_EQ(mixed_non_stage_host->lines(0).timestamp_ns(),
            1'700'000'000'000'000'000);
  ASSERT_EQ(mixed_non_stage_before_env.rl_summary.stage_lines.size(), 1);
  EXPECT_EQ(mixed_non_stage_before_env.rl_summary.stage_lines[0].timestamp_ns,
            1'700'000'000'000'000'000);
  ASSERT_EQ(mixed_non_stage_before_env.rl_summary.stage_lines[0].events.size(),
            1);
  EXPECT_EQ(
      mixed_non_stage_before_env.rl_summary.stage_lines[0].events[0].offset_ps,
      205'000);
}

TEST(HtvT0BuilderTest,
     RecordsPlacementOnlyPlaneAndPreservesHostPlaceholderIdCollision) {
  const XSpace placement_only = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "rl_placement" }
      }
      lines {
        id: 1
        name: "python3"
        events {
          metadata_id: 1
          stats { metadata_id: 1 str_value: "colocated" }
        }
      }
    }
  )pb");
  EXPECT_EQ(BuildT0({placement_only}).rl_summary.rl_placement, "colocated");

  // A pinned host thread whose id equals kHtvPlaceholderLineId must not be
  // overwritten by the "+N threads" placeholder.
  const XSpace collision = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 2147483647
        name: "python3"
        events {
          metadata_id: 1
          stats { metadata_id: 1 str_value: "rollout" }
          stats { metadata_id: 2 int64_value: 1 }
        }
      }
      lines {
        id: 2
        name: "worker"
        events { metadata_id: 1 }
      }
    }
  )pb");
  HtvT0Result result = BuildT0({collision});
  const XPlane* host = FindPlaneWithName(result.space, kHostThreadsPlaneName);
  ASSERT_NE(host, nullptr);
  EXPECT_THAT(LineNames(*host), ElementsAre("python3"));
  EXPECT_THAT(PinnedLineIdsByPlane(result.rl_summary),
              UnorderedElementsAre(
                  Pair("/host:CPU", ElementsAre(kHtvPlaceholderLineId))));

  // A uint64 rl_step above INT64_MAX is skipped rather than wrapping negative.
  const XSpace huge_step = ParseTextProtoOrDie(R"pb(
    planes {
      name: "/host:CPU"
      stat_metadata {
        key: 1
        value { id: 1 name: "stage" }
      }
      stat_metadata {
        key: 2
        value { id: 2 name: "rl_step" }
      }
      lines {
        id: 1
        name: "python3"
        events {
          metadata_id: 1
          stats { metadata_id: 1 str_value: "rollout" }
          stats { metadata_id: 2 uint64_value: 9223372036854775808 }
        }
      }
    }
  )pb");
  HtvT0Result huge_step_result = BuildT0({huge_step});
  EXPECT_THAT(huge_step_result.rl_summary.stage_lines, IsEmpty());
  EXPECT_THAT(PinnedLineIdsByPlane(huge_step_result.rl_summary), IsEmpty());
}

}  // namespace
}  // namespace htv
}  // namespace xprof
