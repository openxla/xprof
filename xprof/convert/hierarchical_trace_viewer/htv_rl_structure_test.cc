#include "xprof/convert/hierarchical_trace_viewer/htv_rl_structure.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

namespace xprof {
namespace htv {
namespace {

using ::tensorflow::profiler::XSpace;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlaneBuilder;

constexpr int64_t kBaseNs = 1'700'000'000'000'000'000;

using Stats = std::vector<std::pair<std::string, std::string>>;

struct Event {
  std::string name;
  int64_t offset_ns;
  int64_t duration_ns;
  Stats stats;
};

void AddLine(XPlaneBuilder& plane, int64_t id, absl::string_view name,
             int64_t timestamp_ns, const std::vector<Event>& events) {
  XLineBuilder line = plane.GetOrCreateLine(id);
  line.SetName(name);
  line.SetTimestampNs(timestamp_ns);
  for (const Event& event : events) {
    XEventBuilder builder =
        line.AddEvent(*plane.GetOrCreateEventMetadata(event.name));
    builder.SetOffsetNs(event.offset_ns);
    builder.SetDurationNs(event.duration_ns);
    for (const auto& [stat_name, value] : event.stats) {
      builder.ParseAndAddStatValue(*plane.GetOrCreateStatMetadata(stat_name),
                                   value);
    }
  }
}

void AddTaskEnv(XSpace& space, uint64_t stop_ns) {
  XPlaneBuilder env(space.add_planes());
  env.SetName(tsl::profiler::kTaskEnvPlaneName);
  env.AddStatValue(*env.GetOrCreateStatMetadata("profile_start_time"),
                   uint64_t{kBaseNs});
  env.AddStatValue(*env.GetOrCreateStatMetadata("profile_stop_time"), stop_ns);
}

XSpace TpuHost(const std::vector<std::string>& modules, int64_t start_ns = 0,
               uint64_t stop_ns = kBaseNs + 1'000'000) {
  XSpace space;
  AddTaskEnv(space, stop_ns);
  for (int core = 1; core >= 0; --core) {
    XPlaneBuilder tpu(space.add_planes());
    tpu.SetName(absl::StrCat("/device:TPU:", core));
    std::vector<Event> events;
    for (int i = 0; i < modules.size(); ++i) {
      events.push_back(
          {absl::StrCat(modules[i], "(", 10 + i, ")"), i * 100, 50, {}});
    }
    AddLine(tpu, 1, "XLA Modules", kBaseNs + start_ns, events);
    AddLine(tpu, 2, "XLA Ops", kBaseNs + start_ns, {{"fusion", 0, 10, {}}});
  }
  return space;
}

XSpace HostSpace(
    const std::vector<std::pair<std::string, std::vector<Event>>>& lines,
    uint64_t stop_ns = kBaseNs + 1'000'000) {
  XSpace space;
  AddTaskEnv(space, stop_ns);
  XPlaneBuilder host(space.add_planes());
  host.SetName("/host:CPU");
  int64_t id = 100;
  for (const auto& [name, events] : lines) {
    AddLine(host, id++, name, kBaseNs, events);
  }
  return space;
}

XSpace PathwaysClientHost() {
  XSpace space = HostSpace({{"worker", {{"work", 0, 10, {}}}}});
  space.add_planes()->set_name("/device:CUSTOM:Megascale Trace");
  return space;
}

Stats StageStats(absl::string_view stage, int step = 1) {
  return {{"stage", std::string(stage)}, {"rl_step", absl::StrCat(step)}};
}

class RlStructureTest : public ::testing::Test {
 protected:
  void AddHost(absl::string_view hostname, const XSpace& raw) {
    HtvT0Builder builder;
    builder.AddSpace(raw);
    t0_results_.push_back(std::move(builder).Finish());
    hostnames_.push_back(std::string(hostname));
  }

  HtvRlStructure Build() {
    std::vector<HtvHostInput> inputs;
    inputs.reserve(t0_results_.size());
    for (int i = 0; i < t0_results_.size(); ++i) {
      inputs.push_back(
          {hostnames_[i], &t0_results_[i].space, &t0_results_[i].rl_summary});
    }
    return BuildRlStructure(inputs);
  }

  std::vector<std::string> hostnames_;
  std::vector<HtvT0Result> t0_results_;
};

TEST_F(RlStructureTest, DisaggregatedWithAnnotations) {
  const std::vector<std::string> trainer_modules = {"jit_train_step",
                                                    "jit_shard_params"};
  const std::vector<std::string> sampler_modules = {"jit_decode"};
  AddHost("trainer-b", TpuHost(trainer_modules, 5000));
  AddHost("trainer-a", TpuHost(trainer_modules, 1000));
  AddHost("sampler-a", TpuHost(sampler_modules, 2000));
  AddHost("sampler-b", TpuHost(sampler_modules, 3000));
  AddHost("coord",
          HostSpace({{"python3",
                      {{"peft_train", 100, 400, StageStats("peft_train")},
                       {"weight_sync", 600, 50, StageStats("weight_sync")}}},
                     {"python3", {{"rollout", 0, 90, StageStats("rollout")}}},
                     {"pool", {{"work", 0, 10, {}}}}}));
  AddHost("client.coord", PathwaysClientHost());

  HtvRlStructure result = Build();
  EXPECT_THAT(
      result.host_roles,
      UnorderedElementsAre(Pair("trainer-a", HtvRlRole::kTrainer),
                           Pair("trainer-b", HtvRlRole::kTrainer),
                           Pair("sampler-a", HtvRlRole::kSampler),
                           Pair("sampler-b", HtvRlRole::kSampler),
                           Pair("coord", HtvRlRole::kCoordinator),
                           Pair("client.coord", HtvRlRole::kPathwaysClient)));
  EXPECT_THAT(result.role_order,
              ElementsAre(HtvRlRole::kTrainer, HtvRlRole::kSampler,
                          HtvRlRole::kCoordinator, HtvRlRole::kPathwaysClient));
  EXPECT_EQ(result.host_index_in_role.at("trainer-a"), 0);
  EXPECT_EQ(result.host_index_in_role.at("trainer-b"), 1);
  EXPECT_EQ(result.host_index_in_role.at("sampler-b"), 1);
}

TEST_F(RlStructureTest, RoleDisplayNames) {
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kTrainer), "Trainer");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kSampler), "Sampler");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kTrainerAndSampler),
            "Trainer + Sampler");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kCoordinator), "Coordinator");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kPathwaysClient),
            "Pathways Client");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kTpuWorker), "TPU Worker");
  EXPECT_EQ(HtvRlRoleDisplayName(HtvRlRole::kOther), "Other");
}

TEST_F(RlStructureTest, ColocatedHostInferredFromMixedModules) {
  AddHost("worker-a", TpuHost({"jit_train_step", "jit_decode"}));
  AddHost("coord", HostSpace({{"python3",
                               {{"weight_sync", 0, 50,
                                 StageStats("weight_sync", /*step=*/0)}}}}));

  HtvRlStructure result = Build();
  EXPECT_EQ(result.host_roles.at("worker-a"), HtvRlRole::kTrainerAndSampler);
  EXPECT_THAT(result.role_order, ElementsAre(HtvRlRole::kTrainerAndSampler,
                                             HtvRlRole::kCoordinator));
}

TEST_F(RlStructureTest, ColocatedPlacementOverridesTpuRoles) {
  AddHost("worker-a", TpuHost({"jit_train_step"}));
  AddHost("coord",
          HostSpace({{"python3",
                      {{"rl_step",
                        0,
                        100,
                        {{"rl_step", "1"}, {"rl_placement", "colocated"}}},
                       {"rollout", 0, 50, StageStats("rollout")}}}}));

  EXPECT_EQ(Build().host_roles.at("worker-a"), HtvRlRole::kTrainerAndSampler);
}

TEST_F(RlStructureTest, DisaggregatedPlacementPicksDominantRole) {
  const std::vector<std::string> mixed = {"jit_decode", "jit_generate",
                                          "jit_grad_norm"};
  AddHost("sampler-a", TpuHost(mixed));
  AddHost("trainer-a", TpuHost({"jit_train_step"}));
  AddHost("coord",
          HostSpace({{"python3",
                      {{"rl_step",
                        0,
                        100,
                        {{"rl_step", "1"}, {"rl_placement", "disaggregated"}}},
                       {"rollout", 0, 50, StageStats("rollout")}}}}));

  EXPECT_EQ(Build().host_roles.at("sampler-a"), HtvRlRole::kSampler);
}

TEST_F(RlStructureTest, UnrecognizedPlacementDoesNotOverrideDisaggregated) {
  const std::vector<std::string> mixed = {"jit_decode", "jit_generate",
                                          "jit_grad_norm"};
  AddHost("sampler-a", TpuHost(mixed));
  AddHost("a-coord",
          HostSpace({{"python3",
                      {{"rl_step",
                        0,
                        100,
                        {{"rl_step", "1"}, {"rl_placement", "disaggregated"}}},
                       {"rollout", 0, 50, StageStats("rollout")}}}}));
  AddHost("z-host",
          HostSpace({{"python3",
                      {{"rl_step",
                        0,
                        100,
                        {{"rl_step", "1"}, {"rl_placement", "custom"}}}}}}));

  EXPECT_EQ(Build().host_roles.at("sampler-a"), HtvRlRole::kSampler);
}

TEST_F(RlStructureTest, MixedModulesWithoutPlacementAreColocated) {
  AddHost("sampler-a",
          TpuHost({"jit_decode", "jit_generate", "jit_grad_norm"}));
  AddHost(
      "coord",
      HostSpace({{"python3", {{"rollout", 0, 50, StageStats("rollout")}}}}));

  EXPECT_EQ(Build().host_roles.at("sampler-a"), HtvRlRole::kTrainerAndSampler);
}

TEST_F(RlStructureTest, VllmSamplerMatchedByKeywords) {
  AddHost("sampler-a", TpuHost({"jit_run_model_impl", "jit__update_loop_state",
                                "jit_sample"}));
  AddHost("trainer-a", TpuHost({"jit_train_step"}));
  XSpace coord = HostSpace({{"python3", {{"work", 0, 10, {}}}}});
  coord.add_planes()->set_name("/host:python-tracer");
  AddHost("coord", coord);

  HtvRlStructure result = Build();
  EXPECT_EQ(result.host_roles.at("sampler-a"), HtvRlRole::kSampler);
  EXPECT_EQ(result.host_roles.at("trainer-a"), HtvRlRole::kTrainer);
  EXPECT_EQ(result.host_roles.at("coord"), HtvRlRole::kCoordinator);
}

TEST_F(RlStructureTest, RoleOrderPlacesTpuWorkerBeforeOther) {
  AddHost("sampler-a", TpuHost({"jit_decode"}));
  AddHost("trainer-a", TpuHost({"jit_train_step"}));
  AddHost("worker-unknown", TpuHost({"jit_custom_op"}));
  AddHost("other-host", HostSpace({{"python3", {{"work", 0, 10, {}}}}}));

  HtvRlStructure result = Build();
  EXPECT_EQ(result.host_roles.at("worker-unknown"), HtvRlRole::kTpuWorker);
  EXPECT_EQ(result.host_roles.at("other-host"), HtvRlRole::kOther);
  EXPECT_THAT(result.role_order,
              ElementsAre(HtvRlRole::kTrainer, HtvRlRole::kSampler,
                          HtvRlRole::kTpuWorker, HtvRlRole::kOther));
}

TEST_F(RlStructureTest, NoOpsOnNonRlSession) {
  AddHost("worker-a", TpuHost({"jit_train_step"}));
  AddHost("worker-b", TpuHost({"jit_train_step"}, 0, kBaseNs + 5000));

  HtvRlStructure result = Build();
  EXPECT_THAT(result.host_roles, IsEmpty());
  EXPECT_THAT(result.role_order, IsEmpty());
}

TEST_F(RlStructureTest, IgnoresMixedModulesWithoutBackingRlSignal) {
  // Plain training/diffusion jobs with both train and sample/generate modules
  // (no stage events, no placement, no separate Coordinator) are not RL.
  AddHost("worker-a", TpuHost({"jit_train_step", "jit_sample"}));
  AddHost("worker-b", TpuHost({"jit_train_step", "jit_generate"}));

  HtvRlStructure result = Build();
  EXPECT_THAT(result.host_roles, IsEmpty());
  EXPECT_THAT(result.role_order, IsEmpty());
}

TEST_F(RlStructureTest, MatchesKeywordsOnlyOnTokenBoundaries) {
  // Substrings inside unrelated identifiers (`downsample`, `upgrade`,
  // `constraint`) must not trigger Trainer or Sampler classification.
  AddHost("worker-a",
          TpuHost({"jit_downsample_2x", "jit_resample_grid", "jit_degrade"}));
  AddHost("worker-b", TpuHost({"jit_constraint_loss", "jit_upgrade_state"}));

  HtvRlStructure result = Build();
  EXPECT_THAT(result.host_roles, IsEmpty());
  EXPECT_THAT(result.role_order, IsEmpty());
}

TEST_F(RlStructureTest, NoOpOnEmptyOrMissingInput) {
  EXPECT_THAT(BuildRlStructure({}).host_roles, IsEmpty());
  const XSpace empty;
  const std::vector<HtvHostInput> inputs = {{"a", nullptr, nullptr},
                                            {"b", &empty, nullptr}};
  HtvRlStructure result = BuildRlStructure(inputs);
  EXPECT_THAT(result.host_roles, IsEmpty());
  EXPECT_THAT(result.role_order, IsEmpty());
}

TEST_F(RlStructureTest, IgnoresInvalidStageTimestamps) {
  HtvRlSummary invalid_summary;
  invalid_summary.host_kind = HtvHostKind::kCoordinator;
  HtvStageLine line;
  line.plane_name = "/host:CPU";
  line.line_id = 1;
  line.timestamp_ns = kBaseNs;
  // Clamped/overflow offset_ps (>= 2^62) and negative duration_ps are ignored.
  line.events.push_back({/*offset_ps=*/int64_t{1} << 62, /*duration_ps=*/100,
                         /*stage=*/"rollout", /*rl_step=*/1});
  line.events.push_back({/*offset_ps=*/0, /*duration_ps=*/-1,
                         /*stage=*/"rollout", /*rl_step=*/2});
  invalid_summary.stage_lines.push_back(line);

  const XSpace trainer = TpuHost({"jit_train_step"});
  const HtvRlSummary tpu_summary{HtvHostKind::kTpuWorker};
  const std::vector<HtvHostInput> inputs = {
      {"coord", nullptr, &invalid_summary},
      {"trainer-a", &trainer, &tpu_summary},
  };
  HtvRlStructure result = BuildRlStructure(inputs);
  EXPECT_THAT(result.host_roles, IsEmpty());
  EXPECT_THAT(result.role_order, IsEmpty());
}

TEST_F(RlStructureTest, DeduplicatesHostnamesWithoutIndexGaps) {
  AddHost("trainer-a", TpuHost({"jit_train_step"}));
  AddHost("trainer-a", TpuHost({"jit_train_step"}));
  AddHost("trainer-b", TpuHost({"jit_train_step"}));
  AddHost("sampler-a", TpuHost({"jit_decode"}));

  HtvRlStructure result = Build();
  EXPECT_THAT(result.host_index_in_role,
              UnorderedElementsAre(Pair("trainer-a", 0), Pair("trainer-b", 1),
                                   Pair("sampler-a", 0)));
}

}  // namespace
}  // namespace htv
}  // namespace xprof
