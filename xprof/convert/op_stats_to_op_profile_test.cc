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

#include "xprof/convert/op_stats_to_op_profile.h"

#include <cstdint>
#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/op_profile_builder.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "plugin/xprof/protobuf/op_profile.pb.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"
#include "xprof/utils/op_metrics_db_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::tensorflow::profiler::op_profile::Node;
using ::testing::HasSubstr;
using ::testing::Not;

// Helper to create a dummy OpMetrics
OpMetrics CreateOpMetrics(const std::string& name, uint64_t time,
                          const std::string& category) {
  OpMetrics op;
  op.set_name(name);
  op.set_time_ps(time);
  op.set_self_time_ps(time);
  op.set_category(category);
  op.set_occurrences(1);
  return op;
}

TEST(OpStatsToOpProfileTest, SimpleProfileByCategory) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(1000);
  db.set_total_op_time_ps(800);

  auto* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  auto op = CreateOpMetrics("op1", 500, "convolution");
  *db.add_metrics_db() = op;

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByCategory);

  ASSERT_TRUE(profile.has_by_category());
  const auto& by_cat = profile.by_category();
  ASSERT_EQ(by_cat.children_size(), 1);
  EXPECT_EQ(by_cat.children(0).name(), "convolution");
}

TEST(OpStatsToOpProfileTest, DeduplicationGroupingWithAndWithoutDuplicates) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(10000);
  db.set_total_op_time_ps(8000);

  auto* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  // Category 1: "convolution" with duplicate ops and a single op without
  // duplicates. Duplicate ops sharing deduplicated_name "conv_dedup".
  auto conv_op1 = CreateOpMetrics("conv_op_1", 500, "convolution");
  conv_op1.set_deduplicated_name("conv_dedup");
  *db.add_metrics_db() = conv_op1;

  auto conv_op2 = CreateOpMetrics("conv_op_2", 400, "convolution");
  conv_op2.set_deduplicated_name("conv_dedup");
  *db.add_metrics_db() = conv_op2;

  // Single op with empty deduplicated_name in the same category.
  auto conv_single = CreateOpMetrics("conv_single_op", 300, "convolution");
  conv_single.set_deduplicated_name("");
  *db.add_metrics_db() = conv_single;

  // Category 2: "fusion" with mixed deduplication.
  auto fusion_op1 = CreateOpMetrics("fusion_op_1", 600, "fusion");
  fusion_op1.set_deduplicated_name("fusion_dedup");
  *db.add_metrics_db() = fusion_op1;

  auto fusion_op2 = CreateOpMetrics("fusion_op_2", 200, "fusion");
  fusion_op2.set_deduplicated_name("fusion_dedup");
  *db.add_metrics_db() = fusion_op2;

  // Single op with empty deduplicated_name in "fusion".
  auto fusion_single = CreateOpMetrics("fusion_single_op", 700, "fusion");
  fusion_single.set_deduplicated_name("");
  *db.add_metrics_db() = fusion_single;

  // Category 3: "dense" with only a single op having empty deduplicated_name.
  auto dense_single = CreateOpMetrics("dense_single_op", 800, "dense");
  dense_single.set_deduplicated_name("");
  *db.add_metrics_db() = dense_single;

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByCategory);

  ASSERT_TRUE(profile.has_by_category());
  const auto& by_cat = profile.by_category();

  // Root should have 3 categories: convolution, fusion, dense.
  ASSERT_EQ(by_cat.children_size(), 3);

  // Find category nodes.
  const Node* conv_cat = nullptr;
  const Node* fusion_cat = nullptr;
  const Node* dense_cat = nullptr;
  for (const auto& cat_node : by_cat.children()) {
    if (cat_node.name() == "convolution") conv_cat = &cat_node;
    if (cat_node.name() == "fusion") fusion_cat = &cat_node;
    if (cat_node.name() == "dense") dense_cat = &cat_node;
  }

  ASSERT_NE(conv_cat, nullptr);
  ASSERT_NE(fusion_cat, nullptr);
  ASSERT_NE(dense_cat, nullptr);

  // Validate "convolution" category:
  // Should have 2 children: 1 deduplication group node and 1 standalone single
  // op node.
  ASSERT_EQ(conv_cat->children_size(), 2);
  const Node* conv_dedup_node = nullptr;
  const Node* conv_single_node = nullptr;
  for (const auto& child : conv_cat->children()) {
    if (child.name() == "conv_op_1 and its duplicate(s)") {
      conv_dedup_node = &child;
    } else if (child.name() == "conv_single_op") {
      conv_single_node = &child;
    }
  }
  ASSERT_NE(conv_dedup_node, nullptr);
  EXPECT_EQ(conv_dedup_node->children_size(), 2);
  EXPECT_EQ(conv_dedup_node->children(0).name(), "conv_op_1");
  EXPECT_EQ(conv_dedup_node->children(1).name(), "conv_op_2");

  ASSERT_NE(conv_single_node, nullptr);
  // Single op wrapper is flattened directly into category without "... and its
  // duplicate(s)" wrapper.
  EXPECT_EQ(conv_single_node->children_size(), 0);

  // Validate "fusion" category:
  // Should have 2 children: 1 deduplication group and 1 standalone single op
  // node.
  ASSERT_EQ(fusion_cat->children_size(), 2);
  const Node* fusion_dedup_node = nullptr;
  const Node* fusion_single_node = nullptr;
  for (const auto& child : fusion_cat->children()) {
    if (child.name() == "fusion_op_1 and its duplicate(s)") {
      fusion_dedup_node = &child;
    } else if (child.name() == "fusion_single_op") {
      fusion_single_node = &child;
    }
  }
  ASSERT_NE(fusion_dedup_node, nullptr);
  EXPECT_EQ(fusion_dedup_node->children_size(), 2);
  EXPECT_EQ(fusion_dedup_node->children(0).name(), "fusion_op_1");
  EXPECT_EQ(fusion_dedup_node->children(1).name(), "fusion_op_2");

  ASSERT_NE(fusion_single_node, nullptr);
  EXPECT_EQ(fusion_single_node->children_size(), 0);

  // Validate "dense" category:
  // Should have 1 child which is flattened directly without deduplication
  // grouping node.
  ASSERT_EQ(dense_cat->children_size(), 1);
  EXPECT_EQ(dense_cat->children(0).name(), "dense_single_op");
  EXPECT_EQ(dense_cat->children(0).children_size(), 0);
}

TEST(OpStatsToOpProfileTest, EmptyOpStatsHasRootMetricsByCategory) {
  OpStats op_stats;
  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByCategory);

  ASSERT_TRUE(profile.has_by_category());
  EXPECT_EQ(profile.by_category().name(), "by_category");
  EXPECT_TRUE(profile.by_category().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_category().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_category().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_category().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_category().children_size(), 0);

  ASSERT_TRUE(profile.has_by_category_exclude_idle());
  EXPECT_EQ(profile.by_category_exclude_idle().name(), "by_category");
  EXPECT_TRUE(profile.by_category_exclude_idle().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_category_exclude_idle().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_category_exclude_idle().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_category_exclude_idle().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_category_exclude_idle().children_size(), 0);
}

TEST(OpStatsToOpProfileTest, EmptyOpStatsHasRootMetricsByProgram) {
  OpStats op_stats;
  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByProgram);

  ASSERT_TRUE(profile.has_by_program());
  EXPECT_EQ(profile.by_program().name(), "by_program");
  EXPECT_TRUE(profile.by_program().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_program().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_program().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_program().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_program().children_size(), 0);

  ASSERT_TRUE(profile.has_by_program_exclude_idle());
  EXPECT_EQ(profile.by_program_exclude_idle().name(), "by_program");
  EXPECT_TRUE(profile.by_program_exclude_idle().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_program_exclude_idle().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_program_exclude_idle().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_program_exclude_idle().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_program_exclude_idle().children_size(), 0);
}

TEST(OpStatsToOpProfileTest, EmptyOpStatsHasRootMetricsByProvenance) {
  OpStats op_stats;
  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByProvenance);

  ASSERT_TRUE(profile.has_by_provenance());
  EXPECT_EQ(profile.by_provenance().name(), "by_provenance");
  EXPECT_TRUE(profile.by_provenance().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_provenance().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_provenance().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_provenance().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_provenance().children_size(), 0);

  ASSERT_TRUE(profile.has_by_provenance_exclude_idle());
  EXPECT_EQ(profile.by_provenance_exclude_idle().name(), "by_provenance");
  EXPECT_TRUE(profile.by_provenance_exclude_idle().has_metrics());
  EXPECT_DOUBLE_EQ(profile.by_provenance_exclude_idle().metrics().flops(), 0.0);
  EXPECT_EQ(profile.by_provenance_exclude_idle().metrics().raw_time(), 0);
  EXPECT_EQ(profile.by_provenance_exclude_idle().metrics().raw_flops(), 0);
  EXPECT_EQ(profile.by_provenance_exclude_idle().children_size(), 0);
}

TEST(OpStatsToOpProfileTest,
     AttachesServingMetadataInByProgramAndByProvenanceTreesOnly) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(2000);
  db.set_total_op_time_ps(1500);

  PerfEnv* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  OpMetrics op1 = CreateOpMetrics("op1", 1000, "convolution");
  op1.set_hlo_module_id(101);
  op1.set_provenance("model/layer1");
  *db.add_metrics_db() = op1;

  OpMetrics op2 = CreateOpMetrics("op2", 500, "fusion");
  op2.set_hlo_module_id(202);
  op2.set_provenance("model/layer2");
  *db.add_metrics_db() = op2;

  OpMetrics idle_op = CreateOpMetrics("IDLE", 500, "IDLE");
  *db.add_metrics_db() = idle_op;

  (*op_stats.mutable_program_id_to_name_map())[101] = "jit_fn";
  (*op_stats.mutable_program_id_to_name_map())[202] = "other_fn";

  ProgramServingMetadataMap serving_metadata;
  serving_metadata[101].set_model_id("/models/m1:1");
  serving_metadata[101].set_batch_size(8);
  serving_metadata[101].set_num_batches(12);

  // 1. kByProgram populates both by_program and by_program_exclude_idle.
  op_profile::Profile by_program_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_program_profile,
                            100, OpProfileGrouping::kByProgram,
                            &serving_metadata);
  for (const Node* root : {&by_program_profile.by_program(),
                           &by_program_profile.by_program_exclude_idle()}) {
    bool found_101 = false;
    for (const Node& child : root->children()) {
      if (absl::StartsWith(child.name(), "jit_fn(")) {
        found_101 = true;
        ASSERT_TRUE(child.has_program_serving_metadata());
        EXPECT_EQ(child.program_serving_metadata().model_id(), "/models/m1:1");
        EXPECT_EQ(child.program_serving_metadata().batch_size(), 8);
        EXPECT_EQ(child.program_serving_metadata().num_batches(), 12);
        // Category and op children under the program node must not have
        // serving_metadata.
        for (const Node& cat : child.children()) {
          EXPECT_FALSE(cat.has_program_serving_metadata());
          for (const Node& op : cat.children()) {
            EXPECT_FALSE(op.has_program_serving_metadata());
          }
        }
      } else {
        // Program 202 (not in map) and IDLE node must not have
        // serving_metadata.
        EXPECT_FALSE(child.has_program_serving_metadata());
      }
    }
    EXPECT_TRUE(found_101);
  }

  // 2. kByProvenance populates both by_provenance and
  // by_provenance_exclude_idle.
  op_profile::Profile by_provenance_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_provenance_profile,
                            100, OpProfileGrouping::kByProvenance,
                            &serving_metadata);
  for (const Node* root :
       {&by_provenance_profile.by_provenance(),
        &by_provenance_profile.by_provenance_exclude_idle()}) {
    bool found_101 = false;
    for (const Node& child : root->children()) {
      if (absl::StartsWith(child.name(), "jit_fn(")) {
        found_101 = true;
        EXPECT_TRUE(child.has_program_serving_metadata());
      } else {
        EXPECT_FALSE(child.has_program_serving_metadata());
      }
    }
    EXPECT_TRUE(found_101);
  }

  // 3. kByCategory never sets serving_metadata on any node.
  op_profile::Profile by_category_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_category_profile,
                            100, OpProfileGrouping::kByCategory,
                            &serving_metadata);
  for (const Node* root : {&by_category_profile.by_category(),
                           &by_category_profile.by_category_exclude_idle()}) {
    EXPECT_FALSE(root->has_program_serving_metadata());
    for (const Node& cat : root->children()) {
      EXPECT_FALSE(cat.has_program_serving_metadata());
    }
  }
}

TEST(OpStatsToOpProfileTest,
     LabelsFallbackMainProgramWhenProgramNameMapIsEmpty) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(1000);
  db.set_total_op_time_ps(1000);
  PerfEnv* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  OpMetrics op = CreateOpMetrics("op1", 1000, "convolution");
  op.set_hlo_module_id(42);
  *db.add_metrics_db() = op;

  ProgramServingMetadataMap serving_metadata;
  serving_metadata[42].set_model_id("/models/fallback:1");
  serving_metadata[42].set_batch_size(16);
  serving_metadata[42].set_num_batches(5);

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByProgram, &serving_metadata);
  ASSERT_EQ(profile.by_program().children_size(), 1);
  const Node& prog_node = profile.by_program().children(0);
  EXPECT_EQ(prog_node.name(), "main");
  ASSERT_TRUE(prog_node.has_program_serving_metadata());
  EXPECT_EQ(prog_node.program_serving_metadata().model_id(),
            "/models/fallback:1");
  EXPECT_EQ(prog_node.program_serving_metadata().batch_size(), 16);
  EXPECT_EQ(prog_node.program_serving_metadata().num_batches(), 5);
}

TEST(OpStatsToOpProfileTest,
     NullMetadataMapProducesIdenticalJsonAndNoServingMetadataField) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(1000);
  db.set_total_op_time_ps(800);
  PerfEnv* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  OpMetrics op = CreateOpMetrics("op1", 800, "convolution");
  op.set_hlo_module_id(77);
  *db.add_metrics_db() = op;
  (*op_stats.mutable_program_id_to_name_map())[77] = "prog";

  op_profile::Profile default_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, default_profile, 100,
                            OpProfileGrouping::kByProgram);

  op_profile::Profile nullptr_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, nullptr_profile, 100,
                            OpProfileGrouping::kByProgram, nullptr);

  tsl::protobuf::util::JsonPrintOptions opts;
  opts.always_print_fields_with_no_presence = true;
  std::string default_json;
  std::string nullptr_json;
  ASSERT_OK(tsl::protobuf::util::MessageToJsonString(default_profile,
                                                     &default_json, opts));
  ASSERT_OK(tsl::protobuf::util::MessageToJsonString(nullptr_profile,
                                                     &nullptr_json, opts));
  EXPECT_EQ(default_json, nullptr_json);
  EXPECT_THAT(default_json, Not(HasSubstr("programServingMetadata")));
}

TEST(OpStatsToOpProfileTest,
     AcceptsModelOnlyZeroBatchSizeAndIgnoresInvalidServingMetadata) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(1500);
  db.set_total_op_time_ps(1500);
  PerfEnv* perf_env = op_stats.mutable_perf_env();
  perf_env->set_peak_tera_flops_per_second(10.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);
  perf_env->add_peak_bws_giga_bytes_per_second(100.0);

  OpMetrics empty_model_op = CreateOpMetrics("op1", 500, "convolution");
  empty_model_op.set_hlo_module_id(10);
  *db.add_metrics_db() = empty_model_op;

  OpMetrics zero_batch_op = CreateOpMetrics("op2", 400, "convolution");
  zero_batch_op.set_hlo_module_id(20);
  *db.add_metrics_db() = zero_batch_op;

  OpMetrics neg_batch_op = CreateOpMetrics("op3", 300, "convolution");
  neg_batch_op.set_hlo_module_id(30);
  *db.add_metrics_db() = neg_batch_op;

  OpMetrics zero_num_batches_op = CreateOpMetrics("op4", 200, "convolution");
  zero_num_batches_op.set_hlo_module_id(40);
  *db.add_metrics_db() = zero_num_batches_op;

  OpMetrics neg_num_batches_op = CreateOpMetrics("op5", 100, "convolution");
  neg_num_batches_op.set_hlo_module_id(50);
  *db.add_metrics_db() = neg_num_batches_op;

  ProgramServingMetadataMap serving_metadata;
  serving_metadata[10].set_batch_size(8);
  serving_metadata[10].set_num_batches(2);
  serving_metadata[20].set_model_id("/models/m1:1");
  serving_metadata[20].set_batch_size(0);
  serving_metadata[20].set_num_batches(2);
  serving_metadata[30].set_model_id("/models/m1:1");
  serving_metadata[30].set_batch_size(-1);
  serving_metadata[30].set_num_batches(2);
  serving_metadata[40].set_model_id("/models/m1:1");
  serving_metadata[40].set_batch_size(8);
  serving_metadata[40].set_num_batches(0);
  serving_metadata[50].set_model_id("/models/m1:1");
  serving_metadata[50].set_batch_size(8);
  serving_metadata[50].set_num_batches(-1);

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByProgram, &serving_metadata);

  ASSERT_EQ(profile.by_program().children_size(), 5);
  EXPECT_FALSE(
      profile.by_program().children(0).has_program_serving_metadata());
  ASSERT_TRUE(
      profile.by_program().children(1).has_program_serving_metadata());
  EXPECT_EQ(
      profile.by_program().children(1).program_serving_metadata().model_id(),
      "/models/m1:1");
  EXPECT_EQ(
      profile.by_program().children(1).program_serving_metadata().batch_size(),
      0);
  EXPECT_EQ(
      profile.by_program().children(1).program_serving_metadata().num_batches(),
      2);
  for (int i = 2; i < 5; ++i) {
    EXPECT_FALSE(
        profile.by_program().children(i).has_program_serving_metadata());
  }
}

// The frontend derives the number of left-out children from `num_children`, so
// it must hold the child count from before pruning.
TEST(OpStatsToOpProfileTest, NumChildrenIsCountBeforePruning) {
  OpStats op_stats;
  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(2000);
  db.set_total_op_time_ps(1500);

  PerfEnv& perf_env = *op_stats.mutable_perf_env();
  perf_env.set_peak_tera_flops_per_second(10.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);

  // Five ops in one category; op_profile_limit keeps only the top two.
  for (int i = 1; i <= 5; ++i) {
    *db.add_metrics_db() =
        CreateOpMetrics("conv_op_" + std::to_string(i), 100 * i, "convolution");
  }

  op_profile::Profile by_category_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_category_profile,
                            /*op_profile_limit=*/2,
                            OpProfileGrouping::kByCategory);
  ASSERT_EQ(by_category_profile.by_category().children_size(), 1);
  const Node& category = by_category_profile.by_category().children(0);
  ASSERT_EQ(category.children_size(), 2);
  EXPECT_EQ(category.num_children(), 5);
  EXPECT_EQ(category.children(0).name(), "conv_op_5");
  EXPECT_EQ(category.children(1).name(), "conv_op_4");

  op_profile::Profile by_program_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_program_profile,
                            /*op_profile_limit=*/2,
                            OpProfileGrouping::kByProgram);
  ASSERT_EQ(by_program_profile.by_program().children_size(), 1);
  const Node& program = by_program_profile.by_program().children(0);
  ASSERT_EQ(program.children_size(), 1);
  const Node& program_category = program.children(0);
  ASSERT_EQ(program_category.children_size(), 2);
  EXPECT_EQ(program_category.num_children(), 5);
  EXPECT_EQ(program_category.children(0).name(), "conv_op_5");
  EXPECT_EQ(program_category.children(1).name(), "conv_op_4");
}

TEST(OpStatsToOpProfileTest,
     RepeatedAddIdleOpConservesRootTimeAcrossGroupings) {
  OpStats op_stats;
  PerfEnv& perf_env = *op_stats.mutable_perf_env();
  perf_env.set_peak_tera_flops_per_second(10.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  (*op_stats.mutable_program_id_to_name_map())[1] = "prog_a";

  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_op_time_ps(600);
  OpMetrics op = CreateOpMetrics("op1", 600, "convolution");
  op.set_hlo_module_id(1);
  op.set_provenance("mod/op1");
  *db.add_metrics_db() = op;

  SetTotalTimePs(db, 800);
  AddIdleOp(db);
  SetTotalTimePs(db, 1000);
  AddIdleOp(db);

  op_profile::Profile by_program_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_program_profile,
                            100, OpProfileGrouping::kByProgram);
  op_profile::Profile by_category_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_category_profile,
                            100, OpProfileGrouping::kByCategory);
  op_profile::Profile by_provenance_profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_provenance_profile,
                            100, OpProfileGrouping::kByProvenance);

  for (const Node* root :
       {&by_program_profile.by_program(), &by_category_profile.by_category(),
        &by_provenance_profile.by_provenance()}) {
    SCOPED_TRACE(root->name());
    EXPECT_EQ(root->metrics().raw_time(), 1000);
    int idle_count = 0;
    uint64_t idle_raw_time = 0;
    uint64_t children_raw_time_sum = 0;
    for (const Node& child : root->children()) {
      children_raw_time_sum += child.metrics().raw_time();
      if (child.name() == kIdle) {
        ++idle_count;
        idle_raw_time = child.metrics().raw_time();
      }
    }
    EXPECT_EQ(idle_count, 1);
    EXPECT_EQ(idle_raw_time, 400);
    EXPECT_EQ(children_raw_time_sum, 1000);
  }
}

TEST(OpStatsToOpProfileTest,
     NestedWhileNormalizedTimeUsesSelfTimeAcrossGroupings) {
  OpStats op_stats;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        perf_env { peak_tera_flops_per_second: 1.0 }
        program_id_to_name_map { key: 1 value: "prog_a" }
        device_op_metrics_db {
          total_time_ps: 1000
          total_op_time_ps: 1000
          normalized_total_op_time_ps: 1000
          metrics_db {
            hlo_module_id: 1
            name: "while.outer"
            category: "while"
            occurrences: 1
            time_ps: 800
            self_time_ps: 100
            normalized_time_ps: 800
            flops_v2: 400
          }
          metrics_db {
            hlo_module_id: 1
            name: "while.inner"
            category: "while"
            occurrences: 1
            time_ps: 700
            self_time_ps: 200
            normalized_time_ps: 700
            flops_v2: 400
          }
          metrics_db {
            hlo_module_id: 1
            name: "conv"
            category: "convolution"
            provenance: "loop/outer/inner/conv"
            occurrences: 1
            time_ps: 500
            self_time_ps: 500
            normalized_time_ps: 500
            flops_v2: 400
          }
          metrics_db {
            hlo_module_id: 1
            name: "add"
            category: "elementwise"
            provenance: "loop/add"
            occurrences: 1
            time_ps: 200
            self_time_ps: 200
            normalized_time_ps: 200
            flops_v2: 100
          }
        }
      )pb",
      &op_stats));

  op_profile::Profile by_category;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_category, 100,
                            OpProfileGrouping::kByCategory);
  EXPECT_DOUBLE_EQ(by_category.agg_dvfs_time_scale_multiplier(), 1.0);
  const Node& cat_root = by_category.by_category_exclude_idle();
  EXPECT_EQ(cat_root.children_size(), 2);
  EXPECT_EQ(cat_root.metrics().raw_time(), 1000);
  EXPECT_EQ(cat_root.metrics().normalized_time_ps(), 1000);
  EXPECT_DOUBLE_EQ(cat_root.metrics().flops(), 0.5);
  EXPECT_DOUBLE_EQ(cat_root.metrics().uncapped_flops(), 0.5);

  op_profile::Profile by_program;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_program, 100,
                            OpProfileGrouping::kByProgram);
  const Node& prog_root = by_program.by_program_exclude_idle();
  ASSERT_EQ(prog_root.children_size(), 1);
  for (const Node* node : {&prog_root, &prog_root.children(0)}) {
    SCOPED_TRACE(node->name());
    EXPECT_EQ(node->metrics().raw_time(), 1000);
    EXPECT_EQ(node->metrics().normalized_time_ps(), 1000);
    EXPECT_DOUBLE_EQ(node->metrics().flops(), 0.5);
    EXPECT_DOUBLE_EQ(node->metrics().uncapped_flops(), 0.5);
  }

  op_profile::Profile by_provenance;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_provenance, 100,
                            OpProfileGrouping::kByProvenance);
  const Node& prov_root = by_provenance.by_provenance_exclude_idle();
  ASSERT_EQ(prov_root.children_size(), 1);
  const Node& prov_prog = prov_root.children(0);
  for (const Node* node : {&prov_root, &prov_prog}) {
    SCOPED_TRACE(node->name());
    EXPECT_EQ(node->metrics().raw_time(), 1000);
    EXPECT_EQ(node->metrics().normalized_time_ps(), 1000);
    EXPECT_DOUBLE_EQ(node->metrics().flops(), 0.5);
    EXPECT_DOUBLE_EQ(node->metrics().uncapped_flops(), 0.5);
  }
}

TEST(OpStatsToOpProfileTest,
     ScalesNonLeafNormalizedTimeByDvfsRatioAndCapsFlops) {
  // Expected normalized self times: 150 + 0 + 66 (truncated) + 50 + 150 = 416.
  OpStats op_stats;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        perf_env { peak_tera_flops_per_second: 1.0 }
        program_id_to_name_map { key: 1 value: "prog_a" }
        device_op_metrics_db {
          total_time_ps: 1000
          total_op_time_ps: 1000
          normalized_total_op_time_ps: 416
          metrics_db {
            hlo_module_id: 1
            name: "while.scaled"
            category: "while"
            occurrences: 1
            time_ps: 1000
            self_time_ps: 100
            normalized_time_ps: 1500
          }
          metrics_db {
            hlo_module_id: 1
            name: "while.zero_self"
            category: "while"
            occurrences: 1
            time_ps: 900
            self_time_ps: 0
            normalized_time_ps: 1350
          }
          metrics_db {
            hlo_module_id: 1
            name: "while.trunc"
            category: "while"
            occurrences: 1
            time_ps: 300
            self_time_ps: 100
            normalized_time_ps: 200
          }
          metrics_db {
            hlo_module_id: 1
            name: "conv"
            category: "convolution"
            occurrences: 1
            time_ps: 200
            self_time_ps: 200
            normalized_time_ps: 50
            flops_v2: 624
          }
          metrics_db {
            hlo_module_id: 1
            name: "add"
            category: "elementwise"
            occurrences: 1
            time_ps: 600
            self_time_ps: 600
            normalized_time_ps: 150
          }
        }
      )pb",
      &op_stats));

  op_profile::Profile by_category;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_category, 100,
                            OpProfileGrouping::kByCategory);
  EXPECT_DOUBLE_EQ(by_category.agg_dvfs_time_scale_multiplier(), 0.416);
  const Node& cat_root = by_category.by_category_exclude_idle();
  EXPECT_EQ(cat_root.metrics().raw_time(), 1000);
  EXPECT_EQ(cat_root.metrics().normalized_time_ps(), 416);
  EXPECT_DOUBLE_EQ(cat_root.metrics().flops(), 1.0);
  EXPECT_DOUBLE_EQ(cat_root.metrics().uncapped_flops(), 1.5);

  op_profile::Profile by_program;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, by_program, 100,
                            OpProfileGrouping::kByProgram);
  const Node& prog_root = by_program.by_program_exclude_idle();
  ASSERT_EQ(prog_root.children_size(), 1);
  const Node& prog = prog_root.children(0);
  EXPECT_EQ(prog.metrics().raw_time(), 1000);
  EXPECT_EQ(prog.metrics().normalized_time_ps(), 416);
  EXPECT_DOUBLE_EQ(prog.metrics().flops(), 1.0);
  EXPECT_DOUBLE_EQ(prog.metrics().uncapped_flops(), 1.5);
}

TEST(OpStatsToOpProfileTest, NormalizedTimeHandlesLeavesZeroTimeAndOverflow) {
  struct TestCase {
    const char* name;
    uint64_t time_ps;
    uint64_t self_time_ps;
    uint64_t normalized_time_ps;
    uint64_t expected_normalized_time_ps;
  };
  constexpr uint64_t kMaxUint64 = std::numeric_limits<uint64_t>::max();
  // 49 * (1.0 / 49.0) rounds below 1.0 in IEEE-754 double.
  constexpr TestCase kCases[] = {
      {"leaf_exact", 49, 49, 1, 1},
      {"non_leaf_unit", 49, 1, 49, 1},
      {"zero_all", 0, 0, 0, 0},
      {"zero_time_leaf", 0, 0, 50, 0},
      {"zero_time_nonzero_self", 0, 10, 50, 0},
      {"max_rounding_overflow", kMaxUint64, kMaxUint64 - 1, kMaxUint64,
       kMaxUint64},
      {"self_exceeds_time_overflow", 1, kMaxUint64, 2, kMaxUint64},
  };
  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    OpStats op_stats;
    OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
    db.set_total_time_ps(tc.self_time_ps);
    db.set_total_op_time_ps(tc.self_time_ps);
    OpMetrics op = CreateOpMetrics(tc.name, tc.time_ps, "convolution");
    op.set_self_time_ps(tc.self_time_ps);
    op.set_normalized_time_ps(tc.normalized_time_ps);
    *db.add_metrics_db() = op;

    op_profile::Profile profile;
    ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                              OpProfileGrouping::kByCategory);
    const Node& root = profile.by_category_exclude_idle();
    EXPECT_DOUBLE_EQ(root.metrics().normalized_time_ps(),
                     static_cast<double>(tc.expected_normalized_time_ps));
    if (tc.time_ps > 0 && tc.self_time_ps == tc.time_ps) {
      ASSERT_EQ(root.children_size(), 1);
      EXPECT_DOUBLE_EQ(root.children(0).metrics().normalized_time_ps(),
                       static_cast<double>(tc.expected_normalized_time_ps));
    }
  }
}

TEST(OpStatsToOpProfileTest,
     UnsetNormalizedTimeFallsBackToRawTimeForNestedOps) {
  OpStats op_stats;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        perf_env { peak_tera_flops_per_second: 1.0 }
        device_op_metrics_db {
          total_time_ps: 1000
          total_op_time_ps: 1000
          metrics_db {
            name: "while.outer"
            category: "while"
            occurrences: 1
            time_ps: 1000
            self_time_ps: 200
            flops_v2: 500
          }
          metrics_db {
            name: "conv"
            category: "convolution"
            occurrences: 1
            time_ps: 800
            self_time_ps: 800
            flops_v2: 500
          }
        }
      )pb",
      &op_stats));

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByCategory);
  const Node& root = profile.by_category_exclude_idle();
  EXPECT_EQ(root.metrics().raw_time(), 1000);
  EXPECT_EQ(root.metrics().normalized_time_ps(), 0);
  EXPECT_DOUBLE_EQ(root.metrics().flops(), 0.5);
  EXPECT_DOUBLE_EQ(root.metrics().uncapped_flops(), 0.5);
}

TEST(OpStatsToOpProfileTest,
     SparseCoreParentScalesProvenanceNormalizedTimeAndKeepsLeafInclusive) {
  OpStats op_stats;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        perf_env { peak_tera_flops_per_second: 1.0 }
        program_id_to_name_map { key: 1 value: "prog_a" }
        device_op_metrics_db {
          total_time_ps: 200
          total_op_time_ps: 200
          metrics_db {
            hlo_module_id: 1
            name: "sc_parent"
            category: "custom-call"
            provenance: "mod/block"
            occurrences: 1
            time_ps: 1000
            self_time_ps: 200
            normalized_time_ps: 1500
            children {
              metrics_db {
                name: "sc_child"
                category: "sc_op"
                occurrences: 1
                time_ps: 800
                self_time_ps: 800
                normalized_time_ps: 1200
                core_type: SPARSE_CORE
              }
            }
          }
        }
      )pb",
      &op_stats));

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByProvenance);
  const Node& root = profile.by_provenance_exclude_idle();
  ASSERT_EQ(root.children_size(), 1);
  const Node& program = root.children(0);
  ASSERT_EQ(program.children_size(), 1);
  const Node& prov_mod = program.children(0);
  EXPECT_EQ(prov_mod.name(), "mod");
  ASSERT_EQ(prov_mod.children_size(), 1);
  const Node& prov_block = prov_mod.children(0);
  EXPECT_EQ(prov_block.name(), "block");
  for (const Node* node : {&root, &program, &prov_mod, &prov_block}) {
    SCOPED_TRACE(node->name());
    EXPECT_EQ(node->metrics().raw_time(), 200);
    EXPECT_EQ(node->metrics().normalized_time_ps(), 300);
  }

  ASSERT_EQ(prov_block.children_size(), 1);
  const Node& category = prov_block.children(0);
  EXPECT_EQ(category.name(), "custom-call");
  ASSERT_EQ(category.children_size(), 1);
  const Node& leaf = category.children(0);
  EXPECT_EQ(leaf.name(), "sc_parent");
  for (const Node* node : {&category, &leaf}) {
    SCOPED_TRACE(node->name());
    EXPECT_EQ(node->metrics().raw_time(), 1000);
    EXPECT_EQ(node->metrics().normalized_time_ps(), 1500);
  }
  ASSERT_EQ(leaf.children_size(), 1);
  EXPECT_EQ(leaf.children(0).name(), "sc_child");
}

TEST(OpStatsToOpProfileTest, DeterministicTieBreakingForEqualMetrics) {
  OpStats op_stats;
  PerfEnv& perf_env = *op_stats.mutable_perf_env();
  perf_env.set_peak_tera_flops_per_second(10.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);
  perf_env.add_peak_bws_giga_bytes_per_second(100.0);

  OpMetricsDb& db = *op_stats.mutable_device_op_metrics_db();
  db.set_total_time_ps(1000);
  db.set_total_op_time_ps(1000);

  // Two fusion ops with equal time, inserted in reverse name order, and fused
  // children with equal (zero) flops inserted in reverse name order.
  OpMetrics fusion_b = CreateOpMetrics("fusion.2", 500, "loop fusion");
  *fusion_b.mutable_children()->add_metrics_db() =
      CreateOpMetrics("op_z", 0, "bitcast");
  *fusion_b.mutable_children()->add_metrics_db() =
      CreateOpMetrics("op_a", 0, "bitcast");
  *db.add_metrics_db() = fusion_b;

  OpMetrics fusion_a = CreateOpMetrics("fusion.1", 500, "loop fusion");
  *db.add_metrics_db() = fusion_a;

  op_profile::Profile profile;
  ConvertOpStatsToOpProfile(op_stats, HardwareType::TPU, profile, 100,
                            OpProfileGrouping::kByCategory);

  ASSERT_EQ(profile.by_category().children_size(), 1);
  const Node& category = profile.by_category().children(0);
  ASSERT_EQ(category.children_size(), 2);
  EXPECT_EQ(category.children(0).name(), "fusion.1");
  EXPECT_EQ(category.children(1).name(), "fusion.2");
  ASSERT_EQ(category.children(1).children_size(), 2);
  EXPECT_EQ(category.children(1).children(0).name(), "op_a");
  EXPECT_EQ(category.children(1).children(1).name(), "op_z");
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
