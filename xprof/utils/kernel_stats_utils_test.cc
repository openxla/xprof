/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/utils/kernel_stats_utils.h"

#include <cstdint>
#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/backends/profiler/gpu/cupti_buffer_events.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "plugin/xprof/protobuf/kernel_stats.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::FieldsAre;

const absl::string_view kNvidia = tsl::profiler::kDeviceVendorNvidia;
const absl::string_view kAmd = tsl::profiler::kDeviceVendorAMD;

TEST(KernelStatsUtilsTest, TestGroupKernelReportsByOpName) {
  KernelStatsDb kernel_stats_db;
  KernelReport* kernel_report_1 = kernel_stats_db.add_reports();
  kernel_report_1->set_name("op1_kernel1");
  kernel_report_1->set_op_name("op1");
  kernel_report_1->set_total_duration_ns(1000);
  kernel_report_1->set_is_kernel_using_tensor_core(true);
  kernel_report_1->set_is_op_tensor_core_eligible(true);

  KernelReport* kernel_report_2 = kernel_stats_db.add_reports();
  kernel_report_2->set_name("op1_kernel2");
  kernel_report_2->set_op_name("op1");
  kernel_report_2->set_total_duration_ns(1000);
  kernel_report_2->set_is_kernel_using_tensor_core(false);
  kernel_report_2->set_is_op_tensor_core_eligible(true);

  KernelReport* kernel_report_3 = kernel_stats_db.add_reports();
  kernel_report_3->set_name("op2_kernel1");
  kernel_report_3->set_op_name("op2");
  kernel_report_3->set_total_duration_ns(100);
  kernel_report_3->set_is_kernel_using_tensor_core(false);
  kernel_report_3->set_is_op_tensor_core_eligible(false);

  KernelStatsByOpName kernel_stats_by_op_name =
      GroupKernelReportsByOpName(kernel_stats_db);

  // Verifies there are two OpLevelKernelStats
  ASSERT_EQ(kernel_stats_by_op_name.size(), 2);
  auto iter1 = kernel_stats_by_op_name.find("op1");
  auto iter2 = kernel_stats_by_op_name.find("op2");
  ASSERT_NE(iter1, kernel_stats_by_op_name.end());
  ASSERT_NE(iter2, kernel_stats_by_op_name.end());
  const OpLevelKernelStats& op1_stats = iter1->second;
  const OpLevelKernelStats& op2_stats = iter2->second;

  EXPECT_EQ(op1_stats.is_op_tensor_core_eligible, true);
  EXPECT_EQ(op1_stats.total_duration_ns, 2000);
  EXPECT_EQ(op1_stats.tensor_core_duration_ns, 1000);

  EXPECT_EQ(op2_stats.is_op_tensor_core_eligible, false);
  EXPECT_EQ(op2_stats.total_duration_ns, 100);
  EXPECT_EQ(op2_stats.tensor_core_duration_ns, 0);
}

TEST(KernelStatsUtilsTest, IsOpTensorCoreEligibleRecognisesXlaOps) {
  EXPECT_TRUE(IsOpTensorCoreEligible(
      "jit(train_step)/jit(main)/dot_general[dimension_numbers=(((1,), (0,)), "
      "((), ()))]"));
  EXPECT_TRUE(
      IsOpTensorCoreEligible("jit(train_step)/jit(main)/conv_general_dilated"));
  EXPECT_TRUE(IsOpTensorCoreEligible("model/layer/MatMul"));
  EXPECT_FALSE(IsOpTensorCoreEligible("jit(train_step)/jit(main)/add"));
}

TEST(KernelStatsUtilsTest, IsKernelUsingTensorCoreMatchesNvidia) {
  EXPECT_TRUE(IsKernelUsingTensorCore("volta_h884gemm_64x64_ldg8_nn", kNvidia));
  EXPECT_TRUE(
      IsKernelUsingTensorCore("sm90_xmma_gemm_f32f32_tf32f32_f32", kNvidia));
  EXPECT_FALSE(IsKernelUsingTensorCore("volta_sgemm_128x64_nn", kNvidia));
}

TEST(KernelStatsUtilsTest, IsKernelUsingTensorCoreGatesOnVendor) {
  // Not all patterns are vendor-specific strings, so each vendor's patterns
  // must only be applied to that vendor's kernels.
  EXPECT_FALSE(IsKernelUsingTensorCore("gemm_fusion_dot_188.kd", kNvidia));
  EXPECT_TRUE(IsKernelUsingTensorCore("gemm_fusion_dot_188.kd", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("volta_h884gemm_64x64_ldg8_nn", kAmd));

  // An unrecognised or unimplemented vendor classifies nothing.
  EXPECT_FALSE(IsKernelUsingTensorCore("volta_h884gemm_64x64_ldg8_nn", ""));
  EXPECT_FALSE(IsKernelUsingTensorCore("gemm_fusion_dot_188.kd", "Intel"));
}

TEST(KernelStatsUtilsTest, IsKernelUsingTensorCoreMatchesAmdMatrixCore) {
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x320x64_MI16x16x1_SN_"
      "LDSB1_ISA942_MIAV0_MIWT4_10_WS64_WG32_8_1.kd",
      kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI32x32x8x1_SE_K1", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "Custom_Cijk_Ailk_Bljk_F8NH_HHS_BH_Bias_GG_AS_SAB_SAV_UserArgs_"
      "shortname1_gfx942",
      kAmd));
  EXPECT_TRUE(
      IsKernelUsingTensorCore("kernel_gemm_mfma_f32_32x32x8bf16", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore("gemm_fusion_dot_188.kd", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "_ZN2ck16tensor_operation6device12_GLOBAL__N_1"
      "39kernel_grouped_conv_fwd_xdl_cshuffle_v3INS_34GridwiseGemmMultiD_xdl_"
      "cshuffle_v3INS_13tensor_layout4gemm8RowMajorE",
      kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "igemm_fwd_gtcx3_nhwc_fp16_bx0_ex0_bt128x128x32_wt32x32x8_ws1x1_wr2x2",
      kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "miopenSp3AsmConvRage_v4_6_0_gfx9_fp16_fp32acc_f2x3_stride1", kAmd));
  EXPECT_FALSE(
      IsKernelUsingTensorCore("igemm_bwd_gtc_nchw_fp32_bx0_ex0", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("miopenGcnAsmConv1x1U", kAmd));
  EXPECT_FALSE(
      IsKernelUsingTensorCore("ConvHipImplicitGemmGroupFwdXdlops", kAmd));

  EXPECT_FALSE(IsKernelUsingTensorCore(
      "Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU4_VW4.kd", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("triton_softmax_13.kd", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("__amd_rocclr_copyBuffer.kd", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("elementwise_add_kernel", kAmd));
}

TEST(KernelStatsUtilsTest, IsKernelUsingTensorCoreMatchesAmdAttention) {
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "std::enable_if<!(kattr_no_packed_fp32_ops_v<ck_tile::gfx9_t>), "
      "void>::type ck_tile::kentry<ck_tile::gfx9_t, 1, "
      "ck_tile::FmhaBwdDQDKDVKernel<ck_tile::BlockFmhaBwdDQDKDVPipeline<"
      "ck_tile::TileFmhaBwdShape<ck_tile::sequence<16, 16, 32> > > >",
      kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "ck_tile::kentry<1, ck_tile::FmhaFwdKernel<ck_tile::TileFmhaShape<"
      "ck_tile::sequence<32, 32, 16> > > >",
      kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "ck_tile::kentry<1, ck_tile::GemmKernel<ck_tile::TileGemmShape<"
      "ck_tile::sequence<256, 256, 64> > > >",
      kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore(
      "ck_tile::kentry<ck_tile::gfx9_t, 1, ck_tile::FmhaBwdDQDKDVKernel<"
      "ck_tile::TileFmhaBwdShape<ck_tile::sequence<16, 16, 32> > "
      ">::DqAccPrezeroKernel::Kargs>",
      kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore(
      "ck_tile::kentry<1, ck_tile::FmhaFwdSplitKVCombineKernel<...> >", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore(
      "ck_tile::kentry<1, ck_tile::FmhaFwdAppendKVKernel<...> >", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "_ZN5aiter34fmha_fwd_hd192x128_bf16_causal_rtzE.kd", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "_ZN5aiter45fmha_bwd_hd128_bf16_causal_a32_rtz_psskddvE.kd", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "aiter::fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "aiter::mla_a16w16_qh16_m16x4_n16x1_coex0_mask1_lse_ps", kAmd));
  EXPECT_TRUE(
      IsKernelUsingTensorCore("aiter::PA_A16W8_BLK1024_1TG_4W_MTP_PS", kAmd));
  EXPECT_TRUE(
      IsKernelUsingTensorCore("aiter::bf16gemm_bf16_tn_128x128x64", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore(
      "MXFP8_FMHA_FWD_D128_1TG_4W_64mx4_128nx1_CAUSAL_KERNEL_FUNC", kAmd));
  EXPECT_FALSE(
      IsKernelUsingTensorCore("aiter::topksoftmax_4x128x8_bf16", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore("attn_fwd", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore("bwd_kernel_dk_dv", kAmd));
  EXPECT_TRUE(IsKernelUsingTensorCore("bwd_kernel_fuse", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("bwd_preprocess_varlen", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore("bwd_postprocess", kAmd));
  EXPECT_FALSE(
      IsKernelUsingTensorCore("_ZN5aiter28fmha_bwd_hd128_odo_bf16E.kd", kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore(
      "_ZN5aiter38fmha_bwd_hd128_dq_convert_bf16_rtzE.kd", kAmd));

  EXPECT_FALSE(IsKernelUsingTensorCore(
      "std::enable_if<!(kattr_no_packed_fp32_ops_v<ck_tile::gfx9_t>), "
      "void>::type ck_tile::kentry<ck_tile::gfx9_t, 2, "
      "ck_tile::BlockFmhaBwdOGradDotO<...> >",
      kAmd));
  EXPECT_FALSE(IsKernelUsingTensorCore(
      "std::enable_if<!(kattr_no_packed_fp32_ops_v<ck_tile::gfx9_t>), "
      "void>::type ck_tile::kentry<ck_tile::gfx9_t, 2, "
      "ck_tile::BlockFmhaBwdConvertQGrad<...> >",
      kAmd));
}

TEST(KernelStatsUtilsTest, GroupKernelReportsByOpNameMixedEligibility) {
  KernelStatsDb kernel_stats_db;
  KernelReport* kernel_report_1 = kernel_stats_db.add_reports();
  kernel_report_1->set_name("op1_kernel1");
  kernel_report_1->set_op_name("op1");
  kernel_report_1->set_total_duration_ns(1000);
  kernel_report_1->set_is_kernel_using_tensor_core(false);
  kernel_report_1->set_is_op_tensor_core_eligible(false);

  KernelReport* kernel_report_2 = kernel_stats_db.add_reports();
  kernel_report_2->set_name("op1_kernel2");
  kernel_report_2->set_op_name("op1");
  kernel_report_2->set_total_duration_ns(500);
  kernel_report_2->set_is_kernel_using_tensor_core(true);
  kernel_report_2->set_is_op_tensor_core_eligible(true);

  KernelStatsByOpName kernel_stats_by_op_name =
      GroupKernelReportsByOpName(kernel_stats_db);

  ASSERT_EQ(kernel_stats_by_op_name.size(), 1);
  auto iter = kernel_stats_by_op_name.find("op1");
  ASSERT_NE(iter, kernel_stats_by_op_name.end());
  const OpLevelKernelStats& op1_stats = iter->second;

  EXPECT_TRUE(op1_stats.is_op_tensor_core_eligible);
  EXPECT_EQ(op1_stats.total_duration_ns, 1500);
  EXPECT_EQ(op1_stats.tensor_core_duration_ns, 500);
}

TEST(KernelStatsUtilsTest, KernelDetailsXStatParser) {
  xla::profiler::KernelDetails kernel_info;
  kernel_info.registers_per_thread = 10;
  kernel_info.static_shared_memory_usage = 128;
  kernel_info.dynamic_shared_memory_usage = 256;
  kernel_info.block_x = 32;
  kernel_info.block_y = 8;
  kernel_info.block_z = 4;
  kernel_info.grid_x = 3;
  kernel_info.grid_y = 2;
  kernel_info.grid_z = 1;
  const double occupancy_pct = 50.0;
  std::string xstat_kernel_details = ToXStat(kernel_info, occupancy_pct);
  KernelReport kernel;
  ParseKernelLaunchParams(xstat_kernel_details, &kernel);
  // Verifies that the parser can parse kKernelDetails XStat.
  EXPECT_EQ(kernel.registers_per_thread(), 10);
  EXPECT_EQ(kernel.static_shmem_bytes(), 128);
  EXPECT_EQ(kernel.dynamic_shmem_bytes(), 256);
  EXPECT_EQ(kernel.block_dim()[0], 32);
  EXPECT_EQ(kernel.block_dim()[1], 8);
  EXPECT_EQ(kernel.block_dim()[2], 4);
  EXPECT_EQ(kernel.grid_dim()[0], 3);
  EXPECT_EQ(kernel.grid_dim()[1], 2);
  EXPECT_EQ(kernel.grid_dim()[2], 1);
}

TEST(KernelStatsUtilsTest, KernelDetailsTokenizer) {
  KernelReport kernel;

  // Test odd token count (3): { "odd", "grid", "3,2,1" }
  absl::string_view kernel_details_0 = "odd grid:3,2,1";
  ParseKernelLaunchParams(kernel_details_0, &kernel);
  EXPECT_EQ(kernel.grid_dim()[0], 3);
  EXPECT_EQ(kernel.grid_dim()[1], 2);
  EXPECT_EQ(kernel.grid_dim()[2], 1);

  // Test odd token count (3): { "block", "6,5,4", "odd" }
  absl::string_view kernel_details_1 = "block:6,5,4 odd ";
  ParseKernelLaunchParams(kernel_details_1, &kernel);
  EXPECT_EQ(kernel.block_dim()[0], 6);
  EXPECT_EQ(kernel.block_dim()[1], 5);
  EXPECT_EQ(kernel.block_dim()[2], 4);

  // Test odd token count (3): { "block", "1,2,3", "odd", "grid", "4,5,6" }
  absl::string_view kernel_details_2 = "block:1,2,3 odd grid:4,5,6";
  ParseKernelLaunchParams(kernel_details_2, &kernel);
  EXPECT_EQ(kernel.block_dim()[0], 1);
  EXPECT_EQ(kernel.block_dim()[1], 2);
  EXPECT_EQ(kernel.block_dim()[2], 3);
  EXPECT_EQ(kernel.grid_dim()[0], 4);
  EXPECT_EQ(kernel.grid_dim()[1], 5);
  EXPECT_EQ(kernel.grid_dim()[2], 6);

  // Test even token count (4): { "static_shared", "7", "dynamic_shared", "8" }
  absl::string_view kernel_details_3 = "static_shared:7 dynamic_shared:8";
  ParseKernelLaunchParams(kernel_details_3, &kernel);
  EXPECT_EQ(kernel.static_shmem_bytes(), 7);
  EXPECT_EQ(kernel.dynamic_shmem_bytes(), 8);
}

TEST(KernelStatsUtilsTest, TestInsertOrUpdateKernelReport) {
  KernelReport kr;
  kr.set_name("op1_kernel1");
  kr.set_op_name("op1");
  // Must provide dummy dims since KernelReportMap's comparator assumes array of
  // size 3; values here were suggested by autocomplete
  kr.add_block_dim(32);
  kr.add_block_dim(8);
  kr.add_block_dim(4);
  kr.add_grid_dim(3);
  kr.add_grid_dim(2);
  kr.add_grid_dim(1);

  KernelReportValue krv1;
  krv1.total_duration_ns = 1700;
  krv1.min_duration_ns = 500;
  krv1.max_duration_ns = 1200;
  krv1.occurrences = 2;

  KernelReportValue krv2;
  krv2.total_duration_ns = 900;
  krv2.min_duration_ns = 900;
  krv2.max_duration_ns = 900;
  krv2.occurrences = 1;

  KernelReportMap dst1;
  InsertOrUpdateKernelReport(kr, krv1, &dst1);
  InsertOrUpdateKernelReport(kr, krv2, &dst1);
  EXPECT_THAT(dst1[kr], FieldsAre(2600, 500, 1200, 3));

  KernelReportMap dst2;
  InsertOrUpdateKernelReport(kr, krv2, &dst2);
  InsertOrUpdateKernelReport(kr, krv1, &dst2);
  EXPECT_THAT(dst2[kr], FieldsAre(2600, 500, 1200, 3));
}

TEST(KernelStatsUtilsTest, MissingBlockAndGridDimsDefaultToOne) {
  KernelReport empty_dims;
  empty_dims.set_name("kernel_a");
  empty_dims.set_op_name("op_a");

  KernelReport explicit_ones;
  explicit_ones.set_name("kernel_a");
  explicit_ones.set_op_name("op_a");
  for (int i = 0; i < 3; ++i) {
    explicit_ones.add_block_dim(1);
    explicit_ones.add_grid_dim(1);
  }

  KernelReport partial_dims;
  partial_dims.set_name("kernel_a");
  partial_dims.set_op_name("op_a");
  partial_dims.add_block_dim(32);
  partial_dims.add_grid_dim(4);

  KernelReport padded_partial;
  padded_partial.set_name("kernel_a");
  padded_partial.set_op_name("op_a");
  padded_partial.add_block_dim(32);
  padded_partial.add_block_dim(1);
  padded_partial.add_block_dim(1);
  padded_partial.add_grid_dim(4);
  padded_partial.add_grid_dim(1);
  padded_partial.add_grid_dim(1);

  EXPECT_TRUE(KernelReportEqualToComparator()(empty_dims, explicit_ones));
  EXPECT_FALSE(KernelReportLessThanComparator()(empty_dims, explicit_ones));
  EXPECT_FALSE(KernelReportLessThanComparator()(explicit_ones, empty_dims));
  EXPECT_TRUE(KernelReportEqualToComparator()(partial_dims, padded_partial));
  EXPECT_TRUE(KernelReportLessThanComparator()(empty_dims, partial_dims));

  KernelReportMap reports;
  InsertOrUpdateKernelReport(empty_dims, {100, 100, 100, 1}, &reports);
  InsertOrUpdateKernelReport(explicit_ones, {200, 50, 150, 2}, &reports);
  InsertOrUpdateKernelReport(partial_dims, {300, 300, 300, 1}, &reports);
  InsertOrUpdateKernelReport(padded_partial, {300, 100, 200, 3}, &reports);

  KernelStatsDb db;
  CopyTopKDurationKernelReportsToDb(reports, &db);
  ASSERT_EQ(db.reports_size(), 2);
  EXPECT_EQ(db.reports(0).total_duration_ns(), 600);
  EXPECT_EQ(db.reports(0).occurrences(), 4);
  EXPECT_EQ(db.reports(1).total_duration_ns(), 300);
  EXPECT_EQ(db.reports(1).occurrences(), 3);
}

TEST(KernelStatsUtilsTest, CopyTopKClampsOccurrencesAtUint32Max) {
  KernelReport report;
  report.set_name("overflow_kernel");
  report.set_op_name("op_overflow");
  KernelReportMap reports;
  const uint64_t kOverflowOccurrences =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 42;
  InsertOrUpdateKernelReport(report, {5000, 1, 10, kOverflowOccurrences},
                             &reports);

  KernelStatsDb db;
  CopyTopKDurationKernelReportsToDb(reports, &db);
  ASSERT_EQ(db.reports_size(), 1);
  EXPECT_EQ(db.reports(0).occurrences(), std::numeric_limits<uint32_t>::max());
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
