#include "xprof/convert/hierarchical_trace_viewer/htv_track_classifier.h"

#include <string>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace htv {
namespace {

TEST(HtvTrackClassifierTest, ClassifiesMacroStagesAndTpuT0Tracks) {
  const std::string macro_stages_plane =
      absl::StrCat(tsl::profiler::kCustomPlanePrefix, kMacroStagesPlaneSuffix);
  EXPECT_TRUE(IsMacroStagesPlane(macro_stages_plane));
  EXPECT_FALSE(IsMacroStagesPlane("/device:TPU:0"));
  EXPECT_FALSE(IsMacroStagesPlane("/host:Macro Stages"));
  EXPECT_EQ(ClassifyHtvTrackTier(macro_stages_plane, "Steps",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
  EXPECT_EQ(ClassifyHtvTrackTier(macro_stages_plane, "Stage 0 Cluster",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "Steps",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:7", "XLA Modules",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
}

TEST(HtvTrackClassifierTest, ClassifiesTensorCoreOpLinesAndPinnedHostAsT1) {
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "XLA Ops",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T1);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "Async XLA Ops",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T1);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "Framework Name Scope",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T1);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "Framework Ops",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T1);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "XLA TraceMe",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T1);
  EXPECT_EQ(ClassifyHtvTrackTier("/host:CPU", "main_worker.py",
                                 HostThreadPinState::kPinned),
            TRACK_TIER_T1);
}

// Per-host classification is core-index agnostic: TPU:1 keeps `Steps` /
// `XLA Modules` in T0, `XLA Ops` in T1 (deferred at `max_loaded_tier=T0`
// unless explicitly expanded, while representative-core selection happens after
// cross-host role join), and auxiliary lines like `Source code` in T2.
TEST(HtvTrackClassifierTest, ClassifiesNonZeroTensorCoreByTrackType) {
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:1", "Steps",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:1", "XLA Modules",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T0);
  const TrackTier tpu1_ops_tier = ClassifyHtvTrackTier(
      "/device:TPU:1", "XLA Ops", HostThreadPinState::kUnpinned);
  EXPECT_EQ(tpu1_ops_tier, TRACK_TIER_T1);
  EXPECT_TRUE(ShouldDeferTrackEvents(tpu1_ops_tier, TRACK_TIER_T0,
                                     TrackExpansionState::kDefault));
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:1", "Source code",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
}

TEST(HtvTrackClassifierTest, ClassifiesNonTensorCoreAndUnpinnedHostAsT2) {
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0 SparseCore 0", "XLA Modules",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0 SparseCore 1", "XLA Ops",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0 Host Interface", "XLA Modules",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:GPU:0", "Steps",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:GPU:0", "XLA Modules",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:GPU:0", "XLA Ops",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/device:TPU:0", "Source code",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
  EXPECT_EQ(ClassifyHtvTrackTier("/host:CPU", "HostBufferStoreLookupsWorkQueue",
                                 HostThreadPinState::kUnpinned),
            TRACK_TIER_T2);
}

TEST(HtvTrackClassifierTest, LoadsTracksAtOrBelowMaxTier) {
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_T0, TRACK_TIER_T0,
                                      TrackExpansionState::kDefault));
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_T1, TRACK_TIER_T1,
                                      TrackExpansionState::kDefault));
}

TEST(HtvTrackClassifierTest, DefersTracksAboveMaxTier) {
  EXPECT_TRUE(ShouldDeferTrackEvents(TRACK_TIER_T1, TRACK_TIER_T0,
                                     TrackExpansionState::kDefault));
  EXPECT_TRUE(ShouldDeferTrackEvents(TRACK_TIER_T2, TRACK_TIER_T1,
                                     TrackExpansionState::kDefault));
}

TEST(HtvTrackClassifierTest, OverridesDeferralWhenExpandedOrUnfiltered) {
  // Explicitly clicking a deferred track loads it even above max_loaded_tier.
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_T2, TRACK_TIER_T0,
                                      TrackExpansionState::kExpanded));
  // Legacy / non-HTV queries (`TRACK_TIER_UNSPECIFIED`) never defer tracks.
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_T2, TRACK_TIER_UNSPECIFIED,
                                      TrackExpansionState::kDefault));
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_UNSPECIFIED, TRACK_TIER_T0,
                                      TrackExpansionState::kDefault));
  // Unrecognized proto3 enum values are treated like `TRACK_TIER_UNSPECIFIED`.
  EXPECT_FALSE(ShouldDeferTrackEvents(TRACK_TIER_T0, static_cast<TrackTier>(99),
                                      TrackExpansionState::kDefault));
  EXPECT_FALSE(ShouldDeferTrackEvents(static_cast<TrackTier>(99), TRACK_TIER_T0,
                                      TrackExpansionState::kDefault));
}

}  // namespace
}  // namespace htv
}  // namespace xprof
