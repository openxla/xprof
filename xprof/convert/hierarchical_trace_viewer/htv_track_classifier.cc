#include "xprof/convert/hierarchical_trace_viewer/htv_track_classifier.h"

#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "xla/tsl/profiler/utils/tpu_xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace htv {
namespace {

int TrackTierRank(TrackTier tier) {
  switch (tier) {
    case TRACK_TIER_T0:
      return 1;
    case TRACK_TIER_T1:
      return 2;
    case TRACK_TIER_T2:
      return 3;
    case TRACK_TIER_UNSPECIFIED:
    default:
      return 0;
  }
}

}  // namespace

bool IsMacroStagesPlane(absl::string_view plane_name) {
  absl::string_view custom_suffix = plane_name;
  return absl::ConsumePrefix(&custom_suffix,
                             tsl::profiler::kCustomPlanePrefix) &&
         custom_suffix == kMacroStagesPlaneSuffix;
}

TrackTier ClassifyHtvTrackTier(absl::string_view plane_name,
                               absl::string_view line_name,
                               HostThreadPinState pin_state) {
  if (IsMacroStagesPlane(plane_name)) {
    return TRACK_TIER_T0;
  }

  if (tsl::profiler::GetTensorCoreId(plane_name).has_value()) {
    if (line_name == tsl::profiler::kStepLineName ||
        line_name == tsl::profiler::kXlaModuleLineName) {
      return TRACK_TIER_T0;
    }
    if (line_name == tsl::profiler::kXlaOpLineName ||
        line_name == tsl::profiler::kXlaAsyncOpLineName ||
        line_name == tsl::profiler::kTensorFlowNameScopeLineName ||
        line_name == tsl::profiler::kTensorFlowOpLineName ||
        line_name == "XLA TraceMe") {
      return TRACK_TIER_T1;
    }
    return TRACK_TIER_T2;
  }

  if (absl::StartsWith(plane_name, "/device:")) {
    return TRACK_TIER_T2;
  }

  return pin_state == HostThreadPinState::kPinned ? TRACK_TIER_T1
                                                  : TRACK_TIER_T2;
}

bool ShouldDeferTrackEvents(TrackTier tier, TrackTier max_loaded_tier,
                            TrackExpansionState expansion_state) {
  const int tier_rank = TrackTierRank(tier);
  const int max_rank = TrackTierRank(max_loaded_tier);
  if (expansion_state == TrackExpansionState::kExpanded || tier_rank == 0 ||
      max_rank == 0) {
    return false;
  }
  return tier_rank > max_rank;
}

}  // namespace htv
}  // namespace xprof
