#ifndef THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_TRACK_CLASSIFIER_H_
#define THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_TRACK_CLASSIFIER_H_

#include "absl/strings/string_view.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace htv {

// Suffix of the synthetic custom plane emitted for Macro Stages
// (`/device:CUSTOM:Macro Stages`).
inline constexpr absl::string_view kMacroStagesPlaneSuffix = "Macro Stages";

// Returns true if `plane_name` is the rendered Macro Stages custom plane
// (`/device:CUSTOM:Macro Stages`).
bool IsMacroStagesPlane(absl::string_view plane_name);

// Whether a host thread emitted stage annotations and should be promoted from
// `TRACK_TIER_T2` to `TRACK_TIER_T1`.
enum class HostThreadPinState {
  kUnpinned,
  kPinned,
};

// Whether a track's events were explicitly requested for expansion.
enum class TrackExpansionState {
  kDefault,
  kExpanded,
};

// Classifies a trace plane/line into progressive-loading tiers by track type.
// Progressive tiering currently targets TPU traces (non-TPU devices such as
// GPUs fall back to `TRACK_TIER_T2`, so callers should not set
// `max_loaded_tier` on non-TPU traces):
// - `TRACK_TIER_T0`: `/device:CUSTOM:Macro Stages`, plus `Steps` and
//   `XLA Modules` on every TPU TensorCore.
// - `TRACK_TIER_T1`: TensorCore op-level lines (`XLA Ops`, `Async XLA Ops`,
//   `Framework Name Scope`, `Framework Ops`, `XLA TraceMe`) and pinned host
//   threads (`HostThreadPinState::kPinned`, i.e., host threads emitting stage
//   annotations).
// - `TRACK_TIER_T2`: SparseCore and other non-TensorCore TPU device planes,
//   non-TPU `/device:` planes, auxiliary device lines (e.g. `Source code`,
//   `TC Overlay`), and unpinned host threads.
//
// Note: Classification runs independently per host/plane without global
// topology knowledge, so every TensorCore's `Steps`/`XLA Modules` and op lines
// are classified uniformly here; callers selectively promote representative
// cores via `TrackExpansionState::kExpanded`.
TrackTier ClassifyHtvTrackTier(absl::string_view plane_name,
                               absl::string_view line_name,
                               HostThreadPinState pin_state);

// Returns true when event payloads on a track of `tier` should be deferred
// (leaving a header-only `Thread` entry in `TraceMetadata`) given
// `max_loaded_tier` and `expansion_state`. Uses an explicit priority rank
// (`T0 < T1 < T2`); `TRACK_TIER_UNSPECIFIED` or any unrecognized `TrackTier`
// value on either argument never defers.
bool ShouldDeferTrackEvents(TrackTier tier, TrackTier max_loaded_tier,
                            TrackExpansionState expansion_state);

}  // namespace htv
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_TRACK_CLASSIFIER_H_
