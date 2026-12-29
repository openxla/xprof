#ifndef THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_ROLE_NAMES_H_
#define THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_ROLE_NAMES_H_

#include "absl/strings/string_view.h"

namespace xprof {
namespace htv {

// Display names of workload roles assigned by the hierarchical trace viewer
// backend and styled by Trace Viewer V2.
inline constexpr absl::string_view kHtvRoleTrainer = "Trainer";
inline constexpr absl::string_view kHtvRoleSampler = "Sampler";
inline constexpr absl::string_view kHtvRoleTrainerAndSampler =
    "Trainer + Sampler";
inline constexpr absl::string_view kHtvRoleCoordinator = "Coordinator";
inline constexpr absl::string_view kHtvRolePathwaysClient = "Pathways Client";
inline constexpr absl::string_view kHtvRoleTpuWorker = "TPU Worker";
inline constexpr absl::string_view kHtvRoleOther = "Other";

}  // namespace htv
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_ROLE_NAMES_H_
