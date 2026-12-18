#ifndef THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_RL_STRUCTURE_H_
#define THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_RL_STRUCTURE_H_

// Cross-host RL role inference for the Hierarchical Trace Viewer (HTV).

#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

namespace xprof {
namespace htv {

// Host roles in deterministic UI display order.
enum class HtvRlRole {
  kTrainer,
  kSampler,
  kTrainerAndSampler,
  kCoordinator,
  kPathwaysClient,
  kTpuWorker,
  kOther,
};

// Returns the UI display name for `role`.
absl::string_view HtvRlRoleDisplayName(HtvRlRole role);

struct HtvHostInput {
  std::string hostname;
  // T0 XSpace and RL summary built by `HtvT0Builder`; must outlive the call.
  const tensorflow::profiler::XSpace* absl_nullable t0_space = nullptr;
  const HtvRlSummary* absl_nullable rl_summary = nullptr;
};

struct HtvRlStructure {
  // hostname -> inferred role.
  absl::flat_hash_map<std::string, HtvRlRole> host_roles;
  // Roles present in the session, in `HtvRlRole` declaration (UI) order.
  std::vector<HtvRlRole> role_order;
  // hostname -> 0-based index of the host within its role (by hostname).
  absl::flat_hash_map<std::string, int> host_index_in_role;
};

// Infers the cross-host RL role grouping of a session from the T0 spaces and RL
// summaries of its hosts.
// - TPU hosts are classified by token-bounded keywords in the XLA module names
//   of their first TensorCore. A host matching both roles yields
//   `kTrainerAndSampler`, unless the placement annotation says "disaggregated"
//   (then the role with more matching module events wins); a "colocated"
//   placement annotation makes every TPU host `kTrainerAndSampler`.
// - Non-TPU hosts are classified by their `HtvHostKind`.
// Returns an empty structure when the session shows no RL signal: no valid RL
// stage events, no disaggregated Trainer+Sampler TPU pair, and no
// `kTrainerAndSampler` host backed by a placement annotation or Coordinator.
HtvRlStructure BuildRlStructure(absl::Span<const HtvHostInput> hosts);

}  // namespace htv
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_RL_STRUCTURE_H_
