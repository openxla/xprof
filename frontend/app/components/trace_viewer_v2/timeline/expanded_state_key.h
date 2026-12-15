#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_EXPANDED_STATE_KEY_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_EXPANDED_STATE_KEY_H_

#include <string>
#include <tuple>
#include <utility>

#include "absl/container/flat_hash_map.h"

namespace traceviewer {

// Represents a stable key for identifying a group/track across data reloads.
struct GroupKey {
  int nesting_level = 0;
  std::string name;
  std::string parent_name;

  bool operator==(const GroupKey& other) const {
    return nesting_level == other.nesting_level && name == other.name &&
           parent_name == other.parent_name;
  }

  bool operator!=(const GroupKey& other) const { return !(*this == other); }

  bool operator<(const GroupKey& other) const {
    return std::tie(nesting_level, name, parent_name) <
           std::tie(other.nesting_level, other.name, other.parent_name);
  }

  template <typename H>
  friend H AbslHashValue(H h, const GroupKey& k) {
    return H::combine(std::move(h), k.nesting_level, k.name, k.parent_name);
  }
};

// Key for preserving group expansion state across reloads, isolating sync
// tracks from same-named async tracks.
struct ExpandedStateKey {
  GroupKey group;
  bool is_async = false;

  bool operator==(const ExpandedStateKey& other) const {
    return group == other.group && is_async == other.is_async;
  }

  bool operator!=(const ExpandedStateKey& other) const {
    return !(*this == other);
  }

  template <typename H>
  friend H AbslHashValue(H h, const ExpandedStateKey& k) {
    return H::combine(std::move(h), k.group, k.is_async);
  }
};

using ExpandedStateMap = absl::flat_hash_map<ExpandedStateKey, bool>;

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_EXPANDED_STATE_KEY_H_
