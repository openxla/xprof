#include "frontend/app/components/trace_viewer_v2/timeline/saved_expanded_states.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

namespace traceviewer {

namespace {

// Drops the least recently set states, which are at the front of `states`, so
// that at most `SavedExpandedStates::kMaxStates` are left.
void DropOldestStates(std::vector<std::pair<ExpandedStateKey, bool>>& states) {
  if (states.size() > SavedExpandedStates::kMaxStates) {
    states.erase(states.begin(),
                 states.end() - SavedExpandedStates::kMaxStates);
  }
}

}  // namespace

void SavedExpandedStates::Update(const ExpandedStateMap& states) {
  // The updated tracks move to the end, as the most recently set ones. This
  // does not use `std::erase_if()`, because the open-source build is C++17.
  states_.erase(
      std::remove_if(states_.begin(), states_.end(),
                     [&states](const std::pair<ExpandedStateKey, bool>& state) {
                       return states.contains(state.first);
                     }),
      states_.end());
  const auto first_new =
      states_.insert(states_.end(), states.begin(), states.end());
  // `states` has no order, so the states that are set together are sorted.
  // This keeps their order, and thus which of them are dropped first, the same
  // on every run.
  std::sort(first_new, states_.end(),
            [](const std::pair<ExpandedStateKey, bool>& a,
               const std::pair<ExpandedStateKey, bool>& b) {
              if (a.first.group != b.first.group) {
                return a.first.group < b.first.group;
              }
              return !a.first.is_async && b.first.is_async;
            });
  DropOldestStates(states_);
}

ExpandedStateMap SavedExpandedStates::ToMap() const {
  ExpandedStateMap states;
  states.reserve(states_.size());
  for (const auto& [key, expanded] : states_) {
    states.insert_or_assign(key, expanded);
  }
  return states;
}

}  // namespace traceviewer
