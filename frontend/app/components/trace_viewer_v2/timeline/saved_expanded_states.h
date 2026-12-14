#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_

#include <cstddef>
#include <utility>
#include <vector>

#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

namespace traceviewer {

// The expansion states of the timeline tracks that the user expanded or
// collapsed, kept in order from least to most recently set so they can be
// persisted across page reloads.
//
// A state is keyed by the identity of its track (`ExpandedStateKey`), so it
// applies to the tracks with that identity in every trace. The identity
// includes the names of the track and of its parent, and has to match exactly:
// a state does not apply to the same track under a process with another name,
// for example a process whose name starts with another host name. Only the
// `kMaxStates` most recently set states are kept, which bounds the size of the
// saved data.
class SavedExpandedStates {
 public:
  // The maximum number of states that are kept.
  static constexpr size_t kMaxStates = 2000;

  // Sets the expansion state of each track in `states`. These become the most
  // recently set states.
  void Update(const ExpandedStateMap& states);

  // Returns the expansion state of each saved track.
  ExpandedStateMap ToMap() const;

 private:
  // The states, from the least to the most recently set one, without
  // duplicate tracks.
  std::vector<std::pair<ExpandedStateKey, bool>> states_;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_
