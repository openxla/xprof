#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/timeline/expanded_state_key.h"

namespace traceviewer {

// The expansion states of the timeline tracks that the user expanded or
// collapsed, in a form that can be saved as text and read back when the viewer
// is opened again.
//
// A state is keyed by the identity of its track (`ExpandedStateKey`), so it
// applies to the tracks with that identity in every trace. The identity
// includes the names of the track and of its parent, and has to match exactly:
// a state does not apply to the same track under a process with another name,
// for example a process whose name starts with another host name. Only the
// `kMaxStates` most recently set states are kept, which bounds the size of the
// saved text.
class SavedExpandedStates {
 public:
  // The maximum number of states that are kept.
  static constexpr size_t kMaxStates = 2000;

  // Sets the expansion state of each track in `states`. These become the most
  // recently set states.
  void Update(const ExpandedStateMap& states);

  // Returns the expansion state of each saved track.
  ExpandedStateMap ToMap() const;

  // Serializes the states as text with one line per track, from the least to
  // the most recently set one. A line holds five fields that are separated by
  // tabs: the nesting level of the track, `1` if it is an async track (`0`
  // otherwise), `1` if it is expanded (`0` otherwise), its name, and the name
  // of its parent. The names are C-escaped, so that they contain no tabs or
  // line breaks. Returns an empty string if there are no states.
  std::string Serialize() const;

  // Replaces the states with the ones in `serialized`, as produced by
  // `Serialize()`. Further fields at the end of a line are ignored, so that
  // later versions can add some. If a track is listed more than once, its last
  // line is used. Returns false and changes nothing if `serialized` is
  // malformed.
  bool Deserialize(absl::string_view serialized);

 private:
  // The states, from the least to the most recently set one, without
  // duplicate tracks.
  std::vector<std::pair<ExpandedStateKey, bool>> states_;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_SAVED_EXPANDED_STATES_H_
