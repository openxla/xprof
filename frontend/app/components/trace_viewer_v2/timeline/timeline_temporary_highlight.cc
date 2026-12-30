// The temporary highlight of the timeline: a transient emphasis of a time
// range, an event or a counter sample, for example while the user hovers an
// annotation or an HLO mini graph node.

#include <algorithm>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"

namespace traceviewer {
namespace {

EventIdentity IdentityOf(
    const TemporaryHighlightTarget& target ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  return {.name = target.name,
          .start_us = target.start_us,
          .duration_us = target.duration_us,
          .pid = target.pid,
          .track_name = target.track_name};
}

}  // namespace

void Timeline::SetTemporaryHighlight(
    std::vector<TemporaryHighlightTarget> targets) {
  targets.resize(std::min(targets.size(), kMaxTemporaryHighlightTargets));
  temporary_highlights_.clear();
  for (TemporaryHighlightTarget& target : targets) {
    temporary_highlights_.push_back({.target = std::move(target)});
  }
  if (redraw_callback_) redraw_callback_();
}

void Timeline::ClearTemporaryHighlight() {
  if (temporary_highlights_.empty()) return;
  temporary_highlights_.clear();
  if (redraw_callback_) redraw_callback_();
}

int Timeline::FindTemporaryHighlightEvent(TemporaryHighlight& highlight) {
  if (highlight.target.kind != TemporaryHighlightTarget::Kind::kEvent) {
    return -1;
  }
  const EventIdentity identity = IdentityOf(highlight.target);
  if (highlight.data_epoch != data_epoch_) {
    highlight.event_index =
        FindEventByIdentity(timeline_data_, identity).event_index;
    highlight.data_epoch = data_epoch_;
  }
  // The index is of the current data. The event is still compared, so that a
  // change of the data that did not advance the epoch leaves the target
  // without an event instead of giving it another one.
  return MatchesEventIdentity(timeline_data_, highlight.event_index, identity)
             ? highlight.event_index
             : -1;
}

}  // namespace traceviewer
