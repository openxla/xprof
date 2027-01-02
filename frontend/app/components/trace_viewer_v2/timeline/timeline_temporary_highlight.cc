// The temporary highlight of the timeline: a transient emphasis of a time
// range, an event or a counter sample, for example while the user hovers an
// annotation or an HLO mini graph node.

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

// The column over the time of a target is at least this wide, so that a
// timestamp or a short event can be seen.
constexpr Pixel kMinColumnWidth = 2.0f;
// The ring around an event is at least this wide. It is drawn this far outside
// of the bar, so that the border of a selected event stays visible inside it.
constexpr Pixel kMinRingWidth = 6.0f;
constexpr Pixel kRingOutset = 2.0f;
constexpr Pixel kRingRounding = 3.0f;
constexpr Pixel kRingThickness = 2.0f;
// A target that extends out of view is drawn up to this far outside of the
// timeline area, where its edges are clipped. Positions much further out
// would lose precision.
constexpr Pixel kOutOfViewMargin = 8.0f;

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

bool Timeline::SetTemporaryHighlightAdjacentEvent(absl::string_view op_name,
                                                  HloNeighborKind kind) {
  absl::ConsumePrefix(&op_name, "%");
  int event_index = -1;
  // The dependencies are those of another event if they were set before the
  // selection changed.
  if (dependencies_.event_index == selected_event_index_) {
    const auto& indices = kind == HloNeighborKind::kOperand
                              ? dependencies_.producer_indices
                              : dependencies_.consumer_indices;
    for (const int index : indices) {
      if (GetEventName(index) == op_name) {
        event_index = index;
        break;
      }
    }
  }
  return SetTemporaryHighlightEvent(event_index);
}

bool Timeline::SetTemporaryHighlightSelectedEvent() {
  return SetTemporaryHighlightEvent(selected_event_index_);
}

void Timeline::ClearTemporaryHighlight() {
  if (temporary_highlights_.empty()) return;
  temporary_highlights_.clear();
  if (redraw_callback_) redraw_callback_();
}

bool Timeline::SetTemporaryHighlightEvent(int event_index) {
  if (event_index < 0 ||
      static_cast<size_t>(event_index) >= timeline_data_.TimedEventCount()) {
    ClearTemporaryHighlight();
    return false;
  }
  const size_t index = static_cast<size_t>(event_index);
  TemporaryHighlightTarget target = {
      .kind = TemporaryHighlightTarget::Kind::kEvent,
      .start_us = timeline_data_.EntryStartUs(index),
      .duration_us = timeline_data_.EntryTotalUs(index),
      .name = std::string(GetEventName(event_index))};
  if (const Group* const group = timeline_data_.FindGroupForLevel(
          timeline_data_.GetEntryLevelSafe(index))) {
    target.pid = group->pid;
    target.track_name = group->name;
  }
  temporary_highlights_.clear();
  temporary_highlights_.push_back({.target = std::move(target),
                                   .event_index = event_index,
                                   .data_epoch = data_epoch_});
  if (redraw_callback_) redraw_callback_();
  return true;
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

void Timeline::DrawTemporaryHighlight(Pixel timeline_width,
                                      Pixel timeline_y_start) {
  if (temporary_highlights_.empty()) return;
  const double px_per_time = px_per_time_unit(timeline_width);
  if (px_per_time <= 0) return;

  const ImRect area = GetTimelineArea();
  const Pixel top = std::max(area.Min.y, ruler_screen_y_ + kRulerHeight);
  // Drawn onto the SelectionOverlay window draw list so ImGui hover tooltips
  // stay on top, clipped below the sticky ruler.
  ImDrawList* const draw_list = ImGui::GetWindowDrawList();
  draw_list->PushClipRect(ImVec2(area.Min.x, top), area.Max,
                          /*intersect_with_current_clip_rect=*/true);
  for (TemporaryHighlight& highlight : temporary_highlights_) {
    const TemporaryHighlightTarget& target = highlight.target;
    // A marker has no duration.
    const Microseconds duration = ClampNonNegativeDuration(target.duration_us);
    const Pixel start_x =
        TimeToScreenX(target.start_us, area.Min.x, px_per_time);
    const Pixel end_x = std::max(
        TimeToScreenX(target.start_us + duration, area.Min.x, px_per_time),
        start_x + kMinColumnWidth);
    // A target that is out of view is not shown: highlighting never moves the
    // view. This also skips a start time that is not a number.
    if (!(end_x >= area.Min.x && start_x <= area.Max.x)) continue;

    const Pixel left = std::max(start_x, area.Min.x - kOutOfViewMargin);
    const Pixel right = std::min(end_x, area.Max.x + kOutOfViewMargin);

    // For a visible event target whose ring intersects the vertical viewport,
    // draw only the event's amber ring (no full-height curtain) so hovering
    // Mini Graph nodes or event annotations does not flicker the whole screen.
    const int event_index = FindTemporaryHighlightEvent(highlight);
    if (event_index >= 0) {
      const int level = timeline_data_.GetEntryLevelSafe(event_index);
      const int group_index =
          GetGroupIndex(timeline_data_.FindGroupForLevel(level));
      if (level >= 0 &&
          static_cast<size_t>(level) < visible_level_offsets_.size() &&
          IsGroupDrawn(group_index)) {
        const Pixel row_y = LevelScreenY(level, timeline_y_start);
        const Pixel ring_half_width =
            std::max(right - left, kMinRingWidth) * 0.5f;
        const Pixel center_x = (left + right) * 0.5f;
        const ImVec2 ring_min(center_x - ring_half_width - kRingOutset,
                              row_y - kEventHeight * 0.5f - kRingOutset);
        const ImVec2 ring_max(center_x + ring_half_width + kRingOutset,
                              row_y + kEventHeight * 0.5f + kRingOutset);
        // While the Pinned section is sticky, `All`-section rings clip below
        // the sticky band so occluded unpinned rows fall back to the column
        // indicator instead of drawing over pinned tracks.
        const Pixel band_top =
            (sticky_offset_ > 0.0f && !IsLevelPinned(level) &&
             visible_level_offsets_[level] >= header_all_offset_)
                ? std::max(top, StickyBandBottom())
                : top;
        const std::optional<Pixel> accordion_clip_top =
            AccordionClipTop(group_index);
        // A row that slides in or out is drawn only below a moving edge, so its
        // ring is cut there as well.
        const Pixel ring_top =
            accordion_clip_top.has_value()
                ? std::max(band_top,
                           *accordion_clip_top + GroupStickyOffset(group_index))
                : band_top;
        if (ring_max.y > ring_top && ring_min.y <= area.Max.y) {
          draw_list->PushClipRect(ImVec2(area.Min.x, ring_top), area.Max,
                                  /*intersect_with_current_clip_rect=*/true);
          draw_list->AddRect(ImVec2(ring_min.x - 1.0f, ring_min.y - 1.0f),
                             ImVec2(ring_max.x + 1.0f, ring_max.y + 1.0f),
                             kTemporaryHighlightOutlineColor,
                             kRingRounding + 1.0f);
          draw_list->AddRect(ring_min, ring_max, kTemporaryHighlightColor,
                             kRingRounding, ImDrawFlags_None, kRingThickness);
          draw_list->PopClipRect();
          continue;
        }
      }
    }

    draw_list->AddRectFilled(ImVec2(left, top), ImVec2(right, area.Max.y),
                             kTemporaryHighlightColumnColor);
    draw_list->AddLine(ImVec2(left, top), ImVec2(left, area.Max.y),
                       kTemporaryHighlightColumnEdgeColor);
    draw_list->AddLine(ImVec2(right, top), ImVec2(right, area.Max.y),
                       kTemporaryHighlightColumnEdgeColor);
  }
  draw_list->PopClipRect();
}

}  // namespace traceviewer
