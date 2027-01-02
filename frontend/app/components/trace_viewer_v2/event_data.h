#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_EVENT_DATA_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_EVENT_DATA_H_

#include <any>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"

namespace traceviewer {

// A generic dictionary type for event data, using std::any to hold
// heterogeneous value types. This is used to construct event payloads that are
// later converted to JavaScript objects.
using EventData = absl::flat_hash_map<std::string, std::any>;

// Constants used for defining event names and data keys for interop with
// JavaScript.

// Following constants are used for event selected event.
inline constexpr absl::string_view kEventSelected = "eventselected";

inline constexpr absl::string_view kEventHovered = "eventhovered";

inline constexpr absl::string_view kEventsSelected = "events_selected";

inline constexpr absl::string_view kEventsSelectedData = "events_selected_data";
inline constexpr absl::string_view kEventsSelectedStartUs = "selectionStartUs";
inline constexpr absl::string_view kEventsSelectedExtentUs =
    "selectionExtentUs";

inline constexpr absl::string_view kEventSelectedIndex = "eventIndex";
inline constexpr absl::string_view kEventSelectedName = "name";
inline constexpr absl::string_view kEventSelectedStart = "startUs";
inline constexpr absl::string_view kEventSelectedDuration = "durationUs";
inline constexpr absl::string_view kEventSelectedSelfTime = "selfTimeUs";
inline constexpr absl::string_view kEventSelectedStartFormatted =
    "startUsFormatted";
inline constexpr absl::string_view kEventSelectedDurationFormatted =
    "durationUsFormatted";
inline constexpr absl::string_view kEventSelectedPid = "pid";
inline constexpr absl::string_view kEventSelectedUid = "uid";
inline constexpr absl::string_view kEventSelectedHloModuleName =
    "hloModuleName";
// Use time-based matches for links, not for graph requests.
inline constexpr absl::string_view kEventSelectedContainingModuleName =
    "containingModuleName";
inline constexpr absl::string_view kEventSelectedHloOpName = "hloOpName";
inline constexpr absl::string_view kEventSelectedArgs = "args";
inline constexpr absl::string_view kEventSelectedTrackName = "trackName";
inline constexpr absl::string_view kEventSelectedInboundFlows = "inboundFlows";
inline constexpr absl::string_view kEventSelectedOutboundFlows =
    "outboundFlows";
inline constexpr absl::string_view kEventSelectedIsCounter = "isCounter";
inline constexpr absl::string_view kEventSelectedCounterValue = "counterValue";
inline constexpr absl::string_view kEventSelectedCounterValueFormatted =
    "counterValueFormatted";

// Constants for fetch data event.
inline constexpr absl::string_view kFetchData = "fetch_data";

inline constexpr absl::string_view kCancelFetchData = "cancel_fetch_data";

inline constexpr absl::string_view kFetchDataStart = "start_time_ms";
inline constexpr absl::string_view kFetchDataEnd = "end_time_ms";

// Constants for the event that asks the host to load the deferred events of a
// hierarchical trace viewer track. The event also carries the visible range in
// `kFetchDataStart` and `kFetchDataEnd`.
inline constexpr absl::string_view kHtvLoadTrack = "htv_load_track";
inline constexpr absl::string_view kHtvLoadTrackPid = "pid";
inline constexpr absl::string_view kHtvLoadTrackTid = "tid";
inline constexpr absl::string_view kHtvLoadTrackPinned = "pinned";

// Constants for search events event.
inline constexpr absl::string_view kSearchEvents = "search_events";
inline constexpr absl::string_view kSearchEventsQuery = "events_query";

// Constants for viewport changed event.
inline constexpr absl::string_view kViewportChanged = "viewport-changed";
inline constexpr absl::string_view kViewportChangedRange = "range";
inline constexpr absl::string_view kViewportChangedMin = "min_ms";
inline constexpr absl::string_view kViewportChangedMax = "max_ms";

// Constants for mouse mode changed event.
inline constexpr absl::string_view kMouseModeChanged = "mouse_mode_changed";
inline constexpr absl::string_view kMouseModeKey = "mouseMode";

// Constants for view history changed event, which tells whether the timeline
// can go back or forward between the views that the user visited.
inline constexpr absl::string_view kViewHistoryChanged = "view_history_changed";
inline constexpr absl::string_view kViewHistoryCanGoBack = "canGoBack";
inline constexpr absl::string_view kViewHistoryCanGoForward = "canGoForward";

// Constants for schedule minimap updated event.
inline constexpr absl::string_view kMinimapUpdated = "minimap_updated";

// Constants for selected event dependencies resolved on the timeline.
inline constexpr absl::string_view kSelectedEventDependencies =
    "selected_event_dependencies";
inline constexpr absl::string_view kSelectedEventDependenciesOperands =
    "operandNames";
inline constexpr absl::string_view kSelectedEventDependenciesConsumers =
    "consumerNames";

// Constants for selected time ranges changed event.
inline constexpr absl::string_view kSelectedTimeRangesChanged =
    "selected_time_ranges_changed";
inline constexpr absl::string_view kSelectedTimeRangesList = "ranges";
inline constexpr absl::string_view kSelectedTimeRangeStart = "startUs";
inline constexpr absl::string_view kSelectedTimeRangeEnd = "endUs";
inline constexpr absl::string_view kSelectedTimeRangeResized = "resizedRange";
inline constexpr absl::string_view kSelectedTimeRangeResizedFromStart =
    "fromStartUs";
inline constexpr absl::string_view kSelectedTimeRangeResizedFromEnd =
    "fromEndUs";
inline constexpr absl::string_view kSelectedTimeRangeResizedToStart =
    "toStartUs";
inline constexpr absl::string_view kSelectedTimeRangeResizedToEnd = "toEndUs";

// Constants for bookmarks changed event.
inline constexpr absl::string_view kBookmarksChanged = "bookmarks_changed";
inline constexpr absl::string_view kBookmarksList = "bookmarks";
inline constexpr absl::string_view kBookmarkTime = "timeUs";

// Event dispatched whenever Application::ResetDataset() clears per-dataset
// timeline state so hosts can clear dataset-scoped undo/overlay mirrors.
inline constexpr absl::string_view kDatasetReset = "dataset_reset";

// Constants for clicking a canvas time-range or bookmark pill to edit its note.
inline constexpr absl::string_view kEditAnnotationLabel =
    "edit_annotation_label";
inline constexpr absl::string_view kEditAnnotationKind = "kind";
inline constexpr absl::string_view kEditAnnotationKindTimeRange = "time_range";
inline constexpr absl::string_view kEditAnnotationKindBookmark = "bookmark";
inline constexpr absl::string_view kEditAnnotationLabelText = "label";
inline constexpr absl::string_view kEditAnnotationScreenX = "screenX";
inline constexpr absl::string_view kEditAnnotationScreenY = "screenY";
}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_EVENT_DATA_H_
