#include "frontend/app/components/trace_viewer_v2/application.h"

#include <dirent.h>
#include <emscripten/bind.h>
#include <emscripten/em_asm.h>
#include <emscripten/em_js.h>
#include <emscripten/em_macros.h>
#include <emscripten/em_types.h>
#include <emscripten/emscripten.h>
#include <emscripten/html5.h>
#include <emscripten/val.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "frontend/app/components/trace_viewer_v2/animation.h"
#include "frontend/app/components/trace_viewer_v2/canvas_state.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"
#include "frontend/app/components/trace_viewer_v2/color/palettes.h"
#include "frontend/app/components/trace_viewer_v2/event_data.h"
#include "frontend/app/components/trace_viewer_v2/event_manager.h"
#include "frontend/app/components/trace_viewer_v2/fonts/fonts.h"
#include "frontend/app/components/trace_viewer_v2/input_handler.h"
#include "frontend/app/components/trace_viewer_v2/scheduler.h"
#include "frontend/app/components/trace_viewer_v2/timeline/saved_expanded_states.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline_event_lookup.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"
#include "frontend/app/components/trace_viewer_v2/webgpu_render_platform.h"

namespace traceviewer {

namespace {

const char* const kWindowTarget = EMSCRIPTEN_EVENT_TARGET_WINDOW;
const char* const kCanvasTarget = "#canvas";
constexpr float kScrollbarSize = 7.0f;
// The `localStorage` key of the saved track expansion states (see
// `SavedExpandedStates`). All hosts of the timeline share the key, because the
// states are keyed by track.
constexpr char kExpandedStatesStorageKey[] =
    "xprof_trace_viewer_expanded_states";

// Returns a string from window.localStorage, or an empty string if the key does
// not exist or cannot be accessed (e.g. SecurityError in iframe).
EM_JS_DEPS(local_storage_deps, "$stringToNewUTF8")
EM_JS(char*, GetLocalStorageItemJS, (const char* key_ptr), {
  try {
    const key = UTF8ToString(key_ptr);
    const val = window.localStorage ? window.localStorage.getItem(key) : null;
    if (val === null || val === undefined) {
      return 0;
    }
    return stringToNewUTF8(val);
  } catch (e) {
    console.warn('Failed to read from localStorage:', e);
    return 0;
  }
});

// Sets or removes a key in window.localStorage. Guards against exceptions
// (for example QuotaExceededError or SecurityError) to prevent unwinding the
// wasm loop.
EM_JS(void, SetLocalStorageItemJS,
      (const char* key_ptr, const char* value_ptr), {
        try {
          if (!window.localStorage) return;
          const key = UTF8ToString(key_ptr);
          if (value_ptr === 0) {
            window.localStorage.removeItem(key);
          } else {
            window.localStorage.setItem(key, UTF8ToString(value_ptr));
          }
        } catch (e) {
          console.warn('Failed to write to localStorage:', e);
        }
      });

std::string GetLocalStorageItem(const char* key) {
  char* str = GetLocalStorageItemJS(key);
  if (str == nullptr) return "";
  std::string result(str);
  free(str);
  return result;
}

EM_JS(bool, GetFeatureFlagFromJS, (const char* name), {
  if (window.getFeatureFlag) {
    return window.getFeatureFlag(UTF8ToString(name));
  }
  return false;
});

// Returns true if the user asked the OS / browser to minimize non-essential
// motion (the CSS `prefers-reduced-motion: reduce` media query).
bool PrefersReducedMotion() {
  const emscripten::val window = emscripten::val::global("window");
  if (window.isUndefined() || window.isNull() ||
      window["matchMedia"].typeOf().as<std::string>() != "function") {
    return false;
  }
  const emscripten::val query = window.call<emscripten::val>(
      "matchMedia", std::string("(prefers-reduced-motion: reduce)"));
  return !query.isUndefined() && !query.isNull() && query["matches"].as<bool>();
}

EM_BOOL OnResize(int eventType, const EmscriptenUiEvent* uiEvent,
                 void* userData) {
  Application::Instance().RequestRedraw();
  return EM_FALSE;
}

bool HasMouseButtonTransition() {
  for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
    if (ImGui::IsMouseClicked(button) || ImGui::IsMouseReleased(button)) {
      return true;
    }
  }
  return false;
}

EMSCRIPTEN_KEEPALIVE void SetPalette(const std::string& palette_name) {
  ColorPalette& palette = Application::Instance().GetPalette();

  // If the new palette is the same as the current palette is, do not update it
  // again. Custom trace colors keep the preset name, so a preset whose trace
  // colors were replaced still has to be reapplied.
  if (palette.GetCurrentPresetName() == palette_name &&
      !palette.HasCustomTraceColors()) {
    return;
  }

  absl::Status status = palette.FromPreset(palette_name);
  if (!status.ok()) {
    if (!palette.FromPreset(kDefaultPalette).ok()) {
      palette = ColorPalette::Preset::Default();
    }
  }

  Application::Instance().RequestRedraw();
}

EMSCRIPTEN_KEEPALIVE void SetColor(ColorPalette::Key key, ImU32 color) {
  absl::Status status =
      Application::Instance().GetPalette().SetColor(key, color);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to set color: " << status;
  }
  Application::Instance().RequestRedraw();
}

EMSCRIPTEN_KEEPALIVE void SetPanningSpeed(float speed) {
  Application::Instance().SetPanningSpeed(speed);
}

EMSCRIPTEN_KEEPALIVE void SetZoomSpeed(float speed) {
  Application::Instance().SetZoomSpeed(speed);
}

EMSCRIPTEN_KEEPALIVE void SetMouseWheelZoomSpeed(float speed) {
  Application::Instance().SetMouseWheelZoomSpeed(speed);
}

EMSCRIPTEN_KEEPALIVE void SetSmoothNavigationEnabled(bool enabled) {
  Application::Instance().SetSmoothNavigationEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetNavigationAccelerationEnabled(bool enabled) {
  Application::Instance().SetNavigationAccelerationEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetIncrementalFetchEnabled(bool enabled) {
  Application::Instance().SetIncrementalFetchEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetEventTooltipEnabled(bool enabled) {
  Application::Instance().SetEventTooltipEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetSelectedEventTimeRangeEnabled(bool enabled) {
  Application::Instance().SetSelectedEventTimeRangeEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetTrackReorderingEnabled(bool enabled) {
  Application::Instance().SetTrackReorderingEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetTrackManagementEnabled(bool enabled) {
  Application::Instance().SetTrackManagementEnabled(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetBookmarksEnabled(bool enabled) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().set_bookmarks_enabled(enabled);
    app.RequestRedraw();
  }
}

EMSCRIPTEN_KEEPALIVE void SetAnnotationLabelEditingEnabled(bool enabled) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().set_annotation_label_editing_enabled(enabled);
    app.RequestRedraw();
  }
}

EMSCRIPTEN_KEEPALIVE void SetMinimapEnabled(bool enabled) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().set_minimap_enabled(enabled);
  }
}

EMSCRIPTEN_KEEPALIVE void SetMinimapDragging(bool dragging) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().set_minimap_dragging(dragging);
    if (!dragging) {
      app.RequestRedraw();
    }
  }
}

EMSCRIPTEN_KEEPALIVE void SetTrackOrderStorageKey(const std::string& key) {
  Application::Instance().SetTrackOrderStorageKey(key);
}

EMSCRIPTEN_KEEPALIVE void SetExpandAllProcessesByDefault(bool enabled) {
  Application::Instance().SetExpandAllProcessesByDefault(enabled);
}

EMSCRIPTEN_KEEPALIVE void SetDefaultCollapsedTracks(
    const emscripten::val& track_names) {
  if (!track_names.isArray()) {
    LOG(ERROR) << "Failed to set default collapsed tracks: input is not an "
                  "array";
    return;
  }
  Application::Instance().SetDefaultCollapsedTrackNames(
      emscripten::vecFromJSArray<std::string>(track_names));
}

EMSCRIPTEN_KEEPALIVE void SetDefaultCollapsedTrackMaxExpandedLevels(
    int levels) {
  Application::Instance().SetDefaultCollapsedTrackMaxExpandedLevels(levels);
}

EMSCRIPTEN_KEEPALIVE void ResetDataset() {
  Application::Instance().ResetDataset();
}

EMSCRIPTEN_KEEPALIVE void ResetDatasetPreservingTrackState() {
  Application::Instance().ResetDataset(Timeline::TrackStateReset::kPreserve);
}

EMSCRIPTEN_KEEPALIVE void SetCustomTraceColors(
    const emscripten::val& colors_val) {
  if (!colors_val.isArray()) {
    LOG(ERROR) << "Failed to set custom trace colors: input is not an array";
    return;
  }
  const unsigned int length = colors_val["length"].as<unsigned int>();
  if (length > kMaxColors) {
    LOG(ERROR) << "Failed to set custom trace colors: length " << length
               << " exceeds max allowed (" << kMaxColors << ")";
    return;
  }
  std::vector<ImU32> trace_colors =
      emscripten::vecFromJSArray<ImU32>(colors_val);
  ColorPalette& palette = Application::Instance().GetPalette();
  absl::Status status = palette.SetTraceColors(trace_colors);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to set custom trace colors: " << status;
    return;
  }
  Application::Instance().RequestRedraw();
}

void RequestRedraw() { Application::Instance().RequestRedraw(); }

void SetPlaybackState(bool is_playing, double current_time, double play_speed) {
  Application::Instance().SetPlaybackState(is_playing, current_time,
                                           play_speed);
}

EMSCRIPTEN_KEEPALIVE emscripten::val GetPresetPalettes() {
  emscripten::val result = emscripten::val::array();

  auto add_palette = [&result](absl::string_view name,
                               const ColorPalette::Preset& preset) {
    emscripten::val palette_obj = emscripten::val::object();
    palette_obj.set("name", std::string(name));
    emscripten::val preview_colors = emscripten::val::array();
    for (size_t i = 0; i < std::min<size_t>(3, preset.trace_colors.size());
         ++i) {
      ImU32 c = preset.trace_colors[i];
      uint32_t r = c & 0xFF;
      uint32_t g = (c >> 8) & 0xFF;
      uint32_t b = (c >> 16) & 0xFF;
      preview_colors.call<void>("push",
                                absl::StrFormat("#%02x%02x%02x", r, g, b));
    }
    palette_obj.set("previewColors", preview_colors);
    uint32_t bg = preset.background;
    uint32_t bg_r = bg & 0xFF;
    uint32_t bg_g = (bg >> 8) & 0xFF;
    uint32_t bg_b = (bg >> 16) & 0xFF;
    palette_obj.set("backgroundColor",
                    absl::StrFormat("#%02x%02x%02x", bg_r, bg_g, bg_b));
    result.call<void>("push", palette_obj);
  };

  add_palette("Default", ColorPalette::Preset::Default());

  const std::vector<std::string> preset_names = {
      "Material",       "Dracula",         "Monokai",
      "Solarized Dark", "Solarized Light", "Catapult"};
  for (const auto& name : preset_names) {
    auto it = kPresetPalettes.find(name);
    if (it != kPresetPalettes.end()) {
      add_palette(name, it->second);
    }
  }
  return result;
}

// Sets the visible time range of the timeline. `start_us` and `end_us` are in
// microseconds. This is primarily used by the Live Trace Viewer to auto-follow
// the newest sliding window as new streaming data arrives.
EMSCRIPTEN_KEEPALIVE void SetVisibleRange(double start_us, double end_us) {
  Application::Instance().timeline().SetVisibleRange({start_us, end_us});
  Application::Instance().RequestRedraw();
}

// Passes the HLO operand and consumer names of the selected event, so that the
// timeline can draw the HLO dependency arrows (see
// `Timeline::SetSelectedEventDependencies`). Both arguments are JS arrays of
// strings. Called by the page once the names of the selected op are known.
EMSCRIPTEN_KEEPALIVE void SetSelectedEventDependencies(
    const emscripten::val& operand_names,
    const emscripten::val& consumer_names) {
  if (!operand_names.isArray() || !consumer_names.isArray()) {
    LOG(ERROR) << "Failed to set the selected event dependencies: inputs are "
                  "not arrays";
    return;
  }
  Application::Instance().timeline().SetSelectedEventDependencies(
      emscripten::vecFromJSArray<std::string>(operand_names),
      emscripten::vecFromJSArray<std::string>(consumer_names));
}

// Resolves `op_name` as an HLO operand (`is_operand = true`) or consumer
// (`is_operand = false`) of the selected event and focuses the timeline on it.
EMSCRIPTEN_KEEPALIVE void SelectAdjacentEvent(const std::string& op_name,
                                              bool is_operand) {
  Application::Instance().SelectAdjacentEvent(op_name, is_operand);
}

// Returns the number that the JS object `object` has as `key`, if it has one.
std::optional<double> NumberProperty(const emscripten::val& object,
                                     const char* key) {
  const emscripten::val value = object[key];
  if (!value.isNumber()) return std::nullopt;
  return value.as<double>();
}

// Returns the string that the JS object `object` has as `key`, if it has one.
std::optional<std::string> StringProperty(const emscripten::val& object,
                                          const char* key) {
  const emscripten::val value = object[key];
  if (!value.isString()) return std::nullopt;
  return value.as<std::string>();
}

// Converts a JS highlight target object (`time_range`, `event`, or `counter`)
// into a `TemporaryHighlightTarget`. Returns std::nullopt for invalid shapes,
// non-finite timestamps, reversed time ranges, or invalid process IDs.
std::optional<TemporaryHighlightTarget> ParseTemporaryHighlightTarget(
    const emscripten::val& object) {
  if (object.isNull() || object.typeOf().as<std::string>() != "object") {
    return std::nullopt;
  }
  const std::optional<std::string> kind = StringProperty(object, "kind");
  const std::optional<std::string> name = StringProperty(object, "name");
  const std::optional<double> start_us = NumberProperty(object, "startUs");
  // Without a process, the target is for any process.
  std::optional<ProcessId> pid;
  const emscripten::val raw_pid = object["pid"];
  if (!raw_pid.isUndefined() && !raw_pid.isNull()) {
    if (!raw_pid.isNumber() || !ParseProcessId(raw_pid.as<double>(), pid)) {
      return std::nullopt;
    }
  }
  if (kind == "time_range") {
    const std::optional<double> end_us = NumberProperty(object, "endUs");
    if (!start_us.has_value() || !end_us.has_value() ||
        !std::isfinite(*start_us) || !std::isfinite(*end_us) ||
        *end_us < *start_us) {
      return std::nullopt;
    }
    const double duration_us = *end_us - *start_us;
    if (!std::isfinite(duration_us)) return std::nullopt;
    return TemporaryHighlightTarget{
        .kind = TemporaryHighlightTarget::Kind::kTimeRange,
        .start_us = *start_us,
        .duration_us = duration_us};
  }
  if (kind == "event") {
    const std::optional<double> duration_us =
        NumberProperty(object, "durationUs");
    if (!name.has_value() || !start_us.has_value() ||
        !duration_us.has_value() || !std::isfinite(*start_us) ||
        std::isinf(*duration_us)) {
      return std::nullopt;
    }
    std::string track_name;
    const emscripten::val raw_track_name = object["trackName"];
    if (!raw_track_name.isUndefined() && !raw_track_name.isNull()) {
      if (!raw_track_name.isString()) {
        return std::nullopt;
      }
      track_name = raw_track_name.as<std::string>();
    }
    return TemporaryHighlightTarget{
        .kind = TemporaryHighlightTarget::Kind::kEvent,
        .start_us = *start_us,
        .duration_us = *duration_us,
        .name = *name,
        .pid = pid,
        .track_name = std::move(track_name)};
  }
  if (kind == "counter") {
    const std::optional<double> time_us = NumberProperty(object, "timeUs");
    if (!name.has_value() || !time_us.has_value() || !std::isfinite(*time_us)) {
      return std::nullopt;
    }
    return TemporaryHighlightTarget{
        .kind = TemporaryHighlightTarget::Kind::kCounter,
        .start_us = *time_us,
        .name = *name,
        .pid = pid};
  }
  return std::nullopt;
}

// Highlights the given targets on the timeline until they are replaced or
// cleared (see `Timeline::SetTemporaryHighlight`). `targets` is a JS array of
// highlight target objects (see `ParseTemporaryHighlightTargets`).
EMSCRIPTEN_KEEPALIVE void SetTemporaryHighlight(
    const emscripten::val& targets) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().SetTemporaryHighlight(
        ParseTemporaryHighlightTargets(targets));
  }
}

// Highlights the event that `SelectAdjacentEvent` would focus the timeline on.
// Returns whether there is one, and clears the highlight if not.
EMSCRIPTEN_KEEPALIVE bool SetTemporaryHighlightAdjacentEvent(
    const std::string& op_name, bool is_operand) {
  auto& app = Application::Instance();
  if (!app.IsInitialized()) return false;
  return app.timeline().SetTemporaryHighlightAdjacentEvent(
      op_name, is_operand ? Timeline::HloNeighborKind::kOperand
                          : Timeline::HloNeighborKind::kConsumer);
}

// Highlights the selected event. Returns whether there is one, and clears the
// highlight if not.
EMSCRIPTEN_KEEPALIVE bool SetTemporaryHighlightSelectedEvent() {
  auto& app = Application::Instance();
  return app.IsInitialized() &&
         app.timeline().SetTemporaryHighlightSelectedEvent();
}

EMSCRIPTEN_KEEPALIVE void ClearTemporaryHighlight() {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().ClearTemporaryHighlight();
  }
}
// Selects the event with this name, start and duration and brings it into
// view (see `Timeline::RevealEventByIdentity`). A negative `pid` and an empty
// `track_name` match any process and any track. Returns "found", or
// "not_found" or "ambiguous" if no event or several events match, in which
// case none is selected.
EMSCRIPTEN_KEEPALIVE std::string RevealEventByIdentity(
    const std::string& name, double start_us, double duration_us, double pid,
    const std::string& track_name) {
  auto& app = Application::Instance();
  std::optional<ProcessId> parsed_pid;
  if (!app.IsInitialized() || !ParseProcessId(pid, parsed_pid)) {
    return "not_found";
  }
  const EventIdentity identity = {.name = name,
                                  .start_us = start_us,
                                  .duration_us = duration_us,
                                  .pid = parsed_pid,
                                  .track_name = track_name};
  const EventLookupStatus status =
      app.timeline().RevealEventByIdentity(identity);
  if (status == EventLookupStatus::kFound) {
    app.RequestRedraw();
    return "found";
  }
  return status == EventLookupStatus::kAmbiguous ? "ambiguous" : "not_found";
}

EMSCRIPTEN_KEEPALIVE void SetOpCategoryColoringEnabled(bool enabled) {
  auto& app = Application::Instance();
  if (app.IsInitialized()) {
    app.timeline().SetOpCategoryColoringEnabled(enabled);
  }
}

// Generous upper sanity cap so large LLM HLO graphs are never truncated while
// sparse or malformed JS arrays cannot trigger unbounded WASM reservations.
constexpr uint32_t kMaxOpNameCategories = 1'000'000;

EMSCRIPTEN_KEEPALIVE void SetOpNameCategories(
    const emscripten::val& op_names, const emscripten::val& category_ids) {
  if (!op_names.isArray() || !category_ids.isArray()) {
    LOG(ERROR)
        << "Failed to set op name categories: inputs are not JS arrays";
    return;
  }
  const uint32_t names_length = op_names["length"].as<uint32_t>();
  const uint32_t ids_length = category_ids["length"].as<uint32_t>();
  if (names_length != ids_length) {
    LOG(ERROR) << "Failed to set op name categories: length mismatch ("
               << names_length << " vs " << ids_length << ")";
    return;
  }
  if (names_length > kMaxOpNameCategories) {
    LOG(ERROR) << "Failed to set op name categories: length " << names_length
               << " exceeds max allowed (" << kMaxOpNameCategories << ")";
    return;
  }
  auto& app = Application::Instance();
  if (!app.IsInitialized()) {
    return;
  }
  absl::flat_hash_map<std::string, OpCategory> mapping;
  mapping.reserve(names_length);
  for (uint32_t i = 0; i < names_length; ++i) {
    const emscripten::val name_val = op_names[i];
    const emscripten::val id_val = category_ids[i];
    if (!name_val.isString() || !id_val.isNumber()) {
      continue;
    }
    const double raw_id = id_val.as<double>();
    const OpCategory category =
        std::isfinite(raw_id) && raw_id >= 0.0 &&
                raw_id < static_cast<double>(kNumOpCategories) &&
                std::trunc(raw_id) == raw_id
            ? static_cast<OpCategory>(static_cast<int>(raw_id))
            : OpCategory::kOther;
    mapping.insert_or_assign(name_val.as<std::string>(), category);
  }
  app.timeline().SetOpNameCategories(std::move(mapping));
}

EMSCRIPTEN_KEEPALIVE emscripten::val GetOpCategoryLegendColors() {
  const ColorPalette& palette = Application::Instance().GetPalette();
  emscripten::val colors = emscripten::val::array();
  for (size_t i = 0; i < kNumOpCategories; ++i) {
    const ImU32 c = palette.GetOpCategoryBaseColor(static_cast<OpCategory>(i));
    const uint32_t r = (c >> IM_COL32_R_SHIFT) & 0xFFu;
    const uint32_t g = (c >> IM_COL32_G_SHIFT) & 0xFFu;
    const uint32_t b = (c >> IM_COL32_B_SHIFT) & 0xFFu;
    colors.call<void>("push", absl::StrFormat("#%02x%02x%02x", r, g, b));
  }
  return colors;
}

EMSCRIPTEN_BINDINGS(traceviewer) {
  emscripten::function("SetPalette", &SetPalette);
  emscripten::function("SetColor", &SetColor);
  emscripten::function("SetPanningSpeed", &SetPanningSpeed);
  emscripten::function("SetZoomSpeed", &SetZoomSpeed);
  emscripten::function("SetMouseWheelZoomSpeed", &SetMouseWheelZoomSpeed);
  emscripten::function("SetSmoothNavigationEnabled",
                       &SetSmoothNavigationEnabled);
  emscripten::function("SetNavigationAccelerationEnabled",
                       &SetNavigationAccelerationEnabled);
  emscripten::function("SetIncrementalFetchEnabled",
                       &SetIncrementalFetchEnabled);
  emscripten::function("SetEventTooltipEnabled", &SetEventTooltipEnabled);
  emscripten::function("SetSelectedEventTimeRangeEnabled",
                       &SetSelectedEventTimeRangeEnabled);
  emscripten::function("SetTrackReorderingEnabled", &SetTrackReorderingEnabled);
  emscripten::function("SetTrackManagementEnabled", &SetTrackManagementEnabled);
  emscripten::function("SetBookmarksEnabled", &SetBookmarksEnabled);
  emscripten::function("SetAnnotationLabelEditingEnabled",
                       &SetAnnotationLabelEditingEnabled);
  emscripten::function("SetMinimapEnabled", &SetMinimapEnabled);
  emscripten::function("SetMinimapDragging", &SetMinimapDragging);
  emscripten::function("SetTrackOrderStorageKey", &SetTrackOrderStorageKey);
  emscripten::function("SetExpandAllProcessesByDefault",
                       &SetExpandAllProcessesByDefault);
  emscripten::function("SetDefaultCollapsedTracks", &SetDefaultCollapsedTracks);
  emscripten::function("SetDefaultCollapsedTrackMaxExpandedLevels",
                       &SetDefaultCollapsedTrackMaxExpandedLevels);
  emscripten::function("ResetDataset", &ResetDataset);
  emscripten::function("ResetDatasetPreservingTrackState",
                       &ResetDatasetPreservingTrackState);
  emscripten::function("SetCustomTraceColors", &SetCustomTraceColors);
  emscripten::function("RequestRedraw", &RequestRedraw);
  emscripten::function("SetPlaybackState", &SetPlaybackState);
  emscripten::function("GetPresetPalettes", &GetPresetPalettes);
  emscripten::function("setVisibleRange", &SetVisibleRange);
  emscripten::function("SetSelectedEventDependencies",
                       &SetSelectedEventDependencies);
  emscripten::function("SelectAdjacentEvent", &SelectAdjacentEvent);
  emscripten::function("SetTemporaryHighlight", &SetTemporaryHighlight);
  emscripten::function("SetTemporaryHighlightAdjacentEvent",
                       &SetTemporaryHighlightAdjacentEvent);
  emscripten::function("SetTemporaryHighlightSelectedEvent",
                       &SetTemporaryHighlightSelectedEvent);
  emscripten::function("ClearTemporaryHighlight", &ClearTemporaryHighlight);
  emscripten::function("RevealEventByIdentity", &RevealEventByIdentity);
  emscripten::function("SetOpCategoryColoringEnabled",
                       &SetOpCategoryColoringEnabled);
  emscripten::function("SetOpNameCategories", &SetOpNameCategories);
  emscripten::function("GetOpCategoryLegendColors",
                       &GetOpCategoryLegendColors);
}

EMSCRIPTEN_BINDINGS(colors) {
  emscripten::enum_<ColorPalette::Key>("ColorPaletteKey")
      .value("kBackground", ColorPalette::Key::kBackground)
      .value("kForeground", ColorPalette::Key::kForeground)
      .value("kMidtone", ColorPalette::Key::kMidtone)
      .value("kFlameHeader", ColorPalette::Key::kFlameHeader)
      .value("kCollapsedHeader", ColorPalette::Key::kCollapsedHeader)
      .value("kExpandedHeader", ColorPalette::Key::kExpandedHeader)
      .value("kSubtitle", ColorPalette::Key::kSubtitle)
      .value("kRulerText", ColorPalette::Key::kRulerText)
      .value("kRulerLine", ColorPalette::Key::kRulerLine)
      .value("kSelection", ColorPalette::Key::kSelection)
      .value("kHloProducerArrow", ColorPalette::Key::kHloProducerArrow)
      .value("kHloConsumerArrow", ColorPalette::Key::kHloConsumerArrow);
}

}  // namespace

std::vector<TemporaryHighlightTarget> ParseTemporaryHighlightTargets(
    const emscripten::val& targets) {
  std::vector<TemporaryHighlightTarget> parsed;
  if (!targets.isArray()) {
    LOG(ERROR) << "Failed to parse the temporary highlight targets: input is "
                  "not an array";
    return parsed;
  }
  const unsigned int length =
      std::min<unsigned int>(targets["length"].as<unsigned int>(),
                             Timeline::kMaxTemporaryHighlightTargets);
  for (unsigned int i = 0; i < length; ++i) {
    if (std::optional<TemporaryHighlightTarget> target =
            ParseTemporaryHighlightTarget(targets[i]);
        target.has_value()) {
      parsed.push_back(std::move(*target));
    }
  }
  return parsed;
}

// This function initializes the application, setting up the ImGui context,
// the WebGPU rendering platform, and the timeline component. This follows a
// typical pattern for game or rendering applications where resources are
// initialized before the main loop starts.
void Application::Initialize() {
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();

  // Get initial canvas state
  const CanvasState& initial_canvas_state = CanvasState::Current();

  // Load fonts, colors and styles.
  fonts::LoadFonts(initial_canvas_state.device_pixel_ratio());

  std::string palette_name = GetLocalStorageItem("trace_viewer_palette");
  if (palette_name.empty()) {
    palette_name = kDefaultPalette;
  }
  if (!palette_.FromPreset(palette_name).ok()) {
    if (!palette_.FromPreset(kDefaultPalette).ok()) {
      palette_ = ColorPalette::Preset::Default();
    }
  }
  // TODO: b/450584482 - Add a dark theme for the timeline.
  ImGuiStyle& style = ImGui::GetStyle();
  style.ScrollbarSize = kScrollbarSize;
  absl::StatusOr<ImU32> color =
      palette_.GetColor(ColorPalette::Key::kBackground);
  style.Colors[ImGuiCol_WindowBg] =
      color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                 : ImGui::ColorConvertU32ToFloat4(kWhiteColor);
  style.Colors[ImGuiCol_PopupBg] =
      color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                 : ImGui::ColorConvertU32ToFloat4(kWhiteColor);
  color = palette_.GetColor(ColorPalette::Key::kForeground);
  style.Colors[ImGuiCol_Text] =
      color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                 : ImGui::ColorConvertU32ToFloat4(kBlackColor);
  color = palette_.GetColor(ColorPalette::Key::kMidtone);
  style.Colors[ImGuiCol_Border] =
      color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                 : ImGui::ColorConvertU32ToFloat4(kLightGrayColor);
  // Set the table border color to a medium gray. #666666
  // We only use this color for the vertical lines between track title and
  // framechart. Horizontal lines are rendered in timeline.
  style.Colors[ImGuiCol_TableBorderLight] = ImVec4(0.4f, 0.4f, 0.4f, 1.0f);

  // Initialize the platform
  platform_ = std::make_unique<WGPURenderPlatform>();
  platform_->Init(initial_canvas_state);
  timeline_ = std::make_unique<Timeline>(palette_);
  // Track reordering is part of track management, next to pinning and hiding.
  // The hierarchical trace viewer pins tracks and groups them in sections, so
  // it needs track management too.
  const bool track_management_enabled =
      IsFeatureEnabled("enable_track_management") ||
      IsFeatureEnabled("enable_hierarchical_trace_viewer");
  timeline_->set_track_management_enabled(track_management_enabled);
  timeline_->set_track_reordering_enabled(track_management_enabled);
  data_provider_.set_fit_initial_viewport_to_trace(
      IsFeatureEnabled("enable_hierarchical_trace_viewer"));
  timeline_->set_timeline_player_enabled(
      IsFeatureEnabled("enable_timeline_player"));
  timeline_->set_bookmarks_enabled(IsFeatureEnabled("bookmarks"));
  timeline_->set_canvas_undo_redo_enabled(
      traceviewer::IsCanvasUndoRedoEnabled());
  timeline_->set_minimap_enabled(IsFeatureEnabled("enable_minimap"));
  timeline_->set_hlo_dependency_arrows_enabled(
      IsFeatureEnabled("enable_hlo_dependency_arrows"));
  timeline_->SetOpCategoryColoringEnabled(
      IsFeatureEnabled("enable_op_category_coloring"));
  // Smooth expand / collapse, chevron, hover, and viewport navigation motion,
  // unless the user prefers reduced motion.
  const bool animations_enabled = !PrefersReducedMotion();
  timeline_->set_animations_enabled(animations_enabled);
  timeline_->set_smooth_navigation_enabled(animations_enabled);
  timeline_->set_event_callback(
      [](absl::string_view type, const EventData& event_data) {
        EventManager::Instance().DispatchEvent(type, event_data);
      });
  timeline_->set_redraw_callback([this]() { this->RequestRedraw(); });
  track_order_storage_key_ = std::string(kDefaultTrackOrderStorageKey);
  timeline_->set_track_order_changed_callback(
      [this](absl::string_view serialized_order) {
        SaveTrackOrderToLocalStorage(serialized_order);
      });
  RestoreSavedTrackOrder();
  // The tracks that the user expanded or collapsed keep their state when the
  // page is reloaded.
  timeline_->set_expanded_states_changed_callback(
      [this](const ExpandedStateMap& states) {
        SaveExpandedStatesToLocalStorage(states);
      });
  timeline_->set_saved_expanded_states(
      LoadExpandedStatesFromLocalStorage().ToMap());

  ImGuiIO& io = ImGui::GetIO();

  // Set the initial display size for ImGui.
  io.DisplayFramebufferScale = {1.0f, 1.0f};
  UpdateImGuiDisplaySize(initial_canvas_state);
  timeline_->SetInitialCanvasHeight(initial_canvas_state.logical_pixels().y);

  // Enable keyboard navigation for the window. This is required for the
  // timeline to handle keyboard events.
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

  // Register key event handlers to the window.
  emscripten_set_keydown_callback(kWindowTarget, /*user_data=*/this,
                                  /*use_capture=*/true, HandleKeyDown);
  emscripten_set_keyup_callback(kWindowTarget, /*user_data=*/this,
                                /*use_capture=*/true, HandleKeyUp);

  // The canvas element is guaranteed to exist at this point, because
  // traceViewerV2Main() in main.ts ensures it before calling callMain(), which
  // then calls Initialize().
  // Register mouse event handlers to the canvas element, except mouseup which
  // is registered on the window so drags released outside the canvas still
  // terminate cleanly.
  emscripten_set_mousemove_callback(kCanvasTarget, /*user_data=*/this,
                                    /*use_capture=*/true, HandleMouseMove);
  emscripten_set_mouseleave_callback(kCanvasTarget, /*user_data=*/this,
                                     /*use_capture=*/true, HandleMouseLeave);
  emscripten_set_mousedown_callback(kCanvasTarget, /*user_data=*/this,
                                    /*use_capture=*/true, HandleMouseDown);
  emscripten_set_mouseup_callback(kWindowTarget, /*user_data=*/this,
                                  /*use_capture=*/true, HandleMouseUp);
  emscripten_set_blur_callback(kWindowTarget, /*user_data=*/this,
                               /*use_capture=*/false, HandleWindowBlur);

  // Register wheel event handlers to the canvas element.
  emscripten_set_wheel_callback(kCanvasTarget, /*user_data=*/this,
                                /*use_capture=*/true, HandleWheel);
  emscripten_set_resize_callback(kWindowTarget, /*user_data=*/nullptr,
                                 /*use_capture=*/true, OnResize);

  Scheduler::Instance().SetMainLoopCallback([this]() { MainLoop(); });
}

void Application::Shutdown() {
  Scheduler::Instance().Reset();

  // Unregister event handlers. Passing nullptr unregisters the callback.
  emscripten_set_keydown_callback(kWindowTarget, /*user_data=*/nullptr,
                                  /*use_capture=*/true, nullptr);
  emscripten_set_keyup_callback(kWindowTarget, /*user_data=*/nullptr,
                                /*use_capture=*/true, nullptr);
  emscripten_set_mousemove_callback(kCanvasTarget, /*user_data=*/nullptr,
                                    /*use_capture=*/true, nullptr);
  emscripten_set_mouseleave_callback(kCanvasTarget, /*user_data=*/nullptr,
                                     /*use_capture=*/true, nullptr);
  emscripten_set_mousedown_callback(kCanvasTarget, /*user_data=*/nullptr,
                                    /*use_capture=*/true, nullptr);
  emscripten_set_mouseup_callback(kWindowTarget, /*user_data=*/nullptr,
                                  /*use_capture=*/true, nullptr);
  emscripten_set_blur_callback(kWindowTarget, /*user_data=*/nullptr,
                               /*use_capture=*/false, nullptr);
  emscripten_set_wheel_callback(kCanvasTarget, /*user_data=*/nullptr,
                                /*use_capture=*/true, nullptr);
  emscripten_set_resize_callback(kWindowTarget, /*user_data=*/nullptr,
                                 /*use_capture=*/true, nullptr);

  // Clean up and release memory.
  const bool had_timeline = timeline_ != nullptr;
  feature_flags_cache_.clear();
  traceviewer::SetCanvasUndoRedoEnabled(true);
  track_order_storage_key_ = std::string(kDefaultTrackOrderStorageKey);
  data_provider_.Reset();
  data_provider_.set_expand_all_processes_by_default(false);
  data_provider_.set_fit_initial_viewport_to_trace(false);
  data_provider_.SetDefaultCollapsedTrackNames({});
  data_provider_.SetDefaultCollapsedTrackMaxExpandedLevels(1);
  timeline_.reset();
  platform_.reset();

  if (ImGui::GetCurrentContext()) {
    ImGui::DestroyContext();
  }
  // Dispatch after tearing down `timeline_`, `platform_`, and ImGui so
  // listeners cannot re-enter a partially destroyed `Application`; `had_timeline`
  // is captured beforehand so this still fires only when a timeline existed.
  if (had_timeline) {
    EventData event_data;
    event_data.try_emplace(kViewHistoryCanGoBack, false);
    event_data.try_emplace(kViewHistoryCanGoForward, false);
    EventManager::Instance().DispatchEvent(kViewHistoryChanged, event_data);
  }
}

void Application::MainLoop() {
  ImGuiIO& io = ImGui::GetIO();
  io.DeltaTime = GetDeltaTime();

  Animation::UpdateAll(io.DeltaTime);

  Draw();
}

void Application::Draw() {
  // Prevent re-entrant draws (nested frames). Under Angular 18/Zone.js,
  // a canvas resize observer callback can fire synchronously inside an
  // active draw loop. Calling ImGui rendering functions nested inside
  // another active frame triggers a crash. If a draw is already active,
  // we defer the redraw to the next animation frame tick.
  if (frame_active_) {
    RequestRedraw();
    return;
  }
  frame_active_ = true;
  UpdateApplicationColors();
  platform_->NewFrame();
  timeline_->Draw();
  UpdateMouseCursor();
  const bool has_mouse_transition = HasMouseButtonTransition();
  platform_->RenderFrame();
  frame_active_ = false;

  // Schedule a follow-up frame after mouse button transitions or while trickled
  // ImGui input events remain queued (e.g. rapid synthetic Ctrl/Cmd+Z pairs) so
  // input drains and post-drag state settles immediately.
  const bool has_queued_input =
      ImGui::GetCurrentContext() != nullptr &&
      !ImGui::GetCurrentContext()->InputEventsQueue.empty();
  if (Animation::HasActiveAnimations() || has_mouse_transition ||
      has_queued_input) {
    RequestRedraw();
  }
}

void Application::UpdateMouseCursor() {
  ImGuiMouseCursor cursor = ImGui::GetMouseCursor();
  if (cursor == last_cursor_) return;
  last_cursor_ = cursor;

  EM_ASM(
      {
        // EM_ASM only supports JavaScript, not TypeScript.
        var cursor = $0;
        var cursor_css = 'default';
        if (cursor == 1)  // ImGuiMouseCursor_TextInput
          cursor_css = 'text';
        else if (cursor == 2)  // ImGuiMouseCursor_ResizeAll
          cursor_css = 'move';
        else if (cursor == 3)  // ImGuiMouseCursor_ResizeNS
          cursor_css = 'row-resize';
        else if (cursor == 4)  // ImGuiMouseCursor_ResizeEW
          cursor_css = 'col-resize';
        else if (cursor == 7)  // ImGuiMouseCursor_Hand
          cursor_css = 'pointer';

        // The canvas element is guaranteed to exist at this point, because
        // traceViewerV2Main() in main.ts ensures it before calling callMain(),
        // which then calls Initialize().
        document.getElementById('canvas').style.cursor = cursor_css;
      },
      cursor);
}

float Application::GetDeltaTime() {
  const absl::Time time_now = absl::Now();
  auto delta_time = absl::ToDoubleSeconds(time_now - last_frame_time_);
  last_frame_time_ = time_now;
  return std::min(0.1f, static_cast<float>(delta_time));
}

void Application::UpdateApplicationColors() {
  if (palette_.GetVersion() != palette_version_) {
    ImGuiStyle& style = ImGui::GetStyle();
    absl::StatusOr<ImU32> color =
        palette_.GetColor(ColorPalette::Key::kBackground);
    style.Colors[ImGuiCol_WindowBg] =
        color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                   : ImGui::ColorConvertU32ToFloat4(kWhiteColor);
    style.Colors[ImGuiCol_PopupBg] =
        color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                   : ImGui::ColorConvertU32ToFloat4(kWhiteColor);
    color = palette_.GetColor(ColorPalette::Key::kForeground);
    style.Colors[ImGuiCol_Text] =
        color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                   : ImGui::ColorConvertU32ToFloat4(kBlackColor);
    color = palette_.GetColor(ColorPalette::Key::kMidtone);
    style.Colors[ImGuiCol_Border] =
        color.ok() ? ImGui::ColorConvertU32ToFloat4(*color)
                   : ImGui::ColorConvertU32ToFloat4(kLightGrayColor);
    // Set the table border color to a medium gray. #666666
    // We only use this color for the vertical line between track title and
    // framechart. Horizontal lines are rendered in timeline.
    style.Colors[ImGuiCol_TableBorderLight] = ImVec4(0.4f, 0.4f, 0.4f, 1.0f);
    palette_version_ = palette_.GetVersion();
  }
}

void Application::UpdateImGuiDisplaySize(const CanvasState& canvas_state) {
  ImGuiIO& io = ImGui::GetIO();

  // io.DisplaySize tells ImGui the dimensions of the window in logical pixels
  // (or points). ImGui uses this for layout, window positioning, and input
  // handling in a DPI-independent manner.
  io.DisplaySize = canvas_state.logical_pixels();

  // io.DisplayFramebufferScale is the ratio between physical pixels and
  // logical pixels. ImGui uses this to scale its rendering output to match
  // the high-DPI framebuffer.
  const float dpr = canvas_state.device_pixel_ratio();
  io.DisplayFramebufferScale = {dpr, dpr};
}

void Application::SetVisibleFlowCategories(
    const emscripten::val& category_ids) {
  timeline_->SetVisibleFlowCategories(
      emscripten::vecFromJSArray<int>(category_ids));
}

void Application::ResetDataset(Timeline::TrackStateReset track_state) {
  if (!timeline_) return;
  data_provider_.Reset();
  timeline_->ResetForNewDataset(track_state);
  EventManager::Instance().DispatchEvent(kDatasetReset, EventData{});
  RequestRedraw();
}

void Application::SetCanvasUndoRedoEnabled(bool enabled) {
  traceviewer::SetCanvasUndoRedoEnabled(enabled);
  if (timeline_) {
    timeline_->set_canvas_undo_redo_enabled(enabled);
  }
}

bool Application::IsFeatureEnabled(const std::string& name) {
  auto it = feature_flags_cache_.find(name);
  if (it != feature_flags_cache_.end()) {
    return it->second;
  }

  bool enabled = GetFeatureFlagFromJS(name.c_str());
  feature_flags_cache_[name] = enabled;
  return enabled;
}

void Application::SetTrackOrderStorageKey(absl::string_view key) {
  track_order_storage_key_ = key.empty()
                                 ? std::string(kDefaultTrackOrderStorageKey)
                                 : std::string(key);
  RestoreSavedTrackOrder();
}

void Application::RestoreSavedTrackOrder() {
  if (!timeline_) return;
  const std::string saved = LoadTrackOrderFromLocalStorage();
  // Another session may have reset the order, and a malformed saved order is
  // replaced by the natural one.
  if (saved.empty()) {
    timeline_->ResetTrackOrder();
  } else if (!timeline_->RestoreTrackOrder(saved)) {
    timeline_->ResetTrackOrder();
    SaveTrackOrderToLocalStorage("");
  }
}

void Application::SaveTrackOrderToLocalStorage(
    absl::string_view serialized_order) const {
  if (serialized_order.empty()) {
    SetLocalStorageItemJS(track_order_storage_key_.c_str(), nullptr);
  } else {
    std::string order_str(serialized_order);
    SetLocalStorageItemJS(track_order_storage_key_.c_str(), order_str.c_str());
  }
}

std::string Application::LoadTrackOrderFromLocalStorage() const {
  return GetLocalStorageItem(track_order_storage_key_.c_str());
}

SavedExpandedStates Application::LoadExpandedStatesFromLocalStorage() const {
  SavedExpandedStates saved_states;
  if (!saved_states.Deserialize(
          GetLocalStorageItem(kExpandedStatesStorageKey))) {
    LOG(WARNING) << "Ignoring the malformed track expansion states saved in "
                    "localStorage";
  }
  return saved_states;
}

void Application::SaveExpandedStatesToLocalStorage(
    const ExpandedStateMap& states) const {
  SavedExpandedStates saved_states = LoadExpandedStatesFromLocalStorage();
  saved_states.Update(states);
  SetLocalStorageItemJS(kExpandedStatesStorageKey,
                        saved_states.Serialize().c_str());
}

void Application::Resize(float dpr, int width, int height) {
  CanvasState::SetState(dpr, width, height);
  const CanvasState& canvas_state = CanvasState::Current();
  platform_->ResizeSurface(canvas_state);

  UpdateImGuiDisplaySize(canvas_state);

  if (frame_active_) {
    // If a frame draw is already active (re-entrant call during drawing),
    // defer redraw to the next frame tick via RequestRedraw(). Attempting
    // to redraw synchronously now would nested-call ImGui NewFrame()
    // and cause an assertion abort.
    RequestRedraw();
  } else {
    // Otherwise, trigger an immediate synchronous redraw. This ensures
    // the canvas layout size updates in the same event tick as the resize,
    // preventing a blank or stretched canvas frame from flashing on screen
    // (window resizing layout flicker).
    MainLoop();
  }
}

}  // namespace traceviewer
