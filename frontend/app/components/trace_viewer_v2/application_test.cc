#include "frontend/app/components/trace_viewer_v2/application.h"

#include <emscripten/bind.h>
#include <emscripten/em_asm.h>
#include <emscripten/emscripten.h>
#include <emscripten/val.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/string_view.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/color/op_category_colors.h"
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

class ApplicationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // We can't fully initialize the application because it requires WebGPU,
    // but we can test the Shutdown logic and state cleanup.
  }

  void TearDown() override {
    Application::Instance().Shutdown();
    ImGui_ImplWGPU_SetHeadlessFlameBatchMode(false);
    EM_ASM({ window.localStorage.clear(); });
    // Ensure we don't leave ImGui context behind if a test fails.
    if (ImGui::GetCurrentContext()) {
      ImGui::DestroyContext();
    }
  }
};

TEST_F(ApplicationTest, ShutdownResetsState) {
  Application& app = Application::Instance();

  // Initially it should not be initialized (assuming this test runs first
  // or after a shutdown).
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());

  // We can't easily call Initialize() here because it will try to call
  // emscripten_webgpu_get_device() and other WebGPU functions which will fail.
  // However, we can verify that Shutdown is safe to call multiple times.
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());
}

TEST_F(ApplicationTest, ShutdownClearsImGuiContext) {
  Application& app = Application::Instance();

  // Manually create an ImGui context to simulate an initialized app.
  ImGui::CreateContext();
  EXPECT_NE(ImGui::GetCurrentContext(), nullptr);

  app.Shutdown();

  EXPECT_EQ(ImGui::GetCurrentContext(), nullptr);

  EXPECT_FALSE(app.IsInitialized());
}

TEST_F(ApplicationTest, IsFeatureEnabledReadsFromJs) {
  Application& app = Application::Instance();
  app.Shutdown();

  EM_ASM({
    window.getFeatureFlag = (name) => {
      if (name === 'test_flag_true') return true;
      if (name === 'test_flag_false') return false;
      return false;
    };
  });

  EXPECT_TRUE(app.IsFeatureEnabled("test_flag_true"));
  EXPECT_FALSE(app.IsFeatureEnabled("test_flag_false"));
}

TEST_F(ApplicationTest, IsFeatureEnabledCachesValue) {
  Application& app = Application::Instance();
  app.Shutdown();

  EM_ASM({
    window.getFeatureFlagCallCount = 0;
    window.getFeatureFlag = (name) => {
      window.getFeatureFlagCallCount++;
      return name === 'test_flag_cached';
    };
  });

  // First call should call JS and cache the result.
  EXPECT_TRUE(app.IsFeatureEnabled("test_flag_cached"));
  EXPECT_EQ(EM_ASM_INT({ return window.getFeatureFlagCallCount; }), 1);

  // Second call should return cached result and not call JS.
  EXPECT_TRUE(app.IsFeatureEnabled("test_flag_cached"));
  EXPECT_EQ(EM_ASM_INT({ return window.getFeatureFlagCallCount; }), 1);
}

TEST_F(ApplicationTest, NavigationMethodsSafeWhenUninitialized) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());

  // Calling search navigation methods when timeline is uninitialized should be
  // safe no-ops without crashing.
  app.NavigateToNextSearchResult();
  app.NavigateToPrevSearchResult();
  app.RevealEvent(0);
  app.SelectAdjacentEvent("operand", /*is_operand=*/true);
}

TEST_F(ApplicationTest, RevealEventByIdentityFindsNoEventWhenUninitialized) {
  Application& app = Application::Instance();
  app.Shutdown();

  // The page gets the outcome as a string.
  EXPECT_TRUE(EM_ASM_INT({
    const outcome = Module.RevealEventByIdentity("fusion.1", 10, 2, -1, "");
    return outcome == "not_found";
  }));
}

TEST_F(ApplicationTest, RevealEventByIdentityDelegatesAndValidatesPid) {
  Application& app = Application::Instance();
  auto timeline = std::make_unique<Timeline>(app.GetPalette());
  FlameChartTimelineData data;
  data.groups = {
      {.name = "XLA Ops",
       .start_level = 0,
       .nesting_level = kThreadNestingLevel,
       .expanded = true,
       .level_count = 1,
       .pid = 0},
      {.name = "XLA Ops",
       .start_level = 1,
       .nesting_level = kThreadNestingLevel,
       .expanded = true,
       .level_count = 1,
       .pid = 2},
      {.name = "Steps",
       .start_level = 2,
       .nesting_level = kThreadNestingLevel,
       .expanded = true,
       .level_count = 1,
       .pid = 2},
  };
  data.level_offsets = {0, 1, 2, 3};
  data.level_event_indices = {0, 1, 2};
  data.entry_names = {"fusion.1", "fusion.1", "fusion.1"};
  data.entry_start_times = {10.0, 10.0, 10.0};
  data.entry_total_times = {2.0, 2.0, 2.0};
  data.entry_levels = {0, 1, 2};
  timeline->SetTimelineData(std::move(data));
  timeline->set_data_time_range({0.0, 100.0});
  app.set_timeline_for_test(std::move(timeline));

  // Negative wildcard pid + empty track_name matches all 3 -> "ambiguous".
  EXPECT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("fusion.1", 10, 2, -1, "") ===
           "ambiguous";
  }));
  // Explicit pid 0 finds the unique event on process 0.
  EXPECT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("fusion.1", 10, 2, 0, "") === "found";
  }));
  EXPECT_EQ(app.timeline().selected_event_index(), 0);
  // Explicit pid 2 + track_name "Steps" disambiguates between the two pid 2
  // tracks.
  EXPECT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("fusion.1", 10, 2, 2, "Steps") ===
           "found";
  }));
  EXPECT_EQ(app.timeline().selected_event_index(), 2);
  // Missing event returns "not_found".
  EXPECT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("missing", 10, 2, -1, "") ===
           "not_found";
  }));
  // Non-finite, fractional (positive and negative), and out-of-range pids are
  // rejected as "not_found" rather than treated as wildcards or truncated.
  EXPECT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("fusion.1", 10, 2, NaN, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, Infinity, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, -Infinity, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, 0.5, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, 2.5, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, -0.5, "") ===
               "not_found" &&
           Module.RevealEventByIdentity("fusion.1", 10, 2, 1e30, "") ===
               "not_found";
  }));
}

// Returns the JS value that the JSON text `json` describes.
emscripten::val ParseJson(const std::string& json) {
  return emscripten::val::global("JSON").call<emscripten::val>("parse", json);
}

TEST_F(ApplicationTest, ParsesTimeRangeHighlightTarget) {
  const std::vector<TemporaryHighlightTarget> targets =
      ParseTemporaryHighlightTargets(
          ParseJson(R"([{"kind": "time_range", "startUs": 10, "endUs": 25}])"));

  ASSERT_THAT(targets, SizeIs(1));
  EXPECT_EQ(targets[0].kind, TemporaryHighlightTarget::Kind::kTimeRange);
  EXPECT_EQ(targets[0].start_us, 10.0);
  EXPECT_EQ(targets[0].duration_us, 15.0);
}

TEST_F(ApplicationTest, ParsesEventHighlightTarget) {
  const std::vector<TemporaryHighlightTarget> targets =
      ParseTemporaryHighlightTargets(ParseJson(R"([{
        "kind": "event",
        "name": "fusion.1",
        "startUs": 10,
        "durationUs": 2,
        "pid": 3,
        "trackName": "XLA Ops"
      }])"));

  ASSERT_THAT(targets, SizeIs(1));
  EXPECT_EQ(targets[0].kind, TemporaryHighlightTarget::Kind::kEvent);
  EXPECT_EQ(targets[0].name, "fusion.1");
  EXPECT_EQ(targets[0].start_us, 10.0);
  EXPECT_EQ(targets[0].duration_us, 2.0);
  EXPECT_EQ(targets[0].pid, ProcessId{3});
  EXPECT_EQ(targets[0].track_name, "XLA Ops");
}

TEST_F(ApplicationTest, ParsesEventHighlightTargetOfAnyProcessAndTrack) {
  const std::vector<TemporaryHighlightTarget> targets =
      ParseTemporaryHighlightTargets(ParseJson(R"([
        {"kind": "event", "name": "fusion.1", "startUs": 10, "durationUs": 2},
        {"kind": "event", "name": "fusion.2", "startUs": 20, "durationUs": 2,
         "pid": -1, "trackName": ""},
        {"kind": "event", "name": "fusion.null", "startUs": 25, "durationUs": 2,
         "pid": null, "trackName": null},
        {"kind": "event", "name": "fusion.3", "startUs": 30, "durationUs": 2,
         "pid": 1e30, "trackName": ""},
        {"kind": "event", "name": "fusion.bad_pid", "startUs": 35,
         "durationUs": 2, "pid": "3"},
        {"kind": "event", "name": "fusion.bad_track", "startUs": 40,
         "durationUs": 2, "trackName": 123},
        {"kind": "counter", "name": "Memory", "timeUs": 45, "pid": "3"}
      ])"));

  ASSERT_THAT(targets, SizeIs(3));
  EXPECT_EQ(targets[0].name, "fusion.1");
  EXPECT_EQ(targets[0].pid, std::nullopt);
  EXPECT_EQ(targets[0].track_name, "");
  EXPECT_EQ(targets[1].name, "fusion.2");
  EXPECT_EQ(targets[1].pid, std::nullopt);
  EXPECT_EQ(targets[1].track_name, "");
  EXPECT_EQ(targets[2].name, "fusion.null");
  EXPECT_EQ(targets[2].pid, std::nullopt);
  EXPECT_EQ(targets[2].track_name, "");
}

TEST_F(ApplicationTest, SkipsNonFiniteAndReversedHighlightTargets) {
  emscripten::val targets = emscripten::val::array();
  auto push_obj = [&](const emscripten::val& obj) {
    targets.call<void>("push", obj);
  };
  // Reversed time_range (endUs < startUs).
  push_obj(ParseJson(R"({"kind": "time_range", "startUs": 25, "endUs": 10})"));
  // Non-finite time_range bounds.
  emscripten::val nan_end = emscripten::val::object();
  nan_end.set("kind", "time_range");
  nan_end.set("startUs", 10.0);
  nan_end.set("endUs", std::numeric_limits<double>::quiet_NaN());
  push_obj(nan_end);

  emscripten::val inf_end = emscripten::val::object();
  inf_end.set("kind", "time_range");
  inf_end.set("startUs", 10.0);
  inf_end.set("endUs", std::numeric_limits<double>::infinity());
  push_obj(inf_end);

  // Non-finite event startUs or infinite durationUs.
  emscripten::val nan_event = emscripten::val::object();
  nan_event.set("kind", "event");
  nan_event.set("name", "fusion.1");
  nan_event.set("startUs", std::numeric_limits<double>::quiet_NaN());
  nan_event.set("durationUs", 2.0);
  push_obj(nan_event);

  emscripten::val inf_dur = emscripten::val::object();
  inf_dur.set("kind", "event");
  inf_dur.set("name", "fusion.1");
  inf_dur.set("startUs", 10.0);
  inf_dur.set("durationUs", std::numeric_limits<double>::infinity());
  push_obj(inf_dur);

  // Non-finite counter timeUs.
  emscripten::val nan_counter = emscripten::val::object();
  nan_counter.set("kind", "counter");
  nan_counter.set("name", "Memory");
  nan_counter.set("timeUs", std::numeric_limits<double>::quiet_NaN());
  push_obj(nan_counter);

  // Valid marker event (NaN durationUs is allowed for markers).
  emscripten::val marker_event = emscripten::val::object();
  marker_event.set("kind", "event");
  marker_event.set("name", "marker");
  marker_event.set("startUs", 42.0);
  marker_event.set("durationUs", std::numeric_limits<double>::quiet_NaN());
  push_obj(marker_event);

  const std::vector<TemporaryHighlightTarget> parsed =
      ParseTemporaryHighlightTargets(targets);
  ASSERT_THAT(parsed, SizeIs(1));
  EXPECT_EQ(parsed[0].name, "marker");
  EXPECT_EQ(parsed[0].start_us, 42.0);
}

TEST_F(ApplicationTest, ParsesCounterHighlightTarget) {
  const std::vector<TemporaryHighlightTarget> targets =
      ParseTemporaryHighlightTargets(ParseJson(
          R"([{"kind": "counter", "name": "Memory", "timeUs": 30, "pid": 3}])"));

  ASSERT_THAT(targets, SizeIs(1));
  EXPECT_EQ(targets[0].kind, TemporaryHighlightTarget::Kind::kCounter);
  EXPECT_EQ(targets[0].name, "Memory");
  EXPECT_EQ(targets[0].start_us, 30.0);
  EXPECT_EQ(targets[0].duration_us, 0.0);
  EXPECT_EQ(targets[0].pid, ProcessId{3});
}

TEST_F(ApplicationTest, SkipsHighlightTargetsOfOtherShapes) {
  // Only the last one is a target with all that its kind needs.
  const std::vector<TemporaryHighlightTarget> targets =
      ParseTemporaryHighlightTargets(ParseJson(R"([
        null,
        7,
        "event",
        {"kind": "flow", "startUs": 10, "endUs": 25},
        {"kind": "time_range", "startUs": 10},
        {"kind": "time_range", "startUs": "10", "endUs": "25"},
        {"kind": "event", "startUs": 10, "durationUs": 2},
        {"kind": "counter", "name": "Memory"},
        {"kind": "time_range", "startUs": 40, "endUs": 50}
      ])"));

  ASSERT_THAT(targets, SizeIs(1));
  EXPECT_EQ(targets[0].start_us, 40.0);
}

TEST_F(ApplicationTest, ParsesNoHighlightTargetsFromWhatIsNotAnArray) {
  EXPECT_THAT(ParseTemporaryHighlightTargets(ParseJson(
                  R"({"kind": "time_range", "startUs": 10, "endUs": 25})")),
              IsEmpty());
}

TEST_F(ApplicationTest, ParsesAtMostMaxHighlightTargets) {
  emscripten::val targets = emscripten::val::array();
  for (size_t i = 0; i < Timeline::kMaxTemporaryHighlightTargets + 4; ++i) {
    targets.call<void>(
        "push",
        ParseJson(R"({"kind": "time_range", "startUs": 10, "endUs": 25})"));
  }

  EXPECT_THAT(ParseTemporaryHighlightTargets(targets),
              SizeIs(Timeline::kMaxTemporaryHighlightTargets));
}

TEST_F(ApplicationTest, TemporaryHighlightIsSafeWhenUninitialized) {
  Application& app = Application::Instance();
  app.Shutdown();

  // The page calls these via Embind bindings.
  EM_ASM({
    const target = {};
    target.kind = "time_range";
    target.startUs = 10;
    target.endUs = 25;
    Module.SetTemporaryHighlight([target]);
    Module.ClearTemporaryHighlight();
  });
  EXPECT_FALSE(EM_ASM_INT(
      { return Module.SetTemporaryHighlightAdjacentEvent("operand", true); }));
  EXPECT_FALSE(
      EM_ASM_INT({ return Module.SetTemporaryHighlightSelectedEvent(); }));
}

TEST_F(ApplicationTest, TemporaryHighlightEmbindWrappersDelegateWhenInitialized) {
  Application& app = Application::Instance();
  auto timeline = std::make_unique<Timeline>(app.GetPalette());
  FlameChartTimelineData data;
  data.groups = {
      {.name = "XLA Ops",
       .start_level = 0,
       .nesting_level = kThreadNestingLevel,
       .expanded = true,
       .level_count = 1,
       .pid = 0},
  };
  data.level_offsets = {0, 3};
  data.level_event_indices = {0, 1, 2};
  data.entry_names = {"operand.1", "fusion.1", "consumer.1"};
  data.entry_start_times = {0.0, 10.0, 20.0};
  data.entry_total_times = {2.0, 2.0, 2.0};
  data.entry_levels = {0, 0, 0};
  timeline->SetTimelineData(std::move(data));
  timeline->set_data_time_range({0.0, 100.0});
  app.set_timeline_for_test(std::move(timeline));

  EM_ASM({
    Module.SetTemporaryHighlight([
      {kind: "event", name: "fusion.1", startUs: 10, durationUs: 2},
    ]);
  });
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              ElementsAre(1));

  EM_ASM({ Module.ClearTemporaryHighlight(); });
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              IsEmpty());

  // No event selected yet.
  EXPECT_FALSE(
      EM_ASM_INT({ return Module.SetTemporaryHighlightSelectedEvent(); }));

  // Select fusion.1 and wire its operand/consumer dependencies.
  ASSERT_TRUE(EM_ASM_INT({
    return Module.RevealEventByIdentity("fusion.1", 10, 2, 0, "XLA Ops") ===
           "found";
  }));
  EM_ASM({
    Module.SetSelectedEventDependencies(["operand.1"], ["consumer.1"]);
  });

  EXPECT_TRUE(
      EM_ASM_INT({ return Module.SetTemporaryHighlightSelectedEvent(); }));
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              ElementsAre(1));

  EXPECT_TRUE(EM_ASM_INT(
      { return Module.SetTemporaryHighlightAdjacentEvent("operand.1", true); }));
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              ElementsAre(0));

  EXPECT_TRUE(EM_ASM_INT({
    return Module.SetTemporaryHighlightAdjacentEvent("consumer.1", false);
  }));
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              ElementsAre(2));

  EXPECT_FALSE(EM_ASM_INT(
      { return Module.SetTemporaryHighlightAdjacentEvent("missing", true); }));
  EXPECT_THAT(app.timeline().temporary_highlight_event_indices_for_test(),
              IsEmpty());
}
TEST_F(ApplicationTest, SaveAndLoadTrackOrderUseSeparateKeysPerViewer) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_EQ(app.track_order_storage_key(),
            Application::kDefaultTrackOrderStorageKey);
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), "");

  constexpr absl::string_view kTraceOrder =
      R"({"orders":[{"parent":[["TPU:0",0]],"order":[["XLA Ops",0],["Steps",0]]}]})";
  app.SaveTrackOrderToLocalStorage(kTraceOrder);
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), kTraceOrder);
  EXPECT_EQ(EM_ASM_INT({ return window.localStorage.length; }), 1);
  EXPECT_TRUE(EM_ASM_INT({
    return window.localStorage.getItem('xprof_trace_viewer_track_order') !==
            null
        ? 1
        : 0;
  }));

  // Switching to the Kernel Viewer key isolates its saved order from the
  // Trace Viewer's saved order.
  app.SetTrackOrderStorageKey("xprof_kernel_viewer_track_order");
  EXPECT_EQ(app.track_order_storage_key(), "xprof_kernel_viewer_track_order");
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), "");

  constexpr absl::string_view kKernelOrder =
      R"({"orders":[{"parent":[["TPU:0",0]],"order":[["XLU",0],["MXU",0]]}]})";
  app.SaveTrackOrderToLocalStorage(kKernelOrder);
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), kKernelOrder);
  EXPECT_EQ(EM_ASM_INT({ return window.localStorage.length; }), 2);
  EXPECT_TRUE(EM_ASM_INT({
    return window.localStorage.getItem('xprof_kernel_viewer_track_order') !==
            null
        ? 1
        : 0;
  }));

  // Saving an empty string removes only the active viewer's key.
  app.SaveTrackOrderToLocalStorage("");
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), "");
  EXPECT_EQ(EM_ASM_INT({ return window.localStorage.length; }), 1);

  // Passing an empty key or shutting down resets to the default Trace Viewer
  // key, where the Trace Viewer order is still intact.
  app.SetTrackOrderStorageKey("");
  EXPECT_EQ(app.track_order_storage_key(),
            Application::kDefaultTrackOrderStorageKey);
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), kTraceOrder);

  app.SetTrackOrderStorageKey("xprof_kernel_viewer_track_order");
  app.Shutdown();
  EXPECT_EQ(app.track_order_storage_key(),
            Application::kDefaultTrackOrderStorageKey);
  app.SaveTrackOrderToLocalStorage("");
  EXPECT_EQ(app.LoadTrackOrderFromLocalStorage(), "");
}

TEST_F(ApplicationTest, TrackOrderMethodsAreSafeWhenUninitialized) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());

  app.SetTrackOrderStorageKey("xprof_kernel_viewer_track_order");
  app.SetTrackReorderingEnabled(true);
  app.RestoreSavedTrackOrder();
}

TEST_F(ApplicationTest, ShutdownResetsDefaultTrackExpansionSettings) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_FALSE(app.data_provider().expand_all_processes_by_default());
  EXPECT_TRUE(app.data_provider().default_collapsed_track_names().empty());

  app.SetExpandAllProcessesByDefault(true);
  app.SetDefaultCollapsedTrackNames({"Named Scope", "Pallas Primitives"});
  EXPECT_TRUE(app.data_provider().expand_all_processes_by_default());
  EXPECT_EQ(app.data_provider().default_collapsed_track_names().size(), 2);
  EXPECT_TRUE(app.data_provider().default_collapsed_track_names().contains(
      "Named Scope"));
  EXPECT_TRUE(app.data_provider().default_collapsed_track_names().contains(
      "Pallas Primitives"));

  // Switching kernels resets dataset metadata while preserving viewer defaults.
  app.data_provider().Reset();
  EXPECT_TRUE(app.data_provider().expand_all_processes_by_default());
  EXPECT_EQ(app.data_provider().default_collapsed_track_names().size(), 2);

  // Shutting down restores clean Trace Viewer defaults.
  app.Shutdown();
  EXPECT_FALSE(app.data_provider().expand_all_processes_by_default());
  EXPECT_TRUE(app.data_provider().default_collapsed_track_names().empty());
}

TEST_F(ApplicationTest, ShutdownResetsDefaultCollapsedTrackMaxExpandedLevels) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_EQ(app.data_provider().default_collapsed_track_max_expanded_levels(),
            1);

  app.SetDefaultCollapsedTrackMaxExpandedLevels(10);
  EXPECT_EQ(app.data_provider().default_collapsed_track_max_expanded_levels(),
            10);

  // Switching kernels resets dataset metadata while preserving viewer defaults.
  app.data_provider().Reset();
  EXPECT_EQ(app.data_provider().default_collapsed_track_max_expanded_levels(),
            10);

  // Shutting down restores clean Trace Viewer defaults.
  app.Shutdown();
  EXPECT_EQ(app.data_provider().default_collapsed_track_max_expanded_levels(),
            1);
}

TEST_F(ApplicationTest, NavigationPreferenceSettersSafeWhenUninitialized) {
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());

  app.SetSmoothNavigationEnabled(false);
  app.SetNavigationAccelerationEnabled(false);
  app.SetMouseWheelZoomSpeed(0.01f);
}

TEST_F(ApplicationTest, SetPaletteReappliesActivePresetAfterCustomTraceColors) {
  ColorPalette& palette = Application::Instance().GetPalette();
  ASSERT_TRUE(palette.FromPreset("Dracula").ok());
  const std::vector<ImU32> preset_trace_colors(palette.GetTraceColors().begin(),
                                               palette.GetTraceColors().end());

  // The page calls these.
  EM_ASM({
    Module.SetCustomTraceColors([0xff030201]);
    Module.SetPalette("Dracula");
  });

  EXPECT_FALSE(palette.HasCustomTraceColors());
  EXPECT_THAT(palette.GetTraceColors(), ElementsAreArray(preset_trace_colors));
  // Restores the palette the application starts with for the tests that follow.
  ASSERT_TRUE(palette.FromPreset("Default").ok());
}

TEST_F(ApplicationTest, ZoomMipMultiSliceOverflowDoesNotLeakDynamicGpuSlots) {
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.DisplaySize = ImVec2(1920.0f, 800.0f);
  io.DeltaTime = 0.1f;
  io.Fonts->Build();

  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(true);
  ImGui_ImplWGPU_ResetDynamicFlameInstances();

  ColorPalette palette = ColorPalette::Default();
  Timeline timeline(palette);

  FlameChartTimelineData data;
  data.all_levels_start_sorted = true;
  data.interned_string_pool = {"", "wasm_zoom_op"};
  data.groups = {
      Group{.type = Group::Type::kFlame,
            .name = "Process 1",
            .start_level = 0,
            .nesting_level = kProcessNestingLevel,
            .expanded = true,
            .child_indices = {1},
            .level_count = 1,
            .has_children = true,
            .pid = 1},
      Group{.type = Group::Type::kFlame,
            .name = "Thread 1",
            .start_level = 0,
            .nesting_level = kThreadNestingLevel,
            .expanded = true,
            .parent_index = 0,
            .level_count = 1,
            .pid = 1,
            .tid = 1,
            .local_name_ids = {1u},
            .name_offset = 0},
  };

  constexpr int kNumEvents = 24000;
  data.ReservePacked(kNumEvents);
  for (int i = 0; i < kNumEvents; ++i) {
    data.packed_start_ps_.PushBack(static_cast<uint64_t>(i) * 2'500'000ULL);
    data.packed_total_ps_.PushBack(1'500'000ULL);
    data.compact_name_u16_.push_back(0u);
  }
  data.level_offsets = {0, kNumEvents};

  timeline.set_data_time_range({0.0, 60000.0});
  timeline.SetTimelineData(std::move(data));

  auto draw_frame = [&]() {
    ImGui::NewFrame();
    timeline.Draw();
    ImGui::Render();
  };

  // 1. Single-slice zero-copy fast path under WASM (chunk 0 only of 8,192-bin
  // tier at 1000px viewport).
  io.DisplaySize = ImVec2(1000.0f, 800.0f);
  timeline.SetVisibleRange({0.0, 6000.0}, /*animate=*/false);
  draw_frame();
  EXPECT_EQ(timeline.zoom_mip_cache_misses_for_test(), 1u);
  EXPECT_GT(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 500u);
  EXPECT_LE(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 1024u);
  EXPECT_EQ(timeline.dynamic_raw_flame_instances_count_for_test(), 0u);

  // 2. Multi-slice coalesced success path (~2,048 tiles across 2 chunks).
  io.DisplaySize = ImVec2(1920.0f, 800.0f);
  ImGui_ImplWGPU_ResetDynamicFlameInstances();
  timeline.SetVisibleRange({0.0, 15000.0}, /*animate=*/false);
  draw_frame();
  const size_t two_chunk_count = ImGui_ImplWGPU_GetDynamicFlameInstanceCount();
  EXPECT_GT(two_chunk_count, 1800u);
  EXPECT_LT(two_chunk_count, 2300u);

  // 3. Multi-slice overflow must not leak slice-0 slots when slice 0 (~1,024)
  // fits in remaining headroom (1,200) but the combined 2-chunk draw (~2,048)
  // exceeds `kMaxDynamicGpuFlameInstances`.
  ImGui_ImplWGPU_ResetDynamicFlameInstances();
  constexpr size_t kPrefillCount = kMaxDynamicGpuFlameInstances - 1200;
  std::vector<ImGui_ImplWGPU_FlameInstance> prefill(kPrefillCount);
  ASSERT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(prefill.data(),
                                                       prefill.size()),
            0u);
  ASSERT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), kPrefillCount);

  draw_frame();
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), kPrefillCount);
  EXPECT_TRUE(timeline.emitted_gpu_flame_batches_for_test().empty());

  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(false);
}

TEST_F(ApplicationTest, HeadlessWebGpuFlameBufferTracksOffsetsCapsAndBatches) {
  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(false);
  EXPECT_FALSE(ImGui_ImplWGPU_IsFlameBatchingAvailable());
  EXPECT_FALSE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(2));

  ImGui::CreateContext();
  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(true);
  EXPECT_TRUE(ImGui_ImplWGPU_IsFlameBatchingAvailable());

  // Headless mode ignores `capacity_instances` (real GPU CopyBufferToBuffer
  // growth requires a live wgpu::Device) and tracks cumulative static append
  // offsets against `kMaxStaticGpuFlameInstances`.
  EXPECT_TRUE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(2));
  static constexpr std::array<ImGui_ImplWGPU_FlameInstance, 2> kA{};
  static constexpr std::array<ImGui_ImplWGPU_FlameInstance, 3> kB{};
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kB.data(), kB.size()),
            2u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kB.data(), kB.size()),
            5u);
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 8u);

  // Verify AddFlameBatch records callbacks in headless mode for both static and
  // dynamic batches.
  ImDrawList draw_list(ImGui::GetDrawListSharedData());
  draw_list._ResetForNewFrame();
  draw_list.PushClipRectFullScreen();
  const ImGui_ImplWGPU_FlameBatchParams static_params{
      .first_instance = 2, .instance_count = 3, .is_dynamic = false};
  ImGui_ImplWGPU_AddFlameBatch(&draw_list, static_params);

  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 2u);
  const ImGui_ImplWGPU_FlameBatchParams dynamic_params{
      .first_instance = 0, .instance_count = 2, .is_dynamic = true};
  ImGui_ImplWGPU_AddFlameBatch(&draw_list, dynamic_params);

  const auto count_callbacks = [&draw_list]() {
    return absl::c_count_if(draw_list.CmdBuffer, [](const ImDrawCmd& cmd) {
      return cmd.UserCallback != nullptr;
    });
  };
  EXPECT_EQ(count_callbacks(), 2);

  // Null/zero-count guards, overflow cap rejection, AllocateStaticFlameBuffer
  // cap clamping/reset, and out-of-range AddFlameBatch rejection in headless
  // mode.
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(nullptr, 1), UINT32_MAX);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), 0),
            UINT32_MAX);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(nullptr, 1), UINT32_MAX);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), 0),
            UINT32_MAX);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), 20000000u),
            UINT32_MAX);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), 20000000u),
            UINT32_MAX);
  static constexpr std::array<ImGui_ImplWGPU_FlameBatchParams, 3>
      kInvalidBatches = {{
          {.first_instance = 100, .instance_count = 1},
          {.first_instance = 0, .instance_count = 3, .is_dynamic = true},
          {.first_instance = 0, .instance_count = 0},
      }};
  for (const ImGui_ImplWGPU_FlameBatchParams& params : kInvalidBatches) {
    ImGui_ImplWGPU_AddFlameBatch(&draw_list, params);
  }
  ImGui_ImplWGPU_AddFlameBatch(nullptr, static_params);
  EXPECT_EQ(count_callbacks(), 2);

  // Exact static and dynamic boundary checks: allocating 0 or oversized
  // capacity resets count, filling to exact cap succeeds, and +1 returns
  // UINT32_MAX.
  EXPECT_TRUE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(20000000u));
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(
                kA.data(), kMaxStaticGpuFlameInstances),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(),
            kMaxStaticGpuFlameInstances);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), 1u),
            UINT32_MAX);
  EXPECT_TRUE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(0u));
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  // Re-allocating the static buffer while non-empty must reset the count.
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_TRUE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(4));
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), kA.size()),
            0u);

  ImGui_ImplWGPU_ResetDynamicFlameInstances();
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(
                kA.data(), kMaxDynamicGpuFlameInstances),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), 1u),
            UINT32_MAX);
  ImGui_ImplWGPU_ResetDynamicFlameInstances();
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 0u);

  // Re-enabling headless mode directly while non-empty must reset both static
  // and dynamic counts and reject stale batch ranges.
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_GT(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), kA.size());
  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(true);
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 0u);
  ImGui_ImplWGPU_AddFlameBatch(&draw_list, static_params);
  EXPECT_EQ(count_callbacks(), 2);

  // Disabling headless mode must clear both static and dynamic counts.
  EXPECT_EQ(ImGui_ImplWGPU_AppendStaticFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kA.data(), kA.size()),
            0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), kA.size());
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), kA.size());

  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(false);
  EXPECT_FALSE(ImGui_ImplWGPU_IsFlameBatchingAvailable());
  EXPECT_FALSE(ImGui_ImplWGPU_AllocateStaticFlameBuffer(2));
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 0u);
  ImGui_ImplWGPU_AddFlameBatch(&draw_list, static_params);
  EXPECT_EQ(count_callbacks(), 2);

  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(true);
  EXPECT_EQ(ImGui_ImplWGPU_GetStaticFlameInstanceCount(), 0u);
  EXPECT_EQ(ImGui_ImplWGPU_GetDynamicFlameInstanceCount(), 0u);
  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(false);
}

TEST_F(ApplicationTest, SaveExpandedStatesKeepsStatesSavedByAnotherTab) {
  Application& app = Application::Instance();
  app.Shutdown();
  const ExpandedStateKey tpu{{kProcessNestingLevel, "TPU:0", ""},
                             /*is_async=*/false};
  const ExpandedStateKey cpu{{kProcessNestingLevel, "CPU", ""},
                             /*is_async=*/false};
  EXPECT_THAT(app.LoadExpandedStatesFromLocalStorage().ToMap(), IsEmpty());

  app.SaveExpandedStatesToLocalStorage({{tpu, false}});
  // Another browser tab saves the state of the "CPU" process meanwhile.
  EM_ASM({
    const key = 'xprof_trace_viewer_expanded_states';
    window.localStorage.setItem(
        key, window.localStorage.getItem(key) + '1\t0\t1\tCPU\t\n');
  });
  app.SaveExpandedStatesToLocalStorage({{tpu, true}});

  EXPECT_THAT(app.LoadExpandedStatesFromLocalStorage().ToMap(),
              UnorderedElementsAre(Pair(tpu, true), Pair(cpu, true)));
}

TEST_F(ApplicationTest, SaveExpandedStatesReplacesMalformedSavedStates) {
  Application& app = Application::Instance();
  app.Shutdown();
  const ExpandedStateKey tpu{{kProcessNestingLevel, "TPU:0", ""},
                             /*is_async=*/false};
  EM_ASM({
    window.localStorage.setItem('xprof_trace_viewer_expanded_states',
                                'malformed');
  });
  EXPECT_THAT(app.LoadExpandedStatesFromLocalStorage().ToMap(), IsEmpty());

  app.SaveExpandedStatesToLocalStorage({{tpu, false}});

  EXPECT_THAT(app.LoadExpandedStatesFromLocalStorage().ToMap(),
              UnorderedElementsAre(Pair(tpu, false)));
}

TEST_F(ApplicationTest,
       OpCategoryMethodsSafeWhenUninitializedAndFlameInstanceStays20Bytes) {
  static_assert(sizeof(ImGui_ImplWGPU_FlameInstance) == 20,
                "FlameInstance must stay 20 bytes");
  Application& app = Application::Instance();
  app.Shutdown();

  EXPECT_FALSE(app.IsInitialized());
  const emscripten::val set_enabled =
      emscripten::val::module_property("SetOpCategoryColoringEnabled");
  const emscripten::val set_categories =
      emscripten::val::module_property("SetOpNameCategories");
  const emscripten::val get_legend_colors =
      emscripten::val::module_property("GetOpCategoryLegendColors");
  ASSERT_FALSE(set_enabled.isUndefined());
  ASSERT_FALSE(set_categories.isUndefined());
  ASSERT_FALSE(get_legend_colors.isUndefined());

  // Safe while uninitialized, including non-array and length-mismatch inputs.
  set_enabled(true);
  set_categories(emscripten::val::null(), emscripten::val::array());
  emscripten::val names = emscripten::val::array();
  names.call<void>("push", std::string("fusion.1"));
  emscripten::val empty_ids = emscripten::val::array();
  set_categories(names, empty_ids);
  emscripten::val ids = emscripten::val::array();
  ids.call<void>("push", static_cast<int>(OpCategory::kCollectives));
  set_categories(names, ids);

  EXPECT_TRUE(app.GetPalette().FromPreset("Default").ok());
  EXPECT_THAT(emscripten::vecFromJSArray<std::string>(get_legend_colors()),
              ElementsAre("#88b8ee", "#b985ec", "#96e6ae", "#f48372",
                          "#b0b5ba"));
  EXPECT_TRUE(app.GetPalette().FromPreset("Dracula").ok());
  EXPECT_THAT(emscripten::vecFromJSArray<std::string>(get_legend_colors()),
              ElementsAre("#1d4c80", "#7b4aa9", "#287246", "#8a251b",
                          "#4c5056"));

  ImGui::CreateContext();
  ImGui_ImplWGPU_SetHeadlessFlameBatchMode(true);
  static constexpr std::array<ImGui_ImplWGPU_FlameInstance, 1> kOne{};
  EXPECT_EQ(ImGui_ImplWGPU_AppendDynamicFlameInstances(kOne.data(), 1), 0u);
  ImDrawList draw_list(ImGui::GetDrawListSharedData());
  draw_list._ResetForNewFrame();
  draw_list.PushClipRectFullScreen();
  ImGui_ImplWGPU_AddFlameBatch(
      &draw_list,
      ImGui_ImplWGPU_FlameBatchParams{
          .first_instance = 0,
          .instance_count = 1,
          .edge_darken_factor = kLightOpCategoryEdgeDarkenFactor,
          .is_dynamic = true,
      });
  EXPECT_EQ(absl::c_count_if(draw_list.CmdBuffer,
                             [](const ImDrawCmd& cmd) {
                               return cmd.UserCallback != nullptr;
                             }),
            1);
}

TEST_F(ApplicationTest, SetOpNameCategoriesValidatesElementTypesAndLengthCap) {
  Application& app = Application::Instance();
  ASSERT_TRUE(app.GetPalette().FromPreset("Default").ok());
  auto timeline = std::make_unique<Timeline>(app.GetPalette());
  FlameChartTimelineData data;
  data.groups = {
      Group{
          .name = std::string(kXlaOps),
          .start_level = 0,
          .nesting_level = kThreadNestingLevel,
          .expanded = true,
          .level_count = 1,
          .pid = 0,
      },
  };
  data.level_offsets = {0, 5};
  data.level_event_indices = {0, 1, 2, 3, 4};
  data.entry_names = {"all-reduce.1", "out-of-range.1", "nan.1", "fractional.1",
                      "mistyped-id.1"};
  data.entry_start_times = {0.0, 10.0, 20.0, 30.0, 40.0};
  data.entry_total_times = {5.0, 5.0, 5.0, 5.0, 5.0};
  data.entry_levels = {0, 0, 0, 0, 0};
  timeline->SetTimelineData(std::move(data));
  timeline->SetOpCategoryColoringEnabled(true);
  app.set_timeline_for_test(std::move(timeline));

  const emscripten::val set_categories =
      emscripten::val::module_property("SetOpNameCategories");
  ASSERT_FALSE(set_categories.isUndefined());

  // Valid entries alongside mistyped, null, undefined, non-finite, fractional,
  // and sparse array entries must not throw BindingError.
  emscripten::val names = emscripten::val::array();
  emscripten::val ids = emscripten::val::array();
  auto append_entry = [&](const emscripten::val& name,
                          const emscripten::val& id) {
    names.call<void>("push", name);
    ids.call<void>("push", id);
  };
  append_entry(emscripten::val("all-reduce.1"), emscripten::val(1));
  append_entry(emscripten::val("out-of-range.1"), emscripten::val(999));
  append_entry(emscripten::val("nan.1"),
               emscripten::val(std::numeric_limits<double>::quiet_NaN()));
  append_entry(emscripten::val("fractional.1"), emscripten::val(1.5));
  append_entry(emscripten::val("mistyped-id.1"), emscripten::val("1"));
  append_entry(emscripten::val::null(), emscripten::val(1));
  append_entry(emscripten::val::undefined(), emscripten::val(1));
  append_entry(emscripten::val(123), emscripten::val(1));
  names.set("length", 10);
  ids.set("length", 10);
  set_categories(names, ids);

  const ColorPalette& palette = app.GetPalette();
  const Group& xla_group = app.timeline().timeline_data().groups[0];
  EXPECT_TRUE(app.timeline().IsOpCategoryColoringActive());
  EXPECT_EQ(
      app.timeline().event_color_for_test(&xla_group, 0),
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1"));
  EXPECT_EQ(app.timeline().event_color_for_test(&xla_group, 1),
            palette.GetOpCategoryColor(OpCategory::kOther, "out-of-range.1"));
  EXPECT_EQ(app.timeline().event_color_for_test(&xla_group, 2),
            palette.GetOpCategoryColor(OpCategory::kOther, "nan.1"));
  EXPECT_EQ(app.timeline().event_color_for_test(&xla_group, 3),
            palette.GetOpCategoryColor(OpCategory::kOther, "fractional.1"));
  EXPECT_EQ(app.timeline().event_color_for_test(&xla_group, 4),
            palette.GetOpCategoryColor(OpCategory::kOther, "mistyped-id.1"));

  // Oversized sparse arrays exceeding kMaxOpNameCategories must be rejected
  // before reserving memory and must keep the previous mapping intact.
  const emscripten::val array_ctor = emscripten::val::global("Array");
  set_categories(array_ctor.new_(1000001), array_ctor.new_(1000001));
  EXPECT_TRUE(app.timeline().IsOpCategoryColoringActive());
  EXPECT_EQ(
      app.timeline().event_color_for_test(&xla_group, 0),
      palette.GetOpCategoryColor(OpCategory::kCollectives, "all-reduce.1"));

  // Arrays containing only invalid element types yield an empty mapping.
  emscripten::val invalid_names = emscripten::val::array();
  emscripten::val invalid_ids = emscripten::val::array();
  invalid_names.call<void>("push", emscripten::val::null());
  invalid_ids.call<void>("push", emscripten::val(1));
  invalid_names.call<void>("push", emscripten::val(42));
  invalid_ids.call<void>("push", emscripten::val(2));
  invalid_names.call<void>("push", emscripten::val("bad-id"));
  invalid_ids.call<void>("push", emscripten::val("not-a-number"));
  set_categories(invalid_names, invalid_ids);
  EXPECT_FALSE(app.timeline().IsOpCategoryColoringActive());
}

}  // namespace
}  // namespace traceviewer
