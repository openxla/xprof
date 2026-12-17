#include "frontend/app/components/trace_viewer_v2/application.h"

#include <emscripten/bind.h>
#include <emscripten/em_asm.h>
#include <emscripten/emscripten.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/string_view.h"
#include "imgui.h"
#include "frontend/app/components/trace_viewer_v2/color/colors.h"
#include "frontend/app/components/trace_viewer_v2/imgui_webgpu_backend.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

using ::testing::IsEmpty;
using ::testing::Pair;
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

}  // namespace
}  // namespace traceviewer
