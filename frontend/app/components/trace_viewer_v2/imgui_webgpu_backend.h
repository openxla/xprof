#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_IMGUI_WEBGPU_BACKEND_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_IMGUI_WEBGPU_BACKEND_H_
#include <cstddef>
#include <cstdint>

#include "imgui.h"
#include "webgpu/webgpu_cpp.h"

struct ImGui_ImplWGPU_InitInfo {
  wgpu::Device device;
  int num_frames_in_flight = 3;
  wgpu::TextureFormat target_format = wgpu::TextureFormat::Undefined;
  wgpu::TextureFormat depth_stencil_format = wgpu::TextureFormat::Undefined;
  wgpu::MultisampleState multisample_state{};

  ImGui_ImplWGPU_InitInfo() {
    multisample_state.count = 1;
    multisample_state.mask = 0xFFFFFFFF;
    multisample_state.alphaToCoverageEnabled = false;
  }
};

// Per-instance data for a GPU-instanced flame rectangle. Start and end times
// are each split into a float32 hi/lo pair (hi = float(t), lo = float(t - hi))
// so the vertex shader can position both edges with roughly twice the
// precision of a single float32, even at large timestamp offsets and deep zoom.
struct ImGui_ImplWGPU_FlameInstance {
  float start_hi = 0.0f;
  float start_lo = 0.0f;
  float end_hi = 0.0f;
  float end_lo = 0.0f;
  uint32_t color = 0;
};

struct ImGui_ImplWGPU_FlameBatchParams {
  uint32_t first_instance = 0;
  uint32_t instance_count = 0;
  double visible_start_us = 0.0;
  float px_per_us = 0.0f;
  float screen_x_offset = 0.0f;
  float timeline_width = 0.0f;
  float y_top = 0.0f;
  float y_bottom = 0.0f;
  float min_width_px = 1.0f;
  float padding_right_px = 0.5f;
  float alpha_multiplier = 1.0f;
  // When > 0, darkens the rightmost 1px of slices at least 4px wide by this
  // RGB scale factor; 0 disables the hairline (used for MIP tiles and default
  // name-hash coloring).
  float edge_darken_factor = 0.0f;
  bool is_dynamic = false;
};

IMGUI_IMPL_API bool ImGui_ImplWGPU_Init(
    const ImGui_ImplWGPU_InitInfo* init_info);
IMGUI_IMPL_API void ImGui_ImplWGPU_Shutdown();
IMGUI_IMPL_API void ImGui_ImplWGPU_NewFrame();
IMGUI_IMPL_API void ImGui_ImplWGPU_RenderDrawData(
    ImDrawData* draw_data, wgpu::RenderPassEncoder pass_encoder);

IMGUI_IMPL_API void ImGui_ImplWGPU_InvalidateDeviceObjects();
IMGUI_IMPL_API bool ImGui_ImplWGPU_CreateDeviceObjects();

IMGUI_IMPL_API void ImGui_ImplWGPU_UpdateTexture(ImTextureData* tex);
IMGUI_IMPL_API void ImGui_ImplWGPU_DestroyTexture(ImTextureData* tex);

// Returns true when GPU flame batching is available (a live WebGPU device is
// initialized or headless flame batch mode is enabled), regardless of whether a
// static flame instance buffer is currently allocated.
IMGUI_IMPL_API bool ImGui_ImplWGPU_IsFlameBatchingAvailable();
// Enables or disables headless flame batch mode for tests without a WebGPU
// device, resetting tracked static/dynamic counts and pending batches.
IMGUI_IMPL_API void ImGui_ImplWGPU_SetHeadlessFlameBatchMode(bool enabled);
// Resets the static flame instance count to 0 and ensures capacity for at least
// `capacity_instances` (clamped to the static cap). Passing 0 releases the
// existing static GPU buffer and sets its capacity to 0. Returns true when the
// backend is available and the requested buffer state succeeded (always true in
// headless mode), or false if no device is initialized or buffer allocation
// fails.
IMGUI_IMPL_API bool ImGui_ImplWGPU_AllocateStaticFlameBuffer(
    uint32_t capacity_instances);
// Appends `count` instances to the static flame buffer, growing and copying
// prior GPU contents if needed. Returns the starting instance offset, or
// `UINT32_MAX` on invalid input, missing device, allocation failure, or cap
// overflow.
IMGUI_IMPL_API uint32_t ImGui_ImplWGPU_AppendStaticFlameInstances(
    const ImGui_ImplWGPU_FlameInstance* instances, uint32_t count);
// Appends `count` instances to the per-frame linear dynamic scratch buffer.
// Call `ImGui_ImplWGPU_ResetDynamicFlameInstances()` at the start of each frame
// before appending. Returns the starting instance offset, or `UINT32_MAX` on
// invalid input, missing device, or dynamic cap overflow.
IMGUI_IMPL_API uint32_t ImGui_ImplWGPU_AppendDynamicFlameInstances(
    const ImGui_ImplWGPU_FlameInstance* instances, size_t count);
// Resets the per-frame dynamic flame instance count to 0; must be invoked once
// per frame before appending dynamic flame instances.
IMGUI_IMPL_API void ImGui_ImplWGPU_ResetDynamicFlameInstances();
// Returns the number of instances currently recorded in the static buffer.
IMGUI_IMPL_API size_t ImGui_ImplWGPU_GetStaticFlameInstanceCount();
// Returns the number of instances recorded in the dynamic buffer this frame.
IMGUI_IMPL_API size_t ImGui_ImplWGPU_GetDynamicFlameInstanceCount();
// Enqueues a static or dynamic flame draw callback on `draw_list`; ignores null
// `draw_list`, zero `instance_count`, missing backend state, or out-of-range
// instance spans.
IMGUI_IMPL_API void ImGui_ImplWGPU_AddFlameBatch(
    ImDrawList* draw_list, const ImGui_ImplWGPU_FlameBatchParams& params);

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_IMGUI_WEBGPU_BACKEND_H_
