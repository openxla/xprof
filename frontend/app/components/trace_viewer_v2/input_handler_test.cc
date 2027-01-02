#include "frontend/app/components/trace_viewer_v2/input_handler.h"

#include <emscripten/em_js.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "imgui.h"

namespace traceviewer {
namespace {

// The geometry of the test canvas, in CSS pixels from the top-left of the
// viewport.
constexpr int kTestCanvasWidth = 300;
constexpr int kTestCanvasHeight = 150;

// Creates the #canvas element at the top-left of the viewport, kTestCanvasWidth
// by kTestCanvasHeight CSS pixels.
EM_JS(void, CreateTestCanvas, (int width, int height), {
  let canvas = document.getElementById('canvas');
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.id = 'canvas';
    document.body.appendChild(canvas);
  }
  canvas.style.position = 'fixed';
  canvas.style.left = '0px';
  canvas.style.top = '0px';
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
});

EM_JS(void, RemoveTestCanvas, (), {
  const canvas = document.getElementById('canvas');
  if (canvas) canvas.remove();
});

// Covers the test canvas with an element that receives pointer events, like an
// open menu or dialog would.
EM_JS(void, CoverTestCanvas, (int width, int height), {
  let overlay = document.getElementById('test-canvas-overlay');
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'test-canvas-overlay';
    document.body.appendChild(overlay);
  }
  overlay.style.position = 'fixed';
  overlay.style.left = '0px';
  overlay.style.top = '0px';
  overlay.style.width = width + 'px';
  overlay.style.height = height + 'px';
  overlay.style.zIndex = '1000';
});

EM_JS(void, UncoverTestCanvas, (), {
  const overlay = document.getElementById('test-canvas-overlay');
  if (overlay) overlay.remove();
});

EM_JS(void, DispatchBrowserWheelEvent,
      (double dx, double dy, bool ctrl, bool shift, bool meta), {
        const el = document.getElementById('canvas');
        const event = new WheelEvent('wheel', {
          deltaX : dx,
          deltaY : dy,
          ctrlKey : ctrl,
          shiftKey : shift,
          metaKey : meta,
          bubbles : true,
          cancelable : true
        });
        el.dispatchEvent(event);
      });

class InputHandlerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1024, 768);
    // Build font atlas to avoid assertion in NewFrame
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
  }

  void TearDown() override {
    SetCanvasUndoRedoEnabled(true);
    ImGui::DestroyContext();
  }

  // Runs one ImGui frame, so that queued input events are applied.
  void RunFrame() {
    ImGui::GetIO().DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ImGui::EndFrame();
  }

  // Moves the pointer over the canvas to (x, y) and applies it.
  void MovePointer(int x, int y) {
    EmscriptenMouseEvent move = {};
    move.targetX = x;
    move.targetY = y;
    HandleMouseMove(0, &move, nullptr);
    RunFrame();
  }

  // Presses the left button at (x, y) and applies it.
  void PressLeftButton(int x, int y) {
    EmscriptenMouseEvent down = {};
    down.button = 0;
    down.buttons = 1;
    down.targetX = x;
    down.targetY = y;
    HandleMouseDown(0, &down, nullptr);
    RunFrame();
  }

  // Returns a window-level mouseup of DOM button `button` at the CSS client
  // point (`client_x`, `client_y`), with `buttons` still held afterwards.
  static EmscriptenMouseEvent MouseUpAt(int client_x, int client_y,
                                        uint16_t button = 0,
                                        uint16_t buttons = 0) {
    EmscriptenMouseEvent up = {};
    up.button = button;
    up.buttons = buttons;
    up.clientX = client_x;
    up.clientY = client_y;
    return up;
  }
};

// Tests that need a #canvas element in the page, with a known geometry.
class InputHandlerCanvasTest : public InputHandlerTest {
 protected:
  void SetUp() override {
    InputHandlerTest::SetUp();
    CreateTestCanvas(kTestCanvasWidth, kTestCanvasHeight);
  }

  void TearDown() override {
    UncoverTestCanvas();
    RemoveTestCanvas();
    InputHandlerTest::TearDown();
  }
};

TEST_F(InputHandlerTest, HandleWheelUpdatesModifiersAndDeltas) {
  ImGuiIO& io = ImGui::GetIO();
  EmscriptenWheelEvent event;
  memset(&event, 0, sizeof(event));
  event.mouse.ctrlKey = true;
  event.mouse.shiftKey = false;
  event.mouse.metaKey = true;
  event.deltaX = 100.0;
  event.deltaY = -200.0;

  HandleWheel(0, &event, nullptr);

  // Prepare for NewFrame to process queued events
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();

  EXPECT_TRUE(io.KeyCtrl);
  EXPECT_FALSE(io.KeyShift);
  EXPECT_TRUE(io.KeySuper);

  // Expect negated and doubled values
  EXPECT_FLOAT_EQ(io.MouseWheelH, 100.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, -200.0f);
}

TEST_F(InputHandlerTest, HandleKeyDownUpdatesModifiers) {
  ImGuiIO& io = ImGui::GetIO();
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.ctrlKey = false;
  event.shiftKey = true;
  event.altKey = false;
  event.metaKey = true;

  HandleKeyDown(0, &event, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();

  EXPECT_FALSE(io.KeyCtrl);
  EXPECT_TRUE(io.KeyShift);
  EXPECT_FALSE(io.KeyAlt);
  EXPECT_TRUE(io.KeySuper);
}

TEST_F(InputHandlerTest, HandleKeyDownTranslatesShortcutKeys) {
  ImGuiIO& io = ImGui::GetIO();

  struct TestCase {
    const char* code;
    ImGuiKey expected_key;
  };

  const TestCase test_cases[] = {
      {"KeyA", ImGuiKey_A},
      {"KeyB", ImGuiKey_B},
      {"KeyD", ImGuiKey_D},
      {"KeyE", ImGuiKey_E},
      {"KeyS", ImGuiKey_S},
      {"KeyW", ImGuiKey_W},
      {"Comma", ImGuiKey_Comma},
      {"KeyO", ImGuiKey_O},
      {"KeyG", ImGuiKey_G},
      {"KeyF", ImGuiKey_F},
      {"KeyM", ImGuiKey_M},
      {"ArrowDown", ImGuiKey_DownArrow},
      {"ArrowLeft", ImGuiKey_LeftArrow},
      {"ArrowRight", ImGuiKey_RightArrow},
      {"ArrowUp", ImGuiKey_UpArrow},
      {"Digit0", ImGuiKey_0},
      {"Digit1", ImGuiKey_1},
      {"Digit2", ImGuiKey_2},
      {"Digit3", ImGuiKey_3},
      {"Digit4", ImGuiKey_4},
      {"Escape", ImGuiKey_Escape},
      {"Tab", ImGuiKey_Tab},
  };

  for (const auto& tc : test_cases) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    strncpy(event.code, tc.code, sizeof(event.code) - 1);

    HandleKeyDown(0, &event, nullptr);

    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();

    EXPECT_TRUE(ImGui::IsKeyDown(tc.expected_key))
        << "Failed for code: " << tc.code;

    // Reset key state for next iteration
    ImGui::GetIO().AddKeyEvent(tc.expected_key, false);
    ImGui::EndFrame();
  }
}

TEST_F(InputHandlerTest, HandleKeyDownSlashReturnsFalse) {
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  strncpy(event.code, "Slash", sizeof(event.code) - 1);

  EXPECT_FALSE(HandleKeyDown(0, &event, nullptr));
}

TEST_F(InputHandlerTest, HandleKeyDownSemicolonReturnsFalse) {
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  strncpy(event.code, "Semicolon", sizeof(event.code) - 1);

  EXPECT_FALSE(HandleKeyDown(0, &event, nullptr));
}

TEST_F(InputHandlerTest, HandleKeyDownReturnsFalseWhenModifierKeysArePressed) {
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.metaKey = true;
  strncpy(event.code, "KeyR", sizeof(event.code) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);

  EXPECT_FALSE(handled);
}

TEST_F(InputHandlerTest, HandleKeyDownKeepsAltArrowKeysFromBrowser) {
  ASSERT_FALSE(ImGui::GetIO().WantCaptureKeyboard);
  for (const char* code : {"ArrowLeft", "ArrowRight"}) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    event.altKey = true;
    strncpy(event.code, code, sizeof(event.code) - 1);

    EXPECT_TRUE(HandleKeyDown(0, &event, nullptr))
        << "Failed for code: " << code;
  }
}

TEST_F(InputHandlerTest, HandleKeyDownLeavesOtherAltKeysToBrowser) {
  ASSERT_FALSE(ImGui::GetIO().WantCaptureKeyboard);
  for (const char* code : {"ArrowUp", "ArrowDown", "KeyD"}) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    event.altKey = true;
    strncpy(event.code, code, sizeof(event.code) - 1);

    EXPECT_FALSE(HandleKeyDown(0, &event, nullptr))
        << "Failed for code: " << code;
  }
}

TEST_F(InputHandlerTest, HandleKeyDownLeavesArrowKeysWithoutAltToBrowser) {
  ASSERT_FALSE(ImGui::GetIO().WantCaptureKeyboard);
  for (const char* code : {"ArrowLeft", "ArrowRight"}) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    strncpy(event.code, code, sizeof(event.code) - 1);

    EXPECT_FALSE(HandleKeyDown(0, &event, nullptr))
        << "Failed for code: " << code;
  }
}
EM_JS(void, SetDOMSelectionForTest, (const char* selectedText), {
  const range = document.createRange();
  let span = document.getElementById('test-selection-span');
  if (!span) {
    span = document.createElement('span');
    span.id = 'test-selection-span';
    document.body.appendChild(span);
  }
  span.textContent = UTF8ToString(selectedText);
  range.selectNodeContents(span);
  const selection = window.getSelection();
  if (selection) {
    selection.removeAllRanges();
    selection.addRange(range);
  }
});

EM_JS(void, ClearDOMSelectionForTest, (), {
  const selection = window.getSelection();
  if (selection) selection.removeAllRanges();
  const span = document.getElementById('test-selection-span');
  if (span) span.remove();
});

TEST_F(InputHandlerTest, HandleKeyDownReturnsFalseWhenDOMTextIsSelected) {
  SetDOMSelectionForTest("sample selected text");

  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  strncpy(event.code, "KeyA", sizeof(event.code) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);

  ClearDOMSelectionForTest();

  EXPECT_FALSE(handled);
}

TEST_F(InputHandlerTest, HandleKeyDownLeavesAltShiftArrowKeysToBrowser) {
  ASSERT_FALSE(ImGui::GetIO().WantCaptureKeyboard);
  for (const char* code : {"ArrowLeft", "ArrowRight"}) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    event.altKey = true;
    event.shiftKey = true;
    strncpy(event.code, code, sizeof(event.code) - 1);

    EXPECT_FALSE(HandleKeyDown(0, &event, nullptr))
        << "Failed for code: " << code;
  }
}

EM_JS(void, FocusShadowInputForTest, (), {
  let host = document.getElementById('test-shadow-input-host');
  if (!host) {
    host = document.createElement('div');
    host.id = 'test-shadow-input-host';
    const shadow = host.attachShadow({mode: 'open'});
    const input = document.createElement('input');
    shadow.appendChild(input);
    document.body.appendChild(host);
  }
  host.shadowRoot.querySelector('input').focus();
});

EM_JS(void, ClearShadowInputForTest, (), {
  const host = document.getElementById('test-shadow-input-host');
  if (host) host.remove();
});

TEST_F(InputHandlerTest,
       HandleKeyDownLeavesAltArrowKeysToBrowserInShadowInput) {
  FocusShadowInputForTest();

  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.altKey = true;
  strncpy(event.code, "ArrowLeft", sizeof(event.code) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);
  ClearShadowInputForTest();

  EXPECT_FALSE(handled);
}

EM_JS(void, SetOpenCdkModalForTest, (int open), {
  let overlay = document.getElementById('test-cdk-overlay');
  if (open) {
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.id = 'test-cdk-overlay';
      overlay.className = 'cdk-overlay-container';
      const dialog = document.createElement('div');
      dialog.setAttribute('role', 'dialog');
      overlay.appendChild(dialog);
      document.body.appendChild(overlay);
    }
  } else if (overlay) {
    overlay.remove();
  }
});

TEST_F(InputHandlerTest,
       HandleKeyDownLeavesAltArrowKeysToBrowserWhenModalDialogOpen) {
  SetOpenCdkModalForTest(1);

  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.altKey = true;
  strncpy(event.code, "ArrowLeft", sizeof(event.code) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);
  SetOpenCdkModalForTest(0);

  EXPECT_FALSE(handled);
}

TEST_F(InputHandlerTest,
       HandleKeyUpReleasesKeyWithoutCapturingWhenModalDialogOpen) {
  ImGuiIO& io = ImGui::GetIO();
  io.AddKeyEvent(ImGuiKey_A, true);
  RunFrame();
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_A));
  io.WantCaptureKeyboard = true;
  ASSERT_TRUE(io.WantCaptureKeyboard);

  SetOpenCdkModalForTest(1);
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  strncpy(event.code, "KeyA", sizeof(event.code) - 1);
  EM_BOOL handled = HandleKeyUp(0, &event, nullptr);
  SetOpenCdkModalForTest(0);

  EXPECT_FALSE(handled);
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_A));
}

TEST_F(InputHandlerTest,
       HandleKeyDownLeavesAltArrowKeysToBrowserWhenDOMTextIsSelected) {
  SetDOMSelectionForTest("sample selected text");

  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.altKey = true;
  strncpy(event.code, "ArrowLeft", sizeof(event.code) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);

  ClearDOMSelectionForTest();

  EXPECT_FALSE(handled);
}

TEST_F(InputHandlerTest,
       HandleMouseLeaveInvalidatesPositionOnlyWhenNoButtonHeld) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(120, 80);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  ASSERT_FLOAT_EQ(io.MousePos.x, 120.0f);
  ImGui::EndFrame();

  // Leaving while a button is held (active drag) keeps the pointer position.
  EmscriptenMouseEvent drag_leave = {};
  drag_leave.buttons = 1;
  EXPECT_FALSE(HandleMouseLeave(0, &drag_leave, nullptr));
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MousePos.x, 120.0f);
  ImGui::EndFrame();

  // Leaving with no buttons held invalidates the stale hover position.
  EmscriptenMouseEvent idle_leave = {};
  idle_leave.buttons = 0;
  EXPECT_FALSE(HandleMouseLeave(0, &idle_leave, nullptr));
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsMousePosValid());
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest,
       HandleMouseLeaveReconcilesMissedButtonReleaseWhenNoButtonHeld) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(120, 80);
  PressLeftButton(120, 80);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ASSERT_FLOAT_EQ(io.MousePos.x, 120.0f);
  ImGui::EndFrame();

  // Leaving while the button is still held keeps both position and button down.
  EmscriptenMouseEvent drag_leave = {};
  drag_leave.buttons = 1;
  EXPECT_FALSE(HandleMouseLeave(0, &drag_leave, nullptr));
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FLOAT_EQ(io.MousePos.x, 120.0f);
  ImGui::EndFrame();

  // Leaving with buttons == 0 after a missed mouseup invalidates the pointer
  // position and releases the button cleanly without a MouseDelta jump.
  EmscriptenMouseEvent released_leave = {};
  released_leave.buttons = 0;
  EXPECT_FALSE(HandleMouseLeave(0, &released_leave, nullptr));
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  EXPECT_FLOAT_EQ(io.MouseDelta.x, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseDelta.y, 0.0f);
  ImGui::EndFrame();
}

// clang-format off
EM_JS(int, IsMacPlatformForTest, (), {
  const platform =
      (navigator.userAgentData && navigator.userAgentData.platform) ||
      navigator.platform || navigator.userAgent || "";
  return /mac|iphone|ipad|ipod/i.test(platform) ? 1 : 0;
});
// clang-format on

TEST_F(InputHandlerTest,
       HandleKeyDownKeepsCtrlAndCmdZFromBrowserAndTricklesRelease) {
  ImGuiIO& io = ImGui::GetIO();
  const bool is_mac = IsMacPlatformForTest() != 0;
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.ctrlKey = !is_mac;
  event.metaKey = is_mac;
  strncpy(event.code, "KeyZ", sizeof(event.code) - 1);
  strncpy(event.key, "z", sizeof(event.key) - 1);

  EXPECT_TRUE(HandleKeyDown(0, &event, nullptr));

  // Frame 1 sees Z pressed; Frame 2 drains the synthetic release so Z does
  // not stick if keyup is dropped.
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsKeyPressed(ImGuiKey_Z, /*repeat=*/false));
  ImGui::EndFrame();

  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_Z));
  ImGui::EndFrame();

  // Wrong-platform modifier and Ctrl+Cmd+Z are left to the browser.
  EmscriptenKeyboardEvent wrong_mod = event;
  wrong_mod.ctrlKey = is_mac;
  wrong_mod.metaKey = !is_mac;
  EXPECT_FALSE(HandleKeyDown(0, &wrong_mod, nullptr));

  EmscriptenKeyboardEvent both_mods = event;
  both_mods.ctrlKey = true;
  both_mods.metaKey = true;
  EXPECT_FALSE(HandleKeyDown(0, &both_mods, nullptr));
}

TEST_F(InputHandlerTest, HandleKeyDownMatchesLogicalKeyZForNonQwertyLayouts) {
  const bool is_mac = IsMacPlatformForTest() != 0;
  // On AZERTY, physical KeyZ sends logical 'w' (Ctrl+W closes tab).
  EmscriptenKeyboardEvent azerty_w;
  memset(&azerty_w, 0, sizeof(azerty_w));
  azerty_w.ctrlKey = !is_mac;
  azerty_w.metaKey = is_mac;
  strncpy(azerty_w.code, "KeyZ", sizeof(azerty_w.code) - 1);
  strncpy(azerty_w.key, "w", sizeof(azerty_w.key) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &azerty_w, nullptr));

  // Logical 'z' at physical KeyW (AZERTY) matches undo.
  EmscriptenKeyboardEvent azerty_z;
  memset(&azerty_z, 0, sizeof(azerty_z));
  azerty_z.ctrlKey = !is_mac;
  azerty_z.metaKey = is_mac;
  strncpy(azerty_z.code, "KeyW", sizeof(azerty_z.code) - 1);
  strncpy(azerty_z.key, "z", sizeof(azerty_z.key) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &azerty_z, nullptr));
  ImGui::GetIO().DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsKeyPressed(ImGuiKey_Z, /*repeat=*/false));
  ImGui::EndFrame();
  ImGui::NewFrame();
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleKeyDownQueuesRedoShortcutsAndReleasesNextFrame) {
  ImGuiIO& io = ImGui::GetIO();
  const bool is_mac = IsMacPlatformForTest() != 0;
  struct RedoCase {
    bool ctrl;
    bool meta;
    bool shift;
    const char* code;
    const char* key;
    ImGuiKey expected_key;
  };
  std::vector<RedoCase> cases = {
      {!is_mac, is_mac, true, "KeyZ", "Z", ImGuiKey_Z},
  };
  if (!is_mac) {
    cases.push_back({true, false, false, "KeyY", "y", ImGuiKey_Y});
  }
  for (const RedoCase& c : cases) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    event.ctrlKey = c.ctrl;
    event.metaKey = c.meta;
    event.shiftKey = c.shift;
    strncpy(event.code, c.code, sizeof(event.code) - 1);
    strncpy(event.key, c.key, sizeof(event.key) - 1);

    EXPECT_TRUE(HandleKeyDown(0, &event, nullptr));

    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    EXPECT_TRUE(ImGui::IsKeyPressed(c.expected_key, /*repeat=*/false));
    ImGui::EndFrame();

    ImGui::NewFrame();
    EXPECT_FALSE(ImGui::IsKeyDown(c.expected_key));
    ImGui::EndFrame();
  }
}

TEST_F(InputHandlerTest, HandleKeyDownLeavesInvalidRedoModifiersToBrowser) {
  const bool is_mac = IsMacPlatformForTest() != 0;
  struct RejectedCase {
    bool ctrl;
    bool meta;
    bool shift;
    bool alt;
    const char* code;
    const char* key;
  };
  const RejectedCase kCases[] = {
      // Alt+undo/redo combos.
      {!is_mac, is_mac, false, true, "KeyZ", "z"},
      {!is_mac, is_mac, true, true, "KeyZ", "Z"},
      {true, false, false, true, "KeyY", "y"},
      // Shift+Y is not redo.
      {true, false, true, false, "KeyY", "Y"},
      // Cmd+Y belongs to browser History on macOS and is ignored everywhere.
      {false, true, false, false, "KeyY", "y"},
      // Ctrl+Cmd together.
      {true, true, true, false, "KeyZ", "Z"},
      {true, true, false, false, "KeyY", "y"},
      // Non-QWERTY Dvorak: physical KeyY sends logical 'f' (Ctrl+F).
      {!is_mac, is_mac, false, false, "KeyY", "f"},
  };
  for (const RejectedCase& c : kCases) {
    EmscriptenKeyboardEvent event;
    memset(&event, 0, sizeof(event));
    event.ctrlKey = c.ctrl;
    event.metaKey = c.meta;
    event.shiftKey = c.shift;
    event.altKey = c.alt;
    strncpy(event.code, c.code, sizeof(event.code) - 1);
    strncpy(event.key, c.key, sizeof(event.key) - 1);

    EXPECT_FALSE(HandleKeyDown(0, &event, nullptr))
        << "code=" << c.code << " key=" << c.key;
  }
}

TEST_F(InputHandlerTest,
       HandleKeyDownLeavesUndoAndRedoToHostWhenCanvasUndoRedoDisabled) {
  SetCanvasUndoRedoEnabled(false);
  ImGuiIO& io = ImGui::GetIO();
  const bool is_mac = IsMacPlatformForTest() != 0;

  EmscriptenKeyboardEvent undo_event;
  memset(&undo_event, 0, sizeof(undo_event));
  undo_event.ctrlKey = !is_mac;
  undo_event.metaKey = is_mac;
  strncpy(undo_event.code, "KeyZ", sizeof(undo_event.code) - 1);
  strncpy(undo_event.key, "z", sizeof(undo_event.key) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &undo_event, nullptr));

  EmscriptenKeyboardEvent redo_shift_z;
  memset(&redo_shift_z, 0, sizeof(redo_shift_z));
  redo_shift_z.ctrlKey = !is_mac;
  redo_shift_z.metaKey = is_mac;
  redo_shift_z.shiftKey = true;
  strncpy(redo_shift_z.code, "KeyZ", sizeof(redo_shift_z.code) - 1);
  strncpy(redo_shift_z.key, "Z", sizeof(redo_shift_z.key) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &redo_shift_z, nullptr));

  EmscriptenKeyboardEvent redo_ctrl_y;
  memset(&redo_ctrl_y, 0, sizeof(redo_ctrl_y));
  redo_ctrl_y.ctrlKey = true;
  strncpy(redo_ctrl_y.code, "KeyY", sizeof(redo_ctrl_y.code) - 1);
  strncpy(redo_ctrl_y.key, "y", sizeof(redo_ctrl_y.key) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &redo_ctrl_y, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsKeyPressed(ImGuiKey_Z, /*repeat=*/false));
  EXPECT_FALSE(ImGui::IsKeyPressed(ImGuiKey_Y, /*repeat=*/false));
  ImGui::EndFrame();

  SetCanvasUndoRedoEnabled(true);
  EXPECT_TRUE(IsCanvasUndoRedoEnabled());
}

TEST_F(InputHandlerTest, HandleKeyDownIgnoresRepeatCtrlZ) {
  ImGuiIO& io = ImGui::GetIO();
  const bool is_mac = IsMacPlatformForTest() != 0;
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.ctrlKey = !is_mac;
  event.metaKey = is_mac;
  event.repeat = true;
  strncpy(event.code, "KeyZ", sizeof(event.code) - 1);
  strncpy(event.key, "z", sizeof(event.key) - 1);

  EXPECT_TRUE(HandleKeyDown(0, &event, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_Z));
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest,
       HandleKeyDownLeavesCtrlZToBrowserInShadowInputAndModalDialog) {
  const bool is_mac = IsMacPlatformForTest() != 0;
  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.ctrlKey = !is_mac;
  event.metaKey = is_mac;
  strncpy(event.code, "KeyZ", sizeof(event.code) - 1);
  strncpy(event.key, "z", sizeof(event.key) - 1);

  FocusShadowInputForTest();
  EXPECT_FALSE(HandleKeyDown(0, &event, nullptr));
  ClearShadowInputForTest();

  SetOpenCdkModalForTest(1);
  EXPECT_FALSE(HandleKeyDown(0, &event, nullptr));
  SetOpenCdkModalForTest(0);
}

EM_JS(void, SetOnboardingTourModalForTest, (int open, int closing), {
  let host = document.getElementById('test-onboarding-tour');
  if (open) {
    if (!host) {
      host = document.createElement('feature-onboarding-tour');
      host.id = 'test-onboarding-tour';
      const root = document.createElement('div');
      root.className = closing ? 'tour-root closing' : 'tour-root';
      const dialog = document.createElement('div');
      dialog.setAttribute('role', 'dialog');
      root.appendChild(dialog);
      host.appendChild(root);
      document.body.appendChild(host);
    } else {
      const root = host.querySelector('.tour-root');
      if (root) {
        root.className = closing ? 'tour-root closing' : 'tour-root';
      }
    }
  } else if (host) {
    host.remove();
  }
});

TEST_F(InputHandlerTest,
       HandleKeyDownAndKeyUpDeferToBrowserWhileOnboardingTourOpen) {
  const bool is_mac = IsMacPlatformForTest() != 0;
  EmscriptenKeyboardEvent shortcut_event;
  memset(&shortcut_event, 0, sizeof(shortcut_event));
  strncpy(shortcut_event.code, "KeyA", sizeof(shortcut_event.code) - 1);

  EmscriptenKeyboardEvent undo_event;
  memset(&undo_event, 0, sizeof(undo_event));
  undo_event.ctrlKey = !is_mac;
  undo_event.metaKey = is_mac;
  strncpy(undo_event.code, "KeyZ", sizeof(undo_event.code) - 1);
  strncpy(undo_event.key, "z", sizeof(undo_event.key) - 1);

  EmscriptenKeyboardEvent nav_event;
  memset(&nav_event, 0, sizeof(nav_event));
  nav_event.altKey = true;
  strncpy(nav_event.code, "ArrowLeft", sizeof(nav_event.code) - 1);

  // Hold KeyA down before opening the tour to verify HandleKeyUp still clears
  // ImGui key state without capturing.
  ImGuiIO& io = ImGui::GetIO();
  io.AddKeyEvent(ImGuiKey_A, true);
  RunFrame();
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_A));
  io.WantCaptureKeyboard = true;

  SetOnboardingTourModalForTest(/*open=*/1, /*closing=*/0);
  EXPECT_FALSE(HandleKeyUp(0, &shortcut_event, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_A));

  io.WantCaptureKeyboard = true;  // RunFrame() recomputed it.
  EXPECT_FALSE(HandleKeyDown(0, &shortcut_event, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_A));
  EXPECT_FALSE(HandleKeyDown(0, &undo_event, nullptr));
  EXPECT_FALSE(HandleKeyDown(0, &nav_event, nullptr));

  // Once `.closing` is added, the tour no longer blocks keyboard shortcuts.
  SetOnboardingTourModalForTest(/*open=*/1, /*closing=*/1);
  EXPECT_TRUE(HandleKeyDown(0, &undo_event, nullptr));
  EXPECT_TRUE(HandleKeyDown(0, &nav_event, nullptr));

  // Removing the tour element also restores normal keyboard capture.
  SetOnboardingTourModalForTest(/*open=*/0, /*closing=*/0);
  EXPECT_TRUE(HandleKeyDown(0, &undo_event, nullptr));
}

EM_JS(void, SetMinimapClusterPopoverForTest, (int open), {
  let el = document.getElementById('test-minimap-cluster-popover');
  if (open) {
    if (!el) {
      el = document.createElement('div');
      el.id = 'test-minimap-cluster-popover';
      el.className = 'minimap-cluster-popover';
      document.body.appendChild(el);
    }
  } else if (el) {
    el.remove();
  }
});

TEST_F(InputHandlerTest,
       HandleKeyDownDefersToBrowserWhileMinimapClusterPopoverOpen) {
  EmscriptenKeyboardEvent esc_event;
  memset(&esc_event, 0, sizeof(esc_event));
  strncpy(esc_event.code, "Escape", sizeof(esc_event.code) - 1);
  strncpy(esc_event.key, "Escape", sizeof(esc_event.key) - 1);

  EmscriptenKeyboardEvent tab_event;
  memset(&tab_event, 0, sizeof(tab_event));
  strncpy(tab_event.code, "Tab", sizeof(tab_event.code) - 1);
  strncpy(tab_event.key, "Tab", sizeof(tab_event.key) - 1);

  ImGuiIO& io = ImGui::GetIO();
  io.WantCaptureKeyboard = true;

  SetMinimapClusterPopoverForTest(/*open=*/1);
  EXPECT_FALSE(HandleKeyDown(0, &esc_event, nullptr));
  EXPECT_FALSE(HandleKeyDown(0, &tab_event, nullptr));

  SetMinimapClusterPopoverForTest(/*open=*/0);
}

TEST_F(InputHandlerTest,
       HandleKeyDownAllowsCtrlZWhenReadOnlyDOMTextIsSelected) {
  const bool is_mac = IsMacPlatformForTest() != 0;
  SetDOMSelectionForTest("sample selected text");

  EmscriptenKeyboardEvent event;
  memset(&event, 0, sizeof(event));
  event.ctrlKey = !is_mac;
  event.metaKey = is_mac;
  strncpy(event.code, "KeyZ", sizeof(event.code) - 1);
  strncpy(event.key, "z", sizeof(event.key) - 1);

  EM_BOOL handled = HandleKeyDown(0, &event, nullptr);
  ClearDOMSelectionForTest();

  EXPECT_TRUE(handled);
  ImGui::GetIO().DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  ImGui::EndFrame();
  ImGui::NewFrame();
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest,
       HandleMouseDownAndUpMapDomButtonsAndAllowDefaultOnMouseUp) {
  ImGuiIO& io = ImGui::GetIO();

  struct ButtonMappingCase {
    uint16_t dom_button;
    int expected_imgui_button;
  };
  constexpr ButtonMappingCase kCases[] = {
      {0, ImGuiMouseButton_Left},
      {1, ImGuiMouseButton_Middle},
      {2, ImGuiMouseButton_Right},
      {3, 3},
      {4, 4},
  };

  for (const ButtonMappingCase& tc : kCases) {
    io.WantCaptureMouse = true;
    EmscriptenMouseEvent down_event = {};
    down_event.button = tc.dom_button;
    EXPECT_TRUE(HandleMouseDown(0, &down_event, nullptr));

    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    EXPECT_TRUE(ImGui::IsMouseDown(tc.expected_imgui_button));
    ImGui::EndFrame();

    // Window-level mouseup must return EM_FALSE even when ImGui wants the mouse
    // so surrounding DOM elements retain default click/mouseup behavior.
    io.WantCaptureMouse = true;
    EmscriptenMouseEvent up_event = {};
    up_event.button = tc.dom_button;
    EXPECT_FALSE(HandleMouseUp(0, &up_event, nullptr));

    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    EXPECT_TRUE(ImGui::IsMouseReleased(tc.expected_imgui_button));
    EXPECT_FALSE(ImGui::IsMouseDown(tc.expected_imgui_button));
    ImGui::EndFrame();
  }

  // Out-of-range DOM button indices (>= 5) must be ignored safely without
  // triggering ImGui bounds assertions.
  EmscriptenMouseEvent invalid_button_event = {};
  invalid_button_event.button = 5;
  EXPECT_FALSE(HandleMouseDown(0, &invalid_button_event, nullptr));
  EXPECT_FALSE(HandleMouseUp(0, &invalid_button_event, nullptr));
}

TEST_F(InputHandlerTest,
       HandleMouseMoveReconcilesReleasedButtonBeforeUpdatingPos) {
  ImGuiIO& io = ImGui::GetIO();

  MovePointer(100, 200);
  PressLeftButton(100, 200);
  ImGui::NewFrame();
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ImGui::EndFrame();

  // Simulate releasing the mouse button outside the browser/iframe (so no
  // mouseup event arrived) and re-entering the canvas at a distant Y position
  // with buttons == 0.
  EmscriptenMouseEvent reenter = {};
  reenter.targetX = 100;
  reenter.targetY = 10;
  reenter.buttons = 0;
  HandleMouseMove(0, &reenter, nullptr);

  // Frame 1: ImGui trickles the button release before the new position. The
  // release happens off-canvas (invalid position), so it is neither a click at
  // the last in-canvas position nor a MouseDelta jump.
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  EXPECT_FLOAT_EQ(io.MouseDelta.x, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseDelta.y, 0.0f);
  ImGui::EndFrame();

  // Frame 2: The trickled cursor position applies cleanly with the button up.
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FLOAT_EQ(io.MousePos.x, 100.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 10.0f);
  EXPECT_FLOAT_EQ(io.MouseDelta.x, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseDelta.y, 0.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest,
       HandleMouseMovePreservesHeldDragAndDoesNotSynthesizePress) {
  ImGuiIO& io = ImGui::GetIO();

  // Moving across the canvas with buttons == 1 when the drag started outside
  // the canvas must NOT synthesize a mouse button press inside ImGui.
  EmscriptenMouseEvent external_drag = {};
  external_drag.targetX = 50;
  external_drag.targetY = 60;
  external_drag.buttons = 1;
  HandleMouseMove(0, &external_drag, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ImGui::EndFrame();

  // Start a drag inside the canvas with both Left (button=0) and Right
  // (button=2) pressed.
  EmscriptenMouseEvent left_down = {};
  left_down.button = 0;
  left_down.buttons = 1;
  left_down.targetX = 50;
  left_down.targetY = 60;
  HandleMouseDown(0, &left_down, nullptr);
  EmscriptenMouseEvent right_down = {};
  right_down.button = 2;
  right_down.buttons = 3;
  right_down.targetX = 50;
  right_down.targetY = 60;
  HandleMouseDown(0, &right_down, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Right));
  ImGui::EndFrame();

  // Move with buttons == 1 (Left held, Right no longer held). The position
  // stays valid, as the Left drag goes on.
  EmscriptenMouseEvent drag_move = {};
  drag_move.targetX = 120;
  drag_move.targetY = 140;
  drag_move.buttons = 1;
  HandleMouseMove(0, &drag_move, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Right));
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Right));
  EXPECT_TRUE(ImGui::IsMousePosValid());
  ImGui::EndFrame();

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FLOAT_EQ(io.MousePos.x, 120.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 140.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleMouseDownSeedsMousePosWhenNoMoveCameFirst) {
  ImGuiIO& io = ImGui::GetIO();

  // No mousemove has reached the canvas yet (e.g. right after the mouse state
  // was cleared on window blur), so the position is invalid. The press still
  // carries the pointer position.
  ASSERT_FALSE(ImGui::IsMousePosValid());
  EmscriptenMouseEvent down = {};
  down.button = 0;
  down.buttons = 1;
  down.targetX = 40;
  down.targetY = 50;
  HandleMouseDown(0, &down, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  // The position and the press apply in the same frame, so the click lands
  // where the pointer is.
  EXPECT_TRUE(ImGui::IsMouseClicked(ImGuiMouseButton_Left));
  EXPECT_FLOAT_EQ(io.MousePos.x, 40.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 50.0f);
  ImGui::EndFrame();

  // The same holds after the state was cleared mid-session.
  io.ClearInputMouse();
  ASSERT_FALSE(ImGui::IsMousePosValid());
  EmscriptenMouseEvent down_again = {};
  down_again.button = 0;
  down_again.buttons = 1;
  down_again.targetX = 60;
  down_again.targetY = 70;
  HandleMouseDown(0, &down_again, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseClicked(ImGuiMouseButton_Left));
  EXPECT_FLOAT_EQ(io.MousePos.x, 60.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 70.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerCanvasTest,
       HandleMouseUpOutsideCanvasInvalidatesMousePosBeforeRelease) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(100, 100);
  PressLeftButton(100, 100);
  ImGui::NewFrame();
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ASSERT_TRUE(ImGui::IsMousePosValid());
  ImGui::EndFrame();

  // The pointer left the canvas (no more mousemove) and the button is released
  // over the page, right of the canvas.
  EmscriptenMouseEvent up = MouseUpAt(kTestCanvasWidth + 100, 50);
  EXPECT_FALSE(HandleMouseUp(0, &up, nullptr));

  // The release applies with an invalid position: no click at the last
  // in-canvas position, no MouseDelta jump.
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  EXPECT_FLOAT_EQ(io.MouseDelta.x, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseDelta.y, 0.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerCanvasTest, HandleMouseUpInsideCanvasKeepsMousePos) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(100, 100);
  PressLeftButton(100, 100);

  EmscriptenMouseEvent up = MouseUpAt(100, 100);
  EXPECT_FALSE(HandleMouseUp(0, &up, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_TRUE(ImGui::IsMousePosValid());
  EXPECT_FLOAT_EQ(io.MousePos.x, 100.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 100.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerCanvasTest,
       HandleMouseUpOverElementCoveringCanvasInvalidatesMousePos) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(100, 100);
  PressLeftButton(100, 100);

  // A menu or dialog opened over the canvas receives the pointer, so the
  // canvas position froze where the pointer went under it.
  CoverTestCanvas(kTestCanvasWidth, kTestCanvasHeight);
  EmscriptenMouseEvent up = MouseUpAt(100, 100);
  EXPECT_FALSE(HandleMouseUp(0, &up, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  ImGui::EndFrame();
}

TEST_F(InputHandlerCanvasTest,
       HandleMouseUpOutsideCanvasKeepsMousePosWhileOtherButtonIsHeld) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(100, 100);
  EmscriptenMouseEvent left_down = {};
  left_down.button = 0;
  left_down.buttons = 1;
  left_down.targetX = 100;
  left_down.targetY = 100;
  HandleMouseDown(0, &left_down, nullptr);
  EmscriptenMouseEvent right_down = {};
  right_down.button = 2;
  right_down.buttons = 3;
  right_down.targetX = 100;
  right_down.targetY = 100;
  HandleMouseDown(0, &right_down, nullptr);
  RunFrame();

  // Releasing Right outside the canvas while Left is still held keeps the
  // position of the ongoing Left drag.
  EmscriptenMouseEvent up =
      MouseUpAt(kTestCanvasWidth + 100, 50, /*button=*/2, /*buttons=*/1);
  EXPECT_FALSE(HandleMouseUp(0, &up, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseReleased(ImGuiMouseButton_Right));
  EXPECT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_TRUE(ImGui::IsMousePosValid());
  EXPECT_FLOAT_EQ(io.MousePos.x, 100.0f);
  EXPECT_FLOAT_EQ(io.MousePos.y, 100.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleWindowBlurClearsInputStateOnlyForWindowTarget) {
  ImGuiIO& io = ImGui::GetIO();

  MovePointer(100, 200);
  PressLeftButton(100, 200);

  EmscriptenKeyboardEvent key_down = {};
  key_down.shiftKey = true;
  strncpy(key_down.code, "KeyW", sizeof(key_down.code) - 1);
  HandleKeyDown(0, &key_down, nullptr);

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  ASSERT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  ASSERT_TRUE(ImGui::IsMousePosValid());
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_W));
  ASSERT_TRUE(io.KeyShift);
  ImGui::EndFrame();

  // Blurring a child DOM element (such as an input box) must NOT clear canvas
  // input state.
  EmscriptenFocusEvent child_blur = {};
  strncpy(child_blur.nodeName, "INPUT", sizeof(child_blur.nodeName) - 1);
  EXPECT_FALSE(HandleWindowBlur(0, &child_blur, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_TRUE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_TRUE(ImGui::IsMousePosValid());
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_W));
  EXPECT_TRUE(io.KeyShift);
  ImGui::EndFrame();

  // Blurring the window itself clears the held mouse button, the mouse
  // position, modifiers, and shortcut keys, without a release transition that
  // would commit the interaction as a click.
  EmscriptenFocusEvent window_blur = {};
  strncpy(window_blur.nodeName, "#window", sizeof(window_blur.nodeName) - 1);
  EXPECT_FALSE(HandleWindowBlur(0, &window_blur, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseReleased(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_W));
  EXPECT_FALSE(io.KeyShift);
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleWindowBlurDropsQueuedInputEvents) {
  ImGuiIO& io = ImGui::GetIO();
  MovePointer(100, 200);

  // A press queued in the same tick as the blur must not be applied after it.
  EmscriptenMouseEvent down = {};
  down.button = 0;
  down.buttons = 1;
  down.targetX = 100;
  down.targetY = 200;
  HandleMouseDown(0, &down, nullptr);
  EmscriptenFocusEvent window_blur = {};
  strncpy(window_blur.nodeName, "#window", sizeof(window_blur.nodeName) - 1);
  EXPECT_FALSE(HandleWindowBlur(0, &window_blur, nullptr));

  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FALSE(ImGui::IsMouseDown(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMouseClicked(ImGuiMouseButton_Left));
  EXPECT_FALSE(ImGui::IsMousePosValid());
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleWheelNormalizesLineAndPageDeltaModes) {
  ImGuiIO& io = ImGui::GetIO();
  io.DisplaySize = ImVec2(1000.0f, 600.0f);

  EmscriptenWheelEvent line_event = {};
  line_event.deltaMode = DOM_DELTA_LINE;
  line_event.deltaX = 2.0;
  line_event.deltaY = -3.0;

  HandleWheel(0, &line_event, nullptr);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 32.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, -48.0f);
  ImGui::EndFrame();

  EmscriptenWheelEvent page_event = {};
  page_event.deltaMode = DOM_DELTA_PAGE;
  page_event.deltaX = 0.5;
  page_event.deltaY = -1.0;

  HandleWheel(0, &page_event, nullptr);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 500.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, -600.0f);
  ImGui::EndFrame();

  // Non-positive or non-finite DisplaySize falls back to kFallbackPageSizePx
  // (800.0f).
  io.DisplaySize = ImVec2(0.0f, 0.0f);
  HandleWheel(0, &page_event, nullptr);
  io.DisplaySize = ImVec2(1000.0f, 600.0f);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 400.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, -800.0f);
  ImGui::EndFrame();

  io.DisplaySize = ImVec2(std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN());
  HandleWheel(0, &page_event, nullptr);
  io.DisplaySize = ImVec2(1000.0f, 600.0f);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 400.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, -800.0f);
  ImGui::EndFrame();
}

TEST_F(InputHandlerTest, HandleWheelIgnoresNonFiniteDeltas) {
  ImGuiIO& io = ImGui::GetIO();
  EmscriptenWheelEvent event = {};
  event.deltaMode = DOM_DELTA_PIXEL;
  event.deltaX = std::numeric_limits<double>::quiet_NaN();
  event.deltaY = std::numeric_limits<double>::infinity();

  HandleWheel(0, &event, nullptr);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, 0.0f);
  ImGui::EndFrame();

  // Finite double values exceeding float max clamp to zero without overflow.
  event.deltaMode = DOM_DELTA_PIXEL;
  event.deltaX = 1e100;
  event.deltaY = -1e100;
  HandleWheel(0, &event, nullptr);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, 0.0f);
  ImGui::EndFrame();

  // Finite values within float range that overflow float after line/page
  // scaling also clamp to zero.
  event.deltaMode = DOM_DELTA_LINE;
  event.deltaX = 1e38;
  event.deltaY = -1e38;
  HandleWheel(0, &event, nullptr);
  io.DeltaTime = 1.0f / 60.0f;
  ImGui::NewFrame();
  EXPECT_FLOAT_EQ(io.MouseWheelH, 0.0f);
  EXPECT_FLOAT_EQ(io.MouseWheel, 0.0f);
  ImGui::EndFrame();
}

EM_JS(void, FocusHloMiniGraphForTest, (), {
  let root = document.getElementById('test-hlo-mini-graph');
  if (!root) {
    root = document.createElement('div');
    root.id = 'test-hlo-mini-graph';
    root.className = 'hlo-mini-graph-section';
    const node = document.createElement('button');
    node.id = 'test-hlo-mini-graph-node';
    node.className = 'mini-graph-node-group';
    root.appendChild(node);
    const backBtn = document.createElement('button');
    backBtn.id = 'test-hlo-mini-graph-back';
    root.appendChild(backBtn);
    document.body.appendChild(root);
  }
  document.getElementById('test-hlo-mini-graph-node').focus();
});

EM_JS(void, FocusHloMiniGraphBackButtonForTest, (), {
  const backBtn = document.getElementById('test-hlo-mini-graph-back');
  if (backBtn) backBtn.focus();
});

EM_JS(void, FocusMinimapLensForTest, (), {
  let lens = document.getElementById('test-minimap-lens');
  if (!lens) {
    lens = document.createElement('div');
    lens.id = 'test-minimap-lens';
    lens.className = 'minimap-lens';
    lens.tabIndex = 0;
    document.body.appendChild(lens);
  }
  lens.focus();
});

EM_JS(void, SetHloMiniGraphFocusVisibleForTest, (int focus_visible), {
  const node = document.getElementById('test-hlo-mini-graph-node');
  if (node) {
    node.matches = () => Boolean(focus_visible);
  }
});

EM_JS(void, ClearFocusedArrowKeyWidgetsForTest, (), {
  for (const id of ['test-hlo-mini-graph', 'test-minimap-lens']) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }
});

TEST_F(InputHandlerTest, HandleKeyDownAndKeyUpRespectFocusedHloMiniGraph) {
  ImGuiIO& io = ImGui::GetIO();
  io.WantCaptureKeyboard = true;

  // Press ArrowLeft while focus is outside the mini graph.
  EmscriptenKeyboardEvent arrow_left = {};
  strncpy(arrow_left.code, "ArrowLeft", sizeof(arrow_left.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &arrow_left, nullptr));
  RunFrame();
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  FocusHloMiniGraphForTest();

  // Releasing ArrowLeft after focus moved into the mini graph must still
  // release the ImGui key so it cannot stick down, while returning false.
  io.WantCaptureKeyboard = true;
  EXPECT_FALSE(HandleKeyUp(0, &arrow_left, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  // Unmodified arrow keys do not queue into ImGui while mini graph is focused.
  io.WantCaptureKeyboard = true;
  for (const char* code :
       {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"}) {
    EmscriptenKeyboardEvent ev = {};
    strncpy(ev.code, code, sizeof(ev.code) - 1);
    EXPECT_FALSE(HandleKeyDown(0, &ev, nullptr)) << code;
  }
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_RightArrow));
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_UpArrow));
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_DownArrow));

  // Shift+ArrowLeft, Alt+ArrowLeft, and non-arrow keys still reach ImGui.
  io.WantCaptureKeyboard = true;
  EmscriptenKeyboardEvent shift_left = {};
  shift_left.shiftKey = true;
  strncpy(shift_left.code, "ArrowLeft", sizeof(shift_left.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &shift_left, nullptr));
  RunFrame();
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));
  io.WantCaptureKeyboard = true;
  EXPECT_TRUE(HandleKeyUp(0, &shift_left, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  io.WantCaptureKeyboard = true;
  EmscriptenKeyboardEvent alt_left = {};
  alt_left.altKey = true;
  strncpy(alt_left.code, "ArrowLeft", sizeof(alt_left.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &alt_left, nullptr));
  RunFrame();
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));
  io.WantCaptureKeyboard = true;
  EXPECT_TRUE(HandleKeyUp(0, &alt_left, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  io.WantCaptureKeyboard = true;
  EmscriptenKeyboardEvent key_a = {};
  strncpy(key_a.code, "KeyA", sizeof(key_a.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &key_a, nullptr));
  RunFrame();
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_A));

  // Mouse-focused mini-graph node (not `:focus-visible`) leaves unmodified
  // arrow keys to the timeline.
  SetHloMiniGraphFocusVisibleForTest(/*focus_visible=*/0);
  io.WantCaptureKeyboard = true;
  EXPECT_TRUE(HandleKeyDown(0, &arrow_left, nullptr));
  RunFrame();
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));
  io.WantCaptureKeyboard = true;
  EXPECT_TRUE(HandleKeyUp(0, &arrow_left, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  ClearFocusedArrowKeyWidgetsForTest();
}

TEST_F(InputHandlerTest, HandleKeyDownAndKeyUpRespectFocusedMinimapLens) {
  ImGuiIO& io = ImGui::GetIO();
  io.WantCaptureKeyboard = true;

  EmscriptenKeyboardEvent arrow_right = {};
  strncpy(arrow_right.code, "ArrowRight", sizeof(arrow_right.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &arrow_right, nullptr));
  RunFrame();
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_RightArrow));

  FocusMinimapLensForTest();

  // KeyUp releases a previously held arrow key even when lens has focus.
  io.WantCaptureKeyboard = true;
  EXPECT_FALSE(HandleKeyUp(0, &arrow_right, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_RightArrow));

  // Unmodified and Shift+arrow keys, Digit0, and Tab stay with the minimap lens.
  io.WantCaptureKeyboard = true;
  EXPECT_FALSE(HandleKeyDown(0, &arrow_right, nullptr));
  EmscriptenKeyboardEvent shift_arrow_right = {};
  shift_arrow_right.shiftKey = true;
  strncpy(shift_arrow_right.code, "ArrowRight",
          sizeof(shift_arrow_right.code) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &shift_arrow_right, nullptr));
  EmscriptenKeyboardEvent digit_zero = {};
  strncpy(digit_zero.code, "Digit0", sizeof(digit_zero.code) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &digit_zero, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_RightArrow));
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_0));

  ClearFocusedArrowKeyWidgetsForTest();
}

TEST_F(InputHandlerTest,
       HandleKeyDownDefersTabOnFocusedDomControlAndArrowsOnlyOnMiniGraphNode) {
  ImGuiIO& io = ImGui::GetIO();
  io.WantCaptureKeyboard = true;

  // Press Tab while focus is on body so ImGui captures it.
  EmscriptenKeyboardEvent tab_event = {};
  strncpy(tab_event.code, "Tab", sizeof(tab_event.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &tab_event, nullptr));
  RunFrame();
  ASSERT_TRUE(ImGui::IsKeyDown(ImGuiKey_Tab));

  // Focus a non-node button inside `.hlo-mini-graph-section` (e.g. Back).
  FocusHloMiniGraphForTest();
  FocusHloMiniGraphBackButtonForTest();

  // KeyUp releases a previously held Tab without capturing.
  io.WantCaptureKeyboard = true;
  EXPECT_FALSE(HandleKeyUp(0, &tab_event, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_Tab));

  // Tab and Shift+Tab do not queue into ImGui while a DOM control has focus.
  io.WantCaptureKeyboard = true;
  EXPECT_FALSE(HandleKeyDown(0, &tab_event, nullptr));
  EmscriptenKeyboardEvent shift_tab = {};
  shift_tab.shiftKey = true;
  strncpy(shift_tab.code, "Tab", sizeof(shift_tab.code) - 1);
  EXPECT_FALSE(HandleKeyDown(0, &shift_tab, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_Tab));

  // Unmodified arrows on a non-node button inside `.hlo-mini-graph-section`
  // still reach the timeline.
  io.WantCaptureKeyboard = true;
  EmscriptenKeyboardEvent arrow_left = {};
  strncpy(arrow_left.code, "ArrowLeft", sizeof(arrow_left.code) - 1);
  EXPECT_TRUE(HandleKeyDown(0, &arrow_left, nullptr));
  RunFrame();
  EXPECT_TRUE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));
  io.WantCaptureKeyboard = true;
  EXPECT_TRUE(HandleKeyUp(0, &arrow_left, nullptr));
  RunFrame();
  EXPECT_FALSE(ImGui::IsKeyDown(ImGuiKey_LeftArrow));

  ClearFocusedArrowKeyWidgetsForTest();
}

}  // namespace
}  // namespace traceviewer
