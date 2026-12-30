# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Playwright Light/Dark and GM3/Rack rendering invariant tests."""

# pylint: disable=g-doc-args,g-doc-return-or-yield

from collections.abc import Callable
import contextlib
import dataclasses
import os

from playwright.sync_api import Page
import pytest

from tests.ui import invariants
from tests.ui.conftest import BrowserErrors
from tests.ui.ui_helpers import assert_component_geometry
from tests.ui.ui_helpers import assert_healthy
from tests.ui.ui_helpers import enabling_run_tool

_VIEWPORT = {"width": 1280, "height": 900}

# Set XPROF_REQUIRE_GM3=1 to fail instead of skipping when the server under test
# does not activate `.xprof-gm3` for `?enable_gm3=true`. Once `enable_gm3=true`
# activation lands on the server, the skip fallback can be removed.
_REQUIRE_GM3_ENV = "XPROF_REQUIRE_GM3"


@dataclasses.dataclass(frozen=True)
class ToolSpec:
  """Core XProf tool specification for Light/Dark and GM3/Rack checks."""

  run_name: str
  tag: str
  selector: str
  needs_override: bool = False
  # True for tools that unconditionally render `<rack-button>` under GM3 (via
  # `<export-as-csv>`). `memory_profile` only renders `<rack-button>` sort
  # controls when `allHloModules` is non-empty, so it stays optional here.
  require_rack_button: bool = False


CORE_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("tpu-training", "overview_page", "overview-page, overview-viewer"),
    ToolSpec("tpu-training", "memory_profile", "memory-viewer, memory-profile"),
    ToolSpec("tpu-training", "pod_viewer", "pod-viewer", needs_override=True),
    ToolSpec(
        "tpu-training",
        "framework_op_stats",
        "framework-op-stats",
        require_rack_button=True,
    ),
    ToolSpec("tpu-training", "input_pipeline_analyzer", "input-pipeline"),
    ToolSpec("tpu-training", "op_profile", "op-profile, op-profile-base"),
    ToolSpec(
        "tpu-training",
        "roofline_model",
        "roofline-model, .roofline-container",
        require_rack_button=True,
    ),
    ToolSpec(
        "tpu-training",
        "hlo_stats",
        "hlo-stats",
        require_rack_button=True,
    ),
)

_WAIT_TWO_FRAMES_JS = (
    "() => new Promise(resolve => requestAnimationFrame("
    "() => requestAnimationFrame(resolve)))"
)


@pytest.mark.parametrize(
    "spec",
    CORE_TOOL_SPECS,
    ids=[f"{spec.run_name}-{spec.tag}" for spec in CORE_TOOL_SPECS],
)
def test_gm3_light_and_dark_invariants(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
    spec: ToolSpec,
) -> None:
  """Verifies Light/Dark surfaces, contrast, and pill buttons across tools."""
  page.set_viewport_size(_VIEWPORT)
  route_ctx = (
      enabling_run_tool(page, spec.tag)
      if spec.needs_override
      else contextlib.nullcontext()
  )
  with route_ctx:
    open_tool(spec.run_name, spec.tag, enable_gm3="true")
    assert_component_geometry(page, spec.selector, f"{spec.tag} light")
    assert_healthy(page, browser_errors, f"{spec.tag} light")

    light_violations = invariants.check_light_surface_invariants(page)
    assert not light_violations, invariants.format_violations(
        f"{spec.tag} (light)", light_violations
    )

    if not invariants.is_gm3_active(page):
      msg = "GM3 (.xprof-gm3) is not enabled on this server build."
      if os.environ.get(_REQUIRE_GM3_ENV) == "1":
        raise AssertionError(f"{msg} ({_REQUIRE_GM3_ENV}=1)")
      pytest.skip(msg)

    pill_violations = invariants.check_rack_button_pill_geometry(
        page, require_present=spec.require_rack_button
    )
    assert not pill_violations, invariants.format_violations(
        f"{spec.tag} (light rack-button)", pill_violations
    )

    # Disable CSS transitions around theme toggles so Material floating-label
    # color transitions cannot race getComputedStyle contrast sampling.
    page.add_style_tag(
        content=(
            "*, *::before, *::after {"
            " transition-duration: 0s !important;"
            " transition-delay: 0s !important;"
            " }"
        )
    )
    invariants.set_root_dark_theme(page, True)
    page.evaluate(_WAIT_TWO_FRAMES_JS)
    dark_violations = invariants.check_dark_surface_invariants(page)
    assert not dark_violations, invariants.format_violations(
        f"{spec.tag} (dark)", dark_violations
    )
    dark_pill_violations = invariants.check_rack_button_pill_geometry(
        page, require_present=spec.require_rack_button
    )
    assert not dark_pill_violations, invariants.format_violations(
        f"{spec.tag} (dark rack-button)", dark_pill_violations
    )
    assert_healthy(page, browser_errors, f"{spec.tag} dark")

    invariants.set_root_dark_theme(page, False)
    page.evaluate(_WAIT_TWO_FRAMES_JS)
    restored_violations = invariants.check_light_surface_invariants(page)
    assert not restored_violations, invariants.format_violations(
        f"{spec.tag} (restored light)", restored_violations
    )
    assert_healthy(page, browser_errors, f"{spec.tag} restored light")
