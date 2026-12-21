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
"""Parametrized tool rendering and navigation verification across runs."""

# pylint: disable=g-doc-args,g-doc-return-or-yield,g-short-docstring-punctuation

from collections.abc import Callable
import re

from playwright.sync_api import expect
from playwright.sync_api import Page
import pytest

from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import assert_gm3_light_tokens
from tests.ui.journey_capture import settled_tool_url_pattern
from tests.ui.ui_helpers import assert_component_geometry
from tests.ui.ui_helpers import assert_healthy
from tests.ui.ui_helpers import switch_tool

# Mapping of (run, tool_tag) to the corresponding DOM element selector that
# MUST mount and render with non-zero geometry when the tool loads. GPU-only
# Kernel Stats is left to test_kernel_stats_rendering, which skips unless the
# logdir has a gpu-training run; neither the demo nor the Kokoro logdir does.
ACTIVE_TOOL_SPECS: list[tuple[str, str, str]] = [
    ("tpu-training", "overview_page", "overview-page, overview-viewer"),
    ("tpu-training", "trace_viewer", "trace-viewer"),
    ("tpu-training", "graph_viewer", "graph-viewer"),
    ("tpu-training", "op_profile", "op-profile, op-profile-base"),
    ("tpu-serving", "op_profile", "op-profile, op-profile-base"),
    ("tpu-training", "input_pipeline_analyzer", "input-pipeline"),
    ("tpu-training", "memory_profile", "memory-viewer, memory-profile"),
    ("tpu-training", "memory_viewer", "memory-viewer, memory-profile"),
    ("tpu-training", "roofline_model", "roofline-model, .roofline-container"),
    ("tpu-training", "framework_op_stats", "framework-op-stats"),
    ("tpu-training", "hlo_stats", "hlo-stats"),
    ("perf-utilization", "perf_counters", "perf-counters"),
    ("perf-v4", "perf_counters", "perf-counters"),
    ("perf-utilization", "utilization_viewer", "utilization-viewer"),
    ("perf-utilization", "kernel_utilization", "utilization-viewer"),
    ("megascale-1host", "megascale_stats", "megascale-stats"),
    ("megascale-2host", "megascale_stats", "megascale-stats"),
]

# Tool content that MUST render inside the component, besides the drawn
# visualization that assert_component_geometry requires.
TOOL_CONTENT_SELECTORS: dict[str, str] = {
    "overview_page": "mat-card, .mat-mdc-card",
    "trace_viewer": "iframe:visible, canvas:visible",
    "graph_viewer": "mat-chip-option:visible, iframe:visible, svg:visible",
    "op_profile": "op-table-entry .row:visible",
    "input_pipeline_analyzer": "text=Summary of input-pipeline analysis",
    "memory_profile": "memory-profile-summary",
    "memory_viewer": "memory-viewer-main",
    "roofline_model": "program-level-analysis, operation-level-analysis",
    "framework_op_stats": "stats-table",
    "hlo_stats": "google-chart, .google-visualization-table",
    "perf_counters": ".google-visualization-table, table",
    "utilization_viewer": ".bar-chart svg",
    "kernel_utilization": ".bar-chart svg",
    "megascale_stats": ".google-visualization-table, mat-accordion",
}


TOOL_PANEL_HEADER_SELECTORS: dict[str, str] = {
    "megascale_stats": "megascale-stats mat-expansion-panel-header",
}


def _mount_tool_for_sweep(
    page: Page,
    open_tool: Callable[..., str],
    run: str,
    tag: str,
) -> None:
  """Navigates to `(run, tag)` and opens any collapsed sweep panel."""
  extra_params = {"host": "ALL_HOSTS"} if run == "megascale-2host" else {}
  open_tool(run, tag, **extra_params)
  if panel_selector := TOOL_PANEL_HEADER_SELECTORS.get(tag):
    header = page.locator(panel_selector).first
    expect(header).to_be_visible(timeout=20000)
    header.click()
    expect(header).to_have_attribute("aria-expanded", "true", timeout=10000)


def test_tool_navigation_shell(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
):
  """Verifies that navigation to the application root loads the shell."""
  open_tool("tpu-training", "overview_page")

  # Assert toolbar and header branding
  toolbar = page.locator("mat-toolbar")
  expect(toolbar).to_be_visible(timeout=20000)
  expect(toolbar).to_contain_text("XProf")

  # Assert sidebar session and tool selectors are initialized
  sidenav = page.locator("sidenav")
  expect(sidenav).to_be_visible(timeout=10000)
  expect(
      sidenav.locator(".item-container:has-text('Sessions')")
  ).to_be_visible()
  expect(sidenav.locator(".item-container:has-text('Tools')")).to_be_visible()

  assert_gm3_light_tokens(page)
  browser_errors.assert_clean()


def test_gm3_light_mode_tokens_live_mutation(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies live XProf GM3 Light Mode tokens pass and detect DOM drift."""
  open_tool("tpu-training", "overview_page")
  expect(page.locator("mat-toolbar")).to_be_visible(timeout=20000)
  assert_gm3_light_tokens(page)

  page.evaluate(
      "() => document.documentElement.style.setProperty("
      "'--mat-sys-primary', '#ff0000')"
  )
  try:
    with pytest.raises(AssertionError, match="--mat-sys-primary"):
      assert_gm3_light_tokens(page)
  finally:
    page.evaluate(
        "() => document.documentElement.style.removeProperty("
        "'--mat-sys-primary')"
    )
  assert_gm3_light_tokens(page)
  browser_errors.assert_clean("gm3_light_mode_tokens_live_mutation")


@pytest.mark.parametrize("run,tag,selector", ACTIVE_TOOL_SPECS)
def test_individual_tool_loads(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
    run: str,
    tag: str,
    selector: str,
):
  """Verifies that deep-linking to each tool mounts its component view."""
  _mount_tool_for_sweep(page, open_tool, run, tag)

  # Assert the specific tool view and its child visualization rendered
  assert_component_geometry(page, selector, tag)

  # Assert the tool's own content rendered inside the component
  content = TOOL_CONTENT_SELECTORS[tag]
  element = page.locator(f":is({selector}):visible").first.locator(content)
  expect(element.first).to_be_visible(timeout=20000)
  bbox = element.first.bounding_box()
  assert bbox and bbox["width"] > 0 and bbox["height"] > 0, (
      f"{tag} content {content} collapsed: {bbox}"
  )

  # Assert DOM invariant health (non-empty body and no poison tokens)
  assert_healthy(page, browser_errors, tag)


def test_unavailable_tool_fallback_redirection(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
):
  """Verifies deep-linking to an unsupported tool redirects to overview_page."""
  # 'kernel_stats' is only for GPU runs; on TPU it should fallback
  open_tool("tpu-training", "kernel_stats", verify_url=False)

  # Must gracefully route to overview page without crashing the shell
  expect(page).to_have_url(
      settled_tool_url_pattern("overview_page"), timeout=20000
  )
  overview_view = page.locator("overview-page, overview-viewer").first
  expect(overview_view).to_be_visible(timeout=20000)
  assert_healthy(page, browser_errors, "unavailable_tool_fallback")


def test_tool_dropdown_selection(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
):
  """Verifies selecting a tool from the sidebar dropdown loads its view."""
  open_tool("tpu-training", "overview_page")
  expect(
      page.locator("overview-page mat-card, overview-viewer mat-card").first
  ).to_be_visible(timeout=20000)

  switch_tool(page, "Op Profile")
  expect(page).to_have_url(re.compile(r"tag=op_profile"), timeout=20000)
  expect(page.locator("op-profile, op-profile-base").first).to_be_visible(
      timeout=20000
  )
  assert_healthy(page, browser_errors, "Op Profile")
