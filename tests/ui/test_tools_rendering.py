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
"""Tests verifying functional and visual data rendering across core tools."""

from collections.abc import Callable
import contextlib
import json
import os
import pathlib
import re
import urllib.parse

from playwright.sync_api import expect
from playwright.sync_api import Locator
from playwright.sync_api import Page
from playwright.sync_api import Route
import pytest

from tests.ui import sxs_diff_engine
from tests.ui import ui_helpers
from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import check_no_horizontal_overflow
from tests.ui.ui_helpers import assert_component_geometry
from tests.ui.ui_helpers import assert_healthy
from tests.ui.ui_helpers import build_tool_url
from tests.ui.ui_helpers import enabling_run_tool
from tests.ui.ui_helpers import ensure_inference_serving_run
from tests.ui.ui_helpers import ensure_sidenav_open
from tests.ui.ui_helpers import expand_op_profile_row
from tests.ui.ui_helpers import select_category_filter
from tests.ui.ui_helpers import select_memory_id
from tests.ui.ui_helpers import select_module
from tests.ui.ui_helpers import select_session
from tests.ui.ui_helpers import switch_tool


def test_overview_page_deep_components(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Validates overview summary metrics, step-time chart, and host selector."""
  open_tool("tpu-training", "overview_page")

  overview = page.locator("overview-page, overview-viewer")
  expect(overview).to_be_visible(timeout=20000)

  # 1. Performance Summary metrics
  summary_card = overview.locator("mat-card:has-text('Performance Summary')")
  expect(summary_card).to_be_visible(timeout=10000)
  expect(summary_card).to_contain_text(
      re.compile(r"Average (Tensor Core )?Step Time")
  )
  expect(summary_card).to_contain_text(re.compile(r"(?<!-)\b\d+(\.\d+)?\s*ms"))
  expect(summary_card).to_contain_text("FLOPS Utilization")

  # 2. Step-time Graph geometry
  graph_comp = page.locator("step-time-graph")
  expect(graph_comp).to_be_visible(timeout=20000)
  bbox = graph_comp.bounding_box()
  assert bbox is not None, "Step-time graph bounding box is None"
  assert bbox["width"] >= 200, f"Graph width collapsed: {bbox['width']}px"
  assert bbox["height"] >= 100, f"Graph height collapsed: {bbox['height']}px"

  # 3. Host selector interaction
  ensure_sidenav_open(page)
  host_select = page.locator(
      "sidenav .item-container:has-text('Hosts') mat-select"
  )
  expect(host_select).to_be_visible(timeout=20000)
  host_select.click()
  options = page.locator("mat-option")
  expect(options.first).to_be_visible(timeout=5000)
  first_option_text = options.first.inner_text().strip()
  options.first.click()
  expect(host_select).to_contain_text(first_option_text)

  # 4. Invariant health verification
  assert_healthy(page, browser_errors, "Overview Page")


def test_memory_profile_table_rendering(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies that the Memory Profile tool mounts its data tables."""
  open_tool("tpu-training", "memory_profile")

  mem_comp = page.locator("memory-viewer, memory-profile").first
  expect(mem_comp).to_be_visible(timeout=20000)

  table_container = mem_comp.locator(
      "memory-breakdown-table .table, memory-breakdown-table"
  ).first
  expect(table_container).to_be_visible(timeout=20000)

  rows = table_container.locator("table tbody tr, tr:has(td)")
  expect(rows.first).to_be_visible(timeout=10000)
  expect(rows.first.locator("td").first).to_be_visible(timeout=5000)
  assert bool(rows.first.inner_text().strip()), "Memory profile row is empty"
  assert_healthy(page, browser_errors, "Memory Profile")


def test_kernel_stats_rendering(
    page: Page,
    synthesized_logdir: str,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies that the GPU Kernel Stats table renders execution rows."""
  # Checked before resolving: on a single-run logdir the resolver would fall
  # back to that (TPU) run.
  if not os.path.exists(os.path.join(synthesized_logdir, "gpu-training")):
    pytest.skip("gpu-training fixture not present in logdir")
  open_tool("gpu-training", "kernel_stats")

  selector = "kernel-stats, kernel-stats-adapter"
  expect(page.locator(selector).first).to_be_visible(timeout=20000)
  expect(
      page.locator("main-page mat-sidenav-content > div.full-height")
  ).to_be_visible(timeout=20000)
  expect(page).to_have_url(re.compile(r"[?&]run=gpu-training\b"), timeout=10000)
  expect(page.locator("text=There is no GPU data to display")).to_be_hidden(
      timeout=10000
  )
  assert_component_geometry(page, selector, "kernel_stats")
  rows = page.locator(selector).first.locator(
      "table tr:has(td), table mat-row, mat-row"
  )
  expect(rows.first).to_be_visible(timeout=10000)
  assert rows.count() >= 1, "Expected kernel stats rows"
  assert_healthy(page, browser_errors, "kernel_stats")


_RANK_COL = 0
_KERNEL_NAME_COL = 1
_USING_TC_COL = 7
_ELIGIBLE_TC_COL = 8
_RANK_GT_ONE_RE = re.compile(r"^(?:[2-9]|\d{2,})$")


def _assert_rank_one_restored(
    headers: Locator,
    first_cells: Locator,
    init_rank1_kernel: str,
) -> None:
  """Clicks Rank header to sort ascending and verifies Rank 1 is restored."""
  headers.nth(_RANK_COL).click()
  expect(headers.nth(_RANK_COL)).to_have_class(
      re.compile(r"\bsort-ascending\b")
  )
  expect(first_cells.nth(_RANK_COL)).to_have_text("1")
  expect(first_cells.nth(_KERNEL_NAME_COL)).to_have_text(init_rank1_kernel)


def test_kernel_stats_sorting_and_rank_preservation(
    page: Page,
    logdir: str,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Kernel Stats TensorCore column sorting and Rank preservation."""
  if not os.path.exists(os.path.join(logdir, "gpu-training")):
    pytest.skip("gpu-training fixture not present in logdir")
  open_tool("gpu-training", "kernel_stats")

  table = page.locator(
      "kernel-stats-table .google-visualization-table-table"
  ).first
  expect(table).to_be_visible(timeout=20000)
  headers = table.locator("thead th")
  rows = table.locator("tbody tr")
  expect(rows.first).to_be_visible(timeout=10000)
  expect(headers.nth(_USING_TC_COL)).to_contain_text("Kernel uses TensorCore")
  expect(headers.nth(_ELIGIBLE_TC_COL)).to_contain_text(
      "Op is TensorCore eligible"
  )

  first_cells = rows.first.locator("td")
  expect(first_cells.nth(_RANK_COL)).to_have_text("1")
  init_rank1_kernel = first_cells.nth(_KERNEL_NAME_COL).inner_text().strip()
  assert init_rank1_kernel, "Expected non-empty initial Rank 1 kernel name"

  # 1. Sorting by Kernel Name preserves true Rank > 1, and Rank restores #1.
  headers.nth(_KERNEL_NAME_COL).click()
  expect(headers.nth(_KERNEL_NAME_COL)).to_have_class(
      re.compile(r"\bsort-ascending\b")
  )
  expect(first_cells.nth(_KERNEL_NAME_COL)).not_to_have_text(init_rank1_kernel)
  expect(first_cells.nth(_RANK_COL)).to_have_text(_RANK_GT_ONE_RE)
  _assert_rank_one_restored(headers, first_cells, init_rank1_kernel)

  # 2. Swapped TensorCore view columns (7 and 8) sort their own columns.
  headers.nth(_ELIGIBLE_TC_COL).click()
  expect(headers.nth(_ELIGIBLE_TC_COL)).to_have_class(
      re.compile(r"\bsort-ascending\b")
  )
  expect(first_cells.nth(_ELIGIBLE_TC_COL)).to_contain_text("\u2717")
  headers.nth(_ELIGIBLE_TC_COL).click()
  expect(headers.nth(_ELIGIBLE_TC_COL)).to_have_class(
      re.compile(r"\bsort-descending\b")
  )
  expect(first_cells.nth(_ELIGIBLE_TC_COL)).to_contain_text("\u2714")

  _assert_rank_one_restored(headers, first_cells, init_rank1_kernel)
  # All kernels in gpu-training have col 7 == false ('\u2717'), so sorting
  # col 7 in either direction tie-breaks to Rank 1 first instead of col 8.
  for direction in ("sort-ascending", "sort-descending"):
    headers.nth(_USING_TC_COL).click()
    expect(headers.nth(_USING_TC_COL)).to_have_class(
        re.compile(rf"\b{direction}\b")
    )
    expect(first_cells.nth(_USING_TC_COL)).to_contain_text("\u2717")
    expect(first_cells.nth(_RANK_COL)).to_have_text("1")
    expect(first_cells.nth(_KERNEL_NAME_COL)).to_have_text(init_rank1_kernel)

  # 3. Filtering preserves original profile-wide duration Rank (> 1).
  kernel_filter = page.locator(
      "kernel-stats-table input[placeholder='Kernel Name']"
  )
  kernel_filter.fill("copy_fusion")
  expect(first_cells.nth(_KERNEL_NAME_COL)).to_contain_text("copy_fusion")
  expect(first_cells.nth(_RANK_COL)).to_have_text(_RANK_GT_ONE_RE)

  kernel_filter.fill("")
  _assert_rank_one_restored(headers, first_cells, init_rank1_kernel)
  assert_healthy(page, browser_errors, "kernel_stats_sorting")


def test_roofline_model_operation_piechart_and_filter_redraw(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Roofline Model Operation-Level PieChart draws and updates."""
  open_tool("tpu-training", "overview_page")
  expect(
      page.locator("overview-page mat-card, overview-viewer mat-card").first
  ).to_be_visible(timeout=20000)

  switch_tool(page, "Roofline Model")
  op_analysis = page.locator("operation-level-analysis")
  expect(op_analysis).to_be_visible(timeout=20000)

  scatter_svg = op_analysis.locator("chart[charttype='ScatterChart'] svg").first
  pie_svg = op_analysis.locator("chart[charttype='PieChart'] svg").first
  expect(scatter_svg).to_be_visible(timeout=20000)
  expect(pie_svg).to_be_visible(timeout=10000)
  expect(pie_svg).to_contain_text("Percentage of self time per HLO op category")

  pie_box = pie_svg.bounding_box()
  assert pie_box is not None, "Operation-level PieChart bounding box is None"
  assert (
      pie_box["width"] >= 200 and pie_box["height"] >= 200
  ), f"Operation-level PieChart collapsed: {pie_box}"

  select_category_filter(page, "convolution fusion")
  expect(pie_svg).to_be_visible(timeout=10000)
  expect(pie_svg).to_contain_text("convolution")
  expect(pie_svg).to_contain_text("100%")
  assert_healthy(page, browser_errors, "roofline_model_operation_piechart")


@pytest.mark.parametrize(
    "viewport_name,width,height",
    [("tablet", 768, 1024), ("mobile", 375, 812)],
)
@pytest.mark.parametrize("tag", ["overview_page", "roofline_model"])
def test_responsive_viewport_no_horizontal_clipping(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
    viewport_name: str,
    width: int,
    height: int,
    tag: str,
) -> None:
  """Verifies Tablet and Mobile viewports do not clip main tool content."""
  page.set_viewport_size({"width": width, "height": height})
  open_tool("tpu-training", tag)

  tool_comp = page.locator(
      "overview-page, overview-viewer, roofline-model"
  ).first
  expect(tool_comp).to_be_visible(timeout=20000)
  expect(
      page.locator("main-page mat-sidenav-content > div.full-height")
  ).to_be_visible(timeout=20000)

  content_pane = page.locator("mat-sidenav-content").first
  expect(content_pane).to_be_visible(timeout=10000)
  pane_box = content_pane.bounding_box()
  assert pane_box is not None, f"mat-sidenav-content missing on {viewport_name}"
  assert pane_box["width"] >= width * 0.6, (
      f"{viewport_name} ({width}x{height}) {tag}: mat-sidenav-content width"
      f" {pane_box['width']:.0f}px is squeezed below 60% of viewport width"
  )

  overflow_px = page.evaluate("""() => {
        const pane = document.querySelector('mat-sidenav-content');
        if (!pane) return 0;
        return pane.scrollWidth - pane.clientWidth;
      }""")
  assert overflow_px <= 16, (
      f"{viewport_name} ({width}x{height}) {tag}: horizontal chart clipping"
      f" detected (overflow={overflow_px}px)"
  )
  assert_healthy(page, browser_errors, f"responsive_{viewport_name}_{tag}")


_GOLDENS_DIR = pathlib.Path(__file__).parent / "goldens"

_TRACE_VIEWER_V2_OFFSCREEN_INIT_SCRIPT = """
try {
  window.localStorage.setItem('use_trace_viewer_v2', 'true');
  window.localStorage.setItem('trace_viewer_palette_prompted', 'true');
  window.localStorage.setItem('trace_viewer_timing_prompted_v2', 'true');
  window.localStorage.setItem('xprof_onboarding_disabled', 'true');
} catch (e) {}
new MutationObserver(() => {
  const c = document.getElementById('canvas');
  if (c && !c.dataset.offscreen) {
    c.dataset.offscreen = 'true';
  }
}).observe(document, {childList: true, subtree: true});
"""

_CANVAS_DISTINCT_COLORS_JS = """() => {
  const canvas = document.getElementById('canvas');
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) return 0;
  const ctx = canvas.getContext('2d');
  if (!ctx) return 0;
  const w = canvas.width;
  const h = canvas.height;
  const data = ctx.getImageData(0, 0, w, h).data;
  const colors = new Set();
  const stepX = Math.max(1, Math.floor(w / 32));
  const stepY = Math.max(1, Math.floor(h / 24));
  for (let y = 0; y < h; y += stepY) {
    for (let x = 0; x < w; x += stepX) {
      const i = (y * w + x) * 4;
      if (data[i + 3] > 0) {
        colors.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
      }
    }
  }
  return colors.size;
}"""


_WAIT_FOR_WEBGPU_QUIET_JS = """([quietMs, timeoutMs]) => new Promise(
    (resolve, reject) => {
  const deadline = performance.now() + timeoutMs;
  let quietStart = performance.now();
  window.__traceViewerV2FrameRendered = false;
  function tick() {
    const now = performance.now();
    if (window.__traceViewerV2FrameRendered) {
      window.__traceViewerV2FrameRendered = false;
      quietStart = now;
    }
    if (now - quietStart >= quietMs) {
      resolve(true);
      return;
    }
    if (now >= deadline) {
      reject(new Error(
          `Trace Viewer V2 WebGPU frames did not settle within ${timeoutMs}ms`
      ));
      return;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})"""


def _wait_for_webgpu_frames_settled(
    page: Page, quiet_ms: int = 300, timeout_ms: int = 15000
) -> None:
  """Waits until no WebGPU frame is rendered for `quiet_ms` over rAF ticks."""
  page.evaluate(_WAIT_FOR_WEBGPU_QUIET_JS, [quiet_ms, timeout_ms])


def _assert_matches_golden(page: Page, golden_name: str) -> None:
  """Compares a stabilized Trace Viewer screenshot against its golden PNG."""
  golden_path = _GOLDENS_DIR / golden_name
  trace_root = page.locator("trace-viewer, trace-viewer-container").first
  actual_bytes = trace_root.screenshot(
      animations="disabled",
      caret="hide",
      scale="css",
  )
  if os.environ.get("XPROF_UPDATE_GOLDENS") == "1":
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_bytes(actual_bytes)
    return
  assert golden_path.is_file(), (
      f"Golden screenshot missing: {golden_path}. Re-run with"
      " XPROF_UPDATE_GOLDENS=1 to generate it."
  )
  expected_bytes = golden_path.read_bytes()
  diff = sxs_diff_engine.SxsDiffEngine(
      approved_manifest_path=""
  ).compute_visual_diff(expected_bytes, actual_bytes)
  if (
      diff.dimension_mismatch is not None
      or diff.diff_ratio > sxs_diff_engine.MAX_VISUAL_DIFF_RATIO
  ):
    if out_dir := ui_helpers.resolve_artifacts_dir():
      out_path = pathlib.Path(out_dir)
      out_path.mkdir(parents=True, exist_ok=True)
      (out_path / f"actual_{golden_name}").write_bytes(actual_bytes)
      if diff.heatmap_png_bytes:
        (out_path / f"diff_{golden_name}").write_bytes(diff.heatmap_png_bytes)
    raise AssertionError(
        f"Visual mismatch against {golden_name}:"
        f" dimension_mismatch={diff.dimension_mismatch},"
        f" diff_pixels={diff.diff_pixels}/{diff.total_pixels}"
        f" ({diff.diff_ratio:.4%})"
    )


def test_trace_viewer_mounts_canvas(
    page: Page,
    server_url: str,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Trace Viewer V2 renders non-blank offscreen WebGPU frames."""
  # V2 needs its script from the server and a WebGPU adapter in the browser.
  # Both are checked before the app loads, so a skip leaves no console errors.
  v2_script = f"{server_url}/data/plugin/profile/trace_viewer_v2.js"
  if not page.request.get(v2_script).ok:
    pytest.skip("server does not serve Trace Viewer V2")
  page.goto(v2_script)
  expect(page).to_have_url(v2_script)
  if not page.evaluate("async () => !!(await navigator.gpu?.requestAdapter())"):
    pytest.skip("browser has no WebGPU adapter for Trace Viewer V2")
  page.set_viewport_size({"width": 1280, "height": 800})
  page.add_init_script(_TRACE_VIEWER_V2_OFFSCREEN_INIT_SCRIPT)
  open_tool("tpu-training", "trace_viewer", use_trace_viewer_v2="true")
  expect(page).to_have_url(
      re.compile(r"[?&]use_trace_viewer_v2=true(?:[&#]|$)"), timeout=15000
  )

  canvas = page.locator("canvas#canvas:visible")
  expect(canvas).to_be_visible(timeout=20000)
  expect(page.locator(".loading-overlay")).to_be_hidden(timeout=30000)
  bbox = canvas.bounding_box()
  assert bbox and bbox["width"] > 0 and bbox["height"] > 0

  page.wait_for_function(
      f"({_CANVAS_DISTINCT_COLORS_JS})() >= 4", timeout=30000
  )
  distinct_colors = page.evaluate(_CANVAS_DISTINCT_COLORS_JS)
  assert distinct_colors >= 4, (
      f"Expected rendered Trace Viewer V2 canvas, got {distinct_colors}"
      " distinct colors"
  )
  _wait_for_webgpu_frames_settled(page)
  _assert_matches_golden(page, "trace_viewer_v2_default.png")
  initial_canvas_height = page.evaluate(
      "() => document.getElementById('canvas').height"
  )

  search_input = page.locator("input[placeholder='Search events']")
  expect(search_input).to_be_visible(timeout=10000)
  with page.expect_response(
      lambda response: "search_prefix=train" in response.url and response.ok,
      timeout=15000,
  ):
    search_input.fill("train")
  page.evaluate("() => { window.__traceViewerV2FrameRendered = false; }")
  search_input.press("Enter")
  page.wait_for_function(
      "() => window.__traceViewerV2FrameRendered === true", timeout=30000
  )
  result_count = page.locator(".search-result-count")
  expect(result_count).to_have_text(
      re.compile(r"\d+\s+of\s+\d+"), timeout=10000
  )
  expect(page.locator(".incremental-loading")).to_be_hidden(timeout=15000)
  expect(page.locator(".drawer")).to_contain_text("train", timeout=10000)
  expect(
      page.locator(".drawer .cross-tool-links a").first
  ).to_be_visible(timeout=15000)
  page.wait_for_function(
      "prevHeight => { const c = document.getElementById('canvas');"
      " return !!c && c.height > 0 && c.height < prevHeight; }",
      arg=initial_canvas_height,
      timeout=15000,
  )
  _wait_for_webgpu_frames_settled(page)
  # Opening the details drawer shrinks the canvas via ResizeObserver, which
  # calls Application::Resize -> MainLoop() once. Dear ImGui computes
  # child-window ScrollbarY from the previous frame's height, so trigger
  # Emscripten's OnResize -> RequestRedraw() to render the second post-resize
  # frame deterministically.
  page.evaluate(
      "() => { window.__traceViewerV2FrameRendered = false;"
      " window.dispatchEvent(new UIEvent('resize')); }"
  )
  page.wait_for_function(
      "() => window.__traceViewerV2FrameRendered === true", timeout=15000
  )
  _wait_for_webgpu_frames_settled(page)
  _assert_matches_golden(page, "trace_viewer_v2_search.png")
  assert_healthy(page, browser_errors, "trace_viewer_v2")


def test_trace_viewer_lifecycle_teardown(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies navigating away from Trace Viewer cleanly tears down iframe."""
  open_tool("tpu-training", "trace_viewer")
  trace_el = page.locator(
      "iframe, .trace-viewer-container, #filter-bar"
  ).first
  expect(trace_el).to_be_visible(timeout=20000)
  bbox = trace_el.bounding_box()
  assert bbox and bbox["width"] > 0 and bbox["height"] > 0

  # Switch to Op Profile via UI dropdown
  switch_tool(page, "Op Profile")
  expect(page.locator("op-profile, op-profile-base").first).to_be_visible(
      timeout=20000
  )

  # Verify trace viewer iframe is destroyed
  expect(page.locator("trace-viewer iframe, iframe")).to_have_count(0)
  assert_healthy(page, browser_errors, "trace_viewer_lifecycle_teardown")


def test_tool_switching_cleanup(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies switching tools cleans up previously mounted views via UI."""
  open_tool("tpu-training", "overview_page")
  expect(
      page.locator("overview-page mat-card, overview-viewer mat-card").first
  ).to_be_visible(timeout=20000)

  switch_tool(page, "Op Profile")
  expect(page.locator("op-profile, op-profile-base").first).to_be_visible(
      timeout=20000
  )
  expect(page.locator("overview-page, overview-viewer")).to_have_count(0)

  switch_tool(page, "Memory Viewer")
  expect(page.locator("memory-viewer, memory-profile").first).to_be_visible(
      timeout=20000
  )
  expect(page.locator("op-profile, op-profile-base")).to_have_count(0)
  assert_healthy(page, browser_errors, "tool_switching_cleanup")


def test_memory_viewer_shows_the_selected_module(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Memory Viewer reloads its summary for the selected module."""
  open_tool("tpu-training", "memory_viewer")
  summary = page.locator("memory-viewer-main")
  # Memory Viewer opens on the first module, not the one picked below.
  expect(summary).to_contain_text("Module Name: jit__where(", timeout=20000)

  select_module(page, "jit_train_step")
  expect(summary).to_contain_text("Module Name: jit_train_step(", timeout=20000)
  assert_healthy(page, browser_errors, "memory_viewer_module_selection")


def test_input_pipeline_analysis_deep_components(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Input Pipeline Analysis mounts summary, charts, and details."""
  open_tool("tpu-training", "input_pipeline_analyzer")

  pipeline_comp = page.locator("input-pipeline")
  expect(pipeline_comp).to_be_visible(timeout=20000)

  # 1. Summary conclusion
  summary = pipeline_comp.locator("analysis-summary")
  expect(summary).to_be_visible(timeout=10000)
  conclusion = summary.locator(".summary-conclusion")
  expect(conclusion).to_be_visible(timeout=10000)
  expect(conclusion).to_contain_text(re.compile(r"input-bound", re.IGNORECASE))

  # 2. Device-side analysis statistics and charts
  device_detail = pipeline_comp.locator("device-side-analysis-detail")
  expect(device_detail).to_be_visible(timeout=10000)
  expect(device_detail).to_contain_text(
      re.compile(r"Average:\s*\d+(\.\d+)?\s*ms")
  )
  area_chart = device_detail.locator("chart[charttype='AreaChart']")
  expect(area_chart).to_be_visible(timeout=20000)
  area_svg = area_chart.locator("svg").first
  expect(area_svg).to_be_visible(timeout=10000)
  bbox = area_svg.bounding_box()
  assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0

  # 3. Max infeed detail table and Host-side analysis detail
  max_infeed = pipeline_comp.locator("max-infeed-detail")
  expect(max_infeed).to_be_visible(timeout=10000)
  infeed_table = max_infeed.locator(".table, table")
  expect(infeed_table.first).to_be_visible(timeout=10000)
  expect(infeed_table.first.locator("td, th").first).to_be_visible(timeout=5000)

  host_detail = pipeline_comp.locator("host-side-analysis-detail")
  expect(host_detail).to_be_visible(timeout=10000)
  expect(host_detail).to_contain_text("Host-side analysis details")
  assert_healthy(page, browser_errors, "input_pipeline_deep_components")


_SYNTHETIC_HOST_OP_TABLES: tuple[dict[str, object], ...] = (
    {
        "p": {
            "num_host_op_tables": "1",
            "valid_host_ops": "IteratorGetNext",
            "hostnames": "tpu-worker-0",
            "values": "All-cores",
        },
        "cols": [],
        "rows": [],
    },
    {
        "p": {
            "hostop": "IteratorGetNext",
            "hostname": "tpu-worker-0",
            "value": "All-cores",
        },
        "cols": [
            {
                "id": "tpuStepNumber",
                "label": "TPU Step Number",
                "type": "number",
            },
            {
                "id": "core0",
                "label": "tpu-worker-0:0",
                "type": "number",
            },
        ],
        "rows": [
            {"c": [{"v": 1}, {"v": 2}]},
            {"c": [{"v": 2}, {"v": 3}]},
        ],
    },
)


def _is_host_op_table(tbl: object) -> bool:
  """Returns whether `tbl` is a host-op meta or step-analysis table."""
  props = tbl.get("p") if isinstance(tbl, dict) else None
  return isinstance(props, dict) and (
      "num_host_op_tables" in props or "hostop" in props
  )


def _fulfill_input_pipeline_route(
    route: Route, *, inject_host_op_tables: bool
) -> None:
  """Fulfills an Input Pipeline `/data` route with stripped or synthetic host-ops."""
  resp = route.fetch()
  payload = resp.json()
  if isinstance(payload, list):
    payload = [tbl for tbl in payload if not _is_host_op_table(tbl)]
    if inject_host_op_tables:
      payload.extend(_SYNTHETIC_HOST_OP_TABLES)
  route.fulfill(
      status=resp.status,
      content_type="application/json",
      body=json.dumps(payload),
  )


def _resolve_session_switch_runs(
    logdir: str,
    resolve_run: Callable[[str], str],
    scenario: str,
) -> tuple[str, str]:
  """Resolves `(tpu_run, target_run)` for a host-op session-switch scenario."""
  tpu_run = resolve_run("tpu-training")
  if scenario == "gpu":
    if tpu_run == "gpu-training" or not os.path.exists(
        os.path.join(logdir, "gpu-training")
    ):
      pytest.skip("Requires distinct TPU and gpu-training fixtures in logdir")
    return tpu_run, "gpu-training"

  for candidate in ("v6e-4-training", "multi-host"):
    if candidate != tpu_run and os.path.exists(os.path.join(logdir, candidate)):
      return tpu_run, candidate
  pytest.skip("No secondary TPU fixture present in logdir")


def _make_input_pipeline_route_matcher(
    runs: set[str],
) -> Callable[[str], bool]:
  """Returns a URL predicate matching Input Pipeline `/data` for `runs`."""

  def _matches(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if not parsed.path.endswith("/data/plugin/profile/data"):
      return False
    params = urllib.parse.parse_qs(parsed.query)
    run = (params.get("run") or [""])[0]
    return run in runs and params.get("tag") == ["input_pipeline_analyzer"]

  return _matches


def _assert_input_pipeline_run_url(page: Page, run: str) -> None:
  """Asserts that the active URL targets `run` on Input Pipeline Analysis."""
  expect(page).to_have_url(
      re.compile(rf"[?&]run={re.escape(run)}\b"), timeout=15000
  )
  expect(page).to_have_url(
      re.compile(r"[?&]tag=input_pipeline_analyzer\b"), timeout=15000
  )


@pytest.mark.parametrize("scenario", ["zero_table_tpu", "gpu"])
def test_input_pipeline_host_op_tables_reset_on_session_switch(
    page: Page,
    server_url: str,
    logdir: str,
    resolve_run: Callable[[str], str],
    browser_errors: BrowserErrors,
    scenario: str,
) -> None:
  """Verifies Host-vs-TPU step analysis hides on 0-table or GPU runs."""
  tpu_run, target_run = _resolve_session_switch_runs(
      logdir, resolve_run, scenario
  )

  def _handle_host_op_route(route: Route) -> None:
    params = urllib.parse.parse_qs(
        urllib.parse.urlsplit(route.request.url).query
    )
    _fulfill_input_pipeline_route(
        route,
        inject_host_op_tables=(params.get("run") or [""])[0] == tpu_run,
    )

  intercepted_runs = (
      {tpu_run, target_run} if scenario == "zero_table_tpu" else {tpu_run}
  )
  route_matcher = _make_input_pipeline_route_matcher(intercepted_runs)
  page.route(route_matcher, _handle_host_op_route)
  try:
    # Keep `run_path=logdir` instead of `build_tool_url` (which sets
    # `session_path` and prevents multi-run `select_session` switching).
    query = urllib.parse.urlencode({
        "run_path": logdir,
        "run": tpu_run,
        "tag": "input_pipeline_analyzer",
    })
    page.goto(
        f"{server_url.rstrip('/')}/?{query}",
        wait_until="domcontentloaded",
    )
    host_op_div = page.locator("host-op > div")
    expect(host_op_div).to_be_visible(timeout=20000)
    expect(host_op_div).to_contain_text("Host-vs-TPU step analysis")

    select_session(page, target_run)
    _assert_input_pipeline_run_url(page, target_run)
    expect(page.locator("input-pipeline")).to_be_visible(timeout=15000)
    expect(page.locator("host-op")).to_be_attached(timeout=15000)
    expect(host_op_div).to_be_hidden(timeout=15000)

    select_session(page, tpu_run)
    _assert_input_pipeline_run_url(page, tpu_run)
    expect(host_op_div).to_be_visible(timeout=15000)
    expect(host_op_div).to_contain_text("Host-vs-TPU step analysis")

    assert_healthy(
        page,
        browser_errors,
        f"input_pipeline_host_op_session_switch_{scenario}",
    )
  finally:
    page.unroute(route_matcher, _handle_host_op_route)


def test_op_profile_interactive_toggles(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Op Profile interactive controls and slide toggles update state."""
  open_tool("tpu-training", "op_profile")

  op_profile = page.locator("op-profile, op-profile-base").first
  expect(op_profile).to_be_visible(timeout=20000)

  # 1. Exclude Idle slide toggle
  exclude_idle_control = op_profile.locator(".control:has-text('Exclude Idle')")
  expect(exclude_idle_control).to_be_visible(timeout=10000)
  switch_btn = exclude_idle_control.locator("button[role='switch']")
  expect(switch_btn).to_be_visible(timeout=10000)
  initial_state = switch_btn.get_attribute("aria-checked")
  expected_next = "false" if initial_state == "true" else "true"
  switch_btn.click()
  expect(switch_btn).to_have_attribute(
      "aria-checked", expected_next, timeout=5000
  )

  # 2. Invariant health verification
  assert_healthy(page, browser_errors, "op_profile_interactive_toggles")


def test_op_profile_serving_metadata_chips(
    page: Page,
    server_url: str,
    logdir: str,
    tmp_path: pathlib.Path,
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Op Profile renders model and batch size chips on serving runs."""
  serving_dir = ensure_inference_serving_run(logdir, tmp_path)
  page.goto(
      build_tool_url(server_url, str(serving_dir), "tpu-serving", "op_profile"),
      wait_until="domcontentloaded",
  )

  op_profile = page.locator("op-profile, op-profile-base").first
  expect(op_profile).to_be_visible(timeout=20000)

  serving_badge = op_profile.locator("op-table-entry .serving-badge").first
  expect(serving_badge).to_be_visible(timeout=15000)
  expect(serving_badge).to_have_text("BS 8 \u2022 Model: ranking_model:1")

  expand_op_profile_row(page, "main")
  expect(page.locator("op-details .info-header-subheader")).to_have_text(
      "Program"
  )
  serving_entries = page.locator("op-details .serving-entry")
  expect(serving_entries).to_have_count(2, timeout=10000)
  expect(serving_entries.nth(0)).to_have_text("Model: /models/ranking_model:1")
  expect(serving_entries.nth(1)).to_have_text("Batch size: 8")
  assert_healthy(page, browser_errors, "op_profile_serving_metadata_chips")


def test_hlo_stats_chart_expansion(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies HLO Op Stats Chart Section expansion renders pie charts."""
  open_tool("tpu-training", "hlo_stats")

  expect(
      page.locator("main-page mat-sidenav-content > div.full-height")
  ).to_be_visible(timeout=20000)
  hlo_comp = page.locator("hlo-stats").first
  expect(hlo_comp).to_be_visible(timeout=20000)

  # 1. Chart Section starts expanded (showChartSection = true); verify toggle
  # collapses and re-expands cleanly with rendered PieChart SVGs.
  header = hlo_comp.locator(
      "mat-expansion-panel-header:has-text('Chart Section')"
  )
  expect(header).to_be_visible(timeout=10000)
  expect(header).to_have_attribute("aria-expanded", "true", timeout=10000)
  header.click()
  expect(header).to_have_attribute("aria-expanded", "false", timeout=10000)
  header.click()
  expect(header).to_have_attribute("aria-expanded", "true", timeout=10000)

  pie_chart = hlo_comp.locator("chart[charttype='PieChart']").first
  expect(pie_chart).to_be_visible(timeout=20000)
  svg = pie_chart.locator("svg").first
  expect(svg).to_be_visible(timeout=15000)
  bbox = svg.bounding_box()
  assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0

  # 2. Invariant health verification
  assert_healthy(page, browser_errors, "hlo_stats_chart_expansion")


def test_framework_op_stats_idle_toggle_and_table_rendering(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Framework Op Stats charts, table, and idle toggle behavior."""
  open_tool("tpu-training", "framework_op_stats")

  framework_comp = page.locator("framework-op-stats").first
  expect(framework_comp).to_be_visible(timeout=20000)

  pie = framework_comp.locator("chart[charttype='PieChart']").first
  expect(pie).to_be_visible(timeout=20000)
  svg = pie.locator("svg").first
  expect(svg).to_be_visible(timeout=15000)
  stats_tbl = framework_comp.locator("stats-table").first
  expect(stats_tbl).to_be_visible(timeout=10000)
  rows = stats_tbl.locator("table tbody tr, tr:has(td)")
  expect(rows.first).to_be_visible(timeout=10000)

  # 1. Idle toggle menu interaction (verify active Yes state before reverting)
  idle_rows = stats_tbl.locator("tr:has-text('IDLE')")
  initial_idle_count = idle_rows.count()
  idle_btn = framework_comp.locator(".idle-button-container button").first
  expect(idle_btn).to_be_visible(timeout=10000)

  idle_btn.click()
  enabled_item = page.locator("button.mat-mdc-menu-item:not([disabled])").first
  expect(enabled_item).to_be_visible(timeout=5000)
  target_text = enabled_item.inner_text().strip()
  enabled_item.click()
  expect(idle_btn).to_contain_text(target_text, timeout=5000)
  expect(idle_rows).not_to_have_count(initial_idle_count, timeout=10000)
  expect(svg).to_be_visible(timeout=15000)
  toggled_bbox = svg.bounding_box()
  assert (
      toggled_bbox is not None
      and toggled_bbox["width"] > 0
      and toggled_bbox["height"] > 0
  )
  expect(rows.first).to_be_visible(timeout=10000)
  assert bool(rows.first.inner_text().strip())

  idle_btn.click()
  return_item = page.locator("button.mat-mdc-menu-item:not([disabled])").first
  expect(return_item).to_be_visible(timeout=5000)
  return_text = return_item.inner_text().strip()
  return_item.click()
  expect(idle_btn).to_contain_text(return_text, timeout=5000)
  expect(idle_rows).to_have_count(initial_idle_count, timeout=10000)

  # 2. Device and Host pie charts rendering
  expect(svg).to_be_visible(timeout=15000)
  bbox = svg.bounding_box()
  assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0

  # 3. Stats table rows rendering
  expect(stats_tbl).to_be_visible(timeout=10000)
  expect(rows.first).to_be_visible(timeout=10000)
  assert bool(rows.first.inner_text().strip())

  # 4. Invariant health verification
  assert_healthy(page, browser_errors, "framework_op_stats_idle_toggle")


def test_memory_profile_interactive_memory_id_and_timeline(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Memory Profile memory ID selector updates timeline and summary."""
  open_tool("tpu-training", "memory_profile")

  mem_comp = page.locator("memory-viewer, memory-profile").first
  expect(mem_comp).to_be_visible(timeout=20000)

  # 1. Summary card and Memory ID selector rendering
  mem_id_selector = page.locator("#memory-id-selector")
  expect(mem_id_selector).to_be_visible(timeout=10000)
  expect(mem_id_selector).to_contain_text("Memory ID", timeout=5000)

  summary = mem_comp.locator("memory-profile-summary").first
  expect(summary).to_be_visible(timeout=15000)
  expect(summary).to_contain_text("Memory Capacity", timeout=10000)
  expect(summary).to_contain_text("Lifetime Peak Heap Usage", timeout=5000)

  # 2. Timeline graph rendering
  timeline = mem_comp.locator("memory-timeline-graph").first
  expect(timeline).to_be_visible(timeout=15000)
  timeline_chart = timeline.locator("chart, svg, canvas").first
  expect(timeline_chart).to_be_visible(timeout=15000)
  bbox = timeline_chart.bounding_box()
  assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0

  # 3. Interactive non-default memory ID dropdown selection
  mem_select = page.locator("#memory-id-selector mat-select")
  expect(mem_select).to_be_visible(timeout=10000)
  initial_summary = summary.inner_text()
  select_memory_id(page, "1")
  expect(summary).not_to_have_text(initial_summary, timeout=10000)
  expect(summary).to_contain_text("Memory Capacity", timeout=10000)
  expect(timeline_chart).to_be_visible(timeout=15000)

  # 4. Breakdown table rendering
  breakdown = mem_comp.locator("memory-breakdown-table").first
  expect(breakdown).to_be_visible(timeout=10000)
  expect(breakdown).to_contain_text("Memory Breakdown Table", timeout=5000)

  # 5. Invariant health verification
  assert_healthy(page, browser_errors, "memory_profile_interactive_controls")


def test_roofline_model_program_analysis_scatter_and_table(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Roofline Model Program-Level scatter plot and summary table."""
  open_tool("tpu-training", "roofline_model")

  roofline = page.locator("roofline-model, .roofline-container").first
  expect(roofline).to_be_visible(timeout=20000)

  # 1. Program-level analysis scatter chart
  prog_analysis = roofline.locator("program-level-analysis")
  expect(prog_analysis).to_be_visible(timeout=20000)
  scatter_svg = (
      prog_analysis.locator("chart[charttype='ScatterChart'] svg").first
  )
  expect(scatter_svg).to_be_visible(timeout=20000)
  bbox = scatter_svg.bounding_box()
  assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0

  # 2. Program-level data table rendering
  table = prog_analysis.locator("table").first
  expect(table).to_be_visible(timeout=10000)
  expect(table.locator("td, th").first).to_be_visible(timeout=5000)

  # 3. Invariant health verification
  assert_healthy(page, browser_errors, "roofline_model_program_analysis")


def test_pod_viewer_step_breakdown_rendering(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Pod Viewer renders step breakdown bar chart and controls."""
  with enabling_run_tool(page, "pod_viewer"):
    open_tool("tpu-training", "pod_viewer")
    comp = page.locator("pod-viewer")
    expect(comp).to_be_visible(timeout=20000)
    expect(comp).to_contain_text("Pod Viewer", timeout=10000)
    expect(comp).to_contain_text("Step breakdown", timeout=10000)
    svg = comp.locator("stack-bar-chart svg").first
    expect(svg).to_be_visible(timeout=15000)
    bbox = svg.bounding_box()
    assert bbox is not None and bbox["width"] > 0 and bbox["height"] > 0
    assert_healthy(page, browser_errors, "pod_viewer")


def test_events_db_shows_query_instructions(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Events DB exports the run and shows how to query the files."""
  open_tool("tpu-training", "events_db")

  # The page shows the steps once the backend has written the Parquet files.
  ready = page.locator("events-db [data-test-id='events-db-ready']")
  expect(ready).to_be_visible(timeout=60000)
  expect(
      ready.locator("[data-test-id='trace-events-section'] h3")
  ).to_have_text(["1. Run the example queries", "2. Write your own queries"])
  expect(ready.locator("[data-test-id='events-db-status']")).to_contain_text(
      re.compile(r"(\d+)/\1 hosts? exported to Apache Parquet")
  )

  # The command queries the Parquet files at the path that the page shows.
  path = ready.locator("[data-test-id='parquet-path']").inner_text()
  assert path.endswith(".events.parquet"), path
  expect(ready.locator("[data-test-id='duckdb-command']")).to_contain_text(
      f"read_parquet('{path}'"
  )
  expect(
      ready.locator("[data-test-id='perf-counter-section']")
  ).to_have_count(0)
  expect(ready.locator("footer a")).to_have_count(2)
  assert_healthy(page, browser_errors, "events_db")


def test_events_db_shows_perf_counters_when_present(
    page: Page,
    server_url: str,
    tmp_path: pathlib.Path,
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Events DB shows performance counter queries when counters exist."""
  # A synthesized trace keeps this test independent of the staged demo runs.
  run_dir = tmp_path / "perf-counters"
  ui_helpers.write_perf_counters_trace(run_dir / "host-0.xplane.pb")
  page.goto(
      build_tool_url(server_url, str(run_dir), run_dir.name, "events_db"),
      wait_until="domcontentloaded",
  )

  ready = page.locator("events-db [data-test-id='events-db-ready']")
  expect(ready).to_be_visible(timeout=60000)

  section = ready.locator("[data-test-id='perf-counter-section']")
  expect(section).to_be_visible(timeout=10000)
  expect(section.locator("mat-panel-title")).to_have_text(
      "Performance Counters"
  )
  header = section.locator("mat-expansion-panel-header")
  expect(header).to_have_attribute("aria-expanded", "false")
  header.click()
  expect(header).to_have_attribute("aria-expanded", "true")
  expect(section.locator("h3")).to_have_text(
      ["1. Run the example queries", "2. Write your own queries"]
  )
  perf_path_el = section.locator("[data-test-id='perf-counter-parquet-path']")
  expect(perf_path_el).to_be_visible(timeout=10000)
  perf_path = perf_path_el.inner_text()
  assert perf_path.endswith(".perf_counters.parquet"), perf_path
  expect(
      section.locator("[data-test-id='perf-counter-duckdb-command']")
  ).to_contain_text(f"read_parquet('{perf_path}'")
  expect(ready.locator("[data-test-id='hlo-ops-section']")).to_have_count(0)
  assert_healthy(page, browser_errors, "events_db_perf_counters")


def test_events_db_shows_hlo_ops_when_present(
    page: Page,
    server_url: str,
    tmp_path: pathlib.Path,
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Events DB shows HLO ops metadata queries when HLO ops exist."""
  # A synthesized trace keeps this test independent of the staged demo runs.
  run_dir = tmp_path / "hlo-ops"
  ui_helpers.write_hlo_ops_trace(run_dir / "host-0.xplane.pb")
  page.goto(
      build_tool_url(server_url, str(run_dir), run_dir.name, "events_db"),
      wait_until="domcontentloaded",
  )

  ready = page.locator("events-db [data-test-id='events-db-ready']")
  expect(ready).to_be_visible(timeout=60000)
  events_path = ready.locator("[data-test-id='parquet-path']").inner_text()

  section = ready.locator("[data-test-id='hlo-ops-section']")
  expect(section).to_be_visible(timeout=10000)
  expect(section.locator("mat-panel-title")).to_have_text("HLO Ops Metadata")
  header = section.locator("mat-expansion-panel-header")
  expect(header).to_have_attribute("aria-expanded", "false")
  header.click()
  expect(header).to_have_attribute("aria-expanded", "true")
  expect(section.locator("h3")).to_have_text(
      ["1. Run the example queries", "2. Write your own queries"]
  )
  hlo_path_el = section.locator("[data-test-id='hlo-ops-parquet-path']")
  expect(hlo_path_el).to_be_visible(timeout=10000)
  hlo_path = hlo_path_el.inner_text()
  assert hlo_path.endswith("all-hosts.hlo_ops.parquet"), hlo_path
  command = section.locator("[data-test-id='hlo-ops-duckdb-command']")
  expect(command).to_contain_text(f"read_parquet('{hlo_path}')")
  expect(command).to_contain_text(f"read_parquet('{events_path}'")
  expect(ready.locator("[data-test-id='perf-counter-section']")).to_have_count(
      0
  )
  assert_healthy(page, browser_errors, "events_db_hlo_ops")


def test_static_kernel_viewer_rail_and_empty_state(
    page: Page,
    server_url: str,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Static Kernel Viewer mounts its HLO Ops rail and empty state."""
  # Static Kernel Viewer mounts the WebGPU timeline container even on an empty
  # kernel list. Probe WebGPU support on a non-app endpoint so headless hosts
  # without a GPU adapter (such as macOS VMs) forgive only the expected
  # missing-adapter log while still catching all other console/DOM errors.
  probe_url = f"{server_url}/data/plugin/profile/runs"
  page.goto(probe_url)
  expect(page).to_have_url(probe_url)
  has_webgpu = bool(
      page.evaluate("async () => !!(await navigator.gpu?.requestAdapter())")
  )
  if has_webgpu:
    webgpu_ctx = contextlib.nullcontext()
  else:
    webgpu_ctx = browser_errors.ignoring(
        "WebGPU cannot be initialized",
        "WebGPU is not supported",
        "Failed to initialize Trace Viewer V2 WASM module",
        url_pattern="kernel_viewer",
    )

  list_re = re.compile(
      r".*/data/plugin/profile/data.*[?&]tag=kernel_viewer\b.*"
      r"[?&]request_type=list\b.*"
  )

  def _fulfill_kernel_list(route: Route) -> None:
    route.fulfill(
        status=200,
        content_type="application/json",
        body='{"hlo_modules": [], "module_kernels": {}, "kernels": []}',
    )

  page.route(list_re, _fulfill_kernel_list)
  try:
    with webgpu_ctx:
      with enabling_run_tool(page, "kernel_viewer"):
        open_tool("tpu-training", "kernel_viewer")
        rail = page.locator("nav.kernel-rail")
        expect(rail).to_be_visible(timeout=20000)
        expect(rail).to_contain_text("HLO Ops", timeout=10000)
        expect(rail).to_contain_text(
            "No HLO ops in this profile", timeout=10000
        )
        assert_healthy(page, context="static_kernel_viewer")
    browser_errors.assert_clean("static_kernel_viewer")
  finally:
    page.unroute(list_re, _fulfill_kernel_list)


def test_megascale_perfetto_fetches_trace_and_handshakes_iframe(
    page: Page,
    open_tool: Callable[..., str],
    browser_errors: BrowserErrors,
) -> None:
  """Verifies Megascale Perfetto fetches trace bytes and posts to Perfetto."""
  stub_html = (
      "<!DOCTYPE html><html><body><script>"
      "window.addEventListener('message', (e) => {"
      "  if (e.data === 'PING') e.source.postMessage('PONG', '*');"
      "  else if (e.data && e.data.perfetto && e.data.perfetto.buffer) {"
      "    document.body.dataset.traceBytes ="
      " String(e.data.perfetto.buffer.byteLength);"
      "  }"
      "});"
      "</script>Perfetto Stub</body></html>"
  )
  perfetto_re = re.compile(r"^https://ui\.perfetto\.dev(?:/|\?|$).*")

  def _fulfill_perfetto(route: Route) -> None:
    route.fulfill(status=200, content_type="text/html", body=stub_html)

  page.route(perfetto_re, _fulfill_perfetto)
  try:
    with enabling_run_tool(page, "megascale_perfetto"):
      open_tool("megascale-2host", "megascale_perfetto", host="mega-node-0")
      iframe = page.locator("megascale-perfetto iframe#perfetto-page")
      expect(iframe).to_be_visible(timeout=20000)
      frame_body = page.frame_locator("iframe#perfetto-page").locator("body")
      expect(frame_body).to_have_attribute(
          "data-trace-bytes", re.compile(r"^[1-9]\d*$"), timeout=20000
      )
      assert_healthy(page, browser_errors, "megascale_perfetto")
  finally:
    page.unroute(perfetto_re, _fulfill_perfetto)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Upstream XProf flex `.row` in framework-op-stats and hlo-stats lacks"
        " flex-wrap and overflows mat-sidenav-content at 1280px desktop width."
        " (perf-counters only overflows in internal builds; Copybara strips its"
        " extra Host and Show Zero Values controls in OSS.)"
    ),
)
@pytest.mark.parametrize(
    "run_name,tag",
    [
        ("tpu-training", "framework_op_stats"),
        ("tpu-training", "hlo_stats"),
    ],
)
def test_desktop_chart_rows_fit_content_pane(
    page: Page,
    open_tool: Callable[..., str],
    run_name: str,
    tag: str,
) -> None:
  """Tracks 1280px desktop horizontal overflow in unwrapped flex rows."""
  page.set_viewport_size({"width": 1280, "height": 900})
  open_tool(run_name, tag)
  expect(page.locator("framework-op-stats, hlo-stats").first).to_be_visible(
      timeout=20000
  )
  expect(
      page.locator("chart svg, .google-visualization-table").first
  ).to_be_visible(timeout=20000)
  assert not check_no_horizontal_overflow(
      page, check_content_pane=True, allowed_overflow_selectors=()
  )
