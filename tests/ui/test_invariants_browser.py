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
"""Real-Chromium DOM/layout invariant and SxS report interaction tests."""

import io
import json
import os
import pathlib

from PIL import Image
from playwright.sync_api import expect
from playwright.sync_api import Page

from tests.ui import invariants
from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import check_no_horizontal_overflow
from tests.ui.invariants import check_no_sidenav_overlap
from tests.ui.invariants import run_cell_invariants
from tests.ui.invariants import run_dom_invariants
from tests.ui.sxs_diff_engine import SxsDiffEngine
from tests.ui.sxs_report_generator import generate_sxs_html_report


def _png_bytes(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
  """Creates solid-color PNG bytes of `size`."""
  img = Image.new("RGB", size, color)
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return buf.getvalue()


def test_dom_and_cell_invariants_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies DOM, MDC table/card, and cell invariants in real Chromium."""
  page.set_content("""
    <html><body>
      <div class="mat-mdc-card">Healthy Card</div>
      <svg width="120" height="60"><rect width="80" height="40"/></svg>
      <svg width="0" height="0" style="visibility: hidden"></svg>
      <div role="table" class="mat-mdc-table">
        <div role="row" class="mat-mdc-header-row">
          <div role="columnheader" class="mat-mdc-header-cell">Self %</div>
          <div role="columnheader" class="mat-mdc-header-cell">% Diff</div>
          <div role="columnheader" class="mat-mdc-header-cell">Time</div>
        </div>
        <div role="row" class="mat-mdc-row">
          <div role="cell" class="mat-mdc-cell">42.5%</div>
          <div role="cell" class="mat-mdc-cell">+240.0%</div>
          <div role="cell" class="mat-mdc-cell">12.4 ms</div>
        </div>
      </div>
    </body></html>
  """)
  assert not run_dom_invariants(page)
  assert not run_cell_invariants(page)

  page.set_content("""
    <html><body>
      <div class="mat-mdc-card">   </div>
      <svg style="width: 0px; height: 40px; display: block"></svg>
      <div class="mat-mdc-snack-bar-container">Backend unavailable</div>
      <main-page><mat-sidenav-content>
        <div class="hidden-content"></div>
      </mat-sidenav-content></main-page>
      <table>
        <thead><tr><th colspan="2">Group</th><th>Duration</th></tr></thead>
        <tbody><tr><td>op</td><td>115.0%</td><td>-3.5 ms</td></tr></tbody>
      </table>
    </body></html>
  """)
  dom_v = run_dom_invariants(page)
  assert any("collapsed geometry" in v for v in dom_v)
  assert any("unexpectedly empty" in v for v in dom_v)
  assert any("Backend unavailable" in v for v in dom_v)
  assert any("hidden-content" in v for v in dom_v)
  cell_v = run_cell_invariants(page)
  assert any("115.0%" in v for v in cell_v)
  assert any("-3.5" in v for v in cell_v)
  browser_errors.assert_clean("dom_and_cell_invariants")


def test_layout_overflow_and_sidenav_overlap_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies content-pane overflow exemptions and sidenav overlap detection."""
  page.set_viewport_size({"width": 1280, "height": 900})
  page.set_content("""
    <html><body style="margin: 0">
      <mat-sidenav-container style="display: flex; width: 1280px">
        <mat-sidenav class="mat-drawer-side mat-drawer-opened"
            style="width: 260px; flex-shrink: 0">Nav</mat-sidenav>
        <mat-sidenav-content id="pane"
            style="width: 1020px; overflow-x: auto; display: block">
          <div style="overflow-x: auto; width: 100%">
            <table style="width: 1800px"><tr><td>Wide table</td></tr></table>
          </div>
        </mat-sidenav-content>
      </mat-sidenav-container>
    </body></html>
  """)
  assert not check_no_sidenav_overlap(page)
  assert not check_no_horizontal_overflow(page, check_content_pane=True)

  page.set_content("""
    <html><body style="margin: 0">
      <mat-sidenav-container
          style="position: relative; display: block; width: 1280px">
        <mat-sidenav class="mat-drawer-side mat-drawer-opened"
            style="position: absolute; left: 0; width: 300px; height: 400px">
          Nav
        </mat-sidenav>
        <mat-sidenav-content id="pane"
            style="display: block; margin-left: 100px; width: 900px;
                   overflow-x: auto">
          <div class="unwrapped-row" style="width: 1500px; height: 80px">
            Chart
          </div>
        </mat-sidenav-content>
      </mat-sidenav-container>
    </body></html>
  """)
  page.evaluate("document.getElementById('pane').scrollLeft = 400")
  expect(page.locator("#pane")).to_be_visible()
  assert any("overlaps" in v for v in check_no_sidenav_overlap(page))
  assert any(
      "mat-sidenav-content horizontal overflow" in v
      for v in check_no_horizontal_overflow(page, check_content_pane=True)
  )
  browser_errors.assert_clean("layout_overflow_and_overlap")


def test_sxs_report_interactive_tabs_modes_slider_and_approval(
    page: Page, tmp_path: pathlib.Path, browser_errors: BrowserErrors
) -> None:
  """Verifies generated SxS report tabs, slider aspect ratio, and approval."""
  engine = SxsDiffEngine(approved_manifest_path="")
  wp_same = engine.evaluate_waypoint(
      "triage",
      "00_overview",
      _png_bytes((200, 100), (80, 80, 80)),
      _png_bytes((200, 100), (80, 80, 80)),
      "<p>A</p>",
      "<p>A</p>",
      [],
      [],
  )
  wp_diff = engine.evaluate_waypoint(
      "triage",
      "01_hlo",
      _png_bytes((100, 200), (20, 20, 20)),
      _png_bytes((200, 100), (220, 40, 40)),
      "<p>A</p>",
      "<p>B</p>",
      [],
      [],
  )
  report_path = generate_sxs_html_report(
      [wp_same, wp_diff], str(tmp_path / "sxs_report.html")
  )
  page.goto(f"file://{os.path.abspath(report_path)}", wait_until="load")
  tabs = page.locator("button.tab")
  expect(tabs).to_have_count(2)
  tabs.nth(1).click()
  expect(tabs.nth(1)).to_have_class("tab active")

  page.locator("#btn-slider-wp_1").click()
  expect(page.locator("#view-slider-wp_1")).to_be_visible()
  widths = page.evaluate("""() => [
    document.getElementById('slider-base-img-wp_1').clientWidth,
    document.getElementById('slider-cand-img-wp_1').clientWidth,
  ]""")
  assert widths == [100, 200]

  page.locator("#btn-heatmap-wp_1").click()
  expect(page.locator("#view-heatmap-wp_1")).to_be_visible()

  page.locator("#rationale-input").fill("Intentional layout update")
  page.locator("button.btn-approve", has_text="Approve & Generate").click()
  expect(page.locator("#certified-banner")).to_be_visible()
  manifest = json.loads(page.locator("#manifest-code").inner_text())
  assert (
      manifest["approved_diffs"]["triage:01_hlo"]["diff_hash"]
      == wp_diff.diff_hash
  )
  browser_errors.assert_clean("sxs_report_interactive")


def test_dark_surface_and_rack_button_invariants_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies GM3 dark-surface, contrast, and pill-button checks in Chromium."""
  page.set_viewport_size({"width": 800, "height": 600})
  page.set_content("""
    <html class="xprof-gm3" style="background: rgb(255, 255, 255)">
      <body style="margin: 0; background: transparent">
        <div class="dark-theme">Legacy Overview Card Header</div>
        <mat-card style="display: block; width: 300px; height: 100px;
                         background: rgb(255, 255, 255)">
          <h3 style="color: rgb(32, 33, 36)">Healthy Light Heading</h3>
        </mat-card>
      </body>
    </html>
  """)
  assert invariants.is_gm3_active(page)
  assert not invariants.check_light_surface_invariants(page)

  page.set_content("""
    <html class="xprof-gm3" style="background: rgb(255, 255, 255)">
      <body style="margin: 0; background: transparent">
        <mat-card class="dark-theme"
                  style="display: block; width: 300px; height: 100px;
                         background: rgb(25, 28, 32)">
          <h3 style="color: rgb(230, 225, 229)">Leaked Dark Card</h3>
        </mat-card>
        <p style="color: rgb(225, 225, 225)">Low contrast light</p>
      </body>
    </html>
  """)
  light_violations = invariants.check_light_surface_invariants(page)
  assert any("Dark card leak" in v for v in light_violations)
  assert any("Low contrast light" in v for v in light_violations)

  page.set_content("""
    <html class="xprof-gm3 dark-theme" data-theme="dark"
          style="background: rgb(20, 18, 24)">
      <body style="margin: 0; background: transparent; color: rgb(230,225,229)">
        <mat-card style="display: block; width: 300px; height: 100px;
                         background: rgb(25, 28, 32)">
          <h3 style="color: rgb(230, 225, 229)">Healthy Heading</h3>
        </mat-card>
        <rack-button aria-label="Export">
          <button style="height: 32px; width: 120px; border-radius: 28px">
            Export
          </button>
        </rack-button>
      </body>
    </html>
  """)
  assert not invariants.check_dark_surface_invariants(page)
  assert not invariants.check_rack_button_pill_geometry(
      page, require_present=True
  )

  page.set_content("""
    <html style="background: rgb(250, 250, 250)">
      <body style="margin: 0">
        <mat-card style="display: block; width: 200px; height: 80px;
                         background: rgb(255, 255, 255)">
          <p style="color: rgb(220, 220, 220)">Low contrast</p>
        </mat-card>
        <div style="background: rgb(25, 28, 32); padding: 8px">
          <p class="primary-content" style="color: rgb(74, 74, 74)">
            Dark on dark
          </p>
        </div>
        <rack-button aria-label="Square">
          <button style="height: 32px; width: 100px; border-radius: 4px">
            Square
          </button>
        </rack-button>
      </body>
    </html>
  """)
  assert not invariants.is_gm3_active(page)
  dark_violations = invariants.check_dark_surface_invariants(page)
  assert any("Dark root surface" in v for v in dark_violations)
  assert any("White/bright card leak" in v for v in dark_violations)
  assert any("Dark on dark" in v for v in dark_violations)
  pill_violations = invariants.check_rack_button_pill_geometry(page)
  assert any("not pill-shaped" in v for v in pill_violations)
  browser_errors.assert_clean("dark_surface_and_rack_button")


def test_theme_text_sampling_covers_post_table_headings_and_tail_cells(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies prioritized/strided sampling catches issues after >200 cells."""
  page.set_viewport_size({"width": 800, "height": 600})
  table_rows = "".join(
      f"<tr><td>Row {i} A</td><td>Row {i} B</td><td>Row {i} C</td></tr>"
      for i in range(85)
  )  # 255 <td> cells (> default 200 max_text_samples)
  page.set_content(f"""
    <html class="xprof-gm3 dark-theme" data-theme="dark"
          style="background: rgb(20, 18, 24)">
      <body style="margin: 0; background: transparent; color: rgb(230,225,229)">
        <table style="color: rgb(230, 225, 229)">
          <tbody>{table_rows}</tbody>
        </table>
        <h3 style="color: rgb(60, 60, 60)">Trailing dim heading</h3>
        <mat-label style="color: rgb(60, 60, 60)">Trailing dim label</mat-label>
        <table>
          <tbody>
            <tr><td style="color: rgb(60, 60, 60)">Trailing dim cell</td></tr>
          </tbody>
        </table>
      </body>
    </html>
  """)
  dark_violations = invariants.check_dark_surface_invariants(page)
  assert any("Trailing dim heading" in v for v in dark_violations)
  assert any("Trailing dim label" in v for v in dark_violations)
  assert any("Trailing dim cell" in v for v in dark_violations)

  page.set_content(f"""
    <html class="xprof-gm3" style="background: rgb(255, 255, 255)">
      <body style="margin: 0; background: transparent; color: rgb(32, 33, 36)">
        <table style="color: rgb(32, 33, 36)">
          <tbody>{table_rows}</tbody>
        </table>
        <h3 style="color: rgb(230, 230, 230)">Trailing light heading</h3>
      </body>
    </html>
  """)
  light_violations = invariants.check_light_surface_invariants(page)
  assert any("Trailing light heading" in v for v in light_violations)
  browser_errors.assert_clean("theme_text_sampling_priority_and_stride")
