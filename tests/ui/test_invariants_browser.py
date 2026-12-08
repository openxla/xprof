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
import pytest

from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import assert_gm3_light_tokens
from tests.ui.invariants import check_gm3_light_tokens
from tests.ui.invariants import check_no_horizontal_overflow
from tests.ui.invariants import check_no_sidenav_overlap
from tests.ui.invariants import GM3_LIGHT_MODE_TOKENS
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


def _gm3_root_style_block(
    overrides: dict[str, str] | None = None,
    omit: set[str] | None = None,
    extra_declarations: dict[str, str] | None = None,
) -> str:
  """Builds a `:root` CSS block declaring GM3 Light Mode tokens."""
  tokens = dict(GM3_LIGHT_MODE_TOKENS)
  for token in omit or set():
    tokens.pop(token, None)
  if overrides:
    tokens.update(overrides)
  lines = [f"{k}: {v};" for k, v in (extra_declarations or {}).items()]
  lines.extend(f"{k}: {v};" for k, v in tokens.items())
  return "<style>:root { " + " ".join(lines) + " }</style>"


def test_gm3_light_tokens_invariant_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies GM3 Light Mode token fidelity and negative failure modes."""
  # Positive: all 48 tokens present across shorthand hex, rgb(), and var().
  healthy_style = _gm3_root_style_block(
      overrides={
          "--mat-sys-surface": "#fff",
          "--mat-sys-shadow": "#000",
          "--mat-sys-primary": "rgb(11, 87, 208)",
          "--mat-sys-outline": "var(--test-outline-alias)",
      },
      extra_declarations={"--test-outline-alias": "#747775"},
  )
  page.set_content(f"<html><head>{healthy_style}</head><body>OK</body></html>")
  assert not check_gm3_light_tokens(page)
  assert_gm3_light_tokens(page)

  # Negative 1: missing required token fails deterministically.
  missing_style = _gm3_root_style_block(omit={"--mat-sys-primary"})
  page.set_content(f"<html><head>{missing_style}</head><body>OK</body></html>")
  missing_v = check_gm3_light_tokens(page)
  assert any(
      "--mat-sys-primary" in v and "missing" in v for v in missing_v
  ), f"Expected missing token violation, got {missing_v}"
  with pytest.raises(AssertionError, match="--mat-sys-primary"):
    assert_gm3_light_tokens(page)

  # Negative 2: altered hex value fails with actual vs. expected hex.
  wrong_hex_style = _gm3_root_style_block(
      overrides={"--mat-sys-surface": "#131314"}
  )
  page.set_content(
      f"<html><head>{wrong_hex_style}</head><body>OK</body></html>"
  )
  wrong_v = check_gm3_light_tokens(page)
  assert any(
      "--mat-sys-surface" in v and "#131314" in v and "#ffffff" in v
      for v in wrong_v
  ), f"Expected hex mismatch violation, got {wrong_v}"
  with pytest.raises(AssertionError, match="--mat-sys-surface"):
    assert_gm3_light_tokens(page)

  # Negative 3: unresolved var() becomes guaranteed-invalid empty in Chromium.
  broken_var_style = _gm3_root_style_block(
      overrides={"--mat-sys-outline": "var(--nonexistent-gm3-token)"}
  )
  page.set_content(
      f"<html><head>{broken_var_style}</head><body>OK</body></html>"
  )
  unresolved_v = check_gm3_light_tokens(page)
  assert any(
      "--mat-sys-outline" in v and "unresolved" in v for v in unresolved_v
  ), f"Expected unresolved var() violation, got {unresolved_v}"
  with pytest.raises(AssertionError, match="--mat-sys-outline"):
    assert_gm3_light_tokens(page)

  # Negative 4: invalid non-color / inherited-color token fails dual-sentinel
  # resolution without accepting browser-inherited fallback colors.
  invalid_color_style = _gm3_root_style_block(
      overrides={
          "--mat-sys-outline-variant": "not-a-color",
          "--mat-sys-on-surface": "currentColor",
      }
  )
  page.set_content(
      f"<html><head>{invalid_color_style}</head><body>OK</body></html>"
  )
  invalid_v = check_gm3_light_tokens(page)
  assert any(
      "--mat-sys-outline-variant" in v and "failed to resolve" in v
      for v in invalid_v
  ), f"Expected invalid color violation, got {invalid_v}"
  assert any(
      "--mat-sys-on-surface" in v and "failed to resolve" in v
      for v in invalid_v
  ), f"Expected currentColor violation, got {invalid_v}"
  with pytest.raises(AssertionError, match="--mat-sys-outline-variant"):
    assert_gm3_light_tokens(page)

  # Negative 5: body-scoped override is caught against Light Mode expectations.
  page.set_content(
      f"<html><head>{healthy_style}</head>"
      '<body style="--mat-sys-error: #0000ff">OK</body></html>'
  )
  body_v = check_gm3_light_tokens(page)
  assert any(
      "--mat-sys-error" in v and "#0000ff" in v and "#b3261e" in v
      for v in body_v
  ), f"Expected body override violation, got {body_v}"
  with pytest.raises(AssertionError, match="--mat-sys-error"):
    assert_gm3_light_tokens(page)

  browser_errors.assert_clean("gm3_light_tokens_invariant")
