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

import base64
import importlib.util
import io
import json
import os
import pathlib

from PIL import Image
from playwright.sync_api import expect
from playwright.sync_api import Page
import pytest

from tests.ui import journey_capture
from tests.ui.conftest import BrowserErrors
from tests.ui.invariants import assert_gm3_light_tokens
from tests.ui.invariants import check_gm3_light_tokens
from tests.ui.invariants import check_no_horizontal_overflow
from tests.ui.invariants import check_no_sidenav_overlap
from tests.ui.invariants import GM3_LIGHT_MODE_TOKENS
from tests.ui.invariants import run_cell_invariants
from tests.ui.invariants import run_dom_invariants
from tests.ui.journey_capture import capture_style_tokens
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


# pylint: disable=protected-access
def test_normalized_html_cdk_overlay_filtering_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies _normalized_html strips inactive overlays and diffs dialogs."""
  page.set_viewport_size({"width": 1280, "height": 900})
  page.set_content("""
    <html><head><style>
      .css-hidden-pane { display: none; }
    </style></head><body>
      <main>Overview</main>
      <div class="cdk-overlay-container">
        <div class="cdk-overlay-backdrop"></div>
        <div class="cdk-global-overlay-wrapper">
          <div id="cdk-overlay-0" class="cdk-overlay-pane css-hidden-pane">
            <mat-dialog-container>Hidden by stylesheet</mat-dialog-container>
          </div>
          <div id="cdk-overlay-1" class="cdk-overlay-pane"
               style="visibility: hidden; width: 200px; height: 80px">
            <div>Hidden by visibility</div>
          </div>
          <div id="cdk-overlay-2" class="cdk-overlay-pane"
               style="opacity: 0; width: 200px; height: 80px">
            <div>Transparent</div>
          </div>
          <div id="cdk-overlay-3" class="cdk-overlay-pane mat-mdc-tooltip-panel"
               style="width: 120px; height: 32px">
            <mat-tooltip-component>Hover tip</mat-tooltip-component>
          </div>
          <div id="cdk-overlay-4" class="cdk-overlay-pane"></div>
        </div>
      </div>
    </body></html>
  """)
  engine = SxsDiffEngine()
  inactive_html = journey_capture._normalized_html(page)
  assert "Hidden by stylesheet" not in inactive_html
  assert "Hidden by visibility" not in inactive_html
  assert "Transparent" not in inactive_html
  sanitized_inactive = engine.sanitize_dom(inactive_html)
  assert "Hover tip" not in sanitized_inactive
  assert "cdk-overlay-container" not in sanitized_inactive

  dialog_template = """
    <html><body>
      <main>Trace Viewer</main>
      <div class="cdk-overlay-container">
        <div class="cdk-overlay-backdrop cdk-overlay-dark-backdrop"></div>
        <div class="cdk-global-overlay-wrapper" style="top: {top}px">
          <div id="cdk-overlay-{ov}" class="cdk-overlay-pane"
               style="width: 600px; height: 320px; left: {left}px">
            <div class="cdk-focus-trap-anchor" aria-hidden="true"></div>
            <mat-dialog-container id="mat-mdc-dialog-{dlg}"
                aria-labelledby="mat-mdc-dialog-title-{dlg}" role="dialog">
              <h2 id="mat-mdc-dialog-title-{dlg}">{title}</h2>
              <button class="mdc-button {focus}">Close</button>
            </mat-dialog-container>
          </div>
        </div>
      </div>
    </body></html>
  """
  page.set_content(
      dialog_template.format(
          top=12,
          left=40,
          ov=0,
          dlg=0,
          title="Trace Viewer Settings",
          focus="cdk-focused cdk-program-focused",
      )
  )
  active_1 = journey_capture._normalized_html(page)
  page.set_content(
      dialog_template.format(
          top=18, left=44, ov=4, dlg=2, title="Trace Viewer Settings", focus=""
      )
  )
  active_2 = journey_capture._normalized_html(page)
  sanitized_1 = engine.sanitize_dom(active_1)
  sanitized_2 = engine.sanitize_dom(active_2)
  assert sanitized_1 == sanitized_2
  assert "cdk-overlay-container" in sanitized_1
  assert 'id="cdk-overlay-N"' in sanitized_1
  assert 'id="mat-mdc-dialog-N"' in sanitized_1
  assert "Trace Viewer Settings" in sanitized_1
  assert "cdk-focus-trap-anchor" not in sanitized_1
  assert "cdk-focused" not in sanitized_1

  assert not engine.compute_dom_diff(active_1, active_2).has_changes
  page.set_content(
      dialog_template.format(
          top=18, left=44, ov=4, dlg=2, title="Profiler Settings", focus=""
      )
  )
  active_changed = journey_capture._normalized_html(page)
  assert engine.compute_dom_diff(active_1, active_changed).has_changes
  browser_errors.assert_clean("normalized_html_cdk_overlay_filtering")


def test_normalized_html_trace_viewer_v2_shadow_dialogs_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies _normalized_html captures open v2 shadow dialogs cleanly."""
  page.set_viewport_size({"width": 1280, "height": 900})
  setup_js = """({
    helpOpen, prefOpen, litToken, shortcutLabel, dialogCounter,
  }) => {
    document.body.innerHTML =
        '<trace-viewer-help-dialog></trace-viewer-help-dialog>' +
        '<trace-viewer-customization-panel></trace-viewer-customization-panel>';
    const helpHost = document.querySelector('trace-viewer-help-dialog');
    const helpSr = helpHost.attachShadow({mode: 'open'});
    helpSr.innerHTML = `
      <style>.dialog-title { font-weight: 500; }</style>
      <md-dialog style="display: contents" ${helpOpen ? 'open' : ''}
          aria-label="Keyboard Shortcuts">
        <style>.inline-noise { color: red; }</style>
        <span hidden>hidden dialog noise</span>
        <!--?lit$${litToken}$-->
        <div id="mat-dialog-${dialogCounter}" data-z="1" data-a="2"
            class="dialog-title">Keyboard shortcuts</div>
        <table><tr><td>${shortcutLabel}</td></tr></table>
      </md-dialog>
    `;
    const helpMd = helpSr.querySelector('md-dialog');
    const helpInner = helpMd.attachShadow({mode: 'open'});
    const innerAttrs = helpOpen
        ? 'open style="display:flex;width:480px;height:320px"'
        : 'style="display:none"';
    helpInner.innerHTML = `<dialog ${innerAttrs}><slot></slot></dialog>`;

    const prefHost =
        document.querySelector('trace-viewer-customization-panel');
    const prefSr = prefHost.attachShadow({mode: 'open'});
    prefSr.innerHTML = prefOpen
        ? `<style>.section-title { color: blue; }</style>
           <md-dialog style="display:block;width:400px;height:260px" open
               aria-label="Preferences">
             <!--?lit$${litToken}$-->
             <div class="section-title">Navigation Speed</div>
           </md-dialog>`
        : '';
  }"""
  engine = SxsDiffEngine()

  # Closed dialogs must not leak shadow DOM content.
  page.set_content("<html><body></body></html>")
  page.evaluate(
      setup_js,
      {
          "helpOpen": False,
          "prefOpen": False,
          "litToken": "111111111",
          "shortcutLabel": "Zoom in",
          "dialogCounter": "17",
      },
  )
  closed_html = journey_capture._normalized_html(page)
  assert "Keyboard shortcuts" not in closed_html
  assert "Navigation Speed" not in closed_html
  assert "shadowrootmode" not in closed_html

  # Open Help and Customization dialogs are captured deterministically across
  # differing random Lit comment tokens and generated mat-* IDs, with internal
  # <style>/[hidden] noise stripped and <template>.content attributes sorted.
  page.evaluate(
      setup_js,
      {
          "helpOpen": True,
          "prefOpen": True,
          "litToken": "111111111",
          "shortcutLabel": "Zoom in",
          "dialogCounter": "17",
      },
  )
  open_1 = journey_capture._normalized_html(page)
  page.evaluate(
      setup_js,
      {
          "helpOpen": True,
          "prefOpen": True,
          "litToken": "999999999",
          "shortcutLabel": "Zoom in",
          "dialogCounter": "42",
      },
  )
  open_2 = journey_capture._normalized_html(page)
  assert "Keyboard shortcuts" in open_1
  assert "Navigation Speed" in open_1
  assert "lit$" not in open_1
  assert "<style>" not in open_1
  assert ".inline-noise" not in open_1
  assert "hidden dialog noise" not in open_1
  assert (
      '<div class="dialog-title" data-a="2" data-z="1" id="mat-dialog-N">'
      in open_1
  )
  assert "mat-dialog-17" not in open_1
  assert not engine.compute_dom_diff(open_1, open_2).has_changes

  # Content changes inside the shadow DOM dialog must trigger a DOM diff.
  page.evaluate(
      setup_js,
      {
          "helpOpen": True,
          "prefOpen": True,
          "litToken": "999999999",
          "shortcutLabel": "Pan left",
          "dialogCounter": "42",
      },
  )
  open_changed = journey_capture._normalized_html(page)
  assert engine.compute_dom_diff(open_1, open_changed).has_changes

  # An <md-dialog open> whose inner <dialog> lacks open must not be serialized.
  page.evaluate(
      """() => {
        const helpHost = document.querySelector('trace-viewer-help-dialog');
        const helpMd = helpHost.shadowRoot.querySelector('md-dialog');
        helpMd.shadowRoot.querySelector('dialog').removeAttribute('open');
      }"""
  )
  inner_closed_html = journey_capture._normalized_html(page)
  assert "Keyboard shortcuts" not in inner_closed_html
  assert "Navigation Speed" in inner_closed_html

  # Closing open dialogs in place restores the closed DOM with no artifacts.
  page.evaluate(
      """() => {
        const helpHost = document.querySelector('trace-viewer-help-dialog');
        const helpMd = helpHost.shadowRoot.querySelector('md-dialog');
        helpMd.removeAttribute('open');
        const inner = helpMd.shadowRoot.querySelector('dialog');
        inner.removeAttribute('open');
        inner.style.display = 'none';
        const prefHost =
            document.querySelector('trace-viewer-customization-panel');
        prefHost.shadowRoot.querySelector('md-dialog').removeAttribute('open');
      }"""
  )
  reclosed_html = journey_capture._normalized_html(page)
  assert "Keyboard shortcuts" not in reclosed_html
  assert "Navigation Speed" not in reclosed_html
  assert "shadowrootmode" not in reclosed_html
  assert not engine.compute_dom_diff(closed_html, reclosed_html).has_changes
  browser_errors.assert_clean("normalized_html_trace_viewer_v2_shadow_dialogs")


def test_capture_style_tokens_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies capture_style_tokens resolves active --mat-sys-* vars in DOM."""
  page.set_content("""
    <html>
      <head>
        <style>
          :root {
            --brand-blue: #0b57d0;
            --mat-sys-surface: #ffffff;
            --mat-sys-primary: var(--brand-blue);
            --mat-sys-outline: #747775;
            --mat-sys-cleared: #123456;
            --mdc-unrelated: #000000;
          }
          body {
            --mat-sys-outline: #5f6368;
            --mat-sys-cleared: initial;
          }
          .inactive-dark {
            --mat-sys-only-dark: #131314;
          }
        </style>
      </head>
      <body><div>GM3 surface</div></body>
    </html>
  """)
  tokens = capture_style_tokens(page)
  assert tokens == {
      "--mat-sys-outline": "#5f6368",
      "--mat-sys-primary": "#0b57d0",
      "--mat-sys-surface": "#ffffff",
  }
  assert list(tokens.keys()) == [
      "--mat-sys-outline",
      "--mat-sys-primary",
      "--mat-sys-surface",
  ]
  browser_errors.assert_clean("capture_style_tokens")


def _find_static_font_path(filename: str) -> pathlib.Path | None:
  """Locates a bundled static font file in the wheel or source tree."""
  candidates: list[pathlib.Path] = []
  if static_dir := os.environ.get("XPROF_STATIC_DIR"):
    candidates.append(pathlib.Path(static_dir) / filename)
  spec = importlib.util.find_spec("xprof")
  if spec and spec.origin:
    candidates.append(pathlib.Path(spec.origin).parent / "static" / filename)
  roots: list[pathlib.Path] = []
  if repo_root := os.environ.get("XPROF_REPO_ROOT"):
    roots.append(pathlib.Path(repo_root))
  roots.extend(pathlib.Path(__file__).resolve().parents)
  for root in roots:
    candidates.append(
        root / "plugin" / "tensorboard_plugin_profile" / "static" / filename
    )
    candidates.append(root / "plugin" / "xprof" / "static" / filename)
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return None


def test_bundled_icon_fonts_render_ligatures_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies bundled WOFF2 icon fonts load and shape ligature glyphs."""
  mi_path = _find_static_font_path("materialicons.woff2")
  ms_path = _find_static_font_path("material_symbols_outlined.woff2")
  assert mi_path is not None, "materialicons.woff2 not found"
  assert ms_path is not None, "material_symbols_outlined.woff2 not found"

  mi_b64 = base64.b64encode(mi_path.read_bytes()).decode("ascii")
  ms_b64 = base64.b64encode(ms_path.read_bytes()).decode("ascii")
  page.set_content(f"""
    <html><head><style>
      @font-face {{
        font-family: 'Material Icons';
        font-style: normal;
        font-weight: 400;
        src: url(data:font/woff2;base64,{mi_b64}) format('woff2');
      }}
      @font-face {{
        font-family: 'Material Symbols Outlined';
        font-style: normal;
        font-weight: 100 700;
        src: url(data:font/woff2;base64,{ms_b64}) format('woff2');
      }}
      .mi {{
        font-family: 'Material Icons';
        font-size: 24px;
        line-height: 1;
        display: inline-block;
        white-space: nowrap;
        font-feature-settings: 'liga';
      }}
      .ms {{
        font-family: 'Material Symbols Outlined';
        font-size: 24px;
        line-height: 1;
        display: inline-block;
        white-space: nowrap;
        font-feature-settings: 'liga';
      }}
      .plain {{
        font-family: sans-serif;
        font-size: 24px;
        line-height: 1;
        display: inline-block;
        white-space: nowrap;
      }}
    </style></head><body>
      <span id="mi" class="mi">settings</span>
      <span id="ms" class="ms">settings</span>
      <span id="plain" class="plain">settings</span>
    </body></html>
  """)
  metrics = page.evaluate("""async () => {
    await document.fonts.ready;
    return {
      miLoaded: document.fonts.check('24px "Material Icons"'),
      msLoaded: document.fonts.check('24px "Material Symbols Outlined"'),
      miWidth: document.getElementById('mi').getBoundingClientRect().width,
      msWidth: document.getElementById('ms').getBoundingClientRect().width,
      plainWidth: document.getElementById('plain').getBoundingClientRect().width,
    };
  }""")
  assert metrics["miLoaded"], "Material Icons WOFF2 failed to load"
  assert metrics["msLoaded"], "Material Symbols Outlined WOFF2 failed to load"
  # Ligature glyphs render near 24px square, far narrower than raw "settings".
  assert 16 <= metrics["miWidth"] <= 32, f"Raw ligature? {metrics}"
  assert 16 <= metrics["msWidth"] <= 32, f"Raw ligature? {metrics}"
  assert metrics["miWidth"] < metrics["plainWidth"] * 0.5
  assert metrics["msWidth"] < metrics["plainWidth"] * 0.5
  browser_errors.assert_clean("bundled_icon_fonts")


@pytest.mark.skipif(
    os.environ.get("XPROF_UI_REQUIRE_LOCAL_FONTS") != "1",
    reason="XPROF_UI_REQUIRE_LOCAL_FONTS is not set",
)
def test_local_ui_fonts_load_in_chromium(
    page: Page, browser_errors: BrowserErrors
) -> None:
  """Verifies container-provisioned local UI fonts render in Blink."""
  page.set_content("<!doctype html><html><body></body></html>")
  required_families = [
      "Roboto",
      "Roboto Mono",
      "Google Sans",
      "Google Sans Flex",
      "Google Sans Code",
  ]
  missing = page.evaluate(
      """(families) => {
        const sample = 'AgQ0123456789@#%&';
        const render = (fontSpec) => {
          const canvas = document.createElement('canvas');
          canvas.width = 640;
          canvas.height = 80;
          const ctx = canvas.getContext('2d');
          ctx.fillStyle = '#000';
          ctx.font = fontSpec;
          ctx.fillText(sample, 10, 60);
          return canvas.toDataURL();
        };
        const serifBaseline = render('48px serif');
        return families.filter(
            (f) => render(`48px "${f}", serif`) === serifBaseline
        );
      }""",
      required_families,
  )
  assert not missing, f"Local UI test fonts did not load in Blink: {missing}"
  browser_errors.assert_clean("local_ui_fonts")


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
